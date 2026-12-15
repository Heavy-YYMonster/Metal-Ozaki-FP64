#ifndef OZAKI_METAL_MXP_PACK_H
#define OZAKI_METAL_MXP_PACK_H

#import <Foundation/Foundation.h>
#include "ozaki_mxp.h"
#include "ozaki_zmxp.h"
#include "ozaki_metal_common.h"
#include "ozaki_metal_internal.h"
#include "ozaki_metal_compile.h"
#include "ozaki_metal_factor_matrix.h"
#include "ozaki_metal_mixed.h"
#include "ozaki_metal_scalar.h"
#include "ozaki_metal_krylov.h"

#include <array>
#include <stdexcept>
#include <sys/sysctl.h>
#include <unordered_map>

namespace __attribute__((visibility("hidden"))) ozaki {
namespace mxp {

using Complex = ozaki_complex64_t;
using Runtime = ozaki_metal_zgemm_runtime_t;
using Buffer = id<MTLBuffer>;
using Encoder = id<MTLComputeCommandEncoder>;
using PSO = id<MTLComputePipelineState>;
using Device = id<MTLDevice>;
using mixed::PendingCommand;
using mixed::TeamBarrier;

template<class T>
constexpr bool planar = std::is_same_v<T, Complex>;

template<class T>
struct Policy : ScalarTraits<T> {
    static constexpr bool z = planar<T>;
    using Options = std::conditional_t<z, ozaki_zmxp_options_t, ozaki_mxp_options_t>;
    using Info = std::conditional_t<z, ozaki_zmxp_info_t, ozaki_mxp_info_t>;
    static constexpr int planes = z ? 2 : 1;
    static constexpr int full_s = z ? 18 : 16;
    static constexpr auto team = z ? mixed::run_complex_team : mixed::run_real_team;
};

constexpr int fp16 = OZAKI_MXP_PREC_FP16;
constexpr int bf16 = OZAKI_MXP_PREC_BF16;
constexpr int fp32 = OZAKI_MXP_PREC_FP32;
constexpr int fp8 = OZAKI_MXP_PREC_FP8;
constexpr int stage2 = OZAKI_MXP_PREC_STAGE2_ONLY;
constexpr int stage3 = OZAKI_MXP_PREC_STAGE3_ONLY;
static_assert(fp16 == OZAKI_ZMXP_PREC_FP16 && bf16 == OZAKI_ZMXP_PREC_BF16 &&
              fp32 == OZAKI_ZMXP_PREC_FP32 && fp8 == OZAKI_ZMXP_PREC_FP8 &&
              stage2 == OZAKI_ZMXP_PREC_STAGE2_ONLY && stage3 == OZAKI_ZMXP_PREC_STAGE3_ONLY);

inline size_t packed_bytes(int prec) {
    return prec == fp8 ? 1u : (prec == fp32 ? 4u : 2u);
}

inline int padded(int n, int align = 32) { return ozaki_mtl_round_up_i(n, align); }
inline size_t offset(int row, int col, int ld) { return row + static_cast<size_t>(col) * ld; }
inline double elapsed(uint64_t start) { return ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - start); }

struct Timings {
    double gpu_trailing_ms = 0;
    double cpu_panel_ms = 0;
    double cpu_trsm_ms = 0;
    double cpu_swap_ms = 0;
    double lookahead_overlap_ms = 0;
    int gpu_3m_calls = 0;
    int gpu_4m_calls = 0;

    void count(bool three, int calls = 1) {
        (three ? gpu_3m_calls : gpu_4m_calls) += calls;
    }
};

// FP32 panels are always planar, including when the public scalar is interleaved.
// An absent imaginary plane is never read or subjected to pointer arithmetic.
template<class E>
struct Planes {
    E *r = nullptr;
    E *i = nullptr;
    int ld = 0;

    Planes at(int row, int col) const {
        const size_t d = offset(row, col, ld);
        return {r + d, i ? i + d : nullptr, ld};
    }
};
using Panel = Planes<float>;

inline Buffer shared_buffer(Device dev, size_t bytes) {
    return bytes > dev.maxBufferLength ? nil : [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

struct GpuMatrix {
    Buffer r = nil;
    Buffer i = nil;
    int ld = 0;
    Buffer dr = nil;
    Buffer di = nil;

    template<class E>
    Planes<E> view() const {
        return {static_cast<E *>(r.contents), i ? static_cast<E *>(i.contents) : nullptr, ld};
    }
    Panel diag() const {
        return {dr ? static_cast<float *>(dr.contents) : nullptr,
                di ? static_cast<float *>(di.contents) : nullptr, 1};
    }
};

inline int imbalance_bits(int prec) {
    if (prec == fp32) return 14;
    if (prec == bf16) return 5;
    return prec == fp8 ? 2 : 8;
}

struct Maxima {
    float r = 0, i = 0;
};

struct Scale {
    bool three = false;
    int er = 0, ei = 0;
    float r = 1, i = 1;
    bool zero_r = false, zero_i = false;

    bool zero() const { return zero_r && zero_i; }

    template<class T>
    static Scale for_operand(int prec, Maxima max, bool allow_3m = false) {
        Scale s;
        s.zero_r = !(max.r > 0);
        s.zero_i = !(max.i > 0);
        int er = 0, ei = 0;
        if (!s.zero_r) std::frexp(max.r, &er);
        if (!s.zero_i) std::frexp(max.i, &ei);
        s.three = planar<T> && allow_3m && !s.zero_r && !s.zero_i &&
                  std::abs(er - ei) <= imbalance_bits(prec);
        if (prec == fp32) return s;
        if (s.three) er = ei = std::max(er, ei);
        // Real E4M3 uses [32,64) to retain small entries. Planar operands use
        // [1,2) for all formats, including sums and differences in Karatsuba.
        const bool wide = !planar<T> && prec == fp8;
        const int target = wide ? 6 : 1;
        const int limit = wide ? 114 : 120;
        if (!s.zero_r) s.er = std::clamp(er - target, -limit, limit);
        if (!s.zero_i) s.ei = std::clamp(ei - target, -limit, limit);
        s.r = std::ldexp(1.0f, -s.er);
        s.i = std::ldexp(1.0f, -s.ei);
        return s;
    }
};

struct Coefficients {
    float rr, ii = 0, ri = 0, ir = 0;

    bool finite() const {
        return std::isfinite(rr) && std::isfinite(ii) && std::isfinite(ri) && std::isfinite(ir);
    }

    static Coefficients product(float sign, bool conjugate, Scale a, Scale b) {
        const float other = conjugate ? -sign : sign;
        return {
            a.zero_r || b.zero_r ? 0 : std::ldexp(sign, a.er + b.er),
            a.zero_i || b.zero_i ? 0 : std::ldexp(-other, a.ei + b.ei),
            a.zero_r || b.zero_i ? 0 : std::ldexp(other, a.er + b.ei),
            a.zero_i || b.zero_r ? 0 : std::ldexp(sign, a.ei + b.er)
        };
    }
};

#ifdef OZAKI_ENABLE_TEST_HOOKS
struct Diagnostics {
    uint64_t scratch_limit = UINT64_MAX;
    int budget_skips = 0, budget_retries = 0;
    int workers = 0, groups = 0, scalar = 0;
    bool fail_after_factor = false;
};
template<class T> inline thread_local Diagnostics diagnostics;
#endif

struct Layout {
    int ld = 0;
    size_t raw = 0, bytes = 0, diag = 0;

    template<class T>
    bool compute(int n, bool compact, size_t page, size_t maximum) {
        if (n <= 0 || !page) return false;
        const int elem = compact ? 2 : 4;
        const int align = 128 / elem;
        ld = padded(n, align);
        if (!ld) return false;
        // Retain 128-byte column alignment without the power-of-two set conflict.
        if (n >= 1024 && ld % (8 * align) == 0) {
            if (ld > INT_MAX - align) return false;
            ld += align;
        }
        if (!ozaki_mtl_checked_size(maximum, elem, {ld, n}, raw) ||
            raw > SIZE_MAX - (page - 1)) return false;
        bytes = ((raw + page - 1) / page) * page;
        diag = 0;
        if (compact) {
            const size_t d = size_t(n) * sizeof(float);
            if (d > SIZE_MAX - (page - 1)) return false;
            diag = planar<T> ? ((d + page - 1) / page) * page : std::max<size_t>(256, d);
        }
        return bytes <= maximum && diag <= maximum;
    }
};

enum class Allocation { Ready, Unsupported, Failed, Limit };

template<class T>
struct Arena {
    using Owner = std::unique_ptr<void, decltype(&std::free)>;
    // ARC must release the shared views before their aligned heap owners.
    Owner re{nullptr, std::free}, im{nullptr, std::free};
    Owner dr{nullptr, std::free}, di{nullptr, std::free};
    GpuMatrix matrix;
    bool mapped = false;

    void release() {
        matrix = {};
        re.reset();
        im.reset();
        dr.reset();
        di.reset();
        mapped = false;
    }

    uint64_t bytes() const {
        return Policy<T>::planes * (matrix.r.length + matrix.dr.length);
    }

    Allocation ensure(Device dev, int n, bool compact, bool map, uint64_t limit = UINT64_MAX) {
        const size_t page = ozaki_mtl_host_page_size();
        Layout layout;
        if (!dev || !layout.compute<T>(n, compact, page, dev.maxBufferLength))
            return Allocation::Unsupported;
        const uint64_t per = limit / Policy<T>::planes;
        if (layout.bytes > per || layout.diag > per - layout.bytes) {
            release();
            return Allocation::Limit;
        }
        const bool same_format = (!!matrix.dr == compact) && mapped == map;
        const size_t cap = matrix.r.length;
        const bool reuse = same_format && cap >= layout.bytes && matrix.dr.length >= layout.diag &&
            (planar<T> ? cap - layout.bytes <= layout.bytes : cap == layout.bytes && matrix.ld == layout.ld) &&
            bytes() <= limit;
        if (!reuse) {
            release();
            auto heap = [&](Owner &owner, size_t bytes) -> Buffer {
                void *memory = nullptr;
                if (posix_memalign(&memory, page, bytes) != 0 || !memory) return nil;
                owner.reset(memory);
                return ozaki_mtl_wrap_nocopy_buffer(dev, memory, bytes);
            };
            auto plane = [&](Owner &owner) -> Buffer {
                return map ? ozaki_mtl_make_mapped_host_plane(dev, layout.bytes) : heap(owner, layout.bytes);
            };
            @autoreleasepool {
                matrix.r = plane(re);
                if constexpr (planar<T>) matrix.i = plane(im);
                if (compact) {
                    if constexpr (planar<T>) {
                        matrix.dr = heap(dr, layout.diag);
                        matrix.di = heap(di, layout.diag);
                    } else {
                        matrix.dr = shared_buffer(dev, layout.diag);
                    }
                }
                if (!matrix.r || (planar<T> && !matrix.i) ||
                    (compact && (!matrix.dr || (planar<T> && !matrix.di)))) {
                    release();
                    return Allocation::Failed;
                }
            }
            mapped = map;
        }
        matrix.ld = layout.ld;
        if constexpr (!planar<T>) {
            if (compact) std::memset(matrix.dr.contents, 0, layout.diag);
            if (layout.bytes > layout.raw)
                std::memset(static_cast<char *>(matrix.r.contents) + layout.raw, 0, layout.bytes - layout.raw);
        }
        return Allocation::Ready;
    }
};

struct Scratch {
    Buffer a = nil, b[2] = {}, u[2] = {};
    Buffer wr[2] = {}, wi[2] = {}, wp = nil;
    Buffer scales = nil, offsets = nil, rows = nil;
    uint64_t limit = UINT64_MAX;
    bool limit_hit = false;
    bool no_inverse = false;

    uint64_t bytes() const {
        return a.length + b[0].length + b[1].length + u[0].length + u[1].length +
               wr[0].length + wr[1].length + wi[0].length + wi[1].length +
               wp.length + scales.length + offsets.length + rows.length;
    }

    void reset(uint64_t available) {
        if (available != UINT64_MAX && bytes() > available) *this = {};
        limit = available;
        limit_hit = no_inverse = false;
    }

    struct Request {
        Buffer __strong *slot;
        size_t size;
    };

    // The optional inverse needs all of its buffers. Admit the complete set
    // first so that a rejected optimization leaves room for ordinary TRSM.
    bool reserve(Device dev, std::initializer_list<Request> requests, bool optional = false) {
        if (limit != UINT64_MAX) {
            uint64_t remaining = limit - bytes();
            for (auto &req : requests) {
                if (!req.size) continue;
                const size_t size = std::max<size_t>(req.size, 256);
                const size_t old = (*req.slot).length;
                if (size <= old) continue;
                if (size - old > remaining) {
                    if (!optional) limit_hit = true;
#ifdef OZAKI_ENABLE_TEST_HOOKS
                    if (optional) ++diagnostics<Complex>.budget_skips;
#endif
                    return false;
                }
                remaining -= size - old;
            }
        }
        for (auto &req : requests)
            if (req.size && !ozaki_mtl_ensure_shared_buf(dev, *req.slot, req.size)) return false;
        return true;
    }
};

template<class T>
struct PanelStorage {
    std::vector<float> r, i;
    Panel grow(int ld, int cols) {
        const size_t size = size_t(ld) * cols;
        if (r.size() < size) r.resize(size);
        if constexpr (planar<T>) if (i.size() < size) i.resize(size);
        return {r.data(), i.data(), ld};
    }
    size_t bytes() const { return (r.capacity() + i.capacity()) * sizeof(float); }
};

struct Budget {
    uint64_t work, idle;
    bool map;

    template<class T>
    static Budget make(ozaki_metal_ctx_t *ctx, Device dev, int n, int requested) {
        const auto profile = ozaki_metal_resource_profile(ctx);
        const auto work = ozaki_mtl_profile_working_set_limit(dev.recommendedMaxWorkingSetSize,
                                                              profile, UINT64_MAX);
        const auto threshold = ozaki_mtl_profile_idle_plane_limit(profile);
        const uint64_t elements = uint64_t(n) * n;
        const bool large = profile == OZAKI_RESOURCE_PROFILE_BALANCED &&
                           elements >= threshold / sizeof(T);
        const bool background = profile == OZAKI_RESOURCE_PROFILE_BACKGROUND &&
                                elements >= threshold / (2 * Policy<T>::planes);
        return {work, large ? 0u : threshold, requested != fp8 && (large || background || n >= 24576)};
    }
};

// Only successful solves return a workspace. A trim invalidates the checkout
// generation so that a busy solve cannot resurrect an evicted allocation.
template<class T>
class Workspace {
    struct Slot {
        uint64_t generation;
        std::unique_ptr<Workspace> idle;
    };
    static inline std::mutex mutex;
    static inline std::unordered_map<uintptr_t, Slot> slots;
    static inline uint64_t next_generation = 0;

    static uintptr_t key(Device dev) {
        return planar<T> ? reinterpret_cast<uintptr_t>((__bridge void *)dev) : 0;
    }
    uint64_t generation = 0;
    Device device = nil;

public:
    Arena<T> arena;
    Scratch scratch;
    PanelStorage<T> panel, strip;

    uint64_t bytes() const {
        return arena.bytes() + scratch.bytes() + panel.bytes() + strip.bytes();
    }

    Allocation prepare(int n, bool compact, Budget budget) {
        // Drop stale scratch before the arena grows under a finite work limit.
        if (budget.work != UINT64_MAX && scratch.bytes()) {
            Layout layout;
            if (!layout.compute<T>(n, compact, ozaki_mtl_host_page_size(), device.maxBufferLength))
                return Allocation::Unsupported;
            if (scratch.bytes() > budget.work ||
                layout.bytes + layout.diag > (budget.work - scratch.bytes()) / Policy<T>::planes)
                scratch = {};
        }
        const auto rc = arena.ensure(device, n, compact, compact && budget.map, budget.work);
        if (rc != Allocation::Ready) return rc;
        uint64_t limit = budget.work == UINT64_MAX ? UINT64_MAX : budget.work - arena.bytes();
#ifdef OZAKI_ENABLE_TEST_HOOKS
        limit = std::min(limit, diagnostics<T>.scratch_limit);
#endif
        scratch.reset(limit);
        return rc;
    }

    static std::unique_ptr<Workspace> acquire(Device dev, uint64_t idle_limit) {
        std::lock_guard<std::mutex> lock(mutex);
        auto [it, added] = slots.try_emplace(key(dev));
        auto &slot = it->second;
        if (added) slot.generation = ++next_generation;
        if (slot.idle && slot.idle->device == dev && slot.idle->bytes() < idle_limit)
            return std::move(slot.idle);
        slot.idle.reset();
        auto ws = std::make_unique<Workspace>();
        ws->generation = slot.generation;
        ws->device = dev;
        return ws;
    }

    static void store(std::unique_ptr<Workspace> ws, uint64_t idle_limit) {
        if (!ws || ws->bytes() >= idle_limit) return;
        std::lock_guard<std::mutex> lock(mutex);
        const auto it = slots.find(key(ws->device));
        if (it != slots.end() && it->second.generation == ws->generation)
            it->second.idle = std::move(ws);
    }

    static void trim(ozaki_metal_ctx_t *ctx) {
        Device dev = ctx && planar<T> ? ozaki_metal_get_device(ctx) : nil;
        std::lock_guard<std::mutex> lock(mutex);
        if (ctx && planar<T>) slots.erase(key(dev));
        else slots.clear();
    }

#ifdef OZAKI_ENABLE_TEST_HOOKS
    static uint64_t cached() {
        std::lock_guard<std::mutex> lock(mutex);
        uint64_t bytes = 0;
        for (auto &entry : slots) if (entry.second.idle) bytes += entry.second.idle->bytes();
        return bytes;
    }
#endif
};

constexpr int max_workers = 18;

template<class T, class Work>
int parallel(int requested, Work work) {
    if (requested <= 1) {
        work(0, 1);
        return 1;
    }
    return Policy<T>::team(requested, [](int i, int nt, void *p) {
        (*static_cast<Work *>(p))(i, nt);
    }, &work);
}

inline int team_size(int requested) {
    if (requested < 2 || !ozaki_cpu_sme_neon_available()) return 1;
    int sme = 0, neon = 0;
    ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
    return std::min(ozaki_cpu_limit_threads(requested), std::max(1, sme + neon));
}

// Fixed-width barriers must never execute on a clamped team. Returning false
// leaves the caller free to use the serial or independent-task alternative.
template<class Work>
struct FixedTeam {
    int width;
    Work &work;
    TeamBarrier barrier;
    bool entered = false;

    static void run(int tid, int nt, void *opaque) {
        auto &self = *static_cast<FixedTeam *>(opaque);
        if (nt != self.width) return;
        if (!tid) self.entered = true;
        self.work(tid, nt, self.barrier);
    }
};

template<class Work>
bool fixed_team(int width, Work work) {
    if (width <= 1) return false;
    FixedTeam<Work> team{width, work, {}};
    team.barrier.init(width);
    return ozaki_sme_run_team(width, FixedTeam<Work>::run, &team) == 0 && team.entered;
}

inline int fast_cores() {
    static const int n = [] {
        int value = 0;
        size_t size = sizeof(value);
        return sysctlbyname("hw.perflevel0.physicalcpu", &value, &size, nullptr, 0) == 0
            ? std::max(0, value) : 0;
    }();
    return n;
}

inline int weight(int i, int nt, int fast, int extra = 35) {
    return i * 100 + (fast >= nt ? 0 : std::min(i, fast) * extra);
}

inline int boundary(int i, int nt, int start, int end, int align, int fast = 0, int extra = 35) {
    if (i == nt) return end;
    const int groups = (end - start + align - 1) / align;
    const int index = int(int64_t(groups) * weight(i, nt, fast, extra) / weight(nt, nt, fast, extra));
    return std::min(end, start + index * align);
}

inline int triangle_boundary(int i, int nt, int n, int fast = 0) {
    const double frac = double(weight(i, nt, fast)) / weight(nt, nt, fast);
    return int(n * (1.0 - std::sqrt(1.0 - frac)));
}

template<int Format>
struct Storage {
    static constexpr bool compact = Format != fp32;
    using Element = std::conditional_t<compact, uint16_t, float>;

    static Element encode(float x) {
        if constexpr (Format == fp32) {
            return x;
        } else if constexpr (Format == fp16) {
            const __fp16 h = static_cast<__fp16>(x);
            uint16_t u;
            std::memcpy(&u, &h, sizeof(u));
            return u;
        } else {
            uint32_t u;
            std::memcpy(&u, &x, sizeof(u));
            if ((u & 0x7fffffffU) > 0x7f800000U) return (u >> 16) | 0x40;
            return (u + 0x7fffU + ((u >> 16) & 1u)) >> 16;
        }
    }

    static float decode(Element x) {
        if constexpr (Format == fp32) {
            return x;
        } else if constexpr (Format == fp16) {
            __fp16 h;
            std::memcpy(&h, &x, sizeof(h));
            return static_cast<float>(h);
        } else {
            const uint32_t u = uint32_t(x) << 16;
            float f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
        }
    }

#if defined(__aarch64__)
    static float32x4_t load(const Element *p) {
        if constexpr (Format == fp32) return vld1q_f32(p);
        else if constexpr (Format == fp16) return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
        else return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p), 16));
    }

    static void store(Element *p, float32x4_t v) {
        if constexpr (Format == fp32) {
            vst1q_f32(p, v);
        } else if constexpr (Format == fp16) {
            vst1_u16(p, vreinterpret_u16_f16(vcvt_f16_f32(v)));
        } else {
            const auto bits = vreinterpretq_u32_f32(v);
            const auto odd = vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1));
            const auto rounded = vaddq_u32(bits, vaddq_u32(odd, vdupq_n_u32(0x7fff)));
            vst1_u16(p, vshrn_n_u32(rounded, 16));
        }
    }
#endif
};

using Float = Storage<fp32>;
using Half = Storage<fp16>;
using BFloat = Storage<bf16>;

template<class T>
int rectangle_workers(int m, int n) {
    return uint64_t(m) * n >= (planar<T> ? 32768u : 65536u) && n >= 16 ? max_workers : 1;
}

template<class T, class StorageT, class E>
bool scan(Planes<E> src, int rows, int cols, Maxima &maximum) {
    Maxima part[max_workers] = {};
    std::atomic<bool> failed{false};
    const int used = parallel<T>(rectangle_workers<T>(rows, cols), [&](int tid, int nt) {
        const int c0 = int(int64_t(cols) * tid / nt);
        const int c1 = int(int64_t(cols) * (tid + 1) / nt);
        auto component = [&](const auto *p) {
            float best = 0;
#if defined(__aarch64__)
            auto peak = vdupq_n_f32(0);
#endif
            for (int j = c0; j < c1; ++j) {
                const auto *col = p + size_t(j) * src.ld;
                int i = 0;
#if defined(__aarch64__)
                for (; i + 3 < rows; i += 4)
                    peak = vmaxq_f32(peak, vabsq_f32(StorageT::load(col + i)));
#endif
                for (; i < rows; ++i) {
                    const auto v = std::abs(StorageT::decode(col[i]));
                    if (!std::isfinite(v)) failed.store(true, std::memory_order_relaxed);
                    best = std::max(best, v);
                }
            }
#if defined(__aarch64__)
            const float m = vmaxvq_f32(peak);
            if (!std::isfinite(m)) failed.store(true, std::memory_order_relaxed);
            best = std::max(best, m);
#endif
            return best;
        };
        part[tid].r = component(src.r);
        if constexpr (planar<T>) part[tid].i = component(src.i);
    });
    maximum = {};
    for (int i = 0; i < used; ++i) {
        maximum.r = std::max(maximum.r, part[i].r);
        maximum.i = std::max(maximum.i, part[i].i);
    }
    return !failed.load(std::memory_order_relaxed);
}

// The unrounded real diagonal of a compact Cholesky panel travels separately.
template<class T, class StorageT, bool Unpack>
bool copy_panel(Planes<typename StorageT::Element> a, Panel panel, int rows, int cols,
                bool lower, const float *diag = nullptr) {
    constexpr bool z = planar<T>;
    constexpr bool half = std::is_same_v<StorageT, Half>;
    constexpr float limit = Unpack || !half ? FLT_MAX : (z ? 65504.0f : 65000.0f);
    std::atomic<bool> failed{false};
    std::atomic<int> next{0};
    parallel<T>(rectangle_workers<T>(rows, cols), [&](int tid, int nt) {
        bool bad = false;
#if defined(__aarch64__)
        auto invalid = vdupq_n_u32(0);
#endif
        const int chunk = cols >= 64 ? 8 : 4;
        for (;;) {
            const int first = z ? int(int64_t(cols) * tid / nt) : next.fetch_add(chunk, std::memory_order_relaxed);
            if (first >= cols) break;
            const int end = z ? int(int64_t(cols) * (tid + 1) / nt) : std::min(cols, first + chunk);
            for (int j = first; j < end; ++j) {
                auto copy = [&](auto *resident, float *p, bool imag) {
                    int i = lower ? j : 0;
                    if (Unpack && lower && diag) {
                        p[i] = imag ? 0 : diag[i];
                        bad |= !std::isfinite(p[i]);
                        ++i;
                    }
#if defined(__aarch64__)
                    for (; i + 3 < rows; i += 4) {
                        auto v = Unpack ? StorageT::load(resident + i) : vld1q_f32(p + i);
                        invalid = vorrq_u32(invalid, vmvnq_u32(vcleq_f32(vabsq_f32(v), vdupq_n_f32(limit))));
                        if constexpr (Unpack) vst1q_f32(p + i, v);
                        else StorageT::store(resident + i, v);
                    }
#endif
                    for (; i < rows; ++i) {
                        const float v = Unpack ? StorageT::decode(resident[i]) : p[i];
                        bad |= !(std::abs(v) <= limit);
                        if constexpr (Unpack) p[i] = v;
                        else resident[i] = StorageT::encode(v);
                    }
                };
                auto q = a.at(0, j);
                auto p = panel.at(0, j);
                copy(q.r, p.r, false);
                if constexpr (z) copy(q.i, p.i, true);
            }
            if constexpr (z) break;
        }
#if defined(__aarch64__)
        bad |= vmaxvq_u32(invalid) != 0;
#endif
        if (bad) failed.store(true, std::memory_order_relaxed);
    });
    return !failed.load(std::memory_order_relaxed);
}

struct Preflight {
    double norm_a_inf = 0, max_abs = 0, min_nz = DBL_MAX;
    bool nonfinite = false, bad_diag = false;

    int exponent(bool even) const {
        int e = 0;
        std::frexp(max_abs, &e);
        e = std::clamp(e, -960, 960);
        return even ? e - (e & 1) : e;
    }

    int reason(bool sample = false) const {
        if (nonfinite) return OZAKI_MXP_ESCALATE_RANGE_PREFLIGHT;
        if (bad_diag) return OZAKI_MXP_ESCALATE_NON_SPD_RETRY;
        if (max_abs == 0) return sample ? 0 : OZAKI_MXP_ESCALATE_RANGE_PREFLIGHT;
        int hi, lo;
        std::frexp(max_abs, &hi);
        std::frexp(min_nz, &lo);
        return hi - lo > 80 || std::abs(hi) > 960 ? OZAKI_MXP_ESCALATE_RANGE_PREFLIGHT : 0;
    }

    template<class T>
    void visit(T value, bool diagonal = false) {
        if (!ScalarTraits<T>::finite(value)) {
            nonfinite = true;
            return;
        }
        double magnitude;
        if constexpr (planar<T>) {
            bad_diag |= diagonal && (!(value.re > 0) || value.im != 0);
            magnitude = std::max(std::abs(value.re), std::abs(value.im));
        } else {
            bad_diag |= diagonal && !(value > 0);
            magnitude = std::abs(value);
        }
        max_abs = std::max(max_abs, magnitude);
        if (magnitude > 0) min_nz = std::min(min_nz, magnitude);
    }

    template<class T>
    static Preflight estimate(const T *a, int lda, int n, bool lower) {
        Preflight result;
        if constexpr (planar<T>) {
            int step = std::max(1, (n - 1) / 7);
            for (int c = 0; c < 8; ++c) {
                const int j = c == 7 ? n - 1 : c * step;
                if (j >= n) break;
                if (lower) result.visit(a[offset(j, j, lda)], true);
                for (int r = 0; r < 8; ++r) {
                    const int i = r == 7 ? n - 1 : r * step;
                    if (i >= n) break;
                    if (!lower || i >= j) result.visit(a[offset(i, j, lda)]);
                }
            }
        } else {
            for (int j = 0; j < n; ++j) {
                result.visit(a[offset(j, j, lda)], lower);
                result.visit(a[j]);
                if (!lower) result.visit(a[offset(0, j, lda)]);
            }
        }
        return result;
    }
};
// Pack in the same pass that checks the exponent range and computes ||A||_inf.
// For lower-only input, add each off-diagonal magnitude to both affected rows.
template<class T, class StorageT, bool Scan = true>
struct Input {
    static constexpr bool z = planar<T>;
    using View = Planes<typename StorageT::Element>;
    const T *a;
    int lda, n;
    bool lower;
    double scale;
    View dst;
    Panel diag;

    template<bool Pair>
    void column(int j, double *rows, Preflight &stats) const {
        const T *col = a + size_t(j) * lda;
        auto target = dst.at(0, j);
        auto write = [&](int i, T value, View out) {
            if constexpr (z) {
                out.r[i] = StorageT::encode(float(value.re * scale));
                out.i[i] = StorageT::encode(float(value.im * scale));
            } else {
                out.r[i] = StorageT::encode(float(value * scale));
            }
        };
        if constexpr (StorageT::compact) {
            if constexpr (z) {
                diag.r[j] = float(col[j].re * scale);
                diag.i[j] = lower ? 0.0f : float(col[j].im * scale);
            } else {
                diag.r[j] = float(col[j] * scale);
                if constexpr (Pair) diag.r[j + 1] = float(col[lda + j + 1] * scale);
            }
        }
        double sum = 0;
        if (lower) {
            if constexpr (Scan) {
                stats.visit(col[j], true);
                sum = ScalarTraits<T>::abs(col[j]);
            }
            write(j, col[j], target);
            if constexpr (z) target.i[j] = StorageT::encode(0);
        }
        int i = lower ? j + 1 : 0;
#if defined(__aarch64__)
        auto bad = vdupq_n_u64(0);
        auto high = vdupq_n_f64(0);
        auto low = vdupq_n_f64(DBL_MAX);
        float64x2_t sums[2] = {};
        const auto sc = vdupq_n_f64(scale);
        auto range = [&](float64x2_t value) {
            high = vmaxnmq_f64(high, value);
            auto positive = vbslq_f64(vcgtzq_f64(value), value, vdupq_n_f64(DBL_MAX));
            low = vminnmq_f64(low, positive);
        };
        auto finite = [&](float64x2_t v) {
            bad = vorrq_u64(bad, ~vcleq_f64(vabsq_f64(v), vdupq_n_f64(DBL_MAX)));
        };
        auto pack = [&](auto *p, float64x2_t x, float64x2_t y) {
            StorageT::store(p, vcombine_f32(vcvt_f32_f64(vmulq_f64(x, sc)), vcvt_f32_f64(vmulq_f64(y, sc))));
        };
        constexpr int unroll = z ? 1 : 2;
        for (; i + 4 * unroll <= n; i += 4 * unroll) {
#pragma clang loop unroll(full)
            for (int u = 0; u < unroll; ++u) {
                const int k = i + 4 * u;
                float64x2_t x[2], y[2];
                if constexpr (z) {
                    auto p = vld2q_f64(reinterpret_cast<const double *>(col + k));
                    auto q = vld2q_f64(reinterpret_cast<const double *>(col + k + 2));
                    x[0] = p.val[0];
                    x[1] = q.val[0];
                    y[0] = p.val[1];
                    y[1] = q.val[1];
                    pack(target.i + k, y[0], y[1]);
                } else {
                    x[0] = vld1q_f64(col + k);
                    x[1] = vld1q_f64(col + k + 2);
                    if constexpr (Pair) {
                        y[0] = vld1q_f64(col + lda + k);
                        y[1] = vld1q_f64(col + lda + k + 2);
                        pack(target.r + dst.ld + k, y[0], y[1]);
                    }
                }
                pack(target.r + k, x[0], x[1]);
                if constexpr (Scan) {
                    float64x2_t magnitude[2];
#pragma clang loop unroll(full)
                    for (int v = 0; v < 2; ++v) {
                        finite(x[v]);
                        const auto ax = vabsq_f64(x[v]);
                        if constexpr (z) {
                            finite(y[v]);
                            auto norm = vmaxnmq_f64(ax, vabsq_f64(y[v]));
                            range(norm);
                            auto safe = vorrq_u64(vceqzq_f64(norm), vandq_u64(
                                vcgeq_f64(norm, vdupq_n_f64(0x1p-480)), vcleq_f64(norm, vdupq_n_f64(0x1p480))));
                            if ((safe[0] & safe[1]) != 0) {
                                magnitude[v] = vsqrtq_f64(vaddq_f64(vmulq_f64(ax, ax), vmulq_f64(y[v], y[v])));
                            } else {
                                magnitude[v] = {std::hypot(x[v][0], y[v][0]), std::hypot(x[v][1], y[v][1])};
                            }
                        } else {
                            range(ax);
                            if constexpr (Pair) {
                                finite(y[v]);
                                auto ay = vabsq_f64(y[v]);
                                range(ay);
                                magnitude[v] = vaddq_f64(ax, ay);
                            } else {
                                magnitude[v] = ax;
                            }
                        }
                        auto *p = rows + k + 2 * v;
                        vst1q_f64(p, vaddq_f64(vld1q_f64(p), magnitude[v]));
                    }
                    if (lower) sums[u] = vaddq_f64(sums[u], vaddq_f64(magnitude[0], magnitude[1]));
                }
            }
        }
        if constexpr (Scan) {
            stats.nonfinite |= (bad[0] | bad[1]) != 0;
            stats.max_abs = std::max(stats.max_abs, vmaxnmvq_f64(high));
            stats.min_nz = std::min(stats.min_nz, vminnmvq_f64(low));
            if (lower) sum += vaddvq_f64(vaddq_f64(sums[0], sums[1]));
        }
#endif
        for (; i < n; ++i) {
            for (int t = 0; t < (Pair ? 2 : 1); ++t) {
                auto value = col[size_t(t) * lda + i];
                write(i, value, target.at(0, t));
                if constexpr (Scan) {
                    stats.visit(value);
                    const auto mag = ScalarTraits<T>::abs(value);
                    rows[i] += mag;
                    if (lower) sum += mag;
                }
            }
        }
        if (Scan && lower) rows[j] += sum;
    }

    Preflight run() const {
        const int requested = n < 256 ? 1 : ozaki_cpu_limit_threads(std::min(max_workers, mixed::cpu_count()));
        size_t stride = z ? padded(n, 16) : n;
        if (z && n >= 1024 && stride % 128 == 0) stride += 16;
        std::vector<double> partials(Scan ? stride * requested : 0);
        Preflight local[max_workers];
        std::atomic<int> next{0};
        const int fast = z ? 0 : fast_cores();
        auto worker = [&](int tid, int nt) {
            double *rows = Scan ? partials.data() + size_t(tid) * stride : nullptr;
            if constexpr (z) {
                for (;;) {
                    const int start = next.fetch_add(32, std::memory_order_relaxed);
                    if (start >= n) break;
                    for (int j = start; j < std::min(n, start + 32); ++j) column<false>(j, rows, local[tid]);
                }
            } else {
                auto split = [&](int t) {
                    return lower ? triangle_boundary(t, nt, n, fast) : boundary(t, nt, 0, n, 16, fast);
                };
                int j = split(tid);
                const int end = split(tid + 1);
                if (!lower) for (; j + 1 < end; j += 2) column<true>(j, rows, local[tid]);
                for (; j < end; ++j) column<false>(j, rows, local[tid]);
            }
        };
        auto reduce = [&](int tid, int nt, int count) {
            const int end = boundary(tid + 1, nt, 0, n, 16, fast);
            double best = 0;
            for (int i = boundary(tid, nt, 0, n, 16, fast); i < end; ++i) {
                double s = 0;
                for (int t = 0; t < count; ++t) s += partials[t * stride + i];
                best = std::isfinite(s) ? std::max(s, best) : INFINITY;
            }
            local[tid].norm_a_inf = best;
        };
        int used = !z && Scan ? team_size(requested) : 1;
        if (!fixed_team(used, [&](int tid, int nt, TeamBarrier &bar) {
            worker(tid, nt);
            int sense = 0;
            bar.wait(sense);
            reduce(tid, nt, nt);
        })) {
            used = parallel<T>(requested, worker);
            if constexpr (Scan) reduce(0, 1, used);
        }
        Preflight result;
        for (int i = 0; i < used; ++i) {
            result.max_abs = std::max(result.max_abs, local[i].max_abs);
            result.min_nz = std::min(result.min_nz, local[i].min_nz);
            result.norm_a_inf = std::max(result.norm_a_inf, local[i].norm_a_inf);
            result.nonfinite |= local[i].nonfinite;
            result.bad_diag |= local[i].bad_diag;
        }
        return result;
    }
};

} // namespace mxp
} // namespace ozaki
#endif
