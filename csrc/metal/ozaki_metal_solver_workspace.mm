#include "ozaki_metal_solver_workspace.h"

#include "ozaki_metal_common.h"
#include "../sme/ozaki_sme_internal.h"
#include "../ozaki_cpu_threads.h"
#include <atomic>
#include <cmath>

#if defined(__APPLE__) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace __attribute__((visibility("hidden"))) ozaki_metal_solver_detail {


TrtriScratch::~TrtriScratch() {
    buf = nil;
    std::free(mem);
}

static bool real_scratch_size(size_t w, size_t rhs, size_t &offset, size_t &bytes) {
    if (w > (SIZE_MAX - 127) / sizeof(double)) return false;
    offset = (w * sizeof(double) + 127) & ~size_t{127};
    if (rhs > (SIZE_MAX - offset) / sizeof(double)) return false;
    bytes = offset + rhs * sizeof(double);
    return true;
}

bool TrtriScratch::has_capacity(size_t w, size_t rhs) const {
    size_t offset, bytes;
    return buf && real_scratch_size(w, rhs, offset, bytes) && bytes <= cap_bytes;
}

bool TrtriScratch::ensure(id<MTLDevice> dev, size_t w, size_t rhs, size_t hint) {
    const size_t page = ozaki_mtl_host_page_size();
    size_t bytes;
    if (!dev || !real_scratch_size(w, rhs, tmp_offset, bytes) || bytes > SIZE_MAX - page) return false;
    const auto round = [page](size_t n) { return ((n + page - 1) / page) * page; };
    const size_t limit = dev.maxBufferLength / 2;
    size_t need = std::max(page, round(bytes));
    if (need > limit) return false;
    if (buf && cap_bytes >= need) return true;
    if (hint > need && hint <= SIZE_MAX - page && round(hint) <= limit) need = round(hint);

    buf = nil;
    std::free(mem);
    mem = nullptr;
    cap_bytes = 0;
    if (posix_memalign(&mem, page, need) != 0 || !mem) return false;
    buf = ozaki_mtl_wrap_nocopy_buffer(dev, mem, need);
    if (!buf) {
        std::free(mem);
        mem = nullptr;
        return false;
    }
    cap_bytes = need;
    return true;
}

static bool complex_buffer(id<MTLDevice> dev, id<MTLBuffer> __strong &buf,
                           int ld, int cols, size_t &bytes, size_t copies) {
    const size_t page = ozaki_mtl_host_page_size();
    if (!dev || !ozaki_mtl_checked_size(SIZE_MAX - page, sizeof(Complex), {ld, cols}, bytes)) return false;
    bytes = (bytes + page - 1) / page * page;
    return bytes <= dev.maxBufferLength / copies && ozaki_mtl_ensure_shared_buf(dev, buf, bytes * copies);
}

bool ZTrtriScratch::ensure_tmp(id<MTLDevice> dev, int ld, int cols) {
    size_t bytes;
    return complex_buffer(dev, tmp, ld, cols, bytes, 1);
}

bool InverseSlot::ensure(id<MTLDevice> dev, int jb) {
    ld = ozaki_mtl_round_up_i(jb, 8);
    return complex_buffer(dev, buf, ld, jb, offset, 2);
}

int InverseSlot::invert(int jb, const Complex *a, int lda, bool chol, double limit) const {
    auto *w = static_cast<Complex *>(buf.contents);
    double cond;
    int rc = ozaki_sme_neon_ztrtri_lower_guarded(jb, !chol, a, lda, w, ld, limit, &cond);
#ifdef OZAKI_ENABLE_TEST_HOOKS
    trtri_counts.record(rc);
#endif
    if (rc) return rc;
    struct Transpose {
        int n;
        size_t stride;
        const Complex *w;
        Complex *wt;
        bool adjoint;
    } work{jb, size_t(ld), w, w + offset / sizeof(Complex), chol};
    auto transpose = [](int tid, int nthreads, void *opaque) {
        auto &t = *static_cast<Transpose *>(opaque);
        const int tiles = (t.n + 15) / 16;
        for (int tile = tiles * tid / nthreads; tile < tiles * (tid + 1) / nthreads; ++tile) {
            for (int c = 0; c < t.n; c += 16) {
                for (int j = c; j < std::min(c + 16, t.n); ++j) {
                    for (int i = tile * 16; i < std::min(tile * 16 + 16, t.n); ++i) {
                        const Complex z = t.w[j * t.stride + i];
                        t.wt[i * t.stride + j] = t.adjoint ? SolverTraits<Complex>::conj(z) : z;
                    }
                }
            }
        }
    };
    if (jb < 256 || ozaki_sme_run_team(ozaki_cpu_limit_threads(18), transpose, &work))
        transpose(0, 1, &work);
    return 0;
}

// Real panels use work stealing. Complex copies retain their contiguous per-worker slices.
template<bool real, class Copy>
static void copy_ranges(int rows, int cols, bool swap, Copy copy) {
    if (rows <= 0 || cols <= 0) return;
    if (size_t(rows) * cols < (real && !swap ? 65536u : 32768u) || cols < (real ? 16 : 8)) {
        copy(0, cols);
        return;
    }
    struct Work {
        int cols;
        Copy copy;
        std::atomic<int> next{0};
    } work{cols, copy};
    auto worker = [](int tid, int count, void *opaque) {
        auto &w = *static_cast<Work *>(opaque);
        if constexpr (real) {
            for (;;) {
                const int first = w.next.fetch_add(16, std::memory_order_relaxed);
                if (first >= w.cols) break;
                w.copy(first, std::min(first + 16, w.cols));
            }
        } else {
            w.copy(size_t(w.cols) * tid / count, size_t(w.cols) * (tid + 1) / count);
        }
    };
    if constexpr (real) {
        if (ozaki_cpu_sme_neon_available()) {
            int sme = 0, neon = 0;
            ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
            int nw = ozaki_cpu_limit_threads(std::min(18, sme + neon));
            if (nw >= 2 && !ozaki_sme_run_team(nw, worker, &work)) return;
        }
    } else if (!ozaki_sme_run_team(ozaki_cpu_limit_threads(18), worker, &work)) {
        return;
    }
    const size_t width = real ? (swap ? 16 : 32) : 1;
    ozaki_cpu_dispatch_apply((cols + width - 1) / width, ^(size_t c) {
        copy(c * width, std::min((c + 1) * width, size_t(cols)));
    });
}

template<class T>
void copy_columns(int rows, int cols, const T *src, size_t lds, T *dst, size_t ldd) {
    copy_ranges<SolverTraits<T>::real>(rows, cols, false, [=](int begin, int end) {
        for (int j = begin; j < end; ++j)
            std::memcpy(dst + j * ldd, src + j * lds, rows * sizeof(T));
    });
}

void pivot_copy(int rows, int cols, int k, double *a, size_t lda, const int *ipiv, double *dst, size_t ldd) {
    copy_ranges<true>(rows, cols, true, [=](int begin, int end) {
        for (int j = begin; j < end; ++j) {
            double *col = a + j * lda;
            for (int i = k; i < k + rows; ++i)
                if (i != ipiv[i]) std::swap(col[i], col[ipiv[i]]);
            std::memcpy(dst + j * ldd, col + k, rows * sizeof(double));
        }
    });
}

static inline bool range_all_finite_fast(const double *p, size_t len) {
#if defined(__APPLE__) && defined(__aarch64__)
    const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    uint64x2_t bad = vdupq_n_u64(0ULL);
    size_t i = 0;
    for (; i + 7 < len; i += 8) {
        const uint64x2_t v0 = vreinterpretq_u64_f64(vld1q_f64(p + i));
        const uint64x2_t v1 = vreinterpretq_u64_f64(vld1q_f64(p + i + 2));
        const uint64x2_t v2 = vreinterpretq_u64_f64(vld1q_f64(p + i + 4));
        const uint64x2_t v3 = vreinterpretq_u64_f64(vld1q_f64(p + i + 6));
        const uint64x2_t m0 = vceqq_u64(vandq_u64(v0, exp_mask), exp_mask);
        const uint64x2_t m1 = vceqq_u64(vandq_u64(v1, exp_mask), exp_mask);
        const uint64x2_t m2 = vceqq_u64(vandq_u64(v2, exp_mask), exp_mask);
        const uint64x2_t m3 = vceqq_u64(vandq_u64(v3, exp_mask), exp_mask);
        bad = vorrq_u64(bad, vorrq_u64(vorrq_u64(m0, m1), vorrq_u64(m2, m3)));
    }
    for (; i + 1 < len; i += 2) {
        const uint64x2_t v0 = vreinterpretq_u64_f64(vld1q_f64(p + i));
        bad = vorrq_u64(bad, vceqq_u64(vandq_u64(v0, exp_mask), exp_mask));
    }
    if ((vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1)) != 0ULL) {
        return false;
    }
    if (i < len && !std::isfinite(p[i])) {
        return false;
    }
    return true;
#else
    for (size_t i = 0; i < len; ++i) {
        if (!std::isfinite(p[i])) {
            return false;
        }
    }
    return true;
#endif
}

template<class T>
bool finite_matrix(int rows, int cols, const T *a, size_t ld, bool *chol_diag_finite) {
    constexpr bool real = SolverTraits<T>::real;
    const bool lower = chol_diag_finite != nullptr;
    const bool serial = lower || real ? rows < 512 : (size_t(rows) * cols < 65536 || cols < 32);
    const size_t chunks = (size_t(cols) + 31) / 32;
    const size_t tasks = lower && real ? std::min<size_t>(16, chunks) : chunks;
    std::atomic<bool> valid{true}, diagonal{true};
    auto scan = [&](size_t task) {
        for (size_t first = task * 32; first < size_t(cols); first += tasks * 32) {
            if (!valid.load(std::memory_order_relaxed)) break;
            for (size_t j = first; j < std::min(size_t(cols), first + 32); ++j) {
                const T *col = a + j * ld;
                const size_t start = lower ? j + 1 : 0;
                // Negative, NaN or non-real diagonal entries are reported by
                // the panel with a one-based index. Positive infinity is an input error.
                if (lower && !SolverTraits<T>::finite(col[j])) {
                    diagonal.store(false, std::memory_order_relaxed);
                    bool bad;
                    if constexpr (real) bad = col[j] > 0;
                    else bad = !std::isfinite(col[j].re) && col[j].re > 0 && col[j].im == 0;
                    if (bad) {
                        valid.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
                const size_t count = (rows - start) * (sizeof(T) / sizeof(double));
                if (!range_all_finite_fast(reinterpret_cast<const double *>(col + start), count)) {
                    valid.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        }
    };
    if (serial) {
        for (size_t task = 0; task < tasks; ++task) scan(task);
    } else {
        ozaki_cpu_dispatch_apply(tasks, ^(size_t task) { scan(task); });
    }
    if (lower) *chol_diag_finite = diagonal.load(std::memory_order_relaxed);
    return valid.load(std::memory_order_relaxed);
}

template bool finite_matrix(int, int, const double *, size_t, bool *);
template bool finite_matrix(int, int, const Complex *, size_t, bool *);
template void copy_columns(int, int, const double *, size_t, double *, size_t);
template void copy_columns(int, int, const Complex *, size_t, Complex *, size_t);

} // namespace ozaki_metal_solver_detail
