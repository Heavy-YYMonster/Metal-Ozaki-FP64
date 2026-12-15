#ifndef OZAKI_METAL_MXP_FACTOR_H
#define OZAKI_METAL_MXP_FACTOR_H

#include "ozaki_metal_mxp_cpu.h"
#include "ozaki_metal_mxp_gpu.h"

namespace __attribute__((visibility("hidden"))) ozaki {
namespace mxp {

// The first panel controls time to the first GPU update. Later steps taper
// as the CPU panel catches up with the shrinking quadratic GPU work.
template<class T>
struct Schedule {
    int n, user;
    bool apple10, lower;

    int minimum() const { return apple10 || n >= 1024 ? 128 : 64; }

    int block(int remaining) const {
        if (user > 0) return user;
        if (n <= 128) return remaining;
        if (n <= 512) return 64;
        if (n <= 1536) return 128;
        if (n <= 3072) return 256;
        if (!apple10) return remaining >= 2048 ? 384 : (remaining >= 1024 ? 256 : 128);
        if (n < 6144) return remaining >= 1536 ? 512 : 256;

        const bool first = remaining == n;
        if constexpr (planar<T>) {
            if (n >= 12288) {
                if (first) return lower ? 256 : 512;
                if (!lower) return remaining >= 1536 ? 512 : 256;
            }
            return remaining >= 2048 ? 512 : (remaining >= 1024 ? 384 : 256);
        }
        if (first) return lower ? 256 : 192;
        if (lower) {
            if (n < 12288) return remaining >= 4096 ? 640 : (remaining >= 2048 ? 512 : 256);
            if (remaining >= 6144) return 768;
            if (remaining >= 3584) return 512;
            return remaining >= 1792 ? 384 : 256;
        }
        if (n >= 12288) {
            if (remaining >= 10240) return 640;
            if (remaining >= 7680) return 512;
            if (remaining >= 5120) return 384;
            if (remaining >= 3072) return 256;
            return remaining >= 1280 ? 192 : 128;
        }
        if (remaining >= 4608) return 384;
        if (remaining >= 2048) return 256;
        return remaining >= 1024 ? 192 : 128;
    }

    int width(int remaining) const { return std::min(remaining, block(remaining)); }
    int swizzle() const { return apple10 ? (planar<T> && lower && n >= 8192 ? 4 : 3) : 2; }
};

struct Step {
    int k, width, next, rem, strip, right;
    bool overlap;
};

struct Factored {
    Panel panel;
    GpuMatrix inverse;
    Scale scale;
    int slot = 0;
    bool ready = false;
    bool left_applied = false;
    bool solved = false;
    Scale input;
};

struct Timer {
    double &total;
    uint64_t start = ozaki_mtl_now_ns();
    ~Timer() { total += elapsed(start); }
};

// Status 1 rejects a numerical guard, 2 retries with an FP32 arena.
// Negative results signal submission or allocation failure.
template<class T, class StorageT>
class Factor {
    using CPU = Cpu<T>;
    using View = Planes<typename StorageT::Element>;
    static constexpr bool z = planar<T>;
    static constexpr bool compact = StorageT::compact;
    static constexpr int reject = compact ? 2 : 1;
    const Runtime &rt;
    Schedule<T> schedule;
    Gpu<T> gpu;
    const int n, minimum, tile;
    const bool lower, allow, trtri;
    int *piv;
    Workspace<T> &ws;
    Scratch &scratch;
    Timings &time;
    View a;
    Panel diag;
    PanelStorage<T> tmp;
    mixed::PivotCycles cycles;
    uint32_t cycle_count = 0;

    Step step(int k, bool prepared) const {
        int width = schedule.width(n - k);
        // A short final real compact corner can stay FP32 until factored.
        if (!z && compact && !prepared && n - k - width < minimum) width = n - k;
        const int next = k + width;
        const int rem = n - next;
        const int strip = schedule.width(rem);
        return {k, width, next, rem, strip, rem - strip, rem - strip >= minimum};
    }

    int pad(int rows) const { return padded(rows, tile); }

    size_t packed(int rows, int k, bool three = false, bool rank = false) const {
        const int planes = !z ? 1 : !three ? 2 : (rank ? 4 : 3);
        return size_t(planes) * pad(rows) * padded(k) * packed_bytes(gpu.prec);
    }

    void clear_status(size_t bytes) {
        gpu.scales = scratch.scales;
        std::memset(gpu.scales.contents, 0, bytes);
    }

    bool valid(int slot) const {
        if constexpr (!z && compact) return !gpu.status(slot).max_bits;
        return !gpu.status(slot).bad_flag;
    }

    void count(int slot, int other = -1, int calls = 1) {
        if constexpr (z) {
            const auto &s = gpu.status(slot);
            if (!(s.max_r_bits || s.max_i_bits)) return;
            if (other < 0) time.count(s.use_3m, calls);
            else {
                const auto &b = gpu.status(other);
                if (b.max_r_bits || b.max_i_bits) time.count(s.use_3m && b.use_3m, calls);
            }
        }
    }

    bool wait(PendingCommand &cmd, uint64_t start, double concurrent = 0) {
        if (!cmd.cb) return true;
        double device_ms = -1;
        const bool ok = cmd.wait_ok(&device_ms);
        const double wall_ms = elapsed(start);
        time.gpu_trailing_ms += device_ms >= 0 ? device_ms : wall_ms;
        time.lookahead_overlap_ms += std::min(wall_ms, concurrent);
        return ok;
    }

    int upload(Step s) {
        cycle_count = cycles.build(s.k, s.next, piv);
        if (!cycle_count) return 0;
        const size_t offsets = sizeof(uint32_t) * cycles.offsets.size();
        const size_t rows = sizeof(uint32_t) * cycles.rows.size();
        if (!scratch.reserve(rt.dev, {{&scratch.offsets, offsets}, {&scratch.rows, rows}})) return -2;
        std::memcpy(scratch.offsets.contents, cycles.offsets.data(), offsets);
        std::memcpy(scratch.rows.contents, cycles.rows.data(), rows);
        return 0;
    }

    bool swap_gpu(Encoder enc, int left, int col, int width) const {
        return gpu.swap(enc, scratch.offsets, scratch.rows, cycle_count, 0, left, col, width);
    }

    int swap_sync(Step s, bool left_applied) {
        const int left = left_applied ? 0 : s.k;
        if (!left && !s.rem) return 0;
        Timer timer{time.cpu_swap_ms};
        if (!z && left + s.rem >= 512) {
            if (upload(s)) return -2;
            if (!cycle_count) return 0;
            PendingCommand cmd;
            const bool ok = submit(rt, cmd, [&](Encoder enc) {
                return swap_gpu(enc, left, s.next, s.rem);
            });
            return ok && cmd.wait_ok() ? 0 : -1;
        }
        if (left) CPU::template swap<StorageT>(left, a, s.k, s.next, piv);
        if (s.rem)
            CPU::template swap<StorageT>(s.rem, a.at(0, s.next), s.k, s.next, piv, s.next, diag.r);
        return 0;
    }

    bool eligible(Step s) const {
        if (!trtri) return false;
        if constexpr (!z) return s.rem >= minimum && s.width >= (compact ? 64 : 128);
        if (s.width < 256) return false;
        if (lower) return s.rem >= 1024;
        return compact ? s.overlap : s.right >= 1024;
    }

    // Optional complex inverse buffers must leave the ordinary TRSM path
    // usable under a tight scratch budget. The other slot can still be read
    // by a committed command when the next panel reaches this point.
    int invert(Step s, Factored &out) {
        const int ld = padded(s.width);
        const size_t bytes = size_t(ld) * s.width * sizeof(float);
        const int slot = out.slot;
        if (!scratch.reserve(rt.dev, {{&scratch.wr[slot], bytes},
                                     {&scratch.wi[slot], z ? bytes : 0}}, z)) return z ? 0 : -2;
        GpuMatrix w{scratch.wr[slot], scratch.wi[slot], ld};
        Maxima max;
        if (CPU::inverse(s.width, !lower, out.panel, w.view<float>(), 1e6, max, tmp)) return 0;
        out.scale = Scale::for_operand<T>(gpu.prec, max, allow);
        if (!out.scale.zero()) out.inverse = w;
        return 0;
    }

    void publish(Step s, Panel p) {
        if constexpr (compact) {
            for (int j = 0; j < s.width; ++j) {
                auto d = p.at(j, j);
                diag.r[s.k + j] = *d.r;
                if constexpr (z) diag.i[s.k + j] = lower ? 0.f : *d.i;
            }
        }
    }

    int panel(Step s, Factored &out, bool try_inverse, bool defer_diag = false) {
        const int rows = lower ? s.width : n - s.k;
        Panel p;
        {
            Timer timer{time.cpu_panel_ms};
            auto src = a.at(s.k, s.k);
            if constexpr (compact) {
                p = ws.panel.grow(padded(rows), s.width);
                if (!copy_panel<T, StorageT, true>(src, p, rows, s.width, lower,
                                                   lower ? diag.r + s.k : nullptr)) return 2;
                if (!z && !lower) {
                    for (int j = 0; j < s.width; ++j) *p.at(j, j).r = diag.r[s.k + j];
                }
            } else p = src;
            if (lower ? CPU::chol(s.width, p) : CPU::lu(rows, s.width, p, piv + s.k)) return 1;
            if constexpr (compact) {
                if (!defer_diag) publish(s, p);
                if (!copy_panel<T, StorageT, false>(src, p, rows, s.width, lower)) return 2;
            }
            if (!lower) for (int i = s.k; i < s.next; ++i) piv[i] += s.k;
        }
        out.panel = p;
        out.ready = true;
        if (!try_inverse || !eligible(s)) return 0;
        Timer timer{time.cpu_trsm_ms};
        return invert(s, out);
    }

    int lookahead(Step s, PendingCommand &cmd, uint64_t start, Factored &next,
                  bool try_inverse, bool apply_left) {
        const uint64_t cpu = ozaki_mtl_now_ns();
        const auto t = step(s.next, true);
        const int rc = panel(t, next, try_inverse, z && compact);
        // A classic update reads the packed L21. Its entire source is free
        // after the strip commits and completes. Apply these pivots once.
        if (!rc && apply_left) {
            Timer timer{time.cpu_swap_ms};
            CPU::template swap<StorageT>(s.next, a, t.k, t.next, piv);
            next.left_applied = true;
        }
        if (!wait(cmd, start, elapsed(cpu))) return -1;
        if (!rc && z && compact) publish(t, next.panel);
        return rc;
    }

    bool pack_inverse(Encoder enc, Step s, const Factored &f, bool three) const {
        const int mode = three ? (lower ? 3 : 1) : 0;
        return gpu.pack(enc, true, f.inverse, 0, 0, s.width, s.width, {scratch.wp, pad(s.width)},
                        padded(s.width), mode, f.scale, -1, true);
    }

    Product dynamic(Coefficients alpha, float beta, int slot, int second, int mask, int bad) const {
        Product op{alpha, beta};
        if constexpr (!z && compact) op.bad = bad;
        else {
            op.slot = slot;
            op.second = second;
            op.mask = gpu.prec == fp32 ? 0 : mask;
        }
        return op;
    }

    // LU with W = inv(L11). CB1 updates only the next strip. CB2 reuses W
    // and L21, and applies the same pivot cycles to the left and far right.
    int lu_inverse(Step s, const Factored &f, Factored &next) {
        const int w = s.width, kp = padded(w), wp = pad(w);
        const int first = s.overlap ? s.strip : s.rem;
        const int second = s.rem - first;
        const size_t nb0 = packed(first, w, allow), nb1 = packed(second, w, allow);
        const size_t status = (z ? 5 : 8) * Gpu<T>::stride;
        const bool dual = !z && compact && s.overlap && w == wp && w == kp;
        if (!scratch.reserve(rt.dev, {{&scratch.a, packed(s.rem, w, allow)},
                                      {&scratch.b[0], nb0}, {&scratch.b[1], nb1},
                                      {&scratch.u[0], dual ? nb0 : 0},
                                      {&scratch.u[1], dual ? nb1 : 0},
                                      {&scratch.wp, packed(w, w, f.scale.three)},
                                      {&scratch.scales, status}})) return -2;
        if (upload(s)) return -2;
        clear_status(status);
        const auto alpha = Coefficients::product(1, false, f.scale, {});
        if (!alpha.finite()) return reject;
        const Packed l{scratch.a, pad(s.rem)};
        auto encode = [&](Encoder enc, int part) {
            const int col = s.next + (part ? first : 0), width = part ? second : first;
            const int slot = part * 2 + 1, bad = 5 + part;
            const Packed b{scratch.b[part], pad(width)};
            const Packed u{dual ? scratch.u[part] : b.buf, b.rows};
            auto solve = dynamic(alpha, 0, z ? 0 : slot, z ? slot : -1, z ? 2 : 1, bad);
            if (dual) solve.dual = u.buf;
            const auto subtract = dynamic({-1, 1, -1, -1}, 1, 0, slot + 1, 3, bad);
            if (!swap_gpu(enc, part || !s.overlap ? s.k : 0, col, width)) return false;
            if (!part && (!pack_inverse(enc, s, f, f.scale.three) ||
                          !gpu.pack_panel(enc, true, s.next, s.k, s.rem, w, l, kp, 1, 0, allow)))
                return false;
            return gpu.pack_panel(enc, false, s.k, col, width, w, b, kp, 1, slot, f.scale.three) &&
                   gpu.multiply(enc, {scratch.wp, wp}, b, s.k, col, w, width, kp, solve) &&
                   (dual || gpu.pack_panel(enc, false, s.k, col, width, w, u, kp, 1, slot + 1, allow)) &&
                   gpu.multiply(enc, l, u, s.next, col, s.rem, width, kp, subtract);
        };
        PendingCommand strip, right;
        const auto start = ozaki_mtl_now_ns();
        if (!submit(rt, strip, [&](Encoder enc) { return encode(enc, 0); })) return -1;
        if (second && !submit(rt, right, [&](Encoder enc) { return encode(enc, 1); })) return -1;
        if (!wait(strip, start)) return -1;
        if constexpr (!z && compact) {
            if (!valid(5)) return 2;
        } else if (!valid(1) || !valid(2) || (!z && !valid(0))) return reject;
        if (!second) return 0;
        const int rc = lookahead(s, right, ozaki_mtl_now_ns(), next, true, false);
        if (rc < 0) return rc;
        if constexpr (!z && compact) {
            if (!valid(6)) return 2;
        } else if (!valid(0) || !valid(3) || !valid(4)) return reject;
        count(1);
        count(2, 0);
        count(3);
        count(4, 0);
        return rc;
    }

    int unpack(View src, int rows, int cols, PanelStorage<T> &storage, Panel &out,
               const float *diagonal = nullptr) {
        if constexpr (compact) {
            out = storage.grow(padded(rows), cols);
            return copy_panel<T, StorageT, true>(src, out, rows, cols, diagonal != nullptr, diagonal)
                ? 0 : 2;
        } else {
            out = src;
            return 0;
        }
    }

    int store(View dst, int rows, int cols, Panel src, bool triangle = false) {
        if constexpr (compact) {
            if (!copy_panel<T, StorageT, false>(dst, src, rows, cols, triangle)) return 2;
        }
        return 0;
    }

    int trsm(Step s, Panel l, int col, int width, Panel &out) {
        Timer timer{time.cpu_trsm_ms};
        const int rows = lower ? s.rem : s.width;
        const auto src = a.at(lower ? s.next : s.k, col);
        if (unpack(src, rows, width, ws.strip, out)) return 2;
        if (lower ? CPU::right(rows, width, l, out) : CPU::left(rows, width, l, out)) return 1;
        return store(src, rows, width, out);
    }

    int small(Step s, const Factored &f) {
        const int w = s.width, r = s.rem;
        if constexpr (compact && !z) {
            // The panel arrived by lookahead. Restore its rounded off-diagonal
            // entries and its unrounded diagonal before the last CPU update.
            auto src = a.at(s.k, s.k);
            const int size = w + r;
            Panel p;
            if (unpack(src, size, size, tmp, p, lower ? diag.r + s.k : nullptr)) return 2;
            if (!lower) for (int j = 0; j < size; ++j) *p.at(j, j).r = diag.r[s.k + j];
            auto l = p.at(w, 0), u = p.at(0, w), c = p.at(w, w);
            {
                Timer timer{time.cpu_trsm_ms};
                if (lower ? CPU::right(r, w, p, l) : CPU::left(w, r, p, u)) return 1;
            }
            Timer timer{time.cpu_panel_ms};
            if (lower) {
                if (CPU::rank_k(r, w, l, c) || CPU::chol(r, c)) return 1;
            } else if (CPU::gemm(r, r, w, l, u, c)) return 1;
            for (int j = 0; j < r; ++j) diag.r[s.next + j] = *c.at(j, j).r;
            return lower ? store(src, size, size, p, true) : store(src.at(0, w), size, r, u);
        }
        Panel x, c;
        const int rc = trsm(s, f.panel, lower ? s.k : s.next, lower ? w : r, x);
        if (rc) return rc;
        Timer timer{time.cpu_panel_ms};
        if (compact && lower && unpack(a.at(s.next, s.k), r, w, ws.strip, x)) return 2;
        const auto dst = a.at(s.next, s.next);
        if (unpack(dst, r, r, tmp, c, compact && lower ? diag.r + s.next : nullptr)) return 2;
        if (lower ? CPU::rank_k(r, w, x, c) : CPU::gemm(r, r, w, f.panel.at(w, 0), x, c))
            return 1;
        if (compact && lower) for (int j = 0; j < r; ++j) diag.r[s.next + j] = *c.at(j, j).r;
        return store(dst, r, r, c, lower);
    }

    template<class Format = Float>
    bool scale(Planes<typename Format::Element> p, int rows, int cols, bool three, Scale &out) {
        Maxima peak;
        if (!scan<T, Format>(p, rows, cols, peak)) return false;
        out = Scale::for_operand<T>(gpu.prec, peak, three);
        return true;
    }

    // For FP32 planar storage only, the strip TRSM is on the CPU, but the
    // right side can still use W. Its output scale is known only on the GPU.
    bool lu_right_inverse(Encoder enc, Step s, const Factored &f, Scale left, Scale input) {
        const int w = s.width, col = s.next + s.strip, kp = padded(w);
        const Packed b{scratch.b[1], pad(s.right)};
        const Product op{Coefficients::product(1, false, f.scale, input), 0, input.three};
        if (!pack_inverse(enc, s, f, op.three) ||
            !gpu.pack(enc, false, gpu.matrix, s.k, col, s.right, w, b, kp, op.three, input) ||
            !gpu.multiply(enc, {scratch.wp, pad(w)}, b, s.k, col, w, s.right, kp, op)) return false;
        time.count(op.three);
        if (!gpu.reduce(enc, s.k, col, w, s.right, left.three, 0)) return false;
        if (left.zero()) return true;
        const auto sub = dynamic(Coefficients::product(-1, false, left, {}), 1, 0, -1, 1, 0);
        return gpu.pack(enc, false, gpu.matrix, s.k, col, s.right, w, b, kp, 1, {}, 0) &&
               gpu.multiply(enc, {scratch.a, pad(s.rem)}, b, s.next, col, s.rem, s.right, kp, sub);
    }

    bool lu_update(Encoder enc, Step s, Scale l, Scale u, int part) {
        const int w = s.width, kp = padded(w);
        const int col = part ? s.next + s.strip : s.next;
        const int cols = part ? s.right : (s.overlap ? s.strip : s.rem);
        const Packed x{scratch.a, pad(s.rem)}, y{scratch.b[part], pad(cols)};
        if (!part && !gpu.pack(enc, true, gpu.matrix, s.next, s.k, s.rem, w, x, kp, l.three, l))
            return false;
        if (l.zero() || u.zero()) return true;
        const Product op{Coefficients::product(-1, false, l, u), 1, u.three};
        if (!gpu.pack(enc, false, gpu.matrix, s.k, col, cols, w, y, kp, op.three, u) ||
            !gpu.multiply(enc, x, y, s.next, col, s.rem, cols, kp, op)) return false;
        if constexpr (z) time.count(op.three);
        return true;
    }

    int lu_classic(Step s, Factored &f, Factored &next) {
        const int w = s.width;
        const int cols = s.overlap ? s.strip : s.rem, far = s.rem - cols;
        const int col = s.next + cols;
        Panel u;
        const int rc = trsm(s, f.panel, s.next, cols, u);
        if (rc) return rc;
        Scale l, us;
        if (!scale(f.panel.at(w, 0), s.rem, w, allow, l) || !scale(u, w, cols, l.three, us) ||
            !Coefficients::product(-1, false, l, us).finite()) return compact && !far ? 2 : 1;
        if (!far && (l.zero() || us.zero())) return 0;
        if (!far) l.three = us.three;
        if (!scratch.reserve(rt.dev, {{&scratch.a, packed(s.rem, w, l.three)},
                                      {&scratch.b[0], packed(cols, w, far ? allow : us.three)},
                                      {&scratch.b[1], packed(far, w, allow)}})) return -2;

        bool want_inverse = z && !compact && far && eligible(s);
        if (want_inverse) {
            const size_t bytes = size_t(padded(w)) * w * sizeof(float);
            want_inverse = scratch.reserve(rt.dev, {{&scratch.wr[f.slot], bytes},
                                                    {&scratch.wi[f.slot], bytes},
                                                    {&scratch.wp, packed(w, w, allow)},
                                                    {&scratch.scales, sizeof(ZGpuScale)}}, true);
        }
        if (compact && far) ws.strip.grow(padded(w), far);
        Scale ur;
        int cpu_rc = 0;
        uint64_t cpu_start = 0, cpu_end = 0;
        auto prepare_right = [&] {
            cpu_start = ozaki_mtl_now_ns();
            try {
                if (want_inverse) {
                    Timer timer{time.cpu_trsm_ms};
                    cpu_rc = invert(s, f);
                    if (!cpu_rc && f.inverse.r &&
                        !scale<StorageT>(a.at(s.k, col), w, far, f.scale.three, ur)) cpu_rc = 1;
                } else cpu_rc = trsm(s, f.panel, col, far, u);
            } catch (...) {
                cpu_rc = -2;
            }
            cpu_end = ozaki_mtl_now_ns();
        };
        // The CPU touches only right-hand columns, disjoint from the GPU
        // strip and from L21. Join even when the command cannot be encoded.
        mixed::GroupJoin join;
        if (far >= 128 && ozaki_cpu_thread_budget() > 1) join.group = dispatch_group_create();
        if (join.group) {
            const auto profile = ozaki_cpu_current_profile();
            const auto qos = profile == OZAKI_RESOURCE_PROFILE_BACKGROUND ? QOS_CLASS_UTILITY : QOS_CLASS_USER_INITIATED;
            dispatch_group_async(join.group, dispatch_get_global_queue(qos, 0), ^{
                const OzakiCpuScope cpu(profile);
                prepare_right();
            });
        }
        PendingCommand strip;
        const auto start = ozaki_mtl_now_ns();
        if (!submit(rt, strip, [&](Encoder enc) { return lu_update(enc, s, l, us, 0); }) ||
            !wait(strip, start)) return -1;
        if (!far) return 0;
        if (join.group) {
            const auto finish = ozaki_mtl_now_ns();
            join.wait();
            const auto lo = std::max(start, cpu_start), hi = std::min(finish, cpu_end);
            if (lo < hi) time.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(hi - lo);
        } else prepare_right();
        if (cpu_rc) return cpu_rc;

        const bool use_inverse = want_inverse && f.inverse.r &&
                                 Coefficients::product(1, false, f.scale, ur).finite();
        if (!use_inverse) {
            if (want_inverse && trsm(s, f.panel, col, far, u)) return 1;
            if (!scale<StorageT>(a.at(s.k, col), w, far, l.three, ur) ||
                !Coefficients::product(-1, false, l, ur).finite()) return reject;
        }
        PendingCommand right;
        const bool launch = !ur.zero() && (use_inverse || !l.zero());
        if (use_inverse) clear_status(sizeof(ZGpuScale));
        const auto right_start = ozaki_mtl_now_ns();
        if (launch && !submit(rt, right, [&](Encoder enc) {
            return use_inverse ? lu_right_inverse(enc, s, f, l, ur) : lu_update(enc, s, l, ur, 1);
        })) return -1;
        const int status = lookahead(s, right, right_start, next, false, !compact);
        if (status) return status;
        if (use_inverse && launch) {
            if (!valid(0)) return 1;
            if (!l.zero()) count(0);
        }
        return 0;
    }

    // The split Cholesky update packs the inverse once. Only the top L21
    // and PP are needed by the next diagonal factorization. Bottom L21, RP
    // and RR stay together in the second command.
    int chol_split(Step s, const Factored &f, Factored &next) {
        const int first = s.overlap ? s.strip : s.rem;
        const int second = s.rem - first;
        const int w = s.width, kp = padded(w);
        const int rows = z ? std::max(pad(s.rem), first + pad(second)) : pad(first) + pad(second);
        const size_t status = (z ? (second ? 4 : 2) : 8) * Gpu<T>::stride;
        if (!scratch.reserve(rt.dev, {{&scratch.a, packed(rows, w, allow, true)},
                                      {&scratch.b[0], z && second ? packed(first, w, allow, true) : 0},
                                      {&scratch.wp, packed(w, w, f.scale.three)},
                                      {&scratch.scales, status}})) return -2;
        clear_status(status);
        const auto alpha = Coefficients::product(1, true, {}, f.scale);
        if (!alpha.finite()) return reject;
        const Packed top{z && second ? scratch.b[0] : scratch.a, pad(first)};
        const Packed bottom{scratch.a, pad(second), z ? 0 : pad(first)};
        auto encode = [&](Encoder enc, int part) {
            const int row = s.next + (part ? first : 0), size = part ? second : first;
            const auto b = part ? bottom : top;
            const int slot = part * 2, bad = 5 + part;
            auto solve = dynamic(alpha, 0, slot, z ? 0 : -1, 1, bad);
            solve.conjugate = true;
            auto rank = dynamic({-1, -1, 0, -1}, 1, slot + 1, -1, 1, bad);
            if (!part && !z && !pack_inverse(enc, s, f, false)) return false;
            if (!gpu.pack_panel(enc, true, row, s.k, size, w, b, kp, 1, slot, f.scale.three))
                return false;
            if (!part && z && !pack_inverse(enc, s, f, f.scale.three)) return false;
            if (!gpu.multiply(enc, b, {scratch.wp, pad(w)}, row, s.k, size, w, kp, solve) ||
                !gpu.pack_panel(enc, true, row, s.k, size, w, b, kp, 2, slot + 1, allow))
                return false;
            if (part) {
                auto cross = dynamic({-1, -1, 1, -1}, 1, 3, 1, 3, bad);
                cross.conjugate = true;
                cross.auxiliary = 3;
                if (!gpu.multiply(enc, b, top, row, s.next, size, first, kp, cross)) return false;
            }
            return gpu.rank_k(enc, b, row, size, kp, rank);
        };
        PendingCommand pp, rr;
        const auto start = ozaki_mtl_now_ns();
        if (!submit(rt, pp, [&](Encoder enc) { return encode(enc, 0); })) return -1;
        if (second && !submit(rt, rr, [&](Encoder enc) { return encode(enc, 1); })) return -1;
        if (!wait(pp, start)) return -1;
        if constexpr (!z && compact) {
            if (!valid(5)) return 2;
        } else if (!valid(0) || !valid(1)) return reject;
        count(0);
        count(1);
        if (!second) return 0;
        const int rc = lookahead(s, rr, ozaki_mtl_now_ns(), next, true, false);
        if (rc < 0) return rc;
        if constexpr (!z && compact) {
            if (!valid(6)) return 2;
        } else if (!valid(2) || !valid(3)) return reject;
        count(2);
        count(3, 1); // RP needs both the top and bottom to be eligible for 3M.
        count(3);
        return rc;
    }

    int chol_solve(Step s, Factored &f) {
        if (f.inverse.r) {
            if (scale<StorageT>(a.at(s.next, s.k), s.rem, s.width, f.scale.three, f.input)) {
                f.solved = true;
                return 0;
            }
            f.inverse = {};
        }
        Panel l;
        const int rc = trsm(s, f.panel, s.k, s.width, l);
        f.solved = !rc;
        return rc;
    }

    // The full-column path packs L21 once. With FP32 residency the first
    // command also computes RP, so the CPU can use that column during RR.
    // Compact planar storage keeps RP in the second command and defers TRSM.
    int chol_column(Step s, Factored &f, Factored &next) {
        if (!f.solved) {
            const int rc = chol_solve(s, f);
            if (rc) return rc;
        }
        const bool inverse = f.inverse.r != nil;
        const int w = s.width, kp = padded(w), first = s.overlap ? s.strip : s.rem;
        const int rows = std::max(pad(s.rem), first + (s.overlap ? pad(s.right) : 0));
        const size_t bytes = size_t(rows) * kp * packed_bytes(gpu.prec) * (z ? (allow ? 4 : 2) : 1);
        if (!scratch.reserve(rt.dev, {{&scratch.a, bytes},
                                      {&scratch.wp, inverse ? packed(w, w, f.input.three) : 0},
                                      {&scratch.scales, inverse ? sizeof(ZGpuScale) : 0}})) return -2;
        const Packed top{scratch.a, rows}, bottom{scratch.a, rows, first};
        Scale l;
        Product rank{{-1, -1, 0, -1}, 1}, cross{{-1, -1, 1, -1}, 1};
        if (inverse) {
            clear_status(sizeof(ZGpuScale));
            rank = dynamic(rank.alpha, 1, 0, -1, 1, 0);
            cross = dynamic(cross.alpha, 1, 0, -1, 1, 0);
            cross.self = true;
        } else {
            if (!scale<StorageT>(a.at(s.next, s.k), s.rem, w, allow, l)) return reject;
            if (l.zero()) return 0;
            rank.three = cross.three = l.three;
            rank.alpha = cross.alpha = Coefficients::product(-1, true, l, l);
            if (!rank.alpha.finite()) return reject;
        }
        cross.conjugate = true;
        cross.auxiliary = 3;
        auto rp = [&](Encoder enc) {
            return gpu.multiply(enc, bottom, top, s.next + first, s.next, s.right, first, kp, cross);
        };
        auto encode_head = [&](Encoder enc) {
            if (inverse) {
                const Product op{Coefficients::product(1, true, f.input, f.scale), 0, f.input.three, true};
                if (!gpu.pack(enc, true, gpu.matrix, s.next, s.k, s.rem, w, top, kp, op.three, f.input) ||
                    !pack_inverse(enc, s, f, op.three) ||
                    !gpu.multiply(enc, top, {scratch.wp, pad(w)}, s.next, s.k, s.rem, w, kp, op) ||
                    !gpu.pack_panel(enc, true, s.next, s.k, s.rem, w, top, kp, 2, 0, allow))
                    return false;
                time.count(op.three);
            } else if (!gpu.pack(enc, true, gpu.matrix, s.next, s.k, s.rem, w, top, kp,
                                 l.three ? 2 : 0, l)) return false;
            return gpu.rank_k(enc, top, s.next, first, kp, rank) &&
                   (compact || !s.overlap || rp(enc));
        };
        auto encode_tail = [&](Encoder enc) {
            return (!compact || rp(enc)) &&
                   gpu.rank_k(enc, bottom, s.next + first, s.right, kp, rank);
        };

        PendingCommand head, tail;
        const auto start = ozaki_mtl_now_ns();
        if (!submit(rt, head, encode_head)) return -1;
        if (compact && s.overlap && !submit(rt, tail, encode_tail)) return -1;
        if (!wait(head, start)) return -1;
        if (inverse && !valid(0)) return 1;
        if constexpr (z) {
            if (inverse) count(0);
            else time.count(l.three);
        }
        if (!s.overlap) return 0;
        const auto tail_start = ozaki_mtl_now_ns();
        if (!compact && !submit(rt, tail, encode_tail)) return -1;
        int rc = 0;
        if constexpr (compact) {
            rc = lookahead(s, tail, tail_start, next, true, false);
        } else {
            const auto cpu = ozaki_mtl_now_ns();
            const auto t = step(s.next, true);
            rc = panel(t, next, z);
            if (!rc) rc = chol_solve(t, next);
            if (!wait(tail, tail_start, elapsed(cpu))) return -1;
        }
        if constexpr (z) {
            // The cross product and trailing rank-k update share the same panel.
            if (inverse) count(0, -1, 2);
            else time.count(l.three, 2);
        }
        return rc;
    }

    int advance(Step s, Factored &current, Factored &next) {
        if (!current.ready) {
            const int rc = panel(s, current, !z || compact || lower);
            if (rc) return rc;
        }
        const bool inverse = current.inverse.r != nil;
        if (!lower) {
            if (inverse && (s.overlap || (compact && !z))) return lu_inverse(s, current, next);
            const int rc = swap_sync(s, current.left_applied);
            if (rc) return rc;
        }
        if (!s.rem) return 0;
        if (s.rem < minimum) return small(s, current);
        if (lower && inverse && (!z || compact)) return chol_split(s, current, next);
        if constexpr (compact && !z) return 2;
        return lower ? chol_column(s, current, next) : lu_classic(s, current, next);
    }

public:
    Factor(const Runtime &runtime, const Pipelines &pipes, int prec, int size, int nb,
           bool chol, bool allow_3m, int *ipiv, Workspace<T> &work, Timings &timings)
        : rt(runtime), schedule{size, nb, bool(rt.supports_apple10), chol},
          gpu{pipes, pipes.select(prec), prec, schedule.swizzle(), compact, work.arena.matrix, nil},
          n(size), minimum(schedule.minimum()), tile(pipes.tile.width), lower(chol),
          allow(z && allow_3m),
          trtri(!work.scratch.no_inverse &&
                mixed::bool_env(z ? "OZAKI_ZMXP_TRTRI" : (lower ? "OZAKI_MXP_CHOL_TRTRI" : "OZAKI_MXP_TRTRI"),
                                schedule.apple10 || (!z && compact))),
          piv(ipiv), ws(work), scratch(work.scratch), time(timings),
          a(gpu.matrix.template view<typename StorageT::Element>()), diag(gpu.matrix.diag()) {}

    int run() {
        if (!lower && (!z || compact)) cycles.init(n);
        Factored current;
        for (int k = 0; k < n;) {
            const auto s = step(k, current.ready);
            Factored next;
            next.slot = z && !compact ? 0 : current.slot ^ 1;
            const int rc = advance(s, current, next);
            if (rc) return rc;
            if (compact && !z && lower && s.rem < minimum) break;
            current = next;
            k = s.next;
        }
        return 0;
    }
};

} // namespace mxp
} // namespace ozaki
#endif
