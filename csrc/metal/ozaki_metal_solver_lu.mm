#include "ozaki_metal_solver_workspace.h"
#include "../sme/ozaki_sme_zpanel.h"
#include <vector>

namespace __attribute__((visibility("hidden"))) ozaki_metal_solver_detail {

struct Panel {
    int first, end;
};

// Delayed left swaps touch only completed panels. Compress identity pivots
// once and reuse that list for all disjoint 16-column chunks.
struct SwapBatch {
    struct Chunk {
        int first, end, pivot;
    };
    double *a;
    size_t ld;
    std::vector<int> rows, pivots;
    std::vector<Chunk> chunks;
    std::atomic<size_t> cursor{0};

    void apply(size_t index) const {
        const auto &chunk = chunks[index];
        const auto *act_i = rows.data();
        const auto *act_p = pivots.data();
        const int s0 = chunk.pivot;
        const int s1 = int(rows.size());
        int c = chunk.first;
        for (; c + 3 < chunk.end; c += 4) {
            double *c0 = a + static_cast<size_t>(c + 0) * ld;
            double *c1 = a + static_cast<size_t>(c + 1) * ld;
            double *c2 = a + static_cast<size_t>(c + 2) * ld;
            double *c3 = a + static_cast<size_t>(c + 3) * ld;
            for (int s = s0; s < s1; ++s) {
                if (s + 4 < s1) {
                    const int pf = act_p[s + 4];
                    __builtin_prefetch(c0 + pf, 1, 0);
                    __builtin_prefetch(c1 + pf, 1, 0);
                    __builtin_prefetch(c2 + pf, 1, 0);
                    __builtin_prefetch(c3 + pf, 1, 0);
                }
                const int i = act_i[s];
                const int p = act_p[s];
                std::swap(c0[i], c0[p]);
                std::swap(c1[i], c1[p]);
                std::swap(c2[i], c2[p]);
                std::swap(c3[i], c3[p]);
            }
        }
        for (; c < chunk.end; ++c) {
            double *col = a + static_cast<size_t>(c) * ld;
            for (int s = s0; s < s1; ++s) {
                if (s + 4 < s1) {
                    __builtin_prefetch(col + act_p[s + 4], 1, 0);
                }
                const int i = act_i[s];
                const int p = act_p[s];
                const double tmp = col[i];
                col[i] = col[p];
                col[p] = tmp;
            }
        }

    }

    static void worker(int, int, void *opaque) {
        auto *batch = static_cast<SwapBatch *>(opaque);
        for (;;) {
            const auto index = batch->cursor.fetch_add(1, std::memory_order_relaxed);
            if (index >= batch->chunks.size()) return;
            batch->apply(index);
        }
    }

    void run(const std::vector<Panel> &panels, int dim, const int *ipiv) {
        const int first = panels.front().end;
        std::vector<int> prefix(size_t(dim - first) + 1);
        rows.reserve(dim - first);
        pivots.reserve(dim - first);
        for (int i = first; i < dim; ++i) {
            if (ipiv[i] != i) {
                rows.push_back(i);
                pivots.push_back(ipiv[i]);
            }
            prefix[i - first + 1] = int(rows.size());
        }
        size_t operations = 0;
        for (auto p : panels) {
            const int pivot = prefix[p.end - first];
            if (pivot == int(rows.size())) continue;
            operations += (p.end - p.first) * (rows.size() - pivot);
            for (int c = p.first; c < p.end; c += 16)
                chunks.push_back({c, std::min(c + 16, p.end), pivot});
        }
        if (operations < 65536 || chunks.size() < 2) {
            for (size_t i = 0; i < chunks.size(); ++i) apply(i);
            return;
        }
        if (ozaki_cpu_sme_neon_available()) {
            int sme = 0, neon = 0;
            ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
            const int count = ozaki_cpu_limit_threads(std::min(18, sme + neon));
            if (count >= 2 && !ozaki_sme_run_team(count, worker, this)) return;
        }
        ozaki_cpu_dispatch_apply(chunks.size(), ^(size_t i) { apply(i); });
    }
};

static void apply_left(Factor<double> &f, const std::vector<Panel> &panels) {
    try {
        SwapBatch batch{f.a, size_t(f.ld), {}, {}, {}};
        batch.run(panels, f.n, f.ipiv);
    } catch (const std::bad_alloc &) {
        // Allocation failed before any swap. Replay directly without scratch.
        for (auto p : panels) {
            for (int c = p.first; c < p.end; ++c) {
                auto *col = f.at(0, c);
                for (int i = p.end; i < f.n; ++i)
                    if (i != f.ipiv[i]) std::swap(col[i], col[f.ipiv[i]]);
            }
        }
    }
}

static bool async_job_ran_on_gpu(
    const ozaki_metal_gemm_options_t &gemm_opts,
    const ozaki_metal_gemm_info_t &wait_info) {
    return (wait_info.actual_backend == OZAKI_BACKEND_METAL) &&
           (wait_info.profile.actual_crt_backend == OZAKI_METAL_GPU) &&
           (gemm_opts.schedule == OZAKI_METAL_FULL_MATRIX) &&
           (gemm_opts.collect_timeline != OZAKI_METAL_TIMELINE_STAGES);
}

static double compute_async_overlap_ms(
    bool ran_async_gpu,
    const ozaki_metal_gemm_info_t &wait_info,
    uint64_t t_gpu_submit,
    uint64_t t_cpu_start,
    uint64_t t_cpu_end,
    uint64_t t_gpu_wait_end) {
    if (!ran_async_gpu || t_cpu_end <= t_cpu_start) {
        return 0.0;
    }
    const auto &profile = wait_info.profile;
    const auto *evt = profile.events;
    if (evt && std::min(profile.event_count, profile.event_capacity) > 0 &&
        profile.gpu_timeline_comparable &&
        evt->source == OZAKI_METAL_TIME_GPU_COMMAND_BUFFER &&
        evt->end_ms > evt->start_ms) {
            const double total_ms = wait_info.profile.native_total_ms;
        const double cpu_s_ms = total_ms - ozaki_mtl_ns_to_ms(t_gpu_wait_end - t_cpu_start);
        const double cpu_e_ms = total_ms - ozaki_mtl_ns_to_ms(t_gpu_wait_end - t_cpu_end);
        const double ov_s = std::max(cpu_s_ms, evt->start_ms);
        const double ov_e = std::min(cpu_e_ms, evt->end_ms);
        return (ov_e > ov_s) ? (ov_e - ov_s) : 0.0;
    }
    const uint64_t ov_start = std::max(t_cpu_start, t_gpu_submit);
    const uint64_t ov_end   = std::min(t_cpu_end, t_gpu_wait_end);
    return (ov_end > ov_start) ? ozaki_mtl_ns_to_ms(ov_end - ov_start) : 0.0;
}


struct Interval {
    uint64_t start = 0, end = 0;
    void begin() { start = ozaki_mtl_now_ns(); }
    void finish() { end = ozaki_mtl_now_ns(); }
    double ms() const { return ozaki_mtl_ns_to_ms(end - start); }
    double shared(const Interval &other) const { return overlap(start, end, other.start, other.end); }
};

struct Inverse {
    int k = -1, width = 0, rc = 1, slot = 0;
};

template<class T>
struct LuStep {
    static constexpr bool real = SolverTraits<T>::real;
    using GemmInfo = typename SolverTraits<T>::GemmInfo;

    Factor<T> &f;
    const int k, jb, next, rows, cols, strip, right, tail;
    const bool ahead, gpu_strip;
    bool pending;
    Inverse &prepared;
    typename Factor<T>::Lease lease;

    int next_info = 0;
    bool early = false;
    Interval panel_time, u12_time;
    OzakiAsyncJoin panel_join;

    LuStep(Factor<T> &factor, int dim, int start, bool swaps_pending, Inverse &inv)
        : f(factor), k(start), jb(f.ro.step(false, dim, k, f.policy.fp32)),
          next(k + jb), rows(f.m - next), cols(f.n - next),
          strip(f.ro.step(false, dim, next, f.policy.fp32)), right(next + strip), tail(cols - strip),
          ahead(f.ro.lookahead && f.buf && f.ro.gpu(rows, tail, jb)),
          gpu_strip(ahead && f.ro.gpu(rows, strip, jb)),
          pending(swaps_pending), prepared(inv), lease(f.ctx), panel_join(f.worker) {}

    int panel(int start, int width, bool allow_fp32 = true) {
        const int height = f.m - start;
        auto *a = f.at(start, start);
        auto *pivots = f.ipiv + start;
        int rc = 1;
        if (allow_fp32 && f.policy.fp32 && height >= 64 && width >= 32) {
            rc = f.guarded_panel(false, [&] {
                if constexpr (real)
                    return ozaki_sme_neon_dgetrf_panel_fp32_guarded(height, width, a, f.ld, pivots);
                else
                    return ozaki_sme_neon_zgetrf_panel_fp32_guarded(height, width, a, f.ld, pivots);
            });
        }
        if (rc > 0) {
            if constexpr (real) rc = cpu(f.ro.panel_backend).getrf(height, width, a, f.ld, pivots);
            else rc = ozaki_sme_neon_zgetrf_panel(height, width, a, f.ld, pivots);
        }
        return real && rc < 0 ? -1 : rc;
    }

    void next_panel(bool allow_fp32 = true) {
        panel_time.begin();
        next_info = panel(next, strip, allow_fp32);
        panel_time.finish();
    }

    int swap(int begin, int width, int first, int last) {
        const auto start = ozaki_mtl_now_ns();
        int rc;
        if constexpr (real)
            rc = cpu(f.ro.panel_backend).laswp(width, f.at(0, begin), f.ld, first, last, f.ipiv);
        else
            rc = ozaki_sme_neon_zlaswp(width, f.at(0, begin), f.ld, first, last, f.ipiv);
        f.prof.cpu_swap_ms += elapsed(start);
        return rc;
    }

    int solve(int row, int height, int col, int width) {
        const auto start = ozaki_mtl_now_ns();
        int rc;
        if constexpr (real)
            rc = cpu(f.ro.panel_backend).lower_unit(height, width, f.at(row, row), f.ld, f.at(row, col), f.ld);
        else
            rc = ozaki_sme_neon_ztrsm_left_lower_unit(height, width, f.at(row, row), f.ld, f.at(row, col), f.ld);
        f.prof.cpu_trsm_ms += elapsed(start);
        return real && rc ? -1 : rc;
    }

    bool rejected(int rc, int row, int col, int height, int width, int inner) const {
        if constexpr (!real) return rc == OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
        return rc == -1 && (!finite_matrix(height, inner, f.at(row, k), f.ld) ||
                            !finite_matrix(inner, width, f.at(k, col), f.ld) ||
                            !finite_matrix(height, width, f.at(row, col), f.ld));
    }

    int cpu_rect(int row, int col, int height, int width, int inner) {
        const int rc = f.cpu_update(height, width, inner, f.at(row, k), f.at(k, col), f.at(row, col));
        if (!rc) ++f.prof.trailing_cpu_calls;
        return rc;
    }

    int sync_update(int row, int col, int height, int width, int inner, bool metal) {
        if (metal) {
            bool nf = false;
            GemmInfo gi{};
            const auto start = ozaki_mtl_now_ns();
            int rc;
            if constexpr (real) {
                rc = ozaki_metal_dgemm_blas_buffers_sync(f.ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        height, width, inner, -1, f.view(row, k), f.view(k, col), 1, f.view(row, col),
                        &f.gemm, nullptr, f.known_finite, &nf);
            } else {
                rc = ozaki_metal_zgemm_blas_buffers_sync(f.ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        width, height, inner, {-1, 0}, f.view(k, col), f.view(row, k), {1, 0}, f.view(row, col),
                        &f.gemm, &gi, f.known_finite, &nf);
            }
            if (!rc) {
                f.count_gpu(start, nf, gi);
                return 0;
            }
            if (!rejected(rc, row, col, height, width, inner)) return rc;
        }
        if (metal || real) f.known_finite = false;
        return cpu_rect(row, col, height, width, inner);
    }

    // The next column strip and U12 to its right occupy disjoint storage.
    // Keep the encoding lease only when no intervening GPU solve will need it.
    int update_strip(bool reuse, Interval &time) {
        if (!gpu_strip) return 1;
        GemmInfo gi{};
        bool nf = false;
        time.begin();
        const int rc = f.update_strip(lease, OZAKI_NO_TRANS, rows, strip, jb,
                f.view(next, k), f.view(k, next), f.view(next, next), reuse, gi, nf);
        time.finish();
        if (!rc) f.count_gpu(time.start, nf, gi, time.end);
        else if (rejected(rc, next, next, rows, strip, jb)) return 1;
        return rc;
    }

    bool reuse() const { return !real || (f.ro.fast() && f.ro.apple10 && f.n >= 4096); }

    int standard(bool solved) {
        if (!ahead) {
            if (!solved) {
                if (int rc = solve(k, jb, next, cols)) return rc;
            }
            if (!rows) return 0;
            return sync_update(next, next, rows, cols, jb, f.buf && f.ro.gpu(rows, cols, jb));
        }
        const bool split = !solved && (!real || (gpu_strip && tail >= 1024 &&
                                                f.ld % 16 == 0 && right % 16 == 0));
        if (!solved) {
            if (int rc = solve(k, jb, next, split ? strip : cols)) return rc;
        }
        int top = jb;
        if constexpr (real) {
            bool eligible = f.ro.apple10 && f.ro.s <= 12 && tail >= 4096 && jb >= 768;
#ifdef OZAKI_ENABLE_TEST_HOOKS
            if (test_split_min > 0) eligible = tail >= test_split_min && jb >= 128;
#endif
            if (split && f.ro.fast() && eligible) top = (jb / 2) & ~63;
        }

        Interval cpu_time, gpu_time;
        int trsm_rc = 0;
        auto solve_right = [&] {
            cpu_time.begin();
            trsm_rc = solve(k, top, right, tail);
            cpu_time.finish();
        };
        OzakiAsyncJoin join(f.worker);
        const bool started = split && gpu_strip && join.launch(solve_right);
        int rc = update_strip(reuse() && top == jb, gpu_time);
        join.wait();
        if (started && !rc) f.prof.lookahead_overlap_ms += cpu_time.shared(gpu_time);
        if (!real && rc < 0) return rc;
        if (split && !started) solve_right();
        if (trsm_rc) return trsm_rc;
        if (rc < 0) return rc;
        if (real && top < jb) {
#ifdef OZAKI_ENABLE_TEST_HOOKS
            ++test_splits;
#endif
            const int bottom = jb - top;
            if (int err = sync_update(k + top, right, bottom, tail, top, true)) return err;
            if (int err = solve(k + top, bottom, right, tail)) return err;
        }
        if (rc) {
            if (real || gpu_strip) f.known_finite = false;
            if (int err = cpu_rect(next, next, rows, strip, jb)) return err;
        }
        return 0;
    }

    void precompute(int slot, bool pipelined, uint64_t submit);
    int real_inverse(const Inverse *cached);
    int complex_inverse(const Inverse *cached, bool &solved, bool &pipelined);
    int complex_pipeline(int slot, int pitch);

    // Do not shift or apply next-panel pivots while the GPU reads L21 or
    // the right-hand columns. On failure, the job guard drains before scratch.
    int update_right() {
        AsyncJob<T> job;
        const auto begin = ozaki_mtl_now_ns();
        int rc;
        if constexpr (real) {
            rc = lease.submit_right(rows, tail, jb, f.view(next, k), f.view(k, right),
                                    f.view(next, right), &f.gemm, &job.job, f.known_finite);
        } else {
            rc = lease.submit_right_async(rows, tail, jb, f.view(next, k), f.view(k, right),
                                          f.view(next, right), &f.gemm, &job.job, f.known_finite);
        }
        const auto submitted = ozaki_mtl_now_ns();
        panel_join.wait();
        if (rc && !rejected(rc, next, right, rows, tail, jb)) return rc;
        if (real && rc) {
            f.known_finite = false;
            if (int err = cpu_rect(next, right, rows, tail, jb)) return err;
            if (!early) next_panel(false);
            f.prof.cpu_panel_ms += panel_time.ms();
            return 0;
        }
        if (!early) next_panel();
        f.prof.cpu_panel_ms += panel_time.ms();
        if (early) f.prof.lookahead_overlap_ms += panel_time.shared(u12_time);
        if (next_info >= 0) precompute(0, false, submitted);

        GemmInfo gi{};
        ozaki_metal_stage_event_t event{};
        if constexpr (real) {
            gi.profile.events = &event;
            gi.profile.event_capacity = 1;
        }
        bool nf = false;
        if (!rc) rc = job.wait(&gi, &nf);
        const auto end = ozaki_mtl_now_ns();
        if (rc == 1) {
            f.known_finite = false;
            return cpu_rect(next, right, rows, tail, jb);
        }
        if (rc) return rc;
        if constexpr (real) {
            const bool async = async_job_ran_on_gpu(f.gemm, gi);
            f.count_gpu(begin, nf, gi, async ? end : submitted);
            f.prof.lookahead_overlap_ms += compute_async_overlap_ms(
                    async, gi, submitted, panel_time.start, panel_time.end, end);
        } else {
            f.count_gpu(begin, nf, gi, end);
            f.prof.lookahead_overlap_ms += overlap(panel_time.start, panel_time.end, begin, end);
        }
        return 0;
    }

    int run(bool &pipelined) {
        const Inverse saved = std::exchange(prepared, Inverse{});
        const bool ready = saved.k == k && saved.width == jb;
        bool solved = false;
        if constexpr (real) {
            if (gpu_strip && f.policy.trtri && f.ld % 16 == 0 && f.ro.fast() &&
                jb >= f.policy.min_panel && tail >= f.policy.min_trailing) {
                int rc = real_inverse(ready ? &saved : nullptr);
                if (rc <= 0) return rc ? rc : update_right();
            }
        } else {
            if (f.policy.trtri && f.dev && f.known_finite &&
                cols >= f.policy.min_trailing && jb >= f.policy.min_panel) {
                int rc = complex_inverse(ready ? &saved : nullptr, solved, pipelined);
                if (rc || pipelined) return rc;
            }
        }
        if (pending) {
            if (int rc = swap(next, cols, k, next)) return rc;
        }
        if (int rc = standard(solved)) return rc;
        return ahead ? update_right() : 0;
    }
};

// Real inverse and RHS share a buffer, with the strip rounded to 128 bytes.
static size_t strip_size(int jb, int width) {
    return (size_t(jb) * width + 15) & ~size_t{15};
}

template<class T>
void LuStep<T>::precompute(int slot, bool pipelined, uint64_t submit) {
    if (!f.policy.trtri || strip < f.policy.min_panel || tail < f.policy.min_trailing) return;
    Interval time;
    int rc;
    if constexpr (real) {
        if (f.ld % 16 || !f.ro.fast()) return;
        const int width = f.ro.step(false, f.n, right, f.policy.fp32);
        const int rest = tail - width;
        if (rest < f.policy.min_trailing || !f.ro.gpu(tail, width, strip) || !f.ro.gpu(tail, rest, strip))
            return;
        const int ldw = trtri_w_ld(strip);
        if (!f.scratch.ensure(f.dev, size_t(ldw) * strip, strip_size(strip, width) + size_t(strip) * rest))
            return;
        time.begin();
        rc = f.invert_real(strip, true, f.at(next, next), f.scratch.w_ptr(), ldw);
    } else {
        if (!f.known_finite) return;
        if (!pipelined && !f.scratch.ensure(f.dev, slot, strip, ozaki_mtl_round_up_i(strip, 8), tail)) return;
        time.begin();
        rc = f.scratch.slots[slot].invert(strip, f.at(next, next), f.ld, false, f.policy.cond_limit);
    }
    time.finish();
    f.prof.cpu_trsm_ms += time.ms();
    if (real && panel_time.end < submit) panel_time.start = time.start;
    panel_time.end = time.end;
    prepared = {next, strip, rc, slot};
}

// The first strip, or a rejected inverse, uses a native triangular solve.
// A valid inverse from the preceding lookahead can also solve the strip on Metal.
template<>
int LuStep<double>::real_inverse(const Inverse *cached) {
    auto &scratch = f.scratch;
    const int ldw = trtri_w_ld(jb);
    const size_t w = size_t(ldw) * jb;
    const size_t rhs = size_t(jb) * tail;
    const size_t prefix = strip_size(jb, strip);
    if (cached && !cached->rc && !scratch.has_capacity(w, rhs)) cached = nullptr;
    const bool gpu_solve_strip = cached && !cached->rc && scratch.has_capacity(w, prefix + rhs);
    const size_t need = rhs + (gpu_solve_strip ? prefix : 0);
    size_t hint = 0;
    if (!scratch.cap_bytes) {
        const size_t peak = std::max(w + need, size_t(strip) * (trtri_w_ld(strip) + size_t(tail))) + 16;
        if (peak <= (SIZE_MAX - 256) / sizeof(double)) hint = peak * sizeof(double) + 128;
    }
    if (!scratch.ensure(f.dev, w, need, hint)) return 1;

    auto copy = [&](int col, int width, double *dst) {
        const auto start = ozaki_mtl_now_ns();
        if (pending) {
            pivot_copy(jb, width, k, f.at(0, col), f.ld, f.ipiv, dst, jb);
            f.prof.cpu_swap_ms += elapsed(start);
        } else {
            copy_columns(jb, width, f.at(k, col), f.ld, dst, jb);
            f.prof.cpu_trsm_ms += elapsed(start);
        }
    };
    auto metal_solve = [&](int col, int width, size_t offset, Interval &time) -> int {
        bool nf = false;
        time.begin();
        const int rc = ozaki_metal_dgemm_blas_buffers_sync(f.ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                jb, width, jb, 1, {scratch.buf, 0, ldw}, {scratch.buf, scratch.tmp_offset + offset * sizeof(double), jb},
                0, f.view(k, col), &f.inverse_gemm, nullptr, true, &nf);
        time.finish();
        if (!rc) {
            f.count_gpu(time.start, nf, {}, time.end);
            return 0;
        }
        time = {};
        if (rc == -1 && (!finite_matrix(jb, jb, scratch.w_ptr(), ldw) ||
                         !finite_matrix(jb, width, scratch.tmp_ptr() + offset, jb))) {
            f.known_finite = false;
            return 1;
        }
        return rc;
    };

    if (gpu_solve_strip) copy(next, strip, scratch.tmp_ptr());
    else {
        if (pending && swap(next, strip, k, next)) return -1;
        if (int rc = solve(k, jb, next, strip)) return rc;
    }

    const size_t offset = gpu_solve_strip ? prefix : 0;
    int inv_rc = cached ? cached->rc : 1;
    int solve_rc = 0;
    Interval right_cpu, strip_solve, strip_update;
    auto prepare_right = [&] {
        right_cpu.begin();
        if (!cached) {
            inv_rc = f.invert_real(jb, true, f.at(k, k), scratch.w_ptr(), ldw);
            f.prof.cpu_trsm_ms += elapsed(right_cpu.start);
        }
        if (inv_rc == 0) copy(right, tail, scratch.tmp_ptr() + offset);
        else if (pending && swap(right, tail, k, next)) solve_rc = -1;
        else solve_rc = solve(k, jb, right, tail);
        right_cpu.finish();
    };
    OzakiAsyncJoin join(f.worker);
    const bool started = join.launch(prepare_right);
    if (gpu_solve_strip) {
        int rc = metal_solve(next, strip, 0, strip_solve);
        if (rc < 0) return rc;
        if (rc) {
            join.wait();
            if (int err = solve(k, jb, next, strip)) return err;
        }
    }
    const bool keep_encoding = cached && cached->rc && reuse();
    const int rc = update_strip(keep_encoding, strip_update);
    join.wait();
    if (started) {
        f.prof.lookahead_overlap_ms += right_cpu.shared(strip_solve);
        if (!rc) f.prof.lookahead_overlap_ms += right_cpu.shared(strip_update);
    } else prepare_right();
    if (solve_rc) return solve_rc;
    if (rc < 0) return rc;
    if (rc) {
        f.known_finite = false;
        if (int err = cpu_rect(next, next, rows, strip, jb)) return err;
    }
    if (!inv_rc) {
        early = panel_join.launch([this] { next_panel(); });
        const int ur = metal_solve(right, tail, offset, u12_time);
        if (ur) {
            panel_join.wait();
            if (ur < 0) return ur;
            return solve(k, jb, right, tail);
        }
    }
    return 0;
}

template<>
int LuStep<Complex>::complex_pipeline(int slot, int pitch) {
    auto &scratch = f.scratch;
    const View inverse = scratch.slots[slot].view();
    const View tmp{scratch.tmp, 0, pitch};
    struct Pair {
        Interval time;
        GemmInfo trsm{}, update{};
        bool trsm_nf = false, update_nf = false;
        int trsm_rc = 1, update_rc = 1;
    };
    std::atomic<bool> right_ready{false};
    auto run_pair = [&](int col, int width, Pair &pair, bool publish) {
        pair.time.begin();
        pair.trsm_rc = ozaki_metal_zgemm_blas_buffers_sync(f.ctx, OZAKI_ROW_MAJOR,
                OZAKI_NO_TRANS, OZAKI_TRANS, width, jb, jb, {1, 0}, f.view(k, col), inverse,
                {0, 0}, tmp, &f.inverse_gemm, &pair.trsm, true, &pair.trsm_nf);
        if (!pair.trsm_rc) {
            if (publish) right_ready.store(true, std::memory_order_release);
            pair.update_rc = ozaki_metal_zgemm_blas_buffers_sync(f.ctx, OZAKI_ROW_MAJOR,
                    OZAKI_NO_TRANS, OZAKI_NO_TRANS, width, rows, jb, {-1, 0}, tmp, f.view(next, k),
                    {1, 0}, f.view(next, col), &f.gemm, &pair.update, f.known_finite, &pair.update_nf);
        }
        pair.time.finish();
    };
    auto copy = [&](int col, int width) {
        copy_columns(jb, width, scratch.data(), pitch, f.at(k, col), f.ld);
    };
    auto finish = [&](int col, int width, const Pair &pair, bool copied) {
        if (pair.trsm_rc == 0) {
            if (!copied) copy(col, width);
            f.count_gpu(pair.time.start, pair.trsm_nf, pair.trsm, pair.time.end);
            if (!pair.update_rc) {
                // Both dispatches were timed as one interval.
                f.count_gpu(pair.time.end, pair.update_nf, pair.update, pair.time.end);
                return 0;
            }
            if (pair.update_rc != OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) return pair.update_rc;
            f.known_finite = false;
        } else {
            if (pair.trsm_rc != OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) return pair.trsm_rc;
            if (pair.time.end) f.known_finite = false;
            if (int rc = solve(k, jb, col, width)) return rc;
        }
        return cpu_rect(next, col, rows, width, jb);
    };

    // Swap only the strip first. The remaining swaps can run concurrently
    // with the two strip products because they address disjoint columns.
    if (pending) {
        if (int rc = swap(next, strip, k, next)) return rc;
    }
    Interval swaps;
    int swap_rc = 0;
    auto swap_tail = [&] {
        swaps.begin();
        swap_rc = swap(right, tail, k, next);
        swaps.finish();
    };
    OzakiAsyncJoin swap_join(f.worker);
    const bool swapping = pending && swap_join.launch(swap_tail);
    Pair left;
    run_pair(next, strip, left, false);
    swap_join.wait();
    if (swapping) f.prof.lookahead_overlap_ms += swaps.shared(left.time);
    else if (pending) swap_tail();
    if (swap_rc) return swap_rc;
    if (int rc = finish(next, strip, left, false)) return rc;

    const int other = 1 - slot;
    const bool can_prepare = f.known_finite && tail >= f.policy.min_trailing &&
                             strip >= f.policy.min_panel && scratch.slots[other].ensure(f.dev, strip);
    Pair rest;
    OzakiAsyncJoin gpu(f.worker);
    const bool started = f.known_finite && gpu.launch([&] { run_pair(right, tail, rest, true); });
    next_panel();
    f.prof.cpu_panel_ms += panel_time.ms();
    if (next_info >= 0 && can_prepare) precompute(other, true, 0);
    // The second dispatch reads the temporary but never modifies it.
    // Copy only after release/acquire and with a cache-line aligned boundary.
    const bool copied = started && next_info >= 0 && k % 8 == 0 && next % 8 == 0 &&
                        right_ready.load(std::memory_order_acquire);
    if (copied) {
        copy(right, tail);
        panel_time.finish();
    }
    gpu.wait();
    if (int rc = finish(right, tail, rest, copied)) return rc;
    if (started && !rest.update_rc) f.prof.lookahead_overlap_ms += panel_time.shared(rest.time);
    return 0;
}

template<>
int LuStep<Complex>::complex_inverse(const Inverse *cached, bool &solved, bool &pipelined) {
    const int slot = cached ? cached->slot : 0;
    const int pitch = ozaki_mtl_round_up_i(jb, 8);
    auto &scratch = f.scratch;
    auto &inv = scratch.slots[slot];
    int rc;
    if (cached) {
        rc = cached->rc;
        if (!rc && !scratch.ensure_tmp(f.dev, pitch, cols)) return 0;
    } else {
        if (!scratch.ensure(f.dev, slot, jb, pitch, cols)) return 0;
        const auto start = ozaki_mtl_now_ns();
        rc = inv.invert(jb, f.at(k, k), f.ld, false, f.policy.cond_limit);
        f.prof.cpu_trsm_ms += elapsed(start);
    }
    if (rc) return rc < 0 ? rc : 0;
    if (gpu_strip && f.ld % 8 == 0) {
        pipelined = true;
        return complex_pipeline(slot, pitch);
    }

    if (pending) {
        if (int err = swap(next, cols, k, next)) return err;
        pending = false;
    }
    GemmInfo gi{};
    bool nf = false;
    const auto start = ozaki_mtl_now_ns();
    rc = ozaki_metal_zgemm_blas_buffers_sync(f.ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
            cols, jb, jb, {1, 0}, f.view(k, next), inv.view(), {0, 0}, {scratch.tmp, 0, pitch},
            &f.inverse_gemm, &gi, true, &nf);
    if (!rc) {
        f.count_gpu(start, nf, gi);
        copy_columns(jb, cols, scratch.data(), pitch, f.at(k, next), f.ld);
        solved = true;
    } else if (rc == OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) f.known_finite = false;
    else return rc;
    return 0;
}

template<class T>
int Factor<T>::lu() {
    const int dim = std::min(m, n);
    std::vector<Panel> panels;
    Inverse inverse;
    int info = 0;
    bool prepared_panel = false;
    bool swapped = false;

    if constexpr (!real) {
        // Reserve both slots before the first command buffer, keeping later
        // allocations out of the CPU-panel / GPU-trailing overlap interval.
        if (policy.trtri && dev && dim >= policy.min_panel && n > policy.min_panel) {
            int peak = 0;
            for (int i = 0; i < dim;) {
                const int width = ro.step(false, dim, i);
                peak = std::max(peak, width);
                i += width;
            }
            const int cols = n - ro.step(false, dim, 0);
            if (peak >= policy.min_panel && cols >= policy.min_trailing) {
                for (auto &slot : scratch.slots) (void)slot.ensure(dev, peak);
                (void)scratch.ensure_tmp(dev, ozaki_mtl_round_up_i(peak, 8), cols);
            }
        }
    }

    auto accept = [&](int k, int width, int local_info) {
        if (!info && local_info > 0) info = k + local_info;
        for (int j = k; j < k + width; ++j) ipiv[j] += k;
        if (!real || k + width < dim) panels.push_back({k, k + width});
    };

    for (int k = 0; k < dim;) {
        LuStep<T> step(*this, dim, k, !swapped, inverse);
        if (!prepared_panel) {
            const auto start = ozaki_mtl_now_ns();
            const int rc = step.panel(k, step.jb);
            prof.cpu_panel_ms += elapsed(start);
            if (rc < 0) return rc;
            accept(k, step.jb, rc);
        }
        if (!step.cols) break;
        bool pipelined = false;
        if (int rc = step.run(pipelined)) return rc;
        prepared_panel = step.ahead;
        swapped = false;
        if (prepared_panel) {
            if (step.next_info < 0) return step.next_info;
            accept(step.next, step.strip, step.next_info);
            // Transformed RHS copies can fold these pivots into their pass.
            if (real ? !policy.trtri : !pipelined) {
                if (int rc = step.swap(step.right, step.tail, step.next, step.right)) return rc;
                swapped = true;
            }
        }
        k = step.next;
    }

    if (!panels.empty()) {
        const auto start = ozaki_mtl_now_ns();
        if constexpr (real) {
            apply_left(*this, panels);
        } else {
            for (auto p : panels) {
                if (p.end == dim) break;
                int rc = ozaki_sme_neon_zlaswp(p.end - p.first, at(0, p.first), ld, p.end, dim, ipiv);
                if (rc) return rc;
            }
        }
        prof.cpu_swap_ms += elapsed(start);
    }
    return info;
}

template int Factor<double>::lu();
template int Factor<Complex>::lu();

} // namespace ozaki_metal_solver_detail
