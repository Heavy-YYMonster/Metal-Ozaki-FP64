#include "ozaki_metal_solver_workspace.h"
#include "../sme/ozaki_sme_zpanel.h"

namespace __attribute__((visibility("hidden"))) ozaki_metal_solver_detail {

// An OpenBLAS without LAPACK can still handle the off-diagonal rectangles.
// Visit all diagonal leaves first, then the disjoint rectangles in preorder.
static int blas_lower(Factor<double> &f, int base, int k, int jb) {
    auto visit = [&](auto &self, int row, int width, bool diagonal) -> int {
        int rc;
        if (width <= f.ro.leaf) {
            if (!diagonal) return 0;
            rc = cpu(f.ro.panel_backend).syrk(width, jb, -1, f.at(row, k), f.ld, 1, f.at(row, row), f.ld);
            if (!rc) ++f.prof.trailing_cpu_calls;
            return rc;
        }
        const int mid = width >= 64 ? (width / 2) & ~31 : width / 2;
        if (!diagonal) {
            rc = f.cpu_update(width - mid, mid, jb, f.at(row + mid, k), f.at(row, k),
                              f.at(row + mid, row), OZAKI_TRANS);
            if (rc) return rc;
            ++f.prof.trailing_cpu_calls;
        }
        rc = self(self, row, mid, diagonal);
        return rc ? rc : self(self, row + mid, width - mid, diagonal);
    };
    const auto start = ozaki_mtl_now_ns();
    const int rc = visit(visit, base, f.n - base, true);
    f.prof.cpu_diag_syrk_ms += elapsed(start);
    return rc ? rc : visit(visit, base, f.n - base, false);
}

template<class T>
int Factor<T>::cholesky() {
    constexpr auto adjoint = real ? OZAKI_TRANS : OZAKI_CONJ_TRANS;
    auto potrf = [&](int k, int jb) {
        auto *diag = at(k, k);
        const auto start = ozaki_mtl_now_ns();
        int rc = 1;
        if (policy.fp32 && jb >= 64) {
            rc = guarded_panel(true, [&] {
                if constexpr (real) return ozaki_sme_neon_dpotrf_panel_fp32_guarded(jb, diag, ld);
                else return ozaki_sme_neon_zpotrf_lower_fp32_guarded(jb, diag, ld);
            });
        }
        if (rc > 0) {
            if constexpr (real) rc = cpu(ro.panel_backend).potrf(jb, diag, ld);
            else rc = ozaki_sme_neon_zpotrf_lower(jb, diag, ld);
        }
        prof.cpu_panel_ms += elapsed(start);
        return rc > 0 ? k + rc : (real && rc < 0 ? -1 : rc);
    };

    auto trsm = [&](int k, int jb, int base) {
        const auto start = ozaki_mtl_now_ns();
        const int rows = n - base;
        auto *diag = at(k, k);
        auto *l21 = at(base, k);
        int rc = 1;
        if constexpr (real) {
            rc = cpu(ro.panel_backend).right(rows, jb, diag, ld, l21, ld) ? -1 : 0;
        } else {
            if (policy.fp32 && rows >= 64 && jb >= 64) {
                rc = guarded_panel(true, [&] {
                    return ozaki_sme_neon_ztrsm_right_lower_conjtrans_fp32_guarded(rows, jb, diag, ld, l21, ld);
                });
            }
            if (rc > 0) rc = ozaki_sme_neon_ztrsm_right_lower_conjtrans(rows, jb, diag, ld, l21, ld);
        }
        prof.cpu_trsm_ms += elapsed(start);
        return rc;
    };

    auto cpu_lower = [&](int k, int jb, int base, int width, bool full_precision = false) {
        const auto start = ozaki_mtl_now_ns();
        auto *l = at(base, k);
        auto *c = at(base, base);
        int rc = 1;
        if constexpr (real) {
            rc = cpu(ro.cpu_trailing()).syrk(width, jb, -1, l, ld, 1, c, ld);
            prof.cpu_diag_syrk_ms += elapsed(start);
        } else {
            if (!full_precision && policy.fp32 && width >= 64 && jb >= 32) {
                rc = guarded_panel(true, [&] {
                    return ozaki_sme_neon_zherk_lower_fp32_guarded(width, jb, -1, l, ld, 1, c, ld);
                });
            }
            if (rc > 0) rc = ozaki_sme_neon_zherk_lower(width, jb, -1, l, ld, 1, c, ld);
            prof.cpu_diag_herk_ms += elapsed(start);
        }
        if (!rc) ++prof.trailing_cpu_calls;
        return rc;
    };

    auto gpu_lower = [&](int k, int jb, int base, int width, Lease *reuse = nullptr) {
        GemmInfo gi{};
        bool nf = false;
        int rc;
        const auto l = view(base, k), c = view(base, base);
        const auto start = ozaki_mtl_now_ns();
        if constexpr (real) {
            rc = reuse ? reuse->update_rr(width, jb, l, c, &gemm, known_finite, &nf)
                       : ozaki_metal_dsyrk_buffers_sync(ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS,
                              width, jb, -1, l, 1, c, &gemm, nullptr, known_finite, &nf);
        } else {
            rc = reuse ? reuse->update_rr(width, jb, l, c, &gemm, &gi, known_finite, &nf)
                       : ozaki_metal_zherk_buffers_sync(ctx, width, jb, -1, l, 1, c,
                              &gemm, &gi, known_finite, &nf);
        }
        if (!rc) count_gpu(start, nf, gi);
        else known_finite = false;
        return rc;
    };

    // The real update stages the right-hand side. The complex update stages
    // the result and uses the adjoint inverse in row-major order.
    auto inverse_update = [&](int k, int jb, int rows) -> int {
        if (!policy.trtri || !dev || !buf || rows < policy.min_trailing || jb < policy.min_panel ||
            (real ? !ro.fast() : !known_finite)) return 1;
        auto *l = at(k, k);
        const auto l21 = view(k + jb, k);
        GemmInfo gi{};
        bool nf = false;
        uint64_t start;
        int rc;
        if constexpr (real) {
            const int ldw = trtri_w_ld(jb);
            if (!scratch.ensure(dev, size_t(ldw) * jb, size_t(rows) * jb)) return 1;
            const auto cpu_start = ozaki_mtl_now_ns();
            rc = invert_real(jb, false, l, scratch.w_ptr(), ldw);
            if (!rc) copy_columns(rows, jb, l + jb, ld, scratch.tmp_ptr(), rows);
            prof.cpu_trsm_ms += elapsed(cpu_start);
            if (rc) return 1;
            start = ozaki_mtl_now_ns();
            rc = ozaki_metal_dgemm_blas_buffers_sync(ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
                    rows, jb, jb, 1, {scratch.buf, scratch.tmp_offset, rows}, {scratch.buf, 0, ldw},
                    0, l21, &inverse_gemm, nullptr, true, &nf);
            if (rc == -1 && (!finite_matrix(rows, jb, scratch.tmp_ptr(), rows) ||
                             !finite_matrix(jb, jb, scratch.w_ptr(), ldw))) rc = 1;
        } else {
            const int pitch = ozaki_mtl_round_up_i(rows, 8);
            if (!scratch.ensure(dev, 0, jb, pitch, jb)) return 1;
            const auto cpu_start = ozaki_mtl_now_ns();
            const auto &slot = scratch.slots[0];
            rc = slot.invert(jb, l, ld, true, policy.cond_limit);
            prof.cpu_trsm_ms += elapsed(cpu_start);
            if (rc) return rc;
            start = ozaki_mtl_now_ns();
            rc = ozaki_metal_zgemm_blas_buffers_sync(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                    jb, rows, jb, {1, 0}, slot.view(), l21, {0, 0}, {scratch.tmp, 0, pitch},
                    &inverse_gemm, &gi, true, &nf);
            if (!rc) {
                count_gpu(start, nf, gi);
                copy_columns(rows, jb, scratch.data(), pitch, l + jb, ld);
                return 0;
            }
        }
        if (!rc) count_gpu(start, nf, gi);
        else known_finite = false;
        return rc;
    };

    auto prepare = [&](int k, int jb, int base) {
        if (int rc = potrf(k, jb)) return rc;
        const int rows = n - base;
        if (!rows) return 0;
        const int rc = inverse_update(k, jb, rows);
        if (rc <= 0) return rc;
        if constexpr (!real) {
            bool eligible = ro.apple10 && rows >= 4096 && jb >= 512;
#ifdef OZAKI_ENABLE_TEST_HOOKS
            if (test_split_min > 0) eligible = rows >= test_split_min && jb >= 128;
#endif
            if (eligible && dev && known_finite) {
#ifdef OZAKI_ENABLE_TEST_HOOKS
                ++test_splits;
#endif
                const int first = (jb / 2) & ~15;
                const int rest = jb - first;
                if (int err = trsm(k, first, base)) return err;
                GemmInfo gi{};
                bool nf = false;
                const auto start = ozaki_mtl_now_ns();
                const int grc = ozaki_metal_zgemm_blas_buffers_sync(ctx, OZAKI_COL_MAJOR,
                        OZAKI_NO_TRANS, adjoint, rows, rest, first, {-1, 0}, view(base, k),
                        view(k + first, k), {1, 0}, view(base, k + first), &gemm, &gi, known_finite, &nf);
                if (grc == OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) {
                    known_finite = false;
                    const auto fb = ozaki_mtl_now_ns();
                    int err = cpu_update(rows, rest, first, at(base, k), at(k + first, k),
                                         at(base, k + first), adjoint);
                    if (err) return err;
                    prof.cpu_trsm_ms += elapsed(fb);
                    ++prof.trailing_cpu_calls;
                } else if (grc) return grc;
                else count_gpu(start, nf, gi);
                return trsm(k + first, rest, base);
            }
        }
        return trsm(k, jb, base);
    };

    bool prepared = false;
    for (int k = 0; k < n;) {
        const int jb = ro.step(true, n, k, policy.fp32);
        const int base = k + jb;
        const int rows = n - base;
        if (!prepared) {
            if (int rc = prepare(k, jb, base)) return rc;
        }
        if (!rows) break;
        prepared = false;

        bool whole_gpu = buf && ro.gpu(rows, rows, jb, true);
        if constexpr (real) {
            // A nonfinite diagonal must reach the CPU panel in order for
            // POTRF to report the right leading minor.
            for (int i = base; whole_gpu && i < n; ++i)
                whole_gpu = std::isfinite(*at(i, i));
        }
        const int p = ro.step(true, n, base, policy.fp32);
        const int r = rows - p;
        const int right = base + p;
        auto route = CholLookaheadRoute::Serial;
        if constexpr (real) {
            if (whole_gpu) route = ro.chol_route(p, r, jb);
        } else if (ro.lookahead && ro.gpu(r, p, jb)) {
            route = CholLookaheadRoute::CpuPP;
        }

        if (route == CholLookaheadRoute::Serial) {
            int rc = 1;
            if (whole_gpu) rc = gpu_lower(k, jb, base, rows);
            if (rc == 1) {
                if (real) known_finite = false;
                if constexpr (real) {
                    if (ro.trailing_backend == OZAKI_BACKEND_OPENBLAS && !ozaki_cpu_openblas_has_lapack())
                        rc = blas_lower(*this, base, k, jb);
                    else rc = cpu_lower(k, jb, base, rows);
                } else rc = cpu_lower(k, jb, base, rows, whole_gpu);
            }
            if (rc) return rc;
            k = base;
            continue;
        }

        // Split the trailing triangle into the next diagonal P, the R-by-P
        // strip and the remaining R-by-R triangle. Overlap only disjoint,
        // cache-line aligned CPU and GPU writes.
        const bool gpu_rr = ro.gpu(r, r, jb, true);
        const bool reuse = real ? ro.apple10 && n >= 4096 : gpu_rr;
        const bool cpu_pp = route == CholLookaheadRoute::CpuPP;
        if (!cpu_pp) {
            int rc = gpu_lower(k, jb, base, p);
            if (rc == OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE) rc = cpu_lower(k, jb, base, p);
            if (rc) return rc;
        }

        uint64_t cpu_start = 0, cpu_end = 0;
        int panel_rc = 0;
        auto diagonal = [&] {
            cpu_start = ozaki_mtl_now_ns();
            if (cpu_pp) panel_rc = cpu_lower(k, jb, base, p);
            if (!panel_rc) panel_rc = potrf(base, p);
            cpu_end = ozaki_mtl_now_ns();
        };
        OzakiAsyncJoin join(worker);
        constexpr int line = 128 / sizeof(T);
        const bool started = ld % line == 0 && right % line == 0 && join.launch(diagonal);
        if (!started) {
            if constexpr (!real) diagonal();
            else if (cpu_pp) {
                if (int rc = cpu_lower(k, jb, base, p)) return rc;
            }
        }
        const bool factored = started || !real;
        Lease lease(ctx);
        GemmInfo gi{};
        bool nf = false;
        const auto rp_start = ozaki_mtl_now_ns();
        const int rp = update_strip(lease, adjoint, r, p, jb, view(right, k), view(base, k),
                                    view(right, base), reuse, gi, nf);
        const auto rp_end = ozaki_mtl_now_ns();
        join.wait();
        if (real && panel_rc < 0) return panel_rc;
        if (!rp) {
            count_gpu(rp_start, nf, gi, rp_end);
            if (started) prof.lookahead_overlap_ms += overlap(cpu_start, cpu_end, rp_start, rp_end);
        } else {
            auto *l = at(base, k);
            auto *dst = at(right, base);
            if constexpr (real) {
                if (rp != -1 || (finite_matrix(r, jb, l + p, ld) && finite_matrix(p, jb, l, ld) &&
                                 finite_matrix(r, p, dst, ld))) return rp;
            } else if (rp != OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) return rp;
            known_finite = false;
            if (int rc = cpu_update(r, p, jb, l + p, l, dst, adjoint)) return rc;
            ++prof.trailing_cpu_calls;
        }
        if (!real && panel_rc) return panel_rc;

        // Once P is factored, solve the strip while updating R. If no worker
        // was available, a real panel can still be factored at the next step.
        auto next_panel = [&] {
            cpu_start = ozaki_mtl_now_ns();
            if (!factored) panel_rc = potrf(base, p);
            if (!panel_rc) panel_rc = trsm(base, p, right);
            cpu_end = ozaki_mtl_now_ns();
        };
        if (gpu_rr) {
            OzakiAsyncJoin next(worker);
            const bool launched = !panel_rc && next.launch(next_panel);
            const auto rr_start = ozaki_mtl_now_ns();
            int rr = gpu_lower(k, jb, right, r, &lease);
            const auto rr_end = ozaki_mtl_now_ns();
            next.wait();
            if (launched && !rr) prof.lookahead_overlap_ms += overlap(cpu_start, cpu_end, rr_start, rr_end);
            if (!real && !launched) next_panel();
            if (rr == 1) rr = cpu_lower(k, jb, right, r, true);
            if (rr) return rr;
            if (real && !launched && factored && !panel_rc) next_panel();
            prepared = launched || factored;
        } else {
            next_panel();
            if (!panel_rc) panel_rc = cpu_lower(k, jb, right, r);
            prepared = true;
        }
        if (panel_rc) return panel_rc;
        k = base;
    }
    return 0;
}

template int Factor<double>::cholesky();
template int Factor<Complex>::cholesky();

} // namespace ozaki_metal_solver_detail
