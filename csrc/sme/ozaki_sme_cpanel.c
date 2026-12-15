#include "ozaki_sme_lu.h"
#include "ozaki_sme_zpanel.h"
#include "ozaki_sme_cpack.h"
#include "../ozaki_fp32_panel.h"

_Static_assert(ZFP32_LEFT_TRSM_BLOCK <= OZAKI_FP32_PANEL_LEAF,
               "FP32 panel block exceeds leaf scratch");

/* Planar FP32 LASWP & Planar FP32 Left/Right TRSM Primitives */

static void c_laswp_planar_cols(
    int c0, int c1, float *Pr, float *Pi, size_t pld,
    int k1, int k2, const int *ipiv) {
    int c = c0;
    for (; c + 7 < c1; c += 8) {
        float *r0 = Pr + (size_t)(c + 0) * pld, *i0 = Pi + (size_t)(c + 0) * pld;
        float *r1 = Pr + (size_t)(c + 1) * pld, *i1 = Pi + (size_t)(c + 1) * pld;
        float *r2 = Pr + (size_t)(c + 2) * pld, *i2 = Pi + (size_t)(c + 2) * pld;
        float *r3 = Pr + (size_t)(c + 3) * pld, *i3 = Pi + (size_t)(c + 3) * pld;
        float *r4 = Pr + (size_t)(c + 4) * pld, *i4 = Pi + (size_t)(c + 4) * pld;
        float *r5 = Pr + (size_t)(c + 5) * pld, *i5 = Pi + (size_t)(c + 5) * pld;
        float *r6 = Pr + (size_t)(c + 6) * pld, *i6 = Pi + (size_t)(c + 6) * pld;
        float *r7 = Pr + (size_t)(c + 7) * pld, *i7 = Pi + (size_t)(c + 7) * pld;
        for (int k = k1; k < k2; ++k) {
            const int p = ipiv[k];
            if (p != k) {
                float tr, ti;
                tr = r0[k]; r0[k] = r0[p]; r0[p] = tr; ti = i0[k]; i0[k] = i0[p]; i0[p] = ti;
                tr = r1[k]; r1[k] = r1[p]; r1[p] = tr; ti = i1[k]; i1[k] = i1[p]; i1[p] = ti;
                tr = r2[k]; r2[k] = r2[p]; r2[p] = tr; ti = i2[k]; i2[k] = i2[p]; i2[p] = ti;
                tr = r3[k]; r3[k] = r3[p]; r3[p] = tr; ti = i3[k]; i3[k] = i3[p]; i3[p] = ti;
                tr = r4[k]; r4[k] = r4[p]; r4[p] = tr; ti = i4[k]; i4[k] = i4[p]; i4[p] = ti;
                tr = r5[k]; r5[k] = r5[p]; r5[p] = tr; ti = i5[k]; i5[k] = i5[p]; i5[p] = ti;
                tr = r6[k]; r6[k] = r6[p]; r6[p] = tr; ti = i6[k]; i6[k] = i6[p]; i6[p] = ti;
                tr = r7[k]; r7[k] = r7[p]; r7[p] = tr; ti = i7[k]; i7[k] = i7[p]; i7[p] = ti;
            }
        }
    }
    for (; c + 3 < c1; c += 4) {
        float *r0 = Pr + (size_t)(c + 0) * pld, *i0 = Pi + (size_t)(c + 0) * pld;
        float *r1 = Pr + (size_t)(c + 1) * pld, *i1 = Pi + (size_t)(c + 1) * pld;
        float *r2 = Pr + (size_t)(c + 2) * pld, *i2 = Pi + (size_t)(c + 2) * pld;
        float *r3 = Pr + (size_t)(c + 3) * pld, *i3 = Pi + (size_t)(c + 3) * pld;
        for (int k = k1; k < k2; ++k) {
            const int p = ipiv[k];
            if (p != k) {
                float tr, ti;
                tr = r0[k]; r0[k] = r0[p]; r0[p] = tr; ti = i0[k]; i0[k] = i0[p]; i0[p] = ti;
                tr = r1[k]; r1[k] = r1[p]; r1[p] = tr; ti = i1[k]; i1[k] = i1[p]; i1[p] = ti;
                tr = r2[k]; r2[k] = r2[p]; r2[p] = tr; ti = i2[k]; i2[k] = i2[p]; i2[p] = ti;
                tr = r3[k]; r3[k] = r3[p]; r3[p] = tr; ti = i3[k]; i3[k] = i3[p]; i3[p] = ti;
            }
        }
    }
    for (; c < c1; ++c) {
        float *rc = Pr + (size_t)c * pld;
        float *ic = Pi + (size_t)c * pld;
        for (int k = k1; k < k2; ++k) {
            const int p = ipiv[k];
            if (p != k) {
                const float tr = rc[k]; rc[k] = rc[p]; rc[p] = tr;
                const float ti = ic[k]; ic[k] = ic[p]; ic[p] = ti;
            }
        }
    }
}

static void c_laswp_planar(
    int n, float *Pr, float *Pi, size_t pld, int k1, int k2, const int *ipiv) {
    if (n <= 0 || k1 >= k2) return;
#if OZAKI_SME_HAVE_GCD_NEON
    if ((uint64_t)n * (uint64_t)(k2 - k1) >= 2048ULL && n >= 32) {
        zfp32_each_range(n, 16, ^(size_t first, size_t end) {
            c_laswp_planar_cols(first, end, Pr, Pi, pld, k1, k2, ipiv);
        });
        return;
    }
#endif
    c_laswp_planar_cols(0, n, Pr, Pi, pld, k1, k2, ipiv);
}

/* Pack the strict lower triangle for the unit diagonal solve. */
static void ctrsm_left_lower_unit_planar_leaf(
    int m, int n, const float *Lr, const float *Li, int ldl,
    float *Br, float *Bi, int ldb) {
    float lp_r[ZFP32_LEFT_TRSM_BLOCK * ZFP32_LEFT_TRSM_BLOCK];
    float lp_i[ZFP32_LEFT_TRSM_BLOCK * ZFP32_LEFT_TRSM_BLOCK];
    for (int k = 0; k < m; ++k) {
        const float *lkr = Lr + (size_t)k * (size_t)ldl;
        const float *lki = Li + (size_t)k * (size_t)ldl;
        float *dr = lp_r + (size_t)k * (size_t)m;
        float *di = lp_i + (size_t)k * (size_t)m;
        for (int i = k + 1; i < m; ++i) {
            dr[i] = lkr[i];
            di[i] = lki[i];
        }
    }
#if OZAKI_SME_HAVE_GCD_NEON
    if (n >= 128) {
        const float *pr = lp_r, *pi = lp_i;
        zfp32_each_range(n, 16, ^(size_t first, size_t end) {
            ozaki_panel_ctrsm_left(m, first, end, pr, pi, Br, Bi, ldb);
        });
        return;
    }
#endif
    ozaki_panel_ctrsm_left(m, 0, n, lp_r, lp_i, Br, Bi, (size_t)ldb);
}

static int ctrsm_left_lower_unit_planar_rec(
    int m, int n, const float *Lr, const float *Li, int ldl,
    float *Br, float *Bi, int ldb) {
    if (m <= ZFP32_LEFT_TRSM_BLOCK) {
        ctrsm_left_lower_unit_planar_leaf(m, n, Lr, Li, ldl, Br, Bi, ldb);
        return 0;
    }
    const int m1 = split_half_aligned(m, ZFP32_LEFT_TRSM_BLOCK);
    const int m2 = m - m1;
    int rc = ctrsm_left_lower_unit_planar_rec(m1, n, Lr, Li, ldl, Br, Bi, ldb);
    if (rc != 0) return rc;
    rc = cgemm_sub_planar_fp32(
        OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, false,
        m2, n, m1,
        Lr + m1, Li + m1, ldl,
        Br, Bi, ldb,
        Br + m1, Bi + m1, ldb);
    if (rc != 0) return rc;
    const size_t loff = (size_t)m1 * (size_t)ldl + (size_t)m1;
    return ctrsm_left_lower_unit_planar_rec(
        m2, n, Lr + loff, Li + loff, ldl, Br + m1, Bi + m1, ldb);
}

/* ============================================================================
 * Guarded planar FP32 complex Panel LU
 *   ozaki_sme_neon_zgetrf_panel_fp32_guarded
 *   Returns:
 *     0  success (A and ipiv written with validated finite factors)
 *    >0  guard rejected (A and ipiv 100% UNTOUCHED -> caller runs FP64 fallback!)
 *    <0  invalid arguments (-1)
 * ============================================================================ */

static void cgetrf_planar_scale_and_rank1_rows(
    float *Pr, float *Pi, size_t ld, int j, int jb_end,
    float inv_r, float inv_i,
    const float *ur_row, const float *ui_row, int r0, int r1) {
    if (r0 >= r1) return;
    float *cjr = Pr + (size_t)j * ld;
    float *cji = Pi + (size_t)j * ld;
    const int rem_cols = jb_end - (j + 1);
    float *cols_r[7], *cols_i[7];
    float sur[7], sui[7];
    int active = 0;
    for (int c = 0; c < rem_cols; ++c) {
        const float ur = ur_row[c], ui = ui_row[c];
        if (ur != 0.0f || ui != 0.0f) {
            cols_r[active] = Pr + (size_t)(j + 1 + c) * ld;
            cols_i[active] = Pi + (size_t)(j + 1 + c) * ld;
            sur[active] = ur;
            sui[active] = ui;
            ++active;
        }
    }
    int r = r0;
#if OZAKI_SME_HAVE_GCD_NEON
    const float32x4_t vir = vdupq_n_f32(inv_r);
    const float32x4_t vii = vdupq_n_f32(inv_i);
    float32x4_t vur[7], vui[7];
    for (int a = 0; a < active; ++a) {
        vur[a] = vdupq_n_f32(sur[a]);
        vui[a] = vdupq_n_f32(sui[a]);
    }
    for (; r + 7 < r1; r += 8) {
        const float32x4_t zr0 = vld1q_f32(cjr + r);
        const float32x4_t zi0 = vld1q_f32(cji + r);
        const float32x4_t zr1 = vld1q_f32(cjr + r + 4);
        const float32x4_t zi1 = vld1q_f32(cji + r + 4);
        const float32x4_t lr0 = vfmsq_f32(vmulq_f32(zr0, vir), zi0, vii);
        const float32x4_t li0 = vfmaq_f32(vmulq_f32(zr0, vii), zi0, vir);
        const float32x4_t lr1 = vfmsq_f32(vmulq_f32(zr1, vir), zi1, vii);
        const float32x4_t li1 = vfmaq_f32(vmulq_f32(zr1, vii), zi1, vir);
        vst1q_f32(cjr + r, lr0);
        vst1q_f32(cji + r, li0);
        vst1q_f32(cjr + r + 4, lr1);
        vst1q_f32(cji + r + 4, li1);
        for (int a = 0; a < active; ++a) {
            float32x4_t ar0 = vld1q_f32(cols_r[a] + r);
            float32x4_t ai0 = vld1q_f32(cols_i[a] + r);
            float32x4_t ar1 = vld1q_f32(cols_r[a] + r + 4);
            float32x4_t ai1 = vld1q_f32(cols_i[a] + r + 4);
            ar0 = vfmaq_f32(vfmsq_f32(ar0, lr0, vur[a]), li0, vui[a]);
            ai0 = vfmsq_f32(vfmsq_f32(ai0, lr0, vui[a]), li0, vur[a]);
            ar1 = vfmaq_f32(vfmsq_f32(ar1, lr1, vur[a]), li1, vui[a]);
            ai1 = vfmsq_f32(vfmsq_f32(ai1, lr1, vui[a]), li1, vur[a]);
            vst1q_f32(cols_r[a] + r, ar0);
            vst1q_f32(cols_i[a] + r, ai0);
            vst1q_f32(cols_r[a] + r + 4, ar1);
            vst1q_f32(cols_i[a] + r + 4, ai1);
        }
    }
    for (; r + 3 < r1; r += 4) {
        const float32x4_t zr = vld1q_f32(cjr + r);
        const float32x4_t zi = vld1q_f32(cji + r);
        const float32x4_t lr = vfmsq_f32(vmulq_f32(zr, vir), zi, vii);
        const float32x4_t li = vfmaq_f32(vmulq_f32(zr, vii), zi, vir);
        vst1q_f32(cjr + r, lr);
        vst1q_f32(cji + r, li);
        for (int a = 0; a < active; ++a) {
            float32x4_t ar = vld1q_f32(cols_r[a] + r);
            float32x4_t ai = vld1q_f32(cols_i[a] + r);
            ar = vfmaq_f32(vfmsq_f32(ar, lr, vur[a]), li, vui[a]);
            ai = vfmsq_f32(vfmsq_f32(ai, lr, vui[a]), li, vur[a]);
            vst1q_f32(cols_r[a] + r, ar);
            vst1q_f32(cols_i[a] + r, ai);
        }
    }
#endif
    for (; r < r1; ++r) {
        const float zr = cjr[r], zi = cji[r];
        const float lr = zr * inv_r - zi * inv_i;
        const float li = zr * inv_i + zi * inv_r;
        cjr[r] = lr;
        cji[r] = li;
        for (int a = 0; a < active; ++a) {
            cols_r[a][r] -= (lr * sur[a] - li * sui[a]);
            cols_i[a][r] -= (lr * sui[a] + li * sur[a]);
        }
    }
}

static inline void cgetrf_finish_block(
    float *Pr, float *Pi, size_t ld, int n, int jb0, int kb,
    const int *ipiv, int tid, int nt) {
    const int jb_end = jb0 + kb;
    const sme_lu_columns cols = sme_lu_partition(n, jb0, jb_end, tid, nt);
    for (size_t c = cols.left.first; c < cols.left.end; ++c) {
        sme_lu_pivot_column(Pr + c * ld, Pi + c * ld, sizeof(*Pr), jb0, jb_end, ipiv);
    }
    for (size_t c = cols.right.first; c < cols.right.end; ++c) {
        float *rc = Pr + c * ld, *ic = Pi + c * ld;
        sme_lu_pivot_column(rc, ic, sizeof(*rc), jb0, jb_end, ipiv);
        float *ur = rc + jb0, *ui = ic + jb0;
        for (int k = 0; k < kb; ++k) {
            const float sr = ur[k], si = ui[k];
            if (sr == 0.0f && si == 0.0f) continue;
            const float *lkr = Pr + (size_t)(jb0 + k) * ld + jb0;
            const float *lki = Pi + (size_t)(jb0 + k) * ld + jb0;
            for (int i = k + 1; i < kb; ++i) {
                ur[i] -= (lkr[i] * sr - lki[i] * si);
                ui[i] -= (lkr[i] * si + lki[i] * sr);
            }
        }
    }
}

#if OZAKI_SME_HAVE_GCD_NEON
typedef struct {
    float *Pr, *Pi;
    size_t ld;
    int m, n, k_min;
    int *ipiv;
    int guard_fail;
    float cur_inv_r, cur_inv_i;
    float cur_ur[8], cur_ui[8];
    float local_max[SME_ALL_TEAM_MAX];
    int local_piv[SME_ALL_TEAM_MAX];
    unsigned char local_nf[SME_ALL_TEAM_MAX];
    sme_team_barrier_t bar;
} cgetrf_leaf_team_ctx_t;

static void cgetrf_leaf_team_worker(int tid, int nthreads, void *opaque) {
    cgetrf_leaf_team_ctx_t *ctx = (cgetrf_leaf_team_ctx_t *)opaque;
    float *Pr = ctx->Pr, *Pi = ctx->Pi;
    const size_t ld = ctx->ld;
    const int m = ctx->m, n = ctx->n, k_min = ctx->k_min;
    int *ipiv = ctx->ipiv;

    const int r0 = (tid == 0) ? 0 : (((m * tid) / nthreads) & ~3);
    const int r1 = (tid == nthreads - 1) ? m : (((m * (tid + 1)) / nthreads) & ~3);
    int local_sense = 0;

    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = min_int(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        for (int j = jb0; j < jb_end; ++j) {
            const float *cjr = Pr + (size_t)j * ld;
            const float *cji = Pi + (size_t)j * ld;
            const int sr = (r0 > j) ? r0 : j;
            bool nf = false;
            ozaki_panel_icamax(cjr, cji, sr, r1, &ctx->local_max[tid], &ctx->local_piv[tid], &nf);
            ctx->local_nf[tid] = nf ? 1u : 0u;

            sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);

            if (tid == 0) {
                bool any_nf = false;
                for (int t = 0; t < nthreads; ++t) {
                    if (ctx->local_nf[t]) any_nf = true;
                }
                if (any_nf) {
                    ctx->guard_fail = 1;
                } else {
                    int piv = j;
                    float max_abs = fabsf(cjr[j]) + fabsf(cji[j]);
                    for (int t = 0; t < nthreads; ++t) {
                        if (ctx->local_piv[t] >= 0 && ctx->local_max[t] > max_abs) {
                            max_abs = ctx->local_max[t];
                            piv = ctx->local_piv[t];
                        }
                    }
                    ipiv[j] = piv;
                    sme_lu_swap_rows(Pr, Pi, ld, sizeof(*Pr), jb0, jb_end, j, piv);
                    const float dr = Pr[(size_t)j * ld + (size_t)j];
                    const float di = Pi[(size_t)j * ld + (size_t)j];
                    const float pmag = hypotf(dr, di);
                    if (!isfinite(dr) || !isfinite(di) || !isfinite(pmag) ||
                        pmag < ZFP32_PIV_MIN || pmag > ZFP32_PIV_MAX) {
                        ctx->guard_fail = 1;
                    } else {
                        const ozaki_complex64_t inv = ozaki_z_div(
                            (ozaki_complex64_t){1.0, 0.0},
                            (ozaki_complex64_t){(double)dr, (double)di});
                        ctx->cur_inv_r = (float)inv.re;
                        ctx->cur_inv_i = (float)inv.im;
                        if (!isfinite(ctx->cur_inv_r) || !isfinite(ctx->cur_inv_i)) {
                            ctx->guard_fail = 1;
                        } else {
                            for (int c = j + 1; c < jb_end; ++c) {
                                ctx->cur_ur[c - (j + 1)] = Pr[(size_t)c * ld + (size_t)j];
                                ctx->cur_ui[c - (j + 1)] = Pi[(size_t)c * ld + (size_t)j];
                            }
                        }
                    }
                }
            }

            sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);
            if (ctx->guard_fail) return;

            if (j + 1 < m) {
                const int ur0 = (r0 > j + 1) ? r0 : (j + 1);
                cgetrf_planar_scale_and_rank1_rows(
                    Pr, Pi, ld, j, jb_end,
                    ctx->cur_inv_r, ctx->cur_inv_i,
                    ctx->cur_ur, ctx->cur_ui, ur0, r1);
            }
            /* No per-column trailing barrier needed for j < jb_end - 1: on j + 1 each thread's
             * ozaki_panel_icamax reads strictly its own disjoint [max(r0, j+1), r1) slice
             * written above, and tid==0 reads cjr[j+1] only AFTER Barrier 1 of j+1! */
        }
        /* Single barrier after the 8-col mini-panel ensures all threads' L writes finish before
         * right-column TRSM reads L[jb0..jb_end-1, jb0..jb_end-1]. */
        sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);

        cgetrf_finish_block(Pr, Pi, ld, n, jb0, kb, ipiv, tid, nthreads);

        sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);

        if (jb_end < n && jb_end < m) {
            const int tr0 = (r0 > jb_end) ? r0 : jb_end;
            ozaki_panel_cgetrf_update(Pr, Pi, ld, jb0, kb, jb_end, n, tr0, r1, 0);
            sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);
        }
    }
}
#endif

static int cgetrf_planar_leaf_fp32(
    int m, int n, float *Pr, float *Pi, size_t ld, int *ipiv) {
    const int k_min = min_int(m, n);
#if OZAKI_SME_HAVE_GCD_NEON
    if (m >= 1024 && k_min >= 8) {
        const int team_n = sme_panel_threads();
        if (team_n >= 2) {
            cgetrf_leaf_team_ctx_t ctx;
            memset(&ctx, 0, sizeof(ctx));
            ctx.Pr = Pr; ctx.Pi = Pi; ctx.ld = ld;
            ctx.m = m; ctx.n = n; ctx.k_min = k_min;
            ctx.ipiv = ipiv;
            sme_team_barrier_init(&ctx.bar, team_n);
            if (ozaki_sme_run_team(team_n, cgetrf_leaf_team_worker, &ctx) == 0) {
                return ctx.guard_fail;
            }
        }
    }
#endif

    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = min_int(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        for (int j = jb0; j < jb_end; ++j) {
            float *cjr = Pr + (size_t)j * ld;
            float *cji = Pi + (size_t)j * ld;
            float max_abs = 0.0f;
            int piv = j;
            bool nf = false;
            ozaki_panel_icamax(cjr, cji, j, m, &max_abs, &piv, &nf);
            if (nf) return 1;
            ipiv[j] = piv;
            sme_lu_swap_rows(Pr, Pi, ld, sizeof(*Pr), jb0, jb_end, j, piv);
            const float dr = cjr[j], di = cji[j];
            const float pmag = hypotf(dr, di);
            if (!isfinite(dr) || !isfinite(di) || !isfinite(pmag) ||
                pmag < ZFP32_PIV_MIN || pmag > ZFP32_PIV_MAX) {
                return 1;
            }
            if (j + 1 >= m) continue;
            const ozaki_complex64_t inv = ozaki_z_div(
                (ozaki_complex64_t){1.0, 0.0},
                (ozaki_complex64_t){(double)dr, (double)di});
            const float inv_r = (float)inv.re, inv_i = (float)inv.im;
            if (!isfinite(inv_r) || !isfinite(inv_i)) return 1;
            float ur_row[8], ui_row[8];
            for (int c = j + 1; c < jb_end; ++c) {
                ur_row[c - (j + 1)] = Pr[(size_t)c * ld + (size_t)j];
                ui_row[c - (j + 1)] = Pi[(size_t)c * ld + (size_t)j];
            }
            cgetrf_planar_scale_and_rank1_rows(
                Pr, Pi, ld, j, jb_end, inv_r, inv_i, ur_row, ui_row, j + 1, m);
        }

        cgetrf_finish_block(Pr, Pi, ld, n, jb0, kb, ipiv, 0, 1);
        const int n_right = n - jb_end;
        if (n_right > 0) {
            const int m_rem = m - jb_end;
            if (m_rem > 0) {
#if OZAKI_SME_HAVE_GCD_NEON
                if (m_rem >= 1024 && n_right >= 4) {
                    const size_t r_chunk = 512u;
                    const size_t nchunks = ((size_t)m_rem + r_chunk - 1u) / r_chunk;
                    ozaki_cpu_dispatch_owned(nchunks, ^(size_t ch) {
                        const int r0 = jb_end + (int)(ch * r_chunk);
                        const int r1 = min_int(r0 + (int)r_chunk, m);
                        ozaki_panel_cgetrf_update(Pr, Pi, ld, jb0, kb, jb_end, n, r0, r1, 0);
                    });
                } else
#endif
                {
                    ozaki_panel_cgetrf_update(Pr, Pi, ld, jb0, kb, jb_end, n, jb_end, m, 0);
                }
            }
        }
    }
    return 0;
}

static int cgetrf_planar_rec(
    int m, int n, float *Pr, float *Pi, int pld, int *ipiv) {
    const int leaf_blk = ZFP32_GETRF_PANEL_BLOCK;
    const int k_min = min_int(m, n);
    if (k_min <= leaf_blk) {
        return cgetrf_planar_leaf_fp32(m, n, Pr, Pi, (size_t)pld, ipiv);
    }
    const int n1 = split_half_aligned(k_min, leaf_blk);
    const int n2 = n - n1;
    int rc = cgetrf_planar_rec(m, n1, Pr, Pi, pld, ipiv);
    if (rc != 0) return rc;

    float *Pr_right = Pr + (size_t)n1 * (size_t)pld;
    float *Pi_right = Pi + (size_t)n1 * (size_t)pld;
    c_laswp_planar(n2, Pr_right, Pi_right, (size_t)pld, 0, n1, ipiv);
    if (ctrsm_left_lower_unit_planar_rec(n1, n2, Pr, Pi, pld, Pr_right, Pi_right, pld) != 0) {
        return 1;
    }

    const int m2 = m - n1;
    if (m2 > 0) {
        if (cgemm_sub_planar_fp32(
                OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, false,
                m2, n2, n1,
                Pr + n1, Pi + n1, pld,
                Pr_right, Pi_right, pld,
                Pr_right + n1, Pi_right + n1, pld) != 0) {
            return 1;
        }
    }

    rc = cgetrf_planar_rec(m2, n2, Pr_right + n1, Pi_right + n1, pld, ipiv + n1);
    if (rc != 0) return rc;

    const int k2 = min_int(m2, n2);
    for (int i = 0; i < k2; ++i) {
        ipiv[n1 + i] += n1;
    }
    c_laswp_planar(n1, Pr, Pi, (size_t)pld, n1, n1 + k2, ipiv);
    return 0;
}

/* Validate the full scan before committing to FP32. Cholesky applies
 * its own half-exponent limit after rounding down to an even shift. */
static bool panel_exponent(double maximum, double min_nonzero, int *exponent) {
    if (!isfinite(maximum) || !(min_nonzero > 0.0) || min_nonzero > maximum) return false;
    int minimum;
    (void)frexp(maximum, exponent);
    (void)frexp(min_nonzero, &minimum);
    return *exponent - minimum <= ZFP32_MAX_RANGE_BITS;
}

typedef enum { PACK_VALID, PACK_ZERO, PACK_REJECT } pack_result;

/* Sampling happens before acquiring the scratch slot. Fuse the exact
 * range scan with packing, then repack only if the estimate missed. */
static pack_result pack_guarded(
    int m, int n, const ozaki_complex64_t *A, int lda,
    int limit, bool sampled, int *exponent, float *re, float *im, size_t ld) {
    double maximum, minimum;
    if (!zfp32_scan_and_pack_rect_fp64(m, n, A, lda, ldexp(1.0, -*exponent),
                                       re, im, ld, &maximum, &minimum)) return PACK_REJECT;
    if (maximum == 0.0) return PACK_ZERO;
    int exact;
    if (!panel_exponent(maximum, minimum, &exact) || abs(exact) > limit) return PACK_REJECT;
    if (!sampled || abs(exact - *exponent) > 16) {
        zfp32_pack_rect_to_planar(m, n, A, lda, ldexp(1.0, -exact), re, im, ld);
        *exponent = exact;
    }
    return PACK_VALID;
}

int ozaki_sme_neon_zgetrf_panel_fp32_guarded(
    int m, int n, ozaki_complex64_t *A, int lda, int *ipiv) {
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    const int k_min = min_int(m, n);
    if (!sme_getrf_valid(m, n, A, lda, sizeof(*A), ipiv)) return -1;

    int exponent;
    bool sampled;
    if (!zfp32_sample_rect_exp(m, n, A, lda, ZFP32_MAX_EXP_ABS, &exponent, &sampled)) return 1;

    const size_t pld = zfp32_conflict_free_ld(m);
    if ((size_t)n > SIZE_MAX / (2u * pld)) return 1;
    const size_t plane_elems = pld * (size_t)n;
    sme_cache *lease = NULL;
    float *scratch = sme_borrow(SME_CPANEL, 2u * plane_elems, &lease);
    if (!scratch) return 1;

    float *Pr = scratch;
    float *Pi = scratch + plane_elems;
    if (pack_guarded(m, n, A, lda, ZFP32_MAX_EXP_ABS, sampled, &exponent, Pr, Pi, pld) != PACK_VALID) {
        sme_release(scratch, lease);
        return 1;
    }

    int stack_ipiv[2048];
    int *ipiv_tmp = (k_min <= 2048) ? stack_ipiv : (int *)malloc((size_t)k_min * sizeof(int));
    if (!ipiv_tmp) {
        sme_release(scratch, lease);
        return 1;
    }

    /* Keep both outputs private until every finite and U-growth check passes. */
    const bool ok = cgetrf_planar_rec(m, n, Pr, Pi, (int)pld, ipiv_tmp) == 0 &&
                    zfp32_check_planar(m, n, Pr, Pi, pld, false, true, false, ZFP32_OUT_MAX);
    if (ok) {
        memcpy(ipiv, ipiv_tmp, (size_t)k_min * sizeof(int));
        zfp32_unpack_planar_to_fp64(m, n, Pr, Pi, pld, ldexp(1.0, exponent), true, false, A, lda);
    }
    if (ipiv_tmp != stack_ipiv) free(ipiv_tmp);
    sme_release(scratch, lease);
    return ok ? 0 : 1;
}

/* ============================================================================
 * Guarded planar FP32 complex Cholesky Primitives
 *   - ozaki_sme_neon_ztrsm_right_lower_conjtrans_fp32_guarded
 *   - ozaki_sme_neon_zpotrf_lower_fp32_guarded
 *   - ozaki_sme_neon_zherk_lower_fp32_guarded
 * Strictly preserve strict upper triangle bit-for-bit & Im(diag) == 0.0!
 * ============================================================================ */

/* Planar float32x4_t leaf for X * L^H = B where (Lr, Li) hold UNCONJUGATED lower L. */
static void ctrsm_right_lower_conjtrans_planar_leaf_range(
    size_t m_sz, int n, size_t t0, size_t t1,
    const float *diag_r, const float *diag_i,
    const float *lp_r, const float *lp_i,
    float *Br, float *Bi, size_t ldb_sz) {
    const size_t r_tile = 32u;
    const size_t n_sz = (size_t)n;
    float tr[ZFP32_RIGHT_TRSM_BLOCK][32];
    float ti[ZFP32_RIGHT_TRSM_BLOCK][32];

    for (size_t t = t0; t < t1; ++t) {
        const size_t r0 = t * r_tile;
        const size_t len = (r0 + r_tile <= m_sz) ? r_tile : (m_sz - r0);
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(tr[j], Br + j * ldb_sz + r0, len * sizeof(float));
            memcpy(ti[j], Bi + j * ldb_sz + r0, len * sizeof(float));
        }
        for (int k = 0; k < n; ++k) {
            /* Divide by conj(L(k,k)) = (dr, -di) using FP64-exact pre-inverted reciprocal. */
            const float dr = diag_r[k], di = diag_i[k];
            float *kr = tr[k], *ki = ti[k];
            if (di == 0.0f) {
                const float inv = (float)(1.0 / (double)dr);
                size_t r = 0;
#if OZAKI_SME_HAVE_GCD_NEON
                const float32x4_t vinv = vdupq_n_f32(inv);
                for (; r + 3u < len; r += 4u) {
                    vst1q_f32(kr + r, vmulq_f32(vld1q_f32(kr + r), vinv));
                    vst1q_f32(ki + r, vmulq_f32(vld1q_f32(ki + r), vinv));
                }
#endif
                for (; r < len; ++r) { kr[r] *= inv; ki[r] *= inv; }
            } else {
                const ozaki_complex64_t inv = ozaki_z_div(
                    (ozaki_complex64_t){1.0, 0.0},
                    (ozaki_complex64_t){(double)dr, -(double)di});
                const float ir = (float)inv.re, ii = (float)inv.im;
                size_t r = 0;
#if OZAKI_SME_HAVE_GCD_NEON
                const float32x4_t vir = vdupq_n_f32(ir);
                const float32x4_t vii = vdupq_n_f32(ii);
                for (; r + 3u < len; r += 4u) {
                    const float32x4_t xr = vld1q_f32(kr + r);
                    const float32x4_t xi = vld1q_f32(ki + r);
                    vst1q_f32(kr + r, vfmsq_f32(vmulq_f32(xr, vir), xi, vii));
                    vst1q_f32(ki + r, vfmaq_f32(vmulq_f32(xr, vii), xi, vir));
                }
#endif
                for (; r < len; ++r) {
                    const float xr = kr[r], xi = ki[r];
                    kr[r] = xr * ir - xi * ii;
                    ki[r] = xr * ii + xi * ir;
                }
            }

            const float *lkr = lp_r + (size_t)k * n_sz;
            const float *lki = lp_i + (size_t)k * n_sz;
            for (int j = k + 1; j < n; ++j) {
                const float sr = lkr[j], si = lki[j];
                if (sr == 0.0f && si == 0.0f) continue;
                float *jr = tr[j], *ji = ti[j];
                size_t r = 0;
#if OZAKI_SME_HAVE_GCD_NEON
                const float32x4_t vsr = vdupq_n_f32(sr);
                const float32x4_t vsi = vdupq_n_f32(si);
                for (; r + 3u < len; r += 4u) {
                    const float32x4_t vkr = vld1q_f32(kr + r);
                    const float32x4_t vki = vld1q_f32(ki + r);
                    float32x4_t vjr = vld1q_f32(jr + r);
                    float32x4_t vji = vld1q_f32(ji + r);
                    /* Subtract (vkr + i vki) * (sr - i si) = (vkr*sr + vki*si) + i (vki*sr - vkr*si) */
                    vjr = vfmsq_f32(vfmsq_f32(vjr, vkr, vsr), vki, vsi);
                    vji = vfmaq_f32(vfmsq_f32(vji, vki, vsr), vkr, vsi);
                    vst1q_f32(jr + r, vjr);
                    vst1q_f32(ji + r, vji);
                }
#endif
                for (; r < len; ++r) {
                    const float xr = kr[r], xi = ki[r];
                    jr[r] -= (xr * sr + xi * si);
                    ji[r] -= (xi * sr - xr * si);
                }
            }
        }
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(Br + j * ldb_sz + r0, tr[j], len * sizeof(float));
            memcpy(Bi + j * ldb_sz + r0, ti[j], len * sizeof(float));
        }
    }
}

static int ctrsm_right_lower_conjtrans_planar_leaf(
    int m, int n, const float *Lr, const float *Li, int ldl,
    float *Br, float *Bi, int ldb) {
    float diag_r[ZFP32_RIGHT_TRSM_BLOCK], diag_i[ZFP32_RIGHT_TRSM_BLOCK];
    float lp_r[ZFP32_RIGHT_TRSM_BLOCK * ZFP32_RIGHT_TRSM_BLOCK];
    float lp_i[ZFP32_RIGHT_TRSM_BLOCK * ZFP32_RIGHT_TRSM_BLOCK];
    for (int k = 0; k < n; ++k) {
        const float *lkr = Lr + (size_t)k * (size_t)ldl;
        const float *lki = Li + (size_t)k * (size_t)ldl;
        const float dr = lkr[k], di = lki[k];
        const float dmag = hypotf(dr, di);
        if (!isfinite(dr) || !isfinite(di) || !isfinite(dmag) ||
            dmag < ZFP32_PIV_MIN || dmag > ZFP32_PIV_MAX) {
            return 1;
        }
        diag_r[k] = dr;
        diag_i[k] = di;
        float *dst_r = lp_r + (size_t)k * (size_t)n;
        float *dst_i = lp_i + (size_t)k * (size_t)n;
        for (int j = k + 1; j < n; ++j) {
            dst_r[j] = lkr[j];
            dst_i[j] = lki[j];
        }
    }
    const size_t m_sz = (size_t)m, ldb_sz = (size_t)ldb;
    const size_t ntiles = (m_sz + 31u) / 32u;
#if OZAKI_SME_HAVE_GCD_NEON
    if (m >= 256 && ntiles > 4u) {
        const float *dr = diag_r, *di = diag_i, *pr = lp_r, *pi = lp_i;
        zfp32_each_range(ntiles, 4, ^(size_t first, size_t end) {
            ctrsm_right_lower_conjtrans_planar_leaf_range(
                m_sz, n, first, end, dr, di, pr, pi, Br, Bi, ldb_sz);
        });
        return 0;
    }
#endif
    ctrsm_right_lower_conjtrans_planar_leaf_range(
        m_sz, n, 0u, ntiles, diag_r, diag_i, lp_r, lp_i, Br, Bi, ldb_sz);
    return 0;
}

static int ctrsm_right_lower_conjtrans_planar_rec(
    int m, int n, const float *Lr, const float *Li, int ldl,
    float *Br, float *Bi, int ldb) {
    if (n <= ZFP32_RIGHT_TRSM_BLOCK) {
        return ctrsm_right_lower_conjtrans_planar_leaf(m, n, Lr, Li, ldl, Br, Bi, ldb);
    }
    const int n1 = split_half_aligned(n, ZFP32_RIGHT_TRSM_BLOCK);
    const int n2 = n - n1;
    int rc = ctrsm_right_lower_conjtrans_planar_rec(m, n1, Lr, Li, ldl, Br, Bi, ldb);
    if (rc != 0) return rc;

    float *B2r = Br + (size_t)n1 * (size_t)ldb;
    float *B2i = Bi + (size_t)n1 * (size_t)ldb;
    if (cgemm_sub_planar_fp32(
            OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, true /* conj_b */,
            m, n2, n1,
            Br, Bi, ldb,
            Lr + n1, Li + n1, ldl,
            B2r, B2i, ldb) != 0) {
        return 1;
    }
    const size_t loff = (size_t)n1 * (size_t)ldl + (size_t)n1;
    return ctrsm_right_lower_conjtrans_planar_rec(
        m, n2, Lr + loff, Li + loff, ldl, B2r, B2i, ldb);
}

int ozaki_sme_neon_ztrsm_right_lower_conjtrans_fp32_guarded(
    int m, int n, const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *B, int ldb) {
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!sme_disjoint(L, n, n, ldl, B, m, n, ldb, sizeof(ozaki_complex64_t))) return -1;

    double max_l, min_l;
    int exp_l, exp_b;
    bool sampled;
    if (!zfp32_scan_lower_fp64(n, L, ldl, false, &max_l, &min_l) ||
        !panel_exponent(max_l, min_l, &exp_l) || abs(exp_l) > ZFP32_MAX_EXP_ABS) return 1;
    if (!zfp32_sample_rect_exp(m, n, B, ldb, ZFP32_MAX_EXP_ABS, &exp_b, &sampled)) return 1;

    const size_t ldl_p = zfp32_conflict_free_ld(n);
    const size_t ldb_p = zfp32_conflict_free_ld(m);
    if ((size_t)n > SIZE_MAX / (2u * ldl_p) || (size_t)n > SIZE_MAX / (2u * ldb_p)) return 1;
    const size_t l_elems = ldl_p * (size_t)n;
    const size_t b_elems = ldb_p * (size_t)n;
    if (2u * l_elems > SIZE_MAX - 2u * b_elems) return 1;

    sme_cache *lease = NULL;
    float *scratch = sme_borrow(SME_CPANEL, 2u * l_elems + 2u * b_elems, &lease);
    if (!scratch) return 1;

    float *Lr = scratch;
    float *Li = Lr + l_elems;
    float *Br = Li + l_elems;
    float *Bi = Br + b_elems;

    const pack_result packed = pack_guarded(m, n, B, ldb, ZFP32_MAX_EXP_ABS, sampled,
                                            &exp_b, Br, Bi, ldb_p);
    if (packed != PACK_VALID) {
        /* A zero RHS is already solved because L has valid nonzero pivots. */
        sme_release(scratch, lease);
        return packed == PACK_ZERO ? 0 : 1;
    }

    const int exp_x = exp_b - exp_l;
    if (abs(exp_x) > ZFP32_MAX_EXP_ABS) {
        sme_release(scratch, lease);
        return 1;
    }
    zfp32_pack_lower_to_planar(n, L, ldl, ldexp(1.0, -exp_l), Lr, Li, ldl_p);
    const bool ok = ctrsm_right_lower_conjtrans_planar_rec(
                        m, n, Lr, Li, (int)ldl_p, Br, Bi, (int)ldb_p) == 0 &&
                    zfp32_check_planar(m, n, Br, Bi, ldb_p, false, false, true, ZFP32_OUT_MAX);
    if (ok) {
        zfp32_unpack_planar_to_fp64(m, n, Br, Bi, ldb_p, ldexp(1.0, exp_x), false, false, B, ldb);
    }

    sme_release(scratch, lease);
    return ok ? 0 : 1;
}

/* Planar float32x4_t Cholesky leaf (n <= 64). Reads/writes ONLY lower triangle of (Pr, Pi). */
static int cpotrf_lower_planar_leaf_fp32(int n, float *Pr, float *Pi, int pld) {
    float br[ZFP32_POTRF_LEAF][ZFP32_POTRF_LEAF];
    float bi[ZFP32_POTRF_LEAF][ZFP32_POTRF_LEAF];
    const size_t pld_sz = (size_t)pld;
    for (int j = 0; j < n; ++j) {
        memcpy(&br[j][j], Pr + (size_t)j * pld_sz + (size_t)j, (size_t)(n - j) * sizeof(float));
        memcpy(&bi[j][j], Pi + (size_t)j * pld_sz + (size_t)j, (size_t)(n - j) * sizeof(float));
    }

    for (int j = 0; j < n; ++j) {
        const float diag_re = br[j][j];
        if (!isfinite(diag_re) || diag_re < ZFP32_PIV_MIN || diag_re > ZFP32_PIV_MAX) {
            return 1;
        }
        const float ljj = (float)sqrt((double)diag_re);
        if (!isfinite(ljj) || ljj <= 0.0f) return 1;
        br[j][j] = ljj;
        bi[j][j] = 0.0f;

        const float inv = (float)(1.0 / (double)ljj);
        int i = j + 1;
#if OZAKI_SME_HAVE_GCD_NEON
        const float32x4_t vinv = vdupq_n_f32(inv);
        for (; i + 3 < n; i += 4) {
            vst1q_f32(&br[j][i], vmulq_f32(vld1q_f32(&br[j][i]), vinv));
            vst1q_f32(&bi[j][i], vmulq_f32(vld1q_f32(&bi[j][i]), vinv));
        }
#endif
        for (; i < n; ++i) {
            br[j][i] *= inv;
            bi[j][i] *= inv;
        }

        const float *ljr = br[j], *lji = bi[j];
        for (int c = j + 1; c < n; ++c) {
            const float sr = ljr[c], si = lji[c];
            if (sr == 0.0f && si == 0.0f) continue;
            float *cr = br[c], *ci = bi[c];
            cr[c] -= (sr * sr + si * si);
            int r = c + 1;
#if OZAKI_SME_HAVE_GCD_NEON
            const float32x4_t vsr = vdupq_n_f32(sr);
            const float32x4_t vsi = vdupq_n_f32(si);
            for (; r + 3 < n; r += 4) {
                const float32x4_t lrv = vld1q_f32(ljr + r);
                const float32x4_t liv = vld1q_f32(lji + r);
                float32x4_t crv = vld1q_f32(cr + r);
                float32x4_t civ = vld1q_f32(ci + r);
                crv = vfmsq_f32(vfmsq_f32(crv, lrv, vsr), liv, vsi);
                civ = vfmaq_f32(vfmsq_f32(civ, liv, vsr), lrv, vsi);
                vst1q_f32(cr + r, crv);
                vst1q_f32(ci + r, civ);
            }
#endif
            for (; r < n; ++r) {
                const float lr = ljr[r], li = lji[r];
                cr[r] -= (lr * sr + li * si);
                ci[r] -= (li * sr - lr * si);
            }
        }
    }

    for (int j = 0; j < n; ++j) {
        memcpy(Pr + (size_t)j * pld_sz + (size_t)j, &br[j][j], (size_t)(n - j) * sizeof(float));
        memcpy(Pi + (size_t)j * pld_sz + (size_t)j, &bi[j][j], (size_t)(n - j) * sizeof(float));
    }
    return 0;
}

static int cpotrf_lower_planar_rec(
    int n, float *Pr, float *Pi, int pld, float *W_tmp) {
    if (n <= ZFP32_POTRF_LEAF) {
        return cpotrf_lower_planar_leaf_fp32(n, Pr, Pi, pld);
    }
    const int n1 = split_half_aligned(n, ZFP32_POTRF_LEAF);
    const int n2 = n - n1;
    int rc = cpotrf_lower_planar_rec(n1, Pr, Pi, pld, W_tmp);
    if (rc != 0) return rc;

    float *A21r = Pr + n1, *A21i = Pi + n1;
    rc = ctrsm_right_lower_conjtrans_planar_rec(n2, n1, Pr, Pi, pld, A21r, A21i, pld);
    if (rc != 0) return rc;

    /* Private planar scratch A22 -= A21 * A21^H (strict upper of private scratch unused!):
     *   Pr22 -= A21r*A21r^T + A21i*A21i^T
     *   W_tmp = A21i*A21r^T  =>  Pi22_lower -= W_tmp - W_tmp^T, diag(Pi22) = 0 */
    const size_t off22 = (size_t)n1 * (size_t)pld + (size_t)n1;
    float *A22r = Pr + off22, *A22i = Pi + off22;
    const size_t w_ld = zfp32_conflict_free_ld(n2);
    if (sme_plane_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, n2, n2, n1,
                           -1.0f, A21r, pld, A21r, pld, 1.0f, A22r, pld) != 0 ||
        sme_plane_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, n2, n2, n1,
                           -1.0f, A21i, pld, A21i, pld, 1.0f, A22r, pld) != 0 ||
        sme_plane_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, n2, n2, n1,
                           1.0f, A21i, pld, A21r, pld, 0.0f, W_tmp, (int)w_ld) != 0) {
        return 1;
    }
    const size_t pld_sz = (size_t)pld;
    for (int j0 = 0; j0 < n2; j0 += 16) {
        const int j1 = min_int(n2, j0 + 16);
        for (int i0 = j0; i0 < n2; i0 += 16) {
            const int i1 = min_int(n2, i0 + 16);
            for (int j = j0; j < j1; ++j) {
                float *ci = A22i + (size_t)j * pld_sz;
                const float *wj = W_tmp + (size_t)j * w_ld;
                if (i0 == j0) ci[j] = 0.0f;
                const int istart = (i0 > j + 1) ? i0 : (j + 1);
                for (int i = istart; i < i1; ++i) {
                    ci[i] -= (wj[i] - W_tmp[(size_t)i * w_ld + (size_t)j]);
                }
            }
        }
    }

    return cpotrf_lower_planar_rec(n2, A22r, A22i, pld, W_tmp);
}

int ozaki_sme_neon_zpotrf_lower_fp32_guarded(
    int n, ozaki_complex64_t *A, int lda) {
    if (n < 0) return -1;
    if (n == 0) return 0;
    size_t span;
    if (!sme_span(A, n, n, lda, sizeof(ozaki_complex64_t), &span)) return -1;

    double maximum, minimum;
    int exponent;
    if (!zfp32_scan_lower_fp64(n, A, lda, true, &maximum, &minimum) ||
        !panel_exponent(maximum, minimum, &exponent)) return 1;

    /* Scale A by 2^(-2e) so its factor only needs the exact shift 2^e. */
    const int e_half = exponent >= 0 ? exponent / 2 : -((-exponent + 1) / 2);
    if (abs(e_half) > ZFP32_MAX_CHOL_HALF_EXP) return 1;
    const double scale_down_a = ldexp(1.0, -2 * e_half);
    const double scale_up_l = ldexp(1.0, e_half);

    const size_t pld = zfp32_conflict_free_ld(n);
    const size_t plane_elems = pld * (size_t)n;
    const size_t max_w_side = (size_t)n / 2u + (size_t)ZFP32_POTRF_LEAF;
    const size_t max_w_ld = zfp32_conflict_free_ld((int)max_w_side);
    const size_t w_tmp_elems = max_w_ld * max_w_side + 16u;
    if (2u * plane_elems > SIZE_MAX - w_tmp_elems) return 1;

    sme_cache *lease = NULL;
    float *scratch = sme_borrow(SME_CPANEL, 2u * plane_elems + w_tmp_elems, &lease);
    if (!scratch) return 1;

    float *Pr = scratch;
    float *Pi = Pr + plane_elems;
    float *W_tmp = Pi + plane_elems;

    zfp32_pack_lower_to_planar(n, A, lda, scale_down_a, Pr, Pi, pld);

    bool ok = cpotrf_lower_planar_rec(n, Pr, Pi, (int)pld, W_tmp) == 0 &&
              zfp32_check_planar(n, n, Pr, Pi, pld, true, false, true, ZFP32_OUT_MAX);
    for (int j = 0; ok && j < n; ++j) {
        const float d = Pr[(size_t)j * pld + (size_t)j];
        ok = isfinite(d) && d > 0.0f;
    }
    if (ok) {
        zfp32_unpack_planar_to_fp64(n, n, Pr, Pi, pld, scale_up_l, false, true, A, lda);
    }

    sme_release(scratch, lease);
    return ok ? 0 : 1;
}

static void zherk_fp32_epilogue_cols(
    int j0, int j1, int n, size_t ldc_sz, size_t ld_rw,
    double alpha_scaled, double beta,
    const float *R, const float *W, ozaki_complex64_t *C) {
    /* 16x16 cache-tiled lower-triangle epilogue eliminates stride-4096 L1D set conflicts on W^T! */
    for (int jb0 = j0; jb0 < j1; jb0 += 16) {
        const int jb1 = min_int(j1, jb0 + 16);
        for (int ib0 = jb0; ib0 < n; ib0 += 16) {
            const int ib1 = min_int(n, ib0 + 16);
            for (int j = jb0; j < jb1; ++j) {
                ozaki_complex64_t *col = C + (size_t)j * ldc_sz;
                const float *rj = R + (size_t)j * ld_rw;
                const float *wj = W + (size_t)j * ld_rw;
                const int istart = (ib0 > j + 1) ? ib0 : (j + 1);
                if (beta == 0.0) {
                    if (ib0 == jb0) {
                        col[j].re = alpha_scaled * (double)rj[j];
                        col[j].im = 0.0;
                    }
                    for (int i = istart; i < ib1; ++i) {
                        col[i].re = alpha_scaled * (double)rj[i];
                        col[i].im = alpha_scaled * ((double)wj[i] - (double)W[(size_t)i * ld_rw + (size_t)j]);
                    }
                } else if (beta == 1.0) {
                    if (ib0 == jb0) {
                        col[j].re += alpha_scaled * (double)rj[j];
                    }
                    for (int i = istart; i < ib1; ++i) {
                        col[i].re += alpha_scaled * (double)rj[i];
                        col[i].im += alpha_scaled * ((double)wj[i] - (double)W[(size_t)i * ld_rw + (size_t)j]);
                    }
                } else {
                    if (ib0 == jb0) {
                        col[j].re = alpha_scaled * (double)rj[j] + beta * col[j].re;
                        col[j].im = beta * col[j].im;
                    }
                    for (int i = istart; i < ib1; ++i) {
                        col[i].re = alpha_scaled * (double)rj[i] + beta * col[i].re;
                        col[i].im = alpha_scaled * ((double)wj[i] - (double)W[(size_t)i * ld_rw + (size_t)j]) + beta * col[i].im;
                    }
                }
            }
        }
    }
}

/* Guarded planar FP32 ZHERK: computes U = A * A^H in power-of-2 scaled FP32, then
 * accumulates C_lower = alpha * U + beta * C_lower in FP64! Strict upper triangle
 * of C is NEVER read or written; C is 100% untouched on any guard rejection. */
int ozaki_sme_neon_zherk_lower_fp32_guarded(
    int n, int k, double alpha, const ozaki_complex64_t *A, int lda,
    double beta, ozaki_complex64_t *C, int ldc) {
    if (n < 0 || k < 0) return -1;
    if (n == 0) return 0;
    size_t span;
    if (!sme_span(C, n, n, ldc, sizeof(ozaki_complex64_t), &span)) return -1;
    if (!isfinite(alpha) || !isfinite(beta)) return 1;
    if (alpha == 0.0 || k == 0) return 1; /* let FP64 handle trivial scale/zero cleanly */
    if (!sme_disjoint(A, n, k, lda, C, n, n, ldc, sizeof(ozaki_complex64_t))) return -1;

    int exponent;
    bool sampled;
    if (!zfp32_sample_rect_exp(n, k, A, lda, ZFP32_MAX_CHOL_HALF_EXP, &exponent, &sampled)) return 1;

    const size_t n_sz = (size_t)n;
    const size_t pld_a = zfp32_conflict_free_ld(n);
    const size_t a_elems = pld_a * (size_t)k;
    const size_t ld_rw = pld_a;
    const size_t nn = ld_rw * n_sz;
    if (2u * a_elems > SIZE_MAX - 2u * nn) return 1;

    sme_cache *lease = NULL;
    float *scratch = sme_borrow(SME_CPANEL, 2u * a_elems + 2u * nn, &lease);
    if (!scratch) return 1;

    float *Ar = scratch;
    float *Ai = Ar + a_elems;
    float *R  = Ai + a_elems;
    float *W  = R + nn;

    if (pack_guarded(n, k, A, lda, ZFP32_MAX_CHOL_HALF_EXP, sampled,
                     &exponent, Ar, Ai, pld_a) != PACK_VALID) {
        sme_release(scratch, lease);
        return 1;
    }
    const double alpha_scaled = alpha * ldexp(1.0, 2 * exponent);
    if (!isfinite(alpha_scaled)) {
        sme_release(scratch, lease);
        return 1;
    }

    int rc = 0;
    if (sme_plane_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, n, n, k,
                           1.0f, Ar, (int)pld_a, Ar, (int)pld_a, 0.0f, R, (int)ld_rw) != 0 ||
        sme_plane_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, n, n, k,
                           1.0f, Ai, (int)pld_a, Ai, (int)pld_a, 1.0f, R, (int)ld_rw) != 0 ||
        sme_plane_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, n, n, k,
                           1.0f, Ai, (int)pld_a, Ar, (int)pld_a, 0.0f, W, (int)ld_rw) != 0) {
        rc = 1;
    }

    if (rc == 0 && !zfp32_check_planar(n, n, R, W, ld_rw, false, false, true, ZFP32_OUT_MAX)) {
        rc = 1;
    }

    if (rc == 0) {
        const size_t ldc_sz = (size_t)ldc;
#if OZAKI_SME_HAVE_GCD_NEON
        if (n >= 128) {
            zfp32_each_range(n, 16, ^(size_t first, size_t end) {
                zherk_fp32_epilogue_cols(first, end, n, ldc_sz, ld_rw, alpha_scaled, beta, R, W, C);
            });
        } else
#endif
        {
            zherk_fp32_epilogue_cols(0, n, n, ldc_sz, ld_rw, alpha_scaled, beta, R, W, C);
        }
    }

    sme_release(scratch, lease);
    return (rc == 0) ? 0 : 1;
}
