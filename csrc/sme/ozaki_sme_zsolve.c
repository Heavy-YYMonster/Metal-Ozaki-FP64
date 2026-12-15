#include "ozaki_sme_complex.h"

#if OZAKI_SME_HAVE_GCD_NEON
#include <sys/sysctl.h>
#endif

/* Narrow left solves, triangular inversion and streaming residuals. */
enum {
    ZFAST_TRSM_NB              = 144,
    ZFAST_TRSM_LOWER_UNIT      = 0,
    ZFAST_TRSM_LOWER_NONUNIT   = 1,
    ZFAST_TRSM_UPPER           = 2,
    ZFAST_TRSM_LOWER_CONJTRANS = 3,
    ZSME_ZTRTRI_LEAF           = 64
};

/* Contiguous-column NEON trailing update for small blocks / diagonal recursion:
 * B_out[r0:r1, c] -= M[r0:r1, 0:kb] * X_blk[0:kb, c]. */
static void zfast_gemv_sub_rows(
    int r0, int r1, int kb, int nrhs,
    const ozaki_complex64_t *M, size_t ldm,
    const ozaki_complex64_t *X_blk, size_t ldx,
    ozaki_complex64_t *B_out, size_t ldb) {
    if (r0 >= r1 || kb <= 0 || nrhs <= 0) return;
    ozaki_complex64_t acc[256];
    for (int rb = r0; rb < r1; rb += 256) {
        const int re_end = min_int(r1, rb + 256);
        const int len = re_end - rb;
        for (int c = 0; c < nrhs; ++c) {
            const ozaki_complex64_t *xc = X_blk + (size_t)c * ldx;
            ozaki_complex64_t *bc = B_out + (size_t)c * ldb + (size_t)rb;
            memset(acc, 0, (size_t)len * sizeof(ozaki_complex64_t));
            int j = 0;
#if OZAKI_SME_HAVE_GCD_NEON
            for (; j + 3 < kb; j += 4) {
                const ozaki_complex64_t *m0 = M + (size_t)(j + 0) * ldm + (size_t)rb;
                const ozaki_complex64_t *m1 = M + (size_t)(j + 1) * ldm + (size_t)rb;
                const ozaki_complex64_t *m2 = M + (size_t)(j + 2) * ldm + (size_t)rb;
                const ozaki_complex64_t *m3 = M + (size_t)(j + 3) * ldm + (size_t)rb;
                const float64x2_t x0 = vld1q_f64((const double *)(xc + j + 0));
                const float64x2_t x1 = vld1q_f64((const double *)(xc + j + 1));
                const float64x2_t x2 = vld1q_f64((const double *)(xc + j + 2));
                const float64x2_t x3 = vld1q_f64((const double *)(xc + j + 3));
                int r = 0;
                for (; r + 1 < len; r += 2) {
                    float64x2x2_t av = vld2q_f64((const double *)(acc + r));
                    const float64x2x2_t v0 = vld2q_f64((const double *)(m0 + r));
                    av.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(av.val[0], v0.val[0], x0, 0), v0.val[1], x0, 1);
                    av.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(av.val[1], v0.val[0], x0, 1), v0.val[1], x0, 0);
                    const float64x2x2_t v1 = vld2q_f64((const double *)(m1 + r));
                    av.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(av.val[0], v1.val[0], x1, 0), v1.val[1], x1, 1);
                    av.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(av.val[1], v1.val[0], x1, 1), v1.val[1], x1, 0);
                    const float64x2x2_t v2 = vld2q_f64((const double *)(m2 + r));
                    av.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(av.val[0], v2.val[0], x2, 0), v2.val[1], x2, 1);
                    av.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(av.val[1], v2.val[0], x2, 1), v2.val[1], x2, 0);
                    const float64x2x2_t v3 = vld2q_f64((const double *)(m3 + r));
                    av.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(av.val[0], v3.val[0], x3, 0), v3.val[1], x3, 1);
                    av.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(av.val[1], v3.val[0], x3, 1), v3.val[1], x3, 0);
                    vst2q_f64((double *)(acc + r), av);
                }
                if (r < len) {
                    double ar = acc[r].re, ai = acc[r].im;
                    for (int u = 0; u < 4; ++u) {
                        const ozaki_complex64_t mv = M[(size_t)(j + u) * ldm + (size_t)(rb + r)];
                        const ozaki_complex64_t xv = xc[j + u];
                        ar += (mv.re * xv.re - mv.im * xv.im);
                        ai += (mv.re * xv.im + mv.im * xv.re);
                    }
                    acc[r].re = ar; acc[r].im = ai;
                }
            }
#endif
            for (; j < kb; ++j) {
                const ozaki_complex64_t xv = xc[j];
                if (xv.re == 0.0 && xv.im == 0.0) continue;
                const ozaki_complex64_t *mj = M + (size_t)j * ldm + (size_t)rb;
                int r = 0;
#if OZAKI_SME_HAVE_GCD_NEON
                const float64x2_t xvec = vld1q_f64((const double *)&xv);
                for (; r + 1 < len; r += 2) {
                    float64x2x2_t av = vld2q_f64((const double *)(acc + r));
                    const float64x2x2_t mv = vld2q_f64((const double *)(mj + r));
                    av.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(av.val[0], mv.val[0], xvec, 0), mv.val[1], xvec, 1);
                    av.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(av.val[1], mv.val[0], xvec, 1), mv.val[1], xvec, 0);
                    vst2q_f64((double *)(acc + r), av);
                }
#endif
                for (; r < len; ++r) {
                    acc[r].re += (mj[r].re * xv.re - mj[r].im * xv.im);
                    acc[r].im += (mj[r].re * xv.im + mj[r].im * xv.re);
                }
            }
            for (int r = 0; r < len; ++r) {
                bc[r].re -= acc[r].re;
                bc[r].im -= acc[r].im;
            }
        }
    }
}

/* Full-column 2-col NEON accumulator (+=):
 * Keeps strictly 3 contiguous sequential memory streams (a0, a1, yc) to saturate Apple Silicon
 * hardware prefetchers at 240+ GB/s (eliminates short-burst DRAM page-miss stalls). */
static void zfast_gemv_col_accum_add_4col(
    int rows, int j0, int j1, int nrhs,
    const ozaki_complex64_t *M, size_t ldm,
    const ozaki_complex64_t *X_blk, size_t ldx,
    ozaki_complex64_t *y_loc, size_t ldy) {
    if (rows <= 0 || j0 >= j1 || nrhs <= 0) return;
    for (int c = 0; c < nrhs; ++c) {
        const ozaki_complex64_t *xc = X_blk + (size_t)c * ldx;
        ozaki_complex64_t *yc = y_loc + (size_t)c * ldy;
        int j = j0;
#if OZAKI_SME_HAVE_GCD_NEON
        for (; j + 1 < j1; j += 2) {
            const ozaki_complex64_t *a0 = M + (size_t)j * ldm;
            const ozaki_complex64_t *a1 = a0 + ldm;
            const float64x2_t x0 = vld1q_f64((const double *)(xc + j));
            const float64x2_t x1 = vld1q_f64((const double *)(xc + j + 1));
            int i = 0;
            for (; i + 3 < rows; i += 4) {
                const float64x2x2_t u0 = vld2q_f64((const double *)(a0 + i));
                const float64x2x2_t u1 = vld2q_f64((const double *)(a0 + i + 2));
                const float64x2x2_t v0 = vld2q_f64((const double *)(a1 + i));
                const float64x2x2_t v1 = vld2q_f64((const double *)(a1 + i + 2));
                float64x2x2_t y0 = vld2q_f64((const double *)(yc + i));
                float64x2x2_t y1 = vld2q_f64((const double *)(yc + i + 2));
                y0.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(y0.val[0], u0.val[0], x0, 0), u0.val[1], x0, 1);
                y0.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(y0.val[1], u0.val[0], x0, 1), u0.val[1], x0, 0);
                y1.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(y1.val[0], u1.val[0], x0, 0), u1.val[1], x0, 1);
                y1.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(y1.val[1], u1.val[0], x0, 1), u1.val[1], x0, 0);
                y0.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(y0.val[0], v0.val[0], x1, 0), v0.val[1], x1, 1);
                y0.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(y0.val[1], v0.val[0], x1, 1), v0.val[1], x1, 0);
                y1.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(y1.val[0], v1.val[0], x1, 0), v1.val[1], x1, 1);
                y1.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(y1.val[1], v1.val[0], x1, 1), v1.val[1], x1, 0);
                vst2q_f64((double *)(yc + i), y0);
                vst2q_f64((double *)(yc + i + 2), y1);
            }
            for (; i + 1 < rows; i += 2) {
                const float64x2x2_t u0 = vld2q_f64((const double *)(a0 + i));
                const float64x2x2_t v0 = vld2q_f64((const double *)(a1 + i));
                float64x2x2_t y0 = vld2q_f64((const double *)(yc + i));
                y0.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(y0.val[0], u0.val[0], x0, 0), u0.val[1], x0, 1);
                y0.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(y0.val[1], u0.val[0], x0, 1), u0.val[1], x0, 0);
                y0.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(y0.val[0], v0.val[0], x1, 0), v0.val[1], x1, 1);
                y0.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(y0.val[1], v0.val[0], x1, 1), v0.val[1], x1, 0);
                vst2q_f64((double *)(yc + i), y0);
            }
            for (; i < rows; ++i) {
                const ozaki_complex64_t x0s = xc[j], x1s = xc[j + 1];
                yc[i].re += (a0[i].re * x0s.re - a0[i].im * x0s.im) + (a1[i].re * x1s.re - a1[i].im * x1s.im);
                yc[i].im += (a0[i].re * x0s.im + a0[i].im * x0s.re) + (a1[i].re * x1s.im + a1[i].im * x1s.re);
            }
        }
#endif
        for (; j < j1; ++j) {
            const ozaki_complex64_t xv = xc[j];
            if (xv.re == 0.0 && xv.im == 0.0) continue;
            const ozaki_complex64_t *aj = M + (size_t)j * ldm;
            int i = 0;
#if OZAKI_SME_HAVE_GCD_NEON
            const float64x2_t xvec = vld1q_f64((const double *)&xv);
            for (; i + 1 < rows; i += 2) {
                const float64x2x2_t av = vld2q_f64((const double *)(aj + i));
                float64x2x2_t yv = vld2q_f64((const double *)(yc + i));
                yv.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(yv.val[0], av.val[0], xvec, 0), av.val[1], xvec, 1);
                yv.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(yv.val[1], av.val[0], xvec, 1), av.val[1], xvec, 0);
                vst2q_f64((double *)(yc + i), yv);
            }
#endif
            for (; i < rows; ++i) {
                yc[i].re += (aj[i].re * xv.re - aj[i].im * xv.im);
                yc[i].im += (aj[i].re * xv.im + aj[i].im * xv.re);
            }
        }
    }
}

#if OZAKI_SME_HAVE_GCD_NEON
static inline void zfast_reduce_sub_rows(
    int r0, int r1, int nrhs, int nthreads,
    const ozaki_complex64_t *y_parts, size_t part_stride, size_t ldy,
    ozaki_complex64_t *B_out, size_t ldb) {
    if (r0 >= r1 || nrhs <= 0) return;
    for (int c = 0; c < nrhs; ++c) {
        ozaki_complex64_t *bc = B_out + (size_t)c * ldb;
        const ozaki_complex64_t *yp_c = y_parts + (size_t)c * ldy;
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            float64x2x2_t s = vld2q_f64((const double *)(yp_c + r));
            for (int t = 1; t < nthreads; ++t) {
                const float64x2x2_t vt = vld2q_f64((const double *)(yp_c + (size_t)t * part_stride + (size_t)r));
                s.val[0] = vaddq_f64(s.val[0], vt.val[0]);
                s.val[1] = vaddq_f64(s.val[1], vt.val[1]);
            }
            float64x2x2_t bv = vld2q_f64((const double *)(bc + r));
            bv.val[0] = vsubq_f64(bv.val[0], s.val[0]);
            bv.val[1] = vsubq_f64(bv.val[1], s.val[1]);
            vst2q_f64((double *)(bc + r), bv);
        }
        for (; r < r1; ++r) {
            double sr = yp_c[r].re, si = yp_c[r].im;
            for (int t = 1; t < nthreads; ++t) {
                const ozaki_complex64_t v = yp_c[(size_t)t * part_stride + (size_t)r];
                sr += v.re;
                si += v.im;
            }
            bc[r].re -= sr;
            bc[r].im -= si;
        }
    }
}
#endif

/* Contiguous-column NEON conjugate-transpose dot update (4-column unrolled):
 * B_out[j, c] -= sum_{i=0}^{rows-1} conj(L_blk[i, j]) * X_blk[i, c], for j in [j0, j1).
 * Reads full contiguous columns of length `rows` (up to 256 KB at 16K!) and shares X loads
 * across 4 columns simultaneously for peak LPDDR5X bandwidth (>220 GB/s). */
static void zfast_gemv_conjtrans_sub_cols(
    int j0, int j1, int rows, int nrhs,
    const ozaki_complex64_t *L_blk, size_t ldl,
    const ozaki_complex64_t *X_blk, size_t ldx,
    ozaki_complex64_t *B_out, size_t ldb) {
    if (j0 >= j1 || rows <= 0 || nrhs <= 0) return;
    for (int c = 0; c < nrhs; ++c) {
        const ozaki_complex64_t *xc = X_blk + (size_t)c * ldx;
        ozaki_complex64_t *bc = B_out + (size_t)c * ldb;
        int j = j0;
#if OZAKI_SME_HAVE_GCD_NEON
        for (; j + 3 < j1; j += 4) {
            const ozaki_complex64_t *l0 = L_blk + (size_t)(j + 0) * ldl;
            const ozaki_complex64_t *l1 = l0 + ldl;
            const ozaki_complex64_t *l2 = l1 + ldl;
            const ozaki_complex64_t *l3 = l2 + ldl;
            float64x2_t dr0a = vdupq_n_f64(0.0), di0a = vdupq_n_f64(0.0);
            float64x2_t dr0b = vdupq_n_f64(0.0), di0b = vdupq_n_f64(0.0);
            float64x2_t dr1a = vdupq_n_f64(0.0), di1a = vdupq_n_f64(0.0);
            float64x2_t dr1b = vdupq_n_f64(0.0), di1b = vdupq_n_f64(0.0);
            float64x2_t dr2a = vdupq_n_f64(0.0), di2a = vdupq_n_f64(0.0);
            float64x2_t dr2b = vdupq_n_f64(0.0), di2b = vdupq_n_f64(0.0);
            float64x2_t dr3a = vdupq_n_f64(0.0), di3a = vdupq_n_f64(0.0);
            float64x2_t dr3b = vdupq_n_f64(0.0), di3b = vdupq_n_f64(0.0);
            int i = 0;
            for (; i + 3 < rows; i += 4) {
                const float64x2x2_t xva = vld2q_f64((const double *)(xc + i));
                const float64x2x2_t xvb = vld2q_f64((const double *)(xc + i + 2));
                const float64x2x2_t v0a = vld2q_f64((const double *)(l0 + i));
                const float64x2x2_t v0b = vld2q_f64((const double *)(l0 + i + 2));
                dr0a = vfmaq_f64(vfmaq_f64(dr0a, v0a.val[0], xva.val[0]), v0a.val[1], xva.val[1]);
                di0a = vfmsq_f64(vfmaq_f64(di0a, v0a.val[0], xva.val[1]), v0a.val[1], xva.val[0]);
                dr0b = vfmaq_f64(vfmaq_f64(dr0b, v0b.val[0], xvb.val[0]), v0b.val[1], xvb.val[1]);
                di0b = vfmsq_f64(vfmaq_f64(di0b, v0b.val[0], xvb.val[1]), v0b.val[1], xvb.val[0]);
                const float64x2x2_t v1a = vld2q_f64((const double *)(l1 + i));
                const float64x2x2_t v1b = vld2q_f64((const double *)(l1 + i + 2));
                dr1a = vfmaq_f64(vfmaq_f64(dr1a, v1a.val[0], xva.val[0]), v1a.val[1], xva.val[1]);
                di1a = vfmsq_f64(vfmaq_f64(di1a, v1a.val[0], xva.val[1]), v1a.val[1], xva.val[0]);
                dr1b = vfmaq_f64(vfmaq_f64(dr1b, v1b.val[0], xvb.val[0]), v1b.val[1], xvb.val[1]);
                di1b = vfmsq_f64(vfmaq_f64(di1b, v1b.val[0], xvb.val[1]), v1b.val[1], xvb.val[0]);
                const float64x2x2_t v2a = vld2q_f64((const double *)(l2 + i));
                const float64x2x2_t v2b = vld2q_f64((const double *)(l2 + i + 2));
                dr2a = vfmaq_f64(vfmaq_f64(dr2a, v2a.val[0], xva.val[0]), v2a.val[1], xva.val[1]);
                di2a = vfmsq_f64(vfmaq_f64(di2a, v2a.val[0], xva.val[1]), v2a.val[1], xva.val[0]);
                dr2b = vfmaq_f64(vfmaq_f64(dr2b, v2b.val[0], xvb.val[0]), v2b.val[1], xvb.val[1]);
                di2b = vfmsq_f64(vfmaq_f64(di2b, v2b.val[0], xvb.val[1]), v2b.val[1], xvb.val[0]);
                const float64x2x2_t v3a = vld2q_f64((const double *)(l3 + i));
                const float64x2x2_t v3b = vld2q_f64((const double *)(l3 + i + 2));
                dr3a = vfmaq_f64(vfmaq_f64(dr3a, v3a.val[0], xva.val[0]), v3a.val[1], xva.val[1]);
                di3a = vfmsq_f64(vfmaq_f64(di3a, v3a.val[0], xva.val[1]), v3a.val[1], xva.val[0]);
                dr3b = vfmaq_f64(vfmaq_f64(dr3b, v3b.val[0], xvb.val[0]), v3b.val[1], xvb.val[1]);
                di3b = vfmsq_f64(vfmaq_f64(di3b, v3b.val[0], xvb.val[1]), v3b.val[1], xvb.val[0]);
            }
            float64x2_t dr0 = vaddq_f64(dr0a, dr0b), di0 = vaddq_f64(di0a, di0b);
            float64x2_t dr1 = vaddq_f64(dr1a, dr1b), di1 = vaddq_f64(di1a, di1b);
            float64x2_t dr2 = vaddq_f64(dr2a, dr2b), di2 = vaddq_f64(di2a, di2b);
            float64x2_t dr3 = vaddq_f64(dr3a, dr3b), di3 = vaddq_f64(di3a, di3b);
            for (; i + 1 < rows; i += 2) {
                const float64x2x2_t xv = vld2q_f64((const double *)(xc + i));
                const float64x2x2_t v0 = vld2q_f64((const double *)(l0 + i));
                dr0 = vfmaq_f64(vfmaq_f64(dr0, v0.val[0], xv.val[0]), v0.val[1], xv.val[1]);
                di0 = vfmsq_f64(vfmaq_f64(di0, v0.val[0], xv.val[1]), v0.val[1], xv.val[0]);
                const float64x2x2_t v1 = vld2q_f64((const double *)(l1 + i));
                dr1 = vfmaq_f64(vfmaq_f64(dr1, v1.val[0], xv.val[0]), v1.val[1], xv.val[1]);
                di1 = vfmsq_f64(vfmaq_f64(di1, v1.val[0], xv.val[1]), v1.val[1], xv.val[0]);
                const float64x2x2_t v2 = vld2q_f64((const double *)(l2 + i));
                dr2 = vfmaq_f64(vfmaq_f64(dr2, v2.val[0], xv.val[0]), v2.val[1], xv.val[1]);
                di2 = vfmsq_f64(vfmaq_f64(di2, v2.val[0], xv.val[1]), v2.val[1], xv.val[0]);
                const float64x2x2_t v3 = vld2q_f64((const double *)(l3 + i));
                dr3 = vfmaq_f64(vfmaq_f64(dr3, v3.val[0], xv.val[0]), v3.val[1], xv.val[1]);
                di3 = vfmsq_f64(vfmaq_f64(di3, v3.val[0], xv.val[1]), v3.val[1], xv.val[0]);
            }
            double s0r = vaddvq_f64(dr0), s0i = vaddvq_f64(di0);
            double s1r = vaddvq_f64(dr1), s1i = vaddvq_f64(di1);
            double s2r = vaddvq_f64(dr2), s2i = vaddvq_f64(di2);
            double s3r = vaddvq_f64(dr3), s3i = vaddvq_f64(di3);
            if (i < rows) {
                const double xri = xc[i].re, xii = xc[i].im;
                s0r += l0[i].re * xri + l0[i].im * xii;
                s0i += l0[i].re * xii - l0[i].im * xri;
                s1r += l1[i].re * xri + l1[i].im * xii;
                s1i += l1[i].re * xii - l1[i].im * xri;
                s2r += l2[i].re * xri + l2[i].im * xii;
                s2i += l2[i].re * xii - l2[i].im * xri;
                s3r += l3[i].re * xri + l3[i].im * xii;
                s3i += l3[i].re * xii - l3[i].im * xri;
            }
            bc[j + 0].re -= s0r; bc[j + 0].im -= s0i;
            bc[j + 1].re -= s1r; bc[j + 1].im -= s1i;
            bc[j + 2].re -= s2r; bc[j + 2].im -= s2i;
            bc[j + 3].re -= s3r; bc[j + 3].im -= s3i;
        }
        for (; j + 1 < j1; j += 2) {
            const ozaki_complex64_t *l0 = L_blk + (size_t)(j + 0) * ldl;
            const ozaki_complex64_t *l1 = l0 + ldl;
            float64x2_t dr0a = vdupq_n_f64(0.0), di0a = vdupq_n_f64(0.0);
            float64x2_t dr0b = vdupq_n_f64(0.0), di0b = vdupq_n_f64(0.0);
            float64x2_t dr1a = vdupq_n_f64(0.0), di1a = vdupq_n_f64(0.0);
            float64x2_t dr1b = vdupq_n_f64(0.0), di1b = vdupq_n_f64(0.0);
            int i = 0;
            for (; i + 3 < rows; i += 4) {
                const float64x2x2_t xva = vld2q_f64((const double *)(xc + i));
                const float64x2x2_t xvb = vld2q_f64((const double *)(xc + i + 2));
                const float64x2x2_t v0a = vld2q_f64((const double *)(l0 + i));
                const float64x2x2_t v0b = vld2q_f64((const double *)(l0 + i + 2));
                dr0a = vfmaq_f64(vfmaq_f64(dr0a, v0a.val[0], xva.val[0]), v0a.val[1], xva.val[1]);
                di0a = vfmsq_f64(vfmaq_f64(di0a, v0a.val[0], xva.val[1]), v0a.val[1], xva.val[0]);
                dr0b = vfmaq_f64(vfmaq_f64(dr0b, v0b.val[0], xvb.val[0]), v0b.val[1], xvb.val[1]);
                di0b = vfmsq_f64(vfmaq_f64(di0b, v0b.val[0], xvb.val[1]), v0b.val[1], xvb.val[0]);
                const float64x2x2_t v1a = vld2q_f64((const double *)(l1 + i));
                const float64x2x2_t v1b = vld2q_f64((const double *)(l1 + i + 2));
                dr1a = vfmaq_f64(vfmaq_f64(dr1a, v1a.val[0], xva.val[0]), v1a.val[1], xva.val[1]);
                di1a = vfmsq_f64(vfmaq_f64(di1a, v1a.val[0], xva.val[1]), v1a.val[1], xva.val[0]);
                dr1b = vfmaq_f64(vfmaq_f64(dr1b, v1b.val[0], xvb.val[0]), v1b.val[1], xvb.val[1]);
                di1b = vfmsq_f64(vfmaq_f64(di1b, v1b.val[0], xvb.val[1]), v1b.val[1], xvb.val[0]);
            }
            float64x2_t dr0 = vaddq_f64(dr0a, dr0b), di0 = vaddq_f64(di0a, di0b);
            float64x2_t dr1 = vaddq_f64(dr1a, dr1b), di1 = vaddq_f64(di1a, di1b);
            for (; i + 1 < rows; i += 2) {
                const float64x2x2_t xv = vld2q_f64((const double *)(xc + i));
                const float64x2x2_t v0 = vld2q_f64((const double *)(l0 + i));
                dr0 = vfmaq_f64(vfmaq_f64(dr0, v0.val[0], xv.val[0]), v0.val[1], xv.val[1]);
                di0 = vfmsq_f64(vfmaq_f64(di0, v0.val[0], xv.val[1]), v0.val[1], xv.val[0]);
                const float64x2x2_t v1 = vld2q_f64((const double *)(l1 + i));
                dr1 = vfmaq_f64(vfmaq_f64(dr1, v1.val[0], xv.val[0]), v1.val[1], xv.val[1]);
                di1 = vfmsq_f64(vfmaq_f64(di1, v1.val[0], xv.val[1]), v1.val[1], xv.val[0]);
            }
            double s0r = vaddvq_f64(dr0), s0i = vaddvq_f64(di0);
            double s1r = vaddvq_f64(dr1), s1i = vaddvq_f64(di1);
            if (i < rows) {
                const double xri = xc[i].re, xii = xc[i].im;
                s0r += l0[i].re * xri + l0[i].im * xii;
                s0i += l0[i].re * xii - l0[i].im * xri;
                s1r += l1[i].re * xri + l1[i].im * xii;
                s1i += l1[i].re * xii - l1[i].im * xri;
            }
            bc[j + 0].re -= s0r; bc[j + 0].im -= s0i;
            bc[j + 1].re -= s1r; bc[j + 1].im -= s1i;
        }
#endif
        for (; j < j1; ++j) {
            const ozaki_complex64_t *lj = L_blk + (size_t)j * ldl;
            double sr = 0.0, si = 0.0;
#if OZAKI_SME_HAVE_GCD_NEON
            float64x2_t dr = vdupq_n_f64(0.0), di = vdupq_n_f64(0.0);
            int i = 0;
            for (; i + 1 < rows; i += 2) {
                const float64x2x2_t xv = vld2q_f64((const double *)(xc + i));
                const float64x2x2_t lv = vld2q_f64((const double *)(lj + i));
                dr = vfmaq_f64(vfmaq_f64(dr, lv.val[0], xv.val[0]), lv.val[1], xv.val[1]);
                di = vfmsq_f64(vfmaq_f64(di, lv.val[0], xv.val[1]), lv.val[1], xv.val[0]);
            }
            sr = vaddvq_f64(dr);
            si = vaddvq_f64(di);
            if (i < rows) {
                sr += lj[i].re * xc[i].re + lj[i].im * xc[i].im;
                si += lj[i].re * xc[i].im - lj[i].im * xc[i].re;
            }
#else
            for (int i = 0; i < rows; ++i) {
                sr += lj[i].re * xc[i].re + lj[i].im * xc[i].im;
                si += lj[i].re * xc[i].im - lj[i].im * xc[i].re;
            }
#endif
            bc[j].re -= sr;
            bc[j].im -= si;
        }
    }
}

static void zfast_trsm_diag_leaf64(
    int mode, int kb, int nrhs,
    const ozaki_complex64_t *T, int ldt,
    ozaki_complex64_t *B, int ldb) {
    const size_t ldt_sz = (size_t)ldt;
    const size_t ldb_sz = (size_t)ldb;
    if (mode == ZFAST_TRSM_LOWER_UNIT || mode == ZFAST_TRSM_LOWER_NONUNIT) {
        const bool nonunit = (mode == ZFAST_TRSM_LOWER_NONUNIT);
        for (int c = 0; c < nrhs; ++c) {
            ozaki_complex64_t *bc = B + (size_t)c * ldb_sz;
            for (int k = 0; k < kb; ++k) {
                const ozaki_complex64_t *tk = T + (size_t)k * ldt_sz;
                ozaki_complex64_t xk = bc[k];
                if (nonunit) {
                    const ozaki_complex64_t dk = tk[k];
                    xk = (dk.im == 0.0)
                        ? (ozaki_complex64_t){xk.re / dk.re, xk.im / dk.re}
                        : ozaki_z_div(xk, dk);
                    bc[k] = xk;
                }
                if (xk.re == 0.0 && xk.im == 0.0) continue;
                int i = k + 1;
#if OZAKI_SME_HAVE_GCD_NEON
                const float64x2_t xvec = vld1q_f64((const double *)&xk);
                for (; i + 1 < kb; i += 2) {
                    float64x2x2_t bv = vld2q_f64((const double *)(bc + i));
                    const float64x2x2_t tv = vld2q_f64((const double *)(tk + i));
                    const float64x2_t pr = vsubq_f64(vmulq_laneq_f64(tv.val[0], xvec, 0), vmulq_laneq_f64(tv.val[1], xvec, 1));
                    const float64x2_t pi = vaddq_f64(vmulq_laneq_f64(tv.val[0], xvec, 1), vmulq_laneq_f64(tv.val[1], xvec, 0));
                    bv.val[0] = vsubq_f64(bv.val[0], pr);
                    bv.val[1] = vsubq_f64(bv.val[1], pi);
                    vst2q_f64((double *)(bc + i), bv);
                }
#endif
                for (; i < kb; ++i) {
                    bc[i].re -= (tk[i].re * xk.re - tk[i].im * xk.im);
                    bc[i].im -= (tk[i].re * xk.im + tk[i].im * xk.re);
                }
            }
        }
    } else if (mode == ZFAST_TRSM_UPPER) {
        for (int c = 0; c < nrhs; ++c) {
            ozaki_complex64_t *bc = B + (size_t)c * ldb_sz;
            for (int k = kb - 1; k >= 0; --k) {
                const ozaki_complex64_t *uk = T + (size_t)k * ldt_sz;
                const ozaki_complex64_t xk = ozaki_z_div(bc[k], uk[k]);
                bc[k] = xk;
                if (xk.re == 0.0 && xk.im == 0.0) continue;
                int i = 0;
#if OZAKI_SME_HAVE_GCD_NEON
                const float64x2_t xvec = vld1q_f64((const double *)&xk);
                for (; i + 1 < k; i += 2) {
                    float64x2x2_t bv = vld2q_f64((const double *)(bc + i));
                    const float64x2x2_t uv = vld2q_f64((const double *)(uk + i));
                    const float64x2_t pr = vsubq_f64(vmulq_laneq_f64(uv.val[0], xvec, 0), vmulq_laneq_f64(uv.val[1], xvec, 1));
                    const float64x2_t pi = vaddq_f64(vmulq_laneq_f64(uv.val[0], xvec, 1), vmulq_laneq_f64(uv.val[1], xvec, 0));
                    bv.val[0] = vsubq_f64(bv.val[0], pr);
                    bv.val[1] = vsubq_f64(bv.val[1], pi);
                    vst2q_f64((double *)(bc + i), bv);
                }
#endif
                for (; i < k; ++i) {
                    bc[i].re -= (uk[i].re * xk.re - uk[i].im * xk.im);
                    bc[i].im -= (uk[i].re * xk.im + uk[i].im * xk.re);
                }
            }
        }
    } else {
        /* ZFAST_TRSM_LOWER_CONJTRANS: accumulate dot freshly before subtracting from bc[i] once */
        for (int c = 0; c < nrhs; ++c) {
            ozaki_complex64_t *bc = B + (size_t)c * ldb_sz;
            for (int i = kb - 1; i >= 0; --i) {
                const ozaki_complex64_t *li = T + (size_t)i * ldt_sz;
                double dr = 0.0, di = 0.0;
                int k = i + 1;
#if OZAKI_SME_HAVE_GCD_NEON
                float64x2_t vdr = vdupq_n_f64(0.0), vdi = vdupq_n_f64(0.0);
                for (; k + 1 < kb; k += 2) {
                    const float64x2x2_t lv = vld2q_f64((const double *)(li + k));
                    const float64x2x2_t xv = vld2q_f64((const double *)(bc + k));
                    vdr = vfmaq_f64(vfmaq_f64(vdr, lv.val[0], xv.val[0]), lv.val[1], xv.val[1]);
                    vdi = vfmsq_f64(vfmaq_f64(vdi, lv.val[0], xv.val[1]), lv.val[1], xv.val[0]);
                }
                dr = vaddvq_f64(vdr);
                di = vaddvq_f64(vdi);
#endif
                for (; k < kb; ++k) {
                    const double lr = li[k].re;
                    const double lim = li[k].im;
                    const double xr = bc[k].re;
                    const double xi = bc[k].im;
                    dr += (lr * xr + lim * xi);
                    di += (lr * xi - lim * xr);
                }
                const double sr = bc[i].re - dr;
                const double si = bc[i].im - di;
                const ozaki_complex64_t dconj = z_conj(li[i]);
                bc[i] = (dconj.im == 0.0)
                    ? (ozaki_complex64_t){sr / dconj.re, si / dconj.re}
                    : ozaki_z_div((ozaki_complex64_t){sr, si}, dconj);
            }
        }
    }
}

static void zfast_trsm_diag_block(
    int mode, int kb, int nrhs,
    const ozaki_complex64_t *T, int ldt,
    ozaki_complex64_t *B, int ldb) {
    if (kb <= 64) {
        zfast_trsm_diag_leaf64(mode, kb, nrhs, T, ldt, B, ldb);
        return;
    }
    const int k1 = kb / 2;
    const int k2 = kb - k1;
    const size_t ldt_sz = (size_t)ldt;
    const size_t ldb_sz = (size_t)ldb;
    if (mode == ZFAST_TRSM_LOWER_UNIT || mode == ZFAST_TRSM_LOWER_NONUNIT) {
        zfast_trsm_diag_block(mode, k1, nrhs, T, ldt, B, ldb);
        zfast_gemv_sub_rows(k1, kb, k1, nrhs, T, ldt_sz, B, ldb_sz, B, ldb_sz);
        zfast_trsm_diag_block(mode, k2, nrhs, T + (size_t)k1 * ldt_sz + (size_t)k1, ldt, B + (size_t)k1, ldb);
    } else if (mode == ZFAST_TRSM_UPPER) {
        zfast_trsm_diag_block(mode, k2, nrhs, T + (size_t)k1 * ldt_sz + (size_t)k1, ldt, B + (size_t)k1, ldb);
        zfast_gemv_sub_rows(0, k1, k2, nrhs, T + (size_t)k1 * ldt_sz, ldt_sz, B + (size_t)k1, ldb_sz, B, ldb_sz);
        zfast_trsm_diag_block(mode, k1, nrhs, T, ldt, B, ldb);
    } else {
        zfast_trsm_diag_block(mode, k2, nrhs, T + (size_t)k1 * ldt_sz + (size_t)k1, ldt, B + (size_t)k1, ldb);
        zfast_gemv_conjtrans_sub_cols(0, k1, k2, nrhs, T + (size_t)k1, ldt_sz, B + (size_t)k1, ldb_sz, B, ldb_sz);
        zfast_trsm_diag_block(mode, k1, nrhs, T, ldt, B, ldb);
    }
}

#if OZAKI_SME_HAVE_GCD_NEON
typedef struct {
    int mode;
    int m;
    int nrhs;
    int nb;
    const ozaki_complex64_t *T;
    int ldt;
    ozaki_complex64_t *B;
    int ldb;
    ozaki_complex64_t *y_parts;
    size_t part_stride;
    size_t y_ld;
    _Alignas(128) atomic_int col_cursor[2];
    sme_team_barrier_t bar;
} zfast_trsm_team_ctx_t;

static void zfast_trsm_team_worker(int tid, int nthreads, void *opaque) {
    zfast_trsm_team_ctx_t *ctx = (zfast_trsm_team_ctx_t *)opaque;
    const int mode = ctx->mode;
    const int m = ctx->m;
    const int nrhs = ctx->nrhs;
    const int nb = ctx->nb;
    const ozaki_complex64_t *T = ctx->T;
    const int ldt = ctx->ldt;
    const size_t ldt_sz = (size_t)ldt;
    ozaki_complex64_t *B = ctx->B;
    const int ldb = ctx->ldb;
    const size_t ldb_sz = (size_t)ldb;
    ozaki_complex64_t *y_parts = ctx->y_parts;
    const size_t part_stride = ctx->part_stride;
    const size_t y_ld = ctx->y_ld;
    int local_sense = 0;

    if (mode == ZFAST_TRSM_LOWER_UNIT || mode == ZFAST_TRSM_LOWER_NONUNIT) {
        /* Lazy column-partitioned streaming: zero y_parts[tid] ONCE; reduce ONLY the next kb rows! */
        ozaki_complex64_t *y_my = y_parts + (size_t)tid * part_stride;
        for (int c = 0; c < nrhs; ++c) {
            memset(y_my + (size_t)c * y_ld, 0, (size_t)m * sizeof(ozaki_complex64_t));
        }
        const int kb0 = min_int(nb, m);
        if (tid == 0) {
            zfast_trsm_diag_block(mode, kb0, nrhs, T, ldt, B, ldb);
            atomic_store_explicit(&ctx->col_cursor[0], 0, memory_order_relaxed);
        }
        for (int k = 0, step = 0; k < m; k += nb, ++step) {
            const int kb = min_int(nb, m - k);
            const int next_k = k + kb;
            const int m_rem = m - next_k;
            sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);
            if (m_rem <= 0) break;

            const int cslot = step & 1;
            const ozaki_complex64_t *M_blk = T + (size_t)k * ldt_sz + (size_t)next_k;
            const ozaki_complex64_t *X_blk = B + (size_t)k;
            ozaki_complex64_t *y_dst = y_my + (size_t)next_k;
            for (;;) {
                const int j0 = atomic_fetch_add_explicit(&ctx->col_cursor[cslot], 4, memory_order_relaxed);
                if (j0 >= kb) break;
                const int j1 = min_int(j0 + 4, kb);
                zfast_gemv_col_accum_add_4col(
                    m_rem, j0, j1, nrhs, M_blk, ldt_sz, X_blk, ldb_sz, y_dst, y_ld);
            }
            sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);

            if (tid == 0) {
                const int next_kb = min_int(nb, m_rem);
                zfast_reduce_sub_rows(
                    next_k, next_k + next_kb, nrhs, nthreads, y_parts, part_stride, y_ld, B, ldb_sz);
                zfast_trsm_diag_block(
                    mode, next_kb, nrhs,
                    T + (size_t)next_k * ldt_sz + (size_t)next_k, ldt,
                    B + (size_t)next_k, ldb);
                atomic_store_explicit(&ctx->col_cursor[(step + 1) & 1], 0, memory_order_relaxed);
            }
        }
    } else if (mode == ZFAST_TRSM_UPPER) {
        ozaki_complex64_t *y_my = y_parts + (size_t)tid * part_stride;
        for (int c = 0; c < nrhs; ++c) {
            memset(y_my + (size_t)c * y_ld, 0, (size_t)m * sizeof(ozaki_complex64_t));
        }
        const int k_start = ((m - 1) / nb) * nb;
        const int kb0 = m - k_start;
        if (tid == 0) {
            zfast_trsm_diag_block(
                mode, kb0, nrhs,
                T + (size_t)k_start * ldt_sz + (size_t)k_start, ldt,
                B + (size_t)k_start, ldb);
            atomic_store_explicit(&ctx->col_cursor[0], 0, memory_order_relaxed);
        }
        for (int k = k_start, step = 0; k >= 0; k -= nb, ++step) {
            const int kb = min_int(nb, m - k);
            sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);
            if (k <= 0) break;

            const int cslot = step & 1;
            const ozaki_complex64_t *M_blk = T + (size_t)k * ldt_sz;
            const ozaki_complex64_t *X_blk = B + (size_t)k;
            for (;;) {
                const int j0 = atomic_fetch_add_explicit(&ctx->col_cursor[cslot], 4, memory_order_relaxed);
                if (j0 >= kb) break;
                const int j1 = min_int(j0 + 4, kb);
                zfast_gemv_col_accum_add_4col(
                    k, j0, j1, nrhs, M_blk, ldt_sz, X_blk, ldb_sz, y_my, y_ld);
            }
            sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);

            if (tid == 0) {
                const int next_k = k - nb;
                zfast_reduce_sub_rows(
                    next_k, k, nrhs, nthreads, y_parts, part_stride, y_ld, B, ldb_sz);
                zfast_trsm_diag_block(
                    mode, nb, nrhs,
                    T + (size_t)next_k * ldt_sz + (size_t)next_k, ldt,
                    B + (size_t)next_k, ldb);
                atomic_store_explicit(&ctx->col_cursor[(step + 1) & 1], 0, memory_order_relaxed);
            }
        }
    } else {
        /* Left-looking ZFAST_TRSM_LOWER_CONJTRANS (L^H * X = B) with atomic 4-col work-stealing:
         * auto-balances 6 Super + 12 Perf cores and activates the 4-col NEON dot kernel! */
        const int k_start = ((m - 1) / nb) * nb;
        for (int k = k_start, step = 0; k >= 0; k -= nb, ++step) {
            const int kb = min_int(nb, m - k);
            const int m_rem = m - (k + kb);
            if (m_rem > 0) {
                const int cslot = step & 1;
                const ozaki_complex64_t *L_blk = T + (size_t)k * ldt_sz + (size_t)(k + kb);
                const ozaki_complex64_t *X_blk = B + (size_t)(k + kb);
                ozaki_complex64_t *B_out = B + (size_t)k;
                for (;;) {
                    const int j0 = atomic_fetch_add_explicit(&ctx->col_cursor[cslot], 4, memory_order_relaxed);
                    if (j0 >= kb) break;
                    const int j1 = min_int(j0 + 4, kb);
                    zfast_gemv_conjtrans_sub_cols(
                        j0, j1, m_rem, nrhs, L_blk, ldt_sz, X_blk, ldb_sz, B_out, ldb_sz);
                }
                sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);
            }
            if (tid == 0) {
                zfast_trsm_diag_block(
                    mode, kb, nrhs,
                    T + (size_t)k * ldt_sz + (size_t)k, ldt,
                    B + (size_t)k, ldb);
                atomic_store_explicit(&ctx->col_cursor[(step + 1) & 1], 0, memory_order_relaxed);
            }
            sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);
        }
    }
}
static int zfast_non_sme_threads(void) {
    static atomic_int cached = 0;
    int n = atomic_load_explicit(&cached, memory_order_acquire);
    if (n > 0) return ozaki_cpu_limit_threads(n);
    int val = 0;
    size_t sz = sizeof(val);
    if (sysctlbyname("hw.perflevel0.logicalcpu", &val, &sz, NULL, 0) != 0 || val < 2) {
        long cpu = sysconf(_SC_NPROCESSORS_ONLN);
        val = (cpu > 0) ? (int)cpu : 4;
    }
    if (val < 2) val = 2;
    if (val > 8) val = 8;
    atomic_store_explicit(&cached, val, memory_order_release);
    return ozaki_cpu_limit_threads(val);
}
#endif

/* The serial and GCD fallbacks traverse identical diagonal blocks. GCD
 * can divide each trailing update independently, without a team barrier. */
static void zfast_update_rows(
    int first, int end, int kb, int nrhs, const ozaki_complex64_t *T, size_t ldt,
    const ozaki_complex64_t *solved, ozaki_complex64_t *B, size_t ldb) {
    if (first == end) return;
#if OZAKI_SME_HAVE_GCD_NEON
    const int rows = end - first;
    if (rows >= 512) {
        const int nt = min_int(8, (rows + 255) / 256);
        ozaki_cpu_dispatch_owned(nt, ^(size_t t) {
            const sme_range r = sme_partition(rows, t, nt);
            zfast_gemv_sub_rows(first + r.first, first + r.end, kb, nrhs, T, ldt, solved, ldb, B, ldb);
        });
        return;
    }
#endif
    zfast_gemv_sub_rows(first, end, kb, nrhs, T, ldt, solved, ldb, B, ldb);
}

static void zfast_update_conjtrans(
    int kb, int rows, int nrhs, const ozaki_complex64_t *T, size_t ldt,
    const ozaki_complex64_t *solved, ozaki_complex64_t *B, size_t ldb) {
#if OZAKI_SME_HAVE_GCD_NEON
    if (kb >= 32 && rows >= 256) {
        const int nt = min_int(8, kb / 8);
        ozaki_cpu_dispatch_owned(nt, ^(size_t t) {
            const sme_range r = sme_partition(kb, t, nt);
            zfast_gemv_conjtrans_sub_cols(r.first, r.end, rows, nrhs, T, ldt, solved, ldb, B, ldb);
        });
        return;
    }
#endif
    zfast_gemv_conjtrans_sub_cols(0, kb, rows, nrhs, T, ldt, solved, ldb, B, ldb);
}

static int zfast_trsm_left(
    int mode, int m, int nrhs,
    const ozaki_complex64_t *T, int ldt,
    ozaki_complex64_t *B, int ldb) {
    const size_t ldt_sz = (size_t)ldt;
    const size_t ldb_sz = (size_t)ldb;
#if OZAKI_SME_HAVE_GCD_NEON
    {
        const bool has_sme = (ozaki_cpu_sme_neon_available() != 0);
        int max_t = 0;
        if (has_sme) {
            int sme = 0, neon = 0;
            ozaki_cpu_sme_neon_get_config(NULL, &sme, &neon);
            max_t = ozaki_cpu_limit_threads((sme + neon > 0)
                ? min_int(SME_ALL_TEAM_MAX, sme + neon)
                : SME_ALL_TEAM_MAX);
        } else if (m >= 1024) {
            max_t = zfast_non_sme_threads();
        }
        if (max_t >= 2) {
            const int nb = ZFAST_TRSM_NB;
            const bool need_y = (mode != ZFAST_TRSM_LOWER_CONJTRANS);
            const size_t y_ld = ((size_t)m + 7u) & ~(size_t)7u;
            const size_t part_stride = (y_ld * (size_t)nrhs + 7u) & ~(size_t)7u;
            sme_cache *lease = NULL;
            ozaki_complex64_t *y_parts = NULL;
            if (!need_y || (y_parts = sme_borrow(SME_ZPANEL, (size_t)max_t * part_stride, &lease)) != NULL) {
                zfast_trsm_team_ctx_t ctx;
                memset(&ctx, 0, sizeof(ctx));
                ctx.mode = mode;
                ctx.m = m;
                ctx.nrhs = nrhs;
                ctx.nb = nb;
                ctx.T = T;
                ctx.ldt = ldt;
                ctx.B = B;
                ctx.ldb = ldb;
                ctx.y_parts = y_parts;
                ctx.part_stride = part_stride;
                ctx.y_ld = y_ld;
                atomic_init(&ctx.col_cursor[0], 0);
                atomic_init(&ctx.col_cursor[1], 0);
                sme_team_barrier_init(&ctx.bar, max_t);
                int team_rc = has_sme ? ozaki_sme_run_team(max_t, zfast_trsm_team_worker, &ctx) : -1;
                if (team_rc != 0) {
                    atomic_store_explicit(&ctx.col_cursor[0], 0, memory_order_relaxed);
                    atomic_store_explicit(&ctx.col_cursor[1], 0, memory_order_relaxed);
                    sme_team_barrier_init(&ctx.bar, max_t);
                    team_rc = ozaki_cpu_run_pthread_team(max_t, zfast_trsm_team_worker, &ctx);
                }
                if (y_parts) sme_release(y_parts, lease);
                if (team_rc == 0) return 0;
            }
        }
    }
#endif
    const bool forward = mode == ZFAST_TRSM_LOWER_UNIT || mode == ZFAST_TRSM_LOWER_NONUNIT;
    const bool adjoint = mode == ZFAST_TRSM_LOWER_CONJTRANS;
    const int last = (m - 1) / ZFAST_TRSM_NB;
    for (int step = 0; step <= last; ++step) {
        const int k = (forward ? step : last - step) * ZFAST_TRSM_NB;
        const int kb = min_int(ZFAST_TRSM_NB, m - k);
        const int next = k + kb;
        const ozaki_complex64_t *column = T + (size_t)k * ldt_sz;

        /* L^H updates the current block first. The other solves propagate
         * the finished block to the remaining rows after the diagonal solve. */
        if (adjoint && next < m) {
            zfast_update_conjtrans(kb, m - next, nrhs, column + next, ldt_sz, B + next, B + k, ldb_sz);
        }
        zfast_trsm_diag_block(mode, kb, nrhs, column + k, ldt, B + k, ldb);
        if (!adjoint) {
            zfast_update_rows(forward ? next : 0, forward ? m : k, kb, nrhs,
                              column, ldt_sz, B + k, B, ldb_sz);
        }
    }
    return 0;
}

/* Blocked/Recursive Complex ZTRTRI + Exact Scale-Invariant Inf-Norm Guard */

static int ztrtri_lower_leaf(
    int n, bool unit_diag,
    const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *W, int ldw) {
    const size_t ldl_sz = (size_t)ldl;
    const size_t ldw_sz = (size_t)ldw;

    if (!unit_diag) {
        for (int j = 0; j < n; ++j) {
            const ozaki_complex64_t d = L[(size_t)j * ldl_sz + (size_t)j];
            if (!isfinite(d.re) || !isfinite(d.im) || (d.re == 0.0 && d.im == 0.0)) {
                return j + 1;
            }
        }
    }

    for (int j = 0; j < n; ++j) {
        ozaki_complex64_t *wj = W + (size_t)j * ldw_sz;
        if (j > 0) {
            memset(wj, 0, (size_t)j * sizeof(ozaki_complex64_t));
        }
        if (unit_diag) {
            wj[j] = (ozaki_complex64_t){1.0, 0.0};
        } else {
            const ozaki_complex64_t dj = L[(size_t)j * ldl_sz + (size_t)j];
            wj[j] = (dj.im == 0.0)
                ? (ozaki_complex64_t){1.0 / dj.re, 0.0}
                : ozaki_z_div((ozaki_complex64_t){1.0, 0.0}, dj);
        }
        if (j + 1 < n) {
            memset(wj + j + 1, 0, (size_t)(n - (j + 1)) * sizeof(ozaki_complex64_t));
        }

        for (int k = j; k < n; ++k) {
            if (k > j && !unit_diag) {
                const ozaki_complex64_t dk = L[(size_t)k * ldl_sz + (size_t)k];
                wj[k] = (dk.im == 0.0)
                    ? (ozaki_complex64_t){wj[k].re / dk.re, wj[k].im / dk.re}
                    : ozaki_z_div(wj[k], dk);
            }
            const ozaki_complex64_t wk = wj[k];
            if (wk.re == 0.0 && wk.im == 0.0) continue;
            const ozaki_complex64_t *lk = L + (size_t)k * ldl_sz;
            int i = k + 1;
#if OZAKI_SME_HAVE_GCD_NEON
            const float64x2_t wv = vld1q_f64((const double *)&wk);
            for (; i + 1 < n; i += 2) {
                float64x2x2_t acc = vld2q_f64((const double *)(wj + i));
                const float64x2x2_t lv = vld2q_f64((const double *)(lk + i));
                acc.val[0] = vfmaq_laneq_f64(vfmsq_laneq_f64(acc.val[0], lv.val[0], wv, 0), lv.val[1], wv, 1);
                acc.val[1] = vfmsq_laneq_f64(vfmsq_laneq_f64(acc.val[1], lv.val[0], wv, 1), lv.val[1], wv, 0);
                vst2q_f64((double *)(wj + i), acc);
            }
#endif
            for (; i < n; ++i) {
                wj[i].re -= (lk[i].re * wk.re - lk[i].im * wk.im);
                wj[i].im -= (lk[i].re * wk.im + lk[i].im * wk.re);
            }
        }
    }
    return 0;
}

static int ztrtri_lower_rec(
    int n, bool unit_diag,
    const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *W, int ldw,
    ozaki_complex64_t *T) {
    if (n <= ZSME_ZTRTRI_LEAF) {
        return ztrtri_lower_leaf(n, unit_diag, L, ldl, W, ldw);
    }
    const int n1 = split_half_aligned(n, ZSME_ZTRTRI_LEAF);
    const int n2 = n - n1;
    const size_t ldl_sz = (size_t)ldl;
    const size_t ldw_sz = (size_t)ldw;

    /* Zero strict upper off-diagonal block W12 (n1 x n2) */
    for (int c = 0; c < n2; ++c) {
        memset(W + (size_t)(n1 + c) * ldw_sz, 0, (size_t)n1 * sizeof(ozaki_complex64_t));
    }

    const int rc1 = ztrtri_lower_rec(n1, unit_diag, L, ldl, W, ldw, T);
    if (rc1 != 0) return rc1;

    const ozaki_complex64_t *L22 = L + (size_t)n1 * ldl_sz + (size_t)n1;
    ozaki_complex64_t *W22 = W + (size_t)n1 * ldw_sz + (size_t)n1;
    const int rc2 = ztrtri_lower_rec(n2, unit_diag, L22, ldl, W22, ldw, T);
    if (rc2 != 0) return (rc2 > 0) ? (n1 + rc2) : rc2;

    /* W21 = -W22 * (L21 * W11) using full 18-core SME/NEON ZGEMM.
     * Strict upper triangles of W11 and W22 are exact 0.0, and T has capacity >= n^2/4 >= n2*n1. */
    const ozaki_complex64_t *L21 = L + (size_t)n1;
    ozaki_complex64_t *W21 = W + (size_t)n1;
    int rc = ozaki_sme_neon_zgemm(
        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        n2, n1, n1,
        (ozaki_complex64_t){1.0, 0.0}, L21, ldl, W, ldw,
        (ozaki_complex64_t){0.0, 0.0}, T, n2);
    if (rc != 0) return rc;

    return ozaki_sme_neon_zgemm(
        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        n2, n1, n2,
        (ozaki_complex64_t){-1.0, 0.0}, W22, ldw, T, n2,
        (ozaki_complex64_t){0.0, 0.0}, W21, ldw);
}

static int ztrtri_lower_entry(
    int n, bool unit_diag,
    const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *W, int ldw) {
    if (n < 0) return -1;
    if (n == 0) return 0;
    if (!sme_disjoint(L, n, n, ldl, W, n, n, ldw, sizeof(ozaki_complex64_t))) return -1;
    if (n <= ZSME_ZTRTRI_LEAF) {
        return ztrtri_lower_leaf(n, unit_diag, L, ldl, W, ldw);
    }
    const size_t t_elems = ((size_t)n * (size_t)n) / 4u + 16u;
    sme_cache *lease = NULL;
    ozaki_complex64_t *T = sme_borrow(SME_ZPANEL, t_elems, &lease);
    if (!T) return -2;
    const int rc = ztrtri_lower_rec(n, unit_diag, L, ldl, W, ldw, T);
    sme_release(T, lease);
    return rc;
}

/* Compute exact scale-invariant lower-triangular complex infinity norm:
 *   ||M||_inf = max_{0 <= i < n} sum_{0 <= j <= i} hypot(M(i,j).re, M(i,j).im)
 * (with |M(i,i)| = 1.0 when unit_diag, never reading diagonal or strict upper).
 * Returns false if any active entry or row sum is non-finite. */
#if OZAKI_SME_HAVE_GCD_NEON
typedef struct {
    int n;
    bool unit_diag;
    const ozaki_complex64_t *M;
    size_t ldm;
    double local_max[SME_ALL_TEAM_MAX];
    int local_bad[SME_ALL_TEAM_MAX];
} z_lower_norm_ctx_t;

static void z_lower_norm_team_worker(int tid, int nthreads, void *opaque) {
    z_lower_norm_ctx_t *ctx = (z_lower_norm_ctx_t *)opaque;
    const int n = ctx->n;
    const int r0 = (n * tid) / nthreads;
    const int r1 = (n * (tid + 1)) / nthreads;
    if (r0 >= r1) {
        ctx->local_max[tid] = 0.0;
        ctx->local_bad[tid] = 0;
        return;
    }
    const int nr = r1 - r0;
    double stack_rows[512];
    double *rsum = (nr <= 512) ? stack_rows : (double *)malloc((size_t)nr * sizeof(double));
    if (!rsum) {
        ctx->local_max[tid] = INFINITY;
        ctx->local_bad[tid] = 1;
        return;
    }
    for (int i = 0; i < nr; ++i) {
        rsum[i] = ctx->unit_diag ? 1.0 : 0.0;
    }
    int bad = 0;
    const ozaki_complex64_t *M = ctx->M;
    const size_t ldm = ctx->ldm;
    const uint64x2_t exp_m = vdupq_n_u64(0x7FF0000000000000ULL);
    const float64x2_t v_hi = vdupq_n_f64(1e140);
    const float64x2_t v_lo = vdupq_n_f64(1e-140);
    const float64x2_t v_zero = vdupq_n_f64(0.0);
    for (int j = 0; j < r1 && !bad; ++j) {
        const ozaki_complex64_t *col = M + (size_t)j * ldm;
        int i_start = (r0 > j) ? r0 : j;
        if (ctx->unit_diag && i_start == j) i_start = j + 1;
        int i = i_start;
        for (; i + 1 < r1; i += 2) {
            const float64x2x2_t zv = vld2q_f64((const double *)(col + i));
            const uint64x2_t nf0 = vceqq_u64(vandq_u64(vreinterpretq_u64_f64(zv.val[0]), exp_m), exp_m);
            const uint64x2_t nf1 = vceqq_u64(vandq_u64(vreinterpretq_u64_f64(zv.val[1]), exp_m), exp_m);
            if (vmaxvq_u32(vreinterpretq_u32_u64(vorrq_u64(nf0, nf1))) != 0u) {
                bad = 1;
                break;
            }
            const float64x2_t ar = vabsq_f64(zv.val[0]);
            const float64x2_t ai = vabsq_f64(zv.val[1]);
            const float64x2_t mx2 = vmaxnmq_f64(ar, ai);
            const uint64x2_t hi_m = vcgtq_f64(mx2, v_hi);
            const uint64x2_t lo_m = vandq_u64(vcgtq_f64(mx2, v_zero), vcltq_f64(mx2, v_lo));
            if (vmaxvq_u32(vreinterpretq_u32_u64(vorrq_u64(hi_m, lo_m))) == 0u) {
                const float64x2_t mag = vsqrtq_f64(vfmaq_f64(vmulq_f64(ar, ar), ai, ai));
                vst1q_f64(rsum + (i - r0), vaddq_f64(vld1q_f64(rsum + (i - r0)), mag));
            } else {
                rsum[i - r0]     += hypot(col[i].re, col[i].im);
                rsum[i - r0 + 1] += hypot(col[i + 1].re, col[i + 1].im);
            }
        }
        for (; i < r1; ++i) {
            const double re = col[i].re;
            const double im = col[i].im;
            if (!isfinite(re) || !isfinite(im)) {
                bad = 1;
                break;
            }
            rsum[i - r0] += hypot(re, im);
        }
    }
    double mx = 0.0;
    if (!bad) {
        for (int i = 0; i < nr; ++i) {
            if (!isfinite(rsum[i])) {
                bad = 1;
                break;
            }
            if (rsum[i] > mx) mx = rsum[i];
        }
    }
    if (rsum != stack_rows) free(rsum);
    ctx->local_max[tid] = mx;
    ctx->local_bad[tid] = bad;
}
#endif

static bool z_lower_inf_norm_and_finite(
    int n, bool unit_diag,
    const ozaki_complex64_t *M, int ldm,
    double *out_norm) {
    if (n == 0) {
        *out_norm = 0.0;
        return true;
    }
#if OZAKI_SME_HAVE_GCD_NEON
    if (n >= 256) {
        z_lower_norm_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.n = n;
        ctx.unit_diag = unit_diag;
        ctx.M = M;
        ctx.ldm = (size_t)ldm;
        if (ozaki_sme_run_team(SME_ALL_TEAM_MAX, z_lower_norm_team_worker, &ctx) == 0) {
            double mx = 0.0;
            for (int t = 0; t < SME_ALL_TEAM_MAX; ++t) {
                if (ctx.local_bad[t]) return false;
                if (ctx.local_max[t] > mx) mx = ctx.local_max[t];
            }
            if (!isfinite(mx)) return false;
            *out_norm = mx;
            return true;
        }
    }
#endif
    double stack_rows[1024];
    double *rsum = (n <= 1024) ? stack_rows : (double *)malloc((size_t)n * sizeof(double));
    if (!rsum) return false;
    for (int i = 0; i < n; ++i) {
        rsum[i] = unit_diag ? 1.0 : 0.0;
    }
    const size_t ldm_sz = (size_t)ldm;
    bool ok = true;
    for (int j = 0; j < n && ok; ++j) {
        const ozaki_complex64_t *col = M + (size_t)j * ldm_sz;
        const int i_start = unit_diag ? (j + 1) : j;
        for (int i = i_start; i < n; ++i) {
            const double re = col[i].re;
            const double im = col[i].im;
            if (!isfinite(re) || !isfinite(im)) {
                ok = false;
                break;
            }
            rsum[i] += hypot(re, im);
        }
    }
    double mx = 0.0;
    if (ok) {
        for (int i = 0; i < n; ++i) {
            if (!isfinite(rsum[i])) {
                ok = false;
                break;
            }
            if (rsum[i] > mx) mx = rsum[i];
        }
    }
    if (rsum != stack_rows) free(rsum);
    if (!ok || !isfinite(mx)) return false;
    *out_norm = mx;
    return true;
}

int ozaki_sme_neon_ztrtri_lower_nonunit(
    int n, const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *W, int ldw) {
    return ztrtri_lower_entry(n, false, L, ldl, W, ldw);
}

int ozaki_sme_neon_ztrtri_lower_guarded(
    int n, int unit_diag,
    const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *W, int ldw,
    double cond_limit,
    double *out_cond_est) {
    if (out_cond_est) *out_cond_est = INFINITY;
    if (n < 0 || !isfinite(cond_limit) || cond_limit < 1.0) return -1;
    if (n == 0) {
        if (out_cond_est) *out_cond_est = 1.0;
        return 0;
    }
    if (!sme_disjoint(L, n, n, ldl, W, n, n, ldw, sizeof(ozaki_complex64_t))) return -1;

    double norm_L = 0.0;
    if (!z_lower_inf_norm_and_finite(n, unit_diag != 0, L, ldl, &norm_L) || norm_L <= 0.0) {
        return 1;
    }

    const int rc = ztrtri_lower_entry(n, unit_diag != 0, L, ldl, W, ldw);
    if (rc < 0) return rc;
    if (rc > 0) return 1;

    double norm_W = 0.0;
    if (!z_lower_inf_norm_and_finite(n, false, W, ldw, &norm_W) || norm_W <= 0.0) {
        return 1;
    }

    const double cond_est = norm_L * norm_W;
    if (out_cond_est) *out_cond_est = cond_est;
    if (!isfinite(cond_est) || cond_est <= 0.0 || cond_est > cond_limit) {
        return 1;
    }
    return 0;
}

/* Complex residuals for up to four RHS per pass. */

/* Accumulate range [j0, j1) of full contiguous columns of A into y_loc [n x cb] (+=, NO memset). */
static void zresidual_gen_col_range_add(
    int j0, int j1, int n, int cb,
    const ozaki_complex64_t *A, size_t lda,
    const ozaki_complex64_t *X, size_t ldx,
    ozaki_complex64_t *y_loc) {
    if (j0 >= j1) return;
    const size_t n_sz = (size_t)n;
    if (cb == 1) {
        zfast_gemv_col_accum_add_4col(n, j0, j1, 1, A, lda, X, ldx, y_loc, n_sz);
        return;
    }

    int j = j0;

    /* Multi-RHS (cb in 2..4): stream each column of A ONCE across all cb RHS columns */
    ozaki_complex64_t *yc_p[4];
    for (int c = 0; c < cb; ++c) {
        yc_p[c] = y_loc + (size_t)c * n_sz;
    }
#if OZAKI_SME_HAVE_GCD_NEON
    for (; j + 1 < j1; j += 2) {
        const ozaki_complex64_t *a0 = A + (size_t)j * lda;
        const ozaki_complex64_t *a1 = a0 + lda;
        float64x2_t x0[4], x1[4];
        for (int c = 0; c < cb; ++c) {
            const ozaki_complex64_t *xc = X + (size_t)c * ldx;
            x0[c] = vld1q_f64((const double *)(xc + j));
            x1[c] = vld1q_f64((const double *)(xc + j + 1));
        }
        int i = 0;
        for (; i + 1 < n; i += 2) {
            const float64x2x2_t u0 = vld2q_f64((const double *)(a0 + i));
            const float64x2x2_t v0 = vld2q_f64((const double *)(a1 + i));
            for (int c = 0; c < cb; ++c) {
                float64x2x2_t y0 = vld2q_f64((const double *)(yc_p[c] + i));
                y0.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(y0.val[0], u0.val[0], x0[c], 0), u0.val[1], x0[c], 1);
                y0.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(y0.val[1], u0.val[0], x0[c], 1), u0.val[1], x0[c], 0);
                y0.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(y0.val[0], v0.val[0], x1[c], 0), v0.val[1], x1[c], 1);
                y0.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(y0.val[1], v0.val[0], x1[c], 1), v0.val[1], x1[c], 0);
                vst2q_f64((double *)(yc_p[c] + i), y0);
            }
        }
        for (; i < n; ++i) {
            for (int c = 0; c < cb; ++c) {
                const ozaki_complex64_t *xc = X + (size_t)c * ldx;
                const ozaki_complex64_t x0s = xc[j], x1s = xc[j + 1];
                yc_p[c][i].re += (a0[i].re * x0s.re - a0[i].im * x0s.im) + (a1[i].re * x1s.re - a1[i].im * x1s.im);
                yc_p[c][i].im += (a0[i].re * x0s.im + a0[i].im * x0s.re) + (a1[i].re * x1s.im + a1[i].im * x1s.re);
            }
        }
    }
#endif
    for (; j < j1; ++j) {
        const ozaki_complex64_t *aj = A + (size_t)j * lda;
        for (int c = 0; c < cb; ++c) {
            const ozaki_complex64_t xv = X[(size_t)c * ldx + (size_t)j];
            if (xv.re == 0.0 && xv.im == 0.0) continue;
            int i = 0;
#if OZAKI_SME_HAVE_GCD_NEON
            const float64x2_t xvec = vld1q_f64((const double *)&xv);
            for (; i + 1 < n; i += 2) {
                const float64x2x2_t av = vld2q_f64((const double *)(aj + i));
                float64x2x2_t yv = vld2q_f64((const double *)(yc_p[c] + i));
                yv.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(yv.val[0], av.val[0], xvec, 0), av.val[1], xvec, 1);
                yv.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(yv.val[1], av.val[0], xvec, 1), av.val[1], xvec, 0);
                vst2q_f64((double *)(yc_p[c] + i), yv);
            }
#endif
            for (; i < n; ++i) {
                yc_p[c][i].re += (aj[i].re * xv.re - aj[i].im * xv.im);
                yc_p[c][i].im += (aj[i].re * xv.im + aj[i].im * xv.re);
            }
        }
    }
}

static void zresidual_gen_cols_accum(
    int tid, int nthreads, int n, int cb,
    const ozaki_complex64_t *A, size_t lda,
    const ozaki_complex64_t *X, size_t ldx,
    ozaki_complex64_t *y_loc) {
    memset(y_loc, 0, (size_t)n * (size_t)cb * sizeof(ozaki_complex64_t));
    const int j0 = (n * tid) / nthreads;
    const int j1 = (n * (tid + 1)) / nthreads;
    zresidual_gen_col_range_add(j0, j1, n, cb, A, lda, X, ldx, y_loc);
}

static void zresidual_herm_col_range_add(
    int j0, int j_end, int n, int cb,
    const ozaki_complex64_t *A, size_t lda,
    const ozaki_complex64_t *X, size_t ldx,
    ozaki_complex64_t *y_loc) {
    const size_t n_sz = (size_t)n;
    for (int j = j0; j < j_end; ++j) {
        const ozaki_complex64_t *col_a = A + (size_t)j * lda;
        const double diag_re = col_a[j].re;
        for (int c = 0; c < cb; ++c) {
            const ozaki_complex64_t *xc = X + (size_t)c * ldx;
            ozaki_complex64_t *yc = y_loc + (size_t)c * n_sz;
            const ozaki_complex64_t xj = xc[j];
            yc[j].re += diag_re * xj.re;
            yc[j].im += diag_re * xj.im;
        }
        if (j + 1 >= n) continue;

        if (cb == 1) {
            const ozaki_complex64_t xj = X[j];
            double dot_r = 0.0, dot_i = 0.0;
            int i = j + 1;
#if OZAKI_SME_HAVE_GCD_NEON
            const float64x2_t xjv = vld1q_f64((const double *)&xj);
            float64x2_t dra = vdupq_n_f64(0.0), dia = vdupq_n_f64(0.0);
            float64x2_t drb = vdupq_n_f64(0.0), dib = vdupq_n_f64(0.0);
            for (; i + 3 < n; i += 4) {
                const float64x2x2_t ava = vld2q_f64((const double *)(col_a + i));
                const float64x2x2_t avb = vld2q_f64((const double *)(col_a + i + 2));
                const float64x2x2_t xva = vld2q_f64((const double *)(X + i));
                const float64x2x2_t xvb = vld2q_f64((const double *)(X + i + 2));
                float64x2x2_t yva = vld2q_f64((const double *)(y_loc + i));
                float64x2x2_t yvb = vld2q_f64((const double *)(y_loc + i + 2));
                yva.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(yva.val[0], ava.val[0], xjv, 0), ava.val[1], xjv, 1);
                yva.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(yva.val[1], ava.val[0], xjv, 1), ava.val[1], xjv, 0);
                yvb.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(yvb.val[0], avb.val[0], xjv, 0), avb.val[1], xjv, 1);
                yvb.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(yvb.val[1], avb.val[0], xjv, 1), avb.val[1], xjv, 0);
                vst2q_f64((double *)(y_loc + i), yva);
                vst2q_f64((double *)(y_loc + i + 2), yvb);
                dra = vfmaq_f64(vfmaq_f64(dra, ava.val[0], xva.val[0]), ava.val[1], xva.val[1]);
                dia = vfmsq_f64(vfmaq_f64(dia, ava.val[0], xva.val[1]), ava.val[1], xva.val[0]);
                drb = vfmaq_f64(vfmaq_f64(drb, avb.val[0], xvb.val[0]), avb.val[1], xvb.val[1]);
                dib = vfmsq_f64(vfmaq_f64(dib, avb.val[0], xvb.val[1]), avb.val[1], xvb.val[0]);
            }
            float64x2_t dr = vaddq_f64(dra, drb), di = vaddq_f64(dia, dib);
            for (; i + 1 < n; i += 2) {
                const float64x2x2_t av = vld2q_f64((const double *)(col_a + i));
                const float64x2x2_t xv = vld2q_f64((const double *)(X + i));
                float64x2x2_t yv = vld2q_f64((const double *)(y_loc + i));
                yv.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(yv.val[0], av.val[0], xjv, 0), av.val[1], xjv, 1);
                yv.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(yv.val[1], av.val[0], xjv, 1), av.val[1], xjv, 0);
                vst2q_f64((double *)(y_loc + i), yv);
                dr = vfmaq_f64(vfmaq_f64(dr, av.val[0], xv.val[0]), av.val[1], xv.val[1]);
                di = vfmsq_f64(vfmaq_f64(di, av.val[0], xv.val[1]), av.val[1], xv.val[0]);
            }
            dot_r = vaddvq_f64(dr);
            dot_i = vaddvq_f64(di);
#endif
            for (; i < n; ++i) {
                const double ar = col_a[i].re, ai = col_a[i].im;
                y_loc[i].re += (ar * xj.re - ai * xj.im);
                y_loc[i].im += (ar * xj.im + ai * xj.re);
                dot_r += (ar * X[i].re + ai * X[i].im);
                dot_i += (ar * X[i].im - ai * X[i].re);
            }
            y_loc[j].re += dot_r;
            y_loc[j].im += dot_i;
        } else {
            double dot_r[4] = {0.0, 0.0, 0.0, 0.0};
            double dot_i[4] = {0.0, 0.0, 0.0, 0.0};
            const ozaki_complex64_t *xc_p[4];
            ozaki_complex64_t *yc_p[4];
            ozaki_complex64_t xj_v[4];
            for (int c = 0; c < cb; ++c) {
                xc_p[c] = X + (size_t)c * ldx;
                yc_p[c] = y_loc + (size_t)c * n_sz;
                xj_v[c] = xc_p[c][j];
            }
            int i = j + 1;
#if OZAKI_SME_HAVE_GCD_NEON
            float64x2_t xjv[4], dr[4], di[4];
            for (int c = 0; c < cb; ++c) {
                xjv[c] = vld1q_f64((const double *)&xj_v[c]);
                dr[c] = vdupq_n_f64(0.0);
                di[c] = vdupq_n_f64(0.0);
            }
            for (; i + 1 < n; i += 2) {
                const float64x2x2_t av = vld2q_f64((const double *)(col_a + i));
                for (int c = 0; c < cb; ++c) {
                    const float64x2x2_t xv = vld2q_f64((const double *)(xc_p[c] + i));
                    float64x2x2_t yv = vld2q_f64((const double *)(yc_p[c] + i));
                    yv.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(yv.val[0], av.val[0], xjv[c], 0), av.val[1], xjv[c], 1);
                    yv.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(yv.val[1], av.val[0], xjv[c], 1), av.val[1], xjv[c], 0);
                    vst2q_f64((double *)(yc_p[c] + i), yv);
                    dr[c] = vfmaq_f64(vfmaq_f64(dr[c], av.val[0], xv.val[0]), av.val[1], xv.val[1]);
                    di[c] = vfmsq_f64(vfmaq_f64(di[c], av.val[0], xv.val[1]), av.val[1], xv.val[0]);
                }
            }
            for (int c = 0; c < cb; ++c) {
                dot_r[c] = vaddvq_f64(dr[c]);
                dot_i[c] = vaddvq_f64(di[c]);
            }
#endif
            for (; i < n; ++i) {
                const double ar = col_a[i].re, ai = col_a[i].im;
                for (int c = 0; c < cb; ++c) {
                    yc_p[c][i].re += (ar * xj_v[c].re - ai * xj_v[c].im);
                    yc_p[c][i].im += (ar * xj_v[c].im + ai * xj_v[c].re);
                    dot_r[c] += (ar * xc_p[c][i].re + ai * xc_p[c][i].im);
                    dot_i[c] += (ar * xc_p[c][i].im - ai * xc_p[c][i].re);
                }
            }
            for (int c = 0; c < cb; ++c) {
                yc_p[c][j].re += dot_r[c];
                yc_p[c][j].im += dot_i[c];
            }
        }
    }
}

static void zresidual_herm_stripes_accum(
    int tid, int nthreads, int n, int cb,
    const ozaki_complex64_t *A, size_t lda,
    const ozaki_complex64_t *X, size_t ldx,
    ozaki_complex64_t *y_loc) {
    memset(y_loc, 0, (size_t)n * (size_t)cb * sizeof(ozaki_complex64_t));
    for (int j0 = tid * 32; j0 < n; j0 += nthreads * 32) {
        zresidual_herm_col_range_add(j0, min_int(n, j0 + 32), n, cb, A, lda, X, ldx, y_loc);
    }
}

static void zresidual_reduce_rows(
    int r0, int r1, int n, int cb, int nt,
    const ozaki_complex64_t *y_parts, size_t part_stride,
    const ozaki_complex64_t *B_orig, size_t ldb,
    ozaki_complex64_t *R, size_t ldr) {
    const size_t n_sz = (size_t)n;
    for (int c = 0; c < cb; ++c) {
        const ozaki_complex64_t *bc = B_orig + (size_t)c * ldb;
        ozaki_complex64_t *rc = R + (size_t)c * ldr;
        const size_t col_off = (size_t)c * n_sz;
        for (int i = r0; i < r1; ++i) {
            double sr = 0.0, si = 0.0;
            for (int t = 0; t < nt; ++t) {
                const ozaki_complex64_t v = y_parts[(size_t)t * part_stride + col_off + (size_t)i];
                sr += v.re;
                si += v.im;
            }
            rc[i].re = bc[i].re - sr;
            rc[i].im = bc[i].im - si;
        }
    }
}

#if OZAKI_SME_HAVE_GCD_NEON
typedef struct {
    int n;
    int cb;
    const ozaki_complex64_t *A;
    size_t lda;
    const ozaki_complex64_t *X;
    size_t ldx;
    const ozaki_complex64_t *B_orig;
    size_t ldb;
    ozaki_complex64_t *R;
    size_t ldr;
    ozaki_complex64_t *y_parts;
    size_t part_stride;
    _Alignas(128) atomic_int col_cursor;
    sme_team_barrier_t bar;
} zresidual_team;

static void zresidual_join(zresidual_team *ctx, int tid, int nt) {
    int local_sense = 0;
    sme_team_barrier_wait(&ctx->bar, &local_sense, nt);
    const sme_range rows = sme_partition(ctx->n, tid, nt);
    zresidual_reduce_rows(rows.first, rows.end, ctx->n, ctx->cb, nt,
                          ctx->y_parts, ctx->part_stride, ctx->B_orig, ctx->ldb, ctx->R, ctx->ldr);
}

/* Both workers claim 16 columns at a time. Keep the inner calls direct so
 * the full and Hermitian kernels can be optimized independently. */
static void zresid_gen_team_worker(int tid, int nthreads, void *opaque) {
    zresidual_team *ctx = opaque;
    ozaki_complex64_t *y_loc = ctx->y_parts + (size_t)tid * ctx->part_stride;
    memset(y_loc, 0, (size_t)ctx->n * (size_t)ctx->cb * sizeof(ozaki_complex64_t));
    for (;;) {
        const int j0 = atomic_fetch_add_explicit(&ctx->col_cursor, 16, memory_order_relaxed);
        if (j0 >= ctx->n) break;
        const int j1 = min_int(j0 + 16, ctx->n);
        zresidual_gen_col_range_add(j0, j1, ctx->n, ctx->cb, ctx->A, ctx->lda, ctx->X, ctx->ldx, y_loc);
    }
    zresidual_join(ctx, tid, nthreads);
}

static void zresid_herm_team_worker(int tid, int nthreads, void *opaque) {
    zresidual_team *ctx = opaque;
    ozaki_complex64_t *y_loc = ctx->y_parts + (size_t)tid * ctx->part_stride;
    memset(y_loc, 0, (size_t)ctx->n * (size_t)ctx->cb * sizeof(ozaki_complex64_t));
    for (;;) {
        const int j0 = atomic_fetch_add_explicit(&ctx->col_cursor, 16, memory_order_relaxed);
        if (j0 >= ctx->n) break;
        const int j1 = min_int(j0 + 16, ctx->n);
        zresidual_herm_col_range_add(j0, j1, ctx->n, ctx->cb, ctx->A, ctx->lda, ctx->X, ctx->ldx, y_loc);
    }
    zresidual_join(ctx, tid, nthreads);
}
#endif

/* GCD and serial calls use a fixed partition. Full matrices split contiguous
 * columns. Hermitian matrices distribute cyclic 32-column stripes. */
static void zresidual_accumulate(
    bool lower, int tid, int nt, int n, int cb,
    const ozaki_complex64_t *A, size_t lda, const ozaki_complex64_t *X, size_t ldx,
    ozaki_complex64_t *part) {
    if (lower) zresidual_herm_stripes_accum(tid, nt, n, cb, A, lda, X, ldx, part);
    else zresidual_gen_cols_accum(tid, nt, n, cb, A, lda, X, ldx, part);
}

static int zresidual_block(
    bool lower, int n, int cb,
    const ozaki_complex64_t *A, size_t lda, const ozaki_complex64_t *X, size_t ldx,
    const ozaki_complex64_t *B, size_t ldb, ozaki_complex64_t *R, size_t ldr) {
    const size_t elements = (size_t)n * cb;
#if OZAKI_SME_HAVE_GCD_NEON
    if (n >= 128) {
        const size_t stride = (elements + 7u) & ~(size_t)7u;
        int sme = 0, neon = 0;
        ozaki_cpu_sme_neon_get_config(NULL, &sme, &neon);
        const int gcd_width = min_int(8, (n + 63) / 64);
        const int limit = ozaki_cpu_limit_threads(
            sme + neon > 0 ? min_int(SME_ALL_TEAM_MAX, sme + neon) : gcd_width);
        sme_cache *lease = NULL;
        ozaki_complex64_t *parts = sme_borrow(SME_ZPANEL, limit * stride, &lease);
        if (!parts) return -2;

        zresidual_team ctx = {
            .n = n, .cb = cb, .A = A, .lda = lda, .X = X, .ldx = ldx,
            .B_orig = B, .ldb = ldb, .R = R, .ldr = ldr,
            .y_parts = parts, .part_stride = stride,
        };
        atomic_init(&ctx.col_cursor, 0);
        sme_team_barrier_init(&ctx.bar, limit);
        ozaki_sme_team_fn worker = lower ? zresid_herm_team_worker : zresid_gen_team_worker;
        if (ozaki_sme_run_team(limit, worker, &ctx) != 0) {
            /* Two synchronous passes avoid a barrier on a GCD queue. */
            const int nt = min_int(limit, gcd_width);
            ozaki_cpu_dispatch_owned((size_t)nt, ^(size_t t) {
                zresidual_accumulate(lower, t, nt, n, cb, A, lda, X, ldx, parts + t * stride);
            });
            ozaki_cpu_dispatch_owned((size_t)nt, ^(size_t t) {
                const sme_range rows = sme_partition(n, t, nt);
                zresidual_reduce_rows(rows.first, rows.end, n, cb, nt, parts, stride, B, ldb, R, ldr);
            });
        }
        sme_release(parts, lease);
        return 0;
    }
#endif
    ozaki_complex64_t *part = malloc(elements * sizeof(*part));
    if (!part) return -2;
    zresidual_accumulate(lower, 0, 1, n, cb, A, lda, X, ldx, part);
    zresidual_reduce_rows(0, n, n, cb, 1, part, elements, B, ldb, R, ldr);
    free(part);
    return 0;
}

static int zresidual(
    bool lower, int n, int nrhs,
    const ozaki_complex64_t *A, int lda, const ozaki_complex64_t *X, int ldx,
    const ozaki_complex64_t *B, int ldb, ozaki_complex64_t *R, int ldr) {
    if (n < 0 || nrhs < 0) return -1;
    if (n == 0 || nrhs == 0) return 0;
    size_t span;
    const bool in_place = R == B && ldr == ldb;
    if (!sme_span(B, n, nrhs, ldb, sizeof(*B), &span) ||
        !sme_disjoint(A, n, n, lda, R, n, nrhs, ldr, sizeof(*R)) ||
        !sme_disjoint(X, n, nrhs, ldx, R, n, nrhs, ldr, sizeof(*R)) ||
        (!in_place && !sme_disjoint(B, n, nrhs, ldb, R, n, nrhs, ldr, sizeof(*R)))) return -1;

    if (!lower && (nrhs > 4 || n < 64)) {
        if (!in_place) {
            for (int c = 0; c < nrhs; ++c) {
                memcpy(R + (size_t)c * ldr, B + (size_t)c * ldb, (size_t)n * sizeof(*R));
            }
        }
        return ozaki_sme_neon_zgemm(
            OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, n, nrhs, n,
            (ozaki_complex64_t){-1.0, 0.0}, A, lda, X, ldx,
            (ozaki_complex64_t){1.0, 0.0}, R, ldr);
    }

    for (int col = 0; col < nrhs; ) {
        const int cb = min_int(4, nrhs - col);
        const int rc = zresidual_block(lower, n, cb, A, lda, X + (size_t)col * ldx, ldx,
                                       B + (size_t)col * ldb, ldb, R + (size_t)col * ldr, ldr);
        if (rc) return rc;
        col += cb;
    }
    return 0;
}

int ozaki_sme_neon_zresidual_general(
    int n, int nrhs,
    const ozaki_complex64_t *A, int lda, const ozaki_complex64_t *X, int ldx,
    const ozaki_complex64_t *B, int ldb, ozaki_complex64_t *R, int ldr) {
    return zresidual(false, n, nrhs, A, lda, X, ldx, B, ldb, R, ldr);
}

int ozaki_sme_neon_zresidual_herm_lower(
    int n, int nrhs,
    const ozaki_complex64_t *A, int lda, const ozaki_complex64_t *X, int ldx,
    const ozaki_complex64_t *B, int ldb, ozaki_complex64_t *R, int ldr) {
    return zresidual(true, n, nrhs, A, lda, X, ldx, B, ldb, R, ldr);
}

static int ztrsm_left(
    int mode, int m, int n, const ozaki_complex64_t *T, int ldt, ozaki_complex64_t *B, int ldb) {
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!sme_disjoint(T, m, m, ldt, B, m, n, ldb, sizeof(*T))) return -1;
    if (m >= 512 && n <= 8) return zfast_trsm_left(mode, m, n, T, ldt, B, ldb);

    switch (mode) {
    case ZFAST_TRSM_LOWER_UNIT: return ztrsm_left_lower_unit_rec(m, n, T, ldt, B, ldb);
    case ZFAST_TRSM_LOWER_NONUNIT: return ztrsm_left_lower_notrans_rec(m, n, T, ldt, B, ldb);
    case ZFAST_TRSM_LOWER_CONJTRANS: return ztrsm_left_lower_conjtrans_rec(m, n, T, ldt, B, ldb);
    case ZFAST_TRSM_UPPER: return ztrsm_left_upper_rec(m, n, T, ldt, B, ldb);
    default: return -1;
    }
}

int ozaki_sme_neon_ztrsm_left_lower_unit(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    return ztrsm_left(ZFAST_TRSM_LOWER_UNIT, m, n, L, ldl, B, ldb);
}

int ozaki_sme_neon_ztrsm_left_upper(
    int m, int n, const ozaki_complex64_t *U, int ldu, ozaki_complex64_t *B, int ldb) {
    return ztrsm_left(ZFAST_TRSM_UPPER, m, n, U, ldu, B, ldb);
}

int ozaki_sme_neon_ztrsm_left_lower_notrans(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    return ztrsm_left(ZFAST_TRSM_LOWER_NONUNIT, m, n, L, ldl, B, ldb);
}

int ozaki_sme_neon_ztrsm_left_lower_conjtrans(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    return ztrsm_left(ZFAST_TRSM_LOWER_CONJTRANS, m, n, L, ldl, B, ldb);
}
