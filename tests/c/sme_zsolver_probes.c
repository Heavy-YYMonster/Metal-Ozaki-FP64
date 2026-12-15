/* Reference experiments exercise the production packers and GEMM kernels.
 * These entry points are linked only into the complex solver test. */
#include "../../csrc/sme/ozaki_sme_cpack.h"

int ozaki_sme_neon_zsolver_fp32_sgemm_for_test(
    int trans_a, int trans_b, int M, int N, int K,
    float alpha, const float *A, int lda,
    const float *B, int ldb,
    float beta, float *C, int ldc) {
    if ((trans_a != OZAKI_CPU_NO_TRANS && trans_a != OZAKI_CPU_TRANS) ||
        (trans_b != OZAKI_CPU_NO_TRANS && trans_b != OZAKI_CPU_TRANS) ||
        M < 0 || N < 0 || K < 0) {
        return -1;
    }
    if (M == 0 || N == 0) return 0;
    if (!C || ldc < M) return -1;
    if (K > 0 && alpha != 0.0f) {
        const int min_lda = (trans_a == OZAKI_CPU_NO_TRANS) ? M : K;
        const int min_ldb = (trans_b == OZAKI_CPU_NO_TRANS) ? K : N;
        if (!A || !B || lda < min_lda || ldb < min_ldb) return -1;
    }
    return sme_plane_sgemm(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
}

static int ctrtri_lower_planar_leaf(
    int n, bool unit_diag,
    const float *Lr, const float *Li, size_t ldl,
    float *Wr, float *Wi, size_t ldw) {
    if (!unit_diag) {
        for (int j = 0; j < n; ++j) {
            const float dr = Lr[(size_t)j * ldl + (size_t)j];
            const float di = Li[(size_t)j * ldl + (size_t)j];
            const float mag = hypotf(dr, di);
            if (!isfinite(dr) || !isfinite(di) || !isfinite(mag) ||
                mag < ZFP32_PIV_MIN || mag > ZFP32_PIV_MAX) {
                return 1;
            }
        }
    }
    for (int j = 0; j < n; ++j) {
        float *wjr = Wr + (size_t)j * ldw;
        float *wji = Wi + (size_t)j * ldw;
        memset(wjr, 0, (size_t)n * sizeof(float));
        memset(wji, 0, (size_t)n * sizeof(float));
        if (unit_diag) {
            wjr[j] = 1.0f;
            wji[j] = 0.0f;
        } else {
            const float dr = Lr[(size_t)j * ldl + (size_t)j];
            const float di = Li[(size_t)j * ldl + (size_t)j];
            if (di == 0.0f) {
                wjr[j] = (float)(1.0 / (double)dr);
                wji[j] = 0.0f;
            } else {
                const ozaki_complex64_t inv = ozaki_z_div(
                    (ozaki_complex64_t){1.0, 0.0},
                    (ozaki_complex64_t){(double)dr, (double)di});
                wjr[j] = (float)inv.re;
                wji[j] = (float)inv.im;
            }
        }
        for (int k = j; k < n; ++k) {
            if (k > j && !unit_diag) {
                const float dr = Lr[(size_t)k * ldl + (size_t)k];
                const float di = Li[(size_t)k * ldl + (size_t)k];
                if (di == 0.0f) {
                    const float inv = (float)(1.0 / (double)dr);
                    wjr[k] *= inv;
                    wji[k] *= inv;
                } else {
                    const ozaki_complex64_t q = ozaki_z_div(
                        (ozaki_complex64_t){(double)wjr[k], (double)wji[k]},
                        (ozaki_complex64_t){(double)dr, (double)di});
                    wjr[k] = (float)q.re;
                    wji[k] = (float)q.im;
                }
            }
            const float wr = wjr[k], wi = wji[k];
            if (wr == 0.0f && wi == 0.0f) continue;
            const float *lkr = Lr + (size_t)k * ldl;
            const float *lki = Li + (size_t)k * ldl;
            int i = k + 1;
#if OZAKI_SME_HAVE_GCD_NEON
            const float32x4_t vwr = vdupq_n_f32(wr);
            const float32x4_t vwi = vdupq_n_f32(wi);
            for (; i + 3 < n; i += 4) {
                const float32x4_t lr = vld1q_f32(lkr + i);
                const float32x4_t li = vld1q_f32(lki + i);
                vst1q_f32(wjr + i, vfmaq_f32(vfmsq_f32(vld1q_f32(wjr + i), lr, vwr), li, vwi));
                vst1q_f32(wji + i, vfmsq_f32(vfmsq_f32(vld1q_f32(wji + i), lr, vwi), li, vwr));
            }
#endif
            for (; i < n; ++i) {
                const float lr = lkr[i], li = lki[i];
                wjr[i] -= (lr * wr - li * wi);
                wji[i] -= (lr * wi + li * wr);
            }
        }
    }
    return 0;
}

static int ctrtri_lower_planar_rec(
    int n, bool unit_diag,
    const float *Lr, const float *Li, size_t ldl,
    float *Wr, float *Wi, size_t ldw,
    float *Tr, float *Ti, size_t ldt) {
    if (n <= 64) {
        return ctrtri_lower_planar_leaf(n, unit_diag, Lr, Li, ldl, Wr, Wi, ldw);
    }
    const int n1 = split_half_aligned(n, 64);
    const int n2 = n - n1;
    for (int c = 0; c < n2; ++c) {
        memset(Wr + (size_t)(n1 + c) * ldw, 0, (size_t)n1 * sizeof(float));
        memset(Wi + (size_t)(n1 + c) * ldw, 0, (size_t)n1 * sizeof(float));
    }
    if (ctrtri_lower_planar_rec(n1, unit_diag, Lr, Li, ldl, Wr, Wi, ldw, Tr, Ti, ldt) != 0) return 1;
    const size_t loff = (size_t)n1 * ldl + (size_t)n1;
    const size_t woff = (size_t)n1 * ldw + (size_t)n1;
    if (ctrtri_lower_planar_rec(n2, unit_diag, Lr + loff, Li + loff, ldl,
                                Wr + woff, Wi + woff, ldw, Tr, Ti, ldt) != 0) return 1;
    /* T = L21 * W11 (n2 x n1) */
    const float *L21r = Lr + (size_t)n1, *L21i = Li + (size_t)n1;
    if (sme_plane_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, n2, n1, n1,
                           1.0f, L21r, (int)ldl, Wr, (int)ldw, 0.0f, Tr, (int)ldt) != 0 ||
        sme_plane_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, n2, n1, n1,
                           -1.0f, L21i, (int)ldl, Wi, (int)ldw, 1.0f, Tr, (int)ldt) != 0 ||
        sme_plane_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, n2, n1, n1,
                           1.0f, L21r, (int)ldl, Wi, (int)ldw, 0.0f, Ti, (int)ldt) != 0 ||
        sme_plane_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, n2, n1, n1,
                           1.0f, L21i, (int)ldl, Wr, (int)ldw, 1.0f, Ti, (int)ldt) != 0) {
        return 1;
    }
    /* W21 = -W22 * T (n2 x n1) */
    const float *W22r = Wr + woff, *W22i = Wi + woff;
    float *W21r = Wr + (size_t)n1, *W21i = Wi + (size_t)n1;
    if (sme_plane_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, n2, n1, n2,
                           -1.0f, W22r, (int)ldw, Tr, (int)ldt, 0.0f, W21r, (int)ldw) != 0 ||
        sme_plane_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, n2, n1, n2,
                           1.0f, W22i, (int)ldw, Ti, (int)ldt, 1.0f, W21r, (int)ldw) != 0 ||
        sme_plane_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, n2, n1, n2,
                           -1.0f, W22r, (int)ldw, Ti, (int)ldt, 0.0f, W21i, (int)ldw) != 0 ||
        sme_plane_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, n2, n1, n2,
                           -1.0f, W22i, (int)ldw, Tr, (int)ldt, 1.0f, W21i, (int)ldw) != 0) {
        return 1;
    }
    return 0;
}

static bool ctrtri_planar_lower_inf_norm(
    int n, bool unit_diag, const float *Mr, const float *Mi, size_t ldm, double *out_norm) {
    double stack_r[1024];
    double *rsum = (n <= 1024) ? stack_r : (double *)malloc((size_t)n * sizeof(double));
    if (!rsum) return false;
    for (int i = 0; i < n; ++i) rsum[i] = unit_diag ? 1.0 : 0.0;
    bool ok = true;
    for (int j = 0; j < n && ok; ++j) {
        const float *cr = Mr + (size_t)j * ldm;
        const float *ci = Mi + (size_t)j * ldm;
        const int i0 = unit_diag ? (j + 1) : j;
        for (int i = i0; i < n; ++i) {
            const float re = cr[i], im = ci[i];
            if (!isfinite(re) || !isfinite(im)) { ok = false; break; }
            rsum[i] += hypot((double)re, (double)im);
        }
    }
    double mx = 0.0;
    if (ok) {
        for (int i = 0; i < n; ++i) {
            if (!isfinite(rsum[i])) { ok = false; break; }
            if (rsum[i] > mx) mx = rsum[i];
        }
    }
    if (rsum != stack_r) free(rsum);
    if (!ok || !isfinite(mx)) return false;
    *out_norm = mx;
    return true;
}

int ozaki_sme_neon_ztrtri_lower_fp32_guarded(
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

    int exp_used = 0;
    if (unit_diag) {
        /* Scan strict lower triangle only; diagonal is implicit 1.0.
         * Accept any finite matrix with max |L_ij| <= 1e6 (tiny sub-1e-38 entries flush harmlessly vs 1.0 diag). */
        double max_l = 1.0;
        const size_t ldl_sz = (size_t)ldl;
        for (int j = 0; j < n; ++j) {
            const ozaki_complex64_t *col = L + (size_t)j * ldl_sz;
            for (int i = j + 1; i < n; ++i) {
                const double re = col[i].re, im = col[i].im;
                if (!isfinite(re) || !isfinite(im)) return 1;
                const double cm = fmax(fabs(re), fabs(im));
                if (cm > max_l) max_l = cm;
            }
        }
        if (!isfinite(max_l) || max_l > 1e6) return 1;
        exp_used = 0;
    } else {
        double max_l = 0.0, min_l = 1.7976931348623157e+308;
        if (!zfp32_scan_lower_fp64(n, L, ldl, false, &max_l, &min_l)) return 1;
        if (max_l == 0.0 || !isfinite(max_l) || !(min_l > 0.0) || min_l > max_l) return 1;
        int exp_max = 0, exp_min = 0;
        (void)frexp(max_l, &exp_max);
        (void)frexp(min_l, &exp_min);
        if (exp_max < -ZFP32_MAX_EXP_ABS || exp_max > ZFP32_MAX_EXP_ABS ||
            exp_max - exp_min > ZFP32_MAX_RANGE_BITS) {
            return 1;
        }
        exp_used = exp_max;
    }
    /* L_s = 2^{-e} L => W_s = L_s^{-1} = 2^{+e} L^{-1} => W = 2^{-e} W_s */
    const double scale_down = ldexp(1.0, -exp_used);
    const double scale_up_w = ldexp(1.0, -exp_used);
    if (!isfinite(scale_down) || scale_down <= 0.0 || !isfinite(scale_up_w) || scale_up_w <= 0.0) {
        return 1;
    }

    const size_t pld = zfp32_conflict_free_ld(n);
    const size_t plane = pld * (size_t)n;
    const int half_n = (n / 2) + 64;
    const size_t ldt = zfp32_conflict_free_ld(half_n);
    const size_t t_elems = ldt * (size_t)half_n;
    if (4u * plane > SIZE_MAX - 2u * t_elems) return 1;

    sme_cache *lease = NULL;
    float *scratch = sme_borrow(SME_CPANEL, 4u * plane + 2u * t_elems, &lease);
    if (!scratch) return 1;

    float *Lr = scratch;
    float *Li = Lr + plane;
    float *Wr = Li + plane;
    float *Wi = Wr + plane;
    float *Tr = Wi + plane;
    float *Ti = Tr + t_elems;

    if (unit_diag) {
        const size_t ldl_sz = (size_t)ldl;
        for (int j = 0; j < n; ++j) {
            const ozaki_complex64_t *sc = L + (size_t)j * ldl_sz;
            float *dr = Lr + (size_t)j * pld;
            float *di = Li + (size_t)j * pld;
            if (j > 0) {
                memset(dr, 0, (size_t)j * sizeof(float));
                memset(di, 0, (size_t)j * sizeof(float));
            }
            dr[j] = 1.0f;
            di[j] = 0.0f;
            for (int i = j + 1; i < n; ++i) {
                dr[i] = (float)sc[i].re;
                di[i] = (float)sc[i].im;
            }
        }
    } else {
        zfp32_pack_lower_to_planar(n, L, ldl, scale_down, Lr, Li, pld);
    }

    double norm_l = 0.0, norm_w = 0.0;
    int rc = 1;
    if (ctrtri_planar_lower_inf_norm(n, unit_diag != 0, Lr, Li, pld, &norm_l) && norm_l > 0.0 &&
        ctrtri_lower_planar_rec(n, unit_diag != 0, Lr, Li, pld, Wr, Wi, pld, Tr, Ti, ldt) == 0 &&
        zfp32_check_planar(n, n, Wr, Wi, pld, false, false, true, ZFP32_OUT_MAX) &&
        ctrtri_planar_lower_inf_norm(n, false, Wr, Wi, pld, &norm_w) && norm_w > 0.0) {
        const double cond_est = norm_l * norm_w;
        if (out_cond_est) *out_cond_est = cond_est;
        if (isfinite(cond_est) && cond_est > 0.0 && cond_est <= cond_limit) {
            zfp32_unpack_planar_to_fp64(n, n, Wr, Wi, pld, scale_up_w, false, false, W, ldw);
            rc = 0;
        }
    }

    sme_release(scratch, lease);
    return rc;
}

static void zgemm_sub_fp32_epilogue_cols(
    int j0, int j1, int M, size_t ldc_sz, size_t ldt_sz,
    double scale_up, const float *Tr, const float *Ti, ozaki_complex64_t *C) {
    for (int j = j0; j < j1; ++j) {
        ozaki_complex64_t *col = C + (size_t)j * ldc_sz;
        const float *tr = Tr + (size_t)j * ldt_sz;
        const float *ti = Ti + (size_t)j * ldt_sz;
        int i = 0;
#if OZAKI_SME_HAVE_GCD_NEON
        const float64x2_t vsc = vdupq_n_f64(scale_up);
        for (; i + 3 < M; i += 4) {
            const float32x4_t r4 = vld1q_f32(tr + i);
            const float32x4_t i4 = vld1q_f32(ti + i);
            float64x2x2_t c0 = vld2q_f64((const double *)(col + i));
            float64x2x2_t c1 = vld2q_f64((const double *)(col + i + 2));
            c0.val[0] = vfmaq_f64(c0.val[0], vcvt_f64_f32(vget_low_f32(r4)),  vsc);
            c0.val[1] = vfmaq_f64(c0.val[1], vcvt_f64_f32(vget_low_f32(i4)),  vsc);
            c1.val[0] = vfmaq_f64(c1.val[0], vcvt_high_f64_f32(r4),           vsc);
            c1.val[1] = vfmaq_f64(c1.val[1], vcvt_high_f64_f32(i4),           vsc);
            vst2q_f64((double *)(col + i),     c0);
            vst2q_f64((double *)(col + i + 2), c1);
        }
#endif
        for (; i < M; ++i) {
            col[i].re += scale_up * (double)tr[i];
            col[i].im += scale_up * (double)ti[i];
        }
    }
}

#if OZAKI_SME_HAVE_GCD_NEON
typedef struct {
    int M, N;
    size_t ldc_sz, ldt_sz;
    double scale_up;
    const float *Tr, *Ti;
    ozaki_complex64_t *C;
} zgemm_sub_fp32_ep_ctx_t;

static void zgemm_sub_fp32_ep_worker(int tid, int nthreads, void *opaque) {
    const zgemm_sub_fp32_ep_ctx_t *ctx = (const zgemm_sub_fp32_ep_ctx_t *)opaque;
    const int j0 = (ctx->N * tid) / nthreads;
    const int j1 = (ctx->N * (tid + 1)) / nthreads;
    if (j0 < j1) {
        zgemm_sub_fp32_epilogue_cols(
            j0, j1, ctx->M, ctx->ldc_sz, ctx->ldt_sz, ctx->scale_up, ctx->Tr, ctx->Ti, ctx->C);
    }
}
#endif

/* Guarded update C -= A op(B), with an optional conjugate transpose of B. */
int ozaki_sme_neon_zgemm_sub_fp32_guarded(
    int conj_b, int M, int N, int K,
    const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t *C, int ldc) {
    if (M < 0 || N < 0 || K < 0) return -1;
    if (M == 0 || N == 0 || K == 0) return 0;
    const int b_rows = conj_b ? N : K;
    const int b_cols = conj_b ? K : N;
    if (!sme_disjoint(A, M, K, lda, C, M, N, ldc, sizeof(ozaki_complex64_t)) ||
        !sme_disjoint(B, b_rows, b_cols, ldb, C, M, N, ldc, sizeof(ozaki_complex64_t))) {
        return -1;
    }

    int exp_a_est = 0, exp_b_est = 0;
    bool have_a_est = false, have_b_est = false;
    if (!zfp32_sample_rect_exp(M, K, A, (size_t)lda, ZFP32_MAX_CHOL_HALF_EXP, &exp_a_est, &have_a_est) ||
        !zfp32_sample_rect_exp(b_rows, b_cols, B, (size_t)ldb, ZFP32_MAX_CHOL_HALF_EXP, &exp_b_est, &have_b_est)) {
        return 1;
    }

    const size_t pld_a = zfp32_conflict_free_ld(M);
    const size_t pld_b = zfp32_conflict_free_ld(b_rows);
    if ((size_t)K > SIZE_MAX / (2u * pld_a) || (size_t)b_cols > SIZE_MAX / (2u * pld_b)) return 1;
    const size_t a_elems = pld_a * (size_t)K;
    const size_t b_elems = pld_b * (size_t)b_cols;

    /* Tile N into chunks nc so 2 * pld_a * nc <= 16 MB (4M floats -> SLC-resident). */
    int nc_max = (int)((2u * 1024u * 1024u) / (pld_a > 0u ? pld_a : 1u));
    nc_max = (nc_max / 64) * 64;
    if (nc_max < 128) nc_max = 128;
    if (nc_max > N) nc_max = N;
    const size_t t_elems = pld_a * (size_t)nc_max;
    if (2u * a_elems > SIZE_MAX - 2u * b_elems ||
        2u * a_elems + 2u * b_elems > SIZE_MAX - 2u * t_elems) {
        return 1;
    }

    sme_cache *lease = NULL;
    float *scratch = sme_borrow(SME_CPANEL, 2u * a_elems + 2u * b_elems + 2u * t_elems, &lease);
    if (!scratch) return 1;

    float *Ar = scratch;
    float *Ai = Ar + a_elems;
    float *Br = Ai + a_elems;
    float *Bi = Br + b_elems;
    float *Tr = Bi + b_elems;
    float *Ti = Tr + t_elems;

    double max_a = 0.0, min_a = 1.7976931348623157e+308;
    const bool a_ok = zfp32_scan_and_pack_rect_fp64(
        M, K, A, lda, ldexp(1.0, -exp_a_est), Ar, Ai, pld_a, &max_a, &min_a);
    double max_b = 0.0, min_b = 1.7976931348623157e+308;
    const bool b_ok = a_ok && zfp32_scan_and_pack_rect_fp64(
        b_rows, b_cols, B, ldb, ldexp(1.0, -exp_b_est), Br, Bi, pld_b, &max_b, &min_b);

    if (!a_ok || !b_ok || !isfinite(max_a) || !isfinite(max_b)) {
        sme_release(scratch, lease);
        return 1;
    }
    if (max_a == 0.0 || max_b == 0.0) {
        sme_release(scratch, lease);
        return 0;
    }
    if (!(min_a > 0.0) || min_a > max_a || !(min_b > 0.0) || min_b > max_b) {
        sme_release(scratch, lease);
        return 1;
    }

    int exp_a_max = 0, exp_a_min = 0, exp_b_max = 0, exp_b_min = 0;
    (void)frexp(max_a, &exp_a_max);
    (void)frexp(min_a, &exp_a_min);
    (void)frexp(max_b, &exp_b_max);
    (void)frexp(min_b, &exp_b_min);
    if (exp_a_max < -ZFP32_MAX_CHOL_HALF_EXP || exp_a_max > ZFP32_MAX_CHOL_HALF_EXP ||
        exp_b_max < -ZFP32_MAX_CHOL_HALF_EXP || exp_b_max > ZFP32_MAX_CHOL_HALF_EXP ||
        exp_a_max - exp_a_min > ZFP32_MAX_RANGE_BITS ||
        exp_b_max - exp_b_min > ZFP32_MAX_RANGE_BITS) {
        sme_release(scratch, lease);
        return 1;
    }

    int exp_a_used = exp_a_est;
    if (!have_a_est || exp_a_max - exp_a_est > 16 || exp_a_est - exp_a_max > 16) {
        const double sd = ldexp(1.0, -exp_a_max);
        if (!isfinite(sd) || sd <= 0.0) {
            sme_release(scratch, lease);
            return 1;
        }
        zfp32_pack_rect_to_planar(M, K, A, lda, sd, Ar, Ai, pld_a);
        exp_a_used = exp_a_max;
    }
    int exp_b_used = exp_b_est;
    if (!have_b_est || exp_b_max - exp_b_est > 16 || exp_b_est - exp_b_max > 16) {
        const double sd = ldexp(1.0, -exp_b_max);
        if (!isfinite(sd) || sd <= 0.0) {
            sme_release(scratch, lease);
            return 1;
        }
        zfp32_pack_rect_to_planar(b_rows, b_cols, B, ldb, sd, Br, Bi, pld_b);
        exp_b_used = exp_b_max;
    }

    const double scale_up = ldexp(1.0, exp_a_used + exp_b_used);
    if (!isfinite(scale_up) || scale_up <= 0.0) {
        sme_release(scratch, lease);
        return 1;
    }

    /* Scaled entries satisfy |Ar|,|Ai|,|Br|,|Bi| <= 2^16, so |T| <= 2*K*2^32 << FLT_MAX;
     * compute each N-tile into zeroed (Tr, Ti) = -A*op(B) via 3M Karatsuba and accumulate in FP64. */
    const int trans_b = conj_b ? OZAKI_CPU_TRANS : OZAKI_CPU_NO_TRANS;
    int rc = 0;
    for (int n0 = 0; n0 < N; n0 += nc_max) {
        const int nc = min_int(nc_max, N - n0);
        const size_t tile_floats = pld_a * (size_t)nc;
        memset(Tr, 0, tile_floats * sizeof(float));
        memset(Ti, 0, tile_floats * sizeof(float));
        const float *br_n = conj_b ? (Br + (size_t)n0) : (Br + (size_t)n0 * pld_b);
        const float *bi_n = conj_b ? (Bi + (size_t)n0) : (Bi + (size_t)n0 * pld_b);
        if (cgemm_sub_planar_fp32(
                OZAKI_CPU_NO_TRANS, trans_b, conj_b != 0,
                M, nc, K, Ar, Ai, (int)pld_a, br_n, bi_n, (int)pld_b,
                Tr, Ti, (int)pld_a) != 0) {
            rc = 1;
            break;
        }
        ozaki_complex64_t *c_n = C + (size_t)n0 * (size_t)ldc;
#if OZAKI_SME_HAVE_GCD_NEON
        if ((uint64_t)M * (uint64_t)nc >= 16384ULL && nc >= 8) {
            zgemm_sub_fp32_ep_ctx_t ep = {M, nc, (size_t)ldc, pld_a, scale_up, Tr, Ti, c_n};
            if (ozaki_sme_run_team(SME_ALL_TEAM_MAX, zgemm_sub_fp32_ep_worker, &ep) != 0) {
                const int nt = min_int(8, (nc + 7) / 8);
                zgemm_sub_fp32_ep_ctx_t *ep_p = &ep;
                ozaki_cpu_dispatch_apply((size_t)nt, ^(size_t t) {
                    zgemm_sub_fp32_ep_worker((int)t, nt, ep_p);
                });
            }
        } else
#endif
        {
            zgemm_sub_fp32_epilogue_cols(0, nc, M, (size_t)ldc, pld_a, scale_up, Tr, Ti, c_n);
        }
    }

    sme_release(scratch, lease);
    return (rc == 0) ? 0 : 1;
}
