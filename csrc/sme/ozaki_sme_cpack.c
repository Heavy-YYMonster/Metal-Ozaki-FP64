#include "ozaki_sme_cpack.h"
#include <float.h>

int sme_plane_sgemm(
    int trans_a, int trans_b,
    int M, int N, int K,
    float alpha, const float *A, int lda,
    const float *B, int ldb,
    float beta, float *C, int ldc) {
    if (M <= 0 || N <= 0) return 0;
    /* All shapes use the shared SME kernel on M5. On pre-SME devices
     * avoid allocating packed tiles for very small recursive updates. */
    if (K == 0 || alpha == 0 || ozaki_cpu_sme_neon_available() ||
        (M >= 16 && N >= 16 && K >= 16 && (uint64_t)M * N * K >= 131072)) {
        return ozaki_cpu_sme_neon_sgemm(OZAKI_CPU_COL_MAJOR, trans_a, trans_b,
                                        M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
    const size_t ar = trans_a == OZAKI_CPU_NO_TRANS ? 1 : lda;
    const size_t ac = trans_a == OZAKI_CPU_NO_TRANS ? lda : 1;
    const size_t br = trans_b == OZAKI_CPU_NO_TRANS ? 1 : ldb;
    const size_t bc = trans_b == OZAKI_CPU_NO_TRANS ? ldb : 1;
    /* Full 12x8 tiles preload C into the FMA accumulator for alpha=+/-1,
     * beta=1. Partial tiles add C after each 256-term reduction. */
    const bool folded = alpha == 1 || alpha == -1;
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < M; ++i) {
            float *out = C + (size_t)j * ldc + i;
            const bool full = i < M - M % 12 && j < N - N % 8;
            float v = beta == 0 ? 0 : *out;
            for (int p = 0; p < K; ) {
                const int end = p + min_int(K - p, 256);
                const float scale = p == 0 ? beta : 1;
                const bool preload = full && folded && scale == 1;
                float sum = preload ? v : 0;
                for (; p < end; ++p) {
                    float b = B[p * br + j * bc];
                    sum = fmaf(A[i * ar + p * ac], alpha == -1 ? -b : b, sum);
                }
                const float product = folded ? sum : alpha * sum;
                if (preload || scale == 0) v = product;
                else if (scale == 1) v += product;
                else v = full ? fmaf(v, scale, product) : scale * v + product;
            }
            *out = v;
        }
    }
    return 0;
}

/* (Cr, Ci) -= op(A) * op(B). Direct four-product updates avoid temporary
 * sum planes while the GPU is updating the rest of the matrix. */
int cgemm_sub_planar_fp32(
    int trans_a, int trans_b, bool conj_b,
    int M, int N, int K,
    const float *Ar, const float *Ai, int lda,
    const float *Br, const float *Bi, int ldb,
    float *Cr, float *Ci, int ldc) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    const float s_ii = conj_b ? -1.0f : 1.0f;
    const float s_ri = conj_b ? 1.0f : -1.0f;
    if (sme_plane_sgemm(trans_a, trans_b, M, N, K, -1.0f, Ar, lda, Br, ldb, 1.0f, Cr, ldc) != 0) return -1;
    if (sme_plane_sgemm(trans_a, trans_b, M, N, K, s_ii,  Ai, lda, Bi, ldb, 1.0f, Cr, ldc) != 0) return -1;
    if (sme_plane_sgemm(trans_a, trans_b, M, N, K, s_ri,  Ar, lda, Bi, ldb, 1.0f, Ci, ldc) != 0) return -1;
    if (sme_plane_sgemm(trans_a, trans_b, M, N, K, -1.0f, Ai, lda, Br, ldb, 1.0f, Ci, ldc) != 0) return -1;
    return 0;
}

typedef struct {
    double maximum, min_nonzero;
    bool valid;
} scan_range;

#if OZAKI_SME_HAVE_GCD_NEON
static inline bool parallel_rect(int m, int n) {
    return n >= 16 && (size_t)m * n >= 32768;
}

/* Each worker owns one record. Read the team size and records only after
 * the synchronous pool/GCD call has joined, including empty partitions. */
static scan_range reduce_scan(size_t count, size_t group, scan_range (^scan)(int, int)) {
    scan_range results[SME_ALL_TEAM_MAX], *out = results;
    __block int used = 0;
    zfp32_run_team(count, group, ^(int tid, int nt) {
        if (!tid) used = nt;
        out[tid] = scan(tid, nt);
    });
    scan_range total = {0.0, DBL_MAX, true};
    for (int t = 0; t < used; ++t) {
        if (!results[t].valid) total.valid = false;
        if (results[t].maximum > total.maximum) total.maximum = results[t].maximum;
        if (results[t].min_nonzero < total.min_nonzero) total.min_nonzero = results[t].min_nonzero;
    }
    return total;
}
#endif

/* O(1) 64-sample exponent estimate to fuse exact FP64 scan + scaled FP32 pack into 1 pass.
 * Returns false immediately if any sampled entry is non-finite. */
bool zfp32_sample_rect_exp(
    int m, int n, const ozaki_complex64_t *A, size_t lda,
    int exp_abs_lim, int *out_exp_est, bool *out_have_est) {
    double mx = 0.0;
    const int r_step = (m > 8) ? ((m - 1) / 7) : 1;
    const int c_step = (n > 8) ? ((n - 1) / 7) : 1;
    for (int ci = 0; ci < 8; ++ci) {
        const int c = (ci == 7) ? (n - 1) : (ci * c_step);
        if (c >= n) break;
        const ozaki_complex64_t *col = A + (size_t)c * lda;
        for (int ri = 0; ri < 8; ++ri) {
            const int r = (ri == 7) ? (m - 1) : (ri * r_step);
            if (r >= m) break;
            const double re = col[r].re, im = col[r].im;
            if (!isfinite(re) || !isfinite(im)) return false;
            const double cmag = fmax(fabs(re), fabs(im));
            if (cmag > mx) mx = cmag;
        }
    }
    if (mx > 0.0 && isfinite(mx)) {
        int e = 0;
        (void)frexp(mx, &e);
        if (e > exp_abs_lim) e = exp_abs_lim;
        if (e < -exp_abs_lim) e = -exp_abs_lim;
        *out_exp_est = e;
        *out_have_est = true;
    } else {
        *out_exp_est = 0;
        *out_have_est = false;
    }
    return true;
}

/* Fused 1-pass exact FP64 finiteness/range scan + power-of-2 scaled planar FP32 pack. */
static scan_range zfp32_scan_and_pack_rect_cols(
    int c0, int c1, int m, const ozaki_complex64_t *A, size_t lda,
    double scale_down, float *Pr, float *Pi, size_t pld) {
    double mx = 0.0;
    double mn = DBL_MAX;
    bool fin = true;
#if OZAKI_SME_HAVE_GCD_NEON
    const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    const float64x2_t vzero = vdupq_n_f64(0.0);
    const float64x2_t vbig  = vdupq_n_f64(DBL_MAX);
    const float64x2_t vsc   = vdupq_n_f64(scale_down);
    float64x2_t vmax = vdupq_n_f64(0.0);
    float64x2_t vmin = vbig;
    uint64x2_t bad = vdupq_n_u64(0ULL);
#endif
    for (int c = c0; c < c1; ++c) {
        const ozaki_complex64_t *col = A + (size_t)c * lda;
        float *dr = Pr + (size_t)c * pld;
        float *di = Pi + (size_t)c * pld;
        int i = 0;
#if OZAKI_SME_HAVE_GCD_NEON
        for (; i + 3 < m; i += 4) {
            const float64x2x2_t z0 = vld2q_f64((const double *)(col + i));
            const float64x2x2_t z1 = vld2q_f64((const double *)(col + i + 2));
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z0.val[0]), exp_mask), exp_mask));
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z0.val[1]), exp_mask), exp_mask));
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z1.val[0]), exp_mask), exp_mask));
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z1.val[1]), exp_mask), exp_mask));
            const float64x2_t cm0 = vmaxnmq_f64(vabsq_f64(z0.val[0]), vabsq_f64(z0.val[1]));
            const float64x2_t cm1 = vmaxnmq_f64(vabsq_f64(z1.val[0]), vabsq_f64(z1.val[1]));
            vmax = vmaxnmq_f64(vmax, vmaxnmq_f64(cm0, cm1));
            vmin = vminnmq_f64(vmin, vbslq_f64(vcgtq_f64(cm0, vzero), cm0, vbig));
            vmin = vminnmq_f64(vmin, vbslq_f64(vcgtq_f64(cm1, vzero), cm1, vbig));
            vst1q_f32(dr + i, vcombine_f32(vcvt_f32_f64(vmulq_f64(z0.val[0], vsc)),
                                           vcvt_f32_f64(vmulq_f64(z1.val[0], vsc))));
            vst1q_f32(di + i, vcombine_f32(vcvt_f32_f64(vmulq_f64(z0.val[1], vsc)),
                                           vcvt_f32_f64(vmulq_f64(z1.val[1], vsc))));
        }
#endif
        for (; i < m; ++i) {
            const double r = col[i].re, im = col[i].im;
            if (!isfinite(r) || !isfinite(im)) {
                fin = false;
            } else {
                const double cmag = fmax(fabs(r), fabs(im));
                if (cmag > mx) mx = cmag;
                if (cmag > 0.0 && cmag < mn) mn = cmag;
            }
            dr[i] = (float)(r * scale_down);
            di[i] = (float)(im * scale_down);
        }
    }
#if OZAKI_SME_HAVE_GCD_NEON
    if ((vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1)) != 0ULL) fin = false;
    const double lmx = vmaxnmvq_f64(vmax);
    const double lmn = vminnmvq_f64(vmin);
    if (lmx > mx) mx = lmx;
    if (lmn < mn) mn = lmn;
#endif
    return (scan_range){mx, mn, fin};
}

bool zfp32_scan_and_pack_rect_fp64(
    int m, int n, const ozaki_complex64_t *A, int lda,
    double scale_down, float *Pr, float *Pi, size_t pld,
    double *out_max, double *out_min_nz) {
    scan_range range;
#if OZAKI_SME_HAVE_GCD_NEON
    if (parallel_rect(m, n)) {
        range = reduce_scan(n, 16, ^scan_range(int tid, int nt) {
            const sme_range r = sme_partition(n, tid, nt);
            return zfp32_scan_and_pack_rect_cols(r.first, r.end, m, A, lda, scale_down, Pr, Pi, pld);
        });
    } else
#endif
    {
        range = zfp32_scan_and_pack_rect_cols(0, n, m, A, lda, scale_down, Pr, Pi, pld);
    }
    *out_max = range.maximum;
    *out_min_nz = range.min_nonzero;
    return range.valid;
}

static scan_range zfp32_scan_lower_stripes(
    int tid, int nthreads, int n, const ozaki_complex64_t *A, size_t lda, bool check_hpd_diag) {
    double mx = 0.0;
    double mn = DBL_MAX;
    bool ok = true;
#if OZAKI_SME_HAVE_GCD_NEON
    const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    const float64x2_t vzero = vdupq_n_f64(0.0);
    const float64x2_t vbig  = vdupq_n_f64(DBL_MAX);
    float64x2_t vmax = vdupq_n_f64(0.0);
    float64x2_t vmin = vbig;
    uint64x2_t bad = vdupq_n_u64(0ULL);
#endif
    for (int j0 = tid * 32; j0 < n && ok; j0 += nthreads * 32) {
        const int j_end = min_int(n, j0 + 32);
        for (int j = j0; j < j_end && ok; ++j) {
            const ozaki_complex64_t *col = A + (size_t)j * lda;
            const ozaki_complex64_t d = col[j];
            if (!isfinite(d.re) || !isfinite(d.im)) {
                ok = false;
                break;
            }
            if (check_hpd_diag) {
                if (!(d.re > 0.0) || d.im != 0.0) {
                    ok = false;
                    break;
                }
            } else {
                if (d.re == 0.0 && d.im == 0.0) {
                    ok = false;
                    break;
                }
            }
            const double dmag = fmax(fabs(d.re), fabs(d.im));
            if (dmag > mx) mx = dmag;
            if (dmag > 0.0 && dmag < mn) mn = dmag;

            int i = j + 1;
#if OZAKI_SME_HAVE_GCD_NEON
            for (; i + 1 < n; i += 2) {
                const float64x2x2_t z = vld2q_f64((const double *)(col + i));
                const float64x2_t ar = vabsq_f64(z.val[0]);
                const float64x2_t ai = vabsq_f64(z.val[1]);
                bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z.val[0]), exp_mask), exp_mask));
                bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z.val[1]), exp_mask), exp_mask));
                const float64x2_t cmag = vmaxnmq_f64(ar, ai);
                vmax = vmaxnmq_f64(vmax, cmag);
                const uint64x2_t nz = vcgtq_f64(cmag, vzero);
                vmin = vminnmq_f64(vmin, vbslq_f64(nz, cmag, vbig));
            }
#endif
            for (; i < n; ++i) {
                const double r = col[i].re, im = col[i].im;
                if (!isfinite(r) || !isfinite(im)) {
                    ok = false;
                    break;
                }
                const double cmag = fmax(fabs(r), fabs(im));
                if (cmag > mx) mx = cmag;
                if (cmag > 0.0 && cmag < mn) mn = cmag;
            }
        }
    }
#if OZAKI_SME_HAVE_GCD_NEON
    if ((vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1)) != 0ULL) ok = false;
    const double lmx = vmaxnmvq_f64(vmax);
    const double lmn = vminnmvq_f64(vmin);
    if (lmx > mx) mx = lmx;
    if (lmn < mn) mn = lmn;
#endif
    return (scan_range){mx, mn, ok};
}

bool zfp32_scan_lower_fp64(
    int n, const ozaki_complex64_t *A, int lda, bool check_hpd_diag,
    double *out_max, double *out_min_nz) {
    scan_range range;
#if OZAKI_SME_HAVE_GCD_NEON
    if (n >= 128) {
        range = reduce_scan(n, 32, ^scan_range(int tid, int nt) {
            return zfp32_scan_lower_stripes(tid, nt, n, A, lda, check_hpd_diag);
        });
    } else
#endif
    {
        range = zfp32_scan_lower_stripes(0, 1, n, A, lda, check_hpd_diag);
    }
    *out_max = range.maximum;
    *out_min_nz = range.min_nonzero;
    return range.valid;
}

/* The lower path clears the unused part of each planar column. It never
 * reads the strict upper triangle of the interleaved input. */
static void zfp32_pack_cols(
    int c0, int c1, int m, const ozaki_complex64_t *A, size_t lda, bool lower,
    double scale_down, float *Pr, float *Pi, size_t pld) {
#if OZAKI_SME_HAVE_GCD_NEON
    const float64x2_t vsc = vdupq_n_f64(scale_down);
#endif
    for (int c = c0; c < c1; ++c) {
        const ozaki_complex64_t *sc = A + (size_t)c * lda;
        float *dr = Pr + (size_t)c * pld;
        float *di = Pi + (size_t)c * pld;
        int i = lower ? c : 0;
        if (i > 0) {
            memset(dr, 0, (size_t)i * sizeof(float));
            memset(di, 0, (size_t)i * sizeof(float));
        }
#if OZAKI_SME_HAVE_GCD_NEON
        for (; i + 3 < m; i += 4) {
            const float64x2x2_t z0 = vld2q_f64((const double *)(sc + i));
            const float64x2x2_t z1 = vld2q_f64((const double *)(sc + i + 2));
            const float32x2_t r0 = vcvt_f32_f64(vmulq_f64(z0.val[0], vsc));
            const float32x2_t r1 = vcvt_f32_f64(vmulq_f64(z1.val[0], vsc));
            const float32x2_t i0 = vcvt_f32_f64(vmulq_f64(z0.val[1], vsc));
            const float32x2_t i1 = vcvt_f32_f64(vmulq_f64(z1.val[1], vsc));
            vst1q_f32(dr + i, vcombine_f32(r0, r1));
            vst1q_f32(di + i, vcombine_f32(i0, i1));
        }
#endif
        for (; i < m; ++i) {
            dr[i] = (float)(sc[i].re * scale_down);
            di[i] = (float)(sc[i].im * scale_down);
        }
    }
}

void zfp32_pack_rect_to_planar(
    int m, int n, const ozaki_complex64_t *A, int lda,
    double scale_down, float *Pr, float *Pi, size_t pld) {
#if OZAKI_SME_HAVE_GCD_NEON
    if (parallel_rect(m, n)) {
        zfp32_each_range(n, 16, ^(size_t first, size_t end) {
            zfp32_pack_cols(first, end, m, A, lda, false, scale_down, Pr, Pi, pld);
        });
        return;
    }
#endif
    zfp32_pack_cols(0, n, m, A, lda, false, scale_down, Pr, Pi, pld);
}

void zfp32_pack_lower_to_planar(
    int n, const ozaki_complex64_t *A, int lda, double scale_down,
    float *Lr, float *Li, size_t pld) {
    zfp32_pack_cols(0, n, n, A, lda, true, scale_down, Lr, Li, pld);
}

static bool zfp32_check_planar_cols(
    int c0, int c1, int m, const float *Pr, const float *Pi, size_t pld,
    bool lower_only, bool check_u_limit, bool check_all_limit, float lim) {
#if OZAKI_SME_HAVE_GCD_NEON
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    const float32x4_t vlim = vdupq_n_f32(lim);
    uint32x4_t bad = vdupq_n_u32(0u);
    for (int c = c0; c < c1; ++c) {
        const float *sr = Pr + (size_t)c * pld;
        const float *si = Pi + (size_t)c * pld;
        const int i_start = lower_only ? c : 0;
        const int u_end = check_u_limit ? min_int(c + 1, m) : (check_all_limit ? m : i_start);
        int i = i_start;
        if (u_end > i) {
            for (; i + 3 < u_end; i += 4) {
                const float32x4_t vr = vld1q_f32(sr + i);
                const float32x4_t vi = vld1q_f32(si + i);
                bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vr), exp_mask), exp_mask));
                bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vi), exp_mask), exp_mask));
                bad = vorrq_u32(bad, vcgtq_f32(vabsq_f32(vr), vlim));
                bad = vorrq_u32(bad, vcgtq_f32(vabsq_f32(vi), vlim));
            }
            for (; i < u_end; ++i) {
                const float r = sr[i], im = si[i];
                if (!isfinite(r) || !isfinite(im) || fabsf(r) > lim || fabsf(im) > lim) return false;
            }
        }
        for (; i + 3 < m; i += 4) {
            const float32x4_t vr = vld1q_f32(sr + i);
            const float32x4_t vi = vld1q_f32(si + i);
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vr), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vi), exp_mask), exp_mask));
        }
        for (; i < m; ++i) {
            if (!isfinite(sr[i]) || !isfinite(si[i])) return false;
        }
    }
    return vmaxvq_u32(bad) == 0u;
#else
    for (int c = c0; c < c1; ++c) {
        const float *sr = Pr + (size_t)c * pld;
        const float *si = Pi + (size_t)c * pld;
        const int i_start = lower_only ? c : 0;
        const int u_end = check_u_limit ? min_int(c + 1, m) : (check_all_limit ? m : i_start);
        for (int i = i_start; i < m; ++i) {
            const float r = sr[i], im = si[i];
            if (!isfinite(r) || !isfinite(im)) return false;
            if (i < u_end && (fabsf(r) > lim || fabsf(im) > lim)) return false;
        }
    }
    return true;
#endif
}

bool zfp32_check_planar(
    int m, int n, const float *Pr, const float *Pi, size_t pld,
    bool lower_only, bool check_u_limit, bool check_all_limit, float lim) {
#if OZAKI_SME_HAVE_GCD_NEON
    if (parallel_rect(m, n)) {
        bool failed[SME_ALL_TEAM_MAX] = {false};
        bool *bad = failed;
        zfp32_run_team(n, 16, ^(int tid, int nt) {
            const sme_range r = sme_partition(n, tid, nt);
            bad[tid] = !zfp32_check_planar_cols(
                r.first, r.end, m, Pr, Pi, pld, lower_only, check_u_limit, check_all_limit, lim);
        });
        for (int t = 0; t < SME_ALL_TEAM_MAX; ++t) {
            if (failed[t]) return false;
        }
        return true;
    }
#endif
    return zfp32_check_planar_cols(
        0, n, m, Pr, Pi, pld, lower_only, check_u_limit, check_all_limit, lim);
}

static void zfp32_unpack_cols(
    int c0, int c1, int m, const float *Pr, const float *Pi, size_t pld,
    double scale_up, bool is_lu_split, bool lower_only,
    ozaki_complex64_t *A, size_t lda) {
#if OZAKI_SME_HAVE_GCD_NEON
    const float64x2_t vsc = vdupq_n_f64(scale_up);
#endif
    for (int c = c0; c < c1; ++c) {
        const float *sr = Pr + (size_t)c * pld;
        const float *si = Pi + (size_t)c * pld;
        ozaki_complex64_t *dc = A + (size_t)c * lda;
        /* Cholesky writes a real diagonal and leaves the upper triangle
         * untouched. LU rescales U and widens the unit-lower multipliers. */
        const int scaled_end = is_lu_split ? min_int(c + 1, m) : m;
        int i = 0;
        if (lower_only && !is_lu_split) {
            if (c >= m) continue;
            dc[c].re = (double)sr[c] * scale_up;
            dc[c].im = 0.0;
            i = c + 1;
        }
#if OZAKI_SME_HAVE_GCD_NEON
        for (; i + 1 < scaled_end; i += 2) {
            float64x2x2_t z;
            z.val[0] = vmulq_f64(vcvt_f64_f32(vld1_f32(sr + i)), vsc);
            z.val[1] = vmulq_f64(vcvt_f64_f32(vld1_f32(si + i)), vsc);
            vst2q_f64((double *)(dc + i), z);
        }
#endif
        for (; i < scaled_end; ++i) {
            dc[i].re = (double)sr[i] * scale_up;
            dc[i].im = (double)si[i] * scale_up;
        }
        if (!is_lu_split) continue;
#if OZAKI_SME_HAVE_GCD_NEON
        for (; i + 1 < m; i += 2) {
            float64x2x2_t z;
            z.val[0] = vcvt_f64_f32(vld1_f32(sr + i));
            z.val[1] = vcvt_f64_f32(vld1_f32(si + i));
            vst2q_f64((double *)(dc + i), z);
        }
#endif
        for (; i < m; ++i) {
            dc[i].re = (double)sr[i];
            dc[i].im = (double)si[i];
        }
    }
}

void zfp32_unpack_planar_to_fp64(
    int m, int n, const float *Pr, const float *Pi, size_t pld,
    double scale_up, bool is_lu_split, bool lower_only,
    ozaki_complex64_t *A, int lda) {
#if OZAKI_SME_HAVE_GCD_NEON
    if (parallel_rect(m, n)) {
        zfp32_each_range(n, 16, ^(size_t first, size_t end) {
            zfp32_unpack_cols(first, end, m, Pr, Pi, pld, scale_up, is_lu_split, lower_only, A, lda);
        });
        return;
    }
#endif
    zfp32_unpack_cols(0, n, m, Pr, Pi, pld, scale_up, is_lu_split, lower_only, A, lda);
}
