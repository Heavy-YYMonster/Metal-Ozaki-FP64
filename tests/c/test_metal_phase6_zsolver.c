#include "ozaki_zsolver.h"
#include "../../csrc/metal/ozaki_metal_internal.h"
#include "../../csrc/ozaki_cpu_threads.h"

#include <dispatch/dispatch.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

#pragma STDC FP_CONTRACT OFF

static double now_ms_z(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

extern int ozaki_cpu_sme_neon_sgemm(
    int order, int trans_a, int trans_b, int m, int n, int k,
    float alpha, const float *a, int lda,
    const float *b, int ldb, float beta, float *c, int ldc);
extern int ozaki_sme_neon_zsolver_fp32_sgemm_for_test(
    int trans_a, int trans_b, int M, int N, int K,
    float alpha, const float *A, int lda,
    const float *B, int ldb,
    float beta, float *C, int ldc);
extern int ozaki_sme_neon_zgetrf_panel_fp32_guarded(
    int m, int n, ozaki_complex64_t *A, int lda, int *ipiv);
extern int ozaki_sme_neon_zpotrf_lower_fp32_guarded(
    int n, ozaki_complex64_t *A, int lda);
extern int ozaki_sme_neon_zherk_lower_fp32_guarded(
    int n, int k, double alpha, const ozaki_complex64_t *A, int lda,
    double beta, ozaki_complex64_t *C, int ldc);
extern int ozaki_sme_neon_ztrsm_right_lower_conjtrans_fp32_guarded(
    int m, int n, const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *B, int ldb);
extern int ozaki_sme_neon_zgemm_sub_fp32_guarded(
    int conj_b, int M, int N, int K,
    const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t *C, int ldc);
extern void ozaki_zsolver_fp32_stats_for_test(
    uint64_t *lu_att, uint64_t *lu_acc, uint64_t *lu_rej,
    uint64_t *chol_att, uint64_t *chol_acc, uint64_t *chol_rej,
    int reset);

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                    \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,       \
                    ##__VA_ARGS__);                                              \
            g_failures++;                                                        \
            return;                                                              \
        }                                                                        \
    } while (0)

static inline double z_cabs(ozaki_complex64_t z) {
    return hypot(z.re, z.im);
}

static inline ozaki_complex64_t z_sub(ozaki_complex64_t a, ozaki_complex64_t b) {
    return (ozaki_complex64_t){a.re - b.re, a.im - b.im};
}

static inline ozaki_complex64_t z_conj(ozaki_complex64_t a) {
    return (ozaki_complex64_t){a.re, -a.im};
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline double u64_to_unit_signed(uint64_t x) {
    /* Uniform in [-1, 1) with 53-bit mantissa */
    return ((double)(x >> 11) * 0x1.0p-52) - 1.0;
}

static inline ozaki_complex64_t gen_general_entry(int i, int j, uint64_t seed, double im_scale) {
    const uint64_t key = seed ^ ((uint64_t)(uint32_t)i * 0x9e3779b185ebca87ULL)
                              ^ ((uint64_t)(uint32_t)j * 0xc2b2ae3d27d4eb4fULL);
    const double re = u64_to_unit_signed(splitmix64(key));
    const double im = u64_to_unit_signed(splitmix64(key ^ 0x517cc1b727220a95ULL)) * im_scale;
    return (ozaki_complex64_t){re, im};
}

/* Deterministic Hermitian Positive-Definite matrix entry:
 *   A(i,j) = conj(A(j,i)), diag(A) = (double)n * 1.5 + 1.0 + 0i (strongly HPD). */
static inline ozaki_complex64_t gen_hpd_entry(int n, int i, int j, uint64_t seed, double im_scale) {
    if (i == j) {
        const uint64_t k = seed ^ ((uint64_t)(uint32_t)i * 0x2545f4914f6cdd1dULL);
        const double jitter = 0.5 * (u64_to_unit_signed(splitmix64(k)) + 1.0);
        return (ozaki_complex64_t){(double)n * 1.5 + 1.0 + jitter, 0.0};
    }
    const int lo = (i < j) ? i : j;
    const int hi = (i < j) ? j : i;
    ozaki_complex64_t v = gen_general_entry(hi, lo, seed, im_scale);
    /* Scale off-diagonal so matrix is well-conditioned across all N */
    const double s = 0.5;
    v.re *= s;
    v.im *= s;
    return (i > j) ? v : z_conj(v);
}

static ozaki_complex64_t *alloc_aligned_z(size_t elems) {
    if (elems == 0) elems = 1;
    void *ptr = NULL;
    const size_t bytes = elems * sizeof(ozaki_complex64_t);
    const size_t padded = ((bytes + 16383u) / 16384u) * 16384u;
    if (posix_memalign(&ptr, 16384u, padded) != 0) return NULL;
    return (ozaki_complex64_t *)ptr;
}

static void fill_hpd_colmajor(
    int n, ozaki_complex64_t *A, int lda, uint64_t seed, double im_scale) {
    const size_t ld_sz = (size_t)lda;
    dispatch_apply((size_t)n, DISPATCH_APPLY_AUTO, ^(size_t j) {
        ozaki_complex64_t *col = A + j * ld_sz;
        for (int i = 0; i < n; ++i) {
            col[i] = gen_hpd_entry(n, i, (int)j, seed, im_scale);
        }
    });
}

static void fill_general_colmajor(
    int m, int n, ozaki_complex64_t *A, int lda, uint64_t seed, double im_scale) {
    const size_t ld_sz = (size_t)lda;
    dispatch_apply((size_t)n, DISPATCH_APPLY_AUTO, ^(size_t j) {
        ozaki_complex64_t *col = A + j * ld_sz;
        for (int i = 0; i < m; ++i) {
            ozaki_complex64_t v = gen_general_entry(i, (int)j, seed, im_scale);
            if (i == (int)j) v.re += 2.0; /* well-conditioned nonsingular */
            col[i] = v;
        }
    });
}

/* Compute exact HPL backward error for A * X = B using deterministic generator
 * (zero extra N^2 memory — works seamlessly up to N = 16384!). */
static double compute_hpl_backward_error_gen(
    bool is_hpd, int n, int nrhs,
    const ozaki_complex64_t *X, int ldx,
    const ozaki_complex64_t *B_orig, int ldb,
    uint64_t seed, double im_scale) {
    const size_t ldx_sz = (size_t)ldx;
    const size_t ldb_sz = (size_t)ldb;
    const double eps = DBL_EPSILON;

    double *row_a_inf = (double *)calloc((size_t)n, sizeof(double));
    double *res_inf_r = (double *)calloc((size_t)nrhs, sizeof(double));
    double *x_inf_r = (double *)calloc((size_t)nrhs, sizeof(double));
    double *b_inf_r = (double *)calloc((size_t)nrhs, sizeof(double));
    if (!row_a_inf || !res_inf_r || !x_inf_r || !b_inf_r) {
        free(row_a_inf); free(res_inf_r); free(x_inf_r); free(b_inf_r);
        return INFINITY;
    }

    for (int r = 0; r < nrhs; ++r) {
        double xm = 0.0, bm = 0.0;
        for (int i = 0; i < n; ++i) {
            const double xv = z_cabs(X[(size_t)r * ldx_sz + (size_t)i]);
            const double bv = z_cabs(B_orig[(size_t)r * ldb_sz + (size_t)i]);
            if (xv > xm) xm = xv;
            if (bv > bm) bm = bv;
        }
        x_inf_r[r] = xm;
        b_inf_r[r] = bm;
    }

    const int chunk = 32;
    const size_t nchunks = (size_t)((n + chunk - 1) / chunk);
    double *chunk_res = (double *)calloc(nchunks * (size_t)nrhs, sizeof(double));
    if (!chunk_res) {
        free(row_a_inf); free(res_inf_r); free(x_inf_r); free(b_inf_r);
        return INFINITY;
    }

    dispatch_apply(nchunks, DISPATCH_APPLY_AUTO, ^(size_t ch) {
        const int i0 = (int)(ch * (size_t)chunk);
        const int i1 = (i0 + chunk < n) ? (i0 + chunk) : n;
        for (int i = i0; i < i1; ++i) {
            double rsum_a = 0.0;
            for (int r = 0; r < nrhs; ++r) {
                /* Neumaier compensated summation eliminates O(sqrt(n)) verifier rounding noise
                 * (especially when diagonal >> off-diagonal in HPD matrices) so we measure the
                 * true residual ||A*x - b||_inf! */
                double sr = 0.0, cr = 0.0, si = 0.0, ci = 0.0;
                const ozaki_complex64_t *xr = X + (size_t)r * ldx_sz;
                for (int j = 0; j < n; ++j) {
                    ozaki_complex64_t aij;
                    if (is_hpd) {
                        aij = gen_hpd_entry(n, i, j, seed, im_scale);
                    } else {
                        aij = gen_general_entry(i, j, seed, im_scale);
                        if (i == j) aij.re += 2.0;
                    }
                    if (r == 0) rsum_a += z_cabs(aij);
                    const ozaki_complex64_t xj = xr[j];
                    const double pr = aij.re * xj.re - aij.im * xj.im;
                    const double pi = aij.re * xj.im + aij.im * xj.re;
                    double tr = sr + pr;
                    cr += (fabs(sr) >= fabs(pr)) ? ((sr - tr) + pr) : ((pr - tr) + sr);
                    sr = tr;
                    double ti = si + pi;
                    ci += (fabs(si) >= fabs(pi)) ? ((si - ti) + pi) : ((pi - ti) + si);
                    si = ti;
                }
                const ozaki_complex64_t bi = B_orig[(size_t)r * ldb_sz + (size_t)i];
                const double err = hypot((sr - bi.re) + cr, (si - bi.im) + ci);
                if (err > chunk_res[ch * (size_t)nrhs + (size_t)r]) {
                    chunk_res[ch * (size_t)nrhs + (size_t)r] = err;
                }
            }
            row_a_inf[i] = rsum_a;
        }
    });

    double a_inf = 0.0;
    for (int i = 0; i < n; ++i) {
        if (row_a_inf[i] > a_inf) a_inf = row_a_inf[i];
    }
    double max_hpl = 0.0;
    for (int r = 0; r < nrhs; ++r) {
        double rm = 0.0;
        for (size_t ch = 0; ch < nchunks; ++ch) {
            const double v = chunk_res[ch * (size_t)nrhs + (size_t)r];
            if (v > rm) rm = v;
        }
        const double denom = (double)n * (a_inf * x_inf_r[r] + b_inf_r[r]) * eps;
        const double hpl = (denom > 0.0) ? (rm / denom) : (rm == 0.0 ? 0.0 : INFINITY);
        if (hpl > max_hpl) max_hpl = hpl;
    }

    free(chunk_res);
    free(row_a_inf);
    free(res_inf_r);
    free(x_inf_r);
    free(b_inf_r);
    return max_hpl;
}

/* Compute exact factorization residual ||A - L * L^H||_inf / (n * ||A||_inf * eps). */
static double compute_zpotrf_factor_err(
    int n, const ozaki_complex64_t *A_orig, int lda_orig,
    const ozaki_complex64_t *L, int ldl) {
    double a_inf = 0.0, diff_inf = 0.0;
    for (int i = 0; i < n; ++i) {
        double ra = 0.0, rd = 0.0;
        for (int j = 0; j < n; ++j) {
            const ozaki_complex64_t aij = A_orig[(size_t)j * (size_t)lda_orig + (size_t)i];
            ra += z_cabs(aij);
            double sr = 0.0, si = 0.0;
            const int kmax = (i < j) ? i : j;
            for (int k = 0; k <= kmax; ++k) {
                const ozaki_complex64_t lik = L[(size_t)k * (size_t)ldl + (size_t)i];
                const ozaki_complex64_t ljk = L[(size_t)k * (size_t)ldl + (size_t)j];
                sr += lik.re * ljk.re + lik.im * ljk.im;
                si += lik.im * ljk.re - lik.re * ljk.im;
            }
            rd += hypot(aij.re - sr, aij.im - si);
        }
        if (ra > a_inf) a_inf = ra;
        if (rd > diff_inf) diff_inf = rd;
    }
    const double denom = (double)n * a_inf * DBL_EPSILON;
    return (denom > 0.0) ? (diff_inf / denom) : 0.0;
}

/* Compute exact factorization residual ||P * A - L * U||_inf / (max(m,n) * ||A||_inf * eps)
 * for general rectangular m x n LU. */
static double compute_zgetrf_factor_err(
    int m, int n, const ozaki_complex64_t *A_orig, int lda_orig,
    const ozaki_complex64_t *LU, int ldlu, const int *ipiv) {
    const int k_min = (m < n) ? m : n;
    ozaki_complex64_t *PA = (ozaki_complex64_t *)malloc((size_t)m * (size_t)n * sizeof(ozaki_complex64_t));
    if (!PA) return INFINITY;
    for (int j = 0; j < n; ++j) {
        memcpy(PA + (size_t)j * (size_t)m, A_orig + (size_t)j * (size_t)lda_orig,
               (size_t)m * sizeof(ozaki_complex64_t));
    }
    if (ozaki_sme_neon_zlaswp(n, PA, m, 0, k_min, ipiv) != 0) {
        free(PA);
        return INFINITY;
    }

    double a_inf = 0.0, diff_inf = 0.0;
    for (int i = 0; i < m; ++i) {
        double ra = 0.0, rd = 0.0;
        for (int j = 0; j < n; ++j) {
            const ozaki_complex64_t paij = PA[(size_t)j * (size_t)m + (size_t)i];
            ra += z_cabs(paij);
            double sr = 0.0, si = 0.0;
            int kmax = (i < j) ? i : j;
            if (kmax >= k_min) kmax = k_min - 1;
            for (int k = 0; k <= kmax; ++k) {
                const ozaki_complex64_t lik = (i == k)
                    ? (ozaki_complex64_t){1.0, 0.0}
                    : LU[(size_t)k * (size_t)ldlu + (size_t)i];
                const ozaki_complex64_t ukj = LU[(size_t)j * (size_t)ldlu + (size_t)k];
                sr += lik.re * ukj.re - lik.im * ukj.im;
                si += lik.re * ukj.im + lik.im * ukj.re;
            }
            rd += hypot(paij.re - sr, paij.im - si);
        }
        if (ra > a_inf) a_inf = ra;
        if (rd > diff_inf) diff_inf = rd;
    }
    free(PA);
    const int mn = (m > n) ? m : n;
    const double denom = (double)mn * a_inf * DBL_EPSILON;
    return (denom > 0.0) ? (diff_inf / denom) : 0.0;
}

static void make_rhs(int n, int nrhs, ozaki_complex64_t *B, int ldb, uint64_t seed) {
    for (int r = 0; r < nrhs; ++r) {
        for (int i = 0; i < n; ++i) {
            B[(size_t)r * (size_t)ldb + (size_t)i] = gen_general_entry(i, r, seed, 1.0);
        }
    }
}

/* ============================================================================
 * Unit Tests
 * ============================================================================ */

static void test_sme_neon_zgemm_and_herk(void) {
    printf("[TEST] SME/NEON complex ZGEMM (3M & 4M) and ZHERK primitives...\n");
    const int M = 97, N = 83, K = 79;
    ozaki_complex64_t *A = alloc_aligned_z((size_t)M * (size_t)K);
    ozaki_complex64_t *B = alloc_aligned_z((size_t)K * (size_t)N);
    ozaki_complex64_t *C1 = alloc_aligned_z((size_t)M * (size_t)N);
    ozaki_complex64_t *C2 = alloc_aligned_z((size_t)M * (size_t)N);
    CHECK(A && B && C1 && C2, "alloc failed");

    const int orders[2] = {OZAKI_COL_MAJOR, OZAKI_ROW_MAJOR};
    const int trans[3]  = {OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_CONJ_TRANS};
    for (int oi = 0; oi < 2; ++oi) {
        for (int tai = 0; tai < 3; ++tai) {
            for (int tbi = 0; tbi < 3; ++tbi) {
                const int ord = orders[oi];
                const int ta = trans[tai];
                const int tb = trans[tbi];
                const int lda = (ord == OZAKI_ROW_MAJOR)
                    ? ((ta == OZAKI_NO_TRANS) ? K : M)
                    : ((ta == OZAKI_NO_TRANS) ? M : K);
                const int ldb = (ord == OZAKI_ROW_MAJOR)
                    ? ((tb == OZAKI_NO_TRANS) ? N : K)
                    : ((tb == OZAKI_NO_TRANS) ? K : N);
                const int ldc = (ord == OZAKI_ROW_MAJOR) ? N : M;
                const double im_scale = ((tai + tbi) % 2 == 0) ? 1.0 : 1e-8;
                fill_general_colmajor(M, K, A, M, 1001ULL + (uint64_t)(oi * 9 + tai * 3 + tbi), im_scale);
                fill_general_colmajor(K, N, B, K, 2002ULL + (uint64_t)(oi * 9 + tai * 3 + tbi), im_scale);
                fill_general_colmajor(M, N, C1, M, 3003ULL + (uint64_t)(oi * 9 + tai * 3 + tbi), 1.0);
                memcpy(C2, C1, (size_t)M * (size_t)N * sizeof(ozaki_complex64_t));

                const ozaki_complex64_t alpha = {0.75, -0.25};
                const ozaki_complex64_t beta  = {-0.5, 0.125};
                CHECK(ozaki_sme_neon_zgemm(ord, ta, tb, M, N, K,
                                           alpha, A, lda, B, ldb, beta, C1, ldc) == 0,
                      "ozaki_sme_neon_zgemm failed ord=%d ta=%d tb=%d", ord, ta, tb);
                CHECK(ozaki_cpu_neon_zgemm(ord, ta, tb, M, N, K,
                                           alpha, A, lda, B, ldb, beta, C2, ldc) == 0,
                      "ozaki_cpu_neon_zgemm failed ord=%d ta=%d tb=%d", ord, ta, tb);

                double max_diff = 0.0, max_ref = 0.0;
                for (int i = 0; i < M * N; ++i) {
                    const double d = z_cabs(z_sub(C1[i], C2[i]));
                    const double r = z_cabs(C2[i]);
                    if (d > max_diff) max_diff = d;
                    if (r > max_ref) max_ref = r;
                }
                const double rel = max_diff / (max_ref * DBL_EPSILON * (double)K);
                CHECK(rel < 10.0, "zgemm ord=%d ta=%d tb=%d rel=%g too large", ord, ta, tb, rel);
            }
        }
    }

    /* ZHERK upper-triangle preservation + beta=0 NaN-poisoned C safety */
    const int nh = 131, kh = 73;
    ozaki_complex64_t *AH = alloc_aligned_z((size_t)nh * (size_t)kh);
    ozaki_complex64_t *CH = alloc_aligned_z((size_t)nh * (size_t)nh);
    ozaki_complex64_t *CH_ref = alloc_aligned_z((size_t)nh * (size_t)nh);
    CHECK(AH && CH && CH_ref, "alloc failed");
    fill_general_colmajor(nh, kh, AH, nh, 4004ULL, 1.0);
    for (int j = 0; j < nh; ++j) {
        for (int i = 0; i < nh; ++i) {
            CH[(size_t)j * (size_t)nh + (size_t)i] = (ozaki_complex64_t){NAN, -INFINITY};
        }
    }
    memcpy(CH_ref, CH, (size_t)nh * (size_t)nh * sizeof(ozaki_complex64_t));
    CHECK(ozaki_sme_neon_zherk_lower(nh, kh, -1.5, AH, nh, 0.0, CH, nh) == 0,
          "zherk_lower beta=0 failed");
    for (int j = 0; j < nh; ++j) {
        for (int i = 0; i < j; ++i) {
            CHECK(memcmp(&CH[(size_t)j * (size_t)nh + (size_t)i],
                         &CH_ref[(size_t)j * (size_t)nh + (size_t)i],
                         sizeof(ozaki_complex64_t)) == 0,
                  "zherk_lower modified strict upper (%d,%d)", i, j);
        }
        CHECK(CH[(size_t)j * (size_t)nh + (size_t)j].im == 0.0 &&
              isfinite(CH[(size_t)j * (size_t)nh + (size_t)j].re),
              "zherk_lower diagonal invalid at %d", j);
    }

    free(AH); free(CH); free(CH_ref);
    free(A); free(B); free(C1); free(C2);
    printf("  PASS\n");
}

static void test_sme_neon_planar_trsm_and_tall_panel(void) {
    printf("[TEST] Planar recursive ZTRSM (left-unit & right-conjtrans, 3M/4M, NaN-upper) + tall ZGETRF panel...\n");
    const double im_scales[4] = {1.0, 1e-6, 0.0, 1e6};
    /* 1. Left Lower Unit TRSM (m=192 > 64, n=200 >= 64 -> planar recursive path!) */
    for (int si = 0; si < 4; ++si) {
        const int m = 192, n = 200, ldl = 205, ldb = 207;
        ozaki_complex64_t *L = alloc_aligned_z((size_t)ldl * (size_t)m);
        ozaki_complex64_t *B = alloc_aligned_z((size_t)ldb * (size_t)n);
        ozaki_complex64_t *B0 = alloc_aligned_z((size_t)ldb * (size_t)n);
        CHECK(L && B && B0, "alloc failed");
        for (int j = 0; j < m; ++j) {
            for (int i = 0; i < m; ++i) {
                if (i <= j) {
                    /* Poison unreferenced diagonal and strict upper triangle with NaN! */
                    L[(size_t)j * (size_t)ldl + (size_t)i] = (ozaki_complex64_t){NAN, -INFINITY};
                } else {
                    ozaki_complex64_t v = gen_general_entry(i, j, 0x101ULL + (uint64_t)si, 1.0);
                    v.re *= (si == 3 ? 0.0 : (0.15 / sqrt((double)m)));
                    v.im *= (si == 3 ? (0.15 / sqrt((double)m)) : (im_scales[si] * 0.15 / sqrt((double)m)));
                    L[(size_t)j * (size_t)ldl + (size_t)i] = v;
                }
            }
        }
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                ozaki_complex64_t v = gen_general_entry(i, j, 0x202ULL + (uint64_t)si, 1.0);
                if (si == 2) v.im = 0.0;
                else if (si == 3) v.re = 0.0;
                else v.im *= im_scales[si];
                B[(size_t)j * (size_t)ldb + (size_t)i] = v;
                B0[(size_t)j * (size_t)ldb + (size_t)i] = v;
            }
        }
        CHECK(ozaki_sme_neon_ztrsm_left_lower_unit(m, n, L, ldl, B, ldb) == 0,
              "planar ztrsm_left_lower_unit failed si=%d", si);
        double max_err = 0.0, max_b = 0.0;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                double sr = B[(size_t)j * (size_t)ldb + (size_t)i].re;
                double si_acc = B[(size_t)j * (size_t)ldb + (size_t)i].im;
                for (int k = 0; k < i; ++k) {
                    const ozaki_complex64_t lik = L[(size_t)k * (size_t)ldl + (size_t)i];
                    const ozaki_complex64_t xkj = B[(size_t)j * (size_t)ldb + (size_t)k];
                    sr += lik.re * xkj.re - lik.im * xkj.im;
                    si_acc += lik.re * xkj.im + lik.im * xkj.re;
                }
                const ozaki_complex64_t b0 = B0[(size_t)j * (size_t)ldb + (size_t)i];
                const double err = hypot(sr - b0.re, si_acc - b0.im);
                if (err > max_err) max_err = err;
                const double bv = z_cabs(b0);
                if (bv > max_b) max_b = bv;
            }
        }
        CHECK(isfinite(max_err) && max_err <= 1e-12 * max_b * (double)m,
              "planar ztrsm_left_lower_unit residual too large si=%d: %.3e", si, max_err);
        free(L); free(B); free(B0);
    }

    /* 2. Right Lower ConjTrans TRSM (m=200 >= 64, n=192 > 64 -> planar recursive path!) */
    for (int si = 0; si < 4; ++si) {
        const int m = 200, n = 192, ldl = 205, ldb = 209;
        ozaki_complex64_t *L = alloc_aligned_z((size_t)ldl * (size_t)n);
        ozaki_complex64_t *B = alloc_aligned_z((size_t)ldb * (size_t)n);
        ozaki_complex64_t *B0 = alloc_aligned_z((size_t)ldb * (size_t)n);
        CHECK(L && B && B0, "alloc failed");
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                if (i < j) {
                    /* Poison unreferenced strict upper triangle with NaN! */
                    L[(size_t)j * (size_t)ldl + (size_t)i] = (ozaki_complex64_t){NAN, INFINITY};
                } else if (i == j) {
                    L[(size_t)j * (size_t)ldl + (size_t)i] = (si == 3)
                        ? (ozaki_complex64_t){2.5, -1.25}
                        : (ozaki_complex64_t){2.5 + 0.01 * (double)(i % 7), 0.0};
                } else {
                    ozaki_complex64_t v = gen_general_entry(i, j, 0x303ULL + (uint64_t)si, 1.0);
                    v.re *= (si == 3 ? 0.0 : (0.15 / sqrt((double)n)));
                    v.im *= (si == 3 ? (0.15 / sqrt((double)n)) : (im_scales[si] * 0.15 / sqrt((double)n)));
                    L[(size_t)j * (size_t)ldl + (size_t)i] = v;
                }
            }
        }
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                ozaki_complex64_t v = gen_general_entry(i, j, 0x404ULL + (uint64_t)si, 1.0);
                if (si == 2) v.im = 0.0;
                else if (si == 3) v.re = 0.0;
                else v.im *= im_scales[si];
                B[(size_t)j * (size_t)ldb + (size_t)i] = v;
                B0[(size_t)j * (size_t)ldb + (size_t)i] = v;
            }
        }
        CHECK(ozaki_sme_neon_ztrsm_right_lower_conjtrans(m, n, L, ldl, B, ldb) == 0,
              "planar ztrsm_right_lower_conjtrans failed si=%d", si);
        double max_err = 0.0, max_b = 0.0;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                double sr = 0.0, si_acc = 0.0;
                for (int k = 0; k <= j; ++k) {
                    const ozaki_complex64_t xik = B[(size_t)k * (size_t)ldb + (size_t)i];
                    const ozaki_complex64_t ljk = L[(size_t)k * (size_t)ldl + (size_t)j];
                    /* xik * conj(ljk) */
                    sr += xik.re * ljk.re + xik.im * ljk.im;
                    si_acc += xik.im * ljk.re - xik.re * ljk.im;
                }
                const ozaki_complex64_t b0 = B0[(size_t)j * (size_t)ldb + (size_t)i];
                const double err = hypot(sr - b0.re, si_acc - b0.im);
                if (err > max_err) max_err = err;
                const double bv = z_cabs(b0);
                if (bv > max_b) max_b = bv;
            }
        }
        CHECK(isfinite(max_err) && max_err <= 1e-12 * max_b * (double)n,
              "planar ztrsm_right_lower_conjtrans residual too large si=%d: %.3e", si, max_err);
        free(L); free(B); free(B0);
    }

    /* 3. Tall Panel ZGETRF (m=1088 >= 1024, n=96 > 32 -> single-pack + 6-core barrier team!) */
    {
        const int m = 1088, n = 96, lda = 1088;
        ozaki_complex64_t *A = alloc_aligned_z((size_t)lda * (size_t)n);
        ozaki_complex64_t *A0 = alloc_aligned_z((size_t)lda * (size_t)n);
        int *ipiv = (int *)malloc((size_t)n * sizeof(int));
        CHECK(A && A0 && ipiv, "alloc failed");
        fill_general_colmajor(m, n, A, lda, 0x7777ULL, 1.0);
        memcpy(A0, A, (size_t)lda * (size_t)n * sizeof(ozaki_complex64_t));
        const int info = ozaki_sme_neon_zgetrf_panel(m, n, A, lda, ipiv);
        CHECK(info == 0, "tall zgetrf_panel failed info=%d", info);
        const double ferr = compute_zgetrf_factor_err(m, n, A0, lda, A, lda, ipiv);
        CHECK(isfinite(ferr) && ferr < 2.0, "tall zgetrf_panel ferr=%.4f too high", ferr);

        /* Singular column inside tall panel (col 37 zeroed -> exact info == 38) */
        memcpy(A, A0, (size_t)lda * (size_t)n * sizeof(ozaki_complex64_t));
        memset(A + (size_t)37 * (size_t)lda, 0, (size_t)m * sizeof(ozaki_complex64_t));
        const int sinfo = ozaki_sme_neon_zgetrf_panel(m, n, A, lda, ipiv);
        CHECK(sinfo == 38, "tall zgetrf_panel singular expected info=38 got %d", sinfo);
        free(A); free(A0); free(ipiv);
    }
    printf("  PASS\n");
}

static void test_zpotrf_case(
    ozaki_metal_ctx_t *ctx, int n, int lda, int nrhs,
    int s, int lookahead, int gpu_min, double im_scale, bool check_factor,
    bool expect_4m_fb) {
    ozaki_complex64_t *A = alloc_aligned_z((size_t)lda * (size_t)n);
    ozaki_complex64_t *A_orig = check_factor ? alloc_aligned_z((size_t)lda * (size_t)n) : NULL;
    ozaki_complex64_t *A_upper = alloc_aligned_z((size_t)lda * (size_t)n);
    ozaki_complex64_t *B = alloc_aligned_z((size_t)n * (size_t)nrhs);
    ozaki_complex64_t *B_orig = alloc_aligned_z((size_t)n * (size_t)nrhs);
    CHECK(A && A_upper && B && B_orig && (!check_factor || A_orig), "alloc failed for n=%d", n);

    const uint64_t seed = 0x123456789abcdef0ULL ^ (uint64_t)n ^ ((uint64_t)s << 16);
    fill_hpd_colmajor(n, A, lda, seed, im_scale);
    if (A_orig) memcpy(A_orig, A, (size_t)lda * (size_t)n * sizeof(ozaki_complex64_t));

    /* Poison strict upper triangle with distinct patterns (incl. NaN) to prove bit-exact preservation */
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < j; ++i) {
            const uint64_t pat = splitmix64(((uint64_t)j << 20) | (uint64_t)i);
            ozaki_complex64_t poison;
            if ((i + j) % 5 == 0) {
                poison = (ozaki_complex64_t){NAN, -0.0};
            } else {
                poison = (ozaki_complex64_t){(double)(int64_t)pat, -1e200};
            }
            A[(size_t)j * (size_t)lda + (size_t)i] = poison;
        }
    }
    memcpy(A_upper, A, (size_t)lda * (size_t)n * sizeof(ozaki_complex64_t));

    make_rhs(n, nrhs, B, n, seed ^ 0x55aa55aaULL);
    memcpy(B_orig, B, (size_t)n * (size_t)nrhs * sizeof(ozaki_complex64_t));

    ozaki_zsolver_options_t opt;
    ozaki_zsolver_options_init(&opt);
    opt.s = s;
    opt.nb = (n >= 1024) ? 256 : ((n >= 512) ? 128 : 64);
    opt.her_leaf = (n >= 1024) ? 256 : 64;
    opt.lookahead = lookahead;
    opt.gpu_min_trailing = gpu_min;
    opt.trailing_backend = OZAKI_BACKEND_METAL;

    int info = -999;
    ozaki_zsolver_profile_t prof;
    const int rc = ozaki_metal_zpotrf(ctx, n, A, lda, &opt, &info, &prof);
    CHECK(rc == 0 && info == 0, "zpotrf n=%d lda=%d s=%d la=%d failed rc=%d info=%d",
          n, lda, s, lookahead, rc, info);
    if (expect_4m_fb) {
        CHECK(prof.fell_back_4m_calls > 0, "expected 4M imbalance fallback at n=%d (gpu_calls=%d)",
              n, prof.trailing_gpu_calls);
    }

    /* Strict upper triangle bit-for-bit preservation + real positive L diagonal */
    for (int j = 0; j < n; ++j) {
        const ozaki_complex64_t d = A[(size_t)j * (size_t)lda + (size_t)j];
        CHECK(d.re > 0.0 && isfinite(d.re) && d.im == 0.0,
              "L(%d,%d) diag not real positive: (%.6g, %.6g)", j, j, d.re, d.im);
        for (int i = 0; i < j; ++i) {
            CHECK(memcmp(&A[(size_t)j * (size_t)lda + (size_t)i],
                         &A_upper[(size_t)j * (size_t)lda + (size_t)i],
                         sizeof(ozaki_complex64_t)) == 0,
                  "zpotrf corrupted strict upper (%d,%d) at n=%d", i, j, n);
        }
    }

    double ferr = -1.0;
    if (check_factor) {
        ferr = compute_zpotrf_factor_err(n, A_orig, lda, A, lda);
        const double ferr_lim = (n >= 512) ? 0.01 : ((n >= 64) ? 0.05 : 0.25);
        CHECK(ferr <= ferr_lim, "zpotrf n=%d s=%d factor err=%.6f > %.3f", n, s, ferr, ferr_lim);
    }

    CHECK(ozaki_metal_zpotrs(n, nrhs, A, lda, B, n) == 0, "zpotrs n=%d failed", n);
    const double hpl = compute_hpl_backward_error_gen(true, n, nrhs, B, n, B_orig, n, seed, im_scale);
    const double hpl_lim = (n >= 512) ? 0.01 : ((n >= 256) ? 0.02 : ((n == 1) ? 1.0 : 0.1));
    CHECK(hpl <= hpl_lim, "zpotrf+zpotrs n=%d s=%d la=%d im=%.1e hpl=%.6f > %.3f",
          n, s, lookahead, im_scale, hpl, hpl_lim);

    printf("  ZPOTRF n=%-4d lda=%-4d s=%d la=%d im=%.0e | total=%6.1f ms gpu=%2d 4m=%d ferr=%.5f hpl=%.5f\n",
           n, lda, s, lookahead, im_scale, prof.total_ms, prof.trailing_gpu_calls,
           prof.fell_back_4m_calls, ferr, hpl);

    free(A); free(A_orig); free(A_upper); free(B); free(B_orig);
}

static void test_zpotrf_edge_cases(ozaki_metal_ctx_t *ctx) {
    printf("[TEST] ZPOTRF edge cases (N=0, non-HPD info>0, complex diag, NaN/Inf)...\n");
    ozaki_zsolver_options_t opt;
    ozaki_zsolver_options_init(&opt);
    opt.nb = 64;
    opt.her_leaf = 64;
    opt.gpu_min_trailing = 64;
    opt.trailing_backend = OZAKI_BACKEND_METAL;

    /* N = 0 */
    int info = -1;
    ozaki_zsolver_profile_t prof;
    CHECK(ozaki_metal_zpotrf(ctx, 0, NULL, 1, &opt, &info, &prof) == 0 && info == 0, "N=0 failed");
    CHECK(ozaki_metal_zpotrs(0, 1, NULL, 1, NULL, 1) == 0, "zpotrs N=0 failed");

    const int n = 192;
    ozaki_complex64_t *A = alloc_aligned_z((size_t)n * (size_t)n);
    ozaki_complex64_t *A_snap = alloc_aligned_z((size_t)n * (size_t)n);
    CHECK(A && A_snap, "alloc failed");

    /* 1. Negative diagonal in trailing panel (idx = 135 => exact 1-based info = 136) */
    fill_hpd_colmajor(n, A, n, 111ULL, 1.0);
    A[(size_t)135 * (size_t)n + 135u] = (ozaki_complex64_t){-2.0, 0.0};
    int rc = ozaki_metal_zpotrf(ctx, n, A, n, &opt, &info, &prof);
    CHECK(rc == 136 && info == 136, "neg diag expected info=136, got rc=%d info=%d", rc, info);

    /* 2. Zero diagonal at idx = 17 => info = 18 */
    fill_hpd_colmajor(n, A, n, 112ULL, 1.0);
    A[(size_t)17 * (size_t)n + 17u] = (ozaki_complex64_t){0.0, 0.0};
    rc = ozaki_metal_zpotrf(ctx, n, A, n, &opt, &info, &prof);
    CHECK(rc == 18 && info == 18, "zero diag expected info=18, got rc=%d info=%d", rc, info);

    /* 3. Non-real complex diagonal Im(a_ii) != 0 at idx = 99 => info = 100 */
    fill_hpd_colmajor(n, A, n, 113ULL, 1.0);
    A[(size_t)99 * (size_t)n + 99u].im = 0.25;
    rc = ozaki_metal_zpotrf(ctx, n, A, n, &opt, &info, &prof);
    CHECK(rc == 100 && info == 100, "complex diag expected info=100, got rc=%d info=%d", rc, info);

    /* 4. NaN on diagonal at idx = 140 => exact info = 141 */
    fill_hpd_colmajor(n, A, n, 114ULL, 1.0);
    A[(size_t)140 * (size_t)n + 140u] = (ozaki_complex64_t){NAN, 0.0};
    rc = ozaki_metal_zpotrf(ctx, n, A, n, &opt, &info, &prof);
    CHECK(rc == 141 && info == 141, "NaN diag expected info=141, got rc=%d info=%d", rc, info);

    /* 5. Strictly-lower NaN with explicit METAL => rc = -1, A 100% untouched */
    fill_hpd_colmajor(n, A, n, 115ULL, 1.0);
    A[(size_t)10 * (size_t)n + 150u] = (ozaki_complex64_t){1.0, NAN};
    memcpy(A_snap, A, (size_t)n * (size_t)n * sizeof(ozaki_complex64_t));
    rc = ozaki_metal_zpotrf(ctx, n, A, n, &opt, &info, &prof);
    CHECK(rc == -1 && memcmp(A, A_snap, (size_t)n * (size_t)n * sizeof(ozaki_complex64_t)) == 0,
          "strict-lower NaN should return -1 leaving A untouched (got rc=%d)", rc);

    /* 6. +Inf real diagonal with explicit METAL => rc = -1, A 100% untouched */
    fill_hpd_colmajor(n, A, n, 116ULL, 1.0);
    A[(size_t)70 * (size_t)n + 70u] = (ozaki_complex64_t){INFINITY, 0.0};
    memcpy(A_snap, A, (size_t)n * (size_t)n * sizeof(ozaki_complex64_t));
    rc = ozaki_metal_zpotrf(ctx, n, A, n, &opt, &info, &prof);
    CHECK(rc == -1 && memcmp(A, A_snap, (size_t)n * (size_t)n * sizeof(ozaki_complex64_t)) == 0,
          "+Inf diag should return -1 leaving A untouched (got rc=%d)", rc);

    /* 7. Indefinite Hermitian matrix (rank-1 negative perturbation causing trailing failure) */
    fill_hpd_colmajor(n, A, n, 117ULL, 1.0);
    /* Make row/col 130 identical to row/col 129 => singular at 130 => info = 131 */
    for (int i = 0; i < n; ++i) {
        A[(size_t)130 * (size_t)n + (size_t)i] = A[(size_t)129 * (size_t)n + (size_t)i];
        A[(size_t)i * (size_t)n + 130u] = A[(size_t)i * (size_t)n + 129u];
    }
    A[(size_t)130 * (size_t)n + 130u] = A[(size_t)129 * (size_t)n + 129u];
    rc = ozaki_metal_zpotrf(ctx, n, A, n, &opt, &info, &prof);
    CHECK(rc == 131 && info == 131, "rank-deficient HPD expected info=131, got rc=%d info=%d", rc, info);

    /* 8. Intermediate overflow in GPU ZHERK (out_c_nonfinite -> trailing_c_known_finite=false):
     *    Small finite diagonal in panel 0, huge off-diagonal ~1e160 causes L21*L21^H to overflow
     *    to -Inf on trailing diagonal; strict upper triangle must stay bit-exact and info > 0. */
    fill_hpd_colmajor(n, A, n, 118ULL, 1.0);
    for (int j = 0; j < 64; ++j) {
        for (int i = 64; i < n; ++i) {
            A[(size_t)j * (size_t)n + (size_t)i] = (ozaki_complex64_t){1e160, -1e160};
        }
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < j; ++i) {
            A[(size_t)j * (size_t)n + (size_t)i] = (ozaki_complex64_t){NAN, -0.0};
        }
    }
    memcpy(A_snap, A, (size_t)n * (size_t)n * sizeof(ozaki_complex64_t));
    rc = ozaki_metal_zpotrf(ctx, n, A, n, &opt, &info, &prof);
    CHECK(rc > 0 && info == rc, "overflow ZPOTRF expected info>0, got rc=%d info=%d", rc, info);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < j; ++i) {
            CHECK(memcmp(&A[(size_t)j * (size_t)n + (size_t)i],
                         &A_snap[(size_t)j * (size_t)n + (size_t)i],
                         sizeof(ozaki_complex64_t)) == 0,
                  "overflow ZPOTRF corrupted strict upper (%d,%d)", i, j);
        }
    }

    free(A); free(A_snap);
    printf("  PASS\n");
}

static void test_zgetrf_case(
    ozaki_metal_ctx_t *ctx, int m, int n, int lda, int nrhs,
    int s, int lookahead, int gpu_min, double im_scale, bool check_factor,
    bool expect_4m_fb) {
    const int k_min = (m < n) ? m : n;
    ozaki_complex64_t *A = alloc_aligned_z((size_t)lda * (size_t)n);
    ozaki_complex64_t *A_orig = check_factor ? alloc_aligned_z((size_t)lda * (size_t)n) : NULL;
    int *ipiv = (int *)calloc((size_t)(k_min > 0 ? k_min : 1), sizeof(int));
    CHECK(A && ipiv && (!check_factor || A_orig), "alloc failed for %dx%d", m, n);

    const uint64_t seed = 0xabcdef0123456789ULL ^ ((uint64_t)m << 10) ^ (uint64_t)n ^ ((uint64_t)s << 24);
    fill_general_colmajor(m, n, A, lda, seed, im_scale);
    if (A_orig) memcpy(A_orig, A, (size_t)lda * (size_t)n * sizeof(ozaki_complex64_t));

    ozaki_zsolver_options_t opt;
    ozaki_zsolver_options_init(&opt);
    opt.s = s;
    opt.nb = (k_min >= 512) ? 128 : 64;
    opt.lookahead = lookahead;
    opt.gpu_min_trailing = gpu_min;
    opt.trailing_backend = OZAKI_BACKEND_METAL;

    int info = -999;
    ozaki_zsolver_profile_t prof;
    const int rc = ozaki_metal_zgetrf(ctx, m, n, A, lda, ipiv, &opt, &info, &prof);
    CHECK(rc == 0 && info == 0, "zgetrf %dx%d lda=%d s=%d la=%d failed rc=%d info=%d",
          m, n, lda, s, lookahead, rc, info);
    if (expect_4m_fb) {
        CHECK(prof.fell_back_4m_calls > 0, "expected 4M imbalance fallback at %dx%d", m, n);
    }

    for (int i = 0; i < k_min; ++i) {
        CHECK(ipiv[i] >= i && ipiv[i] < m, "ipiv[%d]=%d out of range [%d,%d)", i, ipiv[i], i, m);
    }

    double ferr = -1.0;
    if (check_factor) {
        ferr = compute_zgetrf_factor_err(m, n, A_orig, lda, A, lda, ipiv);
        CHECK(ferr <= 0.25, "zgetrf %dx%d s=%d factor err=%.6f > 0.25", m, n, s, ferr);
    }

    double hpl = -1.0;
    if (m == n && nrhs > 0) {
        ozaki_complex64_t *B = alloc_aligned_z((size_t)n * (size_t)nrhs);
        ozaki_complex64_t *B_orig = alloc_aligned_z((size_t)n * (size_t)nrhs);
        CHECK(B && B_orig, "alloc B failed");
        make_rhs(n, nrhs, B, n, seed ^ 0x33cc33ccULL);
        memcpy(B_orig, B, (size_t)n * (size_t)nrhs * sizeof(ozaki_complex64_t));
        CHECK(ozaki_metal_zgetrs(n, nrhs, A, lda, ipiv, B, n) == 0, "zgetrs n=%d failed", n);
        hpl = compute_hpl_backward_error_gen(false, n, nrhs, B, n, B_orig, n, seed, im_scale);
        const double hpl_lim = (n >= 256) ? 0.01 : ((n == 1) ? 1.0 : 0.1);
        CHECK(hpl <= hpl_lim, "zgetrf+zgetrs n=%d s=%d la=%d im=%.1e hpl=%.6f > %.3f",
              n, s, lookahead, im_scale, hpl, hpl_lim);
        free(B); free(B_orig);
    }

    printf("  ZGETRF %4dx%-4d lda=%-4d s=%d la=%d im=%.0e | total=%6.1f ms gpu=%2d 4m=%d ferr=%.5f hpl=%.5f\n",
           m, n, lda, s, lookahead, im_scale, prof.total_ms, prof.trailing_gpu_calls,
           prof.fell_back_4m_calls, ferr, hpl);

    free(A); free(A_orig); free(ipiv);
}

static void test_zgetrf_edge_cases(ozaki_metal_ctx_t *ctx) {
    printf("[TEST] ZGETRF edge cases (M=0/N=0, singular info>0, NaN/Inf)...\n");
    ozaki_zsolver_options_t opt;
    ozaki_zsolver_options_init(&opt);
    opt.nb = 64;
    opt.gpu_min_trailing = 64;
    opt.trailing_backend = OZAKI_BACKEND_METAL;

    int info = -1;
    ozaki_zsolver_profile_t prof;
    CHECK(ozaki_metal_zgetrf(ctx, 0, 5, NULL, 1, NULL, &opt, &info, &prof) == 0 && info == 0, "M=0 failed");
    CHECK(ozaki_metal_zgetrf(ctx, 5, 0, NULL, 5, NULL, &opt, &info, &prof) == 0 && info == 0, "N=0 failed");
    CHECK(ozaki_metal_zgetrs(0, 1, NULL, 1, NULL, NULL, 1) == 0, "zgetrs N=0 failed");

    const int n = 192;
    ozaki_complex64_t *A = alloc_aligned_z((size_t)n * (size_t)n);
    ozaki_complex64_t *A_snap = alloc_aligned_z((size_t)n * (size_t)n);
    int *ipiv = (int *)malloc((size_t)n * sizeof(int));
    int *ipiv_snap = (int *)malloc((size_t)n * sizeof(int));
    CHECK(A && A_snap && ipiv && ipiv_snap, "alloc failed");

    /* 1. Zero column at k = 135 => exact 1-based info = 136 */
    fill_general_colmajor(n, n, A, n, 701ULL, 1.0);
    memset(A + (size_t)135 * (size_t)n, 0, (size_t)n * sizeof(ozaki_complex64_t));
    int rc = ozaki_metal_zgetrf(ctx, n, n, A, n, ipiv, &opt, &info, &prof);
    CHECK(rc == 136 && info == 136, "zero col expected info=136, got rc=%d info=%d", rc, info);

    /* 2. Zero column at k = 0 => exact 1-based info = 1 */
    fill_general_colmajor(n, n, A, n, 702ULL, 1.0);
    memset(A, 0, (size_t)n * sizeof(ozaki_complex64_t));
    rc = ozaki_metal_zgetrf(ctx, n, n, A, n, ipiv, &opt, &info, &prof);
    CHECK(rc == 1 && info == 1, "zero col 0 expected info=1, got rc=%d info=%d", rc, info);

    /* 3. NaN / Inf with explicit METAL => rc = -1, A and ipiv 100% untouched */
    fill_general_colmajor(n, n, A, n, 703ULL, 1.0);
    A[(size_t)120 * (size_t)n + 80u] = (ozaki_complex64_t){NAN, 1.0};
    for (int i = 0; i < n; ++i) ipiv[i] = -77;
    memcpy(A_snap, A, (size_t)n * (size_t)n * sizeof(ozaki_complex64_t));
    memcpy(ipiv_snap, ipiv, (size_t)n * sizeof(int));
    rc = ozaki_metal_zgetrf(ctx, n, n, A, n, ipiv, &opt, &info, &prof);
    CHECK(rc == -1 &&
          memcmp(A, A_snap, (size_t)n * (size_t)n * sizeof(ozaki_complex64_t)) == 0 &&
          memcmp(ipiv, ipiv_snap, (size_t)n * sizeof(int)) == 0,
          "NaN should return -1 leaving A & ipiv untouched (got rc=%d)", rc);

    fill_general_colmajor(n, n, A, n, 704ULL, 1.0);
    A[(size_t)5 * (size_t)n + 190u] = (ozaki_complex64_t){1.0, -INFINITY};
    memcpy(A_snap, A, (size_t)n * (size_t)n * sizeof(ozaki_complex64_t));
    rc = ozaki_metal_zgetrf(ctx, n, n, A, n, ipiv, &opt, &info, &prof);
    CHECK(rc == -1 &&
          memcmp(A, A_snap, (size_t)n * (size_t)n * sizeof(ozaki_complex64_t)) == 0 &&
          memcmp(ipiv, ipiv_snap, (size_t)n * sizeof(int)) == 0,
          "Inf should return -1 leaving A & ipiv untouched (got rc=%d)", rc);

    free(A); free(A_snap); free(ipiv); free(ipiv_snap);
    printf("  PASS\n");
}

/* ============================================================================
 * Benchmark Mode (--bench)
 * ============================================================================ */

static uint64_t get_physical_ram_bytes(void) {
    uint64_t mem = 0;
    size_t sz = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &sz, NULL, 0) == 0) return mem;
    return 0;
}

static void run_bench_one(
    ozaki_metal_ctx_t *ctx, bool is_chol, int n, int s, int nb, int her_leaf,
    bool verify) {
    const double flops = is_chol
        ? ((4.0 / 3.0) * (double)n * (double)n * (double)n)
        : ((8.0 / 3.0) * (double)n * (double)n * (double)n);

    ozaki_complex64_t *A = alloc_aligned_z((size_t)n * (size_t)n);
    int *ipiv = is_chol ? NULL : (int *)calloc((size_t)n, sizeof(int));
    ozaki_complex64_t *B = verify ? alloc_aligned_z((size_t)n) : NULL;
    ozaki_complex64_t *B_orig = verify ? alloc_aligned_z((size_t)n) : NULL;
    if (!A || (!is_chol && !ipiv) || (verify && (!B || !B_orig))) {
        fprintf(stderr, "OOM allocating N=%d (%s)\n", n, is_chol ? "ZPOTRF" : "ZGETRF");
        free(A); free(ipiv); free(B); free(B_orig);
        return;
    }

    const uint64_t seed = 0xfeedfacecafe0000ULL ^ (uint64_t)n ^ (is_chol ? 1ULL : 2ULL);
    ozaki_zsolver_options_t opt;
    ozaki_zsolver_options_init(&opt);
    opt.s = s;
    opt.nb = nb;
    opt.her_leaf = her_leaf;
    opt.lookahead = 1;
    opt.trailing_backend = OZAKI_BACKEND_METAL;

    /* Warmup once for smaller sizes (<= 4096) so pipelines/buffers are warm. */
    if (n <= 4096) {
        if (is_chol) fill_hpd_colmajor(n, A, n, seed, 1.0);
        else fill_general_colmajor(n, n, A, n, seed, 1.0);
        int winfo = 0;
        if (is_chol) (void)ozaki_metal_zpotrf(ctx, n, A, n, &opt, &winfo, NULL);
        else (void)ozaki_metal_zgetrf(ctx, n, n, A, n, ipiv, &opt, &winfo, NULL);
    }

    if (is_chol) fill_hpd_colmajor(n, A, n, seed, 1.0);
    else fill_general_colmajor(n, n, A, n, seed, 1.0);

    int info = -1;
    ozaki_zsolver_profile_t prof = {};
    const int rc = is_chol
        ? ozaki_metal_zpotrf(ctx, n, A, n, &opt, &info, &prof)
        : ozaki_metal_zgetrf(ctx, n, n, A, n, ipiv, &opt, &info, &prof);
    if (rc != 0 || info != 0) {
        fprintf(stderr, "BENCH FAIL %s N=%d s=%d rc=%d info=%d\n",
                is_chol ? "ZPOTRF" : "ZGETRF", n, s, rc, info);
        g_failures++;
        free(A); free(ipiv); free(B); free(B_orig);
        return;
    }

    double hpl = -1.0;
    if (verify) {
        make_rhs(n, 1, B, n, seed ^ 0x11223344ULL);
        memcpy(B_orig, B, (size_t)n * sizeof(ozaki_complex64_t));
        const int src = is_chol
            ? ozaki_metal_zpotrs(n, 1, A, n, B, n)
            : ozaki_metal_zgetrs(n, 1, A, n, ipiv, B, n);
        if (src != 0) {
            fprintf(stderr, "BENCH SOLVE FAIL %s N=%d\n", is_chol ? "ZPOTRS" : "ZGETRS", n);
            g_failures++;
        } else {
            hpl = compute_hpl_backward_error_gen(is_chol, n, 1, B, n, B_orig, n, seed, 1.0);
            if (hpl > 0.05) {
                fprintf(stderr, "BENCH HPL HIGH %s N=%d hpl=%.6f\n",
                        is_chol ? "ZPOTRF" : "ZGETRF", n, hpl);
                g_failures++;
            }
        }
    }

    const double tf = (prof.total_ms > 0.0) ? (flops / (prof.total_ms * 1e9)) : 0.0;
    printf("%-6s N=%-5d s=%2d nb=%-4d | total=%7.1f ms  %5.2f TF | "
           "gpu=%6.1f panel=%5.1f trsm=%5.1f herk=%5.1f swap=%5.1f ovlp=%5.1f | "
           "g=%2d c=%2d | hpl=%.5f\n",
           is_chol ? "ZPOTRF" : "ZGETRF", n, prof.actual_s, prof.effective_nb,
           prof.total_ms, tf,
           prof.gpu_trailing_ms, prof.cpu_panel_ms, prof.cpu_trsm_ms,
           prof.cpu_diag_herk_ms, prof.cpu_swap_ms, prof.lookahead_overlap_ms,
           prof.trailing_gpu_calls, prof.trailing_cpu_calls, hpl);
    fflush(stdout);

    free(A); free(ipiv); free(B); free(B_orig);
}

static void test_wave3_gpu_u12_mode2(ozaki_metal_ctx_t *ctx) {
    const int nm2 = 1536;
    const uint64_t seed = 0x99887766ULL;
    ozaki_complex64_t *Am2 = alloc_aligned_z((size_t)nm2 * (size_t)nm2);
    ozaki_complex64_t *Bm2 = alloc_aligned_z((size_t)nm2 * 2u);
    ozaki_complex64_t *Bm2_orig = alloc_aligned_z((size_t)nm2 * 2u);
    int *ipm2 = (int *)malloc((size_t)nm2 * sizeof(int));
    CHECK(Am2 && Bm2 && Bm2_orig && ipm2, "alloc Mode 2 test failed");
    fill_general_colmajor(nm2, nm2, Am2, nm2, seed, 1.0);
    make_rhs(nm2, 2, Bm2, nm2, 0x11223344ULL);
    memcpy(Bm2_orig, Bm2, (size_t)nm2 * 2u * sizeof(ozaki_complex64_t));
    ozaki_zsolver_options_t opt2;
    ozaki_zsolver_options_init(&opt2);
    opt2.s = 18; opt2.nb = 512; opt2.lookahead = 1; opt2.gpu_min_trailing = 128;
    opt2.trailing_backend = OZAKI_BACKEND_METAL;
    int info2 = -999;
    ozaki_zsolver_profile_t prof2;
    CHECK(ozaki_metal_zgetrf(ctx, nm2, nm2, Am2, nm2, ipm2, &opt2, &info2, &prof2) == 0 && info2 == 0,
          "Mode 2 2nd-level zgetrf failed info=%d", info2);
    /* Step 0: A_strip(1) + U12_lvl1(1) + U12_lvl2(1) + A_right(1) + Step 1 full(1) = 5 GPU calls */
    CHECK(prof2.trailing_gpu_calls >= 5,
          "Mode 2 2nd-level expected >=5 gpu calls got %d", prof2.trailing_gpu_calls);
    CHECK(ozaki_metal_zgetrs(nm2, 2, Am2, nm2, ipm2, Bm2, nm2) == 0, "Mode 2 zgetrs failed");
    const double hpl2 = compute_hpl_backward_error_gen(false, nm2, 2, Bm2, nm2, Bm2_orig, nm2, seed, 1.0);
    printf("  ZGETRF Mode2 2-level %dx%d nb=512 | gpu=%d hpl=%.5f\n",
           nm2, nm2, prof2.trailing_gpu_calls, hpl2);
    CHECK(isfinite(hpl2) && hpl2 < 0.05, "Mode 2 2nd-level hpl=%.5f too high", hpl2);
    free(Am2); free(Bm2); free(Bm2_orig); free(ipm2);
}

/* ============================================================================
 * Round 4 Tests: Guarded ZTRTRI, Fast TRSM, Streaming Residuals, ZGESV_IR & ZPOSV_IR
 * ============================================================================ */

static void test_round4_ztrtri_and_guard(void) {
    printf("[TEST] Round 4 Guarded ZTRTRI (unit & non-unit, NaN-upper, scale-invariant cond guard)...\n");
    const int sizes[] = {1, 17, 64, 65, 129, 256};
    const ozaki_complex64_t nan_canary = {NAN, NAN};

    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        const int n = sizes[si];
        const int ldl = n + 7;
        const int ldw = n + 5;
        ozaki_complex64_t *L = (ozaki_complex64_t *)calloc((size_t)ldl * (size_t)n, sizeof(*L));
        ozaki_complex64_t *L_save = (ozaki_complex64_t *)calloc((size_t)ldl * (size_t)n, sizeof(*L_save));
        ozaki_complex64_t *W = (ozaki_complex64_t *)calloc((size_t)ldw * (size_t)n, sizeof(*W));
        CHECK(L && L_save && W, "alloc ztrtri test failed");

        for (int unit_diag = 0; unit_diag <= 1; ++unit_diag) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < ldl; ++i) {
                    if (i < j || i >= n) {
                        L[(size_t)j * (size_t)ldl + (size_t)i] = nan_canary;
                    } else if (i == j) {
                        if (unit_diag) {
                            L[(size_t)j * (size_t)ldl + (size_t)i] = nan_canary; /* unit_diag MUST NOT read diag */
                        } else {
                            L[(size_t)j * (size_t)ldl + (size_t)i] =
                                (ozaki_complex64_t){2.5 + 0.01 * (double)(j % 13), (j % 2 == 0) ? 0.0 : 0.3};
                        }
                    } else {
                        ozaki_complex64_t v = gen_general_entry(i, j, 0x414141ULL + (uint64_t)n, 1.0);
                        const double sc = 0.25 / sqrt((double)n);
                        L[(size_t)j * (size_t)ldl + (size_t)i] = (ozaki_complex64_t){v.re * sc, v.im * sc};
                    }
                }
            }
            memcpy(L_save, L, (size_t)ldl * (size_t)n * sizeof(*L));
            for (size_t k = 0; k < (size_t)ldw * (size_t)n; ++k) W[k] = nan_canary;

            double cond_est = 0.0;
            int rc = ozaki_sme_neon_ztrtri_lower_guarded(n, unit_diag, L, ldl, W, ldw, 1e4, &cond_est);
            CHECK(rc == 0 && isfinite(cond_est) && cond_est >= 1.0 && cond_est <= 1e4,
                  "ztrtri_guarded n=%d unit=%d failed rc=%d cond=%.3e", n, unit_diag, rc, cond_est);
            CHECK(memcmp(L, L_save, (size_t)ldl * (size_t)n * sizeof(*L)) == 0,
                  "ztrtri modified caller L (n=%d unit=%d)", n, unit_diag);

            /* Strict upper triangle of W MUST be exact 0.0 */
            int upper_bad = 0;
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < j; ++i) {
                    const ozaki_complex64_t v = W[(size_t)j * (size_t)ldw + (size_t)i];
                    if (v.re != 0.0 || v.im != 0.0) upper_bad++;
                }
            }
            CHECK(upper_bad == 0, "ztrtri strict upper of W non-zero (%d entries, n=%d)", upper_bad, n);

            /* Check ||L * W - I||_max <= 1e-12 */
            double max_res = 0.0;
            for (int j = 0; j < n; ++j) {
                for (int i = j; i < n; ++i) {
                    double sr = 0.0, si = 0.0;
                    for (int k = j; k <= i; ++k) {
                        ozaki_complex64_t lik = (unit_diag && i == k)
                            ? (ozaki_complex64_t){1.0, 0.0}
                            : L[(size_t)k * (size_t)ldl + (size_t)i];
                        ozaki_complex64_t wkj = W[(size_t)j * (size_t)ldw + (size_t)k];
                        sr += (lik.re * wkj.re - lik.im * wkj.im);
                        si += (lik.re * wkj.im + lik.im * wkj.re);
                    }
                    if (i == j) sr -= 1.0;
                    double err = hypot(sr, si);
                    if (err > max_res) max_res = err;
                }
            }
            CHECK(max_res <= 1e-12, "ztrtri n=%d unit=%d ||L*W-I||=%.3e", n, unit_diag, max_res);

            /* Scale-invariance check for non-unit L: multiplying L by 1e80 and 1e-80 preserves cond_est */
            if (!unit_diag && n == 65) {
                ozaki_complex64_t *Ls = (ozaki_complex64_t *)malloc((size_t)ldl * (size_t)n * sizeof(*Ls));
                CHECK(Ls != NULL, "alloc Ls");
                const double scales[2] = {1e80, 1e-80};
                for (int k = 0; k < 2; ++k) {
                    memcpy(Ls, L, (size_t)ldl * (size_t)n * sizeof(*Ls));
                    for (int j = 0; j < n; ++j) {
                        for (int i = j; i < n; ++i) {
                            Ls[(size_t)j * (size_t)ldl + (size_t)i].re *= scales[k];
                            Ls[(size_t)j * (size_t)ldl + (size_t)i].im *= scales[k];
                        }
                    }
                    double c_s = 0.0;
                    int rcs = ozaki_sme_neon_ztrtri_lower_guarded(n, 0, Ls, ldl, W, ldw, 1e4, &c_s);
                    CHECK(rcs == 0 && fabs(c_s - cond_est) / cond_est < 1e-12,
                          "ztrtri cond guard not scale-invariant scale=%.0e cond=%.6e vs %.6e",
                          scales[k], c_s, cond_est);
                }
                free(Ls);
            }
        }
        free(L); free(L_save); free(W);
    }

    /* Guard rejection tests: ill-conditioned, singular diagonal, NaN off-diagonal */
    {
        const int n = 64;
        ozaki_complex64_t *L = (ozaki_complex64_t *)calloc((size_t)n * (size_t)n, sizeof(*L));
        ozaki_complex64_t *W = (ozaki_complex64_t *)calloc((size_t)n * (size_t)n, sizeof(*W));
        CHECK(L && W, "alloc guard reject");

        /* 1. Ill-conditioned unit lower (subdiag = -2.0 => ||W||_inf ~ 2^n >> 1e4!) */
        for (int j = 0; j < n; ++j) {
            L[(size_t)j * (size_t)n + (size_t)j] = (ozaki_complex64_t){1.0, 0.0};
            if (j + 1 < n) L[(size_t)j * (size_t)n + (size_t)(j + 1)] = (ozaki_complex64_t){-2.0, 0.5};
        }
        double cond_bad = 0.0;
        int rc_bad = ozaki_sme_neon_ztrtri_lower_guarded(n, 1, L, n, W, n, 1e4, &cond_bad);
        CHECK(rc_bad == 1, "ztrtri guard must reject ill-conditioned unit L (rc=%d cond=%.3e)", rc_bad, cond_bad);

        /* 2. Singular non-unit diagonal */
        memset(L, 0, (size_t)n * (size_t)n * sizeof(*L));
        for (int j = 0; j < n; ++j) L[(size_t)j * (size_t)n + (size_t)j] = (ozaki_complex64_t){1.0, 0.0};
        L[(size_t)17 * (size_t)n + 17] = (ozaki_complex64_t){0.0, 0.0};
        int rc_sing = ozaki_sme_neon_ztrtri_lower_nonunit(n, L, n, W, n);
        CHECK(rc_sing == 18, "ztrtri nonunit singular expected info=18 got %d", rc_sing);
        int rc_gsing = ozaki_sme_neon_ztrtri_lower_guarded(n, 0, L, n, W, n, 1e4, &cond_bad);
        CHECK(rc_gsing == 1, "ztrtri guard must reject singular L (rc=%d)", rc_gsing);

        /* 3. NaN off-diagonal */
        L[(size_t)17 * (size_t)n + 17] = (ozaki_complex64_t){1.0, 0.0};
        L[(size_t)5 * (size_t)n + 23] = (ozaki_complex64_t){NAN, 0.0};
        int rc_nan = ozaki_sme_neon_ztrtri_lower_guarded(n, 1, L, n, W, n, 1e4, &cond_bad);
        CHECK(rc_nan == 1, "ztrtri guard must reject NaN L (rc=%d)", rc_nan);

        free(L); free(W);
    }
    printf("  PASS\n");
}

static void test_round4_residuals(void) {
    printf("[TEST] Round 4 18-core streaming complex residuals (general & Hermitian lower-only NaN-upper)...\n");
    const int sizes[] = {1, 17, 129, 513};
    const int nrhss[] = {1, 3, 5};
    const ozaki_complex64_t nan_canary = {NAN, NAN};

    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        const int n = sizes[si];
        for (size_t ri = 0; ri < sizeof(nrhss) / sizeof(nrhss[0]); ++ri) {
            const int nrhs = nrhss[ri];
            const int lda = n + 5, ldx = n + 3, ldb = n + 4, ldr = n + 6;
            ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)lda * (size_t)n, sizeof(*A));
            ozaki_complex64_t *X = (ozaki_complex64_t *)calloc((size_t)ldx * (size_t)nrhs, sizeof(*X));
            ozaki_complex64_t *B = (ozaki_complex64_t *)calloc((size_t)ldb * (size_t)nrhs, sizeof(*B));
            ozaki_complex64_t *R = (ozaki_complex64_t *)calloc((size_t)ldr * (size_t)nrhs, sizeof(*R));
            ozaki_complex64_t *R_ref = (ozaki_complex64_t *)calloc((size_t)ldr * (size_t)nrhs, sizeof(*R_ref));
            CHECK(A && X && B && R && R_ref, "alloc residual test");

            fill_general_colmajor(n, n, A, lda, 0x77001ULL + (uint64_t)n, 1.0);
            make_rhs(n, nrhs, X, ldx, 0x77002ULL + (uint64_t)nrhs);
            make_rhs(n, nrhs, B, ldb, 0x77003ULL + (uint64_t)n);

            /* General residual */
            CHECK(ozaki_sme_neon_zresidual_general(n, nrhs, A, lda, X, ldx, B, ldb, R, ldr) == 0,
                  "zresidual_general failed n=%d nrhs=%d", n, nrhs);
            double max_diff = 0.0;
            for (int c = 0; c < nrhs; ++c) {
                for (int i = 0; i < n; ++i) {
                    double sr = 0.0, si_v = 0.0;
                    for (int j = 0; j < n; ++j) {
                        const ozaki_complex64_t a = A[(size_t)j * (size_t)lda + (size_t)i];
                        const ozaki_complex64_t x = X[(size_t)c * (size_t)ldx + (size_t)j];
                        sr += (a.re * x.re - a.im * x.im);
                        si_v += (a.re * x.im + a.im * x.re);
                    }
                    const ozaki_complex64_t b = B[(size_t)c * (size_t)ldb + (size_t)i];
                    const ozaki_complex64_t r = R[(size_t)c * (size_t)ldr + (size_t)i];
                    const double d = hypot(r.re - (b.re - sr), r.im - (b.im - si_v));
                    if (d > max_diff) max_diff = d;
                }
            }
            CHECK(max_diff <= 1e-11 * (double)n,
                  "zresidual_general mismatch n=%d nrhs=%d diff=%.3e", n, nrhs, max_diff);

            /* Hermitian lower-only residual with NaN-poisoned strict upper triangle! */
            fill_hpd_colmajor(n, A, lda, 0x88001ULL + (uint64_t)n, 1.0);
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < j; ++i) {
                    A[(size_t)j * (size_t)lda + (size_t)i] = nan_canary;
                }
            }
            CHECK(ozaki_sme_neon_zresidual_herm_lower(n, nrhs, A, lda, X, ldx, B, ldb, R, ldr) == 0,
                  "zresidual_herm_lower failed n=%d nrhs=%d", n, nrhs);
            max_diff = 0.0;
            for (int c = 0; c < nrhs; ++c) {
                for (int i = 0; i < n; ++i) {
                    double sr = 0.0, si_v = 0.0;
                    for (int j = 0; j < n; ++j) {
                        ozaki_complex64_t a;
                        if (i == j) {
                            a = (ozaki_complex64_t){A[(size_t)j * (size_t)lda + (size_t)j].re, 0.0};
                        } else if (i > j) {
                            a = A[(size_t)j * (size_t)lda + (size_t)i];
                        } else {
                            a = z_conj(A[(size_t)i * (size_t)lda + (size_t)j]);
                        }
                        const ozaki_complex64_t x = X[(size_t)c * (size_t)ldx + (size_t)j];
                        sr += (a.re * x.re - a.im * x.im);
                        si_v += (a.re * x.im + a.im * x.re);
                    }
                    const ozaki_complex64_t b = B[(size_t)c * (size_t)ldb + (size_t)i];
                    const ozaki_complex64_t r = R[(size_t)c * (size_t)ldr + (size_t)i];
                    const double d = hypot(r.re - (b.re - sr), r.im - (b.im - si_v));
                    if (d > max_diff) max_diff = d;
                }
            }
            CHECK(max_diff <= 1e-11 * (double)n * (double)n,
                  "zresidual_herm_lower mismatch n=%d nrhs=%d diff=%.3e", n, nrhs, max_diff);

            free(A); free(X); free(B); free(R); free(R_ref);
        }
    }
    printf("  PASS\n");
}

static void test_round4_zir_and_trtri_solvers(ozaki_metal_ctx_t *ctx) {
    printf("[TEST] Round 4 Low-s ZHERK/ZGEMM + Guarded ZTRTRI + ZGESV_IR & ZPOSV_IR...\n");
    const ozaki_complex64_t nan_canary = {NAN, NAN};

    /* 1. Direct ZPOTRF (incl. Stage-B ZTRTRI) & ZGETRF (Schedule A++ & Legacy) with guarded ZTRTRI */
    {
        setenv("OZAKI_ZSOLVER_TRTRI", "1", 1);
        setenv("OZAKI_ZSOLVER_TRTRI_COND", "1e6", 1);
        setenv("OZAKI_ZPOTRF_TRTRI_STAGEB", "1", 1);
        test_zpotrf_case(ctx, 512, 512, 2, 18, 1, 128, 1.0, false, false);
        test_zpotrf_case(ctx, 1024, 1024, 2, 18, 1, 128, 1.0, false, false);
        unsetenv("OZAKI_ZPOTRF_TRTRI_STAGEB");
        setenv("OZAKI_ZGETRF_TRTRI_SCHED", "app", 1);
        test_zgetrf_case(ctx, 1024, 1024, 1024, 2, 18, 1, 128, 1.0, false, false);
        setenv("OZAKI_ZGETRF_TRTRI_SCHED", "legacy", 1);
        test_zgetrf_case(ctx, 1024, 1024, 1024, 2, 18, 1, 128, 1.0, false, false);
        unsetenv("OZAKI_ZGETRF_TRTRI_SCHED");
        unsetenv("OZAKI_ZSOLVER_TRTRI");
        unsetenv("OZAKI_ZSOLVER_TRTRI_COND");
    }

    /* 2. ZPOSV_IR & ZGESV_IR across sizes, nrhs, padded lda/ldb, s_factor = 8/9/10/11/12,
     *    caller A bit-exact untouched, strict upper NaN-poisoned in ZPOSV_IR, B pad untouched. */
    const int ir_sizes[] = {0, 1, 17, 64, 129, 256, 513, 1024};
    for (size_t si = 0; si < sizeof(ir_sizes) / sizeof(ir_sizes[0]); ++si) {
        const int n = ir_sizes[si];
        const int nrhs = (n == 513) ? 4 : ((n == 256) ? 3 : 1);
        const int lda = (n == 0) ? 1 : (n + ((n % 2 == 1) ? 9 : 0));
        const int ldb = (n == 0) ? 1 : (n + 5);
        const int s_factors[5] = {8, 9, 10, 11, 12};
        const int n_sf = (n == 513 || n == 1024) ? 5 : 1;

        for (int sfi = 0; sfi < n_sf; ++sfi) {
            const int sf = (n_sf == 1) ? 9 : s_factors[sfi];
            for (int is_chol = 0; is_chol <= 1; ++is_chol) {
                ozaki_complex64_t *A = alloc_aligned_z((size_t)lda * (size_t)(n > 0 ? n : 1));
                ozaki_complex64_t *A_save = alloc_aligned_z((size_t)lda * (size_t)(n > 0 ? n : 1));
                ozaki_complex64_t *B = alloc_aligned_z((size_t)ldb * (size_t)nrhs);
                ozaki_complex64_t *B_orig = alloc_aligned_z((size_t)ldb * (size_t)nrhs);
                CHECK(A && A_save && B && B_orig, "alloc ZIR test");

                const uint64_t seed = 0x55AA00ULL + (uint64_t)n * 31u + (uint64_t)sf * 7u + (uint64_t)is_chol;
                if (n > 0) {
                    if (is_chol) {
                        fill_hpd_colmajor(n, A, lda, seed, 1.0);
                        /* Poison strict upper triangle of A with NaNs! */
                        for (int j = 0; j < n; ++j) {
                            for (int i = 0; i < j; ++i) {
                                A[(size_t)j * (size_t)lda + (size_t)i] = nan_canary;
                            }
                        }
                    } else {
                        fill_general_colmajor(n, n, A, lda, seed, 1.0);
                    }
                    memcpy(A_save, A, (size_t)lda * (size_t)n * sizeof(*A));
                    for (size_t k = 0; k < (size_t)ldb * (size_t)nrhs; ++k) B[k] = nan_canary;
                    make_rhs(n, nrhs, B, ldb, seed ^ 0x12345678ULL);
                    memcpy(B_orig, B, (size_t)ldb * (size_t)nrhs * sizeof(*B));
                }

                ozaki_zir_options_t iro;
                ozaki_zir_options_init(&iro);
                iro.s_factor = sf;
                iro.s_fallback = 18;
                iro.solver_opts.nb = (n >= 512) ? 128 : 64;
                iro.solver_opts.gpu_min_trailing = 64;
                iro.solver_opts.trailing_backend = OZAKI_BACKEND_METAL;

                ozaki_zir_info_t info = {0};
                int rc = is_chol
                    ? ozaki_metal_zposv_ir(ctx, n, nrhs, A, lda, B, ldb, &iro, &info)
                    : ozaki_metal_zgesv_ir(ctx, n, nrhs, A, lda, B, ldb, &iro, &info);
                CHECK(rc == 0, "%s n=%d s_f=%d failed rc=%d",
                      is_chol ? "zposv_ir" : "zgesv_ir", n, sf, rc);

                if (n > 0) {
                    /* Caller A must be 100% bit-exact untouched */
                    CHECK(memcmp(A, A_save, (size_t)lda * (size_t)n * sizeof(*A)) == 0,
                          "%s modified caller A (n=%d)", is_chol ? "zposv_ir" : "zgesv_ir", n);
                    /* Padding rows [n..ldb) of B must be bit-exact untouched */
                    int pad_bad = 0;
                    for (int c = 0; c < nrhs; ++c) {
                        for (int i = n; i < ldb; ++i) {
                            if (memcmp(&B[(size_t)c * (size_t)ldb + (size_t)i],
                                       &B_orig[(size_t)c * (size_t)ldb + (size_t)i],
                                       sizeof(ozaki_complex64_t)) != 0) {
                                pad_bad++;
                            }
                        }
                    }
                    CHECK(pad_bad == 0, "%s corrupted B padding rows (n=%d)", is_chol ? "zposv_ir" : "zgesv_ir", n);

                    const double hpl = compute_hpl_backward_error_gen(
                        is_chol != 0, n, nrhs, B, ldb, B_orig, ldb, seed, 1.0);
                    /* For small N < 256, different FP64 summation orders of A*x differ by O(1/N) eps;
                     * enforce strict <=0.01 for all N >= 256 and <=0.01 on internal info_hpl for N >= 64. */
                    const double lim = (n >= 256) ? 0.01 : ((n >= 64) ? 0.02 : ((n == 1) ? 1.0 : 0.05));
                    const double info_lim = (n >= 64) ? 0.01 : lim;
                    CHECK(isfinite(hpl) && hpl <= lim && info.final_hpl_err <= info_lim,
                          "%s n=%d nrhs=%d s_f=%d hpl=%.6f info_hpl=%.6f > %.3f (it=%d fb=%d)",
                          is_chol ? "zposv_ir" : "zgesv_ir", n, nrhs, sf, hpl, info.final_hpl_err,
                          lim, info.iterations, info.fell_back_full_s);
                    if (n >= 512) {
                        printf("  %-8s n=%-4d nrhs=%d s_f=%2d | total=%6.1f ms fact=%5.1f slv=%4.1f ref=%4.1f | "
                               "it=%d fb=%d hpl=%.5f\n",
                               is_chol ? "ZPOSV_IR" : "ZGESV_IR", n, nrhs, sf,
                               info.total_ms, info.factor_ms, info.solve_ms, info.refine_ms,
                               info.iterations, info.fell_back_full_s, hpl);
                    }
                }
                free(A); free(A_save); free(B); free(B_orig);
            }
        }
    }

    /* 3. Imbalanced Re/Im (1e-6) + GPU residual (nrhs=6) test */
    {
        const int n = 256, nrhs = 6;
        ozaki_complex64_t *A = alloc_aligned_z((size_t)n * (size_t)n);
        ozaki_complex64_t *B = alloc_aligned_z((size_t)n * (size_t)nrhs);
        ozaki_complex64_t *B0 = alloc_aligned_z((size_t)n * (size_t)nrhs);
        CHECK(A && B && B0, "alloc imb ZIR");
        const uint64_t seed = 0x909090ULL;
        fill_general_colmajor(n, n, A, n, seed, 1e-6);
        make_rhs(n, nrhs, B, n, seed ^ 0x5555ULL);
        memcpy(B0, B, (size_t)n * (size_t)nrhs * sizeof(*B));
        ozaki_zir_options_t iro;
        ozaki_zir_options_init(&iro);
        iro.s_factor = 11;
        iro.use_gpu_residual = 1;
        iro.solver_opts.nb = 64;
        iro.solver_opts.gpu_min_trailing = 64;
        ozaki_zir_info_t info = {0};
        CHECK(ozaki_metal_zgesv_ir(ctx, n, nrhs, A, n, B, n, &iro, &info) == 0, "zgesv_ir imb failed");
        const double hpl = compute_hpl_backward_error_gen(false, n, nrhs, B, n, B0, n, seed, 1e-6);
        CHECK(isfinite(hpl) && hpl <= 0.01, "zgesv_ir imb+gpu_res hpl=%.6f > 0.01", hpl);
        free(A); free(B); free(B0);
    }

    /* 4. Extreme ill-conditioned stress tests (kappa = 1e8 & 1e12) verifying HPL <= 0.01
     *    and automatic s_fallback = 18 with ZTRTRI disabled! */
    {
        const int n = 256;
        const double kappas[2] = {1e8, 1e12};
        ozaki_complex64_t *A = alloc_aligned_z((size_t)n * (size_t)n);
        ozaki_complex64_t *M = alloc_aligned_z((size_t)n * (size_t)n);
        ozaki_complex64_t *B = alloc_aligned_z((size_t)n * 2u);
        ozaki_complex64_t *B0 = alloc_aligned_z((size_t)n * 2u);
        CHECK(A && M && B && B0, "alloc ill-cond stress");

        for (int ki = 0; ki < 2; ++ki) {
            const double kappa = kappas[ki];
            /* Build complex HPD matrix A = D^(1/2) * H0 * D^(1/2) with geometric diagonal scaling:
             * kappa(A) ~ kappa (1e8 and 1e12)! */
            fill_hpd_colmajor(n, M, n, 0xCAFE00ULL + (uint64_t)ki, 1.0);
            double *d = (double *)malloc((size_t)n * sizeof(double));
            CHECK(d != NULL, "alloc d");
            for (int i = 0; i < n; ++i) {
                const double t = (double)i / (double)(n - 1);
                d[i] = pow(kappa, -0.5 * t);
            }
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    const double sc = d[i] * d[j];
                    const ozaki_complex64_t v = M[(size_t)j * (size_t)n + (size_t)i];
                    A[(size_t)j * (size_t)n + (size_t)i] = (ozaki_complex64_t){v.re * sc, v.im * sc};
                }
                A[(size_t)j * (size_t)n + (size_t)j].im = 0.0;
            }
            make_rhs(n, 2, B, n, 0xBEEF00ULL + (uint64_t)ki);
            memcpy(B0, B, (size_t)n * 2u * sizeof(*B));

            ozaki_zir_options_t iro;
            ozaki_zir_options_init(&iro);
            iro.s_factor = 10;
            iro.s_fallback = 18;
            iro.solver_opts.nb = 64;
            iro.solver_opts.gpu_min_trailing = 64;
            ozaki_zir_info_t info_p = {0};
            int rcp = ozaki_metal_zposv_ir(ctx, n, 2, A, n, B, n, &iro, &info_p);
            CHECK(rcp == 0 && isfinite(info_p.final_hpl_err) && info_p.final_hpl_err <= 0.01,
                  "zposv_ir stress kappa=%.0e failed rc=%d hpl=%.6f fb=%d",
                  kappa, rcp, info_p.final_hpl_err, info_p.fell_back_full_s);
            printf("  ZPOSV_IR stress n=%d kappa=%.0e | s_f=10 -> used_s=%d it=%d fb=%d hpl=%.5f\n",
                   n, kappa, info_p.used_s_factor, info_p.iterations, info_p.fell_back_full_s,
                   info_p.final_hpl_err);

            /* Also stress ZGESV_IR on graded ill-conditioned general complex matrix */
            fill_general_colmajor(n, n, M, n, 0xFACE00ULL + (uint64_t)ki, 1.0);
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    const double sc = d[i] * d[j];
                    const ozaki_complex64_t v = M[(size_t)j * (size_t)n + (size_t)i];
                    A[(size_t)j * (size_t)n + (size_t)i] = (ozaki_complex64_t){v.re * sc, v.im * sc};
                }
            }
            memcpy(B, B0, (size_t)n * 2u * sizeof(*B));
            ozaki_zir_info_t info_g = {0};
            int rcg = ozaki_metal_zgesv_ir(ctx, n, 2, A, n, B, n, &iro, &info_g);
            CHECK(rcg == 0 && isfinite(info_g.final_hpl_err) && info_g.final_hpl_err <= 0.01,
                  "zgesv_ir stress kappa=%.0e failed rc=%d hpl=%.6f fb=%d",
                  kappa, rcg, info_g.final_hpl_err, info_g.fell_back_full_s);
            printf("  ZGESV_IR stress n=%d kappa=%.0e | s_f=10 -> used_s=%d it=%d fb=%d hpl=%.5f\n",
                   n, kappa, info_g.used_s_factor, info_g.iterations, info_g.fell_back_full_s,
                   info_g.final_hpl_err);
            free(d);
        }

        /* 4b. Dense non-equilibrable unitary-rotated kappa=1e12 stress (U * Sigma * U^H & U * Sigma * V^H):
         *     every row/col has equal O(1) norm so Ozaki row/col scaling CANNOT hide kappa=1e12;
         *     with s_factor=8 (~24b), low-s MUST stagnate or lose HPD and trigger automatic
         *     s_fallback=18 with ZTRTRI disabled! */
        {
            const double kappa = 1e12;
            const double inv_sqrt_n = 1.0 / sqrt((double)n);
            ozaki_complex64_t *U = alloc_aligned_z((size_t)n * (size_t)n);
            ozaki_complex64_t *V = alloc_aligned_z((size_t)n * (size_t)n);
            ozaki_complex64_t *US = alloc_aligned_z((size_t)n * (size_t)n);
            CHECK(U && V && US, "alloc unitary stress");
            for (int j = 0; j < n; ++j) {
                const double theta_u = 0.037 * (double)j + 0.11;
                const double theta_v = 0.053 * (double)j + 0.29;
                const double cu = cos(theta_u), su = sin(theta_u);
                const double cv = cos(theta_v), sv = sin(theta_v);
                const double sig = pow(kappa, -(double)j / (double)(n - 1));
                for (int i = 0; i < n; ++i) {
                    const double sgn = (__builtin_popcount((unsigned)(i & j)) & 1) ? -inv_sqrt_n : inv_sqrt_n;
                    const double phi_i = 0.029 * (double)i;
                    const double cpi = cos(phi_i), spi = sin(phi_i);
                    /* U(i,j) = exp(i*phi_i) * H(i,j)/sqrt(n) * exp(i*theta_u) */
                    const double ur = sgn * (cpi * cu - spi * su);
                    const double ui = sgn * (cpi * su + spi * cu);
                    U[(size_t)j * (size_t)n + (size_t)i] = (ozaki_complex64_t){ur, ui};
                    US[(size_t)j * (size_t)n + (size_t)i] = (ozaki_complex64_t){ur * sig, ui * sig};
                    const double vr = sgn * (cpi * cv + spi * sv);
                    const double vi = sgn * (cpi * sv - spi * cv);
                    V[(size_t)j * (size_t)n + (size_t)i] = (ozaki_complex64_t){vr, vi};
                }
            }
            /* HPD A = (U * Sigma) * U^H */
            CHECK(ozaki_sme_neon_zgemm(
                      OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_CONJ_TRANS,
                      n, n, n, (ozaki_complex64_t){1.0, 0.0}, US, n, U, n,
                      (ozaki_complex64_t){0.0, 0.0}, A, n) == 0,
                  "build unitary HPD");
            for (int i = 0; i < n; ++i) A[(size_t)i * (size_t)n + (size_t)i].im = 0.0;
            make_rhs(n, 2, B, n, 0xD00D11ULL);
            memcpy(B0, B, (size_t)n * 2u * sizeof(*B));

            ozaki_zir_options_t iro;
            ozaki_zir_options_init(&iro);
            iro.s_factor = 8;
            iro.s_fallback = 18;
            iro.solver_opts.nb = 64;
            iro.solver_opts.gpu_min_trailing = 64;
            ozaki_zir_info_t info_up = {0};
            int rcp = ozaki_metal_zposv_ir(ctx, n, 2, A, n, B, n, &iro, &info_up);
            CHECK(rcp == 0 && info_up.fell_back_full_s == 1 && info_up.used_s_factor == 18 &&
                  isfinite(info_up.final_hpl_err) && info_up.final_hpl_err <= 0.01,
                  "zposv_ir unitary kappa=1e12 failed rc=%d fb=%d used_s=%d hpl=%.6f",
                  rcp, info_up.fell_back_full_s, info_up.used_s_factor, info_up.final_hpl_err);
            printf("  ZPOSV_IR unitary kappa=1e12 n=%d | s_f=8  -> used_s=%d it=%d fb=%d hpl=%.5f\n",
                   n, info_up.used_s_factor, info_up.iterations, info_up.fell_back_full_s,
                   info_up.final_hpl_err);

            /* General A = (U * Sigma) * V^H */
            CHECK(ozaki_sme_neon_zgemm(
                      OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_CONJ_TRANS,
                      n, n, n, (ozaki_complex64_t){1.0, 0.0}, US, n, V, n,
                      (ozaki_complex64_t){0.0, 0.0}, A, n) == 0,
                  "build unitary general");
            memcpy(B, B0, (size_t)n * 2u * sizeof(*B));
            ozaki_zir_info_t info_ug = {0};
            int rcg = ozaki_metal_zgesv_ir(ctx, n, 2, A, n, B, n, &iro, &info_ug);
            CHECK(rcg == 0 && info_ug.fell_back_full_s == 1 && info_ug.used_s_factor == 18 &&
                  isfinite(info_ug.final_hpl_err) && info_ug.final_hpl_err <= 0.01,
                  "zgesv_ir unitary kappa=1e12 failed rc=%d fb=%d used_s=%d hpl=%.6f",
                  rcg, info_ug.fell_back_full_s, info_ug.used_s_factor, info_ug.final_hpl_err);
            printf("  ZGESV_IR unitary kappa=1e12 n=%d | s_f=8  -> used_s=%d it=%d fb=%d hpl=%.5f\n",
                   n, info_ug.used_s_factor, info_ug.iterations, info_ug.fell_back_full_s,
                   info_ug.final_hpl_err);

            free(U); free(V); free(US);
        }

        /* 5. Edge cases: singular ZGESV_IR, non-HPD ZPOSV_IR, NaN A with explicit METAL */
        fill_general_colmajor(n, n, A, n, 0x1111ULL, 1.0);
        memset(A + 13 * n, 0, (size_t)n * sizeof(*A)); /* zero column => singular */
        memcpy(B, B0, (size_t)n * 2u * sizeof(*B));
        ozaki_zir_options_t iro;
        ozaki_zir_options_init(&iro);
        iro.solver_opts.nb = 64;
        iro.solver_opts.gpu_min_trailing = 64;
        int rc_s = ozaki_metal_zgesv_ir(ctx, n, 2, A, n, B, n, &iro, NULL);
        CHECK(rc_s > 0 && memcmp(B, B0, (size_t)n * 2u * sizeof(*B)) == 0,
              "zgesv_ir singular must return info>0 leaving B untouched (rc=%d)", rc_s);

        fill_hpd_colmajor(n, A, n, 0x2222ULL, 1.0);
        A[25 * n + 25].re = -5.0; /* non-HPD */
        int rc_nh = ozaki_metal_zposv_ir(ctx, n, 2, A, n, B, n, &iro, NULL);
        CHECK(rc_nh == 26 && memcmp(B, B0, (size_t)n * 2u * sizeof(*B)) == 0,
              "zposv_ir non-HPD expected info=26 leaving B untouched (rc=%d)", rc_nh);

        fill_general_colmajor(n, n, A, n, 0x3333ULL, 1.0);
        A[7 * n + 19].re = NAN;
        int rc_nf = ozaki_metal_zgesv_ir(ctx, n, 2, A, n, B, n, &iro, NULL);
        CHECK(rc_nf == -1 && memcmp(B, B0, (size_t)n * 2u * sizeof(*B)) == 0,
              "zgesv_ir explicit METAL NaN must return -1 leaving B untouched (rc=%d)", rc_nf);

        /* 6. Default opts == NULL check: confirms locked Round 8 default s_factor == 8 out of the box */
        {
            ozaki_zir_info_t def_info = {0};
            fill_hpd_colmajor(n, A, n, 0x4444ULL, 1.0);
            memcpy(B, B0, (size_t)n * 2u * sizeof(*B));
            CHECK(ozaki_metal_zposv_ir(ctx, n, 2, A, n, B, n, NULL, &def_info) == 0 &&
                  def_info.used_s_factor == 8 && isfinite(def_info.final_hpl_err) &&
                  def_info.final_hpl_err <= 0.01,
                  "zposv_ir opts=NULL expected used_s=8 hpl<=0.01 (got s=%d hpl=%.6f)",
                  def_info.used_s_factor, def_info.final_hpl_err);
            fill_general_colmajor(n, n, A, n, 0x5555ULL, 1.0);
            memcpy(B, B0, (size_t)n * 2u * sizeof(*B));
            memset(&def_info, 0, sizeof(def_info));
            CHECK(ozaki_metal_zgesv_ir(ctx, n, 2, A, n, B, n, NULL, &def_info) == 0 &&
                  def_info.used_s_factor == 8 && isfinite(def_info.final_hpl_err) &&
                  def_info.final_hpl_err <= 0.01,
                  "zgesv_ir opts=NULL expected used_s=8 hpl<=0.01 (got s=%d hpl=%.6f)",
                  def_info.used_s_factor, def_info.final_hpl_err);
        }

        free(A); free(M); free(B); free(B0);
    }
    printf("  PASS\n");
}

/* ============================================================================
 * Round 5 Tests: Wave 1 FP32 SGEMM, Power-of-2 Scaled Guarded Planar FP32
 * Complex LU/Cholesky Panels, Extreme Exponents (1e+-150), Wide-Range Reject
 * (1e+-40), NaN-Upper Preservation & Ill-Conditioned ZGESV_IR / ZPOSV_IR
 * ============================================================================ */

static void test_round5_fp32_panels(ozaki_metal_ctx_t *ctx) {
    printf("[TEST] Round 5 FP32 SGEMM + Guarded Planar FP32 LU/Cholesky/HERK/TRSM + Extreme Exponents & IR Stress...\n");
    const ozaki_complex64_t nan_canary = {NAN, NAN};

    /* 1. Wave 1 12x8 NEON FP32 SGEMM across shapes, transposes, alpha/beta & NaN-C beta=0 */
    {
        const int shapes[5][3] = {
            {1, 1, 1}, {11, 7, 13}, {12, 8, 16}, {97, 83, 271}, {260, 140, 180}
        };
        const int tr[2] = {OZAKI_NO_TRANS, OZAKI_TRANS};
        const float alphas[3] = {1.0f, -1.0f, 0.75f};
        const float betas[3]  = {0.0f, 1.0f, -0.5f};
        for (int si = 0; si < 5; ++si) {
            const int M = shapes[si][0], N = shapes[si][1], K = shapes[si][2];
            for (int tai = 0; tai < 2; ++tai) {
                for (int tbi = 0; tbi < 2; ++tbi) {
                    const int ta = tr[tai], tb = tr[tbi];
                    const int a_rows = (ta == OZAKI_NO_TRANS) ? M : K;
                    const int a_cols = (ta == OZAKI_NO_TRANS) ? K : M;
                    const int b_rows = (tb == OZAKI_NO_TRANS) ? K : N;
                    const int b_cols = (tb == OZAKI_NO_TRANS) ? N : K;
                    const int lda = a_rows + 3, ldb = b_rows + 5, ldc = M + 7;
                    float *A = (float *)calloc((size_t)lda * (size_t)a_cols, sizeof(float));
                    float *B = (float *)calloc((size_t)ldb * (size_t)b_cols, sizeof(float));
                    float *C = (float *)calloc((size_t)ldc * (size_t)N, sizeof(float));
                    float *C0 = (float *)calloc((size_t)ldc * (size_t)N, sizeof(float));
                    CHECK(A && B && C && C0, "alloc sgemm test");
                    for (int j = 0; j < a_cols; ++j)
                        for (int i = 0; i < a_rows; ++i)
                            A[(size_t)j * (size_t)lda + (size_t)i] = (float)gen_general_entry(i, j, 0xA01ULL + (uint64_t)si, 0.0).re;
                    for (int j = 0; j < b_cols; ++j)
                        for (int i = 0; i < b_rows; ++i)
                            B[(size_t)j * (size_t)ldb + (size_t)i] = (float)gen_general_entry(i, j, 0xB02ULL + (uint64_t)si, 0.0).re;
                    const float alpha = alphas[(si + tai) % 3];
                    const float beta  = betas[(si + tbi) % 3];
                    for (int j = 0; j < N; ++j) {
                        for (int i = 0; i < M; ++i) {
                            const float v = (beta == 0.0f)
                                ? NAN
                                : (float)gen_general_entry(i, j, 0xC03ULL + (uint64_t)si, 0.0).re;
                            C[(size_t)j * (size_t)ldc + (size_t)i] = v;
                            C0[(size_t)j * (size_t)ldc + (size_t)i] = v;
                        }
                    }
                    CHECK(ozaki_sme_neon_zsolver_fp32_sgemm_for_test(
                              ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc) == 0,
                          "fp32 sgemm failed M=%d N=%d K=%d ta=%d tb=%d", M, N, K, ta, tb);
                    double max_diff = 0.0, max_ref = 0.0;
                    for (int j = 0; j < N; ++j) {
                        for (int i = 0; i < M; ++i) {
                            double sum = 0.0;
                            for (int k = 0; k < K; ++k) {
                                const double av = (ta == OZAKI_NO_TRANS)
                                    ? (double)A[(size_t)k * (size_t)lda + (size_t)i]
                                    : (double)A[(size_t)i * (size_t)lda + (size_t)k];
                                const double bv = (tb == OZAKI_NO_TRANS)
                                    ? (double)B[(size_t)j * (size_t)ldb + (size_t)k]
                                    : (double)B[(size_t)k * (size_t)ldb + (size_t)j];
                                sum += av * bv;
                            }
                            const double ref = (beta == 0.0f)
                                ? ((double)alpha * sum)
                                : ((double)beta * (double)C0[(size_t)j * (size_t)ldc + (size_t)i] + (double)alpha * sum);
                            const double got = (double)C[(size_t)j * (size_t)ldc + (size_t)i];
                            CHECK(isfinite(got), "fp32 sgemm produced non-finite");
                            const double d = fabs(got - ref);
                            if (d > max_diff) max_diff = d;
                            if (fabs(ref) > max_ref) max_ref = fabs(ref);
                        }
                    }
                    const double bound = (max_ref + 1.0) * (double)FLT_EPSILON * (double)(K + 4) * 4.0;
                    CHECK(max_diff <= bound, "fp32 sgemm err %.3e > %.3e (M=%d N=%d K=%d ta=%d tb=%d)",
                          max_diff, bound, M, N, K, ta, tb);
                    /* Wave 2 verification: on large shapes (>= 16 & flops >= 262144),
                     * zsolver_fp32_sgemm MUST match ozaki_cpu_sme_neon_sgemm bit-exact,
                     * and OZAKI_ZSOLVER_FP32_SGEMM_SME=0 fallback must also pass accuracy! */
                    if (M >= 16 && N >= 16 && K >= 16 &&
                        2ULL * (uint64_t)M * (uint64_t)N * (uint64_t)K >= 262144ULL) {
                        float *Csme = (float *)malloc((size_t)ldc * (size_t)N * sizeof(float));
                        float *Cw1  = (float *)malloc((size_t)ldc * (size_t)N * sizeof(float));
                        CHECK(Csme && Cw1, "alloc sgemm wave2 verify");
                        memcpy(Csme, C0, (size_t)ldc * (size_t)N * sizeof(float));
                        memcpy(Cw1,  C0, (size_t)ldc * (size_t)N * sizeof(float));
                        CHECK(ozaki_cpu_sme_neon_sgemm(
                                  OZAKI_COL_MAJOR, ta, tb, M, N, K,
                                  alpha, A, lda, B, ldb, beta, Csme, ldc) == 0,
                              "direct ozaki_cpu_sme_neon_sgemm failed");
                        for (int j = 0; j < N; ++j) {
                            CHECK(memcmp(C + (size_t)j * (size_t)ldc,
                                         Csme + (size_t)j * (size_t)ldc,
                                         (size_t)M * sizeof(float)) == 0,
                                  "Wave 2 zsolver_fp32_sgemm did not match ozaki_cpu_sme_neon_sgemm bit-exact");
                        }
                        setenv("OZAKI_ZSOLVER_FP32_SGEMM_SME", "0", 1);
                        CHECK(ozaki_sme_neon_zsolver_fp32_sgemm_for_test(
                                  ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, Cw1, ldc) == 0,
                              "Wave 1 fallback sgemm failed");
                        unsetenv("OZAKI_ZSOLVER_FP32_SGEMM_SME");
                        double w1_diff = 0.0;
                        for (int j = 0; j < N; ++j) {
                            for (int i = 0; i < M; ++i) {
                                const double d = fabs((double)Cw1[(size_t)j * (size_t)ldc + (size_t)i] -
                                                      (double)C[(size_t)j * (size_t)ldc + (size_t)i]);
                                if (d > w1_diff) w1_diff = d;
                            }
                        }
                        CHECK(w1_diff <= bound, "Wave 1 vs Wave 2 sgemm diff %.3e > %.3e", w1_diff, bound);
                        free(Csme); free(Cw1);
                    }
                    free(A); free(B); free(C); free(C0);
                }
            }
        }
    }

    /* 2. Direct Guarded Planar FP32 LU Panel: normal, tall, wide, 1e+150, 1e-150,
     *    wide-range 1e+-40 reject, singular/zero/NaN/Inf reject (A & ipiv untouched!) */
    {
        const int dims[5][2] = {{17, 13}, {64, 64}, {192, 96}, {1088, 96}, {96, 192}};
        for (int di = 0; di < 5; ++di) {
            const int m = dims[di][0], n = dims[di][1], lda = m + 5;
            const int k_min = (m < n) ? m : n;
            ozaki_complex64_t *A = alloc_aligned_z((size_t)lda * (size_t)n);
            ozaki_complex64_t *A0 = alloc_aligned_z((size_t)lda * (size_t)n);
            int *ipiv = (int *)malloc((size_t)k_min * sizeof(int));
            CHECK(A && A0 && ipiv, "alloc fp32 lu panel test");
            fill_general_colmajor(m, n, A, lda, 0x5100ULL + (uint64_t)di, 1.0);
            memcpy(A0, A, (size_t)lda * (size_t)n * sizeof(*A));
            CHECK(ozaki_sme_neon_zgetrf_panel_fp32_guarded(m, n, A, lda, ipiv) == 0,
                  "fp32 lu panel failed %dx%d", m, n);
            const double ferr_d = compute_zgetrf_factor_err(m, n, A0, lda, A, lda, ipiv);
            const double ferr_f32 = ferr_d * (DBL_EPSILON / (double)FLT_EPSILON);
            printf("  FP32 zgetrf_panel %4dx%-4d | ferr_f32=%.4f (eps_f32)\n", m, n, ferr_f32);
            CHECK(isfinite(ferr_f32) && ferr_f32 < 10.0,
                  "fp32 lu panel %dx%d ferr_f32=%.4f too high", m, n, ferr_f32);
            free(A); free(A0); free(ipiv);
        }

        /* Extreme exponents 1e+150 and 1e-150 (must ACCEPT via power-of-2 scaling!) */
        const double ext_scales[2] = {1e150, 1e-150};
        for (int si = 0; si < 2; ++si) {
            const int m = 256, n = 96, lda = 263;
            ozaki_complex64_t *A = alloc_aligned_z((size_t)lda * (size_t)n);
            ozaki_complex64_t *A0 = alloc_aligned_z((size_t)lda * (size_t)n);
            int *ipiv = (int *)malloc((size_t)n * sizeof(int));
            CHECK(A && A0 && ipiv, "alloc ext fp32 lu");
            fill_general_colmajor(m, n, A, lda, 0x5200ULL + (uint64_t)si, 1.0);
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < m; ++i) {
                    A[(size_t)j * (size_t)lda + (size_t)i].re *= ext_scales[si];
                    A[(size_t)j * (size_t)lda + (size_t)i].im *= ext_scales[si];
                }
            }
            memcpy(A0, A, (size_t)lda * (size_t)n * sizeof(*A));
            CHECK(ozaki_sme_neon_zgetrf_panel_fp32_guarded(m, n, A, lda, ipiv) == 0,
                  "fp32 lu panel extreme scale=%.0e rejected unexpectedly", ext_scales[si]);
            /* Verify scaled back by 1/ext_scales[si] so verifier hypot doesn't overflow/underflow */
            const double inv_s = 1.0 / ext_scales[si];
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < m; ++i) {
                    A0[(size_t)j * (size_t)lda + (size_t)i].re *= inv_s;
                    A0[(size_t)j * (size_t)lda + (size_t)i].im *= inv_s;
                    if (i <= j) {
                        A[(size_t)j * (size_t)lda + (size_t)i].re *= inv_s;
                        A[(size_t)j * (size_t)lda + (size_t)i].im *= inv_s;
                    }
                }
            }
            const double ferr_f32 = compute_zgetrf_factor_err(m, n, A0, lda, A, lda, ipiv) *
                                    (DBL_EPSILON / (double)FLT_EPSILON);
            printf("  FP32 zgetrf_panel 256x96 scale=%.0e | ferr_f32=%.4f\n", ext_scales[si], ferr_f32);
            CHECK(isfinite(ferr_f32) && ferr_f32 < 10.0,
                  "fp32 lu panel scale=%.0e ferr_f32=%.4f", ext_scales[si], ferr_f32);
            free(A); free(A0); free(ipiv);
        }

        /* Rejection guards (wide-range 1e+40/1e-40, singular, zero, NaN, Inf): A & ipiv untouched! */
        {
            const int m = 128, n = 64, lda = 133;
            ozaki_complex64_t *A = alloc_aligned_z((size_t)lda * (size_t)n);
            ozaki_complex64_t *A_snap = alloc_aligned_z((size_t)lda * (size_t)n);
            int *ipiv = (int *)malloc((size_t)n * sizeof(int));
            int *ipiv_snap = (int *)malloc((size_t)n * sizeof(int));
            CHECK(A && A_snap && ipiv && ipiv_snap, "alloc reject fp32 lu");
            for (int i = 0; i < n; ++i) ipiv[i] = -99;
            memcpy(ipiv_snap, ipiv, (size_t)n * sizeof(int));

            /* Unsampled spike (r=3, c=3 is off 64-sample grid -> |exp_max - exp_est| > 16 exact repack!) */
            fill_general_colmajor(m, n, A, lda, 0x5300ULL, 1.0);
            A[3u * (size_t)lda + 3u].re = 1e9;
            A[3u * (size_t)lda + 3u].im = -5e8;
            memcpy(A_snap, A, (size_t)lda * (size_t)n * sizeof(*A));
            CHECK(ozaki_sme_neon_zgetrf_panel_fp32_guarded(m, n, A, lda, ipiv) == 0,
                  "fp32 lu panel should accept unsampled spike via exact repack");
            {
                const double ferr_d = compute_zgetrf_factor_err(m, n, A_snap, lda, A, lda, ipiv);
                const double ferr_f32 = ferr_d * (DBL_EPSILON / (double)FLT_EPSILON);
                CHECK(ferr_f32 <= 2.0, "fp32 lu panel unsampled-spike ferr_f32=%.4f", ferr_f32);
            }
            for (int i = 0; i < n; ++i) ipiv[i] = ipiv_snap[i];

            /* Wide range: row 0..63 ~ 1e+40, row 64..127 ~ 1e-40 => exp diff ~ 266 > 96 */
            fill_general_colmajor(m, n, A, lda, 0x5301ULL, 1.0);
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < m; ++i) {
                    const double s = (i < 64) ? 1e40 : 1e-40;
                    A[(size_t)j * (size_t)lda + (size_t)i].re *= s;
                    A[(size_t)j * (size_t)lda + (size_t)i].im *= s;
                }
            }
            memcpy(A_snap, A, (size_t)lda * (size_t)n * sizeof(*A));
            CHECK(ozaki_sme_neon_zgetrf_panel_fp32_guarded(m, n, A, lda, ipiv) == 1 &&
                  memcmp(A, A_snap, (size_t)lda * (size_t)n * sizeof(*A)) == 0 &&
                  memcmp(ipiv, ipiv_snap, (size_t)n * sizeof(int)) == 0,
                  "fp32 lu panel must reject wide range 1e+-40 leaving A & ipiv untouched");

            /* Singular zero column 37 */
            fill_general_colmajor(m, n, A, lda, 0x5302ULL, 1.0);
            memset(A + 37u * (size_t)lda, 0, (size_t)m * sizeof(*A));
            memcpy(A_snap, A, (size_t)lda * (size_t)n * sizeof(*A));
            CHECK(ozaki_sme_neon_zgetrf_panel_fp32_guarded(m, n, A, lda, ipiv) == 1 &&
                  memcmp(A, A_snap, (size_t)lda * (size_t)n * sizeof(*A)) == 0 &&
                  memcmp(ipiv, ipiv_snap, (size_t)n * sizeof(int)) == 0,
                  "fp32 lu panel must reject singular col leaving A & ipiv untouched");

            /* NaN and Inf */
            fill_general_colmajor(m, n, A, lda, 0x5303ULL, 1.0);
            A[12u * (size_t)lda + 55u].im = NAN;
            memcpy(A_snap, A, (size_t)lda * (size_t)n * sizeof(*A));
            CHECK(ozaki_sme_neon_zgetrf_panel_fp32_guarded(m, n, A, lda, ipiv) == 1 &&
                  memcmp(A, A_snap, (size_t)lda * (size_t)n * sizeof(*A)) == 0 &&
                  memcmp(ipiv, ipiv_snap, (size_t)n * sizeof(int)) == 0,
                  "fp32 lu panel must reject NaN leaving A & ipiv untouched");

            A[12u * (size_t)lda + 55u].im = INFINITY;
            memcpy(A_snap, A, (size_t)lda * (size_t)n * sizeof(*A));
            CHECK(ozaki_sme_neon_zgetrf_panel_fp32_guarded(m, n, A, lda, ipiv) == 1 &&
                  memcmp(A, A_snap, (size_t)lda * (size_t)n * sizeof(*A)) == 0 &&
                  memcmp(ipiv, ipiv_snap, (size_t)n * sizeof(int)) == 0,
                  "fp32 lu panel must reject Inf leaving A & ipiv untouched");

            free(A); free(A_snap); free(ipiv); free(ipiv_snap);
        }
    }

    /* 3. Direct Guarded Planar FP32 Cholesky (zpotrf, zherk, ztrsm_right):
     *    incl. n=160 w_tmp boundary, 1e+-150 scales, NaN-upper preservation, and rejections */
    {
        const int chol_ns[3] = {64, 160, 192};
        const double chol_scales[3] = {1.0, 1e150, 1e-150};
        for (int ci = 0; ci < 3; ++ci) {
            const int n = chol_ns[ci], lda = n + 7;
            const double sc = chol_scales[ci];
            const double sqrt_sc = sqrt(sc);
            ozaki_complex64_t *A = alloc_aligned_z((size_t)lda * (size_t)n);
            ozaki_complex64_t *A0 = alloc_aligned_z((size_t)lda * (size_t)n);
            ozaki_complex64_t *A_up = alloc_aligned_z((size_t)lda * (size_t)n);
            CHECK(A && A0 && A_up, "alloc fp32 chol test");
            fill_hpd_colmajor(n, A, lda, 0x5400ULL + (uint64_t)ci, 1.0);
            memcpy(A0, A, (size_t)lda * (size_t)n * sizeof(*A));
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    if (i < j) {
                        A[(size_t)j * (size_t)lda + (size_t)i] = nan_canary;
                    } else {
                        A[(size_t)j * (size_t)lda + (size_t)i].re *= sc;
                        A[(size_t)j * (size_t)lda + (size_t)i].im *= sc;
                    }
                }
            }
            memcpy(A_up, A, (size_t)lda * (size_t)n * sizeof(*A));
            CHECK(ozaki_sme_neon_zpotrf_lower_fp32_guarded(n, A, lda) == 0,
                  "fp32 zpotrf failed n=%d scale=%.0e", n, sc);
            for (int j = 0; j < n; ++j) {
                const ozaki_complex64_t d = A[(size_t)j * (size_t)lda + (size_t)j];
                CHECK(d.re > 0.0 && isfinite(d.re) && d.im == 0.0,
                      "fp32 zpotrf diag invalid n=%d j=%d", n, j);
                for (int i = 0; i < j; ++i) {
                    CHECK(memcmp(&A[(size_t)j * (size_t)lda + (size_t)i],
                                 &A_up[(size_t)j * (size_t)lda + (size_t)i],
                                 sizeof(*A)) == 0,
                          "fp32 zpotrf corrupted strict upper (%d,%d)", i, j);
                }
                for (int i = j; i < n; ++i) {
                    A[(size_t)j * (size_t)lda + (size_t)i].re /= sqrt_sc;
                    A[(size_t)j * (size_t)lda + (size_t)i].im /= sqrt_sc;
                }
            }
            const double ferr_f32 = compute_zpotrf_factor_err(n, A0, lda, A, lda) *
                                    (DBL_EPSILON / (double)FLT_EPSILON);
            printf("  FP32 zpotrf_lower n=%-3d scale=%.0e | ferr_f32=%.4f\n", n, sc, ferr_f32);
            CHECK(isfinite(ferr_f32) && ferr_f32 < 10.0,
                  "fp32 zpotrf n=%d scale=%.0e ferr_f32=%.4f", n, sc, ferr_f32);
            free(A); free(A0); free(A_up);
        }

        /* Guarded FP32 ZHERK + ZTRSM_RIGHT with NaN-upper preservation & rejection checks */
        {
            const int n = 131, k = 73, m = 197;
            const int lda = n + 5, ldc = n + 7, ldb = m + 3;
            ozaki_complex64_t *A = alloc_aligned_z((size_t)lda * (size_t)k);
            ozaki_complex64_t *C1 = alloc_aligned_z((size_t)ldc * (size_t)n);
            ozaki_complex64_t *C2 = alloc_aligned_z((size_t)ldc * (size_t)n);
            ozaki_complex64_t *L = alloc_aligned_z((size_t)ldc * (size_t)n);
            ozaki_complex64_t *B1 = alloc_aligned_z((size_t)ldb * (size_t)n);
            ozaki_complex64_t *B2 = alloc_aligned_z((size_t)ldb * (size_t)n);
            CHECK(A && C1 && C2 && L && B1 && B2, "alloc fp32 herk/trsm test");
            fill_general_colmajor(n, k, A, lda, 0x5501ULL, 1.0);
            fill_hpd_colmajor(n, C1, ldc, 0x5502ULL, 1.0);
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < j; ++i)
                    C1[(size_t)j * (size_t)ldc + (size_t)i] = nan_canary;
            memcpy(C2, C1, (size_t)ldc * (size_t)n * sizeof(*C1));

            CHECK(ozaki_sme_neon_zherk_lower_fp32_guarded(n, k, -1.0, A, lda, 1.0, C1, ldc) == 0,
                  "fp32 zherk failed");
            CHECK(ozaki_sme_neon_zherk_lower(n, k, -1.0, A, lda, 1.0, C2, ldc) == 0,
                  "fp64 zherk ref failed");
            double max_d = 0.0, max_r = 0.0;
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < j; ++i) {
                    CHECK(memcmp(&C1[(size_t)j * (size_t)ldc + (size_t)i],
                                 &C2[(size_t)j * (size_t)ldc + (size_t)i],
                                 sizeof(*C1)) == 0,
                          "fp32 zherk corrupted strict upper (%d,%d)", i, j);
                }
                for (int i = j; i < n; ++i) {
                    const double d = z_cabs(z_sub(C1[(size_t)j * (size_t)ldc + (size_t)i],
                                                  C2[(size_t)j * (size_t)ldc + (size_t)i]));
                    const double r = z_cabs(C2[(size_t)j * (size_t)ldc + (size_t)i]);
                    if (d > max_d) max_d = d;
                    if (r > max_r) max_r = r;
                }
            }
            CHECK(max_d <= max_r * (double)FLT_EPSILON * (double)k * 4.0,
                  "fp32 zherk err %.3e too large", max_d);

            /* ZTRSM_RIGHT: factor L via FP64 zpotrf, poison upper L with NaN, compare FP32 vs FP64 */
            fill_hpd_colmajor(n, L, ldc, 0x5503ULL, 1.0);
            CHECK(ozaki_sme_neon_zpotrf_lower(n, L, ldc) == 0, "zpotrf ref for trsm");
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < j; ++i)
                    L[(size_t)j * (size_t)ldc + (size_t)i] = nan_canary;
            fill_general_colmajor(m, n, B1, ldb, 0x5504ULL, 1.0);
            memcpy(B2, B1, (size_t)ldb * (size_t)n * sizeof(*B1));
            CHECK(ozaki_sme_neon_ztrsm_right_lower_conjtrans_fp32_guarded(m, n, L, ldc, B1, ldb) == 0,
                  "fp32 ztrsm_right failed");
            CHECK(ozaki_sme_neon_ztrsm_right_lower_conjtrans(m, n, L, ldc, B2, ldb) == 0,
                  "fp64 ztrsm_right ref failed");
            max_d = 0.0; max_r = 0.0;
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < m; ++i) {
                    const double d = z_cabs(z_sub(B1[(size_t)j * (size_t)ldb + (size_t)i],
                                                  B2[(size_t)j * (size_t)ldb + (size_t)i]));
                    const double r = z_cabs(B2[(size_t)j * (size_t)ldb + (size_t)i]);
                    if (d > max_d) max_d = d;
                    if (r > max_r) max_r = r;
                }
            }
            CHECK(max_d <= max_r * (double)FLT_EPSILON * (double)n * 8.0,
                  "fp32 ztrsm_right err %.3e too large", max_d);

            /* Rejection: non-real diag in zpotrf must reject leaving matrix untouched */
            fill_hpd_colmajor(n, C1, ldc, 0x5505ULL, 1.0);
            C1[20u * (size_t)ldc + 20u].im = 0.5;
            memcpy(C2, C1, (size_t)ldc * (size_t)n * sizeof(*C1));
            CHECK(ozaki_sme_neon_zpotrf_lower_fp32_guarded(n, C1, ldc) == 1 &&
                  memcmp(C1, C2, (size_t)ldc * (size_t)n * sizeof(*C1)) == 0,
                  "fp32 zpotrf must reject Im(diag)!=0 leaving A untouched");

            /* Rejection: wide-range 1e+-40 in B must reject leaving B untouched */
            memcpy(B2, B1, (size_t)ldb * (size_t)n * sizeof(*B1));
            B1[0] = (ozaki_complex64_t){1e40, 0.0};
            B1[1] = (ozaki_complex64_t){1e-40, 0.0};
            memcpy(B2, B1, (size_t)ldb * (size_t)n * sizeof(*B1));
            CHECK(ozaki_sme_neon_ztrsm_right_lower_conjtrans_fp32_guarded(m, n, L, ldc, B1, ldb) == 1 &&
                  memcmp(B1, B2, (size_t)ldb * (size_t)n * sizeof(*B1)) == 0,
                  "fp32 ztrsm_right must reject wide range leaving B untouched");

            free(A); free(C1); free(C2); free(L); free(B1); free(B2);
        }
    }

    /* 4. End-to-End ZGESV_IR & ZPOSV_IR Gating, Extreme Exponents (1e+-150), Wide-Range
     *    (1e+-40), Ill-Conditioned (kappa=1e4/1e8/1e12), Direct Strict-Disable & CPU-Only Fallback */
    {
        const int n = 256;
        ozaki_complex64_t *A = alloc_aligned_z((size_t)n * (size_t)n);
        ozaki_complex64_t *A_save = alloc_aligned_z((size_t)n * (size_t)n);
        ozaki_complex64_t *B = alloc_aligned_z((size_t)n * 2u);
        ozaki_complex64_t *B0 = alloc_aligned_z((size_t)n * 2u);
        int *ipiv = (int *)malloc((size_t)n * sizeof(int));
        CHECK(A && A_save && B && B0 && ipiv, "alloc R5 IR stress");

        /* 4a. Direct zgetrf/zpotrf MUST NEVER invoke FP32 panels even if env vars are ON! */
        setenv("OZAKI_ZGETRF_FP32_PANEL", "1", 1);
        setenv("OZAKI_ZPOTRF_FP32_CPU", "1", 1);
        uint64_t la = 0, lc = 0, lr = 0, ca = 0, cc = 0, cr = 0;
        ozaki_zsolver_fp32_stats_for_test(NULL, NULL, NULL, NULL, NULL, NULL, 1);
        ozaki_zsolver_options_t dopt;
        ozaki_zsolver_options_init(&dopt);
        dopt.s = 9; dopt.nb = 64; dopt.gpu_min_trailing = 64;
        int dinfo = 0;
        fill_general_colmajor(n, n, A, n, 0x6001ULL, 1.0);
        CHECK(ozaki_metal_zgetrf(ctx, n, n, A, n, ipiv, &dopt, &dinfo, NULL) == 0, "direct zgetrf");
        fill_hpd_colmajor(n, A, n, 0x6002ULL, 1.0);
        CHECK(ozaki_metal_zpotrf(ctx, n, A, n, &dopt, &dinfo, NULL) == 0, "direct zpotrf");
        ozaki_zsolver_fp32_stats_for_test(&la, &lc, &lr, &ca, &cc, &cr, 1);
        CHECK(la == 0 && ca == 0,
              "direct zgetrf/zpotrf must NEVER attempt FP32 panels (got lu_att=%llu chol_att=%llu)",
              (unsigned long long)la, (unsigned long long)ca);

        /* IR with s_factor=14 (>=13) MUST NEVER invoke FP32 panels even with env=1! */
        ozaki_zir_options_t iro;
        ozaki_zir_options_init(&iro);
        iro.s_factor = 14; iro.s_fallback = 18;
        iro.solver_opts.nb = 64; iro.solver_opts.gpu_min_trailing = 64;
        fill_general_colmajor(n, n, A, n, 0x6003ULL, 1.0);
        make_rhs(n, 2, B, n, 0x6004ULL);
        CHECK(ozaki_metal_zgesv_ir(ctx, n, 2, A, n, B, n, &iro, NULL) == 0, "zgesv_ir s=14");
        fill_hpd_colmajor(n, A, n, 0x6005ULL, 1.0);
        make_rhs(n, 2, B, n, 0x6006ULL);
        CHECK(ozaki_metal_zposv_ir(ctx, n, 2, A, n, B, n, &iro, NULL) == 0, "zposv_ir s=14");
        ozaki_zsolver_fp32_stats_for_test(&la, &lc, &lr, &ca, &cc, &cr, 1);
        CHECK(la == 0 && ca == 0,
              "IR s>=13 must NEVER attempt FP32 panels (got lu_att=%llu chol_att=%llu)",
              (unsigned long long)la, (unsigned long long)ca);

        /* IR with s_factor=11..12: env=1 forces FP32 panels, while auto preserves full FP64! */
        iro.s_factor = 11;
        fill_general_colmajor(n, n, A, n, 0x6007ULL, 1.0);
        make_rhs(n, 2, B, n, 0x6008ULL);
        CHECK(ozaki_metal_zgesv_ir(ctx, n, 2, A, n, B, n, &iro, NULL) == 0, "zgesv_ir s=11 env=1");
        fill_hpd_colmajor(n, A, n, 0x6009ULL, 1.0);
        make_rhs(n, 2, B, n, 0x600AULL);
        CHECK(ozaki_metal_zposv_ir(ctx, n, 2, A, n, B, n, &iro, NULL) == 0, "zposv_ir s=11 env=1");
        ozaki_zsolver_fp32_stats_for_test(&la, &lc, &lr, &ca, &cc, &cr, 1);
        CHECK(lc > 0 && cc > 0,
              "IR s=11 with env=1 should accept FP32 panels (got lu_acc=%llu chol_acc=%llu)",
              (unsigned long long)lc, (unsigned long long)cc);
        unsetenv("OZAKI_ZGETRF_FP32_PANEL");
        unsetenv("OZAKI_ZPOTRF_FP32_CPU");

        fill_general_colmajor(n, n, A, n, 0x6007ULL, 1.0);
        make_rhs(n, 2, B, n, 0x6008ULL);
        CHECK(ozaki_metal_zgesv_ir(ctx, n, 2, A, n, B, n, &iro, NULL) == 0, "zgesv_ir s=11 auto");
        fill_hpd_colmajor(n, A, n, 0x6009ULL, 1.0);
        make_rhs(n, 2, B, n, 0x600AULL);
        CHECK(ozaki_metal_zposv_ir(ctx, n, 2, A, n, B, n, &iro, NULL) == 0, "zposv_ir s=11 auto");
        ozaki_zsolver_fp32_stats_for_test(&la, &lc, &lr, &ca, &cc, &cr, 1);
        CHECK(la == 0 && ca == 0,
              "IR s=11 in auto mode must keep FP64 panels (got lu_att=%llu chol_att=%llu)",
              (unsigned long long)la, (unsigned long long)ca);

        /* 4b. Extreme exponents 1e+150 and 1e-150 in ZGESV_IR & ZPOSV_IR (NaN-upper!) */
        const double ir_ext[2] = {1e150, 1e-150};
        for (int ei = 0; ei < 2; ++ei) {
            const double sc = ir_ext[ei];
            ozaki_zir_options_init(&iro);
            iro.s_factor = 9; iro.s_fallback = 18;
            iro.solver_opts.nb = 64; iro.solver_opts.gpu_min_trailing = 64;

            /* ZGESV_IR */
            fill_general_colmajor(n, n, A, n, 0x6100ULL + (uint64_t)ei, 1.0);
            for (int k = 0; k < n * n; ++k) { A[k].re *= sc; A[k].im *= sc; }
            memcpy(A_save, A, (size_t)n * (size_t)n * sizeof(*A));
            make_rhs(n, 2, B, n, 0x6110ULL + (uint64_t)ei);
            for (int k = 0; k < n * 2; ++k) { B[k].re *= sc; B[k].im *= sc; }
            ozaki_zsolver_fp32_stats_for_test(NULL, NULL, NULL, NULL, NULL, NULL, 1);
            ozaki_zir_info_t info_g = {0};
            CHECK(ozaki_metal_zgesv_ir(ctx, n, 2, A, n, B, n, &iro, &info_g) == 0,
                  "zgesv_ir ext=%.0e failed", sc);
            ozaki_zsolver_fp32_stats_for_test(&la, &lc, &lr, &ca, &cc, &cr, 1);
            CHECK(lc > 0 && info_g.fell_back_full_s == 0 &&
                  isfinite(info_g.final_hpl_err) && info_g.final_hpl_err <= 0.01 &&
                  memcmp(A, A_save, (size_t)n * (size_t)n * sizeof(*A)) == 0,
                  "zgesv_ir ext=%.0e failed acc=%llu fb=%d hpl=%.5f",
                  sc, (unsigned long long)lc, info_g.fell_back_full_s, info_g.final_hpl_err);
            printf("  ZGESV_IR ext=%.0e n=%d | fp32_acc=%llu it=%d fb=%d hpl=%.5f\n",
                   sc, n, (unsigned long long)lc, info_g.iterations, info_g.fell_back_full_s,
                   info_g.final_hpl_err);

            /* ZPOSV_IR with NaN-poisoned strict upper triangle! */
            fill_hpd_colmajor(n, A, n, 0x6120ULL + (uint64_t)ei, 1.0);
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    if (i < j) A[(size_t)j * (size_t)n + (size_t)i] = nan_canary;
                    else {
                        A[(size_t)j * (size_t)n + (size_t)i].re *= sc;
                        A[(size_t)j * (size_t)n + (size_t)i].im *= sc;
                    }
                }
            }
            memcpy(A_save, A, (size_t)n * (size_t)n * sizeof(*A));
            make_rhs(n, 2, B, n, 0x6130ULL + (uint64_t)ei);
            for (int k = 0; k < n * 2; ++k) { B[k].re *= sc; B[k].im *= sc; }
            ozaki_zsolver_fp32_stats_for_test(NULL, NULL, NULL, NULL, NULL, NULL, 1);
            ozaki_zir_info_t info_p = {0};
            CHECK(ozaki_metal_zposv_ir(ctx, n, 2, A, n, B, n, &iro, &info_p) == 0,
                  "zposv_ir ext=%.0e failed", sc);
            ozaki_zsolver_fp32_stats_for_test(&la, &lc, &lr, &ca, &cc, &cr, 1);
            CHECK(cc > 0 && info_p.fell_back_full_s == 0 &&
                  isfinite(info_p.final_hpl_err) && info_p.final_hpl_err <= 0.01 &&
                  memcmp(A, A_save, (size_t)n * (size_t)n * sizeof(*A)) == 0,
                  "zposv_ir ext=%.0e failed acc=%llu fb=%d hpl=%.5f",
                  sc, (unsigned long long)cc, info_p.fell_back_full_s, info_p.final_hpl_err);
            printf("  ZPOSV_IR ext=%.0e n=%d | fp32_acc=%llu it=%d fb=%d hpl=%.5f\n",
                   sc, n, (unsigned long long)cc, info_p.iterations, info_p.fell_back_full_s,
                   info_p.final_hpl_err);
        }

        /* 4c. Wide-range 1e+40 / 1e-40 interleaved block-diagonal: MUST reject FP32 panel cleanly
         *     and converge to HPL <= 0.01 via exact FP64 panel fallback! */
        {
            ozaki_zir_options_init(&iro);
            iro.s_factor = 9; iro.s_fallback = 18;
            iro.solver_opts.nb = 64; iro.solver_opts.gpu_min_trailing = 64;

            /* Block-diagonal: even indices scaled 1e+40, odd indices scaled 1e-40 */
            memset(A, 0, (size_t)n * (size_t)n * sizeof(*A));
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    if ((i & 1) == (j & 1)) {
                        ozaki_complex64_t v = gen_general_entry(i, j, 0x6201ULL, 1.0);
                        if (i == j) v.re += 20.0;
                        const double sc = ((i & 1) == 0) ? 1e40 : 1e-40;
                        A[(size_t)j * (size_t)n + (size_t)i] = (ozaki_complex64_t){v.re * sc, v.im * sc};
                    }
                }
            }
            memcpy(A_save, A, (size_t)n * (size_t)n * sizeof(*A));
            for (int r = 0; r < 2; ++r) {
                for (int i = 0; i < n; ++i) {
                    ozaki_complex64_t v = gen_general_entry(i, r, 0x6202ULL, 1.0);
                    const double sc = ((i & 1) == 0) ? 1e40 : 1e-40;
                    B[(size_t)r * (size_t)n + (size_t)i] = (ozaki_complex64_t){v.re * sc, v.im * sc};
                }
            }
            ozaki_zsolver_fp32_stats_for_test(NULL, NULL, NULL, NULL, NULL, NULL, 1);
            ozaki_zir_info_t info_wg = {0};
            CHECK(ozaki_metal_zgesv_ir(ctx, n, 2, A, n, B, n, &iro, &info_wg) == 0,
                  "zgesv_ir wide 1e+-40 failed");
            ozaki_zsolver_fp32_stats_for_test(&la, &lc, &lr, &ca, &cc, &cr, 1);
            CHECK(lr > 0 && isfinite(info_wg.final_hpl_err) && info_wg.final_hpl_err <= 0.01 &&
                  memcmp(A, A_save, (size_t)n * (size_t)n * sizeof(*A)) == 0,
                  "zgesv_ir wide 1e+-40 expected rej>0 & hpl<=0.01 (got rej=%llu hpl=%.5f)",
                  (unsigned long long)lr, info_wg.final_hpl_err);
            printf("  ZGESV_IR wide 1e+-40 n=%d | fp32_rej=%llu it=%d fb=%d hpl=%.5f\n",
                   n, (unsigned long long)lr, info_wg.iterations, info_wg.fell_back_full_s,
                   info_wg.final_hpl_err);

            /* HPD block-diagonal 1e+40 / 1e-40 with NaN-poisoned strict upper triangle! */
            memset(A, 0, (size_t)n * (size_t)n * sizeof(*A));
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    if (i < j) {
                        A[(size_t)j * (size_t)n + (size_t)i] = nan_canary;
                    } else if ((i & 1) == (j & 1)) {
                        ozaki_complex64_t v = gen_hpd_entry(n, i, j, 0x6203ULL, 1.0);
                        const double sc = ((i & 1) == 0) ? 1e40 : 1e-40;
                        A[(size_t)j * (size_t)n + (size_t)i] = (ozaki_complex64_t){v.re * sc, v.im * sc};
                    }
                }
            }
            memcpy(A_save, A, (size_t)n * (size_t)n * sizeof(*A));
            for (int r = 0; r < 2; ++r) {
                for (int i = 0; i < n; ++i) {
                    ozaki_complex64_t v = gen_general_entry(i, r, 0x6204ULL, 1.0);
                    const double sc = ((i & 1) == 0) ? 1e40 : 1e-40;
                    B[(size_t)r * (size_t)n + (size_t)i] = (ozaki_complex64_t){v.re * sc, v.im * sc};
                }
            }
            ozaki_zsolver_fp32_stats_for_test(NULL, NULL, NULL, NULL, NULL, NULL, 1);
            ozaki_zir_info_t info_wp = {0};
            CHECK(ozaki_metal_zposv_ir(ctx, n, 2, A, n, B, n, &iro, &info_wp) == 0,
                  "zposv_ir wide 1e+-40 failed");
            ozaki_zsolver_fp32_stats_for_test(&la, &lc, &lr, &ca, &cc, &cr, 1);
            CHECK(cr > 0 && isfinite(info_wp.final_hpl_err) && info_wp.final_hpl_err <= 0.01 &&
                  memcmp(A, A_save, (size_t)n * (size_t)n * sizeof(*A)) == 0,
                  "zposv_ir wide 1e+-40 expected rej>0 & hpl<=0.01 (got rej=%llu hpl=%.5f)",
                  (unsigned long long)cr, info_wp.final_hpl_err);
            printf("  ZPOSV_IR wide 1e+-40 n=%d | fp32_rej=%llu it=%d fb=%d hpl=%.5f\n",
                   n, (unsigned long long)cr, info_wp.iterations, info_wp.fell_back_full_s,
                   info_wp.final_hpl_err);
        }

        /* 4d. Unitary-rotated kappa=1e4, 1e8, 1e12 stress (with NaN-upper for ZPOSV_IR)
         *     + CPU-only trailing_gpu_calls==0 fallback recovery check! */
        {
            const double kappas[3] = {1e4, 1e8, 1e12};
            const double inv_sqrt_n = 1.0 / sqrt((double)n);
            ozaki_complex64_t *U = alloc_aligned_z((size_t)n * (size_t)n);
            ozaki_complex64_t *V = alloc_aligned_z((size_t)n * (size_t)n);
            ozaki_complex64_t *US = alloc_aligned_z((size_t)n * (size_t)n);
            CHECK(U && V && US, "alloc unitary R5");
            for (int ki = 0; ki < 3; ++ki) {
                const double kappa = kappas[ki];
                for (int j = 0; j < n; ++j) {
                    const double tu = 0.031 * (double)j + 0.17, tv = 0.047 * (double)j + 0.23;
                    const double cu = cos(tu), su = sin(tu), cv = cos(tv), sv = sin(tv);
                    const double sig = pow(kappa, -(double)j / (double)(n - 1));
                    for (int i = 0; i < n; ++i) {
                        const double sgn = (__builtin_popcount((unsigned)(i & j)) & 1) ? -inv_sqrt_n : inv_sqrt_n;
                        const double pi = 0.023 * (double)i;
                        const double cp = cos(pi), sp = sin(pi);
                        const double ur = sgn * (cp * cu - sp * su), ui = sgn * (cp * su + sp * cu);
                        U[(size_t)j * (size_t)n + (size_t)i] = (ozaki_complex64_t){ur, ui};
                        US[(size_t)j * (size_t)n + (size_t)i] = (ozaki_complex64_t){ur * sig, ui * sig};
                        V[(size_t)j * (size_t)n + (size_t)i] = (ozaki_complex64_t){sgn * (cp * cv + sp * sv), sgn * (cp * sv - sp * cv)};
                    }
                }
                /* HPD with NaN-upper */
                CHECK(ozaki_sme_neon_zgemm(OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_CONJ_TRANS,
                                           n, n, n, (ozaki_complex64_t){1.0, 0.0}, US, n, U, n,
                                           (ozaki_complex64_t){0.0, 0.0}, A, n) == 0, "build R5 HPD");
                for (int j = 0; j < n; ++j) {
                    A[(size_t)j * (size_t)n + (size_t)j].im = 0.0;
                    for (int i = 0; i < j; ++i) A[(size_t)j * (size_t)n + (size_t)i] = nan_canary;
                }
                memcpy(A_save, A, (size_t)n * (size_t)n * sizeof(*A));
                make_rhs(n, 2, B, n, 0x6300ULL + (uint64_t)ki);
                memcpy(B0, B, (size_t)n * 2u * sizeof(*B));
                ozaki_zir_options_init(&iro);
                iro.s_factor = 9; iro.s_fallback = 18;
                iro.solver_opts.nb = 64; iro.solver_opts.gpu_min_trailing = 64;
                ozaki_zir_info_t ip = {0};
                CHECK(ozaki_metal_zposv_ir(ctx, n, 2, A, n, B, n, &iro, &ip) == 0 &&
                      isfinite(ip.final_hpl_err) && ip.final_hpl_err <= 0.01 &&
                      memcmp(A, A_save, (size_t)n * (size_t)n * sizeof(*A)) == 0,
                      "R5 zposv_ir unitary kappa=%.0e failed hpl=%.5f fb=%d",
                      kappa, ip.final_hpl_err, ip.fell_back_full_s);
                if (ki == 2) CHECK(ip.fell_back_full_s == 1 && ip.used_s_factor == 18,
                                   "R5 zposv_ir kappa=1e12 expected fb=1 used_s=18");

                /* General */
                CHECK(ozaki_sme_neon_zgemm(OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_CONJ_TRANS,
                                           n, n, n, (ozaki_complex64_t){1.0, 0.0}, US, n, V, n,
                                           (ozaki_complex64_t){0.0, 0.0}, A, n) == 0, "build R5 gen");
                memcpy(A_save, A, (size_t)n * (size_t)n * sizeof(*A));
                memcpy(B, B0, (size_t)n * 2u * sizeof(*B));
                ozaki_zir_info_t ig = {0};
                CHECK(ozaki_metal_zgesv_ir(ctx, n, 2, A, n, B, n, &iro, &ig) == 0 &&
                      isfinite(ig.final_hpl_err) && ig.final_hpl_err <= 0.01 &&
                      memcmp(A, A_save, (size_t)n * (size_t)n * sizeof(*A)) == 0,
                      "R5 zgesv_ir unitary kappa=%.0e failed hpl=%.5f fb=%d",
                      kappa, ig.final_hpl_err, ig.fell_back_full_s);
                if (ki == 2) {
                    CHECK(ig.fell_back_full_s == 1 && ig.used_s_factor == 18,
                          "R5 zgesv_ir kappa=1e12 expected fb=1 used_s=18");
                    /* Also verify CPU-only trailing_gpu_calls==0 STILL triggers FP64 fallback when FP32 panel ran! */
                    ozaki_zir_options_t iro_cpu = iro;
                    iro_cpu.solver_opts.trailing_backend = OZAKI_BACKEND_CPU_NEON;
                    memcpy(B, B0, (size_t)n * 2u * sizeof(*B));
                    ozaki_zir_info_t ig_cpu = {0};
                    CHECK(ozaki_metal_zgesv_ir(ctx, n, 2, A, n, B, n, &iro_cpu, &ig_cpu) == 0 &&
                          ig_cpu.fell_back_full_s == 1 && ig_cpu.used_s_factor == 18 &&
                          isfinite(ig_cpu.final_hpl_err) && ig_cpu.final_hpl_err <= 0.01,
                          "R5 zgesv_ir CPU-only kappa=1e12 must fallback to FP64 (fb=%d hpl=%.5f)",
                          ig_cpu.fell_back_full_s, ig_cpu.final_hpl_err);
                }
                printf("  R5 unitary kappa=%.0e n=%d | ZPOSV(it=%d fb=%d hpl=%.5f) ZGESV(it=%d fb=%d hpl=%.5f)\n",
                       kappa, n, ip.iterations, ip.fell_back_full_s, ip.final_hpl_err,
                       ig.iterations, ig.fell_back_full_s, ig.final_hpl_err);
            }
            free(U); free(V); free(US);
        }

        /* 4e. Env knob check: OZAKI_ZPOTRF_FP32_CPU={0, 2} */
        {
            fill_hpd_colmajor(n, A, n, 0x6401ULL, 1.0);
            make_rhs(n, 2, B, n, 0x6402ULL);
            ozaki_zir_options_init(&iro);
            iro.s_factor = 9; iro.s_fallback = 18;
            iro.solver_opts.nb = 64; iro.solver_opts.gpu_min_trailing = 64;

            setenv("OZAKI_ZPOTRF_FP32_CPU", "0", 1);
            ozaki_zsolver_fp32_stats_for_test(NULL, NULL, NULL, NULL, NULL, NULL, 1);
            ozaki_zir_info_t i0 = {0};
            CHECK(ozaki_metal_zposv_ir(ctx, n, 2, A, n, B, n, &iro, &i0) == 0 &&
                  i0.final_hpl_err <= 0.01, "zposv_ir FP32_CPU=0 failed");
            ozaki_zsolver_fp32_stats_for_test(&la, &lc, &lr, &ca, &cc, &cr, 1);
            CHECK(ca == 0, "FP32_CPU=0 should have chol_att==0 got %llu", (unsigned long long)ca);

            setenv("OZAKI_ZPOTRF_FP32_CPU", "2", 1);
            make_rhs(n, 2, B, n, 0x6402ULL);
            ozaki_zir_info_t i2 = {0};
            CHECK(ozaki_metal_zposv_ir(ctx, n, 2, A, n, B, n, &iro, &i2) == 0 &&
                  i2.final_hpl_err <= 0.01, "zposv_ir FP32_CPU=2 failed");
            ozaki_zsolver_fp32_stats_for_test(&la, &lc, &lr, &ca, &cc, &cr, 1);
            CHECK(cc > 0, "FP32_CPU=2 should have chol_acc>0 got %llu", (unsigned long long)cc);
            unsetenv("OZAKI_ZPOTRF_FP32_CPU");
        }

        free(A); free(A_save); free(B); free(B0); free(ipiv);
    }
    printf("  PASS\n");
}

/* ============================================================================
 * Round 8 Tests: Column-Split L1D-Hot Fast ZTRSM + Left-Looking ZPOTRS +
 * Complex FGMRES-IR & PCG-IR (OZAKI_IR_KRYLOV = 0..3, zero RHS, 1e+-150, kappa)
 * ============================================================================ */

static void test_round8_krylov_zir_and_fast_ztrsm(ozaki_metal_ctx_t *ctx) {
    printf("[TEST] Round 8 Column-Split Fast ZTRSM + Left-Looking ZPOTRS + Complex FGMRES-IR / PCG-IR...\n");
    const ozaki_complex64_t nan_canary = {NAN, NAN};

    /* 1. Fast ZGETRS / ZPOTRS at N >= 1024 (exercises column-split L1D-hot & left-looking L^H) */
    {
        const int ns[2] = {1025, 1537};
        const char *nb_vals[2] = {"128", "288"};
        for (int ni = 0; ni < 2; ++ni) {
            const int n = ns[ni];
            const int lda = n + 7;
            const int nrhs = (ni == 0) ? 1 : 3;
            ozaki_complex64_t *A = alloc_aligned_z((size_t)lda * (size_t)n);
            ozaki_complex64_t *B = alloc_aligned_z((size_t)lda * (size_t)nrhs);
            ozaki_complex64_t *B0 = alloc_aligned_z((size_t)lda * (size_t)nrhs);
            int *ipiv = (int *)malloc((size_t)n * sizeof(int));
            CHECK(A && B && B0 && ipiv, "alloc R8 fast ztrsm");

            /* General LU + fast zgetrs across nb=128 and nb=288 */
            fill_general_colmajor(n, n, A, lda, 0x8010ULL + (uint64_t)ni, 1.0);
            ozaki_zsolver_options_t opt;
            ozaki_zsolver_options_init(&opt);
            opt.s = 18;
            opt.nb = 128;
            opt.gpu_min_trailing = 256;
            int info = 0;
            CHECK(ozaki_metal_zgetrf(ctx, n, n, A, lda, ipiv, &opt, &info, NULL) == 0 && info == 0,
                  "R8 zgetrf n=%d failed info=%d", n, info);
            make_rhs(n, nrhs, B0, lda, 0x8020ULL + (uint64_t)ni);
            for (int bi = 0; bi < 2; ++bi) {
                setenv("OZAKI_ZFAST_TRSM_NB", nb_vals[bi], 1);
                memcpy(B, B0, (size_t)lda * (size_t)nrhs * sizeof(*B));
                CHECK(ozaki_metal_zgetrs(n, nrhs, A, lda, ipiv, B, lda) == 0,
                      "R8 zgetrs n=%d nb=%s failed", n, nb_vals[bi]);
                const double hpl = compute_hpl_backward_error_gen(
                    false, n, nrhs, B, lda, B0, lda, 0x8010ULL + (uint64_t)ni, 1.0);
                CHECK(isfinite(hpl) && hpl <= 0.01,
                      "R8 fast zgetrs n=%d nrhs=%d nb=%s hpl=%.6f > 0.01",
                      n, nrhs, nb_vals[bi], hpl);
            }

            /* HPD Cholesky + left-looking zpotrs with NaN-poisoned strict upper triangle! */
            fill_hpd_colmajor(n, A, lda, 0x8030ULL + (uint64_t)ni, 1.0);
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < j; ++i)
                    A[(size_t)j * (size_t)lda + (size_t)i] = nan_canary;
            CHECK(ozaki_metal_zpotrf(ctx, n, A, lda, &opt, &info, NULL) == 0 && info == 0,
                  "R8 zpotrf n=%d failed info=%d", n, info);
            for (int bi = 0; bi < 2; ++bi) {
                setenv("OZAKI_ZFAST_TRSM_NB", nb_vals[bi], 1);
                memcpy(B, B0, (size_t)lda * (size_t)nrhs * sizeof(*B));
                CHECK(ozaki_metal_zpotrs(n, nrhs, A, lda, B, lda) == 0,
                      "R8 zpotrs n=%d nb=%s failed", n, nb_vals[bi]);
                const double hpl = compute_hpl_backward_error_gen(
                    true, n, nrhs, B, lda, B0, lda, 0x8030ULL + (uint64_t)ni, 1.0);
                CHECK(isfinite(hpl) && hpl <= 0.01,
                      "R8 fast zpotrs n=%d nrhs=%d nb=%s hpl=%.6f > 0.01",
                      n, nrhs, nb_vals[bi], hpl);
            }
            unsetenv("OZAKI_ZFAST_TRSM_NB");
            free(A); free(B); free(B0); free(ipiv);
        }
    }

    /* 2. Complex FGMRES-IR & PCG-IR across OZAKI_IR_KRYLOV = {0, 1, 2, 3} (nrhs == 1) */
    {
        const int n = 256;
        ozaki_complex64_t *A = alloc_aligned_z((size_t)n * (size_t)n);
        ozaki_complex64_t *A_save = alloc_aligned_z((size_t)n * (size_t)n);
        ozaki_complex64_t *B = alloc_aligned_z((size_t)n);
        ozaki_complex64_t *B0 = alloc_aligned_z((size_t)n);
        CHECK(A && A_save && B && B0, "alloc R8 krylov zir");

        const char *kmodes[4] = {"0", "1", "2", "3"};
        for (int mi = 0; mi < 4; ++mi) {
            setenv("OZAKI_IR_KRYLOV", kmodes[mi], 1);
            ozaki_zir_options_t iro;
            ozaki_zir_options_init(&iro);
            iro.s_factor = (mi & 1) ? 8 : 9;
            iro.s_fallback = 18;
            iro.solver_opts.nb = 64;
            iro.solver_opts.gpu_min_trailing = 64;

            /* General ZGESV_IR */
            fill_general_colmajor(n, n, A, n, 0x8100ULL + (uint64_t)mi, 1.0);
            memcpy(A_save, A, (size_t)n * (size_t)n * sizeof(*A));
            make_rhs(n, 1, B0, n, 0x8110ULL + (uint64_t)mi);
            memcpy(B, B0, (size_t)n * sizeof(*B));
            ozaki_zir_info_t ig = {0};
            CHECK(ozaki_metal_zgesv_ir(ctx, n, 1, A, n, B, n, &iro, &ig) == 0 &&
                  ig.fell_back_full_s == 0 &&
                  isfinite(ig.final_hpl_err) && ig.final_hpl_err <= 0.01 &&
                  memcmp(A, A_save, (size_t)n * (size_t)n * sizeof(*A)) == 0,
                  "R8 zgesv_ir krylov=%s s=%d failed fb=%d hpl=%.6f",
                  kmodes[mi], iro.s_factor, ig.fell_back_full_s, ig.final_hpl_err);
            const double hpl_g = compute_hpl_backward_error_gen(
                false, n, 1, B, n, B0, n, 0x8100ULL + (uint64_t)mi, 1.0);
            CHECK(isfinite(hpl_g) && hpl_g <= 0.01,
                  "R8 zgesv_ir krylov=%s verifier hpl=%.6f > 0.01", kmodes[mi], hpl_g);

            /* HPD ZPOSV_IR with NaN strict upper triangle */
            fill_hpd_colmajor(n, A, n, 0x8120ULL + (uint64_t)mi, 1.0);
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < j; ++i)
                    A[(size_t)j * (size_t)n + (size_t)i] = nan_canary;
            memcpy(A_save, A, (size_t)n * (size_t)n * sizeof(*A));
            memcpy(B, B0, (size_t)n * sizeof(*B));
            ozaki_zir_info_t ip = {0};
            CHECK(ozaki_metal_zposv_ir(ctx, n, 1, A, n, B, n, &iro, &ip) == 0 &&
                  ip.fell_back_full_s == 0 &&
                  isfinite(ip.final_hpl_err) && ip.final_hpl_err <= 0.01 &&
                  memcmp(A, A_save, (size_t)n * (size_t)n * sizeof(*A)) == 0,
                  "R8 zposv_ir krylov=%s s=%d failed fb=%d hpl=%.6f",
                  kmodes[mi], iro.s_factor, ip.fell_back_full_s, ip.final_hpl_err);
            const double hpl_p = compute_hpl_backward_error_gen(
                true, n, 1, B, n, B0, n, 0x8120ULL + (uint64_t)mi, 1.0);
            CHECK(isfinite(hpl_p) && hpl_p <= 0.01,
                  "R8 zposv_ir krylov=%s verifier hpl=%.6f > 0.01", kmodes[mi], hpl_p);
            printf("  R8 Krylov=%s s=%d n=%d | ZGESV(it=%d hpl=%.5f) ZPOSV(it=%d hpl=%.5f)\n",
                   kmodes[mi], iro.s_factor, n, ig.iterations, hpl_g, ip.iterations, hpl_p);
        }

        /* 3. Pure Krylov (mode=3) edge cases: zero RHS + extreme scales (1e+150, 1e-150) */
        setenv("OZAKI_IR_KRYLOV", "3", 1);
        ozaki_zir_options_t iro;
        ozaki_zir_options_init(&iro);
        iro.s_factor = 9; iro.s_fallback = 18;
        iro.solver_opts.nb = 64; iro.solver_opts.gpu_min_trailing = 64;

        /* Zero RHS */
        fill_general_colmajor(n, n, A, n, 0x8201ULL, 1.0);
        memset(B, 0, (size_t)n * sizeof(*B));
        ozaki_zir_info_t iz = {0};
        CHECK(ozaki_metal_zgesv_ir(ctx, n, 1, A, n, B, n, &iro, &iz) == 0 && iz.final_hpl_err == 0.0,
              "R8 zgesv_ir pure krylov zero RHS failed hpl=%.6f", iz.final_hpl_err);
        for (int i = 0; i < n; ++i)
            CHECK(B[i].re == 0.0 && B[i].im == 0.0, "R8 zgesv_ir zero RHS nonzero X[%d]", i);

        fill_hpd_colmajor(n, A, n, 0x8202ULL, 1.0);
        memset(B, 0, (size_t)n * sizeof(*B));
        memset(&iz, 0, sizeof(iz));
        CHECK(ozaki_metal_zposv_ir(ctx, n, 1, A, n, B, n, &iro, &iz) == 0 && iz.final_hpl_err == 0.0,
              "R8 zposv_ir pure krylov zero RHS failed hpl=%.6f", iz.final_hpl_err);
        for (int i = 0; i < n; ++i)
            CHECK(B[i].re == 0.0 && B[i].im == 0.0, "R8 zposv_ir zero RHS nonzero X[%d]", i);

        /* Extreme scales 1e+150 and 1e-150 under pure Krylov */
        const double scales[2] = {1e150, 1e-150};
        for (int si = 0; si < 2; ++si) {
            const double sc = scales[si];
            fill_general_colmajor(n, n, A, n, 0x8210ULL + (uint64_t)si, 1.0);
            for (int k = 0; k < n * n; ++k) { A[k].re *= sc; A[k].im *= sc; }
            make_rhs(n, 1, B, n, 0x8220ULL + (uint64_t)si);
            for (int k = 0; k < n; ++k) { B[k].re *= sc; B[k].im *= sc; }
            ozaki_zir_info_t ig = {0};
            CHECK(ozaki_metal_zgesv_ir(ctx, n, 1, A, n, B, n, &iro, &ig) == 0 &&
                  isfinite(ig.final_hpl_err) && ig.final_hpl_err <= 0.01,
                  "R8 zgesv_ir pure krylov scale=%.0e hpl=%.6f", sc, ig.final_hpl_err);

            fill_hpd_colmajor(n, A, n, 0x8230ULL + (uint64_t)si, 1.0);
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    if (i < j) A[(size_t)j * (size_t)n + (size_t)i] = nan_canary;
                    else {
                        A[(size_t)j * (size_t)n + (size_t)i].re *= sc;
                        A[(size_t)j * (size_t)n + (size_t)i].im *= sc;
                    }
                }
            }
            make_rhs(n, 1, B, n, 0x8240ULL + (uint64_t)si);
            for (int k = 0; k < n; ++k) { B[k].re *= sc; B[k].im *= sc; }
            ozaki_zir_info_t ip = {0};
            CHECK(ozaki_metal_zposv_ir(ctx, n, 1, A, n, B, n, &iro, &ip) == 0 &&
                  isfinite(ip.final_hpl_err) && ip.final_hpl_err <= 0.01,
                  "R8 zposv_ir pure krylov scale=%.0e hpl=%.6f", sc, ip.final_hpl_err);
        }

        /* 4. Unitary ill-conditioned kappa=1e6 & 1e12 with nrhs=1 under Krylov=1 and 3 */
        {
            const double kappas[2] = {1e6, 1e12};
            const double inv_sqrt_n = 1.0 / sqrt((double)n);
            ozaki_complex64_t *U = alloc_aligned_z((size_t)n * (size_t)n);
            ozaki_complex64_t *V = alloc_aligned_z((size_t)n * (size_t)n);
            ozaki_complex64_t *US = alloc_aligned_z((size_t)n * (size_t)n);
            CHECK(U && V && US, "alloc R8 unitary");
            for (int ki = 0; ki < 2; ++ki) {
                const double kappa = kappas[ki];
                for (int j = 0; j < n; ++j) {
                    const double tu = 0.037 * (double)j + 0.19, tv = 0.053 * (double)j + 0.29;
                    const double cu = cos(tu), su = sin(tu), cv = cos(tv), sv = sin(tv);
                    const double sig = pow(kappa, -(double)j / (double)(n - 1));
                    for (int i = 0; i < n; ++i) {
                        const double sgn = (__builtin_popcount((unsigned)(i & j)) & 1) ? -inv_sqrt_n : inv_sqrt_n;
                        const double pi = 0.029 * (double)i;
                        const double cp = cos(pi), sp = sin(pi);
                        const double ur = sgn * (cp * cu - sp * su), ui = sgn * (cp * su + sp * cu);
                        U[(size_t)j * (size_t)n + (size_t)i] = (ozaki_complex64_t){ur, ui};
                        US[(size_t)j * (size_t)n + (size_t)i] = (ozaki_complex64_t){ur * sig, ui * sig};
                        V[(size_t)j * (size_t)n + (size_t)i] = (ozaki_complex64_t){sgn * (cp * cv + sp * sv), sgn * (cp * sv - sp * cv)};
                    }
                }
                const char *km2[2] = {"1", "3"};
                for (int mi = 0; mi < 2; ++mi) {
                    setenv("OZAKI_IR_KRYLOV", km2[mi], 1);
                    /* HPD */
                    CHECK(ozaki_sme_neon_zgemm(OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_CONJ_TRANS,
                                               n, n, n, (ozaki_complex64_t){1.0, 0.0}, US, n, U, n,
                                               (ozaki_complex64_t){0.0, 0.0}, A, n) == 0, "R8 unitary HPD");
                    for (int j = 0; j < n; ++j) {
                        A[(size_t)j * (size_t)n + (size_t)j].im = 0.0;
                        for (int i = 0; i < j; ++i) A[(size_t)j * (size_t)n + (size_t)i] = nan_canary;
                    }
                    make_rhs(n, 1, B, n, 0x8300ULL + (uint64_t)ki);
                    ozaki_zir_info_t ip = {0};
                    CHECK(ozaki_metal_zposv_ir(ctx, n, 1, A, n, B, n, &iro, &ip) == 0 &&
                          isfinite(ip.final_hpl_err) && ip.final_hpl_err <= 0.01,
                          "R8 zposv_ir unitary kappa=%.0e krylov=%s hpl=%.6f",
                          kappa, km2[mi], ip.final_hpl_err);
                    /* General */
                    CHECK(ozaki_sme_neon_zgemm(OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_CONJ_TRANS,
                                               n, n, n, (ozaki_complex64_t){1.0, 0.0}, US, n, V, n,
                                               (ozaki_complex64_t){0.0, 0.0}, A, n) == 0, "R8 unitary gen");
                    make_rhs(n, 1, B, n, 0x8310ULL + (uint64_t)ki);
                    ozaki_zir_info_t ig = {0};
                    CHECK(ozaki_metal_zgesv_ir(ctx, n, 1, A, n, B, n, &iro, &ig) == 0 &&
                          isfinite(ig.final_hpl_err) && ig.final_hpl_err <= 0.01,
                          "R8 zgesv_ir unitary kappa=%.0e krylov=%s hpl=%.6f",
                          kappa, km2[mi], ig.final_hpl_err);
                    printf("  R8 unitary kappa=%.0e krylov=%s | ZPOSV(it=%d fb=%d hpl=%.5f) ZGESV(it=%d fb=%d hpl=%.5f)\n",
                           kappa, km2[mi], ip.iterations, ip.fell_back_full_s, ip.final_hpl_err,
                           ig.iterations, ig.fell_back_full_s, ig.final_hpl_err);
                }
            }
            free(U); free(V); free(US);
        }

        unsetenv("OZAKI_IR_KRYLOV");
        free(A); free(A_save); free(B); free(B0);
    }
    printf("  PASS\n");
}

static void test_round9_3m_and_lookahead(ozaki_metal_ctx_t *ctx) {
    printf("[TEST] 3M Karatsuba FP32 SME + GPU Lookahead...\n");
    const ozaki_complex64_t nan_canary = {NAN, -NAN};

    /* 1. Direct ozaki_sme_neon_zgemm_sub_fp32_guarded (conj_b=0 and 1, balanced & im=1e-6) */
    {
        const int M = 384, N = 384, K = 192;
        ozaki_complex64_t *A = alloc_aligned_z((size_t)M * (size_t)K);
        ozaki_complex64_t *B = alloc_aligned_z((size_t)N * (size_t)K);
        ozaki_complex64_t *C_fp32 = alloc_aligned_z((size_t)M * (size_t)N);
        ozaki_complex64_t *C_ref  = alloc_aligned_z((size_t)M * (size_t)N);
        CHECK(A && B && C_fp32 && C_ref, "alloc R9 zgemm_sub_fp32");
        const double im_scales[2] = {1.0, 1e-6};
        for (int si = 0; si < 2; ++si) {
            for (int conj_b = 0; conj_b <= 1; ++conj_b) {
                const int b_rows = conj_b ? N : K;
                const int b_cols = conj_b ? K : N;
                fill_general_colmajor(M, K, A, M, 0x9100ULL + (uint64_t)(si * 4 + conj_b), im_scales[si]);
                fill_general_colmajor(b_rows, b_cols, B, b_rows, 0x9200ULL + (uint64_t)(si * 4 + conj_b), im_scales[si]);
                fill_general_colmajor(M, N, C_ref, M, 0x9300ULL + (uint64_t)(si * 4 + conj_b), im_scales[si]);
                memcpy(C_fp32, C_ref, (size_t)M * (size_t)N * sizeof(*C_ref));

                const int rc32 = ozaki_sme_neon_zgemm_sub_fp32_guarded(
                    conj_b, M, N, K, A, M, B, b_rows, C_fp32, M);
                CHECK(rc32 == 0, "R9 zgemm_sub_fp32 conj=%d im=%.0e rc=%d", conj_b, im_scales[si], rc32);
                const int rc64 = ozaki_sme_neon_zgemm(
                    OZAKI_COL_MAJOR, OZAKI_NO_TRANS, conj_b ? OZAKI_CONJ_TRANS : OZAKI_NO_TRANS,
                    M, N, K, (ozaki_complex64_t){-1.0, 0.0}, A, M, B, b_rows,
                    (ozaki_complex64_t){1.0, 0.0}, C_ref, M);
                CHECK(rc64 == 0, "R9 zgemm ref rc=%d", rc64);
                double max_diff = 0.0, max_ref = 0.0;
                for (int idx = 0; idx < M * N; ++idx) {
                    const double d = hypot(C_fp32[idx].re - C_ref[idx].re, C_fp32[idx].im - C_ref[idx].im);
                    const double r = hypot(C_ref[idx].re, C_ref[idx].im);
                    if (d > max_diff) max_diff = d;
                    if (r > max_ref) max_ref = r;
                }
                const double rel = max_diff / (max_ref > 1e-30 ? max_ref : 1.0);
                CHECK(isfinite(rel) && rel < 5e-5,
                      "R9 zgemm_sub_fp32 conj=%d im=%.0e rel=%.3e", conj_b, im_scales[si], rel);
            }
        }
        /* NaN guard: C must remain 100% bit-for-bit untouched */
        memcpy(C_fp32, C_ref, (size_t)M * (size_t)N * sizeof(*C_ref));
        A[17].re = NAN;
        const int rc_nan = ozaki_sme_neon_zgemm_sub_fp32_guarded(0, M, N, K, A, M, B, K, C_fp32, M);
        CHECK(rc_nan == 1 && memcmp(C_fp32, C_ref, (size_t)M * (size_t)N * sizeof(*C_ref)) == 0,
              "R9 zgemm_sub_fp32 NaN guard rc=%d", rc_nan);
        free(A); free(B); free(C_fp32); free(C_ref);
    }

    /* 2. GPU lookahead in ZPOTRF, ZPOSV_IR and ZGESV_IR */
    {
        const int n = 512;
        ozaki_complex64_t *A = alloc_aligned_z((size_t)n * (size_t)n);
        ozaki_complex64_t *A_save = alloc_aligned_z((size_t)n * (size_t)n);
        ozaki_complex64_t *B = alloc_aligned_z((size_t)n);
        ozaki_complex64_t *B0 = alloc_aligned_z((size_t)n);
        CHECK(A && A_save && B && B0, "alloc R9 GPU lookahead");

        /* Direct ZPOTRF with strict upper-triangle NaN canaries */
        fill_hpd_colmajor(n, A, n, 0x9401ULL, 1.0);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < j; ++i) A[(size_t)j * (size_t)n + (size_t)i] = nan_canary;
        }
        memcpy(A_save, A, (size_t)n * (size_t)n * sizeof(*A));
        ozaki_zsolver_options_t zopt;
        ozaki_zsolver_options_init(&zopt);
        zopt.s = 18; zopt.nb = 64; zopt.gpu_min_trailing = 64; zopt.lookahead = 1;
        zopt.trailing_backend = OZAKI_BACKEND_METAL;
        int info = -1;
        ozaki_zsolver_profile_t prof = {0};
        CHECK(ozaki_metal_zpotrf(ctx, n, A, n, &zopt, &info, &prof) == 0 && info == 0 &&
              prof.trailing_gpu_calls > 0,
              "R9 lookahead zpotrf info=%d gpu=%d", info, prof.trailing_gpu_calls);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < j; ++i) {
                CHECK(memcmp(&A[(size_t)j * (size_t)n + (size_t)i],
                             &A_save[(size_t)j * (size_t)n + (size_t)i], sizeof(*A)) == 0,
                      "R9 lookahead zpotrf upper triangle corrupted at (%d,%d)", i, j);
            }
        }
        make_rhs(n, 1, B0, n, 0x9402ULL);
        memcpy(B, B0, (size_t)n * sizeof(*B));
        CHECK(ozaki_metal_zpotrs(n, 1, A, n, B, n) == 0, "R9 lookahead zpotrs");
        const double hpl_p = compute_hpl_backward_error_gen(true, n, 1, B, n, B0, n, 0x9401ULL, 1.0);
        CHECK(isfinite(hpl_p) && hpl_p <= 0.005, "R9 lookahead zpotrf hpl=%.6f", hpl_p);

        /* Two inputs per IR solve, with caller A protected */
        for (int seed_index = 0; seed_index < 2; ++seed_index) {
            ozaki_zir_options_t iro;
            ozaki_zir_options_init(&iro);
            iro.s_factor = 8; iro.s_fallback = 18;
            iro.target_hpl_err = 0.005;
            iro.solver_opts.nb = 64; iro.solver_opts.gpu_min_trailing = 64;
            iro.solver_opts.trailing_backend = OZAKI_BACKEND_METAL;

            /* ZPOSV_IR */
            fill_hpd_colmajor(n, A, n, 0x9500ULL + (uint64_t)seed_index, 1.0);
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < j; ++i) A[(size_t)j * (size_t)n + (size_t)i] = nan_canary;
            }
            memcpy(A_save, A, (size_t)n * (size_t)n * sizeof(*A));
            make_rhs(n, 1, B0, n, 0x9510ULL + (uint64_t)seed_index);
            memcpy(B, B0, (size_t)n * sizeof(*B));
            ozaki_zir_info_t ip = {0};
            CHECK(ozaki_metal_zposv_ir(ctx, n, 1, A, n, B, n, &iro, &ip) == 0 &&
                  memcmp(A, A_save, (size_t)n * (size_t)n * sizeof(*A)) == 0 &&
                  isfinite(ip.final_hpl_err) && ip.final_hpl_err <= 0.005 &&
                  ip.factor_profile.trailing_gpu_calls > 0,
                  "R9 lookahead zposv_ir input=%d hpl=%.6f gpu=%d",
                  seed_index, ip.final_hpl_err,
                  ip.factor_profile.trailing_gpu_calls);

            /* ZGESV_IR (n=1024, nb=256 >= trtri_min_jb on both M2 and M5 Pro exercises Schedule A++) */
            {
                const int ng = 1024;
                ozaki_complex64_t *Ag = alloc_aligned_z((size_t)ng * (size_t)ng);
                ozaki_complex64_t *Ag_save = alloc_aligned_z((size_t)ng * (size_t)ng);
                ozaki_complex64_t *Bg = alloc_aligned_z((size_t)ng);
                ozaki_complex64_t *Bg0 = alloc_aligned_z((size_t)ng);
                CHECK(Ag && Ag_save && Bg && Bg0, "alloc R9 lookahead zgesv_ir");
                setenv("OZAKI_ZSOLVER_TRTRI_MIN_N", "256", 1);
                iro.solver_opts.nb = 256;
                fill_general_colmajor(ng, ng, Ag, ng, 0x9600ULL + (uint64_t)seed_index, 1.0);
                memcpy(Ag_save, Ag, (size_t)ng * (size_t)ng * sizeof(*Ag));
                make_rhs(ng, 1, Bg0, ng, 0x9610ULL + (uint64_t)seed_index);
                memcpy(Bg, Bg0, (size_t)ng * sizeof(*Bg));
                ozaki_zir_info_t ig = {0};
                CHECK(ozaki_metal_zgesv_ir(ctx, ng, 1, Ag, ng, Bg, ng, &iro, &ig) == 0 &&
                      memcmp(Ag, Ag_save, (size_t)ng * (size_t)ng * sizeof(*Ag)) == 0 &&
                      isfinite(ig.final_hpl_err) && ig.final_hpl_err <= 0.005 &&
                      ig.factor_profile.trailing_gpu_calls > 0,
                      "R9 lookahead zgesv_ir input=%d hpl=%.6f gpu=%d",
                      seed_index, ig.final_hpl_err,
                      ig.factor_profile.trailing_gpu_calls);
                unsetenv("OZAKI_ZSOLVER_TRTRI_MIN_N");
                free(Ag); free(Ag_save); free(Bg); free(Bg0);
            }
        }

        free(A); free(A_save); free(B); free(B0);
    }

    /* 3. Direct unit tests for guarded planar FP32 ZTRTRI & TRTRI-backed FP32 right-TRSM */
    {
        extern int ozaki_sme_neon_ztrtri_lower_fp32_guarded(
            int n, int unit_diag, const ozaki_complex64_t *L, int ldl,
            ozaki_complex64_t *W, int ldw, double cond_limit, double *out_cond_est);
        extern int ozaki_sme_neon_ztrsm_right_lower_conjtrans_fp32_guarded(
            int m, int n, const ozaki_complex64_t *L, int ldl,
            ozaki_complex64_t *B, int ldb);

        const int sizes[3] = {64, 192, 320};
        const double scales[3] = {1.0, 1e150, 1e-150};
        for (int si = 0; si < 3; ++si) {
            const int n = sizes[si];
            for (int unit_diag = 0; unit_diag <= 1; ++unit_diag) {
                if (unit_diag && si > 0) continue; /* unit-diag only at scale=1 */
                const double sc = unit_diag ? 1.0 : scales[si];
                ozaki_complex64_t *L = alloc_aligned_z((size_t)n * (size_t)n);
                ozaki_complex64_t *W_fp32 = alloc_aligned_z((size_t)n * (size_t)n);
                ozaki_complex64_t *W_fp64 = alloc_aligned_z((size_t)n * (size_t)n);
                CHECK(L && W_fp32 && W_fp64, "alloc R9W2 ztrtri");
                fill_general_colmajor(n, n, L, n, 0x9700ULL + (uint64_t)(si * 4 + unit_diag), 1.0);
                const double off_sc = sc * (0.2 / sqrt((double)n));
                for (int j = 0; j < n; ++j) {
                    for (int i = 0; i < j; ++i) {
                        L[(size_t)j * (size_t)n + (size_t)i] = (ozaki_complex64_t){0.0, 0.0};
                    }
                    L[(size_t)j * (size_t)n + (size_t)j] = unit_diag
                        ? (ozaki_complex64_t){1.0, 0.0}
                        : (ozaki_complex64_t){sc * (2.0 + 0.001 * (double)(j % 13)), sc * 0.1};
                    for (int i = j + 1; i < n; ++i) {
                        L[(size_t)j * (size_t)n + (size_t)i].re *= off_sc;
                        L[(size_t)j * (size_t)n + (size_t)i].im *= off_sc;
                    }
                }
                double c32 = 0.0, c64 = 0.0;
                const int r32 = ozaki_sme_neon_ztrtri_lower_fp32_guarded(n, unit_diag, L, n, W_fp32, n, 1e4, &c32);
                const int r64 = ozaki_sme_neon_ztrtri_lower_guarded(n, unit_diag, L, n, W_fp64, n, 1e4, &c64);
                CHECK(r32 == 0 && r64 == 0 && isfinite(c32) && c32 <= 1e4,
                      "R9W2 ztrtri n=%d unit=%d sc=%.1e r32=%d r64=%d c32=%.2f", n, unit_diag, sc, r32, r64, c32);
                double max_diff = 0.0, max_ref = 0.0;
                for (int j = 0; j < n; ++j) {
                    for (int i = 0; i < n; ++i) {
                        const ozaki_complex64_t a = W_fp32[(size_t)j * (size_t)n + (size_t)i];
                        const ozaki_complex64_t b = W_fp64[(size_t)j * (size_t)n + (size_t)i];
                        if (i < j) {
                            CHECK(a.re == 0.0 && a.im == 0.0, "R9W2 ztrtri upper nonzero at (%d,%d)", i, j);
                        }
                        const double d = hypot(a.re - b.re, a.im - b.im);
                        const double r = hypot(b.re, b.im);
                        if (d > max_diff) max_diff = d;
                        if (r > max_ref) max_ref = r;
                    }
                }
                const double rel = (max_ref > 0.0) ? (max_diff / max_ref) : max_diff;
                CHECK(isfinite(rel) && rel <= 5e-5,
                      "R9W2 ztrtri n=%d unit=%d sc=%.1e rel=%.3e", n, unit_diag, sc, rel);

                /* NaN & ill-conditioned rejection must return >0 cleanly */
                if (si == 0 && unit_diag == 0) {
                    L[0] = (ozaki_complex64_t){NAN, 0.0};
                    CHECK(ozaki_sme_neon_ztrtri_lower_fp32_guarded(n, 0, L, n, W_fp32, n, 1e4, &c32) > 0,
                          "R9W2 ztrtri NaN rejection");
                    L[0] = (ozaki_complex64_t){1e-12, 0.0};
                    CHECK(ozaki_sme_neon_ztrtri_lower_fp32_guarded(n, 0, L, n, W_fp32, n, 10.0, &c32) > 0,
                          "R9W2 ztrtri cond rejection");
                }
                free(L); free(W_fp32); free(W_fp64);
            }
        }

        /* TRTRI-backed FP32 right-TRSM vs recursive FP32 right-TRSM vs FP64 reference (m=384, n=320) */
        const int m = 384, n = 320;
        ozaki_complex64_t *L = alloc_aligned_z((size_t)n * (size_t)n);
        ozaki_complex64_t *B_trtri = alloc_aligned_z((size_t)m * (size_t)n);
        ozaki_complex64_t *B_rec   = alloc_aligned_z((size_t)m * (size_t)n);
        ozaki_complex64_t *B_ref   = alloc_aligned_z((size_t)m * (size_t)n);
        CHECK(L && B_trtri && B_rec && B_ref, "alloc R9W2 trsm_via_trtri");
        fill_hpd_colmajor(n, L, n, 0x9801ULL, 1.0);
        CHECK(ozaki_sme_neon_zpotrf_lower(n, L, n) == 0, "R9W2 zpotrf setup");
        fill_general_colmajor(m, n, B_ref, m, 0x9802ULL, 1.0);
        memcpy(B_trtri, B_ref, (size_t)m * (size_t)n * sizeof(*B_ref));
        memcpy(B_rec,   B_ref, (size_t)m * (size_t)n * sizeof(*B_ref));

        CHECK(ozaki_sme_neon_ztrsm_right_lower_conjtrans(m, n, L, n, B_ref, m) == 0, "R9W2 trsm ref");
        setenv("OZAKI_ZFP32_TRSM_TRTRI", "1", 1);
        CHECK(ozaki_sme_neon_ztrsm_right_lower_conjtrans_fp32_guarded(m, n, L, n, B_trtri, m) == 0,
              "R9W2 trsm via trtri");
        setenv("OZAKI_ZFP32_TRSM_TRTRI", "0", 1);
        CHECK(ozaki_sme_neon_ztrsm_right_lower_conjtrans_fp32_guarded(m, n, L, n, B_rec, m) == 0,
              "R9W2 trsm via rec");
        unsetenv("OZAKI_ZFP32_TRSM_TRTRI");

        double max_d1 = 0.0, max_d2 = 0.0, max_r = 0.0;
        for (size_t idx = 0; idx < (size_t)m * (size_t)n; ++idx) {
            const double r = hypot(B_ref[idx].re, B_ref[idx].im);
            const double d1 = hypot(B_trtri[idx].re - B_ref[idx].re, B_trtri[idx].im - B_ref[idx].im);
            const double d2 = hypot(B_rec[idx].re - B_ref[idx].re, B_rec[idx].im - B_ref[idx].im);
            if (r > max_r) max_r = r;
            if (d1 > max_d1) max_d1 = d1;
            if (d2 > max_d2) max_d2 = d2;
        }
        CHECK(max_d1 / max_r <= 5e-5 && max_d2 / max_r <= 5e-5,
              "R9W2 trsm accuracy trtri=%.3e rec=%.3e", max_d1 / max_r, max_d2 / max_r);
        free(L); free(B_trtri); free(B_rec); free(B_ref);
    }
    printf("  PASS\n");
}

static double median5_z(double v[5]) {
    for (int i = 0; i < 5; ++i)
        for (int j = i + 1; j < 5; ++j)
            if (v[j] < v[i]) { double t = v[i]; v[i] = v[j]; v[j] = t; }
    return v[2];
}

static void run_bench_ztrsm_bw(int n) {
    ozaki_complex64_t *A = alloc_aligned_z((size_t)n * (size_t)n);
    ozaki_complex64_t *X = alloc_aligned_z((size_t)n);
    ozaki_complex64_t *B = alloc_aligned_z((size_t)n);
    ozaki_complex64_t *R = alloc_aligned_z((size_t)n);
    int *ipiv = (int *)malloc((size_t)n * sizeof(int));
    if (!A || !X || !B || !R || !ipiv) {
        fprintf(stderr, "OOM allocating ztrsm bench N=%d\n", n);
        free(A); free(X); free(B); free(R); free(ipiv);
        g_failures++;
        return;
    }
    fill_hpd_colmajor(n, A, n, 0x9001ULL, 1.0);
    for (int i = 0; i < n; ++i) {
        A[(size_t)i * (size_t)n + (size_t)i] = (ozaki_complex64_t){(double)n + 10.0, 0.0};
        ipiv[i] = i;
        X[i] = (ozaki_complex64_t){1e-3 * (double)((i % 7) - 3), 1e-3 * (double)((i % 5) - 2)};
        B[i] = X[i];
    }

    const double full_gb = (double)((size_t)n * (size_t)n * sizeof(ozaki_complex64_t)) / 1e9;
    const double half_gb = full_gb * 0.5;
    double ts[5];

    printf("\n=== Standalone Complex TRSM & Residual Bandwidth (N=%d, nrhs=1, A=%.2f GB) ===\n",
           n, full_gb);

    /* 1. ozaki_metal_zgetrs (L + U = full N*N) */
    memcpy(R, B, (size_t)n * sizeof(*R));
    (void)ozaki_metal_zgetrs(n, 1, A, n, ipiv, R, n);
    for (int it = 0; it < 5; ++it) {
        memcpy(R, B, (size_t)n * sizeof(*R));
        const double t0 = now_ms_z();
        (void)ozaki_metal_zgetrs(n, 1, A, n, ipiv, R, n);
        ts[it] = now_ms_z() - t0;
    }
    double med = median5_z(ts);
    printf("  ozaki_metal_zgetrs             : %6.2f ms  (%6.1f GB/s)\n", med, full_gb / (med * 1e-3));

    /* 2. ozaki_metal_zpotrs (L + L^H = 2 * half = full N*N) */
    memcpy(R, B, (size_t)n * sizeof(*R));
    (void)ozaki_metal_zpotrs(n, 1, A, n, R, n);
    for (int it = 0; it < 5; ++it) {
        memcpy(R, B, (size_t)n * sizeof(*R));
        const double t0 = now_ms_z();
        (void)ozaki_metal_zpotrs(n, 1, A, n, R, n);
        ts[it] = now_ms_z() - t0;
    }
    med = median5_z(ts);
    printf("  ozaki_metal_zpotrs             : %6.2f ms  (%6.1f GB/s)\n", med, full_gb / (med * 1e-3));

    /* 3. ozaki_sme_neon_zresidual_general (full N*N) */
    (void)ozaki_sme_neon_zresidual_general(n, 1, A, n, X, n, B, n, R, n);
    for (int it = 0; it < 5; ++it) {
        const double t0 = now_ms_z();
        (void)ozaki_sme_neon_zresidual_general(n, 1, A, n, X, n, B, n, R, n);
        ts[it] = now_ms_z() - t0;
    }
    med = median5_z(ts);
    printf("  ozaki_sme_neon_zresidual_gen   : %6.2f ms  (%6.1f GB/s)\n", med, full_gb / (med * 1e-3));

    /* 4. ozaki_sme_neon_zresidual_herm_lower (half N*N) */
    (void)ozaki_sme_neon_zresidual_herm_lower(n, 1, A, n, X, n, B, n, R, n);
    for (int it = 0; it < 5; ++it) {
        const double t0 = now_ms_z();
        (void)ozaki_sme_neon_zresidual_herm_lower(n, 1, A, n, X, n, B, n, R, n);
        ts[it] = now_ms_z() - t0;
    }
    med = median5_z(ts);
    printf("  ozaki_sme_neon_zresidual_herm  : %6.2f ms  (%6.1f GB/s)\n", med, half_gb / (med * 1e-3));
    fflush(stdout);

    free(A); free(X); free(B); free(R); free(ipiv);
}

static void run_stress_2048_complex(ozaki_metal_ctx_t *ctx) {
    const int n = 2048;
    const ozaki_complex64_t nan_canary = {NAN, NAN};
    printf("\n=== Complex Stage 2 IR N=2048 Stress Ladder (default s=8, FGMRES-IR & PCG-IR) ===\n");
    ozaki_complex64_t *A = alloc_aligned_z((size_t)n * (size_t)n);
    ozaki_complex64_t *B = alloc_aligned_z((size_t)n);
    ozaki_complex64_t *B0 = alloc_aligned_z((size_t)n);
    CHECK(A && B && B0, "stress2048 complex allocs");

    ozaki_zir_options_t iro;
    ozaki_zir_options_init(&iro);
    iro.solver_opts.trailing_backend = OZAKI_BACKEND_METAL;

    /* 1. General & HPD (im_scale=1.0 & 1e-6 4M guard) with default opts (s=8!) */
    const double im_scales[2] = {1.0, 1e-6};
    for (int ii = 0; ii < 2; ++ii) {
        const double ims = im_scales[ii];
        fill_general_colmajor(n, n, A, n, 0x9204801ULL + (uint64_t)ii, ims);
        make_rhs(n, 1, B0, n, 0x9204805ULL + (uint64_t)ii);
        memcpy(B, B0, (size_t)n * sizeof(*B));
        ozaki_zir_info_t ig = {0};
        int rc = ozaki_metal_zgesv_ir(ctx, n, 1, A, n, B, n, &iro, &ig);
        double hpl = compute_hpl_backward_error_gen(false, n, 1, B, n, B0, n, 0x9204801ULL + (uint64_t)ii, ims);
        printf("  ZGESV_IR 2048 im=%-5.0e s=%d->%d | rc=%d it=%d fb=%d hpl_true=%.5f (rep=%.5f)\n",
               ims, iro.s_factor, ig.used_s_factor, rc, ig.iterations, ig.fell_back_full_s, hpl, ig.final_hpl_err);
        CHECK(rc == 0 && ig.fell_back_full_s == 0 && isfinite(hpl) && hpl <= 0.01,
              "stress2048 zgesv_ir im=%.0e hpl=%.5f", ims, hpl);

        fill_hpd_colmajor(n, A, n, 0x9204811ULL + (uint64_t)ii, ims);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < j; ++i)
                A[(size_t)j * (size_t)n + (size_t)i] = nan_canary;
        memcpy(B, B0, (size_t)n * sizeof(*B));
        ozaki_zir_info_t ip = {0};
        rc = ozaki_metal_zposv_ir(ctx, n, 1, A, n, B, n, &iro, &ip);
        hpl = compute_hpl_backward_error_gen(true, n, 1, B, n, B0, n, 0x9204811ULL + (uint64_t)ii, ims);
        printf("  ZPOSV_IR 2048 im=%-5.0e s=%d->%d | rc=%d it=%d fb=%d hpl_true=%.5f (rep=%.5f)\n",
               ims, iro.s_factor, ip.used_s_factor, rc, ip.iterations, ip.fell_back_full_s, hpl, ip.final_hpl_err);
        CHECK(rc == 0 && ip.fell_back_full_s == 0 && isfinite(hpl) && hpl <= 0.01,
              "stress2048 zposv_ir im=%.0e hpl=%.5f", ims, hpl);
    }

    /* 2. Extreme scales 1e+150 and 1e-150 */
    const double scales[2] = {1e150, 1e-150};
    for (int si = 0; si < 2; ++si) {
        const double sc = scales[si];
        fill_general_colmajor(n, n, A, n, 0x9204821ULL + (uint64_t)si, 1.0);
        for (size_t k = 0; k < (size_t)n * (size_t)n; ++k) { A[k].re *= sc; A[k].im *= sc; }
        make_rhs(n, 1, B, n, 0x9204825ULL + (uint64_t)si);
        for (int k = 0; k < n; ++k) { B[k].re *= sc; B[k].im *= sc; }
        ozaki_zir_info_t ig = {0};
        int rc = ozaki_metal_zgesv_ir(ctx, n, 1, A, n, B, n, &iro, &ig);
        printf("  ZGESV_IR 2048 scale=%-6.0e | rc=%d it=%d fb=%d hpl=%.5f\n",
               sc, rc, ig.iterations, ig.fell_back_full_s, ig.final_hpl_err);
        CHECK(rc == 0 && isfinite(ig.final_hpl_err) && ig.final_hpl_err <= 0.01,
              "stress2048 zgesv_ir scale=%.0e hpl=%.5f", sc, ig.final_hpl_err);

        fill_hpd_colmajor(n, A, n, 0x9204831ULL + (uint64_t)si, 1.0);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                if (i < j) A[(size_t)j * (size_t)n + (size_t)i] = nan_canary;
                else {
                    A[(size_t)j * (size_t)n + (size_t)i].re *= sc;
                    A[(size_t)j * (size_t)n + (size_t)i].im *= sc;
                }
            }
        make_rhs(n, 1, B, n, 0x9204835ULL + (uint64_t)si);
        for (int k = 0; k < n; ++k) { B[k].re *= sc; B[k].im *= sc; }
        ozaki_zir_info_t ip = {0};
        rc = ozaki_metal_zposv_ir(ctx, n, 1, A, n, B, n, &iro, &ip);
        printf("  ZPOSV_IR 2048 scale=%-6.0e | rc=%d it=%d fb=%d hpl=%.5f\n",
               sc, rc, ip.iterations, ip.fell_back_full_s, ip.final_hpl_err);
        CHECK(rc == 0 && isfinite(ip.final_hpl_err) && ip.final_hpl_err <= 0.01,
              "stress2048 zposv_ir scale=%.0e hpl=%.5f", sc, ip.final_hpl_err);
    }

    /* 3. Banded Hermitian & General ill-conditioned kappa = 1e4, 1e8, 1e12 */
    const double kappas[3] = {1e4, 1e8, 1e12};
    for (int ki = 0; ki < 3; ++ki) {
        const double kap = kappas[ki];
        memset(A, 0, (size_t)n * (size_t)n * sizeof(*A));
        for (int j = 0; j < n; ++j) {
            const double dj = pow(kap, -(double)j / (double)(n - 1));
            A[(size_t)j * (size_t)n + (size_t)j] = (ozaki_complex64_t){dj * 2.0, 0.0};
            if (j + 1 < n) {
                const double dj1 = pow(kap, -(double)(j + 1) / (double)(n - 1));
                const double off = 0.2 * sqrt(dj * dj1);
                A[(size_t)j * (size_t)n + (size_t)(j + 1)] = (ozaki_complex64_t){off, 0.5 * off};
                A[(size_t)(j + 1) * (size_t)n + (size_t)j] = (ozaki_complex64_t){off, -0.5 * off};
            }
        }
        make_rhs(n, 1, B0, n, 0x9204840ULL + (uint64_t)ki);
        memcpy(B, B0, (size_t)n * sizeof(*B));
        ozaki_zir_info_t ig = {0};
        int rc = ozaki_metal_zgesv_ir(ctx, n, 1, A, n, B, n, &iro, &ig);
        printf("  ZGESV_IR 2048 kappa=%-5.0e s=%d->%d | rc=%d it=%d fb=%d hpl=%.5f\n",
               kap, iro.s_factor, ig.used_s_factor, rc, ig.iterations, ig.fell_back_full_s, ig.final_hpl_err);
        CHECK(rc == 0 && isfinite(ig.final_hpl_err) && ig.final_hpl_err <= 0.01,
              "stress2048 zgesv_ir kappa=%.0e hpl=%.5f", kap, ig.final_hpl_err);

        for (int j = 0; j < n; ++j)
            for (int i = 0; i < j; ++i)
                A[(size_t)j * (size_t)n + (size_t)i] = nan_canary;
        memcpy(B, B0, (size_t)n * sizeof(*B));
        ozaki_zir_info_t ip = {0};
        rc = ozaki_metal_zposv_ir(ctx, n, 1, A, n, B, n, &iro, &ip);
        printf("  ZPOSV_IR 2048 kappa=%-5.0e s=%d->%d | rc=%d it=%d fb=%d hpl=%.5f\n",
               kap, iro.s_factor, ip.used_s_factor, rc, ip.iterations, ip.fell_back_full_s, ip.final_hpl_err);
        CHECK(rc == 0 && isfinite(ip.final_hpl_err) && ip.final_hpl_err <= 0.01,
              "stress2048 zposv_ir kappa=%.0e hpl=%.5f", kap, ip.final_hpl_err);
    }

    free(A); free(B); free(B0);
}

static void run_bench_zir_one(
    ozaki_metal_ctx_t *ctx, bool is_chol, int n, int s_factor, int nb, int nrhs, bool verify, int runs) {
    if (runs < 1) runs = 1;
    const uint64_t seed = is_chol ? 0xD00D0001ULL : 0xF00D0002ULL;
    ozaki_complex64_t *A = alloc_aligned_z((size_t)n * (size_t)n);
    ozaki_complex64_t *B = alloc_aligned_z((size_t)n * (size_t)nrhs);
    ozaki_complex64_t *B_orig = alloc_aligned_z((size_t)n * (size_t)nrhs);
    if (!A || !B || !B_orig) {
        fprintf(stderr, "OOM allocating ZIR bench N=%d\n", n);
        free(A); free(B); free(B_orig);
        g_failures++;
        return;
    }

    if (is_chol) {
        fill_hpd_colmajor(n, A, n, seed, 1.0);
    } else {
        fill_general_colmajor(n, n, A, n, seed, 1.0);
    }
    make_rhs(n, nrhs, B_orig, n, seed ^ 0x424242ULL);

    ozaki_zir_options_t iro;
    ozaki_zir_options_init(&iro);
    if (s_factor > 0) iro.s_factor = s_factor;
    iro.s_fallback = 18;
    iro.solver_opts.nb = nb;
    iro.solver_opts.lookahead = 1;
    iro.solver_opts.trailing_backend = OZAKI_BACKEND_METAL;

    if (runs > 1) {
        memcpy(B, B_orig, (size_t)n * (size_t)nrhs * sizeof(*B));
        ozaki_zir_info_t winfo = {0};
        (void)(is_chol
            ? ozaki_metal_zposv_ir(ctx, n, nrhs, A, n, B, n, &iro, &winfo)
            : ozaki_metal_zgesv_ir(ctx, n, nrhs, A, n, B, n, &iro, &winfo));
    }

    const int nrun = (runs > 16) ? 16 : runs;
    ozaki_zir_info_t infos[16];
    int rcs[16];
    for (int r = 0; r < nrun; ++r) {
        memcpy(B, B_orig, (size_t)n * (size_t)nrhs * sizeof(*B));
        memset(&infos[r], 0, sizeof(infos[r]));
        rcs[r] = is_chol
            ? ozaki_metal_zposv_ir(ctx, n, nrhs, A, n, B, n, &iro, &infos[r])
            : ozaki_metal_zgesv_ir(ctx, n, nrhs, A, n, B, n, &iro, &infos[r]);
    }
    int order[16];
    for (int r = 0; r < nrun; ++r) order[r] = r;
    for (int i = 0; i < nrun; ++i)
        for (int j = i + 1; j < nrun; ++j)
            if (infos[order[j]].total_ms < infos[order[i]].total_ms) {
                int t = order[i]; order[i] = order[j]; order[j] = t;
            }
    const int med = order[nrun / 2];
    const ozaki_zir_info_t info = infos[med];
    const int rc = rcs[med];
    if (rc != 0) {
        fprintf(stderr, "BENCH FAILED %s N=%d rc=%d\n", is_chol ? "ZPOSV_IR" : "ZGESV_IR", n, rc);
        g_failures++;
    }

    double hpl = info.final_hpl_err;
    if (verify && rc == 0) {
        hpl = compute_hpl_backward_error_gen(is_chol, n, nrhs, B, n, B_orig, n, seed, 1.0);
        if (!isfinite(hpl) || hpl > 0.01) {
            fprintf(stderr, "BENCH HPL HIGH %s N=%d hpl=%.6f\n",
                    is_chol ? "ZPOSV_IR" : "ZGESV_IR", n, hpl);
            g_failures++;
        }
    }

    const double nd = (double)n;
    const double flops = is_chol ? ((4.0 / 3.0) * nd * nd * nd) : ((8.0 / 3.0) * nd * nd * nd);
    const double tf = (info.total_ms > 0.0) ? (flops / (info.total_ms * 1e9)) : 0.0;
    const ozaki_zsolver_profile_t *p = &info.factor_profile;
    printf("%-8s N=%-5d s=%2d->%-2d nb=%-4d | total=%7.1f ms  %5.2f TF | "
           "fact=%6.1f slv=%5.1f ref=%5.1f fb=%5.1f | "
           "gpu=%6.1f panel=%5.1f trsm=%5.1f herk=%5.1f swap=%5.1f ovlp=%5.1f | "
           "it=%d fb=%d | hpl=%.5f\n",
           is_chol ? "ZPOSV_IR" : "ZGESV_IR", n, iro.s_factor, info.used_s_factor, p->effective_nb,
           info.total_ms, tf,
           info.factor_ms, info.solve_ms, info.refine_ms, info.fallback_ms,
           p->gpu_trailing_ms, p->cpu_panel_ms, p->cpu_trsm_ms,
           p->cpu_diag_herk_ms, p->cpu_swap_ms, p->lookahead_overlap_ms,
           info.iterations, info.fell_back_full_s, hpl);
    fflush(stdout);

    free(A); free(B); free(B_orig);
}

typedef struct {
    ozaki_metal_ctx_t *ctx;
    bool hpd;
    bool ok;
} zsolver_thread_test_t;

static void *run_thread_budget_complex_solve(void *opaque) {
    zsolver_thread_test_t *job = opaque;
    enum { n = 1024, nrhs = 2, ldb = n + 3 };
    ozaki_complex64_t *a = calloc((size_t)n * n, sizeof(*a));
    ozaki_complex64_t b[nrhs * ldb];
    int piv[n];
    if (!a) return NULL;
    const ozaki_complex64_t canary = {-3.25, 7.0};
    for (int j = 0; j < n; ++j) {
        a[j + (size_t)j * n] = (ozaki_complex64_t){j == 0 ? 4.0 : 4.3125, 0.0};
        if (j + 1 < n) a[j + 1 + (size_t)j * n] = (ozaki_complex64_t){1.0, 0.5};
        if (job->hpd) {
            for (int i = 0; i < j; ++i) a[i + (size_t)j * n] = canary;
        } else if (j > 0) {
            a[j - 1 + (size_t)j * n] = (ozaki_complex64_t){1.0, -0.5};
        }
    }
    for (int col = 0; col < nrhs; ++col) {
        for (int row = 0; row < n; ++row) {
            const double diag = a[row + (size_t)row * n].re;
            ozaki_complex64_t rhs = {diag * ((row + col) % 19 - 9), diag * ((row + col) % 11 - 5)};
            if (row > 0) {
                const double re = (row - 1 + col) % 19 - 9, im = (row - 1 + col) % 11 - 5;
                rhs.re += re - 0.5 * im;
                rhs.im += im + 0.5 * re;
            }
            if (row + 1 < n) {
                const double re = (row + 1 + col) % 19 - 9, im = (row + 1 + col) % 11 - 5;
                rhs.re += re + 0.5 * im;
                rhs.im += im - 0.5 * re;
            }
            b[row + col * ldb] = rhs;
        }
        for (int row = n; row < ldb; ++row) b[row + col * ldb] = canary;
    }
    ozaki_zsolver_options_t opts;
    ozaki_zsolver_options_init(&opts);
    opts.nb = 128;
    opts.trailing_backend = OZAKI_BACKEND_METAL;
    opts.gpu_min_trailing = 1;
    ozaki_zsolver_profile_t prof = {0};
    int info = 0;
    int rc = job->hpd ? ozaki_metal_zpotrf(job->ctx, n, a, n, &opts, &info, &prof)
                      : ozaki_metal_zgetrf(job->ctx, n, n, a, n, piv, &opts, &info, &prof);
    if (rc == 0 && info == 0) {
        rc = job->hpd ? ozaki_metal_zpotrs(n, nrhs, a, n, b, ldb)
                      : ozaki_metal_zgetrs(n, nrhs, a, n, piv, b, ldb);
    }
    bool ok = rc == 0 && info == 0 && prof.trailing_gpu_calls > 0;
    for (int col = 0; col < nrhs; ++col) {
        for (int row = 0; row < ldb; ++row) {
            const ozaki_complex64_t expected = row < n
                ? (ozaki_complex64_t){(row + col) % 19 - 9, (row + col) % 11 - 5} : canary;
            const ozaki_complex64_t val = b[row + col * ldb];
            if (val.re != expected.re || val.im != expected.im) ok = false;
        }
    }
    if (job->hpd) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < j; ++i) {
                if (memcmp(a + i + (size_t)j * n, &canary, sizeof(canary)) != 0) ok = false;
            }
        }
    }
    job->ok = ok;
    free(a);
    return NULL;
}

static void test_zsolver_thread_budget(ozaki_metal_ctx_t *ctx) {
    const int budget = ozaki_cpu_thread_budget();
    printf("[Thread budget] complex solver concurrency and worker reuse, budget=%d\n", budget);
    char err[512] = {0};
    ozaki_metal_ctx_t *other = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err, sizeof(err));
    CHECK(other != NULL, "second complex solver context: %s", err);
    if (!other) return;
    CHECK(ozaki_metal_trim_lock_order_for_test(other) == 0,
          "ZGEMM trim callback runs outside the context lock");

    const uint64_t first = ozaki_metal_solver_worker_thread_for_test(ctx);
    const uint64_t second = ozaki_metal_solver_worker_thread_for_test(other);
    if (budget == 1) {
        CHECK(first == 0 && second == 0, "cap=1 must not create lookahead workers");
    } else {
        CHECK(first != 0 && second != 0 && first != second, "each complex context owns a worker");
    }

    zsolver_thread_test_t lu = {ctx, false, false};
    zsolver_thread_test_t hpd = {other, true, false};
    pthread_t thread;
    const int created = pthread_create(&thread, NULL, run_thread_budget_complex_solve, &lu);
    CHECK(created == 0, "launch complex LU caller");
    if (created == 0) {
        run_thread_budget_complex_solve(&hpd);
        CHECK(pthread_join(thread, NULL) == 0, "join complex LU caller");
        CHECK(lu.ok && hpd.ok, "concurrent complex factorization and backsolve, exact output and canaries");
    }
    CHECK(ozaki_metal_solver_worker_thread_for_test(ctx) == first &&
          ozaki_metal_solver_worker_thread_for_test(other) == second,
          "each complex context reuses its worker after factorization");
    ozaki_metal_destroy(other);
}

int main(int argc, char **argv) {
    bool bench_mode = false;
    bool stress_2048 = false;
    bool thread_budget_only = false;
    bool verify_bench = true;
    bool include_16k = false;
    int cli_n = 0;
    int cli_s = 0;
    int cli_s_factor = 0;
    int cli_nrhs = 1;
    int cli_nb = 0;
    int cli_her_leaf = 0;
    int cli_runs = 1;
    int only_mode = 0; /* 0=both direct, 1=zpotrf, 2=zgetrf, 3=zposv_ir, 4=zgesv_ir, 5=both ir, 6=ztrsm */

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0) bench_mode = true;
        else if (strcmp(argv[i], "--stress-2048") == 0) stress_2048 = true;
        else if (strcmp(argv[i], "--thread-budget") == 0) thread_budget_only = true;
        else if (strcmp(argv[i], "--no-verify") == 0) verify_bench = false;
        else if (strcmp(argv[i], "--include-16k") == 0) include_16k = true;
        else if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) cli_n = atoi(argv[++i]);
        else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) cli_runs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--s") == 0 && i + 1 < argc) cli_s = atoi(argv[++i]);
        else if (strcmp(argv[i], "--s-factor") == 0 && i + 1 < argc) cli_s_factor = atoi(argv[++i]);
        else if (strcmp(argv[i], "--nrhs") == 0 && i + 1 < argc) cli_nrhs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--nb") == 0 && i + 1 < argc) cli_nb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--her-leaf") == 0 && i + 1 < argc) cli_her_leaf = atoi(argv[++i]);
        else if (strcmp(argv[i], "--only") == 0 && i + 1 < argc) {
            ++i;
            if (strcmp(argv[i], "zpotrf") == 0) only_mode = 1;
            else if (strcmp(argv[i], "zgetrf") == 0) only_mode = 2;
            else if (strcmp(argv[i], "zposv_ir") == 0) only_mode = 3;
            else if (strcmp(argv[i], "zgesv_ir") == 0) only_mode = 4;
            else if (strcmp(argv[i], "zir") == 0) only_mode = 5;
            else if (strcmp(argv[i], "ztrsm") == 0) only_mode = 6;
        }
    }

    char err_buf[256] = {0};
    ozaki_metal_ctx_t *ctx = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err_buf, sizeof(err_buf));
    if (!ctx) {
        fprintf(stderr, "ozaki_metal_create failed: %s\n", err_buf);
        return 1;
    }

    char dev_name[128] = {0};
    ozaki_metal_device_name(ctx, dev_name, sizeof(dev_name));
    printf("Metal device: %s | max_safe_k=%d | SME=%d | RAM=%.1f GB\n",
           dev_name, ozaki_metal_max_safe_k_block(ctx), ozaki_cpu_sme_neon_available(),
           (double)get_physical_ram_bytes() / (1024.0 * 1024.0 * 1024.0));

    if (stress_2048) {
        run_stress_2048_complex(ctx);
        ozaki_metal_destroy(ctx);
        if (g_failures == 0) {
            printf("\nCOMPLEX N=2048 STRESS LADDER PASSED!\n");
            return 0;
        }
        fprintf(stderr, "\nFAILED: %d failure(s)\n", g_failures);
        return 1;
    }

    if (thread_budget_only) {
        test_zsolver_thread_budget(ctx);
        ozaki_metal_destroy(ctx);
        printf("%d thread-budget failures\n", g_failures);
        return g_failures == 0 ? 0 : 1;
    }

    if (bench_mode) {
        if (only_mode == 6) {
            const int n = (cli_n > 0) ? cli_n : 8192;
            run_bench_ztrsm_bw(n);
            ozaki_metal_destroy(ctx);
            return g_failures == 0 ? 0 : 1;
        }
        /* Warm up lazy Metal pipelines (incl. OZAKI_ZHERK_MPP and requested low-s CRT) on a tiny
         * problem so large single-N runs (e.g. --n 16384) never include one-time shader JIT. */
        {
            const int wn = 192;
            ozaki_complex64_t *wA = alloc_aligned_z((size_t)wn * (size_t)wn);
            int *wipiv = (int *)calloc((size_t)wn, sizeof(int));
            if (wA && wipiv) {
                ozaki_zsolver_options_t wopt;
                ozaki_zsolver_options_init(&wopt);
                wopt.s = (only_mode >= 3) ? (cli_s_factor > 0 ? cli_s_factor : 8) : ((cli_s > 0) ? cli_s : 18);
                wopt.nb = 64;
                wopt.gpu_min_trailing = 64;
                wopt.trailing_backend = OZAKI_BACKEND_METAL;
                int winfo = 0;
                fill_hpd_colmajor(wn, wA, wn, 42ULL, 1.0);
                (void)ozaki_metal_zpotrf(ctx, wn, wA, wn, &wopt, &winfo, NULL);
                fill_general_colmajor(wn, wn, wA, wn, 43ULL, 1.0);
                (void)ozaki_metal_zgetrf(ctx, wn, wn, wA, wn, wipiv, &wopt, &winfo, NULL);
            }
            free(wA);
            free(wipiv);
        }

        const uint64_t ram = get_physical_ram_bytes();
        const int default_ns[] = {2048, 4096, 8192, 12288, 16384};
        const int n_count = (cli_n > 0) ? 1 : ((include_16k || ram >= 48ULL * 1024ULL * 1024ULL * 1024ULL) ? 5 : 4);
        const int default_ss[] = {18, 16};
        const int s_count = (cli_s > 0) ? 1 : 2;

        if (only_mode >= 3) {
            printf("\n=== Complex Ozaki-II Iterative Refinement Benchmark (runs=%d) ===\n", cli_runs);
            for (int ni = 0; ni < n_count; ++ni) {
                const int n = (cli_n > 0) ? cli_n : default_ns[ni];
                if (only_mode == 3 || only_mode == 5) {
                    run_bench_zir_one(ctx, true, n, cli_s_factor, cli_nb, cli_nrhs, verify_bench, cli_runs);
                }
                if (only_mode == 4 || only_mode == 5) {
                    run_bench_zir_one(ctx, false, n, cli_s_factor, cli_nb, cli_nrhs, verify_bench, cli_runs);
                }
            }
        } else {
            printf("\n=== Complex Hybrid Solver Benchmark ===\n");
            for (int si = 0; si < s_count; ++si) {
                const int s = (cli_s > 0) ? cli_s : default_ss[si];
                for (int ni = 0; ni < n_count; ++ni) {
                    const int n = (cli_n > 0) ? cli_n : default_ns[ni];
                    if (only_mode == 0 || only_mode == 1) {
                        run_bench_one(ctx, true, n, s, cli_nb, cli_her_leaf, verify_bench);
                    }
                    if (only_mode == 0 || only_mode == 2) {
                        run_bench_one(ctx, false, n, s, cli_nb, cli_her_leaf, verify_bench);
                    }
                }
            }
        }
    } else {
        test_zsolver_thread_budget(ctx);
        test_sme_neon_zgemm_and_herk();
        test_sme_neon_planar_trsm_and_tall_panel();
        test_round4_ztrtri_and_guard();
        test_round4_residuals();

        printf("[TEST] ZPOTRF + ZPOTRS correctness & upper-triangle preservation...\n");
        test_zpotrf_case(ctx, 1,    1,    1, 18, 1, 64, 1.0,  true,  false);
        test_zpotrf_case(ctx, 17,   23,   3, 18, 1, 64, 1.0,  true,  false);
        test_zpotrf_case(ctx, 64,   64,   4, 18, 1, 64, 1.0,  true,  false);
        test_zpotrf_case(ctx, 129,  140,  5, 18, 1, 64, 1.0,  true,  false);
        test_zpotrf_case(ctx, 256,  256,  7, 18, 1, 64, 1.0,  true,  false);
        test_zpotrf_case(ctx, 256,  271,  3, 18, 0, 64, 1.0,  true,  false);
        test_zpotrf_case(ctx, 256,  256,  2, 15, 1, 64, 1.0,  true,  false);  /* s=15 pow2 ZHERK */
        test_zpotrf_case(ctx, 256,  256,  2, 20, 1, 64, 1.0,  true,  false);  /* s=20 gen ZHERK */
        test_zpotrf_case(ctx, 256,  256,  2, 18, 0, 64, 1e-6, true,  true);   /* serial 4M ZHERK fallback */
        test_zpotrf_case(ctx, 513,  532,  4, 18, 1, 64, 1.0,  true,  false);
        test_zpotrf_case(ctx, 513,  513,  2, 16, 1, 64, 1.0,  true,  false);
        test_zpotrf_case(ctx, 512,  512,  2, 18, 1, 64, 1e-6, true,  true);   /* 4M imbalance fallback */
        test_zpotrf_case(ctx, 1024, 1024, 3, 18, 1, 128, 1.0, false, false);
        test_zpotrf_case(ctx, 1024, 1024, 1, 16, 1, 128, 1.0, false, false);
        test_zpotrf_case(ctx, 2048, 2048, 2, 18, 1, 256, 1.0, false, false);
        test_zpotrf_edge_cases(ctx);

        printf("[TEST] ZGETRF + ZGETRS correctness, rectangular & 4M fallback...\n");
        test_zgetrf_case(ctx, 1,    1,    1,    1, 18, 1, 64,  1.0,  true,  false);
        test_zgetrf_case(ctx, 17,   17,   23,   3, 18, 1, 64,  1.0,  true,  false);
        test_zgetrf_case(ctx, 64,   64,   64,   4, 18, 1, 64,  1.0,  true,  false);
        test_zgetrf_case(ctx, 129,  129,  140,  5, 18, 1, 64,  1.0,  true,  false);
        test_zgetrf_case(ctx, 256,  256,  256,  5, 18, 1, 64,  1.0,  true,  false);
        test_zgetrf_case(ctx, 256,  256,  273,  3, 18, 0, 64,  1.0,  true,  false);
        test_zgetrf_case(ctx, 256,  256,  256,  2, 15, 1, 64,  1.0,  true,  false); /* s=15 pow2 tracked */
        test_zgetrf_case(ctx, 256,  256,  256,  2, 20, 1, 64,  1.0,  true,  false); /* s=20 untracked */
        test_zgetrf_case(ctx, 256,  256,  256,  2, 18, 0, 64,  1e-6, true,  true);  /* serial 4M fallback */
        test_zgetrf_case(ctx, 513,  513,  530,  3, 18, 1, 64,  1.0,  true,  false);
        test_zgetrf_case(ctx, 513,  513,  513,  2, 16, 1, 64,  1.0,  true,  false);
        test_zgetrf_case(ctx, 512,  512,  512,  2, 18, 1, 64,  1e-6, true,  true);  /* 4M imbalance fallback */
        /* Rectangular m != n */
        test_zgetrf_case(ctx, 37,   13,   41,   0, 18, 1, 64,  1.0,  true,  false);
        test_zgetrf_case(ctx, 13,   37,   17,   0, 18, 1, 64,  1.0,  true,  false);
        test_zgetrf_case(ctx, 513,  257,  528,  0, 18, 1, 64,  1.0,  true,  false);
        test_zgetrf_case(ctx, 257,  513,  272,  0, 18, 1, 64,  1.0,  true,  false);
        /* Large square (2304 exercises 3-stage pipelined U12_right split n_right >= 2048!) */
        test_zgetrf_case(ctx, 1024, 1024, 1024, 2, 18, 1, 128, 1.0,  false, false);
        test_zgetrf_case(ctx, 1024, 1024, 1024, 1, 16, 1, 128, 1.0,  false, false);
        test_zgetrf_case(ctx, 2304, 2304, 2304, 2, 18, 1, 128, 1.0,  false, false);
        /* Explicit Wave 3 GPU-assisted Step-0 ZPOTRF TRSM + Pipelined GPU U12_right Modes 1 & 2 */
        printf("[TEST] Wave 3 GPU-assisted Step-0 ZPOTRF TRSM & Pipelined GPU U12_right (Modes 1 & 2)...\n");
        setenv("OZAKI_ZPOTRF_GPU_TRSM0", "2", 1);
        test_zpotrf_case(ctx, 1024, 1024, 2, 18, 1, 128, 1.0,  false, false);
        test_zpotrf_case(ctx, 1024, 1024, 2, 18, 1, 128, 1e-6, false, true);
        unsetenv("OZAKI_ZPOTRF_GPU_TRSM0");
        setenv("OZAKI_ZGETRF_GPU_U12_MIN_N", "256", 1);
        setenv("OZAKI_ZGETRF_GPU_U12", "1", 1);
        test_zgetrf_case(ctx, 1024, 1024, 1024, 2, 18, 1, 128, 1.0,  false, false);
        setenv("OZAKI_ZGETRF_GPU_U12", "2", 1);
        test_zgetrf_case(ctx, 1024, 1024, 1024, 2, 18, 1, 128, 1.0,  false, false);
        test_zgetrf_case(ctx, 1024, 1024, 1024, 2, 18, 1, 128, 1e-6, false, true);
        test_wave3_gpu_u12_mode2(ctx);
        unsetenv("OZAKI_ZGETRF_GPU_U12");
        unsetenv("OZAKI_ZGETRF_GPU_U12_MIN_N");
        test_zgetrf_edge_cases(ctx);
        test_round4_zir_and_trtri_solvers(ctx);
        test_round5_fp32_panels(ctx);
        test_round8_krylov_zir_and_fast_ztrsm(ctx);
        test_round9_3m_and_lookahead(ctx);
    }

    ozaki_metal_destroy(ctx);
    if (g_failures == 0) {
        printf("\nALL COMPLEX SOLVER TESTS PASSED!\n");
        return 0;
    }
    fprintf(stderr, "\nFAILED: %d failure(s)\n", g_failures);
    return 1;
}
