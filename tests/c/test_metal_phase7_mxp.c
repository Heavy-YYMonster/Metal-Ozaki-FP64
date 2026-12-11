#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ozaki_mxp.h"
#include "ozaki_smirnov.h"
#include "ozaki_zmxp.h"
#include "../../csrc/metal/ozaki_metal_internal.h"
#include "../../csrc/ozaki_cpu_threads.h"

/* Non-ABI direct kernel test hooks defined in csrc/metal/ozaki_metal_mxp.mm */
extern int ozaki_mxp_bf16_supported_for_test(ozaki_metal_ctx_t *ctx);
extern int ozaki_mxp_fp8_supported_for_test(ozaki_metal_ctx_t *ctx);
extern int ozaki_mxp_arena_layout_for_test(
    int N, int prec, size_t max_buffer, int *ld, size_t *bytes, size_t *diag_bytes);
extern int ozaki_mxp_laswp_boundary_for_test(int N);
extern int ozaki_mxp_clamped_workers_for_test(void);
extern int ozaki_mxp_thread_discipline_for_test(double *wait_cpu_ms);
extern int ozaki_mxp_arena_backing_for_test(ozaki_metal_ctx_t *ctx);
extern void ozaki_mxp_batch_stats_for_test(int *workers, int *waves, int *scalar);
extern int ozaki_mxp_factor_oom_for_test(
    ozaki_metal_ctx_t *ctx, int N, const double *A, int lda, double *B, int ldb, int is_chol);
extern int ozaki_mxp_gemm_f32_for_test(
    ozaki_metal_ctx_t *ctx, int prec,
    int M, int N, int K,
    float alpha, const float *A, int lda,
    const float *B, int ldb,
    float beta, float *C, int ldc);
extern int ozaki_mxp_syrk_lower_f32_for_test(
    ozaki_metal_ctx_t *ctx, int prec,
    int N, int K,
    float alpha, const float *A, int lda,
    float beta, float *C, int ldc);

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,         \
                    ##__VA_ARGS__);                                                \
            g_failures++;                                                          \
        }                                                                          \
    } while (0)

static void test_mxp_thread_discipline(void) {
    const int budget = ozaki_cpu_thread_budget();
    double cpu_ms = -1.0;
    const int width = ozaki_mxp_thread_discipline_for_test(&cpu_ms);
    CHECK(width >= 1 && width <= budget, "MxP worker width %d, cap %d", width, budget);
    CHECK(ozaki_mxp_clamped_workers_for_test(), "MxP workers reject a late width change before their barriers");
    CHECK(cpu_ms >= 0.0 && cpu_ms < 50.0, "MxP barrier CPU %.3f ms during a 100 ms stall", cpu_ms);
    printf("MxP thread discipline: width %d cap %d, barrier thread CPU %.3f ms\n", width, budget, cpu_ms);
}

static void test_mxp_host_boundaries(ozaki_metal_ctx_t *ctx) {
    const struct {
        int n;
        size_t bytes_2b;
        size_t bytes_f32;
    } shapes[] = {
        {24576, UINT64_C(1211105280), UINT64_C(2419064832)},
        {32768, UINT64_C(2151677952), UINT64_C(4299161600)},
    };
    const int precisions[] = {OZAKI_MXP_PREC_FP16, OZAKI_MXP_PREC_BF16, OZAKI_MXP_PREC_FP32};
    int ld = 0;
    size_t bytes = 0, diag = 0;
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); ++i) {
        const int n = shapes[i].n;
        for (size_t p = 0; p < sizeof(precisions) / sizeof(precisions[0]); ++p) {
            const int prec = precisions[p];
            const int f32 = prec == OZAKI_MXP_PREC_FP32;
            const size_t limit = f32 ? shapes[i].bytes_f32 : shapes[i].bytes_2b;
            CHECK(ozaki_mxp_arena_layout_for_test(n, prec, limit, &ld, &bytes, &diag) &&
                  ld == n + (f32 ? 32 : 64) && bytes == limit &&
                  diag == (f32 ? 0u : (size_t)n * sizeof(float)),
                  "N=%d prec=%d arena layout", n, prec);
            CHECK(!ozaki_mxp_arena_layout_for_test(n, prec, limit - 1u, &ld, &bytes, &diag),
                  "N=%d prec=%d arena above device limit", n, prec);
        }
        CHECK(ozaki_mxp_laswp_boundary_for_test(n), "N=%d LASWP pivot to final row", n);
    }
    CHECK(!ozaki_mxp_arena_layout_for_test(INT_MAX, OZAKI_MXP_PREC_FP16, SIZE_MAX, &ld, &bytes, &diag),
          "arena alignment overflow rejected");
    const double A[] = {4.0, 1.0, -99.0, 1.0, 3.0, -88.0};
    const double rhs[] = {6.0, 7.0, -77.0};
    ozaki_mxp_options_t opts;
    ozaki_mxp_options_init(&opts);
    opts.stage1_prec = OZAKI_MXP_PREC_FP16;
    for (int chol = 0; chol < 2; ++chol) {
        ozaki_mxp_trim_workspace(ctx);
        double B[3];
        memcpy(B, rhs, sizeof(B));
        CHECK(ozaki_mxp_factor_oom_for_test(ctx, 2, A, 3, B, 3, chol) == -2,
              "%s returns allocation failure to C", chol ? "Cholesky" : "LU");
        CHECK(memcmp(B, rhs, sizeof(B)) == 0, "%s failed solve preserves B", chol ? "Cholesky" : "LU");
        CHECK(ozaki_mxp_cached_workspace_bytes_for_test() == 0,
              "%s failed solve leaves no workspace cached", chol ? "Cholesky" : "LU");
        ozaki_mxp_info_t info;
        const int rc = chol ? ozaki_metal_dposv_mxp(ctx, 2, 1, A, 3, B, 3, &opts, &info)
                            : ozaki_metal_dgesv_mxp(ctx, 2, 1, A, 3, B, 3, &opts, &info);
        CHECK(rc == 0 && info.stage_used == 1 &&
              fabs(B[0] - 1.0) <= 1e-14 && fabs(B[1] - 2.0) <= 1e-14 && B[2] == rhs[2],
              "%s retry after allocation failure", chol ? "Cholesky" : "LU");
    }
    ozaki_mxp_trim_workspace(ctx);
}

/* Deterministic xorshift64* PRNG */
static uint64_t rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static double rng_uniform(uint64_t *st) {
    return ((double)(rng_next(st) >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static float u32_to_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint32_t f32_to_u32(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static double u64_to_f64(uint64_t u) {
    double d = 0.0;
    memcpy(&d, &u, sizeof(d));
    return d;
}

/* Exact double-double (TwoProd + TwoSum) accumulation for true residual oracle. */
static inline void dd_add_prod(double *hi, double *lo, double a, double b) {
    const double p = a * b;
    const double e = fma(a, b, -p);
    const double s = *hi + p;
    const double bb = s - *hi;
    const double err = (*hi - (s - bb)) + (p - bb);
    *hi = s;
    *lo += err + e;
}

/* Compute exact reference HPL backward error in double-double oracle (ColMajor).
 * For is_sym_lower != 0, reads ONLY lower triangle of A (i >= j). */
static double ref_hpl_error(
    int N, int nrhs, const double *A, int lda,
    const double *X, int ldx, const double *B_orig, int ldb,
    int is_sym_lower) {
    double norm_a = 0.0;
    for (int i = 0; i < N; ++i) {
        double rs = 0.0;
        for (int j = 0; j < N; ++j) {
            const double aij = is_sym_lower
                ? ((i >= j) ? A[(size_t)j * (size_t)lda + (size_t)i]
                            : A[(size_t)i * (size_t)lda + (size_t)j])
                : A[(size_t)j * (size_t)lda + (size_t)i];
            rs += fabs(aij);
        }
        if (rs > norm_a) norm_a = rs;
    }

    double worst = 0.0;
    for (int c = 0; c < nrhs; ++c) {
        const double *xc = X + (size_t)c * (size_t)ldx;
        const double *bc = B_orig + (size_t)c * (size_t)ldb;
        double nr = 0.0, nx = 0.0, nb = 0.0;
        for (int i = 0; i < N; ++i) {
            double hi = 0.0, lo = 0.0;
            for (int j = 0; j < N; ++j) {
                const double aij = is_sym_lower
                    ? ((i >= j) ? A[(size_t)j * (size_t)lda + (size_t)i]
                                : A[(size_t)i * (size_t)lda + (size_t)j])
                    : A[(size_t)j * (size_t)lda + (size_t)i];
                dd_add_prod(&hi, &lo, aij, xc[j]);
            }
            /* r = b - (hi + lo) with exact high-part cancellation */
            const double r = fabs((bc[i] - hi) - lo);
            const double xv = fabs(xc[i]);
            const double bv = fabs(bc[i]);
            if (!isfinite(r) || !isfinite(xv)) return INFINITY;
            if (r > nr) nr = r;
            if (xv > nx) nx = xv;
            if (bv > nb) nb = bv;
        }
        const double denom = (double)N * DBL_EPSILON * (norm_a * nx + nb);
        const double hpl = (denom > 0.0) ? (nr / denom) : nr;
        if (hpl > worst) worst = hpl;
    }
    return worst;
}

static void fill_well_cond_lu(int N, double *A, int lda, double scale, uint64_t *rng) {
    const double diag_boost = sqrt((double)N) + 2.0;
    for (int j = 0; j < N; ++j) {
        double *col = A + (size_t)j * (size_t)lda;
        for (int i = 0; i < N; ++i) {
            col[i] = rng_uniform(rng) * scale;
        }
        col[j] += ((j & 1) ? -diag_boost : diag_boost) * scale;
    }
}

static void fill_well_cond_spd(int N, double *A, int lda, double scale, uint64_t *rng, int poison_upper) {
    /* Diagonally dominant symmetric matrix A = S + (N + 2) * I -> strictly SPD, kappa ~ O(2). */
    for (int j = 0; j < N; ++j) {
        A[(size_t)j * (size_t)lda + (size_t)j] = ((double)N + 2.5 + 0.5 * fabs(rng_uniform(rng))) * scale;
        for (int i = j + 1; i < N; ++i) {
            const double v = 0.5 * rng_uniform(rng) * scale;
            A[(size_t)j * (size_t)lda + (size_t)i] = v;
            if (poison_upper) {
                A[(size_t)i * (size_t)lda + (size_t)j] =
                    u64_to_f64(0x7FF8000000001000ULL + (uint64_t)(i * 131 + j));
            } else {
                A[(size_t)i * (size_t)lda + (size_t)j] = v;
            }
        }
    }
}

static void compute_rhs(
    int N, int nrhs, const double *A, int lda, int is_sym_lower,
    const double *X_true, int ldx, double *B, int ldb) {
    for (int c = 0; c < nrhs; ++c) {
        const double *xc = X_true + (size_t)c * (size_t)ldx;
        double *bc = B + (size_t)c * (size_t)ldb;
        for (int i = 0; i < N; ++i) {
            double s = 0.0;
            for (int j = 0; j < N; ++j) {
                const double aij = is_sym_lower
                    ? ((i >= j) ? A[(size_t)j * (size_t)lda + (size_t)i]
                                : A[(size_t)i * (size_t)lda + (size_t)j])
                    : A[(size_t)j * (size_t)lda + (size_t)i];
                s = fma(aij, xc[j], s);
            }
            bc[i] = s;
        }
    }
}

/* Apply 12 dense random Householder reflections H = I - 2 u u^T / ||u||^2
 * for globally coupled, machine-precision-orthogonal transforms across all N dims! */
static void apply_orth_left(int N, double *A, int lda, uint64_t seed) {
    uint64_t rng = seed;
    double *u = (double *)malloc((size_t)N * sizeof(double));
    for (int pass = 0; pass < 12; ++pass) {
        double ss = 0.0;
        for (int i = 0; i < N; ++i) {
            u[i] = rng_uniform(&rng);
            ss += u[i] * u[i];
        }
        const double beta = 2.0 / ss;
        for (int col = 0; col < N; ++col) {
            double *p = A + (size_t)col * (size_t)lda;
            double dot = 0.0;
            for (int r = 0; r < N; ++r) dot = fma(u[r], p[r], dot);
            const double s = beta * dot;
            for (int r = 0; r < N; ++r) p[r] -= s * u[r];
        }
    }
    free(u);
}

static void apply_orth_right(int N, double *A, int lda, uint64_t seed) {
    uint64_t rng = seed;
    double *u = (double *)malloc((size_t)N * sizeof(double));
    double *w = (double *)malloc((size_t)N * sizeof(double));
    for (int pass = 0; pass < 12; ++pass) {
        double ss = 0.0;
        for (int i = 0; i < N; ++i) {
            u[i] = rng_uniform(&rng);
            ss += u[i] * u[i];
        }
        const double beta = 2.0 / ss;
        memset(w, 0, (size_t)N * sizeof(double));
        for (int col = 0; col < N; ++col) {
            const double uc = u[col];
            const double *p = A + (size_t)col * (size_t)lda;
            for (int r = 0; r < N; ++r) w[r] = fma(p[r], uc, w[r]);
        }
        for (int col = 0; col < N; ++col) {
            const double s = beta * u[col];
            double *p = A + (size_t)col * (size_t)lda;
            for (int r = 0; r < N; ++r) p[r] -= s * w[r];
        }
    }
    free(u);
    free(w);
}

/* Build controlled-kappa matrix:
 *   is_spd == 0: A = Q1 * diag(sigma) * Q2^T (exact singular values in [1/kappa, 1])
 *   is_spd == 1: A = Q * diag(sigma) * Q^T   (exact symmetric eigenvalues in [1/kappa, 1])
 *   bimodal == 0: geometric spacing; bimodal != 0: clustered half-1 / half-(1/kappa)
 *   spectrum so exact kappa_2(A) == kappa stresses the full N/2 small subspace. */
static void build_kappa_matrix_ex(
    int N, double *A, int lda, double kappa, int is_spd, int bimodal, uint64_t seed) {
    memset(A, 0, (size_t)lda * (size_t)N * sizeof(double));
    const double log_k = log(kappa);
    for (int i = 0; i < N; ++i) {
        double sv;
        if (bimodal) {
            sv = (i < N / 2) ? 1.0 : (1.0 / kappa);
        } else {
            const double t = (N > 1) ? ((double)i / (double)(N - 1)) : 0.0;
            sv = exp(-t * log_k);
        }
        A[(size_t)i * (size_t)lda + (size_t)i] = sv;
    }
    apply_orth_left(N, A, lda, seed);
    if (is_spd) {
        apply_orth_right(N, A, lda, seed);
        /* Symmetrize strictly to eliminate FP64 butterfly rounding asymmetry. */
        for (int j = 0; j < N; ++j) {
            for (int i = j + 1; i < N; ++i) {
                const double avg = 0.5 * (A[(size_t)j * (size_t)lda + (size_t)i] +
                                          A[(size_t)i * (size_t)lda + (size_t)j]);
                A[(size_t)j * (size_t)lda + (size_t)i] = avg;
                A[(size_t)i * (size_t)lda + (size_t)j] = avg;
            }
        }
    } else {
        apply_orth_right(N, A, lda, seed ^ 0x9E3779B97F4A7C15ULL);
    }
}

static void build_kappa_matrix(int N, double *A, int lda, double kappa, int is_spd, uint64_t seed) {
    build_kappa_matrix_ex(N, A, lda, kappa, is_spd, 0, seed);
}

/* ============================================================================
 * Test 1: ABI, Validation, Degenerate & Padding Contracts
 * ============================================================================ */
static void test_api_contracts(ozaki_metal_ctx_t *ctx) {
    printf("[1/6] API contracts, validation & padding checks...\n");

    ozaki_mxp_options_t opts;
    ozaki_mxp_options_init(&opts);
    CHECK(opts.stage1_prec == OZAKI_MXP_PREC_AUTO, "default stage1_prec");
    CHECK(opts.stage2_s == 10, "default stage2_s");
    CHECK(opts.stage3_s == 16, "default stage3_s");
    CHECK(opts.max_krylov_iters == 24, "default max_krylov_iters");
    CHECK(opts.nb == 0, "default nb");
    CHECK(opts.solver_opts.nb == 0, "default solver_opts.nb (chip-adaptive Stage 2/3)");
    CHECK(opts.target_hpl_err == 0.01, "default target_hpl_err");
    CHECK(opts.disable_stage1 == 0 && opts.disable_stage2 == 0, "default disable flags");

    double a[4] = {2.0, 0.0, 0.0, 2.0};
    double b[4] = {1.0, 2.0, 3.0, 4.0};
    ozaki_mxp_info_t info;

    CHECK(ozaki_metal_dgesv_mxp(NULL, 2, 1, a, 2, b, 2, &opts, &info) == -1, "NULL ctx");
    CHECK(ozaki_metal_dposv_mxp(NULL, 2, 1, a, 2, b, 2, &opts, &info) == -1, "NULL ctx chol");
    CHECK(ozaki_metal_dgesv_mxp(ctx, -1, 1, a, 2, b, 2, &opts, &info) == -1, "N < 0");
    CHECK(ozaki_metal_dgesv_mxp(ctx, 2, -1, a, 2, b, 2, &opts, &info) == -1, "nrhs < 0");
    CHECK(ozaki_metal_dgesv_mxp(ctx, 2, 1, a, 1, b, 2, &opts, &info) == -1, "lda < N");
    CHECK(ozaki_metal_dgesv_mxp(ctx, 2, 1, a, 2, b, 1, &opts, &info) == -1, "ldb < N");
    CHECK(ozaki_metal_dgesv_mxp(ctx, 2, 1, a, 2, a, 2, &opts, &info) == -1, "alias A==B");

    ozaki_mxp_options_t bad = opts;
    bad.stage1_prec = 99;
    CHECK(ozaki_metal_dgesv_mxp(ctx, 2, 1, a, 2, b, 2, &bad, &info) == -1, "bad stage1_prec");
    bad = opts;
    bad.stage2_s = 7;
    CHECK(ozaki_metal_dgesv_mxp(ctx, 2, 1, a, 2, b, 2, &bad, &info) == -1, "bad stage2_s");
    bad = opts;
    bad.target_hpl_err = NAN;
    CHECK(ozaki_metal_dposv_mxp(ctx, 2, 1, a, 2, b, 2, &bad, &info) == -1, "NaN target_hpl_err");

    /* Degenerate N=0 / nrhs=0 */
    CHECK(ozaki_metal_dgesv_mxp(ctx, 0, 1, NULL, 1, NULL, 1, &opts, &info) == 0, "N=0 LU");
    CHECK(ozaki_metal_dposv_mxp(ctx, 2, 0, a, 2, NULL, 2, &opts, &info) == 0, "nrhs=0 Chol");

    /* Zero RHS */
    double bzero[2] = {0.0, 0.0};
    CHECK(ozaki_metal_dgesv_mxp(ctx, 2, 1, a, 2, bzero, 2, &opts, &info) == 0, "zero RHS LU");
    CHECK(bzero[0] == 0.0 && bzero[1] == 0.0 && info.final_hpl_err == 0.0, "zero RHS exact 0");
}

/* ============================================================================
 * Test 2: Direct Metal 4 GEMM & Lower SSYRK + FP16 >65504 Overflow Immunity
 * ============================================================================ */
static void test_direct_metal_kernels(ozaki_metal_ctx_t *ctx) {
    const int bf16_ok = ozaki_mxp_bf16_supported_for_test(ctx);
    const int fp8_ok = ozaki_mxp_fp8_supported_for_test(ctx);
    printf("[2/6] Direct Metal 4 mxp_gemm & mxp_syrk_lower (BF16 supported=%d, FP8 E4M3 supported=%d)...\n",
           bf16_ok, fp8_ok);

    uint64_t rng = 0x123456789ABCDEF0ULL;
    const int shapes[][3] = {
        {1, 1, 1},
        {7, 13, 5},
        {63, 65, 31},
        {128, 192, 64},
        {257, 131, 97}
    };
    const int nshapes = (int)(sizeof(shapes) / sizeof(shapes[0]));
    const int precs[] = {OZAKI_MXP_PREC_FP32, OZAKI_MXP_PREC_FP16, OZAKI_MXP_PREC_BF16, OZAKI_MXP_PREC_FP8};

    for (int pi = 0; pi < 4; ++pi) {
        const int prec = precs[pi];
        if ((prec == OZAKI_MXP_PREC_BF16 && !bf16_ok) || (prec == OZAKI_MXP_PREC_FP8 && !fp8_ok)) {
            /* Verify unsupported precision cleanly reports rc == 1 without crashing. */
            float a1 = 1.0f, b1 = 1.0f, c1 = 0.0f;
            const int rc = ozaki_mxp_gemm_f32_for_test(ctx, prec, 1, 1, 1, 1.0f, &a1, 1, &b1, 1, 0.0f, &c1, 1);
            CHECK(rc == 1, "expected unsupported prec=%d rc==1, got %d", prec, rc);
            continue;
        }
        const double tol = (prec == OZAKI_MXP_PREC_FP32) ? 1e-5
                         : ((prec == OZAKI_MXP_PREC_FP16) ? 3e-3
                         : ((prec == OZAKI_MXP_PREC_BF16) ? 2e-2 : 9e-2));

        for (int si = 0; si < nshapes; ++si) {
            const int M = shapes[si][0], N = shapes[si][1], K = shapes[si][2];
            const int lda = M + 3, ldb = K + 5, ldc = M + 7;
            float *A = (float *)calloc((size_t)lda * (size_t)K, sizeof(float));
            float *B = (float *)calloc((size_t)ldb * (size_t)N, sizeof(float));
            float *C = (float *)calloc((size_t)ldc * (size_t)N, sizeof(float));
            float *C0 = (float *)calloc((size_t)ldc * (size_t)N, sizeof(float));
            CHECK(A && B && C && C0, "alloc direct gemm");

            for (int k = 0; k < K; ++k)
                for (int i = 0; i < M; ++i)
                    A[(size_t)k * (size_t)lda + (size_t)i] = (float)rng_uniform(&rng);
            for (int j = 0; j < N; ++j)
                for (int k = 0; k < K; ++k)
                    B[(size_t)j * (size_t)ldb + (size_t)k] = (float)rng_uniform(&rng);

            /* Test beta = 1.0, alpha = -1.0 */
            for (int j = 0; j < N; ++j)
                for (int i = 0; i < M; ++i) {
                    const float v = (float)(2.0 * rng_uniform(&rng));
                    C[(size_t)j * (size_t)ldc + (size_t)i] = v;
                    C0[(size_t)j * (size_t)ldc + (size_t)i] = v;
                }
            const int rc1 = ozaki_mxp_gemm_f32_for_test(ctx, prec, M, N, K, -1.0f, A, lda, B, ldb, 1.0f, C, ldc);
            CHECK(rc1 == 0, "gemm prec=%d (%dx%dx%d) rc=%d", prec, M, N, K, rc1);

            double max_err = 0.0, max_ref = 0.0;
            for (int j = 0; j < N; ++j) {
                for (int i = 0; i < M; ++i) {
                    double ref = (double)C0[(size_t)j * (size_t)ldc + (size_t)i];
                    for (int k = 0; k < K; ++k) {
                        ref -= (double)A[(size_t)k * (size_t)lda + (size_t)i] *
                               (double)B[(size_t)j * (size_t)ldb + (size_t)k];
                    }
                    const double got = (double)C[(size_t)j * (size_t)ldc + (size_t)i];
                    const double e = fabs(got - ref);
                    if (e > max_err) max_err = e;
                    if (fabs(ref) > max_ref) max_ref = fabs(ref);
                }
            }
            const double rel = max_err / (max_ref + (double)K);
            CHECK(rel < tol, "gemm prec=%d (%dx%dx%d) rel=%.3e >= %.3e", prec, M, N, K, rel, tol);

            /* Test beta = 0.0 with NaN-poisoned C0 (must NEVER read C0!) */
            for (int j = 0; j < N; ++j)
                for (int i = 0; i < M; ++i)
                    C[(size_t)j * (size_t)ldc + (size_t)i] = u32_to_f32(0x7FC12345u);
            const int rc0 = ozaki_mxp_gemm_f32_for_test(ctx, prec, M, N, K, 1.0f, A, lda, B, ldb, 0.0f, C, ldc);
            CHECK(rc0 == 0, "gemm beta=0 prec=%d rc=%d", prec, rc0);
            for (int j = 0; j < N; ++j) {
                for (int i = 0; i < M; ++i) {
                    const float got = C[(size_t)j * (size_t)ldc + (size_t)i];
                    CHECK(isfinite(got), "gemm beta=0 NaN leak at (%d,%d)", i, j);
                }
            }

            free(A); free(B); free(C); free(C0);
        }
    }

    /* CRITICAL FP16 >65504 Overflow Immunity Test (5e6 x 2e6 = 1e13 >> 65504!) */
    {
        const int M = 131, N = 129, K = 65;
        float *A = (float *)malloc((size_t)M * (size_t)K * sizeof(float));
        float *B = (float *)malloc((size_t)K * (size_t)N * sizeof(float));
        float *C = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
        float *C0 = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
        for (int i = 0; i < M * K; ++i) A[i] = (float)(5.0e6 * rng_uniform(&rng));
        for (int i = 0; i < K * N; ++i) B[i] = (float)(2.0e6 * rng_uniform(&rng));
        for (int i = 0; i < M * N; ++i) {
            C[i] = (float)(1.0e14 * rng_uniform(&rng));
            C0[i] = C[i];
        }
        const int rc = ozaki_mxp_gemm_f32_for_test(ctx, OZAKI_MXP_PREC_FP16, M, N, K, -1.0f, A, M, B, K, 1.0f, C, M);
        CHECK(rc == 0, "FP16 >65504 GEMM rc=%d", rc);
        double max_err = 0.0, scale_norm = 0.0;
        for (int j = 0; j < N; ++j) {
            for (int i = 0; i < M; ++i) {
                double ref = (double)C0[(size_t)j * (size_t)M + (size_t)i];
                for (int k = 0; k < K; ++k) {
                    ref -= (double)A[(size_t)k * (size_t)M + (size_t)i] *
                           (double)B[(size_t)j * (size_t)K + (size_t)k];
                }
                const float got = C[(size_t)j * (size_t)M + (size_t)i];
                CHECK(isfinite(got), "FP16 >65504 overflowed to non-finite!");
                const double e = fabs((double)got - ref);
                if (e > max_err) max_err = e;
                if (fabs(ref) > scale_norm) scale_norm = fabs(ref);
            }
        }
        const double rel = max_err / (scale_norm + 1.0);
        CHECK(rel < 3e-3, "FP16 >65504 GEMM rel=%.3e", rel);
        printf("  FP16 >65504 GEMM overflow-immunity rel_err = %.3e (PASS)\n", rel);
        free(A); free(B); free(C); free(C0);
    }

    /* Lower-Triangular SSYRK (FP32 + FP16 >65504 + strict upper-triangle NaN bit canaries) */
    {
        const int syrk_ns[] = {1, 7, 63, 64, 65, 130, 256};
        for (int ni = 0; ni < 7; ++ni) {
            const int N = syrk_ns[ni];
            const int K = 67;
            const int ldc = N + 4;
            for (int pi = 0; pi < 2; ++pi) {
                const int prec = (pi == 0) ? OZAKI_MXP_PREC_FP32 : OZAKI_MXP_PREC_FP16;
                const double scale = (prec == OZAKI_MXP_PREC_FP16) ? 5.0e6 : 1.0;
                const double tol = (prec == OZAKI_MXP_PREC_FP32) ? 1e-5 : 3e-3;
                float *A = (float *)malloc((size_t)N * (size_t)K * sizeof(float));
                float *C = (float *)calloc((size_t)ldc * (size_t)N, sizeof(float));
                float *C0 = (float *)calloc((size_t)ldc * (size_t)N, sizeof(float));
                for (int k = 0; k < K; ++k)
                    for (int i = 0; i < N; ++i)
                        A[(size_t)k * (size_t)N + (size_t)i] = (float)(scale * rng_uniform(&rng));

                for (int j = 0; j < N; ++j) {
                    for (int i = 0; i < j; ++i) {
                        const uint32_t canary = 0x7FC01000u + (uint32_t)(i * 257 + j);
                        C[(size_t)j * (size_t)ldc + (size_t)i] = u32_to_f32(canary);
                        C0[(size_t)j * (size_t)ldc + (size_t)i] = u32_to_f32(canary);
                    }
                    for (int i = j; i < N; ++i) {
                        const float v = (float)(scale * scale * (double)K * (i == j ? 2.0 : 0.25) * (0.5 + 0.5 * rng_uniform(&rng)));
                        C[(size_t)j * (size_t)ldc + (size_t)i] = v;
                        C0[(size_t)j * (size_t)ldc + (size_t)i] = v;
                    }
                }

                const int rc = ozaki_mxp_syrk_lower_f32_for_test(ctx, prec, N, K, -1.0f, A, N, 1.0f, C, ldc);
                CHECK(rc == 0, "syrk_lower prec=%d N=%d rc=%d", prec, N, rc);

                double max_err = 0.0, max_ref = 0.0;
                int upper_corrupt = 0;
                for (int j = 0; j < N; ++j) {
                    for (int i = 0; i < j; ++i) {
                        const uint32_t got_b = f32_to_u32(C[(size_t)j * (size_t)ldc + (size_t)i]);
                        const uint32_t exp_b = f32_to_u32(C0[(size_t)j * (size_t)ldc + (size_t)i]);
                        if (got_b != exp_b) upper_corrupt++;
                    }
                    for (int i = j; i < N; ++i) {
                        double ref = (double)C0[(size_t)j * (size_t)ldc + (size_t)i];
                        for (int k = 0; k < K; ++k) {
                            ref -= (double)A[(size_t)k * (size_t)N + (size_t)i] *
                                   (double)A[(size_t)k * (size_t)N + (size_t)j];
                        }
                        const float got = C[(size_t)j * (size_t)ldc + (size_t)i];
                        CHECK(isfinite(got), "syrk_lower non-finite prec=%d N=%d (%d,%d)", prec, N, i, j);
                        const double e = fabs((double)got - ref);
                        if (e > max_err) max_err = e;
                        if (fabs(ref) > max_ref) max_ref = fabs(ref);
                    }
                }
                const double rel = max_err / (max_ref + scale * scale);
                CHECK(upper_corrupt == 0, "syrk_lower prec=%d N=%d upper corrupt=%d", prec, N, upper_corrupt);
                CHECK(rel < tol, "syrk_lower prec=%d N=%d rel=%.3e >= %.3e", prec, N, rel, tol);
                free(A); free(C); free(C0);
            }
        }
        printf("  mxp_syrk_lower FP32 & FP16 (>65504 + strict upper NaN canary) PASS\n");
    }
}

/* ============================================================================
 * Test 3: dgesv_mxp & dposv_mxp Size / NRHS / Precision Sweep
 * ============================================================================ */
static void test_solver_sweep(ozaki_metal_ctx_t *ctx) {
    printf("[3/6] dgesv_mxp & dposv_mxp sweep (N=1..1024, nrhs=1,3,5, FP16/FP32/AUTO)...\n");

    uint64_t rng = 0xCAFEBABE12345678ULL;
    const int bf16_ok = ozaki_mxp_bf16_supported_for_test(ctx);
    const int sizes[] = {1, 7, 63, 64, 128, 256, 512, 1024};
    const int nsizes = (int)(sizeof(sizes) / sizeof(sizes[0]));
    const int nrhs_list[] = {1, 3, 5};
    const int precs[] = {OZAKI_MXP_PREC_AUTO, OZAKI_MXP_PREC_FP16, OZAKI_MXP_PREC_BF16, OZAKI_MXP_PREC_FP32};

    for (int si = 0; si < nsizes; ++si) {
        const int N = sizes[si];
        const int lda = N + 5;
        const int ldb = N + 7;
        const double hpl_tol = (N < 100) ? fmax(0.01, 1.5 / (double)N) : 0.01;
        for (int ri = 0; ri < 3; ++ri) {
            const int nrhs = nrhs_list[ri];
            /* Keep N=1024 test crisp with nrhs=1,3 (run all 3 nrhs for N<=512). */
            if (N == 1024 && nrhs == 5) continue;

            for (int is_chol = 0; is_chol <= 1; ++is_chol) {
                double *A = (double *)calloc((size_t)lda * (size_t)N, sizeof(double));
                double *A_orig = (double *)calloc((size_t)lda * (size_t)N, sizeof(double));
                double *X_true = (double *)calloc((size_t)N * (size_t)nrhs, sizeof(double));
                double *B_orig = (double *)calloc((size_t)ldb * (size_t)nrhs, sizeof(double));
                double *B_work = (double *)calloc((size_t)ldb * (size_t)nrhs, sizeof(double));
                CHECK(A && A_orig && X_true && B_orig && B_work, "alloc sweep");

                if (is_chol) {
                    fill_well_cond_spd(N, A, lda, 1.0, &rng, 1 /* poison strict upper with NaN payloads! */);
                } else {
                    fill_well_cond_lu(N, A, lda, 1.0, &rng);
                }
                memcpy(A_orig, A, (size_t)lda * (size_t)N * sizeof(double));

                for (int c = 0; c < nrhs; ++c) {
                    for (int i = 0; i < N; ++i) X_true[(size_t)c * (size_t)N + (size_t)i] = rng_uniform(&rng);
                    for (int i = N; i < ldb; ++i) {
                        B_orig[(size_t)c * (size_t)ldb + (size_t)i] =
                            u64_to_f64(0x7FF80000DEAD0000ULL + (uint64_t)(c * 31 + i));
                    }
                }
                compute_rhs(N, nrhs, A, lda, is_chol, X_true, N, B_orig, ldb);

                for (int pi = 0; pi < 4; ++pi) {
                    if (N == 1024 && pi == 0) continue; /* test FP16/BF16/FP32 explicitly at 1024 */
                    if (precs[pi] == OZAKI_MXP_PREC_BF16 && !bf16_ok && N > 128) continue;
                    memcpy(B_work, B_orig, (size_t)ldb * (size_t)nrhs * sizeof(double));

                    ozaki_mxp_options_t opts;
                    ozaki_mxp_options_init(&opts);
                    opts.stage1_prec = precs[pi];

                    ozaki_mxp_info_t info;
                    const int rc = is_chol
                        ? ozaki_metal_dposv_mxp(ctx, N, nrhs, A, lda, B_work, ldb, &opts, &info)
                        : ozaki_metal_dgesv_mxp(ctx, N, nrhs, A, lda, B_work, ldb, &opts, &info);

                    CHECK(rc == 0, "%s N=%d nrhs=%d prec=%d rc=%d", is_chol ? "dposv" : "dgesv", N, nrhs, precs[pi], rc);
                    CHECK(info.stage_used == 1, "%s N=%d prec=%d expected stage 1 got %d (reason=%d)",
                          is_chol ? "dposv" : "dgesv", N, precs[pi], info.stage_used, info.escalate_reason);
                    CHECK(info.final_hpl_err <= hpl_tol, "%s N=%d prec=%d hpl=%.3e (tol=%.3e)",
                          is_chol ? "dposv" : "dgesv", N, precs[pi], info.final_hpl_err, hpl_tol);
                    CHECK(memcmp(A, A_orig, (size_t)lda * (size_t)N * sizeof(double)) == 0,
                          "%s N=%d A modified!", is_chol ? "dposv" : "dgesv", N);

                    /* Verify B padding rows [N..ldb) untouched bit-for-bit! */
                    for (int c = 0; c < nrhs; ++c) {
                        const void *p_got = B_work + (size_t)c * (size_t)ldb + (size_t)N;
                        const void *p_exp = B_orig + (size_t)c * (size_t)ldb + (size_t)N;
                        CHECK(memcmp(p_got, p_exp, (size_t)(ldb - N) * sizeof(double)) == 0,
                              "%s N=%d B padding modified!", is_chol ? "dposv" : "dgesv", N);
                    }

                    /* Independent double-double residual verification */
                    const double true_hpl = ref_hpl_error(N, nrhs, A_orig, lda, B_work, ldb, B_orig, ldb, is_chol);
                    CHECK(true_hpl <= hpl_tol, "%s N=%d prec=%d true_hpl=%.3e (tol=%.3e)",
                          is_chol ? "dposv" : "dgesv", N, precs[pi], true_hpl, hpl_tol);
                }

                free(A); free(A_orig); free(X_true); free(B_orig); free(B_work);
            }
        }
    }
    printf("  Sweep N=1..1024 (LU + Chol, nrhs=1..5, NaN upper canaries, padding checks) PASS\n");
}

static void test_krylov_batch_and_arena(ozaki_metal_ctx_t *ctx) {
    enum { N = 1024, nrhs = 5, lda = N + 5, ldb = N + 7 };
    double *A = malloc((size_t)lda * N * sizeof(*A));
    double *A_orig = malloc((size_t)lda * N * sizeof(*A_orig));
    double *X = malloc((size_t)N * nrhs * sizeof(*X));
    double B_orig[ldb * nrhs], B[ldb * nrhs];
    const char *resident = getenv("OZAKI_MXP_RESIDENT");
    char *saved_resident = resident ? strdup(resident) : NULL;
    const int allocated = A && A_orig && X && (!resident || saved_resident);
    CHECK(allocated, "allocate 4-RHS regression fixtures");
    if (!allocated) {
        free(A); free(A_orig); free(X); free(saved_resident);
        return;
    }

    const int bf16_ok = ozaki_mxp_bf16_supported_for_test(ctx);
    const int budget = ozaki_cpu_thread_budget();
    const int min_workers = !ozaki_cpu_sme_neon_available() && budget > 1 ? 2 : 1;
    uint64_t rng = UINT64_C(0x54e561d49082cb35);
    for (int c = 0; c < nrhs; ++c) {
        for (int i = 0; i < N; ++i) X[c * N + i] = rng_uniform(&rng);
        for (int i = N; i < ldb; ++i) {
            B_orig[c * ldb + i] = u64_to_f64(UINT64_C(0x7ff8000030000000) + c * ldb + i);
        }
    }
    for (int chol = 0; chol < 2; ++chol) {
        if (chol) fill_well_cond_spd(N, A, lda, 1.0, &rng, 1);
        else fill_well_cond_lu(N, A, lda, 1.0, &rng);
        for (int j = 0; j < N; ++j) {
            for (int i = N; i < lda; ++i) {
                A[j * lda + i] = u64_to_f64(UINT64_C(0x7ff8000040000000) + j * lda + i);
            }
        }
        memcpy(A_orig, A, (size_t)lda * N * sizeof(*A));
        compute_rhs(N, nrhs, A, lda, chol, X, N, B_orig, ldb);
        for (int bf16 = 0; bf16 <= (bf16_ok == 1); ++bf16) {
            const char *prec = bf16 ? "bf16" : "fp16";
            const char *solver = chol ? "dposv_mxp" : "dgesv_mxp";
            // AUTO storage switches at N=2048. Force resident 2B at N=1024 for the unit test.
            const int env_rc = setenv("OZAKI_MXP_RESIDENT", prec, 1);
            CHECK(env_rc == 0, "select %s resident storage", prec);
            if (env_rc != 0) continue;
            memcpy(B, B_orig, sizeof(B));
            ozaki_mxp_options_t opts;
            ozaki_mxp_options_init(&opts);
            opts.stage1_prec = bf16 ? OZAKI_MXP_PREC_BF16 : OZAKI_MXP_PREC_FP16;
            ozaki_mxp_info_t info = {0};
            const int rc = chol ? ozaki_metal_dposv_mxp(ctx, N, nrhs, A, lda, B, ldb, &opts, &info)
                                : ozaki_metal_dgesv_mxp(ctx, N, nrhs, A, lda, B, ldb, &opts, &info);
            int workers, waves, scalar;
            ozaki_mxp_batch_stats_for_test(&workers, &waves, &scalar);
            CHECK(rc == 0 && info.stage_used == 1 && info.stage1_prec_used == opts.stage1_prec &&
                  workers >= min_workers && workers <= budget && waves == 1 && scalar == 1,
                  "%s %s: rc=%d stage=%d prec=%d workers=%d waves=%d scalar=%d",
                  solver, prec, rc, info.stage_used, info.stage1_prec_used, workers, waves, scalar);
            CHECK(memcmp(A, A_orig, (size_t)lda * N * sizeof(*A)) == 0, "%s %s changed A", solver, prec);
            for (int c = 0; c < nrhs; ++c) {
                CHECK(memcmp(B + c * ldb + N, B_orig + c * ldb + N, (ldb - N) * sizeof(*B)) == 0,
                      "%s %s changed RHS %d padding", solver, prec, c);
            }
            const double hpl = ref_hpl_error(N, nrhs, A_orig, lda, B, ldb, B_orig, ldb, chol);
            CHECK(hpl <= 0.003, "%s %s HPL %.3e exceeds 0.003", solver, prec, hpl);
            printf("  %s %s N=%d nrhs=%d workers=%d waves=%d scalar=%d HPL=%.3e\n",
                   solver, prec, N, nrhs, workers, waves, scalar, hpl);
        }
    }
    CHECK((saved_resident ? setenv("OZAKI_MXP_RESIDENT", saved_resident, 1) : unsetenv("OZAKI_MXP_RESIDENT")) == 0,
          "restore OZAKI_MXP_RESIDENT");
    free(A); free(A_orig); free(X); free(saved_resident);

    const int reclaimed = ozaki_mxp_arena_backing_for_test(ctx);
    CHECK(reclaimed && ozaki_mxp_cached_workspace_bytes_for_test() == 0,
          "MxP budget rejection and heap/mmap switches evict the old plane; trim unmaps the final plane");
    if (reclaimed) puts("  MxP heap/mmap backing switches and trim verified");
}

/* ============================================================================
 * Test 4: Full Three-Stage Adaptive Rocket Escalation Ladder (LU & Cholesky)
 * ============================================================================ */
static void test_three_stage_rocket_ladder(ozaki_metal_ctx_t *ctx) {
    printf("[4/6] Three-Stage Adaptive Rocket Escalation Ladder (LU & Cholesky)...\n");
    uint64_t rng = 0x55AA55AA13572468ULL;

    /* Rung A: Well-conditioned (kappa ~ 1e2, N = 512) -> Stage 1 */
    for (int is_chol = 0; is_chol <= 1; ++is_chol) {
        const int N = 512;
        double *A = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        double *A_orig = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        double *X_true = (double *)malloc((size_t)N * sizeof(double));
        double *B = (double *)malloc((size_t)N * sizeof(double));
        double *B_orig = (double *)malloc((size_t)N * sizeof(double));
        build_kappa_matrix(N, A, N, 1e2, is_chol, 0xA001ULL + (uint64_t)is_chol);
        memcpy(A_orig, A, (size_t)N * (size_t)N * sizeof(double));
        for (int i = 0; i < N; ++i) X_true[i] = rng_uniform(&rng);
        compute_rhs(N, 1, A, N, is_chol, X_true, N, B_orig, N);
        memcpy(B, B_orig, (size_t)N * sizeof(double));

        ozaki_mxp_options_t opts;
        ozaki_mxp_options_init(&opts);
        ozaki_mxp_info_t info;
        const int rc = is_chol
            ? ozaki_metal_dposv_mxp(ctx, N, 1, A, N, B, N, &opts, &info)
            : ozaki_metal_dgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info);
        const double thpl = ref_hpl_error(N, 1, A_orig, N, B, N, B_orig, N, is_chol);
        CHECK(rc == 0 && info.stage_used == 1 && info.escalated_1_to_2 == 0 &&
              info.escalated_2_to_3 == 0 && info.escalate_reason == 0 && thpl <= 0.01,
              "Rung A (%s kappa=1e2): rc=%d stage=%d hpl=%.3e", is_chol ? "Chol" : "LU", rc, info.stage_used, thpl);
        CHECK(memcmp(A, A_orig, (size_t)N * (size_t)N * sizeof(double)) == 0, "Rung A A untouched");
        printf("  Rung A (%s kappa=1e2):  stage=%d prec=%d iters=%d hpl=%.2e time=%.2fms (PASS)\n",
               is_chol ? "Chol" : "LU  ", info.stage_used, info.stage1_prec_used, info.krylov_iters, thpl, info.total_ms);
        free(A); free(A_orig); free(X_true); free(B); free(B_orig);
    }

    /* Rung B: Uniform Extreme Scale (1e+150 and 1e-150, N = 256) -> Stage 1! */
    const double scales[] = {1.0e150, 1.0e-150};
    for (int si = 0; si < 2; ++si) {
        for (int is_chol = 0; is_chol <= 1; ++is_chol) {
            const int N = 256;
            double *A = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
            double *A_orig = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
            double *X_true = (double *)malloc((size_t)N * sizeof(double));
            double *B = (double *)malloc((size_t)N * sizeof(double));
            double *B_orig = (double *)malloc((size_t)N * sizeof(double));
            if (is_chol) fill_well_cond_spd(N, A, N, scales[si], &rng, 1);
            else         fill_well_cond_lu(N, A, N, scales[si], &rng);
            memcpy(A_orig, A, (size_t)N * (size_t)N * sizeof(double));
            for (int i = 0; i < N; ++i) X_true[i] = 0.5 + 0.5 * rng_uniform(&rng);
            compute_rhs(N, 1, A, N, is_chol, X_true, N, B_orig, N);
            memcpy(B, B_orig, (size_t)N * sizeof(double));

            ozaki_mxp_options_t opts;
            ozaki_mxp_options_init(&opts);
            ozaki_mxp_info_t info;
            const int rc = is_chol
                ? ozaki_metal_dposv_mxp(ctx, N, 1, A, N, B, N, &opts, &info)
                : ozaki_metal_dgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info);
            const double thpl = ref_hpl_error(N, 1, A_orig, N, B, N, B_orig, N, is_chol);
            double x_err = 0.0, x_norm = 0.0;
            for (int i = 0; i < N; ++i) {
                const double e = fabs(B[i] - X_true[i]);
                if (e > x_err) x_err = e;
                if (fabs(X_true[i]) > x_norm) x_norm = fabs(X_true[i]);
            }
            const double x_rel = x_err / x_norm;
            CHECK(rc == 0 && info.stage_used == 1 && thpl <= 0.01 && x_rel < 1e-12,
                  "Rung B (%s scale=%.0e): rc=%d stage=%d hpl=%.3e x_rel=%.3e",
                  is_chol ? "Chol" : "LU", scales[si], rc, info.stage_used, thpl, x_rel);
            CHECK(memcmp(A, A_orig, (size_t)N * (size_t)N * sizeof(double)) == 0, "Rung B A untouched");
            printf("  Rung B (%s %.0e):   stage=%d iters=%d hpl=%.2e x_rel=%.2e (PASS)\n",
                   is_chol ? "Chol" : "LU  ", scales[si], info.stage_used, info.krylov_iters, thpl, x_rel);
            free(A); free(A_orig); free(X_true); free(B); free(B_orig);
        }
    }

    /* Rung C: Wide Dynamic Range (Interleaved 1e+40 / 1e-40, N = 256)
     * -> Instant 0 ms preflight skip straight to Stage 2 (escalate_reason == 1),
     *    HPL <= 0.01 AND e_hi/e_lo <= 1e-10! */
    for (int is_chol = 0; is_chol <= 1; ++is_chol) {
        const int N = 256;
        double *A = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
        double *A_orig = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
        double *X_true = (double *)malloc((size_t)N * sizeof(double));
        double *B = (double *)malloc((size_t)N * sizeof(double));
        double *B_orig = (double *)malloc((size_t)N * sizeof(double));

        /* Build well-conditioned core A0, then apply interleaved D = diag(1e+20, 1e-20, ...)
         * for Cholesky (A = D * A0 * D => diagonals 1e+40 and 1e-40, off-diags 1e+40/1/1e-40!)
         * and row-scale R = diag(1e+40, 1e-40, ...) for LU (rows alternate 1e+40 and 1e-40!). */
        if (is_chol) {
            fill_well_cond_spd(N, A, N, 1.0, &rng, 0);
            for (int j = 0; j < N; ++j) {
                const double dj = (j & 1) ? 1.0e-20 : 1.0e+20;
                for (int i = j; i < N; ++i) {
                    const double di = (i & 1) ? 1.0e-20 : 1.0e+20;
                    A[(size_t)j * (size_t)N + (size_t)i] *= (di * dj);
                }
                for (int i = 0; i < j; ++i) {
                    A[(size_t)j * (size_t)N + (size_t)i] =
                        u64_to_f64(0x7FF8000000002000ULL + (uint64_t)(i * 19 + j));
                }
            }
            for (int i = 0; i < N; ++i) {
                /* Balance x_true so D*x_true ~ O(1): x_hi ~ 1e-20, x_lo ~ 1e+20 */
                X_true[i] = ((i & 1) ? 1.0e+20 : 1.0e-20) * (1.0 + 0.25 * rng_uniform(&rng));
            }
        } else {
            fill_well_cond_lu(N, A, N, 1.0, &rng);
            for (int j = 0; j < N; ++j) {
                for (int i = 0; i < N; ++i) {
                    const double ri = (i & 1) ? 1.0e-40 : 1.0e+40;
                    A[(size_t)j * (size_t)N + (size_t)i] *= ri;
                }
            }
            for (int i = 0; i < N; ++i) X_true[i] = 1.0 + 0.25 * rng_uniform(&rng);
        }
        memcpy(A_orig, A, (size_t)N * (size_t)N * sizeof(double));
        compute_rhs(N, 1, A, N, is_chol, X_true, N, B_orig, N);
        memcpy(B, B_orig, (size_t)N * sizeof(double));

        ozaki_mxp_options_t opts;
        ozaki_mxp_options_init(&opts);
        opts.solver_opts.nb = 64;
        opts.solver_opts.gpu_min_trailing = 64;
        ozaki_mxp_info_t info;
        const int rc = is_chol
            ? ozaki_metal_dposv_mxp(ctx, N, 1, A, N, B, N, &opts, &info)
            : ozaki_metal_dgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info);
        const double thpl = ref_hpl_error(N, 1, A_orig, N, B, N, B_orig, N, is_chol);

        double e_hi = 0.0, n_hi = 0.0, e_lo = 0.0, n_lo = 0.0;
        for (int i = 0; i < N; ++i) {
            const double err = fabs(B[i] - X_true[i]);
            const double val = fabs(X_true[i]);
            if (i & 1) {
                if (err > e_lo) e_lo = err;
                if (val > n_lo) n_lo = val;
            } else {
                if (err > e_hi) e_hi = err;
                if (val > n_hi) n_hi = val;
            }
        }
        const double rel_hi = e_hi / n_hi;
        const double rel_lo = e_lo / n_lo;

        CHECK(rc == 0, "Rung C (%s 1e+-40) rc=%d", is_chol ? "Chol" : "LU", rc);
        CHECK(info.stage_used == 2, "Rung C (%s) expected stage 2 got %d", is_chol ? "Chol" : "LU", info.stage_used);
        CHECK(info.escalate_reason == OZAKI_MXP_ESCALATE_RANGE_PREFLIGHT,
              "Rung C (%s) expected reason=1 got %d", is_chol ? "Chol" : "LU", info.escalate_reason);
        CHECK(info.stage1_prec_used == 0 && info.stage1_factor_ms == 0.0,
              "Rung C (%s) expected instant 0ms Stage 1 skip", is_chol ? "Chol" : "LU");
        CHECK(info.escalated_1_to_2 == 1 && info.escalated_2_to_3 == 0,
              "Rung C (%s) escalation flags 1->2=%d 2->3=%d", is_chol ? "Chol" : "LU",
              info.escalated_1_to_2, info.escalated_2_to_3);
        CHECK(thpl <= 0.01 && rel_hi <= 1e-10 && rel_lo <= 1e-10,
              "Rung C (%s) hpl=%.3e rel_hi=%.3e rel_lo=%.3e", is_chol ? "Chol" : "LU", thpl, rel_hi, rel_lo);
        CHECK(memcmp(A, A_orig, (size_t)N * (size_t)N * sizeof(double)) == 0, "Rung C A untouched");
        printf("  Rung C (%s 1e+-40):  stage=%d reason=%d s1_ms=%.2f hpl=%.2e e_hi=%.2e e_lo=%.2e (PASS)\n",
               is_chol ? "Chol" : "LU  ", info.stage_used, info.escalate_reason, info.stage1_factor_ms,
               thpl, rel_hi, rel_lo);

        free(A); free(A_orig); free(X_true); free(B); free(B_orig);
    }

    /* Rung D: Medium Ill-Conditioned (kappa = 1e7, N = 384, random O(1) RHS, FP16 Stage 1)
     * -> Stage 1 FP16 escalates cleanly to Stage 2 (Ozaki-II s=10), HPL <= 0.01! */
    for (int is_chol = 0; is_chol <= 1; ++is_chol) {
        const int N = 384;
        double *A = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        double *A_orig = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        double *B = (double *)malloc((size_t)N * sizeof(double));
        double *B_orig = (double *)malloc((size_t)N * sizeof(double));
        build_kappa_matrix(N, A, N, 1.0e7, is_chol, 0xD001ULL + (uint64_t)is_chol);
        memcpy(A_orig, A, (size_t)N * (size_t)N * sizeof(double));
        for (int i = 0; i < N; ++i) B_orig[i] = rng_uniform(&rng);
        memcpy(B, B_orig, (size_t)N * sizeof(double));

        ozaki_mxp_options_t opts;
        ozaki_mxp_options_init(&opts);
        opts.stage1_prec = OZAKI_MXP_PREC_FP16;
        opts.nb = 64;
        opts.solver_opts.nb = 64;
        opts.solver_opts.gpu_min_trailing = 64;
        ozaki_mxp_info_t info;
        const int rc = is_chol
            ? ozaki_metal_dposv_mxp(ctx, N, 1, A, N, B, N, &opts, &info)
            : ozaki_metal_dgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info);
        const double thpl = ref_hpl_error(N, 1, A_orig, N, B, N, B_orig, N, is_chol);

        CHECK(rc == 0 && info.stage_used == 2 && info.escalated_1_to_2 == 1 && info.escalated_2_to_3 == 0,
              "Rung D (%s kappa=1e7): rc=%d stage=%d 1->2=%d 2->3=%d reason=%d hpl=%.3e",
              is_chol ? "Chol" : "LU", rc, info.stage_used, info.escalated_1_to_2,
              info.escalated_2_to_3, info.escalate_reason, thpl);
        CHECK(thpl <= 0.01, "Rung D (%s kappa=1e7) hpl=%.3e", is_chol ? "Chol" : "LU", thpl);
        if (info.escalate_reason == OZAKI_MXP_ESCALATE_KRYLOV_NONCONVERGED) {
            CHECK(info.krylov_iters <= 12,
                  "Rung D (%s kappa=1e7) expected early Krylov abort <=12 iters, got %d",
                  is_chol ? "Chol" : "LU", info.krylov_iters);
        }
        CHECK(memcmp(A, A_orig, (size_t)N * (size_t)N * sizeof(double)) == 0, "Rung D A untouched");
        printf("  Rung D (%s kappa=1e7):  stage=%d 1->2=%d 2->3=%d reason=%d it=%d hpl=%.2e (PASS)\n",
               is_chol ? "Chol" : "LU  ", info.stage_used, info.escalated_1_to_2,
               info.escalated_2_to_3, info.escalate_reason, info.krylov_iters, thpl);
        free(A); free(A_orig); free(B); free(B_orig);
    }

    /* Rung E: Extreme Ill-Conditioned (bimodal kappa = 1e12, N = 384, random O(1) RHS)
     * -> Stage 1 -> Stage 2 (s=10 ceiling exceeded!) -> Stage 3 (s=16 full FP64!), HPL <= 0.01! */
    for (int is_chol = 0; is_chol <= 1; ++is_chol) {
        const int N = 384;
        double *A = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        double *A_orig = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        double *B = (double *)malloc((size_t)N * sizeof(double));
        double *B_orig = (double *)malloc((size_t)N * sizeof(double));
        build_kappa_matrix_ex(N, A, N, 1.0e12, is_chol, 1, 0xE001ULL + (uint64_t)is_chol);
        memcpy(A_orig, A, (size_t)N * (size_t)N * sizeof(double));
        for (int i = 0; i < N; ++i) B_orig[i] = rng_uniform(&rng);
        memcpy(B, B_orig, (size_t)N * sizeof(double));

        ozaki_mxp_options_t opts;
        ozaki_mxp_options_init(&opts);
        opts.stage1_prec = OZAKI_MXP_PREC_FP16;
        opts.nb = 64;
        opts.solver_opts.nb = 64;
        opts.solver_opts.gpu_min_trailing = 64;
        ozaki_mxp_info_t info;
        const int rc = is_chol
            ? ozaki_metal_dposv_mxp(ctx, N, 1, A, N, B, N, &opts, &info)
            : ozaki_metal_dgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info);
        const double thpl = ref_hpl_error(N, 1, A_orig, N, B, N, B_orig, N, is_chol);

        CHECK(rc == 0 && info.stage_used == 3 && info.escalated_1_to_2 == 1 && info.escalated_2_to_3 == 1,
              "Rung E (%s kappa=1e12): rc=%d stage=%d 1->2=%d 2->3=%d reason=%d hpl=%.3e",
              is_chol ? "Chol" : "LU", rc, info.stage_used, info.escalated_1_to_2,
              info.escalated_2_to_3, info.escalate_reason, thpl);
        CHECK(thpl <= 0.01, "Rung E (%s kappa=1e12) hpl=%.3e", is_chol ? "Chol" : "LU", thpl);
        CHECK(memcmp(A, A_orig, (size_t)N * (size_t)N * sizeof(double)) == 0, "Rung E A untouched");
        printf("  Rung E (%s kappa=1e12): stage=%d 1->2=%d 2->3=%d reason=%d hpl=%.2e (PASS)\n",
               is_chol ? "Chol" : "LU  ", info.stage_used, info.escalated_1_to_2,
               info.escalated_2_to_3, info.escalate_reason, thpl);
        free(A); free(A_orig); free(B); free(B_orig);
    }
}

/* ============================================================================
 * Test 5: Exact LAPACK Singular / Non-SPD / NaN Diagonal & Bypass Modes
 * ============================================================================ */
static void test_singular_nonspd_and_modes(ozaki_metal_ctx_t *ctx) {
    printf("[5/6] Singular LU, non-SPD Chol, NaN diag & Stage 2/3 forced modes...\n");
    uint64_t rng = 0x777788889999AAAAULL;
    const int N = 128;

    /* 1. True singular LU (zero column at index 17 -> info == 18) */
    {
        double *A = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        double *A_orig = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        double *B = (double *)malloc((size_t)N * sizeof(double));
        fill_well_cond_lu(N, A, N, 1.0, &rng);
        for (int i = 0; i < N; ++i) A[(size_t)17 * (size_t)N + (size_t)i] = 0.0;
        memcpy(A_orig, A, (size_t)N * (size_t)N * sizeof(double));
        for (int i = 0; i < N; ++i) B[i] = 1.0;

        ozaki_mxp_info_t info;
        const int rc = ozaki_metal_dgesv_mxp(ctx, N, 1, A, N, B, N, NULL, &info);
        CHECK(rc == 18, "singular LU expected info==18 got %d", rc);
        CHECK(memcmp(A, A_orig, (size_t)N * (size_t)N * sizeof(double)) == 0, "singular LU A untouched");
        free(A); free(A_orig); free(B);
    }

    /* 2. True non-SPD Cholesky (negative diagonal at index 19 -> info == 20) */
    {
        double *A = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        double *A_orig = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        double *B = (double *)malloc((size_t)N * sizeof(double));
        fill_well_cond_spd(N, A, N, 1.0, &rng, 1);
        A[(size_t)19 * (size_t)N + (size_t)19] = -5.0;
        memcpy(A_orig, A, (size_t)N * (size_t)N * sizeof(double));
        for (int i = 0; i < N; ++i) B[i] = 1.0;

        ozaki_mxp_info_t info;
        const int rc = ozaki_metal_dposv_mxp(ctx, N, 1, A, N, B, N, NULL, &info);
        CHECK(rc == 20, "non-SPD Chol expected info==20 got %d", rc);
        CHECK(memcmp(A, A_orig, (size_t)N * (size_t)N * sizeof(double)) == 0, "non-SPD Chol A untouched");
        free(A); free(A_orig); free(B);
    }

    /* 3. Cholesky with NaN diagonal at index 5 -> info == 6 */
    {
        double *A = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        double *A_orig = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        double *B = (double *)malloc((size_t)N * sizeof(double));
        fill_well_cond_spd(N, A, N, 1.0, &rng, 1);
        A[(size_t)5 * (size_t)N + (size_t)5] = NAN;
        memcpy(A_orig, A, (size_t)N * (size_t)N * sizeof(double));
        for (int i = 0; i < N; ++i) B[i] = 1.0;

        ozaki_mxp_info_t info;
        const int rc = ozaki_metal_dposv_mxp(ctx, N, 1, A, N, B, N, NULL, &info);
        CHECK(rc == 6, "NaN-diag Chol expected info==6 got %d", rc);
        CHECK(memcmp(A, A_orig, (size_t)N * (size_t)N * sizeof(double)) == 0, "NaN-diag Chol A untouched");
        free(A); free(A_orig); free(B);
    }

    /* 4. Forced STAGE2_ONLY, STAGE3_ONLY, disable_stage1, disable_stage2 */
    {
        double *A = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        double *X_true = (double *)malloc((size_t)N * sizeof(double));
        double *B_orig = (double *)malloc((size_t)N * sizeof(double));
        double *B = (double *)malloc((size_t)N * sizeof(double));
        fill_well_cond_lu(N, A, N, 1.0, &rng);
        for (int i = 0; i < N; ++i) X_true[i] = rng_uniform(&rng);
        compute_rhs(N, 1, A, N, 0, X_true, N, B_orig, N);

        ozaki_mxp_options_t opts;
        ozaki_mxp_info_t info;

        ozaki_mxp_options_init(&opts);
        opts.stage1_prec = OZAKI_MXP_PREC_STAGE2_ONLY;
        memcpy(B, B_orig, (size_t)N * sizeof(double));
        CHECK(ozaki_metal_dgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info) == 0 &&
              info.stage_used == 2 && info.stage1_prec_used == 0 &&
              info.escalate_reason == OZAKI_MXP_ESCALATE_FORCED && info.final_hpl_err <= 0.01,
              "STAGE2_ONLY mode");

        ozaki_mxp_options_init(&opts);
        opts.stage1_prec = OZAKI_MXP_PREC_STAGE3_ONLY;
        memcpy(B, B_orig, (size_t)N * sizeof(double));
        CHECK(ozaki_metal_dgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info) == 0 &&
              info.stage_used == 3 && info.stage1_prec_used == 0 &&
              info.escalate_reason == OZAKI_MXP_ESCALATE_FORCED && info.final_hpl_err <= 0.01,
              "STAGE3_ONLY mode");

        ozaki_mxp_options_init(&opts);
        opts.disable_stage1 = 1;
        opts.disable_stage2 = 1;
        memcpy(B, B_orig, (size_t)N * sizeof(double));
        CHECK(ozaki_metal_dgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info) == 0 &&
              info.stage_used == 3 && info.final_hpl_err <= 0.01,
              "disable_stage1 + disable_stage2");

        /* 5. OZAKI_MXP_PREC env knob honors AUTO override cleanly */
        setenv("OZAKI_MXP_PREC", "fp32", 1);
        ozaki_mxp_options_init(&opts);
        memcpy(B, B_orig, (size_t)N * sizeof(double));
        CHECK(ozaki_metal_dgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info) == 0 &&
              info.stage_used == 1 && info.stage1_prec_used == OZAKI_MXP_PREC_FP32 &&
              info.final_hpl_err <= 0.01,
              "OZAKI_MXP_PREC=fp32 env override");
        setenv("OZAKI_MXP_PREC", "fp16", 1);
        memcpy(B, B_orig, (size_t)N * sizeof(double));
        CHECK(ozaki_metal_dgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info) == 0 &&
              info.stage_used == 1 && info.stage1_prec_used == OZAKI_MXP_PREC_FP16 &&
              info.final_hpl_err <= 0.01,
              "OZAKI_MXP_PREC=fp16 env override");
        unsetenv("OZAKI_MXP_PREC");

        free(A); free(X_true); free(B_orig); free(B);
    }

    /* 6. Wave 2 Schedule A+ single-CB OZAKI_MXP_TRTRI=1 at N=1536, nb=256 (FP16/BF16/FP32) */
    {
        const int Nt = 1536;
        const int bf16_ok = ozaki_mxp_bf16_supported_for_test(ctx);
        double *A = (double *)malloc((size_t)Nt * (size_t)Nt * sizeof(double));
        double *A_orig = (double *)malloc((size_t)Nt * (size_t)Nt * sizeof(double));
        double *X_true = (double *)malloc((size_t)Nt * sizeof(double));
        double *B_orig = (double *)malloc((size_t)Nt * sizeof(double));
        double *B = (double *)malloc((size_t)Nt * sizeof(double));
        fill_well_cond_lu(Nt, A, Nt, 1.0, &rng);
        memcpy(A_orig, A, (size_t)Nt * (size_t)Nt * sizeof(double));
        for (int i = 0; i < Nt; ++i) X_true[i] = rng_uniform(&rng);
        compute_rhs(Nt, 1, A, Nt, 0, X_true, Nt, B_orig, Nt);

        const int t_precs[] = {OZAKI_MXP_PREC_FP16, OZAKI_MXP_PREC_BF16, OZAKI_MXP_PREC_FP32};
        const char *t_names[] = {"FP16", "BF16", "FP32"};
        setenv("OZAKI_MXP_TRTRI", "1", 1);
        for (int pi = 0; pi < 3; ++pi) {
            if (t_precs[pi] == OZAKI_MXP_PREC_BF16 && !bf16_ok) continue;
            memcpy(B, B_orig, (size_t)Nt * sizeof(double));
            ozaki_mxp_options_t opts;
            ozaki_mxp_options_init(&opts);
            opts.nb = 256;
            opts.stage1_prec = t_precs[pi];
            ozaki_mxp_info_t info;
            const int rc = ozaki_metal_dgesv_mxp(ctx, Nt, 1, A, Nt, B, Nt, &opts, &info);
            const double thpl = ref_hpl_error(Nt, 1, A_orig, Nt, B, Nt, B_orig, Nt, 0);
            CHECK(rc == 0 && info.stage_used == 1 && thpl <= 0.01,
                  "Schedule A+ TRTRI=1 N=1536 %s rc=%d stage=%d hpl=%.3e",
                  t_names[pi], rc, info.stage_used, thpl);
            CHECK(memcmp(A, A_orig, (size_t)Nt * (size_t)Nt * sizeof(double)) == 0,
                  "Schedule A+ TRTRI=1 %s A untouched", t_names[pi]);
            printf("  Schedule A+ TRTRI=1 N=1536 %s: total=%.2fms (fac=%.2f kry=%.2f) it=%d hpl=%.2e (PASS)\n",
                   t_names[pi], info.total_ms, info.stage1_factor_ms, info.stage1_krylov_ms,
                   info.krylov_iters, thpl);
        }
        unsetenv("OZAKI_MXP_TRTRI");
        free(A); free(A_orig); free(X_true); free(B_orig); free(B);
    }

    /* 7. Round 8 Cholesky Schedule A++ (OZAKI_MXP_CHOL_TRTRI=1) at N=1536, nb=256 (FP16/BF16/FP32)
     *    + strict upper NaN canary preservation */
    {
        const int Nt = 1536;
        const int bf16_ok = ozaki_mxp_bf16_supported_for_test(ctx);
        double *A = (double *)malloc((size_t)Nt * (size_t)Nt * sizeof(double));
        double *A_orig = (double *)malloc((size_t)Nt * (size_t)Nt * sizeof(double));
        double *X_true = (double *)malloc((size_t)Nt * sizeof(double));
        double *B_orig = (double *)malloc((size_t)Nt * sizeof(double));
        double *B = (double *)malloc((size_t)Nt * sizeof(double));
        fill_well_cond_spd(Nt, A, Nt, 1.0, &rng, 1 /* poison strict upper with NaNs */);
        memcpy(A_orig, A, (size_t)Nt * (size_t)Nt * sizeof(double));
        for (int i = 0; i < Nt; ++i) X_true[i] = rng_uniform(&rng);
        compute_rhs(Nt, 1, A, Nt, 1, X_true, Nt, B_orig, Nt);

        const int t_precs[] = {OZAKI_MXP_PREC_FP16, OZAKI_MXP_PREC_BF16, OZAKI_MXP_PREC_FP32};
        const char *t_names[] = {"FP16", "BF16", "FP32"};
        setenv("OZAKI_MXP_CHOL_TRTRI", "1", 1);
        for (int pi = 0; pi < 3; ++pi) {
            if (t_precs[pi] == OZAKI_MXP_PREC_BF16 && !bf16_ok) continue;
            memcpy(B, B_orig, (size_t)Nt * sizeof(double));
            ozaki_mxp_options_t opts;
            ozaki_mxp_options_init(&opts);
            opts.nb = 256;
            opts.stage1_prec = t_precs[pi];
            ozaki_mxp_info_t info;
            const int rc = ozaki_metal_dposv_mxp(ctx, Nt, 1, A, Nt, B, Nt, &opts, &info);
            const double thpl = ref_hpl_error(Nt, 1, A_orig, Nt, B, Nt, B_orig, Nt, 1);
            CHECK(rc == 0 && info.stage_used == 1 && thpl <= 0.01,
                  "Chol Schedule A++ TRTRI=1 N=1536 %s rc=%d stage=%d hpl=%.3e",
                  t_names[pi], rc, info.stage_used, thpl);
            CHECK(memcmp(A, A_orig, (size_t)Nt * (size_t)Nt * sizeof(double)) == 0,
                  "Chol Schedule A++ TRTRI=1 %s A (incl. upper NaNs) untouched", t_names[pi]);
            printf("  Chol Schedule A++ TRTRI=1 N=1536 %s: total=%.2fms (fac=%.2f kry=%.2f) it=%d hpl=%.2e (PASS)\n",
                   t_names[pi], info.total_ms, info.stage1_factor_ms, info.stage1_krylov_ms,
                   info.krylov_iters, thpl);
        }
        unsetenv("OZAKI_MXP_CHOL_TRTRI");
        free(A); free(A_orig); free(X_true); free(B_orig); free(B);
    }

    /* 8. Round 8 Resident 2-byte trailing (OZAKI_MXP_RESIDENT=f16/bf16) + Lazy Col Trisolve (0/1)
     *    + Rectangular Tile (64x128x4) parity */
    {
        const int Nr = 1024;
        const int bf16_ok = ozaki_mxp_bf16_supported_for_test(ctx);
        double *A_lu = (double *)malloc((size_t)Nr * (size_t)Nr * sizeof(double));
        double *A_sp = (double *)malloc((size_t)Nr * (size_t)Nr * sizeof(double));
        double *X_true = (double *)malloc((size_t)Nr * sizeof(double));
        double *B_lu0 = (double *)malloc((size_t)Nr * sizeof(double));
        double *B_sp0 = (double *)malloc((size_t)Nr * sizeof(double));
        double *B = (double *)malloc((size_t)Nr * sizeof(double));
        fill_well_cond_lu(Nr, A_lu, Nr, 1.0, &rng);
        fill_well_cond_spd(Nr, A_sp, Nr, 1.0, &rng, 1);
        for (int i = 0; i < Nr; ++i) X_true[i] = rng_uniform(&rng);
        compute_rhs(Nr, 1, A_lu, Nr, 0, X_true, Nr, B_lu0, Nr);
        compute_rhs(Nr, 1, A_sp, Nr, 1, X_true, Nr, B_sp0, Nr);

        const char *res_modes[] = {"f16", "bf16"};
        const int res_precs[] = {OZAKI_MXP_PREC_FP16, OZAKI_MXP_PREC_BF16};
        for (int ri = 0; ri < 2; ++ri) {
            if (res_precs[ri] == OZAKI_MXP_PREC_BF16 && !bf16_ok) continue;
            setenv("OZAKI_MXP_RESIDENT", res_modes[ri], 1);
            for (int is_chol = 0; is_chol <= 1; ++is_chol) {
                memcpy(B, is_chol ? B_sp0 : B_lu0, (size_t)Nr * sizeof(double));
                ozaki_mxp_options_t opts;
                ozaki_mxp_options_init(&opts);
                opts.nb = 256;
                opts.stage1_prec = res_precs[ri];
                ozaki_mxp_info_t info;
                const int rc = is_chol
                    ? ozaki_metal_dposv_mxp(ctx, Nr, 1, A_sp, Nr, B, Nr, &opts, &info)
                    : ozaki_metal_dgesv_mxp(ctx, Nr, 1, A_lu, Nr, B, Nr, &opts, &info);
                const double thpl = ref_hpl_error(
                    Nr, 1, is_chol ? A_sp : A_lu, Nr, B, Nr, is_chol ? B_sp0 : B_lu0, Nr, is_chol);
                CHECK(rc == 0 && info.stage_used == 1 && thpl <= 0.01,
                      "Resident %s %s N=1024 rc=%d stage=%d hpl=%.3e",
                      res_modes[ri], is_chol ? "Chol" : "LU", rc, info.stage_used, thpl);
            }
        }
        unsetenv("OZAKI_MXP_RESIDENT");

        /* Rectangular tile 64x128x4 + TRISOLVE_COL=0/1 check */
        setenv("OZAKI_MXP_TILE", "64x128x4", 1);
        for (int col_mode = 0; col_mode <= 1; ++col_mode) {
            setenv("OZAKI_MXP_TRISOLVE_COL", col_mode ? "1" : "0", 1);
            for (int is_chol = 0; is_chol <= 1; ++is_chol) {
                memcpy(B, is_chol ? B_sp0 : B_lu0, (size_t)Nr * sizeof(double));
                ozaki_mxp_options_t opts;
                ozaki_mxp_options_init(&opts);
                opts.nb = 256;
                opts.stage1_prec = OZAKI_MXP_PREC_FP16;
                ozaki_mxp_info_t info;
                const int rc = is_chol
                    ? ozaki_metal_dposv_mxp(ctx, Nr, 1, A_sp, Nr, B, Nr, &opts, &info)
                    : ozaki_metal_dgesv_mxp(ctx, Nr, 1, A_lu, Nr, B, Nr, &opts, &info);
                const double thpl = ref_hpl_error(
                    Nr, 1, is_chol ? A_sp : A_lu, Nr, B, Nr, is_chol ? B_sp0 : B_lu0, Nr, is_chol);
                CHECK(rc == 0 && info.stage_used == 1 && thpl <= 0.01,
                      "Tile 64x128x4 col=%d %s N=1024 rc=%d stage=%d hpl=%.3e",
                      col_mode, is_chol ? "Chol" : "LU", rc, info.stage_used, thpl);
            }
        }
        unsetenv("OZAKI_MXP_TILE");
        unsetenv("OZAKI_MXP_TRISOLVE_COL");

        /* Single-CB GPU Trisolve (FP32/FP16/BF16), non-256-aligned N=1000,
         * DUAL_U12, DIRECT_READ=0/1 & non-power-of-2 bottom-up STRTRI (nb=192)! */
        {
            const int N9 = 1000;
            double *A9_lu = (double *)malloc((size_t)N9 * (size_t)N9 * sizeof(double));
            double *A9_sp = (double *)malloc((size_t)N9 * (size_t)N9 * sizeof(double));
            double *X9 = (double *)malloc((size_t)N9 * sizeof(double));
            double *B9_lu0 = (double *)malloc((size_t)N9 * sizeof(double));
            double *B9_sp0 = (double *)malloc((size_t)N9 * sizeof(double));
            double *B9 = (double *)malloc((size_t)N9 * sizeof(double));
            CHECK(A9_lu && A9_sp && X9 && B9_lu0 && B9_sp0 && B9, "alloc R9 N=1000");
            fill_well_cond_lu(N9, A9_lu, N9, 1.0, &rng);
            fill_well_cond_spd(N9, A9_sp, N9, 1.0, &rng, 1);
            for (int i = 0; i < N9; ++i) X9[i] = rng_uniform(&rng);
            compute_rhs(N9, 1, A9_lu, N9, 0, X9, N9, B9_lu0, N9);
            compute_rhs(N9, 1, A9_sp, N9, 1, X9, N9, B9_sp0, N9);

            setenv("OZAKI_MXP_GPU_TRISOLVE", "1", 1);
            const char *r9_res[3] = {"f16", "bf16", "f32"};
            const int r9_prec[3] = {OZAKI_MXP_PREC_FP16, OZAKI_MXP_PREC_BF16, OZAKI_MXP_PREC_FP32};
            for (int ri = 0; ri < 3; ++ri) {
                if (r9_prec[ri] == OZAKI_MXP_PREC_BF16 && !bf16_ok) continue;
                setenv("OZAKI_MXP_RESIDENT", r9_res[ri], 1);
                for (int dir = 0; dir <= 1; ++dir) {
                    setenv("OZAKI_MXP_DIRECT_READ", dir ? "1" : "0", 1);
                    for (int is_chol = 0; is_chol <= 1; ++is_chol) {
                        memcpy(B9, is_chol ? B9_sp0 : B9_lu0, (size_t)N9 * sizeof(double));
                        ozaki_mxp_options_t opts;
                        ozaki_mxp_options_init(&opts);
                        opts.nb = 192;
                        opts.stage1_prec = r9_prec[ri];
                        ozaki_mxp_info_t info;
                        const int rc = is_chol
                            ? ozaki_metal_dposv_mxp(ctx, N9, 1, A9_sp, N9, B9, N9, &opts, &info)
                            : ozaki_metal_dgesv_mxp(ctx, N9, 1, A9_lu, N9, B9, N9, &opts, &info);
                        const double thpl = ref_hpl_error(
                            N9, 1, is_chol ? A9_sp : A9_lu, N9, B9, N9, is_chol ? B9_sp0 : B9_lu0, N9, is_chol);
                        CHECK(rc == 0 && info.stage_used == 1 && thpl <= 0.01,
                              "R9 GPU-trsv res=%s dir=%d %s N=1000 nb=192 rc=%d st=%d hpl=%.3e",
                              r9_res[ri], dir, is_chol ? "Chol" : "LU", rc, info.stage_used, thpl);
                    }
                }
            }
            unsetenv("OZAKI_MXP_DIRECT_READ");
            unsetenv("OZAKI_MXP_RESIDENT");
            unsetenv("OZAKI_MXP_GPU_TRISOLVE");
            free(A9_lu); free(A9_sp); free(X9); free(B9_lu0); free(B9_sp0); free(B9);
            printf("  R9 Single-CB GPU Trisolve (f32/f16/bf16), DUAL_U12 & non-aligned N=1000 PASS\n");
        }

        free(A_lu); free(A_sp); free(X_true); free(B_lu0); free(B_sp0); free(B);
        printf("  Resident f16/bf16, Lazy Col Trisolve (0/1) & Tile 64x128x4 PASS\n");
    }

    /* 9. Opt-in Metal 4.1 FP8 E4M3 Trailing Mode (OZAKI_MXP_PREC=fp8; AUTO NEVER picks FP8!) */
    {
        const int fp8_ok = ozaki_mxp_fp8_supported_for_test(ctx);
        if (fp8_ok == 1) {
            const int fp8_ns[] = {512, 1024};
            for (int ni = 0; ni < 2; ++ni) {
                const int Nf = fp8_ns[ni];
                double *A_lu = (double *)malloc((size_t)Nf * (size_t)Nf * sizeof(double));
                double *A_lu0 = (double *)malloc((size_t)Nf * (size_t)Nf * sizeof(double));
                double *A_sp = (double *)malloc((size_t)Nf * (size_t)Nf * sizeof(double));
                double *A_sp0 = (double *)malloc((size_t)Nf * (size_t)Nf * sizeof(double));
                double *X_true = (double *)malloc((size_t)Nf * sizeof(double));
                double *B_lu0 = (double *)malloc((size_t)Nf * sizeof(double));
                double *B_sp0 = (double *)malloc((size_t)Nf * sizeof(double));
                double *B = (double *)malloc((size_t)Nf * sizeof(double));
                /* Scale >448.0 tests FP8 E4M3 per-panel pow2 scaling overflow immunity! */
                fill_well_cond_lu(Nf, A_lu, Nf, 1.0e4, &rng);
                fill_well_cond_spd(Nf, A_sp, Nf, 1.0e4, &rng, 1 /* upper NaN canaries */);
                memcpy(A_lu0, A_lu, (size_t)Nf * (size_t)Nf * sizeof(double));
                memcpy(A_sp0, A_sp, (size_t)Nf * (size_t)Nf * sizeof(double));
                for (int i = 0; i < Nf; ++i) X_true[i] = rng_uniform(&rng);
                compute_rhs(Nf, 1, A_lu, Nf, 0, X_true, Nf, B_lu0, Nf);
                compute_rhs(Nf, 1, A_sp, Nf, 1, X_true, Nf, B_sp0, Nf);

                /* Verify AUTO strictly NEVER auto-selects FP8! */
                if (ni == 0) {
                    unsetenv("OZAKI_MXP_PREC");
                    ozaki_mxp_options_t aopts;
                    ozaki_mxp_options_init(&aopts);
                    ozaki_mxp_info_t ainfo;
                    memcpy(B, B_lu0, (size_t)Nf * sizeof(double));
                    CHECK(ozaki_metal_dgesv_mxp(ctx, Nf, 1, A_lu, Nf, B, Nf, &aopts, &ainfo) == 0 &&
                          ainfo.stage1_prec_used == OZAKI_MXP_PREC_FP16,
                          "AUTO must stay FP16 (never FP8), got prec=%d", ainfo.stage1_prec_used);
                }

                /* Verify OZAKI_MXP_PREC=fp8 end-to-end on LU and Cholesky (HPL <= 0.01) */
                setenv("OZAKI_MXP_PREC", "fp8", 1);
                for (int is_chol = 0; is_chol <= 1; ++is_chol) {
                    memcpy(B, is_chol ? B_sp0 : B_lu0, (size_t)Nf * sizeof(double));
                    ozaki_mxp_options_t opts;
                    ozaki_mxp_options_init(&opts);
                    opts.nb = 128;
                    ozaki_mxp_info_t info;
                    const int rc = is_chol
                        ? ozaki_metal_dposv_mxp(ctx, Nf, 1, A_sp, Nf, B, Nf, &opts, &info)
                        : ozaki_metal_dgesv_mxp(ctx, Nf, 1, A_lu, Nf, B, Nf, &opts, &info);
                    const double thpl = ref_hpl_error(
                        Nf, 1, is_chol ? A_sp0 : A_lu0, Nf, B, Nf, is_chol ? B_sp0 : B_lu0, Nf, is_chol);
                    CHECK(rc == 0 && info.stage_used == 1 && info.stage1_prec_used == OZAKI_MXP_PREC_FP8 &&
                          thpl <= 0.01,
                          "FP8 E4M3 %s N=%d rc=%d stage=%d prec=%d hpl=%.3e",
                          is_chol ? "Chol" : "LU", Nf, rc, info.stage_used, info.stage1_prec_used, thpl);
                    CHECK(memcmp(is_chol ? A_sp : A_lu, is_chol ? A_sp0 : A_lu0,
                                 (size_t)Nf * (size_t)Nf * sizeof(double)) == 0,
                          "FP8 E4M3 %s N=%d A untouched", is_chol ? "Chol" : "LU", Nf);
                    printf("  FP8 E4M3 %s N=%d: total=%.2fms (fac=%.2f kry=%.2f it=%d) hpl=%.2e (PASS)\n",
                           is_chol ? "Chol" : "LU  ", Nf, info.total_ms, info.stage1_factor_ms,
                           info.stage1_krylov_ms, info.krylov_iters, thpl);
                }
                unsetenv("OZAKI_MXP_PREC");
                free(A_lu); free(A_lu0); free(A_sp); free(A_sp0);
                free(X_true); free(B_lu0); free(B_sp0); free(B);
            }
        } else {
            printf("  FP8 E4M3 opt-in path skipped cleanly (not supported on this device/OS)\n");
        }
    }
    printf("  Singular LU, non-SPD Chol, NaN diag, env knobs & TRTRI PASS\n");
}

/* ============================================================================
 * Test 6: Local M2 Performance & Lookahead Telemetry Sanity (N = 1024)
 * ============================================================================ */
static void test_m2_perf_sanity(ozaki_metal_ctx_t *ctx) {
    printf("[6/6] Local M2 N=1024 timing & lookahead telemetry check...\n");
    const int N = 1024;
    uint64_t rng = 0x20261204FACEB00CULL;

    for (int is_chol = 0; is_chol <= 1; ++is_chol) {
        double *A = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        double *X_true = (double *)malloc((size_t)N * sizeof(double));
        double *B_orig = (double *)malloc((size_t)N * sizeof(double));
        double *B = (double *)malloc((size_t)N * sizeof(double));
        if (!A || !X_true || !B_orig || !B) {
            CHECK(0, "OOM allocating M2 performance test N=%d", N);
            free(A); free(X_true); free(B_orig); free(B);
            return;
        }
        if (is_chol) fill_well_cond_spd(N, A, N, 1.0, &rng, 1);
        else         fill_well_cond_lu(N, A, N, 1.0, &rng);
        for (int i = 0; i < N; ++i) X_true[i] = rng_uniform(&rng);
        compute_rhs(N, 1, A, N, is_chol, X_true, N, B_orig, N);

        const int modes[] = {
            OZAKI_MXP_PREC_FP16, OZAKI_MXP_PREC_BF16, OZAKI_MXP_PREC_FP32,
            OZAKI_MXP_PREC_STAGE2_ONLY, OZAKI_MXP_PREC_STAGE3_ONLY
        };
        const char *names[] = {"Stage1-FP16", "Stage1-BF16", "Stage1-FP32", "Stage2-s10 ", "Stage3-s16 "};
        const double flops = is_chol
            ? ((1.0 / 3.0) * (double)N * (double)N * (double)N)
            : ((2.0 / 3.0) * (double)N * (double)N * (double)N);

        for (int mi = 0; mi < 5; ++mi) {
            memcpy(B, B_orig, (size_t)N * sizeof(double));
            ozaki_mxp_options_t opts;
            ozaki_mxp_options_init(&opts);
            opts.stage1_prec = modes[mi];
            ozaki_mxp_info_t info;
            const int rc = is_chol
                ? ozaki_metal_dposv_mxp(ctx, N, 1, A, N, B, N, &opts, &info)
                : ozaki_metal_dgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info);
            CHECK(rc == 0 && info.final_hpl_err <= 0.01,
                  "M2 N=1024 %s %s rc=%d hpl=%.3e", is_chol ? "Chol" : "LU", names[mi], rc, info.final_hpl_err);
            if (rc != 0) continue;
            const double gflops = (info.total_ms > 0.0) ? (flops / (info.total_ms * 1e6)) : 0.0;
            printf("  %s N=1024 %s: total=%.2fms (s1_fac=%.2f s1_kry=%.2f gpu=%.2f ovlp=%.2f it=%d) %.1f GF hpl=%.2e\n",
                   is_chol ? "Chol" : "LU  ", names[mi], info.total_ms,
                   info.stage1_factor_ms, info.stage1_krylov_ms,
                   info.gpu_trailing_ms, info.lookahead_overlap_ms,
                   info.krylov_iters, gflops, info.final_hpl_err);
        }

        free(A); free(X_true); free(B_orig); free(B);
    }
}

static int cmp_double_asc(const void *a, const void *b) {
    const double da = *(const double *)a;
    const double db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static void fill_bench_matrix(int N, double *A, int is_chol, int ginibre) {
    const double diag_boost = is_chol ? ((double)N + 2.5) : (sqrt((double)N) + 2.0);
    for (int j = 0; j < N; ++j) {
        uint64_t st = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)(j + 1) * 0xBF58476D1CE4E5B9ULL)
                                            ^ (is_chol ? 0x55AAULL : 0xAA55ULL);
        double *col = A + (size_t)j * (size_t)N;
        if (is_chol) {
            for (int i = 0; i < j; ++i) col[i] = 0.0;
            col[j] = diag_boost + 0.5 * fabs(rng_uniform(&st));
            for (int i = j + 1; i < N; ++i) {
                col[i] = 0.5 * rng_uniform(&st);
            }
        } else {
            for (int i = 0; i < N; ++i) {
                col[i] = rng_uniform(&st);
            }
            if (!ginibre) {
                col[j] += ((j & 1) ? -diag_boost : diag_boost);
            }
        }
    }
}

static void compute_bench_rhs(int N, const double *A, int is_chol, const double *x_true, double *b) {
    memset(b, 0, (size_t)N * sizeof(double));
    if (!is_chol) {
        for (int j = 0; j < N; ++j) {
            const double xj = x_true[j];
            const double *col = A + (size_t)j * (size_t)N;
            for (int i = 0; i < N; ++i) b[i] = fma(col[i], xj, b[i]);
        }
    } else {
        for (int j = 0; j < N; ++j) {
            const double xj = x_true[j];
            const double *col = A + (size_t)j * (size_t)N;
            double dot = 0.0;
            for (int i = j + 1; i < N; ++i) {
                const double v = col[i];
                b[i] = fma(v, xj, b[i]);
                dot = fma(v, x_true[i], dot);
            }
            b[j] = fma(col[j], xj, b[j] + dot);
        }
    }
}

static void run_bench_case(
    ozaki_metal_ctx_t *ctx, int N, int is_chol, int mode, const char *mode_name,
    const double *A, const double *B_orig, const double *X_true, int runs) {
    double *B = (double *)malloc((size_t)N * sizeof(double));
    if (!B) {
        fprintf(stderr, "FAIL: malloc B failed\n");
        g_failures++;
        return;
    }
    const double flops = is_chol
        ? ((1.0 / 3.0) * (double)N * (double)N * (double)N)
        : ((2.0 / 3.0) * (double)N * (double)N * (double)N);
    double times[16];
    ozaki_mxp_info_t infos[16];
    const int nruns = (runs < 1) ? 1 : ((runs > 16) ? 16 : runs);
    int best_idx = 0;
    double x_rel_last = 0.0;

    for (int r = 0; r < nruns; ++r) {
        memcpy(B, B_orig, (size_t)N * sizeof(double));
        ozaki_mxp_options_t opts;
        ozaki_mxp_options_init(&opts);
        opts.stage1_prec = mode;
        ozaki_mxp_info_t info;
        const int rc = is_chol
            ? ozaki_metal_dposv_mxp(ctx, N, 1, A, N, B, N, &opts, &info)
            : ozaki_metal_dgesv_mxp(ctx, N, 1, A, N, B, N, &opts, &info);
        CHECK(rc == 0 && info.final_hpl_err <= 0.01,
              "Bench %s N=%d %s run %d rc=%d hpl=%.3e",
              is_chol ? "Chol" : "LU", N, mode_name, r, rc, info.final_hpl_err);
        if (rc != 0) {
            free(B);
            return;
        }
        times[r] = info.total_ms;
        infos[r] = info;
        if (info.total_ms < infos[best_idx].total_ms) best_idx = r;
        double me = 0.0, mx = 0.0;
        for (int i = 0; i < N; ++i) {
            const double e = fabs(B[i] - X_true[i]);
            const double xv = fabs(X_true[i]);
            if (e > me) me = e;
            if (xv > mx) mx = xv;
        }
        x_rel_last = (mx > 0.0) ? (me / mx) : me;
    }
    double sorted[16];
    memcpy(sorted, times, (size_t)nruns * sizeof(double));
    qsort(sorted, (size_t)nruns, sizeof(double), cmp_double_asc);
    const double med_ms = sorted[nruns / 2];
    int med_idx = best_idx;
    for (int r = 0; r < nruns; ++r) {
        if (times[r] == med_ms) { med_idx = r; break; }
    }
    const ozaki_mxp_info_t *mi = &infos[med_idx];
    const double med_tf = (med_ms > 0.0) ? (flops / (med_ms * 1e9)) : 0.0;
    const double best_tf = (infos[best_idx].total_ms > 0.0) ? (flops / (infos[best_idx].total_ms * 1e9)) : 0.0;
    const double fac_tf = (mi->stage1_factor_ms > 0.0) ? (flops / (mi->stage1_factor_ms * 1e9)) : 0.0;
    printf("  %-4s N=%-5d %-9s med=%7.2fms (%6.3f TF) best=%7.2fms (%6.3f TF) | "
           "st=%d prec=%d fac=%6.2f(%.2fTF) kry=%6.2f(it=%d) | "
           "gpu=%6.2f pan=%6.2f trsm=%5.2f swp=%5.2f ovlp=%6.2f | hpl=%.2e x_rel=%.2e\n",
           is_chol ? "Chol" : "LU", N, mode_name,
           med_ms, med_tf, infos[best_idx].total_ms, best_tf,
           mi->stage_used, mi->stage1_prec_used,
           mi->stage1_factor_ms, fac_tf, mi->stage1_krylov_ms, mi->krylov_iters,
           mi->gpu_trailing_ms, mi->cpu_panel_ms, mi->cpu_trsm_ms, mi->cpu_swap_ms,
           mi->lookahead_overlap_ms, mi->final_hpl_err, x_rel_last);
    fflush(stdout);
    free(B);
}

static void run_bench_suite(
    ozaki_metal_ctx_t *ctx, int N, int runs, int do_lu, int do_chol,
    const char *mode_filter, int ginibre) {
    const int bf16_ok = ozaki_mxp_bf16_supported_for_test(ctx);
    const int fp8_ok = ozaki_mxp_fp8_supported_for_test(ctx);
    double *A = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
    double *X_true = (double *)malloc((size_t)N * sizeof(double));
    double *B_orig = (double *)malloc((size_t)N * sizeof(double));
    if (!A || !X_true || !B_orig) {
        fprintf(stderr, "FAIL: OOM allocating bench N=%d\n", N);
        g_failures++;
        free(A); free(X_true); free(B_orig);
        return;
    }
    uint64_t rng = 0x123456789ABCDEF0ULL ^ (uint64_t)N;
    for (int i = 0; i < N; ++i) X_true[i] = rng_uniform(&rng);

    const int all_modes[] = {
        OZAKI_MXP_PREC_AUTO, OZAKI_MXP_PREC_BF16, OZAKI_MXP_PREC_FP32,
        OZAKI_MXP_PREC_STAGE2_ONLY, OZAKI_MXP_PREC_STAGE3_ONLY
    };
    const char *all_names[] = {"AUTO/FP16", "BF16", "FP32", "Stage2-s10", "Stage3-s16"};

    for (int is_chol = 0; is_chol <= 1; ++is_chol) {
        if ((is_chol == 0 && !do_lu) || (is_chol == 1 && !do_chol)) continue;
        fill_bench_matrix(N, A, is_chol, ginibre);
        compute_bench_rhs(N, A, is_chol, X_true, B_orig);

        if (strcmp(mode_filter, "all") == 0) {
            for (int mi = 0; mi < 5; ++mi) {
                if (all_modes[mi] == OZAKI_MXP_PREC_BF16 && !bf16_ok) continue;
                run_bench_case(ctx, N, is_chol, all_modes[mi], all_names[mi], A, B_orig, X_true, runs);
            }
        } else if (strcmp(mode_filter, "fast") == 0) {
            run_bench_case(ctx, N, is_chol, OZAKI_MXP_PREC_AUTO, "AUTO/FP16", A, B_orig, X_true, runs);
            if (bf16_ok) {
                run_bench_case(ctx, N, is_chol, OZAKI_MXP_PREC_BF16, "BF16", A, B_orig, X_true, runs);
            }
        } else if (strcmp(mode_filter, "auto") == 0 || strcmp(mode_filter, "fp16") == 0) {
            const int m = (strcmp(mode_filter, "fp16") == 0) ? OZAKI_MXP_PREC_FP16 : OZAKI_MXP_PREC_AUTO;
            run_bench_case(ctx, N, is_chol, m, (m == OZAKI_MXP_PREC_FP16) ? "FP16" : "AUTO/FP16",
                           A, B_orig, X_true, runs);
        } else if (strcmp(mode_filter, "bf16") == 0) {
            if (bf16_ok) run_bench_case(ctx, N, is_chol, OZAKI_MXP_PREC_BF16, "BF16", A, B_orig, X_true, runs);
        } else if (strcmp(mode_filter, "fp32") == 0) {
            run_bench_case(ctx, N, is_chol, OZAKI_MXP_PREC_FP32, "FP32", A, B_orig, X_true, runs);
        } else if (strcmp(mode_filter, "fp8") == 0) {
            if (fp8_ok == 1) {
                run_bench_case(ctx, N, is_chol, OZAKI_MXP_PREC_FP8, "FP8", A, B_orig, X_true, runs);
            } else {
                printf("  %-4s N=%-5d %-9s SKIPPED (FP8 E4M3 unsupported on this device/OS)\n",
                       is_chol ? "Chol" : "LU", N, "FP8");
            }
        } else if (strcmp(mode_filter, "stage2") == 0) {
            run_bench_case(ctx, N, is_chol, OZAKI_MXP_PREC_STAGE2_ONLY, "Stage2-s10", A, B_orig, X_true, runs);
        } else if (strcmp(mode_filter, "stage3") == 0) {
            run_bench_case(ctx, N, is_chol, OZAKI_MXP_PREC_STAGE3_ONLY, "Stage3-s16", A, B_orig, X_true, runs);
        }
    }

    free(A); free(X_true); free(B_orig);
}

static int populate_fastmm_cache(ozaki_metal_ctx_t *ctx) {
    const int n = 256;
    const size_t count = (size_t)n * n;
    double *a = calloc(3 * count, sizeof(*a));
    if (!a) return 0;
    double *b = a + count;
    double *c = b + count;
    for (int i = 0; i < n; ++i) a[(size_t)i * n + i] = 1.0;
    for (size_t i = 0; i < count; ++i) b[i] = (double)(i % 7 + 1);
    const int rc = ozaki_metal_dgemm_fastmm(
        ctx, n, n, n, 1.0, a, n, b, n, 0.0, c, n, 16, OZAKI_FASTMM_ALGO_WINOGRAD, NULL);
    const int ok = rc == 0 && memcmp(b, c, count * sizeof(*b)) == 0;
    free(a);
    return ok;
}

static int populate_solver_caches(ozaki_metal_ctx_t *ctx) {
    /* The complex IR cache starts at 16 MiB, the size of its 1024² work matrix. */
    const int n = 256, nir = 1024;
    double *a = calloc((size_t)n * n + n, sizeof(*a));
    ozaki_complex64_t *za = calloc((size_t)nir * nir + nir, sizeof(*za));
    if (!a || !za) {
        free(a);
        free(za);
        return 0;
    }
    double *b = a + (size_t)n * n;
    ozaki_complex64_t *zb = za + (size_t)nir * nir;
    for (int i = 0; i < n; ++i) {
        a[(size_t)i * n + i] = 1.0;
        za[(size_t)i * n + i].re = 1.0;
        b[i] = 1.0;
        zb[i] = (ozaki_complex64_t){1.0, -1.0};
    }
    ozaki_mxp_options_t mxp;
    ozaki_mxp_options_init(&mxp);
    mxp.stage1_prec = OZAKI_MXP_PREC_FP16;
    mxp.nb = 64;
    ozaki_mxp_info_t mxp_info = {0};
    int ok = ozaki_metal_dposv_mxp(ctx, n, 1, a, n, b, n, &mxp, &mxp_info) == 0
        && mxp_info.stage_used == 1;

    ozaki_zmxp_options_t zmxp;
    ozaki_zmxp_options_init(&zmxp);
    zmxp.stage1_prec = OZAKI_ZMXP_PREC_FP16;
    zmxp.nb = 64;
    ozaki_zmxp_info_t zmxp_info = {0};
    ok &= ozaki_metal_zposv_mxp(ctx, n, 1, za, n, zb, n, &zmxp, &zmxp_info) == 0
        && zmxp_info.stage_used == 1;
    for (int i = 0; i < n; ++i) ok &= b[i] == 1.0 && zb[i].re == 1.0 && zb[i].im == -1.0;

    memset(za, 0, (size_t)nir * nir * sizeof(*za));
    for (int i = 0; i < nir; ++i) {
        za[(size_t)i * nir + i].re = 1.0;
        zb[i] = (ozaki_complex64_t){1.0, -1.0};
    }
    ok &= ozaki_metal_zposv_ir(ctx, nir, 1, za, nir, zb, nir, NULL, NULL) == 0;
    for (int i = 0; i < nir; ++i) ok &= zb[i].re == 1.0 && zb[i].im == -1.0;
    free(za);
    free(a);
    return ok;
}

static void check_workspace_occupancy(int populated) {
    const uint64_t occupied[] = {
        ozaki_smirnov_cached_workspace_bytes_for_test(),
        ozaki_mxp_cached_workspace_bytes_for_test(),
        ozaki_zmxp_cached_workspace_bytes_for_test(),
        ozaki_zsolver_cached_workspace_bytes_for_test(),
    };
    const char *names[] = {"FastMM", "MxP", "ZMxP", "complex IR"};
    for (size_t i = 0; i < sizeof(occupied) / sizeof(occupied[0]); ++i) {
        CHECK((occupied[i] != 0) == populated, "%s retained %llu bytes, expected %s",
              names[i], (unsigned long long)occupied[i], populated ? "a populated cache" : "zero");
    }
}

struct cache_worker {
    ozaki_metal_ctx_t *ctx;
    atomic_int started;
    int ok;
};

static void *use_workspace_while_trimming(void *arg) {
    struct cache_worker *worker = arg;
    atomic_store_explicit(&worker->started, 1, memory_order_release);
    worker->ok = populate_fastmm_cache(worker->ctx) && populate_solver_caches(worker->ctx);
    return NULL;
}

static void test_workspace_cache_lifecycle(void) {
    puts("Testing Metal workspace trim and last-context destruction");
    check_workspace_occupancy(0);
    char err[512] = {0};
    ozaki_metal_ctx_t *first = ozaki_metal_create_with_resource_profile(
        OZAKI_METAL_TILE_32x32_1SG, "performance", err, sizeof(err));
    CHECK(first, "create 32x32 performance context: %s", err);
    if (first) {
        CHECK(populate_fastmm_cache(first) && populate_solver_caches(first), "populate performance caches");
        check_workspace_occupancy(1);
        CHECK(ozaki_metal_simulate_pressure_for_test(0) == 0, "performance ignores WARN");
        check_workspace_occupancy(1);
        CHECK(ozaki_metal_simulate_pressure_for_test(1) == 1, "performance accepts CRITICAL");
        check_workspace_occupancy(0);
        CHECK(ozaki_metal_pressure_retry_for_test(first), "a busy context is trimmed on retry");
        CHECK(ozaki_metal_zgemm_pressure_retry_for_test(first), "a busy ZGEMM state is trimmed on retry");
    }
    ozaki_metal_ctx_t *second = ozaki_metal_create_with_resource_profile(
        OZAKI_METAL_TILE_128x64_4SG, "balanced", err, sizeof(err));
    CHECK(second, "create 128x64 context: %s", err);
    const int two_contexts = first && second;
    if (two_contexts) {
        CHECK(populate_fastmm_cache(first), "32x32 FastMM result");
        CHECK(populate_fastmm_cache(second), "128x64 FastMM result");
        CHECK(ozaki_smirnov_cached_states_for_test() == 2, "distinct FastMM tiles have independent state");
        CHECK(populate_solver_caches(first), "MxP, ZMxP and complex IR results");
        check_workspace_occupancy(1);
        CHECK(ozaki_metal_simulate_pressure_for_test(0) == 1, "only balanced accepts WARN");
        check_workspace_occupancy(0);

        struct cache_worker worker = { .ctx = second, .started = 0, .ok = 0 };
        pthread_t thread;
        pthread_attr_t attr;
        int launched = 0;
        if (pthread_attr_init(&attr) == 0) {
            if (pthread_attr_setstacksize(&attr, 2u * 1024u * 1024u) == 0) {
                launched = pthread_create(&thread, &attr, use_workspace_while_trimming, &worker) == 0;
            }
            pthread_attr_destroy(&attr);
        }
        CHECK(launched, "start concurrent workspace user");
        if (launched) {
            while (!atomic_load_explicit(&worker.started, memory_order_acquire)) sched_yield();
            CHECK(ozaki_metal_simulate_pressure_for_test(0) == 1, "WARN during concurrent solve");
            pthread_join(thread, NULL);
            CHECK(worker.ok, "concurrent solve during pressure trim");
        }

        CHECK(populate_fastmm_cache(first), "32x32 FastMM result after trim");
        CHECK(populate_fastmm_cache(second), "128x64 FastMM result after trim");
        CHECK(populate_solver_caches(second), "solver results after trim");
        CHECK(ozaki_smirnov_cached_states_for_test() == 2, "distinct FastMM tiles have independent state");
        check_workspace_occupancy(1);
    }
    ozaki_metal_destroy(first);
    if (two_contexts) check_workspace_occupancy(1);
    ozaki_metal_destroy(second);
    check_workspace_occupancy(0);
    CHECK(ozaki_smirnov_cached_states_for_test() == 0, "last context frees all FastMM state");
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--thread-discipline-only") == 0) {
        test_mxp_thread_discipline();
        return g_failures != 0;
    }
    if (argc == 2 && strcmp(argv[1], "--workspace-cache-only") == 0) {
        test_workspace_cache_lifecycle();
        return g_failures != 0;
    }
    char err_buf[512] = {0};
    ozaki_metal_ctx_t *ctx = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err_buf, sizeof(err_buf));
    if (!ctx) {
        fprintf(stderr, "FAIL: ozaki_metal_create() returned NULL: %s\n", err_buf);
        return 1;
    }
    if (argc == 2 && strcmp(argv[1], "--krylov-workspace-only") == 0) {
        test_krylov_batch_and_arena(ctx);
        ozaki_metal_destroy(ctx);
        return g_failures != 0;
    }

    int bench_m5 = 0;
    int bench_n = 0;
    int runs = 3;
    int do_lu = 1, do_chol = 1;
    int ginibre = 0;
    const char *mode_filter = "fast";

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench-m5") == 0) {
            bench_m5 = 1;
        } else if (strcmp(argv[i], "--bench-n") == 0 && i + 1 < argc) {
            bench_n = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            runs = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--op") == 0 && i + 1 < argc) {
            const char *op = argv[++i];
            if (strcmp(op, "lu") == 0) { do_lu = 1; do_chol = 0; }
            else if (strcmp(op, "chol") == 0) { do_lu = 0; do_chol = 1; }
            else { do_lu = 1; do_chol = 1; }
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            mode_filter = argv[++i];
        } else if (strcmp(argv[i], "--ginibre") == 0) {
            ginibre = 1;
        }
    }

    if (bench_m5) {
        printf("=== Phase 7 / Round 8 Real HPL-MxP M5 Pro Benchmark (ZERO env vars, runs=%d) ===\n", runs);
        run_bench_suite(ctx, 8192, runs, do_lu, do_chol, "fast", 0);
        run_bench_suite(ctx, 16384, runs, do_lu, do_chol, "all", 0);
    } else if (bench_n > 0) {
        printf("=== Phase 7 / Round 8 Real HPL-MxP Benchmark (N=%d, runs=%d, mode=%s, ginibre=%d) ===\n",
               bench_n, runs, mode_filter, ginibre);
        run_bench_suite(ctx, bench_n, runs, do_lu, do_chol, mode_filter, ginibre);
    } else {
        printf("=== Phase 7 Apple Silicon Three-Stage Adaptive Rocket & Metal HPL-MxP Suite ===\n");
        test_mxp_thread_discipline();
        test_mxp_host_boundaries(ctx);
        test_api_contracts(ctx);
        test_direct_metal_kernels(ctx);
        test_solver_sweep(ctx);
        test_krylov_batch_and_arena(ctx);
        test_three_stage_rocket_ladder(ctx);
        test_singular_nonspd_and_modes(ctx);
        test_m2_perf_sanity(ctx);
    }

    ozaki_metal_destroy(ctx);
    if (!bench_m5 && bench_n <= 0) test_workspace_cache_lifecycle();

    if (g_failures == 0) {
        printf("=== ALL PHASE 7 MXP TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    fprintf(stderr, "=== PHASE 7 MXP TESTS FAILED (%d failures) ===\n", g_failures);
    return 1;
}
