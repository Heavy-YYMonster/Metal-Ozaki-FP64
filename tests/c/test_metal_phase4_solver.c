#define _DARWIN_C_SOURCE
#include "ozaki_solver.h"
#include "../../csrc/metal/ozaki_metal_internal.h"
#include "../../csrc/ozaki_cpu_threads.h"
#include "../../csrc/ozaki_scaling.h"

extern int ozaki_solver_barrier_for_test(void);

extern int ozaki_solver_trailing_uses_gpu_for_test(
    int is_apple10,
    int N,
    int is_chol,
    const ozaki_solver_options_t *opts,
    int m, int n, int k,
    int is_syrk_half);

extern int ozaki_solver_chol_lookahead_route_for_test(
    int is_apple10, int N, const ozaki_solver_options_t *opts, int jb, int m_rem);

extern void ozaki_solver_trtri_reset_stats_for_test(void);
extern void ozaki_solver_trtri_stats_for_test(
    uint64_t *out_attempted, uint64_t *out_accepted, uint64_t *out_rejected);

extern void ozaki_solver_fp32_panel_reset_stats_for_test(void);
extern void ozaki_solver_fp32_panel_stats_for_test(
    uint64_t *out_attempted, uint64_t *out_accepted, uint64_t *out_rejected);

#include <float.h>
#include <mach/mach.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        g_checks++;                                                                  \
        if (!(cond)) {                                                               \
            g_failures++;                                                            \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,           \
                    ##__VA_ARGS__);                                                  \
        }                                                                            \
    } while (0)

static uint64_t g_rng = 0x20261126ABCDEF01ULL;

static uint64_t xorshift64(void) {
    uint64_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    g_rng = x;
    return x;
}

static double rand_uniform(double lo, double hi) {
    double u = (double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0);
    return lo + (hi - lo) * u;
}

static double bits_to_f64(uint64_t u) {
    double d = 0.0;
    memcpy(&d, &u, sizeof(d));
    return d;
}

static uint64_t f64_to_bits(double d) {
    uint64_t u = 0;
    memcpy(&u, &d, sizeof(u));
    return u;
}

static double make_nan_canary(uint64_t tag) {
    /* Quiet NaN with distinct payload per element */
    uint64_t u = 0x7ff8000000000001ULL | ((tag & 0x0007FFFFFFFFFFFEULL));
    return bits_to_f64(u);
}

static size_t get_page_size(void) {
    long ps = sysconf(_SC_PAGESIZE);
    return (ps > 0) ? (size_t)ps : (size_t)16384;
}

/* Allocate page-aligned buffer of exact page-multiple bytes */
static double *alloc_page_aligned_f64(size_t nelems, size_t *out_bytes) {
    size_t ps = get_page_size();
    size_t req = nelems * sizeof(double);
    size_t aligned = ((req + ps - 1) / ps) * ps;
    if (aligned == 0) aligned = ps;
    void *ptr = NULL;
    if (posix_memalign(&ptr, ps, aligned) != 0 || !ptr) {
        return NULL;
    }
    memset(ptr, 0, aligned);
    if (out_bytes) *out_bytes = aligned;
    return (double *)ptr;
}

/* Allocate intentionally unaligned buffer (offset by +8 bytes from page boundary) */
static double *alloc_unaligned_f64(size_t nelems, void **out_raw) {
    size_t ps = get_page_size();
    size_t req = nelems * sizeof(double) + ps + 16;
    void *raw = NULL;
    if (posix_memalign(&raw, ps, ((req + ps - 1) / ps) * ps) != 0 || !raw) {
        *out_raw = NULL;
        return NULL;
    }
    memset(raw, 0, ((req + ps - 1) / ps) * ps);
    *out_raw = raw;
    return (double *)((uint8_t *)raw + 8);
}

/* Fill ColMajor N x N matrix with well-conditioned HPL-like / general random entries */
static void fill_lu_matrix(int N, double *A, int lda, uint64_t seed, int kind) {
    g_rng = seed;
    for (int j = 0; j < N; j++) {
        for (int i = 0; i < N; i++) {
            double v = rand_uniform(-1.0, 1.0);
            if (kind == 0 && i == j) {
                /* Diagonally boosted for smooth conditioning */
                v += (v >= 0.0 ? 2.5 : -2.5);
            } else if (kind == 1) {
                /* HPL-like uniform [-0.5, 0.5] requiring heavy partial pivoting */
                v = rand_uniform(-0.5, 0.5);
            }
            A[(size_t)i + (size_t)j * (size_t)lda] = v;
        }
        /* Poison padding rows [N..lda) with distinct NaN canaries */
        for (int i = N; i < lda; i++) {
            A[(size_t)i + (size_t)j * (size_t)lda] = make_nan_canary((uint64_t)j * 10000ULL + (uint64_t)i);
        }
    }
}

/* Fill ColMajor N x N SPD matrix (A = M^T M / N + diag_boost * I), optionally poisoning
 * strict upper triangle and padding rows with distinct NaN payloads. */
static void fill_spd_matrix(
    int N, double *A, int lda, uint64_t seed, int poison_upper,
    double *out_full_sym) {
    g_rng = seed;
    double *M = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
    double *G = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
    CHECK(M != NULL && G != NULL, "SPD temp alloc failed");
    if (!M || !G) {
        free(M);
        free(G);
        return;
    }
    for (int j = 0; j < N; j++) {
        for (int i = 0; i < N; i++) {
            M[(size_t)i + (size_t)j * (size_t)N] = rand_uniform(-1.0, 1.0);
        }
    }
    int rc = ozaki_cpu_neon_dgemm(
        OZAKI_CPU_COL_MAJOR, OZAKI_CPU_TRANS, OZAKI_CPU_NO_TRANS,
        N, N, N, 1.0 / (double)(N > 0 ? N : 1), M, N, M, N, 0.0, G, N);
    CHECK(rc == 0, "SPD generator dgemm failed");

    for (int j = 0; j < N; j++) {
        for (int i = 0; i < N; i++) {
            double v = 0.5 * (G[(size_t)i + (size_t)j * (size_t)N] +
                              G[(size_t)j + (size_t)i * (size_t)N]);
            if (i == j) v += 1.5;
            if (out_full_sym) {
                out_full_sym[(size_t)i + (size_t)j * (size_t)N] = v;
            }
            if (poison_upper && i < j) {
                A[(size_t)i + (size_t)j * (size_t)lda] =
                    make_nan_canary(0x10000000ULL + (uint64_t)j * 65536ULL + (uint64_t)i);
            } else {
                A[(size_t)i + (size_t)j * (size_t)lda] = v;
            }
        }
        for (int i = N; i < lda; i++) {
            A[(size_t)i + (size_t)j * (size_t)lda] =
                make_nan_canary(0x20000000ULL + (uint64_t)j * 65536ULL + (uint64_t)i);
        }
    }
    free(M);
    free(G);
}

static void fill_rhs(int N, int nrhs, double *B, int ldb, uint64_t seed) {
    g_rng = seed;
    for (int j = 0; j < nrhs; j++) {
        for (int i = 0; i < N; i++) {
            B[(size_t)i + (size_t)j * (size_t)ldb] = rand_uniform(-1.0, 1.0);
        }
        for (int i = N; i < ldb; i++) {
            B[(size_t)i + (size_t)j * (size_t)ldb] =
                make_nan_canary(0x30000000ULL + (uint64_t)j * 65536ULL + (uint64_t)i);
        }
    }
}

/* Compute max HPL backward error across nrhs columns:
 *   max_c ||A*x_c - b_c||_inf / (N * eps * (||A||_inf * ||x_c||_inf + ||b_c||_inf)) */
static double compute_hpl_backward_error(
    int N, int nrhs,
    const double *A, int lda,
    const double *X, int ldx,
    const double *B, int ldb) {
    if (N <= 0 || nrhs <= 0) return 0.0;

    double norm_a_inf = 0.0;
    for (int i = 0; i < N; i++) {
        double rsum = 0.0;
        for (int j = 0; j < N; j++) {
            rsum += fabs(A[(size_t)i + (size_t)j * (size_t)lda]);
        }
        if (rsum > norm_a_inf) norm_a_inf = rsum;
    }

    double *R = (double *)malloc((size_t)N * (size_t)nrhs * sizeof(double));
    if (!R) return 1e300;
    for (int c = 0; c < nrhs; c++) {
        memcpy(R + (size_t)c * (size_t)N, B + (size_t)c * (size_t)ldb, (size_t)N * sizeof(double));
    }
    int rc = ozaki_cpu_neon_dgemm(
        OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
        N, nrhs, N, 1.0, A, lda, X, ldx, -1.0, R, N);
    if (rc != 0) {
        free(R);
        return 1e300;
    }

    double worst = 0.0;
    for (int c = 0; c < nrhs; c++) {
        double norm_r = 0.0, norm_x = 0.0, norm_b = 0.0;
        for (int i = 0; i < N; i++) {
            double rv = fabs(R[(size_t)i + (size_t)c * (size_t)N]);
            double xv = fabs(X[(size_t)i + (size_t)c * (size_t)ldx]);
            double bv = fabs(B[(size_t)i + (size_t)c * (size_t)ldb]);
            if (rv > norm_r) norm_r = rv;
            if (xv > norm_x) norm_x = xv;
            if (bv > norm_b) norm_b = bv;
        }
        double denom = (double)N * DBL_EPSILON * (norm_a_inf * norm_x + norm_b);
        double hpl = (denom > 0.0) ? (norm_r / denom) : norm_r;
        if (!isfinite(hpl) || hpl > worst) worst = hpl;
    }
    free(R);
    return worst;
}

/* Compute ||P*A - L*U||_F / (N * ||A||_F) */
static double compute_lu_factor_residual(
    int N, const double *A_orig, int lda_orig,
    const double *LU, int lda_lu, const int *ipiv) {
    if (N <= 0) return 0.0;
    double *PA = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
    double *L  = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
    double *U  = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
    if (!PA || !L || !U) {
        free(PA); free(L); free(U);
        return 1e300;
    }
    double norm_a = 0.0;
    for (int j = 0; j < N; j++) {
        for (int i = 0; i < N; i++) {
            double aij = A_orig[(size_t)i + (size_t)j * (size_t)lda_orig];
            PA[(size_t)i + (size_t)j * (size_t)N] = aij;
            norm_a += aij * aij;
            double v = LU[(size_t)i + (size_t)j * (size_t)lda_lu];
            if (i > j) {
                L[(size_t)i + (size_t)j * (size_t)N] = v;
            } else if (i == j) {
                L[(size_t)i + (size_t)j * (size_t)N] = 1.0;
                U[(size_t)i + (size_t)j * (size_t)N] = v;
            } else {
                U[(size_t)i + (size_t)j * (size_t)N] = v;
            }
        }
    }
    norm_a = sqrt(norm_a);
    (void)ozaki_cpu_neon_laswp(N, PA, N, 0, N, ipiv);
    (void)ozaki_cpu_neon_dgemm(
        OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
        N, N, N, 1.0, L, N, U, N, -1.0, PA, N);

    double diff2 = 0.0;
    for (size_t idx = 0; idx < (size_t)N * (size_t)N; idx++) {
        diff2 += PA[idx] * PA[idx];
    }
    free(PA); free(L); free(U);
    return (norm_a > 0.0) ? (sqrt(diff2) / ((double)N * norm_a)) : sqrt(diff2);
}

/* Compute ||A - L*L^T||_F / (N * ||A||_F) using lower triangle of L */
static double compute_chol_factor_residual(
    int N, const double *A_sym, int lda_sym,
    const double *L_in, int lda_l) {
    if (N <= 0) return 0.0;
    double *L = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
    double *D = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
    if (!L || !D) {
        free(L); free(D);
        return 1e300;
    }
    double norm_a = 0.0;
    for (int j = 0; j < N; j++) {
        for (int i = 0; i < N; i++) {
            double aij = A_sym[(size_t)i + (size_t)j * (size_t)lda_sym];
            D[(size_t)i + (size_t)j * (size_t)N] = aij;
            norm_a += aij * aij;
            if (i >= j) {
                L[(size_t)i + (size_t)j * (size_t)N] = L_in[(size_t)i + (size_t)j * (size_t)lda_l];
            }
        }
    }
    norm_a = sqrt(norm_a);
    (void)ozaki_cpu_neon_dgemm(
        OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS,
        N, N, N, 1.0, L, N, L, N, -1.0, D, N);
    double diff2 = 0.0;
    for (size_t idx = 0; idx < (size_t)N * (size_t)N; idx++) {
        diff2 += D[idx] * D[idx];
    }
    free(L); free(D);
    return (norm_a > 0.0) ? (sqrt(diff2) / ((double)N * norm_a)) : sqrt(diff2);
}

static int check_padding_untouched(int N, int ncols, const double *M, const double *M_orig, int ld) {
    for (int j = 0; j < ncols; j++) {
        for (int i = N; i < ld; i++) {
            uint64_t b1 = f64_to_bits(M[(size_t)i + (size_t)j * (size_t)ld]);
            uint64_t b0 = f64_to_bits(M_orig[(size_t)i + (size_t)j * (size_t)ld]);
            if (b1 != b0) return 0;
        }
    }
    return 1;
}

static int check_strict_upper_untouched(int N, const double *M, const double *M_orig, int ld) {
    for (int j = 1; j < N; j++) {
        for (int i = 0; i < j; i++) {
            uint64_t b1 = f64_to_bits(M[(size_t)i + (size_t)j * (size_t)ld]);
            uint64_t b0 = f64_to_bits(M_orig[(size_t)i + (size_t)j * (size_t)ld]);
            if (b1 != b0) return 0;
        }
    }
    return 1;
}

/* ============================================================================
 * Group 1: ABI, Options Validation, N==0, Non-Finite Pre-Flight
 * ============================================================================ */

static void test_group1_abi_and_validation(ozaki_metal_ctx_t *ctx) {
    printf("[Group 1] ABI layout, options validation, N=0, non-finite pre-flight...\n");

    CHECK(sizeof(ozaki_solver_options_t) == 44, "ozaki_solver_options_t size=%zu (expected 44)",
          sizeof(ozaki_solver_options_t));
    CHECK(sizeof(ozaki_solver_profile_t) == 80, "ozaki_solver_profile_t size=%zu (expected 80)",
          sizeof(ozaki_solver_profile_t));
    CHECK(OZAKI_BACKEND_HYBRID_GPU_CPU == 5 && OZAKI_BACKEND_CPU_SME_NEON == 6,
          "frozen hybrid and SME/NEON backend IDs (5, 6)");
    CHECK(OZAKI_CHOL_GPU_DSYRK == 2, "OZAKI_CHOL_GPU_DSYRK == 2");

    ozaki_solver_options_t opt;
    ozaki_solver_options_init(&opt);
    CHECK(opt.nb == 256 && opt.s == 16 && opt.scale_mode == OZAKI_SCALE_FAST &&
          opt.crt_mode == OZAKI_CRT_LIMB16 && opt.panel_backend == OZAKI_BACKEND_AUTO &&
          opt.trailing_backend == OZAKI_BACKEND_METAL && opt.lookahead == 1 &&
          opt.chol_mode == OZAKI_CHOL_GPU_DSYRK && opt.syrk_leaf == 0 &&
          opt.gpu_min_trailing == 128 && opt.tile_swizzle_log2 == 0,
          "default options_init values");

    /* N == 0 no-op without touching NULL pointers (and resolves actual_panel_backend != 0) */
    const int expected_auto_panel = ozaki_cpu_resolve_auto_backend(1);
    CHECK(expected_auto_panel == OZAKI_BACKEND_OPENBLAS ||
          expected_auto_panel == OZAKI_BACKEND_ACCELERATE ||
          expected_auto_panel == OZAKI_BACKEND_CPU_NEON,
          "Option A solver auto panel backend valid (%d)", expected_auto_panel);
    ozaki_solver_profile_t prof;
    memset(&prof, 0xA5, sizeof(prof));
    CHECK(ozaki_metal_dgetrf(ctx, 0, NULL, 1, NULL, NULL, &prof) == 0, "dgetrf N=0 NULL ptrs");
    CHECK(prof.effective_nb == 0 && prof.trailing_gpu_calls == 0 && prof.nocopy_active == 0 &&
          prof.actual_panel_backend == expected_auto_panel && prof.actual_panel_backend != 0,
          "dgetrf N=0 profile (panel_be=%d exp=%d)", prof.actual_panel_backend, expected_auto_panel);
    memset(&prof, 0xA5, sizeof(prof));
    CHECK(ozaki_metal_dpotrf(ctx, 0, NULL, 1, NULL, &prof) == 0, "dpotrf N=0 NULL ptrs");
    CHECK(prof.actual_panel_backend == expected_auto_panel && prof.actual_panel_backend != 0,
          "dpotrf N=0 profile resolved panel_be=%d exp=%d",
          prof.actual_panel_backend, expected_auto_panel);
    CHECK(ozaki_dgetrs(0, 4, NULL, 1, NULL, NULL, 1) == 0, "dgetrs N=0");
    CHECK(ozaki_dgetrs(4, 0, NULL, 4, NULL, NULL, 4) == 0, "dgetrs nrhs=0");
    CHECK(ozaki_dpotrs(0, 4, NULL, 1, NULL, 1) == 0, "dpotrs N=0");
    CHECK(ozaki_dpotrs(4, 0, NULL, 4, NULL, 4) == 0, "dpotrs nrhs=0");

    /* CPU trailing succeeds with ctx == NULL */
    ozaki_solver_options_t cpu_opt = opt;
    cpu_opt.trailing_backend = OZAKI_BACKEND_CPU_NEON;
    double a1 = 4.0;
    int ip1 = -1;
    CHECK(ozaki_metal_dgetrf(NULL, 1, &a1, 1, &ip1, &cpu_opt, &prof) == 0 && ip1 == 0,
          "dgetrf ctx=NULL with CPU_NEON trailing");
    a1 = 4.0;
    CHECK(ozaki_metal_dpotrf(NULL, 1, &a1, 1, &cpu_opt, &prof) == 0 && fabs(a1 - 2.0) < 1e-15,
          "dpotrf ctx=NULL with CPU_NEON trailing");

    /* Invalid arguments */
    double dummy[16] = {1};
    int dipiv[4] = {0, 1, 2, 3};
    CHECK(ozaki_metal_dgetrf(NULL, 1, dummy, 1, dipiv, &opt, NULL) < 0, "dgetrf ctx=NULL METAL");
    CHECK(ozaki_metal_dpotrf(NULL, 1, dummy, 1, &opt, NULL) < 0, "dpotrf ctx=NULL METAL");
    CHECK(ozaki_metal_dgetrf(ctx, -1, dummy, 1, dipiv, &opt, NULL) < 0, "dgetrf N<0");
    CHECK(ozaki_metal_dpotrf(ctx, -1, dummy, 1, &opt, NULL) < 0, "dpotrf N<0");
    CHECK(ozaki_metal_dgetrf(ctx, 4, dummy, 3, dipiv, &opt, NULL) < 0, "dgetrf lda<N");
    CHECK(ozaki_metal_dpotrf(ctx, 4, dummy, 3, &opt, NULL) < 0, "dpotrf lda<N");
    CHECK(ozaki_metal_dgetrf(ctx, 0, NULL, 0, NULL, &opt, NULL) < 0, "dgetrf N=0 lda=0");
    CHECK(ozaki_metal_dgetrf(ctx, 4, NULL, 4, dipiv, &opt, NULL) < 0, "dgetrf A=NULL");
    CHECK(ozaki_metal_dgetrf(ctx, 4, dummy, 4, NULL, &opt, NULL) < 0, "dgetrf ipiv=NULL");
    CHECK(ozaki_metal_dpotrf(ctx, 4, NULL, 4, &opt, NULL) < 0, "dpotrf A=NULL");

    /* Invalid option fields */
    ozaki_solver_options_t bad;
    bad = opt; bad.nb = -1;
    CHECK(ozaki_metal_dgetrf(ctx, 4, dummy, 4, dipiv, &bad, NULL) < 0, "bad nb<0");
    bad = opt; bad.s = 25;
    CHECK(ozaki_metal_dgetrf(ctx, 4, dummy, 4, dipiv, &bad, NULL) < 0, "bad s>24");
    bad = opt; bad.s = -1;
    CHECK(ozaki_metal_dgetrf(ctx, 4, dummy, 4, dipiv, &bad, NULL) < 0, "bad s<0");
    bad = opt; bad.scale_mode = 9;
    CHECK(ozaki_metal_dgetrf(ctx, 4, dummy, 4, dipiv, &bad, NULL) < 0, "bad scale_mode");
    bad = opt; bad.crt_mode = 9;
    CHECK(ozaki_metal_dgetrf(ctx, 4, dummy, 4, dipiv, &bad, NULL) < 0, "bad crt_mode");
    bad = opt; bad.panel_backend = OZAKI_BACKEND_METAL;
    CHECK(ozaki_metal_dgetrf(ctx, 4, dummy, 4, dipiv, &bad, NULL) < 0, "bad panel_backend=METAL");
    bad = opt; bad.panel_backend = 5;
    CHECK(ozaki_metal_dgetrf(ctx, 4, dummy, 4, dipiv, &bad, NULL) < 0, "bad panel_backend=5");
    if (!ozaki_cpu_openblas_has_lapack()) {
        bad = opt; bad.panel_backend = OZAKI_BACKEND_OPENBLAS;
        CHECK(ozaki_metal_dgetrf(ctx, 4, dummy, 4, dipiv, &bad, NULL) < 0,
              "unavailable panel_backend=OPENBLAS rejected in dgetrf");
        CHECK(ozaki_metal_dpotrf(ctx, 4, dummy, 4, &bad, NULL) < 0,
              "unavailable panel_backend=OPENBLAS rejected in dpotrf");
    }
    bad = opt; bad.trailing_backend = OZAKI_BACKEND_HYBRID_GPU_CPU;
    CHECK(ozaki_metal_dgetrf(ctx, 4, dummy, 4, dipiv, &bad, NULL) < 0, "bad trailing_backend=HYBRID_GPU_CPU");
    bad = opt; bad.trailing_backend = 99;
    CHECK(ozaki_metal_dgetrf(ctx, 4, dummy, 4, dipiv, &bad, NULL) < 0, "dgetrf bad trailing_backend");
    CHECK(ozaki_metal_dpotrf(ctx, 4, dummy, 4, &bad, NULL) < 0, "dpotrf bad trailing_backend");
    bad = opt; bad.lookahead = 2;
    CHECK(ozaki_metal_dgetrf(ctx, 4, dummy, 4, dipiv, &bad, NULL) < 0, "bad lookahead=2");
    bad = opt; bad.chol_mode = 3;
    CHECK(ozaki_metal_dpotrf(ctx, 4, dummy, 4, &bad, NULL) < 0, "bad chol_mode=3");
    bad = opt; bad.syrk_leaf = -4;
    CHECK(ozaki_metal_dpotrf(ctx, 4, dummy, 4, &bad, NULL) < 0, "bad syrk_leaf<0");
    bad = opt; bad.gpu_min_trailing = -1;
    CHECK(ozaki_metal_dgetrf(ctx, 4, dummy, 4, dipiv, &bad, NULL) < 0, "bad gpu_min_trailing<0");
    bad = opt; bad.tile_swizzle_log2 = 5;
    CHECK(ozaki_metal_dgetrf(ctx, 4, dummy, 4, dipiv, &bad, NULL) < 0, "bad swizzle>4");

    /* Invalid dgetrs / dpotrs args */
    int bad_ipiv[4] = {0, 1, 4, 3};
    double rhs[4] = {1, 2, 3, 4};
    CHECK(ozaki_dgetrs(4, 1, dummy, 4, bad_ipiv, rhs, 4) < 0, "dgetrs out-of-range ipiv");
    CHECK(ozaki_dgetrs(-1, 1, dummy, 4, dipiv, rhs, 4) < 0, "dgetrs N<0");
    CHECK(ozaki_dgetrs(4, -1, dummy, 4, dipiv, rhs, 4) < 0, "dgetrs nrhs<0");
    CHECK(ozaki_dpotrs(-1, 1, dummy, 4, rhs, 4) < 0, "dpotrs N<0");
    CHECK(ozaki_dpotrs(4, 1, dummy, 3, rhs, 4) < 0, "dpotrs lda<N");

    /* Non-finite pre-flight: LU rejects NaN/Inf leaving A and ipiv untouched */
    const int n_nf = 16;
    double *A_nf = (double *)malloc((size_t)n_nf * (size_t)n_nf * sizeof(double));
    double *A_bak = (double *)malloc((size_t)n_nf * (size_t)n_nf * sizeof(double));
    int *ip_nf = (int *)malloc((size_t)n_nf * sizeof(int));
    int *ip_bak = (int *)malloc((size_t)n_nf * sizeof(int));
    fill_lu_matrix(n_nf, A_nf, n_nf, 0x111ULL, 0);
    A_nf[5 + 7 * n_nf] = NAN;
    memcpy(A_bak, A_nf, (size_t)n_nf * (size_t)n_nf * sizeof(double));
    for (int i = 0; i < n_nf; i++) ip_nf[i] = ip_bak[i] = 777 + i;
    CHECK(ozaki_metal_dgetrf(ctx, n_nf, A_nf, n_nf, ip_nf, &opt, NULL) == -1,
          "LU rejects NaN under METAL");
    CHECK(memcmp(A_nf, A_bak, (size_t)n_nf * (size_t)n_nf * sizeof(double)) == 0,
          "LU NaN leaves A untouched");
    CHECK(memcmp(ip_nf, ip_bak, (size_t)n_nf * sizeof(int)) == 0,
          "LU NaN leaves ipiv untouched");

    /* Cholesky rejects strict-lower off-diagonal NaN and +Inf diagonal leaving A untouched */
    fill_spd_matrix(n_nf, A_nf, n_nf, 0x222ULL, 1, NULL);
    A_nf[9 + 3 * n_nf] = NAN; /* strict lower (i=9 > j=3) */
    memcpy(A_bak, A_nf, (size_t)n_nf * (size_t)n_nf * sizeof(double));
    CHECK(ozaki_metal_dpotrf(ctx, n_nf, A_nf, n_nf, &opt, NULL) == -1,
          "Cholesky rejects strict-lower off-diag NaN under METAL");
    CHECK(memcmp(A_nf, A_bak, (size_t)n_nf * (size_t)n_nf * sizeof(double)) == 0,
          "Cholesky off-diag NaN leaves A untouched");

    fill_spd_matrix(n_nf, A_nf, n_nf, 0x333ULL, 1, NULL);
    A_nf[4 + 4 * n_nf] = INFINITY; /* +Inf on diagonal */
    memcpy(A_bak, A_nf, (size_t)n_nf * (size_t)n_nf * sizeof(double));
    CHECK(ozaki_metal_dpotrf(ctx, n_nf, A_nf, n_nf, &opt, NULL) == -1,
          "Cholesky rejects +Inf diagonal under METAL");
    CHECK(memcmp(A_nf, A_bak, (size_t)n_nf * (size_t)n_nf * sizeof(double)) == 0,
          "Cholesky +Inf diag leaves A untouched");

    free(A_nf);
    free(A_bak);
    free(ip_nf);
    free(ip_bak);
}

/* ============================================================================
 * Group 2: Hybrid LU Matrix Sweep (Serial vs Lookahead, Backends, NoCopy, lda)
 * ============================================================================ */

static void run_lu_case(
    ozaki_metal_ctx_t *ctx, int N, int lda, int nb, int nrhs,
    int lookahead, int panel_backend, int trailing_backend,
    int gpu_min_trailing, int scale_mode, int crt_mode, int swizzle,
    int use_page_aligned, uint64_t seed, int kind, const char *label) {
    size_t mat_elems = (size_t)lda * (size_t)N;
    double *A_orig = (double *)malloc(mat_elems * sizeof(double));
    double *A_work = NULL;
    void *unaligned_raw = NULL;
    size_t aligned_bytes = 0;
    if (use_page_aligned) {
        A_work = alloc_page_aligned_f64(mat_elems, &aligned_bytes);
    } else {
        A_work = alloc_unaligned_f64(mat_elems, &unaligned_raw);
    }
    int ldb = N + 5;
    double *B_orig = (double *)malloc((size_t)ldb * (size_t)nrhs * sizeof(double));
    double *X = (double *)malloc((size_t)ldb * (size_t)nrhs * sizeof(double));
    int *ipiv = (int *)malloc((size_t)(N > 0 ? N : 1) * sizeof(int));

    CHECK(A_orig && A_work && B_orig && X && ipiv, "%s alloc failed", label);
    if (!A_orig || !A_work || !B_orig || !X || !ipiv) goto cleanup;

    fill_lu_matrix(N, A_orig, lda, seed, kind);
    memcpy(A_work, A_orig, mat_elems * sizeof(double));
    fill_rhs(N, nrhs, B_orig, ldb, seed ^ 0x9999ULL);
    memcpy(X, B_orig, (size_t)ldb * (size_t)nrhs * sizeof(double));

    ozaki_solver_options_t opt;
    ozaki_solver_options_init(&opt);
    opt.nb = nb;
    opt.s = 16;
    opt.scale_mode = scale_mode;
    opt.crt_mode = crt_mode;
    opt.panel_backend = panel_backend;
    opt.trailing_backend = trailing_backend;
    opt.lookahead = lookahead;
    opt.gpu_min_trailing = gpu_min_trailing;
    opt.tile_swizzle_log2 = swizzle;

    ozaki_solver_profile_t prof;
    int info = ozaki_metal_dgetrf(ctx, N, A_work, lda, ipiv, &opt, &prof);
    CHECK(info == 0, "%s dgetrf info=%d", label, info);
    if (info != 0) goto cleanup;

    CHECK(check_padding_untouched(N, N, A_work, A_orig, lda), "%s padding rows untouched", label);
    CHECK(prof.effective_nb == (N < nb ? N : nb), "%s effective_nb=%d", label, prof.effective_nb);
    const int expected_panel = (panel_backend == OZAKI_BACKEND_AUTO)
        ? ozaki_cpu_resolve_auto_backend(1) : panel_backend;
    CHECK(prof.actual_panel_backend == expected_panel && prof.actual_panel_backend != 0,
          "%s panel_backend got=%d expected=%d", label, prof.actual_panel_backend, expected_panel);
    CHECK(prof.lookahead_overlap_ms >= 0.0, "%s lookahead_overlap_ms>=0", label);

    if (trailing_backend == OZAKI_BACKEND_METAL && N > nb && (N - nb) >= gpu_min_trailing) {
        CHECK(prof.trailing_gpu_calls > 0,
              "%s expected trailing_gpu_calls > 0 (N=%d nb=%d gmt=%d got %d)",
              label, N, nb, gpu_min_trailing, prof.trailing_gpu_calls);
    }

    size_t ps = get_page_size();
    size_t active_span = (N > 0)
        ? (((size_t)(N - 1) * (size_t)lda + (size_t)N) * sizeof(double))
        : 0;
    if (use_page_aligned && trailing_backend == OZAKI_BACKEND_METAL &&
        active_span >= ps && (active_span % ps) == 0) {
        CHECK(prof.nocopy_active == 1, "%s expected nocopy_active=1 (got %d)", label, prof.nocopy_active);
    } else {
        CHECK(prof.nocopy_active == 0, "%s expected nocopy_active=0 (got %d)", label, prof.nocopy_active);
    }

    int rc = ozaki_dgetrs(N, nrhs, A_work, lda, ipiv, X, ldb);
    CHECK(rc == 0, "%s dgetrs rc=%d", label, rc);
    CHECK(check_padding_untouched(N, nrhs, X, B_orig, ldb), "%s B padding untouched", label);

    double hpl = compute_hpl_backward_error(N, nrhs, A_orig, lda, X, ldb, B_orig, ldb);
    double fres = compute_lu_factor_residual(N, A_orig, lda, A_work, lda, ipiv);
    CHECK(hpl <= 16.0, "%s HPL=%.3g (>16)", label, hpl);
    CHECK(fres <= 1e-13, "%s factor_res=%.3e (>1e-13)", label, fres);

cleanup:
    free(A_orig);
    if (use_page_aligned) free(A_work);
    else free(unaligned_raw);
    free(B_orig);
    free(X);
    free(ipiv);
}

static void test_group2_lu_sweep(ozaki_metal_ctx_t *ctx) {
    printf("[Group 2] Hybrid LU sweep (N=1..512, serial vs lookahead, backends, NoCopy, lda>N)...\n");

    const int sizes[] = {1, 17, 65, 193, 385, 512};
    const int nbs[]   = {32, 64, 128};

    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        int N = sizes[si];
        for (size_t ni = 0; ni < sizeof(nbs) / sizeof(nbs[0]); ni++) {
            int nb = nbs[ni];
            /* Force GPU trailing on N >= 65 via gpu_min_trailing=32 so every multi-panel size hits Metal */
            int gmt = (N >= 193) ? 64 : 32;
            char lbl[128];
            snprintf(lbl, sizeof(lbl), "LU N=%d nb=%d serial", N, nb);
            run_lu_case(ctx, N, N, nb, 1, 0, OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                        gmt, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0,
                        0x1000ULL + (uint64_t)N * 31ULL + (uint64_t)nb, 1, lbl);

            snprintf(lbl, sizeof(lbl), "LU N=%d nb=%d lookahead", N, nb);
            run_lu_case(ctx, N, N + 13, nb, 4, 1, OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                        gmt, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0,
                        0x2000ULL + (uint64_t)N * 31ULL + (uint64_t)nb, 1, lbl);
        }
    }

    /* Accelerate panel + CPU_NEON / Accelerate trailing + ACCU + FIXED_MOD1_128 + swizzle */
    if (ozaki_cpu_accelerate_available()) {
        run_lu_case(ctx, 256, 256, 64, 4, 1, OZAKI_BACKEND_ACCELERATE, OZAKI_BACKEND_METAL,
                    64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xA101ULL, 1,
                    "LU N=256 AccelPanel Metal NoCopy");
        run_lu_case(ctx, 256, 267, 64, 4, 0, OZAKI_BACKEND_ACCELERATE, OZAKI_BACKEND_ACCELERATE,
                    128, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0, 0xA102ULL, 1,
                    "LU N=256 AccelPanel AccelTrail");
    }
    run_lu_case(ctx, 256, 263, 64, 4, 1, OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_CPU_NEON,
                128, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0, 0xA103ULL, 1,
                "LU N=256 NeonPanel NeonTrail");
    run_lu_case(ctx, 256, 256, 64, 2, 1, OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                64, OZAKI_SCALE_ACCU, OZAKI_CRT_FIXED_MOD1_128, 2, 1, 0xA104ULL, 1,
                "LU N=256 ACCU MOD128 swizzle=2 NoCopy");
    /* Page-aligned base with lda=264: lda*N*8 is page-multiple, but guaranteed active
     * span ((N-1)*lda + N)*8 = 540,608 B is NOT -> must safely fall back to arena (nocopy=0). */
    run_lu_case(ctx, 256, 264, 64, 4, 0, OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xA106ULL, 1,
                "LU N=256 lda=264 non-page-active-span arena serial");
    run_lu_case(ctx, 256, 264, 64, 4, 1, OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xA107ULL, 1,
                "LU N=256 lda=264 non-page-active-span arena lookahead");
    /* Page-aligned NoCopy with padded lda > N whose exact guaranteed active span IS a page multiple */
    {
        const int padded_lda = 256 + (int)(get_page_size() / sizeof(double));
        run_lu_case(ctx, 256, padded_lda, 64, 4, 1, OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                    64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xA116ULL, 1,
                    "LU N=256 padded page-multiple active-span NoCopy lookahead");
    }
    /* Odd non-tile nb=17 with gpu_min_trailing=0 (forces GPU even on tiny tails) */
    run_lu_case(ctx, 65, 71, 17, 3, 1, OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                0, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0, 0xA108ULL, 1,
                "LU N=65 nb=17 gpu_min_trailing=0");
    if (ozaki_cpu_openblas_available()) {
        run_lu_case(ctx, 193, 200, 64, 4, 0, OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_OPENBLAS,
                    128, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0, 0xA105ULL, 1,
                    "LU N=193 OpenBLAS trailing");
    }

    /* Option A AUTO panel_backend == 0 resolves to fast CPU BLAS & records non-zero actual_panel_backend */
    run_lu_case(ctx, 256, 256, 64, 4, 1, OZAKI_BACKEND_AUTO, OZAKI_BACKEND_METAL,
                64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xA201ULL, 1,
                "LU N=256 AutoPanel Metal NoCopy lookahead");
    run_lu_case(ctx, 193, 201, 64, 3, 0, OZAKI_BACKEND_AUTO, OZAKI_BACKEND_METAL,
                64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0, 0xA202ULL, 1,
                "LU N=193 AutoPanel Metal serial padded");

    /* Explicit OpenBLAS panel backend (LU lookahead, serial, CPU trailing, and singular matrix) */
    if (ozaki_cpu_openblas_has_lapack()) {
        run_lu_case(ctx, 256, 256, 64, 4, 1, OZAKI_BACKEND_OPENBLAS, OZAKI_BACKEND_METAL,
                    64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xA203ULL, 1,
                    "LU N=256 OpenBLASPanel Metal NoCopy lookahead");
        run_lu_case(ctx, 193, 201, 64, 4, 0, OZAKI_BACKEND_OPENBLAS, OZAKI_BACKEND_METAL,
                    64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0, 0xA204ULL, 1,
                    "LU N=193 OpenBLASPanel Metal serial padded");
        run_lu_case(ctx, 193, 200, 64, 4, 0, OZAKI_BACKEND_OPENBLAS, OZAKI_BACKEND_OPENBLAS,
                    128, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0, 0xA205ULL, 1,
                    "LU N=193 OpenBLASPanel OpenBLASTrail");

        const int ns = 128;
        double *As = (double *)malloc((size_t)ns * (size_t)ns * sizeof(double));
        double *As_orig = (double *)malloc((size_t)ns * (size_t)ns * sizeof(double));
        int *ips = (int *)malloc((size_t)ns * sizeof(int));
        if (As && As_orig && ips) {
            fill_lu_matrix(ns, As_orig, ns, 0xA206ULL, 0);
            for (int i = 0; i < ns; i++) As_orig[(size_t)i + 70u * (size_t)ns] = 0.0;
            memcpy(As, As_orig, (size_t)ns * (size_t)ns * sizeof(double));
            ozaki_solver_options_t sopt;
            ozaki_solver_options_init(&sopt);
            sopt.nb = 32;
            sopt.panel_backend = OZAKI_BACKEND_OPENBLAS;
            sopt.gpu_min_trailing = 32;
            sopt.lookahead = 1;
            ozaki_solver_profile_t sprof;
            int sinfo = ozaki_metal_dgetrf(ctx, ns, As, ns, ips, &sopt, &sprof);
            CHECK(sinfo == 71 && sprof.actual_panel_backend == OZAKI_BACKEND_OPENBLAS,
                  "LU OpenBLASPanel singular expected info=71 got %d (panel_be=%d)",
                  sinfo, sprof.actual_panel_backend);
            double sfres = compute_lu_factor_residual(ns, As_orig, ns, As, ns, ips);
            CHECK(sfres <= 1e-13, "LU OpenBLASPanel singular PA=LU res=%.3e", sfres);
        }
        free(As); free(As_orig); free(ips);
    }

    /* Zero-initialized options struct (all fields 0 => defaults, gpu_min_trailing=0) */
    {
        const int n0 = 65;
        double *A0 = (double *)malloc((size_t)n0 * (size_t)n0 * sizeof(double));
        double *A0_orig = (double *)malloc((size_t)n0 * (size_t)n0 * sizeof(double));
        double *B0 = (double *)malloc((size_t)n0 * sizeof(double));
        double *X0 = (double *)malloc((size_t)n0 * sizeof(double));
        int *ip0 = (int *)malloc((size_t)n0 * sizeof(int));
        fill_lu_matrix(n0, A0_orig, n0, 0xA109ULL, 1);
        memcpy(A0, A0_orig, (size_t)n0 * (size_t)n0 * sizeof(double));
        fill_rhs(n0, 1, B0, n0, 0xA10AULL);
        memcpy(X0, B0, (size_t)n0 * sizeof(double));
        ozaki_solver_options_t zopt;
        memset(&zopt, 0, sizeof(zopt));
        ozaki_solver_profile_t zprof;
        CHECK(ozaki_metal_dgetrf(ctx, n0, A0, n0, ip0, &zopt, &zprof) == 0, "LU zero-init opts");
        CHECK(ozaki_dgetrs(n0, 1, A0, n0, ip0, X0, n0) == 0, "LU zero-init dgetrs");
        CHECK(compute_hpl_backward_error(n0, 1, A0_orig, n0, X0, n0, B0, n0) <= 16.0,
              "LU zero-init HPL");
        free(A0); free(A0_orig); free(B0); free(X0); free(ip0);
    }

    /* Moderately ill-conditioned matrix (row/col geometric scaling -> cond ~ 1e6) */
    {
        const int ni = 192;
        double *Ai = (double *)malloc((size_t)ni * (size_t)ni * sizeof(double));
        double *Ai_orig = (double *)malloc((size_t)ni * (size_t)ni * sizeof(double));
        double *Bi = (double *)malloc((size_t)ni * 2 * sizeof(double));
        double *Xi = (double *)malloc((size_t)ni * 2 * sizeof(double));
        int *ipi = (int *)malloc((size_t)ni * sizeof(int));
        fill_lu_matrix(ni, Ai_orig, ni, 0xA10BULL, 0);
        for (int j = 0; j < ni; j++) {
            double sc = pow(10.0, -6.0 * (double)j / (double)(ni - 1));
            for (int i = 0; i < ni; i++) {
                Ai_orig[(size_t)i + (size_t)j * (size_t)ni] *= sc;
            }
        }
        memcpy(Ai, Ai_orig, (size_t)ni * (size_t)ni * sizeof(double));
        fill_rhs(ni, 2, Bi, ni, 0xA10CULL);
        memcpy(Xi, Bi, (size_t)ni * 2 * sizeof(double));
        ozaki_solver_options_t iopt;
        ozaki_solver_options_init(&iopt);
        iopt.nb = 64;
        iopt.gpu_min_trailing = 64;
        iopt.lookahead = 1;
        CHECK(ozaki_metal_dgetrf(ctx, ni, Ai, ni, ipi, &iopt, NULL) == 0, "LU ill-cond dgetrf");
        CHECK(ozaki_dgetrs(ni, 2, Ai, ni, ipi, Xi, ni) == 0, "LU ill-cond dgetrs");
        double hpl_ill = compute_hpl_backward_error(ni, 2, Ai_orig, ni, Xi, ni, Bi, ni);
        CHECK(hpl_ill <= 16.0, "LU ill-cond (cond~1e6) HPL=%.3g", hpl_ill);
        free(Ai); free(Ai_orig); free(Bi); free(Xi); free(ipi);
    }

    /* Direct parity: N=512, nb=128, FAST, gpu_min_trailing=128, page-aligned NoCopy:
     * serial (lookahead=0) vs lookahead (lookahead=1) MUST be BIT-IDENTICAL and
     * nocopy_active == 1 with real trailing_gpu_calls > 0 and lookahead_overlap_ms >= 0! */
    const int N = 512;
    size_t bytes = 0;
    double *A_ref = alloc_page_aligned_f64((size_t)N * (size_t)N, &bytes);
    double *A_ser = alloc_page_aligned_f64((size_t)N * (size_t)N, &bytes);
    double *A_la  = alloc_page_aligned_f64((size_t)N * (size_t)N, &bytes);
    void *un_raw = NULL;
    double *A_un  = alloc_unaligned_f64((size_t)N * (size_t)N, &un_raw);
    int *ip_ser = (int *)malloc((size_t)N * sizeof(int));
    int *ip_la  = (int *)malloc((size_t)N * sizeof(int));
    int *ip_un  = (int *)malloc((size_t)N * sizeof(int));
    double *B0 = (double *)malloc((size_t)N * 4 * sizeof(double));
    double *X_la = (double *)malloc((size_t)N * 4 * sizeof(double));

    fill_lu_matrix(N, A_ref, N, 0x5120001ULL, 1);
    memcpy(A_ser, A_ref, (size_t)N * (size_t)N * sizeof(double));
    memcpy(A_la,  A_ref, (size_t)N * (size_t)N * sizeof(double));
    memcpy(A_un,  A_ref, (size_t)N * (size_t)N * sizeof(double));
    fill_rhs(N, 4, B0, N, 0x5120002ULL);
    memcpy(X_la, B0, (size_t)N * 4 * sizeof(double));

    ozaki_solver_options_t opt;
    ozaki_solver_options_init(&opt);
    opt.nb = 128;
    opt.s = 16;
    opt.scale_mode = OZAKI_SCALE_FAST;
    opt.crt_mode = OZAKI_CRT_LIMB16;
    opt.gpu_min_trailing = 64; /* Explicit non-default override exercises Metal even on Apple10 */

    ozaki_solver_profile_t p_ser, p_la, p_un;
    opt.lookahead = 0;
    CHECK(ozaki_metal_dgetrf(ctx, N, A_ser, N, ip_ser, &opt, &p_ser) == 0, "LU 512 serial");
    opt.lookahead = 1;
    CHECK(ozaki_metal_dgetrf(ctx, N, A_la,  N, ip_la,  &opt, &p_la) == 0, "LU 512 lookahead NoCopy");
    CHECK(ozaki_metal_dgetrf(ctx, N, A_un,  N, ip_un,  &opt, &p_un) == 0, "LU 512 lookahead unaligned");

    CHECK(p_ser.nocopy_active == 1 && p_la.nocopy_active == 1 && p_un.nocopy_active == 0,
          "LU 512 nocopy flags (%d, %d, %d)", p_ser.nocopy_active, p_la.nocopy_active, p_un.nocopy_active);
    CHECK(p_ser.trailing_gpu_calls == 3 && p_la.trailing_gpu_calls == 5,
          "LU 512 gpu calls (ser=%d, la=%d)", p_ser.trailing_gpu_calls, p_la.trailing_gpu_calls);
    CHECK(p_ser.lookahead_overlap_ms == 0.0,
          "LU 512 serial lookahead_overlap_ms=%.3f expected 0", p_ser.lookahead_overlap_ms);
    const double la_panel_swap_ms = p_la.cpu_panel_ms + p_la.cpu_swap_ms;
    CHECK(p_la.lookahead_overlap_ms >= 0.0 &&
          p_la.lookahead_overlap_ms <= la_panel_swap_ms + 0.1 &&
          p_la.lookahead_overlap_ms <= p_la.gpu_trailing_ms + 0.1,
          "LU 512 lookahead_overlap_ms=%.3f within [0, min(panel+swap=%.3f, gpu=%.3f)]",
          p_la.lookahead_overlap_ms, la_panel_swap_ms, p_la.gpu_trailing_ms);
    CHECK(memcmp(ip_ser, ip_la, (size_t)N * sizeof(int)) == 0, "LU 512 serial==lookahead ipiv");
    CHECK(memcmp(A_ser, A_la, (size_t)N * (size_t)N * sizeof(double)) == 0,
          "LU 512 FAST serial==lookahead BIT-EXACT");
    CHECK(memcmp(A_la, A_un, (size_t)N * (size_t)N * sizeof(double)) == 0,
          "LU 512 NoCopy==unaligned BIT-EXACT");

    CHECK(ozaki_dgetrs(N, 4, A_la, N, ip_la, X_la, N) == 0, "LU 512 dgetrs");
    double hpl512 = compute_hpl_backward_error(N, 4, A_ref, N, X_la, N, B0, N);
    double fres512 = compute_lu_factor_residual(N, A_ref, N, A_la, N, ip_la);
    CHECK(hpl512 <= 16.0, "LU 512 HPL=%.3g", hpl512);
    CHECK(fres512 <= 1e-13, "LU 512 factor_res=%.3e", fres512);
    printf("  LU 512 (nb=128): total=%.2f ms, gpu=%.2f ms, panel=%.2f ms, overlap=%.2f ms, HPL=%.3g\n",
           p_la.total_ms, p_la.gpu_trailing_ms, p_la.cpu_panel_ms, p_la.lookahead_overlap_ms, hpl512);

    free(A_ref); free(A_ser); free(A_la); free(un_raw);
    free(ip_ser); free(ip_la); free(ip_un); free(B0); free(X_la);
}

/* Build a dyadic L*U, then apply the inverse of two consecutive pivots
 * through the same row. L has nonzero entries in both [0,k) and [k,k_next)
 * for the second lookahead update, and U has a nonzero right-hand column. */
static void fill_lu_repeat_pivot_matrix(int N, int lda, int nb, double *A) {
    for (int j = 0; j < N; ++j) {
        double *col = A + (size_t)j * (size_t)lda;
        for (int i = 0; i < N; ++i) col[i] = (i == j) ? 4.0 : 0.0;
        for (int i = N; i < lda; ++i) {
            const uint64_t sentinel = UINT64_C(0x7ff8000000000000) |
                                      ((uint64_t)j * (uint64_t)lda + (uint64_t)i);
            memcpy(col + i, &sentinel, sizeof(sentinel));
        }
    }

    const int last = N - 1;
    for (int i = 0; i < N; ++i) {
        const double l_i0 = (i == 0) ? 1.0 : (i + 1) / 2048.0;
        const double l_i_nb = (i < nb) ? 0.0 : ((i == nb) ? 1.0 : (i + 1) / 4096.0);
        if (i > 0) A[i] = 4.0 * l_i0;
        if (i > nb) A[i + (size_t)nb * (size_t)lda] = 4.0 * l_i_nb;
        A[i + (size_t)last * (size_t)lda] += 0.25 * l_i0 + 0.5 * l_i_nb;
        A[i + (size_t)(2 * nb + 2) * (size_t)lda] += 0.5 * l_i_nb;
    }
    for (int j = 0; j < N; ++j) {
        double *col = A + (size_t)j * (size_t)lda;
        for (int r = 2 * nb + 1; r >= 2 * nb; --r) {
            const double tmp = col[r];
            col[r] = col[last];
            col[last] = tmp;
        }
    }
}

static void check_lu_lookahead_pivot_parity(
    ozaki_metal_ctx_t *ctx, int N, int lda, int nb, int expect_nocopy,
    int early_singular, int late_singular, int right_overflow) {
    const size_t elems = (size_t)lda * (size_t)N;
    const size_t bytes = elems * sizeof(double);
    double *A_orig = malloc(bytes);
    double *A_serial = alloc_page_aligned_f64(elems, NULL);
    double *A_lookahead = alloc_page_aligned_f64(elems, NULL);
    int *ipiv_serial = malloc((size_t)N * sizeof(int));
    int *ipiv_lookahead = malloc((size_t)N * sizeof(int));
    CHECK(A_orig && A_serial && A_lookahead && ipiv_serial && ipiv_lookahead,
          "LU repeated pivots N=%d allocations", N);
    if (!A_orig || !A_serial || !A_lookahead || !ipiv_serial || !ipiv_lookahead) goto cleanup;

    const int late_singular_col = 2 * nb + 2;
    fill_lu_repeat_pivot_matrix(N, lda, nb, A_orig);
    if (early_singular) memset(A_orig + 3u * (size_t)lda, 0, (size_t)N * sizeof(double));
    if (late_singular) {
        memset(A_orig + (size_t)late_singular_col * (size_t)lda, 0, (size_t)N * sizeof(double));
    }
    const size_t last_col = (size_t)(N - 1) * (size_t)lda;
    if (right_overflow) {
        /* The k=nb panel TRSM overflows only in U12_right. The strip can
         * update on Metal, but async submission must use the CPU fallback. */
        A_orig[nb + (size_t)nb * (size_t)lda] = 1.0;
        A_orig[nb + 1 + (size_t)(nb + 1) * (size_t)lda] = 1.0;
        A_orig[nb + 1 + (size_t)nb * (size_t)lda] = -0.75;
        A_orig[nb + last_col] = DBL_MAX;
        A_orig[nb + 1 + last_col] = DBL_MAX;
    }
    memcpy(A_serial, A_orig, bytes);
    memcpy(A_lookahead, A_orig, bytes);

    ozaki_solver_options_t opt;
    ozaki_solver_options_init(&opt);
    opt.nb = nb;
    opt.s = 16;
    opt.scale_mode = OZAKI_SCALE_FAST;
    opt.crt_mode = OZAKI_CRT_LIMB16;
    opt.panel_backend = OZAKI_BACKEND_CPU_NEON;
    opt.trailing_backend = OZAKI_BACKEND_METAL;
    opt.gpu_min_trailing = 1;

    ozaki_solver_profile_t serial = {0}, lookahead = {0};
    opt.lookahead = 0;
    const int serial_info = ozaki_metal_dgetrf(ctx, N, A_serial, lda, ipiv_serial, &opt, &serial);
    opt.lookahead = 1;
    const int lookahead_info =
        ozaki_metal_dgetrf(ctx, N, A_lookahead, lda, ipiv_lookahead, &opt, &lookahead);

    const int expected_info = early_singular ? 4 : (late_singular ? late_singular_col + 1 : 0);
    CHECK(serial_info == expected_info && lookahead_info == expected_info,
          "LU repeated pivots N=%d expected info=%d, got %d/%d (overflow=%d)",
          N, expected_info, serial_info, lookahead_info, right_overflow);
    if (serial_info < 0 || lookahead_info < 0) goto cleanup;

    CHECK(serial.nocopy_active == expect_nocopy && lookahead.nocopy_active == expect_nocopy,
          "LU repeated pivots N=%d expected NoCopy=%d, got %d/%d",
          N, expect_nocopy, serial.nocopy_active, lookahead.nocopy_active);
    CHECK(ipiv_lookahead[2 * nb] == N - 1 && ipiv_lookahead[2 * nb + 1] == N - 1,
          "LU N=%d repeated 0-based pivots at %d and %d, got %d and %d",
          N, 2 * nb, 2 * nb + 1, ipiv_lookahead[2 * nb], ipiv_lookahead[2 * nb + 1]);
    CHECK(memcmp(ipiv_serial, ipiv_lookahead, (size_t)N * sizeof(int)) == 0,
          "LU repeated pivots N=%d serial/lookahead pivot bytes (overflow=%d)", N, right_overflow);
    CHECK(memcmp(A_serial, A_lookahead, bytes) == 0,
          "LU repeated pivots N=%d serial/lookahead factor bytes (overflow=%d)", N, right_overflow);
    CHECK(check_padding_untouched(N, N, A_serial, A_orig, lda) &&
          check_padding_untouched(N, N, A_lookahead, A_orig, lda),
          "LU repeated pivots N=%d NaN padding payloads", N);

    if (right_overflow) {
        CHECK(isinf(A_lookahead[nb + 1 + last_col]) && A_lookahead[nb + 1 + last_col] > 0.0 &&
              serial.trailing_cpu_calls == 2 && lookahead.trailing_cpu_calls == 2 &&
              serial.trailing_gpu_calls == 1 && lookahead.trailing_gpu_calls == 3,
              "LU N=%d right overflow fell back only on affected updates (serial CPU/GPU %d/%d, lookahead %d/%d)",
              N, serial.trailing_cpu_calls, serial.trailing_gpu_calls,
              lookahead.trailing_cpu_calls, lookahead.trailing_gpu_calls);
    } else {
        const int updates = (N - 1) / nb;
        CHECK(serial.trailing_gpu_calls == updates && lookahead.trailing_gpu_calls == 2 * updates - 1 &&
              serial.trailing_cpu_calls == 0 && lookahead.trailing_cpu_calls == 0,
              "LU repeated pivots N=%d explicit Metal calls (serial GPU/CPU %d/%d, lookahead %d/%d)",
              N, serial.trailing_gpu_calls, serial.trailing_cpu_calls,
              lookahead.trailing_gpu_calls, lookahead.trailing_cpu_calls);
    }

cleanup:
    free(A_orig);
    free(A_serial);
    free(A_lookahead);
    free(ipiv_serial);
    free(ipiv_lookahead);
}

static void test_lu_lookahead_pivots(ozaki_metal_ctx_t *ctx) {
    printf("[Group 2] LU lookahead repeated pivots, singular info and right-only overflow...\n");
    const int page_elems = (int)(get_page_size() / sizeof(double));
    check_lu_lookahead_pivot_parity(ctx, 64, 64, 16, 1, 0, 0, 0);
    check_lu_lookahead_pivot_parity(ctx, 139, 146, 32, 0, 0, 0, 0);
    check_lu_lookahead_pivot_parity(ctx, 512, 512 + page_elems, 128, 1, 0, 0, 0);
    check_lu_lookahead_pivot_parity(ctx, 139, 146, 32, 0, 1, 0, 0);
    check_lu_lookahead_pivot_parity(ctx, 139, 146, 32, 0, 0, 1, 0);
    check_lu_lookahead_pivot_parity(ctx, 139, 146, 32, 0, 1, 1, 0);
    check_lu_lookahead_pivot_parity(ctx, 64, 69, 16, 0, 0, 0, 1);
    /* At k=256, early LASWP crosses the GCD threshold of 65,536 column-pivot pairs. */
    check_lu_lookahead_pivot_parity(ctx, 1024, 1024, 256, 1, 0, 0, 0);
}

/* ============================================================================
 * Group 3: LU Singular Matrices (Exact 1-Based info > 0 & Async Drain)
 * ============================================================================ */

static void test_group3_lu_singular(ozaki_metal_ctx_t *ctx) {
    printf("[Group 3] LU singular matrices (zero col in panel 0 and later lookahead panel)...\n");

    const int N = 256;
    const int sing_cols[] = {0, 17, 150};
    double *A = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
    double *A_orig = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
    int *ipiv = (int *)malloc((size_t)N * sizeof(int));

    for (size_t ci = 0; ci < sizeof(sing_cols) / sizeof(sing_cols[0]); ci++) {
        int sc = sing_cols[ci];
        for (int la = 0; la <= 1; la++) {
            fill_lu_matrix(N, A_orig, N, 0x333000ULL + (uint64_t)sc, 0);
            for (int i = 0; i < N; i++) {
                A_orig[(size_t)i + (size_t)sc * (size_t)N] = 0.0;
            }
            memcpy(A, A_orig, (size_t)N * (size_t)N * sizeof(double));

            ozaki_solver_options_t opt;
            ozaki_solver_options_init(&opt);
            opt.nb = 64;
            opt.lookahead = la;
            opt.gpu_min_trailing = 64;

            int info = ozaki_metal_dgetrf(ctx, N, A, N, ipiv, &opt, NULL);
            CHECK(info == sc + 1, "LU singular col=%d la=%d expected info=%d got %d",
                  sc, la, sc + 1, info);
            double fres = compute_lu_factor_residual(N, A_orig, N, A, N, ipiv);
            CHECK(fres <= 1e-13, "LU singular col=%d la=%d PA=LU res=%.3e", sc, la, fres);
        }
    }

    /* Multiple zero columns: must return FIRST 1-based zero pivot (18, not 151) */
    for (int la = 0; la <= 1; la++) {
        fill_lu_matrix(N, A_orig, N, 0x333555ULL, 0);
        for (int i = 0; i < N; i++) {
            A_orig[(size_t)i + 17u * (size_t)N] = 0.0;
            A_orig[(size_t)i + 150u * (size_t)N] = 0.0;
        }
        memcpy(A, A_orig, (size_t)N * (size_t)N * sizeof(double));
        ozaki_solver_options_t opt;
        ozaki_solver_options_init(&opt);
        opt.nb = 64;
        opt.lookahead = la;
        opt.gpu_min_trailing = 64;
        int info = ozaki_metal_dgetrf(ctx, N, A, N, ipiv, &opt, NULL);
        CHECK(info == 18, "LU multi-singular la=%d expected first info=18 got %d", la, info);
    }

    /* Dynamically discovered exact rank-1 singularity after trailing update:
     * Exact integer identity matrix with col 150 = 2 * col 0 (non-zero initially,
     * becomes exact 0.0 below row 0 after panel 0 trailing update!). */
    for (int la = 0; la <= 1; la++) {
        memset(A_orig, 0, (size_t)N * (size_t)N * sizeof(double));
        for (int i = 0; i < N; i++) {
            A_orig[(size_t)i + (size_t)i * (size_t)N] = 4.0;
        }
        A_orig[0 + 150 * N] = 8.0;
        A_orig[150 + 150 * N] = 0.0;
        memcpy(A, A_orig, (size_t)N * (size_t)N * sizeof(double));
        ozaki_solver_options_t opt;
        ozaki_solver_options_init(&opt);
        opt.nb = 64;
        opt.lookahead = la;
        opt.gpu_min_trailing = 64;
        int info = ozaki_metal_dgetrf(ctx, N, A, N, ipiv, &opt, NULL);
        CHECK(info == 151, "LU dynamic singular la=%d expected info=151 got %d", la, info);
    }

    /* Verify ctx is fully reusable after singular factorizations */
    run_lu_case(ctx, 128, 128, 32, 1, 1, OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                32, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0x333999ULL, 1,
                "LU ctx reuse after singular");

    free(A); free(A_orig); free(ipiv);
}

/* ============================================================================
 * Group 4: Hybrid Cholesky Sweep (FULL_GEMM vs BLOCKED_SYRK, NaN Upper Canaries)
 * ============================================================================ */

static void run_chol_case(
    ozaki_metal_ctx_t *ctx, int N, int lda, int nb, int nrhs,
    int chol_mode, int syrk_leaf, int panel_backend, int trailing_backend,
    int gpu_min_trailing, int scale_mode, int crt_mode, int swizzle,
    int use_page_aligned, uint64_t seed, const char *label) {
    size_t mat_elems = (size_t)lda * (size_t)N;
    double *A_orig = (double *)malloc(mat_elems * sizeof(double));
    double *A_sym  = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
    double *A_work = NULL;
    void *unaligned_raw = NULL;
    size_t aligned_bytes = 0;
    if (use_page_aligned) {
        A_work = alloc_page_aligned_f64(mat_elems, &aligned_bytes);
    } else {
        A_work = alloc_unaligned_f64(mat_elems, &unaligned_raw);
    }
    int ldb = N + 7;
    double *B_orig = (double *)malloc((size_t)ldb * (size_t)nrhs * sizeof(double));
    double *X = (double *)malloc((size_t)ldb * (size_t)nrhs * sizeof(double));

    CHECK(A_orig && A_sym && A_work && B_orig && X, "%s alloc failed", label);
    if (!A_orig || !A_sym || !A_work || !B_orig || !X) goto cleanup;

    /* Poison strict upper triangle AND padding rows with distinct NaN payloads! */
    fill_spd_matrix(N, A_orig, lda, seed, 1, A_sym);
    memcpy(A_work, A_orig, mat_elems * sizeof(double));
    fill_rhs(N, nrhs, B_orig, ldb, seed ^ 0x7777ULL);
    memcpy(X, B_orig, (size_t)ldb * (size_t)nrhs * sizeof(double));

    ozaki_solver_options_t opt;
    ozaki_solver_options_init(&opt);
    opt.nb = nb;
    opt.s = 16;
    opt.scale_mode = scale_mode;
    opt.crt_mode = crt_mode;
    opt.panel_backend = panel_backend;
    opt.trailing_backend = trailing_backend;
    opt.chol_mode = chol_mode;
    opt.syrk_leaf = syrk_leaf;
    opt.gpu_min_trailing = gpu_min_trailing;
    opt.tile_swizzle_log2 = swizzle;

    ozaki_solver_profile_t prof;
    int info = ozaki_metal_dpotrf(ctx, N, A_work, lda, &opt, &prof);
    CHECK(info == 0, "%s dpotrf info=%d", label, info);
    if (info != 0) goto cleanup;

    CHECK(check_strict_upper_untouched(N, A_work, A_orig, lda),
          "%s strict upper triangle NaN canaries MUST be untouched bit-for-bit", label);
    CHECK(check_padding_untouched(N, N, A_work, A_orig, lda),
          "%s padding rows untouched", label);
    CHECK(prof.effective_nb == (N < nb ? N : nb), "%s effective_nb", label);
    const int expected_panel = (panel_backend == OZAKI_BACKEND_AUTO)
        ? ozaki_cpu_resolve_auto_backend(1) : panel_backend;
    CHECK(prof.actual_panel_backend == expected_panel && prof.actual_panel_backend != 0,
          "%s panel_backend got=%d expected=%d", label, prof.actual_panel_backend, expected_panel);

    if (trailing_backend == OZAKI_BACKEND_METAL && N > nb) {
        if (chol_mode != OZAKI_CHOL_BLOCKED_SYRK && (N - nb) >= gpu_min_trailing) {
            CHECK(prof.trailing_gpu_calls > 0,
                  "%s expected trailing_gpu_calls > 0 (N=%d nb=%d gmt=%d got %d)",
                  label, N, nb, gpu_min_trailing, prof.trailing_gpu_calls);
        } else if (chol_mode == OZAKI_CHOL_BLOCKED_SYRK && gpu_min_trailing == 0) {
            int eff_leaf = (syrk_leaf > 0) ? syrk_leaf : (nb > 128 ? nb : 128);
            if ((N - nb) > eff_leaf) {
                CHECK(prof.trailing_gpu_calls > 0,
                      "%s expected trailing_gpu_calls > 0 for gpu_min_trailing=0 (got %d)",
                      label, prof.trailing_gpu_calls);
            }
        }
    }

    size_t ps = get_page_size();
    size_t active_span = (N > 0)
        ? (((size_t)(N - 1) * (size_t)lda + (size_t)N) * sizeof(double))
        : 0;
    if (use_page_aligned && trailing_backend == OZAKI_BACKEND_METAL &&
        active_span >= ps && (active_span % ps) == 0) {
        CHECK(prof.nocopy_active == 1, "%s expected nocopy_active=1 (got %d)", label, prof.nocopy_active);
    } else {
        CHECK(prof.nocopy_active == 0, "%s expected nocopy_active=0 (got %d)", label, prof.nocopy_active);
    }

    int rc = ozaki_dpotrs(N, nrhs, A_work, lda, X, ldb);
    CHECK(rc == 0, "%s dpotrs rc=%d", label, rc);
    CHECK(check_padding_untouched(N, nrhs, X, B_orig, ldb), "%s B padding untouched", label);

    double hpl = compute_hpl_backward_error(N, nrhs, A_sym, N, X, ldb, B_orig, ldb);
    double fres = compute_chol_factor_residual(N, A_sym, N, A_work, lda);
    CHECK(hpl <= 16.0, "%s HPL=%.3g (>16)", label, hpl);
    CHECK(fres <= 1e-13, "%s factor_res=%.3e (>1e-13)", label, fres);

cleanup:
    free(A_orig);
    free(A_sym);
    if (use_page_aligned) free(A_work);
    else free(unaligned_raw);
    free(B_orig);
    free(X);
}

static void test_group4_chol_sweep(ozaki_metal_ctx_t *ctx) {
    printf("[Group 4] Hybrid Cholesky sweep (N=1..512, FULL_GEMM vs BLOCKED_SYRK, NaN upper canaries)...\n");

    const int sizes[] = {1, 17, 65, 193, 385, 512};
    const int nbs[]   = {32, 64, 128};

    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        int N = sizes[si];
        for (size_t ni = 0; ni < sizeof(nbs) / sizeof(nbs[0]); ni++) {
            int nb = nbs[ni];
            int gmt = (N >= 193) ? 64 : 32;
            int leaf = (N >= 193) ? 64 : 32;
            char lbl[128];

            snprintf(lbl, sizeof(lbl), "CHOL N=%d nb=%d FULL_GEMM", N, nb);
            run_chol_case(ctx, N, N, nb, 1, OZAKI_CHOL_FULL_GEMM, 0,
                          OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                          gmt, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0,
                          0x4000ULL + (uint64_t)N * 37ULL + (uint64_t)nb, lbl);

            snprintf(lbl, sizeof(lbl), "CHOL N=%d nb=%d BLOCKED_SYRK", N, nb);
            run_chol_case(ctx, N, N + 11, nb, 4, OZAKI_CHOL_BLOCKED_SYRK, leaf,
                          OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                          gmt, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0,
                          0x5000ULL + (uint64_t)N * 37ULL + (uint64_t)nb, lbl);

            snprintf(lbl, sizeof(lbl), "CHOL N=%d nb=%d GPU_DSYRK", N, nb);
            run_chol_case(ctx, N, (ni & 1) ? (N + 11) : N, nb, 4, OZAKI_CHOL_GPU_DSYRK, 0,
                          OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                          gmt, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, (N == 512 && !(ni & 1)) ? 1 : 0,
                          0x5800ULL + (uint64_t)N * 37ULL + (uint64_t)nb, lbl);
        }
    }

    /* Accelerate panel, CPU_NEON / Accelerate / OpenBLAS trailing, ACCU, MOD128, swizzle */
    if (ozaki_cpu_accelerate_available()) {
        run_chol_case(ctx, 256, 256, 64, 4, OZAKI_CHOL_BLOCKED_SYRK, 64,
                      OZAKI_BACKEND_ACCELERATE, OZAKI_BACKEND_METAL,
                      64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xC101ULL,
                      "CHOL N=256 AccelPanel BLOCKED_SYRK NoCopy");
        run_chol_case(ctx, 256, 256, 64, 4, OZAKI_CHOL_FULL_GEMM, 0,
                      OZAKI_BACKEND_ACCELERATE, OZAKI_BACKEND_METAL,
                      64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xC102ULL,
                      "CHOL N=256 AccelPanel FULL_GEMM NoCopy");
        run_chol_case(ctx, 256, 256, 64, 4, OZAKI_CHOL_GPU_DSYRK, 0,
                      OZAKI_BACKEND_ACCELERATE, OZAKI_BACKEND_METAL,
                      64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xC112ULL,
                      "CHOL N=256 AccelPanel GPU_DSYRK NoCopy");
        run_chol_case(ctx, 256, 265, 64, 4, OZAKI_CHOL_BLOCKED_SYRK, 64,
                      OZAKI_BACKEND_ACCELERATE, OZAKI_BACKEND_ACCELERATE,
                      128, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0, 0xC103ULL,
                      "CHOL N=256 AccelPanel AccelTrail");
    }
    run_chol_case(ctx, 256, 261, 64, 4, OZAKI_CHOL_BLOCKED_SYRK, 64,
                  OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_CPU_NEON,
                  128, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0, 0xC104ULL,
                  "CHOL N=256 NeonPanel NeonTrail");
    run_chol_case(ctx, 256, 261, 64, 4, OZAKI_CHOL_GPU_DSYRK, 0,
                  OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_CPU_NEON,
                  128, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0, 0xC114ULL,
                  "CHOL N=256 NeonPanel NeonTrail GPU_DSYRK");
    run_chol_case(ctx, 256, 256, 64, 2, OZAKI_CHOL_BLOCKED_SYRK, 64,
                  OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                  64, OZAKI_SCALE_ACCU, OZAKI_CRT_FIXED_MOD1_128, 2, 1, 0xC105ULL,
                  "CHOL N=256 ACCU MOD128 swizzle=2 NoCopy");
    run_chol_case(ctx, 256, 256, 64, 2, OZAKI_CHOL_GPU_DSYRK, 0,
                  OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                  64, OZAKI_SCALE_ACCU, OZAKI_CRT_FIXED_MOD1_128, 2, 1, 0xC115ULL,
                  "CHOL N=256 GPU_DSYRK ACCU MOD128 swizzle=2 NoCopy");
    run_chol_case(ctx, 256, 256, 64, 2, OZAKI_CHOL_GPU_DSYRK, 0,
                  OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                  64, OZAKI_SCALE_FAST, OZAKI_CRT_DF32, 0, 1, 0xC125ULL,
                  "CHOL N=256 GPU_DSYRK DF32 NoCopy");
    /* Page-aligned base with lda=264: guaranteed active span is NOT page-multiple -> arena (nocopy=0) */
    run_chol_case(ctx, 256, 264, 64, 4, OZAKI_CHOL_FULL_GEMM, 0,
                  OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                  64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xC108ULL,
                  "CHOL N=256 lda=264 non-page-active-span FULL_GEMM");
    run_chol_case(ctx, 256, 264, 64, 4, OZAKI_CHOL_BLOCKED_SYRK, 64,
                  OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                  64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xC109ULL,
                  "CHOL N=256 lda=264 non-page-active-span BLOCKED_SYRK");
    run_chol_case(ctx, 256, 264, 64, 4, OZAKI_CHOL_GPU_DSYRK, 0,
                  OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                  64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xC129ULL,
                  "CHOL N=256 lda=264 non-page-active-span GPU_DSYRK");
    /* Page-aligned NoCopy with padded lda > N whose exact guaranteed active span IS a page multiple */
    {
        const int padded_lda = 256 + (int)(get_page_size() / sizeof(double));
        run_chol_case(ctx, 256, padded_lda, 64, 4, OZAKI_CHOL_FULL_GEMM, 0,
                      OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                      64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xC118ULL,
                      "CHOL N=256 padded page-multiple active-span FULL_GEMM NoCopy");
        run_chol_case(ctx, 256, padded_lda, 64, 4, OZAKI_CHOL_BLOCKED_SYRK, 64,
                      OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                      64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xC119ULL,
                      "CHOL N=256 padded page-multiple active-span BLOCKED_SYRK NoCopy");
        run_chol_case(ctx, 256, padded_lda, 64, 4, OZAKI_CHOL_GPU_DSYRK, 0,
                      OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                      64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xC139ULL,
                      "CHOL N=256 padded page-multiple active-span GPU_DSYRK NoCopy");
    }
    /* Odd non-tile nb=17, odd syrk_leaf=17, gpu_min_trailing=0 (exercises deep recursion & odd splits) */
    run_chol_case(ctx, 131, 137, 17, 3, OZAKI_CHOL_BLOCKED_SYRK, 17,
                  OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                  0, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0, 0xC10AULL,
                  "CHOL N=131 nb=17 leaf=17 gpu_min_trailing=0");
    run_chol_case(ctx, 131, 137, 17, 3, OZAKI_CHOL_GPU_DSYRK, 0,
                  OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                  0, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0, 0xC12AULL,
                  "CHOL N=131 nb=17 GPU_DSYRK gpu_min_trailing=0");
    run_chol_case(ctx, 131, 137, 17, 3, OZAKI_CHOL_GPU_DSYRK, 0,
                  OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                  1, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0, 0xC11AULL,
                  "CHOL N=131 nb=17 GPU_DSYRK gpu_min_trailing=1");
    if (ozaki_cpu_openblas_available()) {
        run_chol_case(ctx, 193, 200, 64, 4, OZAKI_CHOL_BLOCKED_SYRK, 64,
                      OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_OPENBLAS,
                      128, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0, 0xC106ULL,
                      "CHOL N=193 OpenBLAS BLOCKED_SYRK");
        run_chol_case(ctx, 193, 200, 64, 4, OZAKI_CHOL_FULL_GEMM, 0,
                      OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_OPENBLAS,
                      128, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0, 0xC107ULL,
                      "CHOL N=193 OpenBLAS FULL_GEMM");
        run_chol_case(ctx, 193, 200, 64, 4, OZAKI_CHOL_GPU_DSYRK, 0,
                      OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_OPENBLAS,
                      128, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0, 0xC117ULL,
                      "CHOL N=193 OpenBLAS GPU_DSYRK");
    }

    /* Option A AUTO panel_backend == 0 (BLOCKED_SYRK, FULL_GEMM, GPU_DSYRK, strict upper NaN untouched) */
    run_chol_case(ctx, 256, 256, 64, 4, OZAKI_CHOL_BLOCKED_SYRK, 64,
                  OZAKI_BACKEND_AUTO, OZAKI_BACKEND_METAL,
                  64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xC201ULL,
                  "CHOL N=256 AutoPanel BLOCKED_SYRK Metal NoCopy");
    run_chol_case(ctx, 256, 256, 64, 4, OZAKI_CHOL_FULL_GEMM, 0,
                  OZAKI_BACKEND_AUTO, OZAKI_BACKEND_METAL,
                  64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xC202ULL,
                  "CHOL N=256 AutoPanel FULL_GEMM Metal NoCopy");
    run_chol_case(ctx, 256, 256, 64, 4, OZAKI_CHOL_GPU_DSYRK, 0,
                  OZAKI_BACKEND_AUTO, OZAKI_BACKEND_METAL,
                  64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xC212ULL,
                  "CHOL N=256 AutoPanel GPU_DSYRK Metal NoCopy");

    /* Explicit OpenBLAS panel backend (BLOCKED_SYRK, FULL_GEMM, GPU_DSYRK) */
    if (ozaki_cpu_openblas_has_lapack()) {
        run_chol_case(ctx, 256, 256, 64, 4, OZAKI_CHOL_BLOCKED_SYRK, 64,
                      OZAKI_BACKEND_OPENBLAS, OZAKI_BACKEND_METAL,
                      64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xC203ULL,
                      "CHOL N=256 OpenBLASPanel BLOCKED_SYRK Metal NoCopy");
        run_chol_case(ctx, 256, 256, 64, 4, OZAKI_CHOL_FULL_GEMM, 0,
                      OZAKI_BACKEND_OPENBLAS, OZAKI_BACKEND_METAL,
                      64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xC204ULL,
                      "CHOL N=256 OpenBLASPanel FULL_GEMM Metal NoCopy");
        run_chol_case(ctx, 256, 256, 64, 4, OZAKI_CHOL_GPU_DSYRK, 0,
                      OZAKI_BACKEND_OPENBLAS, OZAKI_BACKEND_METAL,
                      64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0xC214ULL,
                      "CHOL N=256 OpenBLASPanel GPU_DSYRK Metal NoCopy");
        run_chol_case(ctx, 193, 200, 64, 4, OZAKI_CHOL_BLOCKED_SYRK, 64,
                      OZAKI_BACKEND_OPENBLAS, OZAKI_BACKEND_OPENBLAS,
                      128, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0, 0xC205ULL,
                      "CHOL N=193 OpenBLASPanel OpenBLASTrail BLOCKED_SYRK");
        run_chol_case(ctx, 193, 200, 64, 4, OZAKI_CHOL_FULL_GEMM, 0,
                      OZAKI_BACKEND_OPENBLAS, OZAKI_BACKEND_OPENBLAS,
                      128, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0, 0xC206ULL,
                      "CHOL N=193 OpenBLASPanel OpenBLASTrail FULL_GEMM");
        run_chol_case(ctx, 193, 200, 64, 4, OZAKI_CHOL_GPU_DSYRK, 0,
                      OZAKI_BACKEND_OPENBLAS, OZAKI_BACKEND_OPENBLAS,
                      128, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 0, 0xC216ULL,
                      "CHOL N=193 OpenBLASPanel OpenBLASTrail GPU_DSYRK");
    }

    /* Direct parity: N=512, nb=64, page-aligned NoCopy, FULL_GEMM vs BLOCKED_SYRK vs GPU_DSYRK */
    const int N = 512;
    size_t bytes = 0;
    double *A_orig = alloc_page_aligned_f64((size_t)N * (size_t)N, &bytes);
    double *A_sym  = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
    double *A_full = alloc_page_aligned_f64((size_t)N * (size_t)N, &bytes);
    double *A_blk  = alloc_page_aligned_f64((size_t)N * (size_t)N, &bytes);
    double *A_dsyrk = alloc_page_aligned_f64((size_t)N * (size_t)N, &bytes);
    void *un_raw = NULL;
    void *un_dsyrk_raw = NULL;
    double *A_un   = alloc_unaligned_f64((size_t)N * (size_t)N, &un_raw);
    double *A_dsyrk_un = alloc_unaligned_f64((size_t)N * (size_t)N, &un_dsyrk_raw);
    double *B0 = (double *)malloc((size_t)N * 4 * sizeof(double));
    double *X_full = (double *)malloc((size_t)N * 4 * sizeof(double));
    double *X_blk  = (double *)malloc((size_t)N * 4 * sizeof(double));
    double *X_dsyrk = (double *)malloc((size_t)N * 4 * sizeof(double));

    fill_spd_matrix(N, A_orig, N, 0x512C001ULL, 1, A_sym);
    memcpy(A_full,  A_orig, (size_t)N * (size_t)N * sizeof(double));
    memcpy(A_blk,   A_orig, (size_t)N * (size_t)N * sizeof(double));
    memcpy(A_dsyrk, A_orig, (size_t)N * (size_t)N * sizeof(double));
    memcpy(A_un,    A_orig, (size_t)N * (size_t)N * sizeof(double));
    memcpy(A_dsyrk_un, A_orig, (size_t)N * (size_t)N * sizeof(double));
    fill_rhs(N, 4, B0, N, 0x512C002ULL);
    memcpy(X_full,  B0, (size_t)N * 4 * sizeof(double));
    memcpy(X_blk,   B0, (size_t)N * 4 * sizeof(double));
    memcpy(X_dsyrk, B0, (size_t)N * 4 * sizeof(double));

    ozaki_solver_options_t opt;
    ozaki_solver_options_init(&opt);
    opt.nb = 64;
    opt.s = 16;
    opt.scale_mode = OZAKI_SCALE_FAST;
    opt.crt_mode = OZAKI_CRT_LIMB16;
    opt.gpu_min_trailing = 64; /* Explicit non-default override exercises Metal even on Apple10 */

    ozaki_solver_profile_t p_full, p_blk, p_un, p_dsyrk, p_dsyrk_un;
    opt.chol_mode = OZAKI_CHOL_FULL_GEMM;
    CHECK(ozaki_metal_dpotrf(ctx, N, A_full, N, &opt, &p_full) == 0, "CHOL 512 FULL_GEMM NoCopy");
    opt.chol_mode = OZAKI_CHOL_BLOCKED_SYRK;
    opt.syrk_leaf = 0; /* default max(nb, 128) = 128 */
    CHECK(ozaki_metal_dpotrf(ctx, N, A_blk,  N, &opt, &p_blk) == 0, "CHOL 512 BLOCKED_SYRK NoCopy");
    CHECK(ozaki_metal_dpotrf(ctx, N, A_un,   N, &opt, &p_un) == 0, "CHOL 512 BLOCKED_SYRK unaligned");
    opt.chol_mode = OZAKI_CHOL_GPU_DSYRK;
    opt.lookahead = 0; /* Compare the two single-update modes with identical panel geometry. */
    CHECK(ozaki_metal_dpotrf(ctx, N, A_dsyrk,    N, &opt, &p_dsyrk) == 0, "CHOL 512 GPU_DSYRK NoCopy");
    CHECK(ozaki_metal_dpotrf(ctx, N, A_dsyrk_un, N, &opt, &p_dsyrk_un) == 0, "CHOL 512 GPU_DSYRK unaligned");

    CHECK(check_strict_upper_untouched(N, A_full,     A_orig, N), "CHOL 512 FULL_GEMM upper NaN untouched");
    CHECK(check_strict_upper_untouched(N, A_blk,      A_orig, N), "CHOL 512 BLOCKED_SYRK upper NaN untouched");
    CHECK(check_strict_upper_untouched(N, A_un,       A_orig, N), "CHOL 512 unaligned upper NaN untouched");
    CHECK(check_strict_upper_untouched(N, A_dsyrk,    A_orig, N), "CHOL 512 GPU_DSYRK upper NaN untouched");
    CHECK(check_strict_upper_untouched(N, A_dsyrk_un, A_orig, N), "CHOL 512 GPU_DSYRK unaligned upper NaN untouched");
    CHECK(p_full.nocopy_active == 1 && p_blk.nocopy_active == 1 && p_un.nocopy_active == 0 &&
          p_dsyrk.nocopy_active == 1 && p_dsyrk_un.nocopy_active == 0,
          "CHOL 512 nocopy flags (%d, %d, %d, %d, %d)",
          p_full.nocopy_active, p_blk.nocopy_active, p_un.nocopy_active,
          p_dsyrk.nocopy_active, p_dsyrk_un.nocopy_active);
    CHECK(p_full.trailing_gpu_calls > 0 && p_blk.trailing_gpu_calls > 0 && p_blk.trailing_cpu_calls > 0 &&
          p_dsyrk.trailing_gpu_calls == p_full.trailing_gpu_calls,
          "CHOL 512 call counts (full_gpu=%d, blk_gpu=%d, blk_cpu=%d, dsyrk_gpu=%d)",
          p_full.trailing_gpu_calls, p_blk.trailing_gpu_calls, p_blk.trailing_cpu_calls,
          p_dsyrk.trailing_gpu_calls);
    CHECK(p_blk.cpu_diag_syrk_ms >= 0.0 && p_blk.lookahead_overlap_ms >= 0.0,
          "CHOL 512 overlap & diag timing non-negative");
    CHECK(memcmp(A_blk, A_un, (size_t)N * (size_t)N * sizeof(double)) == 0,
          "CHOL 512 BLOCKED_SYRK NoCopy==unaligned BIT-EXACT");
    CHECK(memcmp(A_dsyrk, A_dsyrk_un, (size_t)N * (size_t)N * sizeof(double)) == 0,
          "CHOL 512 GPU_DSYRK NoCopy==unaligned BIT-EXACT");

    /* Lower-triangle parity between FULL_GEMM, BLOCKED_SYRK, and GPU_DSYRK */
    double max_diff_fb = 0.0, max_diff_fd = 0.0, max_diff_bd = 0.0, max_l = 0.0;
    for (int j = 0; j < N; j++) {
        for (int i = j; i < N; i++) {
            double vf = A_full[(size_t)i + (size_t)j * (size_t)N];
            double vb = A_blk[(size_t)i + (size_t)j * (size_t)N];
            double vd = A_dsyrk[(size_t)i + (size_t)j * (size_t)N];
            double d_fb = fabs(vf - vb);
            double d_fd = fabs(vf - vd);
            double d_bd = fabs(vb - vd);
            if (d_fb > max_diff_fb) max_diff_fb = d_fb;
            if (d_fd > max_diff_fd) max_diff_fd = d_fd;
            if (d_bd > max_diff_bd) max_diff_bd = d_bd;
            if (fabs(vf) > max_l) max_l = fabs(vf);
        }
    }
    double rel_diff_fb = (max_l > 0.0) ? (max_diff_fb / max_l) : max_diff_fb;
    double rel_diff_fd = (max_l > 0.0) ? (max_diff_fd / max_l) : max_diff_fd;
    double rel_diff_bd = (max_l > 0.0) ? (max_diff_bd / max_l) : max_diff_bd;
    CHECK(rel_diff_fb <= 1e-13, "CHOL 512 FULL_GEMM vs BLOCKED_SYRK rel_diff=%.3e", rel_diff_fb);
    CHECK(rel_diff_fd <= 1e-15, "CHOL 512 GPU_DSYRK vs FULL_GEMM rel_diff=%.3e", rel_diff_fd);
    CHECK(rel_diff_bd <= 1e-15, "CHOL 512 GPU_DSYRK vs BLOCKED_SYRK rel_diff=%.3e", rel_diff_bd);

    CHECK(ozaki_dpotrs(N, 4, A_full,  N, X_full,  N) == 0, "CHOL 512 FULL dpotrs");
    CHECK(ozaki_dpotrs(N, 4, A_blk,   N, X_blk,   N) == 0, "CHOL 512 BLK dpotrs");
    CHECK(ozaki_dpotrs(N, 4, A_dsyrk, N, X_dsyrk, N) == 0, "CHOL 512 GPU_DSYRK dpotrs");
    double hpl_full  = compute_hpl_backward_error(N, 4, A_sym, N, X_full,  N, B0, N);
    double hpl_blk   = compute_hpl_backward_error(N, 4, A_sym, N, X_blk,   N, B0, N);
    double hpl_dsyrk = compute_hpl_backward_error(N, 4, A_sym, N, X_dsyrk, N, B0, N);
    double fres_blk  = compute_chol_factor_residual(N, A_sym, N, A_blk, N);
    double fres_dsyrk = compute_chol_factor_residual(N, A_sym, N, A_dsyrk, N);
    CHECK(hpl_full <= 16.0 && hpl_blk <= 16.0 && hpl_dsyrk <= 16.0,
          "CHOL 512 HPL (full=%.3g, blk=%.3g, dsyrk=%.3g)", hpl_full, hpl_blk, hpl_dsyrk);
    CHECK(fres_blk <= 1e-13 && fres_dsyrk <= 1e-13,
          "CHOL 512 factor_res (blk=%.3e, dsyrk=%.3e)", fres_blk, fres_dsyrk);
    printf("  CHOL 512 (nb=64): FULL=%.2f ms, BLK_SYRK=%.2f ms, GPU_DSYRK=%.2f ms (gpu=%.2f, HPL=%.3g, diff_full=%.2e, diff_blk=%.2e)\n",
           p_full.total_ms, p_blk.total_ms, p_dsyrk.total_ms, p_dsyrk.gpu_trailing_ms,
           hpl_dsyrk, rel_diff_fd, rel_diff_bd);

    free(A_orig); free(A_sym); free(A_full); free(A_blk); free(A_dsyrk);
    free(un_raw); free(un_dsyrk_raw); free(B0); free(X_full); free(X_blk); free(X_dsyrk);
}

/* ============================================================================
 * Group 5: Cholesky Non-SPD & NaN Diagonal Exact 1-Based info > 0
 * ============================================================================ */

static void test_cholesky_panel_lookahead(ozaki_metal_ctx_t *ctx) {
    printf("[Cholesky lookahead] Split domains, panel failure and non-finite fallback...\n");
    enum { n = 146, lda = 151, small_n = 8 };
    const size_t bytes = (size_t)n * lda * sizeof(double);
    double *orig = (double *)calloc(1, bytes);
    double *work = (double *)malloc(bytes);
    double *sym = (double *)calloc((size_t)n * n, sizeof(double));
    CHECK(orig && work && sym, "Cholesky lookahead allocation");
    if (orig && work && sym) {
        fill_spd_matrix(n, orig, lda, 0x2D001ULL, 1, sym);
        const int backends[] = {OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_OPENBLAS};
        const int modes = ozaki_cpu_openblas_has_lapack() ? 3 : 2;
        for (int mode = 0; mode < modes; ++mode) {
            ozaki_solver_options_t opt;
            ozaki_solver_options_init(&opt);
            CHECK(opt.lookahead == 1, "Cholesky C lookahead defaults on");
            if (mode == 0) opt.lookahead = 0;
            opt.nb = 48;
            opt.gpu_min_trailing = 1;
            opt.panel_backend = backends[mode];

            memcpy(work, orig, bytes);
            ozaki_solver_profile_t prof;
            const int info = ozaki_metal_dpotrf(ctx, n, work, lda, &opt, &prof);
            CHECK(info == 0 && prof.trailing_gpu_calls == (mode == 0 ? 3 : 7) &&
                  prof.trailing_cpu_calls == 0,
                  "Cholesky lookahead=%d backend=%d info=%d GPU=%d CPU=%d",
                  opt.lookahead, opt.panel_backend, info, prof.trailing_gpu_calls, prof.trailing_cpu_calls);
            CHECK(opt.lookahead || prof.lookahead_overlap_ms == 0.0, "Cholesky serial mode no overlap");
            CHECK(check_strict_upper_untouched(n, work, orig, lda) &&
                  check_padding_untouched(n, n, work, orig, lda),
                  "Cholesky lookahead upper/padding NaN bits");
            if (info == 0) {
                const double residual = compute_chol_factor_residual(n, sym, n, work, lda);
                CHECK(residual <= 1e-15, "Cholesky lookahead residual %.3e", residual);
            }

            opt.nb = 2;
            double small[small_n * small_n] = {0};
            for (int col = 0; col < small_n; ++col) {
                small[col + col * small_n] = 4.0;
                for (int row = 0; row < col; ++row) {
                    small[row + col * small_n] = make_nan_canary((uint64_t)(row + col * small_n));
                }
            }
            double expected_upper[small_n * small_n];
            memcpy(expected_upper, small, sizeof(small));
            small[3 + 3 * small_n] = -1.0;
            small[6] = 1.0; /* The disjoint RR update changes C[6,6] even if the next panel fails. */
            const int late_info = ozaki_metal_dpotrf(ctx, small_n, small, small_n, &opt, &prof);
            CHECK(late_info == 4 && small[6 + 6 * small_n] == 3.75 &&
                  prof.trailing_gpu_calls == (mode == 0 ? 1 : 3),
                  "Cholesky lookahead=%d drains RR on next-panel failure info=%d GPU=%d",
                  opt.lookahead, late_info, prof.trailing_gpu_calls);
            CHECK(check_strict_upper_untouched(small_n, small, expected_upper, small_n),
                  "Cholesky lookahead upper bits after next-panel failure");

            memcpy(small, expected_upper, sizeof(small));
            small[4] = INFINITY;
            double before[small_n * small_n];
            memcpy(before, small, sizeof(before));
            CHECK(ozaki_metal_dpotrf(ctx, small_n, small, small_n, &opt, NULL) == -1 &&
                  memcmp(small, before, sizeof(small)) == 0,
                  "Cholesky lookahead preflight rejects active Inf before writes");

            memcpy(small, expected_upper, sizeof(small));
            opt.nb = 1;
            small[0] = ldexp(1.0, -1000);
            small[4] = ldexp(1.0, 700); /* TRSM later overflows in the R rows only. */
            const int overflow_info = ozaki_metal_dpotrf(ctx, small_n, small, small_n, &opt, &prof);
            CHECK(overflow_info == 5 && prof.trailing_cpu_calls > 0,
                  "Cholesky lookahead=%d backend=%d intermediate overflow info=%d CPU=%d",
                  opt.lookahead, opt.panel_backend, overflow_info, prof.trailing_cpu_calls);
            CHECK(check_strict_upper_untouched(small_n, small, expected_upper, small_n),
                  "Cholesky lookahead upper bits after intermediate overflow");

            memcpy(small, expected_upper, sizeof(small));
            small[0] = ldexp(1.0, -1000);
            small[1 + small_n] = -1.0;
            small[4] = ldexp(1.0, 700);
            small[6] = ldexp(1.0, -500);
            const int mixed_info = ozaki_metal_dpotrf(ctx, small_n, small, small_n, &opt, &prof);
            CHECK(mixed_info == 2 && small[6 + 6 * small_n] == 3.0 &&
                  prof.trailing_gpu_calls == opt.lookahead &&
                  prof.trailing_cpu_calls == (opt.lookahead ? 2 : 1),
                  "Cholesky lookahead=%d backend=%d retries only rejected domains despite panel failure: info=%d GPU=%d CPU=%d",
                  opt.lookahead, opt.panel_backend, mixed_info, prof.trailing_gpu_calls, prof.trailing_cpu_calls);
        }
    }
    free(orig);
    free(work);
    free(sym);
}

#ifdef OZAKI_PHASE56_ABLATIONS
static void test_lu_l21_guarded_reuse(ozaki_metal_ctx_t *ctx) {
    printf("[LU L21 reuse] Async hit, incompatible view, alias, and pre-submit rejection...\n");
    enum { m = 67, strip_n = 9, right_n = 11, k = 13, ld = 73, span = ld * m };
    enum { hit, source_offset, alias_c, nonfinite_a, nonfinite_strip_b,
           ambiguous_strip_b, nonfinite_right_b, nonfinite_right_c, cases };
    const size_t bytes = 6 * span * sizeof(double);
    void *contents = NULL;
    void *buf = ozaki_metal_alloc_buffer_for_test(ctx, bytes, 0, &contents);
    CHECK(buf && contents, "guarded LU L21 test buffer");
    if (!buf || !contents) return;

    double *a = (double *)contents;
    double *strip_b = a + span;
    double *strip_c = strip_b + span;
    double *other_a = strip_c + span;
    double *right_b = other_a + span;
    double *right_c = right_b + span;
    double expected_strip[span];
    double expected_right[span];

    ozaki_metal_gemm_options_t opt;
    ozaki_metal_gemm_options_init(&opt);
    opt.backend = OZAKI_BACKEND_METAL;
    opt.scale_backend = OZAKI_METAL_GPU;
    opt.encode_backend = OZAKI_METAL_GPU;
    opt.crt_mode = OZAKI_CRT_LIMB16;
    for (int op = 14; op <= 16; op += 2) {
        opt.s = op;
        ozaki_moduli_table_t table;
        CHECK(ozaki_init_moduli_table(op, &table) == 0, "LU L21 s=%d moduli", op);
        const double boundary = exp2(fmod(0.5 * ozaki_scaling_log2_budget(&table), 1.0));
        for (int test = 0; test < cases; ++test) {
            memset(a, 0, bytes);
            a[0] = 0.5;
            other_a[0] = 1.0;
            strip_b[0] = 0.5;
            right_b[0] = 1.0;
            for (int j = 0; j < m; ++j) {
                for (int i = 0; i < ld; ++i) {
                    const size_t pos = (size_t)j * ld + i;
                    strip_c[pos] = (j < strip_n && i < m) ? 4.0 : make_nan_canary(pos + span);
                    right_c[pos] = (j < right_n && i < m) ? 4.0 : make_nan_canary(pos);
                }
            }
            if (test == nonfinite_a) a[0] = INFINITY;
            if (test == nonfinite_strip_b) strip_b[0] = INFINITY;
            if (test == ambiguous_strip_b) strip_b[0] = boundary;
            if (test == nonfinite_right_b) right_b[(right_n - 1) * ld + k - 1] = INFINITY;
            if (test == nonfinite_right_c) right_c[(right_n - 1) * ld + m - 1] = INFINITY;
            const size_t offsets[] = {
                0, span * sizeof(double), 2 * span * sizeof(double),
                test == source_offset ? 3 * span * sizeof(double) : 0,
                4 * span * sizeof(double), test == alias_c ? 0 : 5 * span * sizeof(double)
            };

            const int reject_strip = test == nonfinite_a || test == nonfinite_strip_b;
            const int reject_right = test == alias_c || test == nonfinite_a ||
                test == nonfinite_right_b || test == nonfinite_right_c;
            const double *right_output = test == alias_c ? a : right_c;
            memcpy(expected_strip, strip_c, sizeof(expected_strip));
            memcpy(expected_right, right_output, sizeof(expected_right));
            if (!reject_strip) expected_strip[0] -= a[0] * strip_b[0];
            if (!reject_right) expected_right[0] -= test == source_offset ? 1.0 : 0.5;

            const uint64_t hits_before = ozaki_metal_lu_l21_reuse_count_for_test();
            int strip_rc = -99;
            int submitted = -1;
            const int right_rc = ozaki_metal_lu_l21_pair_for_test(
                ctx, buf, m, strip_n, right_n, k, ld, offsets, &opt, &strip_rc, &submitted);
            const uint64_t hits = ozaki_metal_lu_l21_reuse_count_for_test() - hits_before;
            CHECK(strip_rc == (reject_strip ? -1 : 0) && right_rc == (reject_right ? -1 : 0) &&
                  submitted == !reject_right,
                  "LU L21 s=%d case=%d strip=%d right=%d submitted=%d",
                  op, test, strip_rc, right_rc, submitted);
            CHECK(hits == (uint64_t)(test == hit),
                  "LU L21 s=%d case=%d expected certified hit/miss, hits=%llu",
                  op, test, (unsigned long long)hits);
            CHECK(memcmp(strip_c, expected_strip, sizeof(expected_strip)) == 0 &&
                  memcmp(right_output, expected_right, sizeof(expected_right)) == 0,
                  "LU L21 s=%d case=%d writes, pre-submit rejection and padding", op, test);
        }
    }
    ozaki_metal_release_buffer_for_test(buf);
}

static void test_lu_l21_factor_parity(ozaki_metal_ctx_t *ctx) {
    printf("[LU L21 reuse] Paired factor and pivot parity at s=14 and s=16...\n");
    const int sizes[] = {131, 256, 512, 1024, 4096};
    const char *saved_env = getenv("OZAKI_BENCH_DISABLE_L21_REUSE");
    char *saved = saved_env ? strdup(saved_env) : NULL;
    if (saved_env && !saved) {
        CHECK(0, "save LU L21 ablation environment");
        return;
    }

    ozaki_solver_options_t opt;
    ozaki_solver_options_init(&opt);
    opt.trailing_backend = OZAKI_BACKEND_METAL;
    opt.gpu_min_trailing = 1;
    for (size_t idx = 0; idx < sizeof(sizes) / sizeof(sizes[0]); ++idx) {
        const int n = sizes[idx];
        const int ld = n + 3;
        const size_t bytes = (size_t)n * ld * sizeof(double);
        double *reuse = (double *)malloc(bytes);
        double *baseline = (double *)malloc(bytes);
        int *pivots = (int *)malloc((size_t)2 * n * sizeof(int));
        CHECK(reuse && baseline && pivots, "paired LU L21 N=%d allocation", n);
        if (!reuse || !baseline || !pivots) {
            free(reuse);
            free(baseline);
            free(pivots);
            break;
        }

        opt.nb = n <= 256 ? (n == 131 ? 17 : 64) : 128;
        for (int op = 14; op <= 16; op += 2) {
            opt.s = op;
            g_rng = 0xA1200BFEULL;
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < ld; ++i) {
                    const size_t pos = (size_t)j * ld + i;
                    reuse[pos] = i == n - 1 - j ? 4.0 : (i < n
                        ? rand_uniform(-1.0, 1.0) / n : make_nan_canary(pos));
                }
            }
            memcpy(baseline, reuse, bytes);
            const uint64_t before = ozaki_metal_lu_l21_reuse_count_for_test();
            setenv("OZAKI_BENCH_DISABLE_L21_REUSE", "0", 1);
            const int reuse_rc = ozaki_metal_dgetrf(ctx, n, reuse, ld, pivots, &opt, NULL);
            const uint64_t after_reuse = ozaki_metal_lu_l21_reuse_count_for_test();
            setenv("OZAKI_BENCH_DISABLE_L21_REUSE", "1", 1);
            const int baseline_rc = ozaki_metal_dgetrf(ctx, n, baseline, ld, pivots + n, &opt, NULL);
            CHECK(reuse_rc == 0 && baseline_rc == 0 && memcmp(reuse, baseline, bytes) == 0 &&
                  memcmp(pivots, pivots + n, (size_t)n * sizeof(int)) == 0,
                  "LU L21 N=%d s=%d factor and pivots, reuse rc=%d baseline rc=%d",
                  n, op, reuse_rc, baseline_rc);
            CHECK(ozaki_metal_lu_l21_reuse_count_for_test() == after_reuse && after_reuse > before,
                  "LU L21 N=%d s=%d async hits=%llu and ablation disabled reuse",
                  n, op, (unsigned long long)(after_reuse - before));
        }
        free(reuse);
        free(baseline);
        free(pivots);
    }

    if (saved) setenv("OZAKI_BENCH_DISABLE_L21_REUSE", saved, 1);
    else unsetenv("OZAKI_BENCH_DISABLE_L21_REUSE");
    free(saved);
}

static void test_cholesky_l21_guarded_reuse(ozaki_metal_ctx_t *ctx) {
    printf("[Cholesky L21 reuse] Guarded hit, mismatched view, and producer/consumer rejection...\n");
    enum { r = 67, p = 9, k = 13, ld = 73, span = ld * r };
    enum { hit, mismatched_view, nonfinite_a, nonfinite_b, ambiguous_b, nonfinite_c, cases };
    const size_t bytes = 5 * span * sizeof(double);
    void *contents = NULL;
    void *buf = ozaki_metal_alloc_buffer_for_test(ctx, bytes, 0, &contents);
    CHECK(buf && contents, "guarded L21 test buffer");
    if (!buf || !contents) return;

    double *a = (double *)contents;
    double *b = a + span;
    double *rp = b + span;
    double *rr_a = rp + span;
    double *rr = rr_a + span;
    double expected_rr[span];
    double expected_rp[span];
    const size_t rp_offset = 2 * span * sizeof(double);
    const size_t rr_offset = 4 * span * sizeof(double);

    ozaki_metal_gemm_options_t opt;
    ozaki_metal_gemm_options_init(&opt);
    opt.backend = OZAKI_BACKEND_METAL;
    opt.scale_backend = OZAKI_METAL_GPU;
    opt.encode_backend = OZAKI_METAL_GPU;
    opt.crt_mode = OZAKI_CRT_LIMB16;
    for (int op = 14; op <= 16; op += 2) {
        opt.s = op;
        ozaki_moduli_table_t table;
        CHECK(ozaki_init_moduli_table(op, &table) == 0, "L21 s=%d moduli", op);
        const double boundary = exp2(fmod(0.5 * ozaki_scaling_log2_budget(&table), 1.0));
        for (int test = 0; test < cases; ++test) {
            memset(a, 0, bytes);
            a[0] = 0.5;
            b[0] = 0.5;
            rr_a[0] = 1.0;
            for (int j = 0; j < r; ++j) {
                for (int i = 0; i < ld; ++i) {
                    const size_t idx = (size_t)j * ld + i;
                    rp[idx] = (j < p && i < r) ? 4.0 : make_nan_canary(idx + span);
                    rr[idx] = (i >= j && i < r) ? 4.0 : make_nan_canary(idx);
                }
            }
            if (test == nonfinite_a) a[0] = INFINITY;
            if (test == nonfinite_b) b[0] = INFINITY;
            if (test == ambiguous_b) b[0] = boundary;
            if (test == nonfinite_c) rr[r - 1] = make_nan_canary(999);
            memcpy(expected_rp, rp, sizeof(expected_rp));
            memcpy(expected_rr, rr, sizeof(expected_rr));
            const int reject_rp = test == nonfinite_a || test == nonfinite_b;
            const int reject_rr = test == nonfinite_a || test == nonfinite_c;
            if (!reject_rp) expected_rp[0] -= a[0] * b[0];
            if (!reject_rr) expected_rr[0] -= test == mismatched_view ? 1.0 : 0.25;
            const size_t rr_a_offset = test == mismatched_view ? 3 * span * sizeof(double) : 0;

            const uint64_t hits_before = ozaki_metal_chol_l21_reuse_count_for_test();
            int rp_rc = -99;
            const int rr_rc = ozaki_metal_chol_l21_pair_for_test(
                ctx, buf, r, p, k, ld, 0, span * sizeof(double),
                rp_offset, rr_a_offset, rr_offset, &opt, &rp_rc);
            const uint64_t hits = ozaki_metal_chol_l21_reuse_count_for_test() - hits_before;
            CHECK(rp_rc == (reject_rp ? -1 : 0) &&
                  rr_rc == (reject_rr ? OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE : 0),
                  "L21 s=%d case=%d RP rc=%d RR rc=%d", op, test, rp_rc, rr_rc);
            CHECK(hits == (uint64_t)(test == hit || test == nonfinite_c),
                  "L21 s=%d case=%d expected certified hit/miss, hits=%llu",
                  op, test, (unsigned long long)hits);
            CHECK(memcmp(rp, expected_rp, sizeof(expected_rp)) == 0 &&
                  memcmp(rr, expected_rr, sizeof(expected_rr)) == 0,
                  "L21 s=%d case=%d writes, untouched sentinel, upper and padding", op, test);
        }
    }
    ozaki_metal_release_buffer_for_test(buf);
}

static void test_cholesky_l21_factor_parity(ozaki_metal_ctx_t *ctx) {
    printf("[Cholesky L21 reuse] Paired factor parity at s=14 and s=16...\n");
    const int sizes[] = {131, 256, 512, 1024, 4096};
    const char *saved_env = getenv("OZAKI_BENCH_DISABLE_L21_REUSE");
    char *saved = saved_env ? strdup(saved_env) : NULL;
    if (saved_env && !saved) {
        CHECK(0, "save L21 ablation environment");
        return;
    }

    ozaki_solver_options_t opt;
    ozaki_solver_options_init(&opt);
    opt.trailing_backend = OZAKI_BACKEND_METAL;
    opt.gpu_min_trailing = 1;
    for (size_t idx = 0; idx < sizeof(sizes) / sizeof(sizes[0]); ++idx) {
        const int n = sizes[idx];
        const int ld = n + 3;
        const size_t bytes = (size_t)n * ld * sizeof(double);
        double *reuse = (double *)malloc(bytes);
        double *baseline = (double *)malloc(bytes);
        CHECK(reuse && baseline, "paired L21 N=%d allocation", n);
        if (!reuse || !baseline) {
            free(reuse);
            free(baseline);
            break;
        }

        opt.nb = n <= 256 ? (n == 131 ? 17 : 64) : 128;
        for (int op = 14; op <= 16; op += 2) {
            opt.s = op;
            g_rng = 0xA1200AFEULL;
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < ld; ++i) {
                    const size_t pos = (size_t)j * ld + i;
                    reuse[pos] = i == j ? 4.0 : (i > j && i < n
                        ? rand_uniform(-1.0, 1.0) / n : make_nan_canary(pos));
                }
            }
            memcpy(baseline, reuse, bytes);
            const uint64_t before = ozaki_metal_chol_l21_reuse_count_for_test();
            setenv("OZAKI_BENCH_DISABLE_L21_REUSE", "0", 1);
            const int reuse_rc = ozaki_metal_dpotrf(ctx, n, reuse, ld, &opt, NULL);
            const uint64_t after_reuse = ozaki_metal_chol_l21_reuse_count_for_test();
            setenv("OZAKI_BENCH_DISABLE_L21_REUSE", "1", 1);
            const int baseline_rc = ozaki_metal_dpotrf(ctx, n, baseline, ld, &opt, NULL);
            CHECK(reuse_rc == 0 && baseline_rc == 0 && memcmp(reuse, baseline, bytes) == 0,
                  "L21 factor N=%d s=%d reuse rc=%d baseline rc=%d",
                  n, op, reuse_rc, baseline_rc);
            CHECK(ozaki_metal_chol_l21_reuse_count_for_test() == after_reuse &&
                  after_reuse > before,
                  "L21 factor N=%d s=%d guarded attempts=%llu and ablation disabled reuse",
                  n, op, (unsigned long long)(after_reuse - before));
        }
        free(reuse);
        free(baseline);
    }

    if (saved) setenv("OZAKI_BENCH_DISABLE_L21_REUSE", saved, 1);
    else unsetenv("OZAKI_BENCH_DISABLE_L21_REUSE");
    free(saved);
}
#endif

static void test_cholesky_auto_lookahead(ozaki_metal_ctx_t *ctx) {
    printf("[Cholesky AUTO lookahead] Require Metal RP and RR, allow CPU PP...\n");
    enum { n = 2048, nb = 512, serial_route = 0, metal_pp_route = 1, cpu_pp_route = 2 };
    ozaki_solver_options_t opt;
    ozaki_solver_options_init(&opt);
    opt.trailing_backend = OZAKI_BACKEND_AUTO;
    opt.nb = nb;
    opt.s = 14;
    CHECK(ozaki_solver_chol_lookahead_route_for_test(1, n, &opt, nb, n - nb) == cpu_pp_route,
          "Apple10 AUTO lookahead uses CPU PP with eligible RP/RR");
    CHECK(ozaki_solver_chol_lookahead_route_for_test(1, n, &opt, nb, n - 2 * nb) == serial_route,
          "AUTO stays serial when RR is below its Metal floor");
    CHECK(ozaki_solver_chol_lookahead_route_for_test(1, 2624, &opt, 64, 2560) == serial_route,
          "AUTO stays serial when RP is below its Metal floor");
    CHECK(ozaki_solver_chol_lookahead_route_for_test(0, n, &opt, nb, n - nb) == serial_route,
          "Pre-Apple10 AUTO stays on CPU");
    opt.lookahead = 0;
    CHECK(ozaki_solver_chol_lookahead_route_for_test(1, n, &opt, nb, n - nb) == serial_route,
          "AUTO honors lookahead=False");
    opt.lookahead = 1;
    opt.nb = 0;
    CHECK(ozaki_solver_chol_lookahead_route_for_test(1, 4096, &opt, 256, 3840) == cpu_pp_route,
          "AUTO lookahead supports nb=0 at its resolved width of 256");
    opt.nb = nb;
    opt.trailing_backend = OZAKI_BACKEND_METAL;
    CHECK(ozaki_solver_chol_lookahead_route_for_test(1, n, &opt, nb, n - nb) == metal_pp_route,
          "Explicit Metal keeps eligible PP on GPU");
    CHECK(ozaki_solver_chol_lookahead_route_for_test(1, n, &opt, nb, n - 2 * nb) == serial_route,
          "Default lookahead skips small RR even with explicit Metal");
    opt.scale_mode = OZAKI_SCALE_ACCU;
    CHECK(ozaki_solver_chol_lookahead_route_for_test(1, n, &opt, nb, n - nb) == serial_route,
          "ACCU stays on the whole-update path");
    opt.scale_mode = OZAKI_SCALE_FAST;
    opt.trailing_backend = OZAKI_BACKEND_AUTO;

    if (!ozaki_metal_supports_apple10(ctx)) return;

    const size_t bytes = (size_t)n * n * sizeof(double);
    double *orig = (double *)calloc(1, bytes);
    double *work = (double *)malloc(bytes);
    CHECK(orig && work, "AUTO Cholesky lookahead allocation");
    if (orig && work) {
        for (int col = 0; col < n; ++col) {
            orig[col + col * n] = 4.0;
            for (int row = 0; row < col; ++row) {
                orig[row + col * n] = make_nan_canary((uint64_t)(row + col * n));
            }
        }
        /* Exact dyadic fixture with nonzero first-update products in PP, RP and RR. */
        orig[nb] = 1.0;
        orig[2 * nb] = 0.5;
        orig[nb + nb * n] = 4.25;
        orig[2 * nb + nb * n] = 0.125;
        orig[2 * nb + 2 * nb * n] = 4.0625;
        for (int lookahead = 0; lookahead <= 1; ++lookahead) {
            opt.lookahead = lookahead;
            memcpy(work, orig, bytes);
            ozaki_solver_profile_t prof;
            const int info = ozaki_metal_dpotrf(ctx, n, work, n, &opt, &prof);
            CHECK(info == 0 && prof.actual_trailing_backend == OZAKI_BACKEND_METAL &&
                  prof.trailing_gpu_calls == 2 + lookahead && prof.trailing_cpu_calls == 1 + lookahead,
                  "Apple10 live AUTO lookahead=%d info=%d GPU=%d CPU=%d",
                  lookahead, info, prof.trailing_gpu_calls, prof.trailing_cpu_calls);
            CHECK(work[nb] == 0.5 && work[2 * nb] == 0.25 &&
                  work[nb + nb * n] == 2.0 && work[2 * nb + nb * n] == 0.0 &&
                  work[2 * nb + 2 * nb * n] == 2.0,
                  "Apple10 live AUTO lookahead=%d exact PP/RP/RR factor", lookahead);
            CHECK(check_strict_upper_untouched(n, work, orig, n),
                  "Apple10 live AUTO lookahead=%d upper bits untouched", lookahead);
        }
    }
    free(orig);
    free(work);
}

static void test_group5_chol_non_spd(ozaki_metal_ctx_t *ctx) {
    printf("[Group 5] Cholesky non-SPD & NaN diagonal (exact 1-based info > 0, upper untouched)...\n");

    const int N = 256;
    size_t bytes = 0;
    double *A_orig = alloc_page_aligned_f64((size_t)N * (size_t)N, &bytes);
    double *A_work = alloc_page_aligned_f64((size_t)N * (size_t)N, &bytes);

    ozaki_solver_options_t opt;
    ozaki_solver_options_init(&opt);
    opt.nb = 64;
    opt.gpu_min_trailing = 64;
    opt.syrk_leaf = 64;

    const int modes[3] = {OZAKI_CHOL_FULL_GEMM, OZAKI_CHOL_BLOCKED_SYRK, OZAKI_CHOL_GPU_DSYRK};
    const char *mnames[3] = {"FULL_GEMM", "BLOCKED_SYRK", "GPU_DSYRK"};

    for (int mi = 0; mi < 3; mi++) {
        opt.chol_mode = modes[mi];
        const char *mname = mnames[mi];

        /* Case A: A(0, 0) = 0.0 -> info == 1 */
        fill_spd_matrix(N, A_orig, N, 0x6001ULL, 1, NULL);
        A_orig[0] = 0.0;
        memcpy(A_work, A_orig, (size_t)N * (size_t)N * sizeof(double));
        int info = ozaki_metal_dpotrf(ctx, N, A_work, N, &opt, NULL);
        CHECK(info == 1, "%s A(0,0)=0 expected info=1 got %d", mname, info);
        CHECK(check_strict_upper_untouched(N, A_work, A_orig, N), "%s A(0,0)=0 upper untouched", mname);

        /* Case B: A(0, 0) = -3.0 -> info == 1 */
        fill_spd_matrix(N, A_orig, N, 0x6002ULL, 1, NULL);
        A_orig[0] = -3.0;
        memcpy(A_work, A_orig, (size_t)N * (size_t)N * sizeof(double));
        info = ozaki_metal_dpotrf(ctx, N, A_work, N, &opt, NULL);
        CHECK(info == 1, "%s A(0,0)=-3 expected info=1 got %d", mname, info);
        CHECK(check_strict_upper_untouched(N, A_work, A_orig, N), "%s A(0,0)=-3 upper untouched", mname);

        /* Case C: NaN diagonal in panel 0 (j = 17) -> info == 18 */
        fill_spd_matrix(N, A_orig, N, 0x6003ULL, 1, NULL);
        A_orig[17 + 17 * N] = NAN;
        memcpy(A_work, A_orig, (size_t)N * (size_t)N * sizeof(double));
        info = ozaki_metal_dpotrf(ctx, N, A_work, N, &opt, NULL);
        CHECK(info == 18, "%s A(17,17)=NaN expected info=18 got %d", mname, info);
        CHECK(check_strict_upper_untouched(N, A_work, A_orig, N), "%s A(17,17)=NaN upper untouched", mname);

        /* Case D: NaN diagonal in later panel (j = 200, AFTER GPU trailing!) -> info == 201 */
        fill_spd_matrix(N, A_orig, N, 0x6004ULL, 1, NULL);
        A_orig[200 + 200 * N] = NAN;
        memcpy(A_work, A_orig, (size_t)N * (size_t)N * sizeof(double));
        info = ozaki_metal_dpotrf(ctx, N, A_work, N, &opt, NULL);
        CHECK(info == 201, "%s A(200,200)=NaN expected info=201 got %d", mname, info);
        CHECK(check_strict_upper_untouched(N, A_work, A_orig, N), "%s A(200,200)=NaN upper untouched", mname);

        /* Case E: Positive A(200,200) whose Schur complement turns negative -> info == 201 */
        fill_spd_matrix(N, A_orig, N, 0x6005ULL, 1, NULL);
        A_orig[200 + 1 * N] = 0.5;
        A_orig[200 + 200 * N] = 1e-6;
        memcpy(A_work, A_orig, (size_t)N * (size_t)N * sizeof(double));
        info = ozaki_metal_dpotrf(ctx, N, A_work, N, &opt, NULL);
        CHECK(info == 201, "%s Schur non-SPD at 200 expected info=201 got %d", mname, info);
        CHECK(check_strict_upper_untouched(N, A_work, A_orig, N), "%s Schur non-SPD upper untouched", mname);

        /* Case F: -Inf on diagonal (j = 200) -> info == 201 */
        fill_spd_matrix(N, A_orig, N, 0x6006ULL, 1, NULL);
        A_orig[200 + 200 * N] = -INFINITY;
        memcpy(A_work, A_orig, (size_t)N * (size_t)N * sizeof(double));
        info = ozaki_metal_dpotrf(ctx, N, A_work, N, &opt, NULL);
        CHECK(info == 201, "%s A(200,200)=-Inf expected info=201 got %d", mname, info);
        CHECK(check_strict_upper_untouched(N, A_work, A_orig, N), "%s A(200,200)=-Inf upper untouched", mname);
    }

    /* Verify ctx reuse after non-SPD failures */
    run_chol_case(ctx, 128, 128, 32, 1, OZAKI_CHOL_BLOCKED_SYRK, 32,
                  OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                  32, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0x6999ULL,
                  "CHOL ctx reuse after non-SPD");

    free(A_orig);
    free(A_work);
}

/* ============================================================================
 * Group 6: Phase 4 Audit Regressions (NoCopy Guaranteed Span, TRSM Overflow, DF32 Overlap)
 * ============================================================================ */

static void test_group6_audit_regressions(ozaki_metal_ctx_t *ctx) {
    printf("[Group 6] Audit regressions (NoCopy guaranteed span, TRSM overflow info, DF32 overlap)...\n");

    const size_t ps = get_page_size();

    /* 6A. Solver NoCopy guaranteed span:
     * N=2, lda=2*ps/8 (4096 on 16 KiB pages): lda*N*8 = 4*ps is page-multiple,
     * but guaranteed active span ((N-1)*lda + N)*8 = 2*ps + 16 is NOT!
     * Allocate ONLY 3*ps bytes (covers active span 2*ps + 16, strictly < 4*ps)
     * so attempting to wrap lda*N*8 would exceed caller backing memory. */
    {
        const int n = 2;
        const int lda = (int)((2 * ps) / sizeof(double));
        const size_t min_alloc_bytes = 3 * ps;
        void *raw = NULL;
        CHECK(posix_memalign(&raw, ps, min_alloc_bytes) == 0 && raw != NULL,
              "6A posix_memalign(3*ps)");
        if (raw) {
            double *a = (double *)raw;
            const double upper_nan = make_nan_canary(0x6A000013ULL);
            const uint64_t upper_nan_bits = f64_to_bits(upper_nan);

            for (int mode = 0; mode < 3; mode++) {
                memset(a, 0, min_alloc_bytes);
                a[0] = 4.0;
                a[1] = 1.0;
                a[lda] = (mode == 0) ? -13.0 : upper_nan;
                a[lda + 1] = 3.0;

                ozaki_solver_options_t opt;
                ozaki_solver_options_init(&opt);
                opt.nb = 1;
                opt.syrk_leaf = 1;
                opt.gpu_min_trailing = 1;
                opt.chol_mode = (mode == 0) ? OZAKI_CHOL_FULL_GEMM
                              : ((mode == 1) ? OZAKI_CHOL_BLOCKED_SYRK : OZAKI_CHOL_GPU_DSYRK);

                ozaki_solver_profile_t prof;
                int rc = ozaki_metal_dpotrf(ctx, n, a, lda, &opt, &prof);
                CHECK(rc == 0, "6A N=2 lda=%d chol mode=%d rc=%d", lda, mode, rc);
                CHECK(prof.nocopy_active == 0,
                      "6A N=2 lda=%d chol mode=%d expected nocopy_active=0 got %d",
                      lda, mode, prof.nocopy_active);
                if (mode == 0) {
                    CHECK(prof.trailing_gpu_calls == 1,
                          "6A N=2 FULL_GEMM expected trailing_gpu_calls=1 got %d",
                          prof.trailing_gpu_calls);
                    CHECK(a[lda] == -13.0, "6A N=2 FULL_GEMM upper sentinel preserved");
                } else {
                    if (mode == 2) {
                        CHECK(prof.trailing_gpu_calls == 1,
                              "6A N=2 GPU_DSYRK expected trailing_gpu_calls=1 got %d",
                              prof.trailing_gpu_calls);
                    }
                    CHECK(f64_to_bits(a[lda]) == upper_nan_bits,
                          "6A N=2 mode=%d upper NaN canary bit-exact", mode);
                }
                CHECK(fabs(a[0] - 2.0) < 1e-14 && fabs(a[1] - 0.5) < 1e-14 &&
                      fabs(a[lda + 1] - sqrt(2.75)) < 1e-14,
                      "6A N=2 chol mode=%d factor values", mode);
            }

            /* Same minimal-span N=2, lda=2*ps/8 check for LU */
            memset(a, 0, min_alloc_bytes);
            a[0] = 4.0;
            a[1] = 2.0;
            a[lda] = 1.0;
            a[lda + 1] = 5.0;
            int ipiv2[2] = {-1, -1};
            ozaki_solver_options_t lu_opt;
            ozaki_solver_options_init(&lu_opt);
            lu_opt.nb = 1;
            lu_opt.gpu_min_trailing = 1;
            lu_opt.lookahead = 0;
            ozaki_solver_profile_t lu_prof;
            int lrc = ozaki_metal_dgetrf(ctx, n, a, lda, ipiv2, &lu_opt, &lu_prof);
            CHECK(lrc == 0, "6A N=2 lda=%d LU rc=%d", lda, lrc);
            CHECK(lu_prof.nocopy_active == 0,
                  "6A N=2 lda=%d LU expected nocopy_active=0 got %d", lda, lu_prof.nocopy_active);
            CHECK(lu_prof.trailing_gpu_calls == 1,
                  "6A N=2 lda=%d LU expected trailing_gpu_calls=1 got %d",
                  lda, lu_prof.trailing_gpu_calls);
            CHECK(fabs(a[0] - 4.0) < 1e-14 && fabs(a[1] - 0.5) < 1e-14 &&
                  fabs(a[lda] - 1.0) < 1e-14 && fabs(a[lda + 1] - 4.5) < 1e-14,
                  "6A N=2 LU factor values");
            free(raw);
        }

        /* Odd N=193 with page-multiple lda=ps/8: lda*N*8 is page-multiple, but
         * guaranteed active span ((N-1)*lda+N)*8 is odd*8 -> MUST fall back (nocopy=0). */
        const int odd_n = 193;
        const int odd_lda = (int)(ps / sizeof(double));
        if (odd_lda >= odd_n) {
            run_lu_case(ctx, odd_n, odd_lda, 64, 2, 1, OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                        64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0x6A193ULL, 1,
                        "6A LU odd N=193 page-lda falls back to arena");
            run_chol_case(ctx, odd_n, odd_lda, 64, 2, OZAKI_CHOL_BLOCKED_SYRK, 64,
                          OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                          64, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0x6A194ULL,
                          "6A CHOL odd N=193 page-lda falls back to arena");
        }

        /* Page-aligned full-span case (N=128, lda=128 => exact 8*ps on 16K pages)
         * MUST still activate direct NoCopy (nocopy_active == 1). */
        run_lu_case(ctx, 128, 128, 32, 2, 1, OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                    32, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0x6A128ULL, 1,
                    "6A LU N=128 lda=128 full-span NoCopy");
        run_chol_case(ctx, 128, 128, 32, 2, OZAKI_CHOL_BLOCKED_SYRK, 32,
                      OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                      32, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0x6A129ULL,
                      "6A CHOL N=128 lda=128 full-span NoCopy");
    }

    /* 6B. Cholesky intermediate TRSM overflow -> exact LAPACK info == 2 & bit-exact upper triangle */
    {
        const int modes[3] = {OZAKI_CHOL_FULL_GEMM, OZAKI_CHOL_BLOCKED_SYRK, OZAKI_CHOL_GPU_DSYRK};
        const int backends[2] = {OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL};

        for (int mi = 0; mi < 3; mi++) {
            for (int bi = 0; bi < 2; bi++) {
                for (int upper_kind = 0; upper_kind < 2; upper_kind++) {
                    double a[9] = {
                        ldexp(1.0, -1000), ldexp(1.0, 700), 0.0,
                        (upper_kind == 0) ? -11.0 : make_nan_canary(0x6B000001ULL), 1.0, 0.0,
                        (upper_kind == 0) ? -12.0 : make_nan_canary(0x6B000002ULL),
                        (upper_kind == 0) ? -13.0 : make_nan_canary(0x6B000003ULL), 1.0
                    };
                    double a_orig[9];
                    memcpy(a_orig, a, sizeof(a));

                    ozaki_solver_options_t opt;
                    ozaki_solver_options_init(&opt);
                    opt.nb = 1;
                    opt.syrk_leaf = 1;
                    opt.gpu_min_trailing = 1;
                    opt.chol_mode = modes[mi];
                    opt.trailing_backend = backends[bi];

                    int info = ozaki_metal_dpotrf(ctx, 3, a, 3, &opt, NULL);
                    CHECK(info == 2,
                          "6B chol TRSM overflow mode=%d backend=%d upper=%d expected info=2 got %d",
                          modes[mi], backends[bi], upper_kind, info);
                    CHECK(check_strict_upper_untouched(3, a, a_orig, 3),
                          "6B chol TRSM overflow mode=%d backend=%d upper=%d upper bit-exact",
                          modes[mi], backends[bi], upper_kind);
                }
            }
        }

        /* Multi-step Cholesky TRSM overflow on a later row (N=6, nb=1, syrk_leaf=1, gpu_min=1):
         * A(0,0)=2^-1000, A(4,0)=2^700 => L21[3]=+Inf while columns 1..3 remain SPD!
         * Must propagate through k=1,2,3 and return exact info == 5 in ALL 3 modes. */
        for (int mi = 0; mi < 3; mi++) {
            double a6[36];
            double a6_orig[36];
            memset(a6, 0, sizeof(a6));
            for (int j = 0; j < 6; j++) {
                a6[j + j * 6] = 4.0;
                for (int i = 0; i < j; i++) {
                    a6[i + j * 6] = make_nan_canary(0x6B600000ULL + (uint64_t)j * 16ULL + (uint64_t)i);
                }
            }
            a6[0 + 0 * 6] = ldexp(1.0, -1000);
            a6[4 + 0 * 6] = ldexp(1.0, 700);
            memcpy(a6_orig, a6, sizeof(a6));

            ozaki_solver_options_t opt;
            ozaki_solver_options_init(&opt);
            opt.nb = 1;
            opt.syrk_leaf = 1;
            opt.gpu_min_trailing = 1;
            opt.chol_mode = modes[mi];
            opt.trailing_backend = OZAKI_BACKEND_METAL;

            int info = ozaki_metal_dpotrf(ctx, 6, a6, 6, &opt, NULL);
            CHECK(info == 5,
                  "6B delayed chol TRSM overflow N=6 mode=%d expected info=5 got %d",
                  modes[mi], info);
            CHECK(check_strict_upper_untouched(6, a6, a6_orig, 6),
                  "6B delayed chol TRSM overflow N=6 mode=%d upper NaN bit-exact", modes[mi]);
        }

        /* Explicit OpenBLAS panel backend Cholesky TRSM overflow (info==2 & delayed info==5,
         * strict upper triangle preserved bit-for-bit across all 3 chol modes). */
        if (ozaki_cpu_openblas_has_lapack()) {
            const int ob_trailings[2] = {OZAKI_BACKEND_OPENBLAS, OZAKI_BACKEND_METAL};
            for (int mi = 0; mi < 3; mi++) {
                for (int bi = 0; bi < 2; bi++) {
                    for (int upper_kind = 0; upper_kind < 2; upper_kind++) {
                        double a[9] = {
                            ldexp(1.0, -1000), ldexp(1.0, 700), 0.0,
                            (upper_kind == 0) ? -11.0 : make_nan_canary(0x6B100001ULL), 1.0, 0.0,
                            (upper_kind == 0) ? -12.0 : make_nan_canary(0x6B100002ULL),
                            (upper_kind == 0) ? -13.0 : make_nan_canary(0x6B100003ULL), 1.0
                        };
                        double a_orig[9];
                        memcpy(a_orig, a, sizeof(a));

                        ozaki_solver_options_t opt;
                        ozaki_solver_options_init(&opt);
                        opt.nb = 1;
                        opt.syrk_leaf = 1;
                        opt.gpu_min_trailing = 1;
                        opt.chol_mode = modes[mi];
                        opt.panel_backend = OZAKI_BACKEND_OPENBLAS;
                        opt.trailing_backend = ob_trailings[bi];

                        ozaki_solver_profile_t prof_ob;
                        int info = ozaki_metal_dpotrf(ctx, 3, a, 3, &opt, &prof_ob);
                        CHECK(info == 2,
                              "6B OpenBLAS chol TRSM overflow mode=%d trailing=%d upper=%d expected info=2 got %d",
                              modes[mi], ob_trailings[bi], upper_kind, info);
                        CHECK(prof_ob.actual_panel_backend == OZAKI_BACKEND_OPENBLAS,
                              "6B OpenBLAS chol TRSM overflow actual_panel_backend=%d",
                              prof_ob.actual_panel_backend);
                        CHECK(check_strict_upper_untouched(3, a, a_orig, 3),
                              "6B OpenBLAS chol TRSM overflow mode=%d trailing=%d upper=%d upper bit-exact",
                              modes[mi], ob_trailings[bi], upper_kind);
                    }
                }

                double a6[36], a6_orig[36];
                memset(a6, 0, sizeof(a6));
                for (int j = 0; j < 6; j++) {
                    a6[j + j * 6] = 4.0;
                    for (int i = 0; i < j; i++) {
                        a6[i + j * 6] = make_nan_canary(0x6B700000ULL + (uint64_t)j * 16ULL + (uint64_t)i);
                    }
                }
                a6[0 + 0 * 6] = ldexp(1.0, -1000);
                a6[4 + 0 * 6] = ldexp(1.0, 700);
                memcpy(a6_orig, a6, sizeof(a6));

                ozaki_solver_options_t opt;
                ozaki_solver_options_init(&opt);
                opt.nb = 1;
                opt.syrk_leaf = 1;
                opt.gpu_min_trailing = 1;
                opt.chol_mode = modes[mi];
                opt.panel_backend = OZAKI_BACKEND_OPENBLAS;
                opt.trailing_backend = OZAKI_BACKEND_METAL;

                int info = ozaki_metal_dpotrf(ctx, 6, a6, 6, &opt, NULL);
                CHECK(info == 5,
                      "6B OpenBLAS delayed chol TRSM overflow N=6 mode=%d expected info=5 got %d",
                      modes[mi], info);
                CHECK(check_strict_upper_untouched(6, a6, a6_orig, 6),
                      "6B OpenBLAS delayed chol TRSM overflow N=6 mode=%d upper NaN bit-exact",
                      modes[mi]);
            }
        }

        /* LU intermediate TRSM overflow from finite input:
         * N=6, nb=2, gpu_min_trailing=1; L11 = [[1, 0], [-1, 1]], A12 = [[1e308, ...], [1e308, ...]]
         * => TRSM produces U12(1, *) = 1e308 - (-1)*1e308 = +Inf.
         * Must fall back cleanly to CPU trailing and return info >= 0 (never -1!). */
        for (int la = 0; la <= 1; la++) {
            double a_lu[36];
            memset(a_lu, 0, sizeof(a_lu));
            for (int i = 0; i < 6; i++) a_lu[i + i * 6] = 1.0;
            a_lu[1 + 0 * 6] = -1.0;
            for (int j = 2; j < 6; j++) {
                a_lu[0 + j * 6] = 1e308;
                a_lu[1 + j * 6] = 1e308;
            }
            double a_lu_cpu[36];
            memcpy(a_lu_cpu, a_lu, sizeof(a_lu));
            int ip_mtl[6] = {0}, ip_cpu[6] = {0};

            ozaki_solver_options_t opt_mtl, opt_cpu;
            ozaki_solver_options_init(&opt_mtl);
            opt_mtl.nb = 2;
            opt_mtl.gpu_min_trailing = 1;
            opt_mtl.lookahead = la;
            opt_mtl.trailing_backend = OZAKI_BACKEND_METAL;

            opt_cpu = opt_mtl;
            opt_cpu.trailing_backend = OZAKI_BACKEND_CPU_NEON;

            int info_mtl = ozaki_metal_dgetrf(ctx, 6, a_lu, 6, ip_mtl, &opt_mtl, NULL);
            int info_cpu = ozaki_metal_dgetrf(NULL, 6, a_lu_cpu, 6, ip_cpu, &opt_cpu, NULL);
            CHECK(info_mtl >= 0 && info_mtl == info_cpu,
                  "6B LU TRSM overflow la=%d metal info=%d cpu info=%d", la, info_mtl, info_cpu);
        }
    }

    /* 6C. DF32 synchronous async-submit path MUST report lookahead_overlap_ms == 0.0 */
    {
        /* Exact N=6 Cholesky BLOCKED_SYRK DF32 synchronous-submit reproducer */
        double a6[36];
        memset(a6, 0, sizeof(a6));
        for (int j = 0; j < 6; j++) {
            a6[j + j * 6] = 4.0;
            for (int i = j + 1; i < 6; i++) a6[i + j * 6] = 0.25;
        }
        ozaki_solver_options_t opt6;
        ozaki_solver_options_init(&opt6);
        opt6.nb = 1;
        opt6.syrk_leaf = 1;
        opt6.gpu_min_trailing = 1;
        opt6.chol_mode = OZAKI_CHOL_BLOCKED_SYRK;
        opt6.crt_mode = OZAKI_CRT_DF32;
        ozaki_solver_profile_t prof6;
        int rc6 = ozaki_metal_dpotrf(ctx, 6, a6, 6, &opt6, &prof6);
        CHECK(rc6 == 0, "6C CHOL N=6 DF32 rc=%d", rc6);
        CHECK(prof6.trailing_gpu_calls > 0,
              "6C CHOL N=6 DF32 expected trailing_gpu_calls>0 got %d", prof6.trailing_gpu_calls);
        CHECK(prof6.lookahead_overlap_ms == 0.0,
              "6C CHOL N=6 DF32 expected lookahead_overlap_ms==0.0 got %.6f",
              prof6.lookahead_overlap_ms);

        /* N=256 Cholesky BLOCKED_SYRK & Lookahead LU with DF32 -> overlap MUST be 0.0 */
        const int n256 = 256;
        size_t bytes256 = 0;
        double *A_spd = alloc_page_aligned_f64((size_t)n256 * (size_t)n256, &bytes256);
        double *A_lu  = alloc_page_aligned_f64((size_t)n256 * (size_t)n256, &bytes256);
        int *ip256 = (int *)malloc((size_t)n256 * sizeof(int));
        CHECK(A_spd && A_lu && ip256, "6C DF32 N=256 alloc");
        if (A_spd && A_lu && ip256) {
            fill_spd_matrix(n256, A_spd, n256, 0x6C01ULL, 1, NULL);
            fill_lu_matrix(n256, A_lu, n256, 0x6C02ULL, 0);

            ozaki_solver_options_t opt_c;
            ozaki_solver_options_init(&opt_c);
            opt_c.nb = 64;
            opt_c.syrk_leaf = 64;
            opt_c.gpu_min_trailing = 64;
            opt_c.chol_mode = OZAKI_CHOL_BLOCKED_SYRK;
            opt_c.crt_mode = OZAKI_CRT_DF32;
            ozaki_solver_profile_t prof_c;
            int rc_c = ozaki_metal_dpotrf(ctx, n256, A_spd, n256, &opt_c, &prof_c);
            CHECK(rc_c == 0, "6C CHOL N=256 DF32 rc=%d", rc_c);
            CHECK(prof_c.trailing_gpu_calls > 0, "6C CHOL N=256 DF32 gpu_calls=%d",
                  prof_c.trailing_gpu_calls);
            CHECK(prof_c.lookahead_overlap_ms == 0.0,
                  "6C CHOL N=256 DF32 expected overlap==0.0 got %.6f", prof_c.lookahead_overlap_ms);

            ozaki_solver_options_t opt_l;
            ozaki_solver_options_init(&opt_l);
            opt_l.nb = 64;
            opt_l.gpu_min_trailing = 64;
            opt_l.lookahead = 1;
            opt_l.crt_mode = OZAKI_CRT_DF32;
            ozaki_solver_profile_t prof_l;
            int rc_l = ozaki_metal_dgetrf(ctx, n256, A_lu, n256, ip256, &opt_l, &prof_l);
            CHECK(rc_l == 0, "6C LU N=256 DF32 rc=%d", rc_l);
            CHECK(prof_l.trailing_gpu_calls > 0, "6C LU N=256 DF32 gpu_calls=%d",
                  prof_l.trailing_gpu_calls);
            CHECK(prof_l.lookahead_overlap_ms == 0.0,
                  "6C LU N=256 DF32 expected overlap==0.0 got %.6f", prof_l.lookahead_overlap_ms);
        }
        free(A_spd);
        free(A_lu);
        free(ip256);
    }

    /* Confirm context remains healthy & reusable after all regression scenarios */
    run_chol_case(ctx, 128, 128, 32, 1, OZAKI_CHOL_GPU_DSYRK, 0,
                  OZAKI_BACKEND_CPU_NEON, OZAKI_BACKEND_METAL,
                  32, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0, 1, 0x6FFFULL,
                  "6D ctx reuse after audit regressions");
}

/* ============================================================================
 * Group 7: Phase 5 Solver AUTO Thresholds (Chip-Aware Trailing Dispatch)
 * ============================================================================ */

static void test_group7_solver_auto_thresholds(ozaki_metal_ctx_t *ctx) {
    printf("[Group 7] Phase 5 solver AUTO trailing thresholds & chip-aware dispatch...\n");

    const int N = 256;
    double *A_lu  = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
    double *A_lu0 = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
    double *A_sp  = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
    double *A_sp0 = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
    double *A_sym = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
    double *B0    = (double *)malloc((size_t)N * 2 * sizeof(double));
    double *X     = (double *)malloc((size_t)N * 2 * sizeof(double));
    int *ipiv     = (int *)malloc((size_t)N * sizeof(int));

    fill_lu_matrix(N, A_lu0, N, 0x7001ULL, 1);
    fill_spd_matrix(N, A_sp0, N, 0x7002ULL, 1, A_sym);
    fill_rhs(N, 2, B0, N, 0x7003ULL);

    /* N=256 is strictly below Apple10 AUTO LU (1536) and Chol (2048) thresholds and
     * pre-Apple10 always routes AUTO to CPU panel_backend. Verify both ctx != NULL and ctx == NULL! */
    for (int use_ctx = 0; use_ctx <= 1; use_ctx++) {
        ozaki_metal_ctx_t *c_arg = use_ctx ? ctx : NULL;

        ozaki_solver_options_t opt;
        ozaki_solver_options_init(&opt);
        opt.nb = 64;
        opt.trailing_backend = OZAKI_BACKEND_AUTO;
        opt.gpu_min_trailing = 64;

        memcpy(A_lu, A_lu0, (size_t)N * (size_t)N * sizeof(double));
        memcpy(X, B0, (size_t)N * 2 * sizeof(double));
        ozaki_solver_profile_t prof;
        int info = ozaki_metal_dgetrf(c_arg, N, A_lu, N, ipiv, &opt, &prof);
        CHECK(info == 0, "G7 LU AUTO use_ctx=%d info=%d", use_ctx, info);
        CHECK(prof.trailing_gpu_calls == 0 &&
              prof.actual_trailing_backend == prof.actual_panel_backend &&
              prof.actual_panel_backend != 0,
              "G7 LU AUTO small N=256 routes to CPU panel backend (use_ctx=%d gpu=%d trail=%d panel=%d)",
              use_ctx, prof.trailing_gpu_calls, prof.actual_trailing_backend, prof.actual_panel_backend);
        CHECK(ozaki_dgetrs(N, 2, A_lu, N, ipiv, X, N) == 0, "G7 LU AUTO dgetrs");
        CHECK(compute_hpl_backward_error(N, 2, A_lu0, N, X, N, B0, N) <= 16.0, "G7 LU AUTO HPL");

        const int chol_modes[3] = {OZAKI_CHOL_FULL_GEMM, OZAKI_CHOL_BLOCKED_SYRK, OZAKI_CHOL_GPU_DSYRK};
        for (int mi = 0; mi < 3; mi++) {
            opt.chol_mode = chol_modes[mi];
            memcpy(A_sp, A_sp0, (size_t)N * (size_t)N * sizeof(double));
            memcpy(X, B0, (size_t)N * 2 * sizeof(double));
            info = ozaki_metal_dpotrf(c_arg, N, A_sp, N, &opt, &prof);
            CHECK(info == 0, "G7 CHOL AUTO use_ctx=%d mode=%d info=%d", use_ctx, chol_modes[mi], info);
            CHECK(prof.trailing_gpu_calls == 0 &&
                  prof.actual_trailing_backend == prof.actual_panel_backend,
                  "G7 CHOL AUTO small N=256 routes to CPU (use_ctx=%d mode=%d gpu=%d trail=%d panel=%d)",
                  use_ctx, chol_modes[mi], prof.trailing_gpu_calls,
                  prof.actual_trailing_backend, prof.actual_panel_backend);
            CHECK(check_strict_upper_untouched(N, A_sp, A_sp0, N),
                  "G7 CHOL AUTO mode=%d upper NaN untouched", chol_modes[mi]);
            CHECK(ozaki_dpotrs(N, 2, A_sp, N, X, N) == 0, "G7 CHOL AUTO dpotrs");
            CHECK(compute_hpl_backward_error(N, 2, A_sym, N, X, N, B0, N) <= 16.0, "G7 CHOL AUTO HPL");
        }
    }

    /* Explicit OZAKI_BACKEND_METAL with explicit gpu_min_trailing=64 STILL forces GPU! */
    {
        ozaki_solver_options_t opt;
        ozaki_solver_options_init(&opt);
        opt.nb = 64;
        opt.trailing_backend = OZAKI_BACKEND_METAL;
        opt.chol_mode = OZAKI_CHOL_GPU_DSYRK;
        opt.gpu_min_trailing = 64;
        ozaki_solver_profile_t prof;

        memcpy(A_lu, A_lu0, (size_t)N * (size_t)N * sizeof(double));
        CHECK(ozaki_metal_dgetrf(ctx, N, A_lu, N, ipiv, &opt, &prof) == 0 && prof.trailing_gpu_calls > 0,
              "G7 LU explicit METAL forces GPU (gpu_calls=%d)", prof.trailing_gpu_calls);

        memcpy(A_sp, A_sp0, (size_t)N * (size_t)N * sizeof(double));
        CHECK(ozaki_metal_dpotrf(ctx, N, A_sp, N, &opt, &prof) == 0 && prof.trailing_gpu_calls > 0,
              "G7 CHOL GPU_DSYRK explicit METAL forces GPU (gpu_calls=%d)", prof.trailing_gpu_calls);
        CHECK(check_strict_upper_untouched(N, A_sp, A_sp0, N), "G7 CHOL explicit METAL upper NaN untouched");
    }

    /* [P1-3] Live monotonicity & explicit METAL contract on ALL chips (incl. Apple10):
     * Explicit OZAKI_BACKEND_METAL MUST honor gpu_min_trailing directly and monotonically
     * (trailing dims for N=256, nb=64 are 192, 128, 64 -> expected calls: 3, 3, 3, 2, 1, 1, 0). */
    {
        const int gmts[7]     = {0, 1, 64, 128, 129, 192, 193};
        const int exp_calls[7] = {3, 3,  3,   2,   1,   1,   0};
        int prev_lu_calls = 999;
        int prev_ch_calls = 999;
        for (int gi = 0; gi < 7; gi++) {
            ozaki_solver_options_t opt;
            ozaki_solver_options_init(&opt);
            opt.nb = 64;
            opt.trailing_backend = OZAKI_BACKEND_METAL;
            opt.lookahead = 0;
            opt.chol_mode = OZAKI_CHOL_GPU_DSYRK;
            opt.gpu_min_trailing = gmts[gi];
            ozaki_solver_profile_t prof_lu, prof_ch;

            memcpy(A_lu, A_lu0, (size_t)N * (size_t)N * sizeof(double));
            CHECK(ozaki_metal_dgetrf(ctx, N, A_lu, N, ipiv, &opt, &prof_lu) == 0 &&
                  prof_lu.trailing_gpu_calls == exp_calls[gi] &&
                  prof_lu.trailing_gpu_calls <= prev_lu_calls,
                  "G7 P1-3 LU explicit METAL gmt=%d expected gpu_calls=%d got %d",
                  gmts[gi], exp_calls[gi], prof_lu.trailing_gpu_calls);
            prev_lu_calls = prof_lu.trailing_gpu_calls;

            memcpy(A_sp, A_sp0, (size_t)N * (size_t)N * sizeof(double));
            CHECK(ozaki_metal_dpotrf(ctx, N, A_sp, N, &opt, &prof_ch) == 0 &&
                  prof_ch.trailing_gpu_calls == exp_calls[gi] &&
                  prof_ch.trailing_gpu_calls <= prev_ch_calls,
                  "G7 P1-3 CHOL explicit METAL gmt=%d expected gpu_calls=%d got %d",
                  gmts[gi], exp_calls[gi], prof_ch.trailing_gpu_calls);
            prev_ch_calls = prof_ch.trailing_gpu_calls;
        }
    }

    /* [P1-3] Direct Apple10 vs pre-Apple10 policy & monotonicity test (covers Apple10 even on M2). */
    {
        /* 1. Explicit METAL on Apple10: NO hidden FLOP floor; strictly monotonic across 0..256. */
        ozaki_solver_options_t mopt;
        ozaki_solver_options_init(&mopt);
        mopt.trailing_backend = OZAKI_BACKEND_METAL;

        /* opts == NULL defaults to METAL + gpu_min_trailing=128 -> routes 192x192x64 to GPU */
        CHECK(ozaki_solver_trailing_uses_gpu_for_test(1, 256, 0, NULL, 192, 192, 64, 0) == 1,
              "G7 Apple10 NULL opts (default METAL) must route 192x192x64 to GPU");
        CHECK(ozaki_solver_trailing_uses_gpu_for_test(1, 256, 0, NULL, 127, 192, 64, 0) == 0,
              "G7 Apple10 NULL opts (default METAL) keeps 127<128 on CPU");

        int prev = 1;
        for (int g = 0; g <= 256; g++) {
            mopt.gpu_min_trailing = g;
            int got = ozaki_solver_trailing_uses_gpu_for_test(1, 256, 0, &mopt, 192, 192, 64, 0);
            int expect = (g <= 192) ? 1 : 0;
            CHECK(got == expect && got <= prev,
                  "G7 Apple10 explicit METAL monotonic gmt=%d got=%d exp=%d", g, got, expect);
            prev = got;
        }
        /* gpu_min_trailing=0 forces GPU even on tiny 16x16x16 tail */
        mopt.gpu_min_trailing = 0;
        CHECK(ozaki_solver_trailing_uses_gpu_for_test(1, 65, 0, &mopt, 16, 16, 16, 0) == 1,
              "G7 Apple10 explicit METAL gmt=0 forces GPU on 16x16x16");
        CHECK(ozaki_solver_trailing_uses_gpu_for_test(1, 131, 1, &mopt, 16, 16, 16, 1) == 1,
              "G7 Apple10 explicit METAL CHOL gmt=0 forces GPU on 16x16x16");

        /* 2. AUTO on Apple10: FLOP floor applies ONLY when trailing_was_auto && default gmt (128),
         *    NEVER when gmt == 0 or explicit non-default gmt. */
        ozaki_solver_options_t aopt;
        ozaki_solver_options_init(&aopt);
        aopt.trailing_backend = OZAKI_BACKEND_AUTO;

        /* Below chip matrix threshold -> CPU */
        CHECK(ozaki_solver_trailing_uses_gpu_for_test(1, 1024, 0, &aopt, 768, 768, 256, 0) == 0,
              "G7 Apple10 AUTO LU N=1024 < 1536 stays on CPU");
        CHECK(ozaki_solver_trailing_uses_gpu_for_test(1, 1536, 1, &aopt, 1280, 1280, 256, 1) == 0,
              "G7 Apple10 AUTO CHOL N=1536 < 2048 stays on CPU");

        /* Above matrix threshold with default gmt=128 -> FLOP floor 2*512^3 applies */
        aopt.gpu_min_trailing = 128;
        CHECK(ozaki_solver_trailing_uses_gpu_for_test(1, 2048, 0, &aopt, 256, 256, 256, 0) == 0,
              "G7 Apple10 AUTO LU default gmt=128 keeps 2*256^3 tail on CPU");
        CHECK(ozaki_solver_trailing_uses_gpu_for_test(1, 2048, 0, &aopt, 1024, 1024, 256, 0) == 1,
              "G7 Apple10 AUTO LU default gmt=128 sends 2*1024^2*256 tail to GPU");
        CHECK(ozaki_solver_trailing_uses_gpu_for_test(1, 2048, 1, &aopt, 512, 512, 256, 1) == 0,
              "G7 Apple10 AUTO CHOL default gmt=128 keeps half-syrk 512^2*256 tail on CPU");
        CHECK(ozaki_solver_trailing_uses_gpu_for_test(1, 2048, 1, &aopt, 1024, 1024, 256, 1) == 1,
              "G7 Apple10 AUTO CHOL default gmt=128 sends half-syrk 1024^2*256 tail to GPU");

        /* Above matrix threshold with gmt=0 -> NEVER blocked by Apple10 FLOP floor! */
        aopt.gpu_min_trailing = 0;
        CHECK(ozaki_solver_trailing_uses_gpu_for_test(1, 2048, 0, &aopt, 64, 64, 64, 0) == 1,
              "G7 Apple10 AUTO LU gmt=0 bypasses FLOP floor");
        CHECK(ozaki_solver_trailing_uses_gpu_for_test(1, 2048, 1, &aopt, 64, 64, 64, 1) == 1,
              "G7 Apple10 AUTO CHOL gmt=0 bypasses FLOP floor");

        /* Explicit non-default gmt=64 under AUTO -> honors 64 directly */
        aopt.gpu_min_trailing = 64;
        CHECK(ozaki_solver_trailing_uses_gpu_for_test(1, 2048, 0, &aopt, 64, 64, 64, 0) == 1,
              "G7 Apple10 AUTO LU gmt=64 sends 64x64x64 to GPU");
        CHECK(ozaki_solver_trailing_uses_gpu_for_test(1, 2048, 0, &aopt, 63, 64, 64, 0) == 0,
              "G7 Apple10 AUTO LU gmt=64 keeps 63x64x64 on CPU");

        /* Strict non-increasing monotonicity sweep on Apple10 AUTO across boundary 127/128/129..512 */
        const int gmts[] = {0, 1, 64, 127, 128, 129, 256, 512};
        const int n_gmts = (int)(sizeof(gmts) / sizeof(gmts[0]));
        const struct {
            int is_chol;
            int m, n, k, is_syrk;
            const char *label;
        } auto_cases[] = {
            {0,  256,  256, 256, 0, "LU 256x256x256"},
            {0,  512,  512, 256, 0, "LU 512x512x256"},
            {0, 1024, 1024, 256, 0, "LU 1024x1024x256"},
            {1,  768,  768, 256, 1, "CHOL 768x768x256"},
            {1, 1024, 1024, 256, 1, "CHOL 1024x1024x256"},
        };
        for (int ci = 0; ci < (int)(sizeof(auto_cases) / sizeof(auto_cases[0])); ci++) {
            int prev_auto = 1;
            for (int gi = 0; gi < n_gmts; gi++) {
                aopt.gpu_min_trailing = gmts[gi];
                int got = ozaki_solver_trailing_uses_gpu_for_test(
                    1, 2048, auto_cases[ci].is_chol, &aopt,
                    auto_cases[ci].m, auto_cases[ci].n, auto_cases[ci].k, auto_cases[ci].is_syrk);
                CHECK(got <= prev_auto,
                      "G7 Apple10 AUTO monotonic %s gmt=%d got=%d prev=%d",
                      auto_cases[ci].label, gmts[gi], got, prev_auto);
                prev_auto = got;
            }
        }

        /* Pre-Apple10 AUTO always stays on CPU even at N=4096 */
        aopt.gpu_min_trailing = 0;
        CHECK(ozaki_solver_trailing_uses_gpu_for_test(0, 4096, 0, &aopt, 2048, 2048, 256, 0) == 0,
              "G7 pre-Apple10 AUTO stays on CPU");
    }

    free(A_lu); free(A_lu0); free(A_sp); free(A_sp0); free(A_sym);
    free(B0); free(X); free(ipiv);
}

/* ============================================================================
 * Group 8: Phase 5 Real-DGEMM prepare_b (Bit-Exact Parity & Reuse)
 * ============================================================================ */

static void test_group8_prepare_b_dgemm(ozaki_metal_ctx_t *ctx) {
    printf("[Group 8] Phase 5 real-DGEMM prepare_b (all 8 layouts, bit-exact parity, reuse after free)...\n");

    const int M = 73, N = 67, K = 95;
    const ozaki_order_t orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
    const ozaki_transpose_t trans[2] = {OZAKI_NO_TRANS, OZAKI_TRANS};
    const int s_vals[2] = {14, 16};

    /* 1. All 8 (order, trans_a, trans_b) layouts x s={14,16} x general alpha/beta:
     *    BIT-EXACT parity vs uncached ozaki_metal_dgemm_blas, even AFTER freeing original B! */
    for (int oi = 0; oi < 2; oi++) {
        for (int tbi = 0; tbi < 2; tbi++) {
            const ozaki_order_t order = orders[oi];
            const ozaki_transpose_t trans_b = trans[tbi];
            const int b_outer = ((order == OZAKI_ROW_MAJOR) == (trans_b == OZAKI_NO_TRANS)) ? K : N;
            const int b_inner = ((order == OZAKI_ROW_MAJOR) == (trans_b == OZAKI_NO_TRANS)) ? N : K;
            const int ldb = b_inner + 7;
            const size_t b_elems = (size_t)b_outer * (size_t)ldb;

            double *B_ref = (double *)malloc(b_elems * sizeof(double));
            double *B_tmp = (double *)malloc(b_elems * sizeof(double));
            g_rng = 0x80000001ULL + (uint64_t)(oi * 10 + tbi);
            for (size_t i = 0; i < b_elems; i++) B_ref[i] = rand_uniform(-1.5, 1.5);
            memcpy(B_tmp, B_ref, b_elems * sizeof(double));

            for (int si = 0; si < 2; si++) {
                ozaki_metal_gemm_options_t opt;
                ozaki_metal_gemm_options_init(&opt);
                opt.s = s_vals[si];
                opt.backend = OZAKI_BACKEND_METAL;

                ozaki_metal_prepared_b_t *pb = NULL;
                int rc = ozaki_metal_prepare_b_dgemm(ctx, order, trans_b, K, N, B_tmp, ldb, &opt, &pb);
                CHECK(rc == 0 && pb != NULL, "G8 prepare_b ord=%d tb=%d s=%d rc=%d", oi, tbi, s_vals[si], rc);
                if (rc != 0 || !pb) continue;

                /* Poison B_tmp immediately to prove prepared_b never reads caller's B again */
                for (size_t i = 0; i < b_elems; i++) B_tmp[i] = NAN;

                for (int tai = 0; tai < 2; tai++) {
                    const ozaki_transpose_t trans_a = trans[tai];
                    const int a_outer = ((order == OZAKI_ROW_MAJOR) == (trans_a == OZAKI_NO_TRANS)) ? M : K;
                    const int a_inner = ((order == OZAKI_ROW_MAJOR) == (trans_a == OZAKI_NO_TRANS)) ? K : M;
                    const int lda = a_inner + 5;
                    const int c_outer = (order == OZAKI_ROW_MAJOR) ? M : N;
                    const int c_inner = (order == OZAKI_ROW_MAJOR) ? N : M;
                    const int ldc = c_inner + 9;
                    const size_t a_elems = (size_t)a_outer * (size_t)lda;
                    const size_t c_elems = (size_t)c_outer * (size_t)ldc;

                    double *A1 = (double *)malloc(a_elems * sizeof(double));
                    double *A2 = (double *)malloc(a_elems * sizeof(double));
                    double *C_ref = (double *)malloc(c_elems * sizeof(double));
                    double *C_pb  = (double *)malloc(c_elems * sizeof(double));
                    double *C_init = (double *)malloc(c_elems * sizeof(double));

                    for (size_t i = 0; i < a_elems; i++) {
                        A1[i] = rand_uniform(-2.0, 2.0);
                        A2[i] = rand_uniform(-2.0, 2.0);
                    }
                    for (size_t i = 0; i < c_elems; i++) C_init[i] = rand_uniform(-1.0, 1.0);

                    /* Call 1: alpha=1, beta=0 */
                    memcpy(C_ref, C_init, c_elems * sizeof(double));
                    memcpy(C_pb,  C_init, c_elems * sizeof(double));
                    ozaki_metal_gemm_info_t info_pb;
                    CHECK(ozaki_metal_dgemm_blas(ctx, order, trans_a, trans_b, M, N, K,
                                                 1.0, A1, lda, B_ref, ldb, 0.0, C_ref, ldc, &opt, NULL) == 0,
                          "G8 ref call1");
                    CHECK(ozaki_metal_dgemm_prepared_b(ctx, order, trans_a, M, N, K,
                                                       1.0, A1, lda, pb, 0.0, C_pb, ldc, &opt, &info_pb) == 0,
                          "G8 pb call1");
                    CHECK(info_pb.actual_backend == OZAKI_BACKEND_METAL &&
                          info_pb.actual_s == s_vals[si] && info_pb.packed_b == 0,
                          "G8 pb call1 info (be=%d s=%d pb=%d)",
                          info_pb.actual_backend, info_pb.actual_s, info_pb.packed_b);
                    CHECK(memcmp(C_ref, C_pb, c_elems * sizeof(double)) == 0,
                          "G8 pb call1 BIT-EXACT ord=%d ta=%d tb=%d s=%d", oi, tai, tbi, s_vals[si]);

                    /* Call 2 (reusing same pb with different A2, general alpha & beta): */
                    memcpy(C_ref, C_init, c_elems * sizeof(double));
                    memcpy(C_pb,  C_init, c_elems * sizeof(double));
                    CHECK(ozaki_metal_dgemm_blas(ctx, order, trans_a, trans_b, M, N, K,
                                                 -0.37, A2, lda, B_ref, ldb, 1.25, C_ref, ldc, &opt, NULL) == 0,
                          "G8 ref call2");
                    CHECK(ozaki_metal_dgemm_prepared_b(ctx, order, trans_a, M, N, K,
                                                       -0.37, A2, lda, pb, 1.25, C_pb, ldc, &opt, &info_pb) == 0,
                          "G8 pb call2");
                    CHECK(memcmp(C_ref, C_pb, c_elems * sizeof(double)) == 0,
                          "G8 pb call2 BIT-EXACT ord=%d ta=%d tb=%d s=%d", oi, tai, tbi, s_vals[si]);

                    free(A1); free(A2); free(C_ref); free(C_pb); free(C_init);
                }

                /* Restore B_tmp for next s iteration */
                memcpy(B_tmp, B_ref, b_elems * sizeof(double));
                ozaki_metal_prepared_b_destroy(pb);
            }
            free(B_ref);
            free(B_tmp);
        }
    }

    /* 2. Fused-A path (even stride RowMajor NoTrans A), multi-panel, MOD128, DF32, CPU fallback,
     *    and strict error/overlap/non-finite handling */
    {
        const int M2 = 64, N2 = 64, K2 = 64;
        double *A = (double *)malloc((size_t)M2 * (size_t)K2 * sizeof(double));
        double *B = (double *)malloc((size_t)K2 * (size_t)N2 * sizeof(double));
        double *C_ref = (double *)malloc((size_t)M2 * (size_t)N2 * sizeof(double));
        double *C_pb  = (double *)malloc((size_t)M2 * (size_t)N2 * sizeof(double));
        double *C_bak = (double *)malloc((size_t)M2 * (size_t)N2 * sizeof(double));
        g_rng = 0x81234567ULL;
        for (int i = 0; i < M2 * K2; i++) A[i] = rand_uniform(-1.0, 1.0);
        for (int i = 0; i < K2 * N2; i++) B[i] = rand_uniform(-1.0, 1.0);
        for (int i = 0; i < M2 * N2; i++) C_bak[i] = rand_uniform(-1.0, 1.0);

        ozaki_metal_gemm_options_t opt;
        ozaki_metal_gemm_options_init(&opt);
        opt.s = 16;
        opt.backend = OZAKI_BACKEND_METAL;

        /* ACCU rejected in prepare_b */
        ozaki_metal_gemm_options_t bad_opt = opt;
        bad_opt.scale_mode = OZAKI_SCALE_ACCU;
        ozaki_metal_prepared_b_t *bad_pb = (ozaki_metal_prepared_b_t *)0x1;
        CHECK(ozaki_metal_prepare_b_dgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, K2, N2, B, N2, &bad_opt, &bad_pb) == -1 &&
              bad_pb == NULL, "G8 prepare_b rejects ACCU");

        /* Non-finite B rejected in prepare_b */
        double saved_b = B[17];
        B[17] = NAN;
        CHECK(ozaki_metal_prepare_b_dgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, K2, N2, B, N2, &opt, &bad_pb) == -1 &&
              bad_pb == NULL, "G8 prepare_b rejects NaN B");
        B[17] = saved_b;

        ozaki_metal_prepared_b_t *pb = NULL;
        CHECK(ozaki_metal_prepare_b_dgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, K2, N2, B, N2, &opt, &pb) == 0 && pb != NULL,
              "G8 prepare_b 64x64 s=16");

        /* Even-stride fused-A path (beta=0 and beta!=0), MOD128, DF32, SERIAL_PANELS */
        for (int mode = 0; mode < 4; mode++) {
            ozaki_metal_gemm_options_t mopt = opt;
            double beta = (mode == 0) ? 0.0 : 0.75;
            if (mode == 1) mopt.crt_mode = OZAKI_CRT_FIXED_MOD1_128;
            if (mode == 2) mopt.crt_mode = OZAKI_CRT_DF32;
            if (mode == 3) {
                mopt.schedule = OZAKI_METAL_SERIAL_PANELS;
                mopt.panel_rows = 32;
            }
            memcpy(C_ref, C_bak, (size_t)M2 * (size_t)N2 * sizeof(double));
            memcpy(C_pb,  C_bak, (size_t)M2 * (size_t)N2 * sizeof(double));
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         M2, N2, K2, 1.0, A, K2, B, N2, beta, C_ref, N2, &mopt, NULL) == 0,
                  "G8 mode=%d ref", mode);
            CHECK(ozaki_metal_dgemm_prepared_b(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS,
                                               M2, N2, K2, 1.0, A, K2, pb, beta, C_pb, N2, &mopt, NULL) == 0,
                  "G8 mode=%d pb", mode);
            CHECK(memcmp(C_ref, C_pb, (size_t)M2 * (size_t)N2 * sizeof(double)) == 0,
                  "G8 mode=%d BIT-EXACT", mode);
        }

        /* Mismatch checks: order, K, N, s, ACCU, C==A overlap */
        CHECK(ozaki_metal_dgemm_prepared_b(ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, M2, N2, K2,
                                           1.0, A, M2, pb, 0.0, C_pb, M2, &opt, NULL) == -1,
              "G8 mismatch order rejected");
        CHECK(ozaki_metal_dgemm_prepared_b(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, M2, N2, K2 - 1,
                                           1.0, A, K2, pb, 0.0, C_pb, N2, &opt, NULL) == -1,
              "G8 mismatch K rejected");
        ozaki_metal_gemm_options_t opt_s14 = opt; opt_s14.s = 14;
        CHECK(ozaki_metal_dgemm_prepared_b(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, M2, N2, K2,
                                           1.0, A, K2, pb, 0.0, C_pb, N2, &opt_s14, NULL) == -1,
              "G8 mismatch s rejected");
        CHECK(ozaki_metal_dgemm_prepared_b(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, M2, N2, K2,
                                           1.0, A, K2, pb, 0.0, C_pb, N2, &bad_opt, NULL) == -1,
              "G8 ACCU rejected in dgemm_prepared_b");
        CHECK(ozaki_metal_dgemm_prepared_b(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, M2, N2, K2,
                                           1.0, A, K2, pb, 0.0, A, N2, &opt, NULL) == -1,
              "G8 C==A overlap rejected");

        /* Pre-write non-finite contract: NaN in A or C0 (beta!=0) leaves C untouched under METAL;
         * AUTO seamlessly falls back to CPU with fell_back_nonfinite == 1! */
        double saved_a = A[9];
        A[9] = NAN;
        memcpy(C_pb, C_bak, (size_t)M2 * (size_t)N2 * sizeof(double));
        CHECK(ozaki_metal_dgemm_prepared_b(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, M2, N2, K2,
                                           1.0, A, K2, pb, 0.0, C_pb, N2, &opt, NULL) == -1,
              "G8 METAL rejects NaN A");
        CHECK(memcmp(C_pb, C_bak, (size_t)M2 * (size_t)N2 * sizeof(double)) == 0,
              "G8 METAL NaN A leaves C untouched");

        ozaki_metal_gemm_options_t auto_opt = opt;
        auto_opt.backend = OZAKI_BACKEND_AUTO;
        auto_opt.auto_min_flops = 1;
        ozaki_metal_gemm_info_t auto_info;
        CHECK(ozaki_metal_dgemm_prepared_b(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, M2, N2, K2,
                                           1.0, A, K2, pb, 0.0, C_pb, N2, &auto_opt, &auto_info) == 0 &&
              auto_info.fell_back_nonfinite == 1 && auto_info.actual_backend != OZAKI_BACKEND_METAL,
              "G8 AUTO falls back to CPU on NaN A (fb=%d be=%d)",
              auto_info.fell_back_nonfinite, auto_info.actual_backend);
        A[9] = saved_a;

        /* NaN in C0 with beta != 0 rejected under METAL leaving C untouched */
        memcpy(C_pb, C_bak, (size_t)M2 * (size_t)N2 * sizeof(double));
        C_pb[123] = NAN;
        double *C_nan_bak = (double *)malloc((size_t)M2 * (size_t)N2 * sizeof(double));
        memcpy(C_nan_bak, C_pb, (size_t)M2 * (size_t)N2 * sizeof(double));
        CHECK(ozaki_metal_dgemm_prepared_b(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, M2, N2, K2,
                                           1.0, A, K2, pb, 1.0, C_pb, N2, &opt, NULL) == -1,
              "G8 METAL rejects NaN C0 when beta!=0");
        CHECK(memcmp(C_pb, C_nan_bak, (size_t)M2 * (size_t)N2 * sizeof(double)) == 0,
              "G8 METAL NaN C0 leaves C untouched");
        free(C_nan_bak);

        /* M == 0 / alpha == 0 / K == 0 degenerate calls */
        CHECK(ozaki_metal_dgemm_prepared_b(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, 0, N2, K2,
                                           1.0, NULL, K2, pb, 1.0, NULL, N2, &opt, NULL) == 0,
              "G8 M=0 no-op");
        memcpy(C_pb, C_bak, (size_t)M2 * (size_t)N2 * sizeof(double));
        CHECK(ozaki_metal_dgemm_prepared_b(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, M2, N2, K2,
                                           0.0, NULL, K2, pb, 2.0, C_pb, N2, &opt, NULL) == 0 &&
              fabs(C_pb[0] - 2.0 * C_bak[0]) == 0.0,
              "G8 alpha=0 scales C by beta without touching A");

        ozaki_metal_prepared_b_t *pb_k0 = NULL;
        CHECK(ozaki_metal_prepare_b_dgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, 0, N2, NULL, N2, &opt, &pb_k0) == 0 &&
              pb_k0 != NULL, "G8 prepare_b K=0");
        if (pb_k0) {
            memcpy(C_pb, C_bak, (size_t)M2 * (size_t)N2 * sizeof(double));
            CHECK(ozaki_metal_dgemm_prepared_b(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, M2, N2, 0,
                                               1.0, NULL, 1, pb_k0, 0.5, C_pb, N2, &opt, NULL) == 0 &&
                  fabs(C_pb[0] - 0.5 * C_bak[0]) == 0.0,
                  "G8 dgemm_prepared_b K=0 scales C by beta");
            ozaki_metal_prepared_b_destroy(pb_k0);
        }

        ozaki_metal_prepared_b_destroy(pb);
        ozaki_metal_prepared_b_destroy(NULL);
        free(A); free(B); free(C_ref); free(C_pb); free(C_bak);
    }
}

/* ============================================================================
 * Group 9: Phase 5 Direct MTLBuffer DGEMM (Parity, Arena Offsets, Private Reject)
 * ============================================================================ */

static void test_group9_dgemm_mtl_buffers(ozaki_metal_ctx_t *ctx) {
    printf("[Group 9] Phase 5 direct MTLBuffer DGEMM (parity, offsets, Private buffer rejection)...\n");

    const int M = 65, N = 59, K = 71;
    const size_t off_a = 64, off_b = 128, off_c = 256;
    const size_t max_mat_bytes = (size_t)(80 * 80) * sizeof(double);

    void *ptr_a_base = NULL, *ptr_b_base = NULL, *ptr_c_base = NULL;
    void *buf_a = ozaki_metal_alloc_buffer_for_test(ctx, off_a + max_mat_bytes, 0, &ptr_a_base);
    void *buf_b = ozaki_metal_alloc_buffer_for_test(ctx, off_b + max_mat_bytes, 0, &ptr_b_base);
    void *buf_c = ozaki_metal_alloc_buffer_for_test(ctx, off_c + max_mat_bytes, 0, &ptr_c_base);
    void *buf_priv = ozaki_metal_alloc_buffer_for_test(ctx, off_c + max_mat_bytes, 1, NULL);
    CHECK(buf_a && buf_b && buf_c && buf_priv && ptr_a_base && ptr_b_base && ptr_c_base,
          "G9 allocate Shared & Private MTLBuffers");
    if (!buf_a || !buf_b || !buf_c || !buf_priv) goto cleanup_g9;

    double *A_view = (double *)((uint8_t *)ptr_a_base + off_a);
    double *B_view = (double *)((uint8_t *)ptr_b_base + off_b);
    double *C_view = (double *)((uint8_t *)ptr_c_base + off_c);
    double *C_ref  = (double *)malloc(max_mat_bytes);
    double *C_init = (double *)malloc(max_mat_bytes);

    g_rng = 0x90000001ULL;
    for (int i = 0; i < 80 * 80; i++) {
        A_view[i] = rand_uniform(-1.5, 1.5);
        B_view[i] = rand_uniform(-1.5, 1.5);
        C_init[i] = rand_uniform(-1.0, 1.0);
    }

    ozaki_metal_gemm_options_t opt;
    ozaki_metal_gemm_options_init(&opt);
    opt.s = 16;
    opt.backend = OZAKI_BACKEND_METAL;

    /* 1. All 8 (order, trans_a, trans_b) layouts with non-zero offsets: BIT-EXACT vs dgemm_blas */
    const ozaki_order_t orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
    const ozaki_transpose_t trans[2] = {OZAKI_NO_TRANS, OZAKI_TRANS};
    for (int oi = 0; oi < 2; oi++) {
        for (int tai = 0; tai < 2; tai++) {
            for (int tbi = 0; tbi < 2; tbi++) {
                const ozaki_order_t order = orders[oi];
                const ozaki_transpose_t ta = trans[tai];
                const ozaki_transpose_t tb = trans[tbi];
                const int lda = (((order == OZAKI_ROW_MAJOR) == (ta == OZAKI_NO_TRANS)) ? K : M) + 3;
                const int ldb = (((order == OZAKI_ROW_MAJOR) == (tb == OZAKI_NO_TRANS)) ? N : K) + 5;
                const int ldc = ((order == OZAKI_ROW_MAJOR) ? N : M) + 7;
                const int c_outer = (order == OZAKI_ROW_MAJOR) ? M : N;
                const size_t c_bytes = (size_t)c_outer * (size_t)ldc * sizeof(double);

                memcpy(C_ref,  C_init, c_bytes);
                memcpy(C_view, C_init, c_bytes);

                ozaki_metal_gemm_info_t info_mtl;
                CHECK(ozaki_metal_dgemm_blas(ctx, order, ta, tb, M, N, K,
                                             -0.35, A_view, lda, B_view, ldb, 1.25, C_ref, ldc, &opt, NULL) == 0,
                      "G9 ref ord=%d ta=%d tb=%d", oi, tai, tbi);
                CHECK(ozaki_metal_dgemm_mtl_buffers(ctx, order, ta, tb, M, N, K,
                                                    -0.35, buf_a, off_a, lda, buf_b, off_b, ldb,
                                                    1.25, buf_c, off_c, ldc, &opt, &info_mtl) == 0,
                      "G9 mtl_buffers ord=%d ta=%d tb=%d", oi, tai, tbi);
                CHECK(info_mtl.actual_backend == OZAKI_BACKEND_METAL &&
                      info_mtl.packed_a == 0 && info_mtl.packed_b == 0 && info_mtl.packed_c == 0,
                      "G9 zero-copy flags (be=%d pa=%d pb=%d pc=%d)",
                      info_mtl.actual_backend, info_mtl.packed_a, info_mtl.packed_b, info_mtl.packed_c);
                CHECK(memcmp(C_ref, C_view, c_bytes) == 0,
                      "G9 mtl_buffers BIT-EXACT ord=%d ta=%d tb=%d", oi, tai, tbi);
            }
        }
    }

    /* 2. Single shared arena with disjoint views succeeds BIT-EXACT; overlapping C rejected */
    {
        void *arena_ptr = NULL;
        const size_t seg = 64 * 64 * sizeof(double);
        void *arena_buf = ozaki_metal_alloc_buffer_for_test(ctx, 3 * seg, 0, &arena_ptr);
        CHECK(arena_buf && arena_ptr, "G9 single shared arena alloc");
        if (arena_buf && arena_ptr) {
            double *pa = (double *)arena_ptr;
            double *pb = (double *)((uint8_t *)arena_ptr + seg);
            double *pc = (double *)((uint8_t *)arena_ptr + 2 * seg);
            for (int i = 0; i < 64 * 64; i++) {
                pa[i] = rand_uniform(-1.0, 1.0);
                pb[i] = rand_uniform(-1.0, 1.0);
                pc[i] = 0.5;
            }
            memcpy(C_ref, pc, seg);
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         64, 64, 64, 1.0, pa, 64, pb, 64, 0.5, C_ref, 64, &opt, NULL) == 0,
                  "G9 arena ref");
            CHECK(ozaki_metal_dgemm_mtl_buffers(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                                64, 64, 64, 1.0, arena_buf, 0, 64, arena_buf, seg, 64,
                                                0.5, arena_buf, 2 * seg, 64, &opt, NULL) == 0,
                  "G9 arena disjoint views");
            CHECK(memcmp(C_ref, pc, seg) == 0, "G9 arena disjoint BIT-EXACT");

            /* Overlapping C with A (offset 16 inside A) MUST fail with -1 leaving memory untouched */
            memcpy(C_ref, arena_ptr, seg);
            CHECK(ozaki_metal_dgemm_mtl_buffers(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                                64, 64, 64, 1.0, arena_buf, 0, 64, arena_buf, seg, 64,
                                                0.0, arena_buf, 16, 64, &opt, NULL) == -1,
                  "G9 arena overlapping C vs A rejected");
            CHECK(memcmp(C_ref, arena_ptr, seg) == 0, "G9 overlap leaves memory untouched");
            ozaki_metal_release_buffer_for_test(arena_buf);
        }
    }

    /* 3. Private MTLBuffer MUST be rejected for A, B, and C leaving C untouched */
    {
        const size_t c_bytes = (size_t)M * (size_t)N * sizeof(double);
        memcpy(C_view, C_init, c_bytes);
        CHECK(ozaki_metal_dgemm_mtl_buffers(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                            M, N, K, 1.0, buf_priv, 0, K, buf_b, off_b, N,
                                            0.0, buf_c, off_c, N, &opt, NULL) == -1,
              "G9 Private A rejected");
        CHECK(memcmp(C_view, C_init, c_bytes) == 0, "G9 Private A leaves C untouched");

        CHECK(ozaki_metal_dgemm_mtl_buffers(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                            M, N, K, 1.0, buf_a, off_a, K, buf_priv, 0, N,
                                            0.0, buf_c, off_c, N, &opt, NULL) == -1,
              "G9 Private B rejected");
        CHECK(memcmp(C_view, C_init, c_bytes) == 0, "G9 Private B leaves C untouched");

        CHECK(ozaki_metal_dgemm_mtl_buffers(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                            M, N, K, 1.0, buf_a, off_a, K, buf_b, off_b, N,
                                            0.0, buf_priv, 0, N, &opt, NULL) == -1,
              "G9 Private C rejected");

        /* Unaligned offset & out-of-bounds offset rejected */
        CHECK(ozaki_metal_dgemm_mtl_buffers(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                            M, N, K, 1.0, buf_a, 4, K, buf_b, off_b, N,
                                            0.0, buf_c, off_c, N, &opt, NULL) == -1,
              "G9 unaligned off_a=4 rejected");
        CHECK(ozaki_metal_dgemm_mtl_buffers(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                            M, N, K, 1.0, buf_a, off_a, K, buf_b, off_b, N,
                                            0.0, buf_c, max_mat_bytes, N, &opt, NULL) == -1,
              "G9 OOB off_c rejected");

        /* Degenerate M=0 and alpha=0 with NULL A/B buffers */
        CHECK(ozaki_metal_dgemm_mtl_buffers(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                            0, N, K, 1.0, NULL, 0, K, NULL, 0, N,
                                            1.0, NULL, 0, N, &opt, NULL) == 0,
              "G9 M=0 NULL buffers no-op");
        memcpy(C_view, C_init, c_bytes);
        CHECK(ozaki_metal_dgemm_mtl_buffers(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                            M, N, K, 0.0, NULL, 0, K, NULL, 0, N,
                                            2.0, buf_c, off_c, N, &opt, NULL) == 0 &&
              fabs(C_view[0] - 2.0 * C_init[0]) == 0.0,
              "G9 alpha=0 NULL A/B scales C");
    }

    free(C_ref);
    free(C_init);
cleanup_g9:
    ozaki_metal_release_buffer_for_test(buf_a);
    ozaki_metal_release_buffer_for_test(buf_b);
    ozaki_metal_release_buffer_for_test(buf_c);
    ozaki_metal_release_buffer_for_test(buf_priv);
}

static void test_sme_solver_routes(ozaki_metal_ctx_t *ctx) {
    enum { N = 139, LD = N + 4, NRHS = 3 };
    const int sme = OZAKI_BACKEND_CPU_SME_NEON;
    const int available = ozaki_cpu_sme_neon_available();
    const int option_a = ozaki_cpu_resolve_auto_backend(1);
    const size_t matrix_bytes = (size_t)LD * N * sizeof(double);
    const size_t rhs_bytes = (size_t)LD * NRHS * sizeof(double);
    double *factor = malloc(matrix_bytes);
    double *orig = malloc(matrix_bytes);
    double *B = malloc(rhs_bytes);
    double *rhs = malloc(rhs_bytes);
    int piv[N];
    CHECK(factor && orig && B && rhs, "SME route test allocations");
    if (!factor || !orig || !B || !rhs) goto cleanup;

    ozaki_solver_options_t opts;
    ozaki_solver_options_init(&opts);
    opts.nb = 65;
    opts.panel_backend = sme;
    opts.trailing_backend = sme;
    ozaki_solver_profile_t prof;
    fill_lu_matrix(N, orig, LD, UINT64_C(0x230801), 1);
    memcpy(factor, orig, matrix_bytes);
    fill_rhs(N, NRHS, rhs, LD, UINT64_C(0x305012));
    memcpy(B, rhs, rhs_bytes);
    for (int i = 0; i < N; ++i) piv[i] = i;
    int rc = ozaki_metal_dgetrf(NULL, N, factor, LD, piv, &opts, &prof);
    if (available) {
        CHECK(rc == 0 && prof.actual_panel_backend == sme && prof.actual_trailing_backend == sme,
              "explicit SME LU routing (rc=%d)", rc);
        CHECK(ozaki_dgetrs_with_backend(N, NRHS, factor, LD, piv, factor, LD, sme) == -1,
              "overlapping SME LU RHS rejected before pivots");
        CHECK(ozaki_dgetrs_with_backend(N, NRHS, factor, LD, piv, B, LD, sme) == 0,
              "explicit SME LU backsolve");
        CHECK(compute_hpl_backward_error(N, NRHS, orig, LD, B, LD, rhs, LD) < 16.0,
              "SME LU backward error");

        fill_spd_matrix(N, factor, LD, UINT64_C(0x592067), 1, orig);
        memcpy(B, rhs, rhs_bytes);
        rc = ozaki_metal_dpotrf(NULL, N, factor, LD, &opts, &prof);
        CHECK(rc == 0 && prof.actual_panel_backend == sme && prof.actual_trailing_backend == sme,
              "explicit SME Cholesky routing (rc=%d)", rc);
        for (int j = 0; j < N; ++j) {
            for (int i = 0; i < j; ++i) {
                CHECK(f64_to_bits(factor[(size_t)j * LD + i]) ==
                          f64_to_bits(make_nan_canary(UINT64_C(0x10000000) + (uint64_t)j * 65536 + i)),
                      "SME Cholesky preserved strict upper (%d,%d)", i, j);
            }
        }
        CHECK(ozaki_dpotrs_with_backend(N, NRHS, factor, LD, B, LD, sme) == 0,
              "explicit SME Cholesky backsolve");
        CHECK(compute_hpl_backward_error(N, NRHS, orig, N, B, LD, rhs, LD) < 16.0,
              "SME Cholesky backward error");

        if (ctx) {
            opts.trailing_backend = OZAKI_BACKEND_METAL;
            opts.gpu_min_trailing = 0;
            fill_lu_matrix(N, orig, LD, UINT64_C(0x230801), 1);
            memcpy(factor, orig, matrix_bytes);
            memcpy(B, rhs, rhs_bytes);
            rc = ozaki_metal_dgetrf(ctx, N, factor, LD, piv, &opts, &prof);
            CHECK(rc == 0 && prof.actual_panel_backend == sme &&
                      prof.actual_trailing_backend == OZAKI_BACKEND_METAL &&
                      prof.trailing_gpu_calls > 0,
                  "SME LU panels with Metal trailing (rc=%d)", rc);
            CHECK(ozaki_dgetrs_with_backend(N, NRHS, factor, LD, piv, B, LD, sme) == 0 &&
                      compute_hpl_backward_error(N, NRHS, orig, LD, B, LD, rhs, LD) < 16.0,
                  "SME LU/Metal backward error");

            fill_spd_matrix(N, factor, LD, UINT64_C(0x592067), 1, orig);
            memcpy(B, rhs, rhs_bytes);
            rc = ozaki_metal_dpotrf(ctx, N, factor, LD, &opts, &prof);
            CHECK(rc == 0 && prof.actual_panel_backend == sme &&
                      prof.actual_trailing_backend == OZAKI_BACKEND_METAL &&
                      prof.trailing_gpu_calls > 0,
                  "SME Cholesky panels with Metal trailing (rc=%d)", rc);
            CHECK(ozaki_dpotrs_with_backend(N, NRHS, factor, LD, B, LD, sme) == 0 &&
                      compute_hpl_backward_error(N, NRHS, orig, N, B, LD, rhs, LD) < 16.0,
                  "SME Cholesky/Metal backward error");
        }
    } else {
        CHECK(rc == -1 && memcmp(factor, orig, matrix_bytes) == 0,
              "unsupported SME LU rejected before writes");
        opts.panel_backend = OZAKI_BACKEND_CPU_NEON;
        CHECK(ozaki_metal_dpotrf(NULL, N, factor, LD, &opts, &prof) == -1 &&
                  memcmp(factor, orig, matrix_bytes) == 0,
              "unsupported explicit SME trailing backend rejected before writes");
        CHECK(ozaki_dgetrs_with_backend(N, NRHS, factor, LD, piv, B, LD, sme) == -1,
              "unsupported explicit SME LU backsolve rejected");
        CHECK(ozaki_dpotrs_with_backend(N, NRHS, factor, LD, B, LD, sme) == -1,
              "unsupported explicit SME Cholesky backsolve rejected");
        CHECK(memcmp(B, rhs, rhs_bytes) == 0, "unsupported SME backsolves left RHS intact");
    }
    for (int j = 0; j < NRHS; ++j) {
        for (int i = N; i < LD; ++i) {
            CHECK(f64_to_bits(B[(size_t)j * LD + i]) == f64_to_bits(rhs[(size_t)j * LD + i]),
                  "SME backsolve preserved RHS padding (%d,%d)", i, j);
        }
    }

    const char *previous_env = getenv("OZAKI_AUTO_FALLBACK_CPU");
    char *saved_env = previous_env ? strdup(previous_env) : NULL;
    CHECK(!previous_env || saved_env, "save solver CPU override");
    if (previous_env && !saved_env) goto cleanup;
    if (setenv("OZAKI_AUTO_FALLBACK_CPU", "sme_neon", 1) == 0) {
        opts.panel_backend = OZAKI_BACKEND_AUTO;
        opts.trailing_backend = OZAKI_BACKEND_AUTO;
        CHECK(ozaki_metal_dgetrf(NULL, 0, NULL, 1, NULL, &opts, &prof) == 0 &&
                  prof.actual_panel_backend == (available ? sme : option_a),
              "SME AUTO override selected availability-dependent panel backend");
        CHECK(ozaki_solver_trailing_uses_gpu_for_test(1, 4096, 0, &opts, 2048, 2048, 512, 0) == 1 &&
                  ozaki_solver_trailing_uses_gpu_for_test(1, 4096, 1, &opts, 2048, 2048, 512, 1) == 1,
              "SME CPU override preserves Apple10 large Metal trailing route");
        opts.panel_backend = OZAKI_BACKEND_CPU_NEON;
        CHECK(ozaki_metal_dgetrf(NULL, 0, NULL, 1, NULL, &opts, &prof) == 0 &&
                  prof.actual_panel_backend == OZAKI_BACKEND_CPU_NEON,
              "explicit CPU panel wins over SME AUTO override");
        if (saved_env) setenv("OZAKI_AUTO_FALLBACK_CPU", saved_env, 1);
        else unsetenv("OZAKI_AUTO_FALLBACK_CPU");
    } else {
        CHECK(0, "set solver CPU override");
    }
    free(saved_env);

cleanup:
    free(rhs);
    free(B);
    free(orig);
    free(factor);
}

static void test_metal_laswp_bits(ozaki_metal_ctx_t *ctx) {
    if (!ozaki_metal_supports_apple10(ctx)) return;
    const int sizes[] = {64, 139, 512, 4096};
    for (size_t size = 0; size < sizeof(sizes) / sizeof(sizes[0]); ++size) {
        const int n = sizes[size], ld = n + 7, first = 1, last = n < 1536 ? n / 2 : 768;
        const int col_begin = 3, gap_begin = n / 5, gap_end = n / 4;
        const size_t bytes = (size_t)n * (size_t)ld * sizeof(double);
        double *actual = NULL;
        void *contents = NULL;
        void *buf = ozaki_metal_alloc_buffer_for_test(ctx, bytes, 0, &contents);
        actual = contents;
        double *ref = malloc(bytes);
        int *piv = malloc((size_t)n * sizeof(*piv));
        CHECK(buf && actual && ref && piv, "LASWP allocations N=%d", n);
        if (buf && actual && ref && piv) {
            for (int col = 0; col < n; ++col) {
                for (int row = 0; row < ld; ++row) {
                    const size_t offset = (size_t)col * (size_t)ld + (size_t)row;
                    actual[offset] = row == first ? -0.0 : row == first + 1
                        ? bits_to_f64(1) : make_nan_canary(offset);
                }
            }
            memcpy(ref, actual, bytes);
            for (int i = first; i < last; ++i) {
                piv[i] = (i % 3 == 0) ? first : (i % 7 == 0) ? i : (n - i - 1);
            }
            const int saved = piv[last - 1];
            piv[last - 1] = n;
            CHECK(ozaki_metal_laswp_for_test(ctx, buf, n, ld, col_begin, gap_begin,
                                            gap_end, n, first, last, piv) == OZAKI_METAL_LASWP_UNTOUCHED &&
                  memcmp(actual, ref, bytes) == 0, "LASWP invalid pivot touched N=%d", n);
            piv[last - 1] = saved;
            CHECK(ozaki_cpu_neon_laswp(gap_begin - col_begin,
                                       ref + (size_t)col_begin * (size_t)ld, ld,
                                       first, last, piv) == 0 &&
                  ozaki_cpu_neon_laswp(n - gap_end, ref + (size_t)gap_end * (size_t)ld,
                                       ld, first, last, piv) == 0, "CPU LASWP N=%d", n);
            CHECK(ozaki_metal_laswp_for_test(ctx, buf, n, ld, col_begin, gap_begin,
                                            gap_end, n, first, last, piv) == 0 &&
                  memcmp(actual, ref, bytes) == 0, "Metal LASWP raw bits or column padding N=%d", n);
        }
        if (buf) ozaki_metal_release_buffer_for_test(buf);
        free(piv);
        free(ref);
    }
}

static void test_group10_audit_regression_v1_swizzle_prevalidation(ozaki_metal_ctx_t *ctx) {
    printf("[Group 10] Solver pre-validates OZAKI_TILE_SWIZZLE_LOG2 before NoCopy mutation...\n");
    const size_t ps = get_page_size();
    const int N = 512;
    const size_t bytes = (((size_t)N * (size_t)N * sizeof(double) + ps - 1u) / ps) * ps;
    double *A = NULL;
    double *snap = (double *)malloc(bytes);
    int *ipiv = (int *)malloc((size_t)N * sizeof(int));
    CHECK(posix_memalign((void **)&A, ps, bytes) == 0 && A && snap && ipiv, "Group 10 alloc");
    if (A && snap && ipiv) {
        for (int j = 0; j < N; ++j) {
            for (int i = 0; i < N; ++i) {
                A[(size_t)j * (size_t)N + (size_t)i] = (i == j) ? 10.0 : 1e-3;
            }
            ipiv[j] = 0x123456;
        }
        memcpy(snap, A, bytes);

        ozaki_solver_options_t opt;
        ozaki_solver_options_init(&opt);
        opt.nb = 256;
        opt.trailing_backend = OZAKI_BACKEND_METAL;
        opt.tile_swizzle_log2 = 0;

        setenv("OZAKI_TILE_SWIZZLE_LOG2", "99", 1);
        int rc_lu = ozaki_metal_dgetrf(ctx, N, A, N, ipiv, &opt, NULL);
        CHECK(rc_lu == -1, "dgetrf rejects invalid OZAKI_TILE_SWIZZLE_LOG2=99 (rc=%d)", rc_lu);
        CHECK(memcmp(A, snap, bytes) == 0, "dgetrf left NoCopy A untouched on invalid swizzle");
        CHECK(ipiv[0] == 0x123456 && ipiv[N - 1] == 0x123456, "dgetrf left ipiv untouched");

        int rc_ch = ozaki_metal_dpotrf(ctx, N, A, N, &opt, NULL);
        CHECK(rc_ch == -1, "dpotrf rejects invalid OZAKI_TILE_SWIZZLE_LOG2=99 (rc=%d)", rc_ch);
        CHECK(memcmp(A, snap, bytes) == 0, "dpotrf left NoCopy A untouched on invalid swizzle");
        unsetenv("OZAKI_TILE_SWIZZLE_LOG2");
    }
    free(A);
    free(snap);
    free(ipiv);
}

static void test_group11_wave2_overlaps(ozaki_metal_ctx_t *ctx) {
    printf("[Group 11] Wave 2 overlaps (aligned Cholesky PP/potrf||RP & LU U12_right||A_strip)...\n");
    /* 1. Aligned Cholesky (N=256, nb=64, ld=256): exercises overlap_pp_rp (128B aligned)
     *    for both SPD and late non-SPD diagonal, verifying strict upper NaN preservation. */
    {
        const int N = 256;
        const size_t bytes = (size_t)N * (size_t)N * sizeof(double);
        double *orig = (double *)calloc(1, bytes);
        double *work = (double *)malloc(bytes);
        double *sym  = (double *)calloc(bytes, 1);
        double *rhs  = (double *)malloc((size_t)N * 2 * sizeof(double));
        double *x    = (double *)malloc((size_t)N * 2 * sizeof(double));
        CHECK(orig && work && sym && rhs && x, "G11 Chol allocations");
        if (orig && work && sym && rhs && x) {
            fill_spd_matrix(N, orig, N, 0x11C01ULL, 1, sym);
            fill_rhs(N, 2, rhs, N, 0x11C02ULL);
            ozaki_solver_options_t opt;
            ozaki_solver_options_init(&opt);
            opt.nb = 64;
            opt.s = 16;
            opt.lookahead = 1;
            opt.chol_mode = OZAKI_CHOL_GPU_DSYRK;
            opt.gpu_min_trailing = 1;
            memcpy(work, orig, bytes);
            memcpy(x, rhs, (size_t)N * 2 * sizeof(double));
            ozaki_solver_profile_t prof;
            const int info = ozaki_metal_dpotrf(ctx, N, work, N, &opt, &prof);
            CHECK(info == 0 && prof.trailing_gpu_calls > 0,
                  "G11 aligned Chol SPD info=%d gpu=%d", info, prof.trailing_gpu_calls);
            CHECK(check_strict_upper_untouched(N, work, orig, N),
                  "G11 aligned Chol strict upper NaN untouched");
            if (info == 0) {
                CHECK(ozaki_dpotrs(N, 2, work, N, x, N) == 0, "G11 aligned Chol dpotrs");
                const double hpl = compute_hpl_backward_error(N, 2, sym, N, x, N, rhs, N);
                CHECK(hpl <= 16.0, "G11 aligned Chol HPL=%.4f", hpl);
            }
            /* Non-SPD diagonal in panel 1 (col 96 -> 1-based info 97). */
            memcpy(work, orig, bytes);
            work[96 + (size_t)96 * N] = -5.0;
            const int bad_info = ozaki_metal_dpotrf(ctx, N, work, N, &opt, &prof);
            CHECK(bad_info == 97, "G11 aligned Chol non-SPD info=%d (expected 97)", bad_info);
            CHECK(check_strict_upper_untouched(N, work, orig, N),
                  "G11 aligned Chol non-SPD strict upper NaN untouched");
        }
        free(orig); free(work); free(sym); free(rhs); free(x);
    }

    /* 2. Aligned LU (N=1536, nb=256, ld=1536): n_right=1024 on step 0 exercises live
     *    overlap_u12_strip (CPU U12_right || GPU A_strip). */
    {
        const int N = 1536;
        const size_t bytes = (size_t)N * (size_t)N * sizeof(double);
        double *orig = (double *)malloc(bytes);
        double *work = (double *)malloc(bytes);
        double *rhs  = (double *)malloc((size_t)N * 2 * sizeof(double));
        double *x    = (double *)malloc((size_t)N * 2 * sizeof(double));
        int *ipiv    = (int *)malloc((size_t)N * sizeof(int));
        CHECK(orig && work && rhs && x && ipiv, "G11 LU allocations");
        if (orig && work && rhs && x && ipiv) {
            fill_lu_matrix(N, orig, N, 0x11A01ULL, 1);
            fill_rhs(N, 2, rhs, N, 0x11A02ULL);
            memcpy(work, orig, bytes);
            memcpy(x, rhs, (size_t)N * 2 * sizeof(double));
            ozaki_solver_options_t opt;
            ozaki_solver_options_init(&opt);
            opt.nb = 256;
            opt.s = 16;
            opt.lookahead = 1;
            opt.trailing_backend = OZAKI_BACKEND_METAL;
            opt.gpu_min_trailing = 1;
            ozaki_solver_profile_t prof;
            const int info = ozaki_metal_dgetrf(ctx, N, work, N, ipiv, &opt, &prof);
            CHECK(info == 0 && prof.trailing_gpu_calls > 0,
                  "G11 aligned LU U12||strip info=%d gpu=%d", info, prof.trailing_gpu_calls);
            if (info == 0) {
                CHECK(ozaki_dgetrs(N, 2, work, N, ipiv, x, N) == 0, "G11 aligned LU dgetrs");
                const double hpl = compute_hpl_backward_error(N, 2, orig, N, x, N, rhs, N);
                CHECK(hpl <= 16.0, "G11 aligned LU U12||strip HPL=%.4f", hpl);
            }
        }
        free(orig); free(work); free(rhs); free(x); free(ipiv);
    }

    /* 3. Verify Apple10 AUTO Chol lookahead routes large nb=1024 PP to MetalPP
     *    (GPU syrk_upper + ckf=1 beats CpuPP by ~36ms at 16K) while keeping small
     *    p=512 below the GPU FLOPs floor on CpuPP overlapped behind GPU RP. */
    {
        ozaki_solver_options_t opt;
        ozaki_solver_options_init(&opt);
        opt.trailing_backend = OZAKI_BACKEND_AUTO;
        opt.nb = 1024;
        opt.s = 16;
        CHECK(ozaki_solver_chol_lookahead_route_for_test(1, 16384, &opt, 1024, 15360) == 1,
              "G11 Apple10 AUTO Chol 16K nb=1024 routes large PP to MetalPP");
        opt.nb = 512;
        CHECK(ozaki_solver_chol_lookahead_route_for_test(1, 4096, &opt, 512, 3584) == 2,
              "G11 Apple10 AUTO Chol 4K nb=512 keeps small PP on CpuPP behind RP");
    }
}

static void test_group12_wave5_preflight_and_deferred_laswp(ozaki_metal_ctx_t *ctx) {
    printf("[Group 12] Wave 5 GCD NEON preflight (N>=512), single-CB LU & deferred left LASWP...\n");

    /* 1. Parallel GCD+NEON preflight finiteness (N=577 crosses N>=512 + odd scalar tail). */
    {
        const int N = 577;
        const int lda = 581;
        const size_t bytes = (size_t)lda * (size_t)N * sizeof(double);
        double *orig = (double *)calloc(1, bytes);
        double *work = (double *)malloc(bytes);
        double *sym  = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
        int *ipiv    = (int *)malloc((size_t)N * sizeof(int));
        CHECK(orig && work && sym && ipiv, "G12 preflight allocations");
        if (orig && work && sym && ipiv) {
            /* LU: inject NaN / +Inf / -Inf at tail element (row=576, col=576) and first col. */
            fill_lu_matrix(N, orig, lda, 0x12A01ULL, 0);
            const double bad_vals[3] = {NAN, INFINITY, -INFINITY};
            const int bad_rows[2] = {576, 576};
            const int bad_cols[2] = {0, 576};
            ozaki_solver_options_t opt;
            ozaki_solver_options_init(&opt);
            opt.nb = 128;
            opt.trailing_backend = OZAKI_BACKEND_METAL;
            opt.gpu_min_trailing = 64;
            for (int vi = 0; vi < 3; ++vi) {
                for (int pi = 0; pi < 2; ++pi) {
                    memcpy(work, orig, bytes);
                    work[(size_t)bad_rows[pi] + (size_t)bad_cols[pi] * (size_t)lda] = bad_vals[vi];
                    double saved = work[(size_t)bad_rows[pi] + (size_t)bad_cols[pi] * (size_t)lda];
                    double *snap = (double *)malloc(bytes);
                    CHECK(snap != NULL, "G12 LU snap alloc");
                    if (snap) {
                        memcpy(snap, work, bytes);
                        int rc = ozaki_metal_dgetrf(ctx, N, work, lda, ipiv, &opt, NULL);
                        CHECK(rc == -1 && memcmp(work, snap, bytes) == 0,
                              "G12 LU GCD preflight rejects bad[%d] at (%d,%d) untouched (rc=%d, saved=%g)",
                              vi, bad_rows[pi], bad_cols[pi], rc, saved);
                        free(snap);
                    }
                }
            }

            /* Cholesky: +Inf on diagonal or NaN/+-Inf in strict lower rejected untouched;
             * NaN / -Inf on diagonal passes preflight and returns exact 1-based info==N. */
            fill_spd_matrix(N, orig, lda, 0x12C01ULL, 1, sym);
            /* +Inf on last diagonal (576, 576) -> rejected -1 untouched. */
            memcpy(work, orig, bytes);
            work[(size_t)(N - 1) + (size_t)(N - 1) * (size_t)lda] = INFINITY;
            double *snap = (double *)malloc(bytes);
            CHECK(snap != NULL, "G12 Chol snap alloc");
            if (snap) {
                memcpy(snap, work, bytes);
                int rc = ozaki_metal_dpotrf(ctx, N, work, lda, &opt, NULL);
                CHECK(rc == -1 && memcmp(work, snap, bytes) == 0,
                      "G12 Chol GCD preflight rejects +Inf diag untouched (rc=%d)", rc);

                /* NaN in strict lower off-diagonal (576, 575) -> rejected -1 untouched. */
                memcpy(work, orig, bytes);
                work[(size_t)(N - 1) + (size_t)(N - 2) * (size_t)lda] = NAN;
                memcpy(snap, work, bytes);
                rc = ozaki_metal_dpotrf(ctx, N, work, lda, &opt, NULL);
                CHECK(rc == -1 && memcmp(work, snap, bytes) == 0,
                      "G12 Chol GCD preflight rejects strict-lower NaN untouched (rc=%d)", rc);

                /* -Inf on last diagonal -> allowed past preflight, exact info == N, upper untouched. */
                memcpy(work, orig, bytes);
                work[(size_t)(N - 1) + (size_t)(N - 1) * (size_t)lda] = -INFINITY;
                rc = ozaki_metal_dpotrf(ctx, N, work, lda, &opt, NULL);
                CHECK(rc == N && check_strict_upper_untouched(N, work, orig, lda),
                      "G12 Chol GCD preflight allows -Inf diag -> info=%d (expected %d)", rc, N);
                free(snap);
            }
        }
        free(orig); free(work); free(sym); free(ipiv);
    }

    /* 2. Multi-panel LU (N=640, nb=128): serial vs lookahead (single-CB + deferred left LASWP)
     *    must be 100% bit-exact (memcmp==0 on A and ipiv). */
    {
        const int N = 640;
        const size_t bytes = (size_t)N * (size_t)N * sizeof(double);
        double *orig = (double *)malloc(bytes);
        double *a_ser = (double *)malloc(bytes);
        double *a_la  = (double *)malloc(bytes);
        int *ip_ser   = (int *)malloc((size_t)N * sizeof(int));
        int *ip_la    = (int *)malloc((size_t)N * sizeof(int));
        CHECK(orig && a_ser && a_la && ip_ser && ip_la, "G12 LU parity allocations");
        if (orig && a_ser && a_la && ip_ser && ip_la) {
            fill_lu_matrix(N, orig, N, 0x12B01ULL, 0);
            memcpy(a_ser, orig, bytes);
            memcpy(a_la, orig, bytes);
            ozaki_solver_options_t opt;
            ozaki_solver_options_init(&opt);
            opt.nb = 128;
            opt.s = 16;
            opt.trailing_backend = OZAKI_BACKEND_METAL;
            opt.gpu_min_trailing = 64;
            opt.lookahead = 0;
            const int info_s = ozaki_metal_dgetrf(ctx, N, a_ser, N, ip_ser, &opt, NULL);
            opt.lookahead = 1;
            const int info_l = ozaki_metal_dgetrf(ctx, N, a_la, N, ip_la, &opt, NULL);
            CHECK(info_s == 0 && info_l == 0 &&
                  memcmp(ip_ser, ip_la, (size_t)N * sizeof(int)) == 0 &&
                  memcmp(a_ser, a_la, bytes) == 0,
                  "G12 LU N=640 serial vs single-CB+deferred-LASWP BIT-EXACT (info %d/%d)",
                  info_s, info_l);
            const double fres = compute_lu_factor_residual(N, orig, N, a_la, N, ip_la);
            CHECK(fres <= 1e-13, "G12 LU N=640 factor residual=%.3e", fres);
        }
        free(orig); free(a_ser); free(a_la); free(ip_ser); free(ip_la);
    }

    /* 3. Wave 6 c_known_finite + out_c_nonfinite safety: 100% finite input that
     *    overflows to -Inf INSIDE Step-0 GPU CRT must flip c_known_finite=false
     *    and cleanly fall back to CPU on Step 1+ (never returning spurious -1). */
    {
        const int N = 256;
        const size_t bytes = (size_t)N * (size_t)N * sizeof(double);
        double *A = (double *)calloc(1, bytes);
        double *orig = (double *)calloc(1, bytes);
        int *ipiv = (int *)malloc((size_t)N * sizeof(int));
        CHECK(A && orig && ipiv, "G12 GPU-CRT overflow allocations");
        if (A && orig && ipiv) {
            /* LU: A[192,192] = -1.5e308 - 0.5 * 1.5e308 = -Inf inside Step-0 GPU CRT. */
            for (int la = 0; la <= 1; ++la) {
                memset(A, 0, bytes);
                for (int i = 0; i < N; ++i) A[(size_t)i + (size_t)i * (size_t)N] = 4.0;
                A[0] = 2.0;
                A[192] = 1.0;
                A[0 + 192u * (size_t)N] = 1.5e308;
                A[192 + 192u * (size_t)N] = -1.5e308;
                ozaki_solver_options_t opt;
                ozaki_solver_options_init(&opt);
                opt.nb = 64;
                opt.s = 16;
                opt.lookahead = la;
                opt.trailing_backend = OZAKI_BACKEND_METAL;
                opt.gpu_min_trailing = 32;
                ozaki_solver_profile_t prof;
                const int rc = ozaki_metal_dgetrf(ctx, N, A, N, ipiv, &opt, &prof);
                CHECK(rc >= 0 && prof.trailing_gpu_calls > 0 && prof.trailing_cpu_calls > 0,
                      "G12 LU la=%d GPU-CRT overflow falls back cleanly (rc=%d gpu=%d cpu=%d)",
                      la, rc, prof.trailing_gpu_calls, prof.trailing_cpu_calls);
            }

            /* Cholesky: A[192,192] -= (1e200)^2 = -Inf inside Step-0 GPU DSYRK CRT -> info==193. */
            for (int la = 0; la <= 1; ++la) {
                memset(orig, 0, bytes);
                for (int j = 0; j < N; ++j) {
                    orig[(size_t)j + (size_t)j * (size_t)N] = 4.0;
                    for (int i = 0; i < j; ++i) {
                        orig[(size_t)i + (size_t)j * (size_t)N] =
                            make_nan_canary((uint64_t)(i + j * N + 77));
                    }
                }
                orig[0] = 1.0;
                orig[192] = 1e200;
                memcpy(A, orig, bytes);
                ozaki_solver_options_t opt;
                ozaki_solver_options_init(&opt);
                opt.nb = 64;
                opt.s = 16;
                opt.lookahead = la;
                opt.chol_mode = OZAKI_CHOL_GPU_DSYRK;
                opt.trailing_backend = OZAKI_BACKEND_METAL;
                opt.gpu_min_trailing = 32;
                ozaki_solver_profile_t prof;
                const int info = ozaki_metal_dpotrf(ctx, N, A, N, &opt, &prof);
                CHECK(info == 193 && prof.trailing_gpu_calls > 0 &&
                      check_strict_upper_untouched(N, A, orig, N),
                      "G12 Chol la=%d GPU-CRT overflow -> exact info=%d (expected 193) upper untouched",
                      la, info);
            }
        }
        free(A); free(orig); free(ipiv);
    }
}

static void test_group13_trailing_compatibility(ozaki_metal_ctx_t *ctx) {
    printf("[Group 13] Retired trailing controls and GPU lookahead...\n");

    int en = -1;
    ozaki_hybrid_cpu_mode_t cm = OZAKI_HYBRID_CPU_SME3;
    double rat = 0.0;
    ozaki_solver_get_hybrid_trailing(&en, &cm, &rat);
    CHECK(en == 0 && cm == OZAKI_HYBRID_CPU_AUTO && fabs(rat - 0.15) < 1e-12,
          "G13 default hybrid trailing disabled (en=%d cm=%d rat=%.2f)", en, (int)cm, rat);

    ozaki_solver_set_hybrid_trailing(1, OZAKI_HYBRID_CPU_SME3, 0.25);
    en = -1;
    cm = OZAKI_HYBRID_CPU_SME3;
    rat = 0.0;
    ozaki_solver_get_hybrid_trailing(&en, &cm, &rat);
    CHECK(en == 0 && cm == OZAKI_HYBRID_CPU_AUTO && fabs(rat - 0.15) < 1e-12,
          "G13 enable request leaves the compatibility ABI disabled");
    ozaki_solver_set_hybrid_trailing(-1, OZAKI_HYBRID_CPU_AUTO, 0.15);
    ozaki_solver_get_hybrid_trailing(NULL, NULL, NULL);

    /* 1. LU N=512 (nb=64, lookahead=1) */
    {
        const int N = 512;
        const size_t bytes = (size_t)N * (size_t)N * sizeof(double);
        double *orig = (double *)malloc(bytes);
        double *work = (double *)malloc(bytes);
        double *rhs  = (double *)malloc((size_t)N * 2 * sizeof(double));
        double *x    = (double *)malloc((size_t)N * 2 * sizeof(double));
        int *ipiv    = (int *)malloc((size_t)N * sizeof(int));
        CHECK(orig && work && rhs && x && ipiv, "G13 LU allocs");
        if (orig && work && rhs && x && ipiv) {
            fill_lu_matrix(N, orig, N, 0x13A01ULL, 1);
            fill_rhs(N, 2, rhs, N, 0x13A02ULL);
            memcpy(work, orig, bytes);
            memcpy(x, rhs, (size_t)N * 2 * sizeof(double));
            ozaki_solver_options_t opt;
            ozaki_solver_options_init(&opt);
            opt.nb = 64;
            opt.s = 16;
            opt.lookahead = 1;
            opt.trailing_backend = OZAKI_BACKEND_METAL;
            opt.gpu_min_trailing = 64;
            ozaki_solver_profile_t prof;
            const int info = ozaki_metal_dgetrf(ctx, N, work, N, ipiv, &opt, &prof);
            CHECK(info == 0 && prof.trailing_gpu_calls > 0,
                  "G13 LU lookahead info=%d gpu=%d", info, prof.trailing_gpu_calls);
            if (info == 0) {
                CHECK(ozaki_dgetrs(N, 2, work, N, ipiv, x, N) == 0, "G13 LU dgetrs");
                const double hpl = compute_hpl_backward_error(N, 2, orig, N, x, N, rhs, N);
                CHECK(hpl <= 1.0, "G13 LU HPL=%.5f", hpl);
            }
        }
        free(orig); free(work); free(rhs); free(x); free(ipiv);
    }

    /* 2. Cholesky N=512 (nb=64, GPU_DSYRK, lookahead=0 & 1, poisoned strict upper) */
    {
        const int N = 512;
        const size_t bytes = (size_t)N * (size_t)N * sizeof(double);
        double *orig = (double *)calloc(1, bytes);
        double *work = (double *)malloc(bytes);
        double *sym  = (double *)calloc(1, bytes);
        double *rhs  = (double *)malloc((size_t)N * 2 * sizeof(double));
        double *x    = (double *)malloc((size_t)N * 2 * sizeof(double));
        CHECK(orig && work && sym && rhs && x, "G13 Chol allocs");
        if (orig && work && sym && rhs && x) {
            fill_spd_matrix(N, orig, N, 0x13C01ULL, 1, sym);
            fill_rhs(N, 2, rhs, N, 0x13C02ULL);
            for (int la = 0; la <= 1; ++la) {
                memcpy(work, orig, bytes);
                memcpy(x, rhs, (size_t)N * 2 * sizeof(double));
                ozaki_solver_options_t opt;
                ozaki_solver_options_init(&opt);
                opt.nb = 64;
                opt.s = 16;
                opt.lookahead = la;
                opt.chol_mode = OZAKI_CHOL_GPU_DSYRK;
                opt.trailing_backend = OZAKI_BACKEND_METAL;
                opt.gpu_min_trailing = 64;
                ozaki_solver_profile_t prof;
                const int info = ozaki_metal_dpotrf(ctx, N, work, N, &opt, &prof);
                CHECK(info == 0 && prof.trailing_gpu_calls > 0,
                      "G13 Chol la=%d info=%d gpu=%d", la, info, prof.trailing_gpu_calls);
                CHECK(check_strict_upper_untouched(N, work, orig, N),
                      "G13 Chol la=%d strict upper NaN untouched", la);
                if (info == 0) {
                    CHECK(ozaki_dpotrs(N, 2, work, N, x, N) == 0, "G13 Chol dpotrs");
                    const double hpl = compute_hpl_backward_error(N, 2, sym, N, x, N, rhs, N);
                    CHECK(hpl <= 1.0, "G13 Chol la=%d HPL=%.5f", la, hpl);
                }
            }
#ifdef OZAKI_PHASE56_ABLATIONS
            /* A forced L21 lease must release the context lock after GPU DSYRK. */
            {
                const char *saved_l21 = getenv("OZAKI_BENCH_DISABLE_L21_REUSE");
                char *saved_copy = saved_l21 ? strdup(saved_l21) : NULL;
                setenv("OZAKI_BENCH_DISABLE_L21_REUSE", "0", 1);
                memcpy(work, orig, bytes);
                memcpy(x, rhs, (size_t)N * 2 * sizeof(double));
                ozaki_solver_options_t opt;
                ozaki_solver_options_init(&opt);
                opt.nb = 64;
                opt.s = 16;
                opt.lookahead = 1;
                opt.chol_mode = OZAKI_CHOL_GPU_DSYRK;
                opt.trailing_backend = OZAKI_BACKEND_METAL;
                opt.gpu_min_trailing = 64;
                ozaki_solver_profile_t prof;
                const int info = ozaki_metal_dpotrf(ctx, N, work, N, &opt, &prof);
                CHECK(info == 0 && prof.trailing_gpu_calls > 0,
                      "G13 Chol forced L21 reuse info=%d gpu=%d", info, prof.trailing_gpu_calls);
                CHECK(check_strict_upper_untouched(N, work, orig, N),
                      "G13 Chol forced L21 reuse strict upper untouched");
                if (info == 0) {
                    CHECK(ozaki_dpotrs(N, 2, work, N, x, N) == 0, "G13 Chol+L21 dpotrs");
                    const double hpl = compute_hpl_backward_error(N, 2, sym, N, x, N, rhs, N);
                    CHECK(hpl <= 1.0, "G13 Chol forced L21 reuse HPL=%.5f", hpl);
                }
                if (saved_copy) {
                    setenv("OZAKI_BENCH_DISABLE_L21_REUSE", saved_copy, 1);
                    free(saved_copy);
                } else {
                    unsetenv("OZAKI_BENCH_DISABLE_L21_REUSE");
                }
            }
#endif
        }
        free(orig); free(work); free(sym); free(rhs); free(x);
    }
}

/* Apply a deterministic Householder reflection H = I - 2*v*v^T / ||v||^2 on left or right
 * of an N x N ColMajor matrix M (tight ld=N). Exact orthogonal transform (||H^T H - I|| < 1e-15). */
static void apply_householder_left(int N, double *M, const double *v, double beta) {
    for (int j = 0; j < N; ++j) {
        double *col = M + (size_t)j * (size_t)N;
        double dot = 0.0;
        for (int i = 0; i < N; ++i) dot += v[i] * col[i];
        const double s = beta * dot;
        for (int i = 0; i < N; ++i) col[i] -= s * v[i];
    }
}

static void apply_householder_right(int N, double *M, const double *v, double beta) {
    for (int i = 0; i < N; ++i) {
        double dot = 0.0;
        for (int j = 0; j < N; ++j) dot += M[(size_t)i + (size_t)j * (size_t)N] * v[j];
        const double s = beta * dot;
        for (int j = 0; j < N; ++j) M[(size_t)i + (size_t)j * (size_t)N] -= s * v[j];
    }
}

/* Construct an N x N matrix with exact 2-norm condition number kappa via 6 Householder
 * reflections: SPD A = Q * diag(sigma) * Q^T (is_spd=1), or general Q1 * diag(+-sigma) * Q2^T. */
static void fill_conditioned_matrix(
    int N, double *A, int lda, double kappa, uint64_t seed, int is_spd,
    int poison_upper, double *out_full) {
    double *M = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
    double *v = (double *)malloc((size_t)N * sizeof(double));
    CHECK(M && v, "conditioned matrix alloc");
    if (!M || !v) { free(M); free(v); return; }
    for (int i = 0; i < N; ++i) {
        const double frac = (N > 1) ? ((double)i / (double)(N - 1)) : 0.0;
        const double sig = pow(kappa, -frac);
        const double sgn = (!is_spd && (i & 1)) ? -1.0 : 1.0;
        M[(size_t)i + (size_t)i * (size_t)N] = sgn * sig;
    }
    g_rng = seed;
    for (int r = 0; r < 6; ++r) {
        double n2 = 0.0;
        for (int i = 0; i < N; ++i) {
            v[i] = rand_uniform(-1.0, 1.0);
            n2 += v[i] * v[i];
        }
        const double beta = 2.0 / n2;
        apply_householder_left(N, M, v, beta);
        if (is_spd) {
            apply_householder_right(N, M, v, beta);
        } else {
            double n2b = 0.0;
            for (int i = 0; i < N; ++i) {
                v[i] = rand_uniform(-1.0, 1.0);
                n2b += v[i] * v[i];
            }
            apply_householder_right(N, M, v, 2.0 / n2b);
        }
    }
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) {
            double val = is_spd
                ? 0.5 * (M[(size_t)i + (size_t)j * (size_t)N] + M[(size_t)j + (size_t)i * (size_t)N])
                : M[(size_t)i + (size_t)j * (size_t)N];
            if (out_full) out_full[(size_t)i + (size_t)j * (size_t)N] = val;
            if (is_spd && poison_upper && i < j) {
                A[(size_t)i + (size_t)j * (size_t)lda] =
                    make_nan_canary(0x14000000ULL + (uint64_t)j * 65536ULL + (uint64_t)i);
            } else {
                A[(size_t)i + (size_t)j * (size_t)lda] = val;
            }
        }
        for (int i = N; i < lda; ++i) {
            A[(size_t)i + (size_t)j * (size_t)lda] =
                make_nan_canary(0x14100000ULL + (uint64_t)j * 65536ULL + (uint64_t)i);
        }
    }
    free(v);
    free(M);
}

static void test_group14_wave3_iterative_refinement(ozaki_metal_ctx_t *ctx) {
    printf("[Group 14] Wave 3 Ozaki-II Iterative Refinement (dgesv_ir & dposv_ir, kappa=1e4..1e12)...\n");

    ozaki_ir_options_t ir_def;
    ozaki_ir_options_init(&ir_def);
    CHECK(ir_def.s_factor == 10 && ir_def.s_fallback == 16 && ir_def.max_iters == 10 &&
          fabs(ir_def.target_hpl_err - 0.01) < 1e-12 && ir_def.use_gpu_residual == 0,
          "G14 ir_options_init defaults");

    /* Validation & N=0/nrhs=0 */
    ozaki_ir_info_t ir_info;
    CHECK(ozaki_metal_dgesv_ir(ctx, 0, 2, NULL, 1, NULL, 1, &ir_def, &ir_info) == 0, "G14 dgesv_ir N=0");
    CHECK(ozaki_metal_dposv_ir(ctx, 4, 0, NULL, 4, NULL, 4, &ir_def, &ir_info) == 0, "G14 dposv_ir nrhs=0");
    {
        double a[16] = {1};
        ozaki_ir_options_t bad = ir_def;
        bad.s_factor = 7;
        CHECK(ozaki_metal_dgesv_ir(ctx, 4, 1, a, 4, a, 4, &bad, NULL) < 0, "G14 reject s_factor=7");
        CHECK(ozaki_metal_dgesv_ir(ctx, 4, 1, a, 4, a, 4, &ir_def, NULL) < 0, "G14 reject A==B overlap");
    }

    /* 1. Well-conditioned LU & Cholesky across s_factor = 9, 10, 11 (with padding & upper NaN canaries) */
    {
        const int N = 256, lda = 261, ldb = 263, nrhs = 3;
        const size_t a_bytes = (size_t)lda * (size_t)N * sizeof(double);
        const size_t b_bytes = (size_t)ldb * (size_t)nrhs * sizeof(double);
        double *A = (double *)malloc(a_bytes);
        double *A_snap = (double *)malloc(a_bytes);
        double *sym = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
        double *B = (double *)malloc(b_bytes);
        double *B_orig = (double *)malloc(b_bytes);
        CHECK(A && A_snap && sym && B && B_orig, "G14 well-cond allocs");
        if (A && A_snap && sym && B && B_orig) {
            fill_lu_matrix(N, A, lda, 0x14A01ULL, 1);
            memcpy(A_snap, A, a_bytes);
            fill_rhs(N, nrhs, B_orig, ldb, 0x14A02ULL);
            const int s_list[3] = {9, 10, 11};
            for (int si = 0; si < 3; ++si) {
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = s_list[si];
                iro.target_hpl_err = 0.005;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                memcpy(B, B_orig, b_bytes);
                const int rc = ozaki_metal_dgesv_ir(ctx, N, nrhs, A, lda, B, ldb, &iro, &ir_info);
                CHECK(rc == 0 && memcmp(A, A_snap, a_bytes) == 0 &&
                      check_padding_untouched(N, nrhs, B, B_orig, ldb),
                      "G14 dgesv_ir s=%d rc=%d A/pad untouched", s_list[si], rc);
                const double hpl = compute_hpl_backward_error(N, nrhs, A, lda, B, ldb, B_orig, ldb);
                CHECK(hpl <= 0.005 && ir_info.fell_back_full_s == 0 && ir_info.iterations >= 1,
                      "G14 dgesv_ir s=%d HPL=%.5f (reported=%.5f iters=%d fb=%d)",
                      s_list[si], hpl, ir_info.final_hpl_err, ir_info.iterations, ir_info.fell_back_full_s);
            }

            fill_spd_matrix(N, A, lda, 0x14C01ULL, 1, sym);
            memcpy(A_snap, A, a_bytes);
            for (int si = 0; si < 3; ++si) {
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = s_list[si];
                iro.target_hpl_err = 0.005;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                memcpy(B, B_orig, b_bytes);
                const int rc = ozaki_metal_dposv_ir(ctx, N, nrhs, A, lda, B, ldb, &iro, &ir_info);
                CHECK(rc == 0 && memcmp(A, A_snap, a_bytes) == 0 &&
                      check_padding_untouched(N, nrhs, B, B_orig, ldb),
                      "G14 dposv_ir s=%d rc=%d A(incl upper NaN)/pad untouched", s_list[si], rc);
                const double hpl = compute_hpl_backward_error(N, nrhs, sym, N, B, ldb, B_orig, ldb);
                CHECK(hpl <= 0.01 && ir_info.final_hpl_err <= 0.005 && ir_info.fell_back_full_s == 0,
                      "G14 dposv_ir s=%d HPL=%.5f (reported=%.5f iters=%d fb=%d)",
                      s_list[si], hpl, ir_info.final_hpl_err, ir_info.iterations, ir_info.fell_back_full_s);
            }
        }
        free(A); free(A_snap); free(sym); free(B); free(B_orig);
    }

    /* 2. Condition-number sweep: kappa = 1e4, 1e8, 1e12 (+ 1e13/s=8 for SPD fallback) */
    {
        const int N = 192, nrhs = 1;
        const size_t a_bytes = (size_t)N * (size_t)N * sizeof(double);
        const size_t b_bytes = (size_t)N * sizeof(double);
        double *A = (double *)malloc(a_bytes);
        double *full = (double *)malloc(a_bytes);
        double *B = (double *)malloc(b_bytes);
        double *B_orig = (double *)malloc(b_bytes);
        CHECK(A && full && B && B_orig, "G14 kappa allocs");
        if (A && full && B && B_orig) {
            fill_rhs(N, nrhs, B_orig, N, 0x14E01ULL);
            const double kappas[3] = {1e4, 1e8, 1e12};
            for (int ki = 0; ki < 3; ++ki) {
                const double kap = kappas[ki];
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = (kap >= 1e10) ? 9 : 10;
                iro.target_hpl_err = 0.005;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;

                /* General LU IR */
                fill_conditioned_matrix(N, A, N, kap, 0x14F00ULL + (uint64_t)ki, 0, 0, full);
                memcpy(B, B_orig, b_bytes);
                const int rc_lu = ozaki_metal_dgesv_ir(ctx, N, nrhs, A, N, B, N, &iro, &ir_info);
                const double hpl_lu = compute_hpl_backward_error(N, nrhs, full, N, B, N, B_orig, N);
                CHECK(rc_lu == 0 && hpl_lu <= 0.005,
                      "G14 dgesv_ir kappa=%.0e s=%d rc=%d HPL=%.5f iters=%d fb=%d",
                      kap, iro.s_factor, rc_lu, hpl_lu, ir_info.iterations, ir_info.fell_back_full_s);
                if (kap >= 1e12) {
                    CHECK(ir_info.fell_back_full_s == 1 && ir_info.used_s_factor == 16,
                          "G14 dgesv_ir kappa=1e12 triggered s=16 fallback (fb=%d used_s=%d)",
                          ir_info.fell_back_full_s, ir_info.used_s_factor);
                }

                /* SPD Cholesky IR (with poisoned strict upper NaN canaries) */
                fill_conditioned_matrix(N, A, N, kap, 0x15F00ULL + (uint64_t)ki, 1, 1, full);
                memcpy(B, B_orig, b_bytes);
                const int rc_ch = ozaki_metal_dposv_ir(ctx, N, nrhs, A, N, B, N, &iro, &ir_info);
                const double hpl_ch = compute_hpl_backward_error(N, nrhs, full, N, B, N, B_orig, N);
                CHECK(rc_ch == 0 && hpl_ch <= 0.005,
                      "G14 dposv_ir kappa=%.0e s=%d rc=%d HPL=%.5f iters=%d fb=%d",
                      kap, iro.s_factor, rc_ch, hpl_ch, ir_info.iterations, ir_info.fell_back_full_s);
            }

            /* Extreme SPD kappa=1e13 with s_factor=8 exercises Cholesky s=16 auto-fallback */
            {
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = 8;
                iro.target_hpl_err = 0.005;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                fill_conditioned_matrix(N, A, N, 1e13, 0x16F00ULL, 1, 1, full);
                memcpy(B, B_orig, b_bytes);
                const int rc_ch = ozaki_metal_dposv_ir(ctx, N, nrhs, A, N, B, N, &iro, &ir_info);
                const double hpl_ch = compute_hpl_backward_error(N, nrhs, full, N, B, N, B_orig, N);
                CHECK(rc_ch == 0 && hpl_ch <= 0.005 && ir_info.fell_back_full_s == 1 &&
                      ir_info.used_s_factor == 16,
                      "G14 dposv_ir kappa=1e13 s=8 auto-fallback rc=%d HPL=%.5f fb=%d used_s=%d",
                      rc_ch, hpl_ch, ir_info.fell_back_full_s, ir_info.used_s_factor);
            }
        }
        free(A); free(full); free(B); free(B_orig);
    }

    /* 3. Truly singular & truly non-SPD return exact info > 0 leaving A & B untouched */
    {
        const int N = 128;
        double *A = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
        double *B = (double *)malloc((size_t)N * sizeof(double));
        double *B_snap = (double *)malloc((size_t)N * sizeof(double));
        CHECK(A && B && B_snap, "G14 sing/non-spd allocs");
        if (A && B && B_snap) {
            fill_rhs(N, 1, B_snap, N, 0x14999ULL);
            /* Singular LU: diagonal 2.0 except zero column 70 */
            for (int i = 0; i < N; ++i) A[(size_t)i + (size_t)i * (size_t)N] = (i == 70) ? 0.0 : 2.0;
            memcpy(B, B_snap, (size_t)N * sizeof(double));
            ozaki_ir_options_t iro;
            ozaki_ir_options_init(&iro);
            iro.solver_opts.nb = 64;
            iro.solver_opts.gpu_min_trailing = 32;
            const int rc_s = ozaki_metal_dgesv_ir(ctx, N, 1, A, N, B, N, &iro, &ir_info);
            CHECK(rc_s == 71 && memcmp(B, B_snap, (size_t)N * sizeof(double)) == 0,
                  "G14 dgesv_ir singular info=%d (expected 71) B untouched", rc_s);

            /* Non-SPD Cholesky: diagonal 2.0 except -3.0 at (85, 85) */
            A[70 + 70u * (size_t)N] = 2.0;
            A[85 + 85u * (size_t)N] = -3.0;
            memcpy(B, B_snap, (size_t)N * sizeof(double));
            const int rc_n = ozaki_metal_dposv_ir(ctx, N, 1, A, N, B, N, &iro, &ir_info);
            CHECK(rc_n == 86 && memcmp(B, B_snap, (size_t)N * sizeof(double)) == 0,
                  "G14 dposv_ir non-SPD info=%d (expected 86) B untouched", rc_n);
        }
        free(A); free(B); free(B_snap);
    }

    /* 4. Parallel blocked NEON small-nrhs triangular solve (N=523 >= 512, nrhs=1,3,8, ldb>N) */
    {
        const int N = 523, lda = 531, ldb = 539;
        const int nrhs_cases[3] = {1, 3, 8};
        double *A = (double *)malloc((size_t)lda * (size_t)N * sizeof(double));
        double *sym = (double *)calloc((size_t)lda * (size_t)N, sizeof(double));
        double *B = (double *)malloc((size_t)ldb * 8u * sizeof(double));
        double *B_orig = (double *)malloc((size_t)ldb * 8u * sizeof(double));
        CHECK(A && sym && B && B_orig, "G14 fast small-nrhs TRSM allocs");
        if (A && sym && B && B_orig) {
            fill_rhs(N, 8, B_orig, ldb, 0x14FA57ULL);
            for (int c = 0; c < 8; ++c) {
                for (int i = N; i < ldb; ++i) {
                    B_orig[(size_t)c * (size_t)ldb + (size_t)i] = make_nan_canary((size_t)c * 997u + (size_t)i);
                }
            }
            for (int ci = 0; ci < 3; ++ci) {
                const int nrhs = nrhs_cases[ci];
                const size_t b_bytes = (size_t)ldb * (size_t)nrhs * sizeof(double);
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = 10;
                iro.target_hpl_err = 0.005;
                iro.solver_opts.nb = 128;
                iro.solver_opts.gpu_min_trailing = 64;

                /* LU IR (fast_trsm_left_lower unit + fast_trsm_left_upper + 4-col GEMV residual) */
                fill_lu_matrix(N, A, lda, 0x14B00ULL + (uint64_t)ci, 0);
                memcpy(B, B_orig, b_bytes);
                const int rc_lu = ozaki_metal_dgesv_ir(ctx, N, nrhs, A, lda, B, ldb, &iro, &ir_info);
                const double hpl_lu = compute_hpl_backward_error(N, nrhs, A, lda, B, ldb, B_orig, ldb);
                int pad_ok = 1;
                for (int c = 0; c < nrhs && pad_ok; ++c) {
                    for (int i = N; i < ldb; ++i) {
                        const size_t pos = (size_t)c * (size_t)ldb + (size_t)i;
                        if (memcmp(&B[pos], &B_orig[pos], sizeof(double)) != 0) pad_ok = 0;
                    }
                }
                CHECK(rc_lu == 0 && pad_ok && hpl_lu <= 0.01 && ir_info.final_hpl_err <= 0.005,
                      "G14 fast-TRSM dgesv_ir N=523 nrhs=%d rc=%d pad=%d HPL=%.5f rep=%.5f",
                      nrhs, rc_lu, pad_ok, hpl_lu, ir_info.final_hpl_err);

                /* Cholesky IR (fast_trsm_left_lower non-unit + fast_trsm_left_lower_trans + poisoned upper) */
                fill_spd_matrix(N, A, lda, 0x14C00ULL + (uint64_t)ci, 1, sym);
                memcpy(B, B_orig, b_bytes);
                const int rc_ch = ozaki_metal_dposv_ir(ctx, N, nrhs, A, lda, B, ldb, &iro, &ir_info);
                const double hpl_ch = compute_hpl_backward_error(N, nrhs, sym, N, B, ldb, B_orig, ldb);
                pad_ok = 1;
                for (int c = 0; c < nrhs && pad_ok; ++c) {
                    for (int i = N; i < ldb; ++i) {
                        const size_t pos = (size_t)c * (size_t)ldb + (size_t)i;
                        if (memcmp(&B[pos], &B_orig[pos], sizeof(double)) != 0) pad_ok = 0;
                    }
                }
                CHECK(rc_ch == 0 && pad_ok && hpl_ch <= 0.01 && ir_info.final_hpl_err <= 0.005,
                      "G14 fast-TRSM dposv_ir N=523 nrhs=%d rc=%d pad=%d HPL=%.5f rep=%.5f",
                      nrhs, rc_ch, pad_ok, hpl_ch, ir_info.final_hpl_err);
            }
        }
        free(A); free(sym); free(B); free(B_orig);
    }

    /* 5. Split right-side laswp + overlap_u12_strip path (N=1536, nb=256 => n_right=1024,
     *    128B aligned) — verify full-pivot LU HPL accuracy & exact singular info > 0. */
    {
        const int N = 1536;
        size_t a_bytes = 0;
        double *A = alloc_page_aligned_f64((size_t)N * (size_t)N, &a_bytes);
        double *A_orig = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        double *B = (double *)malloc((size_t)N * 2u * sizeof(double));
        double *B_orig = (double *)malloc((size_t)N * 2u * sizeof(double));
        int *ipiv = (int *)malloc((size_t)N * sizeof(int));
        CHECK(A && A_orig && B && B_orig && ipiv, "G14 split-laswp N=1536 allocs");
        if (A && A_orig && B && B_orig && ipiv) {
            fill_lu_matrix(N, A_orig, N, 0x153601ULL, 0);
            memcpy(A, A_orig, (size_t)N * (size_t)N * sizeof(double));
            fill_rhs(N, 2, B_orig, N, 0x153602ULL);
            memcpy(B, B_orig, (size_t)N * 2u * sizeof(double));

            ozaki_solver_options_t opt;
            ozaki_solver_options_init(&opt);
            opt.nb = 256;
            opt.s = 16;
            opt.lookahead = 1;
            opt.gpu_min_trailing = 128;
            opt.trailing_backend = OZAKI_BACKEND_METAL;
            ozaki_solver_profile_t prof;
            const int info = ozaki_metal_dgetrf(ctx, N, A, N, ipiv, &opt, &prof);
            const int s_rc = (info == 0) ? ozaki_dgetrs(N, 2, A, N, ipiv, B, N) : -1;
            const double hpl = (s_rc == 0)
                ? compute_hpl_backward_error(N, 2, A_orig, N, B, N, B_orig, N) : 999.0;
            CHECK(info == 0 && s_rc == 0 && hpl <= 0.01 && prof.trailing_gpu_calls >= 2,
                  "G14 split-laswp LU N=1536 info=%d s_rc=%d HPL=%.5f gpu=%d",
                  info, s_rc, hpl, prof.trailing_gpu_calls);

            /* Singular column 600 inside overlapped lookahead region */
            memcpy(A, A_orig, (size_t)N * (size_t)N * sizeof(double));
            memset(A + 600u * (size_t)N, 0, (size_t)N * sizeof(double));
            const int info_s = ozaki_metal_dgetrf(ctx, N, A, N, ipiv, &opt, &prof);
            CHECK(info_s == 601, "G14 split-laswp singular N=1536 info=%d (expected 601)", info_s);

            /* Pipelined GPU-assisted U12_right TRSM (modes 1=1:1 and 2=3:1) */
            const char *prev_u12 = getenv("OZAKI_LU_GPU_U12");
            const char *prev_min_n = getenv("OZAKI_LU_GPU_U12_MIN_N");
            char saved_u12[32] = {0}, saved_min_n[32] = {0};
            if (prev_u12) snprintf(saved_u12, sizeof(saved_u12), "%s", prev_u12);
            if (prev_min_n) snprintf(saved_min_n, sizeof(saved_min_n), "%s", prev_min_n);
            setenv("OZAKI_LU_GPU_U12_MIN_N", "1024", 1);
            const char *modes[2] = {"1", "2"};
            for (int mi = 0; mi < 2; ++mi) {
                setenv("OZAKI_LU_GPU_U12", modes[mi], 1);
                memcpy(A, A_orig, (size_t)N * (size_t)N * sizeof(double));
                memcpy(B, B_orig, (size_t)N * 2u * sizeof(double));
                const int info_u = ozaki_metal_dgetrf(ctx, N, A, N, ipiv, &opt, &prof);
                const int s_u = (info_u == 0) ? ozaki_dgetrs(N, 2, A, N, ipiv, B, N) : -1;
                const double hpl_u = (s_u == 0)
                    ? compute_hpl_backward_error(N, 2, A_orig, N, B, N, B_orig, N) : 999.0;
                CHECK(info_u == 0 && s_u == 0 && hpl_u <= 0.01 && prof.trailing_gpu_calls >= 3,
                      "G14 gpu-u12 mode=%s LU N=1536 info=%d s_rc=%d HPL=%.5f gpu=%d",
                      modes[mi], info_u, s_u, hpl_u, prof.trailing_gpu_calls);
            }
            if (prev_u12) setenv("OZAKI_LU_GPU_U12", saved_u12, 1);
            else unsetenv("OZAKI_LU_GPU_U12");
            if (prev_min_n) setenv("OZAKI_LU_GPU_U12_MIN_N", saved_min_n, 1);
            else unsetenv("OZAKI_LU_GPU_U12_MIN_N");
        }
        free(A); free(A_orig); free(B); free(B_orig); free(ipiv);
    }

    /* 6. Large N=2048 dgetrs & dpotrs fast_trsm_team contiguous col-streamed path (nrhs=1, 3) */
    {
        const int N = 2048;
        const int max_nrhs = 3;
        double *LU = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
        double *L  = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
        double *X_true = (double *)malloc((size_t)N * (size_t)max_nrhs * sizeof(double));
        double *B = (double *)malloc((size_t)N * (size_t)max_nrhs * sizeof(double));
        double *Y = (double *)malloc((size_t)N * (size_t)max_nrhs * sizeof(double));
        int *ipiv = (int *)malloc((size_t)N * sizeof(int));
        CHECK(LU && L && X_true && B && Y && ipiv, "G14 N=2048 fast_trsm allocs");
        if (LU && L && X_true && B && Y && ipiv) {
            uint64_t rng = 0x2048F00DULL;
            const double inv_n = 1.0 / (double)N;
            for (int j = 0; j < N; ++j) {
                ipiv[j] = j;
                for (int i = 0; i < N; ++i) {
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    const double v = ((double)((int64_t)(rng >> 33) - (1LL << 30)) / (double)(1LL << 30)) * inv_n;
                    LU[(size_t)j * (size_t)N + (size_t)i] = (i == j) ? 2.5 : v;
                    if (i > j) L[(size_t)j * (size_t)N + (size_t)i] = v;
                    else if (i == j) L[(size_t)j * (size_t)N + (size_t)i] = 2.5;
                }
            }
            /* Add nontrivial pivots across panels */
            for (int i = 0; i < N; i += 37) {
                ipiv[i] = (i + 503 < N) ? (i + 503) : i;
            }
            fill_rhs(N, max_nrhs, X_true, N, 0x2048BEEFULL);
            const int nrhs_list[2] = {1, 3};
            for (int ci = 0; ci < 2; ++ci) {
                const int nrhs = nrhs_list[ci];
                /* Build B = P^T * L_unit * U * X_true, then solve with ozaki_dgetrs */
                for (int c = 0; c < nrhs; ++c) {
                    const double *xc = X_true + (size_t)c * (size_t)N;
                    double *yc = Y + (size_t)c * (size_t)N;
                    double *bc = B + (size_t)c * (size_t)N;
                    memset(yc, 0, (size_t)N * sizeof(double));
                    for (int j = 0; j < N; ++j) {
                        const double xj = xc[j];
                        const double *col = LU + (size_t)j * (size_t)N;
                        for (int i = 0; i <= j; ++i) yc[i] += col[i] * xj;
                    }
                    memcpy(bc, yc, (size_t)N * sizeof(double));
                    for (int j = 0; j < N; ++j) {
                        const double yj = yc[j];
                        const double *col = LU + (size_t)j * (size_t)N;
                        for (int i = j + 1; i < N; ++i) bc[i] += col[i] * yj;
                    }
                    for (int i = N - 1; i >= 0; --i) {
                        const int p = ipiv[i];
                        if (p != i) {
                            const double tmp = bc[i];
                            bc[i] = bc[p];
                            bc[p] = tmp;
                        }
                    }
                }
                const int rc_lu = ozaki_dgetrs(N, nrhs, LU, N, ipiv, B, N);
                double max_err_lu = 0.0;
                for (int k = 0; k < N * nrhs; ++k) {
                    const double e = fabs(B[k] - X_true[k]);
                    if (e > max_err_lu) max_err_lu = e;
                }
                CHECK(rc_lu == 0 && max_err_lu < 1e-12,
                      "G14 N=2048 dgetrs nrhs=%d rc=%d max_err=%.3e", nrhs, rc_lu, max_err_lu);

                /* Build B = L * L^T * X_true, then solve with ozaki_dpotrs */
                for (int c = 0; c < nrhs; ++c) {
                    const double *xc = X_true + (size_t)c * (size_t)N;
                    double *yc = Y + (size_t)c * (size_t)N;
                    double *bc = B + (size_t)c * (size_t)N;
                    for (int j = 0; j < N; ++j) {
                        const double *col = L + (size_t)j * (size_t)N;
                        double s = 0.0;
                        for (int i = j; i < N; ++i) s += col[i] * xc[i];
                        yc[j] = s;
                    }
                    memset(bc, 0, (size_t)N * sizeof(double));
                    for (int j = 0; j < N; ++j) {
                        const double yj = yc[j];
                        const double *col = L + (size_t)j * (size_t)N;
                        for (int i = j; i < N; ++i) bc[i] += col[i] * yj;
                    }
                }
                const int rc_ch = ozaki_dpotrs(N, nrhs, L, N, B, N);
                double max_err_ch = 0.0;
                for (int k = 0; k < N * nrhs; ++k) {
                    const double e = fabs(B[k] - X_true[k]);
                    if (e > max_err_ch) max_err_ch = e;
                }
                CHECK(rc_ch == 0 && max_err_ch < 1e-12,
                      "G14 N=2048 dpotrs nrhs=%d rc=%d max_err=%.3e", nrhs, rc_ch, max_err_ch);
            }
        }
        free(LU); free(L); free(X_true); free(B); free(Y); free(ipiv);
    }
}

typedef struct {
    const char *name;
    char *saved;
} saved_env_var_t;

static void restore_env_vars(saved_env_var_t *vars, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (vars[i].saved) {
            setenv(vars[i].name, vars[i].saved, 1);
            free(vars[i].saved);
            vars[i].saved = NULL;
        } else {
            unsetenv(vars[i].name);
        }
    }
}

static void test_group15_round4_guarded_trtri_ir(ozaki_metal_ctx_t *ctx) {
    printf("[Group 15] Round 4 Guarded TRTRI + IR (LU Sched A+/B, Chol exposed-only, kappa=1e4..1e13, s=16 non-TRTRI fallback)...\n");

    saved_env_var_t env_save[] = {
        {"OZAKI_LU_TRTRI", NULL},
        {"OZAKI_LU_TRTRI_COND", NULL},
        {"OZAKI_LU_TRTRI_SCHED", NULL},
        {"OZAKI_LU_TRTRI_MIN_N", NULL},
        {"OZAKI_LU_TRTRI_STRIP", NULL},
        {"OZAKI_LU_SPLIT_LASWP", NULL},
        {"OZAKI_TRTRI_COND_LIMIT", NULL},
        {"OZAKI_TRTRI_S_BUMP", NULL},
        {"OZAKI_CHOL_TRTRI", NULL},
        {"OZAKI_CHOL_TRTRI_COND", NULL},
        {"OZAKI_CHOL_TRTRI_MIN_M", NULL},
        {"OZAKI_CHOL_TRTRI_S_BUMP", NULL},
    };
    const size_t n_env = sizeof(env_save) / sizeof(env_save[0]);
    for (size_t i = 0; i < n_env; ++i) {
        const char *v = getenv(env_save[i].name);
        if (v) env_save[i].saved = strdup(v);
    }

    /* 1. Well-conditioned DGESV_IR (N=512, nb=64) across Schedules A+, B, auto & s=8,9,10 */
    {
        const int N = 512, lda = 517, ldb = 523, nrhs = 3;
        const size_t a_bytes = (size_t)lda * (size_t)N * sizeof(double);
        const size_t b_bytes = (size_t)ldb * (size_t)nrhs * sizeof(double);
        double *A = (double *)malloc(a_bytes);
        double *A_snap = (double *)malloc(a_bytes);
        double *B = (double *)malloc(b_bytes);
        double *B_orig = (double *)malloc(b_bytes);
        CHECK(A && A_snap && B && B_orig, "G15 LU IR allocs");
        if (A && A_snap && B && B_orig) {
            fill_lu_matrix(N, A, lda, 0x15A001ULL, 0);
            memcpy(A_snap, A, a_bytes);
            fill_rhs(N, nrhs, B_orig, ldb, 0x15A002ULL);

            setenv("OZAKI_LU_TRTRI", "auto", 1);
            setenv("OZAKI_LU_TRTRI_MIN_N", "128", 1);
            setenv("OZAKI_TRTRI_COND_LIMIT", "1e4", 1);

            const char *scheds[4] = {"a", "b", "hybrid", "auto"};
            const int s_vals[3] = {8, 9, 10};
            for (int sc = 0; sc < 4; ++sc) {
                setenv("OZAKI_LU_TRTRI_SCHED", scheds[sc], 1);
                for (int si = 0; si < 3; ++si) {
                    ozaki_ir_options_t iro;
                    ozaki_ir_options_init(&iro);
                    iro.s_factor = s_vals[si];
                    iro.target_hpl_err = 0.005;
                    iro.solver_opts.nb = 64;
                    iro.solver_opts.gpu_min_trailing = 32;
                    memcpy(B, B_orig, b_bytes);

                    ozaki_solver_trtri_reset_stats_for_test();
                    ozaki_ir_info_t info;
                    const int rc = ozaki_metal_dgesv_ir(ctx, N, nrhs, A, lda, B, ldb, &iro, &info);
                    uint64_t att = 0, acc = 0, rej = 0;
                    ozaki_solver_trtri_stats_for_test(&att, &acc, &rej);

                    const double hpl = compute_hpl_backward_error(N, nrhs, A, lda, B, ldb, B_orig, ldb);
                    CHECK(rc == 0 && memcmp(A, A_snap, a_bytes) == 0 &&
                          check_padding_untouched(N, nrhs, B, B_orig, ldb),
                          "G15 DGESV_IR sched=%s s=%d rc=%d A/pad untouched", scheds[sc], s_vals[si], rc);
                    CHECK(att > 0 && acc > 0 && rej == 0,
                          "G15 DGESV_IR sched=%s s=%d expected TRTRI accepted (att=%llu acc=%llu rej=%llu)",
                          scheds[sc], s_vals[si], (unsigned long long)att,
                          (unsigned long long)acc, (unsigned long long)rej);
                    CHECK(hpl <= 0.005 && info.fell_back_full_s == 0,
                          "G15 DGESV_IR sched=%s s=%d HPL=%.5f iters=%d fb=%d",
                          scheds[sc], s_vals[si], hpl, info.iterations, info.fell_back_full_s);
                }
            }
        }
        free(A); free(A_snap); free(B); free(B_orig);
    }

    /* 2. Ill-conditioned DGESV_IR (kappa=1e4, 1e8, 1e12) + forced guard rejection +
     *    explicit verification that s=16 fallback NEVER attempts TRTRI! */
    {
        const int N = 384, nrhs = 1;
        const size_t a_bytes = (size_t)N * (size_t)N * sizeof(double);
        const size_t b_bytes = (size_t)N * sizeof(double);
        double *A = (double *)malloc(a_bytes);
        double *full = (double *)malloc(a_bytes);
        double *B = (double *)malloc(b_bytes);
        double *B_orig = (double *)malloc(b_bytes);
        CHECK(A && full && B && B_orig, "G15 LU ill-cond allocs");
        if (A && full && B && B_orig) {
            fill_rhs(N, nrhs, B_orig, N, 0x15B001ULL);
            setenv("OZAKI_LU_TRTRI", "auto", 1);
            setenv("OZAKI_LU_TRTRI_MIN_N", "128", 1);
            setenv("OZAKI_LU_TRTRI_SCHED", "a", 1);
            setenv("OZAKI_TRTRI_COND_LIMIT", "1e4", 1);

            const double kappas[3] = {1e4, 1e8, 1e12};
            for (int ki = 0; ki < 3; ++ki) {
                fill_conditioned_matrix(N, A, N, kappas[ki], 0x15B100ULL + (uint64_t)ki, 0, 0, full);
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = 8;
                iro.s_fallback = 16;
                iro.target_hpl_err = 0.01;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                memcpy(B, B_orig, b_bytes);

                ozaki_ir_info_t info;
                const int rc = ozaki_metal_dgesv_ir(ctx, N, nrhs, A, N, B, N, &iro, &info);
                const double hpl = compute_hpl_backward_error(N, nrhs, full, N, B, N, B_orig, N);
                CHECK(rc == 0 && hpl <= 0.01,
                      "G15 DGESV_IR+TRTRI kappa=%.0e rc=%d HPL=%.5f iters=%d fb=%d",
                      kappas[ki], rc, hpl, info.iterations, info.fell_back_full_s);
            }

            /* Guard rejection test: tight cond limit forces TRTRI rejection -> seamless TRSM fallback */
            fill_lu_matrix(N, A, N, 0x15B200ULL, 1); /* HPL uniform [-0.5, 0.5] -> cond(L11) >> 2 */
            setenv("OZAKI_TRTRI_COND_LIMIT", "1.5", 1);
            for (int sc = 0; sc < 2; ++sc) {
                setenv("OZAKI_LU_TRTRI_SCHED", sc == 0 ? "a" : "b", 1);
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = 9;
                iro.target_hpl_err = 0.005;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                memcpy(B, B_orig, b_bytes);

                ozaki_solver_trtri_reset_stats_for_test();
                ozaki_ir_info_t info;
                const int rc = ozaki_metal_dgesv_ir(ctx, N, nrhs, A, N, B, N, &iro, &info);
                uint64_t att = 0, acc = 0, rej = 0;
                ozaki_solver_trtri_stats_for_test(&att, &acc, &rej);
                const double hpl = compute_hpl_backward_error(N, nrhs, A, N, B, N, B_orig, N);
                CHECK(rc == 0 && att > 0 && rej == att && acc == 0 && hpl <= 0.005,
                      "G15 LU TRTRI guard-reject sched=%s rc=%d att=%llu acc=%llu rej=%llu HPL=%.5f",
                      sc == 0 ? "a" : "b", rc, (unsigned long long)att,
                      (unsigned long long)acc, (unsigned long long)rej, hpl);
            }

            /* Prove s_fallback=16 disables TRTRI unconditionally even if OZAKI_LU_TRTRI=1! */
            setenv("OZAKI_LU_TRTRI", "1", 1);
            setenv("OZAKI_TRTRI_COND_LIMIT", "1e4", 1);
            setenv("OZAKI_LU_TRTRI_COND", "1e4", 1);
            setenv("OZAKI_LU_TRTRI_SCHED", "a", 1);
            fill_conditioned_matrix(N, A, N, 1e12, 0x15B300ULL, 0, 0, full);

            /* Count attempts in a single s=8 dgetrf pass first */
            double *A_tmp = (double *)malloc(a_bytes);
            int *ip_tmp = (int *)malloc((size_t)N * sizeof(int));
            if (A_tmp && ip_tmp) {
                memcpy(A_tmp, A, a_bytes);
                ozaki_solver_options_t s8opt;
                ozaki_solver_options_init(&s8opt);
                s8opt.s = 8;
                s8opt.nb = 64;
                s8opt.gpu_min_trailing = 32;
                ozaki_solver_trtri_reset_stats_for_test();
                (void)ozaki_metal_dgetrf(ctx, N, A_tmp, N, ip_tmp, &s8opt, NULL);
                uint64_t s8_att = 0;
                ozaki_solver_trtri_stats_for_test(&s8_att, NULL, NULL);

                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = 8;
                iro.s_fallback = 16;
                iro.target_hpl_err = 0.005;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                memcpy(B, B_orig, b_bytes);

                ozaki_solver_trtri_reset_stats_for_test();
                ozaki_ir_info_t info;
                const int rc = ozaki_metal_dgesv_ir(ctx, N, nrhs, A, N, B, N, &iro, &info);
                uint64_t ir_att = 0;
                ozaki_solver_trtri_stats_for_test(&ir_att, NULL, NULL);
                const double hpl = compute_hpl_backward_error(N, nrhs, full, N, B, N, B_orig, N);
                CHECK(rc == 0 && info.fell_back_full_s == 1 && info.used_s_factor == 16 &&
                      hpl <= 0.005 && s8_att > 0 && ir_att == s8_att,
                      "G15 DGESV_IR s=16 fallback had 0 TRTRI attempts (rc=%d fb=%d HPL=%.5f s8_att=%llu ir_att=%llu)",
                      rc, info.fell_back_full_s, hpl, (unsigned long long)s8_att, (unsigned long long)ir_att);

                /* Direct s=16 dgetrf with OZAKI_LU_TRTRI=auto MUST have 0 TRTRI attempts! */
                setenv("OZAKI_LU_TRTRI", "auto", 1);
                memcpy(A_tmp, A, a_bytes);
                s8opt.s = 16;
                ozaki_solver_trtri_reset_stats_for_test();
                const int drc = ozaki_metal_dgetrf(ctx, N, A_tmp, N, ip_tmp, &s8opt, NULL);
                uint64_t auto16_att = 0;
                ozaki_solver_trtri_stats_for_test(&auto16_att, NULL, NULL);
                CHECK(drc == 0 && auto16_att == 0,
                      "G15 direct dgetrf s=16 auto has 0 TRTRI attempts (rc=%d att=%llu)",
                      drc, (unsigned long long)auto16_att);

                /* Direct s=16 dgetrf with explicit OZAKI_LU_TRTRI=1:
                 * 1. Ultra-strict cond=100 accepts diagonally dominant L11 (cond_inf < 100) with HPL <= 0.005.
                 * 2. Explicit cond=1e5 accepts dense GEPP L11 (cond_inf ~ 800) with HPL <= 0.005. */
                setenv("OZAKI_LU_TRTRI", "1", 1);
                setenv("OZAKI_LU_TRTRI_COND", "100.0", 1);
                fill_lu_matrix(N, A_tmp, N, 0x15B400ULL, 0);
                for (int i = 0; i < N; ++i) A_tmp[(size_t)i + (size_t)i * (size_t)N] += 64.0;
                memcpy(full, A_tmp, a_bytes);
                memcpy(B, B_orig, b_bytes);
                ozaki_solver_trtri_reset_stats_for_test();
                const int drc1 = ozaki_metal_dgetrf(ctx, N, A_tmp, N, ip_tmp, &s8opt, NULL);
                uint64_t optin_att = 0, optin_acc = 0;
                ozaki_solver_trtri_stats_for_test(&optin_att, &optin_acc, NULL);
                CHECK(drc1 == 0 && optin_att > 0 && optin_acc == optin_att,
                      "G15 direct dgetrf s=16 opt-in TRTRI cond=100 diag-dom (rc=%d att=%llu acc=%llu)",
                      drc1, (unsigned long long)optin_att, (unsigned long long)optin_acc);
                if (drc1 == 0) {
                    CHECK(ozaki_dgetrs(N, nrhs, A_tmp, N, ip_tmp, B, N) == 0, "G15 direct s=16 dgetrs");
                    const double hpl16 = compute_hpl_backward_error(N, nrhs, full, N, B, N, B_orig, N);
                    CHECK(hpl16 <= 0.01, "G15 direct dgetrf s=16 opt-in TRTRI cond=100 HPL=%.5f", hpl16);
                }

                setenv("OZAKI_LU_TRTRI_COND", "1e5", 1);
                fill_lu_matrix(N, A_tmp, N, 0x15B400ULL, 0);
                memcpy(full, A_tmp, a_bytes);
                memcpy(B, B_orig, b_bytes);
                ozaki_solver_trtri_reset_stats_for_test();
                const int drc2 = ozaki_metal_dgetrf(ctx, N, A_tmp, N, ip_tmp, &s8opt, NULL);
                optin_att = 0; optin_acc = 0;
                ozaki_solver_trtri_stats_for_test(&optin_att, &optin_acc, NULL);
                CHECK(drc2 == 0 && optin_att > 0 && optin_acc > 0,
                      "G15 direct dgetrf s=16 opt-in TRTRI cond=1e5 GEPP (rc=%d att=%llu acc=%llu)",
                      drc2, (unsigned long long)optin_att, (unsigned long long)optin_acc);
                if (drc2 == 0) {
                    CHECK(ozaki_dgetrs(N, nrhs, A_tmp, N, ip_tmp, B, N) == 0, "G15 direct s=16 GEPP dgetrs");
                    const double hpl16b = compute_hpl_backward_error(N, nrhs, full, N, B, N, B_orig, N);
                    CHECK(hpl16b <= 0.005, "G15 direct dgetrf s=16 opt-in TRTRI cond=1e5 HPL=%.5f", hpl16b);
                }
            }
            free(A_tmp);
            free(ip_tmp);
        }
        free(A); free(full); free(B); free(B_orig);
    }

    /* 3. Cholesky DPOSV_IR + exposed-only TRTRI (upper NaN canaries, kappa=1e4..1e13, s=16 fallback) */
    {
        const int N = 512, lda = 519, ldb = 521, nrhs = 2;
        const size_t a_bytes = (size_t)lda * (size_t)N * sizeof(double);
        const size_t b_bytes = (size_t)ldb * (size_t)nrhs * sizeof(double);
        double *A = (double *)malloc(a_bytes);
        double *A_snap = (double *)malloc(a_bytes);
        double *sym = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
        double *B = (double *)malloc(b_bytes);
        double *B_orig = (double *)malloc(b_bytes);
        CHECK(A && A_snap && sym && B && B_orig, "G15 Chol IR allocs");
        if (A && A_snap && sym && B && B_orig) {
            fill_spd_matrix(N, A, lda, 0x15C001ULL, 1, sym);
            memcpy(A_snap, A, a_bytes);
            fill_rhs(N, nrhs, B_orig, ldb, 0x15C002ULL);

            setenv("OZAKI_CHOL_TRTRI", "auto", 1);
            setenv("OZAKI_CHOL_TRTRI_MIN_M", "128", 1);
            setenv("OZAKI_TRTRI_COND_LIMIT", "1e4", 1);

            const int s_vals[3] = {8, 9, 10};
            for (int si = 0; si < 3; ++si) {
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = s_vals[si];
                iro.target_hpl_err = 0.01;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                iro.solver_opts.lookahead = 1;
                memcpy(B, B_orig, b_bytes);

                ozaki_solver_trtri_reset_stats_for_test();
                ozaki_ir_info_t info;
                const int rc = ozaki_metal_dposv_ir(ctx, N, nrhs, A, lda, B, ldb, &iro, &info);
                uint64_t att = 0, acc = 0, rej = 0;
                ozaki_solver_trtri_stats_for_test(&att, &acc, &rej);
                const double hpl = compute_hpl_backward_error(N, nrhs, sym, N, B, ldb, B_orig, ldb);
                CHECK(rc == 0 && memcmp(A, A_snap, a_bytes) == 0 &&
                      check_padding_untouched(N, nrhs, B, B_orig, ldb),
                      "G15 DPOSV_IR s=%d rc=%d A(upper NaN)/pad untouched", s_vals[si], rc);
                /* Only exposed Step-0 / Serial panels should use TRTRI (strictly < 7 total panels!). */
                CHECK(att >= 1 && att < 6 && acc == att && rej == 0,
                      "G15 DPOSV_IR s=%d exposed-only TRTRI (att=%llu acc=%llu rej=%llu)",
                      s_vals[si], (unsigned long long)att,
                      (unsigned long long)acc, (unsigned long long)rej);
                CHECK(hpl <= 0.01 && info.fell_back_full_s == 0,
                      "G15 DPOSV_IR s=%d HPL=%.5f iters=%d fb=%d",
                      s_vals[si], hpl, info.iterations, info.fell_back_full_s);
            }

            /* Direct dpotrf (s=16) with OZAKI_CHOL_TRTRI=1 preserves strict upper NaN canaries bit-exact! */
            {
                double *A_work = (double *)malloc(a_bytes);
                if (A_work) {
                    memcpy(A_work, A_snap, a_bytes);
                    memcpy(B, B_orig, b_bytes);
                    setenv("OZAKI_CHOL_TRTRI", "1", 1);
                    setenv("OZAKI_CHOL_TRTRI_COND", "100.0", 1);
                    ozaki_solver_options_t copt;
                    ozaki_solver_options_init(&copt);
                    copt.s = 16;
                    copt.nb = 64;
                    copt.gpu_min_trailing = 32;
                    copt.lookahead = 1;
                    ozaki_solver_trtri_reset_stats_for_test();
                    const int rc = ozaki_metal_dpotrf(ctx, N, A_work, lda, &copt, NULL);
                    uint64_t att = 0, acc = 0;
                    ozaki_solver_trtri_stats_for_test(&att, &acc, NULL);
                    CHECK(rc == 0 && att >= 1 && acc >= 1 &&
                          check_strict_upper_untouched(N, A_work, A_snap, lda) &&
                          check_padding_untouched(N, N, A_work, A_snap, lda),
                          "G15 direct dpotrf s=16 TRTRI upper NaN bit-exact (rc=%d att=%llu acc=%llu)",
                          rc, (unsigned long long)att, (unsigned long long)acc);
                    if (rc == 0) {
                        CHECK(ozaki_dpotrs(N, nrhs, A_work, lda, B, ldb) == 0, "G15 direct dpotrf dpotrs");
                        const double hpl = compute_hpl_backward_error(N, nrhs, sym, N, B, ldb, B_orig, ldb);
                        CHECK(hpl <= 0.01, "G15 direct dpotrf s=16 TRTRI HPL=%.5f", hpl);
                    }
                    free(A_work);
                }
            }
        }
        free(A); free(A_snap); free(sym); free(B); free(B_orig);
    }

    /* 4. Ill-conditioned SPD DPOSV_IR (kappa=1e4, 1e8, 1e12, 1e13) + guard rejection + s=16 fallback */
    {
        const int N = 256, nrhs = 1;
        const size_t a_bytes = (size_t)N * (size_t)N * sizeof(double);
        const size_t b_bytes = (size_t)N * sizeof(double);
        double *A = (double *)malloc(a_bytes);
        double *full = (double *)malloc(a_bytes);
        double *B = (double *)malloc(b_bytes);
        double *B_orig = (double *)malloc(b_bytes);
        CHECK(A && full && B && B_orig, "G15 Chol ill-cond allocs");
        if (A && full && B && B_orig) {
            fill_rhs(N, nrhs, B_orig, N, 0x15D001ULL);
            setenv("OZAKI_CHOL_TRTRI", "auto", 1);
            setenv("OZAKI_CHOL_TRTRI_MIN_M", "128", 1);
            setenv("OZAKI_TRTRI_COND_LIMIT", "1e4", 1);

            const double kappas[4] = {1e4, 1e8, 1e12, 1e13};
            for (int ki = 0; ki < 4; ++ki) {
                fill_conditioned_matrix(N, A, N, kappas[ki], 0x15D100ULL + (uint64_t)ki, 1, 1, full);
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = 8;
                iro.s_fallback = 16;
                iro.target_hpl_err = 0.01;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                memcpy(B, B_orig, b_bytes);

                ozaki_ir_info_t info;
                const int rc = ozaki_metal_dposv_ir(ctx, N, nrhs, A, N, B, N, &iro, &info);
                const double hpl = compute_hpl_backward_error(N, nrhs, full, N, B, N, B_orig, N);
                CHECK(rc == 0 && hpl <= 0.01,
                      "G15 DPOSV_IR+TRTRI kappa=%.0e rc=%d HPL=%.5f iters=%d fb=%d",
                      kappas[ki], rc, hpl, info.iterations, info.fell_back_full_s);
            }

            /* Tight cond guard forces Cholesky TRTRI rejection -> seamless TRSM fallback */
            fill_conditioned_matrix(N, A, N, 1e6, 0x15D200ULL, 1, 1, full);
            setenv("OZAKI_TRTRI_COND_LIMIT", "1.5", 1);
            ozaki_ir_options_t iro;
            ozaki_ir_options_init(&iro);
            iro.s_factor = 9;
            iro.target_hpl_err = 0.01;
            iro.solver_opts.nb = 64;
            iro.solver_opts.gpu_min_trailing = 32;
            memcpy(B, B_orig, b_bytes);
            ozaki_solver_trtri_reset_stats_for_test();
            ozaki_ir_info_t info;
            const int rc = ozaki_metal_dposv_ir(ctx, N, nrhs, A, N, B, N, &iro, &info);
            uint64_t att = 0, acc = 0, rej = 0;
            ozaki_solver_trtri_stats_for_test(&att, &acc, &rej);
            const double hpl = compute_hpl_backward_error(N, nrhs, full, N, B, N, B_orig, N);
            CHECK(rc == 0 && att > 0 && rej == att && acc == 0 && hpl <= 0.01,
                  "G15 DPOSV_IR TRTRI guard-reject rc=%d att=%llu acc=%llu rej=%llu HPL=%.5f",
                  rc, (unsigned long long)att, (unsigned long long)acc, (unsigned long long)rej, hpl);
        }
        free(A); free(full); free(B); free(B_orig);
    }

    /* 5. Wave 2: Deferred split right-LASWP bit-exact parity (accepted, rejected, & singular)
     *    + OZAKI_TRTRI_S_BUMP / OZAKI_CHOL_TRTRI_S_BUMP verification. */
    {
        const int N = 512, lda = 512;
        const size_t a_bytes = (size_t)lda * (size_t)N * sizeof(double);
        double *A_orig = (double *)malloc(a_bytes);
        double *A0 = (double *)malloc(a_bytes);
        double *A1 = (double *)malloc(a_bytes);
        int *ip0 = (int *)malloc((size_t)N * sizeof(int));
        int *ip1 = (int *)malloc((size_t)N * sizeof(int));
        CHECK(A_orig && A0 && A1 && ip0 && ip1, "G15 Wave2 split-laswp allocs");
        if (A_orig && A0 && A1 && ip0 && ip1) {
            fill_lu_matrix(N, A_orig, lda, 0x15E001ULL, 1); /* heavy pivoting HPL uniform */

            ozaki_solver_options_t opt;
            ozaki_solver_options_init(&opt);
            opt.s = 8;
            opt.nb = 64;
            opt.gpu_min_trailing = 32;
            opt.lookahead = 1;

            setenv("OZAKI_LU_TRTRI", "auto", 1);
            setenv("OZAKI_LU_TRTRI_SCHED", "a", 1);
            setenv("OZAKI_LU_TRTRI_MIN_N", "128", 1);
            setenv("OZAKI_TRTRI_S_BUMP", "3", 1);

            /* 5a. Accepted TRTRI + 5b. Rejected TRTRI across TRTRI_STRIP={1,0}:
             *     SPLIT_LASWP=1 vs 0 bit-exact parity! */
            const char *conds[2] = {"1e6", "1.5"};
            const char *strips[2] = {"1", "0"};
            for (int st = 0; st < 2; ++st) {
                setenv("OZAKI_LU_TRTRI_STRIP", strips[st], 1);
                for (int ci = 0; ci < 2; ++ci) {
                    setenv("OZAKI_TRTRI_COND_LIMIT", conds[ci], 1);
                    memcpy(A0, A_orig, a_bytes);
                    setenv("OZAKI_LU_SPLIT_LASWP", "0", 1);
                    const int rc0 = ozaki_metal_dgetrf(ctx, N, A0, lda, ip0, &opt, NULL);

                    memcpy(A1, A_orig, a_bytes);
                    setenv("OZAKI_LU_SPLIT_LASWP", "1", 1);
                    ozaki_solver_trtri_reset_stats_for_test();
                    const int rc1 = ozaki_metal_dgetrf(ctx, N, A1, lda, ip1, &opt, NULL);
                    uint64_t att = 0, acc = 0, rej = 0;
                    ozaki_solver_trtri_stats_for_test(&att, &acc, &rej);

                    CHECK(rc0 == 0 && rc1 == 0 &&
                          memcmp(ip0, ip1, (size_t)N * sizeof(int)) == 0 &&
                          memcmp(A0, A1, a_bytes) == 0,
                          "G15 Wave3 split-laswp parity strip=%s cond=%s rc=(%d,%d) att=%llu acc=%llu rej=%llu",
                          strips[st], conds[ci], rc0, rc1, (unsigned long long)att,
                          (unsigned long long)acc, (unsigned long long)rej);
                    if (ci == 0) {
                        CHECK(att > 0 && acc > 0, "G15 Wave3 split-laswp accepted path strip=%s", strips[st]);
                    } else {
                        CHECK(att > 0 && rej == att, "G15 Wave3 split-laswp rejected path strip=%s", strips[st]);
                    }
                }
            }
            setenv("OZAKI_LU_TRTRI_STRIP", "1", 1);

            /* 5c. Singular multi-panel matrix (zero column 75 -> info == 76): exact parity */
            for (int r = 0; r < N; ++r) A_orig[(size_t)r + 75u * (size_t)lda] = 0.0;
            setenv("OZAKI_TRTRI_COND_LIMIT", "1e6", 1);
            memcpy(A0, A_orig, a_bytes);
            setenv("OZAKI_LU_SPLIT_LASWP", "0", 1);
            const int s_rc0 = ozaki_metal_dgetrf(ctx, N, A0, lda, ip0, &opt, NULL);
            memcpy(A1, A_orig, a_bytes);
            setenv("OZAKI_LU_SPLIT_LASWP", "1", 1);
            const int s_rc1 = ozaki_metal_dgetrf(ctx, N, A1, lda, ip1, &opt, NULL);
            CHECK(s_rc0 == 76 && s_rc1 == 76 &&
                  memcmp(ip0, ip1, (size_t)N * sizeof(int)) == 0 &&
                  memcmp(A0, A1, a_bytes) == 0,
                  "G15 Wave2 singular split-laswp parity info=(%d,%d)", s_rc0, s_rc1);
        }
        free(A_orig); free(A0); free(A1); free(ip0); free(ip1);

        /* 5d. Verify OZAKI_TRTRI_S_BUMP={0,3} and OZAKI_CHOL_TRTRI_S_BUMP={0,5} */
        const int M = 384;
        const size_t mb = (size_t)M * (size_t)M * sizeof(double);
        const size_t vb = (size_t)M * sizeof(double);
        double *A = (double *)malloc(mb);
        double *sym = (double *)calloc((size_t)M * (size_t)M, sizeof(double));
        double *B = (double *)malloc(vb);
        double *B0 = (double *)malloc(vb);
        CHECK(A && sym && B && B0, "G15 Wave2 s-bump allocs");
        if (A && sym && B && B0) {
            fill_lu_matrix(M, A, M, 0x15E100ULL, 1);
            fill_rhs(M, 1, B0, M, 0x15E101ULL);
            setenv("OZAKI_LU_TRTRI", "auto", 1);
            setenv("OZAKI_LU_TRTRI_SCHED", "auto", 1);
            setenv("OZAKI_LU_TRTRI_MIN_N", "128", 1);
            setenv("OZAKI_LU_SPLIT_LASWP", "1", 1);
            setenv("OZAKI_TRTRI_COND_LIMIT", "1e6", 1);
            const char *bumps[2] = {"0", "3"};
            for (int bi = 0; bi < 2; ++bi) {
                setenv("OZAKI_TRTRI_S_BUMP", bumps[bi], 1);
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = 8;
                iro.target_hpl_err = 0.005;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                memcpy(B, B0, vb);
                ozaki_ir_info_t info;
                const int rc = ozaki_metal_dgesv_ir(ctx, M, 1, A, M, B, M, &iro, &info);
                const double hpl = compute_hpl_backward_error(M, 1, A, M, B, M, B0, M);
                CHECK(rc == 0 && hpl <= 0.005 && info.fell_back_full_s == 0,
                      "G15 Wave2 DGESV_IR s_bump=%s rc=%d HPL=%.5f it=%d",
                      bumps[bi], rc, hpl, info.iterations);
            }

            fill_spd_matrix(M, A, M, 0x15E200ULL, 1, sym);
            setenv("OZAKI_CHOL_TRTRI", "auto", 1);
            setenv("OZAKI_CHOL_TRTRI_MIN_M", "128", 1);
            setenv("OZAKI_TRTRI_COND_LIMIT", "1e4", 1);
            const char *cbumps[2] = {"0", "5"};
            for (int bi = 0; bi < 2; ++bi) {
                setenv("OZAKI_CHOL_TRTRI_S_BUMP", cbumps[bi], 1);
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = 9;
                iro.target_hpl_err = 0.01;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                memcpy(B, B0, vb);
                ozaki_ir_info_t info;
                const int rc = ozaki_metal_dposv_ir(ctx, M, 1, A, M, B, M, &iro, &info);
                const double hpl = compute_hpl_backward_error(M, 1, sym, M, B, M, B0, M);
                CHECK(rc == 0 && hpl <= 0.01 && info.fell_back_full_s == 0,
                      "G15 Wave2 DPOSV_IR chol_s_bump=%s rc=%d HPL=%.5f it=%d",
                      cbumps[bi], rc, hpl, info.iterations);
            }
        }
        free(A); free(sym); free(B); free(B0);
    }

    restore_env_vars(env_save, n_env);
}

static void test_group16_round5_guarded_fp32_panel_ir(ozaki_metal_ctx_t *ctx) {
    printf("[Group 16] Round 5 Guarded FP32 Panel IR (well-cond, 1e+-100, wide 1e+-40, kappa=1e4..1e12, Wilkinson, direct/fallback=0)...\n");

    saved_env_var_t env_save[] = {
        {"OZAKI_LU_FP32_PANEL", NULL},
        {"OZAKI_CHOL_FP32_PANEL", NULL},
        {"OZAKI_LU_TRTRI", NULL},
        {"OZAKI_LU_TRTRI_MIN_N", NULL},
        {"OZAKI_LU_TRTRI_SCHED", NULL},
        {"OZAKI_TRTRI_COND_LIMIT", NULL},
        {"OZAKI_CHOL_TRTRI", NULL},
        {"OZAKI_CHOL_TRTRI_MIN_M", NULL},
    };
    const size_t n_env = sizeof(env_save) / sizeof(env_save[0]);
    for (size_t i = 0; i < n_env; ++i) {
        const char *v = getenv(env_save[i].name);
        if (v) env_save[i].saved = strdup(v);
    }

    /* 1. Well-conditioned DGESV_IR (N=512, lda=519, ldb=525, nrhs=3): auto vs 0 vs 1 */
    {
        const int N = 512, lda = 519, ldb = 525, nrhs = 3;
        const size_t a_bytes = (size_t)lda * (size_t)N * sizeof(double);
        const size_t b_bytes = (size_t)ldb * (size_t)nrhs * sizeof(double);
        double *A = (double *)malloc(a_bytes);
        double *A_snap = (double *)malloc(a_bytes);
        double *B = (double *)malloc(b_bytes);
        double *B_orig = (double *)malloc(b_bytes);
        CHECK(A && A_snap && B && B_orig, "G16 well-cond allocs");
        if (A && A_snap && B && B_orig) {
            fill_lu_matrix(N, A, lda, 0x16A001ULL, 0);
            memcpy(A_snap, A, a_bytes);
            fill_rhs(N, nrhs, B_orig, ldb, 0x16A002ULL);
            setenv("OZAKI_LU_TRTRI", "auto", 1);
            setenv("OZAKI_LU_TRTRI_MIN_N", "128", 1);
            setenv("OZAKI_LU_TRTRI_SCHED", "auto", 1);
            setenv("OZAKI_TRTRI_COND_LIMIT", "1e6", 1);

            const char *modes[3] = {"auto", "0", "1"};
            const int s_vals[3] = {8, 9, 10};
            for (int mi = 0; mi < 3; ++mi) {
                setenv("OZAKI_LU_FP32_PANEL", modes[mi], 1);
                for (int si = 0; si < 3; ++si) {
                    ozaki_ir_options_t iro;
                    ozaki_ir_options_init(&iro);
                    iro.s_factor = s_vals[si];
                    iro.target_hpl_err = 0.005;
                    iro.solver_opts.nb = 64;
                    iro.solver_opts.gpu_min_trailing = 32;
                    memcpy(B, B_orig, b_bytes);

                    ozaki_solver_fp32_panel_reset_stats_for_test();
                    ozaki_ir_info_t info;
                    const int rc = ozaki_metal_dgesv_ir(ctx, N, nrhs, A, lda, B, ldb, &iro, &info);
                    uint64_t att = 0, acc = 0, rej = 0;
                    ozaki_solver_fp32_panel_stats_for_test(&att, &acc, &rej);
                    const double hpl = compute_hpl_backward_error(N, nrhs, A, lda, B, ldb, B_orig, ldb);
                    CHECK(rc == 0 && memcmp(A, A_snap, a_bytes) == 0 &&
                          check_padding_untouched(N, nrhs, B, B_orig, ldb) &&
                          hpl <= 0.005 && info.fell_back_full_s == 0,
                          "G16 DGESV_IR mode=%s s=%d rc=%d HPL=%.5f it=%d fb=%d",
                          modes[mi], s_vals[si], rc, hpl, info.iterations, info.fell_back_full_s);
                    const int expect_fp32 = (mi == 2) || (mi == 0 && s_vals[si] <= 9);
                    if (!expect_fp32) {
                        CHECK(att == 0 && acc == 0 && rej == 0,
                              "G16 mode=%s s=%d must have 0 FP32 panel attempts (got %llu)",
                              modes[mi], s_vals[si], (unsigned long long)att);
                    } else {
                        CHECK(att > 0 && acc == att && rej == 0,
                              "G16 mode=%s s=%d expected FP32 panel accepted (att=%llu acc=%llu rej=%llu)",
                              modes[mi], s_vals[si], (unsigned long long)att,
                              (unsigned long long)acc, (unsigned long long)rej);
                    }
                }
            }
        }
        free(A); free(A_snap); free(B); free(B_orig);
    }

    /* 2. Extreme exponents (1e+100 and 1e-100) in DGESV_IR: accepted via power-of-2 scaling! */
    {
        const int N = 384, nrhs = 2;
        const size_t a_bytes = (size_t)N * (size_t)N * sizeof(double);
        const size_t b_bytes = (size_t)N * (size_t)nrhs * sizeof(double);
        double *A = (double *)malloc(a_bytes);
        double *A_snap = (double *)malloc(a_bytes);
        double *B = (double *)malloc(b_bytes);
        double *B_orig = (double *)malloc(b_bytes);
        CHECK(A && A_snap && B && B_orig, "G16 extreme-exp allocs");
        if (A && A_snap && B && B_orig) {
            setenv("OZAKI_LU_FP32_PANEL", "auto", 1);
            const double scales[2] = {1e+100, 1e-100};
            for (int si = 0; si < 2; ++si) {
                fill_lu_matrix(N, A, N, 0x16B001ULL + (uint64_t)si, 0);
                for (size_t i = 0; i < (size_t)N * (size_t)N; ++i) A[i] *= scales[si];
                memcpy(A_snap, A, a_bytes);
                fill_rhs(N, nrhs, B_orig, N, 0x16B101ULL + (uint64_t)si);
                for (size_t i = 0; i < (size_t)N * (size_t)nrhs; ++i) B_orig[i] *= scales[si];
                memcpy(B, B_orig, b_bytes);

                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = 8;
                iro.target_hpl_err = 0.01;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;

                ozaki_solver_fp32_panel_reset_stats_for_test();
                ozaki_ir_info_t info;
                const int rc = ozaki_metal_dgesv_ir(ctx, N, nrhs, A, N, B, N, &iro, &info);
                uint64_t att = 0, acc = 0, rej = 0;
                ozaki_solver_fp32_panel_stats_for_test(&att, &acc, &rej);
                const double hpl = compute_hpl_backward_error(N, nrhs, A, N, B, N, B_orig, N);
                CHECK(rc == 0 && memcmp(A, A_snap, a_bytes) == 0 &&
                      hpl <= 0.01 && att > 0 && acc > 0,
                      "G16 extreme scale=%.0e rc=%d HPL=%.5f att=%llu acc=%llu rej=%llu it=%d fb=%d",
                      scales[si], rc, hpl, (unsigned long long)att,
                      (unsigned long long)acc, (unsigned long long)rej,
                      info.iterations, info.fell_back_full_s);
            }
        }
        free(A); free(A_snap); free(B); free(B_orig);
    }

    /* 3. Interleaved wide-range (1e+40 even + 1e-40 odd): FP32 panel rejects -> FP64 panel
     *    achieves HPL <= 0.01 AND both high & low subspaces exact to <= 1e-10! */
    {
        const int N = 384;
        const size_t a_bytes = (size_t)N * (size_t)N * sizeof(double);
        const size_t b_bytes = (size_t)N * sizeof(double);
        double *A = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
        double *A_snap = (double *)malloc(a_bytes);
        double *x_true = (double *)malloc(b_bytes);
        double *B = (double *)calloc((size_t)N, sizeof(double));
        double *B_orig = (double *)malloc(b_bytes);
        CHECK(A && A_snap && x_true && B && B_orig, "G16 wide-range allocs");
        if (A && A_snap && x_true && B && B_orig) {
            /* Block-decoupled interleaved subspaces (even=1e+40, odd=1e-40) so true solution
             * x_true in both subspaces is well-conditioned yet dynamic range is 1e80! */
            uint64_t st = 0x16C001ULL;
            for (int j = 0; j < N; ++j) {
                const int pj = j & 1;
                const double sc = (pj == 0) ? 1e+40 : 1e-40;
                for (int i = 0; i < N; ++i) {
                    if ((i & 1) != pj) continue;
                    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
                    const double r = ((double)(st >> 11) * (1.0 / 9007199254740992.0) - 0.5) / 64.0;
                    A[(size_t)j * (size_t)N + (size_t)i] = ((i == j ? 2.5 : r)) * sc;
                }
            }
            for (int i = 0; i < N; ++i) x_true[i] = 0.5 + 0.01 * (double)((i * 7) % 31);
            for (int i = 0; i < N; ++i) {
                double s = 0.0;
                for (int j = 0; j < N; ++j) s += A[(size_t)j * (size_t)N + (size_t)i] * x_true[j];
                B_orig[i] = s;
            }
            memcpy(A_snap, A, a_bytes);
            memcpy(B, B_orig, b_bytes);

            setenv("OZAKI_LU_FP32_PANEL", "auto", 1);
            ozaki_ir_options_t iro;
            ozaki_ir_options_init(&iro);
            iro.s_factor = 8;
            iro.target_hpl_err = 0.01;
            iro.solver_opts.nb = 64;
            iro.solver_opts.gpu_min_trailing = 32;

            ozaki_solver_fp32_panel_reset_stats_for_test();
            ozaki_ir_info_t info;
            const int rc = ozaki_metal_dgesv_ir(ctx, N, 1, A, N, B, N, &iro, &info);
            uint64_t att = 0, acc = 0, rej = 0;
            ozaki_solver_fp32_panel_stats_for_test(&att, &acc, &rej);
            const double hpl = compute_hpl_backward_error(N, 1, A, N, B, N, B_orig, N);
            double e_hi = 0.0, e_lo = 0.0;
            for (int i = 0; i < N; ++i) {
                const double e = fabs(B[i] - x_true[i]);
                if ((i & 1) == 0) { if (e > e_hi) e_hi = e; }
                else              { if (e > e_lo) e_lo = e; }
            }
            CHECK(rc == 0 && memcmp(A, A_snap, a_bytes) == 0 &&
                  att > 0 && rej > 0 && hpl <= 0.01 &&
                  e_hi <= 1e-10 && e_lo <= 1e-10,
                  "G16 wide 1e+-40 rc=%d att=%llu acc=%llu rej=%llu HPL=%.5f e_hi=%.2e e_lo=%.2e",
                  rc, (unsigned long long)att, (unsigned long long)acc,
                  (unsigned long long)rej, hpl, e_hi, e_lo);
        }
        free(A); free(A_snap); free(x_true); free(B); free(B_orig);
    }

    /* 4. Ill-conditioned (kappa=1e4, 1e8, 1e12), Wilkinson bad_panel, singular, and
     *    direct dgetrf / s_fallback=16 zero-FP32-attempt invariants! */
    {
        const int N = 384;
        const size_t a_bytes = (size_t)N * (size_t)N * sizeof(double);
        const size_t b_bytes = (size_t)N * sizeof(double);
        double *A = (double *)malloc(a_bytes);
        double *A_snap = (double *)malloc(a_bytes);
        double *full = (double *)malloc(a_bytes);
        double *B = (double *)malloc(b_bytes);
        double *B_orig = (double *)malloc(b_bytes);
        int *ip = (int *)malloc((size_t)N * sizeof(int));
        CHECK(A && A_snap && full && B && B_orig && ip, "G16 ill-cond allocs");
        if (A && A_snap && full && B && B_orig && ip) {
            fill_rhs(N, 1, B_orig, N, 0x16D001ULL);
            setenv("OZAKI_LU_FP32_PANEL", "1", 1);

            const double kappas[3] = {1e4, 1e8, 1e12};
            for (int ki = 0; ki < 3; ++ki) {
                fill_conditioned_matrix(N, A, N, kappas[ki], 0x16D100ULL + (uint64_t)ki, 0, 0, full);
                memcpy(A_snap, A, a_bytes);
                memcpy(B, B_orig, b_bytes);
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = 8;
                iro.s_fallback = 16;
                iro.target_hpl_err = 0.01;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                ozaki_ir_info_t info;
                const int rc = ozaki_metal_dgesv_ir(ctx, N, 1, A, N, B, N, &iro, &info);
                const double hpl = compute_hpl_backward_error(N, 1, full, N, B, N, B_orig, N);
                CHECK(rc == 0 && memcmp(A, A_snap, a_bytes) == 0 && hpl <= 0.01,
                      "G16 kappa=%.0e rc=%d HPL=%.5f it=%d fb=%d",
                      kappas[ki], rc, hpl, info.iterations, info.fell_back_full_s);
            }

            /* Wilkinson bad_panel matrix (32x32 Wilkinson block planted in panel 0: growth 2^31
             * exceeds FP32 24-bit significand & TRTRI cond limit, while solvable in FP64!) */
            fill_lu_matrix(N, A, N, 0x16D150ULL, 0);
            const int wb = 32;
            for (int j = 0; j < wb; ++j) {
                for (int i = 0; i < N; ++i) A[(size_t)j * (size_t)N + (size_t)i] *= 1e-4;
                for (int i = 0; i < wb; ++i) {
                    double v = 0.0;
                    if (i == j) v = 1.0;
                    else if (i > j) v = -1.0;
                    else if (j == wb - 1) v = 1.0;
                    A[(size_t)j * (size_t)N + (size_t)i] = v;
                }
            }
            memcpy(A_snap, A, a_bytes);
            memcpy(B, B_orig, b_bytes);
            {
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = 8;
                iro.s_fallback = 16;
                iro.target_hpl_err = 0.01;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                ozaki_ir_info_t info;
                const int rc = ozaki_metal_dgesv_ir(ctx, N, 1, A, N, B, N, &iro, &info);
                const double hpl = compute_hpl_backward_error(N, 1, A, N, B, N, B_orig, N);
                CHECK(rc == 0 && memcmp(A, A_snap, a_bytes) == 0 && hpl <= 0.01,
                      "G16 Wilkinson bad_panel rc=%d HPL=%.5f it=%d fb=%d",
                      rc, hpl, info.iterations, info.fell_back_full_s);
            }

            /* Direct ozaki_metal_dgetrf MUST NEVER attempt FP32 panel even with OZAKI_LU_FP32_PANEL=1! */
            const int direct_s[3] = {16, 14, 8};
            for (int di = 0; di < 3; ++di) {
                fill_lu_matrix(N, A, N, 0x16D200ULL + (uint64_t)di, 0);
                ozaki_solver_options_t opt;
                ozaki_solver_options_init(&opt);
                opt.s = direct_s[di];
                opt.nb = 64;
                opt.gpu_min_trailing = 32;
                ozaki_solver_fp32_panel_reset_stats_for_test();
                const int rc = ozaki_metal_dgetrf(ctx, N, A, N, ip, &opt, NULL);
                uint64_t att = 0;
                ozaki_solver_fp32_panel_stats_for_test(&att, NULL, NULL);
                CHECK(rc == 0 && att == 0,
                      "G16 direct dgetrf s=%d must have 0 FP32 attempts (rc=%d att=%llu)",
                      direct_s[di], rc, (unsigned long long)att);
            }

            /* DGESV_IR s_factor=16 (and s_fallback=16) MUST have 0 FP32 panel attempts! */
            fill_lu_matrix(N, A, N, 0x16D300ULL, 0);
            memcpy(B, B_orig, b_bytes);
            {
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = 16;
                iro.s_fallback = 16;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                ozaki_solver_fp32_panel_reset_stats_for_test();
                ozaki_ir_info_t info;
                const int rc = ozaki_metal_dgesv_ir(ctx, N, 1, A, N, B, N, &iro, &info);
                uint64_t att = 0;
                ozaki_solver_fp32_panel_stats_for_test(&att, NULL, NULL);
                CHECK(rc == 0 && att == 0,
                      "G16 DGESV_IR s=16 must have 0 FP32 attempts (rc=%d att=%llu)",
                      rc, (unsigned long long)att);
            }

            /* Singular zero column in DGESV_IR: FP32 panel rejects -> FP64 returns exact info > 0 */
            fill_lu_matrix(N, A, N, 0x16D400ULL, 0);
            for (int r = 0; r < N; ++r) A[(size_t)25 * (size_t)N + (size_t)r] = 0.0;
            memcpy(A_snap, A, a_bytes);
            memcpy(B, B_orig, b_bytes);
            {
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = 8;
                iro.s_fallback = 16;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                ozaki_ir_info_t info;
                const int rc = ozaki_metal_dgesv_ir(ctx, N, 1, A, N, B, N, &iro, &info);
                CHECK(rc == 26 && memcmp(A, A_snap, a_bytes) == 0,
                      "G16 singular DGESV_IR expected info=26 got %d", rc);
            }
        }
        free(ip); free(B_orig); free(B); free(full); free(A_snap); free(A);
    }

    /* 5. DPOSV_IR opt-in OZAKI_CHOL_FP32_PANEL={auto,1} + upper NaN canaries + direct dpotrf=0 */
    {
        const int N = 384;
        const size_t a_bytes = (size_t)N * (size_t)N * sizeof(double);
        const size_t b_bytes = (size_t)N * sizeof(double);
        double *A = (double *)malloc(a_bytes);
        double *A_snap = (double *)malloc(a_bytes);
        double *sym = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
        double *B = (double *)malloc(b_bytes);
        double *B_orig = (double *)malloc(b_bytes);
        CHECK(A && A_snap && sym && B && B_orig, "G16 DPOSV_IR allocs");
        if (A && A_snap && sym && B && B_orig) {
            fill_spd_matrix(N, A, N, 0x16E001ULL, 1, sym);
            memcpy(A_snap, A, a_bytes);
            fill_rhs(N, 1, B_orig, N, 0x16E002ULL);

            /* auto: default OFF (0 FP32 panel attempts) */
            setenv("OZAKI_CHOL_FP32_PANEL", "auto", 1);
            {
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = 9;
                iro.target_hpl_err = 0.01;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                memcpy(B, B_orig, b_bytes);
                ozaki_solver_fp32_panel_reset_stats_for_test();
                ozaki_ir_info_t info;
                const int rc = ozaki_metal_dposv_ir(ctx, N, 1, A, N, B, N, &iro, &info);
                uint64_t att = 0;
                ozaki_solver_fp32_panel_stats_for_test(&att, NULL, NULL);
                const double hpl = compute_hpl_backward_error(N, 1, sym, N, B, N, B_orig, N);
                CHECK(rc == 0 && att == 0 && hpl <= 0.01 && memcmp(A, A_snap, a_bytes) == 0,
                      "G16 DPOSV_IR auto expected att=0 rc=%d att=%llu HPL=%.5f",
                      rc, (unsigned long long)att, hpl);
            }

            /* opt-in=1: accepted, upper NaN canaries untouched, HPL <= 0.01 */
            setenv("OZAKI_CHOL_FP32_PANEL", "1", 1);
            {
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = 9;
                iro.target_hpl_err = 0.01;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                memcpy(B, B_orig, b_bytes);
                ozaki_solver_fp32_panel_reset_stats_for_test();
                ozaki_ir_info_t info;
                const int rc = ozaki_metal_dposv_ir(ctx, N, 1, A, N, B, N, &iro, &info);
                uint64_t att = 0, acc = 0, rej = 0;
                ozaki_solver_fp32_panel_stats_for_test(&att, &acc, &rej);
                const double hpl = compute_hpl_backward_error(N, 1, sym, N, B, N, B_orig, N);
                CHECK(rc == 0 && att > 0 && acc > 0 && hpl <= 0.01 &&
                      memcmp(A, A_snap, a_bytes) == 0,
                      "G16 DPOSV_IR opt-in rc=%d att=%llu acc=%llu rej=%llu HPL=%.5f",
                      rc, (unsigned long long)att, (unsigned long long)acc,
                      (unsigned long long)rej, hpl);
            }

            /* Direct ozaki_metal_dpotrf MUST have 0 FP32 attempts even with OZAKI_CHOL_FP32_PANEL=1 */
            {
                ozaki_solver_options_t opt;
                ozaki_solver_options_init(&opt);
                opt.s = 8;
                opt.nb = 64;
                opt.gpu_min_trailing = 32;
                ozaki_solver_fp32_panel_reset_stats_for_test();
                const int rc = ozaki_metal_dpotrf(ctx, N, A, N, &opt, NULL);
                uint64_t att = 0;
                ozaki_solver_fp32_panel_stats_for_test(&att, NULL, NULL);
                CHECK(rc == 0 && att == 0,
                      "G16 direct dpotrf must have 0 FP32 attempts (rc=%d att=%llu)",
                      rc, (unsigned long long)att);
            }
        }
        free(A); free(A_snap); free(sym); free(B); free(B_orig);
    }

    restore_env_vars(env_save, n_env);
}

static void test_group17_round8_krylov_ir_and_fast_trsm(ozaki_metal_ctx_t *ctx) {
    printf("[Group 17] Round 8 FGMRES-IR / PCG-IR & Column-Split Fast TRSM (modes 0/1/2/3, 1e+-150, zero RHS, kappa=1e6..1e10)...\n");

    saved_env_var_t env_save[] = {
        {"OZAKI_IR_KRYLOV", NULL},
        {"OZAKI_FAST_TRSM_NB", NULL},
    };
    const size_t n_env = sizeof(env_save) / sizeof(env_save[0]);
    for (size_t i = 0; i < n_env; ++i) {
        const char *v = getenv(env_save[i].name);
        if (v) env_save[i].saved = strdup(v);
    }

    /* 1. Column-split + overlapped-diag dgetrs & dpotrs across non-multiple sizes & nb values */
    {
        const int sizes[2] = {1024, 1537};
        const char *nbs[3] = {"128", "288", "512"};
        for (int si = 0; si < 2; ++si) {
            const int N = sizes[si];
            const int max_nrhs = 3;
            double *LU = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
            double *L  = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
            double *X_true = (double *)malloc((size_t)N * (size_t)max_nrhs * sizeof(double));
            double *B = (double *)malloc((size_t)N * (size_t)max_nrhs * sizeof(double));
            double *Y = (double *)malloc((size_t)N * (size_t)max_nrhs * sizeof(double));
            int *ipiv = (int *)malloc((size_t)N * sizeof(int));
            CHECK(LU && L && X_true && B && Y && ipiv, "G17 fast-trsm allocs N=%d", N);
            if (LU && L && X_true && B && Y && ipiv) {
                uint64_t rng = 0x17A000ULL + (uint64_t)N;
                const double inv_n = 1.0 / (double)N;
                for (int j = 0; j < N; ++j) {
                    ipiv[j] = j;
                    for (int i = 0; i < N; ++i) {
                        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                        const double v = ((double)((int64_t)(rng >> 33) - (1LL << 30)) / (double)(1LL << 30)) * inv_n;
                        LU[(size_t)j * (size_t)N + (size_t)i] = (i == j) ? 2.75 : v;
                        if (i > j) L[(size_t)j * (size_t)N + (size_t)i] = v;
                        else if (i == j) L[(size_t)j * (size_t)N + (size_t)i] = 2.75;
                        else L[(size_t)j * (size_t)N + (size_t)i] = make_nan_canary((uint64_t)j * 4096ULL + (uint64_t)i);
                    }
                }
                for (int i = 0; i < N; i += 41) {
                    ipiv[i] = (i + 313 < N) ? (i + 313) : i;
                }
                fill_rhs(N, max_nrhs, X_true, N, 0x17B000ULL + (uint64_t)N);

                for (int ni = 0; ni < 3; ++ni) {
                    setenv("OZAKI_FAST_TRSM_NB", nbs[ni], 1);
                    const int nrhs = (ni == 1) ? 3 : 1;
                    /* LU solve */
                    for (int c = 0; c < nrhs; ++c) {
                        const double *xc = X_true + (size_t)c * (size_t)N;
                        double *yc = Y + (size_t)c * (size_t)N;
                        double *bc = B + (size_t)c * (size_t)N;
                        memset(yc, 0, (size_t)N * sizeof(double));
                        for (int j = 0; j < N; ++j) {
                            const double xj = xc[j];
                            const double *col = LU + (size_t)j * (size_t)N;
                            for (int i = 0; i <= j; ++i) yc[i] += col[i] * xj;
                        }
                        memcpy(bc, yc, (size_t)N * sizeof(double));
                        for (int j = 0; j < N; ++j) {
                            const double yj = yc[j];
                            const double *col = LU + (size_t)j * (size_t)N;
                            for (int i = j + 1; i < N; ++i) bc[i] += col[i] * yj;
                        }
                        for (int i = N - 1; i >= 0; --i) {
                            const int p = ipiv[i];
                            if (p != i) {
                                const double tmp = bc[i]; bc[i] = bc[p]; bc[p] = tmp;
                            }
                        }
                    }
                    const int rc_lu = ozaki_dgetrs(N, nrhs, LU, N, ipiv, B, N);
                    double err_lu = 0.0;
                    for (int k = 0; k < N * nrhs; ++k) {
                        const double e = fabs(B[k] - X_true[k]);
                        if (!isfinite(e) || e > err_lu) err_lu = e;
                    }
                    CHECK(rc_lu == 0 && err_lu < 1e-12,
                          "G17 fast dgetrs N=%d nb=%s nrhs=%d rc=%d err=%.3e",
                          N, nbs[ni], nrhs, rc_lu, err_lu);

                    /* Cholesky solve (L has poisoned strict upper NaN canaries!) */
                    for (int c = 0; c < nrhs; ++c) {
                        const double *xc = X_true + (size_t)c * (size_t)N;
                        double *yc = Y + (size_t)c * (size_t)N;
                        double *bc = B + (size_t)c * (size_t)N;
                        for (int j = 0; j < N; ++j) {
                            const double *col = L + (size_t)j * (size_t)N;
                            double s = 0.0;
                            for (int i = j; i < N; ++i) s += col[i] * xc[i];
                            yc[j] = s;
                        }
                        memset(bc, 0, (size_t)N * sizeof(double));
                        for (int j = 0; j < N; ++j) {
                            const double yj = yc[j];
                            const double *col = L + (size_t)j * (size_t)N;
                            for (int i = j; i < N; ++i) bc[i] += col[i] * yj;
                        }
                    }
                    const int rc_ch = ozaki_dpotrs(N, nrhs, L, N, B, N);
                    double err_ch = 0.0;
                    for (int k = 0; k < N * nrhs; ++k) {
                        const double e = fabs(B[k] - X_true[k]);
                        if (!isfinite(e) || e > err_ch) err_ch = e;
                    }
                    CHECK(rc_ch == 0 && err_ch < 1e-12,
                          "G17 fast dpotrs N=%d nb=%s nrhs=%d rc=%d err=%.3e",
                          N, nbs[ni], nrhs, rc_ch, err_ch);
                }
            }
            free(LU); free(L); free(X_true); free(B); free(Y); free(ipiv);
        }
        unsetenv("OZAKI_FAST_TRSM_NB");
    }

    /* 2. FGMRES-IR & PCG-IR modes (0=classic, 1=auto, 2=hybrid, 3=pure) + extreme 1e+-150 + zero RHS */
    {
        const int N = 384, lda = 391, ldb = 397;
        const size_t a_bytes = (size_t)lda * (size_t)N * sizeof(double);
        const size_t b_bytes = (size_t)ldb * sizeof(double);
        double *A = (double *)malloc(a_bytes);
        double *A_snap = (double *)malloc(a_bytes);
        double *sym = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
        double *B = (double *)malloc(b_bytes);
        double *B_orig = (double *)malloc(b_bytes);
        CHECK(A && A_snap && sym && B && B_orig, "G17 krylov allocs");
        if (A && A_snap && sym && B && B_orig) {
            const char *kmodes[4] = {"0", "1", "2", "3"};
            fill_lu_matrix(N, A, lda, 0x17C001ULL, 1);
            memcpy(A_snap, A, a_bytes);
            fill_rhs(N, 1, B_orig, ldb, 0x17C002ULL);
            for (int mi = 0; mi < 4; ++mi) {
                setenv("OZAKI_IR_KRYLOV", kmodes[mi], 1);
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = 8;
                iro.target_hpl_err = 0.005;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                memcpy(B, B_orig, b_bytes);
                ozaki_ir_info_t info;
                const int rc = ozaki_metal_dgesv_ir(ctx, N, 1, A, lda, B, ldb, &iro, &info);
                const double hpl = compute_hpl_backward_error(N, 1, A, lda, B, ldb, B_orig, ldb);
                CHECK(rc == 0 && memcmp(A, A_snap, a_bytes) == 0 &&
                      check_padding_untouched(N, 1, B, B_orig, ldb) &&
                      hpl <= 0.005 && info.fell_back_full_s == 0,
                      "G17 DGESV_IR krylov=%s rc=%d HPL=%.5f it=%d fb=%d",
                      kmodes[mi], rc, hpl, info.iterations, info.fell_back_full_s);
            }

            /* Zero RHS with pure Krylov=3 */
            setenv("OZAKI_IR_KRYLOV", "3", 1);
            memcpy(B, B_orig, b_bytes);
            for (int i = 0; i < N; ++i) B[i] = 0.0;
            {
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = 8;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                ozaki_ir_info_t info;
                const int rc = ozaki_metal_dgesv_ir(ctx, N, 1, A, lda, B, ldb, &iro, &info);
                double max_x = 0.0;
                for (int i = 0; i < N; ++i) if (fabs(B[i]) > max_x) max_x = fabs(B[i]);
                CHECK(rc == 0 && max_x == 0.0 && info.final_hpl_err == 0.0 &&
                      check_padding_untouched(N, 1, B, B_orig, ldb),
                      "G17 DGESV_IR zero RHS pure Krylov rc=%d max_x=%.3e hpl=%.3e",
                      rc, max_x, info.final_hpl_err);
            }

            /* SPD PCG-IR across all 4 modes (upper NaN canaries preserved!) */
            fill_spd_matrix(N, A, lda, 0x17D001ULL, 1, sym);
            memcpy(A_snap, A, a_bytes);
            for (int mi = 0; mi < 4; ++mi) {
                setenv("OZAKI_IR_KRYLOV", kmodes[mi], 1);
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = 8;
                iro.target_hpl_err = 0.005;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                memcpy(B, B_orig, b_bytes);
                ozaki_ir_info_t info;
                const int rc = ozaki_metal_dposv_ir(ctx, N, 1, A, lda, B, ldb, &iro, &info);
                const double hpl = compute_hpl_backward_error(N, 1, sym, N, B, ldb, B_orig, ldb);
                CHECK(rc == 0 && memcmp(A, A_snap, a_bytes) == 0 &&
                      check_padding_untouched(N, 1, B, B_orig, ldb) &&
                      hpl <= 0.01 && info.final_hpl_err <= 0.005 && info.fell_back_full_s == 0,
                      "G17 DPOSV_IR krylov=%s rc=%d HPL=%.5f rep=%.5f it=%d fb=%d",
                      kmodes[mi], rc, hpl, info.final_hpl_err, info.iterations, info.fell_back_full_s);
            }

            /* Extreme scales 1e+150 and 1e-150 under pure Krylov=3 (LU & Cholesky) */
            setenv("OZAKI_IR_KRYLOV", "3", 1);
            const double scales[2] = {1e+150, 1e-150};
            for (int si = 0; si < 2; ++si) {
                fill_lu_matrix(N, A, N, 0x17E001ULL + (uint64_t)si, 1);
                for (size_t i = 0; i < (size_t)N * (size_t)N; ++i) A[i] *= scales[si];
                fill_rhs(N, 1, B_orig, N, 0x17E101ULL + (uint64_t)si);
                for (int i = 0; i < N; ++i) B_orig[i] *= scales[si];
                memcpy(B, B_orig, (size_t)N * sizeof(double));
                ozaki_ir_options_t iro;
                ozaki_ir_options_init(&iro);
                iro.s_factor = 8;
                iro.target_hpl_err = 0.01;
                iro.solver_opts.nb = 64;
                iro.solver_opts.gpu_min_trailing = 32;
                ozaki_ir_info_t info;
                const int rc_lu = ozaki_metal_dgesv_ir(ctx, N, 1, A, N, B, N, &iro, &info);
                const double hpl_lu = compute_hpl_backward_error(N, 1, A, N, B, N, B_orig, N);
                CHECK(rc_lu == 0 && isfinite(hpl_lu) && hpl_lu <= 0.01 && info.fell_back_full_s == 0,
                      "G17 DGESV_IR pure-Krylov scale=%.0e rc=%d HPL=%.5f it=%d fb=%d",
                      scales[si], rc_lu, hpl_lu, info.iterations, info.fell_back_full_s);

                fill_spd_matrix(N, A, N, 0x17F001ULL + (uint64_t)si, 1, sym);
                for (int j = 0; j < N; ++j) {
                    for (int i = 0; i < N; ++i) {
                        sym[(size_t)j * (size_t)N + (size_t)i] *= scales[si];
                        if (i >= j) A[(size_t)j * (size_t)N + (size_t)i] *= scales[si];
                    }
                }
                memcpy(B, B_orig, (size_t)N * sizeof(double));
                const int rc_ch = ozaki_metal_dposv_ir(ctx, N, 1, A, N, B, N, &iro, &info);
                const double hpl_ch = compute_hpl_backward_error(N, 1, sym, N, B, N, B_orig, N);
                CHECK(rc_ch == 0 && isfinite(hpl_ch) && hpl_ch <= 0.01 && info.fell_back_full_s == 0,
                      "G17 DPOSV_IR pure-Krylov scale=%.0e rc=%d HPL=%.5f it=%d fb=%d",
                      scales[si], rc_ch, hpl_ch, info.iterations, info.fell_back_full_s);
            }
        }
        free(A); free(A_snap); free(sym); free(B); free(B_orig);
    }

    restore_env_vars(env_save, n_env);
}

extern int ozaki_solver_bench_real_residual_for_test(
    int is_sym_lower, int N, const double *A, int lda,
    const double *X, const double *B_orig, double *R);

static void run_stress_2048_real(ozaki_metal_ctx_t *ctx) {
    const int N = 2048;
    printf("\n=== Real Stage 2 IR N=2048 Stress Ladder (s=8/9, FGMRES-IR & PCG-IR) ===\n");
    size_t a_bytes = 0, b_bytes = 0;
    double *A = alloc_page_aligned_f64((size_t)N * (size_t)N, &a_bytes);
    double *sym = alloc_page_aligned_f64((size_t)N * (size_t)N, &a_bytes);
    double *B = alloc_page_aligned_f64((size_t)N, &b_bytes);
    double *B_orig = alloc_page_aligned_f64((size_t)N, &b_bytes);
    CHECK(A && sym && B && B_orig, "stress2048 real allocs");
    if (!A || !sym || !B || !B_orig) {
        free(A); free(sym); free(B); free(B_orig);
        return;
    }

    /* 1. Ginibre LU s=8 & Well-cond SPD s=8 (target=0.005) & s=9 */
    g_rng = 0x80204801ULL;
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i)
            A[(size_t)j * (size_t)N + (size_t)i] = rand_uniform(-0.5, 0.5);
    fill_rhs(N, 1, B_orig, N, 0x80204802ULL);
    memcpy(B, B_orig, (size_t)N * sizeof(double));
    ozaki_ir_options_t iro;
    ozaki_ir_options_init(&iro);
    iro.s_factor = 8; iro.s_fallback = 16; iro.target_hpl_err = 0.01;
    iro.solver_opts.trailing_backend = OZAKI_BACKEND_METAL;
    ozaki_ir_info_t info;
    int rc = ozaki_metal_dgesv_ir(ctx, N, 1, A, N, B, N, &iro, &info);
    double hpl = compute_hpl_backward_error(N, 1, A, N, B, N, B_orig, N);
    printf("  DGESV_IR 2048 ginibre s=8  | rc=%d it=%d fb=%d hpl_true=%.5f (rep=%.5f) total=%.1fms\n",
           rc, info.iterations, info.fell_back_full_s, hpl, info.final_hpl_err, info.total_ms);
    CHECK(rc == 0 && info.fell_back_full_s == 0 && isfinite(hpl) && hpl <= 0.01,
          "stress2048 dgesv_ir ginibre s=8 failed hpl=%.5f", hpl);

    /* 2. Extreme scales 1e+150 and 1e-150 */
    const double scales[2] = {1e150, 1e-150};
    for (int si = 0; si < 2; ++si) {
        g_rng = 0x80204810ULL + (uint64_t)si;
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < N; ++i)
                A[(size_t)j * (size_t)N + (size_t)i] = rand_uniform(-0.5, 0.5) * scales[si];
        fill_rhs(N, 1, B_orig, N, 0x80204820ULL + (uint64_t)si);
        for (int i = 0; i < N; ++i) B_orig[i] *= scales[si];
        memcpy(B, B_orig, (size_t)N * sizeof(double));
        rc = ozaki_metal_dgesv_ir(ctx, N, 1, A, N, B, N, &iro, &info);
        hpl = compute_hpl_backward_error(N, 1, A, N, B, N, B_orig, N);
        printf("  DGESV_IR 2048 scale=%-6.0e | rc=%d it=%d fb=%d hpl_true=%.5f\n",
               scales[si], rc, info.iterations, info.fell_back_full_s, hpl);
        CHECK(rc == 0 && isfinite(hpl) && hpl <= 0.01, "stress2048 dgesv_ir scale=%.0e hpl=%.5f", scales[si], hpl);
    }

    /* 3. SPD s=8 (target=0.005) and s=9 with NaN strict upper triangle */
    fill_spd_matrix(N, A, N, 0x80204830ULL, 1, sym);
    fill_rhs(N, 1, B_orig, N, 0x80204831ULL);
    for (int si = 0; si < 2; ++si) {
        iro.s_factor = (si == 0) ? 8 : 9;
        iro.target_hpl_err = (si == 0) ? 0.005 : 0.01;
        memcpy(B, B_orig, (size_t)N * sizeof(double));
        rc = ozaki_metal_dposv_ir(ctx, N, 1, A, N, B, N, &iro, &info);
        hpl = compute_hpl_backward_error(N, 1, sym, N, B, N, B_orig, N);
        printf("  DPOSV_IR 2048 spd     s=%d  | rc=%d it=%d fb=%d hpl_true=%.5f (rep=%.5f) total=%.1fms\n",
               iro.s_factor, rc, info.iterations, info.fell_back_full_s, hpl, info.final_hpl_err, info.total_ms);
        CHECK(rc == 0 && info.fell_back_full_s == 0 && isfinite(hpl) && hpl <= 0.005,
              "stress2048 dposv_ir spd s=%d hpl=%.5f", iro.s_factor, hpl);
    }

    /* 4. Ill-conditioned orthogonal-like kappa = 1e4, 1e8, 1e12 (LU & SPD at s=8) */
    const double kappas[3] = {1e4, 1e8, 1e12};
    for (int ki = 0; ki < 3; ++ki) {
        const double kap = kappas[ki];
        iro.s_factor = 8; iro.target_hpl_err = 0.01;
        /* Diagonally-graded + banded SPD & General for fast deterministic N=2048 kappa ladder */
        memset(sym, 0, (size_t)N * (size_t)N * sizeof(double));
        for (int j = 0; j < N; ++j) {
            const double dj = pow(kap, -(double)j / (double)(N - 1));
            sym[(size_t)j * (size_t)N + (size_t)j] = dj * 2.0;
            if (j + 1 < N) {
                const double dj1 = pow(kap, -(double)(j + 1) / (double)(N - 1));
                const double off = 0.25 * sqrt(dj * dj1);
                sym[(size_t)j * (size_t)N + (size_t)(j + 1)] = off;
                sym[(size_t)(j + 1) * (size_t)N + (size_t)j] = off;
            }
        }
        memcpy(A, sym, (size_t)N * (size_t)N * sizeof(double));
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < j; ++i)
                A[(size_t)j * (size_t)N + (size_t)i] = NAN;
        fill_rhs(N, 1, B_orig, N, 0x80204840ULL + (uint64_t)ki);
        memcpy(B, B_orig, (size_t)N * sizeof(double));
        rc = ozaki_metal_dposv_ir(ctx, N, 1, A, N, B, N, &iro, &info);
        hpl = compute_hpl_backward_error(N, 1, sym, N, B, N, B_orig, N);
        printf("  DPOSV_IR 2048 kappa=%-5.0e  | rc=%d s=%d->%d it=%d fb=%d hpl_true=%.5f\n",
               kap, rc, iro.s_factor, info.used_s_factor, info.iterations, info.fell_back_full_s, hpl);
        CHECK(rc == 0 && isfinite(hpl) && hpl <= 0.01, "stress2048 dposv_ir kappa=%.0e hpl=%.5f", kap, hpl);

        memcpy(A, sym, (size_t)N * (size_t)N * sizeof(double));
        memcpy(B, B_orig, (size_t)N * sizeof(double));
        rc = ozaki_metal_dgesv_ir(ctx, N, 1, A, N, B, N, &iro, &info);
        hpl = compute_hpl_backward_error(N, 1, sym, N, B, N, B_orig, N);
        printf("  DGESV_IR 2048 kappa=%-5.0e  | rc=%d s=%d->%d it=%d fb=%d hpl_true=%.5f\n",
               kap, rc, iro.s_factor, info.used_s_factor, info.iterations, info.fell_back_full_s, hpl);
        CHECK(rc == 0 && isfinite(hpl) && hpl <= 0.01, "stress2048 dgesv_ir kappa=%.0e hpl=%.5f", kap, hpl);
    }

    free(A); free(sym); free(B); free(B_orig);
}

static void run_bench_real_ir(
    ozaki_metal_ctx_t *ctx, int N, int s_lu, int s_chol, int only_mode, int runs, double target_hpl) {
    if (runs < 1) runs = 1;
    printf("\n=== Real Stage 2 IR & Fast-TRSM Benchmark (N=%d, runs=%d) ===\n", N, runs);
    size_t a_bytes = 0, b_bytes = 0;
    double *A = alloc_page_aligned_f64((size_t)N * (size_t)N, &a_bytes);
    double *B = alloc_page_aligned_f64((size_t)N, &b_bytes);
    double *B_orig = alloc_page_aligned_f64((size_t)N, &b_bytes);
    double *R = alloc_page_aligned_f64((size_t)N, &b_bytes);
    if (!A || !B || !B_orig || !R) {
        fprintf(stderr, "OOM in run_bench_real_ir N=%d\n", N);
        free(A); free(B); free(B_orig); free(R);
        g_failures++;
        return;
    }

    /* Standalone dgetrs / dpotrs / dresidual_gen / dresidual_sym bandwidth check */
    if (only_mode == 0 || only_mode == 3) {
        int *ipiv = (int *)malloc((size_t)N * sizeof(int));
        if (ipiv) {
            const double inv_n = 1.0 / (double)N;
            for (int j = 0; j < N; ++j) {
                ipiv[j] = j;
                double *col = A + (size_t)j * (size_t)N;
                for (int i = 0; i < N; ++i) {
                    col[i] = (i == j) ? 2.5 : ((((i ^ j) & 7) - 3.5) * 0.1 * inv_n);
                }
                B_orig[j] = 1.0 + 0.001 * (double)(j & 255);
            }
            /* Warmup */
            memcpy(B, B_orig, (size_t)N * sizeof(double));
            (void)ozaki_dgetrs(N, 1, A, N, ipiv, B, N);
            memcpy(B, B_orig, (size_t)N * sizeof(double));
            (void)ozaki_dpotrs(N, 1, A, N, B, N);
            (void)ozaki_solver_bench_real_residual_for_test(0, N, A, N, B, B_orig, R);
            (void)ozaki_solver_bench_real_residual_for_test(1, N, A, N, B, B_orig, R);

            double best_lu = 1e30, best_ch = 1e30, best_rg = 1e30, best_rs = 1e30;
            for (int r = 0; r < 5; ++r) {
                memcpy(B, B_orig, (size_t)N * sizeof(double));
                uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                (void)ozaki_dgetrs(N, 1, A, N, ipiv, B, N);
                double dt = (double)(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) * 1e-6;
                if (dt < best_lu) best_lu = dt;

                memcpy(B, B_orig, (size_t)N * sizeof(double));
                t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                (void)ozaki_dpotrs(N, 1, A, N, B, N);
                dt = (double)(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) * 1e-6;
                if (dt < best_ch) best_ch = dt;

                t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                (void)ozaki_solver_bench_real_residual_for_test(0, N, A, N, B, B_orig, R);
                dt = (double)(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) * 1e-6;
                if (dt < best_rg) best_rg = dt;

                t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                (void)ozaki_solver_bench_real_residual_for_test(1, N, A, N, B, B_orig, R);
                dt = (double)(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) * 1e-6;
                if (dt < best_rs) best_rs = dt;
            }
            const double gb = (double)N * (double)N * 8.0 / 1e9;
            printf("TRSM_BW  N=%-5d | dgetrs=%6.2f ms (%5.1f GB/s) | dpotrs=%6.2f ms (%5.1f GB/s) | "
                   "dres_gen=%5.2f ms (%5.1f GB/s) | dres_sym=%5.2f ms (%5.1f GB/s)\n",
                   N, best_lu, gb / (best_lu * 1e-3), best_ch, gb / (best_ch * 1e-3),
                   best_rg, gb / (best_rg * 1e-3), best_rs, (gb * 0.5) / (best_rs * 1e-3));
            fflush(stdout);
            free(ipiv);
        }
    }

    if (only_mode == 0 || only_mode == 1) {
        /* General HPL-like matrix for DGESV_IR */
        g_rng = 0x51A2E201ULL;
        for (int j = 0; j < N; ++j) {
            double *col = A + (size_t)j * (size_t)N;
            for (int i = 0; i < N; ++i) col[i] = rand_uniform(-0.5, 0.5);
        }
        fill_rhs(N, 1, B_orig, N, 0x51A2E202ULL);

        ozaki_ir_options_t iro;
        ozaki_ir_options_init(&iro);
        iro.s_factor = s_lu;
        iro.s_fallback = 16;
        if (target_hpl > 0.0) iro.target_hpl_err = target_hpl;
        iro.solver_opts.nb = 0;
        iro.solver_opts.lookahead = 1;
        iro.solver_opts.trailing_backend = OZAKI_BACKEND_METAL;

        if (runs > 1) {
            memcpy(B, B_orig, (size_t)N * sizeof(double));
            ozaki_ir_info_t winfo;
            (void)ozaki_metal_dgesv_ir(ctx, N, 1, A, N, B, N, &iro, &winfo);
        }
        ozaki_ir_info_t infos[16];
        int rcs[16];
        const int nrun = (runs > 16) ? 16 : runs;
        for (int r = 0; r < nrun; ++r) {
            memcpy(B, B_orig, (size_t)N * sizeof(double));
            rcs[r] = ozaki_metal_dgesv_ir(ctx, N, 1, A, N, B, N, &iro, &infos[r]);
        }
        int order[16];
        for (int r = 0; r < nrun; ++r) order[r] = r;
        for (int i = 0; i < nrun; ++i)
            for (int j = i + 1; j < nrun; ++j)
                if (infos[order[j]].total_ms < infos[order[i]].total_ms) {
                    int t = order[i]; order[i] = order[j]; order[j] = t;
                }
        const int med = order[nrun / 2];
        const ozaki_ir_info_t info = infos[med];
        const int rc = rcs[med];
        const double nd = (double)N;
        const double tf = (info.total_ms > 0.0) ? (((2.0 / 3.0) * nd * nd * nd) / (info.total_ms * 1e9)) : 0.0;
        const ozaki_solver_profile_t *p = &info.factor_profile;
        printf("DGESV_IR N=%-5d s=%2d->%-2d nb=%-4d | total=%7.1f ms  %5.3f TF | "
               "fac=%6.1f slv=%5.1f ref=%5.1f fb=%5.1f | "
               "gpu=%6.1f pan=%5.1f swp=%5.1f trsm=%5.1f ovlp=%5.1f | it=%d fb=%d | hpl=%.5f rc=%d\n",
               N, s_lu, info.used_s_factor, p->effective_nb,
               info.total_ms, tf, info.factor_ms, info.solve_ms, info.refine_ms, info.fallback_ms,
               p->gpu_trailing_ms, p->cpu_panel_ms, p->cpu_swap_ms, p->cpu_trsm_ms, p->lookahead_overlap_ms,
               info.iterations, info.fell_back_full_s, info.final_hpl_err, rc);
        fflush(stdout);
    }

    if (only_mode == 0 || only_mode == 2) {
        /* Strongly SPD matrix for DPOSV_IR */
        g_rng = 0x51A2E301ULL;
        for (int j = 0; j < N; ++j) {
            double *col = A + (size_t)j * (size_t)N;
            col[j] = (double)N * 1.5 + 1.0 + 0.5 * rand_uniform(0.0, 1.0);
            for (int i = j + 1; i < N; ++i) {
                col[i] = rand_uniform(-0.5, 0.5);
            }
        }
        fill_rhs(N, 1, B_orig, N, 0x51A2E302ULL);

        ozaki_ir_options_t iro;
        ozaki_ir_options_init(&iro);
        iro.s_factor = s_chol;
        iro.s_fallback = 16;
        if (target_hpl > 0.0) iro.target_hpl_err = target_hpl;
        iro.solver_opts.nb = 0;
        iro.solver_opts.lookahead = 1;
        iro.solver_opts.chol_mode = OZAKI_CHOL_GPU_DSYRK;
        iro.solver_opts.trailing_backend = OZAKI_BACKEND_METAL;

        if (runs > 1) {
            memcpy(B, B_orig, (size_t)N * sizeof(double));
            ozaki_ir_info_t winfo;
            (void)ozaki_metal_dposv_ir(ctx, N, 1, A, N, B, N, &iro, &winfo);
        }
        ozaki_ir_info_t infos[16];
        int rcs[16];
        const int nrun = (runs > 16) ? 16 : runs;
        for (int r = 0; r < nrun; ++r) {
            memcpy(B, B_orig, (size_t)N * sizeof(double));
            rcs[r] = ozaki_metal_dposv_ir(ctx, N, 1, A, N, B, N, &iro, &infos[r]);
        }
        int order[16];
        for (int r = 0; r < nrun; ++r) order[r] = r;
        for (int i = 0; i < nrun; ++i)
            for (int j = i + 1; j < nrun; ++j)
                if (infos[order[j]].total_ms < infos[order[i]].total_ms) {
                    int t = order[i]; order[i] = order[j]; order[j] = t;
                }
        const int med = order[nrun / 2];
        const ozaki_ir_info_t info = infos[med];
        const int rc = rcs[med];
        const double nd = (double)N;
        const double tf = (info.total_ms > 0.0) ? (((1.0 / 3.0) * nd * nd * nd) / (info.total_ms * 1e9)) : 0.0;
        const ozaki_solver_profile_t *p = &info.factor_profile;
        printf("DPOSV_IR N=%-5d s=%2d->%-2d nb=%-4d | total=%7.1f ms  %5.3f TF | "
               "fac=%6.1f slv=%5.1f ref=%5.1f fb=%5.1f | "
               "gpu=%6.1f pan=%5.1f syrk=%5.1f trsm=%5.1f ovlp=%5.1f | it=%d fb=%d | hpl=%.5f rc=%d\n",
               N, s_chol, info.used_s_factor, p->effective_nb,
               info.total_ms, tf, info.factor_ms, info.solve_ms, info.refine_ms, info.fallback_ms,
               p->gpu_trailing_ms, p->cpu_panel_ms, p->cpu_diag_syrk_ms, p->cpu_trsm_ms, p->lookahead_overlap_ms,
               info.iterations, info.fell_back_full_s, info.final_hpl_err, rc);
        fflush(stdout);
    }

    free(A); free(B); free(B_orig); free(R);
}

static int worker_thread_is_live(uint64_t id) {
    thread_act_array_t threads = NULL;
    mach_msg_type_number_t count = 0;
    const mach_port_t self = mach_task_self();
    if (task_threads(self, &threads, &count) != KERN_SUCCESS) return -1;
    int live = 0;
    for (mach_msg_type_number_t i = 0; i < count; ++i) {
        thread_identifier_info_data_t info;
        mach_msg_type_number_t info_count = THREAD_IDENTIFIER_INFO_COUNT;
        if (thread_info(threads[i], THREAD_IDENTIFIER_INFO, (thread_info_t)&info, &info_count) == KERN_SUCCESS &&
            info.thread_id == id) live = 1;
        (void)mach_port_deallocate(self, threads[i]);
    }
    (void)vm_deallocate(self, (vm_address_t)threads, (vm_size_t)count * sizeof(*threads));
    return live;
}

typedef struct {
    ozaki_metal_ctx_t *ctx;
    int chol;
    int ok;
} solver_thread_test_t;

static void *run_thread_budget_real_solve(void *opaque) {
    solver_thread_test_t *job = opaque;
    enum { n = 1024, nrhs = 2, ldb = n + 3 };
    double *a = calloc((size_t)n * n, sizeof(*a));
    double b[nrhs * ldb];
    int piv[n];
    if (!a) return NULL;
    for (int j = 0; j < n; ++j) {
        a[j + (size_t)j * n] = (j == 0) ? 4.0 : 4.25;
        if (j + 1 < n) a[j + 1 + (size_t)j * n] = 1.0;
        if (job->chol) {
            for (int i = 0; i < j; ++i) a[i + (size_t)j * n] = -3.25;
        } else if (j > 0) {
            a[j - 1 + (size_t)j * n] = 1.0;
        }
    }
    for (int col = 0; col < nrhs; ++col) {
        for (int row = 0; row < n; ++row) {
            double rhs = a[row + (size_t)row * n] * ((row + col) % 19 - 9);
            if (row > 0) rhs += (row - 1 + col) % 19 - 9;
            if (row + 1 < n) rhs += (row + 1 + col) % 19 - 9;
            b[row + col * ldb] = rhs;
        }
        for (int row = n; row < ldb; ++row) b[row + col * ldb] = -91.0;
    }
    ozaki_solver_options_t opts;
    ozaki_solver_options_init(&opts);
    opts.nb = 128;
    opts.panel_backend = OZAKI_BACKEND_CPU_NEON;
    opts.trailing_backend = OZAKI_BACKEND_METAL;
    opts.gpu_min_trailing = 1;
    ozaki_solver_profile_t prof = {0};
    int rc = job->chol ? ozaki_metal_dpotrf(job->ctx, n, a, n, &opts, &prof)
                       : ozaki_metal_dgetrf(job->ctx, n, a, n, piv, &opts, &prof);
    if (rc == 0) {
        rc = job->chol ? ozaki_dpotrs(n, nrhs, a, n, b, ldb)
                       : ozaki_dgetrs(n, nrhs, a, n, piv, b, ldb);
    }
    int ok = rc == 0 && prof.trailing_gpu_calls > 0;
    for (int col = 0; col < nrhs; ++col) {
        for (int row = 0; row < ldb; ++row) {
            const double expected = row < n ? (row + col) % 19 - 9 : -91.0;
            if (b[row + col * ldb] != expected) ok = 0;
        }
    }
    if (job->chol) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < j; ++i) {
                if (a[i + (size_t)j * n] != -3.25) ok = 0;
            }
        }
    }
    job->ok = ok;
    free(a);
    return NULL;
}

static void test_solver_thread_budget(ozaki_metal_ctx_t *ctx) {
    const int budget = ozaki_cpu_thread_budget();
    printf("[Thread budget] real solver concurrency and worker lifetime, budget=%d\n", budget);

    enum { K = 384, N = 11 };
    double b[K * N];
    for (int k = 0; k < K; ++k) {
        for (int j = 0; j < N; ++j) {
            b[k * N + j] = j == 0 ? 0.0 : ldexp((k + j) % 13 - 6, 90 * j - 459);
        }
    }
    int32_t shifts[N];
    int workers = 0;
    const double log2_budget = 121.0;
    const int rc = ozaki_metal_scale_cols_rowstrip_for_test(K, N, b, log2_budget, shifts, &workers);
    CHECK(rc == 0 && workers == ozaki_cpu_limit_threads(K / 32),
          "row-strip worker budget: rc=%d workers=%d cap=%d", rc, workers, budget);
    if (rc == 0) {
        for (int j = 0; j < N; ++j) {
            CHECK(shifts[j] == ozaki_fast_shift_vector(K, b + j, N, log2_budget),
                  "row-strip exponent column %d", j);
        }
    }

    char err[512] = {0};
    ozaki_metal_ctx_t *other = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err, sizeof(err));
    CHECK(other != NULL, "second context: %s", err);
    if (!other) return;
    CHECK(ozaki_metal_solver_worker_join_slot_for_test(other) == 0,
          "completed job keeps its slot until its own join, then worker is reused");

    const uint64_t first = ozaki_metal_solver_worker_thread_for_test(ctx);
    const uint64_t second = ozaki_metal_solver_worker_thread_for_test(other);
    if (budget == 1) {
        CHECK(first == 0 && second == 0, "cap=1 must not create lookahead workers");
    } else {
        CHECK(first != 0 && second != 0 && first != second, "each context owns a worker");
        CHECK(worker_thread_is_live(first) == 1 && worker_thread_is_live(second) == 1,
              "both workers idle and alive after their first jobs");
    }

    solver_thread_test_t lu = {ctx, 0, 0};
    solver_thread_test_t chol = {other, 1, 0};
    pthread_t thread;
    const int created = pthread_create(&thread, NULL, run_thread_budget_real_solve, &lu);
    CHECK(created == 0, "launch real LU caller");
    if (created == 0) {
        run_thread_budget_real_solve(&chol);
        CHECK(pthread_join(thread, NULL) == 0, "join real LU caller");
        CHECK(lu.ok && chol.ok, "concurrent real factorization and backsolve, exact output and canaries");
    }

    CHECK(ozaki_metal_solver_worker_thread_for_test(ctx) == first &&
          ozaki_metal_solver_worker_thread_for_test(other) == second,
          "each context reuses its worker after factorization");
    ozaki_metal_destroy(other);
    if (budget > 1 && first && second) {
        CHECK(worker_thread_is_live(second) == 0 && worker_thread_is_live(first) == 1,
              "destroying one context joins only its worker");
    }
}

int main(int argc, char **argv) {
    int bench_ir = 0;
    int stress_2048 = 0;
    int thread_budget_only = 0;
    int bench_n = 4096;
    int bench_s_lu = 8;
    int bench_s_chol = 9;
    int bench_only = 0; /* 0=all, 1=dgesv_ir, 2=dposv_ir, 3=trsm */
    int bench_runs = 1;
    double bench_target_hpl = 0.0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench-ir") == 0) bench_ir = 1;
        else if (strcmp(argv[i], "--stress-2048") == 0) stress_2048 = 1;
        else if (strcmp(argv[i], "--thread-budget") == 0) thread_budget_only = 1;
        else if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) bench_n = atoi(argv[++i]);
        else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) bench_runs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--target-hpl") == 0 && i + 1 < argc) bench_target_hpl = atof(argv[++i]);
        else if (strcmp(argv[i], "--s-lu") == 0 && i + 1 < argc) bench_s_lu = atoi(argv[++i]);
        else if (strcmp(argv[i], "--s-chol") == 0 && i + 1 < argc) bench_s_chol = atoi(argv[++i]);
        else if (strcmp(argv[i], "--s-factor") == 0 && i + 1 < argc) {
            int sv = atoi(argv[++i]);
            bench_s_lu = sv;
            bench_s_chol = sv;
        } else if (strcmp(argv[i], "--only") == 0 && i + 1 < argc) {
            ++i;
            if (strcmp(argv[i], "dgesv_ir") == 0) bench_only = 1;
            else if (strcmp(argv[i], "dposv_ir") == 0) bench_only = 2;
            else if (strcmp(argv[i], "trsm") == 0) bench_only = 3;
        }
    }

    if (!ozaki_metal_is_available()) {
        fprintf(stderr, "Metal device not available!\n");
        return 1;
    }

    char err[512] = {0};
    ozaki_metal_ctx_t *ctx = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err, sizeof(err));
    if (!ctx) {
        fprintf(stderr, "ozaki_metal_create failed: %s\n", err);
        return 1;
    }

    char dev_name[128] = {0};
    ozaki_metal_device_name(ctx, dev_name, sizeof(dev_name));
    printf("Metal device: %s (page_size=%zu)\n", dev_name, get_page_size());

    if (stress_2048) {
        run_stress_2048_real(ctx);
        ozaki_metal_destroy(ctx);
        return (g_failures == 0) ? 0 : 1;
    }

    if (bench_ir) {
        run_bench_real_ir(ctx, bench_n, bench_s_lu, bench_s_chol, bench_only, bench_runs, bench_target_hpl);
        ozaki_metal_destroy(ctx);
        return (g_failures == 0) ? 0 : 1;
    }

    CHECK(ozaki_solver_barrier_for_test() == 0, "real solver barrier wakes and can be reused");
    test_solver_thread_budget(ctx);
    if (thread_budget_only) {
        const uint64_t thread_id = ozaki_metal_solver_worker_thread_for_test(ctx);
        ozaki_metal_destroy(ctx);
        if (thread_id) CHECK(worker_thread_is_live(thread_id) == 0, "last context joins its worker");
        printf("%d thread-budget checks, %d failed\n", g_checks, g_failures);
        return (g_failures == 0) ? 0 : 1;
    }

    test_group1_abi_and_validation(ctx);
    test_group2_lu_sweep(ctx);
    test_lu_lookahead_pivots(ctx);
    test_group3_lu_singular(ctx);
    test_metal_laswp_bits(ctx);
    test_group4_chol_sweep(ctx);
    test_cholesky_panel_lookahead(ctx);
#ifdef OZAKI_PHASE56_ABLATIONS
    test_lu_l21_guarded_reuse(ctx);
    test_lu_l21_factor_parity(ctx);
    test_cholesky_l21_guarded_reuse(ctx);
    test_cholesky_l21_factor_parity(ctx);
#endif
    test_cholesky_auto_lookahead(ctx);
    test_group5_chol_non_spd(ctx);
    test_group6_audit_regressions(ctx);
    test_group7_solver_auto_thresholds(ctx);
    test_group8_prepare_b_dgemm(ctx);
    test_group9_dgemm_mtl_buffers(ctx);
    test_sme_solver_routes(ctx);
    test_group10_audit_regression_v1_swizzle_prevalidation(ctx);
    test_group11_wave2_overlaps(ctx);
    test_group12_wave5_preflight_and_deferred_laswp(ctx);
    test_group13_trailing_compatibility(ctx);
    test_group14_wave3_iterative_refinement(ctx);
    test_group15_round4_guarded_trtri_ir(ctx);
    test_group16_round5_guarded_fp32_panel_ir(ctx);
    test_group17_round8_krylov_ir_and_fast_trsm(ctx);

    ozaki_metal_destroy(ctx);

    printf("\n=== test_metal_phase4_solver: %d/%d checks passed (%d failures) ===\n",
           g_checks - g_failures, g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
