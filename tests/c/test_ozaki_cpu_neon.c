#ifdef __APPLE__
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#else
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#endif

#include "ozaki_cpu_blas.h"
#include "../../csrc/ozaki_cpu_threads.h"
#include "../../csrc/sme/ozaki_sme_internal.h"

#include <dlfcn.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/wait.h>
#ifdef __APPLE__
#include <pthread.h>
#include <pthread/qos.h>
#include <sched.h>
#include <stdatomic.h>
#include <sys/sysctl.h>
#endif

static int g_failures = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static uint64_t rng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static double rng_uniform(uint64_t *state) {
    return ((double)(rng_next(state) >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static uint64_t f64_bits(double x) {
    uint64_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static double make_sentinel_nan(uint64_t tag) {
    uint64_t bits = 0x7ff8000000000001ULL | (tag & 0x0007ffffffffffffULL);
    double d = 0.0;
    memcpy(&d, &bits, sizeof(d));
    return d;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void fill_matrix_with_canary(
    double *buf, int outer, int inner, int ld, uint64_t *seed, double canary)
{
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            buf[(size_t)o * (size_t)ld + (size_t)i] = rng_uniform(seed);
        }
        for (int i = inner; i < ld; i++) {
            buf[(size_t)o * (size_t)ld + (size_t)i] = canary;
        }
    }
}

static void verify_canary(
    const double *buf, int outer, int inner, int ld, double canary, const char *label)
{
    uint64_t cb = f64_bits(canary);
    for (int o = 0; o < outer; o++) {
        for (int i = inner; i < ld; i++) {
            uint64_t got = f64_bits(buf[(size_t)o * (size_t)ld + (size_t)i]);
            if (got != cb) {
                CHECK(0, "%s: padding canary corrupted at outer=%d inner=%d", label, o, i);
                return;
            }
        }
    }
}

/* ============================================================================
 * 1. DGEMM Exhaustive Tests vs Accelerate
 * ============================================================================ */

static void test_dgemm_case(
    int order, int ta, int tb,
    int M, int N, int K,
    int pad_a, int pad_b, int pad_c,
    double alpha, double beta,
    int poison_c_nan,
    uint64_t *seed)
{
    int a_outer, a_inner, b_outer, b_inner, c_outer, c_inner;
    if (order == OZAKI_CPU_ROW_MAJOR) {
        c_outer = M; c_inner = N;
        a_outer = (ta == OZAKI_CPU_NO_TRANS) ? M : K;
        a_inner = (ta == OZAKI_CPU_NO_TRANS) ? K : M;
        b_outer = (tb == OZAKI_CPU_NO_TRANS) ? K : N;
        b_inner = (tb == OZAKI_CPU_NO_TRANS) ? N : K;
    } else {
        c_outer = N; c_inner = M;
        a_outer = (ta == OZAKI_CPU_NO_TRANS) ? K : M;
        a_inner = (ta == OZAKI_CPU_NO_TRANS) ? M : K;
        b_outer = (tb == OZAKI_CPU_NO_TRANS) ? N : K;
        b_inner = (tb == OZAKI_CPU_NO_TRANS) ? K : N;
    }

    int lda = a_inner + pad_a;
    int ldb = b_inner + pad_b;
    int ldc = c_inner + pad_c;

    size_t sa = (size_t)a_outer * (size_t)lda;
    size_t sb = (size_t)b_outer * (size_t)ldb;
    size_t sc = (size_t)c_outer * (size_t)ldc;

    double *A = (double *)malloc(sa * sizeof(double));
    double *B = (double *)malloc(sb * sizeof(double));
    double *C_neon = (double *)malloc(sc * sizeof(double));
    double *C_ref  = (double *)malloc(sc * sizeof(double));
    CHECK(A && B && C_neon && C_ref, "malloc failed");
    if (!A || !B || !C_neon || !C_ref) {
        free(A); free(B); free(C_neon); free(C_ref);
        return;
    }

    double canary = make_sentinel_nan(0x12345ULL);
    fill_matrix_with_canary(A, a_outer, a_inner, lda, seed, canary);
    fill_matrix_with_canary(B, b_outer, b_inner, ldb, seed, canary);
    fill_matrix_with_canary(C_neon, c_outer, c_inner, ldc, seed, canary);
    if (poison_c_nan) {
        for (int o = 0; o < c_outer; o++) {
            for (int i = 0; i < c_inner; i++) {
                C_neon[(size_t)o * (size_t)ldc + (size_t)i] = make_sentinel_nan(0xDEADULL + (uint64_t)i);
            }
        }
    }
    memcpy(C_ref, C_neon, sc * sizeof(double));

    int rc_neon = ozaki_cpu_neon_dgemm(order, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C_neon, ldc);
    int rc_ref  = ozaki_cpu_accelerate_dgemm(order, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C_ref, ldc);
    CHECK(rc_neon == 0 && rc_ref == 0,
          "dgemm rc mismatch: neon=%d ref=%d (ord=%d ta=%d tb=%d M=%d N=%d K=%d)",
          rc_neon, rc_ref, order, ta, tb, M, N, K);

    verify_canary(C_neon, c_outer, c_inner, ldc, canary, "dgemm C_neon");

    double max_diff = 0.0;
    double max_ref = 0.0;
    for (int o = 0; o < c_outer; o++) {
        for (int i = 0; i < c_inner; i++) {
            double v1 = C_neon[(size_t)o * (size_t)ldc + (size_t)i];
            double v2 = C_ref[(size_t)o * (size_t)ldc + (size_t)i];
            if (isnan(v1) || isnan(v2)) {
                CHECK(0, "Unexpected NaN at o=%d i=%d (ord=%d ta=%d tb=%d M=%d N=%d K=%d alpha=%g beta=%g poison=%d)",
                      o, i, order, ta, tb, M, N, K, alpha, beta, poison_c_nan);
                goto cleanup;
            }
            double diff = fabs(v1 - v2);
            if (diff > max_diff) max_diff = diff;
            if (fabs(v2) > max_ref) max_ref = fabs(v2);
        }
    }

    double scale = (max_ref > 1.0) ? max_ref : 1.0;
    double tol = 64.0 * DBL_EPSILON * ((double)K + 1.0) * scale;
    CHECK(max_diff <= tol,
          "dgemm mismatch ord=%d ta=%d tb=%d M=%d N=%d K=%d pad=(%d,%d,%d) alpha=%g beta=%g: max_diff=%.3e tol=%.3e",
          order, ta, tb, M, N, K, pad_a, pad_b, pad_c, alpha, beta, max_diff, tol);

cleanup:
    free(A); free(B); free(C_neon); free(C_ref);
}

static void test_dgemm_suite(void) {
    printf("[1/7] Testing ozaki_cpu_neon_dgemm vs Accelerate across all 8 layouts & shapes...\n");
    CHECK(ozaki_cpu_accelerate_available() == 1, "Accelerate must be available on macOS");

    uint64_t seed = 0x9e3779b97f4a7c15ULL;
    const int orders[2] = {OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_COL_MAJOR};
    const int trans[2]  = {OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS};

    const int shapes[][3] = {
        {1, 1, 1},
        {1, 5, 1},
        {5, 1, 1},
        {1, 1, 7},
        {2, 3, 4},
        {3, 5, 7},
        {4, 4, 4},
        {5, 5, 5},
        {7, 11, 13},
        {37, 53, 71},
        {129, 257, 131},
        {131, 65, 260},   /* multi-KC + GCD M-parallel */
        {65, 260, 131},   /* GCD N-parallel (n_ntiles > n_mtiles) */
        {300, 300, 300}   /* multi-MC, multi-NC, multi-KC + GCD */
    };
    int nshapes = (int)(sizeof(shapes) / sizeof(shapes[0]));

    for (int oi = 0; oi < 2; oi++) {
        for (int tai = 0; tai < 2; tai++) {
            for (int tbi = 0; tbi < 2; tbi++) {
                for (int si = 0; si < nshapes; si++) {
                    int M = shapes[si][0], N = shapes[si][1], K = shapes[si][2];
                    int pad_a = (si % 3 == 1) ? 7 : 0;
                    int pad_b = (si % 3 == 2) ? 5 : 0;
                    int pad_c = (si % 2 == 1) ? 9 : 0;
                    double alpha = (si % 4 == 0) ? 1.0 : ((si % 4 == 1) ? -1.0 : ((si % 4 == 2) ? 1.75 : -0.35));
                    double beta  = (si % 3 == 0) ? 0.0 : ((si % 3 == 1) ? 1.0 : -0.6);
                    int poison = (beta == 0.0);
                    test_dgemm_case(orders[oi], trans[tai], trans[tbi],
                                    M, N, K, pad_a, pad_b, pad_c,
                                    alpha, beta, poison, &seed);
                }
            }
        }
    }

    /* Dedicated alpha/beta matrix on non-trivial shape with K > KC */
    const double alphas[] = {0.0, -0.0, 1.0, -1.0, 2.5, -0.125};
    const double betas[]  = {0.0, -0.0, 1.0, -1.0, 0.75, -2.25};
    for (int ai = 0; ai < 6; ai++) {
        for (int bi = 0; bi < 6; bi++) {
            int poison = (betas[bi] == 0.0);
            test_dgemm_case(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS,
                            19, 23, 271, 3, 5, 7, alphas[ai], betas[bi], poison, &seed);
            test_dgemm_case(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_TRANS, OZAKI_CPU_NO_TRANS,
                            23, 19, 271, 5, 3, 7, alphas[ai], betas[bi], poison, &seed);
        }
    }

    /* Optional OpenBLAS smoke parity if configured */
    if (ozaki_cpu_openblas_available()) {
        printf("  OpenBLAS detected: cross-checking NEON vs OpenBLAS...\n");
        int M = 67, N = 59, K = 73;
        double *A = (double *)malloc((size_t)M * (size_t)K * sizeof(double));
        double *B = (double *)malloc((size_t)K * (size_t)N * sizeof(double));
        double *C1 = (double *)calloc((size_t)M * (size_t)N, sizeof(double));
        double *C2 = (double *)calloc((size_t)M * (size_t)N, sizeof(double));
        fill_matrix_with_canary(A, M, K, K, &seed, 0.0);
        fill_matrix_with_canary(B, K, N, N, &seed, 0.0);
        CHECK(ozaki_cpu_neon_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                   M, N, K, 1.25, A, K, B, N, 0.0, C1, N) == 0, "neon openblas cmp");
        CHECK(ozaki_cpu_openblas_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                       M, N, K, 1.25, A, K, B, N, 0.0, C2, N) == 0, "openblas dgemm");
        double md = 0.0;
        for (int i = 0; i < M * N; i++) {
            double d = fabs(C1[i] - C2[i]);
            if (d > md) md = d;
        }
        CHECK(md < 1e-11, "NEON vs OpenBLAS max diff %.3e", md);
        free(A); free(B); free(C1); free(C2);
    } else {
        double dummy = 1.0;
        CHECK(ozaki_cpu_openblas_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                       1, 1, 1, 1.0, &dummy, 1, &dummy, 1, 0.0, &dummy, 1) == -1,
              "unavailable OpenBLAS should return -1");
    }
}

/* ============================================================================
 * 2. Edge Cases: M=0/N=0/K=0, alpha=0, scale_c, NaN/Inf Propagation, Bad Args
 * ============================================================================ */

static void test_dgemm_edge_cases(void) {
    printf("[2/7] Testing DGEMM & scale_c edge cases (zero dims, NULL A/B, NaN/Inf, GCD scale)...\n");

    /* M == 0 / N == 0: NULL pointers must not crash */
    CHECK(ozaki_cpu_neon_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                               0, 5, 7, 1.0, NULL, 0, NULL, 0, 1.0, NULL, 0) == 0, "M=0");
    CHECK(ozaki_cpu_neon_dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_TRANS, OZAKI_CPU_TRANS,
                               5, 0, 7, 1.0, NULL, 0, NULL, 0, 1.0, NULL, 0) == 0, "N=0");
    CHECK(ozaki_cpu_accelerate_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                     0, 5, 7, 1.0, NULL, 0, NULL, 0, 1.0, NULL, 0) == 0, "accel M=0");

    /* alpha == 0 or K == 0: A and B are NULL and must NEVER be dereferenced */
    {
        int M = 17, N = 13, ldc = 21;
        double *C = (double *)malloc((size_t)M * (size_t)ldc * sizeof(double));
        double canary = make_sentinel_nan(0xAA01ULL);
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) C[(size_t)i * (size_t)ldc + (size_t)j] = make_sentinel_nan(0xBBULL);
            for (int j = N; j < ldc; j++) C[(size_t)i * (size_t)ldc + (size_t)j] = canary;
        }
        /* alpha=0, beta=0 -> zeroes C without reading NaN-poisoned C0 */
        CHECK(ozaki_cpu_neon_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                   M, N, 100, 0.0, NULL, 0, NULL, 0, 0.0, C, ldc) == 0, "alpha=0 beta=0");
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                CHECK(f64_bits(C[(size_t)i * (size_t)ldc + (size_t)j]) == 0ULL, "expected +0.0");
            }
        }
        verify_canary(C, M, N, ldc, canary, "alpha=0 beta=0 canary");

        /* K=0, beta=2.5 -> scales C without touching NULL A/B */
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) C[(size_t)i * (size_t)ldc + (size_t)j] = (double)(i + 1) * 0.5 - (double)j;
        }
        CHECK(ozaki_cpu_neon_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                   M, N, 0, 3.0, NULL, 0, NULL, 0, 2.5, C, ldc) == 0, "K=0 beta=2.5");
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                double exp_v = ((double)(i + 1) * 0.5 - (double)j) * 2.5;
                CHECK(C[(size_t)i * (size_t)ldc + (size_t)j] == exp_v, "K=0 scale mismatch");
            }
        }
        verify_canary(C, M, N, ldc, canary, "K=0 beta=2.5 canary");

        /* K=0, beta=1.0 -> exact no-op */
        double before = C[0];
        CHECK(ozaki_cpu_neon_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                   M, N, 0, 9.0, NULL, 0, NULL, 0, 1.0, C, ldc) == 0, "K=0 beta=1");
        CHECK(C[0] == before, "K=0 beta=1 mutated C");
        free(C);
    }

    /* Large scale_c exercising GCD path (>= 65536 elems) for beta=0 and beta=-1.5 */
    {
        int M = 301, N = 259, ldc = 271;
        size_t sz = (size_t)M * (size_t)ldc;
        double *C = (double *)malloc(sz * sizeof(double));
        double canary = make_sentinel_nan(0xCC01ULL);
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) C[(size_t)i * (size_t)ldc + (size_t)j] = make_sentinel_nan(0x11ULL);
            for (int j = N; j < ldc; j++) C[(size_t)i * (size_t)ldc + (size_t)j] = canary;
        }
        CHECK(ozaki_cpu_neon_scale_c(OZAKI_CPU_ROW_MAJOR, M, N, 0.0, C, ldc) == 0, "GCD scale beta=0");
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                if (f64_bits(C[(size_t)i * (size_t)ldc + (size_t)j]) != 0ULL) {
                    CHECK(0, "GCD scale beta=0 failed at %d,%d", i, j);
                    break;
                }
            }
        }
        verify_canary(C, M, N, ldc, canary, "GCD scale beta=0");

        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) C[(size_t)i * (size_t)ldc + (size_t)j] = (double)(i - j);
        }
        CHECK(ozaki_cpu_neon_scale_c(OZAKI_CPU_ROW_MAJOR, M, N, -1.5, C, ldc) == 0, "GCD scale beta=-1.5");
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                if (C[(size_t)i * (size_t)ldc + (size_t)j] != (double)(i - j) * (-1.5)) {
                    CHECK(0, "GCD scale beta=-1.5 failed at %d,%d", i, j);
                    break;
                }
            }
        }
        verify_canary(C, M, N, ldc, canary, "GCD scale beta=-1.5");
        free(C);
    }

    /* NaN / Inf propagation in A, B, C0 (beta != 0), alpha, beta */
    {
        double A[4] = {1.0, 2.0, 3.0, 4.0};
        double B[4] = {1.0, 0.0, 0.0, 1.0};
        double C[4] = {5.0, 6.0, 7.0, 8.0};

        /* NaN in A[0,0] must propagate to row 0 of C */
        A[0] = NAN;
        CHECK(ozaki_cpu_neon_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                   2, 2, 2, 1.0, A, 2, B, 2, 0.0, C, 2) == 0, "NaN in A");
        CHECK(isnan(C[0]) && isnan(C[1]) && !isnan(C[2]) && !isnan(C[3]), "NaN in A propagation");

        /* Inf in B[0,0] with A[0,0]=1 -> Inf; with A[1,0]=0 -> NaN (0*Inf) */
        A[0] = 1.0; A[1] = 0.0; A[2] = 0.0; A[3] = 1.0;
        B[0] = INFINITY; B[1] = 1.0; B[2] = 1.0; B[3] = 1.0;
        CHECK(ozaki_cpu_neon_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                   2, 2, 2, 1.0, A, 2, B, 2, 0.0, C, 2) == 0, "Inf in B");
        CHECK(isinf(C[0]) && C[0] > 0.0 && isnan(C[2]), "Inf / 0*Inf propagation");

        /* NaN in C0 with beta = 1.0 propagates; with beta = 0.0 does NOT */
        B[0] = 1.0;
        C[0] = NAN; C[1] = 1.0; C[2] = 1.0; C[3] = 1.0;
        CHECK(ozaki_cpu_neon_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                   2, 2, 2, 1.0, A, 2, B, 2, 1.0, C, 2) == 0, "NaN in C0 beta=1");
        CHECK(isnan(C[0]) && !isnan(C[1]), "NaN in C0 beta=1 propagation");

        /* NaN alpha with K > 0 propagates */
        C[0] = 0.0;
        CHECK(ozaki_cpu_neon_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                   2, 2, 2, NAN, A, 2, B, 2, 0.0, C, 2) == 0, "NaN alpha");
        CHECK(isnan(C[0]) && isnan(C[3]), "NaN alpha propagation");

        /* NaN beta with beta != 0 propagates */
        C[0] = 1.0; C[1] = 1.0; C[2] = 1.0; C[3] = 1.0;
        CHECK(ozaki_cpu_neon_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                   2, 2, 2, 1.0, A, 2, B, 2, NAN, C, 2) == 0, "NaN beta");
        CHECK(isnan(C[0]) && isnan(C[3]), "NaN beta propagation");
    }

    /* Invalid arguments return -1 cleanly */
    {
        double x = 1.0;
        CHECK(ozaki_cpu_neon_dgemm(999, 111, 111, 1, 1, 1, 1.0, &x, 1, &x, 1, 0.0, &x, 1) == -1, "bad order");
        CHECK(ozaki_cpu_neon_dgemm(101, 999, 111, 1, 1, 1, 1.0, &x, 1, &x, 1, 0.0, &x, 1) == -1, "bad ta");
        CHECK(ozaki_cpu_neon_dgemm(101, 111, 999, 1, 1, 1, 1.0, &x, 1, &x, 1, 0.0, &x, 1) == -1, "bad tb");
        CHECK(ozaki_cpu_neon_dgemm(101, 111, 111, -1, 1, 1, 1.0, &x, 1, &x, 1, 0.0, &x, 1) == -1, "neg M");
        CHECK(ozaki_cpu_neon_dgemm(101, 111, 111, 2, 2, 2, 1.0, &x, 1, &x, 2, 0.0, &x, 2) == -1, "small lda");
        CHECK(ozaki_cpu_neon_dgemm(101, 111, 111, 2, 2, 2, 1.0, &x, 2, &x, 1, 0.0, &x, 2) == -1, "small ldb");
        CHECK(ozaki_cpu_neon_dgemm(101, 111, 111, 2, 2, 2, 1.0, &x, 2, &x, 2, 0.0, &x, 1) == -1, "small ldc");
        CHECK(ozaki_cpu_neon_dgemm(101, 111, 111, 1, 1, 1, 1.0, NULL, 1, &x, 1, 0.0, &x, 1) == -1, "NULL A");
        CHECK(ozaki_cpu_neon_dgemm(101, 111, 111, 1, 1, 1, 1.0, &x, 1, &x, 1, 0.0, NULL, 1) == -1, "NULL C");
        CHECK(ozaki_cpu_neon_scale_c(999, 1, 1, 1.0, &x, 1) == -1, "scale_c bad order");
        CHECK(ozaki_cpu_neon_scale_c(101, 2, 2, 1.0, &x, 1) == -1, "scale_c bad ldc");
    }
}

/* ============================================================================
 * 3. Solver Primitives: LASWP & GETRF Panel vs Accelerate
 * ============================================================================ */

static void test_laswp_and_getrf(void) {
    printf("[3/7] Testing laswp & getrf_panel (NEON vs Accelerate, singular, ties, subnormal)...\n");
    uint64_t seed = 0x123456789abcdef0ULL;

    /* 3a. laswp with k1=0 and k1>0, padded lda, and large n (GCD path) */
    const int laswp_cases[][4] = {
        {7, 15, 0, 7},      /* m=15, n=7, [0, 7) */
        {130, 120, 13, 67}, /* non-zero k1, large n */
        {9, 10, 5, 5},      /* empty range [5, 5) */
        {0, 10, 0, 5}       /* n=0 */
    };
    for (int ci = 0; ci < 4; ci++) {
        int n = laswp_cases[ci][0];
        int m = laswp_cases[ci][1];
        int k1 = laswp_cases[ci][2];
        int k2 = laswp_cases[ci][3];
        int lda = m + 7;
        size_t sz = (n > 0) ? (size_t)n * (size_t)lda : 1;
        double *A1 = (double *)malloc(sz * sizeof(double));
        double *A2 = (double *)malloc(sz * sizeof(double));
        int *ipiv = (int *)malloc((size_t)(m > 0 ? m : 1) * sizeof(int));
        double canary = make_sentinel_nan(0x3300ULL + (uint64_t)ci);
        if (n > 0) {
            fill_matrix_with_canary(A1, n, m, lda, &seed, canary);
            memcpy(A2, A1, sz * sizeof(double));
        }
        for (int i = 0; i < m; i++) {
            ipiv[i] = i + (int)(rng_next(&seed) % (uint64_t)(m - i));
        }

        CHECK(ozaki_cpu_neon_laswp(n, A1, lda, k1, k2, ipiv) == 0, "neon laswp");
        CHECK(ozaki_accel_laswp(n, A2, lda, k1, k2, ipiv) == 0, "accel laswp");

        if (n > 0) {
            verify_canary(A1, n, m, lda, canary, "laswp A1");
            for (size_t idx = 0; idx < sz; idx++) {
                if (f64_bits(A1[idx]) != f64_bits(A2[idx])) {
                    CHECK(0, "laswp bit mismatch case %d at idx %zu", ci, idx);
                    break;
                }
            }
        }
        free(A1); free(A2); free(ipiv);
    }

    /* Out-of-range pivot validation */
    {
        double A[16] = {0};
        int bad_ipiv[4] = {0, 1, 99, 3};
        CHECK(ozaki_cpu_neon_laswp(4, A, 4, 0, 4, bad_ipiv) == -1, "neon laswp bad ipiv");
        CHECK(ozaki_accel_laswp(4, A, 4, 0, 4, bad_ipiv) == -1, "accel laswp bad ipiv");
    }

    /* 3b. getrf_panel across tall, square, wide, padded lda */
    const int getrf_shapes[][3] = {
        {1, 1, 0},
        {7, 5, 3},
        {5, 7, 4},
        {33, 33, 5},
        {129, 37, 7},
        {37, 129, 7},
        {257, 71, 9},
        {71, 129, 5},
        {129, 129, 11}
    };
    int ng = (int)(sizeof(getrf_shapes) / sizeof(getrf_shapes[0]));
    for (int gi = 0; gi < ng; gi++) {
        int m = getrf_shapes[gi][0];
        int n = getrf_shapes[gi][1];
        int pad = getrf_shapes[gi][2];
        int lda = m + pad;
        int k_min = (m < n) ? m : n;

        double *A1 = (double *)malloc((size_t)n * (size_t)lda * sizeof(double));
        double *A2 = (double *)malloc((size_t)n * (size_t)lda * sizeof(double));
        int *ipiv1 = (int *)malloc((size_t)k_min * sizeof(int));
        int *ipiv2 = (int *)malloc((size_t)k_min * sizeof(int));
        double canary = make_sentinel_nan(0x4400ULL + (uint64_t)gi);

        fill_matrix_with_canary(A1, n, m, lda, &seed, canary);
        /* Add diagonal weight to avoid accidental near-singularity */
        for (int i = 0; i < k_min; i++) {
            A1[(size_t)i + (size_t)i * (size_t)lda] += 4.0;
        }
        memcpy(A2, A1, (size_t)n * (size_t)lda * sizeof(double));

        int info1 = ozaki_cpu_neon_getrf_panel(m, n, A1, lda, ipiv1);
        int info2 = ozaki_accel_getrf_panel(m, n, A2, lda, ipiv2);
        CHECK(info1 == 0 && info2 == 0, "getrf info1=%d info2=%d (%dx%d)", info1, info2, m, n);
        verify_canary(A1, n, m, lda, canary, "getrf A1");

        int ipiv_match = 1;
        for (int j = 0; j < k_min; j++) {
            if (ipiv1[j] != ipiv2[j]) ipiv_match = 0;
        }
        CHECK(ipiv_match, "getrf ipiv mismatch on diagonally boosted %dx%d", m, n);

        double max_diff = 0.0, max_ref = 0.0;
        for (int c = 0; c < n; c++) {
            for (int r = 0; r < m; r++) {
                double v1 = A1[(size_t)r + (size_t)c * (size_t)lda];
                double v2 = A2[(size_t)r + (size_t)c * (size_t)lda];
                double d = fabs(v1 - v2);
                if (d > max_diff) max_diff = d;
                if (fabs(v2) > max_ref) max_ref = fabs(v2);
            }
        }
        double tol = 64.0 * DBL_EPSILON * (double)(k_min + 1) * ((max_ref > 1.0) ? max_ref : 1.0);
        CHECK(max_diff <= tol, "getrf %dx%d max_diff=%.3e tol=%.3e", m, n, max_diff, tol);

        free(A1); free(A2); free(ipiv1); free(ipiv2);
    }

    /* 3c. Singular matrix detection in getrf_panel (col 0 zero, and mid-block zero at col 37) */
    {
        int m = 80, n = 64, lda = 85;
        double *A1 = (double *)calloc((size_t)n * (size_t)lda, sizeof(double));
        double *A2 = (double *)calloc((size_t)n * (size_t)lda, sizeof(double));
        int *ipiv1 = (int *)malloc((size_t)n * sizeof(int));
        int *ipiv2 = (int *)malloc((size_t)n * sizeof(int));

        /* Identity with zero at diagonal 37 (inside second 32-col block!) */
        for (int j = 0; j < n; j++) {
            if (j != 37) A1[(size_t)j + (size_t)j * (size_t)lda] = 2.0;
        }
        memcpy(A2, A1, (size_t)n * (size_t)lda * sizeof(double));

        int info1 = ozaki_cpu_neon_getrf_panel(m, n, A1, lda, ipiv1);
        int info2 = ozaki_accel_getrf_panel(m, n, A2, lda, ipiv2);
        CHECK(info1 == 38 && info2 == 38, "singular col 37 expected info=38: neon=%d accel=%d", info1, info2);

        /* Also col 0 all zeros */
        A1[0] = 0.0;
        memset(A1, 0, (size_t)n * (size_t)lda * sizeof(double));
        for (int j = 1; j < n; j++) A1[(size_t)j + (size_t)j * (size_t)lda] = 3.0;
        memcpy(A2, A1, (size_t)n * (size_t)lda * sizeof(double));
        info1 = ozaki_cpu_neon_getrf_panel(m, n, A1, lda, ipiv1);
        info2 = ozaki_accel_getrf_panel(m, n, A2, lda, ipiv2);
        CHECK(info1 == 1 && info2 == 1, "singular col 0 expected info=1: neon=%d accel=%d", info1, info2);

        free(A1); free(A2); free(ipiv1); free(ipiv2);
    }

    /* 3d. Pivot tie-breaking & tiny subnormal pivot safety */
    {
        /* Tie-breaking: col 0 has equal abs values at rows 1 and 3 -> must pick row 1 */
        double A[4 * 2] = {
            1.0, -5.0, 2.0, 5.0,
            0.5,  1.0, 3.0, 4.0
        };
        int ipiv[2] = {-1, -1};
        int info = ozaki_cpu_neon_getrf_panel(4, 2, A, 4, ipiv);
        CHECK(info == 0 && ipiv[0] == 1, "pivot tie-break expected ipiv[0]=1 got %d", ipiv[0]);

        /* Subnormal pivot 1e-315: L must be finite (no 1/piv overflow to Inf) */
        double S[2 * 2] = {1e-315, 0.5e-315, 1.0, 2.0};
        int sipiv[2] = {0, 0};
        info = ozaki_cpu_neon_getrf_panel(2, 2, S, 2, sipiv);
        CHECK(info == 0 && isfinite(S[1]) && fabs(S[1] - 0.5) < 1e-6 && isfinite(S[3]),
              "subnormal pivot failed: info=%d L10=%.3e U11=%.3e", info, S[1], S[3]);
    }
}

/* ============================================================================
 * 4. Solver Primitives: All 5 TRSM Variants vs Accelerate (with NaN-poisoned unread triangles)
 * ============================================================================ */

static void test_trsm_suite(void) {
    printf("[4/7] Testing all 5 TRSM variants vs Accelerate (with NaN-poisoned unread triangles)...\n");
    uint64_t seed = 0xfeedfacecafebeefULL;

    const int shapes[][2] = {{1, 1}, {7, 5}, {37, 19}, {129, 71}, {71, 129}, {193, 65}};
    int ns = (int)(sizeof(shapes) / sizeof(shapes[0]));

    for (int si = 0; si < ns; si++) {
        int m = shapes[si][0];
        int n = shapes[si][1];
        int ldl = m + 5;
        int ldb = m + 7;

        double *L = (double *)malloc((size_t)m * (size_t)ldl * sizeof(double));
        double *U = (double *)malloc((size_t)m * (size_t)ldl * sizeof(double));
        double *B0 = (double *)malloc((size_t)n * (size_t)ldb * sizeof(double));
        double *B1 = (double *)malloc((size_t)n * (size_t)ldb * sizeof(double));
        double *B2 = (double *)malloc((size_t)n * (size_t)ldb * sizeof(double));
        double canary = make_sentinel_nan(0x5500ULL + (uint64_t)si);

        fill_matrix_with_canary(B0, n, m, ldb, &seed, canary);

        /* Build well-conditioned L (poison strict upper with NaN) and U (poison strict lower with NaN) */
        for (int c = 0; c < m; c++) {
            for (int r = 0; r < m; r++) {
                double v = rng_uniform(&seed) * 0.1 / sqrt((double)m);
                if (r > c) {
                    L[(size_t)r + (size_t)c * (size_t)ldl] = v;
                    U[(size_t)r + (size_t)c * (size_t)ldl] = make_sentinel_nan(0x51ULL);
                } else if (r < c) {
                    L[(size_t)r + (size_t)c * (size_t)ldl] = make_sentinel_nan(0x52ULL);
                    U[(size_t)r + (size_t)c * (size_t)ldl] = v;
                } else {
                    L[(size_t)r + (size_t)c * (size_t)ldl] = 2.0 + fabs(rng_uniform(&seed));
                    U[(size_t)r + (size_t)c * (size_t)ldl] = 2.0 + fabs(rng_uniform(&seed));
                }
            }
            for (int r = m; r < ldl; r++) {
                L[(size_t)r + (size_t)c * (size_t)ldl] = canary;
                U[(size_t)r + (size_t)c * (size_t)ldl] = canary;
            }
        }

        /* 4a. trsm_left_lower_notrans */
        memcpy(B1, B0, (size_t)n * (size_t)ldb * sizeof(double));
        memcpy(B2, B0, (size_t)n * (size_t)ldb * sizeof(double));
        CHECK(ozaki_cpu_neon_trsm_left_lower_notrans(m, n, L, ldl, B1, ldb) == 0, "neon trsm_lln");
        CHECK(ozaki_accel_trsm_left_lower_notrans(m, n, L, ldl, B2, ldb) == 0, "accel trsm_lln");
        verify_canary(B1, n, m, ldb, canary, "trsm_lln");
        double md = 0.0, mr = 1.0;
        for (int c = 0; c < n; c++) for (int r = 0; r < m; r++) {
            double v1 = B1[(size_t)r + (size_t)c * (size_t)ldb];
            double v2 = B2[(size_t)r + (size_t)c * (size_t)ldb];
            CHECK(!isnan(v1) && !isnan(v2), "trsm_lln NaN");
            if (fabs(v1 - v2) > md) md = fabs(v1 - v2);
            if (fabs(v2) > mr) mr = fabs(v2);
        }
        CHECK(md <= 64.0 * DBL_EPSILON * (double)m * mr, "trsm_lln %dx%d diff=%.3e", m, n, md);

        /* 4b. trsm_left_lower_trans */
        memcpy(B1, B0, (size_t)n * (size_t)ldb * sizeof(double));
        memcpy(B2, B0, (size_t)n * (size_t)ldb * sizeof(double));
        CHECK(ozaki_cpu_neon_trsm_left_lower_trans(m, n, L, ldl, B1, ldb) == 0, "neon trsm_llt");
        CHECK(ozaki_accel_trsm_left_lower_trans(m, n, L, ldl, B2, ldb) == 0, "accel trsm_llt");
        verify_canary(B1, n, m, ldb, canary, "trsm_llt");
        md = 0.0; mr = 1.0;
        for (int c = 0; c < n; c++) for (int r = 0; r < m; r++) {
            double v1 = B1[(size_t)r + (size_t)c * (size_t)ldb];
            double v2 = B2[(size_t)r + (size_t)c * (size_t)ldb];
            CHECK(!isnan(v1) && !isnan(v2), "trsm_llt NaN");
            if (fabs(v1 - v2) > md) md = fabs(v1 - v2);
            if (fabs(v2) > mr) mr = fabs(v2);
        }
        CHECK(md <= 64.0 * DBL_EPSILON * (double)m * mr, "trsm_llt %dx%d diff=%.3e", m, n, md);

        /* 4c. trsm_left_lower_unit (ALSO poison diagonal of L with NaN!) */
        for (int i = 0; i < m; i++) {
            L[(size_t)i + (size_t)i * (size_t)ldl] = make_sentinel_nan(0x53ULL);
        }
        memcpy(B1, B0, (size_t)n * (size_t)ldb * sizeof(double));
        memcpy(B2, B0, (size_t)n * (size_t)ldb * sizeof(double));
        CHECK(ozaki_cpu_neon_trsm_left_lower_unit(m, n, L, ldl, B1, ldb) == 0, "neon trsm_llu");
        CHECK(ozaki_accel_trsm_left_lower_unit(m, n, L, ldl, B2, ldb) == 0, "accel trsm_llu");
        verify_canary(B1, n, m, ldb, canary, "trsm_llu");
        md = 0.0; mr = 1.0;
        for (int c = 0; c < n; c++) for (int r = 0; r < m; r++) {
            double v1 = B1[(size_t)r + (size_t)c * (size_t)ldb];
            double v2 = B2[(size_t)r + (size_t)c * (size_t)ldb];
            CHECK(!isnan(v1) && !isnan(v2), "trsm_llu NaN (diagonal must not be read!)");
            if (fabs(v1 - v2) > md) md = fabs(v1 - v2);
            if (fabs(v2) > mr) mr = fabs(v2);
        }
        CHECK(md <= 64.0 * DBL_EPSILON * (double)m * mr, "trsm_llu %dx%d diff=%.3e", m, n, md);

        /* 4d. trsm_left_upper */
        memcpy(B1, B0, (size_t)n * (size_t)ldb * sizeof(double));
        memcpy(B2, B0, (size_t)n * (size_t)ldb * sizeof(double));
        CHECK(ozaki_cpu_neon_trsm_left_upper(m, n, U, ldl, B1, ldb) == 0, "neon trsm_lu");
        CHECK(ozaki_accel_trsm_left_upper(m, n, U, ldl, B2, ldb) == 0, "accel trsm_lu");
        verify_canary(B1, n, m, ldb, canary, "trsm_lu");
        md = 0.0; mr = 1.0;
        for (int c = 0; c < n; c++) for (int r = 0; r < m; r++) {
            double v1 = B1[(size_t)r + (size_t)c * (size_t)ldb];
            double v2 = B2[(size_t)r + (size_t)c * (size_t)ldb];
            CHECK(!isnan(v1) && !isnan(v2), "trsm_lu NaN");
            if (fabs(v1 - v2) > md) md = fabs(v1 - v2);
            if (fabs(v2) > mr) mr = fabs(v2);
        }
        CHECK(md <= 64.0 * DBL_EPSILON * (double)m * mr, "trsm_lu %dx%d diff=%.3e", m, n, md);

        /* 4e. trsm_right_lower_trans: L is n x n (poison strict upper with NaN) */
        int ldl_r = n + 3;
        double *Lr = (double *)malloc((size_t)n * (size_t)ldl_r * sizeof(double));
        for (int c = 0; c < n; c++) {
            for (int r = 0; r < n; r++) {
                if (r > c) Lr[(size_t)r + (size_t)c * (size_t)ldl_r] = rng_uniform(&seed) * 0.1 / sqrt((double)n);
                else if (r < c) Lr[(size_t)r + (size_t)c * (size_t)ldl_r] = make_sentinel_nan(0x54ULL);
                else Lr[(size_t)r + (size_t)c * (size_t)ldl_r] = 2.0 + fabs(rng_uniform(&seed));
            }
            for (int r = n; r < ldl_r; r++) Lr[(size_t)r + (size_t)c * (size_t)ldl_r] = canary;
        }
        memcpy(B1, B0, (size_t)n * (size_t)ldb * sizeof(double));
        memcpy(B2, B0, (size_t)n * (size_t)ldb * sizeof(double));
        CHECK(ozaki_cpu_neon_trsm_right_lower_trans(m, n, Lr, ldl_r, B1, ldb) == 0, "neon trsm_rlt");
        CHECK(ozaki_accel_trsm_right_lower_trans(m, n, Lr, ldl_r, B2, ldb) == 0, "accel trsm_rlt");
        verify_canary(B1, n, m, ldb, canary, "trsm_rlt");
        md = 0.0; mr = 1.0;
        for (int c = 0; c < n; c++) for (int r = 0; r < m; r++) {
            double v1 = B1[(size_t)r + (size_t)c * (size_t)ldb];
            double v2 = B2[(size_t)r + (size_t)c * (size_t)ldb];
            CHECK(!isnan(v1) && !isnan(v2), "trsm_rlt NaN");
            if (fabs(v1 - v2) > md) md = fabs(v1 - v2);
            if (fabs(v2) > mr) mr = fabs(v2);
        }
        CHECK(md <= 64.0 * DBL_EPSILON * (double)n * mr, "trsm_rlt %dx%d diff=%.3e", m, n, md);

        free(Lr); free(L); free(U); free(B0); free(B1); free(B2);
    }
}

/* ============================================================================
 * 5. Solver Primitives: SYRK_LOWER & POTRF_LOWER + Full LU & Cholesky Solves
 * ============================================================================ */

static void test_syrk_potrf_and_full_solves(void) {
    printf("[5/7] Testing syrk_lower, potrf_lower (non-SPD + upper-untouched), and N=129/257 LU & Chol solves...\n");
    uint64_t seed = 0x0badc0de12345678ULL;

    /* 5a. syrk_lower vs Accelerate + strict upper triangle preservation + beta=0 NaN lower */
    const int syrk_shapes[][2] = {{1, 1}, {7, 5}, {37, 53}, {129, 71}, {193, 65}};
    const double syrk_ab[][2] = {{-1.0, 1.0}, {1.5, 0.0}, {0.5, -0.75}, {0.0, 0.0}, {0.0, 2.0}};
    for (int si = 0; si < 5; si++) {
        int n = syrk_shapes[si][0];
        int k = syrk_shapes[si][1];
        int lda = n + 5;
        int ldc = n + 7;

        double *A = (double *)malloc((size_t)k * (size_t)lda * sizeof(double));
        double *C1 = (double *)malloc((size_t)n * (size_t)ldc * sizeof(double));
        double *C2 = (double *)malloc((size_t)n * (size_t)ldc * sizeof(double));
        double *C_orig = (double *)malloc((size_t)n * (size_t)ldc * sizeof(double));
        double canary = make_sentinel_nan(0x6600ULL + (uint64_t)si);

        fill_matrix_with_canary(A, k, n, lda, &seed, canary);

        for (int abi = 0; abi < 5; abi++) {
            double alpha = syrk_ab[abi][0];
            double beta  = syrk_ab[abi][1];
            fill_matrix_with_canary(C_orig, n, n, ldc, &seed, canary);
            /* Poison strict upper triangle with unique sentinel NaNs */
            for (int c = 0; c < n; c++) {
                for (int r = 0; r < c; r++) {
                    C_orig[(size_t)r + (size_t)c * (size_t)ldc] =
                        make_sentinel_nan(0x70000ULL + (uint64_t)r * 1024ULL + (uint64_t)c);
                }
                if (beta == 0.0) {
                    /* Also poison lower triangle when beta == 0 */
                    for (int r = c; r < n; r++) {
                        C_orig[(size_t)r + (size_t)c * (size_t)ldc] = make_sentinel_nan(0x8888ULL);
                    }
                }
            }
            memcpy(C1, C_orig, (size_t)n * (size_t)ldc * sizeof(double));
            memcpy(C2, C_orig, (size_t)n * (size_t)ldc * sizeof(double));

            const double *A_ptr = (alpha == 0.0) ? NULL : A;
            int a_ld = (alpha == 0.0) ? 0 : lda;
            CHECK(ozaki_cpu_neon_syrk_lower(n, k, alpha, A_ptr, a_ld, beta, C1, ldc) == 0, "neon syrk");
            CHECK(ozaki_accel_syrk_lower(n, k, alpha, A_ptr, a_ld, beta, C2, ldc) == 0, "accel syrk");

            verify_canary(C1, n, n, ldc, canary, "syrk canary");

            /* Strict upper triangle MUST be bit-for-bit UNCHANGED */
            for (int c = 0; c < n; c++) {
                for (int r = 0; r < c; r++) {
                    size_t idx = (size_t)r + (size_t)c * (size_t)ldc;
                    if (f64_bits(C1[idx]) != f64_bits(C_orig[idx])) {
                        CHECK(0, "syrk corrupted strict upper triangle at (%d,%d)!", r, c);
                        goto next_ab;
                    }
                }
            }
            /* Lower triangle matches Accelerate */
            double md = 0.0, mr = 1.0;
            for (int c = 0; c < n; c++) {
                for (int r = c; r < n; r++) {
                    size_t idx = (size_t)r + (size_t)c * (size_t)ldc;
                    double v1 = C1[idx], v2 = C2[idx];
                    CHECK(!isnan(v1) && !isnan(v2), "syrk NaN in lower at (%d,%d) alpha=%g beta=%g", r, c, alpha, beta);
                    if (fabs(v1 - v2) > md) md = fabs(v1 - v2);
                    if (fabs(v2) > mr) mr = fabs(v2);
                }
            }
            CHECK(md <= 64.0 * DBL_EPSILON * (double)(k + 1) * mr,
                  "syrk (%d,%d) a=%g b=%g diff=%.3e", n, k, alpha, beta, md);
        next_ab:;
        }
        free(A); free(C1); free(C2); free(C_orig);
    }

    /* 5b. potrf_lower vs Accelerate + strict upper untouched + non-SPD & NaN detection */
    const int potrf_sizes[] = {1, 7, 37, 129, 257};
    for (int pi = 0; pi < 5; pi++) {
        int n = potrf_sizes[pi];
        int lda = n + 9;
        double *G = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
        double *A1 = (double *)malloc((size_t)n * (size_t)lda * sizeof(double));
        double *A2 = (double *)malloc((size_t)n * (size_t)lda * sizeof(double));
        double *A_orig = (double *)malloc((size_t)n * (size_t)lda * sizeof(double));
        double canary = make_sentinel_nan(0x7700ULL + (uint64_t)pi);

        for (int i = 0; i < n * n; i++) G[i] = rng_uniform(&seed);
        /* Build SPD A = G * G^T / n + 2*I */
        CHECK(ozaki_cpu_neon_syrk_lower(n, n, 1.0 / (double)n, G, n, 0.0, A_orig, lda) == 0, "build SPD");
        for (int c = 0; c < n; c++) {
            A_orig[(size_t)c + (size_t)c * (size_t)lda] += 2.0;
            for (int r = 0; r < c; r++) {
                A_orig[(size_t)r + (size_t)c * (size_t)lda] =
                    make_sentinel_nan(0x90000ULL + (uint64_t)r * 1024ULL + (uint64_t)c);
            }
            for (int r = n; r < lda; r++) {
                A_orig[(size_t)r + (size_t)c * (size_t)lda] = canary;
            }
        }
        memcpy(A1, A_orig, (size_t)n * (size_t)lda * sizeof(double));
        memcpy(A2, A_orig, (size_t)n * (size_t)lda * sizeof(double));

        int info1 = ozaki_cpu_neon_potrf_lower(n, A1, lda);
        int info2 = ozaki_accel_potrf_lower(n, A2, lda);
        CHECK(info1 == 0 && info2 == 0, "potrf n=%d info1=%d info2=%d", n, info1, info2);
        verify_canary(A1, n, n, lda, canary, "potrf canary");

        /* Strict upper triangle MUST be bit-for-bit unchanged */
        for (int c = 0; c < n; c++) {
            for (int r = 0; r < c; r++) {
                size_t idx = (size_t)r + (size_t)c * (size_t)lda;
                if (f64_bits(A1[idx]) != f64_bits(A_orig[idx])) {
                    CHECK(0, "potrf corrupted strict upper at (%d,%d)", r, c);
                    break;
                }
            }
        }
        double md = 0.0, mr = 1.0;
        for (int c = 0; c < n; c++) {
            for (int r = c; r < n; r++) {
                size_t idx = (size_t)r + (size_t)c * (size_t)lda;
                double v1 = A1[idx], v2 = A2[idx];
                CHECK(!isnan(v1) && !isnan(v2), "potrf NaN in lower at (%d,%d)", r, c);
                if (fabs(v1 - v2) > md) md = fabs(v1 - v2);
                if (fabs(v2) > mr) mr = fabs(v2);
            }
        }
        CHECK(md <= 64.0 * DBL_EPSILON * (double)n * mr, "potrf n=%d diff=%.3e", n, md);

        free(G); free(A1); free(A2); free(A_orig);
    }

    /* 5c. Non-SPD detection (diag=0, diag<0, diag=NaN, and 2nd-block minor=71) */
    {
        double M0[4] = {0.0, 0.0, 0.0, 1.0};
        CHECK(ozaki_cpu_neon_potrf_lower(2, M0, 2) == 1, "potrf diag=0");
        double Mneg[4] = {-1.0, 0.0, 0.0, 1.0};
        CHECK(ozaki_cpu_neon_potrf_lower(2, Mneg, 2) == 1, "potrf diag<0");
        double Mnan[4] = {NAN, 0.0, 0.0, 1.0};
        CHECK(ozaki_cpu_neon_potrf_lower(2, Mnan, 2) == 1, "potrf diag=NaN");

        int n = 90;
        double *S1 = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
        double *S2 = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
        for (int i = 0; i < n; i++) S1[(size_t)i + (size_t)i * (size_t)n] = 4.0;
        S1[70 + (size_t)70 * (size_t)n] = -0.25;
        memcpy(S2, S1, (size_t)n * (size_t)n * sizeof(double));
        int i1 = ozaki_cpu_neon_potrf_lower(n, S1, n);
        int i2 = ozaki_accel_potrf_lower(n, S2, n);
        CHECK(i1 == 71 && i2 == 71, "potrf 2nd-block non-SPD: neon=%d accel=%d", i1, i2);

        for (int i = 0; i < n; i++) S1[(size_t)i + (size_t)i * (size_t)n] = 4.0;
        S1[70 + (size_t)70 * (size_t)n] = NAN;
        CHECK(ozaki_cpu_neon_potrf_lower(n, S1, n) == 71, "potrf 2nd-block NaN diag");

        free(S1); free(S2);
    }

    /* 5d. Full End-to-End LU Solve & Cholesky Solve on N = 129 and N = 257 (nrhs = 5) */
    const int solve_ns[2] = {129, 257};
    const int nrhs = 5;
    for (int si = 0; si < 2; si++) {
        int N = solve_ns[si];
        int lda = N + 5;
        int ldb = N + 3;

        double *A_orig = (double *)malloc((size_t)N * (size_t)lda * sizeof(double));
        double *LU     = (double *)malloc((size_t)N * (size_t)lda * sizeof(double));
        double *B_orig = (double *)malloc((size_t)nrhs * (size_t)ldb * sizeof(double));
        double *X      = (double *)malloc((size_t)nrhs * (size_t)ldb * sizeof(double));
        double *R      = (double *)malloc((size_t)nrhs * (size_t)ldb * sizeof(double));
        int *ipiv      = (int *)malloc((size_t)N * sizeof(int));

        /* --- LU Solve --- */
        fill_matrix_with_canary(A_orig, N, N, lda, &seed, 0.0);
        for (int i = 0; i < N; i++) A_orig[(size_t)i + (size_t)i * (size_t)lda] += 2.0;
        fill_matrix_with_canary(B_orig, nrhs, N, ldb, &seed, 0.0);
        memcpy(LU, A_orig, (size_t)N * (size_t)lda * sizeof(double));
        memcpy(X, B_orig, (size_t)nrhs * (size_t)ldb * sizeof(double));

        CHECK(ozaki_cpu_neon_getrf_panel(N, N, LU, lda, ipiv) == 0, "full LU getrf N=%d", N);
        CHECK(ozaki_cpu_neon_laswp(nrhs, X, ldb, 0, N, ipiv) == 0, "full LU laswp N=%d", N);
        CHECK(ozaki_cpu_neon_trsm_left_lower_unit(N, nrhs, LU, lda, X, ldb) == 0, "full LU trsm L N=%d", N);
        CHECK(ozaki_cpu_neon_trsm_left_upper(N, nrhs, LU, lda, X, ldb) == 0, "full LU trsm U N=%d", N);

        /* Residual R = A_orig * X - B_orig */
        memcpy(R, B_orig, (size_t)nrhs * (size_t)ldb * sizeof(double));
        CHECK(ozaki_cpu_neon_dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                   N, nrhs, N, 1.0, A_orig, lda, X, ldb, -1.0, R, ldb) == 0, "LU residual");

        double norm_a = 0.0;
        for (int r = 0; r < N; r++) {
            double row_sum = 0.0;
            for (int c = 0; c < N; c++) row_sum += fabs(A_orig[(size_t)r + (size_t)c * (size_t)lda]);
            if (row_sum > norm_a) norm_a = row_sum;
        }
        double max_bwd_lu = 0.0;
        for (int rhs = 0; rhs < nrhs; rhs++) {
            double nr = 0.0, nx = 0.0, nb = 0.0;
            for (int r = 0; r < N; r++) {
                double vr = fabs(R[(size_t)r + (size_t)rhs * (size_t)ldb]);
                double vx = fabs(X[(size_t)r + (size_t)rhs * (size_t)ldb]);
                double vb = fabs(B_orig[(size_t)r + (size_t)rhs * (size_t)ldb]);
                if (vr > nr) nr = vr;
                if (vx > nx) nx = vx;
                if (vb > nb) nb = vb;
            }
            double bwd = nr / ((double)N * DBL_EPSILON * (norm_a * nx + nb));
            if (bwd > max_bwd_lu) max_bwd_lu = bwd;
        }
        printf("  Full LU solve N=%d: max scaled backward error = %.3f (target O(1))\n", N, max_bwd_lu);
        CHECK(max_bwd_lu < 10.0, "LU backward error too high on N=%d: %.3f", N, max_bwd_lu);

        /* --- Cholesky Solve --- */
        double *G = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        for (int i = 0; i < N * N; i++) G[i] = rng_uniform(&seed);
        /* Build full symmetric SPD A_orig = G*G^T/N + 3*I */
        CHECK(ozaki_cpu_neon_dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS,
                                   N, N, N, 1.0 / (double)N, G, N, G, N, 0.0, A_orig, lda) == 0, "build SPD");
        for (int i = 0; i < N; i++) A_orig[(size_t)i + (size_t)i * (size_t)lda] += 3.0;
        memcpy(LU, A_orig, (size_t)N * (size_t)lda * sizeof(double));
        memcpy(X, B_orig, (size_t)nrhs * (size_t)ldb * sizeof(double));

        CHECK(ozaki_cpu_neon_potrf_lower(N, LU, lda) == 0, "full Chol potrf N=%d", N);
        CHECK(ozaki_cpu_neon_trsm_left_lower_notrans(N, nrhs, LU, lda, X, ldb) == 0, "full Chol trsm L N=%d", N);
        CHECK(ozaki_cpu_neon_trsm_left_lower_trans(N, nrhs, LU, lda, X, ldb) == 0, "full Chol trsm LT N=%d", N);

        memcpy(R, B_orig, (size_t)nrhs * (size_t)ldb * sizeof(double));
        CHECK(ozaki_cpu_neon_dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                   N, nrhs, N, 1.0, A_orig, lda, X, ldb, -1.0, R, ldb) == 0, "Chol residual");

        norm_a = 0.0;
        for (int r = 0; r < N; r++) {
            double row_sum = 0.0;
            for (int c = 0; c < N; c++) row_sum += fabs(A_orig[(size_t)r + (size_t)c * (size_t)lda]);
            if (row_sum > norm_a) norm_a = row_sum;
        }
        double max_bwd_chol = 0.0;
        for (int rhs = 0; rhs < nrhs; rhs++) {
            double nr = 0.0, nx = 0.0, nb = 0.0;
            for (int r = 0; r < N; r++) {
                double vr = fabs(R[(size_t)r + (size_t)rhs * (size_t)ldb]);
                double vx = fabs(X[(size_t)r + (size_t)rhs * (size_t)ldb]);
                double vb = fabs(B_orig[(size_t)r + (size_t)rhs * (size_t)ldb]);
                if (vr > nr) nr = vr;
                if (vx > nx) nx = vx;
                if (vb > nb) nb = vb;
            }
            double bwd = nr / ((double)N * DBL_EPSILON * (norm_a * nx + nb));
            if (bwd > max_bwd_chol) max_bwd_chol = bwd;
        }
        printf("  Full Cholesky solve N=%d: max scaled backward error = %.3f (target O(1))\n", N, max_bwd_chol);
        CHECK(max_bwd_chol < 10.0, "Cholesky backward error too high on N=%d: %.3f", N, max_bwd_chol);

        free(G); free(A_orig); free(LU); free(B_orig); free(X); free(R); free(ipiv);
    }
}

/* ============================================================================
 * 6. Quick 512^3 Sanity Benchmark: NEON vs Accelerate
 * ============================================================================ */

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static void bench_512_sanity(void) {
    printf("[6/7] Quick 512^3 sanity benchmark (NEON vs Accelerate)...\n");
    const int N = 512;
    size_t elems = (size_t)N * (size_t)N;
    double *A = (double *)malloc(elems * sizeof(double));
    double *B = (double *)malloc(elems * sizeof(double));
    double *C1 = (double *)calloc(elems, sizeof(double));
    double *C2 = (double *)calloc(elems, sizeof(double));
    uint64_t seed = 0x512512ULL;
    for (size_t i = 0; i < elems; i++) {
        A[i] = rng_uniform(&seed);
        B[i] = rng_uniform(&seed);
    }

    /* Warmup */
    ozaki_cpu_neon_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                         N, N, N, 1.0, A, N, B, N, 0.0, C1, N);
    ozaki_cpu_accelerate_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                               N, N, N, 1.0, A, N, B, N, 0.0, C2, N);

    double max_diff = 0.0;
    for (size_t i = 0; i < elems; i++) {
        double d = fabs(C1[i] - C2[i]);
        if (d > max_diff) max_diff = d;
    }
    CHECK(max_diff < 1e-11, "512^3 NEON vs Accelerate diff %.3e", max_diff);

    const int iters = 7;
    double t_neon[7], t_accel[7];
    for (int it = 0; it < iters; it++) {
        uint64_t t0 = now_ns();
        ozaki_cpu_neon_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                             N, N, N, 1.0, A, N, B, N, 0.0, C1, N);
        uint64_t t1 = now_ns();
        t_neon[it] = (double)(t1 - t0) * 1e-6;

        t0 = now_ns();
        ozaki_cpu_accelerate_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                   N, N, N, 1.0, A, N, B, N, 0.0, C2, N);
        t1 = now_ns();
        t_accel[it] = (double)(t1 - t0) * 1e-6;
    }
    qsort(t_neon, iters, sizeof(double), cmp_double);
    qsort(t_accel, iters, sizeof(double), cmp_double);
    double flops = 2.0 * (double)N * (double)N * (double)N;
    double gf_neon  = flops / (t_neon[iters / 2] * 1e6);
    double gf_accel = flops / (t_accel[iters / 2] * 1e6);
    printf("  512^3 DGEMM: CPU_NEON = %.3f ms (%.2f GFLOPS) | ACCELERATE = %.3f ms (%.2f GFLOPS) | max_diff = %.2e\n",
           t_neon[iters / 2], gf_neon, t_accel[iters / 2], gf_accel, max_diff);

    free(A); free(B); free(C1); free(C2);
}

/* ============================================================================
 * 0. OpenBLAS Discovery, Retryable Path Registration, ILP64 Guard & Auto-Resolve
 * ============================================================================ */

static void test_openblas_discovery_and_auto(void) {
    printf("[0/7] Testing OpenBLAS discovery, retryable path registration, ILP64 guard & auto-resolve...\n");

    const char *env_oz = getenv("OZAKI_OPENBLAS_DYLIB");
    const char *env_ob = getenv("OPENBLAS_DYLIB");
    char saved_oz[4096] = {0};
    char saved_ob[4096] = {0};
    if (env_oz && env_oz[0] != '\0') {
        snprintf(saved_oz, sizeof(saved_oz), "%s", env_oz);
    }
    if (env_ob && env_ob[0] != '\0') {
        snprintf(saved_ob, sizeof(saved_ob), "%s", env_ob);
    }
    const char *configured_path = (saved_oz[0] != '\0') ? saved_oz :
                                  ((saved_ob[0] != '\0') ? saved_ob : NULL);

    int has_system_openblas = 0;
#ifdef __APPLE__
    if (access("/opt/homebrew/opt/openblas/lib/libopenblas.dylib", R_OK) == 0 ||
        access("/usr/local/opt/openblas/lib/libopenblas.dylib", R_OK) == 0) {
        has_system_openblas = 1;
    }
#endif

    if (!has_system_openblas) {
        /* Force initial probe to fail (including ILP64 path rejection), then test retry */
        unsetenv("OZAKI_OPENBLAS_DYLIB");
        unsetenv("OPENBLAS_DYLIB");
        ozaki_cpu_set_openblas_path("/nonexistent/libopenblas64.dylib");

        if (ozaki_cpu_openblas_available() == 0) {
            CHECK(ozaki_cpu_openblas_has_lapack() == 0, "has_lapack must be 0 when OpenBLAS absent");
            CHECK(ozaki_cpu_openblas_resolved_path() == NULL, "resolved_path must be NULL when absent");
#ifdef __APPLE__
            CHECK(ozaki_cpu_resolve_auto_backend(0) == OZAKI_BACKEND_ACCELERATE,
                  "auto(0) should resolve to ACCELERATE when OpenBLAS absent on macOS");
            CHECK(ozaki_cpu_resolve_auto_backend(1) == OZAKI_BACKEND_ACCELERATE,
                  "auto(1) should resolve to ACCELERATE when OpenBLAS absent on macOS");
#endif
            /* Explicit calls while unavailable must return -1 cleanly */
            double x = 1.0;
            int ipiv = 0;
            setenv("OZAKI_QUIET", "1", 0);
            CHECK(ozaki_cpu_openblas_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                           1, 1, 1, 1.0, &x, 1, &x, 1, 0.0, &x, 1) == -1, "unavail dgemm");
            CHECK(ozaki_openblas_getrf_panel(1, 1, &x, 1, &ipiv) == -1, "unavail getrf");
            CHECK(ozaki_openblas_laswp(1, &x, 1, 0, 1, &ipiv) == -1, "unavail laswp");
            CHECK(ozaki_openblas_trsm_left_lower_unit(1, 1, &x, 1, &x, 1) == -1, "unavail trsm_llu");
            CHECK(ozaki_openblas_trsm_left_upper(1, 1, &x, 1, &x, 1) == -1, "unavail trsm_lu");
            CHECK(ozaki_openblas_potrf_lower(1, &x, 1) == -1, "unavail potrf");
            CHECK(ozaki_openblas_trsm_right_lower_trans(1, 1, &x, 1, &x, 1) == -1, "unavail trsm_rlt");
            CHECK(ozaki_openblas_trsm_left_lower_notrans(1, 1, &x, 1, &x, 1) == -1, "unavail trsm_lln");
            CHECK(ozaki_openblas_trsm_left_lower_trans(1, 1, &x, 1, &x, 1) == -1, "unavail trsm_llt");
            CHECK(ozaki_openblas_syrk_lower(1, 1, 1.0, &x, 1, 0.0, &x, 1) == -1, "unavail syrk");

            /* Clear bogus path and test retry via ozaki_cpu_set_openblas_path */
            if (configured_path) {
                ozaki_cpu_set_openblas_path(configured_path);
                CHECK(ozaki_cpu_openblas_available() == 1,
                      "retry via ozaki_cpu_set_openblas_path must succeed for %s", configured_path);
                const char *rpath = ozaki_cpu_openblas_resolved_path();
                char expected_canon[PATH_MAX];
                char resolved_canon[PATH_MAX];
                const char *exp_cmp = (realpath(configured_path, expected_canon) != NULL)
                                          ? expected_canon
                                          : configured_path;
                const char *res_cmp = (rpath && realpath(rpath, resolved_canon) != NULL)
                                          ? resolved_canon
                                          : rpath;
                CHECK(rpath != NULL &&
                      (strcmp(rpath, configured_path) == 0 ||
                       (res_cmp != NULL && strcmp(res_cmp, exp_cmp) == 0)),
                      "resolved_path mismatch: got %s expected %s",
                      rpath ? rpath : "(null)", exp_cmp);
                CHECK(ozaki_cpu_openblas_has_lapack() == 1, "scipy/LP64 OpenBLAS should have LAPACK");
                CHECK(ozaki_cpu_resolve_auto_backend(0) == OZAKI_BACKEND_OPENBLAS,
                      "auto(0) should resolve to OPENBLAS after registration");
                CHECK(ozaki_cpu_resolve_auto_backend(1) == OZAKI_BACKEND_OPENBLAS,
                      "auto(1) should resolve to OPENBLAS after registration");
            }
        }
        /* Restore original env vars */
        if (saved_oz[0] != '\0') setenv("OZAKI_OPENBLAS_DYLIB", saved_oz, 1);
        if (saved_ob[0] != '\0') setenv("OPENBLAS_DYLIB", saved_ob, 1);
    }

    if (ozaki_cpu_openblas_available()) {
        const char *rpath = ozaki_cpu_openblas_resolved_path();
        CHECK(rpath != NULL && rpath[0] != '\0', "resolved path must be non-empty when available");
        /* Post-load set_openblas_path must be a no-op */
        ozaki_cpu_set_openblas_path("/should/be/ignored/after/load.dylib");
        const char *rpath2 = ozaki_cpu_openblas_resolved_path();
        CHECK(rpath2 != NULL && rpath != NULL && strcmp(rpath, rpath2) == 0,
              "ozaki_cpu_set_openblas_path must not mutate resolved path after load");
        CHECK(ozaki_cpu_resolve_auto_backend(0) == OZAKI_BACKEND_OPENBLAS, "auto(0) == OPENBLAS");
        if (ozaki_cpu_openblas_has_lapack()) {
            CHECK(ozaki_cpu_resolve_auto_backend(1) == OZAKI_BACKEND_OPENBLAS, "auto(1) == OPENBLAS");
        }

#ifdef __APPLE__
        /* Verify P-core default thread cap when OPENBLAS/GOTO/OMP_NUM_THREADS are unset,
         * and verify cap-only behavior when OMP_NUM_THREADS or GOTO_NUM_THREADS is set. */
        const char *env_ob_nt = getenv("OPENBLAS_NUM_THREADS");
        const char *env_goto_nt = getenv("GOTO_NUM_THREADS");
        const char *env_omp_nt = getenv("OMP_NUM_THREADS");
        int any_nt_env = ((env_ob_nt && env_ob_nt[0] != '\0') ||
                          (env_goto_nt && env_goto_nt[0] != '\0') ||
                          (env_omp_nt && env_omp_nt[0] != '\0'));
        if (rpath) {
            void *h = dlopen(rpath, RTLD_LAZY | RTLD_LOCAL);
            if (h) {
                typedef int (*get_nt_fn)(void);
                get_nt_fn get_nt = (get_nt_fn)dlsym(h, "scipy_openblas_get_num_threads");
                if (!get_nt) get_nt = (get_nt_fn)dlsym(h, "openblas_get_num_threads");
                int pcores = 0;
                size_t sz = sizeof(pcores);
                if (get_nt && sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, NULL, 0) == 0 && pcores > 0) {
                    char lv0[32] = {0}, lv1[32] = {0};
                    size_t s0 = sizeof(lv0), s1 = sizeof(lv1);
                    int p1 = 0;
                    size_t sp1 = sizeof(p1);
                    if (sysctlbyname("hw.perflevel0.name", lv0, &s0, NULL, 0) == 0 &&
                        sysctlbyname("hw.perflevel1.name", lv1, &s1, NULL, 0) == 0 &&
                        strcmp(lv0, "Super") == 0 && strcmp(lv1, "Performance") == 0 &&
                        sysctlbyname("hw.perflevel1.physicalcpu", &p1, &sp1, NULL, 0) == 0 && p1 > 0) {
                        pcores += p1;
                    }
                    int got_nt = get_nt();
                    printf("  OpenBLAS loaded (%s), threads=%d (perf_cap=%d)\n",
                           rpath, got_nt, pcores);
                    if (!any_nt_env) {
                        CHECK(got_nt > 0 && got_nt <= pcores,
                              "expected OpenBLAS perf-core thread cap <= %d, got %d", pcores, got_nt);
                    }
                }
                dlclose(h);
            }
        }
#endif
    } else {
        printf("  OpenBLAS not installed/configured; verified clean fallback to Accelerate.\n");
    }
}

/* ============================================================================
 * 7. OpenBLAS DGEMM & All 9 Solver Primitives Parity Suite
 * ============================================================================ */

static void test_openblas_solver_suite(void) {
    if (!ozaki_cpu_openblas_has_lapack()) {
        printf("[7/7] OpenBLAS LAPACK not available; skipping OpenBLAS solver parity suite.\n");
        return;
    }
    printf("[7/7] Testing OpenBLAS DGEMM & all 9 ozaki_openblas_* solver primitives vs Accelerate...\n");
    uint64_t seed = 0x0b1a50b1a5123456ULL;

    /* 7a. OpenBLAS DGEMM across all 8 layouts, alpha=0/K=0 NULL A/B, beta=0 NaN C0 */
    const int orders[2] = {OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_COL_MAJOR};
    const int trans[2]  = {OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS};
    for (int oi = 0; oi < 2; oi++) {
        for (int tai = 0; tai < 2; tai++) {
            for (int tbi = 0; tbi < 2; tbi++) {
                int M = 37, N = 29, K = 43;
                int order = orders[oi], ta = trans[tai], tb = trans[tbi];
                int a_outer = (order == OZAKI_CPU_ROW_MAJOR) ? ((ta == OZAKI_CPU_NO_TRANS) ? M : K)
                                                             : ((ta == OZAKI_CPU_NO_TRANS) ? K : M);
                int a_inner = (order == OZAKI_CPU_ROW_MAJOR) ? ((ta == OZAKI_CPU_NO_TRANS) ? K : M)
                                                             : ((ta == OZAKI_CPU_NO_TRANS) ? M : K);
                int b_outer = (order == OZAKI_CPU_ROW_MAJOR) ? ((tb == OZAKI_CPU_NO_TRANS) ? K : N)
                                                             : ((tb == OZAKI_CPU_NO_TRANS) ? N : K);
                int b_inner = (order == OZAKI_CPU_ROW_MAJOR) ? ((tb == OZAKI_CPU_NO_TRANS) ? N : K)
                                                             : ((tb == OZAKI_CPU_NO_TRANS) ? K : N);
                int c_outer = (order == OZAKI_CPU_ROW_MAJOR) ? M : N;
                int c_inner = (order == OZAKI_CPU_ROW_MAJOR) ? N : M;
                int lda = a_inner + 5, ldb = b_inner + 3, ldc = c_inner + 7;

                double *A = (double *)malloc((size_t)a_outer * (size_t)lda * sizeof(double));
                double *B = (double *)malloc((size_t)b_outer * (size_t)ldb * sizeof(double));
                double *C1 = (double *)malloc((size_t)c_outer * (size_t)ldc * sizeof(double));
                double *C2 = (double *)malloc((size_t)c_outer * (size_t)ldc * sizeof(double));
                double canary = make_sentinel_nan(0xB100ULL + (uint64_t)(oi * 4 + tai * 2 + tbi));
                fill_matrix_with_canary(A, a_outer, a_inner, lda, &seed, canary);
                fill_matrix_with_canary(B, b_outer, b_inner, ldb, &seed, canary);
                fill_matrix_with_canary(C1, c_outer, c_inner, ldc, &seed, canary);
                double beta = ((oi + tai + tbi) % 2 == 0) ? 0.0 : -0.75;
                if (beta == 0.0) {
                    for (int o = 0; o < c_outer; o++)
                        for (int i = 0; i < c_inner; i++)
                            C1[(size_t)o * (size_t)ldc + (size_t)i] = make_sentinel_nan(0xDEADULL);
                }
                memcpy(C2, C1, (size_t)c_outer * (size_t)ldc * sizeof(double));
                CHECK(ozaki_cpu_openblas_dgemm(order, ta, tb, M, N, K, 1.35, A, lda, B, ldb, beta, C1, ldc) == 0,
                      "openblas dgemm layout");
                CHECK(ozaki_cpu_accelerate_dgemm(order, ta, tb, M, N, K, 1.35, A, lda, B, ldb, beta, C2, ldc) == 0,
                      "accel dgemm layout");
                verify_canary(C1, c_outer, c_inner, ldc, canary, "openblas dgemm canary");
                double md = 0.0, mr = 1.0;
                for (int o = 0; o < c_outer; o++) for (int i = 0; i < c_inner; i++) {
                    double v1 = C1[(size_t)o * (size_t)ldc + (size_t)i];
                    double v2 = C2[(size_t)o * (size_t)ldc + (size_t)i];
                    CHECK(!isnan(v1) && !isnan(v2), "openblas dgemm NaN");
                    if (fabs(v1 - v2) > md) md = fabs(v1 - v2);
                    if (fabs(v2) > mr) mr = fabs(v2);
                }
                CHECK(md <= 64.0 * DBL_EPSILON * (double)(K + 1) * mr, "openblas dgemm diff %.3e", md);
                free(A); free(B); free(C1); free(C2);
            }
        }
    }
    {
        double C_edge[4] = {NAN, NAN, NAN, NAN};
        CHECK(ozaki_cpu_openblas_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                       0, 2, 2, 1.0, NULL, 0, NULL, 0, 1.0, NULL, 0) == 0, "openblas M=0");
        CHECK(ozaki_cpu_openblas_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                       2, 2, 0, 1.0, NULL, 0, NULL, 0, 0.0, C_edge, 2) == 0, "openblas K=0 beta=0");
        for (int i = 0; i < 4; i++) CHECK(f64_bits(C_edge[i]) == 0ULL, "openblas K=0 beta=0 zero");
    }

    /* 7a-nf. Non-finite alpha (+Inf, -Inf, NaN) on mixed-sign A, B (small & large > 65536 paths) */
    {
        const int nf_shapes[][3] = {{8, 7, 9}, {40, 40, 48}};
        const double nf_alphas[3] = {INFINITY, -INFINITY, NAN};
        const double nf_betas[2] = {0.0, 1.0};
        for (int si = 0; si < 2; si++) {
            int M = nf_shapes[si][0], N = nf_shapes[si][1], K = nf_shapes[si][2];
            for (int oi = 0; oi < 2; oi++) {
                int order = orders[oi];
                int ta = (si == 0) ? OZAKI_CPU_NO_TRANS : OZAKI_CPU_TRANS;
                int tb = (si == 0) ? OZAKI_CPU_NO_TRANS : OZAKI_CPU_NO_TRANS;
                int a_outer = (order == OZAKI_CPU_ROW_MAJOR) ? ((ta == OZAKI_CPU_NO_TRANS) ? M : K)
                                                             : ((ta == OZAKI_CPU_NO_TRANS) ? K : M);
                int a_inner = (order == OZAKI_CPU_ROW_MAJOR) ? ((ta == OZAKI_CPU_NO_TRANS) ? K : M)
                                                             : ((ta == OZAKI_CPU_NO_TRANS) ? M : K);
                int b_outer = (order == OZAKI_CPU_ROW_MAJOR) ? ((tb == OZAKI_CPU_NO_TRANS) ? K : N)
                                                             : ((tb == OZAKI_CPU_NO_TRANS) ? N : K);
                int b_inner = (order == OZAKI_CPU_ROW_MAJOR) ? ((tb == OZAKI_CPU_NO_TRANS) ? N : K)
                                                             : ((tb == OZAKI_CPU_NO_TRANS) ? K : N);
                int c_outer = (order == OZAKI_CPU_ROW_MAJOR) ? M : N;
                int c_inner = (order == OZAKI_CPU_ROW_MAJOR) ? N : M;
                int lda = a_inner + 3, ldb = b_inner + 2, ldc = c_inner + 4;

                double *A = (double *)malloc((size_t)a_outer * (size_t)lda * sizeof(double));
                double *B = (double *)malloc((size_t)b_outer * (size_t)ldb * sizeof(double));
                double *C_ob = (double *)malloc((size_t)c_outer * (size_t)ldc * sizeof(double));
                double *C_ref = (double *)malloc((size_t)c_outer * (size_t)ldc * sizeof(double));
                double canary = make_sentinel_nan(0xB1F0ULL + (uint64_t)(si * 2 + oi));
                fill_matrix_with_canary(A, a_outer, a_inner, lda, &seed, canary);
                fill_matrix_with_canary(B, b_outer, b_inner, ldb, &seed, canary);

                for (int ai = 0; ai < 3; ai++) {
                    double alpha = nf_alphas[ai];
                    for (int bi = 0; bi < 2; bi++) {
                        double beta = nf_betas[bi];
                        fill_matrix_with_canary(C_ob, c_outer, c_inner, ldc, &seed, canary);
                        if (beta == 0.0) {
                            for (int o = 0; o < c_outer; o++)
                                for (int i = 0; i < c_inner; i++)
                                    C_ob[(size_t)o * (size_t)ldc + (size_t)i] = make_sentinel_nan(0xDEADULL);
                        }
                        memcpy(C_ref, C_ob, (size_t)c_outer * (size_t)ldc * sizeof(double));
                        CHECK(ozaki_cpu_openblas_dgemm(order, ta, tb, M, N, K,
                                                       alpha, A, lda, B, ldb, beta, C_ob, ldc) == 0,
                              "openblas nonfinite alpha rc");
                        CHECK(ozaki_cpu_neon_dgemm(order, ta, tb, M, N, K,
                                                   alpha, A, lda, B, ldb, beta, C_ref, ldc) == 0,
                              "neon nonfinite alpha ref rc");
                        verify_canary(C_ob, c_outer, c_inner, ldc, canary, "openblas nonfinite alpha canary");
                        int any_inf = 0;
                        for (int o = 0; o < c_outer; o++) {
                            for (int i = 0; i < c_inner; i++) {
                                double v = C_ob[(size_t)o * (size_t)ldc + (size_t)i];
                                double r = C_ref[(size_t)o * (size_t)ldc + (size_t)i];
                                if (isnan(alpha)) {
                                    CHECK(isnan(v), "openblas alpha=NaN must produce NaN");
                                } else {
                                    CHECK(isnan(v) == isnan(r),
                                          "openblas alpha=%g shape=%d order=%d beta=%g NaN mismatch (got=%g ref=%g)",
                                          alpha, si, order, beta, v, r);
                                    if (!isnan(r)) {
                                        CHECK(isinf(v) == isinf(r) && signbit(v) == signbit(r),
                                              "openblas alpha=%g inf/sign mismatch (got=%g ref=%g)", alpha, v, r);
                                        if (isinf(v)) any_inf = 1;
                                    }
                                }
                            }
                        }
                        if (isinf(alpha)) {
                            CHECK(any_inf == 1, "openblas alpha=%g must produce +-Inf on mixed-sign A*B", alpha);
                        }
                    }
                }
                free(A); free(B); free(C_ob); free(C_ref);
            }
        }
    }

    /* 7b. ozaki_openblas_laswp bit-exact parity vs NEON & Accelerate */
    const int laswp_cases[][4] = {
        {7, 15, 0, 7},
        {130, 120, 13, 67},
        {9, 10, 5, 5},
        {0, 10, 0, 5}
    };
    for (int ci = 0; ci < 4; ci++) {
        int n = laswp_cases[ci][0], m = laswp_cases[ci][1];
        int k1 = laswp_cases[ci][2], k2 = laswp_cases[ci][3];
        int lda = m + 7;
        size_t sz = (n > 0) ? (size_t)n * (size_t)lda : 1;
        double *A1 = (double *)malloc(sz * sizeof(double));
        double *A2 = (double *)malloc(sz * sizeof(double));
        int *ipiv = (int *)malloc((size_t)(m > 0 ? m : 1) * sizeof(int));
        double canary = make_sentinel_nan(0xB200ULL + (uint64_t)ci);
        if (n > 0) {
            fill_matrix_with_canary(A1, n, m, lda, &seed, canary);
            memcpy(A2, A1, sz * sizeof(double));
        }
        for (int i = 0; i < m; i++) {
            ipiv[i] = i + (int)(rng_next(&seed) % (uint64_t)(m - i));
        }
        CHECK(ozaki_openblas_laswp(n, A1, lda, k1, k2, ipiv) == 0, "openblas laswp");
        CHECK(ozaki_cpu_neon_laswp(n, A2, lda, k1, k2, ipiv) == 0, "neon laswp ref");
        if (n > 0) {
            verify_canary(A1, n, m, lda, canary, "openblas laswp canary");
            for (size_t idx = 0; idx < sz; idx++) {
                if (f64_bits(A1[idx]) != f64_bits(A2[idx])) {
                    CHECK(0, "openblas laswp bit mismatch case %d idx %zu", ci, idx);
                    break;
                }
            }
        }
        free(A1); free(A2); free(ipiv);
    }
    {
        double A[16] = {0};
        int bad_ipiv[4] = {0, 1, 99, 3};
        CHECK(ozaki_openblas_laswp(4, A, 4, 0, 4, bad_ipiv) == -1, "openblas laswp bad ipiv");
        CHECK(ozaki_openblas_laswp(-1, A, 4, 0, 4, bad_ipiv) == -1, "openblas laswp neg n");
    }

    /* 7c. ozaki_openblas_getrf_panel vs Accelerate (0-based ipiv + singular) */
    const int getrf_shapes[][3] = {
        {1, 1, 0}, {7, 5, 3}, {5, 7, 4}, {37, 129, 7}, {129, 37, 7}, {129, 129, 9}
    };
    for (int gi = 0; gi < 6; gi++) {
        int m = getrf_shapes[gi][0], n = getrf_shapes[gi][1], pad = getrf_shapes[gi][2];
        int lda = m + pad;
        int k_min = (m < n) ? m : n;
        double *A1 = (double *)malloc((size_t)n * (size_t)lda * sizeof(double));
        double *A2 = (double *)malloc((size_t)n * (size_t)lda * sizeof(double));
        int *ipiv1 = (int *)malloc((size_t)k_min * sizeof(int));
        int *ipiv2 = (int *)malloc((size_t)k_min * sizeof(int));
        double canary = make_sentinel_nan(0xB300ULL + (uint64_t)gi);
        fill_matrix_with_canary(A1, n, m, lda, &seed, canary);
        for (int i = 0; i < k_min; i++) A1[(size_t)i + (size_t)i * (size_t)lda] += 4.0;
        memcpy(A2, A1, (size_t)n * (size_t)lda * sizeof(double));

        int info1 = ozaki_openblas_getrf_panel(m, n, A1, lda, ipiv1);
        int info2 = ozaki_accel_getrf_panel(m, n, A2, lda, ipiv2);
        CHECK(info1 == 0 && info2 == 0, "openblas getrf info1=%d info2=%d (%dx%d)", info1, info2, m, n);
        verify_canary(A1, n, m, lda, canary, "openblas getrf canary");

        for (int j = 0; j < k_min; j++) {
            CHECK(ipiv1[j] >= j && ipiv1[j] < m && ipiv1[j] == ipiv2[j],
                  "openblas getrf 0-based ipiv mismatch at j=%d: got=%d ref=%d", j, ipiv1[j], ipiv2[j]);
        }
        double md = 0.0, mr = 1.0;
        for (int c = 0; c < n; c++) for (int r = 0; r < m; r++) {
            double v1 = A1[(size_t)r + (size_t)c * (size_t)lda];
            double v2 = A2[(size_t)r + (size_t)c * (size_t)lda];
            if (fabs(v1 - v2) > md) md = fabs(v1 - v2);
            if (fabs(v2) > mr) mr = fabs(v2);
        }
        CHECK(md <= 64.0 * DBL_EPSILON * (double)(k_min + 1) * mr, "openblas getrf %dx%d diff=%.3e", m, n, md);
        free(A1); free(A2); free(ipiv1); free(ipiv2);
    }
    {
        /* Zero-dim, invalid args, and singular detection */
        CHECK(ozaki_openblas_getrf_panel(0, 5, NULL, 0, NULL) == 0, "openblas getrf m=0");
        CHECK(ozaki_openblas_getrf_panel(5, 0, NULL, 0, NULL) == 0, "openblas getrf n=0");
        CHECK(ozaki_openblas_getrf_panel(-1, 5, NULL, 0, NULL) == -1, "openblas getrf neg m");

        int m = 80, n = 64, lda = 85;
        double *A = (double *)calloc((size_t)n * (size_t)lda, sizeof(double));
        int *ipiv = (int *)malloc((size_t)n * sizeof(int));
        for (int j = 0; j < n; j++) {
            if (j != 37) A[(size_t)j + (size_t)j * (size_t)lda] = 2.0;
        }
        CHECK(ozaki_openblas_getrf_panel(m, n, A, lda, ipiv) == 38, "openblas getrf singular col 37");
        free(A); free(ipiv);
    }

    /* 7d. All 5 ozaki_openblas_trsm_* variants vs Accelerate (with NaN-poisoned unread triangles) */
    const int trsm_shapes[][2] = {{1, 1}, {7, 5}, {37, 19}, {129, 71}, {71, 129}};
    for (int si = 0; si < 5; si++) {
        int m = trsm_shapes[si][0], n = trsm_shapes[si][1];
        int ldl = m + 5, ldb = m + 7, ldl_r = n + 3;
        double *L = (double *)malloc((size_t)m * (size_t)ldl * sizeof(double));
        double *U = (double *)malloc((size_t)m * (size_t)ldl * sizeof(double));
        double *Lr = (double *)malloc((size_t)n * (size_t)ldl_r * sizeof(double));
        double *B0 = (double *)malloc((size_t)n * (size_t)ldb * sizeof(double));
        double *B1 = (double *)malloc((size_t)n * (size_t)ldb * sizeof(double));
        double *B2 = (double *)malloc((size_t)n * (size_t)ldb * sizeof(double));
        double canary = make_sentinel_nan(0xB400ULL + (uint64_t)si);
        fill_matrix_with_canary(B0, n, m, ldb, &seed, canary);

        for (int c = 0; c < m; c++) {
            for (int r = 0; r < m; r++) {
                double v = rng_uniform(&seed) * 0.1 / sqrt((double)m);
                if (r > c) {
                    L[(size_t)r + (size_t)c * (size_t)ldl] = v;
                    U[(size_t)r + (size_t)c * (size_t)ldl] = make_sentinel_nan(0x61ULL);
                } else if (r < c) {
                    L[(size_t)r + (size_t)c * (size_t)ldl] = make_sentinel_nan(0x62ULL);
                    U[(size_t)r + (size_t)c * (size_t)ldl] = v;
                } else {
                    L[(size_t)r + (size_t)c * (size_t)ldl] = 2.0 + fabs(rng_uniform(&seed));
                    U[(size_t)r + (size_t)c * (size_t)ldl] = 2.0 + fabs(rng_uniform(&seed));
                }
            }
            for (int r = m; r < ldl; r++) {
                L[(size_t)r + (size_t)c * (size_t)ldl] = canary;
                U[(size_t)r + (size_t)c * (size_t)ldl] = canary;
            }
        }
        for (int c = 0; c < n; c++) {
            for (int r = 0; r < n; r++) {
                if (r > c) Lr[(size_t)r + (size_t)c * (size_t)ldl_r] = rng_uniform(&seed) * 0.1 / sqrt((double)n);
                else if (r < c) Lr[(size_t)r + (size_t)c * (size_t)ldl_r] = make_sentinel_nan(0x64ULL);
                else Lr[(size_t)r + (size_t)c * (size_t)ldl_r] = 2.0 + fabs(rng_uniform(&seed));
            }
            for (int r = n; r < ldl_r; r++) Lr[(size_t)r + (size_t)c * (size_t)ldl_r] = canary;
        }

        /* left_lower_notrans */
        memcpy(B1, B0, (size_t)n * (size_t)ldb * sizeof(double));
        memcpy(B2, B0, (size_t)n * (size_t)ldb * sizeof(double));
        CHECK(ozaki_openblas_trsm_left_lower_notrans(m, n, L, ldl, B1, ldb) == 0, "ob trsm_lln");
        CHECK(ozaki_accel_trsm_left_lower_notrans(m, n, L, ldl, B2, ldb) == 0, "ac trsm_lln");
        verify_canary(B1, n, m, ldb, canary, "ob trsm_lln");
        double md = 0.0, mr = 1.0;
        for (int c = 0; c < n; c++) for (int r = 0; r < m; r++) {
            double v1 = B1[(size_t)r + (size_t)c * (size_t)ldb];
            double v2 = B2[(size_t)r + (size_t)c * (size_t)ldb];
            CHECK(!isnan(v1) && !isnan(v2), "ob trsm_lln NaN");
            if (fabs(v1 - v2) > md) md = fabs(v1 - v2);
            if (fabs(v2) > mr) mr = fabs(v2);
        }
        CHECK(md <= 64.0 * DBL_EPSILON * (double)m * mr, "ob trsm_lln diff %.3e", md);

        /* left_lower_trans */
        memcpy(B1, B0, (size_t)n * (size_t)ldb * sizeof(double));
        memcpy(B2, B0, (size_t)n * (size_t)ldb * sizeof(double));
        CHECK(ozaki_openblas_trsm_left_lower_trans(m, n, L, ldl, B1, ldb) == 0, "ob trsm_llt");
        CHECK(ozaki_accel_trsm_left_lower_trans(m, n, L, ldl, B2, ldb) == 0, "ac trsm_llt");
        verify_canary(B1, n, m, ldb, canary, "ob trsm_llt");
        md = 0.0; mr = 1.0;
        for (int c = 0; c < n; c++) for (int r = 0; r < m; r++) {
            double v1 = B1[(size_t)r + (size_t)c * (size_t)ldb];
            double v2 = B2[(size_t)r + (size_t)c * (size_t)ldb];
            CHECK(!isnan(v1) && !isnan(v2), "ob trsm_llt NaN");
            if (fabs(v1 - v2) > md) md = fabs(v1 - v2);
            if (fabs(v2) > mr) mr = fabs(v2);
        }
        CHECK(md <= 64.0 * DBL_EPSILON * (double)m * mr, "ob trsm_llt diff %.3e", md);

        /* left_lower_unit (also poison diagonal of L with NaN!) */
        for (int i = 0; i < m; i++) L[(size_t)i + (size_t)i * (size_t)ldl] = make_sentinel_nan(0x63ULL);
        memcpy(B1, B0, (size_t)n * (size_t)ldb * sizeof(double));
        memcpy(B2, B0, (size_t)n * (size_t)ldb * sizeof(double));
        CHECK(ozaki_openblas_trsm_left_lower_unit(m, n, L, ldl, B1, ldb) == 0, "ob trsm_llu");
        CHECK(ozaki_accel_trsm_left_lower_unit(m, n, L, ldl, B2, ldb) == 0, "ac trsm_llu");
        verify_canary(B1, n, m, ldb, canary, "ob trsm_llu");
        md = 0.0; mr = 1.0;
        for (int c = 0; c < n; c++) for (int r = 0; r < m; r++) {
            double v1 = B1[(size_t)r + (size_t)c * (size_t)ldb];
            double v2 = B2[(size_t)r + (size_t)c * (size_t)ldb];
            CHECK(!isnan(v1) && !isnan(v2), "ob trsm_llu NaN");
            if (fabs(v1 - v2) > md) md = fabs(v1 - v2);
            if (fabs(v2) > mr) mr = fabs(v2);
        }
        CHECK(md <= 64.0 * DBL_EPSILON * (double)m * mr, "ob trsm_llu diff %.3e", md);

        /* left_upper */
        memcpy(B1, B0, (size_t)n * (size_t)ldb * sizeof(double));
        memcpy(B2, B0, (size_t)n * (size_t)ldb * sizeof(double));
        CHECK(ozaki_openblas_trsm_left_upper(m, n, U, ldl, B1, ldb) == 0, "ob trsm_lu");
        CHECK(ozaki_accel_trsm_left_upper(m, n, U, ldl, B2, ldb) == 0, "ac trsm_lu");
        verify_canary(B1, n, m, ldb, canary, "ob trsm_lu");
        md = 0.0; mr = 1.0;
        for (int c = 0; c < n; c++) for (int r = 0; r < m; r++) {
            double v1 = B1[(size_t)r + (size_t)c * (size_t)ldb];
            double v2 = B2[(size_t)r + (size_t)c * (size_t)ldb];
            CHECK(!isnan(v1) && !isnan(v2), "ob trsm_lu NaN");
            if (fabs(v1 - v2) > md) md = fabs(v1 - v2);
            if (fabs(v2) > mr) mr = fabs(v2);
        }
        CHECK(md <= 64.0 * DBL_EPSILON * (double)m * mr, "ob trsm_lu diff %.3e", md);

        /* right_lower_trans */
        memcpy(B1, B0, (size_t)n * (size_t)ldb * sizeof(double));
        memcpy(B2, B0, (size_t)n * (size_t)ldb * sizeof(double));
        CHECK(ozaki_openblas_trsm_right_lower_trans(m, n, Lr, ldl_r, B1, ldb) == 0, "ob trsm_rlt");
        CHECK(ozaki_accel_trsm_right_lower_trans(m, n, Lr, ldl_r, B2, ldb) == 0, "ac trsm_rlt");
        verify_canary(B1, n, m, ldb, canary, "ob trsm_rlt");
        md = 0.0; mr = 1.0;
        for (int c = 0; c < n; c++) for (int r = 0; r < m; r++) {
            double v1 = B1[(size_t)r + (size_t)c * (size_t)ldb];
            double v2 = B2[(size_t)r + (size_t)c * (size_t)ldb];
            CHECK(!isnan(v1) && !isnan(v2), "ob trsm_rlt NaN");
            if (fabs(v1 - v2) > md) md = fabs(v1 - v2);
            if (fabs(v2) > mr) mr = fabs(v2);
        }
        CHECK(md <= 64.0 * DBL_EPSILON * (double)n * mr, "ob trsm_rlt diff %.3e", md);

        free(Lr); free(L); free(U); free(B0); free(B1); free(B2);
    }

    /* 7e. ozaki_openblas_syrk_lower vs Accelerate + strict upper preservation + beta=0 NaN lower */
    const int syrk_shapes[][2] = {{1, 1}, {7, 5}, {37, 53}, {129, 71}};
    const double syrk_ab[][2] = {{-1.0, 1.0}, {1.5, 0.0}, {0.5, -0.75}, {0.0, 0.0}, {0.0, 2.0}};
    for (int si = 0; si < 4; si++) {
        int n = syrk_shapes[si][0], k = syrk_shapes[si][1];
        int lda = n + 5, ldc = n + 7;
        double *A = (double *)malloc((size_t)k * (size_t)lda * sizeof(double));
        double *C1 = (double *)malloc((size_t)n * (size_t)ldc * sizeof(double));
        double *C2 = (double *)malloc((size_t)n * (size_t)ldc * sizeof(double));
        double *C_orig = (double *)malloc((size_t)n * (size_t)ldc * sizeof(double));
        double canary = make_sentinel_nan(0xB500ULL + (uint64_t)si);
        fill_matrix_with_canary(A, k, n, lda, &seed, canary);

        for (int abi = 0; abi < 5; abi++) {
            double alpha = syrk_ab[abi][0], beta = syrk_ab[abi][1];
            fill_matrix_with_canary(C_orig, n, n, ldc, &seed, canary);
            for (int c = 0; c < n; c++) {
                for (int r = 0; r < c; r++) {
                    C_orig[(size_t)r + (size_t)c * (size_t)ldc] =
                        make_sentinel_nan(0xB6000ULL + (uint64_t)r * 1024ULL + (uint64_t)c);
                }
                if (beta == 0.0) {
                    for (int r = c; r < n; r++) {
                        C_orig[(size_t)r + (size_t)c * (size_t)ldc] = make_sentinel_nan(0x8888ULL);
                    }
                }
            }
            memcpy(C1, C_orig, (size_t)n * (size_t)ldc * sizeof(double));
            memcpy(C2, C_orig, (size_t)n * (size_t)ldc * sizeof(double));
            const double *A_ptr = (alpha == 0.0) ? NULL : A;
            int a_ld = (alpha == 0.0) ? 0 : lda;
            CHECK(ozaki_openblas_syrk_lower(n, k, alpha, A_ptr, a_ld, beta, C1, ldc) == 0, "ob syrk");
            CHECK(ozaki_accel_syrk_lower(n, k, alpha, A_ptr, a_ld, beta, C2, ldc) == 0, "ac syrk");
            verify_canary(C1, n, n, ldc, canary, "ob syrk canary");
            for (int c = 0; c < n; c++) {
                for (int r = 0; r < c; r++) {
                    size_t idx = (size_t)r + (size_t)c * (size_t)ldc;
                    if (f64_bits(C1[idx]) != f64_bits(C_orig[idx])) {
                        CHECK(0, "openblas syrk corrupted strict upper at (%d,%d)", r, c);
                        goto next_ob_syrk;
                    }
                }
            }
            double md = 0.0, mr = 1.0;
            for (int c = 0; c < n; c++) for (int r = c; r < n; r++) {
                size_t idx = (size_t)r + (size_t)c * (size_t)ldc;
                double v1 = C1[idx], v2 = C2[idx];
                CHECK(!isnan(v1) && !isnan(v2), "openblas syrk NaN at (%d,%d)", r, c);
                if (fabs(v1 - v2) > md) md = fabs(v1 - v2);
                if (fabs(v2) > mr) mr = fabs(v2);
            }
            CHECK(md <= 64.0 * DBL_EPSILON * (double)(k + 1) * mr, "ob syrk diff %.3e", md);
        next_ob_syrk:;
        }
        free(A); free(C1); free(C2); free(C_orig);
    }

    /* 7f. ozaki_openblas_potrf_lower vs Accelerate + strict upper untouched + NaN/non-SPD info */
    const int potrf_sizes[] = {1, 7, 37, 129, 257};
    for (int pi = 0; pi < 5; pi++) {
        int n = potrf_sizes[pi];
        int lda = n + 9;
        double *G = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
        double *A1 = (double *)malloc((size_t)n * (size_t)lda * sizeof(double));
        double *A2 = (double *)malloc((size_t)n * (size_t)lda * sizeof(double));
        double *A_orig = (double *)malloc((size_t)n * (size_t)lda * sizeof(double));
        double canary = make_sentinel_nan(0xB700ULL + (uint64_t)pi);
        for (int i = 0; i < n * n; i++) G[i] = rng_uniform(&seed);
        CHECK(ozaki_openblas_syrk_lower(n, n, 1.0 / (double)n, G, n, 0.0, A_orig, lda) == 0, "ob build SPD");
        for (int c = 0; c < n; c++) {
            A_orig[(size_t)c + (size_t)c * (size_t)lda] += 2.0;
            for (int r = 0; r < c; r++) {
                A_orig[(size_t)r + (size_t)c * (size_t)lda] =
                    make_sentinel_nan(0xB8000ULL + (uint64_t)r * 1024ULL + (uint64_t)c);
            }
            for (int r = n; r < lda; r++) A_orig[(size_t)r + (size_t)c * (size_t)lda] = canary;
        }
        memcpy(A1, A_orig, (size_t)n * (size_t)lda * sizeof(double));
        memcpy(A2, A_orig, (size_t)n * (size_t)lda * sizeof(double));

        int info1 = ozaki_openblas_potrf_lower(n, A1, lda);
        int info2 = ozaki_accel_potrf_lower(n, A2, lda);
        CHECK(info1 == 0 && info2 == 0, "ob potrf n=%d info1=%d info2=%d", n, info1, info2);
        verify_canary(A1, n, n, lda, canary, "ob potrf canary");
        for (int c = 0; c < n; c++) {
            for (int r = 0; r < c; r++) {
                size_t idx = (size_t)r + (size_t)c * (size_t)lda;
                if (f64_bits(A1[idx]) != f64_bits(A_orig[idx])) {
                    CHECK(0, "openblas potrf corrupted strict upper at (%d,%d)", r, c);
                    break;
                }
            }
        }
        double md = 0.0, mr = 1.0;
        for (int c = 0; c < n; c++) for (int r = c; r < n; r++) {
            size_t idx = (size_t)r + (size_t)c * (size_t)lda;
            double v1 = A1[idx], v2 = A2[idx];
            CHECK(!isnan(v1) && !isnan(v2), "ob potrf NaN at (%d,%d)", r, c);
            if (fabs(v1 - v2) > md) md = fabs(v1 - v2);
            if (fabs(v2) > mr) mr = fabs(v2);
        }
        CHECK(md <= 64.0 * DBL_EPSILON * (double)n * mr, "ob potrf n=%d diff %.3e", n, md);
        free(G); free(A1); free(A2); free(A_orig);
    }

    /* Non-SPD & NaN diagonal checks on ozaki_openblas_potrf_lower */
    {
        CHECK(ozaki_openblas_potrf_lower(0, NULL, 0) == 0, "ob potrf n=0");
        CHECK(ozaki_openblas_potrf_lower(-1, NULL, 0) == -1, "ob potrf neg n");

        double M0[4] = {0.0, 0.0, 999.0, 1.0};
        CHECK(ozaki_openblas_potrf_lower(2, M0, 2) == 1 && M0[2] == 999.0, "ob potrf diag=0");
        double Mneg[4] = {-1.0, 0.0, 999.0, 1.0};
        CHECK(ozaki_openblas_potrf_lower(2, Mneg, 2) == 1 && Mneg[2] == 999.0, "ob potrf diag<0");
        double Mnan[4] = {NAN, 0.0, 999.0, 1.0};
        CHECK(ozaki_openblas_potrf_lower(2, Mnan, 2) == 1 && Mnan[2] == 999.0, "ob potrf diag[0]=NaN");
        double Moff[4] = {1.0, NAN, 999.0, 1.0};
        CHECK(ozaki_openblas_potrf_lower(2, Moff, 2) == 2 && Moff[2] == 999.0, "ob potrf off-diag NaN -> info=2");

        int n = 90;
        double *S = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
        for (int i = 0; i < n; i++) S[(size_t)i + (size_t)i * (size_t)n] = 4.0;
        S[70 + (size_t)70 * (size_t)n] = -0.25;
        CHECK(ozaki_openblas_potrf_lower(n, S, n) == 71, "ob potrf 2nd-block neg diag");

        for (int i = 0; i < n; i++) S[(size_t)i + (size_t)i * (size_t)n] = 4.0;
        S[70 + (size_t)70 * (size_t)n] = NAN;
        CHECK(ozaki_openblas_potrf_lower(n, S, n) == 71, "ob potrf 2nd-block NaN diag");
        free(S);
    }

    /* 7g. End-to-end N=129 LU & Cholesky solve via ozaki_openblas_* */
    {
        const int N = 129, nrhs = 5, lda = N + 5, ldb = N + 3;
        double *A_orig = (double *)malloc((size_t)N * (size_t)lda * sizeof(double));
        double *LU     = (double *)malloc((size_t)N * (size_t)lda * sizeof(double));
        double *B_orig = (double *)malloc((size_t)nrhs * (size_t)ldb * sizeof(double));
        double *X      = (double *)malloc((size_t)nrhs * (size_t)ldb * sizeof(double));
        double *R      = (double *)malloc((size_t)nrhs * (size_t)ldb * sizeof(double));
        int *ipiv      = (int *)malloc((size_t)N * sizeof(int));

        fill_matrix_with_canary(A_orig, N, N, lda, &seed, 0.0);
        for (int i = 0; i < N; i++) A_orig[(size_t)i + (size_t)i * (size_t)lda] += 2.0;
        fill_matrix_with_canary(B_orig, nrhs, N, ldb, &seed, 0.0);
        memcpy(LU, A_orig, (size_t)N * (size_t)lda * sizeof(double));
        memcpy(X, B_orig, (size_t)nrhs * (size_t)ldb * sizeof(double));

        CHECK(ozaki_openblas_getrf_panel(N, N, LU, lda, ipiv) == 0, "ob full LU getrf");
        CHECK(ozaki_openblas_laswp(nrhs, X, ldb, 0, N, ipiv) == 0, "ob full LU laswp");
        CHECK(ozaki_openblas_trsm_left_lower_unit(N, nrhs, LU, lda, X, ldb) == 0, "ob full LU trsm L");
        CHECK(ozaki_openblas_trsm_left_upper(N, nrhs, LU, lda, X, ldb) == 0, "ob full LU trsm U");

        memcpy(R, B_orig, (size_t)nrhs * (size_t)ldb * sizeof(double));
        CHECK(ozaki_cpu_openblas_dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                       N, nrhs, N, 1.0, A_orig, lda, X, ldb, -1.0, R, ldb) == 0, "ob LU res");
        double norm_a = 0.0;
        for (int r = 0; r < N; r++) {
            double rs = 0.0;
            for (int c = 0; c < N; c++) rs += fabs(A_orig[(size_t)r + (size_t)c * (size_t)lda]);
            if (rs > norm_a) norm_a = rs;
        }
        double max_bwd = 0.0;
        for (int rhs = 0; rhs < nrhs; rhs++) {
            double nr = 0.0, nx = 0.0, nb = 0.0;
            for (int r = 0; r < N; r++) {
                double vr = fabs(R[(size_t)r + (size_t)rhs * (size_t)ldb]);
                double vx = fabs(X[(size_t)r + (size_t)rhs * (size_t)ldb]);
                double vb = fabs(B_orig[(size_t)r + (size_t)rhs * (size_t)ldb]);
                if (vr > nr) nr = vr;
                if (vx > nx) nx = vx;
                if (vb > nb) nb = vb;
            }
            double bwd = nr / ((double)N * DBL_EPSILON * (norm_a * nx + nb));
            if (bwd > max_bwd) max_bwd = bwd;
        }
        printf("  OpenBLAS full LU solve N=%d: max scaled backward error = %.3f\n", N, max_bwd);
        CHECK(max_bwd < 10.0, "OpenBLAS LU backward error too high: %.3f", max_bwd);

        /* Cholesky solve */
        double *G = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        for (int i = 0; i < N * N; i++) G[i] = rng_uniform(&seed);
        CHECK(ozaki_cpu_openblas_dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS,
                                       N, N, N, 1.0 / (double)N, G, N, G, N, 0.0, A_orig, lda) == 0, "ob SPD");
        for (int i = 0; i < N; i++) A_orig[(size_t)i + (size_t)i * (size_t)lda] += 3.0;
        memcpy(LU, A_orig, (size_t)N * (size_t)lda * sizeof(double));
        memcpy(X, B_orig, (size_t)nrhs * (size_t)ldb * sizeof(double));
        CHECK(ozaki_openblas_potrf_lower(N, LU, lda) == 0, "ob full Chol potrf");
        CHECK(ozaki_openblas_trsm_left_lower_notrans(N, nrhs, LU, lda, X, ldb) == 0, "ob full Chol trsm L");
        CHECK(ozaki_openblas_trsm_left_lower_trans(N, nrhs, LU, lda, X, ldb) == 0, "ob full Chol trsm LT");

        memcpy(R, B_orig, (size_t)nrhs * (size_t)ldb * sizeof(double));
        CHECK(ozaki_cpu_openblas_dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                       N, nrhs, N, 1.0, A_orig, lda, X, ldb, -1.0, R, ldb) == 0, "ob Chol res");
        norm_a = 0.0;
        for (int r = 0; r < N; r++) {
            double rs = 0.0;
            for (int c = 0; c < N; c++) rs += fabs(A_orig[(size_t)r + (size_t)c * (size_t)lda]);
            if (rs > norm_a) norm_a = rs;
        }
        max_bwd = 0.0;
        for (int rhs = 0; rhs < nrhs; rhs++) {
            double nr = 0.0, nx = 0.0, nb = 0.0;
            for (int r = 0; r < N; r++) {
                double vr = fabs(R[(size_t)r + (size_t)rhs * (size_t)ldb]);
                double vx = fabs(X[(size_t)r + (size_t)rhs * (size_t)ldb]);
                double vb = fabs(B_orig[(size_t)r + (size_t)rhs * (size_t)ldb]);
                if (vr > nr) nr = vr;
                if (vx > nx) nx = vx;
                if (vb > nb) nb = vb;
            }
            double bwd = nr / ((double)N * DBL_EPSILON * (norm_a * nx + nb));
            if (bwd > max_bwd) max_bwd = bwd;
        }
        printf("  OpenBLAS full Cholesky solve N=%d: max scaled backward error = %.3f\n", N, max_bwd);
        CHECK(max_bwd < 10.0, "OpenBLAS Cholesky backward error too high: %.3f", max_bwd);

        free(G); free(A_orig); free(LU); free(B_orig); free(X); free(R); free(ipiv);
    }
}

static void test_huge_denom_getrf_precision(void) {
    /* Verify oz_div_col avoids subnormal reciprocal precision loss for |denom| > 1e300. */
    const double pivot = 1.234567890123456e308;
    const double sub = 0.765432109876543e308;
    double A[4] = {pivot, sub, 1.0, 2.0}; /* ColMajor 2x2 */
    int ipiv[2] = {-1, -1};
    int info = ozaki_cpu_neon_getrf_panel(2, 2, A, 2, ipiv);
    CHECK(info == 0, "huge-denom getrf info=%d", info);
    double expected_l10 = sub / pivot;
    double diff = fabs(A[1] - expected_l10);
    CHECK(diff == 0.0, "huge-denom oz_div_col lost precision: got %.17g vs %.17g (diff=%.3e)",
          A[1], expected_l10, diff);
}

static void test_trsm_overflow_boundary_direct_div(void) {
    /* P3-4: direct division produces finite DBL_MAX whereas reciprocal*rhs overflows to +Inf. */
    const double L[1] = {0x1.ccccccccccccdp-1};
    double B[1] = {0x1.cccccccccccccp+1023};
    int rc = ozaki_cpu_neon_trsm_right_lower_trans(1, 1, L, 1, B, 1);
    CHECK(rc == 0, "trsm overflow boundary rc=%d", rc);
    CHECK(isfinite(B[0]) && B[0] == DBL_MAX,
          "trsm direct division expected DBL_MAX, got %a", B[0]);
}

static void test_openblas_ilp64_basename_guard(void) {
    printf("[0a/7] Testing OpenBLAS basename-only ILP64 guard & interpose ctor long-path safety...\n");

    /* Locate a readable LP64 OpenBLAS dylib without mutating parent g_openblas_loaded state. */
    char real_ob[PATH_MAX];
    real_ob[0] = '\0';

    const char *env_cands[2] = {
        getenv("OZAKI_OPENBLAS_DYLIB"),
        getenv("OPENBLAS_DYLIB")
    };
    for (int i = 0; i < 2 && real_ob[0] == '\0'; i++) {
        if (env_cands[i] && env_cands[i][0] != '\0' && access(env_cands[i], R_OK) == 0) {
            snprintf(real_ob, sizeof(real_ob), "%s", env_cands[i]);
        }
    }
#ifdef __APPLE__
    const char *sys_cands[2] = {
        "/opt/homebrew/opt/openblas/lib/libopenblas.dylib",
        "/usr/local/opt/openblas/lib/libopenblas.dylib"
    };
    for (int i = 0; i < 2 && real_ob[0] == '\0'; i++) {
        if (access(sys_cands[i], R_OK) == 0) {
            snprintf(real_ob, sizeof(real_ob), "%s", sys_cands[i]);
        }
    }
#endif
    if (real_ob[0] == '\0') {
        int fds[2] = {-1, -1};
        if (pipe(fds) == 0) {
            fflush(stdout);
            fflush(stderr);
            pid_t pid = fork();
            if (pid == 0) {
                close(fds[0]);
                const char *rp = ozaki_cpu_openblas_resolved_path();
                if (rp && rp[0] != '\0') {
                    size_t len = strlen(rp);
                    ssize_t wr = write(fds[1], rp, len);
                    (void)wr;
                }
                close(fds[1]);
                _exit(0);
            } else if (pid > 0) {
                close(fds[1]);
                ssize_t n = read(fds[0], real_ob, sizeof(real_ob) - 1);
                close(fds[0]);
                if (n > 0) {
                    real_ob[n] = '\0';
                } else {
                    real_ob[0] = '\0';
                }
                int st = 0;
                (void)waitpid(pid, &st, 0);
            } else {
                close(fds[0]);
                close(fds[1]);
            }
        }
    }

    if (real_ob[0] != '\0' && access(real_ob, R_OK) == 0) {
        char tmpdir_tmpl[] = "/tmp/ozaki_openblas64_ilp64_XXXXXX";
        char *tmpdir = mkdtemp(tmpdir_tmpl);
        CHECK(tmpdir != NULL, "mkdtemp for openblas64/ilp64 ancestor dir failed");
        if (tmpdir) {
            char sym_ok[PATH_MAX];
            char sym_bad64[PATH_MAX];
            char sym_badilp[PATH_MAX];
            snprintf(sym_ok, sizeof(sym_ok), "%s/libopenblas.dylib", tmpdir);
            snprintf(sym_bad64, sizeof(sym_bad64), "%s/libopenblas64_.dylib", tmpdir);
            snprintf(sym_badilp, sizeof(sym_badilp), "%s/libopenblas_ilp64.dylib", tmpdir);

            int ok_ln1 = (symlink(real_ob, sym_ok) == 0);
            int ok_ln2 = (symlink(real_ob, sym_bad64) == 0);
            int ok_ln3 = (symlink(real_ob, sym_badilp) == 0);
            CHECK(ok_ln1 && ok_ln2 && ok_ln3, "failed creating OpenBLAS guard test symlinks");

            if (ok_ln1 && ok_ln2 && ok_ln3) {
                /* Case 1: ancestor dir contains 'openblas64' and 'ilp64', basename is LP64 -> MUST load sym_ok. */
                fflush(stdout);
                fflush(stderr);
                pid_t p1 = fork();
                if (p1 == 0) {
                    setenv("OZAKI_OPENBLAS_DYLIB", sym_ok, 1);
                    unsetenv("OPENBLAS_DYLIB");
                    int avail = ozaki_cpu_openblas_available();
                    const char *rp = ozaki_cpu_openblas_resolved_path();
                    double a = 2.0, b = 3.0, c = 0.0;
                    int rc = ozaki_cpu_openblas_dgemm(
                        OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                        1, 1, 1, 1.0, &a, 1, &b, 1, 0.0, &c, 1);
                    int pass = (avail == 1 && rp != NULL && strcmp(rp, sym_ok) == 0 && rc == 0 && c == 6.0);
                    _exit(pass ? 0 : 1);
                }
                int st1 = 0;
                CHECK(p1 > 0 && waitpid(p1, &st1, 0) == p1 && WIFEXITED(st1) && WEXITSTATUS(st1) == 0,
                      "LP64 OpenBLAS under openblas64/ilp64 ancestor dir must load cleanly");

                /* Case 2: basename contains 'openblas64' -> MUST be rejected (not loaded as resolved path). */
                fflush(stdout);
                fflush(stderr);
                pid_t p2 = fork();
                if (p2 == 0) {
                    setenv("OZAKI_OPENBLAS_DYLIB", sym_bad64, 1);
                    unsetenv("OPENBLAS_DYLIB");
                    const char *rp = ozaki_cpu_openblas_resolved_path();
                    int pass = (rp == NULL || strcmp(rp, sym_bad64) != 0);
                    _exit(pass ? 0 : 1);
                }
                int st2 = 0;
                CHECK(p2 > 0 && waitpid(p2, &st2, 0) == p2 && WIFEXITED(st2) && WEXITSTATUS(st2) == 0,
                      "basename containing 'openblas64' must be rejected");

                /* Case 3: basename contains 'ilp64' -> MUST be rejected (not loaded as resolved path). */
                fflush(stdout);
                fflush(stderr);
                pid_t p3 = fork();
                if (p3 == 0) {
                    setenv("OZAKI_OPENBLAS_DYLIB", sym_badilp, 1);
                    unsetenv("OPENBLAS_DYLIB");
                    const char *rp = ozaki_cpu_openblas_resolved_path();
                    int pass = (rp == NULL || strcmp(rp, sym_badilp) != 0);
                    _exit(pass ? 0 : 1);
                }
                int st3 = 0;
                CHECK(p3 > 0 && waitpid(p3, &st3, 0) == p3 && WIFEXITED(st3) && WEXITSTATUS(st3) == 0,
                      "basename containing 'ilp64' must be rejected");
            }

            unlink(sym_ok);
            unlink(sym_bad64);
            unlink(sym_badilp);
            rmdir(tmpdir);
        }
    }

    /* Round-2 [P2]: interpose ctor oz_ip_dirname_of must safely NUL-terminate & reject
     * overlong OZAKI_METAL_DYLIB (>= 4096 bytes) without reading uninitialized stack bytes. */
    {
        char interpose_path[PATH_MAX];
        interpose_path[0] = '\0';
        const char *bdir = getenv("OZAKI_BUILD_DIR");
        if (bdir && bdir[0] != '\0') {
            snprintf(interpose_path, sizeof(interpose_path), "%s/libmetal_ozaki_interpose_openblas.dylib", bdir);
        }
        if (interpose_path[0] == '\0' || access(interpose_path, R_OK) != 0) {
            snprintf(interpose_path, sizeof(interpose_path), "build/libmetal_ozaki_interpose_openblas.dylib");
        }
        if (access(interpose_path, R_OK) == 0) {
            fflush(stdout);
            fflush(stderr);
            pid_t p4 = fork();
            if (p4 == 0) {
                char huge_path[5200];
                huge_path[0] = '/';
                memset(huge_path + 1, 'a', 5100);
                memcpy(huge_path + 5101, "/libmetal_ozaki.dylib", sizeof("/libmetal_ozaki.dylib")); /* includes NUL */
                unsetenv("OZAKI_SHADER_DIR");
                setenv("OZAKI_METAL_DYLIB", huge_path, 1);
                void *h = dlopen(interpose_path, RTLD_NOW | RTLD_LOCAL);
                if (!h) _exit(2);
                const char *sdir = getenv("OZAKI_SHADER_DIR");
                /* Must never contain garbage from uninitialized stack or huge_path prefix. */
                int bad = (sdir && strncmp(sdir, "/aaaa", 5) == 0);
                dlclose(h);
                _exit(bad ? 3 : 0);
            }
            int st4 = 0;
            CHECK(p4 > 0 && waitpid(p4, &st4, 0) == p4 && WIFEXITED(st4) && WEXITSTATUS(st4) == 0,
                  "interpose ctor with overlong OZAKI_METAL_DYLIB failed (status=%d)", st4);
        }
    }
}

#ifdef __APPLE__
typedef struct {
    atomic_int active;
    atomic_int peak;
    atomic_int nested_calls;
    atomic_int failures;
} thread_probe_t;

typedef struct {
    thread_probe_t *probe;
    atomic_int arrived;
    atomic_uint mask;
    pthread_t workers[2];
} team_probe_t;

static void record_peak(atomic_int *peak, int active) {
    int old = atomic_load(peak);
    while (active > old && !atomic_compare_exchange_weak(peak, &old, active)) {}
}

static void unexpected_nested_worker(int tid, int nthreads, void *opaque) {
    (void)tid;
    (void)nthreads;
    atomic_fetch_add((atomic_int *)opaque, 1);
}

static void counted_team_worker(int tid, int nthreads, void *opaque) {
    team_probe_t *team = opaque;
    thread_probe_t *probe = team->probe;
    if (nthreads != 2 || tid < 0 || tid >= nthreads) {
        atomic_fetch_add(&probe->failures, 1);
        atomic_fetch_add(&team->arrived, 1);
        return;
    }
    team->workers[tid] = pthread_self();
    atomic_fetch_or(&team->mask, 1u << (unsigned)tid);
    record_peak(&probe->peak, atomic_fetch_add(&probe->active, 1) + 1);
    atomic_fetch_add(&team->arrived, 1);
    while (atomic_load(&team->arrived) < nthreads) sched_yield();
    if (ozaki_cpu_run_pthread_team(2, unexpected_nested_worker, &probe->nested_calls) != -1) {
        atomic_fetch_add(&probe->failures, 1);
    }
    struct timespec delay = {.tv_nsec = 1000000};
    nanosleep(&delay, NULL);
    atomic_fetch_sub(&probe->active, 1);
}

static void *run_concurrent_teams(void *opaque) {
    thread_probe_t *probe = opaque;
    for (int trial = 0; trial < 8; ++trial) {
        team_probe_t team = {.probe = probe};
        if (ozaki_cpu_run_pthread_team(2, counted_team_worker, &team) != 0 ||
            atomic_load(&team.mask) != 3 || pthread_equal(team.workers[0], team.workers[1])) {
            atomic_fetch_add(&probe->failures, 1);
        }
    }
    return NULL;
}

static void check_native_sme_team(int tid, int nthreads, void *opaque) {
    team_probe_t *team = opaque;
    int sme = 0, neon = 0;
    ozaki_cpu_sme_neon_get_config(NULL, &sme, &neon);
    if (nthreads < 1 || nthreads > 2 || tid < 0 || tid >= nthreads || sme + neon > 2 ||
        ozaki_sme_run_team(2, unexpected_nested_worker, &team->probe->nested_calls) != -1) {
        atomic_fetch_add(&team->probe->failures, 1);
    }
    atomic_fetch_add(&team->arrived, 1);
}

typedef struct {
    qos_class_t tier0;
    qos_class_t tier1;
    int tier0_workers;
    atomic_int visits;
    atomic_int mismatches;
} sme_qos_probe_t;

static void check_resource_profile_sme_qos(int tid, int nthreads, void *opaque) {
    sme_qos_probe_t *probe = opaque;
    const qos_class_t expected = tid < probe->tier0_workers ? probe->tier0 : probe->tier1;
    qos_class_t installed = QOS_CLASS_UNSPECIFIED;
    if (tid < 0 || tid >= nthreads ||
        pthread_get_qos_class_np(pthread_self(), &installed, NULL) != 0 || installed != expected) {
        atomic_fetch_add(&probe->mismatches, 1);
    }
    atomic_fetch_add(&probe->visits, 1);
}

static void test_cpu_resource_profiles(void) {
    const char *old_profile = getenv("OZAKI_RESOURCE_PROFILE");
    const char *old_budget = getenv("OZAKI_CPU_MAX_THREADS");
    char *saved_profile = old_profile ? strdup(old_profile) : NULL;
    char *saved_budget = old_budget ? strdup(old_budget) : NULL;
    if ((old_profile && !saved_profile) || (old_budget && !saved_budget)) {
        CHECK(0, "save CPU resource environment");
        free(saved_profile);
        free(saved_budget);
        return;
    }

    int performance = INT_MAX;
    int balanced = INT_MAX;
    int background = INT_MAX;
    int tier0_cores = 1;
    int dual_high_tiers = 0;
#if defined(__aarch64__)
    performance = ozaki_cpu_query_default_thread_budget();
    balanced = performance;
    int levels = 0;
    size_t size = sizeof(levels);
    dual_high_tiers = ozaki_cpu_perflevel_name_is("hw.perflevel0.name", "Super") &&
        ozaki_cpu_perflevel_name_is("hw.perflevel1.name", "Performance") &&
        sysctlbyname("hw.nperflevels", &levels, &size, NULL, 0) == 0 && levels == 2;
    if (dual_high_tiers) balanced = performance > 4 ? performance - 4 : 1;
    background = (int)(((long)performance + 1) / 2);
    size = sizeof(tier0_cores);
    (void)sysctlbyname("hw.perflevel0.physicalcpu", &tier0_cores, &size, NULL, 0);
#endif

    unsetenv("OZAKI_CPU_MAX_THREADS");
    unsetenv("OZAKI_RESOURCE_PROFILE");
    CHECK(ozaki_resource_profile_from_env() == OZAKI_RESOURCE_PROFILE_BALANCED &&
          ozaki_cpu_thread_budget() == balanced, "missing profile defaults to balanced");
    setenv("OZAKI_RESOURCE_PROFILE", "unknown", 1);
    CHECK(ozaki_resource_profile_from_env() == OZAKI_RESOURCE_PROFILE_BALANCED &&
          ozaki_cpu_thread_budget() == balanced, "unrecognized profile keeps the balanced budget");

    const struct {
        ozaki_resource_profile_t profile;
        int expected;
        qos_class_t tier0;
        qos_class_t tier1;
    } cases[] = {
        {OZAKI_RESOURCE_PROFILE_PERFORMANCE, performance, QOS_CLASS_USER_INTERACTIVE, QOS_CLASS_DEFAULT},
        {OZAKI_RESOURCE_PROFILE_BALANCED, balanced, QOS_CLASS_USER_INITIATED, QOS_CLASS_DEFAULT},
        {OZAKI_RESOURCE_PROFILE_BACKGROUND, background, QOS_CLASS_UTILITY, QOS_CLASS_UTILITY},
    };
    const int available = ozaki_cpu_sme_neon_available();
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        const char *name = ozaki_resource_profile_name(cases[i].profile);
        setenv("OZAKI_RESOURCE_PROFILE", name, 1);
        CHECK(ozaki_resource_profile_from_env() == cases[i].profile &&
              ozaki_cpu_thread_budget() == cases[i].expected &&
              ozaki_cpu_resource_thread_budget() == cases[i].expected,
              "resource profile %s budget should be %d", name, cases[i].expected);

        setenv("OZAKI_CPU_MAX_THREADS", "3", 1);
        CHECK(ozaki_cpu_thread_budget() == 3 && ozaki_cpu_resource_thread_budget() == 3,
              "explicit CPU cap overrides resource profile %s", name);
        unsetenv("OZAKI_CPU_MAX_THREADS");

        if (available && cases[i].expected > 1) {
            /* The default timing scheduler uses both QoS tiers on Super/Performance Macs. */
            const int requested = dual_high_tiers ? cases[i].expected : 2;
            sme_qos_probe_t probe = {
                .tier0 = cases[i].tier0,
                .tier1 = cases[i].tier1,
                .tier0_workers = dual_high_tiers ? tier0_cores : requested,
            };
            if (!getenv("OZAKI_SME_SCHEDULER") && !getenv("OZAKI_SME_DYNAMIC_CLUSTER") &&
                !getenv("OZAKI_SME_THREADS") && !getenv("OZAKI_NEON_THREADS")) {
                CHECK(ozaki_sme_run_team(requested, check_resource_profile_sme_qos, &probe) == 0 &&
                      atomic_load(&probe.visits) > 1 && atomic_load(&probe.mismatches) == 0,
                      "SME resources for %s must use its QoS tiers", name);
            }
        }
    }

    printf("CPU resource profiles: performance=%d, balanced=%d, background=%d\n",
           performance, balanced, background);
    if (saved_profile) setenv("OZAKI_RESOURCE_PROFILE", saved_profile, 1);
    else unsetenv("OZAKI_RESOURCE_PROFILE");
    if (saved_budget) setenv("OZAKI_CPU_MAX_THREADS", saved_budget, 1);
    else unsetenv("OZAKI_CPU_MAX_THREADS");
    free(saved_profile);
    free(saved_budget);
}

static void test_cpu_thread_budget(void) {
    const char *old = getenv("OZAKI_CPU_MAX_THREADS");
    char *saved = old ? strdup(old) : NULL;
    if (old && !saved) {
        CHECK(0, "save CPU thread budget");
        return;
    }
    setenv("OZAKI_CPU_MAX_THREADS", "invalid", 1);
    const int default_budget = ozaki_cpu_thread_budget();
#if defined(__aarch64__)
    const ozaki_resource_profile_t active_profile = ozaki_resource_profile_from_env();
    if (active_profile == OZAKI_RESOURCE_PROFILE_PERFORMANCE) {
        CHECK(default_budget == ozaki_cpu_query_default_thread_budget(),
              "invalid override must use the detected Apple Silicon budget");
    } else if (active_profile == OZAKI_RESOURCE_PROFILE_BALANCED) {
        CHECK(default_budget == ozaki_cpu_default_thread_budget(1),
              "invalid override must use the detected Apple Silicon balanced budget");
    }
#endif
    setenv("OZAKI_CPU_MAX_THREADS", "2", 1);
    CHECK(ozaki_cpu_thread_budget() == 2 && ozaki_cpu_limit_threads(64) == 2 &&
          ozaki_cpu_limit_threads(1) == 1, "CPU cap is positive and cap-only");

    thread_probe_t probe = {0};
    thread_probe_t *pd = &probe;
    enum { gcd_tasks = 31, callers = 4 };
    atomic_int visits_storage[gcd_tasks] = {0};
    atomic_int *visits = visits_storage;
    ozaki_cpu_dispatch_apply(gcd_tasks, ^(size_t task) {
        atomic_fetch_add(&visits[task], 1);
        record_peak(&pd->peak, atomic_fetch_add(&pd->active, 1) + 1);
        struct timespec delay = {.tv_nsec = 1000000};
        nanosleep(&delay, NULL);
        atomic_fetch_sub(&pd->active, 1);
    });
    for (int i = 0; i < gcd_tasks; ++i) {
        CHECK(atomic_load(&visits[i]) == 1, "GCD logical task %d must run once", i);
    }
    const int gcd_peak = atomic_load(&probe.peak);
    CHECK(gcd_peak >= 1 && gcd_peak <= 2, "GCD active workers: %d", gcd_peak);

    CHECK(ozaki_cpu_run_pthread_team(3, unexpected_nested_worker, &probe.nested_calls) == -1,
          "over-budget pthread team must be rejected");
    atomic_store(&probe.peak, 0);
    int launched = 0;
    pthread_t threads[callers];
    for (; launched < callers; ++launched) {
        if (pthread_create(&threads[launched], NULL, run_concurrent_teams, &probe) != 0) break;
    }
    for (int t = 0; t < launched; ++t) pthread_join(threads[t], NULL);
    CHECK(launched == callers, "start concurrent team callers");
    CHECK(atomic_load(&probe.peak) == 2 && atomic_load(&probe.active) == 0,
          "concurrent pthread teams must serialize, peak was %d", atomic_load(&probe.peak));
    printf("CPU default=%d capped=2, GCD peak=%d, pthread peak=%d (%d callers)\n",
           default_budget, gcd_peak, atomic_load(&probe.peak), launched);

    if (ozaki_cpu_sme_neon_available()) {
        team_probe_t sme_team = {.probe = &probe};
        CHECK(ozaki_sme_run_team(64, check_native_sme_team, &sme_team) == 0 &&
              atomic_load(&sme_team.arrived) >= 1 && atomic_load(&sme_team.arrived) <= 2,
              "native SME team must respect the shared cap");
    }
    CHECK(atomic_load(&probe.failures) == 0 && atomic_load(&probe.nested_calls) == 0,
          "callbacks must use exact partitions and nested calls must return before launching");
    if (saved) setenv("OZAKI_CPU_MAX_THREADS", saved, 1);
    else unsetenv("OZAKI_CPU_MAX_THREADS");
    free(saved);
}
#endif

int main(int argc, char **argv) {
    const int thread_budget_only = argc == 2 && strcmp(argv[1], "--thread-budget-only") == 0;
    if (thread_budget_only) {
#ifdef __APPLE__
        test_cpu_resource_profiles();
        test_cpu_thread_budget();
#endif
        return g_failures != 0;
    }
    printf("=== test_ozaki_cpu_neon ===\n");
    test_openblas_ilp64_basename_guard();
    test_openblas_discovery_and_auto();
    test_dgemm_suite();
    test_dgemm_edge_cases();
    test_laswp_and_getrf();
    test_huge_denom_getrf_precision();
    test_trsm_overflow_boundary_direct_div();
    test_trsm_suite();
    test_syrk_potrf_and_full_solves();
    bench_512_sanity();
    test_openblas_solver_suite();
#ifdef __APPLE__
    test_cpu_resource_profiles();
    test_cpu_thread_budget();
#endif

    if (g_failures == 0) {
        printf("ALL CPU BLAS (C11 / ACCELERATE / OPENBLAS) TESTS PASSED (0 failures)!\n");
        return 0;
    }
    fprintf(stderr, "FAILED with %d failure(s).\n", g_failures);
    return 1;
}
