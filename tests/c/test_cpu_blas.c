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
#include "test_common.h"
#include "../../csrc/ozaki_cpu_threads.h"
#include "../../csrc/sme/ozaki_sme_internal.h"

#include <dlfcn.h>
#include <float.h>
#include <stdbool.h>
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

typedef int (*gemm_fn)(int, int, int, int, int, int, double,
                       const double *, int, const double *, int, double, double *, int);
typedef int (*trsm_fn)(int, int, const double *, int, double *, int);

/* The same fixtures exercise both CPU providers through their public entry
 * points. Keep Accelerate independent as the comparison implementation. */
typedef struct {
    const char *name;
    gemm_fn gemm;
    int (*laswp)(int, double *, int, int, int, const int *);
    int (*getrf)(int, int, double *, int, int *);
    trsm_fn lower, lower_trans, lower_unit, upper, right_lower_trans;
    int (*syrk)(int, int, double, const double *, int, double, double *, int);
    int (*potrf)(int, double *, int);
} Provider;

static const Provider neon = {
    .name = "NEON",
    .gemm = ozaki_cpu_neon_dgemm,
    .laswp = ozaki_cpu_neon_laswp,
    .getrf = ozaki_cpu_neon_getrf_panel,
    .lower = ozaki_cpu_neon_trsm_left_lower_notrans,
    .lower_trans = ozaki_cpu_neon_trsm_left_lower_trans,
    .lower_unit = ozaki_cpu_neon_trsm_left_lower_unit,
    .upper = ozaki_cpu_neon_trsm_left_upper,
    .right_lower_trans = ozaki_cpu_neon_trsm_right_lower_trans,
    .syrk = ozaki_cpu_neon_syrk_lower,
    .potrf = ozaki_cpu_neon_potrf_lower,
};

static const Provider openblas = {
    .name = "OpenBLAS",
    .gemm = ozaki_cpu_openblas_dgemm,
    .laswp = ozaki_openblas_laswp,
    .getrf = ozaki_openblas_getrf_panel,
    .lower = ozaki_openblas_trsm_left_lower_notrans,
    .lower_trans = ozaki_openblas_trsm_left_lower_trans,
    .lower_unit = ozaki_openblas_trsm_left_lower_unit,
    .upper = ozaki_openblas_trsm_left_upper,
    .right_lower_trans = ozaki_openblas_trsm_right_lower_trans,
    .syrk = ozaki_openblas_syrk_lower,
    .potrf = ozaki_openblas_potrf_lower,
};

static double *matrix(int outer, int ld) {
    return test_calloc(outer ? (size_t)outer * ld : 1, sizeof(double));
}

static void fill_matrix(double *a, test_layout_t s, uint64_t *seed, double canary) {
    for (int i = 0; i < s.outer; ++i) {
        for (int j = 0; j < s.inner; ++j) a[i * s.ld + j] = rng_uniform(seed);
        for (int j = s.inner; j < s.ld; ++j) a[i * s.ld + j] = canary;
    }
}

static void check_padding(const double *a, test_layout_t s, double canary, const char *label) {
    for (int i = 0; i < s.outer; ++i) {
        for (int j = s.inner; j < s.ld; ++j) {
            if (f64_bits(a[i * s.ld + j]) != f64_bits(canary)) {
                CHECK(0, "%s changed padding [%d,%d]", label, i, j);
                return;
            }
        }
    }
}

/* For lower-triangle updates, the inactive upper triangle is a bitwise
 * canary even when it contains NaNs. Never fold a nonfinite value into a
 * maximum, where an unordered comparison would silently discard it. */
static void check_result(const char *label, test_layout_t s, const double *got, const double *ref,
                         const double *upper, double canary, int terms) {
    check_padding(got, s, canary, label);
    check_padding(ref, s, canary, "reference");
    double error = 0.0, scale = 1.0;
    for (int i = 0; i < s.outer; ++i) {
        for (int j = 0; j < s.inner; ++j) {
            int k = i * s.ld + j;
            if (upper && j < i) {
                if (f64_bits(got[k]) != f64_bits(upper[k]) || f64_bits(ref[k]) != f64_bits(upper[k])) {
                    CHECK(0, "%s changed upper triangle at (%d,%d)", label, j, i);
                    return;
                }
                continue;
            }
            if (!isfinite(got[k]) || !isfinite(ref[k])) {
                CHECK(0, "%s nonfinite at [%d,%d] got=%g ref=%g", label, i, j, got[k], ref[k]);
                return;
            }
            error = fmax(error, fabs(got[k] - ref[k]));
            scale = fmax(scale, fabs(ref[k]));
        }
    }
    double tolerance = 64.0 * DBL_EPSILON * terms * scale;
    CHECK(error <= tolerance, "%s %dx%d diff=%g tolerance=%g", label, s.outer, s.inner, error, tolerance);
}

static void check_nonfinite_product(test_layout_t s, const double *got, const double *ref,
                                    double alpha, double beta, double canary) {
    check_padding(got, s, canary, "OpenBLAS nonfinite");
    bool any_inf = false;
    for (int i = 0; i < s.outer; ++i) {
        for (int j = 0; j < s.inner; ++j) {
            double x = got[i * s.ld + j], y = ref[i * s.ld + j];
            bool match = (isnan(alpha) || isnan(y)) ? isnan(x) :
                isinf(x) && isinf(y) && signbit(x) == signbit(y);
            if (!match) {
                CHECK(0, "alpha=%g beta=%g at [%d,%d] got=%g ref=%g", alpha, beta, i, j, x, y);
                return;
            }
            if (isinf(x)) any_inf = true;
        }
    }
    if (isinf(alpha)) CHECK(any_inf, "alpha=%g must produce some infinities", alpha);
}

typedef struct {
    int order, ta, tb;
    int m, n, k;
    int pad_a, pad_b, pad_c;
} Product;

typedef struct { double alpha, beta; } Coefficients;

static void check_product(const Provider *cpu, Product g, const Coefficients coeffs[],
                          size_t count, uint64_t tag, uint64_t *seed) {
    test_layout_t a = test_layout(g.order, g.ta, g.m, g.k, g.pad_a);
    test_layout_t b = test_layout(g.order, g.tb, g.k, g.n, g.pad_b);
    test_layout_t c = test_layout(g.order, OZAKI_CPU_NO_TRANS, g.m, g.n, g.pad_c);
    double *A = matrix(a.outer, a.ld), *B = matrix(b.outer, b.ld);
    double *C = matrix(c.outer, c.ld), *ref = matrix(c.outer, c.ld);
    double canary = make_nan_canary(tag);
    fill_matrix(A, a, seed, canary);
    fill_matrix(B, b, seed, canary);
    for (size_t p = 0; p < count; ++p) {
        double alpha = coeffs[p].alpha, beta = coeffs[p].beta;
        fill_matrix(C, c, seed, canary);
        if (beta == 0.0) {
            for (int i = 0; i < c.outer; ++i)
                for (int j = 0; j < c.inner; ++j)
                    C[i * c.ld + j] = make_nan_canary(0xDEAD + (cpu == &neon ? j : 0));
        }
        memcpy(ref, C, (size_t)c.outer * c.ld * sizeof(double));
        gemm_fn reference = isfinite(alpha) ? ozaki_cpu_accelerate_dgemm : ozaki_cpu_neon_dgemm;
        int rc = cpu->gemm(g.order, g.ta, g.tb, g.m, g.n, g.k, alpha, A, a.ld, B, b.ld, beta, C, c.ld);
        int rr = reference(g.order, g.ta, g.tb, g.m, g.n, g.k, alpha, A, a.ld, B, b.ld, beta, ref, c.ld);
        size_t before = g_failures;
        CHECK(rc == 0 && rr == 0, "DGEMM rc=%d reference rc=%d", rc, rr);
        if (isfinite(alpha)) check_result(cpu->name, c, C, ref, NULL, canary, g.k + 1);
        else check_nonfinite_product(c, C, ref, alpha, beta, canary);
        if (g_failures != before) {
            fprintf(stderr, "%s DGEMM order=%d ta=%d tb=%d %dx%dx%d ld=%d,%d,%d alpha=%g beta=%g\n",
                    cpu->name, g.order, g.ta, g.tb, g.m, g.n, g.k, a.ld, b.ld, c.ld, alpha, beta);
        }
    }
    free(A);
    free(B);
    free(C);
    free(ref);
}

static void test_layouts(const Provider *cpu, uint64_t *seed) {
    static const int shapes[][3] = {
        {1, 1, 1}, {1, 5, 1}, {5, 1, 1}, {1, 1, 7}, {2, 3, 4}, {3, 5, 7}, {4, 4, 4},
        {5, 5, 5}, {7, 11, 13}, {37, 53, 71}, {129, 257, 131}, {131, 65, 260},
        {65, 260, 131}, {300, 300, 300},
    };
    const double alphas[] = {1.0, -1.0, 1.75, -0.35};
    const double betas[] = {0.0, 1.0, -0.6};
    const int orders[] = {OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_COL_MAJOR};
    const int trans[] = {OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS};
    for (int layout = 0; layout < 8; ++layout) {
        int oi = layout / 4, ai = (layout / 2) % 2, bi = layout % 2;
        int order = orders[oi], ta = trans[ai], tb = trans[bi];
        if (cpu == &openblas) {
            Product g = {order, ta, tb, 37, 29, 43, 5, 3, 7};
            Coefficients pair = {1.35, (oi + ai + bi) % 2 ? -0.75 : 0.0};
            check_product(cpu, g, &pair, 1, 0xB100 + layout, seed);
            continue;
        }
        for (size_t i = 0; i < COUNT_OF(shapes); ++i) {
            Product g = {order, ta, tb, shapes[i][0], shapes[i][1], shapes[i][2],
                         i % 3 == 1 ? 7 : 0, i % 3 == 2 ? 5 : 0, i % 2 ? 9 : 0};
            Coefficients pair = {alphas[i % COUNT_OF(alphas)], betas[i % COUNT_OF(betas)]};
            check_product(cpu, g, &pair, 1, 0x12345, seed);
        }
    }
}

/* Strict absolute tolerance for the contiguous cross-provider checks.
 * Reuse C across products to exercise repeated beta=0 overwrites. */
static void test_contiguous(gemm_fn reference, int m, int n, int k, double alpha,
                            int repeats, uint64_t *seed) {
    double *a = matrix(m, k), *b = matrix(k, n);
    double *got = matrix(m, n), *ref = matrix(m, n);
    /* Keep the square fixture's interleaved RNG stream and the rectangular fixture's two passes. */
    if (m == n && n == k) {
        for (int i = 0; i < m * k; ++i) {
            a[i] = rng_uniform(seed);
            b[i] = rng_uniform(seed);
        }
    } else {
        fill_matrix(a, (test_layout_t){m, k, k}, seed, 0.0);
        fill_matrix(b, (test_layout_t){k, n, n}, seed, 0.0);
    }
    for (int trial = 0; trial < repeats; ++trial) {
        int rc = ozaki_cpu_neon_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                      m, n, k, alpha, a, k, b, n, 0.0, got, n);
        int rr = reference(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                           m, n, k, alpha, a, k, b, n, 0.0, ref, n);
        CHECK(rc == 0 && rr == 0, "contiguous DGEMM rc=%d ref=%d", rc, rr);
        for (int i = 0; i < m * n; ++i) {
            double diff = fabs(got[i] - ref[i]);
            if (!(diff < 1e-11)) {
                CHECK(0, "contiguous %dx%dx%d trial %d offset %d diff=%g", m, n, k, trial, i, diff);
                break;
            }
        }
    }
    free(a);
    free(b);
    free(got);
    free(ref);
}

static void test_dgemm(void) {
    CHECK(ozaki_cpu_accelerate_available() == 1, "Accelerate must be available on macOS");
    uint64_t seed = 0x9e3779b97f4a7c15ULL;
    test_layouts(&neon, &seed);
    const double alphas[] = {0.0, -0.0, 1.0, -1.0, 2.5, -0.125};
    const double betas[] = {0.0, -0.0, 1.0, -1.0, 0.75, -2.25};
    const Product row = {OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, 19, 23, 271, 3, 5, 7};
    const Product col = {OZAKI_CPU_COL_MAJOR, OZAKI_CPU_TRANS, OZAKI_CPU_NO_TRANS, 23, 19, 271, 5, 3, 7};
    for (size_t i = 0; i < COUNT_OF(alphas); ++i) {
        for (size_t j = 0; j < COUNT_OF(betas); ++j) {
            Coefficients pair = {alphas[i], betas[j]};
            check_product(&neon, row, &pair, 1, 0x12345, &seed);
            check_product(&neon, col, &pair, 1, 0x12345, &seed);
        }
    }
    if (ozaki_cpu_openblas_available()) {
        test_contiguous(ozaki_cpu_openblas_dgemm, 67, 59, 73, 1.25, 1, &seed);
    } else {
        double x = 1.0;
        CHECK(openblas.gemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                            1, 1, 1, 1.0, &x, 1, &x, 1, 0.0, &x, 1) == -1, "unavailable OpenBLAS");
    }
}

static void test_openblas_dgemm(uint64_t *seed) {
    test_layouts(&openblas, seed);
    double c[] = {NAN, NAN, NAN, NAN};
    CHECK(openblas.gemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                        0, 2, 2, 1.0, NULL, 0, NULL, 0, 1.0, NULL, 0) == 0, "OpenBLAS M=0");
    CHECK(openblas.gemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                        2, 2, 0, 1.0, NULL, 0, NULL, 0, 0.0, c, 2) == 0, "OpenBLAS K=0");
    for (int i = 0; i < 4; ++i) CHECK(f64_bits(c[i]) == 0, "OpenBLAS K=0 must write +0");

    const Coefficients nonfinite[] = {
        {INFINITY, 0.0}, {INFINITY, 1.0}, {-INFINITY, 0.0}, {-INFINITY, 1.0}, {NAN, 0.0}, {NAN, 1.0}
    };
    const Product products[] = {
        {OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, 8, 7, 9, 3, 2, 4},
        {OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, 8, 7, 9, 3, 2, 4},
        {OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_TRANS, OZAKI_CPU_NO_TRANS, 40, 40, 48, 3, 2, 4},
        {OZAKI_CPU_COL_MAJOR, OZAKI_CPU_TRANS, OZAKI_CPU_NO_TRANS, 40, 40, 48, 3, 2, 4},
    };
    for (size_t i = 0; i < COUNT_OF(products); ++i)
        check_product(&openblas, products[i], nonfinite, COUNT_OF(nonfinite), 0xB1F0 + i, seed);
}

static void test_scaling(bool standalone) {
    test_layout_t s = standalone ? (test_layout_t){301, 259, 271} : (test_layout_t){17, 13, 21};
    const int rows = s.outer, cols = s.inner, ld = s.ld;
    double canary = make_nan_canary(standalone ? 0xCC01 : 0xAA01);
    double poison = make_nan_canary(standalone ? 0x11 : 0xBB);
    double *C = matrix(rows, ld), *expected = matrix(rows, ld);
    size_t bytes = (size_t)rows * ld * sizeof(double);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < ld; ++j) {
            C[i * ld + j] = j < cols ? poison : canary;
            expected[i * ld + j] = j < cols ? 0.0 : canary;
        }
    }

    /* Compare the entire allocation, including zero signs and NaN payloads in padding. */
    int rc = standalone
        ? ozaki_cpu_neon_scale_c(OZAKI_CPU_ROW_MAJOR, rows, cols, 0.0, C, ld)
        : neon.gemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                    rows, cols, 100, 0.0, NULL, 0, NULL, 0, 0.0, C, ld);
    CHECK(rc == 0 && !memcmp(C, expected, bytes),
          "beta=0 must write +0 and preserve padding in %dx%d (rc=%d)", rows, cols, rc);

    double beta = standalone ? -1.5 : 2.5;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            C[i * ld + j] = standalone ? i - j : (i + 1) * 0.5 - j;
            expected[i * ld + j] = beta * C[i * ld + j];
        }
    }
    rc = standalone
        ? ozaki_cpu_neon_scale_c(OZAKI_CPU_ROW_MAJOR, rows, cols, beta, C, ld)
        : neon.gemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                    rows, cols, 0, 3.0, NULL, 0, NULL, 0, beta, C, ld);
    CHECK(rc == 0 && !memcmp(C, expected, bytes),
          "scale by %g must preserve padding in %dx%d (rc=%d)", beta, rows, cols, rc);
    if (!standalone) {
        memcpy(expected, C, bytes);
        CHECK(neon.gemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                        rows, cols, 0, 9.0, NULL, 0, NULL, 0, 1.0, C, ld) == 0, "K=0 beta=1");
        CHECK(memcmp(expected, C, bytes) == 0, "K=0 beta=1 mutated C");
    }
    free(C);
    free(expected);
}

static void multiply_2x2(double alpha, const double *A, const double *B, double beta, double *C) {
    CHECK(neon.gemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                    2, 2, 2, alpha, A, 2, B, 2, beta, C, 2) == 0, "nonfinite 2x2 product");
}

static void test_dgemm_edge_cases(void) {
    CHECK(neon.gemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                    0, 5, 7, 1.0, NULL, 0, NULL, 0, 1.0, NULL, 0) == 0, "M=0");
    CHECK(neon.gemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_TRANS, OZAKI_CPU_TRANS,
                    5, 0, 7, 1.0, NULL, 0, NULL, 0, 1.0, NULL, 0) == 0, "N=0");
    CHECK(ozaki_cpu_accelerate_dgemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                     0, 5, 7, 1.0, NULL, 0, NULL, 0, 1.0, NULL, 0) == 0, "Accelerate M=0");
    test_scaling(false);
    test_scaling(true);

    double A[4] = {NAN, 2.0, 3.0, 4.0};
    double B[4] = {1.0, 0.0, 0.0, 1.0};
    double C[4] = {5.0, 6.0, 7.0, 8.0};
    multiply_2x2(1.0, A, B, 0.0, C);
    CHECK(isnan(C[0]) && isnan(C[1]) && C[2] == 3.0 && C[3] == 4.0, "NaN row propagation");

    A[0] = A[3] = B[1] = B[2] = 1.0;
    A[1] = A[2] = 0.0;
    B[0] = INFINITY;
    multiply_2x2(1.0, A, B, 0.0, C);
    CHECK(C[0] == INFINITY && isnan(C[2]), "Inf and 0*Inf propagation");

    B[0] = 1.0;
    C[0] = NAN;
    C[1] = C[2] = C[3] = 1.0;
    multiply_2x2(1.0, A, B, 1.0, C);
    CHECK(isnan(C[0]) && C[1] == 2.0, "NaN in active C");
    C[0] = 0.0;
    multiply_2x2(NAN, A, B, 0.0, C);
    CHECK(isnan(C[0]) && isnan(C[3]), "NaN alpha propagation");
    C[0] = C[1] = C[2] = C[3] = 1.0;
    multiply_2x2(1.0, A, B, NAN, C);
    CHECK(isnan(C[0]) && isnan(C[3]), "NaN beta propagation");

    double x = 1.0;
    const int row = OZAKI_CPU_ROW_MAJOR, nt = OZAKI_CPU_NO_TRANS;
    CHECK(neon.gemm(999, nt, nt, 1, 1, 1, 1.0, &x, 1, &x, 1, 0.0, &x, 1) == -1, "bad order");
    CHECK(neon.gemm(row, 999, nt, 1, 1, 1, 1.0, &x, 1, &x, 1, 0.0, &x, 1) == -1, "bad ta");
    CHECK(neon.gemm(row, nt, 999, 1, 1, 1, 1.0, &x, 1, &x, 1, 0.0, &x, 1) == -1, "bad tb");
    CHECK(neon.gemm(row, nt, nt, -1, 1, 1, 1.0, &x, 1, &x, 1, 0.0, &x, 1) == -1, "neg M");
    CHECK(neon.gemm(row, nt, nt, 2, 2, 2, 1.0, &x, 1, &x, 2, 0.0, &x, 2) == -1, "small lda");
    CHECK(neon.gemm(row, nt, nt, 2, 2, 2, 1.0, &x, 2, &x, 1, 0.0, &x, 2) == -1, "small ldb");
    CHECK(neon.gemm(row, nt, nt, 2, 2, 2, 1.0, &x, 2, &x, 2, 0.0, &x, 1) == -1, "small ldc");
    CHECK(neon.gemm(row, nt, nt, 1, 1, 1, 1.0, NULL, 1, &x, 1, 0.0, &x, 1) == -1, "NULL A");
    CHECK(neon.gemm(row, nt, nt, 1, 1, 1, 1.0, &x, 1, &x, 1, 0.0, NULL, 1) == -1, "NULL C");
    CHECK(ozaki_cpu_neon_scale_c(999, 1, 1, 1.0, &x, 1) == -1, "scale_c bad order");
    CHECK(ozaki_cpu_neon_scale_c(row, 2, 2, 1.0, &x, 1) == -1, "scale_c bad ldc");
    CHECK(x == 1.0, "bad arguments must leave C untouched");
}

static void test_laswp(const Provider *cpu, uint64_t *seed) {
    const struct { int n, m, first, end; } cases[] = {
        {7, 15, 0, 7}, {130, 120, 13, 67}, {9, 10, 5, 5}, {0, 10, 0, 5}
    };
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        int m = cases[i].m, n = cases[i].n, ld = m + 7;
        int first = cases[i].first, end = cases[i].end;
        test_layout_t shape = {n, m, ld};
        double *a = matrix(n, ld), *ref = matrix(n, ld);
        int *pivots = test_calloc(m, sizeof(int));
        double canary = make_nan_canary((cpu == &neon ? 0x3300 : 0xB200) + i);
        fill_matrix(a, shape, seed, canary);
        size_t bytes = (size_t)n * ld * sizeof(double);
        memcpy(ref, a, bytes);
        for (int j = 0; j < m; ++j) pivots[j] = j + (int)(rng_next(seed) % (m - j));
        int rc = cpu->laswp(n, a, ld, first, end, pivots);
        int rr = cpu == &neon ? ozaki_accel_laswp(n, ref, ld, first, end, pivots)
                              : neon.laswp(n, ref, ld, first, end, pivots);
        CHECK(rc == 0 && rr == 0, "%s LASWP %zu rc=%d ref=%d", cpu->name, i, rc, rr);
        check_padding(a, shape, canary, "LASWP");
        CHECK(memcmp(a, ref, bytes) == 0, "%s LASWP case %zu bit mismatch", cpu->name, i);
        free(a);
        free(ref);
        free(pivots);
    }

    double a[16] = {0};
    int bad[] = {0, 1, 99, 3};
    CHECK(cpu->laswp(4, a, 4, 0, 4, bad) == -1, "%s LASWP bad pivot", cpu->name);
    if (cpu == &neon) CHECK(ozaki_accel_laswp(4, a, 4, 0, 4, bad) == -1, "Accelerate LASWP bad pivot");
    else CHECK(openblas.laswp(-1, a, 4, 0, 4, bad) == -1, "OpenBLAS LASWP negative n");
}

static void boost_diagonal(double *a, int n, int ld, double value) {
    for (int i = 0; i < n; ++i) a[i * ld + i] += value;
}

static void test_getrf(const Provider *cpu, uint64_t *seed) {
    static const int portable[][3] = {
        {1, 1, 0}, {7, 5, 3}, {5, 7, 4}, {33, 33, 5}, {129, 37, 7},
        {37, 129, 7}, {257, 71, 9}, {71, 129, 5}, {129, 129, 11}
    };
    static const int lapack[][3] = {
        {1, 1, 0}, {7, 5, 3}, {5, 7, 4}, {37, 129, 7}, {129, 37, 7}, {129, 129, 9}
    };
    const int (*cases)[3] = cpu == &neon ? portable : lapack;
    size_t count = cpu == &neon ? COUNT_OF(portable) : COUNT_OF(lapack);
    for (size_t i = 0; i < count; ++i) {
        int m = cases[i][0], n = cases[i][1], ld = m + cases[i][2];
        int k = m < n ? m : n;
        test_layout_t shape = {n, m, ld};
        double *a = matrix(n, ld), *ref = matrix(n, ld);
        int *piv = test_calloc(k, sizeof(int)), *expected = test_calloc(k, sizeof(int));
        double canary = make_nan_canary((cpu == &neon ? 0x4400 : 0xB300) + i);
        fill_matrix(a, shape, seed, canary);
        boost_diagonal(a, k, ld, 4.0);
        memcpy(ref, a, (size_t)n * ld * sizeof(double));
        int rc = cpu->getrf(m, n, a, ld, piv);
        int rr = ozaki_accel_getrf_panel(m, n, ref, ld, expected);
        CHECK(rc == 0 && rr == 0, "%s GETRF %dx%d rc=%d ref=%d", cpu->name, m, n, rc, rr);
        for (int j = 0; j < k; ++j)
            CHECK(piv[j] >= j && piv[j] < m && piv[j] == expected[j],
                  "%s GETRF ipiv[%d]=%d expected %d", cpu->name, j, piv[j], expected[j]);
        check_result("GETRF", shape, a, ref, NULL, canary, k + 1);
        free(a);
        free(ref);
        free(piv);
        free(expected);
    }

    if (cpu == &openblas) {
        CHECK(openblas.getrf(0, 5, NULL, 0, NULL) == 0, "OpenBLAS GETRF m=0");
        CHECK(openblas.getrf(5, 0, NULL, 0, NULL) == 0, "OpenBLAS GETRF n=0");
        CHECK(openblas.getrf(-1, 5, NULL, 0, NULL) == -1, "OpenBLAS GETRF negative m");
    }

    /* One-based info, including a singularity in the second panel. */
    enum { m = 80, n = 64, ld = 85 };
    const int singular[] = {37, 0};
    for (size_t i = 0; i < COUNT_OF(singular); ++i) {
        if (i == 1 && cpu == &openblas) break;
        double *a = matrix(n, ld), *ref = matrix(n, ld);
        int piv[n], expected[n];
        for (int j = 0; j < n; ++j) if (j != singular[i]) a[j * ld + j] = i ? 3.0 : 2.0;
        memcpy(ref, a, n * ld * sizeof(double));
        int rc = cpu->getrf(m, n, a, ld, piv);
        CHECK(rc == singular[i] + 1, "%s singular column %d info=%d", cpu->name, singular[i], rc);
        if (cpu == &neon) CHECK(ozaki_accel_getrf_panel(m, n, ref, ld, expected) == rc, "Accelerate singular info");
        free(a);
        free(ref);
    }
}

static void test_pivot_extremes(void) {
    double tie[] = {1.0, -5.0, 2.0, 5.0, 0.5, 1.0, 3.0, 4.0};
    int piv[2] = {-1, -1};
    CHECK(neon.getrf(4, 2, tie, 4, piv) == 0 && piv[0] == 1, "equal pivot magnitudes must pick row 1");

    /* Inverting a subnormal pivot first would overflow. */
    double tiny[] = {1e-315, 0.5e-315, 1.0, 2.0};
    int small_piv[2] = {0, 0};
    int info = neon.getrf(2, 2, tiny, 2, small_piv);
    CHECK(info == 0 && isfinite(tiny[1]) && fabs(tiny[1] - 0.5) < 1e-6 && isfinite(tiny[3]),
          "subnormal pivot info=%d L10=%g U11=%g", info, tiny[1], tiny[3]);

    /* Inverting a huge denominator first loses bits. */
    const double pivot = 1.234567890123456e308, sub = 0.765432109876543e308;
    double huge[] = {pivot, sub, 1.0, 2.0};
    int huge_piv[2] = {-1, -1};
    CHECK(neon.getrf(2, 2, huge, 2, huge_piv) == 0 && huge[1] == sub / pivot,
          "direct division expected %.17g got %.17g", sub / pivot, huge[1]);

    const double L[] = {0x1.ccccccccccccdp-1};
    double B[] = {0x1.cccccccccccccp+1023};
    CHECK(neon.right_lower_trans(1, 1, L, 1, B, 1) == 0 && B[0] == DBL_MAX,
          "TRSM direct division expected DBL_MAX got %a", B[0]);
}

static void test_trsm(const Provider *cpu, uint64_t *seed) {
    const struct { int m, n; bool neon_only; } shapes[] = {
        {1, 1, false}, {7, 5, false}, {37, 19, false},
        {129, 71, false}, {71, 129, false}, {193, 65, true},
    };
    uint64_t poison = cpu == &neon ? 0x50 : 0x60;
    for (size_t i = 0; i < COUNT_OF(shapes); ++i) {
        if (shapes[i].neon_only && cpu != &neon) continue;
        int m = shapes[i].m, n = shapes[i].n;
        int ld = m + 5, ldr = n + 3, ldb = m + 7;
        test_layout_t shape = {n, m, ldb};
        double canary = make_nan_canary((cpu == &neon ? 0x5500 : 0xB400) + i);
        double *L = matrix(m, ld), *U = matrix(m, ld), *right = matrix(n, ldr);
        double *rhs = matrix(n, ldb), *x = matrix(n, ldb), *ref = matrix(n, ldb);
        fill_matrix(rhs, shape, seed, canary);

        /* Generate a well-conditioned triangular pair. The opposite triangle
         * carries a distinct NaN in each operand to expose stray reads. */
        for (int c = 0; c < m; ++c) {
            for (int r = 0; r < m; ++r) {
                int k = c * ld + r;
                double value = rng_uniform(seed) * 0.1 / sqrt((double)m);
                if (r == c) {
                    L[k] = 2.0 + fabs(rng_uniform(seed));
                    U[k] = 2.0 + fabs(rng_uniform(seed));
                } else {
                    L[k] = r > c ? value : make_nan_canary(poison + 2);
                    U[k] = r < c ? value : make_nan_canary(poison + 1);
                }
            }
            for (int r = m; r < ld; ++r) L[c * ld + r] = U[c * ld + r] = canary;
        }
        for (int c = 0; c < n; ++c) {
            for (int r = 0; r < n; ++r) {
                int k = c * ldr + r;
                if (r > c) right[k] = rng_uniform(seed) * 0.1 / sqrt((double)n);
                else if (r < c) right[k] = make_nan_canary(poison + 4);
                else right[k] = 2.0 + fabs(rng_uniform(seed));
            }
            for (int r = n; r < ldr; ++r) right[c * ldr + r] = canary;
        }

        double *unit = matrix(m, ld);
        memcpy(unit, L, (size_t)m * ld * sizeof(double));
        for (int r = 0; r < m; ++r) unit[r * ld + r] = make_nan_canary(poison + 3);

        const struct {
            const char *op;
            trsm_fn solve, reference;
            const double *factor;
            int stride, terms;
        } cases[] = {
            {"L", cpu->lower, ozaki_accel_trsm_left_lower_notrans, L, ld, m},
            {"L^T", cpu->lower_trans, ozaki_accel_trsm_left_lower_trans, L, ld, m},
            {"unit L", cpu->lower_unit, ozaki_accel_trsm_left_lower_unit, unit, ld, m},
            {"U", cpu->upper, ozaki_accel_trsm_left_upper, U, ld, m},
            {"right L^T", cpu->right_lower_trans, ozaki_accel_trsm_right_lower_trans, right, ldr, n},
        };
        for (size_t j = 0; j < COUNT_OF(cases); ++j) {
            size_t bytes = (size_t)n * ldb * sizeof(double);
            memcpy(x, rhs, bytes);
            memcpy(ref, rhs, bytes);
            int rc = cases[j].solve(m, n, cases[j].factor, cases[j].stride, x, ldb);
            int rr = cases[j].reference(m, n, cases[j].factor, cases[j].stride, ref, ldb);
            CHECK(rc == 0 && rr == 0, "%s TRSM %s rc=%d ref=%d", cpu->name, cases[j].op, rc, rr);
            check_result(cases[j].op, shape, x, ref, NULL, canary, cases[j].terms);
        }
        free(L);
        free(U);
        free(unit);
        free(right);
        free(rhs);
        free(x);
        free(ref);
    }
}

static void poison_upper(double *a, int n, int ld, uint64_t tag) {
    for (int c = 0; c < n; ++c)
        for (int r = 0; r < c; ++r)
            a[c * ld + r] = make_nan_canary(tag + r * 1024 + c);
}

static void test_syrk(const Provider *cpu, uint64_t *seed) {
    const struct { int n, k; bool neon_only; } shapes[] = {
        {1, 1, false}, {7, 5, false}, {37, 53, false}, {129, 71, false}, {193, 65, true},
    };
    const Coefficients pairs[] = {{-1.0, 1.0}, {1.5, 0.0}, {0.5, -0.75}, {0.0, 0.0}, {0.0, 2.0}};
    for (size_t i = 0; i < COUNT_OF(shapes); ++i) {
        if (shapes[i].neon_only && cpu != &neon) continue;
        int n = shapes[i].n, k = shapes[i].k, lda = n + 5, ldc = n + 7;
        double canary = make_nan_canary((cpu == &neon ? 0x6600 : 0xB500) + i);
        double *a = matrix(k, lda), *original = matrix(n, ldc);
        double *got = matrix(n, ldc), *ref = matrix(n, ldc);
        test_layout_t shape = {n, n, ldc};
        fill_matrix(a, (test_layout_t){k, n, lda}, seed, canary);
        for (size_t j = 0; j < COUNT_OF(pairs); ++j) {
            double alpha = pairs[j].alpha, beta = pairs[j].beta;
            fill_matrix(original, shape, seed, canary);
            poison_upper(original, n, ldc, cpu == &neon ? 0x70000 : 0xB6000);
            if (beta == 0.0) {
                for (int c = 0; c < n; ++c)
                    for (int r = c; r < n; ++r)
                        original[c * ldc + r] = make_nan_canary(0x8888);
            }
            size_t bytes = (size_t)n * ldc * sizeof(double);
            memcpy(got, original, bytes);
            memcpy(ref, original, bytes);
            const double *input = alpha == 0.0 ? NULL : a;
            int ld = input ? lda : 0;
            int rc = cpu->syrk(n, k, alpha, input, ld, beta, got, ldc);
            int rr = ozaki_accel_syrk_lower(n, k, alpha, input, ld, beta, ref, ldc);
            CHECK(rc == 0 && rr == 0, "%s SYRK alpha=%g beta=%g rc=%d ref=%d", cpu->name, alpha, beta, rc, rr);
            check_result("SYRK", shape, got, ref, original, canary, k + 1);
        }
        free(a);
        free(got);
        free(ref);
        free(original);
    }
}

static void test_potrf(const Provider *cpu, uint64_t *seed) {
    const int sizes[] = {1, 7, 37, 129, 257};
    for (size_t i = 0; i < COUNT_OF(sizes); ++i) {
        int n = sizes[i], ld = n + 9;
        double *g = matrix(n, n), *a = matrix(n, ld);
        double *got = matrix(n, ld), *ref = matrix(n, ld);
        double canary = make_nan_canary((cpu == &neon ? 0x7700 : 0xB700) + i);
        fill_matrix(g, (test_layout_t){n, n, n}, seed, 0.0);
        CHECK(cpu->syrk(n, n, 1.0 / n, g, n, 0.0, a, ld) == 0, "%s form SPD matrix", cpu->name);
        boost_diagonal(a, n, ld, 2.0);
        poison_upper(a, n, ld, cpu == &neon ? 0x90000 : 0xB8000);
        for (int c = 0; c < n; ++c)
            for (int r = n; r < ld; ++r) a[c * ld + r] = canary;
        size_t bytes = (size_t)n * ld * sizeof(double);
        memcpy(got, a, bytes);
        memcpy(ref, a, bytes);
        int rc = cpu->potrf(n, got, ld);
        int rr = ozaki_accel_potrf_lower(n, ref, ld);
        CHECK(rc == 0 && rr == 0, "%s POTRF n=%d info=%d ref=%d", cpu->name, n, rc, rr);
        check_result("POTRF", (test_layout_t){n, n, ld}, got, ref, a, canary, n);
        free(g);
        free(a);
        free(got);
        free(ref);
    }
}

static void test_non_spd(const Provider *cpu) {
    if (cpu == &openblas) {
        CHECK(cpu->potrf(0, NULL, 0) == 0, "OpenBLAS POTRF n=0");
        CHECK(cpu->potrf(-1, NULL, 0) == -1, "OpenBLAS POTRF negative n");
    }
    double inactive = cpu == &neon ? 0.0 : 999.0;
    const double first[] = {0.0, -1.0, NAN};
    for (size_t i = 0; i < COUNT_OF(first); ++i) {
        double a[] = {first[i], 0.0, inactive, 1.0};
        CHECK(cpu->potrf(2, a, 2) == 1 && f64_bits(a[2]) == f64_bits(inactive),
              "%s POTRF diagonal %g", cpu->name, first[i]);
    }
    if (cpu == &openblas) {
        double offdiag[] = {1.0, NAN, 999.0, 1.0};
        CHECK(cpu->potrf(2, offdiag, 2) == 2 && offdiag[2] == 999.0, "OpenBLAS POTRF off-diagonal NaN");
    }

    enum { n = 90 };
    double *a = matrix(n, n), *ref = matrix(n, n);
    for (int i = 0; i < n; ++i) a[i * n + i] = 4.0;
    a[70 * n + 70] = -0.25;
    memcpy(ref, a, n * n * sizeof(double));
    CHECK(cpu->potrf(n, a, n) == 71, "%s POTRF negative pivot 71", cpu->name);
    if (cpu == &neon) CHECK(ozaki_accel_potrf_lower(n, ref, n) == 71, "Accelerate POTRF pivot 71");
    for (int i = 0; i < n; ++i) a[i * n + i] = 4.0;
    a[70 * n + 70] = NAN;
    CHECK(cpu->potrf(n, a, n) == 71, "%s POTRF NaN pivot 71", cpu->name);
    free(a);
    free(ref);
}

static double max_magnitude(const double *x, int n) {
    double peak = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!isfinite(x[i])) return INFINITY;
        peak = fmax(peak, fabs(x[i]));
    }
    return peak;
}

/* Explicitly recompute R=A*X-B and test each right-hand side separately. */
static void check_residual(const Provider *cpu, const char *op, int n, int nrhs, const double *a,
                           int lda, const double *x, const double *b, int ldb) {
    double *r = matrix(nrhs, ldb);
    memcpy(r, b, (size_t)nrhs * ldb * sizeof(double));
    int rc = cpu->gemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                       n, nrhs, n, 1.0, a, lda, x, ldb, -1.0, r, ldb);
    CHECK(rc == 0, "%s %s residual rc=%d", cpu->name, op, rc);
    double norm_a = 0.0;
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int j = 0; j < n; ++j) sum += fabs(a[i + j * lda]);
        if (!isfinite(sum)) {
            CHECK(0, "%s %s invalid matrix norm at row %d", cpu->name, op, i);
            free(r);
            return;
        }
        norm_a = fmax(norm_a, sum);
    }
    double max_error = 0.0;
    for (int j = 0; j < nrhs; ++j) {
        double nr = max_magnitude(r + j * ldb, n);
        double nx = max_magnitude(x + j * ldb, n);
        double nb = max_magnitude(b + j * ldb, n);
        double scale = n * DBL_EPSILON * (norm_a * nx + nb);
        double error = scale > 0.0 && isfinite(scale) ? nr / scale : INFINITY;
        CHECK(error < 10.0, "%s %s n=%d rhs=%d backward error=%g", cpu->name, op, n, j, error);
        max_error = fmax(max_error, error);
    }
    printf("%s %s N=%d max scaled backward error %.3f\n", cpu->name, op, n, max_error);
    free(r);
}

static void test_full_solve(const Provider *cpu, int n, uint64_t *seed) {
    const int nrhs = 5, lda = n + 5, ldb = n + 3;
    double *a = matrix(n, lda), *factor = matrix(n, lda);
    double *b = matrix(nrhs, ldb), *x = matrix(nrhs, ldb);
    int *piv = test_calloc(n, sizeof(int));

    fill_matrix(a, (test_layout_t){n, n, lda}, seed, 0.0);
    boost_diagonal(a, n, lda, 2.0);
    fill_matrix(b, (test_layout_t){nrhs, n, ldb}, seed, 0.0);
    memcpy(factor, a, (size_t)n * lda * sizeof(double));
    memcpy(x, b, (size_t)nrhs * ldb * sizeof(double));
    CHECK(cpu->getrf(n, n, factor, lda, piv) == 0, "%s LU getrf", cpu->name);
    CHECK(cpu->laswp(nrhs, x, ldb, 0, n, piv) == 0, "%s LU laswp", cpu->name);
    CHECK(cpu->lower_unit(n, nrhs, factor, lda, x, ldb) == 0, "%s LU solve L", cpu->name);
    CHECK(cpu->upper(n, nrhs, factor, lda, x, ldb) == 0, "%s LU solve U", cpu->name);
    check_residual(cpu, "LU", n, nrhs, a, lda, x, b, ldb);

    double *g = matrix(n, n);
    fill_matrix(g, (test_layout_t){n, n, n}, seed, 0.0);
    CHECK(cpu->gemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS,
                    n, n, n, 1.0 / n, g, n, g, n, 0.0, a, lda) == 0, "%s form SPD matrix", cpu->name);
    boost_diagonal(a, n, lda, 3.0);
    memcpy(factor, a, (size_t)n * lda * sizeof(double));
    memcpy(x, b, (size_t)nrhs * ldb * sizeof(double));
    CHECK(cpu->potrf(n, factor, lda) == 0, "%s Cholesky potrf", cpu->name);
    CHECK(cpu->lower(n, nrhs, factor, lda, x, ldb) == 0, "%s Cholesky solve L", cpu->name);
    CHECK(cpu->lower_trans(n, nrhs, factor, lda, x, ldb) == 0, "%s Cholesky solve L^T", cpu->name);
    check_residual(cpu, "Cholesky", n, nrhs, a, lda, x, b, ldb);

    free(g);
    free(a);
    free(factor);
    free(b);
    free(x);
    free(piv);
}

static void test_solver_primitives(const Provider *cpu, uint64_t *seed) {
    test_laswp(cpu, seed);
    test_getrf(cpu, seed);
    if (cpu == &neon) {
        test_pivot_extremes();
        *seed = 0xfeedfacecafebeefULL;
    }
    test_trsm(cpu, seed);
    if (cpu == &neon) *seed = 0x0badc0de12345678ULL;
    test_syrk(cpu, seed);
    test_potrf(cpu, seed);
    test_non_spd(cpu);
    test_full_solve(cpu, 129, seed);
    if (cpu == &neon) test_full_solve(cpu, 257, seed);
}

static char *save_env(const char *key) {
    const char *value = getenv(key);
    if (!value) return NULL;
    char *copy = strdup(value);
    if (!copy) {
        perror("strdup");
        exit(EXIT_FAILURE);
    }
    return copy;
}

static void restore_env(const char *key, char *saved) {
    int rc = saved ? setenv(key, saved, 1) : unsetenv(key);
    CHECK(rc == 0, "restore %s", key);
    free(saved);
}

static void check_child(pid_t child, const char *what) {
    int status = -1;
    CHECK(child > 0 && waitpid(child, &status, 0) == child &&
          WIFEXITED(status) && WEXITSTATUS(status) == 0, "%s (status=%d)", what, status);
}

static const char *system_openblas(void) {
#ifdef __APPLE__
    const char *paths[] = {
        "/opt/homebrew/opt/openblas/lib/libopenblas.dylib",
        "/usr/local/opt/openblas/lib/libopenblas.dylib",
    };
    for (size_t i = 0; i < COUNT_OF(paths); ++i) {
        if (access(paths[i], R_OK) == 0) return paths[i];
    }
#endif
    return NULL;
}

/* Resolve a vendor image without warming the parent's retryable loader. */
static bool find_lp64_image(char path[PATH_MAX]) {
    const char *choices[] = {getenv("OZAKI_OPENBLAS_DYLIB"), getenv("OPENBLAS_DYLIB"),
                             system_openblas()};
    for (size_t i = 0; i < COUNT_OF(choices); ++i) {
        if (choices[i] && access(choices[i], R_OK) == 0 && realpath(choices[i], path)) return true;
    }
    int fds[2];
    if (pipe(fds) != 0) {
        CHECK(false, "pipe for OpenBLAS discovery");
        return false;
    }
    fflush(NULL);
    pid_t child = fork();
    if (child == 0) {
        close(fds[0]);
        const char *resolved = ozaki_cpu_openblas_resolved_path();
        if (resolved && write(fds[1], resolved, strlen(resolved)) != (ssize_t)strlen(resolved)) {
            _exit(1);
        }
        _exit(0);
    }
    close(fds[1]);
    ssize_t n = read(fds[0], path, PATH_MAX - 1);
    close(fds[0]);
    check_child(child, "OpenBLAS discovery");
    CHECK(n >= 0, "read OpenBLAS image path");
    if (n <= 0) return false;
    path[n] = '\0';
    return access(path, R_OK) == 0;
}

static void test_openblas_names(void) {
    char image[PATH_MAX];
    if (!find_lp64_image(image)) {
        puts("LP64 image unavailable. Skipping OpenBLAS basename probes.");
        return;
    }
    /* Only the basename matters. Even an LP64 image inside this directory must load. */
    char dir[] = "/tmp/ozaki_openblas64_ilp64_XXXXXX";
    if (!mkdtemp(dir)) {
        CHECK(false, "mkdtemp for OpenBLAS name checks");
        return;
    }
    const struct { const char *name; bool accept; } cases[] = {
        {"libopenblas.dylib", true},
        {"libopenblas64_.dylib", false},
        {"libopenblas_ilp64.dylib", false},
    };
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        char path[PATH_MAX];
        snprintf(path, sizeof(path), "%s/%s", dir, cases[i].name);
        if (symlink(image, path) != 0) {
            CHECK(false, "create %s", path);
            continue;
        }
        fflush(NULL);
        pid_t child = fork();
        if (child == 0) {
            if (setenv("OZAKI_OPENBLAS_DYLIB", path, 1) || unsetenv("OPENBLAS_DYLIB")) _exit(2);
            if (!cases[i].accept) {
                const char *loaded = ozaki_cpu_openblas_resolved_path();
                _exit(loaded && strcmp(loaded, path) == 0);
            }
            int available = ozaki_cpu_openblas_available();
            const char *loaded = ozaki_cpu_openblas_resolved_path();
            double a = 2.0, b = 3.0, c = 0.0;
            int rc = openblas.gemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                   1, 1, 1, 1.0, &a, 1, &b, 1, 0.0, &c, 1);
            _exit(available != 1 || !loaded || strcmp(loaded, path) || rc || c != 6.0);
        }
        check_child(child, cases[i].name);
        CHECK(unlink(path) == 0, "remove %s", path);
    }
    CHECK(rmdir(dir) == 0, "remove %s", dir);
}

static void test_interpose_long_path(void) {
    const char *lib = "libmetal_ozaki_interpose_openblas.dylib";
    const char *dir = getenv("OZAKI_BUILD_DIR");
    char path[PATH_MAX];
    if (dir && *dir) snprintf(path, sizeof(path), "%s/%s", dir, lib);
    if (!dir || !*dir || access(path, R_OK)) snprintf(path, sizeof(path), "build/%s", lib);
    if (access(path, R_OK)) {
        puts("OpenBLAS interposer unavailable. Skipping long-path check.");
        return;
    }
    fflush(NULL);
    pid_t child = fork();
    if (child == 0) {
        char huge_path[5200] = "/";
        memset(huge_path + 1, 'a', 5100);
        memcpy(huge_path + 5101, "/libmetal_ozaki.dylib", sizeof("/libmetal_ozaki.dylib"));
        if (unsetenv("OZAKI_SHADER_DIR") || setenv("OZAKI_METAL_DYLIB", huge_path, 1)) _exit(1);
        void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) _exit(2);
        const char *shaders = getenv("OZAKI_SHADER_DIR");
        bool truncated = shaders && strncmp(shaders, "/aaaa", 5) == 0;
        dlclose(handle);
        _exit(truncated ? 3 : 0);
    }
    check_child(child, "interpose constructor must reject an overlong OZAKI_METAL_DYLIB");
}

static void check_openblas_absent(void) {
    CHECK(!ozaki_cpu_openblas_has_lapack(), "OpenBLAS LAPACK must be absent");
    CHECK(!ozaki_cpu_openblas_resolved_path(), "absent OpenBLAS has no resolved path");
#ifdef __APPLE__
    CHECK(ozaki_cpu_resolve_auto_backend(0) == OZAKI_BACKEND_ACCELERATE, "Accelerate BLAS fallback");
    CHECK(ozaki_cpu_resolve_auto_backend(1) == OZAKI_BACKEND_ACCELERATE, "Accelerate LAPACK fallback");
#endif
    char *quiet = save_env("OZAKI_QUIET");
    setenv("OZAKI_QUIET", "1", 0);
    double x = 1.0;
    int ipiv = 0;
    CHECK(openblas.gemm(OZAKI_CPU_ROW_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                        1, 1, 1, 1.0, &x, 1, &x, 1, 0.0, &x, 1) == -1, "unavailable dgemm");
    CHECK(openblas.getrf(1, 1, &x, 1, &ipiv) == -1, "unavailable getrf");
    CHECK(openblas.laswp(1, &x, 1, 0, 1, &ipiv) == -1, "unavailable laswp");
    CHECK(openblas.lower_unit(1, 1, &x, 1, &x, 1) == -1, "unavailable trsm_llu");
    CHECK(openblas.upper(1, 1, &x, 1, &x, 1) == -1, "unavailable trsm_lu");
    CHECK(openblas.potrf(1, &x, 1) == -1, "unavailable potrf");
    CHECK(openblas.right_lower_trans(1, 1, &x, 1, &x, 1) == -1, "unavailable trsm_rlt");
    CHECK(openblas.lower(1, 1, &x, 1, &x, 1) == -1, "unavailable trsm_lln");
    CHECK(openblas.lower_trans(1, 1, &x, 1, &x, 1) == -1, "unavailable trsm_llt");
    CHECK(openblas.syrk(1, 1, 1.0, &x, 1, 0.0, &x, 1) == -1, "unavailable syrk");
    restore_env("OZAKI_QUIET", quiet);
}

static void check_openblas_retry(const char *path) {
    ozaki_cpu_set_openblas_path(path);
    CHECK(ozaki_cpu_openblas_available() == 1, "retry with %s", path);
    const char *loaded = ozaki_cpu_openblas_resolved_path();
    char expected[PATH_MAX], got[PATH_MAX];
    CHECK(loaded && (strcmp(path, loaded) == 0 ||
          (realpath(path, expected) && realpath(loaded, got) && strcmp(expected, got) == 0)),
          "resolved OpenBLAS path %s, expected %s", loaded ? loaded : "(null)", path);
    CHECK(ozaki_cpu_openblas_has_lapack() == 1, "registered LP64 OpenBLAS must have LAPACK");
    CHECK(ozaki_cpu_resolve_auto_backend(0) == OZAKI_BACKEND_OPENBLAS, "BLAS after registration");
    CHECK(ozaki_cpu_resolve_auto_backend(1) == OZAKI_BACKEND_OPENBLAS, "LAPACK after registration");
}

#ifdef __APPLE__
static void check_openblas_cap(const char *path) {
    void *handle = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    CHECK(handle != NULL, "reopen loaded OpenBLAS");
    if (!handle) return;
    typedef int (*query_fn)(void);
    query_fn get_threads = (query_fn)dlsym(handle, "scipy_openblas_get_num_threads");
    if (!get_threads) get_threads = (query_fn)dlsym(handle, "openblas_get_num_threads");
    if (get_threads) {
        int threads = get_threads();
        int budget = ozaki_cpu_thread_budget();
        CHECK(threads > 0 && threads <= budget, "OpenBLAS threads=%d budget=%d", threads, budget);

        /* Also check the default against hardware independently of the budget code. */
        const char *env[] = {"OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS", "OMP_NUM_THREADS"};
        bool overridden = ozaki_cpu_env_thread_limit("OZAKI_CPU_MAX_THREADS") > 0;
        for (size_t i = 0; i < COUNT_OF(env); ++i) {
            const char *value = getenv(env[i]);
            if (value && *value) overridden = true;
        }
        int cores = 0;
        size_t size = sizeof(cores);
        if (!overridden && !sysctlbyname("hw.perflevel0.physicalcpu", &cores, &size, NULL, 0) &&
            cores > 0) {
            char first[32] = {0}, second[32] = {0};
            size_t n0 = sizeof(first), n1 = sizeof(second);
            int extra = 0;
            size = sizeof(extra);
            if (!sysctlbyname("hw.perflevel0.name", first, &n0, NULL, 0) &&
                !sysctlbyname("hw.perflevel1.name", second, &n1, NULL, 0) &&
                !strcmp(first, "Super") && !strcmp(second, "Performance") &&
                !sysctlbyname("hw.perflevel1.physicalcpu", &extra, &size, NULL, 0) && extra > 0) {
                cores += extra;
            }
            CHECK(threads <= cores, "OpenBLAS threads=%d performance cores=%d", threads, cores);
        }
        printf("OpenBLAS %s threads=%d budget=%d\n", path, threads, budget);
    }
    dlclose(handle);
}
#endif

static void test_openblas_discovery_and_auto(void) {
    if (!system_openblas()) {
        char *oz = save_env("OZAKI_OPENBLAS_DYLIB");
        char *ob = save_env("OPENBLAS_DYLIB");
        unsetenv("OZAKI_OPENBLAS_DYLIB");
        unsetenv("OPENBLAS_DYLIB");
        ozaki_cpu_set_openblas_path("/nonexistent/libopenblas64.dylib");
        if (!ozaki_cpu_openblas_available()) {
            check_openblas_absent();
            const char *configured = oz && *oz ? oz : ob;
            if (configured && *configured) check_openblas_retry(configured);
        }
        restore_env("OZAKI_OPENBLAS_DYLIB", oz);
        restore_env("OPENBLAS_DYLIB", ob);
    }
    if (!ozaki_cpu_openblas_available()) {
        puts("OpenBLAS unavailable. Checked CPU fallback.");
        return;
    }
    const char *path = ozaki_cpu_openblas_resolved_path();
    CHECK(path && *path, "loaded OpenBLAS must resolve to a nonempty path");
    char *before = path ? strdup(path) : NULL;
    ozaki_cpu_set_openblas_path("/should/be/ignored/after/load.dylib");
    path = ozaki_cpu_openblas_resolved_path();
    CHECK(before && path && !strcmp(before, path), "registration changed loaded OpenBLAS path");
    free(before);
    CHECK(ozaki_cpu_resolve_auto_backend(0) == OZAKI_BACKEND_OPENBLAS, "AUTO must use LP64 BLAS");
    if (ozaki_cpu_openblas_has_lapack()) {
        CHECK(ozaki_cpu_resolve_auto_backend(1) == OZAKI_BACKEND_OPENBLAS, "AUTO must use LAPACK");
    }
#ifdef __APPLE__
    if (path) check_openblas_cap(path);
#endif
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

/* Fork before the first team request so a lazy owner check cannot pass by accident. */
static void test_child_cpu_dispatch(void) {
    char *saved = save_env("OZAKI_CPU_MAX_THREADS");
    CHECK(setenv("OZAKI_CPU_MAX_THREADS", "2", 1) == 0, "set fork probe budget");
    /* 256 columns x 256 pivots reaches the parallel LASWP threshold. */
    enum { n = 256 };
    double *a = matrix(n, n);
    int pivots[n];
    for (int i = 0; i < n; ++i) pivots[i] = i < n / 2 ? n - 1 - i : i;
    for (int i = 0; i < n * n; ++i) a[i] = i;
    fflush(NULL);
    pid_t child = fork();
    if (child == 0) {
        alarm(5);
        atomic_int callbacks = 0;
        if (ozaki_cpu_in_owner_process() ||
            ozaki_cpu_run_pthread_team(2, unexpected_nested_worker, &callbacks) != -1 ||
            atomic_load(&callbacks) != 0) _exit(1);
        if (neon.laswp(n, a, n, 0, n, pivots)) _exit(2);
        for (int col = 0; col < n; ++col) {
            for (int row = 0; row < n; ++row) {
                if (a[col * n + row] != col * n + n - 1 - row) _exit(3);
            }
        }
        _exit(0);
    }
    check_child(child, "forked LASWP must reverse every column without a pthread team");
    free(a);
    CHECK(ozaki_cpu_in_owner_process(), "the parent must still own the CPU pool");
    restore_env("OZAKI_CPU_MAX_THREADS", saved);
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

static int sme_product(double *result) {
    double a = 2.0, b = 3.0;
    return ozaki_cpu_sme_neon_dgemm(
        OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
        1, 1, 1, 1.0, &a, 1, &b, 1, 0.0, result, 1);
}

static void check_native_sme_team(int tid, int nthreads, void *opaque) {
    team_probe_t *team = opaque;
    int sme = 0, neon = 0;
    ozaki_cpu_sme_neon_get_config(NULL, &sme, &neon);
    /* The caller waits for this worker with the pool submission lock held.
     * Both the query and the recursive product must return without waiting. */
    double c = -7.0;
    const char *name = ozaki_sme_neon_scheduler_name();
    const int rc = sme_product(&c);
    if (!name || !strcmp(name, "uninit") || rc != -1 || c != -7.0 ||
        nthreads < 1 || nthreads > 2 || tid < 0 || tid >= nthreads || sme + neon > 2 ||
        ozaki_sme_run_team(2, unexpected_nested_worker, &team->probe->nested_calls) != -1) {
        atomic_fetch_add(&team->probe->failures, 1);
    }
    atomic_fetch_add(&team->arrived, 1);
}

static void check_inline_sme_product(int tid, int nthreads, void *opaque) {
    double c = -7.0;
    const int rc = sme_product(&c);
    *(bool *)opaque = tid == 0 && nthreads == 1 && rc == 0 && c == 6.0;
}

typedef struct {
    qos_class_t tier0;
    qos_class_t tier1;
    int tier0_workers;
    ozaki_resource_profile_t profile;
    atomic_int visits;
    atomic_int mismatches;
} sme_qos_probe_t;

static void check_resource_profile_sme_qos(int tid, int nthreads, void *opaque) {
    sme_qos_probe_t *probe = opaque;
    const qos_class_t expected = tid < probe->tier0_workers ? probe->tier0 : probe->tier1;
    qos_class_t installed = QOS_CLASS_UNSPECIFIED;
    if (tid < 0 || tid >= nthreads || ozaki_cpu_current_profile() != probe->profile ||
        pthread_get_qos_class_np(pthread_self(), &installed, NULL) != 0 || installed != expected) {
        atomic_fetch_add(&probe->mismatches, 1);
    }
    atomic_fetch_add(&probe->visits, 1);
}

static void test_cpu_resource_profiles(void) {
    char *saved_profile = save_env("OZAKI_RESOURCE_PROFILE");
    char *saved_budget = save_env("OZAKI_CPU_MAX_THREADS");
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
    const bool default_sme = ozaki_cpu_sme_neon_available() &&
        !getenv("OZAKI_SME_SCHEDULER") && !getenv("OZAKI_SME_THREADS") && !getenv("OZAKI_NEON_THREADS");
    for (size_t step = 0; step <= COUNT_OF(cases); ++step) {
        const size_t i = step % COUNT_OF(cases); /* Return to full width after background. */
        const char *name = ozaki_resource_profile_name(cases[i].profile);
        setenv("OZAKI_RESOURCE_PROFILE", name, 1);
        CHECK(ozaki_resource_profile_from_env() == cases[i].profile &&
              ozaki_cpu_thread_budget() == cases[i].expected &&
              ozaki_cpu_resource_thread_budget() == cases[i].expected,
              "resource profile %s budget should be %d", name, cases[i].expected);

        setenv("OZAKI_CPU_MAX_THREADS", "3", 1);
        const int limit = cases[i].expected < 3 ? cases[i].expected : 3;
        CHECK(ozaki_cpu_thread_budget() == limit && ozaki_cpu_resource_thread_budget() == limit,
              "explicit CPU cap only narrows resource profile %s", name);
        unsetenv("OZAKI_CPU_MAX_THREADS");

        /* Alternate task widths against an intentionally different process policy. */
        const int other = i == 2 ? 0 : 2;
        setenv("OZAKI_RESOURCE_PROFILE", ozaki_resource_profile_name(cases[other].profile), 1);
        const ozaki_resource_profile_t profile = cases[i].profile;
        ozaki_cpu_task_profile = profile;
        CHECK(ozaki_cpu_thread_budget() == cases[i].expected &&
              ozaki_cpu_resource_thread_budget() == cases[other].expected, "%s task isolation", name);
        atomic_int errors = 0, *misrouted = &errors;
        ozaki_cpu_dispatch_apply(17, ^(size_t task) {
            (void)task;
            if (ozaki_cpu_current_profile() != profile) atomic_fetch_add(misrouted, 1);
        });
        CHECK(!atomic_load(&errors), "%s GCD task policy", name);
        if (default_sme && cases[i].expected > 1) {
            /* The default timing scheduler uses both QoS tiers on Super/Performance Macs. */
            const int requested = dual_high_tiers ? cases[i].expected : 2;
            sme_qos_probe_t probe = {
                .tier0 = cases[i].tier0,
                .tier1 = cases[i].tier1,
                .tier0_workers = dual_high_tiers ? tier0_cores : requested,
                .profile = cases[i].profile,
            };
            CHECK(ozaki_sme_run_team(requested, check_resource_profile_sme_qos, &probe) == 0 &&
                  atomic_load(&probe.visits) == requested && atomic_load(&probe.mismatches) == 0,
                  "SME resources for %s must use its QoS tiers", name);
        }
        ozaki_cpu_task_profile = OZAKI_RESOURCE_PROFILE_INHERIT;
    }

    printf("CPU resource profiles: performance=%d, balanced=%d, background=%d\n",
           performance, balanced, background);
    restore_env("OZAKI_RESOURCE_PROFILE", saved_profile);
    restore_env("OZAKI_CPU_MAX_THREADS", saved_budget);
}

static void test_cpu_thread_budget(void) {
    char *saved = save_env("OZAKI_CPU_MAX_THREADS");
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
    } else {
        const int cores = ozaki_cpu_query_default_thread_budget();
        CHECK(default_budget == cores / 2 + cores % 2,
              "invalid override must use half the detected performance cores");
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
        bool inline_ok = false;
        CHECK(ozaki_sme_run_team(1, check_inline_sme_product, &inline_ok) == 0 && inline_ok,
              "inline callback must allow a regular product");
    }
    CHECK(atomic_load(&probe.failures) == 0 && atomic_load(&probe.nested_calls) == 0,
          "callbacks must use exact partitions and nested calls must return before launching");
    restore_env("OZAKI_CPU_MAX_THREADS", saved);
}
#endif

int main(int argc, char **argv) {
#ifdef __APPLE__
    test_child_cpu_dispatch();
#endif
    const bool threads_only = argc == 2 && strcmp(argv[1], "--thread-budget-only") == 0;
    if (!threads_only) {
        test_openblas_names();
        test_interpose_long_path();
        test_openblas_discovery_and_auto();
        test_dgemm();
        test_dgemm_edge_cases();
        uint64_t seed = 0x123456789abcdef0ULL;
        test_solver_primitives(&neon, &seed);
        seed = 0x512512ULL;
        test_contiguous(ozaki_cpu_accelerate_dgemm, 512, 512, 512, 1.0, 8, &seed);
        if (ozaki_cpu_openblas_has_lapack()) {
            seed = 0x0b1a50b1a5123456ULL;
            test_openblas_dgemm(&seed);
            test_solver_primitives(&openblas, &seed);
        } else {
            puts("OpenBLAS LAPACK unavailable. Skipping OpenBLAS solver parity.");
        }
    }
#ifdef __APPLE__
    test_cpu_resource_profiles();
    test_cpu_thread_budget();
#endif
    return test_summary("test_cpu_blas");
}
