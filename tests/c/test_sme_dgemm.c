#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif

#include "ozaki_cpu_blas.h"
#include "../../csrc/sme/ozaki_sme_internal.h"
#include "sme_abi_probes.h"
#include "../../csrc/ozaki_cpu_threads.h"
#include "test_common.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdint.h>
#include <sys/wait.h>
#include <unistd.h>

#define ROW OZAKI_CPU_ROW_MAJOR
#define COL OZAKI_CPU_COL_MAJOR
#define N OZAKI_CPU_NO_TRANS
#define T OZAKI_CPU_TRANS

/* This suite also checks from worker threads. Do not write shared counters. */
#define REQUIRE(condition) do {                                                \
    if (!(condition)) {                                                       \
        fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, __func__, #condition); \
        exit(EXIT_FAILURE);                                                   \
    }                                                                         \
} while (0)

static double poison(void) {
    return f64_from_bits(UINT64_C(0x7ff80000000dabac));
}

static double sample(int i, int j, int salt) {
    const int numerator = (i * 31 + j * 67 + salt * 101) % 127 - 63;
    return ldexp((double)numerator / 71.0, (i * 3 + j + salt) % 7 - 3);
}

static uint32_t bits_f32(float value) {
    uint32_t u;
    memcpy(&u, &value, sizeof(u));
    return u;
}

static float poison_f32(void) {
    const uint32_t u = UINT32_C(0x7fc0dab1);
    float value;
    memcpy(&value, &u, sizeof(value));
    return value;
}

static float sample_f32(int i, int j, int salt) {
    const int numerator = (i * 31 + j * 67 + salt * 101) % 127 - 63;
    return ldexpf((float)numerator / 71.0f, (i * 3 + j + salt) % 7 - 3);
}

typedef struct {
    int order, ta, tb, m, n, k;
    double alpha, beta;
} gemm_case;

typedef struct {
    int outer, inner, ld;
    bool row;
} view;

static view layout(int order, int trans, int rows, int cols, int pad) {
    test_layout_t s = test_layout(order, trans, rows, cols, pad);
    return (view){s.outer, s.inner, s.ld, (order == ROW) == (trans == N)};
}

static size_t at(view v, int i, int j) {
    return v.row ? (size_t)i * v.ld + j : (size_t)j * v.ld + i;
}

static size_t length(view v) {
    return (size_t)v.outer * v.ld;
}

/* Zero salt leaves the whole output poisoned for a beta=0 read trap. */
static double *matrix(view v, int salt) {
    double *p = test_calloc(length(v), sizeof(*p));
    for (int i = 0; i < v.outer; ++i) {
        for (int j = 0; j < v.ld; ++j) {
            p[(size_t)i * v.ld + j] = !salt || j >= v.inner ? poison()
                : v.row ? sample(i, j, salt) : sample(j, i, salt);
        }
    }
    return p;
}

static float *matrix_f32(view v, int salt) {
    float *p = test_calloc(length(v), sizeof(*p));
    for (int i = 0; i < v.outer; ++i) {
        for (int j = 0; j < v.ld; ++j) {
            p[(size_t)i * v.ld + j] = !salt || j >= v.inner ? poison_f32()
                : v.row ? sample_f32(i, j, salt) : sample_f32(j, i, salt);
        }
    }
    return p;
}

/* Panel products use a scalar FMA oracle on corners and tile boundaries.
 * Check all padding, and compare every result bit between execution modes. */
static bool boundary(int i, int n) {
    return i < 2 || i == 15 || i == 16 || i == 31 || i == 32 || i == 63 || i == 64
        || i == 127 || i == 128 || i == 511 || i == 512 || i == 1024
        || i == n - 33 || i == n - 17 || i >= n - 2;
}

static void compare(gemm_case q, view c, const void *got, const void *expected,
                    size_t width, bool sampled, const char *name) {
    const unsigned char *x = got, *y = expected;
    if (!sampled && memcmp(x, y, length(c) * width) == 0) return;
    for (int i = 0; i < c.outer; ++i) {
        for (int j = 0; j < c.ld; ++j) {
            if (sampled && j < c.inner && !(boundary(i, c.outer) && boundary(j, c.inner))) continue;
            const size_t pos = ((size_t)i * c.ld + j) * width;
            if (memcmp(x + pos, y + pos, width) != 0) {
                fprintf(stderr, "%s, %dx%dx%d order=%d ta=%d tb=%d, vector %d element %d%s\n",
                        name, q.m, q.n, q.k, q.order, q.ta, q.tb, i, j, j >= c.inner ? " (padding)" : "");
                exit(EXIT_FAILURE);
            }
        }
    }
}

static void compare_dgemm_modes(gemm_case q, const double *a, int lda, const double *b, int ldb,
                                double *c, view cv, bool sme3) {
    const size_t bytes = length(cv) * sizeof(*c);
    double *initial = test_calloc(length(cv), sizeof(*initial));
    double *other = test_calloc(length(cv), sizeof(*other));
    memcpy(initial, c, bytes);
    const ozaki_sme_exec_mode_t modes[] = {OZAKI_SME_EXEC_DEFAULT, OZAKI_SME_EXEC_SME3, OZAKI_SME_EXEC_NEON};
    for (size_t i = 0; i < COUNT_OF(modes); ++i) {
        if (!sme3 && modes[i] == OZAKI_SME_EXEC_SME3) continue;
        double *out = i ? other : c;
        if (i) memcpy(out, initial, bytes);
        REQUIRE(ozaki_cpu_sme_neon_dgemm_ex(q.order, q.ta, q.tb, q.m, q.n, q.k, q.alpha, a, lda,
                                             b, ldb, q.beta, out, cv.ld, modes[i]) == 0);
        if (i) compare(q, cv, out, c, sizeof(*c), false, modes[i] == OZAKI_SME_EXEC_SME3 ? "SME3" : "NEON");
    }
    free(other);
    free(initial);
}

typedef enum { FULL, TALL, WIDE } product_shape;
typedef struct { int a, b, c; } salts;

static const salts layout_inputs = {1, 3, 7};

static salts panel_inputs(int index) {
    return (salts){11 + index, 17 + index, 23 + index};
}

static void check_dgemm(gemm_case q, product_shape shape, int seed) {
    const int m = q.m, n = q.n, k = q.k;
    const double alpha = q.alpha, beta = q.beta;
    const view av = layout(q.order, q.ta, m, k, 3), bv = layout(q.order, q.tb, k, n, 5);
    const view cv = layout(q.order, N, m, n, 7);
    salts data = layout_inputs;
    if (shape == TALL) data = panel_inputs(seed);
    if (shape == WIDE) data = (salts){31 + seed, 37 + seed, 41 + seed};
    double *a = matrix(av, data.a), *b = matrix(bv, data.b);
    double *c = matrix(cv, beta == 0.0 ? 0 : data.c);
    double *expected = matrix(cv, 0);
    for (int i = 0; i < m; ++i) {
        if (shape != FULL && !boundary(i, m)) continue;
        for (int j = 0; j < n; ++j) {
            if (shape != FULL && !boundary(j, n)) continue;
            double acc = 0.0;
            for (int p = 0; p < k; ++p) acc = fma(a[at(av, i, p)], b[at(bv, p, j)], acc);
            const size_t ij = at(cv, i, j);
            expected[ij] = beta == 0.0 ? alpha * acc : alpha * acc + beta * c[ij];
        }
    }
    if (shape == FULL) {
        REQUIRE(ozaki_cpu_sme_neon_dgemm(q.order, q.ta, q.tb, m, n, k, alpha, a, av.ld,
                                         b, bv.ld, beta, c, cv.ld) == 0);
    } else {
        compare_dgemm_modes(q, a, av.ld, b, bv.ld, c, cv, shape == TALL);
    }
    compare(q, cv, c, expected, sizeof(*c), shape != FULL, "DGEMM FMA");
#ifdef OZAKI_HAVE_MPFR
    if (shape == FULL) {
        /* Check a separately accumulated high-precision oracle at stepped output points. */
        mpfr_t lhs, rhs, sum, abs_sum, term;
        mpfr_inits2(512, lhs, rhs, sum, abs_sum, term, (mpfr_ptr)0);
        for (int i = 0; i < m; i += 9) {
            for (int j = 0; j < n; j += 11) {
                mpfr_set_zero(sum, 1);
                mpfr_set_zero(abs_sum, 1);
                for (int p = 0; p < k; ++p) {
                    mpfr_set_d(lhs, a[at(av, i, p)], MPFR_RNDN);
                    mpfr_set_d(rhs, b[at(bv, p, j)], MPFR_RNDN);
                    mpfr_mul(term, lhs, rhs, MPFR_RNDN);
                    mpfr_add(sum, sum, term, MPFR_RNDN);
                    mpfr_abs(term, term, MPFR_RNDN);
                    mpfr_add(abs_sum, abs_sum, term, MPFR_RNDN);
                }
                mpfr_mul_d(sum, sum, alpha, MPFR_RNDN);
                if (beta != 0.0) {
                    mpfr_set_d(term, sample(i, j, data.c), MPFR_RNDN);
                    mpfr_mul_d(term, term, beta, MPFR_RNDN);
                    mpfr_add(sum, sum, term, MPFR_RNDN);
                }
                const double ref = mpfr_get_d(sum, MPFR_RNDN);
                const double scale = mpfr_get_d(abs_sum, MPFR_RNDU);
                const double error = fabs(c[at(cv, i, j)] - ref);
                REQUIRE(scale == 0.0 ? error == 0.0 : error / scale < 16 * DBL_EPSILON);
            }
        }
        mpfr_clears(lhs, rhs, sum, abs_sum, term, (mpfr_ptr)0);
    }
#endif
    free(expected); free(c); free(b); free(a);
}

static void test_layouts(void) {
    for (int order = ROW; order <= COL; ++order) {
        for (int ta = N; ta <= T; ++ta) {
            for (int tb = N; tb <= T; ++tb) {
                const gemm_case cases[] = {
                    {order, ta, tb, 5, 19, 17, 1.0, -0.0},
                    {order, ta, tb, 16, 16, 128, -1.0, 1.0},
                    {order, ta, tb, 65, 67, 515, 0.3, -0.6},
                };
                for (size_t i = 0; i < COUNT_OF(cases); ++i) check_dgemm(cases[i], FULL, 0);
                if (order == COL) {
                    /* Aligned direct stores followed by odd row and column edges. */
                    check_dgemm((gemm_case){COL, ta, tb, 65, 129, 64, -0.75, -0.0}, FULL, 0);
                    check_dgemm((gemm_case){COL, ta, tb, 65, 129, 64, -1.0, 1.0}, FULL, 0);
                    check_dgemm((gemm_case){COL, ta, tb, 65, 129, 64, 0.3, -0.6}, FULL, 0);
                }
            }
        }
    }
}

static void test_panels(void) {
    /* Unpadded mode comparison uses the physical buffer index for its samples. */
    const gemm_case q = {COL, N, T, 97, 131, 73, -1.0, 1.0};
    double *a = matrix(layout(ROW, N, q.m, q.k, 0), 21);
    double *b = matrix(layout(ROW, N, q.k, q.n, 0), 23);
    double *c = matrix(layout(ROW, N, q.m, q.n, 0), 29);
    compare_dgemm_modes(q, a, q.m, b, q.n, c, layout(COL, N, q.m, q.n, 0), true);
    free(c); free(b); free(a);

    /* Tall LU panels include direct stores, edges and k=640 accumulator reuse. */
    const gemm_case tall[] = {
        {COL, N, N, 1024, 256, 256, -1.0, 1.0},
        {COL, N, N, 1057, 321, 320, -1.0, 1.0},
        {ROW, N, T, 1057, 321, 320, 0.5, -0.25},
        {COL, N, N, 1024, 384, 640, -1.0, 1.0},
        {COL, N, N, 1057, 321, 640, -1.0, 1.0},
        {ROW, T, N, 1057, 321, 640, 1.25, 0.0},
    };
    for (size_t i = 0; i < COUNT_OF(tall); ++i) check_dgemm(tall[i], TALL, (int)i);
    /* Wide U12 TRSM updates exercise column-outer scheduling. */
    const gemm_case wide[] = {
        {COL, N, N, 64, 2304, 64, -1.0, 1.0},
        {COL, N, N, 160, 2304, 160, -1.0, 1.0},
        {COL, N, N, 73, 2317, 67, -1.0, 1.0},
        {ROW, N, T, 96, 2319, 80, 0.75, -0.5},
        {COL, T, N, 64, 2304, 128, 1.25, 0.0},
    };
    for (size_t i = 0; i < COUNT_OF(wide); ++i) check_dgemm(wide[i], WIDE, (int)i);
}

static void test_validation(void) {
    const double b[4] = {1.0, 0.0, 0.0, 1.0};
    double a[4] = {1.0, 2.0, 3.0, 4.0};
    const double initial[4] = {1.0, 2.0, 3.0, 4.0};
    double c[4];
    memcpy(c, initial, sizeof(c));
    REQUIRE(ozaki_cpu_sme_neon_dgemm(-1, N, N, 2, 2, 2, 1, a, 2, b, 2, 0, c, 2) == -1);
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, -1, N, 2, 2, 2, 1, a, 2, b, 2, 0, c, 2) == -1);
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, -2, 2, 2, 1, a, 2, b, 2, 0, c, 2) == -1);
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, -1, 1, a, 2, b, 2, 0, c, 2) == -1);
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 1, a, 1, b, 2, 0, c, 2) == -1);
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 1, a, 2, b, 1, 0, c, 2) == -1);
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 1, a, 2, b, 2, 0, c, 1) == -1);
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 1, NULL, 2, b, 2, 0, c, 2) == -1);
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 1, a, 2, NULL, 2, 0, c, 2) == -1);
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 1, a, 2, b, 2, 0, NULL, 2) == -1);
    const uintptr_t near_end = UINTPTR_MAX & ~(uintptr_t)(_Alignof(double) - 1);
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 1, (void *)near_end, 2,
                                   b, 2, 0, c, 2) == -1);
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, INT_MAX, INT_MAX, 1, 1, a, 1,
                                   b, INT_MAX, 0, c, INT_MAX) == -1);
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 1, a, 2, b, 2, 0, a, 2) == -1);
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 1, b, 2, a, 2, 0, a, 2) == -1);
    REQUIRE(memcmp(a, initial, sizeof(a)) == 0 && memcmp(c, initial, sizeof(c)) == 0);
}

static void test_overlap(void) {
    for (int order = ROW; order <= COL; ++order) {
        double a[24] = {1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0};
        /* Both inputs use the same active data. C takes two disjoint elements
         * out of the padding of each physical vector. */
        REQUIRE(ozaki_cpu_sme_neon_dgemm(order, N, N, 2, 2, 2, 1, a, 8, a, 8,
                                       0, a + 2, 8) == 0);
        REQUIRE(a[2] == 7.0 && a[3] == 10.0 && a[10] == 15.0 && a[11] == 22.0);
        REQUIRE(a[0] == 1.0 && a[1] == 2.0 && a[8] == 3.0 && a[9] == 4.0);
        double saved[24];
        memcpy(saved, a, sizeof(a));
        /* The spans intersect and only the second C vector overlaps input. */
        REQUIRE(ozaki_cpu_sme_neon_dgemm(order, N, N, 2, 2, 2, 1, a, 8, a, 8,
                                       0, a + 2, 6) == -1);
        REQUIRE(memcmp(a, saved, sizeof(a)) == 0);
        REQUIRE(ozaki_cpu_sme_neon_dgemm(order, N, N, 2, 2, 2, 1, a, 8, a, 8,
                                       0, a + 2, 9) == 0);
    }
}

static void test_inactive(void) {
    double c[6] = {poison(), poison(), poison(), poison(), poison(), poison()};
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 0, 3, 2, NAN, NULL, 0, NULL, 0,
                                   NAN, NULL, 0) == 0);
    REQUIRE(ozaki_cpu_sme_neon_dgemm(COL, T, T, 3, 0, 2, NAN, NULL, 0, NULL, 0,
                                   NAN, NULL, 0) == 0);
    double scaled = 3.0;
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 1, 1, 80, -0.0, NULL, 0, NULL, 0,
                                   2, &scaled, 1) == 0);
    REQUIRE(scaled == 6.0);
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 3, -0.0, NULL, 0, NULL, 0,
                                   -0.0, c, 3) == 0);
    REQUIRE(f64_bits(c[0]) == 0 && f64_bits(c[1]) == 0 && f64_bits(c[3]) == 0 && f64_bits(c[4]) == 0);
    REQUIRE(f64_bits(c[2]) == f64_bits(poison()) && f64_bits(c[5]) == f64_bits(poison()));
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 0, NAN, NULL, 0, NULL, 0,
                                   -1, c, 3) == 0);
    REQUIRE(f64_bits(c[0]) == f64_bits(-0.0) && f64_bits(c[4]) == f64_bits(-0.0));
    c[0] = poison();
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 0.0, c, 3, c, 3,
                                   1, c, 3) == 0);
    REQUIRE(f64_bits(c[0]) == f64_bits(poison()));
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 0.0, NULL, 0, NULL, 0,
                                   0, c, 1) == -1);
    REQUIRE(f64_bits(c[0]) == f64_bits(poison()));
}

static void test_nonfinite(void) {
    enum { D = 17, K = 2 };
    double a[D * K], b[K * D], c[D * D];
    for (int i = 0; i < D * K; ++i) a[i] = b[i] = 1.0;
    a[0] = NAN;
    a[2] = INFINITY;
    b[0] = 0.0;
    b[2] = -1.0;
    for (int i = 0; i < D * D; ++i) c[i] = poison();
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, D, D, K, 1.0, a, K, b, D,
                                   -0.0, c, D) == 0);
    REQUIRE(isnan(c[0]) && isnan(c[D]));
    REQUIRE(isinf(c[D + 1]) && !signbit(c[D + 1]));
    REQUIRE(isinf(c[D + 2]) && signbit(c[D + 2]));
    REQUIRE(c[2 * D] == 1.0);
    c[2 * D] = INFINITY;
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, D, D, K, 1.0, a, K, b, D,
                                   -1.0, c, D) == 0);
    REQUIRE(isinf(c[2 * D]) && signbit(c[2 * D]));
    REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, D, D, K, NAN, a, K, b, D,
                                   0, c, D) == 0);
    REQUIRE(isnan(c[2 * D]));
}

static void test_fork_rejection(void) {
    const pid_t child = fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        const double a = 2.0;
        double c = 19.0;
        int svl = -1, sme = -1, neon = -1;
        const int available = ozaki_cpu_sme_neon_available();
        const int config = ozaki_cpu_sme_neon_get_config(&svl, &sme, &neon);
        const int rc = ozaki_cpu_sme_neon_dgemm(ROW, N, N, 1, 1, 1, 1, &a, 1,
                                               &a, 1, 0, &c, 1);
        _exit(available == 0 && config == 0 && svl == 0 && sme == 0 && neon == 0 &&
              rc == -1 && c == 19.0 ? 0 : 1);
    }
    int status = 0;
    REQUIRE(waitpid(child, &status, 0) == child);
    REQUIRE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static atomic_bool start_callers = false;

static void *concurrent_call(void *opaque) {
    const int id = *(int *)opaque;
    enum { M = 66, P = 130, Q = 68 };
    double *a = test_calloc(M * P, sizeof(*a));
    double *b = test_calloc(P * Q, sizeof(*b));
    double *c = matrix(layout(ROW, N, M, Q, 0), 0);
    for (int i = 0; i < M * P; ++i) a[i] = id + 1;
    for (int i = 0; i < P * Q; ++i) b[i] = (i % Q) + 1;
    while (!atomic_load_explicit(&start_callers, memory_order_acquire)) sched_yield();
    for (int repeat = 0; repeat < 3; ++repeat) {
        REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, M, Q, P, -1, a, P, b, Q,
                                       0, c, Q) == 0);
        for (int i = 0; i < M * Q; ++i) REQUIRE(c[i] == -P * (id + 1) * ((i % Q) + 1));
    }
    free(c);
    free(b);
    free(a);
    return NULL;
}

static void test_concurrent(void) {
    int ids[] = {1, 2, 3, 4};
    pthread_t callers[COUNT_OF(ids)];
    for (size_t i = 0; i < COUNT_OF(callers); ++i)
        REQUIRE(pthread_create(&callers[i], NULL, concurrent_call, &ids[i]) == 0);
    atomic_store_explicit(&start_callers, true, memory_order_release);
    test_fork_rejection();
    for (size_t i = 0; i < COUNT_OF(callers); ++i) REQUIRE(pthread_join(callers[i], NULL) == 0);
}

#if defined(__APPLE__) && defined(__aarch64__)
static void check_tile(const double *c, int width, int ld, double value) {
    for (int i = 0; i < width; ++i) {
        for (int j = 0; j < ld; ++j) {
            const double expected = j < width ? value : poison();
            REQUIRE(f64_bits(c[i * ld + j]) == f64_bits(expected));
        }
    }
}

static void test_macro_abi(void) {
    enum { K = 3, GROUPS = 2, W = 32, LD = 36 };
    double a[GROUPS * K * 16], b[GROUPS * K * 16], c[W * LD];
    for (int i = 0; i < GROUPS * K * 16; ++i) a[i] = b[i] = 1.0;
    for (int i = 0; i < W * LD; ++i) c[i] = poison();
    REQUIRE(ozaki_sme_f64_test_macro_abi(0, NULL, NULL, c, GROUPS, GROUPS, LD, 1) == 0);
    check_tile(c, W, LD, poison());
    REQUIRE(ozaki_sme_f64_test_macro_abi(K, a, b, c, GROUPS, GROUPS, LD, 0) == 0);
    check_tile(c, W, LD, K);
    REQUIRE(ozaki_sme_f64_test_macro_abi(K, a, b, c, GROUPS, GROUPS, LD, 1) == 0);
    check_tile(c, W, LD, 2 * K);

    /* Direct stores preserve dormant ZA and D8-D15 across lazy save. */
    typedef int (*store)(size_t, const double *, const double *, double *,
                         size_t, size_t, size_t, int, double, double);
    const store stores[] = {ozaki_sme_f64_test_colmajor_abi, ozaki_sme_f64_test_rowmajor_abi};
    for (size_t mode = 0; mode < COUNT_OF(stores); ++mode) {
        if (mode) {
            for (int i = 0; i < W; ++i)
                for (int j = 0; j < W; ++j) c[i * LD + j] = 2 * K;
        }
        const store run = stores[mode];
        REQUIRE(run(K, a, b, c, GROUPS, GROUPS, LD, 2, -0.5, -2.0) == 0);
        check_tile(c, W, LD, -4.5 * K);
        REQUIRE(run(0, NULL, NULL, c, GROUPS, GROUPS, LD, 1, 1, 1) == 0);
        check_tile(c, W, LD, -4.5 * K);
        if (!mode) {
            REQUIRE(run(K, NULL, b, c, 0, GROUPS, LD, 0, 1, 0) == 0);
            check_tile(c, W, LD, -4.5 * K);
            REQUIRE(run(K, a, NULL, c, GROUPS, 0, LD, 0, 1, 0) == 0);
            check_tile(c, W, LD, -4.5 * K);
        }
        REQUIRE(run(0, NULL, NULL, c, GROUPS, GROUPS, LD, 0, 1, 0) == 0);
        check_tile(c, W, LD, 0.0);
    }
    /* Pure-register FMOPA contention probe ABI (both active and no-op iters==0). */
    REQUIRE(ozaki_sme_f64_test_probe_spin_abi(0) == 0);
    REQUIRE(ozaki_sme_f64_test_probe_spin_abi(8) == 0);
}

static void test_neon_asm_microkernels(void) {
    /* Hand-tuned .S NEON microkernels (5x8, 6x8, 4x8) must pass on ALL Apple arm64
     * hosts (including M2 without SME) with bit-exact FMA parity & ABI preservation. */
    const size_t k_cases[4] = {0, 1, 2, 19};
    const size_t ld = 12;
    for (size_t ki = 0; ki < COUNT_OF(k_cases); ++ki) {
        const size_t kc = k_cases[ki];
        double a[32 * 16];
        double b[32 * 16];
        for (size_t p = 0; p < kc; ++p) {
            for (size_t r = 0; r < 16; ++r) a[p * 16 + r] = sample((int)r, (int)p, 11);
            for (size_t c = 0; c < 16; ++c) b[p * 16 + c] = sample((int)p, (int)c, 13);
        }
        const struct {
            int mr;
            int (*fn)(size_t, const double *, const double *, double *, size_t, int);
        } kernels[] = {
            {5, ozaki_neon_f64_test_5x8_abi},
            {6, ozaki_neon_f64_test_6x8_abi},
            {4, ozaki_neon_f64_test_4x8_abi},
        };
        for (size_t mi = 0; mi < COUNT_OF(kernels); ++mi) {
            const int mr = kernels[mi].mr;
            double acc[8 * 12], ref[8 * 12];
            for (size_t i = 0; i < 8 * ld; ++i) acc[i] = ref[i] = poison();
            for (int cont = 0; cont <= 1; ++cont) {
                for (int r = 0; r < mr; ++r) {
                    for (int c = 0; c < 8; ++c) {
                        double v = cont ? ref[(size_t)r * ld + (size_t)c] : 0.0;
                        for (size_t p = 0; p < kc; ++p) {
                            v = fma(a[p * 16 + (size_t)r], b[p * 16 + (size_t)c], v);
                        }
                        ref[(size_t)r * ld + (size_t)c] = v;
                    }
                }
                REQUIRE(kernels[mi].fn(kc, a, b, acc, ld, cont) == 0);
                REQUIRE(memcmp(acc, ref, sizeof(acc)) == 0);
            }
        }
    }
}

/* Packed FP32 panels store kc rows of 32 entries per group. */
static float *pack(size_t groups, size_t kc, int salt, bool left) {
    float *out = test_calloc(groups * (kc ? kc : 1) * 32, sizeof(*out));
    for (size_t g = 0; g < groups; ++g) {
        for (size_t p = 0; p < kc; ++p) {
            for (int i = 0; i < 32; ++i) {
                const int j = (int)g * 32 + i;
                out[(g * kc + p) * 32 + i] = left ? sample_f32(j, p, salt) : sample_f32(p, j, salt);
            }
        }
    }
    return out;
}

static float dot(const float *a, const float *b, size_t kc, int i, int j, float sum) {
    const size_t ai = (i / 32) * kc * 32 + i % 32;
    const size_t bj = (j / 32) * kc * 32 + j % 32;
    for (size_t p = 0; p < kc; ++p) sum = fmaf(a[ai + p * 32], b[bj + p * 32], sum);
    return sum;
}

static void test_neon_f32_asm_microkernels(void) {
    const size_t k_cases[] = {0, 1, 2, 3, 4, 5, 17, 64, 129};
    const struct {
        int mr, nr;
        int (*fn)(size_t, const float *, const float *, float *, size_t, int);
    } kernels[] = {
        {5, 16, ozaki_neon_f32_test_5x16_abi},
        {4, 16, ozaki_neon_f32_test_4x16_abi},
        {8,  8, ozaki_neon_f32_test_8x8_abi},
    };
    float *a = pack(1, 130, 19, true), *b = pack(1, 130, 29, false);
    float acc[16 * 128], ref[16 * 128];
    for (size_t ki = 0; ki < COUNT_OF(k_cases); ++ki) {
        const size_t kc = k_cases[ki];
        for (int cont = 0; cont <= 1; ++cont) {
            for (size_t t = 0; t < COUNT_OF(kernels); ++t) {
                for (size_t i = 0; i < COUNT_OF(acc); ++i) acc[i] = ref[i] = poison_f32();
                for (int i = 0; i < kernels[t].mr; ++i) {
                    for (int j = 0; j < kernels[t].nr; ++j) {
                        const float init = cont ? sample_f32(i, j, 43) : 0.0f;
                        acc[i * 128 + j] = init;
                        ref[i * 128 + j] = dot(a, b, kc, i, j, init);
                    }
                }
                REQUIRE(kernels[t].fn(kc, a, b, acc, 128, cont) == 0);
                REQUIRE(memcmp(acc, ref, sizeof(acc)) == 0);
            }
        }
    }
    free(b); free(a);
}

static void test_sme_f32_macro_abi(void) {
    const size_t k_cases[] = {0, 1, 2, 3, 17, 64};
    float *pa = pack(2, 64, 53, true), *pb = pack(4, 64, 61, false);
    float acc[64 * 128], ref[64 * 128];
    for (size_t i = 0; i < COUNT_OF(acc); ++i) acc[i] = ref[i] = poison_f32();
    /* Zero-trip ABI probes (a_groups=0, b_groups=0, kc=0). */
    REQUIRE(ozaki_sme_f32_test_macro_abi(4, pa, pb, acc, 0, 1, 128, 0) == 0);
    REQUIRE(ozaki_sme_f32_test_macro_abi(4, pa, pb, acc, 1, 0, 128, 0) == 0);
    REQUIRE(ozaki_sme_f32_test_macro_abi(0, pa, pb, acc, 1, 1, 128, 1) == 0);
    REQUIRE(ozaki_sme_f32_test_colmajor_abi(0, pa, pb, acc, 1, 1, 64, 1, 1.0f, 1.0f) == 0);
    REQUIRE(ozaki_sme_f32_test_rowmajor_abi(0, pa, pb, acc, 1, 1, 128, 1, 1.0f, 1.0f) == 0);
    REQUIRE(memcmp(acc, ref, sizeof(acc)) == 0);
    free(pb); free(pa);
    const float betas[] = {0.0f, 1.0f, -0.5f};
    const float alpha = 0.75f;
    for (size_t ki = 0; ki < COUNT_OF(k_cases); ++ki) {
        const size_t kc = k_cases[ki];
        float *a = pack(2, kc, 71, true), *b = pack(4, kc, 79, false);
        for (int cont = 0; cont <= 1; ++cont) {
            for (int i = 0; i < 64; ++i) {
                for (int j = 0; j < 128; ++j) {
                    const float init = cont ? sample_f32(i, j, 83) : 0.0f;
                    acc[i * 128 + j] = init;
                    ref[i * 128 + j] = dot(a, b, kc, i, j, init);
                }
            }
            REQUIRE(ozaki_sme_f32_test_macro_abi(kc, a, b, acc, 2, 4, 128, cont) == 0);
            REQUIRE(memcmp(acc, ref, sizeof(acc)) == 0);
        }
        for (size_t bm = 0; bm < COUNT_OF(betas); ++bm) {
            for (int order = ROW; order <= COL; ++order) {
                const view cv = layout(order, N, 64, 128, 0);
                for (int i = 0; i < 64; ++i) {
                    for (int j = 0; j < 128; ++j) {
                        const float c0 = bm ? sample_f32(i, j, cv.row ? 89 : 97) : poison_f32();
                        const float sum = dot(a, b, kc, i, j, 0.0f);
                        acc[at(cv, i, j)] = c0;
                        ref[at(cv, i, j)] = bm ? alpha * sum + betas[bm] * c0 : alpha * sum;
                    }
                }
                const int rc = cv.row
                    ? ozaki_sme_f32_test_rowmajor_abi(kc, a, b, acc, 2, 4, cv.ld, bm, alpha, betas[bm])
                    : ozaki_sme_f32_test_colmajor_abi(kc, a, b, acc, 2, 4, cv.ld, bm, alpha, betas[bm]);
                REQUIRE(rc == 0);
                REQUIRE(memcmp(acc, ref, sizeof(acc)) == 0);
            }
        }
        free(b); free(a);
    }
}
#endif

static void test_timing_overlap_validators(void) {
    uint64_t s[8] = {[1] = 100}, e[8] = {[1] = 200};
    const uint64_t pair = (1ULL << 1) | (1ULL << 2);
    /* A round needs at least 70% of the longer interval. */
    s[2] = 100; e[2] = 200;
    REQUIRE(ozaki_sme_probe_round_overlap_ok(s, e, pair, 8));
    s[2] = 130;
    REQUIRE(ozaki_sme_probe_round_overlap_ok(s, e, pair, 8));
    s[2] = 131;
    REQUIRE(!ozaki_sme_probe_round_overlap_ok(s, e, pair, 8));
    s[2] = 200; e[2] = 300;
    REQUIRE(!ozaki_sme_probe_round_overlap_ok(s, e, pair, 8));
    /* Cross-tier uses the shorter interval. Overlaps are 15/15 and 10/20. */
    s[0] = 110; e[0] = 125;
    s[3] = 100; e[3] = 160;
    REQUIRE(ozaki_sme_probe_cross_tier_overlap_ok(s, e, 0, 3));
    s[0] = 150; e[0] = 170;
    REQUIRE(!ozaki_sme_probe_cross_tier_overlap_ok(s, e, 0, 3));
}

static void check_sgemm(gemm_case q, bool panel, int seed, bool sme_available) {
    const int m = q.m, n = q.n, k = q.k;
    const float alpha = (float)q.alpha, beta = (float)q.beta;
    const view av = layout(q.order, q.ta, m, k, 3), bv = layout(q.order, q.tb, k, n, 5);
    const view cv = layout(q.order, N, m, n, 7);
    const salts data = panel ? panel_inputs(seed) : layout_inputs;
    float *a = matrix_f32(av, data.a), *b = matrix_f32(bv, data.b);
    const int salt = beta == 0 ? 0 : data.c;
    float *c = matrix_f32(cv, salt);
    float *expected = matrix_f32(cv, 0);
    for (int i = 0; i < m; ++i) {
        if (panel && !boundary(i, m)) continue;
        for (int j = 0; j < n; ++j) {
            if (panel && !boundary(j, n)) continue;
            float acc = 0.0f;
            for (int p = 0; p < k; ++p) acc = fmaf(a[at(av, i, p)], b[at(bv, p, j)], acc);
            const size_t ij = at(cv, i, j);
            expected[ij] = beta == 0 ? alpha * acc : alpha * acc + beta * c[ij];
        }
    }
    const int rc = panel
        ? ozaki_cpu_sme_neon_sgemm_ex(q.order, q.ta, q.tb, m, n, k, alpha, a, av.ld, b, bv.ld,
                                      beta, c, cv.ld, OZAKI_SME_EXEC_DEFAULT)
        : ozaki_cpu_sme_neon_sgemm(q.order, q.ta, q.tb, m, n, k, alpha, a, av.ld, b, bv.ld,
                                    beta, c, cv.ld);
    REQUIRE(rc == 0);
    compare(q, cv, c, expected, sizeof(*c), panel, "SGEMM FMA");
    const ozaki_sme_exec_mode_t modes[] = {OZAKI_SME_EXEC_NEON, OZAKI_SME_EXEC_SME3};
    for (size_t i = 0; i < COUNT_OF(modes); ++i) {
        if (!sme_available && modes[i] == OZAKI_SME_EXEC_SME3) continue;
        float *other = matrix_f32(cv, salt);
        REQUIRE(ozaki_cpu_sme_neon_sgemm_ex(q.order, q.ta, q.tb, m, n, k, alpha, a, av.ld,
                                            b, bv.ld, beta, other, cv.ld, modes[i]) == 0);
        compare(q, cv, other, c, sizeof(*c), false, modes[i] == OZAKI_SME_EXEC_SME3 ? "SME3" : "NEON");
        free(other);
    }
    if (!panel) {
        /* Check FP64 double-accumulation relative error < 1e-5 at stepped points. */
        for (int i = 0; i < m; i += 7) {
            for (int j = 0; j < n; j += 11) {
                double ref_d = 0.0, abs_d = 0.0;
                for (int p = 0; p < k; ++p) {
                    const double prod = (double)a[at(av, i, p)] *
                                        (double)b[at(bv, p, j)];
                    ref_d += prod;
                    abs_d += fabs(prod);
                }
                ref_d *= (double)alpha;
                abs_d *= fabs((double)alpha);
                if (beta != 0.0f) {
                    const double bc = (double)beta * (double)sample_f32(i, j, data.c);
                    ref_d += bc;
                    abs_d += fabs(bc);
                }
                const double err = fabs((double)c[at(cv, i, j)] - ref_d);
                REQUIRE(abs_d == 0.0 ? err == 0.0 : err / abs_d < 1e-5);
            }
        }
    }
    free(expected); free(c); free(b); free(a);
}

#ifdef __APPLE__
static void unexpected_child_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt; (void)ctx;
    _exit(2);
}
#endif

static void test_sgemm_suite(bool sme_available) {
    for (int order = ROW; order <= COL; ++order) {
        for (int ta = N; ta <= T; ++ta) {
            for (int tb = N; tb <= T; ++tb) {
                const gemm_case cases[] = {
                    {order, ta, tb, 1, 1, 1, 1.0f, 0.0f},
                    {order, ta, tb, 5, 19, 17, 1.0f, -0.0f},
                    {order, ta, tb, 32, 32, 64, -1.0f, 1.0f},
                    {order, ta, tb, 65, 129, 515, 0.3f, -0.6f},
                };
                for (size_t i = 0; i < COUNT_OF(cases); ++i) check_sgemm(cases[i], false, 0, sme_available);
            }
        }
    }
    const gemm_case panels[] = {
        {COL, N, N, 1057, 321, 320, -1.0f, 1.0f},
        {COL, N, N, 1057, 321, 640, -1.0f, 1.0f},
        {COL, N, N, 1088, 256, 256, -1.0f, 1.0f},
        {COL, N, T, 1088, 192, 128, -1.0f, 1.0f},
        {COL, N, N, 64, 2304, 128, -1.0f, 1.0f},
        {ROW, N, T, 96, 2319, 80, 0.75f, -0.5f},
    };
    for (size_t i = 0; i < COUNT_OF(panels); ++i) check_sgemm(panels[i], true, (int)i, sme_available);
}

static void test_sgemm_guards(bool sme_available) {
    float buf[16];
    for (int i = 0; i < 16; ++i) buf[i] = (float)(i + 1);
    REQUIRE(ozaki_cpu_sme_neon_sgemm(999, N, N, 2, 2, 2, 1.0f, buf, 2, buf + 4, 2, 0.0f, buf + 8, 2) == -1);
    REQUIRE(ozaki_cpu_sme_neon_sgemm(ROW, N, N, -1, 2, 2, 1.0f, buf, 2, buf + 4, 2, 0.0f, buf + 8, 2) == -1);
    REQUIRE(ozaki_cpu_sme_neon_sgemm(ROW, N, N, 2, 2, 2, 1.0f, buf, 2, buf + 4, 2, 0.0f, buf, 2) == -1);
    REQUIRE(ozaki_cpu_sme_neon_sgemm(ROW, N, N, 0, 2, 2, 1.0f, NULL, 0, NULL, 0, 0.0f, NULL, 0) == 0);
    if (!sme_available) {
        REQUIRE(ozaki_cpu_sme_neon_sgemm_ex(ROW, N, N, 2, 2, 2, 1.0f, buf, 2, buf + 4, 2,
                                          0.0f, buf + 8, 2, OZAKI_SME_EXEC_SME3) == -1);
    }
    for (int i = 0; i < 16; ++i) REQUIRE(buf[i] == i + 1);
    float c2[4] = {2.0f, 3.0f, 4.0f, 5.0f};
    REQUIRE(ozaki_cpu_sme_neon_sgemm(ROW, N, N, 2, 2, 0, 1.0f, NULL, 0, NULL, 0, 3.0f, c2, 2) == 0);
    REQUIRE(c2[0] == 6.0f && c2[1] == 9.0f && c2[2] == 12.0f && c2[3] == 15.0f);
    REQUIRE(ozaki_cpu_sme_neon_sgemm(ROW, N, N, 2, 2, 4, 0.0f, NULL, 0, NULL, 0, 0.0f, c2, 2) == 0);
    for (int i = 0; i < 4; ++i) REQUIRE(bits_f32(c2[i]) == 0);
}

static void test_sgemm_fork(void) {
    /* Fork safety: child must succeed cleanly without touching parent pool or GCD deadlock. */
    const pid_t pid = fork();
    REQUIRE(pid >= 0);
    if (pid == 0) {
#ifdef __APPLE__
        if (ozaki_cpu_in_owner_process() ||
            ozaki_cpu_run_pthread_team(2, unexpected_child_worker, NULL) != -1) _exit(3);
        const pthread_t caller = pthread_self();
        __block size_t next = 0;
        ozaki_cpu_dispatch_owned(11, ^(size_t i) {
            if (!pthread_equal(caller, pthread_self()) || next++ != i) _exit(4);
        });
        if (next != 11) _exit(5);
#endif
        float fa[16], fb[16], fc[16];
        for (int i = 0; i < 16; ++i) {
            fa[i] = (float)(i + 1) * 0.25f;
            fb[i] = (float)(16 - i) * 0.5f;
            fc[i] = 0.0f;
        }
        const int rc = ozaki_cpu_sme_neon_sgemm(ROW, N, N, 4, 4, 4, 1.0f, fa, 4, fb, 4, 0.0f, fc, 4);
        if (rc != 0) _exit(1);
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                float ref = 0.0f;
                for (int p = 0; p < 4; ++p) ref = fmaf(fa[i * 4 + p], fb[p * 4 + j], ref);
                if (bits_f32(fc[i * 4 + j]) != bits_f32(ref)) _exit(1);
            }
        }
        _exit(0);
    }
    int status = 0;
    REQUIRE(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

int main(void) {
    alarm(120);
    test_timing_overlap_validators();
#if defined(__APPLE__) && defined(__aarch64__)
    test_neon_asm_microkernels();
    test_neon_f32_asm_microkernels();
#endif
    int svl = -1, sme = -1, neon = -1;
    const int available = ozaki_cpu_sme_neon_available();
    REQUIRE(ozaki_cpu_sme_neon_get_config(&svl, &sme, &neon) == available);
    REQUIRE(ozaki_cpu_sme_neon_get_config(NULL, NULL, NULL) == available);
    test_sgemm_suite(available != 0);
    test_sgemm_guards(available != 0);
    test_sgemm_fork();
    if (!available) {
        REQUIRE(svl != 64 && sme == 0 && neon == 0);
        const double a = 2.0;
        double c = poison();
        REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 1, 1, 1, 1, &a, 1, &a, 1,
                                       0, &c, 1) == -1);
        REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 0, 3, 2, NAN, NULL, 0, NULL, 0,
                                       NAN, NULL, 0) == -1);
        REQUIRE(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 1, 1, 80, -0.0, NULL, 0, NULL, 0,
                                       -0.0, &c, 1) == -1);
        REQUIRE(f64_bits(c) == f64_bits(poison()));
        test_fork_rejection();
        puts("SME DGEMM unavailable-path + FP32 SGEMM NEON checks passed (FP64 SME with 64-byte SVL unavailable)");
        return 0;
    }

    REQUIRE(svl == 64 && sme >= 0 && neon >= 0 && sme + neon > 0 && sme + neon <= 64);
    test_concurrent();
    test_fork_rejection();
    test_layouts();
    test_panels();
    test_validation();
    test_overlap();
    test_inactive();
    test_nonfinite();
#if defined(__APPLE__) && defined(__aarch64__)
    test_macro_abi();
    test_sme_f32_macro_abi();
#endif
    REQUIRE(ozaki_cpu_sme_neon_get_config(NULL, &sme, &neon) == 1);
    printf("SME DGEMM + FP32 SGEMM checks passed (SVL %d bytes, %d SME + %d NEON workers, scheduler=%s)\n",
           svl, sme, neon, ozaki_sme_neon_scheduler_name());
    return 0;
}
