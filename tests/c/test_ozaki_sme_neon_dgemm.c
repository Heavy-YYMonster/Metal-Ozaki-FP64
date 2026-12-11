#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif

#include "ozaki_cpu_blas.h"
#include "../../csrc/sme/ozaki_sme_internal.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef OZAKI_HAVE_MPFR
#include <mpfr.h>
#endif

#define ROW OZAKI_CPU_ROW_MAJOR
#define COL OZAKI_CPU_COL_MAJOR
#define N OZAKI_CPU_NO_TRANS
#define T OZAKI_CPU_TRANS
#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "SME DGEMM check failed at line %d: %s\n", __LINE__, #condition); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static uint64_t bits(double value)
{
    uint64_t u;
    memcpy(&u, &value, sizeof(u));
    return u;
}

static double poison(void)
{
    const uint64_t u = UINT64_C(0x7ff80000000dabac);
    double value;
    memcpy(&value, &u, sizeof(value));
    return value;
}

static size_t offset(bool row_major, int stride, int i, int j)
{
    return row_major ? (size_t)i * stride + j : (size_t)j * stride + i;
}

static double sample(int i, int j, int salt)
{
    const int numerator = (i * 31 + j * 67 + salt * 101) % 127 - 63;
    return ldexp((double)numerator / 71.0, (i * 3 + j + salt) % 7 - 3);
}

static double *buffer(size_t count)
{
    double *data = malloc(count * sizeof(*data));
    CHECK(data != NULL);
    for (size_t i = 0; i < count; ++i) data[i] = poison();
    return data;
}

static void layout_case(int order, int ta, int tb, int m, int n, int k,
                        double alpha, double beta)
{
    const bool row_c = order == ROW;
    const bool row_a = row_c == (ta == N);
    const bool row_b = row_c == (tb == N);
    const int lda = (row_a ? k : m) + 3;
    const int ldb = (row_b ? n : k) + 5;
    const int ldc = (row_c ? n : m) + 7;
    const size_t ca = (size_t)(row_a ? m : k) * lda;
    const size_t cb = (size_t)(row_b ? k : n) * ldb;
    const size_t cc = (size_t)(row_c ? m : n) * ldc;
    double *a = buffer(ca);
    double *b = buffer(cb);
    double *c = buffer(cc);
    double *expected = buffer(cc);
    for (int i = 0; i < m; ++i) {
        for (int p = 0; p < k; ++p) a[offset(row_a, lda, i, p)] = sample(i, p, 1);
    }
    for (int p = 0; p < k; ++p) {
        for (int j = 0; j < n; ++j) b[offset(row_b, ldb, p, j)] = sample(p, j, 3);
    }
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            const size_t ij = offset(row_c, ldc, i, j);
            if (beta != 0.0) c[ij] = sample(i, j, 7);
            double acc = 0.0;
            for (int p = 0; p < k; ++p) {
                acc = fma(a[offset(row_a, lda, i, p)], b[offset(row_b, ldb, p, j)], acc);
            }
            expected[ij] = beta == 0.0 ? alpha * acc : alpha * acc + beta * c[ij];
        }
    }
    CHECK(ozaki_cpu_sme_neon_dgemm(order, ta, tb, m, n, k, alpha, a, lda, b, ldb,
                                   beta, c, ldc) == 0);
    CHECK(memcmp(c, expected, cc * sizeof(*c)) == 0);

#ifdef OZAKI_HAVE_MPFR
    /* Check a separately accumulated high-precision oracle at stepped output points. */
    mpfr_t lhs, rhs, sum, abs_sum, term;
    mpfr_inits2(512, lhs, rhs, sum, abs_sum, term, (mpfr_ptr)0);
    for (int i = 0; i < m; i += 9) {
        for (int j = 0; j < n; j += 11) {
            mpfr_set_zero(sum, 1);
            mpfr_set_zero(abs_sum, 1);
            for (int p = 0; p < k; ++p) {
                mpfr_set_d(lhs, a[offset(row_a, lda, i, p)], MPFR_RNDN);
                mpfr_set_d(rhs, b[offset(row_b, ldb, p, j)], MPFR_RNDN);
                mpfr_mul(term, lhs, rhs, MPFR_RNDN);
                mpfr_add(sum, sum, term, MPFR_RNDN);
                mpfr_abs(term, term, MPFR_RNDN);
                mpfr_add(abs_sum, abs_sum, term, MPFR_RNDN);
            }
            mpfr_mul_d(sum, sum, alpha, MPFR_RNDN);
            if (beta != 0.0) {
                mpfr_set_d(term, sample(i, j, 7), MPFR_RNDN);
                mpfr_mul_d(term, term, beta, MPFR_RNDN);
                mpfr_add(sum, sum, term, MPFR_RNDN);
            }
            const double ref = mpfr_get_d(sum, MPFR_RNDN);
            const double scale = mpfr_get_d(abs_sum, MPFR_RNDU);
            const double error = fabs(c[offset(row_c, ldc, i, j)] - ref);
            CHECK(scale == 0.0 ? error == 0.0 : error / scale < 16 * DBL_EPSILON);
        }
    }
    mpfr_clears(lhs, rhs, sum, abs_sum, term, (mpfr_ptr)0);
#endif
    free(expected);
    free(c);
    free(b);
    free(a);
}

static void test_layouts(void)
{
    for (int order = ROW; order <= COL; ++order) {
        for (int ta = N; ta <= T; ++ta) {
            for (int tb = N; tb <= T; ++tb) {
                layout_case(order, ta, tb, 5, 19, 17, 1.0, -0.0);
                layout_case(order, ta, tb, 16, 16, 128, -1.0, 1.0);
                layout_case(order, ta, tb, 65, 67, 515, 0.3, -0.6);
                if (order == COL) {
                    /* Full SME output tiles followed by odd row/column edges. */
                    layout_case(order, ta, tb, 65, 129, 64, -0.75, -0.0);
                    layout_case(order, ta, tb, 65, 129, 64, -1.0, 1.0);
                    layout_case(order, ta, tb, 65, 129, 64, 0.3, -0.6);
                }
            }
        }
    }
}

static void test_validation(void)
{
    const double b[4] = {1.0, 0.0, 0.0, 1.0};
    double a[4] = {1.0, 2.0, 3.0, 4.0};
    const double initial[4] = {1.0, 2.0, 3.0, 4.0};
    double c[4];
    memcpy(c, initial, sizeof(c));
    CHECK(ozaki_cpu_sme_neon_dgemm(-1, N, N, 2, 2, 2, 1, a, 2, b, 2, 0, c, 2) == -1);
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, -1, N, 2, 2, 2, 1, a, 2, b, 2, 0, c, 2) == -1);
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, -2, 2, 2, 1, a, 2, b, 2, 0, c, 2) == -1);
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, -1, 1, a, 2, b, 2, 0, c, 2) == -1);
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 1, a, 1, b, 2, 0, c, 2) == -1);
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 1, a, 2, b, 1, 0, c, 2) == -1);
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 1, a, 2, b, 2, 0, c, 1) == -1);
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 1, NULL, 2, b, 2, 0, c, 2) == -1);
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 1, a, 2, NULL, 2, 0, c, 2) == -1);
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 1, a, 2, b, 2, 0, NULL, 2) == -1);
    const uintptr_t near_end = UINTPTR_MAX & ~(uintptr_t)(_Alignof(double) - 1);
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 1, (void *)near_end, 2,
                                   b, 2, 0, c, 2) == -1);
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, INT_MAX, INT_MAX, 1, 1, a, 1,
                                   b, INT_MAX, 0, c, INT_MAX) == -1);
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 1, a, 2, b, 2, 0, a, 2) == -1);
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 1, b, 2, a, 2, 0, a, 2) == -1);
    CHECK(memcmp(a, initial, sizeof(a)) == 0 && memcmp(c, initial, sizeof(c)) == 0);
}

static void test_overlap(void)
{
    for (int order = ROW; order <= COL; ++order) {
        double a[24] = {1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0};
        /* Both inputs use the same active data. C takes two disjoint elements
         * out of the padding of each physical vector. */
        CHECK(ozaki_cpu_sme_neon_dgemm(order, N, N, 2, 2, 2, 1, a, 8, a, 8,
                                       0, a + 2, 8) == 0);
        CHECK(a[2] == 7.0 && a[3] == 10.0 && a[10] == 15.0 && a[11] == 22.0);
        CHECK(a[0] == 1.0 && a[1] == 2.0 && a[8] == 3.0 && a[9] == 4.0);
        double saved[24];
        memcpy(saved, a, sizeof(a));
        /* The spans intersect and only the second C vector overlaps input. */
        CHECK(ozaki_cpu_sme_neon_dgemm(order, N, N, 2, 2, 2, 1, a, 8, a, 8,
                                       0, a + 2, 6) == -1);
        CHECK(memcmp(a, saved, sizeof(a)) == 0);
        CHECK(ozaki_cpu_sme_neon_dgemm(order, N, N, 2, 2, 2, 1, a, 8, a, 8,
                                       0, a + 2, 9) == 0);
    }
}

static void test_inactive(void)
{
    double c[6] = {poison(), poison(), poison(), poison(), poison(), poison()};
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 0, 3, 2, NAN, NULL, 0, NULL, 0,
                                   NAN, NULL, 0) == 0);
    CHECK(ozaki_cpu_sme_neon_dgemm(COL, T, T, 3, 0, 2, NAN, NULL, 0, NULL, 0,
                                   NAN, NULL, 0) == 0);
    double scaled = 3.0;
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 1, 1, 80, -0.0, NULL, 0, NULL, 0,
                                   2, &scaled, 1) == 0);
    CHECK(scaled == 6.0);
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 3, -0.0, NULL, 0, NULL, 0,
                                   -0.0, c, 3) == 0);
    CHECK(bits(c[0]) == 0 && bits(c[1]) == 0 && bits(c[3]) == 0 && bits(c[4]) == 0);
    CHECK(bits(c[2]) == bits(poison()) && bits(c[5]) == bits(poison()));
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 0, NAN, NULL, 0, NULL, 0,
                                   -1, c, 3) == 0);
    CHECK(bits(c[0]) == bits(-0.0) && bits(c[4]) == bits(-0.0));
    c[0] = poison();
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 0.0, c, 3, c, 3,
                                   1, c, 3) == 0);
    CHECK(bits(c[0]) == bits(poison()));
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 2, 2, 2, 0.0, NULL, 0, NULL, 0,
                                   0, c, 1) == -1);
    CHECK(bits(c[0]) == bits(poison()));
}

static void test_nonfinite(void)
{
    enum { D = 17, K = 2 };
    double a[D * K], b[K * D], c[D * D];
    for (int i = 0; i < D * K; ++i) a[i] = b[i] = 1.0;
    a[0] = NAN;
    a[2] = INFINITY;
    b[0] = 0.0;
    b[2] = -1.0;
    for (int i = 0; i < D * D; ++i) c[i] = poison();
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, D, D, K, 1.0, a, K, b, D,
                                   -0.0, c, D) == 0);
    CHECK(isnan(c[0]) && isnan(c[D]));
    CHECK(isinf(c[D + 1]) && !signbit(c[D + 1]));
    CHECK(isinf(c[D + 2]) && signbit(c[D + 2]));
    CHECK(c[2 * D] == 1.0);
    c[2 * D] = INFINITY;
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, D, D, K, 1.0, a, K, b, D,
                                   -1.0, c, D) == 0);
    CHECK(isinf(c[2 * D]) && signbit(c[2 * D]));
    CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, D, D, K, NAN, a, K, b, D,
                                   0, c, D) == 0);
    CHECK(isnan(c[2 * D]));
}

static void test_fork_rejection(void)
{
    const pid_t child = fork();
    CHECK(child >= 0);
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
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static atomic_bool start_callers = false;

static void *concurrent_call(void *opaque)
{
    const int id = *(int *)opaque;
    enum { M = 66, P = 130, Q = 68 };
    double *a = buffer(M * P);
    double *b = buffer(P * Q);
    double *c = buffer(M * Q);
    for (int i = 0; i < M * P; ++i) a[i] = id + 1;
    for (int i = 0; i < P * Q; ++i) b[i] = (i % Q) + 1;
    while (!atomic_load_explicit(&start_callers, memory_order_acquire)) sched_yield();
    for (int repeat = 0; repeat < 3; ++repeat) {
        CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, M, Q, P, -1, a, P, b, Q,
                                       0, c, Q) == 0);
        for (int i = 0; i < M * Q; ++i) CHECK(c[i] == -P * (id + 1) * ((i % Q) + 1));
    }
    free(c);
    free(b);
    free(a);
    return NULL;
}

static void test_concurrent(void)
{
    pthread_t callers[4];
    int ids[] = {1, 2, 3, 4};
    for (int i = 0; i < 4; ++i) CHECK(pthread_create(&callers[i], NULL, concurrent_call, &ids[i]) == 0);
    atomic_store_explicit(&start_callers, true, memory_order_release);
    test_fork_rejection();
    for (int i = 0; i < 4; ++i) CHECK(pthread_join(callers[i], NULL) == 0);
}

#if defined(OZAKI_SME_ABI_TEST) && defined(__APPLE__) && defined(__aarch64__)
static void test_macro_abi(void)
{
    enum { K = 3, GROUPS = 2, W = 32, LD = 36 };
    double a[GROUPS * K * 16], b[GROUPS * K * 16], c[W * LD];
    for (int i = 0; i < GROUPS * K * 16; ++i) a[i] = b[i] = 1.0;
    for (int i = 0; i < W * LD; ++i) c[i] = poison();
    CHECK(ozaki_sme_f64_test_macro_abi(0, NULL, NULL, c, GROUPS, GROUPS, LD, 1) == 0);
    CHECK(bits(c[0]) == bits(poison()));
    CHECK(ozaki_sme_f64_test_macro_abi(K, a, b, c, GROUPS, GROUPS, LD, 0) == 0);
    CHECK(ozaki_sme_f64_test_macro_abi(K, a, b, c, GROUPS, GROUPS, LD, 1) == 0);
    for (int i = 0; i < W; ++i) {
        for (int j = 0; j < W; ++j) CHECK(c[i * LD + j] == 2 * K);
        for (int j = W; j < LD; ++j) CHECK(bits(c[i * LD + j]) == bits(poison()));
    }
    /* The direct entry must also preserve dormant ZA and D8-D15, while
     * forwarding its FP scale arguments across the lazy-save transition. */
    CHECK(ozaki_sme_f64_test_colmajor_abi(K, a, b, c, GROUPS, GROUPS, LD,
                                          2, -0.5, -2.0) == 0);
    for (int j = 0; j < W; ++j) {
        for (int i = 0; i < W; ++i) CHECK(c[j * LD + i] == -4.5 * K);
        for (int i = W; i < LD; ++i) CHECK(bits(c[j * LD + i]) == bits(poison()));
    }
    /* Zero-dim direct entry guards: no-op on kc=0/beta=1, a_groups=0, b_groups=0;
     * kc=0 with beta_mode=0 must zero output without kc underflow. */
    CHECK(ozaki_sme_f64_test_colmajor_abi(0, NULL, NULL, c, GROUPS, GROUPS, LD,
                                          1, 1.0, 1.0) == 0);
    CHECK(ozaki_sme_f64_test_colmajor_abi(K, NULL, b, c, 0, GROUPS, LD,
                                          0, 1.0, 0.0) == 0);
    CHECK(ozaki_sme_f64_test_colmajor_abi(K, a, NULL, c, GROUPS, 0, LD,
                                          0, 1.0, 0.0) == 0);
    for (int j = 0; j < W; ++j) {
        for (int i = 0; i < W; ++i) CHECK(c[j * LD + i] == -4.5 * K);
        for (int i = W; i < LD; ++i) CHECK(bits(c[j * LD + i]) == bits(poison()));
    }
    CHECK(ozaki_sme_f64_test_colmajor_abi(0, NULL, NULL, c, GROUPS, GROUPS, LD,
                                          0, 1.0, 0.0) == 0);
    for (int j = 0; j < W; ++j) {
        for (int i = 0; i < W; ++i) CHECK(bits(c[j * LD + i]) == bits(0.0));
        for (int i = W; i < LD; ++i) CHECK(bits(c[j * LD + i]) == bits(poison()));
    }
    /* Row-major direct entry ABI & zero-dim guards. */
    for (int i = 0; i < W; ++i) {
        for (int j = 0; j < W; ++j) c[i * LD + j] = 2.0 * K;
    }
    CHECK(ozaki_sme_f64_test_rowmajor_abi(K, a, b, c, GROUPS, GROUPS, LD,
                                          2, -0.5, -2.0) == 0);
    for (int i = 0; i < W; ++i) {
        for (int j = 0; j < W; ++j) CHECK(c[i * LD + j] == -4.5 * K);
        for (int j = W; j < LD; ++j) CHECK(bits(c[i * LD + j]) == bits(poison()));
    }
    CHECK(ozaki_sme_f64_test_rowmajor_abi(0, NULL, NULL, c, GROUPS, GROUPS, LD,
                                          1, 1.0, 1.0) == 0);
    CHECK(ozaki_sme_f64_test_rowmajor_abi(0, NULL, NULL, c, GROUPS, GROUPS, LD,
                                          0, 1.0, 0.0) == 0);
    for (int i = 0; i < W; ++i) {
        for (int j = 0; j < W; ++j) CHECK(bits(c[i * LD + j]) == bits(0.0));
        for (int j = W; j < LD; ++j) CHECK(bits(c[i * LD + j]) == bits(poison()));
    }
    /* Pure-register FMOPA contention probe ABI (both active and no-op iters==0). */
    CHECK(ozaki_sme_f64_test_probe_spin_abi(0) == 0);
    CHECK(ozaki_sme_f64_test_probe_spin_abi(8) == 0);
}

static void test_neon_asm_microkernels(void)
{
    /* Hand-tuned .S NEON microkernels (5x8, 6x8, 4x8) must pass on ALL Apple arm64
     * hosts (including M2 without SME) with bit-exact FMA parity & ABI preservation. */
    const size_t k_cases[4] = {0, 1, 2, 19};
    const size_t ld = 12;
    for (size_t ki = 0; ki < 4; ++ki) {
        const size_t kc = k_cases[ki];
        double a[32 * 16];
        double b[32 * 16];
        for (size_t p = 0; p < kc; ++p) {
            for (size_t r = 0; r < 16; ++r) a[p * 16 + r] = sample((int)r, (int)p, 11);
            for (size_t c = 0; c < 16; ++c) b[p * 16 + c] = sample((int)p, (int)c, 13);
        }
        const int mr_list[3] = {5, 6, 4};
        for (int mi = 0; mi < 3; ++mi) {
            const int mr = mr_list[mi];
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
                int abi_rc = -1;
                if (mr == 5) abi_rc = ozaki_neon_f64_test_5x8_abi(kc, a, b, acc, ld, cont);
                else if (mr == 6) abi_rc = ozaki_neon_f64_test_6x8_abi(kc, a, b, acc, ld, cont);
                else abi_rc = ozaki_neon_f64_test_4x8_abi(kc, a, b, acc, ld, cont);
                CHECK(abi_rc == 0);
                CHECK(memcmp(acc, ref, sizeof(acc)) == 0);
            }
        }
    }
}
#endif

static void test_timing_overlap_validators(void)
{
    uint64_t s[8] = {0}, e[8] = {0};
    /* 100% overlap: [100, 200] and [100, 200] */
    s[1] = 100; e[1] = 200;
    s[2] = 100; e[2] = 200;
    CHECK(ozaki_sme_probe_round_overlap_ok(s, e, (1ULL << 1) | (1ULL << 2), 8));
    /* 70% overlap exact boundary: [100, 200] and [130, 200] -> ov=70, max_dur=100 */
    s[2] = 130; e[2] = 200;
    CHECK(ozaki_sme_probe_round_overlap_ok(s, e, (1ULL << 1) | (1ULL << 2), 8));
    /* 69% overlap rejected */
    s[2] = 131; e[2] = 200;
    CHECK(!ozaki_sme_probe_round_overlap_ok(s, e, (1ULL << 1) | (1ULL << 2), 8));
    /* Serial disjoint rejected */
    s[2] = 200; e[2] = 300;
    CHECK(!ozaki_sme_probe_round_overlap_ok(s, e, (1ULL << 1) | (1ULL << 2), 8));
    /* Cross-tier overlap (4:1 speed ratio): w0=[110, 125] (15ns), w1=[100, 160] (60ns) -> 100% of min_dur */
    s[0] = 110; e[0] = 125;
    s[3] = 100; e[3] = 160;
    CHECK(ozaki_sme_probe_cross_tier_overlap_ok(s, e, 0, 3));
    /* Cross-tier < 70% rejected: w0=[150, 170] (20ns), w1=[100, 160] -> ov=10/20 = 50% */
    s[0] = 150; e[0] = 170;
    CHECK(!ozaki_sme_probe_cross_tier_overlap_ok(s, e, 0, 3));
}

static void test_exec_modes(void)
{
    enum { M = 97, N_DIM = 131, K = 73 };
    double *a = buffer(M * K);
    double *b = buffer(K * N_DIM);
    double *c_def = buffer(M * N_DIM);
    double *c_sme3 = buffer(M * N_DIM);
    double *c_neon = buffer(M * N_DIM);
    for (int i = 0; i < M * K; ++i) a[i] = sample(i / K, i % K, 21);
    for (int i = 0; i < K * N_DIM; ++i) b[i] = sample(i / N_DIM, i % N_DIM, 23);
    for (int i = 0; i < M * N_DIM; ++i) {
        c_def[i] = c_sme3[i] = c_neon[i] = sample(i / N_DIM, i % N_DIM, 29);
    }
    CHECK(ozaki_cpu_sme_neon_dgemm_ex(COL, N, T, M, N_DIM, K, -1.0, a, M, b, N_DIM,
                                      1.0, c_def, M, OZAKI_SME_EXEC_DEFAULT) == 0);
    CHECK(ozaki_cpu_sme_neon_dgemm_ex(COL, N, T, M, N_DIM, K, -1.0, a, M, b, N_DIM,
                                      1.0, c_sme3, M, OZAKI_SME_EXEC_SME3) == 0);
    CHECK(ozaki_cpu_sme_neon_dgemm_ex(COL, N, T, M, N_DIM, K, -1.0, a, M, b, N_DIM,
                                      1.0, c_neon, M, OZAKI_SME_EXEC_NEON) == 0);
    CHECK(memcmp(c_def, c_sme3, M * N_DIM * sizeof(double)) == 0);
    CHECK(memcmp(c_def, c_neon, M * N_DIM * sizeof(double)) == 0);
    free(c_neon); free(c_sme3); free(c_def); free(b); free(a);
}

static void test_row_outer_tall_skinny(void)
{
    /* Exercise COMPUTE_C_ROW_OUTER (tile_rows >= 32, 2 <= tile_cols <= 8):
     *   - k <= PANEL_K (both aligned SME direct-store and odd edge tiles)
     *   - k > PANEL_K  (multi-panel scratch->b accumulator reuse, e.g. k = 640) */
    const struct {
        int order, ta, tb, m, n, k;
        double alpha, beta;
    } cases[] = {
        {COL, N, N, 1024, 256, 256, -1.0, 1.0},
        {COL, N, N, 1057, 321, 320, -1.0, 1.0},
        {ROW, N, T, 1057, 321, 320, 0.5, -0.25},
        {COL, N, N, 1024, 384, 640, -1.0, 1.0},
        {COL, N, N, 1057, 321, 640, -1.0, 1.0},
        {ROW, T, N, 1057, 321, 640, 1.25, 0.0},
    };
    for (size_t idx = 0; idx < sizeof(cases) / sizeof(cases[0]); ++idx) {
        const int order = cases[idx].order;
        const int ta = cases[idx].ta;
        const int tb = cases[idx].tb;
        const int m = cases[idx].m;
        const int n = cases[idx].n;
        const int k = cases[idx].k;
        const double alpha = cases[idx].alpha;
        const double beta = cases[idx].beta;
        const bool row_c = order == ROW;
        const bool row_a = row_c == (ta == N);
        const bool row_b = row_c == (tb == N);
        const int lda = (row_a ? k : m) + 3;
        const int ldb = (row_b ? n : k) + 5;
        const int ldc = (row_c ? n : m) + 7;
        const size_t ca = (size_t)(row_a ? m : k) * lda;
        const size_t cb = (size_t)(row_b ? k : n) * ldb;
        const size_t cc = (size_t)(row_c ? m : n) * ldc;
        double *a = buffer(ca);
        double *b = buffer(cb);
        double *c_def = buffer(cc);
        double *c_sme3 = buffer(cc);
        double *c_neon = buffer(cc);
        double *c_init = buffer(cc);
        for (int i = 0; i < m; ++i) {
            for (int p = 0; p < k; ++p) a[offset(row_a, lda, i, p)] = sample(i, p, 11 + (int)idx);
        }
        for (int p = 0; p < k; ++p) {
            for (int j = 0; j < n; ++j) b[offset(row_b, ldb, p, j)] = sample(p, j, 17 + (int)idx);
        }
        if (beta != 0.0) {
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < n; ++j) {
                    const size_t ij = offset(row_c, ldc, i, j);
                    c_init[ij] = c_def[ij] = c_sme3[ij] = c_neon[ij] = sample(i, j, 23 + (int)idx);
                }
            }
        }
        CHECK(ozaki_cpu_sme_neon_dgemm_ex(order, ta, tb, m, n, k, alpha, a, lda, b, ldb,
                                          beta, c_def, ldc, OZAKI_SME_EXEC_DEFAULT) == 0);
        CHECK(ozaki_cpu_sme_neon_dgemm_ex(order, ta, tb, m, n, k, alpha, a, lda, b, ldb,
                                          beta, c_sme3, ldc, OZAKI_SME_EXEC_SME3) == 0);
        CHECK(ozaki_cpu_sme_neon_dgemm_ex(order, ta, tb, m, n, k, alpha, a, lda, b, ldb,
                                          beta, c_neon, ldc, OZAKI_SME_EXEC_NEON) == 0);
        /* Bit-exact parity across DEFAULT / SME3 / NEON (including poison padding). */
        CHECK(memcmp(c_def, c_sme3, cc * sizeof(double)) == 0);
        CHECK(memcmp(c_def, c_neon, cc * sizeof(double)) == 0);
        /* Spot-check exact sequential FMA oracle across corners, edges, and interior. */
        const int row_pts[] = {0, 1, 15, 16, 31, 32, 511, 512, m - 17, m - 2, m - 1};
        const int col_pts[] = {0, 1, 15, 16, 127, 128, n - 17, n - 2, n - 1};
        for (size_t ri = 0; ri < sizeof(row_pts) / sizeof(row_pts[0]); ++ri) {
            const int i = row_pts[ri];
            if (i < 0 || i >= m) continue;
            for (size_t ci = 0; ci < sizeof(col_pts) / sizeof(col_pts[0]); ++ci) {
                const int j = col_pts[ci];
                if (j < 0 || j >= n) continue;
                double acc = 0.0;
                for (int p = 0; p < k; ++p) {
                    acc = fma(a[offset(row_a, lda, i, p)], b[offset(row_b, ldb, p, j)], acc);
                }
                const size_t ij = offset(row_c, ldc, i, j);
                const double exp_v = (beta == 0.0) ? (alpha * acc) : (alpha * acc + beta * c_init[ij]);
                CHECK(bits(c_def[ij]) == bits(exp_v));
            }
        }
        free(c_init); free(c_neon); free(c_sme3); free(c_def); free(b); free(a);
    }
}

static void test_col_outer_wide_short(void)
{
    /* Exercise COMPUTE_C_COL_OUTER (2 <= tile_rows <= 16, tile_cols >= 18, k <= PANEL_K):
     * targets U12 TRSM sub-GEMMs with both aligned SME direct-store and odd edge tiles. */
    const struct {
        int order, ta, tb, m, n, k;
        double alpha, beta;
    } cases[] = {
        {COL, N, N, 64, 2304, 64, -1.0, 1.0},
        {COL, N, N, 160, 2304, 160, -1.0, 1.0},
        {COL, N, N, 73, 2317, 67, -1.0, 1.0},
        {ROW, N, T, 96, 2319, 80, 0.75, -0.5},
        {COL, T, N, 64, 2304, 128, 1.25, 0.0},
    };
    for (size_t idx = 0; idx < sizeof(cases) / sizeof(cases[0]); ++idx) {
        const int order = cases[idx].order;
        const int ta = cases[idx].ta;
        const int tb = cases[idx].tb;
        const int m = cases[idx].m;
        const int n = cases[idx].n;
        const int k = cases[idx].k;
        const double alpha = cases[idx].alpha;
        const double beta = cases[idx].beta;
        const bool row_c = order == ROW;
        const bool row_a = row_c == (ta == N);
        const bool row_b = row_c == (tb == N);
        const int lda = (row_a ? k : m) + 3;
        const int ldb = (row_b ? n : k) + 5;
        const int ldc = (row_c ? n : m) + 7;
        const size_t ca = (size_t)(row_a ? m : k) * lda;
        const size_t cb = (size_t)(row_b ? k : n) * ldb;
        const size_t cc = (size_t)(row_c ? m : n) * ldc;
        double *a = buffer(ca);
        double *b = buffer(cb);
        double *c_def = buffer(cc);
        double *c_neon = buffer(cc);
        double *c_init = buffer(cc);
        for (int i = 0; i < m; ++i) {
            for (int p = 0; p < k; ++p) a[offset(row_a, lda, i, p)] = sample(i, p, 31 + (int)idx);
        }
        for (int p = 0; p < k; ++p) {
            for (int j = 0; j < n; ++j) b[offset(row_b, ldb, p, j)] = sample(p, j, 37 + (int)idx);
        }
        if (beta != 0.0) {
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < n; ++j) {
                    const size_t ij = offset(row_c, ldc, i, j);
                    c_init[ij] = c_def[ij] = c_neon[ij] = sample(i, j, 41 + (int)idx);
                }
            }
        }
        CHECK(ozaki_cpu_sme_neon_dgemm_ex(order, ta, tb, m, n, k, alpha, a, lda, b, ldb,
                                          beta, c_def, ldc, OZAKI_SME_EXEC_DEFAULT) == 0);
        CHECK(ozaki_cpu_sme_neon_dgemm_ex(order, ta, tb, m, n, k, alpha, a, lda, b, ldb,
                                          beta, c_neon, ldc, OZAKI_SME_EXEC_NEON) == 0);
        CHECK(memcmp(c_def, c_neon, cc * sizeof(double)) == 0);
        const int row_pts[] = {0, 1, 15, 16, 31, 32, m - 17, m - 2, m - 1};
        const int col_pts[] = {0, 1, 15, 16, 127, 128, 1024, n - 17, n - 2, n - 1};
        for (size_t ri = 0; ri < sizeof(row_pts) / sizeof(row_pts[0]); ++ri) {
            const int i = row_pts[ri];
            if (i < 0 || i >= m) continue;
            for (size_t ci = 0; ci < sizeof(col_pts) / sizeof(col_pts[0]); ++ci) {
                const int j = col_pts[ci];
                if (j < 0 || j >= n) continue;
                double acc = 0.0;
                for (int p = 0; p < k; ++p) {
                    acc = fma(a[offset(row_a, lda, i, p)], b[offset(row_b, ldb, p, j)], acc);
                }
                const size_t ij = offset(row_c, ldc, i, j);
                const double exp_v = (beta == 0.0) ? (alpha * acc) : (alpha * acc + beta * c_init[ij]);
                CHECK(bits(c_def[ij]) == bits(exp_v));
            }
        }
        free(c_init); free(c_neon); free(c_def); free(b); free(a);
    }
}

static void test_cluster_sample_validator(void)
{
    int clusters = -1;
    const uint64_t valid_3c[6] = {
        0x0000ULL, 0x0001ULL, 0x1006ULL, 0x1007ULL, 0x200cULL, 0x200dULL
    };
    CHECK(ozaki_sme_validate_cluster_samples(valid_3c, 6, 18, &clusters));
    CHECK(clusters == 3);

    /* Reject null, <2 samples, or 0 budget. */
    CHECK(!ozaki_sme_validate_cluster_samples(NULL, 6, 18, &clusters) && clusters == 0);
    CHECK(!ozaki_sme_validate_cluster_samples(valid_3c, 1, 18, &clusters) && clusters == 0);
    CHECK(!ozaki_sme_validate_cluster_samples(valid_3c, 6, 0, &clusters) && clusters == 0);

    /* Reject identical CPUs (all zero or pinned/stubbed TPIDR_EL0). */
    const uint64_t all_zero[4] = {0, 0, 0, 0};
    CHECK(!ozaki_sme_validate_cluster_samples(all_zero, 4, 18, &clusters));

    /* Reject high-bit pointer values (e.g. TLS pointer in TPIDRRO_EL0). */
    const uint64_t ptr_vals[2] = {UINT64_C(0x000000020c4c9aa0), UINT64_C(0x000000020c4c9aa1)};
    CHECK(!ozaki_sme_validate_cluster_samples(ptr_vals, 2, 18, &clusters));

    /* Reject out-of-range cluster >= OZAKI_SME_MAX_CLUSTERS. */
    const uint64_t bad_cluster[2] = {0x0000ULL, ((uint64_t)OZAKI_SME_MAX_CLUSTERS << 12) | 1u};
    CHECK(!ozaki_sme_validate_cluster_samples(bad_cluster, 2, 18, &clusters));

    /* Reject out-of-range cpu >= max(budget, 64). */
    const uint64_t bad_cpu[2] = {0x0000ULL, 0x0040ULL};
    CHECK(!ozaki_sme_validate_cluster_samples(bad_cpu, 2, 18, &clusters));
}

static uint32_t bits_f32(float value)
{
    uint32_t u;
    memcpy(&u, &value, sizeof(u));
    return u;
}

static float poison_f32(void)
{
    const uint32_t u = UINT32_C(0x7fc0dab1);
    float value;
    memcpy(&value, &u, sizeof(value));
    return value;
}

static float sample_f32(int i, int j, int salt)
{
    const int numerator = (i * 31 + j * 67 + salt * 101) % 127 - 63;
    return ldexpf((float)numerator / 71.0f, (i * 3 + j + salt) % 7 - 3);
}

static float *buffer_f32(size_t count)
{
    float *data = malloc(count * sizeof(*data));
    CHECK(data != NULL);
    for (size_t i = 0; i < count; ++i) data[i] = poison_f32();
    return data;
}

#if defined(OZAKI_SME_ABI_TEST) && defined(__APPLE__) && defined(__aarch64__)
static void test_neon_f32_asm_microkernels(void)
{
    const size_t k_cases[] = {0, 1, 2, 3, 4, 5, 17, 64, 129};
    const size_t acc_ld = 128;
    float *pa = calloc(130 * 32, sizeof(float));
    float *pb = calloc(130 * 32, sizeof(float));
    float *acc = malloc(16 * acc_ld * sizeof(float));
    float *ref = malloc(16 * acc_ld * sizeof(float));
    CHECK(pa && pb && acc && ref);
    for (size_t p = 0; p < 130; ++p) {
        for (size_t i = 0; i < 32; ++i) {
            pa[p * 32 + i] = sample_f32((int)i, (int)p, 19);
            pb[p * 32 + i] = sample_f32((int)p, (int)i, 29);
        }
    }
    for (size_t ki = 0; ki < sizeof(k_cases) / sizeof(k_cases[0]); ++ki) {
        const size_t kc = k_cases[ki];
        for (int cont = 0; cont <= 1; ++cont) {
            /* 5x16, 4x16, 8x8 */
            const struct {
                size_t mr, nr;
                int (*fn)(size_t, const float *, const float *, float *, size_t, int);
            } ks[] = {
                {5, 16, ozaki_neon_f32_test_5x16_abi},
                {4, 16, ozaki_neon_f32_test_4x16_abi},
                {8,  8, ozaki_neon_f32_test_8x8_abi},
            };
            for (size_t ti = 0; ti < sizeof(ks) / sizeof(ks[0]); ++ti) {
                for (size_t idx = 0; idx < 16 * acc_ld; ++idx) {
                    acc[idx] = ref[idx] = poison_f32();
                }
                for (size_t i = 0; i < ks[ti].mr; ++i) {
                    for (size_t j = 0; j < ks[ti].nr; ++j) {
                        const float init = cont ? sample_f32((int)i, (int)j, 43) : 0.0f;
                        acc[i * acc_ld + j] = init;
                        float s = cont ? init : 0.0f;
                        for (size_t p = 0; p < kc; ++p) {
                            s = fmaf(pa[p * 32 + i], pb[p * 32 + j], s);
                        }
                        ref[i * acc_ld + j] = s;
                    }
                }
                CHECK(ks[ti].fn(kc, pa, pb, acc, acc_ld, cont) == 0);
                CHECK(memcmp(acc, ref, 16 * acc_ld * sizeof(float)) == 0);
            }
        }
    }
    free(ref); free(acc); free(pb); free(pa);
}

static void test_sme_f32_macro_abi(void)
{
    const size_t k_cases[] = {0, 1, 2, 3, 17, 64};
    float *pa = calloc(64 * 64, sizeof(float));
    float *pb = calloc(64 * 128, sizeof(float));
    float *acc = malloc(64 * 128 * sizeof(float));
    float *ref = malloc(64 * 128 * sizeof(float));
    CHECK(pa && pb && acc && ref);
    for (size_t g = 0; g < 2; ++g) {
        for (size_t p = 0; p < 64; ++p) {
            for (size_t r = 0; r < 32; ++r) {
                pa[g * 64 * 32 + p * 32 + r] = sample_f32((int)(g * 32 + r), (int)p, 53);
            }
        }
    }
    for (size_t g = 0; g < 4; ++g) {
        for (size_t p = 0; p < 64; ++p) {
            for (size_t c = 0; c < 32; ++c) {
                pb[g * 64 * 32 + p * 32 + c] = sample_f32((int)p, (int)(g * 32 + c), 61);
            }
        }
    }
    /* Zero-trip ABI probes (a_groups=0, b_groups=0, kc=0). */
    CHECK(ozaki_sme_f32_test_macro_abi(4, pa, pb, acc, 0, 1, 128, 0) == 0);
    CHECK(ozaki_sme_f32_test_macro_abi(4, pa, pb, acc, 1, 0, 128, 0) == 0);
    CHECK(ozaki_sme_f32_test_macro_abi(0, pa, pb, acc, 1, 1, 128, 1) == 0);
    CHECK(ozaki_sme_f32_test_colmajor_abi(0, pa, pb, acc, 1, 1, 64, 1, 1.0f, 1.0f) == 0);
    CHECK(ozaki_sme_f32_test_rowmajor_abi(0, pa, pb, acc, 1, 1, 128, 1, 1.0f, 1.0f) == 0);

    for (size_t ki = 0; ki < sizeof(k_cases) / sizeof(k_cases[0]); ++ki) {
        const size_t kc = k_cases[ki];
        float *pa_k = calloc(2 * (kc ? kc : 1) * 32, sizeof(float));
        float *pb_k = calloc(4 * (kc ? kc : 1) * 32, sizeof(float));
        CHECK(pa_k && pb_k);
        for (size_t g = 0; g < 2; ++g) {
            for (size_t p = 0; p < kc; ++p) {
                for (size_t r = 0; r < 32; ++r) {
                    pa_k[g * kc * 32 + p * 32 + r] = sample_f32((int)(g * 32 + r), (int)p, 71);
                }
            }
        }
        for (size_t g = 0; g < 4; ++g) {
            for (size_t p = 0; p < kc; ++p) {
                for (size_t c = 0; c < 32; ++c) {
                    pb_k[g * kc * 32 + p * 32 + c] = sample_f32((int)p, (int)(g * 32 + c), 79);
                }
            }
        }
        for (int cont = 0; cont <= 1; ++cont) {
            for (size_t i = 0; i < 64; ++i) {
                for (size_t j = 0; j < 128; ++j) {
                    const float init = cont ? sample_f32((int)i, (int)j, 83) : 0.0f;
                    acc[i * 128 + j] = init;
                    float s = cont ? init : 0.0f;
                    for (size_t p = 0; p < kc; ++p) {
                        s = fmaf(pa_k[(i / 32) * kc * 32 + p * 32 + (i % 32)],
                                 pb_k[(j / 32) * kc * 32 + p * 32 + (j % 32)], s);
                    }
                    ref[i * 128 + j] = s;
                }
            }
            CHECK(ozaki_sme_f32_test_macro_abi(kc, pa_k, pb_k, acc, 2, 4, 128, cont) == 0);
            CHECK(memcmp(acc, ref, 64 * 128 * sizeof(float)) == 0);
        }
        const float betas[3] = {0.0f, 1.0f, -0.5f};
        const float alpha = 0.75f;
        for (int bm = 0; bm < 3; ++bm) {
            /* Row-major direct store */
            for (size_t i = 0; i < 64; ++i) {
                for (size_t j = 0; j < 128; ++j) {
                    const float c0 = (bm == 0) ? poison_f32() : sample_f32((int)i, (int)j, 89);
                    acc[i * 128 + j] = c0;
                    float s = 0.0f;
                    for (size_t p = 0; p < kc; ++p) {
                        s = fmaf(pa_k[(i / 32) * kc * 32 + p * 32 + (i % 32)],
                                 pb_k[(j / 32) * kc * 32 + p * 32 + (j % 32)], s);
                    }
                    ref[i * 128 + j] = (bm == 0) ? (alpha * s)
                        : ((bm == 1) ? (alpha * s + c0) : (alpha * s + betas[bm] * c0));
                }
            }
            CHECK(ozaki_sme_f32_test_rowmajor_abi(kc, pa_k, pb_k, acc, 2, 4, 128, bm, alpha, betas[bm]) == 0);
            CHECK(memcmp(acc, ref, 64 * 128 * sizeof(float)) == 0);

            /* Col-major direct store */
            for (size_t i = 0; i < 64; ++i) {
                for (size_t j = 0; j < 128; ++j) {
                    const float c0 = (bm == 0) ? poison_f32() : sample_f32((int)i, (int)j, 97);
                    acc[j * 64 + i] = c0;
                    float s = 0.0f;
                    for (size_t p = 0; p < kc; ++p) {
                        s = fmaf(pa_k[(i / 32) * kc * 32 + p * 32 + (i % 32)],
                                 pb_k[(j / 32) * kc * 32 + p * 32 + (j % 32)], s);
                    }
                    ref[j * 64 + i] = (bm == 0) ? (alpha * s)
                        : ((bm == 1) ? (alpha * s + c0) : (alpha * s + betas[bm] * c0));
                }
            }
            CHECK(ozaki_sme_f32_test_colmajor_abi(kc, pa_k, pb_k, acc, 2, 4, 64, bm, alpha, betas[bm]) == 0);
            CHECK(memcmp(acc, ref, 64 * 128 * sizeof(float)) == 0);
        }
        free(pb_k); free(pa_k);
    }
    free(ref); free(acc); free(pb); free(pa);
}
#endif

static void sgemm_layout_case(int order, int ta, int tb, int m, int n, int k,
                              float alpha, float beta, bool sme_available)
{
    const bool row_c = order == ROW;
    const bool row_a = row_c == (ta == N);
    const bool row_b = row_c == (tb == N);
    const int lda = (row_a ? k : m) + 3;
    const int ldb = (row_b ? n : k) + 5;
    const int ldc = (row_c ? n : m) + 7;
    const size_t ca = (size_t)(row_a ? m : k) * (size_t)lda;
    const size_t cb = (size_t)(row_b ? k : n) * (size_t)ldb;
    const size_t cc = (size_t)(row_c ? m : n) * (size_t)ldc;
    float *a = buffer_f32(ca);
    float *b = buffer_f32(cb);
    float *c = buffer_f32(cc);
    float *c_neon = buffer_f32(cc);
    float *expected = buffer_f32(cc);
    for (int i = 0; i < m; ++i) {
        for (int p = 0; p < k; ++p) a[offset(row_a, lda, i, p)] = sample_f32(i, p, 1);
    }
    for (int p = 0; p < k; ++p) {
        for (int j = 0; j < n; ++j) b[offset(row_b, ldb, p, j)] = sample_f32(p, j, 3);
    }
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            const size_t ij = offset(row_c, ldc, i, j);
            if (beta != 0.0f) c[ij] = c_neon[ij] = sample_f32(i, j, 7);
            float acc = 0.0f;
            for (int p = 0; p < k; ++p) {
                acc = fmaf(a[offset(row_a, lda, i, p)], b[offset(row_b, ldb, p, j)], acc);
            }
            expected[ij] = (beta == 0.0f) ? (alpha * acc)
                : ((beta == 1.0f) ? (alpha * acc + c[ij]) : (alpha * acc + beta * c[ij]));
        }
    }
    CHECK(ozaki_cpu_sme_neon_sgemm(order, ta, tb, m, n, k, alpha, a, lda, b, ldb,
                                   beta, c, ldc) == 0);
    CHECK(memcmp(c, expected, cc * sizeof(float)) == 0);

    CHECK(ozaki_cpu_sme_neon_sgemm_ex(order, ta, tb, m, n, k, alpha, a, lda, b, ldb,
                                      beta, c_neon, ldc, OZAKI_SME_EXEC_NEON) == 0);
    CHECK(memcmp(c_neon, expected, cc * sizeof(float)) == 0);

    if (sme_available) {
        float *c_sme3 = buffer_f32(cc);
        if (beta != 0.0f) {
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < n; ++j) {
                    const size_t ij = offset(row_c, ldc, i, j);
                    c_sme3[ij] = sample_f32(i, j, 7);
                }
            }
        }
        CHECK(ozaki_cpu_sme_neon_sgemm_ex(order, ta, tb, m, n, k, alpha, a, lda, b, ldb,
                                          beta, c_sme3, ldc, OZAKI_SME_EXEC_SME3) == 0);
        CHECK(memcmp(c_sme3, expected, cc * sizeof(float)) == 0);
        free(c_sme3);
    }

    /* Check FP64 double-accumulation relative error < 1e-5 at stepped points. */
    for (int i = 0; i < m; i += 7) {
        for (int j = 0; j < n; j += 11) {
            double ref_d = 0.0, abs_d = 0.0;
            for (int p = 0; p < k; ++p) {
                const double prod = (double)a[offset(row_a, lda, i, p)] *
                                    (double)b[offset(row_b, ldb, p, j)];
                ref_d += prod;
                abs_d += fabs(prod);
            }
            ref_d *= (double)alpha;
            abs_d *= fabs((double)alpha);
            if (beta != 0.0f) {
                const double bc = (double)beta * (double)sample_f32(i, j, 7);
                ref_d += bc;
                abs_d += fabs(bc);
            }
            const double err = fabs((double)c[offset(row_c, ldc, i, j)] - ref_d);
            CHECK(abs_d == 0.0 ? err == 0.0 : err / abs_d < 1e-5);
        }
    }

    free(expected); free(c_neon); free(c); free(b); free(a);
}

static void test_sgemm_suite(bool sme_available)
{
    /* 1. All 8 layout/transpose combinations across odd, aligned, and K>PANEL_K sizes. */
    for (int order = ROW; order <= COL; ++order) {
        for (int ta = N; ta <= T; ++ta) {
            for (int tb = N; tb <= T; ++tb) {
                sgemm_layout_case(order, ta, tb, 1, 1, 1, 1.0f, 0.0f, sme_available);
                sgemm_layout_case(order, ta, tb, 5, 19, 17, 1.0f, -0.0f, sme_available);
                sgemm_layout_case(order, ta, tb, 32, 32, 64, -1.0f, 1.0f, sme_available);
                sgemm_layout_case(order, ta, tb, 65, 129, 515, 0.3f, -0.6f, sme_available);
            }
        }
    }

    /* 2. Tall-skinny panel LU shapes (ROW_OUTER) & wide-short TRSM shapes (COL_OUTER). */
    const struct {
        int order, ta, tb, m, n, k;
        float alpha, beta;
    } shapes[] = {
        {COL, N, N, 1057, 321, 320, -1.0f, 1.0f},
        {COL, N, N, 1057, 321, 640, -1.0f, 1.0f},
        {COL, N, N, 1088, 256, 256, -1.0f, 1.0f},
        {COL, N, T, 1088, 192, 128, -1.0f, 1.0f},
        {COL, N, N, 64, 2304, 128, -1.0f, 1.0f},
        {ROW, N, T, 96, 2319, 80, 0.75f, -0.5f},
    };
    for (size_t idx = 0; idx < sizeof(shapes) / sizeof(shapes[0]); ++idx) {
        const int order = shapes[idx].order;
        const int ta = shapes[idx].ta, tb = shapes[idx].tb;
        const int m = shapes[idx].m, n = shapes[idx].n, k = shapes[idx].k;
        const float alpha = shapes[idx].alpha, beta = shapes[idx].beta;
        const bool row_c = order == ROW;
        const bool row_a = row_c == (ta == N);
        const bool row_b = row_c == (tb == N);
        const int lda = (row_a ? k : m) + 3;
        const int ldb = (row_b ? n : k) + 5;
        const int ldc = (row_c ? n : m) + 7;
        const size_t ca = (size_t)(row_a ? m : k) * (size_t)lda;
        const size_t cb = (size_t)(row_b ? k : n) * (size_t)ldb;
        const size_t cc = (size_t)(row_c ? m : n) * (size_t)ldc;
        float *a = buffer_f32(ca);
        float *b = buffer_f32(cb);
        float *c_def = buffer_f32(cc);
        float *c_neon = buffer_f32(cc);
        float *c_init = buffer_f32(cc);
        for (int i = 0; i < m; ++i) {
            for (int p = 0; p < k; ++p) a[offset(row_a, lda, i, p)] = sample_f32(i, p, 11 + (int)idx);
        }
        for (int p = 0; p < k; ++p) {
            for (int j = 0; j < n; ++j) b[offset(row_b, ldb, p, j)] = sample_f32(p, j, 17 + (int)idx);
        }
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                const size_t ij = offset(row_c, ldc, i, j);
                c_init[ij] = c_def[ij] = c_neon[ij] = sample_f32(i, j, 23 + (int)idx);
            }
        }
        CHECK(ozaki_cpu_sme_neon_sgemm_ex(order, ta, tb, m, n, k, alpha, a, lda, b, ldb,
                                          beta, c_def, ldc, OZAKI_SME_EXEC_DEFAULT) == 0);
        CHECK(ozaki_cpu_sme_neon_sgemm_ex(order, ta, tb, m, n, k, alpha, a, lda, b, ldb,
                                          beta, c_neon, ldc, OZAKI_SME_EXEC_NEON) == 0);
        CHECK(memcmp(c_def, c_neon, cc * sizeof(float)) == 0);
        if (sme_available) {
            float *c_sme3 = buffer_f32(cc);
            memcpy(c_sme3, c_init, cc * sizeof(float));
            CHECK(ozaki_cpu_sme_neon_sgemm_ex(order, ta, tb, m, n, k, alpha, a, lda, b, ldb,
                                              beta, c_sme3, ldc, OZAKI_SME_EXEC_SME3) == 0);
            CHECK(memcmp(c_def, c_sme3, cc * sizeof(float)) == 0);
            free(c_sme3);
        }
        const int rpts[] = {0, 1, 31, 32, 63, 64, 511, m - 33, m - 1};
        const int cpts[] = {0, 1, 15, 31, 32, 127, 128, n - 17, n - 1};
        for (size_t ri = 0; ri < sizeof(rpts) / sizeof(rpts[0]); ++ri) {
            const int i = rpts[ri];
            if (i < 0 || i >= m) continue;
            for (size_t ci = 0; ci < sizeof(cpts) / sizeof(cpts[0]); ++ci) {
                const int j = cpts[ci];
                if (j < 0 || j >= n) continue;
                float acc = 0.0f;
                for (int p = 0; p < k; ++p) {
                    acc = fmaf(a[offset(row_a, lda, i, p)], b[offset(row_b, ldb, p, j)], acc);
                }
                const size_t ij = offset(row_c, ldc, i, j);
                const float exp_v = (beta == 0.0f) ? (alpha * acc)
                    : ((beta == 1.0f) ? (alpha * acc + c_init[ij]) : (alpha * acc + beta * c_init[ij]));
                CHECK(bits_f32(c_def[ij]) == bits_f32(exp_v));
            }
        }
        free(c_init); free(c_neon); free(c_def); free(b); free(a);
    }

    /* 3. Validation, aliasing, k==0/alpha==0, SME3 rejection on non-SME, and post-fork safety. */
    {
        float buf[16];
        for (int i = 0; i < 16; ++i) buf[i] = (float)(i + 1);
        CHECK(ozaki_cpu_sme_neon_sgemm(999, N, N, 2, 2, 2, 1.0f, buf, 2, buf + 4, 2, 0.0f, buf + 8, 2) == -1);
        CHECK(ozaki_cpu_sme_neon_sgemm(ROW, N, N, -1, 2, 2, 1.0f, buf, 2, buf + 4, 2, 0.0f, buf + 8, 2) == -1);
        CHECK(ozaki_cpu_sme_neon_sgemm(ROW, N, N, 2, 2, 2, 1.0f, buf, 2, buf + 4, 2, 0.0f, buf, 2) == -1);
        CHECK(ozaki_cpu_sme_neon_sgemm(ROW, N, N, 0, 2, 2, 1.0f, NULL, 0, NULL, 0, 0.0f, NULL, 0) == 0);
        if (!sme_available) {
            CHECK(ozaki_cpu_sme_neon_sgemm_ex(ROW, N, N, 2, 2, 2, 1.0f, buf, 2, buf + 4, 2,
                                              0.0f, buf + 8, 2, OZAKI_SME_EXEC_SME3) == -1);
        }
        float c2[4] = {2.0f, 3.0f, 4.0f, 5.0f};
        CHECK(ozaki_cpu_sme_neon_sgemm(ROW, N, N, 2, 2, 0, 1.0f, NULL, 0, NULL, 0, 3.0f, c2, 2) == 0);
        CHECK(c2[0] == 6.0f && c2[1] == 9.0f && c2[2] == 12.0f && c2[3] == 15.0f);
        CHECK(ozaki_cpu_sme_neon_sgemm(ROW, N, N, 2, 2, 4, 0.0f, NULL, 0, NULL, 0, 0.0f, c2, 2) == 0);
        CHECK(c2[0] == 0.0f && c2[1] == 0.0f && c2[2] == 0.0f && c2[3] == 0.0f);

        /* Fork safety: child must succeed cleanly without touching parent pool or GCD deadlock. */
        const pid_t pid = fork();
        CHECK(pid >= 0);
        if (pid == 0) {
            float fa[16], fb[16], fc[16];
            for (int i = 0; i < 16; ++i) {
                fa[i] = (float)(i + 1) * 0.25f;
                fb[i] = (float)(16 - i) * 0.5f;
                fc[i] = 0.0f;
            }
            const int rc = ozaki_cpu_sme_neon_sgemm(ROW, N, N, 4, 4, 4, 1.0f, fa, 4, fb, 4, 0.0f, fc, 4);
            float exp0 = 0.0f;
            for (int p = 0; p < 4; ++p) exp0 = fmaf(fa[p], fb[p * 4], exp0);
            _exit((rc == 0 && bits_f32(fc[0]) == bits_f32(exp0)) ? 0 : 1);
        }
        int status = 0;
        CHECK(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
}

int main(void)
{
    alarm(120);
    test_cluster_sample_validator();
    test_timing_overlap_validators();
#if defined(OZAKI_SME_ABI_TEST) && defined(__APPLE__) && defined(__aarch64__)
    test_neon_asm_microkernels();
    test_neon_f32_asm_microkernels();
#endif
    int svl = -1, sme = -1, neon = -1;
    const int available = ozaki_cpu_sme_neon_available();
    CHECK(ozaki_cpu_sme_neon_get_config(&svl, &sme, &neon) == available);
    CHECK(ozaki_cpu_sme_neon_get_config(NULL, NULL, NULL) == available);
    test_sgemm_suite(available != 0);
    if (!available) {
        CHECK(svl != 64 && sme == 0 && neon == 0);
        const double a = 2.0;
        double c = poison();
        CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 1, 1, 1, 1, &a, 1, &a, 1,
                                       0, &c, 1) == -1);
        CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 0, 3, 2, NAN, NULL, 0, NULL, 0,
                                       NAN, NULL, 0) == -1);
        CHECK(ozaki_cpu_sme_neon_dgemm(ROW, N, N, 1, 1, 80, -0.0, NULL, 0, NULL, 0,
                                       -0.0, &c, 1) == -1);
        CHECK(bits(c) == bits(poison()));
        test_fork_rejection();
        puts("SME DGEMM unavailable-path + FP32 SGEMM NEON checks passed (FP64 SME with 64-byte SVL unavailable)");
        return 0;
    }

    CHECK(svl == 64 && sme >= 0 && neon >= 0 && sme + neon > 0 && sme + neon <= 64);
    test_concurrent();
    test_fork_rejection();
    test_layouts();
    test_exec_modes();
    test_row_outer_tall_skinny();
    test_col_outer_wide_short();
    test_validation();
    test_overlap();
    test_inactive();
    test_nonfinite();
#if defined(OZAKI_SME_ABI_TEST) && defined(__APPLE__) && defined(__aarch64__)
    test_macro_abi();
    test_sme_f32_macro_abi();
#endif
    CHECK(ozaki_cpu_sme_neon_get_config(NULL, &sme, &neon) == 1);
    printf("SME DGEMM + FP32 SGEMM checks passed (SVL %d bytes, %d SME + %d NEON workers, scheduler=%s)\n",
           svl, sme, neon, ozaki_sme_neon_scheduler_name());
    return 0;
}
