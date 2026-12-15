#include "ozaki_cpu_blas.h"
#include "ozaki_zsolver.h"
#include "../../csrc/sme/ozaki_sme_internal.h"
#include "../../csrc/ozaki_fp32_panel.h"
#include "test_common.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>

#define EXPECT(expr) CHECK((expr), "%s", #expr)

static size_t at(int row, int col, int ld) {
    return (size_t)col * ld + row;
}

static double canary(int row, int col) {
    return make_nan_canary(((uint64_t)row << 1) | ((uint64_t)col << 18));
}

static double *matrix(int ld, int n) {
    double *a = test_calloc((size_t)ld * n, sizeof(*a));
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < ld; ++i) a[at(i, j, ld)] = canary(i, j);
    return a;
}

static double *snapshot(const double *a, int ld, int n) {
    double *copy = test_calloc((size_t)ld * n, sizeof(*copy));
    memcpy(copy, a, (size_t)ld * n * sizeof(*copy));
    return copy;
}

/* Verify every inactive entry, including the payload of its NaN. */
static bool intact(const double *a, int ld, int m, int n, bool lower, int col_bias) {
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < ld; ++i) {
            if (i < m && (!lower || i >= j)) continue;
            if (f64_bits(a[at(i, j, ld)]) != f64_bits(canary(i, j + col_bias))) {
                fprintf(stderr, "canary changed at (%d,%d) in %dx%d ld=%d\n", i, j, m, n, ld);
                return false;
            }
        }
    }
    return true;
}

/* max or fmax alone can silently ignore a NaN result. */
static double peak(double previous, double got, double expected) {
    const double diff = fabs(got - expected);
    return isfinite(diff) ? fmax(previous, diff) : INFINITY;
}

static double sample(int i, int j) {
    return ((double)((i * 29 + j * 11 + i * j * 7 + 19) % 101) - 50.0) / 16384.0;
}

typedef int (*trsm_fn)(int, int, const double *, int, double *, int);

typedef struct {
    trsm_fn sme;
    trsm_fn reference;
    int right;
    int upper;
    int unit;
} trsm_case;

static const trsm_case trsm_cases[] = {
    {ozaki_sme_neon_trsm_left_lower_unit, ozaki_cpu_neon_trsm_left_lower_unit, 0, 0, 1},
    {ozaki_sme_neon_trsm_left_upper, ozaki_cpu_neon_trsm_left_upper, 0, 1, 0},
    {ozaki_sme_neon_trsm_right_lower_trans, ozaki_cpu_neon_trsm_right_lower_trans, 1, 0, 0},
    {ozaki_sme_neon_trsm_left_lower_notrans, ozaki_cpu_neon_trsm_left_lower_notrans, 0, 0, 0},
    {ozaki_sme_neon_trsm_left_lower_trans, ozaki_cpu_neon_trsm_left_lower_trans, 0, 0, 0},
};

static void test_unsupported(void) {
    double a[] = {1.0, 2.0, 3.0, 4.0};
    double b[] = {0.5, -1.0, 2.0, 4.0};
    int piv[] = {1, 1};
    double expected_a[4], expected_b[4];
    memcpy(expected_a, a, sizeof(a));
    memcpy(expected_b, b, sizeof(b));

    EXPECT(ozaki_sme_neon_getrf_panel(2, 2, a, 2, piv) == -1);
    EXPECT(ozaki_sme_neon_laswp(2, a, 2, 0, 2, piv) == -1);
    EXPECT(ozaki_sme_neon_potrf_lower(2, a, 2) == -1);
    EXPECT(ozaki_sme_neon_syrk_lower(2, 2, -1.0, a, 2, 1.0, b, 2) == -1);
    for (size_t i = 0; i < COUNT_OF(trsm_cases); ++i) {
        EXPECT(trsm_cases[i].sme(2, 2, a, 2, b, 2) == -1);
    }
    EXPECT(memcmp(expected_a, a, sizeof(a)) == 0);
    EXPECT(memcmp(expected_b, b, sizeof(b)) == 0);
    EXPECT(piv[0] == 1 && piv[1] == 1);
}

/* ipiv may occupy the gap between two active columns. Check both kinds of
 * overlap, an offset pivot slice, and addresses too high to form a span. */
static void test_laswp_views(void) {
    const int *bad_piv = (const int *)(UINTPTR_MAX - sizeof(int) + 1);
    int swap[] = {1, 1};
    ozaki_complex64_t *z = test_calloc(8, sizeof(*z));
    z[0] = (ozaki_complex64_t){1, 2};
    z[1] = (ozaki_complex64_t){3, 4};
    z[4] = (ozaki_complex64_t){5, 6};
    z[5] = (ozaki_complex64_t){7, 8};
    int *piv = (int *)(z + 2);
    piv[0] = 1;
    EXPECT(ozaki_sme_neon_zlaswp(2, z, 4, 0, 1, piv) == 0);
    EXPECT(z[0].re == 3 && z[0].im == 4 && z[1].re == 1 && z[1].im == 2);
    EXPECT(z[4].re == 7 && z[4].im == 8 && z[5].re == 5 && z[5].im == 6 && piv[0] == 1);
    piv[1] = 0;
    EXPECT(ozaki_sme_neon_zlaswp(2, z, 4, 1, 2, piv) == 0);
    EXPECT(z[0].re == 1 && z[0].im == 2 && z[1].re == 3 && z[1].im == 4);
    EXPECT(z[4].re == 5 && z[4].im == 6 && z[5].re == 7 && z[5].im == 8 && piv[1] == 0);
    EXPECT(ozaki_sme_neon_zlaswp(2, z, 4, 0, 1, bad_piv) == -1);
    EXPECT(ozaki_sme_neon_zlaswp(2, (void *)(UINTPTR_MAX - 15), 4, 0, 1, swap) == -1);
    int *cross = (int *)(z + 4) - 1;
    memcpy(cross, swap, sizeof(swap));
    unsigned char expected[8 * sizeof(*z)];
    memcpy(expected, z, sizeof(expected));
    EXPECT(ozaki_sme_neon_zlaswp(2, z, 4, 0, 2, cross) == -1);
    EXPECT(memcmp(expected, z, sizeof(expected)) == 0);
    free(z);

    if (!ozaki_cpu_sme_neon_available()) return;
    double *d = test_calloc(8, sizeof(*d));
    d[0] = 1; d[1] = 2; d[4] = 3; d[5] = 4;
    piv = (int *)(d + 2);
    piv[0] = 1;
    EXPECT(ozaki_sme_neon_laswp(2, d, 4, 0, 1, piv) == 0);
    EXPECT(d[0] == 2 && d[1] == 1 && d[4] == 4 && d[5] == 3 && piv[0] == 1);
    EXPECT(ozaki_sme_neon_laswp(2, d, 4, 0, 1, bad_piv) == -1);
    EXPECT(ozaki_sme_neon_laswp(2, (void *)(UINTPTR_MAX - 7), 4, 0, 1, swap) == -1);
    cross = (int *)(d + 4) - 1;
    memcpy(cross, swap, sizeof(swap));
    memcpy(expected, d, 8 * sizeof(*d));
    EXPECT(ozaki_sme_neon_laswp(2, d, 4, 0, 2, cross) == -1);
    EXPECT(memcmp(expected, d, 8 * sizeof(*d)) == 0);
    free(d);
}

static void test_preflight(void) {
    double matrix[4] = {3.0, 2.0, 1.0, 4.0};
    const double saved[4] = {3.0, 2.0, 1.0, 4.0};
    int pivot[2] = {1, 2};

    EXPECT(ozaki_sme_neon_getrf_panel(2, 2, matrix, 1, pivot) == -1);
    EXPECT(ozaki_sme_neon_getrf_panel(INT_MAX, INT_MAX, matrix, INT_MAX, pivot) == -1);
    EXPECT(ozaki_sme_neon_laswp(2, matrix, 2, 0, 2, pivot) == -1);
    EXPECT(ozaki_sme_neon_potrf_lower(2, matrix, 1) == -1);
    EXPECT(ozaki_sme_neon_syrk_lower(2, 2, 1.0, matrix, 2, 1.0, matrix, 2) == -1);
    for (size_t i = 0; i < COUNT_OF(trsm_cases); ++i) {
        EXPECT(trsm_cases[i].sme(2, 2, matrix, 2, matrix, 2) == -1);
        EXPECT(trsm_cases[i].sme(0, 2, NULL, 0, NULL, 0) == 0);
    }
    EXPECT(memcmp(matrix, saved, sizeof(matrix)) == 0);
    EXPECT(pivot[0] == 1 && pivot[1] == 2);
}

typedef enum { SEPARATE, COLOCATED, SLAB } trsm_storage;

static void test_trsm(trsm_case spec, int order, int rhs, trsm_storage storage) {
    const bool colocated = storage == COLOCATED, slab = storage == SLAB;
    const int m = spec.right ? rhs : order, n = spec.right ? order : rhs;
    if (colocated && n > order) {
        CHECK(false, "TRSM needs %d shared columns but only %d allocated", n, order);
        return;
    }
    const int ldt = slab ? 2048 : order + (colocated ? m : 0) + 3;
    const int ldb = slab || colocated ? ldt : m + 5;
    double *T = matrix(ldt, order);
    double *B = colocated ? T + order : matrix(ldb, n);
    double *ref = matrix(m, n);
    for (int j = 0; j < order; ++j) {
        for (int i = 0; i < order; ++i) {
            if ((spec.upper ? i > j : i < j) || (spec.unit && i == j)) continue;
            T[at(i, j, ldt)] = i == j ? 1.0 + (i % 5) / 16.0 : sample(i, j);
        }
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            const double x = sample(j, i);
            B[at(i, j, ldb)] = ref[at(i, j, m)] = slab ? x : x * 7.0 + 0.25;
        }
        if (slab)
            for (int i = m; i < ldb; ++i) B[at(i, j, ldb)] = canary(i, j + 1000);
    }
    double *before = snapshot(T, ldt, order);
    EXPECT(spec.reference(m, n, T, ldt, ref, m) == 0);
    EXPECT(spec.sme(m, n, T, ldt, B, ldb) == 0);
    double error = 0.0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) error = peak(error, B[at(i, j, ldb)], ref[at(i, j, m)]);
        if (colocated) {
            /* Only active RHS rows in T's padding may have changed. */
            memcpy(before + at(order, j, ldt), B + at(0, j, ldb), (size_t)m * sizeof(*B));
        }
    }
    if (!colocated) EXPECT(intact(B, ldb, m, n, false, slab ? 1000 : 0));
    CHECK(error <= (slab ? 2e-12 : 2e-13), "TRSM %dx%d ld=%d error=%g", m, n, ldb, error);
    EXPECT(memcmp(T, before, (size_t)ldt * order * sizeof(*T)) == 0);
    free(before);
    free(ref);
    if (!colocated) free(B);
    free(T);
}

/* LU reconstructs PA = LU using sequential row swaps. Cholesky only reads
 * the lower triangle and reconstructs A = LL^T. The FP32 panel checks use
 * the scaled max-entry residual, the FP64 LU check an absolute bound. */
static void check_factor(int m, int n, int ld, const double *a, const double *factor,
                         const int *piv, bool fp32) {
    const bool chol = piv == NULL;
    const int steps = m < n ? m : n;
    EXPECT(intact(factor, ld, m, n, chol, 0));
    int *perm = test_calloc(m, sizeof(*perm));
    for (int i = 0; i < m; ++i) perm[i] = i;
    for (int i = 0; !chol && i < steps; ++i) {
        const int p = piv[i];
        if (p < i || p >= m) {
            CHECK(false, "LU %dx%d pivot[%d]=%d out of range", m, n, i, p);
            free(perm);
            return;
        }
        const int tmp = perm[i];
        perm[i] = perm[p];
        perm[p] = tmp;
    }
    double error = 0.0, scale = 0.0;
    for (int j = 0; j < n; ++j) {
        if (chol) EXPECT(factor[at(j, j, ld)] > 0.0);
        for (int i = chol ? j : 0; i < m; ++i) {
            double sum = 0.0;
            for (int k = 0; k <= i && k <= j; ++k) {
                const double l = !chol && k == i ? 1.0 : factor[at(i, k, ld)];
                const double r = chol ? factor[at(j, k, ld)] : factor[at(k, j, ld)];
                sum += l * r;
            }
            const double expected = a[at(perm[i], j, ld)];
            error = peak(error, sum, expected);
            scale = fmax(scale, fabs(expected));
        }
    }
    CHECK(fp32 ? scale > 0.0 && error / (scale * steps) <= 5e-6 : error <= 2e-13,
          "%s %dx%d error=%g scale=%g", chol ? "Cholesky" : "LU", m, n, error, scale);
    free(perm);
}

static void test_lu(int m, int n, int zero_column) {
    const int ld = m + 5, steps = m < n ? m : n;
    double *a = matrix(ld, n);
    int *piv = test_calloc(steps, sizeof(*piv));
    for (int i = 0; i < steps; ++i) piv[i] = -1;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            const double x = sample(i, j) + (i == m - 1 - j ? 2.0 : 0.0);
            a[at(i, j, ld)] = j == zero_column ? 0.0 : x;
        }
    }
    double *orig = snapshot(a, ld, n);
    EXPECT(ozaki_sme_neon_getrf_panel(m, n, a, ld, piv) == zero_column + 1);
    EXPECT(piv[0] == m - 1);
    check_factor(m, n, ld, orig, a, piv, false);
    free(orig); free(piv); free(a);
}

static void test_laswp(void) {
    enum { m = 139, n = 512, ld = m + 3 };
    double *A = matrix(ld, n);
    int piv[m];
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) A[at(i, j, ld)] = (double)(i + j * m);
    }
    for (int i = 0; i < m; ++i) piv[i] = i;
    piv[58] = 66;
    piv[59] = 66;
    EXPECT(ozaki_sme_neon_laswp(n, A, ld, 0, m, piv) == 0);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            int source = i;
            if (i == 58) source = 66;
            if (i == 59) source = 58;
            if (i == 66) source = 59;
            EXPECT(A[at(i, j, ld)] == (double)(source + j * m));
        }
    }
    EXPECT(intact(A, ld, m, n, false, 0));
    free(A);
}

static double lower_entry(int i, int j) {
    return i == j ? 2.0 + (double)(i % 7) * 0.125 : sample(i, j);
}

static void test_chol(int n, int bad_diagonal, double invalid_value) {
    const int ld = n + 5;
    double *a = matrix(ld, n);
    for (int j = 0; j < n; ++j) {
        for (int i = j; i < n; ++i) {
            double x = 0.0;
            if (bad_diagonal < 0) {
                for (int k = 0; k <= j; ++k) x += lower_entry(i, k) * lower_entry(j, k);
            } else if (i == j) x = i == bad_diagonal ? invalid_value : 1.0;
            a[at(i, j, ld)] = x;
        }
    }
    EXPECT(ozaki_sme_neon_potrf_lower(n, a, ld) == bad_diagonal + 1);
    EXPECT(intact(a, ld, n, n, true, 0));
    if (bad_diagonal < 0) {
        for (int j = 0; j < n; ++j)
            for (int i = j; i < n; ++i) EXPECT(fabs(a[at(i, j, ld)] - lower_entry(i, j)) <= 2e-13);
    }
    free(a);
}

static void test_syrk(int n, int k, double alpha, double beta) {
    const int lda = n + 3, ldc = n + 5;
    double *A = matrix(lda, k), *C = matrix(ldc, n);
    for (int p = 0; p < k; ++p)
        for (int i = 0; i < n; ++i) A[at(i, p, lda)] = sample(p, i);
    if (beta != 0.0) {
        for (int j = 0; j < n; ++j)
            for (int i = j; i < n; ++i) C[at(i, j, ldc)] = sample(i, j);
    }
    double *ref = snapshot(C, ldc, n);
    const double *input = alpha == 0.0 ? NULL : A;
    EXPECT(ozaki_cpu_neon_syrk_lower(n, k, alpha, input, lda, beta, ref, ldc) == 0);
    EXPECT(ozaki_sme_neon_syrk_lower(n, k, alpha, input, lda, beta, C, ldc) == 0);
    EXPECT(intact(C, ldc, n, n, true, 0));
    for (int j = 0; j < n; ++j)
        for (int i = j; i < n; ++i) EXPECT(fabs(C[at(i, j, ldc)] - ref[at(i, j, ldc)]) <= 2e-13);
    free(ref); free(C); free(A);
}

static int product(int n, const double *a, const double *b, int ldb, double *c) {
    int (*gemm)(int, int, int, int, int, int, double, const double *, int,
                const double *, int, double, double *, int) = ozaki_cpu_neon_dgemm;
    if (ozaki_cpu_sme_neon_available()) gemm = ozaki_cpu_sme_neon_dgemm;
    else if (ozaki_cpu_openblas_available()) gemm = ozaki_cpu_openblas_dgemm;
    else if (ozaki_cpu_accelerate_available()) gemm = ozaki_cpu_accelerate_dgemm;
    return gemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                n, n, n, 1.0, a, n, b, ldb, 0.0, c, n);
}

static int invert(int n, int unit, const double *l, int ldl, double *w, int ldw) {
    return unit ? ozaki_sme_neon_dtrtri_lower_unit(n, l, ldl, w, ldw)
                : ozaki_sme_neon_dtrtri_lower_nonunit(n, l, ldl, w, ldw);
}

static bool inverse_form(const double *w, int n, int ld, int unit) {
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < ld; ++i) {
            const double x = w[at(i, j, ld)];
            bool ok = isfinite(x);
            if (i >= n) ok = f64_bits(x) == f64_bits(canary(i + 2000, j + 3000));
            else if (i < j) ok = x == 0.0;
            else if (i == j && unit) ok = x == 1.0;
            if (!ok) {
                fprintf(stderr, "inverse n=%d unit=%d entry (%d,%d)=%a\n", n, unit, i, j, x);
                return false;
            }
        }
    }
    return true;
}

static void test_dtrtri_size(int n, int unit) {
    const int ldl = n + 7, ldw = n + 5;
    double *l = matrix(ldl, n), *w = matrix(ldw, n);
    double *full = test_calloc((size_t)n * n, sizeof(*full));
    double *p = matrix(n, n);
    const double scale = 0.25 / n;
    for (int j = 0; j < n; ++j) {
        for (int i = j; i < n; ++i) {
            const double x = i == j ? 1.5 + (i % 9) * 0.25 : sample(i, j) * 64.0 * scale;
            if (!unit || i != j) l[at(i, j, ldl)] = x;
            full[at(i, j, n)] = unit && i == j ? 1.0 : x;
        }
    }
    const size_t bytes = (size_t)ldl * n * sizeof(*l);
    double *before = snapshot(l, ldl, n);
    for (int guarded = 0; guarded <= 1; ++guarded) {
        /* Each variant must populate its own inverse and product. */
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < ldw; ++i) w[at(i, j, ldw)] = canary(i + 2000, j + 3000);
            for (int i = 0; i < n; ++i) p[at(i, j, n)] = canary(i, j);
        }
        if (guarded) {
            double cond = -1.0;
            EXPECT(ozaki_sme_neon_dtrtri_lower_guarded(n, unit, l, ldl, w, ldw, 1e4, &cond) == 0);
            EXPECT(isfinite(cond) && cond >= 1.0 && cond <= 1e4);
        } else {
            EXPECT(invert(n, unit, l, ldl, w, ldw) == 0);
        }
        EXPECT(memcmp(before, l, bytes) == 0);
        EXPECT(inverse_form(w, n, ldw, unit));
        EXPECT(product(n, full, w, ldw, p) == 0);
        double err = 0.0;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) err = peak(err, p[at(i, j, n)], i == j ? 1.0 : 0.0);
        CHECK(err <= 1e-12, "inverse n=%d unit=%d guarded=%d residual=%g", n, unit, guarded, err);
    }
    free(before); free(p); free(full); free(w); free(l);
}

static void test_condition_scale(int n) {
    const double scales[] = {1.0, 1e-80, 1e80};
    double *l = matrix(n, n), *w = matrix(n, n);
    double base = 0.0;
    for (size_t s = 0; s < COUNT_OF(scales); ++s) {
        for (int j = 0; j < n; ++j) {
            for (int i = j; i < n; ++i) {
                const double x = i == j ? 2.0 + (i % 5) * 0.25 : sample(i, j);
                l[at(i, j, n)] = x * scales[s];
            }
        }
        double cond = 0.0;
        EXPECT(ozaki_sme_neon_dtrtri_lower_guarded(n, 0, l, n, w, n, 1e4, &cond) == 0);
        EXPECT(intact(l, n, n, n, true, 0));
        if (!s) base = cond;
        EXPECT(isfinite(cond) && cond >= 1 && fabs(cond - base) <= 1e-12 * base);
    }
    free(w); free(l);
}

static void test_condition_limit(void) {
    enum { n = 128 };
    double *l = test_calloc(n * n, sizeof(*l)), *w = matrix(n, n);
    /* A unit bidiagonal matrix with subdiagonal -1.2 has inverse entries 1.2^(i-j). */
    for (int i = 0; i < n - 1; ++i) l[at(i + 1, i, n)] = -1.2;
    double cond = 0.0;
    EXPECT(ozaki_sme_neon_dtrtri_lower_guarded(n, 1, l, n, w, n, 1e4, &cond) > 0);
    EXPECT(cond > 1e4);
    memset(l, 0, n * n * sizeof(*l));
    for (int i = 0; i < n; ++i) l[at(i, i, n)] = pow(10.0, -6.0 * i / (n - 1));
    EXPECT(ozaki_sme_neon_dtrtri_lower_guarded(n, 0, l, n, w, n, 1e4, &cond) > 0);
    EXPECT(cond >= 0.99e6);
    EXPECT(ozaki_sme_neon_dtrtri_lower_guarded(n, 0, l, n, w, n, 1e7, &cond) == 0);
    free(w); free(l);
}

static void test_invalid_inverse(void) {
    enum { n = 80 };
    double *l = test_calloc(n * n, sizeof(*l)), *w = matrix(n, n);
    const double bad_diags[] = {0.0, -2.0, NAN, INFINITY, -INFINITY};
    double cond = 0.0;
    for (int i = 0; i < n; ++i) l[at(i, i, n)] = 2.0;
    for (size_t i = 0; i < COUNT_OF(bad_diags); ++i) {
        l[at(70, 70, n)] = bad_diags[i];
        EXPECT(invert(n, 0, l, n, w, n) > 0);
        EXPECT(ozaki_sme_neon_dtrtri_lower_guarded(n, 0, l, n, w, n, 1e4, &cond) > 0);
    }
    l[at(70, 70, n)] = 2.0;
    /* Off-diagonal nonfinite in both a leaf and the merge block. */
    const int rows[] = {5, 70};
    for (size_t i = 0; i < COUNT_OF(rows); ++i) {
        const size_t index = at(rows[i], 2, n);
        for (int unit = 0; unit <= 1; ++unit) {
            l[index] = NAN;
            EXPECT(invert(n, unit, l, n, w, n) > 0);
            l[index] = INFINITY;
            EXPECT(invert(n, unit, l, n, w, n) > 0);
        }
        l[index] = 0.0;
    }
    /* Finite input, overflowing inverse. */
    for (int i = 0; i < n; ++i) l[at(i, i, n)] = 1.0;
    l[0] = 1e-200;
    l[70] = 1e200;
    EXPECT(invert(n, 0, l, n, w, n) > 0);
    EXPECT(ozaki_sme_neon_dtrtri_lower_guarded(n, 0, l, n, w, n, 1e4, &cond) > 0);
    free(w); free(l);
}

static void test_dtrtri_guards_and_errors(void) {
    /* Validation & n==0 */
    double dummy[16] = {1.0};
    double cond = 0.0;
    EXPECT(ozaki_sme_neon_dtrtri_lower_unit(0, NULL, 0, NULL, 0) == 0);
    EXPECT(ozaki_sme_neon_dtrtri_lower_nonunit(0, NULL, 0, NULL, 0) == 0);
    EXPECT(ozaki_sme_neon_dtrtri_lower_guarded(0, 1, NULL, 0, NULL, 0, 100.0, &cond) == 0 && cond == 1.0);
    EXPECT(ozaki_sme_neon_dtrtri_lower_unit(-1, dummy, 1, dummy + 4, 1) == -1);
    EXPECT(ozaki_sme_neon_dtrtri_lower_nonunit(2, dummy, 1, dummy + 4, 2) == -1);
    EXPECT(ozaki_sme_neon_dtrtri_lower_unit(2, dummy, 2, dummy, 2) == -1); /* aliased L == W */
    EXPECT(ozaki_sme_neon_dtrtri_lower_guarded(2, 1, dummy, 2, dummy + 4, 2, 0.0, &cond) == -1);
    EXPECT(ozaki_sme_neon_dtrtri_lower_guarded(2, 1, dummy, 2, dummy + 4, 2, NAN, &cond) == -1);

    test_condition_scale(96);
    test_condition_scale(300);
    test_condition_limit();
    test_invalid_inverse();
}

static void test_dtrtri_suite(void) {
    const int sizes[] = {1, 7, 63, 64, 128, 129, 192, 255, 256, 300, 384, 512, 513, 1024};
    for (size_t si = 0; si < COUNT_OF(sizes); ++si) {
        test_dtrtri_size(sizes[si], 1);
        test_dtrtri_size(sizes[si], 0);
    }
    test_dtrtri_guards_and_errors();
}

static void test_fp32_panel_lu_case(int m, int n, int ld, double scale) {
    const int steps = m < n ? m : n;
    double *a = matrix(ld, n);
    int *piv = test_calloc(steps, sizeof(*piv));
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double x = sample(i, j) * 16.0;
            if (i == j) x += j % 2 == 0 ? 2.5 : -2.5;
            a[at(i, j, ld)] = x * scale;
        }
    }
    for (int i = 0; i < steps; ++i) piv[i] = -777;
    double *orig = snapshot(a, ld, n);
    EXPECT(ozaki_sme_neon_dgetrf_panel_fp32_guarded(m, n, a, ld, piv) == 0);
    check_factor(m, n, ld, orig, a, piv, true);
    free(orig); free(piv); free(a);
}

static void test_fp32_panel_chol_case(int n, int ld, double scale) {
    double *a = matrix(ld, n);
    for (int j = 0; j < n; ++j) {
        for (int i = j; i < n; ++i) {
            const double x = i == j ? 4.0 + 0.01 * (i % 17) : sample(i, j) * 2.0;
            a[at(i, j, ld)] = x * scale;
        }
    }
    double *orig = snapshot(a, ld, n);
    EXPECT(ozaki_sme_neon_dpotrf_panel_fp32_guarded(n, a, ld) == 0);
    check_factor(n, n, ld, orig, a, NULL, true);
    free(orig); free(a);
}

typedef enum { RANGE, ZERO_COLUMN, NAN_ENTRY, INF_ENTRY, ALL_ZERO } rejection;

static void reject_lu(rejection mode) {
    enum { n = 96 };
    const int m = mode == RANGE ? 160 : 128, ld = m + 8;
    int piv[n], saved[n];
    double *a = matrix(ld, n);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double x = i == j ? 3.0 : sample(i, j) * 4.0;
            if (mode == RANGE) x = ((i == j ? 2.5 : x) + 0.1) * ((i + j) % 2 ? 1e-40 : 1e40);
            if (mode == ALL_ZERO || (mode == ZERO_COLUMN && j == 45)) x = 0.0;
            a[at(i, j, ld)] = x;
        }
        piv[j] = saved[j] = (mode == RANGE ? 1234 : 500) + j;
    }
    if (mode == NAN_ENTRY) a[at(73, 40, ld)] = NAN;
    if (mode == INF_ENTRY) a[at(11, 80, ld)] = INFINITY;
    double *orig = snapshot(a, ld, n);
    CHECK(ozaki_sme_neon_dgetrf_panel_fp32_guarded(m, n, a, ld, piv) > 0, "LU mode=%d", mode);
    EXPECT(memcmp(a, orig, (size_t)ld * n * sizeof(*a)) == 0);
    EXPECT(memcmp(piv, saved, sizeof(piv)) == 0);
    free(orig); free(a);
}

static void reject_chol(bool wide, double bad_diag) {
    const int n = wide ? 128 : 96;
    double *a = matrix(n, n);
    for (int j = 0; j < n; ++j) {
        a[at(j, j, n)] = wide ? (j % 2 ? 4e-40 : 4e40) : 4.0;
        for (int i = j + 1; i < n; ++i) a[at(i, j, n)] = wide ? 0.0 : sample(i, j);
    }
    if (!wide) a[at(70, 70, n)] = bad_diag;
    double *orig = snapshot(a, n, n);
    EXPECT(ozaki_sme_neon_dpotrf_panel_fp32_guarded(n, a, n) > 0);
    EXPECT(memcmp(a, orig, (size_t)n * n * sizeof(*a)) == 0);
    free(orig); free(a);
}

static void test_fp32_panel_guarded_suite(void) {
    double a[4] = {2.0, 1.0, 1.0, 3.0};
    int ip[2] = {9, 9};
    EXPECT(ozaki_sme_neon_dgetrf_panel_fp32_guarded(-1, 2, a, 2, ip) == -1);
    EXPECT(ozaki_sme_neon_dgetrf_panel_fp32_guarded(2, 2, a, 1, ip) == -1);
    EXPECT(ozaki_sme_neon_dgetrf_panel_fp32_guarded(2, 2, a, 2, (int *)a) == -1);
    EXPECT(ozaki_sme_neon_dgetrf_panel_fp32_guarded(0, 2, NULL, 0, NULL) == 0);
    EXPECT(ozaki_sme_neon_dpotrf_panel_fp32_guarded(-1, a, 2) == -1);
    EXPECT(ozaki_sme_neon_dpotrf_panel_fp32_guarded(2, a, 1) == -1);
    EXPECT(ozaki_sme_neon_dpotrf_panel_fp32_guarded(0, NULL, 0) == 0);
    const double saved[] = {2.0, 1.0, 1.0, 3.0};
    EXPECT(memcmp(a, saved, sizeof(a)) == 0 && ip[0] == 9 && ip[1] == 9);

    /* Odd, square, wide and tall panels, power-of-two ld, extreme scales. */
    test_fp32_panel_lu_case(37, 29, 41, 1.0);
    test_fp32_panel_lu_case(193, 193, 199, 1.0);
    test_fp32_panel_lu_case(97, 193, 103, 1.0);
    test_fp32_panel_lu_case(1057, 197, 1088, 1.0);
    test_fp32_panel_lu_case(512, 128, 1024, 1.0);
    test_fp32_panel_lu_case(193, 129, 200, 1e+150);
    test_fp32_panel_lu_case(193, 129, 200, 1e-150);
    test_fp32_panel_chol_case(137, 144, 1.0);
    test_fp32_panel_chol_case(137, 144, 1e+150);
    test_fp32_panel_chol_case(137, 144, 1e-150);

    /* All rejections leave the matrix and, for LU, pivots untouched. */
    reject_lu(RANGE);
    reject_chol(true, 0.0);
    reject_lu(ZERO_COLUMN);
    reject_lu(NAN_ENTRY);
    reject_lu(INF_ENTRY);
    reject_lu(ALL_ZERO);
    reject_chol(false, -1);
    reject_chol(false, NAN);
    reject_chol(false, INFINITY);
}

static void test_empty_fp32_ranges(void) {
    // A worker with no columns must not form end + vector_width, even when
    // its range ends at the largest representable column index.
    float x[2] = {1, 2}, y[2] = {3, 4};
    ozaki_panel_ctrsm_left(1, INT_MAX, INT_MAX, x, y, x, y, 1);
    ozaki_panel_sgetrf_update(x, 2, 0, 1, INT_MAX, INT_MAX, 1, 2, 0);
    ozaki_panel_cgetrf_update(x, y, 2, 0, 1, INT_MAX, INT_MAX, 1, 2, 0);
    EXPECT(x[0] == 1 && x[1] == 2 && y[0] == 3 && y[1] == 4);
}

/* X L^H = B on a diagonal matrix. The exact quotient can be finite even
 * when forming a reciprocal first loses a component or overflows a product. */
static void test_ztrsm_extreme(int n) {
    const double h = 0x1p1023, t = 0x1p-1074;
    const struct { ozaki_complex64_t l, b, x; } cases[] = {
        {{h, h}, {h, -h}, {1, 0}},
        {{2*t, -4*t}, {-2*t, t}, {0, 0.5}},
        {{0.75, 0.25}, {1.75*h, 0.75*h}, {1.8*h, 1.6*h}},
        {{4, -t}, {h, 0}, {h / 4, -0x1p-55}},
        {{0x1.fffffffffffffp-1, 0}, {0x1.ffffffffffffep1023, 0}, {0x1.fffffffffffffp1023, 0}},
        {{1, 1}, {t, -t}, {t, 0}},
    };
    ozaki_complex64_t *l = test_calloc((size_t)n * n, sizeof(*l));
    ozaki_complex64_t *b = test_calloc((size_t)n * n, sizeof(*b));
    for (size_t k = 0; k < COUNT_OF(cases); ++k) {
        for (int j = 0; j < n; ++j) l[at(j, j, n)] = cases[k].l;
        for (int i = 0; i < n*n; ++i) b[i] = cases[k].b;
        EXPECT(ozaki_sme_neon_ztrsm_right_lower_conjtrans(n, n, l, n, b, n) == 0);
        int wrong = 0;
        for (int i = 0; i < n*n; ++i) wrong += b[i].re != cases[k].x.re || b[i].im != cases[k].x.im;
        CHECK(!wrong, "right ZTRSM n=%d case %zu changed %d solutions", n, k, wrong);
    }
    free(l);
    free(b);
}

static void test_complex_division(void) {
    const double h = 0x1p1023, t = 0x1p-1074;
    const ozaki_complex64_t pivots[] = {{h, h}, {4*t, 2*t}, {2*t, -4*t}, {0x1.cp1022, -0x1.cp1023}};
    for (size_t i = 0; i < COUNT_OF(pivots); ++i) {
        const ozaki_complex64_t d = pivots[i];
        ozaki_complex64_t a[] = {d, {d.re / 2, d.im / 2}};
        int pivot = -1;
        EXPECT(ozaki_sme_neon_zgetrf_panel(2, 1, a, 2, &pivot) == 0);
        CHECK(pivot == 0 && a[1].re == 0.5 && a[1].im == 0,
              "ZGETRF pivot %zu yielded (%a,%a)", i, a[1].re, a[1].im);
    }
    /* The fastest inverse is exact here but multiplying a tiny component
     * by 1/2 before adding the two products loses both halves. */
    ozaki_complex64_t col[] = {{1,1}, {t,t}, {t,t}, {t,t}};
    int pivot = -1;
    EXPECT(ozaki_sme_neon_zgetrf_panel(4, 1, col, 4, &pivot) == 0 && pivot == 0);
    for (int i = 1; i < 4; ++i) EXPECT(col[i].re == t && col[i].im == 0);

    // Both unscaled pivot magnitudes overflow. The first of two equal
    // maxima wins, and the earlier, smaller row must move below it.
    ozaki_complex64_t big[] = {{h,h}, {1.5*h,1.5*h}, {1.5*h,1.5*h}};
    EXPECT(ozaki_sme_neon_zgetrf_panel(3, 1, big, 3, &pivot) == 0 && pivot == 1);
    EXPECT(big[1].re == 2.0 / 3.0 && big[1].im == 0 && big[2].re == 1 && big[2].im == 0);

    /* The ratio t/4 rounds to zero, but h*t/16 is representable.
     * Scaling h + it as a unit would instead discard its imaginary part. */
    const struct { ozaki_complex64_t d, rhs, x; } cases[] = {
        {{1, 1}, {h, h}, {h, 0}}, {{4, t}, {h, 0}, {h / 4, -0x1p-55}},
        {{1, 0}, {h, t}, {h, t}}, {{h, h}, {1, 0}, {0x1p-1024, -0x1p-1024}},
        {{2, 0x1p-52}, {t, t}, {t, 0}},
    };
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        ozaki_complex64_t b = cases[i].rhs;
        EXPECT(ozaki_sme_neon_ztrsm_left_upper(1, 1, &cases[i].d, 1, &b, 1) == 0);
        CHECK(b.re == cases[i].x.re && b.im == cases[i].x.im,
              "left ZTRSM case %zu yielded (%a,%a)", i, b.re, b.im);
    }
    test_ztrsm_extreme(1);     /* Interleaved */
    test_ztrsm_extreme(65);    /* Planar */
}

int main(void) {
    test_complex_division();
    test_empty_fp32_ranges();
    test_laswp_views();
    test_dtrtri_suite();
    test_fp32_panel_guarded_suite();
    if (!ozaki_cpu_sme_neon_available()) {
        test_unsupported();
    } else {
        test_preflight();
        for (size_t i = 0; i < COUNT_OF(trsm_cases); ++i) {
            test_trsm(trsm_cases[i], 193, 69, SEPARATE);
            test_trsm(trsm_cases[i], 131, 1, SEPARATE);
        }
        test_trsm(trsm_cases[2], 193, 73, COLOCATED);
        /* Exercise blocked/recursive SME+NEON paths with non-multiple dimensions and canaries. */
        test_trsm(trsm_cases[0], 197, 3077, SEPARATE);
        test_trsm(trsm_cases[0], 261, 4357, SEPARATE);
        test_trsm(trsm_cases[0], 160, 1152, SLAB);
        test_trsm(trsm_cases[2], 261, 2053, SEPARATE);
        test_trsm(trsm_cases[2], 261, 2053, COLOCATED);
        test_lu(173, 129, -1);
        test_lu(129, 173, -1);
        test_lu(173, 139, 70);
        test_lu(321, 197, -1);
        test_lu(197, 321, 130);
        test_lu(4611, 197, -1);
        test_lu(4611, 197, 130);
        test_laswp();
        test_chol(257, -1, 0.0);
        test_chol(261, 190, -1.0);
        test_chol(137, 70, -1.0);
        test_chol(137, 134, NAN);
        test_syrk(137, 79, -0.75, -0.0);
        test_syrk(261, 133, -1.0, 1.0);
        test_syrk(261, 133, -0.75, -0.0);
        test_syrk(137, 79, 0.0, -2.0);
        test_syrk(137, 79, 0.75, -2.0);
    }
    return test_summary("SME solver primitives");
}
