#include "ozaki_cpu_blas.h"
#include "../../csrc/sme/ozaki_sme_internal.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int checks;
static int failures;

#define CHECK(expr) do { \
    ++checks; \
    if (!(expr)) { \
        ++failures; \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
    } \
} while (0)

static double *alloc_matrix(int ld, int n) {
    double *out = malloc((size_t)ld * (size_t)n * sizeof(double));
    if (!out) {
        fputs("matrix allocation failed\n", stderr);
        exit(1);
    }
    return out;
}

static size_t at(int row, int col, int ld) {
    return (size_t)col * (size_t)ld + (size_t)row;
}

static double canary(int row, int col) {
    uint64_t bits = UINT64_C(0x7ff8000000000001)
        | ((uint64_t)row << 1) | ((uint64_t)col << 18);
    double value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static void check_canary(const double *value, int row, int col) {
    const double expected = canary(row, col);
    CHECK(memcmp(value, &expected, sizeof(expected)) == 0);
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

    CHECK(ozaki_sme_neon_getrf_panel(2, 2, a, 2, piv) == -1);
    CHECK(ozaki_sme_neon_laswp(2, a, 2, 0, 2, piv) == -1);
    CHECK(ozaki_sme_neon_potrf_lower(2, a, 2) == -1);
    CHECK(ozaki_sme_neon_syrk_lower(2, 2, -1.0, a, 2, 1.0, b, 2) == -1);
    for (size_t i = 0; i < sizeof(trsm_cases) / sizeof(trsm_cases[0]); ++i) {
        CHECK(trsm_cases[i].sme(2, 2, a, 2, b, 2) == -1);
    }
    CHECK(memcmp(expected_a, a, sizeof(a)) == 0);
    CHECK(memcmp(expected_b, b, sizeof(b)) == 0);
    CHECK(piv[0] == 1 && piv[1] == 1);
}

static void test_preflight(void) {
    double matrix[4] = {3.0, 2.0, 1.0, 4.0};
    const double saved[4] = {3.0, 2.0, 1.0, 4.0};
    int pivot[2] = {1, 2};

    CHECK(ozaki_sme_neon_getrf_panel(2, 2, matrix, 1, pivot) == -1);
    CHECK(ozaki_sme_neon_getrf_panel(INT_MAX, INT_MAX, matrix, INT_MAX, pivot) == -1);
    CHECK(ozaki_sme_neon_laswp(2, matrix, 2, 0, 2, pivot) == -1);
    CHECK(ozaki_sme_neon_potrf_lower(2, matrix, 1) == -1);
    CHECK(ozaki_sme_neon_syrk_lower(2, 2, 1.0, matrix, 2, 1.0, matrix, 2) == -1);
    for (size_t i = 0; i < sizeof(trsm_cases) / sizeof(trsm_cases[0]); ++i) {
        CHECK(trsm_cases[i].sme(2, 2, matrix, 2, matrix, 2) == -1);
        CHECK(trsm_cases[i].sme(0, 2, NULL, 0, NULL, 0) == 0);
    }
    CHECK(memcmp(matrix, saved, sizeof(matrix)) == 0);
    CHECK(pivot[0] == 1 && pivot[1] == 2);
}

static void test_trsm(trsm_case spec, int order, int rhs, int colocated) {
    const int m = spec.right ? rhs : order;
    const int n = spec.right ? order : rhs;
    const int ldt = order + (colocated ? m : 0) + 3;
    const int ldb = colocated ? ldt : m + 5;
    double *T = alloc_matrix(ldt, order);
    double *B = colocated ? T + order : alloc_matrix(ldb, n);
    double *ref = alloc_matrix(m, n);
    double *before = alloc_matrix(ldt, order);

    for (int j = 0; j < order; ++j) {
        for (int i = 0; i < ldt; ++i) {
            const int inactive = i >= order || (spec.upper ? i > j : i < j)
                || (spec.unit && i == j);
            T[at(i, j, ldt)] = inactive ? canary(i, j) :
                i == j ? 1.0 + (double)(i % 5) / 16.0 : sample(i, j);
        }
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            B[at(i, j, ldb)] = ref[at(i, j, m)] = sample(j, i) * 7.0 + 0.25;
        }
        if (!colocated) {
            for (int i = m; i < ldb; ++i) B[at(i, j, ldb)] = canary(i, j);
        }
    }
    memcpy(before, T, (size_t)ldt * (size_t)order * sizeof(double));
    CHECK(spec.reference(m, n, T, ldt, ref, m) == 0);
    CHECK(spec.sme(m, n, T, ldt, B, ldb) == 0);
    for (int j = 0; j < order; ++j) {
        for (int i = 0; i < ldt; ++i) {
            if (colocated && i >= order && i < order + m) continue;
            CHECK(memcmp(T + at(i, j, ldt), before + at(i, j, ldt), sizeof(double)) == 0);
        }
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            CHECK(fabs(B[at(i, j, ldb)] - ref[at(i, j, m)]) <= 2e-13);
        }
        if (!colocated) {
            for (int i = m; i < ldb; ++i) check_canary(B + at(i, j, ldb), i, j);
        }
    }
    free(before);
    free(ref);
    if (!colocated) free(B);
    free(T);
}

static void test_lu(int m, int n, int zero_column) {
    const int lda = m + 5;
    const int steps = m < n ? m : n;
    double *F = alloc_matrix(lda, n);
    double *orig = alloc_matrix(m, n);
    int *piv = malloc((size_t)steps * sizeof(*piv));
    int *perm = malloc((size_t)m * sizeof(*perm));
    if (!piv || !perm) exit(1);
    for (int i = 0; i < steps; ++i) piv[i] = -1;

    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double value = sample(i, j) + (i == m - 1 - j ? 2.0 : 0.0);
            F[at(i, j, lda)] = orig[at(i, j, m)] = j == zero_column ? 0.0 : value;
        }
        for (int i = m; i < lda; ++i) F[at(i, j, lda)] = canary(i, j);
    }
    for (int i = 0; i < m; ++i) perm[i] = i;
    CHECK(ozaki_sme_neon_getrf_panel(m, n, F, lda, piv) == zero_column + 1);
    CHECK(piv[0] == m - 1);
    for (int i = 0; i < steps; ++i) {
        CHECK(piv[i] >= i && piv[i] < m);
        if (piv[i] < i || piv[i] >= m) break;
        int tmp = perm[i];
        perm[i] = perm[piv[i]];
        perm[piv[i]] = tmp;
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double sum = 0.0;
            for (int k = 0; k < steps && k <= i && k <= j; ++k) {
                const double l = k == i ? 1.0 : F[at(i, k, lda)];
                sum += l * F[at(k, j, lda)];
            }
            CHECK(fabs(sum - orig[at(perm[i], j, m)]) <= 2e-13);
        }
        for (int i = m; i < lda; ++i) check_canary(F + at(i, j, lda), i, j);
    }
    free(perm);
    free(piv);
    free(orig);
    free(F);
}

static void test_laswp(void) {
    enum { m = 139, n = 512, ld = m + 3 };
    double *A = alloc_matrix(ld, n);
    int piv[m];
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) A[at(i, j, ld)] = (double)(i + j * m);
        for (int i = m; i < ld; ++i) A[at(i, j, ld)] = canary(i, j);
    }
    for (int i = 0; i < m; ++i) piv[i] = i;
    piv[58] = 66;
    piv[59] = 66;
    CHECK(ozaki_sme_neon_laswp(n, A, ld, 0, m, piv) == 0);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            int source = i;
            if (i == 58) source = 66;
            if (i == 59) source = 58;
            if (i == 66) source = 59;
            CHECK(A[at(i, j, ld)] == (double)(source + j * m));
        }
        for (int i = m; i < ld; ++i) check_canary(A + at(i, j, ld), i, j);
    }
    free(A);
}

static double lower_entry(int i, int j) {
    return i == j ? 2.0 + (double)(i % 7) * 0.125 : sample(i, j);
}

static void test_chol(int n, int bad_diagonal, double invalid_value) {
    const int lda = n + 5;
    double *matrix = alloc_matrix(lda, n);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < lda; ++i) {
            double value = canary(i, j);
            if (i >= j && i < n) {
                if (bad_diagonal >= 0) {
                    value = i == j ? (i == bad_diagonal ? invalid_value : 1.0) : 0.0;
                } else {
                    value = 0.0;
                    for (int k = 0; k <= j; ++k) value += lower_entry(i, k) * lower_entry(j, k);
                }
            }
            matrix[at(i, j, lda)] = value;
        }
    }
    CHECK(ozaki_sme_neon_potrf_lower(n, matrix, lda) == bad_diagonal + 1);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < lda; ++i) {
            if (i < j || i >= n) check_canary(matrix + at(i, j, lda), i, j);
            else if (bad_diagonal < 0) CHECK(fabs(matrix[at(i, j, lda)] - lower_entry(i, j)) <= 2e-13);
        }
    }
    free(matrix);
}

static void test_syrk(int n, int k, double alpha, double beta) {
    const int lda = n + 3, ldc = n + 5;
    double *A = alloc_matrix(lda, k);
    double *C = alloc_matrix(ldc, n);
    double *ref = alloc_matrix(ldc, n);
    for (int p = 0; p < k; ++p) {
        for (int i = 0; i < lda; ++i) {
            A[at(i, p, lda)] = i >= n ? canary(i, p) : sample(p, i);
        }
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < ldc; ++i) {
            C[at(i, j, ldc)] = i < j || i >= n || beta == 0.0 ? canary(i, j) : sample(i, j);
        }
    }
    memcpy(ref, C, (size_t)ldc * (size_t)n * sizeof(double));
    const double *input = alpha == 0.0 ? NULL : A;
    CHECK(ozaki_cpu_neon_syrk_lower(n, k, alpha, input, lda, beta, ref, ldc) == 0);
    CHECK(ozaki_sme_neon_syrk_lower(n, k, alpha, input, lda, beta, C, ldc) == 0);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < ldc; ++i) {
            if (i < j || i >= n) check_canary(C + at(i, j, ldc), i, j);
            else CHECK(fabs(C[at(i, j, ldc)] - ref[at(i, j, ldc)]) <= 2e-13);
        }
    }
    free(ref);
    free(C);
    free(A);
}

static int test_fast_dgemm(int n, const double *A, int lda, const double *B, int ldb, double *C, int ldc) {
    if (ozaki_cpu_sme_neon_available()) {
        return ozaki_cpu_sme_neon_dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                        n, n, n, 1.0, A, lda, B, ldb, 0.0, C, ldc);
    }
    if (ozaki_cpu_openblas_available()) {
        return ozaki_cpu_openblas_dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                        n, n, n, 1.0, A, lda, B, ldb, 0.0, C, ldc);
    }
    if (ozaki_cpu_accelerate_available()) {
        return ozaki_cpu_accelerate_dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                          n, n, n, 1.0, A, lda, B, ldb, 0.0, C, ldc);
    }
    return ozaki_cpu_neon_dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                n, n, n, 1.0, A, lda, B, ldb, 0.0, C, ldc);
}

static void test_dtrtri_size(int n, int unit_diag) {
    const int ldL = n + 7;
    const int ldW = n + 5;
    double *L = alloc_matrix(ldL, n);
    double *L_orig = alloc_matrix(ldL, n);
    double *L_full = alloc_matrix(n, n);
    double *W = alloc_matrix(ldW, n);
    double *P = alloc_matrix(n, n);

    const double scale = 0.25 / (double)(n > 1 ? n : 1);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < ldL; ++i) {
            if (i >= n || i < j || (unit_diag && i == j)) {
                /* Poison inactive upper/diag/padding with distinct NaN canaries. */
                L[at(i, j, ldL)] = canary(i, j);
            } else if (i == j) {
                L[at(i, j, ldL)] = 1.5 + (double)(i % 9) * 0.25;
            } else {
                L[at(i, j, ldL)] = sample(i, j) * 64.0 * scale;
            }
        }
        for (int i = 0; i < n; ++i) {
            if (i < j) L_full[at(i, j, n)] = 0.0;
            else if (i == j) L_full[at(i, j, n)] = unit_diag ? 1.0 : L[at(i, j, ldL)];
            else L_full[at(i, j, n)] = L[at(i, j, ldL)];
        }
        for (int i = 0; i < ldW; ++i) {
            W[at(i, j, ldW)] = canary(i + 2000, j + 3000);
        }
    }
    memcpy(L_orig, L, (size_t)ldL * (size_t)n * sizeof(double));

    const int rc = unit_diag
        ? ozaki_sme_neon_dtrtri_lower_unit(n, L, ldL, W, ldW)
        : ozaki_sme_neon_dtrtri_lower_nonunit(n, L, ldL, W, ldW);
    CHECK(rc == 0);

    /* L must remain bit-exact untouched. */
    CHECK(memcmp(L, L_orig, (size_t)ldL * (size_t)n * sizeof(double)) == 0);

    /* W strict upper must be exact 0.0; padding must retain NaN canaries. */
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < j; ++i) {
            CHECK(W[at(i, j, ldW)] == 0.0);
        }
        if (unit_diag) {
            CHECK(W[at(j, j, ldW)] == 1.0);
        }
        for (int i = n; i < ldW; ++i) {
            check_canary(W + at(i, j, ldW), i + 2000, j + 3000);
        }
    }

    /* Verify exact L * W == I. */
    CHECK(test_fast_dgemm(n, L_full, n, W, ldW, P, n) == 0);
    double max_err = 0.0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const double expected = (i == j) ? 1.0 : 0.0;
            const double err = fabs(P[at(i, j, n)] - expected);
            if (err > max_err) max_err = err;
        }
    }
    CHECK(max_err <= 1e-12);

    /* Also check guarded entry accepts well-conditioned L with tight cond_est. */
    double cond_est = -1.0;
    CHECK(ozaki_sme_neon_dtrtri_lower_guarded(n, unit_diag, L, ldL, W, ldW, 1e4, &cond_est) == 0);
    CHECK(isfinite(cond_est) && cond_est >= 1.0 && cond_est <= 1e4);

    free(P);
    free(W);
    free(L_full);
    free(L_orig);
    free(L);
}

static void test_dtrtri_guards_and_errors(void) {
    /* Validation & n==0 */
    double dummy[16] = {1.0};
    double cond = 0.0;
    CHECK(ozaki_sme_neon_dtrtri_lower_unit(0, NULL, 0, NULL, 0) == 0);
    CHECK(ozaki_sme_neon_dtrtri_lower_nonunit(0, NULL, 0, NULL, 0) == 0);
    CHECK(ozaki_sme_neon_dtrtri_lower_guarded(0, 1, NULL, 0, NULL, 0, 100.0, &cond) == 0 && cond == 1.0);
    CHECK(ozaki_sme_neon_dtrtri_lower_unit(-1, dummy, 1, dummy + 4, 1) == -1);
    CHECK(ozaki_sme_neon_dtrtri_lower_nonunit(2, dummy, 1, dummy + 4, 2) == -1);
    CHECK(ozaki_sme_neon_dtrtri_lower_unit(2, dummy, 2, dummy, 2) == -1); /* aliased L == W */
    CHECK(ozaki_sme_neon_dtrtri_lower_guarded(2, 1, dummy, 2, dummy + 4, 2, 0.0, &cond) == -1);
    CHECK(ozaki_sme_neon_dtrtri_lower_guarded(2, 1, dummy, 2, dummy + 4, 2, NAN, &cond) == -1);

    /* Scale invariance of infinity-norm condition guard on non-unit L (n=96 serial & n=300 parallel norm) */
    {
        const int norm_ns[2] = {96, 300};
        for (int ni = 0; ni < 2; ++ni) {
            const int n = norm_ns[ni];
            double *L1 = alloc_matrix(n, n);
            double *L2 = alloc_matrix(n, n);
            double *L3 = alloc_matrix(n, n);
            double *W = alloc_matrix(n, n);
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    const double v = (i < j) ? canary(i, j) :
                        (i == j ? 2.0 + (double)(i % 5) * 0.25 : sample(i, j));
                    L1[at(i, j, n)] = v;
                    L2[at(i, j, n)] = (i < j) ? canary(i, j) : v * 1e-80;
                    L3[at(i, j, n)] = (i < j) ? canary(i, j) : v * 1e+80;
                }
            }
            double c1 = 0.0, c2 = 0.0, c3 = 0.0;
            CHECK(ozaki_sme_neon_dtrtri_lower_guarded(n, 0, L1, n, W, n, 1e4, &c1) == 0);
            CHECK(ozaki_sme_neon_dtrtri_lower_guarded(n, 0, L2, n, W, n, 1e4, &c2) == 0);
            CHECK(ozaki_sme_neon_dtrtri_lower_guarded(n, 0, L3, n, W, n, 1e4, &c3) == 0);
            CHECK(fabs(c2 - c1) <= 1e-12 * c1 && fabs(c3 - c1) <= 1e-12 * c1);
            free(W); free(L3); free(L2); free(L1);
        }
    }

    /* Ill-conditioned lower-triangular unit matrix (bidiagonal L[i+1,i] = -0.9 => ||L^{-1}||_inf explodes!) */
    {
        const int n = 128;
        double *L = alloc_matrix(n, n);
        double *W = alloc_matrix(n, n);
        memset(L, 0, (size_t)n * (size_t)n * sizeof(double));
        for (int i = 0; i < n - 1; ++i) {
            L[at(i + 1, i, n)] = -0.9;
        }
        /* For 128x128 bidiagonal with subdiag -0.9, W[i,j] = 0.9^(i-j), wait: sum 0.9^k <= 10.
         * Use subdiag = -1.2 so W[i,j] = 1.2^(i-j), cond_inf > 1e10! */
        for (int i = 0; i < n - 1; ++i) {
            L[at(i + 1, i, n)] = -1.2;
        }
        double c_ill = 0.0;
        CHECK(ozaki_sme_neon_dtrtri_lower_guarded(n, 1, L, n, W, n, 1e4, &c_ill) > 0);
        CHECK(c_ill > 1e4);

        /* Non-unit ill-conditioned diagonal (1.0 .. 1e-6) => cond_inf >= 1e6 */
        memset(L, 0, (size_t)n * (size_t)n * sizeof(double));
        for (int i = 0; i < n; ++i) {
            L[at(i, i, n)] = pow(10.0, -6.0 * (double)i / (double)(n - 1));
        }
        CHECK(ozaki_sme_neon_dtrtri_lower_guarded(n, 0, L, n, W, n, 1e4, &c_ill) > 0);
        CHECK(c_ill >= 0.99e6);
        CHECK(ozaki_sme_neon_dtrtri_lower_guarded(n, 0, L, n, W, n, 1e7, &c_ill) == 0);
        free(W); free(L);
    }

    /* Singular / non-positive / NaN / Inf / overflow rejection tests */
    {
        const int n = 80;
        double *L = alloc_matrix(n, n);
        double *W = alloc_matrix(n, n);
        const double bad_diags[5] = {0.0, -2.0, NAN, INFINITY, -INFINITY};
        for (int bi = 0; bi < 5; ++bi) {
            memset(L, 0, (size_t)n * (size_t)n * sizeof(double));
            for (int i = 0; i < n; ++i) L[at(i, i, n)] = 2.0;
            L[at(70, 70, n)] = bad_diags[bi];
            CHECK(ozaki_sme_neon_dtrtri_lower_nonunit(n, L, n, W, n) > 0);
            double c_bad = 0.0;
            CHECK(ozaki_sme_neon_dtrtri_lower_guarded(n, 0, L, n, W, n, 1e4, &c_bad) > 0);
        }

        /* Off-diagonal NaN / Inf in both unit and non-unit (in leaf and in merge L21) */
        const int bad_rows[2] = {5, 70};
        for (int ri = 0; ri < 2; ++ri) {
            for (int u = 0; u <= 1; ++u) {
                memset(L, 0, (size_t)n * (size_t)n * sizeof(double));
                for (int i = 0; i < n; ++i) L[at(i, i, n)] = 2.0;
                L[at(bad_rows[ri], 2, n)] = NAN;
                CHECK((u ? ozaki_sme_neon_dtrtri_lower_unit(n, L, n, W, n)
                         : ozaki_sme_neon_dtrtri_lower_nonunit(n, L, n, W, n)) > 0);
                L[at(bad_rows[ri], 2, n)] = INFINITY;
                CHECK((u ? ozaki_sme_neon_dtrtri_lower_unit(n, L, n, W, n)
                         : ozaki_sme_neon_dtrtri_lower_nonunit(n, L, n, W, n)) > 0);
            }
        }

        /* Inversion overflow (1e-200 diag + 1e200 off-diag -> W overflows to Inf) */
        memset(L, 0, (size_t)n * (size_t)n * sizeof(double));
        for (int i = 0; i < n; ++i) L[at(i, i, n)] = 1.0;
        L[at(0, 0, n)] = 1e-200;
        L[at(70, 0, n)] = 1e200;
        CHECK(ozaki_sme_neon_dtrtri_lower_nonunit(n, L, n, W, n) > 0);
        double c_ov = 0.0;
        CHECK(ozaki_sme_neon_dtrtri_lower_guarded(n, 0, L, n, W, n, 1e4, &c_ov) > 0);
        free(W); free(L);
    }
}

static void test_dtrtri_suite(void) {
    const int sizes[] = {1, 7, 63, 64, 128, 129, 192, 255, 256, 300, 384, 512, 513, 1024};
    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        test_dtrtri_size(sizes[si], 1);
        test_dtrtri_size(sizes[si], 0);
    }
    test_dtrtri_guards_and_errors();
}

static void check_lu_panel_residual(
    int m, int n, const double *A_orig, const double *LU, int lda, const int *ipiv,
    double rel_tol) {
    const int k_min = m < n ? m : n;
    double *PA = alloc_matrix(m, n);
    double max_a = 0.0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            const double v = A_orig[at(i, j, lda)];
            PA[at(i, j, m)] = v;
            if (fabs(v) > max_a) max_a = fabs(v);
        }
    }
    for (int i = 0; i < k_min; ++i) {
        const int p = ipiv[i];
        CHECK(p >= i && p < m);
        if (p != i) {
            for (int j = 0; j < n; ++j) {
                const double tmp = PA[at(i, j, m)];
                PA[at(i, j, m)] = PA[at(p, j, m)];
                PA[at(p, j, m)] = tmp;
            }
        }
    }
    double max_err = 0.0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            const int lim = (i < j ? i : j) + 1;
            const int k_end = lim < k_min ? lim : k_min;
            double sum = 0.0;
            for (int k = 0; k < k_end; ++k) {
                const double l_ik = (i == k) ? 1.0 : LU[at(i, k, lda)];
                const double u_kj = LU[at(k, j, lda)];
                sum += l_ik * u_kj;
            }
            const double diff = fabs(PA[at(i, j, m)] - sum);
            if (diff > max_err) max_err = diff;
        }
    }
    CHECK(max_a > 0.0 && max_err / (max_a * (double)k_min) <= rel_tol);
    free(PA);
}

static void test_fp32_panel_lu_case(int m, int n, int lda, double scale) {
    const int k_min = m < n ? m : n;
    double *A = alloc_matrix(lda, n);
    double *orig = alloc_matrix(lda, n);
    int *ipiv = (int *)malloc((size_t)k_min * sizeof(int));
    CHECK(ipiv != NULL);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < lda; ++i) {
            if (i < m) {
                double v = sample(i, j) * 16.0;
                if (i == j) v += (j % 2 == 0) ? 2.5 : -2.5;
                A[at(i, j, lda)] = v * scale;
            } else {
                A[at(i, j, lda)] = canary(i, j);
            }
        }
    }
    memcpy(orig, A, (size_t)lda * (size_t)n * sizeof(double));
    for (int i = 0; i < k_min; ++i) ipiv[i] = -777;

    const int rc = ozaki_sme_neon_dgetrf_panel_fp32_guarded(m, n, A, lda, ipiv);
    CHECK(rc == 0);
    for (int j = 0; j < n; ++j) {
        for (int i = m; i < lda; ++i) {
            check_canary(A + at(i, j, lda), i, j);
        }
    }
    check_lu_panel_residual(m, n, orig, A, lda, ipiv, 5e-6);
    free(ipiv); free(orig); free(A);
}

static void test_fp32_panel_chol_case(int n, int lda, double scale) {
    double *A = alloc_matrix(lda, n);
    double *orig = alloc_matrix(lda, n);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < lda; ++i) {
            if (i < j || i >= n) {
                A[at(i, j, lda)] = canary(i, j);
            } else if (i == j) {
                A[at(i, j, lda)] = (4.0 + 0.01 * (double)(i % 17)) * scale;
            } else {
                A[at(i, j, lda)] = sample(i, j) * 2.0 * scale;
            }
        }
    }
    memcpy(orig, A, (size_t)lda * (size_t)n * sizeof(double));
    const int rc = ozaki_sme_neon_dpotrf_panel_fp32_guarded(n, A, lda);
    CHECK(rc == 0);
    /* Verify strict upper triangle & padding canaries bit-exact untouched. */
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < lda; ++i) {
            if (i < j || i >= n) check_canary(A + at(i, j, lda), i, j);
        }
    }
    /* Verify lower triangle residual ||A_low - L*L^T|| / (||A|| * n) <= 5e-6. */
    double max_a = 0.0, max_err = 0.0;
    for (int j = 0; j < n; ++j) {
        for (int i = j; i < n; ++i) {
            const double aij = orig[at(i, j, lda)];
            if (fabs(aij) > max_a) max_a = fabs(aij);
            double sum = 0.0;
            for (int k = 0; k <= j; ++k) {
                sum += A[at(i, k, lda)] * A[at(j, k, lda)];
            }
            const double diff = fabs(aij - sum);
            if (diff > max_err) max_err = diff;
        }
    }
    CHECK(max_a > 0.0 && max_err / (max_a * (double)n) <= 5e-6);
    free(orig); free(A);
}

static void test_fp32_panel_guarded_suite(void) {
    /* 1. Validation & zero-dim cases */
    {
        double a[4] = {2.0, 1.0, 1.0, 3.0};
        int ip[2] = {9, 9};
        CHECK(ozaki_sme_neon_dgetrf_panel_fp32_guarded(-1, 2, a, 2, ip) == -1);
        CHECK(ozaki_sme_neon_dgetrf_panel_fp32_guarded(2, 2, a, 1, ip) == -1);
        CHECK(ozaki_sme_neon_dgetrf_panel_fp32_guarded(2, 2, a, 2, (int *)a) == -1);
        CHECK(ozaki_sme_neon_dgetrf_panel_fp32_guarded(0, 2, NULL, 0, NULL) == 0);
        CHECK(ozaki_sme_neon_dpotrf_panel_fp32_guarded(-1, a, 2) == -1);
        CHECK(ozaki_sme_neon_dpotrf_panel_fp32_guarded(2, a, 1) == -1);
        CHECK(ozaki_sme_neon_dpotrf_panel_fp32_guarded(0, NULL, 0) == 0);
    }

    /* 2. Normal LU panels: small, tall-skinny, square, wide, power-of-2 lda */
    test_fp32_panel_lu_case(37, 29, 41, 1.0);
    test_fp32_panel_lu_case(193, 193, 199, 1.0);
    test_fp32_panel_lu_case(97, 193, 103, 1.0);
    test_fp32_panel_lu_case(1057, 197, 1088, 1.0);
    test_fp32_panel_lu_case(512, 128, 1024, 1.0);

    /* 3. Extreme-exponent LU & Cholesky panels (1e+150 and 1e-150!) */
    test_fp32_panel_lu_case(193, 129, 200, 1e+150);
    test_fp32_panel_lu_case(193, 129, 200, 1e-150);
    test_fp32_panel_chol_case(137, 144, 1.0);
    test_fp32_panel_chol_case(137, 144, 1e+150);
    test_fp32_panel_chol_case(137, 144, 1e-150);

    /* 4. Wide-range rejection (1e+40 + 1e-40 -> exp diff ~266 > 96): A & ipiv untouched! */
    {
        const int m = 160, n = 96, lda = 168;
        double *A = alloc_matrix(lda, n);
        double *orig = alloc_matrix(lda, n);
        int ipiv[96], ipiv_orig[96];
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < lda; ++i) {
                if (i >= m) {
                    A[at(i, j, lda)] = canary(i, j);
                } else {
                    const double s = ((i + j) % 2 == 0) ? 1e+40 : 1e-40;
                    A[at(i, j, lda)] = ((i == j ? 2.5 : sample(i, j) * 4.0) + 0.1) * s;
                }
            }
        }
        for (int i = 0; i < n; ++i) ipiv[i] = ipiv_orig[i] = 1234 + i;
        memcpy(orig, A, (size_t)lda * (size_t)n * sizeof(double));
        CHECK(ozaki_sme_neon_dgetrf_panel_fp32_guarded(m, n, A, lda, ipiv) > 0);
        CHECK(memcmp(A, orig, (size_t)lda * (size_t)n * sizeof(double)) == 0);
        CHECK(memcmp(ipiv, ipiv_orig, sizeof(ipiv)) == 0);

        /* Same wide-range rejection for Cholesky */
        double *C = alloc_matrix(128, 128);
        double *C_orig = alloc_matrix(128, 128);
        for (int j = 0; j < 128; ++j) {
            for (int i = 0; i < 128; ++i) {
                if (i < j) C[at(i, j, 128)] = canary(i, j);
                else if (i == j) C[at(i, j, 128)] = (i % 2 == 0) ? 4e+40 : 4e-40;
                else C[at(i, j, 128)] = 0.0;
            }
        }
        memcpy(C_orig, C, 128u * 128u * sizeof(double));
        CHECK(ozaki_sme_neon_dpotrf_panel_fp32_guarded(128, C, 128) > 0);
        CHECK(memcmp(C, C_orig, 128u * 128u * sizeof(double)) == 0);
        free(C_orig); free(C); free(orig); free(A);
    }

    /* 5. Singular (zero column), NaN, Inf, non-SPD rejection: A & ipiv untouched! */
    {
        const int m = 128, n = 96, lda = 136;
        double *A = alloc_matrix(lda, n);
        double *orig = alloc_matrix(lda, n);
        int ipiv[96], ipiv_orig[96];
        for (int mode = 0; mode < 4; ++mode) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < lda; ++i) {
                    if (i >= m) A[at(i, j, lda)] = canary(i, j);
                    else A[at(i, j, lda)] = (i == j ? 3.0 : sample(i, j) * 4.0);
                }
            }
            if (mode == 0) {
                for (int i = 0; i < m; ++i) A[at(i, 45, lda)] = 0.0; /* singular zero col */
            } else if (mode == 1) {
                A[at(73, 40, lda)] = NAN;
            } else if (mode == 2) {
                A[at(11, 80, lda)] = INFINITY;
            } else {
                for (int j = 0; j < n; ++j) {
                    for (int i = 0; i < m; ++i) A[at(i, j, lda)] = 0.0; /* all-zero panel */
                }
            }
            for (int i = 0; i < n; ++i) ipiv[i] = ipiv_orig[i] = 500 + i;
            memcpy(orig, A, (size_t)lda * (size_t)n * sizeof(double));
            CHECK(ozaki_sme_neon_dgetrf_panel_fp32_guarded(m, n, A, lda, ipiv) > 0);
            CHECK(memcmp(A, orig, (size_t)lda * (size_t)n * sizeof(double)) == 0);
            CHECK(memcmp(ipiv, ipiv_orig, sizeof(ipiv)) == 0);
        }

        /* Cholesky non-SPD / NaN / Inf rejection preserves upper NaN canaries & lower entries. */
        double *C = alloc_matrix(96, 96);
        double *C_orig = alloc_matrix(96, 96);
        const double bad_v[3] = {-1.0, NAN, INFINITY};
        for (int bi = 0; bi < 3; ++bi) {
            for (int j = 0; j < 96; ++j) {
                for (int i = 0; i < 96; ++i) {
                    if (i < j) C[at(i, j, 96)] = canary(i, j);
                    else if (i == j) C[at(i, j, 96)] = 4.0;
                    else C[at(i, j, 96)] = sample(i, j);
                }
            }
            C[at(70, 70, 96)] = bad_v[bi];
            memcpy(C_orig, C, 96u * 96u * sizeof(double));
            CHECK(ozaki_sme_neon_dpotrf_panel_fp32_guarded(96, C, 96) > 0);
            CHECK(memcmp(C, C_orig, 96u * 96u * sizeof(double)) == 0);
        }
        free(C_orig); free(C); free(orig); free(A);
    }
}

int main(void) {
    test_dtrtri_suite();
    test_fp32_panel_guarded_suite();
    if (!ozaki_cpu_sme_neon_available()) {
        test_unsupported();
    } else {
        test_preflight();
        for (size_t i = 0; i < sizeof(trsm_cases) / sizeof(trsm_cases[0]); ++i) {
            test_trsm(trsm_cases[i], 193, 69, 0);
            test_trsm(trsm_cases[i], 131, 1, 0);
        }
        test_trsm(trsm_cases[2], 193, 73, 1);
        /* Exercise blocked/recursive SME+NEON paths with non-multiple dimensions and canaries. */
        test_trsm(trsm_cases[0], 197, 3077, 0);
        test_trsm(trsm_cases[0], 261, 4357, 0);
        /* Exercise conflict-free slab-packed TRSM with power-of-2 ldl=ldb=2048 & NaN upper canaries. */
        {
            const int m = 160, n = 1152, ld = 2048;
            double *L = alloc_matrix(ld, m);
            double *B = alloc_matrix(ld, n);
            double *ref = alloc_matrix(m, n);
            for (int j = 0; j < m; ++j) {
                for (int i = 0; i < ld; ++i) {
                    L[at(i, j, ld)] = (i <= j || i >= m) ? canary(i, j) : sample(i, j);
                }
            }
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < ld; ++i) {
                    if (i < m) {
                        const double v = sample(j, i);
                        B[at(i, j, ld)] = v;
                        ref[at(i, j, m)] = v;
                    } else {
                        B[at(i, j, ld)] = canary(i, j + 1000);
                    }
                }
            }
            CHECK(ozaki_cpu_neon_trsm_left_lower_unit(m, n, L, ld, ref, m) == 0);
            CHECK(ozaki_sme_neon_trsm_left_lower_unit(m, n, L, ld, B, ld) == 0);
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < m; ++i) {
                    CHECK(fabs(B[at(i, j, ld)] - ref[at(i, j, m)]) <= 2e-12);
                }
                check_canary(B + at(m, j, ld), m, j + 1000);
            }
            free(ref); free(B); free(L);
        }
        test_trsm(trsm_cases[2], 261, 2053, 0);
        test_trsm(trsm_cases[2], 261, 2053, 1);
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
    printf("SME solver primitives: %d passed, %d failed\n", checks - failures, failures);
    return failures != 0;
}
