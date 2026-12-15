// Link this executable against the actual BLAS provider, then run it with
// the corresponding interposer. The scalar reference is independent of BLAS.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
extern void scipy_cblas_dgemm(int order, int trans_a, int trans_b, int m, int n, int k,
                              double alpha, const double *a, int lda,
                              const double *b, int ldb, double beta, double *c, int ldc);
#endif

static double check_case(int m, int n, int k, double alpha, double beta) {
    double *a = malloc((size_t)m * k * sizeof(*a));
    double *b = malloc((size_t)k * n * sizeof(*b));
    double *c = malloc((size_t)m * n * sizeof(*c));
    double *initial = malloc((size_t)m * n * sizeof(*initial));
    if (!a || !b || !c || !initial) exit(EXIT_FAILURE);

#ifdef ACCELERATE_NEW_LAPACK
    for (int i = 0; i < m * k; i++) a[i] = sin(0.013 * (i + 1));
    for (int i = 0; i < k * n; i++) b[i] = cos(0.017 * (i + 2));
    for (int i = 0; i < m * n; i++) c[i] = initial[i] = 0.25 * sin(0.019 * (i + 3));
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                m, n, k, alpha, a, k, b, n, beta, c, n);
#else
    for (int i = 0; i < m * k; i++) a[i] = sin(0.011 * (i + 1));
    for (int i = 0; i < k * n; i++) b[i] = cos(0.015 * (i + 2));
    for (int i = 0; i < m * n; i++) c[i] = initial[i] = 0.5 * cos(0.021 * (i + 3));
    scipy_cblas_dgemm(101, 111, 111, m, n, k, alpha, a, k, b, n, beta, c, n);
#endif

    double num = 0.0, den = 0.0;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double acc = 0.0;
            for (int t = 0; t < k; t++) acc += a[i * k + t] * b[t * n + j];
            double ref = alpha * acc + beta * initial[i * n + j];
            double d = c[i * n + j] - ref;
            num += d * d;
            den += ref * ref;
        }
    }
    free(a);
    free(b);
    free(c);
    free(initial);
    return sqrt(num) / sqrt(den);
}

int main(void) {
#ifdef ACCELERATE_NEW_LAPACK
    double err_lg = check_case(96, 72, 80, 1.25, -0.5);
    double err_sm = check_case(12, 12, 12, 1.0, 0.25);
#else
    double err_lg = check_case(96, 72, 80, 1.0, 0.0);
    double err_sm = check_case(12, 12, 12, 1.5, -0.25);
#endif
    printf("{\"err_lg\": %.16e, \"err_sm\": %.16e}\n", err_lg, err_sm);
    return 0;
}
