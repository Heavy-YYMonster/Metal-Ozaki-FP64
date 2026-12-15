#ifndef OZAKI_BLAS_LAYOUT_H
#define OZAKI_BLAS_LAYOUT_H

#include "ozaki_zgemm.h"
#include <stdbool.h>
#include <string.h>

/* Logical rows and columns, including transpose. Physical count/width
 * are used when checking active-byte overlap in a BLAS view. */
typedef struct {
    size_t row, col;
    int count, width;
} oz_blas_matrix;

typedef struct {
    oz_blas_matrix a, b, c;
} oz_blas_layout;

static inline oz_blas_matrix oz_blas_view(
    int order, int trans, int rows, int cols, int ld) {
    bool row_major = (order == OZAKI_ROW_MAJOR) == (trans == OZAKI_NO_TRANS);
    if (row_major) return (oz_blas_matrix){(size_t)ld, 1, rows, cols};
    return (oz_blas_matrix){1, (size_t)ld, cols, rows};
}

static inline bool oz_blas_op(int trans, bool is_complex) {
    return trans == OZAKI_NO_TRANS || trans == OZAKI_TRANS ||
           (is_complex && trans == OZAKI_CONJ_TRANS);
}

static inline bool oz_blas_shape(
    int order, int ta, int tb, int m, int n, int k, bool is_complex) {
    return (order == OZAKI_ROW_MAJOR || order == OZAKI_COL_MAJOR) &&
           oz_blas_op(ta, is_complex) && oz_blas_op(tb, is_complex) &&
           m >= 0 && n >= 0 && k >= 0;
}

/* Called after validating shape and excluding M=0 or N=0. A and B need
 * not be valid when K or alpha is zero. */
static inline bool oz_blas_strides(
    int order, int ta, int tb, int m, int n, int k,
    int lda, int ldb, int ldc, bool active, oz_blas_layout *layout) {
    layout->a = oz_blas_view(order, ta, m, k, lda);
    layout->b = oz_blas_view(order, tb, k, n, ldb);
    layout->c = oz_blas_view(order, OZAKI_NO_TRANS, m, n, ldc);
    return ldc >= layout->c.width &&
           (!active || (lda >= layout->a.width && ldb >= layout->b.width));
}

/* beta == 0 must not read C, even when C holds NaN. */
static inline void oz_d_scale_vector(int n, double beta, double *x) {
    if (beta == 0.0) {
        memset(x, 0, (size_t)n * sizeof(*x));
    } else {
        for (int i = 0; i < n; ++i) x[i] *= beta;
    }
}

static inline void oz_d_scale_c(oz_blas_matrix view, double beta, double *c, int ldc) {
    if (beta == 1.0) return;
    for (int i = 0; i < view.count; ++i) {
        oz_d_scale_vector(view.width, beta, c + (size_t)i * ldc);
    }
}

static inline void oz_d_scale_lower(int n, double beta, double *c, int ldc) {
    if (beta == 1.0) return;
    for (int j = 0; j < n; ++j) {
        oz_d_scale_vector(n - j, beta, c + (size_t)j * ldc + j);
    }
}

/* Pure real or imaginary factors must not produce spurious 0 * Inf. */
static inline ozaki_complex64_t oz_z_mul(ozaki_complex64_t a, ozaki_complex64_t b) {
    if (a.im == 0.0) {
        if (a.re == 1.0) return b;
        if (a.re == -1.0) return (ozaki_complex64_t){-b.re, -b.im};
        return (ozaki_complex64_t){a.re * b.re, a.re * b.im};
    }
    if (a.re == 0.0) return (ozaki_complex64_t){-a.im * b.im, a.im * b.re};
    return (ozaki_complex64_t){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

static inline void oz_z_scale_c(
    int order, int m, int n, ozaki_complex64_t beta, ozaki_complex64_t *c, int ldc) {
    if (beta.re == 1.0 && beta.im == 0.0) return;
    const oz_blas_matrix view = oz_blas_view(order, OZAKI_NO_TRANS, m, n, ldc);
    for (int i = 0; i < view.count; ++i) {
        ozaki_complex64_t *row = c + (size_t)i * ldc;
        if (beta.re == 0.0 && beta.im == 0.0) {
            memset(row, 0, (size_t)view.width * sizeof(*row));
        } else {
            for (int j = 0; j < view.width; ++j) row[j] = oz_z_mul(beta, row[j]);
        }
    }
}

#endif
