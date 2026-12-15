#ifndef OZAKI_ORACLE_GEMM_H
#define OZAKI_ORACLE_GEMM_H

/* Private to the test references. A is packed by logical row, B by
 * logical column. The two Gaussian images occupy adjacent planes. */
#include "ozaki_oracle.h"
#include "ozaki_blas_layout.h"
#include "ozaki_matrix_span.h"
#include <math.h>
#include <stdlib.h>

static inline oz_blas_layout gemm_views(int order, int ta, int tb,
                                       int m, int n, int k, int lda, int ldb, int ldc) {
    return (oz_blas_layout){
        oz_blas_view(order, ta, m, k, lda),
        oz_blas_view(order, tb, k, n, ldb),
        oz_blas_view(order, OZAKI_NO_TRANS, m, n, ldc)
    };
}

static inline size_t physical_stride(oz_blas_matrix v) {
    return v.row > v.col ? v.row : v.col;
}

static inline bool view_span(oz_blas_matrix v, size_t elem, size_t *bytes) {
    return ozaki_matrix_span_bytes(v.count, v.width, physical_stride(v), elem, bytes);
}

/* Only active slices conflict. Overlap confined to padding is legal. */
static inline bool valid_input(const void *a, oz_blas_matrix view, const void *c,
                               oz_blas_matrix out, size_t c_bytes, size_t elem) {
    size_t bytes;
    return a && view_span(view, elem, &bytes) &&
           !ozaki_matrices_overlap_strided(c, out.count, out.width, physical_stride(out), c_bytes,
                                          a, view.count, view.width, physical_stride(view), bytes, elem);
}

static inline bool valid_quantized_modes(ozaki_scale_mode_t scale, ozaki_crt_mode_t crt,
                                         int k_block) {
    return k_block >= 0 && (scale == OZAKI_SCALE_FAST || scale == OZAKI_SCALE_ACCU) &&
           (crt == OZAKI_CRT_EXACT_INT || crt == OZAKI_CRT_LIMB16);
}

typedef struct {
    int32_t *mu, *nu;
    int8_t *a, *b;
    uint8_t *rem;
} oracle_planes;

static inline bool planes_fit(size_t m, size_t n, size_t k, size_t count) {
    const size_t limit = SIZE_MAX / count;
    return m <= limit / k && n <= limit / k && m <= limit / n;
}

static inline bool allocate_planes(oracle_planes *p, size_t m, size_t n, size_t k, int count) {
    p->mu = calloc(m, sizeof(*p->mu));
    p->nu = calloc(n, sizeof(*p->nu));
    p->a = calloc(m * k, count);
    p->b = calloc(n * k, count);
    p->rem = calloc(m * n, count);
    return p->mu && p->nu && p->a && p->b && p->rem;
}

static inline void free_planes(oracle_planes *p) {
    free(p->mu);
    free(p->nu);
    free(p->a);
    free(p->b);
    free(p->rem);
}

/* (-128)*(-128) fits at most 131071 times in one signed 32-bit block. */
enum { MAX_SAFE_K_BLOCK = 131071 };

static inline void multiply_planes(
    const oracle_planes *p, const ozaki_moduli_table_t *tbl, int images,
    size_t m, size_t n, size_t k, int k_block) {
    if (!k_block) k_block = 65536;
    if (k_block > MAX_SAFE_K_BLOCK) k_block = MAX_SAFE_K_BLOCK;
    for (int plane = 0; plane < images * tbl->s; ++plane) {
        const int t = plane / images;
        const uint16_t mod = tbl->m[t];
        const uint64_t recip = tbl->barrett_recip[t];
        for (size_t i = 0; i < m; ++i) {
            const int8_t *a = p->a + (plane * m + i) * k;
            for (size_t j = 0; j < n; ++j) {
                const int8_t *b = p->b + (plane * n + j) * k;
                uint8_t rem = 0;
                for (size_t l = 0; l < k;) {
                    size_t end = l + k_block;
                    if (end > k) end = k;
                    int32_t sum = 0;
                    for (; l < end; ++l) sum += (int32_t)a[l] * b[l];
                    uint8_t part = ozaki_barrett_mod_i32(sum, mod, recip);
                    rem = ozaki_barrett_mod_i32(rem + part, mod, recip);
                }
                p->rem[(plane * m + i) * n + j] = rem;
            }
        }
    }
}

#ifdef OZAKI_HAVE_MPFR
#include <mpfr.h>

/* Every nonzero binary64 has support inside [e-53,e), e from frexp.
 * Carries and cancellation are covered by adding the ranges of the
 * factors, then allowing for the total number of summands. */
typedef struct { int lo, hi; } bit_range;
static const bit_range empty_range = {10000, -10000};

static inline void include_value(bit_range *r, double x) {
    if (x == 0.0 || !isfinite(x)) return;
    int e;
    frexp(x, &e);
    if (e - 53 < r->lo) r->lo = e - 53;
    if (e > r->hi) r->hi = e;
}

static inline bit_range product_range(bit_range x, bit_range y) {
    if (x.lo >= x.hi || y.lo >= y.hi) return empty_range;
    return (bit_range){x.lo + y.lo, x.hi + y.hi};
}

static inline bit_range union_range(bit_range x, bit_range y) {
    return (bit_range){x.lo < y.lo ? x.lo : y.lo, x.hi > y.hi ? x.hi : y.hi};
}

static inline int working_precision(int base, bit_range r, int extra) {
    /* Even three binary64 factors with widely separated exponents fit
     * well inside the earlier 8192/16384 bit caps. */
    const int needed = r.hi - r.lo + extra;
    return base > needed ? base : needed;
}
#endif
#endif
