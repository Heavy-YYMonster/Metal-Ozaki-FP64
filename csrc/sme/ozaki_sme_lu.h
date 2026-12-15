#ifndef OZAKI_SME_LU_H
#define OZAKI_SME_LU_H

#include "ozaki_sme_util.h"

/* The four LU leaves share bitwise permutations. Width is the constant
 * sizeof(*column), at most one interleaved complex number. Planar FP32
 * applies each permutation to both planes before advancing the pivot. */
static inline void sme_swap_entry(unsigned char *col, size_t i, size_t p, size_t width) {
    unsigned char tmp[2 * sizeof(double)];
    memcpy(tmp, col + i * width, width);
    memcpy(col + i * width, col + p * width, width);
    memcpy(col + p * width, tmp, width);
}

/* Apply a new pivot only to columns in the current block. */
static inline void sme_lu_swap_rows(void *data, void *imag, size_t ld, size_t width,
                                    int first, int end, int j, int pivot) {
    if (j == pivot) return;
    for (int c = first; c < end; ++c) {
        const size_t off = (size_t)c * ld * width;
        sme_swap_entry((unsigned char *)data + off, j, pivot, width);
        if (imag) sme_swap_entry((unsigned char *)imag + off, j, pivot, width);
    }
}

/* Replay a finished block's pivots in order on an outside column. */
static inline void sme_lu_pivot_column(void *col, void *imag, size_t width,
                                       int first, int end, const int *ipiv) {
    for (int j = first; j < end; ++j) {
        const int pivot = ipiv[j];
        if (pivot == j) continue;
        sme_swap_entry(col, j, pivot, width);
        if (imag) sme_swap_entry(imag, j, pivot, width);
    }
}

/* The serial leaf owns both full ranges. Team workers own disjoint
 * contiguous slices of the columns on each side of the block. */
typedef struct { sme_range left, right; } sme_lu_columns;

static inline sme_lu_columns sme_lu_partition(int n, int first, int end, int tid, int nt) {
    if (nt == 1) return (sme_lu_columns){{0, first}, {end, n}};
    const sme_range left = sme_partition(first, tid, nt);
    const sme_range right = sme_partition(n - end, tid, nt);
    return (sme_lu_columns){left, {end + right.first, end + right.end}};
}

#endif
