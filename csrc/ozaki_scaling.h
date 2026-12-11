#ifndef OZAKI_SCALING_H
#define OZAKI_SCALING_H

#include "ozaki.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Shared by the C reference and the host finalization of Metal scaling. */
double ozaki_scaling_log2_budget(const ozaki_moduli_table_t *table);
int32_t ozaki_fast_shift_vector(int K, const double *x, size_t stride, double log2_budget);

/* Internal entry for callers that have already validated all inputs and dimensions. */
int ozaki_compute_shifts_finite(int M, int N, int K, const double *A, const double *B,
                                const ozaki_moduli_table_t *table, ozaki_scale_mode_t scale_mode,
                                int32_t *mu, int32_t *nu);

/* Strided internal entry for callers that have already validated all inputs and dimensions.
 * Logical A[i, k] = A[i * a_row_stride + k * a_col_stride],
 * Logical B[k, j] = B[k * b_row_stride + j * b_col_stride]. */
int ozaki_compute_shifts_strided_finite(
    int M, int N, int K,
    const double *A, size_t a_row_stride, size_t a_col_stride,
    const double *B, size_t b_row_stride, size_t b_col_stride,
    const ozaki_moduli_table_t *table, ozaki_scale_mode_t scale_mode,
    int32_t *mu, int32_t *nu);

/* Peak requested bytes of CPU shift scratch. SIZE_MAX indicates overflow. */
size_t ozaki_compute_shifts_workspace_bytes(int M, int N, int K, ozaki_scale_mode_t scale_mode);

/* U contains exact row-major uint64_t coarse dot products. */
void ozaki_accu_shifts_from_bound(int M, int N, const uint64_t *U,
                                 const int32_t *alpha, const int32_t *beta,
                                 double log2_budget, int32_t *mu, int32_t *nu);

/* U contains exact non-negative row-major int32_t coarse dot products (K <= 65536). */
void ozaki_accu_shifts_from_bound_i32(int M, int N, const int32_t *U,
                                      const int32_t *alpha, const int32_t *beta,
                                      double log2_budget, int32_t *mu, int32_t *nu);

#ifdef __cplusplus
}
#endif

#endif
