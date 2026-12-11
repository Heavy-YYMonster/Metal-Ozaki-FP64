#ifndef OZAKI_CPU_BLAS_H
#define OZAKI_CPU_BLAS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * CBLAS-compatible integer constants for order / transpose parameters.
 * Matches ozaki_order_t / ozaki_transpose_t in ozaki.h (and CBLAS_ORDER /
 * CBLAS_TRANSPOSE) without colliding with enum enumerators regardless of
 * header include order.
 */
#define OZAKI_CPU_ROW_MAJOR 101
#define OZAKI_CPU_COL_MAJOR 102
#define OZAKI_CPU_NO_TRANS  111
#define OZAKI_CPU_TRANS     112

typedef enum {
    OZAKI_BACKEND_AUTO           = 0,
    OZAKI_BACKEND_METAL          = 1,
    OZAKI_BACKEND_CPU_NEON       = 2, /* Minimal pure-C11 fallback + GCD-parallel laswp */
    OZAKI_BACKEND_ACCELERATE     = 3, /* Direct-dlsym Apple Accelerate (AMX/SME) */
    OZAKI_BACKEND_OPENBLAS       = 4, /* Dynamic LP64 OpenBLAS via dlopen */
    OZAKI_BACKEND_HYBRID_GPU_CPU = 5, /* Reserved for hybrid GPU+CPU split execution */
    OZAKI_BACKEND_CPU_SME_NEON   = 6  /* Native real FP64 SME/NEON CPU backend */
} ozaki_backend_t;

typedef enum {
    OZAKI_PRECISION_NONE          = 0,
    OZAKI_PRECISION_EMULATED_INT8 = 1, /* Metal Ozaki-II */
    OZAKI_PRECISION_NATIVE_FP64   = 2  /* Native FP64 CPU backends */
} ozaki_precision_semantics_t;

/* ============================================================================
 * CPU Backend Discovery & Option A Auto-Resolution
 *
 * Option A tiered CPU resolution (ozaki_cpu_resolve_auto_backend):
 *   1. Dynamic LP64 OpenBLAS (requires LAPACK symbols when need_lapack != 0)
 *   2. Direct-dlsym Apple Accelerate
 *   3. Minimal pure-C11 fallback (OZAKI_BACKEND_CPU_NEON) + one-time stderr hint
 * ============================================================================ */

/* Effective process CPU worker budget, including an explicit thread override.
 * INT_MAX indicates that the host has no automatically detected ceiling. */
int ozaki_cpu_resource_thread_budget(void);

void ozaki_cpu_set_openblas_path(const char *path);
const char *ozaki_cpu_openblas_resolved_path(void);
int ozaki_cpu_openblas_has_lapack(void);
int ozaki_cpu_resolve_auto_backend(int need_lapack);

/* ZGEMM discovery requires the selected provider's LP64 complex GEMM symbol. */
int ozaki_cpu_openblas_has_zgemm(void);
int ozaki_cpu_accelerate_has_zgemm(void);
int ozaki_cpu_resolve_auto_zgemm_backend(void);

/* ============================================================================
 * CPU BLAS Level-3 DGEMM & Scaling Backends
 *
 * Conventions:
 * - order:   101 (RowMajor / OZAKI_CPU_ROW_MAJOR) or 102 (ColMajor / OZAKI_CPU_COL_MAJOR)
 * - trans_a: 111 (NoTrans  / OZAKI_CPU_NO_TRANS)  or 112 (Trans    / OZAKI_CPU_TRANS)
 * - trans_b: 111 (NoTrans  / OZAKI_CPU_NO_TRANS)  or 112 (Trans    / OZAKI_CPU_TRANS)
 * - M == 0 || N == 0: immediate no-op (returns 0 without touching A, B, C).
 * - alpha == 0.0 || K == 0: skips A and B completely; scales C <- beta * C0.
 * - beta == 0.0: overwrites C without reading C0 (safe for NaN-poisoned C0).
 * - Return value: 0 on success, -1 on invalid arguments or unavailable backend.
 * ============================================================================ */

int ozaki_cpu_neon_scale_c(
    int order, int M, int N,
    double beta, double *C, int ldc);

int ozaki_cpu_neon_dgemm(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc);

int ozaki_cpu_accelerate_available(void);

int ozaki_cpu_accelerate_dgemm(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc);

int ozaki_cpu_openblas_available(void);

int ozaki_cpu_openblas_dgemm(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc);

/* Availability requires FP64 SME and a 64-byte streaming vector length.
 * Configuration outputs are optional. Querying them does not start workers. */
int ozaki_cpu_sme_neon_available(void);
int ozaki_cpu_sme_neon_get_config(int *svl_bytes, int *sme_threads, int *neon_threads);

/* An unavailable SME/NEON backend returns -1 before modifying C. */
int ozaki_cpu_sme_neon_dgemm(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc);

/* ============================================================================
 * CPU Solver Panel & Triangular Primitives (ColMajor, native IEEE-754 FP64)
 *
 * Pivot convention (shared by all CPU backends):
 * - ipiv stores 0-based row indices: for step j in [0, min(m, n)),
 *   row j was interchanged with row ipiv[j] (j <= ipiv[j] < m).
 * - laswp(n, A, lda, k1, k2, ipiv) applies row swaps over the 0-based
 *   half-open range [k1, k2): for i = k1, k1 + 1, ..., k2 - 1, row i is
 *   swapped with row ipiv[i] across all n columns (0 <= ipiv[i] < lda).
 * - getrf_panel returns:
 *     0  on success,
 *    >0  (1-based index info = j + 1) if U(j, j) == 0.0 (factorization completes),
 *    <0  on invalid arguments or unavailable backend.
 * - potrf_lower returns:
 *     0  on success,
 *    >0  (1-based index info = j + 1) if leading minor j + 1 is not SPD
 *        (diagonal <= 0.0 or NaN),
 *    <0  on invalid arguments or unavailable backend.
 * - potrf_lower and syrk_lower NEVER read or modify the strict upper triangle (i < j).
 * - syrk_lower with beta == 0.0 NEVER reads the lower triangle of C.
 * ============================================================================ */

/* Pure C11 minimal fallback + GCD-parallel laswp (zero external BLAS dependency) */
int ozaki_cpu_neon_getrf_panel(int m, int n, double *A, int lda, int *ipiv);
int ozaki_cpu_neon_laswp(int n, double *A, int lda, int k1, int k2, const int *ipiv);
int ozaki_cpu_neon_trsm_left_lower_unit(int m, int n, const double *L, int ldl, double *B, int ldb);
int ozaki_cpu_neon_trsm_left_upper(int m, int n, const double *U, int ldu, double *B, int ldb);
int ozaki_cpu_neon_potrf_lower(int n, double *A, int lda);
int ozaki_cpu_neon_trsm_right_lower_trans(int m, int n, const double *L, int ldl, double *B, int ldb);
int ozaki_cpu_neon_trsm_left_lower_notrans(int m, int n, const double *L, int ldl, double *B, int ldb);
int ozaki_cpu_neon_trsm_left_lower_trans(int m, int n, const double *L, int ldl, double *B, int ldb);
int ozaki_cpu_neon_syrk_lower(
    int n, int k,
    double alpha, const double *A, int lda,
    double beta, double *C, int ldc);

/* Direct dlsym Accelerate NEWLAPACK variants */
int ozaki_accel_getrf_panel(int m, int n, double *A, int lda, int *ipiv);
int ozaki_accel_laswp(int n, double *A, int lda, int k1, int k2, const int *ipiv);
int ozaki_accel_trsm_left_lower_unit(int m, int n, const double *L, int ldl, double *B, int ldb);
int ozaki_accel_trsm_left_upper(int m, int n, const double *U, int ldu, double *B, int ldb);
int ozaki_accel_potrf_lower(int n, double *A, int lda);
int ozaki_accel_trsm_right_lower_trans(int m, int n, const double *L, int ldl, double *B, int ldb);
int ozaki_accel_trsm_left_lower_notrans(int m, int n, const double *L, int ldl, double *B, int ldb);
int ozaki_accel_trsm_left_lower_trans(int m, int n, const double *L, int ldl, double *B, int ldb);
int ozaki_accel_syrk_lower(
    int n, int k,
    double alpha, const double *A, int lda,
    double beta, double *C, int ldc);

/* Dynamic LP64 OpenBLAS variants */
int ozaki_openblas_getrf_panel(int m, int n, double *A, int lda, int *ipiv);
int ozaki_openblas_laswp(int n, double *A, int lda, int k1, int k2, const int *ipiv);
int ozaki_openblas_trsm_left_lower_unit(int m, int n, const double *L, int ldl, double *B, int ldb);
int ozaki_openblas_trsm_left_upper(int m, int n, const double *U, int ldu, double *B, int ldb);
int ozaki_openblas_potrf_lower(int n, double *A, int lda);
int ozaki_openblas_trsm_right_lower_trans(int m, int n, const double *L, int ldl, double *B, int ldb);
int ozaki_openblas_trsm_left_lower_notrans(int m, int n, const double *L, int ldl, double *B, int ldb);
int ozaki_openblas_trsm_left_lower_trans(int m, int n, const double *L, int ldl, double *B, int ldb);
int ozaki_openblas_syrk_lower(
    int n, int k,
    double alpha, const double *A, int lda,
    double beta, double *C, int ldc);

/* SME/NEON solver primitives */
int ozaki_sme_neon_getrf_panel(int m, int n, double *A, int lda, int *ipiv);
int ozaki_sme_neon_laswp(int n, double *A, int lda, int k1, int k2, const int *ipiv);
int ozaki_sme_neon_trsm_left_lower_unit(int m, int n, const double *L, int ldl, double *B, int ldb);
int ozaki_sme_neon_trsm_left_upper(int m, int n, const double *U, int ldu, double *B, int ldb);
int ozaki_sme_neon_potrf_lower(int n, double *A, int lda);
int ozaki_sme_neon_trsm_right_lower_trans(int m, int n, const double *L, int ldl, double *B, int ldb);
int ozaki_sme_neon_trsm_left_lower_notrans(int m, int n, const double *L, int ldl, double *B, int ldb);
int ozaki_sme_neon_trsm_left_lower_trans(int m, int n, const double *L, int ldl, double *B, int ldb);
int ozaki_sme_neon_syrk_lower(
    int n, int k,
    double alpha, const double *A, int lda,
    double beta, double *C, int ldc);

#ifdef __cplusplus
}
#endif

#endif /* OZAKI_CPU_BLAS_H */
