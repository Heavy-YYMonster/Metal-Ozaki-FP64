#ifndef OZAKI_ZSOLVER_H
#define OZAKI_ZSOLVER_H

#include "ozaki_zgemm.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Phase 6: Hybrid GPU+CPU Complex Linear Solvers (ZPOTRF/ZPOTRS, ZGETRF/ZGETRS)
 *
 * Conventions:
 * - Storage layout: ColMajor interleaved IEEE-754 binary64 complex pairs
 *   (`ozaki_complex64_t`), `lda >= max(1, m)`.
 * - ZPOTRF: Lower-triangular Hermitian positive-definite Cholesky A = L * L^H
 *   with real positive diagonal L(i,i) > 0. Strict upper triangle (i < j) is
 *   NEVER read or modified (preserved bit-for-bit without backup copies).
 *   Rejects non-real (Im(a_ii) != 0), <= 0, or NaN diagonal with exact 1-based
 *   `info > 0`.
 * - ZGETRF: General m x n LU factorization with partial pivoting P * A = L * U
 *   using LAPACK 1-norm pivot |Re(z)| + |Im(z)| and 0-based sequential `ipiv`
 *   of length min(m, n) (`k <= ipiv[k] < m`).
 * - Return values for `ozaki_metal_zpotrf` / `ozaki_metal_zgetrf`:
 *     0  on success (`*out_info == 0`),
 *    >0  exact LAPACK 1-based `info` if non-HPD / singular (`*out_info == rc`),
 *    <0  on invalid arguments (-1), OOM (-2), GPU error (-3), or explicit METAL
 *        pre-write non-finite rejection (-1, leaving A and ipiv untouched).
 * ============================================================================ */

typedef struct {
    int nb;                   /* Panel block width (0 => chip-aware adaptive default) */
    int s;                    /* Ozaki moduli count (0 => default 18 for 2M; 1..22 for 2M, 1..24 for 4M/AUTO) */
    int scale_mode;           /* OZAKI_SCALE_FAST=0 (default), OZAKI_SCALE_ACCU=1 */
    int zgemm_algo;           /* OZAKI_ZGEMM_ALGO_AUTO=0 (default), 2M=1, 4M=2 */
    int imbalance_delta_bits; /* Default 12; 0 disables 2M->4M imbalance fallback */
    int panel_backend;        /* 0=AUTO (default: SME/NEON complex primitives) | CPU_NEON=2 | CPU_SME_NEON=6 */
    int trailing_backend;     /* 0=chip-aware AUTO | METAL=1 (options_init default) | CPU_NEON=2 | CPU_SME_NEON=6 */
    int lookahead;            /* 0=serial, 1=overlap CPU next panel with GPU trailing (default 1) */
    int her_leaf;             /* Cholesky diagonal leaf size for CPU zherk (0 => adaptive default) */
    int gpu_min_trailing;     /* Finish trailing dims < threshold on CPU (default 256; <0 invalid) */
    int tile_swizzle_log2;    /* 0=auto, 1..4 explicit */
    int pad0;                 /* Reserved, must be 0 */
} ozaki_zsolver_options_t;    /* 12 ints = 48 bytes exact */

typedef struct {
    double total_ms;
    double cpu_panel_ms;
    double cpu_swap_ms;
    double cpu_trsm_ms;
    double gpu_trailing_ms;
    double cpu_diag_herk_ms;
    double lookahead_overlap_ms;
    int    trailing_gpu_calls;
    int    trailing_cpu_calls;
    int    effective_nb;
    int    actual_s;
    int    actual_panel_backend;
    int    actual_trailing_backend;
    int    fell_back_4m_calls;
    int    pad0;
} ozaki_zsolver_profile_t;    /* 7 doubles (56B) + 8 ints (32B) = 88 bytes exact */

#if defined(__cplusplus)
static_assert(sizeof(ozaki_zsolver_options_t) == 48, "ozaki_zsolver_options_t size mismatch");
static_assert(sizeof(ozaki_zsolver_profile_t) == 88, "ozaki_zsolver_profile_t size mismatch");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(ozaki_zsolver_options_t) == 48, "ozaki_zsolver_options_t size mismatch");
_Static_assert(sizeof(ozaki_zsolver_profile_t) == 88, "ozaki_zsolver_profile_t size mismatch");
#endif

/* Initialize default complex solver options (s=18 2M AUTO, FAST, METAL trailing, lookahead=1). */
void ozaki_zsolver_options_init(ozaki_zsolver_options_t *opts);

/* ============================================================================
 * Hybrid GPU+CPU Complex Solvers (ColMajor)
 * ============================================================================ */

/* In-place Lower Hermitian Cholesky factorization: A = L * L^H (ColMajor, lda >= max(1, n)).
 * Preserves strict upper triangle of A bit-for-bit.
 * Diagonal of L is strictly real positive; rejects non-real/<=0/NaN diagonal with 1-based info. */
int ozaki_metal_zpotrf(
    ozaki_metal_ctx_t *ctx,
    int n,
    ozaki_complex64_t *A, int lda,
    const ozaki_zsolver_options_t *options,
    int *out_info,
    ozaki_zsolver_profile_t *out_profile);

/* Solve A * X = B using lower Hermitian Cholesky factor L (L * L^H * X = B, ColMajor).
 * Returns 0 on success, -1 on invalid arguments. */
int ozaki_metal_zpotrs(
    int n, int nrhs,
    const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *B, int ldb);

/* In-place General Complex LU factorization with partial pivoting: P * A = L * U
 * (m x n ColMajor, lda >= max(1, m), ipiv_0based has length min(m, n)). */
int ozaki_metal_zgetrf(
    ozaki_metal_ctx_t *ctx,
    int m, int n,
    ozaki_complex64_t *A, int lda,
    int *ipiv_0based,
    const ozaki_zsolver_options_t *options,
    int *out_info,
    ozaki_zsolver_profile_t *out_profile);

/* Solve A * X = B using LU factors from ozaki_metal_zgetrf (n x n ColMajor, 0-based ipiv).
 * Returns 0 on success, -1 on invalid arguments. */
int ozaki_metal_zgetrs(
    int n, int nrhs,
    const ozaki_complex64_t *LU, int lda,
    const int *ipiv_0based,
    ozaki_complex64_t *B, int ldb);

/* ============================================================================
 * OpenBLAS-Free Complex SME/NEON Panel & Triangular Primitives (ColMajor)
 *
 * Uses `ozaki_cpu_sme_neon_dgemm` (Gauss 3M / exact 4M split) when SME is
 * available and falls back to self-contained conflict-free NEON/GCD kernels
 * on non-SME Apple Silicon (zero OpenBLAS spin-pool contention, zero Accelerate).
 * ============================================================================ */

int ozaki_sme_neon_zgemm(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc);

int ozaki_sme_neon_zherk_lower(
    int n, int k,
    double alpha, const ozaki_complex64_t *A, int lda,
    double beta, ozaki_complex64_t *C, int ldc);

int ozaki_sme_neon_zpotrf_lower(
    int n, ozaki_complex64_t *A, int lda);

int ozaki_sme_neon_zgetrf_panel(
    int m, int n, ozaki_complex64_t *A, int lda, int *ipiv);

int ozaki_sme_neon_zlaswp(
    int n, ozaki_complex64_t *A, int lda, int k1, int k2, const int *ipiv);

/* Solve X * L^H = B (B is m x n, L is n x n lower triangular) */
int ozaki_sme_neon_ztrsm_right_lower_conjtrans(
    int m, int n, const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *B, int ldb);

/* Solve L * X = B (L is m x m unit lower triangular, B is m x n) */
int ozaki_sme_neon_ztrsm_left_lower_unit(
    int m, int n, const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *B, int ldb);

/* Solve U * X = B (U is m x m upper triangular, B is m x n) */
int ozaki_sme_neon_ztrsm_left_upper(
    int m, int n, const ozaki_complex64_t *U, int ldu,
    ozaki_complex64_t *B, int ldb);

/* Solve L * X = B (L is m x m lower triangular non-unit, B is m x n) */
int ozaki_sme_neon_ztrsm_left_lower_notrans(
    int m, int n, const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *B, int ldb);

/* Solve L^H * X = B (L is m x m lower triangular non-unit, B is m x n) */
int ozaki_sme_neon_ztrsm_left_lower_conjtrans(
    int m, int n, const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *B, int ldb);

/* ============================================================================
 * Round 4 (Additive): Guarded Complex ZTRTRI, Native FP64 Streaming Residuals,
 * and Ozaki-II Mixed-Precision Iterative Refinement (ZGESV_IR & ZPOSV_IR)
 * ============================================================================ */

/* Compute W = L^{-1} (n x n ColMajor lower triangular, non-unit diagonal).
 * Leaves L untouched; strict upper triangle of L is never read.
 * Strict upper triangle of W is zeroed.
 * Returns 0 on success, >0 (1-based index) on zero/non-finite diagonal, <0 on error. */
int ozaki_sme_neon_ztrtri_lower_nonunit(
    int n, const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *W, int ldw);

/* Guarded lower-triangular inverse W = L^{-1} with exact scale-invariant complex
 * infinity-norm condition guard: ||L||_inf * ||W||_inf <= cond_limit (using hypot).
 * Returns:
 *    0  if W is finite and ||L||_inf * ||W||_inf <= cond_limit (safe for GPU GEMM),
 *    1  if rejected by guard (singular, non-finite, or cond_est > cond_limit),
 *   <0  on invalid arguments (-1) or OOM (-2). */
int ozaki_sme_neon_ztrtri_lower_guarded(
    int n, int unit_diag,
    const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *W, int ldw,
    double cond_limit,
    double *out_cond_est);

/* Fast 18-core contiguous native FP64 complex residual: R = B_orig - A * X (ColMajor). */
int ozaki_sme_neon_zresidual_general(
    int n, int nrhs,
    const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *X, int ldx,
    const ozaki_complex64_t *B_orig, int ldb,
    ozaki_complex64_t *R, int ldr);

/* Fast 18-core contiguous native FP64 Hermitian lower-only residual:
 * R = B_orig - A_herm * X reading ONLY lower triangle (i >= j) with real diagonal A(j,j).re
 * and conj(A(i,j)) for upper contribution (i < j). Strict upper triangle is NEVER read. */
int ozaki_sme_neon_zresidual_herm_lower(
    int n, int nrhs,
    const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *X, int ldx,
    const ozaki_complex64_t *B_orig, int ldb,
    ozaki_complex64_t *R, int ldr);

/* Complex Ozaki-II Mixed-Precision Iterative Refinement (ZGESV_IR & ZPOSV_IR).
 * Factorizes a working copy of A using low Ozaki moduli count s_factor (default 9)
 * and refines X in native FP64 until HPL backward error <= target_hpl_err (default 0.01),
 * automatically falling back to s_fallback (default 18, ZTRTRI disabled) if ill-conditioned.
 * Caller's input matrix A is preserved untouched; B is overwritten with solution X. */
typedef struct {
    ozaki_zsolver_options_t solver_opts; /* Base complex solver options (nb, backends, lookahead, ...) */
    int    s_factor;                     /* Low-precision factorization moduli count (0 => 9; 8..22) */
    int    s_fallback;                   /* Auto-fallback moduli count (0 => 18; 15..22) */
    int    max_iters;                    /* Max IR refinement sweeps (0 => 10; 1..64) */
    double target_hpl_err;               /* Target HPL backward error (<=0 => 0.01) */
    int    use_gpu_residual;             /* 0=CPU native FP64 residual (default), 1=Metal s=18 for large nrhs */
} ozaki_zir_options_t;

typedef struct {
    double total_ms;
    double factor_ms;
    double solve_ms;
    double refine_ms;
    double fallback_ms;
    double final_hpl_err;
    int    iterations;
    int    used_s_factor;
    int    fell_back_full_s;
    ozaki_zsolver_profile_t factor_profile;
} ozaki_zir_info_t;

/* Initialize default complex IR options (s_factor=9, s_fallback=18, max_iters=10,
 * target_hpl_err=0.01, use_gpu_residual=0, METAL trailing, lookahead=1). */
void ozaki_zir_options_init(ozaki_zir_options_t *opts);

/* Solve general complex linear system A * X = B via Ozaki-II Mixed-Precision IR.
 * Caller's A is untouched; B is overwritten with X on success.
 * Returns 0 on success, >0 (1-based singular pivot) if singular, <0 on error. */
int ozaki_metal_zgesv_ir(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const ozaki_complex64_t *A, int lda,
    ozaki_complex64_t *B, int ldb,
    const ozaki_zir_options_t *opts,
    ozaki_zir_info_t *out_info);

/* Solve Hermitian positive-definite complex linear system A * X = B via Ozaki-II IR.
 * Reads ONLY lower triangle (i >= j) of A; caller's A (incl. strict upper) is untouched.
 * B is overwritten with X on success.
 * Returns 0 on success, >0 (1-based leading minor) if non-HPD, <0 on error. */
int ozaki_metal_zposv_ir(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const ozaki_complex64_t *A, int lda,
    ozaki_complex64_t *B, int ldb,
    const ozaki_zir_options_t *opts,
    ozaki_zir_info_t *out_info);

#ifdef __cplusplus
}
#endif

#endif /* OZAKI_ZSOLVER_H */
