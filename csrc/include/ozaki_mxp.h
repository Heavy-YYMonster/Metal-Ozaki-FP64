#ifndef OZAKI_MXP_H
#define OZAKI_MXP_H

#include "ozaki_solver.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Phase 7: Apple Silicon Three-Stage Adaptive Rocket & Metal HPL-MxP Solver
 *
 * Strictly additive C11/ObjC++ API (zero modification to Phase 0-6 ABI):
 *   Stage 1: Direct FP32-resident Metal 4 FP16 / BF16 / FP32 lookahead
 *            factorization + Carson-Higham true-FP64 GMRES-IR (LU) or
 *            PCG-IR (Cholesky) with power-of-2 scaling & FP16 overflow immunity.
 *   Stage 2: Medium-s Ozaki-II IR (default s=10, full FP64 panel) for wide
 *            dynamic range (1e+-40) or medium ill-conditioning (kappa ~ 1e6-1e8).
 *   Stage 3: Full-precision Ozaki-II FP64 (default s=16, classic FP64 TRSM)
 *            for extreme ill-conditioning (kappa >= 1e12) and exact LAPACK info.
 *
 * Guarantees:
 *   - Caller's input matrix A is preserved bit-for-bit untouched.
 *   - ozaki_metal_dposv_mxp NEVER reads the strict upper triangle of A (i < j).
 *   - Output solution X in B targets true-FP64 HPL backward error <= 0.01
 *     (configurable via target_hpl_err), with exact 1-based LAPACK info > 0 on
 *     singular / non-SPD matrices and < 0 on invalid arguments / fatal error.
 * ============================================================================ */

typedef enum {
    OZAKI_MXP_PREC_AUTO        = 0, /* Auto-select fastest safe Stage 1 precision (FP16/BF16) */
    OZAKI_MXP_PREC_FP16        = 1, /* Metal 4 half x half -> float with per-panel pow2 scaling */
    OZAKI_MXP_PREC_BF16        = 2, /* Metal 4 bfloat x bfloat -> float (when device-supported) */
    OZAKI_MXP_PREC_FP32        = 3, /* Metal 4 float x float -> float direct trailing */
    OZAKI_MXP_PREC_STAGE2_ONLY = 4, /* Skip Stage 1, run Stage 2 (Ozaki-II IR) -> Stage 3 */
    OZAKI_MXP_PREC_STAGE3_ONLY = 5, /* Skip Stage 1 & 2, run Stage 3 (full s=16 FP64) */
    OZAKI_MXP_PREC_FP8         = 6  /* Opt-in Metal 4.1 FP8 E4M3 trailing (lazy-compiled, M6+ ready) */
} ozaki_mxp_stage1_prec_t;

typedef enum {
    OZAKI_MXP_ESCALATE_NONE                = 0, /* Stage 1 converged directly */
    OZAKI_MXP_ESCALATE_RANGE_PREFLIGHT     = 1, /* Wide dynamic range (>80 bits) or non-finite */
    OZAKI_MXP_ESCALATE_FACTOR_GUARD        = 2, /* Stage 1 LU pivot/growth/finiteness guard tripped */
    OZAKI_MXP_ESCALATE_KRYLOV_NONCONVERGED = 3, /* Stage 1 GMRES-IR / PCG-IR did not hit target */
    OZAKI_MXP_ESCALATE_NON_SPD_RETRY       = 4, /* Stage 1 Cholesky diag<=0 or PCG p^T q <= 0 */
    OZAKI_MXP_ESCALATE_FORCED              = 5  /* Explicitly forced via options or env */
} ozaki_mxp_escalate_reason_t;

typedef struct {
    int    stage1_prec;                 /* ozaki_mxp_stage1_prec_t (default AUTO=0) */
    int    stage2_s;                    /* Stage 2 Ozaki-II moduli count (0 => 10; 8..14) */
    int    stage3_s;                    /* Stage 3 fallback moduli count (0 => 16; 14..24) */
    int    max_krylov_iters;            /* Max Stage 1 GMRES/PCG iterations (0 => 24; 1..64) */
    int    nb;                          /* Stage 1 block width (0 => adaptive) */
    int    disable_stage1;              /* 0=enabled (default), 1=skip Stage 1 */
    double target_hpl_err;              /* Target HPL backward error (<=0 => 0.01) */
    int    disable_stage2;              /* 0=enabled (default), 1=skip Stage 2 (1->3 direct) */
    ozaki_solver_options_t solver_opts; /* Base solver options for Stage 2/3 */
} ozaki_mxp_options_t;                  /* 80 bytes exact, zero implicit padding */

typedef struct {
    double total_ms;
    double stage1_factor_ms;
    double stage1_krylov_ms;
    double stage2_ms;
    double stage3_ms;
    double final_hpl_err;
    double gpu_trailing_ms;
    double cpu_panel_ms;
    double cpu_trsm_ms;
    double cpu_swap_ms;
    double lookahead_overlap_ms;
    int    krylov_iters;
    int    stage_used;                  /* 1, 2, or 3 */
    int    stage1_prec_used;            /* 1=FP16, 2=BF16, 3=FP32, 0=skipped */
    int    escalated_1_to_2;
    int    escalated_2_to_3;
    int    escalate_reason;             /* ozaki_mxp_escalate_reason_t */
} ozaki_mxp_info_t;                     /* 112 bytes exact, zero implicit padding */

#if defined(__cplusplus)
static_assert(sizeof(ozaki_mxp_options_t) == 80, "ozaki_mxp_options_t size mismatch");
static_assert(sizeof(ozaki_mxp_info_t) == 112, "ozaki_mxp_info_t size mismatch");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(ozaki_mxp_options_t) == 80, "ozaki_mxp_options_t size mismatch");
_Static_assert(sizeof(ozaki_mxp_info_t) == 112, "ozaki_mxp_info_t size mismatch");
#endif

void ozaki_mxp_options_init(ozaki_mxp_options_t *opts);

/* Release the process-wide idle MxP workspace. ctx may be NULL.
 * Workspaces already in use are released when their solves return. */
void ozaki_mxp_trim_workspace(ozaki_metal_ctx_t *ctx);

/* Solve general linear system A * X = B (ColMajor, lda >= N, ldb >= N) using
 * the Three-Stage Adaptive Rocket (Stage 1 FP16/BF16/FP32 + FP64 GMRES-IR ->
 * Stage 2 Ozaki-II s=10 IR -> Stage 3 Ozaki-II s=16 FP64).
 * Input A is strictly read-only; B is overwritten with FP64 solution X on success.
 * Returns 0 on success, >0 (1-based index of zero pivot) if singular, <0 on error. */
int ozaki_metal_dgesv_mxp(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const double *A, int lda, double *B, int ldb,
    const ozaki_mxp_options_t *opts, ozaki_mxp_info_t *out_info);

/* Solve symmetric positive-definite system A * X = B (ColMajor, lower triangle
 * only, lda >= N, ldb >= N) using the Three-Stage Adaptive Rocket (Stage 1
 * FP16/BF16/FP32 lower SSYRK + FP64 PCG-IR -> Stage 2 Ozaki-II s=10 IR ->
 * Stage 3 Ozaki-II s=16 FP64).
 * Input A is strictly read-only and strict upper triangle (i < j) is NEVER read.
 * Returns 0 on success, >0 (1-based leading minor order) if non-SPD, <0 on error. */
int ozaki_metal_dposv_mxp(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const double *A, int lda, double *B, int ldb,
    const ozaki_mxp_options_t *opts, ozaki_mxp_info_t *out_info);

#ifdef __cplusplus
}
#endif

#endif /* OZAKI_MXP_H */
