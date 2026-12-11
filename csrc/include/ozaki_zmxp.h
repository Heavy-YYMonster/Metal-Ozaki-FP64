#ifndef OZAKI_ZMXP_H
#define OZAKI_ZMXP_H

#include "ozaki_zsolver.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Phase 8: Apple Silicon Complex Three-Stage Adaptive Rocket & Metal 4 HPL-MxP
 *
 * Strictly additive C11/ObjC++ API (zero modification to Phase 0-7 ABI):
 *   Stage 1: Direct planar FP32-resident Metal 4 FP16 / BF16 / FP32 lookahead
 *            factorization with fused 3M Karatsuba (auto-guarded -> 4M on
 *            Re/Im imbalance) + Schedule A+ single-CB GPU ZTRTRI + Carson-Higham
 *            true-FP64 Complex FGMRES-IR (LU) or Complex PCG-IR (HPD Cholesky)
 *            with power-of-2 scaling & FP16 overflow immunity.
 *   Stage 2: Medium-s Ozaki-II Complex IR (default s=10, full FP64 fallback) for
 *            wide dynamic range (1e+-40) or medium ill-conditioning (kappa~1e6-8).
 *   Stage 3: Full-precision Ozaki-II Complex FP64 (default s=18, classic TRSM)
 *            for extreme ill-conditioning (kappa >= 1e12) and exact LAPACK info.
 *
 * Guarantees:
 *   - Caller's input matrix A is preserved bit-for-bit untouched.
 *   - ozaki_metal_zposv_mxp NEVER reads the strict upper triangle of A (i < j).
 *   - Output solution X in B targets true-FP64 HPL backward error <= 0.01
 *     (configurable via target_hpl_err), with exact 1-based LAPACK info > 0 on
 *     singular / non-HPD matrices and < 0 on invalid arguments / fatal error.
 *
 * Environment overrides (optional; default zero-env auto-tuned):
 *   OZAKI_ZMXP_PREC=auto|fp16|bf16|fp32|fp8|stage2|stage3
 *   OZAKI_ZMXP_3M=0|1
 *   OZAKI_ZMXP_NB=<int>
 *   OZAKI_ZMXP_TRTRI=0|1
 * ============================================================================ */

typedef enum {
    OZAKI_ZMXP_PREC_AUTO        = 0, /* Auto-select fastest safe Stage 1 precision (FP16) */
    OZAKI_ZMXP_PREC_FP16        = 1, /* Metal 4 half x half -> float with per-panel pow2 scaling */
    OZAKI_ZMXP_PREC_BF16        = 2, /* Metal 4 bfloat x bfloat -> float (when device-supported) */
    OZAKI_ZMXP_PREC_FP32        = 3, /* Metal 4 float x float -> float direct trailing */
    OZAKI_ZMXP_PREC_STAGE2_ONLY = 4, /* Skip Stage 1, run Stage 2 (Ozaki-II ZIR) -> Stage 3 */
    OZAKI_ZMXP_PREC_STAGE3_ONLY = 5, /* Skip Stage 1 & 2, run Stage 3 (full s=18 FP64) */
    OZAKI_ZMXP_PREC_FP8         = 6  /* Opt-in Metal 4.1 FP8 E4M3 x FP8 E4M3 -> float (M5+/future M6/M7) */
} ozaki_zmxp_stage1_prec_t;

typedef enum {
    OZAKI_ZMXP_ESCALATE_NONE                = 0, /* Stage 1 converged directly */
    OZAKI_ZMXP_ESCALATE_RANGE_PREFLIGHT     = 1, /* Wide dynamic range (>80 bits) or non-finite */
    OZAKI_ZMXP_ESCALATE_FACTOR_GUARD        = 2, /* Stage 1 LU pivot/growth/finiteness guard tripped */
    OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED = 3, /* Stage 1 FGMRES-IR / PCG-IR did not hit target */
    OZAKI_ZMXP_ESCALATE_NON_HPD_RETRY       = 4, /* Stage 1 Cholesky bad diag or PCG <p,Ap> <= 0 */
    OZAKI_ZMXP_ESCALATE_FORCED              = 5  /* Explicitly forced via options or env */
} ozaki_zmxp_escalate_reason_t;

typedef enum {
    OZAKI_ZMXP_GEMM_AUTO = 0, /* Auto 3M Karatsuba with Re/Im imbalance guard -> 4M */
    OZAKI_ZMXP_GEMM_3M   = 1, /* Prefer 3M Karatsuba (still guarded on extreme imbalance) */
    OZAKI_ZMXP_GEMM_4M   = 2  /* Always execute 4M split complex GEMM/CHERK */
} ozaki_zmxp_gemm_mode_t;

typedef struct {
    int    stage1_prec;                   /* ozaki_zmxp_stage1_prec_t (default AUTO=0) */
    int    stage2_s;                      /* Stage 2 Ozaki-II moduli count (0 => 10; 8..16) */
    int    stage3_s;                      /* Stage 3 fallback moduli count (0 => 18; 15..22) */
    int    max_krylov_iters;              /* Max Stage 1 FGMRES/PCG iterations (0 => 24; 1..64) */
    int    nb;                            /* Stage 1 block width (0 => adaptive) */
    int    disable_stage1;                /* 0=enabled (default), 1=skip Stage 1 */
    double target_hpl_err;                /* Target HPL backward error (<=0 => 0.01) */
    int    disable_stage2;                /* 0=enabled (default), 1=skip Stage 2 (1->3 direct) */
    int    zgemm_mode;                    /* ozaki_zmxp_gemm_mode_t (default AUTO=0) */
    ozaki_zsolver_options_t solver_opts;  /* Base complex solver options for Stage 2/3 (48 B) */
} ozaki_zmxp_options_t;                   /* 88 bytes exact, zero implicit padding */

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
    int    escalate_reason;             /* ozaki_zmxp_escalate_reason_t */
    int    gpu_3m_calls;                /* GPU trailing/TRTRI calls executed in 3M mode */
    int    gpu_4m_calls;                /* GPU trailing/TRTRI calls executed in 4M mode */
} ozaki_zmxp_info_t;                    /* 120 bytes exact, zero implicit padding */

#if defined(__cplusplus)
static_assert(sizeof(ozaki_zmxp_options_t) == 88, "ozaki_zmxp_options_t size mismatch");
static_assert(sizeof(ozaki_zmxp_info_t) == 120, "ozaki_zmxp_info_t size mismatch");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(ozaki_zmxp_options_t) == 88, "ozaki_zmxp_options_t size mismatch");
_Static_assert(sizeof(ozaki_zmxp_info_t) == 120, "ozaki_zmxp_info_t size mismatch");
#endif

void ozaki_zmxp_options_init(ozaki_zmxp_options_t *opts);

/* Solve general complex linear system A * X = B (ColMajor, lda >= N, ldb >= N) using
 * the Complex Three-Stage Adaptive Rocket (Stage 1 FP16/BF16/FP32 3M/4M + FP64
 * FGMRES-IR -> Stage 2 Ozaki-II s=10 ZIR -> Stage 3 Ozaki-II s=18 FP64).
 * Input A is strictly read-only; B is overwritten with FP64 solution X on success.
 * Returns 0 on success, >0 (1-based index of zero pivot) if singular, <0 on error. */
int ozaki_metal_zgesv_mxp(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const ozaki_complex64_t *A, int lda,
    ozaki_complex64_t *B, int ldb,
    const ozaki_zmxp_options_t *opts, ozaki_zmxp_info_t *out_info);

/* Solve Hermitian positive-definite complex linear system A * X = B (ColMajor,
 * lower triangle only, lda >= N, ldb >= N) using the Complex Three-Stage Adaptive
 * Rocket (Stage 1 FP16/BF16/FP32 3M/4M lower CHERK + FP64 PCG-IR -> Stage 2
 * Ozaki-II s=10 ZIR -> Stage 3 Ozaki-II s=18 FP64).
 * Input A is strictly read-only and strict upper triangle (i < j) is NEVER read.
 * Returns 0 on success, >0 (1-based leading minor order) if non-HPD, <0 on error. */
int ozaki_metal_zposv_mxp(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const ozaki_complex64_t *A, int lda,
    ozaki_complex64_t *B, int ldb,
    const ozaki_zmxp_options_t *opts, ozaki_zmxp_info_t *out_info);

/* Release cached Metal 4 ZMXP planar arena and pack scratch buffers for ctx
 * (or all devices if ctx == NULL). Safe to call between solves to reclaim RAM. */
void ozaki_zmxp_trim_workspace(ozaki_metal_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* OZAKI_ZMXP_H */
