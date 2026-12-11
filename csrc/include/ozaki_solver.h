#ifndef OZAKI_SOLVER_H
#define OZAKI_SOLVER_H

#include "ozaki_metal.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    OZAKI_CHOL_FULL_GEMM    = 0, /* Single full-square GPU trailing update */
    OZAKI_CHOL_BLOCKED_SYRK = 1, /* Lower-triangular block split (~50% fewer GPU FLOPs) + CPU panel diag */
    OZAKI_CHOL_GPU_DSYRK    = 2  /* Single-dispatch GPU lower-triangular dsyrk (~50% fewer FLOPs, single L21 encode, lower-masked CRT) */
} ozaki_chol_mode_t;

typedef struct {
    int nb;                  /* Panel block width (0 => default 256) */
    int s;                   /* Ozaki moduli count (0 => default 16; 1..24) */
    int scale_mode;          /* OZAKI_SCALE_FAST=0, OZAKI_SCALE_ACCU=1 */
    int crt_mode;            /* OZAKI_CRT_LIMB16=1 (0..4) */
    int panel_backend;       /* 0=AUTO (default) | CPU_NEON=2 | ACCELERATE=3 | OPENBLAS=4 | CPU_SME_NEON=6 */
    int trailing_backend;    /* 0=chip-aware AUTO | METAL=1 (options_init default) | CPU_NEON=2 | ACCELERATE=3 | OPENBLAS=4 | CPU_SME_NEON=6 */
    int lookahead;           /* LU and GPU_DSYRK: 0=serial, 1=eligible next-panel overlap (default 1) */
    int chol_mode;           /* Cholesky: OZAKI_CHOL_GPU_DSYRK=2 (default) | BLOCKED_SYRK=1 | FULL_GEMM=0 */
    int syrk_leaf;           /* Cholesky leaf tile size for diagonal CPU dsyrk (0 => max(nb, 128)) */
    int gpu_min_trailing;    /* Finish bottom-right trailing dims < threshold on CPU (default 128; <0 invalid) */
    int tile_swizzle_log2;   /* 0..4 */
} ozaki_solver_options_t;    /* static_assert(sizeof == 44) */

typedef struct {
    double total_ms;
    double cpu_panel_ms;
    double cpu_swap_ms; /* Host wall time for pivoting, including a synchronized Metal swap. */
    double cpu_trsm_ms;
    double gpu_trailing_ms;
    double cpu_diag_syrk_ms;
    double lookahead_overlap_ms; /* GPU_DSYRK measures CPU panel overlap with the host Metal call interval. */
    int    trailing_gpu_calls;
    int    trailing_cpu_calls;
    int    effective_nb;    /* Panel width, including clipping to N. */
    int    actual_panel_backend;
    int    actual_trailing_backend;
    int    nocopy_active;
} ozaki_solver_profile_t;    /* 7 doubles (56B) + 6 ints (24B) = 80 bytes exact! static_assert(sizeof == 80) */

#if defined(__cplusplus)
static_assert(sizeof(ozaki_solver_options_t) == 44, "ozaki_solver_options_t size mismatch");
static_assert(sizeof(ozaki_solver_profile_t) == 80, "ozaki_solver_profile_t size mismatch");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(ozaki_solver_options_t) == 44, "ozaki_solver_options_t size mismatch");
_Static_assert(sizeof(ozaki_solver_profile_t) == 80, "ozaki_solver_profile_t size mismatch");
#endif

void ozaki_solver_options_init(ozaki_solver_options_t *opts);

/* In-place LU factorization with partial pivoting: P*A = L*U (ColMajor, lda >= N).
 * ipiv[0..N-1] uses 0-based pivot row indices matching ozaki_cpu_neon_getrf_panel / ozaki_accel_getrf_panel.
 * Returns 0 on success, >0 (1-based index of first zero pivot) if singular, <0 on invalid args/error. */
int ozaki_metal_dgetrf(
    ozaki_metal_ctx_t *ctx, int N, double *A, int lda, int *ipiv,
    const ozaki_solver_options_t *opts, ozaki_solver_profile_t *out_profile);

/* Solve A*X = B using LU factors from ozaki_metal_dgetrf (ColMajor, native FP64, lda >= N, ldb >= N).
 * The original entry point uses Option A. The additive variant accepts a CPU backend. */
int ozaki_dgetrs(int N, int nrhs, const double *LU, int lda, const int *ipiv, double *B, int ldb);
int ozaki_dgetrs_with_backend(
    int N, int nrhs, const double *LU, int lda, const int *ipiv, double *B, int ldb, int backend);

/* In-place Lower Cholesky factorization: A = L*L^T (ColMajor, lda >= N).
 * Strict upper triangle of A MUST be preserved untouched in FULL_GEMM, BLOCKED_SYRK, and GPU_DSYRK modes!
 * With lookahead=1 and FAST/LIMB16, GPU_DSYRK can overlap the next CPU panel
 * with an eligible Metal trailing update. AUTO may update the next diagonal block on CPU.
 * Returns 0 on success, >0 (1-based leading minor order) if non-SPD (incl. <=0 or NaN diag), <0 on error. */
int ozaki_metal_dpotrf(
    ozaki_metal_ctx_t *ctx, int N, double *A, int lda,
    const ozaki_solver_options_t *opts, ozaki_solver_profile_t *out_profile);

/* Solve A*X = B using lower Cholesky factor L (ColMajor, native FP64, lda >= N, ldb >= N).
 * The original entry point uses Option A. The additive variant accepts a CPU backend. */
int ozaki_dpotrs(int N, int nrhs, const double *L, int lda, double *B, int ldb);
int ozaki_dpotrs_with_backend(int N, int nrhs, const double *L, int lda, double *B, int ldb, int backend);

/* Reserved modes for the retired CPU+GPU trailing experiment. */
typedef enum {
    OZAKI_HYBRID_CPU_AUTO     = 0,
    OZAKI_HYBRID_CPU_SME3     = 1,
    OZAKI_HYBRID_CPU_NEON     = 2,
    OZAKI_HYBRID_CPU_SME_NEON = 3
} ozaki_hybrid_cpu_mode_t;

/* Compatibility stub. The setter ignores all arguments. */
void ozaki_solver_set_hybrid_trailing(int enabled, ozaki_hybrid_cpu_mode_t cpu_mode, double ratio);
/* Reports the legacy disabled state (0, OZAKI_HYBRID_CPU_AUTO, 0.15). Output pointers are optional. */
void ozaki_solver_get_hybrid_trailing(int *out_enabled, ozaki_hybrid_cpu_mode_t *out_cpu_mode, double *out_ratio);

/* ============================================================================
 * Wave 3: Ozaki-II Mixed-Precision Iterative Refinement (LU & Cholesky)
 *
 * Factorizes a working copy of A using low Ozaki moduli count s_factor (default 10)
 * and refines X in native FP64 until HPL backward error <= target_hpl_err (default 0.01),
 * automatically falling back to s_fallback (default 16) refactorization if ill-conditioned.
 * Caller's input matrix A is preserved untouched; B is overwritten with solution X.
 * ============================================================================ */
typedef struct {
    ozaki_solver_options_t solver_opts; /* Base solver options (nb, backends, lookahead, chol_mode) */
    int    s_factor;                    /* Low-precision factorization moduli count (0 => 10; 8..16) */
    int    s_fallback;                  /* Auto-fallback moduli count (0 => 16; 14..24) */
    int    max_iters;                   /* Max IR refinement sweeps (0 => 10; 1..64) */
    double target_hpl_err;              /* Target HPL backward error (<=0 => 0.01) */
    int    use_gpu_residual;            /* 0=CPU native FP64 residual (default), 1=Metal s=16 for large nrhs */
} ozaki_ir_options_t;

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
    ozaki_solver_profile_t factor_profile;
} ozaki_ir_info_t;

void ozaki_ir_options_init(ozaki_ir_options_t *opts);

int ozaki_metal_dgesv_ir(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const double *A, int lda, double *B, int ldb,
    const ozaki_ir_options_t *opts, ozaki_ir_info_t *out_info);

int ozaki_metal_dposv_ir(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const double *A, int lda, double *B, int ldb,
    const ozaki_ir_options_t *opts, ozaki_ir_info_t *out_info);

#ifdef __cplusplus
}
#endif

#endif /* OZAKI_SOLVER_H */
