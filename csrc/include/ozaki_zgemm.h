#ifndef OZAKI_ZGEMM_H
#define OZAKI_ZGEMM_H

#include "ozaki_metal.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double re;
    double im;
} ozaki_complex64_t;

#ifndef OZAKI_CONJ_TRANS
#define OZAKI_CONJ_TRANS 113
#endif

#define OZAKI_Z2M_MAX_MODULI 22

typedef enum {
    OZAKI_ZGEMM_ALGO_AUTO = 0,
    OZAKI_ZGEMM_ALGO_2M   = 1, /* Gaussian-CRT 2s INT8 GEMMs (arXiv:2512.08321) */
    OZAKI_ZGEMM_ALGO_4M   = 2  /* Split Re/Im 4s real Ozaki-II GEMMs */
} ozaki_zgemm_algo_t;

typedef struct {
    int      s;
    uint16_t m[OZAKI_Z2M_MAX_MODULI];
    uint16_t r[OZAKI_Z2M_MAX_MODULI];     /* r[t]^2 === -1 (mod m[t]) */
    uint16_t inv2[OZAKI_Z2M_MAX_MODULI];  /* 2 * inv2[t] === 1 (mod m[t]) */
    uint16_t inv2r[OZAKI_Z2M_MAX_MODULI]; /* 2 * r[t] * inv2r[t] === 1 (mod m[t]) */
    ozaki_moduli_table_t crt_table;       /* initialized via ozaki_init_custom_moduli_table */
} ozaki_z2m_moduli_table_t;

typedef struct {
    int      s;                    /* 1..22 for 2M (1..24 for 4M); 0 => default 18 (2M) / 16 (4M) */
    int      scale_mode;           /* OZAKI_SCALE_FAST=0 (tile-bounded), OZAKI_SCALE_ACCU=1 (full-matrix O(MK+NK+MN) host scratch) */
    int      crt_mode;             /* default OZAKI_CRT_LIMB16=1; Metal 2M always uses exact OZAKI_CRT_LIMB16 (used by 4M & C11 ref) */
    int      backend;              /* OZAKI_BACKEND_AUTO=0, METAL=1, CPU_NEON=2, ACCELERATE=3, OPENBLAS=4 */
    int      cpu_fallback_backend; /* 0 => AUTO (OpenBLAS -> Accelerate -> CPU_NEON) */
    int      zgemm_algo;           /* OZAKI_ZGEMM_ALGO_AUTO=0, 2M=1, 4M=2 */
    int      imbalance_delta_bits; /* default 12; 0 disables imbalance fallback */
    int      tile_swizzle_log2;    /* 0 => off, 1..4 => 2D col-panel swizzle */
    int      collect_timeline;     /* 2M timeline: 0=OFF, 1=STAGES, 2=FUSED */
    int      pad0;
    uint64_t auto_min_flops;       /* 0 => chip-aware default */
} ozaki_metal_zgemm_options_t;

typedef struct {
    ozaki_metal_profile_t profile;
    int actual_backend;       /* ozaki_backend_t actually executed */
    int precision_semantics;  /* ozaki_precision_semantics_t */
    int actual_s;             /* actual modulus count executed */
    int actual_zgemm_algo;    /* OZAKI_ZGEMM_ALGO_2M=1, 4M=2, or 0 for native CPU */
    int fell_back_nonfinite;  /* 1 if AUTO fell back to CPU due to NaN/Inf */
    int fell_back_imbalance;  /* 1 if AUTO fell back from 2M to 4M due to Re/Im imbalance */
    int packed_a;             /* 1 if A required staging copy */
    int packed_b;             /* 1 if B required staging copy */
    int packed_c;             /* 1 if C required staging copy */
    int pad0;
} ozaki_metal_zgemm_info_t;

typedef struct ozaki_metal_prepared_b_zgemm ozaki_metal_prepared_b_zgemm_t;

#if defined(__cplusplus)
static_assert(sizeof(ozaki_complex64_t) == 16, "ozaki_complex64_t size mismatch");
static_assert(sizeof(ozaki_metal_zgemm_options_t) == 48, "ozaki_metal_zgemm_options_t size mismatch");
static_assert(sizeof(ozaki_metal_zgemm_info_t) == sizeof(ozaki_metal_profile_t) + 40,
              "ozaki_metal_zgemm_info_t size mismatch");
static_assert(sizeof(ozaki_metal_zgemm_info_t) == 192, "ozaki_metal_zgemm_info_t size mismatch");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(ozaki_complex64_t) == 16, "ozaki_complex64_t size mismatch");
_Static_assert(sizeof(ozaki_metal_zgemm_options_t) == 48, "ozaki_metal_zgemm_options_t size mismatch");
_Static_assert(sizeof(ozaki_metal_zgemm_info_t) == sizeof(ozaki_metal_profile_t) + 40,
               "ozaki_metal_zgemm_info_t size mismatch");
_Static_assert(sizeof(ozaki_metal_zgemm_info_t) == 192, "ozaki_metal_zgemm_info_t size mismatch");
#endif

/* Gaussian-CRT 2M moduli table initialization (s in 1..OZAKI_Z2M_MAX_MODULI) */
int ozaki_z2m_moduli_init(int s, ozaki_z2m_moduli_table_t *out);

/* Default ZGEMM options initializer */
void ozaki_zgemm_options_init(ozaki_metal_zgemm_options_t *opts);

/* Layer 1: MPFR arbitrary-precision complex ZGEMM (returns -1 if built without MPFR).
 * Computes C <- alpha * op(A) * op(B) + beta * C with single final RNE per component. */
int ozaki_zgemm_mpfr(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    int prec_bits);

/* Layer 2/3: C11 2M Gaussian-CRT mathematical reference (verifies ring isomorphism).
 * Computes C <- alpha * op(A) * op(B) + beta * C using 2s modular INT8 products. */
int ozaki_zgemm_ref(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    int s,
    ozaki_scale_mode_t scale_mode,
    ozaki_crt_mode_t crt_mode,
    int k_block_size);

/* Pure C11 CPU ZGEMM reference fallback (interleaved ozaki_complex64_t, -ffp-contract=off) */
int ozaki_cpu_neon_zgemm(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc);

/* Dynamic dlsym Apple Accelerate ZGEMM (zero static Accelerate linkage) */
int ozaki_cpu_accelerate_zgemm(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc);

/* Dynamic dlopen LP64 OpenBLAS ZGEMM (with safe non-finite alpha guard) */
int ozaki_cpu_openblas_zgemm(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc);

/* Metal GPU ZGEMM (2M Gaussian-CRT / 4M split / chip-aware AUTO dispatch).
 *
 * Semantics & edge-case notes:
 * - 2M CRT mode: Metal 2M Gaussian-CRT always executes exact OZAKI_CRT_LIMB16
 *   with single-rounding alpha * Q in wide integer limbs (ignoring crt_mode,
 *   which applies to 4M real sub-GEMMs and C11 ozaki_zgemm_ref).
 * - 2M STAGES records separate operand, modular GEMM and CRT command buffers.
 *   FAST operand commands include scaling; ACCU and FAST ambiguity refinement
 *   record host scaling separately. Prepared-B calls reuse the cached B encode.
 *   FUSED records a GPU_PANEL event per production command buffer (including a
 *   second event if FAST replays) plus an OZAKI_METAL_STAGE_SCALE GPU event
 *   for the global GPU scaling command buffer in 3D outer-blocked 2M mode.
 *   Only STAGES populates isolated 2M GEMM timings.
 *   4M and CPU report aggregate timings without a ZGEMM event timeline.
 * - Return codes & output-mutation contract (applies to both ozaki_metal_zgemm_blas
 *   and ozaki_metal_zgemm_prepared_b):
 *     0  : success.
 *     -1 : pre-write validation, aliasing, or explicit-Metal non-finite guard
 *          failure; leaves C untouched.
 *     -2 : pre-write host or Metal allocation failure; leaves C untouched.
 *     -3 : mid-execution Metal command-buffer creation, encoding, submission,
 *          or execution failure (including multi-panel, 3D outer-blocked 2M,
 *          and 4M paths); may leave C partially updated — callers must treat
 *          C as indeterminate and discard it.
 * - Scaling workspace: OZAKI_SCALE_ACCU allocates full-matrix host coarse
 *   scratch (M*K + N*K + 4*(M+N) + 8*M*N bytes, reported in
 *   profile.workspace_bytes) even under 3D outer blocking; use
 *   OZAKI_SCALE_FAST for tile-bounded 2M workspace.
 * - 4M intermediate-overflow semantics: 4M evaluates the four split real
 *   products (A_re*B_re, -A_im*B_im, A_re*B_im, A_im*B_re) in IEEE-754
 *   binary64 before applying alpha and beta. The alpha epilogue keeps +0
 *   canonical and retains the sign information in a rounded -0.
 *   If valid finite inputs overflow
 *   A_re*B_re or A_re*B_im to +-Inf, 4M lazily evaluates the paired sub-product
 *   with beta=0 into a temporary buffer and combines via bit-exact soft-FP64
 *   addition (returning 0 with standard IEEE-754 split-4M results, e.g.
 *   (+Inf)+(-Inf)=NaN; unlike 2M's wide-exponent alpha*Q scaling, intermediate
 *   sub-product overflow is not deferred past alpha).
 * - K == 0 / alpha == (0, 0) leading dimensions: when K == 0 or alpha == (0, 0)
 *   (with M > 0 and N > 0), A and B are not accessed (may be NULL) and lda/ldb
 *   are not checked against K-dependent minimums; only C and ldc are validated
 *   and C is scaled by beta. When M == 0 or N == 0, the call is a no-op. */
int ozaki_metal_zgemm_blas(
    ozaki_metal_ctx_t *ctx,
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_zgemm_info_t *out_info);

/* Prepared-B caching for repeated complex A_i @ B on Metal GPU */
int ozaki_metal_prepare_b_zgemm(
    ozaki_metal_ctx_t *ctx,
    int order, int trans_b,
    int K, int N,
    const ozaki_complex64_t *B, int ldb,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_prepared_b_zgemm_t **out_pb);

int ozaki_metal_zgemm_prepared_b(
    ozaki_metal_ctx_t *ctx,
    int order, int trans_a,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_metal_prepared_b_zgemm_t *pb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_zgemm_info_t *out_info);

void ozaki_metal_prepared_b_zgemm_destroy(ozaki_metal_prepared_b_zgemm_t *pb);

#ifdef __cplusplus
}
#endif

#endif /* OZAKI_ZGEMM_H */
