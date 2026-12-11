#ifndef OZAKI_METAL_ZGEMM_SHARED_H
#define OZAKI_METAL_ZGEMM_SHARED_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#else
#include <stddef.h>
#include <stdint.h>
#endif

#define OZAKI_MTL_Z2M_MAX_MODULI 22
#define OZAKI_MTL_Z2M_MAX_LIMBS  16 /* 16 * 16 = 256 bits (22 moduli need <= 10 limbs) */

/* Shared status_flag bitmask for ZGEMM 2M single-CB pipeline */
#define OZ_ZFLAG_NONFINITE   1u
#define OZ_ZFLAG_AMBIGUOUS   2u
#define OZ_ZFLAG_IMBALANCED  4u

typedef struct {
    int32_t exponent;
    float   norm_square;
} ozaki_mtl_z2m_scale_stats_t;

typedef struct {
    uint32_t m[OZAKI_MTL_Z2M_MAX_MODULI];
    uint32_t r[OZAKI_MTL_Z2M_MAX_MODULI]; /* r[t]^2 === -1 (mod m[t]) */
} ozaki_mtl_z2m_moduli_buf_t;

typedef struct {
    int32_t  rows;                 /* logical output vector count (M for A, N for B) */
    int32_t  cols;                 /* logical inner K dim */
    int32_t  rows_pad;             /* full padded M_pad or N_pad */
    int32_t  cols_pad;             /* padded K_pad (multiple of 4) */
    int32_t  s;                    /* number of 4k+1 moduli (1..22); writes 2*s planes */
    uint32_t conj_flag;            /* 0 = no conj, 1 = ConjTrans (flip im sign bit inline) */
    uint32_t vec_stride;           /* stride between logical vectors in complex64 (uint4) elems */
    uint32_t elem_stride;          /* stride along K within a vector in complex64 (uint4) elems */
    int32_t  imbalance_delta_bits; /* >0: check |peak_re - peak_im| > delta; 0: disabled */
    uint32_t row_offset;           /* starting global vector index */
    uint32_t total_rows;           /* full logical M or N */
    uint32_t pad0;
} ozaki_mtl_z2m_encode_params_t;

typedef struct {
    int32_t  rows;                 /* real rows covered by this chunk */
    int32_t  cols;                 /* logical inner K */
    int32_t  rows_pad;             /* full padded M_pad or N_pad */
    int32_t  cols_pad;             /* padded K_pad (multiple of 4) */
    int32_t  s;                    /* number of 4k+1 moduli (1..22) */
    uint32_t conj_flag;            /* 0 = no conj, 1 = ConjTrans (flip im sign bit inline) */
    uint32_t vec_stride;           /* stride between vectors in complex64 (uint4) elems */
    uint32_t elem_stride;          /* stride along K in complex64 (uint4) elems */
    int32_t  imbalance_delta_bits; /* default 12; 0 disables imbalance detection */
    uint32_t row_offset;           /* starting global vector index */
    uint32_t total_rows;           /* full logical M or N */
    uint32_t allow_gpu_accept;     /* 1 if GPU finalize may accept shifts */
    int32_t  half_budget_int;
    float    half_budget_frac;
    float    inv_one_minus_margin;
    float    inv_one_plus_margin;
    float    fp32_margin;
    float    max_norm_square;
    uint32_t pad0;
    uint32_t pad1;
} ozaki_mtl_z2m_fused_se_params_t;

typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t row_stride; /* in complex64 (uint4) elems */
    uint32_t col_stride; /* in complex64 (uint4) elems */
} ozaki_mtl_z2m_finite_params_t;

typedef struct {
    int32_t  s;
    int32_t  M;
    int32_t  N;
    int32_t  M_nlimbs;
    int32_t  M_half_nlimbs;
    int32_t  pad0;
    uint32_t m[OZAKI_MTL_Z2M_MAX_MODULI];
    uint32_t inv2[OZAKI_MTL_Z2M_MAX_MODULI];
    uint32_t inv2r[OZAKI_MTL_Z2M_MAX_MODULI];
    float    q_weight_f32[OZAKI_MTL_Z2M_MAX_MODULI];
    uint16_t M_limbs[OZAKI_MTL_Z2M_MAX_LIMBS];
    uint16_t M_half_limbs[OZAKI_MTL_Z2M_MAX_LIMBS];
    uint16_t Mi_yi_limbs[OZAKI_MTL_Z2M_MAX_MODULI][OZAKI_MTL_Z2M_MAX_LIMBS];
    int32_t  Mi_yi_nlimbs[OZAKI_MTL_Z2M_MAX_MODULI];
} ozaki_mtl_z2m_crt_params_t;

typedef struct {
    int32_t  alpha_re_kind;     /* 0=zero, 1=one, 2=pow2, 3=general */
    int32_t  alpha_re_sign;
    int32_t  alpha_re_exp2;
    int32_t  alpha_re_nlimbs;
    uint16_t alpha_re_limbs[4];

    int32_t  alpha_im_kind;     /* 0=zero, 1=one, 2=pow2, 3=general */
    int32_t  alpha_im_sign;
    int32_t  alpha_im_exp2;
    int32_t  alpha_im_nlimbs;
    uint16_t alpha_im_limbs[4];

    int32_t  beta_kind;         /* 0=(0,0) [write-only C], 1=(1,0), 2=(-1,0), 3=(real,0), 4=general */
    int32_t  pad0;
    uint32_t beta_re_lo;
    uint32_t beta_re_hi;
    uint32_t beta_im_lo;
    uint32_t beta_im_hi;

    uint32_t c_row_stride;      /* in complex64 (uint4) elems */
    uint32_t c_col_stride;      /* in complex64 (uint4) elems */
} ozaki_mtl_z2m_epilogue_t;

/* Additive internal structs for coalesced 2D column scaling of transposed ZGEMM operands. */
typedef struct {
    int32_t peak;
    int32_t peak_re;
    int32_t peak_im;
    float   norm_square;
} ozaki_mtl_z2m_col_partial_t;

typedef struct {
    uint32_t vectors;
    uint32_t length;
    uint32_t vec_stride;
    uint32_t elem_stride;
    uint32_t chunk_k;
    uint32_t chunks;
    uint32_t pad0;
    uint32_t pad1;
} ozaki_mtl_z2m_col_chunk_params_t;

typedef struct {
    uint32_t vectors;
    uint32_t chunks;
    int32_t  imbalance_delta_bits;
    uint32_t allow_gpu_accept;
    int32_t  half_budget_int;
    float    half_budget_frac;
    float    inv_one_minus_margin;
    float    inv_one_plus_margin;
    float    fp32_margin;
    float    max_norm_square;
    uint32_t pad0;
    uint32_t pad1;
} ozaki_mtl_z2m_col_reduce_params_t;

/* Additive internal structs for GPU-accelerated 4M ZGEMM deinterleave & epilogue. */
typedef struct {
    uint32_t out_rows;
    uint32_t out_cols;
    uint32_t in_row_stride;
    uint32_t in_col_stride;
    uint32_t conj_flag;
    uint32_t nz_re_bit;
    uint32_t nz_im_bit;
    uint32_t pad0;
} ozaki_mtl_z4m_deint_params_t;

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t c_row_stride;
    uint32_t c_col_stride;
    uint32_t alpha_re_lo;
    uint32_t alpha_re_hi;
    uint32_t alpha_im_lo;
    uint32_t alpha_im_hi;
    uint32_t beta_re_lo;
    uint32_t beta_re_hi;
    uint32_t beta_im_lo;
    uint32_t beta_im_hi;
    uint32_t alpha_flags;  /* bit0=has_ar, bit1=has_ai, bit2=alpha_one */
    uint32_t beta_kind;    /* 0=(0,0), 1=(1,0), 2=(-1,0), 3=(real,0), 4=general */
    uint32_t q_zero_flags; /* bit0=q_re_is_zero, bit1=q_im_is_zero */
    uint32_t pad0;
} ozaki_mtl_z4m_epilogue_params_t;

typedef struct {
    uint32_t N;
    uint32_t c_row_stride;
    uint32_t c_col_stride;
    uint32_t alpha_lo;
    uint32_t alpha_hi;
    uint32_t beta_lo;
    uint32_t beta_hi;
    uint32_t beta_kind;    /* 0=zero, 1=one, 2=neg_one, 3=general real */
    uint32_t flags;        /* bit0=has_re, bit1=has_im */
    uint32_t pad0;
} ozaki_mtl_z4m_zherk_epilogue_params_t;

#if defined(__cplusplus) || defined(__METAL_VERSION__)
static_assert(sizeof(ozaki_mtl_z2m_scale_stats_t) == 8, "ozaki_mtl_z2m_scale_stats_t size mismatch");
static_assert(sizeof(ozaki_mtl_z2m_moduli_buf_t) == 176, "ozaki_mtl_z2m_moduli_buf_t size mismatch");
static_assert(sizeof(ozaki_mtl_z2m_encode_params_t) == 48, "ozaki_mtl_z2m_encode_params_t size mismatch");
static_assert(sizeof(ozaki_mtl_z2m_fused_se_params_t) == 80, "ozaki_mtl_z2m_fused_se_params_t size mismatch");
static_assert(sizeof(ozaki_mtl_z2m_finite_params_t) == 16, "ozaki_mtl_z2m_finite_params_t size mismatch");
static_assert(sizeof(ozaki_mtl_z2m_crt_params_t) == 1232, "ozaki_mtl_z2m_crt_params_t size mismatch");
static_assert(sizeof(ozaki_mtl_z2m_epilogue_t) == 80, "ozaki_mtl_z2m_epilogue_t size mismatch");
static_assert(sizeof(ozaki_mtl_z2m_col_partial_t) == 16, "ozaki_mtl_z2m_col_partial_t size mismatch");
static_assert(sizeof(ozaki_mtl_z2m_col_chunk_params_t) == 32, "ozaki_mtl_z2m_col_chunk_params_t size mismatch");
static_assert(sizeof(ozaki_mtl_z2m_col_reduce_params_t) == 48, "ozaki_mtl_z2m_col_reduce_params_t size mismatch");
static_assert(sizeof(ozaki_mtl_z4m_deint_params_t) == 32, "ozaki_mtl_z4m_deint_params_t size mismatch");
static_assert(sizeof(ozaki_mtl_z4m_epilogue_params_t) == 64, "ozaki_mtl_z4m_epilogue_params_t size mismatch");
static_assert(sizeof(ozaki_mtl_z4m_zherk_epilogue_params_t) == 40, "ozaki_mtl_z4m_zherk_epilogue_params_t size mismatch");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(ozaki_mtl_z2m_scale_stats_t) == 8, "ozaki_mtl_z2m_scale_stats_t size mismatch");
_Static_assert(sizeof(ozaki_mtl_z2m_moduli_buf_t) == 176, "ozaki_mtl_z2m_moduli_buf_t size mismatch");
_Static_assert(sizeof(ozaki_mtl_z2m_encode_params_t) == 48, "ozaki_mtl_z2m_encode_params_t size mismatch");
_Static_assert(sizeof(ozaki_mtl_z2m_fused_se_params_t) == 80, "ozaki_mtl_z2m_fused_se_params_t size mismatch");
_Static_assert(sizeof(ozaki_mtl_z2m_finite_params_t) == 16, "ozaki_mtl_z2m_finite_params_t size mismatch");
_Static_assert(sizeof(ozaki_mtl_z2m_crt_params_t) == 1232, "ozaki_mtl_z2m_crt_params_t size mismatch");
_Static_assert(sizeof(ozaki_mtl_z2m_epilogue_t) == 80, "ozaki_mtl_z2m_epilogue_t size mismatch");
_Static_assert(sizeof(ozaki_mtl_z2m_col_partial_t) == 16, "ozaki_mtl_z2m_col_partial_t size mismatch");
_Static_assert(sizeof(ozaki_mtl_z2m_col_chunk_params_t) == 32, "ozaki_mtl_z2m_col_chunk_params_t size mismatch");
_Static_assert(sizeof(ozaki_mtl_z2m_col_reduce_params_t) == 48, "ozaki_mtl_z2m_col_reduce_params_t size mismatch");
_Static_assert(sizeof(ozaki_mtl_z4m_deint_params_t) == 32, "ozaki_mtl_z4m_deint_params_t size mismatch");
_Static_assert(sizeof(ozaki_mtl_z4m_epilogue_params_t) == 64, "ozaki_mtl_z4m_epilogue_params_t size mismatch");
_Static_assert(sizeof(ozaki_mtl_z4m_zherk_epilogue_params_t) == 40, "ozaki_mtl_z4m_zherk_epilogue_params_t size mismatch");
#endif

#if !defined(__METAL_VERSION__) && defined(__OBJC__) && defined(__cplusplus)
#import <Metal/Metal.h>
#include <mutex>
#include "ozaki_zgemm.h"
#include "ozaki_metal_internal.h"

/* Positive sentinel returned by internal complex buffer/ZHERK entry points when an active
 * operand is non-finite before any write to C (C is guaranteed 100% untouched). */
enum {
    OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE = 1,
};

struct ozaki_metal_zgemm_async_job;

struct OzakiMetalZL21Encoding {
    id<MTLBuffer> source = nil;
    size_t byte_offset = 0;
    uint32_t vec_stride = 0;
    uint32_t elem_stride = 0;
    int rows = 0;
    int k = 0;
    int rows_pad = 0;
    int k_pad = 0;
    int s = 0;
    int tile_m = 0;
    int tile_n = 0;
    int tile_sg = 0;
    int k_block = 0;
    bool conj = false;
    bool valid = false;
};

/* Pre-bound shared MTLBuffer entry for complex ZGEMM (zero-copy submatrix views,
 * optional c_known_finite to skip redundant C finiteness scans, and 1-bit out_c_nonfinite
 * CRT overflow tracking). Returns 0 on success, OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE (1)
 * if active operand is non-finite leaving C untouched, <0 on error. */
int ozaki_metal_zgemm_blas_buffers_sync(
    ozaki_metal_ctx_t *ctx,
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    ozaki_complex64_t beta, ozaki_metal_buf_view C,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_zgemm_info_t *out_info,
    bool c_known_finite = false,
    bool *out_c_nonfinite = nullptr);

/* Native Lower-Triangular Hermitian Rank-K update on pre-bound shared MTLBuffers (ColMajor):
 *   lower(C) <- alpha * L * L^H + beta * lower(C)
 * Encodes L ONCE (unconjugated), runs single s-plane MPP INT8 GEMM (50% fewer FLOPs vs full
 * 2M ZGEMM, 50% smaller C_rem buffer), and applies compact upper-tri 16x16 tiled CRT writeback
 * (ColMajor lower == RowMajor upper) preserving strict upper(C) bit-for-bit and diag.im on beta=1.
 * Automatically falls back to exact lower-only 4M on imbalance when zgemm_algo == AUTO.
 * Returns 0 on success, OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE (1) on pre-write non-finite, <0 on error. */
int ozaki_metal_zherk_buffers_sync(
    ozaki_metal_ctx_t *ctx,
    int N, int K,
    double alpha, ozaki_metal_buf_view L,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_zgemm_info_t *out_info,
    bool c_known_finite = false,
    bool *out_c_nonfinite = nullptr);

/* Wait for an asynchronously submitted complex ZGEMM job, resolving deferred FAST scale
 * / 2M->4M fallback if needed, populating out_info and out_c_nonfinite, and releasing the
 * job handle. Returns 0 on success, OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE (1) on non-finite, <0 on error. */
int ozaki_metal_zgemm_async_wait_ex(
    struct ozaki_metal_zgemm_async_job *job,
    ozaki_metal_zgemm_info_t *out_info,
    bool *out_c_nonfinite = nullptr);

/* Guarded L21 reuse lease across ZPOTRF (RP -> RR ZHERK) and ZGETRF (A_strip -> A_right).
 * Encodes L21 ONCE in update_strip into st->buf_B_mod + st->buf_nu (via RowMajor C^T transpose),
 * holds ZgemmMetalState::mutex until update_rr / submit_right consumes it (or releases cleanly
 * on destruction / imbalance / error). Zero deadlock with CPU panel/TRSM threads. */
class OzakiMetalZL21Lease {
public:
    explicit OzakiMetalZL21Lease(ozaki_metal_ctx_t *ctx) : ctx_(ctx) {}
    OzakiMetalZL21Lease(const OzakiMetalZL21Lease &) = delete;
    OzakiMetalZL21Lease &operator=(const OzakiMetalZL21Lease &) = delete;

    /* ColMajor strip update: C(m, n) -= L21(m, k) * op_B(k, n), caching encoded L21 in buf_B_mod.
     * trans_b is OZAKI_CONJ_TRANS for ZPOTRF RP (L21_r * L21_p^H) or OZAKI_NO_TRANS for ZGETRF (L21 * U12). */
    int update_strip(
        int trans_b, int m, int n, int k,
        ozaki_metal_buf_view L21, ozaki_metal_buf_view B, ozaki_metal_buf_view C,
        const ozaki_metal_zgemm_options_t *options,
        ozaki_metal_zgemm_info_t *out_info,
        bool allow_reuse,
        bool c_known_finite = false,
        bool *out_c_nonfinite = nullptr);

    /* ColMajor lower ZHERK: lower(C(r, r)) -= L21(r, k) * L21(r, k)^H, reusing cached L21! */
    int update_rr(
        int r, int k,
        ozaki_metal_buf_view L21, ozaki_metal_buf_view C,
        const ozaki_metal_zgemm_options_t *options,
        ozaki_metal_zgemm_info_t *out_info,
        bool c_known_finite = false,
        bool *out_c_nonfinite = nullptr);

    /* ColMajor async right update for ZGETRF: C(m, n) -= L21(m, k) * U12(k, n), reusing cached L21!
     * Submits GPU CB asynchronously (zero pre-commit stall) and returns immediately so caller can
     * overlap CPU next-panel factorization before calling ozaki_metal_zgemm_async_wait_ex. */
    int submit_right_async(
        int m, int n, int k,
        ozaki_metal_buf_view L21, ozaki_metal_buf_view U12, ozaki_metal_buf_view C,
        const ozaki_metal_zgemm_options_t *options,
        struct ozaki_metal_zgemm_async_job **out_job,
        bool c_known_finite = false);

private:
    ozaki_metal_ctx_t *ctx_;
    std::unique_lock<std::mutex> lock_;
    OzakiMetalZL21Encoding encoding_;
};
#endif /* !__METAL_VERSION__ && __OBJC__ && __cplusplus */

#endif /* OZAKI_METAL_ZGEMM_SHARED_H */
