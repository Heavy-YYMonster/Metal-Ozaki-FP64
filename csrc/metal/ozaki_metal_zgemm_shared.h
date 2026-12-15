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

/* The separately compiled low-s 2M shaders do not expose the 4M ZHERK entry. */
#if !defined(__METAL_VERSION__) || !defined(OZAKI_Z2M_CRT_LOW_S)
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
#endif

#if defined(__cplusplus) || defined(__METAL_VERSION__)
static_assert(__builtin_offsetof(ozaki_mtl_z2m_scale_stats_t, exponent) == 0, "scale_stats.exponent offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_scale_stats_t, norm_square) == 4, "scale_stats.norm_square offset");

static_assert(__builtin_offsetof(ozaki_mtl_z2m_moduli_buf_t, m) == 0, "moduli_buf.m offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_moduli_buf_t, r) == 88, "moduli_buf.r offset");

static_assert(__builtin_offsetof(ozaki_mtl_z2m_encode_params_t, rows) == 0, "encode_params.rows offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_encode_params_t, cols) == 4, "encode_params.cols offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_encode_params_t, rows_pad) == 8, "encode_params.rows_pad offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_encode_params_t, cols_pad) == 12, "encode_params.cols_pad offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_encode_params_t, s) == 16, "encode_params.s offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_encode_params_t, conj_flag) == 20, "encode_params.conj_flag offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_encode_params_t, vec_stride) == 24, "encode_params.vec_stride offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_encode_params_t, elem_stride) == 28, "encode_params.elem_stride offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_encode_params_t, imbalance_delta_bits) == 32, "encode_params.imbalance_delta_bits offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_encode_params_t, row_offset) == 36, "encode_params.row_offset offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_encode_params_t, total_rows) == 40, "encode_params.total_rows offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_encode_params_t, pad0) == 44, "encode_params.pad0 offset");

static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, rows) == 0, "fused_se.rows offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, cols) == 4, "fused_se.cols offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, rows_pad) == 8, "fused_se.rows_pad offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, cols_pad) == 12, "fused_se.cols_pad offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, s) == 16, "fused_se.s offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, conj_flag) == 20, "fused_se.conj_flag offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, vec_stride) == 24, "fused_se.vec_stride offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, elem_stride) == 28, "fused_se.elem_stride offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, imbalance_delta_bits) == 32, "fused_se.imbalance_delta_bits offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, row_offset) == 36, "fused_se.row_offset offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, total_rows) == 40, "fused_se.total_rows offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, allow_gpu_accept) == 44, "fused_se.allow_gpu_accept offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, half_budget_int) == 48, "fused_se.half_budget_int offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, half_budget_frac) == 52, "fused_se.half_budget_frac offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, inv_one_minus_margin) == 56, "fused_se.inv_one_minus_margin offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, inv_one_plus_margin) == 60, "fused_se.inv_one_plus_margin offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, fp32_margin) == 64, "fused_se.fp32_margin offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, max_norm_square) == 68, "fused_se.max_norm_square offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, pad0) == 72, "fused_se.pad0 offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_fused_se_params_t, pad1) == 76, "fused_se.pad1 offset");

static_assert(__builtin_offsetof(ozaki_mtl_z2m_finite_params_t, rows) == 0, "finite_params.rows offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_finite_params_t, cols) == 4, "finite_params.cols offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_finite_params_t, row_stride) == 8, "finite_params.row_stride offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_finite_params_t, col_stride) == 12, "finite_params.col_stride offset");

static_assert(__builtin_offsetof(ozaki_mtl_z2m_crt_params_t, s) == 0, "crt_params.s offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_crt_params_t, M) == 4, "crt_params.M offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_crt_params_t, N) == 8, "crt_params.N offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_crt_params_t, M_nlimbs) == 12, "crt_params.M_nlimbs offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_crt_params_t, M_half_nlimbs) == 16, "crt_params.M_half_nlimbs offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_crt_params_t, pad0) == 20, "crt_params.pad0 offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_crt_params_t, m) == 24, "crt_params.m offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_crt_params_t, inv2) == 112, "crt_params.inv2 offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_crt_params_t, inv2r) == 200, "crt_params.inv2r offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_crt_params_t, q_weight_f32) == 288, "crt_params.q_weight_f32 offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_crt_params_t, M_limbs) == 376, "crt_params.M_limbs offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_crt_params_t, M_half_limbs) == 408, "crt_params.M_half_limbs offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_crt_params_t, Mi_yi_limbs) == 440, "crt_params.Mi_yi_limbs offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_crt_params_t, Mi_yi_nlimbs) == 1144, "crt_params.Mi_yi_nlimbs offset");

static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_re_kind) == 0, "epilogue.alpha_re_kind offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_re_sign) == 4, "epilogue.alpha_re_sign offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_re_exp2) == 8, "epilogue.alpha_re_exp2 offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_re_nlimbs) == 12, "epilogue.alpha_re_nlimbs offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_re_limbs) == 16, "epilogue.alpha_re_limbs offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_im_kind) == 24, "epilogue.alpha_im_kind offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_im_sign) == 28, "epilogue.alpha_im_sign offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_im_exp2) == 32, "epilogue.alpha_im_exp2 offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_im_nlimbs) == 36, "epilogue.alpha_im_nlimbs offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_im_limbs) == 40, "epilogue.alpha_im_limbs offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, beta_kind) == 48, "epilogue.beta_kind offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, pad0) == 52, "epilogue.pad0 offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, beta_re_lo) == 56, "epilogue.beta_re_lo offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, beta_re_hi) == 60, "epilogue.beta_re_hi offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, beta_im_lo) == 64, "epilogue.beta_im_lo offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, beta_im_hi) == 68, "epilogue.beta_im_hi offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, c_row_stride) == 72, "epilogue.c_row_stride offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, c_col_stride) == 76, "epilogue.c_col_stride offset");

static_assert(__builtin_offsetof(ozaki_mtl_z2m_col_partial_t, peak) == 0, "col_partial.peak offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_col_partial_t, peak_re) == 4, "col_partial.peak_re offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_col_partial_t, peak_im) == 8, "col_partial.peak_im offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_col_partial_t, norm_square) == 12, "col_partial.norm_square offset");

static_assert(__builtin_offsetof(ozaki_mtl_z2m_col_chunk_params_t, vectors) == 0, "col_chunk.vectors offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_col_chunk_params_t, chunks) == 20, "col_chunk.chunks offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_col_reduce_params_t, vectors) == 0, "col_reduce.vectors offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_col_reduce_params_t, max_norm_square) == 36, "col_reduce.max_norm_square offset");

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
#if !defined(__METAL_VERSION__) || !defined(OZAKI_Z2M_CRT_LOW_S)
static_assert(sizeof(ozaki_mtl_z4m_zherk_epilogue_params_t) == 40, "ozaki_mtl_z4m_zherk_epilogue_params_t size mismatch");
#endif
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

#endif /* OZAKI_METAL_ZGEMM_SHARED_H */
