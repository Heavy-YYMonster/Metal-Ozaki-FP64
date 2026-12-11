#ifndef OZAKI_METAL_SHARED_H
#define OZAKI_METAL_SHARED_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#else
#include <stdint.h>
#endif

#define OZAKI_MTL_MAX_MODULI 24
#define OZAKI_MTL_MAX_LIMBS  24

typedef struct ozaki_mtl_gemm_params_t {
    int32_t M;
    int32_t N;
    int32_t M_pad;
    int32_t N_pad;
    int32_t K_pad;
    int32_t k_offset;
    int32_t k_len;
    int32_t accumulate_rem;
#if defined(__cplusplus) && !defined(__METAL_VERSION__)
    int32_t swizzle_log2 = 0; /* 0 = identity (default on M2), 1..4 = 2D col-panel swizzle */
    int32_t pad_swizzle = 0;
#else
    int32_t swizzle_log2; /* 0 = identity (default on M2), 1..4 = 2D col-panel swizzle */
    int32_t pad_swizzle;
#endif
} ozaki_mtl_gemm_params_t;

typedef struct {
    int32_t rows;
    int32_t cols;
    int32_t rows_pad;
    int32_t cols_pad;
    int32_t s;
    int32_t pad0;
} ozaki_mtl_encode_params_t;

typedef struct {
    int32_t  rows;        /* logical output vector count (M for A, N for B) */
    int32_t  cols;        /* logical inner K dim */
    int32_t  rows_pad;
    int32_t  cols_pad;
    int32_t  s;
    int32_t  pad0;
    uint32_t vec_stride;  /* stride between logical vectors in doubles */
    uint32_t elem_stride; /* stride along K within a vector in doubles */
} ozaki_mtl_encode_strided_params_t;

typedef struct {
    int32_t  s;
    int32_t  M;
    int32_t  N;
    int32_t  M_nlimbs;
    int32_t  M_half_nlimbs;
    int32_t  pad0;
    uint32_t m[OZAKI_MTL_MAX_MODULI];
    float    q_weight_f32[OZAKI_MTL_MAX_MODULI];
    uint16_t M_limbs[OZAKI_MTL_MAX_LIMBS];
    uint16_t M_half_limbs[OZAKI_MTL_MAX_LIMBS];
    uint16_t Mi_yi_limbs[OZAKI_MTL_MAX_MODULI][OZAKI_MTL_MAX_LIMBS];
    int32_t  Mi_yi_nlimbs[OZAKI_MTL_MAX_MODULI];
    uint32_t fixed96_w[OZAKI_MTL_MAX_MODULI][3];
    uint32_t fixed128_w[OZAKI_MTL_MAX_MODULI][4];
} ozaki_mtl_crt_params_t;

typedef struct {
    int32_t  alpha_kind;       /* 0=zero, 1=one, 2=pow2, 3=general */
    int32_t  alpha_sign;
    int32_t  alpha_exp2;
    int32_t  alpha_nlimbs;
    uint16_t alpha_limbs[4];
    int32_t  beta_kind;        /* 0=zero, 1=one, 2=neg_one, 3=general */
    int32_t  pad0;
    uint32_t beta_lo;
    uint32_t beta_hi;
    uint32_t c_row_stride;     /* in elements (doubles) */
    uint32_t c_col_stride;     /* in elements (doubles) */
} ozaki_mtl_crt_epilogue_t;

#if defined(__cplusplus) || defined(__METAL_VERSION__)
static_assert(sizeof(ozaki_mtl_gemm_params_t) == 40, "ozaki_mtl_gemm_params_t size mismatch");
static_assert(sizeof(ozaki_mtl_encode_params_t) == 24, "ozaki_mtl_encode_params_t size mismatch");
static_assert(sizeof(ozaki_mtl_encode_strided_params_t) == 32, "ozaki_mtl_encode_strided_params_t size mismatch");
static_assert(sizeof(ozaki_mtl_crt_params_t) == 2232, "ozaki_mtl_crt_params_t size mismatch");
static_assert(sizeof(ozaki_mtl_crt_epilogue_t) == 48, "ozaki_mtl_crt_epilogue_t size mismatch");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(ozaki_mtl_gemm_params_t) == 40, "ozaki_mtl_gemm_params_t size mismatch");
_Static_assert(sizeof(ozaki_mtl_encode_params_t) == 24, "ozaki_mtl_encode_params_t size mismatch");
_Static_assert(sizeof(ozaki_mtl_encode_strided_params_t) == 32, "ozaki_mtl_encode_strided_params_t size mismatch");
_Static_assert(sizeof(ozaki_mtl_crt_params_t) == 2232, "ozaki_mtl_crt_params_t size mismatch");
_Static_assert(sizeof(ozaki_mtl_crt_epilogue_t) == 48, "ozaki_mtl_crt_epilogue_t size mismatch");
#endif

#endif /* OZAKI_METAL_SHARED_H */
