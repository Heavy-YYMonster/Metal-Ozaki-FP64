#ifdef OZAKI_ZHERK_MPP

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#ifndef OZAKI_TILE_SM
#define OZAKI_TILE_SM 32
#endif
#ifndef OZAKI_TILE_SN
#define OZAKI_TILE_SN 32
#endif
#ifndef OZAKI_TILE_NSG
#define OZAKI_TILE_NSG 1
#endif

struct ozaki_mtl_gemm_params_t {
    int32_t M;
    int32_t N;
    int32_t M_pad;
    int32_t N_pad;
    int32_t K_pad;
    int32_t k_offset;
    int32_t k_len;
    int32_t accumulate_rem;
    int32_t swizzle_log2;
    int32_t pad_swizzle;
};

static_assert(sizeof(ozaki_mtl_gemm_params_t) == 40, "ozaki_mtl_gemm_params_t size mismatch");

struct ZherkRecipTable { uint value[257]; };
constexpr ZherkRecipTable make_zherk_recip_table() {
    ZherkRecipTable table = {};
    for (uint m = 2; m <= 256; ++m) table.value[m] = 0xffffffffu / m;
    return table;
}
constant constexpr ZherkRecipTable zherk_mod_recip = make_zherk_recip_table();

struct ZherkBiasTable { uint value[257]; };
constexpr ZherkBiasTable make_zherk_bias_table() {
    ZherkBiasTable table = {};
    for (uint m = 2; m <= 255; ++m) table.value[m] = 0x80000000u % m;
    return table;
}
constant constexpr ZherkBiasTable zherk_mod_bias = make_zherk_bias_table();

inline uint zherk_reduce_u32(uint x, uint m, uint reciprocal) {
    uint r = x - mulhi(x, reciprocal) * m;
    return r >= m ? r - m : r;
}

inline uint8_t zherk_exact_mod_i32_u8(int32_t x, uint m, uint reciprocal, uint bias) {
    uint r = zherk_reduce_u32(as_type<uint>(x) ^ 0x80000000u, m, reciprocal);
    r = (r >= bias) ? (r - bias) : (r + m - bias);
    return (uint8_t)r;
}

inline void zherk_store_mod_u8(
    device uint8_t *out, size_t pos, int32_t x, uint m, uint reciprocal, uint bias, bool accumulate)
{
    uint r = zherk_exact_mod_i32_u8(x, m, reciprocal, bias);
    if (accumulate) {
        r += (uint)out[pos];
        if (r >= m) r -= m;
    }
    out[pos] = (uint8_t)r;
}

inline uint2 zherk_swizzle_tile_xy(uint2 tgid_xy, int tiles_n, int tiles_m, int swizzle_log2) {
    if (swizzle_log2 <= 0 || tiles_n <= 0 || tiles_m <= 0) {
        return tgid_xy;
    }
    const uint sw = (uint)(swizzle_log2 > 4 ? 4 : swizzle_log2);
    const uint group_n = 1u << sw;
    const uint tn = (uint)tiles_n;
    const uint tm = (uint)tiles_m;

    const uint idx = tgid_xy.y * tn + tgid_xy.x;
    const uint band_tiles = tm * group_n;
    const uint band = idx / band_tiles;
    const uint band_x0 = band << sw;
    const uint in_band = idx - band * band_tiles;
    const uint band_w = (tn - band_x0 < group_n) ? (tn - band_x0) : group_n;

    const uint out_y = in_band / band_w;
    const uint out_x = band_x0 + (in_band - out_y * band_w);
    return uint2(out_x, out_y);
}

/* Native 2M Gaussian-CRT ZHERK MPP INT8 GEMM (s planes instead of 2s):
 * Given a single unconjugated L_mod buffer of layout [2*s, N_pad, K_pad] where
 * plane 2*t = L^+_t and plane 2*t+1 = L^-_t, computes for t = tgid.z in [0, s):
 *   C_rem[t][r, c] = (L^-_t * (L^+_t)^T)[r, c] mod m_t
 * Then for RowMajor upper (c >= r) == ColMajor lower (i >= j):
 *   C_+[r, c] = C_rem[t][r, c],  C_-[r, c] = C_rem[t][c, r]  (exact Hermitian identity!)
 * Cuts FLOPs and C_rem memory by 2x with full 2D swizzled Apple10 MPP occupancy. */
inline void z2m_mpp_zherk_mod_u8_impl(
    device int8_t *L_mod,
    device uint8_t *C_rem,
    constant uint *moduli_2s,
    constant ozaki_mtl_gemm_params_t &p,
    uint3 tgid)
{
    if (p.k_len <= 0) return;
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    const uint2 tile = zherk_swizzle_tile_xy(tgid.xy, p.N_pad / SN, p.M_pad / SM, p.swizzle_log2);

    const size_t plane_in = (size_t)p.M_pad * (size_t)p.K_pad;
    const size_t a_off = (size_t)(2u * tgid.z + 1u) * plane_in + (size_t)p.k_offset;
    const size_t b_off = (size_t)(2u * tgid.z)      * plane_in + (size_t)p.k_offset;
    const size_t c_off = (size_t)tgid.z * (size_t)p.M * (size_t)p.N;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        L_mod + a_off, dextents<int32_t, 2>(p.k_len, p.M_pad), array<int32_t, 2>{1, p.K_pad});
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        L_mod + b_off, dextents<int32_t, 2>(p.k_len, p.N_pad), array<int32_t, 2>{1, p.K_pad});

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<OZAKI_TILE_NSG>> op;

    auto mA = A.slice(0, (int)(tile.y * SM));
    auto mB = B.slice(0, (int)(tile.x * SN));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    op.run(mA, mB, cT);

    const uint m_val = moduli_2s[2u * tgid.z];
    const uint recip = zherk_mod_recip.value[m_val];
    const uint bias  = zherk_mod_bias.value[m_val];
    const int base_row = (int)(tile.y * SM);
    const int base_col = (int)(tile.x * SN);
    const bool accum = p.accumulate_rem != 0;

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int col = base_col + idx[0];
            int row = base_row + idx[1];
            if (row < p.M && col < p.N) {
                size_t pos = c_off + (size_t)row * (size_t)p.N + (size_t)col;
                zherk_store_mod_u8(C_rem, pos, cT[i], m_val, recip, bias, accum);
            }
        }
    }
}

inline void z2m_mpp_zherk_mod_u8_aligned_impl(
    device int8_t *L_mod,
    device uint8_t *C_rem,
    constant uint *moduli_2s,
    constant ozaki_mtl_gemm_params_t &p,
    uint3 tgid)
{
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    const uint2 tile = zherk_swizzle_tile_xy(tgid.xy, p.N / SN, p.M / SM, p.swizzle_log2);

    const size_t plane_in = (size_t)p.M * (size_t)p.K_pad;
    const size_t a_off = (size_t)(2u * tgid.z + 1u) * plane_in;
    const size_t b_off = (size_t)(2u * tgid.z)      * plane_in;
    const size_t c_off = (size_t)tgid.z * (size_t)p.M * (size_t)p.N;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        L_mod + a_off, dextents<int32_t, 2>(p.K_pad, p.M));
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        L_mod + b_off, dextents<int32_t, 2>(p.K_pad, p.N));

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<OZAKI_TILE_NSG>> op;

    auto mA = A.slice(0, (int)(tile.y * SM));
    auto mB = B.slice(0, (int)(tile.x * SN));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    op.run(mA, mB, cT);

    const uint m_val = moduli_2s[2u * tgid.z];
    const uint recip = zherk_mod_recip.value[m_val];
    const uint bias  = zherk_mod_bias.value[m_val];
    const int base_row = (int)(tile.y * SM);
    const int base_col = (int)(tile.x * SN);

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint r = zherk_reduce_u32(as_type<uint>(cT[i]) ^ 0x80000000u, m_val, recip);
            r = (r >= bias) ? (r - bias) : (r + m_val - bias);
            size_t pos = c_off + (size_t)(base_row + idx[1]) * (size_t)p.N + (size_t)(base_col + idx[0]);
            C_rem[pos] = (uint8_t)r;
        }
    }
}

kernel void z2m_mpp_zherk_mod_u8(
    device int8_t *L_mod [[buffer(0)]],
    device uint8_t *C_rem [[buffer(1)]],
    constant uint *moduli_2s [[buffer(2)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    z2m_mpp_zherk_mod_u8_impl(L_mod, C_rem, moduli_2s, p, tgid);
}

kernel void z2m_mpp_zherk_mod_u8_guarded(
    device int8_t *L_mod [[buffer(0)]],
    device uint8_t *C_rem [[buffer(1)]],
    constant uint *moduli_2s [[buffer(2)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(3)]],
    device const uint32_t *status_flag [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    z2m_mpp_zherk_mod_u8_impl(L_mod, C_rem, moduli_2s, p, tgid);
}

kernel void z2m_mpp_zherk_mod_u8_aligned(
    device int8_t *L_mod [[buffer(0)]],
    device uint8_t *C_rem [[buffer(1)]],
    constant uint *moduli_2s [[buffer(2)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    z2m_mpp_zherk_mod_u8_aligned_impl(L_mod, C_rem, moduli_2s, p, tgid);
}

kernel void z2m_mpp_zherk_mod_u8_aligned_guarded(
    device int8_t *L_mod [[buffer(0)]],
    device uint8_t *C_rem [[buffer(1)]],
    constant uint *moduli_2s [[buffer(2)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(3)]],
    device const uint32_t *status_flag [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    z2m_mpp_zherk_mod_u8_aligned_impl(L_mod, C_rem, moduli_2s, p, tgid);
}

#else /* !OZAKI_ZHERK_MPP */

#include <metal_stdlib>

using namespace metal;

/* ============================================================================
 * Self-Contained 2M Gaussian-CRT ZGEMM Shared ABI (matches ozaki_metal_zgemm_shared.h)
 * ============================================================================
 * Compiled with MTLLanguageVersion4_0 and MTLMathModeSafe. Zero binary64 hardware
 * types or fast-math approximations; all binary64 arithmetic uses bit-exact u32/u64. */

#define OZAKI_MTL_Z2M_MAX_MODULI 22
#define OZAKI_MTL_Z2M_MAX_LIMBS  16

#define OZ_ZFLAG_NONFINITE   1u
#define OZ_ZFLAG_AMBIGUOUS   2u
#define OZ_ZFLAG_IMBALANCED  4u

struct ozaki_mtl_z2m_scale_stats_t {
    int32_t exponent;
    float   norm_square;
};

struct ozaki_mtl_z2m_moduli_buf_t {
    uint32_t m[OZAKI_MTL_Z2M_MAX_MODULI];
    uint32_t r[OZAKI_MTL_Z2M_MAX_MODULI];
};

struct ozaki_mtl_z2m_encode_params_t {
    int32_t  rows;
    int32_t  cols;
    int32_t  rows_pad;
    int32_t  cols_pad;
    int32_t  s;
    uint32_t conj_flag;
    uint32_t vec_stride;
    uint32_t elem_stride;
    int32_t  imbalance_delta_bits;
    uint32_t row_offset;
    uint32_t total_rows;
    uint32_t pad0;
};

struct ozaki_mtl_z2m_fused_se_params_t {
    int32_t  rows;
    int32_t  cols;
    int32_t  rows_pad;
    int32_t  cols_pad;
    int32_t  s;
    uint32_t conj_flag;
    uint32_t vec_stride;
    uint32_t elem_stride;
    int32_t  imbalance_delta_bits;
    uint32_t row_offset;
    uint32_t total_rows;
    uint32_t allow_gpu_accept;
    int32_t  half_budget_int;
    float    half_budget_frac;
    float    inv_one_minus_margin;
    float    inv_one_plus_margin;
    float    fp32_margin;
    float    max_norm_square;
    uint32_t pad0;
    uint32_t pad1;
};

struct ozaki_mtl_z2m_finite_params_t {
    uint32_t rows;
    uint32_t cols;
    uint32_t row_stride;
    uint32_t col_stride;
};

struct ozaki_mtl_z2m_crt_params_t {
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
};

struct ozaki_mtl_z2m_epilogue_t {
    int32_t  alpha_re_kind;
    int32_t  alpha_re_sign;
    int32_t  alpha_re_exp2;
    int32_t  alpha_re_nlimbs;
    uint16_t alpha_re_limbs[4];

    int32_t  alpha_im_kind;
    int32_t  alpha_im_sign;
    int32_t  alpha_im_exp2;
    int32_t  alpha_im_nlimbs;
    uint16_t alpha_im_limbs[4];

    int32_t  beta_kind;
    int32_t  pad0;
    uint32_t beta_re_lo;
    uint32_t beta_re_hi;
    uint32_t beta_im_lo;
    uint32_t beta_im_hi;

    uint32_t c_row_stride;
    uint32_t c_col_stride;
};

struct ozaki_mtl_z2m_col_partial_t {
    int32_t peak;
    int32_t peak_re;
    int32_t peak_im;
    float   norm_square;
};

struct ozaki_mtl_z2m_col_chunk_params_t {
    uint32_t vectors;
    uint32_t length;
    uint32_t vec_stride;
    uint32_t elem_stride;
    uint32_t chunk_k;
    uint32_t chunks;
    uint32_t pad0;
    uint32_t pad1;
};

struct ozaki_mtl_z2m_col_reduce_params_t {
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
};

struct ozaki_mtl_z4m_deint_params_t {
    uint32_t out_rows;
    uint32_t out_cols;
    uint32_t in_row_stride;
    uint32_t in_col_stride;
    uint32_t conj_flag;
    uint32_t nz_re_bit;
    uint32_t nz_im_bit;
    uint32_t pad0;
};

struct ozaki_mtl_z4m_epilogue_params_t {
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
    uint32_t alpha_flags;
    uint32_t beta_kind;
    uint32_t q_zero_flags;
    uint32_t pad0;
};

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

static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_re_kind) == 0, "alpha_re_kind offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_re_sign) == 4, "alpha_re_sign offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_re_exp2) == 8, "alpha_re_exp2 offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_re_nlimbs) == 12, "alpha_re_nlimbs offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_re_limbs) == 16, "alpha_re_limbs offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_im_kind) == 24, "alpha_im_kind offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_im_sign) == 28, "alpha_im_sign offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_im_exp2) == 32, "alpha_im_exp2 offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_im_nlimbs) == 36, "alpha_im_nlimbs offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, alpha_im_limbs) == 40, "alpha_im_limbs offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, beta_kind) == 48, "beta_kind offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, pad0) == 52, "pad0 offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, beta_re_lo) == 56, "beta_re_lo offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, beta_re_hi) == 60, "beta_re_hi offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, beta_im_lo) == 64, "beta_im_lo offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, beta_im_hi) == 68, "beta_im_hi offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, c_row_stride) == 72, "c_row_stride offset");
static_assert(__builtin_offsetof(ozaki_mtl_z2m_epilogue_t, c_col_stride) == 76, "c_col_stride offset");

constant constexpr int kZ2mEncMi18[18] = {
    241, 233, 229, 221, 205, 197, 193, 181, 173, 157, 149, 137, 113, 109, 101, 97, 89, 73
};

#ifndef OZAKI_Z2M_CRT_LOW_S

/* ============================================================================
 * Compile-Time Modular Reduction Tables
 * ============================================================================ */

struct Z2mRecipTable { uint value[257]; };
constexpr Z2mRecipTable make_z2m_recip_table() {
    Z2mRecipTable table = {};
    for (uint m = 2; m <= 256; ++m) table.value[m] = 0xffffffffu / m;
    return table;
}
constant constexpr Z2mRecipTable z2m_recip = make_z2m_recip_table();

struct Z2mPow2ModTable { uint value[257]; };
constexpr Z2mPow2ModTable make_z2m_pow2_table(uint shift) {
    Z2mPow2ModTable table = {};
    for (uint m = 2; m <= 256; ++m) {
        uint r = 1u % m;
        for (uint i = 0; i < shift; ++i) r = (r << 1) % m;
        table.value[m] = r;
    }
    return table;
}
constant constexpr Z2mPow2ModTable z2m_r16 = make_z2m_pow2_table(16u);
constant constexpr Z2mPow2ModTable z2m_r32 = make_z2m_pow2_table(32u);
constant constexpr Z2mPow2ModTable z2m_r48 = make_z2m_pow2_table(48u);

struct Z2mFloatInvTable { float value[257]; };
constexpr Z2mFloatInvTable make_z2m_finv_table() {
    Z2mFloatInvTable table = {};
    for (uint m = 2; m <= 256; ++m) table.value[m] = 1.0f / float(m);
    return table;
}
constant constexpr Z2mFloatInvTable z2m_finv = make_z2m_finv_table();

inline uint z2m_reduce_u32(uint x, uint m, uint reciprocal) {
    uint r = x - mulhi(x, reciprocal) * m;
    return r >= m ? r - m : r;
}

inline uint z2m_pow2_mod_u32(int exp, uint m, uint reciprocal) {
    uint result = 1u, base = 2u;
    for (uint e = (uint)exp; e; e >>= 1) {
        if (e & 1u) result = z2m_reduce_u32(result * base, m, reciprocal);
        base = z2m_reduce_u32(base * base, m, reciprocal);
    }
    return result;
}

inline int8_t z2m_center_mod_u8(uint r, uint m) {
    uint half_ceil = (m + 1u) >> 1u;
    if (r >= half_ceil) {
        return (int8_t)((int32_t)r - (int32_t)m);
    }
    return (int8_t)r;
}

/* Zero-mulhi exact centered reduction of small signed int p (|p| < 2^20) mod odd m in [3..255]. */
inline int8_t z2m_center_i32_odd_fast(int p, int m_i, float inv_m, int hc) {
    int q = (int)rint(float(p) * inv_m);
    int r = p - q * m_i;
    if (r >= hc) r -= m_i;
    else if (r <= -hc) r += m_i;
    return (int8_t)r;
}

/* ============================================================================
 * 2M Gaussian-CRT Complex Element Preparation & Plane Emission
 * ============================================================================ */

constant uint Z2M_ENC_FLAG_SIGN      = 1u;
constant uint Z2M_ENC_FLAG_ZERO      = 2u;
constant uint Z2M_ENC_FLAG_BIG_SHIFT = 4u;

struct Z2mEncElem {
    uint u_hi;
    uint u_lo;
    uint flags;
    int  total_shift;
};

inline Z2mEncElem z2m_zero_elem() {
    Z2mEncElem z = {0u, 0u, Z2M_ENC_FLAG_ZERO, 0};
    return z;
}

inline Z2mEncElem z2m_prep_u2(uint2 p, int sh) {
    uint sign = (p.y >> 31) & 1u;
    uint bexp = (p.y >> 20) & 0x7FFu;
    uint frac_hi = p.y & 0xFFFFFu;
    uint lo32 = p.x;

    if (bexp == 0u && frac_hi == 0u && lo32 == 0u) {
        return z2m_zero_elem();
    }

    int exp_unbiased;
    uint hi21;
    if (bexp == 0u) {
        exp_unbiased = -1022;
        hi21 = frac_hi;
    } else {
        exp_unbiased = (int)bexp - 1023;
        hi21 = (1u << 20) | frac_hi;
    }

    int total_shift = exp_unbiased - 52 + sh;
    if (total_shift <= -53) {
        return z2m_zero_elem();
    }
    if (total_shift > 24) {
        Z2mEncElem out = {hi21, lo32, sign | Z2M_ENC_FLAG_BIG_SHIFT, total_shift};
        return out;
    }

    uint u_hi = hi21;
    uint u_lo = lo32;
    uint lshift = 0u;
    if (total_shift < 0) {
        int rsh = -total_shift;
        if (rsh >= 32) {
            u_lo = hi21 >> (uint)(rsh - 32);
            u_hi = 0u;
        } else {
            u_lo = (lo32 >> (uint)rsh) | (hi21 << (uint)(32 - rsh));
            u_hi = hi21 >> (uint)rsh;
        }
        if (u_lo == 0u && u_hi == 0u) {
            return z2m_zero_elem();
        }
    } else if (total_shift <= 11) {
        if (total_shift > 0) {
            uint sh_l = (uint)total_shift;
            u_hi = (hi21 << sh_l) | (lo32 >> (32u - sh_l));
            u_lo = lo32 << sh_l;
        }
    } else {
        lshift = (uint)total_shift;
    }
    Z2mEncElem out = {u_hi, u_lo, sign | (lshift << 3), total_shift};
    return out;
}

inline int z2m_mod_fast_odd_centered(
    uint u_hi, uint u_lo, bool is_neg,
    int m_i, float inv_m, uint r48, uint r32, uint r16, int hc)
{
    ushort2 hi16 = as_type<ushort2>(u_hi);
    ushort2 lo16 = as_type<ushort2>(u_lo);
    uint sum = (uint)hi16.y * r48 + (uint)hi16.x * r32 + (uint)lo16.y * r16 + (uint)lo16.x;
    int q = (int)rint(float(sum) * inv_m);
    int r = (int)sum - q * m_i;
    if (r >= hc) r -= m_i;
    else if (r <= -hc) r += m_i;
    return is_neg ? -r : r;
}

inline uint z2m_mod_general_u32(
    Z2mEncElem el, uint m, uint recip, uint r48, uint r32, uint r16)
{
    if ((el.flags & Z2M_ENC_FLAG_ZERO) != 0u) return 0u;
    ushort2 hi16 = as_type<ushort2>(el.u_hi);
    ushort2 lo16 = as_type<ushort2>(el.u_lo);
    uint sum = (uint)hi16.y * r48 + (uint)hi16.x * r32 + (uint)lo16.y * r16 + (uint)lo16.x;
    uint e = z2m_reduce_u32(sum, m, recip);
    if ((el.flags & Z2M_ENC_FLAG_BIG_SHIFT) != 0u) {
        uint p2 = z2m_pow2_mod_u32(el.total_shift, m, recip);
        e = z2m_reduce_u32(e * p2, m, recip);
    } else {
        uint lshift = el.flags >> 3;
        if (lshift != 0u) {
            e = z2m_reduce_u32(e << lshift, m, recip);
        }
    }
    if ((el.flags & Z2M_ENC_FLAG_SIGN) != 0u && e != 0u) e = m - e;
    return e;
}

/* Emits 4 complex elements to 2*s centered int8_t planes:
 *   plane 2*t   = center((a_r + r_t * a_i) mod m_t)
 *   plane 2*t+1 = center((a_r - r_t * a_i) mod m_t) */
inline void z2m_emit_quad_to_planes(
    Z2mEncElem re0, Z2mEncElem re1, Z2mEncElem re2, Z2mEncElem re3,
    Z2mEncElem im0, Z2mEncElem im1, Z2mEncElem im2, Z2mEncElem im3,
    int s, constant ozaki_mtl_z2m_moduli_buf_t &mbuf,
    device char4 *out_c4, size_t plane_stride_c4, size_t dst_c4)
{
    const uint all_zero =
        (re0.flags & re1.flags & re2.flags & re3.flags &
         im0.flags & im1.flags & im2.flags & im3.flags & Z2M_ENC_FLAG_ZERO);
    if (all_zero != 0u) {
        for (int p = 0; p < 2 * s; ++p) {
            out_c4[(size_t)p * plane_stride_c4 + dst_c4] = char4(0);
        }
        return;
    }

    const uint any_shift =
        (re0.flags | re1.flags | re2.flags | re3.flags |
         im0.flags | im1.flags | im2.flags | im3.flags)
        & ~(Z2M_ENC_FLAG_SIGN | Z2M_ENC_FLAG_ZERO);

    if (any_shift == 0u) {
        /* Zero-mulhi FP32-rint fast path (all 4k+1 moduli are odd in [29..241]). */
        const bool sr0 = (re0.flags & Z2M_ENC_FLAG_SIGN) != 0u;
        const bool sr1 = (re1.flags & Z2M_ENC_FLAG_SIGN) != 0u;
        const bool sr2 = (re2.flags & Z2M_ENC_FLAG_SIGN) != 0u;
        const bool sr3 = (re3.flags & Z2M_ENC_FLAG_SIGN) != 0u;
        const bool si0 = (im0.flags & Z2M_ENC_FLAG_SIGN) != 0u;
        const bool si1 = (im1.flags & Z2M_ENC_FLAG_SIGN) != 0u;
        const bool si2 = (im2.flags & Z2M_ENC_FLAG_SIGN) != 0u;
        const bool si3 = (im3.flags & Z2M_ENC_FLAG_SIGN) != 0u;

        for (int t = 0; t < s; ++t) {
            uint m = mbuf.m[t];
            int m_i = (int)m;
            int rt_i = (int)mbuf.r[t];
            int hc = (int)((m + 1u) >> 1u);
            float inv_m = z2m_finv.value[m];
            uint r48 = z2m_r48.value[m];
            uint r32 = z2m_r32.value[m];
            uint r16 = z2m_r16.value[m];

            int ar0 = z2m_mod_fast_odd_centered(re0.u_hi, re0.u_lo, sr0, m_i, inv_m, r48, r32, r16, hc);
            int ar1 = z2m_mod_fast_odd_centered(re1.u_hi, re1.u_lo, sr1, m_i, inv_m, r48, r32, r16, hc);
            int ar2 = z2m_mod_fast_odd_centered(re2.u_hi, re2.u_lo, sr2, m_i, inv_m, r48, r32, r16, hc);
            int ar3 = z2m_mod_fast_odd_centered(re3.u_hi, re3.u_lo, sr3, m_i, inv_m, r48, r32, r16, hc);

            int ai0 = z2m_mod_fast_odd_centered(im0.u_hi, im0.u_lo, si0, m_i, inv_m, r48, r32, r16, hc);
            int ai1 = z2m_mod_fast_odd_centered(im1.u_hi, im1.u_lo, si1, m_i, inv_m, r48, r32, r16, hc);
            int ai2 = z2m_mod_fast_odd_centered(im2.u_hi, im2.u_lo, si2, m_i, inv_m, r48, r32, r16, hc);
            int ai3 = z2m_mod_fast_odd_centered(im3.u_hi, im3.u_lo, si3, m_i, inv_m, r48, r32, r16, hc);

            int rai0 = rt_i * ai0;
            int rai1 = rt_i * ai1;
            int rai2 = rt_i * ai2;
            int rai3 = rt_i * ai3;

            out_c4[(size_t)(2 * t) * plane_stride_c4 + dst_c4] = char4(
                z2m_center_i32_odd_fast(ar0 + rai0, m_i, inv_m, hc),
                z2m_center_i32_odd_fast(ar1 + rai1, m_i, inv_m, hc),
                z2m_center_i32_odd_fast(ar2 + rai2, m_i, inv_m, hc),
                z2m_center_i32_odd_fast(ar3 + rai3, m_i, inv_m, hc));
            out_c4[(size_t)(2 * t + 1) * plane_stride_c4 + dst_c4] = char4(
                z2m_center_i32_odd_fast(ar0 - rai0, m_i, inv_m, hc),
                z2m_center_i32_odd_fast(ar1 - rai1, m_i, inv_m, hc),
                z2m_center_i32_odd_fast(ar2 - rai2, m_i, inv_m, hc),
                z2m_center_i32_odd_fast(ar3 - rai3, m_i, inv_m, hc));
        }
        return;
    }

    /* Exact general path for total_shift >= 12 or big-shift elements. */
    for (int t = 0; t < s; ++t) {
        uint m = mbuf.m[t];
        uint rt = mbuf.r[t];
        uint recip = z2m_recip.value[m];
        uint r48 = z2m_r48.value[m];
        uint r32 = z2m_r32.value[m];
        uint r16 = z2m_r16.value[m];

        uint ar0 = z2m_mod_general_u32(re0, m, recip, r48, r32, r16);
        uint ar1 = z2m_mod_general_u32(re1, m, recip, r48, r32, r16);
        uint ar2 = z2m_mod_general_u32(re2, m, recip, r48, r32, r16);
        uint ar3 = z2m_mod_general_u32(re3, m, recip, r48, r32, r16);

        uint rai0 = z2m_reduce_u32(rt * z2m_mod_general_u32(im0, m, recip, r48, r32, r16), m, recip);
        uint rai1 = z2m_reduce_u32(rt * z2m_mod_general_u32(im1, m, recip, r48, r32, r16), m, recip);
        uint rai2 = z2m_reduce_u32(rt * z2m_mod_general_u32(im2, m, recip, r48, r32, r16), m, recip);
        uint rai3 = z2m_reduce_u32(rt * z2m_mod_general_u32(im3, m, recip, r48, r32, r16), m, recip);

        uint up0 = ar0 + rai0; if (up0 >= m) up0 -= m;
        uint up1 = ar1 + rai1; if (up1 >= m) up1 -= m;
        uint up2 = ar2 + rai2; if (up2 >= m) up2 -= m;
        uint up3 = ar3 + rai3; if (up3 >= m) up3 -= m;

        uint um0 = (ar0 >= rai0) ? (ar0 - rai0) : (ar0 + m - rai0);
        uint um1 = (ar1 >= rai1) ? (ar1 - rai1) : (ar1 + m - rai1);
        uint um2 = (ar2 >= rai2) ? (ar2 - rai2) : (ar2 + m - rai2);
        uint um3 = (ar3 >= rai3) ? (ar3 - rai3) : (ar3 + m - rai3);

        out_c4[(size_t)(2 * t) * plane_stride_c4 + dst_c4] = char4(
            z2m_center_mod_u8(up0, m),
            z2m_center_mod_u8(up1, m),
            z2m_center_mod_u8(up2, m),
            z2m_center_mod_u8(up3, m));
        out_c4[(size_t)(2 * t + 1) * plane_stride_c4 + dst_c4] = char4(
            z2m_center_mod_u8(um0, m),
            z2m_center_mod_u8(um1, m),
            z2m_center_mod_u8(um2, m),
            z2m_center_mod_u8(um3, m));
    }
}

/* Compile-time 2-reduction 2M Gaussian-CRT encode constants for first 18 4k+1 moduli
 * (covers s=15 HPL, s=16, and s=18 true FP64). Fuses r_t into the imaginary 16-bit
 * limb weights so each complex element needs only 2 rint reductions per modulus
 * (instead of 4) with zero constant-buffer/table lookups. */
constant constexpr int kZ2mEncHc18[18] = {
    121, 117, 115, 111, 103, 99, 97, 91, 87, 79, 75, 69, 57, 55, 51, 49, 45, 37
};
constant constexpr float kZ2mEncInv18[18] = {
    0x1.0fef02p-8f, 0x1.194538p-8f, 0x1.1e2ef4p-8f, 0x1.288b02p-8f, 0x1.3fb014p-8f, 0x1.4cab88p-8f,
    0x1.539094p-8f, 0x1.6a13cep-8f, 0x1.7ad220p-8f, 0x1.a16d40p-8f, 0x1.b7d6c4p-8f, 0x1.de5d6ep-8f,
    0x1.21fb78p-7f, 0x1.2c9fb4p-7f, 0x1.446f86p-7f, 0x1.51d07ep-7f, 0x1.702e06p-7f, 0x1.c0e070p-7f
};
constant constexpr uint kZ2mEncRt18[18] = {
    64u, 89u, 107u, 21u, 32u, 14u, 81u, 19u, 80u, 28u, 44u, 37u, 15u, 33u, 10u, 22u, 34u, 27u
};
constant constexpr uint kZ2mEncR16_18[18] = {
    225u, 63u, 42u, 120u, 141u, 132u, 109u, 14u, 142u, 67u, 125u, 50u, 109u, 27u, 88u, 61u, 32u, 55u
};
constant constexpr uint kZ2mEncR32_18[18] = {
    15u, 8u, 161u, 35u, 201u, 88u, 108u, 15u, 96u, 93u, 129u, 34u, 16u, 75u, 68u, 35u, 45u, 32u
};
constant constexpr uint kZ2mEncR48_18[18] = {
    1u, 38u, 121u, 1u, 51u, 190u, 192u, 29u, 138u, 108u, 33u, 56u, 49u, 63u, 25u, 1u, 16u, 8u
};
constant constexpr uint kZ2mEncR16r_18[18] = {
    181u, 15u, 143u, 89u, 2u, 75u, 144u, 85u, 115u, 149u, 136u, 69u, 53u, 19u, 72u, 81u, 20u, 25u
};
constant constexpr uint kZ2mEncR32r_18[18] = {
    237u, 13u, 52u, 72u, 77u, 50u, 63u, 104u, 68u, 92u, 14u, 25u, 14u, 77u, 74u, 91u, 17u, 61u
};
constant constexpr uint kZ2mEncR48r_18[18] = {
    64u, 120u, 123u, 21u, 197u, 99u, 112u, 8u, 141u, 41u, 111u, 17u, 57u, 8u, 48u, 22u, 10u, 70u
};

inline void z2m_encode_pair_fast_odd(
    uint r_hi, uint r_lo, bool sr, uint i_hi, uint i_lo, bool si,
    int m_i, float inv_m, int hc,
    uint r48, uint r32, uint r16,
    uint r48r, uint r32r, uint r16r, uint rt,
    thread int8_t &out_p, thread int8_t &out_m)
{
    ushort2 rh = as_type<ushort2>(r_hi);
    ushort2 rl = as_type<ushort2>(r_lo);
    ushort2 ih = as_type<ushort2>(i_hi);
    ushort2 il = as_type<ushort2>(i_lo);
    uint sum_re = (uint)rh.y * r48 + (uint)rh.x * r32 + (uint)rl.y * r16 + (uint)rl.x;
    uint sum_im = (uint)ih.y * r48r + (uint)ih.x * r32r + (uint)il.y * r16r + (uint)il.x * rt;
    int sre = sr ? -(int)sum_re : (int)sum_re;
    int sim = si ? -(int)sum_im : (int)sum_im;
    out_p = z2m_center_i32_odd_fast(sre + sim, m_i, inv_m, hc);
    out_m = z2m_center_i32_odd_fast(sre - sim, m_i, inv_m, hc);
}

template <int S>
inline void z2m_emit_quad_std_fast(
    Z2mEncElem re0, Z2mEncElem re1, Z2mEncElem re2, Z2mEncElem re3,
    Z2mEncElem im0, Z2mEncElem im1, Z2mEncElem im2, Z2mEncElem im3,
    constant ozaki_mtl_z2m_moduli_buf_t &mbuf,
    device char4 *out_c4, size_t plane_stride_c4, size_t dst_c4)
{
    const uint all_zero =
        (re0.flags & re1.flags & re2.flags & re3.flags &
         im0.flags & im1.flags & im2.flags & im3.flags & Z2M_ENC_FLAG_ZERO);
    if (all_zero != 0u) {
        #pragma unroll
        for (int p = 0; p < 2 * S; ++p) {
            out_c4[(size_t)p * plane_stride_c4 + dst_c4] = char4(0);
        }
        return;
    }

    const uint any_shift =
        (re0.flags | re1.flags | re2.flags | re3.flags |
         im0.flags | im1.flags | im2.flags | im3.flags)
        & ~(Z2M_ENC_FLAG_SIGN | Z2M_ENC_FLAG_ZERO);
    if (any_shift != 0u) {
        z2m_emit_quad_to_planes(
            re0, re1, re2, re3, im0, im1, im2, im3, S, mbuf, out_c4, plane_stride_c4, dst_c4);
        return;
    }

    const bool sr0 = (re0.flags & Z2M_ENC_FLAG_SIGN) != 0u;
    const bool sr1 = (re1.flags & Z2M_ENC_FLAG_SIGN) != 0u;
    const bool sr2 = (re2.flags & Z2M_ENC_FLAG_SIGN) != 0u;
    const bool sr3 = (re3.flags & Z2M_ENC_FLAG_SIGN) != 0u;
    const bool si0 = (im0.flags & Z2M_ENC_FLAG_SIGN) != 0u;
    const bool si1 = (im1.flags & Z2M_ENC_FLAG_SIGN) != 0u;
    const bool si2 = (im2.flags & Z2M_ENC_FLAG_SIGN) != 0u;
    const bool si3 = (im3.flags & Z2M_ENC_FLAG_SIGN) != 0u;

    #pragma unroll
    for (int t = 0; t < S; ++t) {
        int8_t p0, m0, p1, m1, p2, m2, p3, m3;
        z2m_encode_pair_fast_odd(
            re0.u_hi, re0.u_lo, sr0, im0.u_hi, im0.u_lo, si0,
            kZ2mEncMi18[t], kZ2mEncInv18[t], kZ2mEncHc18[t],
            kZ2mEncR48_18[t], kZ2mEncR32_18[t], kZ2mEncR16_18[t],
            kZ2mEncR48r_18[t], kZ2mEncR32r_18[t], kZ2mEncR16r_18[t], kZ2mEncRt18[t], p0, m0);
        z2m_encode_pair_fast_odd(
            re1.u_hi, re1.u_lo, sr1, im1.u_hi, im1.u_lo, si1,
            kZ2mEncMi18[t], kZ2mEncInv18[t], kZ2mEncHc18[t],
            kZ2mEncR48_18[t], kZ2mEncR32_18[t], kZ2mEncR16_18[t],
            kZ2mEncR48r_18[t], kZ2mEncR32r_18[t], kZ2mEncR16r_18[t], kZ2mEncRt18[t], p1, m1);
        z2m_encode_pair_fast_odd(
            re2.u_hi, re2.u_lo, sr2, im2.u_hi, im2.u_lo, si2,
            kZ2mEncMi18[t], kZ2mEncInv18[t], kZ2mEncHc18[t],
            kZ2mEncR48_18[t], kZ2mEncR32_18[t], kZ2mEncR16_18[t],
            kZ2mEncR48r_18[t], kZ2mEncR32r_18[t], kZ2mEncR16r_18[t], kZ2mEncRt18[t], p2, m2);
        z2m_encode_pair_fast_odd(
            re3.u_hi, re3.u_lo, sr3, im3.u_hi, im3.u_lo, si3,
            kZ2mEncMi18[t], kZ2mEncInv18[t], kZ2mEncHc18[t],
            kZ2mEncR48_18[t], kZ2mEncR32_18[t], kZ2mEncR16_18[t],
            kZ2mEncR48r_18[t], kZ2mEncR32r_18[t], kZ2mEncR16r_18[t], kZ2mEncRt18[t], p3, m3);
        out_c4[(size_t)(2 * t)     * plane_stride_c4 + dst_c4] = char4(p0, p1, p2, p3);
        out_c4[(size_t)(2 * t + 1) * plane_stride_c4 + dst_c4] = char4(m0, m1, m2, m3);
    }
}

inline void z2m_emit_quad_std_fast_dyn(
    Z2mEncElem re0, Z2mEncElem re1, Z2mEncElem re2, Z2mEncElem re3,
    Z2mEncElem im0, Z2mEncElem im1, Z2mEncElem im2, Z2mEncElem im3,
    int s, constant ozaki_mtl_z2m_moduli_buf_t &mbuf,
    device char4 *out_c4, size_t plane_stride_c4, size_t dst_c4)
{
    const uint all_zero =
        (re0.flags & re1.flags & re2.flags & re3.flags &
         im0.flags & im1.flags & im2.flags & im3.flags & Z2M_ENC_FLAG_ZERO);
    if (all_zero != 0u) {
        for (int p = 0; p < 2 * s; ++p) {
            out_c4[(size_t)p * plane_stride_c4 + dst_c4] = char4(0);
        }
        return;
    }

    const uint any_shift =
        (re0.flags | re1.flags | re2.flags | re3.flags |
         im0.flags | im1.flags | im2.flags | im3.flags)
        & ~(Z2M_ENC_FLAG_SIGN | Z2M_ENC_FLAG_ZERO);
    if (any_shift != 0u) {
        z2m_emit_quad_to_planes(
            re0, re1, re2, re3, im0, im1, im2, im3, s, mbuf, out_c4, plane_stride_c4, dst_c4);
        return;
    }

    const bool sr0 = (re0.flags & Z2M_ENC_FLAG_SIGN) != 0u;
    const bool sr1 = (re1.flags & Z2M_ENC_FLAG_SIGN) != 0u;
    const bool sr2 = (re2.flags & Z2M_ENC_FLAG_SIGN) != 0u;
    const bool sr3 = (re3.flags & Z2M_ENC_FLAG_SIGN) != 0u;
    const bool si0 = (im0.flags & Z2M_ENC_FLAG_SIGN) != 0u;
    const bool si1 = (im1.flags & Z2M_ENC_FLAG_SIGN) != 0u;
    const bool si2 = (im2.flags & Z2M_ENC_FLAG_SIGN) != 0u;
    const bool si3 = (im3.flags & Z2M_ENC_FLAG_SIGN) != 0u;

    for (int t = 0; t < s; ++t) {
        int8_t p0, m0, p1, m1, p2, m2, p3, m3;
        z2m_encode_pair_fast_odd(
            re0.u_hi, re0.u_lo, sr0, im0.u_hi, im0.u_lo, si0,
            kZ2mEncMi18[t], kZ2mEncInv18[t], kZ2mEncHc18[t],
            kZ2mEncR48_18[t], kZ2mEncR32_18[t], kZ2mEncR16_18[t],
            kZ2mEncR48r_18[t], kZ2mEncR32r_18[t], kZ2mEncR16r_18[t], kZ2mEncRt18[t], p0, m0);
        z2m_encode_pair_fast_odd(
            re1.u_hi, re1.u_lo, sr1, im1.u_hi, im1.u_lo, si1,
            kZ2mEncMi18[t], kZ2mEncInv18[t], kZ2mEncHc18[t],
            kZ2mEncR48_18[t], kZ2mEncR32_18[t], kZ2mEncR16_18[t],
            kZ2mEncR48r_18[t], kZ2mEncR32r_18[t], kZ2mEncR16r_18[t], kZ2mEncRt18[t], p1, m1);
        z2m_encode_pair_fast_odd(
            re2.u_hi, re2.u_lo, sr2, im2.u_hi, im2.u_lo, si2,
            kZ2mEncMi18[t], kZ2mEncInv18[t], kZ2mEncHc18[t],
            kZ2mEncR48_18[t], kZ2mEncR32_18[t], kZ2mEncR16_18[t],
            kZ2mEncR48r_18[t], kZ2mEncR32r_18[t], kZ2mEncR16r_18[t], kZ2mEncRt18[t], p2, m2);
        z2m_encode_pair_fast_odd(
            re3.u_hi, re3.u_lo, sr3, im3.u_hi, im3.u_lo, si3,
            kZ2mEncMi18[t], kZ2mEncInv18[t], kZ2mEncHc18[t],
            kZ2mEncR48_18[t], kZ2mEncR32_18[t], kZ2mEncR16_18[t],
            kZ2mEncR48r_18[t], kZ2mEncR32r_18[t], kZ2mEncR16r_18[t], kZ2mEncRt18[t], p3, m3);
        out_c4[(size_t)(2 * t)     * plane_stride_c4 + dst_c4] = char4(p0, p1, p2, p3);
        out_c4[(size_t)(2 * t + 1) * plane_stride_c4 + dst_c4] = char4(m0, m1, m2, m3);
    }
}

inline void z2m_emit_quad_dispatch(
    Z2mEncElem re0, Z2mEncElem re1, Z2mEncElem re2, Z2mEncElem re3,
    Z2mEncElem im0, Z2mEncElem im1, Z2mEncElem im2, Z2mEncElem im3,
    int s, constant ozaki_mtl_z2m_moduli_buf_t &mbuf,
    device char4 *out_c4, size_t plane_stride_c4, size_t dst_c4)
{
    if (s == 18) {
        z2m_emit_quad_std_fast<18>(re0, re1, re2, re3, im0, im1, im2, im3, mbuf, out_c4, plane_stride_c4, dst_c4);
    } else if (s == 16) {
        z2m_emit_quad_std_fast<16>(re0, re1, re2, re3, im0, im1, im2, im3, mbuf, out_c4, plane_stride_c4, dst_c4);
    } else if (s == 15) {
        z2m_emit_quad_std_fast<15>(re0, re1, re2, re3, im0, im1, im2, im3, mbuf, out_c4, plane_stride_c4, dst_c4);
    } else if (s <= 18) {
        z2m_emit_quad_std_fast_dyn(re0, re1, re2, re3, im0, im1, im2, im3, s, mbuf, out_c4, plane_stride_c4, dst_c4);
    } else {
        z2m_emit_quad_to_planes(re0, re1, re2, re3, im0, im1, im2, im3, s, mbuf, out_c4, plane_stride_c4, dst_c4);
    }
}

/* ============================================================================
 * Kernel 1: Fused Scale + Imbalance Check + Finalize + 2M Encode (uint4 loads)
 * ============================================================================
 * Tracks peak_re / peak_im in 2 dead-before-encode int32 registers (+0 peak regs
 * in the modular encode loop). Atomically sets:
 *   status_flag |= OZ_ZFLAG_NONFINITE  (1u) on NaN/Inf
 *   status_flag |= OZ_ZFLAG_AMBIGUOUS  (2u) on FP32 floor-boundary ambiguity
 *   status_flag |= OZ_ZFLAG_IMBALANCED (4u) when re!=0 && im!=0 && |peak_re-peak_im| > delta */

constant int z2m_zero_exponent = -32768;

inline void z2m_fast_accum_branchless(
    uint2 bits, thread uint &max_u_part, thread float &sum_sq, thread uint &extreme)
{
    uint u = bits.y & 0x7FFFFFFFu;
    uint se = u >> 20;
    bool is_zero = ((u | bits.x) == 0u);
    bool in_range = ((se - 969u) <= 108u);
    extreme |= (!is_zero && !in_range) ? 1u : 0u;
    uint f_bits = in_range ? (((u - (896u << 20)) << 3) | (bits.x >> 29)) : 0u;
    float fv = as_type<float>(f_bits);
    sum_sq = fma(fv, fv, sum_sq);
    max_u_part = max(max_u_part, in_range ? u : 0u);
}

inline void z2m_fast_scale_accum_exact(
    uint2 bits, thread int &cur_peak, thread float &cur_sum, thread int &part_peak)
{
    uint stored_exp = (bits.y >> 20) & 0x7FFu;
    if (stored_exp != 0u) {
        if (stored_exp == 0x7FFu) {
            cur_peak = 1024;
            part_peak = 1024;
            cur_sum = 0.0f;
            return;
        }
        int exponent = (int)stored_exp - 1023;
        part_peak = max(part_peak, exponent);
        if (cur_peak > 1023) return;
        uint mant23 = ((bits.y & 0xFFFFFu) << 3) | (bits.x >> 29);
        if (exponent > cur_peak) {
            if (cur_peak != z2m_zero_exponent) {
                int shift = cur_peak - exponent;
                cur_sum = (shift >= -50) ? ldexp(cur_sum, 2 * shift) : 0.0f;
            }
            cur_peak = exponent;
            float value = as_type<float>(0x3F800000u | mant23);
            cur_sum = fma(value, value, cur_sum);
        } else {
            int delta = exponent - cur_peak;
            if (delta >= -40) {
                float value = as_type<float>(((uint)(delta + 127) << 23) | mant23);
                cur_sum = fma(value, value, cur_sum);
            }
        }
        return;
    }

    uint hi = bits.y & 0xFFFFFu;
    if ((hi | bits.x) == 0u) return;
    int exponent = (hi != 0u) ? (63 - (int)clz(hi) - 1074) : (31 - (int)clz(bits.x) - 1074);
    part_peak = max(part_peak, exponent);
    if (cur_peak > 1023) return;
    int cut = (exponent + 1074) - 23;
    uint64_t sig = ((uint64_t)hi << 32) | (uint64_t)bits.x;
    uint top24 = (uint)(cut >= 0 ? (sig >> cut) : (sig << -cut));
    uint mant23 = top24 & 0x7FFFFFu;
    if (exponent > cur_peak) {
        if (cur_peak != z2m_zero_exponent) {
            int shift = cur_peak - exponent;
            cur_sum = (shift >= -50) ? ldexp(cur_sum, 2 * shift) : 0.0f;
        }
        cur_peak = exponent;
        float value = as_type<float>(0x3F800000u | mant23);
        cur_sum = fma(value, value, cur_sum);
    } else {
        int delta = exponent - cur_peak;
        if (delta >= -40) {
            float value = as_type<float>(((uint)(delta + 127) << 23) | mant23);
            cur_sum = fma(value, value, cur_sum);
        }
    }
}

inline void z2m_split_half_log2_f32(float x, thread int &int_part, thread float &frac_part) {
    int e = 0;
    float m = frexp(x, e);
    int is_odd = e & 1;
    int q = (e - is_odd) / 2;
    if (is_odd != 0) m *= 2.0f;
    int_part = q;
    frac_part = 0.5f * log2(m);
}

template <uint FusedThreads>
inline void z2m_fast_scale_row_pass1(
    device const uint4 *row_ptr,
    uint global_row,
    device int32_t *shifts_out,
    device ozaki_mtl_z2m_scale_stats_t *scan_out,
    device atomic_uint *status_flag,
    constant ozaki_mtl_z2m_fused_se_params_t &p,
    threadgroup int (&sg_peaks)[32],
    threadgroup int (&sg_peaks_re)[32],
    threadgroup int (&sg_peaks_im)[32],
    threadgroup float (&sg_sums)[32],
    threadgroup int &tg_shift,
    threadgroup uint &tg_ok,
    uint tid,
    uint simd_id,
    uint simd_lane,
    uint simd_groups)
{
    const size_t e_str = (size_t)p.elem_stride;
    const uint n_cols = (uint)p.cols;

    /* Pass 1: Complex L2 norm + non-finite check + Re/Im peak tracking (dead before Pass 2). */
    int cur_peak = z2m_zero_exponent;
    int peak_re  = z2m_zero_exponent;
    int peak_im  = z2m_zero_exponent;
    float cur_sum = 0.0f;

    if (n_cols <= 32768u) {
        uint max_u_re = 0u;
        uint max_u_im = 0u;
        float sum_re = 0.0f;
        float sum_im = 0.0f;
        uint extreme = 0u;
        if (e_str == 1u) {
            for (uint k = tid; k < n_cols; k += FusedThreads) {
                uint4 z = row_ptr[k];
                z2m_fast_accum_branchless(z.xy, max_u_re, sum_re, extreme);
                z2m_fast_accum_branchless(z.zw, max_u_im, sum_im, extreme);
            }
        } else {
            for (uint k = tid; k < n_cols; k += FusedThreads) {
                uint4 z = row_ptr[(size_t)k * e_str];
                z2m_fast_accum_branchless(z.xy, max_u_re, sum_re, extreme);
                z2m_fast_accum_branchless(z.zw, max_u_im, sum_im, extreme);
            }
        }
        if (extreme != 0u) {
            for (uint k = tid; k < n_cols; k += FusedThreads) {
                uint4 z = (e_str == 1u) ? row_ptr[k] : row_ptr[(size_t)k * e_str];
                z2m_fast_scale_accum_exact(z.xy, cur_peak, cur_sum, peak_re);
                z2m_fast_scale_accum_exact(z.zw, cur_peak, cur_sum, peak_im);
            }
        } else {
            if (max_u_re != 0u) peak_re = (int)(max_u_re >> 20) - 1023;
            if (max_u_im != 0u) peak_im = (int)(max_u_im >> 20) - 1023;
            cur_peak = max(peak_re, peak_im);
            if (cur_peak != z2m_zero_exponent) {
                cur_sum = ldexp(sum_re + sum_im, -2 * cur_peak);
            }
        }
    } else {
        for (uint k = tid; k < n_cols; k += FusedThreads) {
            uint4 z = (e_str == 1u) ? row_ptr[k] : row_ptr[(size_t)k * e_str];
            z2m_fast_scale_accum_exact(z.xy, cur_peak, cur_sum, peak_re);
            z2m_fast_scale_accum_exact(z.zw, cur_peak, cur_sum, peak_im);
        }
    }

    int sg_peak    = simd_max(cur_peak);
    int sg_peak_re = simd_max(peak_re);
    int sg_peak_im = simd_max(peak_im);
    if (simd_lane == 0u) {
        sg_peaks[simd_id]    = sg_peak;
        sg_peaks_re[simd_id] = sg_peak_re;
        sg_peaks_im[simd_id] = sg_peak_im;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int global_peak = sg_peaks[0];
    for (uint i = 1u; i < simd_groups; ++i) {
        global_peak = max(global_peak, sg_peaks[i]);
    }

    float scaled_sum = 0.0f;
    if (global_peak != z2m_zero_exponent && global_peak <= 1023 && cur_peak != z2m_zero_exponent) {
        int shift = cur_peak - global_peak;
        scaled_sum = (shift >= -50) ? ldexp(cur_sum, 2 * shift) : 0.0f;
    }
    float sg_sum = simd_sum(scaled_sum);
    if (simd_lane == 0u) sg_sums[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        int global_peak_re = sg_peaks_re[0];
        int global_peak_im = sg_peaks_im[0];
        for (uint i = 1u; i < simd_groups; ++i) {
            global_peak_re = max(global_peak_re, sg_peaks_re[i]);
            global_peak_im = max(global_peak_im, sg_peaks_im[i]);
        }

        float total_sum = 0.0f;
        if (global_peak != z2m_zero_exponent && global_peak <= 1023) {
            for (uint i = 0u; i < simd_groups; ++i) {
                total_sum += sg_sums[i];
            }
        }
        scan_out[global_row] = {global_peak, total_sum};

        int out_sh = 0;
        uint ok = 1u;
        if (global_peak > 1023) {
            atomic_fetch_or_explicit(status_flag, OZ_ZFLAG_NONFINITE, memory_order_relaxed);
            ok = 0u;
        } else {
            /* Imbalance check: only when both Re and Im are nonzero in this vector.
             * When imbalance_delta_bits < 0 (prepare_b), record max(diff)+1 in status_flag[1]. */
            if (p.imbalance_delta_bits != 0 &&
                global_peak_re != z2m_zero_exponent &&
                global_peak_im != z2m_zero_exponent) {
                int diff = global_peak_re - global_peak_im;
                if (diff < 0) diff = -diff;
                if (p.imbalance_delta_bits < 0) {
                    atomic_fetch_max_explicit(status_flag + 1, (uint)(diff + 1), memory_order_relaxed);
                } else if (diff > p.imbalance_delta_bits) {
                    atomic_fetch_or_explicit(status_flag, OZ_ZFLAG_IMBALANCED, memory_order_relaxed);
                    ok = 0u;
                }
            }

            if (ok != 0u) {
                if (global_peak == z2m_zero_exponent && total_sum == 0.0f) {
                    out_sh = 0;
                } else if (p.allow_gpu_accept == 0u || global_peak < -1074
                           || !(total_sum >= 1.0f && total_sum <= p.max_norm_square)) {
                    atomic_fetch_or_explicit(status_flag, OZ_ZFLAG_AMBIGUOUS, memory_order_relaxed);
                    ok = 0u;
                } else {
                    int q_hi = 0, q_lo = 0;
                    float f_hi = 0.0f, f_lo = 0.0f;
                    z2m_split_half_log2_f32(total_sum * p.inv_one_minus_margin, q_hi, f_hi);
                    z2m_split_half_log2_f32(total_sum * p.inv_one_plus_margin, q_lo, f_lo);
                    int fl_lo = (p.half_budget_int - global_peak - q_hi)
                              + (int)floor(p.half_budget_frac - f_hi - p.fp32_margin);
                    int fl_hi = (p.half_budget_int - global_peak - q_lo)
                              + (int)floor(p.half_budget_frac - f_lo + p.fp32_margin);
                    if (fl_lo == fl_hi) {
                        out_sh = fl_lo;
                    } else {
                        atomic_fetch_or_explicit(status_flag, OZ_ZFLAG_AMBIGUOUS, memory_order_relaxed);
                        ok = 0u;
                    }
                }
            }
        }

        shifts_out[global_row] = out_sh;
        tg_shift = out_sh;
        tg_ok = ok;
    }
}

template <uint FusedThreads>
inline void fused_scale_encode_z2m_impl(
    device const uint4 *vals,
    device int32_t *shifts_out,
    device ozaki_mtl_z2m_scale_stats_t *scan_out,
    device int8_t *out_planes,
    constant ozaki_mtl_z2m_moduli_buf_t &mbuf,
    device atomic_uint *status_flag,
    constant ozaki_mtl_z2m_fused_se_params_t &p,
    threadgroup int (&sg_peaks)[32],
    threadgroup int (&sg_peaks_re)[32],
    threadgroup int (&sg_peaks_im)[32],
    threadgroup float (&sg_sums)[32],
    threadgroup int &tg_shift,
    threadgroup uint &tg_ok,
    uint local_row,
    uint tid,
    uint simd_id,
    uint simd_lane,
    uint simd_groups)
{
    const uint global_row = p.row_offset + local_row;
    if (global_row >= (uint)p.rows_pad) return;

    const uint cols_c4 = (uint)p.cols_pad >> 2;
    device char4 *out_c4 = reinterpret_cast<device char4 *>(out_planes);
    const size_t plane_stride_c4 = (size_t)p.rows_pad * (size_t)cols_c4;
    const size_t row_dst_c4 = (size_t)global_row * (size_t)cols_c4;

    if (global_row >= p.total_rows) {
        const uint total_planes = (uint)(2 * p.s);
        for (uint c4 = tid; c4 < cols_c4; c4 += FusedThreads) {
            for (uint pl = 0u; pl < total_planes; ++pl) {
                out_c4[(size_t)pl * plane_stride_c4 + row_dst_c4 + (size_t)c4] = char4(0);
            }
        }
        return;
    }
    if (local_row >= (uint)p.rows) return;

    device const uint4 *row_ptr = vals + (size_t)local_row * (size_t)p.vec_stride;
    const size_t e_str = (size_t)p.elem_stride;
    const uint n_cols = (uint)p.cols;

    z2m_fast_scale_row_pass1<FusedThreads>(
        row_ptr, global_row, shifts_out, scan_out, status_flag, p,
        sg_peaks, sg_peaks_re, sg_peaks_im, sg_sums, tg_shift, tg_ok,
        tid, simd_id, simd_lane, simd_groups);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_ok == 0u) return;

    /* Pass 2: Encode 4 complex elements/thread from L1/L2 cache into 2*s centered int8_t planes. */
    const int sh = tg_shift;
    const uint conj_mask = (p.conj_flag != 0u) ? 0x80000000u : 0u;
    const uint total_planes = (uint)(2 * p.s);

    for (uint c4 = tid; c4 < cols_c4; c4 += FusedThreads) {
        const uint col0 = c4 << 2;
        const size_t dst_c4 = row_dst_c4 + (size_t)c4;
        if (col0 >= n_cols) {
            for (uint pl = 0u; pl < total_planes; ++pl) {
                out_c4[(size_t)pl * plane_stride_c4 + dst_c4] = char4(0);
            }
            continue;
        }

        uint4 z0 = (e_str == 1u) ? row_ptr[col0] : row_ptr[(size_t)col0 * e_str];
        uint4 z1 = (col0 + 1u < n_cols)
            ? ((e_str == 1u) ? row_ptr[col0 + 1u] : row_ptr[(size_t)(col0 + 1u) * e_str]) : uint4(0u);
        uint4 z2 = (col0 + 2u < n_cols)
            ? ((e_str == 1u) ? row_ptr[col0 + 2u] : row_ptr[(size_t)(col0 + 2u) * e_str]) : uint4(0u);
        uint4 z3 = (col0 + 3u < n_cols)
            ? ((e_str == 1u) ? row_ptr[col0 + 3u] : row_ptr[(size_t)(col0 + 3u) * e_str]) : uint4(0u);

        Z2mEncElem re0 = z2m_prep_u2(z0.xy, sh);
        Z2mEncElem re1 = (col0 + 1u < n_cols) ? z2m_prep_u2(z1.xy, sh) : z2m_zero_elem();
        Z2mEncElem re2 = (col0 + 2u < n_cols) ? z2m_prep_u2(z2.xy, sh) : z2m_zero_elem();
        Z2mEncElem re3 = (col0 + 3u < n_cols) ? z2m_prep_u2(z3.xy, sh) : z2m_zero_elem();

        Z2mEncElem im0 = z2m_prep_u2(uint2(z0.z, z0.w ^ conj_mask), sh);
        Z2mEncElem im1 = (col0 + 1u < n_cols) ? z2m_prep_u2(uint2(z1.z, z1.w ^ conj_mask), sh) : z2m_zero_elem();
        Z2mEncElem im2 = (col0 + 2u < n_cols) ? z2m_prep_u2(uint2(z2.z, z2.w ^ conj_mask), sh) : z2m_zero_elem();
        Z2mEncElem im3 = (col0 + 3u < n_cols) ? z2m_prep_u2(uint2(z3.z, z3.w ^ conj_mask), sh) : z2m_zero_elem();

        z2m_emit_quad_dispatch(
            re0, re1, re2, re3, im0, im1, im2, im3,
            p.s, mbuf, out_c4, plane_stride_c4, dst_c4);
    }
}

kernel void fused_scale_encode_z2m_u2(
    device const uint4 *vals [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device ozaki_mtl_z2m_scale_stats_t *scan_out [[buffer(2)]],
    device int8_t *out_planes [[buffer(3)]],
    constant ozaki_mtl_z2m_moduli_buf_t &mbuf [[buffer(4)]],
    device atomic_uint *status_flag [[buffer(5)]],
    constant ozaki_mtl_z2m_fused_se_params_t &p [[buffer(6)]],
    uint local_row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    threadgroup int sg_peaks[32];
    threadgroup int sg_peaks_re[32];
    threadgroup int sg_peaks_im[32];
    threadgroup float sg_sums[32];
    threadgroup int tg_shift;
    threadgroup uint tg_ok;
    fused_scale_encode_z2m_impl<256u>(
        vals, shifts_out, scan_out, out_planes, mbuf, status_flag, p,
        sg_peaks, sg_peaks_re, sg_peaks_im, sg_sums, tg_shift, tg_ok,
        local_row, tid, simd_id, simd_lane, simd_groups);
}

kernel void fused_scale_encode_z2m_128_u2(
    device const uint4 *vals [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device ozaki_mtl_z2m_scale_stats_t *scan_out [[buffer(2)]],
    device int8_t *out_planes [[buffer(3)]],
    constant ozaki_mtl_z2m_moduli_buf_t &mbuf [[buffer(4)]],
    device atomic_uint *status_flag [[buffer(5)]],
    constant ozaki_mtl_z2m_fused_se_params_t &p [[buffer(6)]],
    uint local_row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    threadgroup int sg_peaks[32];
    threadgroup int sg_peaks_re[32];
    threadgroup int sg_peaks_im[32];
    threadgroup float sg_sums[32];
    threadgroup int tg_shift;
    threadgroup uint tg_ok;
    fused_scale_encode_z2m_impl<128u>(
        vals, shifts_out, scan_out, out_planes, mbuf, status_flag, p,
        sg_peaks, sg_peaks_re, sg_peaks_im, sg_sums, tg_shift, tg_ok,
        local_row, tid, simd_id, simd_lane, simd_groups);
}

/* Lightweight scale-only scanner (used by M-panel streaming CB0 for pre-write
 * finiteness, imbalance, and exact shift computation over all M rows of A). */
kernel void z2m_fast_scale_only_256_u2(
    device const uint4 *vals [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device ozaki_mtl_z2m_scale_stats_t *scan_out [[buffer(2)]],
    device atomic_uint *status_flag [[buffer(3)]],
    constant ozaki_mtl_z2m_fused_se_params_t &p [[buffer(4)]],
    uint local_row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    const uint global_row = p.row_offset + local_row;
    if (local_row >= (uint)p.rows || global_row >= p.total_rows) return;

    threadgroup int sg_peaks[32];
    threadgroup int sg_peaks_re[32];
    threadgroup int sg_peaks_im[32];
    threadgroup float sg_sums[32];
    threadgroup int tg_shift;
    threadgroup uint tg_ok;
    device const uint4 *row_ptr = vals + (size_t)local_row * (size_t)p.vec_stride;
    z2m_fast_scale_row_pass1<256u>(
        row_ptr, global_row, shifts_out, scan_out, status_flag, p,
        sg_peaks, sg_peaks_re, sg_peaks_im, sg_sums, tg_shift, tg_ok,
        tid, simd_id, simd_lane, simd_groups);
}

kernel void z2m_fast_scale_only_128_u2(
    device const uint4 *vals [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device ozaki_mtl_z2m_scale_stats_t *scan_out [[buffer(2)]],
    device atomic_uint *status_flag [[buffer(3)]],
    constant ozaki_mtl_z2m_fused_se_params_t &p [[buffer(4)]],
    uint local_row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    const uint global_row = p.row_offset + local_row;
    if (local_row >= (uint)p.rows || global_row >= p.total_rows) return;

    threadgroup int sg_peaks[32];
    threadgroup int sg_peaks_re[32];
    threadgroup int sg_peaks_im[32];
    threadgroup float sg_sums[32];
    threadgroup int tg_shift;
    threadgroup uint tg_ok;
    device const uint4 *row_ptr = vals + (size_t)local_row * (size_t)p.vec_stride;
    z2m_fast_scale_row_pass1<128u>(
        row_ptr, global_row, shifts_out, scan_out, status_flag, p,
        sg_peaks, sg_peaks_re, sg_peaks_im, sg_sums, tg_shift, tg_ok,
        tid, simd_id, simd_lane, simd_groups);
}

/* ============================================================================
 * Kernel 2: General Strided & Transposed-Tiled 2M Encoders (Precomputed Shifts)
 * ============================================================================ */

inline void encode_z2m_strided_u2_impl(
    device const uint4 *vals,
    device const int32_t *shifts,
    device int8_t *out_planes,
    constant ozaki_mtl_z2m_moduli_buf_t &mbuf,
    constant ozaki_mtl_z2m_encode_params_t &p,
    uint2 gid)
{
    const int cols_pad_c4 = p.cols_pad >> 2;
    const int c4 = (int)gid.x;
    const int local_row = (int)gid.y;
    const int global_row = (int)p.row_offset + local_row;
    if (global_row >= p.rows_pad || c4 >= cols_pad_c4) return;

    device char4 *out_c4 = reinterpret_cast<device char4 *>(out_planes);
    const size_t plane_stride_c4 = (size_t)p.rows_pad * (size_t)cols_pad_c4;
    const size_t dst_c4 = (size_t)global_row * (size_t)cols_pad_c4 + (size_t)c4;
    const int col0 = c4 << 2;

    if (global_row >= (int)p.total_rows || col0 >= p.cols) {
        for (int pl = 0; pl < 2 * p.s; ++pl) {
            out_c4[(size_t)pl * plane_stride_c4 + dst_c4] = char4(0);
        }
        return;
    }
    if (local_row >= p.rows) return;

    const int sh = shifts[global_row];
    const uint conj_mask = (p.conj_flag != 0u) ? 0x80000000u : 0u;
    const size_t row_off = (size_t)local_row * (size_t)p.vec_stride;
    const size_t e_str = (size_t)p.elem_stride;

    uint4 z0 = vals[row_off + (size_t)col0 * e_str];
    uint4 z1 = (col0 + 1 < p.cols) ? vals[row_off + (size_t)(col0 + 1) * e_str] : uint4(0u);
    uint4 z2 = (col0 + 2 < p.cols) ? vals[row_off + (size_t)(col0 + 2) * e_str] : uint4(0u);
    uint4 z3 = (col0 + 3 < p.cols) ? vals[row_off + (size_t)(col0 + 3) * e_str] : uint4(0u);

    Z2mEncElem re0 = z2m_prep_u2(z0.xy, sh);
    Z2mEncElem re1 = (col0 + 1 < p.cols) ? z2m_prep_u2(z1.xy, sh) : z2m_zero_elem();
    Z2mEncElem re2 = (col0 + 2 < p.cols) ? z2m_prep_u2(z2.xy, sh) : z2m_zero_elem();
    Z2mEncElem re3 = (col0 + 3 < p.cols) ? z2m_prep_u2(z3.xy, sh) : z2m_zero_elem();

    Z2mEncElem im0 = z2m_prep_u2(uint2(z0.z, z0.w ^ conj_mask), sh);
    Z2mEncElem im1 = (col0 + 1 < p.cols) ? z2m_prep_u2(uint2(z1.z, z1.w ^ conj_mask), sh) : z2m_zero_elem();
    Z2mEncElem im2 = (col0 + 2 < p.cols) ? z2m_prep_u2(uint2(z2.z, z2.w ^ conj_mask), sh) : z2m_zero_elem();
    Z2mEncElem im3 = (col0 + 3 < p.cols) ? z2m_prep_u2(uint2(z3.z, z3.w ^ conj_mask), sh) : z2m_zero_elem();

    z2m_emit_quad_dispatch(
        re0, re1, re2, re3, im0, im1, im2, im3,
        p.s, mbuf, out_c4, plane_stride_c4, dst_c4);
}

kernel void encode_z2m_strided_u2(
    device const uint4 *vals [[buffer(0)]],
    device const int32_t *shifts [[buffer(1)]],
    device int8_t *out_planes [[buffer(2)]],
    constant ozaki_mtl_z2m_moduli_buf_t &mbuf [[buffer(3)]],
    constant ozaki_mtl_z2m_encode_params_t &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    encode_z2m_strided_u2_impl(vals, shifts, out_planes, mbuf, p, gid);
}

kernel void encode_z2m_strided_guarded_u2(
    device const uint4 *vals [[buffer(0)]],
    device const int32_t *shifts [[buffer(1)]],
    device int8_t *out_planes [[buffer(2)]],
    constant ozaki_mtl_z2m_moduli_buf_t &mbuf [[buffer(3)]],
    constant ozaki_mtl_z2m_encode_params_t &p [[buffer(4)]],
    device const uint32_t *status_flag [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    encode_z2m_strided_u2_impl(vals, shifts, out_planes, mbuf, p, gid);
}

/* Coalesced 16x16 tiled transposed encoder for vec_stride == 1 (RowMajor NoTrans B,
 * RowMajor Trans/ConjTrans A, ColMajor NoTrans A, ColMajor Trans/ConjTrans B).
 * Dispatched with 16x16 threadgroups covering (cols_pad / 4, rows_pad). */
inline void encode_z2m_trans_strided_u2_impl(
    device const uint4 *vals,
    device const int32_t *shifts,
    device int8_t *out_planes,
    constant ozaki_mtl_z2m_moduli_buf_t &mbuf,
    constant ozaki_mtl_z2m_encode_params_t &p,
    threadgroup uint4 (&tile)[4][16][17],
    threadgroup int (&shift_tile)[16],
    uint2 tgid,
    uint2 tid)
{
    const int load_v_local = (int)(tgid.y * 16u + tid.x);
    const int load_v_global = (int)p.row_offset + load_v_local;
    const bool v_ok = (load_v_local < p.rows && load_v_global < (int)p.total_rows);
    const size_t v_off = (size_t)load_v_local * (size_t)p.vec_stride;
    const size_t e_str = (size_t)p.elem_stride;

    #pragma unroll
    for (uint step = 0u; step < 4u; ++step) {
        const uint lk = tid.y + step * 16u;
        const int load_k = (int)(tgid.x * 64u + lk);
        tile[lk & 3u][tid.x][lk >> 2] = (v_ok && load_k < p.cols)
            ? vals[(size_t)load_k * e_str + v_off] : uint4(0u);
    }
    if (tid.y == 0u) {
        shift_tile[tid.x] = v_ok ? shifts[load_v_global] : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int cols_pad_c4 = p.cols_pad >> 2;
    const int c4 = (int)(tgid.x * 16u + tid.x);
    const int v_local = (int)(tgid.y * 16u + tid.y);
    const int v_global = (int)p.row_offset + v_local;
    if (v_global >= p.rows_pad || c4 >= cols_pad_c4) return;

    device char4 *out_c4 = reinterpret_cast<device char4 *>(out_planes);
    const size_t plane_stride_c4 = (size_t)p.rows_pad * (size_t)cols_pad_c4;
    const size_t dst_c4 = (size_t)v_global * (size_t)cols_pad_c4 + (size_t)c4;
    const int col0 = c4 << 2;

    if (v_global >= (int)p.total_rows || col0 >= p.cols) {
        for (int pl = 0; pl < 2 * p.s; ++pl) {
            out_c4[(size_t)pl * plane_stride_c4 + dst_c4] = char4(0);
        }
        return;
    }
    if (v_local >= p.rows) return;

    const int sh = shift_tile[tid.y];
    const uint conj_mask = (p.conj_flag != 0u) ? 0x80000000u : 0u;

    uint4 z0 = tile[0][tid.y][tid.x];
    uint4 z1 = tile[1][tid.y][tid.x];
    uint4 z2 = tile[2][tid.y][tid.x];
    uint4 z3 = tile[3][tid.y][tid.x];

    Z2mEncElem re0 = z2m_prep_u2(z0.xy, sh);
    Z2mEncElem re1 = (col0 + 1 < p.cols) ? z2m_prep_u2(z1.xy, sh) : z2m_zero_elem();
    Z2mEncElem re2 = (col0 + 2 < p.cols) ? z2m_prep_u2(z2.xy, sh) : z2m_zero_elem();
    Z2mEncElem re3 = (col0 + 3 < p.cols) ? z2m_prep_u2(z3.xy, sh) : z2m_zero_elem();

    Z2mEncElem im0 = z2m_prep_u2(uint2(z0.z, z0.w ^ conj_mask), sh);
    Z2mEncElem im1 = (col0 + 1 < p.cols) ? z2m_prep_u2(uint2(z1.z, z1.w ^ conj_mask), sh) : z2m_zero_elem();
    Z2mEncElem im2 = (col0 + 2 < p.cols) ? z2m_prep_u2(uint2(z2.z, z2.w ^ conj_mask), sh) : z2m_zero_elem();
    Z2mEncElem im3 = (col0 + 3 < p.cols) ? z2m_prep_u2(uint2(z3.z, z3.w ^ conj_mask), sh) : z2m_zero_elem();

    z2m_emit_quad_dispatch(
        re0, re1, re2, re3, im0, im1, im2, im3,
        p.s, mbuf, out_c4, plane_stride_c4, dst_c4);
}

kernel void encode_z2m_trans_strided_u2(
    device const uint4 *vals [[buffer(0)]],
    device const int32_t *shifts [[buffer(1)]],
    device int8_t *out_planes [[buffer(2)]],
    constant ozaki_mtl_z2m_moduli_buf_t &mbuf [[buffer(3)]],
    constant ozaki_mtl_z2m_encode_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup uint4 tile[4][16][17];
    threadgroup int shift_tile[16];
    encode_z2m_trans_strided_u2_impl(vals, shifts, out_planes, mbuf, p, tile, shift_tile, tgid, tid);
}

kernel void encode_z2m_trans_strided_guarded_u2(
    device const uint4 *vals [[buffer(0)]],
    device const int32_t *shifts [[buffer(1)]],
    device int8_t *out_planes [[buffer(2)]],
    constant ozaki_mtl_z2m_moduli_buf_t &mbuf [[buffer(3)]],
    constant ozaki_mtl_z2m_encode_params_t &p [[buffer(4)]],
    device const uint32_t *status_flag [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup uint4 tile[4][16][17];
    threadgroup int shift_tile[16];
    if (status_flag[0] != 0u) return;
    encode_z2m_trans_strided_u2_impl(vals, shifts, out_planes, mbuf, p, tile, shift_tile, tgid, tid);
}

/* ============================================================================
 * Kernel 2b: Coalesced 2D Column Scanner & Finalizer for Transposed Operands
 * ============================================================================
 * Avoids 8x DRAM amplification & TLB thrashing on RowMajor NoTrans B (or any
 * operand with vec_stride == 1 && elem_stride > 1). TG=(32, 8, 1) reads 32
 * contiguous complex64 (uint4 = 512B = 4 full 128B cache lines) per warp. */

kernel void z2m_fast_scale_col_chunked_u2(
    device const uint4 *vals [[buffer(0)]],
    device ozaki_mtl_z2m_col_partial_t *partials [[buffer(1)]],
    constant ozaki_mtl_z2m_col_chunk_params_t &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    const uint v = tgid.x * 32u + tid.x;
    const uint chunk = tgid.y;
    const uint k0 = chunk * p.chunk_k;
    const uint k1 = min(p.length, k0 + p.chunk_k);

    int cur_peak = z2m_zero_exponent;
    int peak_re  = z2m_zero_exponent;
    int peak_im  = z2m_zero_exponent;
    float cur_sum = 0.0f;

    if (v < p.vectors && k0 < k1) {
        const size_t v_off = (size_t)v * (size_t)p.vec_stride;
        const size_t e_str = (size_t)p.elem_stride;
        const uint chunk_len = k1 - k0;
        if (chunk_len <= 32768u) {
            uint max_u_re = 0u;
            uint max_u_im = 0u;
            float sum_re = 0.0f;
            float sum_im = 0.0f;
            uint extreme = 0u;
            for (uint k = k0 + tid.y; k < k1; k += 8u) {
                uint4 z = vals[v_off + (size_t)k * e_str];
                z2m_fast_accum_branchless(z.xy, max_u_re, sum_re, extreme);
                z2m_fast_accum_branchless(z.zw, max_u_im, sum_im, extreme);
            }
            if (extreme != 0u) {
                for (uint k = k0 + tid.y; k < k1; k += 8u) {
                    uint4 z = vals[v_off + (size_t)k * e_str];
                    z2m_fast_scale_accum_exact(z.xy, cur_peak, cur_sum, peak_re);
                    z2m_fast_scale_accum_exact(z.zw, cur_peak, cur_sum, peak_im);
                }
            } else {
                if (max_u_re != 0u) peak_re = (int)(max_u_re >> 20) - 1023;
                if (max_u_im != 0u) peak_im = (int)(max_u_im >> 20) - 1023;
                cur_peak = max(peak_re, peak_im);
                if (cur_peak != z2m_zero_exponent) {
                    cur_sum = ldexp(sum_re + sum_im, -2 * cur_peak);
                }
            }
        } else {
            for (uint k = k0 + tid.y; k < k1; k += 8u) {
                uint4 z = vals[v_off + (size_t)k * e_str];
                z2m_fast_scale_accum_exact(z.xy, cur_peak, cur_sum, peak_re);
                z2m_fast_scale_accum_exact(z.zw, cur_peak, cur_sum, peak_im);
            }
        }
    }

    threadgroup int   tg_peaks[8][33];
    threadgroup int   tg_peaks_re[8][33];
    threadgroup int   tg_peaks_im[8][33];
    threadgroup float tg_sums[8][33];
    tg_peaks[tid.y][tid.x]    = cur_peak;
    tg_peaks_re[tid.y][tid.x] = peak_re;
    tg_peaks_im[tid.y][tid.x] = peak_im;
    tg_sums[tid.y][tid.x]     = cur_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid.y == 0u && v < p.vectors && chunk < p.chunks) {
        int g_peak    = tg_peaks[0][tid.x];
        int g_peak_re = tg_peaks_re[0][tid.x];
        int g_peak_im = tg_peaks_im[0][tid.x];
        for (uint j = 1u; j < 8u; ++j) {
            g_peak    = max(g_peak, tg_peaks[j][tid.x]);
            g_peak_re = max(g_peak_re, tg_peaks_re[j][tid.x]);
            g_peak_im = max(g_peak_im, tg_peaks_im[j][tid.x]);
        }
        float total_sum = 0.0f;
        if (g_peak != z2m_zero_exponent && g_peak <= 1023) {
            for (uint j = 0u; j < 8u; ++j) {
                int pj = tg_peaks[j][tid.x];
                if (pj != z2m_zero_exponent) {
                    int shift = pj - g_peak;
                    if (shift >= -50) {
                        total_sum += ldexp(tg_sums[j][tid.x], 2 * shift);
                    }
                }
            }
        }
        partials[(size_t)chunk * (size_t)p.vectors + (size_t)v] = {
            g_peak, g_peak_re, g_peak_im, total_sum
        };
    }
}

kernel void z2m_fast_scale_col_reduce_finalize_u2(
    device const ozaki_mtl_z2m_col_partial_t *partials [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device ozaki_mtl_z2m_scale_stats_t *scan_out [[buffer(2)]],
    device atomic_uint *status_flag [[buffer(3)]],
    constant ozaki_mtl_z2m_col_reduce_params_t &p [[buffer(4)]],
    uint v [[thread_position_in_grid]])
{
    if (v >= p.vectors) return;
    ozaki_mtl_z2m_col_partial_t first = partials[v];
    int global_peak    = first.peak;
    int global_peak_re = first.peak_re;
    int global_peak_im = first.peak_im;
    for (uint c = 1u; c < p.chunks; ++c) {
        ozaki_mtl_z2m_col_partial_t pc = partials[(size_t)c * (size_t)p.vectors + (size_t)v];
        global_peak    = max(global_peak, pc.peak);
        global_peak_re = max(global_peak_re, pc.peak_re);
        global_peak_im = max(global_peak_im, pc.peak_im);
    }

    float total_sum = 0.0f;
    if (global_peak != z2m_zero_exponent && global_peak <= 1023) {
        for (uint c = 0u; c < p.chunks; ++c) {
            ozaki_mtl_z2m_col_partial_t pc = partials[(size_t)c * (size_t)p.vectors + (size_t)v];
            if (pc.peak != z2m_zero_exponent) {
                int shift = pc.peak - global_peak;
                if (shift >= -50) {
                    total_sum += ldexp(pc.norm_square, 2 * shift);
                }
            }
        }
    }
    scan_out[v] = {global_peak, total_sum};

    int out_sh = 0;
    if (global_peak > 1023) {
        atomic_fetch_or_explicit(status_flag, OZ_ZFLAG_NONFINITE, memory_order_relaxed);
    } else {
        bool imbalanced = false;
        if (p.imbalance_delta_bits != 0 &&
            global_peak_re != z2m_zero_exponent &&
            global_peak_im != z2m_zero_exponent) {
            int diff = global_peak_re - global_peak_im;
            if (diff < 0) diff = -diff;
            if (p.imbalance_delta_bits < 0) {
                atomic_fetch_max_explicit(status_flag + 1, (uint)(diff + 1), memory_order_relaxed);
            } else if (diff > p.imbalance_delta_bits) {
                atomic_fetch_or_explicit(status_flag, OZ_ZFLAG_IMBALANCED, memory_order_relaxed);
                imbalanced = true;
            }
        }
        if (!imbalanced) {
            if (global_peak == z2m_zero_exponent && total_sum == 0.0f) {
                out_sh = 0;
            } else if (p.allow_gpu_accept == 0u || global_peak < -1074
                       || !(total_sum >= 1.0f && total_sum <= p.max_norm_square)) {
                atomic_fetch_or_explicit(status_flag, OZ_ZFLAG_AMBIGUOUS, memory_order_relaxed);
            } else {
                int q_hi = 0, q_lo = 0;
                float f_hi = 0.0f, f_lo = 0.0f;
                z2m_split_half_log2_f32(total_sum * p.inv_one_minus_margin, q_hi, f_hi);
                z2m_split_half_log2_f32(total_sum * p.inv_one_plus_margin, q_lo, f_lo);
                int fl_lo = (p.half_budget_int - global_peak - q_hi)
                          + (int)floor(p.half_budget_frac - f_hi - p.fp32_margin);
                int fl_hi = (p.half_budget_int - global_peak - q_lo)
                          + (int)floor(p.half_budget_frac - f_lo + p.fp32_margin);
                if (fl_lo == fl_hi) {
                    out_sh = fl_lo;
                } else {
                    atomic_fetch_or_explicit(status_flag, OZ_ZFLAG_AMBIGUOUS, memory_order_relaxed);
                }
            }
        }
    }
    shifts_out[v] = out_sh;
}

/* Vectorized pre-write finiteness scanner (4 complex64 elements/thread + simd_any). */
kernel void z2m_check_finite_strided_u2(
    device const uint4 *values [[buffer(0)]],
    device atomic_uint *status_flag [[buffer(1)]],
    constant ozaki_mtl_z2m_finite_params_t &p [[buffer(2)]],
    uint2 xy [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    bool rows_across = (p.col_stride > p.row_stride);
    uint fast_dim = rows_across ? p.rows : p.cols;
    uint slow_dim = rows_across ? p.cols : p.rows;
    uint fast_stride = rows_across ? p.row_stride : p.col_stride;
    uint slow_stride = rows_across ? p.col_stride : p.row_stride;

    uint f0 = xy.x << 2;
    uint s_idx = xy.y;
    bool nf = false;
    if (s_idx < slow_dim && f0 < fast_dim) {
        size_t base = (size_t)s_idx * (size_t)slow_stride + (size_t)f0 * (size_t)fast_stride;
        uint lim = min(4u, fast_dim - f0);
        if (fast_stride == 1u && lim == 4u) {
            uint4 z0 = values[base + 0u];
            uint4 z1 = values[base + 1u];
            uint4 z2 = values[base + 2u];
            uint4 z3 = values[base + 3u];
            nf = (((z0.y & 0x7FF00000u) == 0x7FF00000u) || ((z0.w & 0x7FF00000u) == 0x7FF00000u) ||
                  ((z1.y & 0x7FF00000u) == 0x7FF00000u) || ((z1.w & 0x7FF00000u) == 0x7FF00000u) ||
                  ((z2.y & 0x7FF00000u) == 0x7FF00000u) || ((z2.w & 0x7FF00000u) == 0x7FF00000u) ||
                  ((z3.y & 0x7FF00000u) == 0x7FF00000u) || ((z3.w & 0x7FF00000u) == 0x7FF00000u));
        } else {
            for (uint i = 0u; i < lim; ++i) {
                uint4 z = values[base + (size_t)i * (size_t)fast_stride];
                if (((z.y & 0x7FF00000u) == 0x7FF00000u) || ((z.w & 0x7FF00000u) == 0x7FF00000u)) {
                    nf = true;
                }
            }
        }
    }
    if (simd_any(nf) && simd_lane == 0u) {
        atomic_fetch_or_explicit(status_flag, OZ_ZFLAG_NONFINITE, memory_order_relaxed);
    }
}

#endif /* !OZAKI_Z2M_CRT_LOW_S */

/* ============================================================================
 * Kernel 3: Exact LIMB16 Gaussian-CRT Inversion + Soft-FP64 Complex Epilogue
 * ============================================================================ */

inline int z2m_clz64(uint64_t x) {
    uint hi = (uint)(x >> 32);
    if (hi != 0u) return (int)clz(hi);
    return 32 + (int)clz((uint)x);
}

inline uint2 z2m_u64_to_u2(uint64_t x) {
    return uint2((uint)(x & 0xFFFFFFFFULL), (uint)(x >> 32));
}

inline uint64_t z2m_u2_to_u64(uint2 x) {
    return ((uint64_t)x.y << 32) | (uint64_t)x.x;
}

inline int z2m_trim_limbs(thread const uint16_t *a, int n) {
    while (n > 0 && a[n - 1] == 0u) n--;
    return n;
}

inline int z2m_limbs_cmp_tc(thread const uint16_t *a, int na, constant const uint16_t *b, int nb) {
    na = z2m_trim_limbs(a, na);
    while (nb > 0 && b[nb - 1] == 0u) nb--;
    if (na != nb) return (na < nb) ? -1 : 1;
    for (int i = na - 1; i >= 0; i--) {
        if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
    }
    return 0;
}

inline int z2m_limbs_cmp_tt(thread const uint16_t *a, int na, thread const uint16_t *b, int nb) {
    na = z2m_trim_limbs(a, na);
    nb = z2m_trim_limbs(b, nb);
    if (na != nb) return (na < nb) ? -1 : 1;
    for (int i = na - 1; i >= 0; i--) {
        if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
    }
    return 0;
}

inline void z2m_limbs_mul_u16_c(
    constant const uint16_t *b, int nb, uint16_t factor,
    thread uint16_t *out, thread int *nout)
{
    for (int k = 0; k < OZAKI_MTL_Z2M_MAX_LIMBS; ++k) out[k] = 0u;
    if (nb == 0 || factor == 0u) {
        *nout = 0;
        return;
    }
    uint carry = 0u;
    int k = 0;
    for (; k < nb && k < OZAKI_MTL_Z2M_MAX_LIMBS; ++k) {
        uint prod = (uint)b[k] * (uint)factor + carry;
        out[k] = (uint16_t)(prod & 0xFFFFu);
        carry = prod >> 16;
    }
    while (carry != 0u && k < OZAKI_MTL_Z2M_MAX_LIMBS) {
        out[k++] = (uint16_t)(carry & 0xFFFFu);
        carry >>= 16;
    }
    *nout = z2m_trim_limbs(out, k);
}

inline void z2m_limbs_sub_tt(
    thread const uint16_t *a, int na, thread const uint16_t *b, int nb,
    thread uint16_t *out, thread int *nout)
{
    uint borrow = 0u;
    for (int k = 0; k < na; ++k) {
        uint av = (uint)a[k];
        uint bv = (k < nb) ? (uint)b[k] : 0u;
        uint sub = bv + borrow;
        if (av >= sub) {
            out[k] = (uint16_t)(av - sub);
            borrow = 0u;
        } else {
            out[k] = (uint16_t)((av + 0x10000u) - sub);
            borrow = 1u;
        }
    }
    *nout = z2m_trim_limbs(out, na);
}

inline void z2m_limbs_sub_ct(
    constant const uint16_t *a, int na, thread const uint16_t *b, int nb,
    thread uint16_t *out, thread int *nout)
{
    uint borrow = 0u;
    for (int k = 0; k < na; ++k) {
        uint av = (uint)a[k];
        uint bv = (k < nb) ? (uint)b[k] : 0u;
        uint sub = bv + borrow;
        if (av >= sub) {
            out[k] = (uint16_t)(av - sub);
            borrow = 0u;
        } else {
            out[k] = (uint16_t)((av + 0x10000u) - sub);
            borrow = 1u;
        }
    }
    *nout = z2m_trim_limbs(out, na);
}

inline uint z2m_get_limb_bit(thread const uint16_t *limbs, int nlimbs, int bit_idx) {
    if (bit_idx < 0) return 0u;
    int li = bit_idx >> 4;
    if (li >= nlimbs) return 0u;
    return ((uint)limbs[li] >> (bit_idx & 15)) & 1u;
}

inline uint z2m_any_low_bit(thread const uint16_t *limbs, int nlimbs, int hi_bit_inclusive) {
    if (hi_bit_inclusive < 0) return 0u;
    int full_limbs = (hi_bit_inclusive + 1) >> 4;
    int rem_bits = (hi_bit_inclusive + 1) & 15;
    int limit = (full_limbs < nlimbs) ? full_limbs : nlimbs;
    for (int i = 0; i < limit; ++i) {
        if (limbs[i] != 0u) return 1u;
    }
    if (rem_bits > 0 && full_limbs < nlimbs) {
        uint16_t mask = (uint16_t)((1u << rem_bits) - 1u);
        if ((limbs[full_limbs] & mask) != 0u) return 1u;
    }
    return 0u;
}

inline uint64_t z2m_extract_bits_range(thread const uint16_t *limbs, int lo_bit, int hi_bit) {
    int first = lo_bit >> 4;
    int offset = lo_bit & 15;
    uint64_t bits = uint64_t(limbs[first]) >> offset;
    int last = hi_bit >> 4;
    for (int k = first + 1; k <= last; ++k) {
        bits |= uint64_t(limbs[k]) << (((k - first) << 4) - offset);
    }
    return bits & ((1ULL << (hi_bit - lo_bit + 1)) - 1ULL);
}

inline uint2 z2m_pack_f64_u2(int sign, int exp_unbiased, uint64_t sig53) {
    uint sbit = ((uint)(sign & 1)) << 31;
    if (exp_unbiased >= 1024) {
        return uint2(0u, sbit | (0x7FFu << 20));
    }
    if (sig53 == 0ULL) {
        return uint2(0u, sbit);
    }
    if (exp_unbiased == -1022 && (sig53 >> 52) == 0ULL) {
        return uint2((uint)(sig53 & 0xFFFFFFFFULL), sbit | (uint)((sig53 >> 32) & 0xFFFFFu));
    }
    uint bexp = (uint)(exp_unbiased + 1023);
    uint64_t frac52 = sig53 & ((1ULL << 52) - 1ULL);
    return uint2((uint)(frac52 & 0xFFFFFFFFULL), sbit | (bexp << 20) | (uint)((frac52 >> 32) & 0xFFFFFu));
}

inline uint2 z2m_limbs_to_f64_rne_u2(int sign, thread const uint16_t *limbs, int nlimbs, int exp2_scale) {
    int top = nlimbs - 1;
    while (top >= 0 && limbs[top] == 0u) top--;
    if (top < 0) return z2m_pack_f64_u2(0, 0, 0ULL);

    int top_bit = 31 - (int)clz((uint)limbs[top]);
    int msb_bit = top * 16 + top_bit;
    int E = msb_bit + exp2_scale;

    if (E >= 1024) return z2m_pack_f64_u2(sign, 1024, 0ULL);

    if (E >= -1022) {
        int rshift = msb_bit - 52;
        uint64_t sig53 = 0ULL;
        if (rshift <= 0) {
            sig53 = z2m_extract_bits_range(limbs, 0, msb_bit) << (-rshift);
        } else {
            sig53 = z2m_extract_bits_range(limbs, rshift, msb_bit);
            uint guard = z2m_get_limb_bit(limbs, top + 1, rshift - 1);
            uint sticky = z2m_any_low_bit(limbs, top + 1, rshift - 2);
            if (guard != 0u && (sticky != 0u || (sig53 & 1ULL) != 0ULL)) {
                sig53++;
                if (sig53 == (1ULL << 53)) {
                    sig53 >>= 1;
                    E++;
                }
            }
        }
        return z2m_pack_f64_u2(sign, E, sig53);
    }

    int rshift = -1074 - exp2_scale;
    if (rshift > msb_bit + 1) return z2m_pack_f64_u2(sign, 0, 0ULL);
    if (rshift == msb_bit + 1) {
        uint sticky = z2m_any_low_bit(limbs, top + 1, msb_bit - 1);
        return (sticky != 0u) ? z2m_pack_f64_u2(sign, -1022, 1ULL) : z2m_pack_f64_u2(sign, 0, 0ULL);
    }
    uint64_t sig = 0ULL;
    if (rshift <= 0) {
        sig = z2m_extract_bits_range(limbs, 0, msb_bit) << (-rshift);
    } else {
        sig = z2m_extract_bits_range(limbs, rshift, msb_bit);
        uint guard = z2m_get_limb_bit(limbs, top + 1, rshift - 1);
        uint sticky = z2m_any_low_bit(limbs, top + 1, rshift - 2);
        if (guard != 0u && (sticky != 0u || (sig & 1ULL) != 0ULL)) {
            sig++;
        }
    }
    return z2m_pack_f64_u2(sign, -1022, sig);
}

inline int z2m_clamp_f64_scale(int64_t s64) {
    if (s64 > 4096LL) return 4096;
    if (s64 < -4096LL) return -4096;
    return (int)s64;
}

inline int z2m_mul_alpha_limbs(
    thread const uint16_t *mag, int nmag,
    constant const uint16_t *alpha_limbs, int na, thread uint16_t *prod)
{
    int max_p = nmag + na;
    for (int k = 0; k < max_p; ++k) prod[k] = 0u;

    for (int j = 0; j < na; ++j) {
        uint aj = (uint)alpha_limbs[j];
        if (aj == 0u) continue;
        uint carry = 0u;
        for (int i = 0; i < nmag; ++i) {
            uint val = (uint)prod[i + j] + (uint)mag[i] * aj + carry;
            prod[i + j] = (uint16_t)(val & 0xFFFFu);
            carry = val >> 16;
        }
        prod[nmag + j] = (uint16_t)carry;
    }
    return z2m_trim_limbs(prod, max_p);
}

inline uint2 z2m_limbs_mul_alpha_rne_u2(
    int z_sign, thread const uint16_t *mag, int nmag, int64_t scale64,
    int32_t alpha_kind, int32_t alpha_sign, int32_t alpha_exp2, int32_t alpha_nlimbs,
    constant const uint16_t *alpha_limbs,
    bool negate_alpha)
{
    nmag = z2m_trim_limbs(mag, nmag);
    if (nmag == 0 || alpha_kind == 0) {
        return uint2(0u, 0u);
    }
    int eff_alpha_sign = (alpha_sign ^ (negate_alpha ? 1 : 0)) & 1;
    if (alpha_kind == 1) {
        int res_sign = (z_sign ^ (negate_alpha ? 1 : 0)) & 1;
        return z2m_limbs_to_f64_rne_u2(res_sign, mag, nmag, z2m_clamp_f64_scale(scale64));
    }
    int res_sign = (z_sign ^ eff_alpha_sign) & 1;
    int total_scale = z2m_clamp_f64_scale(scale64 + (int64_t)alpha_exp2);
    if (alpha_kind == 2) {
        return z2m_limbs_to_f64_rne_u2(res_sign, mag, nmag, total_scale);
    }

    int na = alpha_nlimbs;
    if (na <= 0) return uint2(0u, 0u);
    if (na > 4) na = 4;
    if (nmag > OZAKI_MTL_Z2M_MAX_LIMBS) nmag = OZAKI_MTL_Z2M_MAX_LIMBS;

    uint16_t prod[OZAKI_MTL_Z2M_MAX_LIMBS + 4];
    int nprod = z2m_mul_alpha_limbs(mag, nmag, alpha_limbs, na, prod);
    return z2m_limbs_to_f64_rne_u2(res_sign, prod, nprod, total_scale);
}

enum { Z2M_ALPHA_PRODUCT_LIMBS = 14, Z2M_ALPHA_SUM_LIMBS = 18 };

inline int z2m_align_alpha_product(
    thread const uint16_t *src, int n, int64_t shift, thread uint16_t *dst)
{
    for (int i = 0; i < Z2M_ALPHA_SUM_LIMBS; ++i) dst[i] = 0u;
    if (shift <= -16 * n) {
        dst[0] = 1u;
        return 1;
    }
    if (shift >= 0) {
        int whole = (int)shift >> 4;
        int bits = (int)shift & 15;
        uint carry = 0u;
        for (int i = 0; i < n; ++i) {
            uint value = ((uint)src[i] << bits) | carry;
            dst[whole + i] = (uint16_t)value;
            carry = value >> 16;
        }
        if (carry) {
            dst[whole + n] = (uint16_t)carry;
            ++n;
        }
        return whole + n;
    }

    int cut = (int)-shift;
    int whole = cut >> 4;
    int bits = cut & 15;
    uint sticky = (uint)src[whole] & ((1u << bits) - 1u);
    for (int i = 0; i < whole; ++i) sticky |= src[i];
    for (int i = whole; i < n; ++i) {
        uint value = src[i];
        if (i + 1 < n) value |= (uint)src[i + 1] << 16;
        dst[i - whole] = (uint16_t)(value >> bits);
    }
    dst[0] |= (sticky != 0u);
    return z2m_trim_limbs(dst, n - whole);
}

inline uint2 z2m_limbs_mul_add_alpha_rne_u2(
    int sign1, thread const uint16_t *prod1, int n1,
    int sign2, thread const uint16_t *prod2, int n2, int64_t scale,
    constant const ozaki_mtl_z2m_epilogue_t &ep, bool negate_im_alpha)
{
    if (n1 == 0) {
        return z2m_limbs_mul_alpha_rne_u2(
            sign2, prod2, n2, scale, ep.alpha_im_kind, ep.alpha_im_sign,
            ep.alpha_im_exp2, ep.alpha_im_nlimbs, ep.alpha_im_limbs, negate_im_alpha);
    }
    if (n2 == 0) {
        return z2m_limbs_mul_alpha_rne_u2(
            sign1, prod1, n1, scale, ep.alpha_re_kind, ep.alpha_re_sign,
            ep.alpha_re_exp2, ep.alpha_re_nlimbs, ep.alpha_re_limbs, false);
    }
    /* The fixed 2M modulus product uses at most 10 limbs and alpha at most 4. */
    uint16_t wide1[Z2M_ALPHA_PRODUCT_LIMBS], wide2[Z2M_ALPHA_PRODUCT_LIMBS];
    if (ep.alpha_re_kind == 3) {
        n1 = z2m_mul_alpha_limbs(prod1, n1, ep.alpha_re_limbs, ep.alpha_re_nlimbs, wide1);
        prod1 = wide1;
    }
    if (ep.alpha_im_kind == 3) {
        n2 = z2m_mul_alpha_limbs(prod2, n2, ep.alpha_im_limbs, ep.alpha_im_nlimbs, wide2);
        prod2 = wide2;
    }
    sign1 ^= ep.alpha_re_sign;
    sign2 ^= ep.alpha_im_sign ^ (int)negate_im_alpha;
    int64_t exp1 = ep.alpha_re_exp2;
    int64_t exp2 = ep.alpha_im_exp2;
    int64_t top1 = exp1 + 16 * (n1 - 1) + 31 - (int)clz((uint)prod1[n1 - 1]);
    int64_t top2 = exp2 + 16 * (n2 - 1) + 31 - (int)clz((uint)prod2[n2 - 1]);
    int64_t top = top1 > top2 ? top1 : top2;
    int64_t bottom = exp1 < exp2 ? exp1 : exp2;
    int64_t window_bottom = top - (16 * Z2M_ALPHA_SUM_LIMBS - 2);
    if (bottom < window_bottom) bottom = window_bottom;

    /* The top bit is reserved for carry. If a term is clipped, its leading
     * bit is at least 64 below top. The dominant term is exact and even in
     * window units, as are nearby binary64 midpoints. Jamming the tail
     * preserves the signed sum's side of each midpoint. */
    uint16_t aligned1[Z2M_ALPHA_SUM_LIMBS], aligned2[Z2M_ALPHA_SUM_LIMBS];
    n1 = z2m_align_alpha_product(prod1, n1, exp1 - bottom, aligned1);
    n2 = z2m_align_alpha_product(prod2, n2, exp2 - bottom, aligned2);
    if (sign1 == sign2) {
        n1 = max(n1, n2);
        uint carry = 0u;
        for (int i = 0; i < n1; ++i) {
            uint sum = (uint)aligned1[i] + (uint)aligned2[i] + carry;
            aligned1[i] = (uint16_t)sum;
            carry = sum >> 16;
        }
        if (carry) {
            aligned1[n1] = (uint16_t)carry;
            ++n1;
        }
    } else if (z2m_limbs_cmp_tt(aligned1, n1, aligned2, n2) >= 0) {
        z2m_limbs_sub_tt(aligned1, n1, aligned2, n2, aligned1, &n1);
    } else {
        z2m_limbs_sub_tt(aligned2, n2, aligned1, n1, aligned1, &n1);
        sign1 = sign2;
    }
    return z2m_limbs_to_f64_rne_u2(sign1, aligned1, n1, z2m_clamp_f64_scale(scale + bottom));
}

inline uint2 z2m_soft_f64_nan_prop_u2(uint64_t a_bits, uint64_t b_bits, bool a_nan, bool b_nan) {
    constexpr uint64_t kQNaNBit = 0x0008000000000000ULL;
    bool a_snan = a_nan && ((a_bits & kQNaNBit) == 0ULL);
    bool b_snan = b_nan && ((b_bits & kQNaNBit) == 0ULL);
    if (a_snan) return z2m_u64_to_u2(a_bits | kQNaNBit);
    if (b_snan) return z2m_u64_to_u2(b_bits | kQNaNBit);
    if (a_nan)  return z2m_u64_to_u2(a_bits);
    return z2m_u64_to_u2(b_bits);
}

inline uint2 z2m_soft_f64_mul_u2(uint2 a, uint2 b) {
    uint64_t a_bits = z2m_u2_to_u64(a);
    uint64_t b_bits = z2m_u2_to_u64(b);
    int sign_a = (int)(a.y >> 31);
    int sign_b = (int)(b.y >> 31);
    int res_sign = sign_a ^ sign_b;
    uint exp_a = (a.y >> 20) & 0x7FFu;
    uint exp_b = (b.y >> 20) & 0x7FFu;
    uint64_t frac_a = a_bits & 0x000FFFFFFFFFFFFFULL;
    uint64_t frac_b = b_bits & 0x000FFFFFFFFFFFFFULL;

    bool a_nan = (exp_a == 0x7FFu) && (frac_a != 0ULL);
    bool b_nan = (exp_b == 0x7FFu) && (frac_b != 0ULL);
    if (a_nan || b_nan) {
        return z2m_soft_f64_nan_prop_u2(a_bits, b_bits, a_nan, b_nan);
    }

    bool a_zero = (exp_a == 0u) && (frac_a == 0ULL);
    bool b_zero = (exp_b == 0u) && (frac_b == 0ULL);
    bool a_inf  = (exp_a == 0x7FFu);
    bool b_inf  = (exp_b == 0x7FFu);

    if (a_inf || b_inf) {
        if (a_zero || b_zero) return uint2(0u, 0x7FF80000u);
        return uint2(0u, ((uint)res_sign << 31) | 0x7FF00000u);
    }
    if (a_zero || b_zero) {
        return uint2(0u, (uint)res_sign << 31);
    }

    int ea, eb;
    uint64_t sig_a, sig_b;
    if (exp_a == 0u) {
        int lz = z2m_clz64(frac_a) - 11;
        sig_a = frac_a << lz;
        ea = -1022 - lz;
    } else {
        sig_a = (1ULL << 52) | frac_a;
        ea = (int)exp_a - 1023;
    }
    if (exp_b == 0u) {
        int lz = z2m_clz64(frac_b) - 11;
        sig_b = frac_b << lz;
        eb = -1022 - lz;
    } else {
        sig_b = (1ULL << 52) | frac_b;
        eb = (int)exp_b - 1023;
    }

    /* Exact 53x53 -> 106-bit product via 32x32->64 splits (zero 64-bit mulhi). */
    uint32_t a_lo = (uint32_t)(sig_a & 0xFFFFFFFFULL);
    uint32_t a_hi = (uint32_t)(sig_a >> 32);
    uint32_t b_lo = (uint32_t)(sig_b & 0xFFFFFFFFULL);
    uint32_t b_hi = (uint32_t)(sig_b >> 32);

    uint64_t p0 = (uint64_t)a_lo * (uint64_t)b_lo;
    uint64_t p1 = (uint64_t)a_lo * (uint64_t)b_hi;
    uint64_t p2 = (uint64_t)a_hi * (uint64_t)b_lo;
    uint64_t p3 = (uint64_t)a_hi * (uint64_t)b_hi;

    uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL);
    uint64_t prod_lo = (p0 & 0xFFFFFFFFULL) | (mid << 32);
    uint64_t prod_hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);

    int res_exp = ea + eb;
    uint64_t q_hi, q_lo;
    if ((prod_hi & (1ULL << 41)) != 0ULL) {
        res_exp++;
        q_hi = (prod_hi << 22) | (prod_lo >> 42);
        q_lo = prod_lo << 22;
    } else {
        q_hi = (prod_hi << 23) | (prod_lo >> 41);
        q_lo = prod_lo << 23;
    }

    if (res_exp >= 1024) return z2m_pack_f64_u2(res_sign, 1024, 0ULL);

    if (res_exp >= -1022) {
        uint64_t sig53 = q_hi >> 11;
        uint64_t guard = (q_hi >> 10) & 1ULL;
        bool sticky = ((q_hi & 0x3FFULL) != 0ULL) || (q_lo != 0ULL);
        if (guard != 0ULL && (sticky || ((sig53 & 1ULL) != 0ULL))) {
            sig53++;
            if (sig53 == (1ULL << 53)) {
                sig53 >>= 1;
                res_exp++;
            }
        }
        return z2m_pack_f64_u2(res_sign, res_exp, sig53);
    }

    int total_shift = -1011 - res_exp;
    if (total_shift > 64) return z2m_pack_f64_u2(res_sign, 0, 0ULL);
    if (total_shift == 64) {
        bool sticky = ((q_hi & 0x7FFFFFFFFFFFFFFFULL) != 0ULL) || (q_lo != 0ULL);
        return sticky ? z2m_pack_f64_u2(res_sign, -1022, 1ULL) : z2m_pack_f64_u2(res_sign, 0, 0ULL);
    }
    uint64_t sig = q_hi >> total_shift;
    uint64_t guard = (q_hi >> (total_shift - 1)) & 1ULL;
    uint64_t low_mask = (1ULL << (total_shift - 1)) - 1ULL;
    bool sticky = ((q_hi & low_mask) != 0ULL) || (q_lo != 0ULL);
    if (guard != 0ULL && (sticky || ((sig & 1ULL) != 0ULL))) {
        sig++;
    }
    return z2m_pack_f64_u2(res_sign, -1022, sig);
}

inline uint2 z2m_soft_f64_add_u2(uint2 a, uint2 b) {
    uint64_t a_bits = z2m_u2_to_u64(a);
    uint64_t b_bits = z2m_u2_to_u64(b);
    int sign_a = (int)(a.y >> 31);
    int sign_b = (int)(b.y >> 31);
    uint exp_a = (a.y >> 20) & 0x7FFu;
    uint exp_b = (b.y >> 20) & 0x7FFu;
    uint64_t frac_a = a_bits & 0x000FFFFFFFFFFFFFULL;
    uint64_t frac_b = b_bits & 0x000FFFFFFFFFFFFFULL;

    bool a_nan = (exp_a == 0x7FFu) && (frac_a != 0ULL);
    bool b_nan = (exp_b == 0x7FFu) && (frac_b != 0ULL);
    if (a_nan || b_nan) {
        return z2m_soft_f64_nan_prop_u2(a_bits, b_bits, a_nan, b_nan);
    }

    bool a_inf = (exp_a == 0x7FFu);
    bool b_inf = (exp_b == 0x7FFu);
    if (a_inf && b_inf) {
        if (sign_a != sign_b) return uint2(0u, 0x7FF80000u);
        return a;
    }
    if (a_inf) return a;
    if (b_inf) return b;

    bool a_zero = (exp_a == 0u) && (frac_a == 0ULL);
    bool b_zero = (exp_b == 0u) && (frac_b == 0ULL);
    if (a_zero && b_zero) {
        return uint2(0u, ((uint)(sign_a & sign_b)) << 31);
    }
    if (a_zero) return b;
    if (b_zero) return a;

    int ea = (exp_a == 0u) ? -1022 : ((int)exp_a - 1023);
    int eb = (exp_b == 0u) ? -1022 : ((int)exp_b - 1023);
    uint64_t sig_a = (exp_a == 0u) ? frac_a : ((1ULL << 52) | frac_a);
    uint64_t sig_b = (exp_b == 0u) ? frac_b : ((1ULL << 52) | frac_b);

    if (ea < eb || (ea == eb && sig_a < sig_b)) {
        int ts = sign_a; sign_a = sign_b; sign_b = ts;
        int te = ea; ea = eb; eb = te;
        uint64_t tm = sig_a; sig_a = sig_b; sig_b = tm;
    }

    int diff = ea - eb;
    if (sign_a != sign_b && diff == 0 && sig_a == sig_b) {
        return uint2(0u, 0u);
    }

    uint64_t a_ext = sig_a << 3;
    uint64_t b_ext;
    if (diff == 0) {
        b_ext = sig_b << 3;
    } else if (diff <= 3) {
        b_ext = sig_b << (3 - diff);
    } else if (diff <= 55) {
        int drop = diff - 3;
        uint64_t mask = (1ULL << drop) - 1ULL;
        uint64_t sticky_b = ((sig_b & mask) != 0ULL) ? 1ULL : 0ULL;
        b_ext = (sig_b >> drop) | sticky_b;
    } else {
        b_ext = 1ULL;
    }

    int res_exp = ea;
    uint64_t r_ext;
    if (sign_a == sign_b) {
        r_ext = a_ext + b_ext;
        if ((r_ext & (1ULL << 56)) != 0ULL) {
            r_ext = (r_ext >> 1) | (r_ext & 1ULL);
            res_exp++;
        }
    } else {
        r_ext = a_ext - b_ext;
        if (r_ext < (1ULL << 55) && res_exp > -1022) {
            int lz = z2m_clz64(r_ext) - 8;
            int max_shift = res_exp + 1022;
            int shift = (lz < max_shift) ? lz : max_shift;
            r_ext <<= shift;
            res_exp -= shift;
        }
    }

    uint64_t sig53 = r_ext >> 3;
    uint64_t guard = (r_ext >> 2) & 1ULL;
    bool sticky = (r_ext & 3ULL) != 0ULL;
    if (guard != 0ULL && (sticky || ((sig53 & 1ULL) != 0ULL))) {
        sig53++;
        if (sig53 == (1ULL << 53)) {
            sig53 >>= 1;
            res_exp++;
        }
    }
    return z2m_pack_f64_u2(sign_a, res_exp, sig53);
}

#ifndef OZAKI_Z2M_CRT_LOW_S

inline void z2m_crt_limb16_finish(
    thread const uint (&partial)[OZAKI_MTL_Z2M_MAX_LIMBS],
    float approx,
    constant ozaki_mtl_z2m_crt_params_t &p,
    thread uint16_t (&mag)[OZAKI_MTL_Z2M_MAX_LIMBS],
    thread int &sign,
    thread int &nmag)
{
    uint16_t Y[OZAKI_MTL_Z2M_MAX_LIMBS];
    for (int k = 0; k < OZAKI_MTL_Z2M_MAX_LIMBS; ++k) Y[k] = 0u;
    uint carry = 0u;
    int nY = p.M_nlimbs;
    for (int k = 0; k < nY; ++k) {
        uint val = partial[k] + carry;
        Y[k] = (uint16_t)(val & 0xFFFFu);
        carry = val >> 16;
    }
    while (carry != 0u && nY < OZAKI_MTL_Z2M_MAX_LIMBS) {
        Y[nY++] = (uint16_t)(carry & 0xFFFFu);
        carry >>= 16;
    }
    nY = z2m_trim_limbs(Y, nY);

    int q = (int)floor(approx + 0.5f);
    if (q < 0) q = 0;

    uint16_t Q[OZAKI_MTL_Z2M_MAX_LIMBS];
    int nQ = 0;
    z2m_limbs_mul_u16_c(p.M_limbs, p.M_nlimbs, (uint16_t)q, Q, &nQ);

    for (int k = 0; k < OZAKI_MTL_Z2M_MAX_LIMBS; ++k) mag[k] = 0u;
    if (z2m_limbs_cmp_tt(Y, nY, Q, nQ) >= 0) {
        sign = 0;
        z2m_limbs_sub_tt(Y, nY, Q, nQ, mag, &nmag);
    } else {
        sign = 1;
        z2m_limbs_sub_tt(Q, nQ, Y, nY, mag, &nmag);
    }

    if (z2m_limbs_cmp_tc(mag, nmag, p.M_half_limbs, p.M_half_nlimbs) > 0) {
        z2m_limbs_sub_ct(p.M_limbs, p.M_nlimbs, mag, nmag, mag, &nmag);
        sign ^= 1;
    }
    if (nmag == 0) sign = 0;
}

inline void crt_limb16_z2m_epilogue_u2_impl(
    device const uint8_t *C_rem,
    device const int32_t *mu_A,
    device const int32_t *nu_B,
    device uint4 *C_out,
    constant ozaki_mtl_z2m_crt_params_t &p,
    constant ozaki_mtl_z2m_epilogue_t &ep,
    uint2 gid)
{
    int col = (int)gid.x;
    int row = (int)gid.y;
    if (row >= p.M || col >= p.N) return;

    size_t plane_stride = (size_t)p.M * (size_t)p.N;
    size_t elem_idx = (size_t)row * (size_t)p.N + (size_t)col;

    uint partial_re[OZAKI_MTL_Z2M_MAX_LIMBS];
    uint partial_im[OZAKI_MTL_Z2M_MAX_LIMBS];
    for (int k = 0; k < OZAKI_MTL_Z2M_MAX_LIMBS; ++k) {
        partial_re[k] = 0u;
        partial_im[k] = 0u;
    }
    float approx_re = 0.0f;
    float approx_im = 0.0f;

    /* Simultaneous Gaussian-CRT inversion & LIMB16 partial accumulation:
     *   C_r^(t) = inv2_t  * (C_+ + C_-) mod m_t
     *   C_i^(t) = inv2r_t * (C_+ - C_-) mod m_t */
    for (int t = 0; t < p.s; ++t) {
        uint cp = (uint)C_rem[(size_t)(2 * t)     * plane_stride + elem_idx];
        uint cm = (uint)C_rem[(size_t)(2 * t + 1) * plane_stride + elem_idx];
        uint mt = p.m[t];
        uint recip = z2m_recip.value[mt];

        uint cr = z2m_reduce_u32(p.inv2[t]  * (cp + cm), mt, recip);
        uint ci = z2m_reduce_u32(p.inv2r[t] * (cp + mt - cm), mt, recip);

        int nlim = p.Mi_yi_nlimbs[t];
        for (int k = 0; k < nlim; ++k) {
            uint w = (uint)p.Mi_yi_limbs[t][k];
            partial_re[k] += cr * w;
            partial_im[k] += ci * w;
        }
        float qw = p.q_weight_f32[t];
        approx_re = fma((float)cr, qw, approx_re);
        approx_im = fma((float)ci, qw, approx_im);
    }

    uint16_t mag_r[OZAKI_MTL_Z2M_MAX_LIMBS];
    uint16_t mag_i[OZAKI_MTL_Z2M_MAX_LIMBS];
    int sign_r = 0, nmag_r = 0;
    int sign_i = 0, nmag_i = 0;
    z2m_crt_limb16_finish(partial_re, approx_re, p, mag_r, sign_r, nmag_r);
    z2m_crt_limb16_finish(partial_im, approx_im, p, mag_i, sign_i, nmag_i);

    int64_t scale64 = -((int64_t)mu_A[row] + (int64_t)nu_B[col]);

    /* Complex P = alpha * Q */
    bool has_ar = (ep.alpha_re_kind != 0);
    bool has_ai = (ep.alpha_im_kind != 0);
    uint2 p_re, p_im;
    if (!has_ar && !has_ai) {
        p_re = uint2(0u, 0u);
        p_im = uint2(0u, 0u);
    } else if (has_ar && !has_ai) {
        p_re = z2m_limbs_mul_alpha_rne_u2(
            sign_r, mag_r, nmag_r, scale64,
            ep.alpha_re_kind, ep.alpha_re_sign, ep.alpha_re_exp2, ep.alpha_re_nlimbs, ep.alpha_re_limbs, false);
        p_im = z2m_limbs_mul_alpha_rne_u2(
            sign_i, mag_i, nmag_i, scale64,
            ep.alpha_re_kind, ep.alpha_re_sign, ep.alpha_re_exp2, ep.alpha_re_nlimbs, ep.alpha_re_limbs, false);
    } else if (!has_ar && has_ai) {
        p_re = z2m_limbs_mul_alpha_rne_u2(
            sign_i, mag_i, nmag_i, scale64,
            ep.alpha_im_kind, ep.alpha_im_sign, ep.alpha_im_exp2, ep.alpha_im_nlimbs, ep.alpha_im_limbs, true);
        p_im = z2m_limbs_mul_alpha_rne_u2(
            sign_r, mag_r, nmag_r, scale64,
            ep.alpha_im_kind, ep.alpha_im_sign, ep.alpha_im_exp2, ep.alpha_im_nlimbs, ep.alpha_im_limbs, false);
    } else {
        p_re = z2m_limbs_mul_add_alpha_rne_u2(
            sign_r, mag_r, nmag_r, sign_i, mag_i, nmag_i, scale64, ep, true);
        p_im = z2m_limbs_mul_add_alpha_rne_u2(
            sign_i, mag_i, nmag_i, sign_r, mag_r, nmag_r, scale64, ep, false);
    }

    size_t c_idx = (size_t)row * (size_t)ep.c_row_stride + (size_t)col * (size_t)ep.c_col_stride;
    if (ep.beta_kind == 0) {
        /* NEVER read C0 when beta == (0, 0). */
        C_out[c_idx] = uint4(p_re.x, p_re.y, p_im.x, p_im.y);
        return;
    }

    uint4 c0 = C_out[c_idx];
    uint2 c0_re = c0.xy;
    uint2 c0_im = c0.zw;
    uint2 out_re, out_im;

    if (ep.beta_kind == 1) {
        out_re = z2m_soft_f64_add_u2(p_re, c0_re);
        out_im = z2m_soft_f64_add_u2(p_im, c0_im);
    } else if (ep.beta_kind == 2) {
        out_re = z2m_soft_f64_add_u2(p_re, uint2(c0_re.x, c0_re.y ^ 0x80000000u));
        out_im = z2m_soft_f64_add_u2(p_im, uint2(c0_im.x, c0_im.y ^ 0x80000000u));
    } else if (ep.beta_kind == 3) {
        uint2 br = uint2(ep.beta_re_lo, ep.beta_re_hi);
        out_re = z2m_soft_f64_add_u2(p_re, z2m_soft_f64_mul_u2(br, c0_re));
        out_im = z2m_soft_f64_add_u2(p_im, z2m_soft_f64_mul_u2(br, c0_im));
    } else {
        uint2 br = uint2(ep.beta_re_lo, ep.beta_re_hi);
        uint2 bi = uint2(ep.beta_im_lo, ep.beta_im_hi);
        uint2 bi_c0i = z2m_soft_f64_mul_u2(bi, c0_im);
        uint2 d_re = z2m_soft_f64_add_u2(
            z2m_soft_f64_mul_u2(br, c0_re),
            uint2(bi_c0i.x, bi_c0i.y ^ 0x80000000u));
        uint2 d_im = z2m_soft_f64_add_u2(
            z2m_soft_f64_mul_u2(br, c0_im),
            z2m_soft_f64_mul_u2(bi, c0_re));
        out_re = z2m_soft_f64_add_u2(p_re, d_re);
        out_im = z2m_soft_f64_add_u2(p_im, d_im);
    }

    C_out[c_idx] = uint4(out_re.x, out_re.y, out_im.x, out_im.y);
}

/* Guarded production Z2M CRT + epilogue kernel: skips immediately on non-finite,
 * ambiguous, or imbalanced status_flag (leaving C_out 100% untouched). */
kernel void crt_limb16_z2m_epilogue_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    device const uint32_t *status_flag [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    crt_limb16_z2m_epilogue_u2_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid);
}

/* Unguarded variant for host-resolved or direct unit-test dispatches. */
kernel void crt_limb16_z2m_epilogue_unguarded_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    crt_limb16_z2m_epilogue_u2_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid);
}

#endif /* !OZAKI_Z2M_CRT_LOW_S */

/* ============================================================================
 * Kernel 3b: Absorbed-Weight Zero-Mulhi Compile-Time Specialized 2M CRT (s=15,16,18)
 * ============================================================================
 * Absorbs inv2[t] and inv2r[t] directly into compile-time CRT weights:
 *   W_re[t] = ((inv2[t]  * y_t) mod m_t) * M_t
 *   W_im[t] = ((inv2r[t] * y_t) mod m_t) * M_t
 * so the inner loop uses ONLY unreduced spm = cp + cm and dpm = cp + m_t - cm
 * with ZERO mulhi, ZERO multiply reductions, ZERO constant-buffer loads, and
 * ZERO MAX_LIMBS=16 stack spills! */

inline uint2 z2m_u32_words_to_f64_rne_u2(
    int sign, int top_word, uint32_t hi32, uint32_t mid32, uint32_t lo32, uint32_t tail_or,
    int exp2_scale)
{
    int lz = (int)clz(hi32);
    int msb_bit = top_word * 32 + (31 - lz);
    int E = msb_bit + exp2_scale;
    if (E >= 1024) {
        return z2m_pack_f64_u2(sign, 1024, 0ULL);
    }

    uint64_t hm = ((uint64_t)hi32 << 32) | (uint64_t)mid32;
    uint64_t norm_hi = (lz == 0) ? hm : ((hm << lz) | ((uint64_t)lo32 >> (32 - lz)));
    uint32_t norm_lo = (lz == 0) ? lo32 : (lo32 << lz);
    bool low_nonzero = (norm_lo != 0u) || (tail_or != 0u);

    if (E >= -1022) {
        uint64_t sig53 = norm_hi >> 11;
        uint64_t guard = (norm_hi >> 10) & 1ULL;
        bool sticky = ((norm_hi & 0x3FFULL) != 0ULL) || low_nonzero;
        if (guard != 0ULL && (sticky || ((sig53 & 1ULL) != 0ULL))) {
            sig53++;
            if (sig53 == (1ULL << 53)) {
                sig53 >>= 1;
                E++;
            }
        }
        return z2m_pack_f64_u2(sign, E, sig53);
    }

    int shift = -1011 - E;
    if (shift > 64) {
        return z2m_pack_f64_u2(sign, 0, 0ULL);
    }
    if (shift == 64) {
        bool sticky = ((norm_hi & 0x7FFFFFFFFFFFFFFFULL) != 0ULL) || low_nonzero;
        return sticky ? z2m_pack_f64_u2(sign, -1022, 1ULL) : z2m_pack_f64_u2(sign, 0, 0ULL);
    }
    uint64_t sig = norm_hi >> shift;
    uint64_t guard = (norm_hi >> (shift - 1)) & 1ULL;
    uint64_t low_mask = (1ULL << (shift - 1)) - 1ULL;
    bool sticky = ((norm_hi & low_mask) != 0ULL) || low_nonzero;
    if (guard != 0ULL && (sticky || ((sig & 1ULL) != 0ULL))) {
        sig++;
    }
    return z2m_pack_f64_u2(sign, -1022, sig);
}

inline uint2 z2m_u32x3_to_f64_rne_u2(
    int sign, uint32_t w0, uint32_t w1, uint32_t w2, int exp2_scale)
{
    if (w2 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 2, w2, w1, w0, 0u, exp2_scale);
    if (w1 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 1, w1, w0, 0u, 0u, exp2_scale);
    if (w0 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 0, w0, 0u, 0u, 0u, exp2_scale);
    return z2m_pack_f64_u2(0, 0, 0ULL);
}

inline uint2 z2m_u32x4_to_f64_rne_u2(
    int sign, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int exp2_scale)
{
    if (w3 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 3, w3, w2, w1, w0, exp2_scale);
    if (w2 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 2, w2, w1, w0, 0u, exp2_scale);
    if (w1 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 1, w1, w0, 0u, 0u, exp2_scale);
    if (w0 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 0, w0, 0u, 0u, 0u, exp2_scale);
    return z2m_pack_f64_u2(0, 0, 0ULL);
}

inline uint2 z2m_u32x5_to_f64_rne_u2(
    int sign, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, int exp2_scale)
{
    if (w4 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 4, w4, w3, w2, w1 | w0, exp2_scale);
    if (w3 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 3, w3, w2, w1, w0, exp2_scale);
    if (w2 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 2, w2, w1, w0, 0u, exp2_scale);
    if (w1 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 1, w1, w0, 0u, 0u, exp2_scale);
    if (w0 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 0, w0, 0u, 0u, 0u, exp2_scale);
    return z2m_pack_f64_u2(0, 0, 0ULL);
}

inline uint2 z2m_u32x7_to_f64_rne_u2(
    int sign,
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5, uint32_t w6,
    int exp2_scale)
{
    if (w6 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 6, w6, w5, w4, w3 | w2 | w1 | w0, exp2_scale);
    if (w5 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 5, w5, w4, w3, w2 | w1 | w0, exp2_scale);
    if (w4 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 4, w4, w3, w2, w1 | w0, exp2_scale);
    if (w3 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 3, w3, w2, w1, w0, exp2_scale);
    if (w2 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 2, w2, w1, w0, 0u, exp2_scale);
    if (w1 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 1, w1, w0, 0u, 0u, exp2_scale);
    if (w0 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 0, w0, 0u, 0u, 0u, exp2_scale);
    return z2m_pack_f64_u2(0, 0, 0ULL);
}

inline uint2 z2m_u32x8_to_f64_rne_u2(
    int sign,
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7,
    int exp2_scale)
{
    if (w7 != 0u) return z2m_u32_words_to_f64_rne_u2(sign, 7, w7, w6, w5, w4 | w3 | w2 | w1 | w0, exp2_scale);
    return z2m_u32x7_to_f64_rne_u2(sign, w0, w1, w2, w3, w4, w5, w6, exp2_scale);
}

inline void z2m_u32x5_mul_mant(
    uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t m4,
    int32_t alpha_kind, int32_t alpha_nlimbs, constant const uint16_t *alpha_limbs,
    thread uint32_t &w0, thread uint32_t &w1, thread uint32_t &w2, thread uint32_t &w3,
    thread uint32_t &w4, thread uint32_t &w5, thread uint32_t &w6)
{
    if (alpha_kind != 3) {
        w0 = m0; w1 = m1; w2 = m2; w3 = m3; w4 = m4; w5 = 0u; w6 = 0u;
        return;
    }
    uint32_t al0 = (uint32_t)alpha_limbs[0];
    uint32_t al1 = (alpha_nlimbs > 1) ? (uint32_t)alpha_limbs[1] : 0u;
    uint32_t al2 = (alpha_nlimbs > 2) ? (uint32_t)alpha_limbs[2] : 0u;
    uint32_t al3 = (alpha_nlimbs > 3) ? (uint32_t)alpha_limbs[3] : 0u;
    uint32_t a0 = al0 | (al1 << 16);
    uint32_t a1 = al2 | (al3 << 16);

    uint64_t t0 = (uint64_t)m0 * (uint64_t)a0;
    w0 = (uint32_t)t0;
    uint64_t t1 = (uint64_t)m1 * (uint64_t)a0 + (t0 >> 32);
    uint32_t r1 = (uint32_t)t1;
    uint64_t t2 = (uint64_t)m2 * (uint64_t)a0 + (t1 >> 32);
    uint32_t r2 = (uint32_t)t2;
    uint64_t t3 = (uint64_t)m3 * (uint64_t)a0 + (t2 >> 32);
    uint32_t r3 = (uint32_t)t3;
    uint64_t t4 = (uint64_t)m4 * (uint64_t)a0 + (t3 >> 32);
    uint32_t r4 = (uint32_t)t4;
    uint32_t r5 = (uint32_t)(t4 >> 32);

    uint64_t u1 = (uint64_t)r1 + (uint64_t)m0 * (uint64_t)a1;
    w1 = (uint32_t)u1;
    uint64_t u2 = (uint64_t)r2 + (uint64_t)m1 * (uint64_t)a1 + (u1 >> 32);
    w2 = (uint32_t)u2;
    uint64_t u3 = (uint64_t)r3 + (uint64_t)m2 * (uint64_t)a1 + (u2 >> 32);
    w3 = (uint32_t)u3;
    uint64_t u4 = (uint64_t)r4 + (uint64_t)m3 * (uint64_t)a1 + (u3 >> 32);
    w4 = (uint32_t)u4;
    uint64_t u5 = (uint64_t)r5 + (uint64_t)m4 * (uint64_t)a1 + (u4 >> 32);
    w5 = (uint32_t)u5;
    w6 = (uint32_t)(u5 >> 32);
}

inline void z2m_shl_u32x7_to_8(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5, uint32_t w6,
    uint sh,
    thread uint32_t &a0, thread uint32_t &a1, thread uint32_t &a2, thread uint32_t &a3,
    thread uint32_t &a4, thread uint32_t &a5, thread uint32_t &a6, thread uint32_t &a7)
{
    if (sh == 0u) {
        a0 = w0; a1 = w1; a2 = w2; a3 = w3; a4 = w4; a5 = w5; a6 = w6; a7 = 0u;
    } else if (sh == 32u) {
        a0 = 0u; a1 = w0; a2 = w1; a3 = w2; a4 = w3; a5 = w4; a6 = w5; a7 = w6;
    } else {
        uint rsh = 32u - sh;
        a0 = w0 << sh;
        a1 = (w1 << sh) | (w0 >> rsh);
        a2 = (w2 << sh) | (w1 >> rsh);
        a3 = (w3 << sh) | (w2 >> rsh);
        a4 = (w4 << sh) | (w3 >> rsh);
        a5 = (w5 << sh) | (w4 >> rsh);
        a6 = (w6 << sh) | (w5 >> rsh);
        a7 = w6 >> rsh;
    }
}

/* Zero-stack-array exact single-rounding pure-real/pure-imag alpha*Q. */
inline uint2 z2m_u32x5_mul_alpha_rne_u2(
    int z_sign, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t m4,
    int64_t scale64,
    int32_t alpha_kind, int32_t alpha_sign, int32_t alpha_exp2, int32_t alpha_nlimbs,
    constant const uint16_t *alpha_limbs, bool negate_alpha)
{
    if ((m0 | m1 | m2 | m3 | m4) == 0u || alpha_kind == 0) {
        return uint2(0u, 0u);
    }
    int eff_alpha_sign = (alpha_sign ^ (negate_alpha ? 1 : 0)) & 1;
    if (alpha_kind == 1) {
        int res_sign = (z_sign ^ (negate_alpha ? 1 : 0)) & 1;
        return z2m_u32x5_to_f64_rne_u2(res_sign, m0, m1, m2, m3, m4, z2m_clamp_f64_scale(scale64));
    }
    int res_sign = (z_sign ^ eff_alpha_sign) & 1;
    int total_scale = z2m_clamp_f64_scale(scale64 + (int64_t)alpha_exp2);
    if (alpha_kind == 2) {
        return z2m_u32x5_to_f64_rne_u2(res_sign, m0, m1, m2, m3, m4, total_scale);
    }
    if (alpha_nlimbs <= 0) return uint2(0u, 0u);

    uint32_t w0, w1, w2, w3, w4, w5, w6;
    z2m_u32x5_mul_mant(m0, m1, m2, m3, m4, alpha_kind, alpha_nlimbs, alpha_limbs,
                       w0, w1, w2, w3, w4, w5, w6);
    return z2m_u32x7_to_f64_rne_u2(res_sign, w0, w1, w2, w3, w4, w5, w6, total_scale);
}

/* Zero-stack-array exact single-rounding complex alpha*Q when |alpha_re_exp2 - alpha_im_exp2| <= 32. */
inline uint2 z2m_u32x5_mul_add_close_alpha_rne_u2(
    int sign1, uint32_t m1_0, uint32_t m1_1, uint32_t m1_2, uint32_t m1_3, uint32_t m1_4,
    int sign2, uint32_t m2_0, uint32_t m2_1, uint32_t m2_2, uint32_t m2_3, uint32_t m2_4,
    int64_t scale64, constant const ozaki_mtl_z2m_epilogue_t &ep, bool negate_im_alpha)
{
    bool z1_zero = ((m1_0 | m1_1 | m1_2 | m1_3 | m1_4) == 0u);
    bool z2_zero = ((m2_0 | m2_1 | m2_2 | m2_3 | m2_4) == 0u);
    if (z1_zero) {
        return z2m_u32x5_mul_alpha_rne_u2(
            sign2, m2_0, m2_1, m2_2, m2_3, m2_4, scale64,
            ep.alpha_im_kind, ep.alpha_im_sign, ep.alpha_im_exp2, ep.alpha_im_nlimbs, ep.alpha_im_limbs, negate_im_alpha);
    }
    if (z2_zero) {
        return z2m_u32x5_mul_alpha_rne_u2(
            sign1, m1_0, m1_1, m1_2, m1_3, m1_4, scale64,
            ep.alpha_re_kind, ep.alpha_re_sign, ep.alpha_re_exp2, ep.alpha_re_nlimbs, ep.alpha_re_limbs, false);
    }

    uint32_t w0, w1, w2, w3, w4, w5, w6;
    uint32_t v0, v1, v2, v3, v4, v5, v6;
    z2m_u32x5_mul_mant(m1_0, m1_1, m1_2, m1_3, m1_4, ep.alpha_re_kind, ep.alpha_re_nlimbs, ep.alpha_re_limbs,
                       w0, w1, w2, w3, w4, w5, w6);
    z2m_u32x5_mul_mant(m2_0, m2_1, m2_2, m2_3, m2_4, ep.alpha_im_kind, ep.alpha_im_nlimbs, ep.alpha_im_limbs,
                       v0, v1, v2, v3, v4, v5, v6);

    int s1 = (sign1 ^ ep.alpha_re_sign) & 1;
    int s2 = (sign2 ^ ep.alpha_im_sign ^ (negate_im_alpha ? 1 : 0)) & 1;
    int64_t exp1 = (int64_t)ep.alpha_re_exp2;
    int64_t exp2 = (int64_t)ep.alpha_im_exp2;
    int64_t bottom = (exp1 < exp2) ? exp1 : exp2;
    uint sh1 = (uint)(exp1 - bottom);
    uint sh2 = (uint)(exp2 - bottom);

    uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
    uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
    z2m_shl_u32x7_to_8(w0, w1, w2, w3, w4, w5, w6, sh1, a0, a1, a2, a3, a4, a5, a6, a7);
    z2m_shl_u32x7_to_8(v0, v1, v2, v3, v4, v5, v6, sh2, b0, b1, b2, b3, b4, b5, b6, b7);

    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    int res_sign = s1;
    if (s1 == s2) {
        uint64_t c = (uint64_t)a0 + (uint64_t)b0; r0 = (uint32_t)c;
        c = (uint64_t)a1 + (uint64_t)b1 + (c >> 32); r1 = (uint32_t)c;
        c = (uint64_t)a2 + (uint64_t)b2 + (c >> 32); r2 = (uint32_t)c;
        c = (uint64_t)a3 + (uint64_t)b3 + (c >> 32); r3 = (uint32_t)c;
        c = (uint64_t)a4 + (uint64_t)b4 + (c >> 32); r4 = (uint32_t)c;
        c = (uint64_t)a5 + (uint64_t)b5 + (c >> 32); r5 = (uint32_t)c;
        c = (uint64_t)a6 + (uint64_t)b6 + (c >> 32); r6 = (uint32_t)c;
        r7 = a7 + b7 + (uint32_t)(c >> 32);
    } else {
        bool a_ge_b = (a7 != b7) ? (a7 > b7)
                    : ((a6 != b6) ? (a6 > b6)
                    : ((a5 != b5) ? (a5 > b5)
                    : ((a4 != b4) ? (a4 > b4)
                    : ((a3 != b3) ? (a3 > b3)
                    : ((a2 != b2) ? (a2 > b2)
                    : ((a1 != b1) ? (a1 > b1) : (a0 >= b0)))))));
        if (a_ge_b) {
            uint64_t d = (uint64_t)a0 - (uint64_t)b0; r0 = (uint32_t)d;
            d = (uint64_t)a1 - (uint64_t)b1 - (d >> 63); r1 = (uint32_t)d;
            d = (uint64_t)a2 - (uint64_t)b2 - (d >> 63); r2 = (uint32_t)d;
            d = (uint64_t)a3 - (uint64_t)b3 - (d >> 63); r3 = (uint32_t)d;
            d = (uint64_t)a4 - (uint64_t)b4 - (d >> 63); r4 = (uint32_t)d;
            d = (uint64_t)a5 - (uint64_t)b5 - (d >> 63); r5 = (uint32_t)d;
            d = (uint64_t)a6 - (uint64_t)b6 - (d >> 63); r6 = (uint32_t)d;
            r7 = a7 - b7 - (uint32_t)(d >> 63);
            res_sign = s1;
        } else {
            uint64_t d = (uint64_t)b0 - (uint64_t)a0; r0 = (uint32_t)d;
            d = (uint64_t)b1 - (uint64_t)a1 - (d >> 63); r1 = (uint32_t)d;
            d = (uint64_t)b2 - (uint64_t)a2 - (d >> 63); r2 = (uint32_t)d;
            d = (uint64_t)b3 - (uint64_t)a3 - (d >> 63); r3 = (uint32_t)d;
            d = (uint64_t)b4 - (uint64_t)a4 - (d >> 63); r4 = (uint32_t)d;
            d = (uint64_t)b5 - (uint64_t)a5 - (d >> 63); r5 = (uint32_t)d;
            d = (uint64_t)b6 - (uint64_t)a6 - (d >> 63); r6 = (uint32_t)d;
            r7 = b7 - a7 - (uint32_t)(d >> 63);
            res_sign = s2;
        }
    }
    return z2m_u32x8_to_f64_rne_u2(
        res_sign, r0, r1, r2, r3, r4, r5, r6, r7, z2m_clamp_f64_scale(scale64 + bottom));
}

#ifndef OZAKI_Z2M_CRT_LOW_S

/* Absorbed CRT constants for s=15 (7 limbs, 111.09 bits) */
constant constexpr uint kZ2mS15_Wre[15][7] = {
    {53825u, 59151u, 7602u, 58892u, 14219u, 34473u, 9413u},
    {42036u, 25640u, 5988u, 56674u, 17231u, 52537u, 22169u},
    {49103u, 11176u, 57725u, 9304u, 3372u, 21837u, 33378u},
    {61512u, 20282u, 57178u, 60692u, 13152u, 12142u, 26532u},
    {248u, 7508u, 53014u, 14644u, 30980u, 9268u, 4086u},
    {58808u, 7812u, 36870u, 19231u, 31240u, 4987u, 4252u},
    {42957u, 14348u, 55381u, 15963u, 35660u, 18538u, 16818u},
    {47235u, 55162u, 59709u, 42887u, 37743u, 57025u, 27574u},
    {29941u, 33133u, 58066u, 59022u, 35579u, 31343u, 32481u},
    {36376u, 56964u, 63979u, 27503u, 34417u, 18637u, 12449u},
    {30340u, 14179u, 11227u, 23828u, 3118u, 58569u, 4684u},
    {51661u, 8997u, 45627u, 57424u, 17231u, 53237u, 1273u},
    {49123u, 2103u, 55417u, 64065u, 62197u, 17017u, 30578u},
    {23394u, 15975u, 26374u, 52781u, 31507u, 35606u, 28818u},
    {45537u, 42046u, 390u, 63968u, 60535u, 62043u, 7256u},
};
constant constexpr uint kZ2mS15_Wim[15][7] = {
    {1202u, 22847u, 62158u, 55407u, 52047u, 37941u, 25778u},
    {16789u, 13570u, 14152u, 21813u, 16676u, 49763u, 16327u},
    {21362u, 41076u, 39993u, 59510u, 36485u, 34208u, 23471u},
    {31016u, 32173u, 58896u, 6010u, 3747u, 28665u, 1263u},
    {44228u, 38112u, 27482u, 31730u, 45278u, 20081u, 8853u},
    {54738u, 29803u, 18105u, 46476u, 48190u, 55743u, 10275u},
    {56779u, 48582u, 39479u, 40555u, 6872u, 26706u, 33817u},
    {32087u, 65383u, 59617u, 6938u, 21581u, 52133u, 34516u},
    {24587u, 45602u, 55022u, 39711u, 59257u, 5875u, 19166u},
    {29386u, 18418u, 28031u, 22047u, 22294u, 40455u, 444u},
    {54006u, 55800u, 60287u, 29786u, 8736u, 27891u, 3279u},
    {15169u, 2874u, 25731u, 26012u, 44583u, 56333u, 22673u},
    {35553u, 25230u, 25170u, 3855u, 41082u, 33885u, 29960u},
    {51898u, 45138u, 56069u, 56827u, 56377u, 58655u, 26256u},
    {42505u, 17685u, 11092u, 30505u, 24668u, 59433u, 32137u},
};
constant constexpr float kZ2mS15_Qre[15] = {
    0x1.142ebep-2f, 0x1.453808p-1f, 0x1.e9a454p-1f, 0x1.853672p-1f, 0x1.df881ep-4f, 0x1.f3014cp-4f,
    0x1.ed6e18p-2f, 0x1.948220p-1f, 0x1.dc7c4cp-1f, 0x1.6d3f98p-2f, 0x1.12e63ap-3f, 0x1.2afa64p-5f,
    0x1.c090fep-1f, 0x1.a6c096p-1f, 0x1.a9d260p-3f,
};
constant constexpr float kZ2mS15_Qim[15] = {
    0x1.7a285ep-1f, 0x1.df09e4p-2f, 0x1.58507ep-1f, 0x1.288b02p-5f, 0x1.03bf10p-2f, 0x1.2d7b74p-2f,
    0x1.f0153ap-1f, 0x1.fa57b0p-1f, 0x1.1927f4p-1f, 0x1.a16d40p-7f, 0x1.80dbecp-4f, 0x1.4c9cf6p-1f,
    0x1.b78122p-1f, 0x1.812ca0p-1f, 0x1.d77210p-1f,
};
constant constexpr int kZ2mS15_M[7] = {13041, 36824, 4999, 26787, 13401, 30016, 34902};
constant constexpr uint32_t kZ2mS15_M32[4] = {0x8fd832f1u, 0x68a31387u, 0x75403459u, 0x00008856u};
constant constexpr uint32_t kZ2mS15_H32[4] = {0xc7ec1978u, 0xb45189c3u, 0x3aa01a2cu, 0x0000442bu};

/* Absorbed CRT constants for s=16 (8 limbs, 117.69 bits) */
constant constexpr uint kZ2mS16_Wre[16][8] = {
    {668u, 5466u, 62598u, 25869u, 30563u, 36971u, 124u, 6u},
    {52760u, 40591u, 54900u, 37968u, 40930u, 19008u, 33474u, 19u},
    {7994u, 22390u, 61641u, 11659u, 37530u, 45842u, 58240u, 14u},
    {56216u, 17098u, 63927u, 40970u, 36689u, 54142u, 680u, 43u},
    {7662u, 28661u, 24224u, 24573u, 3853u, 34758u, 56577u, 45u},
    {39809u, 8366u, 23079u, 43985u, 44317u, 54989u, 30378u, 47u},
    {10586u, 31127u, 61588u, 16793u, 36807u, 57533u, 51482u, 49u},
    {59614u, 1476u, 49169u, 9865u, 54087u, 59523u, 18285u, 6u},
    {27293u, 64309u, 61440u, 16393u, 47348u, 52343u, 52323u, 21u},
    {61796u, 40102u, 58438u, 21268u, 64162u, 51151u, 38062u, 6u},
    {55098u, 37879u, 55681u, 23319u, 35805u, 63565u, 51642u, 11u},
    {11545u, 57672u, 40085u, 51189u, 46976u, 20215u, 26887u, 6u},
    {9007u, 50778u, 49875u, 57830u, 26406u, 49532u, 56191u, 6u},
    {33787u, 18439u, 34748u, 36939u, 56677u, 21086u, 18027u, 22u},
    {31172u, 20810u, 29846u, 48634u, 53018u, 42527u, 15043u, 10u},
    {24096u, 64262u, 28913u, 5218u, 35629u, 43014u, 2766u, 17u},
};
constant constexpr uint kZ2mS16_Wim[16][8] = {
    {50056u, 45273u, 4454u, 60118u, 54827u, 20416u, 9967u, 29u},
    {40554u, 65345u, 2527u, 29895u, 53776u, 46250u, 62534u, 19u},
    {20369u, 3615u, 49451u, 2564u, 40899u, 25699u, 22720u, 8u},
    {27706u, 38375u, 46730u, 34644u, 18457u, 22147u, 42450u, 26u},
    {1133u, 39940u, 50313u, 51265u, 22726u, 27069u, 32213u, 30u},
    {27663u, 49766u, 17563u, 1492u, 25801u, 52738u, 5255u, 7u},
    {50821u, 20424u, 30688u, 26560u, 33351u, 41188u, 29310u, 48u},
    {40825u, 5412u, 61909u, 5413u, 54106u, 1586u, 44319u, 35u},
    {62386u, 40590u, 38940u, 454u, 39810u, 40888u, 35490u, 12u},
    {52820u, 57706u, 41404u, 32992u, 60865u, 55951u, 24555u, 22u},
    {21635u, 7043u, 959u, 30617u, 9883u, 1350u, 37944u, 49u},
    {65016u, 62761u, 24105u, 22132u, 42950u, 47317u, 7613u, 21u},
    {35553u, 25230u, 25170u, 3855u, 41082u, 33885u, 29960u, 0u},
    {33892u, 17617u, 32821u, 7455u, 65042u, 51630u, 53134u, 39u},
    {55546u, 54509u, 16091u, 57292u, 38069u, 23913u, 1504u, 1u},
    {21448u, 29902u, 32288u, 28125u, 47397u, 64014u, 22608u, 38u},
};
constant constexpr float kZ2mS16_Qre[16] = {
    0x1.dbe242p-4f, 0x1.82bf2ep-2f, 0x1.27206cp-2f, 0x1.aa47d2p-1f, 0x1.c68e5cp-1f, 0x1.d66a8ep-1f,
    0x1.ed6e18p-1f, 0x1.f1db3ap-4f, 0x1.b017aep-2f, 0x1.04e448p-3f, 0x1.d35430p-3f, 0x1.fc4346p-4f,
    0x1.0fdbc0p-3f, 0x1.b98a92p-2f, 0x1.958b68p-3f, 0x1.51d07ep-2f,
};
constant constexpr float kZ2mS16_Qim[16] = {
    0x1.20edf2p-1f, 0x1.8b8956p-2f, 0x1.4ae64ap-3f, 0x1.081bcep-1f, 0x1.2e3472p-1f, 0x1.18b0bcp-3f,
    0x1.e02a72p-1f, 0x1.619756p-1f, 0x1.f133cap-3f, 0x1.bb8414p-2f, 0x1.eb61eep-1f, 0x1.a291c0p-2f,
    0x1.21fb78p-7f, 0x1.8a919ep-1f, 0x1.446f86p-6f, 0x1.7c0a8ep-1f,
};
constant constexpr int kZ2mS16_M[8] = {19793, 33003, 26205, 42442, 54752, 27987, 43202, 51};
constant constexpr uint32_t kZ2mS16_M32[4] = {0x80eb4d51u, 0xa5ca665du, 0x6d53d5e0u, 0x0033a8c2u};
constant constexpr uint32_t kZ2mS16_H32[4] = {0xc075a6a8u, 0x52e5332eu, 0x36a9eaf0u, 0x0019d461u};

/* Absorbed CRT constants for s=18 (9 limbs, 130.36 bits) */
constant constexpr uint kZ2mS18_Wre[18][9] = {
    {61758u, 31034u, 3923u, 32930u, 45080u, 63432u, 33419u, 2460u, 4u},
    {38782u, 1287u, 51431u, 9896u, 29727u, 55288u, 39668u, 20166u, 0u},
    {36367u, 9761u, 19475u, 54962u, 18353u, 1720u, 39464u, 58829u, 4u},
    {65175u, 12121u, 63271u, 63666u, 48777u, 6292u, 36475u, 46149u, 4u},
    {20411u, 37018u, 45364u, 3485u, 24147u, 32903u, 21529u, 50659u, 2u},
    {11252u, 6423u, 48128u, 33379u, 7954u, 51380u, 53800u, 6814u, 0u},
    {47547u, 59249u, 55766u, 21923u, 3267u, 47361u, 40958u, 55002u, 2u},
    {63192u, 15681u, 31287u, 56753u, 6428u, 19649u, 19964u, 38305u, 1u},
    {17503u, 45816u, 23536u, 14571u, 33799u, 62663u, 600u, 2366u, 1u},
    {13613u, 46682u, 19783u, 15192u, 3200u, 23481u, 57504u, 27857u, 3u},
    {62651u, 11342u, 52968u, 57659u, 23682u, 14639u, 55647u, 15767u, 0u},
    {9271u, 10350u, 27008u, 51245u, 55160u, 5725u, 30071u, 10409u, 1u},
    {23827u, 59527u, 59850u, 21186u, 14009u, 45115u, 41917u, 49916u, 3u},
    {30450u, 50344u, 25587u, 36410u, 1242u, 16655u, 19302u, 63789u, 1u},
    {51659u, 14090u, 41645u, 27586u, 22984u, 2236u, 57168u, 39329u, 3u},
    {53153u, 62823u, 46186u, 27269u, 59590u, 30109u, 19197u, 18124u, 4u},
    {36665u, 9786u, 17890u, 7581u, 40696u, 51687u, 3478u, 58911u, 1u},
    {28437u, 42868u, 42135u, 19392u, 41037u, 7141u, 46776u, 59769u, 0u},
};
constant constexpr uint kZ2mS18_Wim[18][9] = {
    {12227u, 56925u, 64791u, 43399u, 55226u, 17175u, 55465u, 51365u, 2u},
    {37208u, 13979u, 43468u, 4465u, 32521u, 38537u, 46836u, 22343u, 3u},
    {54002u, 15841u, 49904u, 32065u, 48816u, 14376u, 30444u, 29099u, 3u},
    {15217u, 42950u, 5673u, 19216u, 60646u, 14551u, 61139u, 41825u, 3u},
    {48402u, 53107u, 24516u, 53928u, 53046u, 62161u, 16138u, 29328u, 3u},
    {52569u, 29808u, 41731u, 29755u, 18252u, 41677u, 28701u, 43614u, 3u},
    {32498u, 64478u, 25305u, 14100u, 63023u, 4u, 17915u, 31302u, 0u},
    {59934u, 27225u, 28675u, 3571u, 185u, 63893u, 52313u, 40794u, 0u},
    {8721u, 8563u, 57370u, 10017u, 23815u, 59581u, 6165u, 11404u, 4u},
    {6199u, 50325u, 64899u, 40549u, 13793u, 38951u, 7945u, 26388u, 1u},
    {36335u, 56717u, 12582u, 2760u, 2160u, 465u, 28332u, 50960u, 4u},
    {40518u, 39283u, 933u, 21663u, 43095u, 17998u, 26343u, 14079u, 3u},
    {1071u, 19600u, 20822u, 10963u, 34527u, 1115u, 37898u, 2009u, 5u},
    {22475u, 26236u, 3282u, 17512u, 5598u, 37259u, 25169u, 29918u, 1u},
    {50074u, 30525u, 64866u, 30692u, 20648u, 36316u, 47524u, 63516u, 4u},
    {4429u, 40839u, 61482u, 62608u, 37594u, 34002u, 16075u, 14458u, 3u},
    {42859u, 44140u, 42805u, 43787u, 39190u, 9143u, 19577u, 917u, 2u},
    {20542u, 31042u, 15129u, 61214u, 64358u, 7690u, 25168u, 64367u, 0u},
};
constant constexpr float kZ2mS18_Qre[18] = {
    0x1.93a6c6p-1f, 0x1.ec3922p-5f, 0x1.e9a454p-1f, 0x1.d64c74p-1f, 0x1.153ab2p-1f, 0x1.4cab88p-6f,
    0x1.1bdadcp-1f, 0x1.3cd154p-2f, 0x1.9e55d4p-3f, 0x1.566b9ep-1f, 0x1.80dbecp-5f, 0x1.cf6a82p-3f,
    0x1.781220p-1f, 0x1.8a919ep-2f, 0x1.67ebbap-1f, 0x1.ab8be0p-1f, 0x1.7baf76p-2f, 0x1.6cb65cp-3f,
};
constant constexpr float kZ2mS18_Qim[18] = {
    0x1.164e9cp-1f, 0x1.4e0232p-1f, 0x1.58507ep-1f, 0x1.6bba80p-1f, 0x1.58a9d6p-1f, 0x1.6e74f4p-1f,
    0x1.7e02a8p-4f, 0x1.f1db3ap-4f, 0x1.a14b78p-1f, 0x1.187566p-2f, 0x1.dda338p-1f, 0x1.4166c6p-1f,
    0x1.f6f024p-1f, 0x1.233ab8p-2f, 0x1.f0cac6p-1f, 0x1.41fab8p-1f, 0x1.92b256p-2f, 0x1.88c462p-3f,
};
constant constexpr int kZ2mS18_M[9] = {13489, 54197, 60164, 38319, 64079, 40102, 61016, 7949, 5};
constant constexpr uint32_t kZ2mS18_M32[5] = {0xd3b534b1u, 0x95afeb04u, 0x9ca6fa4fu, 0x1f0dee58u, 0x00000005u};
constant constexpr uint32_t kZ2mS18_H32[5] = {0x69da9a58u, 0xcad7f582u, 0x4e537d27u, 0x8f86f72cu, 0x00000002u};

inline void z2m_crt_const_finish_raw_s15(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, float approx,
    thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2, thread uint32_t &m3,
    thread int &sign)
{
    int q = int(floor(approx + 0.5f));
    int d0 = int(p0) - q * kZ2mS15_M[0]; uint32_t a0 = uint32_t(d0) & 0xFFFFu; int c = d0 >> 16;
    int d1 = int(p1) + c - q * kZ2mS15_M[1]; uint32_t a1 = uint32_t(d1) & 0xFFFFu; c = d1 >> 16;
    int d2 = int(p2) + c - q * kZ2mS15_M[2]; uint32_t a2 = uint32_t(d2) & 0xFFFFu; c = d2 >> 16;
    int d3 = int(p3) + c - q * kZ2mS15_M[3]; uint32_t a3 = uint32_t(d3) & 0xFFFFu; c = d3 >> 16;
    int d4 = int(p4) + c - q * kZ2mS15_M[4]; uint32_t a4 = uint32_t(d4) & 0xFFFFu; c = d4 >> 16;
    int d5 = int(p5) + c - q * kZ2mS15_M[5]; uint32_t a5 = uint32_t(d5) & 0xFFFFu; c = d5 >> 16;
    int d6 = int(p6) + c - q * kZ2mS15_M[6]; uint32_t a6 = uint32_t(d6) & 0xFFFFu; c = d6 >> 16;

    m0 = a0 | (a1 << 16);
    m1 = a2 | (a3 << 16);
    m2 = a4 | (a5 << 16);
    m3 = a6;
    sign = c < 0;
    if (sign) {
        uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0;
        uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1;
        uint64_t n2 = (uint64_t)(~m2) + (n1 >> 32); m2 = (uint32_t)n2;
        m3 = ((~m3) + (uint32_t)(n2 >> 32)) & 0xFFFFu;
    }

    bool gt_half = (m3 != kZ2mS15_H32[3]) ? (m3 > kZ2mS15_H32[3])
                 : ((m2 != kZ2mS15_H32[2]) ? (m2 > kZ2mS15_H32[2])
                 : ((m1 != kZ2mS15_H32[1]) ? (m1 > kZ2mS15_H32[1]) : (m0 > kZ2mS15_H32[0])));
    if (gt_half) {
        uint64_t s0 = (uint64_t)kZ2mS15_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0;
        uint64_t s1 = (uint64_t)kZ2mS15_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1;
        uint64_t s2 = (uint64_t)kZ2mS15_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2;
        uint64_t s3 = (uint64_t)kZ2mS15_M32[3] - (uint64_t)m3 - (s2 >> 63); m3 = (uint32_t)s3;
        sign ^= 1;
    }
}

inline void z2m_crt_const_finish_raw_s16(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, float approx,
    thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2, thread uint32_t &m3,
    thread int &sign)
{
    int q = int(floor(approx + 0.5f));
    int d0 = int(p0) - q * kZ2mS16_M[0]; uint32_t a0 = uint32_t(d0) & 0xFFFFu; int c = d0 >> 16;
    int d1 = int(p1) + c - q * kZ2mS16_M[1]; uint32_t a1 = uint32_t(d1) & 0xFFFFu; c = d1 >> 16;
    int d2 = int(p2) + c - q * kZ2mS16_M[2]; uint32_t a2 = uint32_t(d2) & 0xFFFFu; c = d2 >> 16;
    int d3 = int(p3) + c - q * kZ2mS16_M[3]; uint32_t a3 = uint32_t(d3) & 0xFFFFu; c = d3 >> 16;
    int d4 = int(p4) + c - q * kZ2mS16_M[4]; uint32_t a4 = uint32_t(d4) & 0xFFFFu; c = d4 >> 16;
    int d5 = int(p5) + c - q * kZ2mS16_M[5]; uint32_t a5 = uint32_t(d5) & 0xFFFFu; c = d5 >> 16;
    int d6 = int(p6) + c - q * kZ2mS16_M[6]; uint32_t a6 = uint32_t(d6) & 0xFFFFu; c = d6 >> 16;
    int d7 = int(p7) + c - q * kZ2mS16_M[7]; uint32_t a7 = uint32_t(d7) & 0xFFFFu; c = d7 >> 16;

    m0 = a0 | (a1 << 16);
    m1 = a2 | (a3 << 16);
    m2 = a4 | (a5 << 16);
    m3 = a6 | (a7 << 16);
    sign = c < 0;
    if (sign) {
        uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0;
        uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1;
        uint64_t n2 = (uint64_t)(~m2) + (n1 >> 32); m2 = (uint32_t)n2;
        m3 = (~m3) + (uint32_t)(n2 >> 32);
    }

    bool gt_half = (m3 != kZ2mS16_H32[3]) ? (m3 > kZ2mS16_H32[3])
                 : ((m2 != kZ2mS16_H32[2]) ? (m2 > kZ2mS16_H32[2])
                 : ((m1 != kZ2mS16_H32[1]) ? (m1 > kZ2mS16_H32[1]) : (m0 > kZ2mS16_H32[0])));
    if (gt_half) {
        uint64_t s0 = (uint64_t)kZ2mS16_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0;
        uint64_t s1 = (uint64_t)kZ2mS16_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1;
        uint64_t s2 = (uint64_t)kZ2mS16_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2;
        uint64_t s3 = (uint64_t)kZ2mS16_M32[3] - (uint64_t)m3 - (s2 >> 63); m3 = (uint32_t)s3;
        sign ^= 1;
    }
}

inline void z2m_crt_const_finish_raw_s18(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, uint p8, float approx,
    thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2, thread uint32_t &m3,
    thread uint32_t &m4, thread int &sign)
{
    int q = int(floor(approx + 0.5f));
    int d0 = int(p0) - q * kZ2mS18_M[0]; uint32_t a0 = uint32_t(d0) & 0xFFFFu; int c = d0 >> 16;
    int d1 = int(p1) + c - q * kZ2mS18_M[1]; uint32_t a1 = uint32_t(d1) & 0xFFFFu; c = d1 >> 16;
    int d2 = int(p2) + c - q * kZ2mS18_M[2]; uint32_t a2 = uint32_t(d2) & 0xFFFFu; c = d2 >> 16;
    int d3 = int(p3) + c - q * kZ2mS18_M[3]; uint32_t a3 = uint32_t(d3) & 0xFFFFu; c = d3 >> 16;
    int d4 = int(p4) + c - q * kZ2mS18_M[4]; uint32_t a4 = uint32_t(d4) & 0xFFFFu; c = d4 >> 16;
    int d5 = int(p5) + c - q * kZ2mS18_M[5]; uint32_t a5 = uint32_t(d5) & 0xFFFFu; c = d5 >> 16;
    int d6 = int(p6) + c - q * kZ2mS18_M[6]; uint32_t a6 = uint32_t(d6) & 0xFFFFu; c = d6 >> 16;
    int d7 = int(p7) + c - q * kZ2mS18_M[7]; uint32_t a7 = uint32_t(d7) & 0xFFFFu; c = d7 >> 16;
    int d8 = int(p8) + c - q * kZ2mS18_M[8]; uint32_t a8 = uint32_t(d8) & 0xFFFFu; c = d8 >> 16;

    m0 = a0 | (a1 << 16);
    m1 = a2 | (a3 << 16);
    m2 = a4 | (a5 << 16);
    m3 = a6 | (a7 << 16);
    m4 = a8;
    sign = c < 0;
    if (sign) {
        uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0;
        uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1;
        uint64_t n2 = (uint64_t)(~m2) + (n1 >> 32); m2 = (uint32_t)n2;
        uint64_t n3 = (uint64_t)(~m3) + (n2 >> 32); m3 = (uint32_t)n3;
        m4 = ((~m4) + (uint32_t)(n3 >> 32)) & 0xFFFFu;
    }

    bool gt_half = (m4 != kZ2mS18_H32[4]) ? (m4 > kZ2mS18_H32[4])
                 : ((m3 != kZ2mS18_H32[3]) ? (m3 > kZ2mS18_H32[3])
                 : ((m2 != kZ2mS18_H32[2]) ? (m2 > kZ2mS18_H32[2])
                 : ((m1 != kZ2mS18_H32[1]) ? (m1 > kZ2mS18_H32[1]) : (m0 > kZ2mS18_H32[0]))));
    if (gt_half) {
        uint64_t s0 = (uint64_t)kZ2mS18_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0;
        uint64_t s1 = (uint64_t)kZ2mS18_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1;
        uint64_t s2 = (uint64_t)kZ2mS18_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2;
        uint64_t s3 = (uint64_t)kZ2mS18_M32[3] - (uint64_t)m3 - (s2 >> 63); m3 = (uint32_t)s3;
        m4 = kZ2mS18_M32[4] - m4 - (uint32_t)(s3 >> 63);
        sign ^= 1;
    }
}

inline uint2 z2m_crt_const_finish_s15(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, float approx, int scale)
{
    uint32_t m0, m1, m2, m3;
    int sign;
    z2m_crt_const_finish_raw_s15(p0, p1, p2, p3, p4, p5, p6, approx, m0, m1, m2, m3, sign);
    return z2m_u32x4_to_f64_rne_u2(sign, m0, m1, m2, m3, scale);
}

inline uint2 z2m_crt_const_finish_s16(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, float approx, int scale)
{
    uint32_t m0, m1, m2, m3;
    int sign;
    z2m_crt_const_finish_raw_s16(p0, p1, p2, p3, p4, p5, p6, p7, approx, m0, m1, m2, m3, sign);
    return z2m_u32x4_to_f64_rne_u2(sign, m0, m1, m2, m3, scale);
}

inline uint2 z2m_crt_const_finish_s18(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, uint p8, float approx, int scale)
{
    uint32_t m0, m1, m2, m3, m4;
    int sign;
    z2m_crt_const_finish_raw_s18(p0, p1, p2, p3, p4, p5, p6, p7, p8, approx, m0, m1, m2, m3, m4, sign);
    return z2m_u32x5_to_f64_rne_u2(sign, m0, m1, m2, m3, m4, scale);
}

/* Fast 2-column vectorized kernels for alpha=(1,0), beta=(0,0), RowMajor (c_col_stride==1), even N.
 * Uses uchar2 coalesced loads (64B/SIMDgroup, 128B/TG-row with TG=(64,4,1)) and zero soft-FP64. */

inline void crt_limb16_z2m_fast_vec2_s15_impl(
    device const uint8_t *C_rem, device const int32_t *mu_A, device const int32_t *nu_B,
    device uint4 *C_out, constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    uint2 gid)
{
    int col2 = (int)gid.x;
    int row  = (int)gid.y;
    int n2   = p.N >> 1;
    if (row >= p.M || col2 >= n2) return;

    device const uchar2 *C_rem2 = reinterpret_cast<device const uchar2 *>(C_rem);
    device const int2   *nu_B2  = reinterpret_cast<device const int2 *>(nu_B);
    size_t ps2  = (size_t)p.M * (size_t)n2;
    size_t idx2 = (size_t)row * (size_t)n2 + (size_t)col2;

    uint2 pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u, pre4 = 0u, pre5 = 0u, pre6 = 0u;
    uint2 pim0 = 0u, pim1 = 0u, pim2 = 0u, pim3 = 0u, pim4 = 0u, pim5 = 0u, pim6 = 0u;
    float2 apre = float2(0.0f), apim = float2(0.0f);

    #pragma unroll
    for (int t = 0; t < 15; ++t) {
        uint2 cp  = uint2(C_rem2[(size_t)(2 * t)     * ps2 + idx2]);
        uint2 cm  = uint2(C_rem2[(size_t)(2 * t + 1) * ps2 + idx2]);
        uint2 spm = cp + cm;
        uint2 dpm = cp + (uint)kZ2mEncMi18[t] - cm;
        pre0 += spm * kZ2mS15_Wre[t][0]; pim0 += dpm * kZ2mS15_Wim[t][0];
        pre1 += spm * kZ2mS15_Wre[t][1]; pim1 += dpm * kZ2mS15_Wim[t][1];
        pre2 += spm * kZ2mS15_Wre[t][2]; pim2 += dpm * kZ2mS15_Wim[t][2];
        pre3 += spm * kZ2mS15_Wre[t][3]; pim3 += dpm * kZ2mS15_Wim[t][3];
        pre4 += spm * kZ2mS15_Wre[t][4]; pim4 += dpm * kZ2mS15_Wim[t][4];
        pre5 += spm * kZ2mS15_Wre[t][5]; pim5 += dpm * kZ2mS15_Wim[t][5];
        pre6 += spm * kZ2mS15_Wre[t][6]; pim6 += dpm * kZ2mS15_Wim[t][6];
        apre = fma(float2(spm), kZ2mS15_Qre[t], apre);
        apim = fma(float2(dpm), kZ2mS15_Qim[t], apim);
    }

    int mu = mu_A[row];
    int2 nu2 = nu_B2[col2];
    int sc0 = z2m_clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.x));
    int sc1 = z2m_clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.y));
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)(col2 << 1);

    uint2 r0_re = z2m_crt_const_finish_s15(pre0.x, pre1.x, pre2.x, pre3.x, pre4.x, pre5.x, pre6.x, apre.x, sc0);
    uint2 r0_im = z2m_crt_const_finish_s15(pim0.x, pim1.x, pim2.x, pim3.x, pim4.x, pim5.x, pim6.x, apim.x, sc0);
    C_out[c_base] = uint4(r0_re.x, r0_re.y, r0_im.x, r0_im.y);

    uint2 r1_re = z2m_crt_const_finish_s15(pre0.y, pre1.y, pre2.y, pre3.y, pre4.y, pre5.y, pre6.y, apre.y, sc1);
    uint2 r1_im = z2m_crt_const_finish_s15(pim0.y, pim1.y, pim2.y, pim3.y, pim4.y, pim5.y, pim6.y, apim.y, sc1);
    C_out[c_base + 1u] = uint4(r1_re.x, r1_re.y, r1_im.x, r1_im.y);
}

inline void crt_limb16_z2m_fast_vec2_s16_impl(
    device const uint8_t *C_rem, device const int32_t *mu_A, device const int32_t *nu_B,
    device uint4 *C_out, constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    uint2 gid)
{
    int col2 = (int)gid.x;
    int row  = (int)gid.y;
    int n2   = p.N >> 1;
    if (row >= p.M || col2 >= n2) return;

    device const uchar2 *C_rem2 = reinterpret_cast<device const uchar2 *>(C_rem);
    device const int2   *nu_B2  = reinterpret_cast<device const int2 *>(nu_B);
    size_t ps2  = (size_t)p.M * (size_t)n2;
    size_t idx2 = (size_t)row * (size_t)n2 + (size_t)col2;

    uint2 pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u, pre4 = 0u, pre5 = 0u, pre6 = 0u, pre7 = 0u;
    uint2 pim0 = 0u, pim1 = 0u, pim2 = 0u, pim3 = 0u, pim4 = 0u, pim5 = 0u, pim6 = 0u, pim7 = 0u;
    float2 apre = float2(0.0f), apim = float2(0.0f);

    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        uint2 cp  = uint2(C_rem2[(size_t)(2 * t)     * ps2 + idx2]);
        uint2 cm  = uint2(C_rem2[(size_t)(2 * t + 1) * ps2 + idx2]);
        uint2 spm = cp + cm;
        uint2 dpm = cp + (uint)kZ2mEncMi18[t] - cm;
        pre0 += spm * kZ2mS16_Wre[t][0]; pim0 += dpm * kZ2mS16_Wim[t][0];
        pre1 += spm * kZ2mS16_Wre[t][1]; pim1 += dpm * kZ2mS16_Wim[t][1];
        pre2 += spm * kZ2mS16_Wre[t][2]; pim2 += dpm * kZ2mS16_Wim[t][2];
        pre3 += spm * kZ2mS16_Wre[t][3]; pim3 += dpm * kZ2mS16_Wim[t][3];
        pre4 += spm * kZ2mS16_Wre[t][4]; pim4 += dpm * kZ2mS16_Wim[t][4];
        pre5 += spm * kZ2mS16_Wre[t][5]; pim5 += dpm * kZ2mS16_Wim[t][5];
        pre6 += spm * kZ2mS16_Wre[t][6]; pim6 += dpm * kZ2mS16_Wim[t][6];
        pre7 += spm * kZ2mS16_Wre[t][7]; pim7 += dpm * kZ2mS16_Wim[t][7];
        apre = fma(float2(spm), kZ2mS16_Qre[t], apre);
        apim = fma(float2(dpm), kZ2mS16_Qim[t], apim);
    }

    int mu = mu_A[row];
    int2 nu2 = nu_B2[col2];
    int sc0 = z2m_clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.x));
    int sc1 = z2m_clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.y));
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)(col2 << 1);

    uint2 r0_re = z2m_crt_const_finish_s16(pre0.x, pre1.x, pre2.x, pre3.x, pre4.x, pre5.x, pre6.x, pre7.x, apre.x, sc0);
    uint2 r0_im = z2m_crt_const_finish_s16(pim0.x, pim1.x, pim2.x, pim3.x, pim4.x, pim5.x, pim6.x, pim7.x, apim.x, sc0);
    C_out[c_base] = uint4(r0_re.x, r0_re.y, r0_im.x, r0_im.y);

    uint2 r1_re = z2m_crt_const_finish_s16(pre0.y, pre1.y, pre2.y, pre3.y, pre4.y, pre5.y, pre6.y, pre7.y, apre.y, sc1);
    uint2 r1_im = z2m_crt_const_finish_s16(pim0.y, pim1.y, pim2.y, pim3.y, pim4.y, pim5.y, pim6.y, pim7.y, apim.y, sc1);
    C_out[c_base + 1u] = uint4(r1_re.x, r1_re.y, r1_im.x, r1_im.y);
}

inline void crt_limb16_z2m_fast_vec2_s18_impl(
    device const uint8_t *C_rem, device const int32_t *mu_A, device const int32_t *nu_B,
    device uint4 *C_out, constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    uint2 gid)
{
    int col2 = (int)gid.x;
    int row  = (int)gid.y;
    int n2   = p.N >> 1;
    if (row >= p.M || col2 >= n2) return;

    device const uchar2 *C_rem2 = reinterpret_cast<device const uchar2 *>(C_rem);
    device const int2   *nu_B2  = reinterpret_cast<device const int2 *>(nu_B);
    size_t ps2  = (size_t)p.M * (size_t)n2;
    size_t idx2 = (size_t)row * (size_t)n2 + (size_t)col2;

    uint2 pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u, pre4 = 0u, pre5 = 0u, pre6 = 0u, pre7 = 0u, pre8 = 0u;
    uint2 pim0 = 0u, pim1 = 0u, pim2 = 0u, pim3 = 0u, pim4 = 0u, pim5 = 0u, pim6 = 0u, pim7 = 0u, pim8 = 0u;
    float2 apre = float2(0.0f), apim = float2(0.0f);

    #pragma unroll
    for (int t = 0; t < 18; ++t) {
        uint2 cp  = uint2(C_rem2[(size_t)(2 * t)     * ps2 + idx2]);
        uint2 cm  = uint2(C_rem2[(size_t)(2 * t + 1) * ps2 + idx2]);
        uint2 spm = cp + cm;
        uint2 dpm = cp + (uint)kZ2mEncMi18[t] - cm;
        pre0 += spm * kZ2mS18_Wre[t][0]; pim0 += dpm * kZ2mS18_Wim[t][0];
        pre1 += spm * kZ2mS18_Wre[t][1]; pim1 += dpm * kZ2mS18_Wim[t][1];
        pre2 += spm * kZ2mS18_Wre[t][2]; pim2 += dpm * kZ2mS18_Wim[t][2];
        pre3 += spm * kZ2mS18_Wre[t][3]; pim3 += dpm * kZ2mS18_Wim[t][3];
        pre4 += spm * kZ2mS18_Wre[t][4]; pim4 += dpm * kZ2mS18_Wim[t][4];
        pre5 += spm * kZ2mS18_Wre[t][5]; pim5 += dpm * kZ2mS18_Wim[t][5];
        pre6 += spm * kZ2mS18_Wre[t][6]; pim6 += dpm * kZ2mS18_Wim[t][6];
        pre7 += spm * kZ2mS18_Wre[t][7]; pim7 += dpm * kZ2mS18_Wim[t][7];
        pre8 += spm * kZ2mS18_Wre[t][8]; pim8 += dpm * kZ2mS18_Wim[t][8];
        apre = fma(float2(spm), kZ2mS18_Qre[t], apre);
        apim = fma(float2(dpm), kZ2mS18_Qim[t], apim);
    }

    int mu = mu_A[row];
    int2 nu2 = nu_B2[col2];
    int sc0 = z2m_clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.x));
    int sc1 = z2m_clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.y));
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)(col2 << 1);

    uint2 r0_re = z2m_crt_const_finish_s18(pre0.x, pre1.x, pre2.x, pre3.x, pre4.x, pre5.x, pre6.x, pre7.x, pre8.x, apre.x, sc0);
    uint2 r0_im = z2m_crt_const_finish_s18(pim0.x, pim1.x, pim2.x, pim3.x, pim4.x, pim5.x, pim6.x, pim7.x, pim8.x, apim.x, sc0);
    C_out[c_base] = uint4(r0_re.x, r0_re.y, r0_im.x, r0_im.y);

    uint2 r1_re = z2m_crt_const_finish_s18(pre0.y, pre1.y, pre2.y, pre3.y, pre4.y, pre5.y, pre6.y, pre7.y, pre8.y, apre.y, sc1);
    uint2 r1_im = z2m_crt_const_finish_s18(pim0.y, pim1.y, pim2.y, pim3.y, pim4.y, pim5.y, pim6.y, pim7.y, pim8.y, apim.y, sc1);
    C_out[c_base + 1u] = uint4(r1_re.x, r1_re.y, r1_im.x, r1_im.y);
}

kernel void crt_limb16_z2m_fast_vec2_s15_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{ crt_limb16_z2m_fast_vec2_s15_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid); }

kernel void crt_limb16_z2m_fast_vec2_s15_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    device const uint32_t *status_flag [[buffer(6)]], uint2 gid [[thread_position_in_grid]])
{ if (status_flag[0] != 0u) return; crt_limb16_z2m_fast_vec2_s15_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid); }

kernel void crt_limb16_z2m_fast_vec2_s16_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{ crt_limb16_z2m_fast_vec2_s16_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid); }

kernel void crt_limb16_z2m_fast_vec2_s16_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    device const uint32_t *status_flag [[buffer(6)]], uint2 gid [[thread_position_in_grid]])
{ if (status_flag[0] != 0u) return; crt_limb16_z2m_fast_vec2_s16_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid); }

kernel void crt_limb16_z2m_fast_vec2_s18_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{ crt_limb16_z2m_fast_vec2_s18_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid); }

kernel void crt_limb16_z2m_fast_vec2_s18_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    device const uint32_t *status_flag [[buffer(6)]], uint2 gid [[thread_position_in_grid]])
{ if (status_flag[0] != 0u) return; crt_limb16_z2m_fast_vec2_s18_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid); }

#endif /* !OZAKI_Z2M_CRT_LOW_S */

/* Shared specialized epilogue tail (general alpha/beta/strides) taking scalar-register (m0..m4, sign). */
inline void z2m_apply_epilogue_u32x5_write(
    int sign_r, uint32_t mr0, uint32_t mr1, uint32_t mr2, uint32_t mr3, uint32_t mr4,
    int sign_i, uint32_t mi0, uint32_t mi1, uint32_t mi2, uint32_t mi3, uint32_t mi4,
    int64_t scale64, int row, int col,
    device uint4 *C_out, constant ozaki_mtl_z2m_epilogue_t &ep)
{
    bool has_ar = (ep.alpha_re_kind != 0);
    bool has_ai = (ep.alpha_im_kind != 0);
    uint2 p_re, p_im;
    if (!has_ar && !has_ai) {
        p_re = uint2(0u, 0u);
        p_im = uint2(0u, 0u);
    } else if (has_ar && !has_ai) {
        p_re = z2m_u32x5_mul_alpha_rne_u2(
            sign_r, mr0, mr1, mr2, mr3, mr4, scale64,
            ep.alpha_re_kind, ep.alpha_re_sign, ep.alpha_re_exp2, ep.alpha_re_nlimbs, ep.alpha_re_limbs, false);
        p_im = z2m_u32x5_mul_alpha_rne_u2(
            sign_i, mi0, mi1, mi2, mi3, mi4, scale64,
            ep.alpha_re_kind, ep.alpha_re_sign, ep.alpha_re_exp2, ep.alpha_re_nlimbs, ep.alpha_re_limbs, false);
    } else if (!has_ar && has_ai) {
        p_re = z2m_u32x5_mul_alpha_rne_u2(
            sign_i, mi0, mi1, mi2, mi3, mi4, scale64,
            ep.alpha_im_kind, ep.alpha_im_sign, ep.alpha_im_exp2, ep.alpha_im_nlimbs, ep.alpha_im_limbs, true);
        p_im = z2m_u32x5_mul_alpha_rne_u2(
            sign_r, mr0, mr1, mr2, mr3, mr4, scale64,
            ep.alpha_im_kind, ep.alpha_im_sign, ep.alpha_im_exp2, ep.alpha_im_nlimbs, ep.alpha_im_limbs, false);
    } else {
        p_re = z2m_u32x5_mul_add_close_alpha_rne_u2(
            sign_r, mr0, mr1, mr2, mr3, mr4, sign_i, mi0, mi1, mi2, mi3, mi4, scale64, ep, true);
        p_im = z2m_u32x5_mul_add_close_alpha_rne_u2(
            sign_i, mi0, mi1, mi2, mi3, mi4, sign_r, mr0, mr1, mr2, mr3, mr4, scale64, ep, false);
    }

    size_t c_idx = (size_t)row * (size_t)ep.c_row_stride + (size_t)col * (size_t)ep.c_col_stride;
    if (ep.beta_kind == 0) {
        C_out[c_idx] = uint4(p_re.x, p_re.y, p_im.x, p_im.y);
        return;
    }

    uint4 c0 = C_out[c_idx];
    uint2 c0_re = c0.xy;
    uint2 c0_im = c0.zw;
    uint2 out_re, out_im;

    if (ep.beta_kind == 1) {
        out_re = z2m_soft_f64_add_u2(p_re, c0_re);
        out_im = z2m_soft_f64_add_u2(p_im, c0_im);
    } else if (ep.beta_kind == 2) {
        out_re = z2m_soft_f64_add_u2(p_re, uint2(c0_re.x, c0_re.y ^ 0x80000000u));
        out_im = z2m_soft_f64_add_u2(p_im, uint2(c0_im.x, c0_im.y ^ 0x80000000u));
    } else if (ep.beta_kind == 3) {
        uint2 br = uint2(ep.beta_re_lo, ep.beta_re_hi);
        out_re = z2m_soft_f64_add_u2(p_re, z2m_soft_f64_mul_u2(br, c0_re));
        out_im = z2m_soft_f64_add_u2(p_im, z2m_soft_f64_mul_u2(br, c0_im));
    } else {
        uint2 br = uint2(ep.beta_re_lo, ep.beta_re_hi);
        uint2 bi = uint2(ep.beta_im_lo, ep.beta_im_hi);
        uint2 bi_c0i = z2m_soft_f64_mul_u2(bi, c0_im);
        uint2 d_re = z2m_soft_f64_add_u2(
            z2m_soft_f64_mul_u2(br, c0_re),
            uint2(bi_c0i.x, bi_c0i.y ^ 0x80000000u));
        uint2 d_im = z2m_soft_f64_add_u2(
            z2m_soft_f64_mul_u2(br, c0_im),
            z2m_soft_f64_mul_u2(bi, c0_re));
        out_re = z2m_soft_f64_add_u2(p_re, d_re);
        out_im = z2m_soft_f64_add_u2(p_im, d_im);
    }
    C_out[c_idx] = uint4(out_re.x, out_re.y, out_im.x, out_im.y);
}

#ifndef OZAKI_Z2M_CRT_LOW_S

inline void crt_limb16_z2m_epilogue_s15_impl(
    device const uint8_t *C_rem, device const int32_t *mu_A, device const int32_t *nu_B,
    device uint4 *C_out, constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    uint2 gid)
{
    int col = (int)gid.x, row = (int)gid.y;
    if (row >= p.M || col >= p.N) return;
    size_t ps = (size_t)p.M * (size_t)p.N;
    size_t idx = (size_t)row * (size_t)p.N + (size_t)col;
    uint pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u, pre4 = 0u, pre5 = 0u, pre6 = 0u;
    uint pim0 = 0u, pim1 = 0u, pim2 = 0u, pim3 = 0u, pim4 = 0u, pim5 = 0u, pim6 = 0u;
    float apre = 0.0f, apim = 0.0f;
    #pragma unroll
    for (int t = 0; t < 15; ++t) {
        uint cp = (uint)C_rem[(size_t)(2 * t) * ps + idx];
        uint cm = (uint)C_rem[(size_t)(2 * t + 1) * ps + idx];
        uint spm = cp + cm;
        uint dpm = cp + (uint)kZ2mEncMi18[t] - cm;
        pre0 += spm * kZ2mS15_Wre[t][0]; pim0 += dpm * kZ2mS15_Wim[t][0];
        pre1 += spm * kZ2mS15_Wre[t][1]; pim1 += dpm * kZ2mS15_Wim[t][1];
        pre2 += spm * kZ2mS15_Wre[t][2]; pim2 += dpm * kZ2mS15_Wim[t][2];
        pre3 += spm * kZ2mS15_Wre[t][3]; pim3 += dpm * kZ2mS15_Wim[t][3];
        pre4 += spm * kZ2mS15_Wre[t][4]; pim4 += dpm * kZ2mS15_Wim[t][4];
        pre5 += spm * kZ2mS15_Wre[t][5]; pim5 += dpm * kZ2mS15_Wim[t][5];
        pre6 += spm * kZ2mS15_Wre[t][6]; pim6 += dpm * kZ2mS15_Wim[t][6];
        apre = fma(float(spm), kZ2mS15_Qre[t], apre);
        apim = fma(float(dpm), kZ2mS15_Qim[t], apim);
    }
    uint32_t mr0, mr1, mr2, mr3, mi0, mi1, mi2, mi3;
    int sign_r = 0, sign_i = 0;
    z2m_crt_const_finish_raw_s15(pre0, pre1, pre2, pre3, pre4, pre5, pre6, apre, mr0, mr1, mr2, mr3, sign_r);
    z2m_crt_const_finish_raw_s15(pim0, pim1, pim2, pim3, pim4, pim5, pim6, apim, mi0, mi1, mi2, mi3, sign_i);
    int64_t scale64 = -((int64_t)mu_A[row] + (int64_t)nu_B[col]);
    z2m_apply_epilogue_u32x5_write(sign_r, mr0, mr1, mr2, mr3, 0u, sign_i, mi0, mi1, mi2, mi3, 0u, scale64, row, col, C_out, ep);
}

inline void crt_limb16_z2m_epilogue_s16_impl(
    device const uint8_t *C_rem, device const int32_t *mu_A, device const int32_t *nu_B,
    device uint4 *C_out, constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    uint2 gid)
{
    int col = (int)gid.x, row = (int)gid.y;
    if (row >= p.M || col >= p.N) return;
    size_t ps = (size_t)p.M * (size_t)p.N;
    size_t idx = (size_t)row * (size_t)p.N + (size_t)col;
    uint pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u, pre4 = 0u, pre5 = 0u, pre6 = 0u, pre7 = 0u;
    uint pim0 = 0u, pim1 = 0u, pim2 = 0u, pim3 = 0u, pim4 = 0u, pim5 = 0u, pim6 = 0u, pim7 = 0u;
    float apre = 0.0f, apim = 0.0f;
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        uint cp = (uint)C_rem[(size_t)(2 * t) * ps + idx];
        uint cm = (uint)C_rem[(size_t)(2 * t + 1) * ps + idx];
        uint spm = cp + cm;
        uint dpm = cp + (uint)kZ2mEncMi18[t] - cm;
        pre0 += spm * kZ2mS16_Wre[t][0]; pim0 += dpm * kZ2mS16_Wim[t][0];
        pre1 += spm * kZ2mS16_Wre[t][1]; pim1 += dpm * kZ2mS16_Wim[t][1];
        pre2 += spm * kZ2mS16_Wre[t][2]; pim2 += dpm * kZ2mS16_Wim[t][2];
        pre3 += spm * kZ2mS16_Wre[t][3]; pim3 += dpm * kZ2mS16_Wim[t][3];
        pre4 += spm * kZ2mS16_Wre[t][4]; pim4 += dpm * kZ2mS16_Wim[t][4];
        pre5 += spm * kZ2mS16_Wre[t][5]; pim5 += dpm * kZ2mS16_Wim[t][5];
        pre6 += spm * kZ2mS16_Wre[t][6]; pim6 += dpm * kZ2mS16_Wim[t][6];
        pre7 += spm * kZ2mS16_Wre[t][7]; pim7 += dpm * kZ2mS16_Wim[t][7];
        apre = fma(float(spm), kZ2mS16_Qre[t], apre);
        apim = fma(float(dpm), kZ2mS16_Qim[t], apim);
    }
    uint32_t mr0, mr1, mr2, mr3, mi0, mi1, mi2, mi3;
    int sign_r = 0, sign_i = 0;
    z2m_crt_const_finish_raw_s16(pre0, pre1, pre2, pre3, pre4, pre5, pre6, pre7, apre, mr0, mr1, mr2, mr3, sign_r);
    z2m_crt_const_finish_raw_s16(pim0, pim1, pim2, pim3, pim4, pim5, pim6, pim7, apim, mi0, mi1, mi2, mi3, sign_i);
    int64_t scale64 = -((int64_t)mu_A[row] + (int64_t)nu_B[col]);
    z2m_apply_epilogue_u32x5_write(sign_r, mr0, mr1, mr2, mr3, 0u, sign_i, mi0, mi1, mi2, mi3, 0u, scale64, row, col, C_out, ep);
}

inline void crt_limb16_z2m_epilogue_s18_impl(
    device const uint8_t *C_rem, device const int32_t *mu_A, device const int32_t *nu_B,
    device uint4 *C_out, constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    uint2 gid)
{
    int col = (int)gid.x, row = (int)gid.y;
    if (row >= p.M || col >= p.N) return;
    size_t ps = (size_t)p.M * (size_t)p.N;
    size_t idx = (size_t)row * (size_t)p.N + (size_t)col;
    uint pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u, pre4 = 0u, pre5 = 0u, pre6 = 0u, pre7 = 0u, pre8 = 0u;
    uint pim0 = 0u, pim1 = 0u, pim2 = 0u, pim3 = 0u, pim4 = 0u, pim5 = 0u, pim6 = 0u, pim7 = 0u, pim8 = 0u;
    float apre = 0.0f, apim = 0.0f;
    #pragma unroll
    for (int t = 0; t < 18; ++t) {
        uint cp = (uint)C_rem[(size_t)(2 * t) * ps + idx];
        uint cm = (uint)C_rem[(size_t)(2 * t + 1) * ps + idx];
        uint spm = cp + cm;
        uint dpm = cp + (uint)kZ2mEncMi18[t] - cm;
        pre0 += spm * kZ2mS18_Wre[t][0]; pim0 += dpm * kZ2mS18_Wim[t][0];
        pre1 += spm * kZ2mS18_Wre[t][1]; pim1 += dpm * kZ2mS18_Wim[t][1];
        pre2 += spm * kZ2mS18_Wre[t][2]; pim2 += dpm * kZ2mS18_Wim[t][2];
        pre3 += spm * kZ2mS18_Wre[t][3]; pim3 += dpm * kZ2mS18_Wim[t][3];
        pre4 += spm * kZ2mS18_Wre[t][4]; pim4 += dpm * kZ2mS18_Wim[t][4];
        pre5 += spm * kZ2mS18_Wre[t][5]; pim5 += dpm * kZ2mS18_Wim[t][5];
        pre6 += spm * kZ2mS18_Wre[t][6]; pim6 += dpm * kZ2mS18_Wim[t][6];
        pre7 += spm * kZ2mS18_Wre[t][7]; pim7 += dpm * kZ2mS18_Wim[t][7];
        pre8 += spm * kZ2mS18_Wre[t][8]; pim8 += dpm * kZ2mS18_Wim[t][8];
        apre = fma(float(spm), kZ2mS18_Qre[t], apre);
        apim = fma(float(dpm), kZ2mS18_Qim[t], apim);
    }
    uint32_t mr0, mr1, mr2, mr3, mr4, mi0, mi1, mi2, mi3, mi4;
    int sign_r = 0, sign_i = 0;
    z2m_crt_const_finish_raw_s18(pre0, pre1, pre2, pre3, pre4, pre5, pre6, pre7, pre8, apre, mr0, mr1, mr2, mr3, mr4, sign_r);
    z2m_crt_const_finish_raw_s18(pim0, pim1, pim2, pim3, pim4, pim5, pim6, pim7, pim8, apim, mi0, mi1, mi2, mi3, mi4, sign_i);
    int64_t scale64 = -((int64_t)mu_A[row] + (int64_t)nu_B[col]);
    z2m_apply_epilogue_u32x5_write(sign_r, mr0, mr1, mr2, mr3, mr4, sign_i, mi0, mi1, mi2, mi3, mi4, scale64, row, col, C_out, ep);
}

kernel void crt_limb16_z2m_epilogue_s15_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{ crt_limb16_z2m_epilogue_s15_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid); }

kernel void crt_limb16_z2m_epilogue_s15_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    device const uint32_t *status_flag [[buffer(6)]], uint2 gid [[thread_position_in_grid]])
{ if (status_flag[0] != 0u) return; crt_limb16_z2m_epilogue_s15_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid); }

kernel void crt_limb16_z2m_epilogue_s16_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{ crt_limb16_z2m_epilogue_s16_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid); }

kernel void crt_limb16_z2m_epilogue_s16_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    device const uint32_t *status_flag [[buffer(6)]], uint2 gid [[thread_position_in_grid]])
{ if (status_flag[0] != 0u) return; crt_limb16_z2m_epilogue_s16_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid); }

kernel void crt_limb16_z2m_epilogue_s18_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{ crt_limb16_z2m_epilogue_s18_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid); }

kernel void crt_limb16_z2m_epilogue_s18_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    device const uint32_t *status_flag [[buffer(6)]], uint2 gid [[thread_position_in_grid]])
{ if (status_flag[0] != 0u) return; crt_limb16_z2m_epilogue_s18_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid); }

/* ============================================================================
 * Kernel 4: GPU 4M Complex Deinterleave (Direct + Tiled Transpose) & Epilogue
 * ============================================================================ */

kernel void z4m_deinterleave_direct_u2(
    device const uint4 *src [[buffer(0)]],
    device uint2 *out_re [[buffer(1)]],
    device uint2 *out_im [[buffer(2)]],
    device atomic_uint *status_flag [[buffer(3)]],
    constant ozaki_mtl_z4m_deint_params_t &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    uint c = gid.x;
    uint r = gid.y;
    bool valid = (r < p.out_rows && c < p.out_cols);
    bool nonfin = false;
    uint nz = 0u;
    if (valid) {
        uint4 z = src[(size_t)r * (size_t)p.in_row_stride + (size_t)c * (size_t)p.in_col_stride];
        nonfin = ((z.y & 0x7FF00000u) == 0x7FF00000u) || ((z.w & 0x7FF00000u) == 0x7FF00000u);
        if ((z.x | (z.y & 0x7FFFFFFFu)) != 0u) nz |= p.nz_re_bit;
        if ((z.z | (z.w & 0x7FFFFFFFu)) != 0u) nz |= p.nz_im_bit;
        uint conj_mask = (p.conj_flag != 0u) ? 0x80000000u : 0u;
        size_t dst = (size_t)r * (size_t)p.out_cols + (size_t)c;
        out_re[dst] = z.xy;
        out_im[dst] = uint2(z.z, z.w ^ conj_mask);
    }
    bool any_nf = simd_any(nonfin);
    uint any_nz = simd_or(nz);
    if (simd_lane == 0u) {
        if (any_nf) atomic_fetch_or_explicit(status_flag, OZ_ZFLAG_NONFINITE, memory_order_relaxed);
        if (any_nz != 0u) atomic_fetch_or_explicit(status_flag + 1, any_nz, memory_order_relaxed);
    }
}

kernel void z4m_deinterleave_trans_u2(
    device const uint4 *src [[buffer(0)]],
    device uint2 *out_re [[buffer(1)]],
    device uint2 *out_im [[buffer(2)]],
    device atomic_uint *status_flag [[buffer(3)]],
    constant ozaki_mtl_z4m_deint_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    uint gx = (p.out_cols + 15u) >> 4;
    uint gy = (p.out_rows + 15u) >> 4;
    uint linear = tgid.y * gx + tgid.x;
    uint group_w = 4u;
    uint tiles_per_band = group_w * gy;
    uint band = linear / tiles_per_band;
    uint rem = linear - band * tiles_per_band;
    uint bx0 = band * group_w;
    uint bw = min(group_w, gx - bx0);
    uint ty = rem / bw;
    uint tx = bx0 + (rem - ty * bw);

    threadgroup uint4 tile[16][17];
    uint load_r = ty * 16u + tid.x;
    uint load_c = tx * 16u + tid.y;
    bool valid_load = (load_r < p.out_rows && load_c < p.out_cols);
    bool nonfin = false;
    uint nz = 0u;
    uint4 z = uint4(0u);
    if (valid_load) {
        z = src[(size_t)load_r * (size_t)p.in_row_stride + (size_t)load_c * (size_t)p.in_col_stride];
        nonfin = ((z.y & 0x7FF00000u) == 0x7FF00000u) || ((z.w & 0x7FF00000u) == 0x7FF00000u);
        if ((z.x | (z.y & 0x7FFFFFFFu)) != 0u) nz |= p.nz_re_bit;
        if ((z.z | (z.w & 0x7FFFFFFFu)) != 0u) nz |= p.nz_im_bit;
    }
    tile[tid.x][tid.y] = z;

    bool any_nf = simd_any(nonfin);
    uint any_nz = simd_or(nz);
    if (simd_lane == 0u) {
        if (any_nf) atomic_fetch_or_explicit(status_flag, OZ_ZFLAG_NONFINITE, memory_order_relaxed);
        if (any_nz != 0u) atomic_fetch_or_explicit(status_flag + 1, any_nz, memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint store_c = tx * 16u + tid.x;
    uint store_r = ty * 16u + tid.y;
    if (store_r < p.out_rows && store_c < p.out_cols) {
        uint4 zs = tile[tid.y][tid.x];
        uint conj_mask = (p.conj_flag != 0u) ? 0x80000000u : 0u;
        size_t dst = (size_t)store_r * (size_t)p.out_cols + (size_t)store_c;
        out_re[dst] = zs.xy;
        out_im[dst] = uint2(zs.z, zs.w ^ conj_mask);
    }
}

kernel void z4m_add_inplace_u2(
    device uint2 *dst [[buffer(0)]],
    device const uint2 *add_src [[buffer(1)]],
    constant uint64_t &total_elems [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint64_t i = (uint64_t)gid * 2ULL;
    if (i >= total_elems) return;
    if (i + 1ULL < total_elems) {
        device uint4 *dst4 = reinterpret_cast<device uint4 *>(dst);
        device const uint4 *src4 = reinterpret_cast<device const uint4 *>(add_src);
        uint4 a = dst4[gid];
        uint4 b = src4[gid];
        uint2 r0 = z2m_soft_f64_add_u2(a.xy, b.xy);
        uint2 r1 = z2m_soft_f64_add_u2(a.zw, b.zw);
        dst4[gid] = uint4(r0.x, r0.y, r1.x, r1.y);
    } else {
        dst[i] = z2m_soft_f64_add_u2(dst[i], add_src[i]);
    }
}

kernel void z4m_negate_inplace_u2(
    device uint2 *vals [[buffer(0)]],
    constant uint64_t &total_elems [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    uint64_t i = (uint64_t)gid * 2ULL;
    if (i >= total_elems) return;
    if (i + 1ULL < total_elems) {
        device uint4 *vals4 = reinterpret_cast<device uint4 *>(vals);
        uint4 v = vals4[gid];
        v.y ^= 0x80000000u;
        v.w ^= 0x80000000u;
        vals4[gid] = v;
    } else {
        uint2 v = vals[i];
        v.y ^= 0x80000000u;
        vals[i] = v;
    }
}

inline uint2 z4m_mul_scalar_q(uint2 q, uint2 a_u2, bool negate) {
    /* Exact parity with CPU z_mul_scalar_q: preserve canonical +0.0 through alpha,
     * while retaining the sign information in a rounded -0.0. */
    if (q.x == 0u && q.y == 0u) return q;
    uint2 eff_a = negate ? uint2(a_u2.x, a_u2.y ^ 0x80000000u) : a_u2;
    return z2m_soft_f64_mul_u2(eff_a, q);
}

kernel void z4m_complex_epilogue_u2(
    device const uint2 *Q_re [[buffer(0)]],
    device const uint2 *Q_im [[buffer(1)]],
    device uint4 *C_out [[buffer(2)]],
    constant ozaki_mtl_z4m_epilogue_params_t &p [[buffer(3)]],
    device const uint2 *Q_re_add [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.M || col >= p.N) return;

    size_t q_idx = (size_t)row * (size_t)p.N + (size_t)col;
    uint2 qr = ((p.q_zero_flags & 1u) != 0u) ? uint2(0u, 0u) : Q_re[q_idx];
    if ((p.q_zero_flags & 4u) != 0u) {
        qr = z2m_soft_f64_add_u2(qr, Q_re_add[q_idx]);
    }
    uint2 qi = ((p.q_zero_flags & 2u) != 0u) ? uint2(0u, 0u) : Q_im[q_idx];

    bool has_ar    = (p.alpha_flags & 1u) != 0u;
    bool has_ai    = (p.alpha_flags & 2u) != 0u;
    bool alpha_one = (p.alpha_flags & 4u) != 0u;
    uint2 ar_u2 = uint2(p.alpha_re_lo, p.alpha_re_hi);
    uint2 ai_u2 = uint2(p.alpha_im_lo, p.alpha_im_hi);

    uint2 p_re = uint2(0u, 0u);
    uint2 p_im = uint2(0u, 0u);
    if (alpha_one) {
        p_re = qr;
        p_im = qi;
    } else if (has_ar && !has_ai) {
        p_re = z4m_mul_scalar_q(qr, ar_u2, false);
        p_im = z4m_mul_scalar_q(qi, ar_u2, false);
    } else if (!has_ar && has_ai) {
        p_re = z4m_mul_scalar_q(qi, ai_u2, true);
        p_im = z4m_mul_scalar_q(qr, ai_u2, false);
    } else if (has_ar && has_ai) {
        uint2 t_rr = z4m_mul_scalar_q(qr, ar_u2, false);
        uint2 t_ii = z4m_mul_scalar_q(qi, ai_u2, true);
        uint2 t_ri = z4m_mul_scalar_q(qi, ar_u2, false);
        uint2 t_ir = z4m_mul_scalar_q(qr, ai_u2, false);
        p_re = z2m_soft_f64_add_u2(t_rr, t_ii);
        p_im = z2m_soft_f64_add_u2(t_ri, t_ir);
    }

    size_t c_idx = (size_t)row * (size_t)p.c_row_stride + (size_t)col * (size_t)p.c_col_stride;
    if (p.beta_kind == 0u) {
        C_out[c_idx] = uint4(p_re.x, p_re.y, p_im.x, p_im.y);
        return;
    }

    uint4 c0 = C_out[c_idx];
    uint2 c0_re = c0.xy;
    uint2 c0_im = c0.zw;
    uint2 out_re, out_im;
    if (p.beta_kind == 1u) {
        out_re = z2m_soft_f64_add_u2(p_re, c0_re);
        out_im = z2m_soft_f64_add_u2(p_im, c0_im);
    } else if (p.beta_kind == 2u) {
        out_re = z2m_soft_f64_add_u2(p_re, uint2(c0_re.x, c0_re.y ^ 0x80000000u));
        out_im = z2m_soft_f64_add_u2(p_im, uint2(c0_im.x, c0_im.y ^ 0x80000000u));
    } else if (p.beta_kind == 3u) {
        uint2 br = uint2(p.beta_re_lo, p.beta_re_hi);
        out_re = z2m_soft_f64_add_u2(p_re, z2m_soft_f64_mul_u2(br, c0_re));
        out_im = z2m_soft_f64_add_u2(p_im, z2m_soft_f64_mul_u2(br, c0_im));
    } else {
        uint2 br = uint2(p.beta_re_lo, p.beta_re_hi);
        uint2 bi = uint2(p.beta_im_lo, p.beta_im_hi);
        uint2 bi_c0i = z2m_soft_f64_mul_u2(bi, c0_im);
        uint2 d_re = z2m_soft_f64_add_u2(
            z2m_soft_f64_mul_u2(br, c0_re),
            uint2(bi_c0i.x, bi_c0i.y ^ 0x80000000u));
        uint2 d_im = z2m_soft_f64_add_u2(
            z2m_soft_f64_mul_u2(br, c0_im),
            z2m_soft_f64_mul_u2(bi, c0_re));
        out_re = z2m_soft_f64_add_u2(p_re, d_re);
        out_im = z2m_soft_f64_add_u2(p_im, d_im);
    }
    C_out[c_idx] = uint4(out_re.x, out_re.y, out_im.x, out_im.y);
}

/* ============================================================================
 * Kernel 5: Native ZHERK Upper-Triangular Finite Check, Lean Pow2 Solver CRT,
 *           Tiled 16x16 Upper-Triangular ZHERK CRT, and 4M ZHERK Upper Epilogue
 * ============================================================================ */

struct ozaki_mtl_z4m_zherk_epilogue_params_t {
    uint32_t N;
    uint32_t c_row_stride;
    uint32_t c_col_stride;
    uint32_t alpha_lo;
    uint32_t alpha_hi;
    uint32_t beta_lo;
    uint32_t beta_hi;
    uint32_t beta_kind;
    uint32_t flags;
    uint32_t pad0;
};
static_assert(sizeof(ozaki_mtl_z4m_zherk_epilogue_params_t) == 40,
              "ozaki_mtl_z4m_zherk_epilogue_params_t size mismatch");

#endif /* !OZAKI_Z2M_CRT_LOW_S */

inline uint2 z2m_upper_tri_block_xy(uint idx) {
    uint ly = (uint)floor((sqrt(fma(8.0f, float(idx), 1.0f)) - 1.0f) * 0.5f);
    while (((ly + 1u) * (ly + 2u)) >> 1 <= idx) ++ly;
    while ((ly * (ly + 1u)) >> 1 > idx) --ly;
    uint lx = idx - ((ly * (ly + 1u)) >> 1);
    return uint2(ly, lx); /* x = tx >= y = ty */
}

#ifndef OZAKI_Z2M_CRT_LOW_S

/* Scans ONLY upper triangle col >= row (RowMajor view of ColMajor lower triangle).
 * NEVER reads strict lower col < row (strict upper in ColMajor may hold poisoned NaNs). */
kernel void z2m_check_finite_upper_u2(
    device const uint4 *values [[buffer(0)]],
    device atomic_uint *status_flag [[buffer(1)]],
    constant ozaki_mtl_z2m_finite_params_t &p [[buffer(2)]],
    uint2 xy [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint row = xy.y;
    const uint col0 = xy.x << 2;
    const uint N = p.rows;
    bool nf = false;
    if (row < N && col0 < N && (col0 + 3u) >= row) {
        const size_t rbase = (size_t)row * (size_t)p.row_stride;
        const size_t cstr  = (size_t)p.col_stride;
        const uint lim = min(4u, N - col0);
        if (cstr == 1u && lim == 4u && col0 >= row) {
            uint4 z0 = values[rbase + (size_t)col0 + 0u];
            uint4 z1 = values[rbase + (size_t)col0 + 1u];
            uint4 z2 = values[rbase + (size_t)col0 + 2u];
            uint4 z3 = values[rbase + (size_t)col0 + 3u];
            nf = (((z0.y & 0x7FF00000u) == 0x7FF00000u) || ((z0.w & 0x7FF00000u) == 0x7FF00000u) ||
                  ((z1.y & 0x7FF00000u) == 0x7FF00000u) || ((z1.w & 0x7FF00000u) == 0x7FF00000u) ||
                  ((z2.y & 0x7FF00000u) == 0x7FF00000u) || ((z2.w & 0x7FF00000u) == 0x7FF00000u) ||
                  ((z3.y & 0x7FF00000u) == 0x7FF00000u) || ((z3.w & 0x7FF00000u) == 0x7FF00000u));
        } else {
            for (uint i = 0u; i < lim; ++i) {
                const uint col = col0 + i;
                if (col >= row) {
                    uint4 z = values[rbase + (size_t)col * cstr];
                    if (((z.y & 0x7FF00000u) == 0x7FF00000u) || ((z.w & 0x7FF00000u) == 0x7FF00000u)) {
                        nf = true;
                    }
                }
            }
        }
    }
    if (simd_any(nf) && simd_lane == 0u) {
        atomic_fetch_or_explicit(status_flag, OZ_ZFLAG_NONFINITE, memory_order_relaxed);
    }
}

#endif /* !OZAKI_Z2M_CRT_LOW_S */

/* Lean zero-spill epilogue write for real pow2 alpha (alpha_im==0, alpha_re_kind in {1,2}),
 * beta_kind in {0,1,2}, RowMajor coalesced c_col_stride==1, with 1-bit out_nf tracking. */
inline bool z2m_apply_pow2_b012_write_rm(
    uint2 p_re, uint2 p_im, int row, int col,
    device uint4 *C_out, constant ozaki_mtl_z2m_epilogue_t &ep,
    bool is_diag_real)
{
    size_t c_idx = (size_t)row * (size_t)ep.c_row_stride + (size_t)col;
    uint2 out_re, out_im;
    if (ep.beta_kind == 0) {
        out_re = p_re;
        out_im = is_diag_real ? uint2(0u, 0u) : p_im;
    } else {
        uint4 c0 = C_out[c_idx];
        if (ep.beta_kind == 1) {
            out_re = z2m_soft_f64_add_u2(p_re, c0.xy);
            out_im = is_diag_real ? c0.zw : z2m_soft_f64_add_u2(p_im, c0.zw);
        } else {
            out_re = z2m_soft_f64_add_u2(p_re, uint2(c0.x, c0.y ^ 0x80000000u));
            out_im = is_diag_real
                ? uint2(c0.z, c0.w ^ 0x80000000u)
                : z2m_soft_f64_add_u2(p_im, uint2(c0.z, c0.w ^ 0x80000000u));
        }
    }
    C_out[c_idx] = uint4(out_re.x, out_re.y, out_im.x, out_im.y);
    return ((out_re.y & 0x7FF00000u) == 0x7FF00000u) || ((out_im.y & 0x7FF00000u) == 0x7FF00000u);
}

#ifndef OZAKI_Z2M_CRT_LOW_S

inline void crt_limb16_z2m_ep_pow2_s15_impl(
    device const uint8_t *C_rem, device const int32_t *mu_A, device const int32_t *nu_B,
    device uint4 *C_out, constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    device atomic_uint *crt_out_nf, uint2 gid, uint simd_lane)
{
    int col = (int)gid.x, row = (int)gid.y;
    bool out_nf = false;
    if (row < p.M && col < p.N) {
        size_t ps = (size_t)p.M * (size_t)p.N;
        size_t idx = (size_t)row * (size_t)p.N + (size_t)col;
        uint pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u, pre4 = 0u, pre5 = 0u, pre6 = 0u;
        uint pim0 = 0u, pim1 = 0u, pim2 = 0u, pim3 = 0u, pim4 = 0u, pim5 = 0u, pim6 = 0u;
        float apre = 0.0f, apim = 0.0f;
        #pragma unroll
        for (int t = 0; t < 15; ++t) {
            uint cp = (uint)C_rem[(size_t)(2 * t) * ps + idx];
            uint cm = (uint)C_rem[(size_t)(2 * t + 1) * ps + idx];
            uint spm = cp + cm;
            uint dpm = cp + (uint)kZ2mEncMi18[t] - cm;
            pre0 += spm * kZ2mS15_Wre[t][0]; pim0 += dpm * kZ2mS15_Wim[t][0];
            pre1 += spm * kZ2mS15_Wre[t][1]; pim1 += dpm * kZ2mS15_Wim[t][1];
            pre2 += spm * kZ2mS15_Wre[t][2]; pim2 += dpm * kZ2mS15_Wim[t][2];
            pre3 += spm * kZ2mS15_Wre[t][3]; pim3 += dpm * kZ2mS15_Wim[t][3];
            pre4 += spm * kZ2mS15_Wre[t][4]; pim4 += dpm * kZ2mS15_Wim[t][4];
            pre5 += spm * kZ2mS15_Wre[t][5]; pim5 += dpm * kZ2mS15_Wim[t][5];
            pre6 += spm * kZ2mS15_Wre[t][6]; pim6 += dpm * kZ2mS15_Wim[t][6];
            apre = fma(float(spm), kZ2mS15_Qre[t], apre);
            apim = fma(float(dpm), kZ2mS15_Qim[t], apim);
        }
        uint32_t mr0, mr1, mr2, mr3, mi0, mi1, mi2, mi3;
        int sign_r = 0, sign_i = 0;
        z2m_crt_const_finish_raw_s15(pre0, pre1, pre2, pre3, pre4, pre5, pre6, apre, mr0, mr1, mr2, mr3, sign_r);
        z2m_crt_const_finish_raw_s15(pim0, pim1, pim2, pim3, pim4, pim5, pim6, apim, mi0, mi1, mi2, mi3, sign_i);
        int sc = z2m_clamp_f64_scale(-((int64_t)mu_A[row] + (int64_t)nu_B[col]) + (int64_t)ep.alpha_re_exp2);
        uint2 p_re = z2m_u32x4_to_f64_rne_u2((sign_r ^ ep.alpha_re_sign) & 1, mr0, mr1, mr2, mr3, sc);
        uint2 p_im = z2m_u32x4_to_f64_rne_u2((sign_i ^ ep.alpha_re_sign) & 1, mi0, mi1, mi2, mi3, sc);
        out_nf = z2m_apply_pow2_b012_write_rm(p_re, p_im, row, col, C_out, ep, false);
    }
    if (simd_any(out_nf) && simd_lane == 0u) {
        atomic_fetch_or_explicit(crt_out_nf, 1u, memory_order_relaxed);
    }
}

inline void crt_limb16_z2m_ep_pow2_s16_impl(
    device const uint8_t *C_rem, device const int32_t *mu_A, device const int32_t *nu_B,
    device uint4 *C_out, constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    device atomic_uint *crt_out_nf, uint2 gid, uint simd_lane)
{
    int col = (int)gid.x, row = (int)gid.y;
    bool out_nf = false;
    if (row < p.M && col < p.N) {
        size_t ps = (size_t)p.M * (size_t)p.N;
        size_t idx = (size_t)row * (size_t)p.N + (size_t)col;
        uint pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u, pre4 = 0u, pre5 = 0u, pre6 = 0u, pre7 = 0u;
        uint pim0 = 0u, pim1 = 0u, pim2 = 0u, pim3 = 0u, pim4 = 0u, pim5 = 0u, pim6 = 0u, pim7 = 0u;
        float apre = 0.0f, apim = 0.0f;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            uint cp = (uint)C_rem[(size_t)(2 * t) * ps + idx];
            uint cm = (uint)C_rem[(size_t)(2 * t + 1) * ps + idx];
            uint spm = cp + cm;
            uint dpm = cp + (uint)kZ2mEncMi18[t] - cm;
            pre0 += spm * kZ2mS16_Wre[t][0]; pim0 += dpm * kZ2mS16_Wim[t][0];
            pre1 += spm * kZ2mS16_Wre[t][1]; pim1 += dpm * kZ2mS16_Wim[t][1];
            pre2 += spm * kZ2mS16_Wre[t][2]; pim2 += dpm * kZ2mS16_Wim[t][2];
            pre3 += spm * kZ2mS16_Wre[t][3]; pim3 += dpm * kZ2mS16_Wim[t][3];
            pre4 += spm * kZ2mS16_Wre[t][4]; pim4 += dpm * kZ2mS16_Wim[t][4];
            pre5 += spm * kZ2mS16_Wre[t][5]; pim5 += dpm * kZ2mS16_Wim[t][5];
            pre6 += spm * kZ2mS16_Wre[t][6]; pim6 += dpm * kZ2mS16_Wim[t][6];
            pre7 += spm * kZ2mS16_Wre[t][7]; pim7 += dpm * kZ2mS16_Wim[t][7];
            apre = fma(float(spm), kZ2mS16_Qre[t], apre);
            apim = fma(float(dpm), kZ2mS16_Qim[t], apim);
        }
        uint32_t mr0, mr1, mr2, mr3, mi0, mi1, mi2, mi3;
        int sign_r = 0, sign_i = 0;
        z2m_crt_const_finish_raw_s16(pre0, pre1, pre2, pre3, pre4, pre5, pre6, pre7, apre, mr0, mr1, mr2, mr3, sign_r);
        z2m_crt_const_finish_raw_s16(pim0, pim1, pim2, pim3, pim4, pim5, pim6, pim7, apim, mi0, mi1, mi2, mi3, sign_i);
        int sc = z2m_clamp_f64_scale(-((int64_t)mu_A[row] + (int64_t)nu_B[col]) + (int64_t)ep.alpha_re_exp2);
        uint2 p_re = z2m_u32x4_to_f64_rne_u2((sign_r ^ ep.alpha_re_sign) & 1, mr0, mr1, mr2, mr3, sc);
        uint2 p_im = z2m_u32x4_to_f64_rne_u2((sign_i ^ ep.alpha_re_sign) & 1, mi0, mi1, mi2, mi3, sc);
        out_nf = z2m_apply_pow2_b012_write_rm(p_re, p_im, row, col, C_out, ep, false);
    }
    if (simd_any(out_nf) && simd_lane == 0u) {
        atomic_fetch_or_explicit(crt_out_nf, 1u, memory_order_relaxed);
    }
}

inline void crt_limb16_z2m_ep_pow2_s18_impl(
    device const uint8_t *C_rem, device const int32_t *mu_A, device const int32_t *nu_B,
    device uint4 *C_out, constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    device atomic_uint *crt_out_nf, uint2 gid, uint simd_lane)
{
    int col = (int)gid.x, row = (int)gid.y;
    bool out_nf = false;
    if (row < p.M && col < p.N) {
        size_t ps = (size_t)p.M * (size_t)p.N;
        size_t idx = (size_t)row * (size_t)p.N + (size_t)col;
        uint pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u, pre4 = 0u, pre5 = 0u, pre6 = 0u, pre7 = 0u, pre8 = 0u;
        uint pim0 = 0u, pim1 = 0u, pim2 = 0u, pim3 = 0u, pim4 = 0u, pim5 = 0u, pim6 = 0u, pim7 = 0u, pim8 = 0u;
        float apre = 0.0f, apim = 0.0f;
        #pragma unroll
        for (int t = 0; t < 18; ++t) {
            uint cp = (uint)C_rem[(size_t)(2 * t) * ps + idx];
            uint cm = (uint)C_rem[(size_t)(2 * t + 1) * ps + idx];
            uint spm = cp + cm;
            uint dpm = cp + (uint)kZ2mEncMi18[t] - cm;
            pre0 += spm * kZ2mS18_Wre[t][0]; pim0 += dpm * kZ2mS18_Wim[t][0];
            pre1 += spm * kZ2mS18_Wre[t][1]; pim1 += dpm * kZ2mS18_Wim[t][1];
            pre2 += spm * kZ2mS18_Wre[t][2]; pim2 += dpm * kZ2mS18_Wim[t][2];
            pre3 += spm * kZ2mS18_Wre[t][3]; pim3 += dpm * kZ2mS18_Wim[t][3];
            pre4 += spm * kZ2mS18_Wre[t][4]; pim4 += dpm * kZ2mS18_Wim[t][4];
            pre5 += spm * kZ2mS18_Wre[t][5]; pim5 += dpm * kZ2mS18_Wim[t][5];
            pre6 += spm * kZ2mS18_Wre[t][6]; pim6 += dpm * kZ2mS18_Wim[t][6];
            pre7 += spm * kZ2mS18_Wre[t][7]; pim7 += dpm * kZ2mS18_Wim[t][7];
            pre8 += spm * kZ2mS18_Wre[t][8]; pim8 += dpm * kZ2mS18_Wim[t][8];
            apre = fma(float(spm), kZ2mS18_Qre[t], apre);
            apim = fma(float(dpm), kZ2mS18_Qim[t], apim);
        }
        uint32_t mr0, mr1, mr2, mr3, mr4, mi0, mi1, mi2, mi3, mi4;
        int sign_r = 0, sign_i = 0;
        z2m_crt_const_finish_raw_s18(pre0, pre1, pre2, pre3, pre4, pre5, pre6, pre7, pre8, apre, mr0, mr1, mr2, mr3, mr4, sign_r);
        z2m_crt_const_finish_raw_s18(pim0, pim1, pim2, pim3, pim4, pim5, pim6, pim7, pim8, apim, mi0, mi1, mi2, mi3, mi4, sign_i);
        int sc = z2m_clamp_f64_scale(-((int64_t)mu_A[row] + (int64_t)nu_B[col]) + (int64_t)ep.alpha_re_exp2);
        uint2 p_re = z2m_u32x5_to_f64_rne_u2((sign_r ^ ep.alpha_re_sign) & 1, mr0, mr1, mr2, mr3, mr4, sc);
        uint2 p_im = z2m_u32x5_to_f64_rne_u2((sign_i ^ ep.alpha_re_sign) & 1, mi0, mi1, mi2, mi3, mi4, sc);
        out_nf = z2m_apply_pow2_b012_write_rm(p_re, p_im, row, col, C_out, ep, false);
    }
    if (simd_any(out_nf) && simd_lane == 0u) {
        atomic_fetch_or_explicit(crt_out_nf, 1u, memory_order_relaxed);
    }
}

kernel void crt_limb16_z2m_ep_pow2_s15_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    device atomic_uint *crt_out_nf [[buffer(6)]], uint2 gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{ crt_limb16_z2m_ep_pow2_s15_impl(C_rem, mu_A, nu_B, C_out, p, ep, crt_out_nf, gid, simd_lane); }

kernel void crt_limb16_z2m_ep_pow2_s15_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    device const uint32_t *status_flag [[buffer(6)]], device atomic_uint *crt_out_nf [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]])
{ if (status_flag[0] != 0u) return; crt_limb16_z2m_ep_pow2_s15_impl(C_rem, mu_A, nu_B, C_out, p, ep, crt_out_nf, gid, simd_lane); }

kernel void crt_limb16_z2m_ep_pow2_s16_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    device atomic_uint *crt_out_nf [[buffer(6)]], uint2 gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{ crt_limb16_z2m_ep_pow2_s16_impl(C_rem, mu_A, nu_B, C_out, p, ep, crt_out_nf, gid, simd_lane); }

kernel void crt_limb16_z2m_ep_pow2_s16_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    device const uint32_t *status_flag [[buffer(6)]], device atomic_uint *crt_out_nf [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]])
{ if (status_flag[0] != 0u) return; crt_limb16_z2m_ep_pow2_s16_impl(C_rem, mu_A, nu_B, C_out, p, ep, crt_out_nf, gid, simd_lane); }

kernel void crt_limb16_z2m_ep_pow2_s18_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    device atomic_uint *crt_out_nf [[buffer(6)]], uint2 gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{ crt_limb16_z2m_ep_pow2_s18_impl(C_rem, mu_A, nu_B, C_out, p, ep, crt_out_nf, gid, simd_lane); }

kernel void crt_limb16_z2m_ep_pow2_s18_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    device const uint32_t *status_flag [[buffer(6)]], device atomic_uint *crt_out_nf [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]])
{ if (status_flag[0] != 0u) return; crt_limb16_z2m_ep_pow2_s18_impl(C_rem, mu_A, nu_B, C_out, p, ep, crt_out_nf, gid, simd_lane); }

/* ============================================================================
 * Native Upper-Triangular 16x16 Tiled ZHERK CRT (s planes -> RowMajor upper C)
 * Reads C_rem[t][r,c] and coalesced transposed C_rem[t][c,r] via 16x17 smem
 * (single threadgroup_barrier for all s moduli, zero bank conflicts).
 * Preserves strict lower col < row (ColMajor strict upper) bit-for-bit!
 * ============================================================================ */

inline void crt_limb16_z2m_zherk_upper_s15_impl(
    device const uint8_t *C_rem, device const int32_t *mu_L, device uint4 *C_out,
    constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    device atomic_uint *crt_out_nf,
    threadgroup uint8_t (&smem)[15][16][17],
    uint tgid_x, uint2 tid, uint simd_lane)
{
    const uint2 blk = z2m_upper_tri_block_xy(tgid_x);
    const int N = p.N;
    const size_t ps = (size_t)N * (size_t)N;

    const int t_row = (int)(blk.x * 16u + tid.y);
    const int t_col = (int)(blk.y * 16u + tid.x);
    if (t_row < N && t_col < N) {
        const size_t t_idx = (size_t)t_row * (size_t)N + (size_t)t_col;
        #pragma unroll
        for (int t = 0; t < 15; ++t) {
            smem[t][tid.y][tid.x] = C_rem[(size_t)t * ps + t_idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row = (int)(blk.y * 16u + tid.y);
    const int col = (int)(blk.x * 16u + tid.x);
    bool out_nf = false;
    if (row < N && col < N && col >= row) {
        const size_t idx = (size_t)row * (size_t)N + (size_t)col;
        uint pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u, pre4 = 0u, pre5 = 0u, pre6 = 0u;
        uint pim0 = 0u, pim1 = 0u, pim2 = 0u, pim3 = 0u, pim4 = 0u, pim5 = 0u, pim6 = 0u;
        float apre = 0.0f, apim = 0.0f;
        #pragma unroll
        for (int t = 0; t < 15; ++t) {
            uint cp = (uint)C_rem[(size_t)t * ps + idx];
            uint cm = (uint)smem[t][tid.x][tid.y];
            uint spm = cp + cm;
            uint dpm = cp + (uint)kZ2mEncMi18[t] - cm;
            pre0 += spm * kZ2mS15_Wre[t][0]; pim0 += dpm * kZ2mS15_Wim[t][0];
            pre1 += spm * kZ2mS15_Wre[t][1]; pim1 += dpm * kZ2mS15_Wim[t][1];
            pre2 += spm * kZ2mS15_Wre[t][2]; pim2 += dpm * kZ2mS15_Wim[t][2];
            pre3 += spm * kZ2mS15_Wre[t][3]; pim3 += dpm * kZ2mS15_Wim[t][3];
            pre4 += spm * kZ2mS15_Wre[t][4]; pim4 += dpm * kZ2mS15_Wim[t][4];
            pre5 += spm * kZ2mS15_Wre[t][5]; pim5 += dpm * kZ2mS15_Wim[t][5];
            pre6 += spm * kZ2mS15_Wre[t][6]; pim6 += dpm * kZ2mS15_Wim[t][6];
            apre = fma(float(spm), kZ2mS15_Qre[t], apre);
            apim = fma(float(dpm), kZ2mS15_Qim[t], apim);
        }
        uint32_t mr0, mr1, mr2, mr3;
        int sign_r = 0;
        z2m_crt_const_finish_raw_s15(pre0, pre1, pre2, pre3, pre4, pre5, pre6, apre, mr0, mr1, mr2, mr3, sign_r);
        int sc = z2m_clamp_f64_scale(-((int64_t)mu_L[row] + (int64_t)mu_L[col]) + (int64_t)ep.alpha_re_exp2);
        uint2 p_re = z2m_u32x4_to_f64_rne_u2((sign_r ^ ep.alpha_re_sign) & 1, mr0, mr1, mr2, mr3, sc);
        uint2 p_im = uint2(0u, 0u);
        const bool is_diag = (row == col);
        if (!is_diag) {
            uint32_t mi0, mi1, mi2, mi3;
            int sign_i = 0;
            z2m_crt_const_finish_raw_s15(pim0, pim1, pim2, pim3, pim4, pim5, pim6, apim, mi0, mi1, mi2, mi3, sign_i);
            p_im = z2m_u32x4_to_f64_rne_u2((sign_i ^ ep.alpha_re_sign) & 1, mi0, mi1, mi2, mi3, sc);
        }
        out_nf = z2m_apply_pow2_b012_write_rm(p_re, p_im, row, col, C_out, ep, is_diag);
    }
    if (simd_any(out_nf) && simd_lane == 0u) {
        atomic_fetch_or_explicit(crt_out_nf, 1u, memory_order_relaxed);
    }
}

inline void crt_limb16_z2m_zherk_upper_s16_impl(
    device const uint8_t *C_rem, device const int32_t *mu_L, device uint4 *C_out,
    constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    device atomic_uint *crt_out_nf,
    threadgroup uint8_t (&smem)[16][16][17],
    uint tgid_x, uint2 tid, uint simd_lane)
{
    const uint2 blk = z2m_upper_tri_block_xy(tgid_x);
    const int N = p.N;
    const size_t ps = (size_t)N * (size_t)N;

    const int t_row = (int)(blk.x * 16u + tid.y);
    const int t_col = (int)(blk.y * 16u + tid.x);
    if (t_row < N && t_col < N) {
        const size_t t_idx = (size_t)t_row * (size_t)N + (size_t)t_col;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            smem[t][tid.y][tid.x] = C_rem[(size_t)t * ps + t_idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row = (int)(blk.y * 16u + tid.y);
    const int col = (int)(blk.x * 16u + tid.x);
    bool out_nf = false;
    if (row < N && col < N && col >= row) {
        const size_t idx = (size_t)row * (size_t)N + (size_t)col;
        uint pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u, pre4 = 0u, pre5 = 0u, pre6 = 0u, pre7 = 0u;
        uint pim0 = 0u, pim1 = 0u, pim2 = 0u, pim3 = 0u, pim4 = 0u, pim5 = 0u, pim6 = 0u, pim7 = 0u;
        float apre = 0.0f, apim = 0.0f;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            uint cp = (uint)C_rem[(size_t)t * ps + idx];
            uint cm = (uint)smem[t][tid.x][tid.y];
            uint spm = cp + cm;
            uint dpm = cp + (uint)kZ2mEncMi18[t] - cm;
            pre0 += spm * kZ2mS16_Wre[t][0]; pim0 += dpm * kZ2mS16_Wim[t][0];
            pre1 += spm * kZ2mS16_Wre[t][1]; pim1 += dpm * kZ2mS16_Wim[t][1];
            pre2 += spm * kZ2mS16_Wre[t][2]; pim2 += dpm * kZ2mS16_Wim[t][2];
            pre3 += spm * kZ2mS16_Wre[t][3]; pim3 += dpm * kZ2mS16_Wim[t][3];
            pre4 += spm * kZ2mS16_Wre[t][4]; pim4 += dpm * kZ2mS16_Wim[t][4];
            pre5 += spm * kZ2mS16_Wre[t][5]; pim5 += dpm * kZ2mS16_Wim[t][5];
            pre6 += spm * kZ2mS16_Wre[t][6]; pim6 += dpm * kZ2mS16_Wim[t][6];
            pre7 += spm * kZ2mS16_Wre[t][7]; pim7 += dpm * kZ2mS16_Wim[t][7];
            apre = fma(float(spm), kZ2mS16_Qre[t], apre);
            apim = fma(float(dpm), kZ2mS16_Qim[t], apim);
        }
        uint32_t mr0, mr1, mr2, mr3;
        int sign_r = 0;
        z2m_crt_const_finish_raw_s16(pre0, pre1, pre2, pre3, pre4, pre5, pre6, pre7, apre, mr0, mr1, mr2, mr3, sign_r);
        int sc = z2m_clamp_f64_scale(-((int64_t)mu_L[row] + (int64_t)mu_L[col]) + (int64_t)ep.alpha_re_exp2);
        uint2 p_re = z2m_u32x4_to_f64_rne_u2((sign_r ^ ep.alpha_re_sign) & 1, mr0, mr1, mr2, mr3, sc);
        uint2 p_im = uint2(0u, 0u);
        const bool is_diag = (row == col);
        if (!is_diag) {
            uint32_t mi0, mi1, mi2, mi3;
            int sign_i = 0;
            z2m_crt_const_finish_raw_s16(pim0, pim1, pim2, pim3, pim4, pim5, pim6, pim7, apim, mi0, mi1, mi2, mi3, sign_i);
            p_im = z2m_u32x4_to_f64_rne_u2((sign_i ^ ep.alpha_re_sign) & 1, mi0, mi1, mi2, mi3, sc);
        }
        out_nf = z2m_apply_pow2_b012_write_rm(p_re, p_im, row, col, C_out, ep, is_diag);
    }
    if (simd_any(out_nf) && simd_lane == 0u) {
        atomic_fetch_or_explicit(crt_out_nf, 1u, memory_order_relaxed);
    }
}

inline void crt_limb16_z2m_zherk_upper_s18_impl(
    device const uint8_t *C_rem, device const int32_t *mu_L, device uint4 *C_out,
    constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    device atomic_uint *crt_out_nf,
    threadgroup uint8_t (&smem)[18][16][17],
    uint tgid_x, uint2 tid, uint simd_lane)
{
    const uint2 blk = z2m_upper_tri_block_xy(tgid_x);
    const int N = p.N;
    const size_t ps = (size_t)N * (size_t)N;

    const int t_row = (int)(blk.x * 16u + tid.y);
    const int t_col = (int)(blk.y * 16u + tid.x);
    if (t_row < N && t_col < N) {
        const size_t t_idx = (size_t)t_row * (size_t)N + (size_t)t_col;
        #pragma unroll
        for (int t = 0; t < 18; ++t) {
            smem[t][tid.y][tid.x] = C_rem[(size_t)t * ps + t_idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row = (int)(blk.y * 16u + tid.y);
    const int col = (int)(blk.x * 16u + tid.x);
    bool out_nf = false;
    if (row < N && col < N && col >= row) {
        const size_t idx = (size_t)row * (size_t)N + (size_t)col;
        uint pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u, pre4 = 0u, pre5 = 0u, pre6 = 0u, pre7 = 0u, pre8 = 0u;
        uint pim0 = 0u, pim1 = 0u, pim2 = 0u, pim3 = 0u, pim4 = 0u, pim5 = 0u, pim6 = 0u, pim7 = 0u, pim8 = 0u;
        float apre = 0.0f, apim = 0.0f;
        #pragma unroll
        for (int t = 0; t < 18; ++t) {
            uint cp = (uint)C_rem[(size_t)t * ps + idx];
            uint cm = (uint)smem[t][tid.x][tid.y];
            uint spm = cp + cm;
            uint dpm = cp + (uint)kZ2mEncMi18[t] - cm;
            pre0 += spm * kZ2mS18_Wre[t][0]; pim0 += dpm * kZ2mS18_Wim[t][0];
            pre1 += spm * kZ2mS18_Wre[t][1]; pim1 += dpm * kZ2mS18_Wim[t][1];
            pre2 += spm * kZ2mS18_Wre[t][2]; pim2 += dpm * kZ2mS18_Wim[t][2];
            pre3 += spm * kZ2mS18_Wre[t][3]; pim3 += dpm * kZ2mS18_Wim[t][3];
            pre4 += spm * kZ2mS18_Wre[t][4]; pim4 += dpm * kZ2mS18_Wim[t][4];
            pre5 += spm * kZ2mS18_Wre[t][5]; pim5 += dpm * kZ2mS18_Wim[t][5];
            pre6 += spm * kZ2mS18_Wre[t][6]; pim6 += dpm * kZ2mS18_Wim[t][6];
            pre7 += spm * kZ2mS18_Wre[t][7]; pim7 += dpm * kZ2mS18_Wim[t][7];
            pre8 += spm * kZ2mS18_Wre[t][8]; pim8 += dpm * kZ2mS18_Wim[t][8];
            apre = fma(float(spm), kZ2mS18_Qre[t], apre);
            apim = fma(float(dpm), kZ2mS18_Qim[t], apim);
        }
        uint32_t mr0, mr1, mr2, mr3, mr4;
        int sign_r = 0;
        z2m_crt_const_finish_raw_s18(pre0, pre1, pre2, pre3, pre4, pre5, pre6, pre7, pre8, apre, mr0, mr1, mr2, mr3, mr4, sign_r);
        int sc = z2m_clamp_f64_scale(-((int64_t)mu_L[row] + (int64_t)mu_L[col]) + (int64_t)ep.alpha_re_exp2);
        uint2 p_re = z2m_u32x5_to_f64_rne_u2((sign_r ^ ep.alpha_re_sign) & 1, mr0, mr1, mr2, mr3, mr4, sc);
        uint2 p_im = uint2(0u, 0u);
        const bool is_diag = (row == col);
        if (!is_diag) {
            uint32_t mi0, mi1, mi2, mi3, mi4;
            int sign_i = 0;
            z2m_crt_const_finish_raw_s18(pim0, pim1, pim2, pim3, pim4, pim5, pim6, pim7, pim8, apim, mi0, mi1, mi2, mi3, mi4, sign_i);
            p_im = z2m_u32x5_to_f64_rne_u2((sign_i ^ ep.alpha_re_sign) & 1, mi0, mi1, mi2, mi3, mi4, sc);
        }
        out_nf = z2m_apply_pow2_b012_write_rm(p_re, p_im, row, col, C_out, ep, is_diag);
    }
    if (simd_any(out_nf) && simd_lane == 0u) {
        atomic_fetch_or_explicit(crt_out_nf, 1u, memory_order_relaxed);
    }
}

inline void crt_limb16_z2m_zherk_upper_gen_impl(
    device const uint8_t *C_rem, device const int32_t *mu_L, device uint4 *C_out,
    constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    device atomic_uint *crt_out_nf,
    threadgroup uint8_t (&smem)[OZAKI_MTL_Z2M_MAX_MODULI][16][17],
    uint tgid_x, uint2 tid, uint simd_lane)
{
    const uint2 blk = z2m_upper_tri_block_xy(tgid_x);
    const int N = p.N;
    const size_t ps = (size_t)N * (size_t)N;

    const int t_row = (int)(blk.x * 16u + tid.y);
    const int t_col = (int)(blk.y * 16u + tid.x);
    if (t_row < N && t_col < N) {
        const size_t t_idx = (size_t)t_row * (size_t)N + (size_t)t_col;
        for (int t = 0; t < p.s; ++t) {
            smem[t][tid.y][tid.x] = C_rem[(size_t)t * ps + t_idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row = (int)(blk.y * 16u + tid.y);
    const int col = (int)(blk.x * 16u + tid.x);
    bool out_nf = false;
    if (row < N && col < N && col >= row) {
        const size_t idx = (size_t)row * (size_t)N + (size_t)col;
        uint partial_re[OZAKI_MTL_Z2M_MAX_LIMBS];
        uint partial_im[OZAKI_MTL_Z2M_MAX_LIMBS];
        for (int k = 0; k < OZAKI_MTL_Z2M_MAX_LIMBS; ++k) {
            partial_re[k] = 0u;
            partial_im[k] = 0u;
        }
        float approx_re = 0.0f;
        float approx_im = 0.0f;
        for (int t = 0; t < p.s; ++t) {
            uint cp = (uint)C_rem[(size_t)t * ps + idx];
            uint cm = (uint)smem[t][tid.x][tid.y];
            uint mt = p.m[t];
            uint recip = z2m_recip.value[mt];
            uint cr = z2m_reduce_u32(p.inv2[t]  * (cp + cm), mt, recip);
            uint ci = z2m_reduce_u32(p.inv2r[t] * (cp + mt - cm), mt, recip);
            int nlim = p.Mi_yi_nlimbs[t];
            for (int k = 0; k < nlim; ++k) {
                uint w = (uint)p.Mi_yi_limbs[t][k];
                partial_re[k] += cr * w;
                partial_im[k] += ci * w;
            }
            float qw = p.q_weight_f32[t];
            approx_re = fma((float)cr, qw, approx_re);
            approx_im = fma((float)ci, qw, approx_im);
        }

        uint16_t mag_r[OZAKI_MTL_Z2M_MAX_LIMBS];
        int sign_r = 0, nmag_r = 0;
        z2m_crt_limb16_finish(partial_re, approx_re, p, mag_r, sign_r, nmag_r);
        int64_t scale64 = -((int64_t)mu_L[row] + (int64_t)mu_L[col]);
        uint2 p_re = z2m_limbs_mul_alpha_rne_u2(
            sign_r, mag_r, nmag_r, scale64,
            ep.alpha_re_kind, ep.alpha_re_sign, ep.alpha_re_exp2, ep.alpha_re_nlimbs, ep.alpha_re_limbs, false);

        const bool is_diag = (row == col);
        uint2 p_im = uint2(0u, 0u);
        if (!is_diag) {
            uint16_t mag_i[OZAKI_MTL_Z2M_MAX_LIMBS];
            int sign_i = 0, nmag_i = 0;
            z2m_crt_limb16_finish(partial_im, approx_im, p, mag_i, sign_i, nmag_i);
            p_im = z2m_limbs_mul_alpha_rne_u2(
                sign_i, mag_i, nmag_i, scale64,
                ep.alpha_re_kind, ep.alpha_re_sign, ep.alpha_re_exp2, ep.alpha_re_nlimbs, ep.alpha_re_limbs, false);
        }

        size_t c_idx = (size_t)row * (size_t)ep.c_row_stride + (size_t)col * (size_t)ep.c_col_stride;
        uint2 out_re, out_im;
        if (ep.beta_kind == 0) {
            out_re = p_re;
            out_im = is_diag ? uint2(0u, 0u) : p_im;
        } else {
            uint4 c0 = C_out[c_idx];
            if (ep.beta_kind == 1) {
                out_re = z2m_soft_f64_add_u2(p_re, c0.xy);
                out_im = is_diag ? c0.zw : z2m_soft_f64_add_u2(p_im, c0.zw);
            } else if (ep.beta_kind == 2) {
                out_re = z2m_soft_f64_add_u2(p_re, uint2(c0.x, c0.y ^ 0x80000000u));
                out_im = is_diag
                    ? uint2(c0.z, c0.w ^ 0x80000000u)
                    : z2m_soft_f64_add_u2(p_im, uint2(c0.z, c0.w ^ 0x80000000u));
            } else {
                uint2 br = uint2(ep.beta_re_lo, ep.beta_re_hi);
                out_re = z2m_soft_f64_add_u2(p_re, z2m_soft_f64_mul_u2(br, c0.xy));
                out_im = is_diag
                    ? z2m_soft_f64_mul_u2(br, c0.zw)
                    : z2m_soft_f64_add_u2(p_im, z2m_soft_f64_mul_u2(br, c0.zw));
            }
        }
        C_out[c_idx] = uint4(out_re.x, out_re.y, out_im.x, out_im.y);
        out_nf = ((out_re.y & 0x7FF00000u) == 0x7FF00000u) || ((out_im.y & 0x7FF00000u) == 0x7FF00000u);
    }
    if (simd_any(out_nf) && simd_lane == 0u) {
        atomic_fetch_or_explicit(crt_out_nf, 1u, memory_order_relaxed);
    }
}

kernel void crt_limb16_z2m_zherk_upper_s15_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_L [[buffer(1)]],
    device uint4 *C_out [[buffer(2)]], constant ozaki_mtl_z2m_crt_params_t &p [[buffer(3)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(4)]], device atomic_uint *crt_out_nf [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    threadgroup uint8_t smem[15][16][17];
    crt_limb16_z2m_zherk_upper_s15_impl(C_rem, mu_L, C_out, p, ep, crt_out_nf, smem, tgid.x, tid, simd_lane);
}

kernel void crt_limb16_z2m_zherk_upper_s15_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_L [[buffer(1)]],
    device uint4 *C_out [[buffer(2)]], constant ozaki_mtl_z2m_crt_params_t &p [[buffer(3)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(4)]], device const uint32_t *status_flag [[buffer(5)]],
    device atomic_uint *crt_out_nf [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    threadgroup uint8_t smem[15][16][17];
    if (status_flag[0] != 0u) return;
    crt_limb16_z2m_zherk_upper_s15_impl(C_rem, mu_L, C_out, p, ep, crt_out_nf, smem, tgid.x, tid, simd_lane);
}

kernel void crt_limb16_z2m_zherk_upper_s16_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_L [[buffer(1)]],
    device uint4 *C_out [[buffer(2)]], constant ozaki_mtl_z2m_crt_params_t &p [[buffer(3)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(4)]], device atomic_uint *crt_out_nf [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    threadgroup uint8_t smem[16][16][17];
    crt_limb16_z2m_zherk_upper_s16_impl(C_rem, mu_L, C_out, p, ep, crt_out_nf, smem, tgid.x, tid, simd_lane);
}

kernel void crt_limb16_z2m_zherk_upper_s16_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_L [[buffer(1)]],
    device uint4 *C_out [[buffer(2)]], constant ozaki_mtl_z2m_crt_params_t &p [[buffer(3)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(4)]], device const uint32_t *status_flag [[buffer(5)]],
    device atomic_uint *crt_out_nf [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    threadgroup uint8_t smem[16][16][17];
    if (status_flag[0] != 0u) return;
    crt_limb16_z2m_zherk_upper_s16_impl(C_rem, mu_L, C_out, p, ep, crt_out_nf, smem, tgid.x, tid, simd_lane);
}

kernel void crt_limb16_z2m_zherk_upper_s18_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_L [[buffer(1)]],
    device uint4 *C_out [[buffer(2)]], constant ozaki_mtl_z2m_crt_params_t &p [[buffer(3)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(4)]], device atomic_uint *crt_out_nf [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    threadgroup uint8_t smem[18][16][17];
    crt_limb16_z2m_zherk_upper_s18_impl(C_rem, mu_L, C_out, p, ep, crt_out_nf, smem, tgid.x, tid, simd_lane);
}

kernel void crt_limb16_z2m_zherk_upper_s18_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_L [[buffer(1)]],
    device uint4 *C_out [[buffer(2)]], constant ozaki_mtl_z2m_crt_params_t &p [[buffer(3)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(4)]], device const uint32_t *status_flag [[buffer(5)]],
    device atomic_uint *crt_out_nf [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    threadgroup uint8_t smem[18][16][17];
    if (status_flag[0] != 0u) return;
    crt_limb16_z2m_zherk_upper_s18_impl(C_rem, mu_L, C_out, p, ep, crt_out_nf, smem, tgid.x, tid, simd_lane);
}

kernel void crt_limb16_z2m_zherk_upper_gen_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_L [[buffer(1)]],
    device uint4 *C_out [[buffer(2)]], constant ozaki_mtl_z2m_crt_params_t &p [[buffer(3)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(4)]], device atomic_uint *crt_out_nf [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    threadgroup uint8_t smem[OZAKI_MTL_Z2M_MAX_MODULI][16][17];
    crt_limb16_z2m_zherk_upper_gen_impl(C_rem, mu_L, C_out, p, ep, crt_out_nf, smem, tgid.x, tid, simd_lane);
}

kernel void crt_limb16_z2m_zherk_upper_gen_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_L [[buffer(1)]],
    device uint4 *C_out [[buffer(2)]], constant ozaki_mtl_z2m_crt_params_t &p [[buffer(3)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(4)]], device const uint32_t *status_flag [[buffer(5)]],
    device atomic_uint *crt_out_nf [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    threadgroup uint8_t smem[OZAKI_MTL_Z2M_MAX_MODULI][16][17];
    if (status_flag[0] != 0u) return;
    crt_limb16_z2m_zherk_upper_gen_impl(C_rem, mu_L, C_out, p, ep, crt_out_nf, smem, tgid.x, tid, simd_lane);
}

/* 4M ZHERK upper-triangle epilogue (RowMajor upper view of ColMajor lower C):
 *   Q_re holds lower-triangle of (L_r L_r^T + L_i L_i^T) in RowMajor => entry (col, row) valid for col >= row.
 *   W    holds full RowMajor (L_i L_r^T) => Im(L L^H)[col, row] = W[col, row] - W[row, col].
 *   Preserves strict lower col < row (ColMajor strict upper) bit-for-bit! */
kernel void z4m_zherk_upper_epilogue_u2(
    device const uint2 *Q_re [[buffer(0)]],
    device const uint2 *W [[buffer(1)]],
    device uint4 *C_out [[buffer(2)]],
    constant ozaki_mtl_z4m_zherk_epilogue_params_t &p [[buffer(3)]],
    device atomic_uint *crt_out_nf [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint col = gid.x;
    const uint row = gid.y;
    bool out_nf = false;
    if (row < p.N && col < p.N && col >= row) {
        const size_t n_sz = (size_t)p.N;
        const bool is_diag = (row == col);
        const bool has_re = (p.flags & 1u) != 0u;
        const bool has_im = (p.flags & 2u) != 0u;
        const uint2 a_u2 = uint2(p.alpha_lo, p.alpha_hi);

        uint2 qr = has_re ? Q_re[(size_t)col * n_sz + (size_t)row] : uint2(0u, 0u);
        uint2 qi = uint2(0u, 0u);
        if (!is_diag && has_im) {
            uint2 w_cr = W[(size_t)col * n_sz + (size_t)row];
            uint2 w_rc = W[(size_t)row * n_sz + (size_t)col];
            qi = z2m_soft_f64_add_u2(w_cr, uint2(w_rc.x, w_rc.y ^ 0x80000000u));
        }

        uint2 p_re = z4m_mul_scalar_q(qr, a_u2, false);
        uint2 p_im = is_diag ? uint2(0u, 0u) : z4m_mul_scalar_q(qi, a_u2, false);

        size_t c_idx = (size_t)row * (size_t)p.c_row_stride + (size_t)col * (size_t)p.c_col_stride;
        uint2 out_re, out_im;
        if (p.beta_kind == 0u) {
            out_re = p_re;
            out_im = is_diag ? uint2(0u, 0u) : p_im;
        } else {
            uint4 c0 = C_out[c_idx];
            if (p.beta_kind == 1u) {
                out_re = z2m_soft_f64_add_u2(p_re, c0.xy);
                out_im = is_diag ? c0.zw : z2m_soft_f64_add_u2(p_im, c0.zw);
            } else if (p.beta_kind == 2u) {
                out_re = z2m_soft_f64_add_u2(p_re, uint2(c0.x, c0.y ^ 0x80000000u));
                out_im = is_diag
                    ? uint2(c0.z, c0.w ^ 0x80000000u)
                    : z2m_soft_f64_add_u2(p_im, uint2(c0.z, c0.w ^ 0x80000000u));
            } else {
                uint2 b_u2 = uint2(p.beta_lo, p.beta_hi);
                out_re = z2m_soft_f64_add_u2(p_re, z2m_soft_f64_mul_u2(b_u2, c0.xy));
                out_im = is_diag
                    ? z2m_soft_f64_mul_u2(b_u2, c0.zw)
                    : z2m_soft_f64_add_u2(p_im, z2m_soft_f64_mul_u2(b_u2, c0.zw));
            }
        }
        C_out[c_idx] = uint4(out_re.x, out_re.y, out_im.x, out_im.y);
        out_nf = ((out_re.y & 0x7FF00000u) == 0x7FF00000u) || ((out_im.y & 0x7FF00000u) == 0x7FF00000u);
    }
    if (simd_any(out_nf) && simd_lane == 0u) {
        atomic_fetch_or_explicit(crt_out_nf, 1u, memory_order_relaxed);
    }
}

#else /* OZAKI_Z2M_CRT_LOW_S */

/* ============================================================================
 * Lazy Compile-Time Specialized Low-s 2M CRT & ZHERK Kernels (s = 8..14)
 * Compiled on-demand per s via preprocessor macro OZAKI_Z2M_CRT_LOW_S=<s>.
 * Zero mulhi, absorbed inv2/inv2r weights, scalar/vec2 register accumulators.
 * ============================================================================ */

#if OZAKI_Z2M_CRT_LOW_S == 8
/* Absorbed CRT constants for s=8 (4 limbs, 61.80 bits) */
#define OZ_LOWS_NL 4
#define OZ_LOWS_NW 2
constant constexpr uint kZ2mLowS_Wre[8][4] = {
    {34623u, 15822u, 49875u, 9160u},
    {39197u, 10857u, 8295u, 10331u},
    {59467u, 4808u, 39069u, 186u},
    {35262u, 53148u, 35915u, 12245u},
    {49300u, 32128u, 23814u, 5836u},
    {53621u, 51692u, 27751u, 11351u},
    {61698u, 27411u, 56239u, 7822u},
    {39731u, 46964u, 6529u, 7161u},
};
constant constexpr uint kZ2mLowS_Wim[8][4] = {
    {19330u, 52331u, 35401u, 11938u},
    {19080u, 21805u, 40393u, 6357u},
    {50529u, 22998u, 14682u, 8521u},
    {25681u, 25695u, 6739u, 13470u},
    {63126u, 47766u, 29752u, 12645u},
    {47094u, 11243u, 9306u, 12002u},
    {42167u, 11381u, 16666u, 7306u},
    {51929u, 25959u, 10853u, 6374u},
};
constant constexpr float kZ2mLowS_Qre[8] = {
    0x1.494b6cp-1f, 0x1.735d64p-1f, 0x1.ad466ep-7f, 0x1.b82e56p-1f,
    0x1.a3971ap-2f, 0x1.980a66p-1f, 0x1.1933bcp-1f, 0x1.016a14p-1f,
};
constant constexpr float kZ2mLowS_Qim[8] = {
    0x1.ad252ep-1f, 0x1.c9107cp-2f, 0x1.324e40p-1f, 0x1.e432f8p-1f,
    0x1.c68e5cp-1f, 0x1.af6e74p-1f, 0x1.06a1d2p-1f, 0x1.ca4110p-2f,
};
constant constexpr int kZ2mLowS_M[4] = {61021, 39399, 33152, 14243};
constant constexpr uint32_t kZ2mLowS_M32[2] = {0x99e7ee5du, 0x37a38180u};
constant constexpr uint32_t kZ2mLowS_H32[2] = {0x4cf3f72eu, 0x1bd1c0c0u};
#elif OZAKI_Z2M_CRT_LOW_S == 9
/* Absorbed CRT constants for s=9 (5 limbs, 69.23 bits) */
#define OZ_LOWS_NL 5
#define OZ_LOWS_NW 3
constant constexpr uint kZ2mLowS_Wre[9][5] = {
    {42149u, 15091u, 45106u, 31410u, 34u},
    {17307u, 22607u, 449u, 49705u, 32u},
    {1046u, 49692u, 33607u, 28435u, 15u},
    {24591u, 50459u, 54299u, 6087u, 29u},
    {29051u, 59831u, 63889u, 14318u, 4u},
    {54169u, 34564u, 6829u, 25198u, 25u},
    {7518u, 41459u, 60854u, 47672u, 2u},
    {62991u, 57930u, 60373u, 35171u, 30u},
    {52676u, 64021u, 56920u, 10886u, 32u},
};
constant constexpr uint kZ2mLowS_Wim[9][5] = {
    {42179u, 43375u, 23017u, 45948u, 11u},
    {55611u, 54207u, 38008u, 17482u, 17u},
    {57370u, 10909u, 52450u, 62614u, 2u},
    {33070u, 62014u, 23584u, 15874u, 28u},
    {9220u, 53250u, 56674u, 26650u, 15u},
    {15900u, 44821u, 45458u, 40171u, 20u},
    {12888u, 52348u, 57510u, 44275u, 4u},
    {2675u, 20529u, 48544u, 25981u, 21u},
    {20797u, 20705u, 4538u, 5364u, 21u},
};
constant constexpr float kZ2mLowS_Qre[9] = {
    0x1.d582a8p-1f, 0x1.be13c6p-1f, 0x1.a454f6p-2f, 0x1.8c29b4p-1f, 0x1.cb8d1cp-4f,
    0x1.59aa3cp-1f, 0x1.291e82p-4f, 0x1.9fd2bep-1f, 0x1.b602f6p-1f,
};
constant constexpr float kZ2mLowS_Qim[9] = {
    0x1.3eac16p-2f, 0x1.d63fbap-2f, 0x1.41f4d2p-4f, 0x1.809446p-1f, 0x1.a3971ap-2f,
    0x1.18b0bcp-1f, 0x1.fd58dep-4f, 0x1.235bf0p-1f, 0x1.1f133cp-1f,
};
constant constexpr int kZ2mLowS_M[5] = {5337, 444, 33768, 39294, 37};
constant constexpr uint32_t kZ2mLowS_M32[3] = {0x01bc14d9u, 0x997e83e8u, 0x00000025u};
constant constexpr uint32_t kZ2mLowS_H32[3] = {0x00de0a6cu, 0xccbf41f4u, 0x00000012u};
#elif OZAKI_Z2M_CRT_LOW_S == 10
/* Absorbed CRT constants for s=10 (5 limbs, 76.53 bits) */
#define OZ_LOWS_NL 5
#define OZ_LOWS_NW 3
constant constexpr uint kZ2mLowS_Wre[10][5] = {
    {43871u, 47953u, 53570u, 55620u, 2816u},
    {64939u, 21018u, 13378u, 6483u, 5447u},
    {5121u, 28120u, 34304u, 51968u, 3737u},
    {62180u, 26222u, 48996u, 55997u, 3525u},
    {47645u, 44920u, 46818u, 37445u, 4290u},
    {28345u, 48775u, 38829u, 37438u, 1228u},
    {20775u, 26104u, 10015u, 31505u, 4251u},
    {29707u, 33250u, 21302u, 45787u, 3489u},
    {16178u, 11808u, 21385u, 10074u, 1160u},
    {29899u, 29753u, 34232u, 11292u, 2519u},
};
constant constexpr uint kZ2mLowS_Wim[10][5] = {
    {33227u, 9813u, 29482u, 57105u, 2718u},
    {348u, 49511u, 11169u, 26879u, 5168u},
    {3369u, 28229u, 58682u, 22236u, 1469u},
    {18781u, 28008u, 61817u, 53272u, 2697u},
    {38488u, 39227u, 41603u, 62830u, 4376u},
    {19745u, 50594u, 25690u, 26712u, 509u},
    {43648u, 32996u, 30439u, 2137u, 3915u},
    {53291u, 8282u, 37473u, 22731u, 4533u},
    {53680u, 39800u, 14770u, 56628u, 1637u},
    {42696u, 3552u, 8000u, 52212u, 300u},
};
constant constexpr float kZ2mLowS_Qre[10] = {
    0x1.e8a176p-2f, 0x1.d87244p-1f, 0x1.443130p-1f, 0x1.31cf5ap-1f, 0x1.7422f8p-1f, 0x1.aa3bc6p-3f,
    0x1.70bf02p-1f, 0x1.2eac8ep-1f, 0x1.927f42p-3f, 0x1.b4fe5ep-2f,
};
constant constexpr float kZ2mLowS_Qim[10] = {
    0x1.d7a286p-2f, 0x1.c04652p-1f, 0x1.fdc3a2p-3f, 0x1.d3fb5ep-2f, 0x1.7ba118p-1f, 0x1.617640p-4f,
    0x1.539094p-1f, 0x1.893180p-1f, 0x1.1c1d98p-2f, 0x1.a16d40p-5f,
};
constant constexpr int kZ2mLowS_M[5] = {51477, 4184, 58697, 8854, 5903};
constant constexpr uint32_t kZ2mLowS_M32[3] = {0x1058c915u, 0x2296e549u, 0x0000170fu};
constant constexpr uint32_t kZ2mLowS_H32[3] = {0x882c648au, 0x914b72a4u, 0x00000b87u};
#elif OZAKI_Z2M_CRT_LOW_S == 11
/* Absorbed CRT constants for s=11 (6 limbs, 83.75 bits) */
#define OZ_LOWS_NL 6
#define OZ_LOWS_NW 3
constant constexpr uint kZ2mLowS_Wre[11][6] = {
    {62035u, 1997u, 3977u, 46717u, 18721u, 3u},
    {40054u, 25357u, 19039u, 61266u, 41956u, 8u},
    {31931u, 43592u, 63335u, 57173u, 29042u, 7u},
    {967u, 56937u, 22772u, 63052u, 8225u, 2u},
    {47645u, 44920u, 46818u, 37445u, 4290u, 0u},
    {64019u, 1552u, 45623u, 63856u, 18825u, 10u},
    {53434u, 55397u, 27678u, 27953u, 45573u, 0u},
    {13468u, 33481u, 40052u, 49143u, 49399u, 12u},
    {58137u, 57840u, 11692u, 41942u, 558u, 1u},
    {18637u, 16009u, 51850u, 43013u, 1805u, 11u},
    {46282u, 11210u, 29620u, 38922u, 4098u, 3u},
};
constant constexpr uint kZ2mLowS_Wim[11][6] = {
    {65232u, 18259u, 22054u, 32243u, 29828u, 4u},
    {45540u, 25976u, 20816u, 30284u, 29270u, 9u},
    {1843u, 45122u, 43826u, 38048u, 55688u, 8u},
    {54673u, 53270u, 33283u, 21258u, 3187u, 9u},
    {50585u, 38037u, 38704u, 55580u, 21372u, 11u},
    {47209u, 21377u, 14277u, 53228u, 40026u, 3u},
    {9027u, 6698u, 3038u, 7294u, 51028u, 10u},
    {51111u, 4328u, 63062u, 17232u, 44540u, 12u},
    {18623u, 65140u, 58022u, 47577u, 17430u, 13u},
    {59116u, 33076u, 44413u, 52016u, 21996u, 13u},
    {21179u, 8600u, 5072u, 21066u, 57716u, 12u},
};
constant constexpr float kZ2mLowS_Qre[11] = {
    0x1.f560aap-3f, 0x1.499d1ep-1f, 0x1.1bf296p-1f, 0x1.44580ap-3f, 0x1.3fb014p-8f, 0x1.88725ap-1f,
    0x1.a874bap-5f, 0x1.e68a9cp-1f, 0x1.33cabap-4f, 0x1.a4b01ap-1f, 0x1.d35430p-3f,
};
constant constexpr float kZ2mLowS_Qim[11] = {
    0x1.53eac2p-2f, 0x1.6860b0p-1f, 0x1.519b64p-1f, 0x1.5931d0p-1f, 0x1.b013fcp-1f, 0x1.137e0cp-2f,
    0x1.9b3114p-1f, 0x1.e3b674p-1f, 0x1.fa14b8p-1f, 0x1.fcbd26p-1f, 0x1.eb61eep-1f,
};
constant constexpr int kZ2mLowS_M[6] = {2361, 33709, 29574, 8659, 27599, 13};
constant constexpr uint32_t kZ2mLowS_M32[3] = {0x83ad0939u, 0x21d37386u, 0x000d6bcfu};
constant constexpr uint32_t kZ2mLowS_H32[3] = {0x41d6849cu, 0x90e9b9c3u, 0x0006b5e7u};
#elif OZAKI_Z2M_CRT_LOW_S == 12
/* Absorbed CRT constants for s=12 (6 limbs, 90.84 bits) */
#define OZ_LOWS_NL 6
#define OZ_LOWS_NW 3
constant constexpr uint kZ2mLowS_Wre[12][6] = {
    {13598u, 2166u, 56045u, 22117u, 1651u, 473u},
    {56581u, 64712u, 29452u, 56346u, 38542u, 102u},
    {1810u, 24940u, 48201u, 55993u, 49813u, 208u},
    {26938u, 34520u, 20412u, 27234u, 49672u, 149u},
    {52367u, 46802u, 40431u, 54764u, 59488u, 26u},
    {50997u, 48604u, 17020u, 38077u, 22526u, 681u},
    {52789u, 35199u, 57531u, 25791u, 42541u, 1114u},
    {63049u, 20474u, 5757u, 34384u, 39157u, 294u},
    {55703u, 30282u, 53625u, 11441u, 21807u, 1477u},
    {16203u, 53987u, 28246u, 12513u, 23054u, 1487u},
    {27966u, 30031u, 31286u, 15503u, 31793u, 271u},
    {25971u, 43119u, 63175u, 29717u, 41446u, 147u},
};
constant constexpr uint kZ2mLowS_Wim[12][6] = {
    {40977u, 54187u, 18305u, 9023u, 12949u, 984u},
    {54984u, 29740u, 8042u, 64922u, 8594u, 63u},
    {13575u, 23210u, 1062u, 59505u, 45923u, 1565u},
    {15680u, 57203u, 7041u, 31297u, 30977u, 532u},
    {23969u, 40256u, 5381u, 23701u, 42430u, 977u},
    {47136u, 27528u, 20248u, 31387u, 23338u, 1493u},
    {34925u, 55968u, 6648u, 15171u, 10250u, 1648u},
    {30361u, 61127u, 41124u, 28849u, 27947u, 1757u},
    {53393u, 26289u, 7205u, 44236u, 35169u, 1328u},
    {39011u, 44537u, 58159u, 258u, 8436u, 644u},
    {50655u, 7054u, 50059u, 20084u, 33913u, 925u},
    {9444u, 3764u, 52762u, 34637u, 44860u, 53u},
};
constant constexpr float kZ2mLowS_Qre[12] = {
    0x1.076f8ap-2f, 0x1.c9107cp-5f, 0x1.d10c4cp-4f, 0x1.4d9c62p-4f, 0x1.df881ep-7f, 0x1.7b73a8p-2f,
    0x1.366228p-1f, 0x1.4821f2p-3f, 0x1.9b6030p-1f, 0x1.9e2a66p-1f, 0x1.2e63a6p-3f, 0x1.48e03cp-4f,
};
constant constexpr float kZ2mLowS_Qim[12] = {
    0x1.120ee0p-1f, 0x1.194538p-5f, 0x1.b3fb88p-1f, 0x1.288b02p-2f, 0x1.103bf2p-1f, 0x1.9fd66ap-1f,
    0x1.caf168p-1f, 0x1.e95ec4p-1f, 0x1.71f134p-1f, 0x1.66b9e2p-2f, 0x1.01b7d6p-1f, 0x1.de5d6ep-6f,
};
constant constexpr int kZ2mLowS_M[6] = {61313, 30617, 54012, 6696, 45529, 1838};
constant constexpr uint32_t kZ2mLowS_M32[3] = {0x7799ef81u, 0x1a28d2fcu, 0x072eb1d9u};
constant constexpr uint32_t kZ2mLowS_H32[3] = {0x3bccf7c0u, 0x8d14697eu, 0x039758ecu};
#elif OZAKI_Z2M_CRT_LOW_S == 13
/* Absorbed CRT constants for s=13 (7 limbs, 97.66 bits) */
#define OZ_LOWS_NL 7
#define OZ_LOWS_NW 4
constant constexpr uint kZ2mLowS_Wre[13][7] = {
    {34872u, 11800u, 18577u, 65163u, 5759u, 48279u, 0u},
    {48612u, 24296u, 48829u, 37184u, 38431u, 43706u, 2u},
    {10415u, 60892u, 41698u, 53593u, 59437u, 53530u, 0u},
    {23192u, 29022u, 51312u, 1375u, 4032u, 41915u, 2u},
    {35952u, 2086u, 36761u, 48996u, 19363u, 47308u, 2u},
    {23627u, 1303u, 25647u, 54335u, 41126u, 41132u, 0u},
    {40597u, 25401u, 65384u, 13326u, 22423u, 46557u, 2u},
    {48666u, 10159u, 55391u, 52538u, 56998u, 18156u, 2u},
    {13632u, 40434u, 39912u, 23867u, 53492u, 11327u, 1u},
    {42018u, 30771u, 8739u, 5313u, 51926u, 30381u, 2u},
    {13583u, 19716u, 15384u, 33658u, 49634u, 18133u, 2u},
    {43340u, 15603u, 20621u, 35911u, 30304u, 32719u, 2u},
    {40198u, 52635u, 61930u, 40180u, 11030u, 11032u, 0u},
};
constant constexpr uint kZ2mLowS_Wim[13][7] = {
    {47391u, 24086u, 53584u, 37242u, 60532u, 26725u, 0u},
    {57175u, 30257u, 31797u, 34302u, 36171u, 27643u, 0u},
    {7479u, 51079u, 37756u, 53272u, 3096u, 24287u, 1u},
    {32890u, 63571u, 59572u, 26496u, 50225u, 41640u, 1u},
    {36956u, 11706u, 46389u, 25597u, 41671u, 43924u, 1u},
    {7097u, 6545u, 59840u, 2199u, 47454u, 47460u, 0u},
    {7873u, 6435u, 21712u, 53416u, 33606u, 25026u, 2u},
    {62272u, 10042u, 50459u, 27881u, 34110u, 7930u, 1u},
    {59966u, 27840u, 12934u, 17913u, 52363u, 18533u, 1u},
    {56062u, 19253u, 9168u, 50001u, 58073u, 50288u, 0u},
    {57228u, 8605u, 55788u, 59297u, 51106u, 18130u, 1u},
    {5698u, 63802u, 18125u, 8779u, 64756u, 41818u, 2u},
    {33943u, 48852u, 62638u, 22954u, 64129u, 42289u, 0u},
};
constant constexpr float kZ2mLowS_Qre[13] = {
    0x1.dbe242p-3f, 0x1.aeb1fep-1f, 0x1.07d348p-2f, 0x1.aa47d2p-1f, 0x1.b7921cp-1f, 0x1.95710ep-3f,
    0x1.b5b860p-1f, 0x1.6fbc1cp-1f, 0x1.7ad220p-2f, 0x1.8ddc20p-1f, 0x1.6fad88p-1f, 0x1.939ed6p-1f,
    0x1.b2f934p-5f,
};
constant constexpr float kZ2mLowS_Qim[13] = {
    0x1.076f8ap-3f, 0x1.107b0ep-3f, 0x1.bab0a0p-2f, 0x1.081bcep-1f, 0x1.0dbc90p-1f, 0x1.d3d138p-3f,
    0x1.80a9c8p-1f, 0x1.6a13cep-2f, 0x1.9e55d4p-2f, 0x1.efb1bcp-3f, 0x1.9c5958p-2f, 0x1.aa0b36p-1f,
    0x1.a0d97cp-3f,
};
constant constexpr int kZ2mLowS_M[7] = {47089, 51954, 8560, 35845, 32980, 11164, 3};
constant constexpr uint32_t kZ2mLowS_M32[4] = {0xcaf2b7f1u, 0x8c052170u, 0x2b9c80d4u, 0x00000003u};
constant constexpr uint32_t kZ2mLowS_H32[4] = {0x65795bf8u, 0x460290b8u, 0x95ce406au, 0x00000001u};
#elif OZAKI_Z2M_CRT_LOW_S == 14
/* Absorbed CRT constants for s=14 (7 limbs, 104.43 bits) */
#define OZ_LOWS_NL 7
#define OZ_LOWS_NW 4
constant constexpr uint kZ2mLowS_Wre[14][7] = {
    {14002u, 51903u, 44549u, 14096u, 11286u, 10876u, 83u},
    {15604u, 3604u, 54730u, 20882u, 41832u, 25730u, 53u},
    {9455u, 43658u, 65301u, 53921u, 7504u, 47163u, 203u},
    {46508u, 2306u, 49523u, 63246u, 21885u, 62229u, 268u},
    {32569u, 38536u, 12239u, 27949u, 5512u, 57909u, 284u},
    {4700u, 11873u, 46009u, 57576u, 15372u, 16345u, 105u},
    {23133u, 30589u, 26401u, 38272u, 37726u, 63969u, 230u},
    {35088u, 21817u, 5187u, 55028u, 9741u, 60800u, 274u},
    {52972u, 15447u, 46974u, 28517u, 10911u, 37446u, 343u},
    {5124u, 3609u, 25861u, 11467u, 52351u, 52710u, 8u},
    {20875u, 56807u, 4743u, 21678u, 62387u, 32643u, 192u},
    {54518u, 59164u, 64295u, 1474u, 46033u, 6924u, 237u},
    {45547u, 53723u, 56900u, 39428u, 55063u, 12926u, 168u},
    {58747u, 5828u, 40434u, 34012u, 41907u, 21321u, 136u},
};
constant constexpr uint kZ2mLowS_Wim[14][7] = {
    {27984u, 58807u, 20211u, 7880u, 41580u, 31522u, 206u},
    {17858u, 56779u, 794u, 19081u, 9142u, 1405u, 86u},
    {63323u, 3670u, 41868u, 33305u, 24351u, 26625u, 318u},
    {33873u, 16804u, 12029u, 15597u, 32548u, 47888u, 226u},
    {46191u, 19264u, 30138u, 2389u, 23144u, 5514u, 214u},
    {38665u, 34154u, 23807u, 51762u, 64457u, 23116u, 254u},
    {61774u, 54095u, 31433u, 44677u, 20605u, 14749u, 297u},
    {60832u, 16959u, 20327u, 61142u, 54514u, 31146u, 305u},
    {55120u, 4136u, 47758u, 40697u, 62990u, 52470u, 159u},
    {8493u, 56986u, 12408u, 47088u, 31894u, 3172u, 99u},
    {62577u, 9693u, 50758u, 58545u, 29603u, 20025u, 169u},
    {33380u, 19405u, 58850u, 15261u, 13248u, 57780u, 211u},
    {8227u, 65251u, 57898u, 60208u, 14746u, 38824u, 241u},
    {57787u, 54130u, 64036u, 34340u, 55510u, 14953u, 339u},
};
constant constexpr float kZ2mLowS_Qre[14] = {
    0x1.ece132p-3f, 0x1.3c6de0p-3f, 0x1.2dd586p-1f, 0x1.8e7acap-1f, 0x1.a6167ap-1f, 0x1.37e0d0p-2f,
    0x1.5637b6p-1f, 0x1.975646p-1f, 0x1.fd0a5cp-1f, 0x1.a16d40p-6f, 0x1.1d3544p-1f, 0x1.5f4c9cp-1f,
    0x1.f26836p-2f, 0x1.93f69cp-2f,
};
constant constexpr float kZ2mLowS_Qim[14] = {
    0x1.31ece2p-1f, 0x1.fdcd76p-3f, 0x1.d7c166p-1f, 0x1.4fed78p-1f, 0x1.3d30b4p-1f, 0x1.78da50p-1f,
    0x1.b85f80p-1f, 0x1.c498c0p-1f, 0x1.d986a8p-2f, 0x1.2580d0p-2f, 0x1.f5b0f8p-2f, 0x1.39ed50p-1f,
    0x1.65f268p-1f, 0x1.f69b02p-1f,
};
constant constexpr int kZ2mLowS_M[7] = {20893, 26968, 15622, 40495, 55935, 37282, 345};
constant constexpr uint32_t kZ2mLowS_M32[4] = {0x6958519du, 0x9e2f3d06u, 0x91a2da7fu, 0x00000159u};
constant constexpr uint32_t kZ2mLowS_H32[4] = {0x34ac28ceu, 0xcf179e83u, 0xc8d16d3fu, 0x000000acu};
#else
#error "OZAKI_Z2M_CRT_LOW_S must be in 8..14"
#endif

inline void z2m_crt_const_finish_raw_lows(
    uint p0, uint p1, uint p2, uint p3,
#if OZ_LOWS_NL >= 5
    uint p4,
#endif
#if OZ_LOWS_NL >= 6
    uint p5,
#endif
#if OZ_LOWS_NL >= 7
    uint p6,
#endif
    float approx,
    thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2, thread uint32_t &m3,
    thread int &sign)
{
    int q = int(floor(approx + 0.5f));
    int d0 = int(p0) - q * kZ2mLowS_M[0]; uint32_t a0 = uint32_t(d0) & 0xFFFFu; int c = d0 >> 16;
    int d1 = int(p1) + c - q * kZ2mLowS_M[1]; uint32_t a1 = uint32_t(d1) & 0xFFFFu; c = d1 >> 16;
    int d2 = int(p2) + c - q * kZ2mLowS_M[2]; uint32_t a2 = uint32_t(d2) & 0xFFFFu; c = d2 >> 16;
    int d3 = int(p3) + c - q * kZ2mLowS_M[3]; uint32_t a3 = uint32_t(d3) & 0xFFFFu; c = d3 >> 16;
#if OZ_LOWS_NL == 4
    m0 = a0 | (a1 << 16);
    m1 = a2 | (a3 << 16);
    m2 = 0u;
    m3 = 0u;
    sign = c < 0;
    if (sign) {
        uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0;
        m1 = (~m1) + (uint32_t)(n0 >> 32);
    }
    bool gt_half = (m1 != kZ2mLowS_H32[1]) ? (m1 > kZ2mLowS_H32[1]) : (m0 > kZ2mLowS_H32[0]);
    if (gt_half) {
        uint64_t s0 = (uint64_t)kZ2mLowS_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0;
        uint64_t s1 = (uint64_t)kZ2mLowS_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1;
        sign ^= 1;
    }
#elif OZ_LOWS_NL == 5
    int d4 = int(p4) + c - q * kZ2mLowS_M[4]; uint32_t a4 = uint32_t(d4) & 0xFFFFu; c = d4 >> 16;
    m0 = a0 | (a1 << 16);
    m1 = a2 | (a3 << 16);
    m2 = a4;
    m3 = 0u;
    sign = c < 0;
    if (sign) {
        uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0;
        uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1;
        m2 = ((~m2) + (uint32_t)(n1 >> 32)) & 0xFFFFu;
    }
    bool gt_half = (m2 != kZ2mLowS_H32[2]) ? (m2 > kZ2mLowS_H32[2])
                 : ((m1 != kZ2mLowS_H32[1]) ? (m1 > kZ2mLowS_H32[1]) : (m0 > kZ2mLowS_H32[0]));
    if (gt_half) {
        uint64_t s0 = (uint64_t)kZ2mLowS_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0;
        uint64_t s1 = (uint64_t)kZ2mLowS_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1;
        uint64_t s2 = (uint64_t)kZ2mLowS_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2;
        sign ^= 1;
    }
#elif OZ_LOWS_NL == 6
    int d4 = int(p4) + c - q * kZ2mLowS_M[4]; uint32_t a4 = uint32_t(d4) & 0xFFFFu; c = d4 >> 16;
    int d5 = int(p5) + c - q * kZ2mLowS_M[5]; uint32_t a5 = uint32_t(d5) & 0xFFFFu; c = d5 >> 16;
    m0 = a0 | (a1 << 16);
    m1 = a2 | (a3 << 16);
    m2 = a4 | (a5 << 16);
    m3 = 0u;
    sign = c < 0;
    if (sign) {
        uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0;
        uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1;
        m2 = (~m2) + (uint32_t)(n1 >> 32);
    }
    bool gt_half = (m2 != kZ2mLowS_H32[2]) ? (m2 > kZ2mLowS_H32[2])
                 : ((m1 != kZ2mLowS_H32[1]) ? (m1 > kZ2mLowS_H32[1]) : (m0 > kZ2mLowS_H32[0]));
    if (gt_half) {
        uint64_t s0 = (uint64_t)kZ2mLowS_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0;
        uint64_t s1 = (uint64_t)kZ2mLowS_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1;
        uint64_t s2 = (uint64_t)kZ2mLowS_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2;
        sign ^= 1;
    }
#else /* OZ_LOWS_NL == 7 */
    int d4 = int(p4) + c - q * kZ2mLowS_M[4]; uint32_t a4 = uint32_t(d4) & 0xFFFFu; c = d4 >> 16;
    int d5 = int(p5) + c - q * kZ2mLowS_M[5]; uint32_t a5 = uint32_t(d5) & 0xFFFFu; c = d5 >> 16;
    int d6 = int(p6) + c - q * kZ2mLowS_M[6]; uint32_t a6 = uint32_t(d6) & 0xFFFFu; c = d6 >> 16;
    m0 = a0 | (a1 << 16);
    m1 = a2 | (a3 << 16);
    m2 = a4 | (a5 << 16);
    m3 = a6;
    sign = c < 0;
    if (sign) {
        uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0;
        uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1;
        uint64_t n2 = (uint64_t)(~m2) + (n1 >> 32); m2 = (uint32_t)n2;
        m3 = ((~m3) + (uint32_t)(n2 >> 32)) & 0xFFFFu;
    }
    bool gt_half = (m3 != kZ2mLowS_H32[3]) ? (m3 > kZ2mLowS_H32[3])
                 : ((m2 != kZ2mLowS_H32[2]) ? (m2 > kZ2mLowS_H32[2])
                 : ((m1 != kZ2mLowS_H32[1]) ? (m1 > kZ2mLowS_H32[1]) : (m0 > kZ2mLowS_H32[0])));
    if (gt_half) {
        uint64_t s0 = (uint64_t)kZ2mLowS_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0;
        uint64_t s1 = (uint64_t)kZ2mLowS_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1;
        uint64_t s2 = (uint64_t)kZ2mLowS_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2;
        uint64_t s3 = (uint64_t)kZ2mLowS_M32[3] - (uint64_t)m3 - (s2 >> 63); m3 = (uint32_t)s3;
        sign ^= 1;
    }
#endif
}

inline uint2 z2m_crt_lows_pack_f64(
    int sign, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, int scale)
{
#if OZ_LOWS_NW == 2
    (void)m2; (void)m3;
    return z2m_u32x3_to_f64_rne_u2(sign, m0, m1, 0u, scale);
#elif OZ_LOWS_NW == 3
    (void)m3;
    return z2m_u32x3_to_f64_rne_u2(sign, m0, m1, m2, scale);
#else
    return z2m_u32x4_to_f64_rne_u2(sign, m0, m1, m2, m3, scale);
#endif
}

inline uint2 z2m_crt_const_finish_lows(
    uint p0, uint p1, uint p2, uint p3,
#if OZ_LOWS_NL >= 5
    uint p4,
#endif
#if OZ_LOWS_NL >= 6
    uint p5,
#endif
#if OZ_LOWS_NL >= 7
    uint p6,
#endif
    float approx, int scale)
{
    uint32_t m0, m1, m2, m3;
    int sign;
    z2m_crt_const_finish_raw_lows(
        p0, p1, p2, p3,
#if OZ_LOWS_NL >= 5
        p4,
#endif
#if OZ_LOWS_NL >= 6
        p5,
#endif
#if OZ_LOWS_NL >= 7
        p6,
#endif
        approx, m0, m1, m2, m3, sign);
    return z2m_crt_lows_pack_f64(sign, m0, m1, m2, m3, scale);
}

inline void crt_limb16_z2m_fast_vec2_lows_impl(
    device const uint8_t *C_rem, device const int32_t *mu_A, device const int32_t *nu_B,
    device uint4 *C_out, constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    uint2 gid)
{
    int col2 = (int)gid.x;
    int row  = (int)gid.y;
    int n2   = p.N >> 1;
    if (row >= p.M || col2 >= n2) return;

    device const uchar2 *C_rem2 = reinterpret_cast<device const uchar2 *>(C_rem);
    device const int2   *nu_B2  = reinterpret_cast<device const int2 *>(nu_B);
    size_t ps2  = (size_t)p.M * (size_t)n2;
    size_t idx2 = (size_t)row * (size_t)n2 + (size_t)col2;

    uint2 pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u;
    uint2 pim0 = 0u, pim1 = 0u, pim2 = 0u, pim3 = 0u;
#if OZ_LOWS_NL >= 5
    uint2 pre4 = 0u, pim4 = 0u;
#endif
#if OZ_LOWS_NL >= 6
    uint2 pre5 = 0u, pim5 = 0u;
#endif
#if OZ_LOWS_NL >= 7
    uint2 pre6 = 0u, pim6 = 0u;
#endif
    float2 apre = float2(0.0f), apim = float2(0.0f);

    #pragma unroll
    for (int t = 0; t < OZAKI_Z2M_CRT_LOW_S; ++t) {
        uint2 cp  = uint2(C_rem2[(size_t)(2 * t)     * ps2 + idx2]);
        uint2 cm  = uint2(C_rem2[(size_t)(2 * t + 1) * ps2 + idx2]);
        uint2 spm = cp + cm;
        uint2 dpm = cp + (uint)kZ2mEncMi18[t] - cm;
        pre0 += spm * kZ2mLowS_Wre[t][0]; pim0 += dpm * kZ2mLowS_Wim[t][0];
        pre1 += spm * kZ2mLowS_Wre[t][1]; pim1 += dpm * kZ2mLowS_Wim[t][1];
        pre2 += spm * kZ2mLowS_Wre[t][2]; pim2 += dpm * kZ2mLowS_Wim[t][2];
        pre3 += spm * kZ2mLowS_Wre[t][3]; pim3 += dpm * kZ2mLowS_Wim[t][3];
#if OZ_LOWS_NL >= 5
        pre4 += spm * kZ2mLowS_Wre[t][4]; pim4 += dpm * kZ2mLowS_Wim[t][4];
#endif
#if OZ_LOWS_NL >= 6
        pre5 += spm * kZ2mLowS_Wre[t][5]; pim5 += dpm * kZ2mLowS_Wim[t][5];
#endif
#if OZ_LOWS_NL >= 7
        pre6 += spm * kZ2mLowS_Wre[t][6]; pim6 += dpm * kZ2mLowS_Wim[t][6];
#endif
        apre = fma(float2(spm), kZ2mLowS_Qre[t], apre);
        apim = fma(float2(dpm), kZ2mLowS_Qim[t], apim);
    }

    int mu = mu_A[row];
    int2 nu2 = nu_B2[col2];
    int sc0 = z2m_clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.x));
    int sc1 = z2m_clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.y));
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)(col2 << 1);

    uint2 r0_re = z2m_crt_const_finish_lows(
        pre0.x, pre1.x, pre2.x, pre3.x,
#if OZ_LOWS_NL >= 5
        pre4.x,
#endif
#if OZ_LOWS_NL >= 6
        pre5.x,
#endif
#if OZ_LOWS_NL >= 7
        pre6.x,
#endif
        apre.x, sc0);
    uint2 r0_im = z2m_crt_const_finish_lows(
        pim0.x, pim1.x, pim2.x, pim3.x,
#if OZ_LOWS_NL >= 5
        pim4.x,
#endif
#if OZ_LOWS_NL >= 6
        pim5.x,
#endif
#if OZ_LOWS_NL >= 7
        pim6.x,
#endif
        apim.x, sc0);
    C_out[c_base] = uint4(r0_re.x, r0_re.y, r0_im.x, r0_im.y);

    uint2 r1_re = z2m_crt_const_finish_lows(
        pre0.y, pre1.y, pre2.y, pre3.y,
#if OZ_LOWS_NL >= 5
        pre4.y,
#endif
#if OZ_LOWS_NL >= 6
        pre5.y,
#endif
#if OZ_LOWS_NL >= 7
        pre6.y,
#endif
        apre.y, sc1);
    uint2 r1_im = z2m_crt_const_finish_lows(
        pim0.y, pim1.y, pim2.y, pim3.y,
#if OZ_LOWS_NL >= 5
        pim4.y,
#endif
#if OZ_LOWS_NL >= 6
        pim5.y,
#endif
#if OZ_LOWS_NL >= 7
        pim6.y,
#endif
        apim.y, sc1);
    C_out[c_base + 1u] = uint4(r1_re.x, r1_re.y, r1_im.x, r1_im.y);
}

inline void crt_limb16_z2m_epilogue_lows_impl(
    device const uint8_t *C_rem, device const int32_t *mu_A, device const int32_t *nu_B,
    device uint4 *C_out, constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    uint2 gid)
{
    int col = (int)gid.x, row = (int)gid.y;
    if (row >= p.M || col >= p.N) return;
    size_t ps = (size_t)p.M * (size_t)p.N;
    size_t idx = (size_t)row * (size_t)p.N + (size_t)col;
    uint pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u;
    uint pim0 = 0u, pim1 = 0u, pim2 = 0u, pim3 = 0u;
#if OZ_LOWS_NL >= 5
    uint pre4 = 0u, pim4 = 0u;
#endif
#if OZ_LOWS_NL >= 6
    uint pre5 = 0u, pim5 = 0u;
#endif
#if OZ_LOWS_NL >= 7
    uint pre6 = 0u, pim6 = 0u;
#endif
    float apre = 0.0f, apim = 0.0f;
    #pragma unroll
    for (int t = 0; t < OZAKI_Z2M_CRT_LOW_S; ++t) {
        uint cp = (uint)C_rem[(size_t)(2 * t) * ps + idx];
        uint cm = (uint)C_rem[(size_t)(2 * t + 1) * ps + idx];
        uint spm = cp + cm;
        uint dpm = cp + (uint)kZ2mEncMi18[t] - cm;
        pre0 += spm * kZ2mLowS_Wre[t][0]; pim0 += dpm * kZ2mLowS_Wim[t][0];
        pre1 += spm * kZ2mLowS_Wre[t][1]; pim1 += dpm * kZ2mLowS_Wim[t][1];
        pre2 += spm * kZ2mLowS_Wre[t][2]; pim2 += dpm * kZ2mLowS_Wim[t][2];
        pre3 += spm * kZ2mLowS_Wre[t][3]; pim3 += dpm * kZ2mLowS_Wim[t][3];
#if OZ_LOWS_NL >= 5
        pre4 += spm * kZ2mLowS_Wre[t][4]; pim4 += dpm * kZ2mLowS_Wim[t][4];
#endif
#if OZ_LOWS_NL >= 6
        pre5 += spm * kZ2mLowS_Wre[t][5]; pim5 += dpm * kZ2mLowS_Wim[t][5];
#endif
#if OZ_LOWS_NL >= 7
        pre6 += spm * kZ2mLowS_Wre[t][6]; pim6 += dpm * kZ2mLowS_Wim[t][6];
#endif
        apre = fma(float(spm), kZ2mLowS_Qre[t], apre);
        apim = fma(float(dpm), kZ2mLowS_Qim[t], apim);
    }
    uint32_t mr0, mr1, mr2, mr3, mi0, mi1, mi2, mi3;
    int sign_r = 0, sign_i = 0;
    z2m_crt_const_finish_raw_lows(
        pre0, pre1, pre2, pre3,
#if OZ_LOWS_NL >= 5
        pre4,
#endif
#if OZ_LOWS_NL >= 6
        pre5,
#endif
#if OZ_LOWS_NL >= 7
        pre6,
#endif
        apre, mr0, mr1, mr2, mr3, sign_r);
    z2m_crt_const_finish_raw_lows(
        pim0, pim1, pim2, pim3,
#if OZ_LOWS_NL >= 5
        pim4,
#endif
#if OZ_LOWS_NL >= 6
        pim5,
#endif
#if OZ_LOWS_NL >= 7
        pim6,
#endif
        apim, mi0, mi1, mi2, mi3, sign_i);
    int64_t scale64 = -((int64_t)mu_A[row] + (int64_t)nu_B[col]);
    z2m_apply_epilogue_u32x5_write(
        sign_r, mr0, mr1, mr2, mr3, 0u, sign_i, mi0, mi1, mi2, mi3, 0u, scale64, row, col, C_out, ep);
}

inline void crt_limb16_z2m_ep_pow2_lows_impl(
    device const uint8_t *C_rem, device const int32_t *mu_A, device const int32_t *nu_B,
    device uint4 *C_out, constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    device atomic_uint *crt_out_nf, uint2 gid, uint simd_lane)
{
    int col = (int)gid.x, row = (int)gid.y;
    bool out_nf = false;
    if (row < p.M && col < p.N) {
        size_t ps = (size_t)p.M * (size_t)p.N;
        size_t idx = (size_t)row * (size_t)p.N + (size_t)col;
        uint pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u;
        uint pim0 = 0u, pim1 = 0u, pim2 = 0u, pim3 = 0u;
#if OZ_LOWS_NL >= 5
        uint pre4 = 0u, pim4 = 0u;
#endif
#if OZ_LOWS_NL >= 6
        uint pre5 = 0u, pim5 = 0u;
#endif
#if OZ_LOWS_NL >= 7
        uint pre6 = 0u, pim6 = 0u;
#endif
        float apre = 0.0f, apim = 0.0f;
        #pragma unroll
        for (int t = 0; t < OZAKI_Z2M_CRT_LOW_S; ++t) {
            uint cp = (uint)C_rem[(size_t)(2 * t) * ps + idx];
            uint cm = (uint)C_rem[(size_t)(2 * t + 1) * ps + idx];
            uint spm = cp + cm;
            uint dpm = cp + (uint)kZ2mEncMi18[t] - cm;
            pre0 += spm * kZ2mLowS_Wre[t][0]; pim0 += dpm * kZ2mLowS_Wim[t][0];
            pre1 += spm * kZ2mLowS_Wre[t][1]; pim1 += dpm * kZ2mLowS_Wim[t][1];
            pre2 += spm * kZ2mLowS_Wre[t][2]; pim2 += dpm * kZ2mLowS_Wim[t][2];
            pre3 += spm * kZ2mLowS_Wre[t][3]; pim3 += dpm * kZ2mLowS_Wim[t][3];
#if OZ_LOWS_NL >= 5
            pre4 += spm * kZ2mLowS_Wre[t][4]; pim4 += dpm * kZ2mLowS_Wim[t][4];
#endif
#if OZ_LOWS_NL >= 6
            pre5 += spm * kZ2mLowS_Wre[t][5]; pim5 += dpm * kZ2mLowS_Wim[t][5];
#endif
#if OZ_LOWS_NL >= 7
            pre6 += spm * kZ2mLowS_Wre[t][6]; pim6 += dpm * kZ2mLowS_Wim[t][6];
#endif
            apre = fma(float(spm), kZ2mLowS_Qre[t], apre);
            apim = fma(float(dpm), kZ2mLowS_Qim[t], apim);
        }
        uint32_t mr0, mr1, mr2, mr3, mi0, mi1, mi2, mi3;
        int sign_r = 0, sign_i = 0;
        z2m_crt_const_finish_raw_lows(
            pre0, pre1, pre2, pre3,
#if OZ_LOWS_NL >= 5
            pre4,
#endif
#if OZ_LOWS_NL >= 6
            pre5,
#endif
#if OZ_LOWS_NL >= 7
            pre6,
#endif
            apre, mr0, mr1, mr2, mr3, sign_r);
        z2m_crt_const_finish_raw_lows(
            pim0, pim1, pim2, pim3,
#if OZ_LOWS_NL >= 5
            pim4,
#endif
#if OZ_LOWS_NL >= 6
            pim5,
#endif
#if OZ_LOWS_NL >= 7
            pim6,
#endif
            apim, mi0, mi1, mi2, mi3, sign_i);
        int sc = z2m_clamp_f64_scale(-((int64_t)mu_A[row] + (int64_t)nu_B[col]) + (int64_t)ep.alpha_re_exp2);
        uint2 p_re = z2m_crt_lows_pack_f64((sign_r ^ ep.alpha_re_sign) & 1, mr0, mr1, mr2, mr3, sc);
        uint2 p_im = z2m_crt_lows_pack_f64((sign_i ^ ep.alpha_re_sign) & 1, mi0, mi1, mi2, mi3, sc);
        out_nf = z2m_apply_pow2_b012_write_rm(p_re, p_im, row, col, C_out, ep, false);
    }
    if (simd_any(out_nf) && simd_lane == 0u) {
        atomic_fetch_or_explicit(crt_out_nf, 1u, memory_order_relaxed);
    }
}

inline void crt_limb16_z2m_zherk_upper_lows_impl(
    device const uint8_t *C_rem, device const int32_t *mu_L, device uint4 *C_out,
    constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    device atomic_uint *crt_out_nf,
    threadgroup uint8_t (&smem)[OZAKI_Z2M_CRT_LOW_S][16][17],
    uint tgid_x, uint2 tid, uint simd_lane)
{
    const uint2 blk = z2m_upper_tri_block_xy(tgid_x);
    const int N = p.N;
    const size_t ps = (size_t)N * (size_t)N;

    const int t_row = (int)(blk.x * 16u + tid.y);
    const int t_col = (int)(blk.y * 16u + tid.x);
    if (t_row < N && t_col < N) {
        const size_t t_idx = (size_t)t_row * (size_t)N + (size_t)t_col;
        #pragma unroll
        for (int t = 0; t < OZAKI_Z2M_CRT_LOW_S; ++t) {
            smem[t][tid.y][tid.x] = C_rem[(size_t)t * ps + t_idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row = (int)(blk.y * 16u + tid.y);
    const int col = (int)(blk.x * 16u + tid.x);
    bool out_nf = false;
    if (row < N && col < N && col >= row) {
        const size_t idx = (size_t)row * (size_t)N + (size_t)col;
        uint pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u;
        uint pim0 = 0u, pim1 = 0u, pim2 = 0u, pim3 = 0u;
#if OZ_LOWS_NL >= 5
        uint pre4 = 0u, pim4 = 0u;
#endif
#if OZ_LOWS_NL >= 6
        uint pre5 = 0u, pim5 = 0u;
#endif
#if OZ_LOWS_NL >= 7
        uint pre6 = 0u, pim6 = 0u;
#endif
        float apre = 0.0f, apim = 0.0f;
        #pragma unroll
        for (int t = 0; t < OZAKI_Z2M_CRT_LOW_S; ++t) {
            uint cp = (uint)C_rem[(size_t)t * ps + idx];
            uint cm = (uint)smem[t][tid.x][tid.y];
            uint spm = cp + cm;
            uint dpm = cp + (uint)kZ2mEncMi18[t] - cm;
            pre0 += spm * kZ2mLowS_Wre[t][0]; pim0 += dpm * kZ2mLowS_Wim[t][0];
            pre1 += spm * kZ2mLowS_Wre[t][1]; pim1 += dpm * kZ2mLowS_Wim[t][1];
            pre2 += spm * kZ2mLowS_Wre[t][2]; pim2 += dpm * kZ2mLowS_Wim[t][2];
            pre3 += spm * kZ2mLowS_Wre[t][3]; pim3 += dpm * kZ2mLowS_Wim[t][3];
#if OZ_LOWS_NL >= 5
            pre4 += spm * kZ2mLowS_Wre[t][4]; pim4 += dpm * kZ2mLowS_Wim[t][4];
#endif
#if OZ_LOWS_NL >= 6
            pre5 += spm * kZ2mLowS_Wre[t][5]; pim5 += dpm * kZ2mLowS_Wim[t][5];
#endif
#if OZ_LOWS_NL >= 7
            pre6 += spm * kZ2mLowS_Wre[t][6]; pim6 += dpm * kZ2mLowS_Wim[t][6];
#endif
            apre = fma(float(spm), kZ2mLowS_Qre[t], apre);
            apim = fma(float(dpm), kZ2mLowS_Qim[t], apim);
        }
        uint32_t mr0, mr1, mr2, mr3;
        int sign_r = 0;
        z2m_crt_const_finish_raw_lows(
            pre0, pre1, pre2, pre3,
#if OZ_LOWS_NL >= 5
            pre4,
#endif
#if OZ_LOWS_NL >= 6
            pre5,
#endif
#if OZ_LOWS_NL >= 7
            pre6,
#endif
            apre, mr0, mr1, mr2, mr3, sign_r);
        int sc = z2m_clamp_f64_scale(-((int64_t)mu_L[row] + (int64_t)mu_L[col]) + (int64_t)ep.alpha_re_exp2);
        uint2 p_re = z2m_crt_lows_pack_f64((sign_r ^ ep.alpha_re_sign) & 1, mr0, mr1, mr2, mr3, sc);
        uint2 p_im = uint2(0u, 0u);
        const bool is_diag = (row == col);
        if (!is_diag) {
            uint32_t mi0, mi1, mi2, mi3;
            int sign_i = 0;
            z2m_crt_const_finish_raw_lows(
                pim0, pim1, pim2, pim3,
#if OZ_LOWS_NL >= 5
                pim4,
#endif
#if OZ_LOWS_NL >= 6
                pim5,
#endif
#if OZ_LOWS_NL >= 7
                pim6,
#endif
                apim, mi0, mi1, mi2, mi3, sign_i);
            p_im = z2m_crt_lows_pack_f64((sign_i ^ ep.alpha_re_sign) & 1, mi0, mi1, mi2, mi3, sc);
        }
        out_nf = z2m_apply_pow2_b012_write_rm(p_re, p_im, row, col, C_out, ep, is_diag);
    }
    if (simd_any(out_nf) && simd_lane == 0u) {
        atomic_fetch_or_explicit(crt_out_nf, 1u, memory_order_relaxed);
    }
}

kernel void crt_limb16_z2m_fast_vec2_lows_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{ crt_limb16_z2m_fast_vec2_lows_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid); }

kernel void crt_limb16_z2m_fast_vec2_lows_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    device const uint32_t *status_flag [[buffer(6)]], uint2 gid [[thread_position_in_grid]])
{ if (status_flag[0] != 0u) return; crt_limb16_z2m_fast_vec2_lows_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid); }

kernel void crt_limb16_z2m_epilogue_lows_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{ crt_limb16_z2m_epilogue_lows_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid); }

kernel void crt_limb16_z2m_epilogue_lows_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    device const uint32_t *status_flag [[buffer(6)]], uint2 gid [[thread_position_in_grid]])
{ if (status_flag[0] != 0u) return; crt_limb16_z2m_epilogue_lows_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid); }

kernel void crt_limb16_z2m_ep_pow2_lows_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    device atomic_uint *crt_out_nf [[buffer(6)]], uint2 gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{ crt_limb16_z2m_ep_pow2_lows_impl(C_rem, mu_A, nu_B, C_out, p, ep, crt_out_nf, gid, simd_lane); }

kernel void crt_limb16_z2m_ep_pow2_lows_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    device const uint32_t *status_flag [[buffer(6)]], device atomic_uint *crt_out_nf [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]])
{ if (status_flag[0] != 0u) return; crt_limb16_z2m_ep_pow2_lows_impl(C_rem, mu_A, nu_B, C_out, p, ep, crt_out_nf, gid, simd_lane); }

kernel void crt_limb16_z2m_zherk_upper_lows_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_L [[buffer(1)]],
    device uint4 *C_out [[buffer(2)]], constant ozaki_mtl_z2m_crt_params_t &p [[buffer(3)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(4)]], device atomic_uint *crt_out_nf [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    threadgroup uint8_t smem[OZAKI_Z2M_CRT_LOW_S][16][17];
    crt_limb16_z2m_zherk_upper_lows_impl(C_rem, mu_L, C_out, p, ep, crt_out_nf, smem, tgid.x, tid, simd_lane);
}

kernel void crt_limb16_z2m_zherk_upper_lows_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_L [[buffer(1)]],
    device uint4 *C_out [[buffer(2)]], constant ozaki_mtl_z2m_crt_params_t &p [[buffer(3)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(4)]], device const uint32_t *status_flag [[buffer(5)]],
    device atomic_uint *crt_out_nf [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    threadgroup uint8_t smem[OZAKI_Z2M_CRT_LOW_S][16][17];
    if (status_flag[0] != 0u) return;
    crt_limb16_z2m_zherk_upper_lows_impl(C_rem, mu_L, C_out, p, ep, crt_out_nf, smem, tgid.x, tid, simd_lane);
}

#endif /* !OZAKI_Z2M_CRT_LOW_S */

#endif /* !OZAKI_ZHERK_MPP */
