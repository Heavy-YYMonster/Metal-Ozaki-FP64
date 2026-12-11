#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "ozaki_metal_shared.h"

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

/* For 2 <= m <= 256 and 0 <= x < 2^32, floor((2^32-1)/m) gives a
 * quotient estimate at most one below floor(x/m). A single subtraction
 * corrects the remainder. */
struct ReciprocalTable { uint value[257]; };

constexpr ReciprocalTable make_reciprocal_table() {
    ReciprocalTable table = {};
    for (uint m = 2; m <= 256; ++m) table.value[m] = 0xffffffffu / m;
    return table;
}

constant constexpr ReciprocalTable mod_reciprocal = make_reciprocal_table();

/* Precomputed 2^31 mod m for branchless signed int32 modular reduction:
 * as_type<uint>(x) ^ 0x80000000u equals x + 2^31 exactly for every int32_t x
 * including INT32_MIN (-2^31 -> 0). Subtracting bias mod m recovers x mod m. */
struct ModBiasTable { uint value[257]; };

constexpr ModBiasTable make_mod_bias_table() {
    ModBiasTable table = {};
    for (uint m = 2; m <= 255; ++m) table.value[m] = 0x80000000u % m;
    return table;
}

constant constexpr ModBiasTable mod_bias_i32 = make_mod_bias_table();

inline uint reduce_u32(uint x, uint m, uint reciprocal) {
    uint r = x - mulhi(x, reciprocal) * m;
    return r >= m ? r - m : r;
}

inline uint8_t exact_mod_i32_u8(int32_t x, uint m, uint reciprocal, uint bias) {
    if (m == 256u) {
        return (uint8_t)(as_type<uint>(x) & 255u);
    }
    uint r = reduce_u32(as_type<uint>(x) ^ 0x80000000u, m, reciprocal);
    r = (r >= bias) ? (r - bias) : (r + m - bias);
    return (uint8_t)r;
}

inline void store_mod_u8(
    device uint8_t *out, size_t pos, int32_t x, uint m, uint reciprocal, uint bias, bool accumulate)
{
    uint r = exact_mod_i32_u8(x, m, reciprocal, bias);
    if (accumulate) {
        r += (uint)out[pos];
        if (r >= m) r -= m;
    }
    out[pos] = (uint8_t)r;
}

/* Bijective compact triangular tile mapping on [0, T*(T+1)/2) -> (tile_x, tile_y).
 * When upper == false: tile_y >= tile_x (lower triangle, column-band swizzled).
 * When upper == true:  tile_x >= tile_y (upper triangle, row-band swizzled).
 * Zero wasted threadgroups on the inactive triangle. */
inline uint tri_col_prefix(uint k, uint T) {
    return k * T - ((k * (k - 1u)) >> 1);
}

inline uint2 swizzle_tri_xy(uint idx, int T_in, int swizzle_log2, bool upper) {
    const uint T = (uint)T_in;
    uint out_x = 0u, out_y = 0u;
    if (swizzle_log2 <= 0) {
        uint y = (uint)floor((sqrt(fma(8.0f, float(idx), 1.0f)) - 1.0f) * 0.5f);
        while (((y + 1u) * (y + 2u)) >> 1 <= idx) ++y;
        while ((y * (y + 1u)) >> 1 > idx) --y;
        out_y = y;
        out_x = idx - ((y * (y + 1u)) >> 1);
    } else {
        const uint sw = (uint)(swizzle_log2 > 4 ? 4 : swizzle_log2);
        const uint W = 1u << sw;
        const float b_lin = float(2u * T + 1u);
        const float disc = max(0.0f, fma(b_lin, b_lin, -8.0f * float(idx)));
        uint k_est = (uint)max(0.0f, floor((b_lin - sqrt(disc)) * 0.5f));
        if (k_est >= T) k_est = T - 1u;
        uint band = k_est >> sw;
        const uint max_band = (T - 1u) >> sw;
        if (band > max_band) band = max_band;
        while (band < max_band && tri_col_prefix((band + 1u) << sw, T) <= idx) ++band;
        while (band > 0u && tri_col_prefix(band << sw, T) > idx) --band;

        const uint x0 = band << sw;
        const uint w_b = (T - x0 < W) ? (T - x0) : W;
        const uint in_band = idx - tri_col_prefix(x0, T);
        const uint diag_cnt = (w_b * (w_b + 1u)) >> 1;
        if (in_band < diag_cnt) {
            uint ly = (uint)floor((sqrt(fma(8.0f, float(in_band), 1.0f)) - 1.0f) * 0.5f);
            while (((ly + 1u) * (ly + 2u)) >> 1 <= in_band) ++ly;
            while ((ly * (ly + 1u)) >> 1 > in_band) --ly;
            const uint lx = in_band - ((ly * (ly + 1u)) >> 1);
            out_x = x0 + lx;
            out_y = x0 + ly;
        } else {
            const uint rem = in_band - diag_cnt;
            const uint row_off = rem / w_b;
            out_y = x0 + w_b + row_off;
            out_x = x0 + (rem - row_off * w_b);
        }
    }
    return upper ? uint2(out_y, out_x) : uint2(out_x, out_y);
}

/* Bijective 2D column-panel tile swizzle on [0, tiles_n) x [0, tiles_m).
 * When swizzle_log2 <= 0, returns tgid_xy unchanged (identity).
 * Otherwise groups column tiles into vertical bands of width group_n = 1 << clamp(swizzle_log2, 1, 4),
 * traversing M within each band to improve L2/SLC reuse of B tiles and A rows while
 * strictly preserving bijection on partial rightmost bands (tiles_n not a multiple of group_n). */
inline uint2 swizzle_tile_xy(uint2 tgid_xy, int tiles_n, int tiles_m, int swizzle_log2) {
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

kernel void mpp_int8_gemm_raw(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device int32_t *C_ptr [[buffer(2)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;

    size_t a_off = (size_t)tgid.z * (size_t)p.M_pad * (size_t)p.K_pad;
    size_t b_off = (size_t)tgid.z * (size_t)p.N_pad * (size_t)p.K_pad;
    size_t c_off = (size_t)tgid.z * (size_t)p.M_pad * (size_t)p.N_pad;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A_ptr + a_off, dextents<int32_t, 2>(p.K_pad, p.M_pad));
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        B_ptr + b_off, dextents<int32_t, 2>(p.K_pad, p.N_pad));
    auto C = tensor<device int32_t, dextents<int32_t, 2>, tensor_inline>(
        C_ptr + c_off, dextents<int32_t, 2>(p.N_pad, p.M_pad));

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<OZAKI_TILE_NSG>> op;

    auto mA = A.slice(0, (int)(tgid.y * SM));
    auto mB = B.slice(0, (int)(tgid.x * SN));
    auto mC = C.slice((int)(tgid.x * SN), (int)(tgid.y * SM));
    op.run(mA, mB, mC);
}

/* The pure-GEMM baseline and ACCU coarse accumulation use the same strided
 * A/B slices and cooperative destination as the modular kernel below.
 * Each K block overwrites the valid [batch,M,N] int32 scratch. */
kernel void mpp_int8_gemm_raw_block(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device int32_t *C_ptr [[buffer(2)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    if (p.k_len <= 0) {
        return;
    }
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    const uint2 tile = swizzle_tile_xy(tgid.xy, p.N_pad / SN, p.M_pad / SM, p.swizzle_log2);
    size_t a_off = (size_t)tgid.z * (size_t)p.M_pad * (size_t)p.K_pad + (size_t)p.k_offset;
    size_t b_off = (size_t)tgid.z * (size_t)p.N_pad * (size_t)p.K_pad + (size_t)p.k_offset;
    size_t c_off = (size_t)tgid.z * (size_t)p.M * (size_t)p.N;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A_ptr + a_off,
        dextents<int32_t, 2>(p.k_len, p.M_pad),
        array<int32_t, 2>{1, p.K_pad});
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        B_ptr + b_off,
        dextents<int32_t, 2>(p.k_len, p.N_pad),
        array<int32_t, 2>{1, p.K_pad});
    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<OZAKI_TILE_NSG>> op;
    auto mA = A.slice(0, (int)(tile.y * SM));
    auto mB = B.slice(0, (int)(tile.x * SN));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0;
        }
    }
    op.run(mA, mB, cT);

    const int base_row = (int)(tile.y * SM);
    const int base_col = (int)(tile.x * SN);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int col = base_col + idx[0];
            int row = base_row + idx[1];
            if (row < p.M && col < p.N) {
                C_ptr[c_off + (size_t)row * (size_t)p.N + (size_t)col] = cT[i];
            }
        }
    }
}

inline void mpp_int8_gemm_mod_u8_impl(
    device int8_t *A_ptr,
    device int8_t *B_ptr,
    device uint8_t *C_rem,
    constant uint *moduli_u32,
    constant ozaki_mtl_gemm_params_t &p,
    uint3 tgid)
{
    if (p.k_len <= 0) {
        return;
    }
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    const uint2 tile = swizzle_tile_xy(tgid.xy, p.N_pad / SN, p.M_pad / SM, p.swizzle_log2);

    size_t a_off = (size_t)tgid.z * (size_t)p.M_pad * (size_t)p.K_pad + (size_t)p.k_offset;
    size_t b_off = (size_t)tgid.z * (size_t)p.N_pad * (size_t)p.K_pad + (size_t)p.k_offset;
    size_t c_off = (size_t)tgid.z * (size_t)p.M * (size_t)p.N;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A_ptr + a_off,
        dextents<int32_t, 2>(p.k_len, p.M_pad),
        array<int32_t, 2>{1, p.K_pad});
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        B_ptr + b_off,
        dextents<int32_t, 2>(p.k_len, p.N_pad),
        array<int32_t, 2>{1, p.K_pad});

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<OZAKI_TILE_NSG>> op;

    auto mA = A.slice(0, (int)(tile.y * SM));
    auto mB = B.slice(0, (int)(tile.x * SN));

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0;
        }
    }
    op.run(mA, mB, cT);

    uint m_val = moduli_u32[tgid.z];
    uint recip = mod_reciprocal.value[m_val];
    uint bias = mod_bias_i32.value[m_val];
    int base_row = (int)(tile.y * SM);
    int base_col = (int)(tile.x * SN);
    const bool accum = p.accumulate_rem != 0;

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int col = base_col + idx[0];
            int row = base_row + idx[1];
            if (row < p.M && col < p.N) {
                size_t pos = c_off + (size_t)row * (size_t)p.N + (size_t)col;
                store_mod_u8(C_rem, pos, cT[i], m_val, recip, bias, accum);
            }
        }
    }
}

/* Device-safe K-blocking invariant:
 * Caller clamps p.k_len <= ozaki_metal_max_safe_k_block(ctx):
 *   - <= 1024 on Apple8/non-Apple10 where matmul2d lowers INT8 via FP32 (sum |a*b| <= 2^24).
 *   - <= 65536 on verified Apple10/M5 hardware with exact >24-bit INT32 accumulation. */
kernel void mpp_int8_gemm_mod_u8(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    mpp_int8_gemm_mod_u8_impl(A_ptr, B_ptr, C_rem, moduli_u32, p, tgid);
}

kernel void mpp_int8_gemm_mod_u8_guarded(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(4)]],
    device const uint32_t *status_flag [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    mpp_int8_gemm_mod_u8_impl(A_ptr, B_ptr, C_rem, moduli_u32, p, tgid);
}

/* Aligned single-K-block kernels (M == M_pad, N == N_pad, k_offset == 0, k_len == K_pad,
 * accumulate_rem == 0): omit per-element bounds checks, strided tensor descriptors, and
 * read-modify-write accumulation branches to keep static register pressure under the
 * Apple10 occupancy threshold (63+ TOPS on M5 Pro 64x64_2sg / 64x128_4sg). */
kernel void mpp_int8_gemm_raw_block_aligned(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device int32_t *C_ptr [[buffer(2)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    const uint2 tile = swizzle_tile_xy(tgid.xy, p.N / SN, p.M / SM, p.swizzle_log2);
    size_t a_off = (size_t)tgid.z * (size_t)p.M * (size_t)p.K_pad;
    size_t b_off = (size_t)tgid.z * (size_t)p.N * (size_t)p.K_pad;
    size_t c_off = (size_t)tgid.z * (size_t)p.M * (size_t)p.N;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A_ptr + a_off, dextents<int32_t, 2>(p.K_pad, p.M));
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        B_ptr + b_off, dextents<int32_t, 2>(p.K_pad, p.N));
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

    const int base_row = (int)(tile.y * SM);
    const int base_col = (int)(tile.x * SN);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            C_ptr[c_off + (size_t)(base_row + idx[1]) * (size_t)p.N + (size_t)(base_col + idx[0])] = cT[i];
        }
    }
}

inline void mpp_int8_gemm_mod_u8_aligned_impl(
    device int8_t *A_ptr,
    device int8_t *B_ptr,
    device uint8_t *C_rem,
    constant uint *moduli_u32,
    constant ozaki_mtl_gemm_params_t &p,
    uint3 tgid)
{
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    const uint2 tile = swizzle_tile_xy(tgid.xy, p.N / SN, p.M / SM, p.swizzle_log2);
    size_t a_off = (size_t)tgid.z * (size_t)p.M * (size_t)p.K_pad;
    size_t b_off = (size_t)tgid.z * (size_t)p.N * (size_t)p.K_pad;
    size_t c_off = (size_t)tgid.z * (size_t)p.M * (size_t)p.N;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A_ptr + a_off, dextents<int32_t, 2>(p.K_pad, p.M));
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        B_ptr + b_off, dextents<int32_t, 2>(p.K_pad, p.N));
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

    const uint m_val = moduli_u32[tgid.z];
    const int base_row = (int)(tile.y * SM);
    const int base_col = (int)(tile.x * SN);
    if (m_val == 256u) {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                size_t pos = c_off + (size_t)(base_row + idx[1]) * (size_t)p.N + (size_t)(base_col + idx[0]);
                C_rem[pos] = (uint8_t)(as_type<uint>(cT[i]) & 255u);
            }
        }
    } else {
        const uint recip = mod_reciprocal.value[m_val];
        const uint bias = mod_bias_i32.value[m_val];
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint r = reduce_u32(as_type<uint>(cT[i]) ^ 0x80000000u, m_val, recip);
                r = (r >= bias) ? (r - bias) : (r + m_val - bias);
                size_t pos = c_off + (size_t)(base_row + idx[1]) * (size_t)p.N + (size_t)(base_col + idx[0]);
                C_rem[pos] = (uint8_t)r;
            }
        }
    }
}

kernel void mpp_int8_gemm_mod_u8_aligned(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    mpp_int8_gemm_mod_u8_aligned_impl(A_ptr, B_ptr, C_rem, moduli_u32, p, tgid);
}

kernel void mpp_int8_gemm_mod_u8_aligned_guarded(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(4)]],
    device const uint32_t *status_flag [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    mpp_int8_gemm_mod_u8_aligned_impl(A_ptr, B_ptr, C_rem, moduli_u32, p, tgid);
}

/* Aligned single-K-block accumulate kernel (M == M_pad, N == N_pad, k_offset == 0,
 * k_len == K_pad, accumulate_rem == 1): exact modular addition into C_rem without
 * strided tensor descriptors or per-element bounds checks, matching aligned peak
 * occupancy across outer K-tiles (k0 > 0) in 3D blocked large-N DGEMM. */
inline void mpp_int8_gemm_mod_u8_aligned_accum_impl(
    device int8_t *A_ptr,
    device int8_t *B_ptr,
    device uint8_t *C_rem,
    constant uint *moduli_u32,
    constant ozaki_mtl_gemm_params_t &p,
    uint3 tgid)
{
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    const uint2 tile = swizzle_tile_xy(tgid.xy, p.N / SN, p.M / SM, p.swizzle_log2);
    size_t a_off = (size_t)tgid.z * (size_t)p.M * (size_t)p.K_pad;
    size_t b_off = (size_t)tgid.z * (size_t)p.N * (size_t)p.K_pad;
    size_t c_off = (size_t)tgid.z * (size_t)p.M * (size_t)p.N;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A_ptr + a_off, dextents<int32_t, 2>(p.K_pad, p.M));
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        B_ptr + b_off, dextents<int32_t, 2>(p.K_pad, p.N));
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

    const uint m_val = moduli_u32[tgid.z];
    const int base_row = (int)(tile.y * SM);
    const int base_col = (int)(tile.x * SN);
    if (m_val == 256u) {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                size_t pos = c_off + (size_t)(base_row + idx[1]) * (size_t)p.N + (size_t)(base_col + idx[0]);
                C_rem[pos] = (uint8_t)((as_type<uint>(cT[i]) + (uint)C_rem[pos]) & 255u);
            }
        }
    } else {
        const uint recip = mod_reciprocal.value[m_val];
        const uint bias = mod_bias_i32.value[m_val];
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint r = reduce_u32(as_type<uint>(cT[i]) ^ 0x80000000u, m_val, recip);
                r = (r >= bias) ? (r - bias) : (r + m_val - bias);
                size_t pos = c_off + (size_t)(base_row + idx[1]) * (size_t)p.N + (size_t)(base_col + idx[0]);
                uint acc = r + (uint)C_rem[pos];
                if (acc >= m_val) acc -= m_val;
                C_rem[pos] = (uint8_t)acc;
            }
        }
    }
}

kernel void mpp_int8_gemm_mod_u8_aligned_accum(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    mpp_int8_gemm_mod_u8_aligned_accum_impl(A_ptr, B_ptr, C_rem, moduli_u32, p, tgid);
}

kernel void mpp_int8_gemm_mod_u8_aligned_accum_guarded(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(4)]],
    device const uint32_t *status_flag [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    mpp_int8_gemm_mod_u8_aligned_accum_impl(A_ptr, B_ptr, C_rem, moduli_u32, p, tgid);
}

/* ============================================================================
 * Phase 5: Triangular SYRK Kernels (~50% Fewer FLOPs, Compact Zero-Waste Grid)
 * ============================================================================
 * Supports both lower-triangular (row >= col) and upper-triangular (col >= row,
 * used for ColMajor lower DSYRK viewed as RowMajor upper).
 * When p.pad_swizzle != 0 (SM == SN), host dispatches exact compact grid
 * (T*(T+1)/2, 1, batch) with 0 wasted threadgroups and band-swizzled walk order.
 * When p.pad_swizzle == 0 (rectangular tiles SM != SN), falls back to 2D grid skip. */

template <bool Upper>
inline void mpp_int8_gemm_mod_u8_syrk_tri_impl(
    device int8_t *A_ptr,
    device int8_t *B_ptr,
    device uint8_t *C_rem,
    constant uint *moduli_u32,
    constant ozaki_mtl_gemm_params_t &p,
    uint3 tgid)
{
    if (p.k_len <= 0) {
        return;
    }
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    uint2 tile;
    if (p.pad_swizzle != 0) {
        tile = swizzle_tri_xy(tgid.x, p.N_pad / SN, p.swizzle_log2, Upper);
    } else {
        tile = swizzle_tile_xy(tgid.xy, p.N_pad / SN, p.M_pad / SM, p.swizzle_log2);
        if (!Upper && ((int)tile.y + 1) * SM <= (int)tile.x * SN) return;
        if (Upper && ((int)tile.x + 1) * SN <= (int)tile.y * SM) return;
    }

    size_t a_off = (size_t)tgid.z * (size_t)p.M_pad * (size_t)p.K_pad + (size_t)p.k_offset;
    size_t b_off = (size_t)tgid.z * (size_t)p.N_pad * (size_t)p.K_pad + (size_t)p.k_offset;
    size_t c_off = (size_t)tgid.z * (size_t)p.M * (size_t)p.N;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A_ptr + a_off,
        dextents<int32_t, 2>(p.k_len, p.M_pad),
        array<int32_t, 2>{1, p.K_pad});
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        B_ptr + b_off,
        dextents<int32_t, 2>(p.k_len, p.N_pad),
        array<int32_t, 2>{1, p.K_pad});

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<OZAKI_TILE_NSG>> op;

    auto mA = A.slice(0, (int)(tile.y * SM));
    auto mB = B.slice(0, (int)(tile.x * SN));

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0;
        }
    }
    op.run(mA, mB, cT);

    uint m_val = moduli_u32[tgid.z];
    uint recip = mod_reciprocal.value[m_val];
    uint bias = mod_bias_i32.value[m_val];
    int base_row = (int)(tile.y * SM);
    int base_col = (int)(tile.x * SN);
    const bool accum = p.accumulate_rem != 0;

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int col = base_col + idx[0];
            int row = base_row + idx[1];
            if (row < p.M && col < p.N) {
                size_t pos = c_off + (size_t)row * (size_t)p.N + (size_t)col;
                store_mod_u8(C_rem, pos, cT[i], m_val, recip, bias, accum);
            }
        }
    }
}

template <bool Upper>
inline void mpp_int8_gemm_mod_u8_syrk_tri_aligned_impl(
    device int8_t *A_ptr,
    device int8_t *B_ptr,
    device uint8_t *C_rem,
    constant uint *moduli_u32,
    constant ozaki_mtl_gemm_params_t &p,
    uint3 tgid)
{
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    uint2 tile;
    if (p.pad_swizzle != 0) {
        tile = swizzle_tri_xy(tgid.x, p.N / SN, p.swizzle_log2, Upper);
    } else {
        tile = swizzle_tile_xy(tgid.xy, p.N / SN, p.M / SM, p.swizzle_log2);
        if (!Upper && ((int)tile.y + 1) * SM <= (int)tile.x * SN) return;
        if (Upper && ((int)tile.x + 1) * SN <= (int)tile.y * SM) return;
    }

    size_t a_off = (size_t)tgid.z * (size_t)p.M * (size_t)p.K_pad;
    size_t b_off = (size_t)tgid.z * (size_t)p.N * (size_t)p.K_pad;
    size_t c_off = (size_t)tgid.z * (size_t)p.M * (size_t)p.N;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A_ptr + a_off, dextents<int32_t, 2>(p.K_pad, p.M));
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        B_ptr + b_off, dextents<int32_t, 2>(p.K_pad, p.N));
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

    const uint m_val = moduli_u32[tgid.z];
    const int base_row = (int)(tile.y * SM);
    const int base_col = (int)(tile.x * SN);
    if (m_val == 256u) {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                size_t pos = c_off + (size_t)(base_row + idx[1]) * (size_t)p.N + (size_t)(base_col + idx[0]);
                C_rem[pos] = (uint8_t)(as_type<uint>(cT[i]) & 255u);
            }
        }
    } else {
        const uint recip = mod_reciprocal.value[m_val];
        const uint bias = mod_bias_i32.value[m_val];
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint r = reduce_u32(as_type<uint>(cT[i]) ^ 0x80000000u, m_val, recip);
                r = (r >= bias) ? (r - bias) : (r + m_val - bias);
                size_t pos = c_off + (size_t)(base_row + idx[1]) * (size_t)p.N + (size_t)(base_col + idx[0]);
                C_rem[pos] = (uint8_t)r;
            }
        }
    }
}

kernel void mpp_int8_gemm_mod_u8_syrk_lower(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    mpp_int8_gemm_mod_u8_syrk_tri_impl<false>(A_ptr, B_ptr, C_rem, moduli_u32, p, tgid);
}

kernel void mpp_int8_gemm_mod_u8_syrk_lower_guarded(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(4)]],
    device const uint32_t *status_flag [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    mpp_int8_gemm_mod_u8_syrk_tri_impl<false>(A_ptr, B_ptr, C_rem, moduli_u32, p, tgid);
}

kernel void mpp_int8_gemm_mod_u8_syrk_lower_aligned(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    mpp_int8_gemm_mod_u8_syrk_tri_aligned_impl<false>(A_ptr, B_ptr, C_rem, moduli_u32, p, tgid);
}

kernel void mpp_int8_gemm_mod_u8_syrk_lower_aligned_guarded(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(4)]],
    device const uint32_t *status_flag [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    mpp_int8_gemm_mod_u8_syrk_tri_aligned_impl<false>(A_ptr, B_ptr, C_rem, moduli_u32, p, tgid);
}

kernel void mpp_int8_gemm_mod_u8_syrk_upper(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    mpp_int8_gemm_mod_u8_syrk_tri_impl<true>(A_ptr, B_ptr, C_rem, moduli_u32, p, tgid);
}

kernel void mpp_int8_gemm_mod_u8_syrk_upper_guarded(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(4)]],
    device const uint32_t *status_flag [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    mpp_int8_gemm_mod_u8_syrk_tri_impl<true>(A_ptr, B_ptr, C_rem, moduli_u32, p, tgid);
}

kernel void mpp_int8_gemm_mod_u8_syrk_upper_aligned(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    mpp_int8_gemm_mod_u8_syrk_tri_aligned_impl<true>(A_ptr, B_ptr, C_rem, moduli_u32, p, tgid);
}

kernel void mpp_int8_gemm_mod_u8_syrk_upper_aligned_guarded(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(4)]],
    device const uint32_t *status_flag [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    mpp_int8_gemm_mod_u8_syrk_tri_aligned_impl<true>(A_ptr, B_ptr, C_rem, moduli_u32, p, tgid);
}

kernel void reduce_i32_to_mod_u8(
    device const int32_t *C_raw [[buffer(0)]],
    device uint8_t *C_rem [[buffer(1)]],
    constant uint *moduli [[buffer(2)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    if ((int)gid.x >= p.N || (int)gid.y >= p.M) return;
    uint m_val = moduli[gid.z];
    uint recip = mod_reciprocal.value[m_val];
    uint bias = mod_bias_i32.value[m_val];
    size_t pos = ((size_t)gid.z * (size_t)p.M + (size_t)gid.y) * (size_t)p.N + (size_t)gid.x;
    store_mod_u8(C_rem, pos, C_raw[pos], m_val, recip, bias, p.accumulate_rem != 0);
}
