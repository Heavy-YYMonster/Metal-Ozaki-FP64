#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "ozaki_metal_shared.h"

using namespace metal;
using namespace mpp::tensor_ops;

#include "ozaki_mpp_tile.metal.h"

template <bool Allow256>
inline uint8_t exact_mod_i32_u8(int32_t x, uint m, uint reciprocal, uint bias) {
    if (Allow256 && m == 256u) {
        return (uint8_t)(as_type<uint>(x) & 255u);
    }
    uint r = reduce_u32(as_type<uint>(x) ^ 0x80000000u, m, reciprocal);
    r = (r >= bias) ? (r - bias) : (r + m - bias);
    return (uint8_t)r;
}

template <bool Allow256 = true>
inline void store_mod_u8(
    device uint8_t *out, size_t pos, int32_t x, uint m, uint reciprocal, uint bias, bool accumulate)
{
    uint r = exact_mod_i32_u8<Allow256>(x, m, reciprocal, bias);
    if (accumulate) {
        r += (uint)out[pos];
        if (r >= m) r -= m;
    }
    out[pos] = (uint8_t)r;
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

// The host bounds K at 1024 on FP32-lowered devices. Only Apple10 devices
// passing both integer probes can use a single block up to 65536.
enum class MppProduct { Raw, Gemm, SyrkLower, SyrkUpper, Herk };

// Input type, geometry and write policy are fixed by the kernel entry point.
// The aligned overwrite path never reads C. Keep mod 256 outside its store loop.
template <MppProduct Product, bool Aligned, bool Accumulate = false, typename Input, typename Output>
inline void mpp_block(device Input *left, device Input *right, device Output *out,
                      constant uint *moduli, constant ozaki_mtl_gemm_params_t &p, uint3 tgid) {
    if (!Aligned && p.k_len <= 0) return;
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    constexpr bool herk = Product == MppProduct::Herk;
    const int m = Aligned ? p.M : p.M_pad;
    const int n = Aligned ? p.N : p.N_pad;

    const uint2 tile = swizzle_tile_xy(tgid.xy, n / SN, m / SM, p.swizzle_log2);
    if constexpr (Product == MppProduct::SyrkLower) {
        if ((int(tile.y) + 1) * SM <= int(tile.x) * SN) return;
    } else if constexpr (Product == MppProduct::SyrkUpper) {
        if ((int(tile.x) + 1) * SN <= int(tile.y) * SM) return;
    }

    // For HERK plane t, use L^-_t times the transpose of L^+_t. The CRT
    // reads the other Hermitian component at the transposed coordinate.
    const uint plane = herk ? 2u * tgid.z : tgid.z;
    const size_t a_off = size_t(herk ? plane + 1u : plane) * m * p.K_pad;
    const size_t b_off = size_t(plane) * (herk ? m : n) * p.K_pad;
    const size_t c_off = size_t(tgid.z) * p.M * p.N;
    const int k = Aligned ? p.K_pad : p.k_len;
    const size_t offset = Aligned ? 0 : size_t(p.k_offset);
    auto A = mpp_panel<!Aligned>(left + a_off + offset, m, k, p.K_pad);
    auto B = mpp_panel<!Aligned>(right + b_off + offset, n, k, p.K_pad);
    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<OZAKI_TILE_NSG>> op;
    auto mA = A.slice(0, int(tile.y * SM));
    auto mB = B.slice(0, int(tile.x * SN));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    op.run(mA, mB, cT);

    const int base_row = int(tile.y * SM);
    const int base_col = int(tile.x * SN);
    if constexpr (Product == MppProduct::Raw || !Aligned) {
        constexpr bool raw = Product == MppProduct::Raw;
        const uint modulus = raw ? 0 : moduli[plane];
        const uint recip = mod_reciprocal.value[modulus];
        const uint bias = mod_bias_i32.value[modulus];
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto idx = cT.get_multidimensional_index(i);
            int row = base_row + idx[1], col = base_col + idx[0];
            if (!Aligned && (row >= p.M || col >= p.N)) continue;
            size_t pos = c_off + size_t(row) * p.N + col;
            if constexpr (raw) out[pos] = cT[i];
            else store_mod_u8<!herk>(out, pos, cT[i], modulus, recip, bias, p.accumulate_rem != 0);
        }
    } else {
        mpp_store_aligned<!herk, Accumulate>(cT, out, c_off, base_row, base_col, p.N, moduli[plane]);
    }
}

kernel void mpp_int8_gemm_raw_block(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device int32_t *C_ptr [[buffer(2)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    mpp_block<MppProduct::Raw, false>(A_ptr, B_ptr, C_ptr, nullptr, p, tgid);
}

kernel void mpp_int8_gemm_raw_block_aligned(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device int32_t *C_ptr [[buffer(2)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    mpp_block<MppProduct::Raw, true>(A_ptr, B_ptr, C_ptr, nullptr, p, tgid);
}

#define OZAKI_MPP_MOD_U8_PARAMETERS                                 \
    device int8_t *A_ptr [[buffer(0)]],                              \
    device int8_t *B_ptr [[buffer(1)]],                              \
    device uint8_t *C_rem [[buffer(2)]],                             \
    constant uint *moduli_u32 [[buffer(3)]],                         \
    constant ozaki_mtl_gemm_params_t &p [[buffer(4)]]

#define OZAKI_MPP_MOD_U8_PAIR(Name, GuardedName, ...)           \
    kernel void Name(                                               \
        OZAKI_MPP_MOD_U8_PARAMETERS,                                 \
        uint3 tgid [[threadgroup_position_in_grid]])                 \
    {                                                               \
        mpp_block<__VA_ARGS__>(A_ptr, B_ptr, C_rem, moduli_u32, p, tgid); \
    }                                                               \
    kernel void GuardedName(                                        \
        OZAKI_MPP_MOD_U8_PARAMETERS,                                 \
        device const uint32_t *status_flag [[buffer(5)]],            \
        uint3 tgid [[threadgroup_position_in_grid]])                 \
    {                                                               \
        if (status_flag[0] != 0u) return;                            \
        mpp_block<__VA_ARGS__>(A_ptr, B_ptr, C_rem, moduli_u32, p, tgid); \
    }

OZAKI_MPP_MOD_U8_PAIR(
    mpp_int8_gemm_mod_u8, mpp_int8_gemm_mod_u8_guarded,
    MppProduct::Gemm, false)
OZAKI_MPP_MOD_U8_PAIR(
    mpp_int8_gemm_mod_u8_aligned, mpp_int8_gemm_mod_u8_aligned_guarded,
    MppProduct::Gemm, true)
OZAKI_MPP_MOD_U8_PAIR(
    mpp_int8_gemm_mod_u8_aligned_accum, mpp_int8_gemm_mod_u8_aligned_accum_guarded,
    MppProduct::Gemm, true, true)
OZAKI_MPP_MOD_U8_PAIR(
    mpp_int8_gemm_mod_u8_syrk_lower, mpp_int8_gemm_mod_u8_syrk_lower_guarded,
    MppProduct::SyrkLower, false)
OZAKI_MPP_MOD_U8_PAIR(
    mpp_int8_gemm_mod_u8_syrk_lower_aligned, mpp_int8_gemm_mod_u8_syrk_lower_aligned_guarded,
    MppProduct::SyrkLower, true)
OZAKI_MPP_MOD_U8_PAIR(
    mpp_int8_gemm_mod_u8_syrk_upper, mpp_int8_gemm_mod_u8_syrk_upper_guarded,
    MppProduct::SyrkUpper, false)
OZAKI_MPP_MOD_U8_PAIR(
    mpp_int8_gemm_mod_u8_syrk_upper_aligned, mpp_int8_gemm_mod_u8_syrk_upper_aligned_guarded,
    MppProduct::SyrkUpper, true)

#undef OZAKI_MPP_MOD_U8_PAIR
#undef OZAKI_MPP_MOD_U8_PARAMETERS

kernel void z2m_mpp_zherk_mod_u8(
    device int8_t *L_mod [[buffer(0)]],
    device uint8_t *C_rem [[buffer(1)]],
    constant uint *moduli_2s [[buffer(2)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    mpp_block<MppProduct::Herk, false>(L_mod, L_mod, C_rem, moduli_2s, p, tgid);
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
    mpp_block<MppProduct::Herk, false>(L_mod, L_mod, C_rem, moduli_2s, p, tgid);
}

kernel void z2m_mpp_zherk_mod_u8_aligned(
    device int8_t *L_mod [[buffer(0)]],
    device uint8_t *C_rem [[buffer(1)]],
    constant uint *moduli_2s [[buffer(2)]],
    constant ozaki_mtl_gemm_params_t &p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    mpp_block<MppProduct::Herk, true>(L_mod, L_mod, C_rem, moduli_2s, p, tgid);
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
    mpp_block<MppProduct::Herk, true>(L_mod, L_mod, C_rem, moduli_2s, p, tgid);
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
