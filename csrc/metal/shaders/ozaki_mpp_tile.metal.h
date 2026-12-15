#ifndef OZAKI_MPP_TILE_METAL_H
#define OZAKI_MPP_TILE_METAL_H

#ifndef OZAKI_TILE_SM
#define OZAKI_TILE_SM 32
#endif
#ifndef OZAKI_TILE_SN
#define OZAKI_TILE_SN 32
#endif
#ifndef OZAKI_TILE_NSG
#define OZAKI_TILE_NSG 1
#endif

#include "ozaki_residue.metal.h"

// Each operand is a matrix of K-vectors. A compact panel uses the
// default tensor layout. A slice of K must retain its source row stride.
template <bool Strided, typename Input>
inline auto mpp_panel(device Input *base, int rows, int k, int stride) {
    using Panel = tensor<device Input, dextents<int32_t, 2>, tensor_inline>;
    if constexpr (Strided)
        return Panel(base, dextents<int32_t, 2>(k, rows), array<int32_t, 2>{1, stride});
    else
        return Panel(base, dextents<int32_t, 2>(k, rows));
}

template <bool AStrided, bool BStrided, typename Input>
inline auto mpp_integer_tile(device Input *left, device Input *right, uint2 tile,
                             int m, int n, int k, int lda, int ldb) {
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    auto A = mpp_panel<AStrided>(left, m, k, lda);
    auto B = mpp_panel<BStrided>(right, n, k, ldb);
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
    return cT;
}

// The aligned overwrite specialization never loads the previous value.
// Keep the power-of-two branch outside the unrolled store loops.
template <bool Allow256, bool Accumulate, typename Tile>
inline void mpp_store_aligned(thread Tile &cT, device uint8_t *out, size_t c_off,
                              int base_row, int base_col, int cols, uint m_val) {
    if (Allow256 && m_val == 256u) {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                size_t pos = c_off + (size_t)(base_row + idx[1]) * (size_t)cols + (size_t)(base_col + idx[0]);
                if constexpr (Accumulate) {
                    out[pos] = (uint8_t)((as_type<uint>(cT[i]) + (uint)out[pos]) & 255u);
                } else {
                    out[pos] = (uint8_t)(as_type<uint>(cT[i]) & 255u);
                }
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
                size_t pos = c_off + (size_t)(base_row + idx[1]) * (size_t)cols + (size_t)(base_col + idx[0]);
                if constexpr (Accumulate) {
                    uint acc = r + (uint)out[pos];
                    if (acc >= m_val) acc -= m_val;
                    out[pos] = (uint8_t)acc;
                } else {
                    out[pos] = (uint8_t)r;
                }
            }
        }
    }
}

#endif
