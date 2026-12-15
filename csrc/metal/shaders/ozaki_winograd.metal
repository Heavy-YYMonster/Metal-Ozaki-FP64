#include <metal_stdlib>
using namespace metal;
#include "ozaki_fastmm_params.metal.h"

#if defined(OZAKI_WINO_FUSED_CRT_REAL) || defined(OZAKI_WINO_FUSED_CRT_Z2M)
template <bool AllowMod256>
inline uint wino_fused_reduce(int sum, uint m) {
    if constexpr (AllowMod256) {
        if (m == 256u) return (uint)sum & 255u;
    }
    uint u = (uint)(sum + (int)m);
    const uint m4 = m << 2;
    const uint m2 = m << 1;
    if (u >= m4) u -= m4;
    if (u >= m2) u -= m2;
    if (u >= m)  u -= m;
    return u;
}

template <bool AllowMod256>
inline uint wino_fused_quad1(
    device const uint8_t *Q7, size_t base_plane, size_t qp, size_t elem, int qid, uint m)
{
    const int q0 = (int)Q7[(base_plane + 0u) * qp + elem];
    if (qid == 0) {
        const int q1 = (int)Q7[(base_plane + 1u) * qp + elem];
        return wino_fused_reduce<AllowMod256>(q0 + q1, m);
    }
    const int q5 = (int)Q7[(base_plane + 5u) * qp + elem];
    const int u2 = q0 + q5;
    if (qid == 1) {
        const int q2 = (int)Q7[(base_plane + 2u) * qp + elem];
        const int q4 = (int)Q7[(base_plane + 4u) * qp + elem];
        return wino_fused_reduce<AllowMod256>(u2 + q4 + q2, m);
    }
    const int q6 = (int)Q7[(base_plane + 6u) * qp + elem];
    const int u3 = u2 + q6;
    if (qid == 2) {
        const int q3 = (int)Q7[(base_plane + 3u) * qp + elem];
        return wino_fused_reduce<AllowMod256>(u3 - q3, m);
    }
    const int q4 = (int)Q7[(base_plane + 4u) * qp + elem];
    return wino_fused_reduce<AllowMod256>(u3 + q4, m);
}

template <int Limbs>
struct WinoCrtPartial {
    uint limb[Limbs];
    float approx;
};

#endif

#if !defined(OZAKI_WINO_FUSED_CRT_REAL) && !defined(OZAKI_WINO_FUSED_CRT_Z2M)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

/* ============================================================================
 * Finite-ring Strassen-Winograd <2, 2, 2; 7>
 * ============================================================================
 * Pure {-1, 0, +1} division-free ring homomorphism over EVERY Z/mZ
 * (including even m_0 = 256, all odd real moduli, and all 2M complex moduli):
 *   S1 = A21 + A22,  S2 = S1 - A11,  S3 = A11 - A21,  S4 = A12 - S2
 *   T1 = B12 - B11,  T2 = B22 - T1,  T3 = B22 - B12,  T4 = T2 - B21
 *   M1 = A11*B11, M2 = A12*B21, M3 = S4*B22, M4 = A22*T4,
 *   M5 = S1*T1,   M6 = S2*T2,   M7 = S3*T3
 *   C11 = M1+M2, C12 = M1+M6+M5+M3, C21 = M1+M6+M7-M4, C22 = M1+M6+M7+M5
 *
 * Standalone Winograd groups seven planes per slice. Smirnov reuses its
 * scratch for the single even slice, with one temporary quadrant.
 */

struct alignas(8) WinoChar8 {
    char4 v0;
    char4 v1;
};
static_assert(sizeof(WinoChar8) == 8, "WinoChar8 size mismatch");

struct alignas(8) WinoUchar8 {
    uchar4 v0;
    uchar4 v1;
};
static_assert(sizeof(WinoUchar8) == 8, "WinoUchar8 size mismatch");

#include "ozaki_mpp_tile.metal.h"

inline uint wino_add_mod(uint a, uint b, uint m) {
    uint s = a + b;
    return (s >= m) ? (s - m) : s;
}

inline uint wino_sub_mod(uint a, uint b, uint m) {
    return (a >= b) ? (a - b) : (a + m - b);
}


// Q is in [0, m). Keep the cheap wrap for the even slice.
inline uint wino_partial(int32_t value, uint m, uint recip, uint bias,
                         device const uint8_t *previous, size_t pos, bool accumulate) {
    uint q;
    if (m == 256u) {
        q = as_type<uint>(value) & 255u;
    } else {
        uint r = reduce_u32(as_type<uint>(value) ^ 0x80000000u, m, recip);
        q = (r >= bias) ? r - bias : r + m - bias;
    }
    if (accumulate) {
        const uint prev = previous[pos];
        q = (m == 256u) ? ((prev + q) & 255u) : wino_add_mod(prev, q, m);
    }
    return q;
}

template <bool Aligned>
inline void fastmm_product(device int8_t *a, device int8_t *b, device uint8_t *out,
                           constant uint *moduli, constant ozaki_mtl_fastmm_gemm_params_t &p,
                           uint3 tgid) {
    if (!Aligned && p.k_len <= 0) return;
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    const uint2 tile = swizzle_tile_xy(tgid.xy, p.N / SN, p.M / SM, p.swizzle_log2);
    const size_t offset = Aligned ? 0 : size_t(p.k_offset);
    const int k = Aligned ? p.K_pad : p.k_len;
    auto cT = mpp_integer_tile<!Aligned, !Aligned>(
        a + size_t(tgid.z) * p.a_plane_stride + offset,
        b + size_t(tgid.z) * p.b_plane_stride + offset,
        tile, p.M, p.N, k, p.K_pad, p.K_pad);
    const size_t c_off = size_t(tgid.z) * p.c_plane_stride;
    const uint m = moduli[tgid.z];
    const int row = int(tile.y * SM), col = int(tile.x * SN);
    if constexpr (Aligned) {
        mpp_store_aligned<true, false>(cT, out, c_off, row, col, p.N, m);
    } else {
        const uint recip = mod_reciprocal.value[m], bias = mod_bias_i32.value[m];
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const size_t pos = c_off + size_t(row + idx[1]) * p.N + size_t(col + idx[0]);
                out[pos] = uint8_t(wino_partial(cT[i], m, recip, bias, out, pos, p.accumulate_rem != 0));
            }
        }
    }
}

kernel void fastmm_gemm_mod_u8_aligned(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_fastmm_gemm_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    fastmm_product<true>(A_ptr, B_ptr, C_rem, moduli_u32, p, tgid);
}

kernel void fastmm_gemm_mod_u8_general(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_fastmm_gemm_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    fastmm_product<false>(A_ptr, B_ptr, C_rem, moduli_u32, p, tgid);
}

/* ============================================================================
 * 2. Modular Helpers & Single-Pass Fused Winograd Builders (S4, T4, A7, B7)
 * ============================================================================ */
inline char4 wino_center_reduce_k2_s4(short4 s, short4 mv, short4 h, uint32_t m_val) {
    if (m_val == 256u) return as_type<char4>(uchar4(s));
    s = select(s, s - mv, s > h);
    s = select(s, s + mv, s < -h);
    return char4(s);
}

inline char4 wino_center_reduce_k4_s4(short4 s, short4 mv, short4 h, uint32_t m_val) {
    if (m_val == 256u) return as_type<char4>(uchar4(s));
    const short4 m2 = mv + mv;
    const short4 hm = h + mv;
    s = select(s, s - m2, s > hm);
    s = select(s, s + m2, s < -hm);
    s = select(s, s - mv, s > h);
    s = select(s, s + mv, s < -h);
    return char4(s);
}

inline WinoChar8 wino_c8_add(WinoChar8 a, WinoChar8 b, short4 mv, short4 h, uint32_t m_val) {
    return {
        wino_center_reduce_k2_s4(short4(a.v0) + short4(b.v0), mv, h, m_val),
        wino_center_reduce_k2_s4(short4(a.v1) + short4(b.v1), mv, h, m_val)
    };
}

inline WinoChar8 wino_c8_sub(WinoChar8 a, WinoChar8 b, short4 mv, short4 h, uint32_t m_val) {
    return {
        wino_center_reduce_k2_s4(short4(a.v0) - short4(b.v0), mv, h, m_val),
        wino_center_reduce_k2_s4(short4(a.v1) - short4(b.v1), mv, h, m_val)
    };
}

template <bool TransposedB>
inline void wino_build_seven(
    device const WinoChar8 *src, device WinoChar8 *dst, constant uint *moduli_u32,
    constant ozaki_mtl_wino_build_params_t &p, uint3 gid)
{
    const int kk8 = (int)gid.x;
    const int rr = (int)gid.y;
    const int z = (int)gid.z;
    if (kk8 >= p.k2_8 || rr >= p.rows || z >= p.num_slices) return;

    const uint32_t m_val = moduli_u32[p.slice_begin + z];
    const short4 mv = short4((int16_t)m_val);
    const short4 h = short4((int16_t)(m_val >> 1));
    const size_t base = (size_t)p.src_base8 + (size_t)z * (size_t)p.src_plane_stride8;
    const size_t rs8 = (size_t)p.src_row_stride8;
    const size_t r0 = (size_t)rr * rs8;
    const size_t r1 = (size_t)(p.rows + rr) * rs8;
    const size_t c0 = (size_t)kk8;
    const size_t c1 = (size_t)(p.k2_8 + kk8);

    const WinoChar8 x11 = src[base + r0 + c0];
    const WinoChar8 x12 = src[base + (TransposedB ? r1 + c0 : r0 + c1)];
    const WinoChar8 x21 = src[base + (TransposedB ? r0 + c1 : r1 + c0)];
    const WinoChar8 x22 = src[base + r1 + c1];
    WinoChar8 e1, e2, e3, e4;
    if constexpr (TransposedB) {
        e1 = wino_c8_sub(x12, x11, mv, h, m_val);
        e2 = wino_c8_sub(x22, e1, mv, h, m_val);
        e3 = wino_c8_sub(x22, x12, mv, h, m_val);
        e4 = wino_c8_sub(e2, x21, mv, h, m_val);
    } else {
        e1 = wino_c8_add(x21, x22, mv, h, m_val);
        e2 = wino_c8_sub(e1, x11, mv, h, m_val);
        e3 = wino_c8_sub(x11, x21, mv, h, m_val);
        e4 = wino_c8_sub(x12, e2, mv, h, m_val);
    }

    const size_t dp = (size_t)p.dst_plane_stride8;
    const size_t elem = (size_t)rr * (size_t)p.k2_8 + (size_t)kk8;
    const size_t z7 = (size_t)z * 7u;
    dst[(z7 + 0u) * dp + elem] = x11;
    if constexpr (TransposedB) {
        dst[(z7 + 1u) * dp + elem] = x21;
        dst[(z7 + 2u) * dp + elem] = x22;
        dst[(z7 + 3u) * dp + elem] = e4;
    } else {
        dst[(z7 + 1u) * dp + elem] = x12;
        dst[(z7 + 2u) * dp + elem] = e4;
        dst[(z7 + 3u) * dp + elem] = x22;
    }
    dst[(z7 + 4u) * dp + elem] = e1;
    dst[(z7 + 5u) * dp + elem] = e2;
    dst[(z7 + 6u) * dp + elem] = e3;
}

kernel void wino_build_a7_batched(
    device const WinoChar8 *A_in8 [[buffer(0)]],
    device WinoChar8 *A7_out8 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_wino_build_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{ wino_build_seven<false>(A_in8, A7_out8, moduli_u32, p, gid); }

kernel void wino_build_b7_batched(
    device const WinoChar8 *B_in8 [[buffer(0)]],
    device WinoChar8 *B7_out8 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_wino_build_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{ wino_build_seven<true>(B_in8, B7_out8, moduli_u32, p, gid); }

/* ============================================================================
 * 3. Single-Pass Q[0..6] -> C_rem Winograd-7 Recombination (ALL m in [2, 256])
 * ============================================================================ */
inline uchar4 wino_recomb_mod4(short4 s, uint16_t m) {
    if (m == 256u) {
        return uchar4(s);
    }
    const ushort4 mv = ushort4(m);
    const ushort4 m2 = mv << 1;
    const ushort4 m4 = mv << 2;
    /* s in [-(m-1), 4*(m-1)] => s + m in [1, 5*m - 4] < 8*m */
    ushort4 u = ushort4(s + short4(m));
    u = select(u, u - m4, u >= m4);
    u = select(u, u - m2, u >= m2);
    u = select(u, u - mv, u >= mv);
    return uchar4(u);
}

inline uchar4 wino_acc_mod4(uchar4 prev, uchar4 r_new, uint16_t m) {
    if (m == 256u) {
        return prev + r_new;
    }
    const ushort4 mv = ushort4(m);
    ushort4 sum = ushort4(prev) + ushort4(r_new);
    sum = select(sum, sum - mv, sum >= mv);
    return uchar4(sum);
}

inline WinoUchar8 wino_acc_mod8(WinoUchar8 prev, WinoUchar8 r_new, uint16_t m) {
    return { wino_acc_mod4(prev.v0, r_new.v0, m), wino_acc_mod4(prev.v1, r_new.v1, m) };
}

inline uint8_t wino_acc_mod1(uint8_t prev, uint8_t r_new, uint16_t m) {
    const uint sum = (uint)prev + (uint)r_new;
    return (uint8_t)(sum >= (uint)m ? sum - (uint)m : sum);
}

template <typename Cell>
struct WinoQuadrants {
    Cell c11;
    Cell c12;
    Cell c21;
    Cell c22;
};

inline WinoQuadrants<uchar4> wino_q7_fold(
    uchar4 q0, uchar4 q1, uchar4 q2, uchar4 q3, uchar4 q4, uchar4 q5, uchar4 q6,
    uint16_t m)
{
    const short4 u2 = short4(q0) + short4(q5);
    const short4 u3 = u2 + short4(q6);
    const short4 u4 = u2 + short4(q4);
    return {wino_recomb_mod4(short4(q0) + short4(q1), m),
            wino_recomb_mod4(u4 + short4(q2), m),
            wino_recomb_mod4(u3 - short4(q3), m),
            wino_recomb_mod4(u3 + short4(q4), m)};
}

inline WinoQuadrants<WinoUchar8> wino_q7_fold(
    WinoUchar8 q0, WinoUchar8 q1, WinoUchar8 q2, WinoUchar8 q3,
    WinoUchar8 q4, WinoUchar8 q5, WinoUchar8 q6, uint16_t m)
{
    const auto lo = wino_q7_fold(q0.v0, q1.v0, q2.v0, q3.v0, q4.v0, q5.v0, q6.v0, m);
    const auto hi = wino_q7_fold(q0.v1, q1.v1, q2.v1, q3.v1, q4.v1, q5.v1, q6.v1, m);
    return {{lo.c11, hi.c11}, {lo.c12, hi.c12}, {lo.c21, hi.c21}, {lo.c22, hi.c22}};
}

template <typename Cell>
inline WinoQuadrants<Cell> wino_q7_load(
    device const Cell *q, size_t z7, size_t stride, size_t elem, uint16_t m)
{
    const Cell q0 = q[(z7 + 0u) * stride + elem];
    const Cell q1 = q[(z7 + 1u) * stride + elem];
    const Cell q2 = q[(z7 + 2u) * stride + elem];
    const Cell q3 = q[(z7 + 3u) * stride + elem];
    const Cell q4 = q[(z7 + 4u) * stride + elem];
    const Cell q5 = q[(z7 + 5u) * stride + elem];
    const Cell q6 = q[(z7 + 6u) * stride + elem];
    return wino_q7_fold(q0, q1, q2, q3, q4, q5, q6, m);
}

inline uchar4 wino_acc_mod(uchar4 previous, uchar4 value, uint16_t m) {
    return wino_acc_mod4(previous, value, m);
}

inline WinoUchar8 wino_acc_mod(WinoUchar8 previous, WinoUchar8 value, uint16_t m) {
    return wino_acc_mod8(previous, value, m);
}

template <bool Accum, typename Cell>
inline void wino_q7_store(
    device Cell *out, size_t plane, int row, int col, int rows, int width,
    Cell value, uint16_t m)
{
    if (row >= rows || col >= width) return;
    const size_t pos = plane + (size_t)row * (size_t)width + (size_t)col;
    if constexpr (Accum) {
        value = wino_acc_mod(out[pos], value, m);
    }
    out[pos] = value;
}

template <int Shift, bool Accum, typename Cell>
inline void wino_recombine_q7_vec_impl(
    device const Cell *Q_in, device Cell *C_rem, constant uint *moduli_u32,
    constant ozaki_mtl_wino_recomb_params_t &p, uint3 gid)
{
    const int n2 = p.n2 >> Shift;
    const int jj = (int)gid.x;
    const int ii = (int)gid.y;
    const int z = (int)gid.z;
    if (jj >= n2 || ii >= p.m2 || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const uint16_t m = (uint16_t)moduli_u32[t];
    const size_t qp = (size_t)(p.q_plane_stride4 >> (Shift - 2));
    const size_t elem = (size_t)ii * (size_t)n2 + (size_t)jj;
    const auto c = wino_q7_load(Q_in, (size_t)z * 7u, qp, elem, m);

    const int n = p.N >> Shift;
    const size_t base = (size_t)t * (size_t)p.M * (size_t)n;
    const int r1 = p.m2 + ii;
    const int c1 = n2 + jj;
    wino_q7_store<Accum>(C_rem, base, ii, jj, p.M, n, c.c11, m);
    wino_q7_store<Accum>(C_rem, base, ii, c1, p.M, n, c.c12, m);
    wino_q7_store<Accum>(C_rem, base, r1, jj, p.M, n, c.c21, m);
    wino_q7_store<Accum>(C_rem, base, r1, c1, p.M, n, c.c22, m);
}

kernel void wino_recombine_q7_vec8(
    device const WinoUchar8 *Q_in8 [[buffer(0)]],
    device WinoUchar8 *C_rem8 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_wino_recomb_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{ wino_recombine_q7_vec_impl<3, false>(Q_in8, C_rem8, moduli_u32, p, gid); }

kernel void wino_recombine_q7_vec8_acc(
    device const WinoUchar8 *Q_in8 [[buffer(0)]],
    device WinoUchar8 *C_rem8 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_wino_recomb_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{ wino_recombine_q7_vec_impl<3, true>(Q_in8, C_rem8, moduli_u32, p, gid); }

kernel void wino_recombine_q7_vec4(
    device const uchar4 *Q_in4 [[buffer(0)]],
    device uchar4 *C_rem4 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_wino_recomb_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{ wino_recombine_q7_vec_impl<2, false>(Q_in4, C_rem4, moduli_u32, p, gid); }

kernel void wino_recombine_q7_vec4_acc(
    device const uchar4 *Q_in4 [[buffer(0)]],
    device uchar4 *C_rem4 [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_wino_recomb_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{ wino_recombine_q7_vec_impl<2, true>(Q_in4, C_rem4, moduli_u32, p, gid); }

template <bool Accum>
inline void wino_recombine_q7_impl(
    device const uchar4 *Q_in4,
    device uint8_t *C_rem,
    constant uint *moduli_u32,
    constant ozaki_mtl_wino_recomb_params_t &p,
    uint3 gid)
{
    const int n2_4 = p.n2 >> 2;
    const int jj4  = (int)gid.x;
    const int ii   = (int)gid.y;
    const int z    = (int)gid.z;
    if (jj4 >= n2_4 || ii >= p.m2 || z >= p.num_slices) return;

    const int t = p.slice_begin + z;
    const uint16_t m = (uint16_t)moduli_u32[t];

    const size_t qp = (size_t)p.q_plane_stride4;
    const size_t elem = (size_t)ii * (size_t)n2_4 + (size_t)jj4;
    const size_t z7 = (size_t)z * 7u;

    const auto c = wino_q7_load(Q_in4, z7, qp, elem, m);

    const size_t c_base = (size_t)t * (size_t)p.M * (size_t)p.N;
    const int col0 = jj4 << 2;
    const int col1 = p.n2 + col0;
    const int r1   = p.m2 + ii;

    const uint8_t a11[4] = {c.c11.x, c.c11.y, c.c11.z, c.c11.w};
    const uint8_t a12[4] = {c.c12.x, c.c12.y, c.c12.z, c.c12.w};
    const uint8_t a21[4] = {c.c21.x, c.c21.y, c.c21.z, c.c21.w};
    const uint8_t a22[4] = {c.c22.x, c.c22.y, c.c22.z, c.c22.w};

    if (ii < p.M) {
        const size_t ro = c_base + (size_t)ii * (size_t)p.N;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            if (col0 + l < p.N) {
                const size_t pos = ro + (size_t)(col0 + l);
                C_rem[pos] = Accum ? wino_acc_mod1(C_rem[pos], a11[l], m) : a11[l];
            }
            if (col1 + l < p.N) {
                const size_t pos = ro + (size_t)(col1 + l);
                C_rem[pos] = Accum ? wino_acc_mod1(C_rem[pos], a12[l], m) : a12[l];
            }
        }
    }
    if (r1 < p.M) {
        const size_t ro = c_base + (size_t)r1 * (size_t)p.N;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            if (col0 + l < p.N) {
                const size_t pos = ro + (size_t)(col0 + l);
                C_rem[pos] = Accum ? wino_acc_mod1(C_rem[pos], a21[l], m) : a21[l];
            }
            if (col1 + l < p.N) {
                const size_t pos = ro + (size_t)(col1 + l);
                C_rem[pos] = Accum ? wino_acc_mod1(C_rem[pos], a22[l], m) : a22[l];
            }
        }
    }
}

kernel void wino_recombine_q7(
    device const uchar4 *Q_in4 [[buffer(0)]],
    device uint8_t *C_rem [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_wino_recomb_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{ wino_recombine_q7_impl<false>(Q_in4, C_rem, moduli_u32, p, gid); }

kernel void wino_recombine_q7_acc(
    device const uchar4 *Q_in4 [[buffer(0)]],
    device uint8_t *C_rem [[buffer(1)]],
    constant uint *moduli_u32 [[buffer(2)]],
    constant ozaki_mtl_wino_recomb_params_t &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{ wino_recombine_q7_impl<true>(Q_in4, C_rem, moduli_u32, p, gid); }

/* ============================================================================
 * 4. Individual Single-Expr Builders (for ultra-low-scratch slice-0 aliasing)
 * ============================================================================ */
template <int ExprId>
inline char4 wino_eval_char4(
    char4 q11, char4 q12, char4 q21, char4 q22,
    uint32_t m_val, short4 mv, short4 h)
{
    short4 s;
    if (ExprId == 0)      s = short4(q21) + short4(q22);
    else if (ExprId == 1) s = short4(q21) + short4(q22) - short4(q11);
    else if (ExprId == 2) s = short4(q11) - short4(q21);
    else if (ExprId == 3) s = short4(q11) + short4(q12) - short4(q21) - short4(q22);
    else if (ExprId == 4) s = short4(q12) - short4(q11);
    else if (ExprId == 5) s = short4(q11) - short4(q12) + short4(q22);
    else if (ExprId == 6) s = short4(q22) - short4(q12);
    else                  s = short4(q11) - short4(q12) - short4(q21) + short4(q22);

    if (ExprId == 3 || ExprId == 7) {
        return wino_center_reduce_k4_s4(s, mv, h, m_val);
    }
    return wino_center_reduce_k2_s4(s, mv, h, m_val);
}

template <int ExprId>
inline void wino_build_expr_impl(
    device const WinoChar8 *src8,
    device WinoChar8 *dst8,
    constant ozaki_mtl_wino_build_params_t &p,
    uint2 gid)
{
    const int kk8 = (int)gid.x;
    const int rr  = (int)gid.y;
    if (kk8 >= p.k2_8 || rr >= p.rows) return;

    const size_t rs8  = (size_t)p.src_row_stride8;
    const size_t base = (size_t)p.src_base8;
    const size_t r0   = (size_t)rr * rs8;
    const size_t r1   = (size_t)(p.rows + rr) * rs8;
    const size_t c0   = (size_t)kk8;
    const size_t c1   = (size_t)(p.k2_8 + kk8);

    constexpr bool is_b = (ExprId >= 4);
    WinoChar8 q11 = {char4(0), char4(0)};
    WinoChar8 q12 = {char4(0), char4(0)};
    WinoChar8 q21 = {char4(0), char4(0)};
    WinoChar8 q22 = {char4(0), char4(0)};

    if (!is_b) {
        if (ExprId == 1 || ExprId == 2 || ExprId == 3) q11 = src8[base + r0 + c0];
        if (ExprId == 3)                               q12 = src8[base + r0 + c1];
        if (ExprId == 0 || ExprId == 1 || ExprId == 2 || ExprId == 3) q21 = src8[base + r1 + c0];
        if (ExprId == 0 || ExprId == 1 || ExprId == 3) q22 = src8[base + r1 + c1];
    } else {
        if (ExprId == 4 || ExprId == 5 || ExprId == 7) q11 = src8[base + r0 + c0];
        if (ExprId == 4 || ExprId == 5 || ExprId == 6 || ExprId == 7) q12 = src8[base + r1 + c0];
        if (ExprId == 7)                               q21 = src8[base + r0 + c1];
        if (ExprId == 5 || ExprId == 6 || ExprId == 7) q22 = src8[base + r1 + c1];
    }

    const uint32_t m_val = p.m_val;
    const short4 mv = short4((int16_t)m_val);
    const short4 h  = short4((int16_t)(m_val >> 1));

    WinoChar8 out = {
        wino_eval_char4<ExprId>(q11.v0, q12.v0, q21.v0, q22.v0, m_val, mv, h),
        wino_eval_char4<ExprId>(q11.v1, q12.v1, q21.v1, q22.v1, m_val, mv, h)
    };
    dst8[(size_t)rr * (size_t)p.k2_8 + (size_t)kk8] = out;
}

#define OZAKI_DEFINE_WINO_BUILD(NAME, ID)                                          \
kernel void NAME(                                                                  \
    device const WinoChar8 *src8 [[buffer(0)]],                                    \
    device WinoChar8 *dst8 [[buffer(1)]],                                          \
    constant ozaki_mtl_wino_build_params_t &p [[buffer(2)]],                       \
    uint2 gid [[thread_position_in_grid]])                                         \
{                                                                                  \
    wino_build_expr_impl<ID>(src8, dst8, p, gid);                                  \
}

OZAKI_DEFINE_WINO_BUILD(wino_build_s1, 0)
OZAKI_DEFINE_WINO_BUILD(wino_build_s2, 1)
OZAKI_DEFINE_WINO_BUILD(wino_build_s3, 2)
OZAKI_DEFINE_WINO_BUILD(wino_build_s4, 3)
OZAKI_DEFINE_WINO_BUILD(wino_build_t1, 4)
OZAKI_DEFINE_WINO_BUILD(wino_build_t2, 5)
OZAKI_DEFINE_WINO_BUILD(wino_build_t3, 6)
OZAKI_DEFINE_WINO_BUILD(wino_build_t4, 7)

/* ============================================================================
 * 5. Batched Zero-Q[7] Fused-Epilogue Winograd-7 GEMMs (tgid.z = wave slices!)
 * ============================================================================ */
template <int EpMode, bool Aligned>
inline void wino_apply_epilogue_elem(
    uint q, int r, int c, uint m_val,
    device uint8_t *T_tmp,
    device uint8_t *C_rem,
    size_t c_plane_off,
    constant ozaki_mtl_wino_gemm_params_t &p)
{
    const size_t tmp_pos = (size_t)r * (size_t)p.n2 + (size_t)c;
    if (EpMode == 0) {
        T_tmp[tmp_pos] = (uint8_t)q;
    } else if (EpMode == 1) {
        const int orow = p.c_row_off + r;
        const int ocol = p.c_col_off + c;
        if (Aligned || (orow < p.M && ocol < p.N)) {
            const uint t0 = (uint)T_tmp[tmp_pos];
            const size_t cpos = c_plane_off + (size_t)orow * (size_t)p.N + (size_t)ocol;
            C_rem[cpos] = (m_val == 256u)
                ? (uint8_t)(t0 + q)
                : (uint8_t)wino_add_mod(t0, q, m_val);
        }
    } else if (EpMode == 2) {
        const uint t0 = (uint)T_tmp[tmp_pos];
        T_tmp[tmp_pos] = (m_val == 256u)
            ? (uint8_t)(t0 + q)
            : (uint8_t)wino_add_mod(t0, q, m_val);
    } else if (EpMode == 3) {
        const int orow = p.c_row_off + r;
        const int ocol = p.c_col_off + c;
        if (Aligned || (orow < p.M && ocol < p.N)) {
            const uint t0 = (uint)T_tmp[tmp_pos];
            const size_t cpos = c_plane_off + (size_t)orow * (size_t)p.N + (size_t)ocol;
            C_rem[cpos] = (m_val == 256u)
                ? (uint8_t)(t0 - q)
                : (uint8_t)wino_sub_mod(t0, q, m_val);
        }
    } else {
        const int col12 = p.n2 + c;
        if (Aligned || (r < p.M && col12 < p.N)) {
            const size_t pos12 = c_plane_off + (size_t)r * (size_t)p.N + (size_t)col12;
            const uint c12 = (uint)C_rem[pos12];
            C_rem[pos12] = (m_val == 256u)
                ? (uint8_t)(c12 + q)
                : (uint8_t)wino_add_mod(c12, q, m_val);
        }
        const int row22 = p.m2 + r;
        if (Aligned || (row22 < p.M && col12 < p.N)) {
            const uint t0 = (uint)T_tmp[tmp_pos];
            const size_t pos22 = c_plane_off + (size_t)row22 * (size_t)p.N + (size_t)col12;
            C_rem[pos22] = (m_val == 256u)
                ? (uint8_t)(t0 + q)
                : (uint8_t)wino_add_mod(t0, q, m_val);
        }
    }
}

template <int EpMode, bool Aligned, typename CoopT>
inline void wino_run_epilogue(
    thread CoopT &cT,
    uint2 tile,
    uint m_val,
    device uint8_t *T_tmp,
    device uint8_t *C_rem,
    size_t c_plane_off,
    constant ozaki_mtl_wino_gemm_params_t &p)
{
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    const int base_row = (int)(tile.y * SM);
    const int base_col = (int)(tile.x * SN);
    if (m_val == 256u) {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint q = as_type<uint>(cT[i]) & 255u;
                wino_apply_epilogue_elem<EpMode, Aligned>(
                    q, base_row + idx[1], base_col + idx[0], 256u, T_tmp, C_rem, c_plane_off, p);
            }
        }
    } else {
        const uint recip = mod_reciprocal.value[m_val];
        const uint bias  = mod_bias_i32.value[m_val];
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint r = reduce_u32(as_type<uint>(cT[i]) ^ 0x80000000u, m_val, recip);
                const uint q = (r >= bias) ? (r - bias) : (r + m_val - bias);
                wino_apply_epilogue_elem<EpMode, Aligned>(
                    q, base_row + idx[1], base_col + idx[0], m_val, T_tmp, C_rem, c_plane_off, p);
            }
        }
    }
}

template <int EpMode, bool AStrided, bool BStrided, bool Aligned>
inline void wino_gemm_single_k_impl(
    device int8_t *A_ptr,
    device int8_t *B_ptr,
    device uint8_t *T_tmp_base,
    device uint8_t *C_rem,
    constant uint *moduli_u32,
    constant ozaki_mtl_wino_gemm_params_t &p,
    uint3 tgid)
{
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    const uint2 tile = swizzle_tile_xy(tgid.xy, p.n2 / SN, p.m2 / SM, p.swizzle_log2);
    const size_t z = (size_t)tgid.z;
    const size_t a_off = (size_t)p.a_off + z * (size_t)p.a_slice_stride;
    const size_t b_off = (size_t)p.b_off + z * (size_t)p.b_slice_stride;
    device uint8_t *T_tmp = T_tmp_base + z * (size_t)p.tmp_slice_stride;
    const size_t c_plane_off = (size_t)p.c_plane_off + z * (size_t)p.M * (size_t)p.N;
    const uint m_val = moduli_u32[p.slice_begin + (int)tgid.z];

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<OZAKI_TILE_NSG>> op;

    auto A = mpp_panel<AStrided>(A_ptr + a_off, p.m2, p.k2, p.a_row_stride);
    auto B = mpp_panel<BStrided>(B_ptr + b_off, p.n2, p.k2, p.b_row_stride);
    auto mA = A.slice(0, (int)(tile.y * SM));
    auto mB = B.slice(0, (int)(tile.x * SN));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    op.run(mA, mB, cT);
    wino_run_epilogue<EpMode, Aligned>(cT, tile, m_val, T_tmp, C_rem, c_plane_off, p);
}

#define OZAKI_DEFINE_WINO_GEMM(NAME, EP, ASTR, BSTR, ALN)                           \
kernel void NAME(                                                                   \
    device int8_t *A_ptr [[buffer(0)]],                                             \
    device int8_t *B_ptr [[buffer(1)]],                                             \
    device uint8_t *T_tmp [[buffer(2)]],                                            \
    device uint8_t *C_rem [[buffer(3)]],                                            \
    constant uint *moduli_u32 [[buffer(4)]],                                        \
    constant ozaki_mtl_wino_gemm_params_t &p [[buffer(5)]],                         \
    uint3 tgid [[threadgroup_position_in_grid]])                                    \
{                                                                                   \
    wino_gemm_single_k_impl<EP, ASTR, BSTR, ALN>(A_ptr, B_ptr, T_tmp, C_rem, moduli_u32, p, tgid); \
}

OZAKI_DEFINE_WINO_GEMM(wino_gemm_q0_store_tmp,       0, true,  true,  true)
OZAKI_DEFINE_WINO_GEMM(wino_gemm_q1_add_c_aligned,   1, true,  true,  true)
OZAKI_DEFINE_WINO_GEMM(wino_gemm_q1_add_c_general,   1, true,  true,  false)
OZAKI_DEFINE_WINO_GEMM(wino_gemm_q56_acc_tmp,        2, false, false, true)
OZAKI_DEFINE_WINO_GEMM(wino_gemm_q2_add_c_aligned,   1, false, true,  true)
OZAKI_DEFINE_WINO_GEMM(wino_gemm_q2_add_c_general,   1, false, true,  false)
OZAKI_DEFINE_WINO_GEMM(wino_gemm_q3_sub_c_aligned,   3, true,  false, true)
OZAKI_DEFINE_WINO_GEMM(wino_gemm_q3_sub_c_general,   3, true,  false, false)
OZAKI_DEFINE_WINO_GEMM(wino_gemm_q4_dual_c_aligned,  4, false, false, true)
OZAKI_DEFINE_WINO_GEMM(wino_gemm_q4_dual_c_general,  4, false, false, false)

/* Multi-K-block fallback kernels (Apple8/M2 when k2 > max_safe_k_block) */
template <bool Final, typename Residue>
inline void wino_kblock(device int8_t *A_ptr, device int8_t *B_ptr,
                        device Residue *Q_acc_base, device uint8_t *T_tmp_base, device uint8_t *C_rem,
                        constant uint *moduli_u32, constant ozaki_mtl_wino_gemm_params_t &p, uint3 tgid) {
    if (p.k_len <= 0) return;
    constexpr int SM = OZAKI_TILE_SM;
    constexpr int SN = OZAKI_TILE_SN;
    const uint2 tile = swizzle_tile_xy(tgid.xy, p.n2 / SN, p.m2 / SM, p.swizzle_log2);
    const size_t z = (size_t)tgid.z;
    const size_t a_off = (size_t)p.a_off + z * (size_t)p.a_slice_stride + (size_t)p.k_offset;
    const size_t b_off = (size_t)p.b_off + z * (size_t)p.b_slice_stride + (size_t)p.k_offset;
    device Residue *Q = Q_acc_base + z * p.tmp_slice_stride;
    auto cT = mpp_integer_tile<true, true>(
        A_ptr + a_off, B_ptr + b_off, tile, p.m2, p.n2, p.k_len, p.a_row_stride, p.b_row_stride);
    const uint m_val = moduli_u32[p.slice_begin + int(tgid.z)];
    const uint recip = mod_reciprocal.value[m_val], bias = mod_bias_i32.value[m_val];

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        const int r = int(tile.y * SM) + idx[1], c = int(tile.x * SN) + idx[0];
        const size_t pos = size_t(r) * p.n2 + size_t(c);
        const uint q = wino_partial(cT[i], m_val, recip, bias, Q, pos, p.accum_q_in != 0);
        if constexpr (!Final) {
            Q[pos] = uint8_t(q);
        } else {
            device uint8_t *T_tmp = T_tmp_base + z * p.tmp_slice_stride;
            const size_t c_plane_off = p.c_plane_off + z * p.M * p.N;
            if (p.ep_mode == 0) {
                wino_apply_epilogue_elem<0, false>(q, r, c, m_val, T_tmp, C_rem, c_plane_off, p);
            } else if (p.ep_mode == 1) {
                wino_apply_epilogue_elem<1, false>(q, r, c, m_val, T_tmp, C_rem, c_plane_off, p);
            } else if (p.ep_mode == 2) {
                wino_apply_epilogue_elem<2, false>(q, r, c, m_val, T_tmp, C_rem, c_plane_off, p);
            } else if (p.ep_mode == 3) {
                wino_apply_epilogue_elem<3, false>(q, r, c, m_val, T_tmp, C_rem, c_plane_off, p);
            } else {
                wino_apply_epilogue_elem<4, false>(q, r, c, m_val, T_tmp, C_rem, c_plane_off, p);
            }
        }
    }
}

kernel void wino_gemm_kblock_accum(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *Q_acc_base [[buffer(2)]],
    constant uint *moduli_u32 [[buffer(3)]],
    constant ozaki_mtl_wino_gemm_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    wino_kblock<false>(A_ptr, B_ptr, Q_acc_base, nullptr, nullptr, moduli_u32, p, tgid);
}

kernel void wino_gemm_kblock_epilogue(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *T_tmp_base [[buffer(2)]],
    device uint8_t *C_rem [[buffer(3)]],
    device const uint8_t *Q_acc_base [[buffer(4)]],
    constant uint *moduli_u32 [[buffer(5)]],
    constant ozaki_mtl_wino_gemm_params_t &p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    wino_kblock<true>(A_ptr, B_ptr, Q_acc_base, T_tmp_base, C_rem, moduli_u32, p, tgid);
}

#elif defined(OZAKI_WINO_FUSED_CRT_REAL)

/* ============================================================================
 * Direct Winograd Q7[s*7, m2, n2] -> Real CRT -> FP64 C
 *    Compiled appended to ozaki_crt.metal (reuses exact CRT constants & RNE!).
 *    Zero C_rem allocation, zero C_rem write, zero C_rem read!
 * ============================================================================ */

template <int S, bool UseEp, int Limbs>
inline void wino_fused_real_store(
    device uint2 *C_out, int row, int col, int mu, int nu,
    thread const WinoCrtPartial<Limbs> &p, constant ozaki_mtl_wino_fused_crt_params_t &wp,
    constant ozaki_mtl_crt_epilogue_t &ep)
{
    if (row >= wp.M || col >= wp.N) return;
    const size_t idx = (size_t)row * (size_t)ep.c_row_stride + (size_t)col;
    if constexpr (UseEp) {
        const int scale = -(mu + nu);
        uint2 value = crt_finish_epilogue<CrtTables<S>, 0>(p.limb, p.approx, scale, ep);
        C_out[idx] = (ep.beta_kind == 0) ? value : apply_beta_u2(value, C_out[idx], ep);
    } else {
        const int scale = clamp_f64_scale(-((int64_t)mu + (int64_t)nu));
        C_out[idx] = crt_finish<CrtTables<S>, 0>(p.limb, p.approx, scale);
    }
}

/* Fast 4-quadrant fused Q7 -> Real CRT for s=14 and s=16.
 * TG = (128, 1, 1) reads 128B cache lines from each Q7 plane. */
template <int S, bool UseEp>
inline void wino_fused_q7_crt_const_impl(
    device const uint8_t *Q7, device const int32_t *mu_A, device const int32_t *nu_B,
    device uint2 *C_out, constant ozaki_mtl_wino_fused_crt_params_t &wp,
    constant ozaki_mtl_crt_epilogue_t &ep, uint2 gid)
{
    const int jj = (int)gid.x;
    const int ii = (int)gid.y;
    if (jj >= wp.n2 || ii >= wp.m2) return;

    const size_t qp = (size_t)wp.q_plane_stride;
    const size_t elem = (size_t)ii * (size_t)wp.n2 + (size_t)jj;
    WinoCrtPartial<S / 2> p11{}, p12{}, p21{}, p22{};

    #pragma unroll
    for (int t = 0; t < S; ++t) {
        const size_t b7 = (size_t)t * 7u;
        const int q0 = (int)Q7[(b7 + 0u) * qp + elem];
        const int q1 = (int)Q7[(b7 + 1u) * qp + elem];
        const int q2 = (int)Q7[(b7 + 2u) * qp + elem];
        const int q3 = (int)Q7[(b7 + 3u) * qp + elem];
        const int q4 = (int)Q7[(b7 + 4u) * qp + elem];
        const int q5 = (int)Q7[(b7 + 5u) * qp + elem];
        const int q6 = (int)Q7[(b7 + 6u) * qp + elem];
        const int u2 = q0 + q5;
        const int u3 = u2 + q6;
        const int u4 = u2 + q4;
        const uint m = kRealModuli[t];
        const uint r11 = wino_fused_reduce<true>(q0 + q1, m);
        const uint r12 = wino_fused_reduce<true>(u4 + q2, m);
        const uint r21 = wino_fused_reduce<true>(u3 - q3, m);
        const uint r22 = wino_fused_reduce<true>(u3 + q4, m);
        const float qw = CrtTables<S>::quotient_weight(t);
        crt_accumulate_limbs<CrtTables<S>, 0>(p11.limb, r11, t);
        p11.approx = fma(float(r11), qw, p11.approx);
        crt_accumulate_limbs<CrtTables<S>, 0>(p12.limb, r12, t);
        p12.approx = fma(float(r12), qw, p12.approx);
        crt_accumulate_limbs<CrtTables<S>, 0>(p21.limb, r21, t);
        p21.approx = fma(float(r21), qw, p21.approx);
        crt_accumulate_limbs<CrtTables<S>, 0>(p22.limb, r22, t);
        p22.approx = fma(float(r22), qw, p22.approx);
    }

    const int r0 = ii, r1 = wp.m2 + ii, c0 = jj, c1 = wp.n2 + jj;
    const int mu0 = (r0 < wp.M) ? mu_A[r0] : 0;
    const int mu1 = (r1 < wp.M) ? mu_A[r1] : 0;
    const int nu0 = (c0 < wp.N) ? nu_B[c0] : 0;
    const int nu1 = (c1 < wp.N) ? nu_B[c1] : 0;
    wino_fused_real_store<S, UseEp>(C_out, r0, c0, mu0, nu0, p11, wp, ep);
    wino_fused_real_store<S, UseEp>(C_out, r0, c1, mu0, nu1, p12, wp, ep);
    wino_fused_real_store<S, UseEp>(C_out, r1, c0, mu1, nu0, p21, wp, ep);
    wino_fused_real_store<S, UseEp>(C_out, r1, c1, mu1, nu1, p22, wp, ep);
}

kernel void wino_fused_q7_crt_const_s14_u2(
    device const uint8_t *Q7 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_wino_fused_crt_params_t &wp [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{ wino_fused_q7_crt_const_impl<14, false>(Q7, mu_A, nu_B, C_out, wp, ep, gid); }

kernel void wino_fused_q7_crt_const_ep_s14_u2(
    device const uint8_t *Q7 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_wino_fused_crt_params_t &wp [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{ wino_fused_q7_crt_const_impl<14, true>(Q7, mu_A, nu_B, C_out, wp, ep, gid); }

kernel void wino_fused_q7_crt_const_s16_u2(
    device const uint8_t *Q7 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_wino_fused_crt_params_t &wp [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{ wino_fused_q7_crt_const_impl<16, false>(Q7, mu_A, nu_B, C_out, wp, ep, gid); }

kernel void wino_fused_q7_crt_const_ep_s16_u2(
    device const uint8_t *Q7 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_wino_fused_crt_params_t &wp [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{ wino_fused_q7_crt_const_impl<16, true>(Q7, mu_A, nu_B, C_out, wp, ep, gid); }

/* General fused Q7 -> Real CRT for ANY s in [1..24], ANY alpha/beta/ldc (gid.z in 0..3) */
kernel void wino_fused_q7_crt_general_u2(
    device const uint8_t *Q7 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    constant ozaki_mtl_wino_fused_crt_params_t &wp [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    const int jj  = (int)gid.x;
    const int ii  = (int)gid.y;
    const int qid = (int)gid.z;
    if (jj >= wp.n2 || ii >= wp.m2 || qid >= 4) return;
    const int row = ((qid >> 1) * wp.m2) + ii;
    const int col = ((qid & 1)  * wp.n2) + jj;
    if (row >= wp.M || col >= wp.N) return;

    const size_t qp   = (size_t)wp.q_plane_stride;
    const size_t elem = (size_t)ii * (size_t)wp.n2 + (size_t)jj;

    uint partial[OZAKI_MTL_MAX_LIMBS] = {};
    float f_approx = 0.0f;
    for (int t = 0; t < p.s; ++t) {
        const uint ct = wino_fused_quad1<true>(Q7, (size_t)t * 7u, qp, elem, qid, p.m[t]);
        for (int k = 0; k < p.Mi_yi_nlimbs[t]; ++k) {
            partial[k] += ct * (uint)p.Mi_yi_limbs[t][k];
        }
        f_approx = fma((float)ct, p.q_weight_f32[t], f_approx);
    }

    uint16_t Y[OZAKI_MTL_MAX_LIMBS];
    uint carry = 0u;
    int nY = p.M_nlimbs;
    for (int k = 0; k < nY; ++k) {
        uint value = partial[k] + carry;
        Y[k] = (uint16_t)value;
        carry = value >> 16;
    }
    if (carry && nY < OZAKI_MTL_MAX_LIMBS) Y[nY++] = (uint16_t)carry;
    nY = trim_limbs(Y, nY);

    int q = (int)floor(f_approx + 0.5f);
    if (q < 0) q = 0;

    uint16_t Q[OZAKI_MTL_MAX_LIMBS];
    for (int l = 0; l < OZAKI_MTL_MAX_LIMBS; ++l) Q[l] = 0u;
    int nQ = 0;
    if (q > 0) {
        limbs_add_mul_u16(Q, &nQ, p.M_limbs, p.M_nlimbs, (uint16_t)q);
    }

    uint16_t mag[OZAKI_MTL_MAX_LIMBS];
    for (int l = 0; l < OZAKI_MTL_MAX_LIMBS; ++l) mag[l] = 0u;
    int sign = 0, nmag = 0;
    if (limbs_cmp_tt(Y, nY, Q, nQ) >= 0) {
        sign = 0;
        limbs_sub_tt(Y, nY, Q, nQ, mag, &nmag);
    } else {
        sign = 1;
        limbs_sub_tt(Q, nQ, Y, nY, mag, &nmag);
    }
    if (limbs_cmp(mag, nmag, p.M_half_limbs, p.M_half_nlimbs) > 0) {
        limbs_sub_ct(p.M_limbs, p.M_nlimbs, mag, nmag, mag, &nmag);
        sign ^= 1;
    }

    const int scale = -(mu_A[row] + nu_B[col]);
    const uint2 p_val = limbs_mul_alpha_to_f64_rne_u2(sign, mag, nmag, scale, ep);
    const size_t c_idx = (size_t)row * (size_t)ep.c_row_stride + (size_t)col * (size_t)ep.c_col_stride;
    C_out[c_idx] = (ep.beta_kind == 0) ? p_val : apply_beta_u2(p_val, C_out[c_idx], ep);
}

#elif defined(OZAKI_WINO_FUSED_CRT_Z2M)

// When full encoded matrices exceed the profile limit, encode one wave
// directly into A7/B7. Reuse the ordinary Gaussian-CRT digit arithmetic.
inline void wino_z2m_enc_pair_general(
    EncElem er, EncElem ei,
    uint m, uint rt, uint recip, uint r48, uint r32, uint r16, uint hc,
    thread int8_t &out_p, thread int8_t &out_m)
{
    uint ar  = mod_general_u32(er, m, recip, r48, r32, r16);
    uint rai = reduce_u32(rt * mod_general_u32(ei, m, recip, r48, r32, r16), m, recip);
    uint up  = ar + rai; if (up >= m) up -= m;
    uint um  = (ar >= rai) ? (ar - rai) : (ar + m - rai);
    out_p = (up >= hc) ? (int8_t)((int32_t)up - (int32_t)m) : (int8_t)up;
    out_m = (um >= hc) ? (int8_t)((int32_t)um - (int32_t)m) : (int8_t)um;
}

// Both views have one unit stride. Only form an address for an active lane.
template <bool OperandB>
inline void wino_z2m_slow(
    device const uint4 *src, constant ozaki_mtl_wino_wave_params_t &p,
    int row, int k, int shift, uint m, uint rt, uint recip, uint r48, uint r32, uint r16, uint hc,
    thread char2 &out_p, thread char2 &out_m)
{
    const size_t step = OperandB ? p.elem_stride : 1u;
    const size_t base = OperandB ? (size_t)row : (size_t)row * p.vec_stride;
    int8_t p0 = 0, m0 = 0, p1 = 0, m1 = 0;
    if (row < p.rows && k < p.cols) {
        const uint4 z = src[base + (size_t)k * step];
        wino_z2m_enc_pair_general(prep_encode_u2(z.xy, shift), prep_encode_u2(z.zw, shift),
                                  m, rt, recip, r48, r32, r16, hc, p0, m0);
    }
    if (row < p.rows && k + 1 < p.cols) {
        const uint4 z = src[base + (size_t)(k + 1) * step];
        wino_z2m_enc_pair_general(prep_encode_u2(z.xy, shift), prep_encode_u2(z.zw, shift),
                                  m, rt, recip, r48, r32, r16, hc, p1, m1);
    }
    out_p = char2(p0, p1);
    out_m = char2(m0, m1);
}

inline char2 wino_center_reduce_k2_s2_odd(short2 s, short2 mv, short2 h) {
    s = select(s, s - mv, s > h);
    s = select(s, s + mv, s < -h);
    return char2(s);
}

inline void wino_stage_a7_c2_odd(
    char2 a11, char2 a12, char2 a21, char2 a22,
    uint m_val, threadgroup char2 *stage, uint row_stride, uint ry, uint kx)
{
    const short2 mv = short2((int16_t)m_val);
    const short2 h  = short2((int16_t)(m_val >> 1));
    const char2 s1 = wino_center_reduce_k2_s2_odd(short2(a21) + short2(a22), mv, h);
    const char2 s2 = wino_center_reduce_k2_s2_odd(short2(s1)  - short2(a11), mv, h);
    const char2 s3 = wino_center_reduce_k2_s2_odd(short2(a11) - short2(a21), mv, h);
    const char2 s4 = wino_center_reduce_k2_s2_odd(short2(a12) - short2(s2),  mv, h);
    const uint base = ry * 64u + kx;
    stage[0u * row_stride + base] = a11;
    stage[1u * row_stride + base] = a12;
    stage[2u * row_stride + base] = s4;
    stage[3u * row_stride + base] = a22;
    stage[4u * row_stride + base] = s1;
    stage[5u * row_stride + base] = s2;
    stage[6u * row_stride + base] = s3;
}

inline void wino_stage_b7_c2_odd(
    char2 b11, char2 b12, char2 b21, char2 b22,
    uint m_val, threadgroup char2 *stage, uint row_stride, uint ry, uint kx)
{
    const short2 mv = short2((int16_t)m_val);
    const short2 h  = short2((int16_t)(m_val >> 1));
    const char2 t1 = wino_center_reduce_k2_s2_odd(short2(b12) - short2(b11), mv, h);
    const char2 t2 = wino_center_reduce_k2_s2_odd(short2(b22) - short2(t1),  mv, h);
    const char2 t3 = wino_center_reduce_k2_s2_odd(short2(b22) - short2(b12), mv, h);
    const char2 t4 = wino_center_reduce_k2_s2_odd(short2(t2)  - short2(b21), mv, h);
    const uint base = ry * 64u + kx;
    stage[0u * row_stride + base] = b11;
    stage[1u * row_stride + base] = b21;
    stage[2u * row_stride + base] = b22;
    stage[3u * row_stride + base] = t4;
    stage[4u * row_stride + base] = t1;
    stage[5u * row_stride + base] = t2;
    stage[6u * row_stride + base] = t3;
}

// A uses 4 rows per group, B uses 8 and reuses its transpose tile.
// The two signs of every modulus share a stage. Every lane reaches the
// barrier, including padding lanes which contribute zero digits.
template <bool OperandB>
inline void wino_z2m_flush(
    char2 q11, char2 q12, char2 q21, char2 q22, uint m,
    threadgroup char2 *stage, device char4 *out, size_t plane,
    constant ozaki_mtl_wino_wave_params_t &p, uint2 tgid, uint2 tid)
{
    constexpr uint height = OperandB ? 8u : 4u;
    if constexpr (OperandB)
        wino_stage_b7_c2_odd(q11, q12, q21, q22, m, stage, height * 64u, tid.y, tid.x);
    else
        wino_stage_a7_c2_odd(q11, q12, q21, q22, m, stage, height * 64u, tid.y, tid.x);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const char4 *stage4 = reinterpret_cast<threadgroup const char4 *>(stage);
    const uint flat = tid.y * 64u + tid.x;
    const uint lane = flat & 31u;
    const int k4 = (int)(tgid.x * 32u + lane);
    const int width = p.half_cols >> 2;
    for (uint idx = flat >> 5; idx < 7u * height; idx += 2u * height) {
        const int row = (int)(tgid.y * height + idx % height);
        if (row < p.half_rows && k4 < width) {
            out[(plane + idx / height) * p.dst_plane_stride_vec + (size_t)row * width + k4] =
                stage4[idx * 32u + lane];
        }
    }
}

template <bool OperandB>
inline void wino_z2m_slices(
    device const uint4 *src, device char4 *out, threadgroup char2 *stage,
    constant ozaki_mtl_z2m_moduli_buf_t &mbuf, constant ozaki_mtl_wino_wave_params_t &p,
    thread const uint *uh, thread const uint *ul, uint sign_mask, bool use_fast, bool is_zero,
    int row, int k, int sh0, int sh1, uint2 tgid, uint2 tid)
{
    for (int z = 0; z < p.num_slices; ++z) {
        const int t = p.slice_begin + z;
        const uint m_val = mbuf.m[t];
        char2 q11p = char2(0), q12p = char2(0), q21p = char2(0), q22p = char2(0);
        char2 q11m = char2(0), q12m = char2(0), q21m = char2(0), q22m = char2(0);

        if (!is_zero) {
            if (use_fast && (uint)t < 18u) {
                int8_t p0, m0, p1, m1;
                z2m_encode_std_pair(uh[0],  ul[0],  (sign_mask & (1u<<0))!=0u,  uh[1],  ul[1],  (sign_mask & (1u<<1))!=0u,  t, p0, m0);
                z2m_encode_std_pair(uh[2],  ul[2],  (sign_mask & (1u<<2))!=0u,  uh[3],  ul[3],  (sign_mask & (1u<<3))!=0u,  t, p1, m1);
                q11p = char2(p0, p1); q11m = char2(m0, m1);
                z2m_encode_std_pair(uh[4],  ul[4],  (sign_mask & (1u<<4))!=0u,  uh[5],  ul[5],  (sign_mask & (1u<<5))!=0u,  t, p0, m0);
                z2m_encode_std_pair(uh[6],  ul[6],  (sign_mask & (1u<<6))!=0u,  uh[7],  ul[7],  (sign_mask & (1u<<7))!=0u,  t, p1, m1);
                q12p = char2(p0, p1); q12m = char2(m0, m1);
                z2m_encode_std_pair(uh[8],  ul[8],  (sign_mask & (1u<<8))!=0u,  uh[9],  ul[9],  (sign_mask & (1u<<9))!=0u,  t, p0, m0);
                z2m_encode_std_pair(uh[10], ul[10], (sign_mask & (1u<<10))!=0u, uh[11], ul[11], (sign_mask & (1u<<11))!=0u, t, p1, m1);
                q21p = char2(p0, p1); q21m = char2(m0, m1);
                z2m_encode_std_pair(uh[12], ul[12], (sign_mask & (1u<<12))!=0u, uh[13], ul[13], (sign_mask & (1u<<13))!=0u, t, p0, m0);
                z2m_encode_std_pair(uh[14], ul[14], (sign_mask & (1u<<14))!=0u, uh[15], ul[15], (sign_mask & (1u<<15))!=0u, t, p1, m1);
                q22p = char2(p0, p1); q22m = char2(m0, m1);
            } else {
                const uint rt = mbuf.r[t];
                const uint recip = mod_reciprocal.value[m_val];
                const uint r48 = encode_r48.value[m_val];
                const uint r32 = encode_r32.value[m_val];
                const uint r16 = encode_r16.value[m_val];
                const uint hc  = (m_val + 1u) >> 1u;
                const int row1 = row + p.half_rows, k1 = k + p.half_cols;
                wino_z2m_slow<OperandB>(src, p, row, k, sh0, m_val, rt, recip, r48, r32, r16, hc, q11p, q11m);
                // For B the row index corresponds to the output column.
                wino_z2m_slow<OperandB>(src, p, OperandB ? row1 : row, OperandB ? k : k1,
                    OperandB ? sh1 : sh0, m_val, rt, recip, r48, r32, r16, hc, q12p, q12m);
                wino_z2m_slow<OperandB>(src, p, OperandB ? row : row1, OperandB ? k1 : k,
                    OperandB ? sh0 : sh1, m_val, rt, recip, r48, r32, r16, hc, q21p, q21m);
                wino_z2m_slow<OperandB>(src, p, row1, k1, sh1, m_val, rt, recip, r48, r32, r16, hc, q22p, q22m);
            }
        }
        const size_t plane = (size_t)z * 14u;
        wino_z2m_flush<OperandB>(q11p, q12p, q21p, q22p, m_val, stage, out, plane, p, tgid, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        wino_z2m_flush<OperandB>(q11m, q12m, q21m, q22m, m_val, stage, out, plane + 7u, p, tgid, tid);
        if (z + 1 < p.num_slices) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// A is contiguous along K. Each group loads 4 rows by 128 columns.
kernel void wino_wave_encode_a7_z2m(
    device const uint4 *A_u4 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device char4 *A7_out4 [[buffer(2)]],
    constant ozaki_mtl_z2m_moduli_buf_t &mbuf [[buffer(3)]],
    constant ozaki_mtl_wino_wave_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup char2 stage[7u * 4u * 64u];

    const int k2_2 = p.half_cols >> 1;
    const int kk2  = (int)(tgid.x * 64u + tid.x);
    const int rr   = (int)(tgid.y * 4u + tid.y);
    const bool in_bounds = (kk2 < k2_2 && rr < p.half_rows);

    const int r0 = rr;
    const int r1 = p.half_rows + rr;
    const int c0 = kk2 << 1;
    const int c1 = p.half_cols + c0;
    const int mu0 = (in_bounds && r0 < p.rows) ? mu_A[r0] : 0;
    const int mu1 = (in_bounds && r1 < p.rows) ? mu_A[r1] : 0;
    const size_t ro0 = (size_t)r0 * (size_t)p.vec_stride;
    const size_t ro1 = (size_t)r1 * (size_t)p.vec_stride;

    uint uh[16], ul[16];
    uint sign_mask = 0u;
    uint any_shift = 0u;
    uint all_zero  = ENC_FLAG_ZERO;

    if (in_bounds) {
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint4 z11 = (r0 < p.rows && c0 + l < p.cols) ? A_u4[ro0 + (size_t)(c0 + l)] : uint4(0u);
            const uint4 z12 = (r0 < p.rows && c1 + l < p.cols) ? A_u4[ro0 + (size_t)(c1 + l)] : uint4(0u);
            const uint4 z21 = (r1 < p.rows && c0 + l < p.cols) ? A_u4[ro1 + (size_t)(c0 + l)] : uint4(0u);
            const uint4 z22 = (r1 < p.rows && c1 + l < p.cols) ? A_u4[ro1 + (size_t)(c1 + l)] : uint4(0u);

            const EncElem er11 = prep_encode_u2(z11.xy, mu0), ei11 = prep_encode_u2(z11.zw, mu0);
            const EncElem er12 = prep_encode_u2(z12.xy, mu0), ei12 = prep_encode_u2(z12.zw, mu0);
            const EncElem er21 = prep_encode_u2(z21.xy, mu1), ei21 = prep_encode_u2(z21.zw, mu1);
            const EncElem er22 = prep_encode_u2(z22.xy, mu1), ei22 = prep_encode_u2(z22.zw, mu1);

            const int o = l * 2;
            uh[0  + o] = er11.u_hi; ul[0  + o] = er11.u_lo; uh[1  + o] = ei11.u_hi; ul[1  + o] = ei11.u_lo;
            uh[4  + o] = er12.u_hi; ul[4  + o] = er12.u_lo; uh[5  + o] = ei12.u_hi; ul[5  + o] = ei12.u_lo;
            uh[8  + o] = er21.u_hi; ul[8  + o] = er21.u_lo; uh[9  + o] = ei21.u_hi; ul[9  + o] = ei21.u_lo;
            uh[12 + o] = er22.u_hi; ul[12 + o] = er22.u_lo; uh[13 + o] = ei22.u_hi; ul[13 + o] = ei22.u_lo;

            sign_mask |= ((er11.flags & ENC_FLAG_SIGN) << (0  + o)) | ((ei11.flags & ENC_FLAG_SIGN) << (1  + o));
            sign_mask |= ((er12.flags & ENC_FLAG_SIGN) << (4  + o)) | ((ei12.flags & ENC_FLAG_SIGN) << (5  + o));
            sign_mask |= ((er21.flags & ENC_FLAG_SIGN) << (8  + o)) | ((ei21.flags & ENC_FLAG_SIGN) << (9  + o));
            sign_mask |= ((er22.flags & ENC_FLAG_SIGN) << (12 + o)) | ((ei22.flags & ENC_FLAG_SIGN) << (13 + o));

            any_shift |= (er11.flags | ei11.flags | er12.flags | ei12.flags |
                          er21.flags | ei21.flags | er22.flags | ei22.flags);
            all_zero  &= (er11.flags & ei11.flags & er12.flags & ei12.flags &
                          er21.flags & ei21.flags & er22.flags & ei22.flags);
        }
    }

    const bool use_fast = ((any_shift & ~(ENC_FLAG_SIGN | ENC_FLAG_ZERO)) == 0u && p.std_mod_tag != 0u);
    const bool is_zero  = (!in_bounds || (all_zero & ENC_FLAG_ZERO) != 0u);

    wino_z2m_slices<false>(A_u4, A7_out4, stage, mbuf, p, uh, ul, sign_mask, use_fast, is_zero,
                            r0, c0, mu0, mu1, tgid, tid);
}

// B is contiguous along N. Transpose 8 columns by 128 rows in threadgroup memory.
kernel void wino_wave_encode_b7_z2m(
    device const uint4 *B_u4 [[buffer(0)]],
    device const int32_t *nu_B [[buffer(1)]],
    device char4 *B7_out4 [[buffer(2)]],
    constant ozaki_mtl_z2m_moduli_buf_t &mbuf [[buffer(3)]],
    constant ozaki_mtl_wino_wave_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup uint4 tile[2][8][65];
    threadgroup int sh_tg[2][8];

    if (tid.y == 0u && tid.x < 8u) {
        const int n0 = (int)(tgid.y * 8u + tid.x);
        const int n1 = p.half_rows + n0;
        sh_tg[0][tid.x] = (n0 < p.rows) ? nu_B[n0] : 0;
        sh_tg[1][tid.x] = (n1 < p.rows) ? nu_B[n1] : 0;
    }

    uint uh[16], ul[16];
    uint sign_mask = 0u;
    uint any_shift = 0u;
    uint all_zero  = ENC_FLAG_ZERO;

    const size_t e_str = (size_t)p.elem_stride;
    const uint flat  = tid.y * 64u + tid.x;
    const uint n_loc = flat & 7u;
    const uint k_sub = flat >> 3;

    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int n_off = ((q & 1) != 0) ? p.half_rows : 0;
        const int k_off = ((q & 2) != 0) ? p.half_cols : 0;
        const int load_n = n_off + (int)(tgid.y * 8u + n_loc);
        const bool n_ok = (load_n < p.rows);
        #pragma unroll
        for (uint step = 0u; step < 2u; ++step) {
            const uint lk = step * 64u + k_sub;
            const int load_k = k_off + (int)(tgid.x * 128u + lk);
            tile[lk & 1u][n_loc][lk >> 1] = (n_ok && load_k < p.cols)
                ? B_u4[(size_t)load_k * e_str + (size_t)load_n] : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int sh = sh_tg[q & 1][tid.y];
        const int base_idx = q * 4;
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint4 zv = tile[l][tid.y][tid.x];
            const EncElem er = prep_encode_u2(zv.xy, sh);
            const EncElem ei = prep_encode_u2(zv.zw, sh);
            uh[base_idx + l * 2 + 0] = er.u_hi; ul[base_idx + l * 2 + 0] = er.u_lo;
            uh[base_idx + l * 2 + 1] = ei.u_hi; ul[base_idx + l * 2 + 1] = ei.u_lo;
            sign_mask |= ((er.flags & ENC_FLAG_SIGN) << (base_idx + l * 2 + 0));
            sign_mask |= ((ei.flags & ENC_FLAG_SIGN) << (base_idx + l * 2 + 1));
            any_shift |= (er.flags | ei.flags);
            all_zero  &= (er.flags & ei.flags);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int k2_2 = p.half_cols >> 1;
    const int kk2  = (int)(tgid.x * 64u + tid.x);
    const int jj   = (int)(tgid.y * 8u + tid.y);
    const bool in_bounds = (kk2 < k2_2 && jj < p.half_rows);

    const bool use_fast = ((any_shift & ~(ENC_FLAG_SIGN | ENC_FLAG_ZERO)) == 0u && p.std_mod_tag != 0u);
    const bool is_zero  = (!in_bounds || (all_zero & ENC_FLAG_ZERO) != 0u);

    threadgroup char2 *stage = reinterpret_cast<threadgroup char2 *>(&tile[0][0][0]);
    wino_z2m_slices<true>(B_u4, B7_out4, stage, mbuf, p, uh, ul, sign_mask, use_fast, is_zero,
                           jj, kk2 << 1, sh_tg[0][tid.y], sh_tg[1][tid.y], tgid, tid);
}

/* ============================================================================
 * Direct Winograd Q7[2*s*7, m2, n2] -> Z2M CRT -> C
 *    Compiled appended to ozaki_zgemm.metal (reuses exact Z2M CRT constants!).
 *    Zero C_rem allocation, zero C_rem write, zero C_rem read!
 * ============================================================================ */

/* Fast 2-quadrant-pair fused Q7 -> Z2M CRT for s=15/16/18 (alpha=(1,0), beta=(0,0)).
 * gid.z in {0: (C11, C12), 1: (C21, C22)} keeps live registers <= 48 (zero spill, max occupancy!)
 * while TG = (128, 1, 1) reads exact 128B full L1 cache lines from Q7! */
inline void wino_z2m_recomb_half2(
    device const uint8_t *Q7, size_t base_plane, size_t qp, size_t elem, int half_z, uint m,
    thread uint &ra, thread uint &rb)
{
    const int q0 = (int)Q7[(base_plane + 0u) * qp + elem];
    const int q5 = (int)Q7[(base_plane + 5u) * qp + elem];
    const int q4 = (int)Q7[(base_plane + 4u) * qp + elem];
    const int u2 = q0 + q5;
    if (half_z == 0) {
        const int q1 = (int)Q7[(base_plane + 1u) * qp + elem];
        const int q2 = (int)Q7[(base_plane + 2u) * qp + elem];
        ra = wino_fused_reduce<false>(q0 + q1, m);
        rb = wino_fused_reduce<false>(u2 + q4 + q2, m);
    } else {
        const int q3 = (int)Q7[(base_plane + 3u) * qp + elem];
        const int q6 = (int)Q7[(base_plane + 6u) * qp + elem];
        const int u3 = u2 + q6;
        ra = wino_fused_reduce<false>(u3 - q3, m);
        rb = wino_fused_reduce<false>(u3 + q4, m);
    }
}

template <int S, int Limbs>
inline void wino_z2m_store(
    device uint4 *C_out, size_t row_off, int col, int mu, device const int32_t *nu_B,
    thread const WinoCrtPartial<Limbs> &re, thread const WinoCrtPartial<Limbs> &im)
{
    const int scale = clamp_f64_scale(-((int64_t)mu + (int64_t)nu_B[col]));
    const uint2 r_re = z2m_crt_finish<Z2mCrtTables<S>, 0>(re.limb, re.approx, scale);
    const uint2 r_im = z2m_crt_finish<Z2mCrtTables<S>, 0>(im.limb, im.approx, scale);
    C_out[row_off + (size_t)col] = uint4(r_re.x, r_re.y, r_im.x, r_im.y);
}

template <int S>
inline void wino_fused_z2m_q7_crt_fast_impl(
    device const uint8_t *Q7, device const int32_t *mu_A, device const int32_t *nu_B,
    device uint4 *C_out, constant ozaki_mtl_wino_fused_crt_params_t &wp,
    constant ozaki_mtl_z2m_epilogue_t &ep, uint3 gid)
{
    const int jj = (int)gid.x;
    const int ii = (int)gid.y;
    const int hz = (int)gid.z;
    if (jj >= wp.n2 || ii >= wp.m2 || hz >= 2) return;

    const size_t qp = (size_t)wp.q_plane_stride;
    const size_t elem = (size_t)ii * (size_t)wp.n2 + (size_t)jj;
    WinoCrtPartial<S / 2> pre_a{}, pim_a{}, pre_b{}, pim_b{};

    #pragma unroll
    for (int t = 0; t < S; ++t) {
        const uint mt = (uint)kZ2mEncMi18[t];
        uint cap, cbp, cam, cbm;
        wino_z2m_recomb_half2(Q7, (size_t)(2 * t)     * 7u, qp, elem, hz, mt, cap, cbp);
        wino_z2m_recomb_half2(Q7, (size_t)(2 * t + 1) * 7u, qp, elem, hz, mt, cam, cbm);
        z2m_crt_accumulate_pair<Z2mCrtTables<S>>(pre_a.limb, pim_a.limb, pre_a.approx, pim_a.approx, cap, cam, t);
        z2m_crt_accumulate_pair<Z2mCrtTables<S>>(pre_b.limb, pim_b.limb, pre_b.approx, pim_b.approx, cbp, cbm, t);
    }

    const int row = hz * wp.m2 + ii;
    if (row >= wp.M) return;
    const int mu = mu_A[row];
    const size_t row_off = (size_t)row * (size_t)ep.c_row_stride;
    if (jj < wp.N) {
        wino_z2m_store<S>(C_out, row_off, jj, mu, nu_B, pre_a, pim_a);
    }
    const int c1 = wp.n2 + jj;
    if (c1 < wp.N) {
        wino_z2m_store<S>(C_out, row_off, c1, mu, nu_B, pre_b, pim_b);
    }
}

kernel void wino_fused_z2m_q7_crt_fast_s15_u2(
    device const uint8_t *Q7 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_wino_fused_crt_params_t &wp [[buffer(4)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{ wino_fused_z2m_q7_crt_fast_impl<15>(Q7, mu_A, nu_B, C_out, wp, ep, gid); }

kernel void wino_fused_z2m_q7_crt_fast_s16_u2(
    device const uint8_t *Q7 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_wino_fused_crt_params_t &wp [[buffer(4)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{ wino_fused_z2m_q7_crt_fast_impl<16>(Q7, mu_A, nu_B, C_out, wp, ep, gid); }

kernel void wino_fused_z2m_q7_crt_fast_s18_u2(
    device const uint8_t *Q7 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_wino_fused_crt_params_t &wp [[buffer(4)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{ wino_fused_z2m_q7_crt_fast_impl<18>(Q7, mu_A, nu_B, C_out, wp, ep, gid); }

/* General fused Q7 -> Z2M CRT for ANY s in [1..22], ANY complex alpha/beta/ldc (gid.z in 0..3) */
kernel void wino_fused_z2m_q7_crt_epilogue_u2(
    device const uint8_t *Q7 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    constant ozaki_mtl_wino_fused_crt_params_t &wp [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    const int jj  = (int)gid.x;
    const int ii  = (int)gid.y;
    const int qid = (int)gid.z;
    if (jj >= wp.n2 || ii >= wp.m2 || qid >= 4) return;
    const int row = ((qid >> 1) * wp.m2) + ii;
    const int col = ((qid & 1)  * wp.n2) + jj;
    if (row >= wp.M || col >= wp.N) return;

    const size_t qp   = (size_t)wp.q_plane_stride;
    const size_t elem = (size_t)ii * (size_t)wp.n2 + (size_t)jj;

    Z2mResidues sum{};
    for (int t = 0; t < p.s; ++t) {
        const uint mt = p.m[t];
        const uint cp = wino_fused_quad1<false>(Q7, (size_t)(2 * t)     * 7u, qp, elem, qid, mt);
        const uint cm = wino_fused_quad1<false>(Q7, (size_t)(2 * t + 1) * 7u, qp, elem, qid, mt);
        z2m_accumulate_dynamic(sum, p, t, cp, cm);
    }
    z2m_store_dynamic(sum, p, mu_A, nu_B, C_out, ep, row, col);
}
#endif
