#include <metal_stdlib>
#include "ozaki_metal_shared.h"

using namespace metal;

#include "ozaki_fast_scale.metal.h"

#include "ozaki_encode_element.metal.h"

inline uint mod_u32pair_53bit(uint hi21, uint lo32, uint m, uint reciprocal) {
    // 2^32 - reciprocal*m lies in [1,m], including m when m divides 2^32.
    uint radix_mod_m = 0u - reciprocal * m;
    return reduce_u32(hi21 * radix_mod_m + reduce_u32(lo32, m, reciprocal), m, reciprocal);
}

inline void encode_u2_elem_to_planes(
    uint2 p,
    int sh,
    int s,
    constant uint *moduli,
    device int8_t *planes,
    size_t plane_stride,
    size_t dst_off)
{
    uint sign = (p.y >> 31) & 1u;
    uint bexp = (p.y >> 20) & 0x7FFu;
    uint frac_hi = p.y & 0xFFFFFu;
    uint lo32 = p.x;

    if (bexp == 0u && frac_hi == 0u && lo32 == 0u) {
        for (int t = 0; t < s; t++) {
            planes[(size_t)t * plane_stride + dst_off] = 0;
        }
        return;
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
        for (int t = 0; t < s; t++) {
            planes[(size_t)t * plane_stride + dst_off] = 0;
        }
        return;
    }

    if (total_shift > 24) {
        for (int t = 0; t < s; t++) {
            uint m = moduli[t];
            uint e;
            if (m == 256u) {
                e = 0u;
            } else {
                uint reciprocal = mod_reciprocal.value[m];
                uint r53 = mod_u32pair_53bit(hi21, lo32, m, reciprocal);
                uint p2 = pow2_mod_u32(total_shift, m, reciprocal);
                e = reduce_u32(r53 * p2, m, reciprocal);
            }
            if (sign != 0u && e != 0u) e = m - e;
            planes[(size_t)t * plane_stride + dst_off] = center_mod_u8(e, m);
        }
        return;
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
            for (int t = 0; t < s; t++) {
                planes[(size_t)t * plane_stride + dst_off] = 0;
            }
            return;
        }
    } else {
        lshift = (uint)total_shift;
    }

    for (int t = 0; t < s; t++) {
        uint m = moduli[t];
        uint reciprocal = mod_reciprocal.value[m];
        uint e = mod_u32pair_53bit(u_hi, u_lo, m, reciprocal);
        if (lshift != 0u) {
            e = reduce_u32(e << lshift, m, reciprocal);
        }
        if (sign != 0u && e != 0u) e = m - e;
        planes[(size_t)t * plane_stride + dst_off] = center_mod_u8(e, m);
    }
}

/* Unified direct strided encoder for elem_stride == 1 (vec_stride >= cols).
 * Reads coalesced along K (cols) and emits zero-padded [s, rows_pad, cols_pad]
 * coalesced along K. Serves RowMajor NoTrans A, RowMajor Trans B,
 * ColMajor Trans A, and ColMajor NoTrans B. */
kernel void encode_direct_strided_u2(
    device const uint2 *vals [[buffer(0)]],
    device const int32_t *shifts [[buffer(1)]],
    device int8_t *out_planes [[buffer(2)]],
    constant uint *moduli [[buffer(3)]],
    constant ozaki_mtl_encode_strided_params_t &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int col = (int)gid.x; /* K dim */
    int row = (int)gid.y; /* logical vector dim (M for A, N for B) */
    if (row >= p.rows_pad || col >= p.cols_pad) return;

    size_t plane_stride = (size_t)p.rows_pad * (size_t)p.cols_pad;
    size_t dst_off = (size_t)row * (size_t)p.cols_pad + (size_t)col;

    if (row >= p.rows || col >= p.cols) {
        for (int t = 0; t < p.s; t++) {
            out_planes[(size_t)t * plane_stride + dst_off] = 0;
        }
        return;
    }

    uint2 val = vals[(size_t)row * (size_t)p.vec_stride + (size_t)col * (size_t)p.elem_stride];
    encode_u2_elem_to_planes(val, shifts[row], p.s, moduli, out_planes, plane_stride, dst_off);
}

/* Unified transposed strided encoder for vec_stride == 1 (elem_stride >= rows).
 * Must be dispatched with 16x16 threadgroups covering (cols_pad, rows_pad).
 * Reads coalesced along rows via a 16x16 shared tile (padded [16][17] to avoid
 * bank conflicts) and emits zero-padded [s, rows_pad, cols_pad] coalesced along K.
 * Serves RowMajor Trans A, RowMajor NoTrans B, ColMajor NoTrans A, and ColMajor Trans B. */
kernel void encode_trans_strided_u2(
    device const uint2 *vals [[buffer(0)]],
    device const int32_t *shifts [[buffer(1)]],
    device int8_t *out_planes [[buffer(2)]],
    constant uint *moduli [[buffer(3)]],
    constant ozaki_mtl_encode_strided_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup uint2 tile[16][17];
    threadgroup int shift_tile[16];

    int load_v = (int)(tgid.y * 16u + tid.x); /* logical vector dim (M for A, N for B) */
    int load_k = (int)(tgid.x * 16u + tid.y); /* logical inner K dim */
    if (load_k < p.cols && load_v < p.rows) {
        tile[tid.y][tid.x] =
            vals[(size_t)load_k * (size_t)p.elem_stride + (size_t)load_v * (size_t)p.vec_stride];
    } else {
        tile[tid.y][tid.x] = uint2(0u, 0u);
    }
    if (tid.y == 0u) {
        shift_tile[tid.x] = (load_v < p.rows) ? shifts[load_v] : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int k_idx = (int)(tgid.x * 16u + tid.x); /* K_pad dim */
    int v_idx = (int)(tgid.y * 16u + tid.y); /* rows_pad dim */
    if (v_idx >= p.rows_pad || k_idx >= p.cols_pad) return;

    size_t plane_stride = (size_t)p.rows_pad * (size_t)p.cols_pad;
    size_t dst_off = (size_t)v_idx * (size_t)p.cols_pad + (size_t)k_idx;

    if (v_idx >= p.rows || k_idx >= p.cols) {
        for (int t = 0; t < p.s; t++) {
            out_planes[(size_t)t * plane_stride + dst_off] = 0;
        }
        return;
    }

    uint2 val = tile[tid.x][tid.y];
    encode_u2_elem_to_planes(val, shift_tile[tid.y], p.s, moduli, out_planes, plane_stride, dst_off);
}

/* ============================================================================
 * Vectorized char4 Coalesced 1-mulhi Encoders
 * ============================================================================
 * Reduces a 64-bit unsigned integer (four 16-bit limbs dot-producted with
 * 2^(16k) mod m, m in [2, 255]; global upper bound 37,158,345 < 2^26 < 2^32)
 * mod m in a single reduce_u32 (1 mulhi instead of 2), processes 4 consecutive
 * K elements per thread sharing a single vector shift, and emits char4 stores
 * (128B contiguous writes per SIMD group in direct mode; 64B writes + 128B
 * contiguous reads in transposed 64x16 tiled mode when aligned). */

inline int8_t encode_one_mod(
    EncElem el, uint m, uint recip, uint r48, uint r32, uint r16, uint half_ceil)
{
    uint e = mod_general_u32(el, m, recip, r48, r32, r16);
    return (e >= half_ceil) ? (int8_t)((int32_t)e - (int32_t)m) : (int8_t)e;
}

inline int8_t encode_one_mod256_fast(uint u_lo, bool is_neg) {
    return (int8_t)(is_neg ? (0u - u_lo) : u_lo);
}

inline int8_t encode_one_mod_fast(
    uint u_hi, uint u_lo, bool is_neg,
    uint m, uint recip, uint r48, uint r32, uint r16, uint half_ceil)
{
    ushort2 hi16 = as_type<ushort2>(u_hi);
    ushort2 lo16 = as_type<ushort2>(u_lo);
    uint sum = (uint)hi16.y * r48 + (uint)hi16.x * r32 + (uint)lo16.y * r16 + (uint)lo16.x;
    uint e = reduce_u32(sum, m, recip);
    if (is_neg && e != 0u) e = m - e;
    return (e >= half_ceil) ? (int8_t)((int32_t)e - (int32_t)m) : (int8_t)e;
}

inline void emit_enc4_to_planes(
    EncElem e0, EncElem e1, EncElem e2, EncElem e3,
    int s, constant uint *moduli,
    device char4 *out_c4, size_t plane_stride_c4, size_t dst_c4)
{
    if ((e0.flags & e1.flags & e2.flags & e3.flags & ENC_FLAG_ZERO) != 0u) {
        for (int t = 0; t < s; ++t) {
            out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(0);
        }
        return;
    }

    /* Fast branchless path when every element in the quad has total_shift <= 11
     * (all finite inputs under standard FAST scaling for s <= 16, and typical
     * uniform/HPL bounded inputs for s = 17..18; inputs reaching total_shift >= 12,
     * such as all-ones at K = 1024, s = 18, take the exact slow path below): no
     * element needs post-reduction left-shift or pow2_mod_u32. Zero elements carry
     * u_hi = u_lo = 0, sign = 0 and naturally emit 0. */
    const uint any_shift = (e0.flags | e1.flags | e2.flags | e3.flags)
                         & ~(ENC_FLAG_SIGN | ENC_FLAG_ZERO);
    if (any_shift == 0u) {
        const bool s0 = (e0.flags & ENC_FLAG_SIGN) != 0u;
        const bool s1 = (e1.flags & ENC_FLAG_SIGN) != 0u;
        const bool s2 = (e2.flags & ENC_FLAG_SIGN) != 0u;
        const bool s3 = (e3.flags & ENC_FLAG_SIGN) != 0u;
        int t0 = 0;
        if (s > 0 && moduli[0] == 256u) {
            out_c4[dst_c4] = char4(
                encode_one_mod256_fast(e0.u_lo, s0),
                encode_one_mod256_fast(e1.u_lo, s1),
                encode_one_mod256_fast(e2.u_lo, s2),
                encode_one_mod256_fast(e3.u_lo, s3));
            t0 = 1;
        }
        for (int t = t0; t < s; ++t) {
            uint m = moduli[t];
            char4 packed;
            if (m == 256u) {
                packed = char4(
                    encode_one_mod256_fast(e0.u_lo, s0),
                    encode_one_mod256_fast(e1.u_lo, s1),
                    encode_one_mod256_fast(e2.u_lo, s2),
                    encode_one_mod256_fast(e3.u_lo, s3));
            } else if ((m & 1u) != 0u) {
                int m_i = (int)m;
                int hc = (int)((m + 1u) >> 1u);
                float inv_m = encode_finv.value[m];
                uint r48 = encode_r48.value[m];
                uint r32 = encode_r32.value[m];
                uint r16 = encode_r16.value[m];
                packed = char4(
                    encode_one_mod_fast_odd(e0.u_hi, e0.u_lo, s0, m_i, inv_m, r48, r32, r16, hc),
                    encode_one_mod_fast_odd(e1.u_hi, e1.u_lo, s1, m_i, inv_m, r48, r32, r16, hc),
                    encode_one_mod_fast_odd(e2.u_hi, e2.u_lo, s2, m_i, inv_m, r48, r32, r16, hc),
                    encode_one_mod_fast_odd(e3.u_hi, e3.u_lo, s3, m_i, inv_m, r48, r32, r16, hc));
            } else {
                uint recip = mod_reciprocal.value[m];
                uint r48 = encode_r48.value[m];
                uint r32 = encode_r32.value[m];
                uint r16 = encode_r16.value[m];
                uint half_ceil = (m + 1u) >> 1u;
                packed = char4(
                    encode_one_mod_fast(e0.u_hi, e0.u_lo, s0, m, recip, r48, r32, r16, half_ceil),
                    encode_one_mod_fast(e1.u_hi, e1.u_lo, s1, m, recip, r48, r32, r16, half_ceil),
                    encode_one_mod_fast(e2.u_hi, e2.u_lo, s2, m, recip, r48, r32, r16, half_ceil),
                    encode_one_mod_fast(e3.u_hi, e3.u_lo, s3, m, recip, r48, r32, r16, half_ceil));
            }
            out_c4[(size_t)t * plane_stride_c4 + dst_c4] = packed;
        }
        return;
    }

    for (int t = 0; t < s; ++t) {
        uint m = moduli[t];
        char4 packed;
        if (m == 256u) {
            packed = char4(
                encode_one_mod256(e0),
                encode_one_mod256(e1),
                encode_one_mod256(e2),
                encode_one_mod256(e3));
        } else {
            uint recip = mod_reciprocal.value[m];
            uint r48 = encode_r48.value[m];
            uint r32 = encode_r32.value[m];
            uint r16 = encode_r16.value[m];
            uint half_ceil = (m + 1u) >> 1u;
            packed = char4(
                encode_one_mod(e0, m, recip, r48, r32, r16, half_ceil),
                encode_one_mod(e1, m, recip, r48, r32, r16, half_ceil),
                encode_one_mod(e2, m, recip, r48, r32, r16, half_ceil),
                encode_one_mod(e3, m, recip, r48, r32, r16, half_ceil));
        }
        out_c4[(size_t)t * plane_stride_c4 + dst_c4] = packed;
    }
}

/* Zero-mulhi FP32-rint centered modular reduction for odd m in kStdMi24[1..23]
 * handling both total_shift <= 11 and shifted elements with 12 <= total_shift < 64
 * (the common high-s regime for s = 18..24 under FAST/ACCU scaling). */
inline int8_t encode_one_mod_std_shift_odd(
    EncElem el, int m_i, float inv_m, uint r48, uint r32, uint r16, int hc)
{
    if ((el.flags & ENC_FLAG_ZERO) != 0u) return 0;
    ushort2 hi16 = as_type<ushort2>(el.u_hi);
    ushort2 lo16 = as_type<ushort2>(el.u_lo);
    uint sum = (uint)hi16.y * r48 + (uint)hi16.x * r32 + (uint)lo16.y * r16 + (uint)lo16.x;
    int q = (int)rint(float(sum) * inv_m);
    int r = (int)sum - q * m_i;
    if ((el.flags & ~(ENC_FLAG_SIGN | ENC_FLAG_ZERO)) != 0u) {
        uint sh = (uint)el.total_shift;
        uint rm = (sh >= 48u) ? r48 : ((sh >= 32u) ? r32 : ((sh >= 16u) ? r16 : 1u));
        int shifted_rm = (int)(rm << (sh & 15u));
        int qp = (int)rint(float(shifted_rm) * inv_m);
        int p2 = shifted_rm - qp * m_i;
        int prod = r * p2;
        int qr = (int)rint(float(prod) * inv_m);
        r = prod - qr * m_i;
    }
    if (r >= hc) r -= m_i;
    else if (r <= -hc) r += m_i;
    return (int8_t)(((el.flags & ENC_FLAG_SIGN) != 0u) ? -r : r);
}

inline void emit_enc4_std_shift_fast(
    EncElem e0, EncElem e1, EncElem e2, EncElem e3,
    int s, device char4 *out_c4, size_t plane_stride_c4, size_t dst_c4)
{
    out_c4[dst_c4] = char4(
        encode_one_mod256(e0),
        encode_one_mod256(e1),
        encode_one_mod256(e2),
        encode_one_mod256(e3));
    for (int t = 1; t < s; ++t) {
        int m_i = kStdMi24[t];
        float inv_m = kStdInv24[t];
        uint r48 = kStdR48_24[t];
        uint r32 = kStdR32_24[t];
        uint r16 = kStdR16_24[t];
        int hc = kStdHc24[t];
        out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(
            encode_one_mod_std_shift_odd(e0, m_i, inv_m, r48, r32, r16, hc),
            encode_one_mod_std_shift_odd(e1, m_i, inv_m, r48, r32, r16, hc),
            encode_one_mod_std_shift_odd(e2, m_i, inv_m, r48, r32, r16, hc),
            encode_one_mod_std_shift_odd(e3, m_i, inv_m, r48, r32, r16, hc));
    }
}

template <int S>
inline void emit_enc4_std_fast(
    EncElem e0, EncElem e1, EncElem e2, EncElem e3,
    constant uint *moduli,
    device char4 *out_c4, size_t plane_stride_c4, size_t dst_c4)
{
    if ((e0.flags & e1.flags & e2.flags & e3.flags & ENC_FLAG_ZERO) != 0u) {
        #pragma unroll
        for (int t = 0; t < S; ++t) {
            out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(0);
        }
        return;
    }
    const uint any_shift = (e0.flags | e1.flags | e2.flags | e3.flags)
                         & ~(ENC_FLAG_SIGN | ENC_FLAG_ZERO);
    if (any_shift != 0u) {
        if (S >= 18 &&
            e0.total_shift < 64 && e1.total_shift < 64 &&
            e2.total_shift < 64 && e3.total_shift < 64) {
            emit_enc4_std_shift_fast(e0, e1, e2, e3, S, out_c4, plane_stride_c4, dst_c4);
            return;
        }
        emit_enc4_to_planes(e0, e1, e2, e3, S, moduli, out_c4, plane_stride_c4, dst_c4);
        return;
    }
    const bool s0 = (e0.flags & ENC_FLAG_SIGN) != 0u;
    const bool s1 = (e1.flags & ENC_FLAG_SIGN) != 0u;
    const bool s2 = (e2.flags & ENC_FLAG_SIGN) != 0u;
    const bool s3 = (e3.flags & ENC_FLAG_SIGN) != 0u;
    out_c4[dst_c4] = char4(
        encode_one_mod256_fast(e0.u_lo, s0),
        encode_one_mod256_fast(e1.u_lo, s1),
        encode_one_mod256_fast(e2.u_lo, s2),
        encode_one_mod256_fast(e3.u_lo, s3));
    #pragma unroll
    for (int t = 1; t < S; ++t) {
        out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(
            encode_one_mod_fast_odd(e0.u_hi, e0.u_lo, s0, kStdMi24[t], kStdInv24[t],
                                    kStdR48_24[t], kStdR32_24[t], kStdR16_24[t], kStdHc24[t]),
            encode_one_mod_fast_odd(e1.u_hi, e1.u_lo, s1, kStdMi24[t], kStdInv24[t],
                                    kStdR48_24[t], kStdR32_24[t], kStdR16_24[t], kStdHc24[t]),
            encode_one_mod_fast_odd(e2.u_hi, e2.u_lo, s2, kStdMi24[t], kStdInv24[t],
                                    kStdR48_24[t], kStdR32_24[t], kStdR16_24[t], kStdHc24[t]),
            encode_one_mod_fast_odd(e3.u_hi, e3.u_lo, s3, kStdMi24[t], kStdInv24[t],
                                    kStdR48_24[t], kStdR32_24[t], kStdR16_24[t], kStdHc24[t]));
    }
}

inline void emit_enc4_dispatch(
    EncElem e0, EncElem e1, EncElem e2, EncElem e3,
    int s, uint std_mod_tag, constant uint *moduli,
    device char4 *out_c4, size_t plane_stride_c4, size_t dst_c4)
{
    if (std_mod_tag == 14u && s == 14) {
        emit_enc4_std_fast<14>(e0, e1, e2, e3, moduli, out_c4, plane_stride_c4, dst_c4);
    } else if (std_mod_tag == 16u && s == 16) {
        emit_enc4_std_fast<16>(e0, e1, e2, e3, moduli, out_c4, plane_stride_c4, dst_c4);
    } else if (std_mod_tag == 18u && s == 18) {
        emit_enc4_std_fast<18>(e0, e1, e2, e3, moduli, out_c4, plane_stride_c4, dst_c4);
    } else if (std_mod_tag == 19u && s == 19) {
        emit_enc4_std_fast<19>(e0, e1, e2, e3, moduli, out_c4, plane_stride_c4, dst_c4);
    } else if (std_mod_tag == 20u && s == 20) {
        emit_enc4_std_fast<20>(e0, e1, e2, e3, moduli, out_c4, plane_stride_c4, dst_c4);
    } else if (std_mod_tag == 21u && s == 21) {
        emit_enc4_std_fast<21>(e0, e1, e2, e3, moduli, out_c4, plane_stride_c4, dst_c4);
    } else if (std_mod_tag == 22u && s == 22) {
        emit_enc4_std_fast<22>(e0, e1, e2, e3, moduli, out_c4, plane_stride_c4, dst_c4);
    } else if (std_mod_tag == 23u && s == 23) {
        emit_enc4_std_fast<23>(e0, e1, e2, e3, moduli, out_c4, plane_stride_c4, dst_c4);
    } else if (std_mod_tag == 24u && s == 24) {
        emit_enc4_std_fast<24>(e0, e1, e2, e3, moduli, out_c4, plane_stride_c4, dst_c4);
    } else {
        emit_enc4_to_planes(e0, e1, e2, e3, s, moduli, out_c4, plane_stride_c4, dst_c4);
    }
}

inline void encode_direct_strided_vec4_impl(
    device const uint2 *vals,
    device const int32_t *shifts,
    device int8_t *out_planes,
    constant uint *moduli,
    constant ozaki_mtl_encode_strided_params_t &p,
    uint2 gid)
{
    const int cols_pad_c4 = p.cols_pad >> 2;
    const int c4 = (int)gid.x;
    const int row = (int)gid.y;
    if (row >= p.rows_pad || c4 >= cols_pad_c4) return;

    device char4 *out_c4 = reinterpret_cast<device char4 *>(out_planes);
    const size_t plane_stride_c4 = (size_t)p.rows_pad * (size_t)cols_pad_c4;
    const size_t dst_c4 = (size_t)row * (size_t)cols_pad_c4 + (size_t)c4;
    const int col0 = c4 << 2;

    if (row >= p.rows || col0 >= p.cols) {
        for (int t = 0; t < p.s; ++t) {
            out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(0);
        }
        return;
    }

    const int sh = shifts[row];
    const size_t row_off = (size_t)row * (size_t)p.vec_stride;
    EncElem e0, e1, e2, e3;
    if (p.elem_stride == 1u) {
        device const uint2 *base = vals + row_off + (size_t)col0;
        if (col0 + 3 < p.cols) {
            uint2 v0 = base[0];
            uint2 v1 = base[1];
            uint2 v2 = base[2];
            uint2 v3 = base[3];
            e0 = prep_encode_u2(v0, sh);
            e1 = prep_encode_u2(v1, sh);
            e2 = prep_encode_u2(v2, sh);
            e3 = prep_encode_u2(v3, sh);
        } else {
            e0 = prep_encode_u2(base[0], sh);
            e1 = (col0 + 1 < p.cols) ? prep_encode_u2(base[1], sh) : zero_enc_elem();
            e2 = (col0 + 2 < p.cols) ? prep_encode_u2(base[2], sh) : zero_enc_elem();
            e3 = zero_enc_elem();
        }
    } else {
        const size_t e_str = (size_t)p.elem_stride;
        e0 = prep_encode_u2(vals[row_off + (size_t)col0 * e_str], sh);
        e1 = (col0 + 1 < p.cols)
            ? prep_encode_u2(vals[row_off + (size_t)(col0 + 1) * e_str], sh) : zero_enc_elem();
        e2 = (col0 + 2 < p.cols)
            ? prep_encode_u2(vals[row_off + (size_t)(col0 + 2) * e_str], sh) : zero_enc_elem();
        e3 = (col0 + 3 < p.cols)
            ? prep_encode_u2(vals[row_off + (size_t)(col0 + 3) * e_str], sh) : zero_enc_elem();
    }

    emit_enc4_dispatch(e0, e1, e2, e3, p.s, (uint)p.pad0, moduli, out_c4, plane_stride_c4, dst_c4);
}

/* Vectorized direct strided encoder for elem_stride == 1 and cols_pad % 4 == 0.
 * Dispatched with 32x4 threadgroups covering (cols_pad / 4, rows_pad). */
kernel void encode_direct_strided_vec4_u2(
    device const uint2 *vals [[buffer(0)]],
    device const int32_t *shifts [[buffer(1)]],
    device int8_t *out_planes [[buffer(2)]],
    constant uint *moduli [[buffer(3)]],
    constant ozaki_mtl_encode_strided_params_t &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    encode_direct_strided_vec4_impl(vals, shifts, out_planes, moduli, p, gid);
}

kernel void encode_direct_strided_vec4_guarded_u2(
    device const uint2 *vals [[buffer(0)]],
    device const int32_t *shifts [[buffer(1)]],
    device int8_t *out_planes [[buffer(2)]],
    constant uint *moduli [[buffer(3)]],
    constant ozaki_mtl_encode_strided_params_t &p [[buffer(4)]],
    device const uint32_t *status_flag [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    encode_direct_strided_vec4_impl(vals, shifts, out_planes, moduli, p, gid);
}

/* Vectorized transposed strided encoder for vec_stride == 1 and cols_pad % 4 == 0.
 * Uses a conflict-free 4 x 16 (vec) x 17 (K/4 padded) threadgroup tile (16x16 threads):
 * reads 16 contiguous uint2s (128B full cache line) along vec with 0 bank conflicts
 * (stride 17 uint2 = 34 banks = 2 mod 32), then reads 4 conflict-free K elements
 * per thread (stride 1 uint2 = 2 banks) and writes 16 contiguous char4s (64B)
 * along K per plane. */
kernel void encode_trans_strided_vec4_u2(
    device const uint2 *vals [[buffer(0)]],
    device const int32_t *shifts [[buffer(1)]],
    device int8_t *out_planes [[buffer(2)]],
    constant uint *moduli [[buffer(3)]],
    constant ozaki_mtl_encode_strided_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup uint2 tile[4][16][17];
    threadgroup int shift_tile[16];

    const int load_v = (int)(tgid.y * 16u + tid.x);
    const bool v_ok = (load_v < p.rows);
    const size_t v_off = (size_t)load_v * (size_t)p.vec_stride;
    const size_t e_str = (size_t)p.elem_stride;
    #pragma unroll
    for (uint step = 0u; step < 4u; ++step) {
        const uint lk = tid.y + step * 16u;
        const int load_k = (int)(tgid.x * 64u + lk);
        tile[lk & 3u][tid.x][lk >> 2] = (v_ok && load_k < p.cols)
            ? vals[(size_t)load_k * e_str + v_off] : uint2(0u, 0u);
    }
    if (tid.y == 0u) {
        shift_tile[tid.x] = v_ok ? shifts[load_v] : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int cols_pad_c4 = p.cols_pad >> 2;
    const int c4 = (int)(tgid.x * 16u + tid.x);
    const int v_idx = (int)(tgid.y * 16u + tid.y);
    if (v_idx >= p.rows_pad || c4 >= cols_pad_c4) return;

    device char4 *out_c4 = reinterpret_cast<device char4 *>(out_planes);
    const size_t plane_stride_c4 = (size_t)p.rows_pad * (size_t)cols_pad_c4;
    const size_t dst_c4 = (size_t)v_idx * (size_t)cols_pad_c4 + (size_t)c4;
    const int col0 = c4 << 2;

    if (v_idx >= p.rows || col0 >= p.cols) {
        for (int t = 0; t < p.s; ++t) {
            out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(0);
        }
        return;
    }

    const int sh = shift_tile[tid.y];
    EncElem e0 = prep_encode_u2(tile[0][tid.y][tid.x], sh);
    EncElem e1 = (col0 + 1 < p.cols) ? prep_encode_u2(tile[1][tid.y][tid.x], sh) : zero_enc_elem();
    EncElem e2 = (col0 + 2 < p.cols) ? prep_encode_u2(tile[2][tid.y][tid.x], sh) : zero_enc_elem();
    EncElem e3 = (col0 + 3 < p.cols) ? prep_encode_u2(tile[3][tid.y][tid.x], sh) : zero_enc_elem();

    emit_enc4_to_planes(e0, e1, e2, e3, p.s, moduli, out_c4, plane_stride_c4, dst_c4);
}

/* 128B full-cache-line read AND 128B full-cache-line write transposed encoder.
 * Dispatched with TG=(32, 8, 1) covering 128 K (32 x char4) x 16 vec per TG.
 * Uses exact 16,384 B XOR-swizzled shared tile[4][16][32] with 0 bank conflicts. */
template <bool Chunked, typename Params>
inline void encode_trans_strided_vec4_128_impl(
    device const uint2 *vals,
    device const int32_t *shifts,
    device int8_t *out_planes,
    constant uint *moduli,
    constant Params &p,
    threadgroup uint2 (&tile)[4][16][32],
    uint2 tgid,
    uint2 tid)
{
    const uint v_load = tid.x & 15u;
    const uint k_sub  = (tid.y << 1) | (tid.x >> 4);
    const int load_v = (int)(tgid.y * 16u + v_load);
    const bool v_ok = (load_v < p.rows);
    const size_t v_off = (size_t)load_v * (size_t)p.vec_stride;
    const size_t e_str = (size_t)p.elem_stride;

    #pragma unroll
    for (uint step = 0u; step < 8u; ++step) {
        const uint lk = step * 16u + k_sub;
        const uint k4 = lk >> 2;
        if constexpr (Chunked) {
            const uint local_k = tgid.x * 128u + lk;
            const uint global_k = p.k_offset + local_k;
            tile[lk & 3u][v_load][k4 ^ v_load] =
                (v_ok && local_k < p.k_chunk_len && (int)global_k < p.cols)
                ? vals[(size_t)local_k * e_str + v_off] : uint2(0u, 0u);
        } else {
            const int load_k = (int)(tgid.x * 128u + lk);
            tile[lk & 3u][v_load][k4 ^ v_load] = (v_ok && load_k < p.cols)
                ? vals[(size_t)load_k * e_str + v_off] : uint2(0u, 0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int cols_pad_c4 = p.cols_pad >> 2;
    int c4;
    if constexpr (Chunked) {
        c4 = (int)((p.k_offset >> 2) + tgid.x * 32u + tid.x);
    } else {
        c4 = (int)(tgid.x * 32u + tid.x);
    }
    if (c4 >= cols_pad_c4) return;

    device char4 *out_c4 = reinterpret_cast<device char4 *>(out_planes);
    const size_t plane_stride_c4 = (size_t)p.rows_pad * (size_t)cols_pad_c4;
    const int col0 = c4 << 2;

    #pragma unroll
    for (uint v_pass = 0u; v_pass < 2u; ++v_pass) {
        const uint v_loc = tid.y + v_pass * 8u;
        const int v_idx = (int)(tgid.y * 16u + v_loc);
        if (v_idx >= p.rows_pad) continue;

        const size_t dst_c4 = (size_t)v_idx * (size_t)cols_pad_c4 + (size_t)c4;
        if (v_idx >= p.rows || col0 >= p.cols) {
            for (int t = 0; t < p.s; ++t) {
                out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(0);
            }
            continue;
        }

        const int sh = shifts[v_idx];
        const uint sw_col = tid.x ^ v_loc;
        EncElem e0 = prep_encode_u2(tile[0][v_loc][sw_col], sh);
        EncElem e1 = (col0 + 1 < p.cols) ? prep_encode_u2(tile[1][v_loc][sw_col], sh) : zero_enc_elem();
        EncElem e2 = (col0 + 2 < p.cols) ? prep_encode_u2(tile[2][v_loc][sw_col], sh) : zero_enc_elem();
        EncElem e3 = (col0 + 3 < p.cols) ? prep_encode_u2(tile[3][v_loc][sw_col], sh) : zero_enc_elem();
        if constexpr (Chunked) {
            emit_enc4_dispatch(e0, e1, e2, e3, p.s, p.std_mod_tag, moduli, out_c4, plane_stride_c4, dst_c4);
        } else {
            emit_enc4_dispatch(e0, e1, e2, e3, p.s, (uint)p.pad0, moduli, out_c4, plane_stride_c4, dst_c4);
        }
    }
}

kernel void encode_trans_strided_vec4_128_u2(
    device const uint2 *vals [[buffer(0)]],
    device const int32_t *shifts [[buffer(1)]],
    device int8_t *out_planes [[buffer(2)]],
    constant uint *moduli [[buffer(3)]],
    constant ozaki_mtl_encode_strided_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup uint2 tile[4][16][32];
    encode_trans_strided_vec4_128_impl<false>(vals, shifts, out_planes, moduli, p, tile, tgid, tid);
}

kernel void encode_trans_strided_vec4_128_guarded_u2(
    device const uint2 *vals [[buffer(0)]],
    device const int32_t *shifts [[buffer(1)]],
    device int8_t *out_planes [[buffer(2)]],
    constant uint *moduli [[buffer(3)]],
    constant ozaki_mtl_encode_strided_params_t &p [[buffer(4)]],
    device const uint32_t *status_flag [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup uint2 tile[4][16][32];
    if (status_flag[0] != 0u) return;
    encode_trans_strided_vec4_128_impl<false>(vals, shifts, out_planes, moduli, p, tile, tgid, tid);
}

/* K-chunked 128B transposed encoder for monotonic concurrent A+B NoCopy pipelining.
 * `vals` points to the start of the K-chunk covering `k_chunk_len` real rows beginning
 * at `k_offset` (multiple of 128). The final chunk dispatches through `cols_pad` so
 * padding columns [cols, cols_pad) are zeroed while never reading past `k_chunk_len`.
 * Unguarded by design: B is already finite-checked on CPU before cb_conc, this kernel
 * only writes scratch B_mod (never C), and omitting status_flag avoids both divergent
 * threadgroup_barrier UB and concurrent R/W resource hazards with fused A inside
 * MTLDispatchTypeConcurrent encoders. */
struct ozaki_mtl_encode_kchunk_params_t {
    int32_t  rows;
    int32_t  cols;
    int32_t  rows_pad;
    int32_t  cols_pad;
    int32_t  s;
    uint32_t std_mod_tag;
    uint32_t vec_stride;
    uint32_t elem_stride;
    uint32_t k_offset;
    uint32_t k_chunk_len;
};
static_assert(sizeof(ozaki_mtl_encode_kchunk_params_t) == 40,
              "ozaki_mtl_encode_kchunk_params_t size mismatch");

kernel void encode_trans_strided_vec4_128_kchunk_u2(
    device const uint2 *vals [[buffer(0)]],
    device const int32_t *shifts [[buffer(1)]],
    device int8_t *out_planes [[buffer(2)]],
    constant uint *moduli [[buffer(3)]],
    constant ozaki_mtl_encode_kchunk_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup uint2 tile[4][16][32];
    encode_trans_strided_vec4_128_impl<true>(vals, shifts, out_planes, moduli, p, tile, tgid, tid);
}

/* ============================================================================
 * Fused Single-Pass Direct Scale + Finalize + Encode (elem_stride == 1)
 * ============================================================================
 * Eliminates the 2nd DRAM read of direct K-contiguous operands (e.g. 134 MB
 * for RowMajor NoTrans A at 4096^2): Pass 1 scans a row with 16B uint4 loads
 * into L1/L2 cache, writes fast_scale_stats (for exact host AMBIGUOUS replay),
 * finalizes the shift into mu_out[global_row] (updating atomic status_flag on
 * non-finite or ambiguous rows), and Pass 2 immediately encodes from hot cache
 * using full prep_encode_u2 + emit_enc4_to_planes. */

struct fused_scale_stats_out {
    int exponent;
    float norm_square;
};

struct ozaki_mtl_fused_se_params_t {
    uint32_t rows;            /* real rows covered by this chunk (for bounds) */
    uint32_t cols;            /* logical inner K */
    uint32_t rows_pad;        /* full padded M_pad (or N_pad) */
    uint32_t cols_pad;        /* padded K_pad (multiple of 4) */
    uint32_t row_offset;      /* starting global vector index */
    uint32_t total_rows;      /* full logical M (or N) */
    uint32_t vec_stride;      /* stride between vectors in doubles (even, elem_stride == 1) */
    uint32_t s;               /* number of moduli */
    int32_t  half_budget_int;
    float    half_budget_frac;
    float    inv_one_minus_margin;
    float    inv_one_plus_margin;
    float    fp32_margin;
    float    max_norm_square;
    uint32_t allow_gpu_accept;
    uint32_t pad0;
};

static_assert(sizeof(fused_scale_stats_out) == 8, "fused_scale_stats_out size mismatch");
static_assert(sizeof(ozaki_mtl_fused_se_params_t) == 64, "ozaki_mtl_fused_se_params_t size mismatch");

constant uint fused_scale_threads = 256u;

/* Host must only dispatch when elem_stride == 1, (vec_stride & 1) == 0,
 * (byte_offset & 15) == 0, (cols_pad & 3) == 0, and cols <= 65536.
 * Dispatched with FusedThreads threads/TG (256 or 128), one TG per output row
 * (including trailing padding rows on the final chunk so rows in [total_rows, rows_pad)
 * are zeroed). p.pad0 carries optional std_mod_tag (0 = general, 14/16/18..24 = standard). */
template <uint FusedThreads>
inline void fused_scale_encode_direct_impl(
    device const uint2 *vals,
    device int32_t *shifts_out,
    device fused_scale_stats_out *scan_out,
    device int8_t *out_planes,
    constant uint *moduli,
    device atomic_uint *status_flag,
    constant ozaki_mtl_fused_se_params_t &p,
    threadgroup int (&sg_peaks)[32],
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
    if (global_row >= p.rows_pad) return;

    const uint cols_c4 = p.cols_pad >> 2;
    device char4 *out_c4 = reinterpret_cast<device char4 *>(out_planes);
    const size_t plane_stride_c4 = (size_t)p.rows_pad * (size_t)cols_c4;
    const size_t row_dst_c4 = (size_t)global_row * (size_t)cols_c4;

    if (global_row >= p.total_rows) {
        for (uint c4 = tid; c4 < cols_c4; c4 += FusedThreads) {
            for (uint t = 0u; t < p.s; ++t) {
                out_c4[(size_t)t * plane_stride_c4 + row_dst_c4 + (size_t)c4] = char4(0);
            }
        }
        return;
    }
    if (local_row >= p.rows) return;

    device const uint2 *row_ptr = vals + (size_t)local_row * (size_t)p.vec_stride;
    device const uint4 *row_u4 = reinterpret_cast<device const uint4 *>(row_ptr);
    int cur_peak = zero_exponent;
    float cur_sum = 0.0f;
    fast_scale_scan_u4<FusedThreads>(row_ptr, row_u4, p.cols, tid, cur_peak, cur_sum);

    float total_sum;
    const int global_peak = fast_scale_reduce_row(
        cur_peak, cur_sum, simd_id, simd_lane, simd_groups, tid == 0u, sg_peaks, sg_sums, total_sum);
    if (tid == 0u) {
        scan_out[global_row] = {global_peak, total_sum};

        int out_sh;
        const uint status = fast_scale_shift(global_peak, total_sum, p, out_sh);
        if (status != 0u) {
            atomic_fetch_or_explicit(status_flag, status, memory_order_relaxed);
        }
        shifts_out[global_row] = out_sh;
        tg_shift = out_sh;
        tg_ok = status == 0u ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_ok == 0u) return;

    const int sh = tg_shift;
    for (uint c4 = tid; c4 < cols_c4; c4 += FusedThreads) {
        const uint col0 = c4 << 2;
        const size_t dst_c4 = row_dst_c4 + (size_t)c4;
        if (col0 >= p.cols) {
            for (uint t = 0u; t < p.s; ++t) {
                out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(0);
            }
            continue;
        }
        EncElem e0, e1, e2, e3;
        if (col0 + 3u < p.cols) {
            uint4 v01 = row_u4[c4 << 1];
            uint4 v23 = row_u4[(c4 << 1) + 1u];
            e0 = prep_encode_u2(v01.xy, sh);
            e1 = prep_encode_u2(v01.zw, sh);
            e2 = prep_encode_u2(v23.xy, sh);
            e3 = prep_encode_u2(v23.zw, sh);
        } else {
            e0 = prep_encode_u2(row_ptr[col0], sh);
            e1 = (col0 + 1u < p.cols) ? prep_encode_u2(row_ptr[col0 + 1u], sh) : zero_enc_elem();
            e2 = (col0 + 2u < p.cols) ? prep_encode_u2(row_ptr[col0 + 2u], sh) : zero_enc_elem();
            e3 = zero_enc_elem();
        }
        emit_enc4_dispatch(e0, e1, e2, e3, (int)p.s, p.pad0, moduli, out_c4, plane_stride_c4, dst_c4);
    }
}

kernel void fused_scale_encode_direct_u2(
    device const uint2 *vals [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device fused_scale_stats_out *scan_out [[buffer(2)]],
    device int8_t *out_planes [[buffer(3)]],
    constant uint *moduli [[buffer(4)]],
    device atomic_uint *status_flag [[buffer(5)]],
    constant ozaki_mtl_fused_se_params_t &p [[buffer(6)]],
    uint local_row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    threadgroup int sg_peaks[32];
    threadgroup float sg_sums[32];
    threadgroup int tg_shift;
    threadgroup uint tg_ok;
    fused_scale_encode_direct_impl<fused_scale_threads>(
        vals, shifts_out, scan_out, out_planes, moduli, status_flag, p,
        sg_peaks, sg_sums, tg_shift, tg_ok, local_row, tid, simd_id, simd_lane, simd_groups);
}

kernel void fused_scale_encode_direct_128_u2(
    device const uint2 *vals [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device fused_scale_stats_out *scan_out [[buffer(2)]],
    device int8_t *out_planes [[buffer(3)]],
    constant uint *moduli [[buffer(4)]],
    device atomic_uint *status_flag [[buffer(5)]],
    constant ozaki_mtl_fused_se_params_t &p [[buffer(6)]],
    uint local_row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    threadgroup int sg_peaks[32];
    threadgroup float sg_sums[32];
    threadgroup int tg_shift;
    threadgroup uint tg_ok;
    fused_scale_encode_direct_impl<128u>(
        vals, shifts_out, scan_out, out_planes, moduli, status_flag, p,
        sg_peaks, sg_sums, tg_shift, tg_ok, local_row, tid, simd_id, simd_lane, simd_groups);
}
