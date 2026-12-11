#include <metal_stdlib>
#include "ozaki_metal_shared.h"

using namespace metal;

/* For 2 <= m <= 256 and 0 <= x < 2^32, floor((2^32-1)/m) gives a
 * quotient estimate at most one below floor(x/m). A single subtraction
 * corrects the remainder. The table is shared by standard and custom moduli. */
struct ReciprocalTable { uint value[257]; };

constexpr ReciprocalTable make_reciprocal_table() {
    ReciprocalTable table = {};
    for (uint m = 2; m <= 256; ++m) table.value[m] = 0xffffffffu / m;
    return table;
}

constant constexpr ReciprocalTable encode_reciprocal = make_reciprocal_table();

inline uint reduce_u32(uint x, uint m, uint reciprocal) {
    uint r = x - mulhi(x, reciprocal) * m;
    return r >= m ? r - m : r;
}

inline uint mod_u32pair_53bit(uint hi21, uint lo32, uint m, uint reciprocal) {
    // 2^32 - reciprocal*m lies in [1,m], including m when m divides 2^32.
    uint radix_mod_m = 0u - reciprocal * m;
    return reduce_u32(hi21 * radix_mod_m + reduce_u32(lo32, m, reciprocal), m, reciprocal);
}

inline uint pow2_mod_u32(int exp, uint m, uint reciprocal) {
    uint result = 1u, base = 2u;
    for (uint e = (uint)exp; e; e >>= 1) {
        if (e & 1u) result = reduce_u32(result * base, m, reciprocal);
        base = reduce_u32(base * base, m, reciprocal);
    }
    return result;
}

inline int8_t center_mod_u8(uint r, uint m) {
    uint half_ceil = (m + 1u) >> 1u;
    if (r >= half_ceil) {
        return (int8_t)((int32_t)r - (int32_t)m);
    }
    return (int8_t)r;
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
                uint reciprocal = encode_reciprocal.value[m];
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
        uint reciprocal = encode_reciprocal.value[m];
        uint e = mod_u32pair_53bit(u_hi, u_lo, m, reciprocal);
        if (lshift != 0u) {
            e = reduce_u32(e << lshift, m, reciprocal);
        }
        if (sign != 0u && e != 0u) e = m - e;
        planes[(size_t)t * plane_stride + dst_off] = center_mod_u8(e, m);
    }
}

kernel void encode_a_u2(
    device const uint2 *A_u2 [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device int8_t *A_planes [[buffer(2)]],
    constant uint *moduli [[buffer(3)]],
    constant ozaki_mtl_encode_params_t &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int col = (int)gid.x; /* K dim */
    int row = (int)gid.y; /* M dim */
    if (row >= p.rows_pad || col >= p.cols_pad) return;

    size_t plane_stride = (size_t)p.rows_pad * (size_t)p.cols_pad;
    size_t dst_off = (size_t)row * (size_t)p.cols_pad + (size_t)col;

    if (row >= p.rows || col >= p.cols) {
        for (int t = 0; t < p.s; t++) {
            A_planes[(size_t)t * plane_stride + dst_off] = 0;
        }
        return;
    }

    uint2 val = A_u2[(size_t)row * (size_t)p.cols + (size_t)col];
    encode_u2_elem_to_planes(val, mu_A[row], p.s, moduli, A_planes, plane_stride, dst_off);
}

/* Reads row-major B (K x N) coalesced along N via a 16x16 threadgroup tile
 * and emits transposed zero-padded B_planes[s, N_pad, K_pad] coalesced along K. */
kernel void encode_b_nt_u2(
    device const uint2 *B_u2 [[buffer(0)]],
    device const int32_t *nu_B [[buffer(1)]],
    device int8_t *B_planes [[buffer(2)]],
    constant uint *moduli [[buffer(3)]],
    constant ozaki_mtl_encode_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    /* p.rows = N (cols of B), p.cols = K (rows of B) */
    threadgroup uint2 tile_B[16][17];
    threadgroup int nu_tile[16];

    int load_n = (int)(tgid.y * 16u + tid.x);
    int load_k = (int)(tgid.x * 16u + tid.y);
    if (load_k < p.cols && load_n < p.rows) {
        tile_B[tid.y][tid.x] = B_u2[(size_t)load_k * (size_t)p.rows + (size_t)load_n];
    } else {
        tile_B[tid.y][tid.x] = uint2(0u, 0u);
    }
    if (tid.y == 0u) {
        nu_tile[tid.x] = (load_n < p.rows) ? nu_B[load_n] : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int k_idx = (int)(tgid.x * 16u + tid.x); /* K_pad dim */
    int n_idx = (int)(tgid.y * 16u + tid.y); /* N_pad dim */
    if (n_idx >= p.rows_pad || k_idx >= p.cols_pad) return;

    size_t plane_stride = (size_t)p.rows_pad * (size_t)p.cols_pad;
    size_t dst_off = (size_t)n_idx * (size_t)p.cols_pad + (size_t)k_idx;

    if (n_idx >= p.rows || k_idx >= p.cols) {
        for (int t = 0; t < p.s; t++) {
            B_planes[(size_t)t * plane_stride + dst_off] = 0;
        }
        return;
    }

    uint2 val = tile_B[tid.x][tid.y];
    encode_u2_elem_to_planes(val, nu_tile[tid.y], p.s, moduli, B_planes, plane_stride, dst_off);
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
 * Phase 4 Sprint: Vectorized char4 Coalesced 1-mulhi Encoders
 * ============================================================================
 * Reduces a 64-bit unsigned integer (four 16-bit limbs dot-producted with
 * 2^(16k) mod m, m in [2, 255]; global upper bound 37,158,345 < 2^26 < 2^32)
 * mod m in a single reduce_u32 (1 mulhi instead of 2), processes 4 consecutive
 * K elements per thread sharing a single vector shift, and emits char4 stores
 * (128B contiguous writes per SIMD group in direct mode; 64B writes + 128B
 * contiguous reads in transposed 64x16 tiled mode when aligned). */

struct Pow2ModTable { uint value[257]; };

constexpr Pow2ModTable make_pow2_mod_table(uint shift) {
    Pow2ModTable table = {};
    for (uint m = 2; m <= 256; ++m) {
        uint r = 1u % m;
        for (uint i = 0; i < shift; ++i) {
            r = (r << 1) % m;
        }
        table.value[m] = r;
    }
    return table;
}

constant constexpr Pow2ModTable encode_r16 = make_pow2_mod_table(16u);
constant constexpr Pow2ModTable encode_r32 = make_pow2_mod_table(32u);
constant constexpr Pow2ModTable encode_r48 = make_pow2_mod_table(48u);

/* Exact FP32 reciprocal table for zero-mulhi centered reduction of odd moduli m in [3..255].
 * Exhaustively verified (0 mismatches across all 4.16B+ (odd m, sum) pairs up to max 64-bit sum). */
struct FloatInvTable { float value[257]; };

constexpr FloatInvTable make_float_inv_table() {
    FloatInvTable table = {};
    for (uint m = 2; m <= 256; ++m) table.value[m] = 1.0f / float(m);
    return table;
}

constant constexpr FloatInvTable encode_finv = make_float_inv_table();

/* Packed per-element state: 4 regs instead of 7 (saves 12 regs/thread across the
 * 4-element modulus loop). flags layout: bit0=sign, bit1=is_zero, bit2=big_shift,
 * bits[3..7]=lshift (0..24). */
constant uint ENC_FLAG_SIGN      = 1u;
constant uint ENC_FLAG_ZERO      = 2u;
constant uint ENC_FLAG_BIG_SHIFT = 4u;

struct EncElem {
    uint u_hi;
    uint u_lo;
    uint flags;
    int  total_shift;
};

inline EncElem zero_enc_elem() {
    EncElem z = {0u, 0u, ENC_FLAG_ZERO, 0};
    return z;
}

inline EncElem prep_encode_u2(uint2 p, int sh) {
    uint sign = (p.y >> 31) & 1u;
    uint bexp = (p.y >> 20) & 0x7FFu;
    uint frac_hi = p.y & 0xFFFFFu;
    uint lo32 = p.x;

    if (bexp == 0u && frac_hi == 0u && lo32 == 0u) {
        return zero_enc_elem();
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
        return zero_enc_elem();
    }
    if (total_shift > 24) {
        EncElem out = {hi21, lo32, sign | ENC_FLAG_BIG_SHIFT, total_shift};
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
            return zero_enc_elem();
        }
    } else if (total_shift <= 11) {
        /* 53-bit significand shifted left by 1..11 fits exactly in 64 bits
         * (u_hi < 2^32), so any element with total_shift <= 11 uses the 1-mulhi
         * branchless fast path with zero secondary reduction or per-modulus shift
         * branches. Under standard FAST scaling this holds unconditionally for
         * finite inputs at s <= 16 (max total_shift <= 10), and holds for typical
         * uniform/HPL bounded inputs at s = 17..18 when total_shift <= 11 (e.g.,
         * all-ones at K = 1024, s = 18 hits total_shift = 12 and uses the exact
         * slow path). */
        if (total_shift > 0) {
            uint sh_l = (uint)total_shift;
            u_hi = (hi21 << sh_l) | (lo32 >> (32u - sh_l));
            u_lo = lo32 << sh_l;
        }
    } else {
        lshift = (uint)total_shift;
    }
    EncElem out = {u_hi, u_lo, sign | (lshift << 3), total_shift};
    return out;
}

inline int8_t encode_one_mod256(EncElem el) {
    if ((el.flags & (ENC_FLAG_ZERO | ENC_FLAG_BIG_SHIFT)) != 0u) return 0;
    uint lshift = el.flags >> 3;
    uint e = (el.u_lo << lshift) & 255u;
    if ((el.flags & ENC_FLAG_SIGN) != 0u && e != 0u) e = 256u - e;
    return (e >= 128u) ? (int8_t)((int32_t)e - 256) : (int8_t)e;
}

inline int8_t encode_one_mod(
    EncElem el, uint m, uint recip, uint r48, uint r32, uint r16, uint half_ceil)
{
    if ((el.flags & ENC_FLAG_ZERO) != 0u) return 0;
    ushort2 hi16 = as_type<ushort2>(el.u_hi);
    ushort2 lo16 = as_type<ushort2>(el.u_lo);
    uint sum = (uint)hi16.y * r48 + (uint)hi16.x * r32 + (uint)lo16.y * r16 + (uint)lo16.x;
    uint e = reduce_u32(sum, m, recip);
    if ((el.flags & ENC_FLAG_BIG_SHIFT) != 0u) {
        uint p2 = pow2_mod_u32(el.total_shift, m, recip);
        e = reduce_u32(e * p2, m, recip);
    } else {
        uint lshift = el.flags >> 3;
        if (lshift != 0u) {
            e = reduce_u32(e << lshift, m, recip);
        }
    }
    if ((el.flags & ENC_FLAG_SIGN) != 0u && e != 0u) e = m - e;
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

/* Zero-mulhi FP32-rint centered modular reduction for odd m in [3..255].
 * Avoids 1-issue/cycle AGX mulhi in favor of 4-issue FP32 mul + rint + int mad. */
inline int8_t encode_one_mod_fast_odd(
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
    return (int8_t)(is_neg ? -r : r);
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
                uint recip = encode_reciprocal.value[m];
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
            uint recip = encode_reciprocal.value[m];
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

/* Compile-time standard moduli constants for s in {14, 16, 18..24} (prefixes of
 * kStandardModuli[24]). Host only sets std_mod_tag == s after verifying exact
 * modulus equality. */
constant constexpr int kStdMi24[24] = {
    256, 255, 253, 251, 247, 239, 233, 229,
    227, 223, 217, 211, 199, 197, 193, 191,
    181, 179, 173, 167, 163, 157, 151, 149
};
constant constexpr int kStdHc24[24] = {
    128, 128, 127, 126, 124, 120, 117, 115,
    114, 112, 109, 106, 100,  99,  97,  96,
     91,  90,  87,  84,  82,  79,  76,  75
};
constant constexpr float kStdInv24[24] = {
    0x1p-8f,        0x1.010102p-8f, 0x1.03091cp-8f, 0x1.05198p-8f,
    0x1.0953f4p-8f, 0x1.12358ep-8f, 0x1.194538p-8f, 0x1.1e2ef4p-8f,
    0x1.20b47p-8f,  0x1.25e228p-8f, 0x1.2e025cp-8f, 0x1.3698ep-8f,
    0x1.49539ep-8f, 0x1.4cab88p-8f, 0x1.539094p-8f, 0x1.571ed4p-8f,
    0x1.6a13cep-8f, 0x1.6e1f76p-8f, 0x1.7ad22p-8f,  0x1.886e6p-8f,
    0x1.920fb4p-8f, 0x1.a16d4p-8f,  0x1.b20364p-8f, 0x1.b7d6c4p-8f
};
constant constexpr uint kStdR16_24[24] = {
    0u, 1u, 9u, 25u, 81u, 50u, 63u, 42u,
    160u, 197u, 2u, 126u, 65u, 132u, 109u, 23u,
    14u, 22u, 142u, 72u, 10u, 67u, 2u, 125u
};
constant constexpr uint kStdR32_24[24] = {
    0u, 1u, 81u, 123u, 139u, 110u, 8u, 161u,
    176u, 7u, 4u, 51u, 46u, 88u, 108u, 147u,
    15u, 126u, 96u, 7u, 100u, 93u, 4u, 129u
};
constant constexpr uint kStdR48_24[24] = {
    0u, 1u, 223u, 63u, 144u, 3u, 38u, 121u,
    12u, 41u, 8u, 96u, 5u, 190u, 192u, 134u,
    29u, 87u, 138u, 3u, 22u, 108u, 8u, 33u
};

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
inline void encode_trans_strided_vec4_128_impl(
    device const uint2 *vals,
    device const int32_t *shifts,
    device int8_t *out_planes,
    constant uint *moduli,
    constant ozaki_mtl_encode_strided_params_t &p,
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
        const int load_k = (int)(tgid.x * 128u + lk);
        const uint k4 = lk >> 2;
        tile[lk & 3u][v_load][k4 ^ v_load] = (v_ok && load_k < p.cols)
            ? vals[(size_t)load_k * e_str + v_off] : uint2(0u, 0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int cols_pad_c4 = p.cols_pad >> 2;
    const int c4 = (int)(tgid.x * 32u + tid.x);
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
        emit_enc4_dispatch(e0, e1, e2, e3, p.s, (uint)p.pad0, moduli, out_c4, plane_stride_c4, dst_c4);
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
    encode_trans_strided_vec4_128_impl(vals, shifts, out_planes, moduli, p, tile, tgid, tid);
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
    encode_trans_strided_vec4_128_impl(vals, shifts, out_planes, moduli, p, tile, tgid, tid);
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

    const uint v_load = tid.x & 15u;
    const uint k_sub  = (tid.y << 1) | (tid.x >> 4);
    const int load_v = (int)(tgid.y * 16u + v_load);
    const bool v_ok = (load_v < p.rows);
    const size_t v_off = (size_t)load_v * (size_t)p.vec_stride;
    const size_t e_str = (size_t)p.elem_stride;

    #pragma unroll
    for (uint step = 0u; step < 8u; ++step) {
        const uint lk = step * 16u + k_sub;
        const uint local_k = tgid.x * 128u + lk;
        const uint global_k = p.k_offset + local_k;
        const uint k4 = lk >> 2;
        tile[lk & 3u][v_load][k4 ^ v_load] =
            (v_ok && local_k < p.k_chunk_len && (int)global_k < p.cols)
            ? vals[(size_t)local_k * e_str + v_off] : uint2(0u, 0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int cols_pad_c4 = p.cols_pad >> 2;
    const int c4 = (int)((p.k_offset >> 2) + tgid.x * 32u + tid.x);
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
        emit_enc4_dispatch(e0, e1, e2, e3, p.s, p.std_mod_tag, moduli, out_c4, plane_stride_c4, dst_c4);
    }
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
constant int fused_zero_exponent = -32768;

inline void fused_fast_scale_accum_exact(uint2 bits, thread int &cur_peak, thread float &cur_sum) {
    uint stored_exp = (bits.y >> 20) & 0x7FFu;
    if (stored_exp != 0u) {
        if (stored_exp == 0x7FFu) {
            cur_peak = 1024;
            cur_sum = 0.0f;
            return;
        }
        if (cur_peak > 1023) return;
        int exponent = (int)stored_exp - 1023;
        uint mant23 = ((bits.y & 0xFFFFFu) << 3) | (bits.x >> 29);
        if (exponent > cur_peak) {
            if (cur_peak != fused_zero_exponent) {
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
    if (cur_peak > 1023) return;
    int exponent = (hi != 0u) ? (63 - (int)clz(hi) - 1074) : (31 - (int)clz(bits.x) - 1074);
    int cut = (exponent + 1074) - 23;
    uint64_t sig = ((uint64_t)hi << 32) | (uint64_t)bits.x;
    uint top24 = (uint)(cut >= 0 ? (sig >> cut) : (sig << -cut));
    uint mant23 = top24 & 0x7FFFFFu;
    if (exponent > cur_peak) {
        if (cur_peak != fused_zero_exponent) {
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

inline void fused_fast_accum_branchless(uint2 bits, thread uint &max_u, thread float &sum_sq, thread uint &extreme) {
    uint u = bits.y & 0x7FFFFFFFu;
    uint se = u >> 20;
    bool is_zero = ((u | bits.x) == 0u);
    bool in_range = ((se - 969u) <= 108u);
    extreme |= (!is_zero && !in_range) ? 1u : 0u;
    uint f_bits = in_range ? (((u - (896u << 20)) << 3) | (bits.x >> 29)) : 0u;
    float fv = as_type<float>(f_bits);
    sum_sq = fma(fv, fv, sum_sq);
    max_u = max(max_u, in_range ? u : 0u);
}

inline void fused_split_half_log2_f32(float x, thread int &int_part, thread float &frac_part) {
    int e = 0;
    float m = frexp(x, e);
    int is_odd = e & 1;
    int q = (e - is_odd) / 2;
    if (is_odd != 0) m *= 2.0f;
    int_part = q;
    frac_part = 0.5f * log2(m);
}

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
    const uint pairs = p.cols >> 1;

    int cur_peak = fused_zero_exponent;
    float cur_sum = 0.0f;
    if (p.cols <= 65536u) {
        uint max_u = 0u;
        float sum0 = 0.0f, sum1 = 0.0f;
        uint extreme = 0u;
        for (uint k = tid; k < pairs; k += FusedThreads) {
            uint4 v = row_u4[k];
            fused_fast_accum_branchless(v.xy, max_u, sum0, extreme);
            fused_fast_accum_branchless(v.zw, max_u, sum1, extreme);
        }
        if ((p.cols & 1u) != 0u && tid == 0u) {
            fused_fast_accum_branchless(row_ptr[p.cols - 1u], max_u, sum0, extreme);
        }
        if (extreme != 0u) {
            for (uint k = tid; k < pairs; k += FusedThreads) {
                uint4 v = row_u4[k];
                fused_fast_scale_accum_exact(v.xy, cur_peak, cur_sum);
                fused_fast_scale_accum_exact(v.zw, cur_peak, cur_sum);
            }
            if ((p.cols & 1u) != 0u && tid == 0u) {
                fused_fast_scale_accum_exact(row_ptr[p.cols - 1u], cur_peak, cur_sum);
            }
        } else if (max_u != 0u) {
            cur_peak = (int)(max_u >> 20) - 1023;
            cur_sum = ldexp(sum0 + sum1, -2 * cur_peak);
        }
    } else {
        for (uint k = tid; k < pairs; k += FusedThreads) {
            uint4 v = row_u4[k];
            fused_fast_scale_accum_exact(v.xy, cur_peak, cur_sum);
            fused_fast_scale_accum_exact(v.zw, cur_peak, cur_sum);
        }
        if ((p.cols & 1u) != 0u && tid == 0u) {
            fused_fast_scale_accum_exact(row_ptr[p.cols - 1u], cur_peak, cur_sum);
        }
    }

    int sg_peak = simd_max(cur_peak);
    if (simd_lane == 0u) sg_peaks[simd_id] = sg_peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int global_peak = sg_peaks[0];
    for (uint i = 1u; i < simd_groups; ++i) {
        global_peak = max(global_peak, sg_peaks[i]);
    }

    float scaled_sum = 0.0f;
    if (global_peak != fused_zero_exponent && global_peak <= 1023 && cur_peak != fused_zero_exponent) {
        int shift = cur_peak - global_peak;
        scaled_sum = (shift >= -50) ? ldexp(cur_sum, 2 * shift) : 0.0f;
    }
    float sg_sum = simd_sum(scaled_sum);
    if (simd_lane == 0u) sg_sums[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float total_sum = 0.0f;
        if (global_peak != fused_zero_exponent && global_peak <= 1023) {
            for (uint i = 0u; i < simd_groups; ++i) {
                total_sum += sg_sums[i];
            }
        }
        scan_out[global_row] = {global_peak, total_sum};

        int out_sh = 0;
        uint ok = 1u;
        if (global_peak > 1023) {
            atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
            ok = 0u;
        } else if (global_peak == fused_zero_exponent && total_sum == 0.0f) {
            out_sh = 0;
        } else if (p.allow_gpu_accept == 0u || global_peak < -1074
                   || !(total_sum >= 1.0f && total_sum <= p.max_norm_square)) {
            atomic_fetch_or_explicit(status_flag, 2u, memory_order_relaxed);
            ok = 0u;
        } else {
            int q_hi = 0, q_lo = 0;
            float f_hi = 0.0f, f_lo = 0.0f;
            fused_split_half_log2_f32(total_sum * p.inv_one_minus_margin, q_hi, f_hi);
            fused_split_half_log2_f32(total_sum * p.inv_one_plus_margin, q_lo, f_lo);
            int fl_lo = (p.half_budget_int - global_peak - q_hi)
                      + (int)floor(p.half_budget_frac - f_hi - p.fp32_margin);
            int fl_hi = (p.half_budget_int - global_peak - q_lo)
                      + (int)floor(p.half_budget_frac - f_lo + p.fp32_margin);
            if (fl_lo == fl_hi) {
                out_sh = fl_lo;
            } else {
                atomic_fetch_or_explicit(status_flag, 2u, memory_order_relaxed);
                ok = 0u;
            }
        }
        shifts_out[global_row] = out_sh;
        tg_shift = out_sh;
        tg_ok = ok;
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
