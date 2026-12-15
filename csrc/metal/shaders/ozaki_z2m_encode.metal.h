#ifndef OZAKI_Z2M_ENCODE_METAL_H
#define OZAKI_Z2M_ENCODE_METAL_H

/* ============================================================================
 * Compile-Time Modular Reduction Tables
 * ============================================================================ */

#include "ozaki_encode_element.metal.h"

/* Emits 4 complex elements to 2*s centered int8_t planes:
 *   plane 2*t   = center((a_r + r_t * a_i) mod m_t)
 *   plane 2*t+1 = center((a_r - r_t * a_i) mod m_t) */
inline void z2m_emit_quad_to_planes(
    EncElem re0, EncElem re1, EncElem re2, EncElem re3,
    EncElem im0, EncElem im1, EncElem im2, EncElem im3,
    int s, constant ozaki_mtl_z2m_moduli_buf_t &mbuf,
    device char4 *out_c4, size_t plane_stride_c4, size_t dst_c4)
{
    const uint all_zero =
        (re0.flags & re1.flags & re2.flags & re3.flags &
         im0.flags & im1.flags & im2.flags & im3.flags & ENC_FLAG_ZERO);
    if (all_zero != 0u) {
        for (int p = 0; p < 2 * s; ++p) {
            out_c4[(size_t)p * plane_stride_c4 + dst_c4] = char4(0);
        }
        return;
    }

    const uint any_shift =
        (re0.flags | re1.flags | re2.flags | re3.flags |
         im0.flags | im1.flags | im2.flags | im3.flags)
        & ~(ENC_FLAG_SIGN | ENC_FLAG_ZERO);

    if (any_shift == 0u) {
        /* Zero-mulhi FP32-rint fast path (all 4k+1 moduli are odd in [29..241]). */
        const bool sr0 = (re0.flags & ENC_FLAG_SIGN) != 0u;
        const bool sr1 = (re1.flags & ENC_FLAG_SIGN) != 0u;
        const bool sr2 = (re2.flags & ENC_FLAG_SIGN) != 0u;
        const bool sr3 = (re3.flags & ENC_FLAG_SIGN) != 0u;
        const bool si0 = (im0.flags & ENC_FLAG_SIGN) != 0u;
        const bool si1 = (im1.flags & ENC_FLAG_SIGN) != 0u;
        const bool si2 = (im2.flags & ENC_FLAG_SIGN) != 0u;
        const bool si3 = (im3.flags & ENC_FLAG_SIGN) != 0u;

        for (int t = 0; t < s; ++t) {
            uint m = mbuf.m[t];
            int m_i = (int)m;
            int rt_i = (int)mbuf.r[t];
            int hc = (int)((m + 1u) >> 1u);
            float inv_m = encode_finv.value[m];
            uint r48 = encode_r48.value[m];
            uint r32 = encode_r32.value[m];
            uint r16 = encode_r16.value[m];

            int ar0 = odd_centered(re0.u_hi, re0.u_lo, sr0, m_i, inv_m, r48, r32, r16, hc);
            int ar1 = odd_centered(re1.u_hi, re1.u_lo, sr1, m_i, inv_m, r48, r32, r16, hc);
            int ar2 = odd_centered(re2.u_hi, re2.u_lo, sr2, m_i, inv_m, r48, r32, r16, hc);
            int ar3 = odd_centered(re3.u_hi, re3.u_lo, sr3, m_i, inv_m, r48, r32, r16, hc);

            int ai0 = odd_centered(im0.u_hi, im0.u_lo, si0, m_i, inv_m, r48, r32, r16, hc);
            int ai1 = odd_centered(im1.u_hi, im1.u_lo, si1, m_i, inv_m, r48, r32, r16, hc);
            int ai2 = odd_centered(im2.u_hi, im2.u_lo, si2, m_i, inv_m, r48, r32, r16, hc);
            int ai3 = odd_centered(im3.u_hi, im3.u_lo, si3, m_i, inv_m, r48, r32, r16, hc);

            int rai0 = rt_i * ai0;
            int rai1 = rt_i * ai1;
            int rai2 = rt_i * ai2;
            int rai3 = rt_i * ai3;

            out_c4[(size_t)(2 * t) * plane_stride_c4 + dst_c4] = char4(
                center_i32_odd_fast(ar0 + rai0, m_i, inv_m, hc),
                center_i32_odd_fast(ar1 + rai1, m_i, inv_m, hc),
                center_i32_odd_fast(ar2 + rai2, m_i, inv_m, hc),
                center_i32_odd_fast(ar3 + rai3, m_i, inv_m, hc));
            out_c4[(size_t)(2 * t + 1) * plane_stride_c4 + dst_c4] = char4(
                center_i32_odd_fast(ar0 - rai0, m_i, inv_m, hc),
                center_i32_odd_fast(ar1 - rai1, m_i, inv_m, hc),
                center_i32_odd_fast(ar2 - rai2, m_i, inv_m, hc),
                center_i32_odd_fast(ar3 - rai3, m_i, inv_m, hc));
        }
        return;
    }

    /* Exact general path for total_shift >= 12 or big-shift elements. */
    for (int t = 0; t < s; ++t) {
        uint m = mbuf.m[t];
        uint rt = mbuf.r[t];
        uint recip = mod_reciprocal.value[m];
        uint r48 = encode_r48.value[m];
        uint r32 = encode_r32.value[m];
        uint r16 = encode_r16.value[m];

        uint ar0 = mod_general_u32(re0, m, recip, r48, r32, r16);
        uint ar1 = mod_general_u32(re1, m, recip, r48, r32, r16);
        uint ar2 = mod_general_u32(re2, m, recip, r48, r32, r16);
        uint ar3 = mod_general_u32(re3, m, recip, r48, r32, r16);

        uint rai0 = reduce_u32(rt * mod_general_u32(im0, m, recip, r48, r32, r16), m, recip);
        uint rai1 = reduce_u32(rt * mod_general_u32(im1, m, recip, r48, r32, r16), m, recip);
        uint rai2 = reduce_u32(rt * mod_general_u32(im2, m, recip, r48, r32, r16), m, recip);
        uint rai3 = reduce_u32(rt * mod_general_u32(im3, m, recip, r48, r32, r16), m, recip);

        uint up0 = ar0 + rai0; if (up0 >= m) up0 -= m;
        uint up1 = ar1 + rai1; if (up1 >= m) up1 -= m;
        uint up2 = ar2 + rai2; if (up2 >= m) up2 -= m;
        uint up3 = ar3 + rai3; if (up3 >= m) up3 -= m;

        uint um0 = (ar0 >= rai0) ? (ar0 - rai0) : (ar0 + m - rai0);
        uint um1 = (ar1 >= rai1) ? (ar1 - rai1) : (ar1 + m - rai1);
        uint um2 = (ar2 >= rai2) ? (ar2 - rai2) : (ar2 + m - rai2);
        uint um3 = (ar3 >= rai3) ? (ar3 - rai3) : (ar3 + m - rai3);

        out_c4[(size_t)(2 * t) * plane_stride_c4 + dst_c4] = char4(
            center_mod_u8(up0, m),
            center_mod_u8(up1, m),
            center_mod_u8(up2, m),
            center_mod_u8(up3, m));
        out_c4[(size_t)(2 * t + 1) * plane_stride_c4 + dst_c4] = char4(
            center_mod_u8(um0, m),
            center_mod_u8(um1, m),
            center_mod_u8(um2, m),
            center_mod_u8(um3, m));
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
    out_p = center_i32_odd_fast(sre + sim, m_i, inv_m, hc);
    out_m = center_i32_odd_fast(sre - sim, m_i, inv_m, hc);
}

inline void z2m_encode_std_pair(
    uint r_hi, uint r_lo, bool sr, uint i_hi, uint i_lo, bool si,
    int t, thread int8_t &out_p, thread int8_t &out_m)
{
    z2m_encode_pair_fast_odd(r_hi, r_lo, sr, i_hi, i_lo, si,
        kZ2mEncMi18[t], kZ2mEncInv18[t], kZ2mEncHc18[t],
        kZ2mEncR48_18[t], kZ2mEncR32_18[t], kZ2mEncR16_18[t],
        kZ2mEncR48r_18[t], kZ2mEncR32r_18[t], kZ2mEncR16r_18[t], kZ2mEncRt18[t],
        out_p, out_m);
}

inline void z2m_store_std_plane(
    EncElem re0, EncElem re1, EncElem re2, EncElem re3,
    EncElem im0, EncElem im1, EncElem im2, EncElem im3,
    int t, device char4 *out, size_t stride, size_t dst) {
    int8_t p0, m0, p1, m1, p2, m2, p3, m3;
    z2m_encode_std_pair(re0.u_hi, re0.u_lo, re0.flags & ENC_FLAG_SIGN,
                         im0.u_hi, im0.u_lo, im0.flags & ENC_FLAG_SIGN, t, p0, m0);
    z2m_encode_std_pair(re1.u_hi, re1.u_lo, re1.flags & ENC_FLAG_SIGN,
                         im1.u_hi, im1.u_lo, im1.flags & ENC_FLAG_SIGN, t, p1, m1);
    z2m_encode_std_pair(re2.u_hi, re2.u_lo, re2.flags & ENC_FLAG_SIGN,
                         im2.u_hi, im2.u_lo, im2.flags & ENC_FLAG_SIGN, t, p2, m2);
    z2m_encode_std_pair(re3.u_hi, re3.u_lo, re3.flags & ENC_FLAG_SIGN,
                         im3.u_hi, im3.u_lo, im3.flags & ENC_FLAG_SIGN, t, p3, m3);
    out[size_t(2 * t) * stride + dst] = char4(p0, p1, p2, p3);
    out[size_t(2 * t + 1) * stride + dst] = char4(m0, m1, m2, m3);
}

template <int S>
inline void z2m_emit_quad_std_fast(
    EncElem re0, EncElem re1, EncElem re2, EncElem re3,
    EncElem im0, EncElem im1, EncElem im2, EncElem im3,
    int s, constant ozaki_mtl_z2m_moduli_buf_t &mbuf,
    device char4 *out_c4, size_t plane_stride_c4, size_t dst_c4)
{
    const int count = S ? S : s;
    const uint all_zero =
        (re0.flags & re1.flags & re2.flags & re3.flags &
         im0.flags & im1.flags & im2.flags & im3.flags & ENC_FLAG_ZERO);
    if (all_zero != 0u) {
        if constexpr (S) {
            #pragma unroll
            for (int p = 0; p < 2 * S; ++p) out_c4[size_t(p) * plane_stride_c4 + dst_c4] = char4(0);
        } else {
            for (int p = 0; p < 2 * s; ++p) out_c4[size_t(p) * plane_stride_c4 + dst_c4] = char4(0);
        }
        return;
    }

    const uint any_shift =
        (re0.flags | re1.flags | re2.flags | re3.flags |
         im0.flags | im1.flags | im2.flags | im3.flags)
        & ~(ENC_FLAG_SIGN | ENC_FLAG_ZERO);
    if (any_shift != 0u) {
        z2m_emit_quad_to_planes(
            re0, re1, re2, re3, im0, im1, im2, im3, count, mbuf, out_c4, plane_stride_c4, dst_c4);
        return;
    }

    if constexpr (S) {
        #pragma unroll
        for (int t = 0; t < S; ++t)
            z2m_store_std_plane(re0, re1, re2, re3, im0, im1, im2, im3, t, out_c4, plane_stride_c4, dst_c4);
    } else {
        for (int t = 0; t < s; ++t)
            z2m_store_std_plane(re0, re1, re2, re3, im0, im1, im2, im3, t, out_c4, plane_stride_c4, dst_c4);
    }
}

inline void z2m_emit_quad_dispatch(
    EncElem re0, EncElem re1, EncElem re2, EncElem re3,
    EncElem im0, EncElem im1, EncElem im2, EncElem im3,
    int s, constant ozaki_mtl_z2m_moduli_buf_t &mbuf,
    device char4 *out_c4, size_t plane_stride_c4, size_t dst_c4)
{
    if (s == 18) {
        z2m_emit_quad_std_fast<18>(re0, re1, re2, re3, im0, im1, im2, im3, s, mbuf, out_c4, plane_stride_c4, dst_c4);
    } else if (s == 16) {
        z2m_emit_quad_std_fast<16>(re0, re1, re2, re3, im0, im1, im2, im3, s, mbuf, out_c4, plane_stride_c4, dst_c4);
    } else if (s == 15) {
        z2m_emit_quad_std_fast<15>(re0, re1, re2, re3, im0, im1, im2, im3, s, mbuf, out_c4, plane_stride_c4, dst_c4);
    } else if (s <= 18) {
        z2m_emit_quad_std_fast<0>(re0, re1, re2, re3, im0, im1, im2, im3, s, mbuf, out_c4, plane_stride_c4, dst_c4);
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

        EncElem re0 = prep_encode_u2(z0.xy, sh);
        EncElem re1 = (col0 + 1u < n_cols) ? prep_encode_u2(z1.xy, sh) : zero_enc_elem();
        EncElem re2 = (col0 + 2u < n_cols) ? prep_encode_u2(z2.xy, sh) : zero_enc_elem();
        EncElem re3 = (col0 + 3u < n_cols) ? prep_encode_u2(z3.xy, sh) : zero_enc_elem();

        EncElem im0 = prep_encode_u2(uint2(z0.z, z0.w ^ conj_mask), sh);
        EncElem im1 = (col0 + 1u < n_cols) ? prep_encode_u2(uint2(z1.z, z1.w ^ conj_mask), sh) : zero_enc_elem();
        EncElem im2 = (col0 + 2u < n_cols) ? prep_encode_u2(uint2(z2.z, z2.w ^ conj_mask), sh) : zero_enc_elem();
        EncElem im3 = (col0 + 3u < n_cols) ? prep_encode_u2(uint2(z3.z, z3.w ^ conj_mask), sh) : zero_enc_elem();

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

    EncElem re0 = prep_encode_u2(z0.xy, sh);
    EncElem re1 = (col0 + 1 < p.cols) ? prep_encode_u2(z1.xy, sh) : zero_enc_elem();
    EncElem re2 = (col0 + 2 < p.cols) ? prep_encode_u2(z2.xy, sh) : zero_enc_elem();
    EncElem re3 = (col0 + 3 < p.cols) ? prep_encode_u2(z3.xy, sh) : zero_enc_elem();

    EncElem im0 = prep_encode_u2(uint2(z0.z, z0.w ^ conj_mask), sh);
    EncElem im1 = (col0 + 1 < p.cols) ? prep_encode_u2(uint2(z1.z, z1.w ^ conj_mask), sh) : zero_enc_elem();
    EncElem im2 = (col0 + 2 < p.cols) ? prep_encode_u2(uint2(z2.z, z2.w ^ conj_mask), sh) : zero_enc_elem();
    EncElem im3 = (col0 + 3 < p.cols) ? prep_encode_u2(uint2(z3.z, z3.w ^ conj_mask), sh) : zero_enc_elem();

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

    EncElem re0 = prep_encode_u2(z0.xy, sh);
    EncElem re1 = (col0 + 1 < p.cols) ? prep_encode_u2(z1.xy, sh) : zero_enc_elem();
    EncElem re2 = (col0 + 2 < p.cols) ? prep_encode_u2(z2.xy, sh) : zero_enc_elem();
    EncElem re3 = (col0 + 3 < p.cols) ? prep_encode_u2(z3.xy, sh) : zero_enc_elem();

    EncElem im0 = prep_encode_u2(uint2(z0.z, z0.w ^ conj_mask), sh);
    EncElem im1 = (col0 + 1 < p.cols) ? prep_encode_u2(uint2(z1.z, z1.w ^ conj_mask), sh) : zero_enc_elem();
    EncElem im2 = (col0 + 2 < p.cols) ? prep_encode_u2(uint2(z2.z, z2.w ^ conj_mask), sh) : zero_enc_elem();
    EncElem im3 = (col0 + 3 < p.cols) ? prep_encode_u2(uint2(z3.z, z3.w ^ conj_mask), sh) : zero_enc_elem();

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

#endif
