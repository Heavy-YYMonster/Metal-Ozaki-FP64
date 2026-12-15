#ifndef OZAKI_ENCODE_ELEMENT_METAL_H
#define OZAKI_ENCODE_ELEMENT_METAL_H

#include "ozaki_residue.metal.h"

// Scalar decomposition and modular reductions shared by real, Gaussian
// and batched products. Complex combination and plane layout stay local.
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

inline int odd_centered(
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

inline uint mod_general_u32(
    EncElem el, uint m, uint recip, uint r48, uint r32, uint r16)
{
    if ((el.flags & ENC_FLAG_ZERO) != 0u) return 0u;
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
    return e;
}

inline int8_t encode_one_mod_fast_odd(uint hi, uint lo, bool neg, int m, float inv,
                                      uint r48, uint r32, uint r16, int half_ceil) {
    return int8_t(odd_centered(hi, lo, neg, m, inv, r48, r32, r16, half_ceil));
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

#endif
