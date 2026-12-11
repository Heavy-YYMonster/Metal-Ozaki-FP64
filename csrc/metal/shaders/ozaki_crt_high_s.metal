#include <metal_stdlib>
#include "ozaki_metal_shared.h"

using namespace metal;

static_assert(sizeof(ozaki_mtl_crt_params_t) == 2232, "ozaki_mtl_crt_params_t size mismatch");
static_assert(sizeof(ozaki_mtl_crt_epilogue_t) == 48, "ozaki_mtl_crt_epilogue_t size mismatch");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, alpha_kind) == 0, "alpha_kind offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, alpha_sign) == 4, "alpha_sign offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, alpha_exp2) == 8, "alpha_exp2 offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, alpha_nlimbs) == 12, "alpha_nlimbs offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, alpha_limbs) == 16, "alpha_limbs offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, beta_kind) == 24, "beta_kind offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, pad0) == 28, "pad0 offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, beta_lo) == 32, "beta_lo offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, beta_hi) == 36, "beta_hi offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, c_row_stride) == 40, "c_row_stride offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, c_col_stride) == 44, "c_col_stride offset");

/* ============================================================================
 * Lazy High-s (s = 19..24) Specialized Compile-Time CRT Kernels
 * ============================================================================
 * Loaded and compiled on demand (under ctx->mutex) only when a caller requests
 * s >= 19, keeping cold ozaki_crt.metal (s <= 18) startup fast.
 * Contains all 6x12 vec4/colmajor + 6x2 vec2 specialized kernels (84 kernels),
 * kS19..kS24 compile-time tables, and bit-exact IEEE-754 soft-FP64 helpers.
 * Zero double, MTLLanguageVersion4_0, MTLMathModeSafe, no exp2, no 64-bit mulhi.
 */

inline uint2 pack_f64_u2(int sign, int exp_unbiased, uint64_t sig53) {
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

inline int clz64(uint64_t x) {
    uint hi = (uint)(x >> 32);
    if (hi != 0u) return (int)clz(hi);
    return 32 + (int)clz((uint)x);
}

inline uint2 u64_to_u2(uint64_t x) {
    return uint2((uint)(x & 0xFFFFFFFFULL), (uint)(x >> 32));
}

inline uint64_t u2_to_u64(uint2 x) {
    return ((uint64_t)x.y << 32) | (uint64_t)x.x;
}

inline uint2 soft_f64_nan_prop_u2(uint64_t a_bits, uint64_t b_bits, bool a_nan, bool b_nan) {
    constexpr uint64_t kQNaNBit = 0x0008000000000000ULL;
    bool a_snan = a_nan && ((a_bits & kQNaNBit) == 0ULL);
    bool b_snan = b_nan && ((b_bits & kQNaNBit) == 0ULL);
    if (a_snan) return u64_to_u2(a_bits | kQNaNBit);
    if (b_snan) return u64_to_u2(b_bits | kQNaNBit);
    if (a_nan)  return u64_to_u2(a_bits);
    return u64_to_u2(b_bits);
}

inline uint2 soft_f64_mul_u2(uint2 a, uint2 b) {
    uint64_t a_bits = u2_to_u64(a);
    uint64_t b_bits = u2_to_u64(b);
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
        return soft_f64_nan_prop_u2(a_bits, b_bits, a_nan, b_nan);
    }

    bool a_zero = (exp_a == 0u) && (frac_a == 0ULL);
    bool b_zero = (exp_b == 0u) && (frac_b == 0ULL);
    bool a_inf  = (exp_a == 0x7FFu);
    bool b_inf  = (exp_b == 0x7FFu);

    if (a_inf || b_inf) {
        if (a_zero || b_zero) {
            return uint2(0u, 0x7FF80000u);
        }
        return uint2(0u, ((uint)res_sign << 31) | 0x7FF00000u);
    }
    if (a_zero || b_zero) {
        return uint2(0u, (uint)res_sign << 31);
    }

    int ea, eb;
    uint64_t sig_a, sig_b;
    if (exp_a == 0u) {
        int lz = clz64(frac_a) - 11;
        sig_a = frac_a << lz;
        ea = -1022 - lz;
    } else {
        sig_a = (1ULL << 52) | frac_a;
        ea = (int)exp_a - 1023;
    }
    if (exp_b == 0u) {
        int lz = clz64(frac_b) - 11;
        sig_b = frac_b << lz;
        eb = -1022 - lz;
    } else {
        sig_b = (1ULL << 52) | frac_b;
        eb = (int)exp_b - 1023;
    }

    /* Exact 53x53 -> 106-bit product via 32x32->64 splits (avoids AGX 64-bit mulhi). */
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

    /* Normalize exact 128-bit product so MSB sits at bit 127 (q_hi bit 63). */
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

    if (res_exp >= 1024) {
        return pack_f64_u2(res_sign, 1024, 0ULL);
    }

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
        return pack_f64_u2(res_sign, res_exp, sig53);
    }

    int total_shift = -1011 - res_exp;
    if (total_shift > 64) {
        return pack_f64_u2(res_sign, 0, 0ULL);
    }
    if (total_shift == 64) {
        bool sticky = ((q_hi & 0x7FFFFFFFFFFFFFFFULL) != 0ULL) || (q_lo != 0ULL);
        return sticky ? pack_f64_u2(res_sign, -1022, 1ULL) : pack_f64_u2(res_sign, 0, 0ULL);
    }
    uint64_t sig = q_hi >> total_shift;
    uint64_t guard = (q_hi >> (total_shift - 1)) & 1ULL;
    uint64_t low_mask = (1ULL << (total_shift - 1)) - 1ULL;
    bool sticky = ((q_hi & low_mask) != 0ULL) || (q_lo != 0ULL);
    if (guard != 0ULL && (sticky || ((sig & 1ULL) != 0ULL))) {
        sig++;
    }
    return pack_f64_u2(res_sign, -1022, sig);
}

inline uint2 soft_f64_add_u2(uint2 a, uint2 b) {
    uint64_t a_bits = u2_to_u64(a);
    uint64_t b_bits = u2_to_u64(b);
    int sign_a = (int)(a.y >> 31);
    int sign_b = (int)(b.y >> 31);
    uint exp_a = (a.y >> 20) & 0x7FFu;
    uint exp_b = (b.y >> 20) & 0x7FFu;
    uint64_t frac_a = a_bits & 0x000FFFFFFFFFFFFFULL;
    uint64_t frac_b = b_bits & 0x000FFFFFFFFFFFFFULL;

    bool a_nan = (exp_a == 0x7FFu) && (frac_a != 0ULL);
    bool b_nan = (exp_b == 0x7FFu) && (frac_b != 0ULL);
    if (a_nan || b_nan) {
        return soft_f64_nan_prop_u2(a_bits, b_bits, a_nan, b_nan);
    }

    bool a_inf = (exp_a == 0x7FFu);
    bool b_inf = (exp_b == 0x7FFu);
    if (a_inf && b_inf) {
        if (sign_a != sign_b) {
            return uint2(0u, 0x7FF80000u);
        }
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
            int lz = clz64(r_ext) - 8;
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
    return pack_f64_u2(sign_a, res_exp, sig53);
}

inline int clamp_f64_scale(int64_t s64) {
    if (s64 > 4096LL) return 4096;
    if (s64 < -4096LL) return -4096;
    return (int)s64;
}

inline uint2 apply_beta_u2(uint2 p_val, uint2 c_old, constant ozaki_mtl_crt_epilogue_t &ep) {
    if (ep.beta_kind == 0) {
        return p_val;
    }
    if (ep.beta_kind == 1) {
        return soft_f64_add_u2(p_val, c_old);
    }
    if (ep.beta_kind == 2) {
        return soft_f64_add_u2(p_val, uint2(c_old.x, c_old.y ^ 0x80000000u));
    }
    uint2 beta_u2 = uint2(ep.beta_lo, ep.beta_hi);
    uint2 d_val = soft_f64_mul_u2(beta_u2, c_old);
    return soft_f64_add_u2(p_val, d_val);
}

inline uint2 u32x5_to_f64_rne_u2(
    int sign,
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4,
    int exp2_scale)
{
    int top_word;
    uint32_t hi32, mid32, lo32, tail_or;
    if (w4 != 0u) {
        top_word = 4; hi32 = w4; mid32 = w3; lo32 = w2; tail_or = w1 | w0;
    } else if (w3 != 0u) {
        top_word = 3; hi32 = w3; mid32 = w2; lo32 = w1; tail_or = w0;
    } else if (w2 != 0u) {
        top_word = 2; hi32 = w2; mid32 = w1; lo32 = w0; tail_or = 0u;
    } else if (w1 != 0u) {
        top_word = 1; hi32 = w1; mid32 = w0; lo32 = 0u; tail_or = 0u;
    } else if (w0 != 0u) {
        top_word = 0; hi32 = w0; mid32 = 0u; lo32 = 0u; tail_or = 0u;
    } else {
        return pack_f64_u2(0, 0, 0ULL);
    }

    int lz = (int)clz(hi32);
    int msb_bit = top_word * 32 + (31 - lz);
    int E = msb_bit + exp2_scale;
    if (E >= 1024) {
        return pack_f64_u2(sign, 1024, 0ULL);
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
        return pack_f64_u2(sign, E, sig53);
    }

    int shift = -1011 - E;
    if (shift > 64) {
        return pack_f64_u2(sign, 0, 0ULL);
    }
    if (shift == 64) {
        bool sticky = ((norm_hi & 0x7FFFFFFFFFFFFFFFULL) != 0ULL) || low_nonzero;
        return sticky ? pack_f64_u2(sign, -1022, 1ULL) : pack_f64_u2(sign, 0, 0ULL);
    }
    uint64_t sig = norm_hi >> shift;
    uint64_t guard = (norm_hi >> (shift - 1)) & 1ULL;
    uint64_t low_mask = (1ULL << (shift - 1)) - 1ULL;
    bool sticky = ((norm_hi & low_mask) != 0ULL) || low_nonzero;
    if (guard != 0ULL && (sticky || ((sig & 1ULL) != 0ULL))) {
        sig++;
    }
    return pack_f64_u2(sign, -1022, sig);
}

inline uint2 u32x7_to_f64_rne_u2(
    int sign,
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t w4, uint32_t w5, uint32_t w6,
    int exp2_scale)
{
    int top_word;
    uint32_t hi32, mid32, lo32, tail_or;
    if (w6 != 0u) {
        top_word = 6; hi32 = w6; mid32 = w5; lo32 = w4; tail_or = w3 | w2 | w1 | w0;
    } else if (w5 != 0u) {
        top_word = 5; hi32 = w5; mid32 = w4; lo32 = w3; tail_or = w2 | w1 | w0;
    } else if (w4 != 0u) {
        top_word = 4; hi32 = w4; mid32 = w3; lo32 = w2; tail_or = w1 | w0;
    } else if (w3 != 0u) {
        top_word = 3; hi32 = w3; mid32 = w2; lo32 = w1; tail_or = w0;
    } else if (w2 != 0u) {
        top_word = 2; hi32 = w2; mid32 = w1; lo32 = w0; tail_or = 0u;
    } else if (w1 != 0u) {
        top_word = 1; hi32 = w1; mid32 = w0; lo32 = 0u; tail_or = 0u;
    } else if (w0 != 0u) {
        top_word = 0; hi32 = w0; mid32 = 0u; lo32 = 0u; tail_or = 0u;
    } else {
        return pack_f64_u2(0, 0, 0ULL);
    }

    int lz = (int)clz(hi32);
    int msb_bit = top_word * 32 + (31 - lz);
    int E = msb_bit + exp2_scale;
    if (E >= 1024) {
        return pack_f64_u2(sign, 1024, 0ULL);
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
        return pack_f64_u2(sign, E, sig53);
    }

    int shift = -1011 - E;
    if (shift > 64) {
        return pack_f64_u2(sign, 0, 0ULL);
    }
    if (shift == 64) {
        bool sticky = ((norm_hi & 0x7FFFFFFFFFFFFFFFULL) != 0ULL) || low_nonzero;
        return sticky ? pack_f64_u2(sign, -1022, 1ULL) : pack_f64_u2(sign, 0, 0ULL);
    }
    uint64_t sig = norm_hi >> shift;
    uint64_t guard = (norm_hi >> (shift - 1)) & 1ULL;
    uint64_t low_mask = (1ULL << (shift - 1)) - 1ULL;
    bool sticky = ((norm_hi & low_mask) != 0ULL) || low_nonzero;
    if (guard != 0ULL && (sticky || ((sig & 1ULL) != 0ULL))) {
        sig++;
    }
    return pack_f64_u2(sign, -1022, sig);
}

inline uint2 u32x5_mul_alpha_to_f64_rne_u2(
    int z_sign, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t m4, int scale,
    constant ozaki_mtl_crt_epilogue_t &ep)
{
    if ((m0 | m1 | m2 | m3 | m4) == 0u || ep.alpha_kind == 0) {
        return uint2(0u, 0u);
    }
    if (ep.alpha_kind == 1) {
        return u32x5_to_f64_rne_u2(z_sign, m0, m1, m2, m3, m4, clamp_f64_scale((int64_t)scale));
    }
    int res_sign = (z_sign ^ ep.alpha_sign) & 1;
    int total_scale = clamp_f64_scale((int64_t)scale + (int64_t)ep.alpha_exp2);
    if (ep.alpha_kind == 2) {
        return u32x5_to_f64_rne_u2(res_sign, m0, m1, m2, m3, m4, total_scale);
    }
    if (ep.alpha_nlimbs <= 0) {
        return uint2(0u, 0u);
    }
    uint32_t al0 = (uint32_t)ep.alpha_limbs[0];
    uint32_t al1 = (ep.alpha_nlimbs > 1) ? (uint32_t)ep.alpha_limbs[1] : 0u;
    uint32_t al2 = (ep.alpha_nlimbs > 2) ? (uint32_t)ep.alpha_limbs[2] : 0u;
    uint32_t al3 = (ep.alpha_nlimbs > 3) ? (uint32_t)ep.alpha_limbs[3] : 0u;
    uint32_t a0 = al0 | (al1 << 16);
    uint32_t a1 = al2 | (al3 << 16);

    uint64_t t0 = (uint64_t)m0 * (uint64_t)a0;
    uint32_t w0 = (uint32_t)t0;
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
    uint32_t w1 = (uint32_t)u1;
    uint64_t u2 = (uint64_t)r2 + (uint64_t)m1 * (uint64_t)a1 + (u1 >> 32);
    uint32_t w2 = (uint32_t)u2;
    uint64_t u3 = (uint64_t)r3 + (uint64_t)m2 * (uint64_t)a1 + (u2 >> 32);
    uint32_t w3 = (uint32_t)u3;
    uint64_t u4 = (uint64_t)r4 + (uint64_t)m3 * (uint64_t)a1 + (u3 >> 32);
    uint32_t w4 = (uint32_t)u4;
    uint64_t u5 = (uint64_t)r5 + (uint64_t)m4 * (uint64_t)a1 + (u4 >> 32);
    uint32_t w5 = (uint32_t)u5;
    uint32_t w6 = (uint32_t)(u5 >> 32);

    return u32x7_to_f64_rne_u2(res_sign, w0, w1, w2, w3, w4, w5, w6, total_scale);
}

inline uint2 u32x6_to_f64_rne_u2(
    int sign,
    uint32_t w0, uint32_t w1, uint32_t w2,
    uint32_t w3, uint32_t w4, uint32_t w5,
    int exp2_scale)
{
    int top_word;
    uint32_t hi32, mid32, lo32, tail_or;
    if (w5 != 0u) {
        top_word = 5; hi32 = w5; mid32 = w4; lo32 = w3; tail_or = w2 | w1 | w0;
    } else if (w4 != 0u) {
        top_word = 4; hi32 = w4; mid32 = w3; lo32 = w2; tail_or = w1 | w0;
    } else if (w3 != 0u) {
        top_word = 3; hi32 = w3; mid32 = w2; lo32 = w1; tail_or = w0;
    } else if (w2 != 0u) {
        top_word = 2; hi32 = w2; mid32 = w1; lo32 = w0; tail_or = 0u;
    } else if (w1 != 0u) {
        top_word = 1; hi32 = w1; mid32 = w0; lo32 = 0u; tail_or = 0u;
    } else if (w0 != 0u) {
        top_word = 0; hi32 = w0; mid32 = 0u; lo32 = 0u; tail_or = 0u;
    } else {
        return pack_f64_u2(0, 0, 0ULL);
    }

    int lz = (int)clz(hi32);
    int msb_bit = top_word * 32 + (31 - lz);
    int E = msb_bit + exp2_scale;
    if (E >= 1024) {
        return pack_f64_u2(sign, 1024, 0ULL);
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
        return pack_f64_u2(sign, E, sig53);
    }

    int shift = -1011 - E;
    if (shift > 64) {
        return pack_f64_u2(sign, 0, 0ULL);
    }
    if (shift == 64) {
        bool sticky = ((norm_hi & 0x7FFFFFFFFFFFFFFFULL) != 0ULL) || low_nonzero;
        return sticky ? pack_f64_u2(sign, -1022, 1ULL) : pack_f64_u2(sign, 0, 0ULL);
    }
    uint64_t sig = norm_hi >> shift;
    uint64_t guard = (norm_hi >> (shift - 1)) & 1ULL;
    uint64_t low_mask = (1ULL << (shift - 1)) - 1ULL;
    bool sticky = ((norm_hi & low_mask) != 0ULL) || low_nonzero;
    if (guard != 0ULL && (sticky || ((sig & 1ULL) != 0ULL))) {
        sig++;
    }
    return pack_f64_u2(sign, -1022, sig);
}

inline uint2 u32x8_to_f64_rne_u2(
    int sign,
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7,
    int exp2_scale)
{
    int top_word;
    uint32_t hi32, mid32, lo32, tail_or;
    if (w7 != 0u) {
        top_word = 7; hi32 = w7; mid32 = w6; lo32 = w5; tail_or = w4 | w3 | w2 | w1 | w0;
    } else if (w6 != 0u) {
        top_word = 6; hi32 = w6; mid32 = w5; lo32 = w4; tail_or = w3 | w2 | w1 | w0;
    } else if (w5 != 0u) {
        top_word = 5; hi32 = w5; mid32 = w4; lo32 = w3; tail_or = w2 | w1 | w0;
    } else if (w4 != 0u) {
        top_word = 4; hi32 = w4; mid32 = w3; lo32 = w2; tail_or = w1 | w0;
    } else if (w3 != 0u) {
        top_word = 3; hi32 = w3; mid32 = w2; lo32 = w1; tail_or = w0;
    } else if (w2 != 0u) {
        top_word = 2; hi32 = w2; mid32 = w1; lo32 = w0; tail_or = 0u;
    } else if (w1 != 0u) {
        top_word = 1; hi32 = w1; mid32 = w0; lo32 = 0u; tail_or = 0u;
    } else if (w0 != 0u) {
        top_word = 0; hi32 = w0; mid32 = 0u; lo32 = 0u; tail_or = 0u;
    } else {
        return pack_f64_u2(0, 0, 0ULL);
    }

    int lz = (int)clz(hi32);
    int msb_bit = top_word * 32 + (31 - lz);
    int E = msb_bit + exp2_scale;
    if (E >= 1024) {
        return pack_f64_u2(sign, 1024, 0ULL);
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
        return pack_f64_u2(sign, E, sig53);
    }

    int shift = -1011 - E;
    if (shift > 64) {
        return pack_f64_u2(sign, 0, 0ULL);
    }
    if (shift == 64) {
        bool sticky = ((norm_hi & 0x7FFFFFFFFFFFFFFFULL) != 0ULL) || low_nonzero;
        return sticky ? pack_f64_u2(sign, -1022, 1ULL) : pack_f64_u2(sign, 0, 0ULL);
    }
    uint64_t sig = norm_hi >> shift;
    uint64_t guard = (norm_hi >> (shift - 1)) & 1ULL;
    uint64_t low_mask = (1ULL << (shift - 1)) - 1ULL;
    bool sticky = ((norm_hi & low_mask) != 0ULL) || low_nonzero;
    if (guard != 0ULL && (sticky || ((sig & 1ULL) != 0ULL))) {
        sig++;
    }
    return pack_f64_u2(sign, -1022, sig);
}

inline uint2 u32x6_mul_alpha_to_f64_rne_u2(
    int z_sign, uint32_t m0, uint32_t m1, uint32_t m2,
    uint32_t m3, uint32_t m4, uint32_t m5, int scale,
    constant ozaki_mtl_crt_epilogue_t &ep)
{
    if ((m0 | m1 | m2 | m3 | m4 | m5) == 0u || ep.alpha_kind == 0) {
        return uint2(0u, 0u);
    }
    if (ep.alpha_kind == 1) {
        return u32x6_to_f64_rne_u2(z_sign, m0, m1, m2, m3, m4, m5, clamp_f64_scale((int64_t)scale));
    }
    int res_sign = (z_sign ^ ep.alpha_sign) & 1;
    int total_scale = clamp_f64_scale((int64_t)scale + (int64_t)ep.alpha_exp2);
    if (ep.alpha_kind == 2) {
        return u32x6_to_f64_rne_u2(res_sign, m0, m1, m2, m3, m4, m5, total_scale);
    }
    if (ep.alpha_nlimbs <= 0) {
        return uint2(0u, 0u);
    }
    uint32_t al0 = (uint32_t)ep.alpha_limbs[0];
    uint32_t al1 = (ep.alpha_nlimbs > 1) ? (uint32_t)ep.alpha_limbs[1] : 0u;
    uint32_t al2 = (ep.alpha_nlimbs > 2) ? (uint32_t)ep.alpha_limbs[2] : 0u;
    uint32_t al3 = (ep.alpha_nlimbs > 3) ? (uint32_t)ep.alpha_limbs[3] : 0u;
    uint32_t a0 = al0 | (al1 << 16);
    uint32_t a1 = al2 | (al3 << 16);

    uint64_t t0 = (uint64_t)m0 * (uint64_t)a0;
    uint32_t w0 = (uint32_t)t0;
    uint64_t t1 = (uint64_t)m1 * (uint64_t)a0 + (t0 >> 32);
    uint32_t r1 = (uint32_t)t1;
    uint64_t t2 = (uint64_t)m2 * (uint64_t)a0 + (t1 >> 32);
    uint32_t r2 = (uint32_t)t2;
    uint64_t t3 = (uint64_t)m3 * (uint64_t)a0 + (t2 >> 32);
    uint32_t r3 = (uint32_t)t3;
    uint64_t t4 = (uint64_t)m4 * (uint64_t)a0 + (t3 >> 32);
    uint32_t r4 = (uint32_t)t4;
    uint64_t t5 = (uint64_t)m5 * (uint64_t)a0 + (t4 >> 32);
    uint32_t r5 = (uint32_t)t5;
    uint32_t r6 = (uint32_t)(t5 >> 32);

    uint64_t u1 = (uint64_t)r1 + (uint64_t)m0 * (uint64_t)a1;
    uint32_t w1 = (uint32_t)u1;
    uint64_t u2 = (uint64_t)r2 + (uint64_t)m1 * (uint64_t)a1 + (u1 >> 32);
    uint32_t w2 = (uint32_t)u2;
    uint64_t u3 = (uint64_t)r3 + (uint64_t)m2 * (uint64_t)a1 + (u2 >> 32);
    uint32_t w3 = (uint32_t)u3;
    uint64_t u4 = (uint64_t)r4 + (uint64_t)m3 * (uint64_t)a1 + (u3 >> 32);
    uint32_t w4 = (uint32_t)u4;
    uint64_t u5 = (uint64_t)r5 + (uint64_t)m4 * (uint64_t)a1 + (u4 >> 32);
    uint32_t w5 = (uint32_t)u5;
    uint64_t u6 = (uint64_t)r6 + (uint64_t)m5 * (uint64_t)a1 + (u5 >> 32);
    uint32_t w6 = (uint32_t)u6;
    uint32_t w7 = (uint32_t)(u6 >> 32);

    return u32x8_to_f64_rne_u2(res_sign, w0, w1, w2, w3, w4, w5, w6, w7, total_scale);
}

/* s=19: log2(M)=147.46 bits, 10 limbs, 5 u32 words */
constant constexpr uint kS19_W[19][10] = {
    {513u, 18862u, 11635u, 65314u, 5594u, 46064u, 48653u, 37665u, 14070u, 0u},
    {18176u, 45115u, 33446u, 22511u, 38566u, 56347u, 59542u, 43160u, 50332u, 6u},
    {11008u, 37954u, 45610u, 63174u, 2290u, 28564u, 17437u, 34048u, 22560u, 5u},
    {54016u, 12096u, 15430u, 16161u, 48533u, 25938u, 10987u, 31087u, 27743u, 4u},
    {40192u, 60707u, 12543u, 19727u, 5153u, 52142u, 5333u, 20673u, 38271u, 4u},
    {62720u, 13957u, 43062u, 26559u, 49569u, 19502u, 8442u, 7459u, 44633u, 7u},
    {24576u, 43836u, 46177u, 31440u, 55051u, 26049u, 44271u, 19549u, 37226u, 10u},
    {6656u, 25888u, 43976u, 30843u, 15757u, 29614u, 18542u, 23052u, 36189u, 3u},
    {28672u, 35792u, 14426u, 12889u, 46492u, 30778u, 1022u, 22922u, 63786u, 6u},
    {15616u, 58127u, 50771u, 37814u, 63167u, 13466u, 61972u, 56311u, 41058u, 8u},
    {31488u, 43833u, 26611u, 57958u, 6316u, 63246u, 50992u, 21346u, 126u, 4u},
    {62976u, 2689u, 18696u, 45904u, 30674u, 40591u, 5330u, 58431u, 34324u, 10u},
    {7424u, 52586u, 22223u, 56804u, 45153u, 38374u, 62558u, 48418u, 7130u, 10u},
    {19456u, 63700u, 31512u, 55051u, 7743u, 2148u, 40305u, 30288u, 1731u, 6u},
    {26368u, 64282u, 53662u, 3459u, 20599u, 58869u, 4657u, 46373u, 53483u, 3u},
    {16640u, 21452u, 43946u, 55202u, 15043u, 21023u, 27558u, 10445u, 5179u, 7u},
    {2048u, 11220u, 40366u, 4099u, 62465u, 45007u, 54590u, 19442u, 24429u, 4u},
    {8448u, 42805u, 17777u, 56213u, 23890u, 31786u, 42476u, 21053u, 54662u, 5u},
    {9216u, 6703u, 17339u, 26585u, 13811u, 56202u, 32864u, 17775u, 27575u, 10u},
};
constant constexpr float kS19_Q[19] = {
    0x1.4p-6f, 0x1.3b3b3cp-1f, 0x1.f1d58p-2f, 0x1.9c0c3ep-2f,
    0x1.ab031cp-2f, 0x1.65c1ep-1f, 0x1.ec3922p-1f, 0x1.4ae64ap-2f,
    0x1.44cafep-1f, 0x1.91cb32p-1f, 0x1.74caeap-2f, 0x1.ea294p-1f,
    0x1.d6d58cp-1f, 0x1.18b0bcp-1f, 0x1.637b5cp-2f, 0x1.49b7ap-1f,
    0x1.975646p-2f, 0x1.0fbb5ap-1f, 0x1.e55d3ap-1f,
};
constant constexpr int kS19_M[10] = {52480, 48230, 5902, 14857, 50534, 38506, 701, 27942, 65053, 10};
constant constexpr uint32_t kS19_M32[5] = {0xbc66cd00u, 0x3a09170eu, 0x966ac566u, 0x6d2602bdu, 0x000afe1du};
constant constexpr uint32_t kS19_H32[5] = {0x5e336680u, 0x1d048b87u, 0xcb3562b3u, 0xb693015eu, 0x00057f0eu};

/* s=20: log2(M)=154.84 bits, 10 limbs, 5 u32 words */
constant constexpr uint kS20_W[20][10] = {
    {4353u, 31692u, 61124u, 65483u, 60109u, 50487u, 35736u, 36164u, 43413u, 824u},
    {23040u, 39521u, 4382u, 57679u, 55189u, 44474u, 60657u, 10675u, 4488u, 1051u},
    {512u, 7357u, 18970u, 34454u, 23632u, 26329u, 53218u, 17298u, 63485u, 565u},
    {34560u, 21570u, 8159u, 11217u, 34379u, 62560u, 38060u, 49416u, 29579u, 1455u},
    {32256u, 16818u, 18896u, 12965u, 62838u, 9165u, 10658u, 24768u, 55067u, 1114u},
    {62720u, 13957u, 43062u, 26559u, 49569u, 19502u, 8442u, 7459u, 44633u, 7u},
    {56576u, 54428u, 57826u, 6355u, 63787u, 51938u, 58014u, 31268u, 48231u, 1252u},
    {11008u, 62274u, 21420u, 48512u, 51326u, 25889u, 12641u, 38827u, 60706u, 937u},
    {17152u, 23619u, 803u, 14707u, 40189u, 44840u, 22771u, 37156u, 48826u, 347u},
    {49152u, 8315u, 42895u, 65226u, 15065u, 14911u, 31227u, 54323u, 37586u, 1580u},
    {11520u, 29751u, 25849u, 35515u, 11108u, 42480u, 5514u, 22400u, 6788u, 1345u},
    {23808u, 16310u, 36404u, 24939u, 51205u, 25039u, 7435u, 11185u, 32877u, 43u},
    {37888u, 58046u, 53398u, 44758u, 45190u, 23172u, 55254u, 8309u, 32613u, 922u},
    {26112u, 42248u, 12436u, 20393u, 23593u, 27292u, 439u, 58270u, 4532u, 1435u},
    {60672u, 17036u, 3255u, 57120u, 9614u, 48091u, 49972u, 4762u, 42773u, 1740u},
    {10752u, 6251u, 24264u, 52900u, 62481u, 10989u, 60946u, 18108u, 2672u, 1557u},
    {35328u, 47934u, 2975u, 22762u, 23836u, 50526u, 20337u, 8816u, 23370u, 1521u},
    {61184u, 4509u, 53194u, 14283u, 64952u, 682u, 46686u, 57633u, 51766u, 71u},
    {26624u, 60394u, 54416u, 29396u, 64382u, 13970u, 26262u, 5608u, 52575u, 933u},
    {6912u, 23094u, 10437u, 39627u, 6376u, 21070u, 29178u, 36619u, 388u, 1484u},
};
constant constexpr float kS20_Q[20] = {
    0x1.ccp-2f, 0x1.252526p-1f, 0x1.3bb31ap-2f, 0x1.95eda4p-1f,
    0x1.36ee62p-1f, 0x1.12358ep-8f, 0x1.5d63fcp-1f, 0x1.0596eap-1f,
    0x1.83f278p-3f, 0x1.b8d33ap-1f, 0x1.7726eep-1f, 0x1.843f18p-6f,
    0x1.014954p-1f, 0x1.903e6p-1f, 0x1.e578b4p-1f, 0x1.b24304p-1f,
    0x1.a84f34p-1f, 0x1.405b88p-5f, 0x1.047076p-1f, 0x1.9de468p-1f,
};
constant constexpr int kS20_M[10] = {47872, 59151, 2716, 56302, 50607, 8102, 51629, 13259, 50482, 1835};
constant constexpr uint32_t kS20_M32[5] = {0xe70fbb00u, 0xdbee0a9cu, 0x1fa6c5afu, 0x33cbc9adu, 0x072bc532u};
constant constexpr uint32_t kS20_H32[5] = {0x7387dd80u, 0xedf7054eu, 0x8fd362d7u, 0x19e5e4d6u, 0x0395e299u};

/* s=21: log2(M)=162.19 bits, 11 limbs, 6 u32 words */
constant constexpr uint kS21_W[21][11] = {
    {54273u, 37938u, 18058u, 28944u, 4328u, 45028u, 5136u, 33296u, 33942u, 19553u, 4u},
    {59136u, 8377u, 44145u, 40756u, 1625u, 28520u, 30407u, 50165u, 5527u, 29691u, 2u},
    {20480u, 9050u, 46139u, 7650u, 5423u, 41821u, 45221u, 18824u, 44019u, 18923u, 0u},
    {41984u, 42416u, 27177u, 12115u, 60954u, 53743u, 6248u, 11163u, 55275u, 14305u, 0u},
    {47872u, 14598u, 36593u, 44907u, 32567u, 57319u, 20041u, 14270u, 11854u, 59127u, 2u},
    {59904u, 49265u, 18279u, 19122u, 22255u, 9972u, 61983u, 9747u, 15434u, 27544u, 0u},
    {20736u, 6741u, 2828u, 9949u, 39015u, 16672u, 61838u, 9326u, 19941u, 52654u, 0u},
    {46080u, 26828u, 5854u, 10176u, 7931u, 38063u, 45665u, 46929u, 65380u, 59501u, 3u},
    {18432u, 14626u, 40896u, 22791u, 17220u, 31027u, 64142u, 20554u, 17941u, 50465u, 1u},
    {2560u, 5707u, 14735u, 17009u, 7025u, 58531u, 20968u, 24462u, 21755u, 49862u, 1u},
    {31232u, 48766u, 42885u, 17443u, 50719u, 20814u, 2728u, 58548u, 27424u, 16402u, 4u},
    {22272u, 42625u, 51714u, 25586u, 922u, 1696u, 36811u, 62408u, 38328u, 12161u, 2u},
    {10240u, 52829u, 62614u, 13859u, 29109u, 44876u, 34737u, 14123u, 950u, 31950u, 3u},
    {7424u, 31562u, 25360u, 55281u, 18833u, 63523u, 49806u, 40142u, 58649u, 33194u, 1u},
    {53504u, 48431u, 34536u, 42892u, 35775u, 5686u, 55358u, 60563u, 55362u, 3395u, 3u},
    {31488u, 29568u, 31093u, 56242u, 26387u, 26732u, 60421u, 20107u, 19674u, 52226u, 2u},
    {9216u, 16402u, 62417u, 56751u, 58037u, 30037u, 35981u, 28942u, 51791u, 20430u, 1u},
    {23296u, 13754u, 18609u, 40585u, 60517u, 21672u, 45986u, 38453u, 30745u, 45785u, 3u},
    {27392u, 16482u, 34077u, 59542u, 46497u, 14221u, 33734u, 6081u, 23507u, 33245u, 2u},
    {14336u, 43940u, 29455u, 40525u, 32951u, 12253u, 62902u, 63901u, 26083u, 14334u, 0u},
    {31488u, 43774u, 45526u, 55152u, 12710u, 2392u, 13557u, 9918u, 4543u, 53789u, 1u},
};
constant constexpr float kS21_Q[21] = {
    0x1.e2p-1f, 0x1.131314p-1f, 0x1.03091cp-4f, 0x1.87a64p-5f,
    0x1.4570f8p-1f, 0x1.7909a4p-4f, 0x1.6860bp-3f, 0x1.b637e6p-1f,
    0x1.8cf81cp-2f, 0x1.8ae7e4p-2f, 0x1.dc9bbap-1f, 0x1.ea294p-2f,
    0x1.87134cp-1f, 0x1.51de36p-2f, 0x1.5637b6p-1f, 0x1.39a22ep-1f,
    0x1.263016p-2f, 0x1.9ebfa4p-1f, 0x1.1927f4p-1f, 0x1.886e6p-5f,
    0x1.9857f4p-2f,
};
constant constexpr int kS21_M[11] = {4352, 7940, 49639, 2192, 57081, 10031, 26939, 64193, 36598, 37086, 4};
constant constexpr uint32_t kS21_M32[6] = {0x1f041100u, 0x0890c1e7u, 0x272fdef9u, 0xfac1693bu, 0x90de8ef6u, 0x00000004u};
constant constexpr uint32_t kS21_H32[6] = {0x8f820880u, 0x844860f3u, 0x9397ef7cu, 0x7d60b49du, 0x486f477bu, 0x00000002u};

/* s=22: log2(M)=169.49 bits, 11 limbs, 6 u32 words */
constant constexpr uint kS22_W[22][11] = {
    {57601u, 63530u, 31388u, 31630u, 12863u, 1612u, 10025u, 16934u, 38256u, 53609u, 282u},
    {8448u, 51500u, 20857u, 50761u, 10280u, 564u, 50269u, 40014u, 5674u, 39389u, 705u},
    {2560u, 18884u, 26036u, 64662u, 47737u, 40505u, 24743u, 49453u, 12552u, 134u, 119u},
    {40960u, 60068u, 56404u, 12608u, 12408u, 296u, 49734u, 61679u, 22989u, 11275u, 274u},
    {47872u, 14598u, 36593u, 44907u, 32567u, 57319u, 20041u, 14270u, 11854u, 59127u, 2u},
    {63232u, 9321u, 31610u, 21808u, 30790u, 32092u, 1335u, 58922u, 19747u, 61600u, 278u},
    {48896u, 20118u, 39231u, 59176u, 18057u, 64942u, 20573u, 15287u, 39652u, 10529u, 649u},
    {6656u, 8933u, 41545u, 23332u, 22737u, 32718u, 10692u, 38874u, 22830u, 19877u, 31u},
    {17152u, 20307u, 28278u, 56176u, 38457u, 62521u, 52962u, 50932u, 10352u, 13909u, 344u},
    {10752u, 63181u, 30322u, 21641u, 64146u, 51870u, 31053u, 47035u, 13274u, 56984u, 147u},
    {16128u, 60250u, 17958u, 11852u, 44528u, 14895u, 8881u, 32537u, 49665u, 30153u, 538u},
    {43008u, 34441u, 1457u, 37044u, 41173u, 63943u, 18383u, 40676u, 57966u, 63491u, 298u},
    {56320u, 56372u, 53584u, 6075u, 31373u, 28925u, 13951u, 54991u, 52127u, 8614u, 533u},
    {20224u, 43411u, 1360u, 29215u, 63252u, 47488u, 10423u, 15976u, 62071u, 45392u, 83u},
    {43264u, 26261u, 11867u, 39247u, 12634u, 36523u, 1171u, 7952u, 64809u, 55748u, 404u},
    {60160u, 1351u, 20115u, 39687u, 62471u, 36189u, 62950u, 809u, 55528u, 11616u, 514u},
    {48128u, 10355u, 8572u, 43842u, 51726u, 8658u, 27161u, 62256u, 12662u, 58540u, 110u},
    {60416u, 54982u, 65063u, 61306u, 18402u, 5064u, 47729u, 61867u, 33421u, 45823u, 592u},
    {12544u, 39937u, 50995u, 21059u, 36059u, 54432u, 29015u, 209u, 21051u, 14986u, 468u},
    {22016u, 11936u, 26889u, 45404u, 33031u, 44405u, 29193u, 46197u, 1460u, 19941u, 283u},
    {29440u, 13542u, 38445u, 56139u, 46690u, 26568u, 34991u, 45415u, 5508u, 47728u, 549u},
    {49920u, 53077u, 22454u, 60191u, 2303u, 32893u, 27895u, 64783u, 6097u, 12236u, 671u},
};
constant constexpr float kS22_Q[22] = {
    0x1.94p-2f, 0x1.f7f7f8p-1f, 0x1.53fbf4p-3f, 0x1.87a64p-2f,
    0x1.0953f4p-8f, 0x1.8e75d4p-2f, 0x1.cfa81ap-1f, 0x1.65babp-5f,
    0x1.ebb35p-2f, 0x1.a67518p-3f, 0x1.809702p-1f, 0x1.ab1232p-2f,
    0x1.7cc8aep-1f, 0x1.de3694p-4f, 0x1.21291ep-1f, 0x1.6f3efep-1f,
    0x1.3cd154p-3f, 0x1.a75462p-1f, 0x1.4e6d8p-1f, 0x1.94b1d2p-2f,
    0x1.88a356p-1f, 0x1.df6378p-1f,
};
constant constexpr int kS22_M[11] = {27904, 1406, 60094, 16582, 48826, 2139, 35143, 51357, 44407, 55421, 716};
constant constexpr uint32_t kS22_M32[6] = {0x057e6d00u, 0x40c6eabeu, 0x085bbebau, 0xc89d8947u, 0xd87dad77u, 0x000002ccu};
constant constexpr uint32_t kS22_H32[6] = {0x02bf3680u, 0x2063755fu, 0x842ddf5du, 0xe44ec4a3u, 0x6c3ed6bbu, 0x00000166u};

/* s=23: log2(M)=176.72 bits, 12 limbs, 6 u32 words */
constant constexpr uint kS23_W[23][12] = {
    {37633u, 14031u, 43434u, 10399u, 26738u, 60181u, 16704u, 46551u, 58003u, 56802u, 41859u, 0u},
    {42496u, 25069u, 17738u, 25678u, 20017u, 62865u, 42735u, 28356u, 5064u, 60740u, 21907u, 1u},
    {50688u, 15230u, 48733u, 7878u, 33405u, 3582u, 63709u, 15424u, 415u, 13856u, 31660u, 0u},
    {61440u, 449u, 59192u, 41252u, 31036u, 46275u, 64058u, 51596u, 60718u, 62140u, 37963u, 1u},
    {27136u, 30069u, 42267u, 30711u, 45368u, 15320u, 13399u, 54915u, 41587u, 13405u, 7888u, 0u},
    {5632u, 26765u, 38213u, 17160u, 27955u, 27265u, 43158u, 8824u, 18367u, 54679u, 42572u, 0u},
    {46336u, 39808u, 28579u, 29193u, 46265u, 29362u, 53824u, 13396u, 6001u, 1u, 10685u, 0u},
    {45312u, 19069u, 28006u, 36189u, 56772u, 19580u, 64910u, 51791u, 62710u, 40399u, 39871u, 1u},
    {1792u, 7375u, 29904u, 7349u, 11095u, 45652u, 55857u, 39589u, 5054u, 16274u, 60559u, 0u},
    {44800u, 36750u, 27203u, 62094u, 8346u, 48636u, 23520u, 35377u, 12664u, 12799u, 21350u, 1u},
    {46080u, 52377u, 56981u, 36391u, 14788u, 37089u, 7953u, 41044u, 35376u, 8682u, 29929u, 0u},
    {2304u, 413u, 19177u, 1617u, 2313u, 14978u, 18421u, 45402u, 41911u, 20963u, 49761u, 0u},
    {3328u, 44847u, 49768u, 39367u, 52836u, 14195u, 51989u, 29469u, 25701u, 865u, 61465u, 0u},
    {15872u, 17821u, 51964u, 27749u, 55205u, 11361u, 24711u, 1167u, 50319u, 7714u, 53847u, 0u},
    {5632u, 27668u, 6425u, 55830u, 61460u, 38662u, 36314u, 59309u, 43680u, 45634u, 1121u, 0u},
    {46592u, 33699u, 26021u, 27878u, 5827u, 19868u, 19272u, 2385u, 28331u, 41131u, 17001u, 0u},
    {22528u, 10647u, 33127u, 6154u, 6122u, 46079u, 31985u, 43351u, 3832u, 18791u, 34933u, 1u},
    {26880u, 37831u, 17479u, 28267u, 41169u, 47311u, 10730u, 27524u, 25972u, 12995u, 58657u, 0u},
    {24576u, 38822u, 15456u, 32325u, 7164u, 24177u, 64233u, 61018u, 33348u, 50887u, 34573u, 1u},
    {54784u, 60886u, 51211u, 5329u, 56872u, 56148u, 5517u, 826u, 49561u, 36027u, 26503u, 1u},
    {62208u, 62492u, 62767u, 16064u, 4995u, 38312u, 11315u, 44u, 53609u, 63814u, 26769u, 1u},
    {31232u, 59269u, 7057u, 53952u, 2074u, 10948u, 50718u, 62577u, 42670u, 20693u, 37230u, 0u},
    {49408u, 52037u, 60790u, 23743u, 37099u, 13634u, 55108u, 65220u, 4687u, 18986u, 26523u, 0u},
};
constant constexpr float kS23_Q[23] = {
    0x1.8cp-2f, 0x1.9d9d9ep-1f, 0x1.2b8288p-2f, 0x1.e98fdp-1f,
    0x1.2a7e72p-4f, 0x1.92beaap-2f, 0x1.94538p-4f, 0x1.f295ccp-1f,
    0x1.1e7308p-1f, 0x1.9afa42p-1f, 0x1.1b2236p-2f, 0x1.d6bfb2p-2f,
    0x1.22bbd2p-1f, 0x1.fd66a8p-2f, 0x1.539094p-7f, 0x1.41ace6p-3f,
    0x1.db39fep-1f, 0x1.1573d8p-1f, 0x1.d986a8p-1f, 0x1.b35a72p-1f,
    0x1.b49d0ep-1f, 0x1.60342ep-2f, 0x1.f5d3ecp-3f,
};
constant constexpr int kS23_M[12] = {19200, 15762, 30229, 13652, 32732, 60957, 63717, 21739, 20903, 45601, 42707, 1};
constant constexpr uint32_t kS23_M32[6] = {0x3d924b00u, 0x35547615u, 0xee1d7fdcu, 0x54ebf8e5u, 0xb22151a7u, 0x0001a6d3u};
constant constexpr uint32_t kS23_H32[6] = {0x9ec92580u, 0x1aaa3b0au, 0xf70ebfeeu, 0xaa75fc72u, 0xd910a8d3u, 0x0000d369u};

/* s=24: log2(M)=183.94 bits, 12 limbs, 6 u32 words */
constant constexpr uint kS24_W[24][12] = {
    {25089u, 22333u, 43198u, 56809u, 59040u, 660u, 58606u, 1490u, 2067u, 59796u, 7235u, 22u},
    {40192u, 24302u, 40531u, 6447u, 48025u, 43748u, 63076u, 36188u, 32695u, 30867u, 399u, 221u},
    {54784u, 50924u, 57944u, 7836u, 31687u, 45958u, 41977u, 10367u, 20735u, 40031u, 50013u, 79u},
    {14592u, 12921u, 7709u, 60316u, 61692u, 38287u, 22328u, 23535u, 48831u, 106u, 1814u, 99u},
    {12800u, 40895u, 15464u, 52480u, 42218u, 5628u, 50017u, 1952u, 46073u, 28625u, 30613u, 145u},
    {25600u, 33421u, 62657u, 739u, 26452u, 31576u, 32335u, 4399u, 44339u, 3854u, 1288u, 70u},
    {63744u, 58094u, 32241u, 18204u, 43545u, 9076u, 46723u, 27234u, 21790u, 57829u, 45205u, 125u},
    {28416u, 41525u, 45957u, 63389u, 52405u, 50827u, 39713u, 17092u, 57013u, 33200u, 7330u, 203u},
    {18688u, 22370u, 17390u, 1771u, 6299u, 21957u, 8844u, 3626u, 53589u, 32002u, 16222u, 222u},
    {17152u, 64984u, 5949u, 29274u, 6199u, 36070u, 45508u, 29055u, 21680u, 61902u, 27907u, 100u},
    {36352u, 36652u, 55566u, 52707u, 11996u, 7646u, 62752u, 32825u, 27436u, 26641u, 18793u, 129u},
    {31744u, 7106u, 6899u, 15165u, 30750u, 50803u, 60578u, 54498u, 15310u, 33699u, 40048u, 200u},
    {45312u, 43238u, 37726u, 6505u, 48971u, 44005u, 52245u, 18090u, 55037u, 10607u, 20840u, 179u},
    {48384u, 16175u, 11108u, 30455u, 21399u, 9657u, 37523u, 41802u, 1155u, 19433u, 47186u, 48u},
    {56832u, 38493u, 45158u, 12062u, 58311u, 28970u, 7396u, 6347u, 48166u, 60854u, 23846u, 145u},
    {60160u, 3894u, 64047u, 57804u, 34049u, 28222u, 50521u, 10849u, 61614u, 65330u, 1390u, 210u},
    {47104u, 56288u, 17422u, 49817u, 4976u, 30639u, 39343u, 18134u, 17379u, 36241u, 25323u, 54u},
    {60928u, 17973u, 30589u, 36362u, 4428u, 63386u, 5532u, 15829u, 52482u, 28469u, 15083u, 184u},
    {63744u, 61240u, 4593u, 29557u, 38393u, 23909u, 51592u, 12797u, 14688u, 45664u, 35996u, 72u},
    {31232u, 59278u, 39169u, 38003u, 53006u, 20422u, 5774u, 54983u, 13360u, 45770u, 51414u, 179u},
    {25856u, 16047u, 6915u, 54275u, 4207u, 3121u, 36854u, 19571u, 54730u, 18467u, 48835u, 37u},
    {15616u, 10374u, 35400u, 45668u, 31084u, 54493u, 56428u, 51514u, 9296u, 24704u, 65090u, 173u},
    {10496u, 17222u, 49692u, 1849u, 35095u, 19382u, 18832u, 37475u, 61162u, 16755u, 58858u, 92u},
    {48640u, 22455u, 17951u, 27200u, 61169u, 31246u, 40339u, 30836u, 59838u, 58336u, 32994u, 201u},
};
constant constexpr float kS24_Q[24] = {
    0x1.7p-4f, 0x1.cbcbccp-1f, 0x1.4be3acp-2f, 0x1.9c0c3ep-2f,
    0x1.2ea3c2p-1f, 0x1.2358e8p-2f, 0x1.057e5ap-1f, 0x1.a69154p-1f,
    0x1.ce60fcp-1f, 0x1.a1dd9p-2f, 0x1.0cfa1ap-1f, 0x1.a15d6cp-1f,
    0x1.7510bap-1f, 0x1.95710ep-3f, 0x1.2e6cc4p-1f, 0x1.b4f142p-1f,
    0x1.c498cp-3f, 0x1.7f48fp-1f, 0x1.2ddf72p-2f, 0x1.760932p-1f,
    0x1.3a1c46p-3f, 0x1.69fcbep-1f, 0x1.828b06p-2f, 0x1.a338b2p-1f,
};
constant constexpr int kS24_M[12] = {42752, 54821, 47708, 2600, 27435, 38699, 56787, 27991, 34404, 44388, 6454, 246};
constant constexpr uint32_t kS24_M32[6] = {0xd625a700u, 0x0a28ba5cu, 0x972b6b2bu, 0x6d57ddd3u, 0xad648664u, 0x00f61936u};
constant constexpr uint32_t kS24_H32[6] = {0x6b12d380u, 0x85145d2eu, 0xcb95b595u, 0x36abeee9u, 0x56b24332u, 0x007b0c9bu};

#define OZAKI_DEFINE_CONST_REDUCE_S_10(S)                                                \
inline void crt_limb16_const_reduce_s##S(                                                \
    uint p0, uint p1, uint p2, uint p3, uint p4,                                         \
    uint p5, uint p6, uint p7, uint p8, uint p9, float approx,                           \
    thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2,                       \
    thread uint32_t &m3, thread uint32_t &m4, thread int &sign)                          \
{                                                                                        \
    int q = int(floor(approx + 0.5f));                                                   \
    int d0 = int(p0) - q * kS##S##_M[0]; uint32_t a0 = uint32_t(d0) & 0xFFFFu; int c = d0 >> 16; \
    int d1 = int(p1) + c - q * kS##S##_M[1]; uint32_t a1 = uint32_t(d1) & 0xFFFFu; c = d1 >> 16; \
    int d2 = int(p2) + c - q * kS##S##_M[2]; uint32_t a2 = uint32_t(d2) & 0xFFFFu; c = d2 >> 16; \
    int d3 = int(p3) + c - q * kS##S##_M[3]; uint32_t a3 = uint32_t(d3) & 0xFFFFu; c = d3 >> 16; \
    int d4 = int(p4) + c - q * kS##S##_M[4]; uint32_t a4 = uint32_t(d4) & 0xFFFFu; c = d4 >> 16; \
    int d5 = int(p5) + c - q * kS##S##_M[5]; uint32_t a5 = uint32_t(d5) & 0xFFFFu; c = d5 >> 16; \
    int d6 = int(p6) + c - q * kS##S##_M[6]; uint32_t a6 = uint32_t(d6) & 0xFFFFu; c = d6 >> 16; \
    int d7 = int(p7) + c - q * kS##S##_M[7]; uint32_t a7 = uint32_t(d7) & 0xFFFFu; c = d7 >> 16; \
    int d8 = int(p8) + c - q * kS##S##_M[8]; uint32_t a8 = uint32_t(d8) & 0xFFFFu; c = d8 >> 16; \
    int d9 = int(p9) + c - q * kS##S##_M[9]; uint32_t a9 = uint32_t(d9) & 0xFFFFu; c = d9 >> 16; \
    m0 = a0 | (a1 << 16);                                                                \
    m1 = a2 | (a3 << 16);                                                                \
    m2 = a4 | (a5 << 16);                                                                \
    m3 = a6 | (a7 << 16);                                                                \
    m4 = a8 | (a9 << 16);                                                                \
    sign = c < 0;                                                                        \
    if (sign) {                                                                          \
        uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0;                         \
        uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1;                   \
        uint64_t n2 = (uint64_t)(~m2) + (n1 >> 32); m2 = (uint32_t)n2;                   \
        uint64_t n3 = (uint64_t)(~m3) + (n2 >> 32); m3 = (uint32_t)n3;                   \
        m4 = (~m4) + (uint32_t)(n3 >> 32);                                               \
    }                                                                                    \
    bool gt_half = (m4 != kS##S##_H32[4]) ? (m4 > kS##S##_H32[4])                        \
                 : ((m3 != kS##S##_H32[3]) ? (m3 > kS##S##_H32[3])                       \
                 : ((m2 != kS##S##_H32[2]) ? (m2 > kS##S##_H32[2])                       \
                 : ((m1 != kS##S##_H32[1]) ? (m1 > kS##S##_H32[1]) : (m0 > kS##S##_H32[0])))); \
    if (gt_half) {                                                                       \
        uint64_t s0 = (uint64_t)kS##S##_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0;        \
        uint64_t s1 = (uint64_t)kS##S##_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1; \
        uint64_t s2 = (uint64_t)kS##S##_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2; \
        uint64_t s3 = (uint64_t)kS##S##_M32[3] - (uint64_t)m3 - (s2 >> 63); m3 = (uint32_t)s3; \
        uint64_t s4 = (uint64_t)kS##S##_M32[4] - (uint64_t)m4 - (s3 >> 63); m4 = (uint32_t)s4; \
        sign ^= 1;                                                                       \
    }                                                                                    \
}                                                                                        \
inline uint2 crt_limb16_const_finish_s##S(                                               \
    uint p0, uint p1, uint p2, uint p3, uint p4,                                         \
    uint p5, uint p6, uint p7, uint p8, uint p9, float approx, int scale)                \
{                                                                                        \
    uint32_t m0, m1, m2, m3, m4; int sign;                                               \
    crt_limb16_const_reduce_s##S(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, approx, m0, m1, m2, m3, m4, sign); \
    return u32x5_to_f64_rne_u2(sign, m0, m1, m2, m3, m4, scale);                         \
}                                                                                        \
inline uint2 crt_limb16_const_finish_ep_s##S(                                            \
    uint p0, uint p1, uint p2, uint p3, uint p4,                                         \
    uint p5, uint p6, uint p7, uint p8, uint p9, float approx, int scale,                \
    constant ozaki_mtl_crt_epilogue_t &ep)                                               \
{                                                                                        \
    uint32_t m0, m1, m2, m3, m4; int sign;                                               \
    crt_limb16_const_reduce_s##S(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, approx, m0, m1, m2, m3, m4, sign); \
    return u32x5_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, m3, m4, scale, ep);           \
}

#define OZAKI_DEFINE_CONST_REDUCE_S_11(S)                                                \
inline void crt_limb16_const_reduce_s##S(                                                \
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5,                                \
    uint p6, uint p7, uint p8, uint p9, uint p10, float approx,                          \
    thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2,                       \
    thread uint32_t &m3, thread uint32_t &m4, thread uint32_t &m5, thread int &sign)     \
{                                                                                        \
    int q = int(floor(approx + 0.5f));                                                   \
    int d0  = int(p0)  - q * kS##S##_M[0];  uint32_t a0  = uint32_t(d0)  & 0xFFFFu; int c = d0  >> 16; \
    int d1  = int(p1)  + c - q * kS##S##_M[1];  uint32_t a1  = uint32_t(d1)  & 0xFFFFu; c = d1  >> 16; \
    int d2  = int(p2)  + c - q * kS##S##_M[2];  uint32_t a2  = uint32_t(d2)  & 0xFFFFu; c = d2  >> 16; \
    int d3  = int(p3)  + c - q * kS##S##_M[3];  uint32_t a3  = uint32_t(d3)  & 0xFFFFu; c = d3  >> 16; \
    int d4  = int(p4)  + c - q * kS##S##_M[4];  uint32_t a4  = uint32_t(d4)  & 0xFFFFu; c = d4  >> 16; \
    int d5  = int(p5)  + c - q * kS##S##_M[5];  uint32_t a5  = uint32_t(d5)  & 0xFFFFu; c = d5  >> 16; \
    int d6  = int(p6)  + c - q * kS##S##_M[6];  uint32_t a6  = uint32_t(d6)  & 0xFFFFu; c = d6  >> 16; \
    int d7  = int(p7)  + c - q * kS##S##_M[7];  uint32_t a7  = uint32_t(d7)  & 0xFFFFu; c = d7  >> 16; \
    int d8  = int(p8)  + c - q * kS##S##_M[8];  uint32_t a8  = uint32_t(d8)  & 0xFFFFu; c = d8  >> 16; \
    int d9  = int(p9)  + c - q * kS##S##_M[9];  uint32_t a9  = uint32_t(d9)  & 0xFFFFu; c = d9  >> 16; \
    int d10 = int(p10) + c - q * kS##S##_M[10]; uint32_t a10 = uint32_t(d10) & 0xFFFFu; c = d10 >> 16; \
    m0 = a0 | (a1 << 16);                                                                \
    m1 = a2 | (a3 << 16);                                                                \
    m2 = a4 | (a5 << 16);                                                                \
    m3 = a6 | (a7 << 16);                                                                \
    m4 = a8 | (a9 << 16);                                                                \
    m5 = a10;                                                                            \
    sign = c < 0;                                                                        \
    if (sign) {                                                                          \
        uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0;                         \
        uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1;                   \
        uint64_t n2 = (uint64_t)(~m2) + (n1 >> 32); m2 = (uint32_t)n2;                   \
        uint64_t n3 = (uint64_t)(~m3) + (n2 >> 32); m3 = (uint32_t)n3;                   \
        uint64_t n4 = (uint64_t)(~m4) + (n3 >> 32); m4 = (uint32_t)n4;                   \
        m5 = ((~m5) + (uint32_t)(n4 >> 32)) & 0xFFFFu;                                   \
    }                                                                                    \
    bool gt_half = (m5 != kS##S##_H32[5]) ? (m5 > kS##S##_H32[5])                        \
                 : ((m4 != kS##S##_H32[4]) ? (m4 > kS##S##_H32[4])                       \
                 : ((m3 != kS##S##_H32[3]) ? (m3 > kS##S##_H32[3])                       \
                 : ((m2 != kS##S##_H32[2]) ? (m2 > kS##S##_H32[2])                       \
                 : ((m1 != kS##S##_H32[1]) ? (m1 > kS##S##_H32[1]) : (m0 > kS##S##_H32[0]))))); \
    if (gt_half) {                                                                       \
        uint64_t s0 = (uint64_t)kS##S##_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0;        \
        uint64_t s1 = (uint64_t)kS##S##_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1; \
        uint64_t s2 = (uint64_t)kS##S##_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2; \
        uint64_t s3 = (uint64_t)kS##S##_M32[3] - (uint64_t)m3 - (s2 >> 63); m3 = (uint32_t)s3; \
        uint64_t s4 = (uint64_t)kS##S##_M32[4] - (uint64_t)m4 - (s3 >> 63); m4 = (uint32_t)s4; \
        uint64_t s5 = (uint64_t)kS##S##_M32[5] - (uint64_t)m5 - (s4 >> 63); m5 = (uint32_t)s5; \
        sign ^= 1;                                                                       \
    }                                                                                    \
}                                                                                        \
inline uint2 crt_limb16_const_finish_s##S(                                               \
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5,                                \
    uint p6, uint p7, uint p8, uint p9, uint p10, float approx, int scale)               \
{                                                                                        \
    uint32_t m0, m1, m2, m3, m4, m5; int sign;                                           \
    crt_limb16_const_reduce_s##S(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, approx, m0, m1, m2, m3, m4, m5, sign); \
    return u32x6_to_f64_rne_u2(sign, m0, m1, m2, m3, m4, m5, scale);                     \
}                                                                                        \
inline uint2 crt_limb16_const_finish_ep_s##S(                                            \
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5,                                \
    uint p6, uint p7, uint p8, uint p9, uint p10, float approx, int scale,               \
    constant ozaki_mtl_crt_epilogue_t &ep)                                               \
{                                                                                        \
    uint32_t m0, m1, m2, m3, m4, m5; int sign;                                           \
    crt_limb16_const_reduce_s##S(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, approx, m0, m1, m2, m3, m4, m5, sign); \
    return u32x6_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, m3, m4, m5, scale, ep);       \
}

#define OZAKI_DEFINE_CONST_REDUCE_S_12(S)                                                \
inline void crt_limb16_const_reduce_s##S(                                                \
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5,                                \
    uint p6, uint p7, uint p8, uint p9, uint p10, uint p11, float approx,                \
    thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2,                       \
    thread uint32_t &m3, thread uint32_t &m4, thread uint32_t &m5, thread int &sign)     \
{                                                                                        \
    int q = int(floor(approx + 0.5f));                                                   \
    int d0  = int(p0)  - q * kS##S##_M[0];  uint32_t a0  = uint32_t(d0)  & 0xFFFFu; int c = d0  >> 16; \
    int d1  = int(p1)  + c - q * kS##S##_M[1];  uint32_t a1  = uint32_t(d1)  & 0xFFFFu; c = d1  >> 16; \
    int d2  = int(p2)  + c - q * kS##S##_M[2];  uint32_t a2  = uint32_t(d2)  & 0xFFFFu; c = d2  >> 16; \
    int d3  = int(p3)  + c - q * kS##S##_M[3];  uint32_t a3  = uint32_t(d3)  & 0xFFFFu; c = d3  >> 16; \
    int d4  = int(p4)  + c - q * kS##S##_M[4];  uint32_t a4  = uint32_t(d4)  & 0xFFFFu; c = d4  >> 16; \
    int d5  = int(p5)  + c - q * kS##S##_M[5];  uint32_t a5  = uint32_t(d5)  & 0xFFFFu; c = d5  >> 16; \
    int d6  = int(p6)  + c - q * kS##S##_M[6];  uint32_t a6  = uint32_t(d6)  & 0xFFFFu; c = d6  >> 16; \
    int d7  = int(p7)  + c - q * kS##S##_M[7];  uint32_t a7  = uint32_t(d7)  & 0xFFFFu; c = d7  >> 16; \
    int d8  = int(p8)  + c - q * kS##S##_M[8];  uint32_t a8  = uint32_t(d8)  & 0xFFFFu; c = d8  >> 16; \
    int d9  = int(p9)  + c - q * kS##S##_M[9];  uint32_t a9  = uint32_t(d9)  & 0xFFFFu; c = d9  >> 16; \
    int d10 = int(p10) + c - q * kS##S##_M[10]; uint32_t a10 = uint32_t(d10) & 0xFFFFu; c = d10 >> 16; \
    int d11 = int(p11) + c - q * kS##S##_M[11]; uint32_t a11 = uint32_t(d11) & 0xFFFFu; c = d11 >> 16; \
    m0 = a0  | (a1  << 16);                                                              \
    m1 = a2  | (a3  << 16);                                                              \
    m2 = a4  | (a5  << 16);                                                              \
    m3 = a6  | (a7  << 16);                                                              \
    m4 = a8  | (a9  << 16);                                                              \
    m5 = a10 | (a11 << 16);                                                              \
    sign = c < 0;                                                                        \
    if (sign) {                                                                          \
        uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0;                         \
        uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1;                   \
        uint64_t n2 = (uint64_t)(~m2) + (n1 >> 32); m2 = (uint32_t)n2;                   \
        uint64_t n3 = (uint64_t)(~m3) + (n2 >> 32); m3 = (uint32_t)n3;                   \
        uint64_t n4 = (uint64_t)(~m4) + (n3 >> 32); m4 = (uint32_t)n4;                   \
        m5 = (~m5) + (uint32_t)(n4 >> 32);                                               \
    }                                                                                    \
    bool gt_half = (m5 != kS##S##_H32[5]) ? (m5 > kS##S##_H32[5])                        \
                 : ((m4 != kS##S##_H32[4]) ? (m4 > kS##S##_H32[4])                       \
                 : ((m3 != kS##S##_H32[3]) ? (m3 > kS##S##_H32[3])                       \
                 : ((m2 != kS##S##_H32[2]) ? (m2 > kS##S##_H32[2])                       \
                 : ((m1 != kS##S##_H32[1]) ? (m1 > kS##S##_H32[1]) : (m0 > kS##S##_H32[0]))))); \
    if (gt_half) {                                                                       \
        uint64_t s0 = (uint64_t)kS##S##_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0;        \
        uint64_t s1 = (uint64_t)kS##S##_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1; \
        uint64_t s2 = (uint64_t)kS##S##_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2; \
        uint64_t s3 = (uint64_t)kS##S##_M32[3] - (uint64_t)m3 - (s2 >> 63); m3 = (uint32_t)s3; \
        uint64_t s4 = (uint64_t)kS##S##_M32[4] - (uint64_t)m4 - (s3 >> 63); m4 = (uint32_t)s4; \
        uint64_t s5 = (uint64_t)kS##S##_M32[5] - (uint64_t)m5 - (s4 >> 63); m5 = (uint32_t)s5; \
        sign ^= 1;                                                                       \
    }                                                                                    \
}                                                                                        \
inline uint2 crt_limb16_const_finish_s##S(                                               \
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5,                                \
    uint p6, uint p7, uint p8, uint p9, uint p10, uint p11, float approx, int scale)     \
{                                                                                        \
    uint32_t m0, m1, m2, m3, m4, m5; int sign;                                           \
    crt_limb16_const_reduce_s##S(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, approx, m0, m1, m2, m3, m4, m5, sign); \
    return u32x6_to_f64_rne_u2(sign, m0, m1, m2, m3, m4, m5, scale);                     \
}                                                                                        \
inline uint2 crt_limb16_const_finish_ep_s##S(                                            \
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5,                                \
    uint p6, uint p7, uint p8, uint p9, uint p10, uint p11, float approx, int scale,     \
    constant ozaki_mtl_crt_epilogue_t &ep)                                               \
{                                                                                        \
    uint32_t m0, m1, m2, m3, m4, m5; int sign;                                           \
    crt_limb16_const_reduce_s##S(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, approx, m0, m1, m2, m3, m4, m5, sign); \
    return u32x6_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, m3, m4, m5, scale, ep);       \
}

OZAKI_DEFINE_CONST_REDUCE_S_10(19)
OZAKI_DEFINE_CONST_REDUCE_S_10(20)
OZAKI_DEFINE_CONST_REDUCE_S_11(21)
OZAKI_DEFINE_CONST_REDUCE_S_11(22)
OZAKI_DEFINE_CONST_REDUCE_S_12(23)
OZAKI_DEFINE_CONST_REDUCE_S_12(24)
#undef OZAKI_DEFINE_CONST_REDUCE_S_10
#undef OZAKI_DEFINE_CONST_REDUCE_S_11
#undef OZAKI_DEFINE_CONST_REDUCE_S_12

/* Dedicated per-s fast-path const_vec4 kernels (alpha=1, beta=0, RowMajor contiguous C). */
#define OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(S)                                          \
kernel void crt_limb16_const_vec4_s##S##_u2(                                             \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    int col4 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_limb16_const_vec4_s##S##_body(                                                   \
        reinterpret_cast<device const uchar4 *>(C_rem),                                  \
        mu_A, reinterpret_cast<device const int4 *>(nu_B),                               \
        reinterpret_cast<device uint4 *>(C_out), p.M, row, col4, n4);                    \
}                                                                                        \
kernel void crt_limb16_const_vec4_s##S##_guarded_u2(                                     \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    device const uint32_t *status_flag [[buffer(5)]],                                    \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    int col4 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_limb16_const_vec4_s##S##_body(                                                   \
        reinterpret_cast<device const uchar4 *>(C_rem),                                  \
        mu_A, reinterpret_cast<device const int4 *>(nu_B),                               \
        reinterpret_cast<device uint4 *>(C_out), p.M, row, col4, n4);                    \
}

#define OZAKI_DEFINE_CONST_VEC4_BODY_S_10(S)                                             \
inline void crt_limb16_const_vec4_s##S##_body(                                           \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint4 *C_out4, int M, int row, int col4, int n4)                              \
{                                                                                        \
    size_t ps4 = (size_t)M * (size_t)n4;                                                 \
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                               \
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u), p4 = uint4(0u);\
    uint4 p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u), p8 = uint4(0u), p9 = uint4(0u);\
    float4 approx = float4(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                        \
        p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7];                        \
        p8 += res * kS##S##_W[t][8]; p9 += res * kS##S##_W[t][9];                        \
        approx = fma(float4(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int4 nu4 = nu_B4[col4];                                                              \
    int sc0 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.x));                          \
    int sc1 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.y));                          \
    int sc2 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.z));                          \
    int sc3 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.w));                          \
    uint2 r0 = crt_limb16_const_finish_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, p9.x, approx.x, sc0); \
    uint2 r1 = crt_limb16_const_finish_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, p9.y, approx.y, sc1); \
    uint2 r2 = crt_limb16_const_finish_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, p9.z, approx.z, sc2); \
    uint2 r3 = crt_limb16_const_finish_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, p9.w, approx.w, sc3); \
    C_out4[idx4 * 2u]      = uint4(r0.x, r0.y, r1.x, r1.y);                              \
    C_out4[idx4 * 2u + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);                              \
}

#define OZAKI_DEFINE_CONST_VEC4_BODY_S_11(S)                                             \
inline void crt_limb16_const_vec4_s##S##_body(                                           \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint4 *C_out4, int M, int row, int col4, int n4)                              \
{                                                                                        \
    size_t ps4 = (size_t)M * (size_t)n4;                                                 \
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                               \
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);                \
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u);                \
    uint4 p8 = uint4(0u), p9 = uint4(0u), p10 = uint4(0u);                               \
    float4 approx = float4(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                        \
        p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7];                        \
        p8 += res * kS##S##_W[t][8]; p9 += res * kS##S##_W[t][9];                        \
        p10 += res * kS##S##_W[t][10];                                                   \
        approx = fma(float4(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int4 nu4 = nu_B4[col4];                                                              \
    int sc0 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.x));                          \
    int sc1 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.y));                          \
    int sc2 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.z));                          \
    int sc3 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.w));                          \
    uint2 r0 = crt_limb16_const_finish_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, p9.x, p10.x, approx.x, sc0); \
    uint2 r1 = crt_limb16_const_finish_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, p9.y, p10.y, approx.y, sc1); \
    uint2 r2 = crt_limb16_const_finish_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, p9.z, p10.z, approx.z, sc2); \
    uint2 r3 = crt_limb16_const_finish_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, p9.w, p10.w, approx.w, sc3); \
    C_out4[idx4 * 2u]      = uint4(r0.x, r0.y, r1.x, r1.y);                              \
    C_out4[idx4 * 2u + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);                              \
}

#define OZAKI_DEFINE_CONST_VEC4_BODY_S_12(S)                                             \
inline void crt_limb16_const_vec4_s##S##_body(                                           \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint4 *C_out4, int M, int row, int col4, int n4)                              \
{                                                                                        \
    size_t ps4 = (size_t)M * (size_t)n4;                                                 \
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                               \
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);                \
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u);                \
    uint4 p8 = uint4(0u), p9 = uint4(0u), p10 = uint4(0u), p11 = uint4(0u);              \
    float4 approx = float4(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                        \
        p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7];                        \
        p8 += res * kS##S##_W[t][8]; p9 += res * kS##S##_W[t][9];                        \
        p10 += res * kS##S##_W[t][10]; p11 += res * kS##S##_W[t][11];                    \
        approx = fma(float4(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int4 nu4 = nu_B4[col4];                                                              \
    int sc0 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.x));                          \
    int sc1 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.y));                          \
    int sc2 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.z));                          \
    int sc3 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.w));                          \
    uint2 r0 = crt_limb16_const_finish_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, p9.x, p10.x, p11.x, approx.x, sc0); \
    uint2 r1 = crt_limb16_const_finish_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, p9.y, p10.y, p11.y, approx.y, sc1); \
    uint2 r2 = crt_limb16_const_finish_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, p9.z, p10.z, p11.z, approx.z, sc2); \
    uint2 r3 = crt_limb16_const_finish_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, p9.w, p10.w, p11.w, approx.w, sc3); \
    C_out4[idx4 * 2u]      = uint4(r0.x, r0.y, r1.x, r1.y);                              \
    C_out4[idx4 * 2u + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);                              \
}

OZAKI_DEFINE_CONST_VEC4_BODY_S_10(19)
OZAKI_DEFINE_CONST_VEC4_BODY_S_10(20)
OZAKI_DEFINE_CONST_VEC4_BODY_S_11(21)
OZAKI_DEFINE_CONST_VEC4_BODY_S_11(22)
OZAKI_DEFINE_CONST_VEC4_BODY_S_12(23)
OZAKI_DEFINE_CONST_VEC4_BODY_S_12(24)
#undef OZAKI_DEFINE_CONST_VEC4_BODY_S_10
#undef OZAKI_DEFINE_CONST_VEC4_BODY_S_11
#undef OZAKI_DEFINE_CONST_VEC4_BODY_S_12

OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(19)
OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(20)
OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(21)
OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(22)
OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(23)
OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(24)
#undef OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS

/* Dedicated per-s low-register-pressure vec2 fast-path CRT kernels for s = 19..24
 * (20..24 uint32 accumulators vs 40..48 in vec4; default for s = 19..24 fast path;
 * disable via OZAKI_CRT_HIGH_S_VEC2=0 for vec4 diagnostics, or auto-selected when N % 4 == 2). */
#define OZAKI_DEFINE_CONST_VEC2_BODY_S_10(S)                                             \
inline void crt_limb16_const_vec2_s##S##_body(                                           \
    device const uchar2 *C_rem2, device const int32_t *mu_A, device const int2 *nu_B2,   \
    device uint4 *C_out4, int M, int row, int col2, int n2)                              \
{                                                                                        \
    size_t ps2 = (size_t)M * (size_t)n2;                                                 \
    size_t idx2 = (size_t)row * (size_t)n2 + (size_t)col2;                               \
    uint2 p0 = uint2(0u), p1 = uint2(0u), p2 = uint2(0u), p3 = uint2(0u), p4 = uint2(0u);\
    uint2 p5 = uint2(0u), p6 = uint2(0u), p7 = uint2(0u), p8 = uint2(0u), p9 = uint2(0u);\
    float2 approx = float2(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint2 res = uint2(C_rem2[(size_t)t * ps2 + idx2]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                        \
        p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7];                        \
        p8 += res * kS##S##_W[t][8]; p9 += res * kS##S##_W[t][9];                        \
        approx = fma(float2(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int2 nu2 = nu_B2[col2];                                                              \
    int sc0 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.x));                          \
    int sc1 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.y));                          \
    uint2 r0 = crt_limb16_const_finish_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, p9.x, approx.x, sc0); \
    uint2 r1 = crt_limb16_const_finish_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, p9.y, approx.y, sc1); \
    C_out4[idx2] = uint4(r0.x, r0.y, r1.x, r1.y);                                        \
}

#define OZAKI_DEFINE_CONST_VEC2_BODY_S_11(S)                                             \
inline void crt_limb16_const_vec2_s##S##_body(                                           \
    device const uchar2 *C_rem2, device const int32_t *mu_A, device const int2 *nu_B2,   \
    device uint4 *C_out4, int M, int row, int col2, int n2)                              \
{                                                                                        \
    size_t ps2 = (size_t)M * (size_t)n2;                                                 \
    size_t idx2 = (size_t)row * (size_t)n2 + (size_t)col2;                               \
    uint2 p0 = uint2(0u), p1 = uint2(0u), p2 = uint2(0u), p3 = uint2(0u);                \
    uint2 p4 = uint2(0u), p5 = uint2(0u), p6 = uint2(0u), p7 = uint2(0u);                \
    uint2 p8 = uint2(0u), p9 = uint2(0u), p10 = uint2(0u);                               \
    float2 approx = float2(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint2 res = uint2(C_rem2[(size_t)t * ps2 + idx2]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                        \
        p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7];                        \
        p8 += res * kS##S##_W[t][8]; p9 += res * kS##S##_W[t][9];                        \
        p10 += res * kS##S##_W[t][10];                                                   \
        approx = fma(float2(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int2 nu2 = nu_B2[col2];                                                              \
    int sc0 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.x));                          \
    int sc1 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.y));                          \
    uint2 r0 = crt_limb16_const_finish_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, p9.x, p10.x, approx.x, sc0); \
    uint2 r1 = crt_limb16_const_finish_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, p9.y, p10.y, approx.y, sc1); \
    C_out4[idx2] = uint4(r0.x, r0.y, r1.x, r1.y);                                        \
}

#define OZAKI_DEFINE_CONST_VEC2_BODY_S_12(S)                                             \
inline void crt_limb16_const_vec2_s##S##_body(                                           \
    device const uchar2 *C_rem2, device const int32_t *mu_A, device const int2 *nu_B2,   \
    device uint4 *C_out4, int M, int row, int col2, int n2)                              \
{                                                                                        \
    size_t ps2 = (size_t)M * (size_t)n2;                                                 \
    size_t idx2 = (size_t)row * (size_t)n2 + (size_t)col2;                               \
    uint2 p0 = uint2(0u), p1 = uint2(0u), p2 = uint2(0u), p3 = uint2(0u);                \
    uint2 p4 = uint2(0u), p5 = uint2(0u), p6 = uint2(0u), p7 = uint2(0u);                \
    uint2 p8 = uint2(0u), p9 = uint2(0u), p10 = uint2(0u), p11 = uint2(0u);              \
    float2 approx = float2(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint2 res = uint2(C_rem2[(size_t)t * ps2 + idx2]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                        \
        p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7];                        \
        p8 += res * kS##S##_W[t][8]; p9 += res * kS##S##_W[t][9];                        \
        p10 += res * kS##S##_W[t][10]; p11 += res * kS##S##_W[t][11];                    \
        approx = fma(float2(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int2 nu2 = nu_B2[col2];                                                              \
    int sc0 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.x));                          \
    int sc1 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.y));                          \
    uint2 r0 = crt_limb16_const_finish_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, p9.x, p10.x, p11.x, approx.x, sc0); \
    uint2 r1 = crt_limb16_const_finish_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, p9.y, p10.y, p11.y, approx.y, sc1); \
    C_out4[idx2] = uint4(r0.x, r0.y, r1.x, r1.y);                                        \
}

#define OZAKI_DEFINE_CONST_VEC2_FAST_KERNELS(S)                                          \
kernel void crt_limb16_const_vec2_s##S##_u2(                                             \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    int col2 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n2 = p.N >> 1;                                                                   \
    if (row >= p.M || col2 >= n2) return;                                                \
    crt_limb16_const_vec2_s##S##_body(                                                   \
        reinterpret_cast<device const uchar2 *>(C_rem),                                  \
        mu_A, reinterpret_cast<device const int2 *>(nu_B),                               \
        reinterpret_cast<device uint4 *>(C_out), p.M, row, col2, n2);                    \
}                                                                                        \
kernel void crt_limb16_const_vec2_s##S##_guarded_u2(                                     \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    device const uint32_t *status_flag [[buffer(5)]],                                    \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    int col2 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n2 = p.N >> 1;                                                                   \
    if (row >= p.M || col2 >= n2) return;                                                \
    crt_limb16_const_vec2_s##S##_body(                                                   \
        reinterpret_cast<device const uchar2 *>(C_rem),                                  \
        mu_A, reinterpret_cast<device const int2 *>(nu_B),                               \
        reinterpret_cast<device uint4 *>(C_out), p.M, row, col2, n2);                    \
}

OZAKI_DEFINE_CONST_VEC2_BODY_S_10(19)
OZAKI_DEFINE_CONST_VEC2_BODY_S_10(20)
OZAKI_DEFINE_CONST_VEC2_BODY_S_11(21)
OZAKI_DEFINE_CONST_VEC2_BODY_S_11(22)
OZAKI_DEFINE_CONST_VEC2_BODY_S_12(23)
OZAKI_DEFINE_CONST_VEC2_BODY_S_12(24)
#undef OZAKI_DEFINE_CONST_VEC2_BODY_S_10
#undef OZAKI_DEFINE_CONST_VEC2_BODY_S_11
#undef OZAKI_DEFINE_CONST_VEC2_BODY_S_12

OZAKI_DEFINE_CONST_VEC2_FAST_KERNELS(19)
OZAKI_DEFINE_CONST_VEC2_FAST_KERNELS(20)
OZAKI_DEFINE_CONST_VEC2_FAST_KERNELS(21)
OZAKI_DEFINE_CONST_VEC2_FAST_KERNELS(22)
OZAKI_DEFINE_CONST_VEC2_FAST_KERNELS(23)
OZAKI_DEFINE_CONST_VEC2_FAST_KERNELS(24)
#undef OZAKI_DEFINE_CONST_VEC2_FAST_KERNELS

inline void store_epilogue_quad_rowmajor(
    device uint2 *C_out, size_t c_base,
    uint2 r0, uint2 r1, uint2 r2, uint2 r3,
    constant ozaki_mtl_crt_epilogue_t &ep)
{
    if (ep.beta_kind == 0) {
        C_out[c_base + 0u] = r0;
        C_out[c_base + 1u] = r1;
        C_out[c_base + 2u] = r2;
        C_out[c_base + 3u] = r3;
    } else {
        C_out[c_base + 0u] = apply_beta_u2(r0, C_out[c_base + 0u], ep);
        C_out[c_base + 1u] = apply_beta_u2(r1, C_out[c_base + 1u], ep);
        C_out[c_base + 2u] = apply_beta_u2(r2, C_out[c_base + 2u], ep);
        C_out[c_base + 3u] = apply_beta_u2(r3, C_out[c_base + 3u], ep);
    }
}

inline void store_epilogue_quad_upper_rowmajor(
    device uint2 *C_out, size_t c_base, int row, int col0,
    uint2 r0, uint2 r1, uint2 r2, uint2 r3,
    constant ozaki_mtl_crt_epilogue_t &ep)
{
    if (col0 >= row) {
        store_epilogue_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, ep);
        return;
    }
    /* Diagonal quad: strictly skip col < row (never read or write). */
    if (ep.beta_kind == 0) {
        if (col0 + 1 >= row) C_out[c_base + 1u] = r1;
        if (col0 + 2 >= row) C_out[c_base + 2u] = r2;
        if (col0 + 3 >= row) C_out[c_base + 3u] = r3;
    } else {
        if (col0 + 1 >= row) C_out[c_base + 1u] = apply_beta_u2(r1, C_out[c_base + 1u], ep);
        if (col0 + 2 >= row) C_out[c_base + 2u] = apply_beta_u2(r2, C_out[c_base + 2u], ep);
        if (col0 + 3 >= row) C_out[c_base + 3u] = apply_beta_u2(r3, C_out[c_base + 3u], ep);
    }
}

inline uint2 crt_upper_tri_block_xy(uint idx) {
    uint ly = (uint)floor((sqrt(fma(8.0f, float(idx), 1.0f)) - 1.0f) * 0.5f);
    while (((ly + 1u) * (ly + 2u)) >> 1 <= idx) ++ly;
    while ((ly * (ly + 1u)) >> 1 > idx) --ly;
    uint lx = idx - ((ly * (ly + 1u)) >> 1);
    return uint2(ly, lx); /* x = col_block = ly >= y = row_block = lx */
}

#define OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(S)                                      \
kernel void crt_limb16_const_vec4_epilogue_s##S##_u2(                                    \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    int col4 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_epilogue_s##S##_quad(                                                 \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, false);                                                  \
}                                                                                        \
kernel void crt_limb16_const_vec4_epilogue_s##S##_guarded_u2(                            \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device const uint32_t *status_flag [[buffer(6)]],                                    \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    int col4 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_epilogue_s##S##_quad(                                                 \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, false);                                                  \
}                                                                                        \
kernel void crt_limb16_const_vec4_epilogue_upper_s##S##_u2(                              \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    uint2 tgid [[threadgroup_position_in_grid]],                                         \
    uint2 tid [[thread_position_in_threadgroup]])                                        \
{                                                                                        \
    uint2 blk = crt_upper_tri_block_xy(tgid.x);                                          \
    int row = (int)(blk.y * 128u + tgid.y * 4u + tid.y);                                 \
    int col4 = (int)(blk.x * 32u + tid.x);                                               \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_epilogue_s##S##_quad(                                                 \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, true);                                                   \
}                                                                                        \
kernel void crt_limb16_const_vec4_epilogue_upper_s##S##_guarded_u2(                      \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device const uint32_t *status_flag [[buffer(6)]],                                    \
    uint2 tgid [[threadgroup_position_in_grid]],                                         \
    uint2 tid [[thread_position_in_threadgroup]])                                        \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    uint2 blk = crt_upper_tri_block_xy(tgid.x);                                          \
    int row = (int)(blk.y * 128u + tgid.y * 4u + tid.y);                                 \
    int col4 = (int)(blk.x * 32u + tid.x);                                               \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_epilogue_s##S##_quad(                                                 \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, true);                                                   \
}

#define OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_10(S)                                          \
inline void crt_const_vec4_epilogue_s##S##_quad(                                         \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, int M, int row, int col4, int n4,                               \
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only)                              \
{                                                                                        \
    int col0 = col4 << 2;                                                                \
    if (upper_only && col0 + 3 < row) return;                                            \
    size_t ps4 = (size_t)M * (size_t)n4;                                                 \
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                               \
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u), p4 = uint4(0u);\
    uint4 p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u), p8 = uint4(0u), p9 = uint4(0u);\
    float4 approx = float4(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                        \
        p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7];                        \
        p8 += res * kS##S##_W[t][8]; p9 += res * kS##S##_W[t][9];                        \
        approx = fma(float4(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int4 nu4 = nu_B4[col4];                                                              \
    uint2 r0 = crt_limb16_const_finish_ep_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, p9.x, approx.x, -(mu + nu4.x), ep); \
    uint2 r1 = crt_limb16_const_finish_ep_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, p9.y, approx.y, -(mu + nu4.y), ep); \
    uint2 r2 = crt_limb16_const_finish_ep_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, p9.z, approx.z, -(mu + nu4.z), ep); \
    uint2 r3 = crt_limb16_const_finish_ep_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, p9.w, approx.w, -(mu + nu4.w), ep); \
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;                \
    if (upper_only) store_epilogue_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, ep); \
    else            store_epilogue_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, ep);     \
}

#define OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_11(S)                                          \
inline void crt_const_vec4_epilogue_s##S##_quad(                                         \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, int M, int row, int col4, int n4,                               \
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only)                              \
{                                                                                        \
    int col0 = col4 << 2;                                                                \
    if (upper_only && col0 + 3 < row) return;                                            \
    size_t ps4 = (size_t)M * (size_t)n4;                                                 \
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                               \
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);                \
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u);                \
    uint4 p8 = uint4(0u), p9 = uint4(0u), p10 = uint4(0u);                               \
    float4 approx = float4(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                        \
        p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7];                        \
        p8 += res * kS##S##_W[t][8]; p9 += res * kS##S##_W[t][9];                        \
        p10 += res * kS##S##_W[t][10];                                                   \
        approx = fma(float4(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int4 nu4 = nu_B4[col4];                                                              \
    uint2 r0 = crt_limb16_const_finish_ep_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, p9.x, p10.x, approx.x, -(mu + nu4.x), ep); \
    uint2 r1 = crt_limb16_const_finish_ep_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, p9.y, p10.y, approx.y, -(mu + nu4.y), ep); \
    uint2 r2 = crt_limb16_const_finish_ep_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, p9.z, p10.z, approx.z, -(mu + nu4.z), ep); \
    uint2 r3 = crt_limb16_const_finish_ep_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, p9.w, p10.w, approx.w, -(mu + nu4.w), ep); \
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;                \
    if (upper_only) store_epilogue_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, ep); \
    else            store_epilogue_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, ep);     \
}

#define OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_12(S)                                          \
inline void crt_const_vec4_epilogue_s##S##_quad(                                         \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, int M, int row, int col4, int n4,                               \
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only)                              \
{                                                                                        \
    int col0 = col4 << 2;                                                                \
    if (upper_only && col0 + 3 < row) return;                                            \
    size_t ps4 = (size_t)M * (size_t)n4;                                                 \
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                               \
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);                \
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u);                \
    uint4 p8 = uint4(0u), p9 = uint4(0u), p10 = uint4(0u), p11 = uint4(0u);              \
    float4 approx = float4(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                        \
        p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7];                        \
        p8 += res * kS##S##_W[t][8]; p9 += res * kS##S##_W[t][9];                        \
        p10 += res * kS##S##_W[t][10]; p11 += res * kS##S##_W[t][11];                    \
        approx = fma(float4(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int4 nu4 = nu_B4[col4];                                                              \
    uint2 r0 = crt_limb16_const_finish_ep_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, p9.x, p10.x, p11.x, approx.x, -(mu + nu4.x), ep); \
    uint2 r1 = crt_limb16_const_finish_ep_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, p9.y, p10.y, p11.y, approx.y, -(mu + nu4.y), ep); \
    uint2 r2 = crt_limb16_const_finish_ep_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, p9.z, p10.z, p11.z, approx.z, -(mu + nu4.z), ep); \
    uint2 r3 = crt_limb16_const_finish_ep_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, p9.w, p10.w, p11.w, approx.w, -(mu + nu4.w), ep); \
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;                \
    if (upper_only) store_epilogue_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, ep); \
    else            store_epilogue_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, ep);     \
}

OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_10(19)
OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_10(20)
OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_11(21)
OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_11(22)
OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_12(23)
OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_12(24)
#undef OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_10
#undef OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_11
#undef OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_12

OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(19)
OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(20)
OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(21)
OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(22)
OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(23)
OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(24)
#undef OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS

inline bool u2_is_nonfinite(uint2 v) {
    return (v.y & 0x7FF00000u) == 0x7FF00000u;
}

inline uint2 apply_beta_unit_u2(uint2 p_val, uint2 c0, int beta_kind) {
    uint2 d_val = (beta_kind == 2) ? uint2(c0.x, c0.y ^ 0x80000000u) : c0;
    return soft_f64_add_u2(p_val, d_val);
}

inline bool store_epilogue_pow2_quad_rowmajor(
    device uint2 *C_out, size_t c_base,
    uint2 r0, uint2 r1, uint2 r2, uint2 r3,
    int beta_kind)
{
    if (beta_kind != 0) {
        r0 = apply_beta_unit_u2(r0, C_out[c_base + 0u], beta_kind);
        r1 = apply_beta_unit_u2(r1, C_out[c_base + 1u], beta_kind);
        r2 = apply_beta_unit_u2(r2, C_out[c_base + 2u], beta_kind);
        r3 = apply_beta_unit_u2(r3, C_out[c_base + 3u], beta_kind);
    }
    C_out[c_base + 0u] = r0;
    C_out[c_base + 1u] = r1;
    C_out[c_base + 2u] = r2;
    C_out[c_base + 3u] = r3;
    return u2_is_nonfinite(r0) || u2_is_nonfinite(r1) ||
           u2_is_nonfinite(r2) || u2_is_nonfinite(r3);
}

inline bool store_epilogue_pow2_quad_upper_rowmajor(
    device uint2 *C_out, size_t c_base, int row, int col0,
    uint2 r0, uint2 r1, uint2 r2, uint2 r3,
    int beta_kind)
{
    if (col0 >= row) {
        return store_epilogue_pow2_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, beta_kind);
    }
    bool nf = false;
    if (col0 + 1 >= row) {
        uint2 v = (beta_kind == 0) ? r1 : apply_beta_unit_u2(r1, C_out[c_base + 1u], beta_kind);
        C_out[c_base + 1u] = v;
        nf = nf || u2_is_nonfinite(v);
    }
    if (col0 + 2 >= row) {
        uint2 v = (beta_kind == 0) ? r2 : apply_beta_unit_u2(r2, C_out[c_base + 2u], beta_kind);
        C_out[c_base + 2u] = v;
        nf = nf || u2_is_nonfinite(v);
    }
    if (col0 + 3 >= row) {
        uint2 v = (beta_kind == 0) ? r3 : apply_beta_unit_u2(r3, C_out[c_base + 3u], beta_kind);
        C_out[c_base + 3u] = v;
        nf = nf || u2_is_nonfinite(v);
    }
    return nf;
}

#define OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(S)                                       \
kernel void crt_limb16_const_vec4_ep_pow2_s##S##_u2(                                     \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device atomic_uint *out_nf [[buffer(6)]],                                            \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    int col4 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_ep_pow2_s##S##_quad(                                                  \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, false, out_nf);                                          \
}                                                                                        \
kernel void crt_limb16_const_vec4_ep_pow2_s##S##_guarded_u2(                             \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device const uint32_t *status_flag [[buffer(6)]],                                    \
    device atomic_uint *out_nf [[buffer(7)]],                                            \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    int col4 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_ep_pow2_s##S##_quad(                                                  \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, false, out_nf);                                          \
}                                                                                        \
kernel void crt_limb16_const_vec4_ep_pow2_upper_s##S##_u2(                               \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device atomic_uint *out_nf [[buffer(6)]],                                            \
    uint2 tgid [[threadgroup_position_in_grid]],                                         \
    uint2 tid [[thread_position_in_threadgroup]])                                        \
{                                                                                        \
    uint2 blk = crt_upper_tri_block_xy(tgid.x);                                          \
    int row = (int)(blk.y * 128u + tgid.y * 4u + tid.y);                                 \
    int col4 = (int)(blk.x * 32u + tid.x);                                               \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_ep_pow2_s##S##_quad(                                                  \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, true, out_nf);                                           \
}                                                                                        \
kernel void crt_limb16_const_vec4_ep_pow2_upper_s##S##_guarded_u2(                       \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device const uint32_t *status_flag [[buffer(6)]],                                    \
    device atomic_uint *out_nf [[buffer(7)]],                                            \
    uint2 tgid [[threadgroup_position_in_grid]],                                         \
    uint2 tid [[thread_position_in_threadgroup]])                                        \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    uint2 blk = crt_upper_tri_block_xy(tgid.x);                                          \
    int row = (int)(blk.y * 128u + tgid.y * 4u + tid.y);                                 \
    int col4 = (int)(blk.x * 32u + tid.x);                                               \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_ep_pow2_s##S##_quad(                                                  \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, true, out_nf);                                           \
}

#define OZAKI_DEFINE_CONST_POW2_QUAD_S_10(S)                                             \
inline uint2 crt_limb16_const_finish_pow2_s##S(                                          \
    uint p0, uint p1, uint p2, uint p3, uint p4,                                         \
    uint p5, uint p6, uint p7, uint p8, uint p9,                                         \
    float approx, int scale, int alpha_sign, int alpha_exp2)                             \
{                                                                                        \
    uint32_t m0, m1, m2, m3, m4; int sign;                                               \
    crt_limb16_const_reduce_s##S(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, approx, m0, m1, m2, m3, m4, sign); \
    return u32x5_to_f64_rne_u2(sign ^ alpha_sign, m0, m1, m2, m3, m4,                    \
                               clamp_f64_scale((int64_t)scale + (int64_t)alpha_exp2));   \
}                                                                                        \
inline void crt_const_vec4_ep_pow2_s##S##_quad(                                          \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, int M, int row, int col4, int n4,                               \
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only,                              \
    device atomic_uint *out_nf)                                                          \
{                                                                                        \
    int col0 = col4 << 2;                                                                \
    if (upper_only && col0 + 3 < row) return;                                            \
    size_t ps4 = (size_t)M * (size_t)n4;                                                 \
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                               \
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u), p4 = uint4(0u);\
    uint4 p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u), p8 = uint4(0u), p9 = uint4(0u);\
    float4 approx = float4(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                        \
        p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7];                        \
        p8 += res * kS##S##_W[t][8]; p9 += res * kS##S##_W[t][9];                        \
        approx = fma(float4(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int4 nu4 = nu_B4[col4];                                                              \
    int asign = ep.alpha_sign;                                                           \
    int aexp = ep.alpha_exp2;                                                            \
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;                \
    const int bkind = ep.beta_kind;                                                      \
    bool nf = false;                                                                     \
    if ((!upper_only || col0 >= row) && ep.pad0 == 1) {                                  \
        device uint4 *C_out4 = reinterpret_cast<device uint4 *>(C_out);                  \
        size_t c_base4 = c_base >> 1;                                                    \
        uint4 c01 = (bkind != 0) ? C_out4[c_base4] : uint4(0u);                          \
        uint2 r0 = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, p9.x, approx.x, -(mu + nu4.x), asign, aexp); \
        uint2 r1 = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, p9.y, approx.y, -(mu + nu4.y), asign, aexp); \
        if (bkind != 0) {                                                                \
            r0 = apply_beta_unit_u2(r0, c01.xy, bkind);                                  \
            r1 = apply_beta_unit_u2(r1, c01.zw, bkind);                                  \
        }                                                                                \
        C_out4[c_base4] = uint4(r0.x, r0.y, r1.x, r1.y);                                 \
        nf = u2_is_nonfinite(r0) || u2_is_nonfinite(r1);                                 \
        uint4 c23 = (bkind != 0) ? C_out4[c_base4 + 1u] : uint4(0u);                     \
        uint2 r2 = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, p9.z, approx.z, -(mu + nu4.z), asign, aexp); \
        uint2 r3 = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, p9.w, approx.w, -(mu + nu4.w), asign, aexp); \
        if (bkind != 0) {                                                                \
            r2 = apply_beta_unit_u2(r2, c23.xy, bkind);                                  \
            r3 = apply_beta_unit_u2(r3, c23.zw, bkind);                                  \
        }                                                                                \
        C_out4[c_base4 + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);                            \
        nf = nf || u2_is_nonfinite(r2) || u2_is_nonfinite(r3);                           \
    } else {                                                                             \
        uint2 r0 = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, p9.x, approx.x, -(mu + nu4.x), asign, aexp); \
        uint2 r1 = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, p9.y, approx.y, -(mu + nu4.y), asign, aexp); \
        uint2 r2 = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, p9.z, approx.z, -(mu + nu4.z), asign, aexp); \
        uint2 r3 = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, p9.w, approx.w, -(mu + nu4.w), asign, aexp); \
        nf = upper_only                                                                  \
            ? store_epilogue_pow2_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, bkind) \
            : store_epilogue_pow2_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, bkind);   \
    }                                                                                    \
    if (nf) atomic_store_explicit(out_nf, 1u, memory_order_relaxed);                     \
}

#define OZAKI_DEFINE_CONST_POW2_QUAD_S_11(S)                                             \
inline uint2 crt_limb16_const_finish_pow2_s##S(                                          \
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5,                                \
    uint p6, uint p7, uint p8, uint p9, uint p10,                                        \
    float approx, int scale, int alpha_sign, int alpha_exp2)                             \
{                                                                                        \
    uint32_t m0, m1, m2, m3, m4, m5; int sign;                                           \
    crt_limb16_const_reduce_s##S(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, approx, m0, m1, m2, m3, m4, m5, sign); \
    return u32x6_to_f64_rne_u2(sign ^ alpha_sign, m0, m1, m2, m3, m4, m5,                \
                               clamp_f64_scale((int64_t)scale + (int64_t)alpha_exp2));   \
}                                                                                        \
inline void crt_const_vec4_ep_pow2_s##S##_quad(                                          \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, int M, int row, int col4, int n4,                               \
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only,                              \
    device atomic_uint *out_nf)                                                          \
{                                                                                        \
    int col0 = col4 << 2;                                                                \
    if (upper_only && col0 + 3 < row) return;                                            \
    size_t ps4 = (size_t)M * (size_t)n4;                                                 \
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                               \
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);                \
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u);                \
    uint4 p8 = uint4(0u), p9 = uint4(0u), p10 = uint4(0u);                               \
    float4 approx = float4(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                        \
        p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7];                        \
        p8 += res * kS##S##_W[t][8]; p9 += res * kS##S##_W[t][9];                        \
        p10 += res * kS##S##_W[t][10];                                                   \
        approx = fma(float4(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int4 nu4 = nu_B4[col4];                                                              \
    int asign = ep.alpha_sign;                                                           \
    int aexp = ep.alpha_exp2;                                                            \
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;                \
    const int bkind = ep.beta_kind;                                                      \
    bool nf = false;                                                                     \
    if ((!upper_only || col0 >= row) && ep.pad0 == 1) {                                  \
        device uint4 *C_out4 = reinterpret_cast<device uint4 *>(C_out);                  \
        size_t c_base4 = c_base >> 1;                                                    \
        uint4 c01 = (bkind != 0) ? C_out4[c_base4] : uint4(0u);                          \
        uint2 r0 = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, p9.x, p10.x, approx.x, -(mu + nu4.x), asign, aexp); \
        uint2 r1 = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, p9.y, p10.y, approx.y, -(mu + nu4.y), asign, aexp); \
        if (bkind != 0) {                                                                \
            r0 = apply_beta_unit_u2(r0, c01.xy, bkind);                                  \
            r1 = apply_beta_unit_u2(r1, c01.zw, bkind);                                  \
        }                                                                                \
        C_out4[c_base4] = uint4(r0.x, r0.y, r1.x, r1.y);                                 \
        nf = u2_is_nonfinite(r0) || u2_is_nonfinite(r1);                                 \
        uint4 c23 = (bkind != 0) ? C_out4[c_base4 + 1u] : uint4(0u);                     \
        uint2 r2 = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, p9.z, p10.z, approx.z, -(mu + nu4.z), asign, aexp); \
        uint2 r3 = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, p9.w, p10.w, approx.w, -(mu + nu4.w), asign, aexp); \
        if (bkind != 0) {                                                                \
            r2 = apply_beta_unit_u2(r2, c23.xy, bkind);                                  \
            r3 = apply_beta_unit_u2(r3, c23.zw, bkind);                                  \
        }                                                                                \
        C_out4[c_base4 + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);                            \
        nf = nf || u2_is_nonfinite(r2) || u2_is_nonfinite(r3);                           \
    } else {                                                                             \
        uint2 r0 = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, p9.x, p10.x, approx.x, -(mu + nu4.x), asign, aexp); \
        uint2 r1 = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, p9.y, p10.y, approx.y, -(mu + nu4.y), asign, aexp); \
        uint2 r2 = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, p9.z, p10.z, approx.z, -(mu + nu4.z), asign, aexp); \
        uint2 r3 = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, p9.w, p10.w, approx.w, -(mu + nu4.w), asign, aexp); \
        nf = upper_only                                                                  \
            ? store_epilogue_pow2_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, bkind) \
            : store_epilogue_pow2_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, bkind);   \
    }                                                                                    \
    if (nf) atomic_store_explicit(out_nf, 1u, memory_order_relaxed);                     \
}

#define OZAKI_DEFINE_CONST_POW2_QUAD_S_12(S)                                             \
inline uint2 crt_limb16_const_finish_pow2_s##S(                                          \
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5,                                \
    uint p6, uint p7, uint p8, uint p9, uint p10, uint p11,                              \
    float approx, int scale, int alpha_sign, int alpha_exp2)                             \
{                                                                                        \
    uint32_t m0, m1, m2, m3, m4, m5; int sign;                                           \
    crt_limb16_const_reduce_s##S(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, approx, m0, m1, m2, m3, m4, m5, sign); \
    return u32x6_to_f64_rne_u2(sign ^ alpha_sign, m0, m1, m2, m3, m4, m5,                \
                               clamp_f64_scale((int64_t)scale + (int64_t)alpha_exp2));   \
}                                                                                        \
inline void crt_const_vec4_ep_pow2_s##S##_quad(                                          \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, int M, int row, int col4, int n4,                               \
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only,                              \
    device atomic_uint *out_nf)                                                          \
{                                                                                        \
    int col0 = col4 << 2;                                                                \
    if (upper_only && col0 + 3 < row) return;                                            \
    size_t ps4 = (size_t)M * (size_t)n4;                                                 \
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                               \
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);                \
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u);                \
    uint4 p8 = uint4(0u), p9 = uint4(0u), p10 = uint4(0u), p11 = uint4(0u);              \
    float4 approx = float4(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                        \
        p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7];                        \
        p8 += res * kS##S##_W[t][8]; p9 += res * kS##S##_W[t][9];                        \
        p10 += res * kS##S##_W[t][10]; p11 += res * kS##S##_W[t][11];                    \
        approx = fma(float4(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int4 nu4 = nu_B4[col4];                                                              \
    int asign = ep.alpha_sign;                                                           \
    int aexp = ep.alpha_exp2;                                                            \
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;                \
    const int bkind = ep.beta_kind;                                                      \
    bool nf = false;                                                                     \
    if ((!upper_only || col0 >= row) && ep.pad0 == 1) {                                  \
        device uint4 *C_out4 = reinterpret_cast<device uint4 *>(C_out);                  \
        size_t c_base4 = c_base >> 1;                                                    \
        uint4 c01 = (bkind != 0) ? C_out4[c_base4] : uint4(0u);                          \
        uint2 r0 = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, p9.x, p10.x, p11.x, approx.x, -(mu + nu4.x), asign, aexp); \
        uint2 r1 = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, p9.y, p10.y, p11.y, approx.y, -(mu + nu4.y), asign, aexp); \
        if (bkind != 0) {                                                                \
            r0 = apply_beta_unit_u2(r0, c01.xy, bkind);                                  \
            r1 = apply_beta_unit_u2(r1, c01.zw, bkind);                                  \
        }                                                                                \
        C_out4[c_base4] = uint4(r0.x, r0.y, r1.x, r1.y);                                 \
        nf = u2_is_nonfinite(r0) || u2_is_nonfinite(r1);                                 \
        uint4 c23 = (bkind != 0) ? C_out4[c_base4 + 1u] : uint4(0u);                     \
        uint2 r2 = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, p9.z, p10.z, p11.z, approx.z, -(mu + nu4.z), asign, aexp); \
        uint2 r3 = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, p9.w, p10.w, p11.w, approx.w, -(mu + nu4.w), asign, aexp); \
        if (bkind != 0) {                                                                \
            r2 = apply_beta_unit_u2(r2, c23.xy, bkind);                                  \
            r3 = apply_beta_unit_u2(r3, c23.zw, bkind);                                  \
        }                                                                                \
        C_out4[c_base4 + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);                            \
        nf = nf || u2_is_nonfinite(r2) || u2_is_nonfinite(r3);                           \
    } else {                                                                             \
        uint2 r0 = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, p9.x, p10.x, p11.x, approx.x, -(mu + nu4.x), asign, aexp); \
        uint2 r1 = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, p9.y, p10.y, p11.y, approx.y, -(mu + nu4.y), asign, aexp); \
        uint2 r2 = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, p9.z, p10.z, p11.z, approx.z, -(mu + nu4.z), asign, aexp); \
        uint2 r3 = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, p9.w, p10.w, p11.w, approx.w, -(mu + nu4.w), asign, aexp); \
        nf = upper_only                                                                  \
            ? store_epilogue_pow2_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, bkind) \
            : store_epilogue_pow2_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, bkind);   \
    }                                                                                    \
    if (nf) atomic_store_explicit(out_nf, 1u, memory_order_relaxed);                     \
}

OZAKI_DEFINE_CONST_POW2_QUAD_S_10(19)
OZAKI_DEFINE_CONST_POW2_QUAD_S_10(20)
OZAKI_DEFINE_CONST_POW2_QUAD_S_11(21)
OZAKI_DEFINE_CONST_POW2_QUAD_S_11(22)
OZAKI_DEFINE_CONST_POW2_QUAD_S_12(23)
OZAKI_DEFINE_CONST_POW2_QUAD_S_12(24)
#undef OZAKI_DEFINE_CONST_POW2_QUAD_S_10
#undef OZAKI_DEFINE_CONST_POW2_QUAD_S_11
#undef OZAKI_DEFINE_CONST_POW2_QUAD_S_12

OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(19)
OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(20)
OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(21)
OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(22)
OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(23)
OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(24)
#undef OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS

inline void crt_const_colmajor_ep_pow2_phase2(
    threadgroup const uint2 sh[16][33],
    device uint2 *C_out,
    int M, int N, uint row_blk, uint col_blk,
    constant ozaki_mtl_crt_epilogue_t &ep,
    device atomic_uint *out_nf,
    uint lid)
{
    uint lr = lid & 31u;
    uint row_out = row_blk + lr;
    if (row_out >= (uint)M) return;
    uint sg_id = lid >> 5;
    const int bkind = ep.beta_kind;
    bool nf = false;
    #pragma unroll
    for (uint dc = 0u; dc < 4u; ++dc) {
        uint lc = (sg_id << 2) + dc;
        uint col_out = col_blk + lc;
        if (col_out < (uint)N) {
            uint2 r = sh[lc][lr];
            size_t c_idx = (size_t)col_out * (size_t)ep.c_col_stride + (size_t)row_out;
            if (bkind != 0) {
                r = apply_beta_unit_u2(r, C_out[c_idx], bkind);
            }
            C_out[c_idx] = r;
            nf = nf || u2_is_nonfinite(r);
        }
    }
    if (nf) atomic_store_explicit(out_nf, 1u, memory_order_relaxed);
}

#define OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(S)                                   \
kernel void crt_limb16_const_colmajor_ep_pow2_s##S##_u2(                                 \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device atomic_uint *out_nf [[buffer(6)]],                                            \
    uint2 tgid [[threadgroup_position_in_grid]],                                         \
    uint2 tid [[thread_position_in_threadgroup]])                                        \
{                                                                                        \
    threadgroup uint2 sh[16][33];                                                        \
    crt_const_colmajor_ep_pow2_s##S##_tile(                                              \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out, p, ep, out_nf, sh, tgid, tid); \
}                                                                                        \
kernel void crt_limb16_const_colmajor_ep_pow2_s##S##_guarded_u2(                         \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device const uint32_t *status_flag [[buffer(6)]],                                    \
    device atomic_uint *out_nf [[buffer(7)]],                                            \
    uint2 tgid [[threadgroup_position_in_grid]],                                         \
    uint2 tid [[thread_position_in_threadgroup]])                                        \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    threadgroup uint2 sh[16][33];                                                        \
    crt_const_colmajor_ep_pow2_s##S##_tile(                                              \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out, p, ep, out_nf, sh, tgid, tid); \
}

#define OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_10(S)                                      \
inline void crt_const_colmajor_ep_pow2_s##S##_tile(                                      \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, constant ozaki_mtl_crt_params_t &p,                             \
    constant ozaki_mtl_crt_epilogue_t &ep, device atomic_uint *out_nf,                   \
    threadgroup uint2 sh[16][33], uint2 tgid, uint2 tid)                                 \
{                                                                                        \
    uint col_blk = tgid.x * 16u;                                                         \
    uint row_blk = tgid.y * 32u;                                                         \
    int row = (int)(row_blk + tid.y);                                                    \
    int col4 = (int)((col_blk >> 2) + tid.x);                                            \
    int n4 = p.N >> 2;                                                                   \
    if (row < p.M && col4 < n4) {                                                        \
        size_t ps4 = (size_t)p.M * (size_t)n4;                                           \
        size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                           \
        uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u), p4 = uint4(0u); \
        uint4 p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u), p8 = uint4(0u), p9 = uint4(0u); \
        float4 approx = float4(0.0f);                                                    \
        _Pragma("unroll")                                                                \
        for (int t = 0; t < S; ++t) {                                                    \
            uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                           \
            p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                    \
            p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                    \
            p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                    \
            p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7];                    \
            p8 += res * kS##S##_W[t][8]; p9 += res * kS##S##_W[t][9];                    \
            approx = fma(float4(res), kS##S##_Q[t], approx);                             \
        }                                                                                \
        int mu = mu_A[row];                                                              \
        int4 nu4 = nu_B4[col4];                                                          \
        int asign = ep.alpha_sign;                                                       \
        int aexp = ep.alpha_exp2;                                                        \
        uint lc = tid.x << 2;                                                            \
        uint lr = tid.y;                                                                 \
        sh[lc + 0u][lr] = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, p9.x, approx.x, -(mu + nu4.x), asign, aexp); \
        sh[lc + 1u][lr] = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, p9.y, approx.y, -(mu + nu4.y), asign, aexp); \
        sh[lc + 2u][lr] = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, p9.z, approx.z, -(mu + nu4.z), asign, aexp); \
        sh[lc + 3u][lr] = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, p9.w, approx.w, -(mu + nu4.w), asign, aexp); \
    }                                                                                    \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
    crt_const_colmajor_ep_pow2_phase2(sh, C_out, p.M, p.N, row_blk, col_blk, ep, out_nf, tid.y * 4u + tid.x); \
}

#define OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_11(S)                                      \
inline void crt_const_colmajor_ep_pow2_s##S##_tile(                                      \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, constant ozaki_mtl_crt_params_t &p,                             \
    constant ozaki_mtl_crt_epilogue_t &ep, device atomic_uint *out_nf,                   \
    threadgroup uint2 sh[16][33], uint2 tgid, uint2 tid)                                 \
{                                                                                        \
    uint col_blk = tgid.x * 16u;                                                         \
    uint row_blk = tgid.y * 32u;                                                         \
    int row = (int)(row_blk + tid.y);                                                    \
    int col4 = (int)((col_blk >> 2) + tid.x);                                            \
    int n4 = p.N >> 2;                                                                   \
    if (row < p.M && col4 < n4) {                                                        \
        size_t ps4 = (size_t)p.M * (size_t)n4;                                           \
        size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                           \
        uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);            \
        uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u);            \
        uint4 p8 = uint4(0u), p9 = uint4(0u), p10 = uint4(0u);                           \
        float4 approx = float4(0.0f);                                                    \
        _Pragma("unroll")                                                                \
        for (int t = 0; t < S; ++t) {                                                    \
            uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                           \
            p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                    \
            p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                    \
            p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                    \
            p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7];                    \
            p8 += res * kS##S##_W[t][8]; p9 += res * kS##S##_W[t][9];                    \
            p10 += res * kS##S##_W[t][10];                                               \
            approx = fma(float4(res), kS##S##_Q[t], approx);                             \
        }                                                                                \
        int mu = mu_A[row];                                                              \
        int4 nu4 = nu_B4[col4];                                                          \
        int asign = ep.alpha_sign;                                                       \
        int aexp = ep.alpha_exp2;                                                        \
        uint lc = tid.x << 2;                                                            \
        uint lr = tid.y;                                                                 \
        sh[lc + 0u][lr] = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, p9.x, p10.x, approx.x, -(mu + nu4.x), asign, aexp); \
        sh[lc + 1u][lr] = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, p9.y, p10.y, approx.y, -(mu + nu4.y), asign, aexp); \
        sh[lc + 2u][lr] = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, p9.z, p10.z, approx.z, -(mu + nu4.z), asign, aexp); \
        sh[lc + 3u][lr] = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, p9.w, p10.w, approx.w, -(mu + nu4.w), asign, aexp); \
    }                                                                                    \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
    crt_const_colmajor_ep_pow2_phase2(sh, C_out, p.M, p.N, row_blk, col_blk, ep, out_nf, tid.y * 4u + tid.x); \
}

#define OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_12(S)                                      \
inline void crt_const_colmajor_ep_pow2_s##S##_tile(                                      \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, constant ozaki_mtl_crt_params_t &p,                             \
    constant ozaki_mtl_crt_epilogue_t &ep, device atomic_uint *out_nf,                   \
    threadgroup uint2 sh[16][33], uint2 tgid, uint2 tid)                                 \
{                                                                                        \
    uint col_blk = tgid.x * 16u;                                                         \
    uint row_blk = tgid.y * 32u;                                                         \
    int row = (int)(row_blk + tid.y);                                                    \
    int col4 = (int)((col_blk >> 2) + tid.x);                                            \
    int n4 = p.N >> 2;                                                                   \
    if (row < p.M && col4 < n4) {                                                        \
        size_t ps4 = (size_t)p.M * (size_t)n4;                                           \
        size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                           \
        uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);            \
        uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u);            \
        uint4 p8 = uint4(0u), p9 = uint4(0u), p10 = uint4(0u), p11 = uint4(0u);          \
        float4 approx = float4(0.0f);                                                    \
        _Pragma("unroll")                                                                \
        for (int t = 0; t < S; ++t) {                                                    \
            uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                           \
            p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                    \
            p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                    \
            p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                    \
            p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7];                    \
            p8 += res * kS##S##_W[t][8]; p9 += res * kS##S##_W[t][9];                    \
            p10 += res * kS##S##_W[t][10]; p11 += res * kS##S##_W[t][11];                \
            approx = fma(float4(res), kS##S##_Q[t], approx);                             \
        }                                                                                \
        int mu = mu_A[row];                                                              \
        int4 nu4 = nu_B4[col4];                                                          \
        int asign = ep.alpha_sign;                                                       \
        int aexp = ep.alpha_exp2;                                                        \
        uint lc = tid.x << 2;                                                            \
        uint lr = tid.y;                                                                 \
        sh[lc + 0u][lr] = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, p9.x, p10.x, p11.x, approx.x, -(mu + nu4.x), asign, aexp); \
        sh[lc + 1u][lr] = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, p9.y, p10.y, p11.y, approx.y, -(mu + nu4.y), asign, aexp); \
        sh[lc + 2u][lr] = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, p9.z, p10.z, p11.z, approx.z, -(mu + nu4.z), asign, aexp); \
        sh[lc + 3u][lr] = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, p9.w, p10.w, p11.w, approx.w, -(mu + nu4.w), asign, aexp); \
    }                                                                                    \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
    crt_const_colmajor_ep_pow2_phase2(sh, C_out, p.M, p.N, row_blk, col_blk, ep, out_nf, tid.y * 4u + tid.x); \
}

OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_10(19)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_10(20)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_11(21)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_11(22)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_12(23)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_12(24)
#undef OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_10
#undef OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_11
#undef OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_12

OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(19)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(20)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(21)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(22)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(23)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(24)
#undef OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS
