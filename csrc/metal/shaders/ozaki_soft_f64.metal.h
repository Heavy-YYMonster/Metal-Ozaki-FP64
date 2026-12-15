#ifndef OZAKI_SOFT_F64_METAL_H
#define OZAKI_SOFT_F64_METAL_H

// Binary64 arithmetic on little-endian uint2 pairs, shared by all CRT paths.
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

#endif
