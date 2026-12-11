#include "ozaki.h"

#include <math.h>
#include <string.h>

ozaki_u32pair_t ozaki_f64_to_u32pair(double x) {
    uint64_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    ozaki_u32pair_t p;
    p.lo = (uint32_t)(bits & 0xFFFFFFFFULL);
    p.hi = (uint32_t)(bits >> 32);
    return p;
}

double ozaki_u32pair_to_f64(ozaki_u32pair_t p) {
    uint64_t bits = ((uint64_t)p.hi << 32) | (uint64_t)p.lo;
    double x = 0.0;
    memcpy(&x, &bits, sizeof(x));
    return x;
}

void ozaki_f64_unpack_u32(ozaki_u32pair_t p, int *sign, int *exp_unbiased, uint64_t *sig53, int *cls) {
    uint32_t s = (p.hi >> 31) & 1U;
    uint32_t bexp = (p.hi >> 20) & 0x7FFU;
    uint32_t frac_hi = p.hi & 0xFFFFFU;
    uint64_t frac52 = ((uint64_t)frac_hi << 32) | (uint64_t)p.lo;

    *sign = (int)s;
    if (bexp == 0x7FFU) {
        *exp_unbiased = 1024;
        *sig53 = frac52;
        *cls = (frac52 == 0ULL) ? 3 : 4; /* 3=Inf, 4=NaN */
    } else if (bexp == 0U) {
        if (frac52 == 0ULL) {
            *exp_unbiased = 0;
            *sig53 = 0ULL;
            *cls = 0; /* Zero */
        } else {
            *exp_unbiased = -1022;
            *sig53 = frac52;
            *cls = 1; /* Subnormal */
        }
    } else {
        *exp_unbiased = (int)bexp - 1023;
        *sig53 = ((uint64_t)1ULL << 52) | frac52;
        *cls = 2; /* Normal */
    }
}

ozaki_u32pair_t ozaki_f64_pack_u32(int sign, int exp_unbiased, uint64_t sig53) {
    ozaki_u32pair_t p;
    uint32_t sbit = ((uint32_t)(sign & 1)) << 31;
    if (exp_unbiased >= 1024) {
        p.lo = 0U;
        p.hi = sbit | (0x7FFU << 20);
        return p;
    }
    if (sig53 == 0ULL) {
        p.lo = 0U;
        p.hi = sbit;
        return p;
    }
    if (exp_unbiased == -1022 && (sig53 >> 52) == 0ULL) {
        p.lo = (uint32_t)(sig53 & 0xFFFFFFFFULL);
        p.hi = sbit | (uint32_t)((sig53 >> 32) & 0xFFFFFU);
        return p;
    }
    uint32_t bexp = (uint32_t)(exp_unbiased + 1023);
    uint64_t frac52 = sig53 & ((1ULL << 52) - 1ULL);
    p.lo = (uint32_t)(frac52 & 0xFFFFFFFFULL);
    p.hi = sbit | (bexp << 20) | (uint32_t)((frac52 >> 32) & 0xFFFFFU);
    return p;
}

static uint32_t mod_u32pair_53bit(uint32_t hi21, uint32_t lo32, uint16_t m) {
    uint32_t pow2_32_mod = (uint32_t)(((1ULL << 32) % (uint64_t)m));
    uint32_t r_hi = hi21 % m;
    uint32_t r_lo = lo32 % m;
    return (r_hi * pow2_32_mod + r_lo) % m;
}

static uint32_t pow2_mod_u32(uint64_t exp, uint16_t m) {
    uint32_t res = 1U % m;
    uint32_t base = 2U % m;
    while (exp != 0) {
        if (exp & 1U) {
            res = (res * base) % m;
        }
        base = (base * base) % m;
        exp >>= 1;
    }
    return res;
}

static int u64_shl_to_limbs(uint64_t val, int64_t shift, uint16_t *out_limbs, int *out_nlimbs) {
    if (val == 0ULL) {
        *out_nlimbs = 0;
        return 0;
    }
    if (shift < 0 || shift >= 16 * OZAKI_MAX_LIMBS) {
        return -1;
    }
    int limb_off = (int)shift / 16;
    int bit_off = (int)shift % 16;
    uint16_t buf[OZAKI_MAX_LIMBS];
    memset(buf, 0, sizeof(buf));
    uint32_t carry = 0U;
    for (int i = 0; i < 4; i++) {
        uint32_t part = (uint32_t)((val >> (16 * i)) & 0xFFFFULL);
        uint32_t shifted = (part << bit_off) | carry;
        uint16_t lo = (uint16_t)(shifted & 0xFFFFU);
        carry = shifted >> 16;
        if (limb_off + i < OZAKI_MAX_LIMBS) {
            buf[limb_off + i] = lo;
        } else if (lo != 0U) {
            return -1;
        }
    }
    if (carry != 0U) {
        if (limb_off + 4 >= OZAKI_MAX_LIMBS) {
            return -1;
        }
        buf[limb_off + 4] = (uint16_t)carry;
    }
    int n = limb_off + 5;
    if (n > OZAKI_MAX_LIMBS) {
        n = OZAKI_MAX_LIMBS;
    }
    while (n > 0 && buf[n - 1] == 0U) {
        n--;
    }
    for (int i = 0; i < n; i++) {
        out_limbs[i] = buf[i];
    }
    *out_nlimbs = n;
    return 0;
}

int ozaki_u32pair_encode_elem(
    ozaki_u32pair_t p,
    int shift_pow2,
    int s,
    const uint16_t *moduli,
    int8_t *out_centered_res,
    int *out_sign,
    uint16_t *out_mag_limbs,
    int *out_mag_nlimbs) {
    int sign = 0, exp_unbiased = 0, cls = 0;
    uint64_t sig53 = 0;
    ozaki_f64_unpack_u32(p, &sign, &exp_unbiased, &sig53, &cls);
    if (cls >= 3) {
        return -1;
    }

    if (cls == 0 || sig53 == 0ULL) {
        for (int t = 0; t < s; t++) {
            out_centered_res[t] = 0;
        }
        if (out_sign) *out_sign = 0;
        if (out_mag_nlimbs) *out_mag_nlimbs = 0;
        return 0;
    }

    int64_t total_shift = (int64_t)exp_unbiased - 52 + shift_pow2;
    if (total_shift <= -53) {
        for (int t = 0; t < s; t++) {
            out_centered_res[t] = 0;
        }
        if (out_sign) *out_sign = 0;
        if (out_mag_nlimbs) *out_mag_nlimbs = 0;
        return 0;
    }

    if (total_shift < 0) {
        int rsh = (int)-total_shift; /* total_shift is in [-52, -1]. */
        uint32_t lo = (uint32_t)(sig53 & 0xFFFFFFFFULL);
        uint32_t hi = (uint32_t)(sig53 >> 32);
        uint32_t q_lo = 0U, q_hi = 0U;
        if (rsh >= 32) {
            q_lo = hi >> (rsh - 32);
            q_hi = 0U;
        } else {
            q_lo = (lo >> rsh) | (hi << (32 - rsh));
            q_hi = hi >> rsh;
        }
        uint64_t qmag = ((uint64_t)q_hi << 32) | (uint64_t)q_lo;
        if (qmag == 0ULL) {
            for (int t = 0; t < s; t++) out_centered_res[t] = 0;
            if (out_sign) *out_sign = 0;
            if (out_mag_nlimbs) *out_mag_nlimbs = 0;
            return 0;
        }
        if (out_mag_limbs && out_mag_nlimbs) {
            if (u64_shl_to_limbs(qmag, 0, out_mag_limbs, out_mag_nlimbs) != 0) {
                return -1;
            }
        }
        if (out_sign) *out_sign = sign;
        for (int t = 0; t < s; t++) {
            uint16_t m = moduli[t];
            uint32_t e = mod_u32pair_53bit(q_hi, q_lo, m);
            if (sign && e != 0U) {
                e = (uint32_t)m - e;
            }
            out_centered_res[t] = ozaki_center_mod_u8((uint8_t)e, m);
        }
    } else {
        uint32_t lo = (uint32_t)(sig53 & 0xFFFFFFFFULL);
        uint32_t hi = (uint32_t)(sig53 >> 32);
        if (out_mag_limbs && out_mag_nlimbs) {
            if (u64_shl_to_limbs(sig53, total_shift, out_mag_limbs, out_mag_nlimbs) != 0) {
                return -1;
            }
        }
        if (out_sign) *out_sign = sign;
        for (int t = 0; t < s; t++) {
            uint16_t m = moduli[t];
            uint32_t r53 = mod_u32pair_53bit(hi, lo, m);
            uint32_t p2 = pow2_mod_u32((uint64_t)total_shift, m);
            uint32_t e = (r53 * p2) % m;
            if (sign && e != 0U) {
                e = (uint32_t)m - e;
            }
            out_centered_res[t] = ozaki_center_mod_u8((uint8_t)e, m);
        }
    }
    return 0;
}

int ozaki_native_f64_encode_elem(
    double x,
    int shift_pow2,
    int s,
    const uint16_t *moduli,
    int8_t *out_centered_res,
    int *out_sign,
    uint16_t *out_mag_limbs,
    int *out_mag_nlimbs) {
    if (!isfinite(x)) {
        return -1;
    }
    if (x == 0.0) {
        for (int t = 0; t < s; t++) out_centered_res[t] = 0;
        if (out_sign) *out_sign = 0;
        if (out_mag_nlimbs) *out_mag_nlimbs = 0;
        return 0;
    }

    int sign = (x < 0.0) ? 1 : 0;
    double ax = fabs(x);
    int exp_f = 0;
    double mant = frexp(ax, &exp_f); /* ax = mant * 2^exp_f, mant in [0.5, 1) */
    int64_t total_shift = (int64_t)exp_f - 53 + shift_pow2;
    if (total_shift <= -53) {
        for (int t = 0; t < s; t++) out_centered_res[t] = 0;
        if (out_sign) *out_sign = 0;
        if (out_mag_nlimbs) *out_mag_nlimbs = 0;
        return 0;
    }

    /* Native FP64 trunc(ldexp(mant, 53 + total_shift)) without overflowing DBL_MAX */
    uint64_t sig53 = (uint64_t)ldexp(mant, 53);
    if (total_shift < 0) {
        double scaled = trunc(ldexp(mant, 53 + (int)total_shift));
        if (scaled == 0.0) {
            for (int t = 0; t < s; t++) out_centered_res[t] = 0;
            if (out_sign) *out_sign = 0;
            if (out_mag_nlimbs) *out_mag_nlimbs = 0;
            return 0;
        }
        uint64_t qmag = (uint64_t)scaled;
        if (out_mag_limbs && out_mag_nlimbs) {
            if (u64_shl_to_limbs(qmag, 0, out_mag_limbs, out_mag_nlimbs) != 0) {
                return -1;
            }
        }
        if (out_sign) *out_sign = sign;
        for (int t = 0; t < s; t++) {
            uint16_t m = moduli[t];
            uint32_t e = (uint32_t)(qmag % (uint64_t)m);
            if (sign && e != 0U) {
                e = (uint32_t)m - e;
            }
            out_centered_res[t] = ozaki_center_mod_u8((uint8_t)e, m);
        }
    } else {
        if (out_mag_limbs && out_mag_nlimbs) {
            if (u64_shl_to_limbs(sig53, total_shift, out_mag_limbs, out_mag_nlimbs) != 0) {
                return -1;
            }
        }
        if (out_sign) *out_sign = sign;
        for (int t = 0; t < s; t++) {
            uint16_t m = moduli[t];
            uint32_t r53 = (uint32_t)(sig53 % (uint64_t)m);
            uint32_t p2 = pow2_mod_u32((uint64_t)total_shift, m);
            uint32_t e = (r53 * p2) % m;
            if (sign && e != 0U) {
                e = (uint32_t)m - e;
            }
            out_centered_res[t] = ozaki_center_mod_u8((uint8_t)e, m);
        }
    }
    return 0;
}

/* Extract bit at index bit_idx (0 = LSB) from little-endian 16-bit limbs */
static uint32_t get_limb_bit(const uint16_t *limbs, int nlimbs, int bit_idx) {
    if (bit_idx < 0) return 0U;
    int li = bit_idx >> 4;
    if (li >= nlimbs) return 0U;
    return ((uint32_t)limbs[li] >> (bit_idx & 15)) & 1U;
}

/* Check if any bit in [0, hi_bit_inclusive] is non-zero */
static uint32_t any_low_bit(const uint16_t *limbs, int nlimbs, int hi_bit_inclusive) {
    if (hi_bit_inclusive < 0) return 0U;
    int full_limbs = (hi_bit_inclusive + 1) >> 4;
    int rem_bits = (hi_bit_inclusive + 1) & 15;
    int limit = (full_limbs < nlimbs) ? full_limbs : nlimbs;
    for (int i = 0; i < limit; i++) {
        if (limbs[i] != 0U) return 1U;
    }
    if (rem_bits > 0 && full_limbs < nlimbs) {
        uint16_t mask = (uint16_t)((1U << rem_bits) - 1U);
        if ((limbs[full_limbs] & mask) != 0U) return 1U;
    }
    return 0U;
}

/* Extract up to 64 bits starting from lo_bit up to hi_bit (inclusive) */
static uint64_t extract_bits_range(const uint16_t *limbs, int nlimbs, int lo_bit, int hi_bit) {
    uint64_t out = 0ULL;
    for (int b = hi_bit; b >= lo_bit; b--) {
        out = (out << 1) | (uint64_t)get_limb_bit(limbs, nlimbs, b);
    }
    return out;
}

static ozaki_u32pair_t limbs_to_f64_rne_i64(
    int sign,
    const uint16_t *limbs,
    int nlimbs,
    int64_t exp2_scale) {
    if (!limbs || nlimbs <= 0) {
        return ozaki_f64_pack_u32(0, 0, 0ULL);
    }
    int top = nlimbs - 1;
    while (top >= 0 && limbs[top] == 0U) {
        top--;
    }
    if (top < 0) {
        return ozaki_f64_pack_u32(0, 0, 0ULL);
    }

    int sbit = sign & 1;
    int top_bit = 31 - __builtin_clz((uint32_t)limbs[top]);
    int64_t msb_bit64 = (int64_t)top * 16 + (int64_t)top_bit;
    int msb_bit = (int)msb_bit64;
    int64_t E = msb_bit64 + exp2_scale;

    if (E >= 1024) {
        return ozaki_f64_pack_u32(sbit, 1024, 0ULL);
    }

    if (E >= -1022) {
        /* Normal range */
        int rshift = msb_bit - 52;
        uint64_t sig53 = 0ULL;
        if (rshift <= 0) {
            sig53 = extract_bits_range(limbs, top + 1, 0, msb_bit) << (-rshift);
        } else {
            sig53 = extract_bits_range(limbs, top + 1, rshift, msb_bit);
            uint32_t guard = get_limb_bit(limbs, top + 1, rshift - 1);
            uint32_t sticky = any_low_bit(limbs, top + 1, rshift - 2);
            if (guard && (sticky || (sig53 & 1ULL))) {
                sig53++;
                if (sig53 == (1ULL << 53)) {
                    sig53 >>= 1;
                    E++;
                }
            }
        }
        return ozaki_f64_pack_u32(sbit, (int)E, sig53);
    }

    /* Subnormal / underflow range: LSB weight is 2^-1074 at bit index rshift */
    int64_t rshift64 = (int64_t)(-1074) - exp2_scale;
    if (rshift64 > msb_bit64 + 1) {
        return ozaki_f64_pack_u32(sbit, 0, 0ULL);
    }
    if (rshift64 == msb_bit64 + 1) {
        /* Value is in [2^-1075, 2^-1074): sig=0 (even), guard=1, sticky=bits<msb_bit */
        uint32_t sticky = any_low_bit(limbs, top + 1, msb_bit - 1);
        if (sticky) {
            return ozaki_f64_pack_u32(sbit, -1022, 1ULL);
        }
        return ozaki_f64_pack_u32(sbit, 0, 0ULL);
    }

    int rshift = (int)rshift64;
    uint64_t sig = 0ULL;
    if (rshift <= 0) {
        sig = extract_bits_range(limbs, top + 1, 0, msb_bit) << (-rshift);
    } else {
        sig = extract_bits_range(limbs, top + 1, rshift, msb_bit);
        uint32_t guard = get_limb_bit(limbs, top + 1, rshift - 1);
        uint32_t sticky = any_low_bit(limbs, top + 1, rshift - 2);
        if (guard && (sticky || (sig & 1ULL))) {
            sig++;
        }
    }
    return ozaki_f64_pack_u32(sbit, -1022, sig);
}

ozaki_u32pair_t ozaki_limbs_to_f64_rne(
    int sign,
    const uint16_t *limbs,
    int nlimbs,
    int exp2_scale) {
    return limbs_to_f64_rne_i64(sign, limbs, nlimbs, (int64_t)exp2_scale);
}

int ozaki_decompose_alpha(double alpha, ozaki_alpha_decomp_t *out) {
    if (!out) {
        return -1;
    }
    memset(out, 0, sizeof(*out));

    ozaki_u32pair_t p = ozaki_f64_to_u32pair(alpha);
    int sign = 0, exp_unbiased = 0, cls = 0;
    uint64_t sig53 = 0ULL;
    ozaki_f64_unpack_u32(p, &sign, &exp_unbiased, &sig53, &cls);

    if (cls >= 3) {
        return -1; /* Inf or NaN */
    }
    if (cls == 0 || sig53 == 0ULL) {
        out->kind = OZAKI_ALPHA_ZERO;
        out->sign = sign;
        out->exp2_shift = 0;
        out->mant_nlimbs = 0;
        return 0;
    }

    int tz = __builtin_ctzll(sig53);
    uint64_t odd_sig = sig53 >> tz;
    int exp2_shift = (exp_unbiased - 52) + tz;

    out->sign = sign;
    out->exp2_shift = exp2_shift;

    int nlimbs = 0;
    uint64_t tmp = odd_sig;
    while (tmp != 0ULL) {
        out->mant_limbs[nlimbs++] = (uint16_t)(tmp & 0xFFFFULL);
        tmp >>= 16;
    }
    out->mant_nlimbs = nlimbs;

    if (odd_sig == 1ULL) {
        if (sign == 0 && exp2_shift == 0) {
            out->kind = OZAKI_ALPHA_ONE;
        } else {
            out->kind = OZAKI_ALPHA_POW2;
        }
    } else {
        out->kind = OZAKI_ALPHA_GENERAL;
    }
    return 0;
}

ozaki_u32pair_t ozaki_limbs_mul_alpha_to_f64_rne(
    int z_sign,
    const uint16_t *z_limbs,
    int z_nlimbs,
    int exp2_scale,
    const ozaki_alpha_decomp_t *alpha) {
    if (!alpha || !z_limbs || z_nlimbs <= 0) {
        return ozaki_f64_pack_u32(0, 0, 0ULL);
    }

    int top = z_nlimbs - 1;
    while (top >= 0 && z_limbs[top] == 0U) {
        top--;
    }
    if (top < 0) {
        /* Exact Z == 0 always produces +0.0 */
        return ozaki_f64_pack_u32(0, 0, 0ULL);
    }
    int nz = top + 1;

    if (alpha->kind == OZAKI_ALPHA_ZERO) {
        return ozaki_f64_pack_u32(0, 0, 0ULL);
    }
    if (alpha->kind == OZAKI_ALPHA_ONE) {
        return limbs_to_f64_rne_i64(z_sign & 1, z_limbs, nz, (int64_t)exp2_scale);
    }

    int res_sign = (z_sign ^ alpha->sign) & 1;
    int64_t total_scale = (int64_t)exp2_scale + (int64_t)alpha->exp2_shift;

    if (alpha->kind == OZAKI_ALPHA_POW2) {
        return limbs_to_f64_rne_i64(res_sign, z_limbs, nz, total_scale);
    }

    int na = alpha->mant_nlimbs;
    if (na > 4) {
        na = 4;
    }
    while (na > 0 && alpha->mant_limbs[na - 1] == 0U) {
        na--;
    }
    if (na <= 0) {
        return ozaki_f64_pack_u32(0, 0, 0ULL);
    }

    /* Full stack buffer (48 limbs >= OZAKI_MAX_LIMBS + 4) so zero truncation occurs
     * for all Ozaki limb widths (s<=24 -> <=12 limbs; OZAKI_MAX_LIMBS=24 -> <=28 limbs). */
    enum { PROD_CAP = OZAKI_MAX_LIMBS * 2 };
    int dropped_nz = 0;
    if (nz > PROD_CAP - 4) {
        int drop = nz - (PROD_CAP - 4);
        for (int i = 0; i < drop; i++) {
            if (z_limbs[i] != 0U) {
                dropped_nz = 1;
                break;
            }
        }
        z_limbs += drop;
        nz = PROD_CAP - 4;
        total_scale += (int64_t)drop * 16;
    }
    uint16_t prod[PROD_CAP];
    int nprod = nz + na;
    memset(prod, 0, (size_t)nprod * sizeof(uint16_t));

    for (int i = 0; i < nz; i++) {
        uint32_t carry = 0U;
        uint32_t av = (uint32_t)z_limbs[i];
        for (int j = 0; j < na; j++) {
            uint32_t p = av * (uint32_t)alpha->mant_limbs[j] + (uint32_t)prod[i + j] + carry;
            prod[i + j] = (uint16_t)(p & 0xFFFFU);
            carry = p >> 16;
        }
        prod[i + na] = (uint16_t)carry;
    }
    if (dropped_nz && nprod > 0) {
        prod[0] |= 1U;
    }
    while (nprod > 0 && prod[nprod - 1] == 0U) {
        nprod--;
    }
    return limbs_to_f64_rne_i64(res_sign, prod, nprod, total_scale);
}

/* =========================================================================
 * Bit-exact integer-only IEEE-754 binary64 arithmetic (RNE)
 * Pure uint32_t / uint64_t operations — zero float/double arithmetic.
 * ========================================================================= */

static inline uint64_t u32pair_to_u64(ozaki_u32pair_t p) {
    return ((uint64_t)p.hi << 32) | (uint64_t)p.lo;
}

static inline ozaki_u32pair_t u64_to_u32pair(uint64_t bits) {
    ozaki_u32pair_t p;
    p.lo = (uint32_t)(bits & 0xFFFFFFFFULL);
    p.hi = (uint32_t)(bits >> 32);
    return p;
}

/* Exact 64x64 -> 128-bit unsigned multiplication using 32x32->64 splits */
static inline void mul64_u128(uint64_t x, uint64_t y, uint64_t *hi_out, uint64_t *lo_out) {
    uint64_t x0 = x & 0xFFFFFFFFULL;
    uint64_t x1 = x >> 32;
    uint64_t y0 = y & 0xFFFFFFFFULL;
    uint64_t y1 = y >> 32;

    uint64_t p00 = x0 * y0;
    uint64_t p01 = x0 * y1;
    uint64_t p10 = x1 * y0;
    uint64_t p11 = x1 * y1;

    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    *lo_out = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    *hi_out = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

/* Round and pack exact value (-1)^sign * (sig53 + rem64 * 2^-64) * 2^(exp - 52),
 * where 2^52 <= sig53 < 2^53 (bit 52 is 1). */
static ozaki_u32pair_t soft_f64_round_pack(
    uint64_t sign_bit,
    int exp,
    uint64_t sig53,
    uint64_t rem64) {
    if (exp >= -1022) {
        uint64_t guard = rem64 >> 63;
        uint64_t sticky = ((rem64 & 0x7FFFFFFFFFFFFFFFULL) != 0ULL) ? 1ULL : 0ULL;
        if (guard && (sticky || (sig53 & 1ULL))) {
            sig53++;
            if (sig53 == (1ULL << 53)) {
                sig53 >>= 1;
                exp++;
            }
        }
        if (exp >= 1024) {
            return u64_to_u32pair(sign_bit | 0x7FF0000000000000ULL);
        }
        uint64_t bexp = (uint64_t)(exp + 1023);
        return u64_to_u32pair(sign_bit | (bexp << 52) | (sig53 & 0x000FFFFFFFFFFFFFULL));
    }

    /* Subnormal / underflow range: shift right by (-1022 - exp) >= 1 */
    int shift = -1022 - exp;
    if (shift > 53) {
        return u64_to_u32pair(sign_bit);
    }
    if (shift == 53) {
        /* Value in [2^-1075, 2^-1074): sub_sig=0 (even), guard=bit 52=1 */
        uint64_t sticky = (((sig53 & 0x000FFFFFFFFFFFFFULL) != 0ULL) || (rem64 != 0ULL)) ? 1ULL : 0ULL;
        return u64_to_u32pair(sign_bit | sticky);
    }

    uint64_t sub_sig = sig53 >> shift;
    uint64_t guard = (sig53 >> (shift - 1)) & 1ULL;
    uint64_t low_mask = (1ULL << (shift - 1)) - 1ULL;
    uint64_t sticky = (((sig53 & low_mask) != 0ULL) || (rem64 != 0ULL)) ? 1ULL : 0ULL;
    if (guard && (sticky || (sub_sig & 1ULL))) {
        sub_sig++;
    }
    /* Note: if sub_sig carried to (1ULL << 52), sign_bit | sub_sig naturally encodes
     * bexp = 1, frac = 0 (+-DBL_MIN). */
    return u64_to_u32pair(sign_bit | sub_sig);
}

ozaki_u32pair_t ozaki_soft_f64_mul(ozaki_u32pair_t a, ozaki_u32pair_t b) {
    uint64_t ua = u32pair_to_u64(a);
    uint64_t ub = u32pair_to_u64(b);
    uint32_t sa = (uint32_t)(ua >> 63);
    uint32_t sb = (uint32_t)(ub >> 63);
    uint32_t ea = (uint32_t)((ua >> 52) & 0x7FFU);
    uint32_t eb = (uint32_t)((ub >> 52) & 0x7FFU);
    uint64_t fa = ua & 0x000FFFFFFFFFFFFFULL;
    uint64_t fb = ub & 0x000FFFFFFFFFFFFFULL;

    int a_nan = (ea == 0x7FFU && fa != 0ULL);
    int b_nan = (eb == 0x7FFU && fb != 0ULL);
    if (a_nan || b_nan) {
        const uint64_t qbit = 0x0008000000000000ULL;
        if (a_nan && !(fa & qbit)) return u64_to_u32pair(ua | qbit);
        if (b_nan && !(fb & qbit)) return u64_to_u32pair(ub | qbit);
        if (a_nan) return a;
        return b;
    }

    uint64_t sign_bit = (uint64_t)(sa ^ sb) << 63;
    int a_inf = (ea == 0x7FFU);
    int b_inf = (eb == 0x7FFU);
    int a_zero = (ea == 0U && fa == 0ULL);
    int b_zero = (eb == 0U && fb == 0ULL);

    if (a_inf || b_inf) {
        if (a_zero || b_zero) {
            return u64_to_u32pair(0x7FF8000000000000ULL);
        }
        return u64_to_u32pair(sign_bit | 0x7FF0000000000000ULL);
    }
    if (a_zero || b_zero) {
        return u64_to_u32pair(sign_bit);
    }

    uint64_t ma, mb;
    int exp_a, exp_b;
    if (ea == 0U) {
        int lz = __builtin_clzll(fa) - 11;
        ma = fa << lz;
        exp_a = -1022 - lz;
    } else {
        ma = (1ULL << 52) | fa;
        exp_a = (int)ea - 1023;
    }
    if (eb == 0U) {
        int lz = __builtin_clzll(fb) - 11;
        mb = fb << lz;
        exp_b = -1022 - lz;
    } else {
        mb = (1ULL << 52) | fb;
        exp_b = (int)eb - 1023;
    }

    uint64_t hi = 0ULL, lo = 0ULL;
    mul64_u128(ma, mb, &hi, &lo);

    int exp = exp_a + exp_b;
    uint64_t sig53, rem64;
    if ((hi >> 41) != 0ULL) {
        exp += 1;
        sig53 = (hi << 11) | (lo >> 53);
        rem64 = lo << 11;
    } else {
        sig53 = (hi << 12) | (lo >> 52);
        rem64 = lo << 12;
    }
    return soft_f64_round_pack(sign_bit, exp, sig53, rem64);
}

ozaki_u32pair_t ozaki_soft_f64_add(ozaki_u32pair_t a, ozaki_u32pair_t b) {
    uint64_t ua = u32pair_to_u64(a);
    uint64_t ub = u32pair_to_u64(b);
    uint32_t sa = (uint32_t)(ua >> 63);
    uint32_t sb = (uint32_t)(ub >> 63);
    uint32_t ea = (uint32_t)((ua >> 52) & 0x7FFU);
    uint32_t eb = (uint32_t)((ub >> 52) & 0x7FFU);
    uint64_t fa = ua & 0x000FFFFFFFFFFFFFULL;
    uint64_t fb = ub & 0x000FFFFFFFFFFFFFULL;

    int a_nan = (ea == 0x7FFU && fa != 0ULL);
    int b_nan = (eb == 0x7FFU && fb != 0ULL);
    if (a_nan || b_nan) {
        const uint64_t qbit = 0x0008000000000000ULL;
        if (a_nan && !(fa & qbit)) return u64_to_u32pair(ua | qbit);
        if (b_nan && !(fb & qbit)) return u64_to_u32pair(ub | qbit);
        if (a_nan) return a;
        return b;
    }

    int a_inf = (ea == 0x7FFU);
    int b_inf = (eb == 0x7FFU);
    if (a_inf || b_inf) {
        if (a_inf && b_inf && (sa != sb)) {
            return u64_to_u32pair(0x7FF8000000000000ULL);
        }
        return a_inf ? a : b;
    }

    int a_zero = (ea == 0U && fa == 0ULL);
    int b_zero = (eb == 0U && fb == 0ULL);
    if (a_zero && b_zero) {
        /* IEEE-754 RNE: (-0) + (-0) = -0; all other zero sums = +0 */
        return u64_to_u32pair((uint64_t)(sa & sb) << 63);
    }
    if (a_zero) return b;
    if (b_zero) return a;

    uint64_t mag_a = ua & 0x7FFFFFFFFFFFFFFFULL;
    uint64_t mag_b = ub & 0x7FFFFFFFFFFFFFFFULL;
    if (mag_a < mag_b) {
        uint32_t ts = sa; sa = sb; sb = ts;
        uint32_t te = ea; ea = eb; eb = te;
        uint64_t tf = fa; fa = fb; fb = tf;
        uint64_t tm = mag_a; mag_a = mag_b; mag_b = tm;
    }

    if (mag_a == mag_b && sa != sb) {
        /* Exact cancellation under RNE always yields +0.0 */
        return u64_to_u32pair(0ULL);
    }

    int e_a = (ea == 0U) ? -1022 : ((int)ea - 1023);
    int e_b = (eb == 0U) ? -1022 : ((int)eb - 1023);
    uint64_t ma = (ea == 0U) ? fa : ((1ULL << 52) | fa);
    uint64_t mb = (eb == 0U) ? fb : ((1ULL << 52) | fb);

    int diff = e_a - e_b;
    uint64_t ma_ext = ma << 3;
    uint64_t mb_ext;
    if (diff < 3) {
        mb_ext = mb << (3 - diff);
    } else if (diff <= 55) {
        int rsh = diff - 3;
        if (rsh == 0) {
            mb_ext = mb;
        } else {
            uint64_t sticky = ((mb & ((1ULL << rsh) - 1ULL)) != 0ULL) ? 1ULL : 0ULL;
            mb_ext = (mb >> rsh) | sticky;
        }
    } else {
        mb_ext = 1ULL;
    }

    uint64_t res = (sa == sb) ? (ma_ext + mb_ext) : (ma_ext - mb_ext);
    uint64_t sign_bit = (uint64_t)sa << 63;

    int msb = 63 - __builtin_clzll(res);
    int exp = e_a + (msb - 55);
    uint64_t sig53, rem64;
    if (msb >= 52) {
        int sh = msb - 52;
        sig53 = res >> sh;
        rem64 = (sh > 0) ? (res << (64 - sh)) : 0ULL;
    } else {
        sig53 = res << (52 - msb);
        rem64 = 0ULL;
    }
    return soft_f64_round_pack(sign_bit, exp, sig53, rem64);
}
