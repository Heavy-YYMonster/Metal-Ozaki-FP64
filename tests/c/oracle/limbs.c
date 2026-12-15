#include "ozaki_oracle.h"
#include "ozaki_limbs.h"

int ozaki_limbs_cmp(const uint16_t *a, int na, const uint16_t *b, int nb) {
    na = trim_limbs(a, na);
    nb = trim_limbs(b, nb);
    if (na != nb) {
        return (na < nb) ? -1 : 1;
    }
    for (int i = na - 1; i >= 0; i--) {
        if (a[i] != b[i]) {
            return (a[i] < b[i]) ? -1 : 1;
        }
    }
    return 0;
}

void ozaki_limbs_add(const uint16_t *a, int na, const uint16_t *b, int nb, uint16_t *out, int *nout) {
    int maxn = (na > nb) ? na : nb;
    uint32_t carry = 0U;
    uint16_t tmp[OZAKI_MAX_LIMBS * 2];
    int k = 0;
    for (; k < maxn && k < OZAKI_MAX_LIMBS * 2; k++) {
        uint32_t av = (k < na) ? (uint32_t)a[k] : 0U;
        uint32_t bv = (k < nb) ? (uint32_t)b[k] : 0U;
        uint32_t sum = av + bv + carry;
        tmp[k] = (uint16_t)(sum & 0xFFFFU);
        carry = sum >> 16;
    }
    if (carry != 0U && k < OZAKI_MAX_LIMBS * 2) {
        tmp[k++] = (uint16_t)carry;
    }
    int used = trim_limbs(tmp, k);
    for (int i = 0; i < used; i++) {
        out[i] = tmp[i];
    }
    *nout = used;
}

void ozaki_limbs_sub(const uint16_t *a, int na, const uint16_t *b, int nb, uint16_t *out, int *nout) {
    uint32_t borrow = 0U;
    uint16_t tmp[OZAKI_MAX_LIMBS * 2];
    int limit = (na < OZAKI_MAX_LIMBS * 2) ? na : (OZAKI_MAX_LIMBS * 2);
    if (limit < 0) limit = 0;
    for (int k = 0; k < limit; k++) {
        uint32_t av = (uint32_t)a[k];
        uint32_t bv = (k < nb) ? (uint32_t)b[k] : 0U;
        uint32_t sub = bv + borrow;
        if (av >= sub) {
            tmp[k] = (uint16_t)(av - sub);
            borrow = 0U;
        } else {
            tmp[k] = (uint16_t)((av + 0x10000U) - sub);
            borrow = 1U;
        }
    }
    int used = trim_limbs(tmp, limit);
    for (int i = 0; i < used; i++) {
        out[i] = tmp[i];
    }
    *nout = used;
}

void ozaki_limbs_mul(const uint16_t *a, int na, const uint16_t *b, int nb, uint16_t *out, int *nout) {
    na = trim_limbs(a, na);
    nb = trim_limbs(b, nb);
    if (na == 0 || nb == 0) {
        *nout = 0;
        return;
    }
    uint16_t tmp[OZAKI_MAX_LIMBS * 2];
    memset(tmp, 0, sizeof(tmp));
    int max_out = na + nb;
    if (max_out > OZAKI_MAX_LIMBS * 2) {
        max_out = OZAKI_MAX_LIMBS * 2;
    }
    for (int i = 0; i < na; i++) {
        uint32_t carry = 0U;
        uint32_t av = (uint32_t)a[i];
        for (int j = 0; j < nb && (i + j) < max_out; j++) {
            uint32_t prod = av * (uint32_t)b[j] + (uint32_t)tmp[i + j] + carry;
            tmp[i + j] = (uint16_t)(prod & 0xFFFFU);
            carry = prod >> 16;
        }
        if ((i + nb) < max_out) {
            tmp[i + nb] = (uint16_t)(tmp[i + nb] + carry);
        }
    }
    int used = trim_limbs(tmp, max_out);
    for (int i = 0; i < used; i++) {
        out[i] = tmp[i];
    }
    *nout = used;
}

void ozaki_oracle_crt_integer(
    const ozaki_moduli_table_t *tbl,
    const uint8_t *res,
    ozaki_crt_mode_t crt_mode,
    int *out_sign,
    uint16_t *out_mag,
    int *out_nmag)
{
    uint16_t Y[OZAKI_MAX_LIMBS];
    int nY = 0;
    memset(Y, 0, sizeof(Y));
    memset(out_mag, 0, (size_t)OZAKI_MAX_LIMBS * sizeof(uint16_t));

    if (crt_mode == OZAKI_CRT_EXACT_INT) {
        for (int t = 0; t < tbl->s; t++) {
            if (res[t] == 0u) continue;
            uint16_t term[OZAKI_MAX_LIMBS];
            int nterm = 0;
            limbs_mul_u16(tbl->Mi_yi_limbs[t], tbl->Mi_yi_nlimbs[t], (uint16_t)res[t], term, &nterm);
            ozaki_limbs_add(Y, nY, term, nterm, Y, &nY);
        }
        /* Reduce Y mod M by binary-weighted multiples. For a valid
         * residue vector Y < sum(m_t) * M <= 6144 * M < 2^13 * M. */
        uint16_t multM[16][OZAKI_MAX_LIMBS];
        int nMult[16];
        memcpy(multM[0], tbl->M_limbs, (size_t)tbl->M_nlimbs * sizeof(uint16_t));
        nMult[0] = tbl->M_nlimbs;
        int top_b = 0;
        while (top_b < 15 && ozaki_limbs_cmp(multM[top_b], nMult[top_b], Y, nY) < 0) {
            ozaki_limbs_add(multM[top_b], nMult[top_b], multM[top_b], nMult[top_b],
                            multM[top_b + 1], &nMult[top_b + 1]);
            top_b++;
        }
        for (int b = top_b; b >= 0; b--) {
            if (ozaki_limbs_cmp(Y, nY, multM[b], nMult[b]) >= 0) {
                ozaki_limbs_sub(Y, nY, multM[b], nMult[b], Y, &nY);
            }
        }
        if (ozaki_limbs_cmp(Y, nY, tbl->M_half_limbs, tbl->M_half_nlimbs) > 0) {
            *out_sign = 1;
            ozaki_limbs_sub(tbl->M_limbs, tbl->M_nlimbs, Y, nY, out_mag, out_nmag);
        } else {
            *out_sign = 0;
            *out_nmag = nY;
            for (int i = 0; i < nY; i++) out_mag[i] = Y[i];
        }
        if (*out_nmag == 0) *out_sign = 0;
        return;
    }

    /* Default universal exact LIMB16 CRT */
    float f_approx = 0.0f;
    for (int t = 0; t < tbl->s; t++) {
        uint8_t ct = res[t];
        if (ct == 0u) continue;
        uint16_t term[OZAKI_MAX_LIMBS];
        int nterm = 0;
        limbs_mul_u16(tbl->Mi_yi_limbs[t], tbl->Mi_yi_nlimbs[t], (uint16_t)ct, term, &nterm);
        ozaki_limbs_add(Y, nY, term, nterm, Y, &nY);
        f_approx += (float)ct * tbl->q_weight_f32[t];
    }
    int q = (int)floorf(f_approx + 0.5f);
    if (q < 0) q = 0;

    uint16_t Q[OZAKI_MAX_LIMBS];
    int nQ = 0;
    limbs_mul_u16(tbl->M_limbs, tbl->M_nlimbs, (uint16_t)q, Q, &nQ);

    int sign = 0;
    int nmag = 0;
    if (ozaki_limbs_cmp(Y, nY, Q, nQ) >= 0) {
        sign = 0;
        ozaki_limbs_sub(Y, nY, Q, nQ, out_mag, &nmag);
    } else {
        sign = 1;
        ozaki_limbs_sub(Q, nQ, Y, nY, out_mag, &nmag);
    }
    if (ozaki_limbs_cmp(out_mag, nmag, tbl->M_half_limbs, tbl->M_half_nlimbs) > 0) {
        ozaki_limbs_sub(tbl->M_limbs, tbl->M_nlimbs, out_mag, nmag, out_mag, &nmag);
        sign ^= 1;
    }
    *out_nmag = nmag;
    *out_sign = (nmag == 0) ? 0 : sign;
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
