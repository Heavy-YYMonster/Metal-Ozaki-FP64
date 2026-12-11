#include "ozaki.h"

#include <math.h>
#include <string.h>

/* Pairwise coprime moduli <= 256:
 * First 16 match Eq.(19) of Ozaki, Uchino, Imamura (arXiv:2504.08009v2).
 * Extended up to s = 24 with the next largest primes pairwise coprime to 1..16. */
static const uint16_t kStandardModuli[OZAKI_MAX_MODULI] = {
    256, 255, 253, 251, 247, 239, 233, 229,
    227, 223, 217, 211, 199, 197, 193, 191,
    181, 179, 173, 167, 163, 157, 151, 149
};

static uint32_t gcd_u32(uint32_t a, uint32_t b) {
    while (b != 0U) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static uint16_t modinv_u32(uint32_t a, uint32_t m) {
    int64_t t = 0, newt = 1;
    int64_t r = (int64_t)m, newr = (int64_t)(a % m);
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp_t = t - q * newt;
        t = newt;
        newt = tmp_t;
        int64_t tmp_r = r - q * newr;
        r = newr;
        newr = tmp_r;
    }
    if (r != 1) {
        return 0;
    }
    if (t < 0) {
        t += (int64_t)m;
    }
    return (uint16_t)t;
}

static int trim_limbs(const uint16_t *a, int n) {
    while (n > 0 && a[n - 1] == 0) {
        n--;
    }
    return n;
}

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

static void limbs_mul_u16(const uint16_t *a, int na, uint16_t k, uint16_t *out, int *nout) {
    if (na == 0 || k == 0) {
        *nout = 0;
        return;
    }
    uint16_t tmp[OZAKI_MAX_LIMBS];
    uint32_t carry = 0U;
    int i = 0;
    for (; i < na && i < OZAKI_MAX_LIMBS; i++) {
        uint32_t prod = (uint32_t)a[i] * (uint32_t)k + carry;
        tmp[i] = (uint16_t)(prod & 0xFFFFU);
        carry = prod >> 16;
    }
    if (carry != 0U && i < OZAKI_MAX_LIMBS) {
        tmp[i++] = (uint16_t)carry;
    }
    int used = trim_limbs(tmp, i);
    for (int j = 0; j < used; j++) {
        out[j] = tmp[j];
    }
    *nout = used;
}

static void limbs_divmod_u16(const uint16_t *a, int na, uint16_t d, uint16_t *q, int *nq, uint16_t *rem_out) {
    uint16_t tmp[OZAKI_MAX_LIMBS];
    uint32_t rem = 0U;
    for (int i = na - 1; i >= 0; i--) {
        uint32_t cur = (rem << 16) | (uint32_t)a[i];
        tmp[i] = (uint16_t)(cur / d);
        rem = cur % d;
    }
    int used = trim_limbs(tmp, na);
    if (q != NULL && nq != NULL) {
        for (int i = 0; i < used; i++) {
            q[i] = tmp[i];
        }
        *nq = used;
    }
    if (rem_out != NULL) {
        *rem_out = (uint16_t)rem;
    }
}

static void compute_fixed_mod1_weight(uint32_t y, uint32_t m, int words, uint32_t *out) {
    uint32_t rem = y % m;
    for (int i = words - 1; i >= 0; i--) {
        uint64_t num = ((uint64_t)rem) << 32;
        out[i] = (uint32_t)(num / m);
        rem = (uint32_t)(num % m);
    }
    /* Round to nearest: if 2 * rem >= m, add 1 mod 2^(32*words) */
    if ((uint64_t)rem * 2ULL >= (uint64_t)m) {
        uint64_t carry = 1ULL;
        for (int i = 0; i < words; i++) {
            uint64_t v = (uint64_t)out[i] + carry;
            out[i] = (uint32_t)(v & 0xFFFFFFFFULL);
            carry = v >> 32;
        }
    }
}

int ozaki_check_pairwise_coprime(int s, const uint16_t *moduli) {
    if (s <= 0 || s > OZAKI_MAX_MODULI || moduli == NULL) {
        return 0;
    }
    for (int i = 0; i < s; i++) {
        if (moduli[i] < 2U || moduli[i] > 256U) {
            return 0;
        }
        for (int j = i + 1; j < s; j++) {
            if (gcd_u32(moduli[i], moduli[j]) != 1U) {
                return 0;
            }
        }
    }
    return 1;
}

int ozaki_init_custom_moduli_table(int s, const uint16_t *moduli, ozaki_moduli_table_t *out) {
    if (out == NULL || !ozaki_check_pairwise_coprime(s, moduli)) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->s = s;
    out->custom = 1;
    out->M_limbs[0] = 1;
    out->M_nlimbs = 1;
    out->log2_M = 0.0;

    for (int i = 0; i < s; i++) {
        out->m[i] = moduli[i];
        limbs_mul_u16(out->M_limbs, out->M_nlimbs, moduli[i], out->M_limbs, &out->M_nlimbs);
        out->log2_M += log2((double)moduli[i]);
        out->inv_m_f32[i] = (float)(1.0 / (double)moduli[i]);
        out->barrett_recip[i] = ((1ULL << 32) + (uint64_t)moduli[i] - 1ULL) / (uint64_t)moduli[i];
    }

    uint16_t half_rem = 0;
    limbs_divmod_u16(out->M_limbs, out->M_nlimbs, 2U, out->M_half_limbs, &out->M_half_nlimbs, &half_rem);

    for (int i = 0; i < s; i++) {
        uint16_t Mi_limbs[OZAKI_MAX_LIMBS];
        int Mi_nlimbs = 0;
        uint16_t check_rem = 0;
        limbs_divmod_u16(out->M_limbs, out->M_nlimbs, out->m[i], Mi_limbs, &Mi_nlimbs, &check_rem);
        if (check_rem != 0U) {
            return -2;
        }

        uint16_t Mi_mod_mi = 0;
        limbs_divmod_u16(Mi_limbs, Mi_nlimbs, out->m[i], NULL, NULL, &Mi_mod_mi);

        uint16_t yi = modinv_u32(Mi_mod_mi, out->m[i]);
        if (yi == 0U) {
            return -3;
        }
        out->y_inv[i] = yi;

        limbs_mul_u16(Mi_limbs, Mi_nlimbs, yi, out->Mi_yi_limbs[i], &out->Mi_yi_nlimbs[i]);

        double w_exact = (double)yi / (double)out->m[i];
        out->q_weight_f32[i] = (float)w_exact;

        float hi = (float)w_exact;
        float lo = (float)(w_exact - (double)hi);
        out->df32_w_hi[i] = hi;
        out->df32_w_lo[i] = lo;

        compute_fixed_mod1_weight(yi, out->m[i], 3, out->fixed96_w[i]);
        compute_fixed_mod1_weight(yi, out->m[i], 4, out->fixed128_w[i]);
    }
    return 0;
}

int ozaki_init_moduli_table(int s, ozaki_moduli_table_t *out) {
    if (s < 1 || s > OZAKI_MAX_MODULI || out == NULL) {
        return -1;
    }
    int rc = ozaki_init_custom_moduli_table(s, kStandardModuli, out);
    if (rc == 0) {
        out->custom = 0;
    }
    return rc;
}

int ozaki_fixed_mod1_is_exact_safe(const ozaki_moduli_table_t *tbl, int words) {
    if (!tbl || (words != 3 && words != 4) || tbl->s <= 0 || tbl->s > OZAKI_MAX_MODULI) {
        return 0;
    }
    uint32_t sum_m1 = 0U;
    for (int t = 0; t < tbl->s; t++) {
        if (tbl->m[t] > 1U) {
            sum_m1 += (uint32_t)(tbl->m[t] - 1U);
        }
    }
    uint16_t sum_limbs[2] = {(uint16_t)(sum_m1 & 0xFFFFU), (uint16_t)(sum_m1 >> 16)};
    int n_sum = (sum_limbs[1] != 0U) ? 2 : ((sum_limbs[0] != 0U) ? 1 : 0);
    if (n_sum == 0 || tbl->M_nlimbs == 0) {
        return 1;
    }
    uint16_t bound[OZAKI_MAX_LIMBS * 2];
    int n_bound = 0;
    ozaki_limbs_mul(tbl->M_limbs, tbl->M_nlimbs, sum_limbs, n_sum, bound, &n_bound);
    /* Exact integer recovery requires M * sum_t(m_t - 1) < 2^(32 * words),
     * equivalently bit-width <= 32 * words (<= 2 * words base-2^16 limbs). */
    return (n_bound <= words * 2) ? 1 : 0;
}

uint8_t ozaki_barrett_mod_i32(int32_t x, uint16_t m, uint64_t recip) {
    uint32_t u = (x < 0) ? (uint32_t)(-(int64_t)x) : (uint32_t)x;
    uint32_t r;
    if (m == 256U) {
        r = u & 255U;
    } else {
        uint32_t q = (uint32_t)(((uint64_t)u * recip) >> 32);
        int64_t rem = (int64_t)u - (int64_t)q * (int64_t)m;
        if (rem < 0) {
            rem += (int64_t)m;
        }
        if (rem >= (int64_t)m) {
            rem -= (int64_t)m;
        }
        r = (uint32_t)rem;
    }
    if (x < 0 && r != 0U) {
        r = (uint32_t)m - r;
    }
    return (uint8_t)r;
}

int8_t ozaki_center_mod_u8(uint8_t r, uint16_t m) {
    uint32_t half_ceil = ((uint32_t)m + 1U) >> 1;
    if ((uint32_t)r >= half_ceil) {
        int32_t c = (int32_t)r - (int32_t)m;
        return (int8_t)c;
    }
    return (int8_t)r;
}
