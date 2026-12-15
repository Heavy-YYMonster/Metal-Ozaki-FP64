#include "ozaki_limbs.h"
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
