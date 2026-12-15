#ifndef OZAKI_LIMBS_H
#define OZAKI_LIMBS_H

#include "ozaki.h"
#include <math.h>
#include <string.h>

static inline int trim_limbs(const uint16_t *a, int n) {
    while (n > 0 && a[n - 1] == 0) {
        n--;
    }
    return n;
}

static inline void limbs_mul_u16(const uint16_t *a, int na, uint16_t k, uint16_t *out, int *nout) {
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

static inline uint32_t pow2_mod_u32(uint64_t exp, uint16_t m) {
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

static inline int u64_shl_to_limbs(uint64_t val, int64_t shift, uint16_t *out_limbs, int *out_nlimbs) {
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

static inline double limbs_to_approx_f64(const uint16_t *limbs, int n) {
    if (n <= 0) return 0.0;
    int start = (n > 5) ? (n - 5) : 0;
    double v = 0.0;
    for (int i = n - 1; i >= start; i--) {
        v = v * 65536.0 + (double)limbs[i];
    }
    return ldexp(v, start * 16);
}

#endif
