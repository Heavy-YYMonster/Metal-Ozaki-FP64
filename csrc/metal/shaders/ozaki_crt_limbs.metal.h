#ifndef OZAKI_CRT_LIMBS_METAL_H
#define OZAKI_CRT_LIMBS_METAL_H

inline int trim_limbs(thread const uint16_t *a, int n) {
    while (n > 0 && a[n - 1] == 0u) {
        n--;
    }
    return n;
}

inline int limbs_cmp(thread const uint16_t *a, int na, constant const uint16_t *b, int nb) {
    na = trim_limbs(a, na);
    while (nb > 0 && b[nb - 1] == 0u) nb--;
    if (na != nb) return (na < nb) ? -1 : 1;
    for (int i = na - 1; i >= 0; i--) {
        if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
    }
    return 0;
}

inline int limbs_cmp_tt(thread const uint16_t *a, int na, thread const uint16_t *b, int nb) {
    na = trim_limbs(a, na);
    nb = trim_limbs(b, nb);
    if (na != nb) return (na < nb) ? -1 : 1;
    for (int i = na - 1; i >= 0; i--) {
        if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
    }
    return 0;
}

inline void limbs_sub_tt(thread const uint16_t *a, int na, thread const uint16_t *b, int nb,
                         thread uint16_t *out, thread int *nout) {
    uint borrow = 0u;
    for (int k = 0; k < na; k++) {
        uint av = (uint)a[k];
        uint bv = (k < nb) ? (uint)b[k] : 0u;
        uint sub = bv + borrow;
        if (av >= sub) {
            out[k] = (uint16_t)(av - sub);
            borrow = 0u;
        } else {
            out[k] = (uint16_t)((av + 0x10000u) - sub);
            borrow = 1u;
        }
    }
    *nout = trim_limbs(out, na);
}

inline void limbs_sub_ct(constant const uint16_t *a, int na, thread const uint16_t *b, int nb,
                         thread uint16_t *out, thread int *nout) {
    uint borrow = 0u;
    for (int k = 0; k < na; k++) {
        uint av = (uint)a[k];
        uint bv = (k < nb) ? (uint)b[k] : 0u;
        uint sub = bv + borrow;
        if (av >= sub) {
            out[k] = (uint16_t)(av - sub);
            borrow = 0u;
        } else {
            out[k] = (uint16_t)((av + 0x10000u) - sub);
            borrow = 1u;
        }
    }
    *nout = trim_limbs(out, na);
}

inline uint get_limb_bit(thread const uint16_t *limbs, int nlimbs, int bit_idx) {
    if (bit_idx < 0) return 0u;
    int li = bit_idx >> 4;
    if (li >= nlimbs) return 0u;
    return ((uint)limbs[li] >> (bit_idx & 15)) & 1u;
}

inline uint any_low_bit(thread const uint16_t *limbs, int nlimbs, int hi_bit_inclusive) {
    if (hi_bit_inclusive < 0) return 0u;
    int full_limbs = (hi_bit_inclusive + 1) >> 4;
    int rem_bits = (hi_bit_inclusive + 1) & 15;
    int limit = (full_limbs < nlimbs) ? full_limbs : nlimbs;
    for (int i = 0; i < limit; i++) {
        if (limbs[i] != 0u) return 1u;
    }
    if (rem_bits > 0 && full_limbs < nlimbs) {
        uint16_t mask = (uint16_t)((1u << rem_bits) - 1u);
        if ((limbs[full_limbs] & mask) != 0u) return 1u;
    }
    return 0u;
}

// RNE requests 1..53 bits between zero and the most significant set bit.
inline uint64_t extract_bits_range(thread const uint16_t *limbs, int lo_bit, int hi_bit) {
    int first = lo_bit >> 4;
    int offset = lo_bit & 15;
    uint64_t bits = uint64_t(limbs[first]) >> offset;
    int last = hi_bit >> 4;
    for (int k = first + 1; k <= last; ++k) {
        bits |= uint64_t(limbs[k]) << (((k - first) << 4) - offset);
    }
    return bits & ((1ULL << (hi_bit - lo_bit + 1)) - 1ULL);
}

#include "ozaki_soft_f64.metal.h"

inline uint2 limbs_to_f64_rne_u2(int sign, thread const uint16_t *limbs, int nlimbs, int exp2_scale) {
    int top = nlimbs - 1;
    while (top >= 0 && limbs[top] == 0u) top--;
    if (top < 0) return pack_f64_u2(0, 0, 0ULL);

    int top_bit = 31 - (int)clz((uint)limbs[top]);
    int msb_bit = top * 16 + top_bit;
    int E = msb_bit + exp2_scale;

    if (E >= 1024) return pack_f64_u2(sign, 1024, 0ULL);

    if (E >= -1022) {
        int rshift = msb_bit - 52;
        uint64_t sig53 = 0ULL;
        if (rshift <= 0) {
            sig53 = extract_bits_range(limbs, 0, msb_bit) << (-rshift);
        } else {
            sig53 = extract_bits_range(limbs, rshift, msb_bit);
            uint guard = get_limb_bit(limbs, top + 1, rshift - 1);
            uint sticky = any_low_bit(limbs, top + 1, rshift - 2);
            if (guard != 0u && (sticky != 0u || (sig53 & 1ULL) != 0ULL)) {
                sig53++;
                if (sig53 == (1ULL << 53)) {
                    sig53 >>= 1;
                    E++;
                }
            }
        }
        return pack_f64_u2(sign, E, sig53);
    }

    int rshift = -1074 - exp2_scale;
    if (rshift > msb_bit + 1) return pack_f64_u2(sign, 0, 0ULL);
    if (rshift == msb_bit + 1) {
        uint sticky = any_low_bit(limbs, top + 1, msb_bit - 1);
        return (sticky != 0u) ? pack_f64_u2(sign, -1022, 1ULL) : pack_f64_u2(sign, 0, 0ULL);
    }
    uint64_t sig = 0ULL;
    if (rshift <= 0) {
        sig = extract_bits_range(limbs, 0, msb_bit) << (-rshift);
    } else {
        sig = extract_bits_range(limbs, rshift, msb_bit);
        uint guard = get_limb_bit(limbs, top + 1, rshift - 1);
        uint sticky = any_low_bit(limbs, top + 1, rshift - 2);
        if (guard != 0u && (sticky != 0u || (sig & 1ULL) != 0ULL)) {
            sig++;
        }
    }
    return pack_f64_u2(sign, -1022, sig);
}

#endif
