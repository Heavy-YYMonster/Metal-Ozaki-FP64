#ifndef OZAKI_CRT_WORDS_METAL_H
#define OZAKI_CRT_WORDS_METAL_H

inline int clamp_f64_scale(int64_t s64) {
    if (s64 > 4096LL) return 4096;
    if (s64 < -4096LL) return -4096;
    return (int)s64;
}

// The top three words retain the significand, guard and sticky bits.
// All lower words only contribute to sticky. An exactly zero integer has
// sign +0, while a nonzero magnitude underflowing to zero keeps its sign.
inline uint2 round_crt_words(
    int sign, int top_word, uint32_t hi32, uint32_t mid32, uint32_t lo32, uint32_t tail_or,
    int exp2_scale)
{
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

// Select the significand window before rounding so each four-lane kernel
// keeps a single RNE body instead of duplicating it per highest-word branch.
template <int Words>
inline uint2 pack_crt_words(int sign, int scale, uint w0, uint w1, uint w2,
                            uint w3 = 0, uint w4 = 0, uint w5 = 0, uint w6 = 0, uint w7 = 0) {
    static_assert(Words >= 3 && Words <= 8, "unsupported CRT width");
    int top;
    uint hi, mid, lo, tail;
    if (Words >= 8 && w7)      { top = 7; hi = w7; mid = w6; lo = w5; tail = w4 | w3 | w2 | w1 | w0; }
    else if (Words >= 7 && w6) { top = 6; hi = w6; mid = w5; lo = w4; tail = w3 | w2 | w1 | w0; }
    else if (Words >= 6 && w5) { top = 5; hi = w5; mid = w4; lo = w3; tail = w2 | w1 | w0; }
    else if (Words >= 5 && w4) { top = 4; hi = w4; mid = w3; lo = w2; tail = w1 | w0; }
    else if (Words >= 4 && w3) { top = 3; hi = w3; mid = w2; lo = w1; tail = w0; }
    else if (w2)               { top = 2; hi = w2; mid = w1; lo = w0; tail = 0u; }
    else if (w1)               { top = 1; hi = w1; mid = w0; lo = 0u; tail = 0u; }
    else if (w0)               { top = 0; hi = w0; mid = 0u; lo = 0u; tail = 0u; }
    else return pack_f64_u2(0, 0, 0ULL);
    return round_crt_words(sign, top, hi, mid, lo, tail, scale);
}

inline uint2 u32x3_to_f64_rne_u2(int sign, uint w0, uint w1, uint w2, int scale) {
    return pack_crt_words<3>(sign, scale, w0, w1, w2);
}

inline uint2 u32x4_to_f64_rne_u2(int sign, uint w0, uint w1, uint w2, uint w3, int scale) {
    return pack_crt_words<4>(sign, scale, w0, w1, w2, w3);
}

inline uint2 u32x5_to_f64_rne_u2(int sign, uint w0, uint w1, uint w2, uint w3, uint w4, int scale) {
    return pack_crt_words<5>(sign, scale, w0, w1, w2, w3, w4);
}

inline uint2 u32x6_to_f64_rne_u2(int sign, uint w0, uint w1, uint w2, uint w3, uint w4, uint w5, int scale) {
    return pack_crt_words<6>(sign, scale, w0, w1, w2, w3, w4, w5);
}

inline uint2 u32x7_to_f64_rne_u2(int sign, uint w0, uint w1, uint w2, uint w3, uint w4, uint w5, uint w6, int scale) {
    return pack_crt_words<7>(sign, scale, w0, w1, w2, w3, w4, w5, w6);
}

inline uint2 u32x8_to_f64_rne_u2(int sign, uint w0, uint w1, uint w2, uint w3, uint w4, uint w5, uint w6, uint w7, int scale) {
    return pack_crt_words<8>(sign, scale, w0, w1, w2, w3, w4, w5, w6, w7);
}

#endif
