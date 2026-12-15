#ifndef OZAKI_CRT_RECONSTRUCTION_METAL_H
#define OZAKI_CRT_RECONSTRUCTION_METAL_H

#include "ozaki_crt_tables.metal.h"

template <int Limbs>
struct CrtMagnitude {
    enum { word_count = (Limbs + 1) / 2 };
    uint32_t words[word_count];
    int sign;
};

template <int Word, int Limbs>
inline uint32_t crt_word(thread const CrtMagnitude<Limbs> &magnitude) {
    if constexpr (Word < CrtMagnitude<Limbs>::word_count) {
        return magnitude.words[Word];
    }
    return 0u;
}

template <int Lane>
inline uint crt_partial_lane(uint value) {
    return value;
}

template <int Lane, typename Partial>
inline uint crt_partial_lane(Partial value) {
    return value[Lane];
}

template <typename Tables, int Limb>
inline uint32_t crt_digit(uint partial, int q, thread int &carry) {
    int digit;
    if constexpr (Limb == 0) {
        digit = int(partial) - q * Tables::template modulus_limb<Limb>();
    } else {
        digit = int(partial) + carry - q * Tables::template modulus_limb<Limb>();
    }
    carry = digit >> 16;
    return uint32_t(digit) & 0xFFFFu;
}

// Carry, negation, comparison and subtraction access constant word indices.
template <typename Tables, int Lane, int Word, typename Partial>
inline void crt_reduce_words(
    thread const Partial (&partial)[Tables::limbs], int q, thread int &carry,
    thread CrtMagnitude<Tables::limbs> &magnitude)
{
    constexpr int limb = 2 * Word;
    uint32_t low = crt_digit<Tables, limb>(crt_partial_lane<Lane>(partial[limb]), q, carry);
    uint32_t high = 0u;
    if constexpr (limb + 1 < Tables::limbs) {
        high = crt_digit<Tables, limb + 1>(crt_partial_lane<Lane>(partial[limb + 1]), q, carry);
    }
    magnitude.words[Word] = low | (high << 16);
    if constexpr (Word + 1 < CrtMagnitude<Tables::limbs>::word_count) {
        crt_reduce_words<Tables, Lane, Word + 1>(partial, q, carry, magnitude);
    }
}

// Gaussian reconstruction narrows the last negation once no carry can escape.
template <typename Tables, int Word>
inline void crt_negate_magnitude(thread CrtMagnitude<Tables::limbs> &magnitude, uint64_t carry) {
    constexpr bool last = Word + 1 == CrtMagnitude<Tables::limbs>::word_count;
    if constexpr (last && Tables::gaussian) {
        magnitude.words[Word] = (~magnitude.words[Word]) + uint32_t(carry);
    } else {
        uint64_t word = uint64_t(~magnitude.words[Word]) + carry;
        magnitude.words[Word] = uint32_t(word);
        if constexpr (!last) crt_negate_magnitude<Tables, Word + 1>(magnitude, word >> 32);
    }
    if constexpr (last && Tables::limbs % 2 != 0) magnitude.words[Word] &= 0xFFFFu;
}

template <typename Tables, int Word>
inline bool crt_exceeds_half(thread const CrtMagnitude<Tables::limbs> &magnitude) {
    uint32_t word = magnitude.words[Word];
    uint32_t half_word = Tables::template half_word<Word>();
    if constexpr (Word == 0) {
        return word > half_word;
    } else {
        return (word != half_word) ? (word > half_word)
                                   : crt_exceeds_half<Tables, Word - 1>(magnitude);
    }
}

template <typename Tables, int Word>
inline void crt_subtract_magnitude(thread CrtMagnitude<Tables::limbs> &magnitude, uint64_t borrow) {
    if constexpr (Tables::gaussian && Tables::moduli == 18 && Word == 4) {
        // s=18 uses a 32-bit trailing subtraction once the last borrow is known.
        magnitude.words[Word] = Tables::template modulus_word<Word>() - magnitude.words[Word] - uint32_t(borrow);
    } else {
        uint64_t word = uint64_t(Tables::template modulus_word<Word>()) -
                        uint64_t(magnitude.words[Word]) - borrow;
        magnitude.words[Word] = uint32_t(word);
        if constexpr (Word + 1 < CrtMagnitude<Tables::limbs>::word_count) {
            crt_subtract_magnitude<Tables, Word + 1>(magnitude, word >> 63);
        }
    }
}

template <typename Tables, int Lane, typename Partial>
inline CrtMagnitude<Tables::limbs> crt_reduce(
    thread const Partial (&partial)[Tables::limbs], float approx)
{
    CrtMagnitude<Tables::limbs> magnitude;
    int q = int(floor(approx + 0.5f));
    int carry = 0;
    crt_reduce_words<Tables, Lane, 0>(partial, q, carry, magnitude);
    magnitude.sign = carry < 0;
    if (magnitude.sign) {
        crt_negate_magnitude<Tables, 0>(magnitude, 1ULL);
    }
    if (crt_exceeds_half<Tables, CrtMagnitude<Tables::limbs>::word_count - 1>(magnitude)) {
        crt_subtract_magnitude<Tables, 0>(magnitude, 0ULL);
        magnitude.sign ^= 1;
    }
    return magnitude;
}

template <typename Tables, int Limb, typename Partial>
inline void crt_accumulate_limbs(thread Partial (&partial)[Tables::limbs], Partial res, int t) {
    partial[Limb] += res * Tables::template weight<Limb>(t);
    if constexpr (Limb + 1 < Tables::limbs) {
        crt_accumulate_limbs<Tables, Limb + 1>(partial, res, t);
    }
}

template <typename Tables, typename Residue, typename Partial, typename Approx>
inline void crt_accumulate(device const Residue *remainders, size_t plane_stride, size_t index,
                           thread Partial (&partial)[Tables::limbs], thread Approx &approx) {
    #pragma unroll
    for (int t = 0; t < Tables::moduli; ++t) {
        Partial res = Partial(remainders[(size_t)t * plane_stride + index]);
        crt_accumulate_limbs<Tables, 0>(partial, res, t);
        approx = fma(Approx(res), Tables::quotient_weight(t), approx);
    }
}

#endif
