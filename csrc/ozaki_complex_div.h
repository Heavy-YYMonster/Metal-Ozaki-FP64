#ifndef OZAKI_COMPLEX_DIV_H
#define OZAKI_COMPLEX_DIV_H

#include "ozaki_zgemm.h"
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/* Keep each dot product's exponent separately. Scaling an entire complex
 * number to unit norm can erase its smaller component before division. */
typedef struct { double hi, lo; int exp; } ozaki_scaled_dot;

static inline ozaki_scaled_dot ozaki_dot2(double a, double b, double c, double d) {
    int ea, eb, ec, ed;
    a = frexp(a, &ea);
    b = frexp(b, &eb);
    c = frexp(c, &ec);
    d = frexp(d, &ed);
    int e = ea + eb, f = ec + ed;
    if (a == 0 || b == 0) e = f;
    if (c == 0 || d == 0) f = e;
    const int scale = e > f ? e : f;
    a = scalbn(a, e - scale);
    c = scalbn(c, f - scale);
    const double p = a * b, q = c * d;
    const double sum = p + q;
    const double tail = fabs(p) >= fabs(q) ? (p - sum) + q : (q - sum) + p;
    // Keep the product errors even when the two rounded products cancel.
    const double err = tail + (fma(a, b, -p) + fma(c, d, -q));
    const double hi = sum + err;
    const ozaki_scaled_dot result = {hi, (sum - hi) + err, scale};
    return result;
}

// Each binary64 factor is a significand times 2^e with -1074 <= e <= 971.
// Scaling a square by the first subnormal midpoint gives a base of -3223.
// The highest product piece starts at bin 80 and can touch bin 82.
enum { OZAKI_DYADIC_BASE = -3223, OZAKI_DYADIC_BINS = 83 };

typedef struct { uint64_t sig; int exp; bool neg; } ozaki_dyadic;

static inline ozaki_dyadic ozaki_decode_dyadic(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    const int field = (int)((bits >> 52) & 0x7ff);
    const uint64_t frac = bits & UINT64_C(0x000fffffffffffff);
    const ozaki_dyadic result = {
        frac | (field ? UINT64_C(1) << 52 : 0), (field ? field : 1) - 1075, (bits >> 63) != 0
    };
    return result;
}

static inline void ozaki_dyadic_add(__int128 *bins, __uint128_t product, int exp, bool neg) {
    const int bit = exp - OZAKI_DYADIC_BASE;
    const int index = bit / 64, offset = bit % 64;
    const __uint128_t low = product << offset;
    const uint64_t high = offset ? (uint64_t)(product >> (128 - offset)) : 0;
    const int sign = neg ? -1 : 1;
    bins[index] += (__int128)sign * (uint64_t)low;
    bins[index + 1] += (__int128)sign * (uint64_t)(low >> 64);
    bins[index + 2] += (__int128)sign * high;
}

static inline int ozaki_dyadic_sign(const __int128 *bins) {
    __int128 carry = 0;
    bool nonzero = false;
    for (int i = 0; i < OZAKI_DYADIC_BINS; ++i) {
        const __int128 sum = bins[i] + carry;
        const uint64_t low = (uint64_t)sum;
        nonzero |= low != 0;
        // Keep a nonnegative limb, including when the carry is negative.
        carry = (sum - low) / ((__int128)1 << 64);
    }
    return carry < 0 ? -1 : (carry != 0 || nonzero);
}

static inline void ozaki_dyadic_subtract_square(__int128 *bins, ozaki_dyadic x,
                                                uint64_t multiplier, int exp) {
    const __uint128_t square = (__uint128_t)x.sig * x.sig;
    const int scale = 2 * x.exp + exp;
    // Multiplying a 106-bit square by the midpoint significand can exceed 128 bits.
    ozaki_dyadic_add(bins, (__uint128_t)(uint64_t)square * multiplier, scale, true);
    ozaki_dyadic_add(bins, (square >> 64) * multiplier, scale + 64, true);
}

static __attribute__((noinline, cold)) int ozaki_compare_ratio_midpoint(
    double a, double b, double c, double d, bool neg, int shift,
    uint64_t midpoint_sig, int midpoint_exp) {
    const ozaki_dyadic da = ozaki_decode_dyadic(a), db = ozaki_decode_dyadic(b);
    const ozaki_dyadic dc = ozaki_decode_dyadic(c), dd = ozaki_decode_dyadic(d);
    __int128 bins[OZAKI_DYADIC_BINS] = {0};
    // Compare signed (a*b + c*d) * 2^shift with midpoint * (b*b + d*d).
    ozaki_dyadic_add(bins, (__uint128_t)da.sig * db.sig, da.exp + db.exp + shift, da.neg ^ db.neg ^ neg);
    ozaki_dyadic_add(bins, (__uint128_t)dc.sig * dd.sig, dc.exp + dd.exp + shift, dc.neg ^ dd.neg ^ neg);
    ozaki_dyadic_subtract_square(bins, db, midpoint_sig, midpoint_exp);
    ozaki_dyadic_subtract_square(bins, dd, midpoint_sig, midpoint_exp);
    return ozaki_dyadic_sign(bins);
}

static __attribute__((noinline, cold)) int ozaki_round_overflow_edge(
    double a, double b, double c, double d, bool neg) {
    // Starting at 2^1024 (which overflows), visit adjacent representable
    // values in descending order. Include one neighbor below the guard.
    for (int step = 0; step <= 3; ++step) {
        const uint64_t midpoint_sig = (UINT64_C(1) << 54) - (uint64_t)(2 * step + 1);
        const int cmp = ozaki_compare_ratio_midpoint(a, b, c, d, neg, -1024, midpoint_sig, -54);
        if (cmp > 0 || (cmp == 0 && step % 2 == 0)) return step;
    }
    return -1;
}

static inline double ozaki_scaled_ratio(double a, double b, double c, double d,
                                        ozaki_scaled_dot den) {
    const ozaki_scaled_dot n = ozaki_dot2(a, b, c, d);
    const double q = n.hi / den.hi;
    const double r = fma(-q, den.hi, n.hi) + (n.lo - q * den.lo);
    const double value = q + r / den.hi;
    const int shift = n.exp - den.exp;
    // The scaled ratio is at most 8. Check its first overflowing value
    // and the two adjacent finite values before scaling.
    if (shift >= DBL_MAX_EXP - 3) {
        int exp;
        const double frac = fabs(frexp(value, &exp));
        const int result_exp = shift + exp;
        if ((result_exp == DBL_MAX_EXP && frac >= 0x1.ffffffffffffep-1) ||
            (result_exp == DBL_MAX_EXP + 1 && frac == 0.5)) {
            const int step = ozaki_round_overflow_edge(a, b, c, d, signbit(value));
            if (step >= 0)
                return scalbn(copysign(1 - step * 0x1p-53, value), DBL_MAX_EXP);
        }
    }
    const double result = scalbn(value, shift);
    // A rounded mantissa can land exactly halfway between subnormals.
    // Compare with that midpoint before rounding. The original components
    // can differ from a tie even when the scaled division error is zero.
    if (fabs(result) <= DBL_MIN && value != 0) {
        const double units = scalbn(value, shift + 1074);
        if (fabs(units - trunc(units)) == 0.5) {
            const double mag = fabs(units);
            const int cmp = ozaki_compare_ratio_midpoint(a, b, c, d, signbit(value), 0,
                                                        (uint64_t)(2 * mag), -1075);
            if (cmp != 0)
                return copysign(scalbn(cmp > 0 ? ceil(mag) : floor(mag), -1074), value);
        }
    }
    return result;
}

// For reciprocal multiplication a nonzero inverse component can be as
// small as 2^(-3*224-1). Its product with another in-range component
// remains normal. A zero component is safe and very common.
#define OZAKI_DIV_MIN 0x1p-224
#define OZAKI_DIV_MAX 0x1p224

static inline bool ozaki_wide_component(double x) {
    const double m = fabs(x);
    return m > OZAKI_DIV_MAX || (m != 0 && m < OZAKI_DIV_MIN);
}

static inline ozaki_complex64_t ozaki_smith_div(ozaki_complex64_t a, ozaki_complex64_t b) {
    const double ar = a.re, ai = a.im, br = b.re, bi = b.im;
    if (fabs(br) >= fabs(bi)) {
        const double r = bi / br;
        const double d = br + bi * r;
        const ozaki_complex64_t result = {(ar + ai * r) / d, (ai - ar * r) / d};
        return result;
    }
    const double r = br / bi;
    const double d = bi + br * r;
    const ozaki_complex64_t result = {(ar * r + ai) / d, (ai * r - ar) / d};
    return result;
}

static inline ozaki_complex64_t ozaki_z_div(ozaki_complex64_t a, ozaki_complex64_t b) {
    const double ar = a.re, ai = a.im, br = b.re, bi = b.im;
    if ((ozaki_wide_component(ar) || ozaki_wide_component(ai) ||
         ozaki_wide_component(br) || ozaki_wide_component(bi)) &&
        isfinite(ar) && isfinite(ai) && isfinite(br) && isfinite(bi) && (br != 0 || bi != 0)) {
        const ozaki_scaled_dot den = ozaki_dot2(br, br, bi, bi);
        const ozaki_complex64_t result = {
            ozaki_scaled_ratio(ar, br, ai, bi, den),
            ozaki_scaled_ratio(ai, br, -ar, bi, den)
        };
        return result;
    }
    return ozaki_smith_div(a, b);
}

#endif
