#include "ozaki_shader_test.h"
#include "oracle/ozaki_oracle.h"

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <utility>

using namespace shader_test;

/* Host-side ABI layout invariants matching MSL static_asserts in ozaki_crt.metal. */
static_assert(sizeof(ozaki_mtl_crt_params_t) == 2232, "ozaki_mtl_crt_params_t size mismatch");
static_assert(sizeof(ozaki_mtl_crt_epilogue_t) == 48, "ozaki_mtl_crt_epilogue_t size mismatch");
static_assert(offsetof(ozaki_mtl_crt_epilogue_t, alpha_kind) == 0);
static_assert(offsetof(ozaki_mtl_crt_epilogue_t, alpha_sign) == 4);
static_assert(offsetof(ozaki_mtl_crt_epilogue_t, alpha_exp2) == 8);
static_assert(offsetof(ozaki_mtl_crt_epilogue_t, alpha_nlimbs) == 12);
static_assert(offsetof(ozaki_mtl_crt_epilogue_t, alpha_limbs) == 16);
static_assert(offsetof(ozaki_mtl_crt_epilogue_t, beta_kind) == 24);
static_assert(offsetof(ozaki_mtl_crt_epilogue_t, pad0) == 28);
static_assert(offsetof(ozaki_mtl_crt_epilogue_t, beta_lo) == 32);
static_assert(offsetof(ozaki_mtl_crt_epilogue_t, beta_hi) == 36);
static_assert(offsetof(ozaki_mtl_crt_epilogue_t, c_row_stride) == 40);
static_assert(offsetof(ozaki_mtl_crt_epilogue_t, c_col_stride) == 44);

struct soft_f64_probe_case {
    uint32_t a_lo;
    uint32_t a_hi;
    uint32_t b_lo;
    uint32_t b_hi;
};

struct soft_f64_probe_result {
    uint32_t mul_lo;
    uint32_t mul_hi;
    uint32_t add_lo;
    uint32_t add_hi;
};

static_assert(sizeof(soft_f64_probe_case) == 16);
static_assert(sizeof(soft_f64_probe_result) == 16);

/* Execute live native ARM64 IEEE-754 double instructions (no constant folding). */
__attribute__((noinline))
static uint64_t native_f64_mul_bits(uint64_t a_bits, uint64_t b_bits) {
    volatile double a = u64_to_f64(a_bits);
    volatile double b = u64_to_f64(b_bits);
    volatile double c = a * b;
    double res = c;
    return f64_to_u64(res);
}

__attribute__((noinline))
static uint64_t native_f64_add_bits(uint64_t a_bits, uint64_t b_bits) {
    volatile double a = u64_to_f64(a_bits);
    volatile double b = u64_to_f64(b_bits);
    volatile double c = a + b;
    double res = c;
    return f64_to_u64(res);
}

static uint64_t make_f64_bits(uint64_t sign, uint64_t bexp, uint64_t frac) {
    return ((sign & 1ULL) << 63) | ((bexp & 0x7FFULL) << 52) | (frac & 0x000FFFFFFFFFFFFFULL);
}

/* Independent host-side alpha decomposition matching ozaki_mtl_crt_epilogue_t. */
static ozaki_mtl_crt_epilogue_t make_epilogue(
    double alpha, double beta, uint32_t row_stride, uint32_t col_stride, bool force_general_beta = false)
{
    ozaki_mtl_crt_epilogue_t ep = {};
    ep.c_row_stride = row_stride;
    ep.c_col_stride = col_stride;

    const uint64_t abits = f64_to_u64(alpha);
    const int asign = (int)(abits >> 63);
    const int abexp = (int)((abits >> 52) & 0x7FFULL);
    const uint64_t afrac = abits & 0x000FFFFFFFFFFFFFULL;
    ep.alpha_sign = asign;
    uint64_t sig = abexp ? (1ULL << 52) | afrac : afrac;
    if (sig) {
        const int tz = __builtin_ctzll(sig);
        sig >>= tz;
        ep.alpha_exp2 = (abexp ? abexp - 1075 : -1074) + tz;
        if (sig != 1) ep.alpha_kind = 3;
        else ep.alpha_kind = (asign == 0 && ep.alpha_exp2 == 0) ? 1 : 2;
        while (sig) {
            ep.alpha_limbs[ep.alpha_nlimbs++] = (uint16_t)sig;
            sig >>= 16;
        }
    }

    const uint64_t bbits = f64_to_u64(beta);
    ep.beta_lo = (uint32_t)bbits;
    ep.beta_hi = (uint32_t)(bbits >> 32);
    ep.beta_kind = 3;
    if (!force_general_beta) {
        if (beta == 0.0) ep.beta_kind = 0;
        else if (beta == 1.0) ep.beta_kind = 1;
        else if (beta == -1.0) ep.beta_kind = 2;
    }
    return ep;
}

static int trim_host_limbs(const uint16_t *limbs, int n) {
    while (n > 0 && limbs[n - 1] == 0u) --n;
    return n;
}

static uint64_t expected_alpha_mul_f64_bits(
    int z_sign, const uint16_t *mag, int nmag, int scale, const ozaki_mtl_crt_epilogue_t &ep)
{
    nmag = trim_host_limbs(mag, nmag);
    if (nmag == 0 || ep.alpha_kind == 0) {
        return 0ULL;
    }
    int res_sign = (ep.alpha_kind == 1) ? (z_sign & 1) : ((z_sign ^ ep.alpha_sign) & 1);
    int64_t s64 = (ep.alpha_kind == 1) ? (int64_t)scale : ((int64_t)scale + (int64_t)ep.alpha_exp2);
    int clamped = (s64 > 4096LL) ? 4096 : ((s64 < -4096LL) ? -4096 : (int)s64);

    if (ep.alpha_kind == 1 || ep.alpha_kind == 2) {
        ozaki_u32pair_t p = ozaki_limbs_to_f64_rne(res_sign, mag, nmag, clamped);
        return ((uint64_t)p.hi << 32) | (uint64_t)p.lo;
    }

    std::vector<uint16_t> prod((size_t)(nmag + ep.alpha_nlimbs), 0u);
    for (int j = 0; j < ep.alpha_nlimbs; ++j) {
        uint32_t carry = 0u;
        for (int i = 0; i < nmag; ++i) {
            uint32_t v = (uint32_t)prod[(size_t)(i + j)] + (uint32_t)mag[i] * (uint32_t)ep.alpha_limbs[j] + carry;
            prod[(size_t)(i + j)] = (uint16_t)(v & 0xFFFFu);
            carry = v >> 16;
        }
        prod[(size_t)(nmag + j)] = (uint16_t)carry;
    }
    int nprod = trim_host_limbs(prod.data(), (int)prod.size());
    ozaki_u32pair_t p = ozaki_limbs_to_f64_rne(res_sign, prod.data(), nprod, clamped);
    return ((uint64_t)p.hi << 32) | (uint64_t)p.lo;
}

static uint64_t expected_epilogue_f64_bits(
    int z_sign, const uint16_t *mag, int nmag, int scale, uint64_t c_old_bits,
    const ozaki_mtl_crt_epilogue_t &ep)
{
    uint64_t p_bits = expected_alpha_mul_f64_bits(z_sign, mag, nmag, scale, ep);
    if (ep.beta_kind == 0) {
        return p_bits;
    }
    if (ep.beta_kind == 1) {
        return native_f64_add_bits(p_bits, c_old_bits);
    }
    if (ep.beta_kind == 2) {
        return native_f64_add_bits(p_bits, c_old_bits ^ 0x8000000000000000ULL);
    }
    uint64_t beta_bits = ((uint64_t)ep.beta_hi << 32) | (uint64_t)ep.beta_lo;
    uint64_t d_bits = native_f64_mul_bits(beta_bits, c_old_bits);
    return native_f64_add_bits(p_bits, d_bits);
}

// Keep edge cases and randomized samples separate. Every pair exercises both
// operations and is compared bit-for-bit, including signed zeros and NaN payloads.
struct SoftPairs {
    std::vector<soft_f64_probe_case> cases;

    void add_pair(uint64_t a, uint64_t b) {
        cases.push_back({(uint32_t)a, (uint32_t)(a >> 32), (uint32_t)b, (uint32_t)(b >> 32)});
    }
    void special_values();
    void addition_boundaries();
    void multiplication_boundaries();
    void random_pairs();
};

void SoftPairs::special_values() {
    const uint64_t palette[] = {
        0x0000000000000000ULL, /* +0.0 */
        0x8000000000000000ULL, /* -0.0 */
        0x0000000000000001ULL, /* +min subnormal (2^-1074) */
        0x8000000000000001ULL, /* -min subnormal */
        0x0000000000000002ULL,
        0x0000000000000003ULL,
        0x0008000000000000ULL, /* 2^-1023 */
        0x8008000000000000ULL,
        0x000FFFFFFFFFFFFEULL,
        0x000FFFFFFFFFFFFFULL, /* +max subnormal */
        0x800FFFFFFFFFFFFFULL, /* -max subnormal */
        0x0010000000000000ULL, /* +DBL_MIN (2^-1022) */
        0x8010000000000000ULL, /* -DBL_MIN */
        0x0010000000000001ULL,
        0x001FFFFFFFFFFFFFULL,
        0x0020000000000000ULL, /* 2^-1021 */
        0x3C90000000000000ULL, /* 2^-54 */
        0x3CA0000000000000ULL, /* 2^-53 */
        0x3CB0000000000000ULL, /* 2^-52 */
        0x3FB999999999999AULL, /* 0.1 */
        0xBFB999999999999AULL, /* -0.1 */
        0x3FD0000000000000ULL, /* 0.25 */
        0x3FE0000000000000ULL, /* 0.5 */
        0xBFE0000000000000ULL, /* -0.5 */
        0x3FEFFFFFFFFFFFFFULL, /* 1 - 2^-53 */
        0x3FF0000000000000ULL, /* +1.0 */
        0xBFF0000000000000ULL, /* -1.0 */
        0x3FF0000000000001ULL, /* 1 + 2^-52 */
        0xBFF0000000000001ULL,
        0x3FF8000000000000ULL, /* +1.5 */
        0xBFF8000000000000ULL, /* -1.5 */
        0x3FFFFFFFFFFFFFFFULL, /* odd-53bit-max * 2^-52 */
        0x4000000000000000ULL, /* +2.0 */
        0xC000000000000000ULL, /* -2.0 */
        0x4330000000000000ULL, /* 2^52 */
        0x433FFFFFFFFFFFFFULL, /* 2^53 - 1 */
        0x7C90000000000000ULL, /* 2^970 = ulp(DBL_MAX)/2 */
        0xFC90000000000000ULL, /* -2^970 */
        0x7C8FFFFFFFFFFFFFULL, /* just below 2^970 */
        0x7CA0000000000000ULL, /* 2^971 */
        0x7FDFFFFFFFFFFFFFULL,
        0x7FE0000000000000ULL, /* 2^1023 */
        0xFFE0000000000000ULL, /* -2^1023 */
        0x7FEFFFFFFFFFFFFEULL,
        0x7FEFFFFFFFFFFFFFULL, /* +DBL_MAX */
        0xFFEFFFFFFFFFFFFFULL, /* -DBL_MAX */
        0x7FF0000000000000ULL, /* +Inf */
        0xFFF0000000000000ULL, /* -Inf */
        0x7FF8000000000000ULL, /* +qNaN canonical */
        0xFFF8000000000000ULL, /* -qNaN canonical */
        0x7FF8000012345678ULL, /* +qNaN payload A */
        0xFFF8000087654321ULL, /* -qNaN payload B */
        0x7FF0000000000001ULL, /* +sNaN payload 1 */
        0xFFF0000000000002ULL, /* -sNaN payload 2 */
        0x7FF40000ABCDEF01ULL, /* +sNaN payload C */
    };
    for (uint64_t a : palette) {
        for (uint64_t b : palette) {
            add_pair(a, b);
        }
    }
}

void SoftPairs::addition_boundaries() {
    const uint64_t sig_patterns[] = {
        0ULL, 1ULL, 2ULL, 3ULL,
        0x00000000FFFFFFFFULL, 0x0000000100000000ULL,
        0x0005555555555555ULL, 0x000AAAAAAAAAAAAAULL,
        0x000FFFFFFFFFFFFEULL, 0x000FFFFFFFFFFFFFULL,
    };
    for (int diff = 0; diff <= 60; ++diff) {
        uint64_t bexp_a = 1023;
        uint64_t bexp_b = (uint64_t)(1023 - diff);
        for (uint64_t fa : sig_patterns) {
            for (uint64_t fb : {0ULL, 1ULL, 0x0008000000000000ULL, 0x000FFFFFFFFFFFFFULL}) {
                uint64_t a = make_f64_bits(0, bexp_a, fa);
                uint64_t b = make_f64_bits(0, bexp_b, fb);
                add_pair(a, b);
                add_pair(a, b ^ 0x8000000000000000ULL);
                add_pair(b, a);
                add_pair(a ^ 0x8000000000000000ULL, b);
            }
        }
    }
    /* Explicit 1 + 2^-53 tie, 1 + 3*2^-54, 1 - 2^-54 tie, 1 - 3*2^-55, etc. */
    const uint64_t one_even = f64_to_u64(1.0);
    const uint64_t one_odd = one_even + 1ULL;
    const uint64_t eps_list[] = {
        f64_to_u64(std::ldexp(1.0, -52)),
        f64_to_u64(std::ldexp(1.0, -53)),
        f64_to_u64(std::ldexp(1.0, -53)) + 1ULL,
        f64_to_u64(std::ldexp(1.0, -53)) - 1ULL,
        f64_to_u64(std::ldexp(3.0, -54)),
        f64_to_u64(std::ldexp(3.0, -54)) + 1ULL,
        f64_to_u64(std::ldexp(3.0, -54)) - 1ULL,
        f64_to_u64(std::ldexp(1.0, -54)),
        f64_to_u64(std::ldexp(1.0, -54)) + 1ULL,
        f64_to_u64(std::ldexp(1.0, -54)) - 1ULL,
        f64_to_u64(std::ldexp(3.0, -55)),
        f64_to_u64(std::ldexp(1.0, -55)),
        f64_to_u64(std::ldexp(1.0, -56)),
        0x0000000000000001ULL,
    };
    for (uint64_t a : {one_even, one_odd, one_even ^ 0x8000000000000000ULL, one_odd ^ 0x8000000000000000ULL}) {
        for (uint64_t e : eps_list) {
            add_pair(a, e);
            add_pair(a, e ^ 0x8000000000000000ULL);
            add_pair(e, a);
        }
    }
    /* Normal->subnormal cancellation across bexp = 1..5. */
    for (uint64_t bexp = 1; bexp <= 5; ++bexp) {
        for (uint64_t fa : sig_patterns) {
            for (uint64_t fb : sig_patterns) {
                uint64_t a = make_f64_bits(0, bexp, fa);
                uint64_t b = make_f64_bits(1, bexp, fb);
                add_pair(a, b);
                add_pair(a, make_f64_bits(1, bexp - 1, fb));
            }
        }
    }
}

void SoftPairs::multiplication_boundaries() {
    // Both factors are normal, with exponents summing to eb.
    for (int eb = -1075; eb <= -1010; ++eb) {
        int e1 = eb / 2;
        int e2 = eb - e1;
    for (uint64_t fa : {0ULL, 1ULL, 0x0008000000000000ULL, 0x000FFFFFFFFFFFFFULL}) {
            for (uint64_t fb : {0ULL, 1ULL, 0x0008000000000000ULL, 0x000FFFFFFFFFFFFFULL}) {
                uint64_t a = make_f64_bits(0, 1023 + e1, fa);
                uint64_t b = make_f64_bits(0, 1023 + e2, fb);
                add_pair(a, b);
                add_pair(a ^ 0x8000000000000000ULL, b);
            }
        }
    }
    /* Exact 2^-1075 tie & +sticky in multiplication, plus odd/even min_subnormal halves. */
    add_pair(f64_to_u64(std::ldexp(1.0, -537)), f64_to_u64(std::ldexp(1.0, -538)));
    add_pair(f64_to_u64(std::ldexp(1.0, -537)) + 1ULL, f64_to_u64(std::ldexp(1.0, -538)));
    add_pair(f64_to_u64(std::ldexp(-1.0, -537)), f64_to_u64(std::ldexp(1.0, -538)));
    add_pair((f64_to_u64(std::ldexp(1.0, -537)) + 1ULL) ^ 0x8000000000000000ULL,
             f64_to_u64(std::ldexp(1.0, -538)));
    for (uint64_t sub = 1ULL; sub <= 16ULL; ++sub) {
        add_pair(sub, f64_to_u64(0.5));
        add_pair(sub | 0x8000000000000000ULL, f64_to_u64(0.5));
        add_pair(sub, f64_to_u64(0.25));
        add_pair(sub, f64_to_u64(0.75));
    }
    /* Subnormal exact ties across every subnormal shift 12..63 (odd/even sig + sticky). */
    for (int k = 1; k <= 52; ++k) {
        /* 2^(-1022 - k) * (1 + 2^(-52+k) * odd + 2^(-53+k) * guard + sticky) */
        uint64_t b = make_f64_bits(0, (uint64_t)(1023 - 511 - k), 0ULL); /* 2^(-511-k) */
        for (int odd = 0; odd <= 1; ++odd) {
            for (int sticky = 0; sticky <= 1; ++sticky) {
                uint64_t frac = 0ULL;
                if (k < 52) {
                    if (odd) frac |= (1ULL << k);
                    frac |= (1ULL << (k - 1)); /* exact half-ULP guard */
                    if (sticky && k >= 2) frac |= 1ULL;
                } else {
                    /* k == 52: 2^-1074 -> half is 2^-1075 (covered above), test 1.5*2^-1074 */
                    if (odd) frac |= (1ULL << 51);
                    if (sticky) frac |= 1ULL;
                }
                uint64_t a = make_f64_bits(0, 1023 - 511, frac);
                add_pair(a, b);
                add_pair(a ^ 0x8000000000000000ULL, b);
            }
        }
    }
    /* Subnormal-to-normal rounding carry in multiplication: (2^52 - 1 + 0.5) * 2^-1074 -> DBL_MIN. */
    add_pair(make_f64_bits(0, 1023 - 511, 0x000FFFFFFFFFFFFFULL),
             make_f64_bits(0, 1023 - 512, 0x0000000000000000ULL));
    add_pair(make_f64_bits(0, 1023 - 511, 0x000FFFFFFFFFFFFFULL),
             make_f64_bits(0, 1023 - 512, 0x0000000000000001ULL));
    /* Subnormal * huge -> normal across every bit position 0..51. */
    for (int bit = 0; bit < 52; ++bit) {
        uint64_t sub = 1ULL << bit;
        add_pair(sub, make_f64_bits(0, 2046, 0ULL));
        add_pair(sub | (sub >> 1), make_f64_bits(0, 2046, 0x000FFFFFFFFFFFFFULL));
        add_pair(sub | 1ULL, make_f64_bits(1, 2045, 0x0008000000000001ULL));
    }
    /* Overflow boundary around 2^1024 in multiplication. */
    for (uint64_t fa : {0ULL, 1ULL, 0x0008000000000000ULL, 0x000FFFFFFFFFFFFEULL, 0x000FFFFFFFFFFFFFULL}) {
        for (uint64_t fb : {0ULL, 1ULL, 0x0008000000000000ULL, 0x000FFFFFFFFFFFFEULL, 0x000FFFFFFFFFFFFFULL}) {
            add_pair(make_f64_bits(0, 1023 + 511, fa), make_f64_bits(0, 1023 + 512, fb));
            add_pair(make_f64_bits(1, 1023 + 512, fa), make_f64_bits(0, 1023 + 511, fb));
            add_pair(make_f64_bits(0, 1023 + 512, fa), make_f64_bits(0, 1023 + 511, fb));
        }
    }
    /* 32-bit boundary stress for 53x53 -> 106-bit split carries. */
    for (int b1 = 0; b1 < 52; b1 += 3) {
        for (int b2 = 0; b2 < 52; b2 += 3) {
            uint64_t fa = ((1ULL << b1) - 1ULL) ^ 0x00000000FFFFFFFFULL;
            uint64_t fb = ((1ULL << b2) - 1ULL) ^ 0x000FFFFF00000000ULL;
            add_pair(make_f64_bits(0, 1023, fa), make_f64_bits(0, 1023, fb));
        }
    }
}

void SoftPairs::random_pairs() {
    uint64_t rng = 0x20261126CAFEBABEULL;
    /* 45,000 full 64-bit random pairs (normals, subnormals, inf, nan). */
    for (int i = 0; i < 45000; ++i) {
        const uint64_t a = splitmix64(rng);
        add_pair(a, splitmix64(rng));
    }
    /* 45,000 close-exponent pairs (|ea - eb| <= 58) for dense addition rounding stress. */
    for (int i = 0; i < 45000; ++i) {
        uint64_t r1 = splitmix64(rng);
        uint64_t r2 = splitmix64(rng);
        int bexp_a = (int)(r1 % 2047ULL); /* 0..2046 */
        int delta = (int)(r2 % 117ULL) - 58;
        int bexp_b = std::clamp(bexp_a + delta, 0, 2046);
        uint64_t a = make_f64_bits(r1 >> 63, (uint64_t)bexp_a, splitmix64(rng));
        uint64_t b = make_f64_bits(r2 >> 63, (uint64_t)bexp_b, splitmix64(rng));
        add_pair(a, b);
    }
    /* 25,000 subnormal / near-subnormal pairs (underflow & subnormal-to-normal transitions). */
    for (int i = 0; i < 25000; ++i) {
        uint64_t r1 = splitmix64(rng);
        uint64_t r2 = splitmix64(rng);
        int mode = i % 5;
        uint64_t a = 0, b = 0;
        if (mode == 0) {
            /* subnormal x subnormal */
            a = make_f64_bits(r1 >> 63, 0, r1);
            b = make_f64_bits(r2 >> 63, 0, r2);
        } else if (mode == 1) {
            /* subnormal x huge -> normal/subnormal */
            a = make_f64_bits(r1 >> 63, 0, r1);
            b = make_f64_bits(r2 >> 63, 1990ULL + (r2 % 57ULL), splitmix64(rng));
        } else if (mode == 2) {
            /* normal x tiny -> lands in [-1078, -1018] */
            int ea = (int)(r1 % 200ULL) - 100;
            int target = -1078 + (int)(r2 % 61ULL);
            int eb = std::clamp(target - ea, -1022, 1023);
            a = make_f64_bits(r1 >> 63, (uint64_t)(ea + 1023), splitmix64(rng));
            b = make_f64_bits(r2 >> 63, (uint64_t)(eb + 1023), splitmix64(rng));
        } else if (mode == 3) {
            /* huge x huge -> overflow boundary around 2^1024 */
            int ea = 500 + (int)(r1 % 30ULL);
            int eb = 1023 - ea + ((int)(r2 % 5ULL) - 2);
            a = make_f64_bits(r1 >> 63, (uint64_t)(ea + 1023), splitmix64(rng));
            b = make_f64_bits(r2 >> 63, (uint64_t)(eb + 1023), splitmix64(rng));
        } else {
            /* nearly-equal opposite-sign cancellation */
            uint64_t bexp = r1 % 2047ULL;
            uint64_t frac = splitmix64(rng) & 0x000FFFFFFFFFFFFFULL;
            uint64_t mask = (1ULL << (r2 % 52ULL)) - 1ULL;
            a = make_f64_bits(r1 >> 63, bexp, frac);
            b = make_f64_bits((r1 >> 63) ^ 1ULL, bexp, frac ^ (splitmix64(rng) & mask));
        }
        add_pair(a, b);
    }
    /* 20,000 exact-tie biased pairs (low mantissa bits sparse/trailing zeros). */
    for (int i = 0; i < 20000; ++i) {
        uint64_t r1 = splitmix64(rng);
        uint64_t r2 = splitmix64(rng);
        int z1 = (int)(r1 % 48ULL);
        int z2 = (int)(r2 % 48ULL);
        uint64_t fa = (splitmix64(rng) >> z1) << z1;
        uint64_t fb = (splitmix64(rng) >> z2) << z2;
        uint64_t ea = 950ULL + (r1 % 150ULL);
        uint64_t eb = (uint64_t)std::clamp((int)ea + (int)(r2 % 115ULL) - 57, 0, 2046);
        add_pair(make_f64_bits(r1 >> 63, ea, fa), make_f64_bits(r2 >> 63, eb, fb));
    }
}

static bool run_soft_f64_suite(id<MTLDevice> dev, id<MTLCommandQueue> queue, Pipeline pso, size_t *tested) {
    SoftPairs pairs;
    auto &cases = pairs.cases;
    cases.reserve(160000);
    pairs.special_values();
    pairs.addition_boundaries();
    pairs.multiplication_boundaries();
    pairs.random_pairs();

    const uint32_t count = (uint32_t)cases.size();
    auto in_buf = upload(dev, cases);
    auto out_buf = allocate<soft_f64_probe_result>(dev, count);
    if (!in_buf || !out_buf) {
        fprintf(stderr, "Failed to allocate Metal buffers for soft_f64_probe\n");
        return false;
    }

    std::memset(out_buf.contents, 0xA5, out_buf.length);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    bind_probe(enc, pso, {in_buf, out_buf}, count);
    [enc dispatchThreads:MTLSizeMake(count, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(pso.threadExecutionWidth, 1, 1)];
    [enc endEncoding];
    if (!submit(cb, "soft_f64_probe")) return false;

    const auto *res = (const soft_f64_probe_result *)out_buf.contents;
    size_t mul_mismatches = 0;
    size_t add_mismatches = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        uint64_t a = ((uint64_t)cases[i].a_hi << 32) | cases[i].a_lo;
        uint64_t b = ((uint64_t)cases[i].b_hi << 32) | cases[i].b_lo;
        uint64_t got_mul = ((uint64_t)res[i].mul_hi << 32) | res[i].mul_lo;
        uint64_t got_add = ((uint64_t)res[i].add_hi << 32) | res[i].add_lo;
        auto compare = [&](const char *op, uint64_t got, uint64_t want, size_t &mismatches) {
            if (got == want) return;
            if (++mismatches <= 10) {
                fprintf(stderr, "soft_f64_%s mismatch #%zu: a=%016llx b=%016llx got=%016llx want=%016llx\n",
                        op, i, (unsigned long long)a, (unsigned long long)b,
                        (unsigned long long)got, (unsigned long long)want);
            }
        };
        compare("mul", got_mul, native_f64_mul_bits(a, b), mul_mismatches);
        compare("add", got_add, native_f64_add_bits(a, b), add_mismatches);
    }
    *tested += cases.size();
    if (mul_mismatches != 0 || add_mismatches != 0) {
        fprintf(stderr, "soft_f64_probe FAILED: mul_mismatches=%zu add_mismatches=%zu (out of %zu)\n",
                mul_mismatches, add_mismatches, cases.size());
        return false;
    }
    printf("  [PASS] soft_f64_mul_u2 & soft_f64_add_u2: %zu pairs (0 bit mismatches vs ARM64 native FP64)\n",
           cases.size());
    return true;
}

static magnitude random_magnitude(uint64_t &rng, const ozaki_moduli_table_t &table) {
    magnitude m = {};
    const int n = 1 + (int)(splitmix64(rng) % std::max(1, table.M_half_nlimbs));
    for (int k = 0; k < n; ++k) m[k] = (uint16_t)splitmix64(rng);
    while (!inside_signed_range(m, table)) m[n - 1] >>= 1;
    return m;
}

struct epilogue_case {
    std::string name;
    magnitude mag;
    int sign;
    int scale;
    uint64_t c_old_bits;
};

static std::vector<epilogue_case> build_epilogue_cases(const ozaki_moduli_table_t &table) {
    std::vector<epilogue_case> all;
    const uint64_t c_olds[] = {
        0x0000000000000000ULL, /* +0.0 */
        0x8000000000000000ULL, /* -0.0 */
        0x3FF0000000000000ULL, /* +1.0 */
        0xBFF0000000000000ULL, /* -1.0 */
        0x3FB999999999999AULL, /* +0.1 */
        0x0000000000000001ULL, /* +min subnormal */
        0x800FFFFFFFFFFFFFULL, /* -max subnormal */
        0x7FEFFFFFFFFFFFFFULL, /* +DBL_MAX */
    };
    auto add = [&](const std::string &name, magnitude mag, int sign, int scale, uint64_t c_old) {
        if (inside_signed_range(mag, table)) {
            all.push_back({name, mag, sign, scale, c_old});
        }
    };

    /* Zero Z (must always give +0.0 from limbs_mul_alpha even for negative alpha). */
    for (uint64_t c_old : c_olds) {
        add("Z=0", {}, 0, 0, c_old);
        add("Z=0 neg_scale", {}, 0, -2000, c_old);
    }

    /* Small & extreme-scale Z (underflow preserving sign, overflow, scale clamp stress). */
    for (int sign : {0, 1}) {
        add("Z=+-1 scale=0", {1}, sign, 0, c_olds[sign + 2]);
        add("Z=+-1 min_sub", {1}, sign, -1074, 0x8000000000000000ULL);
        add("Z=+-1 half_min_sub", {1}, sign, -1075, 0x8000000000000000ULL);
        add("Z=+-1 underflow_extreme", {1}, sign, -1000000000, 0x8000000000000000ULL);
        add("Z=+-1 overflow_extreme", {1}, sign, 1000000000, 0x3FF0000000000000ULL);
        add("Z=+-1 scale=-1022", {1}, sign, -1022, 0x0010000000000000ULL);
        add("Z=+-1 scale=1023", {1}, sign, 1023, 0xFFE0000000000000ULL);
    }

    /* Largest legal magnitude floor((P-1)/2) — tests max 12-limb * 4-limb = 16-limb prod at s=24! */
    const magnitude near_half = signed_endpoint(table);
    int msb_approx = table.M_half_nlimbs * 16 - 1;
    for (int sign : {0, 1}) {
        add("max_mag scale=0", near_half, sign, 0, c_olds[4]);
        add("max_mag scale=-msb", near_half, sign, -msb_approx, c_olds[2 + sign]);
        add("max_mag subnormal", near_half, sign, -1025 - msb_approx, 0x0000000000000001ULL);
        add("max_mag overflow_edge", near_half, sign, 1022 - msb_approx, 0x7FE0000000000000ULL);
    }

    /* All-0xFFFF lower limbs (maximum carry stress for 16-bit limb multiply). */
    magnitude all_ff = {};
    int ff_limbs = std::max(1, table.M_half_nlimbs - 1);
    for (int i = 0; i < ff_limbs; ++i) all_ff[(size_t)i] = 0xFFFFu;
    add("all_ffff pos", all_ff, 0, -ff_limbs * 16, 0x3FF0000000000000ULL);
    add("all_ffff neg", all_ff, 1, -ff_limbs * 16, 0xBFF0000000000000ULL);

    /* Explicit single-vs-double rounding discriminator Z values (fit for s >= 8). */
    unsigned __int128 disc1 = ((unsigned __int128)1 << 55) + 7; /* 1 + 2^-52 - 2^-55 */
    add("disc_1p5_pos", limbs_from_u128(disc1), 0, -55, 0x0000000000000000ULL);
    add("disc_1p5_neg", limbs_from_u128(disc1), 1, -55, 0x3FF8000000000001ULL);
    if (table.M_half_nlimbs >= 7) {
        unsigned __int128 disc2 = (disc1 << 48) + 1; /* 104-bit Z for s>=14 */
        add("disc_1p5_104b", limbs_from_u128(disc2), 0, -103, 0x8000000000000000ULL);
    }

    /* Dense multi-limb pseudo-random values inside signed range. */
    uint64_t rng = 0x9E3779B900000000ULL ^ (uint64_t)table.s;
    for (int idx = 0; idx < 16; ++idx) {
        const magnitude m = random_magnitude(rng, table);
        int sign = (int)(splitmix64(rng) & 1ULL);
        int scale = (int)(splitmix64(rng) % 2200ULL) - 1150;
        add("rand_" + std::to_string(idx), m, sign, scale, c_olds[(size_t)idx % 8]);
    }
    return all;
}

static bool dispatch_crt_probe_epilogue(
    id<MTLDevice> dev, id<MTLCommandQueue> queue, Pipeline pso,
    const ozaki_moduli_table_t &table, const std::vector<epilogue_case> &tests,
    const ozaki_mtl_crt_epilogue_t &ep, size_t *tested)
{
    const uint32_t stride = ep.c_col_stride;
    const uint64_t kPoisonNaN = 0x7FF80000DEADBEEFULL;
    const uint64_t kPoisonSNaN = 0x7FF00000DEADBEEFULL;
    std::vector<uint64_t> c_buf_host(tests.size() * (size_t)stride, kPoisonNaN);

    for (size_t i = 0; i < tests.size(); ++i) {
        if (ep.beta_kind != 0) c_buf_host[i * stride] = tests[i].c_old_bits;
        else c_buf_host[i * stride] = (i & 1) ? kPoisonSNaN : kPoisonNaN;
    }

    CrtProbe probe(dev, table, tests);
    auto c_buf = upload(dev, c_buf_host);
    if (!probe.run(queue, pso, c_buf, &ep)) return false;

    const auto *actual = (const uint64_t *)c_buf.contents;
    for (size_t i = 0; i < tests.size(); ++i) {
        int nmag = trim_host_limbs(tests[i].mag.data(), (int)tests[i].mag.size());
        uint64_t want = expected_epilogue_f64_bits(
            tests[i].sign, tests[i].mag.data(), nmag, tests[i].scale, tests[i].c_old_bits, ep);
        uint64_t got = actual[i * (size_t)stride];
        if (got != want) {
            fprintf(stderr,
                    "crt_probe_epilogue mismatch s=%d ak=%d bk=%d case=%s: got=%016llx want=%016llx\n",
                    table.s, ep.alpha_kind, ep.beta_kind, tests[i].name.c_str(),
                    (unsigned long long)got, (unsigned long long)want);
            return false;
        }
        for (uint32_t pad = 1; pad < stride; ++pad) {
            if (actual[i * (size_t)stride + pad] != kPoisonNaN) {
                fprintf(stderr, "crt_probe_epilogue clobbered padding element at i=%zu pad=%u\n", i, pad);
                return false;
            }
        }
    }
    *tested += tests.size();
    return true;
}

static bool run_crt_epilogue_suite(
    id<MTLDevice> dev, id<MTLCommandQueue> queue, Pipeline pso, size_t *tested)
{
    const double odd53_max = u64_to_f64(0x3FFFFFFFFFFFFFFFULL); /* (2^53 - 1) * 2^-52 */
    const double min_sub = u64_to_f64(0x0000000000000001ULL);   /* 2^-1074 */
    const double sub_odd3 = u64_to_f64(0x0000000000000003ULL);  /* 3 * 2^-1074 */
    const double alphas[] = {
        1.0, -1.0, 0.5, -2.0, 1.5, 0.1, 1e-300, 1e300, odd53_max, -DBL_MAX, min_sub, sub_odd3, 0.0, -0.0
    };
    const double betas[] = {
        0.0, 1.0, -1.0, 0.25, 0.1, -0.0
    };

    auto test_table = [&](const ozaki_moduli_table_t &table, bool custom) {
        const auto tests = build_epilogue_cases(table);
        auto check = [&](double alpha, double beta, uint32_t stride, bool force_general = false) {
            auto ep = make_epilogue(alpha, beta, 1u, stride, force_general);
            return dispatch_crt_probe_epilogue(dev, queue, pso, table, tests, ep, tested);
        };
        const int s = table.s;
        if (!custom && (s == 2 || s == 10 || s == 14 || s == 16 || s == 24)) {
            for (double alpha : alphas) {
                for (double beta : betas) {
                    if (!check(alpha, beta, beta == 0.0 ? 3u : 1u)) return false;
                }
                // Exercise -0.0 as an actual multiply, with the original C.
                if (!check(alpha, -0.0, 1u, true)) return false;
            }
        } else {
            const double subset[] = {1.0, -1.0, 0.5, -2.0, 1.5, 0.1, 1e-300, 1e300, odd53_max};
            for (size_t i = 0; i < std::size(subset); ++i) {
                if (!check(subset[i], betas[i % std::size(betas)], 2u)) return false;
            }
            if (!check(0.1, 0.0, 1u) || !check(odd53_max, 0.0, 1u)) return false;
        }
        return true;
    };
    if (!for_each_crt_table(test_table)) return false;
    printf("  [PASS] crt_probe_epilogue across s=2..24 + custom moduli (%zu cases)\n", *tested);
    return true;
}

static bool run_single_vs_double_rounding_suite(
    id<MTLDevice> dev, id<MTLCommandQueue> queue, Pipeline pso, size_t *tested)
{
    /* Helper to find an explicit wide integer Q = Z * 2^scale where RNE(alpha * Q) != RNE(alpha * RNE(Q)). */
    struct disc_spec {
        std::string label;
        double alpha;
        magnitude mag;
        int sign;
        int scale;
    };
    std::vector<disc_spec> specs;

    /* 1. Analytical alpha = 1.5 discriminator (normal range):
     *    Q = (2^55 + 7) * 2^-55 = 1 + 2^-52 - 2^-55
     *    RNE(Q) = 1 + 2^-52 -> RNE(1.5 * RNE(Q)) = 0x3FF8000000000002
     *    RNE(1.5 * Q)                            = 0x3FF8000000000001 */
    specs.push_back({"alpha=1.5_56b", 1.5, limbs_from_u128(((unsigned __int128)1 << 55) + 7), 0, -55});
    specs.push_back({"alpha=-1.5_56b", -1.5, limbs_from_u128(((unsigned __int128)1 << 55) + 7), 1, -55});
    specs.push_back({"alpha=1.5_subnormal", 1.5, limbs_from_u128(((unsigned __int128)1 << 55) + 7), 0, -1077});

    /* 2. Search exact discriminators for 4-limb alpha = 0.1 and alpha = odd-53bit-max. */
    const double odd53_max = u64_to_f64(0x3FFFFFFFFFFFFFFFULL);
    for (const auto &item : std::vector<std::pair<std::string, double>>{
             {"alpha=0.1", 0.1}, {"alpha=-0.1", -0.1}, {"alpha=odd53_max", odd53_max}}) {
        auto ep = make_epilogue(item.second, 0.0, 1u, 1u);
        bool found = false;
        for (uint64_t k = 1; k < 2000 && !found; ++k) {
            /* Candidate Q = ((2^52 + k) * 8 + delta) * 2^-55 with delta in {-3,-2,-1,1,2,3}.
             * RNE(Q) == (2^52 + k) * 2^-52, while alpha * Q may cross a midpoint. */
            for (int delta : {-3, -2, -1, 1, 2, 3}) {
                unsigned __int128 z = (((unsigned __int128)1 << 52) + k) * 8;
                z = (delta > 0) ? (z + (unsigned __int128)delta) : (z - (unsigned __int128)(-delta));
                magnitude mag = limbs_from_u128(z);
                int nmag = trim_host_limbs(mag.data(), (int)mag.size());
                uint64_t single_bits = expected_alpha_mul_f64_bits(0, mag.data(), nmag, -55, ep);
                ozaki_u32pair_t q_rne = ozaki_limbs_to_f64_rne(0, mag.data(), nmag, -55);
                uint64_t q_bits = ((uint64_t)q_rne.hi << 32) | (uint64_t)q_rne.lo;
                uint64_t double_bits = native_f64_mul_bits(f64_to_u64(item.second), q_bits);
                if (single_bits != double_bits) {
                    specs.push_back({item.first + "_56b", item.second, mag, 0, -55});
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            fprintf(stderr, "Failed to construct non-vacuous discriminator for %s\n", item.first.c_str());
            return false;
        }
    }

    /* Verify non-vacuousness on host AND exact GPU match across s=10, 14, 16, 24. */
    size_t disc_checked = 0;
    for (int s : {10, 14, 16, 24}) {
        ozaki_moduli_table_t table = {};
        if (ozaki_init_moduli_table(s, &table) != 0) return false;
        for (const auto &spec : specs) {
            if (!inside_signed_range(spec.mag, table)) {
                fprintf(stderr, "Discriminator %s unexpectedly outside range for s=%d\n", spec.label.c_str(), s);
                return false;
            }
            auto ep = make_epilogue(spec.alpha, 0.0, 1u, 1u);
            int nmag = trim_host_limbs(spec.mag.data(), (int)spec.mag.size());
            uint64_t single_bits = expected_alpha_mul_f64_bits(spec.sign, spec.mag.data(), nmag, spec.scale, ep);
            ozaki_u32pair_t q_rne = ozaki_limbs_to_f64_rne(spec.sign, spec.mag.data(), nmag, spec.scale);
            uint64_t q_bits = ((uint64_t)q_rne.hi << 32) | (uint64_t)q_rne.lo;
            uint64_t double_bits = native_f64_mul_bits(f64_to_u64(spec.alpha), q_bits);
            if (single_bits == double_bits) {
                fprintf(stderr, "VACUOUS discriminator %s: single==double==%016llx\n",
                        spec.label.c_str(), (unsigned long long)single_bits);
                return false;
            }
            std::vector<epilogue_case> one = {{spec.label, spec.mag, spec.sign, spec.scale, 0ULL}};
            if (!dispatch_crt_probe_epilogue(dev, queue, pso, table, one, ep, &disc_checked)) {
                return false;
            }
        }
    }
    *tested += disc_checked;
    printf("  [PASS] Single-vs-double rounding discriminators (%zu non-vacuous GPU checks across s=10,14,16,24)\n",
           disc_checked);
    return true;
}

// The matrix probes share modulus-major residues and row/column shifts.
// Preserve +/-floor(P/2) in the fast/reference comparison, including the
// ambiguous endpoint of even P. The epilogue oracle uses only legal values.
struct CrtMatrix {
    struct Element { magnitude mag; int sign; int scale; };
    std::vector<Element> elements;
    ozaki_mtl_crt_params_t params;
    Buffer rem, mu, nu;

    CrtMatrix(id<MTLDevice> dev, const ozaki_moduli_table_t &table, int M, int N,
              uint64_t &rng, int shift_radius, bool include_half)
        : elements(M * N), params(build_crt_params(table, M, N)) {
        auto shifts = [&](int count) {
            std::vector<int32_t> values(count);
            for (auto &v : values) v = (int32_t)(splitmix64(rng) % (2 * shift_radius)) - shift_radius;
            return values;
        };
        auto rows = shifts(M);
        auto cols = shifts(N);
        std::vector<uint8_t> residues(table.s * elements.size());
        for (size_t i = 0; i < elements.size(); ++i) {
            auto &elem = elements[i];
            elem.scale = -(rows[i / N] + cols[i % N]);
            if (include_half && (i == 1 || i == 2)) {
                std::copy_n(table.M_half_limbs, table.M_half_nlimbs, elem.mag.begin());
                elem.sign = (i == 2);
            } else if (i != 0) {
                elem.mag = random_magnitude(rng, table);
                elem.sign = (int)(splitmix64(rng) & 1ULL);
            }
            for (int t = 0; t < table.s; ++t) {
                residues[t * elements.size() + i] = residue_for(elem.mag, elem.sign, table.m[t]);
            }
        }
        rem = upload(dev, residues);
        mu = upload(dev, rows);
        nu = upload(dev, cols);
    }

    void encode(id<MTLComputeCommandEncoder> enc, Pipeline pso, Buffer out, MTLSize group,
                const ozaki_mtl_crt_epilogue_t *ep = nullptr) const {
        bind_probe(enc, pso, {rem, mu, nu, out}, params);
        if (ep) [enc setBytes:ep length:sizeof(*ep) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(params.N, params.M, 1) threadsPerThreadgroup:group];
    }
};

static bool run_production_epilogue_kernels_suite(
    id<MTLDevice> dev, id<MTLCommandQueue> queue, Pipeline pso, size_t *tested) {
    const int M = 17;
    const int N = 23;
    const uint64_t kSentinelNaN = 0x7FF8123456789ABCULL;
    const double odd53_max = u64_to_f64(0x3FFFFFFFFFFFFFFFULL);

    struct layout_cfg {
        const char *name;
        uint32_t row_stride;
        uint32_t col_stride;
        size_t total_elems;
    };
    const layout_cfg layouts[] = {
        {"RowMajor contig", (uint32_t)N, 1u, (size_t)M * (size_t)N + 5},
        {"RowMajor padded", (uint32_t)(N + 7), 1u, (size_t)M * (size_t)(N + 7) + 5},
        {"ColMajor contig", 1u, (uint32_t)M, (size_t)N * (size_t)M + 5},
        {"ColMajor padded", 1u, (uint32_t)(M + 9), (size_t)N * (size_t)(M + 9) + 5},
    };
    const std::pair<double, double> ab_pairs[] = {
        {1.0, 0.0},
        {-2.0, 0.0},
        {0.1, 0.0},
        {odd53_max, 1.0},
        {-1.0, -1.0},
        {1.5, 0.25},
        {-0.1, -0.1},
    };

    uint64_t rng = 0xFEEDFACE12345678ULL;
    size_t prod_elems = 0;

    for (int s : {14, 16, 24, 10}) {
        ozaki_moduli_table_t table = {};
        if (ozaki_init_moduli_table(s, &table) != 0) return false;
        CrtMatrix matrix(dev, table, M, N, rng, 30, false);
        if (!matrix.rem || !matrix.mu || !matrix.nu) return false;

        for (const auto &lay : layouts) {
            for (const auto &[alpha, beta] : ab_pairs) {
                auto ep = make_epilogue(alpha, beta, lay.row_stride, lay.col_stride);
                std::vector<uint64_t> c_host(lay.total_elems, kSentinelNaN);
                std::vector<bool> is_active(lay.total_elems, false);
                auto address = [&](int r, int c) { return r * lay.row_stride + c * lay.col_stride; };

                for (int r = 0; r < M; ++r) {
                    for (int c = 0; c < N; ++c) {
                        const size_t idx = address(r, c);
                        is_active[idx] = true;
                        if (ep.beta_kind == 0) continue; // NaN poison must never be read.
                        const int i = r * N + c;
                        if (i % 7 == 0) {
                            // C_old = -P gives exact cancellation when beta == 1.
                            const auto &e = matrix.elements[i];
                            uint64_t p_bits = expected_alpha_mul_f64_bits(
                                e.sign, e.mag.data(), (int)e.mag.size(), e.scale, ep);
                            c_host[idx] = p_bits ^ 0x8000000000000000ULL;
                        } else if (i % 7 == 1) {
                            c_host[idx] = 0x8000000000000000ULL;
                        } else {
                            uint64_t rv = splitmix64(rng);
                            c_host[idx] = make_f64_bits(rv >> 63, 980ULL + (rv % 90ULL), splitmix64(rng));
                        }
                    }
                }

                auto out = upload(dev, c_host);
                auto cb = [queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                if (!out || !enc) return false;
                matrix.encode(enc, pso, out, MTLSizeMake(8, 8, 1), &ep);
                [enc endEncoding];
                if (!submit(cb, "crt_limb16_epilogue_u2")) return false;

                const auto *got = static_cast<const uint64_t *>(out.contents);
                for (int r = 0; r < M; ++r) {
                    for (int c = 0; c < N; ++c) {
                        const auto &e = matrix.elements[r * N + c];
                        const size_t idx = address(r, c);
                        uint64_t want = expected_epilogue_f64_bits(
                            e.sign, e.mag.data(), (int)e.mag.size(), e.scale, c_host[idx], ep);
                        if (got[idx] != want) {
                            fprintf(stderr, "crt_limb16_epilogue_u2 s=%d %s (alpha=%g, beta=%g) "
                                    "mismatch at (%d,%d): got=%016llx want=%016llx\n",
                                    s, lay.name, alpha, beta, r, c,
                                    (unsigned long long)got[idx], (unsigned long long)want);
                            return false;
                        }
                    }
                }
                for (size_t idx = 0; idx < lay.total_elems; ++idx) {
                    if (!is_active[idx] && got[idx] != kSentinelNaN) {
                        fprintf(stderr, "crt_limb16_epilogue_u2 s=%d %s clobbered padding slot %zu\n",
                                s, lay.name, idx);
                        return false;
                    }
                }
                prod_elems += (size_t)(M * N);
            }
        }
    }
    *tested += prod_elems;
    printf("  [PASS] Production 2D epilogue kernels (RowMajor/ColMajor contig+padded + NaN guards: %zu elems)\n",
           prod_elems);
    return true;
}

static bool run_fast_crt_parity(
    id<MTLDevice> dev, id<MTLCommandQueue> queue, Pipeline reference, Pipeline fast,
    const char *name, int N, size_t *tested) {
    constexpr int M = 19;
    uint64_t rng = 0x13579BDF2468ACE0ULL;
    for (int s : {10, 14, 16, 20, 15, 17, 18}) {
        ozaki_moduli_table_t table = {};
        if (ozaki_init_moduli_table(s, &table) != 0) return false;
        CrtMatrix matrix(dev, table, M, N, rng, 120, true);
        auto ref = allocate<uint64_t>(dev, M * N);
        auto got = allocate<uint64_t>(dev, M * N);
        if (!matrix.rem || !matrix.mu || !matrix.nu || !ref || !got) return false;
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        if (!enc) return false;
        // Distinct starting values catch a shared missing store.
        std::memset(ref.contents, 0xA5, ref.length);
        std::memset(got.contents, 0x5A, got.length);
        matrix.encode(enc, reference, ref, MTLSizeMake(16, 16, 1));
        matrix.encode(enc, fast, got, MTLSizeMake(32, 8, 1));
        [enc endEncoding];
        if (!submit(cb, name)) return false;
        if (std::memcmp(ref.contents, got.contents, M * N * sizeof(uint64_t)) != 0) {
            fprintf(stderr, "%s diverged from crt_limb16_to_u2 at s=%d\n", name, s);
            return false;
        }
        const auto identity = make_epilogue(1, 0, N, 1);
        const auto *bits = static_cast<const uint64_t *>(got.contents);
        for (size_t i = 0; i < matrix.elements.size(); ++i) {
            const auto &e = matrix.elements[i];
            if (!inside_signed_range(e.mag, table)) continue; // even P has ambiguous +/-P/2
            if (bits[i] != expected_alpha_mul_f64_bits(e.sign, e.mag.data(), (int)e.mag.size(), e.scale, identity)) {
                fprintf(stderr, "Both CRT kernels disagree with CPU at s=%d index=%zu\n", s, i);
                return false;
            }
        }
        *tested += M * N;
    }
    printf("  [PASS] %s bit-exact parity vs crt_limb16_to_u2 (s=10,14..18,20)\n", name);
    return true;
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "No Metal device for soft-FP64 / CRT epilogue verification\n");
            return 77;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        auto prod = crt_library(dev, false);
        if (!queue || !prod) return 1;
        auto ref = make_pso(dev, prod, "crt_limb16_to_u2");
        auto ep = make_pso(dev, prod, "crt_limb16_epilogue_u2");
        if (!ref || !ep) return 1;

        auto probe = crt_library(dev, true);
        if (!probe) return 1;
        auto soft = make_pso(dev, probe, "soft_f64_probe");
        auto crt = make_pso(dev, probe, "crt_probe_epilogue");
        if (!soft || !crt) return 1;

        printf("Running Metal GPU soft-FP64 & CRT epilogue verification on %s...\n", dev.name.UTF8String);
        size_t total_soft = 0, total_crt = 0, total_disc = 0, total_prod = 0;
        if (!run_soft_f64_suite(dev, queue, soft, &total_soft)) return 1;
        if (!run_crt_epilogue_suite(dev, queue, crt, &total_crt)) return 1;
        if (!run_single_vs_double_rounding_suite(dev, queue, crt, &total_disc)) return 1;
        if (!run_production_epilogue_kernels_suite(dev, queue, ep, &total_prod)) return 1;
        for (auto [name, columns] : {std::pair{"crt_limb16_fast_u2", 29},
                                     std::pair{"crt_limb16_fast_vec2_u2", 30}}) {
            auto fast = make_pso(dev, prod, name);
            if (!fast || !run_fast_crt_parity(dev, queue, ref, fast, name, columns, &total_prod)) return 1;
        }

        printf("ALL Metal GPU soft-FP64 & CRT epilogue checks PASSED "
               "(soft_f64=%zu pairs, crt_epilogue=%zu, discriminators=%zu, prod_2d=%zu)\n",
               total_soft, total_crt, total_disc, total_prod);
    }
    return 0;
}
