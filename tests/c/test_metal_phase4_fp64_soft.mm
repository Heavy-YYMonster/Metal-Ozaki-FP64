#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ozaki.h"
#include "ozaki_metal_shared.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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

using magnitude = std::array<uint16_t, OZAKI_MTL_MAX_LIMBS>;

static inline uint64_t f64_to_u64(double x) {
    uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

static inline double u64_to_f64(uint64_t bits) {
    double x = 0.0;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}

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

static uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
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
    if (abexp == 0 && afrac == 0ULL) {
        ep.alpha_kind = 0;
        ep.alpha_sign = asign;
        ep.alpha_exp2 = 0;
        ep.alpha_nlimbs = 0;
    } else {
        uint64_t sig = (abexp == 0) ? afrac : ((1ULL << 52) | afrac);
        int exp2 = (abexp == 0) ? -1074 : (abexp - 1075);
        int tz = __builtin_ctzll(sig);
        sig >>= tz;
        exp2 += tz;
        ep.alpha_sign = asign;
        ep.alpha_exp2 = exp2;
        if (sig == 1ULL && asign == 0 && exp2 == 0) {
            ep.alpha_kind = 1;
            ep.alpha_nlimbs = 1;
            ep.alpha_limbs[0] = 1u;
        } else if (sig == 1ULL) {
            ep.alpha_kind = 2;
            ep.alpha_nlimbs = 1;
            ep.alpha_limbs[0] = 1u;
        } else {
            ep.alpha_kind = 3;
            int n = 0;
            while (sig != 0ULL) {
                ep.alpha_limbs[n++] = (uint16_t)(sig & 0xFFFFULL);
                sig >>= 16;
            }
            ep.alpha_nlimbs = n;
        }
    }

    const uint64_t bbits = f64_to_u64(beta);
    ep.beta_lo = (uint32_t)(bbits & 0xFFFFFFFFULL);
    ep.beta_hi = (uint32_t)(bbits >> 32);
    if (force_general_beta) {
        ep.beta_kind = 3;
    } else if (beta == 0.0) {
        ep.beta_kind = 0;
    } else if (beta == 1.0) {
        ep.beta_kind = 1;
    } else if (beta == -1.0) {
        ep.beta_kind = 2;
    } else {
        ep.beta_kind = 3;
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

static bool inside_signed_range(const magnitude &value, const ozaki_moduli_table_t &table) {
    for (size_t k = value.size(); k > 0; --k) {
        if (value[k - 1] != table.M_half_limbs[k - 1]) {
            return value[k - 1] < table.M_half_limbs[k - 1];
        }
    }
    return (table.M_limbs[0] & 1U) != 0;
}

static magnitude limbs_from_u128(unsigned __int128 value) {
    magnitude limbs = {};
    for (size_t i = 0; value != 0 && i < limbs.size(); ++i) {
        limbs[i] = (uint16_t)value;
        value >>= 16;
    }
    return limbs;
}

static uint8_t residue_for(const magnitude &mag, int sign, uint16_t m) {
    uint32_t value = 0;
    for (auto limb = mag.rbegin(); limb != mag.rend(); ++limb) {
        value = ((value << 16) + *limb) % m;
    }
    return (uint8_t)(sign != 0 && value != 0 ? m - value : value);
}

static ozaki_mtl_crt_params_t build_crt_params(const ozaki_moduli_table_t &table, int M, int N) {
    ozaki_mtl_crt_params_t params = {};
    params.s = table.s;
    params.M = M;
    params.N = N;
    params.M_nlimbs = table.M_nlimbs;
    params.M_half_nlimbs = table.M_half_nlimbs;
    std::copy_n(table.M_limbs, table.M_nlimbs, params.M_limbs);
    std::copy_n(table.M_half_limbs, table.M_half_nlimbs, params.M_half_limbs);
    for (int t = 0; t < table.s; ++t) {
        params.Mi_yi_nlimbs[t] = table.Mi_yi_nlimbs[t];
        std::copy_n(table.Mi_yi_limbs[t], table.Mi_yi_nlimbs[t], params.Mi_yi_limbs[t]);
        params.q_weight_f32[t] = table.q_weight_f32[t];
        std::copy_n(table.fixed96_w[t], 3, params.fixed96_w[t]);
        std::copy_n(table.fixed128_w[t], 4, params.fixed128_w[t]);
    }
    return params;
}

/* ============================================================================
 * Suite 2: Exhaustive & Adversarial soft_f64_mul_u2 / soft_f64_add_u2 Testing
 * ============================================================================ */
static bool run_soft_f64_suite(
    id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLComputePipelineState> pso, size_t *tested)
{
    std::vector<soft_f64_probe_case> cases;
    cases.reserve(160000);
    auto add_pair = [&](uint64_t a, uint64_t b) {
        cases.push_back({
            (uint32_t)(a & 0xFFFFFFFFULL), (uint32_t)(a >> 32),
            (uint32_t)(b & 0xFFFFFFFFULL), (uint32_t)(b >> 32),
        });
    };

    /* 1. Special & boundary palette (all Cartesian pairs). */
    const std::vector<uint64_t> palette = {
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

    /* 2. Targeted addition rounding ties, near-ties, cancellation, & exponent diff sweep. */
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

    /* 3. Targeted multiplication subnormal/underflow/overflow/32-bit-split boundaries. */
    for (int eb = -1075; eb <= -1010; ++eb) {
        /* Pick a ~ 2^0 and b ~ 2^eb (split across normal*tiny and subnormal*normal). */
        int e1 = eb / 2;
        int e2 = eb - e1;
        auto encode_exp_sig = [](int exp_unb, uint64_t frac) -> uint64_t {
            if (exp_unb < -1022) {
                int sh = -1022 - exp_unb;
                uint64_t sub = ((1ULL << 52) | frac) >> sh;
                return make_f64_bits(0, 0, sub == 0 ? 1ULL : sub);
            }
            return make_f64_bits(0, (uint64_t)(exp_unb + 1023), frac);
        };
        for (uint64_t fa : {0ULL, 1ULL, 0x0008000000000000ULL, 0x000FFFFFFFFFFFFFULL}) {
            for (uint64_t fb : {0ULL, 1ULL, 0x0008000000000000ULL, 0x000FFFFFFFFFFFFFULL}) {
                uint64_t a = encode_exp_sig(e1, fa);
                uint64_t b = encode_exp_sig(e2, fb);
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

    /* 4. 135,000 deterministic PRNG pairs across targeted regimes. */
    uint64_t rng = 0x20261126CAFEBABEULL;
    /* 4a: 45,000 full 64-bit random pairs (normals, subnormals, inf, nan). */
    for (int i = 0; i < 45000; ++i) {
        add_pair(splitmix64(rng), splitmix64(rng));
    }
    /* 4b: 45,000 close-exponent pairs (|ea - eb| <= 58) for dense addition rounding stress. */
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
    /* 4c: 25,000 subnormal / near-subnormal pairs (underflow & subnormal-to-normal transitions). */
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
    /* 4d: 20,000 exact-tie biased pairs (low mantissa bits sparse/trailing zeros). */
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

    const uint32_t count = (uint32_t)cases.size();
    auto opts = MTLResourceStorageModeShared;
    id<MTLBuffer> in_buf = [dev newBufferWithBytes:cases.data()
        length:cases.size() * sizeof(soft_f64_probe_case) options:opts];
    id<MTLBuffer> out_buf = [dev newBufferWithLength:cases.size() * sizeof(soft_f64_probe_result) options:opts];
    if (!in_buf || !out_buf) {
        fprintf(stderr, "Failed to allocate Metal buffers for soft_f64_probe\n");
        return false;
    }

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:in_buf offset:0 atIndex:0];
    [enc setBuffer:out_buf offset:0 atIndex:1];
    [enc setBytes:&count length:sizeof(count) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(count, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(pso.threadExecutionWidth, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "soft_f64_probe dispatch failed: %s\n", cb.error.localizedDescription.UTF8String);
        return false;
    }

    const auto *res = (const soft_f64_probe_result *)out_buf.contents;
    size_t mul_mismatches = 0;
    size_t add_mismatches = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        uint64_t a = ((uint64_t)cases[i].a_hi << 32) | cases[i].a_lo;
        uint64_t b = ((uint64_t)cases[i].b_hi << 32) | cases[i].b_lo;
        uint64_t got_mul = ((uint64_t)res[i].mul_hi << 32) | res[i].mul_lo;
        uint64_t got_add = ((uint64_t)res[i].add_hi << 32) | res[i].add_lo;
        uint64_t want_mul = native_f64_mul_bits(a, b);
        uint64_t want_add = native_f64_add_bits(a, b);
        if (got_mul != want_mul) {
            if (mul_mismatches < 10) {
                fprintf(stderr, "soft_f64_mul mismatch #%zu: a=%016llx b=%016llx got=%016llx want=%016llx\n",
                        i, (unsigned long long)a, (unsigned long long)b,
                        (unsigned long long)got_mul, (unsigned long long)want_mul);
            }
            ++mul_mismatches;
        }
        if (got_add != want_add) {
            if (add_mismatches < 10) {
                fprintf(stderr, "soft_f64_add mismatch #%zu: a=%016llx b=%016llx got=%016llx want=%016llx\n",
                        i, (unsigned long long)a, (unsigned long long)b,
                        (unsigned long long)got_add, (unsigned long long)want_add);
            }
            ++add_mismatches;
        }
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

/* ============================================================================
 * Suite 3 & 4: crt_probe_epilogue Across s=2..24, Modes, Alpha/Beta, & Discriminator
 * ============================================================================ */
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
    magnitude near_half = {};
    std::copy_n(table.M_half_limbs, table.M_half_nlimbs, near_half.begin());
    if ((table.M_limbs[0] & 1U) == 0) {
        for (auto &limb : near_half) {
            if (limb-- != 0) break;
        }
    }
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
        magnitude m = {};
        int n = 1 + (int)(splitmix64(rng) % (uint64_t)std::max(1, table.M_half_nlimbs));
        for (int k = 0; k < n; ++k) {
            m[(size_t)k] = (uint16_t)(splitmix64(rng) & 0xFFFFULL);
        }
        /* Shrink top limb if needed so it fits inside signed range. */
        while (!inside_signed_range(m, table)) {
            m[(size_t)(n - 1)] >>= 1;
        }
        int sign = (int)(splitmix64(rng) & 1ULL);
        int scale = (int)(splitmix64(rng) % 2200ULL) - 1150;
        add("rand_" + std::to_string(idx), m, sign, scale, c_olds[(size_t)idx % 8]);
    }
    return all;
}

static bool dispatch_crt_probe_epilogue(
    id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLComputePipelineState> pso,
    const ozaki_moduli_table_t &table, int words, const std::vector<epilogue_case> &tests,
    const ozaki_mtl_crt_epilogue_t &ep, bool poison_c_for_beta0, size_t *tested)
{
    std::vector<uint8_t> residues((size_t)table.s * tests.size());
    std::vector<int32_t> scales(tests.size());
    const uint32_t stride = ep.c_col_stride;
    const uint64_t kPoisonNaN = 0x7FF80000DEADBEEFULL;
    const uint64_t kPoisonSNaN = 0x7FF00000DEADBEEFULL;
    std::vector<uint64_t> c_buf_host(tests.size() * (size_t)stride, kPoisonNaN);

    for (size_t i = 0; i < tests.size(); ++i) {
        scales[i] = tests[i].scale;
        for (int t = 0; t < table.s; ++t) {
            residues[(size_t)t * tests.size() + i] = residue_for(tests[i].mag, tests[i].sign, table.m[t]);
        }
        if (ep.beta_kind == 0 && poison_c_for_beta0) {
            c_buf_host[i * (size_t)stride] = (i & 1) ? kPoisonSNaN : kPoisonNaN;
        } else {
            c_buf_host[i * (size_t)stride] = tests[i].c_old_bits;
        }
    }

    ozaki_mtl_crt_params_t params = build_crt_params(table, 1, (int)tests.size());
    auto opts = MTLResourceStorageModeShared;
    id<MTLBuffer> rem = [dev newBufferWithBytes:residues.data() length:residues.size() options:opts];
    id<MTLBuffer> scale = [dev newBufferWithBytes:scales.data()
        length:scales.size() * sizeof(scales[0]) options:opts];
    id<MTLBuffer> c_buf = [dev newBufferWithBytes:c_buf_host.data()
        length:c_buf_host.size() * sizeof(uint64_t) options:opts];
    if (!rem || !scale || !c_buf) return false;

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:rem offset:0 atIndex:0];
    [enc setBuffer:scale offset:0 atIndex:1];
    [enc setBuffer:c_buf offset:0 atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:3];
    [enc setBytes:&ep length:sizeof(ep) atIndex:4];
    [enc setBytes:&words length:sizeof(words) atIndex:5];
    [enc dispatchThreads:MTLSizeMake(tests.size(), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(pso.threadExecutionWidth, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "crt_probe_epilogue dispatch failed: %s\n", cb.error.localizedDescription.UTF8String);
        return false;
    }

    const auto *actual = (const uint64_t *)c_buf.contents;
    for (size_t i = 0; i < tests.size(); ++i) {
        int nmag = trim_host_limbs(tests[i].mag.data(), (int)tests[i].mag.size());
        uint64_t want = expected_epilogue_f64_bits(
            tests[i].sign, tests[i].mag.data(), nmag, tests[i].scale, tests[i].c_old_bits, ep);
        uint64_t got = actual[i * (size_t)stride];
        if (got != want) {
            fprintf(stderr,
                    "crt_probe_epilogue mismatch s=%d words=%d ak=%d bk=%d case=%s: got=%016llx want=%016llx\n",
                    table.s, words, ep.alpha_kind, ep.beta_kind, tests[i].name.c_str(),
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
    id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLComputePipelineState> pso, size_t *tested)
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

    auto test_table = [&](const ozaki_moduli_table_t &table, bool full_matrix) -> bool {
        auto tests = build_epilogue_cases(table);
        std::vector<int> modes = {0};
        for (int w : {3, 4}) {
            if (ozaki_fixed_mod1_is_exact_safe(&table, w)) modes.push_back(w);
        }
        for (int words : modes) {
            if (full_matrix) {
                for (double alpha : alphas) {
                    for (double beta : betas) {
                        uint32_t stride = (beta == 0.0) ? 3u : 1u;
                        auto ep = make_epilogue(alpha, beta, 1u, stride, false);
                        if (!dispatch_crt_probe_epilogue(dev, queue, pso, table, words, tests, ep, true, tested)) {
                            return false;
                        }
                    }
                    /* Also explicitly test beta = -0.0 through beta_kind == 3 (general multiply path). */
                    auto ep_neg0 = make_epilogue(alpha, -0.0, 1u, 1u, true);
                    if (!dispatch_crt_probe_epilogue(dev, queue, pso, table, words, tests, ep_neg0, false, tested)) {
                        return false;
                    }
                }
            } else {
                /* Representative sweep covering all alpha_kind (0..3) & beta_kind (0..3) on every s=2..24. */
                const double sub_alphas[] = {1.0, -1.0, 0.5, -2.0, 1.5, 0.1, 1e-300, 1e300, odd53_max};
                const double sub_betas[] = {0.0, 1.0, -1.0, 0.25, 0.1, -0.0};
                for (size_t i = 0; i < sizeof(sub_alphas) / sizeof(sub_alphas[0]); ++i) {
                    double alpha = sub_alphas[i];
                    double beta = sub_betas[i % (sizeof(sub_betas) / sizeof(sub_betas[0]))];
                    auto ep = make_epilogue(alpha, beta, 1u, 2u, false);
                    if (!dispatch_crt_probe_epilogue(dev, queue, pso, table, words, tests, ep, true, tested)) {
                        return false;
                    }
                }
                /* Also test beta=0 with NaN poison on odd53_max and 0.1 for every s. */
                for (double alpha : {0.1, odd53_max}) {
                    auto ep = make_epilogue(alpha, 0.0, 1u, 1u, false);
                    if (!dispatch_crt_probe_epilogue(dev, queue, pso, table, words, tests, ep, true, tested)) {
                        return false;
                    }
                }
            }
        }
        return true;
    };

    for (int s = 2; s <= OZAKI_MTL_MAX_MODULI; ++s) {
        @autoreleasepool {
            ozaki_moduli_table_t table = {};
            if (ozaki_init_moduli_table(s, &table) != 0) return false;
            /* Full Cartesian alpha x beta on key s values (incl. fixed96/128, specialized s=14/16, max s=24). */
            bool full = (s == 2 || s == 10 || s == 14 || s == 16 || s == 24);
            if (!test_table(table, full)) return false;
        }
    }

    /* Custom moduli tables (matching test_metal_phase3_crt.mm specialized vs general widths). */
    ozaki_moduli_table_t standard = {};
    if (ozaki_init_moduli_table(16, &standard) != 0) return false;
    const struct {
        int s;
        uint16_t first, second, last;
    } custom_cases[] = {
        {14, 2, 3, 101},
        {14, 2, 3, 197},
        {14, 3, 5, 197},
        {16, 2, 3, 191},
        {16, 2, 5, 191},
        {16, 3, 5, 191},
    };
    for (const auto &c : custom_cases) {
        uint16_t moduli[16];
        std::copy_n(standard.m, c.s, moduli);
        moduli[0] = c.first;
        moduli[1] = c.second;
        moduli[c.s - 1] = c.last;
        ozaki_moduli_table_t table = {};
        if (ozaki_init_custom_moduli_table(c.s, moduli, &table) != 0) return false;
        if (!test_table(table, false)) return false;
    }

    printf("  [PASS] crt_probe_epilogue across s=2..24 + custom moduli + FIXED_MOD1_96/128 (%zu cases)\n", *tested);
    return true;
}

/* ============================================================================
 * Suite 4: Non-Vacuous Single-vs-Double Rounding Discriminator Verification
 * ============================================================================ */
static bool run_single_vs_double_rounding_suite(
    id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLComputePipelineState> pso, size_t *tested)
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

    /* Verify non-vacuousness on host AND exact GPU match across s=10 (incl. fixed96/128), 14, 16, 24. */
    size_t disc_checked = 0;
    for (int s : {10, 14, 16, 24}) {
        ozaki_moduli_table_t table = {};
        if (ozaki_init_moduli_table(s, &table) != 0) return false;
        std::vector<int> modes = {0};
        for (int w : {3, 4}) {
            if (ozaki_fixed_mod1_is_exact_safe(&table, w)) modes.push_back(w);
        }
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
            for (int words : modes) {
                if (!dispatch_crt_probe_epilogue(dev, queue, pso, table, words, one, ep, true, &disc_checked)) {
                    return false;
                }
            }
        }
    }
    *tested += disc_checked;
    printf("  [PASS] Single-vs-double rounding discriminators (%zu non-vacuous GPU checks across s=10,14,16,24)\n",
           disc_checked);
    return true;
}

/* ============================================================================
 * Suite 5: Direct Production 2D Epilogue Kernels (Strided C_out + NaN Guard)
 * ============================================================================ */
static bool run_production_epilogue_kernels_suite(
    id<MTLDevice> dev, id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pso_limb16,
    id<MTLComputePipelineState> pso_mod96,
    id<MTLComputePipelineState> pso_mod128,
    size_t *tested)
{
    struct kernel_cfg {
        const char *name;
        id<MTLComputePipelineState> pso;
        int s;
    };
    const kernel_cfg cfgs[] = {
        {"crt_limb16_epilogue_u2 (s=14)", pso_limb16, 14},
        {"crt_limb16_epilogue_u2 (s=16)", pso_limb16, 16},
        {"crt_limb16_epilogue_u2 (s=24)", pso_limb16, 24},
        {"crt_fixed_mod1_96_epilogue_u2 (s=10)", pso_mod96, 10},
        {"crt_fixed_mod1_128_epilogue_u2 (s=14)", pso_mod128, 14},
    };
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

    for (const auto &cfg : cfgs) {
        ozaki_moduli_table_t table = {};
        if (ozaki_init_moduli_table(cfg.s, &table) != 0) return false;

        std::vector<int32_t> mu(M), nu(N);
        for (int r = 0; r < M; ++r) mu[(size_t)r] = (int32_t)(splitmix64(rng) % 60ULL) - 30;
        for (int c = 0; c < N; ++c) nu[(size_t)c] = (int32_t)(splitmix64(rng) % 60ULL) - 30;

        std::vector<magnitude> mags((size_t)M * (size_t)N);
        std::vector<int> signs((size_t)M * (size_t)N);
        std::vector<uint8_t> c_rem((size_t)table.s * (size_t)M * (size_t)N);
        for (int r = 0; r < M; ++r) {
            for (int c = 0; c < N; ++c) {
                size_t idx = (size_t)r * (size_t)N + (size_t)c;
                if (idx == 0) {
                    mags[idx] = {};
                    signs[idx] = 0;
                } else {
                    int nl = 1 + (int)(splitmix64(rng) % (uint64_t)std::max(1, table.M_half_nlimbs));
                    for (int k = 0; k < nl; ++k) mags[idx][(size_t)k] = (uint16_t)(splitmix64(rng) & 0xFFFFULL);
                    while (!inside_signed_range(mags[idx], table)) mags[idx][(size_t)(nl - 1)] >>= 1;
                    signs[idx] = (int)(splitmix64(rng) & 1ULL);
                }
                for (int t = 0; t < table.s; ++t) {
                    c_rem[(size_t)t * (size_t)(M * N) + idx] = residue_for(mags[idx], signs[idx], table.m[t]);
                }
            }
        }

        ozaki_mtl_crt_params_t params = build_crt_params(table, M, N);
        auto opts = MTLResourceStorageModeShared;
        id<MTLBuffer> buf_rem = [dev newBufferWithBytes:c_rem.data() length:c_rem.size() options:opts];
        id<MTLBuffer> buf_mu = [dev newBufferWithBytes:mu.data() length:mu.size() * sizeof(int32_t) options:opts];
        id<MTLBuffer> buf_nu = [dev newBufferWithBytes:nu.data() length:nu.size() * sizeof(int32_t) options:opts];
        if (!buf_rem || !buf_mu || !buf_nu) return false;

        for (const auto &lay : layouts) {
            for (const auto &ab : ab_pairs) {
                auto ep = make_epilogue(ab.first, ab.second, lay.row_stride, lay.col_stride);
                std::vector<uint64_t> c_host(lay.total_elems, kSentinelNaN);
                std::vector<bool> is_active(lay.total_elems, false);

                for (int r = 0; r < M; ++r) {
                    for (int c = 0; c < N; ++c) {
                        size_t c_idx = (size_t)r * (size_t)lay.row_stride + (size_t)c * (size_t)lay.col_stride;
                        is_active[c_idx] = true;
                        if (ep.beta_kind == 0) {
                            /* Poison active C_out with NaN to verify beta==0 never reads C_out. */
                            c_host[c_idx] = kSentinelNaN;
                        } else {
                            size_t elem = (size_t)r * (size_t)N + (size_t)c;
                            if (elem % 7 == 0) {
                                /* Force exact cancellation C_old = -P when beta == 1. */
                                int nmag = trim_host_limbs(mags[elem].data(), (int)mags[elem].size());
                                uint64_t p_bits = expected_alpha_mul_f64_bits(
                                    signs[elem], mags[elem].data(), nmag, -(mu[(size_t)r] + nu[(size_t)c]), ep);
                                c_host[c_idx] = p_bits ^ 0x8000000000000000ULL;
                            } else if (elem % 7 == 1) {
                                c_host[c_idx] = 0x8000000000000000ULL; /* -0.0 */
                            } else {
                                uint64_t rv = splitmix64(rng);
                                uint64_t bexp = 980ULL + (rv % 90ULL);
                                c_host[c_idx] = make_f64_bits(rv >> 63, bexp, splitmix64(rng));
                            }
                        }
                    }
                }

                id<MTLBuffer> buf_c = [dev newBufferWithBytes:c_host.data()
                    length:c_host.size() * sizeof(uint64_t) options:opts];
                if (!buf_c) return false;

                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (!enc) return false;
                [enc setComputePipelineState:cfg.pso];
                [enc setBuffer:buf_rem offset:0 atIndex:0];
                [enc setBuffer:buf_mu offset:0 atIndex:1];
                [enc setBuffer:buf_nu offset:0 atIndex:2];
                [enc setBuffer:buf_c offset:0 atIndex:3];
                [enc setBytes:&params length:sizeof(params) atIndex:4];
                [enc setBytes:&ep length:sizeof(ep) atIndex:5];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)M, 1)
                    threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    fprintf(stderr, "%s dispatch failed: %s\n",
                            cfg.name, cb.error.localizedDescription.UTF8String);
                    return false;
                }

                const auto *got_c = (const uint64_t *)buf_c.contents;
                for (int r = 0; r < M; ++r) {
                    for (int c = 0; c < N; ++c) {
                        size_t elem = (size_t)r * (size_t)N + (size_t)c;
                        size_t c_idx = (size_t)r * (size_t)lay.row_stride + (size_t)c * (size_t)lay.col_stride;
                        int nmag = trim_host_limbs(mags[elem].data(), (int)mags[elem].size());
                        uint64_t want = expected_epilogue_f64_bits(
                            signs[elem], mags[elem].data(), nmag,
                            -(mu[(size_t)r] + nu[(size_t)c]), c_host[c_idx], ep);
                        if (got_c[c_idx] != want) {
                            fprintf(stderr,
                                    "%s %s (alpha=%g, beta=%g) mismatch at (%d,%d): got=%016llx want=%016llx\n",
                                    cfg.name, lay.name, ab.first, ab.second, r, c,
                                    (unsigned long long)got_c[c_idx], (unsigned long long)want);
                            return false;
                        }
                    }
                }
                for (size_t idx = 0; idx < lay.total_elems; ++idx) {
                    if (!is_active[idx] && got_c[idx] != kSentinelNaN) {
                        fprintf(stderr, "%s %s clobbered inactive/padding slot %zu!\n", cfg.name, lay.name, idx);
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

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "No Metal device for Phase 4 soft-FP64 / CRT epilogue verification\n");
            return 77;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        const char *configured = std::getenv("OZAKI_SHADER_DIR");
        NSString *dir = configured ? @(configured) : @"csrc/metal/shaders";
        NSError *error = nil;
        NSString *source = [NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:@"ozaki_crt.metal"]
            encoding:NSUTF8StringEncoding error:&error];
        NSString *header = [NSString stringWithContentsOfFile:
            [dir stringByAppendingPathComponent:@"../ozaki_metal_shared.h"]
            encoding:NSUTF8StringEncoding error:&error];
        if (!queue || !source || !header) {
            fprintf(stderr, "Cannot read CRT shader sources or create command queue\n");
            return 1;
        }
        source = [source stringByReplacingOccurrencesOfString:@"#include \"ozaki_metal_shared.h\"" withString:header];

        /* 1. Verify production compilation (WITHOUT OZAKI_CRT_INTEGER_PROBE). */
        MTLCompileOptions *prod_opts = [[MTLCompileOptions alloc] init];
        prod_opts.languageVersion = MTLLanguageVersion4_0;
        prod_opts.mathMode = MTLMathModeSafe;
        error = nil;
        id<MTLLibrary> prod_lib = [dev newLibraryWithSource:source options:prod_opts error:&error];
        if (!prod_lib) {
            fprintf(stderr, "Production compile of ozaki_crt.metal failed: %s\n",
                    error ? error.localizedDescription.UTF8String : "unknown");
            return 1;
        }
        if (error) {
            fprintf(stderr, "Production compile warnings in ozaki_crt.metal:\n%s\n",
                    error.localizedDescription.UTF8String);
            return 1;
        }
        auto make_pso = [&](id<MTLLibrary> lib, NSString *name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) {
                fprintf(stderr, "Missing Metal kernel: %s\n", name.UTF8String);
                return nil;
            }
            NSError *e = nil;
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
            if (!p) {
                fprintf(stderr, "Failed to create PSO for %s: %s\n",
                        name.UTF8String, e ? e.localizedDescription.UTF8String : "unknown");
            }
            return p;
        };
        /* Ensure existing fast-path kernels and new register-only fast CRT remain compilable. */
        if (!make_pso(prod_lib, @"crt_limb16_to_u2") ||
            !make_pso(prod_lib, @"crt_fixed_mod1_96_to_u2") ||
            !make_pso(prod_lib, @"crt_fixed_mod1_128_to_u2")) {
            return 1;
        }
        id<MTLComputePipelineState> pso_limb16_fast = make_pso(prod_lib, @"crt_limb16_fast_u2");
        id<MTLComputePipelineState> pso_limb16_ep = make_pso(prod_lib, @"crt_limb16_epilogue_u2");
        id<MTLComputePipelineState> pso_mod96_ep  = make_pso(prod_lib, @"crt_fixed_mod1_96_epilogue_u2");
        id<MTLComputePipelineState> pso_mod128_ep = make_pso(prod_lib, @"crt_fixed_mod1_128_epilogue_u2");
        if (!pso_limb16_fast || !pso_limb16_ep || !pso_mod96_ep || !pso_mod128_ep) return 1;

        /* 2. Compile probe library with OZAKI_CRT_INTEGER_PROBE=1 and MTLMathModeSafe. */
        MTLCompileOptions *probe_opts = [[MTLCompileOptions alloc] init];
        probe_opts.languageVersion = MTLLanguageVersion4_0;
        probe_opts.mathMode = MTLMathModeSafe;
        probe_opts.preprocessorMacros = @{@"OZAKI_CRT_INTEGER_PROBE": @1};
        error = nil;
        id<MTLLibrary> probe_lib = [dev newLibraryWithSource:source options:probe_opts error:&error];
        if (!probe_lib) {
            fprintf(stderr, "Probe compile of ozaki_crt.metal failed: %s\n",
                    error ? error.localizedDescription.UTF8String : "unknown");
            return 1;
        }
        if (error) {
            fprintf(stderr, "Probe compile warnings in ozaki_crt.metal:\n%s\n",
                    error.localizedDescription.UTF8String);
            return 1;
        }
        id<MTLComputePipelineState> pso_soft_f64 = make_pso(probe_lib, @"soft_f64_probe");
        id<MTLComputePipelineState> pso_crt_ep   = make_pso(probe_lib, @"crt_probe_epilogue");
        if (!pso_soft_f64 || !pso_crt_ep) return 1;

        printf("Running Metal GPU Phase 4 soft-FP64 & CRT epilogue verification on %s...\n",
               dev.name.UTF8String);

        size_t total_soft = 0, total_crt = 0, total_disc = 0, total_prod = 0;
        if (!run_soft_f64_suite(dev, queue, pso_soft_f64, &total_soft)) return 1;
        if (!run_crt_epilogue_suite(dev, queue, pso_crt_ep, &total_crt)) return 1;
        if (!run_single_vs_double_rounding_suite(dev, queue, pso_crt_ep, &total_disc)) return 1;
        if (!run_production_epilogue_kernels_suite(
                dev, queue, pso_limb16_ep, pso_mod96_ep, pso_mod128_ep, &total_prod)) {
            return 1;
        }
        /* Also verify crt_limb16_fast_u2 matches crt_limb16_to_u2 bit-for-bit across s in {10, 14, 16, 20}. */
        id<MTLComputePipelineState> pso_limb16_ref = make_pso(prod_lib, @"crt_limb16_to_u2");
        if (!pso_limb16_ref) return 1;
        {
            const int M = 19, N = 29;
            uint64_t rng_fast = 0x13579BDF2468ACE0ULL;
            for (int s_val : {10, 14, 16, 20}) {
                ozaki_moduli_table_t tbl = {};
                if (ozaki_init_moduli_table(s_val, &tbl) != 0) return 1;
                std::vector<int32_t> mu(M), nu(N);
                for (int r = 0; r < M; ++r) mu[(size_t)r] = (int32_t)(splitmix64(rng_fast) % 240ULL) - 120;
                for (int c = 0; c < N; ++c) nu[(size_t)c] = (int32_t)(splitmix64(rng_fast) % 240ULL) - 120;
                std::vector<uint8_t> c_rem((size_t)tbl.s * (size_t)M * (size_t)N);
                for (int r = 0; r < M; ++r) {
                    for (int c = 0; c < N; ++c) {
                        size_t idx = (size_t)r * (size_t)N + (size_t)c;
                        magnitude mag = {};
                        int sign = 0;
                        if (idx == 0) {
                            /* exact zero */
                        } else if (idx == 1) {
                            /* exact M_half boundary */
                            for (int k = 0; k < tbl.M_half_nlimbs; ++k) mag[(size_t)k] = tbl.M_half_limbs[k];
                            sign = 0;
                        } else if (idx == 2) {
                            /* exact -M_half boundary */
                            for (int k = 0; k < tbl.M_half_nlimbs; ++k) mag[(size_t)k] = tbl.M_half_limbs[k];
                            sign = 1;
                        } else {
                            int nl = 1 + (int)(splitmix64(rng_fast) % (uint64_t)std::max(1, tbl.M_half_nlimbs));
                            for (int k = 0; k < nl; ++k) mag[(size_t)k] = (uint16_t)(splitmix64(rng_fast) & 0xFFFFULL);
                            while (!inside_signed_range(mag, tbl)) mag[(size_t)(nl - 1)] >>= 1;
                            sign = (int)(splitmix64(rng_fast) & 1ULL);
                        }
                        for (int t = 0; t < tbl.s; ++t) {
                            c_rem[(size_t)t * (size_t)(M * N) + idx] = residue_for(mag, sign, tbl.m[t]);
                        }
                    }
                }
                ozaki_mtl_crt_params_t params = build_crt_params(tbl, M, N);
                auto opts = MTLResourceStorageModeShared;
                id<MTLBuffer> b_rem = [dev newBufferWithBytes:c_rem.data() length:c_rem.size() options:opts];
                id<MTLBuffer> b_mu  = [dev newBufferWithBytes:mu.data() length:mu.size() * sizeof(int32_t) options:opts];
                id<MTLBuffer> b_nu  = [dev newBufferWithBytes:nu.data() length:nu.size() * sizeof(int32_t) options:opts];
                id<MTLBuffer> b_ref = [dev newBufferWithLength:(size_t)M * (size_t)N * sizeof(uint64_t) options:opts];
                id<MTLBuffer> b_fst = [dev newBufferWithLength:(size_t)M * (size_t)N * sizeof(uint64_t) options:opts];
                if (!b_rem || !b_mu || !b_nu || !b_ref || !b_fst) return 1;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (!cb || !enc) return 1;
                [enc setComputePipelineState:pso_limb16_ref];
                [enc setBuffer:b_rem offset:0 atIndex:0];
                [enc setBuffer:b_mu offset:0 atIndex:1];
                [enc setBuffer:b_nu offset:0 atIndex:2];
                [enc setBuffer:b_ref offset:0 atIndex:3];
                [enc setBytes:&params length:sizeof(params) atIndex:4];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)M, 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [enc setComputePipelineState:pso_limb16_fast];
                [enc setBuffer:b_rem offset:0 atIndex:0];
                [enc setBuffer:b_mu offset:0 atIndex:1];
                [enc setBuffer:b_nu offset:0 atIndex:2];
                [enc setBuffer:b_fst offset:0 atIndex:3];
                [enc setBytes:&params length:sizeof(params) atIndex:4];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)M, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) return 1;
                if (std::memcmp(b_ref.contents, b_fst.contents, (size_t)M * (size_t)N * sizeof(uint64_t)) != 0) {
                    fprintf(stderr, "crt_limb16_fast_u2 diverged from crt_limb16_to_u2 at s=%d\n", s_val);
                    return 1;
                }
                total_prod += (size_t)(M * N);
            }
            printf("  [PASS] crt_limb16_fast_u2 bit-exact parity vs crt_limb16_to_u2 (s in {10,14,16,20})\n");
        }

        printf("ALL Metal GPU Phase 4 soft-FP64 & CRT epilogue checks PASSED "
               "(soft_f64=%zu pairs, crt_epilogue=%zu, discriminators=%zu, prod_2d=%zu)\n",
               total_soft, total_crt, total_disc, total_prod);
    }
    return 0;
}
