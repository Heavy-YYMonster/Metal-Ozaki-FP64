#pragma STDC FP_CONTRACT OFF
#include "ozaki.h"

#ifdef OZAKI_HAVE_MPFR
#include <gmp.h>
#include <mpfr.h>
#endif

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            g_failures++;                                                            \
        }                                                                            \
    } while (0)

static inline uint64_t f64_to_u64(double x) {
    uint64_t u = 0ULL;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline double u64_to_f64(uint64_t u) {
    double x = 0.0;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static inline uint64_t pair_to_u64(ozaki_u32pair_t p) {
    return ((uint64_t)p.hi << 32) | (uint64_t)p.lo;
}

static inline ozaki_u32pair_t u64_to_pair(uint64_t u) {
    ozaki_u32pair_t p;
    p.lo = (uint32_t)(u & 0xFFFFFFFFULL);
    p.hi = (uint32_t)(u >> 32);
    return p;
}

/* Prevent constant folding or FMA contraction when obtaining native IEEE-754 reference */
__attribute__((noinline))
static uint64_t native_f64_mul_bits(uint64_t ua, uint64_t ub) {
    volatile double a = u64_to_f64(ua);
    volatile double b = u64_to_f64(ub);
    volatile double c = a * b;
    return f64_to_u64(c);
}

__attribute__((noinline))
static uint64_t native_f64_add_bits(uint64_t ua, uint64_t ub) {
    volatile double a = u64_to_f64(ua);
    volatile double b = u64_to_f64(ub);
    volatile double c = a + b;
    return f64_to_u64(c);
}

static uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static int is_nan_u64(uint64_t u) {
    return (((u >> 52) & 0x7FFULL) == 0x7FFULL) && ((u & 0x000FFFFFFFFFFFFFULL) != 0ULL);
}

static int verify_soft_pair(uint64_t ua, uint64_t ub, uint64_t *mul_mismatches, uint64_t *add_mismatches) {
    ozaki_u32pair_t pa = u64_to_pair(ua);
    ozaki_u32pair_t pb = u64_to_pair(ub);

    uint64_t got_mul = pair_to_u64(ozaki_soft_f64_mul(pa, pb));
    uint64_t ref_mul = native_f64_mul_bits(ua, ub);
    int mul_ok = (is_nan_u64(ref_mul))
        ? (is_nan_u64(got_mul) && ((got_mul & 0x0008000000000000ULL) != 0ULL))
        : (got_mul == ref_mul);
    if (!mul_ok) {
        if (*mul_mismatches < 10) {
            fprintf(stderr, "MUL MISMATCH: a=0x%016llx b=0x%016llx got=0x%016llx ref=0x%016llx\n",
                    (unsigned long long)ua, (unsigned long long)ub,
                    (unsigned long long)got_mul, (unsigned long long)ref_mul);
        }
        (*mul_mismatches)++;
    }

    uint64_t got_add = pair_to_u64(ozaki_soft_f64_add(pa, pb));
    uint64_t ref_add = native_f64_add_bits(ua, ub);
    int add_ok = (is_nan_u64(ref_add))
        ? (is_nan_u64(got_add) && ((got_add & 0x0008000000000000ULL) != 0ULL))
        : (got_add == ref_add);
    if (!add_ok) {
        if (*add_mismatches < 10) {
            fprintf(stderr, "ADD MISMATCH: a=0x%016llx b=0x%016llx got=0x%016llx ref=0x%016llx\n",
                    (unsigned long long)ua, (unsigned long long)ub,
                    (unsigned long long)got_add, (unsigned long long)ref_add);
        }
        (*add_mismatches)++;
    }
    return mul_ok && add_ok;
}

static void test_soft_f64_mul_add_exhaustive(void) {
    printf("[Test 1] Bit-exact integer-only soft_f64_mul & soft_f64_add (adversarial + 120,000 random)...\n");

    const uint64_t specials[] = {
        0x0000000000000000ULL, /* +0.0 */
        0x8000000000000000ULL, /* -0.0 */
        0x0000000000000001ULL, /* +DBL_TRUE_MIN */
        0x8000000000000001ULL, /* -DBL_TRUE_MIN */
        0x0000000000000002ULL, /* +2*DBL_TRUE_MIN */
        0x8000000000000002ULL, /* -2*DBL_TRUE_MIN */
        0x0000000000000003ULL, /* +3*DBL_TRUE_MIN */
        0x8000000000000003ULL, /* -3*DBL_TRUE_MIN */
        0x0007FFFFFFFFFFFFULL, /* DBL_MIN/2 - DBL_TRUE_MIN */
        0x0008000000000000ULL, /* +DBL_MIN/2 */
        0x8008000000000000ULL, /* -DBL_MIN/2 */
        0x0008000000000001ULL, /* DBL_MIN/2 + DBL_TRUE_MIN */
        0x000FFFFFFFFFFFFEULL, /* max_subnormal - DBL_TRUE_MIN */
        0x000FFFFFFFFFFFFFULL, /* +max_subnormal */
        0x800FFFFFFFFFFFFFULL, /* -max_subnormal */
        0x0010000000000000ULL, /* +DBL_MIN */
        0x8010000000000000ULL, /* -DBL_MIN */
        0x0010000000000001ULL, /* DBL_MIN + DBL_TRUE_MIN */
        0x8010000000000001ULL,
        0x001FFFFFFFFFFFFFULL, /* 2*DBL_MIN - DBL_TRUE_MIN */
        0x801FFFFFFFFFFFFFULL,
        0x0020000000000000ULL, /* +2*DBL_MIN */
        0x8020000000000000ULL, /* -2*DBL_MIN */
        f64_to_u64(1.0),
        f64_to_u64(-1.0),
        f64_to_u64(2.0),
        f64_to_u64(-2.0),
        f64_to_u64(0.5),
        f64_to_u64(-0.5),
        f64_to_u64(1.5),
        f64_to_u64(-1.5),
        f64_to_u64(3.0),
        f64_to_u64(-3.0),
        f64_to_u64(0.1),
        f64_to_u64(-0.1),
        f64_to_u64(0.3),
        f64_to_u64(1.0 / 3.0),
        f64_to_u64(3.141592653589793),
        f64_to_u64(nextafter(1.0, 2.0)),   /* 1 + 2^-52 (odd) */
        f64_to_u64(-nextafter(1.0, 2.0)),
        f64_to_u64(nextafter(1.0, 0.0)),   /* 1 - 2^-53 (odd) */
        f64_to_u64(-nextafter(1.0, 0.0)),
        f64_to_u64(ldexp(1.0, -52)),
        f64_to_u64(-ldexp(1.0, -52)),
        f64_to_u64(ldexp(1.0, -53)),
        f64_to_u64(-ldexp(1.0, -53)),
        f64_to_u64(nextafter(ldexp(1.0, -53), 1.0)),
        f64_to_u64(nextafter(ldexp(1.0, -53), 0.0)),
        f64_to_u64(ldexp(1.0, -54)),
        f64_to_u64(-ldexp(1.0, -54)),
        f64_to_u64(nextafter(ldexp(1.0, -54), 1.0)),
        f64_to_u64(-nextafter(ldexp(1.0, -54), 1.0)),
        f64_to_u64(nextafter(ldexp(1.0, -54), 0.0)),
        f64_to_u64(-nextafter(ldexp(1.0, -54), 0.0)),
        f64_to_u64(ldexp(1.0, -55)),
        f64_to_u64(-ldexp(1.0, -55)),
        f64_to_u64(ldexp(1.0, -56)),
        f64_to_u64(-ldexp(1.0, -56)),
        f64_to_u64(ldexp(1.0, -512)),
        f64_to_u64(ldexp(1.0, 512)),
        f64_to_u64(ldexp(1.0, 970)),
        f64_to_u64(-ldexp(1.0, 970)),
        f64_to_u64(nextafter(ldexp(1.0, 970), 0.0)),
        f64_to_u64(nextafter(ldexp(1.0, 970), INFINITY)),
        f64_to_u64(ldexp(1.0, 1023)),
        f64_to_u64(-ldexp(1.0, 1023)),
        f64_to_u64(nextafter(DBL_MAX, 0.0)),
        f64_to_u64(-nextafter(DBL_MAX, 0.0)),
        f64_to_u64(DBL_MAX),
        f64_to_u64(-DBL_MAX),
        f64_to_u64(sqrt(DBL_MAX)),
        f64_to_u64(sqrt(DBL_MIN)),
        f64_to_u64(nextafter(0.5, 1.0)),
        f64_to_u64(nextafter(0.5, 0.0)),
        0x7FF0000000000000ULL, /* +Inf */
        0xFFF0000000000000ULL, /* -Inf */
        0x7FF8000000000000ULL, /* +qNaN */
        0xFFF8000000001234ULL, /* -qNaN with payload */
        0x7FF0000000000001ULL  /* sNaN */
    };
    const size_t ns = sizeof(specials) / sizeof(specials[0]);

    uint64_t mul_mismatches = 0, add_mismatches = 0;
    for (size_t i = 0; i < ns; i++) {
        for (size_t j = 0; j < ns; j++) {
            verify_soft_pair(specials[i], specials[j], &mul_mismatches, &add_mismatches);
        }
    }

    /* Explicit IEEE-754 signed-zero, tie-to-even, cancellation, and boundary checks */
    CHECK(pair_to_u64(ozaki_soft_f64_add(u64_to_pair(0x0000000000000000ULL), u64_to_pair(0x8000000000000000ULL))) == 0x0000000000000000ULL,
          "(+0)+(-0) must be +0");
    CHECK(pair_to_u64(ozaki_soft_f64_add(u64_to_pair(0x8000000000000000ULL), u64_to_pair(0x8000000000000000ULL))) == 0x8000000000000000ULL,
          "(-0)+(-0) must be -0");
    CHECK(pair_to_u64(ozaki_soft_f64_add(ozaki_f64_to_u32pair(1.25), ozaki_f64_to_u32pair(-1.25))) == 0x0000000000000000ULL,
          "x+(-x) must be +0");
    CHECK(pair_to_u64(ozaki_soft_f64_add(u64_to_pair(0x0000000000000007ULL), u64_to_pair(0x8000000000000007ULL))) == 0x0000000000000000ULL,
          "subnormal x+(-x) must be +0");
    CHECK(pair_to_u64(ozaki_soft_f64_mul(u64_to_pair(0x8000000000000000ULL), u64_to_pair(0x8000000000000000ULL))) == 0x0000000000000000ULL,
          "(-0)*(-0) must be +0");
    CHECK(pair_to_u64(ozaki_soft_f64_mul(u64_to_pair(0x8000000000000000ULL), ozaki_f64_to_u32pair(1.0))) == 0x8000000000000000ULL,
          "(-0)*(+1) must be -0");
    CHECK(pair_to_u64(ozaki_soft_f64_add(u64_to_pair(0x000FFFFFFFFFFFFFULL), u64_to_pair(0x0000000000000001ULL))) == 0x0010000000000000ULL,
          "subnormal->normal carry failed");
    CHECK(pair_to_u64(ozaki_soft_f64_add(u64_to_pair(0x0010000000000000ULL), u64_to_pair(0x8000000000000001ULL))) == 0x000FFFFFFFFFFFFFULL,
          "normal->subnormal borrow failed");
    CHECK(pair_to_u64(ozaki_soft_f64_mul(u64_to_pair(0x0000000000000001ULL), ozaki_f64_to_u32pair(0.5))) == 0x0000000000000000ULL,
          "DBL_TRUE_MIN * 0.5 tie-to-even must be +0.0");
    CHECK(pair_to_u64(ozaki_soft_f64_mul(u64_to_pair(0x8000000000000001ULL), ozaki_f64_to_u32pair(0.5))) == 0x8000000000000000ULL,
          "-DBL_TRUE_MIN * 0.5 tie-to-even must be -0.0");
    CHECK(pair_to_u64(ozaki_soft_f64_mul(u64_to_pair(0x0000000000000003ULL), ozaki_f64_to_u32pair(0.5))) == 0x0000000000000002ULL,
          "3*DBL_TRUE_MIN * 0.5 tie-to-even must be 2*DBL_TRUE_MIN");

    /* Targeted exponent-difference sweep (diff = 0..60) with tie/near-tie patterns */
    for (int diff = 0; diff <= 60; diff++) {
        uint64_t a_even = f64_to_u64(1.0);
        uint64_t a_odd  = f64_to_u64(nextafter(1.0, 2.0));
        double b_base = ldexp(1.0, -diff);
        uint64_t b_vars[] = {
            f64_to_u64(b_base),
            f64_to_u64(-b_base),
            f64_to_u64(nextafter(b_base, 0.0)),
            f64_to_u64(-nextafter(b_base, 0.0)),
            f64_to_u64(nextafter(b_base, INFINITY)),
            f64_to_u64(-nextafter(b_base, INFINITY)),
            f64_to_u64(b_base * 1.5),
            f64_to_u64(-b_base * 1.5)
        };
        for (size_t k = 0; k < sizeof(b_vars) / sizeof(b_vars[0]); k++) {
            verify_soft_pair(a_even, b_vars[k], &mul_mismatches, &add_mismatches);
            verify_soft_pair(a_odd,  b_vars[k], &mul_mismatches, &add_mismatches);
            verify_soft_pair(a_even ^ (1ULL << 63), b_vars[k], &mul_mismatches, &add_mismatches);
            verify_soft_pair(a_odd  ^ (1ULL << 63), b_vars[k], &mul_mismatches, &add_mismatches);
        }
    }

    /* 120,000 random pairs across 4 adversarial distributions */
    uint64_t rng = 0xDEADBEEF12345678ULL;
    const int N_RAW = 40000;
    const int N_CLOSE = 40000;
    const int N_SUB = 20000;
    const int N_OVF = 20000;

    for (int i = 0; i < N_RAW; i++) {
        uint64_t ua = xorshift64(&rng);
        uint64_t ub = xorshift64(&rng);
        verify_soft_pair(ua, ub, &mul_mismatches, &add_mismatches);
    }

    for (int i = 0; i < N_CLOSE; i++) {
        uint64_t r1 = xorshift64(&rng);
        uint64_t r2 = xorshift64(&rng);
        uint64_t s1 = (r1 >> 63) << 63;
        uint64_t s2 = (r2 >> 63) << 63;
        int ea = (int)(r1 % 2047ULL);
        int delta = (int)(r2 % 121ULL) - 60;
        int eb = ea + delta;
        if (eb < 0) eb = 0;
        if (eb > 2046) eb = 2046;
        uint64_t fa = xorshift64(&rng) & 0x000FFFFFFFFFFFFFULL;
        uint64_t fb = xorshift64(&rng) & 0x000FFFFFFFFFFFFFULL;
        if ((i & 7) == 0) fb = fa; /* force exact or near cancellation */
        uint64_t ua = s1 | ((uint64_t)ea << 52) | fa;
        uint64_t ub = s2 | ((uint64_t)eb << 52) | fb;
        verify_soft_pair(ua, ub, &mul_mismatches, &add_mismatches);
    }

    for (int i = 0; i < N_SUB; i++) {
        uint64_t r1 = xorshift64(&rng);
        uint64_t r2 = xorshift64(&rng);
        uint64_t s1 = (r1 >> 63) << 63;
        uint64_t s2 = (r2 >> 63) << 63;
        int ea = (i & 1) ? 0 : (int)(r1 % 120ULL); /* subnormal or very small normal */
        int eb = (i & 2) ? (int)(r2 % 120ULL) : (1023 - 60 + (int)(r2 % 120ULL));
        uint64_t fa = xorshift64(&rng) & 0x000FFFFFFFFFFFFFULL;
        uint64_t fb = xorshift64(&rng) & 0x000FFFFFFFFFFFFFULL;
        if (ea == 0 && (i & 3) == 0) fa &= 0xFFFFULL; /* tiny subnormals */
        uint64_t ua = s1 | ((uint64_t)ea << 52) | fa;
        uint64_t ub = s2 | ((uint64_t)eb << 52) | fb;
        verify_soft_pair(ua, ub, &mul_mismatches, &add_mismatches);
    }

    for (int i = 0; i < N_OVF; i++) {
        uint64_t r1 = xorshift64(&rng);
        uint64_t r2 = xorshift64(&rng);
        uint64_t s1 = (r1 >> 63) << 63;
        uint64_t s2 = (r2 >> 63) << 63;
        int ea = (i & 1) ? (2046 - (int)(r1 % 60ULL)) : (1525 + (int)(r1 % 30ULL));
        int eb = (i & 1) ? (2046 - (int)(r2 % 60ULL)) : (1525 + (int)(r2 % 30ULL));
        uint64_t fa = xorshift64(&rng) & 0x000FFFFFFFFFFFFFULL;
        uint64_t fb = xorshift64(&rng) & 0x000FFFFFFFFFFFFFULL;
        if ((i & 7) == 0) fa = 0x000FFFFFFFFFFFFFULL;
        uint64_t ua = s1 | ((uint64_t)ea << 52) | fa;
        uint64_t ub = s2 | ((uint64_t)eb << 52) | fb;
        verify_soft_pair(ua, ub, &mul_mismatches, &add_mismatches);
    }

    uint64_t total_pairs = (uint64_t)(ns * ns) + (uint64_t)(61 * 8 * 4) +
                           (uint64_t)(N_RAW + N_CLOSE + N_SUB + N_OVF);
    printf("  Checked %llu pairs (%llu ops): mul_mismatches=%llu, add_mismatches=%llu\n",
           (unsigned long long)total_pairs, (unsigned long long)(total_pairs * 2ULL),
           (unsigned long long)mul_mismatches, (unsigned long long)add_mismatches);
    CHECK(mul_mismatches == 0ULL, "ozaki_soft_f64_mul had %llu mismatches", (unsigned long long)mul_mismatches);
    CHECK(add_mismatches == 0ULL, "ozaki_soft_f64_add had %llu mismatches", (unsigned long long)add_mismatches);
}

static void test_decompose_alpha_and_single_round_rne(void) {
    printf("[Test 2] ozaki_decompose_alpha & single-rounding ozaki_limbs_mul_alpha_to_f64_rne...\n");

    ozaki_alpha_decomp_t dec;
    /* Reject NULL and non-finite */
    CHECK(ozaki_decompose_alpha(1.0, NULL) == -1, "NULL out must fail");
    CHECK(ozaki_decompose_alpha(NAN, &dec) == -1, "NaN alpha must fail");
    CHECK(ozaki_decompose_alpha(INFINITY, &dec) == -1, "+Inf alpha must fail");
    CHECK(ozaki_decompose_alpha(-INFINITY, &dec) == -1, "-Inf alpha must fail");

    /* +-0.0 -> OZAKI_ALPHA_ZERO */
    CHECK(ozaki_decompose_alpha(0.0, &dec) == 0 && dec.kind == OZAKI_ALPHA_ZERO &&
          dec.sign == 0 && dec.mant_nlimbs == 0, "+0.0 decomp mismatch");
    CHECK(ozaki_decompose_alpha(-0.0, &dec) == 0 && dec.kind == OZAKI_ALPHA_ZERO &&
          dec.sign == 1 && dec.mant_nlimbs == 0, "-0.0 decomp mismatch");

    /* +1.0 -> OZAKI_ALPHA_ONE */
    CHECK(ozaki_decompose_alpha(1.0, &dec) == 0 && dec.kind == OZAKI_ALPHA_ONE &&
          dec.sign == 0 && dec.exp2_shift == 0 && dec.mant_nlimbs == 1 && dec.mant_limbs[0] == 1U,
          "+1.0 decomp mismatch");

    /* +-2^k -> OZAKI_ALPHA_POW2 (including -1.0, normal, and subnormal powers of 2) */
    const struct {
        double val;
        int sign;
        int exp2;
    } pow2_cases[] = {
        {-1.0, 1, 0},
        {2.0, 0, 1},
        {-2.0, 1, 1},
        {0.5, 0, -1},
        {-0.25, 1, -2},
        {DBL_MIN, 0, -1022},
        {-DBL_MIN, 1, -1022},
        {ldexp(1.0, -1023), 0, -1023},
        {-ldexp(1.0, -1023), 1, -1023},
        {DBL_TRUE_MIN, 0, -1074},
        {-DBL_TRUE_MIN, 1, -1074},
        {ldexp(1.0, 1023), 0, 1023},
        {-ldexp(1.0, 1023), 1, 1023}
    };
    for (size_t i = 0; i < sizeof(pow2_cases) / sizeof(pow2_cases[0]); i++) {
        CHECK(ozaki_decompose_alpha(pow2_cases[i].val, &dec) == 0, "pow2[%zu] failed", i);
        CHECK(dec.kind == OZAKI_ALPHA_POW2 && dec.sign == pow2_cases[i].sign &&
              dec.exp2_shift == pow2_cases[i].exp2 && dec.mant_nlimbs == 1 &&
              dec.mant_limbs[0] == 1U,
              "pow2[%zu] mismatch: kind=%d sign=%d exp2=%d nlimbs=%d l0=%u",
              i, dec.kind, dec.sign, dec.exp2_shift, dec.mant_nlimbs, dec.mant_limbs[0]);
    }

    /* General odd significands: roundtrip reconstruction must be bit-exact */
    const double gen_alphas[] = {
        1.5, -1.5, 3.0, -3.0, 0.1, -0.1, 3.141592653589793, -2.718281828459045,
        DBL_MAX, -DBL_MAX, u64_to_f64(0x000FFFFFFFFFFFFFULL), u64_to_f64(0x8000000000000003ULL),
        nextafter(1.0, 2.0), nextafter(DBL_MIN, 0.0)
    };
    for (size_t i = 0; i < sizeof(gen_alphas) / sizeof(gen_alphas[0]); i++) {
        CHECK(ozaki_decompose_alpha(gen_alphas[i], &dec) == 0, "gen[%zu] failed", i);
        CHECK(dec.kind == OZAKI_ALPHA_GENERAL && dec.mant_nlimbs >= 1 && dec.mant_nlimbs <= 4 &&
              (dec.mant_limbs[0] & 1U) == 1U,
              "gen[%zu] must be odd general significand", i);
        /* Multiply Z = 1 (scale 0) by alpha -> must recover alpha bit-for-bit */
        uint16_t one[1] = {1U};
        ozaki_u32pair_t rec = ozaki_limbs_mul_alpha_to_f64_rne(0, one, 1, 0, &dec);
        CHECK(pair_to_u64(rec) == f64_to_u64(gen_alphas[i]),
              "gen[%zu] roundtrip mismatch: got=0x%016llx want=0x%016llx",
              i, (unsigned long long)pair_to_u64(rec), (unsigned long long)f64_to_u64(gen_alphas[i]));
    }

    /* Signed-zero contract:
     * 1) Z == 0 always returns +0.0 even when alpha < 0 or z_sign == 1
     * 2) Nonzero Z underflowing to 0 preserves (z_sign ^ alpha->sign) */
    const double neg_alphas[] = {-1.0, -0.5, -0.1, -DBL_MAX, -DBL_TRUE_MIN};
    for (size_t i = 0; i < sizeof(neg_alphas) / sizeof(neg_alphas[0]); i++) {
        uint16_t zero_limbs[2] = {0U, 0U};
        CHECK(ozaki_decompose_alpha(neg_alphas[i], &dec) == 0, "neg_alpha[%zu]", i);
        ozaki_u32pair_t z0 = ozaki_limbs_mul_alpha_to_f64_rne(0, zero_limbs, 0, 0, &dec);
        ozaki_u32pair_t z1 = ozaki_limbs_mul_alpha_to_f64_rne(1, zero_limbs, 2, -500, &dec);
        CHECK(pair_to_u64(z0) == 0x0000000000000000ULL, "Z==0 (n=0) must be +0.0");
        CHECK(pair_to_u64(z1) == 0x0000000000000000ULL, "Z==0 (trimmed) must be +0.0");
    }
    {
        uint16_t one[1] = {1U};
        CHECK(ozaki_decompose_alpha(-1.0, &dec) == 0, "decomp -1");
        CHECK(pair_to_u64(ozaki_limbs_mul_alpha_to_f64_rne(0, one, 1, -1075, &dec)) == 0x8000000000000000ULL,
              "+1 * -1 * 2^-1075 underflow must be -0.0");
        CHECK(pair_to_u64(ozaki_limbs_mul_alpha_to_f64_rne(1, one, 1, -1075, &dec)) == 0x0000000000000000ULL,
              "-1 * -1 * 2^-1075 underflow must be +0.0");
        CHECK(ozaki_decompose_alpha(-3.0, &dec) == 0, "decomp -3");
        CHECK(pair_to_u64(ozaki_limbs_mul_alpha_to_f64_rne(0, one, 1, -2000, &dec)) == 0x8000000000000000ULL,
              "+1 * -3 * 2^-2000 deep underflow must be -0.0");
        /* Overflow */
        CHECK(pair_to_u64(ozaki_limbs_mul_alpha_to_f64_rne(0, one, 1, 1024, &dec)) == 0xFFF0000000000000ULL,
              "+1 * -3 * 2^1024 overflow must be -Inf");
        CHECK(pair_to_u64(ozaki_limbs_mul_alpha_to_f64_rne(1, one, 1, 1024, &dec)) == 0x7FF0000000000000ULL,
              "-1 * -3 * 2^1024 overflow must be +Inf");
        /* Extreme exponent arithmetic: must not signed-int overflow! */
        CHECK(ozaki_decompose_alpha(DBL_TRUE_MIN, &dec) == 0, "decomp DBL_TRUE_MIN");
        CHECK(pair_to_u64(ozaki_limbs_mul_alpha_to_f64_rne(1, one, 1, INT_MIN + 100, &dec)) == 0x8000000000000000ULL,
              "INT_MIN+100 + -1074 underflow must not UB and preserve -0.0");
        CHECK(ozaki_decompose_alpha(-DBL_MAX, &dec) == 0, "decomp -DBL_MAX");
        CHECK(pair_to_u64(ozaki_limbs_mul_alpha_to_f64_rne(0, one, 1, INT_MAX - 100, &dec)) == 0xFFF0000000000000ULL,
              "INT_MAX-100 + 971 overflow must not UB and yield -Inf");
    }

    /* Single-vs-double rounding discriminator #1:
     * Z = 2^53 + 1 (exact 54-bit integer), scale = 0, alpha = 3.0.
     * Q_f64 = RNE(2^53 + 1) = 2^53 (even tie rounds down).
     * Double rounding: RNE(3.0 * 2^53) = 3 * 2^53.
     * Single rounding: RNE(3 * (2^53 + 1)) = RNE(3 * 2^53 + 3) = 3 * 2^53 + 4 (ULP=4, 3 > 2)! */
    {
        uint16_t z_limbs[4] = {1U, 0U, 0U, 0x0020U}; /* 2^53 + 1 */
        CHECK(ozaki_decompose_alpha(3.0, &dec) == 0, "decomp 3.0");
        double q_f64 = ozaki_u32pair_to_f64(ozaki_limbs_to_f64_rne(0, z_limbs, 4, 0));
        double double_rounded = u64_to_f64(native_f64_mul_bits(f64_to_u64(3.0), f64_to_u64(q_f64)));
        double single_got = ozaki_u32pair_to_f64(ozaki_limbs_mul_alpha_to_f64_rne(0, z_limbs, 4, 0, &dec));
        double single_want = ldexp(3.0, 53) + 4.0;
        CHECK(f64_to_u64(single_want) != f64_to_u64(double_rounded),
              "Discriminator #1 must be non-vacuous!");
        CHECK(f64_to_u64(single_got) == f64_to_u64(single_want),
              "Discriminator #1 failed: got=%.17g (0x%016llx) want=%.17g (0x%016llx) dbl=%.17g",
              single_got, (unsigned long long)f64_to_u64(single_got),
              single_want, (unsigned long long)f64_to_u64(single_want), double_rounded);

        /* Negative alpha version */
        CHECK(ozaki_decompose_alpha(-3.0, &dec) == 0, "decomp -3.0");
        double single_neg = ozaki_u32pair_to_f64(ozaki_limbs_mul_alpha_to_f64_rne(0, z_limbs, 4, 0, &dec));
        CHECK(f64_to_u64(single_neg) == f64_to_u64(-single_want),
              "Discriminator #1 negative failed");
    }

    /* Single-vs-double rounding discriminator #2 (subnormal boundary):
     * Z = 3, scale = -1076 (value 3 * 2^-1076 = 0.75 * DBL_TRUE_MIN).
     * Q_f64 = RNE(0.75 * 2^-1074) = 1.0 * 2^-1074 = DBL_TRUE_MIN.
     * alpha = 1.5:
     * Double rounding: RNE(1.5 * DBL_TRUE_MIN) = 2 * DBL_TRUE_MIN (tie to even 2!).
     * Single rounding: RNE(1.5 * 3 * 2^-1076) = RNE(4.5 * 2^-1076) = RNE(1.125 * DBL_TRUE_MIN) = 1 * DBL_TRUE_MIN! */
    {
        uint16_t z_limbs[1] = {3U};
        CHECK(ozaki_decompose_alpha(1.5, &dec) == 0, "decomp 1.5");
        double q_f64 = ozaki_u32pair_to_f64(ozaki_limbs_to_f64_rne(0, z_limbs, 1, -1076));
        uint64_t dbl_bits = native_f64_mul_bits(f64_to_u64(1.5), f64_to_u64(q_f64));
        uint64_t sng_bits = pair_to_u64(ozaki_limbs_mul_alpha_to_f64_rne(0, z_limbs, 1, -1076, &dec));
        CHECK(dbl_bits == 0x0000000000000002ULL, "Discriminator #2 dbl_bits expected 2*DBL_TRUE_MIN");
        CHECK(sng_bits == 0x0000000000000001ULL,
              "Discriminator #2 single_got expected DBL_TRUE_MIN (1), got 0x%016llx",
              (unsigned long long)sng_bits);
    }

    /* Cross-limb tie & max-width capacity (12 limbs for s=24 and 24 limbs = OZAKI_MAX_LIMBS)
     * multiplied by 4-limb odd alpha (0.1 and DBL_MAX odd significand) */
    {
        /* Exact tie test with 12-limb Z = 2^176 + 1 and alpha = 1 + 2^-52 (4-limb odd = 2^52 + 1, exp2=-52):
         * Product = (2^176 + 1) * (2^52 + 1) = 2^228 + 2^176 + 2^52 + 1.
         * MSB = 228. Top 53 bits [228..176] = 2^52 + 1 (odd!).
         * Guard bit [175] = 0, sticky = 1 (bits 52 and 0) -> no round up -> sig53 = 2^52 + 1.
         * Now Z = 2^176 + 2^175 + 1 with alpha = 1.0 -> tie; with alpha = 3.0 -> exact known bits! */
        uint16_t z12[12];
        memset(z12, 0, sizeof(z12));
        z12[11] = 0x0001U; /* 2^176 */
        z12[0]  = 0x0001U; /* + 1 */
        CHECK(ozaki_decompose_alpha(nextafter(1.0, 2.0), &dec) == 0, "decomp 1+2^-52");
        CHECK(dec.mant_nlimbs == 4, "1+2^-52 must have 4 limbs");
        uint64_t got = pair_to_u64(ozaki_limbs_mul_alpha_to_f64_rne(0, z12, 12, -176, &dec));
        uint64_t want = f64_to_u64(nextafter(1.0, 2.0)); /* (1 + 2^-176)*(1 + 2^-52) = 1 + 2^-52 + 2^-176 + 2^-228 -> rounds to 1 + 2^-52 */
        CHECK(got == want, "12-limb * 4-limb test 1 mismatch: got=0x%016llx want=0x%016llx",
              (unsigned long long)got, (unsigned long long)want);

        /* Cross-limb exact halfway tie:
         * Z = 2^368 + 2^315 (24 limbs = OZAKI_MAX_LIMBS!), scale = -368, alpha = 1 + 2^-52?
         * Simpler exact hand-verified 24-limb * 4-limb tie:
         * Let Z = 2^368 (limb 23 = 1, 24 limbs!).
         * Let alpha = 1 + 2^-52 + 0 => exact product = 2^368 * (1 + 2^-52).
         * Let Z = 2^368 + 2^315 (exact 1 + 2^-53) and alpha = 1.0 -> tie to even 1.0.
         * Let Z = 2^368 + 2^315 + 1 (just above halfway, sticky in limb 0!) and alpha = 1.0 -> rounds UP to 1 + 2^-52! */
        uint16_t z24[OZAKI_MAX_LIMBS];
        memset(z24, 0, sizeof(z24));
        z24[23] = 0x0001U; /* bit 368 */
        z24[19] = 0x0800U; /* bit 19*16 + 11 = 315 */
        CHECK(ozaki_decompose_alpha(1.0, &dec) == 0, "decomp 1.0");
        uint64_t tie_even = pair_to_u64(ozaki_limbs_mul_alpha_to_f64_rne(0, z24, OZAKI_MAX_LIMBS, -368, &dec));
        CHECK(tie_even == f64_to_u64(1.0), "24-limb exact tie should round to even 1.0");
        z24[0] = 0x0001U; /* sticky bit 368 bits below MSB! */
        uint64_t tie_sticky = pair_to_u64(ozaki_limbs_mul_alpha_to_f64_rne(0, z24, OZAKI_MAX_LIMBS, -368, &dec));
        CHECK(tie_sticky == f64_to_u64(nextafter(1.0, 2.0)), "24-limb sticky bit in limb 0 must round up!");

        /* 24-limb * 4-limb (28-limb product > OZAKI_MAX_LIMBS!) verify zero truncation:
         * Z = 2^368 + 2^367 (limbs[23]=1, limbs[22]=0x8000 => 1.5 * 2^368)
         * alpha = (2^53 - 1) * 2^-52 = nextafter(2.0, 0.0) (4-limb odd: 0xFFFF,0xFFFF,0xFFFF,0x001F).
         * Product = 1.5 * (2 - 2^-52) * 2^368 = (3 - 1.5 * 2^-52) * 2^368.
         * At scale -368: 3 - 3 * 2^-53 = 3 - 1.5 ULP (since ULP at 2..4 is 2^-51 -> wait: ULP at [2,4) is 2^-51!).
         * Let's compute exact value of 3 - 3 * 2^-53:
         * 3.0 has sig = 3 * 2^51, ULP = 2^-51 = 4 * 2^-53.
         * 3 - 3 * 2^-53 is 0.25 ULP above (3 - 2^-51) = nextafter(3.0, 0.0)!
         * So exact RNE(3 - 3 * 2^-53) == nextafter(3.0, 0.0)! */
        memset(z24, 0, sizeof(z24));
        z24[23] = 0x0001U;
        z24[22] = 0x8000U;
        CHECK(ozaki_decompose_alpha(nextafter(2.0, 0.0), &dec) == 0, "decomp 2-2^-52");
        CHECK(dec.mant_nlimbs == 4, "2-2^-52 must be 4 limbs");
        uint64_t got28 = pair_to_u64(ozaki_limbs_mul_alpha_to_f64_rne(0, z24, OZAKI_MAX_LIMBS, -368, &dec));
        uint64_t want28 = f64_to_u64(nextafter(3.0, 0.0));
        CHECK(got28 == want28, "24x4=28-limb exact RNE mismatch: got=0x%016llx want=0x%016llx",
              (unsigned long long)got28, (unsigned long long)want28);
    }

#ifdef OZAKI_HAVE_MPFR
    /* Cross-verify 500 random wide-limb (1..24 limbs) * general alpha against MPFR */
    {
        mpfr_t mp_z, mp_a, mp_p;
        mpz_t mz;
        mpfr_init2(mp_z, 512);
        mpfr_init2(mp_a, 64);
        mpfr_init2(mp_p, 600);
        mpz_init(mz);

        uint64_t rng = 0xCAFEBABE99887766ULL;
        const double test_alphas[] = {
            1.0, -1.0, 0.5, -2.0, 1.5, 0.1, -0.1, 3.141592653589793,
            nextafter(2.0, 0.0), DBL_MIN, DBL_TRUE_MIN, -DBL_MAX, 1e-300, 1e300
        };
        const size_t na = sizeof(test_alphas) / sizeof(test_alphas[0]);
        for (int tc = 0; tc < 500; tc++) {
            int nlimbs = 1 + (int)(xorshift64(&rng) % OZAKI_MAX_LIMBS);
            uint16_t zl[OZAKI_MAX_LIMBS];
            for (int l = 0; l < nlimbs; l++) {
                zl[l] = (uint16_t)(xorshift64(&rng) & 0xFFFFULL);
            }
            int z_sign = (int)(xorshift64(&rng) & 1ULL);
            double a = test_alphas[(size_t)tc % na];
            CHECK(ozaki_decompose_alpha(a, &dec) == 0, "mpfr decomp failed");

            int exp_a = 0;
            (void)frexp(fabs(a), &exp_a);
            int target_exp = ((tc % 5) == 0) ? (-1075 + (int)(xorshift64(&rng) % 60ULL))
                           : ((tc % 5) == 1) ? (1020 + (int)(xorshift64(&rng) % 10ULL))
                           : ((int)(xorshift64(&rng) % 400ULL) - 200);
            int scale = target_exp - nlimbs * 16 - exp_a;

            ozaki_u32pair_t got = ozaki_limbs_mul_alpha_to_f64_rne(z_sign, zl, nlimbs, scale, &dec);

            mpz_set_ui(mz, 0);
            for (int l = nlimbs - 1; l >= 0; l--) {
                mpz_mul_2exp(mz, mz, 16);
                mpz_add_ui(mz, mz, zl[l]);
            }
            if (mpz_sgn(mz) == 0) {
                CHECK(pair_to_u64(got) == 0x0000000000000000ULL, "mpfr tc=%d Z==0 mismatch", tc);
                continue;
            }
            if (z_sign) mpz_neg(mz, mz);
            mpfr_set_z(mp_z, mz, MPFR_RNDN);
            mpfr_mul_2si(mp_z, mp_z, scale, MPFR_RNDN);
            mpfr_set_d(mp_a, a, MPFR_RNDN);
            mpfr_mul(mp_p, mp_z, mp_a, MPFR_RNDN);
            double want_d = mpfr_get_d(mp_p, MPFR_RNDN);
            CHECK(pair_to_u64(got) == f64_to_u64(want_d),
                  "mpfr wide-limb*alpha tc=%d nlimbs=%d a=%.17g scale=%d got=0x%016llx want=0x%016llx",
                  tc, nlimbs, a, scale,
                  (unsigned long long)pair_to_u64(got), (unsigned long long)f64_to_u64(want_d));
        }

        mpfr_clear(mp_z);
        mpfr_clear(mp_a);
        mpfr_clear(mp_p);
        mpz_clear(mz);
    }
#endif
}

/* Helper to pack logical matrix (rows x cols) into padded physical buffer according to order & trans */
static void pack_matrix_padded(
    const double *logical_rm, int log_rows, int log_cols,
    ozaki_order_t order, ozaki_transpose_t trans,
    double *phys, int ld, int pad_extra_outer, double poison) {
    int phys_outer, phys_inner;
    size_t row_stride, col_stride;
    if (order == OZAKI_ROW_MAJOR) {
        if (trans == OZAKI_NO_TRANS) {
            phys_outer = log_rows; phys_inner = log_cols;
            row_stride = (size_t)ld; col_stride = 1;
        } else {
            phys_outer = log_cols; phys_inner = log_rows;
            row_stride = 1; col_stride = (size_t)ld;
        }
    } else {
        if (trans == OZAKI_NO_TRANS) {
            phys_outer = log_cols; phys_inner = log_rows;
            row_stride = 1; col_stride = (size_t)ld;
        } else {
            phys_outer = log_rows; phys_inner = log_cols;
            row_stride = (size_t)ld; col_stride = 1;
        }
    }
    (void)phys_inner;
    size_t total = (size_t)(phys_outer + pad_extra_outer) * (size_t)ld;
    for (size_t i = 0; i < total; i++) {
        phys[i] = poison;
    }
    for (int i = 0; i < log_rows; i++) {
        for (int j = 0; j < log_cols; j++) {
            phys[(size_t)i * row_stride + (size_t)j * col_stride] =
                logical_rm[(size_t)i * (size_t)log_cols + (size_t)j];
        }
    }
}

/* High-precision reference C = alpha * A * B + beta * C0 (row-major logical matrices) */
static void ref_blas_hp(
    int M, int N, int K,
    double alpha, const double *A_rm, const double *B_rm,
    double beta, const double *C0_rm, double *C_out) {
#ifdef OZAKI_HAVE_MPFR
    mpfr_t acc, pa, pb, prod, ma, mb, mc;
    mpfr_init2(acc, 512);
    mpfr_init2(pa, 64);
    mpfr_init2(pb, 64);
    mpfr_init2(prod, 128);
    mpfr_init2(ma, 64);
    mpfr_init2(mb, 64);
    mpfr_init2(mc, 128);
    mpfr_set_d(ma, alpha, MPFR_RNDN);
    mpfr_set_d(mb, beta, MPFR_RNDN);
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            mpfr_set_zero(acc, 1);
            for (int k = 0; k < K; k++) {
                mpfr_set_d(pa, A_rm[(size_t)i * K + k], MPFR_RNDN);
                mpfr_set_d(pb, B_rm[(size_t)k * N + j], MPFR_RNDN);
                mpfr_mul(prod, pa, pb, MPFR_RNDN);
                mpfr_add(acc, acc, prod, MPFR_RNDN);
            }
            mpfr_mul(acc, acc, ma, MPFR_RNDN);
            double p = mpfr_get_d(acc, MPFR_RNDN);
            if (beta == 0.0) {
                C_out[(size_t)i * N + j] = p;
            } else {
                mpfr_set_d(mc, C0_rm[(size_t)i * N + j], MPFR_RNDN);
                mpfr_mul(mc, mc, mb, MPFR_RNDN);
                double d = mpfr_get_d(mc, MPFR_RNDN);
                C_out[(size_t)i * N + j] = p + d;
            }
        }
    }
    mpfr_clear(acc); mpfr_clear(pa); mpfr_clear(pb); mpfr_clear(prod);
    mpfr_clear(ma); mpfr_clear(mb); mpfr_clear(mc);
#else
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            double hi = 0.0, lo = 0.0;
            for (int k = 0; k < K; k++) {
                double a = A_rm[(size_t)i * K + k];
                double b = B_rm[(size_t)k * N + j];
                double p = a * b;
                double pe = fma(a, b, -p);
                double s = hi + p;
                double v = s - hi;
                double se = (hi - (s - v)) + (p - v);
                double t = lo + (pe + se);
                double nh = s + t;
                lo = t - (nh - s);
                hi = nh;
            }
            double q = hi + lo;
            double p = alpha * q;
            C_out[(size_t)i * N + j] = (beta == 0.0) ? p : (p + beta * C0_rm[(size_t)i * N + j]);
        }
    }
#endif
}

static void test_dgemm_blas_ref_layouts_and_edges(void) {
    printf("[Test 3] ozaki_dgemm_blas_ref: all 8 layouts, padded ld, alpha/beta, overlap, NaN/Inf...\n");

    const int M = 7, N = 11, K = 13;
    double A_rm[7 * 13], B_rm[13 * 11], C0_rm[7 * 11], C_legacy[7 * 11], C_ref[7 * 11];
    ozaki_generate_matrix(M, K, OZAKI_DIST_UNIFORM, 0.0, 1111ULL, A_rm);
    ozaki_generate_matrix(K, N, OZAKI_DIST_UNIFORM, 0.0, 2222ULL, B_rm);
    ozaki_generate_matrix(M, N, OZAKI_DIST_UNIFORM, 0.0, 3333ULL, C0_rm);

    /* 3a. Backwards-compatibility bit-exact parity with ozaki_dgemm_ref */
    const ozaki_scale_mode_t scales[2] = {OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU};
    const ozaki_crt_mode_t crts[5] = {
        OZAKI_CRT_EXACT_INT, OZAKI_CRT_LIMB16, OZAKI_CRT_FIXED_MOD1_96,
        OZAKI_CRT_FIXED_MOD1_128, OZAKI_CRT_DF32
    };
    for (int si = 0; si < 2; si++) {
        for (int ci = 0; ci < 5; ci++) {
            double C_new[7 * 11];
            for (int i = 0; i < M * N; i++) C_new[i] = NAN; /* beta=0 must ignore NaN C0 */
            CHECK(ozaki_dgemm_ref(M, N, K, A_rm, B_rm, C_legacy, 16,
                                  scales[si], crts[ci], OZAKI_ENCODE_U32_BITOPS, 65536, NULL) == 0,
                  "legacy ref failed");
            CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                       M, N, K, 1.0, A_rm, K, B_rm, N, 0.0, C_new, N, 16,
                                       scales[si], crts[ci], OZAKI_ENCODE_U32_BITOPS, 65536) == 0,
                  "blas_ref alpha=1 beta=0 failed");
            for (int idx = 0; idx < M * N; idx++) {
                CHECK(f64_to_u64(C_new[idx]) == f64_to_u64(C_legacy[idx]),
                      "legacy parity mismatch scale=%d crt=%d idx=%d", si, ci, idx);
            }
        }
    }

    /* 3b. All 8 (RowMajor | ColMajor) x (NN | NT | TN | TT) with padded ld + NaN-poisoned padding */
    const ozaki_order_t orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
    const ozaki_transpose_t trans[2] = {OZAKI_NO_TRANS, OZAKI_TRANS};
    const double alphas[] = {1.0, -1.0, 0.5, -2.0, 1.5, 0.1};
    const double betas[]  = {0.0, 1.0, -1.0, 0.25, 0.1};

    for (size_t ai = 0; ai < sizeof(alphas) / sizeof(alphas[0]); ai++) {
        for (size_t bi = 0; bi < sizeof(betas) / sizeof(betas[0]); bi++) {
            double alpha = alphas[ai];
            double beta  = betas[bi];

            ref_blas_hp(M, N, K, alpha, A_rm, B_rm, beta, C0_rm, C_ref);

            /* Baseline RowMajor NN EXACT_INT to verify all 8 layouts & exact CRT modes match bit-for-bit */
            double C_base[7 * 11];
            memcpy(C_base, C0_rm, sizeof(C_base));
            CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                       M, N, K, alpha, A_rm, K, B_rm, N, beta, C_base, N, 16,
                                       OZAKI_SCALE_FAST, OZAKI_CRT_EXACT_INT,
                                       OZAKI_ENCODE_U32_BITOPS, 65536) == 0,
                  "baseline blas_ref failed a=%g b=%g", alpha, beta);

            /* Check accuracy vs high-precision reference */
            double max_err = 0.0, max_ref = 0.0;
            for (int idx = 0; idx < M * N; idx++) {
                double e = fabs(C_base[idx] - C_ref[idx]);
                if (e > max_err) max_err = e;
                if (fabs(C_ref[idx]) > max_ref) max_ref = fabs(C_ref[idx]);
            }
            CHECK(max_err <= 1e-14 * (max_ref + 1.0),
                  "s=16 accuracy fail a=%g b=%g max_err=%.3e max_ref=%.3e",
                  alpha, beta, max_err, max_ref);

            /* Check all 8 layouts with padded lda/ldb/ldc and NaN-poisoned padding */
            for (int oi = 0; oi < 2; oi++) {
                for (int tai = 0; tai < 2; tai++) {
                    for (int tbi = 0; tbi < 2; tbi++) {
                        ozaki_order_t ord = orders[oi];
                        ozaki_transpose_t ta = trans[tai];
                        ozaki_transpose_t tb = trans[tbi];

                        int a_in = (ord == OZAKI_ROW_MAJOR)
                            ? (ta == OZAKI_NO_TRANS ? K : M)
                            : (ta == OZAKI_NO_TRANS ? M : K);
                        int a_out = (ord == OZAKI_ROW_MAJOR)
                            ? (ta == OZAKI_NO_TRANS ? M : K)
                            : (ta == OZAKI_NO_TRANS ? K : M);
                        int b_in = (ord == OZAKI_ROW_MAJOR)
                            ? (tb == OZAKI_NO_TRANS ? N : K)
                            : (tb == OZAKI_NO_TRANS ? K : N);
                        int b_out = (ord == OZAKI_ROW_MAJOR)
                            ? (tb == OZAKI_NO_TRANS ? K : N)
                            : (tb == OZAKI_NO_TRANS ? N : K);
                        int c_in  = (ord == OZAKI_ROW_MAJOR) ? N : M;
                        int c_out = (ord == OZAKI_ROW_MAJOR) ? M : N;

                        int lda = a_in + 5;
                        int ldb = b_in + 7;
                        int ldc = c_in + 9;

                        double A_pad[64 * 64], B_pad[64 * 64], C_pad[64 * 64];
                        pack_matrix_padded(A_rm, M, K, ord, ta, A_pad, lda, 2, NAN);
                        pack_matrix_padded(B_rm, K, N, ord, tb, B_pad, ldb, 2, INFINITY);
                        pack_matrix_padded(C0_rm, M, N, ord, OZAKI_NO_TRANS, C_pad, ldc, 2,
                                           u64_to_f64(0x7FF800000000CAFEULL));
                        if (beta == 0.0) {
                            /* Also poison active C0 with NaN to verify beta=0 never reads C0 */
                            for (int i = 0; i < M; i++) {
                                for (int j = 0; j < N; j++) {
                                    size_t idx = (ord == OZAKI_ROW_MAJOR)
                                        ? ((size_t)i * (size_t)ldc + (size_t)j)
                                        : ((size_t)j * (size_t)ldc + (size_t)i);
                                    C_pad[idx] = NAN;
                                }
                            }
                        }

                        /* Test LIMB16 (and FIXED_MOD1_128 / FIXED_MOD1_96 on subset) */
                        ozaki_crt_mode_t mode = ((oi + tai + tbi) % 3 == 0) ? OZAKI_CRT_LIMB16
                                              : ((oi + tai + tbi) % 3 == 1) ? OZAKI_CRT_FIXED_MOD1_128
                                              : OZAKI_CRT_FIXED_MOD1_96;
                        int rc = ozaki_dgemm_blas_ref(ord, ta, tb, M, N, K,
                                                      alpha, A_pad, lda, B_pad, ldb,
                                                      beta, C_pad, ldc, 16,
                                                      OZAKI_SCALE_FAST, mode,
                                                      OZAKI_ENCODE_U32_BITOPS, 5);
                        CHECK(rc == 0, "8-layout fail ord=%d ta=%d tb=%d a=%g b=%g", oi, tai, tbi, alpha, beta);

                        /* Active elements must match C_base bit-for-bit! */
                        for (int i = 0; i < M; i++) {
                            for (int j = 0; j < N; j++) {
                                size_t idx = (ord == OZAKI_ROW_MAJOR)
                                    ? ((size_t)i * (size_t)ldc + (size_t)j)
                                    : ((size_t)j * (size_t)ldc + (size_t)i);
                                CHECK(f64_to_u64(C_pad[idx]) == f64_to_u64(C_base[(size_t)i * N + j]),
                                      "8-layout bit mismatch ord=%d ta=%d tb=%d a=%g b=%g (%d,%d)",
                                      oi, tai, tbi, alpha, beta, i, j);
                            }
                        }
                        /* Padding elements in C_pad must remain untouched sentinel */
                        for (int o = 0; o < c_out + 2; o++) {
                            for (int in = 0; in < ldc; in++) {
                                if (o < c_out && in < c_in) continue;
                                CHECK(f64_to_u64(C_pad[(size_t)o * (size_t)ldc + (size_t)in]) == 0x7FF800000000CAFEULL,
                                      "C padding corrupted at (%d,%d) ord=%d", o, in, oi);
                            }
                        }
                        (void)a_out; (void)b_out;
                    }
                }
            }
        }
    }

    /* 3c. ACCU scaling + ColMajor + Trans parity vs RowMajor */
    {
        double C_rm_accu[7 * 11], C_cm_accu[64 * 64], A_cm[64 * 64], B_cm[64 * 64];
        memcpy(C_rm_accu, C0_rm, sizeof(C_rm_accu));
        pack_matrix_padded(A_rm, M, K, OZAKI_COL_MAJOR, OZAKI_TRANS, A_cm, K + 3, 1, NAN);
        pack_matrix_padded(B_rm, K, N, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, B_cm, K + 4, 1, NAN);
        pack_matrix_padded(C0_rm, M, N, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, C_cm_accu, M + 5, 1, NAN);

        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   M, N, K, -0.375, A_rm, K, B_rm, N, 1.25, C_rm_accu, N, 14,
                                   OZAKI_SCALE_ACCU, OZAKI_CRT_FIXED_MOD1_128,
                                   OZAKI_ENCODE_U32_BITOPS, 65536) == 0, "ACCU RM failed");
        CHECK(ozaki_dgemm_blas_ref(OZAKI_COL_MAJOR, OZAKI_TRANS, OZAKI_NO_TRANS,
                                   M, N, K, -0.375, A_cm, K + 3, B_cm, K + 4, 1.25, C_cm_accu, M + 5, 14,
                                   OZAKI_SCALE_ACCU, OZAKI_CRT_FIXED_MOD1_128,
                                   OZAKI_ENCODE_U32_BITOPS, 65536) == 0, "ACCU CM failed");
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                CHECK(f64_to_u64(C_cm_accu[(size_t)j * (size_t)(M + 5) + (size_t)i]) ==
                      f64_to_u64(C_rm_accu[(size_t)i * N + j]),
                      "ACCU RM vs CM bit mismatch at (%d,%d)", i, j);
            }
        }
    }

    /* 3d. Single-vs-double rounding discriminator end-to-end inside ozaki_dgemm_blas_ref */
    {
        /* A = [2^53, 1.0], B = [1.0, 1.0]^T -> exact Q = 2^53 + 1.
         * alpha = 3.0 -> single-rounded 3*2^53 + 4 != double-rounded 3*2^53 */
        double A1[2] = {ldexp(1.0, 53), 1.0};
        double B1[2] = {1.0, 1.0};
        double c_out = 0.0;
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   1, 1, 2, 3.0, A1, 2, B1, 1, 0.0, &c_out, 1, 16,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 65536) == 0,
              "end-to-end single-round failed");
        double want = ldexp(3.0, 53) + 4.0;
        double dbl  = ldexp(3.0, 53);
        CHECK(f64_to_u64(want) != f64_to_u64(dbl), "end-to-end discriminator non-vacuous");
        CHECK(f64_to_u64(c_out) == f64_to_u64(want),
              "end-to-end single-rounding failed: got=%.17g want=%.17g", c_out, want);
    }

    /* 3e. Staged beta epilogue: cancellation + signed zeros */
    {
        double A1[1] = {1.5}, B1[1] = {2.0};
        double c1 = -3.0; /* P = 3.0, beta = 1.0, D = -3.0 -> P + D = +0.0 */
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   1, 1, 1, 1.0, A1, 1, B1, 1, 1.0, &c1, 1, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 65536) == 0, "cancel epilogue failed");
        CHECK(f64_to_u64(c1) == 0x0000000000000000ULL, "P + (-P) must be +0.0");

        double Az[1] = {0.0}, Bz[1] = {0.0};
        double cz = -0.0; /* Z==0 -> P=+0.0, beta=1.0 -> D=-0.0 -> (+0.0)+(-0.0)=+0.0 */
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   1, 1, 1, -1.0, Az, 1, Bz, 1, 1.0, &cz, 1, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 65536) == 0, "zero+negzero failed");
        CHECK(f64_to_u64(cz) == 0x0000000000000000ULL, "Z==0 with alpha=-1 + (-0.0) must be +0.0");

        /* Nonzero underflow P = -0.0 + (-0.0) = -0.0 */
        double Au[1] = {ldexp(1.0, -600)}, Bu[1] = {ldexp(1.0, -500)};
        double cu = -0.0;
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   1, 1, 1, -1.0, Au, 1, Bu, 1, 1.0, &cu, 1, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 65536) == 0, "underflow negzero failed");
        CHECK(f64_to_u64(cu) == 0x8000000000000000ULL, "(-0.0 underflow) + (-0.0) must be -0.0");
    }

    /* 3f. Edge cases: M==0, N==0, alpha==0, K==0 */
    {
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   0, 5, 5, 1.0, NULL, 5, NULL, 5, 1.0, NULL, 5, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 65536) == 0, "M==0 NULL failed");
        CHECK(ozaki_dgemm_blas_ref(OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   5, 0, 5, 1.0, NULL, 5, NULL, 5, 1.0, NULL, 5, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 65536) == 0, "N==0 NULL failed");

        /* alpha == 0.0 and -0.0 with NULL A/B and padded C */
        double C_pad[4 * 6];
        for (int i = 0; i < 24; i++) C_pad[i] = NAN;
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   3, 4, 5, 0.0, NULL, 5, NULL, 4, 0.0, C_pad, 6, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 65536) == 0, "alpha=0 beta=0 failed");
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 4; j++) {
                CHECK(f64_to_u64(C_pad[i * 6 + j]) == 0x0000000000000000ULL, "alpha=0 beta=0 must zero active C");
            }
            CHECK(isnan(C_pad[i * 6 + 4]) && isnan(C_pad[i * 6 + 5]), "alpha=0 beta=0 touched C padding!");
        }

        /* alpha = -0.0, beta = 1.0 preserves -0.0; rejects NaN in active C0 */
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 4; j++)
                C_pad[i * 6 + j] = (i == 0 && j == 0) ? -0.0 : (double)(i * 10 + j);
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   3, 4, 5, -0.0, NULL, 5, NULL, 4, 1.0, C_pad, 6, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 65536) == 0, "alpha=-0 beta=1 failed");
        CHECK(f64_to_u64(C_pad[0]) == 0x8000000000000000ULL, "alpha=0 beta=1 must preserve -0.0");

        /* K == 0, beta = 0.25 scales C bit-exact, skips NULL A/B */
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   3, 4, 0, 7.5, NULL, 1, NULL, 4, 0.25, C_pad, 6, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 65536) == 0, "K=0 beta=0.25 failed");
        CHECK(f64_to_u64(C_pad[0]) == 0x8000000000000000ULL, "K=0 0.25*(-0.0) must be -0.0");
        CHECK(C_pad[1 * 6 + 2] == 3.0, "K=0 beta=0.25 scaling mismatch: got=%g", C_pad[1 * 6 + 2]);

        /* K == 0, beta = 2.0 with NaN in active C0 must return -1 and leave C untouched! */
        C_pad[2 * 6 + 3] = NAN;
        double C_snap[24];
        memcpy(C_snap, C_pad, sizeof(C_snap));
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   3, 4, 0, 7.5, NULL, 1, NULL, 4, 2.0, C_pad, 6, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 65536) == -1,
              "K=0 NaN active C0 must fail");
        CHECK(memcmp(C_pad, C_snap, sizeof(C_snap)) == 0, "K=0 NaN active C0 mutated C!");
    }

    /* 3g. Non-finite rejection with untouched C guarantee */
    {
        double bad_vals[3] = {NAN, INFINITY, -INFINITY};
        for (int vi = 0; vi < 3; vi++) {
            double A_ok[4] = {1, 2, 3, 4}, B_ok[4] = {5, 6, 7, 8};
            double C_ok[4] = {10, 20, 30, 40}, C_snap[4];
            memcpy(C_snap, C_ok, sizeof(C_snap));

            /* Non-finite alpha */
            CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                       2, 2, 2, bad_vals[vi], A_ok, 2, B_ok, 2, 1.0, C_ok, 2, 14,
                                       OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                       OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "non-finite alpha");
            CHECK(memcmp(C_ok, C_snap, sizeof(C_snap)) == 0, "non-finite alpha mutated C");

            /* Non-finite beta */
            CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                       2, 2, 2, 1.0, A_ok, 2, B_ok, 2, bad_vals[vi], C_ok, 2, 14,
                                       OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                       OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "non-finite beta");
            CHECK(memcmp(C_ok, C_snap, sizeof(C_snap)) == 0, "non-finite beta mutated C");

            /* Non-finite active A */
            double A_bad[4] = {1, 2, bad_vals[vi], 4};
            CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                       2, 2, 2, 1.0, A_bad, 2, B_ok, 2, 0.0, C_ok, 2, 14,
                                       OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                       OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "non-finite A");
            CHECK(memcmp(C_ok, C_snap, sizeof(C_snap)) == 0, "non-finite A mutated C");

            /* Non-finite active B */
            double B_bad[4] = {5, bad_vals[vi], 7, 8};
            CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                       2, 2, 2, 1.0, A_ok, 2, B_bad, 2, 0.0, C_ok, 2, 14,
                                       OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                       OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "non-finite B");
            CHECK(memcmp(C_ok, C_snap, sizeof(C_snap)) == 0, "non-finite B mutated C");

            /* Non-finite active C0 with beta != 0 */
            double C_bad[4] = {10, 20, 30, bad_vals[vi]}, C_bad_snap[4];
            memcpy(C_bad_snap, C_bad, sizeof(C_bad_snap));
            CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                       2, 2, 2, 1.0, A_ok, 2, B_ok, 2, 1.0, C_bad, 2, 14,
                                       OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                       OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "non-finite C0 beta!=0");
            CHECK(memcmp(C_bad, C_bad_snap, sizeof(C_bad_snap)) == 0, "non-finite C0 mutated C");
        }
    }

    /* 3h. Overlap rejection & legal submatrix aliasing */
    {
        double buf[64], snap[64];
        for (int i = 0; i < 64; i++) buf[i] = (double)(i + 1) * 0.25;
        memcpy(snap, buf, sizeof(snap));

        /* C == A (both beta==0 and beta==1) must fail and leave buf untouched */
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   3, 3, 3, 1.0, buf, 3, buf + 16, 3, 0.0, buf, 3, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "C==A beta=0 must fail");
        CHECK(memcmp(buf, snap, sizeof(snap)) == 0, "C==A mutated buffer");

        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   3, 3, 3, 1.0, buf + 16, 3, buf, 3, 1.0, buf, 3, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "C==B beta=1 must fail");
        CHECK(memcmp(buf, snap, sizeof(snap)) == 0, "C==B mutated buffer");

        /* Padded overlap at very last active element of A: A is 3x2 lda=8 (active idx 0,1; 8,9; 16,17)
         * C starts at buf + 17 (1-element corner overlap!) */
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   3, 2, 2, 1.0, buf, 8, buf + 40, 2, 0.0, buf + 17, 8, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "padded corner overlap must fail");
        CHECK(memcmp(buf, snap, sizeof(snap)) == 0, "padded corner overlap mutated buffer");

        /* Differing-ld genuine overlap (A rows {0,1; 8,9; 16,17} vs C rows {2,3; 8,9; 14,15}) must fail */
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   3, 2, 2, 1.0, buf, 8, buf + 40, 2, 0.0, buf + 2, 6, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "diff-ld overlap must fail");
        CHECK(memcmp(buf, snap, sizeof(snap)) == 0, "diff-ld overlap mutated buffer");

        /* Wide-slice straddling differing-ld overlap:
         * RowMajor trans_a=TRANS, M=4, N=1, K=2 => A outer=2, inner=4, lda=10 ({0..3; 10..13}),
         * C outer=4, inner=1, ldc=3 at buf+5 ({5, 8, 11, 14}) -> overlaps at index 11! */
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_TRANS, OZAKI_NO_TRANS,
                                   4, 1, 2, 1.0, buf, 10, buf + 40, 1, 0.0, buf + 5, 3, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "diff-ld straddle overlap must fail");
        CHECK(memcmp(buf, snap, sizeof(snap)) == 0, "diff-ld straddle overlap mutated buffer");

        /* Disjoint strided views with DIFFERENT ld must succeed:
         * A offsets {0, 8} (M=2, K=1, lda=8), C offsets {2, 6} (M=2, N=1, ldc=4) */
        {
            double ac[10];
            for (int i = 0; i < 10; i++) ac[i] = -99.0;
            ac[0] = 2.0;
            ac[8] = 4.0;
            const double b1 = 3.0;
            CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                       2, 1, 1, 1.0, ac, 8, &b1, 1, 0.0, ac + 2, 4, 14,
                                       OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                       OZAKI_ENCODE_U32_BITOPS, 65536) == 0,
                  "disjoint diff-ld A={0,8} C={2,6} must succeed");
            CHECK(ac[0] == 2.0 && ac[8] == 4.0 && ac[2] == 6.0 && ac[6] == 12.0 &&
                  ac[1] == -99.0 && ac[3] == -99.0 && ac[4] == -99.0 && ac[5] == -99.0 &&
                  ac[7] == -99.0 && ac[9] == -99.0,
                  "disjoint diff-ld A={0,8} C={2,6} exact result & untouched padding");
        }

        /* Disjoint multi-element differing-ld views:
         * A is 2x2 lda=12 ({0,1; 12,13}), C is 2x2 ldc=5 at +2 ({2,3; 7,8}) */
        {
            double ac[16];
            for (int i = 0; i < 16; i++) ac[i] = -77.0;
            ac[0] = 1.0; ac[1] = 2.0;
            ac[12] = 3.0; ac[13] = 4.0;
            const double b2[4] = {5.0, 6.0, 7.0, 8.0};
            CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                       2, 2, 2, 1.0, ac, 12, b2, 2, 0.0, ac + 2, 5, 14,
                                       OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                       OZAKI_ENCODE_U32_BITOPS, 65536) == 0,
                  "disjoint diff-ld 2x2 lda=12 ldc=5 must succeed");
            CHECK(ac[2] == 19.0 && ac[3] == 22.0 && ac[7] == 43.0 && ac[8] == 50.0 &&
                  ac[0] == 1.0 && ac[1] == 2.0 && ac[12] == 3.0 && ac[13] == 4.0 &&
                  ac[4] == -77.0 && ac[5] == -77.0 && ac[6] == -77.0 && ac[9] == -77.0,
                  "disjoint diff-ld 2x2 exact result & untouched gaps");
        }

        /* Interleaved same-ld disjoint views: A={0,4} vs C={1,5} (ld=4) */
        {
            double ac[8];
            for (int i = 0; i < 8; i++) ac[i] = -55.0;
            ac[0] = 5.0; ac[4] = 9.0;
            const double b1 = 2.0;
            CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                       2, 1, 1, 1.0, ac, 4, &b1, 1, 0.0, ac + 1, 4, 14,
                                       OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                       OZAKI_ENCODE_U32_BITOPS, 65536) == 0,
                  "interleaved same-ld A={0,4} C={1,5} must succeed");
            CHECK(ac[0] == 5.0 && ac[4] == 9.0 && ac[1] == 10.0 && ac[5] == 18.0 &&
                  ac[2] == -55.0 && ac[3] == -55.0 && ac[6] == -55.0 && ac[7] == -55.0,
                  "interleaved same-ld exact result & untouched gaps");
        }

        /* Legal A == B (Cholesky L * L^T) must succeed */
        double L[9] = {1, 0, 0, 2, 3, 0, 4, 5, 6};
        double LLt[9] = {0};
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
                                   3, 3, 3, 1.0, L, 3, L, 3, 0.0, LLt, 3, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 65536) == 0, "A==B must be allowed");
        CHECK(LLt[0] == 1.0 && LLt[4] == 13.0 && LLt[8] == 77.0, "A==B L*L^T mismatch");

        /* Legal Hybrid-LU disjoint submatrices inside same ColMajor N x N matrix (lda==ldb==ldc==N):
         * N_mat = 6, panel nb = 2:
         * L21 = Mat[2:6, 0:2], U12 = Mat[0:2, 2:6], A22 = Mat[2:6, 2:6].
         * U12 and A22 have overlapping 1D bounding boxes but disjoint 2D active elements! */
        double mat[36], mat_ref[36];
        ozaki_generate_matrix(6, 6, OZAKI_DIST_UNIFORM, 0.0, 9090ULL, mat);
        memcpy(mat_ref, mat, sizeof(mat));
        const int Nm = 6, nb = 2, rem = Nm - nb;
        double *L21 = mat + 0 * Nm + nb;
        double *U12 = mat + nb * Nm + 0;
        double *A22 = mat + nb * Nm + nb;
        CHECK(ozaki_dgemm_blas_ref(OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   rem, rem, nb, -1.0, L21, Nm, U12, Nm, 1.0, A22, Nm, 16,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 65536) == 0,
              "Hybrid-LU disjoint U12/A22 submatrices must be allowed!");
        for (int j = 0; j < rem; j++) {
            for (int i = 0; i < rem; i++) {
                double sum = 0.0;
                for (int k = 0; k < nb; k++) {
                    sum += mat_ref[k * Nm + (nb + i)] * mat_ref[(nb + j) * Nm + k];
                }
                double expected = mat_ref[(nb + j) * Nm + (nb + i)] - sum;
                double got = mat[(nb + j) * Nm + (nb + i)];
                CHECK(fabs(got - expected) < 1e-14, "Hybrid-LU submatrix result mismatch (%d,%d)", i, j);
            }
        }
        /* Verify L21 and U12 were NOT touched! */
        for (int c = 0; c < nb; c++)
            for (int r = 0; r < Nm; r++)
                CHECK(f64_to_u64(mat[c * Nm + r]) == f64_to_u64(mat_ref[c * Nm + r]), "L21 modified!");
        for (int c = nb; c < Nm; c++)
            for (int r = 0; r < nb; r++)
                CHECK(f64_to_u64(mat[c * Nm + r]) == f64_to_u64(mat_ref[c * Nm + r]), "U12 modified!");
    }

    /* 3i. Invalid arguments */
    {
        double a[4] = {1, 2, 3, 4}, b[4] = {1, 2, 3, 4}, c[4] = {1, 2, 3, 4};
        CHECK(ozaki_dgemm_blas_ref((ozaki_order_t)999, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "bad order");
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, (ozaki_transpose_t)999, OZAKI_NO_TRANS,
                                   2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "bad trans_a");
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, (ozaki_transpose_t)999,
                                   2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "bad trans_b");
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   -1, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "neg M");
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   2, 2, 2, 1.0, a, 1, b, 2, 0.0, c, 2, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "small lda");
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   2, 2, 2, 1.0, a, 2, b, 1, 0.0, c, 2, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "small ldb");
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 1, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "small ldc");
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, 0,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "s=0");
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, 25,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "s=25");
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   2, 2, 2, 1.0, NULL, 2, b, 2, 0.0, c, 2, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "NULL A");
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   2, 2, 2, 1.0, a, 2, NULL, 2, 0.0, c, 2, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "NULL B");
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   2, 2, 2, 1.0, a, 2, b, 2, 0.0, NULL, 2, 14,
                                   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536) == -1, "NULL C");
    }
}

int main(void) {
    printf("=== Metal-Ozaki-FP64 Phase 4 Milestone 4.1 C11 Numerical Core Test Suite ===\n");
    printf("version=%s, mpfr=%d\n", ozaki_version(), ozaki_has_mpfr());

    test_soft_f64_mul_add_exhaustive();
    test_decompose_alpha_and_single_round_rne();
    test_dgemm_blas_ref_layouts_and_edges();

    if (g_failures == 0) {
        printf("ALL PHASE 4 M4.1 C11 TESTS PASSED!\n");
        return 0;
    }
    fprintf(stderr, "FAILED %d assertions!\n", g_failures);
    return 1;
}
