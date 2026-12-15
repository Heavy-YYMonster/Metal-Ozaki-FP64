#pragma STDC FP_CONTRACT OFF
#include "oracle/ozaki_oracle.h"
#include "test_common.h"

#include <float.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>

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
    volatile double a = f64_from_bits(ua);
    volatile double b = f64_from_bits(ub);
    volatile double c = a * b;
    return f64_bits(c);
}

__attribute__((noinline))
static uint64_t native_f64_add_bits(uint64_t ua, uint64_t ub) {
    volatile double a = f64_from_bits(ua);
    volatile double b = f64_from_bits(ub);
    volatile double c = a + b;
    return f64_bits(c);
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

typedef struct {
    size_t pairs, mul_errors, add_errors;
} soft_counts_t;

static void compare_soft(char op, uint64_t a, uint64_t b, uint64_t got, uint64_t ref, size_t *errors) {
    /* NaN payloads may differ. The result must still be a quiet NaN. */
    int match = is_nan_u64(ref) ? is_nan_u64(got) && (got & (1ULL << 51)) : got == ref;
    if (match) return;
    ++(*errors);
    if (*errors <= 10) {
        fprintf(stderr, "0x%016" PRIx64 " %c 0x%016" PRIx64
                " got=0x%016" PRIx64 " expected=0x%016" PRIx64 "\n", a, op, b, got, ref);
    }
}

static void verify_soft_pair(uint64_t a, uint64_t b, soft_counts_t *counts) {
    ozaki_u32pair_t pa = u64_to_pair(a), pb = u64_to_pair(b);
    uint64_t mul = pair_to_u64(ozaki_soft_f64_mul(pa, pb));
    uint64_t add = pair_to_u64(ozaki_soft_f64_add(pa, pb));
    compare_soft('*', a, b, mul, native_f64_mul_bits(a, b), &counts->mul_errors);
    compare_soft('+', a, b, add, native_f64_add_bits(a, b), &counts->add_errors);
    ++counts->pairs;
}

static void test_soft_boundaries(void) {
    const double tiny = DBL_TRUE_MIN, sub = nextafter(DBL_MIN, 0.0);
    const struct { char op; double a, b, expected; } cases[] = {
        {'+', 0.0, -0.0, 0.0}, {'+', -0.0, -0.0, -0.0},
        {'+', 1.25, -1.25, 0.0}, {'+', 7 * tiny, -7 * tiny, 0.0},
        {'*', -0.0, -0.0, 0.0}, {'*', -0.0, 1, -0.0},
        {'+', sub, tiny, DBL_MIN}, {'+', DBL_MIN, -tiny, sub},
        {'*', tiny, 0.5, 0.0}, {'*', -tiny, 0.5, -0.0}, {'*', 3 * tiny, 0.5, 2 * tiny},
    };
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        ozaki_u32pair_t a = ozaki_f64_to_u32pair(cases[i].a), b = ozaki_f64_to_u32pair(cases[i].b);
        ozaki_u32pair_t got = cases[i].op == '+' ? ozaki_soft_f64_add(a, b) : ozaki_soft_f64_mul(a, b);
        CHECK(pair_to_u64(got) == f64_bits(cases[i].expected),
              "%a %c %a got=0x%08x%08x expected=%a", cases[i].a, cases[i].op,
              cases[i].b, got.hi, got.lo, cases[i].expected);
    }
}

static void check_special_pairs(soft_counts_t *counts) {
    /* Keep signaling NaNs as raw bits to avoid quieting them during setup. */
    const uint64_t specials[] = {
        0, 0x8000000000000000ULL,
        1, 0x8000000000000001ULL, 2, 0x8000000000000002ULL, 3, 0x8000000000000003ULL,
        0x0007ffffffffffffULL, 0x0008000000000000ULL, 0x8008000000000000ULL, 0x0008000000000001ULL,
        0x000ffffffffffffeULL, 0x000fffffffffffffULL, 0x800fffffffffffffULL,
        0x0010000000000000ULL, 0x8010000000000000ULL, 0x0010000000000001ULL, 0x8010000000000001ULL,
        0x001fffffffffffffULL, 0x801fffffffffffffULL, 0x0020000000000000ULL, 0x8020000000000000ULL,
        f64_bits(1), f64_bits(-1), f64_bits(2), f64_bits(-2), f64_bits(0.5), f64_bits(-0.5),
        f64_bits(1.5), f64_bits(-1.5), f64_bits(3), f64_bits(-3), f64_bits(0.1), f64_bits(-0.1),
        f64_bits(0.3), f64_bits(1.0 / 3), f64_bits(3.141592653589793),
        f64_bits(nextafter(1, 2)), f64_bits(-nextafter(1, 2)),
        f64_bits(nextafter(1, 0)), f64_bits(-nextafter(1, 0)),
        f64_bits(0x1p-52), f64_bits(-0x1p-52), f64_bits(0x1p-53), f64_bits(-0x1p-53),
        f64_bits(nextafter(0x1p-53, 1)), f64_bits(nextafter(0x1p-53, 0)),
        f64_bits(0x1p-54), f64_bits(-0x1p-54),
        f64_bits(nextafter(0x1p-54, 1)), f64_bits(-nextafter(0x1p-54, 1)),
        f64_bits(nextafter(0x1p-54, 0)), f64_bits(-nextafter(0x1p-54, 0)),
        f64_bits(0x1p-55), f64_bits(-0x1p-55), f64_bits(0x1p-56), f64_bits(-0x1p-56),
        f64_bits(0x1p-512), f64_bits(0x1p512), f64_bits(0x1p970), f64_bits(-0x1p970),
        f64_bits(nextafter(0x1p970, 0)), f64_bits(nextafter(0x1p970, INFINITY)),
        f64_bits(0x1p1023), f64_bits(-0x1p1023),
        f64_bits(nextafter(DBL_MAX, 0)), f64_bits(-nextafter(DBL_MAX, 0)),
        f64_bits(DBL_MAX), f64_bits(-DBL_MAX), f64_bits(sqrt(DBL_MAX)), f64_bits(sqrt(DBL_MIN)),
        f64_bits(nextafter(0.5, 1)), f64_bits(nextafter(0.5, 0)),
        0x7ff0000000000000ULL, 0xfff0000000000000ULL,
        0x7ff8000000000000ULL, 0xfff8000000001234ULL, 0x7ff0000000000001ULL
    };
    for (size_t i = 0; i < COUNT_OF(specials); ++i) {
        for (size_t j = 0; j < COUNT_OF(specials); ++j) {
            verify_soft_pair(specials[i], specials[j], counts);
        }
    }
    /* Ties and either side of a tie, for both even and odd mantissas. */
    const double a[] = {1, nextafter(1, 2), -1, -nextafter(1, 2)};
    for (int diff = 0; diff <= 60; ++diff) {
        double x = ldexp(1, -diff);
        const double b[] = {x, -x, nextafter(x, 0), -nextafter(x, 0),
                            nextafter(x, INFINITY), -nextafter(x, INFINITY), x * 1.5, -x * 1.5};
        for (size_t j = 0; j < COUNT_OF(b); ++j) {
            for (size_t i = 0; i < COUNT_OF(a); ++i) {
                verify_soft_pair(f64_bits(a[i]), f64_bits(b[j]), counts);
            }
        }
    }
}

static void test_soft_f64(void) {
    soft_counts_t counts = {0};
    check_special_pairs(&counts);
    uint64_t seed = 0xDEADBEEF12345678ULL;
    const uint64_t fraction_mask = (1ULL << 52) - 1, sign_mask = 1ULL << 63;
    enum distribution { RAW, CLOSE, SMALL, LARGE };
    const struct { enum distribution kind; int samples; } groups[] = {
        {RAW, 40000}, {CLOSE, 40000}, {SMALL, 20000}, {LARGE, 20000}
    };
    for (size_t g = 0; g < COUNT_OF(groups); ++g) {
        for (int i = 0; i < groups[g].samples; ++i) {
            uint64_t x = xorshift64(&seed);
            uint64_t y = xorshift64(&seed);
            if (groups[g].kind == RAW) {
                verify_soft_pair(x, y, &counts);
                continue;
            }
            uint64_t fx = xorshift64(&seed) & fraction_mask;
            uint64_t fy = xorshift64(&seed) & fraction_mask;
            int ex, ey;
            if (groups[g].kind == CLOSE) {
                ex = x % 2047;
                ey = ex + (int)(y % 121) - 60;
                if (ey < 0) ey = 0;
                if (ey > 2046) ey = 2046;
                if (i % 8 == 0) fy = fx;
            } else if (groups[g].kind == SMALL) {
                ex = (i & 1) ? 0 : x % 120;
                ey = ((i & 2) ? 0 : 1023 - 60) + y % 120;
                if (ex == 0 && i % 4 == 0) fx &= 0xffff;
            } else {
                ex = (i & 1) ? 2046 - x % 60 : 1525 + x % 30;
                ey = (i & 1) ? 2046 - y % 60 : 1525 + y % 30;
                if (i % 8 == 0) fx = fraction_mask;
            }
            uint64_t a = (x & sign_mask) | ((uint64_t)ex << 52) | fx;
            uint64_t b = (y & sign_mask) | ((uint64_t)ey << 52) | fy;
            verify_soft_pair(a, b, &counts);
        }
    }
    printf("  Checked %zu pairs (%zu ops): mul_mismatches=%zu, add_mismatches=%zu\n",
           counts.pairs, 2 * counts.pairs, counts.mul_errors, counts.add_errors);
    CHECK(counts.pairs == 79 * 79 + 61 * 8 * 4 + 120000, "soft pair count=%zu", counts.pairs);
    CHECK(counts.mul_errors == 0, "soft multiply mismatches=%zu", counts.mul_errors);
    CHECK(counts.add_errors == 0, "soft add mismatches=%zu", counts.add_errors);
}

static void test_decompose_alpha(void) {
    ozaki_alpha_decomp_t dec = {0};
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
    for (size_t i = 0; i < COUNT_OF(pow2_cases); i++) {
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
        DBL_MAX, -DBL_MAX, f64_from_bits(0x000FFFFFFFFFFFFFULL), f64_from_bits(0x8000000000000003ULL),
        nextafter(1.0, 2.0), nextafter(DBL_MIN, 0.0)
    };
    for (size_t i = 0; i < COUNT_OF(gen_alphas); i++) {
        CHECK(ozaki_decompose_alpha(gen_alphas[i], &dec) == 0, "gen[%zu] failed", i);
        CHECK(dec.kind == OZAKI_ALPHA_GENERAL && dec.mant_nlimbs >= 1 && dec.mant_nlimbs <= 4 &&
              (dec.mant_limbs[0] & 1U) == 1U,
              "gen[%zu] must be odd general significand", i);
        /* Multiply Z = 1 (scale 0) by alpha -> must recover alpha bit-for-bit */
        uint16_t one[1] = {1U};
        ozaki_u32pair_t rec = ozaki_limbs_mul_alpha_to_f64_rne(0, one, 1, 0, &dec);
        CHECK(pair_to_u64(rec) == f64_bits(gen_alphas[i]),
              "gen[%zu] roundtrip mismatch: got=0x%016llx want=0x%016llx",
              i, (unsigned long long)pair_to_u64(rec), (unsigned long long)f64_bits(gen_alphas[i]));
    }
}

static void test_alpha_limits(void) {
    ozaki_alpha_decomp_t dec = {0};
    /* Signed-zero contract:
     * 1) Z == 0 always returns +0.0 even when alpha < 0 or z_sign == 1
     * 2) Nonzero Z underflowing to 0 preserves (z_sign ^ alpha->sign) */
    const double neg_alphas[] = {-1.0, -0.5, -0.1, -DBL_MAX, -DBL_TRUE_MIN};
    for (size_t i = 0; i < COUNT_OF(neg_alphas); i++) {
        uint16_t zero_limbs[2] = {0U, 0U};
        CHECK(ozaki_decompose_alpha(neg_alphas[i], &dec) == 0, "neg_alpha[%zu]", i);
        ozaki_u32pair_t z0 = ozaki_limbs_mul_alpha_to_f64_rne(0, zero_limbs, 0, 0, &dec);
        ozaki_u32pair_t z1 = ozaki_limbs_mul_alpha_to_f64_rne(1, zero_limbs, 2, -500, &dec);
        CHECK(pair_to_u64(z0) == 0x0000000000000000ULL, "Z==0 (n=0) must be +0.0");
        CHECK(pair_to_u64(z1) == 0x0000000000000000ULL, "Z==0 (trimmed) must be +0.0");
    }

    const uint16_t one[] = {1};
    const struct { double alpha; int sign, scale; double expected; } cases[] = {
        {-1, 0, -1075, -0.0}, {-1, 1, -1075, 0.0}, {-3, 0, -2000, -0.0},
        {-3, 0, 1024, -INFINITY}, {-3, 1, 1024, INFINITY},
        {DBL_TRUE_MIN, 1, INT_MIN + 100, -0.0}, {-DBL_MAX, 0, INT_MAX - 100, -INFINITY}
    };
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        CHECK(ozaki_decompose_alpha(cases[i].alpha, &dec) == 0, "alpha=%a", cases[i].alpha);
        ozaki_u32pair_t got = ozaki_limbs_mul_alpha_to_f64_rne(cases[i].sign, one, 1, cases[i].scale, &dec);
        CHECK(pair_to_u64(got) == f64_bits(cases[i].expected),
              "alpha=%a sign=%d scale=%d got=0x%08x%08x expected=%a",
              cases[i].alpha, cases[i].sign, cases[i].scale, got.hi, got.lo, cases[i].expected);
    }
}

static void test_single_rounding(void) {
    /* 2^53+1 rounds down alone, but times 3 the discarded unit exceeds
     * half an ULP. At the subnormal boundary 1.5 * (3 * 2^-1076)
     * rounds to one minimum subnormal, while two roundings yield two. */
    const struct {
        uint16_t limbs[4];
        int count, scale;
        double alpha, once, twice;
    } cases[] = {
        {{1, 0, 0, 0x20}, 4, 0,  3,  0x1.8p54 + 4,  0x1.8p54},
        {{1, 0, 0, 0x20}, 4, 0, -3, -0x1.8p54 - 4, -0x1.8p54},
        {{3}, 1, -1076, 1.5, DBL_TRUE_MIN, 2 * DBL_TRUE_MIN}
    };
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        ozaki_alpha_decomp_t dec = {0};
        CHECK(ozaki_decompose_alpha(cases[i].alpha, &dec) == 0, "alpha=%a", cases[i].alpha);
        ozaki_u32pair_t q = ozaki_limbs_to_f64_rne(0, cases[i].limbs, cases[i].count, cases[i].scale);
        double rounded = ozaki_u32pair_to_f64(q);
        uint64_t twice = native_f64_mul_bits(f64_bits(cases[i].alpha), f64_bits(rounded));
        ozaki_u32pair_t got = ozaki_limbs_mul_alpha_to_f64_rne(
            0, cases[i].limbs, cases[i].count, cases[i].scale, &dec);
        CHECK(twice == f64_bits(cases[i].twice) && twice != f64_bits(cases[i].once),
              "case=%zu double rounding=0x%016" PRIx64, i, twice);
        CHECK(pair_to_u64(got) == f64_bits(cases[i].once) &&
              f64_bits(ozaki_u32pair_to_f64(got)) == f64_bits(cases[i].once),
              "case=%zu single rounding=0x%08x%08x expected=%a", i, got.hi, got.lo, cases[i].once);
    }
}

static void test_cross_limb_rounding(void) {
    const double above_one = nextafter(1.0, 2.0);
    const struct {
        const char *label;
        uint16_t limbs[OZAKI_MAX_LIMBS];
        int count, scale;
        double alpha, expected;
        int alpha_limbs;
    } cases[] = {
        {"12 x 4 limbs", {1, [11] = 1}, 12, -176, above_one, above_one, 4},
        /* Bit 315 is halfway at MSB 368. Bit 0 breaks the tie. */
        {"tie", {[19] = 0x800, [23] = 1}, 24, -368, 1, 1, 1},
        {"sticky", {1, [19] = 0x800, [23] = 1}, 24, -368, 1, above_one, 1},
        /* 1.5 * (2 - 2^-52) = 3 - 3 * 2^-53, 0.75 ULP below 3. */
        {"24 x 4 limbs", {[22] = 0x8000, [23] = 1}, 24, -368, nextafter(2, 0), nextafter(3, 0), 4}
    };
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        ozaki_alpha_decomp_t dec = {0};
        CHECK(ozaki_decompose_alpha(cases[i].alpha, &dec) == 0 &&
              dec.mant_nlimbs == cases[i].alpha_limbs, "%s alpha decomposition", cases[i].label);
        ozaki_u32pair_t got = ozaki_limbs_mul_alpha_to_f64_rne(
            0, cases[i].limbs, cases[i].count, cases[i].scale, &dec);
        CHECK(pair_to_u64(got) == f64_bits(cases[i].expected),
              "%s got=0x%08x%08x expected=%a", cases[i].label, got.hi, got.lo, cases[i].expected);
    }
}

#ifdef OZAKI_HAVE_MPFR
static void test_random_limb_rounding(void) {
    ozaki_alpha_decomp_t dec = {0};
    uint64_t rng = 0xCAFEBABE99887766ULL;
    const double test_alphas[] = {
        1.0, -1.0, 0.5, -2.0, 1.5, 0.1, -0.1, 3.141592653589793,
        nextafter(2.0, 0.0), DBL_MIN, DBL_TRUE_MIN, -DBL_MAX, 1e-300, 1e300
    };
    for (int tc = 0; tc < 500; tc++) {
        int nlimbs = 1 + (int)(xorshift64(&rng) % OZAKI_MAX_LIMBS);
        uint16_t zl[OZAKI_MAX_LIMBS];
        for (int l = 0; l < nlimbs; l++) {
            zl[l] = (uint16_t)(xorshift64(&rng) & 0xFFFFULL);
        }
        int z_sign = (int)(xorshift64(&rng) & 1ULL);
        double a = test_alphas[tc % COUNT_OF(test_alphas)];
        CHECK(ozaki_decompose_alpha(a, &dec) == 0, "MPFR case=%d alpha=%a", tc, a);

        int exp_a = 0;
        (void)frexp(fabs(a), &exp_a);
        uint64_t sample = xorshift64(&rng);
        int target_exp;
        if (tc % 5 == 0) target_exp = -1075 + (int)(sample % 60);
        else if (tc % 5 == 1) target_exp = 1020 + (int)(sample % 10);
        else target_exp = (int)(sample % 400) - 200;
        int scale = target_exp - nlimbs * 16 - exp_a;

        ozaki_u32pair_t got = ozaki_limbs_mul_alpha_to_f64_rne(z_sign, zl, nlimbs, scale, &dec);
        double expected = mpfr_limb_reference(z_sign, zl, nlimbs, scale, a);
        CHECK(pair_to_u64(got) == f64_bits(expected),
              "MPFR case=%d limbs=%d alpha=%a scale=%d got=0x%08x%08x expected=%a",
              tc, nlimbs, a, scale, got.hi, got.lo, expected);
    }
}
#endif

/* Staged BLAS arithmetic rounds alpha*AB and beta*C separately before
 * adding. The no-MPFR build retains its compensated dot product. */
static void ref_blas_hp(int M, int N, int K, double alpha, const double *A_rm, const double *B_rm,
                        double beta, const double *C0_rm, double *C_out) {
#ifdef OZAKI_HAVE_MPFR
    mpfr_t acc, term;
    mpfr_init2(acc, 512);
    mpfr_init2(term, 128);
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            mpfr_set_zero(acc, 1);
            for (int k = 0; k < K; ++k) {
                mpfr_set_d(term, A_rm[i * K + k], MPFR_RNDN);
                mpfr_mul_d(term, term, B_rm[k * N + j], MPFR_RNDN);
                mpfr_add(acc, acc, term, MPFR_RNDN);
            }
            mpfr_mul_d(acc, acc, alpha, MPFR_RNDN);
            C_out[i * N + j] = mpfr_get_d(acc, MPFR_RNDN);
            if (beta != 0) {
                mpfr_set_d(term, C0_rm[i * N + j], MPFR_RNDN);
                mpfr_mul_d(term, term, beta, MPFR_RNDN);
                C_out[i * N + j] += mpfr_get_d(term, MPFR_RNDN);
            }
        }
    }
    mpfr_clear(acc);
    mpfr_clear(term);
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

/* Pack an independent row-major input into physical storage. NULL denotes
 * active NaNs in C for beta=0. A distinct sentinel protects padding. */
static void pack_padded(double *out, test_layout_t shape, int extra, double sentinel,
                        const double *logical, int order, int trans) {
    const int row_first = (order == OZAKI_ROW_MAJOR) == (trans == OZAKI_NO_TRANS);
    for (int row = 0; row < shape.outer + extra; ++row) {
        for (int i = 0; i < shape.ld; ++i) {
            double value = sentinel;
            if (row < shape.outer && i < shape.inner) {
                int idx = row_first ? row * shape.inner + i : i * shape.outer + row;
                value = logical ? logical[idx] : NAN;
            }
            out[row * shape.ld + i] = value;
        }
    }
}

enum { M = 7, N = 11, K = 13 };

typedef struct {
    double a[M * K], b[K * N], initial[M * N];
} layout_inputs_t;

static void check_padded_layout(const layout_inputs_t *input, const double *expected,
                                ozaki_order_t order, ozaki_transpose_t ta, ozaki_transpose_t tb,
                                double alpha, double beta, ozaki_scale_mode_t scale) {
    int fast = scale == OZAKI_SCALE_FAST;
    const int extra = fast ? 2 : 1;
    const test_layout_t a = test_layout(order, ta, M, K, fast ? 5 : 3);
    const test_layout_t b = test_layout(order, tb, K, N, fast ? 7 : 4);
    const test_layout_t c = test_layout(order, OZAKI_NO_TRANS, M, N, fast ? 9 : 5);
    double A[(a.outer + extra) * a.ld], B[(b.outer + extra) * b.ld], C[(c.outer + extra) * c.ld];
    double sentinel = fast ? f64_from_bits(0x7ff800000000cafeULL) : NAN;
    pack_padded(A, a, extra, NAN, input->a, order, ta);
    pack_padded(B, b, extra, fast ? INFINITY : NAN, input->b, order, tb);
    pack_padded(C, c, extra, sentinel, beta == 0 ? NULL : input->initial, order, OZAKI_NO_TRANS);

    int rc = ozaki_dgemm_blas_ref(order, ta, tb, M, N, K, alpha, A, a.ld, B, b.ld, beta, C, c.ld,
                                  fast ? 16 : 14, scale, OZAKI_CRT_LIMB16,
                                  OZAKI_ENCODE_U32_BITOPS, fast ? 5 : 65536);
    CHECK(rc == 0, "order=%d trans=(%d,%d) alpha=%g beta=%g rc=%d", order, ta, tb, alpha, beta, rc);
    for (int row = 0; row < c.outer + extra; ++row) {
        for (int i = 0; i < c.ld; ++i) {
            double want = sentinel;
            if (row < c.outer && i < c.inner) {
                want = expected[order == OZAKI_ROW_MAJOR ? row * N + i : i * N + row];
            }
            double got = C[row * c.ld + i];
            CHECK(f64_bits(got) == f64_bits(want),
                  "order=%d trans=(%d,%d) alpha=%g beta=%g C[%d,%d] bits=%016" PRIx64 " expected=%016" PRIx64,
                  order, ta, tb, alpha, beta, row, i, f64_bits(got), f64_bits(want));
        }
    }
}

static void test_blas_parity(const layout_inputs_t *input) {
    double reference[M * N] = {0};
    const ozaki_scale_mode_t scales[2] = {OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU};
    const ozaki_crt_mode_t crts[] = {OZAKI_CRT_EXACT_INT, OZAKI_CRT_LIMB16};
    for (size_t si = 0; si < COUNT_OF(scales); ++si) {
        for (size_t ci = 0; ci < COUNT_OF(crts); ++ci) {
            double actual[M * N];
            for (int i = 0; i < M * N; i++) actual[i] = NAN; /* beta=0 must ignore NaN C0 */
            CHECK(ozaki_dgemm_ref(M, N, K, input->a, input->b, reference, 16,
                                  scales[si], crts[ci], OZAKI_ENCODE_U32_BITOPS, 65536, NULL) == 0,
                  "reference scale=%d crt=%d", scales[si], crts[ci]);
            CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                       M, N, K, 1.0, input->a, K, input->b, N, 0.0, actual, N, 16,
                                       scales[si], crts[ci], OZAKI_ENCODE_U32_BITOPS, 65536) == 0,
                  "BLAS scale=%d crt=%d", scales[si], crts[ci]);
            for (int idx = 0; idx < M * N; idx++) {
                CHECK(f64_bits(actual[idx]) == f64_bits(reference[idx]),
                      "scale=%d crt=%d idx=%d got=%a expected=%a",
                      scales[si], crts[ci], idx, actual[idx], reference[idx]);
            }
        }
    }

    for (int id = 2; id <= 4; ++id) {
        ozaki_crt_mode_t retired = (ozaki_crt_mode_t)id;
        CHECK(ozaki_dgemm_ref(M, N, K, input->a, input->b, reference, 16,
                              OZAKI_SCALE_FAST, retired, OZAKI_ENCODE_U32_BITOPS, 65536, NULL) == -1,
              "dgemm_ref accepted retired mode %d", id);
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   M, N, K, 1.0, input->a, K, input->b, N, 0.0, reference, N, 16,
                                   OZAKI_SCALE_FAST, retired, OZAKI_ENCODE_U32_BITOPS, 65536) == -1,
              "dgemm_blas_ref accepted retired mode %d", id);
    }
}

static void test_blas_layouts(void) {
    layout_inputs_t input;
    ozaki_generate_matrix(M, K, OZAKI_DIST_UNIFORM, 0.0, 1111, input.a);
    ozaki_generate_matrix(K, N, OZAKI_DIST_UNIFORM, 0.0, 2222, input.b);
    ozaki_generate_matrix(M, N, OZAKI_DIST_UNIFORM, 0.0, 3333, input.initial);
    test_blas_parity(&input);
    const ozaki_order_t orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
    const ozaki_transpose_t trans[2] = {OZAKI_NO_TRANS, OZAKI_TRANS};
    const double alphas[] = {1.0, -1.0, 0.5, -2.0, 1.5, 0.1};
    const double betas[]  = {0.0, 1.0, -1.0, 0.25, 0.1};
    double base[M * N], truth[M * N];
    for (size_t ai = 0; ai < COUNT_OF(alphas); ++ai) {
        for (size_t bi = 0; bi < COUNT_OF(betas); ++bi) {
            double alpha = alphas[ai], beta = betas[bi];
            ref_blas_hp(M, N, K, alpha, input.a, input.b, beta, input.initial, truth);
            memcpy(base, input.initial, sizeof(base));
            CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                       M, N, K, alpha, input.a, K, input.b, N, beta, base, N, 16,
                                       OZAKI_SCALE_FAST, OZAKI_CRT_EXACT_INT,
                                       OZAKI_ENCODE_U32_BITOPS, 65536) == 0,
                  "exact CRT alpha=%g beta=%g", alpha, beta);

            double max_ref = 0;
            for (int i = 0; i < M * N; ++i) max_ref = fmax(max_ref, fabs(truth[i]));
            for (int i = 0; i < M * N; ++i) {
                CHECK(isfinite(base[i]) && isfinite(truth[i]) &&
                      fabs(base[i] - truth[i]) <= 1e-14 * (max_ref + 1),
                      "s=16 alpha=%g beta=%g C[%d]=%a reference=%a", alpha, beta, i, base[i], truth[i]);
            }
            for (size_t o = 0; o < COUNT_OF(orders); ++o) {
                for (size_t i = 0; i < COUNT_OF(trans); ++i) {
                    for (size_t j = 0; j < COUNT_OF(trans); ++j) {
                        check_padded_layout(&input, base, orders[o], trans[i], trans[j],
                                            alpha, beta, OZAKI_SCALE_FAST);
                    }
                }
            }
        }
    }

    memcpy(base, input.initial, sizeof(base));
    CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                               M, N, K, -0.375, input.a, K, input.b, N, 1.25, base, N, 14,
                               OZAKI_SCALE_ACCU, OZAKI_CRT_EXACT_INT, OZAKI_ENCODE_U32_BITOPS, 65536) == 0,
          "exact CRT ACCU");
    check_padded_layout(&input, base, OZAKI_COL_MAJOR, OZAKI_TRANS, OZAKI_NO_TRANS,
                        -0.375, 1.25, OZAKI_SCALE_ACCU);
}

/* Common CPU case for the edge tests. Keep non-default CRT, scaling and
 * transpose choices explicit at their call sites. */
static int row_major_nn(int m, int n, int k, double alpha, const double *a, int lda,
                        const double *b, int ldb, double beta, double *c, int ldc) {
    return ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, 14,
                                OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536);
}

static void test_blas_rounding(void) {
    /* The exact dot 2^53+1 must be multiplied by 3 before rounding. */
    const double a[] = {0x1p53, 1}, b[] = {1, 1};
    double c = 0;
    CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                               1, 1, 2, 3, a, 2, b, 1, 0, &c, 1, 16,
                               OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536) == 0,
          "single rounding");
    CHECK(c == 0x1.8p54 + 4 && c != 0x1.8p54, "single rounding got=%a", c);

    const struct { double a, b, alpha, initial, expected; } cases[] = {
        {1.5, 2, 1, -3, 0.0}, {0, 0, -1, -0.0, 0.0}, {0x1p-600, 0x1p-500, -1, -0.0, -0.0}
    };
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        c = cases[i].initial;
        int rc = row_major_nn(1, 1, 1, cases[i].alpha, &cases[i].a, 1, &cases[i].b, 1, 1, &c, 1);
        CHECK(rc == 0 && f64_bits(c) == f64_bits(cases[i].expected),
              "staged beta case=%zu rc=%d C=%a expected=%a", i, rc, c, cases[i].expected);
    }
}

static void test_blas_quick_returns(void) {
    CHECK(row_major_nn(0, 5, 5, 1, NULL, 5, NULL, 5, 1, NULL, 5) == 0, "M=0 with NULL buffers");
    CHECK(ozaki_dgemm_blas_ref(OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                               5, 0, 5, 1, NULL, 5, NULL, 5, 1, NULL, 5, 14,
                               OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536) == 0,
          "N=0 with NULL buffers");

    double c[4 * 6], expected[4 * 6];
    for (size_t i = 0; i < COUNT_OF(c); ++i) c[i] = NAN;
    CHECK(row_major_nn(3, 4, 5, 0, NULL, 5, NULL, 4, 0, c, 6) == 0, "alpha=beta=0");
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 6; ++j) {
            double want = i < 3 && j < 4 ? 0.0 : NAN;
            CHECK(f64_bits(c[i * 6 + j]) == f64_bits(want), "alpha=beta=0 C[%d,%d]", i, j);
        }
    }

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 4; ++j) c[i * 6 + j] = i == 0 && j == 0 ? -0.0 : i * 10 + j;
    }
    memcpy(expected, c, sizeof(c));
    CHECK(row_major_nn(3, 4, 5, -0.0, NULL, 5, NULL, 4, 1, c, 6) == 0, "alpha=-0 beta=1");
    CHECK(memcmp(c, expected, sizeof(c)) == 0, "alpha=-0 beta=1 modified C");
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 4; ++j) expected[i * 6 + j] *= 0.25;
    }
    CHECK(row_major_nn(3, 4, 0, 7.5, NULL, 1, NULL, 4, 0.25, c, 6) == 0, "K=0 beta=0.25");
    CHECK(memcmp(c, expected, sizeof(c)) == 0, "K=0 beta=0.25 result or padding");
    expected[2 * 6 + 3] = c[2 * 6 + 3] = NAN;
    CHECK(row_major_nn(3, 4, 0, 7.5, NULL, 1, NULL, 4, 2, c, 6) == -1, "K=0 accepted NaN C");
    CHECK(memcmp(c, expected, sizeof(c)) == 0, "K=0 NaN C modified output");
}

static void test_blas_nonfinite(void) {
    const double invalid[] = {NAN, INFINITY, -INFINITY};
    for (size_t i = 0; i < COUNT_OF(invalid); ++i) {
        double x = invalid[i];
        const double a[] = {1, 2, 3, 4}, bad_a[] = {1, 2, x, 4};
        const double b[] = {5, 6, 7, 8}, bad_b[] = {5, x, 7, 8};
        const struct { const char *label; double alpha, beta; const double *a, *b; double last; } cases[] = {
            {"alpha", x, 1, a, b, 40}, {"beta", 1, x, a, b, 40},
            {"A", 1, 0, bad_a, b, 40}, {"B", 1, 0, a, bad_b, 40}, {"C", 1, 1, a, b, x}
        };
        for (size_t j = 0; j < COUNT_OF(cases); ++j) {
            double c[4] = {10, 20, 30, cases[j].last}, before[4];
            memcpy(before, c, sizeof(c));
            int rc = row_major_nn(2, 2, 2, cases[j].alpha, cases[j].a, 2, cases[j].b, 2, cases[j].beta, c, 2);
            CHECK(rc == -1, "non-finite %s=%g rc=%d", cases[j].label, x, rc);
            CHECK(memcmp(c, before, sizeof(c)) == 0, "non-finite %s=%g modified C", cases[j].label, x);
        }
    }
}

static void test_blas_overlap(void) {
    double buf[64], snapshot[64];
    for (int i = 0; i < 64; ++i) buf[i] = (i + 1) * 0.25;
    memcpy(snapshot, buf, sizeof(buf));
    const struct {
        const char *label;
        int m, n, k;
        ozaki_transpose_t ta;
        int a, lda, b, ldb, c, ldc;
        double beta;
    } cases[] = {
        {"C=A",       3, 3, 3, OZAKI_NO_TRANS,  0,  3, 16, 3,  0, 3, 0},
        {"C=B",       3, 3, 3, OZAKI_NO_TRANS, 16,  3,  0, 3,  0, 3, 1},
        {"corner",    3, 2, 2, OZAKI_NO_TRANS,  0,  8, 40, 2, 17, 8, 0},
        {"unequal LD", 3, 2, 2, OZAKI_NO_TRANS,  0,  8, 40, 2,  2, 6, 0},
        {"straddle",  4, 1, 2, OZAKI_TRANS,     0, 10, 40, 1,  5, 3, 0},
    };
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        int rc = ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, cases[i].ta, OZAKI_NO_TRANS,
                                      cases[i].m, cases[i].n, cases[i].k,
                                      1, buf + cases[i].a, cases[i].lda, buf + cases[i].b, cases[i].ldb,
                                      cases[i].beta, buf + cases[i].c, cases[i].ldc,
                                      14, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536);
        CHECK(rc == -1, "overlap %s rc=%d", cases[i].label, rc);
        CHECK(memcmp(buf, snapshot, sizeof(buf)) == 0, "overlap %s modified output", cases[i].label);
    }
}

static void test_disjoint_views(void) {
    /* Two rows, N=K. C starts inside the gaps of A. Verify the entire
     * backing array against an independently specified product. */
    const struct {
        int span, n, lda, ldc, offset;
        double pad, a[4], b[4], product[4];
    } cases[] = {
        {10, 1,  8, 4, 2, -99, {2, 4}, {3}, {6, 12}},
        {16, 2, 12, 5, 2, -77, {1, 2, 3, 4}, {5, 6, 7, 8}, {19, 22, 43, 50}},
        { 8, 1,  4, 4, 1, -55, {5, 9}, {2}, {10, 18}}
    };
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        int n = cases[i].n, offset = cases[i].offset, lda = cases[i].lda, ldc = cases[i].ldc;
        double ac[cases[i].span], expected[cases[i].span];
        for (int j = 0; j < cases[i].span; ++j) ac[j] = cases[i].pad;
        for (int r = 0; r < 2; ++r) memcpy(ac + r * lda, cases[i].a + r * n, n * sizeof(double));
        memcpy(expected, ac, sizeof(ac));
        for (int r = 0; r < 2; ++r) {
            memcpy(expected + offset + r * ldc, cases[i].product + r * n, n * sizeof(double));
        }
        int rc = row_major_nn(2, n, n, 1, ac, lda, cases[i].b, n, 0, ac + offset, ldc);
        CHECK(rc == 0, "disjoint lda=%d ldc=%d rc=%d", lda, ldc, rc);
        for (int j = 0; j < cases[i].span; ++j) {
            CHECK(f64_bits(ac[j]) == f64_bits(expected[j]),
                  "disjoint case=%zu index=%d got=%a expected=%a", i, j, ac[j], expected[j]);
        }
    }
}

static void test_factorization_views(void) {
    /* Legal A == B (Cholesky L * L^T) must succeed */
    double L[9] = {1, 0, 0, 2, 3, 0, 4, 5, 6};
    double LLt[9] = {0};
    CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
                               3, 3, 3, 1.0, L, 3, L, 3, 0.0, LLt, 3, 14,
                               OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                               OZAKI_ENCODE_U32_BITOPS, 65536) == 0, "A==B must be allowed");
    const double expected_product[] = {1, 2, 4, 2, 13, 23, 4, 23, 77};
    for (size_t i = 0; i < COUNT_OF(expected_product); ++i) {
        CHECK(LLt[i] == expected_product[i], "L*L^T[%zu]=%a expected=%a", i, LLt[i], expected_product[i]);
    }

    /* Legal Hybrid-LU disjoint submatrices inside same ColMajor N x N matrix (lda==ldb==ldc==N):
     * N_mat = 6, panel nb = 2:
     * L21 = Mat[2:6, 0:2], U12 = Mat[0:2, 2:6], A22 = Mat[2:6, 2:6].
     * U12 and A22 have overlapping 1D bounding boxes but disjoint 2D active elements! */
    double mat[36], mat_ref[36];
    ozaki_generate_matrix(6, 6, OZAKI_DIST_UNIFORM, 0.0, 9090ULL, mat);
    memcpy(mat_ref, mat, sizeof(mat));
    const int Nm = 6, nb = 2, rem = Nm - nb;
    double *L21 = mat + nb;
    double *U12 = mat + nb * Nm;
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
    for (int col = 0; col < Nm; ++col) {
        for (int row = 0; row < Nm; ++row) {
            if (col >= nb && row >= nb) continue;
            int idx = col * Nm + row;
            CHECK(f64_bits(mat[idx]) == f64_bits(mat_ref[idx]), "LU modified panel (%d,%d)", row, col);
        }
    }
}

static void test_invalid_blas_args(void) {
    double a[4] = {1, 2, 3, 4}, b[4] = {1, 2, 3, 4}, c[4] = {1, 2, 3, 4};
    const double before[4] = {1, 2, 3, 4};
    const struct {
        const char *label;
        ozaki_order_t order;
        ozaki_transpose_t ta, tb;
        int m, lda, ldb, ldc, s;
        const double *a, *b;
        double *c;
    } cases[] = {
        {"order",   999, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 2, 2, 2, 2, 14, a, b, c},
        {"trans A", OZAKI_ROW_MAJOR, 999, OZAKI_NO_TRANS, 2, 2, 2, 2, 14, a, b, c},
        {"trans B", OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, 999, 2, 2, 2, 2, 14, a, b, c},
        {"M",       OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, -1, 2, 2, 2, 14, a, b, c},
        {"lda",     OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,  2, 1, 2, 2, 14, a, b, c},
        {"ldb",     OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,  2, 2, 1, 2, 14, a, b, c},
        {"ldc",     OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,  2, 2, 2, 1, 14, a, b, c},
        {"s=0",     OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,  2, 2, 2, 2,  0, a, b, c},
        {"s=25",    OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,  2, 2, 2, 2, 25, a, b, c},
        {"NULL A",  OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,  2, 2, 2, 2, 14, NULL, b, c},
        {"NULL B",  OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,  2, 2, 2, 2, 14, a, NULL, c},
        {"NULL C",  OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,  2, 2, 2, 2, 14, a, b, NULL}
    };
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        int rc = ozaki_dgemm_blas_ref(cases[i].order, cases[i].ta, cases[i].tb, cases[i].m, 2, 2,
                                      1, cases[i].a, cases[i].lda, cases[i].b, cases[i].ldb,
                                      0, cases[i].c, cases[i].ldc, cases[i].s,
                                      OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536);
        CHECK(rc == -1, "invalid %s rc=%d", cases[i].label, rc);
        CHECK(memcmp(c, before, sizeof(c)) == 0, "invalid %s modified C", cases[i].label);
    }
}

int main(void) {
    printf("version=%s, mpfr=%d, openmp=%d\n", ozaki_version(), ozaki_has_mpfr(), ozaki_has_openmp());
    test_soft_boundaries();
    test_soft_f64();
    test_decompose_alpha();
    test_alpha_limits();
    test_single_rounding();
    test_cross_limb_rounding();
#ifdef OZAKI_HAVE_MPFR
    test_random_limb_rounding();
#endif
    test_blas_layouts();
    test_blas_rounding();
    test_blas_quick_returns();
    test_blas_nonfinite();
    test_blas_overlap();
    test_disjoint_views();
    test_factorization_views();
    test_invalid_blas_args();
    return test_summary("test_epilogue");
}
