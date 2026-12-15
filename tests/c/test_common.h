#ifndef OZAKI_TEST_COMMON_H
#define OZAKI_TEST_COMMON_H

#include "ozaki.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Each suite is a separate executable. Evaluate the predicate exactly once. */
static size_t g_checks, g_failures;

#define CHECK(condition, ...) do {                                      \
    ++g_checks;                                                         \
    if (!(condition)) {                                                 \
        ++g_failures;                                                   \
        fprintf(stderr, "%s:%d: %s: ", __FILE__, __LINE__, __func__);   \
        fprintf(stderr, __VA_ARGS__);                                   \
        fputc('\n', stderr);                                             \
    }                                                                   \
} while (0)

#define COUNT_OF(array) (sizeof(array) / sizeof((array)[0]))

static inline int test_summary(const char *suite) {
    printf("=== %s: %zu checks, %zu failures ===\n", suite, g_checks, g_failures);
    return g_failures != 0;
}

static inline void *test_calloc(size_t count, size_t size) {
    void *p = calloc(count, size);
    if (!p) {
        fprintf(stderr, "Cannot allocate %zu test elements of %zu bytes\n", count, size);
        exit(EXIT_FAILURE);
    }
    return p;
}

/* Preserve the zero sign and NaN payloads without type punning. */
static inline uint64_t f64_bits(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline double f64_from_bits(uint64_t u) {
    double x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static inline double make_nan_canary(uint64_t tag) {
    return f64_from_bits(0x7ff8000000000001ULL | (tag & 0x0007ffffffffffffULL));
}

static inline uint64_t rng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static inline double rng_uniform(uint64_t *state) {
    return ((double)(rng_next(state) >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

typedef struct {
    int outer, inner, ld;
} test_layout_t;

/* Derive storage from logical shape independently of production BLAS strides.
 * Both Trans and ConjTrans exchange the physical axes. */
static inline test_layout_t test_layout(int order, int trans, int rows, int cols, int pad) {
    const int row_first = (order == OZAKI_ROW_MAJOR) == (trans == OZAKI_NO_TRANS);
    const int inner = row_first ? cols : rows;
    const test_layout_t shape = {row_first ? rows : cols, inner, inner + pad};
    return shape;
}

#ifdef OZAKI_HAVE_MPFR
#include <gmp.h>
#include <mpfr.h>

/* Exactly import little-endian base-2^16 limbs. 384 + 53 significant bits
 * suffice even after multiplication by a binary64 alpha. Round only in get_d. */
static inline double mpfr_limb_reference(int sign, const uint16_t *limbs,
                                         int count, int scale, double alpha) {
    mpz_t z;
    mpfr_t x;
    mpz_init(z);
    mpz_import(z, count, -1, sizeof(*limbs), 0, 0, limbs);
    if (sign) mpz_neg(z, z);
    mpfr_init2(x, 600);
    mpfr_set_z(x, z, MPFR_RNDN);
    mpfr_mul_2si(x, x, scale, MPFR_RNDN);
    if (mpz_sgn(z) != 0) mpfr_mul_d(x, x, alpha, MPFR_RNDN);
    double expected = mpfr_get_d(x, MPFR_RNDN);
    mpfr_clear(x);
    mpz_clear(z);
    return expected;
}
#endif
#endif
