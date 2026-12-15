#pragma STDC FP_CONTRACT OFF

#include "ozaki_zgemm.h"
#include "oracle/ozaki_oracle.h"
#include "test_common.h"

#include <limits.h>
#include <math.h>

typedef ozaki_complex64_t z64;

static const z64 one = {1, 0}, zero = {0, 0};
static const int orders[] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
static const int trans[] = {OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_CONJ_TRANS};

static double rng_int_small(uint64_t *state) {
    int v = (int)(rng_next(state) % 17ULL) - 8;
    return (double)v;
}

static int same_bits(z64 x, z64 y) {
    return f64_bits(x.re) == f64_bits(y.re) && f64_bits(x.im) == f64_bits(y.im);
}

static z64 *alloc_z(test_layout_t shape) {
    return test_calloc((size_t)shape.outer * shape.ld, sizeof(z64));
}

static void fill_z(z64 *buf, test_layout_t shape, uint64_t *seed,
                   double (*sample)(uint64_t *), z64 canary) {
    for (int row = 0; row < shape.outer; ++row) {
        z64 *line = buf + row * shape.ld;
        for (int i = 0; i < shape.inner; ++i) {
            line[i].re = sample(seed);
            line[i].im = sample(seed);
        }
        for (int i = shape.inner; i < shape.ld; ++i) line[i] = canary;
    }
}

static void poison_z(z64 *buf, test_layout_t shape, z64 canary) {
    for (int i = 0; i < shape.outer * shape.ld; ++i) buf[i] = canary;
}

static void check_padding(const z64 *buf, test_layout_t shape, z64 canary,
                          const char *name, int layout) {
    for (int row = 0; row < shape.outer; ++row) {
        for (int i = shape.inner; i < shape.ld; ++i) {
            CHECK(same_bits(buf[row * shape.ld + i], canary),
                  "%s layout %d modified padding (%d,%d)", name, layout, row, i);
        }
    }
}

static uint32_t gcd_u32(uint32_t a, uint32_t b) {
    while (b != 0u) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

/* Evaluate one projection of the Gaussian product, with root = +r or -r. */
static uint32_t projected_product(int ar, int ai, int br, int bi, uint32_t root,
                                  uint16_t m, uint64_t reciprocal) {
    int8_t a = ozaki_center_mod_u8((ar + root * ai) % m, m);
    int8_t b = ozaki_center_mod_u8((br + root * bi) % m, m);
    return ozaki_barrett_mod_i32(a * b, m, reciprocal);
}

static void test_z2m_moduli_and_abi(void) {
    printf("Checking 22 4k+1 moduli, ring isomorphism, bit capacities, and ABI...\n");

    CHECK(sizeof(z64) == 16, "ozaki_complex64_t size=%zu", sizeof(z64));
    CHECK(sizeof(ozaki_metal_zgemm_options_t) == 48,
          "ozaki_metal_zgemm_options_t size=%zu", sizeof(ozaki_metal_zgemm_options_t));
    CHECK(sizeof(ozaki_metal_zgemm_info_t) == 192,
          "ozaki_metal_zgemm_info_t size=%zu", sizeof(ozaki_metal_zgemm_info_t));
    CHECK(OZAKI_CONJ_TRANS == 113, "OZAKI_CONJ_TRANS=%d", OZAKI_CONJ_TRANS);

    ozaki_metal_zgemm_options_t opts;
    ozaki_zgemm_options_init(&opts);
    CHECK(opts.s == 18 && opts.scale_mode == OZAKI_SCALE_FAST &&
          opts.crt_mode == OZAKI_CRT_LIMB16 && opts.backend == OZAKI_BACKEND_AUTO &&
          opts.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO && opts.imbalance_delta_bits == 12,
          "ozaki_zgemm_options_init defaults mismatch");

    static const uint16_t expected_m[OZAKI_Z2M_MAX_MODULI] = {
        241, 233, 229, 221, 205, 197, 193, 181,
        173, 157, 149, 137, 113, 109, 101,  97,
         89,  73,  61,  53,  37,  29
    };

    ozaki_z2m_moduli_table_t tbl;
    CHECK(ozaki_z2m_moduli_init(0, &tbl) < 0, "s=0 must fail");
    CHECK(ozaki_z2m_moduli_init(23, &tbl) < 0, "s=23 must fail");
    CHECK(ozaki_z2m_moduli_init(15, NULL) < 0, "NULL out must fail");

    const int minimum_bits[OZAKI_Z2M_MAX_MODULI + 1] = {[15] = 111, [18] = 130, [22] = 152};
    for (int s = 1; s <= OZAKI_Z2M_MAX_MODULI; s++) {
        int rc = ozaki_z2m_moduli_init(s, &tbl);
        CHECK(rc == 0, "ozaki_z2m_moduli_init(%d) failed rc=%d", s, rc);
        CHECK(tbl.s == s && tbl.crt_table.s == s, "table s mismatch at s=%d", s);
        if (minimum_bits[s]) {
            CHECK(tbl.crt_table.log2_M >= minimum_bits[s], "s=%d capacity=%g bits expected >=%d",
                  s, tbl.crt_table.log2_M, minimum_bits[s]);
        }
    }

    /* Full table checks at s = 22 */
    CHECK(ozaki_z2m_moduli_init(OZAKI_Z2M_MAX_MODULI, &tbl) == 0, "init s=22 failed");
    for (int i = 0; i < OZAKI_Z2M_MAX_MODULI; i++) {
        uint32_t m = tbl.m[i];
        uint32_t r = tbl.r[i];
        uint32_t inv2 = tbl.inv2[i];
        uint32_t inv2r = tbl.inv2r[i];

        CHECK(m == expected_m[i], "m[%d]=%u != %u", i, m, expected_m[i]);
        CHECK(tbl.crt_table.m[i] == m, "crt_table.m[%d] mismatch", i);
        CHECK((m % 4u) == 1u, "m[%d]=%u is not 4k+1", i, m);
        CHECK(((r * r + 1u) % m) == 0u, "r[%d]^2 != -1 mod %u (r=%u)", i, m, r);
        CHECK(((2u * inv2) % m) == 1u, "2*inv2[%d] != 1 mod %u", i, m);
        CHECK(((2u * r * inv2r) % m) == 1u, "2*r*inv2r[%d] != 1 mod %u", i, m);

        for (int j = i + 1; j < OZAKI_Z2M_MAX_MODULI; j++) {
            CHECK(gcd_u32(m, tbl.m[j]) == 1u,
                  "m[%d]=%u and m[%d]=%u not coprime", i, m, j, tbl.m[j]);
        }
    }

    /* Direct ring isomorphism check for all 22 moduli. */
    uint64_t seed = 0x5A2E112233445566ULL;
    for (int t = 0; t < OZAKI_Z2M_MAX_MODULI; t++) {
        uint32_t m = tbl.m[t];
        uint32_t r = tbl.r[t];
        uint32_t inv2 = tbl.inv2[t];
        uint32_t inv2r = tbl.inv2r[t];
        for (int trial = 0; trial < 200; trial++) {
            int ar = (int)(rng_next(&seed) % m);
            int ai = (int)(rng_next(&seed) % m);
            int br = (int)(rng_next(&seed) % m);
            int bi = (int)(rng_next(&seed) % m);

            uint64_t reciprocal = tbl.crt_table.barrett_recip[t];
            uint32_t cp = projected_product(ar, ai, br, bi, r, m, reciprocal);
            uint32_t cm = projected_product(ar, ai, br, bi, m - r, m, reciprocal);
            uint32_t cr = (inv2 * (cp + cm)) % m;
            uint32_t ci = (inv2r * (cp + m - cm)) % m;

            int exp_r = ((ar * br - ai * bi) % (int)m + (int)m) % (int)m;
            int exp_i = ((ar * bi + ai * br) % (int)m + (int)m) % (int)m;
            CHECK((int)cr == exp_r && (int)ci == exp_i,
                  "ring iso mismatch m=%u trial=%d got=(%u,%u) exp=(%d,%d)",
                  m, trial, cr, ci, exp_r, exp_i);
        }
    }
}

/* Exact dyadic products compare component by component. Signed zeros have
 * separate bit-level tests since CPU libraries may canonicalize them. */
static void compare_exact(const z64 *actual, const z64 *expected, test_layout_t shape,
                          const char *name, int order, int ta, int tb) {
    for (int row = 0; row < shape.outer; ++row) {
        for (int i = 0; i < shape.inner; ++i) {
            int idx = row * shape.ld + i;
            z64 got = actual[idx], want = expected[idx];
            CHECK(got.re == want.re && got.im == want.im,
                  "2M vs %s order=%d trans=(%d,%d) (%d,%d) got=(%a,%a) expected=(%a,%a)",
                  name, order, ta, tb, row, i, got.re, got.im, want.re, want.im);
        }
    }
}

/* Keep the absolute-plus-relative tolerance used for continuous inputs.
 * An unordered comparison must fail, including when the first NaN occurs
 * after a finite maximum. */
static void compare_continuous(const z64 *actual, const z64 *expected, test_layout_t shape,
                               double tolerance, int strict, const char *name, int layout, int test) {
    for (int row = 0; row < shape.outer; ++row) {
        for (int i = 0; i < shape.inner; ++i) {
            int idx = row * shape.ld + i;
            z64 got = actual[idx], want = expected[idx];
            double err = hypot(got.re - want.re, got.im - want.im);
            double scaled = err / (hypot(want.re, want.im) + 1.0);
            CHECK(isfinite(scaled) && (strict ? scaled < tolerance : scaled <= tolerance),
                  "%s layout=%d case=%d (%d,%d) got=(%a,%a) expected=(%a,%a) scaled=%g tol=%g",
                  name, layout, test, row, i, got.re, got.im, want.re, want.im, scaled, tolerance);
        }
    }
}

static void test_z2m_integers(uint64_t *seed, int oi, int ai, int bi) {
    enum { M = 7, N = 6, K = 11 };
    const z64 alphas[] = {{1, 0}, {-1, 0}, {0, 1}, {2, -3}};
    const z64 betas[] = {{0, 0}, {1, 0}, {-1, 0}, {0.5, -0.25}};
    const z64 canary = {make_nan_canary(0xCAFE1), make_nan_canary(0xBEEF2)};
    int order = orders[oi], ta = trans[ai], tb = trans[bi];
    int layout = (oi * COUNT_OF(trans) + ai) * COUNT_OF(trans) + bi;
    const test_layout_t a = test_layout(order, ta, M, K, 3);
    const test_layout_t b = test_layout(order, tb, K, N, 2);
    const test_layout_t c = test_layout(order, OZAKI_NO_TRANS, M, N, 4);
    z64 A[a.outer * a.ld], B[b.outer * b.ld];
    z64 ref[c.outer * c.ld], neon[c.outer * c.ld], mpfr[c.outer * c.ld];

    fill_z(A, a, seed, rng_int_small, canary);
    fill_z(B, b, seed, rng_int_small, canary);
    fill_z(ref, c, seed, rng_int_small, canary);
    z64 alpha = alphas[layout % COUNT_OF(alphas)], beta = betas[(ai + bi) % COUNT_OF(betas)];
    if (beta.re == 0 && beta.im == 0) poison_z(ref, c, canary);
    memcpy(neon, ref, sizeof(ref));
    memcpy(mpfr, ref, sizeof(ref));

    const int s = (ai + bi) % 2 ? 18 : 15;
    const ozaki_scale_mode_t scale = (oi + ai) % 2 ? OZAKI_SCALE_ACCU : OZAKI_SCALE_FAST;
    const ozaki_crt_mode_t crt = bi ? OZAKI_CRT_LIMB16 : OZAKI_CRT_EXACT_INT;
    int rc = ozaki_zgemm_ref(order, ta, tb, M, N, K, alpha, A, a.ld, B, b.ld, beta, ref, c.ld,
                             s, scale, crt, 3);
    int rc_n = ozaki_cpu_neon_zgemm(order, ta, tb, M, N, K, alpha, A, a.ld, B, b.ld, beta, neon, c.ld);
    CHECK(rc == 0 && rc_n == 0, "exact order=%d trans=(%d,%d) rc=(%d,%d)", order, ta, tb, rc, rc_n);
    check_padding(ref, c, canary, "2M", layout);
    check_padding(neon, c, canary, "NEON", layout);
    compare_exact(ref, neon, c, "NEON", order, ta, tb);
    if (ozaki_has_mpfr()) {
        rc = ozaki_zgemm_mpfr(order, ta, tb, M, N, K, alpha, A, a.ld, B, b.ld, beta, mpfr, c.ld, 512);
        CHECK(rc == 0, "MPFR layout=%d rc=%d", layout, rc);
        check_padding(mpfr, c, canary, "MPFR", layout);
        compare_exact(ref, mpfr, c, "MPFR", order, ta, tb);
    }
}

static void test_z2m_continuous(uint64_t *seed) {
    enum { M = 12, N = 10, K = 32 };
    const z64 canary = {make_nan_canary(0xCAFE1), make_nan_canary(0xBEEF2)};
    const struct { z64 alpha, beta; } cases[] = {
        {{1, 0}, {0, 0}}, {{0.1, -0.3}, {0.5, -0.25}}
    };
    const test_layout_t c = {M, N, N};
    z64 A[M * K], B[K * N], initial[M * N], ref[M * N], neon[M * N], mpfr[M * N];
    fill_z(A, (test_layout_t){M, K, K}, seed, rng_uniform, canary);
    fill_z(B, (test_layout_t){K, N, N}, seed, rng_uniform, canary);
    fill_z(initial, c, seed, rng_uniform, canary);
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        z64 alpha = cases[i].alpha, beta = cases[i].beta;
        memcpy(ref, initial, sizeof(ref));
        memcpy(mpfr, initial, sizeof(mpfr));
        memcpy(neon, initial, sizeof(neon));
        int rc = ozaki_zgemm_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 M, N, K, alpha, A, K, B, N, beta, ref, N,
                                 18, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 16);
        int rc_n = ozaki_cpu_neon_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                        M, N, K, alpha, A, K, B, N, beta, neon, N);
        CHECK(rc == 0 && rc_n == 0, "continuous case=%zu rc=(%d,%d)", i, rc, rc_n);
        if (ozaki_has_mpfr()) {
            rc = ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                  M, N, K, alpha, A, K, B, N, beta, mpfr, N, 512);
            CHECK(rc == 0, "MPFR continuous case=%zu rc=%d", i, rc);
            compare_continuous(ref, mpfr, c, 1e-14, 1, "2M vs MPFR", 0, i);
        } else {
            compare_continuous(ref, neon, c, 1e-14, 1, "2M vs NEON", 0, i);
        }
    }

    /* Reject a non-finite A or an active non-finite C before any write. */
    for (int bad_c = 0; bad_c <= 1; ++bad_c) {
        A[3].im = bad_c ? 0.25 : NAN;
        if (bad_c) initial[5].re = INFINITY;
        memcpy(ref, initial, sizeof(ref));
        int rc = ozaki_zgemm_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 M, N, K, one, A, K, B, N, bad_c ? one : zero, ref, N,
                                 18, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 16);
        CHECK(rc == -1, "non-finite %c rc=%d", bad_c ? 'C' : 'A', rc);
        CHECK(memcmp(ref, initial, sizeof(ref)) == 0, "non-finite %c modified C", bad_c ? 'C' : 'A');
    }
}

static void test_z2m_signed_zero(void) {
    const z64 neg_one = {-1, 0}, neg_zero = {-0.0, -0.0};
    const struct { int k; z64 alpha; } cases[] = {{0, one}, {4, zero}};
    for (size_t j = 0; j < COUNT_OF(cases); ++j) {
        int k = cases[j].k;
        z64 c[2] = {{0, 0}, {0, 0}};
        int rc = ozaki_zgemm_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 1, 2, k, cases[j].alpha, NULL, 1, NULL, 1, neg_one, c, 2,
                                 18, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 16);
        CHECK(rc == 0, "beta=(-1,0) k=%d rc=%d", k, rc);
        for (int i = 0; i < 2; ++i) {
            CHECK(same_bits(c[i], neg_zero), "k=%d C[%d]=(%a,%a) expected (-0,-0)",
                  k, i, c[i].re, c[i].im);
        }
    }
}

typedef int (*cpu_zgemm_fn)(int, int, int, int, int, int, z64,
                            const z64 *, int, const z64 *, int, z64, z64 *, int);
typedef struct {
    const char *name;
    int available;
    cpu_zgemm_fn run;
} cpu_backend_t;

static void test_cpu_layout(uint64_t *seed, int oi, int ai, int bi, const cpu_backend_t backends[],
                            size_t count) {
    enum { M = 19, N = 17, K = 23 };
    const z64 canary = {make_nan_canary(0xA11CE), make_nan_canary(0xB0B02)};
    const z64 alphas[] = {{1, 0}, {0.3, -0.7}, {0, 0}, {0, -1.5}};
    const z64 betas[] = {{0, 0}, {1, 0}, {-1, 0}, {-0.4, 0.8}};
    int order = orders[oi], ta = trans[ai], tb = trans[bi];
    int layout = (oi * COUNT_OF(trans) + ai) * COUNT_OF(trans) + bi;
    const test_layout_t a = test_layout(order, ta, M, K, 5);
    const test_layout_t b = test_layout(order, tb, K, N, 3);
    const test_layout_t c = test_layout(order, OZAKI_NO_TRANS, M, N, 7);
    z64 *A = alloc_z(a), *B = alloc_z(b), *initial = alloc_z(c);
    z64 *neon = alloc_z(c), *candidate = alloc_z(c);
    size_t bytes = (size_t)c.outer * c.ld * sizeof(z64);
    fill_z(A, a, seed, rng_uniform, canary);
    fill_z(B, b, seed, rng_uniform, canary);
    /* Consume the initial draw even when beta=0 to keep the input stream stable. */
    fill_z(initial, c, seed, rng_uniform, canary);
    for (size_t i = 0; i < COUNT_OF(alphas); ++i) {
        z64 alpha = alphas[i], beta = betas[(i + ai + bi) % COUNT_OF(betas)];
        if (beta.re == 0 && beta.im == 0) poison_z(initial, c, canary);
        else fill_z(initial, c, seed, rng_uniform, canary);
        memcpy(neon, initial, bytes);
        int rc = ozaki_cpu_neon_zgemm(order, ta, tb, M, N, K, alpha, A, a.ld, B, b.ld, beta, neon, c.ld);
        CHECK(rc == 0, "NEON layout=%d case=%zu rc=%d", layout, i, rc);
        check_padding(neon, c, canary, "NEON", layout);
        for (size_t j = 0; j < count; ++j) {
            const cpu_backend_t *backend = &backends[j];
            if (!backend->available || backend->run == ozaki_cpu_neon_zgemm) continue;
            memcpy(candidate, initial, bytes);
            rc = backend->run(order, ta, tb, M, N, K, alpha, A, a.ld, B, b.ld, beta, candidate, c.ld);
            CHECK(rc == 0, "%s layout=%d case=%zu rc=%d", backend->name, layout, i, rc);
            check_padding(candidate, c, canary, backend->name, layout);
            compare_continuous(candidate, neon, c, 1e-13, 0, backend->name, layout, i);
        }
    }
    free(A);
    free(B);
    free(initial);
    free(neon);
    free(candidate);
}

static void test_cpu_nonfinite(const cpu_backend_t *backend) {
    enum { M = 8, N = 8, K = 16 };
    const char *name = backend->name;
    cpu_zgemm_fn run = backend->run;
    z64 A[M * K], B[K * N], C[M * N] = {{0}};
    /* The mixed-sign dot is (1.5,3.5). Scaling each term by infinity
     * before summation would poison both positive components. */
    for (int k = 0; k < K; ++k) {
        double sign = k % 2 ? -1 : 1;
        for (int i = 0; i < M; ++i) A[i * K + k] = k ? (z64){sign, -sign} : (z64){2, 3};
        for (int j = 0; j < N; ++j) B[k * N + j] = k ? (z64){0.5, 0} : one;
    }
    const z64 alphas[] = {{INFINITY, 0}, {NAN, NAN}};
    for (size_t i = 0; i < COUNT_OF(alphas); ++i) {
        int rc = run(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                     M, N, K, alphas[i], A, K, B, N, zero, C, N);
        CHECK(rc == 0, "%s alpha=(%g,%g) rc=%d", name, alphas[i].re, alphas[i].im, rc);
        for (int j = 0; j < M * N; ++j) {
            int ok = isnan(alphas[i].re) ? isnan(C[j].re) && isnan(C[j].im)
                                         : C[j].re == INFINITY && C[j].im == INFINITY;
            CHECK(ok, "%s alpha=(%g,%g) C[%d]=(%a,%a)", name,
                  alphas[i].re, alphas[i].im, j, C[j].re, C[j].im);
        }
    }
    if (run == ozaki_cpu_neon_zgemm) {
        CHECK(run(999, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 2, 2, 2,
                  one, A, 2, B, 2, zero, C, 2) == -1, "NEON accepted invalid order");
        CHECK(run(OZAKI_ROW_MAJOR, 114, OZAKI_NO_TRANS, 2, 2, 2,
                  one, A, 2, B, 2, zero, C, 2) == -1, "NEON accepted invalid transpose");
    }
    CHECK(run(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 0, 2, 2,
              one, NULL, 1, NULL, 1, zero, NULL, 1) == 0, "%s M=0", name);
}

static void test_cpu_infinite_product(const cpu_backend_t *backend) {
    /* Multiplying a complex infinity by a purely real or imaginary scalar
     * must not evaluate the vanishing cross term as 0 * Inf. */
    const z64 big = {1e200, 0};
    const struct {
        int k;
        z64 alpha, beta, initial, expected;
    } cases[] = {
        {1, { 1, 0}, { 0, 0}, {0, 0}, { INFINITY, 0}},
        {1, {-1, 0}, { 0, 0}, {0, 0}, {-INFINITY, 0}},
        {1, { 0, 1}, { 0, 0}, {0, 0}, {0, INFINITY}},
        {0, { 1, 0}, {-1, 0}, {INFINITY, 0}, {-INFINITY, 0}},
        {0, { 1, 0}, { 2, 0}, {INFINITY, 0}, { INFINITY, 0}},
        {0, { 1, 0}, { 0, 1}, {INFINITY, 0}, {0, INFINITY}},
        {1, { 0, 0}, {-1, 0}, {INFINITY, 0}, {-INFINITY, 0}},
        {1, {-0., 0}, {2, -0.}, {INFINITY, 1}, { INFINITY, 2}},
        {1, {0, -0.}, {-0., 1}, {INFINITY, 1}, {-1, INFINITY}},
        {1, {0, -0.}, {-0., 0}, {NAN, NAN}, {0, 0}},
    };
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        z64 alpha = cases[i].alpha, beta = cases[i].beta;
        z64 c = cases[i].initial, want = cases[i].expected;
        const z64 *x = cases[i].k && (alpha.re != 0 || alpha.im != 0) ? &big : NULL;
        int rc = backend->run(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                              1, 1, cases[i].k, alpha, x, 1, x, 1, beta, &c, 1);
        CHECK(rc == 0, "%s infinite product case=%zu rc=%d", backend->name, i, rc);
        CHECK(c.re == want.re && c.im == want.im, "%s case=%zu got=(%a,%a) expected=(%a,%a)",
              backend->name, i, c.re, c.im, want.re, want.im);
    }
}

static void test_z2m_complex_alpha_single_rounding(void) {
    printf("Checking 2M wide complex alpha single rounding...\n");
    static const struct {
        const char *name;
        z64 a, b, alpha, expected;
    } cases[] = {
        {"intermediate overflow", {0x1p700, 0x1p698}, {0x1p294, 0}, {0x1p30, 0x1p29},
         {0x1.cp1023, 0x1.8p1023}},
        {"intermediate underflow", {0x1p-700, 0x1p-700}, {0x1p-374, 0}, {0.5, 0.5},
         {0, 0x1p-1074}},
        {"overflow with exact cancellation", {0x1p700, 0x1p700}, {0x1p300, 0}, {0x1p40, 0x1p40},
         {0, INFINITY}},
        {"long product tail", {0x1.0000000000001p0, -1}, {1, 0}, {0x1.fffffffffffffp-1, 0x1p-56},
         {0x1.0000000000001p0, -0x1.fffffffffffffp-1}},
        {"wide midpoint below", {0x1.0000002p0, 1}, {1, 0}, {0x1.0000004p1000, 0x1p-1000},
         {0x1.0000006p1000, 0x1.0000004p1000}},
        {"wide midpoint above", {0x1.0000002p0, 1}, {1, 0}, {0x1.0000004p1000, -0x1p-1000},
         {0x1.0000006000001p1000, 0x1.0000004p1000}},
        {"binade midpoint below", {0x1.0000002p0, 1}, {1, 0}, {0x1.ffffffcp-1, 0x1p-60},
         {0x1.fffffffffffffp-1, 0x1.ffffffcp-1}},
        {"binade midpoint above", {0x1.0000002p0, 1}, {1, 0}, {0x1.ffffffcp-1, -0x1p-60},
         {1, 0x1.ffffffcp-1}},
        {"positive subnormal midpoint", {0x1p-700, 0x1p-700}, {0x1p-374, 0}, {0.5, 0x1p-57},
         {0, 0x1p-1074}},
        {"negative subnormal midpoint", {0x1p-700, 0x1p-700}, {0x1p-374, 0}, {-0.5, 0x1p-57},
         {-0x1p-1074, -0.0}},
        {"partially clipped tail", {0x1.0000002p0, 1}, {1, 0}, {0x1.0000004p0, -0x1.0000000000001p-250},
         {0x1.0000006000001p0, 0x1.0000004p0}},
    };
    const z64 beta = {0, -0.0};
    const z64 initial = {NAN, NAN};
    for (size_t i = 0; i < COUNT_OF(cases); i++) {
        const z64 expected = cases[i].expected;
        if (ozaki_has_mpfr()) {
            z64 ref = initial;
            /* Exact addition for the two terms separated by about 2000 bits. */
            int rc = ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                      1, 1, 1, cases[i].alpha, &cases[i].a, 1, &cases[i].b, 1,
                                      beta, &ref, 1, 4096);
            CHECK(rc == 0 && same_bits(ref, expected),
                  "%s MPFR rc=%d got (%a, %a), expected (%a, %a)",
                  cases[i].name, rc, ref.re, ref.im, expected.re, expected.im);
        }
        for (int s = 18; s <= 22; s += 4) {
            z64 out = initial;
            int rc = ozaki_zgemm_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     1, 1, 1, cases[i].alpha, &cases[i].a, 1, &cases[i].b, 1,
                                     beta, &out, 1, s, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 1024);
            CHECK(rc == 0 && same_bits(out, expected),
                  "%s s=%d C11 2M rc=%d got (%a, %a), expected (%a, %a)",
                  cases[i].name, s, rc, out.re, out.im, expected.re, expected.im);
        }
    }
}

static void test_mpfr_cancellation(void) {
    const z64 a = one, b = one;
    const z64 alpha = {0x1p500, 0}, beta = {0x1p500, 1};
    const double hi = 0x1p1000, lo = 0x1p-1000;
    const z64 real[] = {{hi, 0}, {lo, 0}, {-hi, 0}};
    const z64 complex_values[] = {{hi, hi}, {lo, lo}, {-hi, -hi}};
    const z64 ones[] = {{1, 0}, {1, 0}, {1, 0}};
    const int precisions[] = {0, 512};
    for (size_t i = 0; i < COUNT_OF(precisions); ++i) {
        int prec = precisions[i];
        z64 c = {-1, -0x1p-500};
        int rc = ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                  1, 1, 1, alpha, &a, 1, &b, 1, beta, &c, 1, prec);
        CHECK(rc == 0 && c.re == 0x1p-500 && c.im == -2,
              "MPFR cancellation prec=%d rc=%d got=(%a,%a)", prec, rc, c.re, c.im);

        /* The dot must preserve the 2^-1000 term even when multiplied by
         * infinity. Check each nonzero component of the resulting product. */
        const struct { const z64 *input; z64 factor; } cases[] = {
            {real, {INFINITY, 0}}, {complex_values, {INFINITY, 0}}, {real, {0, INFINITY}}
        };
        for (size_t j = 0; j < COUNT_OF(cases); ++j) {
            c = zero;
            z64 factor = cases[j].factor;
            rc = ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                  1, 1, 3, factor, cases[j].input, 3, ones, 1, zero, &c, 1, prec);
            int need_im = factor.im != 0 || cases[j].input == complex_values;
            CHECK(rc == 0 && (factor.re == 0 || c.re == INFINITY) && (!need_im || c.im == INFINITY),
                  "MPFR infinite factor case=%zu prec=%d rc=%d got=(%a,%a)", j, prec, rc, c.re, c.im);
        }

        /* 2^500 * (2^-1000 - 2^-1000 + 2^-1050) = 2^-550. */
        c = (z64){-lo + 0x1p-1050, 0};
        rc = ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                              1, 1, 3, alpha, real, 3, ones, 1, alpha, &c, 1, prec);
        CHECK(rc == 0 && c.re == 0x1p-550 && c.im == 0,
              "MPFR finite factor prec=%d rc=%d got=(%a,%a)", prec, rc, c.re, c.im);
    }
}

static void test_mpfr_inputs(void) {
    const z64 a = one, b = one;
    for (int active = 0; active <= 1; ++active) {
        z64 c = {INFINITY, 0};
        int rc = ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                  1, 1, 1, active ? one : zero, &a, 1, &b, 1, one, &c, 1, 512);
        CHECK(rc == 0 && c.re == INFINITY && c.im == 0,
              "MPFR beta=(1,0) active=%d rc=%d got=(%a,%a)", active, rc, c.re, c.im);
    }
    z64 matrix[4] = {{1.25, 1.75}, {2, 0.5}, {0.5, -1}, {3, 1}};
    z64 before[4];
    memcpy(before, matrix, sizeof(before));
    CHECK(ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                           2, 2, 2, one, matrix, 2, matrix, 2, zero, matrix, 2, 512) == -1,
          "MPFR accepted C==A overlap");
    CHECK(memcmp(matrix, before, sizeof(before)) == 0, "MPFR overlap modified C");
    const int invalid[] = {1, -1, 52};
    for (size_t i = 0; i < COUNT_OF(invalid); ++i) {
        CHECK(ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                               1, 1, 1, zero, &a, 1, &b, 1, one, matrix, 1, invalid[i]) == -1,
              "MPFR accepted precision=%d", invalid[i]);
    }
}

static void test_z2m_invalid_inputs(void) {
    z64 A[4] = {{1, 0}, {0, 1}, {2, -1}, {1, 2}};
    z64 B[4] = {{1, 1}, {2, 0}, {0, -1}, {1, 0}};
    z64 C[4] = {{0}};
    const struct { int crt, block; z64 *out; } cases[] = {
        {2, 0, C}, {3, 0, C}, {4, 0, C}, {OZAKI_CRT_LIMB16, -1, C}, {OZAKI_CRT_LIMB16, 0, A}
    };
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        z64 before[4];
        memcpy(before, cases[i].out, sizeof(before));
        int rc = ozaki_zgemm_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, one, A, 2, B, 2, zero, cases[i].out, 2, 18,
                                 OZAKI_SCALE_FAST, cases[i].crt, cases[i].block);
        CHECK(rc == -1, "2M invalid case=%zu rc=%d", i, rc);
        CHECK(memcmp(before, cases[i].out, sizeof(before)) == 0, "2M invalid case=%zu modified C", i);
    }
}

static void test_z2m_inactive_output_span(void) {
    const z64 initial = {3, -0.0}, beta = {-2, 0}, scaled = {-6, 0.0};
    const struct { int k; z64 alpha; } cases[] = {{0, one}, {4, zero}};
    for (size_t oi = 0; oi < COUNT_OF(orders); ++oi) {
        int order = orders[oi];
        for (size_t i = 0; i < COUNT_OF(cases); ++i) {
            z64 c = initial;
            int k = cases[i].k;
            z64 alpha = cases[i].alpha;
            /* The output span overflows size_t even though each dimension fits int. */
            int rc = ozaki_zgemm_ref(order, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     INT_MAX, INT_MAX, k, alpha, NULL, 0, NULL, 0, beta, &c, INT_MAX,
                                     18, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 16);
            CHECK(rc == -1, "2M inactive output span order=%d k=%d rc=%d", order, k, rc);
            CHECK(same_bits(c, initial), "2M inactive output span order=%d k=%d modified C", order, k);

            /* One active element still fits with a large leading dimension. */
            rc = ozaki_zgemm_ref(order, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 1, 1, k, alpha, NULL, 0, NULL, 0, beta, &c, INT_MAX,
                                 18, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 16);
            CHECK(rc == 0 && same_bits(c, scaled),
                  "2M inactive dot order=%d k=%d rc=%d got=(%a,%a)", order, k, rc, c.re, c.im);
        }

        CHECK(ozaki_zgemm_ref(order, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                               0, 2, 1, one, NULL, 0, NULL, 0, beta, NULL, 0,
                               18, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 16) == 0,
              "2M empty output order=%d", order);
    }
}

int main(void) {
    test_z2m_moduli_and_abi();
    const cpu_backend_t backends[] = {
        {"NEON", 1, ozaki_cpu_neon_zgemm},
        {"Accelerate", ozaki_cpu_accelerate_has_zgemm(), ozaki_cpu_accelerate_zgemm},
        {"OpenBLAS", ozaki_cpu_openblas_has_zgemm(), ozaki_cpu_openblas_zgemm},
        {"SME/NEON", 1, ozaki_sme_neon_zgemm}
    };
    printf("Checking 2M and CPU ZGEMM (neon=1, accelerate=%d, openblas=%d, mpfr=%d)\n",
           backends[1].available, backends[2].available, ozaki_has_mpfr());
    uint64_t exact_seed = 0x1122334455667788ULL, cpu_seed = 0xDEADBEEFCAFE1234ULL;
    for (size_t oi = 0; oi < COUNT_OF(orders); ++oi) {
        for (size_t ai = 0; ai < COUNT_OF(trans); ++ai) {
            for (size_t bi = 0; bi < COUNT_OF(trans); ++bi) {
                test_z2m_integers(&exact_seed, oi, ai, bi);
                test_cpu_layout(&cpu_seed, oi, ai, bi, backends, COUNT_OF(backends));
            }
        }
    }
    test_z2m_continuous(&exact_seed);
    test_z2m_signed_zero();
    test_z2m_complex_alpha_single_rounding();
    for (size_t i = 0; i < COUNT_OF(backends); ++i) {
        if (!backends[i].available) continue;
        test_cpu_nonfinite(&backends[i]);
        test_cpu_infinite_product(&backends[i]);
    }
    if (ozaki_has_mpfr()) {
        test_mpfr_cancellation();
        test_mpfr_inputs();
    }
    test_z2m_invalid_inputs();
    test_z2m_inactive_output_span();
    return test_summary("test_zgemm_core");
}
