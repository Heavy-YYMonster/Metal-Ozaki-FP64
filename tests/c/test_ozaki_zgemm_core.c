#pragma STDC FP_CONTRACT OFF

#include "ozaki_zgemm.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        g_checks++;                                                            \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static uint64_t rng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static double rng_uniform(uint64_t *state) {
    return ((double)(rng_next(state) >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static double rng_int_small(uint64_t *state) {
    int v = (int)(rng_next(state) % 17ULL) - 8;
    return (double)v;
}

static uint64_t f64_bits(double x) {
    uint64_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static double make_nan_canary(uint64_t tag) {
    uint64_t bits = 0x7ff8000000000001ULL | (tag & 0x0007ffffffffffffULL);
    double d = 0.0;
    memcpy(&d, &bits, sizeof(d));
    return d;
}

static uint32_t gcd_u32(uint32_t a, uint32_t b) {
    while (b != 0u) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static void fill_z_with_canary(
    ozaki_complex64_t *buf, int outer, int inner, int ld,
    uint64_t *seed, int exact_int, ozaki_complex64_t canary)
{
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            size_t idx = (size_t)o * (size_t)ld + (size_t)i;
            buf[idx].re = exact_int ? rng_int_small(seed) : rng_uniform(seed);
            buf[idx].im = exact_int ? rng_int_small(seed) : rng_uniform(seed);
        }
        for (int i = inner; i < ld; i++) {
            buf[(size_t)o * (size_t)ld + (size_t)i] = canary;
        }
    }
}

static void verify_z_canary(
    const ozaki_complex64_t *buf, int outer, int inner, int ld,
    ozaki_complex64_t canary, const char *label)
{
    uint64_t cr = f64_bits(canary.re);
    uint64_t ci = f64_bits(canary.im);
    for (int o = 0; o < outer; o++) {
        for (int i = inner; i < ld; i++) {
            ozaki_complex64_t got = buf[(size_t)o * (size_t)ld + (size_t)i];
            if (f64_bits(got.re) != cr || f64_bits(got.im) != ci) {
                CHECK(0, "%s: padding canary corrupted at outer=%d inner=%d", label, o, i);
                return;
            }
        }
    }
}

/* ============================================================================
 * 1. 22 4k+1 Moduli, Ring Isomorphism & ABI Invariants
 * ============================================================================ */

static void test_z2m_moduli_and_abi(void) {
    printf("[1] Testing 22 4k+1 moduli, ring isomorphism, bit capacities, and ABI...\n");

    CHECK(sizeof(ozaki_complex64_t) == 16, "ozaki_complex64_t size=%zu", sizeof(ozaki_complex64_t));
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

    for (int s = 1; s <= OZAKI_Z2M_MAX_MODULI; s++) {
        int rc = ozaki_z2m_moduli_init(s, &tbl);
        CHECK(rc == 0, "ozaki_z2m_moduli_init(%d) failed rc=%d", s, rc);
        CHECK(tbl.s == s && tbl.crt_table.s == s, "table s mismatch at s=%d", s);
        if (s == 15) {
            CHECK(tbl.crt_table.log2_M >= 111.0,
                  "s=15 bit capacity %.4f < 111.0", tbl.crt_table.log2_M);
        }
        if (s == 18) {
            CHECK(tbl.crt_table.log2_M >= 130.0,
                  "s=18 bit capacity %.4f < 130.0", tbl.crt_table.log2_M);
        }
        if (s == 22) {
            CHECK(tbl.crt_table.log2_M >= 152.0,
                  "s=22 bit capacity %.4f < 152.0", tbl.crt_table.log2_M);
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

    /* Direct ring isomorphism spot-check across all 22 moduli */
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

            uint32_t ap = ((uint32_t)ar + r * (uint32_t)ai) % m;
            uint32_t am = ((uint32_t)ar + (m - r) * (uint32_t)ai) % m;
            uint32_t bp = ((uint32_t)br + r * (uint32_t)bi) % m;
            uint32_t bm = ((uint32_t)br + (m - r) * (uint32_t)bi) % m;

            int8_t ap_c = ozaki_center_mod_u8((uint8_t)ap, (uint16_t)m);
            int8_t am_c = ozaki_center_mod_u8((uint8_t)am, (uint16_t)m);
            int8_t bp_c = ozaki_center_mod_u8((uint8_t)bp, (uint16_t)m);
            int8_t bm_c = ozaki_center_mod_u8((uint8_t)bm, (uint16_t)m);

            int32_t cp_raw = (int32_t)ap_c * (int32_t)bp_c;
            int32_t cm_raw = (int32_t)am_c * (int32_t)bm_c;
            uint32_t cp = ozaki_barrett_mod_i32(cp_raw, (uint16_t)m, tbl.crt_table.barrett_recip[t]);
            uint32_t cm = ozaki_barrett_mod_i32(cm_raw, (uint16_t)m, tbl.crt_table.barrett_recip[t]);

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

/* ============================================================================
 * 2. 2M Reference Ring Isomorphism Bit-Exact vs MPFR & C11 CPU Fallback
 * ============================================================================ */

static void test_z2m_ref_exact_and_precision(void) {
    printf("[2] Testing ozaki_zgemm_ref (2M ring isomorphism) vs MPFR & ozaki_cpu_neon_zgemm...\n");

    const int orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
    const int trans[3]  = {OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_CONJ_TRANS};
    const ozaki_complex64_t alphas[5] = {
        {1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {2.0, -3.0}, {0.1, -0.3}
    };
    const ozaki_complex64_t betas[4] = {
        {0.0, 0.0}, {1.0, 0.0}, {-1.0, 0.0}, {0.5, -0.25}
    };
    const ozaki_complex64_t canary = {make_nan_canary(0xCAFE1), make_nan_canary(0xBEEF2)};

    uint64_t seed = 0x1122334455667788ULL;
    const int M = 7, N = 6, K = 11;
    const int pad_a = 3, pad_b = 2, pad_c = 4;

    /* 2a. Exact integer inputs -> 0-ULP BIT-EXACT match across all 9 trans x 2 orders x CRT/scale modes */
    for (int oi = 0; oi < 2; oi++) {
        int order = orders[oi];
        for (int tai = 0; tai < 3; tai++) {
            for (int tbi = 0; tbi < 3; tbi++) {
                int ta = trans[tai], tb = trans[tbi];
                int a_out = (order == OZAKI_ROW_MAJOR) ? ((ta == OZAKI_NO_TRANS) ? M : K)
                                                       : ((ta == OZAKI_NO_TRANS) ? K : M);
                int a_in  = (order == OZAKI_ROW_MAJOR) ? ((ta == OZAKI_NO_TRANS) ? K : M)
                                                       : ((ta == OZAKI_NO_TRANS) ? M : K);
                int b_out = (order == OZAKI_ROW_MAJOR) ? ((tb == OZAKI_NO_TRANS) ? K : N)
                                                       : ((tb == OZAKI_NO_TRANS) ? N : K);
                int b_in  = (order == OZAKI_ROW_MAJOR) ? ((tb == OZAKI_NO_TRANS) ? N : K)
                                                       : ((tb == OZAKI_NO_TRANS) ? K : N);
                int c_out = (order == OZAKI_ROW_MAJOR) ? M : N;
                int c_in  = (order == OZAKI_ROW_MAJOR) ? N : M;
                int lda = a_in + pad_a, ldb = b_in + pad_b, ldc = c_in + pad_c;

                ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)a_out * (size_t)lda, sizeof(*A));
                ozaki_complex64_t *B = (ozaki_complex64_t *)calloc((size_t)b_out * (size_t)ldb, sizeof(*B));
                ozaki_complex64_t *C_ref  = (ozaki_complex64_t *)calloc((size_t)c_out * (size_t)ldc, sizeof(*C_ref));
                ozaki_complex64_t *C_neon = (ozaki_complex64_t *)calloc((size_t)c_out * (size_t)ldc, sizeof(*C_neon));
                ozaki_complex64_t *C_mpfr = (ozaki_complex64_t *)calloc((size_t)c_out * (size_t)ldc, sizeof(*C_mpfr));

                fill_z_with_canary(A, a_out, a_in, lda, &seed, 1, canary);
                fill_z_with_canary(B, b_out, b_in, ldb, &seed, 1, canary);
                fill_z_with_canary(C_ref, c_out, c_in, ldc, &seed, 1, canary);

                ozaki_complex64_t alpha = alphas[(oi * 9 + tai * 3 + tbi) % 4]; /* exact integer/dyadic alpha */
                ozaki_complex64_t beta  = betas[(tai + tbi) % 4];
                if (beta.re == 0.0 && beta.im == 0.0) {
                    /* Poison active C0 with NaN when beta == (0,0) to verify write-only contract */
                    for (int o = 0; o < c_out; o++) {
                        for (int i = 0; i < c_in; i++) {
                            C_ref[(size_t)o * (size_t)ldc + (size_t)i] = canary;
                        }
                    }
                }
                memcpy(C_neon, C_ref, (size_t)c_out * (size_t)ldc * sizeof(*C_ref));
                memcpy(C_mpfr, C_ref, (size_t)c_out * (size_t)ldc * sizeof(*C_ref));

                int s_val = ((tai + tbi) % 2 == 0) ? 15 : 18;
                ozaki_scale_mode_t smode = ((oi + tai) % 2 == 0) ? OZAKI_SCALE_FAST : OZAKI_SCALE_ACCU;
                ozaki_crt_mode_t cmode = (tbi == 0) ? OZAKI_CRT_EXACT_INT
                                       : ((tbi == 1) ? OZAKI_CRT_LIMB16 : OZAKI_CRT_FIXED_MOD1_128);

                int rc_ref = ozaki_zgemm_ref(order, ta, tb, M, N, K,
                                             alpha, A, lda, B, ldb, beta, C_ref, ldc,
                                             s_val, smode, cmode, 3 /* k_block=3 exercises blocking! */);
                int rc_neon = ozaki_cpu_neon_zgemm(order, ta, tb, M, N, K,
                                                   alpha, A, lda, B, ldb, beta, C_neon, ldc);
                CHECK(rc_ref == 0 && rc_neon == 0,
                      "exact zgemm failed order=%d ta=%d tb=%d rc=(%d,%d)", order, ta, tb, rc_ref, rc_neon);

                verify_z_canary(C_ref, c_out, c_in, ldc, canary, "C_ref exact");
                verify_z_canary(C_neon, c_out, c_in, ldc, canary, "C_neon exact");

                int have_mpfr = ozaki_has_mpfr();
                if (have_mpfr) {
                    int rc_m = ozaki_zgemm_mpfr(order, ta, tb, M, N, K,
                                                alpha, A, lda, B, ldb, beta, C_mpfr, ldc, 512);
                    CHECK(rc_m == 0, "ozaki_zgemm_mpfr failed rc=%d", rc_m);
                    verify_z_canary(C_mpfr, c_out, c_in, ldc, canary, "C_mpfr exact");
                }

                for (int o = 0; o < c_out; o++) {
                    for (int i = 0; i < c_in; i++) {
                        size_t idx = (size_t)o * (size_t)ldc + (size_t)i;
                        CHECK(C_ref[idx].re == C_neon[idx].re && C_ref[idx].im == C_neon[idx].im,
                              "2M exact vs neon mismatch order=%d ta=%d tb=%d (%d,%d): (%.17g,%.17g) vs (%.17g,%.17g)",
                              order, ta, tb, o, i,
                              C_ref[idx].re, C_ref[idx].im, C_neon[idx].re, C_neon[idx].im);
                        if (have_mpfr) {
                            CHECK(C_ref[idx].re == C_mpfr[idx].re && C_ref[idx].im == C_mpfr[idx].im,
                                  "2M exact vs mpfr mismatch order=%d ta=%d tb=%d (%d,%d): (%.17g,%.17g) vs (%.17g,%.17g)",
                                  order, ta, tb, o, i,
                                  C_ref[idx].re, C_ref[idx].im, C_mpfr[idx].re, C_mpfr[idx].im);
                        }
                    }
                }

                free(A); free(B); free(C_ref); free(C_neon); free(C_mpfr);
            }
        }
    }

    /* 2b. Continuous uniform complex double inputs at s = 18 vs MPFR & C11 NEON */
    {
        const int M2 = 12, N2 = 10, K2 = 32;
        ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)M2 * (size_t)K2, sizeof(*A));
        ozaki_complex64_t *B = (ozaki_complex64_t *)calloc((size_t)K2 * (size_t)N2, sizeof(*B));
        ozaki_complex64_t *C0 = (ozaki_complex64_t *)calloc((size_t)M2 * (size_t)N2, sizeof(*C0));
        ozaki_complex64_t *C_ref = (ozaki_complex64_t *)calloc((size_t)M2 * (size_t)N2, sizeof(*C_ref));
        ozaki_complex64_t *C_mpfr = (ozaki_complex64_t *)calloc((size_t)M2 * (size_t)N2, sizeof(*C_mpfr));
        ozaki_complex64_t *C_neon = (ozaki_complex64_t *)calloc((size_t)M2 * (size_t)N2, sizeof(*C_neon));

        fill_z_with_canary(A, M2, K2, K2, &seed, 0, canary);
        fill_z_with_canary(B, K2, N2, N2, &seed, 0, canary);
        fill_z_with_canary(C0, M2, N2, N2, &seed, 0, canary);

        for (int ci = 0; ci < 2; ci++) {
            ozaki_complex64_t alpha = (ci == 0) ? alphas[0] : alphas[4]; /* (1,0) and (0.1,-0.3) */
            ozaki_complex64_t beta  = (ci == 0) ? betas[0]  : betas[3];  /* (0,0) and (0.5,-0.25) */
            memcpy(C_ref, C0, (size_t)M2 * (size_t)N2 * sizeof(*C0));
            memcpy(C_mpfr, C0, (size_t)M2 * (size_t)N2 * sizeof(*C0));
            memcpy(C_neon, C0, (size_t)M2 * (size_t)N2 * sizeof(*C0));

            int rc1 = ozaki_zgemm_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                      M2, N2, K2, alpha, A, K2, B, N2, beta, C_ref, N2,
                                      18, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 16);
            int rc2 = ozaki_cpu_neon_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                           M2, N2, K2, alpha, A, K2, B, N2, beta, C_neon, N2);
            CHECK(rc1 == 0 && rc2 == 0, "continuous zgemm failed rc=(%d,%d)", rc1, rc2);

            int have_mpfr = ozaki_has_mpfr();
            if (have_mpfr) {
                int rc3 = ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                           M2, N2, K2, alpha, A, K2, B, N2, beta, C_mpfr, N2, 512);
                CHECK(rc3 == 0, "mpfr continuous failed rc=%d", rc3);
            }

            double max_rel = 0.0;
            for (int i = 0; i < M2 * N2; i++) {
                ozaki_complex64_t truth = have_mpfr ? C_mpfr[i] : C_neon[i];
                double dr = fabs(C_ref[i].re - truth.re);
                double di = fabs(C_ref[i].im - truth.im);
                double err = hypot(dr, di);
                double denom = hypot(truth.re, truth.im) + 1.0;
                double rel = err / denom;
                if (rel > max_rel) max_rel = rel;
            }
            CHECK(max_rel < 1e-14, "s=18 continuous case %d max_rel=%.3e >= 1e-14", ci, max_rel);
        }

        /* 2c. Pre-write non-finite contract: C must remain bit-for-bit untouched */
        ozaki_complex64_t *C_guard = (ozaki_complex64_t *)calloc((size_t)M2 * (size_t)N2, sizeof(*C_guard));
        memcpy(C_guard, C0, (size_t)M2 * (size_t)N2 * sizeof(*C0));
        A[3].im = NAN;
        int rc_nf = ozaki_zgemm_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                    M2, N2, K2, alphas[0], A, K2, B, N2, betas[0], C_guard, N2,
                                    18, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 16);
        CHECK(rc_nf == -1, "non-finite A must return -1, got %d", rc_nf);
        CHECK(memcmp(C_guard, C0, (size_t)M2 * (size_t)N2 * sizeof(*C0)) == 0,
              "non-finite A modified C!");

        A[3].im = 0.25;
        C_guard[5].re = INFINITY;
        memcpy(C0, C_guard, (size_t)M2 * (size_t)N2 * sizeof(*C0));
        int rc_nfc = ozaki_zgemm_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     M2, N2, K2, alphas[0], A, K2, B, N2, betas[1], C_guard, N2,
                                     18, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 16);
        CHECK(rc_nfc == -1, "non-finite C0 with beta!=0 must return -1, got %d", rc_nfc);
        CHECK(memcmp(C_guard, C0, (size_t)M2 * (size_t)N2 * sizeof(*C0)) == 0,
              "non-finite C0 with beta!=0 modified C!");

        /* 2d. [P3-2] ozaki_zgemm_ref signed-zero parity when K==0 or alpha==0:
         * beta=(-1,0), C=(+0,+0) MUST yield (-0,-0), not (+0,+0). */
        ozaki_complex64_t neg_one = {-1.0, 0.0};
        ozaki_complex64_t z_zero  = {0.0, 0.0};
        ozaki_complex64_t c_sz[2] = {{0.0, 0.0}, {0.0, 0.0}};
        CHECK(ozaki_zgemm_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                              1, 2, 0, alphas[0], NULL, 1, NULL, 1, neg_one, c_sz, 2,
                              18, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 16) == 0,
              "ozaki_zgemm_ref K=0 beta=(-1,0) failed");
        for (int idx = 0; idx < 2; idx++) {
            CHECK(c_sz[idx].re == 0.0 && signbit(c_sz[idx].re) &&
                  c_sz[idx].im == 0.0 && signbit(c_sz[idx].im),
                  "ozaki_zgemm_ref K=0 signed zero mismatch at %d: (%g,%g) bits=(0x%llx,0x%llx)",
                  idx, c_sz[idx].re, c_sz[idx].im,
                  (unsigned long long)f64_bits(c_sz[idx].re),
                  (unsigned long long)f64_bits(c_sz[idx].im));
        }
        c_sz[0] = (ozaki_complex64_t){0.0, 0.0};
        c_sz[1] = (ozaki_complex64_t){0.0, 0.0};
        CHECK(ozaki_zgemm_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                              1, 2, 4, z_zero, NULL, 1, NULL, 1, neg_one, c_sz, 2,
                              18, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 16) == 0,
              "ozaki_zgemm_ref alpha=0 beta=(-1,0) failed");
        for (int idx = 0; idx < 2; idx++) {
            CHECK(c_sz[idx].re == 0.0 && signbit(c_sz[idx].re) &&
                  c_sz[idx].im == 0.0 && signbit(c_sz[idx].im),
                  "ozaki_zgemm_ref alpha=0 signed zero mismatch at %d", idx);
        }

        free(A); free(B); free(C0); free(C_ref); free(C_mpfr); free(C_neon); free(C_guard);
    }
}

/* ============================================================================
 * 3. CPU Backends: NEON/C11 vs Accelerate vs OpenBLAS (All 9 Trans x 2 Orders)
 * ============================================================================ */

static void compare_z_matrices(
    const ozaki_complex64_t *got, const ozaki_complex64_t *ref,
    int outer, int inner, int ld, double tol, const char *label)
{
    double max_rel = 0.0;
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            size_t idx = (size_t)o * (size_t)ld + (size_t)i;
            double dr = fabs(got[idx].re - ref[idx].re);
            double di = fabs(got[idx].im - ref[idx].im);
            double err = hypot(dr, di);
            double scale = hypot(ref[idx].re, ref[idx].im) + 1.0;
            double rel = err / scale;
            if (rel > max_rel) max_rel = rel;
        }
    }
    CHECK(max_rel <= tol, "%s: max_rel=%.3e > tol=%.3e", label, max_rel, tol);
}

static void test_cpu_zgemm_backends(void) {
    int has_accel = ozaki_cpu_accelerate_available();
    int has_ob    = ozaki_cpu_openblas_available();
    printf("[3] Testing CPU ZGEMM backends (neon=1, accelerate=%d, openblas=%d)...\n",
           has_accel, has_ob);

    const int orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
    const int trans[3]  = {OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_CONJ_TRANS};
    const ozaki_complex64_t canary = {make_nan_canary(0xA11CE), make_nan_canary(0xB0B02)};
    uint64_t seed = 0xDEADBEEFCAFE1234ULL;

    const int M = 19, N = 17, K = 23;
    const int pad_a = 5, pad_b = 3, pad_c = 7;

    const ozaki_complex64_t alpha_cases[4] = {
        {1.0, 0.0}, {0.3, -0.7}, {0.0, 0.0}, {0.0, -1.5}
    };
    const ozaki_complex64_t beta_cases[4] = {
        {0.0, 0.0}, {1.0, 0.0}, {-1.0, 0.0}, {-0.4, 0.8}
    };

    for (int oi = 0; oi < 2; oi++) {
        int order = orders[oi];
        for (int tai = 0; tai < 3; tai++) {
            for (int tbi = 0; tbi < 3; tbi++) {
                int ta = trans[tai], tb = trans[tbi];
                int a_out = (order == OZAKI_ROW_MAJOR) ? ((ta == OZAKI_NO_TRANS) ? M : K)
                                                       : ((ta == OZAKI_NO_TRANS) ? K : M);
                int a_in  = (order == OZAKI_ROW_MAJOR) ? ((ta == OZAKI_NO_TRANS) ? K : M)
                                                       : ((ta == OZAKI_NO_TRANS) ? M : K);
                int b_out = (order == OZAKI_ROW_MAJOR) ? ((tb == OZAKI_NO_TRANS) ? K : N)
                                                       : ((tb == OZAKI_NO_TRANS) ? N : K);
                int b_in  = (order == OZAKI_ROW_MAJOR) ? ((tb == OZAKI_NO_TRANS) ? N : K)
                                                       : ((tb == OZAKI_NO_TRANS) ? K : N);
                int c_out = (order == OZAKI_ROW_MAJOR) ? M : N;
                int c_in  = (order == OZAKI_ROW_MAJOR) ? N : M;
                int lda = a_in + pad_a, ldb = b_in + pad_b, ldc = c_in + pad_c;

                ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)a_out * (size_t)lda, sizeof(*A));
                ozaki_complex64_t *B = (ozaki_complex64_t *)calloc((size_t)b_out * (size_t)ldb, sizeof(*B));
                ozaki_complex64_t *C0 = (ozaki_complex64_t *)calloc((size_t)c_out * (size_t)ldc, sizeof(*C0));
                ozaki_complex64_t *C_neon = (ozaki_complex64_t *)calloc((size_t)c_out * (size_t)ldc, sizeof(*C_neon));
                ozaki_complex64_t *C_acc  = (ozaki_complex64_t *)calloc((size_t)c_out * (size_t)ldc, sizeof(*C_acc));
                ozaki_complex64_t *C_ob   = (ozaki_complex64_t *)calloc((size_t)c_out * (size_t)ldc, sizeof(*C_ob));

                fill_z_with_canary(A, a_out, a_in, lda, &seed, 0, canary);
                fill_z_with_canary(B, b_out, b_in, ldb, &seed, 0, canary);
                fill_z_with_canary(C0, c_out, c_in, ldc, &seed, 0, canary);

                for (int ci = 0; ci < 4; ci++) {
                    ozaki_complex64_t alpha = alpha_cases[ci];
                    ozaki_complex64_t beta  = beta_cases[(ci + tai + tbi) % 4];
                    if (beta.re == 0.0 && beta.im == 0.0) {
                        for (int o = 0; o < c_out; o++) {
                            for (int i = 0; i < c_in; i++) {
                                C0[(size_t)o * (size_t)ldc + (size_t)i] = canary;
                            }
                        }
                    } else {
                        fill_z_with_canary(C0, c_out, c_in, ldc, &seed, 0, canary);
                    }

                    size_t cbytes = (size_t)c_out * (size_t)ldc * sizeof(*C0);
                    memcpy(C_neon, C0, cbytes);
                    memcpy(C_acc,  C0, cbytes);
                    memcpy(C_ob,   C0, cbytes);

                    int rc_n = ozaki_cpu_neon_zgemm(order, ta, tb, M, N, K,
                                                    alpha, A, lda, B, ldb, beta, C_neon, ldc);
                    CHECK(rc_n == 0, "neon zgemm failed rc=%d", rc_n);
                    verify_z_canary(C_neon, c_out, c_in, ldc, canary, "neon");

                    if (has_accel) {
                        int rc_a = ozaki_cpu_accelerate_zgemm(order, ta, tb, M, N, K,
                                                              alpha, A, lda, B, ldb, beta, C_acc, ldc);
                        CHECK(rc_a == 0, "accelerate zgemm failed rc=%d", rc_a);
                        verify_z_canary(C_acc, c_out, c_in, ldc, canary, "accel");
                        compare_z_matrices(C_acc, C_neon, c_out, c_in, ldc, 1e-13, "accel vs neon");
                    }
                    if (has_ob) {
                        int rc_o = ozaki_cpu_openblas_zgemm(order, ta, tb, M, N, K,
                                                            alpha, A, lda, B, ldb, beta, C_ob, ldc);
                        CHECK(rc_o == 0, "openblas zgemm failed rc=%d", rc_o);
                        verify_z_canary(C_ob, c_out, c_in, ldc, canary, "openblas");
                        compare_z_matrices(C_ob, C_neon, c_out, c_in, ldc, 1e-13, "openblas vs neon");
                    }
                }

                free(A); free(B); free(C0); free(C_neon); free(C_acc); free(C_ob);
            }
        }
    }

    /* Non-finite alpha tests (mixed-sign dot products -> must yield +Inf, NOT NaN!) */
    {
        const int Mnf = 8, Nnf = 8, Knf = 16;
        ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)Mnf * (size_t)Knf, sizeof(*A));
        ozaki_complex64_t *B = (ozaki_complex64_t *)calloc((size_t)Knf * (size_t)Nnf, sizeof(*B));
        ozaki_complex64_t *C_n = (ozaki_complex64_t *)calloc((size_t)Mnf * (size_t)Nnf, sizeof(*C_n));
        ozaki_complex64_t *C_a = (ozaki_complex64_t *)calloc((size_t)Mnf * (size_t)Nnf, sizeof(*C_a));
        ozaki_complex64_t *C_o = (ozaki_complex64_t *)calloc((size_t)Mnf * (size_t)Nnf, sizeof(*C_o));

        /* Construct mixed-sign A and B whose product is strictly (+2.0, +3.0) per entry. */
        for (int i = 0; i < Mnf; i++) {
            for (int k = 0; k < Knf; k++) {
                double sgn = (k % 2 == 0) ? 1.0 : -1.0;
                A[(size_t)i * Knf + k].re = (k == 0) ? 2.0 : sgn;
                A[(size_t)i * Knf + k].im = (k == 0) ? 3.0 : -sgn;
            }
        }
        for (int k = 0; k < Knf; k++) {
            for (int j = 0; j < Nnf; j++) {
                B[(size_t)k * Nnf + j].re = (k == 0) ? 1.0 : ((k % 2 == 0) ? 0.5 : 0.5);
                B[(size_t)k * Nnf + j].im = 0.0;
            }
        }

        /* Case 1: alpha = (+Inf, 0.0), beta = (0, 0) => (+Inf, +Inf) */
        ozaki_complex64_t alpha_inf = {INFINITY, 0.0};
        ozaki_complex64_t beta_zero = {0.0, 0.0};
        CHECK(ozaki_cpu_neon_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   Mnf, Nnf, Knf, alpha_inf, A, Knf, B, Nnf, beta_zero, C_n, Nnf) == 0,
              "neon inf alpha failed");
        for (int idx = 0; idx < Mnf * Nnf; idx++) {
            CHECK(isinf(C_n[idx].re) && C_n[idx].re > 0.0 &&
                  isinf(C_n[idx].im) && C_n[idx].im > 0.0,
                  "neon inf alpha expected (+Inf,+Inf), got (%g,%g)", C_n[idx].re, C_n[idx].im);
        }
        if (has_accel) {
            CHECK(ozaki_cpu_accelerate_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             Mnf, Nnf, Knf, alpha_inf, A, Knf, B, Nnf, beta_zero, C_a, Nnf) == 0,
                  "accel inf alpha failed");
            for (int idx = 0; idx < Mnf * Nnf; idx++) {
                CHECK(isinf(C_a[idx].re) && C_a[idx].re > 0.0 &&
                      isinf(C_a[idx].im) && C_a[idx].im > 0.0,
                      "accel inf alpha expected (+Inf,+Inf), got (%g,%g)", C_a[idx].re, C_a[idx].im);
            }
        }
        if (has_ob) {
            CHECK(ozaki_cpu_openblas_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                           Mnf, Nnf, Knf, alpha_inf, A, Knf, B, Nnf, beta_zero, C_o, Nnf) == 0,
                  "openblas inf alpha failed");
            for (int idx = 0; idx < Mnf * Nnf; idx++) {
                CHECK(isinf(C_o[idx].re) && C_o[idx].re > 0.0 &&
                      isinf(C_o[idx].im) && C_o[idx].im > 0.0,
                      "openblas inf alpha expected (+Inf,+Inf), got (%g,%g)", C_o[idx].re, C_o[idx].im);
            }
        }

        /* Case 2: alpha = (NaN, NaN), beta = (0, 0) => (NaN, NaN) */
        ozaki_complex64_t alpha_nan = {NAN, NAN};
        CHECK(ozaki_cpu_neon_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   Mnf, Nnf, Knf, alpha_nan, A, Knf, B, Nnf, beta_zero, C_n, Nnf) == 0,
              "neon nan alpha failed");
        CHECK(isnan(C_n[0].re) && isnan(C_n[0].im), "neon nan alpha expected NaN");
        if (has_accel) {
            CHECK(ozaki_cpu_accelerate_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             Mnf, Nnf, Knf, alpha_nan, A, Knf, B, Nnf, beta_zero, C_a, Nnf) == 0,
                  "accel nan alpha failed");
            CHECK(isnan(C_a[0].re) && isnan(C_a[0].im), "accel nan alpha expected NaN");
        }
        if (has_ob) {
            CHECK(ozaki_cpu_openblas_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                           Mnf, Nnf, Knf, alpha_nan, A, Knf, B, Nnf, beta_zero, C_o, Nnf) == 0,
                  "openblas nan alpha failed");
            CHECK(isnan(C_o[0].re) && isnan(C_o[0].im), "openblas nan alpha expected NaN");
        }

        /* Invalid argument & zero-dim checks */
        ozaki_complex64_t one = {1.0, 0.0};
        CHECK(ozaki_cpu_neon_zgemm(999, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 2, 2, 2,
                                   one, A, 2, B, 2, beta_zero, C_n, 2) == -1, "bad order must fail");
        CHECK(ozaki_cpu_neon_zgemm(OZAKI_ROW_MAJOR, 114, OZAKI_NO_TRANS, 2, 2, 2,
                                   one, A, 2, B, 2, beta_zero, C_n, 2) == -1, "bad trans must fail");
        CHECK(ozaki_cpu_neon_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 0, 2, 2,
                                   one, NULL, 1, NULL, 1, beta_zero, NULL, 1) == 0, "M=0 must succeed");
        if (has_accel) {
            CHECK(ozaki_cpu_accelerate_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 0, 2, 2,
                                             one, NULL, 1, NULL, 1, beta_zero, NULL, 1) == 0,
                  "accel M=0 must succeed");
        }

        free(A); free(B); free(C_n); free(C_a); free(C_o);
    }

    /* [P2-1] Pure-real/pure-imag alpha & beta scaling must NOT turn (+-Inf, 0) into (+-Inf, NaN). */
    {
        ozaki_complex64_t one      = {1.0, 0.0};
        ozaki_complex64_t neg_one  = {-1.0, 0.0};
        ozaki_complex64_t imag_one = {0.0, 1.0};
        ozaki_complex64_t zero     = {0.0, 0.0};
        ozaki_complex64_t big_re   = {1e200, 0.0};

        typedef int (*zgemm_cpu_fn)(
            int, int, int, int, int, int,
            ozaki_complex64_t, const ozaki_complex64_t *, int,
            const ozaki_complex64_t *, int,
            ozaki_complex64_t, ozaki_complex64_t *, int);

        struct {
            const char *name;
            int enabled;
            zgemm_cpu_fn fn;
        } backends[3] = {
            {"CPU_NEON",   1,         ozaki_cpu_neon_zgemm},
            {"ACCELERATE", has_accel, ozaki_cpu_accelerate_zgemm},
            {"OPENBLAS",   has_ob,    ozaki_cpu_openblas_zgemm},
        };

        for (int bi = 0; bi < 3; bi++) {
            if (!backends[bi].enabled) continue;
            zgemm_cpu_fn fn = backends[bi].fn;
            const char *bname = backends[bi].name;

            /* Case A: (1e200 + 0i)^2 with alpha=(1,0), beta=(0,0) -> (+Inf, 0), NO NaN! */
            ozaki_complex64_t c = {0.0, 0.0};
            CHECK(fn(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                     1, 1, 1, one, &big_re, 1, &big_re, 1, zero, &c, 1) == 0,
                  "P2-1 %s (1e200+0i)^2 failed", bname);
            CHECK(isinf(c.re) && c.re > 0.0 && !isnan(c.im) && c.im == 0.0,
                  "P2-1 %s (1e200+0i)^2 expected (+Inf,0), got (%g,%g)", bname, c.re, c.im);

            /* Case B: (1e200 + 0i)^2 with alpha=(-1,0), beta=(0,0) -> (-Inf, 0), NO NaN! */
            c = (ozaki_complex64_t){0.0, 0.0};
            CHECK(fn(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                     1, 1, 1, neg_one, &big_re, 1, &big_re, 1, zero, &c, 1) == 0,
                  "P2-1 %s -(1e200+0i)^2 failed", bname);
            CHECK(isinf(c.re) && c.re < 0.0 && !isnan(c.im) && c.im == 0.0,
                  "P2-1 %s -(1e200+0i)^2 expected (-Inf,0), got (%g,%g)", bname, c.re, c.im);

            /* Case C: (1e200 + 0i)^2 with alpha=(0,1), beta=(0,0) -> (0, +Inf), NO NaN! */
            c = (ozaki_complex64_t){0.0, 0.0};
            CHECK(fn(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                     1, 1, 1, imag_one, &big_re, 1, &big_re, 1, zero, &c, 1) == 0,
                  "P2-1 %s i*(1e200+0i)^2 failed", bname);
            CHECK(!isnan(c.re) && c.re == 0.0 && isinf(c.im) && c.im > 0.0,
                  "P2-1 %s i*(1e200+0i)^2 expected (0,+Inf), got (%g,%g)", bname, c.re, c.im);

            /* Case D: K=0, beta=(-1,0), C=(+Inf, 0) -> (-Inf, 0), NO NaN! */
            c = (ozaki_complex64_t){INFINITY, 0.0};
            CHECK(fn(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                     1, 1, 0, one, NULL, 1, NULL, 1, neg_one, &c, 1) == 0,
                  "P2-1 %s K=0 beta=(-1,0) failed", bname);
            CHECK(isinf(c.re) && c.re < 0.0 && !isnan(c.im) && c.im == 0.0,
                  "P2-1 %s K=0 beta=(-1,0) expected (-Inf,0), got (%g,%g)", bname, c.re, c.im);

            /* Case E: K=0, beta=(2,0), C=(+Inf, 0) -> (+Inf, 0), NO NaN! */
            c = (ozaki_complex64_t){INFINITY, 0.0};
            ozaki_complex64_t two = {2.0, 0.0};
            CHECK(fn(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                     1, 1, 0, one, NULL, 1, NULL, 1, two, &c, 1) == 0,
                  "P2-1 %s K=0 beta=(2,0) failed", bname);
            CHECK(isinf(c.re) && c.re > 0.0 && !isnan(c.im) && c.im == 0.0,
                  "P2-1 %s K=0 beta=(2,0) expected (+Inf,0), got (%g,%g)", bname, c.re, c.im);

            /* Case F: K=0, beta=(0,1), C=(+Inf, 0) -> (0, +Inf), NO NaN! */
            c = (ozaki_complex64_t){INFINITY, 0.0};
            CHECK(fn(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                     1, 1, 0, one, NULL, 1, NULL, 1, imag_one, &c, 1) == 0,
                  "P2-1 %s K=0 beta=(0,1) failed", bname);
            CHECK(!isnan(c.re) && c.re == 0.0 && isinf(c.im) && c.im > 0.0,
                  "P2-1 %s K=0 beta=(0,1) expected (0,+Inf), got (%g,%g)", bname, c.re, c.im);

            /* Case G: alpha=(0,0), beta=(-1,0), C=(+Inf, 0) -> (-Inf, 0), NO NaN! */
            c = (ozaki_complex64_t){INFINITY, 0.0};
            CHECK(fn(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                     1, 1, 1, zero, NULL, 1, NULL, 1, neg_one, &c, 1) == 0,
                  "P2-1 %s alpha=0 beta=(-1,0) failed", bname);
            CHECK(isinf(c.re) && c.re < 0.0 && !isnan(c.im) && c.im == 0.0,
                  "P2-1 %s alpha=0 beta=(-1,0) expected (-Inf,0), got (%g,%g)", bname, c.re, c.im);
        }
    }
}

static void test_z2m_complex_alpha_single_rounding(void) {
    printf("[2c] Testing 2M wide complex alpha single rounding...\n");
    static const struct {
        const char *name;
        ozaki_complex64_t a, b, alpha, expected;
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
    const ozaki_complex64_t beta = {0, -0.0};
    const ozaki_complex64_t initial = {NAN, NAN};
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        const ozaki_complex64_t expected = cases[i].expected;
        if (ozaki_has_mpfr()) {
            ozaki_complex64_t ref = initial;
            /* Exact addition for the two terms separated by about 2000 bits. */
            int rc = ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                      1, 1, 1, cases[i].alpha, &cases[i].a, 1, &cases[i].b, 1,
                                      beta, &ref, 1, 4096);
            CHECK(rc == 0 && f64_bits(ref.re) == f64_bits(expected.re) &&
                  f64_bits(ref.im) == f64_bits(expected.im),
                  "%s MPFR rc=%d got (%a, %a), expected (%a, %a)",
                  cases[i].name, rc, ref.re, ref.im, expected.re, expected.im);
        }
        for (int s = 18; s <= 22; s += 4) {
            ozaki_complex64_t out = initial;
            int rc = ozaki_zgemm_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     1, 1, 1, cases[i].alpha, &cases[i].a, 1, &cases[i].b, 1,
                                     beta, &out, 1, s, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 1024);
            CHECK(rc == 0 && f64_bits(out.re) == f64_bits(expected.re) &&
                  f64_bits(out.im) == f64_bits(expected.im),
                  "%s s=%d C11 2M rc=%d got (%a, %a), expected (%a, %a)",
                  cases[i].name, s, rc, out.re, out.im, expected.re, expected.im);
        }
    }
}

static void test_zgemm_audit_regression_v1_regressions(void) {
    printf("[audit-regression-v1] ZGEMM MPFR extreme cancellation, Inf non-poisoning, aliasing, ref validation...\n");
    if (ozaki_has_mpfr()) {
        /* P2-3: extreme cancellation across alpha*AB + beta*C0 at default & 512 bits. */
        const ozaki_complex64_t A = {1.0, 0.0};
        const ozaki_complex64_t B = {1.0, 0.0};
        const ozaki_complex64_t alpha = {ldexp(1.0, 500), 0.0};
        const ozaki_complex64_t beta  = {ldexp(1.0, 500), 1.0};
        const ozaki_complex64_t C_init = {-1.0, -ldexp(1.0, -500)};
        const int precs[2] = {0, 512};
        for (int pi = 0; pi < 2; ++pi) {
            ozaki_complex64_t C = C_init;
            int rc = ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                      1, 1, 1, alpha, &A, 1, &B, 1, beta, &C, 1, precs[pi]);
            CHECK(rc == 0 && C.re == ldexp(1.0, -500) && C.im == -2.0,
                  "P2-3 MPFR prec=%d rc=%d got (%a, %a)", precs[pi], rc, C.re, C.im);
        }

        /* Pure-real beta=(1,0) must not poison (+Inf, 0) into (+Inf, NaN). */
        {
            ozaki_complex64_t C1 = {INFINITY, 0.0};
            int rc1 = ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                       1, 1, 1, (ozaki_complex64_t){0.0, 0.0}, &A, 1, &B, 1,
                                       (ozaki_complex64_t){1.0, 0.0}, &C1, 1, 512);
            CHECK(rc1 == 0 && isinf(C1.re) && C1.re > 0.0 && C1.im == 0.0,
                  "MPFR !need_ab beta=(1,0) Inf non-poisoning got (%g, %g)", C1.re, C1.im);

            ozaki_complex64_t C2 = {INFINITY, 0.0};
            int rc2 = ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                       1, 1, 1, (ozaki_complex64_t){1.0, 0.0}, &A, 1, &B, 1,
                                       (ozaki_complex64_t){1.0, 0.0}, &C2, 1, 512);
            CHECK(rc2 == 0 && isinf(C2.re) && C2.re > 0.0 && C2.im == 0.0,
                  "MPFR general beta=(1,0) Inf non-poisoning got (%g, %g)", C2.re, C2.im);
        }

        /* prec_bits in 1..52 and < 0 rejected; C==A overlap rejected without mutation. */
        {
            ozaki_complex64_t M2[4] = {{1.25, 1.75}, {2.0, 0.5}, {0.5, -1.0}, {3.0, 1.0}};
            ozaki_complex64_t snap[4];
            memcpy(snap, M2, sizeof(snap));
            CHECK(ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   2, 2, 2, (ozaki_complex64_t){1.0, 0.0}, M2, 2, M2, 2,
                                   (ozaki_complex64_t){0.0, 0.0}, M2, 2, 512) == -1,
                  "MPFR C==A overlap rejected");
            CHECK(memcmp(M2, snap, sizeof(snap)) == 0, "MPFR C==A overlap left C untouched");
            CHECK(ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   1, 1, 1, (ozaki_complex64_t){0.0, 0.0}, &A, 1, &B, 1,
                                   (ozaki_complex64_t){1.0, 0.0}, M2, 1, 1) == -1,
                  "MPFR prec_bits=1 rejected");
            CHECK(ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   1, 1, 1, (ozaki_complex64_t){0.0, 0.0}, &A, 1, &B, 1,
                                   (ozaki_complex64_t){1.0, 0.0}, M2, 1, -1) == -1,
                  "MPFR prec_bits=-1 rejected");
        }

        /* Round-2 [P2]: dynamic precision must account for A @ B cancellation even when
         * alpha has no finite nonzero component (e.g. alpha=(+Inf,0) or (0,+Inf)), and
         * still take the union with alpha*(A@B) + beta*C when alpha is finite nonzero. */
        {
            const double hi = ldexp(1.0, 1000);
            const double lo = ldexp(1.0, -1000);
            const ozaki_complex64_t A_real[3] = {{hi, 0.0}, {lo, 0.0}, {-hi, 0.0}};
            const ozaki_complex64_t A_cplx[3] = {{hi, hi}, {lo, lo}, {-hi, -hi}};
            const ozaki_complex64_t B_ones[3] = {{1.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}};
            const ozaki_complex64_t beta_z    = {0.0, 0.0};
            const int precs[2] = {0, 512};

            for (int pi = 0; pi < 2; ++pi) {
                /* alpha = (+Inf, 0) on real-cancellation A -> A@B = (2^-1000, 0),
                 * so C.re MUST be +Inf (NOT NaN as when 2^-1000 was lost at 512-bit prec!). */
                ozaki_complex64_t C_r = {0.0, 0.0};
                int rc_r = ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                            1, 1, 3, (ozaki_complex64_t){INFINITY, 0.0},
                                            A_real, 3, B_ones, 1, beta_z, &C_r, 1, precs[pi]);
                CHECK(rc_r == 0 && isinf(C_r.re) && C_r.re > 0.0,
                      "MPFR alpha=(+Inf,0) A@B cancellation prec=%d rc=%d got (%g, %g)",
                      precs[pi], rc_r, C_r.re, C_r.im);

                /* alpha = (+Inf, 0) on complex-cancellation A -> A@B = (2^-1000, 2^-1000) -> (+Inf, +Inf). */
                ozaki_complex64_t C_c = {0.0, 0.0};
                int rc_c = ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                            1, 1, 3, (ozaki_complex64_t){INFINITY, 0.0},
                                            A_cplx, 3, B_ones, 1, beta_z, &C_c, 1, precs[pi]);
                CHECK(rc_c == 0 && isinf(C_c.re) && C_c.re > 0.0 &&
                      isinf(C_c.im) && C_c.im > 0.0,
                      "MPFR alpha=(+Inf,0) complex cancellation prec=%d rc=%d got (%g, %g)",
                      precs[pi], rc_c, C_c.re, C_c.im);

                /* alpha = (0, +Inf) on real-cancellation A -> C.im MUST be +Inf (NOT NaN). */
                ozaki_complex64_t C_i = {0.0, 0.0};
                int rc_i = ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                            1, 1, 3, (ozaki_complex64_t){0.0, INFINITY},
                                            A_real, 3, B_ones, 1, beta_z, &C_i, 1, precs[pi]);
                CHECK(rc_i == 0 && isinf(C_i.im) && C_i.im > 0.0,
                      "MPFR alpha=(0,+Inf) A@B cancellation prec=%d rc=%d got (%g, %g)",
                      precs[pi], rc_i, C_i.re, C_i.im);

                /* Finite nonzero union: alpha=(2^500,0)*(2^-1000) + beta=(2^500,0)*(-2^-1000 + 2^-1050) = 2^-550 */
                ozaki_complex64_t C_u = {-lo + ldexp(1.0, -1050), 0.0};
                int rc_u = ozaki_zgemm_mpfr(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                            1, 1, 3, (ozaki_complex64_t){ldexp(1.0, 500), 0.0},
                                            A_real, 3, B_ones, 1,
                                            (ozaki_complex64_t){ldexp(1.0, 500), 0.0},
                                            &C_u, 1, precs[pi]);
                CHECK(rc_u == 0 && C_u.re == ldexp(1.0, -550) && C_u.im == 0.0,
                      "MPFR finite alpha+beta union prec=%d rc=%d got (%a, %a)",
                      precs[pi], rc_u, C_u.re, C_u.im);
            }
        }
    }

    /* ozaki_zgemm_ref rejects OZAKI_CRT_DF32 (4), negative k_block_size, and C==A overlap. */
    {
        ozaki_complex64_t A[4] = {{1, 0}, {0, 1}, {2, -1}, {1, 2}};
        ozaki_complex64_t B[4] = {{1, 1}, {2, 0}, {0, -1}, {1, 0}};
        ozaki_complex64_t C[4] = {{0, 0}};
        CHECK(ozaki_zgemm_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                              2, 2, 2, (ozaki_complex64_t){1, 0}, A, 2, B, 2,
                              (ozaki_complex64_t){0, 0}, C, 2, 18,
                              OZAKI_SCALE_FAST, OZAKI_CRT_DF32, 0) == -1,
              "zgemm_ref rejects OZAKI_CRT_DF32");
        CHECK(ozaki_zgemm_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                              2, 2, 2, (ozaki_complex64_t){1, 0}, A, 2, B, 2,
                              (ozaki_complex64_t){0, 0}, C, 2, 18,
                              OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, -1) == -1,
              "zgemm_ref rejects k_block_size < 0");
        CHECK(ozaki_zgemm_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                              2, 2, 2, (ozaki_complex64_t){1, 0}, A, 2, B, 2,
                              (ozaki_complex64_t){0, 0}, A, 2, 18,
                              OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 0) == -1,
              "zgemm_ref rejects C==A overlap");
    }
}

int main(void) {
    test_z2m_moduli_and_abi();
    test_z2m_ref_exact_and_precision();
    test_z2m_complex_alpha_single_rounding();
    test_cpu_zgemm_backends();
    test_zgemm_audit_regression_v1_regressions();

    printf("=== test_ozaki_zgemm_core: %d checks, %d failures ===\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
