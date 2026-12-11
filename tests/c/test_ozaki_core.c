#pragma STDC FP_CONTRACT OFF
#include "ozaki.h"
#include "../../csrc/ozaki_scaling.h"
#include "../../csrc/ozaki_accu_layout.h"

#ifdef OZAKI_HAVE_MPFR
#include <gmp.h>
#include <mpfr.h>
#endif

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

static inline void dd_two_sum(double a, double b, double *s, double *e) {
    double sum = a + b;
    double v = sum - a;
    *s = sum;
    *e = (a - (sum - v)) + (b - v);
}

static inline void dd_two_prod(double a, double b, double *p, double *e) {
    double prod = a * b;
    *p = prod;
    *e = fma(a, b, -prod);
}

static void ref_dgemm_dd(int M, int N, int K, const double *A, const double *B, double *C) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            double hi = 0.0, lo = 0.0;
            for (int k = 0; k < K; k++) {
                double p_hi, p_lo, s1, e1, s2, e2;
                dd_two_prod(A[(size_t)i * K + k], B[(size_t)k * N + j], &p_hi, &p_lo);
                dd_two_sum(hi, p_hi, &s1, &e1);
                dd_two_sum(lo, p_lo + e1, &s2, &e2);
                dd_two_sum(s1, s2, &hi, &lo);
                lo += e2;
            }
            C[(size_t)i * N + j] = hi + lo;
        }
    }
}

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            g_failures++;                                                            \
        }                                                                            \
    } while (0)

static void test_moduli_and_barrett(void) {
    printf("[Test 1] Moduli table coprimality, inverses & Barrett reduction (s=2..24)...\n");
    for (int s = 2; s <= OZAKI_MAX_MODULI; s++) {
        ozaki_moduli_table_t tbl;
        CHECK(ozaki_init_moduli_table(s, &tbl) == 0, "init table failed for s=%d", s);
        CHECK(ozaki_check_pairwise_coprime(s, tbl.m) == 1, "not pairwise coprime for s=%d", s);

        /* Verify M_i * y_i mod m_j == (i == j ? 1 : 0) */
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < s; j++) {
                uint32_t rem = 0U;
                for (int l = tbl.Mi_yi_nlimbs[i] - 1; l >= 0; l--) {
                    rem = ((rem << 16) | (uint32_t)tbl.Mi_yi_limbs[i][l]) % (uint32_t)tbl.m[j];
                }
                uint32_t expected = (i == j) ? 1U : 0U;
                CHECK(rem == expected, "CRT basis mismatch s=%d i=%d j=%d got=%u exp=%u",
                      s, i, j, rem, expected);
            }
        }
    }

    ozaki_moduli_table_t tbl24;
    CHECK(ozaki_init_moduli_table(24, &tbl24) == 0, "init s=24 failed");
    for (int t = 0; t < 24; t++) {
        uint16_t m = tbl24.m[t];
        uint64_t recip = tbl24.barrett_recip[t];
        int32_t edges[] = {
            0, 1, -1, 2, -2,
            (int32_t)m - 1, (int32_t)m, (int32_t)m + 1,
            -(int32_t)m + 1, -(int32_t)m, -(int32_t)m - 1,
            65535, -65535, 1000000000, -1000000000,
            INT32_MAX, INT32_MIN
        };
        size_t n_edges = sizeof(edges) / sizeof(edges[0]);
        for (size_t e = 0; e < n_edges; e++) {
            int32_t x = edges[e];
            uint8_t got = ozaki_barrett_mod_i32(x, m, recip);
            int64_t exact = (int64_t)x % (int64_t)m;
            if (exact < 0) exact += (int64_t)m;
            CHECK(got == (uint8_t)exact, "Barrett mismatch x=%d m=%u got=%u exp=%lld",
                  x, m, got, (long long)exact);
        }
    }
}

static void test_hand_calculated_example(void) {
    printf("[Test 2] Hand-calculated example: A=[1.5,-0.5], B=[2.25,0.75]^T, mod={5,7,11}...\n");
    const uint16_t mods[3] = {5, 7, 11};
    ozaki_moduli_table_t tbl;
    CHECK(ozaki_init_custom_moduli_table(3, mods, &tbl) == 0, "custom init failed");

    CHECK(tbl.M_nlimbs == 1 && tbl.M_limbs[0] == 385U, "M should be 385");
    CHECK(tbl.Mi_yi_nlimbs[0] == 1 && tbl.Mi_yi_limbs[0][0] == 231U, "w0 should be 231");
    CHECK(tbl.Mi_yi_nlimbs[1] == 1 && tbl.Mi_yi_limbs[1][0] == 330U, "w1 should be 330");
    CHECK(tbl.Mi_yi_nlimbs[2] == 1 && tbl.Mi_yi_limbs[2][0] == 210U, "w2 should be 210");

    const double A[2] = {1.5, -0.5};
    const double B[2] = {2.25, 0.75};

    ozaki_crt_mode_t modes[] = {
        OZAKI_CRT_EXACT_INT,
        OZAKI_CRT_LIMB16,
        OZAKI_CRT_FIXED_MOD1_96,
        OZAKI_CRT_FIXED_MOD1_128
    };
    for (size_t mi = 0; mi < sizeof(modes) / sizeof(modes[0]); mi++) {
        ozaki_trace_t *tr = ozaki_trace_alloc(1, 1, 2, 3);
        tr->mu_A[0] = 1; /* *2 -> [3, -1] */
        tr->nu_B[0] = 2; /* *4 -> [9, 3]  */
        double C_out = 0.0;
        int rc = ozaki_dgemm_custom_moduli(
            1, 1, 2, A, B, &C_out, &tbl,
            OZAKI_SCALE_FAST, modes[mi], OZAKI_ENCODE_U32_BITOPS, 65536, 1, tr);
        CHECK(rc == 0, "custom dgemm failed for mode %d", (int)modes[mi]);
        CHECK(tr->range_violations == 0, "range violation unexpected");
        CHECK(tr->Z_exact_i64[0] == 24, "Z_exact expected 24, got %lld", (long long)tr->Z_exact_i64[0]);

        /* Check mod-11 channel (index 2): A_mod=[3,-1], B_mod=[-2,3], raw sum = -9, Euclidean = 2 */
        CHECK(tr->A_mod[2 * 2 + 0] == 3 && tr->A_mod[2 * 2 + 1] == -1, "mod11 A mismatch");
        CHECK(tr->B_mod[2 * 2 + 0] == -2 && tr->B_mod[2 * 2 + 1] == 3, "mod11 B mismatch");
        int32_t mod11_raw = (int32_t)tr->A_mod[4] * (int32_t)tr->B_mod[4] +
                            (int32_t)tr->A_mod[5] * (int32_t)tr->B_mod[5];
        CHECK(mod11_raw == -9, "mod11 raw dot expected -9, got %d", mod11_raw);
        CHECK(tr->C_rem[2] == 2, "mod11 Euclidean residue expected 2, got %u", tr->C_rem[2]);

        /* For fixed_mod1 on small M=385: 385*2^-96 is ~4.8e-27, rounds cleanly to 3.0 */
        CHECK(C_out == 3.0, "mode %d expected 3.0 exact, got %.17g", (int)modes[mi], C_out);
        ozaki_trace_free(tr);
    }
}

static void test_missing_modulus_failure(void) {
    printf("[Test 3] Missing-modulus failure example: mod={5,7} (P=35) -> -11/8 = -1.375...\n");
    const uint16_t mods[2] = {5, 7};
    ozaki_moduli_table_t tbl;
    CHECK(ozaki_init_custom_moduli_table(2, mods, &tbl) == 0, "custom {5,7} init failed");
    CHECK(tbl.M_limbs[0] == 35U, "P should be 35");

    const double A[2] = {1.5, -0.5};
    const double B[2] = {2.25, 0.75};
    ozaki_trace_t *tr = ozaki_trace_alloc(1, 1, 2, 2);
    tr->mu_A[0] = 1;
    tr->nu_B[0] = 2;

    double C_out = 0.0;
    int rc = ozaki_dgemm_custom_moduli(
        1, 1, 2, A, B, &C_out, &tbl,
        OZAKI_SCALE_FAST, OZAKI_CRT_EXACT_INT, OZAKI_ENCODE_U32_BITOPS, 65536, 1, tr);
    CHECK(rc == 0, "missing modulus dgemm failed");
    CHECK(tr->range_violations == 1, "range violation MUST be detected (violations=%lld)",
          (long long)tr->range_violations);
    CHECK(C_out == -1.375, "expected wraparound result -1.375 (-11/8), got %.17g", C_out);
    ozaki_trace_free(tr);
}

static void test_k_overflow_boundary(void) {
    printf("[Test 4] INT32 accumulation overflow boundary: K = 2^17 - 1, 2^17, 2^17 + 1...\n");
    const uint16_t test_mods[] = {256, 255, 253, 191};
    const int k_block = 65536;

    for (size_t i = 0; i < sizeof(test_mods) / sizeof(test_mods[0]); i++) {
        uint16_t m = test_mods[i];
        ozaki_kblock_report_t rep;

        CHECK(ozaki_int8_gemm_kblock_test(131071, m, k_block, -128, -128, &rep) == 0, "K=2^17-1 failed");
        CHECK(rep.unblocked_overflow == 0, "K=2^17-1 should NOT overflow int32");
        CHECK(rep.unblocked_val == 2147467264, "K=2^17-1 sum expected 2147467264, got %d", rep.unblocked_val);
        CHECK(rep.blocked_exact == 1, "K=2^17-1 blocked residue mismatch m=%u", m);

        CHECK(ozaki_int8_gemm_kblock_test(131072, m, k_block, -128, -128, &rep) == 0, "K=2^17 failed");
        CHECK(rep.unblocked_overflow == 1, "K=2^17 MUST overflow int32");
        CHECK(rep.unblocked_val == INT32_MIN, "K=2^17 two's-complement wrap expected INT32_MIN, got %d",
              rep.unblocked_val);
        CHECK(rep.blocked_exact == 1, "K=2^17 blocked residue mismatch m=%u (got=%u exp=%u)",
              m, rep.blocked_res, rep.exact_res);

        CHECK(ozaki_int8_gemm_kblock_test(131073, m, k_block, -128, -128, &rep) == 0, "K=2^17+1 failed");
        CHECK(rep.unblocked_overflow == 1, "K=2^17+1 MUST overflow int32");
        CHECK(rep.blocked_exact == 1, "K=2^17+1 blocked residue mismatch m=%u (got=%u exp=%u)",
              m, rep.blocked_res, rep.exact_res);

        /* Passing unsafe k_block_size > 131071 must clamp safely instead of overflowing int32 */
        CHECK(ozaki_int8_gemm_kblock_test(131073, m, 140000, -128, -128, &rep) == 0, "K=2^17+1 clamp failed");
        CHECK(rep.blocked_exact == 1, "K=2^17+1 clamped(140000) residue mismatch m=%u (got=%u exp=%u)",
              m, rep.blocked_res, rep.exact_res);
    }

    /* End-to-end K = 2^17 + 1 GEMM check against MPFR */
    int K = 131073;
    double *A = (double *)malloc((size_t)K * sizeof(double));
    double *B = (double *)malloc((size_t)K * sizeof(double));
    ozaki_generate_matrix(1, K, OZAKI_DIST_UNIFORM, 0.0, 42ULL, A);
    ozaki_generate_matrix(K, 1, OZAKI_DIST_UNIFORM, 0.0, 43ULL, B);
    double c_mpfr = 0.0, c_oz = 0.0, c_oz_clamped = 0.0;
    if (ozaki_has_mpfr()) {
        CHECK(ozaki_dgemm_mpfr(1, 1, K, A, B, &c_mpfr, 256) == 0, "MPFR K=2^17+1 failed");
    } else {
        ref_dgemm_dd(1, 1, K, A, B, &c_mpfr);
    }
    CHECK(ozaki_dgemm_ref(1, 1, K, A, B, &c_oz, 16,
                          OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536, NULL) == 0,
          "ozaki_dgemm_ref K=2^17+1 failed");
    CHECK(ozaki_dgemm_ref(1, 1, K, A, B, &c_oz_clamped, 16,
                          OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 140000, NULL) == 0,
          "ozaki_dgemm_ref K=2^17+1 clamped failed");
    ozaki_metrics_t met, met_clamp;
    ozaki_compute_metrics(1, 1, K, A, B, &c_oz, &c_mpfr, &met);
    ozaki_compute_metrics(1, 1, K, A, B, &c_oz_clamped, &c_oz, &met_clamp);
    CHECK(met.err_elem < 1e-15, "K=2^17+1 end-to-end err_elem=%g too large", met.err_elem);
    CHECK(met_clamp.max_ulp_diff == 0ULL, "K=2^17+1 k_block=140000 clamped ULP=%llu",
          (unsigned long long)met_clamp.max_ulp_diff);
    free(A);
    free(B);
}

static void test_bitops_roundtrip_and_rne(void) {
    printf("[Test 5] binary64 uint2 roundtrip, u32 encoding parity & multi-limb RNE vs MPFR...\n");
    double specials[] = {
        0.0, -0.0, 1.0, -1.0, 3.141592653589793, -2.718281828459045,
        DBL_MAX, -DBL_MAX, DBL_MIN, -DBL_MIN, DBL_TRUE_MIN, -DBL_TRUE_MIN,
        ldexp(1.0, -1050), -ldexp(1.25, -1045), INFINITY, -INFINITY
    };
    for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); i++) {
        ozaki_u32pair_t p = ozaki_f64_to_u32pair(specials[i]);
        int sg = 0, eu = 0, cls = 0;
        uint64_t sig = 0;
        ozaki_f64_unpack_u32(p, &sg, &eu, &sig, &cls);
        ozaki_u32pair_t q = ozaki_f64_pack_u32(sg, eu, sig);
        CHECK(p.lo == q.lo && p.hi == q.hi, "roundtrip mismatch at idx=%zu (%g)", i, specials[i]);
    }
    /* NaN check */
    ozaki_u32pair_t pnan = ozaki_f64_to_u32pair(NAN);
    int sg = 0, eu = 0, cls = 0;
    uint64_t sig = 0;
    ozaki_f64_unpack_u32(pnan, &sg, &eu, &sig, &cls);
    CHECK(cls == 4, "NaN class should be 4, got %d", cls);

    /* Bitwise parity between u32pair_encode_elem and native_f64_encode_elem */
    ozaki_moduli_table_t tbl;
    CHECK(ozaki_init_moduli_table(24, &tbl) == 0, "init s=24 failed");
    double enc_vals[200];
    ozaki_generate_matrix(10, 20, OZAKI_DIST_PHI, 3.5, 99ULL, enc_vals);
    enc_vals[0] = 0.0;
    enc_vals[1] = DBL_TRUE_MIN;
    enc_vals[2] = -DBL_MIN;
    enc_vals[3] = ldexp(1.0, -1050);

    int shifts[] = {-60, -10, 0, 15, 53, 88};
    for (size_t si = 0; si < sizeof(shifts) / sizeof(shifts[0]); si++) {
        for (int idx = 0; idx < 200; idx++) {
            int8_t r_u32[24], r_nat[24];
            uint16_t l_u32[OZAKI_MAX_LIMBS], l_nat[OZAKI_MAX_LIMBS];
            int nl_u32 = 0, nl_nat = 0, sg_u32 = 0, sg_nat = 0;
            int rc1 = ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(enc_vals[idx]), shifts[si],
                                                24, tbl.m, r_u32, &sg_u32, l_u32, &nl_u32);
            int rc2 = ozaki_native_f64_encode_elem(enc_vals[idx], shifts[si],
                                                   24, tbl.m, r_nat, &sg_nat, l_nat, &nl_nat);
            CHECK(rc1 == 0 && rc2 == 0, "encode failed idx=%d shift=%d", idx, shifts[si]);
            CHECK(sg_u32 == sg_nat && nl_u32 == nl_nat, "sign/nlimbs mismatch idx=%d sh=%d", idx, shifts[si]);
            CHECK(memcmp(r_u32, r_nat, 24) == 0, "residue mismatch idx=%d sh=%d", idx, shifts[si]);
            if (nl_u32 > 0) {
                CHECK(memcmp(l_u32, l_nat, (size_t)nl_u32 * sizeof(uint16_t)) == 0,
                      "limb mag mismatch idx=%d sh=%d", idx, shifts[si]);
            }
        }
    }

    /* Exact pow(2, 100 + INT32_MAX, 251) is 157, centered to -94. */
    const uint16_t modulus = 251;
    const double values[] = {0x1p100, -0x1p100, 1.0};
    const int32_t extreme_shifts[] = {INT32_MAX, INT32_MAX, INT32_MIN};
    const int8_t expected_residues[] = {-94, 94, 0};
    for (int use_u32 = 0; use_u32 < 2; use_u32++) {
        int8_t residues[3] = {42, 42, 42};
        ozaki_encode_matrix_cpu(3, 1, values, extreme_shifts, 1, &modulus, residues, use_u32, 0);
        CHECK(memcmp(residues, expected_residues, sizeof(residues)) == 0,
              "extreme shifts yielded %d, %d, %d in encoding mode %d",
              residues[0], residues[1], residues[2], use_u32);
    }

    /* Independent bit patterns for a single binary64 rounding step. */
    const struct {
        int sign, nlimbs, scale;
        uint16_t limbs[7];
        uint64_t want;
    } boundary_cases[] = {
        {0, 1, -1075, {1}, 0x0000000000000000ULL},
        {1, 1, -1075, {1}, 0x8000000000000000ULL},
        {0, 4, -1075, {0xFFFF, 0xFFFF, 0xFFFF, 0x001F}, 0x0010000000000000ULL},
        {0, 7, -1127, {0xFFFF, 0xFFFF, 0xFFFF, 0xFFEF, 0xFFFF, 0xFFFF, 0x01FF},
            0x000FFFFFFFFFFFFFULL},
        {0, 4, 970, {0xFFFF, 0xFFFF, 0xFFFF, 0x003F}, 0x7FF0000000000000ULL},
        {0, 7, 918, {0xFFFF, 0xFFFF, 0xFFFF, 0xFFEF, 0xFFFF, 0xFFFF, 0x03FF},
            0x7FEFFFFFFFFFFFFFULL},
    };
    for (size_t i = 0; i < sizeof(boundary_cases) / sizeof(boundary_cases[0]); i++) {
        ozaki_u32pair_t got = ozaki_limbs_to_f64_rne(
            boundary_cases[i].sign, boundary_cases[i].limbs, boundary_cases[i].nlimbs,
            boundary_cases[i].scale);
        uint64_t actual = ((uint64_t)got.hi << 32) | got.lo;
        CHECK(actual == boundary_cases[i].want, "boundary %zu: got=0x%016llx want=0x%016llx",
              i, (unsigned long long)actual, (unsigned long long)boundary_cases[i].want);
    }

#ifdef OZAKI_HAVE_MPFR
    /* RNE edge tests against MPFR across 64-bit, 128-bit, 192-bit limbs */
    mpfr_t mp;
    mpz_t mz;
    /* Store the exact wide integer before scaling, then round once in get_d. */
    mpfr_init2(mp, OZAKI_MAX_LIMBS * 16);
    mpz_init(mz);

    struct {
        int sign;
        int nlimbs;
        uint16_t limbs[12];
        int scale;
    } rne_cases[] = {
        {0, 1, {0}, 0},                                                      /* exact zero */
        {0, 4, {1, 0, 0, 0x0020}, 0},                                        /* 2^53 + 1: even tie? LSB=0, guard=0, sticky=1 -> wait: 2^53+1 = (2^52 + 0.5)*2, LSB=0, exact tie -> round to even 2^53 */
        {0, 4, {3, 0, 0, 0x0020}, 0},                                        /* 2^53 + 3: LSB=1, exact tie -> round up to 2^53 + 4 */
        {1, 4, {1, 0, 0, 0x0020}, 0},                                        /* negative tie to even */
        {0, 5, {1, 0, 0, 0, 0x0001}, -10},                                   /* 2^64 + 1 (sticky=1, LSB=0, guard=0) -> wait: test guard+sticky */
        {0, 8, {0, 0, 0, 0x8000, 0, 0, 0, 0x0020}, -64},                     /* 128-bit exact halfway */
        {0, 8, {1, 0, 0, 0x8000, 0, 0, 0, 0x0020}, -64},                     /* 128-bit halfway + sticky */
        {0, 12, {0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0, 0, 0, 0, 0, 0, 0, 0x1000}, -120}, /* 192-bit */
        {0, 1, {1}, -1075},                                                  /* subnormal exact 2^-1075 -> tie to 0 */
        {0, 2, {1, 1}, -1091},                                               /* 2^-1075 + 2^-1091 -> rounds up to 2^-1074 */
        {1, 2, {1, 1}, -1091},                                               /* negative subnormal round up to -2^-1074 */
        {0, 4, {0xFFFF, 0xFFFF, 0xFFFF, 0x001F}, -1075},                     /* carry from subnormal to normal 2^-1022 */
        {0, 4, {0xFFFF, 0xFFFF, 0xFFFF, 0x003F}, 970},                       /* carry near DBL_MAX -> Inf */
    };

    for (size_t ci = 0; ci < sizeof(rne_cases) / sizeof(rne_cases[0]); ci++) {
        ozaki_u32pair_t got_p = ozaki_limbs_to_f64_rne(
            rne_cases[ci].sign, rne_cases[ci].limbs, rne_cases[ci].nlimbs, rne_cases[ci].scale);
        double got_d = ozaki_u32pair_to_f64(got_p);

        mpz_set_ui(mz, 0);
        for (int l = rne_cases[ci].nlimbs - 1; l >= 0; l--) {
            mpz_mul_2exp(mz, mz, 16);
            mpz_add_ui(mz, mz, rne_cases[ci].limbs[l]);
        }
        if (rne_cases[ci].sign && mpz_sgn(mz) != 0) {
            mpz_neg(mz, mz);
        }
        mpfr_set_z(mp, mz, MPFR_RNDN);
        mpfr_mul_2si(mp, mp, rne_cases[ci].scale, MPFR_RNDN);
        double exp_d = mpfr_get_d(mp, MPFR_RNDN);
        ozaki_u32pair_t exp_p = ozaki_f64_to_u32pair(exp_d);
        CHECK(got_p.lo == exp_p.lo && got_p.hi == exp_p.hi,
              "RNE case %zu mismatch: got=%.17g (0x%08x%08x) exp=%.17g (0x%08x%08x)",
              ci, got_d, got_p.hi, got_p.lo, exp_d, exp_p.hi, exp_p.lo);
    }

    mpfr_clear(mp);
    mpz_clear(mz);
#endif
}

static void test_four_way_crt_floors(void) {
    printf("[Test 6] Four-way CRT precision comparison (s=14, 16, 20, 24)...\n");
    const int M = 24, N = 24, K = 24;
    double *A = (double *)malloc((size_t)M * K * sizeof(double));
    double *B = (double *)malloc((size_t)K * N * sizeof(double));
    double *C_mpfr = (double *)malloc((size_t)M * N * sizeof(double));
    double *C_exact = (double *)malloc((size_t)M * N * sizeof(double));
    double *C_limb16 = (double *)malloc((size_t)M * N * sizeof(double));
    double *C_mod96 = (double *)malloc((size_t)M * N * sizeof(double));
    double *C_mod128 = (double *)malloc((size_t)M * N * sizeof(double));
    double *C_df32 = (double *)malloc((size_t)M * N * sizeof(double));

    ozaki_generate_matrix(M, K, OZAKI_DIST_UNIFORM, 0.0, 101ULL, A);
    ozaki_generate_matrix(K, N, OZAKI_DIST_UNIFORM, 0.0, 202ULL, B);
    if (ozaki_has_mpfr()) {
        CHECK(ozaki_dgemm_mpfr(M, N, K, A, B, C_mpfr, 512) == 0, "MPFR uniform failed");
    } else {
        ref_dgemm_dd(M, N, K, A, B, C_mpfr);
    }

    const int s_vals[] = {14, 16, 20, 24};
    for (size_t si = 0; si < sizeof(s_vals) / sizeof(s_vals[0]); si++) {
        int s = s_vals[si];
        ozaki_trace_t *tr = ozaki_trace_alloc(M, N, K, s);
        CHECK(ozaki_dgemm_ref(M, N, K, A, B, C_exact, s, OZAKI_SCALE_FAST, OZAKI_CRT_EXACT_INT,
                              OZAKI_ENCODE_U32_BITOPS, 65536, tr) == 0, "exact s=%d failed", s);
        CHECK(tr->range_violations == 0, "unexpected range violations at s=%d", s);
        CHECK(ozaki_dgemm_ref(M, N, K, A, B, C_limb16, s, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                              OZAKI_ENCODE_U32_BITOPS, 65536, NULL) == 0, "limb16 s=%d failed", s);
        CHECK(ozaki_dgemm_ref(M, N, K, A, B, C_mod96, s, OZAKI_SCALE_FAST, OZAKI_CRT_FIXED_MOD1_96,
                              OZAKI_ENCODE_U32_BITOPS, 65536, NULL) == 0, "mod96 s=%d failed", s);
        CHECK(ozaki_dgemm_ref(M, N, K, A, B, C_mod128, s, OZAKI_SCALE_FAST, OZAKI_CRT_FIXED_MOD1_128,
                              OZAKI_ENCODE_U32_BITOPS, 65536, NULL) == 0, "mod128 s=%d failed", s);
        CHECK(ozaki_dgemm_ref(M, N, K, A, B, C_df32, s, OZAKI_SCALE_FAST, OZAKI_CRT_DF32,
                              OZAKI_ENCODE_U32_BITOPS, 65536, NULL) == 0, "df32 s=%d failed", s);

        ozaki_metrics_t m_l2_l3, m_limb16, m_96, m_128, m_df32;
        ozaki_compute_metrics(M, N, K, A, B, C_exact, tr->C_layer2, &m_l2_l3);
        CHECK(m_l2_l3.max_ulp_diff == 0ULL, "Layer2 vs Exact CRT should be 0 ULP at s=%d (got %llu)",
              s, (unsigned long long)m_l2_l3.max_ulp_diff);

        ozaki_compute_metrics(M, N, K, A, B, C_limb16, C_exact, &m_limb16);
        CHECK(m_limb16.max_ulp_diff == 0ULL, "LIMB16 vs EXACT_INT should be 0 ULP at s=%d (got %llu)",
              s, (unsigned long long)m_limb16.max_ulp_diff);

        ozaki_compute_metrics(M, N, K, A, B, C_mod96, C_mpfr, &m_96);
        ozaki_compute_metrics(M, N, K, A, B, C_mod128, C_mpfr, &m_128);
        ozaki_compute_metrics(M, N, K, A, B, C_df32, C_mpfr, &m_df32);

        printf("  Uniform s=%2d: mod96=%.2e  mod128=%.2e  df32=%.2e\n",
               s, m_96.err_elem, m_128.err_elem, m_df32.err_elem);

        if (s == 16) {
            CHECK(m_96.err_elem <= 1e-15, "FIXED_MOD1_96 at s=16 should reach FP64 precision (got %.3e)", m_96.err_elem);
            CHECK(m_128.err_elem <= 1e-15, "FIXED_MOD1_128 at s=16 should reach FP64 precision (got %.3e)", m_128.err_elem);
        }
        if (s >= 20) {
            CHECK(m_df32.err_elem > 1e-12, "DF32 expected to hit ~1e-11 floor at s=%d (got %.3e)", s, m_df32.err_elem);
        }
        ozaki_trace_free(tr);
    }

    /* Odd inner dimensions retain cancellation, including the degenerate K=1 product. */
    for (int k = 1; k <= 5; k += 2) {
        double a[5], b[5], product = 0.0, abs_sum = 0.0;
        ozaki_generate_cancel_pair(1, 1, k, 1e-12, 1ULL, a, b);
        ref_dgemm_dd(1, 1, k, a, b, &product);
        for (int i = 0; i < k; i++) abs_sum += fabs(a[i] * b[i]);
        CHECK(k == 1 ? abs_sum == 0.0 && product == 0.0
                     : abs_sum > 0.0 && fabs(product) <= 2e-12 * abs_sum,
              "odd K=%d cancellation yielded %g with absolute sum %g", k, product, abs_sum);
    }

    /* Strong cancellation at s=24: verify LIMB16 matches EXACT_INT bit-for-bit and reaches FP64 */
    ozaki_generate_cancel_pair(M, N, K, 1e-12, 777ULL, A, B);
    if (ozaki_has_mpfr()) {
        CHECK(ozaki_dgemm_mpfr(M, N, K, A, B, C_mpfr, 512) == 0, "MPFR cancel failed");
    } else {
        ref_dgemm_dd(M, N, K, A, B, C_mpfr);
    }
    ozaki_trace_t *tr_c = ozaki_trace_alloc(M, N, K, 24);
    CHECK(ozaki_dgemm_ref(M, N, K, A, B, C_exact, 24, OZAKI_SCALE_ACCU, OZAKI_CRT_EXACT_INT,
                          OZAKI_ENCODE_U32_BITOPS, 65536, tr_c) == 0, "cancel exact s=24 failed");
    CHECK(ozaki_dgemm_ref(M, N, K, A, B, C_limb16, 24, OZAKI_SCALE_ACCU, OZAKI_CRT_LIMB16,
                          OZAKI_ENCODE_U32_BITOPS, 65536, NULL) == 0, "cancel limb16 s=24 failed");
    ozaki_metrics_t mc_l16, mc_mpfr;
    ozaki_compute_metrics(M, N, K, A, B, C_limb16, C_exact, &mc_l16);
    ozaki_compute_metrics(M, N, K, A, B, C_limb16, C_mpfr, &mc_mpfr);
    printf("  Cancel s=24: LIMB16 vs EXACT ULP=%llu, err_elem vs MPFR=%.2e\n",
           (unsigned long long)mc_l16.max_ulp_diff, mc_mpfr.err_elem);
    CHECK(mc_l16.max_ulp_diff == 0ULL, "cancel s=24 LIMB16 vs EXACT_INT must be 0 ULP");
    CHECK(mc_mpfr.err_elem <= 1e-15, "cancel s=24 err_elem expected <=1e-15, got %.3e", mc_mpfr.err_elem);
    ozaki_trace_free(tr_c);

    free(A); free(B); free(C_mpfr); free(C_exact);
    free(C_limb16); free(C_mod96); free(C_mod128); free(C_df32);
}

static void test_fixed_mod1_sparse_overlap(void) {
    printf("[Test 7] Sparse-overlap fixed-point CRT counterexample (t=2^-50 at s=14, t=2^-35 at s=10)...\n");
    for (int s = 2; s <= OZAKI_MAX_MODULI; s++) {
        ozaki_moduli_table_t tbl;
        CHECK(ozaki_init_moduli_table(s, &tbl) == 0, "init s=%d failed", s);
        int safe96 = ozaki_fixed_mod1_is_exact_safe(&tbl, 3);
        int safe128 = ozaki_fixed_mod1_is_exact_safe(&tbl, 4);
        CHECK(safe96 == (s <= 10 ? 1 : 0), "safe96 boundary mismatch s=%d got=%d", s, safe96);
        CHECK(safe128 == (s <= 14 ? 1 : 0), "safe128 boundary mismatch s=%d got=%d", s, safe128);
    }

    /* Counterexample: A=[1, 2^-50, 0], B=[0, 2^-50, 1]^T at s=14 ACCU -> exact 2^-100 */
    {
        const double t = ldexp(1.0, -50);
        const double A[3] = {1.0, t, 0.0};
        const double B[3] = {0.0, t, 1.0};
        const double exact = ldexp(1.0, -100);
        ozaki_trace_t *tr = ozaki_trace_alloc(1, 1, 3, 14);
        double c_ex = 0.0, c_l16 = 0.0, c_m96 = 0.0, c_m128 = 0.0;
        CHECK(ozaki_dgemm_ref(1, 1, 3, A, B, &c_ex, 14, OZAKI_SCALE_ACCU, OZAKI_CRT_EXACT_INT,
                              OZAKI_ENCODE_U32_BITOPS, 65536, tr) == 0, "sparse exact failed");
        CHECK(tr->range_violations == 0, "sparse range_violations=%lld", (long long)tr->range_violations);
        CHECK(ozaki_dgemm_ref(1, 1, 3, A, B, &c_l16, 14, OZAKI_SCALE_ACCU, OZAKI_CRT_LIMB16,
                              OZAKI_ENCODE_U32_BITOPS, 65536, NULL) == 0, "sparse limb16 failed");
        CHECK(ozaki_dgemm_ref(1, 1, 3, A, B, &c_m96, 14, OZAKI_SCALE_ACCU, OZAKI_CRT_FIXED_MOD1_96,
                              OZAKI_ENCODE_U32_BITOPS, 65536, NULL) == 0, "sparse mod96 failed");
        CHECK(ozaki_dgemm_ref(1, 1, 3, A, B, &c_m128, 14, OZAKI_SCALE_ACCU, OZAKI_CRT_FIXED_MOD1_128,
                              OZAKI_ENCODE_U32_BITOPS, 65536, NULL) == 0, "sparse mod128 failed");

        ozaki_metrics_t m16, m96, m128;
        ozaki_compute_metrics(1, 1, 3, A, B, &c_l16, &exact, &m16);
        ozaki_compute_metrics(1, 1, 3, A, B, &c_m96, &exact, &m96);
        ozaki_compute_metrics(1, 1, 3, A, B, &c_m128, &exact, &m128);
        printf("  t=2^-50 s=14 ACCU (exact=%.17e): limb16=%.17e (err=%.2e) | mod128(native)=%.17e (err=%.2e) | mod96(fallback)=%.17e (err=%.2e)\n",
               exact, c_l16, m16.err_elem, c_m128, m128.err_elem, c_m96, m96.err_elem);
        CHECK(c_ex == exact && m16.max_ulp_diff == 0ULL && m96.max_ulp_diff == 0ULL && m128.max_ulp_diff == 0ULL,
              "sparse t=2^-50 s=14 mismatch: ex=%.17e l16=%.17e m96=%.17e m128=%.17e",
              exact, c_l16, c_m96, c_m128);
        ozaki_trace_free(tr);
    }

    /* Native FIXED_MOD1_96 at s=10 (within provable range s <= 10): t=2^-35 -> exact 2^-70 */
    {
        const double t = ldexp(1.0, -35);
        const double A[3] = {1.0, t, 0.0};
        const double B[3] = {0.0, t, 1.0};
        const double exact = ldexp(1.0, -70);
        double c_m96 = 0.0;
        CHECK(ozaki_dgemm_ref(1, 1, 3, A, B, &c_m96, 10, OZAKI_SCALE_ACCU, OZAKI_CRT_FIXED_MOD1_96,
                              OZAKI_ENCODE_U32_BITOPS, 65536, NULL) == 0, "native mod96 s=10 failed");
        ozaki_metrics_t m96;
        ozaki_compute_metrics(1, 1, 3, A, B, &c_m96, &exact, &m96);
        printf("  t=2^-35 s=10 ACCU (exact=%.17e): mod96(native)=%.17e (err=%.2e, ULP=%llu)\n",
               exact, c_m96, m96.err_elem, (unsigned long long)m96.max_ulp_diff);
        CHECK(m96.max_ulp_diff == 0ULL, "native mod96 s=10 sparse mismatch: got=%.17e exp=%.17e", c_m96, exact);
    }
}

static void test_metrics_scaling_and_nonfinite(void) {
    printf("[Test 8] Scaled Frobenius norm (2^-600, 2^600, Inf/NaN) & MPFR dynamic span...\n");
    {
        double a = ldexp(1.0, -600), b = 1.0;
        double ref = a, hat = a + ldexp(1.0, -652);
        ozaki_metrics_t m;
        ozaki_compute_metrics(1, 1, 1, &a, &b, &hat, &ref, &m);
        double exp_err = ldexp(1.0, -52);
        CHECK(m.err_norm > 0.9 * exp_err && m.err_norm < 1.1 * exp_err,
              "2^-600 err_norm underflowed: got=%.3e exp=%.3e", m.err_norm, exp_err);
    }
    {
        double a = ldexp(1.0, 600), b = 1.0;
        double ref = a, hat = a + ldexp(1.0, 548);
        ozaki_metrics_t m;
        ozaki_compute_metrics(1, 1, 1, &a, &b, &hat, &ref, &m);
        double exp_err = ldexp(1.0, -52);
        CHECK(isfinite(m.err_norm) && m.err_norm > 0.9 * exp_err && m.err_norm < 1.1 * exp_err,
              "2^600 err_norm overflowed/NaN: got=%.3e exp=%.3e", m.err_norm, exp_err);
    }
    {
        double a = 1.0, b = 1.0, ref = 1.0, hat_nan = NAN;
        ozaki_metrics_t m;
        ozaki_compute_metrics(1, 1, 1, &a, &b, &hat_nan, &ref, &m);
        CHECK(isnan(m.err_elem) && isnan(m.err_norm) && isnan(m.max_abs_err) && m.max_ulp_diff == UINT64_MAX,
              "NaN metric handling failed");
    }
    {
        double a = 1.0, b = 1.0, inf_p = INFINITY, inf_n = -INFINITY;
        ozaki_metrics_t m_eq, m_opp;
        ozaki_compute_metrics(1, 1, 1, &a, &b, &inf_p, &inf_p, &m_eq);
        CHECK(m_eq.max_abs_err == 0.0 && m_eq.err_norm == 0.0 && m_eq.max_ulp_diff == 0ULL,
              "+Inf == +Inf metric check failed");
        ozaki_compute_metrics(1, 1, 1, &a, &b, &inf_p, &inf_n, &m_opp);
        CHECK(isinf(m_opp.max_abs_err) && isinf(m_opp.err_norm) && m_opp.max_ulp_diff == UINT64_MAX,
              "+Inf vs -Inf metric check failed");
    }
    if (ozaki_has_mpfr()) {
        double big = ldexp(1.0, 600);
        double A[3] = {big, 1.0, -big};
        double B[3] = {1.0, 1.0, 1.0};
        double c = 0.0;
        CHECK(ozaki_dgemm_mpfr(1, 1, 3, A, B, &c, 512) == 0, "MPFR wide-span failed");
        CHECK(c == 1.0, "MPFR [2^600, 1, -2^600].[1,1,1] expected 1.0, got %.17g", c);
    }

    /* Extreme-exponent metrics & UB-free ULP checks */
    {
        const double x = ldexp(1.0, 1023);
        double A1[2] = {x, x}, B1[2] = {1.0, -1.0}, hat1 = x, ref1 = 0.0;
        ozaki_metrics_t m1;
        ozaki_compute_metrics(1, 1, 2, A1, B1, &hat1, &ref1, &m1);
        CHECK(m1.err_elem == 0.5 && m1.err_norm == 0.5,
              "2^1023 cancel_1 failed: elem=%g norm=%g", m1.err_elem, m1.err_norm);

        double B2[2] = {2.0, -2.0};
        ozaki_metrics_t m2;
        ozaki_compute_metrics(1, 1, 2, A1, B2, &hat1, &ref1, &m2);
        CHECK(m2.err_elem == 0.25 && m2.err_norm == 0.25,
              "2^1023 cancel_2 failed: elem=%g norm=%g", m2.err_elem, m2.err_norm);
    }
    {
        double a_u = ldexp(1.0, -600), b_u = ldexp(1.0, -475);
        double hat_u = DBL_TRUE_MIN, ref_u = 0.0;
        ozaki_metrics_t mu;
        ozaki_compute_metrics(1, 1, 1, &a_u, &b_u, &hat_u, &ref_u, &mu);
        CHECK(mu.zero_denom_count == 0ULL && mu.err_elem == 2.0 && mu.err_norm == 2.0,
              "2^-1075 underflow denom failed: zc=%llu elem=%g norm=%g",
              (unsigned long long)mu.zero_denom_count, mu.err_elem, mu.err_norm);

        double A2[2] = {a_u, a_u}, B2[2] = {b_u, b_u};
        ozaki_metrics_t mu2;
        ozaki_compute_metrics(1, 1, 2, A2, B2, &hat_u, &ref_u, &mu2);
        CHECK(mu2.zero_denom_count == 0ULL && mu2.err_elem == 1.0 && mu2.err_norm == 1.0,
              "two 2^-1075 sum denom failed: zc=%llu elem=%g norm=%g",
              (unsigned long long)mu2.zero_denom_count, mu2.err_elem, mu2.err_norm);
    }
    {
        const double y = ldexp(1.0, -1024);
        double Ay[2] = {y, y}, By[1] = {1.0};
        double hat_y[2] = {1.0, 0.0}, ref_y[2] = {y, y};
        ozaki_metrics_t my;
        ozaki_compute_metrics(2, 1, 1, Ay, By, hat_y, ref_y, &my);
        double exp_y = ldexp(1.0 / sqrt(2.0), 1024);
        CHECK(isfinite(my.err_norm) && fabs(my.err_norm - exp_y) / exp_y < 1e-12,
              "scale_ratio_overflow failed: got=%.17e exp=%.17e", my.err_norm, exp_y);
    }
    {
        double ad = DBL_MAX, bd = 1.0, hat_d = -DBL_MAX, ref_d = DBL_MAX;
        ozaki_metrics_t md;
        ozaki_compute_metrics(1, 1, 1, &ad, &bd, &hat_d, &ref_d, &md);
        CHECK(md.err_elem == 2.0 && md.err_norm == 2.0,
              "subtract_overflow failed: elem=%g norm=%g", md.err_elem, md.err_norm);
    }
    {
        double a = 1.0, b = 1.0;
        double hp = ldexp(1.0, 1023), hn = -ldexp(1.0, 1023);
        ozaki_metrics_t mu_big;
        ozaki_compute_metrics(1, 1, 1, &a, &b, &hp, &hn, &mu_big);
        CHECK(mu_big.max_ulp_diff == 18428729675200069632ULL,
              "+-2^1023 ULP mismatch: got=%llu", (unsigned long long)mu_big.max_ulp_diff);

        double pz = 0.0, nz = -0.0;
        ozaki_metrics_t mu_z;
        ozaki_compute_metrics(1, 1, 1, &a, &b, &pz, &nz, &mu_z);
        CHECK(mu_z.max_ulp_diff == 0ULL, "+0/-0 ULP expected 0, got %llu",
              (unsigned long long)mu_z.max_ulp_diff);
    }

    /* Non-finite input rejection and moduli range checks */
    {
        double bad_vals[3] = {NAN, INFINITY, -INFINITY};
        ozaki_scale_mode_t scales[2] = {OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU};
        ozaki_moduli_table_t tbl14;
        CHECK(ozaki_init_moduli_table(14, &tbl14) == 0, "init s=14 failed");
        for (int vi = 0; vi < 3; vi++) {
            double Ab[2] = {bad_vals[vi], 1.0};
            double Bb[2] = {1.0, 1.0};
            double C_out = 0.0;
            int32_t mu[1] = {0}, nu[1] = {0};
            for (int si = 0; si < 2; si++) {
                CHECK(ozaki_dgemm_ref(1, 1, 2, Ab, Bb, &C_out, 14, scales[si],
                                      OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536, NULL) != 0,
                      "A non-finite[%d] scale=%d must fail", vi, (int)scales[si]);
                CHECK(ozaki_dgemm_ref(1, 1, 2, Bb, Ab, &C_out, 14, scales[si],
                                      OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536, NULL) != 0,
                      "B non-finite[%d] scale=%d must fail", vi, (int)scales[si]);
                CHECK(ozaki_compute_shifts(1, 1, 2, Ab, Bb, &tbl14, scales[si], mu, nu) != 0,
                      "compute_shifts non-finite[%d] scale=%d must fail", vi, (int)scales[si]);
            }
        }
        const uint16_t bad_hi[2] = {257, 3};
        const uint16_t bad_lo[2] = {1, 3};
        ozaki_moduli_table_t tbl_bad;
        CHECK(ozaki_init_custom_moduli_table(2, bad_hi, &tbl_bad) != 0, "modulus 257 must be rejected");
        CHECK(ozaki_init_custom_moduli_table(2, bad_lo, &tbl_bad) != 0, "modulus 1 must be rejected");
    }
    {
        /* Coarse values are [128,1] and [0,64]. The positive minimum subnormal
         * must round upward even when direct ldexp would underflow. */
        const double a[] = {DBL_MAX, DBL_TRUE_MIN};
        const double b[] = {0.0, 1.0};
        const uint16_t mods[] = {5, 7};
        ozaki_moduli_table_t table;
        int32_t mu = 0, nu = 0;
        CHECK(ozaki_init_custom_moduli_table(2, mods, &table) == 0, "ACCU max span table");
        CHECK(ozaki_compute_shifts(1, 1, 2, a, b, &table, OZAKI_SCALE_ACCU, &mu, &nu) == 0,
              "ACCU max span shifts");
        CHECK(mu == -1018 && nu == 5, "ACCU max span expected (-1018,5), got (%d,%d)", mu, nu);
    }
}

static void test_audit_regression_v1_regressions(void) {
    printf("[audit-regression-v1] P1 stack limbs, trace validation, K=0 alpha NaN, DF32 -0.0, MPFR prec...\n");

    /* 1. P1: Layer-2 trace path with force_mu_zero=1 and 1e100*1e100 (42 limbs) must not overflow stack. */
    {
        ozaki_moduli_table_t tbl;
        CHECK(ozaki_init_moduli_table(16, &tbl) == 0, "init s=16 table");
        ozaki_trace_t *tr = ozaki_trace_alloc(1, 1, 1, tbl.s);
        CHECK(tr != NULL, "trace alloc 1x1x1");
        if (tr) {
            tr->mu_A[0] = 0;
            tr->nu_B[0] = 0;
            double a_hi = 1e100, b_hi = 1e100, c_out = 0.0;
            int rc = ozaki_dgemm_custom_moduli(
                1, 1, 1, &a_hi, &b_hi, &c_out, &tbl,
                OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0, 1, tr);
            CHECK(rc == 0, "1e100*1e100 trace custom_moduli rc=%d", rc);
            CHECK(tr->range_violations == 1, "1e100*1e100 range violation detected (%lld)",
                  (long long)tr->range_violations);
            ozaki_trace_free(tr);
        }
    }

    /* 2. Trace alloc / mismatch / invalid CRT/enc/k_block / custom_moduli dim validation. */
    {
        CHECK(ozaki_trace_alloc(0, 1, 1, 16) == NULL, "trace_alloc M=0 rejected");
        CHECK(ozaki_trace_alloc(1, -1, 1, 16) == NULL, "trace_alloc N<0 rejected");
        CHECK(ozaki_trace_alloc(1, 1, 1, 0) == NULL, "trace_alloc s=0 rejected");
        CHECK(ozaki_trace_alloc(1, 1, 1, 25) == NULL, "trace_alloc s=25 rejected");

        double A4[4] = {1, 2, 3, 4}, B4[4] = {5, 6, 7, 8}, C4[4] = {0};
        ozaki_trace_t *tr_small = ozaki_trace_alloc(1, 1, 1, 16);
        CHECK(tr_small != NULL, "small trace alloc");
        if (tr_small) {
            CHECK(ozaki_dgemm_ref(2, 2, 2, A4, B4, C4, 16, OZAKI_SCALE_FAST,
                                  OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536, tr_small) == -1,
                  "mismatched trace dims rejected");
            ozaki_trace_free(tr_small);
        }
        CHECK(ozaki_dgemm_ref(2, 2, 2, A4, B4, C4, 16, OZAKI_SCALE_FAST,
                              (ozaki_crt_mode_t)99, OZAKI_ENCODE_U32_BITOPS, 65536, NULL) == -1,
              "invalid crt_mode=99 rejected");
        CHECK(ozaki_dgemm_ref(2, 2, 2, A4, B4, C4, 16, OZAKI_SCALE_FAST,
                              OZAKI_CRT_LIMB16, (ozaki_encode_mode_t)99, 65536, NULL) == -1,
              "invalid enc_mode=99 rejected");
        CHECK(ozaki_dgemm_ref(2, 2, 2, A4, B4, C4, 16, OZAKI_SCALE_FAST,
                              OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, -1, NULL) == -1,
              "negative k_block_size rejected");

        ozaki_moduli_table_t tbl;
        CHECK(ozaki_init_moduli_table(16, &tbl) == 0, "init tbl for reconstruct");
        uint8_t rem[16] = {0};
        int32_t mu0 = 0, nu0 = 0;
        double c1 = 0.0;
        CHECK(ozaki_reconstruct_from_rem(1, 1, rem, &mu0, &nu0, &tbl, (ozaki_crt_mode_t)99, &c1) == -1,
              "reconstruct invalid crt_mode rejected");
        CHECK(ozaki_dgemm_custom_moduli(-1, 1, 1, A4, B4, C4, &tbl, OZAKI_SCALE_FAST,
                                        OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0, 1, NULL) == -1,
              "custom_moduli negative M with force_mu_zero rejected");
    }

    /* 3. ozaki_dgemm_mpfr rejects prec_bits < 0 or 1..52. */
    if (ozaki_has_mpfr()) {
        double a = 2.0, b = 3.0, c = 0.0;
        CHECK(ozaki_dgemm_mpfr(1, 1, 1, &a, &b, &c, -1) == -1, "dgemm_mpfr prec=-1 rejected");
        CHECK(ozaki_dgemm_mpfr(1, 1, 1, &a, &b, &c, 1) == -1, "dgemm_mpfr prec=1 rejected");
        CHECK(ozaki_dgemm_mpfr(1, 1, 1, &a, &b, &c, 52) == -1, "dgemm_mpfr prec=52 rejected");
    }

    /* 4. ozaki_dgemm_blas_ref K=0 alpha=NaN/Inf must return -1 leaving C untouched. */
    {
        double c_keep = 42.0;
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   1, 1, 0, NAN, NULL, 1, NULL, 1, 0.0, &c_keep, 1,
                                   16, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 0) == -1,
              "dgemm_blas_ref K=0 alpha=NaN rejected");
        CHECK(c_keep == 42.0, "dgemm_blas_ref K=0 alpha=NaN left C untouched");
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   1, 1, 0, INFINITY, NULL, 1, NULL, 1, 0.0, &c_keep, 1,
                                   16, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 0) == -1,
              "dgemm_blas_ref K=0 alpha=Inf rejected");
        CHECK(c_keep == 42.0, "dgemm_blas_ref K=0 alpha=Inf left C untouched");
    }

    /* 5. ozaki_dgemm_blas_ref OZAKI_CRT_DF32 signed-zero underflow parity (P3-1 + C11 twin). */
    {
        double a1 = ldexp(1.0, -600), b1 = ldexp(1.0, -500), c1 = 99.0;
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   1, 1, 1, -2.0, &a1, 1, &b1, 1, 0.0, &c1, 1,
                                   16, OZAKI_SCALE_FAST, OZAKI_CRT_DF32,
                                   OZAKI_ENCODE_U32_BITOPS, 0) == 0,
              "DF32 +underflow * -2 rc=0");
        CHECK(c1 == 0.0 && signbit(c1), "DF32 +underflow * -2 preserves -0.0");

        double a2 = -1e-300, b2 = 1e-300, c2 = 99.0;
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   1, 1, 1, 2.0, &a2, 1, &b2, 1, 0.0, &c2, 1,
                                   16, OZAKI_SCALE_FAST, OZAKI_CRT_DF32,
                                   OZAKI_ENCODE_U32_BITOPS, 0) == 0,
              "DF32 -underflow * +2 rc=0");
        CHECK(c2 == 0.0 && signbit(c2), "DF32 -underflow * +2 preserves -0.0");

        double a0 = 0.0, b0 = 1.0, c0 = 99.0;
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   1, 1, 1, -2.0, &a0, 1, &b0, 1, 0.0, &c0, 1,
                                   16, OZAKI_SCALE_FAST, OZAKI_CRT_DF32,
                                   OZAKI_ENCODE_U32_BITOPS, 0) == 0,
              "DF32 exact zero * -2 rc=0");
        CHECK(c0 == 0.0 && !signbit(c0), "DF32 exact zero * -2 stays +0.0");
    }

    /* 6. Round-2: u64_shl_to_limbs rejects >= 384 bits (24 limbs) when out_mag_limbs != NULL. */
    {
        const uint16_t mods[2] = {256, 255};
        int8_t res[2] = {0, 0};
        uint16_t mag[OZAKI_MAX_LIMBS];
        int sign = -1, nlimbs = -1;

        /* 1e100 fits in 21 limbs (<= 24) and succeeds on both encoders */
        CHECK(ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(1e100), 0, 2, mods,
                                        res, &sign, mag, &nlimbs) == 0,
              "u32pair encode 1e100 with limbs succeeds");
        CHECK(sign == 0 && nlimbs == 21, "u32pair 1e100 expected 21 limbs, got %d", nlimbs);
        sign = -1; nlimbs = -1;
        CHECK(ozaki_native_f64_encode_elem(1e100, 0, 2, mods,
                                           res, &sign, mag, &nlimbs) == 0,
              "native_f64 encode 1e100 with limbs succeeds");
        CHECK(sign == 0 && nlimbs == 21, "native_f64 1e100 expected 21 limbs, got %d", nlimbs);

        /* Exact 384-bit max boundaries: 2^383 and (2^53-1)*2^331 fit in 24 limbs */
        const double max_fit_vals[2] = {
            ldexp(1.0, 383),
            ldexp((double)((1ULL << 53) - 1ULL), 331)
        };
        const uint16_t exp_top[2] = {0x8000U, 0xFFFFU};
        for (int vi = 0; vi < 2; vi++) {
            sign = -1; nlimbs = -1;
            memset(mag, 0, sizeof(mag));
            CHECK(ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(max_fit_vals[vi]), 0, 2, mods,
                                            res, &sign, mag, &nlimbs) == 0,
                  "u32pair max-fit[%d] succeeds", vi);
            CHECK(sign == 0 && nlimbs == OZAKI_MAX_LIMBS && mag[OZAKI_MAX_LIMBS - 1] == exp_top[vi],
                  "u32pair max-fit[%d] nlimbs=%d top=0x%x", vi, nlimbs,
                  nlimbs > 0 ? mag[nlimbs - 1] : 0U);

            sign = -1; nlimbs = -1;
            memset(mag, 0, sizeof(mag));
            CHECK(ozaki_native_f64_encode_elem(max_fit_vals[vi], 0, 2, mods,
                                               res, &sign, mag, &nlimbs) == 0,
                  "native_f64 max-fit[%d] succeeds", vi);
            CHECK(sign == 0 && nlimbs == OZAKI_MAX_LIMBS && mag[OZAKI_MAX_LIMBS - 1] == exp_top[vi],
                  "native_f64 max-fit[%d] nlimbs=%d top=0x%x", vi, nlimbs,
                  nlimbs > 0 ? mag[nlimbs - 1] : 0U);
        }

        /* 2^384, 1e122, 1e140 exceed 384 bits -> must return -1 when out_mag_limbs != NULL,
         * leave out_sign/out_mag_nlimbs untouched, and still succeed when out_mag_limbs == NULL. */
        const double over_vals[3] = {ldexp(1.0, 384), 1e122, 1e140};
        for (int vi = 0; vi < 3; vi++) {
            sign = 77; nlimbs = 88;
            CHECK(ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(over_vals[vi]), 0, 2, mods,
                                            res, &sign, mag, &nlimbs) == -1,
                  "u32pair overflow[%d] with limbs rejected", vi);
            CHECK(sign == 77 && nlimbs == 88,
                  "u32pair overflow[%d] left sign/nlimbs untouched (%d,%d)", vi, sign, nlimbs);

            sign = 77; nlimbs = 88;
            CHECK(ozaki_native_f64_encode_elem(over_vals[vi], 0, 2, mods,
                                               res, &sign, mag, &nlimbs) == -1,
                  "native_f64 overflow[%d] with limbs rejected", vi);
            CHECK(sign == 77 && nlimbs == 88,
                  "native_f64 overflow[%d] left sign/nlimbs untouched (%d,%d)", vi, sign, nlimbs);

            /* Residue-only encoding (out_mag_limbs == NULL) must continue to succeed */
            CHECK(ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(over_vals[vi]), 0, 2, mods,
                                            res, NULL, NULL, NULL) == 0,
                  "u32pair overflow[%d] residue-only succeeds", vi);
            CHECK(ozaki_native_f64_encode_elem(over_vals[vi], 0, 2, mods,
                                               res, NULL, NULL, NULL) == 0,
                  "native_f64 overflow[%d] residue-only succeeds", vi);
        }
    }

    /* 7. Round-2: Layer-2 trace overflow handling in run_ozaki_internal:
     *    - >24-limb element (1e122 with force_mu_zero=1) returns -1 leaving C untouched;
     *    - z_mag carry-out past 48 limbs (K=4, [2^383]*4 . [2^383]*4) returns -1 leaving C untouched;
     *    - abs_sum carry-out past 48 limbs (alternating signs) counts range violation & succeeds;
     *    - two_abs carry-out past 48 limbs (K=2, [2^383, -2^383] . [2^383, 2^383]) counts range violation. */
    {
        ozaki_moduli_table_t tbl;
        CHECK(ozaki_init_moduli_table(16, &tbl) == 0, "init s=16 table for trace overflow");

        /* 7a. Element overflow (1e122, force_mu_zero=1) on both encoders */
        ozaki_trace_t *tr1 = ozaki_trace_alloc(1, 1, 1, tbl.s);
        CHECK(tr1 != NULL, "trace alloc 1x1x1 for 1e122");
        if (tr1) {
            double a_ov = 1e122, b_ov = 1.0, c_guard = 123.5;
            const ozaki_encode_mode_t encs[2] = {OZAKI_ENCODE_U32_BITOPS, OZAKI_ENCODE_NATIVE_F64};
            for (int ei = 0; ei < 2; ei++) {
                c_guard = 123.5;
                int rc = ozaki_dgemm_custom_moduli(
                    1, 1, 1, &a_ov, &b_ov, &c_guard, &tbl,
                    OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, encs[ei], 0, 1, tr1);
                CHECK(rc == -1, "1e122 trace enc=%d must fail, got %d", (int)encs[ei], rc);
                CHECK(c_guard == 123.5, "1e122 trace enc=%d left C untouched", (int)encs[ei]);
            }
            ozaki_trace_free(tr1);
        }

        /* 7b. z_mag carry-out past 48 limbs: K=4, A=[2^383]*4, B=[2^383]*4 -> rc=-1, C untouched */
        ozaki_trace_t *tr4 = ozaki_trace_alloc(1, 1, 4, tbl.s);
        CHECK(tr4 != NULL, "trace alloc 1x1x4");
        if (tr4) {
            double v = ldexp(1.0, 383);
            double A_pos[4] = {v, v, v, v};
            double B_pos[4] = {v, v, v, v};
            double c_guard = -77.25;
            int rc = ozaki_dgemm_custom_moduli(
                1, 1, 4, A_pos, B_pos, &c_guard, &tbl,
                OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0, 1, tr4);
            CHECK(rc == -1, "z_mag 48-limb carry-out must return -1, got %d", rc);
            CHECK(c_guard == -77.25, "z_mag 48-limb carry-out left C untouched");

            /* 7c. abs_sum carry-out past 48 limbs with exact z_mag cancellation -> rc=0, range_violations=1 */
            double A_alt[4] = {v, -v, v, -v};
            double c_out = -99.0;
            rc = ozaki_dgemm_custom_moduli(
                1, 1, 4, A_alt, B_pos, &c_out, &tbl,
                OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0, 1, tr4);
            CHECK(rc == 0, "abs_sum 48-limb carry-out with cancellation rc=%d", rc);
            CHECK(tr4->range_violations == 1,
                  "abs_sum 48-limb carry-out must count range_violation (got %lld)",
                  (long long)tr4->range_violations);
            CHECK(tr4->C_layer2[0] == 0.0, "abs_sum cancellation Layer2 expected 0.0, got %g",
                  tr4->C_layer2[0]);
            ozaki_trace_free(tr4);
        }

        /* 7d. two_abs carry-out past 48 limbs: abs_sum=2^767 fits, 2*abs_sum=2^768 overflows */
        ozaki_trace_t *tr2 = ozaki_trace_alloc(1, 1, 2, tbl.s);
        CHECK(tr2 != NULL, "trace alloc 1x1x2");
        if (tr2) {
            double v = ldexp(1.0, 383);
            double A_two[2] = {v, -v};
            double B_two[2] = {v, v};
            double c_out = -55.0;
            int rc = ozaki_dgemm_custom_moduli(
                1, 1, 2, A_two, B_two, &c_out, &tbl,
                OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0, 1, tr2);
            CHECK(rc == 0, "two_abs 48-limb carry-out rc=%d", rc);
            CHECK(tr2->range_violations == 1,
                  "two_abs 48-limb carry-out must count range_violation (got %lld)",
                  (long long)tr2->range_violations);
            CHECK(tr2->C_layer2[0] == 0.0, "two_abs cancellation Layer2 expected 0.0, got %g",
                  tr2->C_layer2[0]);
            ozaki_trace_free(tr2);
        }
    }

    /* 8. Round-2: ozaki_dgemm_mpfr rejects C overlapping A or B (exact & partial) leaving C untouched. */
    if (ozaki_has_mpfr()) {
        double buf[8] = {1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5};
        double snap[8];
        memcpy(snap, buf, sizeof(snap));
        double B_disj[4] = {1.0, 0.0, 0.0, 1.0};

        /* C == A */
        CHECK(ozaki_dgemm_mpfr(2, 2, 2, buf, B_disj, buf, 512) == -1,
              "dgemm_mpfr C==A must fail");
        CHECK(memcmp(buf, snap, sizeof(snap)) == 0, "dgemm_mpfr C==A left C untouched");

        /* C == B */
        CHECK(ozaki_dgemm_mpfr(2, 2, 2, B_disj, buf, buf, 512) == -1,
              "dgemm_mpfr C==B must fail");
        CHECK(memcmp(buf, snap, sizeof(snap)) == 0, "dgemm_mpfr C==B left C untouched");

        /* Partial overlap: C = buf + 2 overlaps A = buf[0..3] */
        CHECK(ozaki_dgemm_mpfr(2, 2, 2, buf, B_disj, buf + 2, 512) == -1,
              "dgemm_mpfr partial C/A overlap must fail");
        CHECK(memcmp(buf, snap, sizeof(snap)) == 0, "dgemm_mpfr partial C/A overlap left buf untouched");

        /* Partial overlap: C = buf + 2 overlaps B = buf[0..3] */
        CHECK(ozaki_dgemm_mpfr(2, 2, 2, B_disj, buf, buf + 2, 512) == -1,
              "dgemm_mpfr partial C/B overlap must fail");
        CHECK(memcmp(buf, snap, sizeof(snap)) == 0, "dgemm_mpfr partial C/B overlap left buf untouched");

        /* Adjacent disjoint C = buf + 4 with A == B = buf[0..3] must succeed */
        CHECK(ozaki_dgemm_mpfr(2, 2, 2, buf, buf, buf + 4, 512) == 0,
              "dgemm_mpfr adjacent disjoint C with A==B must succeed");
        CHECK(buf[4] == 1.5 * 1.5 + 2.5 * 3.5 &&
              buf[5] == 1.5 * 2.5 + 2.5 * 4.5 &&
              buf[6] == 3.5 * 1.5 + 4.5 * 3.5 &&
              buf[7] == 3.5 * 2.5 + 4.5 * 4.5,
              "dgemm_mpfr adjacent disjoint A@A product mismatch");
    }

    /* 9. Round-2: ozaki_int8_gemm_kblock_test rejects modulus > 256 while accepting modulus == 256. */
    {
        ozaki_kblock_report_t rep;
        CHECK(ozaki_int8_gemm_kblock_test(100, 256, 32, 127, 127, &rep) == 0 &&
              rep.blocked_exact == 1,
              "kblock_test modulus=256 boundary succeeds");
        CHECK(ozaki_int8_gemm_kblock_test(100, 257, 32, 127, 127, &rep) == -1,
              "kblock_test modulus=257 rejected");
        CHECK(ozaki_int8_gemm_kblock_test(100, 1000, 32, 127, 127, &rep) == -1,
              "kblock_test modulus=1000 rejected");
        CHECK(ozaki_int8_gemm_kblock_test(100, 65535, 32, 127, 127, &rep) == -1,
              "kblock_test modulus=65535 rejected");
        CHECK(ozaki_int8_gemm_kblock_test(100, 1, 32, 127, 127, &rep) == -1,
              "kblock_test modulus=1 rejected");
    }
}

static void test_crt_reconstruction_extreme_shifts(void) {
    ozaki_moduli_table_t table;
    CHECK(ozaki_init_moduli_table(14, &table) == 0, "init table for extreme CRT shifts");
    uint8_t residues[14];
    const struct {
        int32_t mu;
        int32_t nu;
        int integer;
        double expected;
    } cases[] = {
        {INT32_MAX, INT32_MAX,  1,  0.0},
        {INT32_MAX, INT32_MAX, -1, -0.0},
        {INT32_MIN, INT32_MIN,  1,  INFINITY},
        {INT32_MIN, 0,        -1, -INFINITY},
        {INT32_MIN, INT32_MAX,  1,  2.0},
        {INT32_MIN, INT32_MIN,  0,  0.0},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        for (int t = 0; t < table.s; t++) {
            residues[t] = (uint8_t)(cases[i].integer < 0 ? table.m[t] - 1 : cases[i].integer);
        }
        double value = NAN;
        int rc = ozaki_reconstruct_from_rem(1, 1, residues, &cases[i].mu, &cases[i].nu,
                                            &table, OZAKI_CRT_LIMB16, &value);
        CHECK(rc == 0 && value == cases[i].expected && !!signbit(value) == !!signbit(cases[i].expected),
              "CRT extreme shift case %zu rc=%d expected=%a got=%a", i, rc, cases[i].expected, value);
    }
}

static void test_accu_workspace_bytes_estimator(void) {
    printf("[Test 11] CPU ACCU workspace estimator (stack <=512 vs heap >512 & overflow)...\n");
    CHECK(ozaki_compute_shifts_workspace_bytes(1, 65536, 1, OZAKI_SCALE_FAST) == 0u,
          "FAST workspace bytes should be 0");
    CHECK(ozaki_compute_shifts_workspace_bytes(0, 1, 1, OZAKI_SCALE_ACCU) == SIZE_MAX,
          "ACCU M=0 should return SIZE_MAX");
    CHECK(ozaki_compute_shifts_workspace_bytes(1, -1, 1, OZAKI_SCALE_ACCU) == SIZE_MAX,
          "ACCU N<0 should return SIZE_MAX");
    CHECK(ozaki_compute_shifts_workspace_bytes(1, 1, 0, OZAKI_SCALE_ACCU) == SIZE_MAX,
          "ACCU K=0 should return SIZE_MAX");

    /* Exact boundary checks across the 512 stack/heap threshold:
     * base = (M + N) * (K + 4) + M * N * 8
     * row_max heap (M > 512) = M * 8
     * col state heap (N > 512) = N * 32 */
    const struct {
        int M, N, K;
        size_t expected;
    } cases[] = {
        {1, 1, 1, ((size_t)1 + 1) * ((size_t)1 + 4) + (size_t)1 * 1 * 8},
        {512, 512, 1, ((size_t)512 + 512) * ((size_t)1 + 4) + (size_t)512 * 512 * 8},
        {513, 512, 1, ((size_t)513 + 512) * ((size_t)1 + 4) + (size_t)513 * 512 * 8 + (size_t)513 * 8},
        {512, 513, 1, ((size_t)512 + 513) * ((size_t)1 + 4) + (size_t)512 * 513 * 8 + (size_t)513 * 32},
        {513, 513, 1, ((size_t)513 + 513) * ((size_t)1 + 4) + (size_t)513 * 513 * 8 + (size_t)513 * 8 + (size_t)513 * 32},
        {1, 65536, 1, ((size_t)1 + 65536) * ((size_t)1 + 4) + (size_t)1 * 65536 * 8 + (size_t)65536 * 32},
        {65536, 1, 1, ((size_t)65536 + 1) * ((size_t)1 + 4) + (size_t)65536 * 1 * 8 + (size_t)65536 * 8},
        {1024, 1024, 64, ((size_t)1024 + 1024) * ((size_t)64 + 4) + (size_t)1024 * 1024 * 8 + (size_t)1024 * 8 + (size_t)1024 * 32},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        size_t got = ozaki_compute_shifts_workspace_bytes(
            cases[i].M, cases[i].N, cases[i].K, OZAKI_SCALE_ACCU);
        CHECK(got == cases[i].expected,
              "ACCU workspace case %zu (%dx%dx%d): got=%zu expected=%zu",
              i, cases[i].M, cases[i].N, cases[i].K, got, cases[i].expected);
    }

    /* Shared GPU-replay CPU heap estimator (ozaki_accu_replay_cpu_workspace_bytes):
     * stack <= 512 => 0 B; M > 512 => M * 4 B (i32) or M * 8 B (u64);
     * N > 512 => N * 32 B (ozaki_accu_col_state_t). */
    CHECK(OZAKI_ACCU_STACK_THRESHOLD == 512, "OZAKI_ACCU_STACK_THRESHOLD must be 512");
    CHECK(sizeof(ozaki_accu_col_state_t) == 32u, "ozaki_accu_col_state_t must be 32 B");
    CHECK(ozaki_accu_replay_cpu_workspace_bytes(0, 513, 0) == SIZE_MAX,
          "replay cpu bytes M=0 i32 must return SIZE_MAX");
    CHECK(ozaki_accu_replay_cpu_workspace_bytes(-1, 513, 1) == SIZE_MAX,
          "replay cpu bytes M<0 u64 must return SIZE_MAX");
    CHECK(ozaki_accu_replay_cpu_workspace_bytes(4, 0, 0) == SIZE_MAX,
          "replay cpu bytes N=0 i32 must return SIZE_MAX");
    CHECK(ozaki_accu_replay_cpu_workspace_bytes(4, -5, 1) == SIZE_MAX,
          "replay cpu bytes N<0 u64 must return SIZE_MAX");

    const struct {
        int M, N, is_u64;
        size_t expected;
    } replay_cases[] = {
        {4, 4, 0, 0u},
        {4, 4, 1, 0u},
        {4, 512, 0, 0u},
        {4, 512, 1, 0u},
        {512, 512, 0, 0u},
        {512, 512, 1, 0u},
        {4, 513, 0, (size_t)513 * 32u},
        {4, 513, 1, (size_t)513 * 32u},
        {513, 4, 0, (size_t)513 * 4u},
        {513, 4, 1, (size_t)513 * 8u},
        {513, 512, 0, (size_t)513 * 4u},
        {513, 512, 1, (size_t)513 * 8u},
        {512, 513, 0, (size_t)513 * 32u},
        {512, 513, 1, (size_t)513 * 32u},
        {513, 513, 0, (size_t)513 * 4u + (size_t)513 * 32u},
        {513, 513, 1, (size_t)513 * 8u + (size_t)513 * 32u},
    };
    for (size_t i = 0; i < sizeof(replay_cases) / sizeof(replay_cases[0]); i++) {
        size_t got = ozaki_accu_replay_cpu_workspace_bytes(
            replay_cases[i].M, replay_cases[i].N, replay_cases[i].is_u64);
        CHECK(got == replay_cases[i].expected,
              "replay cpu bytes case %zu (%dx%d u64=%d): got=%zu expected=%zu",
              i, replay_cases[i].M, replay_cases[i].N, replay_cases[i].is_u64,
              got, replay_cases[i].expected);
    }

    /* Overflow guards on size_t multiplication and addition. */
    CHECK(ozaki_accu_replay_cpu_workspace_bytes_sz(0u, 1u, 0) == SIZE_MAX,
          "replay_sz M=0 overflow/invalid");
    CHECK(ozaki_accu_replay_cpu_workspace_bytes_sz(1u, 0u, 1) == SIZE_MAX,
          "replay_sz N=0 overflow/invalid");
    CHECK(ozaki_accu_replay_cpu_workspace_bytes_sz(SIZE_MAX / sizeof(uint32_t) + 1u, 1u, 0) == SIZE_MAX,
          "replay_sz M*4 mul overflow");
    CHECK(ozaki_accu_replay_cpu_workspace_bytes_sz(SIZE_MAX / sizeof(uint64_t) + 1u, 1u, 1) == SIZE_MAX,
          "replay_sz M*8 mul overflow");
    CHECK(ozaki_accu_replay_cpu_workspace_bytes_sz(1u, SIZE_MAX / sizeof(ozaki_accu_col_state_t) + 1u, 0) == SIZE_MAX,
          "replay_sz N*32 mul overflow i32");
    CHECK(ozaki_accu_replay_cpu_workspace_bytes_sz(1u, SIZE_MAX / sizeof(ozaki_accu_col_state_t) + 1u, 1) == SIZE_MAX,
          "replay_sz N*32 mul overflow u64");
    CHECK(ozaki_accu_replay_cpu_workspace_bytes_sz(SIZE_MAX / sizeof(uint32_t), 513u, 0) == SIZE_MAX,
          "replay_sz M*4 + N*32 add overflow i32");
    CHECK(ozaki_accu_replay_cpu_workspace_bytes_sz(SIZE_MAX / sizeof(uint64_t), 513u, 1) == SIZE_MAX,
          "replay_sz M*8 + N*32 add overflow u64");
    CHECK(ozaki_accu_checked_add_size(SIZE_MAX, 1u) == SIZE_MAX,
          "checked_add SIZE_MAX+1 overflow");
    CHECK(ozaki_accu_checked_add_size(SIZE_MAX - 10u, 11u) == SIZE_MAX,
          "checked_add near-max overflow");
    CHECK(ozaki_accu_checked_add_size(8208u, 16416u) == 24624u,
          "checked_add 8208+16416");

    /* Smoke-test heap-allocated row/col reduction paths at the 513 boundary. */
    ozaki_moduli_table_t tbl;
    CHECK(ozaki_init_moduli_table(16, &tbl) == 0, "init s=16 table for ACCU heap boundary");
    double a1 = 1.0;
    double *b = (double *)calloc(513, sizeof(double));
    int32_t mu1 = 0;
    int32_t *nu = (int32_t *)calloc(513, sizeof(int32_t));
    CHECK(b != NULL && nu != NULL, "alloc heap boundary test buffers");
    if (b && nu) {
        for (int j = 0; j < 513; j++) b[j] = 1.0;
        CHECK(ozaki_compute_shifts_finite(1, 513, 1, &a1, b, &tbl, OZAKI_SCALE_ACCU, &mu1, nu) == 0,
              "ACCU heap N=513 shifts");
        CHECK(ozaki_compute_shifts_finite(513, 1, 1, b, &a1, &tbl, OZAKI_SCALE_ACCU, nu, &mu1) == 0,
              "ACCU heap M=513 shifts");
    }
    free(b);
    free(nu);
}

int main(void) {
    printf("=== Metal-Ozaki-FP64 Pure C11 Core Test Suite ===\n");
    printf("version=%s, mpfr=%d, openmp=%d\n", ozaki_version(), ozaki_has_mpfr(), ozaki_has_openmp());

    test_moduli_and_barrett();
    test_hand_calculated_example();
    test_missing_modulus_failure();
    test_k_overflow_boundary();
    test_bitops_roundtrip_and_rne();
    test_four_way_crt_floors();
    test_fixed_mod1_sparse_overlap();
    test_metrics_scaling_and_nonfinite();
    test_audit_regression_v1_regressions();
    test_crt_reconstruction_extreme_shifts();
    test_accu_workspace_bytes_estimator();

    if (g_failures == 0) {
        printf("ALL PURE C11 GOLDEN TESTS PASSED!\n");
        return 0;
    }
    fprintf(stderr, "FAILED %d assertions!\n", g_failures);
    return 1;
}
