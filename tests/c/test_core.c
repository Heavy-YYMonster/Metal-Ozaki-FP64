#pragma STDC FP_CONTRACT OFF
#include "ozaki.h"
#include "oracle/ozaki_oracle.h"
#include "../../csrc/ozaki_matrix_span.h"
#include "../../csrc/ozaki_scaling.h"
#include "../../csrc/ozaki_accu_layout.h"
#include "test_common.h"

#include <float.h>
#include <limits.h>
#include <math.h>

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

static ozaki_trace_t *new_trace(int m, int n, int k, int s) {
    ozaki_trace_t *tr = ozaki_trace_alloc(m, n, k, s);
    if (!tr) {
        fprintf(stderr, "Cannot allocate %dx%dx%d trace with s=%d\n", m, n, k, s);
        exit(EXIT_FAILURE);
    }
    return tr;
}

static void reference_product(int m, int n, int k, const double *a, const double *b, double *out) {
    if (ozaki_has_mpfr()) {
        CHECK(ozaki_dgemm_mpfr(m, n, k, a, b, out, 512) == 0,
              "MPFR failed for %dx%dx%d", m, n, k);
    } else {
        ref_dgemm_dd(m, n, k, a, b, out);
    }
}

static void test_moduli_and_barrett(void) {
    printf("Moduli table coprimality, inverses & Barrett reduction (s=2..24)...\n");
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
        for (size_t e = 0; e < COUNT_OF(edges); e++) {
            int32_t x = edges[e];
            uint8_t got = ozaki_barrett_mod_i32(x, m, recip);
            int64_t exact = (int64_t)x % (int64_t)m;
            if (exact < 0) exact += (int64_t)m;
            CHECK(got == (uint8_t)exact, "Barrett mismatch x=%d m=%u got=%u exp=%lld",
                  x, m, got, (long long)exact);
        }
    }
}

static void test_custom_moduli(void) {
    /* Scaled inputs [3,-1] and [9,3] have exact dot 24. Removing the last
     * modulus gives 24 mod 35 = -11 in the centered interval. */
    const double a[] = {1.5, -0.5}, b[] = {2.25, 0.75};
    const uint16_t mods[] = {5, 7, 11}, weights[] = {231, 330, 210};
    const struct { int s; ozaki_crt_mode_t crt; double expected; } cases[] = {
        {3, OZAKI_CRT_EXACT_INT, 3}, {3, OZAKI_CRT_LIMB16, 3}, {2, OZAKI_CRT_EXACT_INT, -1.375}
    };
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        int s = cases[i].s;
        ozaki_moduli_table_t table;
        CHECK(ozaki_init_custom_moduli_table(s, mods, &table) == 0, "init custom s=%d", s);
        CHECK(table.M_nlimbs == 1 && table.M_limbs[0] == (s == 3 ? 385 : 35),
              "modulus product s=%d got=%u", s, table.M_limbs[0]);
        ozaki_trace_t *tr = new_trace(1, 1, 2, s);
        tr->mu_A[0] = 1;
        tr->nu_B[0] = 2;
        double out = 0;
        int rc = ozaki_dgemm_custom_moduli(1, 1, 2, a, b, &out, &table, OZAKI_SCALE_FAST,
                                           cases[i].crt, OZAKI_ENCODE_U32_BITOPS, 65536, 1, tr);
        CHECK(rc == 0 && out == cases[i].expected, "s=%d crt=%d rc=%d got=%a expected=%a",
              s, cases[i].crt, rc, out, cases[i].expected);
        CHECK(tr->range_violations == (s == 2), "s=%d violations=%lld", s, (long long)tr->range_violations);
        if (s == 3) {
            for (int j = 0; j < s; ++j) {
                CHECK(table.Mi_yi_nlimbs[j] == 1 && table.Mi_yi_limbs[j][0] == weights[j],
                      "basis[%d]=%u expected %u", j, table.Mi_yi_limbs[j][0], weights[j]);
            }
            CHECK(tr->Z_exact_i64[0] == 24, "expected Z=24, got %lld", (long long)tr->Z_exact_i64[0]);
            const int8_t *am = tr->A_mod + 4, *bm = tr->B_mod + 4;
            CHECK(am[0] == 3 && am[1] == -1, "mod 11 A=(%d,%d)", am[0], am[1]);
            CHECK(bm[0] == -2 && bm[1] == 3, "mod 11 B=(%d,%d)", bm[0], bm[1]);
            int dot = am[0] * bm[0] + am[1] * bm[1];
            CHECK(dot == -9 && tr->C_rem[2] == 2, "mod 11 dot=%d residue=%u", dot, tr->C_rem[2]);
        }
        ozaki_trace_free(tr);
    }
}

static void test_k_overflow_boundary(void) {
    const uint16_t mods[] = {256, 255, 253, 191};
    /* Each (-128)*(-128) adds 2^14. At K=2^17 the unblocked sum wraps. */
    const struct { int k, block, overflow, wrapped; } cases[] = {
        {131071,  65536, 0, 2147467264},
        {131072,  65536, 1, INT32_MIN},
        {131073,  65536, 1, INT32_MIN + 16384},
        {131073, 140000, 1, INT32_MIN + 16384},
    };
    ozaki_kblock_report_t report = {0};
    for (size_t i = 0; i < COUNT_OF(mods); ++i) {
        for (size_t j = 0; j < COUNT_OF(cases); ++j) {
            int k = cases[j].k, block = cases[j].block;
            int rc = ozaki_int8_gemm_kblock_test(k, mods[i], block, -128, -128, &report);
            CHECK(rc == 0, "K=%d block=%d mod=%u rc=%d", k, block, mods[i], rc);
            CHECK(report.unblocked_overflow == cases[j].overflow && report.unblocked_val == cases[j].wrapped,
                  "K=%d mod=%u unblocked=%d overflow=%d", k, mods[i],
                  report.unblocked_val, report.unblocked_overflow);
            CHECK(report.blocked_exact == 1, "K=%d block=%d mod=%u residue=%u expected=%u",
                  k, block, mods[i], report.blocked_res, report.exact_res);
        }
    }
    CHECK(ozaki_int8_gemm_kblock_test(100, 256, 32, 127, 127, &report) == 0 &&
          report.blocked_exact == 1, "modulus=256 boundary");
    const uint16_t invalid[] = {257, 1000, 65535, 1};
    for (size_t i = 0; i < COUNT_OF(invalid); ++i) {
        CHECK(ozaki_int8_gemm_kblock_test(100, invalid[i], 32, 127, 127, &report) == -1,
              "accepted invalid modulus=%u", invalid[i]);
    }

    enum { K = 131073 };
    double *a = test_calloc(K, sizeof(*a)), *b = test_calloc(K, sizeof(*b));
    ozaki_generate_matrix(1, K, OZAKI_DIST_UNIFORM, 0.0, 42, a);
    ozaki_generate_matrix(K, 1, OZAKI_DIST_UNIFORM, 0.0, 43, b);
    double truth = 0, normal = 0, clamped = 0;
    reference_product(1, 1, K, a, b, &truth);
    if (ozaki_has_mpfr()) {
        double low = 0;
        CHECK(ozaki_dgemm_mpfr(1, 1, K, a, b, &low, 256) == 0 &&
              f64_bits(low) == f64_bits(truth), "MPFR 256 and 512 differ at K=%d", K);
    }
    const int blocks[] = {65536, 140000};
    for (size_t i = 0; i < COUNT_OF(blocks); ++i) {
        CHECK(ozaki_dgemm_ref(1, 1, K, a, b, i == 0 ? &normal : &clamped, 16,
                              OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS,
                              blocks[i], NULL) == 0, "K=%d block=%d", K, blocks[i]);
    }
    ozaki_metrics_t met;
    ozaki_compute_metrics(1, 1, K, a, b, &normal, &truth, &met);
    CHECK(met.err_elem < 1e-15, "K=%d end-to-end err_elem=%g", K, met.err_elem);
    ozaki_compute_metrics(1, 1, K, a, b, &clamped, &normal, &met);
    CHECK(met.max_ulp_diff == 0, "K=%d clamped ULP=%llu", K, (unsigned long long)met.max_ulp_diff);
    free(a);
    free(b);
}

static void test_bitops_roundtrip(void) {
    puts("Checking binary64 encoding and multi-limb RNE");
    double specials[] = {
        0.0, -0.0, 1.0, -1.0, 3.141592653589793, -2.718281828459045,
        DBL_MAX, -DBL_MAX, DBL_MIN, -DBL_MIN, DBL_TRUE_MIN, -DBL_TRUE_MIN,
        ldexp(1.0, -1050), -ldexp(1.25, -1045), INFINITY, -INFINITY
    };
    for (size_t i = 0; i < COUNT_OF(specials); i++) {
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

    const int shifts[] = {-60, -10, 0, 15, 53, 88};
    for (size_t si = 0; si < COUNT_OF(shifts); si++) {
        for (int idx = 0; idx < 200; idx++) {
            int8_t r_u32[24] = {0}, r_nat[24] = {0};
            uint16_t l_u32[OZAKI_MAX_LIMBS], l_nat[OZAKI_MAX_LIMBS];
            int nl_u32 = 0, nl_nat = 0, sg_u32 = 0, sg_nat = 0;
            int rc1 = ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(enc_vals[idx]), shifts[si],
                                                24, tbl.m, r_u32, &sg_u32, l_u32, &nl_u32);
            int rc2 = ozaki_native_f64_encode_elem(enc_vals[idx], shifts[si],
                                                   24, tbl.m, r_nat, &sg_nat, l_nat, &nl_nat);
            CHECK(rc1 == 0 && rc2 == 0, "encode failed idx=%d shift=%d", idx, shifts[si]);
            CHECK(sg_u32 == sg_nat && nl_u32 == nl_nat && nl_u32 >= 0 && nl_u32 <= OZAKI_MAX_LIMBS,
                  "sign/nlimbs mismatch idx=%d sh=%d", idx, shifts[si]);
            CHECK(memcmp(r_u32, r_nat, sizeof(r_u32)) == 0, "residue mismatch idx=%d sh=%d", idx, shifts[si]);
            if (nl_u32 == nl_nat && nl_u32 > 0 && nl_u32 <= OZAKI_MAX_LIMBS) {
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
}

static void test_limb_rounding(void) {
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
    for (size_t i = 0; i < COUNT_OF(boundary_cases); i++) {
        ozaki_u32pair_t got = ozaki_limbs_to_f64_rne(
            boundary_cases[i].sign, boundary_cases[i].limbs, boundary_cases[i].nlimbs,
            boundary_cases[i].scale);
        uint64_t actual = ((uint64_t)got.hi << 32) | got.lo;
        CHECK(actual == boundary_cases[i].want, "boundary %zu: got=0x%016llx want=0x%016llx",
              i, (unsigned long long)actual, (unsigned long long)boundary_cases[i].want);
    }

#ifdef OZAKI_HAVE_MPFR
    /* Exact zero, even and odd ties, sticky bits across limbs, subnormal
     * rounding and overflow. Bit 64 is the halfway bit when the MSB is 117. */
    const struct {
        int sign, count, scale;
        uint16_t limbs[12];
    } cases[] = {
        {0, 1, 0, {0}},
        {0, 4, 0, {1, 0, 0, 0x20}},
        {0, 4, 0, {3, 0, 0, 0x20}},
        {1, 4, 0, {1, 0, 0, 0x20}},
        {0, 5, -10, {1, 0, 0, 0, 1}},
        {0, 8, -64, {[3] = 0x8000, [7] = 0x20}},
        {0, 8, -64, {1, [3] = 0x8000, [7] = 0x20}},
        {0, 8, -64, {[4] = 1, [7] = 0x20}},
        {0, 8, -64, {1, [4] = 1, [7] = 0x20}},
        {0, 12, -120, {0xffff, 0xffff, 0xffff, 0xffff, [11] = 0x1000}},
        {0, 1, -1075, {1}},
        {0, 2, -1091, {1, 1}},
        {1, 2, -1091, {1, 1}},
        {0, 4, -1075, {0xffff, 0xffff, 0xffff, 0x1f}},
        {0, 4, 970, {0xffff, 0xffff, 0xffff, 0x3f}},
    };
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        ozaki_u32pair_t got = ozaki_limbs_to_f64_rne(
            cases[i].sign, cases[i].limbs, cases[i].count, cases[i].scale);
        double expected = mpfr_limb_reference(
            cases[i].sign, cases[i].limbs, cases[i].count, cases[i].scale, 1.0);
        ozaki_u32pair_t want = ozaki_f64_to_u32pair(expected);
        CHECK(got.lo == want.lo && got.hi == want.hi &&
              f64_bits(ozaki_u32pair_to_f64(got)) == f64_bits(expected),
              "RNE case=%zu got=0x%08x%08x expected=%a", i, got.hi, got.lo, expected);
    }
#endif
}

static void check_crt_accuracy(int M, int N, int K, const double *a, const double *b, const double *truth,
                               int s, ozaki_scale_mode_t scale) {
    const char *label = scale == OZAKI_SCALE_FAST ? "uniform" : "cancellation";
    double *exact = test_calloc((size_t)M * N, sizeof(*exact));
    double *limb = test_calloc((size_t)M * N, sizeof(*limb));
    ozaki_trace_t *tr = new_trace(M, N, K, s);
    CHECK(ozaki_dgemm_ref(M, N, K, a, b, exact, s, scale, OZAKI_CRT_EXACT_INT,
                          OZAKI_ENCODE_U32_BITOPS, 65536, tr) == 0, "%s exact s=%d", label, s);
    CHECK(tr->range_violations == 0, "%s s=%d violations=%lld", label, s, (long long)tr->range_violations);
    CHECK(ozaki_dgemm_ref(M, N, K, a, b, limb, s, scale, OZAKI_CRT_LIMB16,
                          OZAKI_ENCODE_U32_BITOPS, 65536, NULL) == 0, "%s limb16 s=%d", label, s);

    ozaki_metrics_t met;
    ozaki_compute_metrics(M, N, K, a, b, exact, tr->C_layer2, &met);
    CHECK(met.max_ulp_diff == 0, "%s s=%d layer 2 vs exact ULP=%llu",
          label, s, (unsigned long long)met.max_ulp_diff);
    ozaki_compute_metrics(M, N, K, a, b, limb, exact, &met);
    CHECK(met.max_ulp_diff == 0, "%s s=%d limb16 vs exact ULP=%llu",
          label, s, (unsigned long long)met.max_ulp_diff);
    ozaki_compute_metrics(M, N, K, a, b, limb, truth, &met);
    printf("  %s s=%d LIMB16 err_elem=%.2e\n", label, s, met.err_elem);
    CHECK(isfinite(met.err_elem) && (s < 16 || met.err_elem <= 1e-15),
          "%s s=%d err_elem=%.3e", label, s, met.err_elem);
    ozaki_trace_free(tr);
    free(exact);
    free(limb);
}

static void test_crt_accuracy(void) {
    enum { M = 24, N = 24, K = 24 };
    double A[M * K], B[K * N], truth[M * N] = {0};
    ozaki_generate_matrix(M, K, OZAKI_DIST_UNIFORM, 0, 101, A);
    ozaki_generate_matrix(K, N, OZAKI_DIST_UNIFORM, 0, 202, B);
    reference_product(M, N, K, A, B, truth);
    const int moduli[] = {14, 16, 20, 24};
    for (size_t i = 0; i < COUNT_OF(moduli); ++i) {
        check_crt_accuracy(M, N, K, A, B, truth, moduli[i], OZAKI_SCALE_FAST);
    }
    ozaki_generate_cancel_pair(M, N, K, 1e-12, 777, A, B);
    reference_product(M, N, K, A, B, truth);
    check_crt_accuracy(M, N, K, A, B, truth, 24, OZAKI_SCALE_ACCU);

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
}

static void test_sparse_overlap(void) {
    printf("Sparse overlap in ACCU scaling...\n");
    static const struct { int s, exponent; } cases[] = {{10, -35}, {14, -50}, {16, -50}};
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        int s = cases[i].s;
        double t = ldexp(1.0, cases[i].exponent);
        const double a[3] = {1.0, t, 0.0}, b[3] = {0.0, t, 1.0};
        const double exact = ldexp(1.0, 2 * cases[i].exponent);
        ozaki_trace_t *tr = new_trace(1, 1, 3, s);
        double ref = 0.0, limb = 0.0;
        CHECK(ozaki_dgemm_ref(1, 1, 3, a, b, &ref, s, OZAKI_SCALE_ACCU, OZAKI_CRT_EXACT_INT,
                              OZAKI_ENCODE_U32_BITOPS, 65536, tr) == 0, "sparse exact failed");
        CHECK(tr->range_violations == 0, "sparse range violation at s=%d", s);
        CHECK(ozaki_dgemm_ref(1, 1, 3, a, b, &limb, s, OZAKI_SCALE_ACCU, OZAKI_CRT_LIMB16,
                              OZAKI_ENCODE_U32_BITOPS, 65536, NULL) == 0, "sparse limb16 failed");
        ozaki_metrics_t m;
        ozaki_compute_metrics(1, 1, 3, a, b, &limb, &exact, &m);
        CHECK(ref == exact && m.max_ulp_diff == 0ULL, "sparse s=%d ref=%a limb=%a expected %a",
              s, ref, limb, exact);
        ozaki_trace_free(tr);
    }
}

static ozaki_metrics_t scalar_metrics(double a, double b, double actual, double expected) {
    ozaki_metrics_t metrics;
    ozaki_compute_metrics(1, 1, 1, &a, &b, &actual, &expected, &metrics);
    return metrics;
}

static void test_metrics(void) {
    for (int e = -600; e <= 600; e += 1200) {
        double a = ldexp(1.0, e);
        ozaki_metrics_t m = scalar_metrics(a, 1, a + ldexp(1.0, e - 52), a);
        CHECK(m.err_norm > 0.9 * DBL_EPSILON && m.err_norm < 1.1 * DBL_EPSILON,
              "2^%d relative Frobenius error=%g", e, m.err_norm);
    }
    ozaki_metrics_t m = scalar_metrics(1, 1, NAN, 1);
    CHECK(isnan(m.err_elem) && isnan(m.err_norm) && isnan(m.max_abs_err) && m.max_ulp_diff == UINT64_MAX,
          "NaN metrics");
    m = scalar_metrics(1, 1, INFINITY, INFINITY);
    CHECK(m.max_abs_err == 0 && m.err_norm == 0 && m.max_ulp_diff == 0, "matching infinities");
    m = scalar_metrics(1, 1, INFINITY, -INFINITY);
    CHECK(isinf(m.max_abs_err) && isinf(m.err_norm) && m.max_ulp_diff == UINT64_MAX, "opposite infinities");
    m = scalar_metrics(1, 1, 0x1p1023, -0x1p1023);
    CHECK(m.max_ulp_diff == 18428729675200069632ULL, "+/-2^1023 ULP=%llu", (unsigned long long)m.max_ulp_diff);
    m = scalar_metrics(1, 1, 0.0, -0.0);
    CHECK(m.max_ulp_diff == 0, "signed zero ULP=%llu", (unsigned long long)m.max_ulp_diff);
    m = scalar_metrics(0, 1, 2, 0);
    CHECK(m.zero_denom_count == 1 && m.zero_denom_max_abs_err == 2, "zero denominator accounting");

    /* Keep the true denominator nonzero even if a single product would
     * underflow, and avoid overflow in a subtraction or a sum of magnitudes. */
    const double x = 0x1p1023, a = 0x1p-600, b = 0x1p-475;
    const struct {
        const char *label;
        int k;
        double A[2], B[2], actual, ref, error;
    } cases[] = {
        {"cancellation", 2, {x, x}, {1, -1}, x, 0, 0.5},
        {"scaled cancellation", 2, {x, x}, {2, -2}, x, 0, 0.25},
        {"underflow", 1, {a}, {b}, DBL_TRUE_MIN, 0, 2},
        {"two underflows", 2, {a, a}, {b, b}, DBL_TRUE_MIN, 0, 1},
        {"subtraction", 1, {DBL_MAX}, {1}, -DBL_MAX, DBL_MAX, 2},
    };
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        ozaki_compute_metrics(1, 1, cases[i].k, cases[i].A, cases[i].B,
                              &cases[i].actual, &cases[i].ref, &m);
        CHECK(m.zero_denom_count == 0 && m.err_elem == cases[i].error && m.err_norm == cases[i].error,
              "%s zeros=%llu elem=%g norm=%g", cases[i].label,
              (unsigned long long)m.zero_denom_count, m.err_elem, m.err_norm);
    }
    const double y[] = {0x1p-1024, 0x1p-1024}, one = 1, actual[] = {1, 0};
    double expected = ldexp(1.0 / sqrt(2.0), 1024);
    ozaki_compute_metrics(2, 1, 1, y, &one, actual, y, &m);
    CHECK(isfinite(m.err_norm) && fabs(m.err_norm - expected) / expected < 1e-12,
          "scale ratio=%g expected=%g", m.err_norm, expected);
}

static void test_scaling_inputs(void) {
    const double invalid[] = {NAN, INFINITY, -INFINITY};
    const ozaki_scale_mode_t scales[] = {OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU};
    ozaki_moduli_table_t tbl14;
    CHECK(ozaki_init_moduli_table(14, &tbl14) == 0, "init s=14 failed");
    for (size_t i = 0; i < COUNT_OF(invalid); ++i) {
        const double bad[] = {invalid[i], 1}, good[] = {1, 1};
        for (size_t j = 0; j < COUNT_OF(scales); ++j) {
            for (int side = 0; side < 2; ++side) {
                const double *a = side ? good : bad, *b = side ? bad : good;
                double c = 42;
                int32_t mu = 0, nu = 0;
                int rc = ozaki_dgemm_ref(1, 1, 2, a, b, &c, 14, scales[j], OZAKI_CRT_LIMB16,
                                         OZAKI_ENCODE_U32_BITOPS, 65536, NULL);
                CHECK(rc != 0 && c == 42, "non-finite %c=%g scale=%d rc=%d C=%a",
                      side ? 'B' : 'A', invalid[i], scales[j], rc, c);
                CHECK(ozaki_compute_shifts(1, 1, 2, a, b, &tbl14, scales[j], &mu, &nu) != 0,
                      "accepted shifts for %c=%g scale=%d", side ? 'B' : 'A', invalid[i], scales[j]);
            }
        }
    }
    const uint16_t bad_hi[] = {257, 3}, bad_lo[] = {1, 3};
    ozaki_moduli_table_t table;
    CHECK(ozaki_init_custom_moduli_table(2, bad_hi, &table) != 0, "modulus 257 must be rejected");
    CHECK(ozaki_init_custom_moduli_table(2, bad_lo, &table) != 0, "modulus 1 must be rejected");

    /* Coarse values are [128,1] and [0,64]. The positive minimum subnormal
     * must round upward even when direct ldexp would underflow. */
    const double a[] = {DBL_MAX, DBL_TRUE_MIN};
    const double b[] = {0.0, 1.0};
    const uint16_t mods[] = {5, 7};
    int32_t mu = 0, nu = 0;
    CHECK(ozaki_init_custom_moduli_table(2, mods, &table) == 0, "ACCU max span table");
    CHECK(ozaki_compute_shifts(1, 1, 2, a, b, &table, OZAKI_SCALE_ACCU, &mu, &nu) == 0,
          "ACCU max span shifts");
    CHECK(mu == -1018 && nu == 5, "ACCU max span expected (-1018,5), got (%d,%d)", mu, nu);
}

static void test_invalid_inputs(void) {
    const struct { int m, n, k, s; } invalid[] = {
        {0, 1, 1, 16}, {1, -1, 1, 16}, {1, 1, 0, 16}, {1, 1, 1, 0}, {1, 1, 1, 25}
    };
    for (size_t i = 0; i < COUNT_OF(invalid); ++i) {
        ozaki_trace_t *tr = ozaki_trace_alloc(invalid[i].m, invalid[i].n, invalid[i].k, invalid[i].s);
        CHECK(tr == NULL, "trace accepted %dx%dx%d s=%d", invalid[i].m, invalid[i].n,
              invalid[i].k, invalid[i].s);
        if (tr) ozaki_trace_free(tr);
    }

    double A4[4] = {1, 2, 3, 4}, B4[4] = {5, 6, 7, 8}, C4[4] = {0};
    ozaki_trace_t *small = new_trace(1, 1, 1, 16);
    const struct {
        ozaki_crt_mode_t crt;
        ozaki_encode_mode_t enc;
        int block;
        ozaki_trace_t *trace;
    } cases[] = {
        {OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 65536, small},
        {99, OZAKI_ENCODE_U32_BITOPS, 65536, NULL},
        {OZAKI_CRT_LIMB16, 99, 65536, NULL},
        {OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, -1, NULL}
    };
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        CHECK(ozaki_dgemm_ref(2, 2, 2, A4, B4, C4, 16, OZAKI_SCALE_FAST, cases[i].crt,
                              cases[i].enc, cases[i].block, cases[i].trace) == -1,
              "accepted invalid crt=%d enc=%d block=%d mismatched trace=%d",
              cases[i].crt, cases[i].enc, cases[i].block, cases[i].trace != NULL);
    }
    ozaki_trace_free(small);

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

static void test_real_mpfr(void) {
    const double a[] = {0x1p600, 1, -0x1p600}, b[] = {1, 1, 1};
    double c = 0;
    CHECK(ozaki_dgemm_mpfr(1, 1, 3, a, b, &c, 512) == 0 && c == 1,
          "MPFR lost wide-span cancellation, expected 1 got %a", c);

    const int invalid[] = {-1, 1, 52};
    const double two = 2, three = 3;
    for (size_t i = 0; i < COUNT_OF(invalid); ++i) {
        CHECK(ozaki_dgemm_mpfr(1, 1, 1, &two, &three, &c, invalid[i]) == -1,
              "MPFR accepted precision=%d", invalid[i]);
    }

    double buf[8] = {1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5}, snapshot[8];
    const double identity[] = {1, 0, 0, 1};
    memcpy(snapshot, buf, sizeof(buf));
    for (int offset = 0; offset <= 2; offset += 2) {
        for (int side = 0; side < 2; ++side) {
            int rc = ozaki_dgemm_mpfr(2, 2, 2, side ? identity : buf, side ? buf : identity,
                                      buf + offset, 512);
            CHECK(rc == -1 && memcmp(buf, snapshot, sizeof(buf)) == 0,
                  "MPFR C/%c overlap offset=%d rc=%d", side ? 'B' : 'A', offset, rc);
        }
    }
    CHECK(ozaki_dgemm_mpfr(2, 2, 2, buf, buf, buf + 4, 512) == 0, "adjacent output rejected");
    const double product[] = {11, 15, 21, 29};
    for (size_t i = 0; i < COUNT_OF(product); ++i) {
        CHECK(buf[4 + i] == product[i], "adjacent A@A[%zu]=%a expected=%a", i, buf[4 + i], product[i]);
    }
}

static void test_real_signed_zero(void) {
    const double invalid[] = {NAN, INFINITY};
    for (size_t i = 0; i < COUNT_OF(invalid); ++i) {
        double c = 42;
        int rc = ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                      1, 1, 0, invalid[i], NULL, 1, NULL, 1, 0, &c, 1,
                                      16, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0);
        CHECK(rc == -1 && c == 42, "K=0 alpha=%g rc=%d C=%a", invalid[i], rc, c);
    }

    /* A nonzero product that underflows keeps its sign. An exact zero is positive. */
    const struct { double a, b, alpha, expected; } cases[] = {
        {0x1p-600, 0x1p-500, -2, -0.0}, {-1e-300, 1e-300, 2, -0.0}, {0, 1, -2, 0.0}
    };
    for (int mode = OZAKI_CRT_EXACT_INT; mode <= OZAKI_CRT_LIMB16; ++mode) {
        for (size_t i = 0; i < COUNT_OF(cases); ++i) {
            double c = 99;
            int rc = ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                          1, 1, 1, cases[i].alpha, &cases[i].a, 1, &cases[i].b, 1,
                                          0, &c, 1, 16, OZAKI_SCALE_FAST, mode, OZAKI_ENCODE_U32_BITOPS, 0);
            CHECK(rc == 0 && f64_bits(c) == f64_bits(cases[i].expected),
                  "crt=%d case=%zu rc=%d C=%a expected=%a", mode, i, rc, c, cases[i].expected);
        }
    }
}

static int encode_element(ozaki_encode_mode_t mode, double x, int *sign, uint16_t *mag, int *count) {
    const uint16_t mods[] = {256, 255};
    int8_t residues[2];
    if (mode == OZAKI_ENCODE_U32_BITOPS) {
        return ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(x), 0, 2, mods, residues, sign, mag, count);
    }
    return ozaki_native_f64_encode_elem(x, 0, 2, mods, residues, sign, mag, count);
}

static void test_encoder_capacity(void) {
    const struct { double x; int count; uint16_t top; } fits[] = {
        {1e100, 21, 0x1249},
        {0x1p383, 24, 0x8000},
        {0x1.fffffffffffffp383, 24, 0xffff},
    };
    const double too_wide[] = {0x1p384, 1e122, 1e140};
    const ozaki_encode_mode_t encoders[] = {OZAKI_ENCODE_U32_BITOPS, OZAKI_ENCODE_NATIVE_F64};
    for (size_t i = 0; i < COUNT_OF(encoders); ++i) {
        ozaki_encode_mode_t mode = encoders[i];
        for (size_t j = 0; j < COUNT_OF(fits); ++j) {
            int sign = -1, count = -1;
            uint16_t mag[OZAKI_MAX_LIMBS] = {0};
            int rc = encode_element(mode, fits[j].x, &sign, mag, &count);
            CHECK(rc == 0 && sign == 0 && count == fits[j].count,
                  "mode=%d x=%a rc=%d sign=%d count=%d", mode, fits[j].x, rc, sign, count);
            uint16_t top = mag[fits[j].count - 1];
            CHECK(top == fits[j].top, "mode=%d x=%a top=0x%x", mode, fits[j].x, top);
        }
        for (size_t j = 0; j < COUNT_OF(too_wide); ++j) {
            int sign = 77, count = 88;
            uint16_t mag[OZAKI_MAX_LIMBS];
            double x = too_wide[j];
            int rc = encode_element(mode, x, &sign, mag, &count);
            CHECK(rc == -1 && sign == 77 && count == 88,
                  "mode=%d overflow x=%a rc=%d sign=%d count=%d", mode, x, rc, sign, count);
            CHECK(encode_element(mode, x, NULL, NULL, NULL) == 0,
                  "mode=%d residue-only x=%a", mode, x);
        }
    }
}

static void test_trace_capacity(void) {
    /* Distinguish a product that exceeds the 48-limb representation
     * from cancellation whose absolute sum alone overflows. */
    const double v = 0x1p383;
    const struct {
        const char *label;
        int k;
        double a[4], b[4], initial;
        ozaki_encode_mode_t encoder;
        int expected_rc;
    } cases[] = {
        {"25+ limb input", 1, {1e122}, {1}, 123.5, OZAKI_ENCODE_U32_BITOPS, -1},
        {"25+ limb input", 1, {1e122}, {1}, 123.5, OZAKI_ENCODE_NATIVE_F64, -1},
        {"dot carry", 4, {v, v, v, v}, {v, v, v, v}, -77.25, OZAKI_ENCODE_U32_BITOPS, -1},
        {"absolute sum carry", 4, {v, -v, v, -v}, {v, v, v, v}, -99, OZAKI_ENCODE_U32_BITOPS, 0},
        {"doubled sum carry", 2, {v, -v}, {v, v}, -55, OZAKI_ENCODE_U32_BITOPS, 0},
        {"42-limb product", 1, {1e100}, {1e100}, 0, OZAKI_ENCODE_U32_BITOPS, 0},
    };
    ozaki_moduli_table_t tbl;
    CHECK(ozaki_init_moduli_table(16, &tbl) == 0, "init s=16 for trace");
    /* Reuse each shape to catch stale state after a failed trace. */
    ozaki_trace_t *tr = NULL;
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        int k = cases[i].k;
        if (!tr || tr->K != k) {
            if (tr) ozaki_trace_free(tr);
            tr = new_trace(1, 1, k, tbl.s);
            tr->mu_A[0] = tr->nu_B[0] = 0;
        }
        double c = cases[i].initial;
        int rc = ozaki_dgemm_custom_moduli(1, 1, k, cases[i].a, cases[i].b, &c, &tbl,
                                           OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, cases[i].encoder, 0, 1, tr);
        CHECK(rc == cases[i].expected_rc, "%s encoder=%d rc=%d", cases[i].label, cases[i].encoder, rc);
        if (cases[i].expected_rc != 0) {
            CHECK(c == cases[i].initial, "%s modified C to %a", cases[i].label, c);
        } else {
            CHECK(tr->range_violations == 1, "%s violations=%lld", cases[i].label,
                  (long long)tr->range_violations);
            if (k > 1) CHECK(tr->C_layer2[0] == 0, "%s Layer 2=%a", cases[i].label, tr->C_layer2[0]);
        }
    }
    ozaki_trace_free(tr);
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
    for (size_t i = 0; i < COUNT_OF(cases); i++) {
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
    printf("CPU ACCU workspace estimator (stack <=512 vs heap >512 & overflow)...\n");
    CHECK(ozaki_compute_shifts_workspace_bytes(1, 65536, 1, OZAKI_SCALE_FAST) == 0u,
          "FAST workspace bytes should be 0");
    CHECK(ozaki_compute_shifts_workspace_bytes(0, 1, 1, OZAKI_SCALE_ACCU) == SIZE_MAX,
          "ACCU M=0 should return SIZE_MAX");
    CHECK(ozaki_compute_shifts_workspace_bytes(1, -1, 1, OZAKI_SCALE_ACCU) == SIZE_MAX,
          "ACCU N<0 should return SIZE_MAX");
    CHECK(ozaki_compute_shifts_workspace_bytes(1, 1, 0, OZAKI_SCALE_ACCU) == SIZE_MAX,
          "ACCU K=0 should return SIZE_MAX");

    /* Expected heap extras are explicit so the oracle does not use the
     * production threshold to decide which side of 512 to test. */
    const struct { int m, n, k; size_t extra; } cases[] = {
        {1, 1, 1, 0}, {512, 512, 1, 0},
        {513, 512, 1, 513 * 8}, {512, 513, 1, 513 * 32}, {513, 513, 1, 513 * 40},
        {1, 65536, 1, 65536 * 32}, {65536, 1, 1, 65536 * 8}, {1024, 1024, 64, 1024 * 40},
    };
    for (size_t i = 0; i < COUNT_OF(cases); ++i) {
        int m = cases[i].m, n = cases[i].n, k = cases[i].k;
        size_t expected = (size_t)(m + n) * (k + 4) + (size_t)m * n * 8 + cases[i].extra;
        size_t got = ozaki_compute_shifts_workspace_bytes(m, n, k, OZAKI_SCALE_ACCU);
        CHECK(got == expected, "ACCU %dx%dx%d got=%zu expected=%zu", m, n, k, got, expected);
    }

    CHECK(OZAKI_ACCU_STACK_THRESHOLD == 512, "ACCU stack threshold");
    CHECK(sizeof(ozaki_accu_col_state_t) == 32, "ACCU column state size");
    const struct { int m, n; size_t i32, u64; } replay[] = {
        {0, 513, SIZE_MAX, SIZE_MAX}, {-1, 513, SIZE_MAX, SIZE_MAX},
        {4, 0, SIZE_MAX, SIZE_MAX}, {4, -5, SIZE_MAX, SIZE_MAX},
        {4, 4, 0, 0}, {4, 512, 0, 0}, {512, 512, 0, 0},
        {4, 513, 513 * 32, 513 * 32}, {513, 4, 513 * 4, 513 * 8},
        {513, 512, 513 * 4, 513 * 8}, {512, 513, 513 * 32, 513 * 32},
        {513, 513, 513 * 36, 513 * 40},
    };
    for (int wide = 0; wide < 2; ++wide) {
        for (size_t i = 0; i < COUNT_OF(replay); ++i) {
            size_t expected = wide ? replay[i].u64 : replay[i].i32;
            size_t got = ozaki_accu_replay_cpu_workspace_bytes(replay[i].m, replay[i].n, wide);
            CHECK(got == expected, "replay %dx%d u64=%d got=%zu expected=%zu",
                  replay[i].m, replay[i].n, wide, got, expected);
        }
        size_t max_rows = SIZE_MAX / (wide ? sizeof(uint64_t) : sizeof(uint32_t));
        size_t max_cols = SIZE_MAX / sizeof(ozaki_accu_col_state_t);
        CHECK(ozaki_accu_replay_cpu_workspace_bytes_sz(0, 1, wide) == SIZE_MAX, "M=0 u64=%d", wide);
        CHECK(ozaki_accu_replay_cpu_workspace_bytes_sz(1, 0, wide) == SIZE_MAX, "N=0 u64=%d", wide);
        CHECK(ozaki_accu_replay_cpu_workspace_bytes_sz(max_rows + 1, 1, wide) == SIZE_MAX,
              "replay row bytes overflow u64=%d", wide);
        CHECK(ozaki_accu_replay_cpu_workspace_bytes_sz(1, max_cols + 1, wide) == SIZE_MAX,
              "replay column bytes overflow u64=%d", wide);
        CHECK(ozaki_accu_replay_cpu_workspace_bytes_sz(max_rows, 513, wide) == SIZE_MAX,
              "replay addition overflow u64=%d", wide);
    }
    CHECK(ozaki_accu_checked_add_size(SIZE_MAX, 1u) == SIZE_MAX,
          "checked_add SIZE_MAX+1 overflow");
    CHECK(ozaki_accu_checked_add_size(SIZE_MAX - 10u, 11u) == SIZE_MAX,
          "checked_add near-max overflow");
    CHECK(ozaki_accu_checked_add_size(8208u, 16416u) == 24624u,
          "checked_add 8208+16416");

    /* Smoke-test heap-allocated row/col reduction paths at the 513 boundary. */
    ozaki_moduli_table_t tbl;
    CHECK(ozaki_init_moduli_table(16, &tbl) == 0, "init s=16 table for ACCU heap boundary");
    double a1 = 1, b[513];
    int32_t mu1 = 0, nu[513] = {0};
    for (int j = 0; j < 513; j++) b[j] = 1.0;
    CHECK(ozaki_compute_shifts_finite(1, 513, 1, &a1, b, &tbl, OZAKI_SCALE_ACCU, &mu1, nu) == 0,
          "ACCU heap N=513 shifts");
    CHECK(ozaki_compute_shifts_finite(513, 1, 1, b, &a1, &tbl, OZAKI_SCALE_ACCU, nu, &mu1) == 0,
          "ACCU heap M=513 shifts");
}

/* Independent byte masks cover padding, unequal strides and unaligned starts. */
static void test_active_matrix_slices(void) {
    struct shape { int count, width, ld; size_t span; uint64_t mask; } views[48];
    int n = 0;
    for (int count = 1; count <= 4; ++count) {
        for (int width = 1; width <= 3; ++width) {
            for (int ld = width; ld < width + 4; ++ld) {
                struct shape *v = &views[n++];
                *v = (struct shape){count, width, ld, 0, 0};
                for (int i = 0; i < count; ++i) {
                    for (int j = 0; j < width; ++j) v->mask |= UINT64_C(3) << (2 * (i * ld + j));
                }
                CHECK(ozaki_matrix_span_bytes(count, width, ld, 2, &v->span) &&
                      v->span == (size_t)(2 * ((count - 1) * ld + width)), "slice span");
            }
        }
    }
    unsigned char data[96];
    for (int i = 0; i < n; ++i) {
        const struct shape a = views[i];
        for (int j = 0; j < n; ++j) {
            const struct shape b = views[j];
            for (int offset = -42; offset <= 42; ++offset) {
                const int x = offset < 0 ? -offset : 0, y = offset > 0 ? offset : 0;
                const bool overlap = ((a.mask << x) & (b.mask << y)) != 0;
                CHECK(ozaki_matrices_overlap_strided(
                          data + x, a.count, a.width, a.ld, a.span,
                          data + y, b.count, b.width, b.ld, b.span, 2) == overlap,
                      "slice overlap views %d/%d offset %d", i, j, offset);
            }
        }
    }
    size_t span;
    CHECK(!ozaki_matrix_span_bytes(INT64_MAX, 1, INT64_MAX, 16, &span), "span overflow");
    CHECK(ozaki_matrix_span_bytes(1, 1, INT64_MAX, 16, &span) && span == 16, "unused ld");
    CHECK(ozaki_matrices_overlap_strided((void *)(UINTPTR_MAX - 3), 1, 1, 1, 8,
                                         data, 1, 1, 1, 8, 8), "address wrap");
}

int main(void) {
    puts("C11 numerical core");
    printf("version=%s, mpfr=%d, openmp=%d\n", ozaki_version(), ozaki_has_mpfr(), ozaki_has_openmp());

    test_active_matrix_slices();
    test_moduli_and_barrett();
    test_custom_moduli();
    test_k_overflow_boundary();
    test_bitops_roundtrip();
    test_limb_rounding();
    test_crt_accuracy();
    test_sparse_overlap();
    test_metrics();
    test_scaling_inputs();
    test_invalid_inputs();
    if (ozaki_has_mpfr()) test_real_mpfr();
    test_real_signed_zero();
    test_encoder_capacity();
    test_trace_capacity();
    test_crt_reconstruction_extreme_shifts();
    test_accu_workspace_bytes_estimator();
    return test_summary("test_core");
}
