#pragma STDC FP_CONTRACT OFF

#include "ozaki_zgemm.h"
#include "ozaki_metal.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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
    int v = (int)(rng_next(state) % 13ULL) - 6;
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

static void phys_dims(
    int order, int trans, int logical_r, int logical_c, int *out_outer, int *out_inner)
{
    int nt = (trans == OZAKI_NO_TRANS);
    if (order == OZAKI_ROW_MAJOR) {
        *out_outer = nt ? logical_r : logical_c;
        *out_inner = nt ? logical_c : logical_r;
    } else {
        *out_outer = nt ? logical_c : logical_r;
        *out_inner = nt ? logical_r : logical_c;
    }
}

static void fill_z_canary(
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

static void poison_z_active(
    ozaki_complex64_t *buf, int outer, int inner, int ld, ozaki_complex64_t canary)
{
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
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
            ozaki_complex64_t g = buf[(size_t)o * (size_t)ld + (size_t)i];
            if (f64_bits(g.re) != cr || f64_bits(g.im) != ci) {
                CHECK(0, "%s: padding canary modified at outer=%d inner=%d", label, o, i);
                return;
            }
        }
    }
}

static double max_rel_err_z(
    const ozaki_complex64_t *got, const ozaki_complex64_t *ref,
    int outer, int inner, int ld)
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
    return max_rel;
}

static int z_bit_equal_active(
    const ozaki_complex64_t *a, const ozaki_complex64_t *b,
    int outer, int inner, int ld)
{
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            size_t idx = (size_t)o * (size_t)ld + (size_t)i;
            if (f64_bits(a[idx].re) != f64_bits(b[idx].re) ||
                f64_bits(a[idx].im) != f64_bits(b[idx].im)) {
                return 0;
            }
        }
    }
    return 1;
}

static int z_value_exact_active(
    const ozaki_complex64_t *a, const ozaki_complex64_t *b,
    int outer, int inner, int ld)
{
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            size_t idx = (size_t)o * (size_t)ld + (size_t)i;
            if (a[idx].re != b[idx].re || a[idx].im != b[idx].im) {
                return 0;
            }
            if (a[idx].re != 0.0 && f64_bits(a[idx].re) != f64_bits(b[idx].re)) return 0;
            if (a[idx].im != 0.0 && f64_bits(a[idx].im) != f64_bits(b[idx].im)) return 0;
        }
    }
    return 1;
}

static void run_truth_zgemm(
    int order, int ta, int tb, int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc)
{
    if (ozaki_has_mpfr()) {
        int rc = ozaki_zgemm_mpfr(order, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, 512);
        CHECK(rc == 0, "ozaki_zgemm_mpfr failed rc=%d", rc);
    } else {
        int rc = ozaki_cpu_neon_zgemm(order, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        CHECK(rc == 0, "ozaki_cpu_neon_zgemm fallback failed rc=%d", rc);
    }
}

/* ============================================================================
 * Group 1: 2M (s=15,18,22) & 4M (s=14,16,24) x 9 Trans x 2 Orders x Alpha/Beta
 * ============================================================================ */

static void test_group1_layouts_and_precision(ozaki_metal_ctx_t *ctx) {
    printf("[Group 1] Metal ZGEMM 2M (s=15,18,22) & 4M (s=14,16,24) x 9 trans x 2 orders x alpha/beta...\n");

    const int orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
    const int trans[3]  = {OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_CONJ_TRANS};
    const ozaki_complex64_t alphas[5] = {
        {1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {2.0, -3.0}, {0.1, -0.3}
    };
    const ozaki_complex64_t betas[4] = {
        {0.0, 0.0}, {1.0, 0.0}, {-1.0, 0.0}, {0.5, -0.25}
    };
    const ozaki_complex64_t canary = {make_nan_canary(0x11111), make_nan_canary(0x22222)};

    uint64_t seed = 0x9876543210ABCDEFULL;
    const int M = 19, N = 17, K = 23;
    const int pad_a = 3, pad_b = 5, pad_c = 4;

    /* 1a. All 18 layouts (9 trans x 2 orders) with exact integers -> 0 ULP bit-exact on BOTH 2M & 4M */
    for (int oi = 0; oi < 2; oi++) {
        int order = orders[oi];
        for (int tai = 0; tai < 3; tai++) {
            for (int tbi = 0; tbi < 3; tbi++) {
                int ta = trans[tai], tb = trans[tbi];
                int ao, ai, bo, bi, co, ci;
                phys_dims(order, ta, M, K, &ao, &ai);
                phys_dims(order, tb, K, N, &bo, &bi);
                phys_dims(order, OZAKI_NO_TRANS, M, N, &co, &ci);
                int lda = ai + pad_a, ldb = bi + pad_b, ldc = ci + pad_c;

                size_t cbytes = (size_t)co * (size_t)ldc * sizeof(ozaki_complex64_t);
                ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)ao * (size_t)lda, sizeof(*A));
                ozaki_complex64_t *B = (ozaki_complex64_t *)calloc((size_t)bo * (size_t)ldb, sizeof(*B));
                ozaki_complex64_t *C0 = (ozaki_complex64_t *)calloc((size_t)co * (size_t)ldc, sizeof(*C0));
                ozaki_complex64_t *C_2m = (ozaki_complex64_t *)calloc((size_t)co * (size_t)ldc, sizeof(*C_2m));
                ozaki_complex64_t *C_4m = (ozaki_complex64_t *)calloc((size_t)co * (size_t)ldc, sizeof(*C_4m));
                ozaki_complex64_t *C_ref = (ozaki_complex64_t *)calloc((size_t)co * (size_t)ldc, sizeof(*C_ref));

                fill_z_canary(A, ao, ai, lda, &seed, 1, canary);
                fill_z_canary(B, bo, bi, ldb, &seed, 1, canary);
                fill_z_canary(C0, co, ci, ldc, &seed, 1, canary);

                ozaki_complex64_t alpha = alphas[(oi * 9 + tai * 3 + tbi) % 4];
                ozaki_complex64_t beta  = betas[(tai + tbi) % 4];
                if (beta.re == 0.0 && beta.im == 0.0) {
                    poison_z_active(C0, co, ci, ldc, canary);
                }

                memcpy(C_2m,  C0, cbytes);
                memcpy(C_4m,  C0, cbytes);
                memcpy(C_ref, C0, cbytes);

                ozaki_metal_zgemm_options_t opt2m;
                ozaki_zgemm_options_init(&opt2m);
                opt2m.s = 18;
                opt2m.backend = OZAKI_BACKEND_METAL;
                opt2m.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
                opt2m.scale_mode = ((oi + tai) % 2 == 0) ? OZAKI_SCALE_FAST : OZAKI_SCALE_ACCU;
                ozaki_metal_zgemm_info_t info2m;
                int rc2m = ozaki_metal_zgemm_blas(
                    ctx, order, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C_2m, ldc, &opt2m, &info2m);
                CHECK(rc2m == 0, "G1a 2M failed ord=%d ta=%d tb=%d rc=%d", order, ta, tb, rc2m);
                CHECK(info2m.actual_backend == OZAKI_BACKEND_METAL &&
                      info2m.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_2M &&
                      info2m.actual_s == 18 &&
                      info2m.precision_semantics == OZAKI_PRECISION_EMULATED_INT8,
                      "G1a 2M info mismatch");
                verify_z_canary(C_2m, co, ci, ldc, canary, "G1a 2M");

                ozaki_metal_zgemm_options_t opt4m;
                ozaki_zgemm_options_init(&opt4m);
                opt4m.s = 16;
                opt4m.backend = OZAKI_BACKEND_METAL;
                opt4m.zgemm_algo = OZAKI_ZGEMM_ALGO_4M;
                ozaki_metal_zgemm_info_t info4m;
                int rc4m = ozaki_metal_zgemm_blas(
                    ctx, order, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C_4m, ldc, &opt4m, &info4m);
                CHECK(rc4m == 0, "G1a 4M failed ord=%d ta=%d tb=%d rc=%d", order, ta, tb, rc4m);
                CHECK(info4m.actual_backend == OZAKI_BACKEND_METAL &&
                      info4m.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M &&
                      info4m.actual_s == 16,
                      "G1a 4M info mismatch");
                verify_z_canary(C_4m, co, ci, ldc, canary, "G1a 4M");

                run_truth_zgemm(order, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C_ref, ldc);
                /* Exact 0-ULP value match vs MPFR (note: Ozaki signed-zero contract emits +0.0
                 * for exact Z==0 while MPFR emits -0.0 for (-1)*(+0)); 2M & 4M match bit-exact. */
                CHECK(z_value_exact_active(C_2m, C_ref, co, ci, ldc),
                      "G1a 2M exact mismatch ord=%d ta=%d tb=%d", order, ta, tb);
                CHECK(z_value_exact_active(C_4m, C_ref, co, ci, ldc),
                      "G1a 4M exact mismatch ord=%d ta=%d tb=%d", order, ta, tb);
                CHECK(z_bit_equal_active(C_2m, C_4m, co, ci, ldc),
                      "G1a 2M vs 4M bit mismatch ord=%d ta=%d tb=%d", order, ta, tb);

                free(A); free(B); free(C0); free(C_2m); free(C_4m); free(C_ref);
            }
        }
    }

    /* 1b. Continuous inputs across 2M (s=15,18,22) & 4M (s=14,16,24) vs MPFR + swizzle parity */
    {
        const int M2 = 37, N2 = 35, K2 = 41;
        ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)M2 * K2, sizeof(*A));
        ozaki_complex64_t *B = (ozaki_complex64_t *)calloc((size_t)K2 * N2, sizeof(*B));
        ozaki_complex64_t *C0 = (ozaki_complex64_t *)calloc((size_t)M2 * N2, sizeof(*C0));
        ozaki_complex64_t *C_got = (ozaki_complex64_t *)calloc((size_t)M2 * N2, sizeof(*C_got));
        ozaki_complex64_t *C_ref = (ozaki_complex64_t *)calloc((size_t)M2 * N2, sizeof(*C_ref));
        ozaki_complex64_t *C_c11 = (ozaki_complex64_t *)calloc((size_t)M2 * N2, sizeof(*C_c11));

        fill_z_canary(A, M2, K2, K2, &seed, 0, canary);
        fill_z_canary(B, K2, N2, N2, &seed, 0, canary);
        fill_z_canary(C0, M2, N2, N2, &seed, 0, canary);

        ozaki_complex64_t alpha = {0.1, -0.3};
        ozaki_complex64_t beta  = {0.5, -0.25};
        memcpy(C_ref, C0, (size_t)M2 * N2 * sizeof(*C0));
        run_truth_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        M2, N2, K2, alpha, A, K2, B, N2, beta, C_ref, N2);

        const int s2m_vals[3] = {15, 18, 22};
        const double tol2m[3] = {5e-13, 1e-14, 1e-14};
        for (int si = 0; si < 3; si++) {
            memcpy(C_got, C0, (size_t)M2 * N2 * sizeof(*C0));
            ozaki_metal_zgemm_options_t opt;
            ozaki_zgemm_options_init(&opt);
            opt.s = s2m_vals[si];
            opt.backend = OZAKI_BACKEND_METAL;
            opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
            ozaki_metal_zgemm_info_t info;
            int rc = ozaki_metal_zgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M2, N2, K2, alpha, A, K2, B, N2, beta, C_got, N2, &opt, &info);
            CHECK(rc == 0 && info.actual_s == s2m_vals[si] &&
                  info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_2M,
                  "G1b 2M s=%d failed rc=%d", s2m_vals[si], rc);
            double rel = max_rel_err_z(C_got, C_ref, M2, N2, N2);
            CHECK(rel <= tol2m[si], "G1b 2M s=%d max_rel=%.3e > %.3e", s2m_vals[si], rel, tol2m[si]);

            /* Compare GPU 2M bit-exact against C11 ozaki_zgemm_ref */
            memcpy(C_c11, C0, (size_t)M2 * N2 * sizeof(*C0));
            int rc_c11 = ozaki_zgemm_ref(
                OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M2, N2, K2, alpha, A, K2, B, N2, beta, C_c11, N2,
                s2m_vals[si], OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 1024);
            CHECK(rc_c11 == 0, "G1b ozaki_zgemm_ref failed rc=%d", rc_c11);
            CHECK(z_bit_equal_active(C_got, C_c11, M2, N2, N2),
                  "G1b GPU 2M s=%d differs from C11 ozaki_zgemm_ref!", s2m_vals[si]);
        }

        const int s4m_vals[3] = {14, 16, 24};
        const double tol4m[3] = {5e-13, 1e-14, 1e-14};
        for (int si = 0; si < 3; si++) {
            memcpy(C_got, C0, (size_t)M2 * N2 * sizeof(*C0));
            ozaki_metal_zgemm_options_t opt;
            ozaki_zgemm_options_init(&opt);
            opt.s = s4m_vals[si];
            opt.backend = OZAKI_BACKEND_METAL;
            opt.zgemm_algo = OZAKI_ZGEMM_ALGO_4M;
            ozaki_metal_zgemm_info_t info;
            int rc = ozaki_metal_zgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M2, N2, K2, alpha, A, K2, B, N2, beta, C_got, N2, &opt, &info);
            CHECK(rc == 0 && info.actual_s == s4m_vals[si] &&
                  info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M,
                  "G1b 4M s=%d failed rc=%d", s4m_vals[si], rc);
            double rel = max_rel_err_z(C_got, C_ref, M2, N2, N2);
            CHECK(rel <= tol4m[si], "G1b 4M s=%d max_rel=%.3e > %.3e", s4m_vals[si], rel, tol4m[si]);
        }

        /* 1c. Swizzle parity (swizzle_log2 = 0 vs 2 vs 3) must be bit-exact */
        ozaki_complex64_t *C_sw0 = (ozaki_complex64_t *)calloc((size_t)M2 * N2, sizeof(*C_sw0));
        ozaki_complex64_t *C_sw2 = (ozaki_complex64_t *)calloc((size_t)M2 * N2, sizeof(*C_sw2));
        ozaki_complex64_t *C_sw3 = (ozaki_complex64_t *)calloc((size_t)M2 * N2, sizeof(*C_sw3));
        ozaki_metal_zgemm_options_t osw;
        ozaki_zgemm_options_init(&osw);
        osw.backend = OZAKI_BACKEND_METAL;
        osw.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        osw.s = 18;
        osw.tile_swizzle_log2 = 0;
        CHECK(ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     M2, N2, K2, alphas[0], A, K2, B, N2, betas[0], C_sw0, N2, &osw, NULL) == 0,
              "G1c sw=0 failed");
        osw.tile_swizzle_log2 = 2;
        CHECK(ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     M2, N2, K2, alphas[0], A, K2, B, N2, betas[0], C_sw2, N2, &osw, NULL) == 0,
              "G1c sw=2 failed");
        osw.tile_swizzle_log2 = 3;
        CHECK(ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     M2, N2, K2, alphas[0], A, K2, B, N2, betas[0], C_sw3, N2, &osw, NULL) == 0,
              "G1c sw=3 failed");
        CHECK(z_bit_equal_active(C_sw0, C_sw2, M2, N2, N2) &&
              z_bit_equal_active(C_sw0, C_sw3, M2, N2, N2),
              "G1c swizzle 0/2/3 not bit-exact!");

        free(C_sw0); free(C_sw2); free(C_sw3);
        free(A); free(B); free(C0); free(C_got); free(C_ref); free(C_c11);
    }

    /* 1d. Multi-K-block (K = 1100 > 1024 on Apple8/M2) + page-aligned NoCopy zero-packing test */
    {
        const int M3 = 64, N3 = 64, K3 = 1100;
        const size_t ps = 16384;
        size_t a_bytes = (((size_t)M3 * K3 * sizeof(ozaki_complex64_t) + ps - 1) / ps) * ps;
        size_t b_bytes = (((size_t)K3 * N3 * sizeof(ozaki_complex64_t) + ps - 1) / ps) * ps;
        size_t c_bytes = (((size_t)M3 * N3 * sizeof(ozaki_complex64_t) + ps - 1) / ps) * ps;
        void *pa = NULL, *pb = NULL, *pc = NULL;
        CHECK(posix_memalign(&pa, ps, a_bytes) == 0 &&
              posix_memalign(&pb, ps, b_bytes) == 0 &&
              posix_memalign(&pc, ps, c_bytes) == 0,
              "G1d posix_memalign failed");
        ozaki_complex64_t *A = (ozaki_complex64_t *)pa;
        ozaki_complex64_t *B = (ozaki_complex64_t *)pb;
        ozaki_complex64_t *C = (ozaki_complex64_t *)pc;
        ozaki_complex64_t *C_ref = (ozaki_complex64_t *)calloc((size_t)M3 * N3, sizeof(*C_ref));

        fill_z_canary(A, M3, K3, K3, &seed, 0, canary);
        fill_z_canary(B, K3, N3, N3, &seed, 0, canary);
        memset(C, 0, c_bytes);

        ozaki_metal_zgemm_options_t opt;
        ozaki_zgemm_options_init(&opt);
        opt.s = 18;
        opt.backend = OZAKI_BACKEND_METAL;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        ozaki_metal_zgemm_info_t info;
        ozaki_complex64_t one = {1.0, 0.0}, zero = {0.0, 0.0};
        int rc = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            M3, N3, K3, one, A, K3, B, N3, zero, C, N3, &opt, &info);
        CHECK(rc == 0, "G1d K=1100 2M failed rc=%d", rc);
        /* 64*64*16 = 65536 is exact multiple of 16384 -> C is NoCopy (packed_c == 0) */
        CHECK(info.packed_c == 0, "G1d page-aligned 64x64 C should be NoCopy, packed_c=%d", info.packed_c);
        CHECK(ozaki_cpu_neon_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   M3, N3, K3, one, A, K3, B, N3, zero, C_ref, N3) == 0,
              "G1d cpu neon ref failed");
        double rel = max_rel_err_z(C, C_ref, M3, N3, N3);
        CHECK(rel <= 1e-13, "G1d K=1100 2M max_rel=%.3e > 1e-13", rel);

        free(pa); free(pb); free(pc); free(C_ref);
    }
}

/* ============================================================================
 * Group 2: Hermitian Preservation (A @ A^H) on 2M and 4M
 * ============================================================================ */

static void test_group2_hermitian_preservation(ozaki_metal_ctx_t *ctx) {
    printf("[Group 2] Hermitian preservation (A @ A^H) on 2M (s=18) & 4M (s=16)...\n");

    const int M = 24, K = 31;
    uint64_t seed = 0x55AA55AA12345678ULL;
    const ozaki_complex64_t canary = {make_nan_canary(0x33333), make_nan_canary(0x44444)};
    const int orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
    const int algos[2]  = {OZAKI_ZGEMM_ALGO_2M, OZAKI_ZGEMM_ALGO_4M};
    const int svals[2]  = {18, 16};

    for (int oi = 0; oi < 2; oi++) {
        int order = orders[oi];
        int ao, ai;
        phys_dims(order, OZAKI_NO_TRANS, M, K, &ao, &ai);
        int lda = ai;
        ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)ao * lda, sizeof(*A));
        ozaki_complex64_t *C = (ozaki_complex64_t *)calloc((size_t)M * M, sizeof(*C));
        fill_z_canary(A, ao, ai, lda, &seed, 0, canary);

        for (int ai_idx = 0; ai_idx < 2; ai_idx++) {
            ozaki_metal_zgemm_options_t opt;
            ozaki_zgemm_options_init(&opt);
            opt.s = svals[ai_idx];
            opt.backend = OZAKI_BACKEND_METAL;
            opt.zgemm_algo = algos[ai_idx];
            ozaki_metal_zgemm_info_t info;
            ozaki_complex64_t one = {1.0, 0.0}, zero = {0.0, 0.0};
            int rc = ozaki_metal_zgemm_blas(
                ctx, order, OZAKI_NO_TRANS, OZAKI_CONJ_TRANS,
                M, M, K, one, A, lda, A, lda, zero, C, M, &opt, &info);
            CHECK(rc == 0 && info.actual_zgemm_algo == algos[ai_idx],
                  "G2 Hermitian failed ord=%d algo=%d rc=%d", order, algos[ai_idx], rc);

            double max_herm_err = 0.0;
            for (int i = 0; i < M; i++) {
                size_t diag_idx = (size_t)i * M + (size_t)i;
                CHECK(C[diag_idx].im == 0.0,
                      "G2 diag(%d) im=%.3e != 0.0 (ord=%d algo=%d)",
                      i, C[diag_idx].im, order, algos[ai_idx]);
                for (int j = i + 1; j < M; j++) {
                    size_t ij = (order == OZAKI_ROW_MAJOR) ? ((size_t)i * M + j) : ((size_t)j * M + i);
                    size_t ji = (order == OZAKI_ROW_MAJOR) ? ((size_t)j * M + i) : ((size_t)i * M + j);
                    double dr = fabs(C[ij].re - C[ji].re);
                    double di = fabs(C[ij].im + C[ji].im);
                    double e = hypot(dr, di);
                    if (e > max_herm_err) max_herm_err = e;
                }
            }
            CHECK(max_herm_err <= 1e-14,
                  "G2 max Hermitian asymmetry=%.3e > 1e-14 (ord=%d algo=%d)",
                  max_herm_err, order, algos[ai_idx]);
        }
        free(A); free(C);
    }
}

/* ============================================================================
 * Group 3: Real/Imag Scale Imbalance Fallback (2M -> 4M) & Ambiguous Shift Replay
 * ============================================================================ */

static void test_group3_imbalance_and_ambiguous(ozaki_metal_ctx_t *ctx) {
    printf("[Group 3] Scale imbalance (Re~1, Im~1e-12) 2M->4M fallback & ambiguous shift replay...\n");

    const int M = 16, N = 14, K = 20;
    uint64_t seed = 0xCAFEBABE11223344ULL;
    ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)M * K, sizeof(*A));
    ozaki_complex64_t *B = (ozaki_complex64_t *)calloc((size_t)K * N, sizeof(*B));
    ozaki_complex64_t *C0 = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C0));
    ozaki_complex64_t *C_auto = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_auto));
    ozaki_complex64_t *C_2m = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_2m));
    ozaki_complex64_t *C_ref = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_ref));

    /* Construct Re ~ O(1), Im ~ O(1e-12) (~40 bits apart > default delta=12). */
    for (int i = 0; i < M * K; i++) {
        A[i].re = 0.5 + 0.5 * rng_uniform(&seed);
        A[i].im = (0.5 + 0.5 * rng_uniform(&seed)) * 1e-12;
    }
    for (int i = 0; i < K * N; i++) {
        B[i].re = 0.5 + 0.5 * rng_uniform(&seed);
        B[i].im = (0.5 + 0.5 * rng_uniform(&seed)) * 1e-12;
    }
    for (int i = 0; i < M * N; i++) {
        C0[i].re = rng_uniform(&seed);
        C0[i].im = rng_uniform(&seed) * 1e-12;
    }

    /* Test with beta = (1, 0) to ALSO verify aborted 2M did NOT modify C before 4M ran! */
    ozaki_complex64_t alpha = {1.0, 0.0};
    ozaki_complex64_t beta  = {1.0, 0.0};
    memcpy(C_auto, C0, (size_t)M * N * sizeof(*C0));
    memcpy(C_2m,   C0, (size_t)M * N * sizeof(*C0));
    memcpy(C_ref,  C0, (size_t)M * N * sizeof(*C0));

    run_truth_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                    M, N, K, alpha, A, K, B, N, beta, C_ref, N);

    ozaki_metal_zgemm_options_t opt;
    ozaki_zgemm_options_init(&opt);
    opt.s = 18;
    opt.backend = OZAKI_BACKEND_METAL;
    opt.zgemm_algo = OZAKI_ZGEMM_ALGO_AUTO;
    opt.imbalance_delta_bits = 12;

    ozaki_metal_zgemm_info_t info;
    int rc = ozaki_metal_zgemm_blas(
        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        M, N, K, alpha, A, K, B, N, beta, C_auto, N, &opt, &info);
    CHECK(rc == 0, "G3 AUTO imbalanced failed rc=%d", rc);
    CHECK(info.fell_back_imbalance == 1 &&
          info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M &&
          info.actual_backend == OZAKI_BACKEND_METAL &&
          info.actual_s == 16,
          "G3 expected fell_back_imbalance=1, algo=4M, s=16; got (%d, %d, %d)",
          info.fell_back_imbalance, info.actual_zgemm_algo, info.actual_s);

    double max_rel_re = 0.0, max_rel_im = 0.0;
    for (int i = 0; i < M * N; i++) {
        double rr = fabs(C_auto[i].re - C_ref[i].re) / (fabs(C_ref[i].re) + 1e-30);
        double ri = fabs(C_auto[i].im - C_ref[i].im) / (fabs(C_ref[i].im) + 1e-30);
        if (rr > max_rel_re) max_rel_re = rr;
        if (ri > max_rel_im) max_rel_im = ri;
    }
    CHECK(max_rel_re <= 1e-14, "G3 4M fallback Re max_rel=%.3e > 1e-14", max_rel_re);
    CHECK(max_rel_im <= 1e-14, "G3 4M fallback Im max_rel=%.3e > 1e-14", max_rel_im);

    /* Explicit 2M must NOT fall back to 4M even on imbalanced inputs */
    opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
    int rc2 = ozaki_metal_zgemm_blas(
        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        M, N, K, alpha, A, K, B, N, beta, C_2m, N, &opt, &info);
    CHECK(rc2 == 0 && info.fell_back_imbalance == 0 &&
          info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_2M,
          "G3 explicit 2M must stay 2M (rc=%d, imb=%d, algo=%d)",
          rc2, info.fell_back_imbalance, info.actual_zgemm_algo);

    /* AUTO with imbalance_delta_bits=0 disables fallback */
    memcpy(C_2m, C0, (size_t)M * N * sizeof(*C0));
    opt.zgemm_algo = OZAKI_ZGEMM_ALGO_AUTO;
    opt.imbalance_delta_bits = 0;
    int rc3 = ozaki_metal_zgemm_blas(
        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        M, N, K, alpha, A, K, B, N, beta, C_2m, N, &opt, &info);
    CHECK(rc3 == 0 && info.fell_back_imbalance == 0 &&
          info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_2M,
          "G3 delta=0 must stay 2M");

    /* Ambiguous shift-floor boundary test (subnormal vector forces OZ_ZFLAG_AMBIGUOUS -> CB2 replay) */
    {
        const int Ma = 8, Na = 8, Ka = 8;
        ozaki_complex64_t *As = (ozaki_complex64_t *)calloc((size_t)Ma * Ka, sizeof(*As));
        ozaki_complex64_t *Bs = (ozaki_complex64_t *)calloc((size_t)Ka * Na, sizeof(*Bs));
        ozaki_complex64_t *Cs = (ozaki_complex64_t *)calloc((size_t)Ma * Na, sizeof(*Cs));
        ozaki_complex64_t *Cr = (ozaki_complex64_t *)calloc((size_t)Ma * Na, sizeof(*Cr));
        for (int i = 0; i < Ma * Ka; i++) {
            As[i].re = 1.0 + 0.1 * (double)(i % 5);
            As[i].im = 0.5 - 0.1 * (double)(i % 3);
        }
        /* Row 0: extreme tiny norm near subnormal boundary to force exact host resolution path */
        for (int k = 0; k < Ka; k++) {
            As[k].re = ldexp(1.0, -1040);
            As[k].im = ldexp(1.0, -1040);
        }
        for (int i = 0; i < Ka * Na; i++) {
            Bs[i].re = 1.0 + 0.2 * (double)(i % 4);
            Bs[i].im = -0.3 + 0.1 * (double)(i % 7);
        }
        ozaki_metal_zgemm_options_t oa;
        ozaki_zgemm_options_init(&oa);
        oa.s = 18;
        oa.backend = OZAKI_BACKEND_METAL;
        oa.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        ozaki_complex64_t one = {1.0, 0.0}, zero = {0.0, 0.0};
        CHECK(ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     Ma, Na, Ka, one, As, Ka, Bs, Na, zero, Cs, Na, &oa, &info) == 0,
              "G3 ambiguous/subnormal 2M failed");
        CHECK(ozaki_zgemm_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                              Ma, Na, Ka, one, As, Ka, Bs, Na, zero, Cr, Na,
                              18, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 1024) == 0,
              "G3 ambiguous ref failed");
        CHECK(z_bit_equal_active(Cs, Cr, Ma, Na, Na),
              "G3 ambiguous/subnormal GPU 2M vs C11 ref mismatch!");
        free(As); free(Bs); free(Cs); free(Cr);
    }

    free(A); free(B); free(C0); free(C_auto); free(C_2m); free(C_ref);
}

/* ============================================================================
 * Group 4: Pre-Write Non-Finite Rejection, Overlap & Edge Cases
 * ============================================================================ */

static void test_group4_nonfinite_and_edges(ozaki_metal_ctx_t *ctx) {
    printf("[Group 4] Pre-write non-finite rejection (METAL vs AUTO), overlap, and edge cases...\n");

    const int M = 10, N = 12, K = 14;
    uint64_t seed = 0xAABBCCDDEEFF0011ULL;
    const ozaki_complex64_t canary = {make_nan_canary(0x77777), make_nan_canary(0x88888)};

    ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)M * K, sizeof(*A));
    ozaki_complex64_t *B = (ozaki_complex64_t *)calloc((size_t)K * N, sizeof(*B));
    ozaki_complex64_t *C0 = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C0));
    ozaki_complex64_t *C  = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C));
    fill_z_canary(A, M, K, K, &seed, 0, canary);
    fill_z_canary(B, K, N, N, &seed, 0, canary);
    fill_z_canary(C0, M, N, N, &seed, 0, canary);

    ozaki_complex64_t one = {1.0, 0.0}, zero = {0.0, 0.0};
    const int algos[3] = {OZAKI_ZGEMM_ALGO_AUTO, OZAKI_ZGEMM_ALGO_2M, OZAKI_ZGEMM_ALGO_4M};

    /* 4a. Non-finite A under explicit METAL -> rc=-1 & C 100% untouched; AUTO -> fallback */
    ozaki_complex64_t saved_a = A[5];
    A[5].im = NAN;
    for (int ai = 0; ai < 3; ai++) {
        memcpy(C, C0, (size_t)M * N * sizeof(*C0));
        ozaki_metal_zgemm_options_t opt;
        ozaki_zgemm_options_init(&opt);
        opt.backend = OZAKI_BACKEND_METAL;
        opt.zgemm_algo = algos[ai];
        int rc = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            M, N, K, one, A, K, B, N, zero, C, N, &opt, NULL);
        CHECK(rc == -1, "G4a METAL NaN A algo=%d expected -1, got %d", algos[ai], rc);
        CHECK(memcmp(C, C0, (size_t)M * N * sizeof(*C0)) == 0,
              "G4a METAL NaN A algo=%d modified C!", algos[ai]);
    }
    {
        memcpy(C, C0, (size_t)M * N * sizeof(*C0));
        ozaki_metal_zgemm_options_t opt;
        ozaki_zgemm_options_init(&opt);
        opt.backend = OZAKI_BACKEND_AUTO;
        opt.auto_min_flops = 1; /* force AUTO to try Metal first even on Apple8/M2 */
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_AUTO;
        ozaki_metal_zgemm_info_t info;
        int rc = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            M, N, K, one, A, K, B, N, zero, C, N, &opt, &info);
        CHECK(rc == 0 && info.fell_back_nonfinite == 1 &&
              info.actual_backend != OZAKI_BACKEND_METAL &&
              info.actual_zgemm_algo == 0,
              "G4a AUTO NaN A fallback mismatch rc=%d fb=%d be=%d",
              rc, info.fell_back_nonfinite, info.actual_backend);
        int any_nan = 0;
        for (int i = 0; i < M * N; i++) {
            if (isnan(C[i].re) || isnan(C[i].im)) any_nan = 1;
        }
        CHECK(any_nan, "G4a AUTO NaN A did not propagate NaN!");
    }
    A[5] = saved_a;

    /* 4b. Non-finite C0 with beta != 0 under explicit METAL -> rc=-1 & C untouched */
    memcpy(C, C0, (size_t)M * N * sizeof(*C0));
    C[7].re = INFINITY;
    ozaki_complex64_t *C_snap = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_snap));
    memcpy(C_snap, C, (size_t)M * N * sizeof(*C));
    for (int ai = 0; ai < 3; ai++) {
        ozaki_metal_zgemm_options_t opt;
        ozaki_zgemm_options_init(&opt);
        opt.backend = OZAKI_BACKEND_METAL;
        opt.zgemm_algo = algos[ai];
        int rc = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            M, N, K, one, A, K, B, N, one, C, N, &opt, NULL);
        CHECK(rc == -1, "G4b METAL Inf C0 beta!=0 algo=%d expected -1, got %d", algos[ai], rc);
        CHECK(memcmp(C, C_snap, (size_t)M * N * sizeof(*C)) == 0,
              "G4b METAL Inf C0 beta!=0 algo=%d modified C!", algos[ai]);
    }
    free(C_snap);

    /* 4c. Overlap rejection (C == A) leaves C untouched */
    {
        ozaki_complex64_t *S = (ozaki_complex64_t *)calloc((size_t)16 * 16, sizeof(*S));
        ozaki_complex64_t *S_snap = (ozaki_complex64_t *)calloc((size_t)16 * 16, sizeof(*S_snap));
        fill_z_canary(S, 16, 16, 16, &seed, 0, canary);
        memcpy(S_snap, S, (size_t)16 * 16 * sizeof(*S));
        ozaki_metal_zgemm_options_t opt;
        ozaki_zgemm_options_init(&opt);
        opt.backend = OZAKI_BACKEND_METAL;
        int rc = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            16, 16, 16, one, S, 16, S, 16, zero, S, 16, &opt, NULL);
        CHECK(rc == -1 && memcmp(S, S_snap, (size_t)16 * 16 * sizeof(*S)) == 0,
              "G4c C==A overlap must return -1 and not touch S");
        free(S); free(S_snap);
    }

    /* 4d. Zero dims, alpha=0, s=23 under 2M vs AUTO, and workspace trim */
    {
        ozaki_metal_zgemm_options_t opt;
        ozaki_zgemm_options_init(&opt);
        opt.backend = OZAKI_BACKEND_METAL;
        CHECK(ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     0, N, K, one, NULL, 1, NULL, 1, zero, NULL, 1, &opt, NULL) == 0,
              "G4d M=0 failed");
        memcpy(C, C0, (size_t)M * N * sizeof(*C0));
        ozaki_complex64_t b2 = {2.0, 0.0};
        CHECK(ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     M, N, K, zero, NULL, 1, NULL, 1, b2, C, N, &opt, NULL) == 0,
              "G4d alpha=0 failed");
        CHECK(C[0].re == 2.0 * C0[0].re && C[0].im == 2.0 * C0[0].im, "G4d alpha=0 scale mismatch");

        /* s=23 rejected for explicit 2M, accepted (routing to 4M) under AUTO */
        opt.s = 23;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        CHECK(ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     M, N, K, one, A, K, B, N, zero, C, N, &opt, NULL) == -1,
              "G4d s=23 under 2M must fail");
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_AUTO;
        ozaki_metal_zgemm_info_t info;
        CHECK(ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     M, N, K, one, A, K, B, N, zero, C, N, &opt, &info) == 0 &&
              info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M && info.actual_s == 23,
              "G4d s=23 under AUTO must route to 4M");

        /* Trim workspace & re-run */
        ozaki_metal_trim_workspace(ctx);
        opt.s = 18;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        CHECK(ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     M, N, K, one, A, K, B, N, zero, C, N, &opt, NULL) == 0,
              "G4d post-trim ZGEMM failed");
    }

    /* 4e. [P1-2] 4M intermediate-overflow lazy recovery on valid finite inputs */
    {
        ozaki_metal_zgemm_options_t opt;
        ozaki_metal_zgemm_info_t info;
        ozaki_complex64_t c_out;

        /* (a) (1e200 + 1e200i)^2 under 4M METAL & 4M AUTO & AUTO (rc == 0) */
        ozaki_complex64_t a_ovf = {1e200, 1e200};
        ozaki_complex64_t b_ovf = {1e200, 1e200};

        ozaki_zgemm_options_init(&opt);
        opt.s = 16;
        opt.backend = OZAKI_BACKEND_METAL;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_4M;
        c_out = (ozaki_complex64_t){0.0, 0.0};
        int rc = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            1, 1, 1, one, &a_ovf, 1, &b_ovf, 1, zero, &c_out, 1, &opt, &info);
        CHECK(rc == 0 && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M &&
              info.actual_backend == OZAKI_BACKEND_METAL,
              "G4e(a) 4M METAL (1e200+1e200i)^2 failed rc=%d algo=%d be=%d",
              rc, info.actual_zgemm_algo, info.actual_backend);
        CHECK(isnan(c_out.re) && isinf(c_out.im) && c_out.im > 0.0,
              "G4e(a) 4M METAL expected (NaN,+Inf), got (%g,%g)", c_out.re, c_out.im);

        opt.backend = OZAKI_BACKEND_AUTO;
        opt.auto_min_flops = 1;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_4M;
        c_out = (ozaki_complex64_t){0.0, 0.0};
        rc = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            1, 1, 1, one, &a_ovf, 1, &b_ovf, 1, zero, &c_out, 1, &opt, &info);
        CHECK(rc == 0 && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M &&
              info.actual_backend == OZAKI_BACKEND_METAL &&
              isnan(c_out.re) && isinf(c_out.im) && c_out.im > 0.0,
              "G4e(a) 4M AUTO (1e200+1e200i)^2 failed rc=%d (%g,%g)", rc, c_out.re, c_out.im);

        /* Also AUTO algo (balanced -> 2M exact cancellation Re==0, Im==+Inf) */
        opt.s = 18;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_AUTO;
        c_out = (ozaki_complex64_t){0.0, 0.0};
        rc = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            1, 1, 1, one, &a_ovf, 1, &b_ovf, 1, zero, &c_out, 1, &opt, &info);
        CHECK(rc == 0 && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_2M &&
              c_out.re == 0.0 && isinf(c_out.im) && c_out.im > 0.0,
              "G4e(a) AUTO (1e200+1e200i)^2 failed rc=%d (%g,%g)", rc, c_out.re, c_out.im);

        /* Prepared-B 4M on (1e200 + 1e200i)^2 */
        ozaki_zgemm_options_init(&opt);
        opt.s = 16;
        opt.backend = OZAKI_BACKEND_METAL;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_4M;
        ozaki_metal_prepared_b_zgemm_t *pb_ovf = NULL;
        CHECK(ozaki_metal_prepare_b_zgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS,
                                          1, 1, &b_ovf, 1, &opt, &pb_ovf) == 0 && pb_ovf != NULL,
              "G4e(a) prepare_b 4M overflow setup");
        if (pb_ovf) {
            c_out = (ozaki_complex64_t){0.0, 0.0};
            rc = ozaki_metal_zgemm_prepared_b(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, 1, 1, 1,
                one, &a_ovf, 1, pb_ovf, zero, &c_out, 1, &opt, &info);
            CHECK(rc == 0 && isnan(c_out.re) && isinf(c_out.im) && c_out.im > 0.0,
                  "G4e(a) prepared_b 4M (1e200+1e200i)^2 failed rc=%d (%g,%g)",
                  rc, c_out.re, c_out.im);
            ozaki_metal_prepared_b_zgemm_destroy(pb_ovf);
        }

        /* (b) 1e-200 * (1e200 + 1e200i) * (1e200 - 1e200i): 2M exact (2e200, 0), 4M rc==0 */
        ozaki_complex64_t alpha_small = {1e-200, 0.0};
        ozaki_complex64_t b_conj = {1e200, -1e200};

        ozaki_zgemm_options_init(&opt);
        opt.s = 18;
        opt.backend = OZAKI_BACKEND_METAL;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        c_out = (ozaki_complex64_t){0.0, 0.0};
        rc = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            1, 1, 1, alpha_small, &a_ovf, 1, &b_conj, 1, zero, &c_out, 1, &opt, &info);
        CHECK(rc == 0 && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_2M &&
              fabs(c_out.re - 2e200) / 2e200 <= 1e-15 && c_out.im == 0.0,
              "G4e(b) 2M expected exact (2e200,0), got rc=%d (%.17g,%.17g)",
              rc, c_out.re, c_out.im);

        opt.s = 16;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_4M;
        c_out = (ozaki_complex64_t){0.0, 0.0};
        rc = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            1, 1, 1, alpha_small, &a_ovf, 1, &b_conj, 1, zero, &c_out, 1, &opt, &info);
        CHECK(rc == 0 && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M &&
              isinf(c_out.re) && c_out.re > 0.0,
              "G4e(b) 4M failed rc=%d (%g,%g)", rc, c_out.re, c_out.im);

        /* (c) Imbalanced (1e200 + 1e150i)^2 under AUTO -> 4M fallback, rc==0, fell_back_imbalance==1 */
        ozaki_complex64_t a_imb_ovf = {1e200, 1e150};
        ozaki_complex64_t b_imb_ovf = {1e200, 1e150};
        ozaki_zgemm_options_init(&opt);
        opt.s = 18;
        opt.backend = OZAKI_BACKEND_AUTO;
        opt.auto_min_flops = 1;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_AUTO;
        c_out = (ozaki_complex64_t){0.0, 0.0};
        rc = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            1, 1, 1, one, &a_imb_ovf, 1, &b_imb_ovf, 1, zero, &c_out, 1, &opt, &info);
        CHECK(rc == 0 && info.actual_backend == OZAKI_BACKEND_METAL &&
              info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M &&
              info.fell_back_imbalance == 1 &&
              isinf(c_out.re) && c_out.re > 0.0 && isinf(c_out.im) && c_out.im > 0.0,
              "G4e(c) AUTO imbalanced (1e200+1e150i)^2 failed rc=%d be=%d algo=%d fb=%d (%g,%g)",
              rc, info.actual_backend, info.actual_zgemm_algo, info.fell_back_imbalance,
              c_out.re, c_out.im);

        /* (d) Call #3-only overflow (Call #1 finite, Call #3 overflows -> lazy Call #4 recovery) */
        ozaki_complex64_t a_c3 = {1e200, 1.0};
        ozaki_complex64_t b_c3 = {1.0, 1e200};
        ozaki_zgemm_options_init(&opt);
        opt.s = 16;
        opt.backend = OZAKI_BACKEND_METAL;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_4M;
        c_out = (ozaki_complex64_t){0.0, 0.0};
        rc = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            1, 1, 1, one, &a_c3, 1, &b_c3, 1, zero, &c_out, 1, &opt, &info);
        CHECK(rc == 0 && c_out.re == 0.0 && isinf(c_out.im) && c_out.im > 0.0,
              "G4e(d) Call #3-only overflow failed rc=%d (%g,%g)", rc, c_out.re, c_out.im);
    }

    free(A); free(B); free(C0); free(C);
}

/* ============================================================================
 * Group 5: Prepared-B ZGEMM (Bit-Exact Parity After Poisoning Original B!)
 * ============================================================================ */

static void test_group5_prepare_b_zgemm(ozaki_metal_ctx_t *ctx) {
    printf("[Group 5] Prepared-B ZGEMM (all layouts, bit-exact parity after poisoning & freeing B)...\n");

    const int orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
    const int trans[3]  = {OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_CONJ_TRANS};
    const ozaki_complex64_t canary = {make_nan_canary(0x55555), make_nan_canary(0x66666)};
    uint64_t seed = 0x13579BDF2468ACE0ULL;

    const int M = 15, N = 13, K = 19;
    const int pad_a = 2, pad_b = 3, pad_c = 4;

    /* 5a. All 6 (order x trans_b) x 3 trans_a under 2M (s=18) and 4M (s=16) */
    for (int oi = 0; oi < 2; oi++) {
        int order = orders[oi];
        for (int tbi = 0; tbi < 3; tbi++) {
            int tb = trans[tbi];
            int bo, bi;
            phys_dims(order, tb, K, N, &bo, &bi);
            int ldb = bi + pad_b;
            size_t b_elems = (size_t)bo * (size_t)ldb;
            ozaki_complex64_t *B_orig = (ozaki_complex64_t *)calloc(b_elems, sizeof(*B_orig));
            ozaki_complex64_t *B_tmp  = (ozaki_complex64_t *)calloc(b_elems, sizeof(*B_tmp));
            fill_z_canary(B_orig, bo, bi, ldb, &seed, 0, canary);
            memcpy(B_tmp, B_orig, b_elems * sizeof(*B_orig));

            const int algos[2] = {OZAKI_ZGEMM_ALGO_AUTO, OZAKI_ZGEMM_ALGO_4M};
            const int svals[2] = {18, 16};
            for (int ai_idx = 0; ai_idx < 2; ai_idx++) {
                ozaki_metal_zgemm_options_t opt;
                ozaki_zgemm_options_init(&opt);
                opt.s = svals[ai_idx];
                opt.backend = OZAKI_BACKEND_METAL;
                opt.zgemm_algo = algos[ai_idx];

                ozaki_metal_prepared_b_zgemm_t *pb = NULL;
                int prc = ozaki_metal_prepare_b_zgemm(ctx, order, tb, K, N, B_tmp, ldb, &opt, &pb);
                CHECK(prc == 0 && pb != NULL,
                      "G5a prepare_b_zgemm failed ord=%d tb=%d algo=%d rc=%d",
                      order, tb, algos[ai_idx], prc);

                /* Poison B_tmp completely to prove pb never reads caller's B again! */
                poison_z_active(B_tmp, bo, bi, ldb, canary);

                for (int tai = 0; tai < 3; tai++) {
                    int ta = trans[tai];
                    int ao, ai, co, ci;
                    phys_dims(order, ta, M, K, &ao, &ai);
                    phys_dims(order, OZAKI_NO_TRANS, M, N, &co, &ci);
                    int lda = ai + pad_a, ldc = ci + pad_c;

                    ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)ao * lda, sizeof(*A));
                    ozaki_complex64_t *C0 = (ozaki_complex64_t *)calloc((size_t)co * ldc, sizeof(*C0));
                    ozaki_complex64_t *C_pb = (ozaki_complex64_t *)calloc((size_t)co * ldc, sizeof(*C_pb));
                    ozaki_complex64_t *C_un = (ozaki_complex64_t *)calloc((size_t)co * ldc, sizeof(*C_un));
                    fill_z_canary(A, ao, ai, lda, &seed, 0, canary);
                    fill_z_canary(C0, co, ci, ldc, &seed, 0, canary);

                    ozaki_complex64_t alpha = {0.25, -0.75};
                    ozaki_complex64_t beta = (tai == 0) ? (ozaki_complex64_t){0.0, 0.0}
                                                        : (ozaki_complex64_t){-0.5, 0.25};
                    if (beta.re == 0.0 && beta.im == 0.0) {
                        poison_z_active(C0, co, ci, ldc, canary);
                    }
                    memcpy(C_pb, C0, (size_t)co * ldc * sizeof(*C0));
                    memcpy(C_un, C0, (size_t)co * ldc * sizeof(*C0));

                    ozaki_metal_zgemm_info_t info_pb, info_un;
                    int r1 = ozaki_metal_zgemm_prepared_b(
                        ctx, order, ta, M, N, K, alpha, A, lda, pb, beta, C_pb, ldc, &opt, &info_pb);
                    int r2 = ozaki_metal_zgemm_blas(
                        ctx, order, ta, tb, M, N, K, alpha, A, lda, B_orig, ldb, beta, C_un, ldc, &opt, &info_un);
                    CHECK(r1 == 0 && r2 == 0,
                          "G5a exec failed ord=%d ta=%d tb=%d algo=%d rc=(%d,%d)",
                          order, ta, tb, algos[ai_idx], r1, r2);
                    CHECK(info_pb.packed_b == 0, "G5a prepared_b packed_b should be 0");
                    verify_z_canary(C_pb, co, ci, ldc, canary, "G5a C_pb");
                    CHECK(z_bit_equal_active(C_pb, C_un, co, ci, ldc),
                          "G5a prepared_b vs uncached not bit-exact! ord=%d ta=%d tb=%d algo=%d",
                          order, ta, tb, algos[ai_idx]);

                    free(A); free(C0); free(C_pb); free(C_un);
                }

                ozaki_metal_prepared_b_zgemm_destroy(pb);
                memcpy(B_tmp, B_orig, b_elems * sizeof(*B_orig));
            }
            free(B_orig); free(B_tmp);
        }
    }

    /* 5b. Imbalance fallback on prepared_b when A is imbalanced (after freeing original B!) */
    {
        ozaki_complex64_t *B = (ozaki_complex64_t *)calloc((size_t)K * N, sizeof(*B));
        ozaki_complex64_t *A_imb = (ozaki_complex64_t *)calloc((size_t)M * K, sizeof(*A_imb));
        ozaki_complex64_t *C_pb = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_pb));
        ozaki_complex64_t *C_ref = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_ref));

        for (int i = 0; i < K * N; i++) {
            B[i].re = 0.5 + 0.5 * rng_uniform(&seed);
            B[i].im = (0.5 + 0.5 * rng_uniform(&seed)) * 1e-12;
        }
        for (int i = 0; i < M * K; i++) {
            A_imb[i].re = 0.5 + 0.5 * rng_uniform(&seed);
            A_imb[i].im = (0.5 + 0.5 * rng_uniform(&seed)) * 1e-12;
        }

        ozaki_complex64_t one = {1.0, 0.0}, zero = {0.0, 0.0};
        run_truth_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        M, N, K, one, A_imb, K, B, N, zero, C_ref, N);

        ozaki_metal_zgemm_options_t opt;
        ozaki_zgemm_options_init(&opt);
        opt.s = 18;
        opt.backend = OZAKI_BACKEND_METAL;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_AUTO;

        ozaki_metal_prepared_b_zgemm_t *pb = NULL;
        CHECK(ozaki_metal_prepare_b_zgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS,
                                          K, N, B, N, &opt, &pb) == 0 && pb != NULL,
              "G5b prepare_b imbalanced B failed");
        free(B); /* Completely free original B before calling zgemm_prepared_b! */

        ozaki_metal_zgemm_info_t info;
        CHECK(ozaki_metal_zgemm_prepared_b(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS,
                                           M, N, K, one, A_imb, K, pb, zero, C_pb, N, &opt, &info) == 0,
              "G5b zgemm_prepared_b imbalanced failed");
        CHECK(info.fell_back_imbalance == 1 && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M,
              "G5b expected imbalance fallback to 4M");

        double max_rel_im = 0.0;
        for (int i = 0; i < M * N; i++) {
            double ri = fabs(C_pb[i].im - C_ref[i].im) / (fabs(C_ref[i].im) + 1e-30);
            if (ri > max_rel_im) max_rel_im = ri;
        }
        CHECK(max_rel_im <= 1e-14, "G5b prepared_b imbalance Im max_rel=%.3e > 1e-14", max_rel_im);

        /* Validation errors on prepare_b_zgemm */
        ozaki_metal_zgemm_options_t bad = opt;
        bad.scale_mode = OZAKI_SCALE_ACCU;
        ozaki_metal_prepared_b_zgemm_t *bad_pb = (ozaki_metal_prepared_b_zgemm_t *)0x1;
        CHECK(ozaki_metal_prepare_b_zgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS,
                                          K, N, A_imb, N, &bad, &bad_pb) == -1 && bad_pb == NULL,
              "G5b ACCU must be rejected in prepare_b_zgemm");

        /* Mismatched s rejected */
        ozaki_metal_zgemm_options_t mis = opt;
        mis.s = 15;
        CHECK(ozaki_metal_zgemm_prepared_b(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS,
                                           M, N, K, one, A_imb, K, pb, zero, C_pb, N, &mis, NULL) == -1,
              "G5b mismatched s must return -1");

        /* Non-finite B rejected */
        ozaki_complex64_t nan_b[4] = {{1.0, 0.0}, {NAN, 0.0}, {0.0, 1.0}, {1.0, 1.0}};
        CHECK(ozaki_metal_prepare_b_zgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS,
                                          2, 2, nan_b, 2, &opt, &bad_pb) == -1 && bad_pb == NULL,
              "G5b non-finite B must be rejected");

        ozaki_metal_prepared_b_zgemm_destroy(pb);
        free(A_imb); free(C_pb); free(C_ref);
    }

    /* 5c. [P1-1] 2M-only prepared_b + AUTO must NEVER leak rc=+2 and NEVER bypass B imbalance */
    {
        /* Reproducer (a): 2M-only pb (s=18, balanced B) + AUTO + imbalanced A=(1, 1e-6), beta=(1,0) */
        ozaki_complex64_t *B_bal = (ozaki_complex64_t *)calloc((size_t)K * N, sizeof(*B_bal));
        ozaki_complex64_t *A_imb = (ozaki_complex64_t *)calloc((size_t)M * K, sizeof(*A_imb));
        ozaki_complex64_t *C0    = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C0));
        ozaki_complex64_t *C_pb  = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_pb));
        ozaki_complex64_t *C_ref = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_ref));

        for (int i = 0; i < K * N; i++) {
            B_bal[i].re = 0.5 + 0.5 * rng_uniform(&seed);
            B_bal[i].im = 0.5 + 0.5 * rng_uniform(&seed);
        }
        for (int i = 0; i < M * K; i++) {
            A_imb[i].re = 0.5 + 0.5 * rng_uniform(&seed);
            A_imb[i].im = (0.5 + 0.5 * rng_uniform(&seed)) * 1e-6;
        }
        for (int i = 0; i < M * N; i++) {
            C0[i].re = rng_uniform(&seed);
            C0[i].im = rng_uniform(&seed);
        }

        ozaki_complex64_t one = {1.0, 0.0};
        memcpy(C_pb, C0, (size_t)M * N * sizeof(*C0));
        memcpy(C_ref, C0, (size_t)M * N * sizeof(*C0));
        run_truth_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        M, N, K, one, A_imb, K, B_bal, N, one, C_ref, N);

        ozaki_metal_zgemm_options_t opt_prep;
        ozaki_zgemm_options_init(&opt_prep);
        opt_prep.s = 18;
        opt_prep.backend = OZAKI_BACKEND_METAL;
        opt_prep.zgemm_algo = OZAKI_ZGEMM_ALGO_2M; /* 2M-only pb! */

        ozaki_metal_prepared_b_zgemm_t *pb_2m = NULL;
        CHECK(ozaki_metal_prepare_b_zgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS,
                                          K, N, B_bal, N, &opt_prep, &pb_2m) == 0 && pb_2m != NULL,
              "G5c(a) prepare_b 2M-only s=18 failed");
        free(B_bal);

        ozaki_metal_zgemm_options_t opt_call = opt_prep;
        opt_call.zgemm_algo = OZAKI_ZGEMM_ALGO_AUTO;
        ozaki_metal_zgemm_info_t info;
        int rc = ozaki_metal_zgemm_prepared_b(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, M, N, K,
            one, A_imb, K, pb_2m, one, C_pb, N, &opt_call, &info);
        CHECK(rc == 0, "G5c(a) 2M-only pb + AUTO + imbalanced A leaked rc=%d (expected 0)", rc);
        CHECK(info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M &&
              info.fell_back_imbalance == 1 &&
              info.actual_s == 16 &&
              info.actual_backend == OZAKI_BACKEND_METAL,
              "G5c(a) expected 4M fallback (algo=%d imb=%d s=%d be=%d)",
              info.actual_zgemm_algo, info.fell_back_imbalance, info.actual_s, info.actual_backend);
        double max_rel = max_rel_err_z(C_pb, C_ref, M, N, N);
        CHECK(max_rel <= 1e-14, "G5c(a) max_rel=%.3e > 1e-14", max_rel);

        ozaki_metal_prepared_b_zgemm_destroy(pb_2m);
        free(A_imb); free(C0); free(C_pb); free(C_ref);

        /* Reproducer (b): 2M-only pb (s=14, imbalanced B=(1, 1e-10)) + AUTO + balanced A
         * Tested on BOTH RowMajor NoTrans and ColMajor ConjTrans (padded ldb) to verify layout/ldb! */
        const int b_orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
        const int b_trans[2]  = {OZAKI_NO_TRANS, OZAKI_CONJ_TRANS};
        const int a_trans[2]  = {OZAKI_NO_TRANS, OZAKI_TRANS};
        for (int ci = 0; ci < 2; ci++) {
            int ord = b_orders[ci], tb = b_trans[ci], ta = a_trans[ci];
            int ao, ai, bo, bi, co, ci_dim;
            phys_dims(ord, ta, M, K, &ao, &ai);
            phys_dims(ord, tb, K, N, &bo, &bi);
            phys_dims(ord, OZAKI_NO_TRANS, M, N, &co, &ci_dim);
            int lda = ai + 2, ldb = bi + 3, ldc = ci_dim + 4;

            ozaki_complex64_t *A_bal = (ozaki_complex64_t *)calloc((size_t)ao * lda, sizeof(*A_bal));
            ozaki_complex64_t *B_imb = (ozaki_complex64_t *)calloc((size_t)bo * ldb, sizeof(*B_imb));
            ozaki_complex64_t *Cb    = (ozaki_complex64_t *)calloc((size_t)co * ldc, sizeof(*Cb));
            ozaki_complex64_t *Cr    = (ozaki_complex64_t *)calloc((size_t)co * ldc, sizeof(*Cr));

            for (int o = 0; o < ao; o++) {
                for (int i = 0; i < ai; i++) {
                    A_bal[(size_t)o * lda + i].re = 0.5 + 0.5 * rng_uniform(&seed);
                    A_bal[(size_t)o * lda + i].im = 0.0; /* purely real A -> only B is imbalanced! */
                }
            }
            for (int o = 0; o < bo; o++) {
                for (int i = 0; i < bi; i++) {
                    B_imb[(size_t)o * ldb + i].re = 0.5 + 0.5 * rng_uniform(&seed);
                    B_imb[(size_t)o * ldb + i].im = (0.5 + 0.5 * rng_uniform(&seed)) * 1e-10;
                }
            }

            ozaki_complex64_t zero = {0.0, 0.0};
            run_truth_zgemm(ord, ta, tb, M, N, K, one, A_bal, lda, B_imb, ldb, zero, Cr, ldc);

            ozaki_metal_zgemm_options_t op;
            ozaki_zgemm_options_init(&op);
            op.s = 14;
            op.backend = OZAKI_BACKEND_METAL;
            op.zgemm_algo = OZAKI_ZGEMM_ALGO_2M; /* 2M-only pb at s=14 */

            ozaki_metal_prepared_b_zgemm_t *pb14 = NULL;
            CHECK(ozaki_metal_prepare_b_zgemm(ctx, ord, tb, K, N, B_imb, ldb, &op, &pb14) == 0 && pb14 != NULL,
                  "G5c(b) prepare_b 2M-only s=14 ci=%d failed", ci);
            free(B_imb);

            ozaki_metal_zgemm_options_t oc = op;
            oc.zgemm_algo = OZAKI_ZGEMM_ALGO_AUTO;
            ozaki_metal_zgemm_info_t info14;
            int rc14 = ozaki_metal_zgemm_prepared_b(
                ctx, ord, ta, M, N, K, one, A_bal, lda, pb14, zero, Cb, ldc, &oc, &info14);
            CHECK(rc14 == 0 && info14.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M &&
                  info14.fell_back_imbalance == 1 && info14.actual_s == 16,
                  "G5c(b) ci=%d expected 4M fallback (rc=%d algo=%d imb=%d s=%d)",
                  ci, rc14, info14.actual_zgemm_algo, info14.fell_back_imbalance, info14.actual_s);

            double max_rel_re = 0.0, max_rel_im = 0.0;
            for (int o = 0; o < co; o++) {
                for (int i = 0; i < ci_dim; i++) {
                    size_t idx = (size_t)o * ldc + i;
                    double rr = fabs(Cb[idx].re - Cr[idx].re) / (fabs(Cr[idx].re) + 1e-30);
                    double ri = fabs(Cb[idx].im - Cr[idx].im) / (fabs(Cr[idx].im) + 1e-30);
                    if (rr > max_rel_re) max_rel_re = rr;
                    if (ri > max_rel_im) max_rel_im = ri;
                }
            }
            CHECK(max_rel_re <= 1e-14 && max_rel_im <= 1e-14,
                  "G5c(b) ci=%d Im accuracy degraded (rel_re=%.3e rel_im=%.3e)",
                  ci, max_rel_re, max_rel_im);

            ozaki_metal_prepared_b_zgemm_destroy(pb14);
            free(A_bal); free(Cb); free(Cr);
        }
    }
}

static void test_z2m_complex_alpha_single_rounding(ozaki_metal_ctx_t *ctx) {
    printf("[2M alpha] Testing wide complex alpha single rounding...\n");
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
    ozaki_metal_zgemm_options_t opt;
    ozaki_zgemm_options_init(&opt);
    opt.backend = OZAKI_BACKEND_METAL;
    opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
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
        for (opt.s = 18; opt.s <= 22; opt.s += 4) {
            ozaki_complex64_t out = initial;
            ozaki_metal_zgemm_info_t info = {0};
            int rc = ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                           1, 1, 1, cases[i].alpha, &cases[i].a, 1, &cases[i].b, 1,
                                           beta, &out, 1, &opt, &info);
            CHECK(rc == 0 && info.actual_backend == OZAKI_BACKEND_METAL &&
                  info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_2M && info.actual_s == opt.s &&
                  f64_bits(out.re) == f64_bits(expected.re) && f64_bits(out.im) == f64_bits(expected.im),
                  "%s s=%d Metal 2M rc=%d backend=%d algo=%d got (%a, %a), expected (%a, %a)",
                  cases[i].name, opt.s, rc, info.actual_backend, info.actual_zgemm_algo,
                  out.re, out.im, expected.re, expected.im);
        }
    }
}

static void test_group6_audit_regression_v1_chdir_and_env_options(ozaki_metal_ctx_t *ctx) {
    printf("[Group 6] Audit regression-v1: chdir('/') lazy 2M/4M shader stability (P2-2) & env-forced options (P3-2)\n");

    /* 6a: P2-2 Create fresh ctx with relative shader dir, chdir("/"), run lazy 2M & 4M prepare_b. */
    {
        char orig_cwd[PATH_MAX];
        if (getcwd(orig_cwd, sizeof(orig_cwd)) != NULL) {
            const char *prev_env = getenv("OZAKI_SHADER_DIR");
            char *saved_env = prev_env ? strdup(prev_env) : NULL;
            setenv("OZAKI_SHADER_DIR", "csrc/metal/shaders", 1);

            char err[256] = {0};
            ozaki_metal_ctx_t *fresh = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err, sizeof(err));
            CHECK(fresh != NULL, "6a fresh ctx with relative OZAKI_SHADER_DIR: %s", err);
            if (fresh) {
                int moved = (chdir("/") == 0);
                CHECK(moved, "6a chdir('/') succeeded");
                if (moved) {
                    const ozaki_complex64_t A = {2.0, 1.0};
                    const ozaki_complex64_t B = {3.0, 4.0};
                    ozaki_complex64_t C = {777.0, 777.0};
                    ozaki_metal_zgemm_options_t opt;
                    ozaki_zgemm_options_init(&opt);
                    opt.s = 18;
                    opt.backend = OZAKI_BACKEND_METAL;
                    opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
                    int rc2m = ozaki_metal_zgemm_blas(
                        fresh, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        1, 1, 1, (ozaki_complex64_t){1.0, 0.0}, &A, 1, &B, 1,
                        (ozaki_complex64_t){0.0, 0.0}, &C, 1, &opt, NULL);
                    CHECK(rc2m == 0 && fabs(C.re - 2.0) < 1e-12 && fabs(C.im - 11.0) < 1e-12,
                          "6a lazy 2M after chdir('/') rc=%d got (%g,%g)", rc2m, C.re, C.im);

                    /* 4M prepare_b on a second fresh ctx before any 2M call */
                    ozaki_metal_zgemm_options_t opt4m;
                    ozaki_zgemm_options_init(&opt4m);
                    opt4m.s = 16;
                    opt4m.backend = OZAKI_BACKEND_METAL;
                    opt4m.zgemm_algo = OZAKI_ZGEMM_ALGO_4M;
                    ozaki_metal_prepared_b_zgemm_t *pb4m = NULL;
                    int rcpb = ozaki_metal_prepare_b_zgemm(
                        fresh, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, 1, 1, &B, 1, &opt4m, &pb4m);
                    CHECK(rcpb == 0 && pb4m != NULL, "6a 4M prepare_b after chdir('/') rc=%d", rcpb);
                    if (pb4m) {
                        ozaki_complex64_t C4 = {0.0, 0.0};
                        int rc4 = ozaki_metal_zgemm_prepared_b(
                            fresh, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, 1, 1, 1,
                            (ozaki_complex64_t){1.0, 0.0}, &A, 1, pb4m,
                            (ozaki_complex64_t){0.0, 0.0}, &C4, 1, &opt4m, NULL);
                        CHECK(rc4 == 0 && fabs(C4.re - 2.0) < 1e-12 && fabs(C4.im - 11.0) < 1e-12,
                              "6a 4M prepared_b run rc=%d got (%g,%g)", rc4, C4.re, C4.im);
                        ozaki_metal_prepared_b_zgemm_destroy(pb4m);
                    }
                    (void)chdir(orig_cwd);
                }
                ozaki_metal_destroy(fresh);
            }
            if (saved_env) {
                setenv("OZAKI_SHADER_DIR", saved_env, 1);
                free(saved_env);
            } else {
                unsetenv("OZAKI_SHADER_DIR");
            }
        }
    }

    /* 6b: P3-2 env-forced backend ignores unused AUTO_MIN_FLOPS / TILE_SWIZZLE_LOG2. */
    {
        const ozaki_complex64_t A = {2.0, 0.0};
        const ozaki_complex64_t B = {3.0, 0.0};
        ozaki_complex64_t C = {0.0, 0.0};
        ozaki_metal_zgemm_options_t opt;
        ozaki_zgemm_options_init(&opt);
        opt.backend = OZAKI_BACKEND_AUTO;

        setenv("OZAKI_BACKEND", "cpu_neon", 1);
        setenv("OZAKI_TILE_SWIZZLE_LOG2", "99", 1);
        setenv("OZAKI_AUTO_MIN_FLOPS", "not_a_number", 1);
        CHECK(ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     1, 1, 1, (ozaki_complex64_t){1.0, 0.0}, &A, 1, &B, 1,
                                     (ozaki_complex64_t){0.0, 0.0}, &C, 1, &opt, NULL) == 0 &&
              C.re == 6.0 && C.im == 0.0,
              "6b ZGEMM OZAKI_BACKEND=cpu_neon ignores invalid swizzle & min_flops");

        unsetenv("OZAKI_TILE_SWIZZLE_LOG2");
        setenv("OZAKI_BACKEND", "metal", 1);
        C = (ozaki_complex64_t){0.0, 0.0};
        CHECK(ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     1, 1, 1, (ozaki_complex64_t){1.0, 0.0}, &A, 1, &B, 1,
                                     (ozaki_complex64_t){0.0, 0.0}, &C, 1, &opt, NULL) == 0 &&
              fabs(C.re - 6.0) < 1e-12 && fabs(C.im) < 1e-12,
              "6b ZGEMM OZAKI_BACKEND=metal ignores invalid min_flops");

        unsetenv("OZAKI_BACKEND");
        unsetenv("OZAKI_AUTO_MIN_FLOPS");
    }
}

static void test_group7_wave1_specialized_2m_and_col_scale(ozaki_metal_ctx_t *ctx) {
    printf("[Group 7] Wave 1 specialized s=15,16,18 absorbed-CRT (vec2 & epilogue), multi-chunk col-scale, GCD pack...\n");
    uint64_t seed = 0x51A7E20261204ULL;
    const ozaki_complex64_t canary = {make_nan_canary(0x70001), make_nan_canary(0x70002)};

    /* 7a. Bit-exact parity of fast_vec2 (even N, a=(1,0), b=(0,0), RowMajor) + multi-chunk col_scale (K=300)
     * across s=15, 16, 18 vs C11 ozaki_zgemm_ref (exact integer & continuous). */
    const int s_vals[3] = {15, 16, 18};
    const int M = 36, N = 64, K = 300;
    ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)M * K, sizeof(*A));
    ozaki_complex64_t *B = (ozaki_complex64_t *)calloc((size_t)K * N, sizeof(*B));
    ozaki_complex64_t *C_gpu = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_gpu));
    ozaki_complex64_t *C_ref = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_ref));
    ozaki_complex64_t *C_c11 = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_c11));
    fill_z_canary(A, M, K, K, &seed, 0, canary);
    fill_z_canary(B, K, N, N, &seed, 0, canary);

    const ozaki_complex64_t one = {1.0, 0.0};
    const ozaki_complex64_t zero = {0.0, 0.0};
    run_truth_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                    one, A, K, B, N, zero, C_ref, N);

    for (int si = 0; si < 3; si++) {
        int s = s_vals[si];
        poison_z_active(C_gpu, M, N, N, canary);
        ozaki_metal_zgemm_options_t opt;
        ozaki_zgemm_options_init(&opt);
        opt.s = s;
        opt.backend = OZAKI_BACKEND_METAL;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        opt.collect_timeline = OZAKI_METAL_TIMELINE_STAGES;
        ozaki_metal_stage_event_t evs[16];
        ozaki_metal_zgemm_info_t info = {0};
        info.profile.events = evs;
        info.profile.event_capacity = 16;

        int rc = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
            one, A, K, B, N, zero, C_gpu, N, &opt, &info);
        CHECK(rc == 0 && info.actual_s == s && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_2M,
              "G7a fast_vec2 s=%d rc=%d", s, rc);

        int rc_c11 = ozaki_zgemm_ref(
            OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
            one, A, K, B, N, zero, C_c11, N, s, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 1024);
        CHECK(rc_c11 == 0, "G7a ozaki_zgemm_ref s=%d rc=%d", s, rc_c11);
        CHECK(z_bit_equal_active(C_gpu, C_c11, M, N, N),
              "G7a fast_vec2 s=%d bit-exact parity vs C11 ref failed", s);

        double err = max_rel_err_z(C_gpu, C_ref, M, N, N);
        double tol = (s == 15) ? 1e-13 : 1e-14;
        CHECK(err <= tol, "G7a fast_vec2 s=%d max_rel_err=%.3e > %.1e", s, err, tol);
    }

    /* 7b. Specialized epilogue s=15,16,18 across pure-real, pure-imag, general alpha/beta & ColMajor. */
    const ozaki_complex64_t alphas_7b[6] = {
        {-1.0, 0.0}, {2.0, 0.0}, {0.0, 1.0}, {0.0, -0.3}, {0.1, 0.0}, {0.1, -0.3}
    };
    const ozaki_complex64_t betas_7b[5] = {
        {0.0, 0.0}, {1.0, 0.0}, {-1.0, 0.0}, {0.5, 0.0}, {0.5, -0.25}
    };
    ozaki_complex64_t *C0 = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C0));
    fill_z_canary(C0, M, N, N, &seed, 0, canary);
    for (int si = 0; si < 3; si++) {
        int s = s_vals[si];
        for (int ci = 0; ci < 6; ci++) {
            ozaki_complex64_t al = alphas_7b[ci];
            ozaki_complex64_t be = betas_7b[ci % 5];
            int ord = (ci % 2 == 0) ? OZAKI_ROW_MAJOR : OZAKI_COL_MAJOR;
            int ta = (ci % 3 == 0) ? OZAKI_NO_TRANS : ((ci % 3 == 1) ? OZAKI_TRANS : OZAKI_CONJ_TRANS);
            int tb = ((ci + 1) % 3 == 0) ? OZAKI_NO_TRANS : (((ci + 1) % 3 == 1) ? OZAKI_TRANS : OZAKI_CONJ_TRANS);
            int ao, ai, bo, bi, co, ci_d;
            phys_dims(ord, ta, M, K, &ao, &ai);
            phys_dims(ord, tb, K, N, &bo, &bi);
            phys_dims(ord, OZAKI_NO_TRANS, M, N, &co, &ci_d);
            memcpy(C_gpu, C0, (size_t)M * N * sizeof(*C0));
            memcpy(C_c11, C0, (size_t)M * N * sizeof(*C0));
            ozaki_metal_zgemm_options_t opt;
            ozaki_zgemm_options_init(&opt);
            opt.s = s;
            opt.backend = OZAKI_BACKEND_METAL;
            opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
            int rc = ozaki_metal_zgemm_blas(ctx, ord, ta, tb, M, N, K, al, A, ai, B, bi, be, C_gpu, ci_d, &opt, NULL);
            int rc11 = ozaki_zgemm_ref(ord, ta, tb, M, N, K, al, A, ai, B, bi, be, C_c11, ci_d,
                                       s, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 1024);
            CHECK(rc == 0 && rc11 == 0 && z_bit_equal_active(C_gpu, C_c11, co, ci_d, ci_d),
                  "G7b epilogue s=%d ci=%d ord=%d ta=%d tb=%d bit-exact parity failed (rc=%d rc11=%d)",
                  s, ci, ord, ta, tb, rc, rc11);
        }
    }

    /* 7c. Multi-chunk col_scale non-finite & imbalance in chunk 1 (k=280) on RowMajor NoTrans B. */
    {
        ozaki_complex64_t *B_bad = (ozaki_complex64_t *)malloc((size_t)K * N * sizeof(*B_bad));
        memcpy(B_bad, B, (size_t)K * N * sizeof(*B_bad));
        B_bad[(size_t)280 * N + 17].im = NAN;
        memcpy(C_gpu, C0, (size_t)M * N * sizeof(*C0));
        ozaki_metal_zgemm_options_t opt;
        ozaki_zgemm_options_init(&opt);
        opt.s = 18;
        opt.backend = OZAKI_BACKEND_METAL;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        int rc = ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                        M, N, K, one, A, K, B_bad, N, zero, C_gpu, N, &opt, NULL);
        CHECK(rc == -1 && z_bit_equal_active(C_gpu, C0, M, N, N),
              "G7c col_chunked nonfinite at k=280 must reject leaving C untouched (rc=%d)", rc);

        /* Scale imbalance in B column 11 (Re ~ 1, Im ~ 1e-12 across all k) under AUTO -> 4M fallback */
        memcpy(B_bad, B, (size_t)K * N * sizeof(*B_bad));
        for (int k = 0; k < K; k++) {
            B_bad[(size_t)k * N + 11].im *= 1e-12;
        }
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_AUTO;
        ozaki_metal_zgemm_info_t info = {0};
        rc = ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                    M, N, K, one, A, K, B_bad, N, zero, C_gpu, N, &opt, &info);
        CHECK(rc == 0 && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M && info.fell_back_imbalance == 1,
              "G7c col_chunked imbalance expected 4M fallback (rc=%d algo=%d imb=%d)",
              rc, info.actual_zgemm_algo, info.fell_back_imbalance);
        free(B_bad);
    }

    /* 7d. GCD-parallel strided pack/unpack on >256KB unaligned strided matrices with padding canaries. */
    {
        const int M3 = 160, N3 = 160, K3 = 160;
        const int lda3 = K3 + 7, ldb3 = N3 + 11, ldc3 = N3 + 5;
        ozaki_complex64_t *A3 = (ozaki_complex64_t *)calloc((size_t)M3 * lda3, sizeof(*A3));
        ozaki_complex64_t *B3 = (ozaki_complex64_t *)calloc((size_t)K3 * ldb3, sizeof(*B3));
        ozaki_complex64_t *C3 = (ozaki_complex64_t *)calloc((size_t)M3 * ldc3, sizeof(*C3));
        ozaki_complex64_t *C3_ref = (ozaki_complex64_t *)calloc((size_t)M3 * ldc3, sizeof(*C3_ref));
        fill_z_canary(A3, M3, K3, lda3, &seed, 1, canary);
        fill_z_canary(B3, K3, N3, ldb3, &seed, 1, canary);
        fill_z_canary(C3, M3, N3, ldc3, &seed, 1, canary);
        memcpy(C3_ref, C3, (size_t)M3 * ldc3 * sizeof(*C3));

        ozaki_metal_zgemm_options_t opt;
        ozaki_zgemm_options_init(&opt);
        opt.s = 18;
        opt.backend = OZAKI_BACKEND_METAL;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        ozaki_complex64_t beta1 = {1.0, 0.0};
        int rc = ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                        M3, N3, K3, one, A3, lda3, B3, ldb3, beta1, C3, ldc3, &opt, NULL);
        int rc_cpu = ozaki_cpu_neon_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                          M3, N3, K3, one, A3, lda3, B3, ldb3, beta1, C3_ref, ldc3);
        CHECK(rc == 0 && rc_cpu == 0, "G7d GCD strided pack rc=%d rc_cpu=%d", rc, rc_cpu);
        verify_z_canary(C3, M3, N3, ldc3, canary, "G7d GCD strided pack");
        CHECK(z_value_exact_active(C3, C3_ref, M3, N3, ldc3), "G7d GCD strided exact mismatch");
        free(A3); free(B3); free(C3); free(C3_ref);
    }

    free(A); free(B); free(C0); free(C_gpu); free(C_ref); free(C_c11);
}

static void test_group8_wave2_4m_gpu_and_lazy_prepare_b(ozaki_metal_ctx_t *ctx) {
    printf("[Group 8] Wave 2 4M GPU deint/epilogue, zero-Im pruning, lazy prepare_b & close-alpha single rounding...\n");
    uint64_t seed = 0x8A7E220261204ULL;
    const ozaki_complex64_t canary = {make_nan_canary(0x80001), make_nan_canary(0x80002)};
    const ozaki_complex64_t one = {1.0, 0.0};
    const ozaki_complex64_t zero = {0.0, 0.0};

    /* 8a. 4M zero-Im pruning (1, 2, 4 sub-DGEMMs) + all-zero operand vs MPFR. */
    {
        const int M = 24, N = 26, K = 32;
        ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)M * K, sizeof(*A));
        ozaki_complex64_t *B = (ozaki_complex64_t *)calloc((size_t)K * N, sizeof(*B));
        ozaki_complex64_t *C0 = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C0));
        ozaki_complex64_t *C_got = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_got));
        ozaki_complex64_t *C_ref = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_ref));
        fill_z_canary(C0, M, N, N, &seed, 1, canary);

        const int expected_panels[5] = {4, 2, 2, 1, 1};
        for (int mode = 0; mode < 5; mode++) {
            fill_z_canary(A, M, K, K, &seed, 1, canary);
            fill_z_canary(B, K, N, N, &seed, 1, canary);
            if (mode == 1) { /* B pure-real -> 2 sub-DGEMMs */
                for (int i = 0; i < K * N; i++) B[i].im = 0.0;
            } else if (mode == 2) { /* A pure-imag -> 2 sub-DGEMMs */
                for (int i = 0; i < M * K; i++) A[i].re = 0.0;
            } else if (mode == 3) { /* A & B pure-real -> 1 sub-DGEMM */
                for (int i = 0; i < M * K; i++) A[i].im = 0.0;
                for (int i = 0; i < K * N; i++) B[i].im = 0.0;
            } else if (mode == 4) { /* A all-zero -> 0 sub-DGEMMs (panel_count clamped to 1) */
                memset(A, 0, (size_t)M * K * sizeof(*A));
            }

            ozaki_complex64_t al = (mode % 2 == 0) ? (ozaki_complex64_t){0.5, -0.25} : one;
            ozaki_complex64_t be = (mode % 2 == 0) ? (ozaki_complex64_t){0.25, 0.5} : zero;
            memcpy(C_got, C0, (size_t)M * N * sizeof(*C0));
            memcpy(C_ref, C0, (size_t)M * N * sizeof(*C0));

            ozaki_metal_zgemm_options_t opt;
            ozaki_zgemm_options_init(&opt);
            opt.s = 16;
            opt.backend = OZAKI_BACKEND_METAL;
            opt.zgemm_algo = OZAKI_ZGEMM_ALGO_4M;
            ozaki_metal_zgemm_info_t info = {0};
            int rc = ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                            M, N, K, al, A, K, B, N, be, C_got, N, &opt, &info);
            run_truth_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            M, N, K, al, A, K, B, N, be, C_ref, N);
            CHECK(rc == 0 && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M &&
                  info.profile.panel_count == expected_panels[mode],
                  "G8a mode=%d rc=%d panels=%d exp=%d", mode, rc, info.profile.panel_count, expected_panels[mode]);
            CHECK(z_value_exact_active(C_got, C_ref, M, N, N), "G8a mode=%d exact mismatch", mode);
        }
        free(A); free(B); free(C0); free(C_got); free(C_ref);
    }

    /* 8b. Lazy prepare_b(AUTO): balanced 2M -> imbalanced A triggers lazy 4M -> repeated 4M reuse,
     * plus imbalanced multi-chunk B (K=300) and chunk-1 NaN rejection. */
    {
        const int M = 28, N = 32, K = 300;
        ozaki_complex64_t *A_bal = (ozaki_complex64_t *)calloc((size_t)M * K, sizeof(*A_bal));
        ozaki_complex64_t *A_imb = (ozaki_complex64_t *)calloc((size_t)M * K, sizeof(*A_imb));
        ozaki_complex64_t *B_bal = (ozaki_complex64_t *)calloc((size_t)K * N, sizeof(*B_bal));
        ozaki_complex64_t *C_got = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_got));
        ozaki_complex64_t *C_ref = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_ref));
        fill_z_canary(A_bal, M, K, K, &seed, 0, canary);
        fill_z_canary(B_bal, K, N, N, &seed, 0, canary);
        memcpy(A_imb, A_bal, (size_t)M * K * sizeof(*A_bal));
        for (int k = 0; k < K; k++) A_imb[(size_t)3 * K + k].im *= 1e-12;

        ozaki_metal_zgemm_options_t opt;
        ozaki_zgemm_options_init(&opt);
        opt.s = 18;
        opt.backend = OZAKI_BACKEND_METAL;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_AUTO;
        ozaki_metal_prepared_b_zgemm_t *pb = NULL;
        CHECK(ozaki_metal_prepare_b_zgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, K, N, B_bal, N, &opt, &pb) == 0 && pb != NULL,
              "G8b prepare_b(AUTO) balanced K=300 failed");
        if (pb) {
            /* 1st call: balanced -> runs 2M without building 4M */
            ozaki_metal_zgemm_info_t info1 = {0};
            int rc1 = ozaki_metal_zgemm_prepared_b(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, M, N, K,
                                                   one, A_bal, K, pb, zero, C_got, N, &opt, &info1);
            CHECK(rc1 == 0 && info1.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_2M && info1.fell_back_imbalance == 0,
                  "G8b balanced call expected 2M (rc=%d algo=%d)", rc1, info1.actual_zgemm_algo);

            /* 2nd call: imbalanced A -> lazily builds 4M and runs 4M */
            ozaki_metal_zgemm_info_t info2 = {0};
            int rc2 = ozaki_metal_zgemm_prepared_b(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, M, N, K,
                                                   one, A_imb, K, pb, zero, C_got, N, &opt, &info2);
            run_truth_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                            one, A_imb, K, B_bal, N, zero, C_ref, N);
            CHECK(rc2 == 0 && info2.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M && info2.fell_back_imbalance == 1,
                  "G8b imbalanced A call expected lazy 4M (rc=%d algo=%d imb=%d)",
                  rc2, info2.actual_zgemm_algo, info2.fell_back_imbalance);
            CHECK(max_rel_err_z(C_got, C_ref, M, N, N) <= 1e-14, "G8b lazy 4M accuracy degraded");

            /* 3rd call: explicit 4M reuses cached lazy 4M bit-identically */
            ozaki_complex64_t *C_got2 = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_got2));
            ozaki_metal_zgemm_options_t opt4 = opt;
            opt4.s = 16;
            opt4.zgemm_algo = OZAKI_ZGEMM_ALGO_4M;
            ozaki_metal_zgemm_info_t info3 = {0};
            int rc3 = ozaki_metal_zgemm_prepared_b(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, M, N, K,
                                                   one, A_imb, K, pb, zero, C_got2, N, &opt4, &info3);
            CHECK(rc3 == 0 && info3.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M &&
                  z_bit_equal_active(C_got, C_got2, M, N, N),
                  "G8b cached 4M reuse bit-parity failed (rc=%d)", rc3);
            free(C_got2);
            ozaki_metal_prepared_b_zgemm_destroy(pb);
        }

        /* Non-finite B in chunk 1 (k=280) must be rejected by GPU prepare_b */
        B_bal[(size_t)280 * N + 9].re = NAN;
        ozaki_metal_prepared_b_zgemm_t *pb_bad = NULL;
        CHECK(ozaki_metal_prepare_b_zgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, K, N, B_bal, N, &opt, &pb_bad) == -1 &&
              pb_bad == NULL, "G8b prepare_b chunk-1 NaN must reject");

        free(A_bal); free(A_imb); free(B_bal); free(C_got); free(C_ref);
    }

    /* 8c. Close-exponent complex alpha (|exp1-exp2| in {0, 2, 16, 32, 33}) single rounding vs MPFR. */
    {
        const ozaki_complex64_t alphas_8c[5] = {
            {0.1, -0.3},
            {0x1.0000004p0, -0x1.0000003p-2},
            {0x1.0000004p0,  0x1.0000003p-16},
            {0x1.0000004p0, -0x1.0000003p-32},
            {0x1.0000004p0, -0x1.0000003p-33},
        };
        const ozaki_complex64_t a = {0x1.23456789abcdp0, -0x1.fedcba987654p0};
        const ozaki_complex64_t b = {0x1.111111111111p0,  0x1.333333333333p0};
        ozaki_metal_zgemm_options_t opt;
        ozaki_zgemm_options_init(&opt);
        opt.s = 18;
        opt.backend = OZAKI_BACKEND_METAL;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        for (int i = 0; i < 5; i++) {
            ozaki_complex64_t got = canary, ref_c11 = canary;
            int rc = ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                            1, 1, 1, alphas_8c[i], &a, 1, &b, 1, zero, &got, 1, &opt, NULL);
            int rcr = ozaki_zgemm_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                      1, 1, 1, alphas_8c[i], &a, 1, &b, 1, zero, &ref_c11, 1,
                                      18, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 1024);
            CHECK(rc == 0 && rcr == 0 &&
                  f64_bits(got.re) == f64_bits(ref_c11.re) && f64_bits(got.im) == f64_bits(ref_c11.im),
                  "G8c close-alpha case %d vs C11 ref bit mismatch got=(%a,%a) ref=(%a,%a)",
                  i, got.re, got.im, ref_c11.re, ref_c11.im);
#ifdef OZAKI_HAVE_MPFR
            ozaki_complex64_t ref = canary;
            run_truth_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            1, 1, 1, alphas_8c[i], &a, 1, &b, 1, zero, &ref, 1);
            CHECK(f64_bits(got.re) == f64_bits(ref.re) && f64_bits(got.im) == f64_bits(ref.im),
                  "G8c close-alpha case %d vs MPFR bit mismatch got=(%a,%a) ref=(%a,%a)",
                  i, got.re, got.im, ref.re, ref.im);
#endif
        }
    }
}

static void test_group9_wave3_mpanel_streaming(ozaki_metal_ctx_t *ctx) {
    printf("[Group 9] Wave 3 2M M-panel streaming, 2-slot double-buffering, pre-write & split-stage...\n");
    uint64_t seed = 0x5741564533ULL;
    const ozaki_complex64_t one = {1.0, 0.0};
    const ozaki_complex64_t zero = {0.0, 0.0};
    const ozaki_complex64_t gen_a = {0.3, -0.7};
    const ozaki_complex64_t gen_b = {-0.25, 0.5};
    const ozaki_complex64_t canary = {-999.25, 777.5};

    /* Save existing OZAKI_Z2M_PANEL_ROWS if any */
    const char *orig_env = getenv("OZAKI_Z2M_PANEL_ROWS");
    char saved_env[64] = {0};
    int had_env = 0;
    if (orig_env) {
        strncpy(saved_env, orig_env, sizeof(saved_env) - 1);
        had_env = 1;
    }

    /* 9a. 3-panel (M=310, panel_rows=128 -> panels 128+128+54, 2 slots) bit-exact parity vs full-matrix
     * across RowMajor/ColMajor, trans combos, (a=1,b=0) & general (a,b), FAST & ACCU, and prepare_b. */
    {
        const int M = 310, N = 48, K = 40;
        const int orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
        const int ta_list[4] = {OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_NO_TRANS, OZAKI_CONJ_TRANS};
        const int tb_list[4] = {OZAKI_NO_TRANS, OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_CONJ_TRANS};

        for (int oi = 0; oi < 2; oi++) {
            int ord = orders[oi];
            for (int ti = 0; ti < 4; ti++) {
                int ta = ta_list[ti], tb = tb_list[ti];
                int ao, ai, bo, bi, co, ci;
                phys_dims(ord, ta, M, K, &ao, &ai);
                phys_dims(ord, tb, K, N, &bo, &bi);
                phys_dims(ord, OZAKI_NO_TRANS, M, N, &co, &ci);
                int lda = ai + 2, ldb = bi + 3, ldc = ci + 1;

                ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)ao * lda, sizeof(*A));
                ozaki_complex64_t *B = (ozaki_complex64_t *)calloc((size_t)bo * ldb, sizeof(*B));
                ozaki_complex64_t *C0 = (ozaki_complex64_t *)calloc((size_t)co * ldc, sizeof(*C0));
                ozaki_complex64_t *C_full = (ozaki_complex64_t *)calloc((size_t)co * ldc, sizeof(*C_full));
                ozaki_complex64_t *C_pan  = (ozaki_complex64_t *)calloc((size_t)co * ldc, sizeof(*C_pan));
                ozaki_complex64_t *C_ref  = (ozaki_complex64_t *)calloc((size_t)co * ldc, sizeof(*C_ref));

                fill_z_canary(A, ao, ai, lda, &seed, 0, canary);
                fill_z_canary(B, bo, bi, ldb, &seed, 0, canary);
                fill_z_canary(C0, co, ci, ldc, &seed, 0, canary);

                for (int ab = 0; ab < 2; ab++) {
                    ozaki_complex64_t al = (ab == 0) ? one : gen_a;
                    ozaki_complex64_t be = (ab == 0) ? zero : gen_b;
                    memcpy(C_full, C0, (size_t)co * ldc * sizeof(*C0));
                    memcpy(C_pan,  C0, (size_t)co * ldc * sizeof(*C0));
                    memcpy(C_ref,  C0, (size_t)co * ldc * sizeof(*C0));

                    ozaki_metal_zgemm_options_t opt;
                    ozaki_zgemm_options_init(&opt);
                    opt.s = 18;
                    opt.backend = OZAKI_BACKEND_METAL;
                    opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
                    opt.scale_mode = (ti == 3 && ab == 1) ? OZAKI_SCALE_ACCU : OZAKI_SCALE_FAST;

                    setenv("OZAKI_Z2M_PANEL_ROWS", "-1", 1);
                    ozaki_metal_zgemm_info_t info_full = {0};
                    int rc_f = ozaki_metal_zgemm_blas(ctx, ord, ta, tb, M, N, K,
                                                      al, A, lda, B, ldb, be, C_full, ldc, &opt, &info_full);

                    setenv("OZAKI_Z2M_PANEL_ROWS", "128", 1);
                    ozaki_metal_zgemm_info_t info_pan = {0};
                    int rc_p = ozaki_metal_zgemm_blas(ctx, ord, ta, tb, M, N, K,
                                                      al, A, lda, B, ldb, be, C_pan, ldc, &opt, &info_pan);

                    CHECK(rc_f == 0 && rc_p == 0 &&
                          info_full.profile.panel_count == 1 && info_full.profile.slot_count == 1 &&
                          info_pan.profile.panel_rows == 128 && info_pan.profile.panel_count == 3 &&
                          info_pan.profile.slot_count == 2,
                          "G9a ord=%d ti=%d ab=%d panel telemetry mismatch (rc=%d/%d pc=%d sc=%d pr=%d)",
                          ord, ti, ab, rc_f, rc_p, info_pan.profile.panel_count,
                          info_pan.profile.slot_count, info_pan.profile.panel_rows);
                    CHECK(z_bit_equal_active(C_full, C_pan, co, ci, ldc),
                          "G9a ord=%d ti=%d ab=%d M-panel != full-matrix bit-exact!", ord, ti, ab);

                    if (ti == 0) {
                        run_truth_zgemm(ord, ta, tb, M, N, K, al, A, lda, B, ldb, be, C_ref, ldc);
                        double rel = max_rel_err_z(C_pan, C_ref, co, ci, ldc);
                        CHECK(rel <= 2e-15, "G9a ord=%d ab=%d rel=%.3e > 2e-15", ord, ab, rel);
                    }
                }

                /* Also test prepared_b with M-panel streaming on oi=0, ti=0 */
                if (oi == 0 && ti == 0) {
                    ozaki_metal_zgemm_options_t opt;
                    ozaki_zgemm_options_init(&opt);
                    opt.s = 18;
                    opt.backend = OZAKI_BACKEND_METAL;
                    opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
                    ozaki_metal_prepared_b_zgemm_t *pb = NULL;
                    CHECK(ozaki_metal_prepare_b_zgemm(ctx, ord, tb, K, N, B, ldb, &opt, &pb) == 0 && pb,
                          "G9a prepare_b failed");
                    memcpy(C_pan, C0, (size_t)co * ldc * sizeof(*C0));
                    ozaki_metal_zgemm_info_t info_pb = {0};
                    setenv("OZAKI_Z2M_PANEL_ROWS", "128", 1);
                    int rc_pb = ozaki_metal_zgemm_prepared_b(
                        ctx, ord, ta, M, N, K, gen_a, A, lda, pb, gen_b, C_pan, ldc, &opt, &info_pb);
                    CHECK(rc_pb == 0 && info_pb.profile.panel_count == 3 && info_pb.profile.slot_count == 2 &&
                          z_bit_equal_active(C_full, C_pan, co, ci, ldc),
                          "G9a prepare_b M-panel bit-parity failed (rc=%d pc=%d)", rc_pb, info_pb.profile.panel_count);
                    ozaki_metal_prepared_b_zgemm_destroy(pb);
                }

                free(A); free(B); free(C0); free(C_full); free(C_pan); free(C_ref);
            }
        }
    }

    /* 9b. Pre-write non-finite contract & imbalance fallback triggered ONLY in the LAST panel (row=309)! */
    {
        const int M = 310, N = 32, K = 32;
        const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
        const size_t a_bytes = ((size_t)M * K * sizeof(ozaki_complex64_t) + ps - 1) & ~(ps - 1);
        const size_t b_bytes = ((size_t)K * N * sizeof(ozaki_complex64_t) + ps - 1) & ~(ps - 1);
        const size_t c_bytes = ((size_t)M * N * sizeof(ozaki_complex64_t) + ps - 1) & ~(ps - 1);
        ozaki_complex64_t *A = NULL, *B = NULL, *C = NULL, *C_orig = NULL;
        CHECK(posix_memalign((void **)&A, ps, a_bytes) == 0 &&
              posix_memalign((void **)&B, ps, b_bytes) == 0 &&
              posix_memalign((void **)&C, ps, c_bytes) == 0 &&
              posix_memalign((void **)&C_orig, ps, c_bytes) == 0,
              "G9b posix_memalign failed");
        memset(A, 0, a_bytes); memset(B, 0, b_bytes); memset(C, 0, c_bytes);
        fill_z_canary(A, M, K, K, &seed, 0, canary);
        fill_z_canary(B, K, N, N, &seed, 0, canary);
        fill_z_canary(C, M, N, N, &seed, 0, canary);
        memcpy(C_orig, C, c_bytes);

        setenv("OZAKI_Z2M_PANEL_ROWS", "128", 1);

        /* Case 1: NaN in A at LAST row (panel 2 of 3) with page-aligned NoCopy C! */
        ozaki_complex64_t saved_a = A[(size_t)(M - 1) * K + (K - 1)];
        A[(size_t)(M - 1) * K + (K - 1)].re = NAN;
        ozaki_metal_zgemm_options_t opt;
        ozaki_zgemm_options_init(&opt);
        opt.s = 18;
        opt.backend = OZAKI_BACKEND_METAL;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        int rc_nan_a = ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                              M, N, K, one, A, K, B, N, zero, C, N, &opt, NULL);
        CHECK(rc_nan_a == -1 && z_bit_equal_active(C, C_orig, M, N, N),
              "G9b NaN in last panel of A must reject AND leave panel 0..2 of C untouched (rc=%d)", rc_nan_a);

        /* AUTO fallback on NaN in last panel */
        opt.backend = OZAKI_BACKEND_AUTO;
        opt.auto_min_flops = 1;
        ozaki_metal_zgemm_info_t info_auto = {0};
        int rc_auto = ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             M, N, K, one, A, K, B, N, zero, C, N, &opt, &info_auto);
        CHECK(rc_auto == 0 && info_auto.fell_back_nonfinite == 1 &&
              info_auto.actual_backend != OZAKI_BACKEND_METAL,
              "G9b AUTO NaN in last panel fallback failed (rc=%d fb=%d be=%d)",
              rc_auto, info_auto.fell_back_nonfinite, info_auto.actual_backend);

        /* Restore A and C; Case 2: Inf in C0 at LAST row (beta != 0) */
        A[(size_t)(M - 1) * K + (K - 1)] = saved_a;
        memcpy(C, C_orig, c_bytes);
        C[(size_t)(M - 1) * N + (N - 1)].im = INFINITY;
        memcpy(C_orig, C, c_bytes);
        opt.backend = OZAKI_BACKEND_METAL;
        int rc_inf_c = ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                              M, N, K, one, A, K, B, N, gen_b, C, N, &opt, NULL);
        CHECK(rc_inf_c == -1 && z_bit_equal_active(C, C_orig, M, N, N),
              "G9b Inf in last panel of C0 must reject AND leave C untouched (rc=%d)", rc_inf_c);

        /* Restore C; Case 3: Imbalance ONLY in LAST row (panel 2 of 3) triggers clean 4M fallback! */
        C[(size_t)(M - 1) * N + (N - 1)].im = 0.25;
        memcpy(C_orig, C, c_bytes);
        for (int k = 0; k < K; k++) {
            A[(size_t)(M - 1) * K + k].re = 1.0 + 0.1 * (double)k;
            A[(size_t)(M - 1) * K + k].im = 1e-12 * (1.0 + 0.1 * (double)k);
        }
        ozaki_complex64_t *C_ref = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_ref));
        memcpy(C_ref, C_orig, (size_t)M * N * sizeof(*C_ref));
        run_truth_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        M, N, K, one, A, K, B, N, zero, C_ref, N);
        opt.backend = OZAKI_BACKEND_METAL;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_AUTO;
        ozaki_metal_zgemm_info_t info_imb = {0};
        int rc_imb = ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                            M, N, K, one, A, K, B, N, zero, C, N, &opt, &info_imb);
        double rel_imb = max_rel_err_z(C, C_ref, M, N, N);
        CHECK(rc_imb == 0 && info_imb.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M &&
              info_imb.fell_back_imbalance == 1 && rel_imb <= 1e-14,
              "G9b last-panel imbalance fallback failed (rc=%d algo=%d imb=%d rel=%.3e)",
              rc_imb, info_imb.actual_zgemm_algo, info_imb.fell_back_imbalance, rel_imb);

        /* Case 4: Split-stage timeline profiling + workspace reduction check (M=640, panel=128 vs full) */
        free(C_ref); free(A); free(B); free(C); free(C_orig);
    }

    /* 9c. Split-stage timeline profiling & workspace reduction with M-panel streaming */
    {
        const int M = 640, N = 64, K = 64;
        ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)M * K, sizeof(*A));
        ozaki_complex64_t *B = (ozaki_complex64_t *)calloc((size_t)K * N, sizeof(*B));
        ozaki_complex64_t *C_full = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_full));
        ozaki_complex64_t *C_st   = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_st));
        fill_z_canary(A, M, K, K, &seed, 0, canary);
        fill_z_canary(B, K, N, N, &seed, 0, canary);

        ozaki_metal_zgemm_options_t opt;
        ozaki_zgemm_options_init(&opt);
        opt.s = 18;
        opt.backend = OZAKI_BACKEND_METAL;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        opt.collect_timeline = OZAKI_METAL_TIMELINE_STAGES;

        ozaki_metal_stage_event_t ev_full[32] = {{0}};
        ozaki_metal_zgemm_info_t info_full = {0};
        info_full.profile.events = ev_full;
        info_full.profile.event_capacity = 32;
        setenv("OZAKI_Z2M_PANEL_ROWS", "-1", 1);
        int rc_f = ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                          M, N, K, one, A, K, B, N, zero, C_full, N, &opt, &info_full);

        ozaki_metal_stage_event_t ev_st[64] = {{0}};
        ozaki_metal_zgemm_info_t info_st = {0};
        info_st.profile.events = ev_st;
        info_st.profile.event_capacity = 64;
        setenv("OZAKI_Z2M_PANEL_ROWS", "128", 1);
        int rc_s = ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                          M, N, K, one, A, K, B, N, zero, C_st, N, &opt, &info_st);

        CHECK(rc_f == 0 && rc_s == 0 &&
              info_st.profile.panel_count == 5 && info_st.profile.slot_count == 2 &&
              info_st.profile.event_count >= 17 && info_st.profile.gemm_wall_ms > 0.0 &&
              info_st.profile.workspace_bytes < info_full.profile.workspace_bytes &&
              z_bit_equal_active(C_full, C_st, M, N, N),
              "G9c split-stage/workspace failed (rc=%d/%d pc=%d ev=%zu ws=%llu vs %llu)",
              rc_f, rc_s, info_st.profile.panel_count, info_st.profile.event_count,
              (unsigned long long)info_st.profile.workspace_bytes,
              (unsigned long long)info_full.profile.workspace_bytes);

        /* 9d. Ambiguous shift replay (subnormal row in last panel) under M-panel streaming */
        for (int k = 0; k < K; k++) {
            A[(size_t)(M - 1) * K + k].re = ldexp(1.0, -1040);
            A[(size_t)(M - 1) * K + k].im = ldexp(1.0, -1040);
        }
        opt.collect_timeline = OZAKI_METAL_TIMELINE_OFF;
        setenv("OZAKI_Z2M_PANEL_ROWS", "-1", 1);
        ozaki_metal_zgemm_info_t info_amb_f = {0};
        int rc_af = ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                           M, N, K, one, A, K, B, N, zero, C_full, N, &opt, &info_amb_f);
        setenv("OZAKI_Z2M_PANEL_ROWS", "128", 1);
        ozaki_metal_zgemm_info_t info_amb_p = {0};
        int rc_ap = ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                           M, N, K, one, A, K, B, N, zero, C_st, N, &opt, &info_amb_p);
        CHECK(rc_af == 0 && rc_ap == 0 && info_amb_p.profile.panel_count == 5 &&
              z_bit_equal_active(C_full, C_st, M, N, N),
              "G9d M-panel ambiguous shift replay bit-parity failed (rc=%d/%d)", rc_af, rc_ap);

        free(A); free(B); free(C_full); free(C_st);
    }

    if (had_env) {
        setenv("OZAKI_Z2M_PANEL_ROWS", saved_env, 1);
    } else {
        unsetenv("OZAKI_Z2M_PANEL_ROWS");
    }
}

static void test_group10_wave4_4m_preencoded_reuse(ozaki_metal_ctx_t *ctx) {
    printf("[Group 10] Wave 4 4M pre-encoded INT8 plane reuse (uncached & prepare_b) + vec4 check_finite...\n");
    uint64_t seed = 0x5741564534ULL;
    const ozaki_complex64_t gen_a = {0.35, -0.65};
    const ozaki_complex64_t gen_b = {-0.4, 0.25};
    const ozaki_complex64_t canary = {-123.5, 456.25};

    const char *orig_env = getenv("OZAKI_Z4M_PREENCODE");
    char saved_env[64] = {0};
    int had_env = 0;
    if (orig_env) {
        strncpy(saved_env, orig_env, sizeof(saved_env) - 1);
        had_env = 1;
    }

    /* 10a. Bit-exact parity between OZAKI_Z4M_PREENCODE=1 and =0 across layouts, s in {14,16,18,24},
     * uncached B and prepared_b(4m), including odd tail dimensions (M=37, N=41, K=35). */
    {
        const int M = 37, N = 41, K = 35;
        const int orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
        const int ta_list[3] = {OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_CONJ_TRANS};
        const int tb_list[3] = {OZAKI_NO_TRANS, OZAKI_CONJ_TRANS, OZAKI_TRANS};
        const int s_list[4] = {14, 16, 18, 24};

        for (int oi = 0; oi < 2; oi++) {
            int ord = orders[oi];
            for (int ti = 0; ti < 3; ti++) {
                int ta = ta_list[ti], tb = tb_list[ti];
                int ao, ai, bo, bi, co, ci;
                phys_dims(ord, ta, M, K, &ao, &ai);
                phys_dims(ord, tb, K, N, &bo, &bi);
                phys_dims(ord, OZAKI_NO_TRANS, M, N, &co, &ci);
                int lda = ai + 2, ldb = bi + 3, ldc = ci + 1;

                ozaki_complex64_t *A  = (ozaki_complex64_t *)calloc((size_t)ao * lda, sizeof(*A));
                ozaki_complex64_t *B  = (ozaki_complex64_t *)calloc((size_t)bo * ldb, sizeof(*B));
                ozaki_complex64_t *C0 = (ozaki_complex64_t *)calloc((size_t)co * ldc, sizeof(*C0));
                ozaki_complex64_t *C_pe = (ozaki_complex64_t *)calloc((size_t)co * ldc, sizeof(*C_pe));
                ozaki_complex64_t *C_fb = (ozaki_complex64_t *)calloc((size_t)co * ldc, sizeof(*C_fb));

                fill_z_canary(A, ao, ai, lda, &seed, 0, canary);
                fill_z_canary(B, bo, bi, ldb, &seed, 0, canary);
                fill_z_canary(C0, co, ci, ldc, &seed, 0, canary);

                int s_val = s_list[(oi * 3 + ti) % 4];
                ozaki_metal_zgemm_options_t opt;
                ozaki_zgemm_options_init(&opt);
                opt.s = s_val;
                opt.backend = OZAKI_BACKEND_METAL;
                opt.zgemm_algo = OZAKI_ZGEMM_ALGO_4M;

                memcpy(C_pe, C0, (size_t)co * ldc * sizeof(*C0));
                memcpy(C_fb, C0, (size_t)co * ldc * sizeof(*C0));
                ozaki_metal_zgemm_info_t info_pe = {0}, info_fb = {0};

                setenv("OZAKI_Z4M_PREENCODE", "1", 1);
                int rc_pe = ozaki_metal_zgemm_blas(ctx, ord, ta, tb, M, N, K,
                                                   gen_a, A, lda, B, ldb, gen_b, C_pe, ldc, &opt, &info_pe);
                setenv("OZAKI_Z4M_PREENCODE", "0", 1);
                int rc_fb = ozaki_metal_zgemm_blas(ctx, ord, ta, tb, M, N, K,
                                                   gen_a, A, lda, B, ldb, gen_b, C_fb, ldc, &opt, &info_fb);
                CHECK(rc_pe == 0 && rc_fb == 0 &&
                      info_pe.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M &&
                      info_pe.profile.panel_count == 4 &&
                      z_bit_equal_active(C_pe, C_fb, co, ci, ldc),
                      "G10a ord=%d ti=%d s=%d preenc vs fallback mismatch (rc=%d/%d)",
                      ord, ti, s_val, rc_pe, rc_fb);

                /* Also verify prepared_b(4m) uses pre-encoded A + borrowed B_mod bit-exactly! */
                if (ti == 0) {
                    ozaki_metal_prepared_b_zgemm_t *pb = NULL;
                    CHECK(ozaki_metal_prepare_b_zgemm(ctx, ord, tb, K, N, B, ldb, &opt, &pb) == 0 && pb,
                          "G10a ord=%d prepare_b(4m) failed", ord);
                    ozaki_complex64_t *C_pb = (ozaki_complex64_t *)calloc((size_t)co * ldc, sizeof(*C_pb));
                    memcpy(C_pb, C0, (size_t)co * ldc * sizeof(*C0));
                    setenv("OZAKI_Z4M_PREENCODE", "1", 1);
                    ozaki_metal_zgemm_info_t info_pb = {0};
                    int rc_pb = ozaki_metal_zgemm_prepared_b(
                        ctx, ord, ta, M, N, K, gen_a, A, lda, pb, gen_b, C_pb, ldc, &opt, &info_pb);
                    CHECK(rc_pb == 0 && info_pb.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M &&
                          z_bit_equal_active(C_pe, C_pb, co, ci, ldc),
                          "G10a ord=%d prepare_b(4m) preenc bit-parity failed (rc=%d)", ord, rc_pb);
                    free(C_pb);
                    ozaki_metal_prepared_b_zgemm_destroy(pb);
                }

                /* Tail non-finite C0 check (tests vectorized 4-elem/thread check_finite tail!) */
                if (ti == 1) {
                    memcpy(C_pe, C0, (size_t)co * ldc * sizeof(*C0));
                    C_pe[(size_t)(co - 1) * ldc + (ci - 1)].im = NAN;
                    memcpy(C_fb, C_pe, (size_t)co * ldc * sizeof(*C0));
                    setenv("OZAKI_Z4M_PREENCODE", "1", 1);
                    int rc_nf = ozaki_metal_zgemm_blas(ctx, ord, ta, tb, M, N, K,
                                                       gen_a, A, lda, B, ldb, gen_b, C_pe, ldc, &opt, NULL);
                    CHECK(rc_nf == -1 && z_bit_equal_active(C_pe, C_fb, co, ci, ldc),
                          "G10a ord=%d tail NaN in C0 must reject untouched (rc=%d)", ord, rc_nf);
                }

                free(A); free(B); free(C0); free(C_pe); free(C_fb);
            }
        }
    }

    /* 10b. Odd-element & non-64-aligned tiled-swizzle deint_trans + vectorized add/negate tail
     * + overlapped cb_add/cb_mid parity (M=137, N=149, K=131: odd M*N=20413, odd M*K=17947,
     * gx=ceil(131/16)=9 -> partial right swizzle band bw=1, gy=ceil(149/16)=10). */
    {
        const int M = 137, N = 149, K = 131;
        ozaki_complex64_t *A    = (ozaki_complex64_t *)calloc((size_t)M * K, sizeof(*A));
        ozaki_complex64_t *B    = (ozaki_complex64_t *)calloc((size_t)K * N, sizeof(*B));
        ozaki_complex64_t *C0   = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C0));
        ozaki_complex64_t *C_pe = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_pe));
        ozaki_complex64_t *C_fb = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_fb));
        ozaki_complex64_t *C_rf = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_rf));

        fill_z_canary(A, M, K, K, &seed, 0, canary);
        fill_z_canary(B, K, N, N, &seed, 0, canary);
        fill_z_canary(C0, M, N, N, &seed, 0, canary);
        memcpy(C_pe, C0, (size_t)M * N * sizeof(*C0));
        memcpy(C_fb, C0, (size_t)M * N * sizeof(*C0));
        memcpy(C_rf, C0, (size_t)M * N * sizeof(*C0));

        ozaki_metal_zgemm_options_t opt;
        ozaki_zgemm_options_init(&opt);
        opt.s = 16;
        opt.backend = OZAKI_BACKEND_METAL;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_4M;

        setenv("OZAKI_Z4M_PREENCODE", "1", 1);
        int rc_pe = ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                           M, N, K, gen_a, A, K, B, N, gen_b, C_pe, N, &opt, NULL);
        setenv("OZAKI_Z4M_PREENCODE", "0", 1);
        int rc_fb = ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                           M, N, K, gen_a, A, K, B, N, gen_b, C_fb, N, &opt, NULL);
        run_truth_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        M, N, K, gen_a, A, K, B, N, gen_b, C_rf, N);
        double rel = max_rel_err_z(C_pe, C_rf, M, N, N);
#ifdef OZAKI_HAVE_MPFR
        const double g10b_tol = 2e-15;
#else
        const double g10b_tol = 2e-14;
#endif
        CHECK(rc_pe == 0 && rc_fb == 0 && z_bit_equal_active(C_pe, C_fb, M, N, N) && rel <= g10b_tol,
              "G10b odd 137x149x131 swizzled deint_trans + vec2 add/negate parity failed (rc=%d/%d rel=%.3e)",
              rc_pe, rc_fb, rel);

        free(A); free(B); free(C0); free(C_pe); free(C_fb); free(C_rf);
    }

    if (had_env) {
        setenv("OZAKI_Z4M_PREENCODE", saved_env, 1);
    } else {
        unsetenv("OZAKI_Z4M_PREENCODE");
    }
}

static void test_group11_round4_low_s_2m_crt(ozaki_metal_ctx_t *ctx) {
    printf("[Group 11] Round 4 lazy low-s 2M CRT specializations (s=8..14) 0-ULP parity...\n");
    uint64_t seed = 0x4C05520261204ULL;
    const ozaki_complex64_t canary = {make_nan_canary(0xB1001), make_nan_canary(0xB1002)};
    const ozaki_complex64_t one = {1.0, 0.0};
    const ozaki_complex64_t zero = {0.0, 0.0};
    const int low_s[7] = {8, 9, 10, 11, 12, 13, 14};

    /* 11a. fast_vec2 (RowMajor, even N, alpha=(1,0), beta=(0,0)) bit-exact parity vs C11 ref */
    {
        const int M = 40, N = 64, K = 160;
        ozaki_complex64_t *A     = (ozaki_complex64_t *)calloc((size_t)M * K, sizeof(*A));
        ozaki_complex64_t *B     = (ozaki_complex64_t *)calloc((size_t)K * N, sizeof(*B));
        ozaki_complex64_t *C_gpu = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_gpu));
        ozaki_complex64_t *C_c11 = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_c11));
        ozaki_complex64_t *C_ref = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_ref));
        fill_z_canary(A, M, K, K, &seed, 0, canary);
        fill_z_canary(B, K, N, N, &seed, 0, canary);
        /* Inject exact zero rows/cols to exercise canonical +0.0 handling in low-s CRT */
        for (int k = 0; k < K; ++k) {
            A[3 * K + k] = zero;
            B[k * N + 7] = zero;
        }
        run_truth_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        M, N, K, one, A, K, B, N, zero, C_ref, N);

        for (int si = 0; si < 7; ++si) {
            int s = low_s[si];
            poison_z_active(C_gpu, M, N, N, canary);
            ozaki_metal_zgemm_options_t opt;
            ozaki_zgemm_options_init(&opt);
            opt.s = s;
            opt.backend = OZAKI_BACKEND_METAL;
            opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
            ozaki_metal_zgemm_info_t info = {0};

            int rc = ozaki_metal_zgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M, N, K, one, A, K, B, N, zero, C_gpu, N, &opt, &info);
            int rc11 = ozaki_zgemm_ref(
                OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M, N, K, one, A, K, B, N, zero, C_c11, N,
                s, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 1024);
            CHECK(rc == 0 && rc11 == 0 && info.actual_s == s &&
                  info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_2M &&
                  z_bit_equal_active(C_gpu, C_c11, M, N, N),
                  "G11a fast_vec2 s=%d bit-exact parity vs C11 ref failed (rc=%d rc11=%d)",
                  s, rc, rc11);

            double rel = max_rel_err_z(C_gpu, C_ref, M, N, N);
            double tol = (s == 8) ? 1e-6 : ((s == 9) ? 1e-7 : ((s == 10) ? 1e-8 : ((s == 11) ? 1e-9 : ((s == 12) ? 1e-10 : 1e-11))));
            CHECK(rel <= tol, "G11a fast_vec2 s=%d rel=%.3e > %.1e", s, rel, tol);
        }
        free(A); free(B); free(C_gpu); free(C_c11); free(C_ref);
    }

    /* 11b. General epilogue & odd dimensions (M=37, N=63, K=129) across alpha/beta/orders/transposes */
    {
        const int M = 37, N = 63, K = 129;
        const ozaki_complex64_t alphas[6] = {
            {-1.0, 0.0}, {2.0, 0.0}, {0.0, 1.0}, {0.0, -0.3}, {0.1, 0.0}, {0.1, -0.3}
        };
        const ozaki_complex64_t betas[5] = {
            {0.0, 0.0}, {1.0, 0.0}, {-1.0, 0.0}, {0.5, 0.0}, {0.5, -0.25}
        };
        ozaki_complex64_t *A     = (ozaki_complex64_t *)calloc((size_t)M * K, sizeof(*A));
        ozaki_complex64_t *B     = (ozaki_complex64_t *)calloc((size_t)K * N, sizeof(*B));
        ozaki_complex64_t *C0    = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C0));
        ozaki_complex64_t *C_gpu = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_gpu));
        ozaki_complex64_t *C_c11 = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_c11));
        fill_z_canary(A, M, K, K, &seed, 0, canary);
        fill_z_canary(B, K, N, N, &seed, 0, canary);
        fill_z_canary(C0, M, N, N, &seed, 0, canary);

        for (int si = 0; si < 7; ++si) {
            int s = low_s[si];
            for (int ci = 0; ci < 6; ++ci) {
                ozaki_complex64_t al = alphas[ci];
                ozaki_complex64_t be = betas[ci % 5];
                int ord = (ci % 2 == 0) ? OZAKI_ROW_MAJOR : OZAKI_COL_MAJOR;
                int ta  = (ci % 3 == 0) ? OZAKI_NO_TRANS : ((ci % 3 == 1) ? OZAKI_TRANS : OZAKI_CONJ_TRANS);
                int tb  = ((ci + 1) % 3 == 0) ? OZAKI_NO_TRANS : (((ci + 1) % 3 == 1) ? OZAKI_TRANS : OZAKI_CONJ_TRANS);
                int ao, ai, bo, bi, co, ci_d;
                phys_dims(ord, ta, M, K, &ao, &ai);
                phys_dims(ord, tb, K, N, &bo, &bi);
                phys_dims(ord, OZAKI_NO_TRANS, M, N, &co, &ci_d);
                memcpy(C_gpu, C0, (size_t)M * N * sizeof(*C0));
                memcpy(C_c11, C0, (size_t)M * N * sizeof(*C0));
                ozaki_metal_zgemm_options_t opt;
                ozaki_zgemm_options_init(&opt);
                opt.s = s;
                opt.backend = OZAKI_BACKEND_METAL;
                opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
                int rc = ozaki_metal_zgemm_blas(
                    ctx, ord, ta, tb, M, N, K, al, A, ai, B, bi, be, C_gpu, ci_d, &opt, NULL);
                int rc11 = ozaki_zgemm_ref(
                    ord, ta, tb, M, N, K, al, A, ai, B, bi, be, C_c11, ci_d,
                    s, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 1024);
                CHECK(rc == 0 && rc11 == 0 && z_bit_equal_active(C_gpu, C_c11, co, ci_d, ci_d),
                      "G11b epilogue s=%d ci=%d ord=%d bit-exact parity failed (rc=%d rc11=%d)",
                      s, ci, ord, rc, rc11);
            }
            /* Non-finite guard must leave C untouched */
            ozaki_complex64_t *A_bad = (ozaki_complex64_t *)malloc((size_t)M * K * sizeof(*A_bad));
            memcpy(A_bad, A, (size_t)M * K * sizeof(*A_bad));
            A_bad[11 * K + 19].re = NAN;
            memcpy(C_gpu, C0, (size_t)M * N * sizeof(*C0));
            ozaki_metal_zgemm_options_t opt;
            ozaki_zgemm_options_init(&opt);
            opt.s = s;
            opt.backend = OZAKI_BACKEND_METAL;
            opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
            int rc_nf = ozaki_metal_zgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M, N, K, one, A_bad, K, B, N, one, C_gpu, N, &opt, NULL);
            CHECK(rc_nf == -1 && z_bit_equal_active(C_gpu, C0, M, N, N),
                  "G11b s=%d nonfinite guard must leave C untouched (rc=%d)", s, rc_nf);
            free(A_bad);
        }
        free(A); free(B); free(C0); free(C_gpu); free(C_c11);
    }
}

static void test_group12_2m_3d_outer_blocking(ozaki_metal_ctx_t *ctx) {
    printf("[Group 12] 2M 3D modular outer blocking (all 18 layouts, aligned accum, Tk=1 reuse, late-tile NaN/imbalance)...\n");
    uint64_t seed = 0x3D2B10C2026ULL;
    const ozaki_complex64_t canary = {make_nan_canary(0xC1201), make_nan_canary(0xC1202)};
    const ozaki_complex64_t one = {1.0, 0.0};
    const ozaki_complex64_t zero = {0.0, 0.0};
    const ozaki_complex64_t neg_zero = {-0.0, -0.0};
    const ozaki_complex64_t gen_a = {0.3, -0.7};
    const ozaki_complex64_t gen_b = {-0.25, 0.5};

    const char *orig_blk = getenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM");
    char saved_blk[64] = {0};
    int had_blk = 0;
    if (orig_blk) {
        strncpy(saved_blk, orig_blk, sizeof(saved_blk) - 1);
        had_blk = 1;
    }
    const char *orig_pr = getenv("OZAKI_Z2M_PANEL_ROWS");
    char saved_pr[64] = {0};
    int had_pr = 0;
    if (orig_pr) {
        strncpy(saved_pr, orig_pr, sizeof(saved_pr) - 1);
        had_pr = 1;
    }
    unsetenv("OZAKI_Z2M_PANEL_ROWS");

    /* 12a. Odd shape 260x210x230 with block=128 (3x2x2 tiles) across ALL 18 layouts
     * (2 orders x 9 transpose/conj combos), odd padded ld + canaries, (1,0) & general (a,b), FAST & ACCU. */
    {
        const int M = 260, N = 210, K = 230;
        const int orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
        const int trans_vals[3] = {OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_CONJ_TRANS};

        for (int oi = 0; oi < 2; ++oi) {
            const int ord = orders[oi];
            for (int tai = 0; tai < 3; ++tai) {
                for (int tbi = 0; tbi < 3; ++tbi) {
                    const int ta = trans_vals[tai];
                    const int tb = trans_vals[tbi];
                    int ao, ai, bo, bi, co, ci;
                    phys_dims(ord, ta, M, K, &ao, &ai);
                    phys_dims(ord, tb, K, N, &bo, &bi);
                    phys_dims(ord, OZAKI_NO_TRANS, M, N, &co, &ci);
                    const int lda = ai + 3, ldb = bi + 5, ldc = ci + 7;

                    ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)ao * lda, sizeof(*A));
                    ozaki_complex64_t *B = (ozaki_complex64_t *)calloc((size_t)bo * ldb, sizeof(*B));
                    ozaki_complex64_t *C0 = (ozaki_complex64_t *)calloc((size_t)co * ldc, sizeof(*C0));
                    ozaki_complex64_t *C_ref = (ozaki_complex64_t *)calloc((size_t)co * ldc, sizeof(*C_ref));
                    ozaki_complex64_t *C_blk = (ozaki_complex64_t *)calloc((size_t)co * ldc, sizeof(*C_blk));
                    fill_z_canary(A, ao, ai, lda, &seed, 0, canary);
                    fill_z_canary(B, bo, bi, ldb, &seed, 0, canary);
                    fill_z_canary(C0, co, ci, ldc, &seed, 0, canary);

                    const int layout_idx = oi * 9 + tai * 3 + tbi;
                    const ozaki_complex64_t al = (layout_idx % 2 == 0) ? one : gen_a;
                    const ozaki_complex64_t be = (layout_idx % 3 == 0)
                        ? neg_zero : ((layout_idx % 3 == 1) ? zero : gen_b);

                    memcpy(C_ref, C0, (size_t)co * ldc * sizeof(*C0));
                    memcpy(C_blk, C0, (size_t)co * ldc * sizeof(*C0));
                    if (be.re == 0.0 && be.im == 0.0) {
                        poison_z_active(C_ref, co, ci, ldc, canary);
                        poison_z_active(C_blk, co, ci, ldc, canary);
                    }

                    ozaki_metal_zgemm_options_t opt;
                    ozaki_zgemm_options_init(&opt);
                    opt.s = (layout_idx % 4 == 0) ? 15 : 18;
                    opt.backend = OZAKI_BACKEND_METAL;
                    opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
                    opt.scale_mode = (layout_idx == 17) ? OZAKI_SCALE_ACCU : OZAKI_SCALE_FAST;

                    unsetenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM");
                    ozaki_metal_zgemm_info_t info_ref = {0};
                    int rc_r = ozaki_metal_zgemm_blas(
                        ctx, ord, ta, tb, M, N, K, al, A, lda, B, ldb, be, C_ref, ldc, &opt, &info_ref);

                    setenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", "128", 1);
                    ozaki_metal_zgemm_info_t info_blk = {0};
                    int rc_b = ozaki_metal_zgemm_blas(
                        ctx, ord, ta, tb, M, N, K, al, A, lda, B, ldb, be, C_blk, ldc, &opt, &info_blk);

                    CHECK(rc_r == 0 && rc_b == 0 &&
                          info_blk.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_2M &&
                          info_blk.profile.panel_rows == 128 &&
                          info_blk.profile.panel_count == 6 &&
                          info_blk.profile.slot_count == 1,
                          "G12a layout=%d (ord=%d ta=%d tb=%d) rc=%d/%d pr=%d pc=%d sc=%d",
                          layout_idx, ord, ta, tb, rc_r, rc_b,
                          info_blk.profile.panel_rows, info_blk.profile.panel_count,
                          info_blk.profile.slot_count);
                    verify_z_canary(C_blk, co, ci, ldc, canary, "G12a 3D blocked padding canary");
                    CHECK(z_bit_equal_active(C_ref, C_blk, co, ci, ldc),
                          "G12a layout=%d (ord=%d ta=%d tb=%d) 3D blocked != unblocked 2M (0 bit diffs required)",
                          layout_idx, ord, ta, tb);

                    free(A); free(B); free(C0); free(C_ref); free(C_blk);
                }
            }
        }
    }

    /* 12b. Page-aligned NoCopy multi-K (256x256x256, block=128 -> aligned_accum + GPU scale + fast_vec2)
     * plus rectangular Tk=1 reuse (384x128x128, 128x384x128) and K-only blocking (128x128x384). */
    {
        const int shapes[4][3] = {
            {256, 256, 256},
            {384, 128, 128},
            {128, 384, 128},
            {128, 128, 384},
        };
        const int exp_panels[4] = {4, 3, 3, 1};
        const size_t ps = (size_t)sysconf(_SC_PAGESIZE);

        for (int si = 0; si < 4; ++si) {
            const int M = shapes[si][0], N = shapes[si][1], K = shapes[si][2];
            const size_t a_bytes = ((size_t)M * K * sizeof(ozaki_complex64_t) + ps - 1) & ~(ps - 1);
            const size_t b_bytes = ((size_t)K * N * sizeof(ozaki_complex64_t) + ps - 1) & ~(ps - 1);
            const size_t c_bytes = ((size_t)M * N * sizeof(ozaki_complex64_t) + ps - 1) & ~(ps - 1);
            ozaki_complex64_t *A = NULL, *B = NULL, *C_ref = NULL, *C_blk = NULL;
            CHECK(posix_memalign((void **)&A, ps, a_bytes) == 0 &&
                  posix_memalign((void **)&B, ps, b_bytes) == 0 &&
                  posix_memalign((void **)&C_ref, ps, c_bytes) == 0 &&
                  posix_memalign((void **)&C_blk, ps, c_bytes) == 0,
                  "G12b posix_memalign failed");
            memset(A, 0, a_bytes); memset(B, 0, b_bytes);
            memset(C_ref, 0, c_bytes); memset(C_blk, 0, c_bytes);
            fill_z_canary(A, M, K, K, &seed, 0, canary);
            fill_z_canary(B, K, N, N, &seed, 0, canary);

            ozaki_metal_zgemm_options_t opt;
            ozaki_zgemm_options_init(&opt);
            opt.s = 18;
            opt.backend = OZAKI_BACKEND_METAL;
            opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;

            unsetenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM");
            int rc_r = ozaki_metal_zgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M, N, K, one, A, K, B, N, zero, C_ref, N, &opt, NULL);

            setenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", "128", 1);
            ozaki_metal_zgemm_info_t info_blk = {0};
            int rc_b = ozaki_metal_zgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M, N, K, one, A, K, B, N, zero, C_blk, N, &opt, &info_blk);

            CHECK(rc_r == 0 && rc_b == 0 &&
                  info_blk.packed_a == 0 && info_blk.packed_b == 0 && info_blk.packed_c == 0 &&
                  info_blk.profile.actual_scale_backend == OZAKI_METAL_GPU &&
                  info_blk.profile.panel_count == exp_panels[si] &&
                  z_bit_equal_active(C_ref, C_blk, M, N, N),
                  "G12b shape=%d (%dx%dx%d) NoCopy 3D parity failed (rc=%d/%d pc=%d pk=%d/%d/%d)",
                  si, M, N, K, rc_r, rc_b, info_blk.profile.panel_count,
                  info_blk.packed_a, info_blk.packed_b, info_blk.packed_c);

            free(A); free(B); free(C_ref); free(C_blk);
        }
    }

    /* 12c. Pre-write non-finite contract & late-tile imbalance escalation (both NoCopy & unaligned). */
    {
        const int M = 256, N = 256, K = 256;
        const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
        const size_t bytes = ((size_t)M * N * sizeof(ozaki_complex64_t) + ps - 1) & ~(ps - 1);

        for (int unaligned = 0; unaligned < 2; ++unaligned) {
            const size_t off_elems = unaligned ? 1u : 0u;
            ozaki_complex64_t *A_raw = NULL, *B_raw = NULL, *C_raw = NULL, *C_orig = NULL;
            CHECK(posix_memalign((void **)&A_raw, ps, bytes + ps) == 0 &&
                  posix_memalign((void **)&B_raw, ps, bytes + ps) == 0 &&
                  posix_memalign((void **)&C_raw, ps, bytes + ps) == 0 &&
                  posix_memalign((void **)&C_orig, ps, bytes + ps) == 0,
                  "G12c posix_memalign failed");
            memset(A_raw, 0, bytes + ps); memset(B_raw, 0, bytes + ps); memset(C_raw, 0, bytes + ps);
            ozaki_complex64_t *A = A_raw + off_elems;
            ozaki_complex64_t *B = B_raw + off_elems;
            ozaki_complex64_t *C = C_raw + off_elems;
            fill_z_canary(A, M, K, K, &seed, 0, canary);
            fill_z_canary(B, K, N, N, &seed, 0, canary);
            fill_z_canary(C, M, N, N, &seed, 0, canary);
            memcpy(C_orig, C, (size_t)M * N * sizeof(*C));

            setenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", "128", 1);
            ozaki_metal_zgemm_options_t opt;
            ozaki_zgemm_options_init(&opt);
            opt.s = 18;
            opt.backend = OZAKI_BACKEND_METAL;
            opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;

            /* 1) Late-tile NaN in A[255, 255]: METAL returns -1 leaving C bit-for-bit untouched. */
            ozaki_complex64_t saved = A[(size_t)(M - 1) * K + (K - 1)];
            A[(size_t)(M - 1) * K + (K - 1)].re = NAN;
            int rc = ozaki_metal_zgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M, N, K, one, A, K, B, N, gen_b, C, N, &opt, NULL);
            CHECK(rc == -1 && z_bit_equal_active(C, C_orig, M, N, N),
                  "G12c unaligned=%d late-tile A NaN must leave C untouched (rc=%d)", unaligned, rc);
            A[(size_t)(M - 1) * K + (K - 1)] = saved;

            /* 2) Late-tile Inf in B[255, 255]: METAL returns -1 leaving C untouched. */
            saved = B[(size_t)(K - 1) * N + (N - 1)];
            B[(size_t)(K - 1) * N + (N - 1)].im = INFINITY;
            rc = ozaki_metal_zgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M, N, K, one, A, K, B, N, gen_b, C, N, &opt, NULL);
            CHECK(rc == -1 && z_bit_equal_active(C, C_orig, M, N, N),
                  "G12c unaligned=%d late-tile B Inf must leave C untouched (rc=%d)", unaligned, rc);
            B[(size_t)(K - 1) * N + (N - 1)] = saved;

            /* 3) Late-tile NaN in C0[255, 255] with beta != 0: ALL tiles of C untouched! */
            saved = C[(size_t)(M - 1) * N + (N - 1)];
            C[(size_t)(M - 1) * N + (N - 1)].re = NAN;
            memcpy(C_orig, C, (size_t)M * N * sizeof(*C));
            rc = ozaki_metal_zgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M, N, K, one, A, K, B, N, gen_b, C, N, &opt, NULL);
            CHECK(rc == -1 && z_bit_equal_active(C, C_orig, M, N, N),
                  "G12c unaligned=%d late-tile C0 NaN (beta!=0) must leave C untouched (rc=%d)", unaligned, rc);

            /* 4) Same NaN in C0[255, 255] with beta = (-0.0, -0.0): MUST SUCCEED (never reads C0)! */
            rc = ozaki_metal_zgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M, N, K, one, A, K, B, N, neg_zero, C, N, &opt, NULL);
            CHECK(rc == 0 && isfinite(C[(size_t)(M - 1) * N + (N - 1)].re) &&
                  isfinite(C[(size_t)(M - 1) * N + (N - 1)].im),
                  "G12c unaligned=%d beta=-0-0i must ignore C0 NaN (rc=%d)", unaligned, rc);
            C[(size_t)(M - 1) * N + (N - 1)] = saved;

            /* 5) Late-tile imbalance in A row 250 (tile 1) under AUTO with beta = 1+0i:
             *    must NOT touch tile (0,0) before escalating to 4M! */
            fill_z_canary(C, M, N, N, &seed, 0, canary);
            memcpy(C_orig, C, (size_t)M * N * sizeof(*C));
            for (int k = 0; k < K; ++k) {
                A[(size_t)250 * K + k].im *= 1e-12;
            }
            opt.zgemm_algo = OZAKI_ZGEMM_ALGO_AUTO;
            ozaki_metal_zgemm_info_t info_imb = {0};
            rc = ozaki_metal_zgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M, N, K, one, A, K, B, N, one, C, N, &opt, &info_imb);
            ozaki_complex64_t *C_4m = (ozaki_complex64_t *)calloc((size_t)M * N, sizeof(*C_4m));
            memcpy(C_4m, C_orig, (size_t)M * N * sizeof(*C_4m));
            ozaki_metal_zgemm_options_t opt4 = opt;
            opt4.zgemm_algo = OZAKI_ZGEMM_ALGO_4M;
            opt4.s = 16;
            int rc4 = ozaki_metal_zgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M, N, K, one, A, K, B, N, one, C_4m, N, &opt4, NULL);
            CHECK(rc == 0 && rc4 == 0 &&
                  info_imb.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M &&
                  info_imb.fell_back_imbalance == 1 &&
                  z_bit_equal_active(C, C_4m, M, N, N),
                  "G12c unaligned=%d late-tile imbalance must cleanly escalate to 4M (rc=%d algo=%d imb=%d)",
                  unaligned, rc, info_imb.actual_zgemm_algo, info_imb.fell_back_imbalance);

            free(C_4m);
            free(A_raw); free(B_raw); free(C_raw); free(C_orig);
        }
    }

    /* 12d. Shared OZAKI_Z2M_PANEL_ROWS parser: "0" and "invalid" must keep 3D blocking active,
     *      while valid negative/positive overrides disable 3D blocking consistently. */
    {
        const int M = 131, N = 197, K = 137;
        ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)M * (size_t)K, sizeof(*A));
        ozaki_complex64_t *B = (ozaki_complex64_t *)calloc((size_t)K * (size_t)N, sizeof(*B));
        ozaki_complex64_t *C_base = (ozaki_complex64_t *)calloc((size_t)M * (size_t)N, sizeof(*C_base));
        ozaki_complex64_t *C_cur  = (ozaki_complex64_t *)calloc((size_t)M * (size_t)N, sizeof(*C_cur));
        fill_z_canary(A, M, K, K, &seed, 0, canary);
        fill_z_canary(B, K, N, N, &seed, 0, canary);

        setenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", "64", 1);
        ozaki_metal_zgemm_options_t opt;
        ozaki_zgemm_options_init(&opt);
        opt.s = 18;
        opt.backend = OZAKI_BACKEND_METAL;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;

        unsetenv("OZAKI_Z2M_PANEL_ROWS");
        ozaki_metal_zgemm_info_t info_unset = {0};
        const int rc_u = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            M, N, K, one, A, K, B, N, zero, C_base, N, &opt, &info_unset);
        CHECK(rc_u == 0 && info_unset.profile.panel_count == 12 &&
              info_unset.profile.panel_rows == 64 && info_unset.profile.slot_count == 1,
              "G12d unset OZAKI_Z2M_PANEL_ROWS expected 12 tiles (rc=%d pc=%d pr=%d sc=%d)",
              rc_u, info_unset.profile.panel_count, info_unset.profile.panel_rows,
              info_unset.profile.slot_count);

        const char *ignored_vals[2] = {"0", "invalid"};
        for (int vi = 0; vi < 2; ++vi) {
            setenv("OZAKI_Z2M_PANEL_ROWS", ignored_vals[vi], 1);
            memset(C_cur, 0, (size_t)M * (size_t)N * sizeof(*C_cur));
            ozaki_metal_zgemm_info_t info_ig = {0};
            const int rc_ig = ozaki_metal_zgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M, N, K, one, A, K, B, N, zero, C_cur, N, &opt, &info_ig);
            CHECK(rc_ig == 0 && info_ig.profile.panel_count == 12 &&
                  info_ig.profile.panel_rows == 64 && info_ig.profile.slot_count == 1 &&
                  z_bit_equal_active(C_base, C_cur, M, N, N),
                  "G12d OZAKI_Z2M_PANEL_ROWS=%s must keep 3D active (rc=%d pc=%d pr=%d sc=%d)",
                  ignored_vals[vi], rc_ig, info_ig.profile.panel_count,
                  info_ig.profile.panel_rows, info_ig.profile.slot_count);
        }

        setenv("OZAKI_Z2M_PANEL_ROWS", "-1", 1);
        memset(C_cur, 0, (size_t)M * (size_t)N * sizeof(*C_cur));
        ozaki_metal_zgemm_info_t info_neg = {0};
        const int rc_neg = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            M, N, K, one, A, K, B, N, zero, C_cur, N, &opt, &info_neg);
        CHECK(rc_neg == 0 && info_neg.profile.panel_count == 1 &&
              info_neg.profile.panel_rows == M &&
              z_bit_equal_active(C_base, C_cur, M, N, N),
              "G12d OZAKI_Z2M_PANEL_ROWS=-1 must bypass 3D (rc=%d pc=%d pr=%d)",
              rc_neg, info_neg.profile.panel_count, info_neg.profile.panel_rows);

        setenv("OZAKI_Z2M_PANEL_ROWS", "64", 1);
        memset(C_cur, 0, (size_t)M * (size_t)N * sizeof(*C_cur));
        ozaki_metal_zgemm_info_t info_pos = {0};
        const int rc_pos = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            M, N, K, one, A, K, B, N, zero, C_cur, N, &opt, &info_pos);
        CHECK(rc_pos == 0 && info_pos.profile.panel_count == 3 &&
              info_pos.profile.panel_rows == 64 && info_pos.profile.slot_count == 2 &&
              z_bit_equal_active(C_base, C_cur, M, N, N),
              "G12d OZAKI_Z2M_PANEL_ROWS=64 must use M-panel streaming (rc=%d pc=%d pr=%d sc=%d)",
              rc_pos, info_pos.profile.panel_count, info_pos.profile.panel_rows,
              info_pos.profile.slot_count);

        unsetenv("OZAKI_Z2M_PANEL_ROWS");
        free(A); free(B); free(C_base); free(C_cur);
    }

    /* 12e. Exact safe-K k_block_count on tail K-block (65x67x1201, block=1152). */
    {
        const int M = 65, N = 67, K = 1201;
        ozaki_complex64_t *A = (ozaki_complex64_t *)calloc((size_t)M * (size_t)K, sizeof(*A));
        ozaki_complex64_t *B = (ozaki_complex64_t *)calloc((size_t)K * (size_t)N, sizeof(*B));
        ozaki_complex64_t *C_ref = (ozaki_complex64_t *)calloc((size_t)M * (size_t)N, sizeof(*C_ref));
        ozaki_complex64_t *C_blk = (ozaki_complex64_t *)calloc((size_t)M * (size_t)N, sizeof(*C_blk));
        fill_z_canary(A, M, K, K, &seed, 0, canary);
        fill_z_canary(B, K, N, N, &seed, 0, canary);
        fill_z_canary(C_ref, M, N, N, &seed, 0, canary);
        memcpy(C_blk, C_ref, (size_t)M * (size_t)N * sizeof(*C_ref));

        ozaki_metal_zgemm_options_t opt;
        ozaki_zgemm_options_init(&opt);
        opt.s = 18;
        opt.backend = OZAKI_BACKEND_METAL;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;

        unsetenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM");
        const int rc_r = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            M, N, K, gen_a, A, K, B, N, gen_b, C_ref, N, &opt, NULL);

        setenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", "1152", 1);
        ozaki_metal_zgemm_info_t info_blk = {0};
        const int rc_b = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            M, N, K, gen_a, A, K, B, N, gen_b, C_blk, N, &opt, &info_blk);
        const int kb = ozaki_metal_max_safe_k_block(ctx);
        /* Full K-block=1152 (padded 1152), tail K-block=49 (padded 64). */
        const int exp_k_blocks = (1 + (1152 - 1) / kb) + (1 + (64 - 1) / kb);
        CHECK(rc_r == 0 && rc_b == 0 &&
              info_blk.profile.k_block_count == exp_k_blocks &&
              z_bit_equal_active(C_ref, C_blk, M, N, N),
              "G12e 65x67x1201 k_block_count=%d expected=%d (kb=%d rc=%d/%d)",
              info_blk.profile.k_block_count, exp_k_blocks, kb, rc_r, rc_b);
        if (kb == 1024) {
            CHECK(info_blk.profile.k_block_count == 3,
                  "G12e M2 safe-K=1024 65x67x1201 must report 2+1=3, got %d",
                  info_blk.profile.k_block_count);
        }
        free(A); free(B); free(C_ref); free(C_blk);
    }

    /* 12f. Complex 3D blocked FUSED timeline records global GPU scaling CB and handles >64 events safely. */
    {
        const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
        /* Case 1: 256^3 block=128 (8 multiply tiles + 1 global GPU scaling CB = 9 events). */
        const int M1 = 256, N1 = 256, K1 = 256;
        const size_t bytes1 = ((size_t)M1 * (size_t)N1 * sizeof(ozaki_complex64_t) + ps - 1u) & ~(ps - 1u);
        ozaki_complex64_t *A1 = NULL, *B1 = NULL, *C1 = NULL;
        CHECK(posix_memalign((void **)&A1, ps, bytes1) == 0 &&
              posix_memalign((void **)&B1, ps, bytes1) == 0 &&
              posix_memalign((void **)&C1, ps, bytes1) == 0, "G12f1 posix_memalign");
        if (A1 && B1 && C1) {
            memset(A1, 0, bytes1); memset(B1, 0, bytes1); memset(C1, 0, bytes1);
            fill_z_canary(A1, M1, K1, K1, &seed, 0, canary);
            fill_z_canary(B1, K1, N1, N1, &seed, 0, canary);
            fill_z_canary(C1, M1, N1, N1, &seed, 0, canary);
            setenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", "128", 1);
            ozaki_metal_zgemm_options_t opt;
            ozaki_zgemm_options_init(&opt);
            opt.s = 18;
            opt.backend = OZAKI_BACKEND_METAL;
            opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
            opt.collect_timeline = OZAKI_METAL_TIMELINE_FUSED;

            ozaki_metal_stage_event_t ev1[32] = {{0}};
            ozaki_metal_zgemm_info_t info1 = {0};
            info1.profile.events = ev1;
            info1.profile.event_capacity = 32;
            const int rc1 = ozaki_metal_zgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M1, N1, K1, one, A1, K1, B1, N1, (ozaki_complex64_t){0.5, 0.0}, C1, N1, &opt, &info1);
            int all_tiles_ok = (info1.profile.event_count == 9);
            if (all_tiles_ok) {
                for (int e = 1; e < 9; ++e) {
                    if (ev1[e].stage != OZAKI_METAL_STAGE_GPU_PANEL ||
                        ev1[e].source == OZAKI_METAL_TIME_CPU_WALL ||
                        ev1[e].end_ms <= ev1[e].start_ms) {
                        all_tiles_ok = 0;
                    }
                }
            }
            CHECK(rc1 == 0 && info1.profile.actual_scale_backend == OZAKI_METAL_GPU &&
                  info1.profile.event_count == 9 &&
                  ev1[0].stage == OZAKI_METAL_STAGE_SCALE &&
                  ev1[0].panel == -1 && ev1[0].slot == -1 &&
                  ev1[0].source != OZAKI_METAL_TIME_CPU_WALL &&
                  ev1[0].end_ms > ev1[0].start_ms && all_tiles_ok,
                  "G12f1 complex 3D FUSED must record global GPU scale CB + 8 tile CBs "
                  "(rc=%d count=%zu ev0_stage=%d ev0_src=%d)",
                  rc1, info1.profile.event_count, ev1[0].stage, ev1[0].source);
        }
        free(A1); free(B1); free(C1);

        /* Case 2: 257^3 block=64, beta=0.5, cap=16 (unaligned span -> host scale + 125 tile CBs > 64). */
        const int M2 = 257, N2 = 257, K2 = 257;
        const size_t bytes2 = ((size_t)M2 * (size_t)N2 * sizeof(ozaki_complex64_t) + ps - 1u) & ~(ps - 1u);
        ozaki_complex64_t *A2 = NULL, *B2 = NULL, *C2_ref = NULL, *C2_blk = NULL;
        CHECK(posix_memalign((void **)&A2, ps, bytes2) == 0 &&
              posix_memalign((void **)&B2, ps, bytes2) == 0 &&
              posix_memalign((void **)&C2_ref, ps, bytes2) == 0 &&
              posix_memalign((void **)&C2_blk, ps, bytes2) == 0, "G12f2 posix_memalign");
        if (A2 && B2 && C2_ref && C2_blk) {
            memset(A2, 0, bytes2); memset(B2, 0, bytes2);
            memset(C2_ref, 0, bytes2); memset(C2_blk, 0, bytes2);
            for (size_t i = 0; i < (size_t)M2 * (size_t)K2; ++i) A2[i] = (ozaki_complex64_t){2.0, 0.0};
            for (size_t i = 0; i < (size_t)K2 * (size_t)N2; ++i) B2[i] = (ozaki_complex64_t){1.0, 0.0};
            for (size_t i = 0; i < (size_t)M2 * (size_t)N2; ++i) {
                C2_ref[i] = (ozaki_complex64_t){3.0, 0.0};
                C2_blk[i] = (ozaki_complex64_t){3.0, 0.0};
            }
            ozaki_metal_zgemm_options_t opt;
            ozaki_zgemm_options_init(&opt);
            opt.s = 18;
            opt.backend = OZAKI_BACKEND_METAL;
            opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
            opt.collect_timeline = OZAKI_METAL_TIMELINE_FUSED;

            unsetenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM");
            const int rc_r = ozaki_metal_zgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M2, N2, K2, one, A2, K2, B2, N2, (ozaki_complex64_t){0.5, 0.0}, C2_ref, N2, &opt, NULL);

            setenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", "64", 1);
            ozaki_metal_stage_event_t ev2[17];
            memset(ev2, 0, sizeof(ev2));
            ev2[16].stage = 0x5A5A5A5A;
            ozaki_metal_zgemm_info_t info2 = {0};
            info2.profile.events = ev2;
            info2.profile.event_capacity = 16;
            const int rc_b = ozaki_metal_zgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M2, N2, K2, one, A2, K2, B2, N2, (ozaki_complex64_t){0.5, 0.0}, C2_blk, N2, &opt, &info2);
            CHECK(rc_r == 0 && rc_b == 0 &&
                  info2.profile.event_capacity == 16 &&
                  info2.profile.event_count == 125 &&
                  ev2[0].stage == OZAKI_METAL_STAGE_GPU_PANEL &&
                  ev2[15].stage == OZAKI_METAL_STAGE_GPU_PANEL &&
                  ev2[16].stage == 0x5A5A5A5A &&
                  z_bit_equal_active(C2_ref, C2_blk, M2, N2, N2) &&
                  C2_blk[0].re == 515.5 && C2_blk[0].im == 0.0,
                  "G12f2 257^3 FUSED bounded capture failed (rc=%d/%d cap=%zu count=%zu canary=0x%x)",
                  rc_r, rc_b, info2.profile.event_capacity, info2.profile.event_count, ev2[16].stage);
        }
        free(A2); free(B2); free(C2_ref); free(C2_blk);

        /* Case 3: 256^3 block=64, beta=0.5, cap=16, page-aligned NoCopy -> 1 GPU scale CB + 64 tiles = 65 > 64. */
        ozaki_complex64_t *A3 = NULL, *B3 = NULL, *C3 = NULL;
        CHECK(posix_memalign((void **)&A3, ps, bytes1) == 0 &&
              posix_memalign((void **)&B3, ps, bytes1) == 0 &&
              posix_memalign((void **)&C3, ps, bytes1) == 0, "G12f3 posix_memalign");
        if (A3 && B3 && C3) {
            memset(A3, 0, bytes1); memset(B3, 0, bytes1); memset(C3, 0, bytes1);
            for (size_t i = 0; i < (size_t)M1 * (size_t)K1; ++i) A3[i] = (ozaki_complex64_t){2.0, 0.0};
            for (size_t i = 0; i < (size_t)K1 * (size_t)N1; ++i) B3[i] = (ozaki_complex64_t){1.0, 0.0};
            for (size_t i = 0; i < (size_t)M1 * (size_t)N1; ++i) C3[i] = (ozaki_complex64_t){3.0, 0.0};

            setenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", "64", 1);
            ozaki_metal_zgemm_options_t opt;
            ozaki_zgemm_options_init(&opt);
            opt.s = 18;
            opt.backend = OZAKI_BACKEND_METAL;
            opt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
            opt.collect_timeline = OZAKI_METAL_TIMELINE_FUSED;

            ozaki_metal_stage_event_t ev3[17];
            memset(ev3, 0, sizeof(ev3));
            ev3[16].stage = 0x5A5A5A5A;
            ozaki_metal_zgemm_info_t info3 = {0};
            info3.profile.events = ev3;
            info3.profile.event_capacity = 16;
            const int rc3 = ozaki_metal_zgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M1, N1, K1, one, A3, K1, B3, N1, (ozaki_complex64_t){0.5, 0.0}, C3, N1, &opt, &info3);
            CHECK(rc3 == 0 &&
                  info3.profile.actual_scale_backend == OZAKI_METAL_GPU &&
                  info3.profile.event_capacity == 16 &&
                  info3.profile.event_count == 65 &&
                  ev3[0].stage == OZAKI_METAL_STAGE_SCALE &&
                  ev3[0].source != OZAKI_METAL_TIME_CPU_WALL &&
                  ev3[1].stage == OZAKI_METAL_STAGE_GPU_PANEL &&
                  ev3[15].stage == OZAKI_METAL_STAGE_GPU_PANEL &&
                  ev3[16].stage == 0x5A5A5A5A &&
                  C3[0].re == 513.5 && C3[0].im == 0.0,
                  "G12f3 256^3 NoCopy FUSED bounded capture failed (rc=%d cap=%zu count=%zu ev0=%d canary=0x%x)",
                  rc3, info3.profile.event_capacity, info3.profile.event_count, ev3[0].stage, ev3[16].stage);
        }
        free(A3); free(B3); free(C3);
    }

    /* 12g. Complex ACCU workspace_bytes includes full-matrix host ACCU scratch (3D blocked & non-blocked). */
    {
        const int M = 256, N = 256, K = 256;
        ozaki_complex64_t *A_raw = (ozaki_complex64_t *)calloc((size_t)M * (size_t)K + 2u, sizeof(*A_raw));
        ozaki_complex64_t *B_raw = (ozaki_complex64_t *)calloc((size_t)K * (size_t)N + 2u, sizeof(*B_raw));
        ozaki_complex64_t *C_raw = (ozaki_complex64_t *)calloc((size_t)M * (size_t)N + 2u, sizeof(*C_raw));
        ozaki_complex64_t *A = A_raw + 1;
        ozaki_complex64_t *B = B_raw + 1;
        ozaki_complex64_t *C = C_raw + 1;
        fill_z_canary(A, M, K, K, &seed, 0, canary);
        fill_z_canary(B, K, N, N, &seed, 0, canary);

        const uint64_t exp_accu_scratch =
            (uint64_t)(M + N) * ((uint64_t)K + sizeof(int32_t)) +
            (uint64_t)M * (uint64_t)N * sizeof(uint64_t);

        ozaki_metal_zgemm_options_t opt_f, opt_a;
        ozaki_zgemm_options_init(&opt_f);
        opt_f.s = 18;
        opt_f.backend = OZAKI_BACKEND_METAL;
        opt_f.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        opt_f.scale_mode = OZAKI_SCALE_FAST;
        opt_a = opt_f;
        opt_a.scale_mode = OZAKI_SCALE_ACCU;

        /* 3D blocked (unaligned so FAST also uses host scaling -> exact delta == exp_accu_scratch). */
        setenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", "128", 1);
        ozaki_metal_zgemm_info_t info_3df = {0}, info_3da = {0};
        const int r1 = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            M, N, K, one, A, K, B, N, zero, C, N, &opt_f, &info_3df);
        const int r2 = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            M, N, K, one, A, K, B, N, zero, C, N, &opt_a, &info_3da);
        CHECK(r1 == 0 && r2 == 0 &&
              info_3da.profile.workspace_bytes == info_3df.profile.workspace_bytes + exp_accu_scratch,
              "G12g 3D blocked ACCU workspace_bytes=%llu expected=%llu (fast=%llu + accu=%llu)",
              (unsigned long long)info_3da.profile.workspace_bytes,
              (unsigned long long)(info_3df.profile.workspace_bytes + exp_accu_scratch),
              (unsigned long long)info_3df.profile.workspace_bytes,
              (unsigned long long)exp_accu_scratch);

        /* Non-blocked 2M ACCU also accounts for exp_accu_scratch (use NT so FAST allocates no col_partials). */
        unsetenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM");
        ozaki_metal_zgemm_info_t info_nbf = {0}, info_nba = {0};
        const int r3 = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
            M, N, K, one, A, K, B, K, zero, C, N, &opt_f, &info_nbf);
        const int r4 = ozaki_metal_zgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
            M, N, K, one, A, K, B, K, zero, C, N, &opt_a, &info_nba);
        CHECK(r3 == 0 && r4 == 0 &&
              info_nba.profile.workspace_bytes == info_nbf.profile.workspace_bytes + exp_accu_scratch,
              "G12g non-blocked ACCU workspace_bytes=%llu expected=%llu (fast=%llu + accu=%llu)",
              (unsigned long long)info_nba.profile.workspace_bytes,
              (unsigned long long)(info_nbf.profile.workspace_bytes + exp_accu_scratch),
              (unsigned long long)info_nbf.profile.workspace_bytes,
              (unsigned long long)exp_accu_scratch);

        free(A_raw); free(B_raw); free(C_raw);
    }

    if (had_blk) {
        setenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", saved_blk, 1);
    } else {
        unsetenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM");
    }
    if (had_pr) {
        setenv("OZAKI_Z2M_PANEL_ROWS", saved_pr, 1);
    } else {
        unsetenv("OZAKI_Z2M_PANEL_ROWS");
    }
}

int main(void) {
    if (!ozaki_metal_is_available()) {
        printf("Metal unavailable — skipping test_metal_phase5_zgemm.\n");
        return 0;
    }

    char err[512] = {0};
    ozaki_metal_ctx_t *ctx = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err, sizeof(err));
    if (!ctx) {
        fprintf(stderr, "ozaki_metal_create failed: %s\n", err);
        return 1;
    }

    char dev_name[256] = {0};
    ozaki_metal_device_name(ctx, dev_name, sizeof(dev_name));
    printf("Device: %s (max_safe_k_block=%d)\n", dev_name, ozaki_metal_max_safe_k_block(ctx));

    test_z2m_complex_alpha_single_rounding(ctx);
    test_group1_layouts_and_precision(ctx);
    test_group2_hermitian_preservation(ctx);
    test_group3_imbalance_and_ambiguous(ctx);
    test_group4_nonfinite_and_edges(ctx);
    test_group5_prepare_b_zgemm(ctx);
    test_group6_audit_regression_v1_chdir_and_env_options(ctx);
    test_group7_wave1_specialized_2m_and_col_scale(ctx);
    test_group8_wave2_4m_gpu_and_lazy_prepare_b(ctx);
    test_group9_wave3_mpanel_streaming(ctx);
    test_group10_wave4_4m_preencoded_reuse(ctx);
    test_group11_round4_low_s_2m_crt(ctx);
    test_group12_2m_3d_outer_blocking(ctx);

    ozaki_metal_destroy(ctx);
    printf("=== test_metal_phase5_zgemm: %d checks, %d failures ===\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
