#define _DARWIN_C_SOURCE
#include "ozaki.h"
#include "ozaki_metal.h"
#include "bench_common.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

#define CHECK_G(cond, fmt, ...)                                                        \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            g_failures++;                                                              \
        }                                                                              \
    } while (0)

static int cmp_dbl_asc(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_of(double *vals, int n) {
    qsort(vals, (size_t)n, sizeof(double), cmp_dbl_asc);
    return vals[n / 2];
}

static void check_custom_crt_weight_padding_case(ozaki_metal_ctx_t *ctx, int s,
                                                 const uint16_t *moduli, int expected_limbs) {
    ozaki_moduli_table_t clean;
    const int rc = ozaki_init_custom_moduli_table(s, moduli, &clean);
    CHECK_G(rc == 0, "custom CRT padding fixture (s=%d) failed to initialize", s);
    if (rc != 0) return;

    ozaki_moduli_table_t dirty = clean;
    int has_short_weight = 0;
    for (int t = 0; t < clean.s; ++t) {
        const int limbs = clean.Mi_yi_nlimbs[t];
        if (limbs < clean.M_nlimbs) has_short_weight = 1;
        for (int k = limbs; k < OZAKI_MAX_LIMBS; ++k) dirty.Mi_yi_limbs[t][k] = 0xa55a;
    }
    for (int k = clean.M_nlimbs; k < OZAKI_MAX_LIMBS; ++k) dirty.M_limbs[k] = 0xa55a;
    for (int k = clean.M_half_nlimbs; k < OZAKI_MAX_LIMBS; ++k) dirty.M_half_limbs[k] = 0xa55a;
    CHECK_G(clean.M_nlimbs == expected_limbs && has_short_weight,
            "s=%d fixture must use %d limbs with a short weight (got M_nlimbs=%d, short=%d)",
            s, expected_limbs, clean.M_nlimbs, has_short_weight);

    const double a[] = {2.0, -3.0}, b[] = {4.0, 7.0, 5.0, 2.0};
    double expected[2] = {NAN, NAN}, actual[2] = {NAN, NAN};
    CHECK_G(ozaki_metal_dgemm_custom(ctx, 1, 2, 2, a, b, expected, &clean,
                                     OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                     OZAKI_METAL_PIPE_FULL_GPU, 0, 0, NULL, NULL) == 0,
            "custom CRT (s=%d) with initialized weights failed", s);
    CHECK_G(ozaki_metal_dgemm_custom(ctx, 1, 2, 2, a, b, actual, &dirty,
                                     OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                     OZAKI_METAL_PIPE_FULL_GPU, 0, 0, NULL, NULL) == 0,
            "custom CRT (s=%d) with nonzero unused limbs failed", s);
    CHECK_G(expected[0] == -7.0 && expected[1] == 8.0,
            "clean custom CRT (s=%d) must match the integer dot products", s);
    CHECK_G(memcmp(actual, expected, sizeof(actual)) == 0,
            "unused CRT weight/M/M_half limbs (s=%d) changed the GPU result", s);

    /* Malformed limb counts must be rejected before GPU launch. */
    ozaki_moduli_table_t bad = clean;
    bad.M_nlimbs = OZAKI_MAX_LIMBS;
    CHECK_G(ozaki_metal_dgemm_custom(ctx, 1, 2, 2, a, b, actual, &bad,
                                     OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                     OZAKI_METAL_PIPE_FULL_GPU, 0, 0, NULL, NULL) != 0,
            "s=%d M_nlimbs==%d must be rejected", s, OZAKI_MAX_LIMBS);
    bad = clean;
    bad.M_nlimbs = OZAKI_MAX_LIMBS + 1;
    CHECK_G(ozaki_metal_dgemm_custom(ctx, 1, 2, 2, a, b, actual, &bad,
                                     OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                     OZAKI_METAL_PIPE_FULL_GPU, 0, 0, NULL, NULL) != 0,
            "s=%d M_nlimbs>%d must be rejected", s, OZAKI_MAX_LIMBS);
    bad = clean;
    bad.M_nlimbs = 0;
    CHECK_G(ozaki_metal_dgemm_custom(ctx, 1, 2, 2, a, b, actual, &bad,
                                     OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                     OZAKI_METAL_PIPE_FULL_GPU, 0, 0, NULL, NULL) != 0,
            "s=%d M_nlimbs==0 must be rejected", s);
    bad = clean;
    bad.M_half_nlimbs = clean.M_nlimbs + 1;
    CHECK_G(ozaki_metal_dgemm_custom(ctx, 1, 2, 2, a, b, actual, &bad,
                                     OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                     OZAKI_METAL_PIPE_FULL_GPU, 0, 0, NULL, NULL) != 0,
            "s=%d M_half_nlimbs>M_nlimbs must be rejected", s);
    bad = clean;
    bad.Mi_yi_nlimbs[0] = clean.M_nlimbs + 1;
    CHECK_G(ozaki_metal_dgemm_custom(ctx, 1, 2, 2, a, b, actual, &bad,
                                     OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                     OZAKI_METAL_PIPE_FULL_GPU, 0, 0, NULL, NULL) != 0,
            "s=%d Mi_yi_nlimbs>M_nlimbs must be rejected", s);
}

static void check_custom_crt_weight_padding(ozaki_metal_ctx_t *ctx) {
    const uint16_t moduli14[] = {101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167};
    const uint16_t moduli16[] = {101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179};
    check_custom_crt_weight_padding_case(ctx, 14, moduli14, 7);
    check_custom_crt_weight_padding_case(ctx, 16, moduli16, 8);
}

int main(int argc, char **argv) {
    int json_mode = 0;
    int dump_i = 3, dump_j = 5;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--json") == 0) json_mode = 1;
        else if (strcmp(argv[i], "--dump-elem") == 0 && i + 2 < argc) {
            dump_i = atoi(argv[++i]);
            dump_j = atoi(argv[++i]);
        }
    }

    if (!ozaki_metal_is_available()) {
        if (json_mode) {
            printf("{\"available\": false, \"error\": \"No Metal GPU available\"}\n");
        } else {
            fprintf(stderr, "No Metal GPU available in this environment.\n");
        }
        return 2;
    }

    char err_buf[2048] = {0};
    ozaki_metal_ctx_t *ctx = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err_buf, sizeof(err_buf));
    if (!ctx) {
        if (json_mode) {
            printf("{\"available\": true, \"init_ok\": false, \"error\": \"%s\"}\n", err_buf);
        } else {
            fprintf(stderr, "ozaki_metal_create failed: %s\n", err_buf);
        }
        return 1;
    }

    int has_mpfr = ozaki_has_mpfr();
    char dev_name[128];
    int sm = 0, sn = 0, nsg = 0;
    ozaki_metal_device_name(ctx, dev_name, sizeof(dev_name));
    ozaki_metal_active_tile(ctx, &sm, &sn, &nsg);
    int safe_kb = ozaki_metal_max_safe_k_block(ctx);
    int lowbit_gt24 = ozaki_metal_int8_lowbit_exact_gt24(ctx);

    if (!json_mode) {
        printf("=== Metal-Ozaki-FP64 Phase 2 Acceptance Suite ===\n");
        printf("Device: %s | Tile: %dx%d (%d sg) | max_safe_k_block=%d | int8_lowbit_gt24=%d | mpfr=%d\n",
               dev_name, sm, sn, nsg, safe_kb, lowbit_gt24, has_mpfr);
    }

    /* --------------------------------------------------------------------
     * Gate 1: Mod-11 channel outputs -9 and full {5,7,11} -> 3.0; {5,7} -> -1.375
     * -------------------------------------------------------------------- */
    const double A1[2] = {1.5, -0.5};
    const double B1[2] = {2.25, 0.75};
    const uint16_t mods3[3] = {5, 7, 11};
    ozaki_moduli_table_t tbl3;
    ozaki_init_custom_moduli_table(3, mods3, &tbl3);

    int32_t raw_i32_hyb[3] = {0}, raw_i32_gpu[3] = {0};
    double c1_hyb = 0.0, c1_gpu = 0.0;
    uint8_t rem_hyb_mod11 = 0, rem_gpu_mod11 = 0;

    ozaki_trace_t *tr1h = ozaki_trace_alloc(1, 1, 2, 3);
    tr1h->mu_A[0] = 1; tr1h->nu_B[0] = 2;
    CHECK_G(ozaki_metal_dgemm_custom(ctx, 1, 1, 2, A1, B1, &c1_hyb, &tbl3,
                                     OZAKI_SCALE_FAST, OZAKI_CRT_EXACT_INT,
                                     OZAKI_METAL_PIPE_HYBRID_REF, 65536, 1, tr1h, raw_i32_hyb) == 0,
            "Gate 1 hybrid dgemm failed");
    rem_hyb_mod11 = tr1h->C_rem[2];
    ozaki_trace_free(tr1h);

    ozaki_trace_t *tr1g = ozaki_trace_alloc(1, 1, 2, 3);
    tr1g->mu_A[0] = 1; tr1g->nu_B[0] = 2;
    CHECK_G(ozaki_metal_dgemm_custom(ctx, 1, 1, 2, A1, B1, &c1_gpu, &tbl3,
                                     OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_METAL_PIPE_FULL_GPU,
                                     65536, 1, tr1g, raw_i32_gpu) == 0,
            "Gate 1 full_gpu dgemm failed");
    rem_gpu_mod11 = tr1g->C_rem[2];
    ozaki_trace_free(tr1g);

    CHECK_G(raw_i32_hyb[2] == -9, "Gate 1 hybrid mod-11 raw expected -9, got %d", raw_i32_hyb[2]);
    CHECK_G(raw_i32_gpu[2] == -9, "Gate 1 full_gpu mod-11 raw expected -9, got %d", raw_i32_gpu[2]);
    CHECK_G(rem_hyb_mod11 == 2 && rem_gpu_mod11 == 2, "Gate 1 mod-11 u8 residue expected 2");
    CHECK_G(c1_hyb == 3.0 && c1_gpu == 3.0, "Gate 1 output expected 3.0 (got hyb=%.17g gpu=%.17g)", c1_hyb, c1_gpu);

    const uint16_t mods2[2] = {5, 7};
    ozaki_moduli_table_t tbl2;
    ozaki_init_custom_moduli_table(2, mods2, &tbl2);
    double c1_miss = 0.0;
    ozaki_trace_t *tr1m = ozaki_trace_alloc(1, 1, 2, 2);
    tr1m->mu_A[0] = 1; tr1m->nu_B[0] = 2;
    CHECK_G(ozaki_metal_dgemm_custom(ctx, 1, 1, 2, A1, B1, &c1_miss, &tbl2,
                                     OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_METAL_PIPE_FULL_GPU,
                                     65536, 1, tr1m, NULL) == 0,
            "Gate 1 missing-modulus gpu failed");
    ozaki_trace_free(tr1m);
    CHECK_G(c1_miss == -1.375, "Gate 1 missing-modulus expected -1.375, got %.17g", c1_miss);

    check_custom_crt_weight_padding(ctx);

    /* Non-finite input rejection & invalid modulus rejection on C Metal entrypoints */
    {
        double badA[1] = {NAN}, goodB[1] = {1.0}, badC = 0.0;
        CHECK_G(ozaki_metal_dgemm(ctx, 1, 1, 1, badA, goodB, &badC, 16,
                                  OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                  OZAKI_METAL_PIPE_FULL_GPU, 0, NULL, NULL, NULL) != 0,
                "FULL_GPU NaN must return non-zero rc");
        CHECK_G(ozaki_metal_dgemm(ctx, 1, 1, 1, badA, goodB, &badC, 16,
                                  OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                  OZAKI_METAL_PIPE_HYBRID_REF, 0, NULL, NULL, NULL) != 0,
                "HYBRID_REF NaN must return non-zero rc");
        int8_t iA[1] = {-1}, iB[1] = {1};
        uint8_t iC = 0;
        uint16_t bad_m257 = 257, bad_m0 = 0;
        CHECK_G(ozaki_metal_int8_gemm_mod_u8(ctx, 1, 1, 1, 1, iA, iB, &bad_m257, 0, &iC, NULL) != 0,
                "mod_u8 modulus=257 must return non-zero rc");
        CHECK_G(ozaki_metal_int8_gemm_mod_u8(ctx, 1, 1, 1, 1, iA, iB, &bad_m0, 0, &iC, NULL) != 0,
                "mod_u8 modulus=0 must return non-zero rc");
    }

    if (!json_mode) {
        printf("[Gate 1] Mod-11 GPU raw=%d (u8=%u), {5,7,11}->%.6g, {5,7}->%.6g [PASS]\n",
               raw_i32_gpu[2], rem_gpu_mod11, c1_gpu, c1_miss);
    }

    /* --------------------------------------------------------------------
     * Gate 2: Single-modulus n=4096 INT8 timings for the same-device Phase 0 comparison
     * -------------------------------------------------------------------- */
    double g2_raw_ms = 0.0, g2_raw_tops = 0.0, g2_mod_ms = 0.0, g2_mod_tops = 0.0;
    {
        const int N4 = 4096;
        size_t sz_in = (size_t)N4 * N4;
        int8_t *A4 = (int8_t *)malloc(sz_in);
        int8_t *B4 = (int8_t *)malloc(sz_in);
        int32_t *C4_raw = (int32_t *)malloc(sz_in * sizeof(int32_t));
        uint8_t *C4_u8 = (uint8_t *)malloc(sz_in);
        for (size_t i = 0; i < sz_in; i++) {
            A4[i] = (int8_t)((int)(i % 13) - 6);
            B4[i] = (int8_t)((int)((i * 7) % 11) - 5);
        }
        /* Warmup */
        ozaki_metal_int8_gemm_raw(ctx, 1, N4, N4, N4, A4, B4, C4_raw, NULL);
        double t_raw[5], t_mod[3];
        for (int r = 0; r < 5; r++) {
            ozaki_metal_int8_gemm_raw(ctx, 1, N4, N4, N4, A4, B4, C4_raw, &t_raw[r]);
        }
        g2_raw_ms = median_of(t_raw, 5);
        g2_raw_tops = (2.0 * (double)N4 * (double)N4 * (double)N4) / (g2_raw_ms * 1e9);

        uint16_t m255 = 255;
        ozaki_metal_int8_gemm_mod_u8(ctx, 1, N4, N4, N4, A4, B4, &m255, 65536, C4_u8, NULL);
        for (int r = 0; r < 3; r++) {
            ozaki_metal_int8_gemm_mod_u8(ctx, 1, N4, N4, N4, A4, B4, &m255, 65536, C4_u8, &t_mod[r]);
        }
        g2_mod_ms = median_of(t_mod, 3);
        g2_mod_tops = (2.0 * (double)N4 * (double)N4 * (double)N4) / (g2_mod_ms * 1e9);

        /* Verify raw vs mod_u8 parity on sample elements */
        for (size_t k = 0; k < 256; k++) {
            size_t idx = k * 65521ULL % sz_in;
            int64_t ex = (int64_t)C4_raw[idx] % 255;
            if (ex < 0) ex += 255;
            CHECK_G(C4_u8[idx] == (uint8_t)ex, "n=4096 raw vs mod_u8 mismatch at %zu", idx);
        }
        free(A4); free(B4); free(C4_raw); free(C4_u8);
    }
    if (!json_mode) {
        printf("[Gate 2] n=4096 raw %.3f TOPS, mod_u8 %.3f TOPS. "
               "run_phase2_acceptance evaluates the Phase 0 comparison.\n",
               g2_raw_tops, g2_mod_tops);
    }

    /* --------------------------------------------------------------------
     * Gate 3: Full FP64 Parity (non-multiple shapes, s=14..24, FAST/ACCU, 3 CRT modes)
     * -------------------------------------------------------------------- */
    struct {
        int M, N, K;
        ozaki_dist_kind_t dist;
        double param;
        int s;
        ozaki_scale_mode_t scale;
        ozaki_crt_mode_t crt;
        const char *label;
    } g3_cases[] = {
        {37, 53, 71, OZAKI_DIST_UNIFORM, 0.0, 16, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,        "37x53x71_unif_s16_fast_limb16"},
        {37, 53, 71, OZAKI_DIST_PHI,     0.5, 16, OZAKI_SCALE_ACCU, OZAKI_CRT_FIXED_MOD1_96,  "37x53x71_phi05_s16_accu_mod96"},
        {64, 64, 64, OZAKI_DIST_PHI,     0.5, 14, OZAKI_SCALE_FAST, OZAKI_CRT_FIXED_MOD1_128, "64x64x64_phi05_s14_fast_mod128"},
        {128, 96, 113, OZAKI_DIST_PHI,   2.0, 20, OZAKI_SCALE_ACCU, OZAKI_CRT_LIMB16,         "128x96x113_phi20_s20_accu_limb16"},
        {64, 64, 64, OZAKI_DIST_CANCEL,  1e-12, 24, OZAKI_SCALE_ACCU, OZAKI_CRT_LIMB16,       "64x64x64_cancel_s24_accu_limb16"},
    };
    int ng3 = (int)(sizeof(g3_cases) / sizeof(g3_cases[0]));
    ozaki_metrics_t g3_ulp_ref[5] = {{0}}, g3_vs_mpfr[5] = {{0}};
    double g3_gpu_ms[5] = {0}, g3_hyb_ulp[5] = {0};

    for (int ci = 0; ci < ng3; ci++) {
        int M = g3_cases[ci].M, N = g3_cases[ci].N, K = g3_cases[ci].K;
        double *A = (double *)malloc((size_t)M * K * sizeof(double));
        double *B = (double *)malloc((size_t)K * N * sizeof(double));
        double *C_mpfr = has_mpfr ? (double *)malloc((size_t)M * N * sizeof(double)) : NULL;
        double *C_cpu  = (double *)malloc((size_t)M * N * sizeof(double));
        double *C_hyb  = (double *)malloc((size_t)M * N * sizeof(double));
        double *C_gpu  = (double *)malloc((size_t)M * N * sizeof(double));

        if (g3_cases[ci].dist == OZAKI_DIST_CANCEL) {
            ozaki_generate_cancel_pair(M, N, K, g3_cases[ci].param, 800ULL + (uint64_t)ci, A, B);
        } else {
            ozaki_generate_matrix(M, K, g3_cases[ci].dist, g3_cases[ci].param, 500ULL + (uint64_t)ci, A);
            ozaki_generate_matrix(K, N, g3_cases[ci].dist, g3_cases[ci].param, 600ULL + (uint64_t)ci, B);
        }

        if (has_mpfr) {
            CHECK_G(ozaki_dgemm_mpfr(M, N, K, A, B, C_mpfr, 512) == 0, "MPFR failed on %s", g3_cases[ci].label);
        }

        CHECK_G(ozaki_dgemm_ref(M, N, K, A, B, C_cpu, g3_cases[ci].s, g3_cases[ci].scale,
                                g3_cases[ci].crt, OZAKI_ENCODE_U32_BITOPS, 65536, NULL) == 0,
                "CPU ref failed on %s", g3_cases[ci].label);

        CHECK_G(ozaki_metal_dgemm(ctx, M, N, K, A, B, C_hyb, g3_cases[ci].s, g3_cases[ci].scale,
                                  g3_cases[ci].crt, OZAKI_METAL_PIPE_HYBRID_REF, 65536, NULL,
                                  NULL, NULL) == 0,
                "HYBRID_REF failed on %s", g3_cases[ci].label);

        CHECK_G(ozaki_metal_dgemm(ctx, M, N, K, A, B, C_gpu, g3_cases[ci].s, g3_cases[ci].scale,
                                  g3_cases[ci].crt, OZAKI_METAL_PIPE_FULL_GPU, 65536, NULL,
                                  &g3_gpu_ms[ci], NULL) == 0,
                "FULL_GPU failed on %s", g3_cases[ci].label);

        ozaki_metrics_t m_hyb;
        ozaki_compute_metrics(M, N, K, A, B, C_hyb, C_cpu, &m_hyb);
        ozaki_compute_metrics(M, N, K, A, B, C_gpu, C_cpu, &g3_ulp_ref[ci]);
        g3_hyb_ulp[ci] = (double)m_hyb.max_ulp_diff;

        CHECK_G(m_hyb.max_ulp_diff == 0ULL, "HYBRID_REF vs CPU ref ULP=%llu on %s",
                (unsigned long long)m_hyb.max_ulp_diff, g3_cases[ci].label);
        CHECK_G(g3_ulp_ref[ci].max_ulp_diff == 0ULL, "FULL_GPU vs CPU ref ULP=%llu on %s",
                (unsigned long long)g3_ulp_ref[ci].max_ulp_diff, g3_cases[ci].label);
        if (has_mpfr) {
            ozaki_compute_metrics(M, N, K, A, B, C_gpu, C_mpfr, &g3_vs_mpfr[ci]);
            CHECK_G(g3_vs_mpfr[ci].err_elem <= 1e-15, "FULL_GPU err_elem=%.3e > 1e-15 on %s",
                    g3_vs_mpfr[ci].err_elem, g3_cases[ci].label);
        }

        if (!json_mode) {
            if (has_mpfr) {
                printf("[Gate 3] %-32s | ULP vs C11: %llu (hyb %.0f) | err_elem vs MPFR: %.2e | %.2f ms\n",
                       g3_cases[ci].label, (unsigned long long)g3_ulp_ref[ci].max_ulp_diff,
                       g3_hyb_ulp[ci], g3_vs_mpfr[ci].err_elem, g3_gpu_ms[ci]);
            } else {
                printf("[Gate 3] %-32s | ULP vs C11: %llu (hyb %.0f) | err_elem vs Truth: N/A (no MPFR) | %.2f ms\n",
                       g3_cases[ci].label, (unsigned long long)g3_ulp_ref[ci].max_ulp_diff,
                       g3_hyb_ulp[ci], g3_gpu_ms[ci]);
            }
        }

        free(A); free(B); free(C_mpfr); free(C_cpu); free(C_hyb); free(C_gpu);
    }

    /* --------------------------------------------------------------------
     * Gate 3b: Sparse-Overlap Counterexample (t=2^-50 at s=14, t=2^-35 at s=10)
     * -------------------------------------------------------------------- */
    double sp_exact50 = ldexp(1.0, -100);
    double sp_cpu50_m128 = 0.0, sp_gpu50_l16 = 0.0, sp_gpu50_m128 = 0.0, sp_gpu50_m96 = 0.0;
    double sp_exact35 = ldexp(1.0, -70);
    double sp_cpu35_m96 = 0.0, sp_gpu35_m96 = 0.0;
    {
        const double t50 = ldexp(1.0, -50);
        const double A50[3] = {1.0, t50, 0.0};
        const double B50[3] = {0.0, t50, 1.0};
        CHECK_G(ozaki_dgemm_ref(1, 1, 3, A50, B50, &sp_cpu50_m128, 14, OZAKI_SCALE_ACCU, OZAKI_CRT_FIXED_MOD1_128,
                                OZAKI_ENCODE_U32_BITOPS, 65536, NULL) == 0, "Gate 3b CPU s14 mod128 failed");
        CHECK_G(ozaki_metal_dgemm(ctx, 1, 1, 3, A50, B50, &sp_gpu50_l16, 14, OZAKI_SCALE_ACCU, OZAKI_CRT_LIMB16,
                                  OZAKI_METAL_PIPE_FULL_GPU, 0, NULL, NULL, NULL) == 0, "Gate 3b GPU s14 l16 failed");
        CHECK_G(ozaki_metal_dgemm(ctx, 1, 1, 3, A50, B50, &sp_gpu50_m128, 14, OZAKI_SCALE_ACCU, OZAKI_CRT_FIXED_MOD1_128,
                                  OZAKI_METAL_PIPE_FULL_GPU, 0, NULL, NULL, NULL) == 0, "Gate 3b GPU s14 mod128 failed");
        CHECK_G(ozaki_metal_dgemm(ctx, 1, 1, 3, A50, B50, &sp_gpu50_m96, 14, OZAKI_SCALE_ACCU, OZAKI_CRT_FIXED_MOD1_96,
                                  OZAKI_METAL_PIPE_FULL_GPU, 0, NULL, NULL, NULL) == 0, "Gate 3b GPU s14 mod96 failed");

        CHECK_G(sp_cpu50_m128 == sp_exact50 && sp_gpu50_l16 == sp_exact50 &&
                sp_gpu50_m128 == sp_exact50 && sp_gpu50_m96 == sp_exact50,
                "Gate 3b sparse t=2^-50 mismatch: exact=%.17e cpu128=%.17e gpu_l16=%.17e gpu128=%.17e gpu96=%.17e",
                sp_exact50, sp_cpu50_m128, sp_gpu50_l16, sp_gpu50_m128, sp_gpu50_m96);

        const double t35 = ldexp(1.0, -35);
        const double A35[3] = {1.0, t35, 0.0};
        const double B35[3] = {0.0, t35, 1.0};
        CHECK_G(ozaki_dgemm_ref(1, 1, 3, A35, B35, &sp_cpu35_m96, 10, OZAKI_SCALE_ACCU, OZAKI_CRT_FIXED_MOD1_96,
                                OZAKI_ENCODE_U32_BITOPS, 65536, NULL) == 0, "Gate 3b CPU s10 mod96 failed");
        CHECK_G(ozaki_metal_dgemm(ctx, 1, 1, 3, A35, B35, &sp_gpu35_m96, 10, OZAKI_SCALE_ACCU, OZAKI_CRT_FIXED_MOD1_96,
                                  OZAKI_METAL_PIPE_FULL_GPU, 0, NULL, NULL, NULL) == 0, "Gate 3b GPU s10 mod96 failed");
        CHECK_G(sp_cpu35_m96 == sp_exact35 && sp_gpu35_m96 == sp_exact35,
                "Gate 3b sparse t=2^-35 mismatch: exact=%.17e cpu96=%.17e gpu96=%.17e",
                sp_exact35, sp_cpu35_m96, sp_gpu35_m96);
    }
    if (!json_mode) {
        printf("[Gate 3b] Sparse t=2^-50 s=14 ACCU (exact=%.17e): CPU mod128=%.17e | GPU limb16=%.17e | GPU mod128=%.17e | GPU mod96(fb)=%.17e [PASS]\n",
               sp_exact50, sp_cpu50_m128, sp_gpu50_l16, sp_gpu50_m128, sp_gpu50_m96);
        printf("[Gate 3b] Sparse t=2^-35 s=10 ACCU (exact=%.17e): CPU mod96=%.17e | GPU mod96(native)=%.17e [PASS]\n",
               sp_exact35, sp_cpu35_m96, sp_gpu35_m96);
    }

    /* --------------------------------------------------------------------
     * Gate 4: GPU K = 2^17 + 1 = 131073 Anti-Saturation K-Blocking Test
     * -------------------------------------------------------------------- */
    const uint16_t k4_mods[4] = {256, 255, 253, 191};
    const int k4_M = 32, k4_N = 32, k4_K = 131073;
    int g4_ok = 1;
    uint8_t k4_obs[4] = {0}, k4_exp[4] = {0};
    {
        int8_t *A4k = (int8_t *)malloc((size_t)4 * k4_M * k4_K);
        int8_t *B4k = (int8_t *)malloc((size_t)4 * k4_N * k4_K);
        uint8_t *C4k = (uint8_t *)malloc((size_t)4 * k4_M * k4_N);
        memset(A4k, (uint8_t)(int8_t)(-128), (size_t)4 * k4_M * k4_K);
        memset(B4k, (uint8_t)(int8_t)(-128), (size_t)4 * k4_N * k4_K);

        CHECK_G(ozaki_metal_int8_gemm_mod_u8(ctx, 4, k4_M, k4_N, k4_K, A4k, B4k, k4_mods, 65536, C4k, NULL) == 0,
                "Gate 4 K=131073 GPU mod_u8 failed");

        int64_t exact_sum = (int64_t)k4_K * 16384LL;
        for (int b = 0; b < 4; b++) {
            uint8_t ex = (uint8_t)(exact_sum % (int64_t)k4_mods[b]);
            k4_exp[b] = ex;
            k4_obs[b] = C4k[(size_t)b * k4_M * k4_N];
            for (int idx = 0; idx < k4_M * k4_N; idx++) {
                if (C4k[(size_t)b * k4_M * k4_N + idx] != ex) {
                    g4_ok = 0;
                    break;
                }
            }
            CHECK_G(g4_ok == 1, "Gate 4 m=%u mismatch: obs=%u exp=%u", k4_mods[b], k4_obs[b], ex);
        }
        free(A4k); free(B4k); free(C4k);
    }
    if (!json_mode) {
        printf("[Gate 4] K=131073 (-128*-128) GPU blocked residues: "
               "256->%u(%u), 255->%u(%u), 253->%u(%u), 191->%u(%u) [%s]\n",
               k4_obs[0], k4_exp[0], k4_obs[1], k4_exp[1], k4_obs[2], k4_exp[2], k4_obs[3], k4_exp[3],
               g4_ok ? "PASS" : "FAIL");
    }

    /* --------------------------------------------------------------------
     * Gate 4b: M2 Low-Bit >2^24 Probe & Device-Safe K-Blocking Verification
     * -------------------------------------------------------------------- */
    struct {
        const char *label;
        int K;
        int64_t expected0;
        int32_t raw0;
        int mismatches;
        int passed;
    } g4b_cases[4] = {
        {"k1025_pow2_24_plus_1",      1025, 0, 0, 0, 1},
        {"k4096_zpad_pow2_24_plus_1", 4096, 0, 0, 0, 1},
        {"k4096_mixed_sign_cancel",   4096, 0, 0, 0, 1},
        {"k4096_neg127x127",          4096, 0, 0, 0, 1},
    };
    uint64_t g4b_dgemm_ulp = 0;
    {
        const int lbM = 32, lbN = 32, maxK = 4096;
        int8_t *lA = (int8_t *)malloc((size_t)4 * lbM * maxK);
        int8_t *lB = (int8_t *)malloc((size_t)4 * lbN * maxK);
        int32_t *lC_raw = (int32_t *)malloc((size_t)lbM * lbN * sizeof(int32_t));
        uint8_t *lC_u8 = (uint8_t *)malloc((size_t)4 * lbM * lbN);

        for (int ci = 0; ci < 4; ci++) {
            int K = g4b_cases[ci].K;
            for (int i = 0; i < lbM; i++) {
                int8_t *arow = &lA[(size_t)i * K];
                if (ci == 0) {
                    for (int k = 0; k < 1024; k++) arow[k] = (int8_t)-128;
                    arow[1024] = (int8_t)1;
                } else if (ci == 1) {
                    for (int k = 0; k < 1024; k++) arow[k] = (int8_t)-128;
                    arow[1024] = (int8_t)((i & 7) + 1);
                    for (int k = 1025; k < K; k++) arow[k] = (int8_t)0;
                } else if (ci == 2) {
                    for (int k = 0; k < 1024; k++) arow[k] = (int8_t)-128;
                    arow[1024] = (int8_t)((i & 7) + 1);
                    for (int k = 1025; k < 2048; k++) arow[k] = (int8_t)-128;
                    for (int k = 2048; k < 3072; k++) arow[k] = (int8_t)127;
                    for (int k = 3072; k < K; k++) arow[k] = (int8_t)127;
                } else {
                    for (int k = 0; k < K; k++) arow[k] = (int8_t)-127;
                }
            }
            for (int j = 0; j < lbN; j++) {
                int8_t *bcol = &lB[(size_t)j * K];
                if (ci == 0) {
                    for (int k = 0; k < 1024; k++) bcol[k] = (int8_t)-128;
                    bcol[1024] = (int8_t)1;
                } else if (ci == 1) {
                    for (int k = 0; k < 1024; k++) bcol[k] = (int8_t)-128;
                    bcol[1024] = (int8_t)1;
                    for (int k = 1025; k < K; k++) bcol[k] = (int8_t)0;
                } else if (ci == 2) {
                    for (int k = 0; k < 1024; k++) bcol[k] = (int8_t)-128;
                    bcol[1024] = (int8_t)1;
                    for (int k = 1025; k < 2048; k++) bcol[k] = (int8_t)127;
                    for (int k = 2048; k < 3072; k++) bcol[k] = (int8_t)-127;
                    for (int k = 3072; k < K; k++) bcol[k] = (int8_t)127;
                } else {
                    for (int k = 0; k < K; k++) bcol[k] = (int8_t)127;
                }
            }
            for (int b = 1; b < 4; b++) {
                memcpy(&lA[(size_t)b * lbM * K], lA, (size_t)lbM * K);
                memcpy(&lB[(size_t)b * lbN * K], lB, (size_t)lbN * K);
            }

            CHECK_G(ozaki_metal_int8_gemm_raw(ctx, 1, lbM, lbN, K, lA, lB, lC_raw, NULL) == 0,
                    "Gate 4b raw failed on %s", g4b_cases[ci].label);
            g4b_cases[ci].raw0 = lC_raw[0];

            /* Intentionally pass 65536 to confirm guardrail clamps to max_safe_k_block */
            CHECK_G(ozaki_metal_int8_gemm_mod_u8(ctx, 4, lbM, lbN, K, lA, lB, k4_mods, 65536, lC_u8, NULL) == 0,
                    "Gate 4b mod_u8 failed on %s", g4b_cases[ci].label);

            int mismatches = 0;
            for (int i = 0; i < lbM; i++) {
                for (int j = 0; j < lbN; j++) {
                    int64_t ex = 0;
                    for (int k = 0; k < K; k++) {
                        ex += (int64_t)lA[(size_t)i * K + k] * (int64_t)lB[(size_t)j * K + k];
                    }
                    if (i == 0 && j == 0) g4b_cases[ci].expected0 = ex;
                    for (int b = 0; b < 4; b++) {
                        int64_t mod_val = (int64_t)k4_mods[b];
                        int64_t er = ex % mod_val;
                        if (er < 0) er += mod_val;
                        uint8_t got = lC_u8[((size_t)b * lbM + i) * lbN + j];
                        if (got != (uint8_t)er) mismatches++;
                    }
                }
            }
            g4b_cases[ci].mismatches = mismatches;
            g4b_cases[ci].passed = (mismatches == 0) ? 1 : 0;
            CHECK_G(mismatches == 0, "Gate 4b %s had %d mod_u8 mismatches across full tile",
                    g4b_cases[ci].label, mismatches);
        }
        free(lA); free(lB); free(lC_raw); free(lC_u8);

        /* End-to-end K=4096 FP64 FULL_GPU parity with auto-clamped k_block */
        double *DA = (double *)malloc((size_t)lbM * maxK * sizeof(double));
        double *DB = (double *)malloc((size_t)maxK * lbN * sizeof(double));
        double *DC_cpu = (double *)malloc((size_t)lbM * lbN * sizeof(double));
        double *DC_gpu = (double *)malloc((size_t)lbM * lbN * sizeof(double));
        ozaki_generate_matrix(lbM, maxK, OZAKI_DIST_PHI, 0.5, 40961ULL, DA);
        ozaki_generate_matrix(maxK, lbN, OZAKI_DIST_PHI, 0.5, 40962ULL, DB);
        CHECK_G(ozaki_dgemm_ref(lbM, lbN, maxK, DA, DB, DC_cpu, 16,
                                OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 1024, NULL) == 0,
                "Gate 4b K=4096 CPU ref failed");
        CHECK_G(ozaki_metal_dgemm(ctx, lbM, lbN, maxK, DA, DB, DC_gpu, 16,
                                  OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_METAL_PIPE_FULL_GPU,
                                  65536, NULL, NULL, NULL) == 0,
                "Gate 4b K=4096 FULL_GPU failed");
        ozaki_metrics_t m4b;
        ozaki_compute_metrics(lbM, lbN, maxK, DA, DB, DC_gpu, DC_cpu, &m4b);
        g4b_dgemm_ulp = m4b.max_ulp_diff;
        CHECK_G(g4b_dgemm_ulp == 0ULL, "Gate 4b K=4096 FULL_GPU ULP vs C11=%llu",
                (unsigned long long)g4b_dgemm_ulp);
        free(DA); free(DB); free(DC_cpu); free(DC_gpu);
    }
    if (!json_mode) {
        for (int ci = 0; ci < 4; ci++) {
            printf("[Gate 4b] %-25s | K=%4d | exp0=%12lld | raw0=%12d | mod_u8_err=%d [%s]\n",
                   g4b_cases[ci].label, g4b_cases[ci].K, (long long)g4b_cases[ci].expected0,
                   g4b_cases[ci].raw0, g4b_cases[ci].mismatches, g4b_cases[ci].passed ? "PASS" : "FAIL");
        }
        printf("[Gate 4b] K=4096 FULL_GPU (LIMB16, s=16, clamped kb=%d) vs C11 ULP: %llu [PASS]\n",
               safe_kb, (unsigned long long)g4b_dgemm_ulp);
    }

    /* --------------------------------------------------------------------
     * Gate 5: Element Inspector Trace (64x64x64, phi=0.5, s=16, FULL_GPU LIMB16)
     * -------------------------------------------------------------------- */
    const int TM = 64, TN = 64, TK = 64, TS = 16;
    if (dump_i < 0 || dump_i >= TM) dump_i = 0;
    if (dump_j < 0 || dump_j >= TN) dump_j = 0;

    double *TA = (double *)malloc((size_t)TM * TK * sizeof(double));
    double *TB = (double *)malloc((size_t)TK * TN * sizeof(double));
    double *TC_mpfr = has_mpfr ? (double *)malloc((size_t)TM * TN * sizeof(double)) : NULL;
    double *TC_cpu = (double *)malloc((size_t)TM * TN * sizeof(double));
    double *TC_gpu = (double *)malloc((size_t)TM * TN * sizeof(double));
    ozaki_generate_matrix(TM, TK, OZAKI_DIST_PHI, 0.5, 901ULL, TA);
    ozaki_generate_matrix(TK, TN, OZAKI_DIST_PHI, 0.5, 902ULL, TB);
    if (has_mpfr) {
        CHECK_G(ozaki_dgemm_mpfr(TM, TN, TK, TA, TB, TC_mpfr, 512) == 0, "Gate 5 MPFR failed");
    }

    ozaki_trace_t *tr_cpu = ozaki_trace_alloc(TM, TN, TK, TS);
    ozaki_trace_t *tr_gpu = ozaki_trace_alloc(TM, TN, TK, TS);
    ozaki_dgemm_ref(TM, TN, TK, TA, TB, TC_cpu, TS, OZAKI_SCALE_FAST, OZAKI_CRT_EXACT_INT,
                    OZAKI_ENCODE_U32_BITOPS, 65536, tr_cpu);
    ozaki_metal_dgemm(ctx, TM, TN, TK, TA, TB, TC_gpu, TS, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                      OZAKI_METAL_PIPE_FULL_GPU, 65536, tr_gpu, NULL, NULL);

    size_t eidx = (size_t)dump_i * TN + dump_j;
    ozaki_moduli_table_t tbl16;
    ozaki_init_moduli_table(TS, &tbl16);

    if (!json_mode) {
        printf("[Gate 5] Element Trace (%d, %d) on 64x64x64 phi=0.5 s=16 FULL_GPU(LIMB16):\n", dump_i, dump_j);
        if (tr_cpu->Z_exact_overflow) {
            printf("  mu_A[%d]=%d, nu_B[%d]=%d, Z_exact_i64=overflow (>int64) (overflow=%d)\n",
                   dump_i, tr_gpu->mu_A[dump_i], dump_j, tr_gpu->nu_B[dump_j],
                   tr_cpu->Z_exact_overflow);
        } else {
            printf("  mu_A[%d]=%d, nu_B[%d]=%d, Z_exact_i64=%lld (overflow=%d)\n",
                   dump_i, tr_gpu->mu_A[dump_i], dump_j, tr_gpu->nu_B[dump_j],
                   (long long)tr_cpu->Z_exact_i64[eidx], tr_cpu->Z_exact_overflow);
        }
        printf("  GPU uint8 residues (t=0..15):");
        for (int t = 0; t < TS; t++) {
            printf(" %u:%u", tbl16.m[t], tr_gpu->C_rem[(size_t)t * TM * TN + eidx]);
        }
        printf("\n");
        if (has_mpfr) {
            printf("  Layer2=%.17g | GPU Layer3=%.17g | MPFR=%.17g\n",
                   tr_cpu->C_layer2[eidx], TC_gpu[eidx], TC_mpfr[eidx]);
        } else {
            printf("  Layer2=%.17g | GPU Layer3=%.17g | Truth=N/A (no MPFR)\n",
                   tr_cpu->C_layer2[eidx], TC_gpu[eidx]);
        }
    } else {
        const char *truth_backend = has_mpfr ? "mpfr" : "none";
        printf("{\n");
        printf("  \"fingerprint\": ");
        bench_print_fingerprint_json(stdout);
        printf(",\n");
        printf("  \"device\": \"%s\", \"tile\": {\"sm\": %d, \"sn\": %d, \"nsg\": %d}, "
               "\"max_safe_k_block\": %d, \"int8_lowbit_exact_gt24\": %s, "
               "\"has_mpfr\": %s, \"truth_backend\": \"%s\", \"truth_gates_evaluated\": %s,\n",
               dev_name, sm, sn, nsg, safe_kb, lowbit_gt24 ? "true" : "false",
               has_mpfr ? "true" : "false", truth_backend, has_mpfr ? "true" : "false");
        printf("  \"gate1_hand_calc\": {\"mod11_raw_hyb\": %d, \"mod11_raw_gpu\": %d, \"mod11_u8_gpu\": %u, "
               "\"out_hyb\": %.17g, \"out_gpu\": %.17g, \"missing_mod_out_gpu\": %.17g, \"passed\": %s},\n",
               raw_i32_hyb[2], raw_i32_gpu[2], rem_gpu_mod11, c1_hyb, c1_gpu, c1_miss,
               (raw_i32_gpu[2] == -9 && c1_gpu == 3.0 && c1_miss == -1.375) ? "true" : "false");
        printf("  \"gate2_single_mod_4096\": {\"raw_ms\": %.6f, \"raw_tops\": %.9f, "
               "\"mod_u8_ms\": %.6f, \"mod_u8_tops\": %.9f, \"passed\": null},\n",
               g2_raw_ms, g2_raw_tops, g2_mod_ms, g2_mod_tops);
        printf("  \"gate3_parity\": [\n");
        for (int ci = 0; ci < ng3; ci++) {
            if (has_mpfr) {
                printf("%s    {\"label\": \"%s\", \"M\": %d, \"N\": %d, \"K\": %d, \"s\": %d, "
                       "\"ulp_vs_c11\": %llu, \"hyb_ulp_vs_c11\": %.0f, \"err_elem_vs_mpfr\": %.3e, \"truth_evaluated\": true, \"gpu_ms\": %.3f}",
                       (ci > 0 ? ",\n" : ""), g3_cases[ci].label, g3_cases[ci].M, g3_cases[ci].N, g3_cases[ci].K,
                       g3_cases[ci].s, (unsigned long long)g3_ulp_ref[ci].max_ulp_diff,
                       g3_hyb_ulp[ci], g3_vs_mpfr[ci].err_elem, g3_gpu_ms[ci]);
            } else {
                printf("%s    {\"label\": \"%s\", \"M\": %d, \"N\": %d, \"K\": %d, \"s\": %d, "
                       "\"ulp_vs_c11\": %llu, \"hyb_ulp_vs_c11\": %.0f, \"err_elem_vs_mpfr\": null, \"truth_evaluated\": false, \"gpu_ms\": %.3f}",
                       (ci > 0 ? ",\n" : ""), g3_cases[ci].label, g3_cases[ci].M, g3_cases[ci].N, g3_cases[ci].K,
                       g3_cases[ci].s, (unsigned long long)g3_ulp_ref[ci].max_ulp_diff,
                       g3_hyb_ulp[ci], g3_gpu_ms[ci]);
            }
        }
        printf("\n  ],\n");
        printf("  \"gate3b_sparse_overlap\": {\"t2m50_s14_exact\": %.17e, \"t2m50_cpu_mod128\": %.17e, "
               "\"t2m50_gpu_limb16\": %.17e, \"t2m50_gpu_mod128\": %.17e, \"t2m50_gpu_mod96\": %.17e, "
               "\"t2m35_s10_exact\": %.17e, \"t2m35_cpu_mod96\": %.17e, \"t2m35_gpu_mod96\": %.17e, \"passed\": %s},\n",
               sp_exact50, sp_cpu50_m128, sp_gpu50_l16, sp_gpu50_m128, sp_gpu50_m96,
               sp_exact35, sp_cpu35_m96, sp_gpu35_m96,
               (sp_cpu50_m128 == sp_exact50 && sp_gpu50_m128 == sp_exact50 &&
                sp_gpu50_m96 == sp_exact50 && sp_gpu35_m96 == sp_exact35) ? "true" : "false");
        printf("  \"gate4_kblock_gpu\": {\"K\": %d, \"passed\": %s, \"cases\": [", k4_K, g4_ok ? "true" : "false");
        for (int b = 0; b < 4; b++) {
            printf("%s{\"m\": %u, \"observed\": %u, \"expected\": %u}",
                   (b > 0 ? ", " : ""), k4_mods[b], k4_obs[b], k4_exp[b]);
        }
        printf("]},\n");
        printf("  \"gate4b_lowbit_long_k\": {\"dgemm_4096_ulp_vs_c11\": %llu, \"cases\": [",
               (unsigned long long)g4b_dgemm_ulp);
        for (int ci = 0; ci < 4; ci++) {
            printf("%s{\"case\": \"%s\", \"K\": %d, \"expected0\": %lld, \"raw0\": %d, \"mod_u8_mismatches\": %d, \"passed\": %s}",
                   (ci > 0 ? ", " : ""), g4b_cases[ci].label, g4b_cases[ci].K,
                   (long long)g4b_cases[ci].expected0, g4b_cases[ci].raw0,
                   g4b_cases[ci].mismatches, g4b_cases[ci].passed ? "true" : "false");
        }
        printf("]},\n");
        printf("  \"gate5_elem_trace\": {\"i\": %d, \"j\": %d, \"mu_i\": %d, \"nu_j\": %d, "
               "\"Z_exact_i64\": %lld, \"Z_overflow\": %d, \"layer2_f64\": %.17g, \"gpu_f64\": %.17g, ",
               dump_i, dump_j, tr_gpu->mu_A[dump_i], tr_gpu->nu_B[dump_j],
               (long long)tr_cpu->Z_exact_i64[eidx], tr_cpu->Z_exact_overflow,
               tr_cpu->C_layer2[eidx], TC_gpu[eidx]);
        if (has_mpfr) {
            printf("\"mpfr_f64\": %.17g, \"truth_f64\": %.17g, ", TC_mpfr[eidx], TC_mpfr[eidx]);
        } else {
            printf("\"mpfr_f64\": null, \"truth_f64\": null, ");
        }
        printf("\"residues_u8\": [");
        for (int t = 0; t < TS; t++) {
            printf("%s{\"m\": %u, \"u8\": %u}", (t > 0 ? ", " : ""), tbl16.m[t],
                   tr_gpu->C_rem[(size_t)t * TM * TN + eidx]);
        }
        printf("]},\n");
        printf("  \"evaluated_gates_passed\": %s,\n", (g_failures == 0) ? "true" : "false");
        printf("  \"all_passed\": false\n"); /* Python resolves the hardware baseline. */
        printf("}\n");
    }

    ozaki_trace_free(tr_cpu);
    ozaki_trace_free(tr_gpu);
    free(TA); free(TB); free(TC_mpfr); free(TC_cpu); free(TC_gpu);
    ozaki_metal_destroy(ctx);

    if (g_failures == 0) {
        if (!json_mode) printf("Device checks passed. Use the acceptance runner for the same-device throughput gate.\n");
        return 0;
    }
    fprintf(stderr, "PHASE 2 FAILED %d assertions!\n", g_failures);
    return 1;
}
