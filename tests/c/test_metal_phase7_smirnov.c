#define _DARWIN_C_SOURCE
#define _POSIX_C_SOURCE 200809L

#include "ozaki.h"
#include "ozaki_metal.h"
#include "ozaki_smirnov.h"
#include "ozaki_zgemm.h"
#include "ozaki_zsolver.h"
#include "../../csrc/metal/ozaki_metal_internal.h"

#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#ifdef OZAKI_ENABLE_TEST_HOOKS
extern int ozaki_fastmm_exec_plan_for_test(
    int requested,
    int M, int N, int K, int s,
    int supports_apple10, int is_zgemm_2m,
    int safe_k_block, int profile_raw,
    uint64_t recommended_bytes, uint64_t max_buf_bytes,
    uint64_t env_cap_bytes, int env_block_dim,
    int *out_kind, int *out_resolved_algo, int *out_wino_mode,
    int *out_fused_enc, int *out_fused_crt, int *out_wave_slices,
    int *out_double_uv, uint64_t *out_extra_bytes, uint64_t *out_est_total_bytes);
#endif

static uint64_t query_host_ram_bytes(void) {
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) != 0) return 0;
    return mem;
}

static uint64_t g_rng_state = 0x9E3779B97F4A7C15ULL;

static uint64_t xorshift64(void) {
    uint64_t x = g_rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng_state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static double rand_uniform(void) {
    return ((double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static double wall_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t f64_bits(double x) {
    uint64_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static void fill_f64_mat(double *p, int rows, int cols, int ld) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            p[(size_t)i * (size_t)ld + (size_t)j] = rand_uniform();
        }
        for (int j = cols; j < ld; ++j) {
            p[(size_t)i * (size_t)ld + (size_t)j] = 12345.6789; /* sentinel */
        }
    }
}

static void fill_z64_mat(ozaki_complex64_t *p, int rows, int cols, int ld) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            p[(size_t)i * (size_t)ld + (size_t)j].re = rand_uniform();
            p[(size_t)i * (size_t)ld + (size_t)j].im = rand_uniform();
        }
        for (int j = cols; j < ld; ++j) {
            p[(size_t)i * (size_t)ld + (size_t)j].re = 9876.5;
            p[(size_t)i * (size_t)ld + (size_t)j].im = -4321.25;
        }
    }
}

static int compare_f64_exact(const double *a, const double *b, int M, int N, int ld,
                             size_t *out_diffs) {
    size_t diffs = 0;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            size_t idx = (size_t)i * (size_t)ld + (size_t)j;
            if (f64_bits(a[idx]) != f64_bits(b[idx])) {
                if (diffs < 5) {
                    fprintf(stderr, "  DIFF at (%d,%d): ref=%.17g (0x%016llx) got=%.17g (0x%016llx)\n",
                            i, j, a[idx], (unsigned long long)f64_bits(a[idx]),
                            b[idx], (unsigned long long)f64_bits(b[idx]));
                }
                diffs++;
            }
        }
        for (int j = N; j < ld; ++j) {
            size_t idx = (size_t)i * (size_t)ld + (size_t)j;
            if (f64_bits(a[idx]) != f64_bits(b[idx])) {
                if (diffs < 5) {
                    fprintf(stderr, "  SENTINEL CORRUPTION at (%d,%d)!\n", i, j);
                }
                diffs++;
            }
        }
    }
    if (out_diffs) *out_diffs = diffs;
    return diffs == 0 ? 0 : -1;
}

static int compare_z64_exact(const ozaki_complex64_t *a, const ozaki_complex64_t *b,
                             int M, int N, int ld, size_t *out_diffs) {
    size_t diffs = 0;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < ld; ++j) {
            size_t idx = (size_t)i * (size_t)ld + (size_t)j;
            if (f64_bits(a[idx].re) != f64_bits(b[idx].re) ||
                f64_bits(a[idx].im) != f64_bits(b[idx].im)) {
                if (diffs < 5) {
                    fprintf(stderr, "  %s at (%d,%d): ref=(%.17g,%.17g) got=(%.17g,%.17g)\n",
                            (j < N) ? "ZDIFF" : "ZSENTINEL",
                            i, j, a[idx].re, a[idx].im, b[idx].re, b[idx].im);
                }
                diffs++;
            }
        }
    }
    if (out_diffs) *out_diffs = diffs;
    return diffs == 0 ? 0 : -1;
}

static int test_dgemm_case_algo(ozaki_metal_ctx_t *ctx,
                                int M, int N, int K,
                                int lda, int ldb, int ldc,
                                double alpha, double beta, int s,
                                int page_aligned,
                                ozaki_fastmm_algo_t algo) {
    size_t na = (size_t)M * (size_t)lda;
    size_t nb = (size_t)K * (size_t)ldb;
    size_t nc = (size_t)M * (size_t)ldc;
    size_t ba = na * sizeof(double);
    size_t bb = nb * sizeof(double);
    size_t bc = nc * sizeof(double);
    if (page_aligned) {
        const size_t ps = 16384;
        ba = ((ba + ps - 1) / ps) * ps;
        bb = ((bb + ps - 1) / ps) * ps;
        bc = ((bc + ps - 1) / ps) * ps;
    }

    double *A = NULL, *B = NULL, *C_ref = NULL, *C_got = NULL;
    if (page_aligned) {
        if (posix_memalign((void **)&A, 16384, ba) != 0 ||
            posix_memalign((void **)&B, 16384, bb) != 0 ||
            posix_memalign((void **)&C_ref, 16384, bc) != 0 ||
            posix_memalign((void **)&C_got, 16384, bc) != 0) {
            fprintf(stderr, "OOM in test_dgemm_case\n");
            free(A); free(B); free(C_ref); free(C_got);
            return -1;
        }
    } else {
        A = (double *)malloc(ba > 0 ? ba : 8);
        B = (double *)malloc(bb > 0 ? bb : 8);
        C_ref = (double *)malloc(bc > 0 ? bc : 8);
        C_got = (double *)malloc(bc > 0 ? bc : 8);
        if (!A || !B || !C_ref || !C_got) {
            free(A); free(B); free(C_ref); free(C_got);
            return -1;
        }
    }

    fill_f64_mat(A, M, K, lda);
    fill_f64_mat(B, K, N, ldb);
    fill_f64_mat(C_ref, M, N, ldc);
    memcpy(C_got, C_ref, nc * sizeof(double));

    ozaki_metal_gemm_options_t opts;
    ozaki_metal_gemm_options_init(&opts);
    opts.s = (s == 0) ? 16 : s;
    opts.scale_mode = OZAKI_SCALE_FAST;
    opts.crt_mode = OZAKI_CRT_LIMB16;
    opts.backend = OZAKI_BACKEND_METAL;

    ozaki_metal_gemm_info_t ref_info;
    int rc_ref = ozaki_metal_dgemm_blas(
        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        M, N, K, alpha, A, lda, B, ldb, beta, C_ref, ldc, &opts, &ref_info);

    ozaki_smirnov_info_t sm_info;
    int rc_got = (algo == OZAKI_FASTMM_ALGO_AUTO)
        ? ozaki_metal_dgemm_smirnov(ctx, M, N, K, alpha, A, lda, B, ldb, beta, C_got, ldc, s, &sm_info)
        : ozaki_metal_dgemm_fastmm(ctx, M, N, K, alpha, A, lda, B, ldb, beta, C_got, ldc, s, algo, &sm_info);

    if (rc_ref != 0 || rc_got != 0) {
        fprintf(stderr, "FAIL [%s] (%dx%dx%d s=%d a=%g b=%g): rc_ref=%d rc_got=%d\n",
                ozaki_fastmm_algo_name(algo), M, N, K, s, alpha, beta, rc_ref, rc_got);
        free(A); free(B); free(C_ref); free(C_got);
        return -1;
    }

    int eff_s = (s == 0) ? 16 : s;
    if (alpha != 0.0 && K > 0) {
        const int total_accounted =
            sm_info.odd_slices_used + sm_info.winograd_slices_used + sm_info.standard_slices_used;
        if (total_accounted != eff_s) {
            fprintf(stderr, "FAIL [%s] slice accounting: odd=%d wino=%d std=%d (expected sum %d)\n",
                    ozaki_fastmm_algo_name(algo), sm_info.odd_slices_used,
                    sm_info.winograd_slices_used, sm_info.standard_slices_used, eff_s);
            free(A); free(B); free(C_ref); free(C_got);
            return -1;
        }
        if (algo == OZAKI_FASTMM_ALGO_WINOGRAD &&
            (sm_info.tensor_rank != 7 || sm_info.winograd_slices_used != eff_s)) {
            fprintf(stderr, "FAIL [winograd] metadata: rank=%d wino=%d\n",
                    sm_info.tensor_rank, sm_info.winograd_slices_used);
            free(A); free(B); free(C_ref); free(C_got);
            return -1;
        }
        if (algo == OZAKI_FASTMM_ALGO_SMIRNOV &&
            (sm_info.tensor_rank != 40 || sm_info.odd_slices_used != eff_s - 1)) {
            fprintf(stderr, "FAIL [smirnov] metadata: rank=%d odd=%d\n",
                    sm_info.tensor_rank, sm_info.odd_slices_used);
            free(A); free(B); free(C_ref); free(C_got);
            return -1;
        }
        if (algo == OZAKI_FASTMM_ALGO_WINO_SMIRNOV &&
            (sm_info.tensor_rank != 280 || sm_info.odd_slices_used != eff_s - 1)) {
            fprintf(stderr, "FAIL [wino_smirnov] metadata: rank=%d odd=%d\n",
                    sm_info.tensor_rank, sm_info.odd_slices_used);
            free(A); free(B); free(C_ref); free(C_got);
            return -1;
        }
        uint64_t est = ozaki_fastmm_estimate_extra_scratch_bytes_ctx(ctx, M, N, K, eff_s, 0, algo);
        if (sm_info.peak_scratch_bytes != est) {
            fprintf(stderr, "FAIL [%s] scratch estimate mismatch (%dx%dx%d s=%d): got=%llu est=%llu\n",
                    ozaki_fastmm_algo_name(algo), M, N, K, eff_s,
                    (unsigned long long)sm_info.peak_scratch_bytes,
                    (unsigned long long)est);
            free(A); free(B); free(C_ref); free(C_got);
            return -1;
        }
    }

    size_t diffs = 0;
    int cmp = compare_f64_exact(C_ref, C_got, M, N, ldc, &diffs);
    if (cmp != 0) {
        fprintf(stderr, "FAIL BIT-EXACT PARITY [%s] (%dx%dx%d ld=%d/%d/%d s=%d a=%g b=%g aligned=%d): %zu diffs\n",
                ozaki_fastmm_algo_name(algo), M, N, K, lda, ldb, ldc, s, alpha, beta, page_aligned, diffs);
        free(A); free(B); free(C_ref); free(C_got);
        return -1;
    }

    free(A); free(B); free(C_ref); free(C_got);
    return 0;
}

static int test_zgemm_case_algo(ozaki_metal_ctx_t *ctx,
                                int M, int N, int K,
                                int lda, int ldb, int ldc,
                                ozaki_complex64_t alpha, ozaki_complex64_t beta, int s,
                                ozaki_fastmm_algo_t algo) {
    size_t na = (size_t)M * (size_t)lda;
    size_t nb = (size_t)K * (size_t)ldb;
    size_t nc = (size_t)M * (size_t)ldc;
    ozaki_complex64_t *A = (ozaki_complex64_t *)malloc(na * sizeof(*A));
    ozaki_complex64_t *B = (ozaki_complex64_t *)malloc(nb * sizeof(*B));
    ozaki_complex64_t *C_ref = (ozaki_complex64_t *)malloc(nc * sizeof(*C_ref));
    ozaki_complex64_t *C_got = (ozaki_complex64_t *)malloc(nc * sizeof(*C_got));
    if (!A || !B || !C_ref || !C_got) {
        free(A); free(B); free(C_ref); free(C_got);
        return -1;
    }

    fill_z64_mat(A, M, K, lda);
    fill_z64_mat(B, K, N, ldb);
    fill_z64_mat(C_ref, M, N, ldc);
    memcpy(C_got, C_ref, nc * sizeof(*C_ref));

    ozaki_metal_zgemm_options_t zopts;
    ozaki_zgemm_options_init(&zopts);
    zopts.s = (s == 0) ? 18 : s;
    zopts.scale_mode = OZAKI_SCALE_FAST;
    zopts.backend = OZAKI_BACKEND_METAL;
    zopts.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
    zopts.imbalance_delta_bits = 0;

    ozaki_metal_zgemm_info_t zref_info;
    int rc_ref = ozaki_metal_zgemm_blas(
        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        M, N, K, alpha, A, lda, B, ldb, beta, C_ref, ldc, &zopts, &zref_info);

    ozaki_smirnov_info_t sm_info;
    int rc_got = (algo == OZAKI_FASTMM_ALGO_AUTO)
        ? ozaki_metal_zgemm_2m_smirnov(ctx, M, N, K, alpha, A, lda, B, ldb, beta, C_got, ldc, s, &sm_info)
        : ozaki_metal_zgemm_2m_fastmm(ctx, M, N, K, alpha, A, lda, B, ldb, beta, C_got, ldc, s, algo, &sm_info);

    if (rc_ref != 0 || rc_got != 0) {
        fprintf(stderr, "FAIL ZGEMM [%s] (%dx%dx%d s=%d): rc_ref=%d rc_got=%d\n",
                ozaki_fastmm_algo_name(algo), M, N, K, s, rc_ref, rc_got);
        free(A); free(B); free(C_ref); free(C_got);
        return -1;
    }

    int eff_s = (s == 0) ? 18 : s;
    if ((alpha.re != 0.0 || alpha.im != 0.0) && K > 0) {
        const int total_accounted = sm_info.odd_slices_used + sm_info.winograd_slices_used;
        if (total_accounted != 2 * eff_s || sm_info.standard_slices_used != 0) {
            fprintf(stderr, "FAIL ZGEMM [%s] metadata: odd=%d wino=%d std=%d\n",
                    ozaki_fastmm_algo_name(algo), sm_info.odd_slices_used,
                    sm_info.winograd_slices_used, sm_info.standard_slices_used);
            free(A); free(B); free(C_ref); free(C_got);
            return -1;
        }
        uint64_t est = ozaki_fastmm_estimate_extra_scratch_bytes_ctx(ctx, M, N, K, eff_s, 1, algo);
        if (sm_info.peak_scratch_bytes != est) {
            fprintf(stderr, "FAIL ZGEMM [%s] scratch mismatch: got=%llu est=%llu\n",
                    ozaki_fastmm_algo_name(algo),
                    (unsigned long long)sm_info.peak_scratch_bytes,
                    (unsigned long long)est);
            free(A); free(B); free(C_ref); free(C_got);
            return -1;
        }
    }

    size_t diffs = 0;
    int cmp = compare_z64_exact(C_ref, C_got, M, N, ldc, &diffs);
    if (cmp != 0) {
        fprintf(stderr, "FAIL ZGEMM BIT-EXACT PARITY [%s] (%dx%dx%d s=%d): %zu diffs\n",
                ozaki_fastmm_algo_name(algo), M, N, K, s, diffs);
        free(A); free(B); free(C_ref); free(C_got);
        return -1;
    }

    free(A); free(B); free(C_ref); free(C_got);
    return 0;
}

static int test_safety_contracts(ozaki_metal_ctx_t *ctx) {
    const int N = 37;
    double *A = (double *)malloc((size_t)N * N * sizeof(double));
    double *B = (double *)malloc((size_t)N * N * sizeof(double));
    double *C = (double *)malloc((size_t)N * N * sizeof(double));
    double *C_orig = (double *)malloc((size_t)N * N * sizeof(double));
    if (!A || !B || !C || !C_orig) {
        free(A); free(B); free(C); free(C_orig);
        return -1;
    }
    fill_f64_mat(A, N, N, N);
    fill_f64_mat(B, N, N, N);
    fill_f64_mat(C, N, N, N);
    memcpy(C_orig, C, (size_t)N * N * sizeof(double));

    const ozaki_fastmm_algo_t algos[3] = {
        OZAKI_FASTMM_ALGO_WINOGRAD,
        OZAKI_FASTMM_ALGO_SMIRNOV,
        OZAKI_FASTMM_ALGO_WINO_SMIRNOV,
    };

    for (int ai = 0; ai < 3; ++ai) {
        ozaki_fastmm_algo_t algo = algos[ai];
        memcpy(C, C_orig, (size_t)N * N * sizeof(double));

        if (ozaki_metal_dgemm_fastmm(ctx, N, N, N, NAN, A, N, B, N, 0.0, C, N, 16, algo, NULL) != -1 ||
            memcmp(C, C_orig, (size_t)N * N * sizeof(double)) != 0 ||
            ozaki_metal_dgemm_fastmm(ctx, N, N, N, 1.0, A, N, B, N, INFINITY, C, N, 16, algo, NULL) != -1 ||
            memcmp(C, C_orig, (size_t)N * N * sizeof(double)) != 0) {
            fprintf(stderr, "FAIL [%s]: NaN/Inf alpha/beta did not preserve C\n", ozaki_fastmm_algo_name(algo));
            free(A); free(B); free(C); free(C_orig); return -1;
        }

        double saved_a = A[17];
        A[17] = NAN;
        if (ozaki_metal_dgemm_fastmm(ctx, N, N, N, 1.0, A, N, B, N, 0.0, C, N, 16, algo, NULL) != -1 ||
            memcmp(C, C_orig, (size_t)N * N * sizeof(double)) != 0) {
            fprintf(stderr, "FAIL [%s]: NaN A did not preserve C\n", ozaki_fastmm_algo_name(algo));
            free(A); free(B); free(C); free(C_orig); return -1;
        }
        A[17] = saved_a;

        double saved_b = B[19];
        B[19] = -INFINITY;
        if (ozaki_metal_dgemm_fastmm(ctx, N, N, N, 1.0, A, N, B, N, 0.0, C, N, 16, algo, NULL) != -1 ||
            memcmp(C, C_orig, (size_t)N * N * sizeof(double)) != 0) {
            fprintf(stderr, "FAIL [%s]: -Inf B did not preserve C\n", ozaki_fastmm_algo_name(algo));
            free(A); free(B); free(C); free(C_orig); return -1;
        }
        B[19] = saved_b;

        C[23] = NAN;
        double *C_nan_snap = (double *)malloc((size_t)N * N * sizeof(double));
        memcpy(C_nan_snap, C, (size_t)N * N * sizeof(double));
        if (ozaki_metal_dgemm_fastmm(ctx, N, N, N, 1.0, A, N, B, N, 1.0, C, N, 16, algo, NULL) != -1 ||
            memcmp(C, C_nan_snap, (size_t)N * N * sizeof(double)) != 0) {
            fprintf(stderr, "FAIL [%s]: NaN C with beta=1 did not preserve C\n", ozaki_fastmm_algo_name(algo));
            free(C_nan_snap); free(A); free(B); free(C); free(C_orig); return -1;
        }
        free(C_nan_snap);

        /* beta == 0 MUST NEVER read C */
        double *C_ref = (double *)malloc((size_t)N * N * sizeof(double));
        memcpy(C_ref, C, (size_t)N * N * sizeof(double));
        ozaki_metal_gemm_options_t opts;
        ozaki_metal_gemm_options_init(&opts);
        opts.s = 16;
        opts.backend = OZAKI_BACKEND_METAL;
        if (ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   N, N, N, 1.0, A, N, B, N, 0.0, C_ref, N, &opts, NULL) != 0 ||
            ozaki_metal_dgemm_fastmm(ctx, N, N, N, 1.0, A, N, B, N, 0.0, C, N, 16, algo, NULL) != 0 ||
            compare_f64_exact(C_ref, C, N, N, N, NULL) != 0) {
            fprintf(stderr, "FAIL [%s]: beta=0 with NaN in initial C failed\n", ozaki_fastmm_algo_name(algo));
            free(C_ref); free(A); free(B); free(C); free(C_orig); return -1;
        }
        free(C_ref);

        /* Overlap rejection & degenerate M/N/K==0 */
        ozaki_smirnov_info_t info;
        if (ozaki_metal_dgemm_fastmm(ctx, N, N, N, 1.0, A, N, B, N, 0.0, A, N, 16, algo, NULL) != -1 ||
            ozaki_metal_dgemm_fastmm(ctx, 0, N, N, 1.0, NULL, 1, NULL, 1, 0.0, NULL, 1, 16, algo, &info) != 0 ||
            ozaki_metal_dgemm_fastmm(ctx, N, 0, N, 1.0, NULL, 1, NULL, 1, 0.0, NULL, 1, 16, algo, &info) != 0 ||
            ozaki_metal_dgemm_fastmm(ctx, N, N, 0, 1.0, NULL, 1, NULL, 1, 0.0, C, N, 16, algo, &info) != 0) {
            fprintf(stderr, "FAIL [%s]: overlap or degenerate check failed\n", ozaki_fastmm_algo_name(algo));
            free(A); free(B); free(C); free(C_orig); return -1;
        }
    }
    free(A); free(B); free(C); free(C_orig);

    /* ZGEMM 2M pre-write non-finite, beta=0 NaN-C, overlap & degenerate checks across all 3 algos */
    ozaki_complex64_t *ZA = (ozaki_complex64_t *)malloc((size_t)N * N * sizeof(*ZA));
    ozaki_complex64_t *ZB = (ozaki_complex64_t *)malloc((size_t)N * N * sizeof(*ZB));
    ozaki_complex64_t *ZC = (ozaki_complex64_t *)malloc((size_t)N * N * sizeof(*ZC));
    ozaki_complex64_t *ZC_orig = (ozaki_complex64_t *)malloc((size_t)N * N * sizeof(*ZC_orig));
    if (!ZA || !ZB || !ZC || !ZC_orig) {
        free(ZA); free(ZB); free(ZC); free(ZC_orig); return -1;
    }
    fill_z64_mat(ZA, N, N, N);
    fill_z64_mat(ZB, N, N, N);
    fill_z64_mat(ZC, N, N, N);
    memcpy(ZC_orig, ZC, (size_t)N * N * sizeof(*ZC));
    const ozaki_complex64_t z1 = {1.0, 0.0}, z0 = {0.0, 0.0}, znan = {NAN, 0.0};

    for (int ai = 0; ai < 3; ++ai) {
        ozaki_fastmm_algo_t algo = algos[ai];
        memcpy(ZC, ZC_orig, (size_t)N * N * sizeof(*ZC));
        if (ozaki_metal_zgemm_2m_fastmm(ctx, N, N, N, znan, ZA, N, ZB, N, z0, ZC, N, 18, algo, NULL) != -1 ||
            memcmp(ZC, ZC_orig, (size_t)N * N * sizeof(*ZC)) != 0) {
            fprintf(stderr, "FAIL ZGEMM [%s]: NaN alpha did not preserve C\n", ozaki_fastmm_algo_name(algo));
            free(ZA); free(ZB); free(ZC); free(ZC_orig); return -1;
        }
        ZA[5].im = INFINITY;
        if (ozaki_metal_zgemm_2m_fastmm(ctx, N, N, N, z1, ZA, N, ZB, N, z0, ZC, N, 18, algo, NULL) != -1 ||
            memcmp(ZC, ZC_orig, (size_t)N * N * sizeof(*ZC)) != 0) {
            fprintf(stderr, "FAIL ZGEMM [%s]: Inf A did not preserve C\n", ozaki_fastmm_algo_name(algo));
            free(ZA); free(ZB); free(ZC); free(ZC_orig); return -1;
        }
        ZA[5].im = 0.25;
        ZC[7].re = NAN;
        ozaki_complex64_t *ZC_nan = (ozaki_complex64_t *)malloc((size_t)N * N * sizeof(*ZC_nan));
        memcpy(ZC_nan, ZC, (size_t)N * N * sizeof(*ZC_nan));
        if (ozaki_metal_zgemm_2m_fastmm(ctx, N, N, N, z1, ZA, N, ZB, N, z1, ZC, N, 18, algo, NULL) != -1 ||
            memcmp(ZC, ZC_nan, (size_t)N * N * sizeof(*ZC_nan)) != 0) {
            fprintf(stderr, "FAIL ZGEMM [%s]: NaN C with beta=1 did not preserve C\n", ozaki_fastmm_algo_name(algo));
            free(ZC_nan); free(ZA); free(ZB); free(ZC); free(ZC_orig); return -1;
        }
        free(ZC_nan);
        ozaki_smirnov_info_t info;
        if (ozaki_metal_zgemm_2m_fastmm(ctx, N, N, N, z1, ZA, N, ZB, N, z0, ZC, N, 18, algo, NULL) != 0 ||
            ozaki_metal_zgemm_2m_fastmm(ctx, N, N, N, z1, ZA, N, ZB, N, z0, ZA, N, 18, algo, NULL) != -1 ||
            ozaki_metal_zgemm_2m_fastmm(ctx, 0, N, N, z1, NULL, 1, NULL, 1, z0, NULL, 1, 18, algo, &info) != 0 ||
            ozaki_metal_zgemm_2m_fastmm(ctx, N, N, 0, z1, NULL, 1, NULL, 1, z0, ZC, N, 18, algo, &info) != 0) {
            fprintf(stderr, "FAIL ZGEMM [%s]: beta=0 NaN-C / overlap / degenerate failed\n", ozaki_fastmm_algo_name(algo));
            free(ZA); free(ZB); free(ZC); free(ZC_orig); return -1;
        }
    }
    free(ZA); free(ZB); free(ZC); free(ZC_orig);
    return 0;
}

static int test_memory_budget(ozaki_metal_ctx_t *ctx) {
    const uint64_t lim300 = 300ULL * 1024ULL * 1024ULL;
    const uint64_t lim512 = 512ULL * 1024ULL * 1024ULL;

    /* 1. Verify low-memory streaming modes still satisfy strict < 300 MB / <= 512 MB budgets */
    setenv("OZAKI_SMIRNOV_GROUP_SIZE", "8", 1);
    setenv("OZAKI_SMIRNOV_ALL40", "0", 1);
    setenv("OZAKI_SW_ALL280", "0", 1);
    const uint64_t m5_sm_8k_lm  = ozaki_smirnov_estimate_extra_scratch_bytes(8192, 8192, 8192, 16, 64, 64, 0);
    const uint64_t m5_sm_12k_lm = ozaki_smirnov_estimate_extra_scratch_bytes(12288, 12288, 12288, 16, 64, 64, 0);
    const uint64_t m5_sm_z8k_lm = ozaki_smirnov_estimate_extra_scratch_bytes(8192, 8192, 8192, 18, 64, 64, 1);
    const uint64_t ws_8k_lm     = ozaki_fastmm_estimate_extra_scratch_bytes_ctx(ctx, 8192, 8192, 8192, 16, 0, OZAKI_FASTMM_ALGO_WINO_SMIRNOV);
    const uint64_t ws_12k_lm    = ozaki_fastmm_estimate_extra_scratch_bytes_ctx(ctx, 12288, 12288, 12288, 16, 0, OZAKI_FASTMM_ALGO_WINO_SMIRNOV);
    unsetenv("OZAKI_SMIRNOV_GROUP_SIZE");
    unsetenv("OZAKI_SMIRNOV_ALL40");
    unsetenv("OZAKI_SW_ALL280");

    /* 2. Query default fused / B=40 / all280 footprints */
    const uint64_t m5_sm_12k_def = ozaki_smirnov_estimate_extra_scratch_bytes(12288, 12288, 12288, 16, 64, 64, 0);
    const uint64_t wino_8k   = ozaki_fastmm_estimate_extra_scratch_bytes_ctx(ctx, 8192, 8192, 8192, 16, 0, OZAKI_FASTMM_ALGO_WINOGRAD);
    const uint64_t wino_z8k  = ozaki_fastmm_estimate_extra_scratch_bytes_ctx(ctx, 8192, 8192, 8192, 18, 1, OZAKI_FASTMM_ALGO_WINOGRAD);
    const uint64_t ws_12k    = ozaki_fastmm_estimate_extra_scratch_bytes_ctx(ctx, 12288, 12288, 12288, 16, 0, OZAKI_FASTMM_ALGO_WINO_SMIRNOV);
    const uint64_t ws_16k    = ozaki_fastmm_estimate_extra_scratch_bytes_ctx(ctx, 16384, 16384, 16384, 16, 0, OZAKI_FASTMM_ALGO_WINO_SMIRNOV);

    printf("[MEM] FastMM scratch budgets:\n");
    printf("  Smirnov low-mem B=8   8192^3  s=16 (M5 64x64): %.2f MB (gate < 300 MB)\n", (double)m5_sm_8k_lm / (1024.0 * 1024.0));
    printf("  Smirnov low-mem B=8  12288^3  s=16 (M5 64x64): %.2f MB (gate < 300 MB)\n", (double)m5_sm_12k_lm / (1024.0 * 1024.0));
    printf("  Smirnov low-mem B=8   8192^3 Z2M18 (M5 64x64): %.2f MB (gate < 300 MB)\n", (double)m5_sm_z8k_lm / (1024.0 * 1024.0));
    printf("  Smirnov default B=8+all40 12288^3 s=16 (M5 64x64): %.2f MB\n", (double)m5_sm_12k_def / (1024.0 * 1024.0));
    printf("  Winograd fused Q7->CRT 8192^3  s=16 (ctx, 0 C_rem): %.2f MB\n", (double)wino_8k / (1024.0 * 1024.0));
    printf("  Winograd fused Q7->CRT 8192^3 Z2M18 (ctx, 0 C_rem): %.2f MB\n", (double)wino_z8k / (1024.0 * 1024.0));
    printf("  2-Level low-mem       8192^3  s=16 (ctx):      %.2f MB (gate <= 512 MB)\n", (double)ws_8k_lm / (1024.0 * 1024.0));
    printf("  2-Level low-mem      12288^3  s=16 (ctx):      %.2f MB (gate <= 512 MB)\n", (double)ws_12k_lm / (1024.0 * 1024.0));
    printf("  2-Level default      12288^3  s=16 (ctx):      %.2f MB\n", (double)ws_12k / (1024.0 * 1024.0));
    printf("  2-Level default      16384^3  s=16 (ctx):      %.2f MB\n", (double)ws_16k / (1024.0 * 1024.0));

    if (m5_sm_8k_lm >= lim300 || m5_sm_12k_lm >= lim300 || m5_sm_z8k_lm >= lim300) {
        fprintf(stderr, "FAIL: Smirnov low-mem streaming scratch exceeds 300 MB budget!\n");
        return -1;
    }
    if (ws_8k_lm > lim512 || ws_12k_lm > lim512) {
        fprintf(stderr, "FAIL: 2-level low-mem streaming scratch exceeds 512 MB budget!\n");
        return -1;
    }
    return 0;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static void run_bench_dgemm_all(ozaki_metal_ctx_t *ctx, int N, int s, int iters, int only_algo) {
    const size_t ps = 16384;
    const size_t bytes = (((size_t)N * (size_t)N * sizeof(double) + ps - 1) / ps) * ps;
    double *A = NULL, *B = NULL, *C_std = NULL, *C_fast = NULL;
    if (posix_memalign((void **)&A, ps, bytes) != 0 ||
        posix_memalign((void **)&B, ps, bytes) != 0 ||
        posix_memalign((void **)&C_std, ps, bytes) != 0 ||
        posix_memalign((void **)&C_fast, ps, bytes) != 0) {
        fprintf(stderr, "BENCH OOM at N=%d\n", N);
        free(A); free(B); free(C_std); free(C_fast);
        return;
    }
    fill_f64_mat(A, N, N, N);
    fill_f64_mat(B, N, N, N);
    memset(C_std, 0, bytes);
    memset(C_fast, 0, bytes);

    ozaki_metal_gemm_options_t opts;
    ozaki_metal_gemm_options_init(&opts);
    opts.s = s;
    opts.scale_mode = OZAKI_SCALE_FAST;
    opts.crt_mode = OZAKI_CRT_LIMB16;
    opts.backend = OZAKI_BACKEND_METAL;

    ozaki_metal_gemm_info_t std_info;
    int rc_std = ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                        N, N, N, 1.0, A, N, B, N, 0.0, C_std, N, &opts, &std_info);
    if (rc_std != 0) {
        fprintf(stderr, "BENCH STD FAIL N=%d s=%d: rc=%d\n", N, s, rc_std);
        free(A); free(B); free(C_std); free(C_fast);
        return;
    }

    if (iters > 16) iters = 16;
    double std_times[16];
    for (int it = 0; it < iters; ++it) {
        double t0 = wall_ms();
        rc_std = ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                        N, N, N, 1.0, A, N, B, N, 0.0, C_std, N, &opts, &std_info);
        std_times[it] = wall_ms() - t0;
        if (rc_std != 0) {
            fprintf(stderr, "BENCH STD FAIL N=%d s=%d run=%d: rc=%d\n", N, s, it, rc_std);
            free(A); free(B); free(C_std); free(C_fast);
            return;
        }
    }
    qsort(std_times, (size_t)iters, sizeof(double), cmp_double);
    const double med_std = std_times[iters / 2];
    const double best_std = std_times[0];
    const double flops = 2.0 * (double)N * (double)N * (double)N;

    printf("\n[BENCH DGEMM N=%d s=%d]\n", N, s);
    printf("  Standard O(N^3) Metal : med %7.2f ms (best %7.2f ms) | %6.3f TF\n",
           med_std, best_std, flops / (med_std * 1e9));
    printf("    Standard panels: %d rows, %d panels\n",
           std_info.profile.panel_rows, std_info.profile.panel_count);
    /* Release standard Metal workspace before FastMM to avoid 2x peak RAM at 12K/16K */
    ozaki_metal_trim_workspace(ctx);

    const ozaki_fastmm_algo_t list[4] = {
        OZAKI_FASTMM_ALGO_WINOGRAD,
        OZAKI_FASTMM_ALGO_SMIRNOV,
        OZAKI_FASTMM_ALGO_WINO_SMIRNOV,
        OZAKI_FASTMM_ALGO_AUTO
    };
    const int n_list = (only_algo >= 0) ? 1 : 4;
    for (int ai = 0; ai < n_list; ++ai) {
        ozaki_fastmm_algo_t algo = (only_algo >= 0) ? (ozaki_fastmm_algo_t)only_algo : list[ai];
        if (only_algo < 0 && N >= 16384 && algo == OZAKI_FASTMM_ALGO_WINOGRAD) continue;
        ozaki_smirnov_info_t warm_info;
        int rc = ozaki_metal_dgemm_fastmm(ctx, N, N, N, 1.0, A, N, B, N, 0.0, C_fast, N, s, algo, &warm_info);
        size_t diffs = 0;
        if (rc != 0 || compare_f64_exact(C_std, C_fast, N, N, N, &diffs) != 0) {
            fprintf(stderr, "  [FAIL] %s parity N=%d s=%d: rc=%d diffs=%zu\n",
                    ozaki_fastmm_algo_name(algo), N, s, rc, diffs);
            ozaki_smirnov_trim_workspace(ctx);
            continue;
        }
        double times[16];
        ozaki_smirnov_info_t infos[16];
        unsigned cb_counts[16];
        double longest_cb_ms[16];
        for (int it = 0; it < iters; ++it) {
            double t0 = wall_ms();
            ozaki_metal_dgemm_fastmm(ctx, N, N, N, 1.0, A, N, B, N, 0.0, C_fast, N, s, algo, &infos[it]);
            times[it] = wall_ms() - t0;
            cb_counts[it] = ozaki_smirnov_command_buffers_for_test();
            longest_cb_ms[it] = ozaki_smirnov_longest_command_buffer_ms_for_test();
        }
        double sorted[16];
        memcpy(sorted, times, (size_t)iters * sizeof(double));
        qsort(sorted, (size_t)iters, sizeof(double), cmp_double);
        const double med = sorted[iters / 2];
        const double best = sorted[0];
        int mid_idx = 0;
        for (int it = 0; it < iters; ++it) {
            if (times[it] == med) { mid_idx = it; break; }
        }
        ozaki_smirnov_info_t mi = infos[mid_idx];
        printf("  %-13s (r=%3d) : med %7.2f ms (best %7.2f ms) | %6.3f TF (%.3fx) | "
               "enc=%.1f uv=%.1f gemm=%.1f acc=%.1f crt=%.1f | scr=%.1f ws=%.1f MB | 0 diffs\n",
               ozaki_fastmm_algo_name(algo), mi.tensor_rank,
               med, best, flops / (med * 1e9), med_std / med,
               mi.encode_ms, mi.uv_ms, mi.gemm_ms, mi.accum_ms, mi.crt_ms,
               (double)mi.peak_scratch_bytes / (1024.0 * 1024.0),
               (double)mi.total_workspace_bytes / (1024.0 * 1024.0));
        printf("    FastMM compute command buffers: %u, longest GPU time %.3f ms (median run)\n",
               cb_counts[mid_idx], longest_cb_ms[mid_idx]);
        ozaki_smirnov_trim_workspace(ctx);
    }

    uint64_t fingerprint = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < (size_t)N * (size_t)N; ++i) {
        uint64_t bits;
        memcpy(&bits, C_std + i, sizeof(bits));
        fingerprint = (fingerprint ^ bits) * UINT64_C(1099511628211);
    }
    printf("    Standard output fingerprint: %016" PRIx64 "\n", fingerprint);
    ozaki_metal_trim_workspace(ctx);
    free(A); free(B); free(C_std); free(C_fast);
}

static void run_bench_zgemm_all(ozaki_metal_ctx_t *ctx, int N, int s, int iters, int only_algo) {
    const size_t ps = 16384;
    const size_t bytes = (((size_t)N * (size_t)N * sizeof(ozaki_complex64_t) + ps - 1) / ps) * ps;
    ozaki_complex64_t *A = NULL, *B = NULL, *C_std = NULL, *C_fast = NULL;
    if (posix_memalign((void **)&A, ps, bytes) != 0 ||
        posix_memalign((void **)&B, ps, bytes) != 0 ||
        posix_memalign((void **)&C_std, ps, bytes) != 0 ||
        posix_memalign((void **)&C_fast, ps, bytes) != 0) {
        fprintf(stderr, "BENCH ZGEMM OOM at N=%d\n", N);
        free(A); free(B); free(C_std); free(C_fast);
        return;
    }
    fill_z64_mat(A, N, N, N);
    fill_z64_mat(B, N, N, N);
    memset(C_std, 0, bytes);
    memset(C_fast, 0, bytes);

    ozaki_metal_zgemm_options_t zopts;
    ozaki_zgemm_options_init(&zopts);
    zopts.s = s;
    zopts.scale_mode = OZAKI_SCALE_FAST;
    zopts.backend = OZAKI_BACKEND_METAL;
    zopts.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
    zopts.imbalance_delta_bits = 0;

    const ozaki_complex64_t z_one = {1.0, 0.0};
    const ozaki_complex64_t z_zero = {0.0, 0.0};
    ozaki_metal_zgemm_info_t zref_info;
    int rc_std = ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                        N, N, N, z_one, A, N, B, N, z_zero, C_std, N, &zopts, &zref_info);
    if (rc_std != 0) {
        fprintf(stderr, "BENCH ZGEMM STD FAIL N=%d s=%d: rc=%d\n", N, s, rc_std);
        free(A); free(B); free(C_std); free(C_fast);
        return;
    }

    if (iters > 16) iters = 16;
    double std_times[16];
    for (int it = 0; it < iters; ++it) {
        double t0 = wall_ms();
        ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                               N, N, N, z_one, A, N, B, N, z_zero, C_std, N, &zopts, &zref_info);
        std_times[it] = wall_ms() - t0;
    }
    qsort(std_times, (size_t)iters, sizeof(double), cmp_double);
    const double med_std = std_times[iters / 2];
    const double best_std = std_times[0];
    const double flops = 8.0 * (double)N * (double)N * (double)N;

    printf("\n[BENCH ZGEMM 2M N=%d s=%d (2s=%d ALL odd)]\n", N, s, 2 * s);
    printf("  Standard O(N^3) 2M    : med %7.2f ms (best %7.2f ms) | %6.3f TF\n",
           med_std, best_std, flops / (med_std * 1e9));
    ozaki_metal_trim_workspace(ctx);

    const ozaki_fastmm_algo_t list[4] = {
        OZAKI_FASTMM_ALGO_WINOGRAD,
        OZAKI_FASTMM_ALGO_SMIRNOV,
        OZAKI_FASTMM_ALGO_WINO_SMIRNOV,
        OZAKI_FASTMM_ALGO_AUTO
    };
    const int n_list = (only_algo >= 0) ? 1 : 4;
    for (int ai = 0; ai < n_list; ++ai) {
        ozaki_fastmm_algo_t algo = (only_algo >= 0) ? (ozaki_fastmm_algo_t)only_algo : list[ai];
        ozaki_smirnov_info_t warm_info;
        int rc = ozaki_metal_zgemm_2m_fastmm(ctx, N, N, N, z_one, A, N, B, N, z_zero, C_fast, N, s, algo, &warm_info);
        size_t diffs = 0;
        if (rc != 0 || compare_z64_exact(C_std, C_fast, N, N, N, &diffs) != 0) {
            fprintf(stderr, "  [FAIL] Z2M %s parity N=%d s=%d: rc=%d diffs=%zu\n",
                    ozaki_fastmm_algo_name(algo), N, s, rc, diffs);
            ozaki_smirnov_trim_workspace(ctx);
            continue;
        }
        double times[16];
        ozaki_smirnov_info_t infos[16];
        unsigned cb_counts[16];
        double longest_cb_ms[16];
        for (int it = 0; it < iters; ++it) {
            double t0 = wall_ms();
            ozaki_metal_zgemm_2m_fastmm(ctx, N, N, N, z_one, A, N, B, N, z_zero, C_fast, N, s, algo, &infos[it]);
            times[it] = wall_ms() - t0;
            cb_counts[it] = ozaki_smirnov_command_buffers_for_test();
            longest_cb_ms[it] = ozaki_smirnov_longest_command_buffer_ms_for_test();
        }
        double sorted[16];
        memcpy(sorted, times, (size_t)iters * sizeof(double));
        qsort(sorted, (size_t)iters, sizeof(double), cmp_double);
        const double med = sorted[iters / 2];
        const double best = sorted[0];
        int mid_idx = 0;
        for (int it = 0; it < iters; ++it) {
            if (times[it] == med) { mid_idx = it; break; }
        }
        ozaki_smirnov_info_t mi = infos[mid_idx];
        printf("  %-13s (r=%3d) : med %7.2f ms (best %7.2f ms) | %6.3f TF (%.3fx) | "
               "enc=%.1f uv=%.1f gemm=%.1f acc=%.1f crt=%.1f | scr=%.1f ws=%.1f MB | 0 diffs\n",
               ozaki_fastmm_algo_name(algo), mi.tensor_rank,
               med, best, flops / (med * 1e9), med_std / med,
               mi.encode_ms, mi.uv_ms, mi.gemm_ms, mi.accum_ms, mi.crt_ms,
               (double)mi.peak_scratch_bytes / (1024.0 * 1024.0),
               (double)mi.total_workspace_bytes / (1024.0 * 1024.0));
        printf("    FastMM compute command buffers: %u, longest GPU time %.3f ms (median run)\n",
               cb_counts[mid_idx], longest_cb_ms[mid_idx]);
        ozaki_smirnov_trim_workspace(ctx);
    }

    ozaki_metal_trim_workspace(ctx);
    free(A); free(B); free(C_std); free(C_fast);
}

static int test_fastmm_resource_profile_slices(void) {
    char err[256] = {0};
    ozaki_metal_ctx_t *ctx = ozaki_metal_create_with_resource_profile(
        OZAKI_METAL_TILE_AUTO, "balanced", err, sizeof(err));
    if (!ctx) {
        fprintf(stderr, "create balanced FastMM context: %s\n", err);
        return 1;
    }
    const char *existing = getenv("OZAKI_METAL_PANEL_TILED");
    char *saved = existing ? strdup(existing) : NULL;
    if (existing && !saved) {
        ozaki_metal_destroy(ctx);
        return 1;
    }
    enum { N = 48, LD = N + 2 };
    double a[N * LD], b[N * LD], initial[N * LD], full[N * LD], split[N * LD];
    ozaki_complex64_t za[N * LD], zb[N * LD], zinitial[N * LD], zfull[N * LD], zsplit[N * LD];
    for (int i = 0; i < N * LD; ++i) {
        a[i] = rand_uniform();
        b[i] = rand_uniform();
        initial[i] = rand_uniform();
        za[i] = (ozaki_complex64_t){a[i], rand_uniform()};
        zb[i] = (ozaki_complex64_t){b[i], rand_uniform()};
        zinitial[i] = (ozaki_complex64_t){initial[i], rand_uniform()};
    }
    const ozaki_complex64_t za_scale = {-0.5, 0.125}, zb_scale = {-0.25, 0.0625};
    const ozaki_fastmm_algo_t algorithms[] = {
        OZAKI_FASTMM_ALGO_WINOGRAD, OZAKI_FASTMM_ALGO_SMIRNOV, OZAKI_FASTMM_ALGO_WINO_SMIRNOV
    };
    int failed = 0;
    for (size_t k = 0; k < sizeof(algorithms) / sizeof(algorithms[0]); ++k) {
        memcpy(full, initial, sizeof(full));
        memcpy(split, initial, sizeof(split));
        memcpy(zfull, zinitial, sizeof(zfull));
        memcpy(zsplit, zinitial, sizeof(zsplit));
        if (setenv("OZAKI_METAL_PANEL_TILED", "0", 1) != 0 ||
            ozaki_metal_dgemm_fastmm(ctx, N, N, N, -0.5, a, LD, b, LD, -0.25, full, LD, 16, algorithms[k], NULL) != 0 ||
            ozaki_smirnov_command_buffers_for_test() != 1 ||
            ozaki_metal_zgemm_2m_fastmm(ctx, N, N, N, za_scale, za, LD, zb, LD, zb_scale,
                                     zfull, LD, 18, algorithms[k], NULL) != 0 ||
            ozaki_smirnov_command_buffers_for_test() != 1 ||
            setenv("OZAKI_METAL_PANEL_TILED", "1", 1) != 0 ||
            ozaki_metal_dgemm_fastmm(ctx, N, N, N, -0.5, a, LD, b, LD, -0.25, split, LD, 16, algorithms[k], NULL) != 0 ||
            ozaki_smirnov_command_buffers_for_test() <= 1 ||
            ozaki_metal_zgemm_2m_fastmm(ctx, N, N, N, za_scale, za, LD, zb, LD, zb_scale,
                                     zsplit, LD, 18, algorithms[k], NULL) != 0 ||
            ozaki_smirnov_command_buffers_for_test() <= 1 ||
            memcmp(full, split, sizeof(full)) != 0 ||
            memcmp(zfull, zsplit, sizeof(zfull)) != 0) {
            fprintf(stderr, "FastMM split/full comparison failed for algorithm %d\n", (int)algorithms[k]);
            failed = 1;
            break;
        }
    }
    if (saved) setenv("OZAKI_METAL_PANEL_TILED", saved, 1);
    else unsetenv("OZAKI_METAL_PANEL_TILED");
    free(saved);
    ozaki_metal_destroy(ctx);
    if (!failed) printf("[PASS] FastMM resource profile split/full real and complex 0 bit diffs\n");
    return failed;
}

static int test_fastmm_routing_policy(void) {
    const uint64_t m5_rec_ws = (uint64_t)(51.8 * 1024.0 * 1024.0 * 1024.0);
    const uint64_t m5_max_buf = 32ULL << 30;
    const uint64_t low_rec_ws = 24ULL << 30;
    const uint64_t low_max_buf = 16ULL << 30;
    const uint64_t m2_rec_ws = 16ULL << 30;
    const uint64_t m2_max_buf = 12ULL << 30;

    int algo_auto = -1, mode_auto = -1;
    int algo_wino = -1, mode_wino = -1;
    uint64_t bytes_auto = 0, bytes_wino = 0;

    /* 1. Apple10 mid-range [4096, 10240): AUTO & explicit WINOGRAD match with Mode 1 (real & Z2M). */
    const int mid_dims[] = {4096, 6144, 8192};
    for (size_t i = 0; i < sizeof(mid_dims) / sizeof(mid_dims[0]); ++i) {
        const int n = mid_dims[i];
        for (int is_z = 0; is_z <= 1; ++is_z) {
            const int s = is_z ? 18 : 16;
            if (ozaki_fastmm_plan_for_test(OZAKI_FASTMM_ALGO_AUTO, n, n, n, s,
                                           1, is_z, 65536, m5_rec_ws, m5_max_buf,
                                           &algo_auto, &mode_auto, &bytes_auto) != 0 ||
                ozaki_fastmm_plan_for_test(OZAKI_FASTMM_ALGO_WINOGRAD, n, n, n, s,
                                           1, is_z, 65536, m5_rec_ws, m5_max_buf,
                                           &algo_wino, &mode_wino, &bytes_wino) != 0 ||
                algo_auto != OZAKI_FASTMM_ALGO_WINOGRAD || mode_auto != 1 ||
                algo_wino != OZAKI_FASTMM_ALGO_WINOGRAD || mode_wino != 1 ||
                bytes_auto != bytes_wino) {
                fprintf(stderr, "FAIL routing policy mid-range n=%d is_z=%d\n", n, is_z);
                return -1;
            }
        }
    }

    /* 2. Apple10 [10240, 14336): AUTO selects SMIRNOV; explicit WINOGRAD still gets Mode 1. */
    const int smir_dims[] = {10240, 12288, 14080};
    for (size_t i = 0; i < sizeof(smir_dims) / sizeof(smir_dims[0]); ++i) {
        const int n = smir_dims[i];
        for (int is_z = 0; is_z <= 1; ++is_z) {
            const int s = is_z ? 18 : 16;
            if (ozaki_fastmm_plan_for_test(OZAKI_FASTMM_ALGO_AUTO, n, n, n, s,
                                           1, is_z, 65536, m5_rec_ws, m5_max_buf,
                                           &algo_auto, &mode_auto, &bytes_auto) != 0 ||
                algo_auto != OZAKI_FASTMM_ALGO_SMIRNOV) {
                fprintf(stderr, "FAIL routing policy Smirnov band n=%d is_z=%d got=%d\n",
                        n, is_z, algo_auto);
                return -1;
            }
        }
        if (ozaki_fastmm_plan_for_test(OZAKI_FASTMM_ALGO_WINOGRAD, n, n, n, 16,
                                       1, 0, 65536, m5_rec_ws, m5_max_buf,
                                       &algo_wino, &mode_wino, &bytes_wino) != 0 ||
            algo_wino != OZAKI_FASTMM_ALGO_WINOGRAD || mode_wino != 1) {
            fprintf(stderr, "FAIL routing policy explicit WINOGRAD Mode 1 at n=%d (mode=%d)\n",
                    n, mode_wino);
            return -1;
        }
    }

    /* 3. Apple10 >= 14336 real (all s=14, 16) on high-RAM device: AUTO == explicit WINOGRAD Mode 1;
     *    complex Z2M stays on SMIRNOV. */
    const int large_dims[] = {14336, 15360, 16384, 18432};
    const int large_s[] = {14, 16};
    for (size_t i = 0; i < sizeof(large_dims) / sizeof(large_dims[0]); ++i) {
        const int n = large_dims[i];
        for (size_t si = 0; si < sizeof(large_s) / sizeof(large_s[0]); ++si) {
            const int s = large_s[si];
            if (ozaki_fastmm_plan_for_test(OZAKI_FASTMM_ALGO_AUTO, n, n, n, s,
                                           1, 0, 65536, m5_rec_ws, m5_max_buf,
                                           &algo_auto, &mode_auto, &bytes_auto) != 0 ||
                ozaki_fastmm_plan_for_test(OZAKI_FASTMM_ALGO_WINOGRAD, n, n, n, s,
                                           1, 0, 65536, m5_rec_ws, m5_max_buf,
                                           &algo_wino, &mode_wino, &bytes_wino) != 0 ||
                algo_auto != OZAKI_FASTMM_ALGO_WINOGRAD || mode_auto != 1 ||
                algo_wino != OZAKI_FASTMM_ALGO_WINOGRAD || mode_wino != 1 ||
                bytes_auto != bytes_wino) {
                fprintf(stderr, "FAIL routing policy large real n=%d s=%d: auto=(%d,%d,%llu) wino=(%d,%d,%llu)\n",
                        n, s, algo_auto, mode_auto, (unsigned long long)bytes_auto,
                        algo_wino, mode_wino, (unsigned long long)bytes_wino);
                return -1;
            }
        }
        if (ozaki_fastmm_plan_for_test(OZAKI_FASTMM_ALGO_AUTO, n, n, n, 18,
                                       1, 1, 65536, m5_rec_ws, m5_max_buf,
                                       &algo_auto, &mode_auto, &bytes_auto) != 0 ||
            algo_auto != OZAKI_FASTMM_ALGO_SMIRNOV) {
            fprintf(stderr, "FAIL routing policy large Z2M n=%d got=%d\n", n, algo_auto);
            return -1;
        }
    }

    /* 4. Memory-constrained Apple10 (24 GiB WS): 16K real AUTO->SMIRNOV, WINOGRAD->Mode 0;
     *    12K explicit WINOGRAD still fits Mode 1 (756 MiB <= 1024 MiB). */
    if (ozaki_fastmm_plan_for_test(OZAKI_FASTMM_ALGO_AUTO, 16384, 16384, 16384, 16,
                                   1, 0, 65536, low_rec_ws, low_max_buf,
                                   &algo_auto, &mode_auto, &bytes_auto) != 0 ||
        algo_auto != OZAKI_FASTMM_ALGO_SMIRNOV ||
        ozaki_fastmm_plan_for_test(OZAKI_FASTMM_ALGO_WINOGRAD, 16384, 16384, 16384, 16,
                                   1, 0, 65536, low_rec_ws, low_max_buf,
                                   &algo_wino, &mode_wino, &bytes_wino) != 0 ||
        mode_wino != 0 ||
        ozaki_fastmm_plan_for_test(OZAKI_FASTMM_ALGO_WINOGRAD, 12288, 12288, 12288, 16,
                                   1, 0, 65536, low_rec_ws, low_max_buf,
                                   &algo_wino, &mode_wino, &bytes_wino) != 0 ||
        mode_wino != 1) {
        fprintf(stderr, "FAIL routing policy memory-constrained Apple10\n");
        return -1;
    }

    /* 5. Apple8/M2 (safe_k_block=1024): <= 400 MiB (8K) uses Mode 1; > 400 MiB (12K) uses Mode 0. */
    if (ozaki_fastmm_plan_for_test(OZAKI_FASTMM_ALGO_WINOGRAD, 8192, 8192, 8192, 16,
                                   0, 0, 1024, m2_rec_ws, m2_max_buf,
                                   &algo_wino, &mode_wino, &bytes_wino) != 0 ||
        mode_wino != 1 ||
        ozaki_fastmm_plan_for_test(OZAKI_FASTMM_ALGO_WINOGRAD, 12288, 12288, 12288, 16,
                                   0, 0, 1024, m2_rec_ws, m2_max_buf,
                                   &algo_wino, &mode_wino, &bytes_wino) != 0 ||
        mode_wino != 0 ||
        ozaki_fastmm_plan_for_test(OZAKI_FASTMM_ALGO_AUTO, 16384, 16384, 16384, 16,
                                   0, 0, 1024, m2_rec_ws, m2_max_buf,
                                   &algo_auto, &mode_auto, &bytes_auto) != 0 ||
        algo_auto != OZAKI_FASTMM_ALGO_SMIRNOV) {
        fprintf(stderr, "FAIL routing policy Apple8/M2\n");
        return -1;
    }

    /* 6. Explicit OZAKI_WINO_MODE=0 env override is honored uniformly across large shapes. */
    setenv("OZAKI_WINO_MODE", "0", 1);
    const int rc_ov = ozaki_fastmm_plan_for_test(OZAKI_FASTMM_ALGO_AUTO, 16384, 16384, 16384, 16,
                                                 1, 0, 65536, m5_rec_ws, m5_max_buf,
                                                 &algo_auto, &mode_auto, &bytes_auto);
    unsetenv("OZAKI_WINO_MODE");
    if (rc_ov != 0 || algo_auto != OZAKI_FASTMM_ALGO_WINOGRAD || mode_auto != 0) {
        fprintf(stderr, "FAIL routing policy OZAKI_WINO_MODE=0 override\n");
        return -1;
    }

    printf("[PASS] FastMM principled range routing & Winograd Mode 1 parity (AUTO == WINOGRAD across 4K..18K, s=14/16)\n");
    return 0;
}

static int test_fastmm_balanced_profile_routing(void) {
#ifndef OZAKI_ENABLE_TEST_HOOKS
    return 0;
#else
    /* Analytical execution-plan verification for A2 (balanced 16K Real AUTO -> Level 0
     * Winograd Mode 1) and A3 (Tier 1 Q7_all & ping-pong caps -> lean C_rem plan). */
    const uint64_t m5_rec_ws  = 55662788608ULL; /* 51.84 GiB (64 GiB M5 Pro) */
    const uint64_t m5_max_buf = 41747091456ULL; /* 38.88 GiB (64 GiB M5 Pro) */
    const uint64_t low_rec_ws = 24ULL << 30;    /* 24 GiB Mac */
    const uint64_t low_max_buf = 16ULL << 30;   /* 16 GiB maxBufferLength */

    const char *env_names[] = {
        "OZAKI_FASTMM_ALGO", "OZAKI_WINO_MODE", "OZAKI_WINO_FUSED",
        "OZAKI_WINO_WAVE", "OZAKI_FASTMM_OVERLAP", "OZAKI_FASTMM_SKEW",
        "OZAKI_SMIRNOV_GROUP_SIZE", "OZAKI_SMIRNOV_ALL40",
        "OZAKI_METAL_PANEL_TILED", "OZAKI_FASTMM_MEM_CAP_MB", "OZAKI_FASTMM_BLOCK_DIM"
    };
    const size_t n_env = sizeof(env_names) / sizeof(env_names[0]);
    char saved[11][64];
    int has_saved[11] = {0};
    for (size_t i = 0; i < n_env; ++i) {
        const char *v = getenv(env_names[i]);
        if (v) {
            has_saved[i] = 1;
            snprintf(saved[i], sizeof(saved[i]), "%s", v);
        }
        unsetenv(env_names[i]);
    }

    int fail = 0;
    int kind = -1, algo = -1, wmode = -1, fenc = -1, fcrt = -1, wave = -1, duv = -1;
    uint64_t extra = 0, total = 0;

    /* 1. A2: M5 Pro 64 GiB balanced 16K Real s=16 AUTO -> Level 0 WINOGRAD Mode 1 (~13.31 GiB <= 25.92 GiB). */
    if (ozaki_fastmm_exec_plan_for_test(
            OZAKI_FASTMM_ALGO_AUTO, 16384, 16384, 16384, 16,
            1, 0, 65536, OZAKI_RESOURCE_PROFILE_BALANCED,
            m5_rec_ws, m5_max_buf, 0ULL, 0,
            &kind, &algo, &wmode, &fenc, &fcrt, &wave, &duv, &extra, &total) != 0 ||
        kind != 0 || algo != OZAKI_FASTMM_ALGO_WINOGRAD || wmode != 1 ||
        fenc != 0 || fcrt != 0 || wave != 1 ||
        total == 0 || total > (m5_rec_ws / 2ULL) || total >= (13824ULL << 20)) {
        fprintf(stderr,
                "FAIL A2 balanced 16K Real AUTO: kind=%d algo=%d wmode=%d fenc=%d fcrt=%d wave=%d total=%.3f GiB\n",
                kind, algo, wmode, fenc, fcrt, wave, (double)total / (1024.0 * 1024.0 * 1024.0));
        fail = 1;
    }
    const uint64_t m5_bal_real_total = total;
    const uint64_t m5_bal_real_extra = extra;

    /* 1b. M5 Pro 64 GiB background 16K Real s=16 AUTO -> Level 0 WINOGRAD Mode 1 (~13.31 GiB <= 15.55 GiB). */
    if (ozaki_fastmm_exec_plan_for_test(
            OZAKI_FASTMM_ALGO_AUTO, 16384, 16384, 16384, 16,
            1, 0, 65536, OZAKI_RESOURCE_PROFILE_BACKGROUND,
            m5_rec_ws, m5_max_buf, 0ULL, 0,
            &kind, &algo, &wmode, &fenc, &fcrt, &wave, &duv, &extra, &total) != 0 ||
        kind != 0 || algo != OZAKI_FASTMM_ALGO_WINOGRAD || wmode != 1 ||
        total == 0 || total > (uint64_t)(m5_rec_ws * 3ULL / 10ULL)) {
        fprintf(stderr,
                "FAIL A2 background 16K Real AUTO: kind=%d algo=%d wmode=%d total=%.3f GiB\n",
                kind, algo, wmode, (double)total / (1024.0 * 1024.0 * 1024.0));
        fail = 1;
    }

    /* 2. A3: M5 Pro 64 GiB balanced 16K Complex 2M s=18 AUTO -> Tier 1 WINOGRAD with
     *    fused_crt=0 (C_rem, <= 14.3 GiB, specifically ~11.64 GiB 1-bank, NOT bloated 19.27 GiB Q7_all). */
    if (ozaki_fastmm_exec_plan_for_test(
            OZAKI_FASTMM_ALGO_AUTO, 16384, 16384, 16384, 18,
            1, 1, 65536, OZAKI_RESOURCE_PROFILE_BALANCED,
            m5_rec_ws, m5_max_buf, 0ULL, 0,
            &kind, &algo, &wmode, &fenc, &fcrt, &wave, &duv, &extra, &total) != 0 ||
        kind != 0 || algo != OZAKI_FASTMM_ALGO_WINOGRAD || wmode != 1 ||
        fenc != 1 || fcrt != 0 || wave != 2 || duv != 0 ||
        total == 0 || total > (14643ULL << 20)) {
        fprintf(stderr,
                "FAIL A3 balanced 16K Z2M AUTO: kind=%d algo=%d wmode=%d fenc=%d fcrt=%d wave=%d duv=%d total=%.3f GiB\n",
                kind, algo, wmode, fenc, fcrt, wave, duv, (double)total / (1024.0 * 1024.0 * 1024.0));
        fail = 1;
    }
    const uint64_t m5_bal_z2m_total = total;
    const uint64_t m5_bal_z2m_extra = extra;
    const int m5_bal_z2m_wave = wave;
    const int m5_bal_z2m_duv = duv;

    /* 2b. Verify no regressions across M5 Pro caps (16384 MiB, 13312 MiB, 1024 MiB, 256 MiB, 8 MiB, 1 MiB). */
    if (ozaki_fastmm_exec_plan_for_test(
            OZAKI_FASTMM_ALGO_AUTO, 16384, 16384, 16384, 18,
            1, 1, 65536, OZAKI_RESOURCE_PROFILE_PERFORMANCE,
            m5_rec_ws, m5_max_buf, 16384ULL << 20, 0,
            &kind, &algo, &wmode, &fenc, &fcrt, &wave, &duv, &extra, &total) != 0 ||
        kind != 0 || algo != OZAKI_FASTMM_ALGO_WINOGRAD || fenc != 1 || fcrt != 0 ||
        wave != 4 || duv != 0 || total > (16384ULL << 20)) {
        fprintf(stderr,
                "FAIL A3 perf 16K Z2M cap=16384 MiB: kind=%d algo=%d fcrt=%d wave=%d duv=%d total=%.3f GiB\n",
                kind, algo, fcrt, wave, duv, (double)total / (1024.0 * 1024.0 * 1024.0));
        fail = 1;
    }
    if (ozaki_fastmm_exec_plan_for_test(
            OZAKI_FASTMM_ALGO_AUTO, 16384, 16384, 16384, 18,
            1, 1, 65536, OZAKI_RESOURCE_PROFILE_PERFORMANCE,
            m5_rec_ws, m5_max_buf, 13312ULL << 20, 0,
            &kind, &algo, &wmode, &fenc, &fcrt, &wave, &duv, &extra, &total) != 0 ||
        kind != 0 || algo != OZAKI_FASTMM_ALGO_WINOGRAD || fenc != 1 || fcrt != 0 ||
        wave != 2 || duv != 0 || total > (13312ULL << 20)) {
        fprintf(stderr,
                "FAIL A3 perf 16K Z2M cap=13312 MiB: kind=%d algo=%d fcrt=%d wave=%d duv=%d total=%.3f GiB\n",
                kind, algo, fcrt, wave, duv, (double)total / (1024.0 * 1024.0 * 1024.0));
        fail = 1;
    }
    if (ozaki_fastmm_exec_plan_for_test(
            OZAKI_FASTMM_ALGO_AUTO, 16384, 16384, 16384, 16,
            1, 0, 65536, OZAKI_RESOURCE_PROFILE_PERFORMANCE,
            m5_rec_ws, m5_max_buf, 1024ULL << 20, 0,
            &kind, &algo, &wmode, &fenc, &fcrt, &wave, &duv, &extra, &total) != 0 ||
        kind != 1 || algo != OZAKI_FASTMM_ALGO_WINOGRAD || total > (1024ULL << 20)) {
        fprintf(stderr, "FAIL A3 perf 16K Real cap=1024 MiB Tier 2: kind=%d algo=%d total=%llu\n",
                kind, algo, (unsigned long long)total);
        fail = 1;
    }
    const uint64_t tight_caps[] = {256ULL << 20, 8ULL << 20, 1ULL << 20};
    for (size_t ci = 0; ci < sizeof(tight_caps) / sizeof(tight_caps[0]); ++ci) {
        if (ozaki_fastmm_exec_plan_for_test(
                OZAKI_FASTMM_ALGO_AUTO, 16384, 16384, 16384, 16,
                1, 0, 65536, OZAKI_RESOURCE_PROFILE_PERFORMANCE,
                m5_rec_ws, m5_max_buf, tight_caps[ci], 0,
                &kind, &algo, &wmode, &fenc, &fcrt, &wave, &duv, &extra, &total) != 0 ||
            (kind != 1 && kind != 2) ||
            (kind == 1 && total > tight_caps[ci]) ||
            (kind == 2 && extra != 0ULL)) {
            fprintf(stderr, "FAIL A3 tight cap %llu MiB: kind=%d total=%llu extra=%llu\n",
                    (unsigned long long)(tight_caps[ci] >> 20), kind,
                    (unsigned long long)total, (unsigned long long)extra);
            fail = 1;
        }
    }

    /* 3. 24 GiB Mac (recommended=24 GiB): performance keeps Level 0 SMIRNOV for 16K Real
     *    and Tier 1 WINOGRAD (fused_crt=0) for 16K Z2M; balanced escalates both to Tier 1 WINOGRAD <= 12 GiB. */
    const uint64_t low_perf_lim = (low_rec_ws / 100ULL) * 85ULL;
    const uint64_t low_bal_lim  = low_rec_ws / 2ULL;
    if (ozaki_fastmm_exec_plan_for_test(
            OZAKI_FASTMM_ALGO_AUTO, 16384, 16384, 16384, 16,
            1, 0, 65536, OZAKI_RESOURCE_PROFILE_PERFORMANCE,
            low_rec_ws, low_max_buf, 0ULL, 0,
            &kind, &algo, &wmode, &fenc, &fcrt, &wave, &duv, &extra, &total) != 0 ||
        kind != 0 || algo != OZAKI_FASTMM_ALGO_SMIRNOV || total > low_perf_lim) {
        fprintf(stderr, "FAIL 24 GiB perf 16K Real: kind=%d algo=%d total=%.3f GiB\n",
                kind, algo, (double)total / (1024.0 * 1024.0 * 1024.0));
        fail = 1;
    }
    if (ozaki_fastmm_exec_plan_for_test(
            OZAKI_FASTMM_ALGO_AUTO, 16384, 16384, 16384, 16,
            1, 0, 65536, OZAKI_RESOURCE_PROFILE_BALANCED,
            low_rec_ws, low_max_buf, 0ULL, 0,
            &kind, &algo, &wmode, &fenc, &fcrt, &wave, &duv, &extra, &total) != 0 ||
        kind != 0 || algo != OZAKI_FASTMM_ALGO_WINOGRAD || fenc != 1 || fcrt != 0 ||
        total > low_bal_lim) {
        fprintf(stderr, "FAIL 24 GiB balanced 16K Real: kind=%d algo=%d fenc=%d fcrt=%d total=%.3f GiB\n",
                kind, algo, fenc, fcrt, (double)total / (1024.0 * 1024.0 * 1024.0));
        fail = 1;
    }
    if (ozaki_fastmm_exec_plan_for_test(
            OZAKI_FASTMM_ALGO_AUTO, 16384, 16384, 16384, 18,
            1, 1, 65536, OZAKI_RESOURCE_PROFILE_PERFORMANCE,
            low_rec_ws, low_max_buf, 0ULL, 0,
            &kind, &algo, &wmode, &fenc, &fcrt, &wave, &duv, &extra, &total) != 0 ||
        kind != 0 || algo != OZAKI_FASTMM_ALGO_WINOGRAD || fenc != 1 || fcrt != 0 ||
        total > low_perf_lim) {
        fprintf(stderr, "FAIL 24 GiB perf 16K Z2M: kind=%d algo=%d fenc=%d fcrt=%d total=%.3f GiB\n",
                kind, algo, fenc, fcrt, (double)total / (1024.0 * 1024.0 * 1024.0));
        fail = 1;
    }
    if (ozaki_fastmm_exec_plan_for_test(
            OZAKI_FASTMM_ALGO_AUTO, 16384, 16384, 16384, 18,
            1, 1, 65536, OZAKI_RESOURCE_PROFILE_BALANCED,
            low_rec_ws, low_max_buf, 0ULL, 0,
            &kind, &algo, &wmode, &fenc, &fcrt, &wave, &duv, &extra, &total) != 0 ||
        kind != 0 || algo != OZAKI_FASTMM_ALGO_WINOGRAD || fenc != 1 || fcrt != 0 ||
        total > low_bal_lim) {
        fprintf(stderr, "FAIL 24 GiB balanced 16K Z2M: kind=%d algo=%d fenc=%d fcrt=%d total=%.3f GiB\n",
                kind, algo, fenc, fcrt, (double)total / (1024.0 * 1024.0 * 1024.0));
        fail = 1;
    }

    for (size_t i = 0; i < n_env; ++i) {
        if (has_saved[i]) setenv(env_names[i], saved[i], 1);
        else unsetenv(env_names[i]);
    }

    if (fail) return -1;
    printf("[PASS] A2/A3 balanced routing plans (M5 Pro 64 GiB balanced 16K Real: WINOGRAD Mode 1 %.3f GiB [extra %.3f GiB]; "
           "16K Z2M: Tier 1 WINOGRAD fused_crt=0 wave=%d pp=%d %.3f GiB [extra %.3f GiB]; 24 GiB Mac perf/bal PASS)\n",
           (double)m5_bal_real_total / (1024.0 * 1024.0 * 1024.0),
           (double)m5_bal_real_extra / (1024.0 * 1024.0 * 1024.0),
           m5_bal_z2m_wave, m5_bal_z2m_duv,
           (double)m5_bal_z2m_total / (1024.0 * 1024.0 * 1024.0),
           (double)m5_bal_z2m_extra / (1024.0 * 1024.0 * 1024.0));
    return 0;
#endif
}

static int run_dgemm_memcap_check(
    ozaki_metal_ctx_t *ctx,
    int M, int N, int K, int lda, int ldb, int ldc,
    double alpha, double beta, int s, int page_aligned,
    ozaki_fastmm_algo_t algo,
    ozaki_smirnov_info_t *out_info)
{
    const size_t na = (size_t)M * (size_t)lda;
    const size_t nb = (size_t)K * (size_t)ldb;
    const size_t nc = (size_t)M * (size_t)ldc;
    size_t ba = na * sizeof(double);
    size_t bb = nb * sizeof(double);
    size_t bc = nc * sizeof(double);
    if (page_aligned) {
        const size_t ps = 16384;
        ba = ((ba + ps - 1) / ps) * ps;
        bb = ((bb + ps - 1) / ps) * ps;
        bc = ((bc + ps - 1) / ps) * ps;
    }

    double *A = NULL, *B = NULL, *C_ref = NULL, *C_got = NULL;
    if (page_aligned) {
        if (posix_memalign((void **)&A, 16384, ba) != 0 ||
            posix_memalign((void **)&B, 16384, bb) != 0 ||
            posix_memalign((void **)&C_ref, 16384, bc) != 0 ||
            posix_memalign((void **)&C_got, 16384, bc) != 0) {
            free(A); free(B); free(C_ref); free(C_got);
            return -1;
        }
    } else {
        A = (double *)malloc(ba > 0 ? ba : 8);
        B = (double *)malloc(bb > 0 ? bb : 8);
        C_ref = (double *)malloc(bc > 0 ? bc : 8);
        C_got = (double *)malloc(bc > 0 ? bc : 8);
        if (!A || !B || !C_ref || !C_got) {
            free(A); free(B); free(C_ref); free(C_got);
            return -1;
        }
    }

    fill_f64_mat(A, M, K, lda);
    fill_f64_mat(B, K, N, ldb);
    fill_f64_mat(C_ref, M, N, ldc);
    memcpy(C_got, C_ref, nc * sizeof(double));

    ozaki_metal_gemm_options_t opts;
    ozaki_metal_gemm_options_init(&opts);
    opts.s = (s == 0) ? 16 : s;
    opts.scale_mode = OZAKI_SCALE_FAST;
    opts.crt_mode = OZAKI_CRT_LIMB16;
    opts.backend = OZAKI_BACKEND_METAL;

    ozaki_metal_gemm_info_t ref_info;
    const int rc_ref = ozaki_metal_dgemm_blas(
        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        M, N, K, alpha, A, lda, B, ldb, beta, C_ref, ldc, &opts, &ref_info);

    ozaki_smirnov_info_t sm_info;
    memset(&sm_info, 0, sizeof(sm_info));
    const int rc_got = ozaki_metal_dgemm_fastmm(
        ctx, M, N, K, alpha, A, lda, B, ldb, beta, C_got, ldc, s, algo, &sm_info);

    if (out_info) *out_info = sm_info;

    int failed = 0;
    if (rc_ref != 0 || rc_got != 0) {
        fprintf(stderr, "FAIL memcap DGEMM (%dx%dx%d ld=%d/%d/%d s=%d a=%g b=%g aligned=%d): rc_ref=%d rc_got=%d\n",
                M, N, K, lda, ldb, ldc, s, alpha, beta, page_aligned, rc_ref, rc_got);
        failed = 1;
    } else {
        size_t diffs = 0;
        if (compare_f64_exact(C_ref, C_got, M, N, ldc, &diffs) != 0) {
            fprintf(stderr, "FAIL memcap DGEMM bit-exact (%dx%dx%d ld=%d/%d/%d s=%d a=%g b=%g aligned=%d): %zu diffs\n",
                    M, N, K, lda, ldb, ldc, s, alpha, beta, page_aligned, diffs);
            failed = 1;
        }
    }

    free(A); free(B); free(C_ref); free(C_got);
    return failed ? -1 : 0;
}

static int run_zgemm_memcap_check(
    ozaki_metal_ctx_t *ctx,
    int M, int N, int K, int lda, int ldb, int ldc,
    ozaki_complex64_t alpha, ozaki_complex64_t beta, int s, int page_aligned,
    ozaki_fastmm_algo_t algo,
    ozaki_smirnov_info_t *out_info)
{
    const size_t na = (size_t)M * (size_t)lda;
    const size_t nb = (size_t)K * (size_t)ldb;
    const size_t nc = (size_t)M * (size_t)ldc;
    size_t ba = na * sizeof(ozaki_complex64_t);
    size_t bb = nb * sizeof(ozaki_complex64_t);
    size_t bc = nc * sizeof(ozaki_complex64_t);
    if (page_aligned) {
        const size_t ps = 16384;
        ba = ((ba + ps - 1) / ps) * ps;
        bb = ((bb + ps - 1) / ps) * ps;
        bc = ((bc + ps - 1) / ps) * ps;
    }

    ozaki_complex64_t *A = NULL, *B = NULL, *C_ref = NULL, *C_got = NULL;
    if (page_aligned) {
        if (posix_memalign((void **)&A, 16384, ba) != 0 ||
            posix_memalign((void **)&B, 16384, bb) != 0 ||
            posix_memalign((void **)&C_ref, 16384, bc) != 0 ||
            posix_memalign((void **)&C_got, 16384, bc) != 0) {
            free(A); free(B); free(C_ref); free(C_got);
            return -1;
        }
    } else {
        A = (ozaki_complex64_t *)malloc(ba > 0 ? ba : 16);
        B = (ozaki_complex64_t *)malloc(bb > 0 ? bb : 16);
        C_ref = (ozaki_complex64_t *)malloc(bc > 0 ? bc : 16);
        C_got = (ozaki_complex64_t *)malloc(bc > 0 ? bc : 16);
        if (!A || !B || !C_ref || !C_got) {
            free(A); free(B); free(C_ref); free(C_got);
            return -1;
        }
    }

    fill_z64_mat(A, M, K, lda);
    fill_z64_mat(B, K, N, ldb);
    fill_z64_mat(C_ref, M, N, ldc);
    memcpy(C_got, C_ref, nc * sizeof(ozaki_complex64_t));

    ozaki_metal_zgemm_options_t zopts;
    ozaki_zgemm_options_init(&zopts);
    zopts.s = (s == 0) ? 18 : s;
    zopts.scale_mode = OZAKI_SCALE_FAST;
    zopts.crt_mode = OZAKI_CRT_LIMB16;
    zopts.backend = OZAKI_BACKEND_METAL;
    zopts.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
    zopts.imbalance_delta_bits = 0;

    ozaki_metal_zgemm_info_t ref_info;
    const int rc_ref = ozaki_metal_zgemm_blas(
        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        M, N, K, alpha, A, lda, B, ldb, beta, C_ref, ldc, &zopts, &ref_info);

    ozaki_smirnov_info_t sm_info;
    memset(&sm_info, 0, sizeof(sm_info));
    const int rc_got = ozaki_metal_zgemm_2m_fastmm(
        ctx, M, N, K, alpha, A, lda, B, ldb, beta, C_got, ldc, s, algo, &sm_info);

    if (out_info) *out_info = sm_info;

    int failed = 0;
    if (rc_ref != 0 || rc_got != 0) {
        fprintf(stderr, "FAIL memcap ZGEMM (%dx%dx%d ld=%d/%d/%d s=%d aligned=%d): rc_ref=%d rc_got=%d\n",
                M, N, K, lda, ldb, ldc, s, page_aligned, rc_ref, rc_got);
        failed = 1;
    } else {
        size_t diffs = 0;
        if (compare_z64_exact(C_ref, C_got, M, N, ldc, &diffs) != 0) {
            fprintf(stderr, "FAIL memcap ZGEMM bit-exact (%dx%dx%d ld=%d/%d/%d s=%d aligned=%d): %zu diffs\n",
                    M, N, K, lda, ldb, ldc, s, page_aligned, diffs);
            failed = 1;
        }
    }

    free(A); free(B); free(C_ref); free(C_got);
    return failed ? -1 : 0;
}

static int test_tier2_nonfinite_contract(ozaki_metal_ctx_t *ctx, int page_aligned) {
    const int N = 512;
    const size_t n_elems = (size_t)N * (size_t)N;
    const size_t ps = 16384;
    size_t rb = n_elems * sizeof(double);
    size_t zb = n_elems * sizeof(ozaki_complex64_t);
    if (page_aligned) {
        rb = ((rb + ps - 1) / ps) * ps;
        zb = ((zb + ps - 1) / ps) * ps;
    }

    double *A = NULL, *B = NULL, *C = NULL, *C_orig = NULL, *C_ref = NULL;
    ozaki_complex64_t *ZA = NULL, *ZB = NULL, *ZC = NULL, *ZC_orig = NULL, *ZC_ref = NULL;
    int rc = 0;

    if (page_aligned) {
        if (posix_memalign((void **)&A, ps, rb) != 0 ||
            posix_memalign((void **)&B, ps, rb) != 0 ||
            posix_memalign((void **)&C, ps, rb) != 0 ||
            posix_memalign((void **)&C_orig, ps, rb) != 0 ||
            posix_memalign((void **)&C_ref, ps, rb) != 0 ||
            posix_memalign((void **)&ZA, ps, zb) != 0 ||
            posix_memalign((void **)&ZB, ps, zb) != 0 ||
            posix_memalign((void **)&ZC, ps, zb) != 0 ||
            posix_memalign((void **)&ZC_orig, ps, zb) != 0 ||
            posix_memalign((void **)&ZC_ref, ps, zb) != 0) {
            rc = -1;
            goto cleanup;
        }
    } else {
        A = (double *)malloc(rb);
        B = (double *)malloc(rb);
        C = (double *)malloc(rb);
        C_orig = (double *)malloc(rb);
        C_ref = (double *)malloc(rb);
        ZA = (ozaki_complex64_t *)malloc(zb);
        ZB = (ozaki_complex64_t *)malloc(zb);
        ZC = (ozaki_complex64_t *)malloc(zb);
        ZC_orig = (ozaki_complex64_t *)malloc(zb);
        ZC_ref = (ozaki_complex64_t *)malloc(zb);
        if (!A || !B || !C || !C_orig || !C_ref || !ZA || !ZB || !ZC || !ZC_orig || !ZC_ref) {
            rc = -1;
            goto cleanup;
        }
    }

    fill_f64_mat(A, N, N, N);
    fill_f64_mat(B, N, N, N);
    fill_f64_mat(C_orig, N, N, N);
    fill_z64_mat(ZA, N, N, N);
    fill_z64_mat(ZB, N, N, N);
    fill_z64_mat(ZC_orig, N, N, N);

    setenv("OZAKI_FASTMM_BLOCK_DIM", "256", 1);
    unsetenv("OZAKI_FASTMM_MEM_CAP_MB");

    const size_t late_idx = (size_t)(N - 2) * (size_t)N + (size_t)(N - 2);
    const double save_a = A[late_idx], save_b = B[late_idx], save_c = C_orig[late_idx];
    const ozaki_complex64_t save_za = ZA[late_idx], save_zb = ZB[late_idx], save_zc = ZC_orig[late_idx];

    /* 1. Real late-tile NaN in A -> -1, C untouched */
    memcpy(C, C_orig, n_elems * sizeof(double));
    A[late_idx] = NAN;
    if (ozaki_metal_dgemm_fastmm(ctx, N, N, N, 1.0, A, N, B, N, 0.0, C, N, 16,
                                 OZAKI_FASTMM_ALGO_AUTO, NULL) != -1 ||
        memcmp(C, C_orig, n_elems * sizeof(double)) != 0) {
        fprintf(stderr, "FAIL Tier 2 Real late-tile NaN in A (aligned=%d)\n", page_aligned);
        rc = -1;
        goto cleanup;
    }
    A[late_idx] = save_a;

    /* 2. Real late-tile Inf in B -> -1, C untouched */
    memcpy(C, C_orig, n_elems * sizeof(double));
    B[late_idx] = INFINITY;
    if (ozaki_metal_dgemm_fastmm(ctx, N, N, N, 1.0, A, N, B, N, 0.0, C, N, 16,
                                 OZAKI_FASTMM_ALGO_AUTO, NULL) != -1 ||
        memcmp(C, C_orig, n_elems * sizeof(double)) != 0) {
        fprintf(stderr, "FAIL Tier 2 Real late-tile Inf in B (aligned=%d)\n", page_aligned);
        rc = -1;
        goto cleanup;
    }
    B[late_idx] = save_b;

    /* 3. Real late-tile NaN in C with beta != 0 -> -1, C untouched */
    memcpy(C, C_orig, n_elems * sizeof(double));
    C[late_idx] = NAN;
    memcpy(C_ref, C, n_elems * sizeof(double));
    if (ozaki_metal_dgemm_fastmm(ctx, N, N, N, 1.0, A, N, B, N, 1.0, C, N, 16,
                                 OZAKI_FASTMM_ALGO_AUTO, NULL) != -1 ||
        memcmp(C, C_ref, n_elems * sizeof(double)) != 0) {
        fprintf(stderr, "FAIL Tier 2 Real late-tile NaN in C with beta=1 (aligned=%d)\n", page_aligned);
        rc = -1;
        goto cleanup;
    }

    /* 4. Real beta == 0 (-0.0) MUST ignore NaN in C and match standard BLAS bit-for-bit */
    {
        ozaki_metal_gemm_options_t opts;
        ozaki_metal_gemm_options_init(&opts);
        opts.s = 16;
        opts.scale_mode = OZAKI_SCALE_FAST;
        opts.crt_mode = OZAKI_CRT_LIMB16;
        opts.backend = OZAKI_BACKEND_METAL;
        memcpy(C_ref, C_orig, n_elems * sizeof(double));
        if (ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   N, N, N, 1.0, A, N, B, N, 0.0, C_ref, N, &opts, NULL) != 0) {
            rc = -1;
            goto cleanup;
        }
        memcpy(C, C_orig, n_elems * sizeof(double));
        C[0] = NAN;
        C[late_idx] = NAN;
        size_t diffs = 0;
        if (ozaki_metal_dgemm_fastmm(ctx, N, N, N, 1.0, A, N, B, N, -0.0, C, N, 16,
                                     OZAKI_FASTMM_ALGO_AUTO, NULL) != 0 ||
            compare_f64_exact(C_ref, C, N, N, N, &diffs) != 0) {
            fprintf(stderr, "FAIL Tier 2 Real beta=-0.0 NaN-C (aligned=%d, diffs=%zu)\n",
                    page_aligned, diffs);
            rc = -1;
            goto cleanup;
        }
    }
    (void)save_c;

    /* 5. Complex 2M late-tile NaN in A, Inf in B, NaN in C with beta != 0 */
    {
        const ozaki_complex64_t z1 = {1.0, 0.0}, z0 = {0.0, 0.0}, zb1 = {0.5, -0.25};

        memcpy(ZC, ZC_orig, n_elems * sizeof(ozaki_complex64_t));
        ZA[late_idx].im = NAN;
        if (ozaki_metal_zgemm_2m_fastmm(ctx, N, N, N, z1, ZA, N, ZB, N, z0, ZC, N, 18,
                                        OZAKI_FASTMM_ALGO_AUTO, NULL) != -1 ||
            memcmp(ZC, ZC_orig, n_elems * sizeof(ozaki_complex64_t)) != 0) {
            fprintf(stderr, "FAIL Tier 2 Z2M late-tile NaN in A (aligned=%d)\n", page_aligned);
            rc = -1;
            goto cleanup;
        }
        ZA[late_idx] = save_za;

        memcpy(ZC, ZC_orig, n_elems * sizeof(ozaki_complex64_t));
        ZB[late_idx].re = -INFINITY;
        if (ozaki_metal_zgemm_2m_fastmm(ctx, N, N, N, z1, ZA, N, ZB, N, z0, ZC, N, 18,
                                        OZAKI_FASTMM_ALGO_AUTO, NULL) != -1 ||
            memcmp(ZC, ZC_orig, n_elems * sizeof(ozaki_complex64_t)) != 0) {
            fprintf(stderr, "FAIL Tier 2 Z2M late-tile Inf in B (aligned=%d)\n", page_aligned);
            rc = -1;
            goto cleanup;
        }
        ZB[late_idx] = save_zb;

        memcpy(ZC, ZC_orig, n_elems * sizeof(ozaki_complex64_t));
        ZC[late_idx].re = NAN;
        memcpy(ZC_ref, ZC, n_elems * sizeof(ozaki_complex64_t));
        if (ozaki_metal_zgemm_2m_fastmm(ctx, N, N, N, z1, ZA, N, ZB, N, zb1, ZC, N, 18,
                                        OZAKI_FASTMM_ALGO_AUTO, NULL) != -1 ||
            memcmp(ZC, ZC_ref, n_elems * sizeof(ozaki_complex64_t)) != 0) {
            fprintf(stderr, "FAIL Tier 2 Z2M late-tile NaN in C with beta!=0 (aligned=%d)\n", page_aligned);
            rc = -1;
            goto cleanup;
        }

        ozaki_metal_zgemm_options_t zopts;
        ozaki_zgemm_options_init(&zopts);
        zopts.s = 18;
        zopts.scale_mode = OZAKI_SCALE_FAST;
        zopts.crt_mode = OZAKI_CRT_LIMB16;
        zopts.backend = OZAKI_BACKEND_METAL;
        zopts.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        zopts.imbalance_delta_bits = 0;
        memcpy(ZC_ref, ZC_orig, n_elems * sizeof(ozaki_complex64_t));
        if (ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   N, N, N, z1, ZA, N, ZB, N, z0, ZC_ref, N, &zopts, NULL) != 0) {
            rc = -1;
            goto cleanup;
        }
        memcpy(ZC, ZC_orig, n_elems * sizeof(ozaki_complex64_t));
        ZC[0].re = NAN;
        ZC[late_idx].im = NAN;
        size_t diffs = 0;
        if (ozaki_metal_zgemm_2m_fastmm(ctx, N, N, N, z1, ZA, N, ZB, N, z0, ZC, N, 18,
                                        OZAKI_FASTMM_ALGO_AUTO, NULL) != 0 ||
            compare_z64_exact(ZC_ref, ZC, N, N, N, &diffs) != 0) {
            fprintf(stderr, "FAIL Tier 2 Z2M beta=0 NaN-C (aligned=%d, diffs=%zu)\n",
                    page_aligned, diffs);
            rc = -1;
            goto cleanup;
        }
    }
    (void)save_zc;

cleanup:
    unsetenv("OZAKI_FASTMM_BLOCK_DIM");
    free(A); free(B); free(C); free(C_orig); free(C_ref);
    free(ZA); free(ZB); free(ZC); free(ZC_orig); free(ZC_ref);
    return rc;
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
typedef struct {
    ozaki_metal_ctx_t *ctx;
    int n;
    int trials;
    uint64_t cap;
    const double *a;
    const double *b;
    double *c;
    int fail;
    int last_rc;
    uint64_t max_reported;
} concurrent_real_tier1c_arg_t;

static void *concurrent_real_tier1c_worker(void *opaque) {
    concurrent_real_tier1c_arg_t *arg = (concurrent_real_tier1c_arg_t *)opaque;
    const size_t n_elems = (size_t)arg->n * (size_t)arg->n;
    for (int t = 0; t < arg->trials; ++t) {
        ozaki_smirnov_info_t info = {0};
        const int rc = ozaki_metal_dgemm_fastmm(
            arg->ctx, arg->n, arg->n, arg->n,
            1.0, arg->a, arg->n, arg->b, arg->n,
            0.0, arg->c, arg->n, 16, OZAKI_FASTMM_ALGO_AUTO, &info);
        arg->last_rc = rc;
        if (info.total_workspace_bytes > arg->max_reported) {
            arg->max_reported = info.total_workspace_bytes;
        }
        int errs = 0;
        for (size_t i = 0; i < n_elems; ++i) {
            if (arg->c[i] != (double)arg->n) ++errs;
        }
        if (rc != 0 || errs != 0 || info.tensor_rank != 0 ||
            info.total_workspace_bytes == 0 || info.total_workspace_bytes > arg->cap) {
            arg->fail = 1;
            break;
        }
    }
    return NULL;
}

typedef struct {
    ozaki_metal_ctx_t *ctx;
    int n;
    int trials;
    uint64_t cap;
    const ozaki_complex64_t *a;
    const ozaki_complex64_t *b;
    ozaki_complex64_t *c;
    int fail;
    int last_rc;
    uint64_t max_reported;
} concurrent_z_tier1c_arg_t;

static void *concurrent_z_tier1c_worker(void *opaque) {
    concurrent_z_tier1c_arg_t *arg = (concurrent_z_tier1c_arg_t *)opaque;
    const size_t n_elems = (size_t)arg->n * (size_t)arg->n;
    const ozaki_complex64_t z_one = {1.0, 0.0};
    const ozaki_complex64_t z_zero = {0.0, 0.0};
    for (int t = 0; t < arg->trials; ++t) {
        ozaki_smirnov_info_t info = {0};
        const int rc = ozaki_metal_zgemm_2m_fastmm(
            arg->ctx, arg->n, arg->n, arg->n,
            z_one, arg->a, arg->n, arg->b, arg->n,
            z_zero, arg->c, arg->n, 18, OZAKI_FASTMM_ALGO_AUTO, &info);
        arg->last_rc = rc;
        if (info.total_workspace_bytes > arg->max_reported) {
            arg->max_reported = info.total_workspace_bytes;
        }
        int errs = 0;
        for (size_t i = 0; i < n_elems; ++i) {
            if (arg->c[i].re != (double)arg->n || arg->c[i].im != 0.0) ++errs;
        }
        if (rc != 0 || errs != 0 || info.tensor_rank != 0 ||
            info.total_workspace_bytes == 0 || info.total_workspace_bytes > arg->cap) {
            arg->fail = 1;
            break;
        }
    }
    return NULL;
}

typedef struct {
    ozaki_metal_ctx_t *ctx;
    uint64_t cap;
    _Atomic int *stop;
    uint64_t max_sum;
    uint64_t samples;
    uint64_t nonzero_samples;
    uint64_t overflow_samples;
    uint64_t both_nonzero_samples;
} concurrent_ws_sampler_arg_t;

static void *concurrent_ws_sampler_worker(void *opaque) {
    concurrent_ws_sampler_arg_t *arg = (concurrent_ws_sampler_arg_t *)opaque;
    while (!atomic_load_explicit(arg->stop, memory_order_acquire)) {
        uint64_t real_b = 0, z_b = 0, peak_b = 0;
        ozaki_metal_live_workspace_snapshot_for_test(arg->ctx, &real_b, &z_b, &peak_b);
        const uint64_t sum = real_b + z_b;
        if (sum > arg->max_sum) arg->max_sum = sum;
        ++arg->samples;
        if (sum > 0) ++arg->nonzero_samples;
        if (sum > arg->cap) ++arg->overflow_samples;
        if (real_b > 0 && z_b > 0) ++arg->both_nonzero_samples;
        usleep(50);
    }
    return NULL;
}
#endif

static int test_fastmm_memcap_ladder(ozaki_metal_ctx_t *ctx) {
    const ozaki_complex64_t z_one = {1.0, 0.0};
    const ozaki_complex64_t z_zero = {0.0, 0.0};
    const ozaki_complex64_t z_a = {0.3, -0.7};
    const ozaki_complex64_t z_b = {-0.4, 0.2};

    unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
    unsetenv("OZAKI_FASTMM_BLOCK_DIM");

    /* ------------------------------------------------------------------------
     * 1. Tier 1 — Budget-aware automatic Winograd Fusion #1 (Zero A_mod/B_mod)
     * ------------------------------------------------------------------------ */
    {
        const int real_s[2] = {14, 16};
        for (int si = 0; si < 2; ++si) {
            const int s = real_s[si];
            ozaki_smirnov_info_t base_info = {0}, t1_info = {0};
            unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
            if (run_dgemm_memcap_check(ctx, 768, 768, 768, 768, 768, 768,
                                       1.0, 0.0, s, 1, OZAKI_FASTMM_ALGO_AUTO, &base_info) != 0) {
                return -1;
            }
            /* Pick cap strictly below unblocked (~29-33 MiB) and above Tier 1 (~11-18 MiB) */
            const int cap_mb = (s == 14) ? 14 : 15;
            char cap_str[16];
            snprintf(cap_str, sizeof(cap_str), "%d", cap_mb);
            setenv("OZAKI_FASTMM_MEM_CAP_MB", cap_str, 1);
            if (run_dgemm_memcap_check(ctx, 768, 768, 768, 768, 768, 768,
                                       -1.0, 1.0, s, 1, OZAKI_FASTMM_ALGO_AUTO, &t1_info) != 0) {
                unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
                return -1;
            }
            unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
            const uint64_t cap_bytes = (uint64_t)cap_mb << 20;
            if (t1_info.algo_used != OZAKI_FASTMM_ALGO_WINOGRAD ||
                t1_info.tensor_rank != 7 ||
                t1_info.winograd_slices_used != s ||
                t1_info.total_workspace_bytes > cap_bytes ||
                t1_info.total_workspace_bytes >= base_info.total_workspace_bytes) {
                fprintf(stderr,
                        "FAIL Tier 1 Real s=%d: algo=%d rank=%d ws=%llu cap=%llu base=%llu\n",
                        s, t1_info.algo_used, t1_info.tensor_rank,
                        (unsigned long long)t1_info.total_workspace_bytes,
                        (unsigned long long)cap_bytes,
                        (unsigned long long)base_info.total_workspace_bytes);
                return -1;
            }
        }

        const int z_s[2] = {15, 18};
        for (int si = 0; si < 2; ++si) {
            const int s = z_s[si];
            ozaki_smirnov_info_t base_info = {0}, t1_info = {0};
            unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
            if (run_zgemm_memcap_check(ctx, 768, 768, 768, 768, 768, 768,
                                       z_one, z_zero, s, 1, OZAKI_FASTMM_ALGO_AUTO, &base_info) != 0) {
                return -1;
            }
            const int cap_mb = (s == 15) ? 28 : 34;
            char cap_str[16];
            snprintf(cap_str, sizeof(cap_str), "%d", cap_mb);
            setenv("OZAKI_FASTMM_MEM_CAP_MB", cap_str, 1);
            if (run_zgemm_memcap_check(ctx, 768, 768, 768, 768, 768, 768,
                                       z_a, z_b, s, 1, OZAKI_FASTMM_ALGO_AUTO, &t1_info) != 0) {
                unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
                return -1;
            }
            unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
            const uint64_t cap_bytes = (uint64_t)cap_mb << 20;
            if (t1_info.algo_used != OZAKI_FASTMM_ALGO_WINOGRAD ||
                t1_info.tensor_rank != 7 ||
                t1_info.winograd_slices_used != 2 * s ||
                t1_info.total_workspace_bytes > cap_bytes ||
                t1_info.total_workspace_bytes >= base_info.total_workspace_bytes) {
                fprintf(stderr,
                        "FAIL Tier 1 Z2M s=%d: algo=%d rank=%d ws=%llu cap=%llu base=%llu\n",
                        s, t1_info.algo_used, t1_info.tensor_rank,
                        (unsigned long long)t1_info.total_workspace_bytes,
                        (unsigned long long)cap_bytes,
                        (unsigned long long)base_info.total_workspace_bytes);
                return -1;
            }
        }
        printf("[PASS] Memcap Tier 1 (Auto Winograd Fusion #1, Real s=14/16 & Z2M s=15/18) 0 diffs & ws <= cap\n");
    }

    /* ------------------------------------------------------------------------
     * 2. Tier 2 — Outer 3D Modular Blocking + Inner Winograd Fusion #1
     *    (explicit OZAKI_FASTMM_BLOCK_DIM=256 AND automatic tight cap!)
     * ------------------------------------------------------------------------ */
    {
        setenv("OZAKI_FASTMM_BLOCK_DIM", "256", 1);
        unsetenv("OZAKI_FASTMM_MEM_CAP_MB");

        /* 2a. Square 512^3 & 768^3 (2 and 3 K-accumulation tiles, including m_0=256!)
         * across NoCopy AND staged inputs, alpha/beta combos, and s={14,16,18,20} */
        const double ab_pairs[3][2] = {{1.0, 0.0}, {-1.0, 1.0}, {0.1, 0.3}};
        const int real_s_list[4] = {14, 16, 18, 20};
        for (int aligned = 0; aligned <= 1; ++aligned) {
            for (int abi = 0; abi < 3; ++abi) {
                ozaki_smirnov_info_t info = {0};
                if (run_dgemm_memcap_check(ctx, 512, 512, 512, 512, 512, 512,
                                           ab_pairs[abi][0], ab_pairs[abi][1], 16, aligned,
                                           OZAKI_FASTMM_ALGO_AUTO, &info) != 0 ||
                    info.algo_used != OZAKI_FASTMM_ALGO_WINOGRAD ||
                    info.tensor_rank != 7) {
                    unsetenv("OZAKI_FASTMM_BLOCK_DIM");
                    return -1;
                }
            }
        }
        for (int si = 0; si < 4; ++si) {
            ozaki_smirnov_info_t info = {0};
            if (run_dgemm_memcap_check(ctx, 768, 768, 768, 768, 768, 768,
                                       0.1, 0.3, real_s_list[si], 1,
                                       OZAKI_FASTMM_ALGO_AUTO, &info) != 0 ||
                info.algo_used != OZAKI_FASTMM_ALGO_WINOGRAD) {
                unsetenv("OZAKI_FASTMM_BLOCK_DIM");
                return -1;
            }
        }

        /* 2b. Unaligned (579x613x541, padded odd lda/ldb/ldc), rectangular (1024x384x640),
         * and 1-element tail (257x257x257) */
        const int t2_shapes[][6] = {
            {257,  257, 257, 261, 263, 265},
            {579,  613, 541, 555, 627, 631},
            {1024, 384, 640, 653, 397, 401},
        };
        for (size_t i = 0; i < sizeof(t2_shapes) / sizeof(t2_shapes[0]); ++i) {
            for (int aligned = 0; aligned <= 1; ++aligned) {
                if (run_dgemm_memcap_check(ctx, t2_shapes[i][0], t2_shapes[i][1], t2_shapes[i][2],
                                           t2_shapes[i][3], t2_shapes[i][4], t2_shapes[i][5],
                                           1.0, 0.0, 14, aligned, OZAKI_FASTMM_ALGO_AUTO, NULL) != 0 ||
                    run_dgemm_memcap_check(ctx, t2_shapes[i][0], t2_shapes[i][1], t2_shapes[i][2],
                                           t2_shapes[i][3], t2_shapes[i][4], t2_shapes[i][5],
                                           0.1, 0.3, 16, aligned, OZAKI_FASTMM_ALGO_WINOGRAD, NULL) != 0) {
                    unsetenv("OZAKI_FASTMM_BLOCK_DIM");
                    return -1;
                }
            }
        }

        /* 2c. Complex 2M Tier 2 across 512^3, 768^3, unaligned 579x613x541, rectangular 1024x384x640,
         * 1-element tail 257^3, NoCopy & staged, s={15,18,20} */
        const int z_s_list[3] = {15, 18, 20};
        for (int si = 0; si < 3; ++si) {
            ozaki_smirnov_info_t info = {0};
            if (run_zgemm_memcap_check(ctx, 512, 512, 512, 512, 512, 512,
                                       z_a, z_b, z_s_list[si], si & 1,
                                       OZAKI_FASTMM_ALGO_AUTO, &info) != 0 ||
                info.algo_used != OZAKI_FASTMM_ALGO_WINOGRAD ||
                info.tensor_rank != 7) {
                unsetenv("OZAKI_FASTMM_BLOCK_DIM");
                return -1;
            }
        }
        if (run_zgemm_memcap_check(ctx, 768, 768, 768, 768, 768, 768,
                                   z_one, z_zero, 18, 1, OZAKI_FASTMM_ALGO_AUTO, NULL) != 0 ||
            run_zgemm_memcap_check(ctx, 257, 257, 257, 261, 263, 265,
                                   z_a, z_b, 18, 0, OZAKI_FASTMM_ALGO_AUTO, NULL) != 0 ||
            run_zgemm_memcap_check(ctx, 579, 613, 541, 555, 627, 631,
                                   z_a, z_b, 18, 0, OZAKI_FASTMM_ALGO_AUTO, NULL) != 0 ||
            run_zgemm_memcap_check(ctx, 1024, 384, 640, 653, 397, 401,
                                   z_one, z_zero, 15, 1, OZAKI_FASTMM_ALGO_WINOGRAD, NULL) != 0) {
            unsetenv("OZAKI_FASTMM_BLOCK_DIM");
            return -1;
        }
        unsetenv("OZAKI_FASTMM_BLOCK_DIM");

        /* 2d. Automatic Tier 2 trigger purely via tight OZAKI_FASTMM_MEM_CAP_MB (where full C_rem > cap!)
         * 768^3 Real s=16 full C_rem = 9.0 MiB -> cap=6 MiB forces Tier 2!
         * 768^3 Z2M s=18 full C_rem = 20.25 MiB -> cap=10 MiB forces Tier 2! */
        {
            ozaki_smirnov_info_t t2_real = {0}, t2_z2m = {0};
            setenv("OZAKI_FASTMM_MEM_CAP_MB", "6", 1);
            if (run_dgemm_memcap_check(ctx, 768, 768, 768, 768, 768, 768,
                                       -1.0, 1.0, 16, 1, OZAKI_FASTMM_ALGO_AUTO, &t2_real) != 0 ||
                t2_real.algo_used != OZAKI_FASTMM_ALGO_WINOGRAD ||
                t2_real.total_workspace_bytes > (6ULL << 20)) {
                fprintf(stderr, "FAIL auto Tier 2 Real cap=6MiB: algo=%d ws=%llu\n",
                        t2_real.algo_used, (unsigned long long)t2_real.total_workspace_bytes);
                unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
                return -1;
            }
            setenv("OZAKI_FASTMM_MEM_CAP_MB", "10", 1);
            if (run_zgemm_memcap_check(ctx, 768, 768, 768, 768, 768, 768,
                                       z_a, z_b, 18, 1, OZAKI_FASTMM_ALGO_AUTO, &t2_z2m) != 0 ||
                t2_z2m.algo_used != OZAKI_FASTMM_ALGO_WINOGRAD ||
                t2_z2m.total_workspace_bytes > (10ULL << 20)) {
                fprintf(stderr, "FAIL auto Tier 2 Z2M cap=10MiB: algo=%d ws=%llu\n",
                        t2_z2m.algo_used, (unsigned long long)t2_z2m.total_workspace_bytes);
                unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
                return -1;
            }
            unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
        }
        printf("[PASS] Memcap Tier 2 (3D outer-blocked Winograd Fusion #1, Real & Z2M, aligned/staged/rect/tail) 0 diffs\n");
    }

    /* ------------------------------------------------------------------------
     * 3. Pre-write non-finite contract & beta=0 NaN-C in Tier 2 (NoCopy + staged)
     * ------------------------------------------------------------------------ */
    if (test_tier2_nonfinite_contract(ctx, 0) != 0 ||
        test_tier2_nonfinite_contract(ctx, 1) != 0) {
        return -1;
    }
    printf("[PASS] Memcap Tier 2 pre-write non-finite & beta=0 NaN-C contracts (NoCopy & staged, Real & Z2M)\n");

    /* ------------------------------------------------------------------------
     * 4. Tier 1C — Safety net fallback to standard 3D-blocked DGEMM/ZGEMM
     *    under ultra-tight cap (1 MiB) for AUTO; explicit algos return -2!
     * ------------------------------------------------------------------------ */
    {
        setenv("OZAKI_FASTMM_MEM_CAP_MB", "1", 1);
        unsetenv("OZAKI_FASTMM_BLOCK_DIM");

        ozaki_smirnov_info_t r_fb = {0}, z_fb = {0};
        if (run_dgemm_memcap_check(ctx, 512, 512, 512, 512, 512, 512,
                                   -1.0, 1.0, 16, 1, OZAKI_FASTMM_ALGO_AUTO, &r_fb) != 0 ||
            r_fb.algo_used != OZAKI_FASTMM_ALGO_AUTO ||
            r_fb.tensor_rank != 0 ||
            r_fb.standard_slices_used != 16 ||
            r_fb.total_workspace_bytes > (1ULL << 20)) {
            fprintf(stderr, "FAIL Tier 1C Real fallback: algo=%d rank=%d std=%d ws=%llu\n",
                    r_fb.algo_used, r_fb.tensor_rank, r_fb.standard_slices_used,
                    (unsigned long long)r_fb.total_workspace_bytes);
            unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
            return -1;
        }
        if (run_zgemm_memcap_check(ctx, 512, 512, 512, 512, 512, 512,
                                   z_a, z_b, 18, 1, OZAKI_FASTMM_ALGO_AUTO, &z_fb) != 0 ||
            z_fb.algo_used != OZAKI_FASTMM_ALGO_AUTO ||
            z_fb.tensor_rank != 0 ||
            z_fb.standard_slices_used != 36 ||
            z_fb.total_workspace_bytes > (1ULL << 20)) {
            fprintf(stderr, "FAIL Tier 1C Z2M fallback: algo=%d rank=%d std=%d ws=%llu\n",
                    z_fb.algo_used, z_fb.tensor_rank, z_fb.standard_slices_used,
                    (unsigned long long)z_fb.total_workspace_bytes);
            unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
            return -1;
        }

        /* Explicit WINOGRAD / SMIRNOV / WINO_SMIRNOV under 1 MiB cap MUST return -2 leaving C untouched */
        const int N = 512;
        const size_t n_elems = (size_t)N * (size_t)N;
        double *A = (double *)malloc(n_elems * sizeof(double));
        double *B = (double *)malloc(n_elems * sizeof(double));
        double *C = (double *)malloc(n_elems * sizeof(double));
        double *C_orig = (double *)malloc(n_elems * sizeof(double));
        ozaki_complex64_t *ZA = (ozaki_complex64_t *)malloc(n_elems * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *ZB = (ozaki_complex64_t *)malloc(n_elems * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *ZC = (ozaki_complex64_t *)malloc(n_elems * sizeof(ozaki_complex64_t));
        ozaki_complex64_t *ZC_orig = (ozaki_complex64_t *)malloc(n_elems * sizeof(ozaki_complex64_t));
        int fb_fail = 0;
        if (!A || !B || !C || !C_orig || !ZA || !ZB || !ZC || !ZC_orig) {
            fb_fail = 1;
        } else {
            fill_f64_mat(A, N, N, N);
            fill_f64_mat(B, N, N, N);
            fill_f64_mat(C_orig, N, N, N);
            fill_z64_mat(ZA, N, N, N);
            fill_z64_mat(ZB, N, N, N);
            fill_z64_mat(ZC_orig, N, N, N);
            const ozaki_fastmm_algo_t expl[3] = {
                OZAKI_FASTMM_ALGO_WINOGRAD,
                OZAKI_FASTMM_ALGO_SMIRNOV,
                OZAKI_FASTMM_ALGO_WINO_SMIRNOV
            };
            for (int ei = 0; ei < 3; ++ei) {
                memcpy(C, C_orig, n_elems * sizeof(double));
                const int rc_r = ozaki_metal_dgemm_fastmm(
                    ctx, N, N, N, 1.0, A, N, B, N, 0.0, C, N, 16, expl[ei], NULL);
                if (rc_r != -2 || memcmp(C, C_orig, n_elems * sizeof(double)) != 0) {
                    fprintf(stderr, "FAIL explicit algo=%d Real under 1 MiB cap: rc=%d\n",
                            (int)expl[ei], rc_r);
                    fb_fail = 1;
                    break;
                }
                memcpy(ZC, ZC_orig, n_elems * sizeof(ozaki_complex64_t));
                const int rc_z = ozaki_metal_zgemm_2m_fastmm(
                    ctx, N, N, N, z_one, ZA, N, ZB, N, z_zero, ZC, N, 18, expl[ei], NULL);
                if (rc_z != -2 || memcmp(ZC, ZC_orig, n_elems * sizeof(ozaki_complex64_t)) != 0) {
                    fprintf(stderr, "FAIL explicit algo=%d Z2M under 1 MiB cap: rc=%d\n",
                            (int)expl[ei], rc_z);
                    fb_fail = 1;
                    break;
                }
            }
            /* AUTO non-finite under Tier 1C fallback MUST still return -1 leaving C untouched */
            if (!fb_fail) {
                memcpy(C, C_orig, n_elems * sizeof(double));
                A[n_elems - 1] = NAN;
                const int rc_nf = ozaki_metal_dgemm_fastmm(
                    ctx, N, N, N, 1.0, A, N, B, N, 0.0, C, N, 16, OZAKI_FASTMM_ALGO_AUTO, NULL);
                if (rc_nf != -1 || memcmp(C, C_orig, n_elems * sizeof(double)) != 0) {
                    fprintf(stderr, "FAIL Tier 1C AUTO non-finite Real: rc=%d\n", rc_nf);
                    fb_fail = 1;
                }
            }
        }
        unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
        free(A); free(B); free(C); free(C_orig);
        free(ZA); free(ZB); free(ZC); free(ZC_orig);
        if (fb_fail) return -1;
        printf("[PASS] Memcap Tier 1C (AUTO standard 3D-blocked fallback 0 diffs; explicit algos return -2 cleanly)\n");
    }

    /* ------------------------------------------------------------------------
     * 5. Performance profile no-regression check (Level 0 plan unchanged!)
     * ------------------------------------------------------------------------ */
    {
        char err[256] = {0};
        ozaki_metal_ctx_t *pctx = ozaki_metal_create_with_resource_profile(
            OZAKI_METAL_TILE_AUTO, "performance", err, sizeof(err));
        if (!pctx) {
            fprintf(stderr, "FAIL create performance ctx: %s\n", err);
            return -1;
        }
        unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
        unsetenv("OZAKI_FASTMM_BLOCK_DIM");
        const ozaki_fastmm_algo_t algos[4] = {
            OZAKI_FASTMM_ALGO_AUTO,
            OZAKI_FASTMM_ALGO_WINOGRAD,
            OZAKI_FASTMM_ALGO_SMIRNOV,
            OZAKI_FASTMM_ALGO_WINO_SMIRNOV
        };
        int pfail = 0;
        for (int ai = 0; ai < 4; ++ai) {
            if (test_dgemm_case_algo(pctx, 512, 512, 512, 512, 512, 512,
                                     1.0, 0.0, 16, 1, algos[ai]) != 0 ||
                test_zgemm_case_algo(pctx, 512, 512, 512, 512, 512, 512,
                                     z_one, z_zero, 18, algos[ai]) != 0) {
                pfail = 1;
                break;
            }
        }
        ozaki_smirnov_trim_workspace(pctx);
        ozaki_metal_destroy(pctx);
        if (pfail) return -1;
        printf("[PASS] Performance profile Level 0 plan & scratch estimate 100%% unchanged\n");
    }

    /* ------------------------------------------------------------------------
     * 6. Audit P1-1 / P1-2 / P1-3 / P2-1 / P2-4 Regressions
     * ------------------------------------------------------------------------ */
    {
        char err[256] = {0};
        ozaki_metal_ctx_t *bctx = ozaki_metal_create_with_resource_profile(
            OZAKI_METAL_TILE_AUTO, "balanced", err, sizeof(err));
        if (!bctx) {
            fprintf(stderr, "FAIL create balanced ctx for audit regressions: %s\n", err);
            return -1;
        }

        unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
        unsetenv("OZAKI_FASTMM_BLOCK_DIM");
        unsetenv("OZAKI_WINO_FUSED");

        /* P1-1: Repeated calls with oversized cached slots must NEVER cause false -2 OOM */
        {
            const int real_seq[][4] = {
                {256, 64, 64, 5},
                {128, 512, 128, 3},
                {192, 512, 64, 3},
                {256, 64, 64, 5},
                {128, 512, 128, 3},
                {256, 64, 512, 1},
                {64, 256, 64, 1},
            };
            for (size_t i = 0; i < sizeof(real_seq) / sizeof(real_seq[0]); ++i) {
                char cap_buf[16];
                snprintf(cap_buf, sizeof(cap_buf), "%d", real_seq[i][3]);
                setenv("OZAKI_FASTMM_MEM_CAP_MB", cap_buf, 1);
                ozaki_smirnov_info_t info = {0};
                if (run_dgemm_memcap_check(bctx, real_seq[i][0], real_seq[i][1], real_seq[i][2],
                                           real_seq[i][2], real_seq[i][1], real_seq[i][1],
                                           1.0, 0.0, 16, 1, OZAKI_FASTMM_ALGO_WINOGRAD, &info) != 0 ||
                    info.total_workspace_bytes > ((uint64_t)real_seq[i][3] << 20)) {
                    fprintf(stderr, "FAIL P1-1 Real step %zu (%dx%dx%d cap=%d): ws=%llu\n",
                            i, real_seq[i][0], real_seq[i][1], real_seq[i][2], real_seq[i][3],
                            (unsigned long long)info.total_workspace_bytes);
                    unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
                    ozaki_metal_destroy(bctx);
                    return -1;
                }
            }
            const int z_seq[][4] = {
                {256, 64, 64, 6},
                {64, 256, 128, 4},
                {256, 64, 64, 6},
                {64, 256, 128, 4},
            };
            for (size_t i = 0; i < sizeof(z_seq) / sizeof(z_seq[0]); ++i) {
                char cap_buf[16];
                snprintf(cap_buf, sizeof(cap_buf), "%d", z_seq[i][3]);
                setenv("OZAKI_FASTMM_MEM_CAP_MB", cap_buf, 1);
                ozaki_smirnov_info_t info = {0};
                if (run_zgemm_memcap_check(bctx, z_seq[i][0], z_seq[i][1], z_seq[i][2],
                                           z_seq[i][2], z_seq[i][1], z_seq[i][1],
                                           z_one, z_zero, 18, 1, OZAKI_FASTMM_ALGO_WINOGRAD, &info) != 0 ||
                    info.total_workspace_bytes > ((uint64_t)z_seq[i][3] << 20)) {
                    fprintf(stderr, "FAIL P1-1 Z2M step %zu (%dx%dx%d cap=%d): ws=%llu\n",
                            i, z_seq[i][0], z_seq[i][1], z_seq[i][2], z_seq[i][3],
                            (unsigned long long)info.total_workspace_bytes);
                    unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
                    ozaki_metal_destroy(bctx);
                    return -1;
                }
            }
            unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
        }

        /* P1-2: Live workspace (including GPU scaling + 32 KiB counters) <= cap under balanced & background */
        {
            const char *profiles[2] = {"balanced", "background"};
            for (int pi = 0; pi < 2; ++pi) {
                ozaki_metal_ctx_t *pctx = ozaki_metal_create_with_resource_profile(
                    OZAKI_METAL_TILE_AUTO, profiles[pi], err, sizeof(err));
                if (!pctx) {
                    fprintf(stderr, "FAIL P1-2 create %s ctx: %s\n", profiles[pi], err);
                    ozaki_metal_destroy(bctx);
                    return -1;
                }
                ozaki_smirnov_trim_workspace(pctx);
                setenv("OZAKI_FASTMM_MEM_CAP_MB", "5", 1);
                if (run_dgemm_memcap_check(pctx, 256, 64, 64, 64, 64, 64,
                                           1.0, 0.0, 16, 1, OZAKI_FASTMM_ALGO_WINOGRAD, NULL) != 0) {
                    unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
                    ozaki_metal_destroy(pctx);
                    ozaki_metal_destroy(bctx);
                    return -1;
                }
                ozaki_smirnov_info_t info = {0};
                setenv("OZAKI_FASTMM_MEM_CAP_MB", "3", 1);
                if (run_dgemm_memcap_check(pctx, 64, 608, 128, 128, 608, 608,
                                           1.0, 1.0, 16, 1, OZAKI_FASTMM_ALGO_WINOGRAD, &info) != 0 ||
                    info.total_workspace_bytes > (3ULL << 20) ||
                    ozaki_smirnov_cached_workspace_bytes_for_test() > (3ULL << 20)) {
                    fprintf(stderr, "FAIL P1-2 %s: peak=%llu cached=%llu cap=%llu\n",
                            profiles[pi], (unsigned long long)info.total_workspace_bytes,
                            (unsigned long long)ozaki_smirnov_cached_workspace_bytes_for_test(),
                            (unsigned long long)(3ULL << 20));
                    unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
                    ozaki_metal_destroy(pctx);
                    ozaki_metal_destroy(bctx);
                    return -1;
                }
                unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
                ozaki_smirnov_trim_workspace(pctx);
                ozaki_metal_destroy(pctx);
            }
        }

        /* P1-3: Direct budgeted DGEMM/ZGEMM (feasible 1 MiB + infeasible 64 KiB) & Tier 1C infeasible -2 */
        {
            const int N = 512;
            const size_t n_elems = (size_t)N * (size_t)N;
            const size_t ps = 16384;
            const size_t rb = ((n_elems * sizeof(double) + ps - 1) / ps) * ps;
            const size_t zb = ((n_elems * sizeof(ozaki_complex64_t) + ps - 1) / ps) * ps;
            int p13_fail = 0;

            for (int aligned = 0; aligned <= 1 && !p13_fail; ++aligned) {
                double *A_raw = NULL, *B_raw = NULL, *C_ref_raw = NULL, *C_got_raw = NULL, *C_orig_raw = NULL;
                ozaki_complex64_t *ZA_raw = NULL, *ZB_raw = NULL, *ZC_ref_raw = NULL, *ZC_got_raw = NULL, *ZC_orig_raw = NULL;
                double *A = NULL, *B = NULL, *C_ref = NULL, *C_got = NULL, *C_orig = NULL;
                ozaki_complex64_t *ZA = NULL, *ZB = NULL, *ZC_ref = NULL, *ZC_got = NULL, *ZC_orig = NULL;
                if (aligned) {
                    if (posix_memalign((void **)&A_raw, ps, rb) != 0 ||
                        posix_memalign((void **)&B_raw, ps, rb) != 0 ||
                        posix_memalign((void **)&C_ref_raw, ps, rb) != 0 ||
                        posix_memalign((void **)&C_got_raw, ps, rb) != 0 ||
                        posix_memalign((void **)&C_orig_raw, ps, rb) != 0 ||
                        posix_memalign((void **)&ZA_raw, ps, zb) != 0 ||
                        posix_memalign((void **)&ZB_raw, ps, zb) != 0 ||
                        posix_memalign((void **)&ZC_ref_raw, ps, zb) != 0 ||
                        posix_memalign((void **)&ZC_got_raw, ps, zb) != 0 ||
                        posix_memalign((void **)&ZC_orig_raw, ps, zb) != 0) {
                        p13_fail = 1;
                    } else {
                        A = A_raw; B = B_raw; C_ref = C_ref_raw; C_got = C_got_raw; C_orig = C_orig_raw;
                        ZA = ZA_raw; ZB = ZB_raw; ZC_ref = ZC_ref_raw; ZC_got = ZC_got_raw; ZC_orig = ZC_orig_raw;
                    }
                } else {
                    /* Offset by +1 element so large macOS vm_allocate buffers stay strictly non-NoCopy */
                    A_raw = (double *)malloc(rb + sizeof(double));
                    B_raw = (double *)malloc(rb + sizeof(double));
                    C_ref_raw = (double *)malloc(rb + sizeof(double));
                    C_got_raw = (double *)malloc(rb + sizeof(double));
                    C_orig_raw = (double *)malloc(rb + sizeof(double));
                    ZA_raw = (ozaki_complex64_t *)malloc(zb + sizeof(ozaki_complex64_t));
                    ZB_raw = (ozaki_complex64_t *)malloc(zb + sizeof(ozaki_complex64_t));
                    ZC_ref_raw = (ozaki_complex64_t *)malloc(zb + sizeof(ozaki_complex64_t));
                    ZC_got_raw = (ozaki_complex64_t *)malloc(zb + sizeof(ozaki_complex64_t));
                    ZC_orig_raw = (ozaki_complex64_t *)malloc(zb + sizeof(ozaki_complex64_t));
                    if (!A_raw || !B_raw || !C_ref_raw || !C_got_raw || !C_orig_raw ||
                        !ZA_raw || !ZB_raw || !ZC_ref_raw || !ZC_got_raw || !ZC_orig_raw) {
                        p13_fail = 1;
                    } else {
                        A = A_raw + 1; B = B_raw + 1;
                        C_ref = C_ref_raw + 1; C_got = C_got_raw + 1; C_orig = C_orig_raw + 1;
                        ZA = ZA_raw + 1; ZB = ZB_raw + 1;
                        ZC_ref = ZC_ref_raw + 1; ZC_got = ZC_got_raw + 1; ZC_orig = ZC_orig_raw + 1;
                    }
                }
                if (!p13_fail) {
                    fill_f64_mat(A, N, N, N);
                    fill_f64_mat(B, N, N, N);
                    fill_f64_mat(C_orig, N, N, N);
                    memcpy(C_ref, C_orig, n_elems * sizeof(double));
                    memcpy(C_got, C_orig, n_elems * sizeof(double));

                    ozaki_metal_gemm_options_t dopts;
                    ozaki_metal_gemm_options_init(&dopts);
                    dopts.s = 16;
                    dopts.scale_mode = OZAKI_SCALE_FAST;
                    dopts.crt_mode = OZAKI_CRT_LIMB16;
                    dopts.backend = OZAKI_BACKEND_METAL;
                    ozaki_metal_gemm_info_t dinfo = {};
                    const int rc_ref = ozaki_metal_dgemm_blas(
                        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        N, N, N, -1.0, A, N, B, N, 1.0, C_ref, N, &dopts, NULL);
                    const int rc_bud = ozaki_metal_dgemm_blas_budgeted(
                        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        N, N, N, -1.0, A, N, B, N, 1.0, C_got, N, &dopts, 1ULL << 20, &dinfo);
                    const uint64_t d_peak = (dinfo.profile.workspace_bytes > dinfo.profile.workspace_reserved_bytes)
                        ? dinfo.profile.workspace_bytes : dinfo.profile.workspace_reserved_bytes;
                    size_t d_diffs = 0;
                    if (rc_ref != 0 || rc_bud != 0 || d_peak > (1ULL << 20) ||
                        compare_f64_exact(C_ref, C_got, N, N, N, &d_diffs) != 0) {
                        fprintf(stderr, "FAIL P1-3 budgeted DGEMM (aligned=%d): rc=%d/%d peak=%llu diffs=%zu\n",
                                aligned, rc_ref, rc_bud, (unsigned long long)d_peak, d_diffs);
                        p13_fail = 1;
                    }
                    if (!p13_fail) {
                        memcpy(C_got, C_orig, n_elems * sizeof(double));
                        const int rc_oom = ozaki_metal_dgemm_blas_budgeted(
                            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            N, N, N, -1.0, A, N, B, N, 1.0, C_got, N, &dopts, 32ULL << 10, NULL);
                        if (rc_oom != -2 || memcmp(C_got, C_orig, n_elems * sizeof(double)) != 0) {
                            fprintf(stderr, "FAIL P1-3 infeasible budgeted DGEMM (aligned=%d): rc=%d\n",
                                    aligned, rc_oom);
                            p13_fail = 1;
                        }
                    }

                    if (!p13_fail) {
                        fill_z64_mat(ZA, N, N, N);
                        fill_z64_mat(ZB, N, N, N);
                        fill_z64_mat(ZC_orig, N, N, N);
                        memcpy(ZC_ref, ZC_orig, n_elems * sizeof(ozaki_complex64_t));
                        memcpy(ZC_got, ZC_orig, n_elems * sizeof(ozaki_complex64_t));

                        ozaki_metal_zgemm_options_t zopts;
                        ozaki_zgemm_options_init(&zopts);
                        zopts.s = 18;
                        zopts.scale_mode = OZAKI_SCALE_FAST;
                        zopts.crt_mode = OZAKI_CRT_LIMB16;
                        zopts.backend = OZAKI_BACKEND_METAL;
                        zopts.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
                        zopts.imbalance_delta_bits = 0;
                        ozaki_metal_zgemm_info_t zinfo = {};
                        const int zrc_ref = ozaki_metal_zgemm_blas(
                            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            N, N, N, z_a, ZA, N, ZB, N, z_b, ZC_ref, N, &zopts, NULL);
                        const int zrc_bud = ozaki_metal_zgemm_blas_budgeted(
                            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            N, N, N, z_a, ZA, N, ZB, N, z_b, ZC_got, N, &zopts, 1ULL << 20, &zinfo);
                        const uint64_t z_peak = (zinfo.profile.workspace_bytes > zinfo.profile.workspace_reserved_bytes)
                            ? zinfo.profile.workspace_bytes : zinfo.profile.workspace_reserved_bytes;
                        size_t z_diffs = 0;
                        if (zrc_ref != 0 || zrc_bud != 0 || z_peak > (1ULL << 20) ||
                            compare_z64_exact(ZC_ref, ZC_got, N, N, N, &z_diffs) != 0) {
                            fprintf(stderr, "FAIL P1-3 budgeted ZGEMM (aligned=%d): rc=%d/%d peak=%llu diffs=%zu\n",
                                    aligned, zrc_ref, zrc_bud, (unsigned long long)z_peak, z_diffs);
                            p13_fail = 1;
                        }
                    }
                    if (!p13_fail) {
                        memcpy(ZC_got, ZC_orig, n_elems * sizeof(ozaki_complex64_t));
                        ozaki_metal_zgemm_options_t zopts;
                        ozaki_zgemm_options_init(&zopts);
                        zopts.s = 18;
                        zopts.scale_mode = OZAKI_SCALE_FAST;
                        zopts.crt_mode = OZAKI_CRT_LIMB16;
                        zopts.backend = OZAKI_BACKEND_METAL;
                        zopts.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
                        zopts.imbalance_delta_bits = 0;
                        const int zrc_oom = ozaki_metal_zgemm_blas_budgeted(
                            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            N, N, N, z_a, ZA, N, ZB, N, z_b, ZC_got, N, &zopts, 32ULL << 10, NULL);
                        if (zrc_oom != -2 || memcmp(ZC_got, ZC_orig, n_elems * sizeof(ozaki_complex64_t)) != 0) {
                            fprintf(stderr, "FAIL P1-3 infeasible budgeted ZGEMM (aligned=%d): rc=%d\n",
                                    aligned, zrc_oom);
                            p13_fail = 1;
                        }
                    }
                }
                free(A_raw); free(B_raw); free(C_ref_raw); free(C_got_raw); free(C_orig_raw);
                free(ZA_raw); free(ZB_raw); free(ZC_ref_raw); free(ZC_got_raw); free(ZC_orig_raw);
            }

            /* Tier 1C AUTO end-to-end infeasible cap (M=262144 -> buf_mu alone = 1 MiB) */
            if (!p13_fail) {
                const int tall_m = 262144, tiny_n = 4, tiny_k = 4;
                double *ta = (double *)malloc((size_t)tall_m * tiny_k * sizeof(double));
                double *tb = (double *)malloc((size_t)tiny_k * tiny_n * sizeof(double));
                double *tc = (double *)malloc((size_t)tall_m * tiny_n * sizeof(double));
                double *tc_orig = (double *)malloc((size_t)tall_m * tiny_n * sizeof(double));
                ozaki_complex64_t *zta = (ozaki_complex64_t *)malloc((size_t)tall_m * tiny_k * sizeof(*zta));
                ozaki_complex64_t *ztb = (ozaki_complex64_t *)malloc((size_t)tiny_k * tiny_n * sizeof(*ztb));
                ozaki_complex64_t *ztc = (ozaki_complex64_t *)malloc((size_t)tall_m * tiny_n * sizeof(*ztc));
                ozaki_complex64_t *ztc_orig = (ozaki_complex64_t *)malloc((size_t)tall_m * tiny_n * sizeof(*ztc_orig));
                if (!ta || !tb || !tc || !tc_orig || !zta || !ztb || !ztc || !ztc_orig) {
                    p13_fail = 1;
                } else {
                    for (size_t i = 0; i < (size_t)tall_m * tiny_k; ++i) {
                        ta[i] = 0.25;
                        zta[i] = (ozaki_complex64_t){0.25, -0.125};
                    }
                    for (size_t i = 0; i < (size_t)tiny_k * tiny_n; ++i) {
                        tb[i] = -0.5;
                        ztb[i] = (ozaki_complex64_t){-0.5, 0.25};
                    }
                    for (size_t i = 0; i < (size_t)tall_m * tiny_n; ++i) {
                        tc[i] = tc_orig[i] = 1.75;
                        ztc[i] = ztc_orig[i] = (ozaki_complex64_t){1.75, -0.5};
                    }
                    setenv("OZAKI_FASTMM_MEM_CAP_MB", "1", 1);
                    const int r_oom = ozaki_metal_dgemm_fastmm(
                        bctx, tall_m, tiny_n, tiny_k, 1.0, ta, tiny_k, tb, tiny_n, 1.0,
                        tc, tiny_n, 16, OZAKI_FASTMM_ALGO_AUTO, NULL);
                    const int z_oom = ozaki_metal_zgemm_2m_fastmm(
                        bctx, tall_m, tiny_n, tiny_k, z_one, zta, tiny_k, ztb, tiny_n, z_one,
                        ztc, tiny_n, 18, OZAKI_FASTMM_ALGO_AUTO, NULL);
                    unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
                    if (r_oom != -2 || memcmp(tc, tc_orig, (size_t)tall_m * tiny_n * sizeof(double)) != 0 ||
                        z_oom != -2 || memcmp(ztc, ztc_orig, (size_t)tall_m * tiny_n * sizeof(*ztc)) != 0) {
                        fprintf(stderr, "FAIL P1-3 Tier 1C AUTO infeasible -2: r_rc=%d z_rc=%d\n", r_oom, z_oom);
                        p13_fail = 1;
                    }
                }
                free(ta); free(tb); free(tc); free(tc_orig);
                free(zta); free(ztb); free(ztc); free(ztc_orig);
            }

            /* P1-A: Tier 1C sequential d -> z -> d cross-pool retention must stay <= 1 MiB */
            if (!p13_fail) {
                const int N = 512;
                const size_t n_elems = (size_t)N * (size_t)N;
                const uint64_t cap = 1ULL << 20;
                double *da = (double *)malloc((n_elems + 1) * sizeof(double));
                double *db = (double *)malloc((n_elems + 1) * sizeof(double));
                double *dc = (double *)malloc((n_elems + 1) * sizeof(double));
                ozaki_complex64_t *za = (ozaki_complex64_t *)malloc((n_elems + 1) * sizeof(*za));
                ozaki_complex64_t *zb = (ozaki_complex64_t *)malloc((n_elems + 1) * sizeof(*zb));
                ozaki_complex64_t *zc = (ozaki_complex64_t *)malloc((n_elems + 1) * sizeof(*zc));
                if (!da || !db || !dc || !za || !zb || !zc) {
                    p13_fail = 1;
                } else {
                    for (size_t i = 0; i <= n_elems; ++i) {
                        da[i] = 1.0; db[i] = 1.0; dc[i] = 1.0;
                        za[i] = (ozaki_complex64_t){1.0, 0.0};
                        zb[i] = (ozaki_complex64_t){1.0, 0.0};
                        zc[i] = (ozaki_complex64_t){1.0, 0.0};
                    }
                    /* Warm both unbudgeted pools first to verify unbudgeted cache stays intact
                     * and budgeted calls trim stale cross-pool buffers cleanly. */
                    ozaki_metal_gemm_options_t dopts;
                    ozaki_metal_gemm_options_init(&dopts);
                    dopts.s = 16; dopts.backend = OZAKI_BACKEND_METAL;
                    ozaki_metal_zgemm_options_t zopts;
                    ozaki_zgemm_options_init(&zopts);
                    zopts.s = 18; zopts.backend = OZAKI_BACKEND_METAL;
                    zopts.zgemm_algo = OZAKI_ZGEMM_ALGO_2M; zopts.imbalance_delta_bits = 0;
                    if (ozaki_metal_dgemm_blas(bctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                               128, 128, 128, 1.0, da + 1, 128, db + 1, 128,
                                               0.0, dc + 1, 128, &dopts, NULL) != 0 ||
                        ozaki_metal_zgemm_blas(bctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                               128, 128, 128, z_one, za + 1, 128, zb + 1, 128,
                                               (ozaki_complex64_t){0.0, 0.0}, zc + 1, 128, &zopts, NULL) != 0 ||
                        ozaki_metal_standard_workspace_bytes_for_test(bctx) == 0 ||
                        ozaki_metal_zgemm_workspace_bytes_for_test(bctx) == 0) {
                        fprintf(stderr, "FAIL P1-A warm unbudgeted precondition failed\n");
                        p13_fail = 1;
                    }
                    setenv("OZAKI_FASTMM_MEM_CAP_MB", "1", 1);
                    for (int step = 0; step < 3 && !p13_fail; ++step) {
                        ozaki_smirnov_info_t info = {0};
                        const int rc = (step == 1)
                            ? ozaki_metal_zgemm_2m_fastmm(
                                  bctx, N, N, N, z_one, za + 1, N, zb + 1, N,
                                  (ozaki_complex64_t){0.0, 0.0}, zc + 1, N, 18,
                                  OZAKI_FASTMM_ALGO_AUTO, &info)
                            : ozaki_metal_dgemm_fastmm(
                                  bctx, N, N, N, 1.0, da + 1, N, db + 1, N,
                                  0.0, dc + 1, N, 16, OZAKI_FASTMM_ALGO_AUTO, &info);
                        const uint64_t real_ret = ozaki_metal_standard_workspace_bytes_for_test(bctx);
                        const uint64_t z_ret = ozaki_metal_zgemm_workspace_bytes_for_test(bctx);
                        const uint64_t smir_ret = ozaki_smirnov_cached_workspace_bytes_for_test();
                        int errs = 0;
                        for (size_t j = 1; j <= n_elems; ++j) {
                            if (step == 1 ? (zc[j].re != (double)N || zc[j].im != 0.0)
                                          : (dc[j] != (double)N)) {
                                ++errs;
                            }
                        }
                        if (rc != 0 || errs != 0 || info.tensor_rank != 0 ||
                            info.total_workspace_bytes == 0 || info.total_workspace_bytes > cap ||
                            real_ret != 0 || z_ret != 0 || (real_ret + z_ret + smir_ret) > cap) {
                            fprintf(stderr,
                                    "FAIL P1-A cross-pool step=%d: rc=%d errs=%d rank=%d report=%llu real=%llu z=%llu smir=%llu\n",
                                    step, rc, errs, info.tensor_rank,
                                    (unsigned long long)info.total_workspace_bytes,
                                    (unsigned long long)real_ret, (unsigned long long)z_ret,
                                    (unsigned long long)smir_ret);
                            p13_fail = 1;
                        }
                    }
                    unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
                }
                free(da); free(db); free(dc);
                free(za); free(zb); free(zc);
            }

#ifdef OZAKI_ENABLE_TEST_HOOKS
            /* Signoff P1: Concurrent real + complex 1 MiB Tier 1C on the same ctx must NEVER
             * simultaneously hold real_reserved + z_reserved > 1 MiB (verified via live sampler
             * thread + atomic peak tracker). */
            if (!p13_fail) {
                const int N = 512;
                const size_t n_elems = (size_t)N * (size_t)N;
                const uint64_t cap = 1ULL << 20;
                double *da = (double *)malloc((n_elems + 1) * sizeof(double));
                double *db = (double *)malloc((n_elems + 1) * sizeof(double));
                double *dc = (double *)malloc((n_elems + 1) * sizeof(double));
                ozaki_complex64_t *za = (ozaki_complex64_t *)malloc((n_elems + 1) * sizeof(*za));
                ozaki_complex64_t *zb = (ozaki_complex64_t *)malloc((n_elems + 1) * sizeof(*zb));
                ozaki_complex64_t *zc = (ozaki_complex64_t *)malloc((n_elems + 1) * sizeof(*zc));
                if (!da || !db || !dc || !za || !zb || !zc) {
                    p13_fail = 1;
                } else {
                    for (size_t i = 0; i <= n_elems; ++i) {
                        da[i] = 1.0; db[i] = 1.0; dc[i] = 0.0;
                        za[i] = (ozaki_complex64_t){1.0, 0.0};
                        zb[i] = (ozaki_complex64_t){1.0, 0.0};
                        zc[i] = (ozaki_complex64_t){0.0, 0.0};
                    }
                    ozaki_metal_trim_workspace(bctx);
                    ozaki_metal_reset_live_workspace_peak_for_test(bctx);
                    setenv("OZAKI_FASTMM_MEM_CAP_MB", "1", 1);

                    _Atomic int sampler_stop = 0;
                    concurrent_real_tier1c_arg_t r_arg = {
                        bctx, N, 6, cap, da + 1, db + 1, dc + 1, 0, 0, 0
                    };
                    concurrent_z_tier1c_arg_t z_arg = {
                        bctx, N, 6, cap, za + 1, zb + 1, zc + 1, 0, 0, 0
                    };
                    concurrent_ws_sampler_arg_t s_arg = {
                        bctx, cap, &sampler_stop, 0, 0, 0, 0, 0
                    };
                    pthread_t th_r, th_z, th_s;
                    const int cr_s = pthread_create(&th_s, NULL, concurrent_ws_sampler_worker, &s_arg);
                    const int cr_r = pthread_create(&th_r, NULL, concurrent_real_tier1c_worker, &r_arg);
                    const int cr_z = pthread_create(&th_z, NULL, concurrent_z_tier1c_worker, &z_arg);
                    if (cr_r == 0) pthread_join(th_r, NULL);
                    if (cr_z == 0) pthread_join(th_z, NULL);
                    atomic_store_explicit(&sampler_stop, 1, memory_order_release);
                    if (cr_s == 0) pthread_join(th_s, NULL);
                    unsetenv("OZAKI_FASTMM_MEM_CAP_MB");

                    uint64_t live_r = 0, live_z = 0, peak_comb = 0;
                    ozaki_metal_live_workspace_snapshot_for_test(bctx, &live_r, &live_z, &peak_comb);
                    const uint64_t real_ret = ozaki_metal_standard_workspace_bytes_for_test(bctx);
                    const uint64_t z_ret = ozaki_metal_zgemm_workspace_bytes_for_test(bctx);
                    if (cr_s != 0 || cr_r != 0 || cr_z != 0 ||
                        r_arg.fail || z_arg.fail ||
                        s_arg.overflow_samples != 0 || s_arg.both_nonzero_samples != 0 ||
                        s_arg.max_sum > cap ||
                        peak_comb == 0 || peak_comb > cap ||
                        live_r != 0 || live_z != 0 || real_ret != 0 || z_ret != 0) {
                        fprintf(stderr,
                                "FAIL Signoff P1 concurrent Tier 1C: r_fail=%d(rc=%d) z_fail=%d(rc=%d) "
                                "sampler_max=%llu overflows=%llu both_nz=%llu peak_comb=%llu "
                                "live=(%llu,%llu) ret=(%llu,%llu) cap=%llu\n",
                                r_arg.fail, r_arg.last_rc, z_arg.fail, z_arg.last_rc,
                                (unsigned long long)s_arg.max_sum,
                                (unsigned long long)s_arg.overflow_samples,
                                (unsigned long long)s_arg.both_nonzero_samples,
                                (unsigned long long)peak_comb,
                                (unsigned long long)live_r, (unsigned long long)live_z,
                                (unsigned long long)real_ret, (unsigned long long)z_ret,
                                (unsigned long long)cap);
                        p13_fail = 1;
                    }
                }
                free(da); free(db); free(dc);
                free(za); free(zb); free(zc);
            }

            /* Signoff P2: ctx1's 1 MiB complex Tier 1C must NOT evict ctx0's cached
             * ozaki_zsolver workspace bytes (after == before > 0). */
            if (!p13_fail) {
                char iso_err[256] = {0};
                ozaki_metal_ctx_t *iso_ctx0 = ozaki_metal_create_with_resource_profile(
                    OZAKI_METAL_TILE_AUTO, "performance", iso_err, sizeof(iso_err));
                ozaki_metal_ctx_t *iso_ctx1 = ozaki_metal_create_with_resource_profile(
                    OZAKI_METAL_TILE_AUTO, "balanced", iso_err, sizeof(iso_err));
                const int sn = 1024;
                const int m = 512;
                const size_t sn2 = (size_t)sn * (size_t)sn;
                const size_t m2 = (size_t)m * (size_t)m;
                ozaki_complex64_t *zA_id = (ozaki_complex64_t *)calloc(sn2, sizeof(*zA_id));
                ozaki_complex64_t *zB_rhs = (ozaki_complex64_t *)calloc((size_t)sn, sizeof(*zB_rhs));
                ozaki_complex64_t *za = (ozaki_complex64_t *)malloc((m2 + 1) * sizeof(*za));
                ozaki_complex64_t *zb = (ozaki_complex64_t *)malloc((m2 + 1) * sizeof(*zb));
                ozaki_complex64_t *zc = (ozaki_complex64_t *)malloc((m2 + 1) * sizeof(*zc));
                if (!iso_ctx0 || !iso_ctx1 || !zA_id || !zB_rhs || !za || !zb || !zc) {
                    fprintf(stderr, "FAIL Signoff P2 allocation/ctx create\n");
                    p13_fail = 1;
                } else {
                    for (int i = 0; i < sn; ++i) {
                        zA_id[(size_t)i * (size_t)sn + (size_t)i] = z_one;
                        zB_rhs[i] = z_one;
                    }
                    for (size_t i = 0; i <= m2; ++i) {
                        za[i] = z_one; zb[i] = z_one; zc[i] = z_zero;
                    }
                    ozaki_zir_options_t so;
                    ozaki_zir_options_init(&so);
                    so.solver_opts.trailing_backend = OZAKI_BACKEND_CPU_NEON;
                    const int src = ozaki_metal_zposv_ir(
                        iso_ctx0, sn, 1, zA_id, sn, zB_rhs, sn, &so, NULL);
                    const uint64_t before = ozaki_zsolver_cached_workspace_bytes_for_test();

                    /* Also warm iso_ctx0's FastMM workspace to confirm finite-budget real
                     * delegation on iso_ctx1 does not evict process-global FastMM states. */
                    double *da_iso = (double *)malloc((m2 + 1) * sizeof(double));
                    double *db_iso = (double *)malloc((m2 + 1) * sizeof(double));
                    double *dc_iso = (double *)malloc((m2 + 1) * sizeof(double));
                    uint64_t smir_before = 0, smir_after_d = 0, zsol_after_d = 0;
                    int drc_iso = 0;
                    if (!da_iso || !db_iso || !dc_iso) {
                        p13_fail = 1;
                    } else {
                        for (size_t i = 0; i <= m2; ++i) {
                            da_iso[i] = 1.0; db_iso[i] = 1.0; dc_iso[i] = 0.0;
                        }
                        if (ozaki_metal_dgemm_fastmm(
                                iso_ctx0, 256, 256, 256, 1.0, da_iso + 1, 256,
                                db_iso + 1, 256, 0.0, dc_iso + 1, 256, 16,
                                OZAKI_FASTMM_ALGO_AUTO, NULL) != 0) {
                            p13_fail = 1;
                        }
                        smir_before = ozaki_smirnov_cached_workspace_bytes_for_test();
                        ozaki_metal_gemm_options_t dopts_iso;
                        ozaki_metal_gemm_options_init(&dopts_iso);
                        dopts_iso.s = 16;
                        dopts_iso.backend = OZAKI_BACKEND_METAL;
                        drc_iso = ozaki_metal_dgemm_blas_budgeted(
                            iso_ctx1, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            m, m, m, 1.0, da_iso + 1, m, db_iso + 1, m,
                            0.0, dc_iso + 1, m, &dopts_iso, 1ULL << 20, NULL);
                        smir_after_d = ozaki_smirnov_cached_workspace_bytes_for_test();
                        zsol_after_d = ozaki_zsolver_cached_workspace_bytes_for_test();
                    }

                    setenv("OZAKI_FASTMM_MEM_CAP_MB", "1", 1);
                    ozaki_smirnov_info_t zinfo = {0};
                    const int zrc = ozaki_metal_zgemm_2m_fastmm(
                        iso_ctx1, m, m, m, z_one, za + 1, m, zb + 1, m,
                        z_zero, zc + 1, m, 18, OZAKI_FASTMM_ALGO_AUTO, &zinfo);
                    unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
                    const uint64_t after = ozaki_zsolver_cached_workspace_bytes_for_test();

                    int errs = 0;
                    for (size_t j = 1; j <= m2; ++j) {
                        if (zc[j].re != (double)m || zc[j].im != 0.0) ++errs;
                        if (dc_iso && dc_iso[j] != (double)m) ++errs;
                    }
                    free(da_iso); free(db_iso); free(dc_iso);
                    if (src != 0 || drc_iso != 0 || zrc != 0 || errs != 0 || zinfo.tensor_rank != 0 ||
                        zinfo.total_workspace_bytes > (1ULL << 20) ||
                        before == 0 || zsol_after_d != before || after != before ||
                        smir_before == 0 || smir_after_d != smir_before) {
                        fprintf(stderr,
                                "FAIL Signoff P2 ctx isolation: solver_rc=%d drc=%d zrc=%d errs=%d rank=%d "
                                "ws=%llu before=%llu after_d=%llu after=%llu smir=(%llu->%llu)\n",
                                src, drc_iso, zrc, errs, zinfo.tensor_rank,
                                (unsigned long long)zinfo.total_workspace_bytes,
                                (unsigned long long)before, (unsigned long long)zsol_after_d,
                                (unsigned long long)after,
                                (unsigned long long)smir_before, (unsigned long long)smir_after_d);
                        p13_fail = 1;
                    }
                }
                free(zA_id); free(zB_rhs); free(za); free(zb); free(zc);
                if (iso_ctx1) ozaki_metal_destroy(iso_ctx1);
                if (iso_ctx0) ozaki_metal_destroy(iso_ctx0);
                ozaki_zsolver_trim_workspace();
            }
#endif

            /* P1-B: NoCopy wrap failure (nil) must re-plan staging inside budget or return -2 pre-write */
            if (!p13_fail) {
                const int N = 512;
                const size_t n_elems = (size_t)N * (size_t)N;
                const size_t ps = 16384;
                const size_t rb = ((n_elems * sizeof(double) + ps - 1) / ps) * ps;
                const size_t zb = ((n_elems * sizeof(ozaki_complex64_t) + ps - 1) / ps) * ps;
                double *pa = NULL, *pb = NULL, *pc = NULL;
                ozaki_complex64_t *pza = NULL, *pzb = NULL, *pzc = NULL;
                if (posix_memalign((void **)&pa, ps, rb) != 0 ||
                    posix_memalign((void **)&pb, ps, rb) != 0 ||
                    posix_memalign((void **)&pc, ps, rb) != 0 ||
                    posix_memalign((void **)&pza, ps, zb) != 0 ||
                    posix_memalign((void **)&pzb, ps, zb) != 0 ||
                    posix_memalign((void **)&pzc, ps, zb) != 0) {
                    p13_fail = 1;
                } else {
                    for (size_t i = 0; i < n_elems; ++i) {
                        pa[i] = 0.25; pb[i] = 0.5;
                        pza[i] = (ozaki_complex64_t){0.25, 0.0};
                        pzb[i] = (ozaki_complex64_t){0.5, 0.0};
                    }
                    const double expect_ok = (double)N * 0.125 + 0.125;
                    setenv("OZAKI_FASTMM_MEM_CAP_MB", "1", 1);
                    for (int fail_nc = 0; fail_nc <= 1 && !p13_fail; ++fail_nc) {
                        ozaki_metal_trim_workspace(bctx);
                        ozaki_metal_set_fail_nocopy_wrap_for_test(fail_nc);
                        for (size_t i = 0; i < n_elems; ++i) pc[i] = 0.125;
                        ozaki_smirnov_info_t info = {0};
                        const int rc = ozaki_metal_dgemm_fastmm(
                            bctx, N, N, N, 1.0, pa, N, pb, N, 1.0, pc, N, 16,
                            OZAKI_FASTMM_ALGO_AUTO, &info);
                        ozaki_metal_set_fail_nocopy_wrap_for_test(0);
                        const uint64_t ret = ozaki_metal_standard_workspace_bytes_for_test(bctx);
                        int errs = 0;
                        for (size_t i = 0; i < n_elems; ++i) {
                            if (pc[i] != (rc == 0 ? expect_ok : 0.125)) ++errs;
                        }
                        if (rc != 0 || errs != 0 || info.total_workspace_bytes == 0 ||
                            info.total_workspace_bytes > (1ULL << 20) || ret != 0) {
                            fprintf(stderr,
                                    "FAIL P1-B real fail_nc=%d: rc=%d errs=%d report=%llu ret=%llu\n",
                                    fail_nc, rc, errs,
                                    (unsigned long long)info.total_workspace_bytes,
                                    (unsigned long long)ret);
                            p13_fail = 1;
                        }
                    }
                    unsetenv("OZAKI_FASTMM_MEM_CAP_MB");

                    if (!p13_fail) {
                        /* Direct budgeted DGEMM infeasible once NoCopy fails (64 KiB cap) */
                        ozaki_metal_gemm_options_t dopts;
                        ozaki_metal_gemm_options_init(&dopts);
                        dopts.s = 16; dopts.backend = OZAKI_BACKEND_METAL;
                        for (size_t i = 0; i < n_elems; ++i) pc[i] = 0.125;
                        ozaki_metal_set_fail_nocopy_wrap_for_test(1);
                        const int rc_oom = ozaki_metal_dgemm_blas_budgeted(
                            bctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            N, N, N, 1.0, pa, N, pb, N, 1.0, pc, N, &dopts, 64ULL << 10, NULL);
                        ozaki_metal_set_fail_nocopy_wrap_for_test(0);
                        int errs = 0;
                        for (size_t i = 0; i < n_elems; ++i) {
                            if (pc[i] != 0.125) ++errs;
                        }
                        if (rc_oom != -2 || errs != 0 ||
                            ozaki_metal_standard_workspace_bytes_for_test(bctx) != 0) {
                            fprintf(stderr, "FAIL P1-B real fail_nc infeasible: rc=%d errs=%d\n", rc_oom, errs);
                            p13_fail = 1;
                        }
                    }

                    if (!p13_fail) {
                        ozaki_metal_zgemm_options_t zopts;
                        ozaki_zgemm_options_init(&zopts);
                        zopts.s = 18; zopts.backend = OZAKI_BACKEND_METAL;
                        zopts.zgemm_algo = OZAKI_ZGEMM_ALGO_2M; zopts.imbalance_delta_bits = 0;
                        const uint64_t z_caps[3] = {1ULL << 20, 2ULL << 20, 3ULL << 20};
                        for (int ci = 0; ci < 3 && !p13_fail; ++ci) {
                            for (int fail_nc = 0; fail_nc <= 1 && !p13_fail; ++fail_nc) {
                                ozaki_metal_trim_workspace(bctx);
                                ozaki_metal_zgemm_set_fail_nocopy_wrap_for_test(fail_nc);
                                for (size_t i = 0; i < n_elems; ++i) {
                                    pzc[i] = (ozaki_complex64_t){0.125, 0.0};
                                }
                                ozaki_metal_zgemm_info_t zinfo = {0};
                                const int rc = ozaki_metal_zgemm_blas_budgeted(
                                    bctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                    N, N, N, z_one, pza, N, pzb, N, z_one, pzc, N,
                                    &zopts, z_caps[ci], &zinfo);
                                ozaki_metal_zgemm_set_fail_nocopy_wrap_for_test(0);
                                const uint64_t z_ret = ozaki_metal_zgemm_workspace_bytes_for_test(bctx);
                                int errs = 0;
                                for (size_t i = 0; i < n_elems; ++i) {
                                    if (pzc[i].re != (rc == 0 ? expect_ok : 0.125) || pzc[i].im != 0.0) {
                                        ++errs;
                                    }
                                }
                                if (rc != 0 || errs != 0 || zinfo.profile.workspace_bytes == 0 ||
                                    zinfo.profile.workspace_bytes > z_caps[ci] ||
                                    zinfo.profile.workspace_reserved_bytes != 0 || z_ret != 0) {
                                    fprintf(stderr,
                                            "FAIL P1-B zgemm cap=%llu fail_nc=%d: rc=%d errs=%d report=%llu resv=%llu ret=%llu\n",
                                            (unsigned long long)z_caps[ci], fail_nc, rc, errs,
                                            (unsigned long long)zinfo.profile.workspace_bytes,
                                            (unsigned long long)zinfo.profile.workspace_reserved_bytes,
                                            (unsigned long long)z_ret);
                                    p13_fail = 1;
                                }
                            }
                        }
                        if (!p13_fail) {
                            /* Infeasible once NoCopy fails (128 KiB cap): rc == -2, C untouched */
                            for (size_t i = 0; i < n_elems; ++i) {
                                pzc[i] = (ozaki_complex64_t){0.125, -0.25};
                            }
                            ozaki_metal_zgemm_set_fail_nocopy_wrap_for_test(1);
                            const int zrc_oom = ozaki_metal_zgemm_blas_budgeted(
                                bctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                N, N, N, z_one, pza, N, pzb, N, z_one, pzc, N,
                                &zopts, 128ULL << 10, NULL);
                            ozaki_metal_zgemm_set_fail_nocopy_wrap_for_test(0);
                            int errs = 0;
                            for (size_t i = 0; i < n_elems; ++i) {
                                if (pzc[i].re != 0.125 || pzc[i].im != -0.25) ++errs;
                            }
                            if (zrc_oom != -2 || errs != 0 ||
                                ozaki_metal_zgemm_workspace_bytes_for_test(bctx) != 0) {
                                fprintf(stderr, "FAIL P1-B zgemm fail_nc infeasible: rc=%d errs=%d\n",
                                        zrc_oom, errs);
                                p13_fail = 1;
                            }
                        }
                    }
                }
                free(pa); free(pb); free(pc);
                free(pza); free(pzb); free(pzc);
            }
            if (p13_fail) {
                ozaki_metal_destroy(bctx);
                return -1;
            }
        }

        /* P2-1: Cold and warm out_info == NULL must not reserve 32 KiB timestamp counter */
        {
            int tm = 32, tn = 32;
            ozaki_smirnov_active_tile(bctx, &tm, &tn);
            /* Choose tile-aware boundary shape where unfused Winograd fits 2 MiB without
             * the 32 KiB timestamp counter but exceeds 2 MiB with it (M2 32x32 vs M5 64x64). */
            const int m = 32;
            const int n = (tm >= 64) ? 76 : 72;
            const int k = (tm >= 64) ? 124 : 192;
            const size_t ps = 16384;
            const size_t ba = (((size_t)m * k * sizeof(double) + ps - 1) / ps) * ps;
            const size_t bb = (((size_t)k * n * sizeof(double) + ps - 1) / ps) * ps;
            const size_t bc = (((size_t)m * n * sizeof(double) + ps - 1) / ps) * ps;
            double *A = NULL, *B = NULL, *C_ref = NULL, *C_got = NULL;
            int p21_fail = 0;
            if (posix_memalign((void **)&A, ps, ba) != 0 ||
                posix_memalign((void **)&B, ps, bb) != 0 ||
                posix_memalign((void **)&C_ref, ps, bc) != 0 ||
                posix_memalign((void **)&C_got, ps, bc) != 0) {
                p21_fail = 1;
            } else {
                fill_f64_mat(A, m, k, k);
                fill_f64_mat(B, k, n, n);
                memset(C_ref, 0, bc);
                memset(C_got, 0, bc);
                ozaki_metal_gemm_options_t dopts;
                ozaki_metal_gemm_options_init(&dopts);
                dopts.s = 16;
                dopts.scale_mode = OZAKI_SCALE_FAST;
                dopts.crt_mode = OZAKI_CRT_LIMB16;
                dopts.backend = OZAKI_BACKEND_METAL;
                if (ozaki_metal_dgemm_blas(bctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                           m, n, k, 1.0, A, k, B, n, 0.0, C_ref, n, &dopts, NULL) != 0) {
                    p21_fail = 1;
                } else {
                    ozaki_smirnov_trim_workspace(bctx);
                    setenv("OZAKI_WINO_FUSED", "0", 1);
                    setenv("OZAKI_FASTMM_MEM_CAP_MB", "2", 1);
                    size_t diffs = 0;
                    const int rc_cold = ozaki_metal_dgemm_fastmm(
                        bctx, m, n, k, 1.0, A, k, B, n, 0.0, C_got, n, 16,
                        OZAKI_FASTMM_ALGO_WINOGRAD, NULL);
                    if (rc_cold != 0 || compare_f64_exact(C_ref, C_got, m, n, n, &diffs) != 0) {
                        fprintf(stderr, "FAIL P2-1 cold out_info==NULL 2MiB: rc=%d diffs=%zu\n", rc_cold, diffs);
                        p21_fail = 1;
                    }
                    if (!p21_fail) {
                        /* Warm with counter_buf allocated via profiled call, then re-run 2 MiB no-info */
                        ozaki_smirnov_info_t pinfo = {0};
                        setenv("OZAKI_FASTMM_MEM_CAP_MB", "4", 1);
                        if (ozaki_metal_dgemm_fastmm(
                                bctx, m, n, k, 1.0, A, k, B, n, 0.0, C_got, n, 16,
                                OZAKI_FASTMM_ALGO_WINOGRAD, &pinfo) != 0) {
                            p21_fail = 1;
                        } else {
                            memset(C_got, 0, bc);
                            setenv("OZAKI_FASTMM_MEM_CAP_MB", "2", 1);
                            const int rc_warm = ozaki_metal_dgemm_fastmm(
                                bctx, m, n, k, 1.0, A, k, B, n, 0.0, C_got, n, 16,
                                OZAKI_FASTMM_ALGO_WINOGRAD, NULL);
                            if (rc_warm != 0 || compare_f64_exact(C_ref, C_got, m, n, n, &diffs) != 0) {
                                fprintf(stderr, "FAIL P2-1 warm out_info==NULL 2MiB: rc=%d diffs=%zu\n",
                                        rc_warm, diffs);
                                p21_fail = 1;
                            }
                        }
                    }
                    unsetenv("OZAKI_WINO_FUSED");
                    unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
                }
            }
            free(A); free(B); free(C_ref); free(C_got);
            if (p21_fail) {
                ozaki_metal_destroy(bctx);
                return -1;
            }
        }

        /* P2-4: Public extra scratch estimator tracks Level 0 / Tier 1 / Tier 2 / Tier 1C / OOM */
        {
            const int n = 512;
            ozaki_smirnov_info_t info = {0};
            uint64_t est = 0;

            /* Real s=16 */
            unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
            unsetenv("OZAKI_FASTMM_BLOCK_DIM");
            est = ozaki_fastmm_estimate_extra_scratch_bytes_ctx(bctx, n, n, n, 16, 0, OZAKI_FASTMM_ALGO_AUTO);
            if (run_dgemm_memcap_check(bctx, n, n, n, n, n, n, 1.0, 0.0, 16, 1,
                                       OZAKI_FASTMM_ALGO_AUTO, &info) != 0 ||
                est == 0 || est != info.peak_scratch_bytes) {
                fprintf(stderr, "FAIL P2-4 Real L0: est=%llu got=%llu\n",
                        (unsigned long long)est, (unsigned long long)info.peak_scratch_bytes);
                ozaki_metal_destroy(bctx);
                return -1;
            }

            setenv("OZAKI_FASTMM_MEM_CAP_MB", "8", 1);
            est = ozaki_fastmm_estimate_extra_scratch_bytes_ctx(bctx, n, n, n, 16, 0, OZAKI_FASTMM_ALGO_AUTO);
            if (run_dgemm_memcap_check(bctx, n, n, n, n, n, n, 1.0, 0.0, 16, 1,
                                       OZAKI_FASTMM_ALGO_AUTO, &info) != 0 ||
                est == 0 || est != info.peak_scratch_bytes) {
                fprintf(stderr, "FAIL P2-4 Real Tier1 cap=8: est=%llu got=%llu\n",
                        (unsigned long long)est, (unsigned long long)info.peak_scratch_bytes);
                unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
                ozaki_metal_destroy(bctx);
                return -1;
            }

            unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
            setenv("OZAKI_FASTMM_BLOCK_DIM", "256", 1);
            est = ozaki_fastmm_estimate_extra_scratch_bytes_ctx(bctx, n, n, n, 16, 0, OZAKI_FASTMM_ALGO_AUTO);
            if (run_dgemm_memcap_check(bctx, n, n, n, n, n, n, 1.0, 0.0, 16, 1,
                                       OZAKI_FASTMM_ALGO_AUTO, &info) != 0 ||
                est == 0 || est != info.peak_scratch_bytes) {
                fprintf(stderr, "FAIL P2-4 Real Tier2 bd=256: est=%llu got=%llu\n",
                        (unsigned long long)est, (unsigned long long)info.peak_scratch_bytes);
                unsetenv("OZAKI_FASTMM_BLOCK_DIM");
                ozaki_metal_destroy(bctx);
                return -1;
            }

            unsetenv("OZAKI_FASTMM_BLOCK_DIM");
            setenv("OZAKI_FASTMM_MEM_CAP_MB", "1", 1);
            est = ozaki_fastmm_estimate_extra_scratch_bytes_ctx(bctx, n, n, n, 16, 0, OZAKI_FASTMM_ALGO_AUTO);
            if (run_dgemm_memcap_check(bctx, n, n, n, n, n, n, 1.0, 0.0, 16, 1,
                                       OZAKI_FASTMM_ALGO_AUTO, &info) != 0 ||
                est != 0 || info.peak_scratch_bytes != 0 ||
                ozaki_fastmm_estimate_extra_scratch_bytes_ctx(bctx, n, n, n, 16, 0, OZAKI_FASTMM_ALGO_WINOGRAD) != 0) {
                fprintf(stderr, "FAIL P2-4 Real Tier1C/OOM cap=1: est=%llu got=%llu\n",
                        (unsigned long long)est, (unsigned long long)info.peak_scratch_bytes);
                unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
                ozaki_metal_destroy(bctx);
                return -1;
            }

            /* Complex 2M s=18 */
            unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
            est = ozaki_fastmm_estimate_extra_scratch_bytes_ctx(bctx, n, n, n, 18, 1, OZAKI_FASTMM_ALGO_AUTO);
            if (run_zgemm_memcap_check(bctx, n, n, n, n, n, n, z_one, z_zero, 18, 1,
                                       OZAKI_FASTMM_ALGO_AUTO, &info) != 0 ||
                est == 0 || est != info.peak_scratch_bytes) {
                fprintf(stderr, "FAIL P2-4 Z2M L0: est=%llu got=%llu\n",
                        (unsigned long long)est, (unsigned long long)info.peak_scratch_bytes);
                ozaki_metal_destroy(bctx);
                return -1;
            }

            setenv("OZAKI_FASTMM_MEM_CAP_MB", "18", 1);
            est = ozaki_fastmm_estimate_extra_scratch_bytes_ctx(bctx, n, n, n, 18, 1, OZAKI_FASTMM_ALGO_AUTO);
            if (run_zgemm_memcap_check(bctx, n, n, n, n, n, n, z_one, z_zero, 18, 1,
                                       OZAKI_FASTMM_ALGO_AUTO, &info) != 0 ||
                est == 0 || est != info.peak_scratch_bytes) {
                fprintf(stderr, "FAIL P2-4 Z2M cap=18: est=%llu got=%llu\n",
                        (unsigned long long)est, (unsigned long long)info.peak_scratch_bytes);
                unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
                ozaki_metal_destroy(bctx);
                return -1;
            }

            setenv("OZAKI_FASTMM_MEM_CAP_MB", "1", 1);
            est = ozaki_fastmm_estimate_extra_scratch_bytes_ctx(bctx, n, n, n, 18, 1, OZAKI_FASTMM_ALGO_AUTO);
            if (run_zgemm_memcap_check(bctx, n, n, n, n, n, n, z_one, z_zero, 18, 1,
                                       OZAKI_FASTMM_ALGO_AUTO, &info) != 0 ||
                est != 0 || info.peak_scratch_bytes != 0 ||
                ozaki_fastmm_estimate_extra_scratch_bytes_ctx(bctx, n, n, n, 18, 1, OZAKI_FASTMM_ALGO_WINOGRAD) != 0) {
                fprintf(stderr, "FAIL P2-4 Z2M cap=1: est=%llu got=%llu\n",
                        (unsigned long long)est, (unsigned long long)info.peak_scratch_bytes);
                unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
                ozaki_metal_destroy(bctx);
                return -1;
            }
            unsetenv("OZAKI_FASTMM_MEM_CAP_MB");
        }

        ozaki_smirnov_trim_workspace(bctx);
        ozaki_metal_destroy(bctx);
        printf("[PASS] Audit P1-1..P2-4 regressions (warm oversized cache, live peak <= cap, budgeted Tier 1C & -2, no-info reserve, cap-aware estimator)\n");
    }

    if (test_fastmm_balanced_profile_routing() != 0) {
        return -1;
    }

    return 0;
}

int main(int argc, char **argv) {
    int run_bench = 0;
    int run_bench_m5 = 0;
    int bench_only = 0;
    int bench_size = 0;
    int bench_z = 0;
    int bench_s = 0;
    int bench_runs = 3;
    int only_algo = -1;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0) run_bench = 1;
        else if (strcmp(argv[i], "--bench-m5") == 0) run_bench_m5 = 1;
        else if (strcmp(argv[i], "--bench-only") == 0) bench_only = 1;
        else if (strcmp(argv[i], "--bench-z") == 0) bench_z = 1;
        else if (strcmp(argv[i], "--bench-n") == 0 && i + 1 < argc) bench_size = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bench-s") == 0 && i + 1 < argc) bench_s = atoi(argv[++i]);
        else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            bench_runs = atoi(argv[++i]);
            if (bench_runs < 1) bench_runs = 1;
            if (bench_runs > 16) bench_runs = 16;
        }
        else if (strcmp(argv[i], "--algo") == 0 && i + 1 < argc) {
            const char *a = argv[++i];
            if (strcmp(a, "auto") == 0) only_algo = OZAKI_FASTMM_ALGO_AUTO;
            else if (strcmp(a, "winograd") == 0) only_algo = OZAKI_FASTMM_ALGO_WINOGRAD;
            else if (strcmp(a, "smirnov") == 0) only_algo = OZAKI_FASTMM_ALGO_SMIRNOV;
            else if (strcmp(a, "wino_smirnov") == 0) only_algo = OZAKI_FASTMM_ALGO_WINO_SMIRNOV;
        }
    }
    const char *env_bench = getenv("OZAKI_SMIRNOV_BENCH");
    if (env_bench && atoi(env_bench) > 0) run_bench = 1;

    if (!ozaki_metal_is_available()) {
        printf("SKIP: No Metal device available\n");
        return 0;
    }

    if (argc == 2 && strcmp(argv[1], "--resource-profile-only") == 0) {
        return test_fastmm_resource_profile_slices();
    }

    char err[256] = {0};
    ozaki_metal_ctx_t *ctx = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err, sizeof(err));
    if (!ctx) {
        fprintf(stderr, "ozaki_metal_create failed: %s\n", err);
        return 1;
    }

    if (argc == 2 && strcmp(argv[1], "--memcap-only") == 0) {
        const int rc_mc = test_fastmm_memcap_ladder(ctx);
        ozaki_smirnov_trim_workspace(ctx);
        ozaki_metal_destroy(ctx);
        return rc_mc == 0 ? 0 : 1;
    }

    char dev_name[128] = {0};
    ozaki_metal_device_name(ctx, dev_name, sizeof(dev_name));
    int sm = 0, sn = 0;
    ozaki_smirnov_active_tile(ctx, &sm, &sn);
    printf("Device: %s (smirnov_tile=%dx%d, max_safe_k=%d)\n",
           dev_name, sm, sn, ozaki_metal_max_safe_k_block(ctx));

    /* Save caller env overrides */
    const char *env_names[11] = {
        "OZAKI_SMIRNOV_GROUP_SIZE", "OZAKI_SMIRNOV_ALL40",
        "OZAKI_FASTMM_ALGO", "OZAKI_FASTMM_OVERLAP",
        "OZAKI_WINO_MODE", "OZAKI_FASTMM_SKEW",
        "OZAKI_WINO_FUSED", "OZAKI_WINO_WAVE", "OZAKI_SW_ALL280",
        "OZAKI_FASTMM_MEM_CAP_MB", "OZAKI_FASTMM_BLOCK_DIM"
    };
    char saved_env[11][64] = {{0}};
    int has_env[11] = {0};
    for (int i = 0; i < 11; ++i) {
        const char *v = getenv(env_names[i]);
        if (v) {
            has_env[i] = 1;
            snprintf(saved_env[i], sizeof(saved_env[i]), "%s", v);
        }
    }

    if (!bench_only) {
        for (int i = 0; i < 11; ++i) unsetenv(env_names[i]);

        if (test_memory_budget(ctx) != 0) { ozaki_metal_destroy(ctx); return 1; }
        if (test_fastmm_routing_policy() != 0) { ozaki_metal_destroy(ctx); return 1; }
        if (test_safety_contracts(ctx) != 0) { ozaki_metal_destroy(ctx); return 1; }
        printf("[PASS] Safety contracts across ALL 3 FastMM algos (non-finite, beta=0 NaN-C, overlap, M/N/K==0)\n");

        const ozaki_fastmm_algo_t all_algos[3] = {
            OZAKI_FASTMM_ALGO_WINOGRAD,
            OZAKI_FASTMM_ALGO_SMIRNOV,
            OZAKI_FASTMM_ALGO_WINO_SMIRNOV
        };

        /* Unaligned / rectangular / non-multiple-of-4 + padded ld tests across ALL 3 algos */
        const int rect_cases[][6] = {
            {1,   1,   1,   1,   1,   1},
            {7,   13,  5,   7,   13,  13},
            {19,  37,  23,  25,  41,  43},
            {65,  131, 97,  100, 140, 145},
            {195, 389, 257, 260, 400, 400},
        };
        const int n_rect = (int)(sizeof(rect_cases) / sizeof(rect_cases[0]));
        for (int ai = 0; ai < 3; ++ai) {
            for (int i = 0; i < n_rect; ++i) {
                if (test_dgemm_case_algo(ctx, rect_cases[i][0], rect_cases[i][1], rect_cases[i][2],
                                         rect_cases[i][3], rect_cases[i][4], rect_cases[i][5],
                                         1.0, 0.0, 16, 0, all_algos[ai]) != 0 ||
                    test_dgemm_case_algo(ctx, rect_cases[i][0], rect_cases[i][1], rect_cases[i][2],
                                         rect_cases[i][3], rect_cases[i][4], rect_cases[i][5],
                                         -0.75, 0.35, 14, 0, all_algos[ai]) != 0) {
                    ozaki_metal_destroy(ctx);
                    return 1;
                }
            }
            /* s=1 (0 odd slices) and s=0 (default 16) */
            if (test_dgemm_case_algo(ctx, 192, 192, 192, 192, 192, 192, 1.0, 0.0, 1, 0, all_algos[ai]) != 0 ||
                test_dgemm_case_algo(ctx, 192, 192, 192, 192, 192, 192, 0.1, 0.0, 0, 1, all_algos[ai]) != 0) {
                ozaki_metal_destroy(ctx);
                return 1;
            }
        }
        printf("[PASS] Unaligned, rectangular, strided, s=1 & s=0 DGEMM bit-exact parity (ALL 3 algos)\n");

        /* Alpha/beta matrix sweep across ALL 3 algos */
        const double ab[][2] = {
            {1.0, 0.0}, {-1.0, 1.0}, {0.1, 0.0}, {2.5, -0.75},
            {0.0, 0.0}, {0.0, 1.0}, {0.0, -2.5}, {-0.5, 0.25}
        };
        for (int ai = 0; ai < 3; ++ai) {
            for (size_t i = 0; i < sizeof(ab) / sizeof(ab[0]); ++i) {
                if (test_dgemm_case_algo(ctx, 192, 384, 192, 192, 384, 384,
                                         ab[i][0], ab[i][1], 16, 0, all_algos[ai]) != 0 ||
                    test_dgemm_case_algo(ctx, 195, 387, 193, 193, 387, 387,
                                         ab[i][0], ab[i][1], 14, 0, all_algos[ai]) != 0) {
                    ozaki_metal_destroy(ctx);
                    return 1;
                }
            }
        }
        printf("[PASS] Alpha/beta sweep (8 pairs x aligned/unaligned x 3 algos) bit-exact parity\n");

        /* Size sweep including >=512 (slice-0 Winograd inside Smirnov) and 2304 (multi-K-block on M2!) */
        const int sizes[] = {192, 384, 576, 768, 1024, 1152, 2048, 2304};
        for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
            int N = sizes[i];
            int aligned = (N >= 1024) ? 1 : 0;
            for (int ai = 0; ai < 3; ++ai) {
                if (test_dgemm_case_algo(ctx, N, N, N, N, N, N, 1.0, 0.0, 14, aligned, all_algos[ai]) != 0 ||
                    test_dgemm_case_algo(ctx, N, N, N, N, N, N, -1.0, 1.0, 16, aligned, all_algos[ai]) != 0) {
                    ozaki_metal_destroy(ctx);
                    return 1;
                }
            }
            printf("  [PASS] DGEMM N=%4d (winograd + smirnov + wino_smirnov, s=14 & s=16) bit-exact 0 diffs\n", N);
        }

        /* Complex 2M ZGEMM parity across ALL 3 algos (100% odd slices + GPU Z2M scaling!) */
        const ozaki_complex64_t z_one = {1.0, 0.0};
        const ozaki_complex64_t z_zero = {0.0, 0.0};
        const ozaki_complex64_t z_a = {0.3, -0.7};
        const ozaki_complex64_t z_b = {-0.4, 0.2};
        for (int ai = 0; ai < 3; ++ai) {
            if (test_zgemm_case_algo(ctx, 19, 37, 23, 25, 41, 43, z_one, z_zero, 15, all_algos[ai]) != 0 ||
                test_zgemm_case_algo(ctx, 19, 37, 23, 25, 41, 43, z_a, z_b, 18, all_algos[ai]) != 0 ||
                test_zgemm_case_algo(ctx, 192, 384, 192, 192, 384, 384, z_one, z_zero, 18, all_algos[ai]) != 0 ||
                test_zgemm_case_algo(ctx, 384, 384, 384, 384, 384, 384, z_a, z_b, 15, all_algos[ai]) != 0 ||
                test_zgemm_case_algo(ctx, 768, 768, 768, 768, 768, 768, z_one, z_zero, 18, all_algos[ai]) != 0) {
                ozaki_metal_destroy(ctx);
                return 1;
            }
        }
        printf("[PASS] ZGEMM 2M FastMM (ALL 3 algos, s=15/18, aligned & unaligned) bit-exact 0 diffs\n");

        /* Explicitly verify ALL Smirnov schedules (B=2/4/8 x all40/streaming) AND overlap modes (0/1/2) */
        const char *scheds[][3] = {
            {"2", "1", "1"},
            {"4", "1", "1"},
            {"8", "1", "1"},
            {"4", "0", "1"},
            {"4", "0", "2"},
            {"8", "0", "1"},
            {"8", "0", "0"},
        };
        for (int si = 0; si < 7; ++si) {
            setenv("OZAKI_SMIRNOV_GROUP_SIZE", scheds[si][0], 1);
            setenv("OZAKI_SMIRNOV_ALL40", scheds[si][1], 1);
            setenv("OZAKI_FASTMM_OVERLAP", scheds[si][2], 1);
            if (test_dgemm_case_algo(ctx, 195, 389, 257, 260, 400, 400, -0.75, 0.35, 16, 0, OZAKI_FASTMM_ALGO_SMIRNOV) != 0 ||
                test_dgemm_case_algo(ctx, 576, 576, 576, 576, 576, 576, 1.0, 0.0, 14, 0, OZAKI_FASTMM_ALGO_SMIRNOV) != 0 ||
                test_dgemm_case_algo(ctx, 576, 576, 576, 576, 576, 576, 1.0, 0.0, 16, 0, OZAKI_FASTMM_ALGO_WINO_SMIRNOV) != 0 ||
                test_dgemm_case_algo(ctx, 576, 576, 576, 576, 576, 576, -1.0, 1.0, 16, 0, OZAKI_FASTMM_ALGO_WINOGRAD) != 0 ||
                test_zgemm_case_algo(ctx, 192, 384, 192, 192, 384, 384, z_a, z_b, 18, OZAKI_FASTMM_ALGO_SMIRNOV) != 0) {
                ozaki_metal_destroy(ctx);
                return 1;
            }
        }
        printf("[PASS] All 7 Smirnov/overlap schedules (B=2/4/8, all40/ring3/stream, overlap=0/1/2) bit-exact 0 diffs\n");

        /* Explicitly verify Wave 2 Winograd modes (0=S4/T4 fused-epilogue, 1=A7/B7/Q7),
         * skewed vs unskewed planes, and Order B 2-level B=4/8 x OV=0/1 on aligned & unaligned! */
        for (int wm = 0; wm <= 1; ++wm) {
            char buf[8];
            snprintf(buf, sizeof(buf), "%d", wm);
            setenv("OZAKI_WINO_MODE", buf, 1);
            if (test_dgemm_case_algo(ctx, 195, 389, 257, 260, 400, 400, -0.75, 0.35, 16, 0, OZAKI_FASTMM_ALGO_WINOGRAD) != 0 ||
                test_dgemm_case_algo(ctx, 576, 576, 576, 576, 576, 576, 1.0, 0.0, 14, 0, OZAKI_FASTMM_ALGO_WINOGRAD) != 0 ||
                test_dgemm_case_algo(ctx, 2304, 2304, 2304, 2304, 2304, 2304, 1.0, 0.0, 16, 1, OZAKI_FASTMM_ALGO_WINOGRAD) != 0 ||
                test_zgemm_case_algo(ctx, 384, 384, 384, 384, 384, 384, z_a, z_b, 18, OZAKI_FASTMM_ALGO_WINOGRAD) != 0) {
                ozaki_metal_destroy(ctx);
                return 1;
            }
        }
        unsetenv("OZAKI_WINO_MODE");
        for (int sk = 0; sk <= 1; ++sk) {
            char sbuf[8];
            snprintf(sbuf, sizeof(sbuf), "%d", sk);
            setenv("OZAKI_FASTMM_SKEW", sbuf, 1);
            if (test_dgemm_case_algo(ctx, 768, 768, 768, 768, 768, 768, 1.0, 0.0, 16, 0, OZAKI_FASTMM_ALGO_SMIRNOV) != 0 ||
                test_dgemm_case_algo(ctx, 768, 768, 768, 768, 768, 768, -1.0, 1.0, 16, 0, OZAKI_FASTMM_ALGO_WINO_SMIRNOV) != 0) {
                ozaki_metal_destroy(ctx);
                return 1;
            }
        }
        unsetenv("OZAKI_FASTMM_SKEW");
        const char *sw_scheds[][2] = {{"8", "0"}, {"4", "0"}, {"8", "1"}, {"4", "1"}, {"8", "3"}, {"4", "3"}};
        for (int si = 0; si < 6; ++si) {
            setenv("OZAKI_SMIRNOV_GROUP_SIZE", sw_scheds[si][0], 1);
            setenv("OZAKI_FASTMM_OVERLAP", sw_scheds[si][1], 1);
            if (test_dgemm_case_algo(ctx, 195, 389, 257, 260, 400, 400, -0.75, 0.35, 16, 0, OZAKI_FASTMM_ALGO_WINO_SMIRNOV) != 0 ||
                test_dgemm_case_algo(ctx, 768, 768, 768, 768, 768, 768, 1.0, 0.0, 16, 0, OZAKI_FASTMM_ALGO_WINO_SMIRNOV) != 0 ||
                test_dgemm_case_algo(ctx, 768, 768, 768, 768, 768, 768, 1.0, 0.0, 16, 0, OZAKI_FASTMM_ALGO_SMIRNOV) != 0 ||
                test_zgemm_case_algo(ctx, 384, 384, 384, 384, 384, 384, z_a, z_b, 18, OZAKI_FASTMM_ALGO_WINO_SMIRNOV) != 0) {
                ozaki_metal_destroy(ctx);
                return 1;
            }
        }
        printf("[PASS] Wave 2 Winograd modes (0/1), skew (0/1), Order-B 2-level & OV=3 ping-pong bit-exact 0 diffs\n");

        /* Explicitly test Fusion #1+#2 (Fused Winograd Real & Z2M across wave sizes, s=18/20 slow path,
         * unfused fallback), Fusion #3 (B=40 Smirnov OV=0/3), and 2-Level all280 (B=4/8 x OV=0/3)! */
        for (int i = 0; i < 11; ++i) unsetenv(env_names[i]);
        const char *w_waves[4] = {"1", "2", "4", "16"};
        for (int wi = 0; wi < 4; ++wi) {
            setenv("OZAKI_WINO_FUSED", "1", 1);
            setenv("OZAKI_WINO_WAVE", w_waves[wi], 1);
            if (test_dgemm_case_algo(ctx, 195, 389, 257, 260, 400, 400, -0.75, 0.35, 18, 0, OZAKI_FASTMM_ALGO_WINOGRAD) != 0 ||
                test_dgemm_case_algo(ctx, 576, 576, 576, 576, 576, 576, 1.0, 0.0, 20, 0, OZAKI_FASTMM_ALGO_WINOGRAD) != 0 ||
                test_zgemm_case_algo(ctx, 195, 389, 257, 260, 400, 400, z_a, z_b, 20, OZAKI_FASTMM_ALGO_WINOGRAD) != 0 ||
                test_zgemm_case_algo(ctx, 384, 384, 384, 384, 384, 384, z_one, z_zero, 16, OZAKI_FASTMM_ALGO_WINOGRAD) != 0) {
                ozaki_metal_destroy(ctx);
                return 1;
            }
        }
        unsetenv("OZAKI_WINO_WAVE");
        /* Test FUSED=0 (unfused) and FUSED=2 (Hybrid Fusion #2-only: Encode + A7/B7 + Fused Q7->CRT!) */
        const char *fmodes[2] = {"0", "2"};
        for (int fi = 0; fi < 2; ++fi) {
            setenv("OZAKI_WINO_FUSED", fmodes[fi], 1);
            if (test_dgemm_case_algo(ctx, 195, 389, 257, 260, 400, 400, -0.75, 0.35, 16, 0, OZAKI_FASTMM_ALGO_WINOGRAD) != 0 ||
                test_dgemm_case_algo(ctx, 576, 576, 576, 576, 576, 576, 1.0, 0.0, 16, 0, OZAKI_FASTMM_ALGO_WINOGRAD) != 0 ||
                test_zgemm_case_algo(ctx, 195, 389, 257, 260, 400, 400, z_a, z_b, 18, OZAKI_FASTMM_ALGO_WINOGRAD) != 0 ||
                test_zgemm_case_algo(ctx, 384, 384, 384, 384, 384, 384, z_one, z_zero, 18, OZAKI_FASTMM_ALGO_WINOGRAD) != 0) {
                ozaki_metal_destroy(ctx);
                return 1;
            }
        }
        unsetenv("OZAKI_WINO_FUSED");

        /* Test B=8 ALL40=1 OV=3 (Wave 2 default!), B=40 Smirnov (OV=0 & OV=3), and 2-Level all280 (B=4/8 x OV=0/3) */
        const char *b40_ovs[2] = {"0", "3"};
        for (int oi = 0; oi < 2; ++oi) {
            setenv("OZAKI_SMIRNOV_GROUP_SIZE", "8", 1);
            setenv("OZAKI_SMIRNOV_ALL40", "1", 1);
            setenv("OZAKI_FASTMM_OVERLAP", b40_ovs[oi], 1);
            if (test_dgemm_case_algo(ctx, 195, 389, 257, 260, 400, 400, -0.75, 0.35, 16, 0, OZAKI_FASTMM_ALGO_SMIRNOV) != 0 ||
                test_dgemm_case_algo(ctx, 768, 768, 768, 768, 768, 768, 1.0, 0.0, 16, 0, OZAKI_FASTMM_ALGO_SMIRNOV) != 0 ||
                test_zgemm_case_algo(ctx, 384, 384, 384, 384, 384, 384, z_a, z_b, 18, OZAKI_FASTMM_ALGO_SMIRNOV) != 0) {
                ozaki_metal_destroy(ctx);
                return 1;
            }
            unsetenv("OZAKI_SMIRNOV_ALL40");
            setenv("OZAKI_SMIRNOV_GROUP_SIZE", "40", 1);
            if (test_dgemm_case_algo(ctx, 195, 389, 257, 260, 400, 400, -0.75, 0.35, 16, 0, OZAKI_FASTMM_ALGO_SMIRNOV) != 0 ||
                test_dgemm_case_algo(ctx, 768, 768, 768, 768, 768, 768, 1.0, 0.0, 14, 0, OZAKI_FASTMM_ALGO_SMIRNOV) != 0 ||
                test_zgemm_case_algo(ctx, 384, 384, 384, 384, 384, 384, z_a, z_b, 18, OZAKI_FASTMM_ALGO_SMIRNOV) != 0) {
                ozaki_metal_destroy(ctx);
                return 1;
            }
            unsetenv("OZAKI_SMIRNOV_GROUP_SIZE");
            setenv("OZAKI_SW_ALL280", "1", 1);
            setenv("OZAKI_SMIRNOV_GROUP_SIZE", "8", 1);
            if (test_dgemm_case_algo(ctx, 195, 389, 257, 260, 400, 400, -0.75, 0.35, 16, 0, OZAKI_FASTMM_ALGO_WINO_SMIRNOV) != 0 ||
                test_dgemm_case_algo(ctx, 768, 768, 768, 768, 768, 768, 1.0, 0.0, 16, 0, OZAKI_FASTMM_ALGO_WINO_SMIRNOV) != 0 ||
                test_zgemm_case_algo(ctx, 384, 384, 384, 384, 384, 384, z_a, z_b, 18, OZAKI_FASTMM_ALGO_WINO_SMIRNOV) != 0) {
                ozaki_metal_destroy(ctx);
                return 1;
            }
            setenv("OZAKI_SMIRNOV_GROUP_SIZE", "4", 1);
            if (test_dgemm_case_algo(ctx, 768, 768, 768, 768, 768, 768, -1.0, 1.0, 16, 0, OZAKI_FASTMM_ALGO_WINO_SMIRNOV) != 0) {
                ozaki_metal_destroy(ctx);
                return 1;
            }
            unsetenv("OZAKI_SW_ALL280");
            unsetenv("OZAKI_SMIRNOV_GROUP_SIZE");
        }
        printf("[PASS] FastMM Fusion #1+#2 (FUSED=0/1/2 Real/Z2M s=14..20), Fusion #3 (B=8/40 all40 OV=0/3 & 2-Level all280) 0 diffs\n");

        /* Test default AUTO entry points (ozaki_metal_dgemm_smirnov & ozaki_metal_zgemm_2m_smirnov)
         * and verify AUTO & explicit WINOGRAD produce bit-identical results for s=14 & s=16 */
        for (int i = 0; i < 11; ++i) unsetenv(env_names[i]);
        if (test_dgemm_case_algo(ctx, 768, 768, 768, 768, 768, 768, 1.0, 0.0, 14, 0, OZAKI_FASTMM_ALGO_AUTO) != 0 ||
            test_dgemm_case_algo(ctx, 768, 768, 768, 768, 768, 768, 1.0, 0.0, 14, 0, OZAKI_FASTMM_ALGO_WINOGRAD) != 0 ||
            test_dgemm_case_algo(ctx, 768, 768, 768, 768, 768, 768, 1.0, 0.0, 16, 0, OZAKI_FASTMM_ALGO_AUTO) != 0 ||
            test_dgemm_case_algo(ctx, 768, 768, 768, 768, 768, 768, 1.0, 0.0, 16, 0, OZAKI_FASTMM_ALGO_WINOGRAD) != 0 ||
            test_zgemm_case_algo(ctx, 384, 384, 384, 384, 384, 384, z_one, z_zero, 18, OZAKI_FASTMM_ALGO_AUTO) != 0) {
            ozaki_metal_destroy(ctx);
            return 1;
        }
        printf("[PASS] Default AUTO selector (dgemm_smirnov & zgemm_2m_smirnov) bit-exact 0 diffs\n");
        if (test_fastmm_memcap_ladder(ctx) != 0) {
            ozaki_metal_destroy(ctx);
            return 1;
        }
        if (test_fastmm_resource_profile_slices() != 0) {
            ozaki_metal_destroy(ctx);
            return 1;
        }
    }

    for (int i = 0; i < 11; ++i) {
        if (has_env[i]) setenv(env_names[i], saved_env[i], 1);
        else unsetenv(env_names[i]);
    }

    if (bench_size > 0) {
        if (bench_z) {
            run_bench_zgemm_all(ctx, bench_size, bench_s > 0 ? bench_s : 18, bench_runs, only_algo);
        } else {
            run_bench_dgemm_all(ctx, bench_size, bench_s > 0 ? bench_s : 16, bench_runs, only_algo);
        }
    } else if (run_bench) {
        run_bench_dgemm_all(ctx, 4096, 16, bench_runs, only_algo);
        run_bench_zgemm_all(ctx, 4096, 18, bench_runs, only_algo);
    }
    if (run_bench_m5) {
        run_bench_dgemm_all(ctx, 4096, 16, bench_runs, only_algo);
        run_bench_dgemm_all(ctx, 6144, 16, bench_runs, only_algo);
        run_bench_dgemm_all(ctx, 8192, 16, bench_runs, only_algo);
        run_bench_dgemm_all(ctx, 12288, 16, bench_runs, only_algo);
        run_bench_dgemm_all(ctx, 12288, 14, bench_runs, only_algo);
        run_bench_zgemm_all(ctx, 8192, 18, bench_runs, only_algo);
        const uint64_t ram_bytes = query_host_ram_bytes();
        if (ram_bytes >= (48ULL << 30)) {
            run_bench_dgemm_all(ctx, 16384, 16, bench_runs, only_algo);
        } else {
            printf("\n[SKIP] DGEMM 16384^3 s=16 requires >= 48 GB host RAM (detected %.1f GB)\n",
                   (double)ram_bytes / (1024.0 * 1024.0 * 1024.0));
        }
    }

    ozaki_smirnov_trim_workspace(ctx);
    ozaki_metal_destroy(ctx);
    if (!bench_only) {
        printf("\nALL PHASE 7 FASTMM TESTS PASSED!\n");
    }
    return 0;
}
