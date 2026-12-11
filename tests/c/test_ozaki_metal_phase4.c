#define _DARWIN_C_SOURCE
#include "ozaki.h"
#include "ozaki_cpu_blas.h"
#include "ozaki_metal.h"
#include "ozaki_zgemm.h"
#include "../../csrc/metal/ozaki_metal_internal.h"

#ifdef OZAKI_ENABLE_TEST_HOOKS
extern void ozaki_metal_set_fail_blocked_cb_after_for_test(int n);
extern void ozaki_metal_zgemm_set_fail_blocked_cb_after_for_test(int n);
#endif

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ============================================================================
 * Compile-Time Public ABI Layout Assertions (Must Match Python ctypes 100%)
 * ============================================================================ */

_Static_assert(sizeof(ozaki_metal_gemm_options_t) == 56, "GemmOptions must be 56 bytes");
_Static_assert(offsetof(ozaki_metal_gemm_options_t, s) == 0, "offset s");
_Static_assert(offsetof(ozaki_metal_gemm_options_t, scale_mode) == 4, "offset scale_mode");
_Static_assert(offsetof(ozaki_metal_gemm_options_t, crt_mode) == 8, "offset crt_mode");
_Static_assert(offsetof(ozaki_metal_gemm_options_t, backend) == 12, "offset backend");
_Static_assert(offsetof(ozaki_metal_gemm_options_t, cpu_fallback_backend) == 16, "offset cpu_fallback_backend");
_Static_assert(offsetof(ozaki_metal_gemm_options_t, schedule) == 20, "offset schedule");
_Static_assert(offsetof(ozaki_metal_gemm_options_t, panel_rows) == 24, "offset panel_rows");
_Static_assert(offsetof(ozaki_metal_gemm_options_t, scale_backend) == 28, "offset scale_backend");
_Static_assert(offsetof(ozaki_metal_gemm_options_t, encode_backend) == 32, "offset encode_backend");
_Static_assert(offsetof(ozaki_metal_gemm_options_t, k_block_size) == 36, "offset k_block_size");
_Static_assert(offsetof(ozaki_metal_gemm_options_t, tile_swizzle_log2) == 40, "offset tile_swizzle_log2");
_Static_assert(offsetof(ozaki_metal_gemm_options_t, collect_timeline) == 44, "offset collect_timeline");
_Static_assert(offsetof(ozaki_metal_gemm_options_t, auto_min_flops) == 48, "offset auto_min_flops");

_Static_assert(sizeof(ozaki_metal_gemm_info_t) == sizeof(ozaki_metal_profile_t) + 32,
               "GemmInfo must be sizeof(Profile) + 32");
_Static_assert(offsetof(ozaki_metal_gemm_info_t, actual_backend) == sizeof(ozaki_metal_profile_t) + 0,
               "offset actual_backend");
_Static_assert(offsetof(ozaki_metal_gemm_info_t, precision_semantics) == sizeof(ozaki_metal_profile_t) + 4,
               "offset precision_semantics");
_Static_assert(offsetof(ozaki_metal_gemm_info_t, actual_s) == sizeof(ozaki_metal_profile_t) + 8,
               "offset actual_s");
_Static_assert(offsetof(ozaki_metal_gemm_info_t, fell_back_nonfinite) == sizeof(ozaki_metal_profile_t) + 12,
               "offset fell_back_nonfinite");
_Static_assert(offsetof(ozaki_metal_gemm_info_t, packed_a) == sizeof(ozaki_metal_profile_t) + 16,
               "offset packed_a");
_Static_assert(offsetof(ozaki_metal_gemm_info_t, packed_b) == sizeof(ozaki_metal_profile_t) + 20,
               "offset packed_b");
_Static_assert(offsetof(ozaki_metal_gemm_info_t, packed_c) == sizeof(ozaki_metal_profile_t) + 24,
               "offset packed_c");
_Static_assert(offsetof(ozaki_metal_gemm_info_t, pad0) == sizeof(ozaki_metal_profile_t) + 28,
               "offset pad0");

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond, fmt, ...)                                                             \
    do {                                                                                  \
        g_checks++;                                                                       \
        if (!(cond)) {                                                                    \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            g_failures++;                                                                 \
        }                                                                                 \
    } while (0)

static uint64_t f64_bits(double x) {
    uint64_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static double bits_f64(uint64_t u) {
    double x = 0.0;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double rand_unit(uint64_t *state) {
    uint64_t r = splitmix64(state) >> 11;
    return ((double)r * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static void fill_strided_with_canaries(
    double *buf, int phys_outer, int phys_inner, int ld, uint64_t *rng, double canary) {
    for (int o = 0; o < phys_outer; o++) {
        for (int i = 0; i < ld; i++) {
            buf[(size_t)o * (size_t)ld + (size_t)i] = (i < phys_inner) ? rand_unit(rng) : canary;
        }
    }
}

static int compare_strided_bit_exact(
    const double *got, const double *ref, int phys_outer, int phys_inner, int ld,
    double expected_canary, int check_canary) {
    int diffs = 0;
    const uint64_t canary_bits = f64_bits(expected_canary);
    for (int o = 0; o < phys_outer; o++) {
        for (int i = 0; i < ld; i++) {
            const size_t idx = (size_t)o * (size_t)ld + (size_t)i;
            if (i < phys_inner) {
                if (f64_bits(got[idx]) != f64_bits(ref[idx])) {
                    if (diffs < 4) {
                        fprintf(stderr, "  bit diff at (%d,%d): got=0x%016llx (%.17g) ref=0x%016llx (%.17g)\n",
                                o, i, (unsigned long long)f64_bits(got[idx]), got[idx],
                                (unsigned long long)f64_bits(ref[idx]), ref[idx]);
                    }
                    diffs++;
                }
            } else if (check_canary) {
                if (f64_bits(got[idx]) != canary_bits) {
                    if (diffs < 4) {
                        fprintf(stderr, "  canary corrupted at (%d,%d): got=0x%016llx expected=0x%016llx\n",
                                o, i, (unsigned long long)f64_bits(got[idx]),
                                (unsigned long long)canary_bits);
                    }
                    diffs++;
                }
            }
        }
    }
    return diffs;
}

static void phys_dims(
    ozaki_order_t order, ozaki_transpose_t trans, int log_r, int log_c,
    int *phys_outer, int *phys_inner) {
    int r = (trans == OZAKI_NO_TRANS) ? log_r : log_c;
    int c = (trans == OZAKI_NO_TRANS) ? log_c : log_r;
    if (order == OZAKI_ROW_MAJOR) {
        *phys_outer = r;
        *phys_inner = c;
    } else {
        *phys_outer = c;
        *phys_inner = r;
    }
}

static size_t get_page_size(void) {
    long ps = sysconf(_SC_PAGESIZE);
    return (ps > 0) ? (size_t)ps : 16384u;
}

static size_t round_up_sz(size_t v, size_t align) {
    return ((v + align - 1u) / align) * align;
}

/* ============================================================================
 * Group 1: Options Init & Validation
 * ============================================================================ */

static void test_group1_options_and_validation(ozaki_metal_ctx_t *ctx) {
    printf("[Group 1] Options init & parameter validation...\n");

    ozaki_metal_gemm_options_t opt;
    memset(&opt, 0x5A, sizeof(opt));
    ozaki_metal_gemm_options_init(&opt);
    CHECK(opt.s == 16, "default s == 16");
    CHECK(opt.scale_mode == OZAKI_SCALE_FAST, "default scale_mode == FAST");
    CHECK(opt.crt_mode == OZAKI_CRT_LIMB16, "default crt_mode == LIMB16");
    CHECK(opt.backend == OZAKI_BACKEND_AUTO, "default backend == AUTO");
    CHECK(opt.cpu_fallback_backend == OZAKI_BACKEND_AUTO, "default cpu_fallback == AUTO (0)");
    CHECK(opt.schedule == OZAKI_METAL_FULL_MATRIX, "default schedule == FULL_MATRIX");
    CHECK(opt.panel_rows == 0, "default panel_rows == 0");
    CHECK(opt.scale_backend == OZAKI_METAL_GPU, "default scale_backend == GPU");
    CHECK(opt.encode_backend == OZAKI_METAL_GPU, "default encode_backend == GPU");
    CHECK(opt.k_block_size == 0, "default k_block_size == 0");
    CHECK(opt.tile_swizzle_log2 == 0, "default tile_swizzle_log2 == 0");
    CHECK(opt.collect_timeline == OZAKI_METAL_TIMELINE_OFF, "default collect_timeline == OFF");
    CHECK(opt.auto_min_flops == 0, "default auto_min_flops == 0");

    double a[4] = {1, 2, 3, 4}, b[4] = {5, 6, 7, 8}, c[4] = {0, 0, 0, 0};
    ozaki_metal_gemm_info_t info;

    /* Invalid ctx / enums / dims / ld */
    CHECK(ozaki_metal_dgemm_blas(NULL, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &opt, &info) == -1,
          "NULL ctx rejected");
    CHECK(ozaki_metal_dgemm_blas(ctx, (ozaki_order_t)99, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &opt, &info) == -1,
          "bad order rejected");
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, (ozaki_transpose_t)99, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &opt, &info) == -1,
          "bad trans_a rejected");
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, (ozaki_transpose_t)99,
                                 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &opt, &info) == -1,
          "bad trans_b rejected");
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 -1, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &opt, &info) == -1,
          "negative M rejected");
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, a, 1, b, 2, 0.0, c, 2, &opt, &info) == -1,
          "small lda rejected");
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 0, 2, 2, 1.0, NULL, 1, NULL, 2, 0.0, NULL, 2, &opt, &info) == -1,
          "small lda rejected even when M==0 (req_lda=K=2)");
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 0, 0, 0, 1.0, NULL, 0, NULL, 1, 0.0, NULL, 1, &opt, &info) == -1,
          "lda==0 rejected even when M=N=K=0 (req_lda=1)");

    /* Invalid option fields */
    ozaki_metal_gemm_options_t bad = opt;
    bad.s = -1;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &bad, &info) == -1, "s=-1");
    bad = opt; bad.s = 25;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &bad, &info) == -1, "s=25");
    bad = opt; bad.scale_mode = 2;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &bad, &info) == -1, "scale_mode=2");
    bad = opt; bad.crt_mode = 5;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &bad, &info) == -1, "crt_mode=5");
    bad = opt; bad.backend = 5;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &bad, &info) == -1, "backend=5");
    bad = opt; bad.cpu_fallback_backend = OZAKI_BACKEND_METAL;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &bad, &info) == -1,
          "cpu_fallback_backend=METAL rejected");
    bad = opt; bad.schedule = OZAKI_METAL_SERIAL_PANELS; bad.panel_rows = 0;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &bad, &info) == -1,
          "SERIAL_PANELS panel_rows=0 rejected");
    bad = opt; bad.panel_rows = -4;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &bad, &info) == -1,
          "negative panel_rows rejected");
    bad = opt; bad.tile_swizzle_log2 = 5;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &bad, &info) == -1,
          "tile_swizzle_log2=5 rejected");
    bad = opt; bad.tile_swizzle_log2 = -1;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &bad, &info) == -1,
          "tile_swizzle_log2=-1 rejected");
    bad = opt; bad.k_block_size = -1;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &bad, &info) == -1,
          "k_block_size=-1 rejected");

    /* Zero-initialized options struct & NULL options both work */
    ozaki_metal_gemm_options_t zero_opt;
    memset(&zero_opt, 0, sizeof(zero_opt));
    zero_opt.backend = OZAKI_BACKEND_METAL;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &zero_opt, &info) == 0,
          "zero-initialized options with s=0 defaults to s=16");
    CHECK(info.actual_s == 16 && info.actual_backend == OZAKI_BACKEND_METAL,
          "zero-init s=0 -> actual_s=16 (got %d)", info.actual_s);
    CHECK(c[0] == 19.0 && c[1] == 22.0 && c[2] == 43.0 && c[3] == 50.0,
          "2x2 exact result");

    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, NULL, &info) == 0,
          "NULL options succeeds");
}

/* ============================================================================
 * Group 2: All 8 Layouts x Padded ld x NaN Canaries x Non-Tile Shapes + NoCopy
 * ============================================================================ */

static void test_group2_layouts_and_padding(ozaki_metal_ctx_t *ctx) {
    printf("[Group 2] All 8 layouts x padded ld x NaN canaries x NoCopy...\n");

    const ozaki_order_t orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
    const ozaki_transpose_t trans[2] = {OZAKI_NO_TRANS, OZAKI_TRANS};
    const int shapes[][3] = {
        {1, 1, 1},
        {1, 5, 3},
        {5, 1, 3},
        {3, 5, 1},
        {17, 23, 29},
        {37, 53, 71}
    };
    const double alphas[] = {1.0, -1.5, 0.1};
    const double betas[]  = {0.0, 0.35, -1.0};
    const double qnan = bits_f64(0x7ff8000012345678ULL);
    uint64_t rng = 0x4201020304050607ULL;

    ozaki_metal_gemm_options_t opt;
    ozaki_metal_gemm_options_init(&opt);
    opt.backend = OZAKI_BACKEND_METAL;
    opt.s = 14;

    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        int M = shapes[si][0], N = shapes[si][1], K = shapes[si][2];
        int pad_a = (si == 0) ? 0 : 7;
        int pad_b = (si == 0) ? 0 : 11;
        int pad_c = (si == 0) ? 0 : 13;
        double alpha = alphas[si % 3];
        double beta  = betas[si % 3];

        for (int oi = 0; oi < 2; oi++) {
            for (int ta = 0; ta < 2; ta++) {
                for (int tb = 0; tb < 2; tb++) {
                    int ao, ai, bo, bi, co, ci;
                    phys_dims(orders[oi], trans[ta], M, K, &ao, &ai);
                    phys_dims(orders[oi], trans[tb], K, N, &bo, &bi);
                    phys_dims(orders[oi], OZAKI_NO_TRANS, M, N, &co, &ci);
                    int lda = ai + pad_a;
                    int ldb = bi + pad_b;
                    int ldc = ci + pad_c;

                    double *A = (double *)malloc((size_t)ao * (size_t)lda * sizeof(double));
                    double *B = (double *)malloc((size_t)bo * (size_t)ldb * sizeof(double));
                    double *C_got = (double *)malloc((size_t)co * (size_t)ldc * sizeof(double));
                    double *C_ref = (double *)malloc((size_t)co * (size_t)ldc * sizeof(double));
                    CHECK(A && B && C_got && C_ref, "alloc layout test");

                    fill_strided_with_canaries(A, ao, ai, lda, &rng, qnan);
                    fill_strided_with_canaries(B, bo, bi, ldb, &rng, qnan);
                    fill_strided_with_canaries(C_got, co, ci, ldc, &rng, qnan);
                    memcpy(C_ref, C_got, (size_t)co * (size_t)ldc * sizeof(double));

                    ozaki_metal_gemm_info_t info;
                    int rc_gpu = ozaki_metal_dgemm_blas(
                        ctx, orders[oi], trans[ta], trans[tb], M, N, K,
                        alpha, A, lda, B, ldb, beta, C_got, ldc, &opt, &info);
                    int rc_ref = ozaki_dgemm_blas_ref(
                        orders[oi], trans[ta], trans[tb], M, N, K,
                        alpha, A, lda, B, ldb, beta, C_ref, ldc,
                        opt.s, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0);

                    CHECK(rc_gpu == 0 && rc_ref == 0,
                          "layout (%d,%d,%d) %dx%dx%d rc_gpu=%d rc_ref=%d",
                          oi, ta, tb, M, N, K, rc_gpu, rc_ref);
                    CHECK(info.actual_backend == OZAKI_BACKEND_METAL &&
                          info.precision_semantics == OZAKI_PRECISION_EMULATED_INT8 &&
                          info.actual_s == 14,
                          "layout telemetry mismatch");
                    int diffs = compare_strided_bit_exact(C_got, C_ref, co, ci, ldc, qnan, pad_c > 0);
                    CHECK(diffs == 0, "layout (%d,%d,%d) %dx%dx%d pad=(%d,%d,%d) diffs=%d",
                          oi, ta, tb, M, N, K, pad_a, pad_b, pad_c, diffs);

                    free(A); free(B); free(C_got); free(C_ref);
                }
            }
        }
    }

    /* Page-aligned NoCopy zero-staging verification (packed_a == packed_b == packed_c == 0) */
    const size_t ps = get_page_size();
    const int M = 64, N = 64, K = 64; /* 64*64*8 = 32768 B == 2 pages on 16KB Apple Silicon */
    const size_t mat_bytes = (size_t)M * (size_t)N * sizeof(double);
    if (mat_bytes >= ps && (mat_bytes % ps) == 0) {
        double *A = NULL, *B = NULL, *C_got = NULL, *C_ref = NULL;
        CHECK(posix_memalign((void **)&A, ps, mat_bytes) == 0 &&
              posix_memalign((void **)&B, ps, mat_bytes) == 0 &&
              posix_memalign((void **)&C_got, ps, mat_bytes) == 0 &&
              posix_memalign((void **)&C_ref, ps, mat_bytes) == 0,
              "page-aligned alloc");
        for (int i = 0; i < M * K; i++) A[i] = rand_unit(&rng);
        for (int i = 0; i < K * N; i++) B[i] = rand_unit(&rng);
        for (int i = 0; i < M * N; i++) C_got[i] = C_ref[i] = rand_unit(&rng);

        ozaki_metal_gemm_info_t info;
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
                                     M, N, K, -1.0, A, M, B, N, 1.0, C_got, M, &opt, &info) == 0,
              "NoCopy ColMajor NT alpha=-1 beta=1");
        CHECK(ozaki_dgemm_blas_ref(OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
                                   M, N, K, -1.0, A, M, B, N, 1.0, C_ref, M,
                                   14, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 0) == 0,
              "ref NoCopy ColMajor");
        CHECK(info.packed_a == 0 && info.packed_b == 0 && info.packed_c == 0,
              "NoCopy zero packing expected (got %d,%d,%d)", info.packed_a, info.packed_b, info.packed_c);
        CHECK(memcmp(C_got, C_ref, mat_bytes) == 0, "NoCopy ColMajor bit-exact vs C11 ref");
        free(A); free(B); free(C_got); free(C_ref);
    }
}

/* ============================================================================
 * Group 3: Alpha/Beta Sweep, Single-vs-Double Rounding, Signed Zero, beta=0 NaN
 * ============================================================================ */

static void test_group3_alpha_beta_and_rounding(ozaki_metal_ctx_t *ctx) {
    printf("[Group 3] Alpha/beta sweep, single-vs-double rounding, signed zeros...\n");

    const double alphas[] = {0.0, -0.0, 1.0, -1.0, 0.5, -2.0, 1.5, 0.1, -0.375, 1e-300, 1e300, DBL_MIN};
    const double betas[]  = {0.0, -0.0, 1.0, -1.0, 0.25, 0.1, -3.5};
    const int M = 13, N = 11, K = 19;
    double A[13 * 19], B[19 * 11], C0[13 * 11], C_got[13 * 11], C_ref[13 * 11];
    uint64_t rng = 0x1122334455667788ULL;
    for (int i = 0; i < M * K; i++) A[i] = rand_unit(&rng);
    for (int i = 0; i < K * N; i++) B[i] = rand_unit(&rng);
    for (int i = 0; i < M * N; i++) C0[i] = rand_unit(&rng);

    ozaki_metal_gemm_options_t opt;
    ozaki_metal_gemm_options_init(&opt);
    opt.backend = OZAKI_BACKEND_METAL;
    opt.s = 14;

    for (size_t ai = 0; ai < sizeof(alphas) / sizeof(alphas[0]); ai++) {
        for (size_t bi = 0; bi < sizeof(betas) / sizeof(betas[0]); bi++) {
            memcpy(C_got, C0, sizeof(C0));
            memcpy(C_ref, C0, sizeof(C0));
            int rc_gpu = ozaki_metal_dgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M, N, K, alphas[ai], A, K, B, N, betas[bi], C_got, N, &opt, NULL);
            int rc_ref = ozaki_dgemm_blas_ref(
                OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M, N, K, alphas[ai], A, K, B, N, betas[bi], C_ref, N,
                14, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0);
            CHECK(rc_gpu == 0 && rc_ref == 0,
                  "alpha=%g beta=%g rc_gpu=%d rc_ref=%d", alphas[ai], betas[bi], rc_gpu, rc_ref);
            CHECK(memcmp(C_got, C_ref, sizeof(C0)) == 0,
                  "alpha=%g beta=%g bit mismatch", alphas[ai], betas[bi]);
        }
    }

    /* Non-vacuous single-vs-double rounding discriminator:
     * A = [[2^27 + 2]], B = [[2^27 + 1]], alpha = 1.5, beta = 0.0
     * Exact Q = 2^54 + 3*2^27 + 2 -> RNE(1.5*Q) = 0x4358000009000001
     * Double-rounded RNE(1.5*RNE(Q)) = 0x4358000009000000 (differs in LSB!) */
    const double a_disc = (double)((1ULL << 27) + 2ULL);
    const double b_disc = (double)((1ULL << 27) + 1ULL);
    const uint64_t expected_single = 0x4358000009000001ULL;
    const uint64_t expected_double = 0x4358000009000000ULL;
    CHECK(f64_bits(1.5 * (a_disc * b_disc)) == expected_double, "sanity check double-rounded value");
    const int disc_s[3] = {10, 14, 16};
    for (int i = 0; i < 3; i++) {
        opt.s = disc_s[i];
        double c_gpu = 0.0, c_ref = 0.0;
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     1, 1, 1, 1.5, &a_disc, 1, &b_disc, 1, 0.0, &c_gpu, 1, &opt, NULL) == 0,
              "discriminator s=%d GPU", disc_s[i]);
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   1, 1, 1, 1.5, &a_disc, 1, &b_disc, 1, 0.0, &c_ref, 1,
                                   disc_s[i], OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 0) == 0,
              "discriminator s=%d ref", disc_s[i]);
        CHECK(f64_bits(c_gpu) == expected_single && f64_bits(c_ref) == expected_single,
              "single-rounding s=%d got=0x%016llx ref=0x%016llx expected=0x%016llx",
              disc_s[i], (unsigned long long)f64_bits(c_gpu),
              (unsigned long long)f64_bits(c_ref), (unsigned long long)expected_single);
    }

    /* Exact Z == 0 with negative alpha -> +0.0; underflow nonzero with negative alpha -> -0.0 */
    opt.s = 14;
    double az[2] = {1.0, -1.0}, bz[2] = {1.0, 1.0}, cz_gpu = -1.0, cz_ref = -1.0;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 1, 1, 2, -1.0, az, 2, bz, 1, 0.0, &cz_gpu, 1, &opt, NULL) == 0 &&
          ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                               1, 1, 2, -1.0, az, 2, bz, 1, 0.0, &cz_ref, 1,
                               14, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0) == 0,
          "signed zero exact Z=0");
    CHECK(f64_bits(cz_gpu) == 0ULL && f64_bits(cz_ref) == 0ULL,
          "Z=0 alpha=-1 must be +0.0 (got 0x%016llx)", (unsigned long long)f64_bits(cz_gpu));

    double au = 0x1p-600, bu = 0x1p-600, cu_gpu = 1.0, cu_ref = 1.0;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 1, 1, 1, -1.0, &au, 1, &bu, 1, 0.0, &cu_gpu, 1, &opt, NULL) == 0 &&
          ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                               1, 1, 1, -1.0, &au, 1, &bu, 1, 0.0, &cu_ref, 1,
                               14, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0) == 0,
          "signed zero underflow");
    CHECK(f64_bits(cu_gpu) == 0x8000000000000000ULL && f64_bits(cu_ref) == 0x8000000000000000ULL,
          "nonzero underflow alpha=-1 must be -0.0 (got 0x%016llx)",
          (unsigned long long)f64_bits(cu_gpu));

    /* beta == 0.0 MUST ignore NaN/Inf-poisoned C0 */
    for (int i = 0; i < M * N; i++) {
        C_got[i] = (i % 3 == 0) ? NAN : ((i % 3 == 1) ? INFINITY : -INFINITY);
        C_ref[i] = C_got[i];
    }
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 M, N, K, 1.5, A, K, B, N, 0.0, C_got, N, &opt, NULL) == 0 &&
          ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                               M, N, K, 1.5, A, K, B, N, 0.0, C_ref, N,
                               14, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0) == 0,
          "beta=0 ignores poisoned C0");
    CHECK(memcmp(C_got, C_ref, sizeof(C0)) == 0, "beta=0 poisoned C0 exact match");
}

/* ============================================================================
 * Group 4: Swizzle, Panels (Row & ColMajor), FAST/ACCU, CRT Modes, K=1025
 * ============================================================================ */

static void test_group4_swizzle_panels_modes(ozaki_metal_ctx_t *ctx) {
    printf("[Group 4] Swizzle {0..4}, panels (slots=2), FAST/ACCU, CRT modes, K=1025...\n");

    uint64_t rng = 0xabcdef0123456789ULL;
    const double qnan = bits_f64(0x7ff80000deadbeefULL);

    /* 4a. Swizzle {0..4} on partial rightmost bands: 131 x 165 x 67 */
    {
        const int M = 131, N = 165, K = 67;
        double *A = (double *)malloc((size_t)M * K * sizeof(double));
        double *B = (double *)malloc((size_t)K * N * sizeof(double));
        double *C0 = (double *)malloc((size_t)M * N * sizeof(double));
        double *C_base = (double *)malloc((size_t)M * N * sizeof(double));
        double *C_got = (double *)malloc((size_t)M * N * sizeof(double));
        for (int i = 0; i < M * K; i++) A[i] = rand_unit(&rng);
        for (int i = 0; i < K * N; i++) B[i] = rand_unit(&rng);
        for (int i = 0; i < M * N; i++) C0[i] = rand_unit(&rng);

        ozaki_metal_gemm_options_t opt;
        ozaki_metal_gemm_options_init(&opt);
        opt.backend = OZAKI_BACKEND_METAL;
        opt.s = 14;

        memcpy(C_base, C0, (size_t)M * N * sizeof(double));
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     M, N, K, -1.25, A, K, B, N, 0.5, C_base, N, &opt, NULL) == 0,
              "swizzle=0 baseline");
        for (int sw = 1; sw <= 4; sw++) {
            opt.tile_swizzle_log2 = sw;
            memcpy(C_got, C0, (size_t)M * N * sizeof(double));
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         M, N, K, -1.25, A, K, B, N, 0.5, C_got, N, &opt, NULL) == 0,
                  "swizzle=%d", sw);
            CHECK(memcmp(C_got, C_base, (size_t)M * N * sizeof(double)) == 0,
                  "swizzle=%d bit-exact vs swizzle=0", sw);
        }
        free(A); free(B); free(C0); free(C_base); free(C_got);
    }

    /* 4b. Panels (SERIAL_PANELS & DOUBLE_BUFFER slots=2) across RowMajor & ColMajor, beta=0 & beta!=0 */
    {
        const int M = 47, N = 39, K = 33;
        const ozaki_order_t orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
        const int schedules[2] = {OZAKI_METAL_SERIAL_PANELS, OZAKI_METAL_DOUBLE_BUFFER};
        const double betas[2] = {0.0, 0.7};

        for (int oi = 0; oi < 2; oi++) {
            int ao, ai, bo, bi, co, ci;
            phys_dims(orders[oi], OZAKI_NO_TRANS, M, K, &ao, &ai);
            phys_dims(orders[oi], OZAKI_TRANS, K, N, &bo, &bi);
            phys_dims(orders[oi], OZAKI_NO_TRANS, M, N, &co, &ci);
            int lda = ai + 5, ldb = bi + 7, ldc = ci + 9;

            double *A = (double *)malloc((size_t)ao * lda * sizeof(double));
            double *B = (double *)malloc((size_t)bo * ldb * sizeof(double));
            double *C0 = (double *)malloc((size_t)co * ldc * sizeof(double));
            double *C_got = (double *)malloc((size_t)co * ldc * sizeof(double));
            double *C_ref = (double *)malloc((size_t)co * ldc * sizeof(double));
            fill_strided_with_canaries(A, ao, ai, lda, &rng, qnan);
            fill_strided_with_canaries(B, bo, bi, ldb, &rng, qnan);
            fill_strided_with_canaries(C0, co, ci, ldc, &rng, qnan);

            for (int bi_idx = 0; bi_idx < 2; bi_idx++) {
                memcpy(C_ref, C0, (size_t)co * ldc * sizeof(double));
                CHECK(ozaki_dgemm_blas_ref(orders[oi], OZAKI_NO_TRANS, OZAKI_TRANS,
                                           M, N, K, 1.3, A, lda, B, ldb, betas[bi_idx], C_ref, ldc,
                                           16, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                           OZAKI_ENCODE_U32_BITOPS, 0) == 0,
                      "panel ref");

                for (int sc = 0; sc < 2; sc++) {
                    for (int scale_be = 0; scale_be < 2; scale_be++) {
                        ozaki_metal_gemm_options_t opt;
                        ozaki_metal_gemm_options_init(&opt);
                        opt.backend = OZAKI_BACKEND_METAL;
                        opt.schedule = schedules[sc];
                        opt.panel_rows = 11;
                        opt.scale_backend = scale_be;
                        opt.encode_backend = OZAKI_METAL_GPU;
                        opt.collect_timeline = (sc == 1 && scale_be == 1)
                            ? OZAKI_METAL_TIMELINE_STAGES : OZAKI_METAL_TIMELINE_FUSED;

                        ozaki_metal_stage_event_t ev[64];
                        ozaki_metal_gemm_info_t info;
                        memset(&info, 0, sizeof(info));
                        info.profile.events = ev;
                        info.profile.event_capacity = 64;

                        memcpy(C_got, C0, (size_t)co * ldc * sizeof(double));
                        CHECK(ozaki_metal_dgemm_blas(
                                  ctx, orders[oi], OZAKI_NO_TRANS, OZAKI_TRANS,
                                  M, N, K, 1.3, A, lda, B, ldb, betas[bi_idx], C_got, ldc,
                                  &opt, &info) == 0,
                              "panel order=%d sched=%d scale_be=%d beta=%g",
                              oi, schedules[sc], scale_be, betas[bi_idx]);
                        int diffs = compare_strided_bit_exact(C_got, C_ref, co, ci, ldc, qnan, 1);
                        CHECK(diffs == 0, "panel order=%d sched=%d scale_be=%d beta=%g diffs=%d",
                              oi, schedules[sc], scale_be, betas[bi_idx], diffs);
                        CHECK(info.profile.panel_count == 5,
                              "expected 5 panels (got %d)", info.profile.panel_count);
                        CHECK(info.profile.slot_count == (sc == 1 ? 2 : 1),
                              "expected slot_count %d (got %d)", sc == 1 ? 2 : 1, info.profile.slot_count);
                        CHECK(info.profile.event_count > 0, "timeline events recorded");
                    }
                }
            }
            free(A); free(B); free(C0); free(C_got); free(C_ref);
        }
    }

    /* 4c. FAST/ACCU x CRT modes (EXACT_INT, LIMB16, FIXED_MOD1_96, FIXED_MOD1_128, DF32) x CPU/GPU encode */
    {
        const int M = 19, N = 17, K = 23;
        double A[19 * 23], B[23 * 17], C0[19 * 17], C_got[19 * 17], C_ref[19 * 17];
        for (int i = 0; i < M * K; i++) A[i] = rand_unit(&rng);
        for (int i = 0; i < K * N; i++) B[i] = rand_unit(&rng);
        for (int i = 0; i < M * N; i++) C0[i] = rand_unit(&rng);

        const int scale_modes[2] = {OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU};
        const int crt_modes[5] = {
            OZAKI_CRT_EXACT_INT, OZAKI_CRT_LIMB16,
            OZAKI_CRT_FIXED_MOD1_96, OZAKI_CRT_FIXED_MOD1_128, OZAKI_CRT_DF32
        };
        const int s_for_crt[5] = {14, 14, 10, 14, 14};

        for (int sm = 0; sm < 2; sm++) {
            for (int cm = 0; cm < 5; cm++) {
                for (int enc_be = 0; enc_be < 2; enc_be++) {
                    ozaki_metal_gemm_options_t opt;
                    ozaki_metal_gemm_options_init(&opt);
                    opt.backend = OZAKI_BACKEND_METAL;
                    opt.s = s_for_crt[cm];
                    opt.scale_mode = scale_modes[sm];
                    opt.crt_mode = crt_modes[cm];
                    opt.scale_backend = OZAKI_METAL_GPU;
                    opt.encode_backend = enc_be;

                    memcpy(C_got, C0, sizeof(C0));
                    memcpy(C_ref, C0, sizeof(C0));
                    ozaki_metal_gemm_info_t info;
                    CHECK(ozaki_metal_dgemm_blas(
                              ctx, OZAKI_COL_MAJOR, OZAKI_TRANS, OZAKI_NO_TRANS,
                              M, N, K, -0.75, A, K, B, K, 0.25, C_got, M, &opt, &info) == 0,
                          "mode sm=%d cm=%d enc=%d GPU", sm, cm, enc_be);
                    CHECK(ozaki_dgemm_blas_ref(
                              OZAKI_COL_MAJOR, OZAKI_TRANS, OZAKI_NO_TRANS,
                              M, N, K, -0.75, A, K, B, K, 0.25, C_ref, M,
                              opt.s, (ozaki_scale_mode_t)scale_modes[sm],
                              (ozaki_crt_mode_t)crt_modes[cm], OZAKI_ENCODE_U32_BITOPS, 0) == 0,
                          "mode sm=%d cm=%d enc=%d ref", sm, cm, enc_be);
                    CHECK(memcmp(C_got, C_ref, sizeof(C0)) == 0,
                          "mode sm=%d cm=%d enc=%d bit-exact mismatch", sm, cm, enc_be);
                }
            }
        }
    }

    /* 4d. Cross-K-block K = 1025 (> M2 safe k_block 1024) */
    {
        const int M = 9, N = 11, K = 1025;
        double *A = (double *)malloc((size_t)M * K * sizeof(double));
        double *B = (double *)malloc((size_t)K * N * sizeof(double));
        double C0[9 * 11], C_got[9 * 11], C_ref[9 * 11];
        for (int i = 0; i < M * K; i++) A[i] = rand_unit(&rng) * 0.25;
        for (int i = 0; i < K * N; i++) B[i] = rand_unit(&rng) * 0.25;
        for (int i = 0; i < M * N; i++) C0[i] = rand_unit(&rng);
        memcpy(C_got, C0, sizeof(C0));
        memcpy(C_ref, C0, sizeof(C0));

        ozaki_metal_gemm_options_t opt;
        ozaki_metal_gemm_options_init(&opt);
        opt.backend = OZAKI_BACKEND_METAL;
        opt.s = 14;
        opt.tile_swizzle_log2 = 2;

        ozaki_metal_gemm_info_t info;
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     M, N, K, -1.5, A, K, B, N, 0.25, C_got, N, &opt, &info) == 0,
              "K=1025 GPU");
        CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                   M, N, K, -1.5, A, K, B, N, 0.25, C_ref, N,
                                   14, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                   OZAKI_ENCODE_U32_BITOPS, 0) == 0,
              "K=1025 ref");
        CHECK(memcmp(C_got, C_ref, sizeof(C0)) == 0, "K=1025 bit-exact mismatch");
        CHECK(info.profile.k_block_count >= 1, "K=1025 k_block_count=%d", info.profile.k_block_count);
        free(A); free(B);
    }
}

/* ============================================================================
 * Group 5: M/N/K=0, alpha=0, Overlap Rejection, Non-Finite METAL vs AUTO
 * ============================================================================ */

static void test_group5_edges_overlap_nonfinite(ozaki_metal_ctx_t *ctx) {
    printf("[Group 5] M/N/K=0, alpha=0, overlap rejection, non-finite METAL vs AUTO...\n");

    ozaki_metal_gemm_options_t opt_metal, opt_auto;
    ozaki_metal_gemm_options_init(&opt_metal);
    opt_metal.backend = OZAKI_BACKEND_METAL;
    ozaki_metal_gemm_options_init(&opt_auto);
    opt_auto.backend = OZAKI_BACKEND_AUTO;
    opt_auto.auto_min_flops = 1; /* Force AUTO onto Metal so non-finite triggers fallback */

    ozaki_metal_gemm_info_t info;

    /* 5a. M==0 || N==0 with NULL pointers */
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 0, 5, 7, 1.0, NULL, 7, NULL, 5, 1.0, NULL, 5, &opt_metal, &info) == 0,
          "M=0 NULL ptrs");
    CHECK(info.actual_backend == OZAKI_BACKEND_CPU_NEON &&
          info.precision_semantics == OZAKI_PRECISION_NONE && info.actual_s == 0,
          "M=0 info telemetry");
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 5, 0, 7, 1.0, NULL, 5, NULL, 7, 1.0, NULL, 5, &opt_auto, &info) == 0,
          "N=0 NULL ptrs");
    CHECK(info.precision_semantics == OZAKI_PRECISION_NONE && info.actual_s == 0,
          "N=0 info telemetry");

    /* 5b. K==0 and alpha==0.0 with NULL A, B */
    {
        const double qnan = bits_f64(0x7ff8000011223344ULL);
        double C[4 * 6];
        for (int i = 0; i < 4 * 6; i++) C[i] = (i % 6 < 4) ? (double)(i + 1) : qnan;
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     4, 4, 0, 2.5, NULL, 1, NULL, 4, -2.0, C, 6, &opt_metal, &info) == 0,
              "K=0 scale_c");
        CHECK(info.actual_backend == OZAKI_BACKEND_CPU_NEON &&
              info.precision_semantics == OZAKI_PRECISION_NATIVE_FP64 && info.actual_s == 0,
              "K=0 telemetry");
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 6; c++) {
                if (c < 4) CHECK(C[r * 6 + c] == -2.0 * (double)(r * 6 + c + 1), "K=0 value");
                else CHECK(f64_bits(C[r * 6 + c]) == f64_bits(qnan), "K=0 canary untouched");
            }
        }
        /* alpha == 0, beta == 0 zeroes NaN-poisoned active C without reading it */
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++) C[r * 6 + c] = NAN;
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     4, 4, 5, 0.0, NULL, 5, NULL, 4, 0.0, C, 6, &opt_metal, &info) == 0,
              "alpha=0 beta=0 NaN C0");
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++) CHECK(f64_bits(C[r * 6 + c]) == 0ULL, "alpha=0 beta=0 zeroed");

        /* K==0 with NaN alpha or NaN C0 (beta!=0): METAL rejects untouched, AUTO falls back */
        double C_nf[4] = {1.0, NAN, 3.0, 4.0};
        double C_save[4];
        memcpy(C_save, C_nf, sizeof(C_nf));
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     2, 2, 0, 1.0, NULL, 1, NULL, 2, 2.0, C_nf, 2, &opt_metal, &info) == -1,
              "K=0 NaN C0 METAL rejects");
        CHECK(memcmp(C_nf, C_save, sizeof(C_nf)) == 0, "K=0 NaN C0 METAL untouched");
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     2, 2, 0, 1.0, NULL, 1, NULL, 2, 2.0, C_nf, 2, &opt_auto, &info) == 0,
              "K=0 NaN C0 AUTO falls back");
        CHECK(info.fell_back_nonfinite == 1 && C_nf[0] == 2.0 && isnan(C_nf[1]),
              "K=0 NaN C0 AUTO fallback result");

        double C_k0[4] = {1.0, 2.0, 3.0, 4.0};
        memcpy(C_save, C_k0, sizeof(C_k0));
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     2, 2, 0, NAN, NULL, 1, NULL, 2, 3.0, C_k0, 2, &opt_metal, &info) == -1,
              "K=0 NaN alpha METAL rejects");
        CHECK(memcmp(C_k0, C_save, sizeof(C_k0)) == 0, "K=0 NaN alpha METAL untouched");
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     2, 2, 0, NAN, NULL, 1, NULL, 2, 3.0, C_k0, 2, &opt_auto, &info) == 0,
              "K=0 NaN alpha AUTO falls back");
        CHECK(info.fell_back_nonfinite == 1 && C_k0[0] == 3.0, "K=0 NaN alpha AUTO fallback");
    }

    /* 5c. Overlap rejection (C==A, C==B, partial overlap) vs disjoint 2D submatrices (LU pattern) */
    {
        double buf[64];
        for (int i = 0; i < 64; i++) buf[i] = (double)(i + 1) * 0.25;
        double saved[64];
        memcpy(saved, buf, sizeof(buf));

        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     4, 4, 4, 1.0, buf, 4, buf + 16, 4, 0.0, buf, 4, &opt_metal, NULL) == -1,
              "C==A rejected");
        CHECK(memcmp(buf, saved, sizeof(buf)) == 0, "C==A untouched");
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     4, 4, 4, 1.0, buf, 4, buf + 16, 4, 0.0, buf + 16, 4, &opt_metal, NULL) == -1,
              "C==B rejected");
        CHECK(memcmp(buf, saved, sizeof(buf)) == 0, "C==B untouched");
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     4, 4, 4, 1.0, buf, 4, buf + 20, 4, 0.0, buf + 10, 4, &opt_metal, NULL) == -1,
              "partial overlap rejected");
        CHECK(memcmp(buf, saved, sizeof(buf)) == 0, "partial overlap untouched");

        /* Disjoint 2D submatrices inside single ColMajor 8x8 matrix (L21, U12, A22 with ld=8) */
        double lu_gpu[64], lu_ref[64];
        memcpy(lu_gpu, saved, sizeof(saved));
        memcpy(lu_ref, saved, sizeof(saved));
        const int nb = 3, rem = 5, N = 8;
        /* L21 = mat[nb:N, 0:nb], U12 = mat[0:nb, nb:N], A22 = mat[nb:N, nb:N] */
        CHECK(ozaki_metal_dgemm_blas(
                  ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                  rem, rem, nb, -1.0,
                  lu_gpu + nb, N,
                  lu_gpu + nb * N, N,
                  1.0, lu_gpu + nb * N + nb, N, &opt_metal, NULL) == 0,
              "disjoint 2D LU submatrices accepted");
        CHECK(ozaki_dgemm_blas_ref(
                  OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                  rem, rem, nb, -1.0,
                  lu_ref + nb, N,
                  lu_ref + nb * N, N,
                  1.0, lu_ref + nb * N + nb, N,
                  opt_metal.s, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0) == 0,
              "ref disjoint 2D LU submatrices");
        CHECK(memcmp(lu_gpu, lu_ref, sizeof(lu_gpu)) == 0, "disjoint 2D LU bit-exact");

        /* Exact strided overlap with differing ld:
         * 1) Disjoint A={0,8} (lda=8) vs C={2,6} (ldc=4) MUST succeed */
        {
            double ac[10];
            for (int i = 0; i < 10; i++) ac[i] = -99.0;
            ac[0] = 2.0;
            ac[8] = 4.0;
            const double b1 = 3.0;
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         2, 1, 1, 1.0, ac, 8, &b1, 1, 0.0, ac + 2, 4,
                                         &opt_metal, NULL) == 0,
                  "Metal disjoint diff-ld A={0,8} C={2,6} accepted");
            CHECK(ac[0] == 2.0 && ac[8] == 4.0 && ac[2] == 6.0 && ac[6] == 12.0 &&
                  ac[1] == -99.0 && ac[3] == -99.0 && ac[4] == -99.0 && ac[5] == -99.0 &&
                  ac[7] == -99.0 && ac[9] == -99.0,
                  "Metal disjoint diff-ld exact output & untouched gaps");
        }
        /* 2) Disjoint interleaved same-ld A={0,4} vs C={1,5} (ld=4) MUST succeed */
        {
            double ac[8];
            for (int i = 0; i < 8; i++) ac[i] = -42.0;
            ac[0] = 5.0;
            ac[4] = 9.0;
            const double b1 = 2.0;
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         2, 1, 1, 1.0, ac, 4, &b1, 1, 0.0, ac + 1, 4,
                                         &opt_metal, NULL) == 0,
                  "Metal interleaved same-ld A={0,4} C={1,5} accepted");
            CHECK(ac[0] == 5.0 && ac[4] == 9.0 && ac[1] == 10.0 && ac[5] == 18.0 &&
                  ac[2] == -42.0 && ac[3] == -42.0 && ac[6] == -42.0 && ac[7] == -42.0,
                  "Metal interleaved same-ld exact output & untouched gaps");
        }
        /* 3) Genuine differing-ld overlaps MUST still be rejected with buffer untouched */
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     3, 2, 2, 1.0, buf, 8, buf + 40, 2, 0.0, buf + 2, 6,
                                     &opt_metal, NULL) == -1,
              "Metal diff-ld genuine overlap {8,9} rejected");
        CHECK(memcmp(buf, saved, sizeof(buf)) == 0, "Metal diff-ld genuine overlap untouched");
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_TRANS, OZAKI_NO_TRANS,
                                     4, 1, 2, 1.0, buf, 10, buf + 40, 1, 0.0, buf + 5, 3,
                                     &opt_metal, NULL) == -1,
              "Metal diff-ld wide-slice straddle overlap rejected");
        CHECK(memcmp(buf, saved, sizeof(buf)) == 0, "Metal diff-ld straddle overlap untouched");
    }

    /* 5d. Non-finite in A, B, C0 (beta!=0), alpha, beta: METAL untouched vs AUTO IEEE-754 fallback */
    {
        unsetenv("OZAKI_BACKEND");
        unsetenv("OZAKI_AUTO_FALLBACK_CPU");
        const int expected_auto_cpu = ozaki_cpu_resolve_auto_backend(0);
        const int M = 8, N = 8, K = 8;
        double A[64], B[64], C0[64], C_got[64], C_save[64];
        for (int i = 0; i < 64; i++) {
            A[i] = 1.0 + 0.01 * i;
            B[i] = 2.0 - 0.01 * i;
            C0[i] = 3.0 + 0.02 * i;
        }
        const double bad_vals[3] = {NAN, INFINITY, -INFINITY};
        for (int scale_mode = 0; scale_mode < 2; scale_mode++) {
            for (int scale_be = 0; scale_be < 2; scale_be++) {
                opt_metal.scale_mode = scale_mode;
                opt_metal.scale_backend = scale_be;
                opt_auto.scale_mode = scale_mode;
                opt_auto.scale_backend = scale_be;

                for (int which = 0; which < 5; which++) {
                    double A_t[64], B_t[64];
                    memcpy(A_t, A, sizeof(A));
                    memcpy(B_t, B, sizeof(B));
                    memcpy(C_got, C0, sizeof(C0));
                    double alpha = 1.5, beta = 0.5;
                    double bv = bad_vals[(which + scale_mode + scale_be) % 3];
                    if (which == 0) A_t[37] = bv;
                    else if (which == 1) B_t[41] = bv;
                    else if (which == 2) C_got[29] = bv;
                    else if (which == 3) alpha = bv;
                    else beta = bv;
                    memcpy(C_save, C_got, sizeof(C_got));

                    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                                 M, N, K, alpha, A_t, K, B_t, N, beta, C_got, N,
                                                 &opt_metal, &info) == -1,
                          "non-finite which=%d sm=%d sbe=%d METAL rejects", which, scale_mode, scale_be);
                    CHECK(memcmp(C_got, C_save, sizeof(C_got)) == 0,
                          "non-finite which=%d sm=%d sbe=%d METAL C untouched", which, scale_mode, scale_be);

                    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                                 M, N, K, alpha, A_t, K, B_t, N, beta, C_got, N,
                                                 &opt_auto, &info) == 0,
                          "non-finite which=%d sm=%d sbe=%d AUTO fallback", which, scale_mode, scale_be);
                    CHECK(info.fell_back_nonfinite == 1 &&
                          info.actual_backend == expected_auto_cpu &&
                          info.precision_semantics == OZAKI_PRECISION_NATIVE_FP64,
                          "non-finite AUTO telemetry (which=%d fb=%d be=%d exp=%d)",
                          which, info.fell_back_nonfinite, info.actual_backend, expected_auto_cpu);
                    int any_nf = 0;
                    for (int i = 0; i < 64; i++) {
                        if (!isfinite(C_got[i])) { any_nf = 1; break; }
                    }
                    CHECK(any_nf == 1, "non-finite AUTO propagated IEEE-754 NaN/Inf (which=%d)", which);
                }
            }
        }
        /* Context remains reusable after non-finite errors */
        memcpy(C_got, C0, sizeof(C0));
        opt_metal.scale_mode = OZAKI_SCALE_FAST;
        opt_metal.scale_backend = OZAKI_METAL_GPU;
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     M, N, K, 1.0, A, K, B, N, 0.0, C_got, N, &opt_metal, &info) == 0,
              "ctx reusable after non-finite errors");
    }
}

/* ============================================================================
 * Group 6: Chip-Aware AUTO Dispatch, CPU Backends, & Env Overrides
 * ============================================================================ */

static void test_group6_dispatch_and_env(ozaki_metal_ctx_t *ctx) {
    printf("[Group 6] Chip-aware AUTO dispatch, CPU_NEON/ACCELERATE/OPENBLAS, env overrides...\n");

    const int M = 16, N = 16, K = 16;
    const uint64_t flops = 2ULL * M * N * K;
    double A[256], B[256], C_neon[256], C_acc[256], C_ob[256], C_auto[256];
    uint64_t rng = 0x55aa55aa12345678ULL;
    for (int i = 0; i < 256; i++) {
        A[i] = rand_unit(&rng);
        B[i] = rand_unit(&rng);
    }

    unsetenv("OZAKI_BACKEND");
    unsetenv("OZAKI_AUTO_FALLBACK_CPU");
    unsetenv("OZAKI_AUTO_MIN_FLOPS");
    unsetenv("OZAKI_TILE_SWIZZLE_LOG2");

    ozaki_metal_gemm_options_t opt;
    ozaki_metal_gemm_info_t info;

    /* Explicit CPU_NEON */
    ozaki_metal_gemm_options_init(&opt);
    opt.backend = OZAKI_BACKEND_CPU_NEON;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 M, N, K, 1.25, A, K, B, N, 0.0, C_neon, N, &opt, &info) == 0,
          "explicit CPU_NEON");
    CHECK(info.actual_backend == OZAKI_BACKEND_CPU_NEON &&
          info.precision_semantics == OZAKI_PRECISION_NATIVE_FP64 && info.actual_s == 0,
          "CPU_NEON info");

    /* Explicit ACCELERATE */
    if (ozaki_cpu_accelerate_available()) {
        opt.backend = OZAKI_BACKEND_ACCELERATE;
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     M, N, K, 1.25, A, K, B, N, 0.0, C_acc, N, &opt, &info) == 0,
              "explicit ACCELERATE");
        CHECK(info.actual_backend == OZAKI_BACKEND_ACCELERATE &&
              info.precision_semantics == OZAKI_PRECISION_NATIVE_FP64,
              "ACCELERATE info");
        double max_diff = 0.0;
        for (int i = 0; i < 256; i++) {
            double d = fabs(C_acc[i] - C_neon[i]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff < 1e-12, "ACCELERATE vs CPU_NEON max_diff=%g", max_diff);
    }

    /* Explicit OPENBLAS (runs if available, else returns -1 cleanly) */
    opt.backend = OZAKI_BACKEND_OPENBLAS;
    int rc_ob = ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                       M, N, K, 1.25, A, K, B, N, 0.0, C_ob, N, &opt, &info);
    if (ozaki_cpu_openblas_available()) {
        CHECK(rc_ob == 0 && info.actual_backend == OZAKI_BACKEND_OPENBLAS &&
              info.precision_semantics == OZAKI_PRECISION_NATIVE_FP64,
              "explicit OPENBLAS available");
        double max_diff = 0.0;
        for (int i = 0; i < 256; i++) {
            double d = fabs(C_ob[i] - C_neon[i]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff < 1e-12, "OPENBLAS vs CPU_NEON max_diff=%g", max_diff);
    } else {
        CHECK(rc_ob == -1, "unavailable OPENBLAS returns -1");
    }

    /* Chip-aware AUTO dispatch (Option A: OpenBLAS -> Accelerate -> CPU_NEON) */
    const int expected_auto_cpu = ozaki_cpu_resolve_auto_backend(0);
    CHECK(expected_auto_cpu == OZAKI_BACKEND_OPENBLAS ||
          expected_auto_cpu == OZAKI_BACKEND_ACCELERATE ||
          expected_auto_cpu == OZAKI_BACKEND_CPU_NEON,
          "Option A resolved auto CPU backend is valid (%d)", expected_auto_cpu);

    ozaki_metal_gemm_options_init(&opt);
    opt.backend = OZAKI_BACKEND_AUTO;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 M, N, K, 1.25, A, K, B, N, 0.0, C_auto, N, &opt, &info) == 0,
          "AUTO small defaults to Option A CPU");
    CHECK(info.actual_backend == expected_auto_cpu &&
          info.precision_semantics == OZAKI_PRECISION_NATIVE_FP64,
          "AUTO default on small/M2 -> Option A CPU (got %d expected %d)",
          info.actual_backend, expected_auto_cpu);

    opt.auto_min_flops = flops;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 M, N, K, 1.25, A, K, B, N, 0.0, C_auto, N, &opt, &info) == 0,
          "AUTO with auto_min_flops == flops -> METAL");
    CHECK(info.actual_backend == OZAKI_BACKEND_METAL &&
          info.precision_semantics == OZAKI_PRECISION_EMULATED_INT8 && info.actual_s == 16,
          "AUTO auto_min_flops == flops chose METAL");

    opt.auto_min_flops = flops + 1;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 M, N, K, 1.25, A, K, B, N, 0.0, C_auto, N, &opt, &info) == 0,
          "AUTO with auto_min_flops == flops+1 -> Option A CPU");
    CHECK(info.actual_backend == expected_auto_cpu,
          "AUTO auto_min_flops == flops+1 chose Option A CPU (got %d expected %d)",
          info.actual_backend, expected_auto_cpu);

    /* Env overrides ONLY apply when options->backend == AUTO */
    setenv("OZAKI_BACKEND", "metal", 1);
    ozaki_metal_gemm_options_init(&opt);
    opt.backend = OZAKI_BACKEND_AUTO;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 M, N, K, 1.25, A, K, B, N, 0.0, C_auto, N, &opt, &info) == 0 &&
          info.actual_backend == OZAKI_BACKEND_METAL,
          "OZAKI_BACKEND=metal overrides AUTO");

    opt.backend = OZAKI_BACKEND_CPU_NEON;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 M, N, K, 1.25, A, K, B, N, 0.0, C_auto, N, &opt, &info) == 0 &&
          info.actual_backend == OZAKI_BACKEND_CPU_NEON,
          "OZAKI_BACKEND ignored for explicit CPU_NEON");

    unsetenv("OZAKI_BACKEND");
    setenv("OZAKI_AUTO_MIN_FLOPS", "1", 1);
    setenv("OZAKI_TILE_SWIZZLE_LOG2", "2", 1);
    ozaki_metal_gemm_options_init(&opt);
    opt.backend = OZAKI_BACKEND_AUTO;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 M, N, K, 1.25, A, K, B, N, 0.0, C_auto, N, &opt, &info) == 0 &&
          info.actual_backend == OZAKI_BACKEND_METAL,
          "OZAKI_AUTO_MIN_FLOPS=1 + OZAKI_TILE_SWIZZLE_LOG2=2 under AUTO");

    unsetenv("OZAKI_AUTO_MIN_FLOPS");
    setenv("OZAKI_TILE_SWIZZLE_LOG2", "0", 1);
    ozaki_metal_gemm_options_init(&opt);
    opt.backend = OZAKI_BACKEND_METAL;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 M, N, K, 1.25, A, K, B, N, 0.0, C_auto, N, &opt, &info) == 0 &&
          info.actual_backend == OZAKI_BACKEND_METAL,
          "OZAKI_TILE_SWIZZLE_LOG2=0 accepted under explicit METAL");

    setenv("OZAKI_TILE_SWIZZLE_LOG2", "9", 1);
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 M, N, K, 1.25, A, K, B, N, 0.0, C_auto, N, &opt, &info) == -1,
          "invalid OZAKI_TILE_SWIZZLE_LOG2=9 rejected under METAL when tile_swizzle_log2==0");
    opt.backend = OZAKI_BACKEND_CPU_NEON;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 M, N, K, 1.25, A, K, B, N, 0.0, C_auto, N, &opt, &info) == 0 &&
          info.actual_backend == OZAKI_BACKEND_CPU_NEON,
          "invalid OZAKI_TILE_SWIZZLE_LOG2 ignored under explicit CPU_NEON");
    unsetenv("OZAKI_TILE_SWIZZLE_LOG2");

    /* OZAKI_AUTO_FALLBACK_CPU takes effect directly with ozaki_metal_gemm_options_init() */
    setenv("OZAKI_AUTO_FALLBACK_CPU", "cpu_neon", 1);
    ozaki_metal_gemm_options_init(&opt);
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 M, N, K, 1.25, A, K, B, N, 0.0, C_auto, N, &opt, &info) == 0 &&
          info.actual_backend == OZAKI_BACKEND_CPU_NEON,
          "OZAKI_AUTO_FALLBACK_CPU=cpu_neon overrides Option A with options_init()");

    if (ozaki_cpu_accelerate_available()) {
        setenv("OZAKI_AUTO_FALLBACK_CPU", "accelerate", 1);
        ozaki_metal_gemm_options_init(&opt);
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     M, N, K, 1.25, A, K, B, N, 0.0, C_auto, N, &opt, &info) == 0 &&
              info.actual_backend == OZAKI_BACKEND_ACCELERATE,
              "OZAKI_AUTO_FALLBACK_CPU=accelerate with options_init()");
        /* Explicit non-zero cpu_fallback_backend takes precedence over env */
        opt.cpu_fallback_backend = OZAKI_BACKEND_CPU_NEON;
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     M, N, K, 1.25, A, K, B, N, 0.0, C_auto, N, &opt, &info) == 0 &&
              info.actual_backend == OZAKI_BACKEND_CPU_NEON,
              "explicit cpu_fallback_backend=CPU_NEON overrides OZAKI_AUTO_FALLBACK_CPU");
    }
    if (ozaki_cpu_openblas_available()) {
        setenv("OZAKI_AUTO_FALLBACK_CPU", "openblas", 1);
        ozaki_metal_gemm_options_init(&opt);
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     M, N, K, 1.25, A, K, B, N, 0.0, C_auto, N, &opt, &info) == 0 &&
              info.actual_backend == OZAKI_BACKEND_OPENBLAS,
              "OZAKI_AUTO_FALLBACK_CPU=openblas with options_init()");
    }
    setenv("OZAKI_AUTO_FALLBACK_CPU", "bogus_backend", 1);
    ozaki_metal_gemm_options_init(&opt);
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 M, N, K, 1.25, A, K, B, N, 0.0, C_auto, N, &opt, &info) == -1,
          "invalid OZAKI_AUTO_FALLBACK_CPU rejected with options_init()");
    setenv("OZAKI_AUTO_FALLBACK_CPU", "auto", 1);
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 M, N, K, 1.25, A, K, B, N, 0.0, C_auto, N, &opt, &info) == -1,
          "OZAKI_AUTO_FALLBACK_CPU=auto rejected");
    unsetenv("OZAKI_AUTO_FALLBACK_CPU");

    /* alpha == 0.0 || K == 0 under AUTO honors cpu_fallback_backend (Option A, env, & explicit) */
    {
        const double qnan = bits_f64(0x7ff8000011223344ULL);
        double C_z[4 * 6], C_z_bak[4 * 6];
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 6; c++) {
                C_z[r * 6 + c] = (c < 4) ? (double)(r * 4 + c + 1) : qnan;
            }
        }
        memcpy(C_z_bak, C_z, sizeof(C_z));

        /* Option A default (cpu_fallback_backend == 0) with K == 0, A == NULL, B == NULL */
        ozaki_metal_gemm_options_init(&opt);
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     4, 4, 0, 2.5, NULL, 1, NULL, 4, -2.0, C_z, 6, &opt, &info) == 0,
              "AUTO K=0 Option A succeeds");
        CHECK(info.actual_backend == expected_auto_cpu &&
              info.precision_semantics == OZAKI_PRECISION_NATIVE_FP64 &&
              info.actual_s == 0 && info.fell_back_nonfinite == 0,
              "AUTO K=0 Option A telemetry (be=%d exp=%d fb=%d)",
              info.actual_backend, expected_auto_cpu, info.fell_back_nonfinite);
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 6; c++) {
                if (c < 4) CHECK(C_z[r * 6 + c] == -2.0 * C_z_bak[r * 6 + c], "AUTO K=0 scale val");
                else CHECK(f64_bits(C_z[r * 6 + c]) == f64_bits(qnan), "AUTO K=0 canary");
            }
        }

        /* alpha == 0.0, beta == 0.0 with NaN-poisoned active C under AUTO Option A */
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) C_z[r * 6 + c] = NAN;
        }
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     4, 4, 5, 0.0, NULL, 5, NULL, 4, 0.0, C_z, 6, &opt, &info) == 0,
              "AUTO alpha=0 beta=0 Option A ignores NaN C0");
        CHECK(info.actual_backend == expected_auto_cpu && info.fell_back_nonfinite == 0,
              "AUTO alpha=0 beta=0 Option A telemetry (be=%d exp=%d fb=%d)",
              info.actual_backend, expected_auto_cpu, info.fell_back_nonfinite);
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) CHECK(f64_bits(C_z[r * 6 + c]) == 0ULL, "AUTO alpha=0 zero");
            for (int c = 4; c < 6; c++) CHECK(f64_bits(C_z[r * 6 + c]) == f64_bits(qnan), "AUTO alpha=0 canary");
        }

        /* OZAKI_AUTO_FALLBACK_CPU=cpu_neon with K == 0 */
        memcpy(C_z, C_z_bak, sizeof(C_z));
        setenv("OZAKI_AUTO_FALLBACK_CPU", "cpu_neon", 1);
        ozaki_metal_gemm_options_init(&opt);
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     4, 4, 0, 1.0, NULL, 1, NULL, 4, 3.0, C_z, 6, &opt, &info) == 0 &&
              info.actual_backend == OZAKI_BACKEND_CPU_NEON && info.fell_back_nonfinite == 0,
              "AUTO K=0 honors OZAKI_AUTO_FALLBACK_CPU=cpu_neon");
        unsetenv("OZAKI_AUTO_FALLBACK_CPU");

        /* Explicit cpu_fallback_backend = ACCELERATE with alpha == 0.0 and K == 0 */
        if (ozaki_cpu_accelerate_available()) {
            memcpy(C_z, C_z_bak, sizeof(C_z));
            ozaki_metal_gemm_options_init(&opt);
            opt.cpu_fallback_backend = OZAKI_BACKEND_ACCELERATE;
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         4, 4, 5, 0.0, NULL, 5, NULL, 4, 2.0, C_z, 6, &opt, &info) == 0 &&
                  info.actual_backend == OZAKI_BACKEND_ACCELERATE && info.fell_back_nonfinite == 0 &&
                  C_z[0] == 2.0 * C_z_bak[0],
                  "AUTO alpha=0 honors explicit cpu_fallback=ACCELERATE");
        }

        /* Explicit cpu_fallback_backend = OPENBLAS with K == 0 */
        memcpy(C_z, C_z_bak, sizeof(C_z));
        ozaki_metal_gemm_options_init(&opt);
        opt.cpu_fallback_backend = OZAKI_BACKEND_OPENBLAS;
        int rc_z_ob = ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             4, 4, 0, 1.0, NULL, 1, NULL, 4, -0.5, C_z, 6, &opt, &info);
        if (ozaki_cpu_openblas_available()) {
            CHECK(rc_z_ob == 0 && info.actual_backend == OZAKI_BACKEND_OPENBLAS &&
                  info.fell_back_nonfinite == 0 && C_z[0] == -0.5 * C_z_bak[0],
                  "AUTO K=0 honors explicit cpu_fallback=OPENBLAS");
        } else {
            CHECK(rc_z_ob == -1 && memcmp(C_z, C_z_bak, sizeof(C_z)) == 0,
                  "AUTO K=0 unavailable OPENBLAS rejects leaving C untouched");
        }
    }
}

/* ============================================================================
 * Group 7: Batched APIs (strided_batched & batch) + Overlap & Mid-Batch Errors
 * ============================================================================ */

static void test_group7_batched(ozaki_metal_ctx_t *ctx) {
    printf("[Group 7] strided_batched & pointer-array batch + overlap + failure recovery...\n");

    uint64_t rng = 0xfeedfacecafebeefULL;
    ozaki_metal_gemm_options_t opt;
    ozaki_metal_gemm_options_init(&opt);
    opt.backend = OZAKI_BACKEND_METAL;
    opt.s = 14;
    ozaki_metal_gemm_info_t info;

    /* batch_count == 0 and < 0 */
    CHECK(ozaki_metal_dgemm_strided_batched(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                            4, 4, 4, 1.0, NULL, 4, 0, NULL, 4, 0, 0.0, NULL, 4, 0,
                                            0, &opt, &info) == 0 &&
          info.precision_semantics == OZAKI_PRECISION_NONE,
          "strided_batched batch_count=0");
    CHECK(ozaki_metal_dgemm_strided_batched(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                            4, 4, 4, 1.0, NULL, 4, 0, NULL, 4, 0, 0.0, NULL, 4, 0,
                                            -1, &opt, &info) == -1,
          "strided_batched batch_count=-1");
    CHECK(ozaki_metal_dgemm_batch(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                  4, 4, 4, 1.0, NULL, 4, NULL, 4, 0.0, NULL, 4, 0, &opt, &info) == 0,
          "batch batch_count=0");
    CHECK(ozaki_metal_dgemm_batch(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                  4, 4, 4, 1.0, NULL, 4, NULL, 4, 0.0, NULL, 4, -2, &opt, &info) == -1,
          "batch batch_count=-2");

    /* 7a. strided_batched parity (including broadcast stride_a==0 and ColMajor padded ld) */
    {
        const int batch = 5, M = 11, N = 9, K = 13;
        const int lda = M + 3, ldb = K + 2, ldc = M + 4;
        const int64_t sa = (int64_t)lda * K + 7;
        const int64_t sb = (int64_t)ldb * N + 5;
        const int64_t sc = (int64_t)ldc * N + 9;
        const double qnan = bits_f64(0x7ff8000087654321ULL);

        double *A = (double *)malloc((size_t)batch * (size_t)sa * sizeof(double));
        double *B = (double *)malloc((size_t)batch * (size_t)sb * sizeof(double));
        double *C_got = (double *)malloc((size_t)batch * (size_t)sc * sizeof(double));
        double *C_ref = (double *)malloc((size_t)batch * (size_t)sc * sizeof(double));
        for (int b = 0; b < batch; b++) {
            fill_strided_with_canaries(A + (size_t)b * sa, K, M, lda, &rng, qnan);
            fill_strided_with_canaries(B + (size_t)b * sb, N, K, ldb, &rng, qnan);
            fill_strided_with_canaries(C_got + (size_t)b * sc, N, M, ldc, &rng, qnan);
            memcpy(C_ref + (size_t)b * sc, C_got + (size_t)b * sc, (size_t)N * ldc * sizeof(double));
        }

        CHECK(ozaki_metal_dgemm_strided_batched(
                  ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                  M, N, K, -1.2, A, lda, sa, B, ldb, sb, 0.8, C_got, ldc, sc,
                  batch, &opt, &info) == 0,
              "strided_batched ColMajor");
        CHECK(info.actual_backend == OZAKI_BACKEND_METAL && info.actual_s == 14,
              "strided_batched info");
        for (int b = 0; b < batch; b++) {
            CHECK(ozaki_dgemm_blas_ref(
                      OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                      M, N, K, -1.2, A + (size_t)b * sa, lda, B + (size_t)b * sb, ldb,
                      0.8, C_ref + (size_t)b * sc, ldc,
                      14, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0) == 0,
                  "strided_batched ref %d", b);
            CHECK(compare_strided_bit_exact(C_got + (size_t)b * sc, C_ref + (size_t)b * sc,
                                            N, M, ldc, qnan, 1) == 0,
                  "strided_batched slice %d bit-exact", b);
        }

        /* Broadcast stride_a == 0 + negative stride_c (reverse slice order) */
        for (int b = 0; b < batch; b++) {
            fill_strided_with_canaries(C_got + (size_t)b * sc, N, M, ldc, &rng, qnan);
            memcpy(C_ref + (size_t)b * sc, C_got + (size_t)b * sc, (size_t)N * ldc * sizeof(double));
        }
        CHECK(ozaki_metal_dgemm_strided_batched(
                  ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                  M, N, K, 0.5, A, lda, 0, B, ldb, sb, 1.0,
                  C_got + (size_t)(batch - 1) * sc, ldc, -sc,
                  batch, &opt, &info) == 0,
              "strided_batched broadcast A + negative stride_c");
        for (int b = 0; b < batch; b++) {
            int cb = batch - 1 - b;
            CHECK(ozaki_dgemm_blas_ref(
                      OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                      M, N, K, 0.5, A, lda, B + (size_t)b * sb, ldb,
                      1.0, C_ref + (size_t)cb * sc, ldc,
                      14, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0) == 0,
                  "broadcast ref %d", b);
            CHECK(compare_strided_bit_exact(C_got + (size_t)cb * sc, C_ref + (size_t)cb * sc,
                                            N, M, ldc, qnan, 1) == 0,
                  "broadcast slice %d bit-exact", b);
        }

        /* Overlapping C slices in strided_batched rejected BEFORE mutating ANY slice */
        double *C_save = (double *)malloc((size_t)batch * (size_t)sc * sizeof(double));
        memcpy(C_save, C_got, (size_t)batch * (size_t)sc * sizeof(double));
        CHECK(ozaki_metal_dgemm_strided_batched(
                  ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                  M, N, K, 1.0, A, lda, sa, B, ldb, sb, 0.0, C_got, ldc, 0,
                  batch, &opt, &info) == -1,
              "strided_batched stride_c=0 overlap rejected");
        CHECK(memcmp(C_got, C_save, (size_t)batch * (size_t)sc * sizeof(double)) == 0,
              "strided_batched stride_c=0 untouched");
        CHECK(ozaki_metal_dgemm_strided_batched(
                  ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                  M, N, K, 1.0, A, lda, sa, B, ldb, sb, 0.0, C_got, ldc, ldc,
                  batch, &opt, &info) == -1,
              "strided_batched partial C overlap rejected");
        CHECK(memcmp(C_got, C_save, (size_t)batch * (size_t)sc * sizeof(double)) == 0,
              "strided_batched partial C overlap untouched");

        free(A); free(B); free(C_got); free(C_ref); free(C_save);
    }

    /* 7b. Pointer-array batch parity, overlap rejection, mid-batch NaN recovery, AUTO fallback */
    {
        const int batch = 3, M = 10, N = 8, K = 12;
        double A0[120], A1[120], A2[120];
        double B0[96],  B1[96],  B2[96];
        double C0[80],  C1[80],  C2[80];
        double R0[80],  R1[80],  R2[80];
        const double *As[3] = {A0, A1, A2};
        const double *Bs[3] = {B0, B1, B2};
        double *Cs[3] = {C0, C1, C2};
        double *Rs[3] = {R0, R1, R2};
        for (int b = 0; b < batch; b++) {
            for (int i = 0; i < M * K; i++) ((double *)As[b])[i] = rand_unit(&rng);
            for (int i = 0; i < K * N; i++) ((double *)Bs[b])[i] = rand_unit(&rng);
            for (int i = 0; i < M * N; i++) Cs[b][i] = Rs[b][i] = rand_unit(&rng);
        }

        CHECK(ozaki_metal_dgemm_batch(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                      M, N, K, 1.5, As, K, Bs, N, -0.5, Cs, N, batch, &opt, &info) == 0,
              "pointer-array batch parity");
        for (int b = 0; b < batch; b++) {
            CHECK(ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                       M, N, K, 1.5, As[b], K, Bs[b], N, -0.5, Rs[b], N,
                                       14, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                       OZAKI_ENCODE_U32_BITOPS, 0) == 0,
                  "batch ref %d", b);
            CHECK(memcmp(Cs[b], Rs[b], sizeof(C0)) == 0, "batch item %d bit-exact", b);
        }

        /* Duplicate C pointer overlap rejected BEFORE mutating ANY slice */
        double *Cs_dup[3] = {C0, C1, C0};
        double C0_save[80], C1_save[80], C2_save[80];
        memcpy(C0_save, C0, sizeof(C0));
        memcpy(C1_save, C1, sizeof(C1));
        memcpy(C2_save, C2, sizeof(C2));
        CHECK(ozaki_metal_dgemm_batch(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                      M, N, K, 1.0, As, K, Bs, N, 0.0, Cs_dup, N, batch, &opt, &info) == -1,
              "batch duplicate C rejected");
        CHECK(memcmp(C0, C0_save, sizeof(C0)) == 0 && memcmp(C1, C1_save, sizeof(C1)) == 0,
              "batch duplicate C left all slices untouched");

        /* Cross-item C[0] == A[2] overlap rejected BEFORE mutating ANY slice */
        const double *As_xov[3] = {A0, A1, C0};
        CHECK(ozaki_metal_dgemm_batch(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                      8, 8, 8, 1.0, As_xov, 8, Bs, 8, 0.0, Cs, 8, batch, &opt, &info) == -1,
              "batch cross-item C0==A2 rejected");
        CHECK(memcmp(C0, C0_save, sizeof(C0)) == 0 && memcmp(C1, C1_save, sizeof(C1)) == 0,
              "batch cross-item overlap left all slices untouched");

        /* Mid-batch NaN in A1 under METAL fails cleanly leaving ALL C0, C1, C2 untouched + ctx reusable */
        double saved_a1 = A1[17];
        A1[17] = NAN;
        CHECK(ozaki_metal_dgemm_batch(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                      M, N, K, 1.0, As, K, Bs, N, 0.5, Cs, N, batch, &opt, &info) == -1,
              "mid-batch NaN under METAL fails");
        CHECK(memcmp(C0, C0_save, sizeof(C0)) == 0 &&
              memcmp(C1, C1_save, sizeof(C1)) == 0 &&
              memcmp(C2, C2_save, sizeof(C2)) == 0,
              "mid-batch NaN left ALL slices C0, C1, and C2 untouched");

        /* AUTO mid-batch NaN falls back cleanly */
        ozaki_metal_gemm_options_t opt_auto = opt;
        opt_auto.backend = OZAKI_BACKEND_AUTO;
        opt_auto.auto_min_flops = 1;
        CHECK(ozaki_metal_dgemm_batch(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                      M, N, K, 1.0, As, K, Bs, N, 0.5, Cs, N, batch, &opt_auto, &info) == 0,
              "mid-batch NaN under AUTO succeeds via fallback");
        CHECK(info.fell_back_nonfinite == 1, "mid-batch AUTO fell_back_nonfinite == 1");
        int c1_has_nan = 0;
        for (int i = 0; i < M * N; i++) if (isnan(C1[i])) c1_has_nan = 1;
        CHECK(c1_has_nan == 1, "mid-batch AUTO propagated NaN to C1");

        /* Context reusable after mid-batch error */
        A1[17] = saved_a1;
        CHECK(ozaki_metal_dgemm_batch(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                      M, N, K, 1.0, As, K, Bs, N, 0.0, Cs, N, batch, &opt, &info) == 0,
              "ctx reusable after mid-batch NaN");
    }

    /* 7c. Full pre-write non-finite batch contract (pointer-array & strided, padded ld,
     *     item 1/2 injected with NaN/Inf in A, B, or C0; plus alpha==0, K==0, beta==+-0,
     *     and interleaved disjoint C batch slices). */
    {
        const int M = 3, N = 5, K = 7, copies = 3;
        const int lda = K + 4, ldb = N + 3, ldc = N + 5;
        const size_t sa = (size_t)M * (size_t)lda;
        const size_t sb = (size_t)K * (size_t)ldb;
        const size_t sc = (size_t)M * (size_t)ldc;
        double a[3][33], b[3][56], c[3][30], before[3][30];
        const double *a_ptrs[3] = {a[0], a[1], a[2]};
        const double *b_ptrs[3] = {b[0], b[1], b[2]};
        double *c_ptrs[3] = {c[0], c[1], c[2]};
        const double pad_nan = bits_f64(0x7ff8000013572468ULL);

        for (int pointers = 0; pointers < 2; pointers++) {
            for (int bad_item = 1; bad_item < copies; bad_item++) {
                for (int source = 0; source < 3; source++) {
                    for (int slice = 0; slice < copies; slice++) {
                        for (size_t i = 0; i < sa; i++) a[slice][i] = ((int)(i % (size_t)lda) < K) ? 1.0 : pad_nan;
                        for (size_t i = 0; i < sb; i++) b[slice][i] = ((int)(i % (size_t)ldb) < N) ? 2.0 : pad_nan;
                        for (size_t i = 0; i < sc; i++) c[slice][i] = ((int)(i % (size_t)ldc) < N) ? 7.0 : pad_nan;
                    }
                    if (source == 0) a[bad_item][1] = NAN;
                    if (source == 1) b[bad_item][1] = -INFINITY;
                    if (source == 2) c[bad_item][1] = INFINITY;
                    memcpy(before, c, sizeof(c));

                    int rc = pointers
                        ? ozaki_metal_dgemm_batch(
                              ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                              1.0, a_ptrs, lda, b_ptrs, ldb, 0.5, c_ptrs, ldc, copies, &opt, &info)
                        : ozaki_metal_dgemm_strided_batched(
                              ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                              1.0, a[0], lda, (int64_t)sa, b[0], ldb, (int64_t)sb,
                              0.5, c[0], ldc, (int64_t)sc, copies, &opt, &info);
                    CHECK(rc == -1, "batch pre-write nonfinite ptrs=%d item=%d src=%d rc=%d",
                          pointers, bad_item, source, rc);
                    CHECK(memcmp(c, before, sizeof(c)) == 0,
                          "batch pre-write nonfinite ptrs=%d item=%d src=%d mutated C[0..2] or padding",
                          pointers, bad_item, source);

                    /* AUTO falls back to CPU and propagates IEEE-754 NaN/Inf */
                    ozaki_metal_gemm_options_t opt_auto = opt;
                    opt_auto.backend = OZAKI_BACKEND_AUTO;
                    opt_auto.auto_min_flops = 1;
                    rc = pointers
                        ? ozaki_metal_dgemm_batch(
                              ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                              1.0, a_ptrs, lda, b_ptrs, ldb, 0.5, c_ptrs, ldc, copies, &opt_auto, &info)
                        : ozaki_metal_dgemm_strided_batched(
                              ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                              1.0, a[0], lda, (int64_t)sa, b[0], ldb, (int64_t)sb,
                              0.5, c[0], ldc, (int64_t)sc, copies, &opt_auto, &info);
                    CHECK(rc == 0 && info.fell_back_nonfinite == 1,
                          "batch AUTO fallback ptrs=%d item=%d src=%d", pointers, bad_item, source);
                    int any_nf = 0;
                    for (int r = 0; r < M; r++) {
                        for (int col = 0; col < N; col++) {
                            if (!isfinite(c[bad_item][r * ldc + col])) any_nf = 1;
                        }
                    }
                    CHECK(any_nf == 1, "batch AUTO propagated nonfinite ptrs=%d item=%d src=%d",
                          pointers, bad_item, source);
                }
            }
        }

        /* beta == +0.0 and -0.0 MUST NOT read active NaN in C0 */
        const double zero_betas[2] = {0.0, -0.0};
        for (int bi = 0; bi < 2; bi++) {
            for (int slice = 0; slice < copies; slice++) {
                for (size_t i = 0; i < sa; i++) a[slice][i] = ((int)(i % (size_t)lda) < K) ? 1.0 : pad_nan;
                for (size_t i = 0; i < sb; i++) b[slice][i] = ((int)(i % (size_t)ldb) < N) ? 2.0 : pad_nan;
                for (size_t i = 0; i < sc; i++) c[slice][i] = ((int)(i % (size_t)ldc) < N) ? NAN : pad_nan;
            }
            CHECK(ozaki_metal_dgemm_strided_batched(
                      ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                      1.0, a[0], lda, (int64_t)sa, b[0], ldb, (int64_t)sb,
                      zero_betas[bi], c[0], ldc, (int64_t)sc, copies, &opt, &info) == 0,
                  "batch beta=%g ignores active NaN in C0", zero_betas[bi]);
            for (int slice = 0; slice < copies; slice++) {
                for (int r = 0; r < M; r++) {
                    for (int col = 0; col < N; col++) {
                        CHECK(c[slice][r * ldc + col] == 14.0, "batch beta=0 result mismatch");
                    }
                    for (int col = N; col < ldc; col++) {
                        CHECK(f64_bits(c[slice][r * ldc + col]) == f64_bits(pad_nan),
                              "batch beta=0 touched C padding");
                    }
                }
            }
        }

        /* alpha == 0.0 / K == 0 MUST NOT read NULL A/B; non-finite C[2] with beta!=0 leaves C[0..2] untouched */
        for (int slice = 0; slice < copies; slice++) {
            for (size_t i = 0; i < sc; i++) c[slice][i] = ((int)(i % (size_t)ldc) < N) ? 4.0 : pad_nan;
        }
        c[2][1] = NAN;
        memcpy(before, c, sizeof(c));
        CHECK(ozaki_metal_dgemm_batch(
                  ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                  0.0, NULL, lda, NULL, ldb, 0.5, c_ptrs, ldc, copies, &opt, &info) == -1,
              "batch alpha=0 NULL A/B bad C[2] rejected");
        CHECK(memcmp(c, before, sizeof(c)) == 0, "batch alpha=0 bad C[2] left C[0..2] untouched");
        CHECK(ozaki_metal_dgemm_strided_batched(
                  ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, 0,
                  NAN, NULL, lda, 0, NULL, ldb, 0, 0.5, c[0], ldc, (int64_t)sc, copies, &opt, &info) == -1,
              "batch K=0 NaN alpha rejected");
        CHECK(memcmp(c, before, sizeof(c)) == 0, "batch K=0 NaN alpha left C[0..2] untouched");

        /* alpha == -0.0, beta == -0.0 with NULL A/B & NaN C0 succeeds without reading C0 */
        CHECK(ozaki_metal_dgemm_batch(
                  ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                  -0.0, NULL, lda, NULL, ldb, -0.0, c_ptrs, ldc, copies, &opt, &info) == 0,
              "batch alpha=-0 beta=-0 NULL A/B ignores NaN C0");
        for (int slice = 0; slice < copies; slice++) {
            for (int r = 0; r < M; r++) {
                for (int col = 0; col < N; col++) {
                    CHECK(f64_bits(c[slice][r * ldc + col]) == 0ULL, "batch alpha=0 beta=0 zeroed active C");
                }
                for (int col = N; col < ldc; col++) {
                    CHECK(f64_bits(c[slice][r * ldc + col]) == f64_bits(pad_nan),
                          "batch alpha=0 beta=0 preserved C padding");
                }
            }
        }

        /* Interleaved disjoint C slices in batch ({0,4} vs {1,5} with ldc=4, stride_c=1) */
        {
            double a_int[4] = {2.0, 3.0, 5.0, 7.0};
            double b_int[2] = {10.0, 100.0};
            double c_int[8];
            for (int i = 0; i < 8; i++) c_int[i] = -11.0;
            CHECK(ozaki_metal_dgemm_strided_batched(
                      ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 2, 1, 1,
                      1.0, a_int, 1, 2, b_int, 1, 1, 0.0, c_int, 4, 1, 2, &opt, &info) == 0,
                  "strided_batched interleaved disjoint C slices accepted");
            CHECK(c_int[0] == 20.0 && c_int[4] == 30.0 && c_int[1] == 500.0 && c_int[5] == 700.0 &&
                  c_int[2] == -11.0 && c_int[3] == -11.0 && c_int[6] == -11.0 && c_int[7] == -11.0,
                  "strided_batched interleaved disjoint C slices exact output");
        }
    }
}

/* ============================================================================
 * Group 8: Zero-Copy Arena Sync & Async Submit/Wait Concurrent with CPU LU Panel
 * ============================================================================ */

typedef struct {
    struct ozaki_metal_async_job *job;
    ozaki_metal_gemm_info_t info;
    int rc;
} async_wait_thread_arg_t;

static void *async_wait_thread_fn(void *arg) {
    async_wait_thread_arg_t *a = (async_wait_thread_arg_t *)arg;
    a->rc = ozaki_metal_async_gemm_wait(a->job, &a->info);
    return NULL;
}

static void test_group8_arena_and_async_overlap(ozaki_metal_ctx_t *ctx) {
    printf("[Group 8] Zero-copy arena sync & async submit/wait concurrent with CPU panel...\n");

    const size_t ps = get_page_size();
    const int N = 256;
    const int nb = 64;
    const int m_rem = N - nb;       /* 192 */
    const int n_right = N - 2 * nb; /* 128 */
    const size_t raw_bytes = (size_t)N * (size_t)N * sizeof(double);
    const size_t arena_bytes = round_up_sz(raw_bytes, ps);

    double *arena = NULL;
    double *ref_mat = NULL;
    double *cpu_panel_ref = NULL;
    CHECK(posix_memalign((void **)&arena, ps, arena_bytes) == 0 &&
          posix_memalign((void **)&ref_mat, ps, arena_bytes) == 0 &&
          posix_memalign((void **)&cpu_panel_ref, ps, arena_bytes) == 0,
          "alloc page-aligned solver arena");
    memset(arena, 0, arena_bytes);

    uint64_t rng = 0x20261126abcdef01ULL;
    for (int col = 0; col < N; col++) {
        for (int row = 0; row < N; row++) {
            double v = rand_unit(&rng) * 0.5;
            if (row == col) v += 10.0; /* Diagonally dominant */
            arena[(size_t)col * N + row] = v;
        }
    }
    memcpy(ref_mat, arena, raw_bytes);
    memcpy(cpu_panel_ref, arena, raw_bytes);

    /* Submatrix offsets inside single ColMajor N x N arena:
     * L21       = arena[nb : N, 0 : nb]          (m_rem x nb)
     * U12_right = arena[0 : nb, 2*nb : N]        (nb x n_right)
     * A22_right = arena[nb : N, 2*nb : N]        (m_rem x n_right)
     * PanelNext = arena[nb : N, nb : 2*nb]       (m_rem x nb) — disjoint CPU work! */
    const size_t off_L21 = (size_t)nb * sizeof(double);
    const size_t off_U12 = (size_t)(2 * nb) * (size_t)N * sizeof(double);
    const size_t off_A22 = ((size_t)(2 * nb) * (size_t)N + (size_t)nb) * sizeof(double);

    ozaki_metal_gemm_options_t opt;
    ozaki_metal_gemm_options_init(&opt);
    opt.backend = OZAKI_BACKEND_METAL;
    opt.s = 16;

    /* 8a. Synchronous zero-copy arena update */
    ozaki_metal_gemm_info_t info;
    CHECK(ozaki_metal_dgemm_blas_arena_sync(
              ctx, arena, arena_bytes,
              OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
              m_rem, n_right, nb, -1.0,
              off_L21, N, off_U12, N, 1.0, off_A22, N, &opt, &info) == 0,
          "arena_sync trailing update");
    CHECK(info.actual_backend == OZAKI_BACKEND_METAL &&
          info.actual_s == 16 &&
          info.packed_a == 0 && info.packed_b == 0 && info.packed_c == 0,
          "arena_sync zero-copy telemetry (packed=%d,%d,%d)",
          info.packed_a, info.packed_b, info.packed_c);

    CHECK(ozaki_dgemm_blas_ref(
              OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
              m_rem, n_right, nb, -1.0,
              ref_mat + nb, N, ref_mat + (size_t)(2 * nb) * N, N,
              1.0, ref_mat + (size_t)(2 * nb) * N + nb, N,
              16, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0) == 0,
          "arena_sync ref");
    CHECK(memcmp(arena, ref_mat, raw_bytes) == 0, "arena_sync bit-exact vs C11 ref");

    /* 8b. Asynchronous GPU trailing update CONCURRENT with CPU NEON LU panel factorization */
    memcpy(arena, cpu_panel_ref, raw_bytes);
    memcpy(ref_mat, cpu_panel_ref, raw_bytes);

    struct ozaki_metal_async_job *job = NULL;
    CHECK(ozaki_metal_async_gemm_submit_arena(
              ctx, arena, arena_bytes,
              OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
              m_rem, n_right, nb, -1.0,
              off_L21, N, off_U12, N, 1.0, off_A22, N, &opt, &job) == 0 && job != NULL,
          "async submit trailing update");

    /* Busy guard: another call on the SAME ctx while async job is in flight must return -1 (no deadlock!) */
    double dummy[4] = {1, 2, 3, 4};
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, dummy, 2, dummy, 2, 0.0, dummy, 2, &opt, NULL) == -1,
          "ctx busy guard rejects concurrent call without deadlocking");

    /* Execute real CPU NEON LU panel factorization on DISJOINT columns [nb:2*nb) while GPU runs! */
    int ipiv_got[64] = {0}, ipiv_ref[64] = {0};
    double *panel_ptr = arena + (size_t)nb * N + nb;
    CHECK(ozaki_cpu_neon_getrf_panel(m_rem, nb, panel_ptr, N, ipiv_got) == 0,
          "concurrent CPU NEON getrf_panel");

    /* Wait for async GPU trailing update (also verify GPU CB timestamp event reporting) */
    ozaki_metal_stage_event_t async_ev[1];
    memset(async_ev, 0, sizeof(async_ev));
    ozaki_metal_gemm_info_t async_info;
    memset(&async_info, 0, sizeof(async_info));
    async_info.profile.events = async_ev;
    async_info.profile.event_capacity = 1;
    CHECK(ozaki_metal_async_gemm_wait(job, &async_info) == 0, "async wait succeeded");
    CHECK(async_info.actual_backend == OZAKI_BACKEND_METAL &&
          async_info.precision_semantics == OZAKI_PRECISION_EMULATED_INT8 &&
          async_info.actual_s == 16 &&
          async_info.packed_a == 0 && async_info.packed_b == 0 && async_info.packed_c == 0 &&
          async_info.profile.native_total_ms > 0.0 &&
          async_info.profile.event_count == 1 &&
          async_ev[0].stage == OZAKI_METAL_STAGE_GPU_PANEL &&
          async_ev[0].end_ms >= async_ev[0].start_ms,
          "async wait telemetry + GPU event");

    /* Compute independent sequential references for BOTH GPU trailing update & CPU panel */
    CHECK(ozaki_dgemm_blas_ref(
              OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
              m_rem, n_right, nb, -1.0,
              ref_mat + nb, N, ref_mat + (size_t)(2 * nb) * N, N,
              1.0, ref_mat + (size_t)(2 * nb) * N + nb, N,
              16, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0) == 0,
          "async ref GPU trailing update");
    CHECK(ozaki_cpu_neon_getrf_panel(m_rem, nb, ref_mat + (size_t)nb * N + nb, N, ipiv_ref) == 0,
          "async ref CPU panel");

    CHECK(memcmp(ipiv_got, ipiv_ref, sizeof(ipiv_got)) == 0, "async concurrent panel ipiv bit-exact");
    CHECK(memcmp(arena, ref_mat, raw_bytes) == 0,
          "async concurrent GPU trailing + CPU panel 100%% bit-exact with zero corruption");

    /* A count-only query still requires one event and cannot touch the supplied address. */
    memcpy(arena, cpu_panel_ref, raw_bytes);
    CHECK(ozaki_metal_async_gemm_submit_arena(
              ctx, arena, arena_bytes,
              OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
              m_rem, n_right, nb, -1.0,
              off_L21, N, off_U12, N, 1.0, off_A22, N, &opt, &job) == 0 && job != NULL,
          "async submit for zero-capacity event reporting");
    unsigned char event_canary[sizeof(*async_ev)];
    memset(event_canary, 0x5A, sizeof(event_canary));
    memcpy(async_ev, event_canary, sizeof(event_canary));
    memset(&async_info, 0, sizeof(async_info));
    async_info.profile.events = async_ev;
    CHECK(ozaki_metal_async_gemm_wait(job, &async_info) == 0 &&
          async_info.profile.event_count == 1 &&
          memcmp(async_ev, event_canary, sizeof(event_canary)) == 0,
          "async zero-capacity wait reports one required event without writing it");

    /* 8c. Async edge cases: wait(NULL), non-finite METAL untouched + ctx not stuck busy, AUTO fallback */
    CHECK(ozaki_metal_async_gemm_wait(NULL, &async_info) == -1, "async wait(NULL) returns -1");

    arena[nb + 5] = NAN; /* Inject NaN into L21 */
    memcpy(ref_mat, arena, raw_bytes);
    job = (struct ozaki_metal_async_job *)0x1;
    CHECK(ozaki_metal_async_gemm_submit_arena(
              ctx, arena, arena_bytes,
              OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
              m_rem, n_right, nb, -1.0,
              off_L21, N, off_U12, N, 1.0, off_A22, N, &opt, &job) == -1 && job == NULL,
          "async non-finite under METAL returns -1 with NULL job");
    CHECK(memcmp(arena, ref_mat, raw_bytes) == 0, "async non-finite under METAL left arena untouched");

    /* Verify ctx is NOT stuck busy after failed async submit */
    const int expected_auto_cpu = ozaki_cpu_resolve_auto_backend(0);
    ozaki_metal_gemm_options_t opt_auto = opt;
    opt_auto.backend = OZAKI_BACKEND_AUTO;
    opt_auto.auto_min_flops = 1;
    CHECK(ozaki_metal_async_gemm_submit_arena(
              ctx, arena, arena_bytes,
              OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
              m_rem, n_right, nb, -1.0,
              off_L21, N, off_U12, N, 1.0, off_A22, N, &opt_auto, &job) == 0 && job != NULL,
          "async non-finite under AUTO succeeds");
    CHECK(ozaki_metal_async_gemm_wait(job, &async_info) == 0 &&
          async_info.fell_back_nonfinite == 1 &&
          async_info.actual_backend == expected_auto_cpu,
          "async AUTO non-finite fallback telemetry (be=%d exp=%d)",
          async_info.actual_backend, expected_auto_cpu);

    /* Async M==0 & alpha==0 */
    CHECK(ozaki_metal_async_gemm_submit_arena(
              ctx, arena, arena_bytes,
              OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
              0, n_right, nb, -1.0, off_L21, N, off_U12, N, 1.0, off_A22, N, &opt, &job) == 0 &&
          ozaki_metal_async_gemm_wait(job, &async_info) == 0 &&
          async_info.precision_semantics == OZAKI_PRECISION_NONE,
          "async M==0 no-op");

    /* 8d. Hybrid Cholesky pattern (A == B == L21, ColMajor NoTrans x Trans) + cross-thread wait! */
    memcpy(arena, cpu_panel_ref, raw_bytes);
    memcpy(ref_mat, cpu_panel_ref, raw_bytes);
    CHECK(ozaki_metal_async_gemm_submit_arena(
              ctx, arena, arena_bytes,
              OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
              m_rem, m_rem, nb, -1.0,
              off_L21, N, off_L21, N, 1.0,
              ((size_t)nb * (size_t)N + (size_t)nb) * sizeof(double), N,
              &opt, &job) == 0 && job != NULL,
          "async Cholesky A==B (L21*L21^T) submit");

    /* Wait on a DIFFERENT thread to verify zero std::mutex cross-thread UB / TSan races */
    async_wait_thread_arg_t warg;
    memset(&warg, 0, sizeof(warg));
    warg.job = job;
    pthread_t th;
    CHECK(pthread_create(&th, NULL, async_wait_thread_fn, &warg) == 0, "pthread_create for async wait");
    CHECK(pthread_join(th, NULL) == 0, "pthread_join for async wait");
    CHECK(warg.rc == 0 && warg.info.actual_backend == OZAKI_BACKEND_METAL &&
          warg.info.packed_a == 0 && warg.info.packed_b == 0 && warg.info.packed_c == 0,
          "cross-thread async wait succeeded zero-copy (rc=%d)", warg.rc);

    CHECK(ozaki_dgemm_blas_ref(
              OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
              m_rem, m_rem, nb, -1.0,
              ref_mat + nb, N, ref_mat + nb, N, 1.0,
              ref_mat + (size_t)nb * N + nb, N,
              16, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0) == 0,
          "Cholesky ref");
    CHECK(memcmp(arena, ref_mat, raw_bytes) == 0, "async Cholesky A==B bit-exact vs C11 ref");

    /* 8e. Async sync-fallback timeline event capture (no uninitialized events[0..count-1]!) */
    {
        memcpy(arena, cpu_panel_ref, raw_bytes);
        ozaki_metal_gemm_options_t opt_ev = opt;
        opt_ev.collect_timeline = OZAKI_METAL_TIMELINE_STAGES;
        CHECK(ozaki_metal_async_gemm_submit_arena(
                  ctx, arena, arena_bytes,
                  OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                  m_rem, n_right, nb, -1.0,
                  off_L21, N, off_U12, N, 1.0, off_A22, N, &opt_ev, &job) == 0 && job != NULL,
              "async STAGES submit");

        ozaki_metal_stage_event_t ev[64];
        memset(ev, 0x5A, sizeof(ev));
        memset(&async_info, 0, sizeof(async_info));
        async_info.profile.events = ev;
        async_info.profile.event_capacity = 64;
        CHECK(ozaki_metal_async_gemm_wait(job, &async_info) == 0, "async STAGES wait");
        CHECK(async_info.profile.event_count > 0 && async_info.profile.event_count < 64,
              "async STAGES captured event_count=%zu", async_info.profile.event_count);
        for (size_t k = 0; k < async_info.profile.event_count; k++) {
            CHECK(ev[k].stage >= OZAKI_METAL_STAGE_VALIDATE &&
                  ev[k].stage <= OZAKI_METAL_STAGE_GEMM_MOD_I32 &&
                  ev[k].source >= OZAKI_METAL_TIME_CPU_WALL &&
                  ev[k].source <= OZAKI_METAL_TIME_COMMAND_BUFFER_WALL &&
                  isfinite(ev[k].start_ms) && isfinite(ev[k].end_ms) &&
                  ev[k].end_ms >= ev[k].start_ms - 1e-6,
                  "async STAGES event[%zu] populated (stage=%d source=%d)",
                  k, ev[k].stage, ev[k].source);
        }
        CHECK(ev[async_info.profile.event_count].stage == 0x5A5A5A5A,
              "async STAGES tail sentinel untouched");

        /* Truncated capacity: populates ev[0..2], preserves ev[3] sentinel, reports full count */
        memcpy(arena, cpu_panel_ref, raw_bytes);
        opt_ev.schedule = OZAKI_METAL_SERIAL_PANELS;
        opt_ev.panel_rows = 96;
        opt_ev.collect_timeline = OZAKI_METAL_TIMELINE_FUSED;
        CHECK(ozaki_metal_async_gemm_submit_arena(
                  ctx, arena, arena_bytes,
                  OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                  m_rem, n_right, nb, -1.0,
                  off_L21, N, off_U12, N, 1.0, off_A22, N, &opt_ev, &job) == 0 && job != NULL,
              "async SERIAL_PANELS FUSED submit");
        memset(ev, 0x5A, sizeof(ev));
        memset(&async_info, 0, sizeof(async_info));
        async_info.profile.events = ev;
        async_info.profile.event_capacity = 3;
        CHECK(ozaki_metal_async_gemm_wait(job, &async_info) == 0, "async SERIAL_PANELS wait");
        CHECK(async_info.profile.event_count > 3,
              "async SERIAL_PANELS full event_count=%zu > 3", async_info.profile.event_count);
        for (size_t k = 0; k < 3; k++) {
            CHECK(ev[k].stage >= OZAKI_METAL_STAGE_VALIDATE &&
                  ev[k].stage <= OZAKI_METAL_STAGE_GEMM_MOD_I32 &&
                  isfinite(ev[k].start_ms) && isfinite(ev[k].end_ms),
                  "async SERIAL_PANELS truncated event[%zu] populated", k);
        }
        CHECK(ev[3].stage == 0x5A5A5A5A, "async SERIAL_PANELS sentinel ev[3] untouched");
    }

    free(arena);
    free(ref_mat);
    free(cpu_panel_ref);
}

static void test_group9_pipelined_fused_and_vec2(ozaki_metal_ctx_t *ctx) {
    printf("[Group 9] Pipelined multi-CB fused-A, row-strip NEON scale_B, vec2 CRT (N=1024+)...\n");
    const size_t ps = (size_t)sysconf(_SC_PAGESIZE);

    /* 9a. Page-aligned 1024^3 across NN (CPU scale_B), NT (fused direct B), TN, TT x s={14,16}
     * verifying 0 bit diffs vs reference single-CB path and packed=0/0/0. */
    {
        const int N = 1024;
        const size_t elems = (size_t)N * (size_t)N;
        const size_t bytes = ((elems * sizeof(double) + ps - 1) / ps) * ps;
        double *A = NULL, *B = NULL, *C_pipe = NULL, *C_ref = NULL;
        CHECK(posix_memalign((void **)&A, ps, bytes) == 0 &&
              posix_memalign((void **)&B, ps, bytes) == 0 &&
              posix_memalign((void **)&C_pipe, ps, bytes) == 0 &&
              posix_memalign((void **)&C_ref, ps, bytes) == 0,
              "aligned 1024^3 buffers allocated");
        if (A && B && C_pipe && C_ref) {
            uint64_t seed = 0x51A7BEEF12345678ULL;
            for (size_t i = 0; i < elems; ++i) {
                seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
                A[i] = ((double)(int64_t)(seed >> 11) / (double)(1ULL << 53)) * 2.0 - 1.0;
                seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
                B[i] = ((double)(int64_t)(seed >> 11) / (double)(1ULL << 53)) * 2.0 - 1.0;
            }
            /* Inject extreme exponents & subnormals into a few rows/cols to exercise branchless fallback */
            A[3 * (size_t)N + 17] = 1e-200;
            A[512 * (size_t)N + 500] = 1e-315;
            A[1023 * (size_t)N + 1023] = 1e+120;
            B[17 * (size_t)N + 5] = 1e-200;
            B[500 * (size_t)N + 512] = 1e-315;
            B[1023 * (size_t)N + 1023] = 1e+120;

            const ozaki_transpose_t t_a[4] = {OZAKI_NO_TRANS, OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_TRANS};
            const ozaki_transpose_t t_b[4] = {OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_NO_TRANS, OZAKI_TRANS};
            const int s_vals[2] = {14, 16};

            for (int si = 0; si < 2; ++si) {
                for (int ti = 0; ti < 4; ++ti) {
                    ozaki_metal_gemm_options_t opt_p, opt_r;
                    ozaki_metal_gemm_options_init(&opt_p);
                    opt_p.s = s_vals[si];
                    opt_p.backend = OZAKI_BACKEND_METAL;
                    opt_r = opt_p;
                    opt_r.collect_timeline = OZAKI_METAL_TIMELINE_FUSED; /* forces single-CB ref */

                    ozaki_metal_gemm_info_t info_p = {0}, info_r = {0};
                    memset(C_pipe, 0xCC, bytes);
                    memset(C_ref, 0xDD, bytes);
                    int rcp = ozaki_metal_dgemm_blas(
                        ctx, OZAKI_ROW_MAJOR, t_a[ti], t_b[ti], N, N, N,
                        1.0, A, N, B, N, 0.0, C_pipe, N, &opt_p, &info_p);
                    int rcr = ozaki_metal_dgemm_blas(
                        ctx, OZAKI_ROW_MAJOR, t_a[ti], t_b[ti], N, N, N,
                        1.0, A, N, B, N, 0.0, C_ref, N, &opt_r, &info_r);
                    CHECK(rcp == 0 && rcr == 0, "1024^3 s=%d trans=%d succeeded (rc=%d,%d)",
                          s_vals[si], ti, rcp, rcr);
                    CHECK(info_p.packed_a == 0 && info_p.packed_b == 0 && info_p.packed_c == 0,
                          "1024^3 s=%d trans=%d zero-copy packed=%d/%d/%d",
                          s_vals[si], ti, info_p.packed_a, info_p.packed_b, info_p.packed_c);
                    CHECK(memcmp(C_pipe, C_ref, elems * sizeof(double)) == 0,
                          "1024^3 s=%d trans=%d pipelined bit-exact vs single-CB", s_vals[si], ti);
                }
            }

            /* 9b. Ambiguous floor-boundary row in A + boundary col in B -> exact replay
             * (uses exact ozaki_scaling_log2_budget factor (1 - 1e-9) from csrc/ozaki_ref.c:140)
             * plus ground-truth ozaki_metal_last_gemm_pso_name checks for BOTH directions:
             *   Dir A: b_on_cpu NEON fallback (fhv > 0) while A is unambiguous -> guarded PSO
             *   Dir B: A hits FP32 ambiguity -> CB#2 unguarded replay -> unguarded PSO. */
            {
                ozaki_moduli_table_t tbl;
                CHECK(ozaki_init_moduli_table(14, &tbl) == 0, "init s=14 table for boundary test");
                double log2_M = 0.0;
                for (int t = 0; t < tbl.s; ++t) log2_M += log2((double)tbl.m[t]);
                const double log2_budget = (log2_M - 1.0) + log2(1.0 - 1e-9);
                const double half_budget = 0.5 * log2_budget;
                const double target_norm = exp2(half_budget - floor(half_budget) + 2.0);
                const double val_a = target_norm / sqrt((double)N);

                /* Save row 0 of A and col 7 of B to restore cleanly */
                double *saved_a0 = (double *)malloc((size_t)N * sizeof(double));
                double *saved_b7 = (double *)malloc((size_t)N * sizeof(double));
                CHECK(saved_a0 && saved_b7, "boundary backup buffers allocated");
                if (saved_a0 && saved_b7) {
                    for (int k = 0; k < N; ++k) {
                        saved_a0[k] = A[(size_t)k];
                        saved_b7[k] = B[(size_t)k * (size_t)N + 7];
                    }

                    ozaki_metal_gemm_options_t opt_p, opt_r;
                    ozaki_metal_gemm_options_init(&opt_p);
                    opt_p.s = 14;
                    opt_p.backend = OZAKI_BACKEND_METAL;
                    opt_r = opt_p;
                    opt_r.collect_timeline = OZAKI_METAL_TIMELINE_FUSED;

                    /* Dir A: ONLY B col 7 on exact floor boundary (A stays unambiguous!)
                     * -> b_on_cpu NEON fallback sets fast_host_vectors > 0, while GPU cb_b
                     * actually ran the guarded PSO! */
                    for (int k = 0; k < N; ++k) B[(size_t)k * (size_t)N + 7] = val_a;
                    ozaki_metal_gemm_info_t info_da = {0}, info_da_r = {0};
                    char pso_da[128] = {0};
                    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                                 N, N, N, 1.0, A, N, B, N, 0.0, C_pipe, N, &opt_p, &info_da) == 0,
                          "1024^3 Dir-A B-only boundary pipelined succeeded");
                    ozaki_metal_last_gemm_pso_name(ctx, pso_da, sizeof(pso_da));
                    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                                 N, N, N, 1.0, A, N, B, N, 0.0, C_ref, N, &opt_r, &info_da_r) == 0,
                          "1024^3 Dir-A B-only boundary single-CB succeeded");
                    CHECK(info_da.profile.fast_host_vectors > 0,
                          "1024^3 Dir-A b_on_cpu fallback fired (fhv=%u)", info_da.profile.fast_host_vectors);
                    CHECK(strstr(pso_da, "_guarded") != NULL,
                          "1024^3 Dir-A ground-truth PSO is guarded even with fhv>0 (got '%s')", pso_da);
                    CHECK(memcmp(C_pipe, C_ref, elems * sizeof(double)) == 0,
                          "1024^3 Dir-A pipelined bit-exact vs single-CB");

                    /* Dir B (exact floor boundary in A -> GPU status_flag=2 -> CB#2 unguarded replay) */
                    for (int k = 0; k < N; ++k) A[(size_t)k] = val_a;
                    ozaki_metal_gemm_info_t info_p = {0}, info_r = {0};
                    char pso_p[128] = {0}, pso_r[128] = {0};
                    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                                 N, N, N, 1.0, A, N, B, N, 0.0, C_pipe, N, &opt_p, &info_p) == 0,
                          "1024^3 ambiguous boundary pipelined succeeded");
                    ozaki_metal_last_gemm_pso_name(ctx, pso_p, sizeof(pso_p));
                    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                                 N, N, N, 1.0, A, N, B, N, 0.0, C_ref, N, &opt_r, &info_r) == 0,
                          "1024^3 ambiguous boundary single-CB succeeded");
                    ozaki_metal_last_gemm_pso_name(ctx, pso_r, sizeof(pso_r));
                    CHECK(info_p.profile.fast_host_vectors > 0 && info_r.profile.fast_host_vectors > 0,
                          "1024^3 ambiguous boundary replay fired (fhv_p=%u, fhv_r=%u)",
                          info_p.profile.fast_host_vectors, info_r.profile.fast_host_vectors);
                    CHECK(strncmp(pso_p, "mpp_int8_gemm_mod_u8", 20) == 0 && strstr(pso_p, "_guarded") == NULL,
                          "1024^3 ambiguous CB#2 replay ground-truth PSO is unguarded (got '%s')", pso_p);
                    CHECK(strncmp(pso_r, "mpp_int8_gemm_mod_u8", 20) == 0 && strstr(pso_r, "_guarded") == NULL,
                          "1024^3 single-CB ambiguous CB#2 replay PSO is unguarded (got '%s')", pso_r);
                    CHECK(memcmp(C_pipe, C_ref, elems * sizeof(double)) == 0,
                          "1024^3 ambiguous boundary replay bit-exact");

                    /* Dir B2 (near-boundary eps=7.10e-6: FP32 GPU ambiguous -> CB#2 unguarded replay,
                     * while FP64 host check resolves with fhv == 0!) */
                    const double target_near = exp2(half_budget - floor(half_budget) + 2.0 + 7.10e-6);
                    const double val_near = target_near / sqrt((double)N);
                    for (int k = 0; k < N; ++k) {
                        A[(size_t)k] = val_near;
                        B[(size_t)k * (size_t)N + 7] = saved_b7[k];
                    }
                    ozaki_metal_gemm_info_t info_db = {0};
                    char pso_db[128] = {0};
                    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                                 N, N, N, 1.0, A, N, B, N, 0.0, C_pipe, N, &opt_p, &info_db) == 0,
                          "1024^3 Dir-B2 FP32-ambiguous/FP64-clean succeeded");
                    ozaki_metal_last_gemm_pso_name(ctx, pso_db, sizeof(pso_db));
                    CHECK(info_db.profile.fast_host_vectors == 0,
                          "1024^3 Dir-B2 FP64 resolved with fhv=0 (got %u)", info_db.profile.fast_host_vectors);
                    CHECK(strncmp(pso_db, "mpp_int8_gemm_mod_u8", 20) == 0 && strstr(pso_db, "_guarded") == NULL,
                          "1024^3 Dir-B2 ground-truth PSO is unguarded despite fhv==0 (got '%s')", pso_db);

                    /* Restore A and B */
                    for (int k = 0; k < N; ++k) {
                        A[(size_t)k] = saved_a0[k];
                        B[(size_t)k * (size_t)N + 7] = saved_b7[k];
                    }
                }
                free(saved_a0);
                free(saved_b7);
            }

            /* 9c. Non-finite injection in A (chunk 0 & chunk 1) and B -> C 100% untouched on METAL */
            {
                const double sentinel = 12345.6789;
                for (size_t i = 0; i < elems; ++i) C_pipe[i] = sentinel;
                memcpy(C_ref, C_pipe, elems * sizeof(double));
                ozaki_metal_gemm_options_t opt_m;
                ozaki_metal_gemm_options_init(&opt_m);
                opt_m.s = 14;
                opt_m.backend = OZAKI_BACKEND_METAL;

                const size_t a_idxs[2] = {0, (size_t)1023 * (size_t)N + 1023};
                for (int ai = 0; ai < 2; ++ai) {
                    const double saved = A[a_idxs[ai]];
                    A[a_idxs[ai]] = (ai == 0) ? NAN : -INFINITY;
                    int rc = ozaki_metal_dgemm_blas(
                        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        N, N, N, 1.0, A, N, B, N, 0.0, C_pipe, N, &opt_m, NULL);
                    A[a_idxs[ai]] = saved;
                    CHECK(rc == -1, "1024^3 pipelined non-finite A[%d] rejected (rc=%d)", ai, rc);
                    CHECK(memcmp(C_pipe, C_ref, elems * sizeof(double)) == 0,
                          "1024^3 pipelined non-finite A[%d] left C untouched", ai);
                }

                const size_t b_idxs[2] = {0, (size_t)1023 * (size_t)N + 1023};
                for (int bi = 0; bi < 2; ++bi) {
                    const double saved = B[b_idxs[bi]];
                    B[b_idxs[bi]] = (bi == 0) ? NAN : INFINITY;
                    int rc = ozaki_metal_dgemm_blas(
                        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        N, N, N, 1.0, A, N, B, N, 0.0, C_pipe, N, &opt_m, NULL);
                    B[b_idxs[bi]] = saved;
                    CHECK(rc == -1, "1024^3 pipelined non-finite B[%d] rejected (rc=%d)", bi, rc);
                    CHECK(memcmp(C_pipe, C_ref, elems * sizeof(double)) == 0,
                          "1024^3 pipelined non-finite B[%d] left C untouched", bi);
                }

                /* AUTO non-finite fallback on pipelined 1024^3 (both A and B) */
                ozaki_metal_gemm_options_t opt_a;
                ozaki_metal_gemm_options_init(&opt_a);
                opt_a.s = 14;
                opt_a.backend = OZAKI_BACKEND_AUTO;
                opt_a.cpu_fallback_backend = OZAKI_BACKEND_CPU_NEON;
                opt_a.auto_min_flops = 1;
                {
                    const double saved = A[a_idxs[1]];
                    A[a_idxs[1]] = NAN;
                    ozaki_metal_gemm_info_t ia = {0};
                    int rc = ozaki_metal_dgemm_blas(
                        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        N, N, N, 1.0, A, N, B, N, 0.0, C_pipe, N, &opt_a, &ia);
                    A[a_idxs[1]] = saved;
                    CHECK(rc == 0 && ia.fell_back_nonfinite == 1 &&
                          ia.actual_backend == OZAKI_BACKEND_CPU_NEON &&
                          isnan(C_pipe[(size_t)1023 * (size_t)N]),
                          "1024^3 pipelined AUTO non-finite A fell back cleanly (rc=%d fb=%d be=%d)",
                          rc, ia.fell_back_nonfinite, ia.actual_backend);
                }
                {
                    const double saved = B[b_idxs[1]];
                    B[b_idxs[1]] = INFINITY;
                    ozaki_metal_gemm_info_t ib = {0};
                    int rc = ozaki_metal_dgemm_blas(
                        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        N, N, N, 1.0, A, N, B, N, 0.0, C_pipe, N, &opt_a, &ib);
                    B[b_idxs[1]] = saved;
                    CHECK(rc == 0 && ib.fell_back_nonfinite == 1 &&
                          ib.actual_backend == OZAKI_BACKEND_CPU_NEON &&
                          !isfinite(C_pipe[1023]),
                          "1024^3 pipelined AUTO non-finite B fell back cleanly (rc=%d fb=%d be=%d)",
                          rc, ib.fell_back_nonfinite, ib.actual_backend);
                }
            }
        }
        free(A);
        free(B);
        free(C_pipe);
        free(C_ref);
    }

    /* 9d. Non-multiple-of-tile M=1025, N=1026, K=1025 with even padded ld=1056
     * (exercises fused odd-K tail, padding rows [1025, M_pad), vec2 CRT on N=1026,
     * and RowMajor NT with odd ldb=1025 exercising ozaki_metal_encode_fast_b_only_cb). */
    {
        const int M = 1025, N = 1026, K = 1025, ld = 1056, ldb_odd = 1025;
        const size_t a_elems = (size_t)M * (size_t)ld;
        const size_t b_elems = (size_t)K * (size_t)ld;
        const size_t bt_elems = (size_t)N * (size_t)ldb_odd;
        const size_t c_elems = (size_t)M * (size_t)ld;
        double *A = (double *)calloc(a_elems, sizeof(double));
        double *B = (double *)calloc(b_elems, sizeof(double));
        double *Bt = (double *)calloc(bt_elems, sizeof(double));
        double *C_pipe = (double *)calloc(c_elems, sizeof(double));
        double *C_ref = (double *)calloc(c_elems, sizeof(double));
        CHECK(A && B && Bt && C_pipe && C_ref, "odd padded 1025x1026x1025 buffers allocated");
        if (A && B && Bt && C_pipe && C_ref) {
            /* Poison unread padding columns with NaN to prove zero OOB reads */
            for (int r = 0; r < M; ++r) {
                for (int c = 0; c < K; ++c) A[(size_t)r * ld + c] = sin((double)(r * 7 + c * 3)) * 0.5;
                for (int c = K; c < ld; ++c) A[(size_t)r * ld + c] = NAN;
            }
            for (int k = 0; k < K; ++k) {
                for (int j = 0; j < N; ++j) {
                    const double v = cos((double)(k * 5 + j * 11)) * 0.5;
                    B[(size_t)k * ld + j] = v;
                    Bt[(size_t)j * ldb_odd + k] = v;
                }
                for (int j = N; j < ld; ++j) B[(size_t)k * ld + j] = NAN;
            }
            ozaki_metal_gemm_options_t opt_p, opt_r;
            ozaki_metal_gemm_options_init(&opt_p);
            opt_p.s = 16;
            opt_p.backend = OZAKI_BACKEND_METAL;
            opt_r = opt_p;
            opt_r.collect_timeline = OZAKI_METAL_TIMELINE_FUSED;
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         M, N, K, 1.0, A, ld, B, ld, 0.0, C_pipe, ld, &opt_p, NULL) == 0,
                  "odd padded 1025x1026x1025 s=16 pipelined succeeded");
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         M, N, K, 1.0, A, ld, B, ld, 0.0, C_ref, ld, &opt_r, NULL) == 0,
                  "odd padded 1025x1026x1025 s=16 single-CB succeeded");
            int mismatches = 0;
            for (int r = 0; r < M; ++r) {
                if (memcmp(C_pipe + (size_t)r * ld, C_ref + (size_t)r * ld, (size_t)N * sizeof(double)) != 0) {
                    ++mismatches;
                }
            }
            CHECK(mismatches == 0, "odd padded 1025x1026x1025 s=16 bit-exact (mismatched_rows=%d)", mismatches);

            /* Exercise b_only GPU scaling path (b_elem==1, odd b_vec=1025 -> !b_fused_direct && !b_on_cpu) */
            memset(C_pipe, 0xEE, c_elems * sizeof(double));
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
                                         M, N, K, 1.0, A, ld, Bt, ldb_odd, 0.0, C_pipe, ld, &opt_p, NULL) == 0,
                  "odd padded 1025x1026x1025 NT b_only_gpu pipelined succeeded");
            int mismatches_nt = 0;
            for (int r = 0; r < M; ++r) {
                if (memcmp(C_pipe + (size_t)r * ld, C_ref + (size_t)r * ld, (size_t)N * sizeof(double)) != 0) {
                    ++mismatches_nt;
                }
            }
            CHECK(mismatches_nt == 0, "odd padded 1025x1026x1025 NT b_only_gpu bit-exact (mismatched_rows=%d)",
                  mismatches_nt);
        }
        free(A);
        free(B);
        free(Bt);
        free(C_pipe);
        free(C_ref);
    }

    /* 9e. Reachable page-aligned pipelined cases that ACTUALLY enter try_pipelined_fast:
     *   (i)  M=1025, N=1024, K=2048, lda=2048 (page-aligned A, even a_gpu_vec=2048 -> packed_a==0,
     *        exercises fused_scale_encode_direct_u2 padding rows [1025, M_pad), split-A, multi-K-block!)
     *   (ii) M=1024, N=1025, K=1024, lda=1024, ldb=1025 RowMajor NT (page-aligned A & B ->
     *        packed_a==0 && packed_b==0, even a_gpu_vec=1024, odd b_gpu_vec=1025 -> ACTUALLY executes
     *        ozaki_metal_encode_fast_b_only_cb inside try_pipelined_fast!). */
    {
        const int M = 1025, N = 1024, K = 2048, lda = 2048, ldb = 1024, ldc = 1024;
        const size_t a_bytes = (size_t)M * (size_t)lda * sizeof(double); /* 1025 * 16 KiB */
        const size_t b_bytes = (size_t)K * (size_t)ldb * sizeof(double); /* 1024 * 16 KiB */
        const size_t c_bytes = (((size_t)M * (size_t)ldc * sizeof(double) + ps - 1) / ps) * ps;
        double *A = NULL, *B = NULL, *C_pipe = NULL, *C_ref = NULL;
        CHECK(posix_memalign((void **)&A, ps, a_bytes) == 0 &&
              posix_memalign((void **)&B, ps, b_bytes) == 0 &&
              posix_memalign((void **)&C_pipe, ps, c_bytes) == 0 &&
              posix_memalign((void **)&C_ref, ps, c_bytes) == 0,
              "9e(i) 1025x1024x2048 page-aligned buffers allocated");
        if (A && B && C_pipe && C_ref) {
            for (int r = 0; r < M; ++r) {
                for (int k = 0; k < K; ++k) A[(size_t)r * lda + k] = sin((double)(r * 5 + k * 3)) * 0.5;
            }
            for (int k = 0; k < K; ++k) {
                for (int j = 0; j < N; ++j) B[(size_t)k * ldb + j] = cos((double)(k * 7 + j * 11)) * 0.5;
            }
            ozaki_metal_gemm_options_t opt_p, opt_r;
            ozaki_metal_gemm_options_init(&opt_p);
            opt_p.s = 14;
            opt_p.backend = OZAKI_BACKEND_METAL;
            opt_r = opt_p;
            opt_r.collect_timeline = OZAKI_METAL_TIMELINE_FUSED;
            ozaki_metal_gemm_info_t info_p = {0}, info_r = {0};
            char pso_p[128] = {0};
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         M, N, K, 1.0, A, lda, B, ldb, 0.0, C_pipe, ldc, &opt_p, &info_p) == 0,
                  "9e(i) 1025x1024x2048 pipelined succeeded");
            ozaki_metal_last_gemm_pso_name(ctx, pso_p, sizeof(pso_p));
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         M, N, K, 1.0, A, lda, B, ldb, 0.0, C_ref, ldc, &opt_r, &info_r) == 0,
                  "9e(i) 1025x1024x2048 single-CB succeeded");
            const int expected_kb = (ozaki_metal_max_safe_k_block(ctx) <= 1024) ? 2 : 1;
            CHECK(info_p.packed_a == 0 && info_p.packed_b == 0,
                  "9e(i) 1025x1024x2048 zero-copy A/B (packed=%d/%d)", info_p.packed_a, info_p.packed_b);
            CHECK(info_p.profile.k_block_count == expected_kb,
                  "9e(i) 1025x1024x2048 k_block_count=%d expected=%d",
                  info_p.profile.k_block_count, expected_kb);
            CHECK(strcmp(pso_p, "mpp_int8_gemm_mod_u8_guarded") == 0,
                  "9e(i) 1025x1024x2048 tail M dispatched general guarded PSO (got '%s')", pso_p);
            CHECK(memcmp(C_pipe, C_ref, (size_t)M * (size_t)N * sizeof(double)) == 0,
                  "9e(i) 1025x1024x2048 bit-exact vs single-CB");
        }
        free(A); free(B); free(C_pipe); free(C_ref);
    }
    {
        /* 9e(ii): M=1024, N=1025, K=1024, RowMajor NT, lda=1024, ldb=1025.
         * Active B span = ((1025-1)*1025 + 1024) * 8 = 1024 * 1026 * 8 = 513 * 16 KiB (exact page multiple!). */
        const int M = 1024, N = 1025, K = 1024, lda = 1024, ldb = 1025, ldc = 1025;
        const size_t a_bytes = (size_t)M * (size_t)lda * sizeof(double);
        const size_t b_bytes = ((size_t)(N - 1) * (size_t)ldb + (size_t)K) * sizeof(double);
        const size_t c_bytes = (((size_t)M * (size_t)ldc * sizeof(double) + ps - 1) / ps) * ps;
        double *A = NULL, *Bt = NULL, *C_pipe = NULL, *C_ref = NULL;
        CHECK((b_bytes % ps) == 0, "9e(ii) B active span %zu is page-multiple", b_bytes);
        CHECK(posix_memalign((void **)&A, ps, a_bytes) == 0 &&
              posix_memalign((void **)&Bt, ps, b_bytes) == 0 &&
              posix_memalign((void **)&C_pipe, ps, c_bytes) == 0 &&
              posix_memalign((void **)&C_ref, ps, c_bytes) == 0,
              "9e(ii) 1024x1025x1024 NT page-aligned buffers allocated");
        if (A && Bt && C_pipe && C_ref) {
            for (int r = 0; r < M; ++r) {
                for (int k = 0; k < K; ++k) A[(size_t)r * lda + k] = sin((double)(r * 13 + k * 7)) * 0.5;
            }
            for (int j = 0; j < N; ++j) {
                for (int k = 0; k < K; ++k) Bt[(size_t)j * ldb + k] = cos((double)(j * 5 + k * 11)) * 0.5;
                if (j + 1 < N) Bt[(size_t)j * ldb + K] = NAN; /* poison padding col k=1024 */
            }
            ozaki_metal_gemm_options_t opt_p, opt_r;
            ozaki_metal_gemm_options_init(&opt_p);
            opt_p.s = 14;
            opt_p.backend = OZAKI_BACKEND_METAL;
            opt_r = opt_p;
            opt_r.collect_timeline = OZAKI_METAL_TIMELINE_FUSED;
            ozaki_metal_gemm_info_t info_p = {0}, info_r = {0};
            char pso_p[128] = {0}, pso_cpu[128] = {0};
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
                                         M, N, K, 1.0, A, lda, Bt, ldb, 0.0, C_pipe, ldc, &opt_p, &info_p) == 0,
                  "9e(ii) 1024x1025x1024 NT pipelined b_only_cb succeeded");
            ozaki_metal_last_gemm_pso_name(ctx, pso_p, sizeof(pso_p));
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
                                         M, N, K, 1.0, A, lda, Bt, ldb, 0.0, C_ref, ldc, &opt_r, &info_r) == 0,
                  "9e(ii) 1024x1025x1024 NT single-CB succeeded");
            CHECK(info_p.packed_a == 0 && info_p.packed_b == 0,
                  "9e(ii) 1024x1025x1024 NT zero-copy A/B (packed=%d/%d)", info_p.packed_a, info_p.packed_b);
            CHECK(strcmp(pso_p, "mpp_int8_gemm_mod_u8_guarded") == 0,
                  "9e(ii) 1024x1025x1024 NT dispatched general guarded PSO (got '%s')", pso_p);
            CHECK(memcmp(C_pipe, C_ref, (size_t)M * (size_t)N * sizeof(double)) == 0,
                  "9e(ii) 1024x1025x1024 NT b_only_cb bit-exact vs single-CB");

            /* Verify CPU dispatch clears last_gemm_pso_name */
            ozaki_metal_gemm_options_t opt_cpu;
            ozaki_metal_gemm_options_init(&opt_cpu);
            opt_cpu.backend = OZAKI_BACKEND_CPU_NEON;
            double a1 = 1.0, b1 = 2.0, c1 = 0.0;
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         1, 1, 1, 1.0, &a1, 1, &b1, 1, 0.0, &c1, 1, &opt_cpu, NULL) == 0,
                  "CPU_NEON 1x1 succeeded");
            ozaki_metal_last_gemm_pso_name(ctx, pso_cpu, sizeof(pso_cpu));
            CHECK(pso_cpu[0] == '\0', "CPU dispatch cleared last_gemm_pso_name (got '%s')", pso_cpu);
        }
        free(A); free(Bt); free(C_pipe); free(C_ref);
    }
}

static double *alloc_aligned_doubles(size_t count) {
    long ps_l = sysconf(_SC_PAGESIZE);
    size_t ps = (ps_l > 0) ? (size_t)ps_l : 16384u;
    size_t bytes = count * sizeof(double);
    bytes = ((bytes + ps - 1u) / ps) * ps;
    void *ptr = NULL;
    if (posix_memalign(&ptr, ps, bytes) != 0) return NULL;
    return (double *)ptr;
}

static void fill_rand_doubles(double *buf, size_t count, uint64_t seed, double scale) {
    uint64_t rng = seed;
    for (size_t i = 0; i < count; ++i) {
        buf[i] = rand_unit(&rng) * scale;
    }
}

static void test_group10_const_vec4_std_encode_and_concurrent_ab(ozaki_metal_ctx_t *ctx) {
    printf("[Group 10] Compile-time const_vec4 CRT, std14/16 encode, degenerate PSO clear, concurrent A+B\n");

    /* 10a: const_vec4 CRT + std14/std16 encode bit-exact parity against scalar epilogue CRT
     * across both TG=(32,4,1) (N=132) and TG=(128,1,1) (N=520), for BOTH s=14 and s=16. */
    const int ns[] = {132, 520};
    const int ss[] = {14, 16};
    for (size_t ni = 0; ni < sizeof(ns) / sizeof(ns[0]); ++ni) {
        const int M = 64, N = ns[ni], K = 64;
        double *A = alloc_aligned_doubles((size_t)M * (size_t)K);
        double *B = alloc_aligned_doubles((size_t)K * (size_t)N);
        double *C_fast = alloc_aligned_doubles((size_t)M * (size_t)N);
        double *C_ep = alloc_aligned_doubles((size_t)M * (size_t)(N + 2));
        CHECK(A && B && C_fast && C_ep, "10a alloc N=%d", N);
        if (A && B && C_fast && C_ep) {
            fill_rand_doubles(A, (size_t)M * (size_t)K, 1001ULL + (uint64_t)ni, 3.0);
            fill_rand_doubles(B, (size_t)K * (size_t)N, 2002ULL + (uint64_t)ni, 3.0);
            /* Mix signed values, zeros, and extreme powers to stress sign-negation & rounding */
            A[0] = 0.0; B[0] = 0.0;
            A[1] = -1e-20; B[N] = 1e-20;
            A[K + 2] = 1e20; B[2 * N + 3] = -1e20;

            for (size_t si = 0; si < sizeof(ss) / sizeof(ss[0]); ++si) {
                const int s = ss[si];
                ozaki_metal_gemm_options_t opt_fast, opt_ep;
                ozaki_metal_gemm_options_init(&opt_fast);
                opt_fast.backend = OZAKI_BACKEND_METAL;
                opt_fast.s = s;
                opt_fast.scale_mode = OZAKI_SCALE_FAST;
                opt_fast.crt_mode = OZAKI_CRT_LIMB16;

                /* ldc = N + 2 forces c_pr != N so it takes crt_limb16_epilogue_u2 (scalar reference) */
                opt_ep = opt_fast;
                opt_ep.collect_timeline = OZAKI_METAL_TIMELINE_STAGES;

                memset(C_fast, 0xA5, (size_t)M * (size_t)N * sizeof(double));
                memset(C_ep, 0x5A, (size_t)M * (size_t)(N + 2) * sizeof(double));
                CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             M, N, K, 1.0, A, K, B, N, 0.0, C_fast, N, &opt_fast, NULL) == 0,
                      "10a const_vec4 N=%d s=%d succeeded", N, s);
                CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             M, N, K, 1.0, A, K, B, N, 0.0, C_ep, N + 2, &opt_ep, NULL) == 0,
                      "10a scalar epilogue N=%d s=%d succeeded", N, s);

                int diffs = 0;
                for (int r = 0; r < M; ++r) {
                    if (memcmp(C_fast + (size_t)r * (size_t)N,
                               C_ep + (size_t)r * (size_t)(N + 2),
                               (size_t)N * sizeof(double)) != 0) {
                        diffs++;
                    }
                }
                /* Also verify unguarded crt_limb16_const_vec4_u2 (TIMELINE_STAGES, ldc == N) */
                ozaki_metal_gemm_options_t opt_ung = opt_fast;
                opt_ung.collect_timeline = OZAKI_METAL_TIMELINE_STAGES;
                double *C_ung = alloc_aligned_doubles((size_t)M * (size_t)N);
                CHECK(C_ung != NULL, "10a unguarded alloc N=%d s=%d", N, s);
                if (C_ung) {
                    memset(C_ung, 0x3C, (size_t)M * (size_t)N * sizeof(double));
                    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                                 M, N, K, 1.0, A, K, B, N, 0.0, C_ung, N, &opt_ung, NULL) == 0,
                          "10a unguarded const_vec4 N=%d s=%d succeeded", N, s);
                    CHECK(memcmp(C_ung, C_fast, (size_t)M * (size_t)N * sizeof(double)) == 0,
                          "10a unguarded const_vec4 N=%d s=%d bit-exact vs guarded", N, s);
                    free(C_ung);
                }
                CHECK(diffs == 0, "10a const_vec4 N=%d s=%d bit-exact vs scalar epilogue (row_diffs=%d)",
                      N, s, diffs);
            }
        }
        free(A); free(B); free(C_fast); free(C_ep);
    }

    /* 10b: Custom non-standard moduli with s=14 MUST bypass const_vec4 & std14 tables */
    {
        const int M = 32, N = 32, K = 32;
        const uint16_t custom_m[14] = {
            256, 255, 253, 251, 247, 239, 233, 229, 227, 223, 217, 211, 199, 193
        };
        double *A = alloc_aligned_doubles((size_t)M * (size_t)K);
        double *B = alloc_aligned_doubles((size_t)K * (size_t)N);
        double *C_gpu = alloc_aligned_doubles((size_t)M * (size_t)N);
        double *C_cpu = alloc_aligned_doubles((size_t)M * (size_t)N);
        CHECK(A && B && C_gpu && C_cpu, "10b custom moduli alloc");
        if (A && B && C_gpu && C_cpu) {
            fill_rand_doubles(A, (size_t)M * (size_t)K, 10099ULL, 2.0);
            fill_rand_doubles(B, (size_t)K * (size_t)N, 10103ULL, 2.0);
            ozaki_moduli_table_t tbl;
            CHECK(ozaki_init_custom_moduli_table(14, custom_m, &tbl) == 0, "10b init custom table");
            CHECK(ozaki_metal_dgemm_custom(ctx, M, N, K, A, B, C_gpu, &tbl,
                                           OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                           OZAKI_METAL_PIPE_FULL_GPU, 0, 0, NULL, NULL) == 0,
                  "10b ozaki_metal_dgemm_custom succeeded");
            CHECK(ozaki_dgemm_custom_moduli(M, N, K, A, B, C_cpu, &tbl,
                                            OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                            OZAKI_ENCODE_U32_BITOPS, 0, 0, NULL) == 0,
                  "10b CPU ozaki_dgemm_custom_moduli succeeded");
            CHECK(memcmp(C_gpu, C_cpu, (size_t)M * (size_t)N * sizeof(double)) == 0,
                  "10b custom s=14 GPU bit-exact vs CPU (bypassed const_vec4/std14)");
        }
        free(A); free(B); free(C_gpu); free(C_cpu);
    }

    /* 10c: Degenerate batch / zero-dim calls clear last_gemm_pso_name (P3 #1) */
    {
        double a[4] = {1.0, 2.0, 3.0, 4.0}, b[4] = {2.0, 0.0, 1.0, 2.0}, c[4] = {0};
        ozaki_metal_gemm_options_t opt;
        ozaki_metal_gemm_options_init(&opt);
        opt.backend = OZAKI_BACKEND_METAL;
        opt.s = 14;
        char pso[128] = {0};

        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &opt, NULL) == 0,
              "10c warmup Metal GEMM");
        ozaki_metal_last_gemm_pso_name(ctx, pso, sizeof(pso));
        CHECK(pso[0] != '\0', "10c warmup populated last_gemm_pso_name ('%s')", pso);

        CHECK(ozaki_metal_dgemm_strided_batched(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                                2, 2, 2, 1.0, a, 2, 4, b, 2, 4, 0.0, c, 2, 4,
                                                0, &opt, NULL) == 0,
              "10c strided_batched batch_count=0");
        ozaki_metal_last_gemm_pso_name(ctx, pso, sizeof(pso));
        CHECK(pso[0] == '\0', "10c strided_batched batch_count=0 cleared last_gemm_pso_name (got '%s')", pso);

        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &opt, NULL) == 0,
              "10c repopulate Metal GEMM");
        CHECK(ozaki_metal_dgemm_batch(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                      0, 2, 2, 1.0, NULL, 2, NULL, 2, 0.0, NULL, 2,
                                      1, &opt, NULL) == 0,
              "10c batch M=0");
        ozaki_metal_last_gemm_pso_name(ctx, pso, sizeof(pso));
        CHECK(pso[0] == '\0', "10c batch M=0 cleared last_gemm_pso_name (got '%s')", pso);
    }

    /* 10d: Apple10 monotonic K-chunked concurrent A+B NoCopy pipeline (4096x2048x4096):
     * bit-exact parity vs STAGES reference (s=14 & s=16), pre-write non-finite in tail A & tail B,
     * and AMBIGUOUS replay in tail A chunk. Gated on max_safe_k_block >= 65536 (Apple10/M5+). */
    if (ozaki_metal_max_safe_k_block(ctx) >= 65536) {
        const int M = 4096, N = 2048, K = 4096;
        double *A = alloc_aligned_doubles((size_t)M * (size_t)K);
        double *B = alloc_aligned_doubles((size_t)K * (size_t)N);
        double *C_pipe = alloc_aligned_doubles((size_t)M * (size_t)N);
        double *C_ref = alloc_aligned_doubles((size_t)M * (size_t)N);
        CHECK(A && B && C_pipe && C_ref, "10d Apple10 4096x2048x4096 alloc");
        if (A && B && C_pipe && C_ref) {
            fill_rand_doubles(A, (size_t)M * (size_t)K, 40961ULL, 1.0);
            fill_rand_doubles(B, (size_t)K * (size_t)N, 40963ULL, 1.0);
            for (int s_idx = 0; s_idx < 2; ++s_idx) {
                const int s = (s_idx == 0) ? 14 : 16;
                ozaki_metal_gemm_options_t opt_p, opt_r;
                ozaki_metal_gemm_options_init(&opt_p);
                opt_p.backend = OZAKI_BACKEND_METAL;
                opt_p.s = s;
                opt_p.scale_mode = OZAKI_SCALE_FAST;
                opt_p.crt_mode = OZAKI_CRT_LIMB16;
                opt_r = opt_p;
                opt_r.collect_timeline = OZAKI_METAL_TIMELINE_STAGES;

                ozaki_metal_gemm_info_t info_p = {0}, info_r = {0};
                memset(C_pipe, 0xCC, (size_t)M * (size_t)N * sizeof(double));
                memset(C_ref, 0x33, (size_t)M * (size_t)N * sizeof(double));
                CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             M, N, K, 1.0, A, K, B, N, 0.0, C_pipe, N, &opt_p, &info_p) == 0,
                      "10d Apple10 concurrent A+B s=%d succeeded", s);
                CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             M, N, K, 1.0, A, K, B, N, 0.0, C_ref, N, &opt_r, &info_r) == 0,
                      "10d Apple10 STAGES ref s=%d succeeded", s);
                CHECK(info_p.packed_a == 0 && info_p.packed_b == 0 && info_p.packed_c == 0,
                      "10d Apple10 concurrent A+B s=%d 100%% NoCopy (packed=%d/%d/%d)",
                      s, info_p.packed_a, info_p.packed_b, info_p.packed_c);
                CHECK(memcmp(C_pipe, C_ref, (size_t)M * (size_t)N * sizeof(double)) == 0,
                      "10d Apple10 concurrent A+B s=%d bit-exact vs STAGES", s);
            }

            /* Pre-write non-finite in tail A chunk (row=4095, col=4095) */
            ozaki_metal_gemm_options_t opt_nf;
            ozaki_metal_gemm_options_init(&opt_nf);
            opt_nf.backend = OZAKI_BACKEND_METAL;
            opt_nf.s = 14;
            opt_nf.scale_mode = OZAKI_SCALE_FAST;
            opt_nf.crt_mode = OZAKI_CRT_LIMB16;
            const double orig_a = A[(size_t)(M - 1) * (size_t)K + (size_t)(K - 1)];
            A[(size_t)(M - 1) * (size_t)K + (size_t)(K - 1)] = NAN;
            memcpy(C_pipe, C_ref, (size_t)M * (size_t)N * sizeof(double));
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         M, N, K, 1.0, A, K, B, N, 0.0, C_pipe, N, &opt_nf, NULL) == -1,
                  "10d tail-A NaN rejected on explicit METAL");
            CHECK(memcmp(C_pipe, C_ref, (size_t)M * (size_t)N * sizeof(double)) == 0,
                  "10d tail-A NaN left C 100%% untouched");
            A[(size_t)(M - 1) * (size_t)K + (size_t)(K - 1)] = orig_a;

            /* Pre-write non-finite in tail B chunk (k=4095, n=2047) */
            const double orig_b = B[(size_t)(K - 1) * (size_t)N + (size_t)(N - 1)];
            B[(size_t)(K - 1) * (size_t)N + (size_t)(N - 1)] = INFINITY;
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         M, N, K, 1.0, A, K, B, N, 0.0, C_pipe, N, &opt_nf, NULL) == -1,
                  "10d tail-B Inf rejected on explicit METAL");
            CHECK(memcmp(C_pipe, C_ref, (size_t)M * (size_t)N * sizeof(double)) == 0,
                  "10d tail-B Inf left C 100%% untouched");
            B[(size_t)(K - 1) * (size_t)N + (size_t)(N - 1)] = orig_b;

            /* AMBIGUOUS row in tail A chunk (row=4095) triggers clean exact replay */
            ozaki_moduli_table_t tbl14;
            ozaki_init_moduli_table(14, &tbl14);
            double log2_m = 0.0;
            for (int i = 0; i < tbl14.s; ++i) log2_m += log2((double)tbl14.m[i]);
            const double half_b = 0.5 * ((log2_m - 1.0) + log2(1.0 - 1e-9));
            const double target_amb = exp2(half_b - floor(half_b) + 2.0 + 7.10e-6);
            const double fill_v = target_amb / sqrt((double)K);
            for (int k = 0; k < K; ++k) A[(size_t)(M - 1) * (size_t)K + (size_t)k] = fill_v;

            ozaki_metal_gemm_options_t opt_r = opt_nf;
            opt_r.collect_timeline = OZAKI_METAL_TIMELINE_STAGES;
            ozaki_metal_gemm_info_t info_amb = {0};
            memset(C_pipe, 0xCC, (size_t)M * (size_t)N * sizeof(double));
            memset(C_ref, 0x33, (size_t)M * (size_t)N * sizeof(double));
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         M, N, K, 1.0, A, K, B, N, 0.0, C_pipe, N, &opt_nf, &info_amb) == 0,
                  "10d tail-A AMBIGUOUS replay succeeded");
            CHECK(info_amb.profile.fast_host_vectors >= 1,
                  "10d tail-A AMBIGUOUS triggered host fallback (fast_host_vectors=%u)",
                  info_amb.profile.fast_host_vectors);
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         M, N, K, 1.0, A, K, B, N, 0.0, C_ref, N, &opt_r, NULL) == 0,
                  "10d tail-A AMBIGUOUS STAGES ref succeeded");
            CHECK(memcmp(C_pipe, C_ref, (size_t)M * (size_t)N * sizeof(double)) == 0,
                  "10d tail-A AMBIGUOUS replay bit-exact vs STAGES");
        }
        free(A); free(B); free(C_pipe); free(C_ref);

        /* 10e: Non-128-multiple M=4160, K=4160 with strided ldb=4096 > N=2048 + NaN padding canaries */
        {
            const int M = 4160, N = 2048, K = 4160, lda = 4160, ldb = 4096, ldc = 2048;
            double *A = alloc_aligned_doubles((size_t)M * (size_t)lda);
            double *B = alloc_aligned_doubles((size_t)(K - 1) * (size_t)ldb + (size_t)N);
            double *C_pipe = alloc_aligned_doubles((size_t)M * (size_t)ldc);
            double *C_ref = alloc_aligned_doubles((size_t)M * (size_t)ldc);
            CHECK(A && B && C_pipe && C_ref, "10e Apple10 4160x2048x4160 strided ldb alloc");
            if (A && B && C_pipe && C_ref) {
                fill_rand_doubles(A, (size_t)M * (size_t)lda, 41601ULL, 1.0);
                uint64_t rng_b = 41603ULL;
                for (int k = 0; k < K; ++k) {
                    for (int j = 0; j < N; ++j) {
                        B[(size_t)k * (size_t)ldb + (size_t)j] = rand_unit(&rng_b);
                    }
                    if (k + 1 < K) {
                        for (int j = N; j < ldb; ++j) {
                            B[(size_t)k * (size_t)ldb + (size_t)j] = NAN;
                        }
                    }
                }
                ozaki_metal_gemm_options_t opt_p, opt_r;
                ozaki_metal_gemm_options_init(&opt_p);
                opt_p.backend = OZAKI_BACKEND_METAL;
                opt_p.s = 14;
                opt_p.scale_mode = OZAKI_SCALE_FAST;
                opt_p.crt_mode = OZAKI_CRT_LIMB16;
                opt_r = opt_p;
                opt_r.collect_timeline = OZAKI_METAL_TIMELINE_STAGES;

                ozaki_metal_gemm_info_t info_p = {0}, info_r = {0};
                CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             M, N, K, 1.0, A, lda, B, ldb, 0.0, C_pipe, ldc, &opt_p, &info_p) == 0,
                      "10e 4160x2048x4160 strided ldb concurrent A+B succeeded");
                CHECK(info_p.packed_a == 0 && info_p.packed_b == 0 && info_p.packed_c == 0,
                      "10e 4160x2048x4160 100%% NoCopy (packed=%d/%d/%d)",
                      info_p.packed_a, info_p.packed_b, info_p.packed_c);
                CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             M, N, K, 1.0, A, lda, B, ldb, 0.0, C_ref, ldc, &opt_r, &info_r) == 0,
                      "10e 4160x2048x4160 STAGES ref succeeded");
                CHECK(memcmp(C_pipe, C_ref, (size_t)M * (size_t)ldc * sizeof(double)) == 0,
                      "10e 4160x2048x4160 strided ldb bit-exact vs STAGES (ignored NaN padding)");
            }
            free(A); free(B); free(C_pipe); free(C_ref);
        }
    }
}

static void test_group11_audit_regression_v1_regressions(ozaki_metal_ctx_t *ctx) {
    printf("[Group 11] Audit regression-v1 regressions: legacy multi-panel C-overlaps-A, DF32 -0.0, env-forced options\n");

    /* 11a: Legacy ozaki_metal_dgemm_profile multi-panel C overlapping A (both scale=CPU and scale=GPU+encode=CPU). */
    {
        const int M = 128, N = 128, K = 64;
        const size_t a_elems = (size_t)M * (size_t)K;
        const size_t b_elems = (size_t)K * (size_t)N;
        const size_t c_elems = (size_t)M * (size_t)N;
        double *A_orig = alloc_aligned_doubles(a_elems);
        double *B = alloc_aligned_doubles(b_elems);
        double *C_ref = alloc_aligned_doubles(c_elems);
        double *shared = alloc_aligned_doubles(c_elems);
        CHECK(A_orig && B && C_ref && shared, "11a alloc");
        if (A_orig && B && C_ref && shared) {
            fill_rand_doubles(A_orig, a_elems, 0x11A01ULL, 1.0);
            fill_rand_doubles(B, b_elems, 0x11A02ULL, 1.0);
            ozaki_metal_profile_options_t opt_ref = {OZAKI_METAL_FULL_MATRIX, 0, OZAKI_METAL_CPU, OZAKI_METAL_GPU, 0, 0};
            CHECK(ozaki_metal_dgemm_profile(ctx, M, N, K, A_orig, B, C_ref, 16,
                                            OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, &opt_ref, NULL, NULL, NULL) == 0,
                  "11a reference full-matrix succeeded");

            const ozaki_metal_profile_options_t cases[] = {
                {OZAKI_METAL_SERIAL_PANELS, 64, OZAKI_METAL_CPU, OZAKI_METAL_GPU, 0, 0},
                {OZAKI_METAL_SERIAL_PANELS, 64, OZAKI_METAL_GPU, OZAKI_METAL_CPU, 0, 0},
                {OZAKI_METAL_DOUBLE_BUFFER, 32, OZAKI_METAL_CPU, OZAKI_METAL_GPU, 0, OZAKI_METAL_TIMELINE_STAGES},
            };
            for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
                memset(shared, 0, c_elems * sizeof(double));
                memcpy(shared, A_orig, a_elems * sizeof(double));
                CHECK(ozaki_metal_dgemm_profile(ctx, M, N, K, shared, B, shared, 16,
                                                OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                                &cases[ci], NULL, NULL, NULL) == 0,
                      "11a overlap case %zu succeeded", ci);
                CHECK(memcmp(shared, C_ref, c_elems * sizeof(double)) == 0,
                      "11a overlap case %zu bit-exact vs non-overlapping ref", ci);
            }
        }
        free(A_orig); free(B); free(C_ref); free(shared);
    }

    /* 11b: P3-1 Metal DF32 epilogue preserves -0.0 on positive underflow * negative alpha (ordinary + Prepared-B). */
    {
        double a1 = ldexp(1.0, -600), b1 = ldexp(1.0, -500), c1 = 99.0;
        ozaki_metal_gemm_options_t opt;
        ozaki_metal_gemm_options_init(&opt);
        opt.s = 16;
        opt.scale_mode = OZAKI_SCALE_FAST;
        opt.crt_mode = OZAKI_CRT_DF32;
        opt.backend = OZAKI_BACKEND_METAL;

        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     1, 1, 1, -2.0, &a1, 1, &b1, 1, 0.0, &c1, 1, &opt, NULL) == 0,
              "11b DF32 BLAS +underflow*-2 rc=0");
        CHECK(c1 == 0.0 && signbit(c1), "11b DF32 BLAS preserves -0.0");

        double a0 = 0.0, c0 = 99.0;
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     1, 1, 1, -2.0, &a0, 1, &b1, 1, 0.0, &c0, 1, &opt, NULL) == 0,
              "11b DF32 BLAS zero*-2 rc=0");
        CHECK(c0 == 0.0 && !signbit(c0), "11b DF32 BLAS exact zero stays +0.0");

        ozaki_metal_prepared_b_t *pb = NULL;
        CHECK(ozaki_metal_prepare_b_dgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS,
                                          1, 1, &b1, 1, &opt, &pb) == 0 && pb != NULL,
              "11b DF32 prepare_b succeeded");
        if (pb) {
            double cp = 99.0;
            CHECK(ozaki_metal_dgemm_prepared_b(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS,
                                               1, 1, 1, -2.0, &a1, 1, pb, 0.0, &cp, 1, &opt, NULL) == 0,
                  "11b DF32 prepared_b +underflow*-2 rc=0");
            CHECK(cp == 0.0 && signbit(cp), "11b DF32 prepared_b preserves -0.0");
            ozaki_metal_prepared_b_destroy(pb);
        }
    }

    /* 11c: P3-2 env-forced backend ignores unused AUTO_MIN_FLOPS / TILE_SWIZZLE_LOG2; explicit METAL ignores unused SME fallback. */
    {
        double a = 2.0, b = 3.0, c = 0.0;
        ozaki_metal_gemm_options_t opt;
        ozaki_metal_gemm_options_init(&opt);
        opt.backend = OZAKI_BACKEND_AUTO;

        setenv("OZAKI_BACKEND", "cpu_neon", 1);
        setenv("OZAKI_TILE_SWIZZLE_LOG2", "99", 1);
        setenv("OZAKI_AUTO_MIN_FLOPS", "not_a_number", 1);
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     1, 1, 1, 1.0, &a, 1, &b, 1, 0.0, &c, 1, &opt, NULL) == 0 && c == 6.0,
              "11c OZAKI_BACKEND=cpu_neon ignores invalid swizzle & min_flops");

        unsetenv("OZAKI_TILE_SWIZZLE_LOG2");
        setenv("OZAKI_BACKEND", "metal", 1);
        c = 0.0;
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     1, 1, 1, 1.0, &a, 1, &b, 1, 0.0, &c, 1, &opt, NULL) == 0 && fabs(c - 6.0) < 1e-12,
              "11c OZAKI_BACKEND=metal ignores invalid min_flops");

        unsetenv("OZAKI_BACKEND");
        unsetenv("OZAKI_AUTO_MIN_FLOPS");
        opt.backend = OZAKI_BACKEND_METAL;
        opt.cpu_fallback_backend = OZAKI_BACKEND_CPU_SME_NEON;
        c = 0.0;
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     1, 1, 1, 1.0, &a, 1, &b, 1, 0.0, &c, 1, &opt, NULL) == 0 && fabs(c - 6.0) < 1e-12,
              "11c explicit METAL ignores unused SME cpu_fallback_backend");
    }
}

static void test_group12_wave1_s15_17_18_colmajor_laswp_and_hooks(ozaki_metal_ctx_t *ctx) {
    printf("[Group 12] Wave 1: s=15/17/18 const_vec4 fast+epilogue, ColMajor C^T, laswp>1024, syrk_upper, single-CB async & preencoded hooks\n");

    /* 12a: s=14..18 bit-exact parity for fast const_vec4 (alpha=1, beta=0), RowMajor epilogue
     * (alpha=-1, beta=1 & alpha=0.1, beta=-0.3), and ColMajor C^T swap (padded ld). */
    const int ss[] = {14, 15, 16, 17, 18};
    const int M = 68, N = 132, K = 72;
    const int ld_pad = N + 3;
    double *A = alloc_aligned_doubles((size_t)M * (size_t)K);
    double *B = alloc_aligned_doubles((size_t)K * (size_t)N);
    double *C_fast = alloc_aligned_doubles((size_t)M * (size_t)N);
    double *C_ep = alloc_aligned_doubles((size_t)M * (size_t)ld_pad);
    double *C_ref_cpu = alloc_aligned_doubles((size_t)M * (size_t)N);
    double *A_cm = alloc_aligned_doubles((size_t)M * (size_t)K);
    double *B_cm = alloc_aligned_doubles((size_t)K * (size_t)N);
    double *C_cm = alloc_aligned_doubles((size_t)(M + 5) * (size_t)N);
    double *C_cm_ref = alloc_aligned_doubles((size_t)(M + 5) * (size_t)N);
    CHECK(A && B && C_fast && C_ep && C_ref_cpu && A_cm && B_cm && C_cm && C_cm_ref, "12a alloc");
    if (A && B && C_fast && C_ep && C_ref_cpu && A_cm && B_cm && C_cm && C_cm_ref) {
        fill_rand_doubles(A, (size_t)M * (size_t)K, 12001ULL, 2.5);
        fill_rand_doubles(B, (size_t)K * (size_t)N, 12002ULL, 2.5);
        A[0] = 0.0; B[0] = 0.0;
        A[1] = -1e-20; B[N] = 1e-20;
        for (int i = 0; i < M; ++i) {
            for (int k = 0; k < K; ++k) A_cm[(size_t)k * M + i] = A[(size_t)i * K + k];
        }
        for (int k = 0; k < K; ++k) {
            for (int j = 0; j < N; ++j) B_cm[(size_t)j * K + k] = B[(size_t)k * N + j];
        }
        for (size_t si = 0; si < sizeof(ss) / sizeof(ss[0]); ++si) {
            const int s = ss[si];
            ozaki_metal_gemm_options_t opt;
            ozaki_metal_gemm_options_init(&opt);
            opt.backend = OZAKI_BACKEND_METAL;
            opt.s = s;
            opt.scale_mode = OZAKI_SCALE_FAST;
            opt.crt_mode = OZAKI_CRT_LIMB16;

            /* Fast const_vec4 vs C11 exact reference (alpha=1, beta=0) */
            memset(C_fast, 0xAA, (size_t)M * (size_t)N * sizeof(double));
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         M, N, K, 1.0, A, K, B, N, 0.0, C_fast, N, &opt, NULL) == 0,
                  "12a fast s=%d succeeded", s);
            CHECK(ozaki_dgemm_ref(M, N, K, A, B, C_ref_cpu, s, OZAKI_SCALE_FAST,
                                  OZAKI_CRT_EXACT_INT, OZAKI_ENCODE_U32_BITOPS, 0, NULL) == 0,
                  "12a CPU ref s=%d succeeded", s);
            CHECK(memcmp(C_fast, C_ref_cpu, (size_t)M * (size_t)N * sizeof(double)) == 0,
                  "12a fast const_vec4 s=%d bit-exact vs C11 EXACT_INT", s);

            /* General epilogue alpha=0.1, beta=-0.3: RowMajor const_vec4_epilogue (padded ldc) vs ColMajor C^T swap */
            for (int i = 0; i < M; ++i) {
                for (int j = 0; j < N; ++j) {
                    const double c0 = sin((double)(i * 9 + j * 5)) * 0.4;
                    C_ep[(size_t)i * ld_pad + j] = c0;
                    C_cm[(size_t)j * (M + 5) + i] = c0;
                    C_cm_ref[(size_t)j * (M + 5) + i] = c0;
                }
            }
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         M, N, K, 0.1, A, K, B, N, -0.3, C_ep, ld_pad, &opt, NULL) == 0,
                  "12a RowMajor const_vec4_epilogue s=%d succeeded", s);
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         M, N, K, 0.1, A_cm, M, B_cm, K, -0.3, C_cm, M + 5, &opt, NULL) == 0,
                  "12a ColMajor C^T swap s=%d succeeded", s);
            int cm_diffs = 0;
            for (int i = 0; i < M; ++i) {
                for (int j = 0; j < N; ++j) {
                    if (memcmp(&C_ep[(size_t)i * ld_pad + j],
                               &C_cm[(size_t)j * (M + 5) + i], sizeof(double)) != 0) {
                        ++cm_diffs;
                    }
                }
            }
            CHECK(cm_diffs == 0, "12a RowMajor vs ColMajor C^T swap s=%d bit-exact (diffs=%d)", s, cm_diffs);

            /* Also compare against odd-N=131 scalar epilogue on the overlapping [M x 131] submatrix! */
            double *B131 = alloc_aligned_doubles((size_t)K * 131u);
            double *C131 = alloc_aligned_doubles((size_t)M * 131u);
            if (B131 && C131) {
                for (int k = 0; k < K; ++k) memcpy(B131 + (size_t)k * 131u, B + (size_t)k * (size_t)N, 131u * sizeof(double));
                for (int i = 0; i < M; ++i) {
                    for (int j = 0; j < 131; ++j) C131[(size_t)i * 131u + j] = sin((double)(i * 9 + j * 5)) * 0.4;
                }
                CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             M, 131, K, 0.1, A, K, B131, 131, -0.3, C131, 131, &opt, NULL) == 0,
                      "12a scalar epilogue N=131 s=%d succeeded", s);
                int ep_diffs = 0;
                for (int i = 0; i < M; ++i) {
                    if (memcmp(C_ep + (size_t)i * ld_pad, C131 + (size_t)i * 131u, 131u * sizeof(double)) != 0) {
                        ++ep_diffs;
                    }
                }
                CHECK(ep_diffs == 0, "12a const_vec4_epilogue vs scalar epilogue s=%d bit-exact (row_diffs=%d)",
                      s, ep_diffs);
            }
            free(B131); free(C131);

            /* Ultra-lean pow2 epilogue (alpha=-1, beta=1 & alpha=2, beta=-1) bit-exact vs scalar N=131 */
            const double pow2_alphas[2] = {-1.0, 2.0};
            const double pow2_betas[2]  = {1.0, -1.0};
            for (int pi = 0; pi < 2; ++pi) {
                for (int i = 0; i < M; ++i) {
                    for (int j = 0; j < N; ++j) {
                        const double c0 = cos((double)(i * 11 + j * 3)) * 0.35;
                        C_ep[(size_t)i * ld_pad + j] = c0;
                        C_cm[(size_t)j * (M + 5) + i] = c0;
                    }
                }
                CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             M, N, K, pow2_alphas[pi], A, K, B, N,
                                             pow2_betas[pi], C_ep, ld_pad, &opt, NULL) == 0,
                      "12a pow2 epilogue RowMajor s=%d case=%d", s, pi);
                CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             M, N, K, pow2_alphas[pi], A_cm, M, B_cm, K,
                                             pow2_betas[pi], C_cm, M + 5, &opt, NULL) == 0,
                      "12a pow2 epilogue ColMajor s=%d case=%d", s, pi);
                int p_diffs = 0;
                for (int i = 0; i < M; ++i) {
                    for (int j = 0; j < N; ++j) {
                        if (memcmp(&C_ep[(size_t)i * ld_pad + j],
                                   &C_cm[(size_t)j * (M + 5) + i], sizeof(double)) != 0) {
                            ++p_diffs;
                        }
                    }
                }
                CHECK(p_diffs == 0, "12a pow2 epilogue RowMajor vs ColMajor s=%d case=%d bit-exact (diffs=%d)",
                      s, pi, p_diffs);
            }

            /* Tail-column & last-row NaN in C rejected by check_finite_vec4_u2, C 100% untouched */
            for (int i = 0; i < M * ld_pad; ++i) C_ep[i] = (double)(i + 1);
            C_ep[(size_t)(M - 1) * (size_t)ld_pad + (size_t)(N - 1)] = NAN;
            double *C_snap = alloc_aligned_doubles((size_t)M * (size_t)ld_pad);
            if (C_snap) {
                memcpy(C_snap, C_ep, (size_t)M * (size_t)ld_pad * sizeof(double));
                CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             M, N, K, -1.0, A, K, B, N, 1.0, C_ep, ld_pad, &opt, NULL) == -1,
                      "12a check_finite_vec4_u2 tail NaN rejected s=%d", s);
                CHECK(memcmp(C_ep, C_snap, (size_t)M * (size_t)ld_pad * sizeof(double)) == 0,
                      "12a check_finite_vec4_u2 tail NaN left C untouched s=%d", s);
                free(C_snap);
            }
        }
    }
    free(A); free(B); free(C_fast); free(C_ep); free(C_ref_cpu);
    free(A_cm); free(B_cm); free(C_cm); free(C_cm_ref);

    /* 12b: GPU laswp with >1024 pivots (k2=1280, rows=1600, cols=64) using shared MTLBuffer path */
    {
        const int rows = 1600, cols = 64, ld = 1604, k1 = 0, k2 = 1280;
        const size_t bytes = (size_t)ld * (size_t)cols * sizeof(double);
        void *gpu_contents = NULL;
        void *mtl_buf = ozaki_metal_alloc_buffer_for_test(ctx, bytes, 0, &gpu_contents);
        double *cpu_ref = (double *)malloc(bytes);
        int *ipiv = (int *)malloc((size_t)k2 * sizeof(int));
        CHECK(mtl_buf && gpu_contents && cpu_ref && ipiv, "12b laswp>1024 alloc");
        if (mtl_buf && gpu_contents && cpu_ref && ipiv) {
            double *gpu_a = (double *)gpu_contents;
            for (int c = 0; c < cols; ++c) {
                for (int r = 0; r < rows; ++r) {
                    const double v = (double)(c * 10000 + r);
                    gpu_a[(size_t)c * ld + r] = v;
                    cpu_ref[(size_t)c * ld + r] = v;
                }
            }
            uint64_t rng = 0x12B001ULL;
            for (int i = k1; i < k2; ++i) {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                ipiv[i] = i + (int)(rng % (uint64_t)(rows - i));
            }
            /* Reference sequential swaps on [0, 16) and [24, cols) */
            for (int i = k1; i < k2; ++i) {
                const int p = ipiv[i];
                if (p == i) continue;
                for (int c = 0; c < cols; ++c) {
                    if (c >= 16 && c < 24) continue;
                    const double tmp = cpu_ref[(size_t)c * ld + i];
                    cpu_ref[(size_t)c * ld + i] = cpu_ref[(size_t)c * ld + p];
                    cpu_ref[(size_t)c * ld + p] = tmp;
                }
            }
            const int lrc = ozaki_metal_laswp_for_test(ctx, mtl_buf, rows, ld, 0, 16, 24, cols, k1, k2, ipiv);
            if (ozaki_metal_supports_apple10(ctx)) {
                CHECK(lrc == 0, "12b GPU laswp k2=1280 (>1024) executed on GPU (rc=%d)", lrc);
                int ldiffs = 0;
                for (int c = 0; c < cols; ++c) {
                    if (memcmp(gpu_a + (size_t)c * ld, cpu_ref + (size_t)c * ld, (size_t)rows * sizeof(double)) != 0) {
                        ++ldiffs;
                    }
                }
                CHECK(ldiffs == 0, "12b GPU laswp k2=1280 bit-exact vs CPU (col_diffs=%d)", ldiffs);
            } else {
                CHECK(lrc == OZAKI_METAL_LASWP_UNTOUCHED,
                      "12b non-Apple10 laswp returns UNTOUCHED (rc=%d)", lrc);
            }
        }
        ozaki_metal_release_buffer_for_test(mtl_buf);
        free(cpu_ref);
        free(ipiv);
    }

    /* 12c: ObjC++ Wave 1 hooks (preencoded_sync, encode_operand_buf, prepared_b_get_encoded,
     * syrk_upper + const_vec4_epilogue_upper, single-CB async submit) */
    {
        const int hrc = ozaki_metal_wave1_hooks_self_test_for_test(ctx);
        CHECK(hrc == 0, "12c Wave 1 ObjC++ hooks self-test passed (rc=%d)", hrc);
    }
}

static void test_group13_ir_s9_12_const_crt_parity(ozaki_metal_ctx_t *ctx) {
    printf("[Group 13] Ozaki-II IR s=8/9/10/11/12 const_vec4 fast+epilogue+pow2+colmajor bit-exact parity\n");

    const int ss[] = {8, 9, 10, 11, 12};
    const int M = 68, N = 132, K = 72;
    const int ld_pad = N + 3;
    double *A = alloc_aligned_doubles((size_t)M * (size_t)K);
    double *B = alloc_aligned_doubles((size_t)K * (size_t)N);
    double *C_fast = alloc_aligned_doubles((size_t)M * (size_t)N);
    double *C_ep = alloc_aligned_doubles((size_t)M * (size_t)ld_pad);
    double *C_ref_cpu = alloc_aligned_doubles((size_t)M * (size_t)N);
    double *A_cm = alloc_aligned_doubles((size_t)M * (size_t)K);
    double *B_cm = alloc_aligned_doubles((size_t)K * (size_t)N);
    double *C_cm = alloc_aligned_doubles((size_t)(M + 5) * (size_t)N);
    CHECK(A && B && C_fast && C_ep && C_ref_cpu && A_cm && B_cm && C_cm, "13 alloc");
    if (A && B && C_fast && C_ep && C_ref_cpu && A_cm && B_cm && C_cm) {
        fill_rand_doubles(A, (size_t)M * (size_t)K, 13001ULL, 2.5);
        fill_rand_doubles(B, (size_t)K * (size_t)N, 13002ULL, 2.5);
        /* Exercise signed-zero exactness (Z==0 -> +0.0) and tiny underflow edge cases */
        for (int k = 0; k < K; ++k) {
            A[k] = 0.0;
            B[(size_t)k * (size_t)N] = 0.0;
        }
        A[K + 1] = -1e-20;
        B[(size_t)1 * (size_t)N + 1] = 1e-20;
        for (int i = 0; i < M; ++i) {
            for (int k = 0; k < K; ++k) A_cm[(size_t)k * M + i] = A[(size_t)i * K + k];
        }
        for (int k = 0; k < K; ++k) {
            for (int j = 0; j < N; ++j) B_cm[(size_t)j * K + k] = B[(size_t)k * N + j];
        }

        for (size_t si = 0; si < sizeof(ss) / sizeof(ss[0]); ++si) {
            const int s = ss[si];
            ozaki_metal_gemm_options_t opt;
            ozaki_metal_gemm_options_init(&opt);
            opt.backend = OZAKI_BACKEND_METAL;
            opt.s = s;
            opt.scale_mode = OZAKI_SCALE_FAST;
            opt.crt_mode = OZAKI_CRT_LIMB16;

            /* 13a: Fast const_vec4 (alpha=1, beta=0) bit-exact vs C11 EXACT_INT */
            memset(C_fast, 0xAA, (size_t)M * (size_t)N * sizeof(double));
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         M, N, K, 1.0, A, K, B, N, 0.0, C_fast, N, &opt, NULL) == 0,
                  "13a fast const_vec4 s=%d succeeded", s);
            CHECK(ozaki_dgemm_ref(M, N, K, A, B, C_ref_cpu, s, OZAKI_SCALE_FAST,
                                  OZAKI_CRT_EXACT_INT, OZAKI_ENCODE_U32_BITOPS, 0, NULL) == 0,
                  "13a CPU EXACT_INT ref s=%d succeeded", s);
            CHECK(memcmp(C_fast, C_ref_cpu, (size_t)M * (size_t)N * sizeof(double)) == 0,
                  "13a fast const_vec4 s=%d bit-exact vs C11 EXACT_INT", s);

            /* 13b: General epilogue (alpha=0.1, beta=-0.3) RowMajor const_vec4_epilogue vs ColMajor & odd-N scalar */
            for (int i = 0; i < M; ++i) {
                for (int j = 0; j < N; ++j) {
                    const double c0 = sin((double)(i * 9 + j * 5)) * 0.4;
                    C_ep[(size_t)i * ld_pad + j] = c0;
                    C_cm[(size_t)j * (M + 5) + i] = c0;
                }
            }
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         M, N, K, 0.1, A, K, B, N, -0.3, C_ep, ld_pad, &opt, NULL) == 0,
                  "13b RowMajor const_vec4_epilogue s=%d succeeded", s);
            CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         M, N, K, 0.1, A_cm, M, B_cm, K, -0.3, C_cm, M + 5, &opt, NULL) == 0,
                  "13b ColMajor epilogue s=%d succeeded", s);
            int cm_diffs = 0;
            for (int i = 0; i < M; ++i) {
                for (int j = 0; j < N; ++j) {
                    if (memcmp(&C_ep[(size_t)i * ld_pad + j],
                               &C_cm[(size_t)j * (M + 5) + i], sizeof(double)) != 0) {
                        ++cm_diffs;
                    }
                }
            }
            CHECK(cm_diffs == 0, "13b RowMajor vs ColMajor epilogue s=%d bit-exact (diffs=%d)", s, cm_diffs);

            double *B131 = alloc_aligned_doubles((size_t)K * 131u);
            double *C131 = alloc_aligned_doubles((size_t)M * 131u);
            if (B131 && C131) {
                for (int k = 0; k < K; ++k) {
                    memcpy(B131 + (size_t)k * 131u, B + (size_t)k * (size_t)N, 131u * sizeof(double));
                }
                for (int i = 0; i < M; ++i) {
                    for (int j = 0; j < 131; ++j) C131[(size_t)i * 131u + j] = sin((double)(i * 9 + j * 5)) * 0.4;
                }
                CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             M, 131, K, 0.1, A, K, B131, 131, -0.3, C131, 131, &opt, NULL) == 0,
                      "13b odd-N scalar epilogue s=%d succeeded", s);
                int ep_diffs = 0;
                for (int i = 0; i < M; ++i) {
                    if (memcmp(C_ep + (size_t)i * ld_pad, C131 + (size_t)i * 131u, 131u * sizeof(double)) != 0) {
                        ++ep_diffs;
                    }
                }
                CHECK(ep_diffs == 0, "13b const_vec4_epilogue vs odd-N scalar s=%d bit-exact (row_diffs=%d)",
                      s, ep_diffs);

                /* 13c: pow2 epilogue (alpha=-1, beta=1 & alpha=2, beta=-1) RowMajor vs ColMajor & odd-N scalar */
                const double pow2_alphas[2] = {-1.0, 2.0};
                const double pow2_betas[2]  = {1.0, -1.0};
                for (int pi = 0; pi < 2; ++pi) {
                    for (int i = 0; i < M; ++i) {
                        for (int j = 0; j < N; ++j) {
                            const double c0 = cos((double)(i * 11 + j * 3)) * 0.35;
                            C_ep[(size_t)i * ld_pad + j] = c0;
                            C_cm[(size_t)j * (M + 5) + i] = c0;
                            if (j < 131) C131[(size_t)i * 131u + j] = c0;
                        }
                    }
                    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                                 M, N, K, pow2_alphas[pi], A, K, B, N,
                                                 pow2_betas[pi], C_ep, ld_pad, &opt, NULL) == 0,
                          "13c pow2 epilogue RowMajor s=%d case=%d", s, pi);
                    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                                 M, N, K, pow2_alphas[pi], A_cm, M, B_cm, K,
                                                 pow2_betas[pi], C_cm, M + 5, &opt, NULL) == 0,
                          "13c pow2 epilogue ColMajor s=%d case=%d", s, pi);
                    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                                 M, 131, K, pow2_alphas[pi], A, K, B131, 131,
                                                 pow2_betas[pi], C131, 131, &opt, NULL) == 0,
                          "13c pow2 epilogue scalar N=131 s=%d case=%d", s, pi);
                    int p_cm_diffs = 0, p_sc_diffs = 0;
                    for (int i = 0; i < M; ++i) {
                        for (int j = 0; j < N; ++j) {
                            if (memcmp(&C_ep[(size_t)i * ld_pad + j],
                                       &C_cm[(size_t)j * (M + 5) + i], sizeof(double)) != 0) {
                                ++p_cm_diffs;
                            }
                        }
                        if (memcmp(C_ep + (size_t)i * ld_pad, C131 + (size_t)i * 131u, 131u * sizeof(double)) != 0) {
                            ++p_sc_diffs;
                        }
                    }
                    CHECK(p_cm_diffs == 0 && p_sc_diffs == 0,
                          "13c pow2 epilogue s=%d case=%d bit-exact (cm=%d, sc=%d)",
                          s, pi, p_cm_diffs, p_sc_diffs);
                }
            }
            free(B131); free(C131);

            /* 13d: Tail NaN in C rejected leaving C 100% untouched */
            for (int i = 0; i < M * ld_pad; ++i) C_ep[i] = (double)(i + 1);
            C_ep[(size_t)(M - 1) * (size_t)ld_pad + (size_t)(N - 1)] = NAN;
            double *C_snap = alloc_aligned_doubles((size_t)M * (size_t)ld_pad);
            if (C_snap) {
                memcpy(C_snap, C_ep, (size_t)M * (size_t)ld_pad * sizeof(double));
                CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             M, N, K, -1.0, A, K, B, N, 1.0, C_ep, ld_pad, &opt, NULL) == -1,
                      "13d tail NaN rejected s=%d", s);
                CHECK(memcmp(C_ep, C_snap, (size_t)M * (size_t)ld_pad * sizeof(double)) == 0,
                      "13d tail NaN left C untouched s=%d", s);
                free(C_snap);
            }
        }
    }
    free(A); free(B); free(C_fast); free(C_ep); free(C_ref_cpu);
    free(A_cm); free(B_cm); free(C_cm);
}

/* ============================================================================
 * Group 14: Production GPU-Batched (tgid.z = B * s) strided_batched & batch
 * ============================================================================ */

static void test_group14_production_gpu_batched(ozaki_metal_ctx_t *ctx) {
    printf("[Group 14] Production GPU-batched (tgid.z = B * s): zero-copy, multi-chunk, 8 layouts, s=8..18, NaN/alias...\n");

    uint64_t rng = 0x1414babe0000cafeULL;
    ozaki_metal_gemm_options_t opt;
    ozaki_metal_gemm_options_init(&opt);
    opt.backend = OZAKI_BACKEND_METAL;
    opt.scale_mode = OZAKI_SCALE_FAST;
    opt.crt_mode = OZAKI_CRT_LIMB16;
    ozaki_metal_gemm_info_t info;
    char pso[128] = {0};

    /* 14a: Aligned page-aligned zero-copy strided_batched across s in {8, 12, 14, 16, 18} */
    {
        const int B = 8, M = 64, N = 64, K = 64;
        const size_t mat = (size_t)M * (size_t)N;
        const size_t tot = (size_t)B * mat;
        double *A = alloc_aligned_doubles(tot);
        double *Bmat = alloc_aligned_doubles(tot);
        double *C = alloc_aligned_doubles(tot);
        double *C_ref = alloc_aligned_doubles(mat);
        CHECK(A && Bmat && C && C_ref, "14a alloc");
        if (A && Bmat && C && C_ref) {
            fill_rand_doubles(A, tot, 14001ULL, 1.5);
            fill_rand_doubles(Bmat, tot, 14002ULL, 1.5);
            const int ss[] = {8, 9, 10, 11, 12, 14, 15, 16, 17, 18};
            for (size_t si = 0; si < sizeof(ss) / sizeof(ss[0]); ++si) {
                opt.s = ss[si];
                memset(C, 0xCC, tot * sizeof(double));
                CHECK(ozaki_metal_dgemm_strided_batched(
                          ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                          M, N, K, 1.0, A, K, (int64_t)mat, Bmat, N, (int64_t)mat,
                          0.0, C, N, (int64_t)mat, B, &opt, &info) == 0,
                      "14a strided_batched aligned s=%d", ss[si]);
                ozaki_metal_last_gemm_pso_name(ctx, pso, sizeof(pso));
                CHECK(strcmp(pso, "batched_prod_gemm_mod_u8_aligned") == 0,
                      "14a used batched_prod_gemm_mod_u8_aligned for s=%d (got '%s')", ss[si], pso);
                CHECK(info.actual_backend == OZAKI_BACKEND_METAL && info.actual_s == ss[si] &&
                      info.packed_a == 0 && info.packed_b == 0 && info.packed_c == 0,
                      "14a zero-copy info s=%d (pa=%d pb=%d pc=%d)",
                      ss[si], info.packed_a, info.packed_b, info.packed_c);
                int diffs = 0;
                for (int b = 0; b < B; ++b) {
                    ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                         M, N, K, 1.0, A + (size_t)b * mat, K,
                                         Bmat + (size_t)b * mat, N, 0.0, C_ref, N,
                                         ss[si], OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                         OZAKI_ENCODE_U32_BITOPS, 0);
                    if (memcmp(C + (size_t)b * mat, C_ref, mat * sizeof(double)) != 0) ++diffs;
                }
                CHECK(diffs == 0, "14a strided_batched s=%d bit-exact across B=%d (diffs=%d)", ss[si], B, diffs);
            }
        }
        free(A); free(Bmat); free(C); free(C_ref);
    }

    /* 14b: Forced multi-chunk execution via OZAKI_BATCHED_MAX_WS_MB=2 on B=16 x 64^3 s=16 */
    {
        const int B = 16, M = 64, N = 64, K = 64;
        const size_t mat = (size_t)M * (size_t)N;
        const size_t tot = (size_t)B * mat;
        double *A = alloc_aligned_doubles(tot);
        double *Bmat = alloc_aligned_doubles(tot);
        double *C = alloc_aligned_doubles(tot);
        double *C_snap = alloc_aligned_doubles(tot);
        double *C_ref = alloc_aligned_doubles(mat);
        CHECK(A && Bmat && C && C_snap && C_ref, "14b alloc");
        if (A && Bmat && C && C_snap && C_ref) {
            fill_rand_doubles(A, tot, 14101ULL, 1.5);
            fill_rand_doubles(Bmat, tot, 14102ULL, 1.5);
            opt.s = 16;

            setenv("OZAKI_BATCHED_MAX_WS_MB", "2", 1);
            CHECK(ozaki_metal_dgemm_strided_batched(
                      ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                      M, N, K, 1.0, A, K, (int64_t)mat, Bmat, N, (int64_t)mat,
                      0.0, C, N, (int64_t)mat, B, &opt, &info) == 0,
                  "14b multi-chunk strided_batched s=16");
            ozaki_metal_last_gemm_pso_name(ctx, pso, sizeof(pso));
            CHECK(strcmp(pso, "batched_prod_gemm_mod_u8_aligned") == 0,
                  "14b multi-chunk used batched_prod_gemm_mod_u8_aligned (got '%s')", pso);
            CHECK(info.profile.panel_count >= 2,
                  "14b multi-chunk split into >=2 chunks (got %d)", info.profile.panel_count);
            int diffs = 0;
            for (int b = 0; b < B; ++b) {
                ozaki_dgemm_blas_ref(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     M, N, K, 1.0, A + (size_t)b * mat, K,
                                     Bmat + (size_t)b * mat, N, 0.0, C_ref, N,
                                     16, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                     OZAKI_ENCODE_U32_BITOPS, 0);
                if (memcmp(C + (size_t)b * mat, C_ref, mat * sizeof(double)) != 0) ++diffs;
            }
            CHECK(diffs == 0, "14b multi-chunk s=16 bit-exact across all B=%d (diffs=%d)", B, diffs);

            /* 14d: Multi-chunk pre-write NaN in LAST chunk (item 15) leaves ALL C[0..15] untouched */
            for (size_t i = 0; i < tot; ++i) C[i] = (double)(i + 1u) * 0.25;
            memcpy(C_snap, C, tot * sizeof(double));
            const double saved_a15 = A[15 * mat + 13];
            A[15 * mat + 13] = NAN;
            CHECK(ozaki_metal_dgemm_strided_batched(
                      ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                      M, N, K, 1.0, A, K, (int64_t)mat, Bmat, N, (int64_t)mat,
                      0.5, C, N, (int64_t)mat, B, &opt, &info) == -1,
                  "14d multi-chunk tail-chunk NaN in A rejected under METAL");
            CHECK(memcmp(C, C_snap, tot * sizeof(double)) == 0,
                  "14d multi-chunk tail-chunk NaN left ALL C[0..15] untouched");

            /* AUTO falls back on chunk containing NaN and propagates IEEE-754 NaN to C[15] */
            ozaki_metal_gemm_options_t opt_auto = opt;
            opt_auto.backend = OZAKI_BACKEND_AUTO;
            opt_auto.auto_min_flops = 1;
            CHECK(ozaki_metal_dgemm_strided_batched(
                      ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                      M, N, K, 1.0, A, K, (int64_t)mat, Bmat, N, (int64_t)mat,
                      0.5, C, N, (int64_t)mat, B, &opt_auto, &info) == 0,
                  "14d multi-chunk tail-chunk NaN under AUTO succeeds");
            CHECK(info.fell_back_nonfinite == 1, "14d multi-chunk AUTO fell_back_nonfinite == 1");
            int c15_nan = 0;
            for (size_t i = 0; i < mat; ++i) if (isnan(C[15 * mat + i])) { c15_nan = 1; break; }
            CHECK(c15_nan == 1, "14d multi-chunk AUTO propagated NaN to C[15]");
            A[15 * mat + 13] = saved_a15;

            /* Tail-chunk NaN in C[15] rejected with beta!=0, ignored with beta==0.0/-0.0 */
            for (size_t i = 0; i < tot; ++i) C[i] = 1.0;
            C[15 * mat + 7] = INFINITY;
            memcpy(C_snap, C, tot * sizeof(double));
            CHECK(ozaki_metal_dgemm_strided_batched(
                      ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                      M, N, K, 1.0, A, K, (int64_t)mat, Bmat, N, (int64_t)mat,
                      1.0, C, N, (int64_t)mat, B, &opt, &info) == -1,
                  "14d multi-chunk tail-chunk Inf in C0 rejected with beta=1");
            CHECK(memcmp(C, C_snap, tot * sizeof(double)) == 0,
                  "14d multi-chunk tail-chunk Inf in C0 left ALL C[0..15] untouched");
            CHECK(ozaki_metal_dgemm_strided_batched(
                      ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                      M, N, K, 1.0, A, K, (int64_t)mat, Bmat, N, (int64_t)mat,
                      -0.0, C, N, (int64_t)mat, B, &opt, &info) == 0,
                  "14d multi-chunk beta=-0.0 ignores Inf in C0");

            /* 14e: Aliased C slices rejected untouched */
            memcpy(C_snap, C, tot * sizeof(double));
            CHECK(ozaki_metal_dgemm_strided_batched(
                      ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                      M, N, K, 1.0, A, K, (int64_t)mat, Bmat, N, (int64_t)mat,
                      0.0, C, N, 0, B, &opt, &info) == -1,
                  "14e aliased C stride_c=0 rejected");
            CHECK(memcmp(C, C_snap, tot * sizeof(double)) == 0,
                  "14e aliased C stride_c=0 left C untouched");
            CHECK(ozaki_metal_dgemm_strided_batched(
                      ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                      M, N, K, 1.0, A, K, (int64_t)mat, Bmat, N, (int64_t)mat,
                      0.0, C, N, (int64_t)N, B, &opt, &info) == -1,
                  "14e partial aliased C rejected");
            CHECK(memcmp(C, C_snap, tot * sizeof(double)) == 0,
                  "14e partial aliased C left C untouched");

            unsetenv("OZAKI_BATCHED_MAX_WS_MB");
        }
        free(A); free(Bmat); free(C); free(C_snap); free(C_ref);
    }

    /* 14c: All 8 (RowMajor/ColMajor) x (NN/NT/TN/TT) layouts on odd non-aligned (35x37x29) + general alpha/beta */
    {
        const int B = 4, M = 35, N = 37, K = 29;
        const ozaki_order_t orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
        const ozaki_transpose_t trs[2] = {OZAKI_NO_TRANS, OZAKI_TRANS};
        opt.s = 16;
        for (int oi = 0; oi < 2; ++oi) {
            for (int ta = 0; ta < 2; ++ta) {
                for (int tb = 0; tb < 2; ++tb) {
                    const ozaki_order_t ord = orders[oi];
                    const ozaki_transpose_t tA = trs[ta];
                    const ozaki_transpose_t tB = trs[tb];
                    const int a_rows = (ord == OZAKI_ROW_MAJOR)
                        ? ((tA == OZAKI_NO_TRANS) ? M : K)
                        : ((tA == OZAKI_NO_TRANS) ? K : M);
                    const int a_cols = (ord == OZAKI_ROW_MAJOR)
                        ? ((tA == OZAKI_NO_TRANS) ? K : M)
                        : ((tA == OZAKI_NO_TRANS) ? M : K);
                    const int b_rows = (ord == OZAKI_ROW_MAJOR)
                        ? ((tB == OZAKI_NO_TRANS) ? K : N)
                        : ((tB == OZAKI_NO_TRANS) ? N : K);
                    const int b_cols = (ord == OZAKI_ROW_MAJOR)
                        ? ((tB == OZAKI_NO_TRANS) ? N : K)
                        : ((tB == OZAKI_NO_TRANS) ? K : N);
                    const int c_rows = (ord == OZAKI_ROW_MAJOR) ? M : N;
                    const int c_cols = (ord == OZAKI_ROW_MAJOR) ? N : M;
                    const int lda = a_cols + 3;
                    const int ldb = b_cols + 5;
                    const int ldc = c_cols + 2;
                    const int64_t sa = (int64_t)a_rows * lda + 4;
                    const int64_t sb = (int64_t)b_rows * ldb + 6;
                    const int64_t sc = (int64_t)c_rows * ldc + 3;
                    const double qnan = bits_f64(0x7ff8000012345678ULL);

                    double *A = (double *)malloc((size_t)B * (size_t)sa * sizeof(double));
                    double *Bmat = (double *)malloc((size_t)B * (size_t)sb * sizeof(double));
                    double *C = (double *)malloc((size_t)B * (size_t)sc * sizeof(double));
                    double *C_ref = (double *)malloc((size_t)B * (size_t)sc * sizeof(double));
                    for (int b = 0; b < B; ++b) {
                        fill_strided_with_canaries(A + (size_t)b * sa, a_rows, a_cols, lda, &rng, qnan);
                        fill_strided_with_canaries(Bmat + (size_t)b * sb, b_rows, b_cols, ldb, &rng, qnan);
                        fill_strided_with_canaries(C + (size_t)b * sc, c_rows, c_cols, ldc, &rng, qnan);
                        memcpy(C_ref + (size_t)b * sc, C + (size_t)b * sc, (size_t)c_rows * (size_t)ldc * sizeof(double));
                    }

                    CHECK(ozaki_metal_dgemm_strided_batched(
                              ctx, ord, tA, tB, M, N, K,
                              -0.75, A, lda, sa, Bmat, ldb, sb, 0.45, C, ldc, sc,
                              B, &opt, &info) == 0,
                          "14c layout oi=%d ta=%d tb=%d", oi, ta, tb);
                    ozaki_metal_last_gemm_pso_name(ctx, pso, sizeof(pso));
                    CHECK(strcmp(pso, "batched_prod_gemm_mod_u8_general") == 0,
                          "14c layout oi=%d ta=%d tb=%d used batched_prod_gemm_mod_u8_general (got '%s')",
                          oi, ta, tb, pso);
                    int bad = 0;
                    for (int b = 0; b < B; ++b) {
                        ozaki_dgemm_blas_ref(ord, tA, tB, M, N, K,
                                             -0.75, A + (size_t)b * sa, lda,
                                             Bmat + (size_t)b * sb, ldb,
                                             0.45, C_ref + (size_t)b * sc, ldc,
                                             16, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                             OZAKI_ENCODE_U32_BITOPS, 0);
                        if (compare_strided_bit_exact(C + (size_t)b * sc, C_ref + (size_t)b * sc,
                                                      c_rows, c_cols, ldc, qnan, 1) != 0) {
                            ++bad;
                        }
                    }
                    CHECK(bad == 0, "14c layout oi=%d ta=%d tb=%d bit-exact + canaries intact (bad=%d)",
                          oi, ta, tb, bad);
                    free(A); free(Bmat); free(C); free(C_ref);
                }
            }
        }
    }

    /* 14f: Pointer-array ozaki_metal_dgemm_batch on aligned 64^3 (RowMajor & ColMajor) */
    {
        const int B = 6, M = 64, N = 64, K = 64;
        const size_t mat = (size_t)M * (size_t)N;
        double *As[6], *Bs[6], *Cs[6];
        const double *cAs[6], *cBs[6];
        double *C_ref = alloc_aligned_doubles(mat);
        for (int b = 0; b < B; ++b) {
            As[b] = alloc_aligned_doubles(mat);
            Bs[b] = alloc_aligned_doubles(mat);
            Cs[b] = alloc_aligned_doubles(mat);
            fill_rand_doubles(As[b], mat, 14600ULL + (uint64_t)b * 3u, 1.0);
            fill_rand_doubles(Bs[b], mat, 14601ULL + (uint64_t)b * 3u, 1.0);
            cAs[b] = As[b];
            cBs[b] = Bs[b];
        }
        opt.s = 16;
        for (int oi = 0; oi < 2; ++oi) {
            const ozaki_order_t ord = (oi == 0) ? OZAKI_ROW_MAJOR : OZAKI_COL_MAJOR;
            CHECK(ozaki_metal_dgemm_batch(ctx, ord, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                          M, N, K, 1.0, cAs, K, cBs, N, 0.0, Cs, N, B, &opt, &info) == 0,
                  "14f pointer-array batch ord=%d", oi);
            ozaki_metal_last_gemm_pso_name(ctx, pso, sizeof(pso));
            CHECK(strcmp(pso, "batched_prod_gemm_mod_u8_aligned") == 0,
                  "14f pointer-array batch ord=%d used batched_prod_gemm_mod_u8_aligned (got '%s')", oi, pso);
            int diffs = 0;
            for (int b = 0; b < B; ++b) {
                ozaki_dgemm_blas_ref(ord, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                                     1.0, cAs[b], K, cBs[b], N, 0.0, C_ref, N,
                                     16, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,
                                     OZAKI_ENCODE_U32_BITOPS, 0);
                if (memcmp(Cs[b], C_ref, mat * sizeof(double)) != 0) ++diffs;
            }
            CHECK(diffs == 0, "14f pointer-array batch ord=%d bit-exact (diffs=%d)", oi, diffs);
        }
        for (int b = 0; b < B; ++b) { free(As[b]); free(Bs[b]); free(Cs[b]); }
        free(C_ref);
    }
}

/* ============================================================================
 * Group 15: Small-Matrix Batched Micro-Tile, Fused SE, SLC Sub-Chunking &
 *           Overlapped Pipeline Bit-Exact Parity vs Single-Matrix DGEMM
 * ============================================================================ */

static void test_group15_batched_microtile_and_slc_parity(ozaki_metal_ctx_t *ctx) {
    printf("[Group 15] Batched micro-tile, fused SE, SLC overlap: N=17..512, B=1..64, s=8/10/14/16, 8 layouts, extremes, NaN...\n");

    uint64_t rng = 0x1515deadbeef0042ULL;
    ozaki_metal_gemm_options_t opt_ref;
    ozaki_metal_gemm_options_init(&opt_ref);
    opt_ref.backend = OZAKI_BACKEND_METAL;
    opt_ref.scale_mode = OZAKI_SCALE_FAST;
    opt_ref.crt_mode = OZAKI_CRT_LIMB16;

    /* 15a: Shape x batch x moduli parity sweep vs sequential single-matrix ozaki_metal_dgemm_blas:
     * Covers all required N in {17, 32, 64, 96, 128, 192, 256, 320, 512},
     * batch in {1, 3, 16, 64}, s in {8, 10, 14, 16}, both METAL and AUTO(min_flops=1). */
    {
        const struct {
            int N;
            int B;
            int s;
            int use_auto;
        } cases[] = {
            { 17,  1,  8, 0}, { 17,  3, 10, 1}, { 17, 16, 14, 0}, { 17, 64, 16, 1},
            { 32,  1, 14, 0}, { 32,  3, 16, 1}, { 32, 64,  8, 0}, { 32, 16, 10, 1},
            { 64,  1, 16, 0}, { 64,  3,  8, 1}, { 64, 16, 14, 0}, { 64, 64, 10, 1},
            { 96,  3, 14, 0}, { 96, 16, 16, 1}, { 96, 64, 14, 1},
            {128,  1, 10, 0}, {128,  3, 14, 1}, {128, 16,  8, 0}, {128, 64, 16, 1},
            {192,  1, 14, 0}, {192,  3, 16, 1}, {192, 16, 10, 0}, {192, 16, 14, 1},
            {256,  3,  8, 0}, {256, 16, 14, 1}, {256, 16, 16, 0},
            {320,  3, 14, 0}, {320, 16, 16, 1},
            {512,  1, 14, 0}, {512,  3, 10, 1}, {512,  3, 16, 0}, {512, 16, 14, 1},
        };
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const int N = cases[ci].N;
            const int B = cases[ci].B;
            const int s = cases[ci].s;
            const size_t mat = (size_t)N * (size_t)N;
            const size_t tot = (size_t)B * mat;
            double *A = alloc_aligned_doubles(tot);
            double *Bmat = alloc_aligned_doubles(tot);
            double *C = alloc_aligned_doubles(tot);
            double *C_ref = alloc_aligned_doubles(mat);
            CHECK(A && Bmat && C && C_ref, "15a alloc N=%d B=%d", N, B);
            if (A && Bmat && C && C_ref) {
                fill_rand_doubles(A, tot, 15000ULL + (uint64_t)ci * 7u, 1.0);
                fill_rand_doubles(Bmat, tot, 15001ULL + (uint64_t)ci * 7u, 1.0);
                memset(C, 0xCC, tot * sizeof(double));
                ozaki_metal_gemm_options_t opt = opt_ref;
                opt.s = s;
                if (cases[ci].use_auto) {
                    opt.backend = OZAKI_BACKEND_AUTO;
                    opt.auto_min_flops = 1;
                }
                ozaki_metal_gemm_info_t info;
                CHECK(ozaki_metal_dgemm_strided_batched(
                          ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                          N, N, N, 1.0, A, N, (int64_t)mat, Bmat, N, (int64_t)mat,
                          0.0, C, N, (int64_t)mat, B, &opt, &info) == 0,
                      "15a strided_batched N=%d B=%d s=%d auto=%d", N, B, s, cases[ci].use_auto);
                CHECK(info.actual_backend == OZAKI_BACKEND_METAL && info.actual_s == s,
                      "15a ran on Metal N=%d B=%d s=%d (backend=%d actual_s=%d)",
                      N, B, s, info.actual_backend, info.actual_s);
                opt_ref.s = s;
                int diffs = 0;
                for (int b = 0; b < B; ++b) {
                    if (ozaki_metal_dgemm_blas(
                            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            N, N, N, 1.0, A + (size_t)b * mat, N,
                            Bmat + (size_t)b * mat, N, 0.0, C_ref, N,
                            &opt_ref, NULL) != 0) {
                        diffs = -1;
                        break;
                    }
                    if (memcmp(C + (size_t)b * mat, C_ref, mat * sizeof(double)) != 0) ++diffs;
                }
                CHECK(diffs == 0,
                      "15a N=%d B=%d s=%d auto=%d bit-exact vs single-matrix Metal DGEMM (diffs=%d)",
                      N, B, s, cases[ci].use_auto, diffs);
            }
            free(A); free(Bmat); free(C); free(C_ref);
        }
    }

    /* 15b: All 8 (RowMajor/ColMajor) x (NN/NT/TN/TT) layouts across K=64 (trans_64 + reg-resident fused),
     * K=96 (32x32 non-64-multiple), K=192 (trans_128 + fused_trans_multi), K=512 (K<=512 trans fuse),
     * testing both alpha=1/beta=0 and general alpha/beta. */
    {
        const struct {
            int M, N, K, B, s;
            double alpha, beta;
        } lcases[] = {
            { 64,  64,  64, 4, 14,  1.0,  0.0},
            { 96,  80,  96, 4, 16, -0.35, 0.65},
            {192, 160, 192, 4, 14,  1.0,  0.0},
            {128, 128, 512, 8, 16,  1.0,  0.0},
        };
        const ozaki_order_t orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
        const ozaki_transpose_t trs[2] = {OZAKI_NO_TRANS, OZAKI_TRANS};
        for (size_t ci = 0; ci < sizeof(lcases) / sizeof(lcases[0]); ++ci) {
            const int M = lcases[ci].M, N = lcases[ci].N, K = lcases[ci].K;
            const int B = lcases[ci].B, s = lcases[ci].s;
            const double alpha = lcases[ci].alpha, beta = lcases[ci].beta;
            for (int oi = 0; oi < 2; ++oi) {
                for (int ta = 0; ta < 2; ++ta) {
                    for (int tb = 0; tb < 2; ++tb) {
                        const ozaki_order_t ord = orders[oi];
                        const ozaki_transpose_t tA = trs[ta];
                        const ozaki_transpose_t tB = trs[tb];
                        int ao, ai, bo, bi, co, ci_d;
                        phys_dims(ord, tA, M, K, &ao, &ai);
                        phys_dims(ord, tB, K, N, &bo, &bi);
                        phys_dims(ord, OZAKI_NO_TRANS, M, N, &co, &ci_d);
                        const size_t sa = (size_t)ao * (size_t)ai;
                        const size_t sb = (size_t)bo * (size_t)bi;
                        const size_t sc = (size_t)co * (size_t)ci_d;
                        double *A = alloc_aligned_doubles((size_t)B * sa);
                        double *Bmat = alloc_aligned_doubles((size_t)B * sb);
                        double *C = alloc_aligned_doubles((size_t)B * sc);
                        double *C_ref = alloc_aligned_doubles((size_t)B * sc);
                        CHECK(A && Bmat && C && C_ref, "15b alloc ci=%zu", ci);
                        if (A && Bmat && C && C_ref) {
                            fill_rand_doubles(A, (size_t)B * sa, 15200ULL + ci * 31u + oi * 7u + ta * 3u + tb, 1.0);
                            fill_rand_doubles(Bmat, (size_t)B * sb, 15300ULL + ci * 31u + oi * 7u + ta * 3u + tb, 1.0);
                            fill_rand_doubles(C, (size_t)B * sc, 15400ULL + ci * 31u + oi * 7u + ta * 3u + tb, 0.5);
                            memcpy(C_ref, C, (size_t)B * sc * sizeof(double));
                            ozaki_metal_gemm_options_t opt = opt_ref;
                            opt.s = s;
                            opt.backend = OZAKI_BACKEND_AUTO;
                            opt.auto_min_flops = 1;
                            ozaki_metal_gemm_info_t info;
                            CHECK(ozaki_metal_dgemm_strided_batched(
                                      ctx, ord, tA, tB, M, N, K, alpha,
                                      A, ai, (int64_t)sa, Bmat, bi, (int64_t)sb,
                                      beta, C, ci_d, (int64_t)sc, B, &opt, &info) == 0,
                                  "15b ci=%zu ord=%d ta=%d tb=%d", ci, oi, ta, tb);
                            CHECK(info.actual_backend == OZAKI_BACKEND_METAL,
                                  "15b ci=%zu ord=%d ta=%d tb=%d ran on Metal", ci, oi, ta, tb);
                            opt_ref.s = s;
                            int diffs = 0;
                            for (int b = 0; b < B; ++b) {
                                if (ozaki_metal_dgemm_blas(
                                        ctx, ord, tA, tB, M, N, K, alpha,
                                        A + (size_t)b * sa, ai, Bmat + (size_t)b * sb, bi,
                                        beta, C_ref + (size_t)b * sc, ci_d,
                                        &opt_ref, NULL) != 0) {
                                    diffs = -1;
                                    break;
                                }
                                if (memcmp(C + (size_t)b * sc, C_ref + (size_t)b * sc, sc * sizeof(double)) != 0) {
                                    ++diffs;
                                }
                            }
                            CHECK(diffs == 0,
                                  "15b ci=%zu (%dx%dx%d B=%d s=%d) ord=%d ta=%d tb=%d bit-exact (diffs=%d)",
                                  ci, M, N, K, B, s, oi, ta, tb, diffs);
                        }
                        free(A); free(Bmat); free(C); free(C_ref);
                    }
                }
            }
        }
    }

    /* 15c: Env-knob ablation parity matrix: TILE={32,64}, SLC_MB={0,4}, FUSED_SE={0,1},
     * PLANE_PAD={0,1}, OVERLAP={0,1} across NN/NT/TN/TT, METAL & AUTO, s=14 & s=16. */
    {
        const int B = 16, M = 192, N = 160, K = 256;
        const size_t sa = (size_t)M * (size_t)K;
        const size_t sb = (size_t)K * (size_t)N;
        const size_t sc = (size_t)M * (size_t)N;
        double *A = alloc_aligned_doubles((size_t)B * sa);
        double *Bmat = alloc_aligned_doubles((size_t)B * sb);
        double *C = alloc_aligned_doubles((size_t)B * sc);
        double *C_ref = alloc_aligned_doubles((size_t)B * sc);
        CHECK(A && Bmat && C && C_ref, "15c alloc");
        if (A && Bmat && C && C_ref) {
            fill_rand_doubles(A, (size_t)B * sa, 15501ULL, 1.0);
            fill_rand_doubles(Bmat, (size_t)B * sb, 15502ULL, 1.0);
            opt_ref.s = 14;
            for (int b = 0; b < B; ++b) {
                CHECK(ozaki_metal_dgemm_blas(
                          ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                          M, N, K, 1.0, A + (size_t)b * sa, K,
                          Bmat + (size_t)b * sb, N, 0.0, C_ref + (size_t)b * sc, N,
                          &opt_ref, NULL) == 0,
                      "15c ref b=%d", b);
            }
            const struct {
                const char *tile;
                const char *slc;
                const char *fused;
                const char *ppad;
                const char *ovlp;
                int use_auto;
            } knobs[] = {
                {"32", "0", "0", "0", "0", 0},
                {"32", "0", "1", "1", "0", 0},
                {"64", "0", "1", "1", "0", 1},
                {"32", "4", "0", "1", "0", 0},
                {"32", "4", "0", "1", "1", 0},
                {"64", "4", "1", "1", "0", 1},
                {"32", "4", "1", "1", "1", 1},
                {"64", "4", "1", "0", "1", 1},
            };
            for (size_t ki = 0; ki < sizeof(knobs) / sizeof(knobs[0]); ++ki) {
                setenv("OZAKI_BATCHED_TILE", knobs[ki].tile, 1);
                setenv("OZAKI_BATCHED_SLC_MB", knobs[ki].slc, 1);
                setenv("OZAKI_BATCHED_FUSED_SE", knobs[ki].fused, 1);
                setenv("OZAKI_BATCHED_PLANE_PAD", knobs[ki].ppad, 1);
                setenv("OZAKI_BATCHED_OVERLAP", knobs[ki].ovlp, 1);
                ozaki_metal_gemm_options_t opt = opt_ref;
                opt.s = 14;
                if (knobs[ki].use_auto) {
                    opt.backend = OZAKI_BACKEND_AUTO;
                    opt.auto_min_flops = 1;
                }
                memset(C, 0xA5, (size_t)B * sc * sizeof(double));
                ozaki_metal_gemm_info_t info;
                CHECK(ozaki_metal_dgemm_strided_batched(
                          ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                          M, N, K, 1.0, A, K, (int64_t)sa, Bmat, N, (int64_t)sb,
                          0.0, C, N, (int64_t)sc, B, &opt, &info) == 0,
                      "15c knob[%zu] tile=%s slc=%s fused=%s ppad=%s ovlp=%s auto=%d",
                      ki, knobs[ki].tile, knobs[ki].slc, knobs[ki].fused,
                      knobs[ki].ppad, knobs[ki].ovlp, knobs[ki].use_auto);
                CHECK(memcmp(C, C_ref, (size_t)B * sc * sizeof(double)) == 0,
                      "15c knob[%zu] bit-exact vs single-matrix ref", ki);
            }
            unsetenv("OZAKI_BATCHED_TILE");
            unsetenv("OZAKI_BATCHED_SLC_MB");
            unsetenv("OZAKI_BATCHED_FUSED_SE");
            unsetenv("OZAKI_BATCHED_PLANE_PAD");
            unsetenv("OZAKI_BATCHED_OVERLAP");
        }
        free(A); free(Bmat); free(C); free(C_ref);
    }

    /* 15d: Floor-boundary ambiguity recovery (K=96) + extreme exponents (1e+100, 1e-100, subnormals, 0) */
    {
        const int B = 16, N = 96;
        const size_t mat = (size_t)N * (size_t)N;
        const size_t tot = (size_t)B * mat;
        double *A = alloc_aligned_doubles(tot);
        double *Bmat = alloc_aligned_doubles(tot);
        double *C = alloc_aligned_doubles(tot);
        double *C_ref = alloc_aligned_doubles(tot);
        CHECK(A && Bmat && C && C_ref, "15d alloc");
        if (A && Bmat && C && C_ref) {
            fill_rand_doubles(A, tot, 15601ULL, 1.0);
            fill_rand_doubles(Bmat, tot, 15602ULL, 1.0);
            /* Inject exact-boundary rows/cols, zero rows/cols, and extreme-exponent rows/cols */
            for (int k = 0; k < N; ++k) {
                A[0 * mat + 0 * N + k] = 1.0;        /* ||row||^2 = 96 */
                A[1 * mat + 3 * N + k] = 0.0;        /* exact zero row */
                A[2 * mat + 5 * N + k] = 1.0e100 * (double)((k & 1) ? 1 : -1);
                A[3 * mat + 7 * N + k] = 1.0e-100 * (double)((k % 3) - 1);
                A[4 * mat + 9 * N + k] = 1.0e-310;   /* subnormal */
                Bmat[0 * mat + k * N + 2] = 0.0;     /* exact zero col */
                Bmat[2 * mat + k * N + 4] = 1.0e-100;
                Bmat[3 * mat + k * N + 6] = 1.0e100;
                Bmat[4 * mat + k * N + 8] = 1.0e-310;
            }
            opt_ref.s = 14;
            for (int b = 0; b < B; ++b) {
                CHECK(ozaki_metal_dgemm_blas(
                          ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                          N, N, N, 1.0, A + (size_t)b * mat, N,
                          Bmat + (size_t)b * mat, N, 0.0, C_ref + (size_t)b * mat, N,
                          &opt_ref, NULL) == 0,
                      "15d ref b=%d", b);
            }
            const struct { const char *slc; int use_auto; } modes[] = {
                {"0", 0}, {"1", 0}, {"1", 1}, {"0", 1}
            };
            for (size_t mi = 0; mi < sizeof(modes) / sizeof(modes[0]); ++mi) {
                setenv("OZAKI_BATCHED_SLC_MB", modes[mi].slc, 1);
                setenv("OZAKI_BATCHED_OVERLAP", "1", 1);
                ozaki_metal_gemm_options_t opt = opt_ref;
                opt.s = 14;
                if (modes[mi].use_auto) {
                    opt.backend = OZAKI_BACKEND_AUTO;
                    opt.auto_min_flops = 1;
                }
                memset(C, 0x5A, tot * sizeof(double));
                CHECK(ozaki_metal_dgemm_strided_batched(
                          ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                          N, N, N, 1.0, A, N, (int64_t)mat, Bmat, N, (int64_t)mat,
                          0.0, C, N, (int64_t)mat, B, &opt, NULL) == 0,
                      "15d extreme/ambiguity mode[%zu] slc=%s auto=%d",
                      mi, modes[mi].slc, modes[mi].use_auto);
                CHECK(memcmp(C, C_ref, tot * sizeof(double)) == 0,
                      "15d extreme/ambiguity mode[%zu] bit-exact vs single-matrix ref", mi);
            }
            unsetenv("OZAKI_BATCHED_SLC_MB");
            unsetenv("OZAKI_BATCHED_OVERLAP");
        }
        free(A); free(Bmat); free(C); free(C_ref);
    }

    /* 15e: Overlapped multi-sub-chunk (SLC_MB=1, OVERLAP=1) pre-write non-finite contract (METAL vs AUTO)
     * plus broadcast stride_a=0 / stride_b=0 parity! */
    {
        const int B = 16, N = 128;
        const size_t mat = (size_t)N * (size_t)N;
        const size_t tot = (size_t)B * mat;
        double *A = alloc_aligned_doubles(tot);
        double *Bmat = alloc_aligned_doubles(tot);
        double *C = alloc_aligned_doubles(tot);
        double *C_snap = alloc_aligned_doubles(tot);
        double *C_ref = alloc_aligned_doubles(mat);
        CHECK(A && Bmat && C && C_snap && C_ref, "15e alloc");
        if (A && Bmat && C && C_snap && C_ref) {
            fill_rand_doubles(A, tot, 15701ULL, 1.0);
            fill_rand_doubles(Bmat, tot, 15702ULL, 1.0);
            for (size_t i = 0; i < tot; ++i) C[i] = (double)(i % 97u) * 0.125 - 4.0;
            memcpy(C_snap, C, tot * sizeof(double));

            setenv("OZAKI_BATCHED_SLC_MB", "1", 1);
            setenv("OZAKI_BATCHED_OVERLAP", "1", 1);

            /* METAL: NaN in middle sub-chunk (item 5) rejected, ALL C[0..15] untouched */
            const double saved_a5 = A[5 * mat + 19];
            A[5 * mat + 19] = NAN;
            ozaki_metal_gemm_options_t opt_m = opt_ref;
            opt_m.s = 14;
            CHECK(ozaki_metal_dgemm_strided_batched(
                      ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                      N, N, N, 1.0, A, N, (int64_t)mat, Bmat, N, (int64_t)mat,
                      0.5, C, N, (int64_t)mat, B, &opt_m, NULL) == -1,
                  "15e SLC=1 OVERLAP=1 METAL rejects mid-batch NaN");
            CHECK(memcmp(C, C_snap, tot * sizeof(double)) == 0,
                  "15e SLC=1 OVERLAP=1 METAL leaves ALL C untouched on mid-batch NaN");

            /* AUTO (fused_se + overlap): falls back ONLY for sub-chunk containing item 5,
             * propagates NaN to C[5], and produces bit-exact GPU results for valid items! */
            ozaki_metal_gemm_options_t opt_a = opt_ref;
            opt_a.s = 14;
            opt_a.backend = OZAKI_BACKEND_AUTO;
            opt_a.auto_min_flops = 1;
            ozaki_metal_gemm_info_t info;
            CHECK(ozaki_metal_dgemm_strided_batched(
                      ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                      N, N, N, 1.0, A, N, (int64_t)mat, Bmat, N, (int64_t)mat,
                      0.5, C, N, (int64_t)mat, B, &opt_a, &info) == 0,
                  "15e SLC=1 OVERLAP=1 AUTO succeeds on mid-batch NaN");
            CHECK(info.fell_back_nonfinite == 1, "15e AUTO fell_back_nonfinite == 1");
            int c5_nan = 0;
            for (size_t i = 0; i < mat; ++i) if (isnan(C[5 * mat + i])) { c5_nan = 1; break; }
            CHECK(c5_nan == 1, "15e AUTO propagated NaN to C[5]");
            /* Verify item 0 and item 15 (disjoint sub-chunks) match single-matrix Metal DGEMM */
            opt_ref.s = 14;
            const int check_bs[2] = {0, B - 1};
            for (int k = 0; k < 2; ++k) {
                const int b = check_bs[k];
                memcpy(C_ref, C_snap + (size_t)b * mat, mat * sizeof(double));
                CHECK(ozaki_metal_dgemm_blas(
                          ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                          N, N, N, 1.0, A + (size_t)b * mat, N,
                          Bmat + (size_t)b * mat, N, 0.5, C_ref, N,
                          &opt_ref, NULL) == 0,
                      "15e ref valid b=%d", b);
                CHECK(memcmp(C + (size_t)b * mat, C_ref, mat * sizeof(double)) == 0,
                      "15e AUTO overlapped valid sub-chunk b=%d bit-exact", b);
            }
            A[5 * mat + 19] = saved_a5;

            /* Broadcast stride_b = 0 under SLC_MB=1, OVERLAP=1, AUTO */
            memset(C, 0xCC, tot * sizeof(double));
            CHECK(ozaki_metal_dgemm_strided_batched(
                      ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                      N, N, N, 1.0, A, N, (int64_t)mat, Bmat, N, 0,
                      0.0, C, N, (int64_t)mat, B, &opt_a, &info) == 0,
                  "15e broadcast stride_b=0 SLC=1 OVERLAP=1 AUTO");
            int bcast_diffs = 0;
            for (int b = 0; b < B; ++b) {
                ozaki_metal_dgemm_blas(
                    ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                    N, N, N, 1.0, A + (size_t)b * mat, N, Bmat, N, 0.0, C_ref, N,
                    &opt_ref, NULL);
                if (memcmp(C + (size_t)b * mat, C_ref, mat * sizeof(double)) != 0) ++bcast_diffs;
            }
            CHECK(bcast_diffs == 0, "15e broadcast stride_b=0 bit-exact (diffs=%d)", bcast_diffs);

            unsetenv("OZAKI_BATCHED_SLC_MB");
            unsetenv("OZAKI_BATCHED_OVERLAP");
        }
        free(A); free(Bmat); free(C); free(C_snap); free(C_ref);
    }
    (void)rng;
}

static void check_crt_output_finiteness(ozaki_metal_ctx_t *ctx, const char *stage) {
    int nonfinite = -1;
    double value = NAN;
    int rc = ozaki_metal_dgemm_crt_finiteness_for_test(ctx, 1, &nonfinite, &value);
    CHECK(rc == 0 && nonfinite == 1 && value == INFINITY,
          "%s beta=1 CRT overflow: rc=%d, nonfinite=%d, value=%g", stage, rc, nonfinite, value);

    rc = ozaki_metal_dgemm_crt_finiteness_for_test(ctx, 0, &nonfinite, &value);
    CHECK(rc == 0 && nonfinite == 0 && value == 7.0,
          "%s beta=1 finite CRT result after overflow: rc=%d, nonfinite=%d, value=%g",
          stage, rc, nonfinite, value);
}

static void test_resource_profile_panels(void) {
    char err[512] = {0};
    ozaki_metal_ctx_t *bad_name = ozaki_metal_create_with_resource_profile(
        OZAKI_METAL_TILE_AUTO, "invalid", err, sizeof(err));
    CHECK(bad_name == NULL, "invalid explicit resource profile must be rejected");
    ozaki_metal_ctx_t *empty_name = ozaki_metal_create_with_resource_profile(
        OZAKI_METAL_TILE_AUTO, "", err, sizeof(err));
    CHECK(empty_name == NULL, "empty explicit resource profile must be rejected");

    err[0] = '\0';
    ozaki_metal_ctx_t *ctx = ozaki_metal_create_with_resource_profile(
        OZAKI_METAL_TILE_AUTO, "balanced", err, sizeof(err));
    CHECK(ctx != NULL, "create balanced context: %s", err);
    if (!ctx) return;

    CHECK(ozaki_metal_standard_workspace_trim_for_test(ctx) == 1,
          "oversize idle standard and batch slots expire, active and small slots stay");

    check_crt_output_finiteness(ctx, "initial");
    ozaki_metal_trim_workspace(ctx);
    check_crt_output_finiteness(ctx, "after explicit trim");
    CHECK(ozaki_metal_simulate_pressure_for_test(0) > 0, "balanced accepts pressure WARN");
    check_crt_output_finiteness(ctx, "after pressure WARN");
    CHECK(ozaki_metal_simulate_pressure_for_test(1) > 0, "balanced accepts pressure CRITICAL");
    check_crt_output_finiteness(ctx, "after pressure CRITICAL");

    /* Trigger the real threshold with a skinny output to keep this test light. */
    const int m = 4096, n = 24, k = 4096, ldc = n + 3;
    const size_t a_count = (size_t)m * (size_t)k;
    const size_t b_count = (size_t)k * (size_t)n;
    const size_t c_count = (size_t)m * (size_t)ldc;
    double *a = malloc(a_count * sizeof(*a));
    double *b = malloc(b_count * sizeof(*b));
    double *full = malloc(c_count * sizeof(*full));
    double *split = malloc(c_count * sizeof(*split));
    double *initial = malloc(c_count * sizeof(*initial));
    const char *existing = getenv("OZAKI_METAL_PANEL_TILED");
    char *saved = existing ? strdup(existing) : NULL;
    CHECK(a && b && full && split && initial && (!existing || saved), "allocate profile test buffers");
    if (!a || !b || !full || !split || !initial || (existing && !saved)) {
        goto done;
    }
    for (size_t i = 0; i < a_count; ++i) a[i] = ldexp((double)((int)(i % 19u) - 9), -7);
    for (size_t i = 0; i < b_count; ++i) b[i] = ldexp((double)((int)(i % 11u) - 5), -4);
    for (size_t i = 0; i < c_count; ++i) initial[i] = ldexp((double)((int)(i % 7u) - 3), -2);
    const size_t c_bytes = c_count * sizeof(*initial);
    memcpy(full, initial, c_bytes);
    memcpy(split, initial, c_bytes);

    ozaki_metal_gemm_options_t opts;
    ozaki_metal_gemm_options_init(&opts);
    opts.backend = OZAKI_BACKEND_METAL;
    opts.s = 16;
    ozaki_metal_gemm_info_t full_info = {0}, split_info = {0};
    CHECK(setenv("OZAKI_METAL_PANEL_TILED", "0", 1) == 0, "set explicit panel override");
    const int full_rc = ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        m, n, k, -0.75, a, k, b, n, 0.125, full, ldc, &opts, &full_info);
    CHECK(full_rc == 0 && full_info.profile.panel_count == 1,
          "explicit off uses full matrix: rc=%d, panels=%d", full_rc, full_info.profile.panel_count);
    CHECK(unsetenv("OZAKI_METAL_PANEL_TILED") == 0, "restore automatic panel policy for test");
    const int split_rc = ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        m, n, k, -0.75, a, k, b, n, 0.125, split, ldc, &opts, &split_info);
    CHECK(split_rc == 0 && split_info.profile.panel_count == 2 && split_info.profile.panel_rows == 2048,
          "balanced uses two 2048-row panels: rc=%d, panels=%d", split_rc, split_info.profile.panel_count);
    CHECK(full_rc == 0 && split_rc == 0 && memcmp(full, split, c_bytes) == 0,
          "balanced is bitwise identical to full matrix with alpha/beta and padding");

    a[a_count - 1] = NAN; /* A late panel must be validated before any earlier output is written. */
    memcpy(split, initial, c_bytes);
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        m, n, k, -0.75, a, k, b, n, 0.125, split, ldc, &opts, NULL) == -1 &&
        memcmp(split, initial, c_bytes) == 0, "late-panel nonfinite leaves full output untouched");
    if (saved) setenv("OZAKI_METAL_PANEL_TILED", saved, 1);
    else unsetenv("OZAKI_METAL_PANEL_TILED");

done:
    free(saved);
    free(initial);
    free(split);
    free(full);
    free(b);
    free(a);
    ozaki_metal_destroy(ctx);
}

static void test_group16_large_3d_blocked_dgemm(ozaki_metal_ctx_t *ctx) {
    printf("[Group 16] 3D modular outer-blocked DGEMM (8 layouts, odd dims, alpha/beta, ACCU/DF32, late-tile NaN)...\n");
    const char *existing = getenv("OZAKI_METAL_LARGE_BLOCK_DIM");
    char *saved = existing ? strdup(existing) : NULL;
    CHECK(!existing || saved != NULL, "save OZAKI_METAL_LARGE_BLOCK_DIM");

    /* 1. Odd non-multiple-of-64 shape (300 x 250 x 270) with block=128 -> 3 x 2 x 3 = 18 tiles.
     *    Test ALL 8 Row/ColMajor x NN/NT/TN/TT layouts with unaligned (+1) pointers & odd ld. */
    const int M = 300, N = 250, K = 270;
    const ozaki_order_t orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
    const ozaki_transpose_t trans[2] = {OZAKI_NO_TRANS, OZAKI_TRANS};
    const double ab_cases[][2] = {
        {1.0, 0.0},
        {-1.0, 1.0},
        {0.1, -2.5},
        {0.5, -1.0},
    };

    for (int oi = 0; oi < 2; ++oi) {
        for (int tai = 0; tai < 2; ++tai) {
            for (int tbi = 0; tbi < 2; ++tbi) {
                const ozaki_order_t ord = orders[oi];
                const ozaki_transpose_t ta = trans[tai];
                const ozaki_transpose_t tb = trans[tbi];
                const int a_rows = (ta == OZAKI_NO_TRANS) ? M : K;
                const int a_cols = (ta == OZAKI_NO_TRANS) ? K : M;
                const int b_rows = (tb == OZAKI_NO_TRANS) ? K : N;
                const int b_cols = (tb == OZAKI_NO_TRANS) ? N : K;
                const int a_outer = (ord == OZAKI_ROW_MAJOR) ? a_rows : a_cols;
                const int a_inner = (ord == OZAKI_ROW_MAJOR) ? a_cols : a_rows;
                const int b_outer = (ord == OZAKI_ROW_MAJOR) ? b_rows : b_cols;
                const int b_inner = (ord == OZAKI_ROW_MAJOR) ? b_cols : b_rows;
                const int c_outer = (ord == OZAKI_ROW_MAJOR) ? M : N;
                const int c_inner = (ord == OZAKI_ROW_MAJOR) ? N : M;
                const int lda = a_inner + 7;
                const int ldb = b_inner + 5;
                const int ldc = c_inner + 9;
                const size_t a_cnt = (size_t)a_outer * (size_t)lda + 3;
                const size_t b_cnt = (size_t)b_outer * (size_t)ldb + 3;
                const size_t c_cnt = (size_t)c_outer * (size_t)ldc + 3;
                double *a_raw = (double *)malloc(a_cnt * sizeof(double));
                double *b_raw = (double *)malloc(b_cnt * sizeof(double));
                double *c_ref_raw = (double *)malloc(c_cnt * sizeof(double));
                double *c_blk_raw = (double *)malloc(c_cnt * sizeof(double));
                CHECK(a_raw && b_raw && c_ref_raw && c_blk_raw, "alloc layout test buffers");
                if (!a_raw || !b_raw || !c_ref_raw || !c_blk_raw) {
                    free(a_raw); free(b_raw); free(c_ref_raw); free(c_blk_raw);
                    goto restore_env;
                }
                for (size_t i = 0; i < a_cnt; ++i) a_raw[i] = ldexp((double)((int)((i * 13u + 5u) % 31u) - 15), -6);
                for (size_t i = 0; i < b_cnt; ++i) b_raw[i] = ldexp((double)((int)((i * 17u + 3u) % 29u) - 14), -6);
                for (size_t i = 0; i < c_cnt; ++i) c_ref_raw[i] = ldexp((double)((int)((i * 7u + 1u) % 23u) - 11), -3);
                memcpy(c_blk_raw, c_ref_raw, c_cnt * sizeof(double));

                /* Offset by +1 double to force unaligned (non-NoCopy) sub-tile staging. */
                const double *A = a_raw + 1;
                const double *B = b_raw + 1;
                double *C_ref = c_ref_raw + 1;
                double *C_blk = c_blk_raw + 1;
                const double alpha = ab_cases[(oi * 4 + tai * 2 + tbi) % 4][0];
                const double beta  = ab_cases[(oi * 4 + tai * 2 + tbi) % 4][1];

                ozaki_metal_gemm_options_t opt;
                ozaki_metal_gemm_options_init(&opt);
                opt.backend = OZAKI_BACKEND_METAL;
                opt.s = 16;

                unsetenv("OZAKI_METAL_LARGE_BLOCK_DIM");
                ozaki_metal_gemm_info_t iref = {0}, iblk = {0};
                const int rc_ref = ozaki_metal_dgemm_blas(
                    ctx, ord, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C_ref, ldc, &opt, &iref);
                setenv("OZAKI_METAL_LARGE_BLOCK_DIM", "128", 1);
                const int rc_blk = ozaki_metal_dgemm_blas(
                    ctx, ord, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C_blk, ldc, &opt, &iblk);
                CHECK(rc_ref == 0 && rc_blk == 0,
                      "3D blocked layout (%d,%d,%d) rc=(%d,%d)", oi, tai, tbi, rc_ref, rc_blk);
                CHECK(iblk.profile.panel_count == 6,
                      "3D blocked layout (%d,%d,%d) expected 6 output tiles, got %d",
                      oi, tai, tbi, iblk.profile.panel_count);
                CHECK(memcmp(c_ref_raw, c_blk_raw, c_cnt * sizeof(double)) == 0,
                      "3D blocked layout (%d,%d,%d) 0 bit diffs & canary intact", oi, tai, tbi);

                free(a_raw); free(b_raw); free(c_ref_raw); free(c_blk_raw);
            }
        }
    }

    /* 2. Page-aligned NoCopy aligned multi-K (256 x 256 x 384, block=128) + FAST/ACCU + LIMB16/DF32 + CPU encode. */
    {
        const int AM = 256, AN = 256, AK = 384;
        void *pa = NULL, *pb = NULL, *pc0 = NULL, *pc_ref = NULL, *pc_blk = NULL;
        const size_t a_bytes = ((size_t)AM * (size_t)AK * sizeof(double) + 16383u) & ~(size_t)16383u;
        const size_t b_bytes = ((size_t)AK * (size_t)AN * sizeof(double) + 16383u) & ~(size_t)16383u;
        const size_t c_bytes = ((size_t)AM * (size_t)AN * sizeof(double) + 16383u) & ~(size_t)16383u;
        CHECK(posix_memalign(&pa, 16384, a_bytes) == 0 &&
              posix_memalign(&pb, 16384, b_bytes) == 0 &&
              posix_memalign(&pc0, 16384, c_bytes) == 0 &&
              posix_memalign(&pc_ref, 16384, c_bytes) == 0 &&
              posix_memalign(&pc_blk, 16384, c_bytes) == 0, "posix_memalign aligned 3D buffers");
        if (pa && pb && pc0 && pc_ref && pc_blk) {
            double *A = (double *)pa, *B = (double *)pb, *C0 = (double *)pc0;
            double *C_ref = (double *)pc_ref, *C_blk = (double *)pc_blk;
            for (size_t i = 0; i < (size_t)AM * (size_t)AK; ++i) A[i] = ldexp((double)((int)(i % 37u) - 18), -7);
            for (size_t i = 0; i < (size_t)AK * (size_t)AN; ++i) B[i] = ldexp((double)((int)(i % 41u) - 20), -7);
            for (size_t i = 0; i < (size_t)AM * (size_t)AN; ++i) C0[i] = ldexp((double)((int)(i % 19u) - 9), -4);

            struct ModeCase {
                const char *name;
                int scale_mode;
                int crt_mode;
                int encode_backend;
                double alpha;
                double beta;
            } cases[] = {
                {"NoCopy FAST LIMB16 a=1 b=0",    OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,       OZAKI_METAL_GPU, 1.0,  0.0},
                {"NoCopy FAST LIMB16 a=-1 b=1",   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,       OZAKI_METAL_GPU, -1.0, 1.0},
                {"NoCopy ACCU LIMB16 a=0.1 b=-2", OZAKI_SCALE_ACCU, OZAKI_CRT_LIMB16,       OZAKI_METAL_GPU, 0.1, -2.0},
                {"NoCopy FAST DF32 a=0.25 b=0.5", OZAKI_SCALE_FAST, OZAKI_CRT_DF32,         OZAKI_METAL_GPU, 0.25, 0.5},
                {"NoCopy FAST CPU_ENC a=1 b=0",   OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16,       OZAKI_METAL_CPU, 1.0,  0.0},
            };
            for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
                memcpy(C_ref, C0, (size_t)AM * (size_t)AN * sizeof(double));
                memcpy(C_blk, C0, (size_t)AM * (size_t)AN * sizeof(double));
                ozaki_metal_gemm_options_t opt;
                ozaki_metal_gemm_options_init(&opt);
                opt.backend = OZAKI_BACKEND_METAL;
                opt.s = 16;
                opt.scale_mode = cases[ci].scale_mode;
                opt.crt_mode = cases[ci].crt_mode;
                opt.encode_backend = cases[ci].encode_backend;

                unsetenv("OZAKI_METAL_LARGE_BLOCK_DIM");
                ozaki_metal_gemm_info_t iref = {0}, iblk = {0};
                const int r1 = ozaki_metal_dgemm_blas(
                    ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                    AM, AN, AK, cases[ci].alpha, A, AK, B, AN, cases[ci].beta, C_ref, AN, &opt, &iref);
                setenv("OZAKI_METAL_LARGE_BLOCK_DIM", "128", 1);
                const int r2 = ozaki_metal_dgemm_blas(
                    ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                    AM, AN, AK, cases[ci].alpha, A, AK, B, AN, cases[ci].beta, C_blk, AN, &opt, &iblk);
                CHECK(r1 == 0 && r2 == 0, "%s rc=(%d,%d)", cases[ci].name, r1, r2);
                CHECK(iblk.packed_a == 0 && iblk.packed_b == 0 && iblk.packed_c == 0,
                      "%s zero-copy NoCopy (packed=%d%d%d)", cases[ci].name,
                      iblk.packed_a, iblk.packed_b, iblk.packed_c);
                CHECK(memcmp(C_ref, C_blk, (size_t)AM * (size_t)AN * sizeof(double)) == 0,
                      "%s 0 bit diffs", cases[ci].name);
            }

            /* 3. Strict Pre-Write Non-Finite Contract in late tile of A, B, and C0. */
            setenv("OZAKI_METAL_LARGE_BLOCK_DIM", "128", 1);
            ozaki_metal_gemm_options_t nf_opt;
            ozaki_metal_gemm_options_init(&nf_opt);
            nf_opt.backend = OZAKI_BACKEND_METAL;
            nf_opt.s = 16;

            /* 3a: NaN in last tile of A */
            const double orig_a = A[(size_t)(AM - 1) * (size_t)AK + (size_t)(AK - 1)];
            A[(size_t)(AM - 1) * (size_t)AK + (size_t)(AK - 1)] = NAN;
            memcpy(C_blk, C0, (size_t)AM * (size_t)AN * sizeof(double));
            CHECK(ozaki_metal_dgemm_blas(
                      ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                      AM, AN, AK, 1.0, A, AK, B, AN, 0.5, C_blk, AN, &nf_opt, NULL) == -1 &&
                  memcmp(C_blk, C0, (size_t)AM * (size_t)AN * sizeof(double)) == 0,
                  "3D blocked late-tile A NaN leaves C untouched");
            A[(size_t)(AM - 1) * (size_t)AK + (size_t)(AK - 1)] = orig_a;

            /* 3b: +Inf in last tile of B */
            const double orig_b = B[(size_t)(AK - 1) * (size_t)AN + (size_t)(AN - 1)];
            B[(size_t)(AK - 1) * (size_t)AN + (size_t)(AN - 1)] = INFINITY;
            memcpy(C_blk, C0, (size_t)AM * (size_t)AN * sizeof(double));
            CHECK(ozaki_metal_dgemm_blas(
                      ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                      AM, AN, AK, 1.0, A, AK, B, AN, 0.5, C_blk, AN, &nf_opt, NULL) == -1 &&
                  memcmp(C_blk, C0, (size_t)AM * (size_t)AN * sizeof(double)) == 0,
                  "3D blocked late-tile B Inf leaves C untouched");
            B[(size_t)(AK - 1) * (size_t)AN + (size_t)(AN - 1)] = orig_b;

            /* 3c: NaN in last tile of C0 with beta != 0 leaves C untouched; beta == 0 overwrites cleanly */
            memcpy(C_blk, C0, (size_t)AM * (size_t)AN * sizeof(double));
            C_blk[(size_t)(AM - 1) * (size_t)AN + (size_t)(AN - 1)] = NAN;
            double *C_snap = (double *)malloc((size_t)AM * (size_t)AN * sizeof(double));
            CHECK(C_snap != NULL, "alloc C_snap");
            if (C_snap) {
                memcpy(C_snap, C_blk, (size_t)AM * (size_t)AN * sizeof(double));
                CHECK(ozaki_metal_dgemm_blas(
                          ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                          AM, AN, AK, 1.0, A, AK, B, AN, 0.5, C_blk, AN, &nf_opt, NULL) == -1 &&
                      memcmp(C_blk, C_snap, (size_t)AM * (size_t)AN * sizeof(double)) == 0,
                      "3D blocked late-tile C0 NaN (beta!=0) leaves C untouched");
                CHECK(ozaki_metal_dgemm_blas(
                          ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                          AM, AN, AK, 1.0, A, AK, B, AN, 0.0, C_blk, AN, &nf_opt, NULL) == 0 &&
                      isfinite(C_blk[(size_t)(AM - 1) * (size_t)AN + (size_t)(AN - 1)]),
                      "3D blocked late-tile C0 NaN (beta==0) never reads C0 and succeeds");
                free(C_snap);
            }
        }
        free(pa); free(pb); free(pc0); free(pc_ref); free(pc_blk);
    }

    /* 4. Rectangular single-K (Tk == 1) B-reuse (M=300, N=100, K=96) and A-reuse (M=100, N=300, K=96). */
    {
        const int rshapes[2][3] = {{300, 100, 96}, {100, 300, 96}};
        for (int si = 0; si < 2; ++si) {
            const int rm = rshapes[si][0], rn = rshapes[si][1], rk = rshapes[si][2];
            double *A = (double *)malloc((size_t)rm * (size_t)rk * sizeof(double));
            double *B = (double *)malloc((size_t)rk * (size_t)rn * sizeof(double));
            double *C_ref = (double *)calloc((size_t)rm * (size_t)rn, sizeof(double));
            double *C_blk = (double *)calloc((size_t)rm * (size_t)rn, sizeof(double));
            CHECK(A && B && C_ref && C_blk, "alloc rect 3D buffers");
            if (A && B && C_ref && C_blk) {
                for (size_t i = 0; i < (size_t)rm * (size_t)rk; ++i) A[i] = ldexp((double)((int)(i % 29u) - 14), -6);
                for (size_t i = 0; i < (size_t)rk * (size_t)rn; ++i) B[i] = ldexp((double)((int)(i % 31u) - 15), -6);
                ozaki_metal_gemm_options_t opt;
                ozaki_metal_gemm_options_init(&opt);
                opt.backend = OZAKI_BACKEND_METAL;
                opt.s = 16;
                unsetenv("OZAKI_METAL_LARGE_BLOCK_DIM");
                const int r1 = ozaki_metal_dgemm_blas(
                    ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                    rm, rn, rk, 1.0, A, rk, B, rn, 0.0, C_ref, rn, &opt, NULL);
                setenv("OZAKI_METAL_LARGE_BLOCK_DIM", "128", 1);
                ozaki_metal_gemm_info_t iblk = {0};
                const int r2 = ozaki_metal_dgemm_blas(
                    ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                    rm, rn, rk, 1.0, A, rk, B, rn, 0.0, C_blk, rn, &opt, &iblk);
                CHECK(r1 == 0 && r2 == 0 && iblk.profile.panel_count == 3,
                      "rect Tk=1 shape %dx%dx%d rc=(%d,%d) panels=%d",
                      rm, rn, rk, r1, r2, iblk.profile.panel_count);
                CHECK(memcmp(C_ref, C_blk, (size_t)rm * (size_t)rn * sizeof(double)) == 0,
                      "rect Tk=1 shape %dx%dx%d 0 bit diffs", rm, rn, rk);
            }
            free(A); free(B); free(C_ref); free(C_blk);
        }
    }

    /* 5. Exact safe-K k_block_count & accumulated b_read_bytes_estimate (128x64x2311, block=1152). */
    {
        const int KM = 128, KN = 64, KK = 2311;
        double *A = (double *)malloc((size_t)KM * (size_t)KK * sizeof(double));
        double *B = (double *)malloc((size_t)KK * (size_t)KN * sizeof(double));
        double *C_ref = (double *)calloc((size_t)KM * (size_t)KN, sizeof(double));
        double *C_blk = (double *)calloc((size_t)KM * (size_t)KN, sizeof(double));
        CHECK(A && B && C_ref && C_blk, "alloc 128x64x2311 safe-K buffers");
        if (A && B && C_ref && C_blk) {
            for (size_t i = 0; i < (size_t)KM * (size_t)KK; ++i) A[i] = ldexp((double)((int)(i % 17u) - 8), -7);
            for (size_t i = 0; i < (size_t)KK * (size_t)KN; ++i) B[i] = ldexp((double)((int)(i % 19u) - 9), -7);
            ozaki_metal_gemm_options_t opt;
            ozaki_metal_gemm_options_init(&opt);
            opt.backend = OZAKI_BACKEND_METAL;
            opt.s = 16;

            unsetenv("OZAKI_METAL_LARGE_BLOCK_DIM");
            const int r1 = ozaki_metal_dgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                KM, KN, KK, 1.0, A, KK, B, KN, 0.0, C_ref, KN, &opt, NULL);
            setenv("OZAKI_METAL_LARGE_BLOCK_DIM", "1152", 1);
            ozaki_metal_gemm_info_t iblk = {0};
            const int r2 = ozaki_metal_dgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                KM, KN, KK, 1.0, A, KK, B, KN, 0.0, C_blk, KN, &opt, &iblk);
            const int kb = ozaki_metal_max_safe_k_block(ctx);
            const int exp_k_blocks = 2 * (1 + (1152 - 1) / kb) + (1 + (32 - 1) / kb);
            const int sm = iblk.profile.tile_m;
            const int sn = iblk.profile.tile_n;
            const uint64_t m_tgs = (uint64_t)(((KM + sm - 1) / sm) * sm / sm);
            const uint64_t n_pad = (uint64_t)(((KN + sn - 1) / sn) * sn);
            const uint64_t exp_b_read = 16ULL * m_tgs * n_pad * (uint64_t)(1152 + 1152 + 32);
            CHECK(r1 == 0 && r2 == 0, "128x64x2311 block=1152 rc=(%d,%d)", r1, r2);
            CHECK(iblk.profile.k_block_count == exp_k_blocks,
                  "128x64x2311 exact k_block_count=%d expected=%d (kb=%d)",
                  iblk.profile.k_block_count, exp_k_blocks, kb);
            if (kb == 1024) {
                CHECK(iblk.profile.k_block_count == 5,
                      "M2 safe-K=1024 128x64x2311 must report 2+2+1=5, got %d",
                      iblk.profile.k_block_count);
            }
            CHECK(iblk.profile.b_read_bytes_estimate == exp_b_read,
                  "128x64x2311 b_read_bytes_estimate=%llu expected=%llu",
                  (unsigned long long)iblk.profile.b_read_bytes_estimate,
                  (unsigned long long)exp_b_read);
            if (sm == 32 && sn == 32) {
                CHECK(iblk.profile.b_read_bytes_estimate == 9568256ULL,
                      "M2 32x32 128x64x2311 b_read_bytes_estimate must be 9568256, got %llu",
                      (unsigned long long)iblk.profile.b_read_bytes_estimate);
            }
            CHECK(memcmp(C_ref, C_blk, (size_t)KM * (size_t)KN * sizeof(double)) == 0,
                  "128x64x2311 block=1152 0 bit diffs");
        }
        free(A); free(B); free(C_ref); free(C_blk);
    }

    /* 6. ACCU workspace_bytes accounting (CPU-scaled unaligned + GPU-scaled NoCopy). */
    {
        const int AM = 256, AN = 256, AK = 384;
        const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
        const size_t a_bytes = ((size_t)AM * (size_t)AK * sizeof(double) + ps - 1u) & ~(ps - 1u);
        const size_t b_bytes = ((size_t)AK * (size_t)AN * sizeof(double) + ps - 1u) & ~(ps - 1u);
        const size_t c_bytes = ((size_t)AM * (size_t)AN * sizeof(double) + ps - 1u) & ~(ps - 1u);
        void *pa = NULL, *pb = NULL, *pc = NULL;
        CHECK(posix_memalign(&pa, ps, a_bytes + ps) == 0 &&
              posix_memalign(&pb, ps, b_bytes + ps) == 0 &&
              posix_memalign(&pc, ps, c_bytes + ps) == 0, "alloc ACCU workspace buffers");
        if (pa && pb && pc) {
            memset(pa, 0, a_bytes + ps);
            memset(pb, 0, b_bytes + ps);
            memset(pc, 0, c_bytes + ps);
            double *A = (double *)pa, *B = (double *)pb, *C = (double *)pc;
            for (size_t i = 0; i < (size_t)AM * (size_t)AK + 1u; ++i) A[i] = ldexp((double)((int)(i % 23u) - 11), -6);
            for (size_t i = 0; i < (size_t)AK * (size_t)AN + 1u; ++i) B[i] = ldexp((double)((int)(i % 29u) - 14), -6);
            for (size_t i = 0; i < (size_t)AM * (size_t)AN + 1u; ++i) C[i] = ldexp((double)((int)(i % 13u) - 6), -4);

            setenv("OZAKI_METAL_LARGE_BLOCK_DIM", "128", 1);
            ozaki_metal_gemm_options_t opt_f, opt_a;
            ozaki_metal_gemm_options_init(&opt_f);
            opt_f.backend = OZAKI_BACKEND_METAL;
            opt_f.s = 16;
            opt_f.scale_mode = OZAKI_SCALE_FAST;
            opt_a = opt_f;
            opt_a.scale_mode = OZAKI_SCALE_ACCU;

            /* 6a: Unaligned (+1) host-scaled ACCU vs FAST -> exact CPU ACCU scratch delta. */
            ozaki_metal_gemm_info_t info_uf = {0}, info_ua = {0};
            const int r_uf = ozaki_metal_dgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                AM, AN, AK, 1.0, A + 1, AK, B + 1, AN, 0.5, C + 1, AN, &opt_f, &info_uf);
            const int r_ua = ozaki_metal_dgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                AM, AN, AK, 1.0, A + 1, AK, B + 1, AN, 0.5, C + 1, AN, &opt_a, &info_ua);
            const uint64_t exp_cpu_accu =
                (uint64_t)(AM + AN) * ((uint64_t)AK + sizeof(int32_t)) +
                (uint64_t)AM * (uint64_t)AN * sizeof(uint64_t);
            CHECK(r_uf == 0 && r_ua == 0 &&
                  info_ua.profile.actual_scale_backend == OZAKI_METAL_CPU &&
                  info_ua.profile.workspace_bytes == info_uf.profile.workspace_bytes + exp_cpu_accu,
                  "3D blocked CPU ACCU workspace_bytes=%llu expected=%llu (fast=%llu + accu=%llu)",
                  (unsigned long long)info_ua.profile.workspace_bytes,
                  (unsigned long long)(info_uf.profile.workspace_bytes + exp_cpu_accu),
                  (unsigned long long)info_uf.profile.workspace_bytes,
                  (unsigned long long)exp_cpu_accu);

            /* 6b: Page-aligned NoCopy GPU-scaled ACCU -> uses private int32 fast path when
             * AK <= min(max_safe_k_block, 65536), avoiding uint64 bound (AM*AN*8 bytes). */
            ozaki_metal_gemm_info_t info_gf = {0}, info_ga = {0};
            const int r_gf = ozaki_metal_dgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                AM, AN, AK, 1.0, A, AK, B, AN, 0.5, C, AN, &opt_f, &info_gf);
            const int r_ga = ozaki_metal_dgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                AM, AN, AK, 1.0, A, AK, B, AN, 0.5, C, AN, &opt_a, &info_ga);
            const uint64_t exp_gpu_accu_min =
                (uint64_t)AM * sizeof(int32_t) + (uint64_t)AN * sizeof(int32_t) +
                (uint64_t)AM * (uint64_t)AK + (uint64_t)AN * (uint64_t)AK +
                (uint64_t)AM * (uint64_t)AN * sizeof(int32_t);
            const uint64_t u64_bound_bytes = (uint64_t)AM * (uint64_t)AN * sizeof(uint64_t);
            CHECK(r_gf == 0 && r_ga == 0 &&
                  info_ga.profile.actual_scale_backend == OZAKI_METAL_GPU &&
                  info_ga.profile.workspace_bytes >= exp_gpu_accu_min &&
                  info_ga.profile.workspace_bytes > info_gf.profile.workspace_bytes +
                      (uint64_t)AM * (uint64_t)AN * sizeof(int32_t) &&
                  info_ga.profile.workspace_bytes < info_gf.profile.workspace_bytes +
                      exp_gpu_accu_min + u64_bound_bytes,
                  "3D blocked GPU ACCU workspace_bytes=%llu fast=%llu min_accu=%llu",
                  (unsigned long long)info_ga.profile.workspace_bytes,
                  (unsigned long long)info_gf.profile.workspace_bytes,
                  (unsigned long long)exp_gpu_accu_min);
        }
        free(pa); free(pb); free(pc);
    }

    /* 7. Bounded FUSED timeline recording (>64 events: 257^3, block=64, beta=0.5, cap=16). */
    {
        const int FM = 257, FN = 257, FK = 257;
        double *A = (double *)malloc((size_t)FM * (size_t)FK * sizeof(double));
        double *B = (double *)malloc((size_t)FK * (size_t)FN * sizeof(double));
        double *C_ref = (double *)malloc((size_t)FM * (size_t)FN * sizeof(double));
        double *C_blk = (double *)malloc((size_t)FM * (size_t)FN * sizeof(double));
        CHECK(A && B && C_ref && C_blk, "alloc 257^3 FUSED timeline buffers");
        if (A && B && C_ref && C_blk) {
            for (size_t i = 0; i < (size_t)FM * (size_t)FK; ++i) A[i] = 2.0;
            for (size_t i = 0; i < (size_t)FK * (size_t)FN; ++i) B[i] = 1.0;
            for (size_t i = 0; i < (size_t)FM * (size_t)FN; ++i) {
                C_ref[i] = 3.0;
                C_blk[i] = 3.0;
            }
            ozaki_metal_gemm_options_t opt;
            ozaki_metal_gemm_options_init(&opt);
            opt.backend = OZAKI_BACKEND_METAL;
            opt.s = 14;
            opt.collect_timeline = OZAKI_METAL_TIMELINE_FUSED;

            unsetenv("OZAKI_METAL_LARGE_BLOCK_DIM");
            const int r_ref = ozaki_metal_dgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                FM, FN, FK, 1.0, A, FK, B, FN, 0.5, C_ref, FN, &opt, NULL);

            setenv("OZAKI_METAL_LARGE_BLOCK_DIM", "64", 1);
            ozaki_metal_stage_event_t ev[17];
            memset(ev, 0, sizeof(ev));
            ev[16].stage = 0x5A5A5A5A;
            ozaki_metal_gemm_info_t info = {0};
            info.profile.events = ev;
            info.profile.event_capacity = 16;
            const int r_blk = ozaki_metal_dgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                FM, FN, FK, 1.0, A, FK, B, FN, 0.5, C_blk, FN, &opt, &info);
            CHECK(r_ref == 0 && r_blk == 0, "257^3 FUSED rc=(%d,%d)", r_ref, r_blk);
            CHECK(info.profile.event_capacity == 16 && info.profile.event_count == 128 &&
                  ev[16].stage == 0x5A5A5A5A,
                  "257^3 FUSED bounded capture cap=%zu count=%zu canary=0x%x",
                  info.profile.event_capacity, info.profile.event_count, ev[16].stage);
            CHECK(memcmp(C_ref, C_blk, (size_t)FM * (size_t)FN * sizeof(double)) == 0 &&
                  C_blk[0] == 515.5,
                  "257^3 FUSED C exact (C[0]=%.1f)", C_blk[0]);
        }
        free(A); free(B); free(C_ref); free(C_blk);
    }

#ifdef OZAKI_ENABLE_TEST_HOOKS
    /* 8. Mid-execution CB failure (-3) partial-update semantics & clean 2-slot RAII drain
     *    for both real DGEMM and complex 2M ZGEMM (128x128x64, block=64, beta=1, NoCopy). */
    {
        const int FM = 128, FN = 128, FK = 64;
        const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
        const size_t r_ab = ((size_t)FM * (size_t)FK * sizeof(double) + ps - 1u) & ~(ps - 1u);
        const size_t r_cb = ((size_t)FM * (size_t)FN * sizeof(double) + ps - 1u) & ~(ps - 1u);
        void *pa = NULL, *pb = NULL, *pc0 = NULL, *pc = NULL, *pc_ok = NULL;
        CHECK(posix_memalign(&pa, ps, r_ab) == 0 &&
              posix_memalign(&pb, ps, r_ab) == 0 &&
              posix_memalign(&pc0, ps, r_cb) == 0 &&
              posix_memalign(&pc, ps, r_cb) == 0 &&
              posix_memalign(&pc_ok, ps, r_cb) == 0, "alloc -3 real fault buffers");
        if (pa && pb && pc0 && pc && pc_ok) {
            double *A = (double *)pa, *B = (double *)pb;
            double *C0 = (double *)pc0, *C = (double *)pc, *C_ok = (double *)pc_ok;
            for (size_t i = 0; i < (size_t)FM * (size_t)FK; ++i) A[i] = 1.0;
            for (size_t i = 0; i < (size_t)FK * (size_t)FN; ++i) B[i] = 1.0;
            for (size_t i = 0; i < (size_t)FM * (size_t)FN; ++i) C0[i] = 7.0;

            setenv("OZAKI_METAL_LARGE_BLOCK_DIM", "64", 1);
            ozaki_metal_gemm_options_t opt;
            ozaki_metal_gemm_options_init(&opt);
            opt.backend = OZAKI_BACKEND_METAL;
            opt.s = 14;
            opt.scale_backend = OZAKI_METAL_CPU;

            /* 8a: Real failure on 1st CB -> -3, C untouched. */
            memcpy(C, C0, (size_t)FM * (size_t)FN * sizeof(double));
            ozaki_metal_set_fail_blocked_cb_after_for_test(1);
            const int rc1 = ozaki_metal_dgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                FM, FN, FK, 1.0, A, FK, B, FN, 1.0, C, FN, &opt, NULL);
            ozaki_metal_set_fail_blocked_cb_after_for_test(0);
            CHECK(rc1 == -3 && memcmp(C, C0, (size_t)FM * (size_t)FN * sizeof(double)) == 0,
                  "real 3D CB#1 fail returns -3 leaving C untouched (rc=%d)", rc1);

            /* 8b: Real failure on 3rd CB -> -3, drains 2 in-flight CBs safely, 8192/16384 updated. */
            memcpy(C, C0, (size_t)FM * (size_t)FN * sizeof(double));
            ozaki_metal_set_fail_blocked_cb_after_for_test(3);
            const int rc3 = ozaki_metal_dgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                FM, FN, FK, 1.0, A, FK, B, FN, 1.0, C, FN, &opt, NULL);
            ozaki_metal_set_fail_blocked_cb_after_for_test(0);
            int changed_r = 0;
            for (size_t i = 0; i < (size_t)FM * (size_t)FN; ++i) {
                if (C[i] != C0[i]) ++changed_r;
            }
            CHECK(rc3 == -3 && changed_r == 8192,
                  "real 3D CB#3 fail returns -3 with partial update 8192/16384 (rc=%d changed=%d)",
                  rc3, changed_r);

            /* 8c: Subsequent clean call on same ctx succeeds bit-for-bit. */
            memcpy(C_ok, C0, (size_t)FM * (size_t)FN * sizeof(double));
            const int rc_rec = ozaki_metal_dgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                FM, FN, FK, 1.0, A, FK, B, FN, 1.0, C_ok, FN, &opt, NULL);
            CHECK(rc_rec == 0 && C_ok[0] == 71.0 && C_ok[(size_t)FM * (size_t)FN - 1u] == 71.0,
                  "real 3D recovery after -3 failed (rc=%d)", rc_rec);
        }
        free(pa); free(pb); free(pc0); free(pc); free(pc_ok);

        /* 8d: Complex 2M 3D failure on 3rd multiply CB -> -3, drains 2 in-flight CBs, 8192/16384 updated. */
        const char *old_zblk = getenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM");
        char *saved_zblk = old_zblk ? strdup(old_zblk) : NULL;
        const size_t z_ab = ((size_t)FM * (size_t)FK * sizeof(ozaki_complex64_t) + ps - 1u) & ~(ps - 1u);
        const size_t z_cb = ((size_t)FM * (size_t)FN * sizeof(ozaki_complex64_t) + ps - 1u) & ~(ps - 1u);
        void *za = NULL, *zb = NULL, *zc0 = NULL, *zc = NULL, *zc_ok = NULL;
        CHECK(posix_memalign(&za, ps, z_ab) == 0 &&
              posix_memalign(&zb, ps, z_ab) == 0 &&
              posix_memalign(&zc0, ps, z_cb) == 0 &&
              posix_memalign(&zc, ps, z_cb) == 0 &&
              posix_memalign(&zc_ok, ps, z_cb) == 0, "alloc -3 complex fault buffers");
        if (za && zb && zc0 && zc && zc_ok) {
            ozaki_complex64_t *ZA = (ozaki_complex64_t *)za;
            ozaki_complex64_t *ZB = (ozaki_complex64_t *)zb;
            ozaki_complex64_t *ZC0 = (ozaki_complex64_t *)zc0;
            ozaki_complex64_t *ZC = (ozaki_complex64_t *)zc;
            ozaki_complex64_t *ZC_ok = (ozaki_complex64_t *)zc_ok;
            for (size_t i = 0; i < (size_t)FM * (size_t)FK; ++i) ZA[i] = (ozaki_complex64_t){1.0, 0.0};
            for (size_t i = 0; i < (size_t)FK * (size_t)FN; ++i) ZB[i] = (ozaki_complex64_t){1.0, 0.0};
            for (size_t i = 0; i < (size_t)FM * (size_t)FN; ++i) ZC0[i] = (ozaki_complex64_t){7.0, 1.0};
            memcpy(ZC, ZC0, (size_t)FM * (size_t)FN * sizeof(ozaki_complex64_t));

            setenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", "64", 1);
            ozaki_metal_zgemm_options_t zopt;
            ozaki_zgemm_options_init(&zopt);
            zopt.backend = OZAKI_BACKEND_METAL;
            zopt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
            zopt.s = 18;
            const ozaki_complex64_t z1 = {1.0, 0.0};

            ozaki_metal_zgemm_set_fail_blocked_cb_after_for_test(3);
            const int zrc3 = ozaki_metal_zgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                FM, FN, FK, z1, ZA, FK, ZB, FN, z1, ZC, FN, &zopt, NULL);
            ozaki_metal_zgemm_set_fail_blocked_cb_after_for_test(0);
            int changed_z = 0;
            for (size_t i = 0; i < (size_t)FM * (size_t)FN; ++i) {
                if (ZC[i].re != ZC0[i].re || ZC[i].im != ZC0[i].im) ++changed_z;
            }
            CHECK(zrc3 == -3 && changed_z == 8192,
                  "complex 3D CB#3 fail returns -3 with partial update 8192/16384 (rc=%d changed=%d)",
                  zrc3, changed_z);

            memcpy(ZC_ok, ZC0, (size_t)FM * (size_t)FN * sizeof(ozaki_complex64_t));
            const int zrc_ok = ozaki_metal_zgemm_blas(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                FM, FN, FK, z1, ZA, FK, ZB, FN, z1, ZC_ok, FN, &zopt, NULL);
            CHECK(zrc_ok == 0 && ZC_ok[0].re == 71.0 && ZC_ok[0].im == 1.0 &&
                  ZC_ok[(size_t)FM * (size_t)FN - 1u].re == 71.0,
                  "complex 3D recovery after -3 failed (rc=%d)", zrc_ok);
        }
        if (saved_zblk) setenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM", saved_zblk, 1);
        else unsetenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM");
        free(saved_zblk);
        free(za); free(zb); free(zc0); free(zc); free(zc_ok);
    }
#endif

restore_env:
    if (saved) setenv("OZAKI_METAL_LARGE_BLOCK_DIM", saved, 1);
    else unsetenv("OZAKI_METAL_LARGE_BLOCK_DIM");
    free(saved);
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
static void test_group17_batched_late_slice_oom_contract(ozaki_metal_ctx_t *ctx) {
    printf("[Group 17] Batched late-slice staging OOM (-2) partial-update contract\n");
    const int N = 128;
    const size_t mat_elems = (size_t)N * (size_t)N;
    const size_t mat_bytes = mat_elems * sizeof(double);
    const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    CHECK(ps > 0 && mat_bytes >= ps && (mat_bytes % ps) == 0,
          "128x128 float64 matrix (%zu B) must be a multiple of host page size (%zu B)",
          mat_bytes, ps);

    const double alpha = 1.0;
    const double beta = 0.5;
    const double a0_val = 1.0, b0_val = 1.0, c0_init = 10.0;
    const double a1_val = 2.0, b1_val = 1.0, c1_init = 14.0;
    const double expected_c0 = alpha * (double)N * a0_val * b0_val + beta * c0_init; /* 133.0 */
    const double expected_c1 = alpha * (double)N * a1_val * b1_val + beta * c1_init; /* 263.0 */

    /* Slice 0 buffers are page-aligned (NoCopy succeeds without staging alloc);
     * Slice 1 buffers are shifted by +1 double (+8B) so NoCopy fails and triggers staging alloc. */
    void *pa0 = NULL, *pb0 = NULL, *pc0 = NULL;
    void *pa1_raw = NULL, *pb1_raw = NULL, *pc1_raw = NULL;
    double *c1_snap = (double *)malloc(mat_bytes);
    const size_t shifted_alloc = mat_bytes + ps;
    CHECK(c1_snap != NULL &&
          posix_memalign(&pa0, ps, mat_bytes) == 0 &&
          posix_memalign(&pb0, ps, mat_bytes) == 0 &&
          posix_memalign(&pc0, ps, mat_bytes) == 0 &&
          posix_memalign(&pa1_raw, ps, shifted_alloc) == 0 &&
          posix_memalign(&pb1_raw, ps, shifted_alloc) == 0 &&
          posix_memalign(&pc1_raw, ps, shifted_alloc) == 0,
          "allocate group 17 batch fault-injection buffers");

    if (c1_snap && pa0 && pb0 && pc0 && pa1_raw && pb1_raw && pc1_raw) {
        double *A0 = (double *)pa0;
        double *B0 = (double *)pb0;
        double *C0 = (double *)pc0;
        double *A1 = ((double *)pa1_raw) + 1;
        double *B1 = ((double *)pb1_raw) + 1;
        double *C1 = ((double *)pc1_raw) + 1;
        for (size_t i = 0; i < mat_elems; ++i) {
            A0[i] = a0_val; B0[i] = b0_val; C0[i] = c0_init;
            A1[i] = a1_val; B1[i] = b1_val; C1[i] = c1_init;
            c1_snap[i] = c1_init;
        }

        ozaki_metal_gemm_options_t opt;
        ozaki_metal_gemm_options_init(&opt);
        opt.backend = OZAKI_BACKEND_METAL;
        opt.s = 14;

        /* 17a: Single-matrix staging OOM returns -2 and leaves C bit-for-bit untouched. */
        ozaki_metal_trim_workspace(ctx);
        ozaki_metal_set_fail_stage_alloc_after_for_test(1);
        const int rc_single = ozaki_metal_dgemm_blas(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            N, N, N, alpha, A1, N, B1, N, beta, C1, N, &opt, NULL);
        ozaki_metal_set_fail_stage_alloc_after_for_test(0);
        CHECK(rc_single == -2 && memcmp(C1, c1_snap, mat_bytes) == 0,
              "single-matrix staging OOM returns -2 leaving C untouched (rc=%d)", rc_single);

        /* 17b: ozaki_metal_dgemm_batch (batch_count=2, 128^3, beta=0.5):
         * slice 0 completes via NoCopy and updates C[0] -> 133.0;
         * slice 1 hits staging OOM -> returns -2 leaving C[1] untouched at 14.0. */
        for (size_t i = 0; i < mat_elems; ++i) {
            C0[i] = c0_init;
            C1[i] = c1_init;
        }
        const double *A_arr[2] = {A0, A1};
        const double *B_arr[2] = {B0, B1};
        double *C_arr[2] = {C0, C1};
        ozaki_metal_trim_workspace(ctx);
        ozaki_metal_set_fail_stage_alloc_after_for_test(1);
        const int rc_batch = ozaki_metal_dgemm_batch(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            N, N, N, alpha, A_arr, N, B_arr, N, beta, C_arr, N, 2, &opt, NULL);
        ozaki_metal_set_fail_stage_alloc_after_for_test(0);

        size_t s0_exact = 0;
        for (size_t i = 0; i < mat_elems; ++i) {
            if (C0[i] == expected_c0) ++s0_exact;
        }
        CHECK(rc_batch == -2 && s0_exact == mat_elems &&
              memcmp(C1, c1_snap, mat_bytes) == 0,
              "dgemm_batch late slice-1 OOM returns -2 with slice 0 updated (%zu/%zu) and slice 1 untouched (rc=%d)",
              s0_exact, mat_elems, rc_batch);

        /* Clean recovery after restoring C (never retrying in-place on partially updated C with beta != 0). */
        for (size_t i = 0; i < mat_elems; ++i) {
            C0[i] = c0_init;
            C1[i] = c1_init;
        }
        const int rc_batch_ok = ozaki_metal_dgemm_batch(
            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            N, N, N, alpha, A_arr, N, B_arr, N, beta, C_arr, N, 2, &opt, NULL);
        size_t rec0 = 0, rec1 = 0;
        for (size_t i = 0; i < mat_elems; ++i) {
            if (C0[i] == expected_c0) ++rec0;
            if (C1[i] == expected_c1) ++rec1;
        }
        CHECK(rc_batch_ok == 0 && rec0 == mat_elems && rec1 == mat_elems,
              "dgemm_batch recovery on restored C succeeds (rc=%d rec0=%zu rec1=%zu)",
              rc_batch_ok, rec0, rec1);

        /* 17c: ozaki_metal_dgemm_strided_batched (batch_count=2, 128^3, beta=0.5):
         * stride = mat_elems + 1 keeps slice 0 page-aligned (NoCopy) and shifts slice 1 by +8B (staged). */
        const size_t stride = mat_elems + 1u;
        const size_t strided_bytes = ((2u * stride * sizeof(double)) + ps - 1u) & ~(ps - 1u);
        void *psa = NULL, *psb = NULL, *psc = NULL;
        CHECK(posix_memalign(&psa, ps, strided_bytes) == 0 &&
              posix_memalign(&psb, ps, strided_bytes) == 0 &&
              posix_memalign(&psc, ps, strided_bytes) == 0,
              "allocate group 17 strided batch fault-injection buffers");
        if (psa && psb && psc) {
            double *As = (double *)psa;
            double *Bs = (double *)psb;
            double *Cs = (double *)psc;
            const double gap_canary = -999.0;
            for (size_t i = 0; i < mat_elems; ++i) {
                As[i] = a0_val; Bs[i] = b0_val; Cs[i] = c0_init;
                As[stride + i] = a1_val; Bs[stride + i] = b1_val; Cs[stride + i] = c1_init;
            }
            As[mat_elems] = gap_canary;
            Bs[mat_elems] = gap_canary;
            Cs[mat_elems] = gap_canary;

            ozaki_metal_trim_workspace(ctx);
            ozaki_metal_set_fail_stage_alloc_after_for_test(1);
            const int rc_sb = ozaki_metal_dgemm_strided_batched(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                N, N, N, alpha,
                As, N, (int64_t)stride,
                Bs, N, (int64_t)stride,
                beta,
                Cs, N, (int64_t)stride,
                2, &opt, NULL);
            ozaki_metal_set_fail_stage_alloc_after_for_test(0);

            size_t sb0_exact = 0;
            for (size_t i = 0; i < mat_elems; ++i) {
                if (Cs[i] == expected_c0) ++sb0_exact;
            }
            CHECK(rc_sb == -2 && sb0_exact == mat_elems &&
                  Cs[mat_elems] == gap_canary &&
                  memcmp(Cs + stride, c1_snap, mat_bytes) == 0,
                  "strided_batched late slice-1 OOM returns -2 with slice 0 updated (%zu/%zu) and slice 1 untouched (rc=%d)",
                  sb0_exact, mat_elems, rc_sb);

            for (size_t i = 0; i < mat_elems; ++i) {
                Cs[i] = c0_init;
                Cs[stride + i] = c1_init;
            }
            Cs[mat_elems] = gap_canary;
            const int rc_sb_ok = ozaki_metal_dgemm_strided_batched(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                N, N, N, alpha,
                As, N, (int64_t)stride,
                Bs, N, (int64_t)stride,
                beta,
                Cs, N, (int64_t)stride,
                2, &opt, NULL);
            size_t srec0 = 0, srec1 = 0;
            for (size_t i = 0; i < mat_elems; ++i) {
                if (Cs[i] == expected_c0) ++srec0;
                if (Cs[stride + i] == expected_c1) ++srec1;
            }
            CHECK(rc_sb_ok == 0 && srec0 == mat_elems && srec1 == mat_elems &&
                  Cs[mat_elems] == gap_canary,
                  "strided_batched recovery on restored C succeeds (rc=%d rec0=%zu rec1=%zu)",
                  rc_sb_ok, srec0, srec1);
        }
        free(psa); free(psb); free(psc);
    }
    free(pa0); free(pb0); free(pc0);
    free(pa1_raw); free(pb1_raw); free(pc1_raw);
    free(c1_snap);
}
#endif

int main(int argc, char **argv) {
    if (!ozaki_metal_is_available()) {
        fprintf(stderr, "Metal GPU not available\n");
        return 1;
    }

    if (argc == 2 && strcmp(argv[1], "--resource-profile-only") == 0) {
        test_resource_profile_panels();
        if (!g_failures) printf("PASS: DGEMM resource-profile panels (%d checks)\n", g_checks);
        return g_failures != 0;
    }
    char err[512] = {0};
    ozaki_metal_ctx_t *ctx = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err, sizeof(err));
    if (!ctx) {
        fprintf(stderr, "ozaki_metal_create failed: %s\n", err);
        return 1;
    }

    char dev_name[128] = {0};
    ozaki_metal_device_name(ctx, dev_name, sizeof(dev_name));
    int sm = 0, sn = 0, nsg = 0;
    ozaki_metal_active_tile(ctx, &sm, &sn, &nsg);
    printf("=== Phase 4 Metal Host BLAS / Batch / AUTO / Async Suite (%s, tile=%dx%d/%dsg) ===\n",
           dev_name, sm, sn, nsg);

    test_group1_options_and_validation(ctx);
    test_group2_layouts_and_padding(ctx);
    test_group3_alpha_beta_and_rounding(ctx);
    test_group4_swizzle_panels_modes(ctx);
    test_group5_edges_overlap_nonfinite(ctx);
    test_group6_dispatch_and_env(ctx);
    test_group7_batched(ctx);
    test_group8_arena_and_async_overlap(ctx);
    test_group9_pipelined_fused_and_vec2(ctx);
    test_group10_const_vec4_std_encode_and_concurrent_ab(ctx);
    test_group11_audit_regression_v1_regressions(ctx);
    test_group12_wave1_s15_17_18_colmajor_laswp_and_hooks(ctx);
    test_group13_ir_s9_12_const_crt_parity(ctx);
    test_group14_production_gpu_batched(ctx);
    test_group15_batched_microtile_and_slc_parity(ctx);
    test_group16_large_3d_blocked_dgemm(ctx);
#ifdef OZAKI_ENABLE_TEST_HOOKS
    test_group17_batched_late_slice_oom_contract(ctx);
#endif
    test_resource_profile_panels();

    ozaki_metal_trim_workspace(ctx);
    ozaki_metal_destroy(ctx);

    if (g_failures == 0) {
        printf("PASS: test_ozaki_metal_phase4 (%d checks, 0 failures)\n", g_checks);
        return 0;
    }
    fprintf(stderr, "FAIL: test_ozaki_metal_phase4 (%d failures out of %d checks)\n",
            g_failures, g_checks);
    return 1;
}
