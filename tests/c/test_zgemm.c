#pragma STDC FP_CONTRACT OFF

#include "ozaki_zgemm.h"
#include "oracle/ozaki_oracle.h"
#include "ozaki_gemm_test.h"

#include <float.h>
#include <limits.h>
#include <math.h>

void ozaki_test_z_panel_limit(int rows);
void ozaki_test_z_skip_preencode(int skip);

typedef ozaki_complex64_t z64;
static const z64 z_one = {1, 0}, z_zero = {0, 0};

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

static double make_nan_canary(uint64_t tag) {
    return bits_f64(0x7ff8000000000001ULL | (tag & 0x0007ffffffffffffULL));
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

/* Retain the regression tolerances on |error|/(1+|reference|).
 * A nonfinite error must fail even when all other entries agree. */
static double max_scaled_error(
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
            if (!isfinite(rel)) return INFINITY;
            if (rel > max_rel) max_rel = rel;
        }
    }
    return max_rel;
}

static int z_bit_equal_active(const z64 *a, const z64 *b, int outer, int inner, int ld) {
    for (int row = 0; row < outer; ++row) {
        size_t i = (size_t)row * ld;
        if (memcmp(a + i, b + i, inner * sizeof(z64))) return 0;
    }
    return 1;
}

/* MPFR may produce -0 for (-1)*(+0). Allow that distinction only for
 * numerical comparisons with truth. GPU parity always includes the sign. */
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

typedef struct {
    gemm_layout l;
    z64 *a, *b, *initial, *c, *ref;
} z_case;

static z_case z_buffers(gemm_layout l, storage_kind storage, size_t extra) {
    size_t bytes = (elements(l.c) + extra) * sizeof(z64);
    return (z_case){
        l,
        test_buffer((elements(l.a) + extra) * sizeof(z64), storage),
        test_buffer((elements(l.b) + extra) * sizeof(z64), storage),
        test_buffer(bytes, storage), test_buffer(bytes, storage), test_buffer(bytes, storage)
    };
}

static z_case z_alloc(gemm_layout l, storage_kind storage) {
    return z_buffers(l, storage, 0);
}

static void z_free(z_case z) {
    free(z.a);
    free(z.b);
    free(z.initial);
    free(z.c);
    free(z.ref);
}

static size_t output_bytes(z_case z) {
    return elements(z.l.c) * sizeof(z64);
}

static void z_fill(z_case z, uint64_t *seed, int integer, z64 canary) {
    matrix_view a = z.l.a, b = z.l.b, c = z.l.c;
    fill_z_canary(z.a, a.outer, a.inner, a.ld, seed, integer, canary);
    fill_z_canary(z.b, b.outer, b.inner, b.ld, seed, integer, canary);
    fill_z_canary(z.initial, c.outer, c.inner, c.ld, seed, integer, canary);
}

static void fill_operands(z_case z, uint64_t *seed) {
    matrix_view a = z.l.a, b = z.l.b;
    fill_z_canary(z.a, a.outer, a.inner, a.ld, seed, 0, z_zero);
    fill_z_canary(z.b, b.outer, b.inner, b.ld, seed, 0, z_zero);
    memset(z.initial, 0, output_bytes(z));
}

static ozaki_metal_zgemm_options_t z_options(int algo, int s) {
    ozaki_metal_zgemm_options_t opt;
    ozaki_zgemm_options_init(&opt);
    opt.backend = OZAKI_BACKEND_METAL;
    opt.zgemm_algo = algo;
    opt.s = s;
    return opt;
}

static int z_run(ozaki_metal_ctx_t *ctx, z_case z, z64 alpha, z64 beta, z64 *out,
                 const ozaki_metal_zgemm_options_t *opt, ozaki_metal_zgemm_info_t *info) {
    gemm_layout l = z.l;
    return ozaki_metal_zgemm_blas(ctx, l.order, l.ta, l.tb, l.m, l.n, l.k,
                                  alpha, z.a, l.a.ld, z.b, l.b.ld, beta, out, l.c.ld, opt, info);
}

static void z_truth(z_case z, z64 alpha, z64 beta) {
    gemm_layout l = z.l;
    memcpy(z.ref, z.initial, output_bytes(z));
    run_truth_zgemm(l.order, l.ta, l.tb, l.m, l.n, l.k, alpha, z.a, l.a.ld, z.b, l.b.ld,
                    beta, z.ref, l.c.ld);
}

static void check_c11(z_case z, z64 alpha, z64 beta, int s, z64 *ref) {
    gemm_layout l = z.l;
    memcpy(ref, z.initial, output_bytes(z));
    int rc = ozaki_zgemm_ref(l.order, l.ta, l.tb, l.m, l.n, l.k, alpha, z.a, l.a.ld,
                             z.b, l.b.ld, beta, ref, l.c.ld, s, OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, 1024);
    CHECK(!rc && z_bit_equal_active(z.c, ref, l.c.outer, l.c.inner, l.c.ld),
          "2M vs C11 %dx%dx%d order=%d trans=%d/%d alpha=(%g,%g) s=%d rc=%d",
          l.m, l.n, l.k, l.order, l.ta, l.tb, alpha.re, alpha.im, s, rc);
}

static void check_algorithm(ozaki_metal_ctx_t *ctx, z_case z, z64 alpha, z64 beta,
                            ozaki_metal_zgemm_options_t opt, ozaki_metal_zgemm_info_t *info) {
    int rc = z_run(ctx, z, alpha, beta, z.c, &opt, info);
    CHECK(!rc && info->actual_backend == OZAKI_BACKEND_METAL &&
          info->actual_zgemm_algo == opt.zgemm_algo && info->actual_s == opt.s &&
          info->precision_semantics == OZAKI_PRECISION_EMULATED_INT8,
          "Metal %dx%dx%d algorithm=%d s=%d rc=%d backend=%d actual=%d/%d",
          z.l.m, z.l.n, z.l.k, opt.zgemm_algo, opt.s, rc, info->actual_backend,
          info->actual_zgemm_algo, info->actual_s);
}

static void test_layouts(ozaki_metal_ctx_t *ctx) {
    const z64 alphas[] = {{1, 0}, {-1, 0}, {0, 1}, {2, -3}};
    const z64 betas[] = {{0, 0}, {1, 0}, {-1, 0}, {0.5, -0.25}};
    const z64 canary = {make_nan_canary(0x11111), make_nan_canary(0x22222)};
    uint64_t seed = 0x9876543210ABCDEFULL;
    for (int i = 0; i < COMPLEX_LAYOUTS; ++i) {
        gemm_layout l = layout_at(i, COMPLEX_LAYOUTS, 19, 17, 23, 3, 5, 4);
        z_case z = z_alloc(l, HEAP);
        z_fill(z, &seed, 1, canary);
        const z64 alpha = alphas[i % 4], beta = betas[(i / 3 % 3 + i % 3) % 4];
        matrix_view c = l.c;
        if (!beta.re && !beta.im) poison_z_active(z.initial, c.outer, c.inner, c.ld, canary);
        z_truth(z, alpha, beta);
        z64 *two_m = test_buffer(output_bytes(z), HEAP);
        for (int four_m = 0; four_m < 2; ++four_m) {
            ozaki_metal_zgemm_options_t opt = four_m ? z_options(OZAKI_ZGEMM_ALGO_4M, 16)
                                                     : z_options(OZAKI_ZGEMM_ALGO_2M, 18);
            if (!four_m && (i / 9 + i / 3 % 3) % 2) opt.scale_mode = OZAKI_SCALE_ACCU;
            memcpy(z.c, z.initial, output_bytes(z));
            ozaki_metal_zgemm_info_t info = {0};
            check_algorithm(ctx, z, alpha, beta, opt, &info);
            verify_z_canary(z.c, c.outer, c.inner, c.ld, canary, four_m ? "4M" : "2M");
            CHECK(z_value_exact_active(z.c, z.ref, c.outer, c.inner, c.ld),
                  "integer parity layout=%d algorithm=%d", i, opt.zgemm_algo);
            if (!four_m) memcpy(two_m, z.c, output_bytes(z));
        }
        CHECK(!memcmp(two_m, z.c, output_bytes(z)), "2M vs 4M exact bits layout=%d", i);
        free(two_m);
        z_free(z);
    }

    z_case z = z_alloc(row_nn(37, 35, 41), HEAP);
    z_fill(z, &seed, 0, canary);
    const z64 alpha = {0.1, -0.3}, beta = {0.5, -0.25};
    z_truth(z, alpha, beta);
    z64 *ref = test_buffer(output_bytes(z), HEAP);
    const struct { int algo, s; double tolerance; } modes[] = {
        {OZAKI_ZGEMM_ALGO_2M, 15, 5e-13}, {OZAKI_ZGEMM_ALGO_2M, 18, 1e-14},
        {OZAKI_ZGEMM_ALGO_2M, 22, 1e-14}, {OZAKI_ZGEMM_ALGO_4M, 14, 5e-13},
        {OZAKI_ZGEMM_ALGO_4M, 16, 1e-14}, {OZAKI_ZGEMM_ALGO_4M, 24, 1e-14}
    };
    for (size_t i = 0; i < ARRAY_LEN(modes); ++i) {
        ozaki_metal_zgemm_options_t opt = z_options(modes[i].algo, modes[i].s);
        ozaki_metal_zgemm_info_t info = {0};
        memcpy(z.c, z.initial, output_bytes(z));
        check_algorithm(ctx, z, alpha, beta, opt, &info);
        double err = max_scaled_error(z.c, z.ref, 37, 35, 35);
        CHECK(err <= modes[i].tolerance, "algorithm=%d s=%d error=%g", opt.zgemm_algo, opt.s, err);
        if (opt.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) check_c11(z, alpha, beta, opt.s, ref);
    }
    free(ref);
    const int swizzles[] = {0, 2, 3};
    ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_2M, 18);
    for (size_t i = 0; i < ARRAY_LEN(swizzles); ++i) {
        opt.tile_swizzle_log2 = swizzles[i];
        memset(z.c, 0, output_bytes(z));
        CHECK(!z_run(ctx, z, z_one, z_zero, z.c, &opt, NULL), "2M swizzle=%d", swizzles[i]);
        if (i == 0) memcpy(z.ref, z.c, output_bytes(z));
        else CHECK(!memcmp(z.ref, z.c, output_bytes(z)), "swizzle=%d vs base", swizzles[i]);
    }
    z_free(z);

    /* K crosses the Apple8 safe K block. The 64x64 C span is page aligned. */
    z = z_alloc(row_nn(64, 64, 1100), PAGE_ALIGNED);
    z_fill(z, &seed, 0, canary);
    memset(z.c, 0, output_bytes(z));
    memset(z.ref, 0, output_bytes(z));
    ozaki_metal_zgemm_info_t info = {0};
    check_algorithm(ctx, z, z_one, z_zero, z_options(OZAKI_ZGEMM_ALGO_2M, 18), &info);
    CHECK(!info.packed_c, "aligned 64x64 C must be NoCopy");
    CHECK(!ozaki_cpu_neon_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 64, 64, 1100,
                                z_one, z.a, 1100, z.b, 64, z_zero, z.ref, 64), "K=1100 NEON");
    double err = max_scaled_error(z.c, z.ref, 64, 64, 64);
    CHECK(err <= 1e-13, "K=1100 error=%g", err);
    z_free(z);
}

typedef struct { int s; double tolerance; } crt_case;

static void check_vec2(ozaki_metal_ctx_t *ctx, z_case z, const crt_case *cases, size_t count,
                       z64 canary, int stages) {
    matrix_view c = z.l.c;
    memset(z.initial, 0, output_bytes(z));
    z_truth(z, z_one, z_zero);
    z64 *ref = test_buffer(output_bytes(z), HEAP);
    for (size_t i = 0; i < count; ++i) {
        ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_2M, cases[i].s);
        ozaki_metal_stage_event_t events[16];
        ozaki_metal_zgemm_info_t info = {0};
        if (stages) {
            opt.collect_timeline = OZAKI_METAL_TIMELINE_STAGES;
            info.profile.events = events;
            info.profile.event_capacity = ARRAY_LEN(events);
        }
        poison_z_active(z.c, c.outer, c.inner, c.ld, canary);
        check_algorithm(ctx, z, z_one, z_zero, opt, &info);
        check_c11(z, z_one, z_zero, opt.s, ref);
        double err = max_scaled_error(z.c, z.ref, c.outer, c.inner, c.ld);
        CHECK(err <= cases[i].tolerance, "vec2 s=%d error=%.3e tolerance=%g", opt.s, err, cases[i].tolerance);
    }
    free(ref);
}

static void check_2m_epilogues(ozaki_metal_ctx_t *ctx, z_case z, const crt_case *cases,
                               size_t count, int check_nonfinite) {
    const z64 alphas[] = {{-1, 0}, {2, 0}, {0, 1}, {0, -0.3}, {0.1, 0}, {0.1, -0.3}};
    const z64 betas[] = {{0, 0}, {1, 0}, {-1, 0}, {0.5, 0}, {0.5, -0.25}};
    const ozaki_transpose_t trans[] = {OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_CONJ_TRANS};
    for (size_t i = 0; i < count; ++i) {
        ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_2M, cases[i].s);
        for (size_t j = 0; j < ARRAY_LEN(alphas); ++j) {
            z64 alpha = alphas[j], beta = betas[j % ARRAY_LEN(betas)];
            z_case view = z;
            view.l = layout(z.l.m, z.l.n, z.l.k, j % 2 ? OZAKI_COL_MAJOR : OZAKI_ROW_MAJOR,
                            trans[j % 3], trans[(j + 1) % 3], 0, 0, 0);
            memcpy(view.c, z.initial, output_bytes(z));
            CHECK(!z_run(ctx, view, alpha, beta, view.c, &opt, NULL), "2M epilogue s=%d case=%zu", opt.s, j);
            check_c11(view, alpha, beta, opt.s, view.ref);
        }
        if (check_nonfinite) {
            z64 *bad = z.a + 11 * z.l.k + 19;
            double saved = bad->re;
            bad->re = NAN;
            memcpy(z.c, z.initial, output_bytes(z));
            CHECK(z_run(ctx, z, z_one, z_one, z.c, &opt, NULL) == -1 &&
                  !memcmp(z.c, z.initial, output_bytes(z)), "2M NaN input preserves C s=%d", opt.s);
            bad->re = saved;
        }
    }
}

static void test_2m_specializations(ozaki_metal_ctx_t *ctx) {
    const crt_case direct[] = {{15, 1e-13}, {16, 1e-14}, {18, 1e-14}};
    const crt_case low[] = {
        {8, 1e-6}, {9, 1e-7}, {10, 1e-8}, {11, 1e-9}, {12, 1e-10}, {13, 1e-11}, {14, 1e-11}
    };
    uint64_t seed = 0x51A7E20261204ULL;
    const z64 canary = {make_nan_canary(0x70001), make_nan_canary(0x70002)};
    enum { M = 36, N = 64, K = 300 };
    z_case z = z_alloc(row_nn(M, N, K), HEAP);
    fill_z_canary(z.a, M, K, K, &seed, 0, canary);
    fill_z_canary(z.b, K, N, N, &seed, 0, canary);
    check_vec2(ctx, z, direct, ARRAY_LEN(direct), canary, 1);
    fill_z_canary(z.initial, M, N, N, &seed, 0, canary);
    check_2m_epilogues(ctx, z, direct, ARRAY_LEN(direct), 0);

    /* Column scale errors outside the first K chunk must still be seen. */
    ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_2M, 18);
    const double saved = z.b[280 * N + 17].im;
    z.b[280 * N + 17].im = NAN;
    memcpy(z.c, z.initial, output_bytes(z));
    CHECK(z_run(ctx, z, z_one, z_zero, z.c, &opt, NULL) == -1 && !memcmp(z.c, z.initial, output_bytes(z)),
          "nonfinite B at k=280 preserves C");
    z.b[280 * N + 17].im = saved;
    for (int k = 0; k < K; ++k) z.b[k * N + 11].im *= 1e-12;
    opt.zgemm_algo = OZAKI_ZGEMM_ALGO_AUTO;
    ozaki_metal_zgemm_info_t info = {0};
    CHECK(!z_run(ctx, z, z_one, z_zero, z.c, &opt, &info) &&
          info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M && info.fell_back_imbalance == 1,
          "column 11 imbalance routes to 4M");
    z_free(z);

    /* Strided matrices above the parallel packing threshold. */
    gemm_layout l = layout(160, 160, 160, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 7, 11, 5);
    z = z_alloc(l, HEAP);
    z_fill(z, &seed, 1, canary);
    memcpy(z.ref, z.initial, output_bytes(z));
    memcpy(z.c, z.initial, output_bytes(z));
    opt = z_options(OZAKI_ZGEMM_ALGO_2M, 18);
    CHECK(!z_run(ctx, z, z_one, z_one, z.c, &opt, NULL), "parallel strided pack");
    CHECK(!ozaki_cpu_neon_zgemm(l.order, l.ta, l.tb, l.m, l.n, l.k,
          z_one, z.a, l.a.ld, z.b, l.b.ld, z_one, z.ref, l.c.ld), "parallel pack NEON");
    verify_z_canary(z.c, l.c.outer, l.c.inner, l.c.ld, canary, "parallel strided pack");
    CHECK(z_value_exact_active(z.c, z.ref, l.c.outer, l.c.inner, l.c.ld), "parallel pack integer parity");
    z_free(z);

    seed = 0x4C05520261204ULL;
    const z64 low_canary = {make_nan_canary(0xB1001), make_nan_canary(0xB1002)};
    z = z_alloc(row_nn(40, 64, 160), HEAP);
    fill_z_canary(z.a, 40, 160, 160, &seed, 0, low_canary);
    fill_z_canary(z.b, 160, 64, 64, &seed, 0, low_canary);
    /* A zero row and column exercise the canonical +0.0 rule. */
    for (int k = 0; k < 160; ++k) z.a[3 * 160 + k] = z.b[k * 64 + 7] = z_zero;
    check_vec2(ctx, z, low, ARRAY_LEN(low), low_canary, 0);
    z_free(z);
    z = z_alloc(row_nn(37, 63, 129), HEAP);
    z_fill(z, &seed, 0, low_canary);
    check_2m_epilogues(ctx, z, low, ARRAY_LEN(low), 1);
    z_free(z);
}

static void test_hermitian(ozaki_metal_ctx_t *ctx) {
    enum { M = 24, K = 31 };
    uint64_t seed = 0x55AA55AA12345678ULL;
    for (int col = 0; col < 2; ++col) {
        gemm_layout l = layout(M, M, K, col ? OZAKI_COL_MAJOR : OZAKI_ROW_MAJOR,
                               OZAKI_NO_TRANS, OZAKI_CONJ_TRANS, 0, 0, 0);
        z64 a[M * K], c[M * M];
        fill_z_canary(a, l.a.outer, l.a.inner, l.a.ld, &seed, 0, z_zero);
        z_case z = {l, a, a, NULL, c, NULL};
        for (int four_m = 0; four_m < 2; ++four_m) {
            ozaki_metal_zgemm_options_t opt = four_m ? z_options(OZAKI_ZGEMM_ALGO_4M, 16)
                                                     : z_options(OZAKI_ZGEMM_ALGO_2M, 18);
            ozaki_metal_zgemm_info_t info = {0};
            check_algorithm(ctx, z, z_one, z_zero, opt, &info);
            for (int i = 0; i < M; ++i) {
                CHECK(c[i * M + i].im == 0, "Hermitian diagonal i=%d order=%d s=%d", i, l.order, opt.s);
                for (int j = i + 1; j < M; ++j) {
                    z64 x = c[i * M + j], y = c[j * M + i];
                    CHECK(hypot(x.re - y.re, x.im + y.im) <= 1e-14,
                          "Hermitian (%d,%d) order=%d s=%d", i, j, l.order, opt.s);
                }
            }
        }
    }
}

static void test_imbalance(ozaki_metal_ctx_t *ctx) {
    uint64_t seed = 0xCAFEBABE11223344ULL;
    z_case z = z_alloc(row_nn(16, 14, 20), HEAP);
    /* Real/imaginary norms differ by roughly 40 bits, above the 12-bit default. */
    for (size_t i = 0; i < elements(z.l.a); ++i) {
        z.a[i].re = 0.5 + 0.5 * rng_uniform(&seed);
        z.a[i].im = (0.5 + 0.5 * rng_uniform(&seed)) * 1e-12;
    }
    for (size_t i = 0; i < elements(z.l.b); ++i) {
        z.b[i].re = 0.5 + 0.5 * rng_uniform(&seed);
        z.b[i].im = (0.5 + 0.5 * rng_uniform(&seed)) * 1e-12;
    }
    for (size_t i = 0; i < elements(z.l.c); ++i) {
        z.initial[i].re = rng_uniform(&seed);
        z.initial[i].im = rng_uniform(&seed) * 1e-12;
    }

    /* beta=1 detects any premature C write by the abandoned 2M call. */
    z_truth(z, z_one, z_one);
    ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_AUTO, 18);
    opt.imbalance_delta_bits = 12;
    ozaki_metal_zgemm_info_t info = {0};
    memcpy(z.c, z.initial, output_bytes(z));
    int rc = z_run(ctx, z, z_one, z_one, z.c, &opt, &info);
    CHECK(!rc && info.fell_back_imbalance == 1 && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M &&
          info.actual_backend == OZAKI_BACKEND_METAL && info.actual_s == 16,
          "AUTO imbalanced rc=%d algorithm=%d s=%d", rc, info.actual_zgemm_algo, info.actual_s);
    for (size_t i = 0; i < elements(z.l.c); ++i) {
        double re = fabs(z.c[i].re - z.ref[i].re) / (fabs(z.ref[i].re) + 1e-30);
        double im = fabs(z.c[i].im - z.ref[i].im) / (fabs(z.ref[i].im) + 1e-30);
        CHECK(re <= 1e-14 && im <= 1e-14, "4M fallback item=%zu errors=%g/%g", i, re, im);
    }
    for (int force = 1; force >= 0; --force) {
        opt.zgemm_algo = force ? OZAKI_ZGEMM_ALGO_2M : OZAKI_ZGEMM_ALGO_AUTO;
        opt.imbalance_delta_bits = force ? 12 : 0;
        memcpy(z.c, z.initial, output_bytes(z));
        rc = z_run(ctx, z, z_one, z_one, z.c, &opt, &info);
        CHECK(!rc && !info.fell_back_imbalance && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_2M,
              "stay 2M force=%d rc=%d algorithm=%d", force, rc, info.actual_zgemm_algo);
    }
    z_free(z);

    /* A subnormal row exercises exact host resolution of the shift. */
    z = z_alloc(row_nn(8, 8, 8), HEAP);
    for (int i = 0; i < 64; ++i) {
        z.a[i] = (z64){1 + 0.1 * (i % 5), 0.5 - 0.1 * (i % 3)};
        z.b[i] = (z64){1 + 0.2 * (i % 4), -0.3 + 0.1 * (i % 7)};
    }
    for (int k = 0; k < 8; ++k) z.a[k] = (z64){0x1p-1040, 0x1p-1040};
    memset(z.initial, 0, output_bytes(z));
    check_algorithm(ctx, z, z_one, z_zero, z_options(OZAKI_ZGEMM_ALGO_2M, 18), &info);
    check_c11(z, z_one, z_zero, 18, z.ref);
    z_free(z);
}

static void check_rejected(ozaki_metal_ctx_t *ctx, z_case z, z64 alpha, z64 beta,
                           ozaki_metal_zgemm_options_t opt, ozaki_metal_zgemm_info_t *info,
                           const char *label) {
    memcpy(z.ref, z.c, output_bytes(z));
    int rc = z_run(ctx, z, alpha, beta, z.c, &opt, info);
    CHECK(rc == -1 && !memcmp(z.c, z.ref, output_bytes(z)),
          "%s expected -1 and unchanged C, algorithm=%d rc=%d", label, opt.zgemm_algo, rc);
}

static void test_edges(ozaki_metal_ctx_t *ctx) {
    enum { M = 10, N = 12, K = 14 };
    uint64_t seed = 0xAABBCCDDEEFF0011ULL;
    const z64 canary = {make_nan_canary(0x77777), make_nan_canary(0x88888)};
    z_case z = z_alloc(row_nn(M, N, K), HEAP);
    z_fill(z, &seed, 0, canary);
    const int algos[] = {OZAKI_ZGEMM_ALGO_AUTO, OZAKI_ZGEMM_ALGO_2M, OZAKI_ZGEMM_ALGO_4M};
    const double saved = z.a[5].im;
    z.a[5].im = NAN;
    for (size_t i = 0; i < ARRAY_LEN(algos); ++i) {
        memcpy(z.c, z.initial, output_bytes(z));
        check_rejected(ctx, z, z_one, z_zero, z_options(algos[i], 18), NULL, "NaN in A");
    }
    ozaki_metal_zgemm_options_t opt;
    ozaki_zgemm_options_init(&opt);
    opt.auto_min_flops = 1;
    ozaki_metal_zgemm_info_t info = {0};
    memcpy(z.c, z.initial, output_bytes(z));
    int rc = z_run(ctx, z, z_one, z_zero, z.c, &opt, &info);
    CHECK(!rc && info.fell_back_nonfinite == 1 && info.actual_backend != OZAKI_BACKEND_METAL &&
          !info.actual_zgemm_algo, "AUTO NaN fallback rc=%d backend=%d", rc, info.actual_backend);
    int any_nan = 0;
    for (int i = 0; i < M * N; ++i) any_nan |= isnan(z.c[i].re) || isnan(z.c[i].im);
    CHECK(any_nan, "AUTO propagates NaN");
    z.a[5].im = saved;
    for (size_t i = 0; i < ARRAY_LEN(algos); ++i) {
        memcpy(z.c, z.initial, output_bytes(z));
        z.c[7].re = INFINITY;
        check_rejected(ctx, z, z_one, z_one, z_options(algos[i], 18), NULL, "Inf in C");
    }

    z64 shared[256], snapshot[256];
    fill_z_canary(shared, 16, 16, 16, &seed, 0, canary);
    z_case alias = {row_nn(16, 16, 16), shared, shared, NULL, shared, snapshot};
    opt = z_options(OZAKI_ZGEMM_ALGO_AUTO, 18);
    check_rejected(ctx, alias, z_one, z_zero, opt, NULL, "C=A=B");

    CHECK(!ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
          0, N, K, z_one, NULL, 1, NULL, 1, z_zero, NULL, 1, &opt, NULL), "M=0");
    memcpy(z.c, z.initial, output_bytes(z));
    const z64 two = {2, 0};
    CHECK(!ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
          M, N, K, z_zero, NULL, 1, NULL, 1, two, z.c, N, &opt, NULL), "alpha=0");
    for (int i = 0; i < M * N; ++i)
        CHECK(z.c[i].re == 2 * z.initial[i].re && z.c[i].im == 2 * z.initial[i].im, "alpha=0 C[%d]", i);

    opt = z_options(OZAKI_ZGEMM_ALGO_2M, 23);
    check_rejected(ctx, z, z_one, z_zero, opt, NULL, "unsupported 2M s=23");
    opt.zgemm_algo = OZAKI_ZGEMM_ALGO_AUTO;
    CHECK(!z_run(ctx, z, z_one, z_zero, z.c, &opt, &info) &&
          info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M && info.actual_s == 23, "AUTO s=23 selects 4M");
    ozaki_metal_trim_workspace(ctx);
    opt = z_options(OZAKI_ZGEMM_ALGO_2M, 18);
    CHECK(!z_run(ctx, z, z_one, z_zero, z.c, &opt, NULL), "post-trim ZGEMM");
    z_free(z);
}

typedef ozaki_metal_prepared_b_zgemm_t z_prepared_b;

static z_prepared_b *prepare_b(ozaki_metal_ctx_t *ctx, gemm_layout l, const z64 *b,
                               const ozaki_metal_zgemm_options_t *opt) {
    z_prepared_b *pb = NULL;
    int rc = ozaki_metal_prepare_b_zgemm(ctx, l.order, l.tb, l.k, l.n, b, l.b.ld, opt, &pb);
    CHECK(!rc && pb, "prepare B order=%d trans=%d s=%d algo=%d rc=%d", l.order, l.tb,
          opt->s, opt->zgemm_algo, rc);
    return pb;
}

static int run_prepared(ozaki_metal_ctx_t *ctx, z_case z, z64 alpha, z64 beta, const z_prepared_b *pb,
                        const ozaki_metal_zgemm_options_t *opt, ozaki_metal_zgemm_info_t *info) {
    gemm_layout l = z.l;
    return ozaki_metal_zgemm_prepared_b(ctx, l.order, l.ta, l.m, l.n, l.k, alpha,
                                        z.a, l.a.ld, pb, beta, z.c, l.c.ld, opt, info);
}

static void test_intermediate_overflow(ozaki_metal_ctx_t *ctx) {
    /* Finite inputs can overflow one real product in 4M. Preserve IEEE
     * propagation and the exact cancellation available in 2M. */
    z64 a = {1e200, 1e200}, b = a, out;
    z_case z = {row_nn(1, 1, 1), &a, &b, NULL, &out, NULL};
    ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_4M, 16);
    ozaki_metal_zgemm_info_t info = {0};
    for (int automatic = 0; automatic < 2; ++automatic) {
        if (automatic) {
            opt.backend = OZAKI_BACKEND_AUTO;
            opt.auto_min_flops = 1;
        }
        out = z_zero;
        check_algorithm(ctx, z, z_one, z_zero, opt, &info);
        CHECK(isnan(out.re) && out.im == INFINITY, "4M overflow AUTO=%d got (%g,%g)", automatic, out.re, out.im);
    }
    opt.s = 18;
    opt.zgemm_algo = OZAKI_ZGEMM_ALGO_AUTO;
    out = z_zero;
    CHECK(!z_run(ctx, z, z_one, z_zero, &out, &opt, &info) &&
          info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_2M && out.re == 0 && out.im == INFINITY,
          "AUTO balanced (1e200+1e200i)^2 got (%g,%g)", out.re, out.im);
    opt = z_options(OZAKI_ZGEMM_ALGO_4M, 16);
    z_prepared_b *pb = prepare_b(ctx, z.l, &b, &opt);
    if (pb) {
        out = z_zero;
        CHECK(!run_prepared(ctx, z, z_one, z_zero, pb, &opt, &info) && isnan(out.re) && out.im == INFINITY,
              "prepared 4M overflow got (%g,%g)", out.re, out.im);
        ozaki_metal_prepared_b_zgemm_destroy(pb);
    }

    z64 small = {1e-200, 0};
    b.im = -1e200;
    out = z_zero;
    check_algorithm(ctx, z, small, z_zero, z_options(OZAKI_ZGEMM_ALGO_2M, 18), &info);
    CHECK(fabs(out.re - 2e200) / 2e200 <= 1e-15 && out.im == 0, "scaled 2M (%g,%g)", out.re, out.im);
    out = z_zero;
    check_algorithm(ctx, z, small, z_zero, opt, &info);
    CHECK(out.re == INFINITY, "scaled 4M real=%g", out.re);

    a.im = b.im = 1e150;
    ozaki_zgemm_options_init(&opt);
    opt.auto_min_flops = 1;
    out = z_zero;
    CHECK(!z_run(ctx, z, z_one, z_zero, &out, &opt, &info) &&
          info.actual_backend == OZAKI_BACKEND_METAL && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M &&
          info.fell_back_imbalance == 1 && out.re == INFINITY && out.im == INFINITY,
          "imbalanced AUTO overflow (%g,%g)", out.re, out.im);

    /* Only the third real product overflows. The fourth must still run. */
    a = (z64){1e200, 1};
    b = (z64){1, 1e200};
    out = z_zero;
    check_algorithm(ctx, z, z_one, z_zero, z_options(OZAKI_ZGEMM_ALGO_4M, 16), &info);
    CHECK(out.re == 0 && out.im == INFINITY, "third product overflow (%g,%g)", out.re, out.im);
}

static void test_prepared_layouts(ozaki_metal_ctx_t *ctx, uint64_t *seed) {
    enum { M = 15, N = 13, K = 19 };
    const z64 canary = {make_nan_canary(0x55555), make_nan_canary(0x66666)};
    const ozaki_transpose_t trans[] = {OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_CONJ_TRANS};
    const z64 alpha = {0.25, -0.75};
    for (int i = 0; i < 6; ++i) {
        const ozaki_order_t order = i < 3 ? OZAKI_ROW_MAJOR : OZAKI_COL_MAJOR;
        const ozaki_transpose_t tb = trans[i % 3];
        matrix_view b = matrix_dims(order, tb, K, N, 3);
        const size_t bytes = elements(b) * sizeof(z64);
        z64 *original = test_buffer(bytes, HEAP);
        z64 *caller = test_buffer(bytes, HEAP);
        fill_z_canary(original, b.outer, b.inner, b.ld, seed, 0, canary);
        for (int four_m = 0; four_m < 2; ++four_m) {
            ozaki_metal_zgemm_options_t opt = four_m ? z_options(OZAKI_ZGEMM_ALGO_4M, 16)
                                                     : z_options(OZAKI_ZGEMM_ALGO_AUTO, 18);
            memcpy(caller, original, bytes);
            z_prepared_b *pb = prepare_b(ctx, layout(M, N, K, order, OZAKI_NO_TRANS, tb, 2, 3, 4), caller, &opt);
            if (!pb) continue;
            poison_z_active(caller, b.outer, b.inner, b.ld, canary);
            for (size_t j = 0; j < ARRAY_LEN(trans); ++j) {
                gemm_layout l = layout(M, N, K, order, trans[j], tb, 2, 3, 4);
                z_case z = z_alloc(l, HEAP);
                matrix_view a = l.a, c = l.c;
                memcpy(z.b, original, bytes);
                fill_z_canary(z.a, a.outer, a.inner, a.ld, seed, 0, canary);
                fill_z_canary(z.initial, c.outer, c.inner, c.ld, seed, 0, canary);
                z64 beta = j == 0 ? z_zero : (z64){-0.5, 0.25};
                if (j == 0) poison_z_active(z.initial, c.outer, c.inner, c.ld, canary);
                memcpy(z.c, z.initial, output_bytes(z));
                memcpy(z.ref, z.initial, output_bytes(z));
                ozaki_metal_zgemm_info_t cached = {0}, direct = {0};
                int rc = run_prepared(ctx, z, alpha, beta, pb, &opt, &cached);
                int ref_rc = z_run(ctx, z, alpha, beta, z.ref, &opt, &direct);
                CHECK(!rc && !ref_rc && !cached.packed_b && !memcmp(z.c, z.ref, output_bytes(z)),
                      "poisoned prepared B layout=%d/%d/%d algo=%d rc=%d/%d",
                      order, trans[j], tb, opt.zgemm_algo, rc, ref_rc);
                verify_z_canary(z.c, c.outer, c.inner, c.ld, canary, "prepared B");
                z_free(z);
            }
            ozaki_metal_prepared_b_zgemm_destroy(pb);
        }
        free(original);
        free(caller);
    }
}

/* Free the source B before execution. A 2M-only handle used with AUTO must
 * retry in 4M on either operand's imbalance without exposing internal status. */
static void check_prepared_imbalance(ozaki_metal_ctx_t *ctx, z_case *fixture, z64 beta,
                                     ozaki_metal_zgemm_options_t prep) {
    z_case z = *fixture;
    z_truth(z, z_one, beta);
    z_prepared_b *pb = prepare_b(ctx, z.l, z.b, &prep);
    free(fixture->b);
    fixture->b = z.b = NULL;
    if (!pb) return;
    ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_AUTO, prep.s);
    ozaki_metal_zgemm_info_t info = {0};
    memcpy(z.c, z.initial, output_bytes(z));
    int rc = run_prepared(ctx, z, z_one, beta, pb, &opt, &info);
    CHECK(!rc && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M && info.fell_back_imbalance == 1 &&
          info.actual_backend == OZAKI_BACKEND_METAL && info.actual_s == 16,
          "prepared fallback s=%d order=%d rc=%d actual=%d/%d",
          prep.s, z.l.order, rc, info.actual_zgemm_algo, info.actual_s);
    matrix_view c = z.l.c;
    if (beta.re) {
        double err = max_scaled_error(z.c, z.ref, c.outer, c.inner, c.ld);
        CHECK(err <= 1e-14, "prepared imbalanced A error=%g", err);
    } else {
        for (int r = 0; r < c.outer; ++r) {
            for (int j = 0; j < c.inner; ++j) {
                int i = r * c.ld + j;
                double re = fabs(z.c[i].re - z.ref[i].re) / (fabs(z.ref[i].re) + 1e-30);
                double im = fabs(z.c[i].im - z.ref[i].im) / (fabs(z.ref[i].im) + 1e-30);
                CHECK(re <= 1e-14 && im <= 1e-14, "prepared B item=%d errors=%g/%g", i, re, im);
            }
        }
    }
    if (prep.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) {
        z_prepared_b *bad = (z_prepared_b *)0x1;
        opt.scale_mode = OZAKI_SCALE_ACCU;
        CHECK(ozaki_metal_prepare_b_zgemm(ctx, z.l.order, z.l.tb, z.l.k, z.l.n,
              z.a, z.l.n, &opt, &bad) == -1 && !bad, "reject ACCU preparation");
        opt = prep;
        opt.s = 15;
        CHECK(run_prepared(ctx, z, z_one, z_zero, pb, &opt, NULL) == -1, "mismatched prepared s");
        z64 nan_b[4] = {{1, 0}, {NAN, 0}, {0, 1}, {1, 1}};
        CHECK(ozaki_metal_prepare_b_zgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS,
              2, 2, nan_b, 2, &prep, &bad) == -1 && !bad, "reject nonfinite B");
    }
    ozaki_metal_prepared_b_zgemm_destroy(pb);
}

static void test_prepared(ozaki_metal_ctx_t *ctx) {
    uint64_t seed = 0x13579BDF2468ACE0ULL;
    test_prepared_layouts(ctx, &seed);
    enum { M = 15, N = 13, K = 19 };
    for (int only_a = 0; only_a < 2; ++only_a) {
        z_case z = z_alloc(row_nn(M, N, K), HEAP);
        for (int i = 0; i < K * N; ++i) {
            z.b[i].re = 0.5 + 0.5 * rng_uniform(&seed);
            z.b[i].im = (0.5 + 0.5 * rng_uniform(&seed)) * (only_a ? 1 : 1e-12);
        }
        for (int i = 0; i < M * K; ++i) {
            z.a[i].re = 0.5 + 0.5 * rng_uniform(&seed);
            z.a[i].im = (0.5 + 0.5 * rng_uniform(&seed)) * (only_a ? 1e-6 : 1e-12);
        }
        if (only_a) fill_z_canary(z.initial, M, N, N, &seed, 0, z_zero);
        else memset(z.initial, 0, output_bytes(z));
        int algo = only_a ? OZAKI_ZGEMM_ALGO_2M : OZAKI_ZGEMM_ALGO_AUTO;
        check_prepared_imbalance(ctx, &z, only_a ? z_one : z_zero, z_options(algo, 18));
        z_free(z);
    }
    for (int col = 0; col < 2; ++col) {
        gemm_layout l = layout(M, N, K, col ? OZAKI_COL_MAJOR : OZAKI_ROW_MAJOR,
                               col ? OZAKI_TRANS : OZAKI_NO_TRANS, col ? OZAKI_CONJ_TRANS : OZAKI_NO_TRANS,
                               2, 3, 4);
        z_case z = z_alloc(l, HEAP);
        memset(z.a, 0, elements(l.a) * sizeof(z64));
        memset(z.b, 0, elements(l.b) * sizeof(z64));
        memset(z.initial, 0, output_bytes(z));
        for (int r = 0; r < l.a.outer; ++r)
            for (int j = 0; j < l.a.inner; ++j)
                z.a[r * l.a.ld + j].re = 0.5 + 0.5 * rng_uniform(&seed);
        for (int r = 0; r < l.b.outer; ++r) {
            for (int j = 0; j < l.b.inner; ++j) {
                z.b[r * l.b.ld + j].re = 0.5 + 0.5 * rng_uniform(&seed);
                z.b[r * l.b.ld + j].im = (0.5 + 0.5 * rng_uniform(&seed)) * 1e-10;
            }
        }
        check_prepared_imbalance(ctx, &z, z_zero, z_options(OZAKI_ZGEMM_ALGO_2M, 14));
        z_free(z);
    }
}

static void test_z2m_complex_alpha_single_rounding(ozaki_metal_ctx_t *ctx) {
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
    ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_2M, 18);
    const z64 beta = {0, -0.0};
    const z64 initial = {NAN, NAN};
    for (size_t i = 0; i < ARRAY_LEN(cases); i++) {
        const z64 expected = cases[i].expected;
        if (ozaki_has_mpfr()) {
            z64 ref = initial;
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
            z64 out = initial;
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

static void test_shader_path(void) {
    char cwd[PATH_MAX], err[256] = {0};
    if (!getcwd(cwd, sizeof(cwd))) {
        CHECK(0, "cannot save working directory");
        return;
    }
    char *saved = saved_env("OZAKI_SHADER_DIR");
    test_env("OZAKI_SHADER_DIR", "csrc/metal/shaders");
    /* Check both a 2M-warmed context and a fresh context whose first lazy
     * compilation after the directory change is a 4M preparation. */
    for (int warm = 1; warm >= 0; --warm) {
        ozaki_metal_ctx_t *ctx = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err, sizeof(err));
        CHECK(ctx, "relative shader directory: %s", err);
        if (!ctx) continue;
        if (chdir("/") != 0) {
            CHECK(0, "cannot change working directory");
            ozaki_metal_destroy(ctx);
            break;
        }
        z64 a = {2, 1}, b = {3, 4}, out = {777, 777};
        z_case z = {row_nn(1, 1, 1), &a, &b, NULL, &out, NULL};
        if (warm) {
            ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_2M, 18);
            CHECK(!z_run(ctx, z, z_one, z_zero, &out, &opt, NULL) &&
                  fabs(out.re - 2) < 1e-12 && fabs(out.im - 11) < 1e-12,
                  "lazy 2M after chdir got (%g,%g)", out.re, out.im);
        }
        ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_4M, 16);
        z_prepared_b *pb = prepare_b(ctx, z.l, &b, &opt);
        if (pb) {
            out = z_zero;
            CHECK(!run_prepared(ctx, z, z_one, z_zero, pb, &opt, NULL) &&
                  fabs(out.re - 2) < 1e-12 && fabs(out.im - 11) < 1e-12,
                  "lazy 4M after chdir warmed=%d got (%g,%g)", warm, out.re, out.im);
            ozaki_metal_prepared_b_zgemm_destroy(pb);
        }
        ozaki_metal_destroy(ctx);
        if (chdir(cwd) != 0) {
            CHECK(0, "cannot restore working directory");
            break;
        }
    }
    restore_env("OZAKI_SHADER_DIR", saved);
}

static void test_forced_backend(ozaki_metal_ctx_t *ctx) {
    z64 a = {2, 0}, b = {3, 0}, out = z_zero;
    z_case z = {row_nn(1, 1, 1), &a, &b, NULL, &out, NULL};
    ozaki_metal_zgemm_options_t opt;
    ozaki_zgemm_options_init(&opt);
    test_env("OZAKI_BACKEND", "cpu_neon");
    test_env("OZAKI_TILE_SWIZZLE_LOG2", "99");
    test_env("OZAKI_AUTO_MIN_FLOPS", "not_a_number");
    CHECK(!z_run(ctx, z, z_one, z_zero, &out, &opt, NULL) && out.re == 6 && out.im == 0,
          "forced CPU ignores invalid swizzle and threshold");
    test_env("OZAKI_TILE_SWIZZLE_LOG2", NULL);
    test_env("OZAKI_BACKEND", "metal");
    out = z_zero;
    CHECK(!z_run(ctx, z, z_one, z_zero, &out, &opt, NULL) && fabs(out.re - 6) < 1e-12 && fabs(out.im) < 1e-12,
          "forced Metal ignores invalid threshold");
    test_env("OZAKI_BACKEND", NULL);
    test_env("OZAKI_AUTO_MIN_FLOPS", NULL);
}

static void test_4m_pruning(ozaki_metal_ctx_t *ctx, uint64_t *seed, z64 canary) {
    enum { M = 24, N = 26, K = 32 };
    z_case z = z_alloc(row_nn(M, N, K), HEAP);
    fill_z_canary(z.initial, M, N, N, seed, 1, canary);
    /* General, B real, A imaginary, both real, A zero. A zero still reports one panel. */
    const int panels[] = {4, 2, 2, 1, 1};
    ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_4M, 16);
    for (size_t mode = 0; mode < ARRAY_LEN(panels); ++mode) {
        fill_z_canary(z.a, M, K, K, seed, 1, canary);
        fill_z_canary(z.b, K, N, N, seed, 1, canary);
        if (mode == 1 || mode == 3)
            for (int i = 0; i < K * N; ++i) z.b[i].im = 0;
        if (mode == 2)
            for (int i = 0; i < M * K; ++i) z.a[i].re = 0;
        if (mode == 3)
            for (int i = 0; i < M * K; ++i) z.a[i].im = 0;
        if (mode == 4) memset(z.a, 0, M * K * sizeof(z64));
        z64 alpha = mode % 2 ? z_one : (z64){0.5, -0.25};
        z64 beta = mode % 2 ? z_zero : (z64){0.25, 0.5};
        memcpy(z.c, z.initial, output_bytes(z));
        ozaki_metal_zgemm_info_t info = {0};
        int rc = z_run(ctx, z, alpha, beta, z.c, &opt, &info);
        z_truth(z, alpha, beta);
        CHECK(!rc && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M && info.profile.panel_count == panels[mode],
              "4M pruning mode=%zu rc=%d panels=%d expected=%d", mode, rc, info.profile.panel_count, panels[mode]);
        CHECK(z_value_exact_active(z.c, z.ref, M, N, N), "4M pruning exact result mode=%zu", mode);
    }
    z_free(z);
}

static void test_lazy_preparation(ozaki_metal_ctx_t *ctx) {
    uint64_t seed = 0x8A7E220261204ULL;
    const z64 canary = {make_nan_canary(0x80001), make_nan_canary(0x80002)};
    test_4m_pruning(ctx, &seed, canary);
    enum { M = 28, N = 32, K = 300 };
    z_case z = z_alloc(row_nn(M, N, K), HEAP);
    fill_z_canary(z.a, M, K, K, &seed, 0, canary);
    fill_z_canary(z.b, K, N, N, &seed, 0, canary);
    memset(z.initial, 0, output_bytes(z));
    ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_AUTO, 18);
    z_prepared_b *pb = prepare_b(ctx, z.l, z.b, &opt);
    if (pb) {
        ozaki_metal_zgemm_info_t info = {0};
        int rc = run_prepared(ctx, z, z_one, z_zero, pb, &opt, &info);
        CHECK(!rc && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_2M && !info.fell_back_imbalance,
              "balanced prepared 2M rc=%d", rc);

        for (int j = 0; j < K; ++j) z.a[3 * K + j].im *= 1e-12;
        rc = run_prepared(ctx, z, z_one, z_zero, pb, &opt, &info);
        CHECK(!rc && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M && info.fell_back_imbalance == 1,
              "imbalance triggers lazy 4M rc=%d", rc);
        z_truth(z, z_one, z_zero);
        CHECK(max_scaled_error(z.c, z.ref, M, N, N) <= 1e-14, "lazy 4M accuracy");

        ozaki_metal_zgemm_options_t explicit_4m = z_options(OZAKI_ZGEMM_ALGO_4M, 16);
        memcpy(z.ref, z.c, output_bytes(z));
        memset(z.c, 0, output_bytes(z));
        rc = run_prepared(ctx, z, z_one, z_zero, pb, &explicit_4m, &info);
        CHECK(!rc && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M && !memcmp(z.c, z.ref, output_bytes(z)),
              "cached 4M reuse rc=%d", rc);
        ozaki_metal_prepared_b_zgemm_destroy(pb);
    }
    z.b[280 * N + 9].re = NAN;
    pb = NULL;
    CHECK(ozaki_metal_prepare_b_zgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, K, N, z.b, N, &opt, &pb) == -1 &&
          !pb, "reject late B NaN at preparation");
    z_free(z);
}

static void test_close_exponents(ozaki_metal_ctx_t *ctx) {
    const z64 alphas[] = {
        {0.1, -0.3},
        {0x1.0000004p0, -0x1.0000003p-2},
        {0x1.0000004p0,  0x1.0000003p-16},
        {0x1.0000004p0, -0x1.0000003p-32},
        {0x1.0000004p0, -0x1.0000003p-33}
    };
    z64 a = {0x1.23456789abcdp0, -0x1.fedcba987654p0};
    z64 b = {0x1.111111111111p0,  0x1.333333333333p0};
    z64 initial = {make_nan_canary(0x80001), make_nan_canary(0x80002)}, out, ref;
    z_case z = {row_nn(1, 1, 1), &a, &b, &initial, &out, &ref};
    ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_2M, 18);
    for (size_t i = 0; i < ARRAY_LEN(alphas); ++i) {
        out = initial;
        CHECK(!z_run(ctx, z, alphas[i], z_zero, &out, &opt, NULL), "close exponent case=%zu", i);
        check_c11(z, alphas[i], z_zero, 18, &ref);
#ifdef OZAKI_HAVE_MPFR
        z_truth(z, alphas[i], z_zero);
        CHECK(!memcmp(&out, &ref, sizeof(z64)), "close exponent case=%zu got=(%a,%a) MPFR=(%a,%a)",
              i, out.re, out.im, ref.re, ref.im);
#endif
    }
}

static void check_panels(ozaki_metal_ctx_t *ctx, z_case z, z64 alpha, z64 beta,
                         ozaki_metal_zgemm_options_t opt, ozaki_metal_zgemm_info_t *full,
                         ozaki_metal_zgemm_info_t *panels) {
    memcpy(z.ref, z.initial, output_bytes(z));
    memcpy(z.c, z.initial, output_bytes(z));
    ozaki_test_z_panel_limit(0);
    int a = z_run(ctx, z, alpha, beta, z.ref, &opt, full);
    ozaki_test_z_panel_limit(128);
    int b = z_run(ctx, z, alpha, beta, z.c, &opt, panels);
    CHECK(!a && !b && full->profile.panel_count == 1 && full->profile.slot_count == 1 &&
          panels->profile.panel_rows == 128 && panels->profile.panel_count == (z.l.m + 127) / 128 &&
          panels->profile.slot_count == 1, "panel shape m=%d order=%d rc=%d/%d counts=%d/%d",
          z.l.m, z.l.order, a, b, full->profile.panel_count, panels->profile.panel_count);
    CHECK(!memcmp(z.c, z.ref, output_bytes(z)), "panel parity m=%d layout=%d/%d/%d",
          z.l.m, z.l.order, z.l.ta, z.l.tb);
}

static void test_panel_layouts(ozaki_metal_ctx_t *ctx, uint64_t *seed) {
    const z64 canary = {-999.25, 777.5};
    const ozaki_transpose_t ta[] = {OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_NO_TRANS, OZAKI_CONJ_TRANS};
    const ozaki_transpose_t tb[] = {OZAKI_NO_TRANS, OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_CONJ_TRANS};
    for (int col = 0; col < 2; ++col) {
        for (size_t t = 0; t < ARRAY_LEN(ta); ++t) {
            gemm_layout l = layout(310, 48, 40, col ? OZAKI_COL_MAJOR : OZAKI_ROW_MAJOR,
                                   ta[t], tb[t], 2, 3, 1);
            z_case z = z_alloc(l, HEAP);
            z_fill(z, seed, 0, canary);
            for (int general = 0; general < 2; ++general) {
                z64 alpha = general ? (z64){0.3, -0.7} : z_one;
                z64 beta = general ? (z64){-0.25, 0.5} : z_zero;
                ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_2M, 18);
                if (t == 3 && general) opt.scale_mode = OZAKI_SCALE_ACCU;
                ozaki_metal_zgemm_info_t full = {0}, panels = {0};
                check_panels(ctx, z, alpha, beta, opt, &full, &panels);
                verify_z_canary(z.c, l.c.outer, l.c.inner, l.c.ld, canary, "bounded panels");
                if (t != 0) continue;
                if (!col && general) {
                    z_prepared_b *pb = prepare_b(ctx, l, z.b, &opt);
                    if (pb) {
                        z_case prepared = z;
                        prepared.c = test_buffer(output_bytes(z), HEAP);
                        memcpy(prepared.c, z.initial, output_bytes(z));
                        ozaki_metal_zgemm_info_t info = {0};
                        ozaki_test_z_panel_limit(128);
                        int rc = run_prepared(ctx, prepared, alpha, beta, pb, &opt, &info);
                        CHECK(!rc && info.profile.panel_count == 3 && info.profile.slot_count == 1 &&
                              !memcmp(z.ref, prepared.c, output_bytes(z)), "prepared panels rc=%d", rc);
                        free(prepared.c);
                        ozaki_metal_prepared_b_zgemm_destroy(pb);
                    }
                }
                z_truth(z, alpha, beta);
                double err = max_scaled_error(z.c, z.ref, l.c.outer, l.c.inner, l.c.ld);
                CHECK(err <= 2e-15, "panel NN order=%d general=%d error=%g", l.order, general, err);
            }
            z_free(z);
        }
    }
}

static void test_panels(ozaki_metal_ctx_t *ctx) {
    uint64_t seed = 0x5741564533ULL;
    test_panel_layouts(ctx, &seed);
    /* Only the third (short) panel contains a nonfinite or imbalanced row. */
    enum { M = 310, N = 32, K = 32 };
    z_case z = z_alloc(row_nn(M, N, K), PAGE_ALIGNED);
    z_fill(z, &seed, 0, z_zero);
    memcpy(z.c, z.initial, output_bytes(z));
    ozaki_test_z_panel_limit(128);
    ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_2M, 18);
    double saved = z.a[M * K - 1].re;
    z.a[M * K - 1].re = NAN;
    check_rejected(ctx, z, z_one, z_zero, opt, NULL, "last panel A NaN");
    opt.backend = OZAKI_BACKEND_AUTO;
    opt.auto_min_flops = 1;
    ozaki_metal_zgemm_info_t info = {0};
    int rc = z_run(ctx, z, z_one, z_zero, z.c, &opt, &info);
    CHECK(!rc && info.fell_back_nonfinite == 1 && info.actual_backend != OZAKI_BACKEND_METAL,
          "last panel AUTO fallback rc=%d backend=%d", rc, info.actual_backend);
    z.a[M * K - 1].re = saved;
    memcpy(z.c, z.initial, output_bytes(z));
    z.c[M * N - 1].im = INFINITY;
    opt.backend = OZAKI_BACKEND_METAL;
    check_rejected(ctx, z, z_one, (z64){-0.25, 0.5}, opt, NULL, "last panel C Inf");

    z.initial[M * N - 1].im = z.c[M * N - 1].im = 0.25;
    for (int k = 0; k < K; ++k) {
        double re = 1 + 0.1 * k;
        z.a[(M - 1) * K + k] = (z64){re, 1e-12 * re};
    }
    z_truth(z, z_one, z_zero);
    opt.zgemm_algo = OZAKI_ZGEMM_ALGO_AUTO;
    rc = z_run(ctx, z, z_one, z_zero, z.c, &opt, &info);
    double err = max_scaled_error(z.c, z.ref, M, N, N);
    CHECK(!rc && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M && info.fell_back_imbalance == 1 &&
          err <= 1e-14, "last panel imbalance rc=%d algorithm=%d error=%g", rc, info.actual_zgemm_algo, err);
    z_free(z);

    /* Record split-stage timing and verify the workspace saving on five panels. */
    z = z_alloc(row_nn(640, 64, 64), HEAP);
    fill_operands(z, &seed);
    opt = z_options(OZAKI_ZGEMM_ALGO_2M, 18);
    opt.collect_timeline = OZAKI_METAL_TIMELINE_STAGES;
    ozaki_metal_stage_event_t ev_full[32] = {0}, ev_split[64] = {0};
    ozaki_metal_zgemm_info_t full = {.profile = {.events = ev_full, .event_capacity = ARRAY_LEN(ev_full)}};
    ozaki_metal_zgemm_info_t split = {.profile = {.events = ev_split, .event_capacity = ARRAY_LEN(ev_split)}};
    check_panels(ctx, z, z_one, z_zero, opt, &full, &split);
    CHECK(split.profile.event_count >= 17 && split.profile.gemm_wall_ms > 0 &&
          split.profile.workspace_bytes < full.profile.workspace_bytes, "panel events=%zu workspace=%llu vs %llu",
          split.profile.event_count, (unsigned long long)split.profile.workspace_bytes,
          (unsigned long long)full.profile.workspace_bytes);
    for (int k = 0; k < 64; ++k) z.a[639 * 64 + k] = (z64){0x1p-1040, 0x1p-1040};
    opt.collect_timeline = OZAKI_METAL_TIMELINE_OFF;
    ozaki_metal_zgemm_info_t amb_full = {0}, amb_split = {0};
    check_panels(ctx, z, z_one, z_zero, opt, &amb_full, &amb_split);
    ozaki_test_z_panel_limit(0);
    z_free(z);
}

static void test_4m_reuse(ozaki_metal_ctx_t *ctx) {
    const z64 alpha = {0.35, -0.65}, beta = {-0.4, 0.25}, canary = {-123.5, 456.25};
    const ozaki_transpose_t ta[] = {OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_CONJ_TRANS};
    const ozaki_transpose_t tb[] = {OZAKI_NO_TRANS, OZAKI_CONJ_TRANS, OZAKI_TRANS};
    const int svals[] = {14, 16, 18, 24};
    uint64_t seed = 0x5741564534ULL;
    enum { M = 37, N = 41, K = 35 };
    for (int i = 0; i < 6; ++i) {
        int t = i % 3, s = svals[i % 4];
        gemm_layout l = layout(M, N, K, i < 3 ? OZAKI_ROW_MAJOR : OZAKI_COL_MAJOR, ta[t], tb[t], 2, 3, 1);
        z_case z = z_alloc(l, HEAP);
        z_fill(z, &seed, 0, canary);
        ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_4M, s);
        memcpy(z.c, z.initial, output_bytes(z));
        memcpy(z.ref, z.initial, output_bytes(z));
        ozaki_metal_zgemm_info_t encoded = {0}, split = {0};
        ozaki_test_z_skip_preencode(0);
        int rc = z_run(ctx, z, alpha, beta, z.c, &opt, &encoded);
        ozaki_test_z_skip_preencode(1);
        int ref_rc = z_run(ctx, z, alpha, beta, z.ref, &opt, &split);
        CHECK(!rc && !ref_rc && encoded.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M &&
              encoded.profile.panel_count == 4 && !memcmp(z.c, z.ref, output_bytes(z)),
              "4M pre-encode order=%d t=%d s=%d rc=%d/%d", l.order, t, s, rc, ref_rc);

        /* Both dimensions pad to 64. Status, moduli and each of four
         * short shift vectors request at least 256 bytes. */
        const uint64_t temporary = sizeof(double) * (2 * K * (M + N) + 3 * M * N);
        const uint64_t staging = sizeof(z64) * (encoded.packed_a * M * K +
            encoded.packed_b * K * N + encoded.packed_c * M * N);
        const uint64_t planes = 4 * (s * 64 * 64 + 256);
        const uint64_t peak = temporary + staging + planes + s * M * N + 2 * 256;
        CHECK(encoded.profile.workspace_bytes == peak && encoded.profile.workspace_reserved_bytes &&
              split.profile.workspace_bytes < peak, "4M s=%d encoded=%llu expected=%llu split=%llu", s,
              (unsigned long long)encoded.profile.workspace_bytes, (unsigned long long)peak,
              (unsigned long long)split.profile.workspace_bytes);
        if (t == 0) {
            z_prepared_b *pb = prepare_b(ctx, l, z.b, &opt);
            if (pb) {
                ozaki_test_z_skip_preencode(0);
                ozaki_metal_zgemm_info_t info = {0};
                memcpy(z.c, z.initial, output_bytes(z));
                rc = run_prepared(ctx, z, alpha, beta, pb, &opt, &info);
                CHECK(!rc && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M &&
                      !memcmp(z.c, z.ref, output_bytes(z)), "prepared 4M order=%d rc=%d", l.order, rc);
                const uint64_t borrowed = 2 * sizeof(double) * K * N + planes / 2 +
                                          sizeof(z64) * encoded.packed_b * K * N;
                CHECK(info.profile.workspace_bytes == peak - borrowed,
                      "prepared B workspace=%llu expected=%llu",
                      (unsigned long long)info.profile.workspace_bytes, (unsigned long long)(peak - borrowed));
                ozaki_metal_prepared_b_zgemm_destroy(pb);
            }
        } else if (t == 1) {
            ozaki_test_z_skip_preencode(0);
            memcpy(z.c, z.initial, output_bytes(z));
            z.c[active_span(l.c) - 1].im = NAN;
            check_rejected(ctx, z, alpha, beta, opt, NULL, "4M vectorized check tail NaN");
        }
        z_free(z);
    }

    /* Partial swizzle band plus an odd tail in the vectorized add/negate. */
    z_case z = z_alloc(row_nn(137, 149, 131), HEAP);
    z_fill(z, &seed, 0, canary);
    memcpy(z.c, z.initial, output_bytes(z));
    memcpy(z.ref, z.initial, output_bytes(z));
    ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_4M, 16);
    ozaki_test_z_skip_preencode(0);
    CHECK(!z_run(ctx, z, alpha, beta, z.c, &opt, NULL), "4M odd tail pre-encoded");
    ozaki_test_z_skip_preencode(1);
    CHECK(!z_run(ctx, z, alpha, beta, z.ref, &opt, NULL), "4M odd tail split");
    ozaki_test_z_skip_preencode(0);
    CHECK(!memcmp(z.c, z.ref, output_bytes(z)), "4M odd swizzle parity");
    z_truth(z, alpha, beta);
    double err = max_scaled_error(z.c, z.ref, 137, 149, 149);
#ifdef OZAKI_HAVE_MPFR
    const double tolerance = 2e-15;
#else
    const double tolerance = 2e-14;
#endif
    CHECK(err <= tolerance, "4M odd swizzle error=%g tolerance=%g", err, tolerance);
    z_free(z);
}


static const char block_dim[] = "OZAKI_METAL_Z2M_LARGE_BLOCK_DIM";

static ozaki_metal_zgemm_info_t check_blocked(
    ozaki_metal_ctx_t *ctx, z_case z, z64 alpha, z64 beta, ozaki_metal_zgemm_options_t opt,
    const char *block, ozaki_metal_zgemm_info_t *full)
{
    memcpy(z.ref, z.initial, output_bytes(z));
    memcpy(z.c, z.initial, output_bytes(z));
    test_env(block_dim, NULL);
    int rc = z_run(ctx, z, alpha, beta, z.ref, &opt, full);
    CHECK(!rc, "unblocked reference %dx%dx%d rc=%d", z.l.m, z.l.n, z.l.k, rc);
    test_env(block_dim, block);
    ozaki_metal_zgemm_info_t info = {0};
    check_algorithm(ctx, z, alpha, beta, opt, &info);
    CHECK(!memcmp(z.ref, z.c, output_bytes(z)), "blocked parity %dx%dx%d order=%d trans=%d/%d block=%s",
          z.l.m, z.l.n, z.l.k, z.l.order, z.l.ta, z.l.tb, block);
    return info;
}

static void test_blocked_layouts(ozaki_metal_ctx_t *ctx, uint64_t *seed) {
    const z64 canary = {make_nan_canary(0xC1201), make_nan_canary(0xC1202)};
    const z64 betas[] = {{-0.0, -0.0}, {0, 0}, {-0.25, 0.5}};
    for (int i = 0; i < COMPLEX_LAYOUTS; ++i) {
        gemm_layout l = layout_at(i, COMPLEX_LAYOUTS, 260, 210, 230, 3, 5, 7);
        z_case z = z_alloc(l, HEAP);
        z_fill(z, seed, 0, canary);
        const z64 alpha = i % 2 ? (z64){0.3, -0.7} : z_one, beta = betas[i % 3];
        matrix_view c = l.c;
        if (!beta.re && !beta.im) poison_z_active(z.initial, c.outer, c.inner, c.ld, canary);
        ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_2M, i % 4 ? 18 : 15);
        if (i == 17) opt.scale_mode = OZAKI_SCALE_ACCU;
        ozaki_metal_zgemm_info_t full = {0};
        ozaki_metal_zgemm_info_t info = check_blocked(ctx, z, alpha, beta, opt, "128", &full);
        CHECK(info.profile.panel_rows == 128 && info.profile.panel_count == 6 &&
              info.profile.slot_count == 1, "3x2x2 layout=%d panels=%d rows=%d slots=%d",
              i, info.profile.panel_count, info.profile.panel_rows, info.profile.slot_count);
        verify_z_canary(z.c, c.outer, c.inner, c.ld, canary, "blocked 2M");
        z_free(z);
    }

    /* Multiple K blocks, left/right reuse with one K block, then K-only blocking. */
    const struct { int m, n, k, panels; } shapes[] = {
        {256, 256, 256, 4}, {384, 128, 128, 3}, {128, 384, 128, 3}, {128, 128, 384, 1}
    };
    for (size_t i = 0; i < ARRAY_LEN(shapes); ++i) {
        gemm_layout l = row_nn(shapes[i].m, shapes[i].n, shapes[i].k);
        z_case z = z_alloc(l, PAGE_ALIGNED);
        fill_operands(z, seed);
        ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_2M, 18);
        ozaki_metal_zgemm_info_t info = check_blocked(ctx, z, z_one, z_zero, opt, "128", NULL);
        CHECK(!info.packed_a && !info.packed_b && !info.packed_c &&
              info.profile.actual_scale_backend == OZAKI_METAL_GPU && info.profile.panel_count == shapes[i].panels,
              "NoCopy %dx%dx%d panels=%d packed=%d/%d/%d", l.m, l.n, l.k, info.profile.panel_count,
              info.packed_a, info.packed_b, info.packed_c);
        z_free(z);
    }
}

static z_case shifted(z_case z, size_t offset) {
    z.a += offset;
    z.b += offset;
    z.c += offset;
    return z;
}

static void test_late_tile(ozaki_metal_ctx_t *ctx, uint64_t *seed) {
    enum { N = 256, LAST = N * N - 1 };
    const z64 beta = {-0.25, 0.5};
    test_env(block_dim, "128");
    for (int off = 0; off <= 1; ++off) {
        z_case raw = z_buffers(row_nn(N, N, N), PAGE_ALIGNED, 1);
        z_case z = shifted(raw, off);
        z_fill(z, seed, 0, z_zero);
        memcpy(z.c, z.initial, output_bytes(z));
        ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_2M, 18);
        double a = z.a[LAST].re, b = z.b[LAST].im;
        z.a[LAST].re = NAN;
        check_rejected(ctx, z, z_one, beta, opt, NULL, "late A NaN");
        z.a[LAST].re = a;
        z.b[LAST].im = INFINITY;
        check_rejected(ctx, z, z_one, beta, opt, NULL, "late B Inf");
        z.b[LAST].im = b;
        z.c[LAST].re = NAN;
        check_rejected(ctx, z, z_one, beta, opt, NULL, "late C NaN");
        int rc = z_run(ctx, z, z_one, (z64){-0.0, -0.0}, z.c, &opt, NULL);
        CHECK(!rc && isfinite(z.c[LAST].re) && isfinite(z.c[LAST].im),
              "negative zero beta must ignore late C NaN offset=%d rc=%d", off, rc);

        /* β=1 catches an earlier tile already written before the fallback. */
        fill_z_canary(z.c, N, N, N, seed, 0, z_zero);
        memcpy(z.ref, z.c, output_bytes(z));
        for (int k = 0; k < N; ++k) z.a[250 * N + k].im *= 1e-12;
        opt.zgemm_algo = OZAKI_ZGEMM_ALGO_AUTO;
        ozaki_metal_zgemm_info_t info = {0};
        rc = z_run(ctx, z, z_one, z_one, z.c, &opt, &info);
        opt = z_options(OZAKI_ZGEMM_ALGO_4M, 16);
        int rc4 = z_run(ctx, z, z_one, z_one, z.ref, &opt, NULL);
        CHECK(!rc && !rc4 && info.actual_zgemm_algo == OZAKI_ZGEMM_ALGO_4M &&
              info.fell_back_imbalance == 1 && !memcmp(z.ref, z.c, output_bytes(z)),
              "late imbalance offset=%d rc=%d/%d algorithm=%d", off, rc, rc4, info.actual_zgemm_algo);
        z_free(raw);
    }
}

static void test_blocked_tails(ozaki_metal_ctx_t *ctx, uint64_t *seed) {
    ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_2M, 18);
    z_case z = z_alloc(row_nn(131, 197, 137), HEAP);
    fill_operands(z, seed);
    ozaki_metal_zgemm_info_t full = {0};
    ozaki_metal_zgemm_info_t info = check_blocked(ctx, z, z_one, z_zero, opt, "64", &full);
    CHECK(full.profile.panel_count == 1 && info.profile.panel_count == 12 &&
          info.profile.panel_rows == 64 && info.profile.slot_count == 1,
          "tail panels=%d/%d rows=%d slots=%d", full.profile.panel_count, info.profile.panel_count,
          info.profile.panel_rows, info.profile.slot_count);
    z_free(z);

    z = z_alloc(row_nn(65, 67, 1201), HEAP);
    z_fill(z, seed, 0, z_zero);
    info = check_blocked(ctx, z, (z64){0.3, -0.7}, (z64){-0.25, 0.5}, opt, "1152", NULL);
    /* The 49-entry tail pads to 64. Its safe-K count is independent of the full tile. */
    int kb = ozaki_metal_max_safe_k_block(ctx);
    int expected = kb > 0 ? (1 + 1151 / kb) + (1 + 63 / kb) : -1;
    CHECK(kb > 0 && info.profile.k_block_count == expected &&
          (kb != 1024 || info.profile.k_block_count == 3), "safe-K=%d k_block_count=%d expected=%d",
          kb, info.profile.k_block_count, expected);
    z_free(z);
}

static void test_blocked_timeline(ozaki_metal_ctx_t *ctx, uint64_t *seed) {
    const z64 beta = {0.5, 0};
    ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_2M, 18);
    opt.collect_timeline = OZAKI_METAL_TIMELINE_FUSED;
    z_case z = z_alloc(row_nn(256, 256, 256), PAGE_ALIGNED);
    z_fill(z, seed, 0, z_zero);
    memcpy(z.c, z.initial, output_bytes(z));
    test_env(block_dim, "128");
    ozaki_metal_stage_event_t events[32] = {0};
    ozaki_metal_zgemm_info_t info = {.profile = {.events = events, .event_capacity = ARRAY_LEN(events)}};
    check_algorithm(ctx, z, z_one, beta, opt, &info);
    CHECK(info.profile.actual_scale_backend == OZAKI_METAL_GPU && info.profile.event_count == 9 &&
          events[0].panel == -1 && events[0].slot == -1,
          "global GPU scaling and 8 panels expected, count=%zu", info.profile.event_count);
    for (int i = 0; i < 9; ++i) {
        int stage = i ? OZAKI_METAL_STAGE_GPU_PANEL : OZAKI_METAL_STAGE_SCALE;
        CHECK(events[i].stage == stage && events[i].source != OZAKI_METAL_TIME_CPU_WALL &&
              events[i].end_ms > events[i].start_ms, "event=%d stage=%d source=%d",
              i, events[i].stage, events[i].source);
    }
    z_free(z);

    /* Force truncation both with a host scale (257) and with a GPU scale (256). */
    const struct { int n, gpu_scale; size_t count; } cases[] = {{257, 0, 125}, {256, 1, 65}};
    for (size_t i = 0; i < ARRAY_LEN(cases); ++i) {
        int n = cases[i].n;
        z = z_alloc(row_nn(n, n, n), PAGE_ALIGNED);
        for (int j = 0; j < n * n; ++j) {
            z.a[j] = (z64){2, 0};
            z.b[j] = z_one;
            z.c[j] = (z64){3, 0};
        }
        if (!cases[i].gpu_scale) {
            memcpy(z.ref, z.c, output_bytes(z));
            test_env(block_dim, NULL);
            CHECK(!z_run(ctx, z, z_one, beta, z.ref, &opt, NULL), "unblocked timeline n=%d", n);
        }

        enum { CAP = 16, GUARD = 0x5A5A5A5A };
        ozaki_metal_stage_event_t short_events[CAP + 1] = {0};
        short_events[CAP].stage = GUARD;
        ozaki_metal_zgemm_info_t bounded = {.profile = {.events = short_events, .event_capacity = CAP}};
        test_env(block_dim, "64");
        check_algorithm(ctx, z, z_one, beta, opt, &bounded);
        CHECK(bounded.profile.event_capacity == CAP && bounded.profile.event_count == cases[i].count &&
              short_events[CAP].stage == GUARD, "n=%d bounded count=%zu capacity=%zu guard=%x",
              n, bounded.profile.event_count, bounded.profile.event_capacity, short_events[CAP].stage);
        if (cases[i].gpu_scale) {
            CHECK(bounded.profile.actual_scale_backend == OZAKI_METAL_GPU &&
                  short_events[0].stage == OZAKI_METAL_STAGE_SCALE &&
                  short_events[0].source != OZAKI_METAL_TIME_CPU_WALL, "n=%d missing GPU scale", n);
        } else {
            CHECK(!memcmp(z.ref, z.c, output_bytes(z)), "bounded timeline parity n=%d", n);
        }
        for (int j = cases[i].gpu_scale; j < CAP; ++j) {
            CHECK(short_events[j].stage == OZAKI_METAL_STAGE_GPU_PANEL,
                  "n=%d event=%d stage=%d", n, j, short_events[j].stage);
        }
        CHECK(z.c[0].re == 2 * n + 1.5 && z.c[0].im == 0.0,
              "timeline n=%d C[0]=(%g,%g)", n, z.c[0].re, z.c[0].im);
        z_free(z);
    }
}

static void test_blocked_workspace(ozaki_metal_ctx_t *ctx, uint64_t *seed) {
    enum { N = 256 };
    z_case raw = z_buffers(row_nn(N, N, N), PAGE_ALIGNED, 1);
    z_case z = shifted(raw, 1);
    fill_operands(z, seed);
    memset(z.c, 0, output_bytes(z));
    const uint64_t scratch = 2 * N * (N + sizeof(int32_t)) + N * N * sizeof(uint64_t);
    for (int blocked = 1; blocked >= 0; --blocked) {
        /* Force host scaling with a one-element offset. NT avoids FAST
         * column partials in the unblocked run, isolating the ACCU scratch. */
        test_env(block_dim, blocked ? "128" : NULL);
        z.l.tb = blocked ? OZAKI_NO_TRANS : OZAKI_TRANS;
        ozaki_metal_zgemm_options_t opt = z_options(OZAKI_ZGEMM_ALGO_2M, 18);
        ozaki_metal_zgemm_info_t fast = {0}, accu = {0};
        opt.scale_mode = OZAKI_SCALE_FAST;
        check_algorithm(ctx, z, z_one, z_zero, opt, &fast);
        opt.scale_mode = OZAKI_SCALE_ACCU;
        check_algorithm(ctx, z, z_one, z_zero, opt, &accu);
        CHECK(accu.profile.workspace_bytes == fast.profile.workspace_bytes + scratch,
              "blocked=%d ACCU workspace=%llu expected=%llu", blocked,
              (unsigned long long)accu.profile.workspace_bytes,
              (unsigned long long)(fast.profile.workspace_bytes + scratch));
    }
    z_free(raw);
}

static void test_blocked(ozaki_metal_ctx_t *ctx) {
    uint64_t seed = 0x3D2B10C2026ULL;
    char *saved = saved_env(block_dim);
    test_blocked_layouts(ctx, &seed);
    test_late_tile(ctx, &seed);
    test_blocked_tails(ctx, &seed);
    test_blocked_timeline(ctx, &seed);
    test_blocked_workspace(ctx, &seed);
    restore_env(block_dim, saved);
}

int main(void) {
    if (!ozaki_metal_is_available()) {
        fprintf(stderr, "Metal GPU not available\n");
        return 1;
    }
    char err[512] = {0};
    ozaki_metal_ctx_t *ctx = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err, sizeof(err));
    if (!ctx) {
        fprintf(stderr, "ozaki_metal_create failed: %s\n", err);
        return 1;
    }
    char dev_name[256] = {0};
    ozaki_metal_device_name(ctx, dev_name, sizeof(dev_name));
    printf("Metal ZGEMM on %s (max_safe_k_block=%d)\n", dev_name, ozaki_metal_max_safe_k_block(ctx));
    test_z2m_complex_alpha_single_rounding(ctx);
    test_layouts(ctx);
    test_hermitian(ctx);
    test_imbalance(ctx);
    test_edges(ctx);
    test_intermediate_overflow(ctx);
    test_prepared(ctx);
    test_shader_path();
    test_forced_backend(ctx);
    test_2m_specializations(ctx);
    test_lazy_preparation(ctx);
    test_close_exponents(ctx);
    test_panels(ctx);
    test_4m_reuse(ctx);
    test_blocked(ctx);
    ozaki_metal_destroy(ctx);
    printf("Metal ZGEMM: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures != 0;
}
