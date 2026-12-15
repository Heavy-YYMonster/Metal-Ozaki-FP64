#define _DARWIN_C_SOURCE
#include "ozaki.h"
#include "oracle/ozaki_oracle.h"
#include "ozaki_cpu_blas.h"
#include "ozaki_metal.h"
#include "ozaki_zgemm.h"
#include "../../csrc/metal/ozaki_metal_internal.h"

#ifdef OZAKI_ENABLE_TEST_HOOKS
extern void ozaki_test_batch_limits(int tile, int workspace_mb, int cache_mb);
extern void ozaki_metal_set_fail_blocked_cb_after_for_test(int n);
extern void ozaki_metal_zgemm_set_fail_blocked_cb_after_for_test(int n);
#endif

#include "ozaki_gemm_test.h"
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>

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

static void fill_rand_doubles(double *buf, size_t count, uint64_t seed, double scale) {
    uint64_t rng = seed;
    for (size_t i = 0; i < count; ++i) {
        buf[i] = rand_unit(&rng) * scale;
    }
}

/* Test-owned buffers. Aligned B may end exactly at its last active element. */
typedef struct {
    gemm_layout l;
    double *a, *b, *c, *ref;
} d_case;

static d_case d_buffers(gemm_layout l, storage_kind storage, size_t b_count, size_t extra) {
    return (d_case){
        l,
        test_buffer(sizeof(double) * (elements(l.a) + extra), storage),
        test_buffer(sizeof(double) * (b_count + extra), storage),
        test_buffer(sizeof(double) * (elements(l.c) + extra), storage),
        test_buffer(sizeof(double) * (elements(l.c) + extra), storage)
    };
}

static d_case d_alloc(gemm_layout l, storage_kind storage) {
    return d_buffers(l, storage, elements(l.b), 0);
}

/* An unaligned view borrows all four buffers from its owning fixture. */
static d_case shifted(d_case d) {
    return (d_case){d.l, d.a + 1, d.b + 1, d.c + 1, d.ref + 1};
}

static void d_free(d_case d) {
    free(d.a);
    free(d.b);
    free(d.c);
    free(d.ref);
}

static ozaki_metal_gemm_options_t metal_options(int s) {
    ozaki_metal_gemm_options_t opt;
    ozaki_metal_gemm_options_init(&opt);
    opt.backend = OZAKI_BACKEND_METAL;
    opt.s = s;
    return opt;
}

static int d_run(ozaki_metal_ctx_t *ctx, d_case d, double alpha, double beta, double *out,
                 const ozaki_metal_gemm_options_t *opt, ozaki_metal_gemm_info_t *info) {
    gemm_layout l = d.l;
    return ozaki_metal_dgemm_blas(ctx, l.order, l.ta, l.tb, l.m, l.n, l.k,
                                  alpha, d.a, l.a.ld, d.b, l.b.ld, beta, out, l.c.ld, opt, info);
}

static void d_reference(d_case d, double alpha, double beta, ozaki_metal_gemm_options_t opt) {
    gemm_layout l = d.l;
    int rc = ozaki_dgemm_blas_ref(l.order, l.ta, l.tb, l.m, l.n, l.k, alpha,
                                   d.a, l.a.ld, d.b, l.b.ld, beta, d.ref, l.c.ld,
                                   opt.s, opt.scale_mode, opt.crt_mode, OZAKI_ENCODE_U32_BITOPS, 0);
    CHECK(rc == 0, "C11 reference %dx%dx%d s=%d rc=%d", l.m, l.n, l.k, opt.s, rc);
}

static void fill_matrix(double *buf, matrix_view v, uint64_t *rng, double canary) {
    for (int r = 0; r < v.outer; ++r)
        for (int j = 0; j < v.ld; ++j)
            buf[(size_t)r * v.ld + j] = j < v.inner ? rand_unit(rng) : canary;
}

static void d_fill(d_case d, uint64_t *rng, double canary) {
    fill_matrix(d.a, d.l.a, rng, canary);
    fill_matrix(d.b, d.l.b, rng, canary);
    fill_matrix(d.c, d.l.c, rng, canary);
}

/* Compare the padding independently. A common overrun must also fail. */
static int d_equal(const double *got, const double *ref, matrix_view v, double canary) {
    if (v.inner == v.ld && !memcmp(got, ref, elements(v) * sizeof(double))) return 1;
    for (int r = 0; r < v.outer; ++r) {
        for (int j = 0; j < v.ld; ++j) {
            const size_t i = (size_t)r * v.ld + j;
            double expected = j < v.inner ? ref[i] : canary;
            if (f64_bits(got[i]) != f64_bits(expected)) {
                fprintf(stderr, "%s (%d,%d) got=0x%016llx expected=0x%016llx\n",
                        j < v.inner ? "mismatch" : "padding", r, j,
                        (unsigned long long)f64_bits(got[i]), (unsigned long long)f64_bits(expected));
                return 0;
            }
        }
    }
    return 1;
}

static void check_no_copy(ozaki_metal_gemm_info_t info) {
    CHECK(info.packed_a == 0 && info.packed_b == 0 && info.packed_c == 0,
          "NoCopy packed=%d/%d/%d", info.packed_a, info.packed_b, info.packed_c);
}

static void check_reference(ozaki_metal_ctx_t *ctx, d_case d, double alpha, double beta,
                            ozaki_metal_gemm_options_t opt, double canary,
                            ozaki_metal_gemm_info_t *info) {
    gemm_layout l = d.l;
    memcpy(d.ref, d.c, elements(l.c) * sizeof(double));
    int rc = d_run(ctx, d, alpha, beta, d.c, &opt, info);
    d_reference(d, alpha, beta, opt);
    CHECK(rc == 0 && d_equal(d.c, d.ref, l.c, canary),
          "%dx%dx%d (%d,%d,%d) s=%d alpha=%g beta=%g scale=%d crt=%d encode=%d rc=%d",
          l.m, l.n, l.k, l.order, l.ta, l.tb, opt.s, alpha, beta,
          opt.scale_mode, opt.crt_mode, opt.encode_backend, rc);
}

static void test_options(ozaki_metal_ctx_t *ctx) {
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
    ozaki_metal_gemm_info_t info = {0};

    const struct {
        const char *name;
        ozaki_order_t order;
        ozaki_transpose_t ta, tb;
        int m, lda;
    } invalid[] = {
        {"order", 99, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 2, 2},
        {"trans_a", OZAKI_ROW_MAJOR, 99, OZAKI_NO_TRANS, 2, 2},
        {"trans_b", OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, 99, 2, 2},
        {"negative m", OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, -1, 2},
        {"small lda", OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 2, 1}
    };
    for (size_t i = 0; i < ARRAY_LEN(invalid); ++i) {
        CHECK(ozaki_metal_dgemm_blas(ctx, invalid[i].order, invalid[i].ta, invalid[i].tb,
                                     invalid[i].m, 2, 2, 1, a, invalid[i].lda, b, 2,
                                     0, c, 2, &opt, &info) == -1, "invalid %s", invalid[i].name);
    }
    CHECK(ozaki_metal_dgemm_blas(NULL, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, &opt, &info) == -1,
          "NULL ctx rejected");
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 0, 2, 2, 1.0, NULL, 1, NULL, 2, 0.0, NULL, 2, &opt, &info) == -1,
          "small lda rejected even when M==0 (req_lda=K=2)");
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 0, 0, 0, 1.0, NULL, 0, NULL, 1, 0.0, NULL, 1, &opt, &info) == -1,
          "lda==0 rejected even when M=N=K=0 (req_lda=1)");

    ozaki_metal_gemm_options_t bad = opt;
    const struct {
        const char *name;
        int *field, value;
    } bad_fields[] = {
        {"s", &bad.s, -1},
        {"s", &bad.s, 25},
        {"scale mode", &bad.scale_mode, 2},
        {"CRT mode", &bad.crt_mode, 5},
        {"backend", &bad.backend, 5},
        {"CPU fallback", &bad.cpu_fallback_backend, OZAKI_BACKEND_METAL},
        {"schedule with zero panel rows", &bad.schedule, OZAKI_METAL_SERIAL_PANELS},
        {"panel rows", &bad.panel_rows, -4},
        {"swizzle", &bad.tile_swizzle_log2, 5},
        {"swizzle", &bad.tile_swizzle_log2, -1},
        {"K block", &bad.k_block_size, -1}
    };
    for (size_t i = 0; i < ARRAY_LEN(bad_fields); ++i) {
        bad = opt;
        *bad_fields[i].field = bad_fields[i].value;
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     2, 2, 2, 1, a, 2, b, 2, 0, c, 2, &bad, &info) == -1,
              "invalid %s=%d", bad_fields[i].name, bad_fields[i].value);
    }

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
    int tile_m = 0, tile_n = 0, simdgroups = 0;
    ozaki_metal_active_tile(ctx, &tile_m, &tile_n, &simdgroups);
    CHECK(tile_m > 0 && tile_n > 0 && simdgroups > 0 && tile_m == info.profile.tile_m &&
          tile_n == info.profile.tile_n && simdgroups == info.profile.tile_simdgroups,
          "active tile %dx%d/%d disagrees with DGEMM profile %dx%d/%d",
          tile_m, tile_n, simdgroups, info.profile.tile_m,
          info.profile.tile_n, info.profile.tile_simdgroups);

    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 2, 2, 2, 1.0, a, 2, b, 2, 0.0, c, 2, NULL, &info) == 0,
          "NULL options succeeds");
}

static void test_layouts(ozaki_metal_ctx_t *ctx) {
    const int shapes[][3] = {{1,1,1}, {1,5,3}, {5,1,3}, {3,5,1}, {17,23,29}, {37,53,71}};
    const double alpha[] = {1.0, -1.5, 0.1}, beta[] = {0.0, 0.35, -1.0};
    const double canary = bits_f64(0x7ff8000012345678ULL);
    uint64_t rng = 0x4201020304050607ULL;
    ozaki_metal_gemm_options_t opt = metal_options(14);
    for (size_t i = 0; i < ARRAY_LEN(shapes); ++i) {
        for (int j = 0; j < REAL_LAYOUTS; ++j) {
            gemm_layout l = layout_at(j, REAL_LAYOUTS, shapes[i][0], shapes[i][1], shapes[i][2],
                                      i ? 7 : 0, i ? 11 : 0, i ? 13 : 0);
            d_case d = d_alloc(l, HEAP);
            d_fill(d, &rng, canary);
            ozaki_metal_gemm_info_t info = {0};
            check_reference(ctx, d, alpha[i % 3], beta[i % 3], opt, canary, &info);
            CHECK(info.actual_backend == OZAKI_BACKEND_METAL && info.actual_s == 14 &&
                  info.precision_semantics == OZAKI_PRECISION_EMULATED_INT8,
                  "Metal INT8 s=14 layout=%d shape=%zu", j, i);
            d_free(d);
        }
    }

    if ((64 * 64 * sizeof(double)) % get_page_size() == 0) {
        gemm_layout l = layout(64, 64, 64, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS, 0, 0, 0);
        d_case d = d_alloc(l, PAGE_ALIGNED);
        d_fill(d, &rng, canary);
        ozaki_metal_gemm_info_t info = {0};
        check_reference(ctx, d, -1, 1, opt, canary, &info);
        check_no_copy(info);
        d_free(d);
    }
}

static void test_rounding(ozaki_metal_ctx_t *ctx) {
    const double alphas[] = {0.0, -0.0, 1.0, -1.0, 0.5, -2.0, 1.5, 0.1, -0.375, 1e-300, 1e300, DBL_MIN};
    const double betas[]  = {0.0, -0.0, 1.0, -1.0, 0.25, 0.1, -3.5};
    uint64_t rng = 0x1122334455667788ULL;
    d_case d = d_alloc(row_nn(13, 11, 19), HEAP);
    d_fill(d, &rng, NAN);
    double initial[13 * 11];
    memcpy(initial, d.c, sizeof(initial));
    for (size_t i = 0; i < ARRAY_LEN(alphas); ++i) {
        for (size_t j = 0; j < ARRAY_LEN(betas); ++j) {
            memcpy(d.c, initial, sizeof(initial));
            check_reference(ctx, d, alphas[i], betas[j], metal_options(14), NAN, NULL);
        }
    }
    for (size_t i = 0; i < elements(d.l.c); ++i)
        d.c[i] = i % 3 == 0 ? NAN : (i % 3 == 1 ? INFINITY : -INFINITY);
    check_reference(ctx, d, 1.5, 0, metal_options(14), NAN, NULL);
    d_free(d);

    /* Non-vacuous single-vs-double rounding discriminator:
     * A = [[2^27 + 2]], B = [[2^27 + 1]], alpha = 1.5, beta = 0.0
     * Exact Q = 2^54 + 3*2^27 + 2 -> RNE(1.5*Q) = 0x4358000009000001
     * Double-rounded RNE(1.5*RNE(Q)) = 0x4358000009000000 (differs in LSB!) */
    const double a_disc = (double)((1ULL << 27) + 2ULL);
    const double b_disc = (double)((1ULL << 27) + 1ULL);
    const uint64_t expected_single = 0x4358000009000001ULL;
    const uint64_t expected_double = 0x4358000009000000ULL;
    CHECK(f64_bits(1.5 * (a_disc * b_disc)) == expected_double, "sanity check double-rounded value");
    /* Distinguish exact cancellation (+0) and signed underflow (-0). */
    struct {
        int s, k;
        double alpha, a[2], b[2], initial;
        uint64_t expected;
    } cases[] = {
        {10, 1, 1.5, {a_disc}, {b_disc}, 0, expected_single},
        {14, 1, 1.5, {a_disc}, {b_disc}, 0, expected_single},
        {16, 1, 1.5, {a_disc}, {b_disc}, 0, expected_single},
        {14, 2, -1, {1, -1}, {1, 1}, -1, 0},
        {14, 1, -1, {0x1p-600}, {0x1p-600}, 1, 0x8000000000000000ULL}
    };
    for (size_t i = 0; i < ARRAY_LEN(cases); ++i) {
        double actual = cases[i].initial, ref;
        d_case scalar = {row_nn(1, 1, cases[i].k), cases[i].a, cases[i].b, &actual, &ref};
        check_reference(ctx, scalar, cases[i].alpha, 0, metal_options(cases[i].s), NAN, NULL);
        CHECK(f64_bits(actual) == cases[i].expected && f64_bits(ref) == cases[i].expected,
              "rounding case=%zu GPU=%a C11=%a expected=%a", i, actual, ref, bits_f64(cases[i].expected));
    }
}

static void test_schedules(ozaki_metal_ctx_t *ctx) {
    uint64_t rng = 0xabcdef0123456789ULL;
    const double canary = bits_f64(0x7ff80000deadbeefULL);
    d_case sw = d_alloc(row_nn(131, 165, 67), HEAP);  /* Partial rightmost bands */
    d_fill(sw, &rng, canary);
    size_t bytes = elements(sw.l.c) * sizeof(double);
    double *initial = test_buffer(bytes, HEAP);
    memcpy(initial, sw.c, bytes);
    ozaki_metal_gemm_options_t opt = metal_options(14);
    for (int i = 0; i <= 4; ++i) {
        opt.tile_swizzle_log2 = i;
        memcpy(sw.c, initial, bytes);
        CHECK(d_run(ctx, sw, -1.25, 0.5, sw.c, &opt, NULL) == 0, "swizzle=%d", i);
        if (i == 0) memcpy(sw.ref, sw.c, bytes);
        else CHECK(!memcmp(sw.ref, sw.c, bytes), "swizzle=%d vs swizzle=0", i);
    }
    free(initial);
    d_free(sw);

    const int schedules[] = {OZAKI_METAL_SERIAL_PANELS, OZAKI_METAL_DOUBLE_BUFFER};
    const double betas[] = {0, 0.7};
    for (int col = 0; col < 2; ++col) {
        gemm_layout l = layout(47, 39, 33, col ? OZAKI_COL_MAJOR : OZAKI_ROW_MAJOR,
                               OZAKI_NO_TRANS, OZAKI_TRANS, 5, 7, 9);
        d_case d = d_alloc(l, HEAP);
        d_fill(d, &rng, canary);
        bytes = elements(l.c) * sizeof(double);
        initial = test_buffer(bytes, HEAP);
        memcpy(initial, d.c, bytes);
        for (size_t i = 0; i < ARRAY_LEN(betas); ++i) {
            memcpy(d.ref, initial, bytes);
            d_reference(d, 1.3, betas[i], metal_options(16));
            for (int sc = 0; sc < 2; ++sc) {
                for (int scale = 0; scale < 2; ++scale) {
                    opt = metal_options(16);
                    opt.schedule = schedules[sc];
                    opt.panel_rows = 11;
                    opt.scale_backend = scale;
                    opt.collect_timeline = sc && scale ? OZAKI_METAL_TIMELINE_STAGES : OZAKI_METAL_TIMELINE_FUSED;
                    ozaki_metal_stage_event_t ev[64];
                    ozaki_metal_gemm_info_t info = {.profile = {.events = ev, .event_capacity = ARRAY_LEN(ev)}};
                    memcpy(d.c, initial, bytes);
                    int rc = d_run(ctx, d, 1.3, betas[i], d.c, &opt, &info);
                    CHECK(rc == 0 && d_equal(d.c, d.ref, l.c, canary),
                          "panel order=%d schedule=%d scale=%d beta=%g rc=%d",
                          l.order, opt.schedule, scale, betas[i], rc);
                    CHECK(info.profile.panel_count == 5, "panels=%d", info.profile.panel_count);
                    CHECK(info.profile.slot_count == sc + 1, "slots=%d", info.profile.slot_count);
                    CHECK(info.profile.event_count > 0, "timeline events recorded");
                }
            }
        }
        free(initial);
        d_free(d);
    }

    d_case modes = d_alloc(layout(19, 17, 23, OZAKI_COL_MAJOR, OZAKI_TRANS, OZAKI_NO_TRANS, 0, 0, 0), HEAP);
    d_fill(modes, &rng, canary);
    double c0[19 * 17];
    memcpy(c0, modes.c, sizeof(c0));
    ozaki_metal_gemm_info_t info = {0};
    for (int sm = 0; sm < 2; ++sm) {
        for (int cm = 0; cm < 2; ++cm) {
            for (int enc = 0; enc < 2; ++enc) {
                opt = metal_options(cm ? 16 : 14);
                opt.scale_mode = sm ? OZAKI_SCALE_ACCU : OZAKI_SCALE_FAST;
                opt.crt_mode = cm ? OZAKI_CRT_LIMB16 : OZAKI_CRT_EXACT_INT;
                opt.encode_backend = enc;
                memcpy(modes.c, c0, sizeof(c0));
                check_reference(ctx, modes, -0.75, 0.25, opt, canary, &info);
            }
        }
    }
    d_free(modes);

    d_case tail = d_alloc(row_nn(9, 11, 1025), HEAP);
    d_fill(tail, &rng, canary);
    for (size_t i = 0; i < elements(tail.l.a); ++i) tail.a[i] *= 0.25;
    for (size_t i = 0; i < elements(tail.l.b); ++i) tail.b[i] *= 0.25;
    opt = metal_options(14);
    opt.tile_swizzle_log2 = 2;
    check_reference(ctx, tail, -1.5, 0.25, opt, canary, &info);
    CHECK(info.profile.k_block_count >= 1, "K=1025 blocks=%d", info.profile.k_block_count);
    d_free(tail);
}

static void check_rejected(ozaki_metal_ctx_t *ctx, d_case d, double alpha, double beta,
                           ozaki_metal_gemm_options_t opt, ozaki_metal_gemm_info_t *info,
                           const char *label) {
    const size_t bytes = elements(d.l.c) * sizeof(double);
    memcpy(d.ref, d.c, bytes);
    int rc = d_run(ctx, d, alpha, beta, d.c, &opt, info);
    CHECK(rc == -1 && !memcmp(d.c, d.ref, bytes),
          "%s expected -1 and unchanged C (%dx%dx%d alpha=%g beta=%g s=%d rc=%d)",
          label, d.l.m, d.l.n, d.l.k, alpha, beta, opt.s, rc);
}

static void test_empty_products(ozaki_metal_ctx_t *ctx) {
    ozaki_metal_gemm_options_t opt_metal = metal_options(16);
    ozaki_metal_gemm_options_t opt_auto = opt_metal;
    opt_auto.backend = OZAKI_BACKEND_AUTO;
    opt_auto.auto_min_flops = 1; /* Force AUTO onto Metal so non-finite triggers fallback */

    ozaki_metal_gemm_info_t info = {0};
    /* M==0 || N==0 with NULL pointers */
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

    /* K=0 with NaN in C or alpha still participates in nonfinite dispatch. */
    for (int i = 0; i < 2; ++i) {
        double c[4] = {1, i ? 2 : NAN, 3, 4}, saved[4];
        double alpha = i ? NAN : 1, beta = i ? 3 : 2;
        d_case d = {row_nn(2, 2, 0), NULL, NULL, c, saved};
        d.l.a.ld = 1;
        check_rejected(ctx, d, alpha, beta, opt_metal, &info, "K=0 nonfinite");
        int rc = d_run(ctx, d, alpha, beta, c, &opt_auto, &info);
        CHECK(rc == 0 && info.fell_back_nonfinite == 1 && c[0] == beta && (i || isnan(c[1])),
              "K=0 nonfinite AUTO fallback alpha=%g beta=%g", alpha, beta);
    }
}

static void test_aliasing(ozaki_metal_ctx_t *ctx) {
    ozaki_metal_gemm_options_t opt_metal = metal_options(16);
    double buf[64];
    for (int i = 0; i < 64; i++) buf[i] = (double)(i + 1) * 0.25;
    double saved[64];
    memcpy(saved, buf, sizeof(buf));
    /* C aliases A, B, part of both, or straddles active rows with different ld. */
    const struct {
        ozaki_transpose_t ta;
        int m, n, k, lda, ldb, ldc, b_offset, c_offset;
    } cases[] = {
        {OZAKI_NO_TRANS, 4, 4, 4, 4, 4, 4, 16, 0},
        {OZAKI_NO_TRANS, 4, 4, 4, 4, 4, 4, 16, 16},
        {OZAKI_NO_TRANS, 4, 4, 4, 4, 4, 4, 20, 10},
        {OZAKI_NO_TRANS, 3, 2, 2, 8, 2, 6, 40, 2},
        {OZAKI_TRANS, 4, 1, 2, 10, 1, 3, 40, 5}
    };
    for (size_t i = 0; i < ARRAY_LEN(cases); ++i) {
        int rc = ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, cases[i].ta, OZAKI_NO_TRANS,
            cases[i].m, cases[i].n, cases[i].k, 1, buf, cases[i].lda, buf + cases[i].b_offset,
            cases[i].ldb, 0, buf + cases[i].c_offset, cases[i].ldc, &opt_metal, NULL);
        CHECK(rc == -1 && !memcmp(buf, saved, sizeof(buf)), "alias case=%zu rc=%d", i, rc);
    }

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

    /* Disjoint A={0,8}, C={2,6} and interleaved A={0,4}, C={1,5}. */
    for (int i = 0; i < 2; ++i) {
        double ac[10], expected[10];
        const int lda = i ? 4 : 8, offset = i ? 1 : 2;
        const double b = i ? 2 : 3;
        for (int j = 0; j < 10; ++j) ac[j] = i ? -42 : -99;
        ac[0] = i ? 5 : 2;
        ac[lda] = i ? 9 : 4;
        memcpy(expected, ac, sizeof(ac));
        expected[offset] = ac[0] * b;
        expected[offset + 4] = ac[lda] * b;
        int rc = ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                        2, 1, 1, 1, ac, lda, &b, 1, 0, ac + offset, 4, &opt_metal, NULL);
        CHECK(rc == 0 && !memcmp(ac, expected, sizeof(ac)), "disjoint strided lda=%d rc=%d", lda, rc);
    }
}

static void test_nonfinite(ozaki_metal_ctx_t *ctx) {
    test_env("OZAKI_BACKEND", NULL);
    test_env("OZAKI_AUTO_FALLBACK_CPU", NULL);
    const int cpu = ozaki_cpu_resolve_auto_backend(0);
    const double bad[] = {NAN, INFINITY, -INFINITY};
    const char *labels[] = {"A", "B", "C", "alpha", "beta"};
    d_case d = d_alloc(row_nn(8, 8, 8), HEAP);
    ozaki_metal_gemm_info_t info = {0};
    for (int mode = 0; mode < 2; ++mode) {
        for (int backend = 0; backend < 2; ++backend) {
            for (size_t i = 0; i < ARRAY_LEN(labels); ++i) {
                for (int j = 0; j < 64; ++j) {
                    d.a[j] = 1.0 + 0.01 * j;
                    d.b[j] = 2.0 - 0.01 * j;
                    d.c[j] = 3.0 + 0.02 * j;
                }
                double alpha = 1.5, beta = 0.5;
                double *targets[] = {d.a + 37, d.b + 41, d.c + 29, &alpha, &beta};
                *targets[i] = bad[(i + mode + backend) % ARRAY_LEN(bad)];
                ozaki_metal_gemm_options_t opt = metal_options(16);
                opt.scale_mode = mode;
                opt.scale_backend = backend;
                check_rejected(ctx, d, alpha, beta, opt, &info, labels[i]);
                opt.backend = OZAKI_BACKEND_AUTO;
                opt.auto_min_flops = 1;
                int rc = d_run(ctx, d, alpha, beta, d.c, &opt, &info);
                CHECK(rc == 0 && info.fell_back_nonfinite == 1 && info.actual_backend == cpu &&
                      info.precision_semantics == OZAKI_PRECISION_NATIVE_FP64,
                      "nonfinite %s scale=%d backend=%d AUTO rc=%d cpu=%d", labels[i], mode, backend, rc, cpu);
                int finite = 0;
                while (finite < 64 && isfinite(d.c[finite])) ++finite;
                CHECK(finite < 64, "nonfinite %s propagated NaN/Inf", labels[i]);
            }
        }
    }
    ozaki_metal_gemm_options_t opt = metal_options(16);
    for (int i = 0; i < 64; ++i) d.c[i] = 3.0 + 0.02 * i;
    CHECK(d_run(ctx, d, 1, 0, d.c, &opt, &info) == 0, "context reusable after nonfinite errors");
    d_free(d);
}

static void test_cpu_dispatch(ozaki_metal_ctx_t *ctx) {
    const int automatic = OZAKI_BACKEND_AUTO, metal = OZAKI_BACKEND_METAL;
    const int neon = OZAKI_BACKEND_CPU_NEON, accel = OZAKI_BACKEND_ACCELERATE;
    const int blas = OZAKI_BACKEND_OPENBLAS;
    test_env("OZAKI_BACKEND", NULL);
    test_env("OZAKI_AUTO_FALLBACK_CPU", NULL);
    test_env("OZAKI_AUTO_MIN_FLOPS", NULL);
    test_env("OZAKI_TILE_SWIZZLE_LOG2", NULL);
    const int cpu = ozaki_cpu_resolve_auto_backend(0);
    CHECK(cpu == blas || cpu == accel || cpu == neon, "resolved CPU backend=%d", cpu);
    const int have_accel = ozaki_cpu_accelerate_available();
    const int have_blas = ozaki_cpu_openblas_available();
    const uint64_t flops = 2 * 16 * 16 * 16;
    d_case d = d_alloc(row_nn(16, 16, 16), HEAP);
    uint64_t rng = 0x55aa55aa12345678ULL;
    for (int i = 0; i < 256; ++i) {
        d.a[i] = rand_unit(&rng);
        d.b[i] = rand_unit(&rng);
    }

    /* Each row sets the entire environment, so no case inherits its predecessor. */
    const struct {
        int request, fallback;
        uint64_t threshold;
        const char *backend, *fallback_env, *min_flops, *swizzle;
        int expected;
    } cases[] = {
        {neon, 0, 0, NULL, NULL, NULL, NULL, neon},
        {accel, 0, 0, NULL, NULL, NULL, NULL, accel},
        {blas, 0, 0, NULL, NULL, NULL, NULL, have_blas ? blas : -1},
        {automatic, 0, 0, NULL, NULL, NULL, NULL, cpu},
        {automatic, 0, flops, NULL, NULL, NULL, NULL, metal},
        {automatic, 0, flops + 1, NULL, NULL, NULL, NULL, cpu},
        {automatic, 0, 0, "metal", NULL, NULL, NULL, metal},
        {neon, 0, 0, "metal", NULL, NULL, NULL, neon},
        {automatic, 0, 0, NULL, NULL, "1", "2", metal},
        {metal, 0, 0, NULL, NULL, NULL, "0", metal},
        {metal, 0, 0, NULL, NULL, NULL, "9", -1},
        {neon, 0, 0, NULL, NULL, NULL, "9", neon},
        {automatic, 0, 0, NULL, "cpu_neon", NULL, NULL, neon},
        {automatic, 0, 0, NULL, "accelerate", NULL, NULL, accel},
        {automatic, neon, 0, NULL, "accelerate", NULL, NULL, neon},
        {automatic, 0, 0, NULL, "openblas", NULL, NULL, blas},
        {automatic, 0, 0, NULL, "bogus_backend", NULL, NULL, -1},
        {automatic, 0, 0, NULL, "auto", NULL, NULL, -1}
    };
    for (size_t i = 0; i < ARRAY_LEN(cases); ++i) {
        int expected = cases[i].expected;
        if ((expected == accel && !have_accel) || (expected == blas && !have_blas)) continue;
        test_env("OZAKI_BACKEND", cases[i].backend);
        test_env("OZAKI_AUTO_FALLBACK_CPU", cases[i].fallback_env);
        test_env("OZAKI_AUTO_MIN_FLOPS", cases[i].min_flops);
        test_env("OZAKI_TILE_SWIZZLE_LOG2", cases[i].swizzle);
        ozaki_metal_gemm_options_t opt;
        ozaki_metal_gemm_options_init(&opt);
        opt.backend = cases[i].request;
        opt.cpu_fallback_backend = cases[i].fallback;
        opt.auto_min_flops = cases[i].threshold;
        ozaki_metal_gemm_info_t info = {0};
        // A backend that forgets to write C must not inherit the last answer.
        for (int j = 0; j < 256; ++j) d.c[j] = NAN;
        int rc = d_run(ctx, d, 1.25, 0, d.c, &opt, &info);
        if (expected < 0) {
            CHECK(rc == -1, "dispatch case=%zu expected rejection rc=%d", i, rc);
            continue;
        }
        int semantics = expected == metal ? OZAKI_PRECISION_EMULATED_INT8 : OZAKI_PRECISION_NATIVE_FP64;
        CHECK(rc == 0 && info.actual_backend == expected && info.precision_semantics == semantics &&
              info.actual_s == (expected == metal ? 16 : 0), "dispatch case=%zu rc=%d backend=%d expected=%d",
              i, rc, info.actual_backend, expected);
        if (i == 0) memcpy(d.ref, d.c, 256 * sizeof(double));
        for (int j = 0; j < 256; ++j) {
            if (fabs(d.c[j] - d.ref[j]) < 1e-12) continue;
            CHECK(0, "backend=%d C[%d]=%a NEON=%a", expected, j, d.c[j], d.ref[j]);
            break;
        }
    }
    d_free(d);
    test_env("OZAKI_AUTO_FALLBACK_CPU", NULL);

    /* Zero-product AUTO scaling still resolves the requested CPU backend. */
    const struct {
        int k;
        double alpha, beta;
        const char *environment;
        int fallback, expected;
    } scaling[] = {
        {0, 2.5, -2, NULL, 0, cpu},
        {5, 0, 0, NULL, 0, cpu},
        {0, 1, 3, "cpu_neon", 0, neon},
        {5, 0, 2, NULL, accel, accel},
        {0, 1, -0.5, NULL, blas, have_blas ? blas : -1}
    };
    for (size_t i = 0; i < ARRAY_LEN(scaling); ++i) {
        if (scaling[i].fallback == accel && !have_accel) continue;
        test_env("OZAKI_AUTO_FALLBACK_CPU", scaling[i].environment);
        ozaki_metal_gemm_options_t opt;
        ozaki_metal_gemm_options_init(&opt);
        opt.cpu_fallback_backend = scaling[i].fallback;
        ozaki_metal_gemm_info_t info = {0};
        const double nan = bits_f64(0x7ff8000011223344ULL);
        double c[24], expected[24];
        const int k = scaling[i].k;
        const double beta = scaling[i].beta;
        for (int j = 0; j < 24; ++j) {
            c[j] = j % 6 < 4 ? (beta ? (j / 6 * 4 + j % 6 + 1) : NAN) : nan;
            expected[j] = j % 6 < 4 && scaling[i].expected >= 0 ? (beta ? c[j] * beta : 0) : c[j];
        }
        int rc = ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            4, 4, k, scaling[i].alpha, NULL, k ? k : 1, NULL, 4, beta, c, 6, &opt, &info);
        CHECK(!memcmp(c, expected, sizeof(c)), "AUTO zero product case=%zu output and padding", i);
        if (scaling[i].expected < 0) {
            CHECK(rc == -1, "unavailable OpenBLAS K=0 rc=%d", rc);
        } else {
            CHECK(rc == 0 && info.actual_backend == scaling[i].expected && !info.fell_back_nonfinite &&
                  info.precision_semantics == OZAKI_PRECISION_NATIVE_FP64 && info.actual_s == 0,
                  "AUTO zero product case=%zu rc=%d backend=%d", i, rc, info.actual_backend);
        }
    }
    test_env("OZAKI_AUTO_FALLBACK_CPU", NULL);
}

static void test_unused_options(ozaki_metal_ctx_t *ctx) {
    double a = 2.0, b = 3.0, c = 0.0;
    ozaki_metal_gemm_options_t opt;
    ozaki_metal_gemm_options_init(&opt);
    opt.backend = OZAKI_BACKEND_AUTO;

    test_env("OZAKI_BACKEND", "cpu_neon");
    test_env("OZAKI_TILE_SWIZZLE_LOG2", "99");
    test_env("OZAKI_AUTO_MIN_FLOPS", "not_a_number");
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 1, 1, 1, 1.0, &a, 1, &b, 1, 0.0, &c, 1, &opt, NULL) == 0 && c == 6.0,
          "OZAKI_BACKEND=cpu_neon ignores invalid swizzle & min_flops");

    test_env("OZAKI_TILE_SWIZZLE_LOG2", NULL);
    test_env("OZAKI_BACKEND", "metal");
    c = 0.0;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 1, 1, 1, 1.0, &a, 1, &b, 1, 0.0, &c, 1, &opt, NULL) == 0 && fabs(c - 6.0) < 1e-12,
          "OZAKI_BACKEND=metal ignores invalid min_flops");

    test_env("OZAKI_BACKEND", NULL);
    test_env("OZAKI_AUTO_MIN_FLOPS", NULL);
    opt.backend = OZAKI_BACKEND_METAL;
    opt.cpu_fallback_backend = OZAKI_BACKEND_CPU_SME_NEON;
    c = 0.0;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 1, 1, 1, 1.0, &a, 1, &b, 1, 0.0, &c, 1, &opt, NULL) == 0 && fabs(c - 6.0) < 1e-12,
          "explicit METAL ignores unused SME cpu_fallback_backend");
}

static void test_panel_alias(ozaki_metal_ctx_t *ctx) {
    d_case d = d_alloc(row_nn(128, 128, 64), PAGE_ALIGNED);
    fill_rand_doubles(d.c, elements(d.l.c), 0x11A01ULL, 1.0);
    fill_rand_doubles(d.b, elements(d.l.b), 0x11A02ULL, 1.0);
    d_case alias = d;
    alias.a = alias.c;
    ozaki_metal_gemm_options_t opt = metal_options(16);
    opt.panel_rows = 32;
    for (int slots = 1; slots <= 2; ++slots) {
        opt.schedule = slots;
        check_rejected(ctx, alias, 1, 0, opt, NULL, "panel alias");
    }
    d_free(d);
}

static void test_prepared_underflow(ozaki_metal_ctx_t *ctx) {
    ozaki_metal_gemm_options_t opt = metal_options(16);
    double a1 = ldexp(1.0, -600), b1 = ldexp(1.0, -500), c1 = 99.0;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 1, 1, 1, -2.0, &a1, 1, &b1, 1, 0.0, &c1, 1, &opt, NULL) == 0,
          "LIMB16 BLAS +underflow*-2 rc=0");
    CHECK(c1 == 0.0 && signbit(c1), "LIMB16 BLAS preserves -0.0");

    double a0 = 0.0, c0 = 99.0;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 1, 1, 1, -2.0, &a0, 1, &b1, 1, 0.0, &c0, 1, &opt, NULL) == 0,
          "LIMB16 BLAS zero*-2 rc=0");
    CHECK(c0 == 0.0 && !signbit(c0), "LIMB16 BLAS exact zero stays +0.0");

    ozaki_metal_prepared_b_t *pb = NULL;
    CHECK(ozaki_metal_prepare_b_dgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS,
                                      1, 1, &b1, 1, &opt, &pb) == 0 && pb != NULL,
          "LIMB16 prepare_b succeeded");
    if (pb) {
        double cp = 99.0;
        CHECK(ozaki_metal_dgemm_prepared_b(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS,
                                           1, 1, 1, -2.0, &a1, 1, pb, 0.0, &cp, 1, &opt, NULL) == 0,
              "LIMB16 prepared_b +underflow*-2 rc=0");
        CHECK(cp == 0.0 && signbit(cp), "LIMB16 prepared_b preserves -0.0");
        ozaki_metal_prepared_b_destroy(pb);
    }
}

/* A timeline forces the non-pipelined comparison path. Capture each PSO before
 * the next call, since host fallback counts alone cannot identify replay. */
typedef struct {
    ozaki_metal_gemm_info_t actual, baseline;
    char pso[128], baseline_pso[128];
} pipeline_pair;

static pipeline_pair check_pipeline(ozaki_metal_ctx_t *ctx, d_case d, int s, int timeline) {
    pipeline_pair result = {0};
    ozaki_metal_gemm_options_t opt = metal_options(s);
    gemm_layout l = d.l;
    const size_t bytes = elements(l.c) * sizeof(double);
    memset(d.c, 0xCC, bytes);
    memset(d.ref, 0x33, bytes);
    int rc = d_run(ctx, d, 1, 0, d.c, &opt, &result.actual);
    ozaki_metal_last_gemm_pso_name(ctx, result.pso, sizeof(result.pso));
    opt.collect_timeline = timeline;
    int ref_rc = d_run(ctx, d, 1, 0, d.ref, &opt, &result.baseline);
    ozaki_metal_last_gemm_pso_name(ctx, result.baseline_pso, sizeof(result.baseline_pso));
    CHECK(rc == 0 && ref_rc == 0 && d_equal(d.c, d.ref, l.c, bits_f64(0xCCCCCCCCCCCCCCCCULL)),
          "pipeline %dx%dx%d s=%d trans=%d/%d rc=%d reference=%d",
          l.m, l.n, l.k, s, l.ta, l.tb, rc, ref_rc);
    return result;
}

static double scale_boundary(int k, int s, double epsilon) {
    ozaki_moduli_table_t tbl = {0};
    CHECK(ozaki_init_moduli_table(s, &tbl) == 0, "scale boundary table s=%d", s);
    double log2_m = 0;
    for (int i = 0; i < tbl.s; ++i) log2_m += log2((double)tbl.m[i]);
    const double half = 0.5 * ((log2_m - 1.0) + log2(1.0 - 1e-9));
    return exp2(half - floor(half) + 2.0 + epsilon) / sqrt((double)k);
}

static int unguarded(const char *pso) {
    return strncmp(pso, "mpp_int8_gemm_mod_u8", 20) == 0 && strstr(pso, "_guarded") == NULL;
}

static void test_boundary_replay(ozaki_metal_ctx_t *ctx, d_case d) {
    enum { N = 1024 };
    double a0[N], b7[N];
    const double boundary = scale_boundary(N, 14, 0);
    for (int k = 0; k < N; ++k) {
        a0[k] = d.a[k];
        b7[k] = d.b[k * N + 7];
        d.b[k * N + 7] = boundary;
    }
    /* B-only host fallback leaves the guarded GPU PSO active. */
    pipeline_pair p = check_pipeline(ctx, d, 14, OZAKI_METAL_TIMELINE_FUSED);
    CHECK(p.actual.profile.fast_host_vectors > 0 && strstr(p.pso, "_guarded"),
          "B-only boundary PSO=%s host vectors=%u", p.pso, p.actual.profile.fast_host_vectors);

    /* A's ambiguous shift triggers an unguarded replay on both paths. */
    for (int k = 0; k < N; ++k) d.a[k] = boundary;
    p = check_pipeline(ctx, d, 14, OZAKI_METAL_TIMELINE_FUSED);
    CHECK(p.actual.profile.fast_host_vectors > 0 && p.baseline.profile.fast_host_vectors > 0,
          "A+B boundary replay host vectors=%u/%u",
          p.actual.profile.fast_host_vectors, p.baseline.profile.fast_host_vectors);
    CHECK(unguarded(p.pso) && unguarded(p.baseline_pso), "replay PSOs=%s/%s", p.pso, p.baseline_pso);

    /* FP32 ambiguous, FP64 clean. A replay can occur with zero host vectors. */
    const double near = scale_boundary(N, 14, 7.10e-6);
    for (int k = 0; k < N; ++k) {
        d.a[k] = near;
        d.b[k * N + 7] = b7[k];
    }
    ozaki_metal_gemm_options_t opt = metal_options(14);
    ozaki_metal_gemm_info_t info = {0};
    CHECK(d_run(ctx, d, 1, 0, d.c, &opt, &info) == 0, "near-boundary replay");
    ozaki_metal_last_gemm_pso_name(ctx, p.pso, sizeof(p.pso));
    CHECK(info.profile.fast_host_vectors == 0 && unguarded(p.pso),
          "near-boundary PSO=%s host vectors=%u", p.pso, info.profile.fast_host_vectors);
    memcpy(d.a, a0, sizeof(a0));
}

/* Snapshot all C before each injected read error, including untouched tiles. */
static void reject_injection(ozaki_metal_ctx_t *ctx, d_case d, double *target, double poison,
                             int s, double beta, const char *label) {
    double saved = *target;
    *target = poison;
    check_rejected(ctx, d, 1, beta, metal_options(s), NULL, label);
    *target = saved;
}

static double xorshift_uniform(uint64_t *seed) {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    return (double)(*seed >> 11) * 0x1p-52 - 1.0;
}

static void test_pipelined(ozaki_metal_ctx_t *ctx) {
    enum { N = 1024, last = N * N - 1 };
    d_case d = d_alloc(row_nn(N, N, N), PAGE_ALIGNED);
    uint64_t seed = 0x51A7BEEF12345678ULL;
    for (int i = 0; i <= last; ++i) {
        d.a[i] = xorshift_uniform(&seed);
        d.b[i] = xorshift_uniform(&seed);
    }
    d.a[3 * N + 17] = d.b[17 * N + 5] = 1e-200;
    d.a[512 * N + 500] = d.b[500 * N + 512] = 1e-315;
    d.a[last] = d.b[last] = 1e120;
    for (int s = 14; s <= 16; s += 2) {
        for (int i = 0; i < REAL_LAYOUTS / 2; ++i) {
            d_case transposed = d;
            transposed.l = layout_at(i, REAL_LAYOUTS, N, N, N, 0, 0, 0);
            pipeline_pair pair = check_pipeline(ctx, transposed, s, OZAKI_METAL_TIMELINE_FUSED);
            check_no_copy(pair.actual);
        }
    }
    test_boundary_replay(ctx, d);
    for (int i = 0; i <= last; ++i) d.c[i] = 12345.6789;
    reject_injection(ctx, d, d.a, NAN, 14, 0, "A first chunk");
    reject_injection(ctx, d, d.a + last, -INFINITY, 14, 0, "A last chunk");
    reject_injection(ctx, d, d.b, NAN, 14, 0, "B first chunk");
    reject_injection(ctx, d, d.b + last, INFINITY, 14, 0, "B last chunk");
    ozaki_metal_gemm_options_t opt = metal_options(14);
    opt.backend = OZAKI_BACKEND_AUTO;
    opt.cpu_fallback_backend = OZAKI_BACKEND_CPU_NEON;
    opt.auto_min_flops = 1;
    for (int b = 0; b < 2; ++b) {
        double *tail = b ? d.b + last : d.a + last;
        const double saved = *tail;
        *tail = b ? INFINITY : NAN;
        ozaki_metal_gemm_info_t info = {0};
        int rc = d_run(ctx, d, 1, 0, d.c, &opt, &info);
        *tail = saved;
        CHECK(rc == 0 && info.fell_back_nonfinite == 1 && info.actual_backend == OZAKI_BACKEND_CPU_NEON &&
              (b ? !isfinite(d.c[N - 1]) : isnan(d.c[(N - 1) * N])),
              "pipeline AUTO tail %c rc=%d backend=%d", b ? 'B' : 'A', rc, info.actual_backend);
    }
    d_free(d);
}

static void test_padded_pipeline(ozaki_metal_ctx_t *ctx) {
    enum { M = 1025, N = 1026, K = 1025, ld = 1056 };
    d_case d = d_alloc(layout(M, N, K, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                              ld - K, ld - N, ld - N), HEAP);
    double *bt = test_buffer((size_t)N * K * sizeof(double), HEAP);
    for (int r = 0; r < M; ++r)
        for (int j = 0; j < ld; ++j)
            d.a[r * ld + j] = j < K ? 0.5 * sin(r * 7 + j * 3) : NAN;
    for (int k = 0; k < K; ++k) {
        for (int j = 0; j < N; ++j)
            d.b[k * ld + j] = bt[j * K + k] = 0.5 * cos(k * 5 + j * 11);
        for (int j = N; j < ld; ++j) d.b[k * ld + j] = NAN;
    }
    check_pipeline(ctx, d, 16, OZAKI_METAL_TIMELINE_FUSED);

    // Fused timing accepts a null report, including for a padded output.
    ozaki_metal_gemm_options_t fused = metal_options(16);
    fused.collect_timeline = OZAKI_METAL_TIMELINE_FUSED;
    memset(d.ref, 0x33, elements(d.l.c) * sizeof(double));
    CHECK(!d_run(ctx, d, 1, 0, d.ref, &fused, NULL) &&
          d_equal(d.ref, d.c, d.l.c, bits_f64(0x3333333333333333ULL)),
          "padded timeline without a report");

    /* Odd B stride selects GPU B-only scaling. Compare to the same NN reference. */
    d_case nt = d;
    nt.l = layout(M, N, K, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS, ld - K, 0, ld - N);
    nt.b = bt;
    memset(nt.c, 0xEE, elements(nt.l.c) * sizeof(double));
    ozaki_metal_gemm_options_t opt = metal_options(16);
    CHECK(d_run(ctx, nt, 1, 0, nt.c, &opt, NULL) == 0 &&
          d_equal(nt.c, nt.ref, nt.l.c, bits_f64(0xEEEEEEEEEEEEEEEEULL)), "odd-stride NT vs NN");
    free(bt);
    d_free(d);
}

static void test_pipeline_tails(ozaki_metal_ctx_t *ctx) {
    /* The NT case has an odd B stride but a page-multiple active span.
     * This reaches the pipelined B-only encoder without host staging. */
    const gemm_layout tails[] = {
        row_nn(1025, 1024, 2048),
        layout(1024, 1025, 1024, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS, 0, 1, 0)
    };
    for (size_t i = 0; i < ARRAY_LEN(tails); ++i) {
        gemm_layout l = tails[i];
        CHECK(active_span(l.b) * sizeof(double) % get_page_size() == 0, "page-multiple B case=%zu", i);
        d_case d = d_buffers(l, PAGE_ALIGNED, active_span(l.b), 0);
        for (int r = 0; r < l.m; ++r)
            for (int k = 0; k < l.k; ++k)
                d.a[r * l.a.ld + k] = 0.5 * sin(i ? r * 13 + k * 7 : r * 5 + k * 3);
        for (int r = 0; r < l.b.outer; ++r) {
            for (int j = 0; j < l.b.inner; ++j)
                d.b[r * l.b.ld + j] = 0.5 * cos((i ? r * 5 : r * 7) + j * 11);
            if (i && r + 1 < l.b.outer) d.b[r * l.b.ld + l.b.inner] = NAN;
        }
        pipeline_pair p = check_pipeline(ctx, d, 14, OZAKI_METAL_TIMELINE_FUSED);
        CHECK(!p.actual.packed_a && !p.actual.packed_b, "tail NoCopy A/B case=%zu", i);
        CHECK(!strcmp(p.pso, "mpp_int8_gemm_mod_u8_guarded"), "tail case=%zu PSO=%s", i, p.pso);
        if (!i) {
            const int expected = ozaki_metal_max_safe_k_block(ctx) <= 1024 ? 2 : 1;
            CHECK(p.actual.profile.k_block_count == expected, "tail K blocks=%d expected=%d",
                  p.actual.profile.k_block_count, expected);
        }
        d_free(d);
    }
}

static void test_pso_reset(ozaki_metal_ctx_t *ctx) {
    double a[4] = {1, 2, 3, 4}, b[4] = {2, 0, 1, 2}, c[4] = {0};
    char pso[128] = {0};
    ozaki_metal_gemm_options_t opt = metal_options(16);
    opt.backend = OZAKI_BACKEND_CPU_NEON;
    CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 1, 1, 1, 1, a, 1, b, 1, 0, c, 1, &opt, NULL) == 0, "CPU_NEON");
    ozaki_metal_last_gemm_pso_name(ctx, pso, sizeof(pso));
    CHECK(!pso[0], "CPU dispatch retained PSO=%s", pso);
    opt = metal_options(14);
    for (int strided = 1; strided >= 0; --strided) {
        CHECK(ozaki_metal_dgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                     2, 2, 2, 1, a, 2, b, 2, 0, c, 2, &opt, NULL) == 0, "populate PSO");
        ozaki_metal_last_gemm_pso_name(ctx, pso, sizeof(pso));
        CHECK(pso[0], "Metal GEMM populated PSO");
        int rc = strided
            ? ozaki_metal_dgemm_strided_batched(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                    2, 2, 2, 1, a, 2, 4, b, 2, 4, 0, c, 2, 4, 0, &opt, NULL)
            : ozaki_metal_dgemm_batch(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                    0, 2, 2, 1, NULL, 2, NULL, 2, 0, NULL, 2, 1, &opt, NULL);
        ozaki_metal_last_gemm_pso_name(ctx, pso, sizeof(pso));
        CHECK(!rc && !pso[0], "degenerate batch strided=%d rc=%d PSO=%s", strided, rc, pso);
    }
}

static void test_concurrent_encode(ozaki_metal_ctx_t *ctx) {
    if (ozaki_metal_max_safe_k_block(ctx) < 65536) return;
    enum { M = 4096, N = 2048, K = 4096 };
    d_case d = d_alloc(row_nn(M, N, K), PAGE_ALIGNED);
    fill_rand_doubles(d.a, elements(d.l.a), 40961, 1);
    fill_rand_doubles(d.b, elements(d.l.b), 40963, 1);
    for (int s = 14; s <= 16; s += 2) {
        pipeline_pair p = check_pipeline(ctx, d, s, OZAKI_METAL_TIMELINE_STAGES);
        check_no_copy(p.actual);
    }
    reject_injection(ctx, d, d.a + M * K - 1, NAN, 14, 0, "concurrent tail A");
    reject_injection(ctx, d, d.b + K * N - 1, INFINITY, 14, 0, "concurrent tail B");
    const double near = scale_boundary(K, 14, 7.10e-6);
    for (int j = 0; j < K; ++j) d.a[(M - 1) * K + j] = near;
    pipeline_pair replay = check_pipeline(ctx, d, 14, OZAKI_METAL_TIMELINE_STAGES);
    CHECK(replay.actual.profile.fast_host_vectors > 0, "tail A replay triggered host fallback");
    d_free(d);

    /* Non-128-multiple M and K, strided B with NaN padding. */
    gemm_layout l = layout(4160, N, 4160, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 0, N, 0);
    d = d_buffers(l, PAGE_ALIGNED, active_span(l.b), 0);
    fill_rand_doubles(d.a, elements(l.a), 41601, 1);
    uint64_t rng = 41603;
    for (size_t i = 0; i < active_span(l.b); ++i)
        d.b[i] = i % l.b.ld < N ? rand_unit(&rng) : NAN;
    pipeline_pair padded = check_pipeline(ctx, d, 14, OZAKI_METAL_TIMELINE_STAGES);
    check_no_copy(padded.actual);
    d_free(d);
}

static void test_vec4(ozaki_metal_ctx_t *ctx) {
    /* Both threadgroup shapes, and the scalar epilogue selected by ldc=N+2. */
    const int widths[] = {132, 520};
    for (size_t i = 0; i < ARRAY_LEN(widths); ++i) {
        const int n = widths[i];
        d_case d = d_alloc(row_nn(64, n, 64), PAGE_ALIGNED);
        fill_rand_doubles(d.a, elements(d.l.a), 1001 + i, 3);
        fill_rand_doubles(d.b, elements(d.l.b), 2002 + i, 3);
        d.a[0] = d.b[0] = 0;
        d.a[1] = -1e-20;
        d.b[n] = 1e-20;
        d.a[66] = 1e20;
        d.b[2 * n + 3] = -1e20;
        d_case scalar = d;
        scalar.l.c.ld += 2;
        scalar.c = test_buffer(elements(scalar.l.c) * sizeof(double), PAGE_ALIGNED);
        for (int s = 14; s <= 16; s += 2) {
            ozaki_metal_gemm_options_t opt = metal_options(s);
            memset(d.c, 0xA5, elements(d.l.c) * sizeof(double));
            memset(scalar.c, 0x5A, elements(scalar.l.c) * sizeof(double));
            memset(d.ref, 0x3C, elements(d.l.c) * sizeof(double));
            CHECK(d_run(ctx, d, 1, 0, d.c, &opt, NULL) == 0, "vec4 n=%d s=%d", n, s);
            opt.collect_timeline = OZAKI_METAL_TIMELINE_STAGES;
            CHECK(d_run(ctx, scalar, 1, 0, scalar.c, &opt, NULL) == 0, "scalar n=%d s=%d", n, s);
            for (int r = 0; r < 64; ++r)
                CHECK(!memcmp(d.c + r * n, scalar.c + r * (n + 2), n * sizeof(double)),
                      "scalar vs vec4 n=%d s=%d row=%d", n, s, r);
            CHECK(d_run(ctx, d, 1, 0, d.ref, &opt, NULL) == 0 &&
                  !memcmp(d.c, d.ref, elements(d.l.c) * sizeof(double)), "unguarded vec4 n=%d s=%d", n, s);
        }
        free(scalar.c);
        d_free(d);
    }
}

/* Exercise the same vectorized epilogue across direct and refinement moduli.
 * The overlapping 131-column product forces the odd-N scalar path. */
static void test_epilogue(ozaki_metal_ctx_t *ctx, int first_s, uint64_t seed) {
    enum { M = 68, N = 132, K = 72, odd = N - 1 };
    d_case fast = d_alloc(row_nn(M, N, K), PAGE_ALIGNED);
    d_case row = d_alloc(layout(M, N, K, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 0, 0, 3), PAGE_ALIGNED);
    d_case col = d_alloc(layout(M, N, K, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 0, 0, 5), PAGE_ALIGNED);
    d_case scalar = d_alloc(row_nn(M, odd, K), PAGE_ALIGNED);
    fill_rand_doubles(fast.a, M * K, seed, 2.5);
    fill_rand_doubles(fast.b, K * N, seed + 1, 2.5);
    if (first_s < 14) {
        /* Zero row/column and tiny nonzero entries stress signed zero and underflow. */
        for (int k = 0; k < K; ++k) fast.a[k] = fast.b[k * N] = 0;
        fast.a[K + 1] = -1e-20;
        fast.b[N + 1] = 1e-20;
    } else {
        fast.a[0] = fast.b[0] = 0;
        fast.a[1] = -1e-20;
        fast.b[N] = 1e-20;
    }
    memcpy(row.a, fast.a, M * K * sizeof(double));
    memcpy(row.b, fast.b, K * N * sizeof(double));
    memcpy(scalar.a, fast.a, M * K * sizeof(double));
    for (int k = 0; k < K; ++k) {
        for (int i = 0; i < M; ++i) col.a[k * M + i] = fast.a[i * K + k];
        for (int j = 0; j < N; ++j) col.b[j * K + k] = fast.b[k * N + j];
        memcpy(scalar.b + k * odd, fast.b + k * N, odd * sizeof(double));
    }
    for (int s = first_s; s < first_s + 5; ++s) {
        ozaki_metal_gemm_options_t opt = metal_options(s);
        memset(fast.c, 0xAA, M * N * sizeof(double));
        CHECK(d_run(ctx, fast, 1, 0, fast.c, &opt, NULL) == 0, "const vec4 s=%d", s);
        CHECK(ozaki_dgemm_ref(M, N, K, fast.a, fast.b, fast.ref, s, OZAKI_SCALE_FAST,
                              OZAKI_CRT_EXACT_INT, OZAKI_ENCODE_U32_BITOPS, 0, NULL) == 0,
              "exact-integer C11 reference s=%d", s);
        CHECK(!memcmp(fast.c, fast.ref, M * N * sizeof(double)), "vec4 vs exact integer s=%d", s);

        const double factors[][2] = {{0.1, -0.3}, {-1, 1}, {2, -1}};
        for (size_t f = 0; f < ARRAY_LEN(factors); ++f) {
            double alpha = factors[f][0], beta = factors[f][1];
            for (int i = 0; i < M; ++i) {
                for (int j = 0; j < N; ++j) {
                    double c0 = f ? 0.35 * cos(i * 11 + j * 3) : 0.4 * sin(i * 9 + j * 5);
                    row.c[i * row.l.c.ld + j] = col.c[j * col.l.c.ld + i] = c0;
                    if (j < odd) scalar.c[i * odd + j] = c0;
                }
            }
            CHECK(d_run(ctx, row, alpha, beta, row.c, &opt, NULL) == 0, "row s=%d alpha=%g", s, alpha);
            CHECK(d_run(ctx, col, alpha, beta, col.c, &opt, NULL) == 0, "col s=%d alpha=%g", s, alpha);
            CHECK(d_run(ctx, scalar, alpha, beta, scalar.c, &opt, NULL) == 0, "odd s=%d alpha=%g", s, alpha);
            int col_diffs = 0, scalar_diffs = 0;
            for (int i = 0; i < M; ++i) {
                const double *r = row.c + i * row.l.c.ld;
                for (int j = 0; j < N; ++j)
                    col_diffs += f64_bits(r[j]) != f64_bits(col.c[j * col.l.c.ld + i]);
                scalar_diffs += memcmp(r, scalar.c + i * odd, odd * sizeof(double)) != 0;
            }
            CHECK(!col_diffs && !scalar_diffs,
                  "vec4 s=%d alpha=%g col element diffs=%d scalar row diffs=%d",
                  s, alpha, col_diffs, scalar_diffs);
        }
        for (size_t i = 0; i < elements(row.l.c); ++i) row.c[i] = i + 1;
        row.c[active_span(row.l.c) - 1] = NAN;
        check_rejected(ctx, row, -1, 1, opt, NULL, "vec4 last active C");
    }
    d_free(scalar);
    d_free(col);
    d_free(row);
    d_free(fast);
}

typedef struct {
    d_case first;
    int count;
    int64_t sa, sb, sc;
} d_batch;

static d_batch batch_alloc(gemm_layout l, int count, storage_kind storage, int ga, int gb, int gc) {
    const size_t sa = elements(l.a) + ga, sb = elements(l.b) + gb, sc = elements(l.c) + gc;
    d_case first = {
        l, test_buffer(count * sa * sizeof(double), storage),
        test_buffer(count * sb * sizeof(double), storage),
        test_buffer(count * sc * sizeof(double), storage),
        test_buffer(count * sc * sizeof(double), storage)
    };
    memset(first.c, 0xCC, count * sc * sizeof(double));
    return (d_batch){first, count, sa, sb, sc};
}

static d_batch square_batch(int n, int count, uint64_t seed, double scale) {
    d_batch b = batch_alloc(row_nn(n, n, n), count, PAGE_ALIGNED, 0, 0, 0);
    fill_rand_doubles(b.first.a, b.sa * count, seed, scale);
    fill_rand_doubles(b.first.b, b.sb * count, seed + 1, scale);
    return b;
}

static d_case slice(d_batch batch, int i) {
    d_case d = batch.first;
    d.a += i * batch.sa;
    d.b += i * batch.sb;
    d.c += i * batch.sc;
    if (d.ref) d.ref += i * batch.sc;
    return d;
}

static ozaki_metal_gemm_options_t batch_options(int s, int use_auto) {
    ozaki_metal_gemm_options_t opt = metal_options(s);
    if (use_auto) {
        opt.backend = OZAKI_BACKEND_AUTO;
        opt.auto_min_flops = 1;
    }
    return opt;
}

static int run_batch(ozaki_metal_ctx_t *ctx, d_batch b, double alpha, double beta,
                     ozaki_metal_gemm_options_t opt, ozaki_metal_gemm_info_t *info) {
    d_case d = b.first;
    gemm_layout l = d.l;
    return ozaki_metal_dgemm_strided_batched(ctx, l.order, l.ta, l.tb, l.m, l.n, l.k, alpha,
        d.a, l.a.ld, b.sa, d.b, l.b.ld, b.sb, beta, d.c, l.c.ld, b.sc, b.count, &opt, info);
}

static void check_batch_pso(ozaki_metal_ctx_t *ctx, int aligned) {
    char pso[128] = {0};
    ozaki_metal_last_gemm_pso_name(ctx, pso, sizeof(pso));
    const char *expected = aligned ? "batched_prod_gemm_mod_u8_aligned" : "batched_prod_gemm_mod_u8_general";
    CHECK(!strcmp(pso, expected), "expected %s got %s", expected, pso);
}

typedef enum { C11_REFERENCE, SINGLE_METAL } batch_reference;

static ozaki_metal_gemm_info_t check_batch(
    ozaki_metal_ctx_t *ctx, d_batch b, double alpha, double beta,
    ozaki_metal_gemm_options_t opt, batch_reference reference, double canary)
{
    gemm_layout l = b.first.l;
    for (int i = 0; i < b.count; ++i) {
        d_case d = slice(b, i);
        // A common missed store must fail even if both paths use the same kernel.
        size_t bytes = elements(l.c) * sizeof(double);
        if (beta == 0) memset(d.ref, 0x33, bytes);
        else memcpy(d.ref, d.c, bytes);
    }
    ozaki_metal_gemm_info_t info = {0};
    int rc = run_batch(ctx, b, alpha, beta, opt, &info);
    CHECK(!rc && info.actual_backend == OZAKI_BACKEND_METAL && info.actual_s == opt.s,
          "batch %dx%dx%d count=%d s=%d rc=%d backend=%d", l.m, l.n, l.k, b.count, opt.s, rc, info.actual_backend);
    for (int i = 0; i < b.count; ++i) {
        d_case d = slice(b, i);
        if (reference == C11_REFERENCE) {
            d_reference(d, alpha, beta, opt);
        } else {
            ozaki_metal_gemm_options_t single = metal_options(opt.s);
            CHECK(!d_run(ctx, d, alpha, beta, d.ref, &single, NULL), "single Metal slice=%d", i);
        }
        CHECK(d_equal(d.c, d.ref, l.c, canary),
              "slice=%d/%d %dx%dx%d layout=%d/%d/%d s=%d ref=%d",
              i, b.count, l.m, l.n, l.k, l.order, l.ta, l.tb, opt.s, reference);
    }
    return info;
}

static void check_batch_alias(ozaki_metal_ctx_t *ctx, d_batch b, int s) {
    size_t bytes = b.count * b.sc * sizeof(double);
    memcpy(b.first.ref, b.first.c, bytes);
    int64_t strides[] = {0, b.first.l.c.ld};
    for (size_t i = 0; i < ARRAY_LEN(strides); ++i) {
        b.sc = strides[i];
        ozaki_metal_gemm_info_t info = {0};
        int rc = run_batch(ctx, b, 1, 0, metal_options(s), &info);
        CHECK(rc == -1 && !memcmp(b.first.c, b.first.ref, bytes), "aliased C stride=%lld rc=%d",
              (long long)b.sc, rc);
    }
}

static void test_batch_strides(ozaki_metal_ctx_t *ctx, uint64_t *rng) {
    ozaki_metal_gemm_options_t opt = metal_options(14);
    ozaki_metal_gemm_info_t info = {0};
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

    gemm_layout l = layout(11, 9, 13, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 3, 2, 4);
    d_batch b = batch_alloc(l, 5, HEAP, 7, 5, 9);
    const double canary = bits_f64(0x7ff8000087654321ULL);
    for (int i = 0; i < b.count; ++i) d_fill(slice(b, i), rng, canary);
    check_batch(ctx, b, -1.2, 0.8, opt, C11_REFERENCE, canary);
    for (int i = 0; i < b.count; ++i) fill_matrix(slice(b, i).c, l.c, rng, canary);

    /* Broadcast A and write the slices in reverse order. */
    d_batch reverse = b;
    reverse.first.c = slice(b, b.count - 1).c;
    reverse.first.ref = slice(b, b.count - 1).ref;
    reverse.sa = 0;
    reverse.sc = -b.sc;
    check_batch(ctx, reverse, 0.5, 1, opt, C11_REFERENCE, canary);
    check_batch_alias(ctx, b, opt.s);
    d_free(b.first);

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

static int contains_nan(const double *values, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (isnan(values[i])) return 1;
    return 0;
}

static void test_batch_pointers(ozaki_metal_ctx_t *ctx, uint64_t *rng) {
    const int count = 3;
    gemm_layout l = row_nn(10, 8, 12);
    d_case items[3];
    const double *a[3], *b[3];
    double *c[3];
    for (int i = 0; i < count; ++i) {
        items[i] = d_alloc(l, HEAP);
        d_fill(items[i], rng, NAN);
        a[i] = items[i].a;
        b[i] = items[i].b;
        c[i] = items[i].c;
        memcpy(items[i].ref, c[i], 80 * sizeof(double));
    }
    ozaki_metal_gemm_options_t opt = metal_options(14);
    ozaki_metal_gemm_info_t info = {0};
    CHECK(ozaki_metal_dgemm_batch(ctx, l.order, l.ta, l.tb, 10, 8, 12,
                                   1.5, a, 12, b, 8, -0.5, c, 8, count, &opt, &info) == 0,
          "pointer-array parity");
    for (int i = 0; i < count; ++i) {
        d_reference(items[i], 1.5, -0.5, opt);
        CHECK(!memcmp(c[i], items[i].ref, 80 * sizeof(double)), "pointer slice=%d", i);
        memcpy(items[i].ref, c[i], 80 * sizeof(double));
    }

    double saved = items[1].a[17];
    for (int i = 0; i < 3; ++i) {
        /* Duplicate output, cross-item input/output overlap, then a middle NaN. */
        int m = i == 1 ? 8 : 10, k = i == 1 ? 8 : 12;
        c[2] = i == 0 ? c[0] : items[2].c;
        a[2] = i == 1 ? c[0] : items[2].a;
        if (i == 2) items[1].a[17] = NAN;
        int rc = ozaki_metal_dgemm_batch(ctx, l.order, l.ta, l.tb, m, 8, k,
                    1, a, k, b, 8, i == 2 ? 0.5 : 0, c, 8, count, &opt, &info);
        CHECK(rc == -1, "pointer batch rejection case=%d rc=%d", i, rc);
        for (int j = 0; j < count; ++j)
            CHECK(!memcmp(items[j].c, items[j].ref, 80 * sizeof(double)), "case=%d modified C[%d]", i, j);
    }
    opt = batch_options(14, 1);
    CHECK(ozaki_metal_dgemm_batch(ctx, l.order, l.ta, l.tb, 10, 8, 12,
                                   1, a, 12, b, 8, 0.5, c, 8, count, &opt, &info) == 0 &&
          info.fell_back_nonfinite == 1 && contains_nan(c[1], 80), "pointer batch AUTO NaN fallback");
    items[1].a[17] = saved;
    opt = metal_options(14);
    CHECK(ozaki_metal_dgemm_batch(ctx, l.order, l.ta, l.tb, 10, 8, 12,
                                   1, a, 12, b, 8, 0, c, 8, count, &opt, &info) == 0, "pointer batch recovery");
    for (int i = 0; i < count; ++i) d_free(items[i]);
}

static void test_batch_nonfinite(ozaki_metal_ctx_t *ctx) {
    enum { M = 3, N = 5, K = 7, count = 3, lda = K + 4, ldb = N + 3, ldc = N + 5 };
    enum { sa = M * lda, sb = K * ldb, sc = M * ldc };
    double a[count][sa], b[count][sb], c[count][sc], before[count][sc];
    const double *ap[count] = {a[0], a[1], a[2]}, *bp[count] = {b[0], b[1], b[2]};
    double *cp[count] = {c[0], c[1], c[2]};
    const double pad = bits_f64(0x7ff8000013572468ULL);
    ozaki_metal_gemm_info_t info = {0};
    const ozaki_transpose_t nt = OZAKI_NO_TRANS;
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < sa; ++j) a[i][j] = j % lda < K ? 1 : pad;
        for (int j = 0; j < sb; ++j) b[i][j] = j % ldb < N ? 2 : pad;
    }
    for (int ptr = 0; ptr < 2; ++ptr) {
        for (int bad = 1; bad < count; ++bad) {
            for (int src = 0; src < 3; ++src) {
                for (int i = 0; i < count; ++i)
                    for (int j = 0; j < sc; ++j) c[i][j] = j % ldc < N ? 7 : pad;
                double *target[] = {&a[bad][1], &b[bad][1], &c[bad][1]};
                double poisons[] = {NAN, -INFINITY, INFINITY};
                double saved = *target[src];
                *target[src] = poisons[src];
                memcpy(before, c, sizeof(c));
                for (int use_auto = 0; use_auto < 2; ++use_auto) {
                    ozaki_metal_gemm_options_t opt = batch_options(14, use_auto);
                    int rc = ptr
                        ? ozaki_metal_dgemm_batch(ctx, OZAKI_ROW_MAJOR, nt, nt, M, N, K,
                              1, ap, lda, bp, ldb, 0.5, cp, ldc, count, &opt, &info)
                        : ozaki_metal_dgemm_strided_batched(ctx, OZAKI_ROW_MAJOR, nt, nt, M, N, K,
                              1, a[0], lda, sa, b[0], ldb, sb, 0.5, c[0], ldc, sc, count, &opt, &info);
                    if (!use_auto) {
                        CHECK(rc == -1 && !memcmp(c, before, sizeof(c)),
                              "pre-write ptr=%d item=%d src=%d rc=%d", ptr, bad, src, rc);
                    } else {
                        int nonfinite = 0;
                        for (int j = 0; j < sc; ++j)
                            nonfinite |= j % ldc < N && !isfinite(c[bad][j]);
                        CHECK(!rc && info.fell_back_nonfinite == 1 && nonfinite,
                              "AUTO fallback ptr=%d item=%d src=%d rc=%d", ptr, bad, src, rc);
                    }
                }
                *target[src] = saved;
            }
        }
    }

    ozaki_metal_gemm_options_t opt = metal_options(14);
    const double zeros[] = {0.0, -0.0};
    for (size_t i = 0; i < ARRAY_LEN(zeros); ++i) {
        for (int t = 0; t < count; ++t)
            for (int j = 0; j < sc; ++j) c[t][j] = j % ldc < N ? NAN : pad;
        CHECK(ozaki_metal_dgemm_strided_batched(ctx, OZAKI_ROW_MAJOR, nt, nt, M, N, K,
              1, a[0], lda, sa, b[0], ldb, sb, zeros[i], c[0], ldc, sc, count, &opt, &info) == 0,
              "ignore active NaN C with beta=%g", zeros[i]);
        for (int t = 0; t < count; ++t)
            for (int j = 0; j < sc; ++j)
                CHECK(f64_bits(c[t][j]) == f64_bits(j % ldc < N ? 14 : pad), "beta=0 C[%d][%d]", t, j);
    }

    for (int t = 0; t < count; ++t)
        for (int j = 0; j < sc; ++j) c[t][j] = j % ldc < N ? 4 : pad;
    c[2][1] = NAN;
    memcpy(before, c, sizeof(c));
    CHECK(ozaki_metal_dgemm_batch(ctx, OZAKI_ROW_MAJOR, nt, nt, M, N, K,
          0, NULL, lda, NULL, ldb, 0.5, cp, ldc, count, &opt, &info) == -1 &&
          !memcmp(c, before, sizeof(c)), "alpha=0 NULL inputs reject nonfinite C[2] before write");
    CHECK(ozaki_metal_dgemm_strided_batched(ctx, OZAKI_ROW_MAJOR, nt, nt, M, N, 0,
          NAN, NULL, lda, 0, NULL, ldb, 0, 0.5, c[0], ldc, sc, count, &opt, &info) == -1 &&
          !memcmp(c, before, sizeof(c)), "K=0 NaN alpha rejected before write");
    CHECK(ozaki_metal_dgemm_batch(ctx, OZAKI_ROW_MAJOR, nt, nt, M, N, K,
          -0.0, NULL, lda, NULL, ldb, -0.0, cp, ldc, count, &opt, &info) == 0, "alpha=beta=-0");
    for (int t = 0; t < count; ++t)
        for (int j = 0; j < sc; ++j)
            CHECK(f64_bits(c[t][j]) == f64_bits(j % ldc < N ? 0 : pad), "zeroed C[%d][%d]", t, j);
}

static void test_batch_layouts(ozaki_metal_ctx_t *ctx) {
    const int ss[] = {8, 9, 10, 11, 12, 14, 15, 16, 17, 18};
    d_batch aligned = square_batch(64, 8, 14001, 1.5);
    for (size_t i = 0; i < ARRAY_LEN(ss); ++i) {
        memset(aligned.first.c, 0xCC, aligned.count * aligned.sc * sizeof(double));
        ozaki_metal_gemm_info_t info = check_batch(ctx, aligned, 1, 0, metal_options(ss[i]), C11_REFERENCE, NAN);
        check_batch_pso(ctx, 1);
        check_no_copy(info);
    }
    d_free(aligned.first);

    uint64_t rng = 0x1414babe0000cafeULL;
    const double canary = bits_f64(0x7ff8000012345678ULL);
    ozaki_metal_gemm_options_t opt = metal_options(16);
    for (int i = 0; i < REAL_LAYOUTS; ++i) {
        gemm_layout l = layout_at(i, REAL_LAYOUTS, 35, 37, 29, 3, 5, 2);
        d_batch padded = batch_alloc(l, 4, HEAP, 4, 6, 3);
        for (int j = 0; j < padded.count; ++j) d_fill(slice(padded, j), &rng, canary);
        check_batch(ctx, padded, -0.75, 0.45, opt, C11_REFERENCE, canary);
        check_batch_pso(ctx, 0);
        d_free(padded.first);
    }

    /* Independently allocated pointer-array slices cannot rely on contiguous storage. */
    enum { count = 6, n = 64 };
    d_case d[count];
    const double *a[count], *b[count];
    double *c[count];
    for (int i = 0; i < count; ++i) {
        d[i] = d_alloc(row_nn(n, n, n), PAGE_ALIGNED);
        fill_rand_doubles(d[i].a, n * n, 14600 + 3 * i, 1);
        fill_rand_doubles(d[i].b, n * n, 14601 + 3 * i, 1);
        a[i] = d[i].a;
        b[i] = d[i].b;
        c[i] = d[i].c;
    }
    for (int col = 0; col < 2; ++col) {
        ozaki_order_t order = col ? OZAKI_COL_MAJOR : OZAKI_ROW_MAJOR;
        ozaki_metal_gemm_info_t info = {0};
        CHECK(!ozaki_metal_dgemm_batch(ctx, order, OZAKI_NO_TRANS, OZAKI_NO_TRANS, n, n, n,
              1, a, n, b, n, 0, c, n, count, &opt, &info), "aligned pointers order=%d", order);
        check_batch_pso(ctx, 1);
        for (int i = 0; i < count; ++i) {
            d[i].l.order = order;
            d_reference(d[i], 1, 0, opt);
            CHECK(!memcmp(c[i], d[i].ref, n * n * sizeof(double)), "batch item=%d order=%d", i, order);
        }
    }
    for (int i = 0; i < count; ++i) d_free(d[i]);
}

static void test_batch_shapes(ozaki_metal_ctx_t *ctx) {
    const struct { int n, count, s, use_auto; } cases[] = {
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
    for (size_t i = 0; i < ARRAY_LEN(cases); ++i) {
        d_batch b = square_batch(cases[i].n, cases[i].count, 15000 + i * 7, 1);
        check_batch(ctx, b, 1, 0, batch_options(cases[i].s, cases[i].use_auto), SINGLE_METAL, NAN);
        d_free(b.first);
    }

    const struct {
        int M, N, K, B, s;
        double alpha, beta;
    } lcases[] = {
        { 64,  64,  64, 4, 14,  1.0,  0.0},
        { 96,  80,  96, 4, 16, -0.35, 0.65},
        {192, 160, 192, 4, 14,  1.0,  0.0},
        {128, 128, 512, 8, 16,  1.0,  0.0},
    };
    for (size_t i = 0; i < ARRAY_LEN(lcases); ++i) {
        for (int j = 0; j < REAL_LAYOUTS; ++j) {
            gemm_layout l = layout_at(j, REAL_LAYOUTS, lcases[i].M, lcases[i].N, lcases[i].K, 0, 0, 0);
            d_batch b = batch_alloc(l, lcases[i].B, PAGE_ALIGNED, 0, 0, 0);
            uint64_t seed = 15200 + i * 31 + (j / 4) * 7 + (j / 2 % 2) * 3 + j % 2;
            fill_rand_doubles(b.first.a, b.count * b.sa, seed, 1);
            fill_rand_doubles(b.first.b, b.count * b.sb, seed + 100, 1);
            fill_rand_doubles(b.first.c, b.count * b.sc, seed + 200, 0.5);
            check_batch(ctx, b, lcases[i].alpha, lcases[i].beta, batch_options(lcases[i].s, 1), SINGLE_METAL, NAN);
            d_free(b.first);
        }
    }
}

typedef struct { int tile, cache_mb, use_auto; } batch_limit;

static void check_batch_limits(ozaki_metal_ctx_t *ctx, d_batch b, const batch_limit *limits,
                               size_t count, int poison, unsigned min_host_vectors) {
    ozaki_metal_gemm_options_t single = metal_options(14);
    for (int i = 0; i < b.count; ++i) {
        d_case d = slice(b, i);
        CHECK(!d_run(ctx, d, 1, 0, d.ref, &single, NULL), "cache limit reference item=%d", i);
    }
    const size_t bytes = b.count * b.sc * sizeof(double);
    for (size_t i = 0; i < count; ++i) {
        ozaki_test_batch_limits(limits[i].tile, 0, limits[i].cache_mb);
        memset(b.first.c, poison, bytes);
        ozaki_metal_gemm_info_t info = {0};
        int rc = run_batch(ctx, b, 1, 0, batch_options(14, limits[i].use_auto), &info);
        if (min_host_vectors) {
            CHECK(info.profile.fast_host_vectors >= min_host_vectors,
                  "ambiguous rows cache_mb=%d AUTO=%d host vectors=%u expected >=%u",
                  limits[i].cache_mb, limits[i].use_auto, info.profile.fast_host_vectors, min_host_vectors);
        }
        CHECK(!rc && !memcmp(b.first.c, b.first.ref, bytes),
              "batch tile=%d cache_mb=%d AUTO=%d rc=%d", limits[i].tile, limits[i].cache_mb, limits[i].use_auto, rc);
    }
    ozaki_test_batch_limits(0, 0, -1);
}

static void test_batch_limits(ozaki_metal_ctx_t *ctx) {
    d_batch b = batch_alloc(row_nn(192, 160, 256), 16, PAGE_ALIGNED, 0, 0, 0);
    fill_rand_doubles(b.first.a, b.count * b.sa, 15501, 1);
    fill_rand_doubles(b.first.b, b.count * b.sb, 15502, 1);
    const batch_limit limits[] = {
        {32, 0, 0}, {32, 0, 1}, {64, 0, 0}, {64, 0, 1},
        {32, 4, 0}, {32, 4, 1}, {64, 4, 0}, {64, 4, 1}
    };
    check_batch_limits(ctx, b, limits, ARRAY_LEN(limits), 0xA5, 0);
    d_free(b.first);

    enum { N = 96, mat = N * N };
    b = square_batch(N, 16, 15601, 1);
    double *A = b.first.a, *Bmat = b.first.b;
    /* One nonzero at sqrt((product(m_t)/2)*(1-1e-9)) puts the shift
     * on a floor boundary for s=14. Exercise both ends of the batch. */
    const int boundary_items[] = {0, b.count - 1};
    for (size_t j = 0; j < ARRAY_LEN(boundary_items); ++j) {
        double *row = slice(b, boundary_items[j]).a + N;
        memset(row, 0, N * sizeof(double));
        row[0] = 0x1.5a1fba1861002p+54;
    }
    /* Also keep the constant row, zero rows/columns, and extreme exponents. */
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
    const batch_limit extreme[] = {{0, 0, 0}, {0, 1, 0}, {0, 1, 1}, {0, 0, 1}};
    check_batch_limits(ctx, b, extreme, ARRAY_LEN(extreme), 0x5A, 2);
    d_free(b.first);
}

/* On METAL, a late read error protects every C. AUTO must propagate the
 * nonfinite value in that item while leaving disjoint GPU chunks bit-exact. */
static void test_batch_chunk_errors(ozaki_metal_ctx_t *ctx, int middle) {
    const int n = middle ? 128 : 64, s = middle ? 14 : 16;
    const int bad = middle ? 5 : 15;
    d_batch b = square_batch(n, 16, middle ? 15701 : 14101, middle ? 1 : 1.5);
    const size_t bytes = b.sc * b.count * sizeof(double);
    ozaki_metal_gemm_options_t opt = metal_options(s), automatic = batch_options(s, 1);
    ozaki_metal_gemm_info_t info = {0};
    ozaki_test_batch_limits(0, middle ? 0 : 2, middle ? 1 : -1);
    if (!middle) {
        info = check_batch(ctx, b, 1, 0, opt, C11_REFERENCE, NAN);
        check_batch_pso(ctx, 1);
        CHECK(info.profile.panel_count >= 2, "2 MiB workspace chunks=%d", info.profile.panel_count);
    }
    for (int i = 0; i < b.count * b.sc; ++i)
        b.first.c[i] = middle ? (i % 97) * 0.125 - 4 : (i + 1) * 0.25;
    memcpy(b.first.ref, b.first.c, bytes);
    d_case item = slice(b, bad);
    double *target = item.a + (middle ? 19 : 13);
    const double saved = *target;
    *target = NAN;
    int rc = run_batch(ctx, b, 1, 0.5, opt, middle ? NULL : &info);
    CHECK(rc == -1 && !memcmp(b.first.c, b.first.ref, bytes), "batch item=%d NaN pre-write rc=%d", bad, rc);
    rc = run_batch(ctx, b, 1, 0.5, automatic, &info);
    CHECK(!rc && info.fell_back_nonfinite == 1 && contains_nan(item.c, b.sc),
          "batch item=%d AUTO NaN fallback rc=%d", bad, rc);
    *target = saved;
    if (middle) {
        for (int i = 0; i < b.count; i += b.count - 1) {
            d_case d = slice(b, i);
            CHECK(!d_run(ctx, d, 1, 0.5, d.ref, &opt, NULL) && !memcmp(d.c, d.ref, b.sc * sizeof(double)),
                  "valid GPU chunk slice=%d", i);
        }
        memset(b.first.c, 0xCC, bytes);
        b.sb = 0;
        check_batch(ctx, b, 1, 0, automatic, SINGLE_METAL, NAN);
    } else {
        for (int i = 0; i < b.count * b.sc; ++i) b.first.c[i] = 1;
        item.c[7] = INFINITY;
        memcpy(b.first.ref, b.first.c, bytes);
        rc = run_batch(ctx, b, 1, 1, opt, &info);
        CHECK(rc == -1 && !memcmp(b.first.c, b.first.ref, bytes), "tail Inf in C with beta=1");
        CHECK(!run_batch(ctx, b, 1, -0.0, opt, &info) && isfinite(item.c[7]), "tail Inf ignored with beta=-0");
        check_batch_alias(ctx, b, s);
    }
    ozaki_test_batch_limits(0, 0, -1);
    d_free(b.first);
}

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

/* Single column-major arena. L21, U12 and the trailing block are disjoint from
 * the next CPU panel in columns [nb, 2*nb). Offsets below are in elements. */
enum {
    arena_n = 256, nb = 64, rem = arena_n - nb, right = arena_n - 2 * nb,
    l21 = nb, u12 = 2 * nb * arena_n, a22 = u12 + nb, panel = nb * arena_n + nb
};

static int submit_trailing(ozaki_metal_ctx_t *ctx, double *arena, size_t bytes, int rows,
                           ozaki_metal_gemm_options_t opt, struct ozaki_metal_async_job **job) {
    return ozaki_test_dgemm_arena_submit(ctx, arena, bytes, OZAKI_COL_MAJOR, OZAKI_NO_TRANS,
        OZAKI_NO_TRANS, rows, right, nb, -1, l21 * sizeof(double), arena_n, u12 * sizeof(double),
        arena_n, 1, a22 * sizeof(double), arena_n, &opt, job);
}

static void test_async(ozaki_metal_ctx_t *ctx) {
    const size_t raw = arena_n * arena_n * sizeof(double);
    const size_t bytes = round_up_sz(raw, get_page_size());
    double *arena = test_buffer(bytes, PAGE_ALIGNED);
    double *ref = test_buffer(bytes, PAGE_ALIGNED);
    double *initial = test_buffer(bytes, PAGE_ALIGNED);
    uint64_t rng = 0x20261126abcdef01ULL;
    for (int col = 0; col < arena_n; ++col)
        for (int row = 0; row < arena_n; ++row)
            initial[col * arena_n + row] = rand_unit(&rng) * 0.5 + (row == col ? 10 : 0);
    memcpy(arena, initial, raw);
    memcpy(ref, initial, raw);
    ozaki_metal_gemm_options_t opt = metal_options(16);
    ozaki_metal_gemm_info_t info = {0};
    CHECK(!ozaki_test_dgemm_arena_sync(ctx, arena, bytes, OZAKI_COL_MAJOR, OZAKI_NO_TRANS,
          OZAKI_NO_TRANS, rem, right, nb, -1, l21 * sizeof(double), arena_n, u12 * sizeof(double),
          arena_n, 1, a22 * sizeof(double), arena_n, &opt, &info), "arena sync");
    CHECK(info.actual_backend == OZAKI_BACKEND_METAL && info.actual_s == 16, "arena sync Metal s=16");
    check_no_copy(info);
    CHECK(!ozaki_dgemm_blas_ref(OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, rem, right, nb, -1,
          ref + l21, arena_n, ref + u12, arena_n, 1, ref + a22, arena_n, 16,
          OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0), "arena sync reference");
    CHECK(!memcmp(arena, ref, raw), "arena sync vs C11");

    memcpy(arena, initial, raw);
    struct ozaki_metal_async_job *job = NULL;
    CHECK(!submit_trailing(ctx, arena, bytes, rem, opt, &job) && job, "async trailing submit");

    /* Separate input and output so alias rejection cannot mask a broken busy guard. */
    double a[4] = {1, 2, 3, 4}, b[4] = {1, 0, 0, 1}, c[4] = {0};
    d_case small = {row_nn(2, 2, 2), a, b, c, NULL};
    CHECK(d_run(ctx, small, 1, 0, c, &opt, NULL) == -1, "busy context rejects valid call");
    int piv[nb] = {0}, piv_ref[nb] = {0};
    CHECK(!ozaki_cpu_neon_getrf_panel(rem, nb, arena + panel, arena_n, piv), "concurrent NEON LU");
    ozaki_metal_stage_event_t event = {0};
    info = (ozaki_metal_gemm_info_t){.profile = {.events = &event, .event_capacity = 1}};
    CHECK(!ozaki_metal_async_gemm_wait(job, &info), "async wait");
    check_no_copy(info);
    CHECK(info.actual_backend == OZAKI_BACKEND_METAL && info.actual_s == 16 &&
          info.precision_semantics == OZAKI_PRECISION_EMULATED_INT8 &&
          info.profile.native_total_ms > 0 && info.profile.event_count == 1 &&
          event.stage == OZAKI_METAL_STAGE_GPU_PANEL && event.end_ms >= event.start_ms,
          "async wait telemetry and GPU event");
    CHECK(!d_run(ctx, small, 1, 0, c, &opt, NULL), "same call accepted after wait");

    /* The C11 trailing update is already in ref. Factor its disjoint CPU panel sequentially. */
    CHECK(!ozaki_cpu_neon_getrf_panel(rem, nb, ref + panel, arena_n, piv_ref), "reference NEON LU");
    CHECK(!memcmp(piv, piv_ref, sizeof(piv)) && !memcmp(arena, ref, raw), "async pivots and full arena");

    memcpy(arena, initial, raw);
    CHECK(!submit_trailing(ctx, arena, bytes, rem, opt, &job) && job, "async count-only submit");
    unsigned char sentinel[sizeof(event)];
    memset(sentinel, 0x5A, sizeof(sentinel));
    memcpy(&event, sentinel, sizeof(event));
    info = (ozaki_metal_gemm_info_t){.profile = {.events = &event}};
    CHECK(!ozaki_metal_async_gemm_wait(job, &info) && info.profile.event_count == 1 &&
          !memcmp(&event, sentinel, sizeof(event)), "zero capacity reports one event without writing");
    CHECK(ozaki_metal_async_gemm_wait(NULL, &info) == -1, "wait(NULL)");

    arena[l21 + 5] = NAN;
    memcpy(ref, arena, raw);
    job = (struct ozaki_metal_async_job *)0x1;
    CHECK(submit_trailing(ctx, arena, bytes, rem, opt, &job) == -1 && !job &&
          !memcmp(arena, ref, raw), "async NaN rejection clears job and preserves arena");
    const int cpu = ozaki_cpu_resolve_auto_backend(0);
    CHECK(!submit_trailing(ctx, arena, bytes, rem, batch_options(16, 1), &job) && job, "async AUTO submit");
    CHECK(!ozaki_metal_async_gemm_wait(job, &info) && info.fell_back_nonfinite == 1 &&
          info.actual_backend == cpu, "async AUTO fallback expected=%d got=%d", cpu, info.actual_backend);
    CHECK(!submit_trailing(ctx, arena, bytes, 0, opt, &job) && !ozaki_metal_async_gemm_wait(job, &info) &&
          info.precision_semantics == OZAKI_PRECISION_NONE, "async M=0 no-op");

    /* Cholesky update with A=B=L21 and a different thread performing the wait. */
    memcpy(arena, initial, raw);
    memcpy(ref, initial, raw);
    CHECK(!ozaki_test_dgemm_arena_submit(ctx, arena, bytes, OZAKI_COL_MAJOR,
          OZAKI_NO_TRANS, OZAKI_TRANS, rem, rem, nb, -1, l21 * sizeof(double), arena_n,
          l21 * sizeof(double), arena_n, 1, panel * sizeof(double), arena_n, &opt, &job) && job,
          "async Cholesky submit");
    async_wait_thread_arg_t arg = {.job = job};
    pthread_t thread;
    int rc = pthread_create(&thread, NULL, async_wait_thread_fn, &arg);
    CHECK(!rc, "pthread_create rc=%d", rc);
    if (!rc) {
        rc = pthread_join(thread, NULL);
        CHECK(!rc, "pthread_join rc=%d", rc);
        if (rc) exit(EXIT_FAILURE);  /* No safe access to arg or arena after a failed join. */
    } else {
        async_wait_thread_fn(&arg);
    }
    CHECK(!arg.rc && arg.info.actual_backend == OZAKI_BACKEND_METAL, "cross-thread wait rc=%d", arg.rc);
    check_no_copy(arg.info);
    CHECK(!ozaki_dgemm_blas_ref(OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS, rem, rem, nb, -1,
          ref + l21, arena_n, ref + l21, arena_n, 1, ref + panel, arena_n, 16,
          OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_ENCODE_U32_BITOPS, 0), "Cholesky reference");
    CHECK(!memcmp(arena, ref, raw), "Cholesky A=B vs C11");

    for (int truncated = 0; truncated < 2; ++truncated) {
        memcpy(arena, initial, raw);
        opt.collect_timeline = truncated ? OZAKI_METAL_TIMELINE_FUSED : OZAKI_METAL_TIMELINE_STAGES;
        if (truncated) {
            opt.schedule = OZAKI_METAL_SERIAL_PANELS;
            opt.panel_rows = 96;
        }
        CHECK(!submit_trailing(ctx, arena, bytes, rem, opt, &job) && job, "timeline submit");
        ozaki_metal_stage_event_t ev[65];
        memset(ev, 0x5A, sizeof(ev));
        size_t cap = truncated ? 3 : 64;
        info = (ozaki_metal_gemm_info_t){.profile = {.events = ev, .event_capacity = cap}};
        CHECK(!ozaki_metal_async_gemm_wait(job, &info), "timeline wait");
        size_t n = info.profile.event_count;
        CHECK(truncated ? n > cap : (n > 0 && n < cap), "timeline capacity=%zu count=%zu", cap, n);
        size_t written = n < cap ? n : cap;
        for (size_t k = 0; k < written; ++k) {
            CHECK(ev[k].stage >= OZAKI_METAL_STAGE_VALIDATE && ev[k].stage <= OZAKI_METAL_STAGE_GEMM_MOD_I32 &&
                  ev[k].source >= OZAKI_METAL_TIME_CPU_WALL && ev[k].source <= OZAKI_METAL_TIME_COMMAND_BUFFER_WALL &&
                  isfinite(ev[k].start_ms) && isfinite(ev[k].end_ms) && ev[k].end_ms >= ev[k].start_ms - 1e-6,
                  "timeline event[%zu] stage=%d source=%d", k, ev[k].stage, ev[k].source);
        }
        CHECK(ev[written].stage == 0x5A5A5A5A, "timeline sentinel capacity=%zu", cap);
    }
    free(arena);
    free(ref);
    free(initial);
}

static void pattern(double *dst, size_t n, int modulus, int exponent) {
    for (size_t i = 0; i < n; ++i)
        dst[i] = ldexp((double)((int)(i % modulus) - modulus / 2), exponent);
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
    gemm_layout l = layout(4096, 24, 4096, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 0, 0, 3);
    d_case d = d_alloc(l, HEAP);
    const size_t bytes = elements(l.c) * sizeof(double);
    double *initial = test_buffer(bytes, HEAP);
    pattern(d.a, elements(l.a), 19, -7);
    pattern(d.b, elements(l.b), 11, -4);
    pattern(initial, elements(l.c), 7, -2);
    memcpy(d.ref, initial, bytes);
    memcpy(d.c, initial, bytes);
    char *saved = saved_env("OZAKI_METAL_PANEL_TILED");
    ozaki_metal_gemm_options_t opt = metal_options(16);
    ozaki_metal_gemm_info_t full = {0}, split = {0};
    test_env("OZAKI_METAL_PANEL_TILED", "0");
    int rc = d_run(ctx, d, -0.75, 0.125, d.ref, &opt, &full);
    CHECK(!rc && full.profile.panel_count == 1, "explicit full rc=%d panels=%d", rc, full.profile.panel_count);
    test_env("OZAKI_METAL_PANEL_TILED", NULL);
    rc = d_run(ctx, d, -0.75, 0.125, d.c, &opt, &split);
    CHECK(!rc && split.profile.panel_count == 2 && split.profile.panel_rows == 2048,
          "balanced rc=%d panels=%d rows=%d", rc, split.profile.panel_count, split.profile.panel_rows);
    CHECK(!memcmp(d.ref, d.c, bytes), "balanced vs full matrix with alpha/beta and padding");

    d.a[elements(l.a) - 1] = NAN;
    memcpy(d.c, initial, bytes);
    check_rejected(ctx, d, -0.75, 0.125, opt, NULL, "late panel NaN");
    restore_env("OZAKI_METAL_PANEL_TILED", saved);
    free(initial);
    d_free(d);
    ozaki_metal_destroy(ctx);
}

static const char *const block_dim = "OZAKI_METAL_LARGE_BLOCK_DIM";

/* Preserve C0 and compare the entire output, including ld padding, with
 * the corresponding unblocked GPU invocation. */
static void check_blocked(ozaki_metal_ctx_t *ctx, d_case d, const char *block,
                          double alpha, double beta, ozaki_metal_gemm_options_t opt,
                          ozaki_metal_gemm_info_t *info) {
    gemm_layout l = d.l;
    const size_t bytes = elements(l.c) * sizeof(double);
    memcpy(d.ref, d.c, bytes);
    test_env(block_dim, NULL);
    int ref_rc = d_run(ctx, d, alpha, beta, d.ref, &opt, NULL);
    test_env(block_dim, block);
    int rc = d_run(ctx, d, alpha, beta, d.c, &opt, info);
    CHECK(!rc && !ref_rc && !memcmp(d.ref, d.c, bytes),
          "block=%s %dx%dx%d layout=%d/%d/%d alpha=%g beta=%g rc=%d/%d",
          block, l.m, l.n, l.k, l.order, l.ta, l.tb, alpha, beta, rc, ref_rc);
}

static void test_blocked_layouts(ozaki_metal_ctx_t *ctx) {
    const double factors[][2] = {{1, 0}, {-1, 1}, {0.1, -2.5}, {0.5, -1}};
    for (int j = 0; j < REAL_LAYOUTS; ++j) {
        gemm_layout l = layout_at(j, REAL_LAYOUTS, 300, 250, 270, 7, 5, 9);
        d_case raw = d_buffers(l, HEAP, elements(l.b), 3);
        for (size_t i = 0; i < elements(l.a) + 3; ++i) raw.a[i] = ldexp((int)((i * 13 + 5) % 31) - 15, -6);
        for (size_t i = 0; i < elements(l.b) + 3; ++i) raw.b[i] = ldexp((int)((i * 17 + 3) % 29) - 14, -6);
        for (size_t i = 0; i < elements(l.c) + 3; ++i) raw.c[i] = ldexp((int)((i * 7 + 1) % 23) - 11, -3);
        const size_t bytes = (elements(l.c) + 3) * sizeof(double);
        memcpy(raw.ref, raw.c, bytes);
        const double *ab = factors[j % ARRAY_LEN(factors)];
        ozaki_metal_gemm_info_t info = {0};
        check_blocked(ctx, shifted(raw), "128", ab[0], ab[1], metal_options(16), &info);
        CHECK(info.profile.panel_count == 6, "layout=%d output tiles=%d", j, info.profile.panel_count);
        CHECK(!memcmp(raw.ref, raw.c, bytes), "layout=%d prefix and suffix canaries", j);
        d_free(raw);
    }

    /* One K tile reuses B on tall outputs and A on wide outputs. */
    for (int tall = 1; tall >= 0; --tall) {
        gemm_layout l = row_nn(tall ? 300 : 100, tall ? 100 : 300, 96);
        d_case d = d_alloc(l, HEAP);
        pattern(d.a, elements(l.a), 29, -6);
        pattern(d.b, elements(l.b), 31, -6);
        memset(d.c, 0, elements(l.c) * sizeof(double));
        ozaki_metal_gemm_info_t info = {0};
        check_blocked(ctx, d, "128", 1, 0, metal_options(16), &info);
        CHECK(info.profile.panel_count == 3, "rectangular %dx%d panels=%d", l.m, l.n, info.profile.panel_count);
        d_free(d);
    }
}

static void test_blocked_modes(ozaki_metal_ctx_t *ctx) {
    gemm_layout l = row_nn(256, 256, 384);
    d_case d = d_alloc(l, PAGE_ALIGNED);
    const size_t bytes = elements(l.c) * sizeof(double);
    double *initial = test_buffer(bytes, PAGE_ALIGNED);
    pattern(d.a, elements(l.a), 37, -7);
    pattern(d.b, elements(l.b), 41, -7);
    pattern(initial, elements(l.c), 19, -4);
    const struct {
        int scale, encode;
        double alpha, beta;
    } cases[] = {
        {OZAKI_SCALE_FAST, OZAKI_METAL_GPU, 1, 0},
        {OZAKI_SCALE_FAST, OZAKI_METAL_GPU, -1, 1},
        {OZAKI_SCALE_ACCU, OZAKI_METAL_GPU, 0.1, -2},
        {OZAKI_SCALE_FAST, OZAKI_METAL_GPU, 0.25, 0.5},
        {OZAKI_SCALE_FAST, OZAKI_METAL_CPU, 1, 0}
    };
    for (size_t i = 0; i < ARRAY_LEN(cases); ++i) {
        memcpy(d.c, initial, bytes);
        ozaki_metal_gemm_options_t opt = metal_options(16);
        opt.scale_mode = cases[i].scale;
        opt.encode_backend = cases[i].encode;
        ozaki_metal_gemm_info_t info = {0};
        check_blocked(ctx, d, "128", cases[i].alpha, cases[i].beta, opt, &info);
        check_no_copy(info);
    }

    memcpy(d.c, initial, bytes);
    reject_injection(ctx, d, d.a + elements(l.a) - 1, NAN, 16, 0.5, "last A tile");
    reject_injection(ctx, d, d.b + elements(l.b) - 1, INFINITY, 16, 0.5, "last B tile");
    d.c[elements(l.c) - 1] = NAN;
    ozaki_metal_gemm_options_t opt = metal_options(16);
    check_rejected(ctx, d, 1, 0.5, opt, NULL, "last C tile");
    CHECK(!d_run(ctx, d, 1, 0, d.c, &opt, NULL) && isfinite(d.c[elements(l.c) - 1]),
          "beta=0 ignores NaN in last C tile");
    free(initial);
    d_free(d);
}

static void test_blocked_safe_k(ozaki_metal_ctx_t *ctx) {
    gemm_layout l = row_nn(128, 64, 2311);
    d_case d = d_alloc(l, HEAP);
    pattern(d.a, elements(l.a), 17, -7);
    pattern(d.b, elements(l.b), 19, -7);
    memset(d.c, 0, elements(l.c) * sizeof(double));
    ozaki_metal_gemm_info_t info = {0};
    check_blocked(ctx, d, "1152", 1, 0, metal_options(16), &info);
    d_free(d);
    const int kb = ozaki_metal_max_safe_k_block(ctx);
    const int sm = info.profile.tile_m, sn = info.profile.tile_n;
    CHECK(kb > 0 && sm > 0 && sn > 0, "safe K=%d tile=%dx%d", kb, sm, sn);
    if (kb <= 0 || sm <= 0 || sn <= 0) return;
    /* 1152 + 1152 + 7, with the last K block padded to 32. */
    const int expected = 2 * (1 + 1151 / kb) + (1 + 31 / kb);
    const uint64_t m_groups = (l.m + sm - 1) / sm;
    const uint64_t n_pad = round_up_sz(l.n, sn);
    const uint64_t reads = 16 * m_groups * n_pad * (1152 + 1152 + 32);
    CHECK(info.profile.k_block_count == expected, "K blocks=%d expected=%d", info.profile.k_block_count, expected);
    if (kb == 1024) CHECK(info.profile.k_block_count == 5, "K=1024 splits into 2+2+1");
    CHECK(info.profile.b_read_bytes_estimate == reads, "B reads=%llu expected=%llu",
          (unsigned long long)info.profile.b_read_bytes_estimate, (unsigned long long)reads);
    if (sm == 32 && sn == 32) CHECK(info.profile.b_read_bytes_estimate == 9568256ULL, "32x32 B reads");
}

static void test_blocked_workspace(ozaki_metal_ctx_t *ctx) {
    enum { M = 256, N = 256, K = 384 };
    gemm_layout l = row_nn(M, N, K);
    d_case raw = d_buffers(l, PAGE_ALIGNED, elements(l.b), 1);
    pattern(raw.a, M * K + 1, 23, -6);
    pattern(raw.b, K * N + 1, 29, -6);
    pattern(raw.c, M * N + 1, 13, -4);
    test_env(block_dim, "128");
    const uint64_t vectors = (M + N) * (K + sizeof(int32_t));
    const uint64_t u64_bound = M * N * sizeof(uint64_t);
    const uint64_t i32_bound = M * N * sizeof(int32_t);
    for (int offset = 1; offset >= 0; --offset) {
        d_case d = offset ? shifted(raw) : raw;
        ozaki_metal_gemm_options_t opt = metal_options(16);
        ozaki_metal_gemm_info_t fast = {0}, accu = {0};
        CHECK(!d_run(ctx, d, 1, 0.5, d.c, &opt, &fast), "FAST workspace offset=%d", offset);
        opt.scale_mode = OZAKI_SCALE_ACCU;
        CHECK(!d_run(ctx, d, 1, 0.5, d.c, &opt, &accu), "ACCU workspace offset=%d", offset);
        const uint64_t a = accu.profile.workspace_bytes, f = fast.profile.workspace_bytes;
        if (offset) {
            CHECK(accu.profile.actual_scale_backend == OZAKI_METAL_CPU && a == f + vectors + u64_bound,
                  "host ACCU bytes=%llu expected=%llu", (unsigned long long)a,
                  (unsigned long long)(f + vectors + u64_bound));
        } else {
            /* Safe K enables a private int32 bound instead of the full uint64 scratch. */
            const uint64_t minimum = vectors + i32_bound;
            CHECK(accu.profile.actual_scale_backend == OZAKI_METAL_GPU && a >= minimum &&
                  a > f + i32_bound && a < f + minimum + u64_bound,
                  "GPU ACCU bytes=%llu FAST=%llu", (unsigned long long)a, (unsigned long long)f);
        }
    }
    d_free(raw);
}

static void test_blocked_timeline(ozaki_metal_ctx_t *ctx) {
    enum { N = 257, capacity = 16 };
    d_case d = d_alloc(row_nn(N, N, N), HEAP);
    for (int i = 0; i < N * N; ++i) {
        d.a[i] = 2;
        d.b[i] = 1;
        d.c[i] = 3;
    }
    ozaki_metal_gemm_options_t opt = metal_options(14);
    opt.collect_timeline = OZAKI_METAL_TIMELINE_FUSED;
    ozaki_metal_stage_event_t events[capacity + 1] = {0};
    events[capacity].stage = 0x5A5A5A5A;
    ozaki_metal_gemm_info_t info = {.profile = {.events = events, .event_capacity = capacity}};
    check_blocked(ctx, d, "64", 1, 0.5, opt, &info);
    CHECK(info.profile.event_capacity == capacity && info.profile.event_count == 128 &&
          events[capacity].stage == 0x5A5A5A5A, "FUSED bounded capture cap=%zu count=%zu sentinel=%x",
          info.profile.event_capacity, info.profile.event_count, events[capacity].stage);
    CHECK(d.c[0] == 515.5, "FUSED C[0]=%.17g", d.c[0]);
    d_free(d);
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
/* The first failed command buffer leaves C intact. Failure on the third
 * drains two in-flight tiles. A clean call must still update the full output. */
static void test_blocked_failures(ozaki_metal_ctx_t *ctx) {
    enum { N = 128, K = 64 };
    test_env(block_dim, "64");
    d_case d = d_alloc(row_nn(N, N, K), PAGE_ALIGNED);
    for (int i = 0; i < N * K; ++i) d.a[i] = d.b[i] = 1;
    for (int i = 0; i < N * N; ++i) d.ref[i] = 7;
    ozaki_metal_gemm_options_t opt = metal_options(14);
    opt.scale_backend = OZAKI_METAL_CPU;
    const int failures[] = {1, 3, 0};
    for (size_t t = 0; t < ARRAY_LEN(failures); ++t) {
        const int fail = failures[t];
        memcpy(d.c, d.ref, N * N * sizeof(double));
        ozaki_metal_set_fail_blocked_cb_after_for_test(fail);
        int rc = d_run(ctx, d, 1, 1, d.c, &opt, NULL);
        ozaki_metal_set_fail_blocked_cb_after_for_test(0);
        int updated = 0, intact = 0;
        for (int i = 0; i < N * N; ++i) {
            updated += d.c[i] == 71;
            intact += d.c[i] == 7;
        }
        int expected = fail ? (fail - 1) * 64 * 64 : N * N;
        CHECK(rc == (fail ? -3 : 0) && updated == expected && updated + intact == N * N,
              "DGEMM CB=%d rc=%d updated=%d intact=%d", fail, rc, updated, intact);
        if (fail == 1) CHECK(!memcmp(d.c, d.ref, N * N * sizeof(double)), "CB 1 pre-write");
    }
    d_free(d);

    const char *zblock = "OZAKI_METAL_Z2M_LARGE_BLOCK_DIM";
    char *saved = saved_env(zblock);
    test_env(zblock, "64");
    const ozaki_complex64_t one = {1, 0};
    ozaki_complex64_t *a = test_buffer(N * K * sizeof(*a), PAGE_ALIGNED);
    ozaki_complex64_t *b = test_buffer(K * N * sizeof(*b), PAGE_ALIGNED);
    ozaki_complex64_t *c = test_buffer(N * N * sizeof(*c), PAGE_ALIGNED);
    for (int i = 0; i < N * K; ++i) a[i] = b[i] = one;
    ozaki_metal_zgemm_options_t zopt;
    ozaki_zgemm_options_init(&zopt);
    zopt.backend = OZAKI_BACKEND_METAL;
    zopt.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
    zopt.s = 18;
    for (int trial = 0; trial < 2; ++trial) {
        const int fail = trial ? 0 : 3;
        for (int i = 0; i < N * N; ++i) c[i] = (ozaki_complex64_t){7, 1};
        ozaki_metal_zgemm_set_fail_blocked_cb_after_for_test(fail);
        int rc = ozaki_metal_zgemm_blas(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                    N, N, K, one, a, K, b, N, one, c, N, &zopt, NULL);
        ozaki_metal_zgemm_set_fail_blocked_cb_after_for_test(0);
        int updated = 0, intact = 0;
        for (int i = 0; i < N * N; ++i) {
            updated += c[i].re == 71 && c[i].im == 1;
            intact += c[i].re == 7 && c[i].im == 1;
        }
        CHECK(rc == (fail ? -3 : 0) && updated == (fail ? 8192 : N * N) && updated + intact == N * N,
              "2M ZGEMM CB=%d rc=%d updated=%d intact=%d", fail, rc, updated, intact);
    }
    free(a);
    free(b);
    free(c);
    restore_env(zblock, saved);
}

static void test_staging_oom(ozaki_metal_ctx_t *ctx) {
    enum { N = 128, mat = N * N };
    const size_t bytes = mat * sizeof(double);
    CHECK(bytes >= get_page_size() && bytes % get_page_size() == 0, "128x128 page multiple");
    ozaki_metal_gemm_options_t opt = metal_options(14);
    gemm_layout l = row_nn(N, N, N);
    /* Slice 0 is NoCopy. Slice 1 starts one double past a page boundary and
     * requires staging. Use independent allocations for the pointer API. */
    d_case first = d_alloc(l, PAGE_ALIGNED);
    d_case storage = d_buffers(l, PAGE_ALIGNED, mat, 1);
    d_batch strided = batch_alloc(l, 2, PAGE_ALIGNED, 1, 1, 1);
    for (int use_stride = 0; use_stride < 2; ++use_stride) {
        d_case x = use_stride ? strided.first : first;
        d_case y = use_stride ? slice(strided, 1) : shifted(storage);
        const double *a[2] = {x.a, y.a}, *b[2] = {x.b, y.b};
        double *c[2] = {x.c, y.c};
        for (int i = 0; i < mat; ++i) {
            x.a[i] = x.b[i] = y.b[i] = 1;
            y.a[i] = 2;
            y.c[i] = y.ref[i] = 14;
        }
        if (!use_stride) {
            ozaki_metal_trim_workspace(ctx);
            ozaki_metal_set_fail_stage_alloc_after_for_test(1);
            int rc = d_run(ctx, y, 1, 0.5, y.c, &opt, NULL);
            ozaki_metal_set_fail_stage_alloc_after_for_test(0);
            CHECK(rc == -2 && !memcmp(y.c, y.ref, bytes), "single staging OOM rc=%d", rc);
        } else {
            x.a[mat] = x.b[mat] = x.c[mat] = -999;
        }
        for (int recover = 0; recover < 2; ++recover) {
            /* Restore both C inputs before retry because beta is nonzero. */
            for (int i = 0; i < mat; ++i) {
                x.c[i] = 10;
                y.c[i] = 14;
            }
            if (!recover) {
                ozaki_metal_trim_workspace(ctx);
                ozaki_metal_set_fail_stage_alloc_after_for_test(1);
            }
            int rc = use_stride
                ? run_batch(ctx, strided, 1, 0.5, opt, NULL)
                : ozaki_metal_dgemm_batch(ctx, l.order, l.ta, l.tb, N, N, N, 1, a, N, b, N, 0.5, c, N, 2, &opt, NULL);
            ozaki_metal_set_fail_stage_alloc_after_for_test(0);
            int correct = 0;
            for (int i = 0; i < mat; ++i)
                correct += x.c[i] == 133 && y.c[i] == (recover ? 263 : 14);
            CHECK(rc == (recover ? 0 : -2) && correct == mat,
                  "batch stride=%d recovery=%d rc=%d correct=%d", use_stride, recover, rc, correct);
            if (!recover) CHECK(!memcmp(y.c, y.ref, bytes), "late OOM preserves second slice");
            if (use_stride) CHECK(x.c[mat] == -999, "late OOM preserves stride gap");
        }
    }
    d_free(first);
    d_free(storage);
    d_free(strided.first);
}
#endif

static void test_broadcast_workspace(ozaki_metal_ctx_t *ctx) {
    enum { M = 192, N = 64, K = 224, count = 3 };
    /* The one-element offset forces staging of every input and output.
     * A and B are broadcast, so their staging cost is independent of count. */
    gemm_layout l = row_nn(M, N, K);
    double *a = test_buffer((M * K + 1) * sizeof(double), PAGE_ALIGNED);
    double *b = test_buffer((K * N + 1) * sizeof(double), PAGE_ALIGNED);
    double *c = test_buffer((count * M * N + 1) * sizeof(double), PAGE_ALIGNED);
    for (int i = 1; i <= M * K; ++i) a[i] = 1;
    for (int i = 1; i <= K * N; ++i) b[i] = 1;
    for (int i = 1; i <= count * M * N; ++i) c[i] = NAN;

    d_batch batch = {{l, a + 1, b + 1, c + 1, NULL}, count, 0, 0, M * N};
    ozaki_metal_gemm_info_t info = {0};
    ozaki_test_batch_limits(32, 2, 0);
    int rc = run_batch(ctx, batch, 1, 0, metal_options(8), &info);
    ozaki_test_batch_limits(0, 0, -1);
    CHECK(!rc && info.actual_backend == OZAKI_BACKEND_METAL && info.actual_s == 8,
          "broadcast staging rc=%d backend=%d s=%d", rc, info.actual_backend, info.actual_s);
    CHECK(info.profile.panel_count == 2, "broadcast staging chunks=%d", info.profile.panel_count);
    /* Two outputs fit per chunk. Each plane spans a multiple of 2048
     * bytes and needs 256 bytes of padding to avoid cache-set aliasing. */
    enum { chunk = 2, planes = chunk * 8 * (M * K + K * N + M * N + 3 * 256) };
    const size_t staging = (M * K + K * N + chunk * M * N) * sizeof(double);
    const size_t shifts = chunk * (M + N) * sizeof(int32_t);
    const size_t expected = planes + staging + shifts + 256; /* minimum status allocation */
    CHECK(expected == 1784064 && info.profile.workspace_bytes == expected,
          "broadcast staging bytes=%llu expected=%zu", (unsigned long long)info.profile.workspace_bytes, expected);
    for (int i = 1; i <= count * M * N; ++i) {
        if (c[i] == K) continue;
        CHECK(0, "broadcast C[%d]=%a expected %d", i - 1, c[i], K);
        break;
    }
    free(a);
    free(b);
    free(c);
}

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
    printf("=== Metal DGEMM, dispatch, batching and async (%s, tile=%dx%d/%dsg) ===\n",
           dev_name, sm, sn, nsg);
    uint64_t rng = 0xfeedfacecafebeefULL;
    test_options(ctx);
    test_layouts(ctx);
    test_rounding(ctx);
    test_schedules(ctx);
    test_empty_products(ctx);
    test_aliasing(ctx);
    test_nonfinite(ctx);
    test_cpu_dispatch(ctx);
    test_batch_strides(ctx, &rng);
    test_batch_pointers(ctx, &rng);
    test_batch_nonfinite(ctx);
    test_async(ctx);
    test_pipelined(ctx);
    test_padded_pipeline(ctx);
    test_pipeline_tails(ctx);
    test_pso_reset(ctx);
    test_vec4(ctx);
    test_concurrent_encode(ctx);
    test_panel_alias(ctx);
    test_prepared_underflow(ctx);
    test_unused_options(ctx);
    test_epilogue(ctx, 14, 12001);
    CHECK(!ozaki_metal_check_buffer_paths_for_test(ctx), "buffer reuse, triangular updates and async");
    test_epilogue(ctx, 8, 13001);
    test_batch_layouts(ctx);
    test_batch_shapes(ctx);
    test_batch_limits(ctx);
    test_batch_chunk_errors(ctx, 0);
    test_batch_chunk_errors(ctx, 1);
    test_broadcast_workspace(ctx);

    char *saved = saved_env(block_dim);
    test_blocked_layouts(ctx);
    test_blocked_modes(ctx);
    test_blocked_safe_k(ctx);
    test_blocked_workspace(ctx);
    test_blocked_timeline(ctx);
#ifdef OZAKI_ENABLE_TEST_HOOKS
    test_blocked_failures(ctx);
#endif
    restore_env(block_dim, saved);
#ifdef OZAKI_ENABLE_TEST_HOOKS
    test_staging_oom(ctx);
#endif
    test_resource_profile_panels();
    ozaki_metal_trim_workspace(ctx);
    ozaki_metal_destroy(ctx);
    printf("Metal DGEMM: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures != 0;
}
