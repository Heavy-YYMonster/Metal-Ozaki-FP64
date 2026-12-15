#include "ozaki_mxp_kernel_test.h"
#include "ozaki_smirnov.h"
#include "../../csrc/metal/ozaki_metal_internal.h"

#include <atomic>
#include <climits>
#include <pthread.h>
#include <sched.h>

using namespace mxp_test;

extern "C" {
int ozaki_mxp_arena_layout_for_test(
    int n, int prec, size_t max_buffer, int *ld, size_t *bytes, size_t *diag_bytes);
int ozaki_mxp_laswp_boundary_for_test(int n);
int ozaki_mxp_factor_oom_for_test(
    Context *ctx, int n, const double *a, int lda, double *b, int ldb, int chol);
}

static void test_mxp_host_boundaries(ozaki_metal_ctx_t *ctx) {
    const struct {
        int n;
        size_t bytes_2b;
        size_t bytes_f32;
    } shapes[] = {
        {24576, UINT64_C(1211105280), UINT64_C(2419064832)},
        {32768, UINT64_C(2151677952), UINT64_C(4299161600)},
    };
    int ld = 0;
    size_t bytes = 0, diag = 0;
    for (auto [n, two_bytes, four_bytes] : shapes) {
        for (int prec : {F16, BF16, F32}) {
            const bool f32 = prec == F32;
            const size_t limit = f32 ? four_bytes : two_bytes;
            CHECK(ozaki_mxp_arena_layout_for_test(n, prec, limit, &ld, &bytes, &diag) &&
                  ld == n + (f32 ? 32 : 64) && bytes == limit &&
                  diag == (f32 ? 0u : (size_t)n * sizeof(float)),
                  "N=%d prec=%d arena layout", n, prec);
            CHECK(!ozaki_mxp_arena_layout_for_test(n, prec, limit - 1u, &ld, &bytes, &diag),
                  "N=%d prec=%d arena above device limit", n, prec);
        }
        CHECK(ozaki_mxp_laswp_boundary_for_test(n), "N=%d LASWP pivot to final row", n);
    }
    CHECK(!ozaki_mxp_arena_layout_for_test(INT_MAX, OZAKI_MXP_PREC_FP16, SIZE_MAX, &ld, &bytes, &diag),
          "arena alignment overflow rejected");
    const double A[] = {4.0, 1.0, -99.0, 1.0, 3.0, -88.0};
    const double rhs[] = {6.0, 7.0, -77.0};
    const auto opts = options<double>(F16);
    for (int chol = 0; chol < 2; ++chol) {
        ozaki_mxp_trim_workspace(ctx);
        double B[3];
        memcpy(B, rhs, sizeof(B));
        CHECK(ozaki_mxp_factor_oom_for_test(ctx, 2, A, 3, B, 3, chol) == -2,
              "%s returns allocation failure to C", chol ? "Cholesky" : "LU");
        CHECK(memcmp(B, rhs, sizeof(B)) == 0, "%s failed solve preserves B", chol ? "Cholesky" : "LU");
        CHECK(ozaki_mxp_cached_workspace_bytes_for_test() == 0,
              "%s failed solve leaves no workspace cached", chol ? "Cholesky" : "LU");
        ozaki_mxp_info_t info{};
        const auto solve = chol ? Api<double>::chol : Api<double>::lu;
        const int rc = solve(ctx, 2, 1, A, 3, B, 3, &opts, &info);
        CHECK(rc == 0 && info.stage_used == 1 &&
              std::abs(B[0] - 1.0) <= 1e-14 && std::abs(B[1] - 2.0) <= 1e-14 && B[2] == rhs[2],
              "%s retry after allocation failure", chol ? "Cholesky" : "LU");
    }
    ozaki_mxp_trim_workspace(ctx);
}

static void test_resident(Context *ctx, uint64_t &s) {
    const int bf16 = Api<double>::bf16(ctx);
    ScopedEnv resident(Api<double>::resident);
    // 1000 = 5 * 192 + 40 also covers the uneven final panel.
    for (int n : {1024, 1000}) {
        Problem<double> lu(n, false), chol(n, true);
        lu.fill(s);
        chol.fill(s);
        lu.random_rhs(s);
        chol.x = lu.x;
        chol.compute_rhs();
        for (int prec : {F16, BF16, F32}) {
            if ((prec == BF16 && !bf16) || (prec == F32 && n == 1024)) continue;
            resident.set(prec == F16 ? "f16" : prec == BF16 ? "bf16" : "f32");
            const auto opts = options<double>(prec, n == 1024 ? 256 : 192);
            lu.check(ctx, opts, 1);
            chol.check(ctx, opts, 1);
        }
    }
}

static void test_fp8(Context *ctx, uint64_t &s) {
    const int fp8 = Api<double>::fp8(ctx);
    CHECK(fp8 == 0 || fp8 == 1, "FP8 capability probe");
    const int expected = fp8 ? F8 : F16;
    ScopedEnv precision(Api<double>::prec);
    precision.set(nullptr);
    for (int n : {512, 1024}) {
        // Values beyond the E4M3 range exercise per-panel scaling.
        Problem<double> lu(n, false), chol(n, true);
        lu.fill(s, 1e4);
        chol.fill(s, 1e4);
        lu.random_rhs(s);
        chol.x = lu.x;
        chol.compute_rhs();
        if (n == 512)
            CHECK(lu.check(ctx, options<double>(), 1).stage1_prec_used == F16, "AUTO must use FP16");
        precision.set("fp8");
        const auto opts = options<double>(Auto, 128);
        for (auto *p : {&lu, &chol}) {
            const auto info = p->check(ctx, opts, 1);
            CHECK(info.stage1_prec_used == expected, "%s n=%d FP8 request got %d, expected %d",
                  p->op(), n, info.stage1_prec_used, expected);
        }
    }
    printf("FP8 E4M3 requests on LU and Cholesky used %s\n", fp8 ? "FP8" : "FP16 fallback");
}

static void test_arena(Context *ctx) {
    test_krylov_workspace<double>(ctx);
    CHECK(ozaki_mxp_arena_backing_for_test(ctx) && !ozaki_mxp_cached_workspace_bytes_for_test(),
          "budget rejection and heap/mmap switches evict old buffers and trim unmaps the final plane");
}

static bool populate_fastmm_cache(Context *ctx) {
    constexpr int n = 256, count = n * n;
    std::vector<double> storage(3 * count);
    double *a = storage.data(), *b = a + count, *c = b + count;
    for (int i = 0; i < n; ++i) a[i * n + i] = 1;
    for (int i = 0; i < count; ++i) b[i] = i % 7 + 1;
    const int rc = ozaki_metal_dgemm_fastmm(
        ctx, n, n, n, 1, a, n, b, n, 0, c, n, 16, OZAKI_FASTMM_ALGO_WINOGRAD, nullptr);
    return !rc && !memcmp(b, c, count * sizeof(*b));
}

static bool populate_solver_caches(Context *ctx) {
    // The complex IR cache starts at 16 MiB, the size of its 1024² work matrix.
    constexpr int n = 256, nir = 1024;
    std::vector<double> a(n * n), b(n, 1);
    std::vector<Z> za(nir * nir), zb(nir, Z{1, -1});
    for (int i = 0; i < n; ++i) {
        a[i * n + i] = 1;
        za[i * n + i].re = 1;
    }
    const auto mxp = options<double>(F16, 64);
    const auto zmxp = options<Z>(F16, 64);
    ozaki_mxp_info_t info{};
    ozaki_zmxp_info_t zinfo{};
    bool ok = !Api<double>::chol(ctx, n, 1, a.data(), n, b.data(), n, &mxp, &info) && info.stage_used == 1;
    ok &= !Api<Z>::chol(ctx, n, 1, za.data(), n, zb.data(), n, &zmxp, &zinfo) && zinfo.stage_used == 1;
    for (int i = 0; i < n; ++i) ok &= b[i] == 1 && zb[i].re == 1 && zb[i].im == -1;

    std::fill(za.begin(), za.end(), Z{});
    std::fill(zb.begin(), zb.end(), Z{1, -1});
    for (int i = 0; i < nir; ++i) za[i * nir + i].re = 1;
    ok &= !ozaki_metal_zposv_ir(ctx, nir, 1, za.data(), nir, zb.data(), nir, nullptr, nullptr);
    for (auto v : zb) ok &= v.re == 1 && v.im == -1;
    return ok;
}

static void check_workspace_occupancy(int populated) {
    const uint64_t occupied[] = {
        ozaki_smirnov_cached_workspace_bytes_for_test(),
        ozaki_mxp_cached_workspace_bytes_for_test(),
        ozaki_zmxp_cached_workspace_bytes_for_test(),
        ozaki_zsolver_cached_workspace_bytes_for_test(),
    };
    const char *names[] = {"FastMM", "MxP", "ZMxP", "complex IR"};
    for (size_t i = 0; i < sizeof(occupied) / sizeof(occupied[0]); ++i) {
        CHECK((occupied[i] != 0) == populated, "%s retained %llu bytes, expected %s",
              names[i], (unsigned long long)occupied[i], populated ? "a populated cache" : "zero");
    }
}

struct cache_worker {
    ozaki_metal_ctx_t *ctx;
    std::atomic<bool> started{false};
    int ok = 0;
};

static void *use_workspace_while_trimming(void *arg) {
    auto *worker = static_cast<cache_worker *>(arg);
    worker->started.store(true, std::memory_order_release);
    worker->ok = populate_fastmm_cache(worker->ctx) && populate_solver_caches(worker->ctx);
    return nullptr;
}

static void test_workspace_cache_lifecycle(void) {
    puts("Testing Metal workspace trim and last-context destruction");
    check_workspace_occupancy(0);
    char err[512] = {0};
    ozaki_metal_ctx_t *first = ozaki_metal_create_with_resource_profile(
        OZAKI_METAL_TILE_32x32_1SG, "performance", err, sizeof(err));
    CHECK(first, "create 32x32 performance context: %s", err);
    if (first) {
        CHECK(populate_fastmm_cache(first) && populate_solver_caches(first), "populate performance caches");
        check_workspace_occupancy(1);
        CHECK(ozaki_metal_simulate_pressure_for_test(0) == 0, "performance ignores WARN");
        check_workspace_occupancy(1);
        CHECK(ozaki_metal_simulate_pressure_for_test(1) == 1, "performance accepts CRITICAL");
        check_workspace_occupancy(0);
        CHECK(ozaki_metal_pressure_retry_for_test(first), "a busy context is trimmed on retry");
        CHECK(ozaki_metal_zgemm_pressure_retry_for_test(first), "a busy ZGEMM state is trimmed on retry");
    }
    ozaki_metal_ctx_t *second = ozaki_metal_create_with_resource_profile(
        OZAKI_METAL_TILE_128x64_4SG, "balanced", err, sizeof(err));
    CHECK(second, "create 128x64 context: %s", err);
    const int two_contexts = first && second;
    if (two_contexts) {
        CHECK(populate_fastmm_cache(first), "32x32 FastMM result");
        CHECK(populate_fastmm_cache(second), "128x64 FastMM result");
        CHECK(ozaki_smirnov_cached_states_for_test() == 2, "distinct FastMM tiles have independent state");
        CHECK(populate_solver_caches(first), "MxP, ZMxP and complex IR results");
        check_workspace_occupancy(1);
        CHECK(ozaki_metal_simulate_pressure_for_test(0) == 1, "only balanced accepts WARN");
        check_workspace_occupancy(0);

        cache_worker worker{second};
        pthread_t thread;
        pthread_attr_t attr;
        int launched = 0;
        if (pthread_attr_init(&attr) == 0) {
            if (pthread_attr_setstacksize(&attr, 2u * 1024u * 1024u) == 0) {
                launched = pthread_create(&thread, &attr, use_workspace_while_trimming, &worker) == 0;
            }
            pthread_attr_destroy(&attr);
        }
        CHECK(launched, "start concurrent workspace user");
        if (launched) {
            while (!worker.started.load(std::memory_order_acquire)) sched_yield();
            CHECK(ozaki_metal_simulate_pressure_for_test(0) == 1, "WARN during concurrent solve");
            pthread_join(thread, nullptr);
            CHECK(worker.ok, "concurrent solve during pressure trim");
        }

        CHECK(populate_fastmm_cache(first), "32x32 FastMM result after trim");
        CHECK(populate_fastmm_cache(second), "128x64 FastMM result after trim");
        CHECK(populate_solver_caches(second), "solver results after trim");
        CHECK(ozaki_smirnov_cached_states_for_test() == 2, "distinct FastMM tiles have independent state");
        check_workspace_occupancy(1);
    }
    ozaki_metal_destroy(first);
    if (two_contexts) check_workspace_occupancy(1);
    ozaki_metal_destroy(second);
    check_workspace_occupancy(0);
    CHECK(ozaki_smirnov_cached_states_for_test() == 0, "last context frees all FastMM state");
}

int main(int argc, char **argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (argc > 2 || (argc == 2 && mode != "--thread-discipline-only" &&
                     mode != "--workspace-cache-only" && mode != "--krylov-workspace-only")) {
        fprintf(stderr, "Unknown or extra test selector %s\n", argv[1]);
        return 2;
    }
    if (mode == "--thread-discipline-only") {
        test_thread_discipline<double>();
        return finish("MxP threads");
    }
    if (mode == "--workspace-cache-only") {
        test_workspace_cache_lifecycle();
        return finish("MxP cache");
    }
    char err[512]{};
    Context *ctx = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err, sizeof(err));
    if (!ctx) {
        fprintf(stderr, "Metal context creation failed %s\n", err);
        return 1;
    }
    if (mode.empty()) {
        test_thread_discipline<double>();
        test_mxp_host_boundaries(ctx);
        test_contracts<double>(ctx);
        test_direct_kernels<double>(ctx);
        uint64_t sweep = 0xCAFEBABE12345678ULL;
        test_sweep<double>(ctx, sweep);
        test_escalation<double>(ctx);
        uint64_t s = 0x777788889999AAAAULL;
        test_failures<double>(ctx, s);
        test_modes<double>(ctx, s);
        test_trtri<double>(ctx, s);
        test_resident(ctx, s);
        test_fp8(ctx, s);
    }
    test_arena(ctx);
    ozaki_metal_destroy(ctx);
    if (mode.empty()) test_workspace_cache_lifecycle();
    return finish("MxP");
}
