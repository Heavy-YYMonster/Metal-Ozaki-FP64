#include "ozaki_mxp_kernel_test.h"

using namespace mxp_test;

extern "C" int ozaki_zmxp_scratch_limit_for_test(uint64_t bytes, int *retries);

static void test_trtri_budget(Context *ctx) {
    constexpr int n = 1536, nb = 256;
    uint64_t s = 0x794d304ebb33a193ULL;
    ScopedEnv trtri("OZAKI_ZMXP_TRTRI"), resident(Api<Z>::resident);
    trtri.set("1");
    for (bool chol : {false, true}) {
        Problem<Z> p(n, chol);
        p.fill(s);
        p.random_rhs(s);
        for (const char *mode : {"f32", "f16"}) {
            resident.set(mode);
            ozaki_zmxp_trim_workspace(ctx);
            // Two 16-bit planes per classic 4M pack. Cholesky uses L21 only,
            // whereas LU also needs the right-hand strip U12.
            const uint64_t capacity = 4u * nb * (n - nb) * (chol ? 1u : 2u);
            ozaki_zmxp_scratch_limit_for_test(capacity, nullptr);
            auto opts = options<Z>(F16, nb);
            opts.zgemm_mode = OZAKI_ZMXP_GEMM_4M;
            opts.solver_opts.trailing_backend = OZAKI_BACKEND_METAL;
            opts.target_hpl_err = 0.003;
            const auto info = p.check(ctx, opts, 1, opts.target_hpl_err);
            int retries = 0;
            const int skips = ozaki_zmxp_scratch_limit_for_test(UINT64_MAX, &retries);
            CHECK(info.final_hpl_err <= opts.target_hpl_err && skips + retries > 0,
                  "%s %s TRTRI budget HPL=%.3e skips=%d retries=%d",
                  p.op(), mode, info.final_hpl_err, skips, retries);
        }
    }
    ozaki_zmxp_trim_workspace(ctx);
}

static void test_resident(Context *ctx, uint64_t &s) {
    const int bf16 = Api<Z>::bf16(ctx);
    ScopedEnv trtri("OZAKI_ZMXP_TRTRI"), resident(Api<Z>::resident);
    for (int n : {256, 512, 1536}) {
        for (bool chol : {false, true}) {
            Problem<Z> p(n, chol, n == 256 ? 2 : 1);
            p.fill(s);
            p.random_rhs(s);
            for (int prec : {F16, BF16}) {
                if (prec == BF16 && !bf16) continue;
                resident.set(prec == F16 ? "f16" : "bf16");
                for (int on = 0; on <= (n == 1536); ++on) {
                    trtri.set(on ? "1" : "0");
                    auto opts = options<Z>(prec, n == 1536 ? 256 : 0);
                    p.check(ctx, opts, 1);
                    if (n == 512) {
                        opts.zgemm_mode = OZAKI_ZMXP_GEMM_4M;
                        p.check(ctx, opts, 1);
                    }
                }
            }
        }
    }
}

static void test_arena(Context *ctx) {
    test_krylov_workspace<Z>(ctx);
    CHECK(ozaki_zmxp_mapped_workspace_for_test(ctx),
          "heap/mmap backing switches evict old buffers and trim unmaps both planes");
}

int main(int argc, char **argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (argc > 2 || (argc == 2 && mode != "--thread-discipline-only" && mode != "--stress-2048" &&
                     mode != "--krylov-workspace-only" && mode != "--trtri-budget-only")) {
        fprintf(stderr, "Unknown or extra test selector %s\n", argv[1]);
        return 2;
    }
    if (mode == "--thread-discipline-only") {
        test_thread_discipline<Z>();
        return finish("ZMxP threads");
    }
    char err[512]{};
    Context *ctx = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err, sizeof(err));
    if (!ctx) {
        fprintf(stderr, "Metal context creation failed %s\n", err);
        return 1;
    }
    if (mode == "--krylov-workspace-only") {
        test_arena(ctx);
    } else if (mode == "--trtri-budget-only") {
        test_trtri_budget(ctx);
    } else {
        test_thread_discipline<Z>();
        test_contracts<Z>(ctx);
        test_direct_kernels<Z>(ctx);
        uint64_t sweep = 0xCAFEBABE12345678ULL;
        test_sweep<Z>(ctx, sweep);
        test_trtri<Z>(ctx, sweep);
        test_resident(ctx, sweep);
        test_trtri_budget(ctx);
        test_escalation<Z>(ctx, mode == "--stress-2048" ? 2048 : 512);
        uint64_t s = 0x777788889999AAAAULL;
        test_failures<Z>(ctx, s);
        test_modes<Z>(ctx, s);
        test_arena(ctx);
    }
    ozaki_zmxp_trim_workspace(ctx);
    ozaki_metal_destroy(ctx);
    return finish("ZMxP");
}
