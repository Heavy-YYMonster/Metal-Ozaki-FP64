#ifndef OZAKI_METAL_STATE_H
#define OZAKI_METAL_STATE_H

#include "ozaki_metal.h"
#include "ozaki_metal_internal.h"
#include "ozaki_metal_compile.h"
#include "ozaki_metal_scaling.h"
#include <mutex>
#include <string>
#include <utility>
#include <vector>

enum class CrtKernel {
    Vec4, PowerOfTwo, UpperPowerOfTwo, General, UpperGeneral, ColumnPowerOfTwo, Vec2, Count
};

struct PanelBuffers {
    id<MTLBuffer> a_f64;
    id<MTLBuffer> a_mod;
    id<MTLBuffer> c_f64;
    id<MTLBuffer> c_rem;
};

namespace ozaki::gemm {
using ActiveTile = OzakiMetalTile;
}

struct ozaki_metal_ctx {
    explicit ozaki_metal_ctx(OzakiMetalCompileLease &&lease)
        : compile_lease(std::move(lease)) {}

    // Release the lease after the context's variants and Metal handles.
    OzakiMetalCompileLease compile_lease;
    ozaki_resource_profile_t resource_profile = {};
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    mutable OzakiMetalVariants variants;
    mutable std::mutex mutex;
    mutable std::mutex budgeted_delegation_mutex;
#ifdef OZAKI_ENABLE_TEST_HOOKS
    mutable std::mutex test_live_ws_mutex;
    uint64_t test_live_real_ws_bytes = 0;
    uint64_t test_live_z_ws_bytes = 0;
    uint64_t test_peak_combined_ws_bytes = 0;
#endif
    int supports_apple10 = 0;
    int int8_lowbit_exact_gt24 = 0;
    int max_safe_k_block = 0;
    bool stage_counters_available = false;
    bool async_in_flight = false;

    id<MTLComputePipelineState> pso_gemm_raw;
    ozaki::gemm::ActiveTile tile{};
    id<MTLComputePipelineState> pso_reduce_i32;
    id<MTLComputePipelineState> pso_encode_direct_strided;
    id<MTLComputePipelineState> pso_encode_trans_strided;
    id<MTLComputePipelineState> pso_encode_direct_vec4;
    id<MTLComputePipelineState> pso_encode_direct_vec4_guarded;
    id<MTLComputePipelineState> pso_encode_trans_vec4;
    id<MTLComputePipelineState> pso_encode_trans_vec4_128;
    id<MTLComputePipelineState> pso_encode_trans_vec4_128_guarded;
    id<MTLComputePipelineState> pso_encode_trans_vec4_128_kchunk;
    id<MTLComputePipelineState> pso_fused_scale_encode_direct;
    id<MTLComputePipelineState> pso_fused_scale_encode_direct_128;
    id<MTLLibrary> lib_crt;
    mutable id<MTLLibrary> lib_crt_high_s;
    id<MTLComputePipelineState> pso_crt_limb16;
    id<MTLComputePipelineState> pso_crt_limb16_fast;
    id<MTLComputePipelineState> pso_crt_limb16_fast_guarded;
    id<MTLComputePipelineState> pso_crt_limb16_fast_vec2;
    id<MTLComputePipelineState> pso_crt_limb16_fast_vec2_guarded;
    static constexpr int kLowSConstCrtSlots = 10; /* s in {8,9,10,11,12, 14..18} in lib_crt */
    static constexpr int kConstCrtSlots = 16;     /* lazy s in {8,9,10,11,12, 14..24}; 10..15 in lib_crt_high_s */
    mutable id<MTLComputePipelineState> crt_cache[static_cast<int>(CrtKernel::Count)][kConstCrtSlots][2] = {};

    // Caller holds mutex. The fast path performs no string construction.
    __attribute__((visibility("hidden")))
    id<MTLComputePipelineState> crt(CrtKernel kernel, int index, bool guarded) const;

    id<MTLComputePipelineState> pso_crt_limb16_epilogue;
    id<MTLComputePipelineState> pso_crt_limb16_epilogue_guarded;
    id<MTLComputePipelineState> pso_crt_limb16_epilogue_lower;
    id<MTLComputePipelineState> pso_crt_limb16_epilogue_lower_guarded;
    id<MTLComputePipelineState> pso_crt_limb16_epilogue_upper;
    id<MTLComputePipelineState> pso_crt_limb16_epilogue_upper_guarded;
    id<MTLComputePipelineState> pso_check_finite_lower;
    id<MTLComputePipelineState> pso_check_finite_vec4;
    id<MTLComputePipelineState> pso_check_finite_upper_vec4;
    /* A, C, and remainders are private to a slot. The remaining buffers are
     * shared and read-only once the panel command buffers are submitted. */
    PanelBuffers panels[2];
    ozaki_metal_scaling *scaling = nullptr;
    id<MTLBuffer> buf_scale_A;
    id<MTLBuffer> buf_B_f64;
    id<MTLBuffer> buf_C_f64;
    id<MTLBuffer> buf_mu;
    id<MTLBuffer> buf_nu;
    id<MTLBuffer> buf_B_mod;
    id<MTLBuffer> buf_moduli;
    id<MTLBuffer> buf_dummy_zero_f64;
    id<MTLBuffer> buf_dummy_nu;
    // Required binding for tracked CRT epilogues, allocated for the context lifetime.
    id<MTLBuffer> buf_crt_out_nonfinite;
    std::vector<double> cpu_scale_sum_scratch;
    std::vector<double> cpu_scale_max_scratch;
    mutable std::string last_gemm_pso_name;
    std::string shader_dir;
    struct BatchedProdState {
        id<MTLLibrary> lib = nil;
        int tile_sm = 32;
        int tile_sn = 32;
        int tile_nsg = 1;
        id<MTLComputePipelineState> pso_scale_direct = nil;
        id<MTLComputePipelineState> pso_scale_direct_simd = nil;
        id<MTLComputePipelineState> pso_scale_trans = nil;
        id<MTLComputePipelineState> pso_scale_trans_128 = nil;
        id<MTLComputePipelineState> pso_check_finite = nil;
        id<MTLComputePipelineState> pso_fused_se_direct_simd = nil;
        id<MTLComputePipelineState> pso_fused_se_trans_128 = nil;
        id<MTLComputePipelineState> pso_fused_se_trans_multi = nil;
        id<MTLComputePipelineState> pso_encode_direct = nil;
        id<MTLComputePipelineState> pso_encode_trans = nil;
        id<MTLComputePipelineState> pso_encode_trans_64 = nil;
        id<MTLComputePipelineState> pso_gemm_aligned = nil;
        id<MTLComputePipelineState> pso_gemm_general = nil;
        id<MTLComputePipelineState> pso_gemm_aligned_32 = nil;
        id<MTLComputePipelineState> pso_gemm_general_32 = nil;
        static constexpr int kBatchedCrtSlots = 10; /* batched_prod supports s in {8..12, 14..18} */
        id<MTLComputePipelineState> pso_crt_vec4[kBatchedCrtSlots] = {};
        id<MTLComputePipelineState> pso_crt_ep[kBatchedCrtSlots] = {};
        id<MTLBuffer> ws_mu = nil;
        id<MTLBuffer> ws_nu = nil;
        id<MTLBuffer> ws_a_planes = nil;
        id<MTLBuffer> ws_b_planes = nil;
        id<MTLBuffer> ws_c_rem = nil;
        id<MTLBuffer> ws_stage_a = nil;
        id<MTLBuffer> ws_stage_b = nil;
        id<MTLBuffer> ws_stage_c = nil;
        id<MTLBuffer> ws_status = nil;
    };
    BatchedProdState batched;
    void *zgemm_state = nullptr;
    void (*zgemm_state_destroy)(void *) = nullptr;
    bool (*zgemm_state_trim)(void *, bool) = nullptr;
    OzakiAsyncWorker *solver_worker = nullptr;

    // Intrusive membership needs no allocation when the pressure callback visits contexts.
    ozaki_metal_ctx_t *pressure_next = nullptr;
    uint64_t pressure_visit = 0;
    bool pressure_pending = false;
    bool pressure_pinned = false;
};

/* Visits only context-owned reusable buffers, never caller or prepared views. */
template<class State, class Visit>
inline void visit_standard_workspace(State *ctx, Visit visit) {
    for (auto &slot : ctx->panels) {
        visit(slot.a_f64);
        visit(slot.a_mod);
        visit(slot.c_f64);
        visit(slot.c_rem);
    }
    for (auto *buffer : {
        &ctx->buf_scale_A, &ctx->buf_B_f64, &ctx->buf_C_f64,
        &ctx->buf_mu, &ctx->buf_nu, &ctx->buf_B_mod,
        &ctx->buf_moduli, &ctx->buf_dummy_zero_f64, &ctx->buf_dummy_nu,
        &ctx->batched.ws_mu,
        &ctx->batched.ws_nu, &ctx->batched.ws_a_planes, &ctx->batched.ws_b_planes,
        &ctx->batched.ws_c_rem, &ctx->batched.ws_stage_a, &ctx->batched.ws_stage_b,
        &ctx->batched.ws_stage_c, &ctx->batched.ws_status,
    }) visit(*buffer);
}

static inline uint64_t reserved_workspace(const ozaki_metal_ctx_t *ctx) {
    uint64_t bytes = 0;
    visit_standard_workspace(ctx, [&](id<MTLBuffer> slot) { bytes += slot.length; });
    bytes += (ctx->cpu_scale_sum_scratch.capacity() + ctx->cpu_scale_max_scratch.capacity()) *
             sizeof(double);
    return bytes + ozaki_metal_scaling_bytes(ctx->scaling);
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
struct BatchTestLimits { int tile, workspace_mb, cache_mb; };
extern thread_local BatchTestLimits batch_test;
bool test_should_fail_blocked_cb();
bool test_should_fail_stage_alloc();
bool test_should_fail_nocopy_wrap();
#endif
#endif
