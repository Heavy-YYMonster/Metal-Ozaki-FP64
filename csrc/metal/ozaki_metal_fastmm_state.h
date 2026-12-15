#ifndef OZAKI_METAL_FASTMM_STATE_H
#define OZAKI_METAL_FASTMM_STATE_H

#include "ozaki_metal_fastmm_plan.h"
#include "ozaki_metal_scaling.h"
#include "ozaki_metal_common.h"
#include "ozaki_metal_zgemm_state.h"
#include <memory>
#include <mutex>
#include <vector>

namespace ozaki_fastmm_host {

enum SmirnovStageKind {
    kStageEncode = 0,
    kStageUV     = 1,
    kStageGemm   = 2,
    kStageAccum  = 3,
    kStageCrt    = 4,
};

struct StageSampleSpan {
    SmirnovStageKind kind;
    NSUInteger start_idx;
    NSUInteger end_idx;
};

static inline double now_ms(void) {
    return ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns());
}

struct __attribute__((visibility("hidden"))) SmirnovMetalState {
    std::mutex mutex;
    id<MTLDevice> dev = nil;
    bool z2m_loaded = false;
    ozaki_metal_scaling *scaling = nullptr;

    ~SmirnovMetalState() { ozaki_metal_scaling_destroy(scaling); }

    using Pipeline = id<MTLComputePipelineState>;
    Pipeline pso_fastmm_gemm_aligned = nil;
    Pipeline pso_fastmm_gemm_general = nil;

    /* Winograd-7 kernels (ozaki_winograd.metal) */
    Pipeline pso_wino_build_a7 = nil;
    Pipeline pso_wino_build_b7 = nil;
    Pipeline pso_wino_wave_a7_z2m = nil;
    Pipeline pso_wino_wave_b7_z2m = nil;
    Pipeline pso_wino_recombine_q7 = nil;
    Pipeline pso_wino_recombine_q7_vec4 = nil;
    Pipeline pso_wino_recombine_q7_vec8 = nil;
    Pipeline pso_wino_recombine_q7_acc = nil;
    Pipeline pso_wino_recombine_q7_vec4_acc = nil;
    Pipeline pso_wino_recombine_q7_vec8_acc = nil;
    Pipeline pso_wino_fused_q7_crt_s14 = nil;
    Pipeline pso_wino_fused_q7_crt_ep_s14 = nil;
    Pipeline pso_wino_fused_q7_crt_s16 = nil;
    Pipeline pso_wino_fused_q7_crt_ep_s16 = nil;
    Pipeline pso_wino_fused_q7_crt_general = nil;
    Pipeline pso_wino_build_s[4] = {nil, nil, nil, nil};
    Pipeline pso_wino_build_t[4] = {nil, nil, nil, nil};
    Pipeline pso_wino_q0_store_tmp = nil;
    Pipeline pso_wino_q1_add_c_aligned = nil;
    Pipeline pso_wino_q1_add_c_general = nil;
    Pipeline pso_wino_q56_acc_tmp = nil;
    Pipeline pso_wino_q2_add_c_aligned = nil;
    Pipeline pso_wino_q2_add_c_general = nil;
    Pipeline pso_wino_q3_sub_c_aligned = nil;
    Pipeline pso_wino_q3_sub_c_general = nil;
    Pipeline pso_wino_q4_dual_c_aligned = nil;
    Pipeline pso_wino_q4_dual_c_general = nil;
    Pipeline pso_wino_kblock_accum = nil;
    Pipeline pso_wino_kblock_epilogue = nil;

    // U and V for groups of eight or four products.
    Pipeline pso_build_u[5] = {};
    Pipeline pso_build_v[5] = {};
    Pipeline pso_build_u_q[10] = {};
    Pipeline pso_build_v_q[10] = {};
    Pipeline pso_reconstruct_w_all40_b8 = nil;
    Pipeline pso_reconstruct_w_all40_b8_vec4 = nil;
    Pipeline pso_reconstruct_w_all40_b4 = nil;
    Pipeline pso_reconstruct_w_all40_b4_vec4 = nil;
    /* Reused real Ozaki-II encode & CRT kernels */
    Pipeline pso_enc_direct_vec4 = nil;
    Pipeline pso_enc_direct = nil;
    Pipeline pso_enc_trans_vec4_128 = nil;
    Pipeline pso_enc_trans_vec4 = nil;
    Pipeline pso_enc_trans = nil;
    Pipeline pso_crt_epilogue = nil;
    Pipeline pso_crt_const_vec4_s14 = nil;
    Pipeline pso_crt_const_vec4_s16 = nil;
    Pipeline pso_crt_const_vec4_ep_s14 = nil;
    Pipeline pso_crt_const_vec4_ep_s16 = nil;

    // Populate just the PSOs used by the common Z2M encoders. FastMM owns
    // its own source-keyed library and never borrows a ZGEMM workspace.
    ozaki_zgemm_host::ZgemmMetalState z;
    Pipeline pso_wino_fused_z2m_q7_crt_s15 = nil;
    Pipeline pso_wino_fused_z2m_q7_crt_s16 = nil;
    Pipeline pso_wino_fused_z2m_q7_crt_s18 = nil;
    Pipeline pso_wino_fused_z2m_q7_crt_epilogue = nil;

    /* Hardware timestamp counter buffer for single-CB per-stage profiling */
    id<MTLCounterSampleBuffer> counter_buf = nil;
    NSUInteger counter_cap = 0;
    bool profile_counters_checked = false;

    id<MTLBuffer> buf[SlotCount] = {};
    void trim();
    uint64_t workspace_bytes() const;
};

// Count warm slots, optional scan buffers and counters against the same limit.
// Finish all evictions before any view can be referenced by a command buffer.
class __attribute__((visibility("hidden"))) FastMMWorkspace {
public:
    FastMMWorkspace(SmirnovMetalState &state, const Limits &limits)
        : state_(state), limits_(limits) {}
    ~FastMMWorkspace();
    bool prepare(const FastMMPlan &plan);
    bool allow_scaling(uint64_t required);
    void record_live_peak();
    uint64_t peak_live_bytes() const { return peak_; }

private:
    SmirnovMetalState &state_;
    const Limits &limits_;
    uint64_t peak_ = 0;
};

/* Preserve the encoder order while bounding each command buffer to one
 * GEMM group (or Winograd wave). Committed work is always drained before
 * advancing, so an early return cannot outlive caller-backed NoCopy storage. */
class __attribute__((visibility("hidden"))) FastMMCommands {
public:
    FastMMCommands(const ozaki_metal_zgemm_runtime_t &runtime, SmirnovMetalState *state,
                   bool sliced, ozaki_smirnov_info_t *info);

    template <typename Fn>
    bool serial(SmirnovStageKind kind, Fn encode) {
        auto enc = begin(MTLDispatchTypeSerial, kind);
        if (!enc) return false;
        encode(enc);
        [enc endEncoding];
        return true;
    }

    bool near_counter_limit() const {
        return collect_ts_ && state_->counter_buf &&
               (sample_idx_ + 256u >= state_->counter_cap);
    }

    id<MTLComputeCommandEncoder> begin(MTLDispatchType dispatch_type, SmirnovStageKind kind);

    bool flush();

private:
    const ozaki_metal_zgemm_runtime_t &runtime_;
    SmirnovMetalState *state_;
    id<MTLCommandBuffer> cb_ = nil;
    const bool sliced_;
    ozaki_smirnov_info_t *info_;
    const bool collect_ts_;
    bool has_gemm_ = false;
    NSUInteger sample_idx_ = 0;
    std::vector<StageSampleSpan> spans_;
};

__attribute__((visibility("hidden"))) void ensure_profile_counters(SmirnovMetalState *st, uint64_t ws_limit);

__attribute__((visibility("hidden"))) std::shared_ptr<SmirnovMetalState> get_or_create_state(
    const ozaki_metal_ctx_t *ctx, ozaki_metal_zgemm_runtime_t &rt, bool complex);

__attribute__((visibility("hidden"))) uint64_t compute_fastmm_ts_reserve(const SmirnovMetalState *st, bool want_info);

} // namespace ozaki_fastmm_host

#endif /* OZAKI_METAL_FASTMM_STATE_H */
