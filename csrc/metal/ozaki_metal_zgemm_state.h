#ifndef OZAKI_METAL_ZGEMM_STATE_H
#define OZAKI_METAL_ZGEMM_STATE_H

#include "ozaki_metal_zgemm_internal.h"
#include <mutex>
#include <string>

namespace ozaki_zgemm_host {

/* ============================================================================
 * Per-Context Lazy Metal ZGEMM Shader & Scratch State
 * ============================================================================ */

struct Z2mLowSCrtPsos {
    id<MTLComputePipelineState> fast_vec2 = nil;
    id<MTLComputePipelineState> fast_vec2_guarded = nil;
    id<MTLComputePipelineState> ep = nil;
    id<MTLComputePipelineState> ep_guarded = nil;
    id<MTLComputePipelineState> ep_pow2 = nil;
    id<MTLComputePipelineState> ep_pow2_guarded = nil;
    id<MTLComputePipelineState> zherk_upper = nil;
    id<MTLComputePipelineState> zherk_upper_guarded = nil;
};

struct Z4mBuffers {
    id<MTLBuffer> buf_A_re = nil;
    id<MTLBuffer> buf_A_im = nil;
    id<MTLBuffer> buf_B_re = nil;
    id<MTLBuffer> buf_B_im = nil;
    id<MTLBuffer> buf_Q_re = nil;
    id<MTLBuffer> buf_Q_im = nil;
    id<MTLBuffer> buf_T = nil;
    id<MTLBuffer> buf_A_z = nil;
    id<MTLBuffer> buf_B_z = nil;
    id<MTLBuffer> buf_C_z = nil;
    id<MTLBuffer> buf_status = nil;
    id<MTLBuffer> buf_A_re_mod = nil;
    id<MTLBuffer> buf_A_im_mod = nil;
    id<MTLBuffer> buf_B_re_mod = nil;
    id<MTLBuffer> buf_B_im_mod = nil;
    id<MTLBuffer> buf_mu_re = nil;
    id<MTLBuffer> buf_mu_im = nil;
    id<MTLBuffer> buf_nu_re = nil;
    id<MTLBuffer> buf_nu_im = nil;

    // Borrow, return, trim and account for the same set of buffers.
    template<class Fn> static void each(Fn fn) {
        for (auto member : {
            &Z4mBuffers::buf_A_re, &Z4mBuffers::buf_A_im, &Z4mBuffers::buf_B_re,
            &Z4mBuffers::buf_B_im, &Z4mBuffers::buf_Q_re, &Z4mBuffers::buf_Q_im,
            &Z4mBuffers::buf_T, &Z4mBuffers::buf_A_z, &Z4mBuffers::buf_B_z,
            &Z4mBuffers::buf_C_z, &Z4mBuffers::buf_status, &Z4mBuffers::buf_A_re_mod,
            &Z4mBuffers::buf_A_im_mod, &Z4mBuffers::buf_B_re_mod, &Z4mBuffers::buf_B_im_mod,
            &Z4mBuffers::buf_mu_re, &Z4mBuffers::buf_mu_im, &Z4mBuffers::buf_nu_re,
            &Z4mBuffers::buf_nu_im
        }) fn(member);
    }
};

struct ZgemmMetalState {
    std::mutex mutex;
    id<MTLDevice> dev = nil;
    bool async_in_flight = false;
    std::string shader_dir_cached;
    Z2mLowSCrtPsos low_s_crt[7]; /* lazy per-s specializations for s in [8, 14] */

    id<MTLComputePipelineState> pso_fused_256 = nil;
    id<MTLComputePipelineState> pso_fused_128 = nil;
    id<MTLComputePipelineState> pso_scale_only_256 = nil;
    id<MTLComputePipelineState> pso_scale_only_128 = nil;
    id<MTLComputePipelineState> pso_col_chunked = nil;
    id<MTLComputePipelineState> pso_col_reduce = nil;
    id<MTLComputePipelineState> pso_enc_direct = nil;
    id<MTLComputePipelineState> pso_enc_trans = nil;
    id<MTLComputePipelineState> pso_check_finite = nil;
    id<MTLComputePipelineState> pso_check_finite_upper = nil;
    id<MTLComputePipelineState> pso_crt_guarded = nil;
    id<MTLComputePipelineState> pso_crt_unguarded = nil;
    id<MTLComputePipelineState> pso_crt_fast_vec2_s15 = nil;
    id<MTLComputePipelineState> pso_crt_fast_vec2_s15_guarded = nil;
    id<MTLComputePipelineState> pso_crt_fast_vec2_s16 = nil;
    id<MTLComputePipelineState> pso_crt_fast_vec2_s16_guarded = nil;
    id<MTLComputePipelineState> pso_crt_fast_vec2_s18 = nil;
    id<MTLComputePipelineState> pso_crt_fast_vec2_s18_guarded = nil;
    id<MTLComputePipelineState> pso_crt_ep_s15 = nil;
    id<MTLComputePipelineState> pso_crt_ep_s15_guarded = nil;
    id<MTLComputePipelineState> pso_crt_ep_s16 = nil;
    id<MTLComputePipelineState> pso_crt_ep_s16_guarded = nil;
    id<MTLComputePipelineState> pso_crt_ep_s18 = nil;
    id<MTLComputePipelineState> pso_crt_ep_s18_guarded = nil;
    id<MTLComputePipelineState> pso_crt_ep_pow2_s15 = nil;
    id<MTLComputePipelineState> pso_crt_ep_pow2_s15_guarded = nil;
    id<MTLComputePipelineState> pso_crt_ep_pow2_s16 = nil;
    id<MTLComputePipelineState> pso_crt_ep_pow2_s16_guarded = nil;
    id<MTLComputePipelineState> pso_crt_ep_pow2_s18 = nil;
    id<MTLComputePipelineState> pso_crt_ep_pow2_s18_guarded = nil;
    id<MTLComputePipelineState> pso_crt_zherk_upper_s15 = nil;
    id<MTLComputePipelineState> pso_crt_zherk_upper_s15_guarded = nil;
    id<MTLComputePipelineState> pso_crt_zherk_upper_s16 = nil;
    id<MTLComputePipelineState> pso_crt_zherk_upper_s16_guarded = nil;
    id<MTLComputePipelineState> pso_crt_zherk_upper_s18 = nil;
    id<MTLComputePipelineState> pso_crt_zherk_upper_s18_guarded = nil;
    id<MTLComputePipelineState> pso_crt_zherk_upper_gen = nil;
    id<MTLComputePipelineState> pso_crt_zherk_upper_gen_guarded = nil;
    id<MTLComputePipelineState> pso_zherk_mpp_mod_u8 = nil;
    id<MTLComputePipelineState> pso_zherk_mpp_mod_u8_guarded = nil;
    id<MTLComputePipelineState> pso_zherk_mpp_mod_u8_aligned = nil;
    id<MTLComputePipelineState> pso_zherk_mpp_mod_u8_aligned_guarded = nil;
    id<MTLComputePipelineState> pso_z4m_deint_direct = nil;
    id<MTLComputePipelineState> pso_z4m_deint_trans = nil;
    id<MTLComputePipelineState> pso_z4m_add_inplace = nil;
    id<MTLComputePipelineState> pso_z4m_negate_inplace = nil;
    id<MTLComputePipelineState> pso_z4m_epilogue = nil;
    id<MTLComputePipelineState> pso_z4m_zherk_epilogue = nil;

    /* Reusable scratch buffers for 2M single-CB execution */
    id<MTLBuffer> buf_A_z = nil;
    id<MTLBuffer> buf_B_z = nil;
    id<MTLBuffer> buf_C_z = nil;
    id<MTLBuffer> buf_mu = nil;
    id<MTLBuffer> buf_nu = nil;
    id<MTLBuffer> buf_scan_a = nil;
    id<MTLBuffer> buf_scan_b = nil;
    id<MTLBuffer> buf_col_partials_a = nil;
    id<MTLBuffer> buf_col_partials_b = nil;
    id<MTLBuffer> buf_A_mod = nil;
    id<MTLBuffer> buf_B_mod = nil;
    id<MTLBuffer> buf_C_rem = nil;
    id<MTLBuffer> buf_moduli_2s = nil;
    id<MTLBuffer> buf_status = nil;
    id<MTLBuffer> buf_crt_out_nf = nil;

    /* Borrowed/returned reusable shared buffers for 4M GPU execution (lock-order safe) */
    Z4mBuffers scratch;
};

/* Construct under the state lock before GPU commands or NoCopy views exist. */
struct ZgemmIdleBufferGuard {
    ZgemmMetalState *st;
    ozaki_resource_profile_t profile;
    bool force_trim_all = false;
#ifdef OZAKI_ENABLE_TEST_HOOKS
    ozaki_metal_ctx_t *ctx = nullptr;
#endif

    ~ZgemmIdleBufferGuard();
};

__attribute__((visibility("hidden"))) void trim_zgemm_idle_buffers_locked(ZgemmMetalState *st, uint64_t limit);

__attribute__((visibility("hidden"))) uint64_t z_reserved_bytes(const ZgemmMetalState *st);

__attribute__((visibility("hidden"))) ZgemmMetalState *z_ensure_state(ozaki_metal_ctx_t *ctx, ozaki_metal_zgemm_runtime_t &rt);

__attribute__((visibility("hidden"))) bool z_ensure_zherk_mpp_psos(ZgemmMetalState *st, const ozaki_metal_zgemm_runtime_t &rt);

__attribute__((visibility("hidden"))) const Z2mLowSCrtPsos *z_ensure_low_s_crt_psos(ZgemmMetalState *st, int s);

} // namespace ozaki_zgemm_host

#endif /* OZAKI_METAL_ZGEMM_STATE_H */
