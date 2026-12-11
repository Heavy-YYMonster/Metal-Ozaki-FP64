#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ozaki_zgemm.h"
#include "ozaki_metal_internal.h"
#include "ozaki_metal_common.h"
#include "ozaki_metal_shared.h"
#include "ozaki_metal_zgemm_shared.h"
#include "../ozaki_cpu_threads.h"
#include "../ozaki_scaling.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <new>
#include <string>
#include <strings.h>
#include <unistd.h>
#include <vector>

static constexpr int kZgemmNonFinite  = 1;
static constexpr int kZgemmImbalanced = 2;
static constexpr int32_t kZ2mZeroExp  = -32768;

/* Host-side offsetof parity guards matching csrc/metal/shaders/ozaki_zgemm.metal. */
static_assert(offsetof(ozaki_mtl_z2m_scale_stats_t, exponent) == 0, "scale_stats.exponent offset");
static_assert(offsetof(ozaki_mtl_z2m_scale_stats_t, norm_square) == 4, "scale_stats.norm_square offset");

static_assert(offsetof(ozaki_mtl_z2m_moduli_buf_t, m) == 0, "moduli_buf.m offset");
static_assert(offsetof(ozaki_mtl_z2m_moduli_buf_t, r) == 88, "moduli_buf.r offset");

static_assert(offsetof(ozaki_mtl_z2m_encode_params_t, rows) == 0, "encode_params.rows offset");
static_assert(offsetof(ozaki_mtl_z2m_encode_params_t, cols) == 4, "encode_params.cols offset");
static_assert(offsetof(ozaki_mtl_z2m_encode_params_t, rows_pad) == 8, "encode_params.rows_pad offset");
static_assert(offsetof(ozaki_mtl_z2m_encode_params_t, cols_pad) == 12, "encode_params.cols_pad offset");
static_assert(offsetof(ozaki_mtl_z2m_encode_params_t, s) == 16, "encode_params.s offset");
static_assert(offsetof(ozaki_mtl_z2m_encode_params_t, conj_flag) == 20, "encode_params.conj_flag offset");
static_assert(offsetof(ozaki_mtl_z2m_encode_params_t, vec_stride) == 24, "encode_params.vec_stride offset");
static_assert(offsetof(ozaki_mtl_z2m_encode_params_t, elem_stride) == 28, "encode_params.elem_stride offset");
static_assert(offsetof(ozaki_mtl_z2m_encode_params_t, imbalance_delta_bits) == 32, "encode_params.imbalance_delta_bits offset");
static_assert(offsetof(ozaki_mtl_z2m_encode_params_t, row_offset) == 36, "encode_params.row_offset offset");
static_assert(offsetof(ozaki_mtl_z2m_encode_params_t, total_rows) == 40, "encode_params.total_rows offset");
static_assert(offsetof(ozaki_mtl_z2m_encode_params_t, pad0) == 44, "encode_params.pad0 offset");

static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, rows) == 0, "fused_se.rows offset");
static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, cols) == 4, "fused_se.cols offset");
static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, rows_pad) == 8, "fused_se.rows_pad offset");
static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, cols_pad) == 12, "fused_se.cols_pad offset");
static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, s) == 16, "fused_se.s offset");
static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, conj_flag) == 20, "fused_se.conj_flag offset");
static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, vec_stride) == 24, "fused_se.vec_stride offset");
static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, elem_stride) == 28, "fused_se.elem_stride offset");
static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, imbalance_delta_bits) == 32, "fused_se.imbalance_delta_bits offset");
static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, row_offset) == 36, "fused_se.row_offset offset");
static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, total_rows) == 40, "fused_se.total_rows offset");
static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, allow_gpu_accept) == 44, "fused_se.allow_gpu_accept offset");
static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, half_budget_int) == 48, "fused_se.half_budget_int offset");
static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, half_budget_frac) == 52, "fused_se.half_budget_frac offset");
static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, inv_one_minus_margin) == 56, "fused_se.inv_one_minus_margin offset");
static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, inv_one_plus_margin) == 60, "fused_se.inv_one_plus_margin offset");
static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, fp32_margin) == 64, "fused_se.fp32_margin offset");
static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, max_norm_square) == 68, "fused_se.max_norm_square offset");
static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, pad0) == 72, "fused_se.pad0 offset");
static_assert(offsetof(ozaki_mtl_z2m_fused_se_params_t, pad1) == 76, "fused_se.pad1 offset");

static_assert(offsetof(ozaki_mtl_z2m_finite_params_t, rows) == 0, "finite_params.rows offset");
static_assert(offsetof(ozaki_mtl_z2m_finite_params_t, cols) == 4, "finite_params.cols offset");
static_assert(offsetof(ozaki_mtl_z2m_finite_params_t, row_stride) == 8, "finite_params.row_stride offset");
static_assert(offsetof(ozaki_mtl_z2m_finite_params_t, col_stride) == 12, "finite_params.col_stride offset");

static_assert(offsetof(ozaki_mtl_z2m_crt_params_t, s) == 0, "crt_params.s offset");
static_assert(offsetof(ozaki_mtl_z2m_crt_params_t, M) == 4, "crt_params.M offset");
static_assert(offsetof(ozaki_mtl_z2m_crt_params_t, N) == 8, "crt_params.N offset");
static_assert(offsetof(ozaki_mtl_z2m_crt_params_t, M_nlimbs) == 12, "crt_params.M_nlimbs offset");
static_assert(offsetof(ozaki_mtl_z2m_crt_params_t, M_half_nlimbs) == 16, "crt_params.M_half_nlimbs offset");
static_assert(offsetof(ozaki_mtl_z2m_crt_params_t, pad0) == 20, "crt_params.pad0 offset");
static_assert(offsetof(ozaki_mtl_z2m_crt_params_t, m) == 24, "crt_params.m offset");
static_assert(offsetof(ozaki_mtl_z2m_crt_params_t, inv2) == 112, "crt_params.inv2 offset");
static_assert(offsetof(ozaki_mtl_z2m_crt_params_t, inv2r) == 200, "crt_params.inv2r offset");
static_assert(offsetof(ozaki_mtl_z2m_crt_params_t, q_weight_f32) == 288, "crt_params.q_weight_f32 offset");
static_assert(offsetof(ozaki_mtl_z2m_crt_params_t, M_limbs) == 376, "crt_params.M_limbs offset");
static_assert(offsetof(ozaki_mtl_z2m_crt_params_t, M_half_limbs) == 408, "crt_params.M_half_limbs offset");
static_assert(offsetof(ozaki_mtl_z2m_crt_params_t, Mi_yi_limbs) == 440, "crt_params.Mi_yi_limbs offset");
static_assert(offsetof(ozaki_mtl_z2m_crt_params_t, Mi_yi_nlimbs) == 1144, "crt_params.Mi_yi_nlimbs offset");

static_assert(offsetof(ozaki_mtl_z2m_epilogue_t, alpha_re_kind) == 0, "epilogue.alpha_re_kind offset");
static_assert(offsetof(ozaki_mtl_z2m_epilogue_t, alpha_re_sign) == 4, "epilogue.alpha_re_sign offset");
static_assert(offsetof(ozaki_mtl_z2m_epilogue_t, alpha_re_exp2) == 8, "epilogue.alpha_re_exp2 offset");
static_assert(offsetof(ozaki_mtl_z2m_epilogue_t, alpha_re_nlimbs) == 12, "epilogue.alpha_re_nlimbs offset");
static_assert(offsetof(ozaki_mtl_z2m_epilogue_t, alpha_re_limbs) == 16, "epilogue.alpha_re_limbs offset");
static_assert(offsetof(ozaki_mtl_z2m_epilogue_t, alpha_im_kind) == 24, "epilogue.alpha_im_kind offset");
static_assert(offsetof(ozaki_mtl_z2m_epilogue_t, alpha_im_sign) == 28, "epilogue.alpha_im_sign offset");
static_assert(offsetof(ozaki_mtl_z2m_epilogue_t, alpha_im_exp2) == 32, "epilogue.alpha_im_exp2 offset");
static_assert(offsetof(ozaki_mtl_z2m_epilogue_t, alpha_im_nlimbs) == 36, "epilogue.alpha_im_nlimbs offset");
static_assert(offsetof(ozaki_mtl_z2m_epilogue_t, alpha_im_limbs) == 40, "epilogue.alpha_im_limbs offset");
static_assert(offsetof(ozaki_mtl_z2m_epilogue_t, beta_kind) == 48, "epilogue.beta_kind offset");
static_assert(offsetof(ozaki_mtl_z2m_epilogue_t, pad0) == 52, "epilogue.pad0 offset");
static_assert(offsetof(ozaki_mtl_z2m_epilogue_t, beta_re_lo) == 56, "epilogue.beta_re_lo offset");
static_assert(offsetof(ozaki_mtl_z2m_epilogue_t, beta_re_hi) == 60, "epilogue.beta_re_hi offset");
static_assert(offsetof(ozaki_mtl_z2m_epilogue_t, beta_im_lo) == 64, "epilogue.beta_im_lo offset");
static_assert(offsetof(ozaki_mtl_z2m_epilogue_t, beta_im_hi) == 68, "epilogue.beta_im_hi offset");
static_assert(offsetof(ozaki_mtl_z2m_epilogue_t, c_row_stride) == 72, "epilogue.c_row_stride offset");
static_assert(offsetof(ozaki_mtl_z2m_epilogue_t, c_col_stride) == 76, "epilogue.c_col_stride offset");

static_assert(offsetof(ozaki_mtl_z2m_col_partial_t, peak) == 0, "col_partial.peak offset");
static_assert(offsetof(ozaki_mtl_z2m_col_partial_t, peak_re) == 4, "col_partial.peak_re offset");
static_assert(offsetof(ozaki_mtl_z2m_col_partial_t, peak_im) == 8, "col_partial.peak_im offset");
static_assert(offsetof(ozaki_mtl_z2m_col_partial_t, norm_square) == 12, "col_partial.norm_square offset");

static_assert(offsetof(ozaki_mtl_z2m_col_chunk_params_t, vectors) == 0, "col_chunk.vectors offset");
static_assert(offsetof(ozaki_mtl_z2m_col_chunk_params_t, chunks) == 20, "col_chunk.chunks offset");
static_assert(offsetof(ozaki_mtl_z2m_col_reduce_params_t, vectors) == 0, "col_reduce.vectors offset");
static_assert(offsetof(ozaki_mtl_z2m_col_reduce_params_t, max_norm_square) == 36, "col_reduce.max_norm_square offset");
static_assert(sizeof(ozaki_mtl_z4m_zherk_epilogue_params_t) == 40, "z4m_zherk_epilogue_params size");

/* ============================================================================
 * Per-Context Lazy Metal ZGEMM Shader & Scratch State
 * ============================================================================ */

struct Z2mLowSCrtPsos {
    bool loaded = false;
    id<MTLComputePipelineState> fast_vec2 = nil;
    id<MTLComputePipelineState> fast_vec2_guarded = nil;
    id<MTLComputePipelineState> ep = nil;
    id<MTLComputePipelineState> ep_guarded = nil;
    id<MTLComputePipelineState> ep_pow2 = nil;
    id<MTLComputePipelineState> ep_pow2_guarded = nil;
    id<MTLComputePipelineState> zherk_upper = nil;
    id<MTLComputePipelineState> zherk_upper_guarded = nil;
};

struct ZgemmMetalState {
    std::mutex mutex;
    id<MTLDevice> dev = nil;
    bool async_in_flight = false;
    bool zherk_mpp_loaded = false;
    std::string shader_dir_cached;
    Z2mLowSCrtPsos low_s_crt[7]; /* lazy per-s specializations for s in [8, 14] */

    id<MTLComputePipelineState> pso_fused_256 = nil;
    id<MTLComputePipelineState> pso_fused_128 = nil;
    id<MTLComputePipelineState> pso_scale_only_256 = nil;
    id<MTLComputePipelineState> pso_scale_only_128 = nil;
    id<MTLComputePipelineState> pso_col_chunked = nil;
    id<MTLComputePipelineState> pso_col_reduce = nil;
    id<MTLComputePipelineState> pso_enc_direct = nil;
    id<MTLComputePipelineState> pso_enc_direct_guarded = nil;
    id<MTLComputePipelineState> pso_enc_trans = nil;
    id<MTLComputePipelineState> pso_enc_trans_guarded = nil;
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
    id<MTLBuffer> buf_A_mod[2] = {nil, nil};
    id<MTLBuffer> buf_B_mod = nil;
    id<MTLBuffer> buf_C_rem[2] = {nil, nil};
    id<MTLBuffer> buf_moduli_2s = nil;
    id<MTLBuffer> buf_status = nil;
    id<MTLBuffer> buf_crt_out_nf = nil;

    /* Borrowed/returned reusable shared buffers for 4M GPU execution (lock-order safe) */
    id<MTLBuffer> buf_4m_A_re = nil;
    id<MTLBuffer> buf_4m_A_im = nil;
    id<MTLBuffer> buf_4m_B_re = nil;
    id<MTLBuffer> buf_4m_B_im = nil;
    id<MTLBuffer> buf_4m_Q_re = nil;
    id<MTLBuffer> buf_4m_Q_im = nil;
    id<MTLBuffer> buf_4m_T = nil;
    id<MTLBuffer> buf_4m_A_z = nil;
    id<MTLBuffer> buf_4m_B_z = nil;
    id<MTLBuffer> buf_4m_C_z = nil;
    id<MTLBuffer> buf_4m_status = nil;
    id<MTLBuffer> buf_4m_A_re_mod = nil;
    id<MTLBuffer> buf_4m_A_im_mod = nil;
    id<MTLBuffer> buf_4m_B_re_mod = nil;
    id<MTLBuffer> buf_4m_B_im_mod = nil;
    id<MTLBuffer> buf_4m_mu_re = nil;
    id<MTLBuffer> buf_4m_mu_im = nil;
    id<MTLBuffer> buf_4m_nu_re = nil;
    id<MTLBuffer> buf_4m_nu_im = nil;
};

static std::mutex g_zgemm_state_init_mutex;

static void trim_zgemm_idle_buffers_locked(ZgemmMetalState *st, uint64_t limit) {
    id<MTLBuffer> __strong *const buffers[] = {
        &st->buf_A_z, &st->buf_B_z, &st->buf_C_z,
        &st->buf_mu, &st->buf_nu, &st->buf_scan_a, &st->buf_scan_b,
        &st->buf_col_partials_a, &st->buf_col_partials_b,
        &st->buf_A_mod[0], &st->buf_A_mod[1], &st->buf_B_mod,
        &st->buf_C_rem[0], &st->buf_C_rem[1],
        &st->buf_moduli_2s, &st->buf_status, &st->buf_crt_out_nf,
        &st->buf_4m_A_re, &st->buf_4m_A_im, &st->buf_4m_B_re, &st->buf_4m_B_im,
        &st->buf_4m_Q_re, &st->buf_4m_Q_im, &st->buf_4m_T,
        &st->buf_4m_A_z, &st->buf_4m_B_z, &st->buf_4m_C_z, &st->buf_4m_status,
        &st->buf_4m_A_re_mod, &st->buf_4m_A_im_mod, &st->buf_4m_B_re_mod, &st->buf_4m_B_im_mod,
        &st->buf_4m_mu_re, &st->buf_4m_mu_im, &st->buf_4m_nu_re, &st->buf_4m_nu_im,
    };
    for (auto *buffer : buffers) {
        if (limit == 0 || (*buffer).length >= limit) *buffer = nil;
    }
}

static bool zgemm_state_trim(void *raw, bool opportunistic) {
    if (!raw) return true;
    auto *st = static_cast<ZgemmMetalState *>(raw);
    std::unique_lock<std::mutex> lock(st->mutex, std::defer_lock);
    if (opportunistic) {
        if (!lock.try_lock()) return false;
    } else {
        lock.lock();
    }
    if (st->async_in_flight) return false;
    @autoreleasepool {
        trim_zgemm_idle_buffers_locked(st, 0);
    }
    return true;
}

void ozaki_metal_zgemm_trim_workspace_internal(ozaki_metal_ctx_t *ctx) {
    if (!ctx) return;
    void *raw = ozaki_metal_get_zgemm_state(ctx);
    if (!raw) return;
    const bool trimmed = zgemm_state_trim(raw, false);
#ifdef OZAKI_ENABLE_TEST_HOOKS
    if (trimmed) ozaki_metal_record_live_z_workspace_for_test(ctx, 0);
#else
    (void)trimmed;
#endif
}

static uint64_t z_reserved_bytes(const ZgemmMetalState *st);

/* Construct under the state lock before GPU commands or NoCopy views exist. */
struct ZgemmIdleBufferGuard {
    ZgemmMetalState *st;
    ozaki_resource_profile_t profile;
    bool force_trim_all = false;
#ifdef OZAKI_ENABLE_TEST_HOOKS
    ozaki_metal_ctx_t *ctx = nullptr;
#endif

    ~ZgemmIdleBufferGuard() {
        if (force_trim_all) {
            @autoreleasepool {
                trim_zgemm_idle_buffers_locked(st, 0);
            }
#ifdef OZAKI_ENABLE_TEST_HOOKS
            if (ctx) ozaki_metal_record_live_z_workspace_for_test(ctx, z_reserved_bytes(st));
#endif
            return;
        }
        if (profile == OZAKI_RESOURCE_PROFILE_PERFORMANCE) return;
        trim_zgemm_idle_buffers_locked(st, ozaki_mtl_profile_idle_plane_limit(profile));
    }
};

static void zgemm_state_destroy(void *raw) {
    if (!raw) return;
    auto *st = static_cast<ZgemmMetalState *>(raw);
    @autoreleasepool {
        st->buf_A_z = nil;
        st->buf_B_z = nil;
        st->buf_C_z = nil;
        st->buf_mu = nil;
        st->buf_nu = nil;
        st->buf_scan_a = nil;
        st->buf_scan_b = nil;
        st->buf_col_partials_a = nil;
        st->buf_col_partials_b = nil;
        st->buf_A_mod[0] = nil;
        st->buf_A_mod[1] = nil;
        st->buf_B_mod = nil;
        st->buf_C_rem[0] = nil;
        st->buf_C_rem[1] = nil;
        st->buf_moduli_2s = nil;
        st->buf_status = nil;
        st->buf_crt_out_nf = nil;
        st->buf_4m_A_re = nil;
        st->buf_4m_A_im = nil;
        st->buf_4m_B_re = nil;
        st->buf_4m_B_im = nil;
        st->buf_4m_Q_re = nil;
        st->buf_4m_Q_im = nil;
        st->buf_4m_T = nil;
        st->buf_4m_A_z = nil;
        st->buf_4m_B_z = nil;
        st->buf_4m_C_z = nil;
        st->buf_4m_status = nil;
        st->buf_4m_A_re_mod = nil;
        st->buf_4m_A_im_mod = nil;
        st->buf_4m_B_re_mod = nil;
        st->buf_4m_B_im_mod = nil;
        st->buf_4m_mu_re = nil;
        st->buf_4m_mu_im = nil;
        st->buf_4m_nu_re = nil;
        st->buf_4m_nu_im = nil;
        st->pso_fused_256 = nil;
        st->pso_fused_128 = nil;
        st->pso_scale_only_256 = nil;
        st->pso_scale_only_128 = nil;
        st->pso_col_chunked = nil;
        st->pso_col_reduce = nil;
        st->pso_enc_direct = nil;
        st->pso_enc_direct_guarded = nil;
        st->pso_enc_trans = nil;
        st->pso_enc_trans_guarded = nil;
        st->pso_check_finite = nil;
        st->pso_check_finite_upper = nil;
        st->pso_crt_guarded = nil;
        st->pso_crt_unguarded = nil;
        st->pso_crt_fast_vec2_s15 = nil;
        st->pso_crt_fast_vec2_s15_guarded = nil;
        st->pso_crt_fast_vec2_s16 = nil;
        st->pso_crt_fast_vec2_s16_guarded = nil;
        st->pso_crt_fast_vec2_s18 = nil;
        st->pso_crt_fast_vec2_s18_guarded = nil;
        st->pso_crt_ep_s15 = nil;
        st->pso_crt_ep_s15_guarded = nil;
        st->pso_crt_ep_s16 = nil;
        st->pso_crt_ep_s16_guarded = nil;
        st->pso_crt_ep_s18 = nil;
        st->pso_crt_ep_s18_guarded = nil;
        st->pso_crt_ep_pow2_s15 = nil;
        st->pso_crt_ep_pow2_s15_guarded = nil;
        st->pso_crt_ep_pow2_s16 = nil;
        st->pso_crt_ep_pow2_s16_guarded = nil;
        st->pso_crt_ep_pow2_s18 = nil;
        st->pso_crt_ep_pow2_s18_guarded = nil;
        st->pso_crt_zherk_upper_s15 = nil;
        st->pso_crt_zherk_upper_s15_guarded = nil;
        st->pso_crt_zherk_upper_s16 = nil;
        st->pso_crt_zherk_upper_s16_guarded = nil;
        st->pso_crt_zherk_upper_s18 = nil;
        st->pso_crt_zherk_upper_s18_guarded = nil;
        st->pso_crt_zherk_upper_gen = nil;
        st->pso_crt_zherk_upper_gen_guarded = nil;
        st->pso_zherk_mpp_mod_u8 = nil;
        st->pso_zherk_mpp_mod_u8_guarded = nil;
        st->pso_zherk_mpp_mod_u8_aligned = nil;
        st->pso_zherk_mpp_mod_u8_aligned_guarded = nil;
        st->pso_z4m_deint_direct = nil;
        st->pso_z4m_deint_trans = nil;
        st->pso_z4m_add_inplace = nil;
        st->pso_z4m_negate_inplace = nil;
        st->pso_z4m_epilogue = nil;
        st->pso_z4m_zherk_epilogue = nil;
        for (int i = 0; i < 7; ++i) {
            st->low_s_crt[i].fast_vec2 = nil;
            st->low_s_crt[i].fast_vec2_guarded = nil;
            st->low_s_crt[i].ep = nil;
            st->low_s_crt[i].ep_guarded = nil;
            st->low_s_crt[i].ep_pow2 = nil;
            st->low_s_crt[i].ep_pow2_guarded = nil;
            st->low_s_crt[i].zherk_upper = nil;
            st->low_s_crt[i].zherk_upper_guarded = nil;
            st->low_s_crt[i].loaded = false;
        }
        st->dev = nil;
        delete st;
    }
}

static uint64_t z_reserved_bytes(const ZgemmMetalState *st) {
    if (!st) return 0;
    uint64_t total = 0;
    id<MTLBuffer> bufs[] = {
        st->buf_A_z, st->buf_B_z, st->buf_C_z,
        st->buf_mu, st->buf_nu, st->buf_scan_a, st->buf_scan_b,
        st->buf_col_partials_a, st->buf_col_partials_b,
        st->buf_A_mod[0], st->buf_A_mod[1], st->buf_B_mod,
        st->buf_C_rem[0], st->buf_C_rem[1],
        st->buf_moduli_2s, st->buf_status, st->buf_crt_out_nf,
        st->buf_4m_A_re, st->buf_4m_A_im, st->buf_4m_B_re, st->buf_4m_B_im,
        st->buf_4m_Q_re, st->buf_4m_Q_im, st->buf_4m_T, st->buf_4m_A_z, st->buf_4m_B_z,
        st->buf_4m_C_z, st->buf_4m_status,
        st->buf_4m_A_re_mod, st->buf_4m_A_im_mod, st->buf_4m_B_re_mod, st->buf_4m_B_im_mod,
        st->buf_4m_mu_re, st->buf_4m_mu_im, st->buf_4m_nu_re, st->buf_4m_nu_im
    };
    for (id<MTLBuffer> b : bufs) {
        if (b) total += (uint64_t)b.length;
    }
    return total;
}

/* ============================================================================
 * Timing, Allocation, File Loading, and Buffer Helpers
 * ============================================================================ */

static bool z_find_zgemm_shader_src(const char *rt_lib_dir, std::string &out_src) {
    return !ozaki_mtl_find_shader_dir("ozaki_zgemm.metal", rt_lib_dir, &out_src).empty();
}

static ZgemmMetalState *z_ensure_state(ozaki_metal_ctx_t *ctx, ozaki_metal_zgemm_runtime_t &rt) {
    if (ozaki_metal_get_zgemm_runtime(ctx, &rt) != 0 || !rt.dev || !rt.queue) {
        return nullptr;
    }
    if (void *existing = ozaki_metal_get_zgemm_state(ctx)) {
        return static_cast<ZgemmMetalState *>(existing);
    }

    std::lock_guard<std::mutex> init_lock(g_zgemm_state_init_mutex);
    if (void *existing = ozaki_metal_get_zgemm_state(ctx)) {
        return static_cast<ZgemmMetalState *>(existing);
    }

    @autoreleasepool {
        std::string src;
        if (!z_find_zgemm_shader_src(rt.lib_dir, src)) {
            return nullptr;
        }

        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.mathMode = MTLMathModeSafe;
        NSError *ns_err = nil;
        id<MTLLibrary> lib = [rt.dev newLibraryWithSource:@(src.c_str()) options:opts error:&ns_err];
        if (!lib) {
            return nullptr;
        }

        auto make_pso = [&](const char *name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
            if (!fn) return nil;
            NSError *perr = nil;
            return [rt.dev newComputePipelineStateWithFunction:fn error:&perr];
        };

        auto *st = new (std::nothrow) ZgemmMetalState();
        if (!st) return nullptr;
        st->dev = rt.dev;
        st->shader_dir_cached = rt.lib_dir ? rt.lib_dir : "";
        st->pso_fused_256                 = make_pso("fused_scale_encode_z2m_u2");
        st->pso_fused_128                 = make_pso("fused_scale_encode_z2m_128_u2");
        st->pso_scale_only_256            = make_pso("z2m_fast_scale_only_256_u2");
        st->pso_scale_only_128            = make_pso("z2m_fast_scale_only_128_u2");
        st->pso_col_chunked               = make_pso("z2m_fast_scale_col_chunked_u2");
        st->pso_col_reduce                = make_pso("z2m_fast_scale_col_reduce_finalize_u2");
        st->pso_enc_direct                = make_pso("encode_z2m_strided_u2");
        st->pso_enc_direct_guarded        = make_pso("encode_z2m_strided_guarded_u2");
        st->pso_enc_trans                 = make_pso("encode_z2m_trans_strided_u2");
        st->pso_enc_trans_guarded         = make_pso("encode_z2m_trans_strided_guarded_u2");
        st->pso_check_finite              = make_pso("z2m_check_finite_strided_u2");
        st->pso_check_finite_upper        = make_pso("z2m_check_finite_upper_u2");
        st->pso_crt_guarded               = make_pso("crt_limb16_z2m_epilogue_u2");
        st->pso_crt_unguarded             = make_pso("crt_limb16_z2m_epilogue_unguarded_u2");
        st->pso_crt_fast_vec2_s15         = make_pso("crt_limb16_z2m_fast_vec2_s15_u2");
        st->pso_crt_fast_vec2_s15_guarded = make_pso("crt_limb16_z2m_fast_vec2_s15_guarded_u2");
        st->pso_crt_fast_vec2_s16         = make_pso("crt_limb16_z2m_fast_vec2_s16_u2");
        st->pso_crt_fast_vec2_s16_guarded = make_pso("crt_limb16_z2m_fast_vec2_s16_guarded_u2");
        st->pso_crt_fast_vec2_s18         = make_pso("crt_limb16_z2m_fast_vec2_s18_u2");
        st->pso_crt_fast_vec2_s18_guarded = make_pso("crt_limb16_z2m_fast_vec2_s18_guarded_u2");
        st->pso_crt_ep_s15                = make_pso("crt_limb16_z2m_epilogue_s15_u2");
        st->pso_crt_ep_s15_guarded        = make_pso("crt_limb16_z2m_epilogue_s15_guarded_u2");
        st->pso_crt_ep_s16                = make_pso("crt_limb16_z2m_epilogue_s16_u2");
        st->pso_crt_ep_s16_guarded        = make_pso("crt_limb16_z2m_epilogue_s16_guarded_u2");
        st->pso_crt_ep_s18                = make_pso("crt_limb16_z2m_epilogue_s18_u2");
        st->pso_crt_ep_s18_guarded        = make_pso("crt_limb16_z2m_epilogue_s18_guarded_u2");
        st->pso_crt_ep_pow2_s15           = make_pso("crt_limb16_z2m_ep_pow2_s15_u2");
        st->pso_crt_ep_pow2_s15_guarded   = make_pso("crt_limb16_z2m_ep_pow2_s15_guarded_u2");
        st->pso_crt_ep_pow2_s16           = make_pso("crt_limb16_z2m_ep_pow2_s16_u2");
        st->pso_crt_ep_pow2_s16_guarded   = make_pso("crt_limb16_z2m_ep_pow2_s16_guarded_u2");
        st->pso_crt_ep_pow2_s18           = make_pso("crt_limb16_z2m_ep_pow2_s18_u2");
        st->pso_crt_ep_pow2_s18_guarded   = make_pso("crt_limb16_z2m_ep_pow2_s18_guarded_u2");
        st->pso_crt_zherk_upper_s15       = make_pso("crt_limb16_z2m_zherk_upper_s15_u2");
        st->pso_crt_zherk_upper_s15_guarded = make_pso("crt_limb16_z2m_zherk_upper_s15_guarded_u2");
        st->pso_crt_zherk_upper_s16       = make_pso("crt_limb16_z2m_zherk_upper_s16_u2");
        st->pso_crt_zherk_upper_s16_guarded = make_pso("crt_limb16_z2m_zherk_upper_s16_guarded_u2");
        st->pso_crt_zherk_upper_s18       = make_pso("crt_limb16_z2m_zherk_upper_s18_u2");
        st->pso_crt_zherk_upper_s18_guarded = make_pso("crt_limb16_z2m_zherk_upper_s18_guarded_u2");
        st->pso_crt_zherk_upper_gen       = make_pso("crt_limb16_z2m_zherk_upper_gen_u2");
        st->pso_crt_zherk_upper_gen_guarded = make_pso("crt_limb16_z2m_zherk_upper_gen_guarded_u2");
        st->pso_z4m_deint_direct          = make_pso("z4m_deinterleave_direct_u2");
        st->pso_z4m_deint_trans           = make_pso("z4m_deinterleave_trans_u2");
        st->pso_z4m_add_inplace           = make_pso("z4m_add_inplace_u2");
        st->pso_z4m_negate_inplace        = make_pso("z4m_negate_inplace_u2");
        st->pso_z4m_epilogue              = make_pso("z4m_complex_epilogue_u2");
        st->pso_z4m_zherk_epilogue        = make_pso("z4m_zherk_upper_epilogue_u2");

        if (!st->pso_fused_256 || !st->pso_fused_128 ||
            !st->pso_scale_only_256 || !st->pso_scale_only_128 ||
            !st->pso_col_chunked || !st->pso_col_reduce ||
            !st->pso_enc_direct || !st->pso_enc_direct_guarded ||
            !st->pso_enc_trans || !st->pso_enc_trans_guarded ||
            !st->pso_check_finite || !st->pso_check_finite_upper ||
            !st->pso_crt_guarded || !st->pso_crt_unguarded ||
            !st->pso_crt_fast_vec2_s15 || !st->pso_crt_fast_vec2_s15_guarded ||
            !st->pso_crt_fast_vec2_s16 || !st->pso_crt_fast_vec2_s16_guarded ||
            !st->pso_crt_fast_vec2_s18 || !st->pso_crt_fast_vec2_s18_guarded ||
            !st->pso_crt_ep_s15 || !st->pso_crt_ep_s15_guarded ||
            !st->pso_crt_ep_s16 || !st->pso_crt_ep_s16_guarded ||
            !st->pso_crt_ep_s18 || !st->pso_crt_ep_s18_guarded ||
            !st->pso_crt_ep_pow2_s15 || !st->pso_crt_ep_pow2_s15_guarded ||
            !st->pso_crt_ep_pow2_s16 || !st->pso_crt_ep_pow2_s16_guarded ||
            !st->pso_crt_ep_pow2_s18 || !st->pso_crt_ep_pow2_s18_guarded ||
            !st->pso_crt_zherk_upper_s15 || !st->pso_crt_zherk_upper_s15_guarded ||
            !st->pso_crt_zherk_upper_s16 || !st->pso_crt_zherk_upper_s16_guarded ||
            !st->pso_crt_zherk_upper_s18 || !st->pso_crt_zherk_upper_s18_guarded ||
            !st->pso_crt_zherk_upper_gen || !st->pso_crt_zherk_upper_gen_guarded ||
            !st->pso_z4m_deint_direct || !st->pso_z4m_deint_trans ||
            !st->pso_z4m_add_inplace || !st->pso_z4m_negate_inplace ||
            !st->pso_z4m_epilogue || !st->pso_z4m_zherk_epilogue) {
            zgemm_state_destroy(st);
            return nullptr;
        }

        ozaki_metal_set_zgemm_state(ctx, st, zgemm_state_destroy, zgemm_state_trim);
        return st;
    }
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
int ozaki_metal_zgemm_pressure_retry_for_test(ozaki_metal_ctx_t *ctx) {
    ozaki_metal_zgemm_runtime_t rt = {};
    ZgemmMetalState *st = z_ensure_state(ctx, rt);
    if (!st) return 0;
    {
        std::lock_guard<std::mutex> lock(st->mutex);
        if (st->async_in_flight || !ozaki_mtl_ensure_shared_buf(rt.dev, st->buf_A_z, 256)) return 0;
        if (ozaki_metal_simulate_pressure_for_test(1) <= 0 || !st->buf_A_z) return 0;
        st->async_in_flight = true;
    }

    // An async call can keep using the state after releasing its mutex.
    const bool delivered = ozaki_metal_simulate_pressure_for_test(1) > 0;
    bool retained;
    {
        std::lock_guard<std::mutex> lock(st->mutex);
        st->async_in_flight = false;
        retained = st->buf_A_z != nil;
    }
    if (!delivered || !retained) return 0;

    const uint64_t deadline = ozaki_mtl_now_ns() + 2000000000ULL;
    do {
        {
            std::lock_guard<std::mutex> lock(st->mutex);
            if (!st->buf_A_z) return 1;
        }
        usleep(1000);
    } while (ozaki_mtl_now_ns() < deadline);
    return 0;
}
#endif

/* Lazily compiles the ~250-line OZAKI_ZHERK_MPP section of ozaki_zgemm.metal on first ZHERK call
 * (zero compile-time impact on standalone ZGEMM). Must be called with st->mutex held. */
static bool z_ensure_zherk_mpp_psos(ZgemmMetalState *st, const ozaki_metal_zgemm_runtime_t &rt) {
    if (!st) return false;
    if (st->zherk_mpp_loaded) {
        return st->pso_zherk_mpp_mod_u8 != nil && st->pso_zherk_mpp_mod_u8_guarded != nil;
    }
    st->zherk_mpp_loaded = true;
    @autoreleasepool {
        std::string src;
        const char *dir = st->shader_dir_cached.empty() ? rt.lib_dir : st->shader_dir_cached.c_str();
        if (!z_find_zgemm_shader_src(dir, src)) {
            return false;
        }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.mathMode = MTLMathModeSafe;
        opts.preprocessorMacros = @{
            @"OZAKI_ZHERK_MPP": @(1),
            @"OZAKI_TILE_SM": @(rt.tile_m),
            @"OZAKI_TILE_SN": @(rt.tile_n),
            @"OZAKI_TILE_NSG": @(rt.tile_sg),
        };
        NSError *ns_err = nil;
        id<MTLLibrary> lib = [rt.dev newLibraryWithSource:@(src.c_str()) options:opts error:&ns_err];
        if (!lib) return false;

        auto make_pso = [&](const char *name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
            if (!fn) return nil;
            NSError *perr = nil;
            return [rt.dev newComputePipelineStateWithFunction:fn error:&perr];
        };

        st->pso_zherk_mpp_mod_u8                 = make_pso("z2m_mpp_zherk_mod_u8");
        st->pso_zherk_mpp_mod_u8_guarded         = make_pso("z2m_mpp_zherk_mod_u8_guarded");
        st->pso_zherk_mpp_mod_u8_aligned         = make_pso("z2m_mpp_zherk_mod_u8_aligned");
        st->pso_zherk_mpp_mod_u8_aligned_guarded = make_pso("z2m_mpp_zherk_mod_u8_aligned_guarded");
        return st->pso_zherk_mpp_mod_u8 != nil && st->pso_zherk_mpp_mod_u8_guarded != nil;
    }
}

/* Lazily compiles specialized absorbed-weight 2M CRT & ZHERK kernels for a single low s in [8, 14]
 * on first call with that s (zero compile-time overhead at ctx_create or for s=15/16/18).
 * Must be called with st->mutex held. */
static const Z2mLowSCrtPsos *z_ensure_low_s_crt_psos(ZgemmMetalState *st, int s) {
    if (!st || s < 8 || s > 14) return nullptr;
    Z2mLowSCrtPsos &slot = st->low_s_crt[s - 8];
    if (slot.loaded) {
        return slot.ep != nil ? &slot : nullptr;
    }
    slot.loaded = true;
    @autoreleasepool {
        std::string src;
        const char *dir = st->shader_dir_cached.empty() ? nullptr : st->shader_dir_cached.c_str();
        if (!z_find_zgemm_shader_src(dir, src)) {
            return nullptr;
        }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.mathMode = MTLMathModeSafe;
        opts.preprocessorMacros = @{@"OZAKI_Z2M_CRT_LOW_S": @(s)};
        NSError *ns_err = nil;
        id<MTLLibrary> lib = [st->dev newLibraryWithSource:@(src.c_str()) options:opts error:&ns_err];
        if (!lib) return nullptr;

        auto make_pso = [&](const char *name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
            if (!fn) return nil;
            NSError *perr = nil;
            return [st->dev newComputePipelineStateWithFunction:fn error:&perr];
        };

        slot.fast_vec2           = make_pso("crt_limb16_z2m_fast_vec2_lows_u2");
        slot.fast_vec2_guarded   = make_pso("crt_limb16_z2m_fast_vec2_lows_guarded_u2");
        slot.ep                  = make_pso("crt_limb16_z2m_epilogue_lows_u2");
        slot.ep_guarded          = make_pso("crt_limb16_z2m_epilogue_lows_guarded_u2");
        slot.ep_pow2             = make_pso("crt_limb16_z2m_ep_pow2_lows_u2");
        slot.ep_pow2_guarded     = make_pso("crt_limb16_z2m_ep_pow2_lows_guarded_u2");
        slot.zherk_upper         = make_pso("crt_limb16_z2m_zherk_upper_lows_u2");
        slot.zherk_upper_guarded = make_pso("crt_limb16_z2m_zherk_upper_lows_guarded_u2");

        if (!slot.fast_vec2 || !slot.fast_vec2_guarded ||
            !slot.ep || !slot.ep_guarded ||
            !slot.ep_pow2 || !slot.ep_pow2_guarded ||
            !slot.zherk_upper || !slot.zherk_upper_guarded) {
            slot.fast_vec2 = nil;
            slot.fast_vec2_guarded = nil;
            slot.ep = nil;
            slot.ep_guarded = nil;
            slot.ep_pow2 = nil;
            slot.ep_pow2_guarded = nil;
            slot.zherk_upper = nil;
            slot.zherk_upper_guarded = nil;
            return nullptr;
        }
        return &slot;
    }
}

/* ============================================================================
 * Layout, Overlap, Option Resolution & Telemetry Helpers
 * ============================================================================ */

struct ZBlasLayout {
    int a_phys_outer;
    int a_phys_inner;
    int b_phys_outer;
    int b_phys_inner;
    int c_phys_outer;
    int c_phys_inner;
    uint32_t a_vec_stride;  /* logical op(A)[i, k] = A[i * vec + k * elem] */
    uint32_t a_elem_stride;
    uint32_t b_vec_stride;  /* logical op(B)[k, j] = B[j * vec + k * elem] */
    uint32_t b_elem_stride;
    uint32_t c_row_stride;  /* logical C[i, j]     = C[i * row + j * col]  */
    uint32_t c_col_stride;
    bool a_k_contig;
    bool b_k_contig;
    bool c_row_major;
    bool conj_a;
    bool conj_b;
};

static inline bool z_valid_order(int order) {
    return (order == OZAKI_ROW_MAJOR || order == OZAKI_COL_MAJOR);
}

static inline bool z_valid_trans(int tr) {
    return (tr == OZAKI_NO_TRANS || tr == OZAKI_TRANS || tr == OZAKI_CONJ_TRANS);
}

static bool z_compute_layout(
    int order, int trans_a, int trans_b,
    int M, int N, int K, int lda, int ldb, int ldc,
    bool check_ab, ZBlasLayout &out) {
    if (!z_valid_order(order) || !z_valid_trans(trans_a) || !z_valid_trans(trans_b) ||
        M < 0 || N < 0 || K < 0) {
        return false;
    }

    out = {};
    out.conj_a = (trans_a == OZAKI_CONJ_TRANS);
    out.conj_b = (trans_b == OZAKI_CONJ_TRANS);
    const bool a_nt = (trans_a == OZAKI_NO_TRANS);
    const bool b_nt = (trans_b == OZAKI_NO_TRANS);

    if (order == OZAKI_ROW_MAJOR) {
        out.c_row_major = true;
        out.c_phys_outer = M;
        out.c_phys_inner = N;
        out.c_row_stride = (uint32_t)ldc;
        out.c_col_stride = 1u;
        if (a_nt) {
            out.a_k_contig = true;
            out.a_phys_outer = M;
            out.a_phys_inner = K;
            out.a_vec_stride = (uint32_t)lda;
            out.a_elem_stride = 1u;
        } else {
            out.a_k_contig = false;
            out.a_phys_outer = K;
            out.a_phys_inner = M;
            out.a_vec_stride = 1u;
            out.a_elem_stride = (uint32_t)lda;
        }
        if (b_nt) {
            out.b_k_contig = false;
            out.b_phys_outer = K;
            out.b_phys_inner = N;
            out.b_vec_stride = 1u;
            out.b_elem_stride = (uint32_t)ldb;
        } else {
            out.b_k_contig = true;
            out.b_phys_outer = N;
            out.b_phys_inner = K;
            out.b_vec_stride = (uint32_t)ldb;
            out.b_elem_stride = 1u;
        }
    } else {
        out.c_row_major = false;
        out.c_phys_outer = N;
        out.c_phys_inner = M;
        out.c_row_stride = 1u;
        out.c_col_stride = (uint32_t)ldc;
        if (a_nt) {
            out.a_k_contig = false;
            out.a_phys_outer = K;
            out.a_phys_inner = M;
            out.a_vec_stride = 1u;
            out.a_elem_stride = (uint32_t)lda;
        } else {
            out.a_k_contig = true;
            out.a_phys_outer = M;
            out.a_phys_inner = K;
            out.a_vec_stride = (uint32_t)lda;
            out.a_elem_stride = 1u;
        }
        if (b_nt) {
            out.b_k_contig = true;
            out.b_phys_outer = N;
            out.b_phys_inner = K;
            out.b_vec_stride = (uint32_t)ldb;
            out.b_elem_stride = 1u;
        } else {
            out.b_k_contig = false;
            out.b_phys_outer = K;
            out.b_phys_inner = N;
            out.b_vec_stride = 1u;
            out.b_elem_stride = (uint32_t)ldb;
        }
    }

    if (M == 0 || N == 0) {
        return true;
    }
    const int req_ldc = (out.c_phys_inner > 0) ? out.c_phys_inner : 1;
    if (ldc < req_ldc) return false;
    if (!check_ab || K == 0) {
        return true;
    }
    const int req_lda = (out.a_phys_inner > 0) ? out.a_phys_inner : 1;
    const int req_ldb = (out.b_phys_inner > 0) ? out.b_phys_inner : 1;
    return lda >= req_lda && ldb >= req_ldb;
}

static bool z_matrix_span_bytes(int outer, int inner, int ld, size_t *out_bytes) {
    if (outer <= 0 || inner <= 0 || ld < inner) {
        *out_bytes = 0;
        return true;
    }
    const size_t om1 = (size_t)(outer - 1);
    const size_t ld_sz = (size_t)ld;
    const size_t in_sz = (size_t)inner;
    const size_t max_elems = SIZE_MAX / sizeof(ozaki_complex64_t);
    if (in_sz > max_elems || om1 > (max_elems - in_sz) / ld_sz) {
        return false;
    }
    *out_bytes = (om1 * ld_sz + in_sz) * sizeof(ozaki_complex64_t);
    return true;
}

static bool z_matrices_overlap_strided(
    const void *p1, int outer1, int inner1, int ld1, size_t bytes1,
    const void *p2, int outer2, int inner2, int ld2, size_t bytes2) {
    if (!p1 || !p2 || outer1 <= 0 || inner1 <= 0 || outer2 <= 0 || inner2 <= 0 ||
        bytes1 == 0 || bytes2 == 0) {
        return false;
    }
    uintptr_t a0 = (uintptr_t)p1;
    uintptr_t b0 = (uintptr_t)p2;
    if (bytes1 > UINTPTR_MAX - a0 || bytes2 > UINTPTR_MAX - b0) {
        return true;
    }
    const uintptr_t a1 = a0 + bytes1;
    const uintptr_t b1 = b0 + bytes2;
    if (!(a0 < b1 && b0 < a1)) {
        return false;
    }

    size_t n1 = (size_t)outer1;
    size_t w1 = (size_t)inner1 * sizeof(ozaki_complex64_t);
    size_t s1 = (size_t)ld1 * sizeof(ozaki_complex64_t);
    if (inner1 == ld1) {
        n1 = 1u;
        w1 = bytes1;
        s1 = bytes1;
    }

    size_t n2 = (size_t)outer2;
    size_t w2 = (size_t)inner2 * sizeof(ozaki_complex64_t);
    size_t s2 = (size_t)ld2 * sizeof(ozaki_complex64_t);
    if (inner2 == ld2) {
        n2 = 1u;
        w2 = bytes2;
        s2 = bytes2;
    }

    if (s1 == s2 && n1 > 1u && n2 > 1u) {
        if (b0 < a0) {
            std::swap(a0, b0);
            std::swap(n1, n2);
            std::swap(w1, w2);
        }
        const size_t diff = (size_t)(b0 - a0);
        const size_t q = diff / s1;
        const size_t r = diff % s1;
        if (q < n1 && r < w1) return true;
        if (w2 > s1 - r && (q + 1u) < n1) return true;
        return false;
    }

    uintptr_t x0 = a0, y0 = b0, y1 = b1;
    size_t nx = n1, wx = w1, sx = s1;
    size_t ny = n2, wy = w2, sy = s2;
    if (n2 < n1) {
        x0 = b0; nx = n2; wx = w2; sx = s2;
        y0 = a0; y1 = a1; ny = n1; wy = w1; sy = s1;
    }

    size_t i_start = 0u;
    if (y0 > x0 && (size_t)(y0 - x0) >= wx) {
        i_start = ((size_t)(y0 - x0) - wx) / sx + 1u;
    }
    const size_t max_i = (size_t)(y1 - 1u - x0) / sx + 1u;
    const size_t i_end = std::min(max_i, nx);

    for (size_t i = i_start; i < i_end; ++i) {
        const uintptr_t lo = x0 + (uintptr_t)(i * sx);
        const uintptr_t hi = lo + (uintptr_t)wx;
        if (lo >= y1 || hi <= y0) continue;
        if (lo <= y0) return true;
        const size_t diff = (size_t)(lo - y0);
        const size_t j = diff / sy;
        const size_t r = diff % sy;
        if (j < ny && r < wy) return true;
        if ((j + 1u) < ny && (sy - r) < wx) return true;
    }
    return false;
}

static void z_init_info(ozaki_metal_zgemm_info_t *info) {
    if (!info) return;
    ozaki_metal_stage_event_t *events = info->profile.events;
    const size_t cap = info->profile.event_capacity;
    *info = {};
    info->profile.events = events;
    info->profile.event_capacity = cap;
    info->profile.actual_scale_backend = -1;
    info->profile.actual_encode_backend = -1;
    info->profile.actual_crt_backend = -1;
    info->profile.actual_crt_mode = -1;
}

static bool z_parse_backend_env(const char *val, bool allow_auto_metal, int &out) {
    if (allow_auto_metal && strcasecmp(val, "auto") == 0) {
        out = OZAKI_BACKEND_AUTO;
        return true;
    }
    if (allow_auto_metal && strcasecmp(val, "metal") == 0) {
        out = OZAKI_BACKEND_METAL;
        return true;
    }
    if (strcasecmp(val, "cpu_neon") == 0) {
        out = OZAKI_BACKEND_CPU_NEON;
        return true;
    }
    if (strcasecmp(val, "accelerate") == 0) {
        out = OZAKI_BACKEND_ACCELERATE;
        return true;
    }
    if (strcasecmp(val, "openblas") == 0) {
        out = OZAKI_BACKEND_OPENBLAS;
        return true;
    }
    return false;
}

static bool z_parse_u64_env(const char *val, uint64_t &out) {
    if (!val || val[0] < '0' || val[0] > '9') return false;
    errno = 0;
    char *end = nullptr;
    unsigned long long parsed = strtoull(val, &end, 10);
    if (errno != 0 || end == val || *end != '\0') return false;
    out = (uint64_t)parsed;
    return true;
}

static bool z_parse_swizzle_env(const char *val, int &out) {
    if (!val || val[0] < '0' || val[0] > '9') return false;
    errno = 0;
    char *end = nullptr;
    long parsed = strtol(val, &end, 10);
    if (errno != 0 || end == val || *end != '\0' || parsed < 0 || parsed > 4) return false;
    out = (int)parsed;
    return true;
}

struct ResolvedZgemmOptions {
    int raw_s;                  /* 0 or user-specified s */
    int s_2m;                   /* 1..22 when 2M applicable, else 0 */
    int s_4m;                   /* 1..24 for 4M explicit or imbalance fallback */
    ozaki_scale_mode_t scale_mode;
    ozaki_crt_mode_t crt_mode;
    int requested_backend;
    int cpu_fallback_backend;
    int zgemm_algo;             /* AUTO=0, 2M=1, 4M=2 */
    int imbalance_delta_bits;
    int tile_swizzle_log2;
    bool has_explicit_swizzle;
    int collect_timeline;
    uint64_t auto_min_flops;
    bool has_explicit_min_flops;
};

static bool z_resolve_options(
    const ozaki_metal_zgemm_options_t *options, ResolvedZgemmOptions &out) {
    ozaki_metal_zgemm_options_t opt;
    bool fallback_was_zero = false;
    if (options) {
        opt = *options;
        fallback_was_zero = (options->cpu_fallback_backend == 0);
    } else {
        ozaki_zgemm_options_init(&opt);
        fallback_was_zero = true;
    }

    if ((opt.scale_mode != OZAKI_SCALE_FAST && opt.scale_mode != OZAKI_SCALE_ACCU) ||
        opt.crt_mode < OZAKI_CRT_EXACT_INT || opt.crt_mode > OZAKI_CRT_DF32 ||
        opt.backend < OZAKI_BACKEND_AUTO || opt.backend > OZAKI_BACKEND_OPENBLAS ||
        (opt.cpu_fallback_backend != 0 &&
         opt.cpu_fallback_backend != OZAKI_BACKEND_CPU_NEON &&
         opt.cpu_fallback_backend != OZAKI_BACKEND_ACCELERATE &&
         opt.cpu_fallback_backend != OZAKI_BACKEND_OPENBLAS) ||
        (opt.zgemm_algo != OZAKI_ZGEMM_ALGO_AUTO &&
         opt.zgemm_algo != OZAKI_ZGEMM_ALGO_2M &&
         opt.zgemm_algo != OZAKI_ZGEMM_ALGO_4M) ||
        opt.imbalance_delta_bits < 0 ||
        opt.tile_swizzle_log2 < 0 || opt.tile_swizzle_log2 > 4 ||
        opt.collect_timeline < OZAKI_METAL_TIMELINE_OFF ||
        opt.collect_timeline > OZAKI_METAL_TIMELINE_FUSED) {
        return false;
    }

    int s_2m = 0;
    int s_4m = 16;
    if (opt.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) {
        if (opt.s < 0 || opt.s > OZAKI_Z2M_MAX_MODULI) return false;
        s_2m = (opt.s == 0) ? 18 : opt.s;
        s_4m = (opt.s == 0) ? 16 : std::max(16, std::min(opt.s, OZAKI_MAX_MODULI));
    } else if (opt.zgemm_algo == OZAKI_ZGEMM_ALGO_4M) {
        if (opt.s < 0 || opt.s > OZAKI_MAX_MODULI) return false;
        s_2m = 0;
        s_4m = (opt.s == 0) ? 16 : opt.s;
    } else {
        /* OZAKI_ZGEMM_ALGO_AUTO: s=0 => 18 for 2M, 16 on 4M fallback;
         * 1..22 => 2M primary + >=16 FP64 4M fallback; 23..24 => direct 4M. */
        if (opt.s < 0 || opt.s > OZAKI_MAX_MODULI) return false;
        if (opt.s > OZAKI_Z2M_MAX_MODULI) {
            s_2m = 0;
            s_4m = opt.s;
        } else {
            s_2m = (opt.s == 0) ? 18 : opt.s;
            s_4m = (opt.s == 0 || opt.s <= 18) ? 16 : std::min(opt.s, OZAKI_MAX_MODULI);
        }
    }

    out = {};
    out.raw_s = opt.s;
    out.s_2m = s_2m;
    out.s_4m = s_4m;
    out.scale_mode = (ozaki_scale_mode_t)opt.scale_mode;
    out.crt_mode = (ozaki_crt_mode_t)opt.crt_mode;
    out.requested_backend = opt.backend;
    out.cpu_fallback_backend = (opt.cpu_fallback_backend == 0)
        ? OZAKI_BACKEND_CPU_NEON : opt.cpu_fallback_backend;
    out.zgemm_algo = opt.zgemm_algo;
    out.imbalance_delta_bits = opt.imbalance_delta_bits;
    out.tile_swizzle_log2 = opt.tile_swizzle_log2;
    out.has_explicit_swizzle = (opt.tile_swizzle_log2 > 0);
    out.collect_timeline = opt.collect_timeline;
    out.auto_min_flops = opt.auto_min_flops;
    out.has_explicit_min_flops = (opt.auto_min_flops > 0);

    if (opt.backend == OZAKI_BACKEND_AUTO) {
        const char *env_backend = getenv("OZAKI_BACKEND");
        if (env_backend && env_backend[0] != '\0') {
            /* SME/NEON is real-only; complex calls ignore OZAKI_BACKEND=sme_neon and retain AUTO. */
            if (strcasecmp(env_backend, "sme_neon") != 0) {
                int parsed = OZAKI_BACKEND_AUTO;
                if (!z_parse_backend_env(env_backend, true, parsed)) return false;
                out.requested_backend = parsed;
            }
        }
        if (out.requested_backend == OZAKI_BACKEND_AUTO) {
            if (fallback_was_zero) {
                const char *env_fb = getenv("OZAKI_AUTO_FALLBACK_CPU");
                /* SME/NEON is a real-only override. Complex AUTO retains Option A. */
                if (env_fb && env_fb[0] != '\0' && strcasecmp(env_fb, "sme_neon") != 0) {
                    int parsed = OZAKI_BACKEND_CPU_NEON;
                    if (!z_parse_backend_env(env_fb, false, parsed)) return false;
                    out.cpu_fallback_backend = parsed;
                } else {
                    out.cpu_fallback_backend = ozaki_cpu_resolve_auto_zgemm_backend();
                }
            }
            if (opt.auto_min_flops == 0) {
                const char *env_min = getenv("OZAKI_AUTO_MIN_FLOPS");
                if (env_min && env_min[0] != '\0') {
                    uint64_t parsed = 0;
                    if (!z_parse_u64_env(env_min, parsed)) return false;
                    if (parsed > 0) {
                        out.auto_min_flops = parsed;
                        out.has_explicit_min_flops = true;
                    }
                }
            }
        }
    }
    if (opt.tile_swizzle_log2 == 0 &&
        (out.requested_backend == OZAKI_BACKEND_AUTO || out.requested_backend == OZAKI_BACKEND_METAL)) {
        const char *env_sw = getenv("OZAKI_TILE_SWIZZLE_LOG2");
        if (env_sw && env_sw[0] != '\0') {
            int parsed = 0;
            if (!z_parse_swizzle_env(env_sw, parsed)) return false;
            out.tile_swizzle_log2 = parsed;
            out.has_explicit_swizzle = true;
        }
    }
    return true;
}

static bool z_explicit_backend_available(int backend) {
    if (backend == OZAKI_BACKEND_ACCELERATE) return ozaki_cpu_accelerate_has_zgemm() != 0;
    if (backend == OZAKI_BACKEND_OPENBLAS) return ozaki_cpu_openblas_has_zgemm() != 0;
    return true;
}

static uint64_t z_compute_flops_sat(int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    const __uint128_t f = (__uint128_t)8 * (uint64_t)M * (uint64_t)N * (uint64_t)K;
    return (f > (__uint128_t)UINT64_MAX) ? UINT64_MAX : (uint64_t)f;
}

static int z_decide_target_backend(
    int supports_apple10, const ResolvedZgemmOptions &ro,
    int M, int N, int K,
    ozaki_complex64_t alpha, ozaki_complex64_t beta,
    bool &fell_back_nonfinite) {
    fell_back_nonfinite = false;
    if (ro.requested_backend != OZAKI_BACKEND_AUTO) {
        return ro.requested_backend;
    }
    if (!std::isfinite(alpha.re) || !std::isfinite(alpha.im) ||
        !std::isfinite(beta.re) || !std::isfinite(beta.im)) {
        fell_back_nonfinite = true;
        return ro.cpu_fallback_backend;
    }
    const uint64_t flops = z_compute_flops_sat(M, N, K);
    if (supports_apple10) {
        const uint64_t threshold = ro.has_explicit_min_flops
            ? ro.auto_min_flops : (2ULL * 512ULL * 512ULL * 512ULL);
        return (flops >= threshold) ? OZAKI_BACKEND_METAL : ro.cpu_fallback_backend;
    }
    return (ro.has_explicit_min_flops && flops >= ro.auto_min_flops)
        ? OZAKI_BACKEND_METAL : ro.cpu_fallback_backend;
}

static int z_resolve_effective_swizzle(
    int supports_apple10, int requested_swizzle, bool has_explicit_swizzle,
    int M, int N, int tile_m, int tile_n) {
    if (has_explicit_swizzle || requested_swizzle > 0) {
        return requested_swizzle;
    }
    if (supports_apple10 && M >= tile_m * 4 && N >= tile_n * 4 && (M >= 1024 || N >= 1024)) {
        return 2;
    }
    return 0;
}

static int z_resolve_safe_k_block(int max_safe_k_block) {
    int cap = (max_safe_k_block >= 32) ? max_safe_k_block : 1024;
    int kb = (cap / 32) * 32;
    return (kb >= 32) ? kb : 32;
}

static int z_run_cpu_backend(
    int cpu_backend, int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc) {
    switch (cpu_backend) {
        case OZAKI_BACKEND_CPU_NEON:
            return ozaki_cpu_neon_zgemm(order, trans_a, trans_b, M, N, K,
                                        alpha, A, lda, B, ldb, beta, C, ldc);
        case OZAKI_BACKEND_ACCELERATE:
            return ozaki_cpu_accelerate_zgemm(order, trans_a, trans_b, M, N, K,
                                              alpha, A, lda, B, ldb, beta, C, ldc);
        case OZAKI_BACKEND_OPENBLAS:
            return ozaki_cpu_openblas_zgemm(order, trans_a, trans_b, M, N, K,
                                            alpha, A, lda, B, ldb, beta, C, ldc);
        default:
            return -1;
    }
}

/* ============================================================================
 * Host Packing, Finiteness, Imbalance & Scaling Helpers
 * ============================================================================ */

static bool z_all_finite_strided(
    int rows, int cols, const ozaki_complex64_t *p, size_t row_stride, size_t col_stride) {
    for (int i = 0; i < rows; ++i) {
        const size_t roff = (size_t)i * row_stride;
        for (int j = 0; j < cols; ++j) {
            const ozaki_complex64_t v = p[roff + (size_t)j * col_stride];
            if (!std::isfinite(v.re) || !std::isfinite(v.im)) return false;
        }
    }
    return true;
}

static void z_pack_strided_to_tight(
    const ozaki_complex64_t *src, int phys_outer, int phys_inner, int ld,
    ozaki_complex64_t *dst) {
    if (phys_outer <= 0 || phys_inner <= 0) return;
    const size_t total_elems = (size_t)phys_outer * (size_t)phys_inner;
    const size_t row_bytes = (size_t)phys_inner * sizeof(ozaki_complex64_t);
    if (ld == phys_inner) {
        const size_t total_bytes = total_elems * sizeof(ozaki_complex64_t);
        if (total_bytes >= (size_t{256} * 1024u)) {
            const size_t chunk_bytes = size_t{256} * 1024u;
            const size_t nchunks = (total_bytes + chunk_bytes - 1u) / chunk_bytes;
            const char *s = reinterpret_cast<const char *>(src);
            char *d = reinterpret_cast<char *>(dst);
            ozaki_cpu_dispatch_apply(nchunks, ^(size_t c) {
                const size_t off = c * chunk_bytes;
                const size_t len = std::min(chunk_bytes, total_bytes - off);
                memcpy(d + off, s + off, len);
            });
            return;
        }
        memcpy(dst, src, total_bytes);
        return;
    }
    if (total_elems >= 16384u && phys_outer >= 16) {
        const size_t rows_per_task = std::max<size_t>(1u, 16384u / (size_t)phys_inner);
        const size_t ntasks = ((size_t)phys_outer + rows_per_task - 1u) / rows_per_task;
        ozaki_cpu_dispatch_apply(ntasks, ^(size_t t) {
            const size_t r0 = t * rows_per_task;
            const size_t r1 = std::min((size_t)phys_outer, r0 + rows_per_task);
            for (size_t o = r0; o < r1; ++o) {
                memcpy(dst + o * (size_t)phys_inner, src + o * (size_t)ld, row_bytes);
            }
        });
        return;
    }
    for (int o = 0; o < phys_outer; ++o) {
        memcpy(dst + (size_t)o * (size_t)phys_inner, src + (size_t)o * (size_t)ld, row_bytes);
    }
}

static void z_unpack_tight_to_strided(
    const ozaki_complex64_t *src, int phys_outer, int phys_inner,
    ozaki_complex64_t *dst, int ld) {
    if (phys_outer <= 0 || phys_inner <= 0) return;
    const size_t total_elems = (size_t)phys_outer * (size_t)phys_inner;
    const size_t row_bytes = (size_t)phys_inner * sizeof(ozaki_complex64_t);
    if (ld == phys_inner) {
        const size_t total_bytes = total_elems * sizeof(ozaki_complex64_t);
        if (total_bytes >= (size_t{256} * 1024u)) {
            const size_t chunk_bytes = size_t{256} * 1024u;
            const size_t nchunks = (total_bytes + chunk_bytes - 1u) / chunk_bytes;
            const char *s = reinterpret_cast<const char *>(src);
            char *d = reinterpret_cast<char *>(dst);
            ozaki_cpu_dispatch_apply(nchunks, ^(size_t c) {
                const size_t off = c * chunk_bytes;
                const size_t len = std::min(chunk_bytes, total_bytes - off);
                memcpy(d + off, s + off, len);
            });
            return;
        }
        memcpy(dst, src, total_bytes);
        return;
    }
    if (total_elems >= 16384u && phys_outer >= 16) {
        const size_t rows_per_task = std::max<size_t>(1u, 16384u / (size_t)phys_inner);
        const size_t ntasks = ((size_t)phys_outer + rows_per_task - 1u) / rows_per_task;
        ozaki_cpu_dispatch_apply(ntasks, ^(size_t t) {
            const size_t r0 = t * rows_per_task;
            const size_t r1 = std::min((size_t)phys_outer, r0 + rows_per_task);
            for (size_t o = r0; o < r1; ++o) {
                memcpy(dst + o * (size_t)ld, src + o * (size_t)phys_inner, row_bytes);
            }
        });
        return;
    }
    for (int o = 0; o < phys_outer; ++o) {
        memcpy(dst + (size_t)o * (size_t)ld, src + (size_t)o * (size_t)phys_inner, row_bytes);
    }
}

static void z_pack_subtile_to_tight(
    const ozaki_complex64_t *src, int v0, int e0, int nv, int ne,
    uint32_t vec_stride, uint32_t elem_stride, bool elem_contig,
    ozaki_complex64_t *dst) {
    if (nv <= 0 || ne <= 0) return;
    const ozaki_complex64_t *base =
        src + (size_t)v0 * (size_t)vec_stride + (size_t)e0 * (size_t)elem_stride;
    if (elem_contig) {
        z_pack_strided_to_tight(base, nv, ne, (int)vec_stride, dst);
    } else {
        z_pack_strided_to_tight(base, ne, nv, (int)elem_stride, dst);
    }
}

static void z_unpack_tight_to_subtile(
    const ozaki_complex64_t *src, ozaki_complex64_t *dst,
    int i0, int j0, int bm, int bn,
    uint32_t row_stride, uint32_t col_stride, bool c_row_major) {
    if (bm <= 0 || bn <= 0) return;
    ozaki_complex64_t *base =
        dst + (size_t)i0 * (size_t)row_stride + (size_t)j0 * (size_t)col_stride;
    if (c_row_major) {
        z_unpack_tight_to_strided(src, bm, bn, base, (int)row_stride);
    } else {
        z_unpack_tight_to_strided(src, bn, bm, base, (int)col_stride);
    }
}

static inline int z_f64_unbiased_exp(double x) {
    if (x == 0.0) return kZ2mZeroExp;
    int e = 0;
    (void)std::frexp(std::fabs(x), &e);
    return e - 1;
}

/* Returns max |peak_re - peak_im| across vectors where both Re and Im are nonzero,
 * or -1 if no vector has both nonzero Re and Im. Returns -2 if any non-finite element is seen. */
static int z_scan_vectors_finite_and_imbalance(
    int num_vecs, int len,
    const ozaki_complex64_t *base, size_t vec_stride, size_t elem_stride) {
    int max_delta = -1;
    for (int v = 0; v < num_vecs; ++v) {
        const ozaki_complex64_t *ptr = base + (size_t)v * vec_stride;
        int peak_re = kZ2mZeroExp;
        int peak_im = kZ2mZeroExp;
        for (int k = 0; k < len; ++k) {
            const ozaki_complex64_t z = ptr[(size_t)k * elem_stride];
            if (!std::isfinite(z.re) || !std::isfinite(z.im)) {
                return -2;
            }
            if (z.re != 0.0) {
                const int er = z_f64_unbiased_exp(z.re);
                if (er > peak_re) peak_re = er;
            }
            if (z.im != 0.0) {
                const int ei = z_f64_unbiased_exp(z.im);
                if (ei > peak_im) peak_im = ei;
            }
        }
        if (peak_re != kZ2mZeroExp && peak_im != kZ2mZeroExp) {
            int diff = peak_re - peak_im;
            if (diff < 0) diff = -diff;
            if (diff > max_delta) max_delta = diff;
        }
    }
    return max_delta;
}

static int32_t z_fast_shift_vector_host(
    int K, const ozaki_complex64_t *x, size_t stride, double log2_budget) {
    double amax = 0.0;
    for (int k = 0; k < K; ++k) {
        const ozaki_complex64_t v = x[(size_t)k * stride];
        const double ar = std::fabs(v.re);
        const double ai = std::fabs(v.im);
        if (ar > amax) amax = ar;
        if (ai > amax) amax = ai;
    }
    if (amax == 0.0) return 0;

    double sum_sq = 0.0;
    for (int k = 0; k < K; ++k) {
        const ozaki_complex64_t v = x[(size_t)k * stride];
        const double rr = v.re / amax;
        const double ri = v.im / amax;
        sum_sq += rr * rr + ri * ri;
    }
    const double log2_norm = std::log2(amax) + 0.5 * std::log2(sum_sq);
    return (int32_t)std::floor(0.5 * log2_budget - log2_norm);
}

static uint32_t z_finish_fast_shifts_host_terms(
    uint32_t vectors, uint32_t length, uint32_t vec_stride, uint32_t elem_stride,
    uint32_t terms_bound, const ozaki_mtl_z2m_scale_stats_t *gpu,
    const ozaki_complex64_t *values, double log2_budget, int32_t *shifts) {
    uint32_t host_vectors = 0;
    const double gpu_rel_margin = 0x1p-21 * ((double)terms_bound + 16.0);
    const double host_margin = 0x1p-46 * (2.0 * (double)length) + 0x1p-32;
    const double max_ns = 8.0 * (double)length;

    for (uint32_t i = 0; i < vectors; ++i) {
        const auto &stat = gpu[i];
        if (stat.exponent == kZ2mZeroExp && stat.norm_square == 0.0f) {
            shifts[i] = 0;
            continue;
        }
        const double norm_sq = stat.norm_square;
        if (gpu_rel_margin < 0.25 && stat.exponent >= -1074 && stat.exponent <= 1023 &&
            norm_sq >= 1.0 && norm_sq <= max_ns) {
            const double bias = 0.5 * log2_budget - stat.exponent;
            const double lo = std::floor(
                bias - 0.5 * std::log2(norm_sq / (1.0 - gpu_rel_margin)) - host_margin);
            const double hi = std::floor(
                bias - 0.5 * std::log2(norm_sq / (1.0 + gpu_rel_margin)) + host_margin);
            if (lo == hi) {
                shifts[i] = (int32_t)lo;
                continue;
            }
        }
        ++host_vectors;
        shifts[i] = z_fast_shift_vector_host(
            (int)length, values + (size_t)i * (size_t)vec_stride, elem_stride, log2_budget);
    }
    return host_vectors;
}

static uint8_t z_accu_ceil_hypot_host(ozaki_complex64_t v, int shift) {
    const double ar = std::fabs(v.re);
    const double ai = std::fabs(v.im);
    const double m = (ar > ai) ? ar : ai;
    if (m == 0.0) return 0u;
    int e = 0;
    (void)std::frexp(m, &e);
    if (e + shift <= -2) return 1u;
    const double sr = std::ldexp(ar, shift);
    const double si = std::ldexp(ai, shift);
    const double h = std::sqrt(sr * sr + si * si);
    const double h_up = std::nextafter(h, INFINITY);
    double c = std::ceil(h_up);
    if (c < 1.0) c = 1.0;
    if (c > 128.0) c = 128.0;
    return (uint8_t)c;
}

static int z_compute_shifts_accu_host(
    int M, int N, int K,
    const ozaki_complex64_t *A, size_t a_vec, size_t a_elem,
    const ozaki_complex64_t *B, size_t b_vec, size_t b_elem,
    double log2_budget, int32_t *mu, int32_t *nu) {
    if (ozaki_compute_shifts_workspace_bytes(M, N, K, OZAKI_SCALE_ACCU) == SIZE_MAX) {
        return -2;
    }
    std::vector<int32_t> alpha_sh, beta_sh;
    std::vector<uint8_t> Au8, Bu8;
    std::vector<uint64_t> U;
    try {
        alpha_sh.assign((size_t)M, 0);
        beta_sh.assign((size_t)N, 0);
        Au8.assign((size_t)M * (size_t)K, 0u);
        Bu8.assign((size_t)N * (size_t)K, 0u);
        U.assign((size_t)M * (size_t)N, 0ULL);
    } catch (...) {
        return -2;
    }

    for (int i = 0; i < M; ++i) {
        const ozaki_complex64_t *row = A + (size_t)i * a_vec;
        double rmax = 0.0;
        for (int k = 0; k < K; ++k) {
            const ozaki_complex64_t v = row[(size_t)k * a_elem];
            const double ar = std::fabs(v.re), ai = std::fabs(v.im);
            if (ar > rmax) rmax = ar;
            if (ai > rmax) rmax = ai;
        }
        if (rmax > 0.0) {
            int ea = 0;
            (void)std::frexp(rmax, &ea);
            alpha_sh[(size_t)i] = 6 - ea;
            for (int k = 0; k < K; ++k) {
                Au8[(size_t)i * (size_t)K + (size_t)k] =
                    z_accu_ceil_hypot_host(row[(size_t)k * a_elem], alpha_sh[(size_t)i]);
            }
        }
    }

    for (int j = 0; j < N; ++j) {
        const ozaki_complex64_t *col = B + (size_t)j * b_vec;
        double cmax = 0.0;
        for (int k = 0; k < K; ++k) {
            const ozaki_complex64_t v = col[(size_t)k * b_elem];
            const double ar = std::fabs(v.re), ai = std::fabs(v.im);
            if (ar > cmax) cmax = ar;
            if (ai > cmax) cmax = ai;
        }
        if (cmax > 0.0) {
            int eb = 0;
            (void)std::frexp(cmax, &eb);
            beta_sh[(size_t)j] = 6 - eb;
            for (int k = 0; k < K; ++k) {
                Bu8[(size_t)j * (size_t)K + (size_t)k] =
                    z_accu_ceil_hypot_host(col[(size_t)k * b_elem], beta_sh[(size_t)j]);
            }
        }
    }

    for (int i = 0; i < M; ++i) {
        const uint8_t *arow = &Au8[(size_t)i * (size_t)K];
        for (int j = 0; j < N; ++j) {
            const uint8_t *bcol = &Bu8[(size_t)j * (size_t)K];
            uint64_t acc = 0ULL;
            for (int k = 0; k < K; ++k) {
                acc += (uint64_t)arow[k] * (uint64_t)bcol[k];
            }
            U[(size_t)i * (size_t)N + (size_t)j] = acc;
        }
    }

    ozaki_accu_shifts_from_bound(M, N, U.data(), alpha_sh.data(), beta_sh.data(),
                                 log2_budget, mu, nu);
    return 0;
}

/* ============================================================================
 * 2M Parameter Struct Builders & Metal Dispatch Helpers
 * ============================================================================ */

static void z_fill_moduli_buf(const ozaki_z2m_moduli_table_t &ztbl, ozaki_mtl_z2m_moduli_buf_t &out) {
    memset(&out, 0, sizeof(out));
    for (int t = 0; t < ztbl.s; ++t) {
        out.m[t] = (uint32_t)ztbl.m[t];
        out.r[t] = (uint32_t)ztbl.r[t];
    }
}

static void z_fill_duplicated_moduli(id<MTLBuffer> buf, const ozaki_z2m_moduli_table_t &ztbl) {
    auto *dst = static_cast<uint32_t *>(buf.contents);
    memset(dst, 0, 2 * OZAKI_MTL_Z2M_MAX_MODULI * sizeof(uint32_t));
    for (int t = 0; t < ztbl.s; ++t) {
        const uint32_t mt = (uint32_t)ztbl.m[t];
        dst[2 * t]     = mt;
        dst[2 * t + 1] = mt;
    }
}

static void z_fill_fused_se_params(
    int rows, int cols, int rows_pad, int cols_pad, int s,
    bool conj, uint32_t vec_stride, uint32_t elem_stride,
    int imbalance_delta_bits, uint32_t tg_threads, double log2_budget,
    ozaki_mtl_z2m_fused_se_params_t &out) {
    memset(&out, 0, sizeof(out));
    out.rows = rows;
    out.cols = cols;
    out.rows_pad = rows_pad;
    out.cols_pad = cols_pad;
    out.s = s;
    out.conj_flag = conj ? 1u : 0u;
    out.vec_stride = vec_stride;
    out.elem_stride = elem_stride;
    out.imbalance_delta_bits = imbalance_delta_bits;
    out.row_offset = 0u;
    out.total_rows = (uint32_t)rows;

    const double half_budget = 0.5 * log2_budget;
    const int32_t half_int = (int32_t)std::floor(half_budget);
    const float half_frac = (float)(half_budget - (double)half_int);
    const uint32_t lane_terms = 2u * (((uint32_t)cols + tg_threads - 1u) / tg_threads);
    const double gpu_rel_margin = 0x1p-21 * ((double)lane_terms + 16.0);
    const double host_margin = 0x1p-46 * (2.0 * (double)cols) + 0x1p-32;
    const bool allow_gpu = (gpu_rel_margin < 0.25);

    float inv_minus = 1.0f;
    float inv_plus = 1.0f;
    if (allow_gpu) {
        inv_minus = std::nextafterf(
            std::nextafterf((float)(1.0 / (1.0 - gpu_rel_margin)), INFINITY), INFINITY);
        inv_plus = std::nextafterf(
            std::nextafterf((float)(1.0 / (1.0 + gpu_rel_margin)), 0.0f), 0.0f);
    }
    const double max_ns_d = 8.0 * (double)cols;
    float max_ns_f = (float)max_ns_d;
    if ((double)max_ns_f > max_ns_d) {
        max_ns_f = std::nextafterf(max_ns_f, 0.0f);
    }
    const float fp32_margin = (float)(host_margin + 0x1p-20);

    out.allow_gpu_accept = allow_gpu ? 1u : 0u;
    out.half_budget_int = half_int;
    out.half_budget_frac = half_frac;
    out.inv_one_minus_margin = inv_minus;
    out.inv_one_plus_margin = inv_plus;
    out.fp32_margin = fp32_margin;
    out.max_norm_square = max_ns_f;
}

static void z_choose_col_chunks(
    uint32_t length, uint32_t &chunk_k, uint32_t &chunks, uint32_t &terms_bound) {
    chunk_k = 256u;
    if (length > 16384u) {
        chunk_k = ((length + 63u) / 64u + 31u) & ~31u;
    }
    chunks = (length + chunk_k - 1u) / chunk_k;
    if (chunks == 0u) chunks = 1u;
    terms_bound = 2u * ((chunk_k + 7u) / 8u) + 8u + chunks;
}

static void z_fill_col_reduce_params(
    uint32_t vectors, uint32_t length, uint32_t chunks, uint32_t terms_bound,
    int imbalance_delta_bits, double log2_budget,
    ozaki_mtl_z2m_col_reduce_params_t &out) {
    memset(&out, 0, sizeof(out));
    out.vectors = vectors;
    out.chunks = chunks;
    out.imbalance_delta_bits = imbalance_delta_bits;

    const double half_budget = 0.5 * log2_budget;
    const int32_t half_int = (int32_t)std::floor(half_budget);
    const float half_frac = (float)(half_budget - (double)half_int);
    const double gpu_rel_margin = 0x1p-21 * ((double)terms_bound + 16.0);
    const double host_margin = 0x1p-46 * (2.0 * (double)length) + 0x1p-32;
    const bool allow_gpu = (gpu_rel_margin < 0.25);

    float inv_minus = 1.0f;
    float inv_plus = 1.0f;
    if (allow_gpu) {
        inv_minus = std::nextafterf(
            std::nextafterf((float)(1.0 / (1.0 - gpu_rel_margin)), INFINITY), INFINITY);
        inv_plus = std::nextafterf(
            std::nextafterf((float)(1.0 / (1.0 + gpu_rel_margin)), 0.0f), 0.0f);
    }
    const double max_ns_d = 8.0 * (double)length;
    float max_ns_f = (float)max_ns_d;
    if ((double)max_ns_f > max_ns_d) {
        max_ns_f = std::nextafterf(max_ns_f, 0.0f);
    }
    const float fp32_margin = (float)(host_margin + 0x1p-20);

    out.allow_gpu_accept = allow_gpu ? 1u : 0u;
    out.half_budget_int = half_int;
    out.half_budget_frac = half_frac;
    out.inv_one_minus_margin = inv_minus;
    out.inv_one_plus_margin = inv_plus;
    out.fp32_margin = fp32_margin;
    out.max_norm_square = max_ns_f;
}

static bool z_encode_col_chunked_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> vals, id<MTLBuffer> partials,
    const ozaki_mtl_z2m_col_chunk_params_t &cp,
    size_t vals_offset = 0) {
    if (!st->pso_col_chunked || st->pso_col_chunked.maxTotalThreadsPerThreadgroup < 256 ||
        cp.vectors == 0u || cp.chunks == 0u) {
        return false;
    }
    [enc setComputePipelineState:st->pso_col_chunked];
    [enc setBuffer:vals offset:vals_offset atIndex:0];
    [enc setBuffer:partials offset:0 atIndex:1];
    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)cp.vectors + 31u) / 32u, (NSUInteger)cp.chunks, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

static bool z_encode_col_reduce_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> partials, id<MTLBuffer> shifts_out, id<MTLBuffer> scan_out,
    id<MTLBuffer> status_flag, const ozaki_mtl_z2m_col_reduce_params_t &rp) {
    if (!st->pso_col_reduce || st->pso_col_reduce.maxTotalThreadsPerThreadgroup < 64 ||
        rp.vectors == 0u) {
        return false;
    }
    const NSUInteger tg = std::min<NSUInteger>(256, st->pso_col_reduce.maxTotalThreadsPerThreadgroup);
    [enc setComputePipelineState:st->pso_col_reduce];
    [enc setBuffer:partials offset:0 atIndex:0];
    [enc setBuffer:shifts_out offset:0 atIndex:1];
    [enc setBuffer:scan_out offset:0 atIndex:2];
    [enc setBuffer:status_flag offset:0 atIndex:3];
    [enc setBytes:&rp length:sizeof(rp) atIndex:4];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)rp.vectors, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    return true;
}

static void z_fill_crt_params(
    const ozaki_z2m_moduli_table_t &ztbl, int M, int N, ozaki_mtl_z2m_crt_params_t &out) {
    memset(&out, 0, sizeof(out));
    const ozaki_moduli_table_t &tbl = ztbl.crt_table;
    const int m_nlimbs = std::clamp(tbl.M_nlimbs, 0, OZAKI_MTL_Z2M_MAX_LIMBS);
    const int m_half_nlimbs = std::clamp(tbl.M_half_nlimbs, 0, m_nlimbs);

    out.s = ztbl.s;
    out.M = M;
    out.N = N;
    out.M_nlimbs = m_nlimbs;
    out.M_half_nlimbs = m_half_nlimbs;
    for (int t = 0; t < ztbl.s; ++t) {
        out.m[t] = (uint32_t)ztbl.m[t];
        out.inv2[t] = (uint32_t)ztbl.inv2[t];
        out.inv2r[t] = (uint32_t)ztbl.inv2r[t];
        out.q_weight_f32[t] = tbl.q_weight_f32[t];
        const int nlim = std::clamp(tbl.Mi_yi_nlimbs[t], 0, m_nlimbs);
        out.Mi_yi_nlimbs[t] = nlim;
        std::copy_n(tbl.Mi_yi_limbs[t], nlim, out.Mi_yi_limbs[t]);
    }
    std::copy_n(tbl.M_limbs, m_nlimbs, out.M_limbs);
    std::copy_n(tbl.M_half_limbs, m_half_nlimbs, out.M_half_limbs);
}

static bool z_fill_epilogue(
    ozaki_complex64_t alpha, ozaki_complex64_t beta,
    uint32_t c_row_stride, uint32_t c_col_stride,
    ozaki_mtl_z2m_epilogue_t &ep) {
    memset(&ep, 0, sizeof(ep));
    ozaki_alpha_decomp_t ar_dec = {};
    ozaki_alpha_decomp_t ai_dec = {};
    if (ozaki_decompose_alpha(alpha.re, &ar_dec) != 0 ||
        ozaki_decompose_alpha(alpha.im, &ai_dec) != 0) {
        return false;
    }

    ep.alpha_re_kind = ar_dec.kind;
    ep.alpha_re_sign = ar_dec.sign;
    ep.alpha_re_exp2 = ar_dec.exp2_shift;
    ep.alpha_re_nlimbs = ar_dec.mant_nlimbs;
    for (int i = 0; i < 4; ++i) ep.alpha_re_limbs[i] = ar_dec.mant_limbs[i];

    ep.alpha_im_kind = ai_dec.kind;
    ep.alpha_im_sign = ai_dec.sign;
    ep.alpha_im_exp2 = ai_dec.exp2_shift;
    ep.alpha_im_nlimbs = ai_dec.mant_nlimbs;
    for (int i = 0; i < 4; ++i) ep.alpha_im_limbs[i] = ai_dec.mant_limbs[i];

    if (beta.re == 0.0 && beta.im == 0.0) {
        ep.beta_kind = 0;
    } else if (beta.im == 0.0) {
        if (beta.re == 1.0) ep.beta_kind = 1;
        else if (beta.re == -1.0) ep.beta_kind = 2;
        else ep.beta_kind = 3;
    } else {
        ep.beta_kind = 4;
    }
    const ozaki_u32pair_t br = ozaki_f64_to_u32pair(beta.re);
    const ozaki_u32pair_t bi = ozaki_f64_to_u32pair(beta.im);
    ep.beta_re_lo = br.lo;
    ep.beta_re_hi = br.hi;
    ep.beta_im_lo = bi.lo;
    ep.beta_im_hi = bi.hi;
    ep.c_row_stride = c_row_stride;
    ep.c_col_stride = c_col_stride;
    return true;
}

static bool z_encode_fused_se_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> vals, id<MTLBuffer> shifts_out, id<MTLBuffer> scan_out,
    id<MTLBuffer> out_planes, const ozaki_mtl_z2m_moduli_buf_t &mbuf,
    id<MTLBuffer> status_flag, const ozaki_mtl_z2m_fused_se_params_t &fp,
    uint32_t tg_threads, size_t vals_offset = 0) {
    id<MTLComputePipelineState> pso = (tg_threads == 256u) ? st->pso_fused_256 : st->pso_fused_128;
    if (!pso || pso.maxTotalThreadsPerThreadgroup < tg_threads || fp.rows_pad <= 0) {
        return false;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:vals offset:vals_offset atIndex:0];
    [enc setBuffer:shifts_out offset:0 atIndex:1];
    [enc setBuffer:scan_out offset:0 atIndex:2];
    [enc setBuffer:out_planes offset:0 atIndex:3];
    [enc setBytes:&mbuf length:sizeof(mbuf) atIndex:4];
    [enc setBuffer:status_flag offset:0 atIndex:5];
    [enc setBytes:&fp length:sizeof(fp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)fp.rows_pad, 1, 1)
        threadsPerThreadgroup:MTLSizeMake((NSUInteger)tg_threads, 1, 1)];
    return true;
}

static bool z_encode_scale_only_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> vals, id<MTLBuffer> shifts_out, id<MTLBuffer> scan_out,
    id<MTLBuffer> status_flag, const ozaki_mtl_z2m_fused_se_params_t &fp,
    uint32_t tg_threads, size_t vals_offset = 0) {
    id<MTLComputePipelineState> pso =
        (tg_threads == 256u) ? st->pso_scale_only_256 : st->pso_scale_only_128;
    if (!pso || pso.maxTotalThreadsPerThreadgroup < tg_threads || fp.rows <= 0) {
        return false;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:vals offset:vals_offset atIndex:0];
    [enc setBuffer:shifts_out offset:0 atIndex:1];
    [enc setBuffer:scan_out offset:0 atIndex:2];
    [enc setBuffer:status_flag offset:0 atIndex:3];
    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)fp.rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake((NSUInteger)tg_threads, 1, 1)];
    return true;
}

static bool z_encode_finite_check_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> c_buf, id<MTLBuffer> status_flag,
    uint32_t rows, uint32_t cols, uint32_t row_stride, uint32_t col_stride,
    size_t c_offset = 0) {
    if (!st->pso_check_finite || st->pso_check_finite.maxTotalThreadsPerThreadgroup < 256) {
        return false;
    }
    const ozaki_mtl_z2m_finite_params_t fp = {rows, cols, row_stride, col_stride};
    const bool rows_across = (col_stride > row_stride);
    const uint32_t fast_dim = rows_across ? rows : cols;
    const uint32_t slow_dim = rows_across ? cols : rows;
    const MTLSize grid = MTLSizeMake(((NSUInteger)fast_dim + 3u) >> 2, (NSUInteger)slow_dim, 1);
    [enc setComputePipelineState:st->pso_check_finite];
    [enc setBuffer:c_buf offset:c_offset atIndex:0];
    [enc setBuffer:status_flag offset:0 atIndex:1];
    [enc setBytes:&fp length:sizeof(fp) atIndex:2];
    [enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

static bool z_encode_finite_check_upper_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> c_buf, id<MTLBuffer> status_flag,
    uint32_t N, uint32_t row_stride, uint32_t col_stride,
    size_t c_offset = 0) {
    if (!st->pso_check_finite_upper || st->pso_check_finite_upper.maxTotalThreadsPerThreadgroup < 256) {
        return false;
    }
    const ozaki_mtl_z2m_finite_params_t fp = {N, N, row_stride, col_stride};
    const MTLSize grid = MTLSizeMake(((NSUInteger)N + 3u) >> 2, (NSUInteger)N, 1);
    [enc setComputePipelineState:st->pso_check_finite_upper];
    [enc setBuffer:c_buf offset:c_offset atIndex:0];
    [enc setBuffer:status_flag offset:0 atIndex:1];
    [enc setBytes:&fp length:sizeof(fp) atIndex:2];
    [enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

static bool z_encode_operand_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> vals, id<MTLBuffer> shifts, id<MTLBuffer> out_planes,
    const ozaki_mtl_z2m_moduli_buf_t &mbuf,
    const ozaki_mtl_z2m_encode_params_t &ep,
    id<MTLBuffer> status_flag = nil,
    size_t vals_offset = 0,
    size_t shifts_offset = 0) {
    const bool use_trans = (ep.vec_stride == 1u && ep.elem_stride > 1u);
    const NSUInteger cols_c4 = (NSUInteger)(ep.cols_pad >> 2);
    const NSUInteger rows_pad = (NSUInteger)ep.rows_pad;
    if (cols_c4 == 0 || rows_pad == 0) return false;

    if (use_trans) {
        id<MTLComputePipelineState> pso = status_flag ? st->pso_enc_trans_guarded : st->pso_enc_trans;
        if (!pso || pso.maxTotalThreadsPerThreadgroup < 256) return false;
        [enc setComputePipelineState:pso];
        [enc setBuffer:vals offset:vals_offset atIndex:0];
        [enc setBuffer:shifts offset:shifts_offset atIndex:1];
        [enc setBuffer:out_planes offset:0 atIndex:2];
        [enc setBytes:&mbuf length:sizeof(mbuf) atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((cols_c4 + 15) / 16, (rows_pad + 15) / 16, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        return true;
    }

    id<MTLComputePipelineState> pso = status_flag ? st->pso_enc_direct_guarded : st->pso_enc_direct;
    if (!pso || pso.maxTotalThreadsPerThreadgroup < 256) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:vals offset:vals_offset atIndex:0];
    [enc setBuffer:shifts offset:shifts_offset atIndex:1];
    [enc setBuffer:out_planes offset:0 atIndex:2];
    [enc setBytes:&mbuf length:sizeof(mbuf) atIndex:3];
    [enc setBytes:&ep length:sizeof(ep) atIndex:4];
    if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:5];
    [enc dispatchThreads:MTLSizeMake(cols_c4, rows_pad, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    return true;
}

static bool z_encode_gemm_k_blocks(
    const ozaki_metal_zgemm_runtime_t &rt, id<MTLCommandBuffer> cb,
    int batch, int k_block,
    id<MTLBuffer> a_mod, id<MTLBuffer> b_mod, id<MTLBuffer> c_rem,
    id<MTLBuffer> moduli_2s, ozaki_mtl_gemm_params_t gp,
    id<MTLBuffer> status_flag = nil,
    bool initial_accumulate = false) {
    const bool aligned_single_k =
        (gp.M == gp.M_pad) && (gp.N == gp.N_pad) && (gp.K_pad <= k_block);
    id<MTLComputePipelineState> pso = nil;
    if (status_flag) {
        if (aligned_single_k && !initial_accumulate && rt.pso_gemm_mod_u8_aligned_guarded) {
            pso = rt.pso_gemm_mod_u8_aligned_guarded;
        } else if (aligned_single_k && initial_accumulate && rt.pso_gemm_mod_u8_aligned_accum_guarded) {
            pso = rt.pso_gemm_mod_u8_aligned_accum_guarded;
        } else {
            pso = rt.pso_gemm_mod_u8_guarded;
        }
    } else {
        if (aligned_single_k && !initial_accumulate && rt.pso_gemm_mod_u8_aligned) {
            pso = rt.pso_gemm_mod_u8_aligned;
        } else if (aligned_single_k && initial_accumulate && rt.pso_gemm_mod_u8_aligned_accum) {
            pso = rt.pso_gemm_mod_u8_aligned_accum;
        } else {
            pso = rt.pso_gemm_mod_u8;
        }
    }
    if (!pso) return false;
    const NSUInteger sgw = pso.threadExecutionWidth;
    const MTLSize tg_grid = MTLSizeMake((NSUInteger)(gp.N_pad / rt.tile_n),
                                        (NSUInteger)(gp.M_pad / rt.tile_m),
                                        (NSUInteger)batch);
    const MTLSize tg_size = MTLSizeMake(sgw * (NSUInteger)rt.tile_sg, 1, 1);

    for (int k0 = 0; k0 < gp.K_pad; k0 += gp.k_len) {
        gp.k_offset = k0;
        gp.k_len = std::min(k_block, gp.K_pad - k0);
        gp.accumulate_rem = (initial_accumulate || (k0 != 0)) ? 1 : 0;

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:pso];
        [enc setBuffer:a_mod offset:0 atIndex:0];
        [enc setBuffer:b_mod offset:0 atIndex:1];
        [enc setBuffer:c_rem offset:0 atIndex:2];
        [enc setBuffer:moduli_2s offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:5];
        [enc dispatchThreadgroups:tg_grid threadsPerThreadgroup:tg_size];
        [enc endEncoding];
    }
    return true;
}

static bool z_encode_zherk_gemm_k_blocks(
    const ZgemmMetalState *st, const ozaki_metal_zgemm_runtime_t &rt, id<MTLCommandBuffer> cb,
    int s, int k_block,
    id<MTLBuffer> l_mod, id<MTLBuffer> c_rem,
    id<MTLBuffer> moduli_2s, ozaki_mtl_gemm_params_t gp,
    id<MTLBuffer> status_flag = nil) {
    const bool aligned_single_k =
        (gp.M == gp.M_pad) && (gp.N == gp.N_pad) && (gp.K_pad <= k_block);
    id<MTLComputePipelineState> pso = nil;
    if (status_flag) {
        pso = (aligned_single_k && st->pso_zherk_mpp_mod_u8_aligned_guarded)
            ? st->pso_zherk_mpp_mod_u8_aligned_guarded : st->pso_zherk_mpp_mod_u8_guarded;
    } else {
        pso = (aligned_single_k && st->pso_zherk_mpp_mod_u8_aligned)
            ? st->pso_zherk_mpp_mod_u8_aligned : st->pso_zherk_mpp_mod_u8;
    }
    if (!pso) return false;
    const NSUInteger sgw = pso.threadExecutionWidth;
    const MTLSize tg_grid = MTLSizeMake((NSUInteger)(gp.N_pad / rt.tile_n),
                                        (NSUInteger)(gp.M_pad / rt.tile_m),
                                        (NSUInteger)s);
    const MTLSize tg_size = MTLSizeMake(sgw * (NSUInteger)rt.tile_sg, 1, 1);

    for (int k0 = 0; k0 < gp.K_pad; k0 += gp.k_len) {
        gp.k_offset = k0;
        gp.k_len = std::min(k_block, gp.K_pad - k0);
        gp.accumulate_rem = (k0 != 0) ? 1 : 0;

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:pso];
        [enc setBuffer:l_mod offset:0 atIndex:0];
        [enc setBuffer:c_rem offset:0 atIndex:1];
        [enc setBuffer:moduli_2s offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:4];
        [enc dispatchThreadgroups:tg_grid threadsPerThreadgroup:tg_size];
        [enc endEncoding];
    }
    return true;
}

static bool z_encode_crt_cb(
    ZgemmMetalState *st, id<MTLCommandBuffer> cb,
    id<MTLBuffer> c_rem, id<MTLBuffer> mu_buf, id<MTLBuffer> nu_buf,
    id<MTLBuffer> c_out, const ozaki_mtl_z2m_crt_params_t &cp,
    const ozaki_mtl_z2m_epilogue_t &ep, id<MTLBuffer> status_flag = nil,
    size_t mu_offset = 0, size_t c_offset = 0,
    id<MTLBuffer> crt_out_nf = nil, bool *out_nf_tracked = nullptr,
    size_t nu_offset = 0) {
    if (out_nf_tracked) *out_nf_tracked = false;
    const bool guarded = (status_flag != nil);
    const Z2mLowSCrtPsos *low_s =
        (cp.s >= 8 && cp.s <= 14) ? z_ensure_low_s_crt_psos(st, cp.s) : nullptr;
    const bool has_spec = (cp.s == 15 || cp.s == 16 || cp.s == 18 || low_s != nullptr);
    const bool is_fast_a1_b0 =
        (ep.alpha_re_kind == 1 && ep.alpha_im_kind == 0 && ep.beta_kind == 0 &&
         ep.c_col_stride == 1u && (cp.N & 1) == 0 && ((nu_offset & 7u) == 0u));
    const bool is_pow2_tracked =
        (crt_out_nf != nil) &&
        (ep.alpha_im_kind == 0) &&
        (ep.alpha_re_kind == 1 || ep.alpha_re_kind == 2) &&
        (ep.beta_kind >= 0 && ep.beta_kind <= 2) &&
        (ep.c_col_stride == 1u) &&
        has_spec;

    id<MTLComputePipelineState> pso = nil;
    MTLSize grid = MTLSizeMake((NSUInteger)cp.N, (NSUInteger)cp.M, 1);
    MTLSize tg   = (ep.c_col_stride == 1u) ? MTLSizeMake(128, 2, 1) : MTLSizeMake(32, 8, 1);
    bool bind_nf = false;

    const bool alpha_exp_close =
        (ep.alpha_re_kind == 0 || ep.alpha_im_kind == 0 ||
         std::abs((int64_t)ep.alpha_re_exp2 - (int64_t)ep.alpha_im_exp2) <= 32LL);

    if (is_pow2_tracked) {
        if (low_s) {
            pso = guarded ? low_s->ep_pow2_guarded : low_s->ep_pow2;
        } else if (cp.s == 15) {
            pso = guarded ? st->pso_crt_ep_pow2_s15_guarded : st->pso_crt_ep_pow2_s15;
        } else if (cp.s == 16) {
            pso = guarded ? st->pso_crt_ep_pow2_s16_guarded : st->pso_crt_ep_pow2_s16;
        } else {
            pso = guarded ? st->pso_crt_ep_pow2_s18_guarded : st->pso_crt_ep_pow2_s18;
        }
        bind_nf = true;
    } else if (is_fast_a1_b0 && has_spec) {
        if (low_s) {
            pso = guarded ? low_s->fast_vec2_guarded : low_s->fast_vec2;
        } else if (cp.s == 15) {
            pso = guarded ? st->pso_crt_fast_vec2_s15_guarded : st->pso_crt_fast_vec2_s15;
        } else if (cp.s == 16) {
            pso = guarded ? st->pso_crt_fast_vec2_s16_guarded : st->pso_crt_fast_vec2_s16;
        } else {
            pso = guarded ? st->pso_crt_fast_vec2_s18_guarded : st->pso_crt_fast_vec2_s18;
        }
        grid = MTLSizeMake((NSUInteger)(cp.N >> 1), (NSUInteger)cp.M, 1);
        tg   = MTLSizeMake(64, 4, 1);
    } else if (alpha_exp_close && has_spec) {
        if (low_s) {
            pso = guarded ? low_s->ep_guarded : low_s->ep;
        } else if (cp.s == 15) {
            pso = guarded ? st->pso_crt_ep_s15_guarded : st->pso_crt_ep_s15;
        } else if (cp.s == 16) {
            pso = guarded ? st->pso_crt_ep_s16_guarded : st->pso_crt_ep_s16;
        } else {
            pso = guarded ? st->pso_crt_ep_s18_guarded : st->pso_crt_ep_s18;
        }
    } else {
        pso = guarded ? st->pso_crt_guarded : st->pso_crt_unguarded;
        tg  = MTLSizeMake(32, 8, 1);
    }

    if (!pso || pso.maxTotalThreadsPerThreadgroup < 256) return false;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:c_rem offset:0 atIndex:0];
    [enc setBuffer:mu_buf offset:mu_offset atIndex:1];
    [enc setBuffer:nu_buf offset:nu_offset atIndex:2];
    [enc setBuffer:c_out offset:c_offset atIndex:3];
    [enc setBytes:&cp length:sizeof(cp) atIndex:4];
    [enc setBytes:&ep length:sizeof(ep) atIndex:5];
    if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:6];
    if (bind_nf) [enc setBuffer:crt_out_nf offset:0 atIndex:(status_flag ? 7 : 6)];
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    if (out_nf_tracked) *out_nf_tracked = bind_nf;
    return true;
}

static bool z_encode_zherk_crt_cb(
    ZgemmMetalState *st, id<MTLCommandBuffer> cb,
    id<MTLBuffer> c_rem, id<MTLBuffer> mu_L, id<MTLBuffer> c_out,
    const ozaki_mtl_z2m_crt_params_t &cp, const ozaki_mtl_z2m_epilogue_t &ep,
    id<MTLBuffer> crt_out_nf, id<MTLBuffer> status_flag = nil, size_t c_offset = 0) {
    const bool guarded = (status_flag != nil);
    const Z2mLowSCrtPsos *low_s =
        (cp.s >= 8 && cp.s <= 14) ? z_ensure_low_s_crt_psos(st, cp.s) : nullptr;
    const bool is_pow2_fast =
        (ep.alpha_im_kind == 0) &&
        (ep.alpha_re_kind == 1 || ep.alpha_re_kind == 2) &&
        (ep.beta_kind >= 0 && ep.beta_kind <= 2) &&
        (ep.c_col_stride == 1u) &&
        (cp.s == 15 || cp.s == 16 || cp.s == 18 || low_s != nullptr);

    id<MTLComputePipelineState> pso = nil;
    if (is_pow2_fast) {
        if (low_s) {
            pso = guarded ? low_s->zherk_upper_guarded : low_s->zherk_upper;
        } else if (cp.s == 15) {
            pso = guarded ? st->pso_crt_zherk_upper_s15_guarded : st->pso_crt_zherk_upper_s15;
        } else if (cp.s == 16) {
            pso = guarded ? st->pso_crt_zherk_upper_s16_guarded : st->pso_crt_zherk_upper_s16;
        } else {
            pso = guarded ? st->pso_crt_zherk_upper_s18_guarded : st->pso_crt_zherk_upper_s18;
        }
    } else {
        pso = guarded ? st->pso_crt_zherk_upper_gen_guarded : st->pso_crt_zherk_upper_gen;
    }
    if (!pso || !crt_out_nf || pso.maxTotalThreadsPerThreadgroup < 256 || cp.N <= 0) return false;

    const uint64_t tiles = ((uint64_t)cp.N + 15ULL) >> 4;
    const uint64_t tri_blocks = (tiles * (tiles + 1ULL)) >> 1;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:c_rem offset:0 atIndex:0];
    [enc setBuffer:mu_L offset:0 atIndex:1];
    [enc setBuffer:c_out offset:c_offset atIndex:2];
    [enc setBytes:&cp length:sizeof(cp) atIndex:3];
    [enc setBytes:&ep length:sizeof(ep) atIndex:4];
    if (status_flag) {
        [enc setBuffer:status_flag offset:0 atIndex:5];
        [enc setBuffer:crt_out_nf offset:0 atIndex:6];
    } else {
        [enc setBuffer:crt_out_nf offset:0 atIndex:5];
    }
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)tri_blocks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [enc endEncoding];
    return true;
}

/* ============================================================================
 * Prepared-B ZGEMM Opaque Handle
 * ============================================================================ */

struct ozaki_metal_prepared_b_zgemm {
    ozaki_metal_ctx_t *ctx = nullptr;
    int order = OZAKI_ROW_MAJOR;
    int trans_b = OZAKI_NO_TRANS;
    int K = 0;
    int N = 0;
    int req_algo = OZAKI_ZGEMM_ALGO_AUTO;
    int s_2m = 0;
    int s_4m = 0;
    int crt_mode = OZAKI_CRT_LIMB16;
    int tile_n = 0;
    int n_pad = 0;
    int k_pad = 0;
    int b_phys_outer = 0;
    int b_phys_inner = 0;
    uint32_t b_tight_vec = 1u;
    uint32_t b_tight_elem = 1u;
    bool conj_b = false;
    int b_max_delta_bits = -1;
    bool has_2m = false;
    bool allow_lazy_4m = false;

    mutable std::mutex lazy_4m_mutex;
    mutable bool has_4m = false;
    mutable bool b_has_re = true;
    mutable bool b_has_im = true;
    mutable ozaki_metal_prepared_b_t *pb_re = nullptr;
    mutable ozaki_metal_prepared_b_t *pb_im = nullptr;

    ozaki_z2m_moduli_table_t ztbl = {};
    id<MTLBuffer> buf_B_mod_2m = nil;
    id<MTLBuffer> buf_nu_2m = nil;

    /* Page-aligned host snapshot of tight B (zero GPU mapping cost in prepare_b;
     * zero-copy wrapped via newBufferWithBytesNoCopy lazily if 4M is ever needed). */
    ozaki_complex64_t *b_z_tight_raw = nullptr;
    size_t b_z_tight_alloc_bytes = 0;
};

/* ============================================================================
 * 2M GPU Execution Core (Supports Both Uncached B and Prepared-B)
 * ============================================================================ */

class Z2mTimeline {
public:
    Z2mTimeline(ozaki_metal_profile_t *profile, uint64_t start, int m, int m_pad, int n, int n_pad)
        : profile_(profile), start_(start), m_(m), m_pad_(m_pad), n_(n), n_pad_(n_pad) {}

    bool submit(id<MTLCommandBuffer> cb, ozaki_metal_stage_t stage,
                int panel_idx = 0, int slot = 0, int row_begin = 0,
                int rows = -1, int rows_pad = -1) {
        const uint64_t submitted = profile_ ? ozaki_mtl_now_ns() : 0;
        [cb commit];
        return retire(cb, stage, submitted, panel_idx, slot, row_begin, rows, rows_pad);
    }

    bool retire(id<MTLCommandBuffer> cb, ozaki_metal_stage_t stage, uint64_t submitted,
                int panel_idx = 0, int slot = 0, int row_begin = 0,
                int rows = -1, int rows_pad = -1) {
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
        if (!profile_) return true;

        const double wall_begin = relative(submitted);
        const double wall_end = relative(ozaki_mtl_now_ns());
        const double gpu_begin = cb.GPUStartTime;
        const double gpu_end = cb.GPUEndTime;
        const bool has_gpu = gpu_begin > 0.0 && gpu_end > gpu_begin;
        const double gpu_begin_rel = gpu_begin * 1000.0 - (double)start_ * 1e-6;
        const double gpu_end_rel = gpu_end * 1000.0 - (double)start_ * 1e-6;
        all_gpu_ &= has_gpu;
        comparable_ &= has_gpu && gpu_begin_rel >= wall_begin - 0.025 &&
                       gpu_end_rel <= wall_end + 0.025;

        if (stage == OZAKI_METAL_STAGE_GEMM_MOD_U8) {
            profile_->gemm_wall_ms += (wall_end - wall_begin);
            const double gpu_ms = has_gpu ? (gpu_end - gpu_begin) * 1000.0 : 0.0;
            profile_->gemm_gpu_ms += gpu_ms;
            profile_->gemm_gpu_sum_ms += gpu_ms;
        }
        const auto source = has_gpu ? OZAKI_METAL_TIME_GPU_COMMAND_BUFFER
                                    : OZAKI_METAL_TIME_COMMAND_BUFFER_WALL;
        event(stage, source, has_gpu ? gpu_begin_rel : wall_begin,
              has_gpu ? gpu_end_rel : wall_end, panel_idx, slot, row_begin, rows, rows_pad);
        return true;
    }

    void host_scale(uint64_t begin) const {
        if (profile_) {
            event(OZAKI_METAL_STAGE_SCALE, OZAKI_METAL_TIME_CPU_WALL,
                  relative(begin), relative(ozaki_mtl_now_ns()), -1, -1, 0, m_, m_pad_);
        }
    }

    void finish() const {
        if (profile_) {
            profile_->gpu_timestamps_available = all_gpu_;
            profile_->gpu_timeline_comparable = comparable_;
        }
    }

private:
    double relative(uint64_t ns) const { return (double)(ns - start_) * 1e-6; }

    void event(ozaki_metal_stage_t stage, ozaki_metal_time_source_t source,
               double begin, double end, int panel_idx, int slot,
               int row_begin, int rows, int rows_pad) const {
        const size_t index = profile_->event_count++;
        if (profile_->events && index < profile_->event_capacity) {
            const bool call_level = stage == OZAKI_METAL_STAGE_SCALE || stage == OZAKI_METAL_STAGE_VALIDATE;
            const bool operand_b = stage == OZAKI_METAL_STAGE_ENCODE_B;
            const int p_idx = call_level ? -1 : panel_idx;
            const int p_slot = call_level ? -1 : slot;
            const int r_cnt = (rows >= 0) ? rows : (operand_b ? n_ : m_);
            const int r_pad = (rows_pad >= 0) ? rows_pad : (operand_b ? n_pad_ : m_pad_);
            profile_->events[index] = {stage, source, p_idx, p_slot, row_begin,
                                       r_cnt, r_pad, begin, end};
        }
    }

    ozaki_metal_profile_t *profile_;
    uint64_t start_;
    int m_;
    int m_pad_;
    int n_;
    int n_pad_;
    bool all_gpu_ = true;
    bool comparable_ = true;
};

struct Z2mPanelRowsOverride {
    bool active;  /* true iff OZAKI_Z2M_PANEL_ROWS parses to a non-zero integer */
    bool disable; /* true iff parsed < 0 (force full-matrix single panel) */
    long rows;    /* positive row count when active && !disable */
};

static Z2mPanelRowsOverride z_parse_2m_panel_rows_env(void) {
    const char *env = getenv("OZAKI_Z2M_PANEL_ROWS");
    if (!env || env[0] == '\0') {
        return {false, false, 0};
    }
    errno = 0;
    char *end = nullptr;
    const long parsed = strtol(env, &end, 10);
    if (errno != 0 || end == env || *end != '\0' || parsed == 0) {
        return {false, false, 0};
    }
    if (parsed < 0) {
        return {true, true, 0};
    }
    return {true, false, parsed};
}

static int z_resolve_2m_panel_rows(
    id<MTLDevice> dev, int M, int N, int K, int batch, int tile_m, int tile_n) {
    if (M <= 0 || tile_m <= 0) return M;
    const Z2mPanelRowsOverride ov = z_parse_2m_panel_rows_env();
    if (ov.active) {
        if (ov.disable) return M;
        const int capped = (ov.rows > (long)M) ? M : (int)ov.rows;
        const int aligned = ozaki_mtl_round_up_i(capped, tile_m);
        return (aligned > 0 && aligned < M) ? aligned : M;
    }

    const int m_pad = ozaki_mtl_round_up_i(M, tile_m);
    const int n_pad = ozaki_mtl_round_up_i(N, tile_n);
    const int k_pad = ozaki_mtl_round_up_i(K, 32);
    const bool mk_overflow = (m_pad <= 0) || ((int64_t)m_pad * (int64_t)k_pad > INT32_MAX);
    const uint64_t max_buf = dev ? (uint64_t)dev.maxBufferLength : UINT64_MAX;
    const uint64_t rec_ws = dev ? (uint64_t)dev.recommendedMaxWorkingSetSize : 0ULL;
    const uint64_t ws_budget = (rec_ws > 0ULL) ? ((rec_ws / 4ULL) * 3ULL) : UINT64_MAX;

    bool need_panel = mk_overflow;
    if (!need_panel && k_pad > 0 && n_pad > 0) {
        const __uint128_t a_bytes = (__uint128_t)(uint64_t)batch * (uint64_t)m_pad * (uint64_t)k_pad;
        const __uint128_t b_bytes = (__uint128_t)(uint64_t)batch * (uint64_t)n_pad * (uint64_t)k_pad;
        const __uint128_t c_bytes = (__uint128_t)(uint64_t)batch * (uint64_t)M * (uint64_t)N;
        if (a_bytes > (__uint128_t)max_buf || c_bytes > (__uint128_t)max_buf ||
            (a_bytes + b_bytes + c_bytes) > (__uint128_t)ws_budget) {
            need_panel = true;
        }
    }

    /* Full-matrix dispatch achieves peak 93-94% of M5 Pro INT8 ceiling (6.30-7.03 TF at 8192^3),
     * whereas small M-panels collapse vertical band reuse on Apple10. Auto-enable 2-slot M-panel
     * streaming ONLY for 32-bit extent overflow or when full workspace exceeds 75% of GPU working set. */
    if (need_panel) {
        int target = std::max(2048, tile_m * 8);
        target = ozaki_mtl_round_up_i(target, tile_m);
        while (target > tile_m && k_pad > 0 &&
               ((int64_t)target * (int64_t)k_pad > INT32_MAX ||
                (__uint128_t)(uint64_t)batch * (uint64_t)target * (uint64_t)k_pad > (__uint128_t)max_buf ||
                (__uint128_t)(uint64_t)batch * (uint64_t)target * (uint64_t)N > (__uint128_t)max_buf)) {
            target = std::max(tile_m, ozaki_mtl_round_up_i(target / 2, tile_m));
        }
        if (target > 0 && target < M) {
            return target;
        }
    }
    return M;
}

struct Z2mInFlightGuard {
    id<MTLCommandBuffer> cb0 = nil;
    id<MTLCommandBuffer> slot_cb[2] = {nil, nil};
    uint64_t slot_submit_ns[2] = {0, 0};
    int slot_panel[2] = {-1, -1};
    int slot_row_begin[2] = {0, 0};
    int slot_rows[2] = {0, 0};
    int slot_rows_pad[2] = {0, 0};

    ~Z2mInFlightGuard() {
        for (int s = 0; s < 2; ++s) {
            if (slot_cb[s]) {
                [slot_cb[s] waitUntilCompleted];
                slot_cb[s] = nil;
            }
        }
        if (cb0) {
            [cb0 waitUntilCompleted];
            cb0 = nil;
        }
    }

    bool retire_slot(int s, Z2mTimeline &tl) {
        if (!slot_cb[s]) return true;
        id<MTLCommandBuffer> cb = slot_cb[s];
        slot_cb[s] = nil;
        return tl.retire(cb, OZAKI_METAL_STAGE_GPU_PANEL, slot_submit_ns[s],
                         slot_panel[s], s, slot_row_begin[s], slot_rows[s], slot_rows_pad[s]);
    }

    bool retire_cb0() {
        if (!cb0) return true;
        id<MTLCommandBuffer> cb = cb0;
        cb0 = nil;
        [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusCompleted;
    }
};

struct Z2m3DBlockConfig {
    int bm;
    int bn;
    int bk;
    bool from_env;
};

static int z_parse_large_block_dim_env(void) {
    const char *raw = getenv("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM");
    if (!raw || raw[0] < '0' || raw[0] > '9') return 0;
    errno = 0;
    char *end = nullptr;
    const long val = strtol(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || val < 64 || val > 16384 || (val % 64) != 0) {
        return 0;
    }
    return (int)val;
}

static int z_balanced_tile_size(int dim, int b_max, int align) {
    if (dim <= b_max) return dim;
    const int min_div = std::max(align, b_max / 2);
    for (int cand = (b_max / align) * align; cand >= min_div; cand -= align) {
        if ((dim % cand) == 0) return cand;
    }
    const int tiles = 1 + (dim - 1) / b_max;
    const int raw = 1 + (dim - 1) / tiles;
    const int aligned = ozaki_mtl_round_up_i(raw, align);
    return std::min(b_max, aligned);
}

static int z_large_3d_blocking_dim_threshold(ozaki_resource_profile_t profile) {
    if (profile == OZAKI_RESOURCE_PROFILE_BACKGROUND) return 2048;
    if (profile == OZAKI_RESOURCE_PROFILE_BALANCED) return 4096;
    return 8192;
}

static bool z_budget_add_buf(
    uint64_t &total, size_t max_buf_len, size_t elem, std::initializer_list<int> dims) {
    size_t sz = 0;
    if (!ozaki_mtl_checked_size(max_buf_len, elem, dims, sz)) return false;
    const uint64_t req = std::max<uint64_t>((uint64_t)sz, 256ULL);
    if (req > max_buf_len || total > UINT64_MAX - req) return false;
    total += req;
    return true;
}

static bool z_estimate_2m_gpu_scale_bytes(
    size_t max_buf_len, int M, int N, int K,
    uint32_t a_vec, uint32_t a_elem,
    uint32_t b_vec, uint32_t b_elem,
    bool has_pb, uint64_t &out_bytes) {
    out_bytes = 0;
    uint64_t ws = 0;
    if (!z_budget_add_buf(ws, max_buf_len, sizeof(ozaki_mtl_z2m_scale_stats_t), {M}) ||
        (!has_pb && !z_budget_add_buf(ws, max_buf_len, sizeof(ozaki_mtl_z2m_scale_stats_t), {N})) ||
        !z_budget_add_buf(ws, max_buf_len, sizeof(uint32_t), {2})) {
        return false;
    }
    const bool use_col_a = (a_vec == 1u && a_elem > 1u && K >= 32);
    const bool use_col_b = (!has_pb && b_vec == 1u && b_elem > 1u && K >= 32);
    if (use_col_a || use_col_b) {
        uint32_t col_chunk_k = 0u, col_chunks = 0u, col_terms = 0u;
        z_choose_col_chunks((uint32_t)K, col_chunk_k, col_chunks, col_terms);
        (void)col_chunk_k;
        (void)col_terms;
        if (use_col_a &&
            !z_budget_add_buf(ws, max_buf_len, sizeof(ozaki_mtl_z2m_col_partial_t),
                              {(int)col_chunks, M})) {
            return false;
        }
        if (use_col_b &&
            !z_budget_add_buf(ws, max_buf_len, sizeof(ozaki_mtl_z2m_col_partial_t),
                              {(int)col_chunks, N})) {
            return false;
        }
    }
    out_bytes = ws;
    return true;
}

static bool z_estimate_2m_3d_workspace_bytes(
    const ozaki_metal_zgemm_runtime_t &rt,
    int M, int N, int K, int s, int bm, int bn, int bk,
    const ResolvedZgemmOptions &ro,
    bool has_nocopy_a, bool has_nocopy_b, bool has_nocopy_c,
    uint64_t &out_bytes) {
    out_bytes = 0;
    if (!rt.dev || M <= 0 || N <= 0 || K <= 0 || s <= 0 || bm <= 0 || bn <= 0 || bk <= 0) {
        return false;
    }
    const int batch = 2 * s;
    const int bm_pad = ozaki_mtl_round_up_i(bm, rt.tile_m);
    const int bn_pad = ozaki_mtl_round_up_i(bn, rt.tile_n);
    const int bk_pad = ozaki_mtl_round_up_i(bk, 32);
    if (bm_pad <= 0 || bn_pad <= 0 || bk_pad <= 0 ||
        (int64_t)bm_pad * (int64_t)bk_pad > INT32_MAX ||
        (int64_t)bn_pad * (int64_t)bk_pad > INT32_MAX) {
        return false;
    }

    const size_t max_buf = (size_t)rt.dev.maxBufferLength;
    uint64_t ws = 0;
    if (!z_budget_add_buf(ws, max_buf, sizeof(int32_t), {M}) ||
        !z_budget_add_buf(ws, max_buf, sizeof(int32_t), {N}) ||
        !z_budget_add_buf(ws, max_buf, sizeof(uint32_t), {2 * OZAKI_MTL_Z2M_MAX_MODULI}) ||
        !z_budget_add_buf(ws, max_buf, 1, {batch, bm_pad, bk_pad}) ||
        !z_budget_add_buf(ws, max_buf, 1, {batch, bn_pad, bk_pad}) ||
        !z_budget_add_buf(ws, max_buf, 1, {batch, bm, bn})) {
        return false;
    }
    if (!has_nocopy_a && !z_budget_add_buf(ws, max_buf, sizeof(ozaki_complex64_t), {bm, bk})) {
        return false;
    }
    if (!has_nocopy_b && !z_budget_add_buf(ws, max_buf, sizeof(ozaki_complex64_t), {bn, bk})) {
        return false;
    }
    if (!has_nocopy_c && !z_budget_add_buf(ws, max_buf, sizeof(ozaki_complex64_t), {bm, bn})) {
        return false;
    }
    if (ro.scale_mode == OZAKI_SCALE_ACCU) {
        const size_t accu_ws = ozaki_compute_shifts_workspace_bytes(M, N, K, OZAKI_SCALE_ACCU);
        if (accu_ws == SIZE_MAX || accu_ws > UINT64_MAX - ws) return false;
        ws += (uint64_t)accu_ws;
    }
    out_bytes = ws;
    return true;
}

static bool z_estimate_2m_full_workspace_bytes(
    const ozaki_metal_zgemm_runtime_t &rt,
    const ZBlasLayout &layout,
    int M, int N, int K, int s,
    const ozaki_metal_prepared_b_zgemm_t *pb,
    const ResolvedZgemmOptions &ro,
    bool has_nocopy_a, bool has_nocopy_b, bool has_nocopy_c,
    uint64_t &out_bytes) {
    out_bytes = 0;
    if (!rt.dev || M <= 0 || N <= 0 || K <= 0 || s <= 0) return false;
    const int batch = 2 * s;
    const int n_pad = ozaki_mtl_round_up_i(N, rt.tile_n);
    const int k_pad = ozaki_mtl_round_up_i(K, 32);
    const int panel_rows = z_resolve_2m_panel_rows(rt.dev, M, N, K, batch, rt.tile_m, rt.tile_n);
    const int panel_rows_pad = ozaki_mtl_round_up_i(panel_rows, rt.tile_m);
    const int panel_count = 1 + (M - 1) / panel_rows;
    const int slot_count = (panel_count > 1) ? 2 : 1;
    if (panel_rows_pad <= 0 || n_pad <= 0 || k_pad <= 0 ||
        (int64_t)panel_rows_pad * (int64_t)k_pad > INT32_MAX ||
        (int64_t)n_pad * (int64_t)k_pad > INT32_MAX) {
        return false;
    }

    const size_t max_buf = (size_t)rt.dev.maxBufferLength;
    uint64_t ws = 0;
    if (!z_budget_add_buf(ws, max_buf, sizeof(int32_t), {M}) ||
        !z_budget_add_buf(ws, max_buf, sizeof(ozaki_mtl_z2m_scale_stats_t), {M}) ||
        !z_budget_add_buf(ws, max_buf, sizeof(uint32_t), {2 * OZAKI_MTL_Z2M_MAX_MODULI}) ||
        !z_budget_add_buf(ws, max_buf, sizeof(uint32_t), {2})) {
        return false;
    }
    for (int sl = 0; sl < slot_count; ++sl) {
        if (!z_budget_add_buf(ws, max_buf, 1, {batch, panel_rows_pad, k_pad}) ||
            !z_budget_add_buf(ws, max_buf, 1, {batch, panel_rows, N})) {
            return false;
        }
    }
    if (!pb) {
        if (!z_budget_add_buf(ws, max_buf, sizeof(int32_t), {N}) ||
            !z_budget_add_buf(ws, max_buf, sizeof(ozaki_mtl_z2m_scale_stats_t), {N}) ||
            !z_budget_add_buf(ws, max_buf, 1, {batch, n_pad, k_pad})) {
            return false;
        }
    }
    uint32_t a_vec = layout.a_vec_stride;
    uint32_t a_elem = layout.a_elem_stride;
    if (!has_nocopy_a) {
        if (!z_budget_add_buf(ws, max_buf, sizeof(ozaki_complex64_t), {M, K})) return false;
        a_vec = layout.a_k_contig ? (uint32_t)K : 1u;
        a_elem = layout.a_k_contig ? 1u : (uint32_t)M;
    }
    uint32_t b_vec = layout.b_vec_stride;
    uint32_t b_elem = layout.b_elem_stride;
    if (!pb && !has_nocopy_b) {
        if (!z_budget_add_buf(ws, max_buf, sizeof(ozaki_complex64_t), {N, K})) return false;
        b_vec = layout.b_k_contig ? (uint32_t)K : 1u;
        b_elem = layout.b_k_contig ? 1u : (uint32_t)N;
    }
    if (!has_nocopy_c && !z_budget_add_buf(ws, max_buf, sizeof(ozaki_complex64_t), {M, N})) {
        return false;
    }
    if (ro.scale_mode == OZAKI_SCALE_FAST) {
        const bool use_col_a = (a_vec == 1u && a_elem > 1u && K >= 32);
        const bool use_col_b = (!pb && b_vec == 1u && b_elem > 1u && K >= 32);
        if (use_col_a || use_col_b) {
            uint32_t col_chunk_k = 0u, col_chunks = 0u, col_terms = 0u;
            z_choose_col_chunks((uint32_t)K, col_chunk_k, col_chunks, col_terms);
            (void)col_chunk_k;
            (void)col_terms;
            if (use_col_a &&
                !z_budget_add_buf(ws, max_buf, sizeof(ozaki_mtl_z2m_col_partial_t),
                                  {(int)col_chunks, M})) {
                return false;
            }
            if (use_col_b &&
                !z_budget_add_buf(ws, max_buf, sizeof(ozaki_mtl_z2m_col_partial_t),
                                  {(int)col_chunks, N})) {
                return false;
            }
        }
    } else {
        const size_t accu_ws = ozaki_compute_shifts_workspace_bytes(M, N, K, OZAKI_SCALE_ACCU);
        if (accu_ws == SIZE_MAX || accu_ws > UINT64_MAX - ws) return false;
        ws += (uint64_t)accu_ws;
    }
    out_bytes = ws;
    return true;
}

static bool z_choose_budgeted_2m_3d_block_config(
    const ozaki_metal_zgemm_runtime_t &rt,
    int M, int N, int K, int s,
    const ResolvedZgemmOptions &ro,
    bool has_nocopy_a, bool has_nocopy_b, bool has_nocopy_c,
    uint64_t ws_budget_bytes,
    Z2m3DBlockConfig &out_cfg) {
    static constexpr int kCands[] = {
        8192, 6144, 4096, 3072, 2048, 1536, 1024, 768, 512, 384, 256, 192, 128, 96, 64, 32
    };
    int prev_bm = 0, prev_bn = 0, prev_bk = 0;
    for (int cand : kCands) {
        const int bm = std::min(M, cand);
        const int bn = std::min(N, cand);
        const int bk = std::min(K, cand);
        if (bm == prev_bm && bn == prev_bn && bk == prev_bk) continue;
        prev_bm = bm; prev_bn = bn; prev_bk = bk;
        uint64_t est = 0;
        if (z_estimate_2m_3d_workspace_bytes(
                rt, M, N, K, s, bm, bn, bk, ro,
                has_nocopy_a, has_nocopy_b, has_nocopy_c, est) &&
            est <= ws_budget_bytes) {
            out_cfg = {bm, bn, bk, false};
            return true;
        }
    }
    return false;
}

static bool z_choose_2m_3d_block_config(
    const ozaki_metal_ctx_t *ctx,
    const ozaki_metal_zgemm_runtime_t &rt,
    int M, int N, int K, int s,
    const ozaki_metal_prepared_b_zgemm_t *pb,
    const ResolvedZgemmOptions &ro,
    Z2m3DBlockConfig &out_cfg) {
    if (!ctx || M <= 0 || N <= 0 || K <= 0 || s <= 0 || pb != nullptr) {
        return false;
    }
    if (ro.collect_timeline == OZAKI_METAL_TIMELINE_STAGES) {
        return false;
    }
    if (z_parse_2m_panel_rows_env().active) {
        return false;
    }

    const int env_block = z_parse_large_block_dim_env();
    if (env_block > 0) {
        if (M <= env_block && N <= env_block && K <= env_block) {
            return false;
        }
        out_cfg = {std::min(M, env_block), std::min(N, env_block), std::min(K, env_block), true};
        return true;
    }

    const auto profile = ozaki_metal_resource_profile(ctx);
    const int threshold = z_large_3d_blocking_dim_threshold(profile);
    if (M <= threshold && N <= threshold && K <= threshold) {
        return false;
    }

    const uint64_t rec_ws = rt.dev ? (uint64_t)rt.dev.recommendedMaxWorkingSetSize : 0ULL;
    const uint64_t max_buf = rt.dev ? (uint64_t)rt.dev.maxBufferLength : UINT64_MAX;

    int b_max = 4096;
    if (profile == OZAKI_RESOURCE_PROFILE_BACKGROUND) {
        b_max = 2048;
    } else if (profile == OZAKI_RESOURCE_PROFILE_BALANCED) {
        b_max = 4096;
    } else if (rt.supports_apple10 && rec_ws >= (16ULL << 30)) {
        b_max = 8192;
    }

    /* Keep 3 tile planes (batch = 2*s: A_mod + B_mod + C_rem) safely within device limits.
     * For ACCU scaling, full-matrix host scratch (M*K + N*K + 4*(M+N) + 8*M*N bytes) coexists
     * with the 3D tile buffers during scaling, so deduct it from the working-set tile budget. */
    const int batch = 2 * s;
    uint64_t ws_cap = rec_ws > 0ULL ? (rec_ws / 4ULL) : (4ULL << 30);
    if (ro.scale_mode == OZAKI_SCALE_ACCU) {
        const size_t accu_bytes = ozaki_compute_shifts_workspace_bytes(M, N, K, OZAKI_SCALE_ACCU);
        const uint64_t accu_est = (accu_bytes == SIZE_MAX) ? UINT64_MAX : (uint64_t)accu_bytes;
        ws_cap = (accu_est >= ws_cap) ? 0ULL : (ws_cap - accu_est);
    }
    const uint64_t plane_budget = std::min(
        ws_cap,
        max_buf > 0ULL ? (max_buf / 2ULL) : (4ULL << 30));
    while (b_max > 1024) {
        const uint64_t single_plane =
            (uint64_t)batch * (uint64_t)b_max * (uint64_t)b_max;
        const uint64_t planes_bytes = 3ULL * single_plane;
        if (planes_bytes <= plane_budget && single_plane <= max_buf / 2ULL) {
            break;
        }
        b_max -= 128;
    }
    if (b_max < 1024) b_max = 1024;

    const int tile_align = (b_max >= 2048) ? 1024 : 128;
    out_cfg = {
        z_balanced_tile_size(M, b_max, tile_align),
        z_balanced_tile_size(N, b_max, tile_align),
        z_balanced_tile_size(K, b_max, tile_align),
        false
    };
    return true;
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
static std::atomic<int> g_zgemm_test_fail_blocked_cb_countdown{0};

extern "C" void ozaki_metal_zgemm_set_fail_blocked_cb_after_for_test(int n) {
    g_zgemm_test_fail_blocked_cb_countdown.store(n, std::memory_order_release);
}

static bool z_test_should_fail_blocked_cb(void) {
    int cur = g_zgemm_test_fail_blocked_cb_countdown.load(std::memory_order_acquire);
    while (cur > 0) {
        if (g_zgemm_test_fail_blocked_cb_countdown.compare_exchange_weak(
                cur, cur - 1, std::memory_order_acq_rel)) {
            return cur == 1;
        }
    }
    return false;
}

static std::atomic<int> g_zgemm_test_fail_nocopy_wrap{0};

extern "C" void ozaki_metal_zgemm_set_fail_nocopy_wrap_for_test(int fail) {
    g_zgemm_test_fail_nocopy_wrap.store(fail ? 1 : 0, std::memory_order_release);
}

static bool z_test_should_fail_nocopy_wrap(void) {
    return g_zgemm_test_fail_nocopy_wrap.load(std::memory_order_acquire) != 0;
}

extern "C" uint64_t ozaki_metal_zgemm_workspace_bytes_for_test(ozaki_metal_ctx_t *ctx) {
    if (!ctx) return 0;
    void *raw = ozaki_metal_get_zgemm_state(ctx);
    if (!raw) return 0;
    auto *st = static_cast<ZgemmMetalState *>(raw);
    std::lock_guard<std::mutex> lock(st->mutex);
    return z_reserved_bytes(st);
}
#endif

struct ZBudgetedPrewrappedNoCopy {
    bool active = false;
    id<MTLBuffer> buf_a = nil;
    id<MTLBuffer> buf_b = nil;
    id<MTLBuffer> buf_c = nil;

    void reset() noexcept {
        @autoreleasepool {
            buf_a = nil;
            buf_b = nil;
            buf_c = nil;
        }
        active = false;
    }

    ~ZBudgetedPrewrappedNoCopy() { reset(); }
};

static inline id<MTLBuffer> z_wrap_nocopy_for_budget(
    id<MTLDevice> dev, const void *ptr, size_t bytes) {
#ifdef OZAKI_ENABLE_TEST_HOOKS
    if (z_test_should_fail_nocopy_wrap()) return nil;
#endif
    return ozaki_mtl_wrap_nocopy_buffer(dev, ptr, bytes);
}

/* Exact 3D modular outer-blocked ZGEMM 2M (BM x BN x BK) for large complex matrices.
 * Computes global mu[0..M) & nu[0..N) once across full K with strict pre-write finiteness
 * and imbalance checks (leaving C 100% untouched on non-finite or imbalance escalation),
 * bounds workspace to O(2*s * (BM*BK + BN*BK + BM*BN)), and preserves bit-for-bit CRT parity. */
static int z_run_2m_3d_blocked_locked(
    ozaki_metal_ctx_t *ctx,
    const ozaki_metal_zgemm_runtime_t &rt,
    ZgemmMetalState *st,
    const ZBlasLayout &layout,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A_host, size_t a_span_bytes,
    const ozaki_complex64_t *B_host, size_t b_span_bytes,
    ozaki_complex64_t beta, ozaki_complex64_t *C_host, size_t c_span_bytes,
    const ResolvedZgemmOptions &ro,
    const ozaki_z2m_moduli_table_t &ztbl,
    double log2_budget,
    const Z2m3DBlockConfig &cfg,
    uint64_t start_ns,
    ozaki_metal_zgemm_info_t *out_info,
    uint64_t ws_budget_bytes = UINT64_MAX,
    const ZBudgetedPrewrappedNoCopy *prewrapped = nullptr) {
    const int s = ztbl.s;
    const int batch = 2 * s;
    const int bm_pad_max = ozaki_mtl_round_up_i(cfg.bm, rt.tile_m);
    const int bn_pad_max = ozaki_mtl_round_up_i(cfg.bn, rt.tile_n);
    const int bk_pad_max = ozaki_mtl_round_up_i(cfg.bk, 32);
    const int k_block = z_resolve_safe_k_block(rt.max_safe_k_block);
    if (bm_pad_max <= 0 || bn_pad_max <= 0 || bk_pad_max <= 0 ||
        (int64_t)bm_pad_max * (int64_t)bk_pad_max > INT32_MAX ||
        (int64_t)bn_pad_max * (int64_t)bk_pad_max > INT32_MAX) {
        return -1;
    }

    const int tiles_m = 1 + (M - 1) / cfg.bm;
    const int tiles_n = 1 + (N - 1) / cfg.bn;
    const int tiles_k = 1 + (K - 1) / cfg.bk;
    const bool beta_zero = (beta.re == 0.0 && beta.im == 0.0);
    const int eff_imbalance = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) ? ro.imbalance_delta_bits : 0;

    ozaki_mtl_z2m_moduli_buf_t mbuf = {};
    z_fill_moduli_buf(ztbl, mbuf);

    ozaki_mtl_z2m_crt_params_t crt_params_base = {};
    z_fill_crt_params(ztbl, cfg.bm, cfg.bn, crt_params_base);

    ozaki_mtl_z2m_epilogue_t ep_base = {};
    if (!z_fill_epilogue(alpha, beta, layout.c_row_stride, layout.c_col_stride, ep_base)) {
        return kZgemmNonFinite;
    }

    std::lock_guard<std::mutex> lock(st->mutex);
    if (st->async_in_flight) return -1;
    ZgemmIdleBufferGuard idle_buffers{st, ozaki_metal_resource_profile(ctx), ws_budget_bytes < UINT64_MAX};
#ifdef OZAKI_ENABLE_TEST_HOOKS
    idle_buffers.ctx = ctx;
#endif
    if (ws_budget_bytes < UINT64_MAX) {
        trim_zgemm_idle_buffers_locked(st, 0);
    }

    uint64_t workspace = 0;
    int packed_a = 0;
    int packed_b = 0;
    int packed_c = 0;
    uint32_t fast_host_vectors = 0;
    bool scaled_gpu = false;
    const bool profile_enabled = out_info && ro.collect_timeline != OZAKI_METAL_TIMELINE_OFF;
    Z2mTimeline timeline(profile_enabled ? &out_info->profile : nullptr,
                         start_ns, M, ozaki_mtl_round_up_i(M, rt.tile_m),
                         N, ozaki_mtl_round_up_i(N, rt.tile_n));

    @autoreleasepool {
        /* Declare temporary NoCopy wrappers BEFORE drain_guard so any early unwind
         * waits for all committed CBs before releasing caller-backed memory. */
        id<MTLBuffer> nocopy_A = (prewrapped && prewrapped->active)
            ? prewrapped->buf_a : ozaki_mtl_wrap_nocopy_buffer(rt.dev, A_host, a_span_bytes);
        id<MTLBuffer> nocopy_B = (prewrapped && prewrapped->active)
            ? prewrapped->buf_b : ozaki_mtl_wrap_nocopy_buffer(rt.dev, B_host, b_span_bytes);
        id<MTLBuffer> nocopy_C = (prewrapped && prewrapped->active)
            ? prewrapped->buf_c : ozaki_mtl_wrap_nocopy_buffer(rt.dev, C_host, c_span_bytes);

        const bool has_full_a = (nocopy_A != nil);
        const bool has_full_b = (nocopy_B != nil);
        const bool has_full_c = (nocopy_C != nil);
        const bool need_tile_a_z = !has_full_a;
        const bool need_tile_b_z = !has_full_b;
        const bool need_tile_c_z = !has_full_c;

        if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_mu, sizeof(int32_t), {M}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_nu, sizeof(int32_t), {N}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_moduli_2s, sizeof(uint32_t), {2 * OZAKI_MTL_Z2M_MAX_MODULI}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_A_mod[0], 1, {batch, bm_pad_max, bk_pad_max}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_B_mod, 1, {batch, bn_pad_max, bk_pad_max}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_C_rem[0], 1, {batch, cfg.bm, cfg.bn}, workspace)) {
            return -2;
        }
        if (need_tile_a_z) {
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_A_z, sizeof(ozaki_complex64_t), {cfg.bm, cfg.bk}, workspace)) {
                return -2;
            }
            packed_a = 1;
        }
        if (need_tile_b_z) {
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_B_z, sizeof(ozaki_complex64_t), {cfg.bn, cfg.bk}, workspace)) {
                return -2;
            }
            packed_b = 1;
        }
        if (need_tile_c_z) {
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_C_z, sizeof(ozaki_complex64_t), {cfg.bm, cfg.bn}, workspace)) {
                return -2;
            }
            packed_c = 1;
        }
        z_fill_duplicated_moduli(st->buf_moduli_2s, ztbl);

        auto with_concurrent_encoder = [](id<MTLCommandBuffer> cb, auto encode) {
            if (!cb) return false;
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) return false;
            const bool ok = encode(enc);
            [enc endEncoding];
            return ok;
        };

        /* Step 1: Global mu[0..M), nu[0..N) & strict pre-write finiteness / imbalance checks. */
        bool allow_gpu_scale = (ro.scale_mode == OZAKI_SCALE_FAST && has_full_a && has_full_b);
        if (allow_gpu_scale && ws_budget_bytes < UINT64_MAX) {
            uint64_t sc_est = 0;
            if (!z_estimate_2m_gpu_scale_bytes(
                    (size_t)rt.dev.maxBufferLength, M, N, K,
                    layout.a_vec_stride, layout.a_elem_stride,
                    layout.b_vec_stride, layout.b_elem_stride, false, sc_est) ||
                workspace > ws_budget_bytes || sc_est > ws_budget_bytes - workspace) {
                allow_gpu_scale = false;
            }
        }
        if (allow_gpu_scale) {
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_scan_a, sizeof(ozaki_mtl_z2m_scale_stats_t), {M}, workspace) ||
                !ozaki_mtl_alloc_shared(rt.dev, st->buf_scan_b, sizeof(ozaki_mtl_z2m_scale_stats_t), {N}, workspace) ||
                !ozaki_mtl_alloc_shared(rt.dev, st->buf_status, sizeof(uint32_t), {2}, workspace)) {
                return -2;
            }
            const uint32_t tg_threads =
                (st->pso_scale_only_256 && st->pso_scale_only_256.maxTotalThreadsPerThreadgroup >= 256)
                    ? 256u : 128u;
            const bool use_col_a = (layout.a_vec_stride == 1u && layout.a_elem_stride > 1u && K >= 32);
            const bool use_col_b = (layout.b_vec_stride == 1u && layout.b_elem_stride > 1u && K >= 32);

            uint32_t col_chunk_k = 0u, col_chunks = 0u, col_terms = 0u;
            if (use_col_a || use_col_b) {
                z_choose_col_chunks((uint32_t)K, col_chunk_k, col_chunks, col_terms);
                if (use_col_a &&
                    !ozaki_mtl_alloc_shared(rt.dev, st->buf_col_partials_a,
                                            sizeof(ozaki_mtl_z2m_col_partial_t),
                                            {(int)col_chunks, M}, workspace)) {
                    return -2;
                }
                if (use_col_b &&
                    !ozaki_mtl_alloc_shared(rt.dev, st->buf_col_partials_b,
                                            sizeof(ozaki_mtl_z2m_col_partial_t),
                                            {(int)col_chunks, N}, workspace)) {
                    return -2;
                }
            }

            const uint32_t fused_terms = 2u * (((uint32_t)K + tg_threads - 1u) / tg_threads);
            const uint32_t a_terms = use_col_a ? col_terms : fused_terms;
            const uint32_t b_terms = use_col_b ? col_terms : fused_terms;

            ozaki_mtl_z2m_fused_se_params_t fa = {};
            ozaki_mtl_z2m_col_chunk_params_t cca = {};
            ozaki_mtl_z2m_col_reduce_params_t cra = {};
            if (use_col_a) {
                cca = {(uint32_t)M, (uint32_t)K, layout.a_vec_stride, layout.a_elem_stride,
                       col_chunk_k, col_chunks, 0u, 0u};
                z_fill_col_reduce_params((uint32_t)M, (uint32_t)K, col_chunks, col_terms,
                                         eff_imbalance, log2_budget, cra);
            } else {
                z_fill_fused_se_params(M, K, M, K, s, layout.conj_a,
                                       layout.a_vec_stride, layout.a_elem_stride,
                                       eff_imbalance, tg_threads, log2_budget, fa);
            }

            ozaki_mtl_z2m_fused_se_params_t fb = {};
            ozaki_mtl_z2m_col_chunk_params_t ccb = {};
            ozaki_mtl_z2m_col_reduce_params_t crb = {};
            if (use_col_b) {
                ccb = {(uint32_t)N, (uint32_t)K, layout.b_vec_stride, layout.b_elem_stride,
                       col_chunk_k, col_chunks, 0u, 0u};
                z_fill_col_reduce_params((uint32_t)N, (uint32_t)K, col_chunks, col_terms,
                                         eff_imbalance, log2_budget, crb);
            } else {
                z_fill_fused_se_params(N, K, N, K, s, layout.conj_b,
                                       layout.b_vec_stride, layout.b_elem_stride,
                                       eff_imbalance, tg_threads, log2_budget, fb);
            }

            auto *status_ptr = static_cast<uint32_t *>(st->buf_status.contents);
            status_ptr[0] = 0u;
            status_ptr[1] = 0u;

            id<MTLCommandBuffer> cb_scale = [rt.queue commandBuffer];
            bool ok_scale = (cb_scale != nil);
            if (ok_scale) {
                ok_scale = with_concurrent_encoder(cb_scale, [&](id<MTLComputeCommandEncoder> enc) {
                    bool r = use_col_a
                        ? z_encode_col_chunked_enc(st, enc, nocopy_A, st->buf_col_partials_a, cca)
                        : z_encode_scale_only_enc(st, enc, nocopy_A, st->buf_mu, st->buf_scan_a,
                                                  st->buf_status, fa, tg_threads);
                    if (r) {
                        r = use_col_b
                            ? z_encode_col_chunked_enc(st, enc, nocopy_B, st->buf_col_partials_b, ccb)
                            : z_encode_scale_only_enc(st, enc, nocopy_B, st->buf_nu, st->buf_scan_b,
                                                      st->buf_status, fb, tg_threads);
                    }
                    if (r && !beta_zero && has_full_c) {
                        r = z_encode_finite_check_enc(st, enc, nocopy_C, st->buf_status,
                                                      (uint32_t)M, (uint32_t)N,
                                                      layout.c_row_stride, layout.c_col_stride);
                    }
                    return r;
                });
            }
            if (ok_scale && (use_col_a || use_col_b)) {
                ok_scale = with_concurrent_encoder(cb_scale, [&](id<MTLComputeCommandEncoder> enc) {
                    bool r = true;
                    if (use_col_a) {
                        r = z_encode_col_reduce_enc(st, enc, st->buf_col_partials_a,
                                                    st->buf_mu, st->buf_scan_a, st->buf_status, cra);
                    }
                    if (r && use_col_b) {
                        r = z_encode_col_reduce_enc(st, enc, st->buf_col_partials_b,
                                                    st->buf_nu, st->buf_scan_b, st->buf_status, crb);
                    }
                    return r;
                });
            }
            if (!ok_scale) return -3;
            if (!timeline.submit(cb_scale, OZAKI_METAL_STAGE_SCALE, -1, -1, 0, M,
                                 ozaki_mtl_round_up_i(M, rt.tile_m))) {
                return -3;
            }

            const uint32_t flag = status_ptr[0];
            if ((flag & OZ_ZFLAG_NONFINITE) != 0u) return kZgemmNonFinite;
            if (!beta_zero && !has_full_c &&
                !z_all_finite_strided(M, N, C_host, layout.c_row_stride, layout.c_col_stride)) {
                return kZgemmNonFinite;
            }
            if ((flag & OZ_ZFLAG_IMBALANCED) != 0u) return kZgemmImbalanced;
            if ((flag & OZ_ZFLAG_AMBIGUOUS) != 0u) {
                fast_host_vectors += z_finish_fast_shifts_host_terms(
                    (uint32_t)M, (uint32_t)K, layout.a_vec_stride, layout.a_elem_stride, a_terms,
                    static_cast<const ozaki_mtl_z2m_scale_stats_t *>(st->buf_scan_a.contents),
                    A_host, log2_budget,
                    static_cast<int32_t *>(st->buf_mu.contents));
                fast_host_vectors += z_finish_fast_shifts_host_terms(
                    (uint32_t)N, (uint32_t)K, layout.b_vec_stride, layout.b_elem_stride, b_terms,
                    static_cast<const ozaki_mtl_z2m_scale_stats_t *>(st->buf_scan_b.contents),
                    B_host, log2_budget,
                    static_cast<int32_t *>(st->buf_nu.contents));
            }
            scaled_gpu = true;
        } else {
            /* Unaligned non-NoCopy inputs (FAST) or ACCU scaling: scan directly on host memory
             * without allocating full-matrix Metal staging copies. */
            const int da = z_scan_vectors_finite_and_imbalance(
                M, K, A_host, layout.a_vec_stride, layout.a_elem_stride);
            if (da == -2) return kZgemmNonFinite;
            const int db = z_scan_vectors_finite_and_imbalance(
                N, K, B_host, layout.b_vec_stride, layout.b_elem_stride);
            if (db == -2) return kZgemmNonFinite;
            if (!beta_zero &&
                !z_all_finite_strided(M, N, C_host, layout.c_row_stride, layout.c_col_stride)) {
                return kZgemmNonFinite;
            }
            if (eff_imbalance > 0 && (da > eff_imbalance || db > eff_imbalance)) {
                return kZgemmImbalanced;
            }

            auto *mu_ptr = static_cast<int32_t *>(st->buf_mu.contents);
            auto *nu_ptr = static_cast<int32_t *>(st->buf_nu.contents);
            if (ro.scale_mode == OZAKI_SCALE_FAST) {
                if ((uint64_t)M * (uint64_t)K >= 65536ULL && M >= 32) {
                    ozaki_cpu_dispatch_apply((size_t)M, ^(size_t i) {
                        mu_ptr[i] = z_fast_shift_vector_host(
                            K, A_host + i * (size_t)layout.a_vec_stride,
                            layout.a_elem_stride, log2_budget);
                    });
                } else {
                    for (int i = 0; i < M; ++i) {
                        mu_ptr[i] = z_fast_shift_vector_host(
                            K, A_host + (size_t)i * (size_t)layout.a_vec_stride,
                            layout.a_elem_stride, log2_budget);
                    }
                }
                if ((uint64_t)N * (uint64_t)K >= 65536ULL && N >= 32) {
                    ozaki_cpu_dispatch_apply((size_t)N, ^(size_t j) {
                        nu_ptr[j] = z_fast_shift_vector_host(
                            K, B_host + j * (size_t)layout.b_vec_stride,
                            layout.b_elem_stride, log2_budget);
                    });
                } else {
                    for (int j = 0; j < N; ++j) {
                        nu_ptr[j] = z_fast_shift_vector_host(
                            K, B_host + (size_t)j * (size_t)layout.b_vec_stride,
                            layout.b_elem_stride, log2_budget);
                    }
                }
            } else {
                const size_t scale_bytes =
                    ozaki_compute_shifts_workspace_bytes(M, N, K, OZAKI_SCALE_ACCU);
                if (scale_bytes == SIZE_MAX || scale_bytes > UINT64_MAX - workspace) return -2;
                workspace += scale_bytes;
                const int accu_rc = z_compute_shifts_accu_host(
                    M, N, K,
                    A_host, layout.a_vec_stride, layout.a_elem_stride,
                    B_host, layout.b_vec_stride, layout.b_elem_stride,
                    log2_budget, mu_ptr, nu_ptr);
                if (accu_rc != 0) return accu_rc;
            }
        }

        /* Step 2: 3D modular outer-blocked execution with 2-deep CB pipelining & RAII drain. */
        struct Z2mBlockedPending {
            id<MTLCommandBuffer> cb = nil;
            uint64_t submit_ns = 0;
            int tile_idx = 0;
            int row_begin = 0;
            int rows = 0;
            int rows_pad = 0;
        };
        struct Z2mBlockedDrainGuard {
            Z2mBlockedPending slots[2];
            int head = 0;
            int count = 0;

            bool empty() const noexcept { return count == 0; }
            bool full() const noexcept { return count >= 2; }

            void push(Z2mBlockedPending pending) noexcept {
                const int idx = (head + count) & 1;
                slots[idx] = pending;
                ++count;
            }

            Z2mBlockedPending pop() noexcept {
                Z2mBlockedPending front = slots[head];
                slots[head] = {};
                head = (head + 1) & 1;
                --count;
                return front;
            }

            ~Z2mBlockedDrainGuard() {
                while (count > 0) {
                    id<MTLCommandBuffer> cb = slots[head].cb;
                    slots[head] = {};
                    head = (head + 1) & 1;
                    --count;
                    if (cb) [cb waitUntilCompleted];
                }
            }
        } drain_guard;

        auto drain_one = [&]() -> bool {
            if (drain_guard.empty()) return true;
            Z2mBlockedPending front = drain_guard.pop();
            return timeline.retire(front.cb, OZAKI_METAL_STAGE_GPU_PANEL, front.submit_ns,
                                   front.tile_idx, 0, front.row_begin, front.rows, front.rows_pad);
        };
        auto drain_all = [&]() -> bool {
            while (!drain_guard.empty()) {
                if (!drain_one()) return false;
            }
            return true;
        };

        int cached_a_i0 = -1, cached_a_k0 = -1;
        int cached_b_j0 = -1, cached_b_k0 = -1;
        const bool outer_j_first = (tiles_k == 1) && (tiles_m >= tiles_n);
        const int outer_cnt = outer_j_first ? tiles_n : tiles_m;
        const int inner_cnt = outer_j_first ? tiles_m : tiles_n;
        int out_tile_idx = 0;
#ifdef OZAKI_ENABLE_TEST_HOOKS
        if (ws_budget_bytes < UINT64_MAX) {
            ozaki_metal_record_live_z_workspace_for_test(ctx, z_reserved_bytes(st));
        }
#endif

        for (int oi = 0; oi < outer_cnt; ++oi) {
            for (int ii = 0; ii < inner_cnt; ++ii) {
                const int ti = outer_j_first ? ii : oi;
                const int tj = outer_j_first ? oi : ii;
                const int i0 = ti * cfg.bm;
                const int j0 = tj * cfg.bn;
                const int bm = std::min(cfg.bm, M - i0);
                const int bn = std::min(cfg.bn, N - j0);
                const int bm_pad = ozaki_mtl_round_up_i(bm, rt.tile_m);
                const int bn_pad = ozaki_mtl_round_up_i(bn, rt.tile_n);
                const int cur_tile_idx = out_tile_idx++;

                /* Snake K traversal when tiles_k > 1 reuses boundary A[i0, k_last] across j tiles. */
                const bool reverse_k = (!outer_j_first) && (tiles_k > 1) && ((tj & 1) != 0);

                for (int k_step = 0; k_step < tiles_k; ++k_step) {
                    const int tk = reverse_k ? (tiles_k - 1 - k_step) : k_step;
                    const int k0 = tk * cfg.bk;
                    const int bk = std::min(cfg.bk, K - k0);
                    const int bk_pad = ozaki_mtl_round_up_i(bk, 32);
                    const bool is_first_k = (k_step == 0);
                    const bool is_last_k = (k_step + 1 == tiles_k);

                    const bool need_a = (cached_a_i0 != i0 || cached_a_k0 != k0);
                    const bool need_b = (cached_b_j0 != j0 || cached_b_k0 != k0);
                    const bool host_writes_inputs =
                        (need_a && need_tile_a_z) ||
                        (need_b && need_tile_b_z) ||
                        (is_last_k && need_tile_c_z && !beta_zero);
                    if (host_writes_inputs && !drain_all()) {
                        return -3;
                    }

                    uint32_t a_vec = layout.a_vec_stride;
                    uint32_t a_elem = layout.a_elem_stride;
                    id<MTLBuffer> a_src_buf = nocopy_A;
                    size_t a_src_off = ((size_t)i0 * (size_t)layout.a_vec_stride +
                                        (size_t)k0 * (size_t)layout.a_elem_stride) *
                                       sizeof(ozaki_complex64_t);
                    if (need_a && need_tile_a_z) {
                        z_pack_subtile_to_tight(
                            A_host, i0, k0, bm, bk,
                            layout.a_vec_stride, layout.a_elem_stride, layout.a_k_contig,
                            static_cast<ozaki_complex64_t *>(st->buf_A_z.contents));
                        a_src_buf = st->buf_A_z;
                        a_src_off = 0;
                        a_vec = layout.a_k_contig ? (uint32_t)bk : 1u;
                        a_elem = layout.a_k_contig ? 1u : (uint32_t)bm;
                    }

                    uint32_t b_vec = layout.b_vec_stride;
                    uint32_t b_elem = layout.b_elem_stride;
                    id<MTLBuffer> b_src_buf = nocopy_B;
                    size_t b_src_off = ((size_t)j0 * (size_t)layout.b_vec_stride +
                                        (size_t)k0 * (size_t)layout.b_elem_stride) *
                                       sizeof(ozaki_complex64_t);
                    if (need_b && need_tile_b_z) {
                        z_pack_subtile_to_tight(
                            B_host, j0, k0, bn, bk,
                            layout.b_vec_stride, layout.b_elem_stride, layout.b_k_contig,
                            static_cast<ozaki_complex64_t *>(st->buf_B_z.contents));
                        b_src_buf = st->buf_B_z;
                        b_src_off = 0;
                        b_vec = layout.b_k_contig ? (uint32_t)bk : 1u;
                        b_elem = layout.b_k_contig ? 1u : (uint32_t)bn;
                    }

                    if (is_last_k && need_tile_c_z && !beta_zero) {
                        z_pack_subtile_to_tight(
                            C_host, i0, j0, bm, bn,
                            layout.c_row_stride, layout.c_col_stride, layout.c_row_major,
                            static_cast<ozaki_complex64_t *>(st->buf_C_z.contents));
                    }

                    while (drain_guard.full()) {
                        if (!drain_one()) return -3;
                    }

#ifdef OZAKI_ENABLE_TEST_HOOKS
                    id<MTLCommandBuffer> cb = z_test_should_fail_blocked_cb()
                        ? nil : [rt.queue commandBuffer];
#else
                    id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
#endif
                    if (!cb) return -3;

                    bool enc_ok = true;
                    if (need_a || need_b) {
                        enc_ok = with_concurrent_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                            bool r = true;
                            if (need_a) {
                                const ozaki_mtl_z2m_encode_params_t ea = {
                                    bm, bk, bm_pad, bk_pad, s, layout.conj_a ? 1u : 0u,
                                    a_vec, a_elem, 0, 0u, (uint32_t)bm, 0u};
                                r = z_encode_operand_enc(
                                    st, enc, a_src_buf, st->buf_mu, st->buf_A_mod[0],
                                    mbuf, ea, nil, a_src_off, (size_t)i0 * sizeof(int32_t));
                            }
                            if (r && need_b) {
                                const ozaki_mtl_z2m_encode_params_t eb = {
                                    bn, bk, bn_pad, bk_pad, s, layout.conj_b ? 1u : 0u,
                                    b_vec, b_elem, 0, 0u, (uint32_t)bn, 0u};
                                r = z_encode_operand_enc(
                                    st, enc, b_src_buf, st->buf_nu, st->buf_B_mod,
                                    mbuf, eb, nil, b_src_off, (size_t)j0 * sizeof(int32_t));
                            }
                            return r;
                        });
                    }

                    ozaki_mtl_gemm_params_t gp = {};
                    gp.M = bm;
                    gp.N = bn;
                    gp.M_pad = bm_pad;
                    gp.N_pad = bn_pad;
                    gp.K_pad = bk_pad;
                    gp.swizzle_log2 = z_resolve_effective_swizzle(
                        rt.supports_apple10, ro.tile_swizzle_log2, ro.has_explicit_swizzle,
                        bm, bn, rt.tile_m, rt.tile_n);

                    bool step_ok = enc_ok && z_encode_gemm_k_blocks(
                        rt, cb, batch, k_block,
                        st->buf_A_mod[0], st->buf_B_mod, st->buf_C_rem[0],
                        st->buf_moduli_2s, gp, nil, !is_first_k);

                    if (step_ok && is_last_k) {
                        ozaki_mtl_z2m_crt_params_t cp_tile = crt_params_base;
                        cp_tile.M = bm;
                        cp_tile.N = bn;
                        id<MTLBuffer> c_dst_buf = has_full_c ? nocopy_C : st->buf_C_z;
                        const uint32_t c_pr = has_full_c
                            ? layout.c_row_stride : (layout.c_row_major ? (uint32_t)bn : 1u);
                        const uint32_t c_pc = has_full_c
                            ? layout.c_col_stride : (layout.c_row_major ? 1u : (uint32_t)bm);
                        const size_t c_off = has_full_c
                            ? (((size_t)i0 * (size_t)layout.c_row_stride +
                                (size_t)j0 * (size_t)layout.c_col_stride) *
                               sizeof(ozaki_complex64_t))
                            : 0;
                        const size_t mu_off = (size_t)i0 * sizeof(int32_t);
                        const size_t nu_off = (size_t)j0 * sizeof(int32_t);
                        ozaki_mtl_z2m_epilogue_t ep_tile = ep_base;
                        ep_tile.c_row_stride = c_pr;
                        ep_tile.c_col_stride = c_pc;
                        step_ok = z_encode_crt_cb(
                            st, cb, st->buf_C_rem[0], st->buf_mu, st->buf_nu,
                            c_dst_buf, cp_tile, ep_tile, nil, mu_off, c_off,
                            nil, nullptr, nu_off);
                    }
                    if (!step_ok) return -3;

                    if (need_a) {
                        cached_a_i0 = i0;
                        cached_a_k0 = k0;
                    }
                    if (need_b) {
                        cached_b_j0 = j0;
                        cached_b_k0 = k0;
                    }

                    const uint64_t submit_ns = profile_enabled ? ozaki_mtl_now_ns() : 0;
                    drain_guard.push({cb, submit_ns, cur_tile_idx, i0, bm, bm_pad});
                    [cb commit];

                    if (is_last_k && need_tile_c_z) {
                        if (!drain_all()) return -3;
                        z_unpack_tight_to_subtile(
                            static_cast<const ozaki_complex64_t *>(st->buf_C_z.contents),
                            C_host, i0, j0, bm, bn,
                            layout.c_row_stride, layout.c_col_stride, layout.c_row_major);
                    }
                }
            }
        }

        if (!drain_all()) return -3;
        nocopy_A = nil;
        nocopy_B = nil;
        nocopy_C = nil;
    }

    uint64_t reported_ws = workspace;
    if (ws_budget_bytes < UINT64_MAX) {
        reported_ws = std::max(workspace, z_reserved_bytes(st));
#ifdef OZAKI_ENABLE_TEST_HOOKS
        ozaki_metal_record_live_z_workspace_for_test(ctx, z_reserved_bytes(st));
#endif
        @autoreleasepool {
            trim_zgemm_idle_buffers_locked(st, 0);
        }
#ifdef OZAKI_ENABLE_TEST_HOOKS
        ozaki_metal_record_live_z_workspace_for_test(ctx, z_reserved_bytes(st));
#endif
    }

    if (out_info) {
        const int bk_tail = K - (tiles_k - 1) * cfg.bk;
        const int bk_pad_tail = ozaki_mtl_round_up_i(bk_tail, 32);
        out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start_ns) * 1e-6;
        timeline.finish();
        out_info->profile.effective_k_block = k_block;
        out_info->profile.k_block_count =
            (tiles_k - 1) * (1 + (bk_pad_max - 1) / k_block) +
            (1 + (bk_pad_tail - 1) / k_block);
        out_info->profile.actual_scale_backend = scaled_gpu ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
        out_info->profile.actual_encode_backend = OZAKI_METAL_GPU;
        out_info->profile.actual_crt_backend = OZAKI_METAL_GPU;
        out_info->profile.actual_crt_mode = OZAKI_CRT_LIMB16;
        out_info->profile.panel_rows = cfg.bm;
        out_info->profile.panel_count = tiles_m * tiles_n;
        out_info->profile.slot_count = 1;
        out_info->profile.tile_m = rt.tile_m;
        out_info->profile.tile_n = rt.tile_n;
        out_info->profile.tile_simdgroups = rt.tile_sg;
        out_info->profile.workspace_bytes = reported_ws;
        out_info->profile.workspace_reserved_bytes = z_reserved_bytes(st);
        out_info->profile.fast_host_vectors = fast_host_vectors;
        out_info->actual_backend = OZAKI_BACKEND_METAL;
        out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        out_info->actual_s = s;
        out_info->actual_zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        out_info->fell_back_nonfinite = 0;
        out_info->fell_back_imbalance = 0;
        out_info->packed_a = packed_a;
        out_info->packed_b = packed_b;
        out_info->packed_c = packed_c;
        out_info->pad0 = 0;
    }
    return 0;
}

static int run_zgemm_2m_gpu(
    ozaki_metal_ctx_t *ctx,
    const ozaki_metal_zgemm_runtime_t &rt,
    ZgemmMetalState *st,
    const ZBlasLayout &layout,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A_host, int lda, size_t a_span_bytes,
    const ozaki_complex64_t *B_host, int ldb, size_t b_span_bytes,
    const ozaki_metal_prepared_b_zgemm_t *pb,
    ozaki_complex64_t beta, ozaki_complex64_t *C_host, int ldc, size_t c_span_bytes,
    const ResolvedZgemmOptions &ro,
    uint64_t start_ns,
    ozaki_metal_zgemm_info_t *out_info,
    uint64_t ws_budget_bytes = UINT64_MAX) {
    if (!std::isfinite(alpha.re) || !std::isfinite(alpha.im) ||
        !std::isfinite(beta.re) || !std::isfinite(beta.im)) {
        return kZgemmNonFinite;
    }

    const int s = pb ? pb->s_2m : ro.s_2m;
    if (s < 1 || s > OZAKI_Z2M_MAX_MODULI) return -1;

    ozaki_z2m_moduli_table_t ztbl_local = {};
    const ozaki_z2m_moduli_table_t *ztbl_ptr = nullptr;
    if (pb) {
        ztbl_ptr = &pb->ztbl;
    } else {
        if (ozaki_z2m_moduli_init(s, &ztbl_local) != 0) return -1;
        ztbl_ptr = &ztbl_local;
    }
    const ozaki_z2m_moduli_table_t &ztbl = *ztbl_ptr;

    const double log2_budget = ozaki_scaling_log2_budget(&ztbl.crt_table);
    if (!std::isfinite(log2_budget)) return -1;

    ZBudgetedPrewrappedNoCopy prewrapped = {};
    if (ws_budget_bytes < UINT64_MAX && pb == nullptr) {
        @autoreleasepool {
            prewrapped.active = true;
            prewrapped.buf_a = z_wrap_nocopy_for_budget(rt.dev, A_host, a_span_bytes);
            prewrapped.buf_b = z_wrap_nocopy_for_budget(rt.dev, B_host, b_span_bytes);
            prewrapped.buf_c = z_wrap_nocopy_for_budget(rt.dev, C_host, c_span_bytes);
        }
        const bool nc_a = (prewrapped.buf_a != nil);
        const bool nc_b = (prewrapped.buf_b != nil);
        const bool nc_c = (prewrapped.buf_c != nil);
        Z2m3DBlockConfig std_3d = {};
        const bool std_wants_3d = z_choose_2m_3d_block_config(ctx, rt, M, N, K, s, pb, ro, std_3d);
        uint64_t full_ws = 0;
        const bool full_fits = !std_wants_3d &&
            z_estimate_2m_full_workspace_bytes(rt, layout, M, N, K, s, pb, ro, nc_a, nc_b, nc_c, full_ws) &&
            full_ws <= ws_budget_bytes;
        if (!full_fits) {
            Z2m3DBlockConfig bud_cfg = {};
            if (!z_choose_budgeted_2m_3d_block_config(
                    rt, M, N, K, s, ro, nc_a, nc_b, nc_c, ws_budget_bytes, bud_cfg)) {
                return -2;
            }
            return z_run_2m_3d_blocked_locked(
                ctx, rt, st, layout, M, N, K,
                alpha, A_host, a_span_bytes,
                B_host, b_span_bytes,
                beta, C_host, c_span_bytes,
                ro, ztbl, log2_budget, bud_cfg, start_ns, out_info,
                ws_budget_bytes, &prewrapped);
        }
    } else {
        Z2m3DBlockConfig block_cfg = {};
        if (z_choose_2m_3d_block_config(ctx, rt, M, N, K, s, pb, ro, block_cfg)) {
            return z_run_2m_3d_blocked_locked(
                ctx, rt, st, layout, M, N, K,
                alpha, A_host, a_span_bytes,
                B_host, b_span_bytes,
                beta, C_host, c_span_bytes,
                ro, ztbl, log2_budget, block_cfg, start_ns, out_info);
        }
    }

    const int batch = 2 * s;
    const int n_pad = ozaki_mtl_round_up_i(N, rt.tile_n);
    const int k_pad = ozaki_mtl_round_up_i(K, 32);
    const int panel_rows = z_resolve_2m_panel_rows(rt.dev, M, N, K, batch, rt.tile_m, rt.tile_n);
    const int panel_rows_pad = ozaki_mtl_round_up_i(panel_rows, rt.tile_m);
    const int panel_count = 1 + (M - 1) / panel_rows;
    const int slot_count = (panel_count > 1) ? 2 : 1;
    const int m_pad = (panel_count == 1) ? panel_rows_pad : ozaki_mtl_round_up_i(M, rt.tile_m);
    const int k_block = z_resolve_safe_k_block(rt.max_safe_k_block);
    if (panel_rows_pad <= 0 || n_pad <= 0 || k_pad <= 0 ||
        (int64_t)panel_rows_pad * (int64_t)k_pad > INT32_MAX ||
        (int64_t)n_pad * (int64_t)k_pad > INT32_MAX) {
        return -1;
    }
    if (pb && (n_pad != pb->n_pad || k_pad != pb->k_pad)) {
        return -1;
    }

    const int beta_zero = (beta.re == 0.0 && beta.im == 0.0);
    const int eff_imbalance = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) ? ro.imbalance_delta_bits : 0;

    ozaki_mtl_z2m_moduli_buf_t mbuf = {};
    z_fill_moduli_buf(ztbl, mbuf);

    ozaki_mtl_z2m_crt_params_t crt_params = {};
    z_fill_crt_params(ztbl, panel_rows, N, crt_params);

    std::lock_guard<std::mutex> lock(st->mutex);
    if (st->async_in_flight) return -1;
    ZgemmIdleBufferGuard idle_buffers{st, ozaki_metal_resource_profile(ctx), ws_budget_bytes < UINT64_MAX};
#ifdef OZAKI_ENABLE_TEST_HOOKS
    idle_buffers.ctx = ctx;
#endif
    if (ws_budget_bytes < UINT64_MAX) {
        trim_zgemm_idle_buffers_locked(st, 0);
    }

    uint64_t workspace = 0;
    int packed_a = 0;
    int packed_b = 0;
    int packed_c = 0;
    uint32_t fast_host_vectors = 0;
    const bool profile_enabled = out_info && ro.collect_timeline != OZAKI_METAL_TIMELINE_OFF;
    const bool split_stages = profile_enabled && ro.collect_timeline == OZAKI_METAL_TIMELINE_STAGES;
    Z2mTimeline timeline(profile_enabled ? &out_info->profile : nullptr, start_ns, M, m_pad, N, n_pad);

    @autoreleasepool {
        id<MTLBuffer> nocopy_A = nil;
        id<MTLBuffer> nocopy_B = nil;
        id<MTLBuffer> nocopy_C = nil;

        if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_mu, sizeof(int32_t), {M}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_scan_a, sizeof(ozaki_mtl_z2m_scale_stats_t), {M}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_moduli_2s, sizeof(uint32_t), {2 * OZAKI_MTL_Z2M_MAX_MODULI}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_status, sizeof(uint32_t), {2}, workspace)) {
            return -2;
        }
        for (int sl = 0; sl < slot_count; ++sl) {
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_A_mod[sl], 1, {batch, panel_rows_pad, k_pad}, workspace) ||
                !ozaki_mtl_alloc_shared(rt.dev, st->buf_C_rem[sl], 1, {batch, panel_rows, N}, workspace)) {
                return -2;
            }
        }
        if (!pb) {
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_nu, sizeof(int32_t), {N}, workspace) ||
                !ozaki_mtl_alloc_shared(rt.dev, st->buf_scan_b, sizeof(ozaki_mtl_z2m_scale_stats_t), {N}, workspace) ||
                !ozaki_mtl_alloc_shared(rt.dev, st->buf_B_mod, 1, {batch, n_pad, k_pad}, workspace)) {
                return -2;
            }
        }
        z_fill_duplicated_moduli(st->buf_moduli_2s, ztbl);

        /* Wrap or stage A */
        id<MTLBuffer> buf_A = nil;
        uint32_t a_gpu_vec = layout.a_vec_stride;
        uint32_t a_gpu_elem = layout.a_elem_stride;
        const ozaki_complex64_t *a_host_for_res = A_host;
        nocopy_A = prewrapped.active
            ? prewrapped.buf_a : ozaki_mtl_wrap_nocopy_buffer(rt.dev, A_host, a_span_bytes);
        if (nocopy_A) {
            buf_A = nocopy_A;
        } else {
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_A_z, sizeof(ozaki_complex64_t), {M, K}, workspace)) {
                return -2;
            }
            buf_A = st->buf_A_z;
            z_pack_strided_to_tight(A_host, layout.a_phys_outer, layout.a_phys_inner, lda,
                                    static_cast<ozaki_complex64_t *>(buf_A.contents));
            a_gpu_vec = layout.a_k_contig ? (uint32_t)K : 1u;
            a_gpu_elem = layout.a_k_contig ? 1u : (uint32_t)M;
            a_host_for_res = static_cast<const ozaki_complex64_t *>(buf_A.contents);
            packed_a = 1;
        }

        /* Wrap or stage B (unless prepared_b) */
        id<MTLBuffer> buf_B = nil;
        uint32_t b_gpu_vec = layout.b_vec_stride;
        uint32_t b_gpu_elem = layout.b_elem_stride;
        const ozaki_complex64_t *b_host_for_res = B_host;
        if (!pb) {
            nocopy_B = prewrapped.active
                ? prewrapped.buf_b : ozaki_mtl_wrap_nocopy_buffer(rt.dev, B_host, b_span_bytes);
            if (nocopy_B) {
                buf_B = nocopy_B;
            } else {
                if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_B_z, sizeof(ozaki_complex64_t), {N, K}, workspace)) {
                    return -2;
                }
                buf_B = st->buf_B_z;
                z_pack_strided_to_tight(B_host, layout.b_phys_outer, layout.b_phys_inner, ldb,
                                        static_cast<ozaki_complex64_t *>(buf_B.contents));
                b_gpu_vec = layout.b_k_contig ? (uint32_t)K : 1u;
                b_gpu_elem = layout.b_k_contig ? 1u : (uint32_t)N;
                b_host_for_res = static_cast<const ozaki_complex64_t *>(buf_B.contents);
                packed_b = 1;
            }
        }

        /* Wrap or stage C (NEVER read C0 when beta == (0, 0)) */
        id<MTLBuffer> buf_C = nil;
        uint32_t c_gpu_row = layout.c_row_stride;
        uint32_t c_gpu_col = layout.c_col_stride;
        bool c_staged = false;
        nocopy_C = prewrapped.active
            ? prewrapped.buf_c : ozaki_mtl_wrap_nocopy_buffer(rt.dev, C_host, c_span_bytes);
        if (nocopy_C) {
            buf_C = nocopy_C;
        } else {
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_C_z, sizeof(ozaki_complex64_t), {M, N}, workspace)) {
                return -2;
            }
            buf_C = st->buf_C_z;
            c_gpu_row = layout.c_row_major ? (uint32_t)N : 1u;
            c_gpu_col = layout.c_row_major ? 1u : (uint32_t)M;
            c_staged = true;
            packed_c = 1;
            if (!beta_zero) {
                z_pack_strided_to_tight(C_host, layout.c_phys_outer, layout.c_phys_inner, ldc,
                                        static_cast<ozaki_complex64_t *>(buf_C.contents));
            }
        }

        ozaki_mtl_z2m_epilogue_t ep = {};
        if (!z_fill_epilogue(alpha, beta, c_gpu_row, c_gpu_col, ep)) {
            return kZgemmNonFinite;
        }

        id<MTLBuffer> b_mod_buf = pb ? pb->buf_B_mod_2m : st->buf_B_mod;
        id<MTLBuffer> nu_buf    = pb ? pb->buf_nu_2m : st->buf_nu;
        auto *status_ptr = static_cast<uint32_t *>(st->buf_status.contents);

        auto with_prep_encoder = [](id<MTLCommandBuffer> cb, auto encode) {
            if (!cb) return false;
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) return false;
            const bool ok = encode(enc);
            [enc endEncoding];
            return ok;
        };

        auto encode_a_panel = [&](id<MTLComputeCommandEncoder> enc, int p_idx, int slot,
                                  id<MTLBuffer> status) {
            const int row_begin = p_idx * panel_rows;
            const int rows = std::min(panel_rows, M - row_begin);
            const int rows_pad = ozaki_mtl_round_up_i(rows, rt.tile_m);
            const size_t a_off = (size_t)row_begin * (size_t)a_gpu_vec * sizeof(ozaki_complex64_t);
            const size_t mu_off = (size_t)row_begin * sizeof(int32_t);
            const ozaki_mtl_z2m_encode_params_t ea = {
                rows, K, rows_pad, k_pad, s, layout.conj_a ? 1u : 0u,
                a_gpu_vec, a_gpu_elem, 0, 0u, (uint32_t)rows, 0u};
            return z_encode_operand_enc(st, enc, buf_A, st->buf_mu, st->buf_A_mod[slot],
                                        mbuf, ea, status, a_off, mu_off);
        };
        auto encode_b_full = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> status) {
            const ozaki_mtl_z2m_encode_params_t eb = {
                N, K, n_pad, k_pad, s, layout.conj_b ? 1u : 0u,
                b_gpu_vec, b_gpu_elem, 0, 0u, (uint32_t)N, 0u};
            return z_encode_operand_enc(st, enc, buf_B, st->buf_nu, st->buf_B_mod, mbuf, eb, status);
        };
        auto encode_gemm_panel = [&](id<MTLCommandBuffer> cb, int p_idx, int slot,
                                     id<MTLBuffer> status) {
            const int row_begin = p_idx * panel_rows;
            const int rows = std::min(panel_rows, M - row_begin);
            const int rows_pad = ozaki_mtl_round_up_i(rows, rt.tile_m);
            ozaki_mtl_gemm_params_t gp_p = {};
            gp_p.M = rows;
            gp_p.N = N;
            gp_p.M_pad = rows_pad;
            gp_p.N_pad = n_pad;
            gp_p.K_pad = k_pad;
            gp_p.swizzle_log2 = z_resolve_effective_swizzle(
                rt.supports_apple10, ro.tile_swizzle_log2, ro.has_explicit_swizzle,
                rows, N, rt.tile_m, rt.tile_n);
            return z_encode_gemm_k_blocks(rt, cb, batch, k_block, st->buf_A_mod[slot], b_mod_buf,
                                          st->buf_C_rem[slot], st->buf_moduli_2s, gp_p, status);
        };
        auto encode_crt_panel = [&](id<MTLCommandBuffer> cb, int p_idx, int slot,
                                    id<MTLBuffer> status) {
            const int row_begin = p_idx * panel_rows;
            const int rows = std::min(panel_rows, M - row_begin);
            ozaki_mtl_z2m_crt_params_t cp_p = crt_params;
            cp_p.M = rows;
            const size_t mu_off = (size_t)row_begin * sizeof(int32_t);
            const size_t c_off = (size_t)row_begin * (size_t)c_gpu_row * sizeof(ozaki_complex64_t);
            return z_encode_crt_cb(st, cb, st->buf_C_rem[slot], st->buf_mu, nu_buf,
                                   buf_C, cp_p, ep, status, mu_off, c_off);
        };

        auto run_single_panel_product = [&](id<MTLCommandBuffer> prep_cb, id<MTLBuffer> status) {
            if (!split_stages) {
                return encode_gemm_panel(prep_cb, 0, 0, status) &&
                       encode_crt_panel(prep_cb, 0, 0, status) &&
                       timeline.submit(prep_cb, OZAKI_METAL_STAGE_GPU_PANEL, 0, 0, 0, M, panel_rows_pad);
            }
            id<MTLCommandBuffer> gemm_cb = [rt.queue commandBuffer];
            id<MTLCommandBuffer> crt_cb = [rt.queue commandBuffer];
            // Prepare both commands before submission so an encoding failure cannot write C.
            return gemm_cb && crt_cb &&
                   encode_gemm_panel(gemm_cb, 0, 0, status) &&
                   encode_crt_panel(crt_cb, 0, 0, status) &&
                   timeline.submit(gemm_cb, OZAKI_METAL_STAGE_GEMM_MOD_U8, 0, 0, 0, M, panel_rows_pad) &&
                   timeline.submit(crt_cb, OZAKI_METAL_STAGE_CRT, 0, 0, 0, M, panel_rows_pad);
        };

        auto run_streamed_panels = [&](id<MTLBuffer> status, id<MTLCommandBuffer> prep_cb_async) {
            Z2mInFlightGuard guard;
            guard.cb0 = prep_cb_async;

            if (split_stages) {
                if (!guard.retire_cb0()) return false;
                for (int p_idx = 0; p_idx < panel_count; ++p_idx) {
                    const int row_begin = p_idx * panel_rows;
                    const int rows = std::min(panel_rows, M - row_begin);
                    const int rows_pad = ozaki_mtl_round_up_i(rows, rt.tile_m);
                    id<MTLCommandBuffer> enc_cb = [rt.queue commandBuffer];
                    id<MTLCommandBuffer> gemm_cb = [rt.queue commandBuffer];
                    id<MTLCommandBuffer> crt_cb = [rt.queue commandBuffer];
                    if (!enc_cb || !gemm_cb || !crt_cb ||
                        !with_prep_encoder(enc_cb, [&](id<MTLComputeCommandEncoder> enc) {
                            return encode_a_panel(enc, p_idx, 0, status);
                        }) ||
                        !encode_gemm_panel(gemm_cb, p_idx, 0, status) ||
                        !encode_crt_panel(crt_cb, p_idx, 0, status) ||
                        !timeline.submit(enc_cb, OZAKI_METAL_STAGE_ENCODE_A, p_idx, 0, row_begin, rows, rows_pad) ||
                        !timeline.submit(gemm_cb, OZAKI_METAL_STAGE_GEMM_MOD_U8, p_idx, 0, row_begin, rows, rows_pad) ||
                        !timeline.submit(crt_cb, OZAKI_METAL_STAGE_CRT, p_idx, 0, row_begin, rows, rows_pad)) {
                        return false;
                    }
                }
                return true;
            }

            int launched = 0;
            for (int p_idx = 0; p_idx < panel_count; ++p_idx) {
                const int slot = p_idx % slot_count;
                if (p_idx >= slot_count) {
                    if (!guard.retire_slot(slot, timeline)) return false;
                    if (status != nil && p_idx == slot_count) {
                        if (!guard.retire_cb0()) return false;
                        if (*status_ptr != 0u) break;
                    }
                }
                const int row_begin = p_idx * panel_rows;
                const int rows = std::min(panel_rows, M - row_begin);
                const int rows_pad = ozaki_mtl_round_up_i(rows, rt.tile_m);
                id<MTLCommandBuffer> cb_p = [rt.queue commandBuffer];
                if (!cb_p ||
                    !with_prep_encoder(cb_p, [&](id<MTLComputeCommandEncoder> enc) {
                        return encode_a_panel(enc, p_idx, slot, status);
                    }) ||
                    !encode_gemm_panel(cb_p, p_idx, slot, status) ||
                    !encode_crt_panel(cb_p, p_idx, slot, status)) {
                    return false;
                }
                const uint64_t sub_ns = profile_enabled ? ozaki_mtl_now_ns() : 0;
                [cb_p commit];
                guard.slot_cb[slot] = cb_p;
                guard.slot_submit_ns[slot] = sub_ns;
                guard.slot_panel[slot] = p_idx;
                guard.slot_row_begin[slot] = row_begin;
                guard.slot_rows[slot] = rows;
                guard.slot_rows_pad[slot] = rows_pad;
                ++launched;
            }

            const int first_rem = std::max(0, launched - slot_count);
            for (int rp = first_rem; rp < launched; ++rp) {
                if (!guard.retire_slot(rp % slot_count, timeline)) return false;
            }
            return guard.retire_cb0();
        };

        auto run_with_known_shifts = [&]() -> bool {
            if (panel_count == 1) {
                if (!split_stages) {
                    id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                    const bool ok = with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                        return encode_a_panel(enc, 0, 0, nil) && (pb || encode_b_full(enc, nil));
                    });
                    return ok && run_single_panel_product(cb, nil);
                }
                id<MTLCommandBuffer> cb_a = [rt.queue commandBuffer];
                if (!with_prep_encoder(cb_a, [&](id<MTLComputeCommandEncoder> enc) {
                        return encode_a_panel(enc, 0, 0, nil);
                    }) || !timeline.submit(cb_a, OZAKI_METAL_STAGE_ENCODE_A, 0, 0, 0, M, panel_rows_pad)) {
                    return false;
                }
                if (!pb) {
                    id<MTLCommandBuffer> cb_b = [rt.queue commandBuffer];
                    if (!with_prep_encoder(cb_b, [&](id<MTLComputeCommandEncoder> enc) {
                            return encode_b_full(enc, nil);
                        }) || !timeline.submit(cb_b, OZAKI_METAL_STAGE_ENCODE_B, 0, 0, 0, N, n_pad)) {
                        return false;
                    }
                }
                return run_single_panel_product(cb_a, nil);
            }

            /* Panelled execution (panel_count > 1) with known shifts: encode B once, then stream M-panels. */
            id<MTLCommandBuffer> cb_b = nil;
            if (!pb) {
                cb_b = [rt.queue commandBuffer];
                if (!with_prep_encoder(cb_b, [&](id<MTLComputeCommandEncoder> enc) {
                        return encode_b_full(enc, nil);
                    })) {
                    return false;
                }
                if (split_stages) {
                    if (!timeline.submit(cb_b, OZAKI_METAL_STAGE_ENCODE_B, 0, 0, 0, N, n_pad)) return false;
                    cb_b = nil;
                } else {
                    [cb_b commit];
                }
            }
            return run_streamed_panels(nil, cb_b);
        };

        if (ro.scale_mode == OZAKI_SCALE_FAST) {
            const uint32_t tg_threads =
                (st->pso_fused_256.maxTotalThreadsPerThreadgroup >= 256 &&
                 st->pso_scale_only_256.maxTotalThreadsPerThreadgroup >= 256) ? 256u : 128u;
            const bool use_col_a = (a_gpu_vec == 1u && a_gpu_elem > 1u && K >= 32);
            const bool use_col_b = (!pb && b_gpu_vec == 1u && b_gpu_elem > 1u && K >= 32);

            uint32_t col_chunk_k = 0u, col_chunks = 0u, col_terms = 0u;
            if (use_col_a || use_col_b) {
                z_choose_col_chunks((uint32_t)K, col_chunk_k, col_chunks, col_terms);
                if (use_col_a &&
                    !ozaki_mtl_alloc_shared(rt.dev, st->buf_col_partials_a,
                                    sizeof(ozaki_mtl_z2m_col_partial_t),
                                    {(int)col_chunks, M}, workspace)) {
                    return -2;
                }
                if (use_col_b &&
                    !ozaki_mtl_alloc_shared(rt.dev, st->buf_col_partials_b,
                                    sizeof(ozaki_mtl_z2m_col_partial_t),
                                    {(int)col_chunks, N}, workspace)) {
                    return -2;
                }
            }

            const uint32_t fused_terms = 2u * (((uint32_t)K + tg_threads - 1u) / tg_threads);
            const uint32_t a_terms = use_col_a ? col_terms : fused_terms;
            const uint32_t b_terms = use_col_b ? col_terms : fused_terms;

            ozaki_mtl_z2m_fused_se_params_t fa = {};
            ozaki_mtl_z2m_col_chunk_params_t cca = {};
            ozaki_mtl_z2m_col_reduce_params_t cra = {};
            if (use_col_a) {
                cca = {(uint32_t)M, (uint32_t)K, a_gpu_vec, a_gpu_elem, col_chunk_k, col_chunks, 0u, 0u};
                z_fill_col_reduce_params((uint32_t)M, (uint32_t)K, col_chunks, col_terms,
                                         eff_imbalance, log2_budget, cra);
            } else {
                z_fill_fused_se_params(M, K, (panel_count == 1) ? panel_rows_pad : M, k_pad, s,
                                       layout.conj_a, a_gpu_vec, a_gpu_elem, eff_imbalance,
                                       tg_threads, log2_budget, fa);
            }

            ozaki_mtl_z2m_fused_se_params_t fb = {};
            ozaki_mtl_z2m_col_chunk_params_t ccb = {};
            ozaki_mtl_z2m_col_reduce_params_t crb = {};
            if (!pb) {
                if (use_col_b) {
                    ccb = {(uint32_t)N, (uint32_t)K, b_gpu_vec, b_gpu_elem, col_chunk_k, col_chunks, 0u, 0u};
                    z_fill_col_reduce_params((uint32_t)N, (uint32_t)K, col_chunks, col_terms,
                                             eff_imbalance, log2_budget, crb);
                } else {
                    z_fill_fused_se_params(N, K, n_pad, k_pad, s, layout.conj_b,
                                           b_gpu_vec, b_gpu_elem, eff_imbalance,
                                           tg_threads, log2_budget, fb);
                }
            }

            status_ptr[0] = 0u;
            status_ptr[1] = 0u;

            if (panel_count == 1) {
                id<MTLCommandBuffer> cb = nil;
                if (!split_stages) {
                    cb = [rt.queue commandBuffer];
                    bool ok = (cb != nil);
                    /* Steps 1 & 2: Lightweight coalesced column scan & reduce for any transposed
                     * operands BEFORE launching the heavy encode pass so direct fused_se(A) and
                     * encode_trans(B) execute truly concurrently in Step 3. */
                    if (ok && (use_col_a || use_col_b)) {
                        ok = with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                            bool r = true;
                            if (use_col_a) {
                                r = z_encode_col_chunked_enc(st, enc, buf_A, st->buf_col_partials_a, cca);
                            }
                            if (r && use_col_b) {
                                r = z_encode_col_chunked_enc(st, enc, buf_B, st->buf_col_partials_b, ccb);
                            }
                            return r;
                        }) && with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                            bool r = true;
                            if (use_col_a) {
                                r = z_encode_col_reduce_enc(st, enc, st->buf_col_partials_a,
                                                            st->buf_mu, st->buf_scan_a,
                                                            st->buf_status, cra);
                            }
                            if (r && use_col_b) {
                                r = z_encode_col_reduce_enc(st, enc, st->buf_col_partials_b,
                                                            st->buf_nu, st->buf_scan_b,
                                                            st->buf_status, crb);
                            }
                            return r;
                        });
                    }
                    /* Step 3: Concurrent heavy encode(A) + encode(B) + C finiteness check */
                    if (ok) {
                        ok = with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                            bool r = use_col_a
                                ? encode_a_panel(enc, 0, 0, st->buf_status)
                                : z_encode_fused_se_enc(st, enc, buf_A, st->buf_mu, st->buf_scan_a,
                                                        st->buf_A_mod[0], mbuf, st->buf_status, fa, tg_threads);
                            if (r && !pb) {
                                r = use_col_b
                                    ? encode_b_full(enc, st->buf_status)
                                    : z_encode_fused_se_enc(st, enc, buf_B, st->buf_nu, st->buf_scan_b,
                                                            st->buf_B_mod, mbuf, st->buf_status, fb, tg_threads);
                            }
                            if (r && !beta_zero) {
                                r = z_encode_finite_check_enc(
                                    st, enc, buf_C, st->buf_status, (uint32_t)M, (uint32_t)N,
                                    c_gpu_row, c_gpu_col);
                            }
                            return r;
                        });
                    }
                    if (!ok) cb = nil;
                } else {
                    auto run_stage_op = [&](bool use_col, bool is_a, id<MTLBuffer> vbuf, id<MTLBuffer> pbuf,
                                            id<MTLBuffer> shbuf, id<MTLBuffer> scbuf, id<MTLBuffer> modbuf,
                                            const ozaki_mtl_z2m_fused_se_params_t &fp,
                                            const ozaki_mtl_z2m_col_chunk_params_t &ccp,
                                            const ozaki_mtl_z2m_col_reduce_params_t &crp,
                                            ozaki_metal_stage_t stage) -> id<MTLCommandBuffer> {
                        id<MTLCommandBuffer> scb = [rt.queue commandBuffer];
                        if (!scb) return nil;
                        bool ok = true;
                        if (use_col) {
                            ok = with_prep_encoder(scb, [&](id<MTLComputeCommandEncoder> enc) {
                                return z_encode_col_chunked_enc(st, enc, vbuf, pbuf, ccp);
                            }) && with_prep_encoder(scb, [&](id<MTLComputeCommandEncoder> enc) {
                                return z_encode_col_reduce_enc(st, enc, pbuf, shbuf, scbuf, st->buf_status, crp);
                            }) && with_prep_encoder(scb, [&](id<MTLComputeCommandEncoder> enc) {
                                return is_a ? encode_a_panel(enc, 0, 0, st->buf_status)
                                            : encode_b_full(enc, st->buf_status);
                            });
                        } else {
                            ok = with_prep_encoder(scb, [&](id<MTLComputeCommandEncoder> enc) {
                                return z_encode_fused_se_enc(st, enc, vbuf, shbuf, scbuf,
                                                             modbuf, mbuf, st->buf_status, fp, tg_threads);
                            });
                        }
                        return (ok && timeline.submit(scb, stage, 0, 0, 0, is_a ? M : N,
                                                      is_a ? panel_rows_pad : n_pad)) ? scb : nil;
                    };
                    cb = run_stage_op(use_col_a, true, buf_A, st->buf_col_partials_a, st->buf_mu,
                                      st->buf_scan_a, st->buf_A_mod[0], fa, cca, cra,
                                      OZAKI_METAL_STAGE_ENCODE_A);
                    if (cb && !pb) {
                        if (!run_stage_op(use_col_b, false, buf_B, st->buf_col_partials_b, st->buf_nu,
                                          st->buf_scan_b, st->buf_B_mod, fb, ccb, crb,
                                          OZAKI_METAL_STAGE_ENCODE_B)) {
                            cb = nil;
                        }
                    }
                    if (cb && !beta_zero) {
                        id<MTLCommandBuffer> cb_c = [rt.queue commandBuffer];
                        if (!with_prep_encoder(cb_c, [&](id<MTLComputeCommandEncoder> enc) {
                                return z_encode_finite_check_enc(
                                    st, enc, buf_C, st->buf_status, (uint32_t)M, (uint32_t)N,
                                    c_gpu_row, c_gpu_col);
                            }) || !timeline.submit(cb_c, OZAKI_METAL_STAGE_VALIDATE)) {
                            cb = nil;
                        }
                    }
                }
                if (!cb || (!split_stages && !run_single_panel_product(cb, st->buf_status))) return -3;

                const uint32_t flag = status_ptr[0];
                if ((flag & OZ_ZFLAG_NONFINITE) != 0u) return kZgemmNonFinite;
                if ((flag & OZ_ZFLAG_IMBALANCED) != 0u) return kZgemmImbalanced;
                if ((flag & OZ_ZFLAG_AMBIGUOUS) != 0u) {
                    const uint64_t scale_begin = profile_enabled && split_stages ? ozaki_mtl_now_ns() : 0;
                    fast_host_vectors += z_finish_fast_shifts_host_terms(
                        (uint32_t)M, (uint32_t)K, a_gpu_vec, a_gpu_elem, a_terms,
                        static_cast<const ozaki_mtl_z2m_scale_stats_t *>(st->buf_scan_a.contents),
                        a_host_for_res, log2_budget,
                        static_cast<int32_t *>(st->buf_mu.contents));
                    if (!pb) {
                        fast_host_vectors += z_finish_fast_shifts_host_terms(
                            (uint32_t)N, (uint32_t)K, b_gpu_vec, b_gpu_elem, b_terms,
                            static_cast<const ozaki_mtl_z2m_scale_stats_t *>(st->buf_scan_b.contents),
                            b_host_for_res, log2_budget,
                            static_cast<int32_t *>(st->buf_nu.contents));
                    }
                    if (split_stages) timeline.host_scale(scale_begin);
                    if (!run_with_known_shifts()) return -3;
                } else if (split_stages && !run_single_panel_product(cb, st->buf_status)) {
                    return -3;
                }
            } else {
                /* M-panel streaming (panel_count > 1, 2-slot double-buffered):
                 * CB0 computes full-matrix finiteness, imbalance, mu[0..M-1], and B_mod (if !pb)
                 * BEFORE any panel writes C, then streams panels 0..panel_count-1 across 2 slots. */
                if (!split_stages) {
                    id<MTLCommandBuffer> cb0 = [rt.queue commandBuffer];
                    bool ok = (cb0 != nil);
                    const bool ran_scale_a_in_step1 = (!use_col_a && (use_col_a || use_col_b));
                    if (ok && (use_col_a || use_col_b)) {
                        ok = with_prep_encoder(cb0, [&](id<MTLComputeCommandEncoder> enc) {
                            bool r = true;
                            if (use_col_a) {
                                r = z_encode_col_chunked_enc(st, enc, buf_A, st->buf_col_partials_a, cca);
                            } else {
                                /* Hide lightweight scale_only(A) alongside col_chunked(B). */
                                r = z_encode_scale_only_enc(st, enc, buf_A, st->buf_mu, st->buf_scan_a,
                                                            st->buf_status, fa, tg_threads);
                            }
                            if (r && use_col_b) {
                                r = z_encode_col_chunked_enc(st, enc, buf_B, st->buf_col_partials_b, ccb);
                            }
                            return r;
                        }) && with_prep_encoder(cb0, [&](id<MTLComputeCommandEncoder> enc) {
                            bool r = true;
                            if (use_col_a) {
                                r = z_encode_col_reduce_enc(st, enc, st->buf_col_partials_a,
                                                            st->buf_mu, st->buf_scan_a,
                                                            st->buf_status, cra);
                            }
                            if (r && use_col_b) {
                                r = z_encode_col_reduce_enc(st, enc, st->buf_col_partials_b,
                                                            st->buf_nu, st->buf_scan_b,
                                                            st->buf_status, crb);
                            }
                            return r;
                        });
                    }
                    const bool need_step3 = (!use_col_a && !ran_scale_a_in_step1) || !pb || !beta_zero;
                    if (ok && need_step3) {
                        ok = with_prep_encoder(cb0, [&](id<MTLComputeCommandEncoder> enc) {
                            bool r = true;
                            if (!use_col_a && !ran_scale_a_in_step1) {
                                r = z_encode_scale_only_enc(st, enc, buf_A, st->buf_mu, st->buf_scan_a,
                                                            st->buf_status, fa, tg_threads);
                            }
                            if (r && !pb) {
                                r = use_col_b
                                    ? encode_b_full(enc, st->buf_status)
                                    : z_encode_fused_se_enc(st, enc, buf_B, st->buf_nu, st->buf_scan_b,
                                                            st->buf_B_mod, mbuf, st->buf_status, fb, tg_threads);
                            }
                            if (r && !beta_zero) {
                                r = z_encode_finite_check_enc(
                                    st, enc, buf_C, st->buf_status, (uint32_t)M, (uint32_t)N,
                                    c_gpu_row, c_gpu_col);
                            }
                            return r;
                        });
                    }
                    if (!ok) return -3;
                    [cb0 commit];
                    if (!run_streamed_panels(st->buf_status, cb0)) return -3;
                } else {
                    /* Split-stage profiling: scale A -> encode B -> validate C -> streamed panels. */
                    id<MTLCommandBuffer> cb_sa = [rt.queue commandBuffer];
                    bool ok_sa = (cb_sa != nil);
                    if (ok_sa) {
                        if (use_col_a) {
                            ok_sa = with_prep_encoder(cb_sa, [&](id<MTLComputeCommandEncoder> enc) {
                                return z_encode_col_chunked_enc(st, enc, buf_A, st->buf_col_partials_a, cca);
                            }) && with_prep_encoder(cb_sa, [&](id<MTLComputeCommandEncoder> enc) {
                                return z_encode_col_reduce_enc(st, enc, st->buf_col_partials_a,
                                                               st->buf_mu, st->buf_scan_a,
                                                               st->buf_status, cra);
                            });
                        } else {
                            ok_sa = with_prep_encoder(cb_sa, [&](id<MTLComputeCommandEncoder> enc) {
                                return z_encode_scale_only_enc(st, enc, buf_A, st->buf_mu, st->buf_scan_a,
                                                               st->buf_status, fa, tg_threads);
                            });
                        }
                    }
                    if (!ok_sa || !timeline.submit(cb_sa, OZAKI_METAL_STAGE_SCALE, -1, -1, 0, M, m_pad)) {
                        return -3;
                    }
                    if (!pb) {
                        id<MTLCommandBuffer> cb_b = [rt.queue commandBuffer];
                        bool ok_b = (cb_b != nil);
                        if (ok_b) {
                            if (use_col_b) {
                                ok_b = with_prep_encoder(cb_b, [&](id<MTLComputeCommandEncoder> enc) {
                                    return z_encode_col_chunked_enc(st, enc, buf_B, st->buf_col_partials_b, ccb);
                                }) && with_prep_encoder(cb_b, [&](id<MTLComputeCommandEncoder> enc) {
                                    return z_encode_col_reduce_enc(st, enc, st->buf_col_partials_b,
                                                                   st->buf_nu, st->buf_scan_b,
                                                                   st->buf_status, crb);
                                }) && with_prep_encoder(cb_b, [&](id<MTLComputeCommandEncoder> enc) {
                                    return encode_b_full(enc, st->buf_status);
                                });
                            } else {
                                ok_b = with_prep_encoder(cb_b, [&](id<MTLComputeCommandEncoder> enc) {
                                    return z_encode_fused_se_enc(st, enc, buf_B, st->buf_nu, st->buf_scan_b,
                                                                 st->buf_B_mod, mbuf, st->buf_status, fb, tg_threads);
                                });
                            }
                        }
                        if (!ok_b || !timeline.submit(cb_b, OZAKI_METAL_STAGE_ENCODE_B, 0, 0, 0, N, n_pad)) {
                            return -3;
                        }
                    }
                    if (!beta_zero) {
                        id<MTLCommandBuffer> cb_c = [rt.queue commandBuffer];
                        if (!with_prep_encoder(cb_c, [&](id<MTLComputeCommandEncoder> enc) {
                                return z_encode_finite_check_enc(
                                    st, enc, buf_C, st->buf_status, (uint32_t)M, (uint32_t)N,
                                    c_gpu_row, c_gpu_col);
                            }) || !timeline.submit(cb_c, OZAKI_METAL_STAGE_VALIDATE)) {
                            return -3;
                        }
                    }
                }

                const uint32_t flag = status_ptr[0];
                if ((flag & OZ_ZFLAG_NONFINITE) != 0u) return kZgemmNonFinite;
                if ((flag & OZ_ZFLAG_IMBALANCED) != 0u) return kZgemmImbalanced;
                if ((flag & OZ_ZFLAG_AMBIGUOUS) != 0u) {
                    const uint64_t scale_begin = profile_enabled && split_stages ? ozaki_mtl_now_ns() : 0;
                    fast_host_vectors += z_finish_fast_shifts_host_terms(
                        (uint32_t)M, (uint32_t)K, a_gpu_vec, a_gpu_elem, a_terms,
                        static_cast<const ozaki_mtl_z2m_scale_stats_t *>(st->buf_scan_a.contents),
                        a_host_for_res, log2_budget,
                        static_cast<int32_t *>(st->buf_mu.contents));
                    if (!pb) {
                        fast_host_vectors += z_finish_fast_shifts_host_terms(
                            (uint32_t)N, (uint32_t)K, b_gpu_vec, b_gpu_elem, b_terms,
                            static_cast<const ozaki_mtl_z2m_scale_stats_t *>(st->buf_scan_b.contents),
                            b_host_for_res, log2_budget,
                            static_cast<int32_t *>(st->buf_nu.contents));
                    }
                    if (split_stages) timeline.host_scale(scale_begin);
                    if (!run_with_known_shifts()) return -3;
                } else if (split_stages && !run_streamed_panels(nil, nil)) {
                    return -3;
                }
            }
        } else {
            // Prepared-B requires FAST at both public entry points.
            const uint64_t scale_begin = profile_enabled && split_stages ? ozaki_mtl_now_ns() : 0;
            const int da = z_scan_vectors_finite_and_imbalance(M, K, a_host_for_res, a_gpu_vec, a_gpu_elem);
            if (da == -2) return kZgemmNonFinite;
            const int db = z_scan_vectors_finite_and_imbalance(N, K, b_host_for_res, b_gpu_vec, b_gpu_elem);
            if (db == -2) return kZgemmNonFinite;
            if (!beta_zero &&
                !z_all_finite_strided(M, N, C_host, layout.c_row_stride, layout.c_col_stride)) {
                return kZgemmNonFinite;
            }
            if (eff_imbalance > 0 && (da > eff_imbalance || db > eff_imbalance)) {
                return kZgemmImbalanced;
            }

            const size_t scale_bytes =
                ozaki_compute_shifts_workspace_bytes(M, N, K, OZAKI_SCALE_ACCU);
            if (scale_bytes == SIZE_MAX || scale_bytes > UINT64_MAX - workspace) return -2;
            workspace += scale_bytes;
            const int accu_rc = z_compute_shifts_accu_host(
                M, N, K,
                a_host_for_res, a_gpu_vec, a_gpu_elem,
                b_host_for_res, b_gpu_vec, b_gpu_elem,
                log2_budget,
                static_cast<int32_t *>(st->buf_mu.contents),
                static_cast<int32_t *>(st->buf_nu.contents));
            if (accu_rc != 0) return accu_rc;
            if (split_stages) timeline.host_scale(scale_begin);

            if (!run_with_known_shifts()) return -3;
        }

        if (c_staged) {
            z_unpack_tight_to_strided(static_cast<const ozaki_complex64_t *>(buf_C.contents),
                                      layout.c_phys_outer, layout.c_phys_inner, C_host, ldc);
        }

        buf_A = nil;
        buf_B = nil;
        buf_C = nil;
        nocopy_A = nil;
        nocopy_B = nil;
        nocopy_C = nil;
    }

    uint64_t reported_ws = workspace;
    if (ws_budget_bytes < UINT64_MAX) {
        reported_ws = std::max(workspace, z_reserved_bytes(st));
#ifdef OZAKI_ENABLE_TEST_HOOKS
        ozaki_metal_record_live_z_workspace_for_test(ctx, z_reserved_bytes(st));
#endif
        @autoreleasepool {
            trim_zgemm_idle_buffers_locked(st, 0);
        }
#ifdef OZAKI_ENABLE_TEST_HOOKS
        ozaki_metal_record_live_z_workspace_for_test(ctx, z_reserved_bytes(st));
#endif
    }

    if (out_info) {
        out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start_ns) * 1e-6;
        timeline.finish();
        out_info->profile.effective_k_block = k_block;
        out_info->profile.k_block_count = 1 + (k_pad - 1) / k_block;
        out_info->profile.actual_scale_backend =
            (ro.scale_mode == OZAKI_SCALE_FAST) ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
        out_info->profile.actual_encode_backend = OZAKI_METAL_GPU;
        out_info->profile.actual_crt_backend = OZAKI_METAL_GPU;
        out_info->profile.actual_crt_mode = OZAKI_CRT_LIMB16;
        out_info->profile.panel_rows = panel_rows;
        out_info->profile.panel_count = panel_count;
        out_info->profile.slot_count = slot_count;
        out_info->profile.tile_m = rt.tile_m;
        out_info->profile.tile_n = rt.tile_n;
        out_info->profile.tile_simdgroups = rt.tile_sg;
        out_info->profile.workspace_bytes = reported_ws;
        out_info->profile.workspace_reserved_bytes = z_reserved_bytes(st);
        out_info->profile.fast_host_vectors = fast_host_vectors;
        out_info->actual_backend = OZAKI_BACKEND_METAL;
        out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        out_info->actual_s = s;
        out_info->actual_zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        out_info->fell_back_nonfinite = 0;
        out_info->fell_back_imbalance = 0;
        out_info->packed_a = packed_a;
        out_info->packed_b = packed_b;
        out_info->packed_c = packed_c;
        out_info->pad0 = 0;
    }
    return 0;
}

/* ============================================================================
 * 4M Split Re/Im Exact GPU Path (Zero-Copy Shared Buffers + GPU Deint/Epilogue)
 * ============================================================================ */

/* Lock-order-safe RAII borrow/return lease for reusable 4M MTLStorageModeShared
 * scratch buffers. Never holds ZgemmMetalState::mutex across real DGEMM calls. */
struct Z4mScratchLease {
    ZgemmMetalState *st = nullptr;
    uint64_t idle_limit;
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

    explicit Z4mScratchLease(ZgemmMetalState *s, uint64_t limit)
        : st(s), idle_limit(limit) {
        if (!st) return;
        std::lock_guard<std::mutex> lock(st->mutex);
        buf_A_re     = st->buf_4m_A_re;     st->buf_4m_A_re     = nil;
        buf_A_im     = st->buf_4m_A_im;     st->buf_4m_A_im     = nil;
        buf_B_re     = st->buf_4m_B_re;     st->buf_4m_B_re     = nil;
        buf_B_im     = st->buf_4m_B_im;     st->buf_4m_B_im     = nil;
        buf_Q_re     = st->buf_4m_Q_re;     st->buf_4m_Q_re     = nil;
        buf_Q_im     = st->buf_4m_Q_im;     st->buf_4m_Q_im     = nil;
        buf_T        = st->buf_4m_T;        st->buf_4m_T        = nil;
        buf_A_z      = st->buf_4m_A_z;      st->buf_4m_A_z      = nil;
        buf_B_z      = st->buf_4m_B_z;      st->buf_4m_B_z      = nil;
        buf_C_z      = st->buf_4m_C_z;      st->buf_4m_C_z      = nil;
        buf_status   = st->buf_4m_status;   st->buf_4m_status   = nil;
        buf_A_re_mod = st->buf_4m_A_re_mod; st->buf_4m_A_re_mod = nil;
        buf_A_im_mod = st->buf_4m_A_im_mod; st->buf_4m_A_im_mod = nil;
        buf_B_re_mod = st->buf_4m_B_re_mod; st->buf_4m_B_re_mod = nil;
        buf_B_im_mod = st->buf_4m_B_im_mod; st->buf_4m_B_im_mod = nil;
        buf_mu_re    = st->buf_4m_mu_re;    st->buf_4m_mu_re    = nil;
        buf_mu_im    = st->buf_4m_mu_im;    st->buf_4m_mu_im    = nil;
        buf_nu_re    = st->buf_4m_nu_re;    st->buf_4m_nu_re    = nil;
        buf_nu_im    = st->buf_4m_nu_im;    st->buf_4m_nu_im    = nil;
    }

    ~Z4mScratchLease() {
        if (!st) return;
        std::lock_guard<std::mutex> lock(st->mutex);
        auto ret = [this](id<MTLBuffer> __strong &dst, id<MTLBuffer> __strong &src) {
            if (src && (idle_limit == UINT64_MAX || src.length < idle_limit) &&
                (!dst || src.length >= dst.length)) {
                dst = src;
            }
            src = nil;
        };
        ret(st->buf_4m_A_re, buf_A_re);
        ret(st->buf_4m_A_im, buf_A_im);
        ret(st->buf_4m_B_re, buf_B_re);
        ret(st->buf_4m_B_im, buf_B_im);
        ret(st->buf_4m_Q_re, buf_Q_re);
        ret(st->buf_4m_Q_im, buf_Q_im);
        ret(st->buf_4m_T, buf_T);
        ret(st->buf_4m_A_z, buf_A_z);
        ret(st->buf_4m_B_z, buf_B_z);
        ret(st->buf_4m_C_z, buf_C_z);
        ret(st->buf_4m_status, buf_status);
        ret(st->buf_4m_A_re_mod, buf_A_re_mod);
        ret(st->buf_4m_A_im_mod, buf_A_im_mod);
        ret(st->buf_4m_B_re_mod, buf_B_re_mod);
        ret(st->buf_4m_B_im_mod, buf_B_im_mod);
        ret(st->buf_4m_mu_re, buf_mu_re);
        ret(st->buf_4m_mu_im, buf_mu_im);
        ret(st->buf_4m_nu_re, buf_nu_re);
        ret(st->buf_4m_nu_im, buf_nu_im);
    }

    Z4mScratchLease(const Z4mScratchLease &) = delete;
    Z4mScratchLease &operator=(const Z4mScratchLease &) = delete;
};

static bool z_encode_4m_deint_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> src, id<MTLBuffer> out_re, id<MTLBuffer> out_im,
    id<MTLBuffer> status_flag, const ozaki_mtl_z4m_deint_params_t &p,
    size_t src_offset = 0) {
    if (p.out_rows == 0u || p.out_cols == 0u) return true;
    const bool use_trans = (p.in_row_stride == 1u && p.in_col_stride > 1u);
    if (use_trans) {
        if (!st->pso_z4m_deint_trans || st->pso_z4m_deint_trans.maxTotalThreadsPerThreadgroup < 256) {
            return false;
        }
        [enc setComputePipelineState:st->pso_z4m_deint_trans];
        [enc setBuffer:src offset:src_offset atIndex:0];
        [enc setBuffer:out_re offset:0 atIndex:1];
        [enc setBuffer:out_im offset:0 atIndex:2];
        [enc setBuffer:status_flag offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)p.out_cols + 15u) / 16u,
                                              ((NSUInteger)p.out_rows + 15u) / 16u, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        return true;
    }
    if (!st->pso_z4m_deint_direct || st->pso_z4m_deint_direct.maxTotalThreadsPerThreadgroup < 256) {
        return false;
    }
    [enc setComputePipelineState:st->pso_z4m_deint_direct];
    [enc setBuffer:src offset:src_offset atIndex:0];
    [enc setBuffer:out_re offset:0 atIndex:1];
    [enc setBuffer:out_im offset:0 atIndex:2];
    [enc setBuffer:status_flag offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)p.out_cols, (NSUInteger)p.out_rows, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

static bool z_encode_4m_add_inplace_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> dst, id<MTLBuffer> add_src, uint64_t total_elems) {
    if (total_elems == 0u) return true;
    if (!st->pso_z4m_add_inplace || st->pso_z4m_add_inplace.maxTotalThreadsPerThreadgroup < 256) {
        return false;
    }
    const uint64_t pairs = (total_elems + 1ULL) >> 1;
    [enc setComputePipelineState:st->pso_z4m_add_inplace];
    [enc setBuffer:dst offset:0 atIndex:0];
    [enc setBuffer:add_src offset:0 atIndex:1];
    [enc setBytes:&total_elems length:sizeof(total_elems) atIndex:2];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)pairs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

static bool z_encode_4m_negate_inplace_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> vals, uint64_t total_elems) {
    if (total_elems == 0u) return true;
    if (!st->pso_z4m_negate_inplace || st->pso_z4m_negate_inplace.maxTotalThreadsPerThreadgroup < 256) {
        return false;
    }
    const uint64_t pairs = (total_elems + 1ULL) >> 1;
    [enc setComputePipelineState:st->pso_z4m_negate_inplace];
    [enc setBuffer:vals offset:0 atIndex:0];
    [enc setBytes:&total_elems length:sizeof(total_elems) atIndex:1];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)pairs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

static bool z_encode_4m_epilogue_cb(
    const ZgemmMetalState *st, id<MTLCommandBuffer> cb,
    id<MTLBuffer> q_re, id<MTLBuffer> q_im, id<MTLBuffer> q_re_add, id<MTLBuffer> c_out,
    int M, int N, uint32_t c_row_stride, uint32_t c_col_stride,
    ozaki_complex64_t alpha, ozaki_complex64_t beta, uint32_t q_zero_flags,
    size_t c_offset = 0) {
    if (!st->pso_z4m_epilogue || st->pso_z4m_epilogue.maxTotalThreadsPerThreadgroup < 256) {
        return false;
    }
    ozaki_mtl_z4m_epilogue_params_t p = {};
    p.M = (uint32_t)M;
    p.N = (uint32_t)N;
    p.c_row_stride = c_row_stride;
    p.c_col_stride = c_col_stride;
    const ozaki_u32pair_t ar = ozaki_f64_to_u32pair(alpha.re);
    const ozaki_u32pair_t ai = ozaki_f64_to_u32pair(alpha.im);
    const ozaki_u32pair_t br = ozaki_f64_to_u32pair(beta.re);
    const ozaki_u32pair_t bi = ozaki_f64_to_u32pair(beta.im);
    p.alpha_re_lo = ar.lo; p.alpha_re_hi = ar.hi;
    p.alpha_im_lo = ai.lo; p.alpha_im_hi = ai.hi;
    p.beta_re_lo  = br.lo; p.beta_re_hi  = br.hi;
    p.beta_im_lo  = bi.lo; p.beta_im_hi  = bi.hi;
    p.alpha_flags = ((alpha.re != 0.0) ? 1u : 0u) |
                    ((alpha.im != 0.0) ? 2u : 0u) |
                    ((alpha.re == 1.0 && alpha.im == 0.0) ? 4u : 0u);
    if (beta.re == 0.0 && beta.im == 0.0) p.beta_kind = 0u;
    else if (beta.im == 0.0) p.beta_kind = (beta.re == 1.0) ? 1u : ((beta.re == -1.0) ? 2u : 3u);
    else p.beta_kind = 4u;
    p.q_zero_flags = q_zero_flags;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    const MTLSize tg = (c_col_stride == 1u) ? MTLSizeMake(32, 8, 1) : MTLSizeMake(16, 16, 1);
    [enc setComputePipelineState:st->pso_z4m_epilogue];
    [enc setBuffer:q_re offset:0 atIndex:0];
    [enc setBuffer:q_im offset:0 atIndex:1];
    [enc setBuffer:c_out offset:c_offset atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc setBuffer:(q_re_add ? q_re_add : q_re) offset:0 atIndex:4];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)M, 1) threadsPerThreadgroup:tg];
    [enc endEncoding];
    return true;
}

/* Note: MUST NOT be called while holding ZgemmMetalState::mutex. */
static int run_zgemm_4m_gpu(
    ozaki_metal_ctx_t *ctx,
    const ZBlasLayout &layout,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A_host, int lda, size_t a_span_bytes,
    const ozaki_complex64_t *B_host, int ldb, size_t b_span_bytes,
    id<MTLBuffer> B_mtl_override,
    const ozaki_metal_prepared_b_zgemm_t *pb,
    ozaki_complex64_t beta, ozaki_complex64_t *C_host, int ldc, size_t c_span_bytes,
    const ResolvedZgemmOptions &ro,
    bool fell_back_imbalance,
    uint64_t start_ns,
    ozaki_metal_zgemm_info_t *out_info) {
    if (!std::isfinite(alpha.re) || !std::isfinite(alpha.im) ||
        !std::isfinite(beta.re) || !std::isfinite(beta.im)) {
        return kZgemmNonFinite;
    }

    const int s = pb ? pb->s_4m : ro.s_4m;
    if (s < 1 || s > OZAKI_MAX_MODULI) return -1;
    if (pb && (!pb->has_4m || !pb->pb_re || !pb->pb_im)) return -1;

    ozaki_metal_zgemm_runtime_t rt = {};
    ZgemmMetalState *st = z_ensure_state(ctx, rt);
    if (!st) return -3;

    const bool beta_zero = (beta.re == 0.0 && beta.im == 0.0);
    size_t mk = 0, kn = 0, mn = 0;
    if (!ozaki_mtl_checked_size(SIZE_MAX / sizeof(double), 1, {M, K}, mk) ||
        !ozaki_mtl_checked_size(SIZE_MAX / sizeof(double), 1, {K, N}, kn) ||
        !ozaki_mtl_checked_size(SIZE_MAX / sizeof(double), 1, {M, N}, mn)) {
        return -2;
    }

    Z4mScratchLease lease(st,
        ozaki_mtl_profile_idle_plane_limit(ozaki_metal_resource_profile(ctx)));
    uint64_t ws_4m = 0;
    int packed_a = 0, packed_b = 0, packed_c = 0;
    ozaki_metal_gemm_info_t dinfo[4] = {};
    int ran_sub_count = 0;
    uint32_t preenc_host_vecs = 0u;

    /* Decide upfront whether to pre-encode A_re, A_im, B_re^T, B_im^T ONCE each and reuse
     * the INT8 planes across all 4 sub-DGEMMs (cuts 4M encoding 2x & uses direct RowMajor B^T).
     * Enabled by default whenever total_pe fits within 75% of recommendedMaxWorkingSetSize
     * (verified +6% at 4096^3, +5.2% on prepare_b(4m), and -16.3ms at 8192^3 on M5 Pro);
     * OZAKI_Z4M_PREENCODE=0 forces the lean-memory fallback path. */
    bool can_preencode = (ro.scale_mode == OZAKI_SCALE_FAST);
    if (can_preencode) {
        const char *env_pe = getenv("OZAKI_Z4M_PREENCODE");
        if (env_pe && strcmp(env_pe, "0") == 0) can_preencode = false;
    }
    const int m_pad_pe = ozaki_mtl_round_up_i(M, rt.tile_m);
    const int n_pad_pe = ozaki_mtl_round_up_i(N, rt.tile_n);
    const int k_pad_pe = ozaki_mtl_round_up_i(K, 32);
    if (can_preencode) {
        if (m_pad_pe <= 0 || n_pad_pe <= 0 || k_pad_pe <= 0 ||
            (int64_t)m_pad_pe * (int64_t)k_pad_pe > INT32_MAX ||
            (int64_t)n_pad_pe * (int64_t)k_pad_pe > INT32_MAX) {
            can_preencode = false;
        } else {
            const __uint128_t a_mod_b = (__uint128_t)(uint64_t)s * (uint64_t)m_pad_pe * (uint64_t)k_pad_pe;
            const __uint128_t b_mod_b = (__uint128_t)(uint64_t)s * (uint64_t)n_pad_pe * (uint64_t)k_pad_pe;
            const __uint128_t total_pe = 2 * a_mod_b + (pb ? (__uint128_t)0 : (2 * b_mod_b));
            const uint64_t max_buf = (uint64_t)rt.dev.maxBufferLength;
            const uint64_t rec_ws = (uint64_t)rt.dev.recommendedMaxWorkingSetSize;
            const uint64_t pe_budget = (rec_ws > 0ULL) ? ((rec_ws / 4ULL) * 3ULL) : UINT64_MAX;
            if (a_mod_b > (__uint128_t)max_buf || b_mod_b > (__uint128_t)max_buf ||
                total_pe > (__uint128_t)pe_budget) {
                can_preencode = false;
            }
        }
    }

    @autoreleasepool {
        if (!ozaki_mtl_alloc_shared(rt.dev, lease.buf_A_re, sizeof(double), {M, K}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_A_im, sizeof(double), {M, K}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_Q_re, sizeof(double), {M, N}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_Q_im, sizeof(double), {M, N}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_status, sizeof(uint32_t), {4}, ws_4m)) {
            return -2;
        }
        if (!pb) {
            if (!ozaki_mtl_alloc_shared(rt.dev, lease.buf_B_re, sizeof(double), {K, N}, ws_4m) ||
                !ozaki_mtl_alloc_shared(rt.dev, lease.buf_B_im, sizeof(double), {K, N}, ws_4m)) {
                return -2;
            }
        }

        id<MTLBuffer> nocopy_A = ozaki_mtl_wrap_nocopy_buffer(rt.dev, A_host, a_span_bytes);
        id<MTLBuffer> buf_A = nocopy_A;
        uint32_t a_in_row = layout.a_vec_stride;
        uint32_t a_in_col = layout.a_elem_stride;
        if (!buf_A) {
            if (!ozaki_mtl_alloc_shared(rt.dev, lease.buf_A_z, sizeof(ozaki_complex64_t), {M, K}, ws_4m)) {
                return -2;
            }
            buf_A = lease.buf_A_z;
            z_pack_strided_to_tight(A_host, layout.a_phys_outer, layout.a_phys_inner, lda,
                                    static_cast<ozaki_complex64_t *>(buf_A.contents));
            a_in_row = layout.a_k_contig ? (uint32_t)K : 1u;
            a_in_col = layout.a_k_contig ? 1u : (uint32_t)M;
            packed_a = 1;
        }

        id<MTLBuffer> nocopy_B = nil;
        id<MTLBuffer> buf_B = nil;
        uint32_t b_in_row = layout.b_elem_stride; /* stride along K */
        uint32_t b_in_col = layout.b_vec_stride;  /* stride along N */
        if (!pb) {
            if (B_mtl_override) {
                buf_B = B_mtl_override;
                b_in_row = layout.b_k_contig ? 1u : (uint32_t)N;
                b_in_col = layout.b_k_contig ? (uint32_t)K : 1u;
            } else {
                nocopy_B = ozaki_mtl_wrap_nocopy_buffer(rt.dev, B_host, b_span_bytes);
                if (nocopy_B) {
                    buf_B = nocopy_B;
                } else {
                    if (!ozaki_mtl_alloc_shared(rt.dev, lease.buf_B_z, sizeof(ozaki_complex64_t), {K, N}, ws_4m)) {
                        return -2;
                    }
                    buf_B = lease.buf_B_z;
                    z_pack_strided_to_tight(B_host, layout.b_phys_outer, layout.b_phys_inner, ldb,
                                            static_cast<ozaki_complex64_t *>(buf_B.contents));
                    b_in_row = layout.b_k_contig ? 1u : (uint32_t)N;
                    b_in_col = layout.b_k_contig ? (uint32_t)K : 1u;
                    packed_b = 1;
                }
            }
        }

        id<MTLBuffer> nocopy_C = ozaki_mtl_wrap_nocopy_buffer(rt.dev, C_host, c_span_bytes);
        id<MTLBuffer> buf_C = nocopy_C;
        uint32_t c_gpu_row = layout.c_row_stride;
        uint32_t c_gpu_col = layout.c_col_stride;
        bool c_staged = false;
        if (!buf_C) {
            if (!ozaki_mtl_alloc_shared(rt.dev, lease.buf_C_z, sizeof(ozaki_complex64_t), {M, N}, ws_4m)) {
                return -2;
            }
            buf_C = lease.buf_C_z;
            c_gpu_row = layout.c_row_major ? (uint32_t)N : 1u;
            c_gpu_col = layout.c_row_major ? 1u : (uint32_t)M;
            c_staged = true;
            packed_c = 1;
            if (!beta_zero) {
                z_pack_strided_to_tight(C_host, layout.c_phys_outer, layout.c_phys_inner, ldc,
                                        static_cast<ozaki_complex64_t *>(buf_C.contents));
            }
        }

        /* Single concurrent GPU pass: deinterleave A (+ B if !pb; transposed [N, K] RowMajor
         * when pre-encoding so B_re^T / B_im^T hit 1-pass direct RowMajor encode!) + check C0. */
        auto *status_ptr = static_cast<uint32_t *>(lease.buf_status.contents);
        status_ptr[0] = 0u;
        status_ptr[1] = 0u;
        {
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : nil;
            if (!enc) return -3;
            const ozaki_mtl_z4m_deint_params_t pa = {
                (uint32_t)M, (uint32_t)K, a_in_row, a_in_col,
                layout.conj_a ? 1u : 0u, 1u, 2u, 0u};
            bool ok = z_encode_4m_deint_enc(st, enc, buf_A, lease.buf_A_re, lease.buf_A_im,
                                            lease.buf_status, pa);
            if (ok && !pb) {
                const ozaki_mtl_z4m_deint_params_t pb_p = can_preencode
                    ? ozaki_mtl_z4m_deint_params_t{
                        (uint32_t)N, (uint32_t)K, b_in_col, b_in_row,
                        layout.conj_b ? 1u : 0u, 4u, 8u, 0u}
                    : ozaki_mtl_z4m_deint_params_t{
                        (uint32_t)K, (uint32_t)N, b_in_row, b_in_col,
                        layout.conj_b ? 1u : 0u, 4u, 8u, 0u};
                ok = z_encode_4m_deint_enc(st, enc, buf_B, lease.buf_B_re, lease.buf_B_im,
                                           lease.buf_status, pb_p);
            }
            if (ok && !beta_zero) {
                ok = z_encode_finite_check_enc(st, enc, buf_C, lease.buf_status,
                                               (uint32_t)M, (uint32_t)N, c_gpu_row, c_gpu_col);
            }
            [enc endEncoding];
            if (!ok) return -3;
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;
        }
        if ((status_ptr[0] & OZ_ZFLAG_NONFINITE) != 0u) {
            return kZgemmNonFinite;
        }

        const uint32_t nz_mask = status_ptr[1];
        const bool has_ar = (nz_mask & 1u) != 0u;
        const bool has_ai = (nz_mask & 2u) != 0u;
        const bool has_br = pb ? pb->b_has_re : ((nz_mask & 4u) != 0u);
        const bool has_bi = pb ? pb->b_has_im : ((nz_mask & 8u) != 0u);

        ozaki_metal_gemm_options_t dopt;
        ozaki_metal_gemm_options_init(&dopt);
        dopt.s = s;
        dopt.scale_mode = (int)ro.scale_mode;
        dopt.crt_mode = (int)ro.crt_mode;
        dopt.backend = OZAKI_BACKEND_METAL;
        dopt.tile_swizzle_log2 = ro.tile_swizzle_log2;
        dopt.collect_timeline = OZAKI_METAL_TIMELINE_OFF;

        const ozaki_metal_prepared_b_t *pb_re = pb ? pb->pb_re : nullptr;
        const ozaki_metal_prepared_b_t *pb_im = pb ? pb->pb_im : nullptr;

        const bool need_rr = has_ar && has_br;
        const bool need_ii = has_ai && has_bi;
        const bool need_ri = has_ar && has_bi;
        const bool need_ir = has_ai && has_br;
        if ((need_rr && need_ii) || (need_ri && need_ir)) {
            if (!ozaki_mtl_alloc_shared(rt.dev, lease.buf_T, sizeof(double), {M, N}, ws_4m)) {
                return -2;
            }
        }

        int rc = 0;
        uint32_t q_zero_flags = 0u;

        if (can_preencode && (need_rr || need_ii || need_ri || need_ir)) {
            /* Wave 4: Encode each needed operand ONCE (A_re, A_im, and B_re^T, B_im^T if !pb)
             * and reuse the INT8 planes across all 4 (or pruned 1-2) sub-DGEMMs! */
            const bool need_a_re = need_rr || need_ri;
            const bool need_a_im = need_ii || need_ir;
            const bool need_b_re = need_rr || need_ir;
            const bool need_b_im = need_ii || need_ri;

            int enc_m_pad = m_pad_pe, enc_n_pad = n_pad_pe, enc_k_pad = k_pad_pe;
            id<MTLBuffer> b_re_mod = nil, b_re_nu = nil;
            id<MTLBuffer> b_im_mod = nil, b_im_nu = nil;

            auto encode_one = [&](int rows, id<MTLBuffer> src_buf, int is_b,
                                  id<MTLBuffer> __strong &mod_buf, id<MTLBuffer> __strong &sh_buf,
                                  int &out_rpad) -> int {
                uint32_t hv = 0u;
                int rpad = 0, kpad = 0;
                int erc = ozaki_metal_encode_operand_buf(
                    ctx, rows, K, {src_buf, 0, K}, s, OZAKI_SCALE_FAST, is_b,
                    &mod_buf, &sh_buf, &rpad, &kpad, &hv);
                preenc_host_vecs += hv;
                if (erc == 1) return kZgemmNonFinite;
                if (erc != 0) return erc;
                out_rpad = rpad;
                enc_k_pad = kpad;
                ws_4m += (uint64_t)s * (uint64_t)rpad * (uint64_t)kpad +
                         (uint64_t)rows * sizeof(int32_t);
                return 0;
            };

            if (rc == 0 && need_a_re) {
                rc = encode_one(M, lease.buf_A_re, 0, lease.buf_A_re_mod, lease.buf_mu_re, enc_m_pad);
            }
            if (rc == 0 && need_a_im) {
                rc = encode_one(M, lease.buf_A_im, 0, lease.buf_A_im_mod, lease.buf_mu_im, enc_m_pad);
            }
            if (rc == 0 && need_b_re) {
                if (pb_re) {
                    int pb_np = 0, pb_kp = 0, pb_s = 0;
                    if (ozaki_metal_prepared_b_get_encoded(
                            pb_re, &b_re_mod, &b_re_nu, &pb_np, &pb_kp, &pb_s) != 0 ||
                        pb_s != s || pb_kp != enc_k_pad) {
                        rc = -1;
                    } else {
                        enc_n_pad = pb_np;
                    }
                } else {
                    rc = encode_one(N, lease.buf_B_re, 1, lease.buf_B_re_mod, lease.buf_nu_re, enc_n_pad);
                    b_re_mod = lease.buf_B_re_mod;
                    b_re_nu  = lease.buf_nu_re;
                }
            }
            if (rc == 0 && need_b_im) {
                if (pb_im) {
                    int pb_np = 0, pb_kp = 0, pb_s = 0;
                    if (ozaki_metal_prepared_b_get_encoded(
                            pb_im, &b_im_mod, &b_im_nu, &pb_np, &pb_kp, &pb_s) != 0 ||
                        pb_s != s || pb_kp != enc_k_pad) {
                        rc = -1;
                    } else {
                        enc_n_pad = pb_np;
                    }
                } else {
                    rc = encode_one(N, lease.buf_B_im, 1, lease.buf_B_im_mod, lease.buf_nu_im, enc_n_pad);
                    b_im_mod = lease.buf_B_im_mod;
                    b_im_nu  = lease.buf_nu_im;
                }
            }

            auto run_preenc_sub = [&](double a_sc,
                                      id<MTLBuffer> a_mod, id<MTLBuffer> mu_buf,
                                      id<MTLBuffer> b_mod, id<MTLBuffer> nu_buf,
                                      id<MTLBuffer> dst_buf,
                                      ozaki_metal_gemm_info_t *info_slot) -> int {
                ++ran_sub_count;
                const int sub_rc = ozaki_metal_dgemm_preencoded_sync(
                    ctx, M, N, K, enc_m_pad, enc_n_pad, enc_k_pad, s,
                    a_sc, a_mod, mu_buf, b_mod, nu_buf,
                    0.0, {dst_buf, 0, N}, &dopt, info_slot);
                return (sub_rc == 1) ? kZgemmNonFinite : sub_rc;
            };

            /* Q_im = (+1)*(A_re @ B_im) + (+1)*(A_im @ B_re).
             * Overlap cb_add (Q_im += T) with Sub2 (A_re @ B_re -> Q_re) on the same queue:
             * Sub2 touches only (A_re_mod, B_re_mod, Q_re) — 100% disjoint from (Q_im, T)! */
            id<MTLCommandBuffer> pending_cb_add = nil;
            auto drain_cb_add = [&]() -> bool {
                if (!pending_cb_add) return true;
                [pending_cb_add waitUntilCompleted];
                const bool ok = (pending_cb_add.status == MTLCommandBufferStatusCompleted);
                pending_cb_add = nil;
                return ok;
            };

            if (rc == 0) {
                if (need_ri && need_ir) {
                    rc = run_preenc_sub(1.0, lease.buf_A_re_mod, lease.buf_mu_re,
                                        b_im_mod, b_im_nu, lease.buf_Q_im, &dinfo[2]);
                    if (rc == 0) {
                        rc = run_preenc_sub(1.0, lease.buf_A_im_mod, lease.buf_mu_im,
                                            b_re_mod, b_re_nu, lease.buf_T, &dinfo[3]);
                    }
                    if (rc == 0) {
                        id<MTLCommandBuffer> cb_add = [rt.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc_add = cb_add ? [cb_add computeCommandEncoder] : nil;
                        if (!enc_add || !z_encode_4m_add_inplace_enc(st, enc_add, lease.buf_Q_im, lease.buf_T, (uint64_t)mn)) {
                            if (enc_add) [enc_add endEncoding];
                            return -3;
                        }
                        [enc_add endEncoding];
                        [cb_add commit];
                        pending_cb_add = cb_add;
                        if (!need_rr && !drain_cb_add()) return -3;
                    }
                } else if (need_ri) {
                    rc = run_preenc_sub(1.0, lease.buf_A_re_mod, lease.buf_mu_re,
                                        b_im_mod, b_im_nu, lease.buf_Q_im, &dinfo[2]);
                } else if (need_ir) {
                    rc = run_preenc_sub(1.0, lease.buf_A_im_mod, lease.buf_mu_im,
                                        b_re_mod, b_re_nu, lease.buf_Q_im, &dinfo[3]);
                } else {
                    q_zero_flags |= 2u;
                }
            }

            /* Q_re = (+1)*(A_re @ B_re) + (-1)*(A_im @ B_im)
             * Sub1 uses alpha=-1.0, beta=0.0 -> zero-spill const_vec4_ep_pow2 CRT & exact signed-zero! */
            if (rc == 0) {
                if (need_rr && need_ii) {
                    rc = run_preenc_sub(1.0, lease.buf_A_re_mod, lease.buf_mu_re,
                                        b_re_mod, b_re_nu, lease.buf_Q_re, &dinfo[0]);
                    if (!drain_cb_add()) {
                        if (rc == 0) rc = -3;
                    }
                    if (rc == 0) {
                        rc = run_preenc_sub(-1.0, lease.buf_A_im_mod, lease.buf_mu_im,
                                            b_im_mod, b_im_nu, lease.buf_T, &dinfo[1]);
                    }
                    q_zero_flags |= 4u; /* add buf_T to Q_re inside z4m_complex_epilogue_u2 */
                } else if (need_rr) {
                    rc = run_preenc_sub(1.0, lease.buf_A_re_mod, lease.buf_mu_re,
                                        b_re_mod, b_re_nu, lease.buf_Q_re, &dinfo[0]);
                    if (!drain_cb_add() && rc == 0) rc = -3;
                } else if (need_ii) {
                    rc = run_preenc_sub(-1.0, lease.buf_A_im_mod, lease.buf_mu_im,
                                        b_im_mod, b_im_nu, lease.buf_Q_re, &dinfo[1]);
                } else {
                    q_zero_flags |= 1u;
                }
            }
            if (!drain_cb_add() && rc == 0) rc = -3;

            b_re_mod = nil; b_re_nu = nil;
            b_im_mod = nil; b_im_nu = nil;
        } else {
            /* Fallback path (ACCU scale mode, huge uncached shapes, or all-zero operands) */
            auto run_sub_dgemm_a1_b0 = [&](
                id<MTLBuffer> a_buf, id<MTLBuffer> b_buf,
                const ozaki_metal_prepared_b_t *B_pb,
                id<MTLBuffer> dst_buf, ozaki_metal_gemm_info_t *info_slot) -> int {
                ++ran_sub_count;
                if (B_pb) {
                    return ozaki_metal_dgemm_prepared_b(
                        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, M, N, K,
                        1.0, static_cast<const double *>(a_buf.contents), K,
                        B_pb, 0.0, static_cast<double *>(dst_buf.contents), N, &dopt, info_slot);
                }
                const ozaki_metal_buf_view av = {a_buf, 0, K};
                const ozaki_metal_buf_view bv = {b_buf, 0, N};
                const ozaki_metal_buf_view dv = {dst_buf, 0, N};
                return ozaki_metal_dgemm_blas_buffers_sync(
                    ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                    1.0, av, bv, 0.0, dv, &dopt, info_slot);
            };

            if (need_ri && need_ir) {
                rc = run_sub_dgemm_a1_b0(lease.buf_A_re, lease.buf_B_im, pb_im, lease.buf_Q_im, &dinfo[2]);
                if (rc == 0) {
                    rc = run_sub_dgemm_a1_b0(lease.buf_A_im, lease.buf_B_re, pb_re, lease.buf_T, &dinfo[3]);
                }
            } else if (need_ri) {
                rc = run_sub_dgemm_a1_b0(lease.buf_A_re, lease.buf_B_im, pb_im, lease.buf_Q_im, &dinfo[2]);
            } else if (need_ir) {
                rc = run_sub_dgemm_a1_b0(lease.buf_A_im, lease.buf_B_re, pb_re, lease.buf_Q_im, &dinfo[3]);
            } else {
                q_zero_flags |= 2u;
            }

            /* Overlap cb_mid (Q_im += T || negate(A_im)) with Sub2 (A_re @ B_re -> Q_re):
             * Sub2 touches only (A_re, B_re, Q_re), hiding cb_mid behind Sub2's CPU scale + GPU encode! */
            id<MTLCommandBuffer> pending_cb_mid = nil;
            auto drain_cb_mid = [&]() -> bool {
                if (!pending_cb_mid) return true;
                [pending_cb_mid waitUntilCompleted];
                const bool ok = (pending_cb_mid.status == MTLCommandBufferStatusCompleted);
                pending_cb_mid = nil;
                return ok;
            };

            if (rc == 0 && ((need_ri && need_ir) || need_ii)) {
                id<MTLCommandBuffer> cb_mid = [rt.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc_mid =
                    cb_mid ? [cb_mid computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : nil;
                if (!enc_mid) return -3;
                bool ok_mid = true;
                if (need_ri && need_ir) {
                    ok_mid = z_encode_4m_add_inplace_enc(st, enc_mid, lease.buf_Q_im, lease.buf_T, (uint64_t)mn);
                }
                if (ok_mid && need_ii) {
                    ok_mid = z_encode_4m_negate_inplace_enc(st, enc_mid, lease.buf_A_im, (uint64_t)mk);
                }
                [enc_mid endEncoding];
                if (!ok_mid) return -3;
                [cb_mid commit];
                pending_cb_mid = cb_mid;
                if (!need_rr && !drain_cb_mid()) return -3;
            }

            if (rc == 0) {
                if (need_rr && need_ii) {
                    rc = run_sub_dgemm_a1_b0(lease.buf_A_re, lease.buf_B_re, pb_re, lease.buf_Q_re, &dinfo[0]);
                    if (!drain_cb_mid() && rc == 0) rc = -3;
                    if (rc == 0) {
                        rc = run_sub_dgemm_a1_b0(lease.buf_A_im, lease.buf_B_im, pb_im, lease.buf_T, &dinfo[1]);
                    }
                    q_zero_flags |= 4u;
                } else if (need_rr) {
                    rc = run_sub_dgemm_a1_b0(lease.buf_A_re, lease.buf_B_re, pb_re, lease.buf_Q_re, &dinfo[0]);
                    if (!drain_cb_mid() && rc == 0) rc = -3;
                } else if (need_ii) {
                    rc = run_sub_dgemm_a1_b0(lease.buf_A_im, lease.buf_B_im, pb_im, lease.buf_Q_re, &dinfo[1]);
                } else {
                    q_zero_flags |= 1u;
                }
            }
            if (!drain_cb_mid() && rc == 0) rc = -3;
        }
        if (rc != 0) return rc;

        /* GPU complex epilogue: C = alpha * Q + beta * C */
        {
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            if (!cb || !z_encode_4m_epilogue_cb(st, cb, lease.buf_Q_re, lease.buf_Q_im,
                                                ((q_zero_flags & 4u) != 0u) ? lease.buf_T : lease.buf_Q_re,
                                                buf_C, M, N, c_gpu_row, c_gpu_col, alpha, beta, q_zero_flags)) {
                return -3;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;
        }

        if (c_staged) {
            z_unpack_tight_to_strided(static_cast<const ozaki_complex64_t *>(buf_C.contents),
                                      layout.c_phys_outer, layout.c_phys_inner, C_host, ldc);
        }
        nocopy_A = nil;
        nocopy_B = nil;
        nocopy_C = nil;
    }

    if (out_info) {
        double gpu_ms = 0.0;
        double wall_ms = 0.0;
        uint64_t peak_ws = ws_4m;
        uint32_t host_vecs = preenc_host_vecs;
        bool all_ts = (ran_sub_count > 0);
        int first_slot = -1;
        uint64_t last_resv = 0;
        for (int i = 0; i < 4; ++i) {
            if (dinfo[i].actual_backend != 0) {
                if (first_slot < 0) first_slot = i;
                gpu_ms += dinfo[i].profile.gemm_gpu_ms;
                wall_ms += dinfo[i].profile.gemm_wall_ms;
                all_ts &= (dinfo[i].profile.gpu_timestamps_available != 0);
                host_vecs += dinfo[i].profile.fast_host_vectors;
                if (dinfo[i].profile.workspace_bytes > 0) {
                    peak_ws = std::max(peak_ws, dinfo[i].profile.workspace_bytes);
                }
                last_resv = dinfo[i].profile.workspace_reserved_bytes;
            }
        }
        const int ref_slot = (first_slot >= 0) ? first_slot : 0;
        out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start_ns) * 1e-6;
        out_info->profile.gemm_gpu_ms = all_ts ? gpu_ms : 0.0;
        out_info->profile.gemm_gpu_sum_ms = all_ts ? gpu_ms : 0.0;
        out_info->profile.gemm_wall_ms = wall_ms;
        out_info->profile.gpu_timestamps_available = all_ts ? 1 : 0;
        out_info->profile.gpu_timeline_comparable = 0;
        out_info->profile.effective_k_block = dinfo[ref_slot].profile.effective_k_block;
        out_info->profile.k_block_count = dinfo[ref_slot].profile.k_block_count;
        out_info->profile.actual_scale_backend =
            (first_slot >= 0) ? dinfo[ref_slot].profile.actual_scale_backend : OZAKI_METAL_GPU;
        out_info->profile.actual_encode_backend =
            (first_slot >= 0) ? dinfo[ref_slot].profile.actual_encode_backend : OZAKI_METAL_GPU;
        out_info->profile.actual_crt_backend =
            (first_slot >= 0) ? dinfo[ref_slot].profile.actual_crt_backend : OZAKI_METAL_GPU;
        out_info->profile.actual_crt_mode =
            (first_slot >= 0) ? dinfo[ref_slot].profile.actual_crt_mode : (int)ro.crt_mode;
        out_info->profile.panel_rows = M;
        out_info->profile.panel_count = (ran_sub_count > 0) ? ran_sub_count : 1;
        out_info->profile.slot_count = 1;
        out_info->profile.tile_m = dinfo[ref_slot].profile.tile_m;
        out_info->profile.tile_n = dinfo[ref_slot].profile.tile_n;
        out_info->profile.tile_simdgroups = dinfo[ref_slot].profile.tile_simdgroups;
        out_info->profile.workspace_bytes = peak_ws;
        out_info->profile.workspace_reserved_bytes = last_resv;
        out_info->profile.fast_host_vectors = host_vecs;
        out_info->actual_backend = OZAKI_BACKEND_METAL;
        out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        out_info->actual_s = s;
        out_info->actual_zgemm_algo = OZAKI_ZGEMM_ALGO_4M;
        out_info->fell_back_nonfinite = 0;
        out_info->fell_back_imbalance = fell_back_imbalance ? 1 : 0;
        out_info->packed_a = packed_a;
        out_info->packed_b = pb ? 0 : packed_b;
        out_info->packed_c = packed_c;
        out_info->pad0 = 0;
    }
    return 0;
}

/* ============================================================================
 * Public API: ozaki_metal_zgemm_blas
 * ============================================================================ */

static int z_handle_alpha_zero_or_k_zero(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, ozaki_complex64_t beta,
    ozaki_complex64_t *C, int ldc,
    const ZBlasLayout &layout,
    const ResolvedZgemmOptions &ro,
    uint64_t start_ns,
    ozaki_metal_zgemm_info_t *out_info) {
    const bool is_auto = (ro.requested_backend == OZAKI_BACKEND_AUTO);
    const bool is_explicit_metal = (ro.requested_backend == OZAKI_BACKEND_METAL);
    const bool beta_zero = (beta.re == 0.0 && beta.im == 0.0);
    bool has_nonfinite = false;

    if (is_explicit_metal || is_auto) {
        has_nonfinite = !std::isfinite(alpha.re) || !std::isfinite(alpha.im) ||
                        !std::isfinite(beta.re) || !std::isfinite(beta.im) ||
                        (!beta_zero &&
                         !z_all_finite_strided(M, N, C, layout.c_row_stride, layout.c_col_stride));
        if (is_explicit_metal && has_nonfinite) {
            return -1;
        }
    }

    int run_backend = OZAKI_BACKEND_CPU_NEON;
    if (ro.requested_backend == OZAKI_BACKEND_ACCELERATE ||
        ro.requested_backend == OZAKI_BACKEND_OPENBLAS) {
        run_backend = ro.requested_backend;
    } else if (is_auto) {
        run_backend = ro.cpu_fallback_backend;
        if (!z_explicit_backend_available(run_backend)) return -1;
    }

    const int rc = z_run_cpu_backend(
        run_backend, order, trans_a, trans_b, M, N, K,
        alpha, nullptr, 1, nullptr, 1, beta, C, ldc);
    if (rc != 0) return rc;

    if (out_info) {
        out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start_ns) * 1e-6;
        out_info->actual_backend = run_backend;
        out_info->precision_semantics = OZAKI_PRECISION_NATIVE_FP64;
        out_info->actual_s = 0;
        out_info->actual_zgemm_algo = 0;
        out_info->fell_back_nonfinite = (is_auto && has_nonfinite) ? 1 : 0;
        out_info->fell_back_imbalance = 0;
    }
    return 0;
}

int ozaki_metal_zgemm_blas_budgeted(
    ozaki_metal_ctx_t *ctx,
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    const ozaki_metal_zgemm_options_t *options,
    uint64_t ws_budget_bytes,
    ozaki_metal_zgemm_info_t *out_info) {
    const uint64_t start_ns = ozaki_mtl_now_ns();
    z_init_info(out_info);
    if (!ctx) return -1;
    const OzakiBudgetedDelegationGuard budget_guard(ctx, ws_budget_bytes < UINT64_MAX);

    const bool ab_needed = !(alpha.re == 0.0 && alpha.im == 0.0) && (K > 0);
    ZBlasLayout layout = {};
    ResolvedZgemmOptions ro = {};
    if (!z_compute_layout(order, trans_a, trans_b, M, N, K, lda, ldb, ldc, ab_needed, layout) ||
        !z_resolve_options(options, ro)) {
        return -1;
    }
    if (!z_explicit_backend_available(ro.requested_backend)) {
        return -1;
    }

    if (M == 0 || N == 0) {
        if (out_info) {
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start_ns) * 1e-6;
            out_info->actual_backend = OZAKI_BACKEND_CPU_NEON;
            out_info->precision_semantics = OZAKI_PRECISION_NONE;
            out_info->actual_s = 0;
            out_info->actual_zgemm_algo = 0;
        }
        return 0;
    }

    size_t c_span_bytes = 0;
    if (!C || !z_matrix_span_bytes(layout.c_phys_outer, layout.c_phys_inner, ldc, &c_span_bytes)) {
        return -1;
    }

    if ((alpha.re == 0.0 && alpha.im == 0.0) || K == 0) {
        return z_handle_alpha_zero_or_k_zero(
            order, trans_a, trans_b, M, N, K, alpha, beta, C, ldc, layout, ro, start_ns, out_info);
    }

    size_t a_span_bytes = 0;
    size_t b_span_bytes = 0;
    if (!A || !B ||
        !z_matrix_span_bytes(layout.a_phys_outer, layout.a_phys_inner, lda, &a_span_bytes) ||
        !z_matrix_span_bytes(layout.b_phys_outer, layout.b_phys_inner, ldb, &b_span_bytes)) {
        return -1;
    }
    if (z_matrices_overlap_strided(C, layout.c_phys_outer, layout.c_phys_inner, ldc, c_span_bytes,
                                   A, layout.a_phys_outer, layout.a_phys_inner, lda, a_span_bytes) ||
        z_matrices_overlap_strided(C, layout.c_phys_outer, layout.c_phys_inner, ldc, c_span_bytes,
                                   B, layout.b_phys_outer, layout.b_phys_inner, ldb, b_span_bytes)) {
        return -1;
    }

    const int supports_apple10 = ozaki_metal_supports_apple10(ctx);
    bool fell_back_nonfinite = false;
    const int target_backend = z_decide_target_backend(
        supports_apple10, ro, M, N, K, alpha, beta, fell_back_nonfinite);
    const bool is_auto = (ro.requested_backend == OZAKI_BACKEND_AUTO);

    if (ws_budget_bytes < UINT64_MAX) {
        ozaki_metal_trim_gemm_workspace_internal(ctx);
        ozaki_metal_zgemm_trim_workspace_internal(ctx);
    }

    if (target_backend == OZAKI_BACKEND_METAL) {
        int rc = 0;
        const bool try_2m = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) ||
                            (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO && ro.s_2m > 0);
        if (try_2m) {
            ozaki_metal_zgemm_runtime_t rt = {};
            ZgemmMetalState *st = z_ensure_state(ctx, rt);
            if (!st) return -3;

            rc = run_zgemm_2m_gpu(
                ctx, rt, st, layout, M, N, K,
                alpha, A, lda, a_span_bytes,
                B, ldb, b_span_bytes,
                nullptr, beta, C, ldc, c_span_bytes,
                ro, start_ns, out_info, ws_budget_bytes);
            if (rc == 0) return 0;
            if (rc == kZgemmImbalanced && ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) {
                z_init_info(out_info);
                rc = (ws_budget_bytes < UINT64_MAX) ? -2 : run_zgemm_4m_gpu(
                    ctx, layout, M, N, K, alpha, A, lda, a_span_bytes,
                    B, ldb, b_span_bytes, nil, nullptr, beta, C, ldc, c_span_bytes,
                    ro, true /* fell_back_imbalance */, start_ns, out_info);
                if (rc == 0) return 0;
            }
        } else {
            rc = (ws_budget_bytes < UINT64_MAX) ? -2 : run_zgemm_4m_gpu(
                ctx, layout, M, N, K, alpha, A, lda, a_span_bytes,
                B, ldb, b_span_bytes, nil, nullptr, beta, C, ldc, c_span_bytes,
                ro, false /* fell_back_imbalance */, start_ns, out_info);
            if (rc == 0) return 0;
        }

        z_init_info(out_info);
        if (rc != kZgemmNonFinite) {
            /* Never leak positive internal sentinels (e.g. kZgemmImbalanced) from public API. */
            return (rc < 0) ? rc : -1;
        }
        if (!is_auto) {
            return -1; /* Explicit METAL rejects non-finite without modifying C */
        }
        fell_back_nonfinite = true;
    }

    const int cpu_backend = (target_backend == OZAKI_BACKEND_METAL)
        ? ro.cpu_fallback_backend : target_backend;
    if (!z_explicit_backend_available(cpu_backend)) {
        return -1;
    }
    const int cpu_rc = z_run_cpu_backend(
        cpu_backend, order, trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    if (cpu_rc != 0) return cpu_rc;

    if (out_info) {
        out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start_ns) * 1e-6;
        out_info->actual_backend = cpu_backend;
        out_info->precision_semantics = OZAKI_PRECISION_NATIVE_FP64;
        out_info->actual_s = 0;
        out_info->actual_zgemm_algo = 0;
        out_info->fell_back_nonfinite = fell_back_nonfinite ? 1 : 0;
        out_info->fell_back_imbalance = 0;
    }
    return 0;
}

int ozaki_metal_zgemm_blas(
    ozaki_metal_ctx_t *ctx,
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_zgemm_info_t *out_info) {
    return ozaki_metal_zgemm_blas_budgeted(
        ctx, order, trans_a, trans_b, M, N, K,
        alpha, A, lda, B, ldb, beta, C, ldc,
        options, UINT64_MAX, out_info);
}

/* ============================================================================
 * Public API: Prepared-B Complex ZGEMM (prepare / execute / destroy)
 * ============================================================================ */

void ozaki_metal_prepared_b_zgemm_destroy(ozaki_metal_prepared_b_zgemm_t *pb) {
    if (!pb) return;
    @autoreleasepool {
        if (pb->pb_re) {
            ozaki_metal_prepared_b_destroy(pb->pb_re);
            pb->pb_re = nullptr;
        }
        if (pb->pb_im) {
            ozaki_metal_prepared_b_destroy(pb->pb_im);
            pb->pb_im = nullptr;
        }
        pb->buf_B_mod_2m = nil;
        pb->buf_nu_2m = nil;
        if (pb->b_z_tight_raw) {
            free(pb->b_z_tight_raw);
            pb->b_z_tight_raw = nullptr;
            pb->b_z_tight_alloc_bytes = 0;
        }
        delete pb;
    }
}

static bool z_alloc_and_copy_tight_b_raw(
    ozaki_metal_prepared_b_zgemm_t *pb, const ozaki_complex64_t *B, int ldb, size_t tight_bytes) {
    const size_t ps = ozaki_mtl_host_page_size();
    if (tight_bytes > SIZE_MAX - ps) return false;
    const size_t alloc_bytes = std::max(ps, ((tight_bytes + ps - 1u) / ps) * ps);
    void *raw = nullptr;
    if (posix_memalign(&raw, ps, alloc_bytes) != 0 || !raw) {
        return false;
    }
    auto *dst = static_cast<ozaki_complex64_t *>(raw);
    z_pack_strided_to_tight(B, pb->b_phys_outer, pb->b_phys_inner, ldb, dst);
    if (alloc_bytes > tight_bytes) {
        memset(static_cast<char *>(raw) + tight_bytes, 0, alloc_bytes - tight_bytes);
    }
    pb->b_z_tight_raw = dst;
    pb->b_z_tight_alloc_bytes = alloc_bytes;
    return true;
}

/* Lazily builds & caches 4M split real (pb_re, pb_im) from pb->b_z_tight_raw via GPU
 * deinterleave (zero-copy wrapped when <= maxBufferLength). Must NOT be called while
 * holding ZgemmMetalState::mutex.
 * Returns: 0 on success (pb->has_4m == true), 1 if non-finite B, <0 on error. */
static int z_build_prepared_b_4m(const ozaki_metal_prepared_b_zgemm_t *pb) {
    if (!pb || !pb->ctx) return -1;
    std::lock_guard<std::mutex> lock(pb->lazy_4m_mutex);
    if (pb->has_4m) return 0;
    if (pb->K == 0 || pb->N == 0) {
        pb->has_4m = true;
        return 0;
    }
    if (!pb->b_z_tight_raw) return -1;

    ozaki_metal_zgemm_runtime_t rt = {};
    ZgemmMetalState *st = z_ensure_state(pb->ctx, rt);
    if (!st) return -3;

    ozaki_metal_prepared_b_t *new_re = nullptr;
    ozaki_metal_prepared_b_t *new_im = nullptr;
    bool b_has_re = true, b_has_im = true;
    int rc = 0;

    {
        Z4mScratchLease lease(st,
            ozaki_mtl_profile_idle_plane_limit(ozaki_metal_resource_profile(pb->ctx)));
        uint64_t unused_ws = 0;
        @autoreleasepool {
            if (!ozaki_mtl_alloc_shared(rt.dev, lease.buf_B_re, sizeof(double), {pb->K, pb->N}, unused_ws) ||
                !ozaki_mtl_alloc_shared(rt.dev, lease.buf_B_im, sizeof(double), {pb->K, pb->N}, unused_ws) ||
                !ozaki_mtl_alloc_shared(rt.dev, lease.buf_status, sizeof(uint32_t), {4}, unused_ws)) {
                return -2;
            }
            id<MTLBuffer> nocopy_B = ozaki_mtl_wrap_nocopy_buffer(
                rt.dev, pb->b_z_tight_raw, pb->b_z_tight_alloc_bytes);
            id<MTLBuffer> b_src = nocopy_B;
            if (!b_src) {
                if (!ozaki_mtl_alloc_shared(rt.dev, lease.buf_B_z, sizeof(ozaki_complex64_t),
                                    {pb->K, pb->N}, unused_ws)) {
                    return -2;
                }
                b_src = lease.buf_B_z;
                memcpy(b_src.contents, pb->b_z_tight_raw,
                       (size_t)pb->K * (size_t)pb->N * sizeof(ozaki_complex64_t));
            }

            auto *status_ptr = static_cast<uint32_t *>(lease.buf_status.contents);
            status_ptr[0] = 0u;
            status_ptr[1] = 0u;

            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
            if (!enc) return -3;
            const ozaki_mtl_z4m_deint_params_t dp = {
                (uint32_t)pb->K, (uint32_t)pb->N,
                pb->b_tight_elem, pb->b_tight_vec,
                pb->conj_b ? 1u : 0u, 1u, 2u, 0u};
            const bool ok = z_encode_4m_deint_enc(st, enc, b_src,
                                                  lease.buf_B_re, lease.buf_B_im,
                                                  lease.buf_status, dp);
            [enc endEncoding];
            if (!ok) return -3;
            [cb commit];
            [cb waitUntilCompleted];
            b_src = nil;
            nocopy_B = nil;
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;

            if ((status_ptr[0] & OZ_ZFLAG_NONFINITE) != 0u) {
                return kZgemmNonFinite;
            }
            b_has_re = (status_ptr[1] & 1u) != 0u;
            b_has_im = (status_ptr[1] & 2u) != 0u;

            ozaki_metal_gemm_options_t dopt;
            ozaki_metal_gemm_options_init(&dopt);
            dopt.s = pb->s_4m;
            dopt.scale_mode = OZAKI_SCALE_FAST;
            dopt.crt_mode = pb->crt_mode;
            dopt.backend = OZAKI_BACKEND_METAL;

            rc = ozaki_metal_prepare_b_dgemm(
                pb->ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, pb->K, pb->N,
                static_cast<const double *>(lease.buf_B_re.contents), pb->N, &dopt, &new_re);
            if (rc == 0) {
                rc = ozaki_metal_prepare_b_dgemm(
                    pb->ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, pb->K, pb->N,
                    static_cast<const double *>(lease.buf_B_im.contents), pb->N, &dopt, &new_im);
            }
        }
    }

    if (rc != 0) {
        if (new_re) ozaki_metal_prepared_b_destroy(new_re);
        if (new_im) ozaki_metal_prepared_b_destroy(new_im);
        return rc;
    }
    pb->pb_re = new_re;
    pb->pb_im = new_im;
    pb->b_has_re = b_has_re;
    pb->b_has_im = b_has_im;
    pb->has_4m = true;
    return 0;
}

int ozaki_metal_prepare_b_zgemm(
    ozaki_metal_ctx_t *ctx,
    int order, int trans_b,
    int K, int N,
    const ozaki_complex64_t *B, int ldb,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_prepared_b_zgemm_t **out_pb) {
    if (!out_pb) return -1;
    *out_pb = nullptr;
    if (!ctx || K < 0 || N < 0) return -1;

    ZBlasLayout layout = {};
    ResolvedZgemmOptions ro = {};
    const int dummy_lda = (order == OZAKI_ROW_MAJOR) ? std::max(1, K) : 1;
    const int dummy_ldc = (order == OZAKI_ROW_MAJOR) ? std::max(1, N) : 1;
    const bool check_b = (K > 0 && N > 0);
    if (!z_compute_layout(order, OZAKI_NO_TRANS, trans_b, 1, N, K, dummy_lda, ldb, dummy_ldc, check_b, layout) ||
        !z_resolve_options(options, ro)) {
        return -1;
    }
    if (ro.scale_mode != OZAKI_SCALE_FAST) {
        return -1;
    }

    const bool want_2m = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) ||
                         (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO && ro.s_2m > 0);
    /* Under AUTO with 2M enabled, build 4M lazily on demand (cuts prepare_b latency & RSS in half). */
    const bool eager_4m = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_4M) ||
                          (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO && !want_2m);
    const bool allow_lazy_4m = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) || eager_4m;

    ozaki_metal_zgemm_runtime_t rt = {};
    ZgemmMetalState *st = z_ensure_state(ctx, rt);
    if (!st) return -3;

    auto *pb = new (std::nothrow) ozaki_metal_prepared_b_zgemm_t();
    if (!pb) return -2;

    pb->ctx = ctx;
    pb->order = order;
    pb->trans_b = trans_b;
    pb->K = K;
    pb->N = N;
    pb->req_algo = ro.zgemm_algo;
    pb->s_2m = ro.s_2m;
    pb->s_4m = ro.s_4m;
    pb->crt_mode = (int)ro.crt_mode;
    pb->tile_n = rt.tile_n;
    pb->b_phys_outer = layout.b_phys_outer;
    pb->b_phys_inner = layout.b_phys_inner;
    pb->b_tight_vec  = layout.b_k_contig ? (uint32_t)K : 1u;
    pb->b_tight_elem = layout.b_k_contig ? 1u : (uint32_t)N;
    pb->conj_b = layout.conj_b;
    pb->allow_lazy_4m = allow_lazy_4m;

    if (want_2m && ozaki_z2m_moduli_init(ro.s_2m, &pb->ztbl) != 0) {
        ozaki_metal_prepared_b_zgemm_destroy(pb);
        return -1;
    }

    if (K == 0 || N == 0) {
        pb->has_2m = want_2m;
        pb->has_4m = eager_4m || allow_lazy_4m;
        *out_pb = pb;
        return 0;
    }

    size_t b_span_bytes = 0;
    if (!B || !z_matrix_span_bytes(layout.b_phys_outer, layout.b_phys_inner, ldb, &b_span_bytes)) {
        ozaki_metal_prepared_b_zgemm_destroy(pb);
        return -1;
    }

    const int n_pad = ozaki_mtl_round_up_i(N, rt.tile_n);
    const int k_pad = ozaki_mtl_round_up_i(K, 32);
    if (n_pad <= 0 || k_pad <= 0 || (int64_t)n_pad * (int64_t)k_pad > INT32_MAX) {
        ozaki_metal_prepared_b_zgemm_destroy(pb);
        return -1;
    }
    pb->n_pad = n_pad;
    pb->k_pad = k_pad;

    size_t tight_bytes = 0;
    if (!ozaki_mtl_checked_size(rt.dev.maxBufferLength, sizeof(ozaki_complex64_t),
                        {layout.b_phys_outer, layout.b_phys_inner}, tight_bytes)) {
        ozaki_metal_prepared_b_zgemm_destroy(pb);
        return -2;
    }

    /* 1. Prepare 2M GPU-resident B_mod_2m + nu_2m + finiteness + exact max imbalance on GPU!
     * When caller's B is page-aligned (nocopy), launch GPU 2M encode directly from caller's B
     * and overlap the page-aligned host snapshot (posix_memalign + GCD memcpy) on CPU! */
    if (want_2m) {
        const int s = ro.s_2m;
        const int batch = 2 * s;
        size_t b_mod_bytes = 0, nu_bytes = 0;
        if (!ozaki_mtl_checked_size(rt.dev.maxBufferLength, 1, {batch, n_pad, k_pad}, b_mod_bytes) ||
            !ozaki_mtl_checked_size(rt.dev.maxBufferLength, sizeof(int32_t), {N}, nu_bytes)) {
            ozaki_metal_prepared_b_zgemm_destroy(pb);
            return -2;
        }

        const double log2_budget = ozaki_scaling_log2_budget(&pb->ztbl.crt_table);
        if (!std::isfinite(log2_budget)) {
            ozaki_metal_prepared_b_zgemm_destroy(pb);
            return -1;
        }

        ozaki_mtl_z2m_moduli_buf_t mbuf = {};
        z_fill_moduli_buf(pb->ztbl, mbuf);

        int rc2m = 0;
        {
            std::lock_guard<std::mutex> lock(st->mutex);
            if (st->async_in_flight) {
                rc2m = -1;
            } else @autoreleasepool {
                id<MTLBuffer> nocopy_caller_B = ozaki_mtl_wrap_nocopy_buffer(rt.dev, B, b_span_bytes);
                id<MTLBuffer> nocopy_tight_B = nil;
                id<MTLBuffer> b_gpu_src = nil;
                uint32_t src_vec = pb->b_tight_vec;
                uint32_t src_elem = pb->b_tight_elem;
                bool overlap_host_copy = false;

                if (nocopy_caller_B) {
                    b_gpu_src = nocopy_caller_B;
                    src_vec = layout.b_vec_stride;
                    src_elem = layout.b_elem_stride;
                    overlap_host_copy = true;
                } else {
                    if (!z_alloc_and_copy_tight_b_raw(pb, B, ldb, tight_bytes)) {
                        rc2m = -2;
                    } else {
                        nocopy_tight_B = ozaki_mtl_wrap_nocopy_buffer(
                            rt.dev, pb->b_z_tight_raw, pb->b_z_tight_alloc_bytes);
                        if (nocopy_tight_B) {
                            b_gpu_src = nocopy_tight_B;
                        } else {
                            uint64_t tmp_ws = 0;
                            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_B_z, sizeof(ozaki_complex64_t),
                                                {layout.b_phys_outer, layout.b_phys_inner}, tmp_ws)) {
                                rc2m = -2;
                            } else {
                                memcpy(st->buf_B_z.contents, pb->b_z_tight_raw, tight_bytes);
                                b_gpu_src = st->buf_B_z;
                            }
                        }
                    }
                }

                if (rc2m == 0) {
                    const size_t req_mod = std::max(b_mod_bytes, size_t{256});
                    const size_t req_nu = std::max(nu_bytes, size_t{256});
                    /* Reuse pre-faulted scratch buffer if size-matched (eliminates cold VM faults). */
                    if (st->buf_B_mod && st->buf_B_mod.length >= req_mod &&
                        st->buf_B_mod.length <= req_mod * 2u) {
                        pb->buf_B_mod_2m = st->buf_B_mod;
                        st->buf_B_mod = nil;
                    } else {
                        pb->buf_B_mod_2m = [rt.dev newBufferWithLength:req_mod
                                                              options:MTLResourceStorageModeShared];
                    }
                    if (st->buf_nu && st->buf_nu.length >= req_nu &&
                        st->buf_nu.length <= req_nu * 2u) {
                        pb->buf_nu_2m = st->buf_nu;
                        st->buf_nu = nil;
                    } else {
                        pb->buf_nu_2m = [rt.dev newBufferWithLength:req_nu
                                                           options:MTLResourceStorageModeShared];
                    }

                    uint64_t unused_ws = 0;
                    const bool use_col = (src_vec == 1u && src_elem > 1u && K >= 32);
                    uint32_t col_chunk_k = 0u, col_chunks = 0u, col_terms = 0u;
                    if (use_col) {
                        z_choose_col_chunks((uint32_t)K, col_chunk_k, col_chunks, col_terms);
                    }
                    if (!pb->buf_nu_2m || !pb->buf_B_mod_2m ||
                        !ozaki_mtl_alloc_shared(rt.dev, st->buf_scan_b, sizeof(ozaki_mtl_z2m_scale_stats_t), {N}, unused_ws) ||
                        !ozaki_mtl_alloc_shared(rt.dev, st->buf_status, sizeof(uint32_t), {4}, unused_ws) ||
                        (use_col && !ozaki_mtl_alloc_shared(rt.dev, st->buf_col_partials_b,
                                                    sizeof(ozaki_mtl_z2m_col_partial_t),
                                                    {(int)col_chunks, N}, unused_ws))) {
                        rc2m = -2;
                    } else {
                        const uint32_t tg_threads =
                            (st->pso_fused_256.maxTotalThreadsPerThreadgroup >= 256) ? 256u : 128u;
                        const uint32_t fused_terms = 2u * (((uint32_t)K + tg_threads - 1u) / tg_threads);
                        const uint32_t b_terms = use_col ? col_terms : fused_terms;

                        auto *status_ptr = static_cast<uint32_t *>(st->buf_status.contents);
                        status_ptr[0] = 0u;
                        status_ptr[1] = 0u;

                        ozaki_mtl_z2m_encode_params_t eb = {};
                        eb.rows = N; eb.cols = K; eb.rows_pad = n_pad; eb.cols_pad = k_pad;
                        eb.s = s; eb.conj_flag = layout.conj_b ? 1u : 0u;
                        eb.vec_stride = src_vec; eb.elem_stride = src_elem;
                        eb.imbalance_delta_bits = 0; eb.row_offset = 0u; eb.total_rows = (uint32_t)N;

                        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                        bool ok = (cb != nil);
                        if (ok && use_col) {
                            const ozaki_mtl_z2m_col_chunk_params_t ccb = {
                                (uint32_t)N, (uint32_t)K, src_vec, src_elem,
                                col_chunk_k, col_chunks, 0u, 0u};
                            ozaki_mtl_z2m_col_reduce_params_t crb = {};
                            z_fill_col_reduce_params((uint32_t)N, (uint32_t)K, col_chunks, col_terms,
                                                     -1 /* record max_delta */, log2_budget, crb);

                            id<MTLComputeCommandEncoder> e1 = [cb computeCommandEncoder];
                            ok = e1 && z_encode_col_chunked_enc(st, e1, b_gpu_src, st->buf_col_partials_b, ccb);
                            if (e1) [e1 endEncoding];

                            if (ok) {
                                id<MTLComputeCommandEncoder> e2 = [cb computeCommandEncoder];
                                ok = e2 && z_encode_col_reduce_enc(st, e2, st->buf_col_partials_b,
                                                                   pb->buf_nu_2m, st->buf_scan_b,
                                                                   st->buf_status, crb);
                                if (e2) [e2 endEncoding];
                            }
                            if (ok) {
                                id<MTLComputeCommandEncoder> e3 = [cb computeCommandEncoder];
                                ok = e3 && z_encode_operand_enc(st, e3, b_gpu_src, pb->buf_nu_2m,
                                                                pb->buf_B_mod_2m, mbuf, eb, st->buf_status);
                                if (e3) [e3 endEncoding];
                            }
                        } else if (ok) {
                            ozaki_mtl_z2m_fused_se_params_t fb = {};
                            z_fill_fused_se_params(N, K, n_pad, k_pad, s, layout.conj_b,
                                                   src_vec, src_elem,
                                                   -1 /* record max_delta */,
                                                   tg_threads, log2_budget, fb);
                            id<MTLComputeCommandEncoder> e1 = [cb computeCommandEncoder];
                            ok = e1 && z_encode_fused_se_enc(st, e1, b_gpu_src, pb->buf_nu_2m,
                                                             st->buf_scan_b, pb->buf_B_mod_2m, mbuf,
                                                             st->buf_status, fb, tg_threads);
                            if (e1) [e1 endEncoding];
                        }

                        if (!ok) {
                            rc2m = -3;
                        } else {
                            /* Commit GPU 2M encode asynchronously FIRST, then overlap host snapshot copy! */
                            [cb commit];
                            bool copy_ok = true;
                            if (overlap_host_copy) {
                                copy_ok = z_alloc_and_copy_tight_b_raw(pb, B, ldb, tight_bytes);
                            }
                            [cb waitUntilCompleted];
                            if (!copy_ok) {
                                rc2m = -2;
                            } else if (cb.status != MTLCommandBufferStatusCompleted) {
                                rc2m = -3;
                            } else if ((status_ptr[0] & OZ_ZFLAG_NONFINITE) != 0u) {
                                rc2m = -1; /* Non-finite B rejected */
                            } else {
                                pb->b_max_delta_bits = (status_ptr[1] == 0u) ? -1 : (int)(status_ptr[1] - 1u);
                                if ((status_ptr[0] & OZ_ZFLAG_AMBIGUOUS) != 0u) {
                                    (void)z_finish_fast_shifts_host_terms(
                                        (uint32_t)N, (uint32_t)K, pb->b_tight_vec, pb->b_tight_elem, b_terms,
                                        static_cast<const ozaki_mtl_z2m_scale_stats_t *>(st->buf_scan_b.contents),
                                        pb->b_z_tight_raw,
                                        log2_budget, static_cast<int32_t *>(pb->buf_nu_2m.contents));
                                    id<MTLCommandBuffer> cb2 = [rt.queue commandBuffer];
                                    id<MTLComputeCommandEncoder> enc2 = cb2 ? [cb2 computeCommandEncoder] : nil;
                                    if (!enc2 || !z_encode_operand_enc(st, enc2, b_gpu_src, pb->buf_nu_2m,
                                                                       pb->buf_B_mod_2m, mbuf, eb, nil)) {
                                        if (enc2) [enc2 endEncoding];
                                        rc2m = -3;
                                    } else {
                                        [enc2 endEncoding];
                                        [cb2 commit];
                                        [cb2 waitUntilCompleted];
                                        if (cb2.status != MTLCommandBufferStatusCompleted) rc2m = -3;
                                    }
                                }
                            }
                        }
                    }
                }
                b_gpu_src = nil;
                nocopy_tight_B = nil;
                nocopy_caller_B = nil;
            }
        }
        if (rc2m != 0) {
            ozaki_metal_prepared_b_zgemm_destroy(pb);
            return rc2m;
        }
        pb->has_2m = true;
    } else {
        if (!z_alloc_and_copy_tight_b_raw(pb, B, ldb, tight_bytes)) {
            ozaki_metal_prepared_b_zgemm_destroy(pb);
            return -2;
        }
    }

    /* 2. Eagerly build 4M ONLY when explicitly requested (4M or AUTO with s>22); AUTO+2M builds lazily! */
    if (eager_4m) {
        int rc4m = z_build_prepared_b_4m(pb);
        if (rc4m != 0) {
            ozaki_metal_prepared_b_zgemm_destroy(pb);
            return (rc4m == kZgemmNonFinite) ? -1 : rc4m;
        }
    }

    *out_pb = pb;
    return 0;
}

int ozaki_metal_zgemm_prepared_b(
    ozaki_metal_ctx_t *ctx,
    int order, int trans_a,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_metal_prepared_b_zgemm_t *pb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_zgemm_info_t *out_info) {
    const uint64_t start_ns = ozaki_mtl_now_ns();
    z_init_info(out_info);
    if (!ctx || !pb || pb->ctx != ctx || pb->order != order || pb->K != K || pb->N != N) {
        return -1;
    }

    const int ldb_tight = (pb->b_phys_inner > 0) ? pb->b_phys_inner : 1;
    const bool ab_needed = !(alpha.re == 0.0 && alpha.im == 0.0) && (K > 0);
    ZBlasLayout layout = {};
    ResolvedZgemmOptions ro = {};
    if (!z_compute_layout(order, trans_a, pb->trans_b, M, N, K, lda, ldb_tight, ldc, ab_needed, layout) ||
        !z_resolve_options(options, ro)) {
        return -1;
    }
    if (ro.scale_mode != OZAKI_SCALE_FAST) {
        return -1;
    }

    const bool can_have_4m = (pb->has_4m || pb->allow_lazy_4m);
    /* Verify requested algorithm and s match the prepared B handle */
    if (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) {
        if (!pb->has_2m || ro.s_2m != pb->s_2m) return -1;
    } else if (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_4M) {
        if (!can_have_4m || ro.s_4m != pb->s_4m) return -1;
    } else {
        /* OZAKI_ZGEMM_ALGO_AUTO */
        if (ro.s_2m > 0) {
            if (pb->has_2m && ro.s_2m != pb->s_2m) return -1;
            if (!pb->has_2m && (!can_have_4m || ro.s_4m != pb->s_4m)) return -1;
        } else {
            if (!can_have_4m || ro.s_4m != pb->s_4m) return -1;
        }
    }

    if (!z_explicit_backend_available(ro.requested_backend)) {
        return -1;
    }

    if (M == 0 || N == 0) {
        if (out_info) {
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start_ns) * 1e-6;
            out_info->actual_backend = OZAKI_BACKEND_CPU_NEON;
            out_info->precision_semantics = OZAKI_PRECISION_NONE;
            out_info->actual_s = 0;
            out_info->actual_zgemm_algo = 0;
        }
        return 0;
    }

    size_t c_span_bytes = 0;
    if (!C || !z_matrix_span_bytes(layout.c_phys_outer, layout.c_phys_inner, ldc, &c_span_bytes)) {
        return -1;
    }

    if ((alpha.re == 0.0 && alpha.im == 0.0) || K == 0) {
        return z_handle_alpha_zero_or_k_zero(
            order, trans_a, pb->trans_b, M, N, K, alpha, beta, C, ldc, layout, ro, start_ns, out_info);
    }

    size_t a_span_bytes = 0;
    if (!A || !z_matrix_span_bytes(layout.a_phys_outer, layout.a_phys_inner, lda, &a_span_bytes)) {
        return -1;
    }
    if (z_matrices_overlap_strided(C, layout.c_phys_outer, layout.c_phys_inner, ldc, c_span_bytes,
                                   A, layout.a_phys_outer, layout.a_phys_inner, lda, a_span_bytes)) {
        return -1;
    }

    const int supports_apple10 = ozaki_metal_supports_apple10(ctx);
    bool fell_back_nonfinite = false;
    const int target_backend = z_decide_target_backend(
        supports_apple10, ro, M, N, K, alpha, beta, fell_back_nonfinite);
    const bool is_auto = (ro.requested_backend == OZAKI_BACKEND_AUTO);

    if (target_backend == OZAKI_BACKEND_METAL) {
        int rc = 0;
        const bool can_use_2m =
            (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) ||
            (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO && ro.s_2m > 0 && pb->has_2m);
        const bool b_imbalanced_now =
            can_use_2m &&
            (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) &&
            (ro.imbalance_delta_bits > 0) &&
            (pb->b_max_delta_bits > ro.imbalance_delta_bits);

        auto run_4m_with_pb = [&](bool fell_imb) -> int {
            const ozaki_metal_prepared_b_zgemm_t *pb_4m = nullptr;
            if (can_have_4m && pb->s_4m == ro.s_4m) {
                int brc = z_build_prepared_b_4m(pb);
                if (brc != 0) return brc;
                pb_4m = pb;
            }
            const ozaki_complex64_t *b_host = pb_4m ? nullptr : pb->b_z_tight_raw;
            const size_t b_span = pb_4m ? 0u : pb->b_z_tight_alloc_bytes;
            return run_zgemm_4m_gpu(
                ctx, layout, M, N, K, alpha, A, lda, a_span_bytes,
                b_host, ldb_tight, b_span, nil, pb_4m, beta, C, ldc, c_span_bytes,
                ro, fell_imb, start_ns, out_info);
        };

        if (b_imbalanced_now) {
            rc = run_4m_with_pb(true /* fell_back_imbalance */);
            if (rc == 0) return 0;
        } else if (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_4M || !can_use_2m) {
            rc = run_4m_with_pb(false /* fell_back_imbalance */);
            if (rc == 0) return 0;
        } else {
            ozaki_metal_zgemm_runtime_t rt = {};
            ZgemmMetalState *st = z_ensure_state(ctx, rt);
            if (!st) return -3;

            rc = run_zgemm_2m_gpu(
                ctx, rt, st, layout, M, N, K,
                alpha, A, lda, a_span_bytes,
                nullptr, ldb_tight, 0,
                pb, beta, C, ldc, c_span_bytes,
                ro, start_ns, out_info);
            if (rc == 0) return 0;
            if (rc == kZgemmImbalanced && ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) {
                z_init_info(out_info);
                rc = run_4m_with_pb(true /* fell_back_imbalance */);
                if (rc == 0) return 0;
            }
        }

        z_init_info(out_info);
        if (rc != kZgemmNonFinite) {
            /* Never leak positive internal sentinels (e.g. kZgemmImbalanced) from public API. */
            return (rc < 0) ? rc : -1;
        }
        if (!is_auto) {
            return -1;
        }
        fell_back_nonfinite = true;
    }

    const int cpu_backend = (target_backend == OZAKI_BACKEND_METAL)
        ? ro.cpu_fallback_backend : target_backend;
    if (!z_explicit_backend_available(cpu_backend)) {
        return -1;
    }
    const auto *b_tight_ptr = pb->b_z_tight_raw;
    const int cpu_rc = z_run_cpu_backend(
        cpu_backend, order, trans_a, pb->trans_b, M, N, K,
        alpha, A, lda, b_tight_ptr, ldb_tight, beta, C, ldc);
    if (cpu_rc != 0) return cpu_rc;

    if (out_info) {
        out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start_ns) * 1e-6;
        out_info->actual_backend = cpu_backend;
        out_info->precision_semantics = OZAKI_PRECISION_NATIVE_FP64;
        out_info->actual_s = 0;
        out_info->actual_zgemm_algo = 0;
        out_info->fell_back_nonfinite = fell_back_nonfinite ? 1 : 0;
        out_info->fell_back_imbalance = 0;
    }
    return 0;
}

/* ============================================================================
 * Wave 1 Internal Complex Solver Primitives:
 *   - Pre-bound MTLBuffer ZGEMM (ozaki_metal_zgemm_blas_buffers_sync)
 *   - Native Lower-Triangular GPU ZHERK (ozaki_metal_zherk_buffers_sync)
 *   - Zero-Copy OzakiMetalZL21Lease (update_strip / update_rr / submit_right_async)
 * ============================================================================ */

static bool z_validate_buf_view(
    const ozaki_metal_buf_view &v, int phys_outer, int phys_inner, size_t *out_span = nullptr) {
    if (!v.buf || v.buf.storageMode != MTLStorageModeShared) return false;
    if ((v.byte_offset & 7u) != 0u) return false;
    size_t span = 0;
    if (!z_matrix_span_bytes(phys_outer, phys_inner, v.ld, &span)) return false;
    const size_t len = (size_t)v.buf.length;
    if (v.byte_offset > len || span > len - v.byte_offset) return false;
    if (out_span) *out_span = span;
    return true;
}

static inline const ozaki_complex64_t *z_buf_view_cptr(const ozaki_metal_buf_view &v) {
    return reinterpret_cast<const ozaki_complex64_t *>(
        static_cast<const char *>(v.buf.contents) + v.byte_offset);
}

static inline ozaki_complex64_t *z_buf_view_ptr(const ozaki_metal_buf_view &v) {
    return reinterpret_cast<ozaki_complex64_t *>(
        static_cast<char *>(v.buf.contents) + v.byte_offset);
}

static bool z_reset_crt_out_nf(ZgemmMetalState *st, id<MTLDevice> dev, uint64_t &ws) {
    if (!ozaki_mtl_alloc_shared(dev, st->buf_crt_out_nf, sizeof(uint32_t), {4}, ws)) {
        return false;
    }
    *static_cast<uint32_t *>(st->buf_crt_out_nf.contents) = 0u;
    return true;
}

static inline bool z_read_crt_out_nf(const ZgemmMetalState *st) {
    return st && st->buf_crt_out_nf &&
           (*static_cast<const uint32_t *>(st->buf_crt_out_nf.contents) != 0u);
}

static bool z_l21_encoding_matches(
    const OzakiMetalZL21Encoding &enc,
    const ozaki_metal_buf_view &L,
    uint32_t vec_stride, uint32_t elem_stride,
    int rows, int k, int rows_pad, int k_pad, int s,
    const ozaki_metal_zgemm_runtime_t &rt, int k_block, bool conj) {
    return enc.valid &&
           enc.source == L.buf &&
           enc.byte_offset == L.byte_offset &&
           enc.vec_stride == vec_stride &&
           enc.elem_stride == elem_stride &&
           enc.rows == rows &&
           enc.k == k &&
           enc.rows_pad == rows_pad &&
           enc.k_pad == k_pad &&
           enc.s == s &&
           enc.tile_m == rt.tile_m &&
           enc.tile_n == rt.tile_n &&
           enc.tile_sg == rt.tile_sg &&
           enc.k_block == k_block &&
           enc.conj == conj;
}

/* Pre-bound shared MTLBuffer 2M ZGEMM core. Must be called with st->mutex held. */
static int run_zgemm_2m_buffers_locked(
    const ozaki_metal_zgemm_runtime_t &rt,
    ZgemmMetalState *st,
    const ZBlasLayout &layout,
    int M, int N, int K,
    ozaki_complex64_t alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    ozaki_complex64_t beta, ozaki_metal_buf_view C,
    const ResolvedZgemmOptions &ro,
    const OzakiMetalZL21Encoding *reuse_b_enc,
    bool c_known_finite,
    bool *out_c_nonfinite,
    OzakiMetalZL21Encoding *out_b_enc,
    uint64_t start_ns,
    ozaki_metal_zgemm_info_t *out_info) {
    if (out_b_enc) *out_b_enc = {};
    if (st->async_in_flight) return -1;
    if (!std::isfinite(alpha.re) || !std::isfinite(alpha.im) ||
        !std::isfinite(beta.re) || !std::isfinite(beta.im)) {
        return kZgemmNonFinite;
    }

    const int s = ro.s_2m;
    if (s < 1 || s > OZAKI_Z2M_MAX_MODULI) return -1;

    ozaki_z2m_moduli_table_t ztbl = {};
    if (ozaki_z2m_moduli_init(s, &ztbl) != 0) return -1;
    const double log2_budget = ozaki_scaling_log2_budget(&ztbl.crt_table);
    if (!std::isfinite(log2_budget)) return -1;

    const int batch = 2 * s;
    const int n_pad = ozaki_mtl_round_up_i(N, rt.tile_n);
    const int k_pad = ozaki_mtl_round_up_i(K, 32);
    const int panel_rows = z_resolve_2m_panel_rows(rt.dev, M, N, K, batch, rt.tile_m, rt.tile_n);
    const int panel_rows_pad = ozaki_mtl_round_up_i(panel_rows, rt.tile_m);
    const int panel_count = 1 + (M - 1) / panel_rows;
    const int slot_count = (panel_count > 1) ? 2 : 1;
    const int k_block = z_resolve_safe_k_block(rt.max_safe_k_block);
    if (panel_rows_pad <= 0 || n_pad <= 0 || k_pad <= 0 ||
        (int64_t)panel_rows_pad * (int64_t)k_pad > INT32_MAX ||
        (int64_t)n_pad * (int64_t)k_pad > INT32_MAX) {
        return -1;
    }

    const bool beta_zero = (beta.re == 0.0 && beta.im == 0.0);
    const bool need_c_check = (!beta_zero && !c_known_finite);
    const int eff_imbalance = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) ? ro.imbalance_delta_bits : 0;
    const bool reuse_b = reuse_b_enc &&
        z_l21_encoding_matches(*reuse_b_enc, B, layout.b_vec_stride, layout.b_elem_stride,
                               N, K, n_pad, k_pad, s, rt, k_block, layout.conj_b);

    ozaki_mtl_z2m_moduli_buf_t mbuf = {};
    z_fill_moduli_buf(ztbl, mbuf);
    ozaki_mtl_z2m_crt_params_t crt_params = {};
    z_fill_crt_params(ztbl, panel_rows, N, crt_params);
    ozaki_mtl_z2m_epilogue_t ep = {};
    if (!z_fill_epilogue(alpha, beta, layout.c_row_stride, layout.c_col_stride, ep)) {
        return kZgemmNonFinite;
    }

    uint64_t workspace = 0;
    uint32_t fast_host_vectors = 0;
    bool all_panels_nf_tracked = (out_c_nonfinite != nullptr);

    @autoreleasepool {
        if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_mu, sizeof(int32_t), {M}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_scan_a, sizeof(ozaki_mtl_z2m_scale_stats_t), {M}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_moduli_2s, sizeof(uint32_t), {2 * OZAKI_MTL_Z2M_MAX_MODULI}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_status, sizeof(uint32_t), {4}, workspace)) {
            return -2;
        }
        if (out_c_nonfinite && !z_reset_crt_out_nf(st, rt.dev, workspace)) {
            return -2;
        }
        for (int sl = 0; sl < slot_count; ++sl) {
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_A_mod[sl], 1, {batch, panel_rows_pad, k_pad}, workspace) ||
                !ozaki_mtl_alloc_shared(rt.dev, st->buf_C_rem[sl], 1, {batch, panel_rows, N}, workspace)) {
                return -2;
            }
        }
        if (!reuse_b) {
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_nu, sizeof(int32_t), {N}, workspace) ||
                !ozaki_mtl_alloc_shared(rt.dev, st->buf_scan_b, sizeof(ozaki_mtl_z2m_scale_stats_t), {N}, workspace) ||
                !ozaki_mtl_alloc_shared(rt.dev, st->buf_B_mod, 1, {batch, n_pad, k_pad}, workspace)) {
                return -2;
            }
        }
        z_fill_duplicated_moduli(st->buf_moduli_2s, ztbl);

        id<MTLBuffer> crt_nf_buf = out_c_nonfinite ? st->buf_crt_out_nf : nil;
        auto *status_ptr = static_cast<uint32_t *>(st->buf_status.contents);

        auto with_prep_encoder = [](id<MTLCommandBuffer> cb, auto encode) {
            if (!cb) return false;
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) return false;
            const bool ok = encode(enc);
            [enc endEncoding];
            return ok;
        };

        auto encode_a_panel = [&](id<MTLComputeCommandEncoder> enc, int p_idx, int slot,
                                  id<MTLBuffer> status) {
            const int row_begin = p_idx * panel_rows;
            const int rows = std::min(panel_rows, M - row_begin);
            const int rows_pad = ozaki_mtl_round_up_i(rows, rt.tile_m);
            const size_t a_off = A.byte_offset +
                (size_t)row_begin * (size_t)layout.a_vec_stride * sizeof(ozaki_complex64_t);
            const size_t mu_off = (size_t)row_begin * sizeof(int32_t);
            const ozaki_mtl_z2m_encode_params_t ea = {
                rows, K, rows_pad, k_pad, s, layout.conj_a ? 1u : 0u,
                layout.a_vec_stride, layout.a_elem_stride, 0, 0u, (uint32_t)rows, 0u};
            return z_encode_operand_enc(st, enc, A.buf, st->buf_mu, st->buf_A_mod[slot],
                                        mbuf, ea, status, a_off, mu_off);
        };
        auto encode_b_full = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> status) {
            const ozaki_mtl_z2m_encode_params_t eb = {
                N, K, n_pad, k_pad, s, layout.conj_b ? 1u : 0u,
                layout.b_vec_stride, layout.b_elem_stride, 0, 0u, (uint32_t)N, 0u};
            return z_encode_operand_enc(st, enc, B.buf, st->buf_nu, st->buf_B_mod,
                                        mbuf, eb, status, B.byte_offset, 0);
        };
        auto encode_gemm_panel = [&](id<MTLCommandBuffer> cb, int p_idx, int slot,
                                     id<MTLBuffer> status) {
            const int row_begin = p_idx * panel_rows;
            const int rows = std::min(panel_rows, M - row_begin);
            const int rows_pad = ozaki_mtl_round_up_i(rows, rt.tile_m);
            ozaki_mtl_gemm_params_t gp_p = {};
            gp_p.M = rows;
            gp_p.N = N;
            gp_p.M_pad = rows_pad;
            gp_p.N_pad = n_pad;
            gp_p.K_pad = k_pad;
            gp_p.swizzle_log2 = z_resolve_effective_swizzle(
                rt.supports_apple10, ro.tile_swizzle_log2, ro.has_explicit_swizzle,
                rows, N, rt.tile_m, rt.tile_n);
            return z_encode_gemm_k_blocks(rt, cb, batch, k_block, st->buf_A_mod[slot], st->buf_B_mod,
                                          st->buf_C_rem[slot], st->buf_moduli_2s, gp_p, status);
        };
        auto encode_crt_panel = [&](id<MTLCommandBuffer> cb, int p_idx, int slot,
                                    id<MTLBuffer> status) {
            const int row_begin = p_idx * panel_rows;
            const int rows = std::min(panel_rows, M - row_begin);
            ozaki_mtl_z2m_crt_params_t cp_p = crt_params;
            cp_p.M = rows;
            const size_t mu_off = (size_t)row_begin * sizeof(int32_t);
            const size_t c_off = C.byte_offset +
                (size_t)row_begin * (size_t)layout.c_row_stride * sizeof(ozaki_complex64_t);
            bool tracked = false;
            const bool ok = z_encode_crt_cb(st, cb, st->buf_C_rem[slot], st->buf_mu, st->buf_nu,
                                            C.buf, cp_p, ep, status, mu_off, c_off,
                                            crt_nf_buf, &tracked);
            all_panels_nf_tracked &= tracked;
            return ok;
        };

        auto run_streamed_panels = [&](id<MTLBuffer> status, id<MTLCommandBuffer> prep_cb_async) {
            Z2mInFlightGuard guard;
            guard.cb0 = prep_cb_async;
            Z2mTimeline dummy_tl(nullptr, start_ns, M, panel_rows_pad, N, n_pad);
            int launched = 0;
            for (int p_idx = 0; p_idx < panel_count; ++p_idx) {
                const int slot = p_idx % slot_count;
                if (p_idx >= slot_count) {
                    if (!guard.retire_slot(slot, dummy_tl)) return false;
                    if (status != nil && p_idx == slot_count) {
                        if (!guard.retire_cb0()) return false;
                        if (*status_ptr != 0u) break;
                    }
                }
                id<MTLCommandBuffer> cb_p = [rt.queue commandBuffer];
                if (!cb_p ||
                    !with_prep_encoder(cb_p, [&](id<MTLComputeCommandEncoder> enc) {
                        return encode_a_panel(enc, p_idx, slot, status);
                    }) ||
                    !encode_gemm_panel(cb_p, p_idx, slot, status) ||
                    !encode_crt_panel(cb_p, p_idx, slot, status)) {
                    return false;
                }
                [cb_p commit];
                guard.slot_cb[slot] = cb_p;
                ++launched;
            }
            const int first_rem = std::max(0, launched - slot_count);
            for (int rp = first_rem; rp < launched; ++rp) {
                if (!guard.retire_slot(rp % slot_count, dummy_tl)) return false;
            }
            return guard.retire_cb0();
        };

        auto run_with_known_shifts = [&](bool encode_b_now) -> bool {
            if (out_c_nonfinite) {
                *static_cast<uint32_t *>(st->buf_crt_out_nf.contents) = 0u;
                all_panels_nf_tracked = true;
            }
            if (panel_count == 1) {
                id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                if (!with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                        return encode_a_panel(enc, 0, 0, nil) && (!encode_b_now || encode_b_full(enc, nil));
                    }) ||
                    !encode_gemm_panel(cb, 0, 0, nil) ||
                    !encode_crt_panel(cb, 0, 0, nil)) {
                    return false;
                }
                [cb commit];
                [cb waitUntilCompleted];
                return cb.status == MTLCommandBufferStatusCompleted;
            }
            id<MTLCommandBuffer> cb_b = nil;
            if (encode_b_now) {
                cb_b = [rt.queue commandBuffer];
                if (!with_prep_encoder(cb_b, [&](id<MTLComputeCommandEncoder> enc) {
                        return encode_b_full(enc, nil);
                    })) {
                    return false;
                }
                [cb_b commit];
            }
            return run_streamed_panels(nil, cb_b);
        };

        if (ro.scale_mode == OZAKI_SCALE_FAST) {
            const uint32_t tg_threads =
                (st->pso_fused_256.maxTotalThreadsPerThreadgroup >= 256 &&
                 st->pso_scale_only_256.maxTotalThreadsPerThreadgroup >= 256) ? 256u : 128u;
            const bool use_col_a = (layout.a_vec_stride == 1u && layout.a_elem_stride > 1u && K >= 32);
            const bool use_col_b = (!reuse_b && layout.b_vec_stride == 1u && layout.b_elem_stride > 1u && K >= 32);

            uint32_t col_chunk_k = 0u, col_chunks = 0u, col_terms = 0u;
            if (use_col_a || use_col_b) {
                z_choose_col_chunks((uint32_t)K, col_chunk_k, col_chunks, col_terms);
                if (use_col_a &&
                    !ozaki_mtl_alloc_shared(rt.dev, st->buf_col_partials_a,
                                    sizeof(ozaki_mtl_z2m_col_partial_t),
                                    {(int)col_chunks, M}, workspace)) {
                    return -2;
                }
                if (use_col_b &&
                    !ozaki_mtl_alloc_shared(rt.dev, st->buf_col_partials_b,
                                    sizeof(ozaki_mtl_z2m_col_partial_t),
                                    {(int)col_chunks, N}, workspace)) {
                    return -2;
                }
            }

            const uint32_t fused_terms = 2u * (((uint32_t)K + tg_threads - 1u) / tg_threads);
            const uint32_t a_terms = use_col_a ? col_terms : fused_terms;
            const uint32_t b_terms = use_col_b ? col_terms : fused_terms;

            ozaki_mtl_z2m_fused_se_params_t fa = {};
            ozaki_mtl_z2m_col_chunk_params_t cca = {};
            ozaki_mtl_z2m_col_reduce_params_t cra = {};
            if (use_col_a) {
                cca = {(uint32_t)M, (uint32_t)K, layout.a_vec_stride, layout.a_elem_stride,
                       col_chunk_k, col_chunks, 0u, 0u};
                z_fill_col_reduce_params((uint32_t)M, (uint32_t)K, col_chunks, col_terms,
                                         eff_imbalance, log2_budget, cra);
            } else {
                z_fill_fused_se_params(M, K, (panel_count == 1) ? panel_rows_pad : M, k_pad, s,
                                       layout.conj_a, layout.a_vec_stride, layout.a_elem_stride,
                                       eff_imbalance, tg_threads, log2_budget, fa);
            }

            ozaki_mtl_z2m_fused_se_params_t fb = {};
            ozaki_mtl_z2m_col_chunk_params_t ccb = {};
            ozaki_mtl_z2m_col_reduce_params_t crb = {};
            if (!reuse_b) {
                if (use_col_b) {
                    ccb = {(uint32_t)N, (uint32_t)K, layout.b_vec_stride, layout.b_elem_stride,
                           col_chunk_k, col_chunks, 0u, 0u};
                    z_fill_col_reduce_params((uint32_t)N, (uint32_t)K, col_chunks, col_terms,
                                             eff_imbalance, log2_budget, crb);
                } else {
                    z_fill_fused_se_params(N, K, n_pad, k_pad, s, layout.conj_b,
                                           layout.b_vec_stride, layout.b_elem_stride,
                                           eff_imbalance, tg_threads, log2_budget, fb);
                }
            }

            status_ptr[0] = 0u;
            status_ptr[1] = 0u;

            if (panel_count == 1) {
                id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                bool ok = (cb != nil);
                if (ok && (use_col_a || use_col_b)) {
                    ok = with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                        bool r = true;
                        if (use_col_a) {
                            r = z_encode_col_chunked_enc(st, enc, A.buf, st->buf_col_partials_a,
                                                         cca, A.byte_offset);
                        }
                        if (r && use_col_b) {
                            r = z_encode_col_chunked_enc(st, enc, B.buf, st->buf_col_partials_b,
                                                         ccb, B.byte_offset);
                        }
                        return r;
                    }) && with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                        bool r = true;
                        if (use_col_a) {
                            r = z_encode_col_reduce_enc(st, enc, st->buf_col_partials_a,
                                                        st->buf_mu, st->buf_scan_a,
                                                        st->buf_status, cra);
                        }
                        if (r && use_col_b) {
                            r = z_encode_col_reduce_enc(st, enc, st->buf_col_partials_b,
                                                        st->buf_nu, st->buf_scan_b,
                                                        st->buf_status, crb);
                        }
                        return r;
                    });
                }
                if (ok) {
                    ok = with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                        bool r = use_col_a
                            ? encode_a_panel(enc, 0, 0, st->buf_status)
                            : z_encode_fused_se_enc(st, enc, A.buf, st->buf_mu, st->buf_scan_a,
                                                    st->buf_A_mod[0], mbuf, st->buf_status,
                                                    fa, tg_threads, A.byte_offset);
                        if (r && !reuse_b) {
                            r = use_col_b
                                ? encode_b_full(enc, st->buf_status)
                                : z_encode_fused_se_enc(st, enc, B.buf, st->buf_nu, st->buf_scan_b,
                                                        st->buf_B_mod, mbuf, st->buf_status,
                                                        fb, tg_threads, B.byte_offset);
                        }
                        if (r && need_c_check) {
                            r = z_encode_finite_check_enc(st, enc, C.buf, st->buf_status,
                                                          (uint32_t)M, (uint32_t)N,
                                                          layout.c_row_stride, layout.c_col_stride,
                                                          C.byte_offset);
                        }
                        return r;
                    });
                }
                if (!ok ||
                    !encode_gemm_panel(cb, 0, 0, st->buf_status) ||
                    !encode_crt_panel(cb, 0, 0, st->buf_status)) {
                    return -3;
                }
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) return -3;
            } else {
                id<MTLCommandBuffer> cb0 = [rt.queue commandBuffer];
                bool ok = (cb0 != nil);
                const bool ran_scale_a_in_step1 = (!use_col_a && (use_col_a || use_col_b));
                if (ok && (use_col_a || use_col_b)) {
                    ok = with_prep_encoder(cb0, [&](id<MTLComputeCommandEncoder> enc) {
                        bool r = true;
                        if (use_col_a) {
                            r = z_encode_col_chunked_enc(st, enc, A.buf, st->buf_col_partials_a,
                                                         cca, A.byte_offset);
                        } else {
                            r = z_encode_scale_only_enc(st, enc, A.buf, st->buf_mu, st->buf_scan_a,
                                                        st->buf_status, fa, tg_threads, A.byte_offset);
                        }
                        if (r && use_col_b) {
                            r = z_encode_col_chunked_enc(st, enc, B.buf, st->buf_col_partials_b,
                                                         ccb, B.byte_offset);
                        }
                        return r;
                    }) && with_prep_encoder(cb0, [&](id<MTLComputeCommandEncoder> enc) {
                        bool r = true;
                        if (use_col_a) {
                            r = z_encode_col_reduce_enc(st, enc, st->buf_col_partials_a,
                                                        st->buf_mu, st->buf_scan_a,
                                                        st->buf_status, cra);
                        }
                        if (r && use_col_b) {
                            r = z_encode_col_reduce_enc(st, enc, st->buf_col_partials_b,
                                                        st->buf_nu, st->buf_scan_b,
                                                        st->buf_status, crb);
                        }
                        return r;
                    });
                }
                const bool need_step3 = (!use_col_a && !ran_scale_a_in_step1) || !reuse_b || need_c_check;
                if (ok && need_step3) {
                    ok = with_prep_encoder(cb0, [&](id<MTLComputeCommandEncoder> enc) {
                        bool r = true;
                        if (!use_col_a && !ran_scale_a_in_step1) {
                            r = z_encode_scale_only_enc(st, enc, A.buf, st->buf_mu, st->buf_scan_a,
                                                        st->buf_status, fa, tg_threads, A.byte_offset);
                        }
                        if (r && !reuse_b) {
                            r = use_col_b
                                ? encode_b_full(enc, st->buf_status)
                                : z_encode_fused_se_enc(st, enc, B.buf, st->buf_nu, st->buf_scan_b,
                                                        st->buf_B_mod, mbuf, st->buf_status,
                                                        fb, tg_threads, B.byte_offset);
                        }
                        if (r && need_c_check) {
                            r = z_encode_finite_check_enc(st, enc, C.buf, st->buf_status,
                                                          (uint32_t)M, (uint32_t)N,
                                                          layout.c_row_stride, layout.c_col_stride,
                                                          C.byte_offset);
                        }
                        return r;
                    });
                }
                if (!ok) return -3;
                [cb0 commit];
                if (!run_streamed_panels(st->buf_status, cb0)) return -3;
            }

            const uint32_t flag = status_ptr[0];
            if ((flag & OZ_ZFLAG_NONFINITE) != 0u) return kZgemmNonFinite;
            if ((flag & OZ_ZFLAG_IMBALANCED) != 0u) return kZgemmImbalanced;
            if ((flag & OZ_ZFLAG_AMBIGUOUS) != 0u) {
                fast_host_vectors += z_finish_fast_shifts_host_terms(
                    (uint32_t)M, (uint32_t)K, layout.a_vec_stride, layout.a_elem_stride, a_terms,
                    static_cast<const ozaki_mtl_z2m_scale_stats_t *>(st->buf_scan_a.contents),
                    z_buf_view_cptr(A), log2_budget,
                    static_cast<int32_t *>(st->buf_mu.contents));
                if (!reuse_b) {
                    fast_host_vectors += z_finish_fast_shifts_host_terms(
                        (uint32_t)N, (uint32_t)K, layout.b_vec_stride, layout.b_elem_stride, b_terms,
                        static_cast<const ozaki_mtl_z2m_scale_stats_t *>(st->buf_scan_b.contents),
                        z_buf_view_cptr(B), log2_budget,
                        static_cast<int32_t *>(st->buf_nu.contents));
                }
                if (!run_with_known_shifts(!reuse_b)) return -3;
            }
        } else {
            const int da = z_scan_vectors_finite_and_imbalance(
                M, K, z_buf_view_cptr(A), layout.a_vec_stride, layout.a_elem_stride);
            if (da == -2) return kZgemmNonFinite;
            const int db = reuse_b ? -1 : z_scan_vectors_finite_and_imbalance(
                N, K, z_buf_view_cptr(B), layout.b_vec_stride, layout.b_elem_stride);
            if (db == -2) return kZgemmNonFinite;
            if (need_c_check &&
                !z_all_finite_strided(M, N, z_buf_view_cptr(C), layout.c_row_stride, layout.c_col_stride)) {
                return kZgemmNonFinite;
            }
            if (eff_imbalance > 0 && (da > eff_imbalance || db > eff_imbalance)) {
                return kZgemmImbalanced;
            }
            const size_t scale_bytes =
                ozaki_compute_shifts_workspace_bytes(M, N, K, OZAKI_SCALE_ACCU);
            if (scale_bytes == SIZE_MAX || scale_bytes > UINT64_MAX - workspace) return -2;
            workspace += scale_bytes;
            const int accu_rc = z_compute_shifts_accu_host(
                M, N, K,
                z_buf_view_cptr(A), layout.a_vec_stride, layout.a_elem_stride,
                z_buf_view_cptr(B), layout.b_vec_stride, layout.b_elem_stride,
                log2_budget,
                static_cast<int32_t *>(st->buf_mu.contents),
                static_cast<int32_t *>(st->buf_nu.contents));
            if (accu_rc != 0) return accu_rc;
            if (!run_with_known_shifts(true)) return -3;
        }
    }

    if (out_c_nonfinite) {
        *out_c_nonfinite = all_panels_nf_tracked ? z_read_crt_out_nf(st) : true;
    }
    if (out_b_enc) {
        out_b_enc->source = B.buf;
        out_b_enc->byte_offset = B.byte_offset;
        out_b_enc->vec_stride = layout.b_vec_stride;
        out_b_enc->elem_stride = layout.b_elem_stride;
        out_b_enc->rows = N;
        out_b_enc->k = K;
        out_b_enc->rows_pad = n_pad;
        out_b_enc->k_pad = k_pad;
        out_b_enc->s = s;
        out_b_enc->tile_m = rt.tile_m;
        out_b_enc->tile_n = rt.tile_n;
        out_b_enc->tile_sg = rt.tile_sg;
        out_b_enc->k_block = k_block;
        out_b_enc->conj = layout.conj_b;
        out_b_enc->valid = true;
    }
    if (out_info) {
        out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start_ns) * 1e-6;
        out_info->profile.effective_k_block = k_block;
        out_info->profile.k_block_count = 1 + (k_pad - 1) / k_block;
        out_info->profile.actual_scale_backend =
            (ro.scale_mode == OZAKI_SCALE_FAST) ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
        out_info->profile.actual_encode_backend = OZAKI_METAL_GPU;
        out_info->profile.actual_crt_backend = OZAKI_METAL_GPU;
        out_info->profile.actual_crt_mode = OZAKI_CRT_LIMB16;
        out_info->profile.panel_rows = panel_rows;
        out_info->profile.panel_count = panel_count;
        out_info->profile.slot_count = slot_count;
        out_info->profile.tile_m = rt.tile_m;
        out_info->profile.tile_n = rt.tile_n;
        out_info->profile.tile_simdgroups = rt.tile_sg;
        out_info->profile.workspace_bytes = workspace;
        out_info->profile.workspace_reserved_bytes = z_reserved_bytes(st);
        out_info->profile.fast_host_vectors = fast_host_vectors;
        out_info->actual_backend = OZAKI_BACKEND_METAL;
        out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        out_info->actual_s = s;
        out_info->actual_zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        out_info->fell_back_nonfinite = 0;
        out_info->fell_back_imbalance = 0;
    }
    return 0;
}

/* Pre-bound shared MTLBuffer 4M ZGEMM fallback. MUST NOT hold st->mutex. */
static int run_zgemm_4m_buffers(
    ozaki_metal_ctx_t *ctx,
    const ZBlasLayout &layout,
    int M, int N, int K,
    ozaki_complex64_t alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    ozaki_complex64_t beta, ozaki_metal_buf_view C,
    const ResolvedZgemmOptions &ro,
    bool fell_back_imbalance,
    bool c_known_finite,
    bool *out_c_nonfinite,
    uint64_t start_ns,
    ozaki_metal_zgemm_info_t *out_info) {
    if (!std::isfinite(alpha.re) || !std::isfinite(alpha.im) ||
        !std::isfinite(beta.re) || !std::isfinite(beta.im)) {
        return kZgemmNonFinite;
    }
    const int s = ro.s_4m;
    if (s < 1 || s > OZAKI_MAX_MODULI) return -1;

    ozaki_metal_zgemm_runtime_t rt = {};
    ZgemmMetalState *st = z_ensure_state(ctx, rt);
    if (!st) return -3;

    const bool beta_zero = (beta.re == 0.0 && beta.im == 0.0);
    size_t mk = 0, kn = 0, mn = 0;
    if (!ozaki_mtl_checked_size(SIZE_MAX / sizeof(double), 1, {M, K}, mk) ||
        !ozaki_mtl_checked_size(SIZE_MAX / sizeof(double), 1, {K, N}, kn) ||
        !ozaki_mtl_checked_size(SIZE_MAX / sizeof(double), 1, {M, N}, mn)) {
        return -2;
    }

    Z4mScratchLease lease(st,
        ozaki_mtl_profile_idle_plane_limit(ozaki_metal_resource_profile(ctx)));
    uint64_t ws_4m = 0;
    ozaki_metal_gemm_info_t dinfo[4] = {};
    int ran_sub_count = 0;

    @autoreleasepool {
        if (!ozaki_mtl_alloc_shared(rt.dev, lease.buf_A_re, sizeof(double), {M, K}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_A_im, sizeof(double), {M, K}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_B_re, sizeof(double), {K, N}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_B_im, sizeof(double), {K, N}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_Q_re, sizeof(double), {M, N}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_Q_im, sizeof(double), {M, N}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_status, sizeof(uint32_t), {4}, ws_4m)) {
            return -2;
        }

        auto *status_ptr = static_cast<uint32_t *>(lease.buf_status.contents);
        status_ptr[0] = 0u;
        status_ptr[1] = 0u;
        {
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : nil;
            if (!enc) return -3;
            const ozaki_mtl_z4m_deint_params_t pa = {
                (uint32_t)M, (uint32_t)K, layout.a_vec_stride, layout.a_elem_stride,
                layout.conj_a ? 1u : 0u, 1u, 2u, 0u};
            const ozaki_mtl_z4m_deint_params_t pb = {
                (uint32_t)K, (uint32_t)N, layout.b_elem_stride, layout.b_vec_stride,
                layout.conj_b ? 1u : 0u, 4u, 8u, 0u};
            bool ok = z_encode_4m_deint_enc(st, enc, A.buf, lease.buf_A_re, lease.buf_A_im,
                                            lease.buf_status, pa, A.byte_offset) &&
                      z_encode_4m_deint_enc(st, enc, B.buf, lease.buf_B_re, lease.buf_B_im,
                                            lease.buf_status, pb, B.byte_offset);
            if (ok && !beta_zero && !c_known_finite) {
                ok = z_encode_finite_check_enc(st, enc, C.buf, lease.buf_status,
                                               (uint32_t)M, (uint32_t)N,
                                               layout.c_row_stride, layout.c_col_stride,
                                               C.byte_offset);
            }
            [enc endEncoding];
            if (!ok) return -3;
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;
        }
        if ((status_ptr[0] & OZ_ZFLAG_NONFINITE) != 0u) {
            return kZgemmNonFinite;
        }

        const uint32_t nz_mask = status_ptr[1];
        const bool has_ar = (nz_mask & 1u) != 0u;
        const bool has_ai = (nz_mask & 2u) != 0u;
        const bool has_br = (nz_mask & 4u) != 0u;
        const bool has_bi = (nz_mask & 8u) != 0u;

        ozaki_metal_gemm_options_t dopt;
        ozaki_metal_gemm_options_init(&dopt);
        dopt.s = s;
        dopt.scale_mode = (int)ro.scale_mode;
        dopt.crt_mode = (int)ro.crt_mode;
        dopt.backend = OZAKI_BACKEND_METAL;
        dopt.tile_swizzle_log2 = ro.tile_swizzle_log2;
        dopt.collect_timeline = OZAKI_METAL_TIMELINE_OFF;

        const bool need_rr = has_ar && has_br;
        const bool need_ii = has_ai && has_bi;
        const bool need_ri = has_ar && has_bi;
        const bool need_ir = has_ai && has_br;
        if ((need_rr && need_ii) || (need_ri && need_ir)) {
            if (!ozaki_mtl_alloc_shared(rt.dev, lease.buf_T, sizeof(double), {M, N}, ws_4m)) {
                return -2;
            }
        }

        auto run_sub = [&](double a_sc, id<MTLBuffer> a_buf, id<MTLBuffer> b_buf,
                           double b_sc, id<MTLBuffer> dst_buf, ozaki_metal_gemm_info_t *islot) -> int {
            ++ran_sub_count;
            const int sub_rc = ozaki_metal_dgemm_blas_buffers_sync(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                a_sc, {a_buf, 0, K}, {b_buf, 0, N}, b_sc, {dst_buf, 0, N},
                &dopt, islot, true, nullptr);
            return (sub_rc == 1) ? kZgemmNonFinite : sub_rc;
        };

        int rc = 0;
        uint32_t q_zero_flags = 0u;
        if (need_ri && need_ir) {
            rc = run_sub(1.0, lease.buf_A_re, lease.buf_B_im, 0.0, lease.buf_Q_im, &dinfo[2]);
            if (rc == 0) {
                rc = run_sub(1.0, lease.buf_A_im, lease.buf_B_re, 0.0, lease.buf_T, &dinfo[3]);
            }
            if (rc == 0) {
                id<MTLCommandBuffer> cb_add = [rt.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc_add = cb_add ? [cb_add computeCommandEncoder] : nil;
                if (!enc_add || !z_encode_4m_add_inplace_enc(st, enc_add, lease.buf_Q_im, lease.buf_T, (uint64_t)mn)) {
                    if (enc_add) [enc_add endEncoding];
                    return -3;
                }
                [enc_add endEncoding];
                [cb_add commit];
                [cb_add waitUntilCompleted];
                if (cb_add.status != MTLCommandBufferStatusCompleted) return -3;
            }
        } else if (need_ri) {
            rc = run_sub(1.0, lease.buf_A_re, lease.buf_B_im, 0.0, lease.buf_Q_im, &dinfo[2]);
        } else if (need_ir) {
            rc = run_sub(1.0, lease.buf_A_im, lease.buf_B_re, 0.0, lease.buf_Q_im, &dinfo[3]);
        } else {
            q_zero_flags |= 2u;
        }

        if (rc == 0) {
            if (need_rr && need_ii) {
                rc = run_sub(1.0, lease.buf_A_re, lease.buf_B_re, 0.0, lease.buf_Q_re, &dinfo[0]);
                if (rc == 0) {
                    rc = run_sub(-1.0, lease.buf_A_im, lease.buf_B_im, 0.0, lease.buf_T, &dinfo[1]);
                }
                q_zero_flags |= 4u;
            } else if (need_rr) {
                rc = run_sub(1.0, lease.buf_A_re, lease.buf_B_re, 0.0, lease.buf_Q_re, &dinfo[0]);
            } else if (need_ii) {
                rc = run_sub(-1.0, lease.buf_A_im, lease.buf_B_im, 0.0, lease.buf_Q_re, &dinfo[1]);
            } else {
                q_zero_flags |= 1u;
            }
        }
        if (rc != 0) return rc;

        {
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            if (!cb || !z_encode_4m_epilogue_cb(st, cb, lease.buf_Q_re, lease.buf_Q_im,
                                                ((q_zero_flags & 4u) != 0u) ? lease.buf_T : lease.buf_Q_re,
                                                C.buf, M, N, layout.c_row_stride, layout.c_col_stride,
                                                alpha, beta, q_zero_flags, C.byte_offset)) {
                return -3;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;
        }
    }

    if (out_c_nonfinite) {
        *out_c_nonfinite = true; /* Conservative: re-check on next step after rare 4M fallback */
    }
    if (out_info) {
        out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start_ns) * 1e-6;
        out_info->profile.workspace_bytes = ws_4m;
        out_info->profile.panel_rows = M;
        out_info->profile.panel_count = (ran_sub_count > 0) ? ran_sub_count : 1;
        out_info->profile.slot_count = 1;
        out_info->actual_backend = OZAKI_BACKEND_METAL;
        out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        out_info->actual_s = s;
        out_info->actual_zgemm_algo = OZAKI_ZGEMM_ALGO_4M;
        out_info->fell_back_nonfinite = 0;
        out_info->fell_back_imbalance = fell_back_imbalance ? 1 : 0;
    }
    return 0;
}

int ozaki_metal_zgemm_blas_buffers_sync(
    ozaki_metal_ctx_t *ctx,
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    ozaki_complex64_t beta, ozaki_metal_buf_view C,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_zgemm_info_t *out_info,
    bool c_known_finite,
    bool *out_c_nonfinite) {
    const uint64_t start_ns = ozaki_mtl_now_ns();
    z_init_info(out_info);
    if (out_c_nonfinite) *out_c_nonfinite = false;
    if (!ctx) return -1;

    /* Canonicalize ColMajor to RowMajor transpose view:
     *   C^T(N, M) = alpha * op(B)^T * op(A)^T + beta * C^T
     * This gives coalesced stride-1 RowMajor CRT writes AND enables the fast
     * ep_pow2_s{15,16,18} kernels with 1-bit out_c_nonfinite tracking! */
    if (order == OZAKI_COL_MAJOR) {
        return ozaki_metal_zgemm_blas_buffers_sync(
            ctx, OZAKI_ROW_MAJOR, trans_b, trans_a,
            N, M, K, alpha, B, A, beta, C,
            options, out_info, c_known_finite, out_c_nonfinite);
    }

    const bool ab_needed = !(alpha.re == 0.0 && alpha.im == 0.0) && (K > 0);
    ZBlasLayout layout = {};
    ResolvedZgemmOptions ro = {};
    if (!z_compute_layout(order, trans_a, trans_b, M, N, K, A.ld, B.ld, C.ld, ab_needed, layout) ||
        !z_resolve_options(options, ro)) {
        return -1;
    }
    if (M == 0 || N == 0) return 0;

    if (!z_validate_buf_view(C, layout.c_phys_outer, layout.c_phys_inner)) return -1;
    if (!ab_needed) {
        const bool beta_zero = (beta.re == 0.0 && beta.im == 0.0);
        if (!std::isfinite(alpha.re) || !std::isfinite(alpha.im) ||
            !std::isfinite(beta.re) || !std::isfinite(beta.im) ||
            (!beta_zero && !c_known_finite &&
             !z_all_finite_strided(M, N, z_buf_view_cptr(C), layout.c_row_stride, layout.c_col_stride))) {
            return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
        }
        return ozaki_cpu_neon_zgemm(order, trans_a, trans_b, M, N, K,
                                    alpha, nullptr, 1, nullptr, 1, beta, z_buf_view_ptr(C), C.ld);
    }
    if (!z_validate_buf_view(A, layout.a_phys_outer, layout.a_phys_inner) ||
        !z_validate_buf_view(B, layout.b_phys_outer, layout.b_phys_inner)) {
        return -1;
    }

    const bool try_2m = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) ||
                        (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO && ro.s_2m > 0);
    int rc = 0;
    if (try_2m) {
        ozaki_metal_zgemm_runtime_t rt = {};
        ZgemmMetalState *st = z_ensure_state(ctx, rt);
        if (!st) return -3;
        {
            std::lock_guard<std::mutex> lock(st->mutex);
            rc = run_zgemm_2m_buffers_locked(
                rt, st, layout, M, N, K, alpha, A, B, beta, C, ro,
                nullptr, c_known_finite, out_c_nonfinite, nullptr, start_ns, out_info);
        }
        if (rc == 0) return 0;
        if (rc == kZgemmImbalanced && ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) {
            z_init_info(out_info);
            rc = run_zgemm_4m_buffers(
                ctx, layout, M, N, K, alpha, A, B, beta, C, ro,
                true, c_known_finite, out_c_nonfinite, start_ns, out_info);
            if (rc == 0) return 0;
        }
    } else {
        rc = run_zgemm_4m_buffers(
            ctx, layout, M, N, K, alpha, A, B, beta, C, ro,
            false, c_known_finite, out_c_nonfinite, start_ns, out_info);
        if (rc == 0) return 0;
    }
    if (rc == kZgemmNonFinite) return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
    return (rc < 0) ? rc : -1;
}

/* Native 2M Lower-Triangular GPU ZHERK core (ColMajor lower == RowMajor upper).
 * Must be called with st->mutex held. */
static int run_zherk_2m_buffers_locked(
    const ozaki_metal_zgemm_runtime_t &rt,
    ZgemmMetalState *st,
    int N, int K,
    double alpha, ozaki_metal_buf_view L,
    double beta, ozaki_metal_buf_view C,
    const ResolvedZgemmOptions &ro,
    const OzakiMetalZL21Encoding *reuse_l_enc,
    bool c_known_finite,
    bool *out_c_nonfinite,
    uint64_t start_ns,
    ozaki_metal_zgemm_info_t *out_info) {
    if (st->async_in_flight) return -1;
    if (!std::isfinite(alpha) || !std::isfinite(beta)) return kZgemmNonFinite;
    if (!z_ensure_zherk_mpp_psos(st, rt)) return -3;

    const int s = ro.s_2m;
    if (s < 1 || s > OZAKI_Z2M_MAX_MODULI) return -1;

    ozaki_z2m_moduli_table_t ztbl = {};
    if (ozaki_z2m_moduli_init(s, &ztbl) != 0) return -1;
    const double log2_budget = ozaki_scaling_log2_budget(&ztbl.crt_table);
    if (!std::isfinite(log2_budget)) return -1;

    const int l_tile = std::max(rt.tile_m, rt.tile_n);
    const int n_pad = ozaki_mtl_round_up_i(N, l_tile);
    const int k_pad = ozaki_mtl_round_up_i(K, 32);
    const int k_block = z_resolve_safe_k_block(rt.max_safe_k_block);
    if (n_pad <= 0 || k_pad <= 0 || (int64_t)n_pad * (int64_t)k_pad > INT32_MAX) {
        return -1;
    }

    const bool beta_zero = (beta == 0.0);
    const bool need_c_check = (!beta_zero && !c_known_finite);
    const int eff_imbalance = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) ? ro.imbalance_delta_bits : 0;

    /* ColMajor L(N, K): vec_stride=1, elem_stride=L.ld, conj=false. */
    const uint32_t l_vec = 1u;
    const uint32_t l_elem = (uint32_t)L.ld;
    const bool reuse_l = reuse_l_enc &&
        z_l21_encoding_matches(*reuse_l_enc, L, l_vec, l_elem,
                               N, K, n_pad, k_pad, s, rt, k_block, false);

    /* RowMajor upper view of ColMajor lower C: row_stride = C.ld, col_stride = 1. */
    const uint32_t c_row_stride = (uint32_t)C.ld;
    const uint32_t c_col_stride = 1u;

    ozaki_mtl_z2m_moduli_buf_t mbuf = {};
    z_fill_moduli_buf(ztbl, mbuf);
    ozaki_mtl_z2m_crt_params_t crt_params = {};
    z_fill_crt_params(ztbl, N, N, crt_params);
    ozaki_mtl_z2m_epilogue_t ep = {};
    const ozaki_complex64_t alpha_z = {alpha, 0.0};
    const ozaki_complex64_t beta_z  = {beta, 0.0};
    if (!z_fill_epilogue(alpha_z, beta_z, c_row_stride, c_col_stride, ep)) {
        return kZgemmNonFinite;
    }

    ozaki_mtl_gemm_params_t gp = {};
    gp.M = N;
    gp.N = N;
    gp.M_pad = n_pad;
    gp.N_pad = n_pad;
    gp.K_pad = k_pad;
    gp.swizzle_log2 = z_resolve_effective_swizzle(
        rt.supports_apple10, ro.tile_swizzle_log2, ro.has_explicit_swizzle,
        N, N, rt.tile_m, rt.tile_n);

    uint64_t workspace = 0;
    uint32_t fast_host_vectors = 0;

    @autoreleasepool {
        if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_C_rem[0], 1, {s, N, N}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_moduli_2s, sizeof(uint32_t), {2 * OZAKI_MTL_Z2M_MAX_MODULI}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_status, sizeof(uint32_t), {4}, workspace) ||
            !z_reset_crt_out_nf(st, rt.dev, workspace)) {
            return -2;
        }
        if (!reuse_l) {
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_nu, sizeof(int32_t), {N}, workspace) ||
                !ozaki_mtl_alloc_shared(rt.dev, st->buf_scan_b, sizeof(ozaki_mtl_z2m_scale_stats_t), {N}, workspace) ||
                !ozaki_mtl_alloc_shared(rt.dev, st->buf_B_mod, 1, {2 * s, n_pad, k_pad}, workspace)) {
                return -2;
            }
        }
        z_fill_duplicated_moduli(st->buf_moduli_2s, ztbl);

        auto *status_ptr = static_cast<uint32_t *>(st->buf_status.contents);
        auto with_prep_encoder = [](id<MTLCommandBuffer> cb, auto encode) {
            if (!cb) return false;
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) return false;
            const bool ok = encode(enc);
            [enc endEncoding];
            return ok;
        };

        auto encode_l_full = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> status) {
            const ozaki_mtl_z2m_encode_params_t el = {
                N, K, n_pad, k_pad, s, 0u, l_vec, l_elem, 0, 0u, (uint32_t)N, 0u};
            return z_encode_operand_enc(st, enc, L.buf, st->buf_nu, st->buf_B_mod,
                                        mbuf, el, status, L.byte_offset, 0);
        };

        if (reuse_l) {
            /* ZERO-ENCODE FAST PATH: L_mod & mu_L are ALREADY in st->buf_B_mod & st->buf_nu! */
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            if (!cb) return -3;
            id<MTLBuffer> guard_buf = nil;
            if (need_c_check) {
                status_ptr[0] = 0u;
                status_ptr[1] = 0u;
                guard_buf = st->buf_status;
                if (!with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                        return z_encode_finite_check_upper_enc(
                            st, enc, C.buf, st->buf_status, (uint32_t)N,
                            c_row_stride, c_col_stride, C.byte_offset);
                    })) {
                    return -3;
                }
            }
            if (!z_encode_zherk_gemm_k_blocks(st, rt, cb, s, k_block, st->buf_B_mod,
                                              st->buf_C_rem[0], st->buf_moduli_2s, gp, guard_buf) ||
                !z_encode_zherk_crt_cb(st, cb, st->buf_C_rem[0], st->buf_nu, C.buf,
                                       crt_params, ep, st->buf_crt_out_nf, guard_buf, C.byte_offset)) {
                return -3;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;
            if (guard_buf && (status_ptr[0] & OZ_ZFLAG_NONFINITE) != 0u) {
                return kZgemmNonFinite;
            }
        } else if (ro.scale_mode == OZAKI_SCALE_FAST) {
            const uint32_t tg_threads =
                (st->pso_fused_256.maxTotalThreadsPerThreadgroup >= 256) ? 256u : 128u;
            const bool use_col_l = (l_elem > 1u && K >= 32);
            uint32_t col_chunk_k = 0u, col_chunks = 0u, col_terms = 0u;
            if (use_col_l) {
                z_choose_col_chunks((uint32_t)K, col_chunk_k, col_chunks, col_terms);
                if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_col_partials_b,
                                    sizeof(ozaki_mtl_z2m_col_partial_t),
                                    {(int)col_chunks, N}, workspace)) {
                    return -2;
                }
            }
            const uint32_t fused_terms = 2u * (((uint32_t)K + tg_threads - 1u) / tg_threads);
            const uint32_t l_terms = use_col_l ? col_terms : fused_terms;

            ozaki_mtl_z2m_fused_se_params_t fl = {};
            ozaki_mtl_z2m_col_chunk_params_t ccl = {};
            ozaki_mtl_z2m_col_reduce_params_t crl = {};
            if (use_col_l) {
                ccl = {(uint32_t)N, (uint32_t)K, l_vec, l_elem, col_chunk_k, col_chunks, 0u, 0u};
                z_fill_col_reduce_params((uint32_t)N, (uint32_t)K, col_chunks, col_terms,
                                         eff_imbalance, log2_budget, crl);
            } else {
                z_fill_fused_se_params(N, K, n_pad, k_pad, s, false, l_vec, l_elem,
                                       eff_imbalance, tg_threads, log2_budget, fl);
            }

            status_ptr[0] = 0u;
            status_ptr[1] = 0u;

            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            bool ok = (cb != nil);
            if (ok && use_col_l) {
                ok = with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                    return z_encode_col_chunked_enc(st, enc, L.buf, st->buf_col_partials_b,
                                                    ccl, L.byte_offset);
                }) && with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                    return z_encode_col_reduce_enc(st, enc, st->buf_col_partials_b,
                                                   st->buf_nu, st->buf_scan_b,
                                                   st->buf_status, crl);
                });
            }
            if (ok) {
                ok = with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                    bool r = use_col_l
                        ? encode_l_full(enc, st->buf_status)
                        : z_encode_fused_se_enc(st, enc, L.buf, st->buf_nu, st->buf_scan_b,
                                                st->buf_B_mod, mbuf, st->buf_status,
                                                fl, tg_threads, L.byte_offset);
                    if (r && need_c_check) {
                        r = z_encode_finite_check_upper_enc(
                            st, enc, C.buf, st->buf_status, (uint32_t)N,
                            c_row_stride, c_col_stride, C.byte_offset);
                    }
                    return r;
                });
            }
            if (!ok ||
                !z_encode_zherk_gemm_k_blocks(st, rt, cb, s, k_block, st->buf_B_mod,
                                              st->buf_C_rem[0], st->buf_moduli_2s, gp, st->buf_status) ||
                !z_encode_zherk_crt_cb(st, cb, st->buf_C_rem[0], st->buf_nu, C.buf,
                                       crt_params, ep, st->buf_crt_out_nf, st->buf_status, C.byte_offset)) {
                return -3;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;

            const uint32_t flag = status_ptr[0];
            if ((flag & OZ_ZFLAG_NONFINITE) != 0u) return kZgemmNonFinite;
            if ((flag & OZ_ZFLAG_IMBALANCED) != 0u) return kZgemmImbalanced;
            if ((flag & OZ_ZFLAG_AMBIGUOUS) != 0u) {
                fast_host_vectors += z_finish_fast_shifts_host_terms(
                    (uint32_t)N, (uint32_t)K, l_vec, l_elem, l_terms,
                    static_cast<const ozaki_mtl_z2m_scale_stats_t *>(st->buf_scan_b.contents),
                    z_buf_view_cptr(L), log2_budget,
                    static_cast<int32_t *>(st->buf_nu.contents));
                *static_cast<uint32_t *>(st->buf_crt_out_nf.contents) = 0u;
                id<MTLCommandBuffer> cb2 = [rt.queue commandBuffer];
                if (!with_prep_encoder(cb2, [&](id<MTLComputeCommandEncoder> enc) {
                        return encode_l_full(enc, nil);
                    }) ||
                    !z_encode_zherk_gemm_k_blocks(st, rt, cb2, s, k_block, st->buf_B_mod,
                                                  st->buf_C_rem[0], st->buf_moduli_2s, gp, nil) ||
                    !z_encode_zherk_crt_cb(st, cb2, st->buf_C_rem[0], st->buf_nu, C.buf,
                                           crt_params, ep, st->buf_crt_out_nf, nil, C.byte_offset)) {
                    return -3;
                }
                [cb2 commit];
                [cb2 waitUntilCompleted];
                if (cb2.status != MTLCommandBufferStatusCompleted) return -3;
            }
        } else {
            const int dl = z_scan_vectors_finite_and_imbalance(
                N, K, z_buf_view_cptr(L), l_vec, l_elem);
            if (dl == -2) return kZgemmNonFinite;
            if (need_c_check) {
                const ozaki_complex64_t *cp = z_buf_view_cptr(C);
                for (int j = 0; j < N; ++j) {
                    for (int i = j; i < N; ++i) {
                        const ozaki_complex64_t v = cp[(size_t)j * (size_t)C.ld + (size_t)i];
                        if (!std::isfinite(v.re) || !std::isfinite(v.im)) return kZgemmNonFinite;
                    }
                }
            }
            if (eff_imbalance > 0 && dl > eff_imbalance) return kZgemmImbalanced;
            const size_t scale_bytes =
                ozaki_compute_shifts_workspace_bytes(N, N, K, OZAKI_SCALE_ACCU);
            const size_t tmp_mu_bytes = (size_t)N * sizeof(int32_t);
            if (scale_bytes == SIZE_MAX || tmp_mu_bytes > SIZE_MAX - scale_bytes ||
                (scale_bytes + tmp_mu_bytes) > UINT64_MAX - workspace) {
                return -2;
            }
            workspace += (scale_bytes + tmp_mu_bytes);
            std::vector<int32_t> tmp_mu((size_t)N, 0);
            const int accu_rc = z_compute_shifts_accu_host(
                N, N, K,
                z_buf_view_cptr(L), l_vec, l_elem,
                z_buf_view_cptr(L), l_vec, l_elem,
                log2_budget, tmp_mu.data(), static_cast<int32_t *>(st->buf_nu.contents));
            if (accu_rc != 0) return accu_rc;
            auto *nu_ptr = static_cast<int32_t *>(st->buf_nu.contents);
            for (int i = 0; i < N; ++i) {
                if (tmp_mu[(size_t)i] < nu_ptr[i]) nu_ptr[i] = tmp_mu[(size_t)i];
            }
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            if (!with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                    return encode_l_full(enc, nil);
                }) ||
                !z_encode_zherk_gemm_k_blocks(st, rt, cb, s, k_block, st->buf_B_mod,
                                              st->buf_C_rem[0], st->buf_moduli_2s, gp, nil) ||
                !z_encode_zherk_crt_cb(st, cb, st->buf_C_rem[0], st->buf_nu, C.buf,
                                       crt_params, ep, st->buf_crt_out_nf, nil, C.byte_offset)) {
                return -3;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;
        }
    }

    if (out_c_nonfinite) {
        *out_c_nonfinite = z_read_crt_out_nf(st);
    }
    if (out_info) {
        out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start_ns) * 1e-6;
        out_info->profile.effective_k_block = k_block;
        out_info->profile.k_block_count = 1 + (k_pad - 1) / k_block;
        out_info->profile.actual_scale_backend =
            (ro.scale_mode == OZAKI_SCALE_FAST) ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
        out_info->profile.actual_encode_backend = OZAKI_METAL_GPU;
        out_info->profile.actual_crt_backend = OZAKI_METAL_GPU;
        out_info->profile.actual_crt_mode = OZAKI_CRT_LIMB16;
        out_info->profile.panel_rows = N;
        out_info->profile.panel_count = 1;
        out_info->profile.slot_count = 1;
        out_info->profile.tile_m = rt.tile_m;
        out_info->profile.tile_n = rt.tile_n;
        out_info->profile.tile_simdgroups = rt.tile_sg;
        out_info->profile.workspace_bytes = workspace;
        out_info->profile.workspace_reserved_bytes = z_reserved_bytes(st);
        out_info->profile.fast_host_vectors = fast_host_vectors;
        out_info->actual_backend = OZAKI_BACKEND_METAL;
        out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        out_info->actual_s = s;
        out_info->actual_zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        out_info->fell_back_nonfinite = 0;
        out_info->fell_back_imbalance = 0;
    }
    return 0;
}

/* Exact lower-only 4M ZHERK fallback on imbalanced L. MUST NOT hold st->mutex. */
static int run_zherk_4m_buffers(
    ozaki_metal_ctx_t *ctx,
    int N, int K,
    double alpha, ozaki_metal_buf_view L,
    double beta, ozaki_metal_buf_view C,
    const ResolvedZgemmOptions &ro,
    bool fell_back_imbalance,
    bool c_known_finite,
    bool *out_c_nonfinite,
    uint64_t start_ns,
    ozaki_metal_zgemm_info_t *out_info) {
    if (!std::isfinite(alpha) || !std::isfinite(beta)) return kZgemmNonFinite;
    const int s = ro.s_4m;
    if (s < 1 || s > OZAKI_MAX_MODULI) return -1;

    ozaki_metal_zgemm_runtime_t rt = {};
    ZgemmMetalState *st = z_ensure_state(ctx, rt);
    if (!st || !st->pso_z4m_zherk_epilogue) return -3;

    const bool beta_zero = (beta == 0.0);
    Z4mScratchLease lease(st,
        ozaki_mtl_profile_idle_plane_limit(ozaki_metal_resource_profile(ctx)));
    uint64_t ws_4m = 0;
    ozaki_metal_gemm_info_t dinfo[3] = {};
    int ran_sub_count = 0;
    bool c_nf_out = false;

    @autoreleasepool {
        if (!ozaki_mtl_alloc_shared(rt.dev, lease.buf_A_re, sizeof(double), {N, K}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_A_im, sizeof(double), {N, K}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_Q_re, sizeof(double), {N, N}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_Q_im, sizeof(double), {N, N}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_status, sizeof(uint32_t), {4}, ws_4m)) {
            return -2;
        }

        auto *status_ptr = static_cast<uint32_t *>(lease.buf_status.contents);
        status_ptr[0] = 0u;
        status_ptr[1] = 0u;
        {
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : nil;
            if (!enc) return -3;
            const ozaki_mtl_z4m_deint_params_t pl = {
                (uint32_t)N, (uint32_t)K, 1u, (uint32_t)L.ld, 0u, 1u, 2u, 0u};
            bool ok = z_encode_4m_deint_enc(st, enc, L.buf, lease.buf_A_re, lease.buf_A_im,
                                            lease.buf_status, pl, L.byte_offset);
            if (ok && !beta_zero && !c_known_finite) {
                ok = z_encode_finite_check_upper_enc(st, enc, C.buf, lease.buf_status,
                                                     (uint32_t)N, (uint32_t)C.ld, 1u, C.byte_offset);
            }
            [enc endEncoding];
            if (!ok) return -3;
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;
        }
        if ((status_ptr[0] & OZ_ZFLAG_NONFINITE) != 0u) {
            return kZgemmNonFinite;
        }

        const uint32_t nz_mask = status_ptr[1];
        const bool has_re = (nz_mask & 1u) != 0u;
        const bool has_im = (nz_mask & 2u) != 0u;

        ozaki_metal_gemm_options_t dopt;
        ozaki_metal_gemm_options_init(&dopt);
        dopt.s = s;
        dopt.scale_mode = (int)ro.scale_mode;
        dopt.crt_mode = (int)ro.crt_mode;
        dopt.backend = OZAKI_BACKEND_METAL;
        dopt.tile_swizzle_log2 = ro.tile_swizzle_log2;
        dopt.collect_timeline = OZAKI_METAL_TIMELINE_OFF;

        int rc = 0;
        if (has_re) {
            ++ran_sub_count;
            rc = ozaki_metal_dsyrk_buffers_sync(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, N, K,
                1.0, {lease.buf_A_re, 0, K}, 0.0, {lease.buf_Q_re, 0, N},
                &dopt, &dinfo[0], true, nullptr);
            if (rc == 1) rc = kZgemmNonFinite;
        }
        if (rc == 0 && has_im) {
            ++ran_sub_count;
            rc = ozaki_metal_dsyrk_buffers_sync(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, N, K,
                1.0, {lease.buf_A_im, 0, K}, has_re ? 1.0 : 0.0, {lease.buf_Q_re, 0, N},
                &dopt, &dinfo[1], true, nullptr);
            if (rc == 1) rc = kZgemmNonFinite;
        }
        if (rc == 0 && has_re && has_im) {
            ++ran_sub_count;
            rc = ozaki_metal_dgemm_blas_buffers_sync(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS, N, N, K,
                1.0, {lease.buf_A_im, 0, K}, {lease.buf_A_re, 0, K},
                0.0, {lease.buf_Q_im, 0, N}, &dopt, &dinfo[2], true, nullptr);
            if (rc == 1) rc = kZgemmNonFinite;
        }
        if (rc != 0) return rc;

        ozaki_mtl_z4m_zherk_epilogue_params_t ep = {};
        ep.N = (uint32_t)N;
        ep.c_row_stride = (uint32_t)C.ld;
        ep.c_col_stride = 1u;
        const ozaki_u32pair_t au = ozaki_f64_to_u32pair(alpha);
        const ozaki_u32pair_t bu = ozaki_f64_to_u32pair(beta);
        ep.alpha_lo = au.lo; ep.alpha_hi = au.hi;
        ep.beta_lo  = bu.lo; ep.beta_hi  = bu.hi;
        ep.beta_kind = (beta == 0.0) ? 0u : ((beta == 1.0) ? 1u : ((beta == -1.0) ? 2u : 3u));
        ep.flags = ((has_re || has_im) ? 1u : 0u) | ((has_re && has_im) ? 2u : 0u);

        status_ptr[0] = 0u;
        {
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
            if (!enc) return -3;
            [enc setComputePipelineState:st->pso_z4m_zherk_epilogue];
            [enc setBuffer:lease.buf_Q_re offset:0 atIndex:0];
            [enc setBuffer:lease.buf_Q_im offset:0 atIndex:1];
            [enc setBuffer:C.buf offset:C.byte_offset atIndex:2];
            [enc setBytes:&ep length:sizeof(ep) atIndex:3];
            [enc setBuffer:lease.buf_status offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)N, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;
        }
        c_nf_out = (status_ptr[0] != 0u);
    }

    if (out_c_nonfinite) *out_c_nonfinite = c_nf_out;
    if (out_info) {
        out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start_ns) * 1e-6;
        out_info->profile.workspace_bytes = ws_4m;
        out_info->profile.panel_rows = N;
        out_info->profile.panel_count = (ran_sub_count > 0) ? ran_sub_count : 1;
        out_info->profile.slot_count = 1;
        out_info->actual_backend = OZAKI_BACKEND_METAL;
        out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        out_info->actual_s = s;
        out_info->actual_zgemm_algo = OZAKI_ZGEMM_ALGO_4M;
        out_info->fell_back_nonfinite = 0;
        out_info->fell_back_imbalance = fell_back_imbalance ? 1 : 0;
    }
    return 0;
}

int ozaki_metal_zherk_buffers_sync(
    ozaki_metal_ctx_t *ctx,
    int N, int K,
    double alpha, ozaki_metal_buf_view L,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_zgemm_info_t *out_info,
    bool c_known_finite,
    bool *out_c_nonfinite) {
    const uint64_t start_ns = ozaki_mtl_now_ns();
    z_init_info(out_info);
    if (out_c_nonfinite) *out_c_nonfinite = false;
    if (!ctx || N < 0 || K < 0) return -1;

    ResolvedZgemmOptions ro = {};
    if (!z_resolve_options(options, ro)) return -1;
    if (N == 0) return 0;
    if (!z_validate_buf_view(C, N, N)) return -1;

    if (alpha == 0.0 || K == 0) {
        if (!std::isfinite(alpha) || !std::isfinite(beta)) {
            return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
        }
        ozaki_complex64_t *cp = z_buf_view_ptr(C);
        if (beta != 0.0 && !c_known_finite) {
            for (int j = 0; j < N; ++j) {
                for (int i = j; i < N; ++i) {
                    const ozaki_complex64_t v = cp[(size_t)j * (size_t)C.ld + (size_t)i];
                    if (!std::isfinite(v.re) || !std::isfinite(v.im)) {
                        return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
                    }
                }
            }
        }
        bool nf = false;
        for (int j = 0; j < N; ++j) {
            for (int i = j; i < N; ++i) {
                ozaki_complex64_t &v = cp[(size_t)j * (size_t)C.ld + (size_t)i];
                if (beta == 0.0) {
                    v.re = 0.0; v.im = 0.0;
                } else if (beta != 1.0) {
                    v.re *= beta; v.im *= beta;
                }
                if (!std::isfinite(v.re) || !std::isfinite(v.im)) nf = true;
            }
        }
        if (out_c_nonfinite) *out_c_nonfinite = nf;
        return 0;
    }

    if (!z_validate_buf_view(L, K, N)) return -1;

    const bool try_2m = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) ||
                        (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO && ro.s_2m > 0);
    int rc = 0;
    if (try_2m) {
        ozaki_metal_zgemm_runtime_t rt = {};
        ZgemmMetalState *st = z_ensure_state(ctx, rt);
        if (!st) return -3;
        {
            std::lock_guard<std::mutex> lock(st->mutex);
            rc = run_zherk_2m_buffers_locked(
                rt, st, N, K, alpha, L, beta, C, ro,
                nullptr, c_known_finite, out_c_nonfinite, start_ns, out_info);
        }
        if (rc == 0) return 0;
        if (rc == kZgemmImbalanced && ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) {
            z_init_info(out_info);
            rc = run_zherk_4m_buffers(
                ctx, N, K, alpha, L, beta, C, ro,
                true, c_known_finite, out_c_nonfinite, start_ns, out_info);
            if (rc == 0) return 0;
        }
    } else {
        rc = run_zherk_4m_buffers(
            ctx, N, K, alpha, L, beta, C, ro,
            false, c_known_finite, out_c_nonfinite, start_ns, out_info);
        if (rc == 0) return 0;
    }
    if (rc == kZgemmNonFinite) return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
    return (rc < 0) ? rc : -1;
}

/* ============================================================================
 * Async ZGEMM Job & Zero-Copy OzakiMetalZL21Lease
 * ============================================================================ */

struct ozaki_metal_zgemm_async_job {
    ozaki_metal_ctx_t *ctx = nullptr;
    ZgemmMetalState *st = nullptr;
    ozaki_metal_zgemm_runtime_t rt = {};
    id<MTLCommandBuffer> cb = nil;

    /* Deferred completion state for synchronous fallback (e.g. panel_count > 1 or 4M) */
    bool already_done = false;
    int sync_rc = 0;
    bool sync_c_nf = false;
    ozaki_metal_zgemm_info_t sync_info = {};

    /* Captured operands for deferred AMBIGUOUS shift resolution or 2M->4M fallback */
    ZBlasLayout layout = {};
    ResolvedZgemmOptions ro = {};
    int M = 0, N = 0, K = 0;
    int m_pad = 0, n_pad = 0, k_pad = 0, s = 0, k_block = 0;
    ozaki_complex64_t alpha = {0.0, 0.0};
    ozaki_complex64_t beta = {0.0, 0.0};
    ozaki_metal_buf_view A = {};
    ozaki_metal_buf_view B = {};
    ozaki_metal_buf_view C = {};
    bool reuse_b = false;
    bool c_known_finite = false;
    bool nf_tracked = false;
    uint32_t a_terms = 0;
    uint32_t b_terms = 0;
    double log2_budget = 0.0;
    ozaki_mtl_z2m_moduli_buf_t mbuf = {};
    ozaki_mtl_z2m_crt_params_t crt_params = {};
    ozaki_mtl_z2m_epilogue_t ep = {};
    ozaki_mtl_gemm_params_t gp = {};
    uint64_t workspace = 0;
    uint64_t start_ns = 0;
};

int ozaki_metal_zgemm_async_wait_ex(
    struct ozaki_metal_zgemm_async_job *job,
    ozaki_metal_zgemm_info_t *out_info,
    bool *out_c_nonfinite) {
    if (!job) return -1;
    if (out_c_nonfinite) *out_c_nonfinite = false;
    z_init_info(out_info);

    if (job->already_done) {
        const int rc = job->sync_rc;
        if (out_c_nonfinite) *out_c_nonfinite = job->sync_c_nf;
        if (out_info) *out_info = job->sync_info;
        delete job;
        return rc;
    }

    ZgemmMetalState *st = job->st;
    id<MTLCommandBuffer> cb = job->cb;
    job->cb = nil;

    [cb waitUntilCompleted];
    const bool cb_ok = (cb && cb.status == MTLCommandBufferStatusCompleted);

    int rc = 0;
    bool need_4m_fallback = false;
    bool c_nf = false;
    uint32_t fast_host_vectors = 0;

    {
        std::lock_guard<std::mutex> lock(st->mutex);
        @autoreleasepool {
            if (!cb_ok) {
                rc = -3;
            } else {
                const uint32_t flag = static_cast<const uint32_t *>(st->buf_status.contents)[0];
                if ((flag & OZ_ZFLAG_NONFINITE) != 0u) {
                    rc = OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
                } else if ((flag & OZ_ZFLAG_IMBALANCED) != 0u) {
                    if (job->ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) {
                        need_4m_fallback = true;
                    } else {
                        rc = -1;
                    }
                } else if ((flag & OZ_ZFLAG_AMBIGUOUS) != 0u) {
                    fast_host_vectors += z_finish_fast_shifts_host_terms(
                        (uint32_t)job->M, (uint32_t)job->K,
                        job->layout.a_vec_stride, job->layout.a_elem_stride, job->a_terms,
                        static_cast<const ozaki_mtl_z2m_scale_stats_t *>(st->buf_scan_a.contents),
                        z_buf_view_cptr(job->A), job->log2_budget,
                        static_cast<int32_t *>(st->buf_mu.contents));
                    if (!job->reuse_b) {
                        fast_host_vectors += z_finish_fast_shifts_host_terms(
                            (uint32_t)job->N, (uint32_t)job->K,
                            job->layout.b_vec_stride, job->layout.b_elem_stride, job->b_terms,
                            static_cast<const ozaki_mtl_z2m_scale_stats_t *>(st->buf_scan_b.contents),
                            z_buf_view_cptr(job->B), job->log2_budget,
                            static_cast<int32_t *>(st->buf_nu.contents));
                    }
                    *static_cast<uint32_t *>(st->buf_crt_out_nf.contents) = 0u;
                    id<MTLCommandBuffer> cb2 = [job->rt.queue commandBuffer];
                    bool ok2 = (cb2 != nil);
                    if (ok2) {
                        id<MTLComputeCommandEncoder> enc =
                            [cb2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        if (!enc) {
                            ok2 = false;
                        } else {
                            const ozaki_mtl_z2m_encode_params_t ea = {
                                job->M, job->K, job->m_pad, job->k_pad, job->s,
                                job->layout.conj_a ? 1u : 0u,
                                job->layout.a_vec_stride, job->layout.a_elem_stride,
                                0, 0u, (uint32_t)job->M, 0u};
                            ok2 = z_encode_operand_enc(st, enc, job->A.buf, st->buf_mu, st->buf_A_mod[0],
                                                       job->mbuf, ea, nil, job->A.byte_offset, 0);
                            if (ok2 && !job->reuse_b) {
                                const ozaki_mtl_z2m_encode_params_t eb = {
                                    job->N, job->K, job->n_pad, job->k_pad, job->s,
                                    job->layout.conj_b ? 1u : 0u,
                                    job->layout.b_vec_stride, job->layout.b_elem_stride,
                                    0, 0u, (uint32_t)job->N, 0u};
                                ok2 = z_encode_operand_enc(st, enc, job->B.buf, st->buf_nu, st->buf_B_mod,
                                                           job->mbuf, eb, nil, job->B.byte_offset, 0);
                            }
                            [enc endEncoding];
                        }
                    }
                    bool tracked2 = false;
                    if (ok2) {
                        ok2 = z_encode_gemm_k_blocks(job->rt, cb2, 2 * job->s, job->k_block,
                                                     st->buf_A_mod[0], st->buf_B_mod, st->buf_C_rem[0],
                                                     st->buf_moduli_2s, job->gp, nil) &&
                              z_encode_crt_cb(st, cb2, st->buf_C_rem[0], st->buf_mu, st->buf_nu,
                                              job->C.buf, job->crt_params, job->ep, nil, 0,
                                              job->C.byte_offset, st->buf_crt_out_nf, &tracked2);
                    }
                    if (!ok2) {
                        rc = -3;
                    } else {
                        [cb2 commit];
                        [cb2 waitUntilCompleted];
                        if (cb2.status != MTLCommandBufferStatusCompleted) {
                            rc = -3;
                        } else {
                            c_nf = tracked2 ? z_read_crt_out_nf(st) : true;
                        }
                    }
                } else {
                    c_nf = job->nf_tracked ? z_read_crt_out_nf(st) : true;
                }
            }
        }
        st->async_in_flight = false;
        if (rc == 0 && !need_4m_fallback && out_info) {
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - job->start_ns) * 1e-6;
            out_info->profile.effective_k_block = job->k_block;
            out_info->profile.k_block_count = 1 + (job->k_pad - 1) / job->k_block;
            out_info->profile.actual_scale_backend = OZAKI_METAL_GPU;
            out_info->profile.actual_encode_backend = OZAKI_METAL_GPU;
            out_info->profile.actual_crt_backend = OZAKI_METAL_GPU;
            out_info->profile.actual_crt_mode = OZAKI_CRT_LIMB16;
            out_info->profile.panel_rows = job->M;
            out_info->profile.panel_count = 1;
            out_info->profile.slot_count = 1;
            out_info->profile.tile_m = job->rt.tile_m;
            out_info->profile.tile_n = job->rt.tile_n;
            out_info->profile.tile_simdgroups = job->rt.tile_sg;
            out_info->profile.workspace_bytes = job->workspace;
            out_info->profile.workspace_reserved_bytes = z_reserved_bytes(st);
            out_info->profile.fast_host_vectors = fast_host_vectors;
            out_info->actual_backend = OZAKI_BACKEND_METAL;
            out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
            out_info->actual_s = job->s;
            out_info->actual_zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        }
    }

    if (need_4m_fallback) {
        const int rc4 = run_zgemm_4m_buffers(
            job->ctx, job->layout, job->M, job->N, job->K,
            job->alpha, job->A, job->B, job->beta, job->C,
            job->ro, true, job->c_known_finite, &c_nf, job->start_ns, out_info);
        rc = (rc4 == kZgemmNonFinite) ? OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE : ((rc4 < 0) ? rc4 : 0);
    }

    if (out_c_nonfinite) *out_c_nonfinite = c_nf;
    @autoreleasepool {
        job->A.buf = nil;
        job->B.buf = nil;
        job->C.buf = nil;
        cb = nil;
    }
    delete job;
    return rc;
}

int OzakiMetalZL21Lease::update_strip(
    int trans_b, int m, int n, int k,
    ozaki_metal_buf_view L21, ozaki_metal_buf_view B, ozaki_metal_buf_view C,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_zgemm_info_t *out_info,
    bool allow_reuse,
    bool c_known_finite,
    bool *out_c_nonfinite) {
    const uint64_t start_ns = ozaki_mtl_now_ns();
    z_init_info(out_info);
    if (out_c_nonfinite) *out_c_nonfinite = false;
    encoding_ = {};
    if (lock_.owns_lock()) lock_.unlock();
    if (!ctx_ || m < 0 || n < 0 || k < 0) return -1;
    if (trans_b != OZAKI_NO_TRANS && trans_b != OZAKI_CONJ_TRANS) return -1;

    ResolvedZgemmOptions ro = {};
    if (!z_resolve_options(options, ro)) return -1;
    if (m == 0 || n == 0 || k == 0) return 0;

    /* RowMajor transpose view of ColMajor C(m, n) -= L21(m, k) * op(B)(k, n):
     *   C^T(n, m) -= op(B)^T(n, k) * L21^T(k, m)
     * caches unconjugated L21^T into st->buf_B_mod + st->buf_nu with coalesced C^T writes! */
    const int trans_a_rm = (trans_b == OZAKI_CONJ_TRANS) ? OZAKI_CONJ_TRANS : OZAKI_NO_TRANS;
    ZBlasLayout layout = {};
    if (!z_compute_layout(OZAKI_ROW_MAJOR, trans_a_rm, OZAKI_NO_TRANS,
                          n, m, k, B.ld, L21.ld, C.ld, true, layout)) {
        return -1;
    }
    if (!z_validate_buf_view(B, layout.a_phys_outer, layout.a_phys_inner) ||
        !z_validate_buf_view(L21, layout.b_phys_outer, layout.b_phys_inner) ||
        !z_validate_buf_view(C, layout.c_phys_outer, layout.c_phys_inner)) {
        return -1;
    }

    const ozaki_complex64_t alpha = {-1.0, 0.0};
    const ozaki_complex64_t beta  = {1.0, 0.0};
    const bool try_2m = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) ||
                        (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO && ro.s_2m > 0);
    if (!try_2m) {
        const int rc4 = run_zgemm_4m_buffers(
            ctx_, layout, n, m, k, alpha, B, L21, beta, C, ro,
            false, c_known_finite, out_c_nonfinite, start_ns, out_info);
        if (rc4 == kZgemmNonFinite) return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
        return (rc4 < 0) ? rc4 : 0;
    }

    ozaki_metal_zgemm_runtime_t rt = {};
    ZgemmMetalState *st = z_ensure_state(ctx_, rt);
    if (!st) return -3;

    std::unique_lock<std::mutex> lock(st->mutex);
    OzakiMetalZL21Encoding enc_out = {};
    int rc = run_zgemm_2m_buffers_locked(
        rt, st, layout, n, m, k, alpha, B, L21, beta, C, ro,
        nullptr, c_known_finite, out_c_nonfinite, allow_reuse ? &enc_out : nullptr,
        start_ns, out_info);
    if (rc == 0) {
        if (allow_reuse && enc_out.valid) {
            lock_ = std::move(lock);
            encoding_ = enc_out;
        }
        return 0;
    }
    lock.unlock();
    if (rc == kZgemmImbalanced && ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) {
        z_init_info(out_info);
        rc = run_zgemm_4m_buffers(
            ctx_, layout, n, m, k, alpha, B, L21, beta, C, ro,
            true, c_known_finite, out_c_nonfinite, start_ns, out_info);
        if (rc == 0) return 0;
    }
    if (rc == kZgemmNonFinite) return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
    return (rc < 0) ? rc : -1;
}

int OzakiMetalZL21Lease::update_rr(
    int r, int k,
    ozaki_metal_buf_view L21, ozaki_metal_buf_view C,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_zgemm_info_t *out_info,
    bool c_known_finite,
    bool *out_c_nonfinite) {
    const uint64_t start_ns = ozaki_mtl_now_ns();
    z_init_info(out_info);
    if (out_c_nonfinite) *out_c_nonfinite = false;

    std::unique_lock<std::mutex> lock(std::move(lock_));
    OzakiMetalZL21Encoding saved_enc = encoding_;
    encoding_ = {};

    if (!ctx_ || r < 0 || k < 0) return -1;
    ResolvedZgemmOptions ro = {};
    if (!z_resolve_options(options, ro)) return -1;
    if (r == 0 || k == 0) return 0;
    if (!z_validate_buf_view(L21, k, r) || !z_validate_buf_view(C, r, r)) return -1;

    const bool try_2m = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) ||
                        (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO && ro.s_2m > 0);
    if (!try_2m) {
        if (lock.owns_lock()) lock.unlock();
        const int rc4 = run_zherk_4m_buffers(
            ctx_, r, k, -1.0, L21, 1.0, C, ro,
            false, c_known_finite, out_c_nonfinite, start_ns, out_info);
        if (rc4 == kZgemmNonFinite) return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
        return (rc4 < 0) ? rc4 : 0;
    }

    ozaki_metal_zgemm_runtime_t rt = {};
    ZgemmMetalState *st = z_ensure_state(ctx_, rt);
    if (!st) return -3;

    if (!lock.owns_lock()) {
        lock = std::unique_lock<std::mutex>(st->mutex);
    }
    int rc = run_zherk_2m_buffers_locked(
        rt, st, r, k, -1.0, L21, 1.0, C, ro,
        saved_enc.valid ? &saved_enc : nullptr,
        c_known_finite, out_c_nonfinite, start_ns, out_info);
    lock.unlock();

    if (rc == 0) return 0;
    if (rc == kZgemmImbalanced && ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) {
        z_init_info(out_info);
        rc = run_zherk_4m_buffers(
            ctx_, r, k, -1.0, L21, 1.0, C, ro,
            true, c_known_finite, out_c_nonfinite, start_ns, out_info);
        if (rc == 0) return 0;
    }
    if (rc == kZgemmNonFinite) return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
    return (rc < 0) ? rc : -1;
}

int OzakiMetalZL21Lease::submit_right_async(
    int m, int n, int k,
    ozaki_metal_buf_view L21, ozaki_metal_buf_view U12, ozaki_metal_buf_view C,
    const ozaki_metal_zgemm_options_t *options,
    struct ozaki_metal_zgemm_async_job **out_job,
    bool c_known_finite) {
    if (!out_job) return -1;
    *out_job = nullptr;

    std::unique_lock<std::mutex> lock(std::move(lock_));
    OzakiMetalZL21Encoding saved_enc = encoding_;
    encoding_ = {};

    const uint64_t start_ns = ozaki_mtl_now_ns();
    if (!ctx_ || m < 0 || n < 0 || k < 0) return -1;
    ResolvedZgemmOptions ro = {};
    if (!z_resolve_options(options, ro)) return -1;

    /* RowMajor transpose view of ColMajor C(m, n) -= L21(m, k) * U12(k, n):
     *   C^T(n, m) -= U12^T(n, k) * L21^T(k, m) -> M_rm = n, N_rm = m, K_rm = k. */
    const int M_rm = n;
    const int N_rm = m;
    const int K_rm = k;
    ZBlasLayout layout = {};
    if (!z_compute_layout(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                          M_rm, N_rm, K_rm, U12.ld, L21.ld, C.ld, true, layout)) {
        return -1;
    }
    if (M_rm == 0 || N_rm == 0 || K_rm == 0) {
        auto *job = new (std::nothrow) ozaki_metal_zgemm_async_job();
        if (!job) return -2;
        job->already_done = true;
        job->sync_rc = 0;
        *out_job = job;
        return 0;
    }
    if (!z_validate_buf_view(U12, layout.a_phys_outer, layout.a_phys_inner) ||
        !z_validate_buf_view(L21, layout.b_phys_outer, layout.b_phys_inner) ||
        !z_validate_buf_view(C, layout.c_phys_outer, layout.c_phys_inner)) {
        return -1;
    }

    const ozaki_complex64_t alpha = {-1.0, 0.0};
    const ozaki_complex64_t beta  = {1.0, 0.0};
    const bool want_2m_fast =
        (ro.scale_mode == OZAKI_SCALE_FAST) &&
        ((ro.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) ||
         (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO && ro.s_2m > 0));

    ozaki_metal_zgemm_runtime_t rt = {};
    ZgemmMetalState *st = z_ensure_state(ctx_, rt);
    if (!st) return -3;

    auto make_sync_job = [&](bool allow_reuse_locked) -> int {
        auto *job = new (std::nothrow) ozaki_metal_zgemm_async_job();
        if (!job) return -2;
        job->already_done = true;
        if (allow_reuse_locked && want_2m_fast) {
            if (!lock.owns_lock()) lock = std::unique_lock<std::mutex>(st->mutex);
            int rc = run_zgemm_2m_buffers_locked(
                rt, st, layout, M_rm, N_rm, K_rm, alpha, U12, L21, beta, C, ro,
                saved_enc.valid ? &saved_enc : nullptr, c_known_finite, &job->sync_c_nf,
                nullptr, start_ns, &job->sync_info);
            lock.unlock();
            if (rc == kZgemmImbalanced && ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) {
                z_init_info(&job->sync_info);
                rc = run_zgemm_4m_buffers(
                    ctx_, layout, M_rm, N_rm, K_rm, alpha, U12, L21, beta, C, ro,
                    true, c_known_finite, &job->sync_c_nf, start_ns, &job->sync_info);
            }
            job->sync_rc = (rc == kZgemmNonFinite) ? OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE : ((rc < 0) ? rc : 0);
        } else {
            if (lock.owns_lock()) lock.unlock();
            job->sync_rc = ozaki_metal_zgemm_blas_buffers_sync(
                ctx_, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M_rm, N_rm, K_rm, alpha, U12, L21, beta, C, options,
                &job->sync_info, c_known_finite, &job->sync_c_nf);
        }
        *out_job = job;
        return 0;
    };

    if (!want_2m_fast) {
        return make_sync_job(false);
    }

    const int s = ro.s_2m;
    const int batch = 2 * s;
    const int m_pad = ozaki_mtl_round_up_i(M_rm, rt.tile_m);
    const int n_pad = ozaki_mtl_round_up_i(N_rm, rt.tile_n);
    const int k_pad = ozaki_mtl_round_up_i(K_rm, 32);
    const int panel_rows = z_resolve_2m_panel_rows(rt.dev, M_rm, N_rm, K_rm, batch, rt.tile_m, rt.tile_n);
    const int k_block = z_resolve_safe_k_block(rt.max_safe_k_block);
    if (panel_rows < M_rm || m_pad <= 0 || n_pad <= 0 || k_pad <= 0 ||
        (int64_t)m_pad * (int64_t)k_pad > INT32_MAX ||
        (int64_t)n_pad * (int64_t)k_pad > INT32_MAX) {
        /* 16GB fallback when full C_rem requires panel streaming */
        return make_sync_job(true);
    }

    ozaki_z2m_moduli_table_t ztbl = {};
    if (ozaki_z2m_moduli_init(s, &ztbl) != 0) return -1;
    const double log2_budget = ozaki_scaling_log2_budget(&ztbl.crt_table);
    if (!std::isfinite(log2_budget)) return -1;

    auto *job = new (std::nothrow) ozaki_metal_zgemm_async_job();
    if (!job) return -2;

    if (!lock.owns_lock()) {
        lock = std::unique_lock<std::mutex>(st->mutex);
    }
    if (st->async_in_flight) {
        delete job;
        return -1;
    }

    const bool reuse_b = z_l21_encoding_matches(
        saved_enc, L21, layout.b_vec_stride, layout.b_elem_stride,
        N_rm, K_rm, n_pad, k_pad, s, rt, k_block, layout.conj_b);
    const int eff_imbalance = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) ? ro.imbalance_delta_bits : 0;

    job->ctx = ctx_;
    job->st = st;
    job->rt = rt;
    job->layout = layout;
    job->ro = ro;
    job->M = M_rm; job->N = N_rm; job->K = K_rm;
    job->m_pad = m_pad; job->n_pad = n_pad; job->k_pad = k_pad;
    job->s = s; job->k_block = k_block;
    job->alpha = alpha; job->beta = beta;
    job->A = U12; job->B = L21; job->C = C;
    job->reuse_b = reuse_b;
    job->c_known_finite = c_known_finite;
    job->log2_budget = log2_budget;
    job->start_ns = start_ns;

    z_fill_moduli_buf(ztbl, job->mbuf);
    z_fill_crt_params(ztbl, M_rm, N_rm, job->crt_params);
    if (!z_fill_epilogue(alpha, beta, layout.c_row_stride, layout.c_col_stride, job->ep)) {
        delete job;
        return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
    }
    job->gp.M = M_rm;
    job->gp.N = N_rm;
    job->gp.M_pad = m_pad;
    job->gp.N_pad = n_pad;
    job->gp.K_pad = k_pad;
    job->gp.swizzle_log2 = z_resolve_effective_swizzle(
        rt.supports_apple10, ro.tile_swizzle_log2, ro.has_explicit_swizzle,
        M_rm, N_rm, rt.tile_m, rt.tile_n);

    @autoreleasepool {
        if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_mu, sizeof(int32_t), {M_rm}, job->workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_scan_a, sizeof(ozaki_mtl_z2m_scale_stats_t), {M_rm}, job->workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_A_mod[0], 1, {batch, m_pad, k_pad}, job->workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_C_rem[0], 1, {batch, M_rm, N_rm}, job->workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_moduli_2s, sizeof(uint32_t), {2 * OZAKI_MTL_Z2M_MAX_MODULI}, job->workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_status, sizeof(uint32_t), {4}, job->workspace) ||
            !z_reset_crt_out_nf(st, rt.dev, job->workspace)) {
            delete job;
            return -2;
        }
        if (!reuse_b) {
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_nu, sizeof(int32_t), {N_rm}, job->workspace) ||
                !ozaki_mtl_alloc_shared(rt.dev, st->buf_scan_b, sizeof(ozaki_mtl_z2m_scale_stats_t), {N_rm}, job->workspace) ||
                !ozaki_mtl_alloc_shared(rt.dev, st->buf_B_mod, 1, {batch, n_pad, k_pad}, job->workspace)) {
                delete job;
                return -2;
            }
        }
        z_fill_duplicated_moduli(st->buf_moduli_2s, ztbl);

        const uint32_t tg_threads =
            (st->pso_fused_256.maxTotalThreadsPerThreadgroup >= 256) ? 256u : 128u;
        const bool use_col_b = (!reuse_b && layout.b_vec_stride == 1u && layout.b_elem_stride > 1u && K_rm >= 32);
        uint32_t col_chunk_k = 0u, col_chunks = 0u, col_terms = 0u;
        if (use_col_b) {
            z_choose_col_chunks((uint32_t)K_rm, col_chunk_k, col_chunks, col_terms);
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_col_partials_b,
                                sizeof(ozaki_mtl_z2m_col_partial_t),
                                {(int)col_chunks, N_rm}, job->workspace)) {
                delete job;
                return -2;
            }
        }
        const uint32_t fused_terms = 2u * (((uint32_t)K_rm + tg_threads - 1u) / tg_threads);
        job->a_terms = fused_terms;
        job->b_terms = use_col_b ? col_terms : fused_terms;

        ozaki_mtl_z2m_fused_se_params_t fa = {};
        z_fill_fused_se_params(M_rm, K_rm, m_pad, k_pad, s, layout.conj_a,
                               layout.a_vec_stride, layout.a_elem_stride,
                               eff_imbalance, tg_threads, log2_budget, fa);
        ozaki_mtl_z2m_fused_se_params_t fb = {};
        ozaki_mtl_z2m_col_chunk_params_t ccb = {};
        ozaki_mtl_z2m_col_reduce_params_t crb = {};
        if (!reuse_b) {
            if (use_col_b) {
                ccb = {(uint32_t)N_rm, (uint32_t)K_rm, layout.b_vec_stride, layout.b_elem_stride,
                       col_chunk_k, col_chunks, 0u, 0u};
                z_fill_col_reduce_params((uint32_t)N_rm, (uint32_t)K_rm, col_chunks, col_terms,
                                         eff_imbalance, log2_budget, crb);
            } else {
                z_fill_fused_se_params(N_rm, K_rm, n_pad, k_pad, s, layout.conj_b,
                                       layout.b_vec_stride, layout.b_elem_stride,
                                       eff_imbalance, tg_threads, log2_budget, fb);
            }
        }

        auto *status_ptr = static_cast<uint32_t *>(st->buf_status.contents);
        status_ptr[0] = 0u;
        status_ptr[1] = 0u;

        auto with_prep_encoder = [](id<MTLCommandBuffer> cb, auto encode) {
            if (!cb) return false;
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) return false;
            const bool ok = encode(enc);
            [enc endEncoding];
            return ok;
        };

        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        bool ok = (cb != nil);
        if (ok && use_col_b) {
            ok = with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                return z_encode_col_chunked_enc(st, enc, L21.buf, st->buf_col_partials_b,
                                                ccb, L21.byte_offset);
            }) && with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                return z_encode_col_reduce_enc(st, enc, st->buf_col_partials_b,
                                               st->buf_nu, st->buf_scan_b,
                                               st->buf_status, crb);
            });
        }
        if (ok) {
            ok = with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                bool r = z_encode_fused_se_enc(st, enc, U12.buf, st->buf_mu, st->buf_scan_a,
                                               st->buf_A_mod[0], job->mbuf, st->buf_status,
                                               fa, tg_threads, U12.byte_offset);
                if (r && !reuse_b) {
                    if (use_col_b) {
                        const ozaki_mtl_z2m_encode_params_t eb = {
                            N_rm, K_rm, n_pad, k_pad, s, layout.conj_b ? 1u : 0u,
                            layout.b_vec_stride, layout.b_elem_stride, 0, 0u, (uint32_t)N_rm, 0u};
                        r = z_encode_operand_enc(st, enc, L21.buf, st->buf_nu, st->buf_B_mod,
                                                 job->mbuf, eb, st->buf_status, L21.byte_offset, 0);
                    } else {
                        r = z_encode_fused_se_enc(st, enc, L21.buf, st->buf_nu, st->buf_scan_b,
                                                  st->buf_B_mod, job->mbuf, st->buf_status,
                                                  fb, tg_threads, L21.byte_offset);
                    }
                }
                if (r && !c_known_finite) {
                    r = z_encode_finite_check_enc(st, enc, C.buf, st->buf_status,
                                                  (uint32_t)M_rm, (uint32_t)N_rm,
                                                  layout.c_row_stride, layout.c_col_stride,
                                                  C.byte_offset);
                }
                return r;
            });
        }
        if (!ok ||
            !z_encode_gemm_k_blocks(rt, cb, batch, k_block, st->buf_A_mod[0], st->buf_B_mod,
                                    st->buf_C_rem[0], st->buf_moduli_2s, job->gp, st->buf_status) ||
            !z_encode_crt_cb(st, cb, st->buf_C_rem[0], st->buf_mu, st->buf_nu,
                             C.buf, job->crt_params, job->ep, st->buf_status, 0,
                             C.byte_offset, st->buf_crt_out_nf, &job->nf_tracked)) {
            delete job;
            return -3;
        }

        st->async_in_flight = true;
        job->cb = cb;
        [cb commit];
    }

    *out_job = job;
    return 0;
}
