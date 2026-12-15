#ifndef OZAKI_METAL_ZGEMM_2M_H
#define OZAKI_METAL_ZGEMM_2M_H

#include "ozaki_metal_zgemm_dispatch.h"
#include "ozaki_metal_zgemm_state.h"
#include "ozaki_metal_common.h"
#include "ozaki_metal_blocking.h"

namespace ozaki_zgemm_host {

/* ============================================================================
 * 2M GPU Execution Core (Supports Both Uncached B and Prepared-B)
 * ============================================================================ */

class __attribute__((visibility("hidden"))) Z2mTimeline {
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

template<class Encode>
inline bool with_prep_encoder(id<MTLCommandBuffer> cb, Encode encode) {
    if (!cb) return false;
    id<MTLComputeCommandEncoder> enc =
        [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (!enc) return false;
    const bool ok = encode(enc);
    [enc endEncoding];
    return ok;
}

static inline bool z_reset_crt_out_nf(ZgemmMetalState *st, id<MTLDevice> dev, uint64_t &ws) {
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

static inline bool z_l21_encoding_matches(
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
__attribute__((visibility("hidden"))) int run_zgemm_2m_buffers_locked(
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
    ozaki_metal_zgemm_info_t *out_info);

__attribute__((visibility("hidden"))) int z_resolve_2m_panel_rows(
    const ozaki_metal_zgemm_runtime_t &rt, int m, int n, int k, int batch, uint64_t fixed = 0);

__attribute__((visibility("hidden"))) bool z_estimate_2m_full_workspace_bytes(
    const ozaki_metal_zgemm_runtime_t &rt,
    const ZBlasLayout &layout,
    int M, int N, int K, int s,
    const ozaki_metal_prepared_b_zgemm_t *pb,
    const ResolvedZgemmOptions &ro,
    bool has_nocopy_a, bool has_nocopy_b, bool has_nocopy_c,
    int &panel_rows, uint64_t &out_bytes);

__attribute__((visibility("hidden"))) bool z_choose_budgeted_2m_3d_block_config(
    const ozaki_metal_zgemm_runtime_t &rt,
    int M, int N, int K, int s,
    const ResolvedZgemmOptions &ro,
    bool has_nocopy_a, bool has_nocopy_b, bool has_nocopy_c,
    uint64_t ws_budget_bytes,
    ozaki::BlockShape &out_cfg);

__attribute__((visibility("hidden"))) bool z_choose_2m_3d_block_config(
    const ozaki_metal_ctx_t *ctx,
    const ozaki_metal_zgemm_runtime_t &rt,
    int M, int N, int K, int s,
    const ozaki_metal_prepared_b_zgemm_t *pb,
    const ResolvedZgemmOptions &ro,
    ozaki::BlockShape &out_cfg);

__attribute__((visibility("hidden"))) id<MTLBuffer> z_wrap_nocopy_for_budget(
    id<MTLDevice> dev, const void *ptr, size_t bytes);

__attribute__((visibility("hidden"))) int z_run_2m_3d_blocked_locked(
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
    const ozaki::BlockShape &cfg,
    uint64_t start_ns,
    ozaki_metal_zgemm_info_t *out_info,
    uint64_t ws_budget_bytes = UINT64_MAX,
    const ozaki::BudgetedPrewrappedNoCopy *prewrapped = nullptr);

__attribute__((visibility("hidden"))) int run_zgemm_2m_gpu(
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
    uint64_t ws_budget_bytes = UINT64_MAX);

} // namespace ozaki_zgemm_host

#endif /* OZAKI_METAL_ZGEMM_2M_H */
