#ifndef OZAKI_METAL_GEMM_ENCODE_H
#define OZAKI_METAL_GEMM_ENCODE_H

#include "ozaki_metal_gemm_internal.h"

namespace __attribute__((visibility("hidden"))) ozaki {
namespace gemm {

// The first K block writes, or accumulates a preceding outer panel.
// SYRK computes one triangle of a full 2D grid.
enum class ProductMode { Write, Accumulate, Lower, Upper };

bool encode_safe_k_blocks(
    const ozaki_metal_ctx_t *ctx, const ActiveTile &tile, id<MTLCommandBuffer> cb, int batch, int kb,
    id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> c, id<MTLBuffer> moduli,
    ozaki_mtl_gemm_params_t p, id<MTLBuffer> status_flag = nil,
    ProductMode mode = ProductMode::Write, bool record_pso = true,
    id<MTLBuffer> raw_scratch = nil);
bool ensure_dummy_scale_bufs(ozaki_metal_ctx_t *ctx);
bool valid_moduli_table(const ozaki_moduli_table_t *table);
void encode_cpu_padded(int rows, int cols, int rows_pad, int cols_pad, size_t row_stride,
                              size_t col_stride, const double *x, const int32_t *shifts,
                              const ozaki_moduli_table_t *table, int8_t *out);
bool encode_crt_fast_gpu(const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
                                const PanelBuffers &w, id<MTLBuffer> c_buf, size_t c_offset,
                                const PanelSlice &panel,
                                const ozaki_mtl_crt_params_t &p,
                                id<MTLBuffer> status_flag = nil,
                                id<MTLBuffer> nu_buf = nil,
                                id<MTLBuffer> mu_buf = nil,
                                size_t nu_offset = 0);
bool encode_ab_concurrent_gpu(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    int b_rows, int b_cols, int b_rows_pad, int b_cols_pad, int s,
    id<MTLBuffer> b_in, size_t b_off, uint32_t b_vec, uint32_t b_elem,
    id<MTLBuffer> b_shifts, size_t b_shifts_off, id<MTLBuffer> b_out,
    int a_rows, int a_cols, int a_rows_pad, int a_cols_pad,
    id<MTLBuffer> a_in, size_t a_off, uint32_t a_vec, uint32_t a_elem,
    id<MTLBuffer> a_shifts, size_t a_shifts_off, id<MTLBuffer> a_out,
    id<MTLBuffer> status_flag = nil);
bool all_finite_lower_strided(
    int N, const double *p, size_t row_stride, size_t col_stride);
bool encode_crt_epilogue_gpu(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    const PanelBuffers &w, id<MTLBuffer> c_buf, size_t c_offset,
    const PanelSlice &panel,
    const ozaki_mtl_crt_params_t &p, const ozaki_mtl_crt_epilogue_t &ep,
    id<MTLBuffer> status_flag = nil, id<MTLBuffer> nu_buf = nil,
    id<MTLBuffer> mu_buf = nil, bool *out_nf_tracked = nullptr,
    size_t nu_offset = 0);
bool encode_crt_epilogue_lower_gpu(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    const PanelBuffers &w, id<MTLBuffer> c_buf, size_t c_offset,
    const ozaki_mtl_crt_params_t &p, const ozaki_mtl_crt_epilogue_t &ep,
    id<MTLBuffer> mu_buf, id<MTLBuffer> nu_buf,
    id<MTLBuffer> status_flag = nil, bool *out_nf_tracked = nullptr);
bool encode_crt_epilogue_upper_gpu(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    const PanelBuffers &w, id<MTLBuffer> c_buf, size_t c_offset,
    const ozaki_mtl_crt_params_t &p, const ozaki_mtl_crt_epilogue_t &ep,
    id<MTLBuffer> mu_buf, id<MTLBuffer> nu_buf,
    id<MTLBuffer> status_flag = nil, bool *out_nf_tracked = nullptr);
bool encode_check_finite_matrix_gpu(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    id<MTLBuffer> c_buf, size_t c_offset, int M, int N, uint32_t tri_mode,
    const ozaki_mtl_crt_epilogue_t &ep, id<MTLBuffer> status_flag);
bool encode_operand_gpu(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    bool is_a, int rows, int cols, int rows_pad, int cols_pad, int s,
    id<MTLBuffer> input, size_t input_offset,
    uint32_t vec_stride, uint32_t elem_stride,
    id<MTLBuffer> shifts, size_t shifts_offset, id<MTLBuffer> output,
    id<MTLBuffer> status_flag = nil);
bool encode_fused_scale_direct_enc(
    const ozaki_metal_ctx_t *ctx, id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso, NSUInteger tg_threads,
    id<MTLBuffer> vals, size_t vals_offset,
    id<MTLBuffer> shifts_out, id<MTLBuffer> scan_out,
    id<MTLBuffer> out_planes, id<MTLBuffer> status_flag,
    const ozaki_mtl_fused_se_params_t &fp, uint32_t tg_rows);
bool encode_fused_scale_direct_cb(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    id<MTLBuffer> vals, size_t vals_offset,
    id<MTLBuffer> shifts_out, id<MTLBuffer> scan_out,
    id<MTLBuffer> out_planes, id<MTLBuffer> status_flag,
    const ozaki_mtl_fused_se_params_t &fp, uint32_t tg_rows,
    bool use_128 = false);
bool encode_trans_vec4_128_kchunk_enc(
    const ozaki_metal_ctx_t *ctx, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> vals, id<MTLBuffer> shifts, id<MTLBuffer> out_planes,
    const ozaki_mtl_encode_kchunk_params_t &kp, NSUInteger grid_x);
int cpu_neon_scale_cols_rowstrip(
    int K, int N, const double *B, size_t ldb, double log2_budget,
    std::vector<double> &scratch_sum, std::vector<double> &scratch_max,
    int32_t *nu_out, uint32_t *out_fallback_vecs);

inline int resolve_safe_k_block(const ozaki_metal_ctx_t *ctx, int requested_k_block) {
    int cap = (ctx && ctx->max_safe_k_block >= 32) ? ctx->max_safe_k_block : 1024;
    int kb = (requested_k_block > 0) ? requested_k_block : cap;
    if (kb > cap) kb = cap;
    kb = ozaki_mtl_round_up_i(kb, 32);
    if (kb > cap) kb = (cap / 32) * 32;
    if (kb < 32) kb = 32;
    return kb;
}

inline int resolve_effective_swizzle(
    const ozaki_metal_ctx_t *ctx, int requested, bool specified,
    int m, int n, int tile_m, int tile_n) {
    if (specified || requested > 0) return requested;
    if (!ctx || !ctx->supports_apple10) return 0;
    int swizzle;
    if (ozaki::parse_swizzle_env(getenv("OZAKI_TILE_SWIZZLE_LOG2"), swizzle)) return swizzle;
    return ozaki::default_swizzle(true, m, n, tile_m, tile_n);
}

inline bool has_stage_timestamps(id<MTLDevice> dev) {
    if (![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return false;
    for (id<MTLCounterSet> counters in dev.counterSets) {
        if ([counters.name isEqualToString:MTLCommonCounterSetTimestamp]) return true;
    }
    return false;
}

inline void set_moduli(id<MTLBuffer> buf, int batch, const uint16_t *moduli) {
    auto *m = static_cast<uint32_t *>(buf.contents);
    for (int t = 0; t < batch; ++t) m[t] = moduli[t];
}

inline void reset_crt_out_nf(const ozaki_metal_ctx_t *ctx) {
    if (ctx && ctx->buf_crt_out_nonfinite) {
        *static_cast<uint32_t *>(ctx->buf_crt_out_nonfinite.contents) = 0u;
    }
}

inline bool read_crt_out_nf(const ozaki_metal_ctx_t *ctx) {
    return (!ctx || !ctx->buf_crt_out_nonfinite ||
            *static_cast<const uint32_t *>(ctx->buf_crt_out_nonfinite.contents) != 0u);
}

} // namespace gemm
} // namespace ozaki

#endif
