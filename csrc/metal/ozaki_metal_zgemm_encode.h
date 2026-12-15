#ifndef OZAKI_METAL_ZGEMM_ENCODE_H
#define OZAKI_METAL_ZGEMM_ENCODE_H

#include "ozaki_metal_zgemm_state.h"
#include "ozaki_metal_shared.h"
#include "ozaki_metal_transfer.h"

namespace ozaki_zgemm_host {

__attribute__((visibility("hidden"))) int z_scan_vectors_finite_and_imbalance(
    int num_vecs, int len,
    const ozaki_complex64_t *base, size_t vec_stride, size_t elem_stride);

__attribute__((visibility("hidden"))) int32_t z_fast_shift_vector_host(
    int K, const ozaki_complex64_t *x, size_t stride, double log2_budget);

__attribute__((visibility("hidden"))) uint32_t z_finish_fast_shifts_host_terms(
    uint32_t vectors, uint32_t length, uint32_t vec_stride, uint32_t elem_stride,
    uint32_t terms_bound, const ozaki_mtl_z2m_scale_stats_t *gpu,
    const ozaki_complex64_t *values, double log2_budget, int32_t *shifts);

__attribute__((visibility("hidden"))) int z_compute_shifts_accu_host(
    int M, int N, int K,
    const ozaki_complex64_t *A, size_t a_vec, size_t a_elem,
    const ozaki_complex64_t *B, size_t b_vec, size_t b_elem,
    double log2_budget, int32_t *mu, int32_t *nu);

__attribute__((visibility("hidden"))) void z_fill_moduli_buf(const ozaki_z2m_moduli_table_t &ztbl, ozaki_mtl_z2m_moduli_buf_t &out);

__attribute__((visibility("hidden"))) void z_fill_duplicated_moduli(id<MTLBuffer> buf, const ozaki_z2m_moduli_table_t &ztbl);

__attribute__((visibility("hidden"))) void z_fill_fused_se_params(
    int rows, int cols, int rows_pad, int cols_pad, int s,
    bool conj, uint32_t vec_stride, uint32_t elem_stride,
    int imbalance_delta_bits, uint32_t tg_threads, double log2_budget,
    ozaki_mtl_z2m_fused_se_params_t &out);

__attribute__((visibility("hidden"))) void z_choose_col_chunks(
    uint32_t length, uint32_t &chunk_k, uint32_t &chunks, uint32_t &terms_bound);

__attribute__((visibility("hidden"))) void z_fill_col_reduce_params(
    uint32_t vectors, uint32_t length, uint32_t chunks, uint32_t terms_bound,
    int imbalance_delta_bits, double log2_budget,
    ozaki_mtl_z2m_col_reduce_params_t &out);

__attribute__((visibility("hidden"))) bool z_encode_col_chunked_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> vals, id<MTLBuffer> partials,
    const ozaki_mtl_z2m_col_chunk_params_t &cp,
    size_t vals_offset = 0);

__attribute__((visibility("hidden"))) bool z_encode_col_reduce_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> partials, id<MTLBuffer> shifts_out, id<MTLBuffer> scan_out,
    id<MTLBuffer> status_flag, const ozaki_mtl_z2m_col_reduce_params_t &rp);

__attribute__((visibility("hidden"))) void z_fill_crt_params(
    const ozaki_z2m_moduli_table_t &ztbl, int M, int N, ozaki_mtl_z2m_crt_params_t &out);

__attribute__((visibility("hidden"))) bool z_fill_epilogue(
    ozaki_complex64_t alpha, ozaki_complex64_t beta,
    uint32_t c_row_stride, uint32_t c_col_stride,
    ozaki_mtl_z2m_epilogue_t &ep);

__attribute__((visibility("hidden"))) bool z_encode_fused_se_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> vals, id<MTLBuffer> shifts_out, id<MTLBuffer> scan_out,
    id<MTLBuffer> out_planes, const ozaki_mtl_z2m_moduli_buf_t &mbuf,
    id<MTLBuffer> status_flag, const ozaki_mtl_z2m_fused_se_params_t &fp,
    uint32_t tg_threads, size_t vals_offset = 0);

__attribute__((visibility("hidden"))) bool z_encode_scale_only_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> vals, id<MTLBuffer> shifts_out, id<MTLBuffer> scan_out,
    id<MTLBuffer> status_flag, const ozaki_mtl_z2m_fused_se_params_t &fp,
    uint32_t tg_threads, size_t vals_offset = 0);

__attribute__((visibility("hidden"))) bool z_encode_finite_check_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> c_buf, id<MTLBuffer> status_flag,
    uint32_t rows, uint32_t cols, uint32_t row_stride, uint32_t col_stride,
    size_t c_offset = 0);

__attribute__((visibility("hidden"))) bool z_encode_finite_check_upper_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> c_buf, id<MTLBuffer> status_flag,
    uint32_t N, uint32_t row_stride, uint32_t col_stride,
    size_t c_offset = 0);

__attribute__((visibility("hidden"))) bool z_encode_operand_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> vals, id<MTLBuffer> shifts, id<MTLBuffer> out_planes,
    const ozaki_mtl_z2m_moduli_buf_t &mbuf,
    const ozaki_mtl_z2m_encode_params_t &ep,
    size_t vals_offset = 0,
    size_t shifts_offset = 0);

__attribute__((visibility("hidden"))) bool z_encode_gemm_k_blocks(
    const ozaki_metal_zgemm_runtime_t &rt, id<MTLCommandBuffer> cb,
    int batch, int k_block,
    id<MTLBuffer> a_mod, id<MTLBuffer> b_mod, id<MTLBuffer> c_rem,
    id<MTLBuffer> moduli_2s, ozaki_mtl_gemm_params_t gp,
    id<MTLBuffer> status_flag = nil,
    bool initial_accumulate = false);

__attribute__((visibility("hidden"))) bool z_encode_zherk_gemm_k_blocks(
    const ZgemmMetalState *st, const ozaki_metal_zgemm_runtime_t &rt, id<MTLCommandBuffer> cb,
    int s, int k_block,
    id<MTLBuffer> l_mod, id<MTLBuffer> c_rem,
    id<MTLBuffer> moduli_2s, ozaki_mtl_gemm_params_t gp,
    id<MTLBuffer> status_flag = nil);

__attribute__((visibility("hidden"))) bool z_encode_crt_cb(
    ZgemmMetalState *st, id<MTLCommandBuffer> cb,
    id<MTLBuffer> c_rem, id<MTLBuffer> mu_buf, id<MTLBuffer> nu_buf,
    id<MTLBuffer> c_out, const ozaki_mtl_z2m_crt_params_t &cp,
    const ozaki_mtl_z2m_epilogue_t &ep, id<MTLBuffer> status_flag = nil,
    size_t mu_offset = 0, size_t c_offset = 0,
    id<MTLBuffer> crt_out_nf = nil, bool *out_nf_tracked = nullptr,
    size_t nu_offset = 0);

__attribute__((visibility("hidden"))) bool z_encode_zherk_crt_cb(
    ZgemmMetalState *st, id<MTLCommandBuffer> cb,
    id<MTLBuffer> c_rem, id<MTLBuffer> mu_L, id<MTLBuffer> c_out,
    const ozaki_mtl_z2m_crt_params_t &cp, const ozaki_mtl_z2m_epilogue_t &ep,
    id<MTLBuffer> crt_out_nf, id<MTLBuffer> status_flag = nil, size_t c_offset = 0);

} // namespace ozaki_zgemm_host

#endif /* OZAKI_METAL_ZGEMM_ENCODE_H */
