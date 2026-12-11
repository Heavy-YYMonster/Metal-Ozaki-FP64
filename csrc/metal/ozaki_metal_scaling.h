#ifndef OZAKI_METAL_SCALING_H
#define OZAKI_METAL_SCALING_H

#import <Metal/Metal.h>

#include "ozaki.h"
#include "ozaki_metal_shared.h"

struct ozaki_metal_scaling;

struct ozaki_metal_scaling_stats {
    size_t active_bytes;
    uint32_t fast_host_vectors;
};

enum {
    OZAKI_METAL_SCALING_OK = 0,
    OZAKI_METAL_SCALING_FALLBACK = 1,
    OZAKI_METAL_SCALING_NONFINITE = 2,
    OZAKI_METAL_SCALING_AMBIGUOUS = 3,
    OZAKI_METAL_SCALING_ERROR = -3,
};

struct ozaki_metal_fast_scale_plan {
    bool valid;
    uint32_t a_vectors;
    uint32_t b_vectors;
    uint32_t length;
    uint32_t a_elem_stride;
    uint32_t a_vec_stride;
    uint32_t b_elem_stride;
    uint32_t b_vec_stride;
    uint32_t a_lane_terms;
    uint32_t b_lane_terms;
    double log2_budget;
    size_t active_bytes;
    id<MTLBuffer> status_flag;
};

struct ozaki_metal_accu_scale_plan {
    bool valid;
    bool is_u64;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    double log2_budget;
    size_t active_bytes;
    size_t max_workspace_bytes;
    id<MTLBuffer> status_flag;
    id<MTLBuffer> buf_mu;
};

ozaki_metal_scaling *ozaki_metal_scaling_create(id<MTLDevice> dev, id<MTLLibrary> lib);
void ozaki_metal_scaling_destroy(ozaki_metal_scaling *scaling);
void ozaki_metal_scaling_trim(ozaki_metal_scaling *scaling);
void ozaki_metal_scaling_trim_oversize(ozaki_metal_scaling *scaling, size_t limit);
size_t ozaki_metal_scaling_bytes(const ozaki_metal_scaling *scaling);

struct ozaki_metal_strided_view {
    id<MTLBuffer> buf;
    size_t byte_offset;    /* byte offset into buf (must be 8-byte aligned) */
    uint32_t vec_stride;   /* stride between logical vectors (rows of op(A), cols of op(B), rows of C) in doubles */
    uint32_t elem_stride;  /* stride along vector (cols of op(A), rows of op(B), cols of C) in doubles */
};

/* Input buffers are the validated, shared row-major binary64 operands. This synchronous
 * stage includes device reduction/dot products and all host completion of mu/nu. */
int ozaki_metal_gpu_shifts(
    ozaki_metal_scaling *scaling, id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pso_gemm_raw_block,
    int sm, int sn, int nsg, int max_safe_k_block,
    int M, int N, int K, id<MTLBuffer> a_f64, id<MTLBuffer> b_f64,
    const ozaki_moduli_table_t *table, ozaki_scale_mode_t mode,
    int32_t *mu, int32_t *nu, ozaki_metal_scaling_stats *stats = nullptr);

/* Strided/transposed GPU scaling with optional pre-write C0 finiteness scan (when beta != 0).
 * FAST may reuse certified A shifts, in which case only B and C0 are scanned
 * and mu remains intact. C0 always uses the original M x N dimensions.
 * Returns OZAKI_METAL_SCALING_NONFINITE if a scanned operand contains NaN/Inf. */
int ozaki_metal_gpu_shifts_strided(
    ozaki_metal_scaling *scaling, id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pso_gemm_raw_block,
    int sm, int sn, int nsg, int max_safe_k_block,
    int M, int N, int K,
    const ozaki_metal_strided_view &a_view,
    const ozaki_metal_strided_view &b_view,
    const ozaki_metal_strided_view *opt_c_finite_view, /* non-null when beta!=0: checks [M,N] C0 finite */
    const ozaki_moduli_table_t *table, ozaki_scale_mode_t mode,
    int32_t *mu, int32_t *nu, ozaki_metal_scaling_stats *stats = nullptr,
    bool reuse_fast_a = false);

/* Shared exact K-block encoding. The result is row-major [batch,M,N]. */
bool ozaki_metal_encode_raw_k_block(
    id<MTLCommandBuffer> cb, id<MTLComputePipelineState> pso,
    int sm, int sn, int nsg, int batch,
    id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> c,
    const ozaki_mtl_gemm_params_t &p);

/* Single-CB FAST GPU scaling: encodes scan + optional C0 finiteness check +
 * on-GPU shift finalizer directly onto caller's command buffer `cb`, writing
 * shifts into `buf_mu`/`buf_nu` and bitmask status into `out_plan->status_flag`
 * (bit0=NONFINITE, bit1=AMBIGUOUS). Subsequent guarded encode/GEMM/CRT kernels
 * read `out_plan->status_flag` and exit immediately if non-zero (leaving C untouched). */
int ozaki_metal_encode_fast_shifts_cb(
    ozaki_metal_scaling *scaling, id<MTLCommandBuffer> cb,
    int M, int N, int K,
    const ozaki_metal_strided_view &a_view,
    const ozaki_metal_strided_view &b_view,
    const ozaki_metal_strided_view *opt_c_finite_view,
    const ozaki_moduli_table_t *table,
    id<MTLBuffer> buf_mu, id<MTLBuffer> buf_nu,
    ozaki_metal_fast_scale_plan *out_plan);

/* Post-completion resolver for `ozaki_metal_encode_fast_shifts_cb`.
 * Returns OZAKI_METAL_SCALING_OK (all done), OZAKI_METAL_SCALING_NONFINITE (C untouched),
 * or OZAKI_METAL_SCALING_AMBIGUOUS (exact host fallback applied to mu/nu; caller replays CB2). */
int ozaki_metal_resolve_fast_shifts_cb(
    ozaki_metal_scaling *scaling,
    const ozaki_metal_fast_scale_plan &plan,
    const ozaki_metal_strided_view &a_view,
    const ozaki_metal_strided_view &b_view,
    int32_t *mu, int32_t *nu,
    ozaki_metal_scaling_stats *stats = nullptr);

/* Single-CB ACCU GPU scaling: encodes coarse exponents + optional C0 finiteness check +
 * coarse quantization + raw INT8 GEMM (private int32 fast path when K <= 65536 and
 * K_pad <= max_safe_k_block, skipping uint64 bound) + GPU row/col shift reduction directly
 * onto caller's command buffer `cb`. Writes shifts into `buf_mu`/`buf_nu` and bitmask
 * status into `out_plan->status_flag` (bit0=NONFINITE, bit1/2=AMBIGUOUS). Subsequent
 * guarded encode/GEMM/CRT kernels read `out_plan->status_flag` and exit immediately if
 * non-zero (leaving C untouched). */
int ozaki_metal_encode_accu_scale_single_cb(
    ozaki_metal_scaling *scaling, id<MTLCommandBuffer> cb,
    id<MTLComputePipelineState> pso_gemm_raw_block,
    int sm, int sn, int nsg, int max_safe_k_block,
    int M, int N, int K,
    const ozaki_metal_strided_view &a_view,
    const ozaki_metal_strided_view &b_view,
    const ozaki_metal_strided_view *opt_c_finite_view,
    const ozaki_moduli_table_t *table,
    id<MTLBuffer> buf_mu, id<MTLBuffer> buf_nu,
    ozaki_metal_accu_scale_plan *out_plan);

/* Post-completion resolver for `ozaki_metal_encode_accu_scale_single_cb`.
 * Returns OZAKI_METAL_SCALING_OK (all done), OZAKI_METAL_SCALING_NONFINITE (C untouched),
 * or OZAKI_METAL_SCALING_AMBIGUOUS (exact host resolution applied to mu/nu; caller replays CB2). */
int ozaki_metal_resolve_accu_shifts_cb(
    ozaki_metal_scaling *scaling, id<MTLCommandQueue> queue,
    const ozaki_metal_accu_scale_plan &plan,
    int32_t *mu, int32_t *nu,
    ozaki_metal_scaling_stats *stats = nullptr);

/* Internal parameter descriptor matching `ozaki_mtl_fused_se_params_t` in ozaki_encode.metal. */
struct ozaki_mtl_fused_se_params_t {
    uint32_t rows;
    uint32_t cols;
    uint32_t rows_pad;
    uint32_t cols_pad;
    uint32_t row_offset;
    uint32_t total_rows;
    uint32_t vec_stride;
    uint32_t s;
    int32_t  half_budget_int;
    float    half_budget_frac;
    float    inv_one_minus_margin;
    float    inv_one_plus_margin;
    float    fp32_margin;
    float    max_norm_square;
    uint32_t allow_gpu_accept;
    uint32_t pad0;
};
static_assert(sizeof(ozaki_mtl_fused_se_params_t) == 64, "ozaki_mtl_fused_se_params_t size mismatch");

/* Prepares scaling scratch buffers (a_scan, optional b_scan/b_partials, zeroed status_flag),
 * populates `out_plan` and `out_fused_a` (and optional `out_fused_b` when b_fused_direct is true)
 * for the pipelined fused-A + overlapped-B path. */
int ozaki_metal_prepare_fused_plan(
    ozaki_metal_scaling *scaling,
    int M, int N, int K, int M_pad, int N_pad, int K_pad, int s,
    uint32_t a_vec_stride, uint32_t b_vec_stride, uint32_t b_elem_stride,
    size_t b_byte_offset,
    bool b_on_cpu, bool b_fused_direct,
    const ozaki_moduli_table_t *table,
    ozaki_metal_fast_scale_plan *out_plan,
    ozaki_mtl_fused_se_params_t *out_fused_a,
    ozaki_mtl_fused_se_params_t *out_fused_b,
    id<MTLBuffer> __strong *out_a_scan,
    id<MTLBuffer> __strong *out_b_scan,
    uint32_t a_fused_threads = 256u);

/* Encodes B-only GPU fast scaling + finalize onto `cb` (reusing the cleared status_flag
 * prepared by `ozaki_metal_prepare_fused_plan`). */
int ozaki_metal_encode_fast_b_only_cb(
    ozaki_metal_scaling *scaling, id<MTLCommandBuffer> cb,
    const ozaki_metal_fast_scale_plan &plan,
    const ozaki_metal_strided_view &b_view,
    id<MTLBuffer> buf_nu);

/* Post-completion resolver for the pipelined fused path (raw host pointers; skips B
 * when `b_resolved_on_cpu` is true because CPU already computed exact `nu`). */
int ozaki_metal_resolve_fast_shifts_partial(
    ozaki_metal_scaling *scaling,
    const ozaki_metal_fast_scale_plan &plan,
    const double *a_host,
    const double *b_host,
    bool b_resolved_on_cpu,
    int32_t *mu, int32_t *nu,
    ozaki_metal_scaling_stats *stats = nullptr);

#endif
