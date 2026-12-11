#ifndef OZAKI_METAL_INTERNAL_H
#define OZAKI_METAL_INTERNAL_H

#include "ozaki_metal.h"
#include "ozaki_zgemm.h"
#include <stdbool.h>
#include "../ozaki_cpu_threads.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#ifdef __cplusplus
#include <mutex>
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

struct ozaki_metal_async_job;

enum {
    OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE = 1,
    OZAKI_METAL_LASWP_UNTOUCHED = 1,
};

/* Wait for an asynchronously submitted Metal DGEMM job, record telemetry into
 * optional out_info, release buffer references and context busy state, and
 * destroy the job handle. Safe to call from any thread. The caller keeps ctx
 * alive through wait and must not modify active operands while the job is live. */
int ozaki_metal_async_gemm_wait(
    struct ozaki_metal_async_job *job,
    ozaki_metal_gemm_info_t *out_info);

/* C-callable internal helpers wrapping a single page-aligned shared arena
 * via Metal NoCopy (same zero-copy pattern used by Milestone 4.4 solvers) and
 * delegating directly to the MTLBuffer sync / async entry points below. */
int ozaki_metal_dgemm_blas_arena_sync(
    ozaki_metal_ctx_t *ctx,
    void *arena_ptr, size_t arena_bytes,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, size_t a_byte_offset, int lda,
    size_t b_byte_offset, int ldb,
    double beta, size_t c_byte_offset, int ldc,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info);

int ozaki_metal_async_gemm_submit_arena(
    ozaki_metal_ctx_t *ctx,
    void *arena_ptr, size_t arena_bytes,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, size_t a_byte_offset, int lda,
    size_t b_byte_offset, int ldb,
    double beta, size_t c_byte_offset, int ldc,
    const ozaki_metal_gemm_options_t *options,
    struct ozaki_metal_async_job **out_job);

/* Returns 1 if ctx's Metal device supports Apple10 (M5+), 0 otherwise. */
int ozaki_metal_supports_apple10(const ozaki_metal_ctx_t *ctx);

/* Immutable context-level Metal profile. A NULL context uses the process policy. */
ozaki_resource_profile_t ozaki_metal_resource_profile(const ozaki_metal_ctx_t *ctx);
int ozaki_metal_panel_tiled_override(void);

/* Last-context destruction and explicit trim of process-wide caches. */
void ozaki_smirnov_destroy_cached_states(void);
bool ozaki_smirnov_trim_all_idle_workspaces(void);
void ozaki_zsolver_trim_workspace(void);

/* Internal workspace-budgeted standard BLAS entry points used by FastMM Tier 1C
 * delegation. Pass ws_budget_bytes == UINT64_MAX for default unbudgeted behavior.
 * When ws_budget_bytes < UINT64_MAX, trims stale workspace on ctx, forces 3D outer
 * blocking if full-matrix workspace exceeds ws_budget_bytes, falls back to CPU
 * scaling if GPU scaling scratch would exceed remaining budget, and returns -2
 * pre-write (leaving C untouched) if even the minimum feasible 3D tile exceeds
 * ws_budget_bytes. */
__attribute__((visibility("hidden"))) int ozaki_metal_dgemm_blas_budgeted(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc,
    const ozaki_metal_gemm_options_t *options,
    uint64_t ws_budget_bytes,
    ozaki_metal_gemm_info_t *out_info);

__attribute__((visibility("hidden"))) int ozaki_metal_zgemm_blas_budgeted(
    ozaki_metal_ctx_t *ctx,
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    const ozaki_metal_zgemm_options_t *options,
    uint64_t ws_budget_bytes,
    ozaki_metal_zgemm_info_t *out_info);

/* Hidden cross-pool trim helper for the complex ZGEMM workspace on ctx.
 * Must NOT be called while holding ctx->mutex or ZgemmMetalState::mutex. */
__attribute__((visibility("hidden"))) void ozaki_metal_zgemm_trim_workspace_internal(
    ozaki_metal_ctx_t *ctx);

/* Hidden cross-pool trim helper for ctx's real GEMM + scaling workspace only.
 * Never touches ZgemmMetalState or process-global solver/FastMM caches.
 * Must NOT be called while holding ctx->mutex. */
__attribute__((visibility("hidden"))) void ozaki_metal_trim_gemm_workspace_internal(
    ozaki_metal_ctx_t *ctx);

/* Hidden admission lock helpers serializing finite-budget real & complex
 * delegation on the same context (lock order: budgeted_delegation_mutex ->
 * cross-pool trim -> own-pool mutex). Never acquired for unbudgeted calls. */
__attribute__((visibility("hidden"))) void ozaki_metal_budgeted_delegation_lock(
    ozaki_metal_ctx_t *ctx);
__attribute__((visibility("hidden"))) void ozaki_metal_budgeted_delegation_unlock(
    ozaki_metal_ctx_t *ctx);

#ifdef OZAKI_ENABLE_TEST_HOOKS
int ozaki_metal_solver_worker_join_slot_for_test(ozaki_metal_ctx_t *ctx);
uint64_t ozaki_metal_solver_worker_thread_for_test(ozaki_metal_ctx_t *ctx);
int ozaki_metal_trim_lock_order_for_test(ozaki_metal_ctx_t *ctx);
int ozaki_metal_simulate_pressure_for_test(int critical);
int ozaki_metal_pressure_retry_for_test(ozaki_metal_ctx_t *ctx);
int ozaki_metal_zgemm_pressure_retry_for_test(ozaki_metal_ctx_t *ctx);
int ozaki_metal_standard_workspace_trim_for_test(ozaki_metal_ctx_t *ctx);
int ozaki_metal_dgemm_crt_finiteness_for_test(
    ozaki_metal_ctx_t *ctx, int overflow, int *out_nonfinite, double *out_value);
int ozaki_metal_scale_cols_rowstrip_for_test(
    int K, int N, const double *B, double log2_budget, int32_t *nu_out, int *workers);
uint64_t ozaki_smirnov_cached_workspace_bytes_for_test(void);
size_t ozaki_smirnov_cached_states_for_test(void);
unsigned ozaki_smirnov_command_buffers_for_test(void);
double ozaki_smirnov_longest_command_buffer_ms_for_test(void);
int ozaki_fastmm_plan_for_test(
    int requested,
    int M, int N, int K, int s,
    int supports_apple10, int is_zgemm_2m,
    int safe_k_block, uint64_t rec_ws_bytes, uint64_t max_buf_bytes,
    int *out_resolved_algo, int *out_wino_mode, uint64_t *out_extra_bytes);
uint64_t ozaki_mxp_cached_workspace_bytes_for_test(void);
uint64_t ozaki_zmxp_cached_workspace_bytes_for_test(void);
uint64_t ozaki_zsolver_cached_workspace_bytes_for_test(void);

/* C-callable internal helpers for testing ozaki_metal_dgemm_mtl_buffers from pure C11 tests.
 * Allocates a real Shared (is_private==0) or Private (is_private!=0) MTLBuffer on ctx's
 * device and returns an owned opaque pointer released via ozaki_metal_release_buffer_for_test. */
void *ozaki_metal_alloc_buffer_for_test(
    ozaki_metal_ctx_t *ctx, size_t bytes, int is_private, void **out_contents);
void ozaki_metal_release_buffer_for_test(void *mtl_buf);
int ozaki_metal_laswp_for_test(
    ozaki_metal_ctx_t *ctx, void *buf, int rows, int ld,
    int col_begin, int gap_begin, int gap_end, int col_end,
    int k1, int k2, const int *ipiv);
int ozaki_metal_wave1_hooks_self_test_for_test(ozaki_metal_ctx_t *ctx);
void ozaki_metal_set_fail_stage_alloc_after_for_test(int n);
uint64_t ozaki_metal_standard_workspace_bytes_for_test(ozaki_metal_ctx_t *ctx);
uint64_t ozaki_metal_zgemm_workspace_bytes_for_test(ozaki_metal_ctx_t *ctx);
void ozaki_metal_set_fail_nocopy_wrap_for_test(int fail);
void ozaki_metal_zgemm_set_fail_nocopy_wrap_for_test(int fail);
void ozaki_metal_reset_live_workspace_peak_for_test(ozaki_metal_ctx_t *ctx);
void ozaki_metal_live_workspace_snapshot_for_test(
    ozaki_metal_ctx_t *ctx,
    uint64_t *out_real_bytes,
    uint64_t *out_z_bytes,
    uint64_t *out_peak_combined_bytes);
void ozaki_metal_record_live_z_workspace_for_test(
    ozaki_metal_ctx_t *ctx, uint64_t bytes);

#ifdef OZAKI_PHASE56_ABLATIONS
uint64_t ozaki_metal_laswp_count_for_test(void);
uint64_t ozaki_metal_laswp_ns_for_test(void);
uint64_t ozaki_metal_chol_l21_reuse_count_for_test(void);
uint64_t ozaki_metal_lu_l21_reuse_count_for_test(void);
/* Offsets: A_strip operand, B_strip, C_strip, A_right operand, B_right, C_right. */
int ozaki_metal_lu_l21_pair_for_test(
    ozaki_metal_ctx_t *ctx, void *buffer, int m, int strip_n, int right_n, int k, int ld,
    const size_t offsets[6], const ozaki_metal_gemm_options_t *options,
    int *strip_rc, int *submitted);
int ozaki_metal_chol_l21_pair_for_test(
    ozaki_metal_ctx_t *ctx, void *buffer, int r, int p, int k, int ld,
    size_t a_offset, size_t b_offset, size_t rp_offset, size_t rr_a_offset, size_t rr_offset,
    const ozaki_metal_gemm_options_t *options, int *rp_rc);
#endif
#endif /* OZAKI_ENABLE_TEST_HOOKS */

#ifdef __cplusplus
}

struct OzakiBudgetedDelegationGuard {
    ozaki_metal_ctx_t *ctx_;
    bool active_;

    OzakiBudgetedDelegationGuard(ozaki_metal_ctx_t *ctx, bool active)
        : ctx_(ctx), active_(ctx != nullptr && active) {
        if (active_) {
            ozaki_metal_budgeted_delegation_lock(ctx_);
        }
    }

    ~OzakiBudgetedDelegationGuard() {
        if (active_) {
            ozaki_metal_budgeted_delegation_unlock(ctx_);
        }
    }

    OzakiBudgetedDelegationGuard(const OzakiBudgetedDelegationGuard &) = delete;
    OzakiBudgetedDelegationGuard &operator=(const OzakiBudgetedDelegationGuard &) = delete;
};
#endif

#ifdef __OBJC__

struct ozaki_metal_buf_view {
    id<MTLBuffer> buf;
    size_t byte_offset; /* 8-byte aligned */
    int ld;
};

#ifdef __cplusplus
class OzakiAsyncWorker;
__attribute__((visibility("hidden"))) OzakiAsyncWorker *ozaki_metal_solver_worker(ozaki_metal_ctx_t *ctx);

/* A guarded strip update can lend the encoded A plane and shifts in slot 0
 * to the next trailing update. The lease holds the context mutex until the
 * synchronous update completes or the asynchronous job owns the slot.
 * The solver keeps the source region read-only between the two updates. */
struct OzakiMetalL21Encoding {
    id<MTLBuffer> source;
    id<MTLBuffer> status;
    size_t byte_offset;
    uint32_t vec_stride;
    uint32_t elem_stride;
    int rows;
    int k;
    int rows_pad;
    int k_pad;
    int s;
    int tile_m;
    int tile_n;
    int tile_nsg;
    int k_block;
    bool in_b_slot; /* true when cached in ctx->buf_B_mod + ctx->buf_nu (RowMajor C^T path) */
};

class OzakiMetalL21Lease {
public:
    explicit OzakiMetalL21Lease(ozaki_metal_ctx_t *ctx) : ctx_(ctx) {}

    int update_strip(ozaki_transpose_t trans_b, int m, int n, int k,
                     ozaki_metal_buf_view A, ozaki_metal_buf_view B, ozaki_metal_buf_view C,
                     const ozaki_metal_gemm_options_t *options, bool allow_reuse,
                     bool c_known_finite = false, bool *out_c_nonfinite = nullptr);
    int update_rr(int r, int k, ozaki_metal_buf_view A, ozaki_metal_buf_view C,
                  const ozaki_metal_gemm_options_t *options,
                  bool c_known_finite = false, bool *out_c_nonfinite = nullptr);
    int submit_right(int m, int n, int k,
                     ozaki_metal_buf_view A, ozaki_metal_buf_view B, ozaki_metal_buf_view C,
                     const ozaki_metal_gemm_options_t *options, ozaki_metal_async_job **out_job,
                     bool c_known_finite = false);
    /* Single-CB async submit that defers FAST shift/finiteness resolution to
     * ozaki_metal_async_gemm_wait[_ex] (returning OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE
     * from wait if any active operand is non-finite, leaving C 100% untouched). */
    int submit_right_single_cb(int m, int n, int k,
                               ozaki_metal_buf_view A, ozaki_metal_buf_view B, ozaki_metal_buf_view C,
                               const ozaki_metal_gemm_options_t *options,
                               ozaki_metal_async_job **out_job,
                               bool c_known_finite = false);

private:
    ozaki_metal_ctx_t *ctx_;
    std::unique_lock<std::mutex> lock_;
    OzakiMetalL21Encoding encoding_ = {};
};
#endif

/* Clean runtime accessor for Wave 2 ozaki_metal_zgemm.mm so it reuses ctx's
 * Metal device, queue, active GEMM pipelines, and shader directory without
 * duplicating ozaki_metal_ctx. */
struct ozaki_metal_zgemm_runtime_t {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    int supports_apple10;
    int int8_lowbit_exact_gt24;
    int max_safe_k_block;
    int tile_m;
    int tile_n;
    int tile_sg;
    id<MTLComputePipelineState> pso_gemm_mod_u8;
    id<MTLComputePipelineState> pso_gemm_mod_u8_guarded;
    id<MTLComputePipelineState> pso_gemm_mod_u8_aligned;
    id<MTLComputePipelineState> pso_gemm_mod_u8_aligned_guarded;
    id<MTLComputePipelineState> pso_gemm_mod_u8_aligned_accum;
    id<MTLComputePipelineState> pso_gemm_mod_u8_aligned_accum_guarded;
    id<MTLComputePipelineState> pso_gemm_raw_block;
    id<MTLComputePipelineState> pso_gemm_raw_block_aligned;
    id<MTLComputePipelineState> pso_reduce_i32;
    const char *lib_dir; /* Resolved shader directory (valid for lifetime of ctx) */
};

id<MTLDevice> ozaki_metal_get_device(const ozaki_metal_ctx_t *ctx);

/* Apply pivots to [col_begin, gap_begin) and [gap_end, col_end).
 * A positive result permits CPU fallback. A failed committed job may
 * have modified the matrix, so the caller must propagate its error. */
int ozaki_metal_laswp_buffer(
    ozaki_metal_ctx_t *ctx, id<MTLBuffer> buf, int rows, int ld,
    int col_begin, int gap_begin, int gap_end, int col_end,
    int k1, int k2, const int *ipiv);

int ozaki_metal_get_zgemm_runtime(
    const ozaki_metal_ctx_t *ctx,
    ozaki_metal_zgemm_runtime_t *out);

void *ozaki_metal_get_zgemm_state(ozaki_metal_ctx_t *ctx);
void ozaki_metal_set_zgemm_state(
    ozaki_metal_ctx_t *ctx,
    void *state,
    void (*destroy_fn)(void *),
    bool (*trim_fn)(void *, bool opportunistic));

int ozaki_metal_dgemm_blas_buffers_sync(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info,
    bool c_known_finite = false,
    bool *out_c_nonfinite = nullptr);

/* Lower-triangular symmetric rank-K update on pre-bound shared MTLBuffers:
 *   lower(C) <- alpha * op(A) * op(A)^T + beta * lower(C)
 * Single encode of op(A) aliased as both A_mod and B_mod, single lower-tri
 * tile-skipping syrk_lower GEMM dispatch, and lower-masked CRT writeback that
 * preserves strict upper(C) bit-for-bit with zero backup buffer.
 * OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE reports a rejected active operand
 * before any write to C. */
int ozaki_metal_dsyrk_buffers_sync(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans,
    int N, int K,
    double alpha, ozaki_metal_buf_view A,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info,
    bool c_known_finite = false,
    bool *out_c_nonfinite = nullptr);

int ozaki_metal_async_gemm_submit(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_async_job **out_job,
    bool c_known_finite = false);

int ozaki_metal_async_gemm_submit_single_cb(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_async_job **out_job,
    bool c_known_finite = false);

int ozaki_metal_async_gemm_wait_ex(
    struct ozaki_metal_async_job *job,
    ozaki_metal_gemm_info_t *out_info,
    bool *out_c_nonfinite = nullptr);

/* Pre-encoded INT8 plane helpers for 4M ZGEMM reuse (encode A_re, A_im, B_re, B_im
 * once each and run all 4 sub-DGEMMs reusing the encoded INT8 planes).
 * - ozaki_metal_encode_operand_buf: scales & encodes tight RowMajor [rows, K] FP64
 *   shared MTLBuffer into [s, rows_pad, k_pad] INT8 + [rows] int32 shifts.
 *   `is_b == 0` pads rows to active tile_m; `is_b != 0` pads rows to active tile_n.
 *   Returns 0 on success, 1 on non-finite input, <0 on error.
 * - ozaki_metal_dgemm_preencoded_sync: runs GEMM + CRT directly from pre-encoded
 *   INT8 planes + shifts onto RowMajor shared MTLBuffer C (supports beta == 0 and
 *   beta != 0; checks C finiteness before writing when beta != 0, returning 1 on
 *   non-finite C leaving C untouched).
 * - ozaki_metal_prepared_b_get_encoded: borrows the pre-encoded INT8 planes + shifts
 *   from an ozaki_metal_prepared_b_t handle. */
int ozaki_metal_encode_operand_buf(
    ozaki_metal_ctx_t *ctx,
    int rows, int K,
    ozaki_metal_buf_view src_rowmajor,
    int s, int scale_mode, int is_b,
    id<MTLBuffer> __strong *io_mod_buf,
    id<MTLBuffer> __strong *io_shift_buf,
    int *out_rows_pad, int *out_k_pad,
    uint32_t *out_host_vecs);

int ozaki_metal_dgemm_preencoded_sync(
    ozaki_metal_ctx_t *ctx,
    int M, int N, int K,
    int m_pad, int n_pad, int k_pad, int s,
    double alpha,
    id<MTLBuffer> a_mod, id<MTLBuffer> mu_buf,
    id<MTLBuffer> b_mod, id<MTLBuffer> nu_buf,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info);

int ozaki_metal_prepared_b_get_encoded(
    const ozaki_metal_prepared_b_t *pb,
    id<MTLBuffer> __strong *out_b_mod,
    id<MTLBuffer> __strong *out_nu,
    int *out_n_pad, int *out_k_pad, int *out_s);

#endif /* __OBJC__ */

#endif /* OZAKI_METAL_INTERNAL_H */
