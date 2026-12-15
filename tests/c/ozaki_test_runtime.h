#ifndef OZAKI_TEST_RUNTIME_H
#define OZAKI_TEST_RUNTIME_H

// Included by ozaki_metal_internal.h in test builds, within its C linkage block.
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
uint64_t ozaki_mxp_cached_workspace_bytes_for_test(void);
uint64_t ozaki_zmxp_cached_workspace_bytes_for_test(void);
uint64_t ozaki_zsolver_cached_workspace_bytes_for_test(void);

/* DGEMM against disjoint views of a NoCopy test arena. */
int ozaki_test_dgemm_arena_sync(
    ozaki_metal_ctx_t *ctx,
    void *arena_ptr, size_t arena_bytes,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, size_t a_byte_offset, int lda,
    size_t b_byte_offset, int ldb,
    double beta, size_t c_byte_offset, int ldc,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info);

int ozaki_test_dgemm_arena_submit(
    ozaki_metal_ctx_t *ctx,
    void *arena_ptr, size_t arena_bytes,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, size_t a_byte_offset, int lda,
    size_t b_byte_offset, int ldb,
    double beta, size_t c_byte_offset, int ldc,
    const ozaki_metal_gemm_options_t *options,
    struct ozaki_metal_async_job **out_job);

/* C-callable internal helpers for testing ozaki_metal_dgemm_mtl_buffers from pure C11 tests.
 * Allocates a real Shared (is_private==0) or Private (is_private!=0) MTLBuffer on ctx's
 * device and returns an owned opaque pointer released via ozaki_metal_release_buffer_for_test. */
void *ozaki_metal_alloc_buffer_for_test(
    ozaki_metal_ctx_t *ctx, size_t bytes, int is_private, void **out_contents);
void ozaki_metal_release_buffer_for_test(void *mtl_buf);
int ozaki_metal_check_buffer_paths_for_test(ozaki_metal_ctx_t *ctx);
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

#endif
