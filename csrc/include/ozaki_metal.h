#ifndef OZAKI_METAL_H
#define OZAKI_METAL_H

#include "ozaki.h"
#include "ozaki_cpu_blas.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ozaki_metal_ctx ozaki_metal_ctx_t;

typedef enum {
    OZAKI_METAL_PIPE_HYBRID_REF = 0, /* CPU encode -> GPU MPP INT8 GEMM -> CPU CRT */
    OZAKI_METAL_PIPE_FULL_GPU   = 1  /* GPU uint2 encode -> GPU MPP INT8 GEMM -> GPU CRT/RNE */
} ozaki_metal_pipe_t;

typedef enum {
    OZAKI_METAL_TILE_AUTO       = 0, /* Apple10/M5: 128x64_4sg, Apple8/M2: 32x32_1sg */
    OZAKI_METAL_TILE_32x32_1SG  = 1,
    OZAKI_METAL_TILE_128x64_4SG = 2
} ozaki_metal_tile_t;

typedef enum {
    OZAKI_METAL_FULL_MATRIX   = 0,
    OZAKI_METAL_SERIAL_PANELS = 1,
    OZAKI_METAL_DOUBLE_BUFFER = 2
} ozaki_metal_schedule_t;

typedef enum {
    OZAKI_METAL_CPU = 0,
    OZAKI_METAL_GPU = 1
} ozaki_metal_backend_t;

typedef enum {
    OZAKI_METAL_TIMELINE_OFF = 0,
    OZAKI_METAL_TIMELINE_STAGES = 1, /* Separate command buffers for per-stage replay. */
    OZAKI_METAL_TIMELINE_FUSED  = 2  /* Production command-buffer boundaries. */
} ozaki_metal_timeline_t;

typedef enum {
    OZAKI_METAL_STAGE_VALIDATE = 0,
    OZAKI_METAL_STAGE_ALLOCATE,
    OZAKI_METAL_STAGE_INPUT_COPY,
    OZAKI_METAL_STAGE_SCALE,
    OZAKI_METAL_STAGE_ENCODE_A,
    OZAKI_METAL_STAGE_ENCODE_B,
    OZAKI_METAL_STAGE_GEMM_RAW,
    OZAKI_METAL_STAGE_GEMM_MOD_U8,
    OZAKI_METAL_STAGE_CRT,
    OZAKI_METAL_STAGE_OUTPUT,
    OZAKI_METAL_STAGE_GPU_PANEL,
    OZAKI_METAL_STAGE_SUBMIT,
    OZAKI_METAL_STAGE_WAIT,
    OZAKI_METAL_STAGE_GEMM_MOD_I32
} ozaki_metal_stage_t;

typedef enum {
    OZAKI_METAL_TIME_CPU_WALL = 0,
    OZAKI_METAL_TIME_GPU_COMMAND_BUFFER = 1,
    OZAKI_METAL_TIME_COMMAND_BUFFER_WALL = 2
} ozaki_metal_time_source_t;

typedef enum {
    OZAKI_METAL_BASELINE_RAW_I32 = 0,
    OZAKI_METAL_BASELINE_MOD_U8  = 1,
    OZAKI_METAL_BASELINE_MOD_I32 = 2 /* Block-local INT32 writeback, then a separate reduction. */
} ozaki_metal_baseline_t;

typedef struct {
    int schedule;
    int panel_rows; /* Positive for either panel schedule. Full-matrix always uses M. */
    int scale_backend;
    int encode_backend;
    int k_block_size;
    int collect_timeline;
} ozaki_metal_profile_options_t;

typedef struct {
    int stage;
    int source;
    int panel; /* -1 for call-wide work. */
    int slot;  /* -1 for call-wide work. */
    int row_begin;
    int rows;
    int rows_pad;
    /* Relative to entry. GPU intervals are valid for host overlap only when
     * gpu_timeline_comparable is set. */
    double start_ms;
    double end_ms;
} ozaki_metal_stage_event_t;

typedef struct {
    size_t count;
    const int32_t *row_indices;
    const int32_t *col_indices;
    int32_t *mu;       /* [count], optional */
    int32_t *nu;       /* [count], optional */
    uint8_t *remainders; /* [count, s], optional */
} ozaki_metal_point_samples_t;

typedef struct {
    /* The caller supplies these two fields. Zero-initialize the rest.
     * event_count is the required size, including any events beyond capacity. */
    ozaki_metal_stage_event_t *events;
    size_t event_capacity;
    size_t event_count;

    double native_total_ms;
    /* Isolated GEMM intervals exclude fused command buffers containing encode or CRT. */
    double gemm_gpu_ms;  /* GPU interval union, zero unless all timestamps are available. */
    double gemm_wall_ms; /* CPU submission through observed completion (interval union across panels). */
    int gpu_timestamps_available;
    int gpu_timeline_comparable;
    int stage_counters_available;
    int effective_k_block;
    int k_block_count; /* Per panel, including padded K. */
    int actual_scale_backend;
    int actual_encode_backend;
    int actual_crt_backend;
    int actual_crt_mode;
    int panel_rows;
    int panel_count;
    int slot_count;
    int tile_m;
    int tile_n;
    int tile_simdgroups;
    uint64_t workspace_bytes; /* Peak requested workspace, excluding user arrays. */
    uint64_t workspace_reserved_bytes; /* Retained reusable Metal buffer capacities. */
    uint64_t b_read_bytes_estimate; /* Padded B bytes per M-axis threadgroup tile. */
    uint32_t fast_host_vectors; /* Vectors refined on the host by the GPU FAST path. */
    double gemm_gpu_sum_ms; /* Durations before removing simultaneous work across slots. */
} ozaki_metal_profile_t;

int ozaki_metal_is_available(void);

ozaki_metal_ctx_t *ozaki_metal_create(
    ozaki_metal_tile_t tile_preset,
    char *err_buf,
    size_t err_cap);

/* Select a Metal resource policy for this context. NULL inherits
 * OZAKI_RESOURCE_PROFILE. The process-wide CPU policy is set independently. */
ozaki_metal_ctx_t *ozaki_metal_create_with_resource_profile(
    ozaki_metal_tile_t tile_preset, const char *profile, char *err_buf, size_t err_cap);

void ozaki_metal_destroy(ozaki_metal_ctx_t *ctx);
void ozaki_metal_trim_workspace(ozaki_metal_ctx_t *ctx);

void ozaki_metal_device_name(const ozaki_metal_ctx_t *ctx, char *buf, size_t cap);
void ozaki_metal_last_gemm_pso_name(const ozaki_metal_ctx_t *ctx, char *buf, size_t cap);
void ozaki_metal_active_tile(const ozaki_metal_ctx_t *ctx, int *sm, int *sn, int *nsg);
int ozaki_metal_max_safe_k_block(const ozaki_metal_ctx_t *ctx);
int ozaki_metal_int8_lowbit_exact_gt24(const ozaki_metal_ctx_t *ctx);
void ozaki_metal_device_memory_limits(
    const ozaki_metal_ctx_t *ctx,
    uint64_t *max_buffer_length,
    uint64_t *recommended_working_set_size);

/* Batched raw INT8 GEMM (ZGEMM-ready: batch = complex_parts * s).
 * A_mod is unpadded [batch, M, K] row-major and B_mod_nk is unpadded [batch, N, K] (NT layout).
 * C_raw_i32 receives [batch, M, N] unpadded raw int32_t sums. */
int ozaki_metal_int8_gemm_raw(
    ozaki_metal_ctx_t *ctx,
    int batch, int M, int N, int K,
    const int8_t *A_mod,
    const int8_t *B_mod_nk,
    int32_t *C_raw_i32,
    double *out_ms);

/* Batched modular INT8 GEMM with device-safe K-blocking and epilogue mod m_t -> uint8_t [batch, M, N].
 * Clamps requested k_block_size to ozaki_metal_max_safe_k_block(ctx) (<= 1024 on Apple8/non-Apple10
 * where matmul2d INT8 lowers via FP32, up to 65536 on verified Apple10/M5 hardware). */
int ozaki_metal_int8_gemm_mod_u8(
    ozaki_metal_ctx_t *ctx,
    int batch, int M, int N, int K,
    const int8_t *A_mod,
    const int8_t *B_mod_nk,
    const uint16_t *moduli,
    int k_block_size,
    uint8_t *C_rem_u8,
    double *out_ms);

/* End-to-end FP64 GEMM on Metal */
int ozaki_metal_dgemm(
    ozaki_metal_ctx_t *ctx,
    int M, int N, int K,
    const double *A, const double *B, double *C,
    int s,
    ozaki_scale_mode_t scale_mode,
    ozaki_crt_mode_t crt_mode,
    ozaki_metal_pipe_t pipe_mode,
    int k_block_size,
    ozaki_trace_t *opt_trace,
    double *out_total_ms,
    double *out_gemm_ms);

int ozaki_metal_dgemm_custom(
    ozaki_metal_ctx_t *ctx,
    int M, int N, int K,
    const double *A, const double *B, double *C,
    const ozaki_moduli_table_t *table,
    ozaki_scale_mode_t scale_mode,
    ozaki_crt_mode_t crt_mode,
    ozaki_metal_pipe_t pipe_mode,
    int k_block_size,
    int use_trace_shifts,
    ozaki_trace_t *opt_trace,
    int32_t *opt_raw_i32_out);

/* Synchronous DGEMM with independently selectable scaling and encoding.
 * A [M,K], B [K,N], and C [M,N] are disjoint row-major arrays. A single
 * context serializes calls. Destroy it after callers have released it.
 * A null options pointer selects full-matrix, CPU scaling, GPU encoding and
 * the device's safe K block. A null profile omits timing output.
 * Discard all output arrays if the operation returns an error. */
int ozaki_metal_dgemm_profile(
    ozaki_metal_ctx_t *ctx,
    int M, int N, int K,
    const double *A, const double *B, double *C,
    int s,
    ozaki_scale_mode_t scale_mode,
    ozaki_crt_mode_t crt_mode,
    const ozaki_metal_profile_options_t *options,
    ozaki_trace_t *opt_trace,
    const ozaki_metal_point_samples_t *opt_points,
    ozaki_metal_profile_t *out_profile);

/* Replay all batch planes on the same schedule, tiles and safe K blocks.
 * RAW_I32 writes each block to the same scratch [batch,rows,N] with no
 * reduction. MOD_U8 and MOD_I32 optionally return [batch,M,N] final residues.
 * Both modular baselines use moduli. */
int ozaki_metal_int8_gemm_profile(
    ozaki_metal_ctx_t *ctx,
    int batch, int M, int N, int K,
    const int8_t *A_mod,
    const int8_t *B_mod_nk,
    const uint16_t *moduli,
    ozaki_metal_baseline_t kind,
    const ozaki_metal_profile_options_t *options,
    uint8_t *opt_rem_out,
    ozaki_metal_profile_t *out_profile);

/* ============================================================================
 * Phase 4: General CBLAS-Compatible DGEMM, Batching & Chip-Aware AUTO Dispatch
 * ============================================================================ */

typedef struct {
    int      s;                    /* 1..24; 0 => default 16 */
    int      scale_mode;           /* OZAKI_SCALE_FAST=0 (tile-bounded), OZAKI_SCALE_ACCU=1 (full-matrix O(MK+NK+MN) scratch) */
    int      crt_mode;             /* OZAKI_CRT_EXACT_INT=0..DF32=4; default LIMB16=1 */
    int      backend;              /* AUTO=0, METAL=1, CPU_NEON=2, ACCELERATE=3, OPENBLAS=4, CPU_SME_NEON=6 */
    int      cpu_fallback_backend; /* 0 => AUTO environment override / Option A, or CPU backend 2/3/4/6 */
    int      schedule;             /* FULL_MATRIX=0, SERIAL_PANELS=1, DOUBLE_BUFFER=2 */
    int      panel_rows;           /* 0 => full matrix */
    int      scale_backend;        /* 0=CPU, 1=GPU (default 1=GPU) */
    int      encode_backend;       /* 0=CPU, 1=GPU (default 1=GPU) */
    int      k_block_size;         /* 0 => device safe max */
    int      tile_swizzle_log2;    /* 0 => off (default), 1..4 => 2D col-panel swizzle */
    int      collect_timeline;     /* 0=OFF, 1=STAGES, 2=FUSED */
    uint64_t auto_min_flops;       /* 0 => chip-aware default */
} ozaki_metal_gemm_options_t;

typedef struct {
    ozaki_metal_profile_t profile;
    int actual_backend;       /* ozaki_backend_t actually executed */
    int precision_semantics;  /* ozaki_precision_semantics_t */
    int actual_s;
    int fell_back_nonfinite;  /* 1 if AUTO fell back to CPU due to NaN/Inf */
    int packed_a;             /* 1 if A required staging copy */
    int packed_b;             /* 1 if B required staging copy */
    int packed_c;             /* 1 if C required staging copy */
    int pad0;
} ozaki_metal_gemm_info_t;

#if defined(__cplusplus)
static_assert(sizeof(ozaki_metal_gemm_options_t) == 56, "ozaki_metal_gemm_options_t size mismatch");
static_assert(sizeof(ozaki_metal_gemm_info_t) == sizeof(ozaki_metal_profile_t) + 32,
              "ozaki_metal_gemm_info_t size mismatch");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(ozaki_metal_gemm_options_t) == 56, "ozaki_metal_gemm_options_t size mismatch");
_Static_assert(sizeof(ozaki_metal_gemm_info_t) == sizeof(ozaki_metal_profile_t) + 32,
               "ozaki_metal_gemm_info_t size mismatch");
#endif

void ozaki_metal_gemm_options_init(ozaki_metal_gemm_options_t *opts);

/* Return-code and output-mutation contract for Phase 4/5 Metal BLAS entry points
 * (single-matrix: ozaki_metal_dgemm_blas, prepared_b, mtl_buffers;
 *  batched: ozaki_metal_dgemm_strided_batched, batch, strided_batched_mtl_buffers):
 *   0 : success.
 *  -1 : pre-write validation, aliasing, or explicit-Metal non-finite guard
 *       failure; occurs before any write (including across all slices of
 *       batched calls) and leaves C / all C slices untouched.
 *  -2 : host or Metal allocation failure.
 *       - Single-matrix calls (dgemm_blas, prepared_b, mtl_buffers): occurs
 *         pre-write and leaves C untouched.
 *       - Batched calls (strided_batched, batch, strided_batched_mtl_buffers):
 *         because slices may execute sequentially after upfront validation, a
 *         late allocation failure on a subsequent slice can leave earlier
 *         slices already updated in C; callers must treat C as potentially
 *         partially updated and must NOT retry in-place with beta != 0 without
 *         discarding or restoring C.
 *  -3 : mid-execution Metal command-buffer creation, encoding, submission, or
 *       execution failure (including multi-panel, 3D outer-blocked, and
 *       batched paths); may leave C (or earlier batch slices) partially
 *       updated — callers must treat C as indeterminate and discard or
 *       restore it before any retry (especially with beta != 0).
 * Note on scaling workspace: OZAKI_SCALE_ACCU uses full-matrix coarse scratch
 * (O(M*K + N*K + M*N), reported in profile.workspace_bytes) even when 3D outer
 * blocking is active; use OZAKI_SCALE_FAST for tile-bounded peak workspace. */
int ozaki_metal_dgemm_blas(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info);

int ozaki_metal_dgemm_strided_batched(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda, int64_t stride_a,
    const double *B, int ldb, int64_t stride_b,
    double beta, double *C, int ldc, int64_t stride_c,
    int batch_count,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info);

int ozaki_metal_dgemm_batch(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const double *const *A_array, int lda,
    const double *const *B_array, int ldb,
    double beta, double *const *C_array, int ldc,
    int batch_count,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info);

/* ============================================================================
 * Phase 5: Prepared-B Reuse & Direct MTLBuffer Entry Points
 * ============================================================================ */

typedef struct ozaki_metal_prepared_b ozaki_metal_prepared_b_t;

/* Pre-scale and pre-encode operand B into GPU-resident INT8 residue planes +
 * column shift exponents (nu) so repeated A_i @ B calls skip scale_B + encode_B.
 * Requires OZAKI_SCALE_FAST; rejects non-finite B with -1 (*out_pb = NULL).
 * Returns 0 on success, -1 on invalid args / non-finite B, -2 on OOM, -3 on GPU error. */
int ozaki_metal_prepare_b_dgemm(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order,
    ozaki_transpose_t trans_b,
    int K, int N,
    const double *B, int ldb,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_prepared_b_t **out_pb);

/* Execute C <- alpha * op(A) * op(B_prepared) + beta * C reusing cached GPU
 * B_mod and nu from `pb`. ctx, order, K, N, and s must match `pb`; scale_mode
 * must be OZAKI_SCALE_FAST. Enforces all Phase 4 pre-write non-finite and
 * C-vs-A overlap invariants. */
int ozaki_metal_dgemm_prepared_b(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order,
    ozaki_transpose_t trans_a,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const ozaki_metal_prepared_b_t *pb,
    double beta, double *C, int ldc,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info);

void ozaki_metal_prepared_b_destroy(ozaki_metal_prepared_b_t *pb);

/* Direct MTLBuffer DGEMM entry point (for MLX and other Metal runtimes).
 * mtl_buf_{a,b,c} are opaque pointers to ObjC id<MTLBuffer> objects bridged
 * without transferring ownership; active buffers must belong to ctx's MTLDevice,
 * use MTLStorageModeShared, carry 8-byte aligned offsets, cover their active
 * matrix spans, and never alias C with active A or B. */
int ozaki_metal_dgemm_mtl_buffers(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha,
    void *mtl_buf_a, size_t off_a, int lda,
    void *mtl_buf_b, size_t off_b, int ldb,
    double beta,
    void *mtl_buf_c, size_t off_c, int ldc,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info);

/* Direct MTLBuffer strided-batched DGEMM entry point (zero IOMMU re-wiring).
 * Same ownership, MTLStorageModeShared, alignment, bounds, overlap, and
 * pre-write non-finite (-1) contracts as ozaki_metal_dgemm_mtl_buffers across
 * all batch_count slices, and the same batched -2/-3 partial-update contract
 * as ozaki_metal_dgemm_strided_batched (do not retry in-place with beta != 0
 * after -2 or -3 without discarding or restoring C). */
int ozaki_metal_dgemm_strided_batched_mtl_buffers(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha,
    void *mtl_buf_a, size_t off_a, int lda, int64_t stride_a,
    void *mtl_buf_b, size_t off_b, int ldb, int64_t stride_b,
    double beta,
    void *mtl_buf_c, size_t off_c, int ldc, int64_t stride_c,
    int batch_count,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info);

#ifdef __cplusplus
}
#endif

#endif /* OZAKI_METAL_H */
