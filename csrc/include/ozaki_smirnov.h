#ifndef OZAKI_SMIRNOV_H
#define OZAKI_SMIRNOV_H

#include "ozaki_metal.h"
#include "ozaki_zgemm.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    OZAKI_FASTMM_ALGO_AUTO         = 0, /* Device & shape-aware optimal bit-exact selector */
    OZAKI_FASTMM_ALGO_WINOGRAD     = 1, /* 1-level Strassen-Winograd <2,2,2;7> (all slices incl. m_0=256) */
    OZAKI_FASTMM_ALGO_SMIRNOV      = 2, /* 1-level pure-dyadic Smirnov <3,3,6;40> (+ Winograd m_0=256) */
} ozaki_fastmm_algo_t;

typedef struct {
    double   total_ms;
    double   encode_ms;
    double   uv_ms;
    double   gemm_ms;
    double   accum_ms;
    double   crt_ms;
    uint64_t peak_scratch_bytes;    /* Peak extra FastMM streaming scratch bytes */
    uint64_t total_workspace_bytes; /* Peak total Metal workspace (A_mod + B_mod + C_rem + scratch) */
    int      tensor_rank;           /* 7 (Winograd), 40 (Smirnov), 0 (standard) */
    int      odd_slices_used;       /* Slices computed via exact finite-ring Smirnov */
    int      standard_slices_used;  /* Slices computed via standard O(N^3) */
    int      group_batch_slices;    /* Slices processed per streaming wave */
    int      algo_used;             /* Resolved ozaki_fastmm_algo_t (0, 1 or 2) */
    int      winograd_slices_used;  /* Slices computed via 1-level Winograd-7 (incl. m_0=256) */
} ozaki_smirnov_info_t;

/* Low-memory streaming finite-ring FastMM Metal DGEMM (default AUTO selector,
 * overridable via OZAKI_FASTMM_ALGO=auto|winograd|smirnov).
 *
 * Computes C <- alpha * A * B + beta * C (RowMajor, NoTrans, NoTrans) with
 * bit-for-bit parity (0 diffs / 0 ULP) vs ozaki_metal_dgemm_blas
 * (OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16).
 *
 * Algorithms supported over Z/mZ:
 * - Winograd <2,2,2;7>: division-free {-1,0,+1}, works on ALL moduli incl. m_0=256,
 *   with wave encoding when the full residue planes exceed the active cap.
 * - Smirnov <3,3,6;40>: dyadic reconstruction on odd moduli. The even residue
 *   uses Winograd when the quadrants fit, otherwise standard modular GEMM.
 *
 * Safety contracts:
 * - s in 1..24 (0 => default 16).
 * - Rejects NaN/Inf in alpha, beta, active A, active B, or active C (when beta != 0)
 *   returning -1 leaving C 100% untouched.
 * - Rejects C overlapping active A or B returning -1 leaving C 100% untouched.
 * - Returns 0 on success, -1 on invalid args / non-finite / overlap, -2 on OOM, -3 on GPU error. */
int ozaki_metal_dgemm_smirnov(
    ozaki_metal_ctx_t *ctx,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc,
    int s,
    ozaki_smirnov_info_t *out_info);

/* Explicit algorithm selector variant of ozaki_metal_dgemm_smirnov. */
int ozaki_metal_dgemm_fastmm(
    ozaki_metal_ctx_t *ctx,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc,
    int s,
    ozaki_fastmm_algo_t algo,
    ozaki_smirnov_info_t *out_info);

/* Low-memory streaming finite-ring FastMM Metal 2M ZGEMM (default AUTO selector).
 *
 * Computes C <- alpha * A * B + beta * C (RowMajor, NoTrans, NoTrans) over all
 * 2*s odd Gaussian-CRT 4k+1 moduli (100% FastMM coverage, 0 standard slices).
 * - s in 1..22 (0 => default 18).
 * - Bit-for-bit parity vs ozaki_metal_zgemm_blas (OZAKI_ZGEMM_ALGO_2M,
 *   imbalance_delta_bits = 0, OZAKI_SCALE_FAST). */
int ozaki_metal_zgemm_2m_smirnov(
    ozaki_metal_ctx_t *ctx,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    int s,
    ozaki_smirnov_info_t *out_info);

/* Explicit algorithm selector variant of ozaki_metal_zgemm_2m_smirnov. */
int ozaki_metal_zgemm_2m_fastmm(
    ozaki_metal_ctx_t *ctx,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    int s,
    ozaki_fastmm_algo_t algo,
    ozaki_smirnov_info_t *out_info);

/* Human-readable algorithm tag ("auto", "winograd", "smirnov"). */
const char *ozaki_fastmm_algo_name(ozaki_fastmm_algo_t algo);

/* Query the exact active GEMM tile (tile_m, tile_n) used by the FastMM runtime
 * on `ctx` (e.g., 32x32 on Apple8/M2, 64x64 on Apple10/M5 Pro). */
void ozaki_smirnov_active_tile(
    const ozaki_metal_ctx_t *ctx, int *out_tile_m, int *out_tile_n);

/* Analytical helper returning the exact extra Smirnov streaming scratch bytes
 * required for (M, N, K, s, tile_m, tile_n, is_zgemm_2m) without allocating GPU memory. */
uint64_t ozaki_smirnov_estimate_extra_scratch_bytes(
    int M, int N, int K, int s, int tile_m, int tile_n, int is_zgemm_2m);

/* Context- and algorithm-aware exact extra scratch estimate.
 * Shares the runtime memory-cap plan selection policy (context resource profile,
 * OZAKI_FASTMM_MEM_CAP_MB and OZAKI_FASTMM_BLOCK_DIM). This query takes no
 * operand pointers or leading dimensions. It assumes page-aligned zero-copy
 * (NoCopy) operand views (zero staging buffers) and reserves hardware timestamp
 * counter headroom (32 KiB) whenever a working-set cap applies; non-page-aligned
 * inputs require staging buffers at runtime and may escalate further. Returns 0
 * when OZAKI_FASTMM_ALGO_AUTO delegates to standard GEMM or when an
 * explicit algorithm cannot fit within the active cap. */
uint64_t ozaki_fastmm_estimate_extra_scratch_bytes_ctx(
    const ozaki_metal_ctx_t *ctx, int M, int N, int K, int s, int is_zgemm_2m,
    ozaki_fastmm_algo_t algo);

/* Release retained per-device FastMM Metal scratch buffers. */
void ozaki_smirnov_trim_workspace(ozaki_metal_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* OZAKI_SMIRNOV_H */
