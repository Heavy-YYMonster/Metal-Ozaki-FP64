#ifndef OZAKI_METAL_ZGEMM_INTERNAL_H
#define OZAKI_METAL_ZGEMM_INTERNAL_H

#include "ozaki_metal_zgemm_shared.h"

#import <Metal/Metal.h>
#include <mutex>
#include "ozaki_zgemm.h"
#include "ozaki_metal_internal.h"

/* Positive sentinel returned by internal complex buffer/ZHERK entry points when an active
 * operand is non-finite before any write to C (C is guaranteed 100% untouched). */
enum {
    OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE = 1,
};

struct ozaki_metal_zgemm_async_job;

struct OzakiMetalZL21Encoding {
    id<MTLBuffer> source = nil;
    size_t byte_offset = 0;
    uint32_t vec_stride = 0;
    uint32_t elem_stride = 0;
    int rows = 0;
    int k = 0;
    int rows_pad = 0;
    int k_pad = 0;
    int s = 0;
    int tile_m = 0;
    int tile_n = 0;
    int tile_sg = 0;
    int k_block = 0;
    bool conj = false;
    bool valid = false;
};

/* Pre-bound shared MTLBuffer entry for complex ZGEMM (zero-copy submatrix views,
 * optional c_known_finite to skip redundant C finiteness scans, and 1-bit out_c_nonfinite
 * CRT overflow tracking). Returns 0 on success, OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE (1)
 * if active operand is non-finite leaving C untouched, <0 on error. */
int ozaki_metal_zgemm_blas_buffers_sync(
    ozaki_metal_ctx_t *ctx,
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    ozaki_complex64_t beta, ozaki_metal_buf_view C,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_zgemm_info_t *out_info,
    bool c_known_finite = false,
    bool *out_c_nonfinite = nullptr);

/* Native Lower-Triangular Hermitian Rank-K update on pre-bound shared MTLBuffers (ColMajor):
 *   lower(C) <- alpha * L * L^H + beta * lower(C)
 * Encodes L ONCE (unconjugated), runs single s-plane MPP INT8 GEMM (50% fewer FLOPs vs full
 * 2M ZGEMM, 50% smaller C_rem buffer), and applies compact upper-tri 16x16 tiled CRT writeback
 * (ColMajor lower == RowMajor upper) preserving strict upper(C) bit-for-bit and diag.im on beta=1.
 * Automatically falls back to exact lower-only 4M on imbalance when zgemm_algo == AUTO.
 * Returns 0 on success, OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE (1) on pre-write non-finite, <0 on error. */
int ozaki_metal_zherk_buffers_sync(
    ozaki_metal_ctx_t *ctx,
    int N, int K,
    double alpha, ozaki_metal_buf_view L,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_zgemm_info_t *out_info,
    bool c_known_finite = false,
    bool *out_c_nonfinite = nullptr);

/* Wait for an asynchronously submitted complex ZGEMM job, resolving deferred FAST scale
 * / 2M->4M fallback if needed, populating out_info and out_c_nonfinite, and releasing the
 * job handle. Returns 0 on success, OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE (1) on non-finite, <0 on error. */
int ozaki_metal_zgemm_async_wait_ex(
    struct ozaki_metal_zgemm_async_job *job,
    ozaki_metal_zgemm_info_t *out_info,
    bool *out_c_nonfinite = nullptr);

/* Guarded L21 reuse lease across ZPOTRF (RP -> RR ZHERK) and ZGETRF (A_strip -> A_right).
 * Encodes L21 ONCE in update_strip into st->buf_B_mod + st->buf_nu (via RowMajor C^T transpose),
 * holds ZgemmMetalState::mutex until update_rr / submit_right consumes it (or releases cleanly
 * on destruction / imbalance / error). Zero deadlock with CPU panel/TRSM threads. */
class OzakiMetalZL21Lease {
public:
    explicit OzakiMetalZL21Lease(ozaki_metal_ctx_t *ctx) : ctx_(ctx) {}
    OzakiMetalZL21Lease(const OzakiMetalZL21Lease &) = delete;
    OzakiMetalZL21Lease &operator=(const OzakiMetalZL21Lease &) = delete;

    /* ColMajor strip update: C(m, n) -= L21(m, k) * op_B(k, n), caching encoded L21 in buf_B_mod.
     * trans_b is OZAKI_CONJ_TRANS for ZPOTRF RP (L21_r * L21_p^H) or OZAKI_NO_TRANS for ZGETRF (L21 * U12). */
    int update_strip(
        int trans_b, int m, int n, int k,
        ozaki_metal_buf_view L21, ozaki_metal_buf_view B, ozaki_metal_buf_view C,
        const ozaki_metal_zgemm_options_t *options,
        ozaki_metal_zgemm_info_t *out_info,
        bool allow_reuse,
        bool c_known_finite = false,
        bool *out_c_nonfinite = nullptr);

    /* ColMajor lower ZHERK: lower(C(r, r)) -= L21(r, k) * L21(r, k)^H, reusing cached L21! */
    int update_rr(
        int r, int k,
        ozaki_metal_buf_view L21, ozaki_metal_buf_view C,
        const ozaki_metal_zgemm_options_t *options,
        ozaki_metal_zgemm_info_t *out_info,
        bool c_known_finite = false,
        bool *out_c_nonfinite = nullptr);

    /* ColMajor async right update for ZGETRF: C(m, n) -= L21(m, k) * U12(k, n), reusing cached L21!
     * Submits GPU CB asynchronously (zero pre-commit stall) and returns immediately so caller can
     * overlap CPU next-panel factorization before calling ozaki_metal_zgemm_async_wait_ex. */
    int submit_right_async(
        int m, int n, int k,
        ozaki_metal_buf_view L21, ozaki_metal_buf_view U12, ozaki_metal_buf_view C,
        const ozaki_metal_zgemm_options_t *options,
        struct ozaki_metal_zgemm_async_job **out_job,
        bool c_known_finite = false);

private:
    ozaki_metal_ctx_t *ctx_;
    std::unique_lock<std::mutex> lock_;
    OzakiMetalZL21Encoding encoding_;
};

#endif /* OZAKI_METAL_ZGEMM_INTERNAL_H */
