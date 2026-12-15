#ifndef OZAKI_METAL_ZGEMM_4M_H
#define OZAKI_METAL_ZGEMM_4M_H

#include "ozaki_metal_zgemm_dispatch.h"
#include "ozaki_metal_zgemm_state.h"
#include "ozaki_metal_common.h"

namespace ozaki_zgemm_host {

/* Lock-order-safe RAII borrow/return lease for reusable 4M MTLStorageModeShared
 * scratch buffers. Never holds ZgemmMetalState::mutex across real DGEMM calls. */
struct __attribute__((visibility("hidden"))) Z4mScratchLease : Z4mBuffers {
    ZgemmMetalState *st;
    uint64_t idle_limit;

    Z4mScratchLease(ZgemmMetalState *s, uint64_t limit) : st(s), idle_limit(limit) {
        if (!st) return;
        std::lock_guard<std::mutex> lock(st->mutex);
        each([&](auto member) {
            this->*member = st->scratch.*member;
            st->scratch.*member = nil;
        });
    }
    ~Z4mScratchLease() { release(false); }
    Z4mScratchLease(const Z4mScratchLease &) = delete;
    Z4mScratchLease &operator=(const Z4mScratchLease &) = delete;

    uint64_t release(bool count_reserved) {
        if (!st) return 0;
        auto *state = st;
        st = nullptr;
        std::lock_guard<std::mutex> lock(state->mutex);
        each([&](auto member) {
            auto &src = this->*member;
            auto &dst = state->scratch.*member;
            if (src && src.length < idle_limit && src.length >= dst.length) dst = src;
            src = nil;
        });
        return count_reserved ? z_reserved_bytes(state) : 0;
    }

    // The three or four real products are sequential. Each uses scratch
    // concurrently with the decomposed complex matrices owned by this lease.
    template<size_t Count>
    void report(ozaki_metal_ctx_t *ctx, ozaki_metal_profile_t &profile, uint64_t outer,
                const ozaki_metal_gemm_info_t (&products)[Count]) {
        uint64_t peak = 0;
        for (const auto &p : products) peak = std::max(peak, p.profile.workspace_bytes);
        profile.workspace_bytes = peak > UINT64_MAX - outer ? UINT64_MAX : outer + peak;
        const uint64_t kept = release(true);
        profile.workspace_reserved_bytes = kept + ozaki_metal_real_reserved_bytes(ctx);
    }
};

__attribute__((visibility("hidden"))) bool z_encode_4m_deint_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> src, id<MTLBuffer> out_re, id<MTLBuffer> out_im,
    id<MTLBuffer> status_flag, const ozaki_mtl_z4m_deint_params_t &p,
    size_t src_offset = 0);

__attribute__((visibility("hidden"))) bool z_encode_4m_add_inplace_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> dst, id<MTLBuffer> add_src, uint64_t total_elems);

__attribute__((visibility("hidden"))) bool z_encode_4m_epilogue_cb(
    const ZgemmMetalState *st, id<MTLCommandBuffer> cb,
    id<MTLBuffer> q_re, id<MTLBuffer> q_im, id<MTLBuffer> q_re_add, id<MTLBuffer> c_out,
    int M, int N, uint32_t c_row_stride, uint32_t c_col_stride,
    ozaki_complex64_t alpha, ozaki_complex64_t beta, uint32_t q_zero_flags,
    size_t c_offset = 0);

__attribute__((visibility("hidden"))) int run_zgemm_4m_gpu(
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
    ozaki_metal_zgemm_info_t *out_info);

} // namespace ozaki_zgemm_host

#endif /* OZAKI_METAL_ZGEMM_4M_H */
