#ifdef OZAKI_ENABLE_TEST_HOOKS
#include "ozaki_metal_zgemm_test.h"
#endif
#include "ozaki_metal_gemm_internal.h"
#include "ozaki_metal_zgemm_4m.h"
#include "ozaki_metal_zgemm_encode.h"
#include "ozaki_metal_zgemm_prepared.h"
#include "ozaki_metal_shared.h"
#include <cmath>
#include <cstring>

namespace ozaki_zgemm_host {

/* ============================================================================
 * 4M Split Re/Im Exact GPU Path (Zero-Copy Shared Buffers + GPU Deint/Epilogue)
 * ============================================================================ */

bool z_encode_4m_deint_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> src, id<MTLBuffer> out_re, id<MTLBuffer> out_im,
    id<MTLBuffer> status_flag, const ozaki_mtl_z4m_deint_params_t &p,
    size_t src_offset) {
    if (p.out_rows == 0u || p.out_cols == 0u) return true;
    const bool use_trans = (p.in_row_stride == 1u && p.in_col_stride > 1u);
    if (use_trans) {
        if (!st->pso_z4m_deint_trans || st->pso_z4m_deint_trans.maxTotalThreadsPerThreadgroup < 256) {
            return false;
        }
        [enc setComputePipelineState:st->pso_z4m_deint_trans];
        [enc setBuffer:src offset:src_offset atIndex:0];
        [enc setBuffer:out_re offset:0 atIndex:1];
        [enc setBuffer:out_im offset:0 atIndex:2];
        [enc setBuffer:status_flag offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)p.out_cols + 15u) / 16u,
                                              ((NSUInteger)p.out_rows + 15u) / 16u, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        return true;
    }
    if (!st->pso_z4m_deint_direct || st->pso_z4m_deint_direct.maxTotalThreadsPerThreadgroup < 256) {
        return false;
    }
    [enc setComputePipelineState:st->pso_z4m_deint_direct];
    [enc setBuffer:src offset:src_offset atIndex:0];
    [enc setBuffer:out_re offset:0 atIndex:1];
    [enc setBuffer:out_im offset:0 atIndex:2];
    [enc setBuffer:status_flag offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)p.out_cols, (NSUInteger)p.out_rows, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

bool z_encode_4m_add_inplace_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> dst, id<MTLBuffer> add_src, uint64_t total_elems) {
    if (total_elems == 0u) return true;
    if (!st->pso_z4m_add_inplace || st->pso_z4m_add_inplace.maxTotalThreadsPerThreadgroup < 256) {
        return false;
    }
    const uint64_t pairs = (total_elems + 1ULL) >> 1;
    [enc setComputePipelineState:st->pso_z4m_add_inplace];
    [enc setBuffer:dst offset:0 atIndex:0];
    [enc setBuffer:add_src offset:0 atIndex:1];
    [enc setBytes:&total_elems length:sizeof(total_elems) atIndex:2];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)pairs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

static bool z_encode_4m_negate_inplace_enc(
    const ZgemmMetalState *st, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> vals, uint64_t total_elems) {
    if (total_elems == 0u) return true;
    if (!st->pso_z4m_negate_inplace || st->pso_z4m_negate_inplace.maxTotalThreadsPerThreadgroup < 256) {
        return false;
    }
    const uint64_t pairs = (total_elems + 1ULL) >> 1;
    [enc setComputePipelineState:st->pso_z4m_negate_inplace];
    [enc setBuffer:vals offset:0 atIndex:0];
    [enc setBytes:&total_elems length:sizeof(total_elems) atIndex:1];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)pairs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return true;
}

bool z_encode_4m_epilogue_cb(
    const ZgemmMetalState *st, id<MTLCommandBuffer> cb,
    id<MTLBuffer> q_re, id<MTLBuffer> q_im, id<MTLBuffer> q_re_add, id<MTLBuffer> c_out,
    int M, int N, uint32_t c_row_stride, uint32_t c_col_stride,
    ozaki_complex64_t alpha, ozaki_complex64_t beta, uint32_t q_zero_flags,
    size_t c_offset) {
    if (!st->pso_z4m_epilogue || st->pso_z4m_epilogue.maxTotalThreadsPerThreadgroup < 256) {
        return false;
    }
    ozaki_mtl_z4m_epilogue_params_t p = {};
    p.M = (uint32_t)M;
    p.N = (uint32_t)N;
    p.c_row_stride = c_row_stride;
    p.c_col_stride = c_col_stride;
    const ozaki_u32pair_t ar = ozaki_f64_to_u32pair(alpha.re);
    const ozaki_u32pair_t ai = ozaki_f64_to_u32pair(alpha.im);
    const ozaki_u32pair_t br = ozaki_f64_to_u32pair(beta.re);
    const ozaki_u32pair_t bi = ozaki_f64_to_u32pair(beta.im);
    p.alpha_re_lo = ar.lo; p.alpha_re_hi = ar.hi;
    p.alpha_im_lo = ai.lo; p.alpha_im_hi = ai.hi;
    p.beta_re_lo  = br.lo; p.beta_re_hi  = br.hi;
    p.beta_im_lo  = bi.lo; p.beta_im_hi  = bi.hi;
    p.alpha_flags = ((alpha.re != 0.0) ? 1u : 0u) |
                    ((alpha.im != 0.0) ? 2u : 0u) |
                    ((alpha.re == 1.0 && alpha.im == 0.0) ? 4u : 0u);
    if (beta.re == 0.0 && beta.im == 0.0) p.beta_kind = 0u;
    else if (beta.im == 0.0) p.beta_kind = (beta.re == 1.0) ? 1u : ((beta.re == -1.0) ? 2u : 3u);
    else p.beta_kind = 4u;
    p.q_zero_flags = q_zero_flags;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    const MTLSize tg = (c_col_stride == 1u) ? MTLSizeMake(32, 8, 1) : MTLSizeMake(16, 16, 1);
    [enc setComputePipelineState:st->pso_z4m_epilogue];
    [enc setBuffer:q_re offset:0 atIndex:0];
    [enc setBuffer:q_im offset:0 atIndex:1];
    [enc setBuffer:c_out offset:c_offset atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc setBuffer:(q_re_add ? q_re_add : q_re) offset:0 atIndex:4];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)M, 1) threadsPerThreadgroup:tg];
    [enc endEncoding];
    return true;
}

/* Note: MUST NOT be called while holding ZgemmMetalState::mutex. */
int run_zgemm_4m_gpu(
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
    ozaki_metal_zgemm_info_t *out_info) {
    if (!std::isfinite(alpha.re) || !std::isfinite(alpha.im) ||
        !std::isfinite(beta.re) || !std::isfinite(beta.im)) {
        return kZgemmNonFinite;
    }

    const int s = pb ? pb->s_4m : ro.s_4m;
    if (s < 1 || s > OZAKI_MAX_MODULI) return -1;
    if (pb && (!pb->has_4m || !pb->pb_re || !pb->pb_im)) return -1;

    ozaki_metal_zgemm_runtime_t rt = {};
    ZgemmMetalState *st = z_ensure_state(ctx, rt);
    if (!st) return -3;

    const bool beta_zero = (beta.re == 0.0 && beta.im == 0.0);
    size_t mk = 0, kn = 0, mn = 0;
    if (!ozaki_mtl_checked_size(SIZE_MAX / sizeof(double), 1, {M, K}, mk) ||
        !ozaki_mtl_checked_size(SIZE_MAX / sizeof(double), 1, {K, N}, kn) ||
        !ozaki_mtl_checked_size(SIZE_MAX / sizeof(double), 1, {M, N}, mn)) {
        return -2;
    }

    const uint64_t preencode_limit = ozaki::plane_budget(rt.dev.recommendedMaxWorkingSetSize, rt.profile);
    const uint64_t limit = rt.profile == OZAKI_RESOURCE_PROFILE_PERFORMANCE ? UINT64_MAX : preencode_limit;
    Z4mScratchLease lease(st, ozaki_mtl_profile_idle_plane_limit(rt.profile));
    uint64_t ws_4m = 0;
    auto allocate = [&](id<MTLBuffer> __strong &slot, size_t elem, std::initializer_list<int> dims) {
        const uint64_t prev = ws_4m;
        return ozaki::budget_add_buf(ws_4m, rt.dev.maxBufferLength, elem, dims) &&
               ws_4m <= limit && ozaki_mtl_ensure_shared_buf(rt.dev, slot, ws_4m - prev);
    };
    int packed_a = 0, packed_b = 0, packed_c = 0;
    ozaki_metal_gemm_info_t dinfo[4] = {};
    int ran_sub_count = 0;
    uint32_t preenc_host_vecs = 0u;

    @autoreleasepool {
        if (!allocate(lease.buf_A_re, sizeof(double), {M, K}) ||
            !allocate(lease.buf_A_im, sizeof(double), {M, K}) ||
            !allocate(lease.buf_Q_re, sizeof(double), {M, N}) ||
            !allocate(lease.buf_Q_im, sizeof(double), {M, N}) ||
            !allocate(lease.buf_status, sizeof(uint32_t), {4})) {
            return -2;
        }
        if (!pb) {
            if (!allocate(lease.buf_B_re, sizeof(double), {K, N}) ||
                !allocate(lease.buf_B_im, sizeof(double), {K, N})) {
                return -2;
            }
        }

        id<MTLBuffer> nocopy_A = ozaki_mtl_wrap_nocopy_buffer(rt.dev, A_host, a_span_bytes);
        id<MTLBuffer> buf_A = nocopy_A;
        uint32_t a_in_row = layout.a_vec_stride;
        uint32_t a_in_col = layout.a_elem_stride;
        if (!buf_A) {
            if (!allocate(lease.buf_A_z, sizeof(ozaki_complex64_t), {M, K})) {
                return -2;
            }
            buf_A = lease.buf_A_z;
            ozaki::pack_strided_to_tight(A_host, layout.a_phys_outer, layout.a_phys_inner, lda,
                                    static_cast<ozaki_complex64_t *>(buf_A.contents));
            a_in_row = layout.a_k_contig ? (uint32_t)K : 1u;
            a_in_col = layout.a_k_contig ? 1u : (uint32_t)M;
            packed_a = 1;
        }

        id<MTLBuffer> nocopy_B = nil;
        id<MTLBuffer> buf_B = nil;
        uint32_t b_in_row = layout.b_elem_stride; /* stride along K */
        uint32_t b_in_col = layout.b_vec_stride;  /* stride along N */
        if (!pb) {
            if (B_mtl_override) {
                buf_B = B_mtl_override;
                b_in_row = layout.b_k_contig ? 1u : (uint32_t)N;
                b_in_col = layout.b_k_contig ? (uint32_t)K : 1u;
            } else {
                nocopy_B = ozaki_mtl_wrap_nocopy_buffer(rt.dev, B_host, b_span_bytes);
                if (nocopy_B) {
                    buf_B = nocopy_B;
                } else {
                    if (!allocate(lease.buf_B_z, sizeof(ozaki_complex64_t), {K, N})) {
                        return -2;
                    }
                    buf_B = lease.buf_B_z;
                    ozaki::pack_strided_to_tight(B_host, layout.b_phys_outer, layout.b_phys_inner, ldb,
                                            static_cast<ozaki_complex64_t *>(buf_B.contents));
                    b_in_row = layout.b_k_contig ? 1u : (uint32_t)N;
                    b_in_col = layout.b_k_contig ? (uint32_t)K : 1u;
                    packed_b = 1;
                }
            }
        }

        id<MTLBuffer> nocopy_C = ozaki_mtl_wrap_nocopy_buffer(rt.dev, C_host, c_span_bytes);
        id<MTLBuffer> buf_C = nocopy_C;
        uint32_t c_gpu_row = layout.c_row_stride;
        uint32_t c_gpu_col = layout.c_col_stride;
        bool c_staged = false;
        if (!buf_C) {
            if (!allocate(lease.buf_C_z, sizeof(ozaki_complex64_t), {M, N})) {
                return -2;
            }
            buf_C = lease.buf_C_z;
            c_gpu_row = layout.c_row_major ? (uint32_t)N : 1u;
            c_gpu_col = layout.c_row_major ? 1u : (uint32_t)M;
            c_staged = true;
            packed_c = 1;
            if (!beta_zero) {
                ozaki::pack_strided_to_tight(C_host, layout.c_phys_outer, layout.c_phys_inner, ldc,
                                        static_cast<ozaki_complex64_t *>(buf_C.contents));
            }
        }

        const int m_pad_pe = ozaki_mtl_round_up_i(M, rt.tile_m);
        const int n_pad_pe = ozaki_mtl_round_up_i(N, rt.tile_n);
        const int k_pad_pe = ozaki_mtl_round_up_i(K, 32);
        bool can_preencode = ro.scale_mode == OZAKI_SCALE_FAST &&
            ozaki::z4m_preencode_fits(M, N, s, m_pad_pe, n_pad_pe, k_pad_pe, pb != nullptr,
                                      ws_4m, rt.dev.maxBufferLength, preencode_limit);
#ifdef OZAKI_ENABLE_TEST_HOOKS
        if (z_test_skip_preencode) can_preencode = false;
#endif
        /* Single concurrent GPU pass: deinterleave A (+ B if !pb; transposed [N, K] RowMajor
         * when pre-encoding so B_re^T / B_im^T hit 1-pass direct RowMajor encode!) + check C0. */
        auto *status_ptr = static_cast<uint32_t *>(lease.buf_status.contents);
        status_ptr[0] = 0u;
        status_ptr[1] = 0u;
        {
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : nil;
            if (!enc) return -3;
            const ozaki_mtl_z4m_deint_params_t pa = {
                (uint32_t)M, (uint32_t)K, a_in_row, a_in_col,
                layout.conj_a ? 1u : 0u, 1u, 2u, 0u};
            bool ok = z_encode_4m_deint_enc(st, enc, buf_A, lease.buf_A_re, lease.buf_A_im,
                                            lease.buf_status, pa);
            if (ok && !pb) {
                const ozaki_mtl_z4m_deint_params_t pb_p = can_preencode
                    ? ozaki_mtl_z4m_deint_params_t{
                        (uint32_t)N, (uint32_t)K, b_in_col, b_in_row,
                        layout.conj_b ? 1u : 0u, 4u, 8u, 0u}
                    : ozaki_mtl_z4m_deint_params_t{
                        (uint32_t)K, (uint32_t)N, b_in_row, b_in_col,
                        layout.conj_b ? 1u : 0u, 4u, 8u, 0u};
                ok = z_encode_4m_deint_enc(st, enc, buf_B, lease.buf_B_re, lease.buf_B_im,
                                           lease.buf_status, pb_p);
            }
            if (ok && !beta_zero) {
                ok = z_encode_finite_check_enc(st, enc, buf_C, lease.buf_status,
                                               (uint32_t)M, (uint32_t)N, c_gpu_row, c_gpu_col);
            }
            [enc endEncoding];
            if (!ok) return -3;
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;
        }
        if ((status_ptr[0] & OZ_ZFLAG_NONFINITE) != 0u) {
            return kZgemmNonFinite;
        }

        const uint32_t nz_mask = status_ptr[1];
        const bool has_ar = (nz_mask & 1u) != 0u;
        const bool has_ai = (nz_mask & 2u) != 0u;
        const bool has_br = pb ? pb->b_has_re : ((nz_mask & 4u) != 0u);
        const bool has_bi = pb ? pb->b_has_im : ((nz_mask & 8u) != 0u);

        ozaki_metal_gemm_options_t dopt;
        ozaki_metal_gemm_options_init(&dopt);
        dopt.s = s;
        dopt.scale_mode = (int)ro.scale_mode;
        dopt.crt_mode = (int)ro.crt_mode;
        dopt.backend = OZAKI_BACKEND_METAL;
        dopt.tile_swizzle_log2 = ro.tile_swizzle_log2;
        dopt.collect_timeline = OZAKI_METAL_TIMELINE_OFF;

        const ozaki_metal_prepared_b_t *pb_re = pb ? pb->pb_re : nullptr;
        const ozaki_metal_prepared_b_t *pb_im = pb ? pb->pb_im : nullptr;

        const bool need_rr = has_ar && has_br;
        const bool need_ii = has_ai && has_bi;
        const bool need_ri = has_ar && has_bi;
        const bool need_ir = has_ai && has_br;
        if ((need_rr && need_ii) || (need_ri && need_ir)) {
            if (!allocate(lease.buf_T, sizeof(double), {M, N})) {
                return -2;
            }
        }

        int rc = 0;
        uint32_t q_zero_flags = 0u;

        if (can_preencode && (need_rr || need_ii || need_ri || need_ir)) {
            /* Encode each needed operand once (A_re, A_im, and B_re^T, B_im^T if !pb)
             * and reuse the INT8 planes across all 4 (or pruned 1-2) sub-DGEMMs! */
            const bool need_a_re = need_rr || need_ri;
            const bool need_a_im = need_ii || need_ir;
            const bool need_b_re = need_rr || need_ir;
            const bool need_b_im = need_ii || need_ri;

            int enc_m_pad = m_pad_pe, enc_n_pad = n_pad_pe, enc_k_pad = k_pad_pe;
            id<MTLBuffer> b_re_mod = nil, b_re_nu = nil;
            id<MTLBuffer> b_im_mod = nil, b_im_nu = nil;

            auto encode_one = [&](int rows, id<MTLBuffer> src_buf, int is_b,
                                  id<MTLBuffer> __strong &mod_buf, id<MTLBuffer> __strong &sh_buf,
                                  int &out_rpad) -> int {
                uint32_t hv = 0u;
                int rpad = 0, kpad = 0;
                int erc = ozaki_metal_encode_operand_buf(
                    ctx, rows, K, {src_buf, 0, K}, s, OZAKI_SCALE_FAST, is_b,
                    &mod_buf, &sh_buf, &rpad, &kpad, &hv);
                preenc_host_vecs += hv;
                if (erc == 1) return kZgemmNonFinite;
                if (erc != 0) return erc;
                out_rpad = rpad;
                enc_k_pad = kpad;
                return ozaki::add_encoded_plane(ws_4m, rt.dev.maxBufferLength, s, rows, rpad, kpad)
                    ? 0 : -2;
            };

            if (rc == 0 && need_a_re) {
                rc = encode_one(M, lease.buf_A_re, 0, lease.buf_A_re_mod, lease.buf_mu_re, enc_m_pad);
            }
            if (rc == 0 && need_a_im) {
                rc = encode_one(M, lease.buf_A_im, 0, lease.buf_A_im_mod, lease.buf_mu_im, enc_m_pad);
            }
            if (rc == 0 && need_b_re) {
                if (pb_re) {
                    int pb_np = 0, pb_kp = 0, pb_s = 0;
                    if (ozaki_metal_prepared_b_get_encoded(
                            pb_re, &b_re_mod, &b_re_nu, &pb_np, &pb_kp, &pb_s) != 0 ||
                        pb_s != s || pb_kp != enc_k_pad) {
                        rc = -1;
                    } else {
                        enc_n_pad = pb_np;
                    }
                } else {
                    rc = encode_one(N, lease.buf_B_re, 1, lease.buf_B_re_mod, lease.buf_nu_re, enc_n_pad);
                    b_re_mod = lease.buf_B_re_mod;
                    b_re_nu  = lease.buf_nu_re;
                }
            }
            if (rc == 0 && need_b_im) {
                if (pb_im) {
                    int pb_np = 0, pb_kp = 0, pb_s = 0;
                    if (ozaki_metal_prepared_b_get_encoded(
                            pb_im, &b_im_mod, &b_im_nu, &pb_np, &pb_kp, &pb_s) != 0 ||
                        pb_s != s || pb_kp != enc_k_pad) {
                        rc = -1;
                    } else {
                        enc_n_pad = pb_np;
                    }
                } else {
                    rc = encode_one(N, lease.buf_B_im, 1, lease.buf_B_im_mod, lease.buf_nu_im, enc_n_pad);
                    b_im_mod = lease.buf_B_im_mod;
                    b_im_nu  = lease.buf_nu_im;
                }
            }

            auto run_preenc_sub = [&](double a_sc,
                                      id<MTLBuffer> a_mod, id<MTLBuffer> mu_buf,
                                      id<MTLBuffer> b_mod, id<MTLBuffer> nu_buf,
                                      id<MTLBuffer> dst_buf,
                                      ozaki_metal_gemm_info_t *info_slot) -> int {
                ++ran_sub_count;
                const int sub_rc = ozaki_metal_dgemm_preencoded_sync(
                    ctx, M, N, K, enc_m_pad, enc_n_pad, enc_k_pad, s,
                    a_sc, a_mod, mu_buf, b_mod, nu_buf,
                    0.0, {dst_buf, 0, N}, &dopt, info_slot);
                return (sub_rc == 1) ? kZgemmNonFinite : sub_rc;
            };

            /* Q_im = (+1)*(A_re @ B_im) + (+1)*(A_im @ B_re).
             * Overlap cb_add (Q_im += T) with Sub2 (A_re @ B_re -> Q_re) on the same queue:
             * Sub2 touches only (A_re_mod, B_re_mod, Q_re) — 100% disjoint from (Q_im, T)! */
            id<MTLCommandBuffer> pending_cb_add = nil;
            auto drain_cb_add = [&]() -> bool {
                if (!pending_cb_add) return true;
                [pending_cb_add waitUntilCompleted];
                const bool ok = (pending_cb_add.status == MTLCommandBufferStatusCompleted);
                pending_cb_add = nil;
                return ok;
            };

            if (rc == 0) {
                if (need_ri && need_ir) {
                    rc = run_preenc_sub(1.0, lease.buf_A_re_mod, lease.buf_mu_re,
                                        b_im_mod, b_im_nu, lease.buf_Q_im, &dinfo[2]);
                    if (rc == 0) {
                        rc = run_preenc_sub(1.0, lease.buf_A_im_mod, lease.buf_mu_im,
                                            b_re_mod, b_re_nu, lease.buf_T, &dinfo[3]);
                    }
                    if (rc == 0) {
                        id<MTLCommandBuffer> cb_add = [rt.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc_add = cb_add ? [cb_add computeCommandEncoder] : nil;
                        if (!enc_add || !z_encode_4m_add_inplace_enc(st, enc_add, lease.buf_Q_im, lease.buf_T, (uint64_t)mn)) {
                            if (enc_add) [enc_add endEncoding];
                            return -3;
                        }
                        [enc_add endEncoding];
                        [cb_add commit];
                        pending_cb_add = cb_add;
                        if (!need_rr && !drain_cb_add()) return -3;
                    }
                } else if (need_ri) {
                    rc = run_preenc_sub(1.0, lease.buf_A_re_mod, lease.buf_mu_re,
                                        b_im_mod, b_im_nu, lease.buf_Q_im, &dinfo[2]);
                } else if (need_ir) {
                    rc = run_preenc_sub(1.0, lease.buf_A_im_mod, lease.buf_mu_im,
                                        b_re_mod, b_re_nu, lease.buf_Q_im, &dinfo[3]);
                } else {
                    q_zero_flags |= 2u;
                }
            }

            /* Q_re = (+1)*(A_re @ B_re) + (-1)*(A_im @ B_im)
             * Sub1 uses alpha=-1.0, beta=0.0 -> zero-spill const_vec4_ep_pow2 CRT & exact signed-zero! */
            if (rc == 0) {
                if (need_rr && need_ii) {
                    rc = run_preenc_sub(1.0, lease.buf_A_re_mod, lease.buf_mu_re,
                                        b_re_mod, b_re_nu, lease.buf_Q_re, &dinfo[0]);
                    if (!drain_cb_add()) {
                        if (rc == 0) rc = -3;
                    }
                    if (rc == 0) {
                        rc = run_preenc_sub(-1.0, lease.buf_A_im_mod, lease.buf_mu_im,
                                            b_im_mod, b_im_nu, lease.buf_T, &dinfo[1]);
                    }
                    q_zero_flags |= 4u; /* add buf_T to Q_re inside z4m_complex_epilogue_u2 */
                } else if (need_rr) {
                    rc = run_preenc_sub(1.0, lease.buf_A_re_mod, lease.buf_mu_re,
                                        b_re_mod, b_re_nu, lease.buf_Q_re, &dinfo[0]);
                    if (!drain_cb_add() && rc == 0) rc = -3;
                } else if (need_ii) {
                    rc = run_preenc_sub(-1.0, lease.buf_A_im_mod, lease.buf_mu_im,
                                        b_im_mod, b_im_nu, lease.buf_Q_re, &dinfo[1]);
                } else {
                    q_zero_flags |= 1u;
                }
            }
            if (!drain_cb_add() && rc == 0) rc = -3;

            b_re_mod = nil; b_re_nu = nil;
            b_im_mod = nil; b_im_nu = nil;
        } else {
            /* Fallback path (ACCU scale mode, huge uncached shapes, or all-zero operands) */
            auto run_sub_dgemm_a1_b0 = [&](
                id<MTLBuffer> a_buf, id<MTLBuffer> b_buf,
                const ozaki_metal_prepared_b_t *B_pb,
                id<MTLBuffer> dst_buf, ozaki_metal_gemm_info_t *info_slot) -> int {
                ++ran_sub_count;
                // Prebound and prepared DGEMM skip 3D blocking. Delegate with the
                // remaining budget and the original tight K-by-N operand instead.
                if (limit != UINT64_MAX) {
                    const double *b = B_pb ? B_pb->b_f64_tight.data() : static_cast<const double *>(b_buf.contents);
                    return ozaki_metal_dgemm_blas_budgeted(
                        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                        1.0, static_cast<const double *>(a_buf.contents), K, b, N,
                        0.0, static_cast<double *>(dst_buf.contents), N, &dopt, limit - ws_4m, info_slot);
                }
                if (B_pb) {
                    return ozaki_metal_dgemm_prepared_b(
                        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, M, N, K,
                        1.0, static_cast<const double *>(a_buf.contents), K,
                        B_pb, 0.0, static_cast<double *>(dst_buf.contents), N, &dopt, info_slot);
                }
                const ozaki_metal_buf_view av = {a_buf, 0, K};
                const ozaki_metal_buf_view bv = {b_buf, 0, N};
                const ozaki_metal_buf_view dv = {dst_buf, 0, N};
                return ozaki_metal_dgemm_blas_buffers_sync(
                    ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                    1.0, av, bv, 0.0, dv, &dopt, info_slot);
            };

            if (need_ri && need_ir) {
                rc = run_sub_dgemm_a1_b0(lease.buf_A_re, lease.buf_B_im, pb_im, lease.buf_Q_im, &dinfo[2]);
                if (rc == 0) {
                    rc = run_sub_dgemm_a1_b0(lease.buf_A_im, lease.buf_B_re, pb_re, lease.buf_T, &dinfo[3]);
                }
            } else if (need_ri) {
                rc = run_sub_dgemm_a1_b0(lease.buf_A_re, lease.buf_B_im, pb_im, lease.buf_Q_im, &dinfo[2]);
            } else if (need_ir) {
                rc = run_sub_dgemm_a1_b0(lease.buf_A_im, lease.buf_B_re, pb_re, lease.buf_Q_im, &dinfo[3]);
            } else {
                q_zero_flags |= 2u;
            }

            /* Overlap cb_mid (Q_im += T || negate(A_im)) with Sub2 (A_re @ B_re -> Q_re):
             * Sub2 touches only (A_re, B_re, Q_re), hiding cb_mid behind Sub2's CPU scale + GPU encode! */
            id<MTLCommandBuffer> pending_cb_mid = nil;
            auto drain_cb_mid = [&]() -> bool {
                if (!pending_cb_mid) return true;
                [pending_cb_mid waitUntilCompleted];
                const bool ok = (pending_cb_mid.status == MTLCommandBufferStatusCompleted);
                pending_cb_mid = nil;
                return ok;
            };

            if (rc == 0 && ((need_ri && need_ir) || need_ii)) {
                id<MTLCommandBuffer> cb_mid = [rt.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc_mid =
                    cb_mid ? [cb_mid computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : nil;
                if (!enc_mid) return -3;
                bool ok_mid = true;
                if (need_ri && need_ir) {
                    ok_mid = z_encode_4m_add_inplace_enc(st, enc_mid, lease.buf_Q_im, lease.buf_T, (uint64_t)mn);
                }
                if (ok_mid && need_ii) {
                    ok_mid = z_encode_4m_negate_inplace_enc(st, enc_mid, lease.buf_A_im, (uint64_t)mk);
                }
                [enc_mid endEncoding];
                if (!ok_mid) return -3;
                [cb_mid commit];
                pending_cb_mid = cb_mid;
                if (!need_rr && !drain_cb_mid()) return -3;
            }

            if (rc == 0) {
                if (need_rr && need_ii) {
                    rc = run_sub_dgemm_a1_b0(lease.buf_A_re, lease.buf_B_re, pb_re, lease.buf_Q_re, &dinfo[0]);
                    if (!drain_cb_mid() && rc == 0) rc = -3;
                    if (rc == 0) {
                        rc = run_sub_dgemm_a1_b0(lease.buf_A_im, lease.buf_B_im, pb_im, lease.buf_T, &dinfo[1]);
                    }
                    q_zero_flags |= 4u;
                } else if (need_rr) {
                    rc = run_sub_dgemm_a1_b0(lease.buf_A_re, lease.buf_B_re, pb_re, lease.buf_Q_re, &dinfo[0]);
                    if (!drain_cb_mid() && rc == 0) rc = -3;
                } else if (need_ii) {
                    rc = run_sub_dgemm_a1_b0(lease.buf_A_im, lease.buf_B_im, pb_im, lease.buf_Q_re, &dinfo[1]);
                } else {
                    q_zero_flags |= 1u;
                }
            }
            if (!drain_cb_mid() && rc == 0) rc = -3;
        }
        if (rc != 0) return rc;

        /* GPU complex epilogue: C = alpha * Q + beta * C */
        {
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            if (!cb || !z_encode_4m_epilogue_cb(st, cb, lease.buf_Q_re, lease.buf_Q_im,
                                                ((q_zero_flags & 4u) != 0u) ? lease.buf_T : lease.buf_Q_re,
                                                buf_C, M, N, c_gpu_row, c_gpu_col, alpha, beta, q_zero_flags)) {
                return -3;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;
        }

        if (c_staged) {
            ozaki::unpack_tight_to_strided(static_cast<const ozaki_complex64_t *>(buf_C.contents),
                                      layout.c_phys_outer, layout.c_phys_inner, C_host, ldc);
        }
        nocopy_A = nil;
        nocopy_B = nil;
        nocopy_C = nil;
    }

    if (out_info) {
        double gpu_ms = 0.0;
        double wall_ms = 0.0;
        uint32_t host_vecs = preenc_host_vecs;
        bool all_ts = (ran_sub_count > 0);
        int first_slot = -1;
        for (int i = 0; i < 4; ++i) {
            if (dinfo[i].actual_backend != 0) {
                if (first_slot < 0) first_slot = i;
                gpu_ms += dinfo[i].profile.gemm_gpu_ms;
                wall_ms += dinfo[i].profile.gemm_wall_ms;
                all_ts &= (dinfo[i].profile.gpu_timestamps_available != 0);
                host_vecs += dinfo[i].profile.fast_host_vectors;
            }
        }
        const int ref_slot = (first_slot >= 0) ? first_slot : 0;
        out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start_ns) * 1e-6;
        out_info->profile.gemm_gpu_ms = all_ts ? gpu_ms : 0.0;
        out_info->profile.gemm_gpu_sum_ms = all_ts ? gpu_ms : 0.0;
        out_info->profile.gemm_wall_ms = wall_ms;
        out_info->profile.gpu_timestamps_available = all_ts ? 1 : 0;
        out_info->profile.gpu_timeline_comparable = 0;
        out_info->profile.effective_k_block = dinfo[ref_slot].profile.effective_k_block;
        out_info->profile.k_block_count = dinfo[ref_slot].profile.k_block_count;
        out_info->profile.actual_scale_backend =
            (first_slot >= 0) ? dinfo[ref_slot].profile.actual_scale_backend : OZAKI_METAL_GPU;
        out_info->profile.actual_encode_backend =
            (first_slot >= 0) ? dinfo[ref_slot].profile.actual_encode_backend : OZAKI_METAL_GPU;
        out_info->profile.actual_crt_backend =
            (first_slot >= 0) ? dinfo[ref_slot].profile.actual_crt_backend : OZAKI_METAL_GPU;
        out_info->profile.actual_crt_mode =
            (first_slot >= 0) ? dinfo[ref_slot].profile.actual_crt_mode : (int)ro.crt_mode;
        out_info->profile.panel_rows = M;
        out_info->profile.panel_count = (ran_sub_count > 0) ? ran_sub_count : 1;
        out_info->profile.slot_count = 1;
        out_info->profile.tile_m = dinfo[ref_slot].profile.tile_m;
        out_info->profile.tile_n = dinfo[ref_slot].profile.tile_n;
        out_info->profile.tile_simdgroups = dinfo[ref_slot].profile.tile_simdgroups;
        lease.report(ctx, out_info->profile, ws_4m, dinfo);
        out_info->profile.fast_host_vectors = host_vecs;
        out_info->actual_backend = OZAKI_BACKEND_METAL;
        out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        out_info->actual_s = s;
        out_info->actual_zgemm_algo = OZAKI_ZGEMM_ALGO_4M;
        out_info->fell_back_nonfinite = 0;
        out_info->fell_back_imbalance = fell_back_imbalance ? 1 : 0;
        out_info->packed_a = packed_a;
        out_info->packed_b = pb ? 0 : packed_b;
        out_info->packed_c = packed_c;
        out_info->pad0 = 0;
    }
    return 0;
}

} // namespace ozaki_zgemm_host
