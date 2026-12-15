#include "ozaki_metal_zgemm_2m.h"
#include "ozaki_metal_zgemm_4m.h"
#include "ozaki_metal_zgemm_encode.h"
#include "ozaki_metal_shared.h"
#include "../ozaki_scaling.h"
#include <cmath>
#include <cstring>
#include <new>
#include <vector>

namespace ozaki_zgemm_host {

/* ============================================================================
 * Complex solver primitives
 *   - Pre-bound MTLBuffer ZGEMM (ozaki_metal_zgemm_blas_buffers_sync)
 *   - Native Lower-Triangular GPU ZHERK (ozaki_metal_zherk_buffers_sync)
 *   - Zero-Copy OzakiMetalZL21Lease (update_strip / update_rr / submit_right_async)
 * ============================================================================ */

static inline const ozaki_complex64_t *z_buf_view_cptr(const ozaki_metal_buf_view &v) {
    return reinterpret_cast<const ozaki_complex64_t *>(
        static_cast<const char *>(v.buf.contents) + v.byte_offset);
}

static inline ozaki_complex64_t *z_buf_view_ptr(const ozaki_metal_buf_view &v) {
    return reinterpret_cast<ozaki_complex64_t *>(
        static_cast<char *>(v.buf.contents) + v.byte_offset);
}

/* Pre-bound shared MTLBuffer 4M ZGEMM fallback. MUST NOT hold st->mutex. */
static int run_zgemm_4m_buffers(
    ozaki_metal_ctx_t *ctx,
    const ZBlasLayout &layout,
    int M, int N, int K,
    ozaki_complex64_t alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    ozaki_complex64_t beta, ozaki_metal_buf_view C,
    const ResolvedZgemmOptions &ro,
    bool fell_back_imbalance,
    bool c_known_finite,
    bool *out_c_nonfinite,
    uint64_t start_ns,
    ozaki_metal_zgemm_info_t *out_info) {
    if (!std::isfinite(alpha.re) || !std::isfinite(alpha.im) ||
        !std::isfinite(beta.re) || !std::isfinite(beta.im)) {
        return kZgemmNonFinite;
    }
    const int s = ro.s_4m;
    if (s < 1 || s > OZAKI_MAX_MODULI) return -1;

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

    Z4mScratchLease lease(st,
        ozaki_mtl_profile_idle_plane_limit(ozaki_metal_resource_profile(ctx)));
    uint64_t ws_4m = 0;
    ozaki_metal_gemm_info_t dinfo[4] = {};
    int ran_sub_count = 0;

    @autoreleasepool {
        if (!ozaki_mtl_alloc_shared(rt.dev, lease.buf_A_re, sizeof(double), {M, K}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_A_im, sizeof(double), {M, K}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_B_re, sizeof(double), {K, N}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_B_im, sizeof(double), {K, N}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_Q_re, sizeof(double), {M, N}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_Q_im, sizeof(double), {M, N}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_status, sizeof(uint32_t), {4}, ws_4m)) {
            return -2;
        }

        auto *status_ptr = static_cast<uint32_t *>(lease.buf_status.contents);
        status_ptr[0] = 0u;
        status_ptr[1] = 0u;
        {
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : nil;
            if (!enc) return -3;
            const ozaki_mtl_z4m_deint_params_t pa = {
                (uint32_t)M, (uint32_t)K, layout.a_vec_stride, layout.a_elem_stride,
                layout.conj_a ? 1u : 0u, 1u, 2u, 0u};
            const ozaki_mtl_z4m_deint_params_t pb = {
                (uint32_t)K, (uint32_t)N, layout.b_elem_stride, layout.b_vec_stride,
                layout.conj_b ? 1u : 0u, 4u, 8u, 0u};
            bool ok = z_encode_4m_deint_enc(st, enc, A.buf, lease.buf_A_re, lease.buf_A_im,
                                            lease.buf_status, pa, A.byte_offset) &&
                      z_encode_4m_deint_enc(st, enc, B.buf, lease.buf_B_re, lease.buf_B_im,
                                            lease.buf_status, pb, B.byte_offset);
            if (ok && !beta_zero && !c_known_finite) {
                ok = z_encode_finite_check_enc(st, enc, C.buf, lease.buf_status,
                                               (uint32_t)M, (uint32_t)N,
                                               layout.c_row_stride, layout.c_col_stride,
                                               C.byte_offset);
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
        const bool has_br = (nz_mask & 4u) != 0u;
        const bool has_bi = (nz_mask & 8u) != 0u;

        ozaki_metal_gemm_options_t dopt;
        ozaki_metal_gemm_options_init(&dopt);
        dopt.s = s;
        dopt.scale_mode = (int)ro.scale_mode;
        dopt.crt_mode = (int)ro.crt_mode;
        dopt.backend = OZAKI_BACKEND_METAL;
        dopt.tile_swizzle_log2 = ro.tile_swizzle_log2;
        dopt.collect_timeline = OZAKI_METAL_TIMELINE_OFF;

        const bool need_rr = has_ar && has_br;
        const bool need_ii = has_ai && has_bi;
        const bool need_ri = has_ar && has_bi;
        const bool need_ir = has_ai && has_br;
        if ((need_rr && need_ii) || (need_ri && need_ir)) {
            if (!ozaki_mtl_alloc_shared(rt.dev, lease.buf_T, sizeof(double), {M, N}, ws_4m)) {
                return -2;
            }
        }

        auto run_sub = [&](double a_sc, id<MTLBuffer> a_buf, id<MTLBuffer> b_buf,
                           double b_sc, id<MTLBuffer> dst_buf, ozaki_metal_gemm_info_t *islot) -> int {
            ++ran_sub_count;
            const int sub_rc = ozaki_metal_dgemm_blas_buffers_sync(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                a_sc, {a_buf, 0, K}, {b_buf, 0, N}, b_sc, {dst_buf, 0, N},
                &dopt, islot, true, nullptr);
            return (sub_rc == 1) ? kZgemmNonFinite : sub_rc;
        };

        int rc = 0;
        uint32_t q_zero_flags = 0u;
        if (need_ri && need_ir) {
            rc = run_sub(1.0, lease.buf_A_re, lease.buf_B_im, 0.0, lease.buf_Q_im, &dinfo[2]);
            if (rc == 0) {
                rc = run_sub(1.0, lease.buf_A_im, lease.buf_B_re, 0.0, lease.buf_T, &dinfo[3]);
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
                [cb_add waitUntilCompleted];
                if (cb_add.status != MTLCommandBufferStatusCompleted) return -3;
            }
        } else if (need_ri) {
            rc = run_sub(1.0, lease.buf_A_re, lease.buf_B_im, 0.0, lease.buf_Q_im, &dinfo[2]);
        } else if (need_ir) {
            rc = run_sub(1.0, lease.buf_A_im, lease.buf_B_re, 0.0, lease.buf_Q_im, &dinfo[3]);
        } else {
            q_zero_flags |= 2u;
        }

        if (rc == 0) {
            if (need_rr && need_ii) {
                rc = run_sub(1.0, lease.buf_A_re, lease.buf_B_re, 0.0, lease.buf_Q_re, &dinfo[0]);
                if (rc == 0) {
                    rc = run_sub(-1.0, lease.buf_A_im, lease.buf_B_im, 0.0, lease.buf_T, &dinfo[1]);
                }
                q_zero_flags |= 4u;
            } else if (need_rr) {
                rc = run_sub(1.0, lease.buf_A_re, lease.buf_B_re, 0.0, lease.buf_Q_re, &dinfo[0]);
            } else if (need_ii) {
                rc = run_sub(-1.0, lease.buf_A_im, lease.buf_B_im, 0.0, lease.buf_Q_re, &dinfo[1]);
            } else {
                q_zero_flags |= 1u;
            }
        }
        if (rc != 0) return rc;

        {
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            if (!cb || !z_encode_4m_epilogue_cb(st, cb, lease.buf_Q_re, lease.buf_Q_im,
                                                ((q_zero_flags & 4u) != 0u) ? lease.buf_T : lease.buf_Q_re,
                                                C.buf, M, N, layout.c_row_stride, layout.c_col_stride,
                                                alpha, beta, q_zero_flags, C.byte_offset)) {
                return -3;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;
        }
    }

    if (out_c_nonfinite) {
        *out_c_nonfinite = true; /* Conservative: re-check on next step after rare 4M fallback */
    }
    if (out_info) {
        out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start_ns) * 1e-6;
        lease.report(ctx, out_info->profile, ws_4m, dinfo);
        out_info->profile.panel_rows = M;
        out_info->profile.panel_count = (ran_sub_count > 0) ? ran_sub_count : 1;
        out_info->profile.slot_count = 1;
        out_info->actual_backend = OZAKI_BACKEND_METAL;
        out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        out_info->actual_s = s;
        out_info->actual_zgemm_algo = OZAKI_ZGEMM_ALGO_4M;
        out_info->fell_back_nonfinite = 0;
        out_info->fell_back_imbalance = fell_back_imbalance ? 1 : 0;
    }
    return 0;
}

} // namespace ozaki_zgemm_host

using namespace ozaki_zgemm_host;

int ozaki_metal_zgemm_blas_buffers_sync(
    ozaki_metal_ctx_t *ctx,
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    ozaki_complex64_t beta, ozaki_metal_buf_view C,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_zgemm_info_t *out_info,
    bool c_known_finite,
    bool *out_c_nonfinite) {
    const uint64_t start_ns = ozaki_mtl_now_ns();
    z_init_info(out_info);
    if (out_c_nonfinite) *out_c_nonfinite = false;
    if (!ctx) return -1;

    /* Canonicalize ColMajor to RowMajor transpose view:
     *   C^T(N, M) = alpha * op(B)^T * op(A)^T + beta * C^T
     * This gives coalesced stride-1 RowMajor CRT writes AND enables the fast
     * ep_pow2_s{15,16,18} kernels with 1-bit out_c_nonfinite tracking! */
    if (order == OZAKI_COL_MAJOR) {
        return ozaki_metal_zgemm_blas_buffers_sync(
            ctx, OZAKI_ROW_MAJOR, trans_b, trans_a,
            N, M, K, alpha, B, A, beta, C,
            options, out_info, c_known_finite, out_c_nonfinite);
    }

    const bool ab_needed = !(alpha.re == 0.0 && alpha.im == 0.0) && (K > 0);
    ZBlasLayout layout = {};
    ResolvedZgemmOptions ro = {};
    if (!layout.init(order, trans_a, trans_b, M, N, K, A.ld, B.ld, C.ld, ab_needed) ||
        !z_resolve_options(options, ro)) {
        return -1;
    }
    if (M == 0 || N == 0) return 0;

    if (!ozaki::valid_buffer<ozaki_complex64_t>(ozaki_metal_get_device(ctx), C, layout.c_phys_outer, layout.c_phys_inner)) return -1;
    if (!ab_needed) {
        const bool beta_zero = (beta.re == 0.0 && beta.im == 0.0);
        if (!std::isfinite(alpha.re) || !std::isfinite(alpha.im) ||
            !std::isfinite(beta.re) || !std::isfinite(beta.im) ||
            (!beta_zero && !c_known_finite &&
             !ozaki::all_finite_strided(M, N, z_buf_view_cptr(C), layout.c_row_stride, layout.c_col_stride))) {
            return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
        }
        return ozaki_cpu_neon_zgemm(order, trans_a, trans_b, M, N, K,
                                    alpha, nullptr, 1, nullptr, 1, beta, z_buf_view_ptr(C), C.ld);
    }
    if (!ozaki::valid_buffer<ozaki_complex64_t>(ozaki_metal_get_device(ctx), A, layout.a_phys_outer, layout.a_phys_inner) ||
        !ozaki::valid_buffer<ozaki_complex64_t>(ozaki_metal_get_device(ctx), B, layout.b_phys_outer, layout.b_phys_inner)) {
        return -1;
    }

    const bool try_2m = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) ||
                        (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO && ro.s_2m > 0);
    int rc = 0;
    if (try_2m) {
        ozaki_metal_zgemm_runtime_t rt = {};
        ZgemmMetalState *st = z_ensure_state(ctx, rt);
        if (!st) return -3;
        {
            std::lock_guard<std::mutex> lock(st->mutex);
            rc = run_zgemm_2m_buffers_locked(
                rt, st, layout, M, N, K, alpha, A, B, beta, C, ro,
                nullptr, c_known_finite, out_c_nonfinite, nullptr, start_ns, out_info);
        }
        if (rc == 0) return 0;
        if (rc == kZgemmImbalanced && ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) {
            z_init_info(out_info);
            rc = run_zgemm_4m_buffers(
                ctx, layout, M, N, K, alpha, A, B, beta, C, ro,
                true, c_known_finite, out_c_nonfinite, start_ns, out_info);
            if (rc == 0) return 0;
        }
    } else {
        rc = run_zgemm_4m_buffers(
            ctx, layout, M, N, K, alpha, A, B, beta, C, ro,
            false, c_known_finite, out_c_nonfinite, start_ns, out_info);
        if (rc == 0) return 0;
    }
    if (rc == kZgemmNonFinite) return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
    return (rc < 0) ? rc : -1;
}

namespace ozaki_zgemm_host {

/* Native 2M Lower-Triangular GPU ZHERK core (ColMajor lower == RowMajor upper).
 * Must be called with st->mutex held. */
static int run_zherk_2m_buffers_locked(
    const ozaki_metal_zgemm_runtime_t &rt,
    ZgemmMetalState *st,
    int N, int K,
    double alpha, ozaki_metal_buf_view L,
    double beta, ozaki_metal_buf_view C,
    const ResolvedZgemmOptions &ro,
    const OzakiMetalZL21Encoding *reuse_l_enc,
    bool c_known_finite,
    bool *out_c_nonfinite,
    uint64_t start_ns,
    ozaki_metal_zgemm_info_t *out_info) {
    if (st->async_in_flight) return -1;
    if (!std::isfinite(alpha) || !std::isfinite(beta)) return kZgemmNonFinite;
    if (!z_ensure_zherk_mpp_psos(st, rt)) return -3;

    const int s = ro.s_2m;
    if (s < 1 || s > OZAKI_Z2M_MAX_MODULI) return -1;

    ozaki_z2m_moduli_table_t ztbl = {};
    if (ozaki_z2m_moduli_init(s, &ztbl) != 0) return -1;
    const double log2_budget = ozaki_scaling_log2_budget(&ztbl.crt_table);
    if (!std::isfinite(log2_budget)) return -1;

    const int l_tile = std::max(rt.tile_m, rt.tile_n);
    const int n_pad = ozaki_mtl_round_up_i(N, l_tile);
    const int k_pad = ozaki_mtl_round_up_i(K, 32);
    const int k_block = z_resolve_safe_k_block(rt.max_safe_k_block);
    if (n_pad <= 0 || k_pad <= 0 || (int64_t)n_pad * (int64_t)k_pad > INT32_MAX) {
        return -1;
    }

    const bool beta_zero = (beta == 0.0);
    const bool need_c_check = (!beta_zero && !c_known_finite);
    const int eff_imbalance = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) ? ro.imbalance_delta_bits : 0;

    /* ColMajor L(N, K): vec_stride=1, elem_stride=L.ld, conj=false. */
    const uint32_t l_vec = 1u;
    const uint32_t l_elem = (uint32_t)L.ld;
    const bool reuse_l = reuse_l_enc &&
        z_l21_encoding_matches(*reuse_l_enc, L, l_vec, l_elem,
                               N, K, n_pad, k_pad, s, rt, k_block, false);

    /* RowMajor upper view of ColMajor lower C: row_stride = C.ld, col_stride = 1. */
    const uint32_t c_row_stride = (uint32_t)C.ld;
    const uint32_t c_col_stride = 1u;

    ozaki_mtl_z2m_moduli_buf_t mbuf = {};
    z_fill_moduli_buf(ztbl, mbuf);
    ozaki_mtl_z2m_crt_params_t crt_params = {};
    z_fill_crt_params(ztbl, N, N, crt_params);
    ozaki_mtl_z2m_epilogue_t ep = {};
    const ozaki_complex64_t alpha_z = {alpha, 0.0};
    const ozaki_complex64_t beta_z  = {beta, 0.0};
    if (!z_fill_epilogue(alpha_z, beta_z, c_row_stride, c_col_stride, ep)) {
        return kZgemmNonFinite;
    }

    ozaki_mtl_gemm_params_t gp = {};
    gp.M = N;
    gp.N = N;
    gp.M_pad = n_pad;
    gp.N_pad = n_pad;
    gp.K_pad = k_pad;
    gp.swizzle_log2 = z_resolve_effective_swizzle(
        rt.supports_apple10, ro.tile_swizzle_log2, ro.has_explicit_swizzle,
        N, N, rt.tile_m, rt.tile_n);

    uint64_t workspace = 0;
    uint32_t fast_host_vectors = 0;

    @autoreleasepool {
        if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_C_rem, 1, {s, N, N}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_moduli_2s, sizeof(uint32_t), {2 * OZAKI_MTL_Z2M_MAX_MODULI}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_status, sizeof(uint32_t), {4}, workspace) ||
            !z_reset_crt_out_nf(st, rt.dev, workspace)) {
            return -2;
        }
        if (!reuse_l) {
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_nu, sizeof(int32_t), {N}, workspace) ||
                !ozaki_mtl_alloc_shared(rt.dev, st->buf_scan_b, sizeof(ozaki_mtl_z2m_scale_stats_t), {N}, workspace) ||
                !ozaki_mtl_alloc_shared(rt.dev, st->buf_B_mod, 1, {2 * s, n_pad, k_pad}, workspace)) {
                return -2;
            }
        }
        z_fill_duplicated_moduli(st->buf_moduli_2s, ztbl);

        auto *status_ptr = static_cast<uint32_t *>(st->buf_status.contents);
        auto encode_l_full = [&](id<MTLComputeCommandEncoder> enc) {
            const ozaki_mtl_z2m_encode_params_t el = {
                N, K, n_pad, k_pad, s, 0u, l_vec, l_elem, 0, 0u, (uint32_t)N, 0u};
            return z_encode_operand_enc(st, enc, L.buf, st->buf_nu, st->buf_B_mod,
                                        mbuf, el, L.byte_offset, 0);
        };

        if (reuse_l) {
            /* ZERO-ENCODE FAST PATH: L_mod & mu_L are ALREADY in st->buf_B_mod & st->buf_nu! */
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            if (!cb) return -3;
            id<MTLBuffer> guard_buf = nil;
            if (need_c_check) {
                status_ptr[0] = 0u;
                status_ptr[1] = 0u;
                guard_buf = st->buf_status;
                if (!with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                        return z_encode_finite_check_upper_enc(
                            st, enc, C.buf, st->buf_status, (uint32_t)N,
                            c_row_stride, c_col_stride, C.byte_offset);
                    })) {
                    return -3;
                }
            }
            if (!z_encode_zherk_gemm_k_blocks(st, rt, cb, s, k_block, st->buf_B_mod,
                                              st->buf_C_rem, st->buf_moduli_2s, gp, guard_buf) ||
                !z_encode_zherk_crt_cb(st, cb, st->buf_C_rem, st->buf_nu, C.buf,
                                       crt_params, ep, st->buf_crt_out_nf, guard_buf, C.byte_offset)) {
                return -3;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;
            if (guard_buf && (status_ptr[0] & OZ_ZFLAG_NONFINITE) != 0u) {
                return kZgemmNonFinite;
            }
        } else if (ro.scale_mode == OZAKI_SCALE_FAST) {
            const uint32_t tg_threads =
                (st->pso_fused_256.maxTotalThreadsPerThreadgroup >= 256) ? 256u : 128u;
            const bool use_col_l = (l_elem > 1u && K >= 32);
            uint32_t col_chunk_k = 0u, col_chunks = 0u, col_terms = 0u;
            if (use_col_l) {
                z_choose_col_chunks((uint32_t)K, col_chunk_k, col_chunks, col_terms);
                if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_col_partials_b,
                                    sizeof(ozaki_mtl_z2m_col_partial_t),
                                    {(int)col_chunks, N}, workspace)) {
                    return -2;
                }
            }
            const uint32_t fused_terms = 2u * (((uint32_t)K + tg_threads - 1u) / tg_threads);
            const uint32_t l_terms = use_col_l ? col_terms : fused_terms;

            ozaki_mtl_z2m_fused_se_params_t fl = {};
            ozaki_mtl_z2m_col_chunk_params_t ccl = {};
            ozaki_mtl_z2m_col_reduce_params_t crl = {};
            if (use_col_l) {
                ccl = {(uint32_t)N, (uint32_t)K, l_vec, l_elem, col_chunk_k, col_chunks, 0u, 0u};
                z_fill_col_reduce_params((uint32_t)N, (uint32_t)K, col_chunks, col_terms,
                                         eff_imbalance, log2_budget, crl);
            } else {
                z_fill_fused_se_params(N, K, n_pad, k_pad, s, false, l_vec, l_elem,
                                       eff_imbalance, tg_threads, log2_budget, fl);
            }

            status_ptr[0] = 0u;
            status_ptr[1] = 0u;

            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            bool ok = (cb != nil);
            if (ok && use_col_l) {
                ok = with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                    return z_encode_col_chunked_enc(st, enc, L.buf, st->buf_col_partials_b,
                                                    ccl, L.byte_offset);
                }) && with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                    return z_encode_col_reduce_enc(st, enc, st->buf_col_partials_b,
                                                   st->buf_nu, st->buf_scan_b,
                                                   st->buf_status, crl);
                });
            }
            if (ok) {
                ok = with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                    bool r = use_col_l
                        ? encode_l_full(enc)
                        : z_encode_fused_se_enc(st, enc, L.buf, st->buf_nu, st->buf_scan_b,
                                                st->buf_B_mod, mbuf, st->buf_status,
                                                fl, tg_threads, L.byte_offset);
                    if (r && need_c_check) {
                        r = z_encode_finite_check_upper_enc(
                            st, enc, C.buf, st->buf_status, (uint32_t)N,
                            c_row_stride, c_col_stride, C.byte_offset);
                    }
                    return r;
                });
            }
            if (!ok ||
                !z_encode_zherk_gemm_k_blocks(st, rt, cb, s, k_block, st->buf_B_mod,
                                              st->buf_C_rem, st->buf_moduli_2s, gp, st->buf_status) ||
                !z_encode_zherk_crt_cb(st, cb, st->buf_C_rem, st->buf_nu, C.buf,
                                       crt_params, ep, st->buf_crt_out_nf, st->buf_status, C.byte_offset)) {
                return -3;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;

            const uint32_t flag = status_ptr[0];
            if ((flag & OZ_ZFLAG_NONFINITE) != 0u) return kZgemmNonFinite;
            if ((flag & OZ_ZFLAG_IMBALANCED) != 0u) return kZgemmImbalanced;
            if ((flag & OZ_ZFLAG_AMBIGUOUS) != 0u) {
                fast_host_vectors += z_finish_fast_shifts_host_terms(
                    (uint32_t)N, (uint32_t)K, l_vec, l_elem, l_terms,
                    static_cast<const ozaki_mtl_z2m_scale_stats_t *>(st->buf_scan_b.contents),
                    z_buf_view_cptr(L), log2_budget,
                    static_cast<int32_t *>(st->buf_nu.contents));
                *static_cast<uint32_t *>(st->buf_crt_out_nf.contents) = 0u;
                id<MTLCommandBuffer> cb2 = [rt.queue commandBuffer];
                if (!with_prep_encoder(cb2, [&](id<MTLComputeCommandEncoder> enc) {
                        return encode_l_full(enc);
                    }) ||
                    !z_encode_zherk_gemm_k_blocks(st, rt, cb2, s, k_block, st->buf_B_mod,
                                                  st->buf_C_rem, st->buf_moduli_2s, gp, nil) ||
                    !z_encode_zherk_crt_cb(st, cb2, st->buf_C_rem, st->buf_nu, C.buf,
                                           crt_params, ep, st->buf_crt_out_nf, nil, C.byte_offset)) {
                    return -3;
                }
                [cb2 commit];
                [cb2 waitUntilCompleted];
                if (cb2.status != MTLCommandBufferStatusCompleted) return -3;
            }
        } else {
            const int dl = z_scan_vectors_finite_and_imbalance(
                N, K, z_buf_view_cptr(L), l_vec, l_elem);
            if (dl == -2) return kZgemmNonFinite;
            if (need_c_check) {
                const ozaki_complex64_t *cp = z_buf_view_cptr(C);
                for (int j = 0; j < N; ++j) {
                    for (int i = j; i < N; ++i) {
                        const ozaki_complex64_t v = cp[(size_t)j * (size_t)C.ld + (size_t)i];
                        if (!std::isfinite(v.re) || !std::isfinite(v.im)) return kZgemmNonFinite;
                    }
                }
            }
            if (eff_imbalance > 0 && dl > eff_imbalance) return kZgemmImbalanced;
            const size_t scale_bytes =
                ozaki_compute_shifts_workspace_bytes(N, N, K, OZAKI_SCALE_ACCU);
            const size_t tmp_mu_bytes = (size_t)N * sizeof(int32_t);
            if (scale_bytes == SIZE_MAX || tmp_mu_bytes > SIZE_MAX - scale_bytes ||
                (scale_bytes + tmp_mu_bytes) > UINT64_MAX - workspace) {
                return -2;
            }
            workspace += (scale_bytes + tmp_mu_bytes);
            std::vector<int32_t> tmp_mu((size_t)N, 0);
            const int accu_rc = z_compute_shifts_accu_host(
                N, N, K,
                z_buf_view_cptr(L), l_vec, l_elem,
                z_buf_view_cptr(L), l_vec, l_elem,
                log2_budget, tmp_mu.data(), static_cast<int32_t *>(st->buf_nu.contents));
            if (accu_rc != 0) return accu_rc;
            auto *nu_ptr = static_cast<int32_t *>(st->buf_nu.contents);
            for (int i = 0; i < N; ++i) {
                if (tmp_mu[(size_t)i] < nu_ptr[i]) nu_ptr[i] = tmp_mu[(size_t)i];
            }
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            if (!with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                    return encode_l_full(enc);
                }) ||
                !z_encode_zherk_gemm_k_blocks(st, rt, cb, s, k_block, st->buf_B_mod,
                                              st->buf_C_rem, st->buf_moduli_2s, gp, nil) ||
                !z_encode_zherk_crt_cb(st, cb, st->buf_C_rem, st->buf_nu, C.buf,
                                       crt_params, ep, st->buf_crt_out_nf, nil, C.byte_offset)) {
                return -3;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;
        }
    }

    if (out_c_nonfinite) {
        *out_c_nonfinite = z_read_crt_out_nf(st);
    }
    if (out_info) {
        out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start_ns) * 1e-6;
        out_info->profile.effective_k_block = k_block;
        out_info->profile.k_block_count = 1 + (k_pad - 1) / k_block;
        out_info->profile.actual_scale_backend =
            (ro.scale_mode == OZAKI_SCALE_FAST) ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
        out_info->profile.actual_encode_backend = OZAKI_METAL_GPU;
        out_info->profile.actual_crt_backend = OZAKI_METAL_GPU;
        out_info->profile.actual_crt_mode = OZAKI_CRT_LIMB16;
        out_info->profile.panel_rows = N;
        out_info->profile.panel_count = 1;
        out_info->profile.slot_count = 1;
        out_info->profile.tile_m = rt.tile_m;
        out_info->profile.tile_n = rt.tile_n;
        out_info->profile.tile_simdgroups = rt.tile_sg;
        out_info->profile.workspace_bytes = workspace;
        out_info->profile.workspace_reserved_bytes = z_reserved_bytes(st);
        out_info->profile.fast_host_vectors = fast_host_vectors;
        out_info->actual_backend = OZAKI_BACKEND_METAL;
        out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        out_info->actual_s = s;
        out_info->actual_zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        out_info->fell_back_nonfinite = 0;
        out_info->fell_back_imbalance = 0;
    }
    return 0;
}

/* Exact lower-only 4M ZHERK fallback on imbalanced L. MUST NOT hold st->mutex. */
static int run_zherk_4m_buffers(
    ozaki_metal_ctx_t *ctx,
    int N, int K,
    double alpha, ozaki_metal_buf_view L,
    double beta, ozaki_metal_buf_view C,
    const ResolvedZgemmOptions &ro,
    bool fell_back_imbalance,
    bool c_known_finite,
    bool *out_c_nonfinite,
    uint64_t start_ns,
    ozaki_metal_zgemm_info_t *out_info) {
    if (!std::isfinite(alpha) || !std::isfinite(beta)) return kZgemmNonFinite;
    const int s = ro.s_4m;
    if (s < 1 || s > OZAKI_MAX_MODULI) return -1;

    ozaki_metal_zgemm_runtime_t rt = {};
    ZgemmMetalState *st = z_ensure_state(ctx, rt);
    if (!st || !st->pso_z4m_zherk_epilogue) return -3;

    const bool beta_zero = (beta == 0.0);
    Z4mScratchLease lease(st,
        ozaki_mtl_profile_idle_plane_limit(ozaki_metal_resource_profile(ctx)));
    uint64_t ws_4m = 0;
    ozaki_metal_gemm_info_t dinfo[3] = {};
    int ran_sub_count = 0;
    bool c_nf_out = false;

    @autoreleasepool {
        if (!ozaki_mtl_alloc_shared(rt.dev, lease.buf_A_re, sizeof(double), {N, K}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_A_im, sizeof(double), {N, K}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_Q_re, sizeof(double), {N, N}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_Q_im, sizeof(double), {N, N}, ws_4m) ||
            !ozaki_mtl_alloc_shared(rt.dev, lease.buf_status, sizeof(uint32_t), {4}, ws_4m)) {
            return -2;
        }

        auto *status_ptr = static_cast<uint32_t *>(lease.buf_status.contents);
        status_ptr[0] = 0u;
        status_ptr[1] = 0u;
        {
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : nil;
            if (!enc) return -3;
            const ozaki_mtl_z4m_deint_params_t pl = {
                (uint32_t)N, (uint32_t)K, 1u, (uint32_t)L.ld, 0u, 1u, 2u, 0u};
            bool ok = z_encode_4m_deint_enc(st, enc, L.buf, lease.buf_A_re, lease.buf_A_im,
                                            lease.buf_status, pl, L.byte_offset);
            if (ok && !beta_zero && !c_known_finite) {
                ok = z_encode_finite_check_upper_enc(st, enc, C.buf, lease.buf_status,
                                                     (uint32_t)N, (uint32_t)C.ld, 1u, C.byte_offset);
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
        const bool has_re = (nz_mask & 1u) != 0u;
        const bool has_im = (nz_mask & 2u) != 0u;

        ozaki_metal_gemm_options_t dopt;
        ozaki_metal_gemm_options_init(&dopt);
        dopt.s = s;
        dopt.scale_mode = (int)ro.scale_mode;
        dopt.crt_mode = (int)ro.crt_mode;
        dopt.backend = OZAKI_BACKEND_METAL;
        dopt.tile_swizzle_log2 = ro.tile_swizzle_log2;
        dopt.collect_timeline = OZAKI_METAL_TIMELINE_OFF;

        int rc = 0;
        if (has_re) {
            ++ran_sub_count;
            rc = ozaki_metal_dsyrk_buffers_sync(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, N, K,
                1.0, {lease.buf_A_re, 0, K}, 0.0, {lease.buf_Q_re, 0, N},
                &dopt, &dinfo[0], true, nullptr);
            if (rc == 1) rc = kZgemmNonFinite;
        }
        if (rc == 0 && has_im) {
            ++ran_sub_count;
            rc = ozaki_metal_dsyrk_buffers_sync(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, N, K,
                1.0, {lease.buf_A_im, 0, K}, has_re ? 1.0 : 0.0, {lease.buf_Q_re, 0, N},
                &dopt, &dinfo[1], true, nullptr);
            if (rc == 1) rc = kZgemmNonFinite;
        }
        if (rc == 0 && has_re && has_im) {
            ++ran_sub_count;
            rc = ozaki_metal_dgemm_blas_buffers_sync(
                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS, N, N, K,
                1.0, {lease.buf_A_im, 0, K}, {lease.buf_A_re, 0, K},
                0.0, {lease.buf_Q_im, 0, N}, &dopt, &dinfo[2], true, nullptr);
            if (rc == 1) rc = kZgemmNonFinite;
        }
        if (rc != 0) return rc;

        ozaki_mtl_z4m_zherk_epilogue_params_t ep = {};
        ep.N = (uint32_t)N;
        ep.c_row_stride = (uint32_t)C.ld;
        ep.c_col_stride = 1u;
        const ozaki_u32pair_t au = ozaki_f64_to_u32pair(alpha);
        const ozaki_u32pair_t bu = ozaki_f64_to_u32pair(beta);
        ep.alpha_lo = au.lo; ep.alpha_hi = au.hi;
        ep.beta_lo  = bu.lo; ep.beta_hi  = bu.hi;
        ep.beta_kind = (beta == 0.0) ? 0u : ((beta == 1.0) ? 1u : ((beta == -1.0) ? 2u : 3u));
        ep.flags = ((has_re || has_im) ? 1u : 0u) | ((has_re && has_im) ? 2u : 0u);

        status_ptr[0] = 0u;
        {
            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
            if (!enc) return -3;
            [enc setComputePipelineState:st->pso_z4m_zherk_epilogue];
            [enc setBuffer:lease.buf_Q_re offset:0 atIndex:0];
            [enc setBuffer:lease.buf_Q_im offset:0 atIndex:1];
            [enc setBuffer:C.buf offset:C.byte_offset atIndex:2];
            [enc setBytes:&ep length:sizeof(ep) atIndex:3];
            [enc setBuffer:lease.buf_status offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)N, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;
        }
        c_nf_out = (status_ptr[0] != 0u);
    }

    if (out_c_nonfinite) *out_c_nonfinite = c_nf_out;
    if (out_info) {
        out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start_ns) * 1e-6;
        lease.report(ctx, out_info->profile, ws_4m, dinfo);
        out_info->profile.panel_rows = N;
        out_info->profile.panel_count = (ran_sub_count > 0) ? ran_sub_count : 1;
        out_info->profile.slot_count = 1;
        out_info->actual_backend = OZAKI_BACKEND_METAL;
        out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        out_info->actual_s = s;
        out_info->actual_zgemm_algo = OZAKI_ZGEMM_ALGO_4M;
        out_info->fell_back_nonfinite = 0;
        out_info->fell_back_imbalance = fell_back_imbalance ? 1 : 0;
    }
    return 0;
}

} // namespace ozaki_zgemm_host

int ozaki_metal_zherk_buffers_sync(
    ozaki_metal_ctx_t *ctx,
    int N, int K,
    double alpha, ozaki_metal_buf_view L,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_zgemm_info_t *out_info,
    bool c_known_finite,
    bool *out_c_nonfinite) {
    const uint64_t start_ns = ozaki_mtl_now_ns();
    z_init_info(out_info);
    if (out_c_nonfinite) *out_c_nonfinite = false;
    if (!ctx || N < 0 || K < 0) return -1;

    ResolvedZgemmOptions ro = {};
    if (!z_resolve_options(options, ro)) return -1;
    if (N == 0) return 0;
    if (!ozaki::valid_buffer<ozaki_complex64_t>(ozaki_metal_get_device(ctx), C, N, N)) return -1;

    if (alpha == 0.0 || K == 0) {
        if (!std::isfinite(alpha) || !std::isfinite(beta)) {
            return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
        }
        ozaki_complex64_t *cp = z_buf_view_ptr(C);
        if (beta != 0.0 && !c_known_finite) {
            for (int j = 0; j < N; ++j) {
                for (int i = j; i < N; ++i) {
                    const ozaki_complex64_t v = cp[(size_t)j * (size_t)C.ld + (size_t)i];
                    if (!std::isfinite(v.re) || !std::isfinite(v.im)) {
                        return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
                    }
                }
            }
        }
        bool nf = false;
        for (int j = 0; j < N; ++j) {
            for (int i = j; i < N; ++i) {
                ozaki_complex64_t &v = cp[(size_t)j * (size_t)C.ld + (size_t)i];
                if (beta == 0.0) {
                    v.re = 0.0; v.im = 0.0;
                } else if (beta != 1.0) {
                    v.re *= beta; v.im *= beta;
                }
                if (!std::isfinite(v.re) || !std::isfinite(v.im)) nf = true;
            }
        }
        if (out_c_nonfinite) *out_c_nonfinite = nf;
        return 0;
    }

    if (!ozaki::valid_buffer<ozaki_complex64_t>(ozaki_metal_get_device(ctx), L, K, N)) return -1;

    const bool try_2m = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) ||
                        (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO && ro.s_2m > 0);
    int rc = 0;
    if (try_2m) {
        ozaki_metal_zgemm_runtime_t rt = {};
        ZgemmMetalState *st = z_ensure_state(ctx, rt);
        if (!st) return -3;
        {
            std::lock_guard<std::mutex> lock(st->mutex);
            rc = run_zherk_2m_buffers_locked(
                rt, st, N, K, alpha, L, beta, C, ro,
                nullptr, c_known_finite, out_c_nonfinite, start_ns, out_info);
        }
        if (rc == 0) return 0;
        if (rc == kZgemmImbalanced && ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) {
            z_init_info(out_info);
            rc = run_zherk_4m_buffers(
                ctx, N, K, alpha, L, beta, C, ro,
                true, c_known_finite, out_c_nonfinite, start_ns, out_info);
            if (rc == 0) return 0;
        }
    } else {
        rc = run_zherk_4m_buffers(
            ctx, N, K, alpha, L, beta, C, ro,
            false, c_known_finite, out_c_nonfinite, start_ns, out_info);
        if (rc == 0) return 0;
    }
    if (rc == kZgemmNonFinite) return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
    return (rc < 0) ? rc : -1;
}

/* ============================================================================
 * Async ZGEMM Job & Zero-Copy OzakiMetalZL21Lease
 * ============================================================================ */

struct ozaki_metal_zgemm_async_job {
    ozaki_metal_ctx_t *ctx = nullptr;
    ZgemmMetalState *st = nullptr;
    ozaki_metal_zgemm_runtime_t rt = {};
    id<MTLCommandBuffer> cb = nil;

    /* Deferred completion state for synchronous fallback (e.g. panel_count > 1 or 4M) */
    bool already_done = false;
    int sync_rc = 0;
    bool sync_c_nf = false;
    ozaki_metal_zgemm_info_t sync_info = {};

    /* Captured operands for deferred AMBIGUOUS shift resolution or 2M->4M fallback */
    ZBlasLayout layout = {};
    ResolvedZgemmOptions ro = {};
    int M = 0, N = 0, K = 0;
    int m_pad = 0, n_pad = 0, k_pad = 0, s = 0, k_block = 0;
    ozaki_complex64_t alpha = {0.0, 0.0};
    ozaki_complex64_t beta = {0.0, 0.0};
    ozaki_metal_buf_view A = {};
    ozaki_metal_buf_view B = {};
    ozaki_metal_buf_view C = {};
    bool reuse_b = false;
    bool c_known_finite = false;
    bool nf_tracked = false;
    uint32_t a_terms = 0;
    uint32_t b_terms = 0;
    double log2_budget = 0.0;
    ozaki_mtl_z2m_moduli_buf_t mbuf = {};
    ozaki_mtl_z2m_crt_params_t crt_params = {};
    ozaki_mtl_z2m_epilogue_t ep = {};
    ozaki_mtl_gemm_params_t gp = {};
    uint64_t workspace = 0;
    uint64_t start_ns = 0;
};

int ozaki_metal_zgemm_async_wait_ex(
    struct ozaki_metal_zgemm_async_job *job,
    ozaki_metal_zgemm_info_t *out_info,
    bool *out_c_nonfinite) {
    if (!job) return -1;
    if (out_c_nonfinite) *out_c_nonfinite = false;
    z_init_info(out_info);

    if (job->already_done) {
        const int rc = job->sync_rc;
        if (out_c_nonfinite) *out_c_nonfinite = job->sync_c_nf;
        if (out_info) *out_info = job->sync_info;
        delete job;
        return rc;
    }

    ZgemmMetalState *st = job->st;
    id<MTLCommandBuffer> cb = job->cb;
    job->cb = nil;

    [cb waitUntilCompleted];
    const bool cb_ok = (cb && cb.status == MTLCommandBufferStatusCompleted);

    int rc = 0;
    bool need_4m_fallback = false;
    bool c_nf = false;
    uint32_t fast_host_vectors = 0;

    {
        std::lock_guard<std::mutex> lock(st->mutex);
        @autoreleasepool {
            if (!cb_ok) {
                rc = -3;
            } else {
                const uint32_t flag = static_cast<const uint32_t *>(st->buf_status.contents)[0];
                if ((flag & OZ_ZFLAG_NONFINITE) != 0u) {
                    rc = OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
                } else if ((flag & OZ_ZFLAG_IMBALANCED) != 0u) {
                    if (job->ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) {
                        need_4m_fallback = true;
                    } else {
                        rc = -1;
                    }
                } else if ((flag & OZ_ZFLAG_AMBIGUOUS) != 0u) {
                    fast_host_vectors += z_finish_fast_shifts_host_terms(
                        (uint32_t)job->M, (uint32_t)job->K,
                        job->layout.a_vec_stride, job->layout.a_elem_stride, job->a_terms,
                        static_cast<const ozaki_mtl_z2m_scale_stats_t *>(st->buf_scan_a.contents),
                        z_buf_view_cptr(job->A), job->log2_budget,
                        static_cast<int32_t *>(st->buf_mu.contents));
                    if (!job->reuse_b) {
                        fast_host_vectors += z_finish_fast_shifts_host_terms(
                            (uint32_t)job->N, (uint32_t)job->K,
                            job->layout.b_vec_stride, job->layout.b_elem_stride, job->b_terms,
                            static_cast<const ozaki_mtl_z2m_scale_stats_t *>(st->buf_scan_b.contents),
                            z_buf_view_cptr(job->B), job->log2_budget,
                            static_cast<int32_t *>(st->buf_nu.contents));
                    }
                    *static_cast<uint32_t *>(st->buf_crt_out_nf.contents) = 0u;
                    id<MTLCommandBuffer> cb2 = [job->rt.queue commandBuffer];
                    bool ok2 = (cb2 != nil);
                    if (ok2) {
                        id<MTLComputeCommandEncoder> enc =
                            [cb2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        if (!enc) {
                            ok2 = false;
                        } else {
                            const ozaki_mtl_z2m_encode_params_t ea = {
                                job->M, job->K, job->m_pad, job->k_pad, job->s,
                                job->layout.conj_a ? 1u : 0u,
                                job->layout.a_vec_stride, job->layout.a_elem_stride,
                                0, 0u, (uint32_t)job->M, 0u};
                            ok2 = z_encode_operand_enc(st, enc, job->A.buf, st->buf_mu, st->buf_A_mod,
                                                       job->mbuf, ea, job->A.byte_offset, 0);
                            if (ok2 && !job->reuse_b) {
                                const ozaki_mtl_z2m_encode_params_t eb = {
                                    job->N, job->K, job->n_pad, job->k_pad, job->s,
                                    job->layout.conj_b ? 1u : 0u,
                                    job->layout.b_vec_stride, job->layout.b_elem_stride,
                                    0, 0u, (uint32_t)job->N, 0u};
                                ok2 = z_encode_operand_enc(st, enc, job->B.buf, st->buf_nu, st->buf_B_mod,
                                                           job->mbuf, eb, job->B.byte_offset, 0);
                            }
                            [enc endEncoding];
                        }
                    }
                    bool tracked2 = false;
                    if (ok2) {
                        ok2 = z_encode_gemm_k_blocks(job->rt, cb2, 2 * job->s, job->k_block,
                                                     st->buf_A_mod, st->buf_B_mod, st->buf_C_rem,
                                                     st->buf_moduli_2s, job->gp, nil) &&
                              z_encode_crt_cb(st, cb2, st->buf_C_rem, st->buf_mu, st->buf_nu,
                                              job->C.buf, job->crt_params, job->ep, nil, 0,
                                              job->C.byte_offset, st->buf_crt_out_nf, &tracked2);
                    }
                    if (!ok2) {
                        rc = -3;
                    } else {
                        [cb2 commit];
                        [cb2 waitUntilCompleted];
                        if (cb2.status != MTLCommandBufferStatusCompleted) {
                            rc = -3;
                        } else {
                            c_nf = tracked2 ? z_read_crt_out_nf(st) : true;
                        }
                    }
                } else {
                    c_nf = job->nf_tracked ? z_read_crt_out_nf(st) : true;
                }
            }
        }
        st->async_in_flight = false;
        if (rc == 0 && !need_4m_fallback && out_info) {
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - job->start_ns) * 1e-6;
            out_info->profile.effective_k_block = job->k_block;
            out_info->profile.k_block_count = 1 + (job->k_pad - 1) / job->k_block;
            out_info->profile.actual_scale_backend = OZAKI_METAL_GPU;
            out_info->profile.actual_encode_backend = OZAKI_METAL_GPU;
            out_info->profile.actual_crt_backend = OZAKI_METAL_GPU;
            out_info->profile.actual_crt_mode = OZAKI_CRT_LIMB16;
            out_info->profile.panel_rows = job->M;
            out_info->profile.panel_count = 1;
            out_info->profile.slot_count = 1;
            out_info->profile.tile_m = job->rt.tile_m;
            out_info->profile.tile_n = job->rt.tile_n;
            out_info->profile.tile_simdgroups = job->rt.tile_sg;
            out_info->profile.workspace_bytes = job->workspace;
            out_info->profile.workspace_reserved_bytes = z_reserved_bytes(st);
            out_info->profile.fast_host_vectors = fast_host_vectors;
            out_info->actual_backend = OZAKI_BACKEND_METAL;
            out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
            out_info->actual_s = job->s;
            out_info->actual_zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        }
    }

    if (need_4m_fallback) {
        const int rc4 = run_zgemm_4m_buffers(
            job->ctx, job->layout, job->M, job->N, job->K,
            job->alpha, job->A, job->B, job->beta, job->C,
            job->ro, true, job->c_known_finite, &c_nf, job->start_ns, out_info);
        rc = (rc4 == kZgemmNonFinite) ? OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE : ((rc4 < 0) ? rc4 : 0);
    }

    if (out_c_nonfinite) *out_c_nonfinite = c_nf;
    @autoreleasepool {
        job->A.buf = nil;
        job->B.buf = nil;
        job->C.buf = nil;
        cb = nil;
    }
    delete job;
    return rc;
}

int OzakiMetalZL21Lease::update_strip(
    int trans_b, int m, int n, int k,
    ozaki_metal_buf_view L21, ozaki_metal_buf_view B, ozaki_metal_buf_view C,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_zgemm_info_t *out_info,
    bool allow_reuse,
    bool c_known_finite,
    bool *out_c_nonfinite) {
    const uint64_t start_ns = ozaki_mtl_now_ns();
    z_init_info(out_info);
    if (out_c_nonfinite) *out_c_nonfinite = false;
    encoding_ = {};
    if (lock_.owns_lock()) lock_.unlock();
    if (!ctx_ || m < 0 || n < 0 || k < 0) return -1;
    if (trans_b != OZAKI_NO_TRANS && trans_b != OZAKI_CONJ_TRANS) return -1;

    ResolvedZgemmOptions ro = {};
    if (!z_resolve_options(options, ro)) return -1;
    if (m == 0 || n == 0 || k == 0) return 0;

    /* RowMajor transpose view of ColMajor C(m, n) -= L21(m, k) * op(B)(k, n):
     *   C^T(n, m) -= op(B)^T(n, k) * L21^T(k, m)
     * caches unconjugated L21^T into st->buf_B_mod + st->buf_nu with coalesced C^T writes! */
    const int trans_a_rm = (trans_b == OZAKI_CONJ_TRANS) ? OZAKI_CONJ_TRANS : OZAKI_NO_TRANS;
    ZBlasLayout layout = {};
    if (!layout.init(OZAKI_ROW_MAJOR, trans_a_rm, OZAKI_NO_TRANS,
                          n, m, k, B.ld, L21.ld, C.ld, true)) {
        return -1;
    }
    if (!ozaki::valid_buffer<ozaki_complex64_t>(ozaki_metal_get_device(ctx_), B, layout.a_phys_outer, layout.a_phys_inner) ||
        !ozaki::valid_buffer<ozaki_complex64_t>(ozaki_metal_get_device(ctx_), L21, layout.b_phys_outer, layout.b_phys_inner) ||
        !ozaki::valid_buffer<ozaki_complex64_t>(ozaki_metal_get_device(ctx_), C, layout.c_phys_outer, layout.c_phys_inner)) {
        return -1;
    }

    const ozaki_complex64_t alpha = {-1.0, 0.0};
    const ozaki_complex64_t beta  = {1.0, 0.0};
    const bool try_2m = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) ||
                        (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO && ro.s_2m > 0);
    if (!try_2m) {
        const int rc4 = run_zgemm_4m_buffers(
            ctx_, layout, n, m, k, alpha, B, L21, beta, C, ro,
            false, c_known_finite, out_c_nonfinite, start_ns, out_info);
        if (rc4 == kZgemmNonFinite) return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
        return (rc4 < 0) ? rc4 : 0;
    }

    ozaki_metal_zgemm_runtime_t rt = {};
    ZgemmMetalState *st = z_ensure_state(ctx_, rt);
    if (!st) return -3;

    std::unique_lock<std::mutex> lock(st->mutex);
    OzakiMetalZL21Encoding enc_out = {};
    int rc = run_zgemm_2m_buffers_locked(
        rt, st, layout, n, m, k, alpha, B, L21, beta, C, ro,
        nullptr, c_known_finite, out_c_nonfinite, allow_reuse ? &enc_out : nullptr,
        start_ns, out_info);
    if (rc == 0) {
        if (allow_reuse && enc_out.valid) {
            lock_ = std::move(lock);
            encoding_ = enc_out;
        }
        return 0;
    }
    lock.unlock();
    if (rc == kZgemmImbalanced && ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) {
        z_init_info(out_info);
        rc = run_zgemm_4m_buffers(
            ctx_, layout, n, m, k, alpha, B, L21, beta, C, ro,
            true, c_known_finite, out_c_nonfinite, start_ns, out_info);
        if (rc == 0) return 0;
    }
    if (rc == kZgemmNonFinite) return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
    return (rc < 0) ? rc : -1;
}

int OzakiMetalZL21Lease::update_rr(
    int r, int k,
    ozaki_metal_buf_view L21, ozaki_metal_buf_view C,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_zgemm_info_t *out_info,
    bool c_known_finite,
    bool *out_c_nonfinite) {
    const uint64_t start_ns = ozaki_mtl_now_ns();
    z_init_info(out_info);
    if (out_c_nonfinite) *out_c_nonfinite = false;

    std::unique_lock<std::mutex> lock(std::move(lock_));
    OzakiMetalZL21Encoding saved_enc = encoding_;
    encoding_ = {};

    if (!ctx_ || r < 0 || k < 0) return -1;
    ResolvedZgemmOptions ro = {};
    if (!z_resolve_options(options, ro)) return -1;
    if (r == 0 || k == 0) return 0;
    if (!ozaki::valid_buffer<ozaki_complex64_t>(ozaki_metal_get_device(ctx_), L21, k, r) || !ozaki::valid_buffer<ozaki_complex64_t>(ozaki_metal_get_device(ctx_), C, r, r)) return -1;

    const bool try_2m = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) ||
                        (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO && ro.s_2m > 0);
    if (!try_2m) {
        if (lock.owns_lock()) lock.unlock();
        const int rc4 = run_zherk_4m_buffers(
            ctx_, r, k, -1.0, L21, 1.0, C, ro,
            false, c_known_finite, out_c_nonfinite, start_ns, out_info);
        if (rc4 == kZgemmNonFinite) return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
        return (rc4 < 0) ? rc4 : 0;
    }

    ozaki_metal_zgemm_runtime_t rt = {};
    ZgemmMetalState *st = z_ensure_state(ctx_, rt);
    if (!st) return -3;

    if (!lock.owns_lock()) {
        lock = std::unique_lock<std::mutex>(st->mutex);
    }
    int rc = run_zherk_2m_buffers_locked(
        rt, st, r, k, -1.0, L21, 1.0, C, ro,
        saved_enc.valid ? &saved_enc : nullptr,
        c_known_finite, out_c_nonfinite, start_ns, out_info);
    lock.unlock();

    if (rc == 0) return 0;
    if (rc == kZgemmImbalanced && ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) {
        z_init_info(out_info);
        rc = run_zherk_4m_buffers(
            ctx_, r, k, -1.0, L21, 1.0, C, ro,
            true, c_known_finite, out_c_nonfinite, start_ns, out_info);
        if (rc == 0) return 0;
    }
    if (rc == kZgemmNonFinite) return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
    return (rc < 0) ? rc : -1;
}

int OzakiMetalZL21Lease::submit_right_async(
    int m, int n, int k,
    ozaki_metal_buf_view L21, ozaki_metal_buf_view U12, ozaki_metal_buf_view C,
    const ozaki_metal_zgemm_options_t *options,
    struct ozaki_metal_zgemm_async_job **out_job,
    bool c_known_finite) {
    if (!out_job) return -1;
    *out_job = nullptr;

    std::unique_lock<std::mutex> lock(std::move(lock_));
    OzakiMetalZL21Encoding saved_enc = encoding_;
    encoding_ = {};

    const uint64_t start_ns = ozaki_mtl_now_ns();
    if (!ctx_ || m < 0 || n < 0 || k < 0) return -1;
    ResolvedZgemmOptions ro = {};
    if (!z_resolve_options(options, ro)) return -1;

    /* RowMajor transpose view of ColMajor C(m, n) -= L21(m, k) * U12(k, n):
     *   C^T(n, m) -= U12^T(n, k) * L21^T(k, m) -> M_rm = n, N_rm = m, K_rm = k. */
    const int M_rm = n;
    const int N_rm = m;
    const int K_rm = k;
    ZBlasLayout layout = {};
    if (!layout.init(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                          M_rm, N_rm, K_rm, U12.ld, L21.ld, C.ld, true)) {
        return -1;
    }
    if (M_rm == 0 || N_rm == 0 || K_rm == 0) {
        auto *job = new (std::nothrow) ozaki_metal_zgemm_async_job();
        if (!job) return -2;
        job->already_done = true;
        job->sync_rc = 0;
        *out_job = job;
        return 0;
    }
    if (!ozaki::valid_buffer<ozaki_complex64_t>(ozaki_metal_get_device(ctx_), U12, layout.a_phys_outer, layout.a_phys_inner) ||
        !ozaki::valid_buffer<ozaki_complex64_t>(ozaki_metal_get_device(ctx_), L21, layout.b_phys_outer, layout.b_phys_inner) ||
        !ozaki::valid_buffer<ozaki_complex64_t>(ozaki_metal_get_device(ctx_), C, layout.c_phys_outer, layout.c_phys_inner)) {
        return -1;
    }

    const ozaki_complex64_t alpha = {-1.0, 0.0};
    const ozaki_complex64_t beta  = {1.0, 0.0};
    const bool want_2m_fast =
        (ro.scale_mode == OZAKI_SCALE_FAST) &&
        ((ro.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) ||
         (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO && ro.s_2m > 0));

    ozaki_metal_zgemm_runtime_t rt = {};
    ZgemmMetalState *st = z_ensure_state(ctx_, rt);
    if (!st) return -3;

    auto make_sync_job = [&](bool allow_reuse_locked) -> int {
        auto *job = new (std::nothrow) ozaki_metal_zgemm_async_job();
        if (!job) return -2;
        job->already_done = true;
        if (allow_reuse_locked && want_2m_fast) {
            if (!lock.owns_lock()) lock = std::unique_lock<std::mutex>(st->mutex);
            int rc = run_zgemm_2m_buffers_locked(
                rt, st, layout, M_rm, N_rm, K_rm, alpha, U12, L21, beta, C, ro,
                saved_enc.valid ? &saved_enc : nullptr, c_known_finite, &job->sync_c_nf,
                nullptr, start_ns, &job->sync_info);
            lock.unlock();
            if (rc == kZgemmImbalanced && ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) {
                z_init_info(&job->sync_info);
                rc = run_zgemm_4m_buffers(
                    ctx_, layout, M_rm, N_rm, K_rm, alpha, U12, L21, beta, C, ro,
                    true, c_known_finite, &job->sync_c_nf, start_ns, &job->sync_info);
            }
            job->sync_rc = (rc == kZgemmNonFinite) ? OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE : ((rc < 0) ? rc : 0);
        } else {
            if (lock.owns_lock()) lock.unlock();
            job->sync_rc = ozaki_metal_zgemm_blas_buffers_sync(
                ctx_, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                M_rm, N_rm, K_rm, alpha, U12, L21, beta, C, options,
                &job->sync_info, c_known_finite, &job->sync_c_nf);
        }
        *out_job = job;
        return 0;
    };

    if (!want_2m_fast) {
        return make_sync_job(false);
    }

    const int s = ro.s_2m;
    const int batch = 2 * s;
    const int m_pad = ozaki_mtl_round_up_i(M_rm, rt.tile_m);
    const int n_pad = ozaki_mtl_round_up_i(N_rm, rt.tile_n);
    const int k_pad = ozaki_mtl_round_up_i(K_rm, 32);
    const int panel_rows = z_resolve_2m_panel_rows(rt, M_rm, N_rm, K_rm, batch);
    const int k_block = z_resolve_safe_k_block(rt.max_safe_k_block);
    if (panel_rows < M_rm || m_pad <= 0 || n_pad <= 0 || k_pad <= 0 ||
        (int64_t)m_pad * (int64_t)k_pad > INT32_MAX ||
        (int64_t)n_pad * (int64_t)k_pad > INT32_MAX) {
        /* 16GB fallback when full C_rem requires panel streaming */
        return make_sync_job(true);
    }

    ozaki_z2m_moduli_table_t ztbl = {};
    if (ozaki_z2m_moduli_init(s, &ztbl) != 0) return -1;
    const double log2_budget = ozaki_scaling_log2_budget(&ztbl.crt_table);
    if (!std::isfinite(log2_budget)) return -1;

    auto *job = new (std::nothrow) ozaki_metal_zgemm_async_job();
    if (!job) return -2;

    if (!lock.owns_lock()) {
        lock = std::unique_lock<std::mutex>(st->mutex);
    }
    if (st->async_in_flight) {
        delete job;
        return -1;
    }

    const bool reuse_b = z_l21_encoding_matches(
        saved_enc, L21, layout.b_vec_stride, layout.b_elem_stride,
        N_rm, K_rm, n_pad, k_pad, s, rt, k_block, layout.conj_b);
    const int eff_imbalance = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) ? ro.imbalance_delta_bits : 0;

    job->ctx = ctx_;
    job->st = st;
    job->rt = rt;
    job->layout = layout;
    job->ro = ro;
    job->M = M_rm; job->N = N_rm; job->K = K_rm;
    job->m_pad = m_pad; job->n_pad = n_pad; job->k_pad = k_pad;
    job->s = s; job->k_block = k_block;
    job->alpha = alpha; job->beta = beta;
    job->A = U12; job->B = L21; job->C = C;
    job->reuse_b = reuse_b;
    job->c_known_finite = c_known_finite;
    job->log2_budget = log2_budget;
    job->start_ns = start_ns;

    z_fill_moduli_buf(ztbl, job->mbuf);
    z_fill_crt_params(ztbl, M_rm, N_rm, job->crt_params);
    if (!z_fill_epilogue(alpha, beta, layout.c_row_stride, layout.c_col_stride, job->ep)) {
        delete job;
        return OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
    }
    job->gp.M = M_rm;
    job->gp.N = N_rm;
    job->gp.M_pad = m_pad;
    job->gp.N_pad = n_pad;
    job->gp.K_pad = k_pad;
    job->gp.swizzle_log2 = z_resolve_effective_swizzle(
        rt.supports_apple10, ro.tile_swizzle_log2, ro.has_explicit_swizzle,
        M_rm, N_rm, rt.tile_m, rt.tile_n);

    @autoreleasepool {
        if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_mu, sizeof(int32_t), {M_rm}, job->workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_scan_a, sizeof(ozaki_mtl_z2m_scale_stats_t), {M_rm}, job->workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_A_mod, 1, {batch, m_pad, k_pad}, job->workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_C_rem, 1, {batch, M_rm, N_rm}, job->workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_moduli_2s, sizeof(uint32_t), {2 * OZAKI_MTL_Z2M_MAX_MODULI}, job->workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_status, sizeof(uint32_t), {4}, job->workspace) ||
            !z_reset_crt_out_nf(st, rt.dev, job->workspace)) {
            delete job;
            return -2;
        }
        if (!reuse_b) {
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_nu, sizeof(int32_t), {N_rm}, job->workspace) ||
                !ozaki_mtl_alloc_shared(rt.dev, st->buf_scan_b, sizeof(ozaki_mtl_z2m_scale_stats_t), {N_rm}, job->workspace) ||
                !ozaki_mtl_alloc_shared(rt.dev, st->buf_B_mod, 1, {batch, n_pad, k_pad}, job->workspace)) {
                delete job;
                return -2;
            }
        }
        z_fill_duplicated_moduli(st->buf_moduli_2s, ztbl);

        const uint32_t tg_threads =
            (st->pso_fused_256.maxTotalThreadsPerThreadgroup >= 256) ? 256u : 128u;
        const bool use_col_b = (!reuse_b && layout.b_vec_stride == 1u && layout.b_elem_stride > 1u && K_rm >= 32);
        uint32_t col_chunk_k = 0u, col_chunks = 0u, col_terms = 0u;
        if (use_col_b) {
            z_choose_col_chunks((uint32_t)K_rm, col_chunk_k, col_chunks, col_terms);
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_col_partials_b,
                                sizeof(ozaki_mtl_z2m_col_partial_t),
                                {(int)col_chunks, N_rm}, job->workspace)) {
                delete job;
                return -2;
            }
        }
        const uint32_t fused_terms = 2u * (((uint32_t)K_rm + tg_threads - 1u) / tg_threads);
        job->a_terms = fused_terms;
        job->b_terms = use_col_b ? col_terms : fused_terms;

        ozaki_mtl_z2m_fused_se_params_t fa = {};
        z_fill_fused_se_params(M_rm, K_rm, m_pad, k_pad, s, layout.conj_a,
                               layout.a_vec_stride, layout.a_elem_stride,
                               eff_imbalance, tg_threads, log2_budget, fa);
        ozaki_mtl_z2m_fused_se_params_t fb = {};
        ozaki_mtl_z2m_col_chunk_params_t ccb = {};
        ozaki_mtl_z2m_col_reduce_params_t crb = {};
        if (!reuse_b) {
            if (use_col_b) {
                ccb = {(uint32_t)N_rm, (uint32_t)K_rm, layout.b_vec_stride, layout.b_elem_stride,
                       col_chunk_k, col_chunks, 0u, 0u};
                z_fill_col_reduce_params((uint32_t)N_rm, (uint32_t)K_rm, col_chunks, col_terms,
                                         eff_imbalance, log2_budget, crb);
            } else {
                z_fill_fused_se_params(N_rm, K_rm, n_pad, k_pad, s, layout.conj_b,
                                       layout.b_vec_stride, layout.b_elem_stride,
                                       eff_imbalance, tg_threads, log2_budget, fb);
            }
        }

        auto *status_ptr = static_cast<uint32_t *>(st->buf_status.contents);
        status_ptr[0] = 0u;
        status_ptr[1] = 0u;

        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        bool ok = (cb != nil);
        if (ok && use_col_b) {
            ok = with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                return z_encode_col_chunked_enc(st, enc, L21.buf, st->buf_col_partials_b,
                                                ccb, L21.byte_offset);
            }) && with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                return z_encode_col_reduce_enc(st, enc, st->buf_col_partials_b,
                                               st->buf_nu, st->buf_scan_b,
                                               st->buf_status, crb);
            });
        }
        if (ok) {
            ok = with_prep_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                bool r = z_encode_fused_se_enc(st, enc, U12.buf, st->buf_mu, st->buf_scan_a,
                                               st->buf_A_mod, job->mbuf, st->buf_status,
                                               fa, tg_threads, U12.byte_offset);
                if (r && !reuse_b) {
                    if (use_col_b) {
                        const ozaki_mtl_z2m_encode_params_t eb = {
                            N_rm, K_rm, n_pad, k_pad, s, layout.conj_b ? 1u : 0u,
                            layout.b_vec_stride, layout.b_elem_stride, 0, 0u, (uint32_t)N_rm, 0u};
                        r = z_encode_operand_enc(st, enc, L21.buf, st->buf_nu, st->buf_B_mod,
                                                 job->mbuf, eb, L21.byte_offset, 0);
                    } else {
                        r = z_encode_fused_se_enc(st, enc, L21.buf, st->buf_nu, st->buf_scan_b,
                                                  st->buf_B_mod, job->mbuf, st->buf_status,
                                                  fb, tg_threads, L21.byte_offset);
                    }
                }
                if (r && !c_known_finite) {
                    r = z_encode_finite_check_enc(st, enc, C.buf, st->buf_status,
                                                  (uint32_t)M_rm, (uint32_t)N_rm,
                                                  layout.c_row_stride, layout.c_col_stride,
                                                  C.byte_offset);
                }
                return r;
            });
        }
        if (!ok ||
            !z_encode_gemm_k_blocks(rt, cb, batch, k_block, st->buf_A_mod, st->buf_B_mod,
                                    st->buf_C_rem, st->buf_moduli_2s, job->gp, st->buf_status) ||
            !z_encode_crt_cb(st, cb, st->buf_C_rem, st->buf_mu, st->buf_nu,
                             C.buf, job->crt_params, job->ep, st->buf_status, 0,
                             C.byte_offset, st->buf_crt_out_nf, &job->nf_tracked)) {
            delete job;
            return -3;
        }

        st->async_in_flight = true;
        job->cb = cb;
        [cb commit];
    }

    *out_job = job;
    return 0;
}
