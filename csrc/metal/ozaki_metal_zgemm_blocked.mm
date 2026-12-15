#include "ozaki_metal_zgemm_2m.h"
#include "ozaki_metal_zgemm_encode.h"
#ifdef OZAKI_ENABLE_TEST_HOOKS
#include "ozaki_metal_zgemm_test.h"
#endif
#include "../ozaki_scaling.h"
#include <cerrno>
#include <cmath>
#include <cstring>
#include <vector>

namespace ozaki_zgemm_host {

int z_resolve_2m_panel_rows(
    const ozaki_metal_zgemm_runtime_t &rt, int m, int n, int k, int batch, uint64_t fixed) {
#ifdef OZAKI_ENABLE_TEST_HOOKS
    if (z_test_panel_limit > 0) {
        const int rows = ozaki_mtl_round_up_i(std::min(m, z_test_panel_limit), rt.tile_m);
        if (rows > 0 && rows < m) return rows;
    }
#endif
    return ozaki::z2m_panel_rows(m, n, k, batch, rt.tile_m, rt.tile_n, rt.dev.maxBufferLength,
                                 rt.dev.recommendedMaxWorkingSetSize, rt.profile, fixed);
}

static bool z_estimate_2m_gpu_scale_bytes(
    size_t max_buf_len, int M, int N, int K,
    uint32_t a_vec, uint32_t a_elem,
    uint32_t b_vec, uint32_t b_elem,
    bool has_pb, uint64_t &out_bytes) {
    out_bytes = 0;
    uint64_t ws = 0;
    if (!ozaki::budget_add_buf(ws, max_buf_len, sizeof(ozaki_mtl_z2m_scale_stats_t), {M}) ||
        (!has_pb && !ozaki::budget_add_buf(ws, max_buf_len, sizeof(ozaki_mtl_z2m_scale_stats_t), {N})) ||
        !ozaki::budget_add_buf(ws, max_buf_len, sizeof(uint32_t), {2})) {
        return false;
    }
    const bool use_col_a = (a_vec == 1u && a_elem > 1u && K >= 32);
    const bool use_col_b = (!has_pb && b_vec == 1u && b_elem > 1u && K >= 32);
    if (use_col_a || use_col_b) {
        uint32_t col_chunk_k = 0u, col_chunks = 0u, col_terms = 0u;
        z_choose_col_chunks((uint32_t)K, col_chunk_k, col_chunks, col_terms);
        (void)col_chunk_k;
        (void)col_terms;
        if (use_col_a &&
            !ozaki::budget_add_buf(ws, max_buf_len, sizeof(ozaki_mtl_z2m_col_partial_t),
                              {(int)col_chunks, M})) {
            return false;
        }
        if (use_col_b &&
            !ozaki::budget_add_buf(ws, max_buf_len, sizeof(ozaki_mtl_z2m_col_partial_t),
                              {(int)col_chunks, N})) {
            return false;
        }
    }
    out_bytes = ws;
    return true;
}

static bool z_estimate_2m_3d_workspace_bytes(
    const ozaki_metal_zgemm_runtime_t &rt,
    int M, int N, int K, int s, int bm, int bn, int bk,
    const ResolvedZgemmOptions &ro,
    bool has_nocopy_a, bool has_nocopy_b, bool has_nocopy_c,
    uint64_t &out_bytes) {
    out_bytes = 0;
    if (!rt.dev || M <= 0 || N <= 0 || K <= 0 || s <= 0 || bm <= 0 || bn <= 0 || bk <= 0) {
        return false;
    }
    const int batch = 2 * s;
    const int bm_pad = ozaki_mtl_round_up_i(bm, rt.tile_m);
    const int bn_pad = ozaki_mtl_round_up_i(bn, rt.tile_n);
    const int bk_pad = ozaki_mtl_round_up_i(bk, 32);
    if (bm_pad <= 0 || bn_pad <= 0 || bk_pad <= 0 ||
        (int64_t)bm_pad * (int64_t)bk_pad > INT32_MAX ||
        (int64_t)bn_pad * (int64_t)bk_pad > INT32_MAX) {
        return false;
    }

    const size_t max_buf = (size_t)rt.dev.maxBufferLength;
    uint64_t ws = 0;
    if (!ozaki::budget_add_buf(ws, max_buf, sizeof(int32_t), {M}) ||
        !ozaki::budget_add_buf(ws, max_buf, sizeof(int32_t), {N}) ||
        !ozaki::budget_add_buf(ws, max_buf, sizeof(uint32_t), {2 * OZAKI_MTL_Z2M_MAX_MODULI}) ||
        !ozaki::budget_add_buf(ws, max_buf, 1, {batch, bm_pad, bk_pad}) ||
        !ozaki::budget_add_buf(ws, max_buf, 1, {batch, bn_pad, bk_pad}) ||
        !ozaki::budget_add_buf(ws, max_buf, 1, {batch, bm, bn})) {
        return false;
    }
    if (!has_nocopy_a && !ozaki::budget_add_buf(ws, max_buf, sizeof(ozaki_complex64_t), {bm, bk})) {
        return false;
    }
    if (!has_nocopy_b && !ozaki::budget_add_buf(ws, max_buf, sizeof(ozaki_complex64_t), {bn, bk})) {
        return false;
    }
    if (!has_nocopy_c && !ozaki::budget_add_buf(ws, max_buf, sizeof(ozaki_complex64_t), {bm, bn})) {
        return false;
    }
    if (ro.scale_mode == OZAKI_SCALE_ACCU) {
        const size_t accu_ws = ozaki_compute_shifts_workspace_bytes(M, N, K, OZAKI_SCALE_ACCU);
        if (accu_ws == SIZE_MAX || accu_ws > UINT64_MAX - ws) return false;
        ws += (uint64_t)accu_ws;
    }
    out_bytes = ws;
    return true;
}

bool z_estimate_2m_full_workspace_bytes(
    const ozaki_metal_zgemm_runtime_t &rt,
    const ZBlasLayout &layout,
    int M, int N, int K, int s,
    const ozaki_metal_prepared_b_zgemm_t *pb,
    const ResolvedZgemmOptions &ro,
    bool has_nocopy_a, bool has_nocopy_b, bool has_nocopy_c,
    int &panel_rows, uint64_t &out_bytes) {
    out_bytes = 0;
    if (!rt.dev || M <= 0 || N <= 0 || K <= 0 || s <= 0) return false;
    const int batch = 2 * s;
    const int n_pad = ozaki_mtl_round_up_i(N, rt.tile_n);
    const int k_pad = ozaki_mtl_round_up_i(K, 32);
    const size_t max_buf = (size_t)rt.dev.maxBufferLength;
    uint64_t ws = 0;
    if (!ozaki::budget_add_buf(ws, max_buf, sizeof(int32_t), {M}) ||
        (!pb && !ozaki::budget_add_buf(ws, max_buf, sizeof(int32_t), {N})) ||
        !ozaki::budget_add_buf(ws, max_buf, sizeof(uint32_t), {2 * OZAKI_MTL_Z2M_MAX_MODULI})) {
        return false;
    }
    uint32_t a_vec = layout.a_vec_stride;
    uint32_t a_elem = layout.a_elem_stride;
    if (!has_nocopy_a) {
        if (!ozaki::budget_add_buf(ws, max_buf, sizeof(ozaki_complex64_t), {M, K})) return false;
        a_vec = layout.a_k_contig ? (uint32_t)K : 1u;
        a_elem = layout.a_k_contig ? 1u : (uint32_t)M;
    }
    uint32_t b_vec = layout.b_vec_stride;
    uint32_t b_elem = layout.b_elem_stride;
    if (!pb && !has_nocopy_b) {
        if (!ozaki::budget_add_buf(ws, max_buf, sizeof(ozaki_complex64_t), {N, K})) return false;
        b_vec = layout.b_k_contig ? (uint32_t)K : 1u;
        b_elem = layout.b_k_contig ? 1u : (uint32_t)N;
    }
    if (!has_nocopy_c && !ozaki::budget_add_buf(ws, max_buf, sizeof(ozaki_complex64_t), {M, N})) {
        return false;
    }
    if (ro.scale_mode == OZAKI_SCALE_ACCU) {
        a_vec = b_vec = 0; // CPU scaling needs no column partials.
        const size_t accu_ws = ozaki_compute_shifts_workspace_bytes(M, N, K, OZAKI_SCALE_ACCU);
        if (accu_ws == SIZE_MAX || accu_ws > UINT64_MAX - ws) return false;
        ws += (uint64_t)accu_ws;
    }
    uint64_t scale = 0;
    if (!z_estimate_2m_gpu_scale_bytes(max_buf, M, N, K, a_vec, a_elem, b_vec, b_elem,
                                       pb != nullptr, scale) || scale > UINT64_MAX - ws) return false;
    ws += scale;
    panel_rows = z_resolve_2m_panel_rows(rt, M, N, K, batch,
        rt.profile == OZAKI_RESOURCE_PROFILE_PERFORMANCE ? 0 : ws);
    const int panel_pad = ozaki_mtl_round_up_i(panel_rows, rt.tile_m);
    if (panel_pad <= 0 || n_pad <= 0 || k_pad <= 0 ||
        int64_t(std::max(panel_pad, n_pad)) * k_pad > INT32_MAX ||
        !ozaki::budget_add_buf(ws, max_buf, 1, {batch, panel_pad, k_pad}) ||
        !ozaki::budget_add_buf(ws, max_buf, 1, {batch, panel_rows, N}) ||
        (!pb && !ozaki::budget_add_buf(ws, max_buf, 1, {batch, n_pad, k_pad}))) return false;
    out_bytes = ws;
    return true;
}

bool z_choose_budgeted_2m_3d_block_config(
    const ozaki_metal_zgemm_runtime_t &rt,
    int M, int N, int K, int s,
    const ResolvedZgemmOptions &ro,
    bool has_nocopy_a, bool has_nocopy_b, bool has_nocopy_c,
    uint64_t ws_budget_bytes,
    ozaki::BlockShape &out_cfg) {
    return ozaki::budgeted_blocks(M, N, K, out_cfg, [&](int bm, int bn, int bk) {
        uint64_t est = 0;
        return z_estimate_2m_3d_workspace_bytes(
                   rt, M, N, K, s, bm, bn, bk, ro,
                   has_nocopy_a, has_nocopy_b, has_nocopy_c, est) &&
               est <= ws_budget_bytes;
    });
}

bool z_choose_2m_3d_block_config(
    const ozaki_metal_ctx_t *ctx,
    const ozaki_metal_zgemm_runtime_t &rt,
    int M, int N, int K, int s,
    const ozaki_metal_prepared_b_zgemm_t *pb,
    const ResolvedZgemmOptions &ro,
    ozaki::BlockShape &out_cfg) {
    if (!ctx || M <= 0 || N <= 0 || K <= 0 || s <= 0 || pb != nullptr) {
        return false;
    }
    if (ro.collect_timeline == OZAKI_METAL_TIMELINE_STAGES) {
        return false;
    }

    return ozaki::choose_blocks(M, N, K, 2 * s,
                                ozaki::block_size_override("OZAKI_METAL_Z2M_LARGE_BLOCK_DIM"),
                                ozaki_metal_resource_profile(ctx), rt.supports_apple10,
                                rt.dev.recommendedMaxWorkingSetSize,
                                rt.dev ? rt.dev.maxBufferLength : UINT64_MAX,
                                ro.scale_mode, false, out_cfg);
}

id<MTLBuffer> z_wrap_nocopy_for_budget(
    id<MTLDevice> dev, const void *ptr, size_t bytes) {
#ifdef OZAKI_ENABLE_TEST_HOOKS
    if (z_test_should_fail_nocopy_wrap()) return nil;
#endif
    return ozaki_mtl_wrap_nocopy_buffer(dev, ptr, bytes);
}

/* Exact 3D modular outer-blocked ZGEMM 2M (BM x BN x BK) for large complex matrices.
 * Computes global mu[0..M) & nu[0..N) once across full K with strict pre-write finiteness
 * and imbalance checks (leaving C 100% untouched on non-finite or imbalance escalation),
 * bounds workspace to O(2*s * (BM*BK + BN*BK + BM*BN)), and preserves bit-for-bit CRT parity. */
int z_run_2m_3d_blocked_locked(
    ozaki_metal_ctx_t *ctx,
    const ozaki_metal_zgemm_runtime_t &rt,
    ZgemmMetalState *st,
    const ZBlasLayout &layout,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A_host, size_t a_span_bytes,
    const ozaki_complex64_t *B_host, size_t b_span_bytes,
    ozaki_complex64_t beta, ozaki_complex64_t *C_host, size_t c_span_bytes,
    const ResolvedZgemmOptions &ro,
    const ozaki_z2m_moduli_table_t &ztbl,
    double log2_budget,
    const ozaki::BlockShape &cfg,
    uint64_t start_ns,
    ozaki_metal_zgemm_info_t *out_info,
    uint64_t ws_budget_bytes,
    const ozaki::BudgetedPrewrappedNoCopy *prewrapped) {
    const int s = ztbl.s;
    const int batch = 2 * s;
    const int bm_pad_max = ozaki_mtl_round_up_i(cfg.bm, rt.tile_m);
    const int bn_pad_max = ozaki_mtl_round_up_i(cfg.bn, rt.tile_n);
    const int bk_pad_max = ozaki_mtl_round_up_i(cfg.bk, 32);
    const int k_block = z_resolve_safe_k_block(rt.max_safe_k_block);
    if (bm_pad_max <= 0 || bn_pad_max <= 0 || bk_pad_max <= 0 ||
        (int64_t)bm_pad_max * (int64_t)bk_pad_max > INT32_MAX ||
        (int64_t)bn_pad_max * (int64_t)bk_pad_max > INT32_MAX) {
        return -1;
    }

    const int tiles_m = 1 + (M - 1) / cfg.bm;
    const int tiles_n = 1 + (N - 1) / cfg.bn;
    const int tiles_k = 1 + (K - 1) / cfg.bk;
    if (int64_t(tiles_m) * tiles_n > INT_MAX) return -1;
    const bool beta_zero = (beta.re == 0.0 && beta.im == 0.0);
    const int eff_imbalance = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) ? ro.imbalance_delta_bits : 0;

    ozaki_mtl_z2m_moduli_buf_t mbuf = {};
    z_fill_moduli_buf(ztbl, mbuf);

    ozaki_mtl_z2m_crt_params_t crt_params_base = {};
    z_fill_crt_params(ztbl, cfg.bm, cfg.bn, crt_params_base);

    ozaki_mtl_z2m_epilogue_t ep_base = {};
    if (!z_fill_epilogue(alpha, beta, layout.c_row_stride, layout.c_col_stride, ep_base)) {
        return kZgemmNonFinite;
    }

    std::lock_guard<std::mutex> lock(st->mutex);
    if (st->async_in_flight) return -1;
    ZgemmIdleBufferGuard idle_buffers{st, ozaki_metal_resource_profile(ctx), ws_budget_bytes < UINT64_MAX};
#ifdef OZAKI_ENABLE_TEST_HOOKS
    idle_buffers.ctx = ctx;
#endif
    if (ws_budget_bytes < UINT64_MAX) {
        trim_zgemm_idle_buffers_locked(st, 0);
    }

    uint64_t workspace = 0;
    int packed_a = 0;
    int packed_b = 0;
    int packed_c = 0;
    uint32_t fast_host_vectors = 0;
    bool scaled_gpu = false;
    const bool profile_enabled = out_info && ro.collect_timeline != OZAKI_METAL_TIMELINE_OFF;
    Z2mTimeline timeline(profile_enabled ? &out_info->profile : nullptr,
                         start_ns, M, ozaki_mtl_round_up_i(M, rt.tile_m),
                         N, ozaki_mtl_round_up_i(N, rt.tile_n));

    @autoreleasepool {
        /* Declare temporary NoCopy wrappers BEFORE drain_guard so any early unwind
         * waits for all committed CBs before releasing caller-backed memory. */
        id<MTLBuffer> nocopy_A = (prewrapped && prewrapped->active)
            ? prewrapped->buf_a : ozaki_mtl_wrap_nocopy_buffer(rt.dev, A_host, a_span_bytes);
        id<MTLBuffer> nocopy_B = (prewrapped && prewrapped->active)
            ? prewrapped->buf_b : ozaki_mtl_wrap_nocopy_buffer(rt.dev, B_host, b_span_bytes);
        id<MTLBuffer> nocopy_C = (prewrapped && prewrapped->active)
            ? prewrapped->buf_c : ozaki_mtl_wrap_nocopy_buffer(rt.dev, C_host, c_span_bytes);

        const bool has_full_a = (nocopy_A != nil);
        const bool has_full_b = (nocopy_B != nil);
        const bool has_full_c = (nocopy_C != nil);
        // An explicit 3D block size can exceed the automatic profile limit.
        uint64_t limit = ws_budget_bytes;
        if (rt.profile != OZAKI_RESOURCE_PROFILE_PERFORMANCE) {
            limit = ozaki_mtl_profile_working_set_limit(rt.dev.recommendedMaxWorkingSetSize, rt.profile, limit);
            uint64_t bytes = 0;
            if (!z_estimate_2m_3d_workspace_bytes(rt, M, N, K, s, cfg.bm, cfg.bn, cfg.bk, ro,
                    has_full_a, has_full_b, has_full_c, bytes) || bytes > limit) return -2;
        }
        const bool need_tile_a_z = !has_full_a;
        const bool need_tile_b_z = !has_full_b;
        const bool need_tile_c_z = !has_full_c;

        if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_mu, sizeof(int32_t), {M}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_nu, sizeof(int32_t), {N}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_moduli_2s, sizeof(uint32_t), {2 * OZAKI_MTL_Z2M_MAX_MODULI}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_A_mod, 1, {batch, bm_pad_max, bk_pad_max}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_B_mod, 1, {batch, bn_pad_max, bk_pad_max}, workspace) ||
            !ozaki_mtl_alloc_shared(rt.dev, st->buf_C_rem, 1, {batch, cfg.bm, cfg.bn}, workspace)) {
            return -2;
        }
        if (need_tile_a_z) {
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_A_z, sizeof(ozaki_complex64_t), {cfg.bm, cfg.bk}, workspace)) {
                return -2;
            }
            packed_a = 1;
        }
        if (need_tile_b_z) {
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_B_z, sizeof(ozaki_complex64_t), {cfg.bn, cfg.bk}, workspace)) {
                return -2;
            }
            packed_b = 1;
        }
        if (need_tile_c_z) {
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_C_z, sizeof(ozaki_complex64_t), {cfg.bm, cfg.bn}, workspace)) {
                return -2;
            }
            packed_c = 1;
        }
        z_fill_duplicated_moduli(st->buf_moduli_2s, ztbl);

        auto with_concurrent_encoder = [](id<MTLCommandBuffer> cb, auto encode) {
            if (!cb) return false;
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) return false;
            const bool ok = encode(enc);
            [enc endEncoding];
            return ok;
        };

        /* Step 1: Global mu[0..M), nu[0..N) & strict pre-write finiteness / imbalance checks. */
        bool allow_gpu_scale = (ro.scale_mode == OZAKI_SCALE_FAST && has_full_a && has_full_b);
        if (allow_gpu_scale && limit < UINT64_MAX) {
            uint64_t sc_est = 0;
            if (!z_estimate_2m_gpu_scale_bytes(
                    (size_t)rt.dev.maxBufferLength, M, N, K,
                    layout.a_vec_stride, layout.a_elem_stride,
                    layout.b_vec_stride, layout.b_elem_stride, false, sc_est) ||
                workspace > limit || sc_est > limit - workspace) {
                allow_gpu_scale = false;
            }
        }
        if (allow_gpu_scale) {
            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_scan_a, sizeof(ozaki_mtl_z2m_scale_stats_t), {M}, workspace) ||
                !ozaki_mtl_alloc_shared(rt.dev, st->buf_scan_b, sizeof(ozaki_mtl_z2m_scale_stats_t), {N}, workspace) ||
                !ozaki_mtl_alloc_shared(rt.dev, st->buf_status, sizeof(uint32_t), {2}, workspace)) {
                return -2;
            }
            const uint32_t tg_threads =
                (st->pso_scale_only_256 && st->pso_scale_only_256.maxTotalThreadsPerThreadgroup >= 256)
                    ? 256u : 128u;
            const bool use_col_a = (layout.a_vec_stride == 1u && layout.a_elem_stride > 1u && K >= 32);
            const bool use_col_b = (layout.b_vec_stride == 1u && layout.b_elem_stride > 1u && K >= 32);

            uint32_t col_chunk_k = 0u, col_chunks = 0u, col_terms = 0u;
            if (use_col_a || use_col_b) {
                z_choose_col_chunks((uint32_t)K, col_chunk_k, col_chunks, col_terms);
                if (use_col_a &&
                    !ozaki_mtl_alloc_shared(rt.dev, st->buf_col_partials_a,
                                            sizeof(ozaki_mtl_z2m_col_partial_t),
                                            {(int)col_chunks, M}, workspace)) {
                    return -2;
                }
                if (use_col_b &&
                    !ozaki_mtl_alloc_shared(rt.dev, st->buf_col_partials_b,
                                            sizeof(ozaki_mtl_z2m_col_partial_t),
                                            {(int)col_chunks, N}, workspace)) {
                    return -2;
                }
            }

            const uint32_t fused_terms = 2u * (((uint32_t)K + tg_threads - 1u) / tg_threads);
            const uint32_t a_terms = use_col_a ? col_terms : fused_terms;
            const uint32_t b_terms = use_col_b ? col_terms : fused_terms;

            ozaki_mtl_z2m_fused_se_params_t fa = {};
            ozaki_mtl_z2m_col_chunk_params_t cca = {};
            ozaki_mtl_z2m_col_reduce_params_t cra = {};
            if (use_col_a) {
                cca = {(uint32_t)M, (uint32_t)K, layout.a_vec_stride, layout.a_elem_stride,
                       col_chunk_k, col_chunks, 0u, 0u};
                z_fill_col_reduce_params((uint32_t)M, (uint32_t)K, col_chunks, col_terms,
                                         eff_imbalance, log2_budget, cra);
            } else {
                z_fill_fused_se_params(M, K, M, K, s, layout.conj_a,
                                       layout.a_vec_stride, layout.a_elem_stride,
                                       eff_imbalance, tg_threads, log2_budget, fa);
            }

            ozaki_mtl_z2m_fused_se_params_t fb = {};
            ozaki_mtl_z2m_col_chunk_params_t ccb = {};
            ozaki_mtl_z2m_col_reduce_params_t crb = {};
            if (use_col_b) {
                ccb = {(uint32_t)N, (uint32_t)K, layout.b_vec_stride, layout.b_elem_stride,
                       col_chunk_k, col_chunks, 0u, 0u};
                z_fill_col_reduce_params((uint32_t)N, (uint32_t)K, col_chunks, col_terms,
                                         eff_imbalance, log2_budget, crb);
            } else {
                z_fill_fused_se_params(N, K, N, K, s, layout.conj_b,
                                       layout.b_vec_stride, layout.b_elem_stride,
                                       eff_imbalance, tg_threads, log2_budget, fb);
            }

            auto *status_ptr = static_cast<uint32_t *>(st->buf_status.contents);
            status_ptr[0] = 0u;
            status_ptr[1] = 0u;

            id<MTLCommandBuffer> cb_scale = [rt.queue commandBuffer];
            bool ok_scale = (cb_scale != nil);
            if (ok_scale) {
                ok_scale = with_concurrent_encoder(cb_scale, [&](id<MTLComputeCommandEncoder> enc) {
                    bool r = use_col_a
                        ? z_encode_col_chunked_enc(st, enc, nocopy_A, st->buf_col_partials_a, cca)
                        : z_encode_scale_only_enc(st, enc, nocopy_A, st->buf_mu, st->buf_scan_a,
                                                  st->buf_status, fa, tg_threads);
                    if (r) {
                        r = use_col_b
                            ? z_encode_col_chunked_enc(st, enc, nocopy_B, st->buf_col_partials_b, ccb)
                            : z_encode_scale_only_enc(st, enc, nocopy_B, st->buf_nu, st->buf_scan_b,
                                                      st->buf_status, fb, tg_threads);
                    }
                    if (r && !beta_zero && has_full_c) {
                        r = z_encode_finite_check_enc(st, enc, nocopy_C, st->buf_status,
                                                      (uint32_t)M, (uint32_t)N,
                                                      layout.c_row_stride, layout.c_col_stride);
                    }
                    return r;
                });
            }
            if (ok_scale && (use_col_a || use_col_b)) {
                ok_scale = with_concurrent_encoder(cb_scale, [&](id<MTLComputeCommandEncoder> enc) {
                    bool r = true;
                    if (use_col_a) {
                        r = z_encode_col_reduce_enc(st, enc, st->buf_col_partials_a,
                                                    st->buf_mu, st->buf_scan_a, st->buf_status, cra);
                    }
                    if (r && use_col_b) {
                        r = z_encode_col_reduce_enc(st, enc, st->buf_col_partials_b,
                                                    st->buf_nu, st->buf_scan_b, st->buf_status, crb);
                    }
                    return r;
                });
            }
            if (!ok_scale) return -3;
            if (!timeline.submit(cb_scale, OZAKI_METAL_STAGE_SCALE, -1, -1, 0, M,
                                 ozaki_mtl_round_up_i(M, rt.tile_m))) {
                return -3;
            }

            const uint32_t flag = status_ptr[0];
            if ((flag & OZ_ZFLAG_NONFINITE) != 0u) return kZgemmNonFinite;
            if (!beta_zero && !has_full_c &&
                !ozaki::all_finite_strided(M, N, C_host, layout.c_row_stride, layout.c_col_stride)) {
                return kZgemmNonFinite;
            }
            if ((flag & OZ_ZFLAG_IMBALANCED) != 0u) return kZgemmImbalanced;
            if ((flag & OZ_ZFLAG_AMBIGUOUS) != 0u) {
                fast_host_vectors += z_finish_fast_shifts_host_terms(
                    (uint32_t)M, (uint32_t)K, layout.a_vec_stride, layout.a_elem_stride, a_terms,
                    static_cast<const ozaki_mtl_z2m_scale_stats_t *>(st->buf_scan_a.contents),
                    A_host, log2_budget,
                    static_cast<int32_t *>(st->buf_mu.contents));
                fast_host_vectors += z_finish_fast_shifts_host_terms(
                    (uint32_t)N, (uint32_t)K, layout.b_vec_stride, layout.b_elem_stride, b_terms,
                    static_cast<const ozaki_mtl_z2m_scale_stats_t *>(st->buf_scan_b.contents),
                    B_host, log2_budget,
                    static_cast<int32_t *>(st->buf_nu.contents));
            }
            scaled_gpu = true;
        } else {
            /* Unaligned non-NoCopy inputs (FAST) or ACCU scaling: scan directly on host memory
             * without allocating full-matrix Metal staging copies. */
            const int da = z_scan_vectors_finite_and_imbalance(
                M, K, A_host, layout.a_vec_stride, layout.a_elem_stride);
            if (da == -2) return kZgemmNonFinite;
            const int db = z_scan_vectors_finite_and_imbalance(
                N, K, B_host, layout.b_vec_stride, layout.b_elem_stride);
            if (db == -2) return kZgemmNonFinite;
            if (!beta_zero &&
                !ozaki::all_finite_strided(M, N, C_host, layout.c_row_stride, layout.c_col_stride)) {
                return kZgemmNonFinite;
            }
            if (eff_imbalance > 0 && (da > eff_imbalance || db > eff_imbalance)) {
                return kZgemmImbalanced;
            }

            auto *mu_ptr = static_cast<int32_t *>(st->buf_mu.contents);
            auto *nu_ptr = static_cast<int32_t *>(st->buf_nu.contents);
            if (ro.scale_mode == OZAKI_SCALE_FAST) {
                if ((uint64_t)M * (uint64_t)K >= 65536ULL && M >= 32) {
                    ozaki_cpu_dispatch_apply((size_t)M, ^(size_t i) {
                        mu_ptr[i] = z_fast_shift_vector_host(
                            K, A_host + i * (size_t)layout.a_vec_stride,
                            layout.a_elem_stride, log2_budget);
                    });
                } else {
                    for (int i = 0; i < M; ++i) {
                        mu_ptr[i] = z_fast_shift_vector_host(
                            K, A_host + (size_t)i * (size_t)layout.a_vec_stride,
                            layout.a_elem_stride, log2_budget);
                    }
                }
                if ((uint64_t)N * (uint64_t)K >= 65536ULL && N >= 32) {
                    ozaki_cpu_dispatch_apply((size_t)N, ^(size_t j) {
                        nu_ptr[j] = z_fast_shift_vector_host(
                            K, B_host + j * (size_t)layout.b_vec_stride,
                            layout.b_elem_stride, log2_budget);
                    });
                } else {
                    for (int j = 0; j < N; ++j) {
                        nu_ptr[j] = z_fast_shift_vector_host(
                            K, B_host + (size_t)j * (size_t)layout.b_vec_stride,
                            layout.b_elem_stride, log2_budget);
                    }
                }
            } else {
                const size_t scale_bytes =
                    ozaki_compute_shifts_workspace_bytes(M, N, K, OZAKI_SCALE_ACCU);
                if (scale_bytes == SIZE_MAX || scale_bytes > UINT64_MAX - workspace) return -2;
                workspace += scale_bytes;
                const int accu_rc = z_compute_shifts_accu_host(
                    M, N, K,
                    A_host, layout.a_vec_stride, layout.a_elem_stride,
                    B_host, layout.b_vec_stride, layout.b_elem_stride,
                    log2_budget, mu_ptr, nu_ptr);
                if (accu_rc != 0) return accu_rc;
            }
        }

        /* Step 2: 3D modular outer-blocked execution with 2-deep CB pipelining & RAII drain. */
        struct Z2mBlockedPending {
            id<MTLCommandBuffer> cb = nil;
            uint64_t submit_ns = 0;
            int tile_idx = 0;
            int row_begin = 0;
            int rows = 0;
            int rows_pad = 0;
        };
        struct Z2mBlockedDrainGuard {
            Z2mBlockedPending slots[2];
            int head = 0;
            int count = 0;

            bool empty() const noexcept { return count == 0; }
            bool full() const noexcept { return count >= 2; }

            void push(Z2mBlockedPending pending) noexcept {
                const int idx = (head + count) & 1;
                slots[idx] = pending;
                ++count;
            }

            Z2mBlockedPending pop() noexcept {
                Z2mBlockedPending front = slots[head];
                slots[head] = {};
                head = (head + 1) & 1;
                --count;
                return front;
            }

            ~Z2mBlockedDrainGuard() {
                while (count > 0) {
                    id<MTLCommandBuffer> cb = slots[head].cb;
                    slots[head] = {};
                    head = (head + 1) & 1;
                    --count;
                    if (cb) [cb waitUntilCompleted];
                }
            }
        } drain_guard;

        auto drain_one = [&]() -> bool {
            if (drain_guard.empty()) return true;
            Z2mBlockedPending front = drain_guard.pop();
            return timeline.retire(front.cb, OZAKI_METAL_STAGE_GPU_PANEL, front.submit_ns,
                                   front.tile_idx, 0, front.row_begin, front.rows, front.rows_pad);
        };
        auto drain_all = [&]() -> bool {
            while (!drain_guard.empty()) {
                if (!drain_one()) return false;
            }
            return true;
        };

        int cached_a_i0 = -1, cached_a_k0 = -1;
        int cached_b_j0 = -1, cached_b_k0 = -1;
        const ozaki::BlockOrder traversal(tiles_m, tiles_n, tiles_k);
        int out_tile_idx = 0;
#ifdef OZAKI_ENABLE_TEST_HOOKS
        if (ws_budget_bytes < UINT64_MAX) {
            ozaki_metal_record_live_z_workspace_for_test(ctx, z_reserved_bytes(st));
        }
#endif

        for (int oi = 0; oi < traversal.outer; ++oi) {
            for (int ii = 0; ii < traversal.inner; ++ii) {
                const auto [ti, tj, reverse_k] = traversal.at(oi, ii, out_tile_idx);
                const int i0 = ti * cfg.bm;
                const int j0 = tj * cfg.bn;
                const int bm = std::min(cfg.bm, M - i0);
                const int bn = std::min(cfg.bn, N - j0);
                const int bm_pad = ozaki_mtl_round_up_i(bm, rt.tile_m);
                const int bn_pad = ozaki_mtl_round_up_i(bn, rt.tile_n);
                const int cur_tile_idx = out_tile_idx++;

                for (int k_step = 0; k_step < tiles_k; ++k_step) {
                    const int tk = reverse_k ? (tiles_k - 1 - k_step) : k_step;
                    const int k0 = tk * cfg.bk;
                    const int bk = std::min(cfg.bk, K - k0);
                    const int bk_pad = ozaki_mtl_round_up_i(bk, 32);
                    const bool is_first_k = (k_step == 0);
                    const bool is_last_k = (k_step + 1 == tiles_k);

                    const bool need_a = (cached_a_i0 != i0 || cached_a_k0 != k0);
                    const bool need_b = (cached_b_j0 != j0 || cached_b_k0 != k0);
                    const bool host_writes_inputs =
                        (need_a && need_tile_a_z) ||
                        (need_b && need_tile_b_z) ||
                        (is_last_k && need_tile_c_z && !beta_zero);
                    if (host_writes_inputs && !drain_all()) {
                        return -3;
                    }

                    uint32_t a_vec = layout.a_vec_stride;
                    uint32_t a_elem = layout.a_elem_stride;
                    id<MTLBuffer> a_src_buf = nocopy_A;
                    size_t a_src_off = ((size_t)i0 * (size_t)layout.a_vec_stride +
                                        (size_t)k0 * (size_t)layout.a_elem_stride) *
                                       sizeof(ozaki_complex64_t);
                    if (need_a && need_tile_a_z) {
                        ozaki::pack_subtile_to_tight(
                            A_host, i0, k0, bm, bk,
                            layout.a_vec_stride, layout.a_elem_stride, layout.a_k_contig,
                            static_cast<ozaki_complex64_t *>(st->buf_A_z.contents));
                        a_src_buf = st->buf_A_z;
                        a_src_off = 0;
                        a_vec = layout.a_k_contig ? (uint32_t)bk : 1u;
                        a_elem = layout.a_k_contig ? 1u : (uint32_t)bm;
                    }

                    uint32_t b_vec = layout.b_vec_stride;
                    uint32_t b_elem = layout.b_elem_stride;
                    id<MTLBuffer> b_src_buf = nocopy_B;
                    size_t b_src_off = ((size_t)j0 * (size_t)layout.b_vec_stride +
                                        (size_t)k0 * (size_t)layout.b_elem_stride) *
                                       sizeof(ozaki_complex64_t);
                    if (need_b && need_tile_b_z) {
                        ozaki::pack_subtile_to_tight(
                            B_host, j0, k0, bn, bk,
                            layout.b_vec_stride, layout.b_elem_stride, layout.b_k_contig,
                            static_cast<ozaki_complex64_t *>(st->buf_B_z.contents));
                        b_src_buf = st->buf_B_z;
                        b_src_off = 0;
                        b_vec = layout.b_k_contig ? (uint32_t)bk : 1u;
                        b_elem = layout.b_k_contig ? 1u : (uint32_t)bn;
                    }

                    if (is_last_k && need_tile_c_z && !beta_zero) {
                        ozaki::pack_subtile_to_tight(
                            C_host, i0, j0, bm, bn,
                            layout.c_row_stride, layout.c_col_stride, layout.c_row_major,
                            static_cast<ozaki_complex64_t *>(st->buf_C_z.contents));
                    }

                    while (drain_guard.full()) {
                        if (!drain_one()) return -3;
                    }

#ifdef OZAKI_ENABLE_TEST_HOOKS
                    id<MTLCommandBuffer> cb = z_test_should_fail_blocked_cb()
                        ? nil : [rt.queue commandBuffer];
#else
                    id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
#endif
                    if (!cb) return -3;

                    bool enc_ok = true;
                    if (need_a || need_b) {
                        enc_ok = with_concurrent_encoder(cb, [&](id<MTLComputeCommandEncoder> enc) {
                            bool r = true;
                            if (need_a) {
                                const ozaki_mtl_z2m_encode_params_t ea = {
                                    bm, bk, bm_pad, bk_pad, s, layout.conj_a ? 1u : 0u,
                                    a_vec, a_elem, 0, 0u, (uint32_t)bm, 0u};
                                r = z_encode_operand_enc(
                                    st, enc, a_src_buf, st->buf_mu, st->buf_A_mod,
                                    mbuf, ea, a_src_off, (size_t)i0 * sizeof(int32_t));
                            }
                            if (r && need_b) {
                                const ozaki_mtl_z2m_encode_params_t eb = {
                                    bn, bk, bn_pad, bk_pad, s, layout.conj_b ? 1u : 0u,
                                    b_vec, b_elem, 0, 0u, (uint32_t)bn, 0u};
                                r = z_encode_operand_enc(
                                    st, enc, b_src_buf, st->buf_nu, st->buf_B_mod,
                                    mbuf, eb, b_src_off, (size_t)j0 * sizeof(int32_t));
                            }
                            return r;
                        });
                    }

                    ozaki_mtl_gemm_params_t gp = {};
                    gp.M = bm;
                    gp.N = bn;
                    gp.M_pad = bm_pad;
                    gp.N_pad = bn_pad;
                    gp.K_pad = bk_pad;
                    gp.swizzle_log2 = z_resolve_effective_swizzle(
                        rt.supports_apple10, ro.tile_swizzle_log2, ro.has_explicit_swizzle,
                        bm, bn, rt.tile_m, rt.tile_n);

                    bool step_ok = enc_ok && z_encode_gemm_k_blocks(
                        rt, cb, batch, k_block,
                        st->buf_A_mod, st->buf_B_mod, st->buf_C_rem,
                        st->buf_moduli_2s, gp, nil, !is_first_k);

                    if (step_ok && is_last_k) {
                        ozaki_mtl_z2m_crt_params_t cp_tile = crt_params_base;
                        cp_tile.M = bm;
                        cp_tile.N = bn;
                        id<MTLBuffer> c_dst_buf = has_full_c ? nocopy_C : st->buf_C_z;
                        const uint32_t c_pr = has_full_c
                            ? layout.c_row_stride : (layout.c_row_major ? (uint32_t)bn : 1u);
                        const uint32_t c_pc = has_full_c
                            ? layout.c_col_stride : (layout.c_row_major ? 1u : (uint32_t)bm);
                        const size_t c_off = has_full_c
                            ? (((size_t)i0 * (size_t)layout.c_row_stride +
                                (size_t)j0 * (size_t)layout.c_col_stride) *
                               sizeof(ozaki_complex64_t))
                            : 0;
                        const size_t mu_off = (size_t)i0 * sizeof(int32_t);
                        const size_t nu_off = (size_t)j0 * sizeof(int32_t);
                        ozaki_mtl_z2m_epilogue_t ep_tile = ep_base;
                        ep_tile.c_row_stride = c_pr;
                        ep_tile.c_col_stride = c_pc;
                        step_ok = z_encode_crt_cb(
                            st, cb, st->buf_C_rem, st->buf_mu, st->buf_nu,
                            c_dst_buf, cp_tile, ep_tile, nil, mu_off, c_off,
                            nil, nullptr, nu_off);
                    }
                    if (!step_ok) return -3;

                    if (need_a) {
                        cached_a_i0 = i0;
                        cached_a_k0 = k0;
                    }
                    if (need_b) {
                        cached_b_j0 = j0;
                        cached_b_k0 = k0;
                    }

                    const uint64_t submit_ns = profile_enabled ? ozaki_mtl_now_ns() : 0;
                    drain_guard.push({cb, submit_ns, cur_tile_idx, i0, bm, bm_pad});
                    [cb commit];

                    if (is_last_k && need_tile_c_z) {
                        if (!drain_all()) return -3;
                        ozaki::unpack_tight_to_subtile(
                            static_cast<const ozaki_complex64_t *>(st->buf_C_z.contents),
                            C_host, i0, j0, bm, bn,
                            layout.c_row_stride, layout.c_col_stride, layout.c_row_major);
                    }
                }
            }
        }

        if (!drain_all()) return -3;
        nocopy_A = nil;
        nocopy_B = nil;
        nocopy_C = nil;
    }

    uint64_t reported_ws = workspace;
    if (ws_budget_bytes < UINT64_MAX) {
        reported_ws = std::max(workspace, z_reserved_bytes(st));
#ifdef OZAKI_ENABLE_TEST_HOOKS
        ozaki_metal_record_live_z_workspace_for_test(ctx, z_reserved_bytes(st));
#endif
        @autoreleasepool {
            trim_zgemm_idle_buffers_locked(st, 0);
        }
#ifdef OZAKI_ENABLE_TEST_HOOKS
        ozaki_metal_record_live_z_workspace_for_test(ctx, z_reserved_bytes(st));
#endif
    }

    if (out_info) {
        const int bk_tail = K - (tiles_k - 1) * cfg.bk;
        const int bk_pad_tail = ozaki_mtl_round_up_i(bk_tail, 32);
        out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start_ns) * 1e-6;
        timeline.finish();
        out_info->profile.effective_k_block = k_block;
        out_info->profile.k_block_count =
            (tiles_k - 1) * (1 + (bk_pad_max - 1) / k_block) +
            (1 + (bk_pad_tail - 1) / k_block);
        out_info->profile.actual_scale_backend = scaled_gpu ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
        out_info->profile.actual_encode_backend = OZAKI_METAL_GPU;
        out_info->profile.actual_crt_backend = OZAKI_METAL_GPU;
        out_info->profile.actual_crt_mode = OZAKI_CRT_LIMB16;
        out_info->profile.panel_rows = cfg.bm;
        out_info->profile.panel_count = tiles_m * tiles_n;
        out_info->profile.slot_count = 1;
        out_info->profile.tile_m = rt.tile_m;
        out_info->profile.tile_n = rt.tile_n;
        out_info->profile.tile_simdgroups = rt.tile_sg;
        out_info->profile.workspace_bytes = reported_ws;
        out_info->profile.workspace_reserved_bytes = z_reserved_bytes(st);
        out_info->profile.fast_host_vectors = fast_host_vectors;
        out_info->actual_backend = OZAKI_BACKEND_METAL;
        out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        out_info->actual_s = s;
        out_info->actual_zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        out_info->fell_back_nonfinite = 0;
        out_info->fell_back_imbalance = 0;
        out_info->packed_a = packed_a;
        out_info->packed_b = packed_b;
        out_info->packed_c = packed_c;
        out_info->pad0 = 0;
    }
    return 0;
}

} // namespace ozaki_zgemm_host
