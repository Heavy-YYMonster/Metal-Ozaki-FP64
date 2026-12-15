#include "ozaki_metal_zgemm_prepared.h"
#include "ozaki_metal_zgemm_2m.h"
#include "ozaki_metal_zgemm_4m.h"
#include "ozaki_metal_zgemm_encode.h"
#include "../ozaki_scaling.h"
#include <cmath>
#include <cstring>
#include <vector>

using namespace ozaki_zgemm_host;

/* ============================================================================
 * Public API: Prepared-B Complex ZGEMM (prepare / execute / destroy)
 * ============================================================================ */

void ozaki_metal_prepared_b_zgemm_destroy(ozaki_metal_prepared_b_zgemm_t *pb) {
    if (!pb) return;
    @autoreleasepool {
        if (pb->pb_re) {
            ozaki_metal_prepared_b_destroy(pb->pb_re);
            pb->pb_re = nullptr;
        }
        if (pb->pb_im) {
            ozaki_metal_prepared_b_destroy(pb->pb_im);
            pb->pb_im = nullptr;
        }
        pb->buf_B_mod_2m = nil;
        pb->buf_nu_2m = nil;
        if (pb->b_z_tight_raw) {
            free(pb->b_z_tight_raw);
            pb->b_z_tight_raw = nullptr;
            pb->b_z_tight_alloc_bytes = 0;
        }
        delete pb;
    }
}

namespace ozaki_zgemm_host {

static bool z_alloc_and_copy_tight_b_raw(
    ozaki_metal_prepared_b_zgemm_t *pb, const ozaki_complex64_t *B, int ldb, size_t tight_bytes) {
    const size_t ps = ozaki_mtl_host_page_size();
    if (tight_bytes > SIZE_MAX - ps) return false;
    const size_t alloc_bytes = std::max(ps, ((tight_bytes + ps - 1u) / ps) * ps);
    void *raw = nullptr;
    if (posix_memalign(&raw, ps, alloc_bytes) != 0 || !raw) {
        return false;
    }
    auto *dst = static_cast<ozaki_complex64_t *>(raw);
    ozaki::pack_strided_to_tight(B, pb->b_phys_outer, pb->b_phys_inner, ldb, dst);
    if (alloc_bytes > tight_bytes) {
        memset(static_cast<char *>(raw) + tight_bytes, 0, alloc_bytes - tight_bytes);
    }
    pb->b_z_tight_raw = dst;
    pb->b_z_tight_alloc_bytes = alloc_bytes;
    return true;
}

/* Lazily builds & caches 4M split real (pb_re, pb_im) from pb->b_z_tight_raw via GPU
 * deinterleave (zero-copy wrapped when <= maxBufferLength). Must NOT be called while
 * holding ZgemmMetalState::mutex.
 * Returns: 0 on success (pb->has_4m == true), 1 if non-finite B, <0 on error. */
static int z_build_prepared_b_4m(const ozaki_metal_prepared_b_zgemm_t *pb) {
    if (!pb || !pb->ctx) return -1;
    std::lock_guard<std::mutex> lock(pb->lazy_4m_mutex);
    if (pb->has_4m) return 0;
    if (pb->K == 0 || pb->N == 0) {
        pb->has_4m = true;
        return 0;
    }
    if (!pb->b_z_tight_raw) return -1;

    ozaki_metal_zgemm_runtime_t rt = {};
    ZgemmMetalState *st = z_ensure_state(pb->ctx, rt);
    if (!st) return -3;

    ozaki_metal_prepared_b_t *new_re = nullptr;
    ozaki_metal_prepared_b_t *new_im = nullptr;
    bool b_has_re = true, b_has_im = true;
    int rc = 0;

    {
        Z4mScratchLease lease(st,
            ozaki_mtl_profile_idle_plane_limit(ozaki_metal_resource_profile(pb->ctx)));
        uint64_t unused_ws = 0;
        @autoreleasepool {
            if (!ozaki_mtl_alloc_shared(rt.dev, lease.buf_B_re, sizeof(double), {pb->K, pb->N}, unused_ws) ||
                !ozaki_mtl_alloc_shared(rt.dev, lease.buf_B_im, sizeof(double), {pb->K, pb->N}, unused_ws) ||
                !ozaki_mtl_alloc_shared(rt.dev, lease.buf_status, sizeof(uint32_t), {4}, unused_ws)) {
                return -2;
            }
            id<MTLBuffer> nocopy_B = ozaki_mtl_wrap_nocopy_buffer(
                rt.dev, pb->b_z_tight_raw, pb->b_z_tight_alloc_bytes);
            id<MTLBuffer> b_src = nocopy_B;
            if (!b_src) {
                if (!ozaki_mtl_alloc_shared(rt.dev, lease.buf_B_z, sizeof(ozaki_complex64_t),
                                    {pb->K, pb->N}, unused_ws)) {
                    return -2;
                }
                b_src = lease.buf_B_z;
                memcpy(b_src.contents, pb->b_z_tight_raw,
                       (size_t)pb->K * (size_t)pb->N * sizeof(ozaki_complex64_t));
            }

            auto *status_ptr = static_cast<uint32_t *>(lease.buf_status.contents);
            status_ptr[0] = 0u;
            status_ptr[1] = 0u;

            id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
            if (!enc) return -3;
            const ozaki_mtl_z4m_deint_params_t dp = {
                (uint32_t)pb->K, (uint32_t)pb->N,
                pb->b_tight_elem, pb->b_tight_vec,
                pb->conj_b ? 1u : 0u, 1u, 2u, 0u};
            const bool ok = z_encode_4m_deint_enc(st, enc, b_src,
                                                  lease.buf_B_re, lease.buf_B_im,
                                                  lease.buf_status, dp);
            [enc endEncoding];
            if (!ok) return -3;
            [cb commit];
            [cb waitUntilCompleted];
            b_src = nil;
            nocopy_B = nil;
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;

            if ((status_ptr[0] & OZ_ZFLAG_NONFINITE) != 0u) {
                return kZgemmNonFinite;
            }
            b_has_re = (status_ptr[1] & 1u) != 0u;
            b_has_im = (status_ptr[1] & 2u) != 0u;

            ozaki_metal_gemm_options_t dopt;
            ozaki_metal_gemm_options_init(&dopt);
            dopt.s = pb->s_4m;
            dopt.scale_mode = OZAKI_SCALE_FAST;
            dopt.crt_mode = pb->crt_mode;
            dopt.backend = OZAKI_BACKEND_METAL;

            rc = ozaki_metal_prepare_b_dgemm(
                pb->ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, pb->K, pb->N,
                static_cast<const double *>(lease.buf_B_re.contents), pb->N, &dopt, &new_re);
            if (rc == 0) {
                rc = ozaki_metal_prepare_b_dgemm(
                    pb->ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, pb->K, pb->N,
                    static_cast<const double *>(lease.buf_B_im.contents), pb->N, &dopt, &new_im);
            }
        }
    }

    if (rc != 0) {
        if (new_re) ozaki_metal_prepared_b_destroy(new_re);
        if (new_im) ozaki_metal_prepared_b_destroy(new_im);
        return rc;
    }
    pb->pb_re = new_re;
    pb->pb_im = new_im;
    pb->b_has_re = b_has_re;
    pb->b_has_im = b_has_im;
    pb->has_4m = true;
    return 0;
}

} // namespace ozaki_zgemm_host

int ozaki_metal_prepare_b_zgemm(
    ozaki_metal_ctx_t *ctx,
    int order, int trans_b,
    int K, int N,
    const ozaki_complex64_t *B, int ldb,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_prepared_b_zgemm_t **out_pb) {
    if (!out_pb) return -1;
    *out_pb = nullptr;
    if (!ctx || K < 0 || N < 0) return -1;
    const OzakiCpuScope cpu(ozaki_metal_resource_profile(ctx));

    ZBlasLayout layout = {};
    ResolvedZgemmOptions ro = {};
    const int dummy_lda = (order == OZAKI_ROW_MAJOR) ? std::max(1, K) : 1;
    const int dummy_ldc = (order == OZAKI_ROW_MAJOR) ? std::max(1, N) : 1;
    const bool check_b = (K > 0 && N > 0);
    if (!layout.init(order, OZAKI_NO_TRANS, trans_b, 1, N, K, dummy_lda, ldb, dummy_ldc, check_b) ||
        !z_resolve_options(options, ro)) {
        return -1;
    }
    if (ro.scale_mode != OZAKI_SCALE_FAST) {
        return -1;
    }

    const bool want_2m = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) ||
                         (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO && ro.s_2m > 0);
    /* Under AUTO with 2M enabled, build 4M lazily on demand (cuts prepare_b latency & RSS in half). */
    const bool eager_4m = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_4M) ||
                          (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO && !want_2m);
    const bool allow_lazy_4m = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) || eager_4m;

    ozaki_metal_zgemm_runtime_t rt = {};
    ZgemmMetalState *st = z_ensure_state(ctx, rt);
    if (!st) return -3;

    auto *pb = new (std::nothrow) ozaki_metal_prepared_b_zgemm_t();
    if (!pb) return -2;

    pb->ctx = ctx;
    pb->order = order;
    pb->trans_b = trans_b;
    pb->K = K;
    pb->N = N;
    pb->req_algo = ro.zgemm_algo;
    pb->s_2m = ro.s_2m;
    pb->s_4m = ro.s_4m;
    pb->crt_mode = (int)ro.crt_mode;
    pb->tile_n = rt.tile_n;
    pb->b_phys_outer = layout.b_phys_outer;
    pb->b_phys_inner = layout.b_phys_inner;
    pb->b_tight_vec  = layout.b_k_contig ? (uint32_t)K : 1u;
    pb->b_tight_elem = layout.b_k_contig ? 1u : (uint32_t)N;
    pb->conj_b = layout.conj_b;
    pb->allow_lazy_4m = allow_lazy_4m;

    if (want_2m && ozaki_z2m_moduli_init(ro.s_2m, &pb->ztbl) != 0) {
        ozaki_metal_prepared_b_zgemm_destroy(pb);
        return -1;
    }

    if (K == 0 || N == 0) {
        pb->has_2m = want_2m;
        pb->has_4m = eager_4m || allow_lazy_4m;
        *out_pb = pb;
        return 0;
    }

    size_t b_span_bytes = 0;
    if (!B || !ZBlasLayout::span(layout.b_phys_outer, layout.b_phys_inner, ldb, &b_span_bytes)) {
        ozaki_metal_prepared_b_zgemm_destroy(pb);
        return -1;
    }

    const int n_pad = ozaki_mtl_round_up_i(N, rt.tile_n);
    const int k_pad = ozaki_mtl_round_up_i(K, 32);
    if (n_pad <= 0 || k_pad <= 0 || (int64_t)n_pad * (int64_t)k_pad > INT32_MAX) {
        ozaki_metal_prepared_b_zgemm_destroy(pb);
        return -1;
    }
    pb->n_pad = n_pad;
    pb->k_pad = k_pad;

    size_t tight_bytes = 0;
    if (!ozaki_mtl_checked_size(rt.dev.maxBufferLength, sizeof(ozaki_complex64_t),
                        {layout.b_phys_outer, layout.b_phys_inner}, tight_bytes)) {
        ozaki_metal_prepared_b_zgemm_destroy(pb);
        return -2;
    }

    /* 1. Prepare 2M GPU-resident B_mod_2m + nu_2m + finiteness + exact max imbalance on GPU!
     * When caller's B is page-aligned (nocopy), launch GPU 2M encode directly from caller's B
     * and overlap the page-aligned host snapshot (posix_memalign + GCD memcpy) on CPU! */
    if (want_2m) {
        const int s = ro.s_2m;
        const int batch = 2 * s;
        size_t b_mod_bytes = 0, nu_bytes = 0;
        if (!ozaki_mtl_checked_size(rt.dev.maxBufferLength, 1, {batch, n_pad, k_pad}, b_mod_bytes) ||
            !ozaki_mtl_checked_size(rt.dev.maxBufferLength, sizeof(int32_t), {N}, nu_bytes)) {
            ozaki_metal_prepared_b_zgemm_destroy(pb);
            return -2;
        }

        const double log2_budget = ozaki_scaling_log2_budget(&pb->ztbl.crt_table);
        if (!std::isfinite(log2_budget)) {
            ozaki_metal_prepared_b_zgemm_destroy(pb);
            return -1;
        }

        ozaki_mtl_z2m_moduli_buf_t mbuf = {};
        z_fill_moduli_buf(pb->ztbl, mbuf);

        int rc2m = 0;
        {
            std::lock_guard<std::mutex> lock(st->mutex);
            if (st->async_in_flight) {
                rc2m = -1;
            } else @autoreleasepool {
                id<MTLBuffer> nocopy_caller_B = ozaki_mtl_wrap_nocopy_buffer(rt.dev, B, b_span_bytes);
                id<MTLBuffer> nocopy_tight_B = nil;
                id<MTLBuffer> b_gpu_src = nil;
                uint32_t src_vec = pb->b_tight_vec;
                uint32_t src_elem = pb->b_tight_elem;
                bool overlap_host_copy = false;

                if (nocopy_caller_B) {
                    b_gpu_src = nocopy_caller_B;
                    src_vec = layout.b_vec_stride;
                    src_elem = layout.b_elem_stride;
                    overlap_host_copy = true;
                } else {
                    if (!z_alloc_and_copy_tight_b_raw(pb, B, ldb, tight_bytes)) {
                        rc2m = -2;
                    } else {
                        nocopy_tight_B = ozaki_mtl_wrap_nocopy_buffer(
                            rt.dev, pb->b_z_tight_raw, pb->b_z_tight_alloc_bytes);
                        if (nocopy_tight_B) {
                            b_gpu_src = nocopy_tight_B;
                        } else {
                            uint64_t tmp_ws = 0;
                            if (!ozaki_mtl_alloc_shared(rt.dev, st->buf_B_z, sizeof(ozaki_complex64_t),
                                                {layout.b_phys_outer, layout.b_phys_inner}, tmp_ws)) {
                                rc2m = -2;
                            } else {
                                memcpy(st->buf_B_z.contents, pb->b_z_tight_raw, tight_bytes);
                                b_gpu_src = st->buf_B_z;
                            }
                        }
                    }
                }

                if (rc2m == 0) {
                    const size_t req_mod = std::max(b_mod_bytes, size_t{256});
                    const size_t req_nu = std::max(nu_bytes, size_t{256});
                    /* Reuse pre-faulted scratch buffer if size-matched (eliminates cold VM faults). */
                    if (st->buf_B_mod && st->buf_B_mod.length >= req_mod &&
                        st->buf_B_mod.length <= req_mod * 2u) {
                        pb->buf_B_mod_2m = st->buf_B_mod;
                        st->buf_B_mod = nil;
                    } else {
                        pb->buf_B_mod_2m = [rt.dev newBufferWithLength:req_mod
                                                              options:MTLResourceStorageModeShared];
                    }
                    if (st->buf_nu && st->buf_nu.length >= req_nu &&
                        st->buf_nu.length <= req_nu * 2u) {
                        pb->buf_nu_2m = st->buf_nu;
                        st->buf_nu = nil;
                    } else {
                        pb->buf_nu_2m = [rt.dev newBufferWithLength:req_nu
                                                           options:MTLResourceStorageModeShared];
                    }

                    uint64_t unused_ws = 0;
                    const bool use_col = (src_vec == 1u && src_elem > 1u && K >= 32);
                    uint32_t col_chunk_k = 0u, col_chunks = 0u, col_terms = 0u;
                    if (use_col) {
                        z_choose_col_chunks((uint32_t)K, col_chunk_k, col_chunks, col_terms);
                    }
                    if (!pb->buf_nu_2m || !pb->buf_B_mod_2m ||
                        !ozaki_mtl_alloc_shared(rt.dev, st->buf_scan_b, sizeof(ozaki_mtl_z2m_scale_stats_t), {N}, unused_ws) ||
                        !ozaki_mtl_alloc_shared(rt.dev, st->buf_status, sizeof(uint32_t), {4}, unused_ws) ||
                        (use_col && !ozaki_mtl_alloc_shared(rt.dev, st->buf_col_partials_b,
                                                    sizeof(ozaki_mtl_z2m_col_partial_t),
                                                    {(int)col_chunks, N}, unused_ws))) {
                        rc2m = -2;
                    } else {
                        const uint32_t tg_threads =
                            (st->pso_fused_256.maxTotalThreadsPerThreadgroup >= 256) ? 256u : 128u;
                        const uint32_t fused_terms = 2u * (((uint32_t)K + tg_threads - 1u) / tg_threads);
                        const uint32_t b_terms = use_col ? col_terms : fused_terms;

                        auto *status_ptr = static_cast<uint32_t *>(st->buf_status.contents);
                        status_ptr[0] = 0u;
                        status_ptr[1] = 0u;

                        ozaki_mtl_z2m_encode_params_t eb = {};
                        eb.rows = N; eb.cols = K; eb.rows_pad = n_pad; eb.cols_pad = k_pad;
                        eb.s = s; eb.conj_flag = layout.conj_b ? 1u : 0u;
                        eb.vec_stride = src_vec; eb.elem_stride = src_elem;
                        eb.imbalance_delta_bits = 0; eb.row_offset = 0u; eb.total_rows = (uint32_t)N;

                        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                        bool ok = (cb != nil);
                        if (ok && use_col) {
                            const ozaki_mtl_z2m_col_chunk_params_t ccb = {
                                (uint32_t)N, (uint32_t)K, src_vec, src_elem,
                                col_chunk_k, col_chunks, 0u, 0u};
                            ozaki_mtl_z2m_col_reduce_params_t crb = {};
                            z_fill_col_reduce_params((uint32_t)N, (uint32_t)K, col_chunks, col_terms,
                                                     -1 /* record max_delta */, log2_budget, crb);

                            id<MTLComputeCommandEncoder> e1 = [cb computeCommandEncoder];
                            ok = e1 && z_encode_col_chunked_enc(st, e1, b_gpu_src, st->buf_col_partials_b, ccb);
                            if (e1) [e1 endEncoding];

                            if (ok) {
                                id<MTLComputeCommandEncoder> e2 = [cb computeCommandEncoder];
                                ok = e2 && z_encode_col_reduce_enc(st, e2, st->buf_col_partials_b,
                                                                   pb->buf_nu_2m, st->buf_scan_b,
                                                                   st->buf_status, crb);
                                if (e2) [e2 endEncoding];
                            }
                            if (ok) {
                                id<MTLComputeCommandEncoder> e3 = [cb computeCommandEncoder];
                                ok = e3 && z_encode_operand_enc(st, e3, b_gpu_src, pb->buf_nu_2m,
                                                                pb->buf_B_mod_2m, mbuf, eb);
                                if (e3) [e3 endEncoding];
                            }
                        } else if (ok) {
                            ozaki_mtl_z2m_fused_se_params_t fb = {};
                            z_fill_fused_se_params(N, K, n_pad, k_pad, s, layout.conj_b,
                                                   src_vec, src_elem,
                                                   -1 /* record max_delta */,
                                                   tg_threads, log2_budget, fb);
                            id<MTLComputeCommandEncoder> e1 = [cb computeCommandEncoder];
                            ok = e1 && z_encode_fused_se_enc(st, e1, b_gpu_src, pb->buf_nu_2m,
                                                             st->buf_scan_b, pb->buf_B_mod_2m, mbuf,
                                                             st->buf_status, fb, tg_threads);
                            if (e1) [e1 endEncoding];
                        }

                        if (!ok) {
                            rc2m = -3;
                        } else {
                            /* Commit GPU 2M encode asynchronously FIRST, then overlap host snapshot copy! */
                            [cb commit];
                            bool copy_ok = true;
                            if (overlap_host_copy) {
                                copy_ok = z_alloc_and_copy_tight_b_raw(pb, B, ldb, tight_bytes);
                            }
                            [cb waitUntilCompleted];
                            if (!copy_ok) {
                                rc2m = -2;
                            } else if (cb.status != MTLCommandBufferStatusCompleted) {
                                rc2m = -3;
                            } else if ((status_ptr[0] & OZ_ZFLAG_NONFINITE) != 0u) {
                                rc2m = -1; /* Non-finite B rejected */
                            } else {
                                pb->b_max_delta_bits = (status_ptr[1] == 0u) ? -1 : (int)(status_ptr[1] - 1u);
                                if ((status_ptr[0] & OZ_ZFLAG_AMBIGUOUS) != 0u) {
                                    (void)z_finish_fast_shifts_host_terms(
                                        (uint32_t)N, (uint32_t)K, pb->b_tight_vec, pb->b_tight_elem, b_terms,
                                        static_cast<const ozaki_mtl_z2m_scale_stats_t *>(st->buf_scan_b.contents),
                                        pb->b_z_tight_raw,
                                        log2_budget, static_cast<int32_t *>(pb->buf_nu_2m.contents));
                                    id<MTLCommandBuffer> cb2 = [rt.queue commandBuffer];
                                    id<MTLComputeCommandEncoder> enc2 = cb2 ? [cb2 computeCommandEncoder] : nil;
                                    if (!enc2 || !z_encode_operand_enc(st, enc2, b_gpu_src, pb->buf_nu_2m,
                                                                       pb->buf_B_mod_2m, mbuf, eb)) {
                                        if (enc2) [enc2 endEncoding];
                                        rc2m = -3;
                                    } else {
                                        [enc2 endEncoding];
                                        [cb2 commit];
                                        [cb2 waitUntilCompleted];
                                        if (cb2.status != MTLCommandBufferStatusCompleted) rc2m = -3;
                                    }
                                }
                            }
                        }
                    }
                }
                b_gpu_src = nil;
                nocopy_tight_B = nil;
                nocopy_caller_B = nil;
            }
        }
        if (rc2m != 0) {
            ozaki_metal_prepared_b_zgemm_destroy(pb);
            return rc2m;
        }
        pb->has_2m = true;
    } else {
        if (!z_alloc_and_copy_tight_b_raw(pb, B, ldb, tight_bytes)) {
            ozaki_metal_prepared_b_zgemm_destroy(pb);
            return -2;
        }
    }

    /* 2. Eagerly build 4M ONLY when explicitly requested (4M or AUTO with s>22); AUTO+2M builds lazily! */
    if (eager_4m) {
        int rc4m = z_build_prepared_b_4m(pb);
        if (rc4m != 0) {
            ozaki_metal_prepared_b_zgemm_destroy(pb);
            return (rc4m == kZgemmNonFinite) ? -1 : rc4m;
        }
    }

    *out_pb = pb;
    return 0;
}

int ozaki_metal_zgemm_prepared_b(
    ozaki_metal_ctx_t *ctx,
    int order, int trans_a,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_metal_prepared_b_zgemm_t *pb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_zgemm_info_t *out_info) {
    const uint64_t start_ns = ozaki_mtl_now_ns();
    z_init_info(out_info);
    if (!ctx || !pb || pb->ctx != ctx || pb->order != order || pb->K != K || pb->N != N) {
        return -1;
    }
    const OzakiCpuScope cpu(ozaki_metal_resource_profile(ctx));

    const int ldb_tight = (pb->b_phys_inner > 0) ? pb->b_phys_inner : 1;
    const bool ab_needed = !(alpha.re == 0.0 && alpha.im == 0.0) && (K > 0);
    ZBlasLayout layout = {};
    ResolvedZgemmOptions ro = {};
    if (!layout.init(order, trans_a, pb->trans_b, M, N, K, lda, ldb_tight, ldc, ab_needed) ||
        !z_resolve_options(options, ro)) {
        return -1;
    }
    if (ro.scale_mode != OZAKI_SCALE_FAST) {
        return -1;
    }

    // Includes eager 4M. The lazy builder updates has_4m under its own lock.
    const bool can_have_4m = pb->allow_lazy_4m;
    /* Verify requested algorithm and s match the prepared B handle */
    if (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) {
        if (!pb->has_2m || ro.s_2m != pb->s_2m) return -1;
    } else if (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_4M) {
        if (!can_have_4m || ro.s_4m != pb->s_4m) return -1;
    } else {
        /* OZAKI_ZGEMM_ALGO_AUTO */
        if (ro.s_2m > 0) {
            if (pb->has_2m && ro.s_2m != pb->s_2m) return -1;
            if (!pb->has_2m && (!can_have_4m || ro.s_4m != pb->s_4m)) return -1;
        } else {
            if (!can_have_4m || ro.s_4m != pb->s_4m) return -1;
        }
    }

    if (!ro.available(ro.requested_backend)) {
        return -1;
    }

    if (M == 0 || N == 0) {
        if (out_info) {
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start_ns) * 1e-6;
            out_info->actual_backend = OZAKI_BACKEND_CPU_NEON;
            out_info->precision_semantics = OZAKI_PRECISION_NONE;
            out_info->actual_s = 0;
            out_info->actual_zgemm_algo = 0;
        }
        return 0;
    }

    size_t c_span_bytes = 0;
    if (!C || !ZBlasLayout::span(layout.c_phys_outer, layout.c_phys_inner, ldc, &c_span_bytes)) {
        return -1;
    }

    if ((alpha.re == 0.0 && alpha.im == 0.0) || K == 0) {
        return ozaki::scale_output(ro, layout, M, N, alpha, beta, C, ldc, start_ns, out_info);
    }

    size_t a_span_bytes = 0;
    if (!A || !ZBlasLayout::span(layout.a_phys_outer, layout.a_phys_inner, lda, &a_span_bytes)) {
        return -1;
    }
    if (ZBlasLayout::overlaps(C, layout.c_phys_outer, layout.c_phys_inner, ldc, c_span_bytes,
                                   A, layout.a_phys_outer, layout.a_phys_inner, lda, a_span_bytes)) {
        return -1;
    }

    const int supports_apple10 = ozaki_metal_supports_apple10(ctx);
    bool fell_back_nonfinite = false;
    const int target_backend = ro.target(supports_apple10, M, N, K, alpha, beta, fell_back_nonfinite);
    const bool is_auto = (ro.requested_backend == OZAKI_BACKEND_AUTO);

    if (target_backend == OZAKI_BACKEND_METAL) {
        int rc = 0;
        const bool can_use_2m =
            (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) ||
            (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO && ro.s_2m > 0 && pb->has_2m);
        const bool b_imbalanced_now =
            can_use_2m &&
            (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) &&
            (ro.imbalance_delta_bits > 0) &&
            (pb->b_max_delta_bits > ro.imbalance_delta_bits);

        auto run_4m_with_pb = [&](bool fell_imb) -> int {
            const ozaki_metal_prepared_b_zgemm_t *pb_4m = nullptr;
            if (can_have_4m && pb->s_4m == ro.s_4m) {
                int brc = z_build_prepared_b_4m(pb);
                if (brc != 0) return brc;
                pb_4m = pb;
            }
            const ozaki_complex64_t *b_host = pb_4m ? nullptr : pb->b_z_tight_raw;
            const size_t b_span = pb_4m ? 0u : pb->b_z_tight_alloc_bytes;
            return run_zgemm_4m_gpu(
                ctx, layout, M, N, K, alpha, A, lda, a_span_bytes,
                b_host, ldb_tight, b_span, nil, pb_4m, beta, C, ldc, c_span_bytes,
                ro, fell_imb, start_ns, out_info);
        };

        if (b_imbalanced_now) {
            rc = run_4m_with_pb(true /* fell_back_imbalance */);
            if (rc == 0) return 0;
        } else if (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_4M || !can_use_2m) {
            rc = run_4m_with_pb(false /* fell_back_imbalance */);
            if (rc == 0) return 0;
        } else {
            ozaki_metal_zgemm_runtime_t rt = {};
            ZgemmMetalState *st = z_ensure_state(ctx, rt);
            if (!st) return -3;

            rc = run_zgemm_2m_gpu(
                ctx, rt, st, layout, M, N, K,
                alpha, A, lda, a_span_bytes,
                nullptr, ldb_tight, 0,
                pb, beta, C, ldc, c_span_bytes,
                ro, start_ns, out_info);
            if (rc == 0) return 0;
            if (rc == kZgemmImbalanced && ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) {
                z_init_info(out_info);
                rc = run_4m_with_pb(true /* fell_back_imbalance */);
                if (rc == 0) return 0;
            }
        }

        z_init_info(out_info);
        if (rc != kZgemmNonFinite) {
            /* Never leak positive internal sentinels (e.g. kZgemmImbalanced) from public API. */
            return (rc < 0) ? rc : -1;
        }
        if (!is_auto) {
            return -1;
        }
        fell_back_nonfinite = true;
    }

    return ro.run_cpu(order, trans_a, pb->trans_b, M, N, K, alpha, A, lda, pb->b_z_tight_raw, ldb_tight,
                      beta, C, ldc, fell_back_nonfinite, start_ns, out_info);
}
