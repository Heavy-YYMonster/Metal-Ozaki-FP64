#include "ozaki_metal_gemm_encode.h"

using namespace ozaki::gemm;

int ozaki_metal_prepare_b_dgemm(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order,
    ozaki_transpose_t trans_b,
    int K, int N,
    const double *B, int ldb,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_prepared_b_t **out_pb) {
    if (!out_pb) return -1;
    *out_pb = nullptr;
    if (!ctx || K < 0 || N < 0) return -1;
    const OzakiCpuScope cpu(ozaki_metal_resource_profile(ctx));

    BlasLayout layout = {};
    ResolvedGemmOptions ro = {};
    const int dummy_lda = (order == OZAKI_ROW_MAJOR) ? std::max(1, K) : 1;
    const int dummy_ldc = (order == OZAKI_ROW_MAJOR) ? std::max(1, N) : 1;
    if (!layout.init(order, OZAKI_NO_TRANS, trans_b, 1, N, K, dummy_lda, ldb, dummy_ldc) ||
        !resolve_gemm_options(options, ro)) {
        return -1;
    }
    if (ro.scale_mode != OZAKI_SCALE_FAST) {
        return -1;
    }

    ozaki_moduli_table_t table = {};
    if (ozaki_init_moduli_table(ro.s, &table) != 0 || !valid_moduli_table(&table)) {
        return -1;
    }

    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->async_in_flight) return -1;

    ozaki_metal_prepared_b_t *pb = new (std::nothrow) ozaki_metal_prepared_b_t();
    if (!pb) return -2;

    const ActiveTile &tile = ctx->tile;
    pb->ctx = ctx;
    pb->order = order;
    pb->trans_b = trans_b;
    pb->K = K;
    pb->N = N;
    pb->s = table.s;
    pb->tile_m = tile.sm;
    pb->tile_n = tile.sn;
    pb->tile_nsg = tile.nsg;
    pb->b_phys_outer = layout.b_phys_outer;
    pb->b_phys_inner = layout.b_phys_inner;
    pb->b_k_contig = layout.b_k_contig;
    pb->table = table;

    if (K == 0 || N == 0) {
        *out_pb = pb;
        return 0;
    }

    size_t b_span_bytes = 0;
    if (!B || !BlasLayout::span(layout.b_phys_outer, layout.b_phys_inner, ldb, &b_span_bytes)) {
        delete pb;
        return -1;
    }

    const int s = table.s;
    const int n_pad = ozaki_mtl_round_up_i(N, tile.sn);
    const int k_pad = ozaki_mtl_round_up_i(K, 32);
    if (n_pad <= 0 || k_pad <= 0 || (int64_t)n_pad * (int64_t)k_pad > INT32_MAX) {
        delete pb;
        return -1;
    }
    pb->n_pad = n_pad;
    pb->k_pad = k_pad;

    size_t b_mod_bytes = 0;
    size_t nu_bytes = 0;
    size_t tight_elems = 0;
    if (!ozaki_mtl_checked_size(ctx->dev.maxBufferLength, 1, {s, n_pad, k_pad}, b_mod_bytes) ||
        !ozaki_mtl_checked_size(ctx->dev.maxBufferLength, sizeof(int32_t), {N}, nu_bytes) ||
        !ozaki_mtl_checked_size(SIZE_MAX / sizeof(double), 1, {layout.b_phys_outer, layout.b_phys_inner}, tight_elems)) {
        delete pb;
        return -2;
    }

    try {
        pb->b_f64_tight.resize(tight_elems);
    } catch (...) {
        delete pb;
        return -2;
    }
    ozaki::pack_strided_to_tight(B, layout.b_phys_outer, layout.b_phys_inner, ldb, pb->b_f64_tight.data());
    const uint32_t b_tight_vec = layout.b_k_contig ? (uint32_t)K : 1u;
    const uint32_t b_tight_elem = layout.b_k_contig ? 1u : (uint32_t)N;

    @autoreleasepool {
        pb->buf_nu = [ctx->dev newBufferWithLength:std::max(nu_bytes, size_t{256})
                                           options:MTLResourceStorageModeShared];
        pb->buf_B_mod = [ctx->dev newBufferWithLength:std::max(b_mod_bytes, size_t{256})
                                              options:MTLResourceStorageModeShared];
        if (!pb->buf_nu || !pb->buf_B_mod) {
            pb->buf_nu = nil;
            pb->buf_B_mod = nil;
            delete pb;
            return -2;
        }

        auto *nu_ptr = static_cast<int32_t *>(pb->buf_nu.contents);
        const bool gpu_encode = (ro.prof_opt.encode_backend == OZAKI_METAL_GPU);
        const bool want_gpu_scale = (ro.prof_opt.scale_backend == OZAKI_METAL_GPU) &&
                                    (ctx->scaling != nullptr);

        id<MTLBuffer> nocopy_B = nil;
        id<MTLBuffer> buf_B = nil;
        uint32_t b_gpu_vec = layout.b_vec_stride;
        uint32_t b_gpu_elem = layout.b_elem_stride;
        uint64_t unused_ws = 0;

        if (gpu_encode || want_gpu_scale) {
            nocopy_B = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, B, b_span_bytes);
            if (nocopy_B) {
                buf_B = nocopy_B;
            } else if (ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_B_f64, sizeof(double), {N, K}, unused_ws)) {
                buf_B = ctx->buf_B_f64;
                memcpy(buf_B.contents, pb->b_f64_tight.data(), tight_elems * sizeof(double));
                b_gpu_vec = b_tight_vec;
                b_gpu_elem = b_tight_elem;
            } else if (gpu_encode) {
                pb->buf_nu = nil;
                pb->buf_B_mod = nil;
                delete pb;
                return -2;
            }
        }

        bool scaled_gpu = false;
        if (want_gpu_scale && buf_B != nil && ensure_dummy_scale_bufs(ctx)) {
            const ozaki_metal_strided_view dummy_a_view = {ctx->buf_dummy_zero_f64, 0, 0u, 0u};
            const ozaki_metal_strided_view b_view = {buf_B, 0, b_gpu_vec, b_gpu_elem};
            int32_t dummy_mu = 0;
            ozaki_metal_scaling_stats stats = {};
            const int rc = ozaki_metal_gpu_shifts_strided(
                ctx->scaling, ctx->queue, tile.pso_raw_block,
                tile.sm, tile.sn, tile.nsg, ctx->max_safe_k_block,
                1, N, K, dummy_a_view, b_view, nullptr,
                &table, OZAKI_SCALE_FAST, &dummy_mu, nu_ptr, &stats);
            if (rc == OZAKI_METAL_SCALING_NONFINITE) {
                buf_B = nil;
                nocopy_B = nil;
                pb->buf_nu = nil;
                pb->buf_B_mod = nil;
                delete pb;
                return -1;
            }
            if (rc == OZAKI_METAL_SCALING_ERROR) {
                buf_B = nil;
                nocopy_B = nil;
                pb->buf_nu = nil;
                pb->buf_B_mod = nil;
                delete pb;
                return rc;
            }
            if (rc == OZAKI_METAL_SCALING_OK) {
                scaled_gpu = true;
            }
        }

        if (!scaled_gpu) {
            if (!all_finite(pb->b_f64_tight.data(), pb->b_f64_tight.size())) {
                buf_B = nil;
                nocopy_B = nil;
                pb->buf_nu = nil;
                pb->buf_B_mod = nil;
                delete pb;
                return -1;
            }
            const double zero_val = 0.0;
            int32_t dummy_mu = 0;
            const int rc = ozaki_compute_shifts_strided_finite(
                1, N, K,
                &zero_val, 0, 0,
                pb->b_f64_tight.data(), b_tight_elem, b_tight_vec,
                &table, OZAKI_SCALE_FAST, &dummy_mu, nu_ptr);
            if (rc != 0) {
                buf_B = nil;
                nocopy_B = nil;
                pb->buf_nu = nil;
                pb->buf_B_mod = nil;
                delete pb;
                return rc;
            }
        }

        if (gpu_encode) {
            if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_moduli, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}, unused_ws)) {
                buf_B = nil;
                nocopy_B = nil;
                pb->buf_nu = nil;
                pb->buf_B_mod = nil;
                delete pb;
                return -2;
            }
            set_moduli(ctx->buf_moduli, s, table.m);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (!cb || !encode_operand_gpu(
                    ctx, cb, false, N, K, n_pad, k_pad, s,
                    buf_B, 0, b_gpu_vec, b_gpu_elem,
                    pb->buf_nu, 0, pb->buf_B_mod)) {
                buf_B = nil;
                nocopy_B = nil;
                pb->buf_nu = nil;
                pb->buf_B_mod = nil;
                delete pb;
                return -3;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                buf_B = nil;
                nocopy_B = nil;
                pb->buf_nu = nil;
                pb->buf_B_mod = nil;
                delete pb;
                return -3;
            }
        } else {
            encode_cpu_padded(N, K, n_pad, k_pad, b_tight_vec, b_tight_elem,
                              pb->b_f64_tight.data(), nu_ptr, &table,
                              static_cast<int8_t *>(pb->buf_B_mod.contents));
        }

        buf_B = nil;
        nocopy_B = nil;
    }

    *out_pb = pb;
    return 0;
}

void ozaki_metal_prepared_b_destroy(ozaki_metal_prepared_b_t *pb) {
    if (!pb) return;
    @autoreleasepool {
        pb->buf_B_mod = nil;
        pb->buf_nu = nil;
        delete pb;
    }
}

int ozaki_metal_dgemm_prepared_b(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order,
    ozaki_transpose_t trans_a,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const ozaki_metal_prepared_b_t *pb,
    double beta, double *C, int ldc,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info) {
    const uint64_t start = ozaki_mtl_now_ns();
    init_gemm_info(out_info);
    if (!ctx || !pb || pb->ctx != ctx || pb->order != order || pb->K != K || pb->N != N) {
        return -1;
    }
    const OzakiCpuScope cpu(ozaki_metal_resource_profile(ctx));

    const int ldb_tight = (pb->b_phys_inner > 0) ? pb->b_phys_inner : 1;
    BlasLayout layout = {};
    ResolvedGemmOptions ro = {};
    if (!layout.init(order, trans_a, pb->trans_b, M, N, K, lda, ldb_tight, ldc) ||
        !resolve_gemm_options(options, ro)) {
        return -1;
    }
    apply_resource_gemm_schedule(ctx, M, N, K, ro);
    if (ro.scale_mode != OZAKI_SCALE_FAST || ro.s != pb->s) {
        return -1;
    }

    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->async_in_flight) return -1;
    const StandardWorkspaceIdleGuard idle_workspace(ctx);
    ctx->last_gemm_pso_name.clear();

    if (!ro.available(ro.requested_backend)) return -1;
    if (M == 0 || N == 0) {
        if (out_info) {
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
            out_info->actual_backend = OZAKI_BACKEND_CPU_NEON;
            out_info->precision_semantics = OZAKI_PRECISION_NONE;
            out_info->actual_s = 0;
        }
        return 0;
    }

    size_t c_span_bytes = 0;
    if (!C || !BlasLayout::span(layout.c_phys_outer, layout.c_phys_inner, ldc, &c_span_bytes)) {
        return -1;
    }

    if (alpha == 0.0 || K == 0) {
        return run_dgemm_blas_single_locked(
            ctx, order, trans_a, pb->trans_b, M, N, K,
            alpha, nullptr, lda, nullptr, ldb_tight, beta, C, ldc,
            layout, ro, nullptr, true, out_info);
    }

    size_t a_span_bytes = 0;
    if (!A || !BlasLayout::span(layout.a_phys_outer, layout.a_phys_inner, lda, &a_span_bytes)) {
        return -1;
    }
    if (BlasLayout::overlaps(C, layout.c_phys_outer, layout.c_phys_inner, ldc, c_span_bytes,
                                 A, layout.a_phys_outer, layout.a_phys_inner, lda, a_span_bytes)) {
        return -1;
    }

    bool fell_back_nonfinite = false;
    const int target_backend = ro.target(ctx->supports_apple10, M, N, K, alpha, beta, fell_back_nonfinite);
    const bool is_auto = (ro.requested_backend == OZAKI_BACKEND_AUTO);

    if (target_backend == OZAKI_BACKEND_METAL) {
        const int rc = run_metal_blas_gpu_locked(
            ctx, layout, M, N, K, alpha, A, lda, a_span_bytes,
            nullptr, ldb_tight, 0, beta, C, ldc, c_span_bytes, ro, nullptr, start, out_info,
            nullptr, false, false, nullptr, UINT64_MAX, pb);
        if (rc == 0) return 0;
        ctx->last_gemm_pso_name.clear();
        if (rc != kMetalBlasNonFinite) return rc;
        if (!is_auto) {
            return -1;
        }
        fell_back_nonfinite = true;
        init_gemm_info(out_info);
    }

    return ro.run_cpu(order, trans_a, pb->trans_b, M, N, K, alpha, A, lda, pb->b_f64_tight.data(), ldb_tight,
                      beta, C, ldc, fell_back_nonfinite, start, out_info);
}

/* ============================================================================
 * Pre-Encoded INT8 Plane Reuse Helpers (for 4M ZGEMM and Multi-GEMM Reuse)
 * ============================================================================ */

int ozaki_metal_prepared_b_get_encoded(
    const ozaki_metal_prepared_b_t *pb,
    id<MTLBuffer> __strong *out_b_mod,
    id<MTLBuffer> __strong *out_nu,
    int *out_n_pad, int *out_k_pad, int *out_s) {
    if (!pb || !out_b_mod || !out_nu) return -1;
    *out_b_mod = pb->buf_B_mod;
    *out_nu = pb->buf_nu;
    if (out_n_pad) *out_n_pad = pb->n_pad;
    if (out_k_pad) *out_k_pad = pb->k_pad;
    if (out_s) *out_s = pb->s;
    return 0;
}

int ozaki_metal_encode_operand_buf(
    ozaki_metal_ctx_t *ctx,
    int rows, int K,
    ozaki_metal_buf_view src_rowmajor,
    int s, int scale_mode, int is_b,
    id<MTLBuffer> __strong *io_mod_buf,
    id<MTLBuffer> __strong *io_shift_buf,
    int *out_rows_pad, int *out_k_pad,
    uint32_t *out_host_vecs) {
    if (out_rows_pad) *out_rows_pad = 0;
    if (out_k_pad) *out_k_pad = 0;
    if (out_host_vecs) *out_host_vecs = 0u;
    if (!ctx || rows < 0 || K < 0 || !io_mod_buf || !io_shift_buf ||
        scale_mode != OZAKI_SCALE_FAST) {
        return -1;
    }

    ozaki_moduli_table_t table = {};
    const int req_s = (s == 0) ? 16 : s;
    if (ozaki_init_moduli_table(req_s, &table) != 0 || !valid_moduli_table(&table)) {
        return -1;
    }

    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->async_in_flight) return -1;

    const ActiveTile &tile = ctx->tile;
    if (rows == 0 || K == 0) {
        return 0;
    }

    size_t src_span = 0;
    void *src_raw = nullptr;
    if (!validate_buf_view(ctx, src_rowmajor, rows, K, src_span, src_raw)) {
        return -1;
    }
    const double *src_host = static_cast<const double *>(src_raw);

    const int eff_s = table.s;
    const int rows_pad = ozaki_mtl_round_up_i(rows, is_b ? tile.sn : tile.sm);
    const int k_pad = ozaki_mtl_round_up_i(K, 32);
    if (rows_pad <= 0 || k_pad <= 0 || (int64_t)rows_pad * (int64_t)k_pad > INT32_MAX) {
        return -1;
    }

    size_t mod_bytes = 0;
    size_t shift_bytes = 0;
    if (!ozaki_mtl_checked_size(ctx->dev.maxBufferLength, 1, {eff_s, rows_pad, k_pad}, mod_bytes) ||
        !ozaki_mtl_checked_size(ctx->dev.maxBufferLength, sizeof(int32_t), {rows}, shift_bytes)) {
        return -2;
    }

    @autoreleasepool {
        auto ensure_caller_shared = [&](id<MTLBuffer> __strong &buf, size_t need) -> bool {
            const size_t alloc_len = std::max(need, size_t{256});
            if (buf && buf.device == ctx->dev &&
                buf.storageMode == MTLStorageModeShared && buf.length >= need) {
                return true;
            }
            buf = [ctx->dev newBufferWithLength:alloc_len options:MTLResourceStorageModeShared];
            return buf != nil;
        };

        uint64_t unused_ws = 0;
        if (!ensure_caller_shared(*io_mod_buf, mod_bytes) ||
            !ensure_caller_shared(*io_shift_buf, shift_bytes) ||
            !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_moduli, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}, unused_ws)) {
            return -2;
        }
        set_moduli(ctx->buf_moduli, eff_s, table.m);

        id<MTLBuffer> mod_buf = *io_mod_buf;
        id<MTLBuffer> shift_buf = *io_shift_buf;
        auto *shifts_host = static_cast<int32_t *>(shift_buf.contents);
        const uint32_t vec_stride = (uint32_t)src_rowmajor.ld;
        bool encoded_done = false;
        bool scaled_ok = false;

        /* Fast path: fused single-pass GPU scale + direct RowMajor encode */
        const bool try_fused =
            ctx->scaling != nullptr &&
            ctx->pso_fused_scale_encode_direct &&
            ctx->pso_fused_scale_encode_direct.maxTotalThreadsPerThreadgroup >= 256 &&
            (vec_stride & 1u) == 0u &&
            (src_rowmajor.byte_offset & 15u) == 0u &&
            K <= 65536 && (k_pad & 3) == 0;

        if (try_fused) {
            ozaki_metal_fast_scale_plan scale_plan = {};
            ozaki_mtl_fused_se_params_t fused_a = {};
            id<MTLBuffer> scan_buf = nil;
            const int prep_rc = ozaki_metal_prepare_fused_plan(
                ctx->scaling, rows, 1, K, rows_pad, 1, k_pad, eff_s,
                vec_stride, 1u, 1u, 0, true /* b_on_cpu */, false /* b_fused_direct */,
                &table, &scale_plan, &fused_a, nullptr, &scan_buf, nullptr, 256u);
            if (prep_rc == OZAKI_METAL_SCALING_OK) {
                fused_a.pad0 = standard_moduli_tag(eff_s, table.m);
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (!cb || !encode_fused_scale_direct_cb(
                        ctx, cb, src_rowmajor.buf, src_rowmajor.byte_offset,
                        shift_buf, scan_buf, mod_buf, scale_plan.status_flag,
                        fused_a, (uint32_t)rows_pad)) {
                    return -3;
                }
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) return -3;

                ozaki_metal_scaling_stats stats = {};
                const int res_rc = ozaki_metal_resolve_fast_shifts_partial(
                    ctx->scaling, scale_plan, src_host, nullptr, true,
                    shifts_host, nullptr, &stats);
                if (out_host_vecs) *out_host_vecs = stats.fast_host_vectors;
                if (res_rc == OZAKI_METAL_SCALING_NONFINITE) return 1;
                if (res_rc == OZAKI_METAL_SCALING_ERROR) return res_rc;
                scaled_ok = true;
                if (res_rc == OZAKI_METAL_SCALING_OK) {
                    encoded_done = true;
                }
            }
        }

        if (!scaled_ok) {
            if (ctx->scaling && ensure_dummy_scale_bufs(ctx)) {
                const ozaki_metal_strided_view a_view = {
                    src_rowmajor.buf, src_rowmajor.byte_offset, vec_stride, 1u
                };
                const ozaki_metal_strided_view dummy_b_view = {
                    ctx->buf_dummy_zero_f64, 0, 0u, 0u
                };
                int32_t dummy_nu = 0;
                ozaki_metal_scaling_stats stats = {};
                const int rc = ozaki_metal_gpu_shifts_strided(
                    ctx->scaling, ctx->queue, tile.pso_raw_block,
                    tile.sm, tile.sn, tile.nsg, ctx->max_safe_k_block,
                    rows, 1, K, a_view, dummy_b_view, nullptr,
                    &table, OZAKI_SCALE_FAST, shifts_host, &dummy_nu, &stats);
                if (out_host_vecs) *out_host_vecs = stats.fast_host_vectors;
                if (rc == OZAKI_METAL_SCALING_NONFINITE) return 1;
                if (rc == OZAKI_METAL_SCALING_ERROR) return rc;
                if (rc == OZAKI_METAL_SCALING_OK) scaled_ok = true;
            }
            if (!scaled_ok) {
                if (!ozaki::all_finite_strided(rows, K, src_host, vec_stride, 1u)) {
                    return 1;
                }
                const double zero_val = 0.0;
                int32_t dummy_nu = 0;
                const int rc = ozaki_compute_shifts_strided_finite(
                    rows, 1, K, src_host, vec_stride, 1u, &zero_val, 0, 0,
                    &table, OZAKI_SCALE_FAST, shifts_host, &dummy_nu);
                if (rc != 0) return rc;
            }
        }

        if (!encoded_done) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (!cb || !encode_operand_gpu(
                    ctx, cb, !is_b, rows, K, rows_pad, k_pad, eff_s,
                    src_rowmajor.buf, src_rowmajor.byte_offset, vec_stride, 1u,
                    shift_buf, 0, mod_buf)) {
                return -3;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;
        }
    }

    if (out_rows_pad) *out_rows_pad = rows_pad;
    if (out_k_pad) *out_k_pad = k_pad;
    return 0;
}

int ozaki_metal_dgemm_preencoded_sync(
    ozaki_metal_ctx_t *ctx,
    int M, int N, int K,
    int m_pad, int n_pad, int k_pad, int s,
    double alpha,
    id<MTLBuffer> a_mod, id<MTLBuffer> mu_buf,
    id<MTLBuffer> b_mod, id<MTLBuffer> nu_buf,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info) {
    const uint64_t start = ozaki_mtl_now_ns();
    init_gemm_info(out_info);
    if (!ctx || M < 0 || N < 0 || K < 0) return -1;

    ResolvedGemmOptions ro = {};
    if (!resolve_gemm_options(options, ro)) return -1;

    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->async_in_flight) return -1;
    ctx->last_gemm_pso_name.clear();

    if (M == 0 || N == 0) {
        if (out_info) {
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
            out_info->actual_backend = OZAKI_BACKEND_METAL;
            out_info->precision_semantics = OZAKI_PRECISION_NONE;
            out_info->actual_s = 0;
        }
        return 0;
    }

    size_t c_span = 0;
    void *c_raw = nullptr;
    if (!validate_buf_view(ctx, C, M, N, c_span, c_raw)) return -1;
    double *C_host = static_cast<double *>(c_raw);

    if (!std::isfinite(alpha) || !std::isfinite(beta)) {
        return kMetalBlasNonFinite;
    }
    const int beta_kind = (beta == 0.0) ? 0 : ((beta == 1.0) ? 1 : ((beta == -1.0) ? 2 : 3));

    if (alpha == 0.0 || K == 0) {
        if (beta_kind != 0 && !ozaki::all_finite_strided(M, N, C_host, (uint32_t)C.ld, 1u)) {
            return kMetalBlasNonFinite;
        }
        if (beta_kind == 0) {
            for (int i = 0; i < M; ++i) {
                memset(C_host + (size_t)i * (size_t)C.ld, 0, (size_t)N * sizeof(double));
            }
        } else if (beta_kind != 1) {
            for (int i = 0; i < M; ++i) {
                double *row = C_host + (size_t)i * (size_t)C.ld;
                for (int j = 0; j < N; ++j) row[j] *= beta;
            }
        }
        if (out_info) {
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
            out_info->actual_backend = OZAKI_BACKEND_CPU_NEON;
            out_info->precision_semantics = OZAKI_PRECISION_NATIVE_FP64;
            out_info->actual_s = 0;
        }
        return 0;
    }

    ozaki_alpha_decomp_t alpha_dec = {};
    if (ozaki_decompose_alpha(alpha, &alpha_dec) != 0) return kMetalBlasNonFinite;

    ozaki_moduli_table_t table = {};
    const int req_s = (s == 0) ? ro.s : s;
    if (ozaki_init_moduli_table(req_s, &table) != 0 || !valid_moduli_table(&table)) return -1;
    const int eff_s = table.s;

    const ActiveTile &tile = ctx->tile;
    if (m_pad < M || n_pad < N || k_pad < K ||
        (m_pad % tile.sm) != 0 || (n_pad % tile.sn) != 0 || (k_pad % 32) != 0 ||
        (int64_t)m_pad * (int64_t)k_pad > INT32_MAX ||
        (int64_t)n_pad * (int64_t)k_pad > INT32_MAX) {
        return -1;
    }

    size_t a_need = 0, b_need = 0, mu_need = 0, nu_need = 0;
    if (!ozaki_mtl_checked_size(ctx->dev.maxBufferLength, 1, {eff_s, m_pad, k_pad}, a_need) ||
        !ozaki_mtl_checked_size(ctx->dev.maxBufferLength, 1, {eff_s, n_pad, k_pad}, b_need) ||
        !ozaki_mtl_checked_size(ctx->dev.maxBufferLength, sizeof(int32_t), {M}, mu_need) ||
        !ozaki_mtl_checked_size(ctx->dev.maxBufferLength, sizeof(int32_t), {N}, nu_need)) {
        return -1;
    }
    auto valid_shared = [&](id<MTLBuffer> buf, size_t need) -> bool {
        return buf && buf.device == ctx->dev &&
               buf.storageMode == MTLStorageModeShared && buf.length >= need;
    };
    if (!valid_shared(a_mod, a_need) || !valid_shared(b_mod, b_need) ||
        !valid_shared(mu_buf, mu_need) || !valid_shared(nu_buf, nu_need)) {
        return -1;
    }

    const int k_block = resolve_safe_k_block(ctx, ro.prof_opt.k_block_size);

    uint64_t workspace = 0;
    @autoreleasepool {
        auto &w = ctx->panels[0];
        if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_moduli, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}, workspace) ||
            !ozaki_mtl_alloc_shared(ctx->dev, w.c_rem, 1, {eff_s, M, N}, workspace)) {
            return -2;
        }
        set_moduli(ctx->buf_moduli, eff_s, table.m);

        ozaki_mtl_gemm_params_t gp = {M, N, m_pad, n_pad, k_pad, 0, 0, 0, 0, 0};
        gp.swizzle_log2 = resolve_effective_swizzle(
            ctx, ro.tile_swizzle_log2, ro.has_explicit_swizzle, M, N, tile.sm, tile.sn);

        ozaki_mtl_crt_params_t crt_params = {};
        ozaki_mtl_fill_crt_params(&table, M, N, &crt_params);

        const uint32_t c_row_stride = (uint32_t)C.ld;
        const bool use_fast_crt = (alpha_dec.kind == OZAKI_ALPHA_ONE &&
                                   beta_kind == 0 && c_row_stride == (uint32_t)N);
        ozaki_mtl_crt_epilogue_t ep = {};
        if (!use_fast_crt || beta_kind != 0) {
            ozaki_mtl_fill_crt_epilogue(alpha_dec, beta, c_row_stride, 1u, ep);
        }

        const bool use_gpu_c_guard = (beta_kind != 0) &&
                        ctx->pso_check_finite_lower != nil &&
            tile.pso_mod_u8_guarded != nil &&
            ctx->pso_crt_limb16_epilogue_guarded != nil &&
            ensure_dummy_scale_bufs(ctx);

        if (beta_kind != 0 && !use_gpu_c_guard) {
            if (!ozaki::all_finite_strided(M, N, C_host, c_row_stride, 1u)) {
                return kMetalBlasNonFinite;
            }
        }

        id<MTLBuffer> status = nil;
        if (use_gpu_c_guard) {
            status = ctx->buf_dummy_nu;
            *static_cast<uint32_t *>(status.contents) = 0u;
        }

        const PanelSlice p = {0, 0, 0, M, m_pad};
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (!cb) return -3;
        const bool enc_ok =
            (!use_gpu_c_guard ||
             encode_check_finite_matrix_gpu(ctx, cb, C.buf, C.byte_offset, M, N, 0u, ep, status)) &&
            encode_safe_k_blocks(ctx, tile, cb, eff_s, k_block, a_mod, b_mod,
                                 w.c_rem, ctx->buf_moduli, gp, status) &&
             (use_fast_crt
                 ? encode_crt_fast_gpu(ctx, cb, w, C.buf, C.byte_offset, p,
                                       crt_params, status, nu_buf, mu_buf)
                 : encode_crt_epilogue_gpu(ctx, cb, w, C.buf, C.byte_offset, p,
                                           crt_params, ep, status, nu_buf, mu_buf));
        if (!enc_ok) return -3;

        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -3;

        if (use_gpu_c_guard && *static_cast<const uint32_t *>(status.contents) != 0u) {
            ctx->last_gemm_pso_name.clear();
            return kMetalBlasNonFinite;
        }

        if (out_info) {
            const double gpu_start = cb.GPUStartTime;
            const double gpu_end = cb.GPUEndTime;
            const bool has_gpu = gpu_start > 0.0 && gpu_end > gpu_start;
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
            out_info->profile.gpu_timestamps_available = has_gpu ? 1 : 0;
            out_info->profile.gemm_gpu_ms = has_gpu ? (gpu_end - gpu_start) * 1000.0 : 0.0;
            out_info->profile.gemm_gpu_sum_ms = out_info->profile.gemm_gpu_ms;
            out_info->profile.effective_k_block = k_block;
            out_info->profile.k_block_count = 1 + (k_pad - 1) / k_block;
            out_info->profile.actual_scale_backend = OZAKI_METAL_GPU;
            out_info->profile.actual_encode_backend = OZAKI_METAL_GPU;
            out_info->profile.actual_crt_backend = OZAKI_METAL_GPU;
            out_info->profile.actual_crt_mode = OZAKI_CRT_LIMB16;
            out_info->profile.panel_rows = M;
            out_info->profile.panel_count = 1;
            out_info->profile.slot_count = 1;
            out_info->profile.tile_m = tile.sm;
            out_info->profile.tile_n = tile.sn;
            out_info->profile.tile_simdgroups = tile.nsg;
            out_info->profile.workspace_bytes = workspace;
            out_info->profile.workspace_reserved_bytes = reserved_workspace(ctx);
            out_info->actual_backend = OZAKI_BACKEND_METAL;
            out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
            out_info->actual_s = eff_s;
        }
    }
    return 0;
}
