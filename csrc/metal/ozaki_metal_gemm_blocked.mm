#include "ozaki_metal_gemm_encode.h"
#include "ozaki_metal_gemm_profile.h"

using namespace ozaki::gemm;

static uint64_t budget_real_gpu_fast_scale_bytes(
    int M, int N, int K,
    uint32_t a_vec, uint32_t a_elem,
    uint32_t b_vec, uint32_t b_elem) {
    auto col_chunks = [](int vecs, int len) -> uint64_t {
        if (len >= 1024 && vecs >= 64) return 8ULL;
        if (len >= 512  && vecs >= 64) return 4ULL;
        if (len >= 256  && vecs >= 64) return 2ULL;
        return 1ULL;
    };
    const uint64_t a_size = (uint64_t)M * 8ULL;
    const uint64_t b_size = (uint64_t)N * 8ULL;
    const uint64_t a_ch = (a_elem > a_vec) ? col_chunks(M, K) : 1ULL;
    const uint64_t b_ch = (b_elem > b_vec) ? col_chunks(N, K) : 1ULL;
    const uint64_t a_part = (a_ch > 1ULL) ? (a_ch * a_size) : 0ULL;
    const uint64_t b_part = (b_ch > 1ULL) ? (b_ch * b_size) : 0ULL;
    return a_size + b_size + a_part + b_part + sizeof(uint32_t);
}

static bool estimate_standard_3d_workspace_bytes(
    const ozaki_metal_ctx_t *ctx, int M, int N, int K, int s,
    int bm, int bn, int bk,
    const ResolvedGemmOptions &ro,
    bool has_nocopy_a, bool has_nocopy_b, bool has_nocopy_c,
    uint64_t &out_bytes, bool cpu_scale = true) {
    out_bytes = 0;
    if (!ctx || !ctx->dev || M <= 0 || N <= 0 || K <= 0 || s <= 0 || bm <= 0 || bn <= 0 || bk <= 0) {
        return false;
    }
    const ActiveTile &tile = ctx->tile;
    const int bm_pad = ozaki_mtl_round_up_i(bm, tile.sm);
    const int bn_pad = ozaki_mtl_round_up_i(bn, tile.sn);
    const int bk_pad = ozaki_mtl_round_up_i(bk, 32);
    if (bm_pad <= 0 || bn_pad <= 0 || bk_pad <= 0 ||
        (int64_t)bm_pad * (int64_t)bk_pad > INT32_MAX ||
        (int64_t)bn_pad * (int64_t)bk_pad > INT32_MAX) {
        return false;
    }

    const size_t max_buf = (size_t)ctx->dev.maxBufferLength;
    const bool gpu_encode = (ro.prof_opt.encode_backend == OZAKI_METAL_GPU);

    uint64_t ws = 0;
    if (!ozaki::budget_add_buf(ws, max_buf, sizeof(int32_t), {M}) ||
        !ozaki::budget_add_buf(ws, max_buf, sizeof(int32_t), {N}) ||
        !ozaki::budget_add_buf(ws, max_buf, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}) ||
        !ozaki::budget_add_buf(ws, max_buf, 1, {s, bm_pad, bk_pad}) ||
        !ozaki::budget_add_buf(ws, max_buf, 1, {s, bn_pad, bk_pad}) ||
        !ozaki::budget_add_buf(ws, max_buf, 1, {s, bm, bn})) {
        return false;
    }
    if (gpu_encode && !has_nocopy_a && !ozaki::budget_add_buf(ws, max_buf, sizeof(double), {bm, bk})) {
        return false;
    }
    if (gpu_encode && !has_nocopy_b && !ozaki::budget_add_buf(ws, max_buf, sizeof(double), {bn, bk})) {
        return false;
    }
    if (!has_nocopy_c && !ozaki::budget_add_buf(ws, max_buf, sizeof(double), {bm, bn})) {
        return false;
    }
    if (cpu_scale && ro.scale_mode == OZAKI_SCALE_ACCU) {
        const size_t accu_ws = ozaki_compute_shifts_workspace_bytes(M, N, K, OZAKI_SCALE_ACCU);
        if (accu_ws == SIZE_MAX || accu_ws > UINT64_MAX - ws) return false;
        ws += (uint64_t)accu_ws;
    }
    out_bytes = ws;
    return true;
}

bool ozaki::gemm::standard_workspace_fits(
    const ozaki_metal_ctx_t *ctx, const BlasLayout &layout, const GemmShape &g,
    double beta, const ResolvedGemmOptions &ro, bool prepared,
    bool has_nocopy_a, bool has_nocopy_b, bool has_nocopy_c,
    bool allow_gpu_scale, uint64_t limit) {
    const int M = g.m, N = g.n, K = g.k, s = g.batch;
    const size_t max_buf = (size_t)ctx->dev.maxBufferLength;
    const bool gpu_encode = (ro.prof_opt.encode_backend == OZAKI_METAL_GPU);
    const bool beta_nonzero = (beta != 0.0);

    uint64_t ws = 0;
    if (!ozaki::budget_add_buf(ws, max_buf, sizeof(int32_t), {M}) ||
        (!prepared && (!ozaki::budget_add_buf(ws, max_buf, sizeof(int32_t), {N}) ||
                       !ozaki::budget_add_buf(ws, max_buf, 1, {s, g.n_pad, g.k_pad}))) ||
        !ozaki::budget_add_buf(ws, max_buf, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI})) {
        return false;
    }
    bool has_full_c = has_nocopy_c;
    if (!has_nocopy_c && beta_nonzero) {
        if (!ozaki::budget_add_buf(ws, max_buf, sizeof(double), {M, N})) return false;
        has_full_c = true;
    }
    const bool need_panel_c_f64 = !has_full_c;
    for (int i = 0; i < g.slot_count; ++i) {
        if (!ozaki::budget_add_buf(ws, max_buf, 1, {s, g.panel_rows_pad, g.k_pad}) ||
            !ozaki::budget_add_buf(ws, max_buf, 1, {s, g.panel_rows, N}) ||
            (need_panel_c_f64 && !ozaki::budget_add_buf(ws, max_buf, sizeof(double), {g.panel_rows, N}))) {
            return false;
        }
    }

    bool has_b_buf = prepared || has_nocopy_b;
    uint32_t b_vec = layout.b_vec_stride;
    uint32_t b_elem = layout.b_elem_stride;
    if (!has_b_buf && (gpu_encode || allow_gpu_scale)) {
        if (!ozaki::budget_add_buf(ws, max_buf, sizeof(double), {N, K})) return false;
        has_b_buf = true;
        b_vec = layout.b_k_contig ? (uint32_t)K : 1u;
        b_elem = layout.b_k_contig ? 1u : (uint32_t)N;
    }

    bool has_full_a = has_nocopy_a;
    uint32_t a_vec = layout.a_vec_stride;
    uint32_t a_elem = layout.a_elem_stride;
    if (!has_nocopy_a && ((allow_gpu_scale && has_b_buf) || (gpu_encode && g.panel_count == 1))) {
        if (!ozaki::budget_add_buf(ws, max_buf, sizeof(double), {M, K})) return false;
        has_full_a = true;
        a_vec = layout.a_k_contig ? (uint32_t)K : 1u;
        a_elem = layout.a_k_contig ? 1u : (uint32_t)M;
    }
    if (gpu_encode && !has_full_a) {
        for (int i = 0; i < g.slot_count; ++i) {
            if (!ozaki::budget_add_buf(ws, max_buf, sizeof(double), {g.panel_rows, K})) return false;
        }
    }

    // ACCU checks its scratch and replay against the remaining bytes at dispatch.
    if (allow_gpu_scale && has_full_a && has_b_buf && ro.scale_mode == OZAKI_SCALE_FAST) {
        const uint64_t sc = budget_real_gpu_fast_scale_bytes(M, prepared ? 1 : N, K, a_vec, a_elem, b_vec, b_elem);
        if (sc > UINT64_MAX - ws) return false;
        ws += sc;
    } else if (ro.scale_mode == OZAKI_SCALE_ACCU && !allow_gpu_scale) {
        const size_t cpu = ozaki_compute_shifts_workspace_bytes(M, N, K, OZAKI_SCALE_ACCU);
        if (cpu == SIZE_MAX || cpu > UINT64_MAX - ws) return false;
        ws += cpu;
    }
    return ws <= limit;
}

bool ozaki::gemm::choose_budgeted_3d_block_config(
    const ozaki_metal_ctx_t *ctx, int M, int N, int K, int s,
    const ResolvedGemmOptions &ro,
    bool has_nocopy_a, bool has_nocopy_b, bool has_nocopy_c,
    uint64_t ws_budget_bytes,
    ozaki::BlockShape &out_cfg) {
    return ozaki::budgeted_blocks(M, N, K, out_cfg, [&](int bm, int bn, int bk) {
        uint64_t est = 0;
        return estimate_standard_3d_workspace_bytes(
                   ctx, M, N, K, s, bm, bn, bk, ro,
                   has_nocopy_a, has_nocopy_b, has_nocopy_c, est) &&
               est <= ws_budget_bytes;
    });
}

bool ozaki::gemm::choose_large_3d_block_config(
    const ozaki_metal_ctx_t *ctx, int M, int N, int K, int s,
    const ResolvedGemmOptions &ro,
    const PreboundMetalViews *prebound,
    const OzakiMetalL21Encoding *l21_encoding,
    ozaki::BlockShape &out_cfg) {
    if (!ctx || M <= 0 || N <= 0 || K <= 0 || s <= 0 || prebound || l21_encoding) {
        return false;
    }
    if (ro.prof_opt.schedule != OZAKI_METAL_FULL_MATRIX ||
        ro.prof_opt.panel_rows != 0 ||
        ro.prof_opt.k_block_size != 0 ||
        ro.prof_opt.collect_timeline == OZAKI_METAL_TIMELINE_STAGES ||
        ozaki_metal_panel_tiled_override() == 1) {
        return false;
    }

    return ozaki::choose_blocks(M, N, K, s, ozaki::block_size_override("OZAKI_METAL_LARGE_BLOCK_DIM"),
                                ozaki_metal_resource_profile(ctx), ctx->supports_apple10,
                                ctx->dev.recommendedMaxWorkingSetSize, ctx->dev.maxBufferLength,
                                ro.scale_mode, ro.prof_opt.scale_backend == OZAKI_METAL_GPU && ctx->scaling,
                                out_cfg);
}

id<MTLBuffer> ozaki::gemm::wrap_nocopy_for_budget(
    id<MTLDevice> dev, const void *ptr, size_t bytes) {
#ifdef OZAKI_ENABLE_TEST_HOOKS
    if (test_should_fail_nocopy_wrap()) return nil;
#endif
    return ozaki_mtl_wrap_nocopy_buffer(dev, ptr, bytes);
}

id<MTLBuffer> ozaki::gemm::ensure_stage_shared_buf(
    id<MTLDevice> dev, id<MTLBuffer> __strong &slot, size_t bytes) {
    const size_t req = std::max(bytes, size_t{256});
    if (!dev || req > dev.maxBufferLength) return nil;
    if (!slot || slot.length < req) {
#ifdef OZAKI_ENABLE_TEST_HOOKS
        if (test_should_fail_stage_alloc()) {
            return nil;
        }
#endif
    }
    return ozaki_mtl_ensure_shared_buf(dev, slot, bytes);
}

bool ozaki::gemm::alloc_stage_shared_buf(
    id<MTLDevice> dev, id<MTLBuffer> __strong &slot, size_t elem_bytes,
    std::initializer_list<int> dims, uint64_t &requested) {
    size_t size;
    if (!dev || !ozaki_mtl_checked_size(dev.maxBufferLength, elem_bytes, dims, size) ||
        !ensure_stage_shared_buf(dev, slot, size)) return false;
    requested += std::max(size, size_t{256});
    return true;
}

/* Exact 3D modular outer-blocked BLAS DGEMM (BM x BN x BK) for large matrices.
 * Preserves bit-for-bit CRT remainder identity (exact addition mod m_t across K tiles),
 * bounds workspace to O(s * (BM*BK + BN*BK + BM*BN)), and strictly upholds the
 * Pre-Write Non-Finite Contract before modifying a single byte of C. */
int ozaki::gemm::run_metal_blas_3d_blocked_locked(
    ozaki_metal_ctx_t *ctx,
    const BlasLayout &layout,
    int M, int N, int K,
    double alpha, const double *A_host, size_t a_span_bytes,
    const double *B_host, size_t b_span_bytes,
    double beta, double *C_host, size_t c_span_bytes,
    const ResolvedGemmOptions &ro,
    const ozaki::BlockShape &cfg,
    uint64_t start_ns,
    ozaki_metal_gemm_info_t *out_info,
    bool c_known_finite,
    bool *out_c_nonfinite,
    uint64_t ws_budget_bytes,
    const ozaki::BudgetedPrewrappedNoCopy *prewrapped) {
    if (out_c_nonfinite) *out_c_nonfinite = true;
    if (!std::isfinite(alpha) || !std::isfinite(beta)) {
        return kMetalBlasNonFinite;
    }
    ozaki_alpha_decomp_t alpha_dec = {};
    if (ozaki_decompose_alpha(alpha, &alpha_dec) != 0) {
        return kMetalBlasNonFinite;
    }

    ozaki_moduli_table_t table = {};
    if (ozaki_init_moduli_table(ro.s, &table) != 0 || !valid_moduli_table(&table)) {
        return -1;
    }

    const int s = table.s;
    const ActiveTile &tile = ctx->tile;
    const int kb = resolve_safe_k_block(ctx, ro.prof_opt.k_block_size);
    const int bm_pad_max = ozaki_mtl_round_up_i(cfg.bm, tile.sm);
    const int bn_pad_max = ozaki_mtl_round_up_i(cfg.bn, tile.sn);
    const int bk_pad_max = ozaki_mtl_round_up_i(cfg.bk, 32);
    if (bm_pad_max <= 0 || bn_pad_max <= 0 || bk_pad_max <= 0 ||
        (int64_t)bm_pad_max * (int64_t)bk_pad_max > INT32_MAX ||
        (int64_t)bn_pad_max * (int64_t)bk_pad_max > INT32_MAX) {
        return -1;
    }

    const bool gpu_encode = (ro.prof_opt.encode_backend == OZAKI_METAL_GPU);
    const bool want_gpu_scale = (ro.prof_opt.scale_backend == OZAKI_METAL_GPU) && (ctx->scaling != nullptr);
    const int beta_kind = (beta == 0.0) ? 0 : ((beta == 1.0) ? 1 : ((beta == -1.0) ? 2 : 3));

    const int tiles_m = 1 + (M - 1) / cfg.bm;
    const int tiles_n = 1 + (N - 1) / cfg.bn;
    const int tiles_k = 1 + (K - 1) / cfg.bk;
    if (int64_t(tiles_m) * tiles_n > INT_MAX) return -1;

    ProfileRecorder rec(out_info ? &out_info->profile : nullptr, start_ns,
                        ro.prof_opt.collect_timeline);
    const PanelSlice all = {-1, -1, 0, M, 0};

    bool finiteness_ab_verified = false;
    bool finiteness_c_verified = (beta_kind == 0) || c_known_finite;
    if (!want_gpu_scale) {
        if (!ozaki::all_finite_strided(M, K, A_host, layout.a_vec_stride, layout.a_elem_stride) ||
            !ozaki::all_finite_strided(N, K, B_host, layout.b_vec_stride, layout.b_elem_stride)) {
            return kMetalBlasNonFinite;
        }
        if (!finiteness_c_verified &&
            !ozaki::all_finite_strided(M, N, C_host, layout.c_row_stride, layout.c_col_stride)) {
            return kMetalBlasNonFinite;
        }
        finiteness_ab_verified = true;
        finiteness_c_verified = true;
    }
    rec.host(OZAKI_METAL_STAGE_VALIDATE, all, start_ns);

    uint64_t workspace = 0;
    int packed_a = 0;
    int packed_b = 0;
    int packed_c = 0;

    @autoreleasepool {
        /* Declare temporary NoCopy wrappers BEFORE DrainGuard so any early unwind
         * waits for all committed CBs before releasing caller-backed memory. */
        id<MTLBuffer> nocopy_A = nil;
        id<MTLBuffer> nocopy_B = nil;
        id<MTLBuffer> nocopy_C = nil;

        const uint64_t alloc_start = rec.clock();
        auto &w = ctx->panels[0];
        /* Try zero-copy wrapping of full A/B/C without ever allocating full-matrix staging copies. */
        if (prewrapped && prewrapped->active) {
            nocopy_A = prewrapped->buf_a;
            nocopy_B = prewrapped->buf_b;
            nocopy_C = prewrapped->buf_c;
        } else {
            if (gpu_encode || want_gpu_scale) {
                nocopy_A = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, A_host, a_span_bytes);
                nocopy_B = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, B_host, b_span_bytes);
            }
            nocopy_C = ozaki_mtl_wrap_nocopy_buffer(ctx->dev, C_host, c_span_bytes);
        }

        const bool has_full_a = (nocopy_A != nil);
        const bool has_full_b = (nocopy_B != nil);
        const bool has_full_c = (nocopy_C != nil);
        const uint64_t limit = std::min(ws_budget_bytes, workspace_limit(ctx));
        if (limit < UINT64_MAX) {
            uint64_t bytes = 0;
            if (!estimate_standard_3d_workspace_bytes(ctx, M, N, K, s, cfg.bm, cfg.bn, cfg.bk, ro,
                    has_full_a, has_full_b, has_full_c, bytes, false) || bytes > limit) return -2;
        }

        if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_mu, sizeof(int32_t), {M}, workspace) ||
            !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_nu, sizeof(int32_t), {N}, workspace) ||
            !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_moduli, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}, workspace) ||
            !ozaki_mtl_alloc_shared(ctx->dev, w.a_mod, 1, {s, bm_pad_max, bk_pad_max}, workspace) ||
            !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_B_mod, 1, {s, bn_pad_max, bk_pad_max}, workspace) ||
            !ozaki_mtl_alloc_shared(ctx->dev, w.c_rem, 1, {s, cfg.bm, cfg.bn}, workspace)) {
            return -2;
        }

        const bool need_tile_a_f64 = gpu_encode && !has_full_a;
        const bool need_tile_b_f64 = gpu_encode && !has_full_b;
        const bool need_tile_c_f64 = !has_full_c;

        if (need_tile_a_f64) {
            if (!alloc_stage_shared_buf(ctx->dev, w.a_f64, sizeof(double), {cfg.bm, cfg.bk}, workspace)) {
                return -2;
            }
            packed_a = 1;
        }
        if (need_tile_b_f64) {
            if (!alloc_stage_shared_buf(ctx->dev, ctx->buf_B_f64, sizeof(double), {cfg.bn, cfg.bk}, workspace)) {
                return -2;
            }
            packed_b = 1;
        }
        if (need_tile_c_f64) {
            if (!alloc_stage_shared_buf(ctx->dev, w.c_f64, sizeof(double), {cfg.bm, cfg.bn}, workspace)) {
                return -2;
            }
            packed_c = 1;
        }

        set_moduli(ctx->buf_moduli, s, table.m);
        rec.host(OZAKI_METAL_STAGE_ALLOCATE, all, alloc_start);

        if (out_info) {
            const int bm_tail = M - (tiles_m - 1) * cfg.bm;
            const int bn_tail = N - (tiles_n - 1) * cfg.bn;
            const int bk_tail = K - (tiles_k - 1) * cfg.bk;
            const int bm_pad_tail = ozaki_mtl_round_up_i(bm_tail, tile.sm);
            const int bn_pad_tail = ozaki_mtl_round_up_i(bn_tail, tile.sn);
            const int bk_pad_tail = ozaki_mtl_round_up_i(bk_tail, 32);
            auto sat_mul = [](uint64_t a, uint64_t b) -> uint64_t {
                return (b != 0 && a > UINT64_MAX / b) ? UINT64_MAX : (a * b);
            };
            const uint64_t total_m_tgs =
                (uint64_t)(tiles_m - 1) * (uint64_t)(bm_pad_max / tile.sm) +
                (uint64_t)(bm_pad_tail / tile.sm);
            const uint64_t total_n_pad =
                (uint64_t)(tiles_n - 1) * (uint64_t)bn_pad_max + (uint64_t)bn_pad_tail;
            const uint64_t total_k_pad =
                (uint64_t)(tiles_k - 1) * (uint64_t)bk_pad_max + (uint64_t)bk_pad_tail;

            out_info->profile.tile_m = tile.sm;
            out_info->profile.tile_n = tile.sn;
            out_info->profile.tile_simdgroups = tile.nsg;
            out_info->profile.effective_k_block = kb;
            out_info->profile.k_block_count =
                (tiles_k - 1) * (1 + (bk_pad_max - 1) / kb) +
                (1 + (bk_pad_tail - 1) / kb);
            out_info->profile.panel_rows = cfg.bm;
            out_info->profile.panel_count = tiles_m * tiles_n;
            out_info->profile.slot_count = 1;
            out_info->profile.b_read_bytes_estimate =
                sat_mul(sat_mul(sat_mul((uint64_t)s, total_m_tgs), total_n_pad), total_k_pad);
        }

        /* Global shifts mu[0..M), nu[0..N) & strict Pre-Write Non-Finite Check. */
        const uint64_t scale_start = rec.clock();
        auto *mu = static_cast<int32_t *>(ctx->buf_mu.contents);
        auto *nu = static_cast<int32_t *>(ctx->buf_nu.contents);
        bool scaled_gpu = false;
        ozaki_metal_scaling_stats scaling_stats = {};
        if (workspace > limit) return -2;
        bool can_gpu_scale = want_gpu_scale && has_full_a && has_full_b;
        const bool gpu_check_c = (beta_kind != 0) && !c_known_finite && has_full_c;
        if (can_gpu_scale && limit < UINT64_MAX) {
            if (ro.scale_mode == OZAKI_SCALE_FAST) {
                const uint64_t sc_est = budget_real_gpu_fast_scale_bytes(
                    M, N, K, layout.a_vec_stride, layout.a_elem_stride,
                    layout.b_vec_stride, layout.b_elem_stride);
                if (sc_est > limit - workspace) can_gpu_scale = false;
            } else if (ws_budget_bytes < UINT64_MAX) {
                can_gpu_scale = false;
            }
        }

        if (can_gpu_scale) {
            const ozaki_metal_strided_view a_view = {
                nocopy_A, 0, layout.a_vec_stride, layout.a_elem_stride
            };
            const ozaki_metal_strided_view b_view = {
                nocopy_B, 0, layout.b_vec_stride, layout.b_elem_stride
            };
            const ozaki_metal_strided_view c_view = {
                nocopy_C, 0, layout.c_row_stride, layout.c_col_stride
            };
            const int rc = ozaki_metal_gpu_shifts_strided(
                ctx->scaling, ctx->queue, tile.pso_raw_block,
                tile.sm, tile.sn, tile.nsg, ctx->max_safe_k_block,
                M, N, K, a_view, b_view, gpu_check_c ? &c_view : nullptr,
                &table, ro.scale_mode, mu, nu, &scaling_stats, false, limit - workspace);
            if (ws_budget_bytes < UINT64_MAX) {
                ozaki_metal_scaling_trim(ctx->scaling);
            }
            if (scaling_stats.active_bytes > UINT64_MAX - workspace) return -2;
            workspace += scaling_stats.active_bytes;
            if (rc == OZAKI_METAL_SCALING_NONFINITE) {
                return kMetalBlasNonFinite;
            }
            if (rc == OZAKI_METAL_SCALING_ERROR) {
                return rc;
            }
            if (rc == OZAKI_METAL_SCALING_OK) {
                scaled_gpu = true;
                finiteness_ab_verified = true;
                if (gpu_check_c) finiteness_c_verified = true;
            }
        }
        if (!scaled_gpu) {
            if (!finiteness_ab_verified) {
                if (!ozaki::all_finite_strided(M, K, A_host, layout.a_vec_stride, layout.a_elem_stride) ||
                    !ozaki::all_finite_strided(N, K, B_host, layout.b_vec_stride, layout.b_elem_stride)) {
                    return kMetalBlasNonFinite;
                }
                finiteness_ab_verified = true;
            }
            if (!finiteness_c_verified) {
                if (!ozaki::all_finite_strided(M, N, C_host, layout.c_row_stride, layout.c_col_stride)) {
                    return kMetalBlasNonFinite;
                }
                finiteness_c_verified = true;
            }
            const size_t scale_bytes = ozaki_compute_shifts_workspace_bytes(M, N, K, ro.scale_mode);
            if (scale_bytes == SIZE_MAX || workspace > limit || scale_bytes > limit - workspace) return -2;
            workspace += scale_bytes;
            const int rc = ozaki_compute_shifts_strided_finite(
                M, N, K,
                A_host, layout.a_vec_stride, layout.a_elem_stride,
                B_host, layout.b_elem_stride, layout.b_vec_stride,
                &table, ro.scale_mode, mu, nu);
            if (rc != 0) return rc;
        } else if (!finiteness_c_verified) {
            if (!ozaki::all_finite_strided(M, N, C_host, layout.c_row_stride, layout.c_col_stride)) {
                return kMetalBlasNonFinite;
            }
            finiteness_c_verified = true;
        }
        rec.host(OZAKI_METAL_STAGE_SCALE, all, scale_start);

        if (out_info) {
            out_info->profile.actual_scale_backend = scaled_gpu ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
            out_info->profile.actual_encode_backend = ro.prof_opt.encode_backend;
            out_info->profile.actual_crt_backend = OZAKI_METAL_GPU;
            out_info->profile.actual_crt_mode = OZAKI_CRT_LIMB16;
            out_info->profile.fast_host_vectors = scaling_stats.fast_host_vectors;
        }

        reset_crt_out_nf(ctx);
        bool all_tiles_nf_tracked = true;

        struct BlockedPending {
            SubmittedCommand cmd = {};
            PanelSlice slice = {};
        };
        struct BlockedDrainGuard {
            BlockedPending slots[2];
            int head = 0;
            int count = 0;

            bool empty() const noexcept { return count == 0; }
            bool full() const noexcept { return count >= 2; }

            void push(BlockedPending pending) noexcept {
                const int idx = (head + count) & 1;
                slots[idx] = pending;
                ++count;
            }

            BlockedPending pop() noexcept {
                BlockedPending front = slots[head];
                slots[head] = {};
                head = (head + 1) & 1;
                --count;
                return front;
            }

            ~BlockedDrainGuard() {
                while (count > 0) {
                    id<MTLCommandBuffer> cb = slots[head].cmd.cb;
                    slots[head] = {};
                    head = (head + 1) & 1;
                    --count;
                    if (cb) [cb waitUntilCompleted];
                }
            }
        } drain_guard;

        const bool track_fused = out_info &&
            ro.prof_opt.collect_timeline == OZAKI_METAL_TIMELINE_FUSED;
        auto drain_one = [&]() -> bool {
            if (drain_guard.empty()) return true;
            BlockedPending front = drain_guard.pop();
            [front.cmd.cb waitUntilCompleted];
            if (front.cmd.cb.status != MTLCommandBufferStatusCompleted) return false;
            if (track_fused) rec.gpu(front.cmd, front.slice, ozaki_mtl_now_ns());
            return true;
        };
        auto drain_all = [&]() -> bool {
            while (!drain_guard.empty()) {
                if (!drain_one()) return false;
            }
            return true;
        };

        /* Track cached tile identities in w.a_mod and ctx->buf_B_mod to eliminate redundant encodes. */
        int cached_a_i0 = -1, cached_a_k0 = -1;
        int cached_b_j0 = -1, cached_b_k0 = -1;
        const ozaki::BlockOrder traversal(tiles_m, tiles_n, tiles_k);
        int out_tile_idx = 0;
#ifdef OZAKI_ENABLE_TEST_HOOKS
        if (ws_budget_bytes < UINT64_MAX) {
            test_record_live_real_workspace(ctx, reserved_workspace(ctx));
        }
#endif

        for (int oi = 0; oi < traversal.outer; ++oi) {
            for (int ii = 0; ii < traversal.inner; ++ii) {
                const auto [ti, tj, reverse_k] = traversal.at(oi, ii, out_tile_idx);
                const int i0 = ti * cfg.bm;
                const int j0 = tj * cfg.bn;
                const int bm = std::min(cfg.bm, M - i0);
                const int bn = std::min(cfg.bn, N - j0);
                const int bm_pad = ozaki_mtl_round_up_i(bm, tile.sm);
                const int bn_pad = ozaki_mtl_round_up_i(bn, tile.sn);
                const PanelSlice tile_slice = {out_tile_idx++, 0, i0, bm, bm_pad};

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
                        (need_a && (need_tile_a_f64 || !gpu_encode)) ||
                        (need_b && (need_tile_b_f64 || !gpu_encode)) ||
                        (is_last_k && need_tile_c_f64 && beta_kind != 0);
                    if (host_writes_inputs && !drain_all()) {
                        return -3;
                    }

                    uint32_t a_vec = layout.a_vec_stride;
                    uint32_t a_elem = layout.a_elem_stride;
                    id<MTLBuffer> a_src_buf = nocopy_A;
                    size_t a_src_off = ((size_t)i0 * (size_t)layout.a_vec_stride +
                                        (size_t)k0 * (size_t)layout.a_elem_stride) * sizeof(double);
                    if (need_a) {
                        if (need_tile_a_f64) {
                            ozaki::pack_subtile_to_tight(
                                A_host, i0, k0, bm, bk,
                                layout.a_vec_stride, layout.a_elem_stride, layout.a_k_contig,
                                static_cast<double *>(w.a_f64.contents));
                            a_src_buf = w.a_f64;
                            a_src_off = 0;
                            a_vec = layout.a_k_contig ? (uint32_t)bk : 1u;
                            a_elem = layout.a_k_contig ? 1u : (uint32_t)bm;
                        } else if (!gpu_encode) {
                            encode_cpu_padded(
                                bm, bk, bm_pad, bk_pad,
                                layout.a_vec_stride, layout.a_elem_stride,
                                A_host + (size_t)i0 * (size_t)layout.a_vec_stride +
                                         (size_t)k0 * (size_t)layout.a_elem_stride,
                                mu + i0, &table, static_cast<int8_t *>(w.a_mod.contents));
                        }
                    }

                    uint32_t b_vec = layout.b_vec_stride;
                    uint32_t b_elem = layout.b_elem_stride;
                    id<MTLBuffer> b_src_buf = nocopy_B;
                    size_t b_src_off = ((size_t)j0 * (size_t)layout.b_vec_stride +
                                        (size_t)k0 * (size_t)layout.b_elem_stride) * sizeof(double);
                    if (need_b) {
                        if (need_tile_b_f64) {
                            ozaki::pack_subtile_to_tight(
                                B_host, j0, k0, bn, bk,
                                layout.b_vec_stride, layout.b_elem_stride, layout.b_k_contig,
                                static_cast<double *>(ctx->buf_B_f64.contents));
                            b_src_buf = ctx->buf_B_f64;
                            b_src_off = 0;
                            b_vec = layout.b_k_contig ? (uint32_t)bk : 1u;
                            b_elem = layout.b_k_contig ? 1u : (uint32_t)bn;
                        } else if (!gpu_encode) {
                            encode_cpu_padded(
                                bn, bk, bn_pad, bk_pad,
                                layout.b_vec_stride, layout.b_elem_stride,
                                B_host + (size_t)j0 * (size_t)layout.b_vec_stride +
                                         (size_t)k0 * (size_t)layout.b_elem_stride,
                                nu + j0, &table, static_cast<int8_t *>(ctx->buf_B_mod.contents));
                        }
                    }

                    if (is_last_k && need_tile_c_f64 && beta_kind != 0) {
                        ozaki::pack_subtile_to_tight(
                            C_host, i0, j0, bm, bn,
                            layout.c_row_stride, layout.c_col_stride, layout.c_row_major,
                            static_cast<double *>(w.c_f64.contents));
                    }

                    /* Keep at most 2 CBs in flight so GPU stays saturated without huge queues. */
                    while (drain_guard.full()) {
                        if (!drain_one()) return -3;
                    }

#ifdef OZAKI_ENABLE_TEST_HOOKS
                    id<MTLCommandBuffer> cb = test_should_fail_blocked_cb()
                        ? nil : [ctx->queue commandBuffer];
#else
                    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
#endif
                    if (!cb) return -3;

                    bool enc_ok = true;
                    if (gpu_encode) {
                        if (need_a && need_b) {
                            enc_ok = encode_ab_concurrent_gpu(
                                ctx, cb,
                                bn, bk, bn_pad, bk_pad, s,
                                b_src_buf, b_src_off, b_vec, b_elem,
                                ctx->buf_nu, (size_t)j0 * sizeof(int32_t), ctx->buf_B_mod,
                                bm, bk, bm_pad, bk_pad,
                                a_src_buf, a_src_off, a_vec, a_elem,
                                ctx->buf_mu, (size_t)i0 * sizeof(int32_t), w.a_mod);
                        } else if (need_b) {
                            enc_ok = encode_operand_gpu(
                                ctx, cb, false, bn, bk, bn_pad, bk_pad, s,
                                b_src_buf, b_src_off, b_vec, b_elem,
                                ctx->buf_nu, (size_t)j0 * sizeof(int32_t), ctx->buf_B_mod);
                        } else if (need_a) {
                            enc_ok = encode_operand_gpu(
                                ctx, cb, true, bm, bk, bm_pad, bk_pad, s,
                                a_src_buf, a_src_off, a_vec, a_elem,
                                ctx->buf_mu, (size_t)i0 * sizeof(int32_t), w.a_mod);
                        }
                    }

                    ozaki_mtl_gemm_params_t gp = {bm, bn, bm_pad, bn_pad, bk_pad, 0, 0, 0, 0, 0};
                    gp.swizzle_log2 = resolve_effective_swizzle(
                        ctx, ro.tile_swizzle_log2, ro.has_explicit_swizzle, bm, bn, tile.sm, tile.sn);
                    bool step_ok = enc_ok && encode_safe_k_blocks(
                        ctx, tile, cb, s, kb, w.a_mod, ctx->buf_B_mod, w.c_rem,
                        ctx->buf_moduli, gp, nil, is_first_k ? ProductMode::Write : ProductMode::Accumulate);

                    if (step_ok && is_last_k) {
                        ozaki_mtl_crt_params_t crt_params = {};
                        ozaki_mtl_fill_crt_params(&table, bm, bn, &crt_params);
                        id<MTLBuffer> c_dst_buf = has_full_c ? nocopy_C : w.c_f64;
                        const uint32_t c_pr = has_full_c
                            ? layout.c_row_stride : (layout.c_row_major ? (uint32_t)bn : 1u);
                        const uint32_t c_pc = has_full_c
                            ? layout.c_col_stride : (layout.c_row_major ? 1u : (uint32_t)bm);
                        const size_t c_off = has_full_c
                            ? (((size_t)i0 * (size_t)layout.c_row_stride +
                                (size_t)j0 * (size_t)layout.c_col_stride) * sizeof(double))
                            : 0;
                        const size_t nu_off = (size_t)j0 * sizeof(int32_t);
                        const bool use_fast_crt = (alpha_dec.kind == OZAKI_ALPHA_ONE &&
                                                   beta_kind == 0 &&
                                                   c_pr == (uint32_t)bn && c_pc == 1u);
                        if (use_fast_crt) {
                            all_tiles_nf_tracked = false;
                            step_ok = encode_crt_fast_gpu(
                                ctx, cb, w, c_dst_buf, c_off, tile_slice, crt_params,
                                nil, nil, nil, nu_off);
                        } else {
                            ozaki_mtl_crt_epilogue_t ep = {};
                            ozaki_mtl_fill_crt_epilogue(alpha_dec, beta, c_pr, c_pc, ep);
                            bool tile_nf_tracked = false;
                            step_ok = encode_crt_epilogue_gpu(
                                ctx, cb, w, c_dst_buf, c_off, tile_slice, crt_params, ep,
                                nil, nil, nil, &tile_nf_tracked, nu_off);
                            all_tiles_nf_tracked = all_tiles_nf_tracked && tile_nf_tracked;
                        }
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

                    const uint64_t submit_ts = track_fused ? ozaki_mtl_now_ns() : 0;
                    drain_guard.push({{cb, OZAKI_METAL_STAGE_GPU_PANEL, submit_ts, submit_ts}, tile_slice});
                    [cb commit];

                    if (is_last_k && need_tile_c_f64) {
                        if (!drain_all()) return -3;
                        ozaki::unpack_tight_to_subtile(
                            static_cast<const double *>(w.c_f64.contents), C_host,
                            i0, j0, bm, bn,
                            layout.c_row_stride, layout.c_col_stride, layout.c_row_major);
                    }
                }
            }
        }

        if (!drain_all()) return -3;
        if (out_c_nonfinite) {
            *out_c_nonfinite = (!all_tiles_nf_tracked) || read_crt_out_nf(ctx);
        }

        nocopy_A = nil;
        nocopy_B = nil;
        nocopy_C = nil;
    }

    rec.finish(ctx, workspace);
    if (out_info) {
        out_info->actual_backend = OZAKI_BACKEND_METAL;
        out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        out_info->actual_s = s;
        out_info->fell_back_nonfinite = 0;
        out_info->packed_a = packed_a;
        out_info->packed_b = packed_b;
        out_info->packed_c = packed_c;
        out_info->pad0 = 0;
    }
    return 0;
}
