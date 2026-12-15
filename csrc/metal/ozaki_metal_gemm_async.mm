#include "ozaki_metal_gemm_encode.h"
#include "ozaki_metal_gemm_profile.h"
#include <memory>
#include <numeric>

using namespace ozaki::gemm;

namespace {

// Preserve the caller's layout for CPU fallback. The GPU may compute C^T.
struct HostProduct {
    ozaki_order_t order;
    ozaki_transpose_t ta, tb;
    int m, n, k;
    double alpha, beta;
    const double *a, *b;
    double *c;
    int lda, ldb, ldc;
};

struct AsyncProduct {
    // Strong views keep caller storage alive until wait, including a reused L21.
    ozaki_metal_strided_view a{}, b{}, c{};
    GemmShape g{};
    ozaki_mtl_gemm_params_t gp{};
    ozaki_mtl_crt_params_t crt{};
    ozaki_mtl_crt_epilogue_t ep{};
    id<MTLBuffer> a_mod = nil, b_mod = nil, mu = nil, nu = nil;
    bool reuse_a = false, reuse_b = false;
    bool gpu_encode = false, fast_crt = false, track_nf = false;

    bool bind(ozaki_metal_ctx_t *ctx, bool b_in_a_slot, uint64_t &bytes) {
        auto &w = ctx->panels[0];
        // A tall-skinny strip can lend slot A to the right update's B.
        // In that case encode A in slot B without reallocating either borrowed buffer.
        if (b_in_a_slot) {
            if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_nu, sizeof(int32_t), {g.m}, bytes) ||
                !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_B_mod, 1, {g.batch, g.panel_rows_pad, g.k_pad}, bytes))
                return false;
        } else {
            if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_mu, sizeof(int32_t), {g.m}, bytes) ||
                !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_nu, sizeof(int32_t), {g.n}, bytes) ||
                !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_B_mod, 1, {g.batch, g.n_pad, g.k_pad}, bytes))
                return false;
        }
        if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_moduli, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}, bytes) ||
            (!b_in_a_slot && !ozaki_mtl_alloc_shared(ctx->dev, w.a_mod, 1, {g.batch, g.panel_rows_pad, g.k_pad}, bytes)) ||
            !ozaki_mtl_alloc_shared(ctx->dev, w.c_rem, 1, {g.batch, g.panel_rows, g.n}, bytes))
            return false;
        a_mod = b_in_a_slot ? ctx->buf_B_mod : w.a_mod;
        b_mod = b_in_a_slot ? w.a_mod : ctx->buf_B_mod;
        mu = b_in_a_slot ? ctx->buf_nu : ctx->buf_mu;
        nu = b_in_a_slot ? ctx->buf_mu : ctx->buf_nu;
        return true;
    }

    ozaki_metal_strided_view scale_b(const ozaki_metal_ctx_t *ctx) const {
        if (reuse_b) return {ctx->buf_dummy_zero_f64, 0, 0, 0};
        return b;
    }

    int fast_shifts(ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
                    const ozaki_moduli_table_t &table, bool scan_c,
                    ozaki_metal_fast_scale_plan &plan) const {
        return ozaki_metal_encode_fast_shifts_cb(ctx->scaling, cb, g.m, reuse_b ? 1 : g.n, g.k,
            a, scale_b(ctx), scan_c ? &c : nullptr, &table, mu, reuse_b ? ctx->buf_dummy_nu : nu, &plan);
    }

    int resolve(ozaki_metal_ctx_t *ctx, const ozaki_metal_fast_scale_plan &plan,
                ozaki_metal_scaling_stats &stats) const {
        int32_t ignored = 0;
        return ozaki_metal_resolve_fast_shifts_cb(ctx->scaling, plan, a, scale_b(ctx),
            static_cast<int32_t *>(mu.contents), reuse_b ? &ignored : static_cast<int32_t *>(nu.contents), &stats);
    }

    bool check_c(ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb, id<MTLBuffer> flag) const {
        return encode_check_finite_matrix_gpu(ctx, cb, c.buf, c.byte_offset, g.m, g.n, 0, ep, flag);
    }

    bool inputs(ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb, id<MTLBuffer> flag) const {
        if (!gpu_encode) return true;
        if (reuse_a) return encode_operand_gpu(ctx, cb, false, g.n, g.k, g.n_pad, g.k_pad, g.batch,
            b.buf, b.byte_offset, b.vec_stride, b.elem_stride, nu, 0, b_mod, flag);
        if (reuse_b) return encode_operand_gpu(ctx, cb, true, g.m, g.k, g.panel_rows_pad, g.k_pad, g.batch,
            a.buf, a.byte_offset, a.vec_stride, a.elem_stride, mu, 0, a_mod, flag);
        return encode_ab_concurrent_gpu(ctx, cb, g.n, g.k, g.n_pad, g.k_pad, g.batch,
            b.buf, b.byte_offset, b.vec_stride, b.elem_stride, nu, 0, b_mod,
            g.m, g.k, g.panel_rows_pad, g.k_pad,
            a.buf, a.byte_offset, a.vec_stride, a.elem_stride, mu, 0, a_mod, flag);
    }

    // Guarded submission, ordinary submission and replay use the same dispatch order.
    bool encode(ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
                id<MTLBuffer> flag = nil, bool separate_c_check = false) {
        if (!cb) return false;
        auto &w = ctx->panels[0];
        reset_crt_out_nf(ctx);
        track_nf = false;
        if ((separate_c_check && !check_c(ctx, cb, flag)) || !inputs(ctx, cb, flag) ||
            !encode_safe_k_blocks(ctx, g.tile, cb, g.batch, g.k_block, a_mod, b_mod,
                                  w.c_rem, ctx->buf_moduli, gp, flag)) return false;
        const PanelSlice p = g.panel(0);
        if (fast_crt) return encode_crt_fast_gpu(ctx, cb, w, c.buf, c.byte_offset, p, crt, flag, nu, mu);
        return encode_crt_epilogue_gpu(ctx, cb, w, c.buf, c.byte_offset, p, crt, ep, flag, nu, mu, &track_nf);
    }
};

} // namespace

struct ozaki_metal_async_job {
    ozaki_metal_ctx_t *ctx = nullptr;
    id<MTLCommandBuffer> cb = nil;  // nil for jobs completed at submit
    uint64_t start_ns = 0, submit_ns = 0;
    ozaki_metal_gemm_info_t info{};
    std::vector<ozaki_metal_stage_event_t> captured_events;
    bool sync_c_nonfinite = true;
    bool deferred = false;
    bool is_auto = false;
    int cpu_backend = OZAKI_BACKEND_CPU_NEON;
    HostProduct host{};
    AsyncProduct product;
    ozaki_metal_fast_scale_plan plan{};

    int fallback_nonfinite() {
        if (!ResolvedGemmOptions::available(cpu_backend)) return -1;
        const auto &h = host;
        if (int rc = ResolvedGemmOptions::call_cpu(cpu_backend, h.order, h.ta, h.tb, h.m, h.n, h.k,
                h.alpha, h.a, h.lda, h.b, h.ldb, h.beta, h.c, h.ldc)) return rc;
        init_gemm_info(&info);
        info.actual_backend = cpu_backend;
        info.precision_semantics = OZAKI_PRECISION_NATIVE_FP64;
        info.fell_back_nonfinite = 1;
        return 0;
    }

    void commit(id<MTLCommandBuffer> commands, bool scaled_gpu, uint64_t workspace,
                uint32_t fast_vectors) {
        cb = commands;
        submit_ns = ozaki_mtl_now_ns();
        const auto &g = product.g;
        auto &p = info.profile;
        ProfileRecorder(&p, start_ns, OZAKI_METAL_TIMELINE_OFF).shape(ctx, g);
        info.actual_backend = OZAKI_BACKEND_METAL;
        info.precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        info.actual_s = g.batch;
        p.actual_scale_backend = scaled_gpu ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
        p.actual_encode_backend = product.gpu_encode ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
        p.actual_crt_backend = OZAKI_METAL_GPU;
        p.actual_crt_mode = OZAKI_CRT_LIMB16;
        p.panel_rows = host.m;  // Public timeline always describes the caller's rows.
        p.workspace_bytes = workspace;
        p.fast_host_vectors = fast_vectors;
        ctx->async_in_flight = true;
        [cb commit];
    }

    int finish_scale() {
        ozaki_metal_scaling_stats stats{};
        const int rc = product.resolve(ctx, plan, stats);
        info.profile.fast_host_vectors = stats.fast_host_vectors;
        if (rc == OZAKI_METAL_SCALING_OK) return 0;
        if (rc == OZAKI_METAL_SCALING_AMBIGUOUS) {
            // The guard left C untouched. Replay with the resolved shifts.
            id<MTLCommandBuffer> replay = [ctx->queue commandBuffer];
            if (!product.encode(ctx, replay)) return -3;
            [replay commit];
            [replay waitUntilCompleted];
            return replay.status == MTLCommandBufferStatusCompleted ? 0 : -3;
        }
        ctx->last_gemm_pso_name.clear();
        if (rc != OZAKI_METAL_SCALING_NONFINITE) return OZAKI_METAL_SCALING_ERROR;
        return is_auto ? fallback_nonfinite() : OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE;
    }
};

static bool l21_encoding_matches(
    const OzakiMetalL21Encoding *encoding, ozaki_metal_buf_view A, const BlasLayout &layout,
    int rows, int k, int rows_pad, int k_pad, int s, const ActiveTile &tile, int k_block) {
    return encoding && encoding->status && encoding->source == A.buf &&
        encoding->byte_offset == A.byte_offset && encoding->vec_stride == layout.a_vec_stride &&
        encoding->elem_stride == layout.a_elem_stride && encoding->rows == rows &&
        encoding->k == k && encoding->rows_pad == rows_pad && encoding->k_pad == k_pad &&
        encoding->s == s && encoding->tile_m == tile.sm && encoding->tile_n == tile.sn &&
        encoding->tile_nsg == tile.nsg && encoding->k_block == k_block;
}

// Scale first when the caller needs immediate input validation. The guarded
// path below uses the same FAST scan but waits until the caller joins the job.
static int synchronous_shifts(ozaki_metal_async_job &job, const ResolvedGemmOptions &ro,
                              const ozaki_moduli_table_t &table, bool check_c, bool vec4_check,
                              bool swapped, bool &scaled_gpu, uint64_t &workspace,
                              ozaki_metal_scaling_stats &stats) {
    auto *ctx = job.ctx;
    auto &x = job.product;
    const auto &g = x.g;
    auto *mu = static_cast<int32_t *>(x.mu.contents);
    auto *nu = static_cast<int32_t *>(x.nu.contents);
    int rc = OZAKI_METAL_SCALING_FALLBACK;
    if (ro.prof_opt.scale_backend == OZAKI_METAL_GPU && ctx->scaling) {
        if (ro.scale_mode == OZAKI_SCALE_FAST && !x.reuse_a && (!check_c || vec4_check) &&
            (!x.reuse_b || ensure_dummy_scale_bufs(ctx))) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            ozaki_metal_fast_scale_plan plan{};
            if (cb) rc = x.fast_shifts(ctx, cb, table, false, plan);
            if (rc == OZAKI_METAL_SCALING_OK) {
                if (check_c && !x.check_c(ctx, cb, plan.status_flag)) return OZAKI_METAL_SCALING_ERROR;
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) return OZAKI_METAL_SCALING_ERROR;
                rc = x.resolve(ctx, plan, stats);
                // No product was dispatched yet. Resolved shifts can be used immediately.
                if (rc == OZAKI_METAL_SCALING_AMBIGUOUS) rc = OZAKI_METAL_SCALING_OK;
            }
        }
        if (rc == OZAKI_METAL_SCALING_FALLBACK) {
            // The general scanner can skip only its first operand. Undo C^T
            // when the cached L21 is in B so it sees the original C strides.
            const bool reverse = x.reuse_b;
            auto c = x.c;
            if (reverse) std::swap(c.vec_stride, c.elem_stride);
            rc = ozaki_metal_gpu_shifts_strided(ctx->scaling, ctx->queue, g.tile.pso_raw_block,
                g.tile_m, g.tile_n, g.tile_nsg, ctx->max_safe_k_block,
                reverse ? g.n : g.m, reverse ? g.m : g.n, g.k,
                reverse ? x.b : x.a, reverse ? x.a : x.b, check_c ? &c : nullptr,
                &table, ro.scale_mode, reverse ? nu : mu, reverse ? mu : nu, &stats, x.reuse_a || reverse);
        }
        workspace += stats.active_bytes;
        if (rc == OZAKI_METAL_SCALING_OK) scaled_gpu = true;
        if (rc != OZAKI_METAL_SCALING_FALLBACK) return rc;
    }

    x.reuse_a = x.reuse_b = false;
    const double *a = swapped ? job.host.b : job.host.a;
    const double *b = swapped ? job.host.a : job.host.b;
    if (!ozaki::all_finite_strided(g.m, g.k, a, x.a.vec_stride, x.a.elem_stride) ||
        !ozaki::all_finite_strided(g.n, g.k, b, x.b.vec_stride, x.b.elem_stride) ||
        (check_c && !ozaki::all_finite_strided(g.m, g.n, job.host.c, x.c.vec_stride, x.c.elem_stride)))
        return OZAKI_METAL_SCALING_NONFINITE;
    const size_t bytes = ozaki_compute_shifts_workspace_bytes(g.m, g.n, g.k, ro.scale_mode);
    if (bytes > UINT64_MAX - workspace) return -2;
    workspace += bytes;
    return ozaki_compute_shifts_strided_finite(g.m, g.n, g.k,
        a, x.a.vec_stride, x.a.elem_stride, b, x.b.elem_stride, x.b.vec_stride, &table, ro.scale_mode, mu, nu);
}

static int submit_product(ozaki_metal_async_job &job, const ResolvedGemmOptions &ro,
                          const BlasLayout &layout, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
                          ozaki_metal_buf_view C, const OzakiMetalL21Encoding *l21,
                          bool allow_defer, bool c_known_finite) {
    auto *ctx = job.ctx;
    const auto &h = job.host;
    ozaki_alpha_decomp_t alpha{};
    ozaki_moduli_table_t table{};
    if (!std::isfinite(h.alpha) || !std::isfinite(h.beta) || ozaki_decompose_alpha(h.alpha, &alpha) ||
        ozaki_init_moduli_table(ro.s, &table) || !valid_moduli_table(&table)) return -1;

    // C^T = B^T A^T exchanges whole K-vectors, including their strides. Keep
    // the original order on tall-skinny updates to avoid cache thrashing.
    const bool swapped = h.order == OZAKI_COL_MAJOR && ro.scale_mode == OZAKI_SCALE_FAST && h.m <= 2LL * h.n;
    auto &x = job.product;
    auto &g = x.g;
    if (!init_shape(ctx, swapped ? h.n : h.m, swapped ? h.m : h.n, h.k, table.s, ro.prof_opt, g)) return -1;
    x.a = {A.buf, A.byte_offset, layout.a_vec_stride, layout.a_elem_stride};
    x.b = {B.buf, B.byte_offset, layout.b_vec_stride, layout.b_elem_stride};
    x.c = {C.buf, C.byte_offset, layout.c_row_stride, layout.c_col_stride};
    if (swapped) {
        std::swap(x.a, x.b);
        std::swap(x.c.vec_stride, x.c.elem_stride);
    }
    x.gpu_encode = ro.prof_opt.encode_backend == OZAKI_METAL_GPU;
    const bool fast_gpu = ro.prof_opt.scale_backend == OZAKI_METAL_GPU && ctx->scaling &&
                          x.gpu_encode && ro.scale_mode == OZAKI_SCALE_FAST;
    bool b_in_a_slot = false;
    if (fast_gpu && l21_encoding_matches(l21, A, layout, h.m, h.k, swapped ? g.n_pad : g.panel_rows_pad,
                                        g.k_pad, table.s, g.tile, g.k_block)) {
        // L21 always refers to the original A. On C^T it becomes B regardless
        // of which slot the preceding strip update used.
        if (!swapped) {
            x.reuse_a = !l21->in_b_slot;
        } else {
            b_in_a_slot = !l21->in_b_slot &&
                ctx->panels[0].a_mod.length >= size_t(table.s) * g.n_pad * g.k_pad &&
                ctx->buf_mu.length >= size_t(g.n) * sizeof(int32_t);
            x.reuse_b = l21->in_b_slot || b_in_a_slot;
        }
    }
    uint64_t workspace = 0;
    if (!x.bind(ctx, b_in_a_slot, workspace)) return -2;
    set_moduli(ctx->buf_moduli, table.s, table.m);
    x.gp = g.params(g.panel(0));
    x.gp.swizzle_log2 = resolve_effective_swizzle(ctx, ro.tile_swizzle_log2, ro.has_explicit_swizzle,
                                                  g.m, g.n, g.tile_m, g.tile_n);
    ozaki_mtl_fill_crt_params(&table, g.m, g.n, &x.crt);
    ozaki_mtl_fill_crt_epilogue(alpha, h.beta, x.c.vec_stride, x.c.elem_stride, x.ep);
    x.fast_crt = alpha.kind == OZAKI_ALPHA_ONE && h.beta == 0.0 &&
                 x.c.vec_stride == uint32_t(g.n) && x.c.elem_stride == 1;
    const bool check_c = h.beta != 0.0 && !c_known_finite;
    const bool vec4_check = check_c && x.c.elem_stride == 1 && ctx->pso_check_finite_vec4;
    if ((allow_defer || job.is_auto) && fast_gpu && !x.reuse_a &&
        ctx->pso_encode_direct_vec4_guarded && ctx->pso_encode_trans_vec4_128_guarded &&
        g.tile.pso_mod_u8_guarded && ctx->pso_crt_limb16_fast_guarded && ctx->pso_crt_limb16_epilogue_guarded &&
        (!check_c || ctx->pso_check_finite_lower) && (!x.reuse_b || ensure_dummy_scale_bufs(ctx))) {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (!cb) return -3;
        const bool separate = check_c && (x.reuse_b || vec4_check);
        const int rc = x.fast_shifts(ctx, cb, table, check_c && !separate, job.plan);
        if (rc == OZAKI_METAL_SCALING_OK) {
            if (!x.encode(ctx, cb, job.plan.status_flag, separate)) return -3;
            job.deferred = true;
            job.commit(cb, true, workspace + job.plan.active_bytes, 0);
            return 0;
        }
        if (rc != OZAKI_METAL_SCALING_FALLBACK) return -3;
    }

    bool scaled_gpu = false;
    ozaki_metal_scaling_stats stats{};
    const int rc = synchronous_shifts(job, ro, table, check_c, vec4_check, swapped, scaled_gpu, workspace, stats);
    if (rc == OZAKI_METAL_SCALING_NONFINITE) {
        if (!job.is_auto) return -1;
        const int fallback_rc = job.fallback_nonfinite();
        if (!fallback_rc) {
            job.info.profile.native_total_ms = (ozaki_mtl_now_ns() - job.start_ns) * 1e-6;
            job.product = {};
        }
        return fallback_rc;
    }
    if (rc) return rc;
    if (!x.gpu_encode) {
        encode_cpu_padded(g.n, g.k, g.n_pad, g.k_pad, x.b.vec_stride, x.b.elem_stride,
            swapped ? h.a : h.b, static_cast<int32_t *>(x.nu.contents), &table, static_cast<int8_t *>(x.b_mod.contents));
        encode_cpu_padded(g.m, g.k, g.panel_rows_pad, g.k_pad, x.a.vec_stride, x.a.elem_stride,
            swapped ? h.b : h.a, static_cast<int32_t *>(x.mu.contents), &table, static_cast<int8_t *>(x.a_mod.contents));
    }
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (!x.encode(ctx, cb)) return -3;
    job.commit(cb, scaled_gpu, workspace, stats.fast_host_vectors);
    return 0;
}

static int complete_synchronously(ozaki_metal_async_job &job, const ResolvedGemmOptions &ro,
                                  const BlasLayout &layout, const PreboundMetalViews *buffers,
                                  bool c_known_finite) {
    const auto &h = job.host;
    auto &p = job.info.profile;
    if (buffers && ro.prof_opt.collect_timeline != OZAKI_METAL_TIMELINE_OFF) {
        const int rows = ro.prof_opt.schedule == OZAKI_METAL_FULL_MATRIX ? h.m : std::min(h.m, ro.prof_opt.panel_rows);
        if (rows <= 0) return -1;
        const size_t panels = 1 + (h.m - 1) / rows;
        try {
            job.captured_events.resize(std::min<size_t>(panels * 20 + 16, 16384));
        } catch (...) {
            return -2;
        }
        p.events = job.captured_events.data();
        p.event_capacity = job.captured_events.size();
    }
    const int rc = run_dgemm_blas_single_locked(job.ctx, h.order, h.ta, h.tb, h.m, h.n, h.k,
        h.alpha, h.a, h.lda, h.b, h.ldb, h.beta, h.c, h.ldc, layout, ro, buffers, true,
        &job.info, nullptr, c_known_finite, &job.sync_c_nonfinite);
    job.captured_events.resize(std::min(job.captured_events.size(), p.event_count));
    p.events = nullptr;
    p.event_capacity = 0;
    return rc;
}

static int async_gemm_submit_locked(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t ta, ozaki_transpose_t tb,
    int m, int n, int k, double alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    double beta, ozaki_metal_buf_view C, const ozaki_metal_gemm_options_t *options,
    ozaki_metal_async_job **out_job, const OzakiMetalL21Encoding *l21,
    bool c_known_finite, AsyncScale scale) {
    if (!out_job) return -1;
    *out_job = nullptr;
    BlasLayout layout{};
    ResolvedGemmOptions ro{};
    if (!layout.init(order, ta, tb, m, n, k, A.ld, B.ld, C.ld) ||
        !resolve_gemm_options(options, ro) || ctx->async_in_flight) return -1;
    ctx->last_gemm_pso_name.clear();
    if (!ro.available(ro.requested_backend)) return -1;

    const uint64_t start = ozaki_mtl_now_ns();
    const bool empty = !m || !n;
    const bool active = !empty && k && alpha != 0.0;
    size_t ac = 0, bc = 0, cc = 0;
    void *a = nullptr, *b = nullptr, *c = nullptr;
    if (!empty && !validate_buf_view(ctx, C, layout.c_phys_outer, layout.c_phys_inner, cc, c)) return -1;
    if (active && (!validate_buf_view(ctx, A, layout.a_phys_outer, layout.a_phys_inner, ac, a) ||
                   !validate_buf_view(ctx, B, layout.b_phys_outer, layout.b_phys_inner, bc, b) ||
                   BlasLayout::overlaps(c, layout.c_phys_outer, layout.c_phys_inner, C.ld, cc,
                                        a, layout.a_phys_outer, layout.a_phys_inner, A.ld, ac) ||
                   BlasLayout::overlaps(c, layout.c_phys_outer, layout.c_phys_inner, C.ld, cc,
                                        b, layout.b_phys_outer, layout.b_phys_inner, B.ld, bc))) return -1;

    // Allocate before any writes or submission. The caller becomes sole owner on success.
    std::unique_ptr<ozaki_metal_async_job> job(new (std::nothrow) ozaki_metal_async_job);
    if (!job) return -2;
    job->ctx = ctx;
    job->start_ns = start;
    job->is_auto = ro.requested_backend == OZAKI_BACKEND_AUTO;
    job->cpu_backend = ro.cpu_fallback_backend;
    job->host = {order, ta, tb, m, n, k, alpha, beta, static_cast<const double *>(a),
                 static_cast<const double *>(b), static_cast<double *>(c), A.ld, B.ld, C.ld};
    bool nonfinite = false;
    if (empty) {
        init_gemm_info(&job->info);
        job->sync_c_nonfinite = false;
        job->info.actual_backend = OZAKI_BACKEND_CPU_NEON;
        job->info.precision_semantics = OZAKI_PRECISION_NONE;
        job->info.profile.native_total_ms = (ozaki_mtl_now_ns() - start) * 1e-6;
    } else if (!active || ro.target(ctx->supports_apple10, m, n, k, alpha, beta, nonfinite) != OZAKI_BACKEND_METAL ||
               ro.prof_opt.schedule != OZAKI_METAL_FULL_MATRIX ||
               ro.prof_opt.collect_timeline == OZAKI_METAL_TIMELINE_STAGES) {
        const PreboundMetalViews views{A.buf, A.byte_offset, B.buf, B.byte_offset, C.buf, C.byte_offset};
        if (int rc = complete_synchronously(*job, ro, layout, active ? &views : nullptr, c_known_finite)) return rc;
    } else {
        @autoreleasepool {
            if (int rc = submit_product(*job, ro, layout, A, B, C, l21,
                                        scale == AsyncScale::Defer, c_known_finite)) {
                job.reset();
                return rc;
            }
        }
    }
    *out_job = job.release();
    return 0;
}

int ozaki_metal_async_gemm_submit(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_async_job **out_job, bool c_known_finite, AsyncScale scale) {
    if (!ctx) {
        if (out_job) *out_job = nullptr;
        return -1;
    }
    std::lock_guard<std::mutex> lock(ctx->mutex);
    return async_gemm_submit_locked(ctx, order, trans_a, trans_b, M, N, K,
                                    alpha, A, B, beta, C, options, out_job, nullptr, c_known_finite, scale);
}

int OzakiMetalL21Lease::submit_right(
    int m, int n, int k, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    ozaki_metal_buf_view C, const ozaki_metal_gemm_options_t *options,
    ozaki_metal_async_job **out_job, bool c_known_finite, AsyncScale scale) {
    if (!lock_.owns_lock()) {
        return ozaki_metal_async_gemm_submit(
            ctx_, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, m, n, k,
            -1.0, A, B, 1.0, C, options, out_job, c_known_finite, scale);
    }
    std::unique_lock<std::mutex> lock(std::move(lock_));
    return async_gemm_submit_locked(
        ctx_, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, m, n, k,
        -1.0, A, B, 1.0, C, options, out_job, &encoding_, c_known_finite, scale);
}

int ozaki_metal_async_gemm_wait_ex(
    ozaki_metal_async_job *handle,
    ozaki_metal_gemm_info_t *out_info,
    bool *out_c_nonfinite) {
    if (out_c_nonfinite) *out_c_nonfinite = true;
    init_gemm_info(out_info);
    if (!handle) return -1;

    @autoreleasepool {
        const std::unique_ptr<ozaki_metal_async_job> job(handle);
        if (!job->cb) {
            if (out_c_nonfinite) *out_c_nonfinite = job->sync_c_nonfinite;
            if (out_info) {
                copy_gemm_info_preserve_events(out_info, job->info);
                auto &p = out_info->profile;
                p.event_count = job->captured_events.size();
                const size_t ncopy = std::min(p.event_count, p.event_capacity);
                if (p.events && ncopy)
                    memcpy(p.events, job->captured_events.data(), ncopy * sizeof(*p.events));
            }
            return 0;
        }

        [job->cb waitUntilCompleted];
        const bool completed = job->cb.status == MTLCommandBufferStatusCompleted;
        const double gpu_start = job->cb.GPUStartTime;
        const double gpu_end = job->cb.GPUEndTime;
        int rc = completed ? 0 : -3;
        auto *ctx = job->ctx;
        auto &p = job->info.profile;
        {
            // No context workspace may be reused until deferred scaling and
            // any replay have both completed.
            std::lock_guard<std::mutex> lock(ctx->mutex);
            if (!rc && job->deferred) rc = job->finish_scale();
            if (!rc && !job->info.fell_back_nonfinite && out_c_nonfinite)
                *out_c_nonfinite = !job->product.track_nf || read_crt_out_nf(ctx);
            p.workspace_reserved_bytes = reserved_workspace(ctx);
            ctx->async_in_flight = false;
        }
        if (rc || !out_info) return rc;

        const double done_ms = (ozaki_mtl_now_ns() - job->start_ns) * 1e-6;
        p.native_total_ms = done_ms;
        if (job->info.fell_back_nonfinite) {
            copy_gemm_info_preserve_events(out_info, job->info);
            return 0;
        }

        // The original async CB defines the GPU event, including when an
        // ambiguous scale needed a replay. Total time includes the replay.
        const double submit_ms = (job->submit_ns - job->start_ns) * 1e-6;
        const double gpu_start_ms = gpu_start * 1000.0 - job->start_ns * 1e-6;
        const double gpu_end_ms = gpu_end * 1000.0 - job->start_ns * 1e-6;
        const bool has_gpu = gpu_start > 0.0 && gpu_end > gpu_start;
        p.gpu_timestamps_available = has_gpu;
        p.gpu_timeline_comparable = has_gpu && gpu_start_ms >= submit_ms - 0.025 &&
                                   gpu_end_ms <= done_ms + 0.025;
        p.event_count = 1;
        copy_gemm_info_preserve_events(out_info, job->info);
        if (out_info->profile.events && out_info->profile.event_capacity) {
            const int rows = job->host.m;
            out_info->profile.events[0] = {
                OZAKI_METAL_STAGE_GPU_PANEL,
                has_gpu ? OZAKI_METAL_TIME_GPU_COMMAND_BUFFER : OZAKI_METAL_TIME_COMMAND_BUFFER_WALL,
                0, 0, 0, rows, ozaki_mtl_round_up_i(rows, job->product.g.tile_m),
                has_gpu ? gpu_start_ms : submit_ms,
                has_gpu ? gpu_end_ms : done_ms
            };
        }
    }
    return 0;
}

int ozaki_metal_async_gemm_wait(
    ozaki_metal_async_job *job,
    ozaki_metal_gemm_info_t *out_info) {
    return ozaki_metal_async_gemm_wait_ex(job, out_info, nullptr);
}

static void scale_lower_strided_host(
    int N, double beta, double *C, uint32_t row_stride, uint32_t col_stride) {
    if (beta == 1.0) return;
    const bool col_major = (col_stride > row_stride);
    if (beta == 0.0) {
        if (col_major) {
            for (int col = 0; col < N; ++col) {
                const size_t col_off = (size_t)col * (size_t)col_stride;
                for (int row = col; row < N; ++row) {
                    C[(size_t)row * (size_t)row_stride + col_off] = 0.0;
                }
            }
        } else {
            for (int row = 0; row < N; ++row) {
                const size_t row_off = (size_t)row * (size_t)row_stride;
                for (int col = 0; col <= row; ++col) {
                    C[row_off + (size_t)col * (size_t)col_stride] = 0.0;
                }
            }
        }
        return;
    }
    if (col_major) {
        for (int col = 0; col < N; ++col) {
            const size_t col_off = (size_t)col * (size_t)col_stride;
            for (int row = col; row < N; ++row) {
                const size_t idx = (size_t)row * (size_t)row_stride + col_off;
                C[idx] = beta * C[idx];
            }
        }
    } else {
        for (int row = 0; row < N; ++row) {
            const size_t row_off = (size_t)row * (size_t)row_stride;
            for (int col = 0; col <= row; ++col) {
                const size_t idx = row_off + (size_t)col * (size_t)col_stride;
                C[idx] = beta * C[idx];
            }
        }
    }
}

static int dsyrk_buffers_locked(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans,
    int N, int K,
    double alpha, ozaki_metal_buf_view A,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info,
    const OzakiMetalL21Encoding *l21_encoding,
    bool c_known_finite = false,
    bool *out_c_nonfinite = nullptr) {
    if (out_c_nonfinite) *out_c_nonfinite = true;
    const uint64_t start = ozaki_mtl_now_ns();
    init_gemm_info(out_info);

    const ozaki_transpose_t trans_b =
        (trans == OZAKI_NO_TRANS) ? OZAKI_TRANS : OZAKI_NO_TRANS;
    BlasLayout layout = {};
    ResolvedGemmOptions ro = {};
    if (!layout.init(order, trans, trans_b, N, N, K, A.ld, A.ld, C.ld) ||
        !resolve_gemm_options(options, ro) || ro.requested_backend == OZAKI_BACKEND_CPU_SME_NEON) {
        return -1;
    }

    if (ctx->async_in_flight) return -1;
    ctx->last_gemm_pso_name.clear();

    if (N == 0) {
        if (out_c_nonfinite) *out_c_nonfinite = false;
        if (out_info) {
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
            out_info->actual_backend = OZAKI_BACKEND_CPU_NEON;
            out_info->precision_semantics = OZAKI_PRECISION_NONE;
            out_info->actual_s = 0;
        }
        return 0;
    }

    size_t c_span = 0;
    void *c_raw_ptr = nullptr;
    if (!validate_buf_view(ctx, C, layout.c_phys_outer, layout.c_phys_inner, c_span, c_raw_ptr)) {
        return -1;
    }
    double *C_host = static_cast<double *>(c_raw_ptr);

    if (alpha == 0.0 || K == 0) {
        if (!std::isfinite(alpha) || !std::isfinite(beta) ||
            (beta != 0.0 && !c_known_finite &&
             !all_finite_lower_strided(N, C_host, layout.c_row_stride, layout.c_col_stride))) {
            return OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE;
        }
        scale_lower_strided_host(N, beta, C_host, layout.c_row_stride, layout.c_col_stride);
        if (out_c_nonfinite && (beta == 0.0 || (beta == 1.0 && c_known_finite))) {
            *out_c_nonfinite = false;
        }
        if (out_info) {
            out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
            out_info->actual_backend = OZAKI_BACKEND_CPU_NEON;
            out_info->precision_semantics = OZAKI_PRECISION_NATIVE_FP64;
            out_info->actual_s = 0;
        }
        return 0;
    }

    size_t a_span = 0;
    void *a_raw_ptr = nullptr;
    if (!validate_buf_view(ctx, A, layout.a_phys_outer, layout.a_phys_inner, a_span, a_raw_ptr)) {
        return -1;
    }
    const double *A_host = static_cast<const double *>(a_raw_ptr);

    if (BlasLayout::overlaps(C_host, layout.c_phys_outer, layout.c_phys_inner, C.ld, c_span,
                                 A_host, layout.a_phys_outer, layout.a_phys_inner, A.ld, a_span)) {
        return -1;
    }
    if (!std::isfinite(alpha) || !std::isfinite(beta)) {
        return OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE;
    }

    ozaki_alpha_decomp_t alpha_dec = {};
    if (ozaki_decompose_alpha(alpha, &alpha_dec) != 0) return -1;

    ozaki_moduli_table_t table = {};
    if (ozaki_init_moduli_table(ro.s, &table) != 0 || !valid_moduli_table(&table)) return -1;

    const int s = table.s;
    const ActiveTile &tile = ctx->tile;
    const int tile_lcm = std::lcm(tile.sm, tile.sn);
    const int n_pad = ozaki_mtl_round_up_i(N, tile_lcm);
    const int k_pad = ozaki_mtl_round_up_i(K, 32);
    const int k_block = resolve_safe_k_block(ctx, ro.prof_opt.k_block_size);
    if (n_pad <= 0 || k_pad <= 0 ||
        (int64_t)n_pad * (int64_t)k_pad > INT32_MAX) {
        return -1;
    }

    const bool gpu_encode = (ro.prof_opt.encode_backend == OZAKI_METAL_GPU);
    const bool want_gpu_scale = (ro.prof_opt.scale_backend == OZAKI_METAL_GPU) && (ctx->scaling != nullptr);
    const int beta_kind = (beta == 0.0) ? 0 : ((beta == 1.0) ? 1 : ((beta == -1.0) ? 2 : 3));
    const bool need_c_check = (beta_kind != 0) && !c_known_finite;
    /* For ColMajor lower-triangular DSYRK on GPU, transpose C to RowMajor upper-triangular
     * (c_row_stride = C.ld, c_col_stride = 1) so CRT hits coalesced const_vec4_epilogue_upper
     * and check_finite_lower scans contiguous columns! */
    const bool use_upper = (order == OZAKI_COL_MAJOR);

    ozaki_mtl_gemm_params_t gp = {N, N, n_pad, n_pad, k_pad, 0, 0, 0, 0, 0};
    gp.swizzle_log2 = resolve_effective_swizzle(
        ctx, ro.tile_swizzle_log2, ro.has_explicit_swizzle, N, N, tile.sm, tile.sn);

    ozaki_mtl_crt_params_t crt_params = {};
    ozaki_mtl_fill_crt_params(&table, N, N, &crt_params);
    ozaki_mtl_crt_epilogue_t ep = {};
    ozaki_mtl_fill_crt_epilogue(alpha_dec, beta,
                      use_upper ? (uint32_t)C.ld : layout.c_row_stride,
                      use_upper ? 1u : layout.c_col_stride, ep);

    uint64_t workspace = 0;
    bool scaled_gpu = false;
    ozaki_metal_scaling_stats scaling_stats = {};

    @autoreleasepool {
        auto &w = ctx->panels[0];
        const bool guarded_fast =
            want_gpu_scale && ro.scale_mode == OZAKI_SCALE_FAST &&
            gpu_encode && (use_upper ? (tile.pso_mod_u8_syrk_upper_guarded != nil)
                       : (tile.pso_mod_u8_syrk_lower_guarded != nil)) &&
            (use_upper ? (ctx->pso_crt_limb16_epilogue_upper_guarded != nil)
                       : (ctx->pso_crt_limb16_epilogue_lower_guarded != nil)) &&
            (!need_c_check || ctx->pso_check_finite_lower != nil);
        const bool use_l21 = guarded_fast &&
            l21_encoding_matches(l21_encoding, A, layout, N, K, n_pad, k_pad, s, tile, k_block);
        const bool l21_in_b = use_l21 && l21_encoding->in_b_slot &&
            ctx->buf_B_mod && ctx->buf_B_mod.length >= (size_t)s * (size_t)n_pad * (size_t)k_pad &&
            ctx->buf_nu && ctx->buf_nu.length >= (size_t)N * sizeof(int32_t);
        const bool use_l21_eff = use_l21 && (!l21_encoding->in_b_slot || l21_in_b);

        if ((!l21_in_b && !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_mu, sizeof(int32_t), {N}, workspace)) ||
            !ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_moduli, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}, workspace) ||
            (!l21_in_b && !ozaki_mtl_alloc_shared(ctx->dev, w.a_mod, 1, {s, n_pad, k_pad}, workspace)) ||
            !ozaki_mtl_alloc_shared(ctx->dev, w.c_rem, 1, {s, N, N}, workspace)) {
            return -2;
        }
        set_moduli(ctx->buf_moduli, s, table.m);

        bool single_cb_done = false;
        bool finiteness_c_verified = !need_c_check;

        if (use_l21_eff || (guarded_fast && ctx->pso_encode_direct_vec4_guarded &&
                            ctx->pso_encode_trans_vec4_128_guarded && ensure_dummy_scale_bufs(ctx))) {
            const ozaki_metal_strided_view a_view = {
                A.buf, A.byte_offset, layout.a_vec_stride, layout.a_elem_stride
            };
            const ozaki_metal_strided_view dummy_b_view = {
                ctx->buf_dummy_zero_f64, 0, 0u, 0u
            };
            ozaki_metal_fast_scale_plan scale_plan = {};
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (!cb) return -3;

            int enc_scale_rc = OZAKI_METAL_SCALING_OK;
            if (use_l21_eff) {
                /* RP completed before this reset. RR checks its own active
                 * C in full before either guarded kernel can run (unless c_known_finite). */
                scale_plan.status_flag = l21_encoding->status;
                *static_cast<uint32_t *>(scale_plan.status_flag.contents) = 0u;
            } else {
                enc_scale_rc = ozaki_metal_encode_fast_shifts_cb(
                    ctx->scaling, cb, N, 1, K, a_view, dummy_b_view, nullptr, &table,
                    ctx->buf_mu, ctx->buf_dummy_nu, &scale_plan);
            }
            if (enc_scale_rc == OZAKI_METAL_SCALING_OK) {
                reset_crt_out_nf(ctx);
                bool crt_nf_tracked = false;
                id<MTLBuffer> status = scale_plan.status_flag;
                id<MTLBuffer> sym_mod = l21_in_b ? ctx->buf_B_mod : w.a_mod;
                id<MTLBuffer> sym_mu  = l21_in_b ? ctx->buf_nu    : ctx->buf_mu;
                const bool ok =
                    (!need_c_check || encode_check_finite_matrix_gpu(
                         ctx, cb, C.buf, C.byte_offset, N, N, use_upper ? 2u : 1u, ep, status)) &&
                    (use_l21_eff || encode_operand_gpu(
                         ctx, cb, true, N, K, n_pad, k_pad, s,
                         A.buf, A.byte_offset, layout.a_vec_stride, layout.a_elem_stride,
                         ctx->buf_mu, 0, w.a_mod, status)) &&
                    encode_safe_k_blocks(
                        ctx, tile, cb, s, k_block, sym_mod, sym_mod,
                        w.c_rem, ctx->buf_moduli, gp, status,
                        use_upper ? ProductMode::Upper : ProductMode::Lower) &&
                    (use_upper
                        ? encode_crt_epilogue_upper_gpu(
                              ctx, cb, w, C.buf, C.byte_offset, crt_params, ep,
                              sym_mu, sym_mu, status, &crt_nf_tracked)
                        : encode_crt_epilogue_lower_gpu(
                              ctx, cb, w, C.buf, C.byte_offset, crt_params, ep,
                              sym_mu, sym_mu, status, &crt_nf_tracked));
                if (!ok) return -3;

                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) return -3;

                int res_rc = OZAKI_METAL_SCALING_OK;
                if (use_l21_eff) {
                    if (*static_cast<const uint32_t *>(status.contents) != 0u) {
                        res_rc = OZAKI_METAL_SCALING_NONFINITE;
                    }
                } else {
                    auto *mu = static_cast<int32_t *>(ctx->buf_mu.contents);
                    int32_t dummy_nu_host = 0;
                    res_rc = ozaki_metal_resolve_fast_shifts_cb(
                        ctx->scaling, scale_plan, a_view, dummy_b_view,
                        mu, &dummy_nu_host, &scaling_stats);
                    workspace += scaling_stats.active_bytes;
                }
                if (res_rc == OZAKI_METAL_SCALING_NONFINITE) {
                    ctx->last_gemm_pso_name.clear();
                    return OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE;
                }
                if (res_rc == OZAKI_METAL_SCALING_ERROR) {
                    ctx->last_gemm_pso_name.clear();
                    return res_rc;
                }
                scaled_gpu = true;
                finiteness_c_verified = true;
                if (res_rc == OZAKI_METAL_SCALING_OK) {
                    single_cb_done = true;
                    if (out_c_nonfinite) {
                        *out_c_nonfinite = (!crt_nf_tracked) || read_crt_out_nf(ctx);
                    }
                }
            } else if (enc_scale_rc != OZAKI_METAL_SCALING_FALLBACK) {
                return -3;
            }
        }

        if (!single_cb_done) {
            if (l21_in_b) {
                if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_mu, sizeof(int32_t), {N}, workspace) ||
                    !ozaki_mtl_alloc_shared(ctx->dev, w.a_mod, 1, {s, n_pad, k_pad}, workspace)) {
                    return -2;
                }
            }
            auto *mu = static_cast<int32_t *>(ctx->buf_mu.contents);
            bool same_shifts = true;
            if (!scaled_gpu) {
                if (!finiteness_c_verified) {
                    if (!all_finite_lower_strided(N, C_host, layout.c_row_stride, layout.c_col_stride)) {
                        return OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE;
                    }
                    finiteness_c_verified = true;
                }
                if (ro.scale_mode == OZAKI_SCALE_ACCU) {
                    if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_nu, sizeof(int32_t), {N}, workspace)) {
                        return -2;
                    }
                    auto *nu = static_cast<int32_t *>(ctx->buf_nu.contents);
                    if (want_gpu_scale) {
                        const ozaki_metal_strided_view a_view = {
                            A.buf, A.byte_offset, layout.a_vec_stride, layout.a_elem_stride
                        };
                        const int rc = ozaki_metal_gpu_shifts_strided(
                            ctx->scaling, ctx->queue, tile.pso_raw_block,
                            tile.sm, tile.sn, tile.nsg, ctx->max_safe_k_block,
                            N, N, K, a_view, a_view, nullptr,
                            &table, OZAKI_SCALE_ACCU, mu, nu, &scaling_stats);
                        workspace += scaling_stats.active_bytes;
                        if (rc == OZAKI_METAL_SCALING_NONFINITE) return OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE;
                        if (rc == OZAKI_METAL_SCALING_ERROR) return rc;
                        if (rc == OZAKI_METAL_SCALING_OK) scaled_gpu = true;
                    }
                    if (!scaled_gpu) {
                        if (!ozaki::all_finite_strided(N, K, A_host, layout.a_vec_stride, layout.a_elem_stride)) {
                            return OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE;
                        }
                        const size_t scale_bytes = ozaki_compute_shifts_workspace_bytes(N, N, K, OZAKI_SCALE_ACCU);
                        if (scale_bytes > UINT64_MAX - workspace) return -2;
                        workspace += scale_bytes;
                        const int rc = ozaki_compute_shifts_strided_finite(
                            N, N, K,
                            A_host, layout.a_vec_stride, layout.a_elem_stride,
                            A_host, layout.a_elem_stride, layout.a_vec_stride,
                            &table, OZAKI_SCALE_ACCU, mu, nu);
                        if (rc != 0) return rc;
                    }
                    same_shifts = (memcmp(mu, nu, (size_t)N * sizeof(int32_t)) == 0);
                } else {
                    if (want_gpu_scale && ensure_dummy_scale_bufs(ctx)) {
                        const ozaki_metal_strided_view a_view = {
                            A.buf, A.byte_offset, layout.a_vec_stride, layout.a_elem_stride
                        };
                        const ozaki_metal_strided_view dummy_b_view = {
                            ctx->buf_dummy_zero_f64, 0, 0u, 0u
                        };
                        int32_t dummy_nu_host = 0;
                        const int rc = ozaki_metal_gpu_shifts_strided(
                            ctx->scaling, ctx->queue, tile.pso_raw_block,
                            tile.sm, tile.sn, tile.nsg, ctx->max_safe_k_block,
                            N, 1, K, a_view, dummy_b_view, nullptr,
                            &table, OZAKI_SCALE_FAST, mu, &dummy_nu_host, &scaling_stats);
                        workspace += scaling_stats.active_bytes;
                        if (rc == OZAKI_METAL_SCALING_NONFINITE) return OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE;
                        if (rc == OZAKI_METAL_SCALING_ERROR) return rc;
                        if (rc == OZAKI_METAL_SCALING_OK) scaled_gpu = true;
                    }
                    if (!scaled_gpu) {
                        if (!ozaki::all_finite_strided(N, K, A_host, layout.a_vec_stride, layout.a_elem_stride)) {
                            return OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE;
                        }
                        const size_t scale_bytes = ozaki_compute_shifts_workspace_bytes(N, 1, K, OZAKI_SCALE_FAST);
                        if (scale_bytes > UINT64_MAX - workspace) return -2;
                        workspace += scale_bytes;
                        const double zero_val = 0.0;
                        int32_t dummy_nu_host = 0;
                        const int rc = ozaki_compute_shifts_strided_finite(
                            N, 1, K,
                            A_host, layout.a_vec_stride, layout.a_elem_stride,
                            &zero_val, 0, 0,
                            &table, OZAKI_SCALE_FAST, mu, &dummy_nu_host);
                        if (rc != 0) return rc;
                    }
                    same_shifts = true;
                }
            }

            id<MTLBuffer> b_mod_buf = w.a_mod;
            id<MTLBuffer> nu_buf = ctx->buf_mu;
            const int32_t *nu_host = mu;
            if (!same_shifts) {
                if (!ozaki_mtl_alloc_shared(ctx->dev, ctx->buf_B_mod, 1, {s, n_pad, k_pad}, workspace)) {
                    return -2;
                }
                b_mod_buf = ctx->buf_B_mod;
                nu_buf = ctx->buf_nu;
                nu_host = static_cast<const int32_t *>(ctx->buf_nu.contents);
            }

            if (!gpu_encode) {
                encode_cpu_padded(N, K, n_pad, k_pad, layout.a_vec_stride, layout.a_elem_stride,
                                  A_host, mu, &table, static_cast<int8_t *>(w.a_mod.contents));
                if (!same_shifts) {
                    encode_cpu_padded(N, K, n_pad, k_pad, layout.a_vec_stride, layout.a_elem_stride,
                                      A_host, nu_host, &table, static_cast<int8_t *>(ctx->buf_B_mod.contents));
                }
            }

            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (!cb) return -3;
            reset_crt_out_nf(ctx);
            bool crt_nf_tracked = false;
            const bool enc_ok =
                (!gpu_encode ||
                 (encode_operand_gpu(
                      ctx, cb, true, N, K, n_pad, k_pad, s,
                      A.buf, A.byte_offset, layout.a_vec_stride, layout.a_elem_stride,
                      ctx->buf_mu, 0, w.a_mod) &&
                  (same_shifts ||
                   encode_operand_gpu(
                       ctx, cb, false, N, K, n_pad, k_pad, s,
                       A.buf, A.byte_offset, layout.a_vec_stride, layout.a_elem_stride,
                       ctx->buf_nu, 0, ctx->buf_B_mod)))) &&
                encode_safe_k_blocks(
                    ctx, tile, cb, s, k_block, w.a_mod, b_mod_buf,
                    w.c_rem, ctx->buf_moduli, gp, nil,
                    use_upper ? ProductMode::Upper : ProductMode::Lower) &&
                 (use_upper
                     ? encode_crt_epilogue_upper_gpu(
                           ctx, cb, w, C.buf, C.byte_offset, crt_params, ep,
                           ctx->buf_mu, nu_buf, nil, &crt_nf_tracked)
                     : encode_crt_epilogue_lower_gpu(
                           ctx, cb, w, C.buf, C.byte_offset, crt_params, ep,
                           ctx->buf_mu, nu_buf, nil, &crt_nf_tracked));
            if (!enc_ok) return -3;

            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -3;

            if (out_c_nonfinite) {
                *out_c_nonfinite = (!crt_nf_tracked) || read_crt_out_nf(ctx);
            }
        }
    }

    if (out_info) {
        out_info->profile.native_total_ms = (double)(ozaki_mtl_now_ns() - start) * 1e-6;
        out_info->profile.stage_counters_available = ctx->stage_counters_available;
        out_info->profile.effective_k_block = k_block;
        out_info->profile.k_block_count = 1 + (k_pad - 1) / k_block;
        out_info->profile.actual_scale_backend = scaled_gpu ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
        out_info->profile.actual_encode_backend = ro.prof_opt.encode_backend;
        out_info->profile.actual_crt_backend = OZAKI_METAL_GPU;
        out_info->profile.actual_crt_mode = OZAKI_CRT_LIMB16;
        out_info->profile.panel_rows = N;
        out_info->profile.panel_count = 1;
        out_info->profile.slot_count = 1;
        out_info->profile.tile_m = tile.sm;
        out_info->profile.tile_n = tile.sn;
        out_info->profile.tile_simdgroups = tile.nsg;
        out_info->profile.workspace_bytes = workspace;
        out_info->profile.workspace_reserved_bytes = reserved_workspace(ctx);
        out_info->profile.fast_host_vectors = scaling_stats.fast_host_vectors;
        out_info->actual_backend = OZAKI_BACKEND_METAL;
        out_info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
        out_info->actual_s = s;
    }
    return 0;
}

int ozaki_metal_dsyrk_buffers_sync(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans,
    int N, int K,
    double alpha, ozaki_metal_buf_view A,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info,
    bool c_known_finite,
    bool *out_c_nonfinite) {
    if (!ctx) {
        if (out_c_nonfinite) *out_c_nonfinite = true;
        init_gemm_info(out_info);
        return -1;
    }
    std::lock_guard<std::mutex> lock(ctx->mutex);
    return dsyrk_buffers_locked(ctx, order, trans, N, K, alpha, A, beta, C,
                                options, out_info, nullptr, c_known_finite, out_c_nonfinite);
}

int OzakiMetalL21Lease::update_rr(
    int r, int k, ozaki_metal_buf_view A, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    bool c_known_finite, bool *out_c_nonfinite) {
    if (!lock_.owns_lock()) {
        return ozaki_metal_dsyrk_buffers_sync(
            ctx_, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, r, k,
            -1.0, A, 1.0, C, options, nullptr, c_known_finite, out_c_nonfinite);
    }
    std::unique_lock<std::mutex> lock(std::move(lock_));
    return dsyrk_buffers_locked(ctx_, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, r, k,
                                -1.0, A, 1.0, C, options, nullptr, &encoding_,
                                c_known_finite, out_c_nonfinite);
}
