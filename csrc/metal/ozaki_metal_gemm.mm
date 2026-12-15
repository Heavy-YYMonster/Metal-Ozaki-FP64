#include "ozaki_metal_gemm_encode.h"
#include "ozaki_metal_gemm_profile.h"

using namespace ozaki::gemm;

bool ozaki::gemm::init_shape(const ozaki_metal_ctx_t *ctx, int M, int N, int K, int batch,
                       const GemmExecution &opt, GemmShape &g) {
    if (M <= 0 || N <= 0 || K <= 0 || batch <= 0 ||
        opt.schedule < OZAKI_METAL_FULL_MATRIX || opt.schedule > OZAKI_METAL_DOUBLE_BUFFER ||
        opt.collect_timeline < OZAKI_METAL_TIMELINE_OFF ||
        opt.collect_timeline > OZAKI_METAL_TIMELINE_FUSED) return false;
    if (opt.schedule != OZAKI_METAL_FULL_MATRIX && opt.panel_rows <= 0) return false;
    const int rows = opt.schedule == OZAKI_METAL_FULL_MATRIX ? M : std::min(M, opt.panel_rows);
    const int panels = 1 + (M - 1) / rows;
    const int slots = opt.schedule == OZAKI_METAL_DOUBLE_BUFFER ? std::min(panels, 2) : 1;
    const ActiveTile &tile = ctx->tile;
    g = {M, N, K, batch, tile.sm, tile.sn, tile.nsg, ozaki_mtl_round_up_i(N, tile.sn), ozaki_mtl_round_up_i(K, 32),
         resolve_safe_k_block(ctx, opt.k_block_size), rows, ozaki_mtl_round_up_i(rows, tile.sm),
         panels, slots, tile};
    if (g.n_pad <= 0 || g.k_pad <= 0 || g.panel_rows_pad <= 0) return false;
    return (int64_t)g.panel_rows_pad * (int64_t)g.k_pad <= INT32_MAX &&
           (int64_t)g.n_pad * (int64_t)g.k_pad <= INT32_MAX;
}

void ozaki::gemm::init_gemm_info(ozaki_metal_gemm_info_t *info) {
    if (!info) return;
    ozaki_metal_stage_event_t *events = info->profile.events;
    const size_t capacity = info->profile.event_capacity;
    *info = {};
    info->profile.events = events;
    info->profile.event_capacity = capacity;
    info->profile.actual_scale_backend = -1;
    info->profile.actual_encode_backend = -1;
    info->profile.actual_crt_backend = -1;
    info->profile.actual_crt_mode = -1;
}

void ozaki_metal_gemm_options_init(ozaki_metal_gemm_options_t *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->s                    = 16;
    opts->scale_mode           = OZAKI_SCALE_FAST;
    opts->crt_mode             = OZAKI_CRT_LIMB16;
    opts->backend              = OZAKI_BACKEND_AUTO;
    opts->cpu_fallback_backend = OZAKI_BACKEND_AUTO; /* 0 => OZAKI_AUTO_FALLBACK_CPU / Option A */
    opts->schedule             = OZAKI_METAL_FULL_MATRIX;
    opts->panel_rows           = 0;
    opts->scale_backend        = OZAKI_METAL_GPU;
    opts->encode_backend       = OZAKI_METAL_GPU;
    opts->k_block_size         = 0;
    opts->tile_swizzle_log2    = 0;
    opts->collect_timeline     = OZAKI_METAL_TIMELINE_OFF;
    opts->auto_min_flops       = 0;
}

/* A valid explicit setting overrides the context's automatic scheduling. */
int ozaki_metal_panel_tiled_override(void) {
    const char *value = getenv("OZAKI_METAL_PANEL_TILED");
    if (!value || !*value) return -1;
    if (std::strcmp(value, "1") == 0 || strcasecmp(value, "on") == 0 ||
        strcasecmp(value, "true") == 0) return 1;
    if (std::strcmp(value, "0") == 0 || strcasecmp(value, "off") == 0 ||
        strcasecmp(value, "false") == 0) return 0;
    return -1;
}

void ozaki::gemm::apply_resource_gemm_schedule(
    ozaki_metal_ctx_t *ctx, int M, int N, int K, ResolvedGemmOptions &options) {
    auto &schedule = options.prof_opt;
    if (schedule.schedule != OZAKI_METAL_FULL_MATRIX || schedule.panel_rows != 0) return;

    const auto profile = ozaki_metal_resource_profile(ctx);
    const int requested = ozaki_metal_panel_tiled_override();
    const bool automatic = profile != OZAKI_RESOURCE_PROFILE_PERFORMANCE && M >= 4096 && K >= 4096;
    if (requested == 0 || (requested < 0 && !automatic)) return;

    const int max_rows = profile == OZAKI_RESOURCE_PROFILE_BACKGROUND ? 1024 : 2048;
    int rows = max_rows;
    if (N > 0 && K > 0) {
        /* Size panels by their modular GEMM work. Keep at least 512 rows to
         * amortize command-buffer overhead and retain enough tiles to fill
         * the GPU. Skinny outputs can still use up to max_rows. */
        constexpr uint64_t reference_edge = 8192;
        const uint64_t target = (uint64_t)max_rows * reference_edge * reference_edge;
        rows = (int)std::min<uint64_t>((uint64_t)max_rows, target / ((uint64_t)N * (uint64_t)K));
        rows = std::max(512, (rows / 128) * 128);
    }
    if (M > rows) {
        schedule.schedule = OZAKI_METAL_SERIAL_PANELS;
        schedule.panel_rows = rows;
    }
}

bool ozaki::gemm::resolve_gemm_options(
    const ozaki_metal_gemm_options_t *options, ResolvedGemmOptions &out) {
    ozaki_metal_gemm_options_t opt;
    if (options) opt = *options;
    else ozaki_metal_gemm_options_init(&opt);
    if (opt.schedule < OZAKI_METAL_FULL_MATRIX || opt.schedule > OZAKI_METAL_DOUBLE_BUFFER ||
        opt.panel_rows < 0 || (opt.schedule != OZAKI_METAL_FULL_MATRIX && !opt.panel_rows) ||
        (opt.scale_backend != OZAKI_METAL_CPU && opt.scale_backend != OZAKI_METAL_GPU) ||
        (opt.encode_backend != OZAKI_METAL_CPU && opt.encode_backend != OZAKI_METAL_GPU) ||
        opt.k_block_size < 0 || !out.resolve(opt)) return false;

    out.s = opt.s ? opt.s : 16;
    out.prof_opt = {opt.schedule, opt.panel_rows, opt.scale_backend,
                    opt.encode_backend, opt.k_block_size, opt.collect_timeline};
    return true;
}

namespace {

// One binding owns the Metal view for the duration of a call. A missing
// full view allows panel staging. Only full staged inputs need an upload.
template<typename T>
struct MatrixBinding : ozaki_metal_strided_view {
    T *host;
    size_t bytes;
    bool staged = false;

    MatrixBinding(T *data, size_t span, uint32_t vec, uint32_t elem)
        : ozaki_metal_strided_view{nil, 0, vec, elem}, host(data), bytes(span) {}

    void borrow(id<MTLDevice> dev, id<MTLBuffer> caller, size_t offset,
                bool wrap, bool planned, id<MTLBuffer> mapped) {
        if (caller) {
            buf = caller;
            byte_offset = offset;
        } else if (wrap) {
            buf = planned ? mapped : ozaki_mtl_wrap_nocopy_buffer(dev, host, bytes);
        }
    }

    bool stage(id<MTLDevice> dev, id<MTLBuffer> __strong &slot,
               int count, int width, bool contiguous, uint64_t &bytes_used) {
        if (!alloc_stage_shared_buf(dev, slot, sizeof(double), {count, width}, bytes_used)) return false;
        buf = slot;
        staged = true;
        vec_stride = contiguous ? width : 1;
        elem_stride = contiguous ? 1 : count;
        return true;
    }

    void upload(int outer, int inner, int ld) const {
        if (staged) ozaki::pack_strided_to_tight(host, outer, inner, ld, static_cast<double *>(buf.contents));
    }

    const double *source() const { return staged ? static_cast<const double *>(buf.contents) : host; }
    size_t offset(int first) const { return byte_offset + size_t(first) * vec_stride * sizeof(double); }
};

struct DirectChunk {
    id<MTLBuffer> buf;
    size_t offset;
    uint32_t first, count;
};

// A splits by rows. B splits by 128-wide K blocks. The final view ends at
// the exact caller span so padded leading dimensions never overrun storage.
static bool split_nocopy(id<MTLDevice> dev, const MatrixBinding<const double> &x,
                         int count, uint32_t stride, int alignment,
                         std::initializer_list<int> sizes, std::vector<DirectChunk> &out) {
    if (!x.buf || x.staged || x.byte_offset) return false;
    std::vector<DirectChunk> pieces;
    pieces.reserve(sizes.size());
    int first = 0;
    for (int n : sizes) {
        const bool last = pieces.size() + 1 == sizes.size();
        if (n <= 0 || n > count - first || (first + n == count) != last ||
            (!last && n % alignment)) return false;
        const size_t off = size_t(first) * stride * sizeof(double);
        if (off > x.bytes) return false;
        const size_t len = last ? x.bytes - off : size_t(n) * stride * sizeof(double);
        if (len > x.bytes - off) return false;
        auto *start = reinterpret_cast<const unsigned char *>(x.host) + off;
        auto buf = ozaki_mtl_wrap_nocopy_buffer(dev, start, len);
        if (!buf) return false;
        pieces.push_back({buf, 0, uint32_t(first), uint32_t(n)});
        first += n;
    }
    out = std::move(pieces);
    return true;
}

// The concurrent path has at most seven A submissions, one GEMM and a CRT.
// Always drain submitted work before releasing the NoCopy chunk views.
class PipelineCommands {
    struct Entry { SubmittedCommand cmd; PanelSlice panel; };
    Entry pending[9]{};
    size_t count = 0;
    ProfileRecorder &rec;

public:
    explicit PipelineCommands(ProfileRecorder &profile) : rec(profile) {}
    ~PipelineCommands() {
        for (size_t i = 0; i < count; ++i) [pending[i].cmd.cb waitUntilCompleted];
    }

    bool submit(id<MTLCommandBuffer> cb, ozaki_metal_stage_t stage, PanelSlice panel) {
        if (count == std::size(pending)) return false;
        const uint64_t submit = rec.clock();
        pending[count++] = {{cb, stage, submit, submit}, panel};
        [cb commit];
        return true;
    }

    bool finish() {
        bool ok = true;
        for (size_t i = 0; i < count; ++i) {
            const Entry &entry = pending[i];
            [entry.cmd.cb waitUntilCompleted];
            if (entry.cmd.cb.status != MTLCommandBufferStatusCompleted) ok = false;
            else if (entry.cmd.submit) rec.gpu(entry.cmd, entry.panel, ozaki_mtl_now_ns());
        }
        count = 0;
        return ok;
    }
};

struct PanelOutput {
    id<MTLBuffer> buf;
    size_t offset;
    bool fast;
    ozaki_mtl_crt_epilogue_t ep{};
};

struct GemmRun {
    ozaki_metal_ctx_t *ctx;
    const BlasLayout &layout;
    GemmShape &g;
    const ResolvedGemmOptions &ro;
    const ozaki_moduli_table_t &table;
    const ozaki_alpha_decomp_t &alpha;
    double beta;
    const ozaki_metal_prepared_b_t *prepared;
    ProfileRecorder &rec;
    MatrixBinding<const double> a, b;
    MatrixBinding<double> c;
    bool want_gpu_scale, budgeted;
    bool *out_c_nonfinite;
    bool checked_c;
    const uint64_t limit;

    const int M = g.m, N = g.n, K = g.k, s = table.s;
    const int scale_n = prepared ? 1 : N;
    const bool gpu_encode = ro.prof_opt.encode_backend == OZAKI_METAL_GPU;
    const bool split_stages = ro.prof_opt.collect_timeline == OZAKI_METAL_TIMELINE_STAGES;
    const PanelSlice all{-1, -1, 0, M, 0};
    uint64_t workspace = 0;
    int32_t *mu = nullptr, *nu = nullptr;
    int32_t dummy_nu = 0;
    ozaki_metal_scaling_stats stats{};
    bool checked_ab = false, check_c = false, scaled_gpu = false, complete = false;

    id<MTLBuffer> b_planes() const { return prepared ? prepared->buf_B_mod : ctx->buf_B_mod; }
    id<MTLBuffer> nu_buffer() const { return prepared ? prepared->buf_nu : nil; }

    ozaki_metal_strided_view scale_b() const {
        if (prepared) return {ctx->buf_dummy_zero_f64, 0, 0, 0};
        return b;
    }

    bool finite_inputs() {
        if (!checked_ab && (!ozaki::all_finite_strided(M, K, a.host, layout.a_vec_stride, layout.a_elem_stride) ||
                (!prepared && !ozaki::all_finite_strided(N, K, b.host, layout.b_vec_stride, layout.b_elem_stride))))
            return false;
        if (!checked_c && !ozaki::all_finite_strided(M, N, c.host, layout.c_row_stride, layout.c_col_stride))
            return false;
        checked_ab = checked_c = true;
        return true;
    }

    int bind(const PreboundMetalViews &views, const ozaki::BudgetedPrewrappedNoCopy &mapped) {
        const auto dev = ctx->dev;
        const bool upload = gpu_encode || want_gpu_scale;
        c.borrow(dev, views.buf_c, views.offset_c, true, mapped.active, mapped.buf_c);
        b.borrow(dev, views.buf_b, views.offset_b, !prepared && upload, mapped.active, mapped.buf_b);
        a.borrow(dev, views.buf_a, views.offset_a, upload, mapped.active, mapped.buf_a);

        // Prepared B stays resident, so even a tall, narrow A may need panels.
        if (!budgeted && limit < UINT64_MAX) {
            auto opt = ro.prof_opt;
            while (!standard_workspace_fits(ctx, layout, g, beta, ro, prepared,
                                            a.buf, b.buf, c.buf, want_gpu_scale, limit)) {
                if (!prepared || g.panel_rows <= g.tile_m || opt.schedule == OZAKI_METAL_DOUBLE_BUFFER ||
                    ozaki_metal_panel_tiled_override() == 0) return -2;
                opt.schedule = OZAKI_METAL_SERIAL_PANELS;
                opt.panel_rows = std::max(g.tile_m, g.panel_rows / 2);
                if (!init_shape(ctx, M, N, K, s, opt, g)) return -2;
            }
        }
        if (!ozaki_mtl_alloc_shared(dev, ctx->buf_mu, sizeof(int32_t), {M}, workspace) ||
            (!prepared && (!ozaki_mtl_alloc_shared(dev, ctx->buf_nu, sizeof(int32_t), {N}, workspace) ||
                          !ozaki_mtl_alloc_shared(dev, ctx->buf_B_mod, 1, {s, g.n_pad, g.k_pad}, workspace))) ||
            !ozaki_mtl_alloc_shared(dev, ctx->buf_moduli, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}, workspace))
            return -2;

        // When beta is zero C is write-only. Otherwise a full staged view
        // permits preflight before any output panel can be committed.
        // Two fallback slots may exceed the full staging buffer we budgeted.
        const bool two_slots = limit < UINT64_MAX && g.slot_count == 2;
        if (!c.buf && beta != 0 && !c.stage(dev, ctx->buf_C_f64, M, N, layout.c_row_major, workspace)
            && two_slots) return -2;
        for (int i = 0; i < g.slot_count; ++i) {
            auto &w = ctx->panels[i];
            if (!ozaki_mtl_alloc_shared(dev, w.a_mod, 1, {s, g.panel_rows_pad, g.k_pad}, workspace) ||
                !ozaki_mtl_alloc_shared(dev, w.c_rem, 1, {s, g.panel_rows, N}, workspace) ||
                (!c.buf && !alloc_stage_shared_buf(dev, w.c_f64, sizeof(double), {g.panel_rows, N}, workspace)))
                return -2;
        }
        if (!prepared && upload && !b.buf &&
            !b.stage(dev, ctx->buf_B_f64, N, K, layout.b_k_contig, workspace) && gpu_encode) return -2;
        if (!a.buf && ((want_gpu_scale && (prepared || b.buf)) || (gpu_encode && g.panel_count == 1)) &&
            !a.stage(dev, ctx->buf_scale_A, M, K, layout.a_k_contig, workspace) && two_slots) return -2;
        if (gpu_encode && !a.buf) {
            for (int i = 0; i < g.slot_count; ++i) {
                if (!alloc_stage_shared_buf(dev, ctx->panels[i].a_f64, sizeof(double), {g.panel_rows, K}, workspace))
                    return -2;
            }
        }
        if (workspace > limit) return -2;
        mu = static_cast<int32_t *>(ctx->buf_mu.contents);
        nu = prepared ? &dummy_nu : static_cast<int32_t *>(ctx->buf_nu.contents);
        check_c = !checked_c && c.buf && (!prepared || ctx->pso_check_finite_lower);
        return 0;
    }

    ozaki_mtl_gemm_params_t product_params(const PanelSlice &p) const {
        auto gp = g.params(p);
        gp.swizzle_log2 = resolve_effective_swizzle(ctx, ro.tile_swizzle_log2, ro.has_explicit_swizzle,
                                                    p.rows, N, g.tile_m, g.tile_n);
        return gp;
    }

    PanelOutput output(const PanelSlice &p) const {
        const uint32_t rows = c.buf ? c.vec_stride : (layout.c_row_major ? N : 1);
        const uint32_t cols = c.buf ? c.elem_stride : (layout.c_row_major ? 1 : p.rows);
        PanelOutput dst{c.buf ? c.buf : ctx->panels[p.slot].c_f64, c.buf ? c.offset(p.row_begin) : 0,
                        alpha.kind == OZAKI_ALPHA_ONE && beta == 0 && rows == uint32_t(N) && cols == 1};
        if (!dst.fast) ozaki_mtl_fill_crt_epilogue(alpha, beta, rows, cols, dst.ep);
        return dst;
    }

    bool reconstruct(id<MTLCommandBuffer> cb, const PanelSlice &p, const PanelOutput &dst,
                     const ozaki_mtl_crt_params_t &params, id<MTLBuffer> status, bool *tracked) const {
        auto &w = ctx->panels[p.slot];
        if (dst.fast)
            return encode_crt_fast_gpu(ctx, cb, w, dst.buf, dst.offset, p, params, status, nu_buffer());
        return encode_crt_epilogue_gpu(ctx, cb, w, dst.buf, dst.offset, p, params, dst.ep,
                                       status, nu_buffer(), nil, prepared ? nullptr : tracked);
    }

    void unpack(const PanelSlice &p) const {
        if (c.buf) return;
        const uint64_t t = rec.clock();
        ozaki::unpack_tight_to_subtile(static_cast<const double *>(ctx->panels[p.slot].c_f64.contents),
            c.host, p.row_begin, 0, p.rows, N, layout.c_row_stride, layout.c_col_stride, layout.c_row_major);
        rec.host(OZAKI_METAL_STAGE_OUTPUT, p, t);
    }

    // A near-integer floor can require recomputing shifts on the CPU.
    // Keep those corrected shifts and replay the panel without rescaling.
    enum class Output { ShiftsOnly, Untracked, Tracked };

    int resolve(int rc, bool verified_c, Output output) {
        if (budgeted) ozaki_metal_scaling_trim(ctx->scaling);
        if (stats.active_bytes > UINT64_MAX - workspace) return -2;
        workspace += stats.active_bytes;
        if (rc == OZAKI_METAL_SCALING_NONFINITE) return kMetalBlasNonFinite;
        if (rc == OZAKI_METAL_SCALING_ERROR) return rc;
        if (rc == OZAKI_METAL_SCALING_FALLBACK) return 0;
        scaled_gpu = checked_ab = true;
        checked_c |= verified_c;
        if (output != Output::ShiftsOnly && rc == OZAKI_METAL_SCALING_OK) {
            unpack(g.panel(0));
            complete = true;
            if (out_c_nonfinite) *out_c_nonfinite = output == Output::Untracked || read_crt_out_nf(ctx);
        }
        return 0;
    }

    // Overlap fused A with the CPU reduction of B. Above 4096^3 on
    // Apple10, encode the remaining five A and B chunks concurrently.
    int pipelined() {
        const auto p = g.panel(0);
        auto &w = ctx->panels[0];
        const bool direct_b = b.elem_stride == 1 && !(b.vec_stride & 1) && !(b.byte_offset & 15);
        const bool cpu_b = !direct_b && b.vec_stride == 1 && b.elem_stride >= uint32_t(N);
        const bool overlap = ctx->supports_apple10 && cpu_b && !a.staged && !b.staged &&
            ctx->pso_fused_scale_encode_direct_128.maxTotalThreadsPerThreadgroup >= 128 &&
            ctx->pso_encode_trans_vec4_128_kchunk.maxTotalThreadsPerThreadgroup >= 256 &&
            M >= 4096 && K >= 4096 && N >= 2048 && __uint128_t(M) * N * K > (uint64_t(1) << 36);

        std::vector<DirectChunk> rows, depth;
        auto split_a = [&](std::initializer_list<int> sizes) {
            return split_nocopy(ctx->dev, a, M, a.vec_stride, 1, sizes, rows);
        };
        // Select the threadgroup width before computing scale error margins.
        const bool concurrent = overlap &&
            split_a({512, 1024, 512, 768, 768, 384, M - 3968}) &&
            split_nocopy(ctx->dev, b, K, b.elem_stride, 128, {512, 1024, 1280, 1024, K - 3840}, depth);
        if (!concurrent) rows.clear();

        ozaki_metal_fast_scale_plan plan{};
        ozaki_mtl_fused_se_params_t fused_a{}, fused_b{};
        id<MTLBuffer> scan_a = nil, scan_b = nil;
        const int prep = ozaki_metal_prepare_fused_plan(
            ctx->scaling, M, N, K, p.rows_pad, g.n_pad, g.k_pad, s,
            a.vec_stride, b.vec_stride, b.elem_stride, b.byte_offset, cpu_b, direct_b, &table,
            &plan, &fused_a, direct_b ? &fused_b : nullptr, &scan_a,
            direct_b ? &scan_b : nullptr, concurrent ? 128u : 256u);
        if (prep != OZAKI_METAL_SCALING_OK) return 0;

        fused_a.pad0 = fused_b.pad0 = standard_moduli_tag(s, table.m);
        const auto gp = product_params(p);
        ozaki_mtl_crt_params_t params{};
        ozaki_mtl_fill_crt_params(&table, p.rows, N, &params);
        const auto dst = output(p);
        if (!concurrent) {
            const bool split = M >= 2048
                ? split_a({512, 1024, M - 1536}) || split_a({M / 2, M - M / 2})
                : split_a({256, M - 256});
            if (!split) rows.push_back({a.buf, a.byte_offset, 0, uint32_t(M)});
        }

        PipelineCommands commands(rec);
        const size_t prefix = concurrent ? 2 : rows.size();
        for (size_t i = 0; i < prefix; ++i) {
            const auto &chunk = rows[i];
            auto fc = fused_a;
            fc.rows = chunk.count;
            fc.row_offset = chunk.first;
            const uint32_t padded = i + 1 == rows.size() ? p.rows_pad - chunk.first : chunk.count;
            auto cb = [ctx->queue commandBuffer];
            if (!cb || !encode_fused_scale_direct_cb(ctx, cb, chunk.buf, chunk.offset, ctx->buf_mu,
                    scan_a, w.a_mod, plan.status_flag, fc, padded, concurrent) ||
                !commands.submit(cb, OZAKI_METAL_STAGE_GPU_PANEL,
                    {p.index, p.slot, int(chunk.first), int(chunk.count), int(padded)})) return -3;
        }

        uint32_t host_vectors = 0;
        if (cpu_b) {
            const int rc = cpu_neon_scale_cols_rowstrip(K, N, b.source(), b.elem_stride, plan.log2_budget,
                ctx->cpu_scale_sum_scratch, ctx->cpu_scale_max_scratch, nu, &host_vectors);
            if (rc == 1) return kMetalBlasNonFinite;
            if (rc < 0) return rc;
            workspace += (ctx->cpu_scale_sum_scratch.size() + ctx->cpu_scale_max_scratch.size()) * sizeof(double);
        }

        for (size_t i = 0; i < depth.size(); ++i) {
            const auto &x = rows[prefix + i], &y = depth[i];
            const bool last = i + 1 == depth.size();
            auto fc = fused_a;
            fc.rows = x.count;
            fc.row_offset = x.first;
            const uint32_t padded = last ? p.rows_pad - x.first : x.count;
            const ozaki_mtl_encode_kchunk_params_t kp{
                N, K, g.n_pad, g.k_pad, s, fused_a.pad0, b.vec_stride, b.elem_stride, y.first, y.count
            };
            const NSUInteger grid = last ? (g.k_pad - y.first + 127) / 128 : y.count / 128;
            auto cb = [ctx->queue commandBuffer];
            auto enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) return -3;
            const bool encoded = encode_fused_scale_direct_enc(ctx, enc, ctx->pso_fused_scale_encode_direct_128,
                    128, x.buf, x.offset, ctx->buf_mu, scan_a, w.a_mod, plan.status_flag, fc, padded) &&
                encode_trans_vec4_128_kchunk_enc(ctx, enc, y.buf, ctx->buf_nu, ctx->buf_B_mod, kp, grid);
            [enc endEncoding];
            if (!encoded || !commands.submit(cb, OZAKI_METAL_STAGE_GPU_PANEL,
                    {p.index, p.slot, int(x.first), int(x.count), int(padded)})) return -3;
        }

        // The ordinary path encodes B and performs GEMM in one command.
        // The overlapping path has already encoded B, leaving GEMM alone.
        auto product = [ctx->queue commandBuffer];
        if (!product) return -3;
        if (!concurrent) {
            if (direct_b) {
                if (!encode_fused_scale_direct_cb(ctx, product, b.buf, b.byte_offset, ctx->buf_nu, scan_b,
                        ctx->buf_B_mod, plan.status_flag, fused_b, g.n_pad)) return -3;
            } else {
                if (!cpu_b && ozaki_metal_encode_fast_b_only_cb(ctx->scaling, product, plan, b, ctx->buf_nu)
                                  != OZAKI_METAL_SCALING_OK) return -3;
                if (!encode_operand_gpu(ctx, product, false, N, K, g.n_pad, g.k_pad, s, b.buf, b.byte_offset,
                        b.vec_stride, b.elem_stride, ctx->buf_nu, 0, ctx->buf_B_mod, plan.status_flag)) return -3;
            }
        }
        if (!encode_safe_k_blocks(ctx, g.tile, product, s, g.k_block, w.a_mod, ctx->buf_B_mod,
                                    w.c_rem, ctx->buf_moduli, gp, plan.status_flag) ||
            !commands.submit(product, concurrent ? OZAKI_METAL_STAGE_GEMM_MOD_U8 : OZAKI_METAL_STAGE_GPU_PANEL, p))
            return -3;
        auto crt = [ctx->queue commandBuffer];
        if (!crt || !reconstruct(crt, p, dst, params, plan.status_flag, nullptr) ||
            !commands.submit(crt, OZAKI_METAL_STAGE_CRT, p) || !commands.finish()) return -3;

        const int rc = ozaki_metal_resolve_fast_shifts_partial(ctx->scaling, plan, a.source(), b.source(),
            cpu_b, mu, nu, &stats);
        stats.fast_host_vectors += host_vectors;
        return resolve(rc, false, Output::Untracked);
    }

    int single_command(const PreboundMetalViews *views, OzakiMetalL21Encoding *lease, bool lease_b) {
        const auto p = g.panel(0);
        auto &w = ctx->panels[0];
        ozaki_metal_fast_scale_plan fast_plan{};
        ozaki_mtl_fused_se_params_t fused_a{};
        id<MTLBuffer> a_scan_buf = nil;
        bool fuse_prepared_a = false;
        if (prepared && can_fuse_a()) {
            fuse_prepared_a = ozaki_metal_prepare_fused_plan(
                ctx->scaling, M, N, K, p.rows_pad, g.n_pad, g.k_pad, s,
                a.vec_stride, 1, 1, 0, true, false, &table, &fast_plan,
                &fused_a, nullptr, &a_scan_buf, nullptr, 256) == OZAKI_METAL_SCALING_OK;
            if (fuse_prepared_a) fused_a.pad0 = standard_moduli_tag(s, table.m);
        }
        if (prepared && !fuse_prepared_a && !ensure_dummy_scale_bufs(ctx)) return 0;
        const auto b_view = scale_b();
        const auto gp = product_params(p);
        ozaki_mtl_crt_params_t crt_params{};
        ozaki_mtl_fill_crt_params(&table, p.rows, N, &crt_params);
        const auto dst = output(p);
        const bool separate_c_check = check_c && (prepared || (c.elem_stride == 1 && ctx->pso_check_finite_vec4));
        reset_crt_out_nf(ctx);
        bool tracked = false;
        PanelCommands queue(ctx, rec);
        ozaki_metal_accu_scale_plan accu_plan{};
        int enc_scale_rc = OZAKI_METAL_SCALING_FALLBACK;
        const bool submitted = queue.submit(p, OZAKI_METAL_STAGE_GPU_PANEL, [&](id<MTLCommandBuffer> cb) {
            id<MTLBuffer> status_flag = nil;
            if (fuse_prepared_a) {
                status_flag = fast_plan.status_flag;
                enc_scale_rc = OZAKI_METAL_SCALING_OK;
                if (!encode_fused_scale_direct_cb(ctx, cb, a.buf, a.byte_offset, ctx->buf_mu, a_scan_buf,
                                                  w.a_mod, status_flag, fused_a, p.rows_pad)) return false;
            } else if (ro.scale_mode == OZAKI_SCALE_ACCU) {
                enc_scale_rc = ozaki_metal_encode_accu_scale_single_cb(
                    ctx->scaling, cb, g.tile.pso_raw_block,
                    g.tile_m, g.tile_n, g.tile_nsg, ctx->max_safe_k_block,
                    M, N, K, a, b_view, check_c && !separate_c_check ? &c : nullptr,
                    &table, ctx->buf_mu, ctx->buf_nu, &accu_plan, limit - workspace);
                if (enc_scale_rc != OZAKI_METAL_SCALING_OK) return false;
                status_flag = accu_plan.status_flag;
            } else {
                enc_scale_rc = ozaki_metal_encode_fast_shifts_cb(
                    ctx->scaling, cb, M, scale_n, K, a, b_view, check_c && !separate_c_check ? &c : nullptr,
                    &table, ctx->buf_mu, prepared ? ctx->buf_dummy_nu : ctx->buf_nu, &fast_plan);
                if (enc_scale_rc != OZAKI_METAL_SCALING_OK) return false;
                status_flag = fast_plan.status_flag;
            }
            if (separate_c_check && !encode_check_finite_matrix_gpu(
                    ctx, cb, dst.buf, dst.offset, M, N, 0, dst.ep, status_flag)) return false;
            if (prepared) {
                if (!fuse_prepared_a && !encode_operand_gpu(
                        ctx, cb, true, p.rows, K, p.rows_pad, g.k_pad, s,
                        a.buf, a.byte_offset, a.vec_stride, a.elem_stride, ctx->buf_mu, 0, w.a_mod,
                        status_flag)) return false;
            } else if (!encode_ab_concurrent_gpu(ctx, cb, N, K, g.n_pad, g.k_pad, s,
                           b.buf, b.byte_offset, b.vec_stride, b.elem_stride, ctx->buf_nu, 0, b_planes(),
                           p.rows, K, p.rows_pad, g.k_pad, a.buf, a.byte_offset, a.vec_stride, a.elem_stride,
                           ctx->buf_mu, 0, w.a_mod, status_flag)) return false;
            return encode_safe_k_blocks(ctx, g.tile, cb, s, g.k_block, w.a_mod, b_planes(),
                                        w.c_rem, ctx->buf_moduli, gp, status_flag) &&
                   reconstruct(cb, p, dst, crt_params, status_flag, &tracked);
        });
        if (!submitted) return enc_scale_rc == OZAKI_METAL_SCALING_FALLBACK ? 0 : -3;
        if (!queue.retire(p)) return -3;
        int rc;
        if (fuse_prepared_a) {
            rc = ozaki_metal_resolve_fast_shifts_partial(
                ctx->scaling, fast_plan, a.source(), nullptr, true, mu, nullptr, &stats);
        } else if (ro.scale_mode == OZAKI_SCALE_ACCU) {
            rc = ozaki_metal_resolve_accu_shifts_cb(ctx->scaling, ctx->queue, accu_plan, mu, nu, &stats);
        } else {
            rc = ozaki_metal_resolve_fast_shifts_cb(ctx->scaling, fast_plan, a, b_view, mu, nu, &stats);
        }
        const int result = resolve(rc, check_c, tracked ? Output::Tracked : Output::Untracked);
        if (result || !complete || !lease || !views || ro.scale_mode != OZAKI_SCALE_FAST) return result;
        const auto &src = lease_b ? b : a;
        if (src.buf == (lease_b ? views->buf_b : views->buf_a) &&
            src.byte_offset == (lease_b ? views->offset_b : views->offset_a)) {
            *lease = {src.buf, fast_plan.status_flag, src.byte_offset, src.vec_stride, src.elem_stride,
                      lease_b ? N : M, K, lease_b ? g.n_pad : p.rows_pad, g.k_pad, s,
                      g.tile_m, g.tile_n, g.tile_nsg, g.k_block, lease_b};
        }
        return 0;
    }

    bool can_fuse_a() const {
        return ctx->pso_fused_scale_encode_direct.maxTotalThreadsPerThreadgroup >= 256 &&
               a.elem_stride == 1 && !(a.vec_stride & 1) && !(a.byte_offset & 15) &&
               K <= 65536 && !(g.k_pad & 3);
    }

    int scale(const PreboundMetalViews *views, OzakiMetalL21Encoding *lease, bool lease_b) {
        const bool gpu = want_gpu_scale && a.buf && (prepared || b.buf);
        const bool single = gpu && !split_stages && gpu_encode && g.panel_count == 1 &&
            (checked_c || check_c) && (ro.scale_mode == OZAKI_SCALE_FAST ||
             (ro.scale_mode == OZAKI_SCALE_ACCU && g.tile.pso_raw_block && ctx->max_safe_k_block >= 32)) &&
            ctx->pso_encode_direct_vec4_guarded && ctx->pso_encode_trans_vec4_128_guarded &&
            g.tile.pso_mod_u8_guarded && ctx->pso_crt_limb16_fast_guarded && ctx->pso_crt_limb16_epilogue_guarded;

        if (single && !prepared && !budgeted && !views && ro.scale_mode == OZAKI_SCALE_FAST &&
            beta == 0 && M >= 1024 && N >= 1024 && K >= 1024 && can_fuse_a()) {
            if (int rc = pipelined()) return rc;
        }
        if (single && !scaled_gpu) {
            if (int rc = single_command(views, lease, lease_b)) return rc;
        }
        if (!scaled_gpu && gpu && (!prepared || ensure_dummy_scale_bufs(ctx))) {
            const bool verify_c = !prepared && check_c;
            const int rc = ozaki_metal_gpu_shifts_strided(
                ctx->scaling, ctx->queue, g.tile.pso_raw_block, g.tile_m, g.tile_n, g.tile_nsg,
                ctx->max_safe_k_block, M, scale_n, K, a, scale_b(), verify_c ? &c : nullptr,
                &table, ro.scale_mode, mu, nu, &stats, false, limit - workspace);
            if (int err = resolve(rc, verify_c, Output::ShiftsOnly)) return err;
        }
        if (!finite_inputs()) return kMetalBlasNonFinite;
        if (scaled_gpu) return 0;

        // Prepared B already owns its shifts. A zero dummy column keeps the
        // common scaling interface without reading or modifying the cache.
        const size_t bytes = ozaki_compute_shifts_workspace_bytes(M, scale_n, K, ro.scale_mode);
        if (bytes == SIZE_MAX || workspace > limit || bytes > limit - workspace) return -2;
        workspace += bytes;
        const double zero = 0;
        return ozaki_compute_shifts_strided_finite(M, scale_n, K, a.host, layout.a_vec_stride,
            layout.a_elem_stride, prepared ? &zero : b.host, prepared ? 0 : layout.b_elem_stride,
            prepared ? 0 : layout.b_vec_stride, &table, ro.scale_mode, mu, nu);
    }

    int run_panels() {
        if (!prepared && !gpu_encode) {
            const uint64_t t = rec.clock();
            encode_cpu_padded(N, K, g.n_pad, g.k_pad, layout.b_vec_stride, layout.b_elem_stride,
                              b.host, nu, &table, static_cast<int8_t *>(ctx->buf_B_mod.contents));
            rec.host(OZAKI_METAL_STAGE_ENCODE_B, all, t);
        }
        ozaki_mtl_crt_params_t crt_params{};
        ozaki_mtl_fill_crt_params(&table, g.panel_rows, N, &crt_params);
        reset_crt_out_nf(ctx);
        bool all_panels_nf_tracked = true;
        PanelCommands queue(ctx, rec);
        auto retire = [&](const PanelSlice &p) {
            if (!queue.retire(p)) return false;
            unpack(p);
            return true;
        };

        for (int i = 0; i < g.panel_count; ++i) {
            if (!split_stages && i >= g.slot_count && !retire(g.panel(i - g.slot_count))) return -3;
            const auto p = g.panel(i);
            auto &w = ctx->panels[p.slot];
            ozaki_metal_strided_view src = a;
            if (gpu_encode && !a.buf) {
                const uint64_t t = rec.clock();
                ozaki::pack_subtile_to_tight(a.host, p.row_begin, 0, p.rows, K, layout.a_vec_stride,
                    layout.a_elem_stride, layout.a_k_contig, static_cast<double *>(w.a_f64.contents));
                src = {w.a_f64, 0, layout.a_k_contig ? uint32_t(K) : 1u, layout.a_k_contig ? 1u : uint32_t(p.rows)};
                rec.host(OZAKI_METAL_STAGE_INPUT_COPY, p, t);
            } else if (gpu_encode) {
                src.byte_offset = a.offset(p.row_begin);
            } else {
                const uint64_t t = rec.clock();
                encode_cpu_padded(p.rows, K, p.rows_pad, g.k_pad, layout.a_vec_stride, layout.a_elem_stride,
                                  a.host + size_t(p.row_begin) * layout.a_vec_stride, mu + p.row_begin, &table,
                                  static_cast<int8_t *>(w.a_mod.contents));
                rec.host(OZAKI_METAL_STAGE_ENCODE_A, p, t);
            }
            if (!c.buf && beta != 0) {
                const uint64_t t = rec.clock();
                ozaki::pack_subtile_to_tight(c.host, p.row_begin, 0, p.rows, N, layout.c_row_stride,
                    layout.c_col_stride, layout.c_row_major, static_cast<double *>(w.c_f64.contents));
                rec.host(OZAKI_METAL_STAGE_INPUT_COPY, p, t);
            }

            const size_t mu_offset = size_t(p.row_begin) * sizeof(int32_t);
            auto encode_b = [&](id<MTLCommandBuffer> cb) {
                return encode_operand_gpu(ctx, cb, false, N, K, g.n_pad, g.k_pad, s, b.buf, b.byte_offset,
                                          b.vec_stride, b.elem_stride, ctx->buf_nu, 0, ctx->buf_B_mod);
            };
            auto encode_a = [&](id<MTLCommandBuffer> cb) {
                return encode_operand_gpu(ctx, cb, true, p.rows, K, p.rows_pad, g.k_pad, s, src.buf,
                                          src.byte_offset, src.vec_stride, src.elem_stride, ctx->buf_mu, mu_offset, w.a_mod);
            };
            auto gemm = [&](id<MTLCommandBuffer> cb) {
                return encode_safe_k_blocks(ctx, g.tile, cb, s, g.k_block, w.a_mod, b_planes(),
                                            w.c_rem, ctx->buf_moduli, product_params(p));
            };
            auto crt = [&](id<MTLCommandBuffer> cb) {
                crt_params.M = p.rows;
                bool tracked = false;
                const bool ok = reconstruct(cb, p, output(p), crt_params, nil, &tracked);
                all_panels_nf_tracked &= tracked;
                return ok;
            };

            const bool need_b = !prepared && gpu_encode && i == 0;
            if (split_stages) {
                if ((need_b && (!queue.submit(p, OZAKI_METAL_STAGE_ENCODE_B, encode_b) || !queue.retire(p))) ||
                    (gpu_encode && (!queue.submit(p, OZAKI_METAL_STAGE_ENCODE_A, encode_a) || !queue.retire(p))) ||
                    !queue.submit(p, OZAKI_METAL_STAGE_GEMM_MOD_U8, gemm) || !queue.retire(p) ||
                    !queue.submit(p, OZAKI_METAL_STAGE_CRT, crt) || !retire(p)) return -3;
                continue;
            }
            auto fused = [&](id<MTLCommandBuffer> cb) {
                if (need_b) {
                    if (!encode_ab_concurrent_gpu(ctx, cb, N, K, g.n_pad, g.k_pad, s, b.buf, b.byte_offset,
                            b.vec_stride, b.elem_stride, ctx->buf_nu, 0, ctx->buf_B_mod, p.rows, K,
                            p.rows_pad, g.k_pad, src.buf, src.byte_offset, src.vec_stride, src.elem_stride,
                            ctx->buf_mu, mu_offset, w.a_mod)) return false;
                } else if (gpu_encode && !encode_a(cb)) return false;
                return gemm(cb) && crt(cb);
            };
            if (!queue.submit(p, OZAKI_METAL_STAGE_GPU_PANEL, fused)) return -3;
        }
        if (!split_stages) {
            for (int i = g.panel_count - g.slot_count; i < g.panel_count; ++i)
                if (!retire(g.panel(i))) return -3;
        }
        if (out_c_nonfinite) *out_c_nonfinite = !all_panels_nf_tracked || read_crt_out_nf(ctx);
        return 0;
    }

    int run(int lda, int ldb, int ldc, const PreboundMetalViews *views,
            const ozaki::BudgetedPrewrappedNoCopy &mapped, uint64_t start,
            ozaki_metal_gemm_info_t *info, OzakiMetalL21Encoding *lease, bool lease_b) {
        if (!want_gpu_scale && !finite_inputs()) return kMetalBlasNonFinite;
        rec.host(OZAKI_METAL_STAGE_VALIDATE, all, start);

        const uint64_t allocation = rec.clock();
        const PreboundMetalViews unbound{};
        if (int rc = bind(views ? *views : unbound, mapped)) return rc;
        rec.host(OZAKI_METAL_STAGE_ALLOCATE, all, allocation);
        rec.shape(ctx, g);

        const uint64_t input = rec.clock();
        a.upload(layout.a_phys_outer, layout.a_phys_inner, lda);
        b.upload(layout.b_phys_outer, layout.b_phys_inner, ldb);
        if (beta != 0) c.upload(layout.c_phys_outer, layout.c_phys_inner, ldc);
        set_moduli(ctx->buf_moduli, s, table.m);
        rec.host(OZAKI_METAL_STAGE_INPUT_COPY, all, input);

        const uint64_t begin = rec.clock();
        if (int rc = scale(views, lease, lease_b)) return rc;
        rec.host(OZAKI_METAL_STAGE_SCALE, all, begin);
        if (!complete) {
            if (int rc = run_panels()) return rc;
        }
        if (c.staged) {
            const uint64_t t = rec.clock();
            ozaki::unpack_tight_to_strided(c.source(), layout.c_phys_outer, layout.c_phys_inner, c.host, ldc);
            rec.host(OZAKI_METAL_STAGE_OUTPUT, all, t);
        }
        if (info) {
            info->profile.actual_scale_backend = scaled_gpu ? OZAKI_METAL_GPU : OZAKI_METAL_CPU;
            info->profile.actual_encode_backend = ro.prof_opt.encode_backend;
            info->profile.actual_crt_backend = OZAKI_METAL_GPU;
            info->profile.actual_crt_mode = OZAKI_CRT_LIMB16;
            info->profile.fast_host_vectors = stats.fast_host_vectors;
            info->actual_backend = OZAKI_BACKEND_METAL;
            info->precision_semantics = OZAKI_PRECISION_EMULATED_INT8;
            info->actual_s = s;
            info->fell_back_nonfinite = 0;
            info->packed_a = a.staged || (gpu_encode && !a.buf);
            info->packed_b = b.staged;
            info->packed_c = c.staged || !c.buf;
            info->pad0 = 0;
        }
        return 0;
    }
};

} // namespace

// Caller holds the context lock. Nonfinite inputs return 1 before any output write.
int ozaki::gemm::run_metal_blas_gpu_locked(
    ozaki_metal_ctx_t *ctx,
    const BlasLayout &layout,
    int M, int N, int K,
    double alpha, const double *A_host, int lda, size_t a_span_bytes,
    const double *B_host, int ldb, size_t b_span_bytes,
    double beta, double *C_host, int ldc, size_t c_span_bytes,
    const ResolvedGemmOptions &ro,
    const PreboundMetalViews *prebound,
    uint64_t start_ns,
    ozaki_metal_gemm_info_t *out_info,
    OzakiMetalL21Encoding *l21_encoding,
    bool l21_is_b,
    bool c_known_finite,
    bool *out_c_nonfinite,
    uint64_t ws_budget_bytes,
    const ozaki_metal_prepared_b_t *pb) {
    bool budgeted_allow_gpu_scale = true;
    ozaki::BudgetedPrewrappedNoCopy prewrapped = {};
    if (!pb && ws_budget_bytes < UINT64_MAX && !prebound && !l21_encoding) {
        if (out_c_nonfinite) *out_c_nonfinite = true;
        if (!std::isfinite(alpha) || !std::isfinite(beta)) {
            return kMetalBlasNonFinite;
        }
        ozaki_alpha_decomp_t alpha_check = {};
        if (ozaki_decompose_alpha(alpha, &alpha_check) != 0) {
            return kMetalBlasNonFinite;
        }
        ozaki_moduli_table_t table_check = {};
        if (ozaki_init_moduli_table(ro.s, &table_check) != 0 || !valid_moduli_table(&table_check)) {
            return -1;
        }
        trim_large_standard_workspace_locked(ctx, 0);
#ifdef OZAKI_ENABLE_TEST_HOOKS
        test_record_live_real_workspace(ctx, reserved_workspace(ctx));
#endif

        const bool gpu_encode_plan = (ro.prof_opt.encode_backend == OZAKI_METAL_GPU);
        const bool want_sc_plan =
            (ro.prof_opt.scale_backend == OZAKI_METAL_GPU) && (ctx->scaling != nullptr);

        @autoreleasepool {
            prewrapped.active = true;
            if (gpu_encode_plan || want_sc_plan) {
                prewrapped.buf_a = wrap_nocopy_for_budget(ctx->dev, A_host, a_span_bytes);
                prewrapped.buf_b = wrap_nocopy_for_budget(ctx->dev, B_host, b_span_bytes);
            }
            prewrapped.buf_c = wrap_nocopy_for_budget(ctx->dev, C_host, c_span_bytes);
        }
        const bool nc_a = (prewrapped.buf_a != nil);
        const bool nc_b = (prewrapped.buf_b != nil);
        const bool nc_c = (prewrapped.buf_c != nil);
        ozaki::BlockShape std_3d = {};
        const bool std_wants_3d = choose_large_3d_block_config(
            ctx, M, N, K, ro.s, ro, prebound, l21_encoding, std_3d);

        GemmShape shape{};
        const bool full = !std_wants_3d && init_shape(ctx, M, N, K, table_check.s, ro.prof_opt, shape);
        auto fits = [&](bool gpu) {
            return full && standard_workspace_fits(ctx, layout, shape, beta, ro, false,
                                                   nc_a, nc_b, nc_c, gpu, ws_budget_bytes);
        };
        budgeted_allow_gpu_scale = want_sc_plan && ro.scale_mode == OZAKI_SCALE_FAST && fits(true);
        const bool full_fits = budgeted_allow_gpu_scale || fits(false);
        if (!full_fits) {
            ozaki::BlockShape bud_cfg = {};
            if (!choose_budgeted_3d_block_config(
                    ctx, M, N, K, table_check.s, ro, nc_a, nc_b, nc_c, ws_budget_bytes, bud_cfg)) {
                return -2;
            }
            return run_metal_blas_3d_blocked_locked(
                ctx, layout, M, N, K,
                alpha, A_host, a_span_bytes,
                B_host, b_span_bytes,
                beta, C_host, c_span_bytes,
                ro, bud_cfg, start_ns, out_info, c_known_finite, out_c_nonfinite,
                ws_budget_bytes, &prewrapped);
        }
    } else if (!pb) {
        ozaki::BlockShape block_cfg = {};
        if (choose_large_3d_block_config(ctx, M, N, K, ro.s, ro, prebound, l21_encoding, block_cfg)) {
            return run_metal_blas_3d_blocked_locked(
                ctx, layout, M, N, K,
                alpha, A_host, a_span_bytes,
                B_host, b_span_bytes,
                beta, C_host, c_span_bytes,
                ro, block_cfg, start_ns, out_info, c_known_finite, out_c_nonfinite);
        }
    }
    if (out_c_nonfinite) *out_c_nonfinite = true;
    if (!std::isfinite(alpha) || !std::isfinite(beta)) {
        return kMetalBlasNonFinite;
    }
    ozaki_alpha_decomp_t alpha_dec = {};
    if (ozaki_decompose_alpha(alpha, &alpha_dec) != 0) {
        return kMetalBlasNonFinite;
    }

    ozaki_moduli_table_t scratch;
    if (!pb && (ozaki_init_moduli_table(ro.s, &scratch) != 0 || !valid_moduli_table(&scratch))) return -1;
    const ozaki_moduli_table_t &table = pb ? pb->table : scratch;
    const int s = table.s;
    GemmShape g = {};
    if (!init_shape(ctx, M, N, K, s, ro.prof_opt, g)) {
        return -1;
    }

    if (pb && (g.n_pad != pb->n_pad || g.k_pad != pb->k_pad)) return -1;
    const bool want_gpu_scale = ro.prof_opt.scale_backend == OZAKI_METAL_GPU &&
        ctx->scaling && budgeted_allow_gpu_scale;
    ProfileRecorder rec(out_info ? &out_info->profile : nullptr, start_ns, ro.prof_opt.collect_timeline);
    uint64_t workspace = 0;
    @autoreleasepool {
        // All command guards live inside run(), so an error always drains
        // committed work before the caller-backed buffers are destroyed.
        GemmRun call{ctx, layout, g, ro, table, alpha_dec, beta, pb, rec,
                    {A_host, a_span_bytes, layout.a_vec_stride, layout.a_elem_stride},
                    {B_host, b_span_bytes, layout.b_vec_stride, layout.b_elem_stride},
                    {C_host, c_span_bytes, layout.c_row_stride, layout.c_col_stride},
                    want_gpu_scale, ws_budget_bytes < UINT64_MAX, out_c_nonfinite, beta == 0 || c_known_finite,
                    std::min(workspace_limit(ctx), ws_budget_bytes)};
        if (int rc = call.run(lda, ldb, ldc, prebound, prewrapped, start_ns, out_info, l21_encoding, l21_is_b))
            return rc;
        workspace = call.workspace;
    }
    rec.finish(ctx, workspace);
    return 0;
}

/* Executes one validated BLAS DGEMM call with ctx->mutex ALREADY locked. */
int ozaki::gemm::run_dgemm_blas_single_locked(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc,
    const BlasLayout &layout,
    const ResolvedGemmOptions &ro,
    const PreboundMetalViews *prebound,
    bool skip_overlap_check,
    ozaki_metal_gemm_info_t *out_info,
    OzakiMetalL21Encoding *l21_encoding,
    bool c_known_finite,
    bool *out_c_nonfinite,
    uint64_t ws_budget_bytes) {
    if (out_c_nonfinite) *out_c_nonfinite = true;
    const uint64_t start = ozaki_mtl_now_ns();
    init_gemm_info(out_info);
    ctx->last_gemm_pso_name.clear();

    if (!ro.available(ro.requested_backend)) {
        return -1;
    }

    /* M == 0 || N == 0: immediate no-op without touching A, B, or C */
    if (M == 0 || N == 0) {
        if (out_c_nonfinite) *out_c_nonfinite = false;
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

    /* alpha == 0.0 || K == 0: skip A and B completely; scale C <- beta * C0 */
    if (alpha == 0.0 || K == 0) {
        return ozaki::scale_output(ro, layout, M, N, alpha, beta, C, ldc, start, out_info, c_known_finite);
    }

    /* General path: M > 0, N > 0, K > 0, alpha != 0.0 */
    size_t a_span_bytes = 0;
    size_t b_span_bytes = 0;
    if (!A || !B ||
        !BlasLayout::span(layout.a_phys_outer, layout.a_phys_inner, lda, &a_span_bytes) ||
        !BlasLayout::span(layout.b_phys_outer, layout.b_phys_inner, ldb, &b_span_bytes)) {
        return -1;
    }
    if (!skip_overlap_check) {
        if (BlasLayout::overlaps(C, layout.c_phys_outer, layout.c_phys_inner, ldc, c_span_bytes,
                                     A, layout.a_phys_outer, layout.a_phys_inner, lda, a_span_bytes) ||
            BlasLayout::overlaps(C, layout.c_phys_outer, layout.c_phys_inner, ldc, c_span_bytes,
                                     B, layout.b_phys_outer, layout.b_phys_inner, ldb, b_span_bytes)) {
            return -1;
        }
    }

    bool fell_back_nonfinite = false;
    const int target_backend = ro.target(ctx->supports_apple10, M, N, K, alpha, beta, fell_back_nonfinite);
    const bool is_auto = (ro.requested_backend == OZAKI_BACKEND_AUTO);

    if (target_backend == OZAKI_BACKEND_METAL) {
        /* Transpose ColMajor FAST full-matrix GPU GEMM to bit-identical RowMajor C^T = B^T * A^T
         * so CRT hits coalesced const_vec4 epilogue — EXCEPT for tall-skinny M > 2*N (e.g. solver
         * update_strip / RP where swapping moves huge L21 into B_mod and thrashes SLC 1.8x). */
        const bool swap_colmajor =
            (order == OZAKI_COL_MAJOR) &&
            (ro.scale_mode == OZAKI_SCALE_FAST) &&
            (ro.prof_opt.schedule == OZAKI_METAL_FULL_MATRIX) &&
            M <= 2LL * N;
        int rc = -1;
        if (swap_colmajor) {
            BlasLayout tlayout = {};
            const bool layout_ok = tlayout.init(
                OZAKI_ROW_MAJOR, trans_b, trans_a, N, M, K, ldb, lda, ldc);
            PreboundMetalViews tpre = {};
            if (prebound) {
                tpre = {
                    prebound->buf_b, prebound->offset_b,
                    prebound->buf_a, prebound->offset_a,
                    prebound->buf_c, prebound->offset_c
                };
            }
            rc = layout_ok
                ? run_metal_blas_gpu_locked(
                      ctx, tlayout, N, M, K,
                      alpha, B, ldb, b_span_bytes,
                      A, lda, a_span_bytes,
                      beta, C, ldc, c_span_bytes,
                      ro, prebound ? &tpre : nullptr, start, out_info, l21_encoding, true,
                      c_known_finite, out_c_nonfinite, ws_budget_bytes)
                : -1;
            if (rc == 0 && out_info) {
                out_info->profile.panel_rows = M;
                std::swap(out_info->packed_a, out_info->packed_b);
            }
        } else {
            rc = run_metal_blas_gpu_locked(
                ctx, layout, M, N, K,
                alpha, A, lda, a_span_bytes,
                B, ldb, b_span_bytes,
                beta, C, ldc, c_span_bytes,
                ro, prebound, start, out_info, l21_encoding, false,
                c_known_finite, out_c_nonfinite, ws_budget_bytes);
        }
        if (rc == 0) return 0;
        ctx->last_gemm_pso_name.clear();
        if (rc != kMetalBlasNonFinite) return rc;
        if (!is_auto) {
            return -1; /* Explicit METAL rejects non-finite without modifying C */
        }
        /* AUTO falls back transparently to CPU to propagate IEEE-754 NaN/Inf */
        fell_back_nonfinite = true;
        init_gemm_info(out_info);
    }

    return ro.run_cpu(order, trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb,
                      beta, C, ldc, fell_back_nonfinite, start, out_info);
}

int ozaki_metal_dgemm_blas_budgeted(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc,
    const ozaki_metal_gemm_options_t *options,
    uint64_t ws_budget_bytes,
    ozaki_metal_gemm_info_t *out_info) {
    init_gemm_info(out_info);
    if (!ctx) return -1;
    const OzakiCpuScope cpu(ozaki_metal_resource_profile(ctx));
    const OzakiBudgetedDelegationGuard budget_guard(ctx, ws_budget_bytes < UINT64_MAX);

    BlasLayout layout = {};
    ResolvedGemmOptions ro = {};
    if (!layout.init(order, trans_a, trans_b, M, N, K, lda, ldb, ldc) ||
        !resolve_gemm_options(options, ro)) {
        return -1;
    }
    const bool defer_to_3d_blocking =
        ro.prof_opt.schedule == OZAKI_METAL_FULL_MATRIX &&
        ro.prof_opt.panel_rows == 0 &&
        ro.prof_opt.k_block_size == 0 &&
        ro.prof_opt.collect_timeline != OZAKI_METAL_TIMELINE_STAGES &&
        ozaki_metal_panel_tiled_override() != 1 &&
        (ws_budget_bytes < UINT64_MAX || will_trigger_large_3d_blocking_dims(ctx, M, N, K));
    if (!defer_to_3d_blocking) {
        apply_resource_gemm_schedule(ctx, M, N, K, ro);
    }

    if (ws_budget_bytes < UINT64_MAX) {
        ozaki_metal_zgemm_trim_workspace_internal(ctx);
    }

    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->async_in_flight) return -1;
    const StandardWorkspaceIdleGuard idle_workspace(ctx, ws_budget_bytes < UINT64_MAX);

    const int rc = run_dgemm_blas_single_locked(
        ctx, order, trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc,
        layout, ro, nullptr, false, out_info, nullptr, false, nullptr, ws_budget_bytes);
    if (ws_budget_bytes < UINT64_MAX) {
        if (rc == 0 && out_info && out_info->actual_backend == OZAKI_BACKEND_METAL) {
            const uint64_t peak_reserved = reserved_workspace(ctx);
            if (peak_reserved > out_info->profile.workspace_bytes) {
                out_info->profile.workspace_bytes = peak_reserved;
            }
        }
#ifdef OZAKI_ENABLE_TEST_HOOKS
        test_record_live_real_workspace(ctx, reserved_workspace(ctx));
#endif
        @autoreleasepool {
            trim_large_standard_workspace_locked(ctx, 0);
        }
#ifdef OZAKI_ENABLE_TEST_HOOKS
        test_record_live_real_workspace(ctx, reserved_workspace(ctx));
#endif
        if (rc == 0 && out_info && out_info->actual_backend == OZAKI_BACKEND_METAL) {
            out_info->profile.workspace_reserved_bytes = reserved_workspace(ctx);
        }
    }
    return rc;
}

int ozaki_metal_dgemm_blas(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info) {
    return ozaki_metal_dgemm_blas_budgeted(
        ctx, order, trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc,
        options, UINT64_MAX, out_info);
}

static int dgemm_blas_buffers_locked(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
    double beta, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info,
    OzakiMetalL21Encoding *l21_encoding,
    bool c_known_finite = false,
    bool *out_c_nonfinite = nullptr) {
    if (out_c_nonfinite) *out_c_nonfinite = true;
    init_gemm_info(out_info);

    BlasLayout layout = {};
    ResolvedGemmOptions ro = {};
    if (!layout.init(order, trans_a, trans_b, M, N, K, A.ld, B.ld, C.ld) ||
        !resolve_gemm_options(options, ro)) {
        return -1;
    }
    apply_resource_gemm_schedule(ctx, M, N, K, ro);

    if (ctx->async_in_flight) return -1;

    if (!ro.available(ro.requested_backend)) return -1;
    if (M == 0 || N == 0) {
        if (out_c_nonfinite) *out_c_nonfinite = false;
        ctx->last_gemm_pso_name.clear();
        if (out_info) {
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
        return run_dgemm_blas_single_locked(
            ctx, order, trans_a, trans_b, M, N, K,
            alpha, nullptr, A.ld, nullptr, B.ld, beta, C_host, C.ld,
            layout, ro, nullptr, true, out_info, nullptr, c_known_finite, out_c_nonfinite);
    }

    size_t a_span = 0, b_span = 0;
    void *a_raw_ptr = nullptr, *b_raw_ptr = nullptr;
    if (!validate_buf_view(ctx, A, layout.a_phys_outer, layout.a_phys_inner, a_span, a_raw_ptr) ||
        !validate_buf_view(ctx, B, layout.b_phys_outer, layout.b_phys_inner, b_span, b_raw_ptr)) {
        return -1;
    }
    const double *A_host = static_cast<const double *>(a_raw_ptr);
    const double *B_host = static_cast<const double *>(b_raw_ptr);

    const PreboundMetalViews prebound = {
        A.buf, A.byte_offset, B.buf, B.byte_offset, C.buf, C.byte_offset
    };
    return run_dgemm_blas_single_locked(
        ctx, order, trans_a, trans_b, M, N, K,
        alpha, A_host, A.ld, B_host, B.ld, beta, C_host, C.ld,
        layout, ro, &prebound, false, out_info, l21_encoding, c_known_finite, out_c_nonfinite);
}

int ozaki_metal_dgemm_blas_buffers_sync(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, ozaki_metal_buf_view A, ozaki_metal_buf_view B,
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
    const OzakiCpuScope cpu(ozaki_metal_resource_profile(ctx));
    std::lock_guard<std::mutex> lock(ctx->mutex);
    const StandardWorkspaceIdleGuard idle_workspace(ctx);
    return dgemm_blas_buffers_locked(ctx, order, trans_a, trans_b, M, N, K,
                                    alpha, A, B, beta, C, options, out_info, nullptr,
                                    c_known_finite, out_c_nonfinite);
}

int OzakiMetalL21Lease::update_strip(
    ozaki_transpose_t trans_b, int m, int n, int k,
    ozaki_metal_buf_view A, ozaki_metal_buf_view B, ozaki_metal_buf_view C,
    const ozaki_metal_gemm_options_t *options, bool allow_reuse,
    bool c_known_finite, bool *out_c_nonfinite) {
    if (!ctx_ || lock_.owns_lock()) {
        if (out_c_nonfinite) *out_c_nonfinite = true;
        return -1;
    }
    if (!allow_reuse) {
        return ozaki_metal_dgemm_blas_buffers_sync(
            ctx_, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, trans_b, m, n, k,
            -1.0, A, B, 1.0, C, options, nullptr, c_known_finite, out_c_nonfinite);
    }

    std::unique_lock<std::mutex> lock(ctx_->mutex);
    encoding_ = {};
    const int rc = dgemm_blas_buffers_locked(
        ctx_, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, trans_b, m, n, k,
        -1.0, A, B, 1.0, C, options, nullptr, &encoding_, c_known_finite, out_c_nonfinite);
    if (rc == 0 && encoding_.status) lock_ = std::move(lock);
    return rc;
}

bool ozaki::gemm::bridge_mtl_buffer(void *raw, id<MTLBuffer> __strong &out_buf) {
    out_buf = nil;
    if (!raw) return true;
    id obj = (__bridge id)raw;
    if (![obj conformsToProtocol:@protocol(MTLBuffer)]) {
        return false;
    }
    out_buf = (id<MTLBuffer>)obj;
    return true;
}

int ozaki_metal_dgemm_mtl_buffers(
    ozaki_metal_ctx_t *ctx,
    ozaki_order_t order, ozaki_transpose_t trans_a, ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha,
    void *mtl_buf_a, size_t off_a, int lda,
    void *mtl_buf_b, size_t off_b, int ldb,
    double beta,
    void *mtl_buf_c, size_t off_c, int ldc,
    const ozaki_metal_gemm_options_t *options,
    ozaki_metal_gemm_info_t *out_info) {
    init_gemm_info(out_info);
    if (!ctx) return -1;

    BlasLayout layout = {};
    ResolvedGemmOptions ro = {};
    if (!layout.init(order, trans_a, trans_b, M, N, K, lda, ldb, ldc) ||
        !resolve_gemm_options(options, ro)) {
        return -1;
    }
    if (M == 0 || N == 0) {
        return ozaki_metal_dgemm_blas_buffers_sync(
            ctx, order, trans_a, trans_b, M, N, K,
            alpha, {nil, off_a, lda}, {nil, off_b, ldb}, beta, {nil, off_c, ldc},
            options, out_info);
    }

    @autoreleasepool {
        id<MTLBuffer> buf_c = nil;
        if (!bridge_mtl_buffer(mtl_buf_c, buf_c)) return -1;
        id<MTLBuffer> buf_a = nil;
        id<MTLBuffer> buf_b = nil;
        if (alpha != 0.0 && K > 0) {
            if (!bridge_mtl_buffer(mtl_buf_a, buf_a) ||
                !bridge_mtl_buffer(mtl_buf_b, buf_b)) {
                return -1;
            }
        }
        const ozaki_metal_buf_view view_a = {buf_a, off_a, lda};
        const ozaki_metal_buf_view view_b = {buf_b, off_b, ldb};
        const ozaki_metal_buf_view view_c = {buf_c, off_c, ldc};
        return ozaki_metal_dgemm_blas_buffers_sync(
            ctx, order, trans_a, trans_b, M, N, K,
            alpha, view_a, view_b, beta, view_c, options, out_info);
    }
}
