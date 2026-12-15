#ifndef OZAKI_ENABLE_TEST_HOOKS
#error "Test hooks require the instrumented runtime"
#endif

#include "ozaki_metal_mxp_factor.h"

namespace __attribute__((visibility("hidden"))) ozaki {
namespace mxp {

template<class T>
int supported(ozaki_metal_ctx_t *ctx, int prec) try {
    Runtime rt{};
    if (!ctx || ozaki_metal_get_zgemm_runtime(ctx, &rt) || !rt.dev || !rt.queue) return -1;
    auto pipes = pipelines<T>(ctx, rt);
    return pipes ? int(pipes->template ensure<T>(rt, prec)) : -1;
} catch (...) {
    return -1;
}

template<class T>
int backing(ozaki_metal_ctx_t *ctx) try {
    Device dev = ctx ? ozaki_metal_get_device(ctx) : nil;
    if (!dev) return 0;
    using WS = Workspace<T>;
    WS::trim(ctx);
    constexpr int n = planar<T> ? 128 : 64;
    __weak Buffer old_real = nil, old_imag = nil;
    auto ws = WS::acquire(dev, UINT64_MAX);
    auto &arena = ws->arena;
    const auto page = ozaki_mtl_host_page_size();
    if (arena.ensure(dev, n, true, false) != Allocation::Ready) return 0;
    old_real = arena.matrix.r;
    if (arena.ensure(dev, n, true, false, 0) != Allocation::Limit || old_real) return 0;
    void *real = nullptr, *imag = nullptr;
    for (bool map : {false, true, false, true}) {
        @autoreleasepool {
            if (arena.ensure(dev, n, true, map) != Allocation::Ready ||
                old_real || old_imag || arena.mapped != map) return 0;
            old_real = arena.matrix.r;
            old_imag = arena.matrix.i;
            real = old_real.contents;
            imag = old_imag.contents;
            if (!real || (planar<T> && !imag)) return 0;
            if (map) {
                if (arena.re || arena.im || msync(real, page, MS_SYNC) ||
                    (imag && msync(imag, page, MS_SYNC))) return 0;
            } else if (real != arena.re.get() || imag != arena.im.get()) return 0;
            static_cast<uint16_t *>(real)[0] = 0x3c00;
        }
    }
    WS::store(std::move(ws), UINT64_MAX);
    @autoreleasepool {
        if (!old_real || (planar<T> && !old_imag)) return 0;
    }
    if (ozaki_metal_simulate_pressure_for_test(1) <= 0 || old_real || old_imag) return 0;
    const auto unmapped = [&](void *p) { return msync(p, page, MS_SYNC) == -1 && errno == ENOMEM; };
    return unmapped(real) && (!imag || unmapped(imag));
} catch (...) {
    return 0;
}

// Every persistent worker enters the same width guard before touching its
// barrier. Simulate a late clamp and a full-width entry on the same object.
int clamped() {
    bool touched = false;
    auto mark = [&](int, int, TeamBarrier &) { touched = true; };
    FixedTeam<decltype(mark)> team{2, mark, {}};
    team.barrier.init(2);
    team.run(0, 1, &team);
    if (team.entered || touched) return 0;
    team.run(0, 2, &team);
    return team.entered && touched;
}

template<class T>
int discipline(double *wait_ms) try {
    static_assert(alignof(TeamBarrier) >= 128 && offsetof(TeamBarrier, sense) >= 128);
    if (!wait_ms) return -1;
    *wait_ms = ozaki_mtl_test_barrier_wait_cpu_ms<TeamBarrier>();
    return ozaki_mtl_test_team_width(max_workers, Policy<T>::team);
} catch (...) {
    return -1;
}

template<class T>
int direct(ozaki_metal_ctx_t *ctx, int prec, bool rank, bool allow_3m, bool conj,
           int m, int n, int k, float alpha, Planes<const float> a, Planes<const float> b,
           float beta, Panel c, int *used_3m) try {
    constexpr bool z = planar<T>;
    const int br = conj ? n : k, bc = conj ? k : n;
    if (!ctx || m <= 0 || n <= 0 || k <= 0 || !a.r || !c.r || a.ld < m || c.ld < m ||
        (z && (!a.i || !c.i)) || (!rank && (!b.r || (z && !b.i) || b.ld < br)) ||
        (prec != fp16 && prec != bf16 && prec != fp32 && prec != fp8)) return -1;
    Runtime rt{};
    if (ozaki_metal_get_zgemm_runtime(ctx, &rt) || !rt.dev || !rt.queue) return -1;
    auto pipes = pipelines<T>(ctx, rt);
    if (!pipes) return -1;
    if (!pipes->template ensure<T>(rt, prec)) return 1;
    Maxima am, bm;
    if (!scan<T, Float>(a, m, k, am) || (!rank && !scan<T, Float>(b, br, bc, bm))) return -1;
    const auto sa = Scale::for_operand<T>(prec, am, allow_3m);
    const auto sb = rank ? sa : Scale::for_operand<T>(prec, bm, sa.three);
    const bool three = sa.three && sb.three;
    if (used_3m) *used_3m = three;
    const Product op{Coefficients::product(alpha, rank || conj, sa, sb), beta, three, conj};
    const int kp = padded(k), mp = padded(m, pipes->tile.width), np = padded(n, pipes->tile.width);
    const size_t planes = three ? (rank ? 4 : 3) : Policy<T>::planes;
    const size_t row = planes * kp * packed_bytes(prec);
    @autoreleasepool {
        auto upload = [&](Planes<const float> src, int rows, int cols) {
            size_t bytes = 0;
            if (!solver::valid_span(src.r, rows, cols, src.ld, bytes) || bytes > rt.dev.maxBufferLength)
                return GpuMatrix{};
            auto copy = [&](const float *p) {
                return [rt.dev newBufferWithBytes:p length:bytes options:MTLResourceStorageModeShared];
            };
            return GpuMatrix{copy(src.r), z ? copy(src.i) : nil, src.ld};
        };
        const auto left = upload(a, m, k);
        const auto right = rank ? left : upload(b, br, bc);
        const auto dest = upload({c.r, c.i, c.ld}, m, n);
        const Packed pa{shared_buffer(rt.dev, mp * row), mp};
        const Packed pb{rank ? nil : shared_buffer(rt.dev, np * row), np};
        if (!left.r || !right.r || !dest.r || (z && (!left.i || !right.i || !dest.i)) ||
            !pa.buf || (!rank && !pb.buf)) return -2;
        Gpu<T> gpu{*pipes, pipes->select(prec), prec, 2, false, dest, nil};
        PendingCommand command;
        const bool ok = submit(rt, command, [&](Encoder enc) {
            if (!gpu.pack(enc, true, left, 0, 0, m, k, pa, kp, three ? (rank ? 2 : 1) : 0, sa))
                return false;
            if (rank) return gpu.rank_k(enc, pa, 0, n, kp, op);
            return gpu.pack(enc, conj, right, 0, 0, n, k, pb, kp, three ? (conj ? 3 : 1) : 0, sb) &&
                   gpu.multiply(enc, pa, pb, 0, 0, m, n, kp, op);
        });
        if (!ok || !command.wait_ok()) return -1;
        const size_t bytes = offset(m, n - 1, c.ld) * sizeof(float);
        std::memcpy(c.r, dest.r.contents, bytes);
        if constexpr (z) std::memcpy(c.i, dest.i.contents, bytes);
        return 0;
    }
} catch (...) {
    return -2;
}

} // namespace mxp
} // namespace ozaki

extern "C" int ozaki_mxp_arena_backing_for_test(ozaki_metal_ctx_t *ctx) {
    return ozaki::mxp::backing<double>(ctx);
}

extern "C" int ozaki_zmxp_mapped_workspace_for_test(ozaki_metal_ctx_t *ctx) {
    return ozaki::mxp::backing<ozaki_complex64_t>(ctx);
}

uint64_t ozaki_mxp_cached_workspace_bytes_for_test(void) {
    return ozaki::mxp::Workspace<double>::cached();
}

uint64_t ozaki_zmxp_cached_workspace_bytes_for_test(void) {
    return ozaki::mxp::Workspace<ozaki_complex64_t>::cached();
}

extern "C" int ozaki_mxp_arena_layout_for_test(
    int n, int prec, size_t max_buffer, int *ld, size_t *bytes, size_t *diag_bytes) {
    ozaki::mxp::Layout layout;
    const bool compact = prec == OZAKI_MXP_PREC_FP16 || prec == OZAKI_MXP_PREC_BF16;
    if (!layout.compute<double>(n, compact, 16384u, max_buffer)) return 0;
    *ld = layout.ld;
    *bytes = layout.bytes;
    *diag_bytes = layout.diag;
    return 1;
}

extern "C" void ozaki_mxp_batch_stats_for_test(int *workers, int *waves, int *scalar) {
    const auto &d = ozaki::mxp::diagnostics<double>;
    *workers = d.workers;
    *waves = d.groups;
    *scalar = d.scalar;
}

extern "C" int ozaki_zmxp_accepted_krylov_waves_for_test(void) {
    return ozaki::mxp::diagnostics<ozaki_complex64_t>.groups;
}

extern "C" int ozaki_zmxp_scratch_limit_for_test(uint64_t bytes, int *retries) {
    auto &d = ozaki::mxp::diagnostics<ozaki_complex64_t>;
    d.scratch_limit = bytes;
    if (retries) *retries = d.budget_retries;
    return d.budget_skips;
}

extern "C" int ozaki_mxp_clamped_workers_for_test(void) { return ozaki::mxp::clamped(); }
extern "C" int ozaki_zmxp_clamped_workers_for_test(void) { return ozaki::mxp::clamped(); }

extern "C" int ozaki_mxp_thread_discipline_for_test(double *wait_cpu_ms) {
    return ozaki::mxp::discipline<double>(wait_cpu_ms);
}

extern "C" int ozaki_zmxp_thread_discipline_for_test(double *wait_cpu_ms) {
    return ozaki::mxp::discipline<ozaki_complex64_t>(wait_cpu_ms);
}

extern "C" int ozaki_mxp_laswp_boundary_for_test(int N) try {
    if (N < 5) return 0;
    std::vector<int> piv(static_cast<size_t>(N)), expected(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) expected[i] = i;
    piv[0] = N - 1;
    piv[1] = N - 2;
    piv[2] = N - 1;
    std::vector<int> actual = expected;
    for (int i = 0; i < 3; ++i) std::swap(expected[i], expected[piv[i]]);
    ozaki::mixed::PivotCycles cycles;
    cycles.init(N);
    for (int run = 0; run < 2; ++run) {
        const uint32_t count = cycles.build(0, 3, piv.data());
        if (count != 2 || cycles.offsets.size() != 3 || cycles.rows.size() != 5) return 0;
        for (uint32_t c = 0; c < count; ++c) {
            const uint32_t begin = cycles.offsets[c], end = cycles.offsets[c + 1];
            if (end <= begin || end > cycles.rows.size()) return 0;
            for (uint32_t i = begin; i < end; ++i) {
                if (cycles.rows[i] >= static_cast<uint32_t>(N)) return 0;
            }
            const int saved = actual[cycles.rows[begin]];
            for (uint32_t i = begin + 1; i < end; ++i) actual[cycles.rows[i - 1]] = actual[cycles.rows[i]];
            actual[cycles.rows[end - 1]] = saved;
        }
        if (actual != expected) return 0;
        for (int i = 0; i < N; ++i) actual[i] = i;
    }
    return 1;
} catch (...) {
    return 0;
}

extern "C" int ozaki_mxp_factor_oom_for_test(
    ozaki_metal_ctx_t *ctx, int N, const double *A, int lda, double *B, int ldb, int is_chol) {
    ozaki_mxp_options_t opts;
    ozaki_mxp_options_init(&opts);
    opts.stage1_prec = OZAKI_MXP_PREC_FP16;
    ozaki::mxp::diagnostics<double>.fail_after_factor = true;
    const int rc = is_chol ? ozaki_metal_dposv_mxp(ctx, N, 1, A, lda, B, ldb, &opts, nullptr)
                           : ozaki_metal_dgesv_mxp(ctx, N, 1, A, lda, B, ldb, &opts, nullptr);
    const bool injected = !ozaki::mxp::diagnostics<double>.fail_after_factor;
    ozaki::mxp::diagnostics<double>.fail_after_factor = false;
    return injected ? rc : -1;
}

extern "C" int ozaki_mxp_bf16_supported_for_test(ozaki_metal_ctx_t *ctx) {
    return ozaki::mxp::supported<double>(ctx, OZAKI_MXP_PREC_BF16);
}

extern "C" int ozaki_mxp_fp8_supported_for_test(ozaki_metal_ctx_t *ctx) {
    return ozaki::mxp::supported<double>(ctx, OZAKI_MXP_PREC_FP8);
}

extern "C" int ozaki_zmxp_bf16_supported_for_test(ozaki_metal_ctx_t *ctx) {
    return ozaki::mxp::supported<ozaki_complex64_t>(ctx, OZAKI_ZMXP_PREC_BF16);
}

extern "C" int ozaki_zmxp_fp8_supported_for_test(ozaki_metal_ctx_t *ctx) {
    return ozaki::mxp::supported<ozaki_complex64_t>(ctx, OZAKI_ZMXP_PREC_FP8);
}

extern "C" int ozaki_mxp_gemm_f32_for_test(
    ozaki_metal_ctx_t *ctx, int prec, int m, int n, int k, float alpha,
    const float *a, int lda, const float *b, int ldb, float beta, float *c, int ldc) {
    return ozaki::mxp::direct<double>(ctx, prec, false, false, false, m, n, k, alpha,
        {a, nullptr, lda}, {b, nullptr, ldb}, beta, {c, nullptr, ldc}, nullptr);
}

extern "C" int ozaki_mxp_syrk_lower_f32_for_test(
    ozaki_metal_ctx_t *ctx, int prec, int n, int k, float alpha,
    const float *a, int lda, float beta, float *c, int ldc) {
    return ozaki::mxp::direct<double>(ctx, prec, true, false, false, n, n, k, alpha,
        {a, nullptr, lda}, {}, beta, {c, nullptr, ldc}, nullptr);
}

extern "C" int ozaki_zmxp_gemm_planar_for_test(
    ozaki_metal_ctx_t *ctx, int prec, int use_3m, int conj_b, int m, int n, int k, float sign,
    const float *ar, const float *ai, int lda, const float *br, const float *bi, int ldb,
    float beta, float *cr, float *ci, int ldc, int *used_3m) {
    return ozaki::mxp::direct<ozaki_complex64_t>(ctx, prec, false, use_3m, conj_b, m, n, k, sign,
        {ar, ai, lda}, {br, bi, ldb}, beta, {cr, ci, ldc}, used_3m);
}

extern "C" int ozaki_zmxp_cherk_lower_planar_for_test(
    ozaki_metal_ctx_t *ctx, int prec, int use_3m, int n, int k, float sign,
    const float *ar, const float *ai, int lda, float beta, float *cr, float *ci, int ldc,
    int *used_3m) {
    return ozaki::mxp::direct<ozaki_complex64_t>(ctx, prec, true, use_3m, false, n, n, k, sign,
        {ar, ai, lda}, {}, beta, {cr, ci, ldc}, used_3m);
}
