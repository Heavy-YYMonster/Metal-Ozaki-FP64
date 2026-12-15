#include "ozaki_metal_mxp_factor.h"
#include "ozaki_metal_mxp_refine.h"

namespace __attribute__((visibility("hidden"))) ozaki {
namespace mxp {

constexpr int guarded = OZAKI_MXP_ESCALATE_FACTOR_GUARD;
constexpr int forced = OZAKI_MXP_ESCALATE_FORCED;
static_assert(guarded == OZAKI_ZMXP_ESCALATE_FACTOR_GUARD &&
              forced == OZAKI_ZMXP_ESCALATE_FORCED &&
              int(OZAKI_MXP_ESCALATE_RANGE_PREFLIGHT) == int(OZAKI_ZMXP_ESCALATE_RANGE_PREFLIGHT));

template<class T>
void defaults(typename Policy<T>::Options *opts) {
    if (!opts) return;
    *opts = {};
    opts->stage2_s = 10;
    opts->stage3_s = Policy<T>::full_s;
    opts->max_krylov_iters = 24;
    opts->target_hpl_err = 0.01;
    if constexpr (planar<T>) ozaki_zsolver_options_init(&opts->solver_opts);
    else ozaki_solver_options_init(&opts->solver_opts);
    opts->solver_opts.nb = 0;
}

template<class T>
bool configure(typename Policy<T>::Options &opts) {
    constexpr bool z = planar<T>;
    if (!opts.stage2_s) opts.stage2_s = 10;
    if (!opts.stage3_s) opts.stage3_s = Policy<T>::full_s;
    if (!opts.max_krylov_iters) opts.max_krylov_iters = 24;
    if (opts.target_hpl_err <= 0) opts.target_hpl_err = 0.01;
    if constexpr (z) {
        if (opts.zgemm_mode < OZAKI_ZMXP_GEMM_AUTO || opts.zgemm_mode > OZAKI_ZMXP_GEMM_4M)
            return false;
    }
    return opts.stage1_prec >= 0 && opts.stage1_prec <= fp8 &&
           opts.stage2_s >= 8 && opts.stage2_s <= (z ? 16 : 14) &&
           opts.stage3_s >= (z ? 15 : 14) &&
           opts.stage3_s <= (z ? OZAKI_Z2M_MAX_MODULI : OZAKI_MAX_MODULI) &&
           opts.max_krylov_iters >= 1 && opts.max_krylov_iters <= 64 &&
           opts.nb >= 0 && opts.nb <= 4096 && std::isfinite(opts.target_hpl_err) &&
           (opts.disable_stage1 == 0 || opts.disable_stage1 == 1) &&
           (opts.disable_stage2 == 0 || opts.disable_stage2 == 1);
}

int precision(const char *value, bool resident, bool z) {
    if (!value) return 0;
    auto is = [&](const char *key) { return strcasecmp(value, key) == 0; };
    if (is("fp16") || ((!resident || z) && is("half")) || (resident && is("f16"))) return fp16;
    if (is("bf16") || ((!resident || z) && is("bfloat"))) return bf16;
    if (is("fp32") || (!resident && is("float"))) return fp32;
    if (resident) return is("f32") || (z && (is("off") || is("0"))) ? fp32 : 0;
    if (is("fp8") || (z ? is("fp8_e4m3") : (is("e4m3") || is("fp8e4m3")))) return fp8;
    if (is("stage2")) return stage2;
    if (is("stage3")) return stage3;
    return 0;
}

template<class T>
int resident_format(int active, int n, bool lower) {
    constexpr bool z = planar<T>;
    if (active == fp8 || active == fp32 || (z && n < 128)) return fp32;
    const char *value = std::getenv(z ? "OZAKI_ZMXP_RESIDENT" : "OZAKI_MXP_RESIDENT");
    const int requested = precision(value, true, z);
    if (requested) return requested == active ? active : fp32;
    return n >= 2048 && (active == fp16 || lower) ? active : fp32;
}

template<class Info, class Profile>
void copy_profile(Info &info, const Profile &p) {
    info.gpu_trailing_ms = p.gpu_trailing_ms;
    info.cpu_panel_ms = p.cpu_panel_ms;
    info.cpu_trsm_ms = p.cpu_trsm_ms;
    info.cpu_swap_ms = p.cpu_swap_ms;
    info.lookahead_overlap_ms = p.lookahead_overlap_ms;
}

template<class T>
class Solver {
    using Options = typename Policy<T>::Options;
    using Info = typename Policy<T>::Info;
    static constexpr bool z = planar<T>;
    ozaki_metal_ctx_t *ctx;
    int n, nrhs;
    const T *a;
    int lda;
    T *b;
    int ldb;
    bool lower;
    Options opts;
    Info info{};
    Runtime rt{};
    bool explicit_options = false, budget_fallback = false;
    int requested = 0, active = 0;
    bool allow_3m = false;

    // Resource pressure may route an automatic request to the CPU. An
    // explicitly required Metal backend instead reports allocation failure.
    int fallback(bool skip_second, int reason) {
        using IrOptions = std::conditional_t<z, ozaki_zir_options_t, ozaki_ir_options_t>;
        using IrInfo = std::conditional_t<z, ozaki_zir_info_t, ozaki_ir_info_t>;
        IrOptions ir;
        if constexpr (z) ozaki_zir_options_init(&ir);
        else ozaki_ir_options_init(&ir);
        ir.solver_opts = opts.solver_opts;
        if (budget_fallback) {
            auto &trailing = ir.solver_opts.trailing_backend;
            if (explicit_options && trailing == OZAKI_BACKEND_METAL) return -2;
            if (trailing == OZAKI_BACKEND_AUTO || trailing == OZAKI_BACKEND_METAL) {
                const int panel = ir.solver_opts.panel_backend;
                if (panel != OZAKI_BACKEND_AUTO) trailing = panel;
                else if constexpr (z)
                    trailing = ozaki_cpu_sme_neon_available() ? OZAKI_BACKEND_CPU_SME_NEON : OZAKI_BACKEND_CPU_NEON;
                else trailing = ozaki_cpu_resolve_auto_backend(1);
            }
        }
        ir.s_factor = skip_second ? opts.stage3_s : opts.stage2_s;
        ir.s_fallback = opts.stage3_s;
        ir.max_iters = skip_second ? 4 : 10;
        ir.target_hpl_err = opts.target_hpl_err;
        ir.use_gpu_residual = 0;
        IrInfo result{};
        auto entry = [&] {
            if constexpr (z) return lower ? ozaki_metal_zposv_ir : ozaki_metal_zgesv_ir;
            else return lower ? ozaki_metal_dposv_ir : ozaki_metal_dgesv_ir;
        }();
        const int rc = entry(budget_fallback ? nullptr : ctx, n, nrhs, a, lda, b, ldb, &ir, &result);
        info.escalate_reason = reason;
        info.stage_used = skip_second || result.fell_back_full_s ? 3 : 2;
        info.escalated_1_to_2 = !skip_second && reason != forced &&
                               (!budget_fallback || info.stage1_prec_used != 0);
        info.escalated_2_to_3 = !skip_second && result.fell_back_full_s;
        info.stage3_ms = skip_second ? result.total_ms : (result.fell_back_full_s ? result.fallback_ms : 0);
        info.stage2_ms = skip_second ? 0 : std::max(0.0, result.total_ms - info.stage3_ms);
        info.final_hpl_err = result.final_hpl_err;
        if (!info.stage1_prec_used) copy_profile(info, result.factor_profile);
        return rc;
    }

    // A compact range failure retries the same trailing precision from A
    // with FP32 residency. This internal status is never exposed to the API.
    static constexpr int widen = 6;
    struct Attempt {
        Preflight sample, scanned;
        int exponent;
        uint64_t start;
        Timings timings;
    };

    template<class StorageT>
    int attempt(Workspace<T> &ws, const Pipelines &pipes, Budget budget, Attempt &state) {
        constexpr bool compact = StorageT::compact;
        const auto status = ws.prepare(n, compact, budget);
        if (status != Allocation::Ready) {
            if (status == Allocation::Limit) budget_fallback = true;
            if (status == Allocation::Failed && (!z || n >= 24576)) return -2;
            if (z && compact && !budget_fallback) return widen;
            return guarded;
        }
        const auto &matrix = ws.arena.matrix;
        const auto view = matrix.template view<typename StorageT::Element>();
        const Panel diag = matrix.diag();
        auto &pf = state.scanned;
        auto &e = state.exponent;
        auto repack = [&] {
            Input<T, StorageT, false>{a, lda, n, lower, std::ldexp(1.0, -e), view, diag}.run();
        };
        if (info.stage1_prec_used) {
            if constexpr (!z) e = pf.exponent(lower);
            repack();
        } else {
            pf = Input<T, StorageT>{a, lda, n, lower, std::ldexp(1.0, -e), view, diag}.run();
            if (const int reason = pf.reason()) return reason;
            if constexpr (!z) state.start = ozaki_mtl_now_ns();
            const int tolerance = std::is_same_v<StorageT, Half> ? 4 : (z ? 16 : 48);
            if (!state.sample.max_abs || std::abs(pf.exponent(!z && lower) - e) > tolerance) {
                e = pf.exponent(lower);
                repack();
            }
            info.stage1_prec_used = active;
        }

        std::vector<int> pivots(lower ? 0 : n);
        int *piv = lower ? nullptr : pivots.data();
        auto &time = state.timings;
        auto factor = [&] {
            return Factor<T, StorageT>(rt, pipes, active, n, opts.nb, lower, allow_3m, piv, ws, time).run();
        };
        int rc = factor();
        auto &scratch = ws.scratch;
        if (z && rc == -2 && scratch.limit_hit && (scratch.wr[0] || scratch.wr[1])) {
            // An earlier W left too little space for a later pack. Factor
            // has drained its commands, so retry from A using ordinary TRSM.
#ifdef OZAKI_ENABLE_TEST_HOOKS
            ++diagnostics<T>.budget_retries;
#endif
            const auto limit = scratch.limit;
            scratch = {};
            scratch.reset(limit);
            scratch.no_inverse = true;
            repack();
            std::fill(pivots.begin(), pivots.end(), 0);
            time = {};
            rc = factor();
        }
        if (scratch.limit_hit) {
            budget_fallback = true;
            return guarded;
        }
        if (compact && rc == 2) {
            if (budget.work != UINT64_MAX) scratch = {};
            if constexpr (z) time = {};
            return widen;
        }

        info.stage1_factor_ms = elapsed(state.start);
        copy_profile(info, time);
        if constexpr (z) {
            info.gpu_3m_calls = time.gpu_3m_calls;
            info.gpu_4m_calls = time.gpu_4m_calls;
        }
        if (rc < 0) return rc;
        if (rc > 0) return lower ? indefinite : guarded;
#ifdef OZAKI_ENABLE_TEST_HOOKS
        if (diagnostics<T>.fail_after_factor) {
            diagnostics<T>.fail_after_factor = false;
            throw std::bad_alloc();
        }
#endif
        const auto begin = ozaki_mtl_now_ns();
        const Refinement cfg{n, e, opts.max_krylov_iters, pf.norm_a_inf, opts.target_hpl_err};
        const bool groups = requested != fp8 && active != fp8;
        Triangular<T, StorageT> solve(n, view, diag, piv);
        auto refine_columns = lower ? refine<T, true, decltype(solve)> : refine<T, false, decltype(solve)>;
        rc = refine_columns(cfg, groups, solve, a, lda, nrhs, b, ldb, info.krylov_iters, info.final_hpl_err);
        info.stage1_krylov_ms = elapsed(begin);
        return rc;
    }

    int first_stage() {
        Preflight sample;
        if constexpr (z) {
            sample = Preflight::estimate(a, lda, n, lower);
            if (sample.nonfinite || sample.bad_diag) return sample.reason(true);
            allow_3m = opts.zgemm_mode == OZAKI_ZMXP_GEMM_AUTO
                ? mixed::bool_env("OZAKI_ZMXP_3M", true) : opts.zgemm_mode != OZAKI_ZMXP_GEMM_4M;
        }
        auto pipes = pipelines<T>(ctx, rt);
        if (!pipes) return guarded;
        active = requested;
        if (!requested) active = !z && lower && rt.supports_apple10 && n >= 4096 ? bf16 : fp16;
        if (!pipes->template ensure<T>(rt, active)) active = fp16;
        if constexpr (!z) {
            sample = Preflight::estimate(a, lda, n, lower);
            if (const int reason = sample.reason(true)) return reason;
        }
        const auto budget = Budget::make<T>(ctx, rt.dev, n, requested);
        Attempt state{sample, {}, sample.exponent(lower), ozaki_mtl_now_ns(), {}};
        auto ws = Workspace<T>::acquire(rt.dev, budget.idle);
        int rc = widen;
        switch (resident_format<T>(active, n, lower)) {
        case fp16: rc = attempt<Half>(*ws, *pipes, budget, state); break;
        case bf16: rc = attempt<BFloat>(*ws, *pipes, budget, state); break;
        }
        if (rc == widen) rc = attempt<Float>(*ws, *pipes, budget, state);
        if (!rc) Workspace<T>::store(std::move(ws), budget.idle);
        return rc;
    }

public:
    Solver(ozaki_metal_ctx_t *context, int size, int cols, const T *matrix, int ld,
           T *rhs, int rhs_ld, bool chol)
        : ctx(context), n(size), nrhs(cols), a(matrix), lda(ld), b(rhs), ldb(rhs_ld), lower(chol) {}

    int run(const Options *options, Info *result) try {
        const OzakiCpuScope cpu(ozaki_metal_resource_profile(ctx));
#ifdef OZAKI_ENABLE_TEST_HOOKS
        auto &d = diagnostics<T>;
        d.workers = d.groups = d.scalar = d.budget_skips = d.budget_retries = 0;
#endif
        const auto start = ozaki_mtl_now_ns();
        if (result) *result = {};
        if (!ctx || n < 0 || nrhs < 0 || lda < std::max(n, 1) || ldb < std::max(n, 1)) return -1;
        explicit_options = options != nullptr;
        if (options) opts = *options;
        else defaults<T>(&opts);
        if (!configure<T>(opts)) return -1;
        auto finish = [&](int rc) {
            info.total_ms = elapsed(start);
            if (result) *result = info;
            return rc;
        };
        info.stage_used = 1;
        if (!n || !nrhs) return finish(0);
        size_t aspan, bspan;
        if (!solver::valid_span(a, n, n, lda, aspan) || !solver::valid_span(b, n, nrhs, ldb, bspan))
            return -1;
        const auto pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
        if (pa < pb + bspan && pb < pa + aspan) return -1;
        if (ozaki_metal_get_zgemm_runtime(ctx, &rt) || !rt.dev || !rt.queue) return -1;
        requested = opts.stage1_prec;
        if (!requested) requested = precision(std::getenv(z ? "OZAKI_ZMXP_PREC" : "OZAKI_MXP_PREC"), false, z);
        if (requested == stage3 || (opts.disable_stage1 && opts.disable_stage2))
            return finish(fallback(true, forced));
        if (requested == stage2 || opts.disable_stage1) return finish(fallback(false, forced));
        const int rc = first_stage();
        if (rc < 0) return rc;
        if (rc > 0) return finish(fallback(opts.disable_stage2, rc));
        return finish(0);
    } catch (const std::bad_alloc &) {
        return -2;
    } catch (const std::length_error &) {
        return -2;
    } catch (...) {
        return -1;
    }
};

} // namespace mxp
} // namespace ozaki

void ozaki_mxp_options_init(ozaki_mxp_options_t *opts) { ozaki::mxp::defaults<double>(opts); }
void ozaki_zmxp_options_init(ozaki_zmxp_options_t *opts) { ozaki::mxp::defaults<ozaki_complex64_t>(opts); }

void ozaki_mxp_trim_workspace(ozaki_metal_ctx_t *ctx) {
    ozaki::mxp::Workspace<double>::trim(ctx);
}

void ozaki_zmxp_trim_workspace(ozaki_metal_ctx_t *ctx) {
    ozaki::mxp::Workspace<ozaki_complex64_t>::trim(ctx);
}

int ozaki_metal_dgesv_mxp(
    ozaki_metal_ctx_t *ctx, int n, int nrhs, const double *a, int lda, double *b, int ldb,
    const ozaki_mxp_options_t *opts, ozaki_mxp_info_t *info) {
    return ozaki::mxp::Solver<double>(ctx, n, nrhs, a, lda, b, ldb, false).run(opts, info);
}

int ozaki_metal_dposv_mxp(
    ozaki_metal_ctx_t *ctx, int n, int nrhs, const double *a, int lda, double *b, int ldb,
    const ozaki_mxp_options_t *opts, ozaki_mxp_info_t *info) {
    return ozaki::mxp::Solver<double>(ctx, n, nrhs, a, lda, b, ldb, true).run(opts, info);
}

int ozaki_metal_zgesv_mxp(
    ozaki_metal_ctx_t *ctx, int n, int nrhs, const ozaki_complex64_t *a, int lda,
    ozaki_complex64_t *b, int ldb, const ozaki_zmxp_options_t *opts, ozaki_zmxp_info_t *info) {
    return ozaki::mxp::Solver<ozaki_complex64_t>(ctx, n, nrhs, a, lda, b, ldb, false).run(opts, info);
}

int ozaki_metal_zposv_mxp(
    ozaki_metal_ctx_t *ctx, int n, int nrhs, const ozaki_complex64_t *a, int lda,
    ozaki_complex64_t *b, int ldb, const ozaki_zmxp_options_t *opts, ozaki_zmxp_info_t *info) {
    return ozaki::mxp::Solver<ozaki_complex64_t>(ctx, n, nrhs, a, lda, b, ldb, true).run(opts, info);
}
