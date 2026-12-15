#include "ozaki_metal_solver_workspace.h"
#include <cerrno>
#include <strings.h>

namespace __attribute__((visibility("hidden"))) ozaki_metal_solver_detail {

static constexpr int kDefaultGpuMinTrailing = 128;
static constexpr int kDefaultSolverNb = 256;
static constexpr int kSmeAutoPanelMinN = 1024;

static int real_panel_width(bool chol, int n, int k, bool low_s, bool fp32) {
    const int rem = n - k;
    if (chol) {
        if (k == 0 && n >= 12288) return 512;
        if (n < 6144) return rem >= 2048 ? 512 : 256;
        if (rem >= 10240) return 1280;
        if (rem >= 3072) return 1024;
        return rem >= 1536 ? 512 : 256;
    }
    if (k == 0) {
        if (n < 6144) return low_s ? 256 : 384;
        if (n < 12288) return low_s ? 384 : 512;
        return low_s ? 512 : 1024;
    }
    if (n < 6144) return rem >= 1536 ? 384 : 256;
    if (n >= 12288 && rem >= 6144) return fp32 ? 2048 : 1536;
    if (rem >= 3072) return n >= 12288 ? 1024 : (low_s ? 512 : 768);
    return rem >= 1536 ? 512 : 256;
}

static int complex_panel_width(bool chol, int n, int k, bool low_s, bool fp32) {
    const int rem = n - k;
    if (n < 6144) return rem >= 1024 ? 512 : 256;
    if (chol) {
        if (k == 0) return 512;
        if (rem >= 6144) return low_s && !fp32 ? 640 : 1024;
        return rem >= 1536 ? 512 : 256;
    }
    if (k == 0 && low_s && n >= 12288) return 512;
    if (rem >= 3072) return 1024;
    return rem >= 1024 ? 512 : 256;
}

int ResolvedSolverOptions::step(bool chol, int total, int k, bool fp32) const {
    int width = nb;
    if (adaptive_nb) {
        width = complex ? complex_panel_width(chol, total, k, s <= 12, fp32)
                        : real_panel_width(chol, total, k, s <= 12, fp32);
    }
    return std::min(width, total - k);
}

static bool real_flop_floor(int m, int n, int k, bool lower) {
    return static_cast<__uint128_t>(m) * n * k * (lower ? 1 : 2) >= 2ull * 512 * 512 * 512;
}

bool ResolvedSolverOptions::gpu(int m, int n, int k, bool lower) const {
    if (!metal() || m <= 0 || n <= 0 || k <= 0 || m < gpu_min_trailing || n < gpu_min_trailing)
        return false;
    if (!apple10 || !trailing_was_auto || !gpu_min_is_default) return true;
    return complex ? static_cast<__uint128_t>(m) * n * k >= 384ull * 384 * 384
                   : real_flop_floor(m, n, k, lower);
}

CholLookaheadRoute ResolvedSolverOptions::chol_route(int p, int r, int jb) const {
    if (!lookahead || !fast() || !gpu(r, p, jb) || !gpu(r, r, jb, true))
        return CholLookaheadRoute::Serial;
    if (gpu_min_is_default && (!real_flop_floor(r, p, jb, false) || !real_flop_floor(r, r, jb, true)))
        return CholLookaheadRoute::Serial;
    if (gpu(p, p, jb, true)) return CholLookaheadRoute::MetalPP;
    return trailing_was_auto ? CholLookaheadRoute::CpuPP : CholLookaheadRoute::Serial;
}

bool solver_cpu_backend_available(int backend, bool need_lapack) {
    switch (backend) {
        case OZAKI_BACKEND_CPU_NEON: return true;
        case OZAKI_BACKEND_ACCELERATE: return ozaki_cpu_accelerate_available() != 0;
        case OZAKI_BACKEND_OPENBLAS:
            return (need_lapack ? ozaki_cpu_openblas_has_lapack() : ozaki_cpu_openblas_available()) != 0;
        case OZAKI_BACKEND_CPU_SME_NEON: return ozaki_cpu_sme_neon_available() != 0;
        default: return false;
    }
}

int resolve_solver_auto_panel_backend(int N) {
    const char *env = std::getenv("OZAKI_AUTO_FALLBACK_CPU");
    if (env) {
        if (strcasecmp(env, "cpu_neon") == 0) return OZAKI_BACKEND_CPU_NEON;
        if (strcasecmp(env, "accelerate") == 0 && ozaki_cpu_accelerate_available()) {
            return OZAKI_BACKEND_ACCELERATE;
        }
        if (strcasecmp(env, "openblas") == 0 && ozaki_cpu_openblas_has_lapack()) {
            return OZAKI_BACKEND_OPENBLAS;
        }
        if (strcasecmp(env, "sme_neon") == 0 && ozaki_cpu_sme_neon_available()) {
            return OZAKI_BACKEND_CPU_SME_NEON;
        }
    }
    if (N >= kSmeAutoPanelMinN && ozaki_cpu_sme_neon_available()) {
        return OZAKI_BACKEND_CPU_SME_NEON;
    }
    return ozaki_cpu_resolve_auto_backend(1);
}

static bool solver_parse_swizzle_env(const char *val, int &out) {
    if (!val || val[0] < '0' || val[0] > '9') return false;
    errno = 0;
    char *end = nullptr;
    long parsed = std::strtol(val, &end, 10);
    if (errno != 0 || end == val || *end != '\0' || parsed < 0 || parsed > 4) return false;
    out = static_cast<int>(parsed);
    return true;
}


template<class Options>
bool resolve_options(bool apple10, int n, bool chol, const Options *options, ResolvedSolverOptions &ro) {
    constexpr bool real = std::is_same_v<Options, ozaki_solver_options_t>;
    Options raw;
    if (options) raw = *options;
    else if constexpr (real) ozaki_solver_options_init(&raw);
    else ozaki_zsolver_options_init(&raw);

    if (raw.nb < 0 || raw.s < 0 || raw.s > OZAKI_MAX_MODULI ||
        (raw.scale_mode != OZAKI_SCALE_FAST && raw.scale_mode != OZAKI_SCALE_ACCU) ||
        (raw.lookahead != 0 && raw.lookahead != 1) || raw.gpu_min_trailing < 0 ||
        raw.tile_swizzle_log2 < 0 || raw.tile_swizzle_log2 > 4) return false;
    ro = {};
    ro.apple10 = apple10;
    ro.complex = !real;
    ro.panel_backend = raw.panel_backend;
    ro.trailing_backend = raw.trailing_backend;
    ro.trailing_was_auto = raw.trailing_backend == OZAKI_BACKEND_AUTO;
    ro.scale_mode = raw.scale_mode;
    ro.lookahead = raw.lookahead;
    ro.gpu_min_trailing = raw.gpu_min_trailing;
    ro.gpu_min_is_default = raw.gpu_min_trailing >= (real ? kDefaultGpuMinTrailing : 256);
    ro.tile_swizzle_log2 = raw.tile_swizzle_log2;
    if constexpr (real) {
        if (raw.chol_mode != OZAKI_CHOL_GPU_DSYRK || raw.syrk_leaf < 0 ||
            raw.crt_mode < OZAKI_CRT_EXACT_INT || raw.crt_mode > OZAKI_CRT_LIMB16) return false;
        ro.crt_mode = raw.crt_mode;
        ro.s = raw.s ? raw.s : 16;
        if (ro.panel_backend == OZAKI_BACKEND_AUTO) ro.panel_backend = resolve_solver_auto_panel_backend(n);
        if (!solver_cpu_backend_available(ro.panel_backend, true)) return false;
        if (!ro.trailing_was_auto && !ro.metal() && !solver_cpu_backend_available(ro.trailing_backend, false))
            return false;
    } else {
        if (raw.pad0 || raw.her_leaf < 0 || raw.imbalance_delta_bits < 0 ||
            raw.zgemm_algo < OZAKI_ZGEMM_ALGO_AUTO || raw.zgemm_algo > OZAKI_ZGEMM_ALGO_4M ||
            (raw.zgemm_algo == OZAKI_ZGEMM_ALGO_2M && raw.s > OZAKI_Z2M_MAX_MODULI)) return false;
        ro.crt_mode = OZAKI_CRT_LIMB16;
        ro.zgemm_algo = raw.zgemm_algo;
        ro.imbalance_delta_bits = raw.imbalance_delta_bits;
        ro.s = raw.s ? raw.s : (raw.zgemm_algo == OZAKI_ZGEMM_ALGO_4M ? 16 : 18);
        if (ro.panel_backend == OZAKI_BACKEND_AUTO)
            ro.panel_backend = ozaki_cpu_sme_neon_available() ? OZAKI_BACKEND_CPU_SME_NEON : OZAKI_BACKEND_CPU_NEON;
        auto supported = [](int b) { return b == OZAKI_BACKEND_CPU_NEON || b == OZAKI_BACKEND_CPU_SME_NEON; };
        if (!supported(ro.panel_backend) || (!ro.trailing_was_auto && !ro.metal() && !supported(ro.trailing_backend)))
            return false;
    }

    if (ro.trailing_was_auto) {
        const int min_n = real ? (chol ? 2048 : 1536) : 1024;
        ro.trailing_backend = apple10 && n >= min_n ? OZAKI_BACKEND_METAL : ro.panel_backend;
    }
    if (real && ro.metal() && !ro.tile_swizzle_log2) {
        const char *env = std::getenv("OZAKI_TILE_SWIZZLE_LOG2");
        int parsed;
        if (env && *env && !solver_parse_swizzle_env(env, parsed)) return false;
    }
    ro.adaptive_nb = !raw.nb && apple10 && ro.metal() && n >= (real ? 4096 : 1536);
    ro.nb = raw.nb ? raw.nb : kDefaultSolverNb;
    if (ro.adaptive_nb) ro.nb = ro.step(chol, n, 0);
    if constexpr (real) {
        ro.leaf = raw.syrk_leaf ? raw.syrk_leaf : std::max(ro.nb, 128);
    } else {
        ro.leaf = raw.her_leaf;
        if (!ro.leaf) {
            ro.leaf = apple10 && ro.metal() && n >= 2048 ? (n >= 6144 ? 1024 : 512)
                                                       : std::clamp(ro.nb, 256, 512);
        }
    }
    return true;
}

template<class T>
typename SolverTraits<T>::Gemm gemm_options(const ResolvedSolverOptions &ro) {
    typename SolverTraits<T>::Gemm opt;
    if constexpr (SolverTraits<T>::real) {
        ozaki_metal_gemm_options_init(&opt);
        opt.cpu_fallback_backend = ro.panel_backend;
        opt.schedule = OZAKI_METAL_FULL_MATRIX;
        opt.panel_rows = 0;
        opt.scale_backend = OZAKI_METAL_GPU;
        opt.encode_backend = OZAKI_METAL_GPU;
        opt.k_block_size = 0;
    } else {
        ozaki_zgemm_options_init(&opt);
        opt.cpu_fallback_backend = OZAKI_BACKEND_CPU_NEON;
        opt.zgemm_algo = ro.zgemm_algo;
        opt.imbalance_delta_bits = ro.imbalance_delta_bits;
    }
    opt.s = ro.s;
    opt.scale_mode = ro.scale_mode;
    opt.crt_mode = ro.crt_mode;
    opt.backend = OZAKI_BACKEND_METAL;
    opt.tile_swizzle_log2 = ro.tile_swizzle_log2;
    opt.collect_timeline = OZAKI_METAL_TIMELINE_OFF;
    opt.auto_min_flops = 0;
    return opt;
}

template bool resolve_options(bool, int, bool, const ozaki_solver_options_t *, ResolvedSolverOptions &);
template bool resolve_options(bool, int, bool, const ozaki_zsolver_options_t *, ResolvedSolverOptions &);
template ozaki_metal_gemm_options_t gemm_options<double>(const ResolvedSolverOptions &);
template ozaki_metal_zgemm_options_t gemm_options<Complex>(const ResolvedSolverOptions &);

PanelPolicy panel_policy(const ResolvedSolverOptions &ro, bool chol, Stage stage) {
    const bool primary = stage == Stage::Primary;
    const bool low = ro.complex ? primary : ro.s <= 12;
    PanelPolicy policy{};
    policy.fp32 = primary && (ro.complex ? ro.s <= 10 : !chol && ro.s <= 9);
    policy.trtri = stage != Stage::Fallback && low;
    // Direct solves have no residual refinement to correct an inaccurate inverse.
    policy.cond_limit = low ? (chol ? 1e4 : 1e6) : 100.0;
    policy.min_trailing = ro.complex ? (ro.apple10 ? (chol ? 2048 : 1024) : 256)
                                     : (ro.apple10 ? 2048 : INT_MAX);
    policy.min_panel = ro.complex && !ro.apple10 ? 128 : 256;
#ifdef OZAKI_ENABLE_TEST_HOOKS
    override_panel_policy(policy, ro, stage);
#endif
    return policy;
}

const CpuPanel &cpu(int backend) {
    static const CpuPanel sme = {
        ozaki_sme_neon_getrf_panel, ozaki_sme_neon_potrf_lower, ozaki_sme_neon_laswp,
        ozaki_sme_neon_trsm_left_lower_unit, ozaki_sme_neon_trsm_left_upper,
        ozaki_sme_neon_trsm_right_lower_trans, ozaki_sme_neon_trsm_left_lower_notrans,
        ozaki_sme_neon_trsm_left_lower_trans, ozaki_sme_neon_syrk_lower, ozaki_cpu_sme_neon_dgemm
    };
    static const CpuPanel openblas = {
        ozaki_openblas_getrf_panel, ozaki_openblas_potrf_lower, ozaki_cpu_neon_laswp,
        ozaki_openblas_trsm_left_lower_unit, ozaki_openblas_trsm_left_upper,
        ozaki_openblas_trsm_right_lower_trans, ozaki_openblas_trsm_left_lower_notrans,
        ozaki_openblas_trsm_left_lower_trans, ozaki_openblas_syrk_lower, ozaki_cpu_openblas_dgemm
    };
    static const CpuPanel accelerate = {
        ozaki_accel_getrf_panel, ozaki_accel_potrf_lower, ozaki_cpu_neon_laswp,
        ozaki_accel_trsm_left_lower_unit, ozaki_accel_trsm_left_upper,
        ozaki_accel_trsm_right_lower_trans, ozaki_accel_trsm_left_lower_notrans,
        ozaki_accel_trsm_left_lower_trans, ozaki_accel_syrk_lower, ozaki_cpu_accelerate_dgemm
    };
    static const CpuPanel neon = {
        ozaki_cpu_neon_getrf_panel, ozaki_cpu_neon_potrf_lower, ozaki_cpu_neon_laswp,
        ozaki_cpu_neon_trsm_left_lower_unit, ozaki_cpu_neon_trsm_left_upper,
        ozaki_cpu_neon_trsm_right_lower_trans, ozaki_cpu_neon_trsm_left_lower_notrans,
        ozaki_cpu_neon_trsm_left_lower_trans, ozaki_cpu_neon_syrk_lower, ozaki_cpu_neon_dgemm
    };
    switch (backend) {
        case OZAKI_BACKEND_CPU_SME_NEON: return sme;
        case OZAKI_BACKEND_OPENBLAS: return openblas;
        case OZAKI_BACKEND_ACCELERATE: return accelerate;
        default: return neon;
    }
}


template<class T>
int factor(ozaki_metal_ctx_t *ctx, bool chol, int m, int n, T *a, int lda, int *pivots,
           const typename SolverTraits<T>::Options *options, int *out_info,
           typename SolverTraits<T>::Profile *profile, Stage stage,
           bool known_finite, bool diag_finite, bool *used_fp32) {
    const OzakiCpuScope cpu(ozaki_metal_resource_profile(ctx));
    constexpr bool real = SolverTraits<T>::real;
    const auto start = ozaki_mtl_now_ns();
    if (out_info) *out_info = 0;
    if (profile) *profile = {};
    if (used_fp32) *used_fp32 = false;
    if (m < 0 || n < 0 || lda < std::max(1, m)) return -1;
    const int dim = std::min(m, n);
    const bool apple10 = ctx && ozaki_metal_supports_apple10(ctx);
    ResolvedSolverOptions ro;
    if (!resolve_options(apple10, dim, chol, options, ro) || (ro.metal() && !ctx)) return -1;

    typename SolverTraits<T>::Profile prof{};
    prof.effective_nb = std::min(dim, ro.nb);
    prof.actual_panel_backend = ro.panel_backend;
    if constexpr (!real) prof.actual_s = ro.s;

    int info = 0;
    if (dim > 0) {
        size_t span;
        if (!ozaki::solver::valid_span(a, m, n, lda, span)) return -1;
        if (!chol) {
            const size_t bytes = size_t(dim) * sizeof(int);
            const auto pa = reinterpret_cast<uintptr_t>(a);
            const auto pp = reinterpret_cast<uintptr_t>(pivots);
            if (!pivots || bytes > UINTPTR_MAX - pp || (pa < pp + bytes && pp < pa + span)) return -1;
        }
        if (ro.metal() && !known_finite && !finite_matrix(m, n, a, lda, chol ? &diag_finite : nullptr)) {
            if (!ro.trailing_was_auto) return -1;
            ro.trailing_backend = ro.panel_backend;
        }

        @autoreleasepool {
            // Keep the factor buffer alive until all jobs and inverse scratch have unwound.
            FactorMatrix<T> matrix;
            const int jb = prof.effective_nb;
            const bool may_run = real ? ro.gpu(m - jb, n - jb, jb, chol) : ro.metal();
            int rc = matrix.init(ctx, ro.metal(), may_run, m, n, a, lda, chol);
            if (rc) return rc;
            if constexpr (real) prof.nocopy_active = matrix.nocopy_active();

            Factor<T> f{ctx, m, n, pivots, ro, panel_policy(ro, chol, stage), prof,
                        matrix.work_ptr, matrix.work_ld, matrix.work_buf,
                        ro.metal() ? ozaki_metal_get_device(ctx) : nil,
                        may_run && ro.lookahead ? ozaki_metal_solver_worker(ctx) : nullptr,
                        real || diag_finite};
            if constexpr (real) {
                // Use the next specialized CRT kernel for odd inverse precisions.
                const int s = ro.s + (ro.s <= 12 ? 3 : 0);
                f.inverse_gemm.s = s >= 15 ? 16 : (s == 13 ? 14 : s);
            } else if (stage == Stage::Primary) {
                if (ro.s < 16) f.inverse_gemm.s = std::min(16, ro.s + 3);
                if (chol && ro.zgemm_algo != OZAKI_ZGEMM_ALGO_4M)
                    f.inverse_gemm.imbalance_delta_bits = std::max(22, ro.imbalance_delta_bits);
            }
            try {
                info = chol ? f.cholesky() : f.lu();
            } catch (const std::bad_alloc &) {
                return -2;
            }
            if (info < 0) return info;
            if (used_fp32) *used_fp32 = f.used_fp32.load(std::memory_order_relaxed);
            matrix.copy_back();
        }
    }

    prof.actual_trailing_backend = prof.trailing_gpu_calls ? OZAKI_BACKEND_METAL
                                 : prof.trailing_cpu_calls ? ro.cpu_trailing() : ro.trailing_backend;
    prof.total_ms = elapsed(start);
    if (out_info) *out_info = info;
    if (profile) *profile = prof;
    return info;
}

} // namespace ozaki_metal_solver_detail

void ozaki_solver_options_init(ozaki_solver_options_t *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->nb                = ozaki_metal_solver_detail::kDefaultSolverNb;
    opts->s                 = 16;
    opts->scale_mode        = OZAKI_SCALE_FAST;
    opts->crt_mode          = OZAKI_CRT_LIMB16;
    opts->panel_backend     = OZAKI_BACKEND_AUTO; /* 0 => solver CPU override or Option A */
    opts->trailing_backend  = OZAKI_BACKEND_METAL;
    opts->lookahead         = 1;
    opts->chol_mode         = OZAKI_CHOL_GPU_DSYRK;
    opts->syrk_leaf         = 0;
    opts->gpu_min_trailing  = ozaki_metal_solver_detail::kDefaultGpuMinTrailing;
    opts->tile_swizzle_log2 = 0;
}

void ozaki_solver_set_hybrid_trailing(int, ozaki_hybrid_cpu_mode_t, double) {}

void ozaki_solver_get_hybrid_trailing(
    int *out_enabled, ozaki_hybrid_cpu_mode_t *out_cpu_mode, double *out_ratio) {
    if (out_enabled) *out_enabled = 0;
    if (out_cpu_mode) *out_cpu_mode = OZAKI_HYBRID_CPU_AUTO;
    if (out_ratio) *out_ratio = 0.15;
}

void ozaki_zsolver_options_init(ozaki_zsolver_options_t *opts) {
    if (!opts) return;
    opts->nb                   = 0;
    opts->s                    = 0;
    opts->scale_mode           = OZAKI_SCALE_FAST;
    opts->zgemm_algo           = OZAKI_ZGEMM_ALGO_AUTO;
    opts->imbalance_delta_bits = 12;
    opts->panel_backend        = OZAKI_BACKEND_AUTO;
    opts->trailing_backend     = OZAKI_BACKEND_METAL;
    opts->lookahead            = 1;
    opts->her_leaf             = 0;
    opts->gpu_min_trailing     = 256;
    opts->tile_swizzle_log2    = 0;
    opts->pad0                 = 0;
}

int ozaki_metal_dgetrf(
    ozaki_metal_ctx_t *ctx, int n, double *a, int lda, int *ipiv,
    const ozaki_solver_options_t *opts, ozaki_solver_profile_t *profile) {
    return ozaki_metal_solver_detail::factor(ctx, false, n, n, a, lda, ipiv, opts, nullptr, profile);
}

int ozaki_metal_dpotrf(
    ozaki_metal_ctx_t *ctx, int n, double *a, int lda,
    const ozaki_solver_options_t *opts, ozaki_solver_profile_t *profile) {
    return ozaki_metal_solver_detail::factor(ctx, true, n, n, a, lda, nullptr, opts, nullptr, profile);
}

int ozaki_metal_zgetrf(
    ozaki_metal_ctx_t *ctx, int m, int n, ozaki_complex64_t *a, int lda, int *ipiv,
    const ozaki_zsolver_options_t *opts, int *info, ozaki_zsolver_profile_t *profile) {
    return ozaki_metal_solver_detail::factor(ctx, false, m, n, a, lda, ipiv, opts, info, profile);
}

int ozaki_metal_zpotrf(
    ozaki_metal_ctx_t *ctx, int n, ozaki_complex64_t *a, int lda,
    const ozaki_zsolver_options_t *opts, int *info, ozaki_zsolver_profile_t *profile) {
    return ozaki_metal_solver_detail::factor(ctx, true, n, n, a, lda, nullptr, opts, info, profile);
}
