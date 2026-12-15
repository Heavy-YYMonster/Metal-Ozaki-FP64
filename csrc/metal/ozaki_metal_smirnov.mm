#include "ozaki_metal_fastmm_execute.h"
#include "../ozaki_matrix_span.h"
#include "ozaki_cpu_blas.h"
#include <algorithm>

using namespace ozaki_fastmm_host;

namespace {

template <class T>
int standard(ozaki_metal_ctx_t *ctx, const Problem<T> &x, uint64_t budget,
             ozaki_smirnov_info_t *info) {
    constexpr bool z = Problem<T>::complex;
    std::conditional_t<z, ozaki_metal_zgemm_options_t, ozaki_metal_gemm_options_t> opts{};
    std::conditional_t<z, ozaki_metal_zgemm_info_t, ozaki_metal_gemm_info_t> result{};
    if constexpr (z) {
        ozaki_zgemm_options_init(&opts);
        opts.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        opts.imbalance_delta_bits = 0;
    } else {
        ozaki_metal_gemm_options_init(&opts);
    }
    opts.s = x.s;
    opts.scale_mode = OZAKI_SCALE_FAST;
    opts.crt_mode = OZAKI_CRT_LIMB16;
    opts.backend = OZAKI_BACKEND_METAL;
    auto call = [&](auto gemm) {
        return gemm(ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, x.d.m, x.d.n, x.d.k,
                    x.alpha, x.a, x.lda, x.b, x.ldb, x.beta, x.c, x.ldc, &opts, budget, &result);
    };
    int rc;
    if constexpr (z) rc = call(ozaki_metal_zgemm_blas_budgeted);
    else rc = call(ozaki_metal_dgemm_blas_budgeted);
    if (rc == 0 && info) {
        const auto &p = result.profile;
        *info = {};
        info->gemm_ms = p.gemm_gpu_ms > 0 ? p.gemm_gpu_ms : p.gemm_wall_ms;
        info->total_workspace_bytes = std::max(p.workspace_bytes, p.workspace_reserved_bytes);
        info->standard_slices_used = z ? 2 * x.s : x.s;
    }
    return rc;
}

template <class T>
bool span(const T *x, int rows, int cols, int ld, size_t &bytes) {
    return x && ld >= cols && ozaki_matrix_span_bytes(rows, cols, ld, sizeof(T), &bytes) &&
           bytes <= UINTPTR_MAX - reinterpret_cast<uintptr_t>(x);
}

template <class T>
int run(ozaki_metal_ctx_t *ctx, const Problem<T> &x, ozaki_fastmm_algo_t algo,
        ozaki_smirnov_info_t *info) {
    constexpr bool z = Problem<T>::complex;
    const auto [m, n, k] = x.d;
    if (!ctx || m < 0 || n < 0 || k < 0 || x.s <= 0 ||
        x.s > (z ? OZAKI_Z2M_MAX_MODULI : OZAKI_MAX_MODULI) ||
        algo < OZAKI_FASTMM_ALGO_AUTO || algo > OZAKI_FASTMM_ALGO_SMIRNOV) return -1;
    if (info) {
        info->algo_used = algo == OZAKI_FASTMM_ALGO_AUTO ? OZAKI_FASTMM_ALGO_SMIRNOV : algo;
        info->tensor_rank = algo == OZAKI_FASTMM_ALGO_WINOGRAD ? 7 : 40;
    }
    if (!m || !n) return 0;
    size_t a_bytes, b_bytes, c_bytes;
    if (!span(x.c, m, n, x.ldc, c_bytes) || !finite_value(x.alpha) || !finite_value(x.beta))
        return -1;
    if (!k || zero(x.alpha)) {
        if (!zero(x.beta) && !all_finite(x.c, m, n, x.ldc)) return -1;
        // Match the ordinary Metal BLAS zero-product path, including signed zeros.
        if constexpr (z) {
            return ozaki_cpu_neon_zgemm(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                        m, n, k, x.alpha, nullptr, 1, nullptr, 1,
                                        x.beta, x.c, x.ldc);
        } else {
            return ozaki_cpu_neon_scale_c(OZAKI_ROW_MAJOR, m, n, x.beta, x.c, x.ldc);
        }
    }
    auto conflicts = [&](const T *ptr, int rows, int cols, int ld, size_t &bytes) {
        return !span(ptr, rows, cols, ld, bytes) ||
               ozaki_matrices_overlap_strided(x.c, x.d.m, x.d.n, x.ldc, c_bytes,
                                              ptr, rows, cols, ld, bytes, sizeof(T));
    };
    if (conflicts(x.a, m, k, x.lda, a_bytes) || conflicts(x.b, k, n, x.ldb, b_bytes)) return -1;

    Runtime rt{};
    const auto state = get_or_create_state(ctx, rt, z);
    if (!state) return -3;
    uint64_t budget;
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        @autoreleasepool {
            // Padding may overlap. In that case stage only C to keep distinct
            // read and write buffers even when all three spans are page-aligned.
            const bool stage_c = ozaki_mtl_ranges_overlap(x.c, c_bytes, x.a, a_bytes) ||
                                 ozaki_mtl_ranges_overlap(x.c, c_bytes, x.b, b_bytes);
            const Direct direct = {
                ozaki_mtl_wrap_nocopy_buffer(rt.dev, x.a, a_bytes),
                ozaki_mtl_wrap_nocopy_buffer(rt.dev, x.b, b_bytes),
                stage_c ? nil : ozaki_mtl_wrap_nocopy_buffer(rt.dev, x.c, c_bytes)
            };
            const auto reserve = compute_fastmm_ts_reserve(state.get(), info != nullptr);
            const auto limits = limits_for(ctx, rt, reserve, !direct.a, !direct.b, !direct.c);
            budget = limits.budget();
            const auto plan = select_plan(algo, x.d, x.s, z, limits);
            if (plan.kind == Execution::OutOfMemory) return -2;
            if (plan.kind != Execution::DelegateStandard) {
                FastMMWorkspace workspace(*state, limits);
                if (workspace.prepare(plan)) {
                    const ExecutionContext op{rt, *state, limits, plan, direct, workspace, info};
                    const int rc = op.execute(x);
                    if (rc != -2 || algo != OZAKI_FASTMM_ALGO_AUTO) return rc;
                } else if (algo != OZAKI_FASTMM_ALGO_AUTO) {
                    return -2;
                }
            }
            state->trim();
        }
    }
    // The budgeted BLAS path may trim peer workspaces. Never enter it with
    // the FastMM state locked or caller-owned NoCopy views still retained.
    return standard(ctx, x, budget, info);
}

template <class T>
int dispatch(ozaki_metal_ctx_t *ctx, Problem<T> job, ozaki_fastmm_algo_t algo,
             ozaki_smirnov_info_t *info) {
    const OzakiCpuScope cpu(ozaki_metal_resource_profile(ctx));
    const double start = now_ms();
    if (!job.s) job.s = Problem<T>::complex ? 18 : 16;
    if (info) *info = {};
    int rc;
    try {
        rc = run(ctx, job, algo, info);
    } catch (const std::bad_alloc &) {
        rc = -2;
    }
    if (info) {
        if (rc) *info = {};
        else info->total_ms = now_ms() - start;
    }
    return rc;
}

} // namespace

extern "C" {

const char *ozaki_fastmm_algo_name(ozaki_fastmm_algo_t algo) {
    switch (algo) {
        case OZAKI_FASTMM_ALGO_AUTO: return "auto";
        case OZAKI_FASTMM_ALGO_WINOGRAD: return "winograd";
        case OZAKI_FASTMM_ALGO_SMIRNOV: return "smirnov";
        default: return "unknown";
    }
}

void ozaki_smirnov_active_tile(const ozaki_metal_ctx_t *ctx, int *m, int *n) {
    Runtime rt{};
    if (ctx) ozaki_metal_get_zgemm_runtime(ctx, &rt);
    if (m) *m = std::max(rt.tile_m, 32);
    if (n) *n = std::max(rt.tile_n, 32);
}

uint64_t ozaki_smirnov_estimate_extra_scratch_bytes(
    int M, int N, int K, int s, int tile_m, int tile_n, int z) {
    const bool apple10 = tile_m >= 64 || tile_n >= 64;
    const Limits limits{tile_m, tile_n, apple10 ? 65536 : 1024, apple10,
                        OZAKI_RESOURCE_PROFILE_PERFORMANCE, 48ULL << 30, 32ULL << 30,
                        UINT64_MAX, 0, 0, false, false, false};
    if (!s) s = z ? 18 : 16;
    return select_plan(OZAKI_FASTMM_ALGO_SMIRNOV, {M, N, K}, s, z, limits).scratch;
}

uint64_t ozaki_fastmm_estimate_extra_scratch_bytes_ctx(
    const ozaki_metal_ctx_t *ctx, int M, int N, int K, int s, int z, ozaki_fastmm_algo_t algo) {
    Runtime rt{};
    if (!ctx || ozaki_metal_get_zgemm_runtime(ctx, &rt) != 0) return 0;
    const auto limits = limits_for(ctx, rt, counter_bytes, false, false, false);
    if (!s) s = z ? 18 : 16;
    return select_plan(algo, {M, N, K}, s, z, limits).scratch;
}

int ozaki_metal_dgemm_fastmm(
    ozaki_metal_ctx_t *ctx, int M, int N, int K,
    double alpha, const double *A, int lda, const double *B, int ldb,
    double beta, double *C, int ldc, int s, ozaki_fastmm_algo_t algo, ozaki_smirnov_info_t *info) {
    const Problem<double> job{{M, N, K}, alpha, A, lda, B, ldb, beta, C, ldc, s};
    return dispatch(ctx, job, algo, info);
}

int ozaki_metal_zgemm_2m_fastmm(
    ozaki_metal_ctx_t *ctx, int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda, const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc, int s,
    ozaki_fastmm_algo_t algo, ozaki_smirnov_info_t *info) {
    const Problem<ozaki_complex64_t> job{{M, N, K}, alpha, A, lda, B, ldb, beta, C, ldc, s};
    return dispatch(ctx, job, algo, info);
}

int ozaki_metal_dgemm_smirnov(
    ozaki_metal_ctx_t *ctx,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc,
    int s,
    ozaki_smirnov_info_t *out_info)
{
    return ozaki_metal_dgemm_fastmm(
        ctx, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, s,
        OZAKI_FASTMM_ALGO_AUTO, out_info);
}

int ozaki_metal_zgemm_2m_smirnov(
    ozaki_metal_ctx_t *ctx,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    int s,
    ozaki_smirnov_info_t *out_info)
{
    return ozaki_metal_zgemm_2m_fastmm(
        ctx, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, s,
        OZAKI_FASTMM_ALGO_AUTO, out_info);
}

} /* extern "C" */
