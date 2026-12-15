#include "ozaki_metal_zgemm_2m.h"
#include "ozaki_metal_zgemm_4m.h"
#include "ozaki_metal_zgemm_encode.h"
#include <cerrno>
#include <strings.h>

namespace ozaki_zgemm_host {

void z_init_info(ozaki_metal_zgemm_info_t *info) {
    if (!info) return;
    ozaki_metal_stage_event_t *events = info->profile.events;
    const size_t cap = info->profile.event_capacity;
    *info = {};
    info->profile.events = events;
    info->profile.event_capacity = cap;
    info->profile.actual_scale_backend = -1;
    info->profile.actual_encode_backend = -1;
    info->profile.actual_crt_backend = -1;
    info->profile.actual_crt_mode = -1;
}

bool z_resolve_options(
    const ozaki_metal_zgemm_options_t *options, ResolvedZgemmOptions &out) {
    ozaki_metal_zgemm_options_t opt;
    if (options) opt = *options;
    else ozaki_zgemm_options_init(&opt);
    if (opt.zgemm_algo < OZAKI_ZGEMM_ALGO_AUTO || opt.zgemm_algo > OZAKI_ZGEMM_ALGO_4M ||
        (opt.zgemm_algo == OZAKI_ZGEMM_ALGO_2M && opt.s > OZAKI_Z2M_MAX_MODULI) ||
        opt.imbalance_delta_bits < 0 || !out.resolve(opt)) return false;

    out.raw_s = opt.s;
    out.s_2m = opt.zgemm_algo == OZAKI_ZGEMM_ALGO_4M || opt.s > OZAKI_Z2M_MAX_MODULI
        ? 0 : (opt.s ? opt.s : 18);
    // AUTO through s=18 falls back to the primary real setting; larger s is preserved.
    if (opt.zgemm_algo == OZAKI_ZGEMM_ALGO_4M) out.s_4m = opt.s ? opt.s : 16;
    else if (opt.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) out.s_4m = std::max(opt.s, 16);
    else out.s_4m = opt.s <= 18 ? 16 : opt.s;
    out.zgemm_algo = opt.zgemm_algo;
    out.imbalance_delta_bits = opt.imbalance_delta_bits;
    out.collect_timeline = opt.collect_timeline;
    return true;
}

int z_resolve_effective_swizzle(
    int supports_apple10, int requested, bool specified,
    int m, int n, int tile_m, int tile_n) {
    if (specified || requested > 0) return requested;
    return ozaki::default_swizzle(supports_apple10, m, n, tile_m, tile_n);
}

int z_resolve_safe_k_block(int max_safe_k_block) {
    int cap = (max_safe_k_block >= 32) ? max_safe_k_block : 1024;
    int kb = (cap / 32) * 32;
    return (kb >= 32) ? kb : 32;
}

} // namespace ozaki_zgemm_host

using namespace ozaki_zgemm_host;

int ozaki_metal_zgemm_blas_budgeted(
    ozaki_metal_ctx_t *ctx,
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    const ozaki_metal_zgemm_options_t *options,
    uint64_t ws_budget_bytes,
    ozaki_metal_zgemm_info_t *out_info) {
    const uint64_t start_ns = ozaki_mtl_now_ns();
    z_init_info(out_info);
    if (!ctx) return -1;
    const OzakiCpuScope cpu(ozaki_metal_resource_profile(ctx));
    const OzakiBudgetedDelegationGuard budget_guard(ctx, ws_budget_bytes < UINT64_MAX);

    const bool ab_needed = !(alpha.re == 0.0 && alpha.im == 0.0) && (K > 0);
    ZBlasLayout layout = {};
    ResolvedZgemmOptions ro = {};
    if (!layout.init(order, trans_a, trans_b, M, N, K, lda, ldb, ldc, ab_needed) ||
        !z_resolve_options(options, ro)) {
        return -1;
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
    size_t b_span_bytes = 0;
    if (!A || !B ||
        !ZBlasLayout::span(layout.a_phys_outer, layout.a_phys_inner, lda, &a_span_bytes) ||
        !ZBlasLayout::span(layout.b_phys_outer, layout.b_phys_inner, ldb, &b_span_bytes)) {
        return -1;
    }
    if (ZBlasLayout::overlaps(C, layout.c_phys_outer, layout.c_phys_inner, ldc, c_span_bytes,
                                   A, layout.a_phys_outer, layout.a_phys_inner, lda, a_span_bytes) ||
        ZBlasLayout::overlaps(C, layout.c_phys_outer, layout.c_phys_inner, ldc, c_span_bytes,
                                   B, layout.b_phys_outer, layout.b_phys_inner, ldb, b_span_bytes)) {
        return -1;
    }

    const int supports_apple10 = ozaki_metal_supports_apple10(ctx);
    bool fell_back_nonfinite = false;
    const int target_backend = ro.target(supports_apple10, M, N, K, alpha, beta, fell_back_nonfinite);
    const bool is_auto = (ro.requested_backend == OZAKI_BACKEND_AUTO);

    if (ws_budget_bytes < UINT64_MAX) {
        ozaki_metal_trim_gemm_workspace_internal(ctx);
        ozaki_metal_zgemm_trim_workspace_internal(ctx);
    }

    if (target_backend == OZAKI_BACKEND_METAL) {
        int rc = 0;
        const bool try_2m = (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) ||
                            (ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO && ro.s_2m > 0);
        if (try_2m) {
            ozaki_metal_zgemm_runtime_t rt = {};
            ZgemmMetalState *st = z_ensure_state(ctx, rt);
            if (!st) return -3;

            rc = run_zgemm_2m_gpu(
                ctx, rt, st, layout, M, N, K,
                alpha, A, lda, a_span_bytes,
                B, ldb, b_span_bytes,
                nullptr, beta, C, ldc, c_span_bytes,
                ro, start_ns, out_info, ws_budget_bytes);
            if (rc == 0) return 0;
            if (rc == kZgemmImbalanced && ro.zgemm_algo == OZAKI_ZGEMM_ALGO_AUTO) {
                z_init_info(out_info);
                rc = (ws_budget_bytes < UINT64_MAX) ? -2 : run_zgemm_4m_gpu(
                    ctx, layout, M, N, K, alpha, A, lda, a_span_bytes,
                    B, ldb, b_span_bytes, nil, nullptr, beta, C, ldc, c_span_bytes,
                    ro, true /* fell_back_imbalance */, start_ns, out_info);
                if (rc == 0) return 0;
            }
        } else {
            rc = (ws_budget_bytes < UINT64_MAX) ? -2 : run_zgemm_4m_gpu(
                ctx, layout, M, N, K, alpha, A, lda, a_span_bytes,
                B, ldb, b_span_bytes, nil, nullptr, beta, C, ldc, c_span_bytes,
                ro, false /* fell_back_imbalance */, start_ns, out_info);
            if (rc == 0) return 0;
        }

        z_init_info(out_info);
        if (rc != kZgemmNonFinite) {
            /* Never leak positive internal sentinels (e.g. kZgemmImbalanced) from public API. */
            return (rc < 0) ? rc : -1;
        }
        if (!is_auto) {
            return -1; /* Explicit METAL rejects non-finite without modifying C */
        }
        fell_back_nonfinite = true;
    }

    return ro.run_cpu(order, trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb,
                      beta, C, ldc, fell_back_nonfinite, start_ns, out_info);
}

int ozaki_metal_zgemm_blas(
    ozaki_metal_ctx_t *ctx,
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    const ozaki_metal_zgemm_options_t *options,
    ozaki_metal_zgemm_info_t *out_info) {
    return ozaki_metal_zgemm_blas_budgeted(
        ctx, order, trans_a, trans_b, M, N, K,
        alpha, A, lda, B, ldb, beta, C, ldc,
        options, UINT64_MAX, out_info);
}
