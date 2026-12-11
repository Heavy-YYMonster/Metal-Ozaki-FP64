#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include "ozaki_zsolver.h"
#include "ozaki_metal_internal.h"
#include "ozaki_metal_common.h"
#include "ozaki_metal_zgemm_shared.h"
#include "../sme/ozaki_sme_internal.h"
#include "../ozaki_cpu_threads.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <strings.h>
#include <unistd.h>
#include <utility>
#include <vector>

#if defined(__APPLE__) && defined(__aarch64__)
#include <arm_neon.h>
#endif

extern "C" {
int ozaki_sme_neon_zgetrf_panel_fp32_guarded(
    int m, int n, ozaki_complex64_t *A, int lda, int *ipiv);
int ozaki_sme_neon_zpotrf_lower_fp32_guarded(
    int n, ozaki_complex64_t *A, int lda);
int ozaki_sme_neon_zherk_lower_fp32_guarded(
    int n, int k, double alpha, const ozaki_complex64_t *A, int lda,
    double beta, ozaki_complex64_t *C, int ldc);
int ozaki_sme_neon_ztrsm_right_lower_conjtrans_fp32_guarded(
    int m, int n, const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *B, int ldb);
int ozaki_sme_neon_ztrtri_lower_fp32_guarded(
    int n, int unit_diag,
    const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *W, int ldw,
    double cond_limit,
    double *out_cond_est);
}

namespace {

static std::atomic<uint64_t> g_zfp32_lu_att{0};
static std::atomic<uint64_t> g_zfp32_lu_acc{0};
static std::atomic<uint64_t> g_zfp32_lu_rej{0};
static std::atomic<uint64_t> g_zfp32_chol_att{0};
static std::atomic<uint64_t> g_zfp32_chol_acc{0};
static std::atomic<uint64_t> g_zfp32_chol_rej{0};

/* Strictly gate guarded FP32 LU panel to low-s IR:
 * - Hard ceiling: NEVER enabled on direct ozaki_metal_zgetrf, s >= 13, or s_fallback = 18.
 * - auto (default): enabled for s <= 10 so medium-s IR (s = 11..14) preserves full FP64 panel precision.
 * - Explicit env =1/on/true: enables for any IR primary s <= 12 for A/B sweeps. */
static bool zsolver_resolve_lu_fp32_panel(
    bool is_ir_primary, int s_moduli, bool force_disable) {
    if (force_disable || !is_ir_primary || s_moduli <= 0 || s_moduli > 12) {
        return false;
    }
    const bool auto_enable = (s_moduli <= 10);
    bool enable = auto_enable;
    const char *env = std::getenv("OZAKI_ZGETRF_FP32_PANEL");
    if (env && env[0] != '\0') {
        if (strcasecmp(env, "0") == 0 || strcasecmp(env, "off") == 0 || strcasecmp(env, "false") == 0) {
            enable = false;
        } else if (strcasecmp(env, "1") == 0 || strcasecmp(env, "on") == 0 || strcasecmp(env, "true") == 0) {
            enable = true;
        } else if (strcasecmp(env, "auto") == 0) {
            enable = auto_enable;
        }
    }
    return enable;
}

/* Strictly gate guarded FP32 Cholesky CPU primitives to low-s IR:
 * - Hard ceiling: NEVER enabled on direct ozaki_metal_zpotrf, s >= 13, or s_fallback = 18.
 * - auto (default): mode 1 for s <= 10 so medium-s IR (s = 11..14) preserves full FP64 panels.
 * - Explicit env =1/on/true (all FP32) or =2/trsm (FP32 trsm+herk, FP64 zpotrf) forces any s <= 12. */
static int zsolver_resolve_chol_fp32_cpu(
    bool is_ir_primary, int s_moduli, bool force_disable) {
    if (force_disable || !is_ir_primary || s_moduli <= 0 || s_moduli > 12) {
        return 0;
    }
    const int auto_mode = (s_moduli <= 10) ? 1 : 0;
    int mode = auto_mode;
    const char *env = std::getenv("OZAKI_ZPOTRF_FP32_CPU");
    if (env && env[0] != '\0') {
        if (strcasecmp(env, "0") == 0 || strcasecmp(env, "off") == 0 || strcasecmp(env, "false") == 0) {
            mode = 0;
        } else if (strcasecmp(env, "1") == 0 || strcasecmp(env, "on") == 0 || strcasecmp(env, "true") == 0) {
            mode = 1;
        } else if (strcasecmp(env, "2") == 0 || strcasecmp(env, "trsm") == 0) {
            mode = 2;
        } else if (strcasecmp(env, "auto") == 0) {
            mode = auto_mode;
        }
    }
    return mode;
}

static int zsolver_run_lu_panel(
    bool use_fp32, int fp32_min_m, int m, int n, ozaki_complex64_t *P, int ld, int *ipiv,
    bool *out_used_fp32) {
    if (use_fp32 && m >= fp32_min_m && n >= 32) {
        g_zfp32_lu_att.fetch_add(1u, std::memory_order_relaxed);
        const int fprc = ozaki_sme_neon_zgetrf_panel_fp32_guarded(m, n, P, ld, ipiv);
        if (fprc == 0) {
            g_zfp32_lu_acc.fetch_add(1u, std::memory_order_relaxed);
            if (out_used_fp32) *out_used_fp32 = true;
            return 0;
        }
        if (fprc < 0) return fprc;
        g_zfp32_lu_rej.fetch_add(1u, std::memory_order_relaxed);
    }
    return ozaki_sme_neon_zgetrf_panel(m, n, P, ld, ipiv);
}

static int zsolver_run_potrf_lower(
    int fp32_mode, int n, ozaki_complex64_t *A, int lda,
    std::atomic<bool> *out_used_fp32) {
    if (fp32_mode == 1 && n >= 64) {
        g_zfp32_chol_att.fetch_add(1u, std::memory_order_relaxed);
        const int fprc = ozaki_sme_neon_zpotrf_lower_fp32_guarded(n, A, lda);
        if (fprc == 0) {
            g_zfp32_chol_acc.fetch_add(1u, std::memory_order_relaxed);
            if (out_used_fp32) out_used_fp32->store(true, std::memory_order_relaxed);
            return 0;
        }
        if (fprc < 0) return fprc;
        g_zfp32_chol_rej.fetch_add(1u, std::memory_order_relaxed);
    }
    return ozaki_sme_neon_zpotrf_lower(n, A, lda);
}

static int zsolver_run_herk_lower(
    int fp32_mode, int n, int k, double alpha,
    const ozaki_complex64_t *A, int lda, double beta,
    ozaki_complex64_t *C, int ldc,
    std::atomic<bool> *out_used_fp32) {
    if (fp32_mode >= 1 && n >= 64 && k >= 32) {
        g_zfp32_chol_att.fetch_add(1u, std::memory_order_relaxed);
        const int fprc = ozaki_sme_neon_zherk_lower_fp32_guarded(
            n, k, alpha, A, lda, beta, C, ldc);
        if (fprc == 0) {
            g_zfp32_chol_acc.fetch_add(1u, std::memory_order_relaxed);
            if (out_used_fp32) out_used_fp32->store(true, std::memory_order_relaxed);
            return 0;
        }
        if (fprc < 0) return fprc;
        g_zfp32_chol_rej.fetch_add(1u, std::memory_order_relaxed);
    }
    return ozaki_sme_neon_zherk_lower(n, k, alpha, A, lda, beta, C, ldc);
}

static int zsolver_run_trsm_right(
    int fp32_mode, int m, int n,
    const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *B, int ldb,
    std::atomic<bool> *out_used_fp32) {
    if (fp32_mode >= 1 && m >= 64 && n >= 64) {
        g_zfp32_chol_att.fetch_add(1u, std::memory_order_relaxed);
        const int fprc = ozaki_sme_neon_ztrsm_right_lower_conjtrans_fp32_guarded(
            m, n, L, ldl, B, ldb);
        if (fprc == 0) {
            g_zfp32_chol_acc.fetch_add(1u, std::memory_order_relaxed);
            if (out_used_fp32) out_used_fp32->store(true, std::memory_order_relaxed);
            return 0;
        }
        if (fprc < 0) return fprc;
        g_zfp32_chol_rej.fetch_add(1u, std::memory_order_relaxed);
    }
    return ozaki_sme_neon_ztrsm_right_lower_conjtrans(m, n, L, ldl, B, ldb);
}

static constexpr int kDefaultGpuMinTrailing = 256;
static constexpr int kDefaultNbPreApple10 = 256;
static constexpr int kApple10AutoMinN = 1024;
static constexpr uint64_t kApple10GpuMinComplexFlops = 8ULL * 384ULL * 384ULL * 384ULL;

struct ResolvedZSolverOptions {
    int  nb;
    bool adaptive_nb;
    int  s;
    int  scale_mode;
    int  zgemm_algo;
    int  imbalance_delta_bits;
    int  panel_backend;
    int  trailing_backend;
    bool trailing_was_auto;
    int  lookahead;
    int  her_leaf;
    int  gpu_min_trailing;
    bool gpu_min_is_default;
    int  tile_swizzle_log2;
};

static int zsolver_parse_int_env(const char *name, int def_val, int lo, int hi) {
    const char *val = std::getenv(name);
    if (!val || !val[0]) return def_val;
    char *end = nullptr;
    long v = std::strtol(val, &end, 10);
    if (!end || *end != '\0' || v < lo || v > hi) return def_val;
    return static_cast<int>(v);
}

static int zsolver_parse_nb_env(const char *name) {
    return zsolver_parse_int_env(name, 0, 64, 4096);
}

/* Opt-in per-step critical-path trace (OZAKI_ZSOLVER_TRACE=1 -> stderr), zero cost when unset. */
static bool zsolver_trace_enabled(void) {
    return zsolver_parse_int_env("OZAKI_ZSOLVER_TRACE", 0, 0, 1) != 0;
}

static int zsolver_step_nb(
    bool adaptive_nb, bool is_chol, int s_moduli, int base_nb, int rem, int total_n, int cur_k,
    bool chol_fp32_active = false) {
    if (!adaptive_nb) {
        return std::min(base_nb, rem);
    }
    const int env_step0_gen = (cur_k == 0) ? zsolver_parse_nb_env("OZAKI_ZSOLVER_STEP0_NB") : 0;
    const int env_main_gen  = zsolver_parse_nb_env("OZAKI_ZSOLVER_MAIN_NB");
    const int env_step0_chol = (is_chol && cur_k == 0) ? zsolver_parse_nb_env("OZAKI_ZSOLVER_CHOL_STEP0_NB") : 0;
    const int env_main_chol  = is_chol ? zsolver_parse_nb_env("OZAKI_ZSOLVER_CHOL_MAIN_NB") : 0;
    const int env_step0 = (env_step0_chol > 0) ? env_step0_chol : env_step0_gen;
    const int env_main  = (env_main_chol > 0) ? env_main_chol : env_main_gen;
    int nb = kDefaultNbPreApple10;
    if (total_n < 1536) {
        nb = 256;
    } else if (total_n < 6144) {
        nb = (rem >= 1024) ? 512 : 256;
    } else if (is_chol) {
        /* Large Cholesky (N >= 6144) with native GPU ZHERK + ZL21Lease reuse:
         * Step-0 nb=512 slashes un-overlapped startup (-140ms on M5 Pro 16K!).
         * Low-s IR Cholesky (s <= 12):
         *   - With guarded FP32 SME+NEON CPU panels (default for s <= 10): main_nb=1024.
         *   - With FP64 CPU panels (s=11..12 auto or OZAKI_ZPOTRF_FP32_CPU=0): main_nb=640.
         * Direct full-s Cholesky (s >= 13) keeps main_nb=1024. */
        const int def_main_nb = (s_moduli > 0 && s_moduli <= 12)
            ? (chol_fp32_active ? 1024 : 640)
            : 1024;
        const int main_nb = (env_main > 0) ? env_main : def_main_nb;
        const int step0_nb = (env_step0 > 0) ? env_step0 : 512;
        if (cur_k == 0) {
            nb = step0_nb;
        } else if (rem >= 6144) {
            nb = main_nb;
        } else if (rem >= 1536) {
            nb = std::min(512, main_nb);
        } else {
            nb = 256;
        }
    } else {
        /* Large LU uses 1024-wide main steps; low-s IR at N >= 12288 starts with Step-0 nb=512
         * to slash the un-overlapped Step-0 panel + A_strip startup bubble (~55-65 ms on 16K!). */
        const int main_nb = (env_main > 0) ? env_main : 1024;
        const int def_step0 = (total_n >= 12288 && s_moduli > 0 && s_moduli <= 12) ? 512 : main_nb;
        if (cur_k == 0) {
            nb = (env_step0 > 0) ? env_step0 : def_step0;
        } else if (rem >= 3072) {
            nb = main_nb;
        } else if (rem >= 1024) {
            nb = std::min(512, main_nb);
        } else {
            nb = 256;
        }
    }
    return std::min(nb, rem);
}

static bool zsolver_resolve_options(
    const ozaki_metal_ctx_t *ctx,
    int total_n,
    bool is_chol,
    const ozaki_zsolver_options_t *opts,
    ResolvedZSolverOptions &out) {
    ozaki_zsolver_options_t raw;
    if (opts) {
        raw = *opts;
    } else {
        ozaki_zsolver_options_init(&raw);
    }

    if (raw.pad0 != 0) return false;
    if (raw.nb < 0) return false;
    if (raw.scale_mode != OZAKI_SCALE_FAST && raw.scale_mode != OZAKI_SCALE_ACCU) return false;
    if (raw.zgemm_algo != OZAKI_ZGEMM_ALGO_AUTO &&
        raw.zgemm_algo != OZAKI_ZGEMM_ALGO_2M &&
        raw.zgemm_algo != OZAKI_ZGEMM_ALGO_4M) {
        return false;
    }
    if (raw.zgemm_algo == OZAKI_ZGEMM_ALGO_2M) {
        if (raw.s < 0 || raw.s > OZAKI_Z2M_MAX_MODULI) return false;
    } else {
        if (raw.s < 0 || raw.s > OZAKI_MAX_MODULI) return false;
    }
    if (raw.imbalance_delta_bits < 0) return false;
    if (raw.lookahead != 0 && raw.lookahead != 1) return false;
    if (raw.her_leaf < 0) return false;
    if (raw.gpu_min_trailing < 0) return false;
    if (raw.tile_swizzle_log2 < 0 || raw.tile_swizzle_log2 > 4) return false;

    const bool has_sme = (ozaki_cpu_sme_neon_available() != 0);
    int p_backend = raw.panel_backend;
    if (p_backend == OZAKI_BACKEND_AUTO) {
        p_backend = has_sme ? OZAKI_BACKEND_CPU_SME_NEON : OZAKI_BACKEND_CPU_NEON;
    } else if (p_backend != OZAKI_BACKEND_CPU_NEON && p_backend != OZAKI_BACKEND_CPU_SME_NEON) {
        return false;
    }

    const bool is_apple10 = (ctx != nullptr && ozaki_metal_supports_apple10(ctx) != 0);
    const bool trailing_was_auto = (raw.trailing_backend == OZAKI_BACKEND_AUTO);
    int t_backend = raw.trailing_backend;
    if (trailing_was_auto) {
        if (is_apple10 && total_n >= kApple10AutoMinN) {
            t_backend = OZAKI_BACKEND_METAL;
        } else {
            t_backend = p_backend;
        }
    } else if (t_backend != OZAKI_BACKEND_METAL &&
               t_backend != OZAKI_BACKEND_CPU_NEON &&
               t_backend != OZAKI_BACKEND_CPU_SME_NEON) {
        return false;
    }

    const bool use_adaptive_nb =
        (raw.nb == 0) && is_apple10 && (t_backend == OZAKI_BACKEND_METAL) && (total_n >= 1536);

    out = {};
    out.adaptive_nb = use_adaptive_nb;
    if (raw.s == 0) {
        out.s = (raw.zgemm_algo == OZAKI_ZGEMM_ALGO_4M) ? 16 : 18;
    } else {
        out.s = raw.s;
    }
    out.nb = use_adaptive_nb
        ? zsolver_step_nb(true, is_chol, out.s, kDefaultNbPreApple10, total_n, total_n, 0)
        : ((raw.nb == 0) ? kDefaultNbPreApple10 : raw.nb);
    out.scale_mode = raw.scale_mode;
    out.zgemm_algo = raw.zgemm_algo;
    out.imbalance_delta_bits = raw.imbalance_delta_bits;
    out.panel_backend = p_backend;
    out.trailing_backend = t_backend;
    out.trailing_was_auto = trailing_was_auto;
    out.lookahead = raw.lookahead;
    if (raw.her_leaf > 0) {
        out.her_leaf = raw.her_leaf;
    } else if (is_apple10 && t_backend == OZAKI_BACKEND_METAL && total_n >= 6144) {
        /* 1024-element diagonal leaf keeps all off-diag GPU tiles >= 1024x1024
         * (100% 16KB page-aligned NoCopy, ~2.5x fewer GPU calls) while the
         * direct 3-call SME zherk handles 1024x1024 leaves in ~3.5 ms overlapped! */
        out.her_leaf = 1024;
    } else if (is_apple10 && t_backend == OZAKI_BACKEND_METAL && total_n >= 2048) {
        out.her_leaf = 512;
    } else {
        out.her_leaf = std::min(std::max(out.nb, 256), 512);
    }
    out.gpu_min_trailing = raw.gpu_min_trailing;
    out.gpu_min_is_default = (opts == nullptr || raw.gpu_min_trailing >= kDefaultGpuMinTrailing);
    out.tile_swizzle_log2 = raw.tile_swizzle_log2;
    return true;
}

static ozaki_metal_zgemm_options_t make_zgemm_opts(const ResolvedZSolverOptions &ro) {
    ozaki_metal_zgemm_options_t opt;
    ozaki_zgemm_options_init(&opt);
    opt.s                    = ro.s;
    opt.scale_mode           = ro.scale_mode;
    opt.crt_mode             = OZAKI_CRT_LIMB16;
    opt.backend              = OZAKI_BACKEND_METAL;
    opt.cpu_fallback_backend = OZAKI_BACKEND_CPU_NEON;
    opt.zgemm_algo           = ro.zgemm_algo;
    opt.imbalance_delta_bits = ro.imbalance_delta_bits;
    opt.tile_swizzle_log2    = ro.tile_swizzle_log2;
    opt.collect_timeline     = OZAKI_METAL_TIMELINE_OFF;
    opt.auto_min_flops       = 0;
    return opt;
}

static bool z_trailing_uses_gpu(
    bool want_metal, bool is_apple10, const ResolvedZSolverOptions &ro,
    int m, int n, int k) {
    if (!want_metal || m <= 0 || n <= 0 || k <= 0) return false;
    if (m < ro.gpu_min_trailing || n < ro.gpu_min_trailing) return false;
    if (is_apple10 && ro.trailing_was_auto && ro.gpu_min_is_default) {
        const __uint128_t flops = static_cast<__uint128_t>(8) * m * n * k;
        return flops >= kApple10GpuMinComplexFlops;
    }
    return true;
}

/* ============================================================================
 * Fast Finiteness & Span Validation Helpers
 * ============================================================================ */

static inline bool z_col_all_finite_fast(const ozaki_complex64_t *p, int len) {
    const double *dp = reinterpret_cast<const double *>(p);
    const int dlen = len * 2;
#if defined(__APPLE__) && defined(__aarch64__)
    const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    uint64x2_t bad = vdupq_n_u64(0ULL);
    int i = 0;
    for (; i + 7 < dlen; i += 8) {
        const uint64x2_t v0 = vreinterpretq_u64_f64(vld1q_f64(dp + i));
        const uint64x2_t v1 = vreinterpretq_u64_f64(vld1q_f64(dp + i + 2));
        const uint64x2_t v2 = vreinterpretq_u64_f64(vld1q_f64(dp + i + 4));
        const uint64x2_t v3 = vreinterpretq_u64_f64(vld1q_f64(dp + i + 6));
        bad = vorrq_u64(bad, vceqq_u64(vandq_u64(v0, exp_mask), exp_mask));
        bad = vorrq_u64(bad, vceqq_u64(vandq_u64(v1, exp_mask), exp_mask));
        bad = vorrq_u64(bad, vceqq_u64(vandq_u64(v2, exp_mask), exp_mask));
        bad = vorrq_u64(bad, vceqq_u64(vandq_u64(v3, exp_mask), exp_mask));
    }
    for (; i + 1 < dlen; i += 2) {
        const uint64x2_t v0 = vreinterpretq_u64_f64(vld1q_f64(dp + i));
        bad = vorrq_u64(bad, vceqq_u64(vandq_u64(v0, exp_mask), exp_mask));
    }
    return (vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1)) == 0ULL;
#else
    for (int i = 0; i < dlen; ++i) {
        if (!std::isfinite(dp[i])) return false;
    }
    return true;
#endif
}

static bool z_rect_all_finite(int rows, int cols, const ozaki_complex64_t *A, int lda) {
    const size_t lda_sz = static_cast<size_t>(lda);
    if (rows <= 0 || cols <= 0) return true;
    if (static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) < 65536ULL || cols < 32) {
        for (int j = 0; j < cols; ++j) {
            if (!z_col_all_finite_fast(A + static_cast<size_t>(j) * lda_sz, rows)) return false;
        }
        return true;
    }
    std::atomic<bool> ok{true};
    std::atomic<bool> *ok_ptr = &ok;
    const int chunk = 32;
    const size_t nchunks = static_cast<size_t>((cols + chunk - 1) / chunk);
    ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
        if (!ok_ptr->load(std::memory_order_relaxed)) return;
        const int j0 = static_cast<int>(ch) * chunk;
        const int j1 = std::min(j0 + chunk, cols);
        for (int j = j0; j < j1; ++j) {
            if (!z_col_all_finite_fast(A + static_cast<size_t>(j) * lda_sz, rows)) {
                ok_ptr->store(false, std::memory_order_relaxed);
                return;
            }
        }
    });
    return ok.load(std::memory_order_relaxed);
}

/* Pre-flight non-finite check for Hermitian Cholesky when METAL trailing is requested:
 * - Strict lower off-diagonal (i > j): any NaN or +-Inf is rejected (-1, A untouched).
 * - Diagonal (i == j):
 *   * NaN, <= 0.0 (incl. -Inf), or nonzero finite Im(diag) are allowed past pre-flight
 *     so zpotrf returns exact 1-based info > 0.
 *   * +Inf real diagonal (with Im == 0) is rejected (-1, A untouched). */
static bool zchol_preflight_metal_ok(
    int n, const ozaki_complex64_t *A, int lda, bool &all_diag_finite) {
    const size_t lda_sz = static_cast<size_t>(lda);
    all_diag_finite = true;
    auto check_col = [&](int j, bool &diag_fin) -> bool {
        const ozaki_complex64_t *col = A + static_cast<size_t>(j) * lda_sz;
        const ozaki_complex64_t d = col[j];
        if (!std::isfinite(d.re) || !std::isfinite(d.im)) {
            diag_fin = false;
            if (d.re > 0.0 && !std::isfinite(d.re) && d.im == 0.0) {
                return false; /* +Inf real diagonal */
            }
        }
        if (j + 1 < n && !z_col_all_finite_fast(col + j + 1, n - j - 1)) {
            return false;
        }
        return true;
    };
    if (n < 512) {
        for (int j = 0; j < n; ++j) {
            bool df = true;
            if (!check_col(j, df)) return false;
            if (!df) all_diag_finite = false;
        }
        return true;
    }
    std::atomic<bool> ok{true};
    std::atomic<bool> diag_ok{true};
    std::atomic<bool> *ok_ptr = &ok;
    std::atomic<bool> *diag_ptr = &diag_ok;
    const int chunk = 32;
    const size_t nchunks = static_cast<size_t>((n + chunk - 1) / chunk);
    ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
        if (!ok_ptr->load(std::memory_order_relaxed)) return;
        const int j0 = static_cast<int>(ch) * chunk;
        const int j1 = std::min(j0 + chunk, n);
        bool local_df = true;
        for (int j = j0; j < j1; ++j) {
            if (!check_col(j, local_df)) {
                ok_ptr->store(false, std::memory_order_relaxed);
                return;
            }
        }
        if (!local_df) diag_ptr->store(false, std::memory_order_relaxed);
    });
    all_diag_finite = diag_ok.load(std::memory_order_relaxed);
    return ok.load(std::memory_order_relaxed);
}

static bool z_span_valid(const ozaki_complex64_t *p, int rows, int cols, int ld, size_t &out_bytes) {
    if (!p || rows <= 0 || cols <= 0 || ld < rows) return false;
    const size_t max_elems = SIZE_MAX / sizeof(ozaki_complex64_t);
    const size_t r = static_cast<size_t>(rows);
    const size_t cm1 = static_cast<size_t>(cols - 1);
    const size_t l = static_cast<size_t>(ld);
    if (r > max_elems || (cm1 > 0 && cm1 > (max_elems - r) / l)) return false;
    out_bytes = (cm1 * l + r) * sizeof(ozaki_complex64_t);
    return out_bytes <= UINTPTR_MAX - reinterpret_cast<uintptr_t>(p);
}

static bool z_matrices_disjoint(
    const ozaki_complex64_t *a, int rows_a, int cols_a, int lda,
    const ozaki_complex64_t *b, int rows_b, int cols_b, int ldb) {
    size_t span_a = 0, span_b = 0;
    if (!z_span_valid(a, rows_a, cols_a, lda, span_a) ||
        !z_span_valid(b, rows_b, cols_b, ldb, span_b)) {
        return false;
    }
    uintptr_t aa = reinterpret_cast<uintptr_t>(a);
    uintptr_t bb = reinterpret_cast<uintptr_t>(b);
    if (aa + span_a <= bb || bb + span_b <= aa) return true;
    const size_t bytes_a = static_cast<size_t>(rows_a) * sizeof(ozaki_complex64_t);
    const size_t bytes_b = static_cast<size_t>(rows_b) * sizeof(ozaki_complex64_t);
    int ca = 0, cb = 0;
    for (;;) {
        if (aa + bytes_a <= bb) {
            if (++ca == cols_a) return true;
            aa += static_cast<size_t>(lda) * sizeof(ozaki_complex64_t);
        } else if (bb + bytes_b <= aa) {
            if (++cb == cols_b) return true;
            bb += static_cast<size_t>(ldb) * sizeof(ozaki_complex64_t);
        } else {
            return false;
        }
    }
}

/* ============================================================================
 * Single-MTLBuffer Zero-Copy Solver Arena & Async Job RAII Guard
 * ============================================================================ */

static inline ozaki_metal_buf_view z_sub_view(id<MTLBuffer> buf, int row, int col, int ld) {
    const size_t elem_off = static_cast<size_t>(col) * static_cast<size_t>(ld) + static_cast<size_t>(row);
    return {buf, elem_off * sizeof(ozaki_complex64_t), ld};
}

struct ZSolverArena {
    ozaki_complex64_t *caller_A = nullptr;
    int rows = 0;
    int cols = 0;
    int caller_ld = 0;
    bool lower_only = false;

    ozaki_complex64_t *work_A = nullptr;
    int work_ld = 0;
    id<MTLBuffer> work_buf = nil;
    void *arena_mem = nullptr;
    bool direct = false;

    ZSolverArena() = default;
    ZSolverArena(const ZSolverArena &) = delete;
    ZSolverArena &operator=(const ZSolverArena &) = delete;

    /* Releases MTLBuffer BEFORE freeing backing arena memory (AGENTS.md Rule 4). */
    ~ZSolverArena() {
        work_buf = nil;
        if (arena_mem) {
            std::free(arena_mem);
            arena_mem = nullptr;
        }
    }

    int init(ozaki_metal_ctx_t *ctx, bool want_metal,
             int m, int n, ozaki_complex64_t *A, int lda, size_t a_span, bool is_lower_only) {
        caller_A = A;
        rows = m;
        cols = n;
        caller_ld = lda;
        lower_only = is_lower_only;

        if (!want_metal) {
            work_A = A;
            work_ld = lda;
            direct = true;
            return 0;
        }

        id<MTLDevice> dev = ozaki_metal_get_device(ctx);
        if (!dev) return -3;

        const size_t ps = ozaki_mtl_host_page_size();
        const uintptr_t addr = reinterpret_cast<uintptr_t>(A);
        if ((addr % ps) == 0u && a_span >= ps && (a_span % ps) == 0u &&
            a_span <= static_cast<size_t>(dev.maxBufferLength)) {
            id<MTLBuffer> nocopy = ozaki_mtl_wrap_nocopy_buffer(dev, A, a_span);
            if (nocopy) {
                work_buf = nocopy;
                work_A = A;
                work_ld = lda;
                direct = true;
                return 0;
            }
        }

        /* Single 16KB-aligned shared arena with 128B-aligned work_ld (multiple of 8 complex64). */
        const int aligned_ld = ((m + 7) / 8) * 8;
        const size_t raw_elems = static_cast<size_t>(aligned_ld) * static_cast<size_t>(n);
        if (aligned_ld < m || (n > 0 && raw_elems / static_cast<size_t>(n) != static_cast<size_t>(aligned_ld)) ||
            raw_elems > SIZE_MAX / sizeof(ozaki_complex64_t)) {
            return -2;
        }
        const size_t raw_bytes = raw_elems * sizeof(ozaki_complex64_t);
        if (raw_bytes > SIZE_MAX - ps) return -2;
        const size_t alloc_bytes = std::max(ps, ((raw_bytes + ps - 1u) / ps) * ps);
        if (alloc_bytes > static_cast<size_t>(dev.maxBufferLength)) return -2;

        void *mem = nullptr;
        if (posix_memalign(&mem, ps, alloc_bytes) != 0 || !mem) return -2;
        id<MTLBuffer> buf = ozaki_mtl_wrap_nocopy_buffer(dev, mem, alloc_bytes);
        if (!buf) {
            std::free(mem);
            return -2;
        }

        arena_mem = mem;
        work_buf = buf;
        work_A = static_cast<ozaki_complex64_t *>(mem);
        work_ld = aligned_ld;
        direct = false;

        /* Copy active elements once into aligned arena (lower triangle only for ZPOTRF). */
        const size_t cld = static_cast<size_t>(caller_ld);
        const size_t wld = static_cast<size_t>(work_ld);
        if (lower_only) {
            for (int j = 0; j < n; ++j) {
                std::memcpy(work_A + static_cast<size_t>(j) * wld + static_cast<size_t>(j),
                            caller_A + static_cast<size_t>(j) * cld + static_cast<size_t>(j),
                            static_cast<size_t>(m - j) * sizeof(ozaki_complex64_t));
            }
        } else {
            const size_t col_bytes = static_cast<size_t>(m) * sizeof(ozaki_complex64_t);
            for (int j = 0; j < n; ++j) {
                std::memcpy(work_A + static_cast<size_t>(j) * wld,
                            caller_A + static_cast<size_t>(j) * cld,
                            col_bytes);
            }
        }
        return 0;
    }

    void copy_back() const {
        if (direct || !work_A || !caller_A) return;
        const size_t cld = static_cast<size_t>(caller_ld);
        const size_t wld = static_cast<size_t>(work_ld);
        if (lower_only) {
            for (int j = 0; j < cols; ++j) {
                std::memcpy(caller_A + static_cast<size_t>(j) * cld + static_cast<size_t>(j),
                            work_A + static_cast<size_t>(j) * wld + static_cast<size_t>(j),
                            static_cast<size_t>(rows - j) * sizeof(ozaki_complex64_t));
            }
        } else {
            const size_t col_bytes = static_cast<size_t>(rows) * sizeof(ozaki_complex64_t);
            for (int j = 0; j < cols; ++j) {
                std::memcpy(caller_A + static_cast<size_t>(j) * cld,
                            work_A + static_cast<size_t>(j) * wld,
                            col_bytes);
            }
        }
    }
};

struct ZAsyncJobGuard {
    struct ozaki_metal_zgemm_async_job *job = nullptr;

    ZAsyncJobGuard() = default;
    ZAsyncJobGuard(const ZAsyncJobGuard &) = delete;
    ZAsyncJobGuard &operator=(const ZAsyncJobGuard &) = delete;

    int wait(ozaki_metal_zgemm_info_t *out_info = nullptr, bool *out_c_nonfinite = nullptr) {
        if (!job) return 0;
        struct ozaki_metal_zgemm_async_job *j = job;
        job = nullptr;
        return ozaki_metal_zgemm_async_wait_ex(j, out_info, out_c_nonfinite);
    }

    ~ZAsyncJobGuard() { (void)wait(nullptr, nullptr); }
};

/* ============================================================================
 * Round 4 Wave 3: Guarded ZTRTRI Env Resolution, Scratch Buffer & Copy Helpers
 * ============================================================================ */

static void zsolver_resolve_trtri(
    bool is_chol, bool is_ir_primary, bool force_disable,
    bool &out_enable, double &out_cond_limit, int &out_s_bump) {
    if (force_disable) {
        out_enable = false;
        out_cond_limit = 0.0;
        out_s_bump = 0;
        return;
    }
    out_enable = is_ir_primary;
    const char *env_mode = std::getenv("OZAKI_ZSOLVER_TRTRI");
    if (env_mode && env_mode[0] != '\0') {
        if (strcasecmp(env_mode, "0") == 0 ||
            strcasecmp(env_mode, "off") == 0 ||
            strcasecmp(env_mode, "false") == 0) {
            out_enable = false;
        } else if (strcasecmp(env_mode, "1") == 0 ||
                   strcasecmp(env_mode, "on") == 0 ||
                   strcasecmp(env_mode, "true") == 0) {
            out_enable = true;
        } else if (strcasecmp(env_mode, "auto") == 0) {
            out_enable = is_ir_primary;
        }
    }
    /* Random 16K GEPP L11 (jb=512..1024) has ||L11||_inf*||W||_inf ~ 3e4..3e5, while
     * SPD Cholesky L11 has ~40..100; pathological/singular panels explode to >1e10. */
    out_cond_limit = is_ir_primary ? (is_chol ? 1e4 : 1e6) : 100.0;
    const char *env_cond = std::getenv("OZAKI_ZSOLVER_TRTRI_COND");
    if (env_cond && env_cond[0] != '\0') {
        char *end = nullptr;
        double v = std::strtod(env_cond, &end);
        if (end && *end == '\0' && std::isfinite(v) && v >= 1.0) {
            out_cond_limit = v;
        }
    }
    /* Bump s on the ~5%-FLOP TRTRI GPU GEMMs during low-s IR so ||W||-amplified
     * rounding never triggers an extra 60-100ms IR sweep (hits fast s<=16 kernels). */
    out_s_bump = zsolver_parse_int_env(
        "OZAKI_ZSOLVER_TRTRI_S_BUMP", is_ir_primary ? 3 : 0, 0, 8);
}

struct ZCopyColsTeamCtx {
    ozaki_complex64_t *dst;
    size_t dst_ld;
    const ozaki_complex64_t *src;
    size_t src_ld;
    size_t col_bytes;
    int cols;
};

static void z_copy_cols_team_worker(int tid, int nthreads, void *opaque) {
    const auto *ctx = static_cast<const ZCopyColsTeamCtx *>(opaque);
    const int c0 = (ctx->cols * tid) / nthreads;
    const int c1 = (ctx->cols * (tid + 1)) / nthreads;
    for (int c = c0; c < c1; ++c) {
        std::memcpy(ctx->dst + static_cast<size_t>(c) * ctx->dst_ld,
                    ctx->src + static_cast<size_t>(c) * ctx->src_ld,
                    ctx->col_bytes);
    }
}

static void z_copy_cols_fast(
    ozaki_complex64_t *dst, size_t dst_ld,
    const ozaki_complex64_t *src, size_t src_ld,
    int rows, int cols) {
    if (rows <= 0 || cols <= 0) return;
    const size_t col_bytes = static_cast<size_t>(rows) * sizeof(ozaki_complex64_t);
    if (static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) >= 32768ULL && cols >= 8) {
        ZCopyColsTeamCtx ctx = {dst, dst_ld, src, src_ld, col_bytes, cols};
        if (ozaki_sme_run_team(ozaki_cpu_limit_threads(18), z_copy_cols_team_worker, &ctx) == 0) {
            return;
        }
        ozaki_cpu_dispatch_apply(static_cast<size_t>(cols), ^(size_t c) {
            std::memcpy(dst + c * dst_ld, src + c * src_ld, col_bytes);
        });
        return;
    }
    for (int c = 0; c < cols; ++c) {
        std::memcpy(dst + static_cast<size_t>(c) * dst_ld,
                    src + static_cast<size_t>(c) * src_ld,
                    col_bytes);
    }
}

/* Transpose jb x jb ColMajor W into RowMajor-K-contiguous W_T (optionally conjugated):
 *   dst[i * ld + p] = conj_flag ? conj(W[p * ld + i]) : W[p * ld + i]
 * Parallelized over 16-row tile strips when jb >= 256 via persistent 18-core team. */
struct ZTransposeSquareCtx {
    int jb;
    const ozaki_complex64_t *src;
    size_t sld;
    ozaki_complex64_t *dst;
    size_t dld;
    bool conj_flag;
};

static void z_transpose_square_worker(int tid, int nthreads, void *opaque) {
    const auto *c = static_cast<const ZTransposeSquareCtx *>(opaque);
    const int ntiles = (c->jb + 15) / 16;
    const int t0 = (ntiles * tid) / nthreads;
    const int t1 = (ntiles * (tid + 1)) / nthreads;
    for (int t = t0; t < t1; ++t) {
        const int i0 = t * 16;
        const int i1 = std::min(c->jb, i0 + 16);
        for (int p0 = 0; p0 < c->jb; p0 += 16) {
            const int p1 = std::min(c->jb, p0 + 16);
            if (!c->conj_flag) {
                for (int p = p0; p < p1; ++p) {
                    const ozaki_complex64_t *sc = c->src + static_cast<size_t>(p) * c->sld;
                    for (int i = i0; i < i1; ++i) {
                        c->dst[static_cast<size_t>(i) * c->dld + static_cast<size_t>(p)] = sc[i];
                    }
                }
            } else {
                for (int p = p0; p < p1; ++p) {
                    const ozaki_complex64_t *sc = c->src + static_cast<size_t>(p) * c->sld;
                    for (int i = i0; i < i1; ++i) {
                        const ozaki_complex64_t v = sc[i];
                        c->dst[static_cast<size_t>(i) * c->dld + static_cast<size_t>(p)] =
                            (ozaki_complex64_t){v.re, -v.im};
                    }
                }
            }
        }
    }
}

static void z_transpose_square_block(
    int jb, const ozaki_complex64_t *src, int src_ld,
    ozaki_complex64_t *dst, int dst_ld, bool conj_flag) {
    const size_t sld = static_cast<size_t>(src_ld);
    const size_t dld = static_cast<size_t>(dst_ld);
    if (jb >= 256) {
        ZTransposeSquareCtx ctx = {jb, src, sld, dst, dld, conj_flag};
        if (ozaki_sme_run_team(ozaki_cpu_limit_threads(18), z_transpose_square_worker, &ctx) == 0) {
            return;
        }
    }
    ZTransposeSquareCtx ctx = {jb, src, sld, dst, dld, conj_flag};
    z_transpose_square_worker(0, 1, &ctx);
}

/* Opt-in guarded FP32 ZTRTRI helper for low-s IR (OFF by default: FP64 ZTRTRI preserves
 * it=3 vs FP32's it=5 on M5 Pro 16K ZGESV_IR; opt-in via OZAKI_ZTRTRI_FP32=1). */
static int zsolver_run_ztrtri_lower(
    bool allow_fp32, int n, int unit_diag,
    const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *W, int ldw,
    double cond_limit, double *out_cond_est) {
    if (allow_fp32 && n >= 128 &&
        zsolver_parse_int_env("OZAKI_ZTRTRI_FP32", 0, 0, 1) != 0) {
        const int fprc = ozaki_sme_neon_ztrtri_lower_fp32_guarded(
            n, unit_diag, L, ldl, W, ldw, cond_limit, out_cond_est);
        if (fprc <= 0) return fprc;
    }
    return ozaki_sme_neon_ztrtri_lower_guarded(
        n, unit_diag, L, ldl, W, ldw, cond_limit, out_cond_est);
}

/* 2-slot double-buffered MTLStorageModeShared scratch for Guarded ZTRTRI + GPU 2M GEMM.
 * Declared BEFORE ZAsyncJobGuard / OzakiAsyncJoin inside @autoreleasepool for strict RAII unwind.
 * Slot 0 and Slot 1 allow GPU U12_right to read W[cur_slot] while CPU ztrtri writes W[1 - cur_slot]. */
struct ZTrtriScratch {
    id<MTLBuffer> w_buf[2] = {nil, nil};
    id<MTLBuffer> tmp_buf = nil;
    ozaki_complex64_t *w_ptr[2] = {nullptr, nullptr};
    ozaki_complex64_t *wt_ptr[2] = {nullptr, nullptr};
    ozaki_complex64_t *tmp_ptr = nullptr;
    int w_ld[2] = {0, 0};
    size_t wt_byte_off[2] = {0, 0};
    size_t w_cap_bytes[2] = {0, 0};
    size_t tmp_cap_bytes = 0;

    ZTrtriScratch() = default;
    ZTrtriScratch(const ZTrtriScratch &) = delete;
    ZTrtriScratch &operator=(const ZTrtriScratch &) = delete;
    ~ZTrtriScratch() {
        w_buf[0] = nil;
        w_buf[1] = nil;
        tmp_buf = nil;
    }

    bool ensure_slot(id<MTLDevice> dev, int slot, int jb) {
        if (!dev || (slot != 0 && slot != 1) || jb <= 0) return false;
        const size_t ps = ozaki_mtl_host_page_size();
        const int aligned_w_ld = ((jb + 7) / 8) * 8;
        const size_t one_w_bytes =
            static_cast<size_t>(aligned_w_ld) * static_cast<size_t>(jb) * sizeof(ozaki_complex64_t);
        const size_t one_w_padded = ((one_w_bytes + ps - 1u) / ps) * ps;
        const size_t need_w = one_w_padded * 2u;
        if (need_w > static_cast<size_t>(dev.maxBufferLength)) return false;
        if (!w_buf[slot] || w_cap_bytes[slot] < need_w) {
            w_buf[slot] = [dev newBufferWithLength:need_w options:MTLResourceStorageModeShared];
            if (!w_buf[slot]) {
                w_cap_bytes[slot] = 0;
                return false;
            }
            w_cap_bytes[slot] = need_w;
        }
        w_ld[slot] = aligned_w_ld;
        wt_byte_off[slot] = one_w_padded;
        w_ptr[slot] = static_cast<ozaki_complex64_t *>(w_buf[slot].contents);
        wt_ptr[slot] = reinterpret_cast<ozaki_complex64_t *>(
            static_cast<uint8_t *>(w_buf[slot].contents) + wt_byte_off[slot]);
        return true;
    }

    bool ensure_tmp(id<MTLDevice> dev, int tmp_ld, int tmp_cols) {
        if (!dev || tmp_ld <= 0 || tmp_cols <= 0) return false;
        const size_t ps = ozaki_mtl_host_page_size();
        const size_t need_tmp_raw =
            static_cast<size_t>(tmp_ld) * static_cast<size_t>(tmp_cols) * sizeof(ozaki_complex64_t);
        const size_t need_tmp = std::max(ps, ((need_tmp_raw + ps - 1u) / ps) * ps);
        if (need_tmp > static_cast<size_t>(dev.maxBufferLength)) return false;
        if (!tmp_buf || tmp_cap_bytes < need_tmp) {
            tmp_buf = [dev newBufferWithLength:need_tmp options:MTLResourceStorageModeShared];
            if (!tmp_buf) {
                tmp_cap_bytes = 0;
                return false;
            }
            tmp_cap_bytes = need_tmp;
        }
        tmp_ptr = static_cast<ozaki_complex64_t *>(tmp_buf.contents);
        return true;
    }

    bool ensure(id<MTLDevice> dev, int slot, int jb, int tmp_ld, int tmp_cols) {
        return ensure_slot(dev, slot, jb) && ensure_tmp(dev, tmp_ld, tmp_cols);
    }
};

/* Single-slot thread-safe reusable page-aligned work arena cache for ZGESV_IR/ZPOSV_IR.
 * Eliminates 131K-262K kernel vm_fault page faults (~30-55 ms at N=16384) across solves;
 * Used by solves with a Metal context and disabled if OZAKI_ZIR_CACHE_WORK=0. */
struct ZIrWorkArenaCache {
    std::mutex mu;
    void *cached_ptr = nullptr;
    size_t cached_bytes = 0;
    uint64_t generation = 0;

    ~ZIrWorkArenaCache() { std::free(cached_ptr); }

    void trim() {
        std::lock_guard<std::mutex> lk(mu);
        ++generation;
        std::free(cached_ptr);
        cached_ptr = nullptr;
        cached_bytes = 0;
    }

    void *acquire(size_t need_bytes, size_t &out_cap, uint64_t &out_generation) {
        std::lock_guard<std::mutex> lk(mu);
        out_generation = generation;
        if (cached_ptr && cached_bytes >= need_bytes && cached_bytes / 2u <= need_bytes) {
            void *p = cached_ptr;
            out_cap = cached_bytes;
            cached_ptr = nullptr;
            cached_bytes = 0;
            return p;
        }
        return nullptr;
    }

    void release(void *p, size_t cap, uint64_t lease_generation) {
        if (!p) return;
        static constexpr size_t kMaxCacheBytes = 5ULL * 1024ULL * 1024ULL * 1024ULL;
        if (cap > kMaxCacheBytes) {
            std::free(p);
            return;
        }
        void *to_free = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (lease_generation != generation) {
                to_free = p;
            } else if (!cached_ptr) {
                cached_ptr = p;
                cached_bytes = cap;
            } else if (cap > cached_bytes) {
                to_free = cached_ptr;
                cached_ptr = p;
                cached_bytes = cap;
            } else {
                to_free = p;
            }
        }
        if (to_free) std::free(to_free);
    }
};

static ZIrWorkArenaCache g_zir_work_cache;

struct AlignedZBuffer {
    ozaki_complex64_t *ptr = nullptr;
    size_t bytes = 0;
    bool use_cache = false;
    uint64_t cache_generation = 0;

    AlignedZBuffer() = default;
    AlignedZBuffer(const AlignedZBuffer &) = delete;
    AlignedZBuffer &operator=(const AlignedZBuffer &) = delete;
    ~AlignedZBuffer() { reset(); }

    void reset() {
        if (ptr) {
            if (use_cache) {
                g_zir_work_cache.release(ptr, bytes, cache_generation);
            } else {
                std::free(ptr);
            }
            ptr = nullptr;
            bytes = 0;
            use_cache = false;
        }
    }

    bool alloc_pages(size_t elems, bool has_context) {
        reset();
        if (elems == 0) elems = 1;
        if (elems > SIZE_MAX / sizeof(ozaki_complex64_t)) return false;
        const size_t ps = ozaki_mtl_host_page_size();
        const size_t raw = elems * sizeof(ozaki_complex64_t);
        if (raw > SIZE_MAX - ps) return false;
        const size_t padded = std::max(ps, ((raw + ps - 1u) / ps) * ps);
        const bool want_cache = has_context &&
            (padded >= 16ULL * 1024ULL * 1024ULL) &&
            (zsolver_parse_int_env("OZAKI_ZIR_CACHE_WORK", 1, 0, 1) != 0);
        if (want_cache) {
            size_t cap = 0;
            void *reused = g_zir_work_cache.acquire(padded, cap, cache_generation);
            if (reused) {
                ptr = static_cast<ozaki_complex64_t *>(reused);
                bytes = cap;
                use_cache = true;
                return true;
            }
        }
        void *mem = nullptr;
        if (posix_memalign(&mem, ps, padded) != 0 || !mem) return false;
        ptr = static_cast<ozaki_complex64_t *>(mem);
        bytes = padded;
        use_cache = want_cache;
        return true;
    }
};

static int resolve_actual_trailing_backend(
    int req_trailing, int panel_backend, int gpu_calls, int cpu_calls) {
    if (gpu_calls > 0) return OZAKI_BACKEND_METAL;
    if (cpu_calls > 0) {
        return (req_trailing == OZAKI_BACKEND_METAL) ? panel_backend : req_trailing;
    }
    return req_trailing;
}

} /* namespace */

/* ============================================================================
 * Public API: Options Initializer
 * ============================================================================ */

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
    opts->gpu_min_trailing     = kDefaultGpuMinTrailing;
    opts->tile_swizzle_log2    = 0;
    opts->pad0                 = 0;
}

/* ============================================================================
 * Internal & Public API: Hybrid GPU+CPU Complex Hermitian Cholesky (ZPOTRF / ZPOTRS)
 * ============================================================================ */

static int zpotrf_impl(
    ozaki_metal_ctx_t *ctx,
    int n,
    ozaki_complex64_t *A, int lda,
    const ozaki_zsolver_options_t *options,
    int *out_info,
    ozaki_zsolver_profile_t *out_profile,
    bool entry_known_finite,
    bool entry_diag_finite,
    bool is_ir_primary,
    bool force_disable_trtri,
    bool force_disable_fp32,
    bool *out_used_fp32) {
    const uint64_t t_total_start = ozaki_mtl_now_ns();
    if (out_info) *out_info = 0;
    if (out_profile) std::memset(out_profile, 0, sizeof(*out_profile));
    if (out_used_fp32) *out_used_fp32 = false;

    if (n < 0 || lda < ((n > 0) ? n : 1)) return -1;

    ResolvedZSolverOptions ro = {};
    if (!zsolver_resolve_options(ctx, n, true, options, ro)) return -1;

    bool want_metal = (ro.trailing_backend == OZAKI_BACKEND_METAL);
    if (want_metal && !ctx) return -1;
    const bool is_apple10 = (ctx != nullptr && ozaki_metal_supports_apple10(ctx) != 0);

    bool use_trtri = false;
    double trtri_cond_limit = 100.0;
    int trtri_s_bump = 0;
    zsolver_resolve_trtri(
        true /* is_chol */, is_ir_primary, force_disable_trtri,
        use_trtri, trtri_cond_limit, trtri_s_bump);
    const int fp32_chol_mode = zsolver_resolve_chol_fp32_cpu(
        is_ir_primary, ro.s, force_disable_fp32);
    std::atomic<bool> used_fp32_any{false};
    std::atomic<bool> *used_fp32_ptr = &used_fp32_any;

    if (n == 0) {
        if (out_profile) {
            out_profile->total_ms                = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total_start);
            out_profile->effective_nb            = 0;
            out_profile->actual_s                = ro.s;
            out_profile->actual_panel_backend    = ro.panel_backend;
            out_profile->actual_trailing_backend = ro.trailing_backend;
        }
        return 0;
    }

    size_t a_span = 0;
    if (!z_span_valid(A, n, n, lda, a_span)) return -1;

    bool all_diag_finite = entry_known_finite ? entry_diag_finite : true;
    if (want_metal && !entry_known_finite && !zchol_preflight_metal_ok(n, A, lda, all_diag_finite)) {
        if (ro.trailing_was_auto) {
            ro.trailing_backend = ro.panel_backend;
            want_metal = false;
        } else {
            return -1;
        }
    }

    ozaki_zsolver_profile_t prof = {};
    prof.effective_nb         = std::min(n, ro.nb);
    prof.actual_s             = ro.s;
    prof.actual_panel_backend = ro.panel_backend;

    const ozaki_metal_zgemm_options_t zopt = make_zgemm_opts(ro);
    ozaki_metal_zgemm_options_t zopt_trtri = zopt;
    if (trtri_s_bump > 0 && ro.s < 16) {
        zopt_trtri.s = std::min(16, ro.s + trtri_s_bump);
    }
    /* On diag-dominant HPD L11 (N=16K), W = L11^-1 has |diag(Re)|/|offdiag(Im)| ~ 5e4 (~2^15.6),
     * which tripped imbalance_delta_bits=12 -> 4M fallback (+88ms!). Raise threshold to 22 bits
     * for IR Cholesky ZTRTRI while keeping s+3 2M accuracy (>70b dynamic range) and IR guard. */
    if (is_ir_primary && ro.zgemm_algo != OZAKI_ZGEMM_ALGO_4M && zopt_trtri.imbalance_delta_bits < 22) {
        zopt_trtri.imbalance_delta_bits = 22;
    }

    int info = 0;
    int err_rc = 0;
    bool panel_already_prepared = false;
    bool trailing_c_known_finite = all_diag_finite;

    @autoreleasepool {
        ZSolverArena arena;
        ZTrtriScratch trtri_scratch;
        err_rc = arena.init(ctx, want_metal, n, n, A, lda, a_span, true /* lower_only */);
        if (err_rc != 0) return err_rc;

        ozaki_complex64_t *W = arena.work_A;
        const int wld = arena.work_ld;
        const size_t ld_sz = static_cast<size_t>(wld);
        id<MTLBuffer> wbuf = arena.work_buf;
        id<MTLDevice> dev = want_metal ? ozaki_metal_get_device(ctx) : nil;

        const int trtri_min_m = zsolver_parse_int_env(
            "OZAKI_ZSOLVER_TRTRI_MIN_N", is_apple10 ? 2048 : 256, 64, 65536);
        const int trtri_min_jb = is_apple10 ? 256 : 128;
        const int stageb_trtri = zsolver_parse_int_env("OZAKI_ZPOTRF_TRTRI_STAGEB", 0, 0, 1);
        const int stageb_max_r = zsolver_parse_int_env("OZAKI_ZPOTRF_TRTRI_STAGEB_MAX_R", 8192, 256, 65536);

        const bool chol_fp32_active = (fp32_chol_mode > 0);
        const bool allow_fp32_trtri =
            is_ir_primary && (ro.s > 0 && ro.s <= 10) && !force_disable_trtri && !force_disable_fp32;
        const bool zp_trace = zsolver_trace_enabled();
        auto *lookahead_worker = want_metal && ro.lookahead ? ozaki_metal_solver_worker(ctx) : nullptr;
        for (int k = 0; k < n; ) {
            const uint64_t tr_step_s = ozaki_mtl_now_ns();
            const int jb = zsolver_step_nb(ro.adaptive_nb, true, ro.s, ro.nb, n - k, n, k, chol_fp32_active);
            const int base = k + jb;
            const int m_rem = n - base;

            /* 1-2. Factor L11 and solve L21 * L11^H = W[base:n, k:base] */
            if (!panel_already_prepared) {
                ozaki_complex64_t *A11 = W + static_cast<size_t>(k) + static_cast<size_t>(k) * ld_sz;
                const uint64_t tp0 = ozaki_mtl_now_ns();
                const int sub_info = zsolver_run_potrf_lower(fp32_chol_mode, jb, A11, wld, used_fp32_ptr);
                prof.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
                if (sub_info < 0) {
                    err_rc = sub_info;
                    break;
                }
                if (sub_info > 0) {
                    info = k + sub_info;
                    break;
                }
                if (m_rem > 0) {
                    ozaki_complex64_t *L21 = W + static_cast<size_t>(base) + static_cast<size_t>(k) * ld_sz;
                    bool trtri_l21_done = false;

                    /* Guarded ZTRTRI + GPU 2M ZGEMM for exposed Step-0 L21 = A21 * W^H */
                    if (use_trtri && want_metal && dev && trailing_c_known_finite &&
                        m_rem >= trtri_min_m && jb >= trtri_min_jb) {
                        const int tmp_ld = ((m_rem + 7) / 8) * 8;
                        if (trtri_scratch.ensure(dev, 0, jb, tmp_ld, jb)) {
                            double cond_est = 0.0;
                            const uint64_t ti0 = ozaki_mtl_now_ns();
                            const int grd_rc = zsolver_run_ztrtri_lower(
                                allow_fp32_trtri, jb, 0 /* non-unit */, A11, wld,
                                trtri_scratch.w_ptr[0], trtri_scratch.w_ld[0],
                                trtri_cond_limit, &cond_est);
                            if (grd_rc == 0) {
                                z_transpose_square_block(
                                    jb, trtri_scratch.w_ptr[0], trtri_scratch.w_ld[0],
                                    trtri_scratch.wt_ptr[0], trtri_scratch.w_ld[0], true /* conj */);
                            }
                            prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ti0);
                            if (grd_rc < 0) {
                                err_rc = grd_rc;
                                break;
                            }
                            if (grd_rc == 0) {
                                ozaki_metal_buf_view wt_view = {
                                    trtri_scratch.w_buf[0], trtri_scratch.wt_byte_off[0], trtri_scratch.w_ld[0]
                                };
                                ozaki_metal_buf_view tmp_view = {trtri_scratch.tmp_buf, 0u, tmp_ld};
                                ozaki_metal_zgemm_info_t tinfo = {};
                                bool t_c_nf = false;
                                const uint64_t tg0 = ozaki_mtl_now_ns();
                                const int grc = ozaki_metal_zgemm_blas_buffers_sync(
                                    ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                    jb, m_rem, jb,
                                    (ozaki_complex64_t){1.0, 0.0},
                                    wt_view,
                                    z_sub_view(wbuf, base, k, wld),
                                    (ozaki_complex64_t){0.0, 0.0},
                                    tmp_view,
                                    &zopt_trtri, &tinfo, true /* beta=0 */, &t_c_nf);
                                const uint64_t tg1 = ozaki_mtl_now_ns();
                                if (grc == 0) {
                                    z_copy_cols_fast(
                                        L21, ld_sz, trtri_scratch.tmp_ptr,
                                        static_cast<size_t>(tmp_ld), m_rem, jb);
                                    prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tg1 - tg0);
                                    prof.trailing_gpu_calls += 1;
                                    if (tinfo.fell_back_imbalance) prof.fell_back_4m_calls += 1;
                                    if (t_c_nf) trailing_c_known_finite = false;
                                    trtri_l21_done = true;
                                } else if (grc == OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) {
                                    trailing_c_known_finite = false;
                                } else {
                                    err_rc = grc;
                                    break;
                                }
                            }
                        }
                    }

                    const int gpu_trsm0_mode = zsolver_parse_int_env(
                        "OZAKI_ZPOTRF_GPU_TRSM0", is_apple10 ? 1 : 0, 0, 2);
                    const int trsm0_min_m = (gpu_trsm0_mode == 2) ? 256 : 4096;
                    const int trsm0_min_jb = (gpu_trsm0_mode == 2) ? 128 : 512;
                    const bool use_gpu_trsm0 =
                        !trtri_l21_done &&
                        (gpu_trsm0_mode > 0) && want_metal && trailing_c_known_finite &&
                        (m_rem >= trsm0_min_m) && (jb >= trsm0_min_jb);
                    if (trtri_l21_done) {
                        /* L21 already solved via guarded ZTRTRI + GPU 2M ZGEMM */
                    } else if (use_gpu_trsm0) {
                        const int jb1 = (jb / 2) & ~15;
                        const int jb2 = jb - jb1;
                        const uint64_t tt0 = ozaki_mtl_now_ns();
                        int trc = zsolver_run_trsm_right(
                            fp32_chol_mode, m_rem, jb1, A11, wld, L21, wld, used_fp32_ptr);
                        prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                        if (trc != 0) {
                            err_rc = trc;
                            break;
                        }
                        ozaki_metal_zgemm_info_t tinfo = {};
                        bool t_c_nf = false;
                        const uint64_t tg0 = ozaki_mtl_now_ns();
                        const int grc = ozaki_metal_zgemm_blas_buffers_sync(
                            ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_CONJ_TRANS,
                            m_rem, jb2, jb1,
                            (ozaki_complex64_t){-1.0, 0.0},
                            z_sub_view(wbuf, base, k, wld),
                            z_sub_view(wbuf, k + jb1, k, wld),
                            (ozaki_complex64_t){1.0, 0.0},
                            z_sub_view(wbuf, base, k + jb1, wld),
                            &zopt, &tinfo, trailing_c_known_finite, &t_c_nf);
                        const uint64_t tg1 = ozaki_mtl_now_ns();
                        if (grc == 0) {
                            prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tg1 - tg0);
                            prof.trailing_gpu_calls += 1;
                            if (tinfo.fell_back_imbalance) prof.fell_back_4m_calls += 1;
                            if (t_c_nf) trailing_c_known_finite = false;
                        } else if (grc == OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) {
                            trailing_c_known_finite = false;
                            const uint64_t fb0 = ozaki_mtl_now_ns();
                            const int fb_rc = ozaki_sme_neon_zgemm(
                                OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_CONJ_TRANS,
                                m_rem, jb2, jb1,
                                (ozaki_complex64_t){-1.0, 0.0}, L21, wld, A11 + jb1, wld,
                                (ozaki_complex64_t){1.0, 0.0}, L21 + static_cast<size_t>(jb1) * ld_sz, wld);
                            prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - fb0);
                            if (fb_rc != 0) {
                                err_rc = fb_rc;
                                break;
                            }
                            prof.trailing_cpu_calls += 1;
                        } else {
                            err_rc = grc;
                            break;
                        }
                        const uint64_t tt1 = ozaki_mtl_now_ns();
                        trc = zsolver_run_trsm_right(
                            fp32_chol_mode, m_rem, jb2,
                            A11 + static_cast<size_t>(jb1) + static_cast<size_t>(jb1) * ld_sz, wld,
                            L21 + static_cast<size_t>(jb1) * ld_sz, wld, used_fp32_ptr);
                        prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt1);
                        if (trc != 0) {
                            err_rc = trc;
                            break;
                        }
                    } else {
                        const uint64_t tt0 = ozaki_mtl_now_ns();
                        const int trc = zsolver_run_trsm_right(
                            fp32_chol_mode, m_rem, jb, A11, wld, L21, wld, used_fp32_ptr);
                        prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                        if (trc != 0) {
                            err_rc = trc;
                            break;
                        }
                    }
                }
            }
            panel_already_prepared = false;
            const uint64_t tr_prep_e = ozaki_mtl_now_ns();

            if (m_rem <= 0) break;

            ozaki_complex64_t *L21 = W + static_cast<size_t>(base) + static_cast<size_t>(k) * ld_sz;
            ozaki_complex64_t *A22 = W + static_cast<size_t>(base) + static_cast<size_t>(base) * ld_sz;

            /* 3. Native Lower-Triangular GPU ZHERK + ZL21Lease Lookahead:
             *    A22 -= L21 * L21^H (preserves strict upper triangle bit-for-bit!) */
            const int p = zsolver_step_nb(ro.adaptive_nb, true, ro.s, ro.nb, m_rem, n, base, chol_fp32_active);
            const int r = m_rem - p;
            const int right = base + p;

            const bool use_lookahead =
                ro.lookahead && want_metal && (r > 0) &&
                z_trailing_uses_gpu(want_metal, is_apple10, ro, r, p, jb);

            if (use_lookahead) {
                /* Split A22 = [ PP (p x p, lower) | untouched ]
                 *             [ RP (r x p, rect)  | RR (r x r, lower) ] */
                const bool use_gpu_rr = z_trailing_uses_gpu(want_metal, is_apple10, ro, r, r, jb);
                const bool overlap_pp_rp = (wld % 8 == 0) && (right % 8 == 0);
                const int sb_tmp_ld = ((r + 7) / 8) * 8;
                const bool want_stageb_trtri =
                    (stageb_trtri != 0) && use_trtri && want_metal && dev &&
                    trailing_c_known_finite && (r >= trtri_min_m) && (r <= stageb_max_r) &&
                    (p >= trtri_min_jb) && trtri_scratch.ensure(dev, 0, p, sb_tmp_ld, p);

                int pp_herk_rc = 0;
                int pp_potrf_sub = 0;
                int pp_trtri_rc = 1;
                double pp_herk_ms = 0.0;
                double pp_potrf_ms = 0.0;
                double pp_trtri_ms = 0.0;
                uint64_t cpu_pp_s = 0, cpu_pp_e = 0;
                OzakiAsyncJoin pp_join(lookahead_worker);
                bool started_pp = false;

                if (overlap_pp_rp) {
                    int *herk_rc_out = &pp_herk_rc;
                    int *potrf_out = &pp_potrf_sub;
                    int *trtri_rc_out = &pp_trtri_rc;
                    double *herk_ms_out = &pp_herk_ms;
                    double *potrf_ms_out = &pp_potrf_ms;
                    double *trtri_ms_out = &pp_trtri_ms;
                    uint64_t *cs_out = &cpu_pp_s;
                    uint64_t *ce_out = &cpu_pp_e;
                    ozaki_complex64_t *w0_ptr = trtri_scratch.w_ptr[0];
                    ozaki_complex64_t *wt0_ptr = trtri_scratch.wt_ptr[0];
                    const int w0_ld = trtri_scratch.w_ld[0];
                    started_pp = pp_join.launch(^{
                        *cs_out = ozaki_mtl_now_ns();
                        const uint64_t h0 = ozaki_mtl_now_ns();
                        *herk_rc_out = zsolver_run_herk_lower(
                            fp32_chol_mode, p, jb, -1.0, L21, wld, 1.0, A22, wld, used_fp32_ptr);
                        *herk_ms_out = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - h0);
                        if (*herk_rc_out == 0) {
                            const uint64_t p0 = ozaki_mtl_now_ns();
                            *potrf_out = zsolver_run_potrf_lower(
                                fp32_chol_mode, p, A22, wld, used_fp32_ptr);
                            *potrf_ms_out = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - p0);
                            if (*potrf_out == 0 && want_stageb_trtri) {
                                double cond_est = 0.0;
                                const uint64_t ti0 = ozaki_mtl_now_ns();
                                const int grc = zsolver_run_ztrtri_lower(
                                    allow_fp32_trtri, p, 0 /* non-unit */, A22, wld,
                                    w0_ptr, w0_ld, trtri_cond_limit, &cond_est);
                                if (grc == 0) {
                                    z_transpose_square_block(
                                        p, w0_ptr, w0_ld, wt0_ptr, w0_ld, true /* conj */);
                                }
                                *trtri_ms_out = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ti0);
                                *trtri_rc_out = grc;
                            }
                        }
                        *ce_out = ozaki_mtl_now_ns();
                    });
                }
                if (!started_pp) {
                    const uint64_t h0 = ozaki_mtl_now_ns();
                    pp_herk_rc = zsolver_run_herk_lower(
                        fp32_chol_mode, p, jb, -1.0, L21, wld, 1.0, A22, wld, used_fp32_ptr);
                    pp_herk_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - h0);
                    if (pp_herk_rc == 0) {
                        const uint64_t p0 = ozaki_mtl_now_ns();
                        pp_potrf_sub = zsolver_run_potrf_lower(
                            fp32_chol_mode, p, A22, wld, used_fp32_ptr);
                        pp_potrf_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - p0);
                        if (pp_potrf_sub == 0 && want_stageb_trtri) {
                            double cond_est = 0.0;
                            const uint64_t ti0 = ozaki_mtl_now_ns();
                            pp_trtri_rc = zsolver_run_ztrtri_lower(
                                allow_fp32_trtri, p, 0 /* non-unit */, A22, wld,
                                trtri_scratch.w_ptr[0], trtri_scratch.w_ld[0],
                                trtri_cond_limit, &cond_est);
                            if (pp_trtri_rc == 0) {
                                z_transpose_square_block(
                                    p, trtri_scratch.w_ptr[0], trtri_scratch.w_ld[0],
                                    trtri_scratch.wt_ptr[0], trtri_scratch.w_ld[0], true /* conj */);
                            }
                            pp_trtri_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ti0);
                        }
                    }
                }

                /* Stage A GPU priority strip RP (caches L_rr in st->buf_B_mod for Stage B ZHERK!) */
                OzakiMetalZL21Lease l21_lease(ctx);
                ozaki_metal_zgemm_info_t rp_info = {};
                bool rp_c_nf = false;
                const uint64_t rp_s = ozaki_mtl_now_ns();
                const int rp_rc = l21_lease.update_strip(
                    OZAKI_CONJ_TRANS, r, p, jb,
                    z_sub_view(wbuf, right, k, wld),
                    z_sub_view(wbuf, base, k, wld),
                    z_sub_view(wbuf, right, base, wld),
                    &zopt, &rp_info, use_gpu_rr /* allow_reuse */,
                    trailing_c_known_finite, &rp_c_nf);
                const uint64_t rp_e = ozaki_mtl_now_ns();

                pp_join.wait();
                const uint64_t tr_a_e = ozaki_mtl_now_ns();
                prof.cpu_diag_herk_ms += pp_herk_ms;
                prof.cpu_panel_ms += pp_potrf_ms;
                prof.cpu_trsm_ms += pp_trtri_ms;
                prof.trailing_cpu_calls += 1;
                if (started_pp && rp_rc == 0) {
                    const uint64_t ov_s = std::max(rp_s, cpu_pp_s);
                    const uint64_t ov_e = std::min(rp_e, cpu_pp_e);
                    if (ov_e > ov_s) prof.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
                }

                if (rp_rc == 0) {
                    prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(rp_e - rp_s);
                    prof.trailing_gpu_calls += 1;
                    if (rp_info.fell_back_imbalance) prof.fell_back_4m_calls += 1;
                    if (rp_c_nf) trailing_c_known_finite = false;
                } else if (rp_rc == OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) {
                    trailing_c_known_finite = false;
                    const int fb_rc = ozaki_sme_neon_zgemm(
                        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_CONJ_TRANS,
                        r, p, jb,
                        (ozaki_complex64_t){-1.0, 0.0}, L21 + p, wld, L21, wld,
                        (ozaki_complex64_t){1.0, 0.0}, A22 + p, wld);
                    if (fb_rc != 0) {
                        err_rc = fb_rc;
                        break;
                    }
                    prof.trailing_cpu_calls += 1;
                } else {
                    err_rc = rp_rc;
                    break;
                }

                if (pp_herk_rc != 0) {
                    err_rc = pp_herk_rc;
                    break;
                }
                if (pp_potrf_sub < 0) {
                    err_rc = pp_potrf_sub;
                    break;
                }
                if (pp_potrf_sub > 0) {
                    info = base + pp_potrf_sub;
                    break;
                }
                if (pp_trtri_rc < 0) {
                    err_rc = pp_trtri_rc;
                    break;
                }

                /* Stage B: Either GPU ZHERK(RR) + GPU ZTRTRI L21=RP*W^H (when Stage-B ZTRTRI opted-in
                 * & accepted), OR classic overlapped CPU ztrsm(RP) || GPU ZHERK(RR)! */
                ozaki_complex64_t *L_rr = L21 + p;
                ozaki_complex64_t *A_rr = W + static_cast<size_t>(right) + static_cast<size_t>(right) * ld_sz;
                double tr_b_gpu = 0.0, tr_b_cpu = 0.0;

                if (want_stageb_trtri && pp_trtri_rc == 0 && trailing_c_known_finite) {
                    if (use_gpu_rr) {
                        ozaki_metal_zgemm_info_t rr_info = {};
                        bool rr_c_nf = false;
                        const uint64_t gpu_b_s = ozaki_mtl_now_ns();
                        const int rr_rc = l21_lease.update_rr(
                            r, jb,
                            z_sub_view(wbuf, right, k, wld),
                            z_sub_view(wbuf, right, right, wld),
                            &zopt, &rr_info, trailing_c_known_finite, &rr_c_nf);
                        const uint64_t gpu_b_e = ozaki_mtl_now_ns();
                        if (rr_rc == 0) {
                            prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(gpu_b_e - gpu_b_s);
                            prof.trailing_gpu_calls += 1;
                            if (rr_info.fell_back_imbalance) prof.fell_back_4m_calls += 1;
                            if (rr_c_nf) trailing_c_known_finite = false;
                        } else if (rr_rc == OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) {
                            trailing_c_known_finite = false;
                            const uint64_t h0 = ozaki_mtl_now_ns();
                            err_rc = ozaki_sme_neon_zherk_lower(r, jb, -1.0, L_rr, wld, 1.0, A_rr, wld);
                            prof.cpu_diag_herk_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - h0);
                            if (err_rc != 0) break;
                            prof.trailing_cpu_calls += 1;
                        } else {
                            err_rc = rr_rc;
                            break;
                        }
                    } else {
                        const uint64_t h0 = ozaki_mtl_now_ns();
                        err_rc = zsolver_run_herk_lower(
                            fp32_chol_mode, r, jb, -1.0, L_rr, wld, 1.0, A_rr, wld, used_fp32_ptr);
                        prof.cpu_diag_herk_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - h0);
                        if (err_rc != 0) break;
                        prof.trailing_cpu_calls += 1;
                    }

                    bool sb_gpu_ok = false;
                    if (trailing_c_known_finite) {
                        ozaki_metal_buf_view wt_view = {
                            trtri_scratch.w_buf[0], trtri_scratch.wt_byte_off[0], trtri_scratch.w_ld[0]
                        };
                        ozaki_metal_buf_view tmp_view = {trtri_scratch.tmp_buf, 0u, sb_tmp_ld};
                        ozaki_metal_zgemm_info_t tinfo = {};
                        bool t_c_nf = false;
                        const uint64_t tg0 = ozaki_mtl_now_ns();
                        const int grc = ozaki_metal_zgemm_blas_buffers_sync(
                            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            p, r, p,
                            (ozaki_complex64_t){1.0, 0.0},
                            wt_view,
                            z_sub_view(wbuf, right, base, wld),
                            (ozaki_complex64_t){0.0, 0.0},
                            tmp_view,
                            &zopt_trtri, &tinfo, true /* beta=0 */, &t_c_nf);
                        const uint64_t tg1 = ozaki_mtl_now_ns();
                        if (grc == 0) {
                            z_copy_cols_fast(
                                A22 + p, ld_sz, trtri_scratch.tmp_ptr,
                                static_cast<size_t>(sb_tmp_ld), r, p);
                            prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tg1 - tg0);
                            prof.trailing_gpu_calls += 1;
                            if (tinfo.fell_back_imbalance) prof.fell_back_4m_calls += 1;
                            if (t_c_nf) trailing_c_known_finite = false;
                            sb_gpu_ok = true;
                        } else if (grc == OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) {
                            trailing_c_known_finite = false;
                        } else {
                            err_rc = grc;
                            break;
                        }
                    }
                    if (!sb_gpu_ok) {
                        const uint64_t t0 = ozaki_mtl_now_ns();
                        err_rc = zsolver_run_trsm_right(
                            fp32_chol_mode, r, p, A22, wld, A22 + p, wld, used_fp32_ptr);
                        prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t0);
                        if (err_rc != 0) break;
                    }
                } else if (use_gpu_rr) {
                    int cpu_trsm_rc = 0;
                    uint64_t cpu_b_s = 0, cpu_b_e = 0;
                    OzakiAsyncJoin b_join(lookahead_worker);
                    int *rc_out = &cpu_trsm_rc;
                    uint64_t *cs_out = &cpu_b_s;
                    uint64_t *ce_out = &cpu_b_e;
                    const bool started_b = b_join.launch(^{
                        *cs_out = ozaki_mtl_now_ns();
                        *rc_out = zsolver_run_trsm_right(
                            fp32_chol_mode, r, p, A22, wld, A22 + p, wld, used_fp32_ptr);
                        *ce_out = ozaki_mtl_now_ns();
                    });

                    ozaki_metal_zgemm_info_t rr_info = {};
                    bool rr_c_nf = false;
                    const uint64_t gpu_b_s = ozaki_mtl_now_ns();
                    const int rr_rc = l21_lease.update_rr(
                        r, jb,
                        z_sub_view(wbuf, right, k, wld),
                        z_sub_view(wbuf, right, right, wld),
                        &zopt, &rr_info, trailing_c_known_finite, &rr_c_nf);
                    const uint64_t gpu_b_e = ozaki_mtl_now_ns();

                    b_join.wait();
                    tr_b_gpu = ozaki_mtl_ns_to_ms(gpu_b_e - gpu_b_s);
                    tr_b_cpu = ozaki_mtl_ns_to_ms(cpu_b_e - cpu_b_s);
                    if (started_b) {
                        prof.cpu_trsm_ms += tr_b_cpu;
                        if (rr_rc == 0) {
                            const uint64_t ov_s = std::max(gpu_b_s, cpu_b_s);
                            const uint64_t ov_e = std::min(gpu_b_e, cpu_b_e);
                            if (ov_e > ov_s) prof.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
                        }
                    } else {
                        const uint64_t t0 = ozaki_mtl_now_ns();
                        cpu_trsm_rc = zsolver_run_trsm_right(
                            fp32_chol_mode, r, p, A22, wld, A22 + p, wld, used_fp32_ptr);
                        prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t0);
                    }

                    if (rr_rc == 0) {
                        prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(gpu_b_e - gpu_b_s);
                        prof.trailing_gpu_calls += 1;
                        if (rr_info.fell_back_imbalance) prof.fell_back_4m_calls += 1;
                        if (rr_c_nf) trailing_c_known_finite = false;
                    } else if (rr_rc == OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) {
                        trailing_c_known_finite = false;
                        const uint64_t h0 = ozaki_mtl_now_ns();
                        err_rc = ozaki_sme_neon_zherk_lower(
                            r, jb, -1.0, L_rr, wld, 1.0, A_rr, wld);
                        prof.cpu_diag_herk_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - h0);
                        if (err_rc != 0) break;
                        prof.trailing_cpu_calls += 1;
                    } else {
                        err_rc = rr_rc;
                        break;
                    }
                    if (cpu_trsm_rc != 0) {
                        err_rc = cpu_trsm_rc;
                        break;
                    }
                } else {
                    const uint64_t t0 = ozaki_mtl_now_ns();
                    err_rc = zsolver_run_trsm_right(
                        fp32_chol_mode, r, p, A22, wld, A22 + p, wld, used_fp32_ptr);
                    prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t0);
                    if (err_rc != 0) break;

                    const uint64_t h0 = ozaki_mtl_now_ns();
                    err_rc = zsolver_run_herk_lower(
                        fp32_chol_mode, r, jb, -1.0, L_rr, wld, 1.0, A_rr, wld, used_fp32_ptr);
                    prof.cpu_diag_herk_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - h0);
                    if (err_rc != 0) break;
                    prof.trailing_cpu_calls += 1;
                }

                panel_already_prepared = true;
                if (zp_trace) {
                    const uint64_t tr_e = ozaki_mtl_now_ns();
                    fprintf(stderr,
                            "[ztrace potrf] k=%5d jb=%4d p=%4d r=%5d | prep=%6.2f | A: gpu_rp=%6.2f cpu_pp=%6.2f "
                            "(herk=%5.2f potrf=%5.2f trtri=%5.2f) wall=%6.2f | B: gpu_rr=%6.2f cpu_trsm=%6.2f "
                            "wall=%6.2f | step=%6.2f\n",
                            k, jb, p, r, ozaki_mtl_ns_to_ms(tr_prep_e - tr_step_s),
                            ozaki_mtl_ns_to_ms(rp_e - rp_s), ozaki_mtl_ns_to_ms(cpu_pp_e - cpu_pp_s),
                            pp_herk_ms, pp_potrf_ms, pp_trtri_ms,
                            ozaki_mtl_ns_to_ms(tr_a_e - tr_prep_e), tr_b_gpu, tr_b_cpu,
                            ozaki_mtl_ns_to_ms(tr_e - tr_a_e), ozaki_mtl_ns_to_ms(tr_e - tr_step_s));
                }
                k += jb;
                continue;
            }

            /* Non-lookahead or tail step: single native GPU ZHERK when large enough, else CPU ZHERK. */
            if (want_metal && z_trailing_uses_gpu(want_metal, is_apple10, ro, m_rem, m_rem, jb)) {
                ozaki_metal_zgemm_info_t ginfo = {};
                bool c_nf = false;
                const uint64_t gs = ozaki_mtl_now_ns();
                const int grc = ozaki_metal_zherk_buffers_sync(
                    ctx, m_rem, jb, -1.0,
                    z_sub_view(wbuf, base, k, wld),
                    1.0,
                    z_sub_view(wbuf, base, base, wld),
                    &zopt, &ginfo, trailing_c_known_finite, &c_nf);
                const uint64_t ge = ozaki_mtl_now_ns();
                if (grc == 0) {
                    prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(ge - gs);
                    prof.trailing_gpu_calls += 1;
                    if (ginfo.fell_back_imbalance) prof.fell_back_4m_calls += 1;
                    if (c_nf) trailing_c_known_finite = false;
                } else if (grc == OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) {
                    trailing_c_known_finite = false;
                    const uint64_t h0 = ozaki_mtl_now_ns();
                    err_rc = ozaki_sme_neon_zherk_lower(m_rem, jb, -1.0, L21, wld, 1.0, A22, wld);
                    prof.cpu_diag_herk_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - h0);
                    if (err_rc != 0) break;
                    prof.trailing_cpu_calls += 1;
                } else {
                    err_rc = grc;
                    break;
                }
            } else {
                const uint64_t h0 = ozaki_mtl_now_ns();
                err_rc = zsolver_run_herk_lower(
                    fp32_chol_mode, m_rem, jb, -1.0, L21, wld, 1.0, A22, wld, used_fp32_ptr);
                prof.cpu_diag_herk_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - h0);
                if (err_rc != 0) break;
                prof.trailing_cpu_calls += 1;
            }

            if (zp_trace) {
                const uint64_t tr_e = ozaki_mtl_now_ns();
                fprintf(stderr, "[ztrace potrf] k=%5d jb=%4d tail m_rem=%5d | prep=%6.2f | trail=%6.2f | step=%6.2f\n",
                        k, jb, m_rem, ozaki_mtl_ns_to_ms(tr_prep_e - tr_step_s),
                        ozaki_mtl_ns_to_ms(tr_e - tr_prep_e), ozaki_mtl_ns_to_ms(tr_e - tr_step_s));
            }
            k += jb;
        }

        if (err_rc == 0) {
            arena.copy_back();
        }
    }

    if (err_rc != 0) return err_rc;

    if (out_used_fp32) *out_used_fp32 = used_fp32_any.load(std::memory_order_relaxed);
    prof.actual_trailing_backend = resolve_actual_trailing_backend(
        ro.trailing_backend, ro.panel_backend, prof.trailing_gpu_calls, prof.trailing_cpu_calls);
    prof.total_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total_start);
    if (out_info) *out_info = info;
    if (out_profile) *out_profile = prof;
    return info;
}

int ozaki_metal_zpotrf(
    ozaki_metal_ctx_t *ctx,
    int n,
    ozaki_complex64_t *A, int lda,
    const ozaki_zsolver_options_t *options,
    int *out_info,
    ozaki_zsolver_profile_t *out_profile) {
    return zpotrf_impl(ctx, n, A, lda, options, out_info, out_profile,
                       false /* entry_known_finite */, true /* entry_diag_finite */,
                       false /* is_ir_primary */, false /* force_disable_trtri */,
                       true /* force_disable_fp32 */, nullptr);
}

int ozaki_metal_zpotrs(
    int n, int nrhs,
    const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *B, int ldb) {
    if (n < 0 || nrhs < 0) return -1;
    const int min_ld = (n > 0) ? n : 1;
    if (ldl < min_ld || ldb < min_ld) return -1;
    if (n == 0 || nrhs == 0) return 0;
    if (!L || !B || !z_matrices_disjoint(L, n, n, ldl, B, n, nrhs, ldb)) return -1;

    if (ozaki_sme_neon_ztrsm_left_lower_notrans(n, nrhs, L, ldl, B, ldb) != 0) return -1;
    if (ozaki_sme_neon_ztrsm_left_lower_conjtrans(n, nrhs, L, ldl, B, ldb) != 0) return -1;
    return 0;
}

/* ============================================================================
 * Internal & Public API: Hybrid GPU+CPU Complex General LU (ZGETRF / ZGETRS)
 * ============================================================================ */

static int zgetrf_impl(
    ozaki_metal_ctx_t *ctx,
    int m, int n,
    ozaki_complex64_t *A, int lda,
    int *ipiv_0based,
    const ozaki_zsolver_options_t *options,
    int *out_info,
    ozaki_zsolver_profile_t *out_profile,
    bool entry_known_finite,
    bool is_ir_primary,
    bool force_disable_trtri,
    bool force_disable_fp32,
    bool *out_used_fp32) {
    const uint64_t t_total_start = ozaki_mtl_now_ns();
    if (out_info) *out_info = 0;
    if (out_profile) std::memset(out_profile, 0, sizeof(*out_profile));
    if (out_used_fp32) *out_used_fp32 = false;

    if (m < 0 || n < 0 || lda < ((m > 0) ? m : 1)) return -1;

    const int k_min = std::min(m, n);
    ResolvedZSolverOptions ro = {};
    if (!zsolver_resolve_options(ctx, k_min, false, options, ro)) return -1;

    bool want_metal = (ro.trailing_backend == OZAKI_BACKEND_METAL);
    if (want_metal && !ctx) return -1;
    const bool is_apple10 = (ctx != nullptr && ozaki_metal_supports_apple10(ctx) != 0);

    bool use_trtri = false;
    double trtri_cond_limit = 100.0;
    int trtri_s_bump = 0;
    zsolver_resolve_trtri(
        false /* is_chol */, is_ir_primary, force_disable_trtri,
        use_trtri, trtri_cond_limit, trtri_s_bump);
    const bool use_fp32_panel = zsolver_resolve_lu_fp32_panel(
        is_ir_primary, ro.s, force_disable_fp32);
    const int fp32_lu_min_m = zsolver_parse_int_env("OZAKI_ZGETRF_FP32_MIN_M", 64, 32, 65536);
    bool used_fp32_any = false;

    if (m == 0 || n == 0) {
        if (out_profile) {
            out_profile->total_ms                = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total_start);
            out_profile->effective_nb            = 0;
            out_profile->actual_s                = ro.s;
            out_profile->actual_panel_backend    = ro.panel_backend;
            out_profile->actual_trailing_backend = ro.trailing_backend;
        }
        return 0;
    }

    size_t a_span = 0;
    if (!z_span_valid(A, m, n, lda, a_span) || !ipiv_0based) return -1;
    const size_t piv_bytes = static_cast<size_t>(k_min) * sizeof(int);
    const uintptr_t a_addr = reinterpret_cast<uintptr_t>(A);
    const uintptr_t p_addr = reinterpret_cast<uintptr_t>(ipiv_0based);
    if (piv_bytes > UINTPTR_MAX - p_addr ||
        (a_addr < p_addr + piv_bytes && p_addr < a_addr + a_span)) {
        return -1;
    }

    if (want_metal && !entry_known_finite && !z_rect_all_finite(m, n, A, lda)) {
        if (ro.trailing_was_auto) {
            ro.trailing_backend = ro.panel_backend;
            want_metal = false;
        } else {
            return -1;
        }
    }

    ozaki_zsolver_profile_t prof = {};
    prof.effective_nb         = std::min(k_min, ro.nb);
    prof.actual_s             = ro.s;
    prof.actual_panel_backend = ro.panel_backend;

    const ozaki_metal_zgemm_options_t zopt = make_zgemm_opts(ro);
    ozaki_metal_zgemm_options_t zopt_trtri = zopt;
    if (trtri_s_bump > 0 && ro.s < 16) {
        zopt_trtri.s = std::min(16, ro.s + trtri_s_bump);
    }

    int info = 0;
    int err_rc = 0;
    bool panel_already_factored = false;
    bool trailing_c_known_finite = true;
    struct ZLuPanelSlice {
        int c0;
        int c1;
        int swapped_end;
    };
    std::vector<ZLuPanelSlice> panel_slices; /* tracked for overlapped + end-deferred left zlaswp */

    @autoreleasepool {
        /* Strict RAII unwind order (AGENTS.md Rule 4):
         * ZAsyncJobGuard declared AFTER ZSolverArena and ZTrtriScratch so any in-flight GPU CB
         * drains BEFORE MTLBuffer release & arena free. */
        ZSolverArena arena;
        ZTrtriScratch trtri_scratch;
        ZAsyncJobGuard async_guard;
        err_rc = arena.init(ctx, want_metal, m, n, A, lda, a_span, false /* lower_only */);
        if (err_rc != 0) return err_rc;

        ozaki_complex64_t *W = arena.work_A;
        const int wld = arena.work_ld;
        const size_t ld_sz = static_cast<size_t>(wld);
        id<MTLBuffer> wbuf = arena.work_buf;
        id<MTLDevice> dev = want_metal ? ozaki_metal_get_device(ctx) : nil;

        const int trtri_min_n = zsolver_parse_int_env(
            "OZAKI_ZSOLVER_TRTRI_MIN_N", is_apple10 ? 1024 : 256, 64, 65536);
        const int trtri_min_jb = is_apple10 ? 256 : 128;
        const bool allow_fp32_trtri =
            is_ir_primary && (ro.s > 0 && ro.s <= 10) && !force_disable_trtri && !force_disable_fp32;
        const bool overlap_left_zlaswp =
            (zsolver_parse_int_env("OZAKI_ZGETRF_OVERLAP_LEFT_ZLASWP", 0, 0, 1) != 0);
        bool sched_app_enabled = true;
        const char *env_sched = std::getenv("OZAKI_ZGETRF_TRTRI_SCHED");
        if (env_sched && env_sched[0] != '\0') {
            if (strcasecmp(env_sched, "legacy") == 0 || strcasecmp(env_sched, "0") == 0) {
                sched_app_enabled = false;
            }
        }

        /* Pre-size 2-slot ZTrtriScratch once at peak dimensions to eliminate mid-loop reallocs. */
        if (use_trtri && want_metal && dev && k_min >= trtri_min_jb && n > trtri_min_jb) {
            int max_jb = 0;
            for (int kk = 0; kk < k_min; ) {
                const int jj = zsolver_step_nb(ro.adaptive_nb, false, ro.s, ro.nb, k_min - kk, k_min, kk);
                if (jj > max_jb) max_jb = jj;
                kk += jj;
            }
            const int first_jb = zsolver_step_nb(ro.adaptive_nb, false, ro.s, ro.nb, k_min, k_min, 0);
            const int max_n_rem = std::max(1, n - first_jb);
            if (max_jb >= trtri_min_jb && max_n_rem >= trtri_min_n) {
                const int peak_tmp_ld = ((max_jb + 7) / 8) * 8;
                (void)trtri_scratch.ensure_slot(dev, 0, max_jb);
                (void)trtri_scratch.ensure_slot(dev, 1, max_jb);
                (void)trtri_scratch.ensure_tmp(dev, peak_tmp_ld, max_n_rem);
            }
        }

        int pre_trtri_k = -1;
        int pre_trtri_jb = 0;
        int pre_trtri_rc = 1;
        int pre_trtri_slot = 0;
        bool has_pending_swp = false;
        int pending_swp_k0 = 0;
        int pending_swp_k1 = 0;

        auto flush_pending_swp = [&](int col0, int ncols) -> int {
            if (!has_pending_swp || ncols <= 0) return 0;
            const uint64_t ts0 = ozaki_mtl_now_ns();
            const int src = ozaki_sme_neon_zlaswp(
                ncols, W + static_cast<size_t>(col0) * ld_sz, wld,
                pending_swp_k0, pending_swp_k1, ipiv_0based);
            prof.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts0);
            return src;
        };

        /* Apply pending pivots up to `piv_end` to all left slices strictly within [0, safe_col_end).
         * Coalesces contiguous slices sharing the same swapped_end into one 18-core team call!
         * Safe to run in parallel with GPU A_right (which only touches columns >= safe_col_end). */
        auto apply_left_zlaswp_upto = [&](int safe_col_end, int piv_end) -> int {
            size_t s = 0;
            while (s < panel_slices.size() && panel_slices[s].c1 <= safe_col_end) {
                const int cur_end = panel_slices[s].swapped_end;
                if (cur_end >= piv_end) {
                    ++s;
                    continue;
                }
                const int col_start = panel_slices[s].c0;
                int col_end = panel_slices[s].c1;
                size_t s2 = s + 1;
                while (s2 < panel_slices.size() &&
                       panel_slices[s2].c1 <= safe_col_end &&
                       panel_slices[s2].c0 == col_end &&
                       panel_slices[s2].swapped_end == cur_end) {
                    col_end = panel_slices[s2].c1;
                    ++s2;
                }
                if (col_end > col_start) {
                    const int src = ozaki_sme_neon_zlaswp(
                        col_end - col_start, W + static_cast<size_t>(col_start) * ld_sz, wld,
                        cur_end, piv_end, ipiv_0based);
                    if (src != 0) return src;
                }
                for (size_t u = s; u < s2; ++u) {
                    panel_slices[u].swapped_end = piv_end;
                }
                s = s2;
            }
            return 0;
        };

        auto *lookahead_worker = want_metal && ro.lookahead ? ozaki_metal_solver_worker(ctx) : nullptr;
        for (int k = 0; k < k_min; ) {
            const int jb = zsolver_step_nb(ro.adaptive_nb, false, ro.s, ro.nb, k_min - k, k_min, k);
            const int k_next = k + jb;
            const int m_rem = m - k_next;
            const int n_rem = n - k_next;

            /* 1. Factor current panel W[k:m, k:k_next] if not already done by lookahead */
            if (!panel_already_factored) {
                ozaki_complex64_t *P = W + static_cast<size_t>(k) + static_cast<size_t>(k) * ld_sz;
                const uint64_t tp0 = ozaki_mtl_now_ns();
                const int pinfo = zsolver_run_lu_panel(
                    use_fp32_panel, fp32_lu_min_m, m - k, jb, P, wld, ipiv_0based + k, &used_fp32_any);
                prof.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
                if (pinfo < 0) {
                    err_rc = pinfo;
                    break;
                }
                for (int i = 0; i < jb; ++i) {
                    ipiv_0based[k + i] += k;
                }
                if (pinfo > 0 && info == 0) {
                    info = k + pinfo;
                }
                try {
                    panel_slices.push_back({k, k_next, k_next});
                } catch (...) {
                    err_rc = -2;
                    break;
                }
                has_pending_swp = (n_rem > 0);
                pending_swp_k0 = k;
                pending_swp_k1 = k_next;
            }
            panel_already_factored = false;

            if (n_rem <= 0) break;

            ozaki_complex64_t *L11 = W + static_cast<size_t>(k) + static_cast<size_t>(k) * ld_sz;
            ozaki_complex64_t *U12 = W + static_cast<size_t>(k) + static_cast<size_t>(k_next) * ld_sz;

            /* 2. Resolve guarded ZTRTRI(L11) (reusing precomputed W from previous lookahead if ready) */
            const bool have_pre_trtri = (pre_trtri_k == k && pre_trtri_jb == jb);
            const int saved_pre_rc = pre_trtri_rc;
            const int cur_slot = have_pre_trtri ? pre_trtri_slot : 0;
            pre_trtri_k = -1;
            pre_trtri_jb = 0;
            pre_trtri_rc = 1;

            const int tmp_ld = ((jb + 7) / 8) * 8;
            int grd_rc = 1;
            const bool trtri_eligible =
                use_trtri && want_metal && dev && trailing_c_known_finite &&
                n_rem >= trtri_min_n && jb >= trtri_min_jb;
            if (trtri_eligible) {
                if (have_pre_trtri) {
                    grd_rc = saved_pre_rc;
                    if (grd_rc == 0 && !trtri_scratch.ensure_tmp(dev, tmp_ld, n_rem)) {
                        grd_rc = 1;
                    }
                } else if (trtri_scratch.ensure(dev, cur_slot, jb, tmp_ld, n_rem)) {
                    double cond_est = 0.0;
                    const uint64_t ti0 = ozaki_mtl_now_ns();
                    grd_rc = zsolver_run_ztrtri_lower(
                        allow_fp32_trtri, jb, 1 /* unit_diag */, L11, wld,
                        trtri_scratch.w_ptr[cur_slot], trtri_scratch.w_ld[cur_slot],
                        trtri_cond_limit, &cond_est);
                    if (grd_rc == 0) {
                        z_transpose_square_block(
                            jb, trtri_scratch.w_ptr[cur_slot], trtri_scratch.w_ld[cur_slot],
                            trtri_scratch.wt_ptr[cur_slot], trtri_scratch.w_ld[cur_slot],
                            false /* unconj */);
                    }
                    prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ti0);
                }
                if (grd_rc < 0) {
                    err_rc = grd_rc;
                    break;
                }
            }

            const int jb_next = (m_rem > 0)
                ? zsolver_step_nb(ro.adaptive_nb, false, ro.s, ro.nb, std::min(m_rem, n_rem), k_min, k_next)
                : 0;
            const int n_right = n_rem - jb_next;
            const bool use_lookahead =
                (m_rem > 0) && ro.lookahead && want_metal && (n_right > 0) &&
                z_trailing_uses_gpu(want_metal, is_apple10, ro, m_rem, n_right, jb);
            const bool gpu_strip =
                use_lookahead && z_trailing_uses_gpu(want_metal, is_apple10, ro, m_rem, jb_next, jb);

            /* =====================================================================
             * Complex Schedule A++ (default when guarded ZTRTRI accepted):
             *   Phase 1: Strip zlaswp (~0.5ms) -> Overlap CPU right-zlaswp behind
             *            GPU U12_strip -> tmp_buf + GPU A_strip -= L21 * tmp_buf!
             *   Phase 2: Overlap GPU U12_right -> tmp_buf + GPU A_right -= L21 * tmp_buf
             *            behind CPU next_panel + CPU ztrtri(next_L11 -> w_buf[next_slot])!
             * Eliminates exposed right-zlaswp (~110ms) AND exposed U12_right (~160ms)!
             * ===================================================================== */
            const bool do_sched_app =
                sched_app_enabled && (grd_rc == 0) && use_lookahead && gpu_strip &&
                (wld % 8 == 0) && trtri_scratch.w_buf[cur_slot] && trtri_scratch.tmp_buf;

            if (do_sched_app) {
                ozaki_complex64_t *L21       = W + static_cast<size_t>(k_next) + static_cast<size_t>(k) * ld_sz;
                ozaki_complex64_t *A22       = W + static_cast<size_t>(k_next) + static_cast<size_t>(k_next) * ld_sz;
                ozaki_complex64_t *U12_right = U12 + static_cast<size_t>(jb_next) * ld_sz;
                ozaki_complex64_t *A_right   = A22 + static_cast<size_t>(jb_next) * ld_sz;

                /* A++.1: Swap ONLY strip columns [k_next, k_next + jb_next) (~0.5ms) */
                if (has_pending_swp) {
                    err_rc = flush_pending_swp(k_next, jb_next);
                    if (err_rc != 0) break;
                }

                /* A++.2 (Phase 1): Overlap CPU right-zlaswp behind GPU U12_strip + GPU A_strip */
                int right_swp_rc = 0;
                double right_swp_ms = 0.0;
                uint64_t swp_s = 0, swp_e = 0;
                OzakiAsyncJoin swp_join(lookahead_worker);
                bool started_swp = false;
                if (has_pending_swp && n_right > 0) {
                    int *rc_out = &right_swp_rc;
                    double *ms_out = &right_swp_ms;
                    uint64_t *cs_out = &swp_s;
                    uint64_t *ce_out = &swp_e;
                    const int sk0 = pending_swp_k0;
                    const int sk1 = pending_swp_k1;
                    ozaki_complex64_t *right_cols = W + static_cast<size_t>(k_next + jb_next) * ld_sz;
                    started_swp = swp_join.launch(^{
                        *cs_out = ozaki_mtl_now_ns();
                        *rc_out = ozaki_sme_neon_zlaswp(
                            n_right, right_cols, wld, sk0, sk1, ipiv_0based);
                        *ce_out = ozaki_mtl_now_ns();
                        *ms_out = ozaki_mtl_ns_to_ms(*ce_out - *cs_out);
                    });
                }

                ozaki_metal_buf_view wt_view = {
                    trtri_scratch.w_buf[cur_slot], trtri_scratch.wt_byte_off[cur_slot],
                    trtri_scratch.w_ld[cur_slot]
                };
                ozaki_metal_buf_view tmp_view = {trtri_scratch.tmp_buf, 0u, tmp_ld};

                ozaki_metal_zgemm_info_t us_info = {}, as_info = {};
                bool us_nf = false, as_nf = false;
                int grc_us = 0, grc_as = 1;
                const uint64_t gp1_s = ozaki_mtl_now_ns();
                grc_us = ozaki_metal_zgemm_blas_buffers_sync(
                    ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
                    jb_next, jb, jb,
                    (ozaki_complex64_t){1.0, 0.0},
                    z_sub_view(wbuf, k, k_next, wld),
                    wt_view,
                    (ozaki_complex64_t){0.0, 0.0},
                    tmp_view,
                    &zopt_trtri, &us_info, true /* beta=0 */, &us_nf);
                if (grc_us == 0) {
                    /* A_strip reads U12_strip directly from tmp_view (zero wait for copy)! */
                    grc_as = ozaki_metal_zgemm_blas_buffers_sync(
                        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        jb_next, m_rem, jb,
                        (ozaki_complex64_t){-1.0, 0.0},
                        tmp_view,
                        z_sub_view(wbuf, k_next, k, wld),
                        (ozaki_complex64_t){1.0, 0.0},
                        z_sub_view(wbuf, k_next, k_next, wld),
                        &zopt, &as_info, trailing_c_known_finite, &as_nf);
                }
                const uint64_t gp1_e = ozaki_mtl_now_ns();

                swp_join.wait();
                if (started_swp) {
                    prof.cpu_swap_ms += right_swp_ms;
                    const uint64_t ov_s = std::max(gp1_s, swp_s);
                    const uint64_t ov_e = std::min(gp1_e, swp_e);
                    if (ov_e > ov_s) prof.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
                } else if (has_pending_swp && n_right > 0) {
                    right_swp_rc = flush_pending_swp(k_next + jb_next, n_right);
                }
                has_pending_swp = false;
                if (right_swp_rc != 0) {
                    err_rc = right_swp_rc;
                    break;
                }

                if (grc_us == 0) {
                    z_copy_cols_fast(
                        U12, ld_sz, trtri_scratch.tmp_ptr,
                        static_cast<size_t>(tmp_ld), jb, jb_next);
                    prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(gp1_e - gp1_s);
                    prof.trailing_gpu_calls += 1;
                    if (us_info.fell_back_imbalance) prof.fell_back_4m_calls += 1;
                    if (us_nf) trailing_c_known_finite = false;

                    if (grc_as == 0) {
                        prof.trailing_gpu_calls += 1;
                        if (as_info.fell_back_imbalance) prof.fell_back_4m_calls += 1;
                        if (as_nf) trailing_c_known_finite = false;
                    } else if (grc_as == OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) {
                        trailing_c_known_finite = false;
                        err_rc = ozaki_sme_neon_zgemm(
                            OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            m_rem, jb_next, jb,
                            (ozaki_complex64_t){-1.0, 0.0}, L21, wld, U12, wld,
                            (ozaki_complex64_t){1.0, 0.0}, A22, wld);
                        if (err_rc != 0) break;
                        prof.trailing_cpu_calls += 1;
                    } else {
                        err_rc = grc_as;
                        break;
                    }
                } else if (grc_us == OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) {
                    trailing_c_known_finite = false;
                    const uint64_t tt0 = ozaki_mtl_now_ns();
                    err_rc = ozaki_sme_neon_ztrsm_left_lower_unit(jb, jb_next, L11, wld, U12, wld);
                    prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                    if (err_rc != 0) break;
                    err_rc = ozaki_sme_neon_zgemm(
                        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        m_rem, jb_next, jb,
                        (ozaki_complex64_t){-1.0, 0.0}, L21, wld, U12, wld,
                        (ozaki_complex64_t){1.0, 0.0}, A22, wld);
                    if (err_rc != 0) break;
                    prof.trailing_cpu_calls += 1;
                } else {
                    err_rc = grc_us;
                    break;
                }

                /* A++.3 (Phase 2): GPU updates U12_right in tmp_buf and then A_right.
                 * CPU overlaps the next panel, ZTRTRI, left ZLASWP and the copy of U12_right. */
                const int next_slot = 1 - cur_slot;
                const bool can_pre_trtri_next =
                    use_trtri && trailing_c_known_finite &&
                    (n_right >= trtri_min_n) && (jb_next >= trtri_min_jb) &&
                    trtri_scratch.ensure_slot(dev, next_slot, jb_next);

                int grc_ur = OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
                int grc_ar = OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE;
                ozaki_metal_zgemm_info_t ur_info = {}, ar_info = {};
                bool ur_nf = false, ar_nf = false;
                uint64_t gp2_s = 0, gp2_e = 0;
                std::atomic<int> ur_ready{0}; /* 0=pending, 1=U12_right ok in tmp_buf, -1=err/nf */
                OzakiAsyncJoin p2_join(lookahead_worker);
                bool started_p2 = false;
                if (trailing_c_known_finite) {
                    int *ur_rc_p = &grc_ur;
                    int *ar_rc_p = &grc_ar;
                    ozaki_metal_zgemm_info_t *ur_ip = &ur_info;
                    ozaki_metal_zgemm_info_t *ar_ip = &ar_info;
                    bool *ur_nfp = &ur_nf;
                    bool *ar_nfp = &ar_nf;
                    uint64_t *gs_p = &gp2_s;
                    uint64_t *ge_p = &gp2_e;
                    std::atomic<int> *ur_rdy_p = &ur_ready;
                    const ozaki_metal_buf_view a12r_v = z_sub_view(wbuf, k, k_next + jb_next, wld);
                    const ozaki_metal_buf_view l21_v  = z_sub_view(wbuf, k_next, k, wld);
                    const ozaki_metal_buf_view ar_v   = z_sub_view(wbuf, k_next, k_next + jb_next, wld);
                    const ozaki_metal_zgemm_options_t zopt_u = zopt_trtri;
                    const ozaki_metal_zgemm_options_t zopt_a = zopt;
                    const bool c_kf = trailing_c_known_finite;
                    started_p2 = p2_join.launch(^{
                        *gs_p = ozaki_mtl_now_ns();
                        const int r1 = ozaki_metal_zgemm_blas_buffers_sync(
                            ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
                            n_right, jb, jb,
                            (ozaki_complex64_t){1.0, 0.0},
                            a12r_v, wt_view,
                            (ozaki_complex64_t){0.0, 0.0},
                            tmp_view,
                            &zopt_u, ur_ip, true /* beta=0 */, ur_nfp);
                        *ur_rc_p = r1;
                        ur_rdy_p->store((r1 == 0) ? 1 : -1, std::memory_order_release);
                        if (r1 == 0) {
                            *ar_rc_p = ozaki_metal_zgemm_blas_buffers_sync(
                                ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                n_right, m_rem, jb,
                                (ozaki_complex64_t){-1.0, 0.0},
                                tmp_view, l21_v,
                                (ozaki_complex64_t){1.0, 0.0},
                                ar_v,
                                &zopt_a, ar_ip, c_kf, ar_nfp);
                        }
                        *ge_p = ozaki_mtl_now_ns();
                    });
                }

                /* Calling thread runs next_panel + next ZTRTRI (full SME ownership, zero contention!) */
                const uint64_t np_s = ozaki_mtl_now_ns();
                const int next_pinfo = zsolver_run_lu_panel(
                    use_fp32_panel, fp32_lu_min_m, m_rem, jb_next, A22, wld, ipiv_0based + k_next, &used_fp32_any);
                uint64_t np_e = ozaki_mtl_now_ns();
                prof.cpu_panel_ms += ozaki_mtl_ns_to_ms(np_e - np_s);

                if (can_pre_trtri_next && next_pinfo >= 0) {
                    double cond_est = 0.0;
                    const uint64_t ti0 = ozaki_mtl_now_ns();
                    const int next_grd_rc = zsolver_run_ztrtri_lower(
                        allow_fp32_trtri, jb_next, 1 /* unit_diag */, A22, wld,
                        trtri_scratch.w_ptr[next_slot], trtri_scratch.w_ld[next_slot],
                        trtri_cond_limit, &cond_est);
                    if (next_grd_rc == 0) {
                        z_transpose_square_block(
                            jb_next, trtri_scratch.w_ptr[next_slot], trtri_scratch.w_ld[next_slot],
                            trtri_scratch.wt_ptr[next_slot], trtri_scratch.w_ld[next_slot],
                            false /* unconj */);
                    }
                    const uint64_t ti1 = ozaki_mtl_now_ns();
                    prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ti1 - ti0);
                    np_e = ti1;
                    pre_trtri_k = k_next;
                    pre_trtri_jb = jb_next;
                    pre_trtri_rc = next_grd_rc;
                    pre_trtri_slot = next_slot;
                }

                /* Overlap left-column zlaswp on [0, k) behind still-in-flight GPU U12_right+A_right!
                 * GPU touches only columns >= k (L21=[k,k_next), U12_right/A_right=[k_next+jb_next,n)). */
                bool next_ipiv_shifted = false;
                int left_swp_rc = 0;
                if (overlap_left_zlaswp && started_p2 && next_pinfo >= 0 && k > 0) {
                    for (int i = 0; i < jb_next; ++i) {
                        ipiv_0based[k_next + i] += k_next;
                    }
                    next_ipiv_shifted = true;
                    const uint64_t ts_ov0 = ozaki_mtl_now_ns();
                    left_swp_rc = apply_left_zlaswp_upto(k, k_next + jb_next);
                    const uint64_t ts_ov1 = ozaki_mtl_now_ns();
                    prof.cpu_swap_ms += ozaki_mtl_ns_to_ms(ts_ov1 - ts_ov0);
                    np_e = ts_ov1;
                }

                /* Once U12_right is ready, copy it into rows [k, k_next),
                 * disjoint from the in-flight A_right update. */
                bool copied_u12_early = false;
                if (started_p2 && left_swp_rc == 0 && next_pinfo >= 0 &&
                    (k % 8 == 0) && (k_next % 8 == 0) && (wld % 8 == 0) &&
                    ur_ready.load(std::memory_order_acquire) == 1) {
                    z_copy_cols_fast(
                        U12_right, ld_sz, trtri_scratch.tmp_ptr,
                        static_cast<size_t>(tmp_ld), jb, n_right);
                    copied_u12_early = true;
                    np_e = ozaki_mtl_now_ns();
                }

                p2_join.wait();
                if (left_swp_rc != 0) {
                    err_rc = left_swp_rc;
                    break;
                }
                if (started_p2) {
                    if (grc_ur == 0) {
                        if (!copied_u12_early) {
                            z_copy_cols_fast(
                                U12_right, ld_sz, trtri_scratch.tmp_ptr,
                                static_cast<size_t>(tmp_ld), jb, n_right);
                        }
                        prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(gp2_e - gp2_s);
                        prof.trailing_gpu_calls += 1;
                        if (ur_info.fell_back_imbalance) prof.fell_back_4m_calls += 1;
                        if (ur_nf) trailing_c_known_finite = false;

                        if (grc_ar == 0) {
                            prof.trailing_gpu_calls += 1;
                            if (ar_info.fell_back_imbalance) prof.fell_back_4m_calls += 1;
                            if (ar_nf) trailing_c_known_finite = false;
                            const uint64_t ov_s = std::max(gp2_s, np_s);
                            const uint64_t ov_e = std::min(gp2_e, np_e);
                            if (ov_e > ov_s) prof.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
                        } else if (grc_ar == OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) {
                            trailing_c_known_finite = false;
                            err_rc = ozaki_sme_neon_zgemm(
                                OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                m_rem, n_right, jb,
                                (ozaki_complex64_t){-1.0, 0.0}, L21, wld, U12_right, wld,
                                (ozaki_complex64_t){1.0, 0.0}, A_right, wld);
                            if (err_rc != 0) break;
                            prof.trailing_cpu_calls += 1;
                        } else {
                            err_rc = grc_ar;
                            break;
                        }
                    } else if (grc_ur == OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) {
                        trailing_c_known_finite = false;
                        const uint64_t tt0 = ozaki_mtl_now_ns();
                        err_rc = ozaki_sme_neon_ztrsm_left_lower_unit(jb, n_right, L11, wld, U12_right, wld);
                        prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                        if (err_rc != 0) break;
                        err_rc = ozaki_sme_neon_zgemm(
                            OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            m_rem, n_right, jb,
                            (ozaki_complex64_t){-1.0, 0.0}, L21, wld, U12_right, wld,
                            (ozaki_complex64_t){1.0, 0.0}, A_right, wld);
                        if (err_rc != 0) break;
                        prof.trailing_cpu_calls += 1;
                    } else {
                        err_rc = grc_ur;
                        break;
                    }
                } else {
                    const uint64_t tt0 = ozaki_mtl_now_ns();
                    err_rc = ozaki_sme_neon_ztrsm_left_lower_unit(jb, n_right, L11, wld, U12_right, wld);
                    prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                    if (err_rc != 0) break;
                    err_rc = ozaki_sme_neon_zgemm(
                        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        m_rem, n_right, jb,
                        (ozaki_complex64_t){-1.0, 0.0}, L21, wld, U12_right, wld,
                        (ozaki_complex64_t){1.0, 0.0}, A_right, wld);
                    if (err_rc != 0) break;
                    prof.trailing_cpu_calls += 1;
                }

                if (next_pinfo < 0) {
                    err_rc = next_pinfo;
                    break;
                }
                if (!next_ipiv_shifted) {
                    for (int i = 0; i < jb_next; ++i) {
                        ipiv_0based[k_next + i] += k_next;
                    }
                }
                if (next_pinfo > 0 && info == 0) {
                    info = k_next + next_pinfo;
                }
                try {
                    panel_slices.push_back({k_next, k_next + jb_next, k_next + jb_next});
                } catch (...) {
                    err_rc = -2;
                    break;
                }
                /* Defer next panel's right-column zlaswp to next iteration's Phase 1! */
                has_pending_swp = true;
                pending_swp_k0 = k_next;
                pending_swp_k1 = k_next + jb_next;
                panel_already_factored = true;
                k += jb;
                continue;
            }

            /* Non-Schedule-A++ path (legacy U12_all, TRTRI=0, rejected panel, or tail step):
             * flush any deferred right-column zlaswp synchronously first. */
            if (has_pending_swp) {
                err_rc = flush_pending_swp(k_next, n_rem);
                has_pending_swp = false;
                if (err_rc != 0) break;
            }

            /* Legacy Wave 1 ZTRTRI path: U12_all = W * A12_all before A_strip */
            bool trtri_u12_done = false;
            if (trtri_eligible && grd_rc == 0 && trtri_scratch.w_buf[cur_slot] && trtri_scratch.tmp_buf) {
                ozaki_metal_buf_view wt_view = {
                    trtri_scratch.w_buf[cur_slot], trtri_scratch.wt_byte_off[cur_slot],
                    trtri_scratch.w_ld[cur_slot]
                };
                ozaki_metal_buf_view tmp_view = {trtri_scratch.tmp_buf, 0u, tmp_ld};
                ozaki_metal_zgemm_info_t tinfo = {};
                bool t_c_nf = false;
                const uint64_t tg0 = ozaki_mtl_now_ns();
                const int grc = ozaki_metal_zgemm_blas_buffers_sync(
                    ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
                    n_rem, jb, jb,
                    (ozaki_complex64_t){1.0, 0.0},
                    z_sub_view(wbuf, k, k_next, wld),
                    wt_view,
                    (ozaki_complex64_t){0.0, 0.0},
                    tmp_view,
                    &zopt_trtri, &tinfo, true /* beta=0 */, &t_c_nf);
                const uint64_t tg1 = ozaki_mtl_now_ns();
                if (grc == 0) {
                    z_copy_cols_fast(
                        U12, ld_sz, trtri_scratch.tmp_ptr,
                        static_cast<size_t>(tmp_ld), jb, n_rem);
                    prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tg1 - tg0);
                    prof.trailing_gpu_calls += 1;
                    if (tinfo.fell_back_imbalance) prof.fell_back_4m_calls += 1;
                    if (t_c_nf) trailing_c_known_finite = false;
                    trtri_u12_done = true;
                } else if (grc == OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) {
                    trailing_c_known_finite = false;
                } else {
                    err_rc = grc;
                    break;
                }
            }

            if (m_rem <= 0) {
                if (!trtri_u12_done) {
                    const uint64_t tt0 = ozaki_mtl_now_ns();
                    err_rc = ozaki_sme_neon_ztrsm_left_lower_unit(jb, n_rem, L11, wld, U12, wld);
                    prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                }
                break;
            }

            ozaki_complex64_t *L21 = W + static_cast<size_t>(k_next) + static_cast<size_t>(k) * ld_sz;
            ozaki_complex64_t *A22 = W + static_cast<size_t>(k_next) + static_cast<size_t>(k_next) * ld_sz;

            if (use_lookahead) {
                /* Stage A: Solve priority strip U12_strip (jb x jb_next) on CPU unless solved by ZTRTRI */
                if (!trtri_u12_done) {
                    const uint64_t tt0 = ozaki_mtl_now_ns();
                    err_rc = ozaki_sme_neon_ztrsm_left_lower_unit(jb, jb_next, L11, wld, U12, wld);
                    prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                    if (err_rc != 0) break;
                }

                ozaki_complex64_t *U12_right = U12 + static_cast<size_t>(jb_next) * ld_sz;
                ozaki_complex64_t *A_right   = A22 + static_cast<size_t>(jb_next) * ld_sz;

                /* Stage B: Update priority strip A_strip (m_rem x jb_next) on GPU via ZL21Lease,
                 * while overlapping CPU ztrsm(U12_right) when not already solved by ZTRTRI. */
                const bool gpu_strip = z_trailing_uses_gpu(want_metal, is_apple10, ro, m_rem, jb_next, jb);
                const int u12_mode = zsolver_parse_int_env("OZAKI_ZGETRF_GPU_U12", 0, 0, 2);
                const int u12_min_n = zsolver_parse_int_env(
                    "OZAKI_ZGETRF_GPU_U12_MIN_N", 3072, 128, 65536);
                const int u12_min_jb = (u12_min_n < 1024) ? 128 : 512;
                const bool use_gpu_u12 =
                    !trtri_u12_done &&
                    (u12_mode > 0) && gpu_strip && trailing_c_known_finite &&
                    (jb >= u12_min_jb) && (n_right >= u12_min_n);
                const int u12_jb1 = use_gpu_u12 ? ((jb / 2) & ~15) : jb;
                const int u12_jb2 = jb - u12_jb1;

                OzakiMetalZL21Lease l21_lease(ctx);
                int u12r_rc = 0;
                double u12r_ms = 0.0;
                uint64_t u12r_s = 0, u12r_e = 0;
                OzakiAsyncJoin u12_join(lookahead_worker);
                bool started_u12r = false;

                if (!trtri_u12_done && gpu_strip) {
                    int *rc_out = &u12r_rc;
                    double *ms_out = &u12r_ms;
                    uint64_t *cs_out = &u12r_s;
                    uint64_t *ce_out = &u12r_e;
                    started_u12r = u12_join.launch(^{
                        *cs_out = ozaki_mtl_now_ns();
                        *rc_out = ozaki_sme_neon_ztrsm_left_lower_unit(
                            u12_jb1, n_right, L11, wld, U12_right, wld);
                        *ce_out = ozaki_mtl_now_ns();
                        *ms_out = ozaki_mtl_ns_to_ms(*ce_out - *cs_out);
                    });
                }

                bool strip_done = false;
                uint64_t gs0 = 0, gs1 = 0;
                if (gpu_strip) {
                    ozaki_metal_zgemm_info_t sinfo = {};
                    bool strip_c_nf = false;
                    gs0 = ozaki_mtl_now_ns();
                    const int src = l21_lease.update_strip(
                        OZAKI_NO_TRANS, m_rem, jb_next, jb,
                        z_sub_view(wbuf, k_next, k, wld),
                        z_sub_view(wbuf, k, k_next, wld),
                        z_sub_view(wbuf, k_next, k_next, wld),
                        &zopt, &sinfo, !use_gpu_u12 /* allow_reuse */,
                        trailing_c_known_finite, &strip_c_nf);
                    gs1 = ozaki_mtl_now_ns();
                    if (src == 0) {
                        prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(gs1 - gs0);
                        prof.trailing_gpu_calls += 1;
                        if (sinfo.fell_back_imbalance) prof.fell_back_4m_calls += 1;
                        if (strip_c_nf) trailing_c_known_finite = false;
                        strip_done = true;
                    } else if (src == OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) {
                        trailing_c_known_finite = false;
                    } else {
                        err_rc = src;
                    }
                }

                u12_join.wait();
                if (started_u12r) {
                    prof.cpu_trsm_ms += u12r_ms;
                    if (strip_done) {
                        const uint64_t ov_s = std::max(gs0, u12r_s);
                        const uint64_t ov_e = std::min(gs1, u12r_e);
                        if (ov_e > ov_s) prof.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
                    }
                }
                if (err_rc != 0) break;
                if (u12r_rc != 0) {
                    err_rc = u12r_rc;
                    break;
                }
                if (!trtri_u12_done && !started_u12r) {
                    const uint64_t tt0 = ozaki_mtl_now_ns();
                    err_rc = ozaki_sme_neon_ztrsm_left_lower_unit(u12_jb1, n_right, L11, wld, U12_right, wld);
                    prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                    if (err_rc != 0) break;
                }
                if (!strip_done) {
                    err_rc = ozaki_sme_neon_zgemm(
                        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        m_rem, jb_next, jb,
                        (ozaki_complex64_t){-1.0, 0.0}, L21, wld, U12, wld,
                        (ozaki_complex64_t){1.0, 0.0}, A22, wld);
                    if (err_rc != 0) break;
                    prof.trailing_cpu_calls += 1;
                }

                /* Stage B.2: Complete bottom U12_right[u12_jb1:jb, :] via GPU ZGEMM + tiny CPU TRSMs! */
                if (use_gpu_u12 && u12_jb2 > 0) {
                    auto run_u12_sub_update = [&](int row_off, int m_sub, int k_sub) -> int {
                        const int src_row = row_off - k_sub;
                        if (trailing_c_known_finite) {
                            ozaki_metal_zgemm_info_t uinfo = {};
                            bool u_c_nf = false;
                            const uint64_t ug0 = ozaki_mtl_now_ns();
                            const int urc = ozaki_metal_zgemm_blas_buffers_sync(
                                ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                m_sub, n_right, k_sub,
                                (ozaki_complex64_t){-1.0, 0.0},
                                z_sub_view(wbuf, k + row_off, k + src_row, wld),
                                z_sub_view(wbuf, k + src_row, k_next + jb_next, wld),
                                (ozaki_complex64_t){1.0, 0.0},
                                z_sub_view(wbuf, k + row_off, k_next + jb_next, wld),
                                &zopt, &uinfo, trailing_c_known_finite, &u_c_nf);
                            const uint64_t ug1 = ozaki_mtl_now_ns();
                            if (urc == 0) {
                                prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(ug1 - ug0);
                                prof.trailing_gpu_calls += 1;
                                if (uinfo.fell_back_imbalance) prof.fell_back_4m_calls += 1;
                                if (u_c_nf) trailing_c_known_finite = false;
                                return 0;
                            }
                            if (urc != OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) {
                                return urc;
                            }
                            trailing_c_known_finite = false;
                        }
                        const uint64_t fb0 = ozaki_mtl_now_ns();
                        const int fb_rc = ozaki_sme_neon_zgemm(
                            OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            m_sub, n_right, k_sub,
                            (ozaki_complex64_t){-1.0, 0.0},
                            L11 + static_cast<size_t>(row_off) + static_cast<size_t>(src_row) * ld_sz, wld,
                            U12_right + static_cast<size_t>(src_row), wld,
                            (ozaki_complex64_t){1.0, 0.0},
                            U12_right + static_cast<size_t>(row_off), wld);
                        prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - fb0);
                        if (fb_rc == 0) prof.trailing_cpu_calls += 1;
                        return fb_rc;
                    };

                    err_rc = run_u12_sub_update(u12_jb1, u12_jb2, u12_jb1);
                    if (err_rc != 0) break;

                    if (u12_mode == 2 && u12_jb2 >= 256 && trailing_c_known_finite) {
                        const int jb2a = (u12_jb2 / 2) & ~15;
                        const int jb2b = u12_jb2 - jb2a;
                        const uint64_t tt1 = ozaki_mtl_now_ns();
                        err_rc = ozaki_sme_neon_ztrsm_left_lower_unit(
                            jb2a, n_right,
                            L11 + static_cast<size_t>(u12_jb1) + static_cast<size_t>(u12_jb1) * ld_sz, wld,
                            U12_right + static_cast<size_t>(u12_jb1), wld);
                        prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt1);
                        if (err_rc != 0) break;

                        err_rc = run_u12_sub_update(u12_jb1 + jb2a, jb2b, jb2a);
                        if (err_rc != 0) break;

                        const uint64_t tt2 = ozaki_mtl_now_ns();
                        err_rc = ozaki_sme_neon_ztrsm_left_lower_unit(
                            jb2b, n_right,
                            L11 + static_cast<size_t>(u12_jb1 + jb2a) +
                                static_cast<size_t>(u12_jb1 + jb2a) * ld_sz,
                            wld,
                            U12_right + static_cast<size_t>(u12_jb1 + jb2a), wld);
                        prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt2);
                        if (err_rc != 0) break;
                    } else {
                        const uint64_t tt1 = ozaki_mtl_now_ns();
                        err_rc = ozaki_sme_neon_ztrsm_left_lower_unit(
                            u12_jb2, n_right,
                            L11 + static_cast<size_t>(u12_jb1) + static_cast<size_t>(u12_jb1) * ld_sz, wld,
                            U12_right + static_cast<size_t>(u12_jb1), wld);
                        prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt1);
                        if (err_rc != 0) break;
                    }
                }

                /* Stage C: Async GPU A_right -= L21 * U12_right (reusing cached L21, zero
                 * check_finite(C)!) overlapped directly with CPU next panel on calling thread! */
                const uint64_t gr0 = ozaki_mtl_now_ns();
                const int sub_rc = l21_lease.submit_right_async(
                    m_rem, n_right, jb,
                    z_sub_view(wbuf, k_next, k, wld),
                    z_sub_view(wbuf, k, k_next + jb_next, wld),
                    z_sub_view(wbuf, k_next, k_next + jb_next, wld),
                    &zopt, &async_guard.job, trailing_c_known_finite);
                if (sub_rc != 0 && sub_rc != OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) {
                    err_rc = sub_rc;
                    break;
                }

                const uint64_t np_s = ozaki_mtl_now_ns();
                const int next_pinfo = zsolver_run_lu_panel(
                    use_fp32_panel, fp32_lu_min_m, m_rem, jb_next, A22, wld, ipiv_0based + k_next, &used_fp32_any);
                uint64_t np_e = ozaki_mtl_now_ns();
                prof.cpu_panel_ms += ozaki_mtl_ns_to_ms(np_e - np_s);

                /* Overlap next step's guarded ZTRTRI(next_L11) + W^T transpose behind
                 * the still-in-flight GPU A_right (async_guard.job never touches trtri_scratch)! */
                if (use_trtri && want_metal && dev && trailing_c_known_finite &&
                    next_pinfo >= 0 && n_right >= trtri_min_n && jb_next >= trtri_min_jb) {
                    const int next_tmp_ld = ((jb_next + 7) / 8) * 8;
                    if (trtri_scratch.ensure(dev, 0, jb_next, next_tmp_ld, n_right)) {
                        double cond_est = 0.0;
                        const uint64_t ti0 = ozaki_mtl_now_ns();
                        const int next_grd_rc = zsolver_run_ztrtri_lower(
                            allow_fp32_trtri, jb_next, 1 /* unit_diag */, A22, wld,
                            trtri_scratch.w_ptr[0], trtri_scratch.w_ld[0],
                            trtri_cond_limit, &cond_est);
                        if (next_grd_rc == 0) {
                            z_transpose_square_block(
                                jb_next, trtri_scratch.w_ptr[0], trtri_scratch.w_ld[0],
                                trtri_scratch.wt_ptr[0], trtri_scratch.w_ld[0], false /* unconj */);
                        }
                        const uint64_t ti1 = ozaki_mtl_now_ns();
                        prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ti1 - ti0);
                        np_e = ti1;
                        pre_trtri_k = k_next;
                        pre_trtri_jb = jb_next;
                        pre_trtri_rc = next_grd_rc;
                        pre_trtri_slot = 0;
                    }
                }

                bool next_ipiv_shifted = false;
                int left_swp_rc = 0;
                if (overlap_left_zlaswp && sub_rc == 0 && next_pinfo >= 0 && k > 0) {
                    for (int i = 0; i < jb_next; ++i) {
                        ipiv_0based[k_next + i] += k_next;
                    }
                    next_ipiv_shifted = true;
                    const uint64_t ts_ov0 = ozaki_mtl_now_ns();
                    left_swp_rc = apply_left_zlaswp_upto(k, k_next + jb_next);
                    const uint64_t ts_ov1 = ozaki_mtl_now_ns();
                    prof.cpu_swap_ms += ozaki_mtl_ns_to_ms(ts_ov1 - ts_ov0);
                    np_e = ts_ov1;
                }

                ozaki_metal_zgemm_info_t rinfo = {};
                bool right_c_nf = false;
                const int rrc = (sub_rc == OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE)
                    ? OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE
                    : async_guard.wait(&rinfo, &right_c_nf);
                const uint64_t gr1 = ozaki_mtl_now_ns();
                if (left_swp_rc != 0) {
                    err_rc = left_swp_rc;
                    break;
                }

                if (rrc == 0) {
                    prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(gr1 - gr0);
                    prof.trailing_gpu_calls += 1;
                    if (rinfo.fell_back_imbalance) prof.fell_back_4m_calls += 1;
                    if (right_c_nf) trailing_c_known_finite = false;
                    const uint64_t ov_s = std::max(gr0, np_s);
                    const uint64_t ov_e = std::min(gr1, np_e);
                    if (ov_e > ov_s) prof.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
                } else if (rrc == OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) {
                    trailing_c_known_finite = false;
                    const int fb_rc = ozaki_sme_neon_zgemm(
                        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        m_rem, n_right, jb,
                        (ozaki_complex64_t){-1.0, 0.0}, L21, wld, U12_right, wld,
                        (ozaki_complex64_t){1.0, 0.0}, A_right, wld);
                    if (fb_rc != 0) {
                        err_rc = fb_rc;
                        break;
                    }
                    prof.trailing_cpu_calls += 1;
                } else {
                    err_rc = rrc;
                    break;
                }

                if (next_pinfo < 0) {
                    err_rc = next_pinfo;
                    break;
                }
                if (!next_ipiv_shifted) {
                    for (int i = 0; i < jb_next; ++i) {
                        ipiv_0based[k_next + i] += k_next;
                    }
                }
                if (next_pinfo > 0 && info == 0) {
                    info = k_next + next_pinfo;
                }
                try {
                    panel_slices.push_back({k_next, k_next + jb_next, k_next + jb_next});
                } catch (...) {
                    err_rc = -2;
                    break;
                }

                /* Apply next panel's pivots to right columns [k_next + jb_next, n) */
                const uint64_t ts0 = ozaki_mtl_now_ns();
                err_rc = ozaki_sme_neon_zlaswp(
                    n_right, W + static_cast<size_t>(k_next + jb_next) * ld_sz, wld,
                    k_next, k_next + jb_next, ipiv_0based);
                prof.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts0);
                if (err_rc != 0) break;

                panel_already_factored = true;
                k += jb;
                continue;
            }

            /* Serial or tail step */
            if (!trtri_u12_done) {
                const uint64_t tt0 = ozaki_mtl_now_ns();
                err_rc = ozaki_sme_neon_ztrsm_left_lower_unit(jb, n_rem, L11, wld, U12, wld);
                prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                if (err_rc != 0) break;
            }

            bool full_done = false;
            if (z_trailing_uses_gpu(want_metal, is_apple10, ro, m_rem, n_rem, jb)) {
                ozaki_metal_zgemm_info_t finfo = {};
                bool full_c_nf = false;
                const uint64_t tg0 = ozaki_mtl_now_ns();
                /* RowMajor transpose view: A22^T(n_rem, m_rem) -= U12^T(n_rem, jb) * L21^T(jb, m_rem) */
                const int grc = ozaki_metal_zgemm_blas_buffers_sync(
                    ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                    n_rem, m_rem, jb,
                    (ozaki_complex64_t){-1.0, 0.0},
                    z_sub_view(wbuf, k, k_next, wld),
                    z_sub_view(wbuf, k_next, k, wld),
                    (ozaki_complex64_t){1.0, 0.0},
                    z_sub_view(wbuf, k_next, k_next, wld),
                    &zopt, &finfo, trailing_c_known_finite, &full_c_nf);
                if (grc == 0) {
                    prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tg0);
                    prof.trailing_gpu_calls += 1;
                    if (finfo.fell_back_imbalance) prof.fell_back_4m_calls += 1;
                    if (full_c_nf) trailing_c_known_finite = false;
                    full_done = true;
                } else if (grc == OZAKI_METAL_ZHERK_UNTOUCHED_NONFINITE) {
                    trailing_c_known_finite = false;
                } else {
                    err_rc = grc;
                    break;
                }
            }
            if (!full_done) {
                err_rc = ozaki_sme_neon_zgemm(
                    OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                    m_rem, n_rem, jb,
                    (ozaki_complex64_t){-1.0, 0.0}, L21, wld, U12, wld,
                    (ozaki_complex64_t){1.0, 0.0}, A22, wld);
                if (err_rc != 0) break;
                prof.trailing_cpu_calls += 1;
            }

            k += jb;
        }

        /* Finish any remaining tail left ZLASWP slices not already overlapped behind GPU A_right. */
        if (err_rc == 0 && panel_slices.size() > 1) {
            const uint64_t ts_left = ozaki_mtl_now_ns();
            err_rc = apply_left_zlaswp_upto(k_min, k_min);
            prof.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts_left);
        }

        if (err_rc == 0) {
            arena.copy_back();
        }
    }

    if (err_rc != 0) return err_rc;

    if (out_used_fp32) *out_used_fp32 = used_fp32_any;
    prof.actual_trailing_backend = resolve_actual_trailing_backend(
        ro.trailing_backend, ro.panel_backend, prof.trailing_gpu_calls, prof.trailing_cpu_calls);
    prof.total_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total_start);
    if (out_info) *out_info = info;
    if (out_profile) *out_profile = prof;
    return info;
}

int ozaki_metal_zgetrf(
    ozaki_metal_ctx_t *ctx,
    int m, int n,
    ozaki_complex64_t *A, int lda,
    int *ipiv_0based,
    const ozaki_zsolver_options_t *options,
    int *out_info,
    ozaki_zsolver_profile_t *out_profile) {
    return zgetrf_impl(ctx, m, n, A, lda, ipiv_0based, options, out_info, out_profile,
                       false /* entry_known_finite */, false /* is_ir_primary */,
                       false /* force_disable_trtri */, true /* force_disable_fp32 */, nullptr);
}

int ozaki_metal_zgetrs(
    int n, int nrhs,
    const ozaki_complex64_t *LU, int lda,
    const int *ipiv_0based,
    ozaki_complex64_t *B, int ldb) {
    if (n < 0 || nrhs < 0) return -1;
    const int min_ld = (n > 0) ? n : 1;
    if (lda < min_ld || ldb < min_ld) return -1;
    if (n == 0 || nrhs == 0) return 0;
    if (!LU || !ipiv_0based || !B || !z_matrices_disjoint(LU, n, n, lda, B, n, nrhs, ldb)) {
        return -1;
    }
    for (int i = 0; i < n; ++i) {
        if (ipiv_0based[i] < 0 || ipiv_0based[i] >= n) return -1;
    }
    if (ozaki_sme_neon_zlaswp(nrhs, B, ldb, 0, n, ipiv_0based) != 0) return -1;
    if (ozaki_sme_neon_ztrsm_left_lower_unit(n, nrhs, LU, lda, B, ldb) != 0) return -1;
    if (ozaki_sme_neon_ztrsm_left_upper(n, nrhs, LU, lda, B, ldb) != 0) return -1;
    return 0;
}

/* ============================================================================
 * Round 4 Wave 3: Complex Ozaki-II Mixed-Precision Iterative Refinement
 * (ozaki_metal_zgesv_ir & ozaki_metal_zposv_ir)
 * ============================================================================ */

namespace {

struct ZIrCopyNormCtx {
    int N;
    bool lower_only;
    const ozaki_complex64_t *A;
    size_t lda;
    ozaki_complex64_t *A_work;
    size_t work_ld;
    double *row_partials; /* max_t * N doubles */
    int active_threads;
    int bad_offdiag[18];  /* non-finite off-diagonal or +Inf real diag */
    int diag_nonfin[18];  /* any non-finite diag */
};

static inline void zir_copy_norm_col_range(
    const ozaki_complex64_t *src, ozaki_complex64_t *dst,
    double *rsum, int start, int end, double *out_col_sum, int *out_bad_od) {
    int i = start;
#if defined(__APPLE__) && defined(__aarch64__)
    const uint64x2_t vzero_u  = vdupq_n_u64(0ULL);
    const uint64x2_t vlo_bits = vdupq_n_u64(0x21F0000000000000ULL); /* 2^-480 */
    const uint64x2_t vhi_bits = vdupq_n_u64(0x5DF0000000000000ULL); /* 2^+480 */
    float64x2_t vcol = vdupq_n_f64(0.0);
    for (; i + 1 < end; i += 2) {
        const float64x2x2_t z = vld2q_f64(reinterpret_cast<const double *>(src + i));
        vst2q_f64(reinterpret_cast<double *>(dst + i), z);
        const uint64x2_t u_ar = vreinterpretq_u64_f64(vabsq_f64(z.val[0]));
        const uint64x2_t u_ai = vreinterpretq_u64_f64(vabsq_f64(z.val[1]));
        const uint64x2_t both_hi = vandq_u64(vcleq_u64(u_ar, vhi_bits),
                                             vcleq_u64(u_ai, vhi_bits));
        const uint64x2_t both_zero = vceqq_u64(vorrq_u64(u_ar, u_ai), vzero_u);
        const uint64x2_t either_lo = vorrq_u64(vcgeq_u64(u_ar, vlo_bits),
                                               vcgeq_u64(u_ai, vlo_bits));
        const uint64x2_t ok = vandq_u64(both_hi, vorrq_u64(both_zero, either_lo));
        if ((vgetq_lane_u64(ok, 0) & vgetq_lane_u64(ok, 1)) != 0ULL) {
            const float64x2_t sq = vaddq_f64(vmulq_f64(z.val[0], z.val[0]),
                                             vmulq_f64(z.val[1], z.val[1]));
            const float64x2_t mag = vsqrtq_f64(sq);
            vst1q_f64(rsum + i, vaddq_f64(vld1q_f64(rsum + i), mag));
            if (out_col_sum) vcol = vaddq_f64(vcol, mag);
        } else {
            for (int t = 0; t < 2; ++t) {
                const double re = src[i + t].re;
                const double im = src[i + t].im;
                if (!std::isfinite(re) || !std::isfinite(im)) *out_bad_od = 1;
                const double mag = std::hypot(re, im);
                rsum[i + t] += mag;
                if (out_col_sum) *out_col_sum += mag;
            }
        }
    }
    if (out_col_sum) {
        *out_col_sum += vgetq_lane_f64(vcol, 0) + vgetq_lane_f64(vcol, 1);
    }
#endif
    for (; i < end; ++i) {
        dst[i] = src[i];
        const double re = src[i].re;
        const double im = src[i].im;
        if (!std::isfinite(re) || !std::isfinite(im)) *out_bad_od = 1;
        const double mag = std::hypot(re, im);
        rsum[i] += mag;
        if (out_col_sum) *out_col_sum += mag;
    }
}

static void zir_copy_norm_worker(int tid, int nthreads, void *opaque) {
    auto *ctx = static_cast<ZIrCopyNormCtx *>(opaque);
    const int N = ctx->N;
    const size_t n_sz = static_cast<size_t>(N);
    const size_t lda = ctx->lda;
    const size_t wld = ctx->work_ld;
    double *rsum = ctx->row_partials + static_cast<size_t>(tid) * n_sz;
    std::memset(rsum, 0, n_sz * sizeof(double));
    int bad_od = 0;
    int bad_dg = 0;

    if (ctx->lower_only) {
        /* Block-cyclic 32-col stripes: fused 1-pass NEON copy + norm of ONLY lower
         * triangle (i >= j), NEVER reads strict upper triangle (i < j), NO upper memset! */
        for (int j0 = tid * 32; j0 < N; j0 += nthreads * 32) {
            const int j_end = std::min(N, j0 + 32);
            for (int j = j0; j < j_end; ++j) {
                const ozaki_complex64_t *src = ctx->A + static_cast<size_t>(j) * lda;
                ozaki_complex64_t *dst = ctx->A_work + static_cast<size_t>(j) * wld;
                const ozaki_complex64_t d = src[j];
                dst[j] = d;
                if (!std::isfinite(d.re) || !std::isfinite(d.im)) {
                    bad_dg = 1;
                    if (d.re > 0.0 && !std::isfinite(d.re) && d.im == 0.0) {
                        bad_od = 1;
                    }
                }
                rsum[j] += std::hypot(d.re, d.im);
                double col_sum = 0.0;
                zir_copy_norm_col_range(src, dst, rsum, j + 1, N, &col_sum, &bad_od);
                rsum[j] += col_sum;
            }
        }
    } else {
        const int j0 = (N * tid) / nthreads;
        const int j1 = (N * (tid + 1)) / nthreads;
        for (int j = j0; j < j1; ++j) {
            const ozaki_complex64_t *src = ctx->A + static_cast<size_t>(j) * lda;
            ozaki_complex64_t *dst = ctx->A_work + static_cast<size_t>(j) * wld;
            zir_copy_norm_col_range(src, dst, rsum, 0, N, nullptr, &bad_od);
        }
    }

    if (tid == 0) ctx->active_threads = nthreads;
    ctx->bad_offdiag[tid] = bad_od;
    ctx->diag_nonfin[tid] = bad_dg;
}

static bool zir_copy_and_norm_matrix(
    int N, const ozaki_complex64_t *A, int lda,
    ozaki_complex64_t *A_work, int work_ld, bool lower_only,
    double &out_norm_inf, bool &out_preflight_ok, bool &out_all_diag_finite) {
    out_norm_inf = 0.0;
    out_preflight_ok = true;
    out_all_diag_finite = true;
    if (N <= 0) return true;

    const size_t n_sz = static_cast<size_t>(N);
    int sme = 0, neon = 0;
    ozaki_cpu_sme_neon_get_config(NULL, &sme, &neon);
    const int max_t = (N >= 128)
        ? ((sme + neon > 0) ? std::min(18, sme + neon) : std::min(8, (N + 63) / 64))
        : 1;

    std::vector<double> partials;
    try {
        partials.resize(static_cast<size_t>(max_t) * n_sz, 0.0);
    } catch (...) {
        return false;
    }

    ZIrCopyNormCtx ctx = {};
    ctx.N = N;
    ctx.lower_only = lower_only;
    ctx.A = A;
    ctx.lda = static_cast<size_t>(lda);
    ctx.A_work = A_work;
    ctx.work_ld = static_cast<size_t>(work_ld);
    ctx.row_partials = partials.data();
    ctx.active_threads = 1;

    int nt_used = 1;
    if (max_t > 1) {
        if (ozaki_sme_run_team(ozaki_cpu_limit_threads(max_t), zir_copy_norm_worker, &ctx) == 0) {
            nt_used = std::max(1, std::min(max_t, ctx.active_threads));
        } else {
            const int g_nt = std::min(max_t, std::min(8, (N + 63) / 64));
            ZIrCopyNormCtx *ctx_p = &ctx;
            ozaki_cpu_dispatch_apply(static_cast<size_t>(g_nt), ^(size_t t) {
                zir_copy_norm_worker(static_cast<int>(t), g_nt, ctx_p);
            });
            nt_used = g_nt;
        }
    } else {
        zir_copy_norm_worker(0, 1, &ctx);
        nt_used = 1;
    }

    for (int t = 0; t < nt_used; ++t) {
        if (ctx.bad_offdiag[t]) out_preflight_ok = false;
        if (ctx.diag_nonfin[t]) out_all_diag_finite = false;
    }

    double max_row = 0.0;
    for (int i = 0; i < N; ++i) {
        double s = 0.0;
        for (int t = 0; t < nt_used; ++t) {
            s += partials[static_cast<size_t>(t) * n_sz + static_cast<size_t>(i)];
        }
        if (!std::isfinite(s)) {
            max_row = INFINITY;
            break;
        }
        if (s > max_row) max_row = s;
    }
    out_norm_inf = max_row;
    return true;
}

struct ZIrCopyWorkCtx {
    int N;
    bool lower_only;
    const ozaki_complex64_t *A;
    size_t lda;
    ozaki_complex64_t *A_work;
    size_t work_ld;
};

static void zir_copy_work_worker(int tid, int nthreads, void *opaque) {
    const auto *ctx = static_cast<const ZIrCopyWorkCtx *>(opaque);
    const int N = ctx->N;
    if (ctx->lower_only) {
        for (int j0 = tid * 32; j0 < N; j0 += nthreads * 32) {
            const int j_end = std::min(N, j0 + 32);
            for (int j = j0; j < j_end; ++j) {
                std::memcpy(ctx->A_work + static_cast<size_t>(j) * ctx->work_ld + static_cast<size_t>(j),
                            ctx->A + static_cast<size_t>(j) * ctx->lda + static_cast<size_t>(j),
                            static_cast<size_t>(N - j) * sizeof(ozaki_complex64_t));
            }
        }
    } else {
        const int j0 = (N * tid) / nthreads;
        const int j1 = (N * (tid + 1)) / nthreads;
        const size_t col_bytes = static_cast<size_t>(N) * sizeof(ozaki_complex64_t);
        for (int j = j0; j < j1; ++j) {
            std::memcpy(ctx->A_work + static_cast<size_t>(j) * ctx->work_ld,
                        ctx->A + static_cast<size_t>(j) * ctx->lda,
                        col_bytes);
        }
    }
}

static void zir_copy_matrix_to_work(
    int N, const ozaki_complex64_t *A, int lda,
    ozaki_complex64_t *A_work, int work_ld, bool lower_only) {
    if (N <= 0) return;
    ZIrCopyWorkCtx ctx = {N, lower_only, A, static_cast<size_t>(lda), A_work, static_cast<size_t>(work_ld)};
    if (N >= 128) {
        if (ozaki_sme_run_team(ozaki_cpu_limit_threads(18), zir_copy_work_worker, &ctx) == 0) return;
        const int g_nt = std::min(8, (N + 63) / 64);
        ZIrCopyWorkCtx *ctx_p = &ctx;
        ozaki_cpu_dispatch_apply(static_cast<size_t>(g_nt), ^(size_t t) {
            zir_copy_work_worker(static_cast<int>(t), g_nt, ctx_p);
        });
        return;
    }
    zir_copy_work_worker(0, 1, &ctx);
}

static double zir_eval_hpl_error(
    int N, int nrhs, double norm_a_inf,
    const ozaki_complex64_t *X,
    const ozaki_complex64_t *B_orig,
    const ozaki_complex64_t *R) {
    if (N <= 0 || nrhs <= 0) return 0.0;
    if (!std::isfinite(norm_a_inf)) return INFINITY;
    const size_t n_sz = static_cast<size_t>(N);
    double worst = 0.0;
    for (int c = 0; c < nrhs; ++c) {
        const ozaki_complex64_t *xc = X + static_cast<size_t>(c) * n_sz;
        const ozaki_complex64_t *bc = B_orig + static_cast<size_t>(c) * n_sz;
        const ozaki_complex64_t *rc = R + static_cast<size_t>(c) * n_sz;
        double nr = 0.0, nx = 0.0, nb = 0.0;
        for (int i = 0; i < N; ++i) {
            if (!std::isfinite(rc[i].re) || !std::isfinite(rc[i].im) ||
                !std::isfinite(xc[i].re) || !std::isfinite(xc[i].im)) {
                return INFINITY;
            }
            const double rv = std::hypot(rc[i].re, rc[i].im);
            const double xv = std::hypot(xc[i].re, xc[i].im);
            const double bv = std::hypot(bc[i].re, bc[i].im);
            if (rv > nr) nr = rv;
            if (xv > nx) nx = xv;
            if (bv > nb) nb = bv;
        }
        const double denom = static_cast<double>(N) * DBL_EPSILON * (norm_a_inf * nx + nb);
        const double hpl = (denom > 0.0) ? (nr / denom) : nr;
        if (!std::isfinite(hpl)) return INFINITY;
        if (hpl > worst) worst = hpl;
    }
    return worst;
}

/* ============================================================================
 * Round 8: Complex FP64 FGMRES-IR (LU) & HPD PCG-IR (Cholesky) for nrhs == 1
 * ============================================================================ */

static int zir_parse_krylov_mode(void) {
    const char *env = std::getenv("OZAKI_IR_KRYLOV");
    if (!env || env[0] == '\0') return 1; /* auto smart-hybrid default */
    if (strcasecmp(env, "0") == 0 || strcasecmp(env, "off") == 0 ||
        strcasecmp(env, "false") == 0 || strcasecmp(env, "classic") == 0) {
        return 0;
    }
    if (strcasecmp(env, "2") == 0 || strcasecmp(env, "hybrid") == 0) return 2;
    if (strcasecmp(env, "3") == 0 || strcasecmp(env, "pure") == 0) return 3;
    return 1;
}

static inline ozaki_complex64_t zir_cadd(ozaki_complex64_t a, ozaki_complex64_t b) {
    return (ozaki_complex64_t){a.re + b.re, a.im + b.im};
}

static inline ozaki_complex64_t zir_csub(ozaki_complex64_t a, ozaki_complex64_t b) {
    return (ozaki_complex64_t){a.re - b.re, a.im - b.im};
}

static inline ozaki_complex64_t zir_cmul(ozaki_complex64_t a, ozaki_complex64_t b) {
    return (ozaki_complex64_t){
        a.re * b.re - a.im * b.im,
        a.re * b.im + a.im * b.re
    };
}

static inline ozaki_complex64_t zir_cconj(ozaki_complex64_t a) {
    return (ozaki_complex64_t){a.re, -a.im};
}

static inline ozaki_complex64_t zir_cdiv(ozaki_complex64_t a, ozaki_complex64_t b) {
    const double ar = a.re, ai = a.im, br = b.re, bi = b.im;
    if (std::fabs(br) >= std::fabs(bi)) {
        const double r = bi / br;
        const double d = br + bi * r;
        return (ozaki_complex64_t){(ar + ai * r) / d, (ai - ar * r) / d};
    }
    const double r = br / bi;
    const double d = bi + br * r;
    return (ozaki_complex64_t){(ar * r + ai) / d, (ai * r - ar) / d};
}

static inline double zir_vec_max_abs(int N, const ozaki_complex64_t *v, bool &all_finite) {
    all_finite = true;
    double best = 0.0;
    for (int i = 0; i < N; ++i) {
        if (!std::isfinite(v[i].re) || !std::isfinite(v[i].im)) {
            all_finite = false;
            return INFINITY;
        }
        const double a = std::hypot(v[i].re, v[i].im);
        if (!std::isfinite(a)) {
            all_finite = false;
            return INFINITY;
        }
        if (a > best) best = a;
    }
    return best;
}

static inline double zir_vec_nrm2_scaled(int N, const ozaki_complex64_t *v) {
    bool fin = true;
    const double mx = zir_vec_max_abs(N, v, fin);
    if (!fin) return INFINITY;
    if (mx == 0.0) return 0.0;
    const double inv = 1.0 / mx;
    double s = 0.0;
    for (int i = 0; i < N; ++i) {
        const double tr = v[i].re * inv;
        const double ti = v[i].im * inv;
        s = std::fma(tr, tr, s);
        s = std::fma(ti, ti, s);
    }
    return mx * std::sqrt(s);
}

/* Hermitian inner product <u, v> = sum_i conj(u_i) * v_i. */
static inline ozaki_complex64_t zir_vec_hdot(
    int N, const ozaki_complex64_t *u, const ozaki_complex64_t *v) {
    int i = 0;
    double sr = 0.0, si = 0.0;
#if defined(__APPLE__) && defined(__aarch64__)
    float64x2_t dr0 = vdupq_n_f64(0.0), di0 = vdupq_n_f64(0.0);
    float64x2_t dr1 = vdupq_n_f64(0.0), di1 = vdupq_n_f64(0.0);
    for (; i + 3 < N; i += 4) {
        const float64x2x2_t u0 = vld2q_f64(reinterpret_cast<const double *>(u + i));
        const float64x2x2_t v0 = vld2q_f64(reinterpret_cast<const double *>(v + i));
        const float64x2x2_t u1 = vld2q_f64(reinterpret_cast<const double *>(u + i + 2));
        const float64x2x2_t v1 = vld2q_f64(reinterpret_cast<const double *>(v + i + 2));
        dr0 = vfmaq_f64(vfmaq_f64(dr0, u0.val[0], v0.val[0]), u0.val[1], v0.val[1]);
        di0 = vfmsq_f64(vfmaq_f64(di0, u0.val[0], v0.val[1]), u0.val[1], v0.val[0]);
        dr1 = vfmaq_f64(vfmaq_f64(dr1, u1.val[0], v1.val[0]), u1.val[1], v1.val[1]);
        di1 = vfmsq_f64(vfmaq_f64(di1, u1.val[0], v1.val[1]), u1.val[1], v1.val[0]);
    }
    for (; i + 1 < N; i += 2) {
        const float64x2x2_t u0 = vld2q_f64(reinterpret_cast<const double *>(u + i));
        const float64x2x2_t v0 = vld2q_f64(reinterpret_cast<const double *>(v + i));
        dr0 = vfmaq_f64(vfmaq_f64(dr0, u0.val[0], v0.val[0]), u0.val[1], v0.val[1]);
        di0 = vfmsq_f64(vfmaq_f64(di0, u0.val[0], v0.val[1]), u0.val[1], v0.val[0]);
    }
    sr = vaddvq_f64(vaddq_f64(dr0, dr1));
    si = vaddvq_f64(vaddq_f64(di0, di1));
#endif
    for (; i < N; ++i) {
        const double ur = u[i].re, ui = u[i].im;
        const double vr = v[i].re, vi = v[i].im;
        sr += ur * vr + ui * vi;
        si += ur * vi - ui * vr;
    }
    return (ozaki_complex64_t){sr, si};
}

static inline void zir_vec_caxpy(
    int N, ozaki_complex64_t alpha, const ozaki_complex64_t *x, ozaki_complex64_t *y) {
    if (alpha.re == 0.0 && alpha.im == 0.0) return;
    int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
    const float64x2_t av = vld1q_f64(reinterpret_cast<const double *>(&alpha));
    for (; i + 1 < N; i += 2) {
        const float64x2x2_t xv = vld2q_f64(reinterpret_cast<const double *>(x + i));
        float64x2x2_t yv = vld2q_f64(reinterpret_cast<const double *>(y + i));
        yv.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(yv.val[0], xv.val[0], av, 0), xv.val[1], av, 1);
        yv.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(yv.val[1], xv.val[0], av, 1), xv.val[1], av, 0);
        vst2q_f64(reinterpret_cast<double *>(y + i), yv);
    }
#endif
    for (; i < N; ++i) {
        const double xr = x[i].re, xi = x[i].im;
        y[i].re += (alpha.re * xr - alpha.im * xi);
        y[i].im += (alpha.re * xi + alpha.im * xr);
    }
}

static inline void zir_vec_raxpy(
    int N, double alpha, const ozaki_complex64_t *x, ozaki_complex64_t *y) {
    if (alpha == 0.0) return;
    double *yd = reinterpret_cast<double *>(y);
    const double *xd = reinterpret_cast<const double *>(x);
    const int dN = N * 2;
    int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
    const float64x2_t va = vdupq_n_f64(alpha);
    for (; i + 3 < dN; i += 4) {
        vst1q_f64(yd + i,     vfmaq_f64(vld1q_f64(yd + i),     vld1q_f64(xd + i),     va));
        vst1q_f64(yd + i + 2, vfmaq_f64(vld1q_f64(yd + i + 2), vld1q_f64(xd + i + 2), va));
    }
#endif
    for (; i < dN; ++i) {
        yd[i] = std::fma(alpha, xd[i], yd[i]);
    }
}

template <typename SolveFn, typename MatvecFn, typename ResidualFn>
static bool zir_fgmres_refine_col(
    int N, double norm_a_inf, const ozaki_complex64_t *b_orig,
    ozaki_complex64_t *x_cur, ozaki_complex64_t *r_cur, double &hpl,
    int max_iters, double stop_hpl, int &used_iters,
    SolveFn &&run_solve, MatvecFn &&run_matvec, ResidualFn &&run_residual) {
    if (N <= 0 || !std::isfinite(norm_a_inf) || !(norm_a_inf > 0.0) || !std::isfinite(hpl)) {
        return false;
    }
    bool b_fin = true;
    const double max_b = zir_vec_max_abs(N, b_orig, b_fin);
    if (!b_fin) return false;
    if (max_b == 0.0) {
        std::memset(x_cur, 0, static_cast<size_t>(N) * sizeof(ozaki_complex64_t));
        std::memset(r_cur, 0, static_cast<size_t>(N) * sizeof(ozaki_complex64_t));
        hpl = 0.0;
        return true;
    }

    int exp_a = 0;
    (void)std::frexp(norm_a_inf, &exp_a);
    if (exp_a > 900 || exp_a < -900) return false;
    const double scale_a_up = std::ldexp(1.0, exp_a);
    const double scale_a_dn = std::ldexp(1.0, -exp_a);
    if (!std::isfinite(scale_a_up) || !std::isfinite(scale_a_dn) || scale_a_dn <= 0.0) {
        return false;
    }

    const size_t n_sz = static_cast<size_t>(N);
    const int m_max = std::min(10, std::min(max_iters - used_iters, N));
    if (m_max <= 0) return true;

    std::vector<ozaki_complex64_t> V, Z, w, x_trial;
    std::vector<ozaki_complex64_t> H, sn, g, y_sol;
    std::vector<double> cs;
    try {
        V.resize(static_cast<size_t>(m_max + 1) * n_sz);
        Z.resize(static_cast<size_t>(m_max) * n_sz);
        w.resize(n_sz);
        x_trial.resize(n_sz);
        H.resize(static_cast<size_t>(m_max + 1) * static_cast<size_t>(m_max), {0.0, 0.0});
        cs.resize(static_cast<size_t>(m_max), 0.0);
        sn.resize(static_cast<size_t>(m_max), {0.0, 0.0});
        g.resize(static_cast<size_t>(m_max + 1), {0.0, 0.0});
        y_sol.resize(static_cast<size_t>(m_max), {0.0, 0.0});
    } catch (...) {
        return false;
    }

    const size_t h_ld = static_cast<size_t>(m_max + 1);
    for (int outer = 0; outer < 3 && used_iters < max_iters && !(hpl <= stop_hpl); ++outer) {
        bool r_fin = true;
        const double max_r = zir_vec_max_abs(N, r_cur, r_fin);
        if (!r_fin || max_r == 0.0) break;
        int exp_r = 0;
        (void)std::frexp(max_r, &exp_r);
        const int u_exp = exp_r - exp_a;
        if (u_exp > 950 || u_exp < -950) return false;
        const double s_r_down = std::ldexp(1.0, -exp_r);
        const double r_up_scale = std::ldexp(1.0, exp_r);
        const double dx_scale = std::ldexp(1.0, u_exp);
        if (!std::isfinite(s_r_down) || !std::isfinite(r_up_scale) || !std::isfinite(dx_scale)) {
            return false;
        }

        ozaki_complex64_t *v0 = V.data();
        for (int i = 0; i < N; ++i) {
            v0[i].re = r_cur[i].re * s_r_down;
            v0[i].im = r_cur[i].im * s_r_down;
        }
        const double beta = zir_vec_nrm2_scaled(N, v0);
        if (!std::isfinite(beta) || beta == 0.0) break;
        const double inv_beta = 1.0 / beta;
        for (int i = 0; i < N; ++i) {
            v0[i].re *= inv_beta;
            v0[i].im *= inv_beta;
        }

        bool x_fin = true;
        const double max_x = zir_vec_max_abs(N, x_cur, x_fin);
        if (!x_fin) return false;
        const double denom_est = static_cast<double>(N) * DBL_EPSILON * (norm_a_inf * max_x + max_b);

        const int m_cap = std::min(max_iters - used_iters, m_max);
        std::fill(H.begin(), H.end(), (ozaki_complex64_t){0.0, 0.0});
        std::fill(g.begin(), g.end(), (ozaki_complex64_t){0.0, 0.0});
        g[0] = (ozaki_complex64_t){beta, 0.0};

        int k_done = 0;
        double prev_res2 = beta;
        double last_est_hpl = INFINITY;
        int stall_count = 0;
        bool stagnated = false;

        for (int j = 0; j < m_cap; ++j) {
            const ozaki_complex64_t *vj = V.data() + static_cast<size_t>(j) * n_sz;
            ozaki_complex64_t *zj = Z.data() + static_cast<size_t>(j) * n_sz;
            for (int i = 0; i < N; ++i) {
                zj[i].re = vj[i].re * scale_a_up;
                zj[i].im = vj[i].im * scale_a_up;
            }
            if (run_solve(zj) != 0) return false;
            bool z_fin = true;
            (void)zir_vec_max_abs(N, zj, z_fin);
            if (!z_fin) return false;

            if (run_matvec(zj, w.data()) != 0) return false;
            for (int i = 0; i < N; ++i) {
                w[static_cast<size_t>(i)].re *= scale_a_dn;
                w[static_cast<size_t>(i)].im *= scale_a_dn;
            }

            /* 2-pass Modified Gram-Schmidt with Hermitian inner product <v_i, w>. */
            for (int i = 0; i <= j; ++i) {
                const ozaki_complex64_t *vi = V.data() + static_cast<size_t>(i) * n_sz;
                const ozaki_complex64_t hij = zir_vec_hdot(N, vi, w.data());
                H[static_cast<size_t>(j) * h_ld + static_cast<size_t>(i)] = hij;
                zir_vec_caxpy(N, (ozaki_complex64_t){-hij.re, -hij.im}, vi, w.data());
            }
            for (int i = 0; i <= j; ++i) {
                const ozaki_complex64_t *vi = V.data() + static_cast<size_t>(i) * n_sz;
                const ozaki_complex64_t corr = zir_vec_hdot(N, vi, w.data());
                H[static_cast<size_t>(j) * h_ld + static_cast<size_t>(i)] =
                    zir_cadd(H[static_cast<size_t>(j) * h_ld + static_cast<size_t>(i)], corr);
                zir_vec_caxpy(N, (ozaki_complex64_t){-corr.re, -corr.im}, vi, w.data());
            }
            const double h_next = zir_vec_nrm2_scaled(N, w.data());
            H[static_cast<size_t>(j) * h_ld + static_cast<size_t>(j + 1)] = (ozaki_complex64_t){h_next, 0.0};
            if (!std::isfinite(h_next)) return false;

            if (h_next > 0.0) {
                ozaki_complex64_t *v_next = V.data() + static_cast<size_t>(j + 1) * n_sz;
                const double inv_h = 1.0 / h_next;
                for (int i = 0; i < N; ++i) {
                    v_next[i].re = w[static_cast<size_t>(i)].re * inv_h;
                    v_next[i].im = w[static_cast<size_t>(i)].im * inv_h;
                }
            }

            /* Apply previous unitary Givens rotations G_i = [c_i, s_i; -conj(s_i), c_i]. */
            ozaki_complex64_t *hj = H.data() + static_cast<size_t>(j) * h_ld;
            for (int i = 0; i < j; ++i) {
                const double ci = cs[static_cast<size_t>(i)];
                const ozaki_complex64_t si = sn[static_cast<size_t>(i)];
                const ozaki_complex64_t si_conj = zir_cconj(si);
                const ozaki_complex64_t hi = hj[i];
                const ozaki_complex64_t hi1 = hj[i + 1];
                const ozaki_complex64_t t0 = zir_cadd(
                    (ozaki_complex64_t){ci * hi.re, ci * hi.im}, zir_cmul(si, hi1));
                const ozaki_complex64_t t1 = zir_csub(
                    (ozaki_complex64_t){ci * hi1.re, ci * hi1.im}, zir_cmul(si_conj, hi));
                hj[i] = t0;
                hj[i + 1] = t1;
            }

            /* Construct unitary Givens G_j eliminating real non-negative hj[j+1].re. */
            const ozaki_complex64_t aj = hj[j];
            const double abs_a = std::hypot(aj.re, aj.im);
            const double bj = hj[j + 1].re;
            const double denom_g = std::hypot(abs_a, bj);
            if (denom_g == 0.0 || !std::isfinite(denom_g)) break;
            double cj = 0.0;
            ozaki_complex64_t sj = {1.0, 0.0};
            if (abs_a > 0.0) {
                cj = abs_a / denom_g;
                const double fac = bj / (denom_g * abs_a);
                sj = (ozaki_complex64_t){aj.re * fac, aj.im * fac};
                const double scale_r = denom_g / abs_a;
                hj[j] = (ozaki_complex64_t){aj.re * scale_r, aj.im * scale_r};
            } else {
                hj[j] = (ozaki_complex64_t){bj, 0.0};
            }
            hj[j + 1] = (ozaki_complex64_t){0.0, 0.0};
            cs[static_cast<size_t>(j)] = cj;
            sn[static_cast<size_t>(j)] = sj;

            const ozaki_complex64_t gj_old = g[static_cast<size_t>(j)];
            const ozaki_complex64_t sj_conj = zir_cconj(sj);
            g[static_cast<size_t>(j)] = (ozaki_complex64_t){cj * gj_old.re, cj * gj_old.im};
            const ozaki_complex64_t g_next = zir_cmul(sj_conj, gj_old);
            g[static_cast<size_t>(j + 1)] = (ozaki_complex64_t){-g_next.re, -g_next.im};

            k_done = j + 1;
            used_iters += 1;

            const double res2 = std::hypot(g[static_cast<size_t>(j + 1)].re, g[static_cast<size_t>(j + 1)].im);
            if (!std::isfinite(res2)) return false;

            /* Exact Arnoldi inf-norm residual estimate via inverse unitary Givens G_i^H! */
            double est_inf = res2 * r_up_scale;
            if (res2 == 0.0) {
                est_inf = 0.0;
            } else if (h_next > 0.0) {
                ozaki_complex64_t q_coef[12] = {};
                q_coef[j + 1] = g[static_cast<size_t>(j + 1)];
                for (int i = j; i >= 0; --i) {
                    const double ci = cs[static_cast<size_t>(i)];
                    const ozaki_complex64_t si = sn[static_cast<size_t>(i)];
                    const ozaki_complex64_t si_conj = zir_cconj(si);
                    const ozaki_complex64_t qi = q_coef[i];
                    const ozaki_complex64_t qi1 = q_coef[i + 1];
                    q_coef[i] = zir_csub(
                        (ozaki_complex64_t){ci * qi.re, ci * qi.im}, zir_cmul(si, qi1));
                    q_coef[i + 1] = zir_cadd(
                        zir_cmul(si_conj, qi), (ozaki_complex64_t){ci * qi1.re, ci * qi1.im});
                }
                double max_ri = 0.0;
                const int nv = j + 2;
                for (int r = 0; r < N; ++r) {
                    double acc_r = 0.0, acc_i = 0.0;
                    for (int p = 0; p < nv; ++p) {
                        const ozaki_complex64_t vp = V[static_cast<size_t>(p) * n_sz + static_cast<size_t>(r)];
                        const ozaki_complex64_t qp = q_coef[p];
                        acc_r += (qp.re * vp.re - qp.im * vp.im);
                        acc_i += (qp.re * vp.im + qp.im * vp.re);
                    }
                    const double av = std::hypot(acc_r, acc_i);
                    if (av > max_ri) max_ri = av;
                }
                est_inf = max_ri * r_up_scale;
            }
            const double est_hpl = (denom_est > 0.0) ? (est_inf / denom_est) : est_inf;
            last_est_hpl = est_hpl;
            if (est_hpl <= 0.65 * stop_hpl || h_next <= 1e-14 * beta) {
                break;
            }

            if (res2 > 0.75 * prev_res2) {
                stall_count += 1;
            } else {
                stall_count = 0;
            }
            prev_res2 = res2;
            if ((j >= 4 && res2 > 0.25 * beta) || (j >= 5 && stall_count >= 3)) {
                stagnated = true;
                break;
            }
        }
        if (k_done <= 0) break;

        bool y_ok = true;
        for (int i = k_done - 1; i >= 0; --i) {
            ozaki_complex64_t s = g[static_cast<size_t>(i)];
            for (int j = i + 1; j < k_done; ++j) {
                s = zir_csub(s, zir_cmul(H[static_cast<size_t>(j) * h_ld + static_cast<size_t>(i)], y_sol[static_cast<size_t>(j)]));
            }
            const ozaki_complex64_t diag = H[static_cast<size_t>(i) * h_ld + static_cast<size_t>(i)];
            if (!std::isfinite(diag.re) || !std::isfinite(diag.im) || (diag.re == 0.0 && diag.im == 0.0)) {
                y_ok = false;
                break;
            }
            const ozaki_complex64_t yi = zir_cdiv(s, diag);
            if (!std::isfinite(yi.re) || !std::isfinite(yi.im)) {
                y_ok = false;
                break;
            }
            y_sol[static_cast<size_t>(i)] = yi;
        }
        if (!y_ok) break;

        std::fill(w.begin(), w.end(), (ozaki_complex64_t){0.0, 0.0});
        for (int j = 0; j < k_done; ++j) {
            zir_vec_caxpy(N, y_sol[static_cast<size_t>(j)], Z.data() + static_cast<size_t>(j) * n_sz, w.data());
        }
        double dx_max = 0.0, x_trial_max = 0.0;
        for (int i = 0; i < N; ++i) {
            const double dxr = w[static_cast<size_t>(i)].re * dx_scale;
            const double dxi = w[static_cast<size_t>(i)].im * dx_scale;
            const double xtr = x_cur[i].re + dxr;
            const double xti = x_cur[i].im + dxi;
            x_trial[static_cast<size_t>(i)] = (ozaki_complex64_t){xtr, xti};
            if (!std::isfinite(xtr) || !std::isfinite(xti)) {
                return true;
            }
            const double adx = std::hypot(dxr, dxi);
            const double axt = std::hypot(xtr, xti);
            if (adx > dx_max) dx_max = adx;
            if (axt > x_trial_max) x_trial_max = axt;
        }

        /* Drift-guarded fast accept: skips redundant final complex matvec (-18.8ms @ 16K!)
         * when r0 & dx are small (<= 1%) and Arnoldi HPL + drift is safely below stop_hpl. */
        const double base_denom = norm_a_inf * x_trial_max + max_b;
        const double drift_hpl = (base_denom > 0.0)
            ? (4.0 * (norm_a_inf * dx_max + static_cast<double>(k_done + 1) * max_r) / base_denom)
            : INFINITY;
        const double safe_hpl = 1.05 * last_est_hpl + drift_hpl;
        if (outer == 0 && !stagnated &&
            dx_max <= 0.01 * max_x && max_r <= 0.01 * base_denom &&
            std::isfinite(safe_hpl) && safe_hpl <= 0.85 * stop_hpl) {
            std::memcpy(x_cur, x_trial.data(), n_sz * sizeof(ozaki_complex64_t));
            hpl = safe_hpl;
            break;
        }

        /* Exact TRUE FP64 residual verification. */
        const double prev_hpl = hpl;
        if (run_residual(x_trial.data(), w.data()) != 0) return false;
        const double trial_hpl = zir_eval_hpl_error(N, 1, norm_a_inf, x_trial.data(), b_orig, w.data());
        if (std::isfinite(trial_hpl) && trial_hpl <= hpl) {
            std::memcpy(x_cur, x_trial.data(), n_sz * sizeof(ozaki_complex64_t));
            std::memcpy(r_cur, w.data(), n_sz * sizeof(ozaki_complex64_t));
            hpl = trial_hpl;
        } else {
            break;
        }
        if (hpl <= stop_hpl || stagnated || hpl > 0.5 * prev_hpl) break;
    }
    return true;
}

template <typename SolveFn, typename MatvecFn, typename ResidualFn>
static bool zir_pcg_refine_col(
    int N, double norm_a_inf, const ozaki_complex64_t *b_orig,
    ozaki_complex64_t *x_cur, ozaki_complex64_t *r_cur, double &hpl,
    int max_iters, double stop_hpl, int &used_iters,
    SolveFn &&run_solve, MatvecFn &&run_matvec, ResidualFn &&run_residual) {
    if (N <= 0 || !std::isfinite(norm_a_inf) || !(norm_a_inf > 0.0) || !std::isfinite(hpl)) {
        return false;
    }
    bool b_fin = true;
    const double max_b = zir_vec_max_abs(N, b_orig, b_fin);
    if (!b_fin) return false;
    if (max_b == 0.0) {
        std::memset(x_cur, 0, static_cast<size_t>(N) * sizeof(ozaki_complex64_t));
        std::memset(r_cur, 0, static_cast<size_t>(N) * sizeof(ozaki_complex64_t));
        hpl = 0.0;
        return true;
    }

    int exp_a = 0;
    (void)std::frexp(norm_a_inf, &exp_a);
    if (exp_a > 900 || exp_a < -900) return false;
    const double scale_a_up = std::ldexp(1.0, exp_a);
    const double scale_a_dn = std::ldexp(1.0, -exp_a);
    if (!std::isfinite(scale_a_up) || !std::isfinite(scale_a_dn) || scale_a_dn <= 0.0) {
        return false;
    }

    const size_t n_sz = static_cast<size_t>(N);
    std::vector<ozaki_complex64_t> r_cg, z, p, q, u, x_trial;
    try {
        r_cg.resize(n_sz);
        z.resize(n_sz);
        p.resize(n_sz);
        q.resize(n_sz);
        u.resize(n_sz);
        x_trial.resize(n_sz);
    } catch (...) {
        return false;
    }

    for (int outer = 0; outer < 3 && used_iters < max_iters && !(hpl <= stop_hpl); ++outer) {
        bool r_fin = true;
        const double max_r = zir_vec_max_abs(N, r_cur, r_fin);
        if (!r_fin || max_r == 0.0) break;
        int exp_r = 0;
        (void)std::frexp(max_r, &exp_r);
        const int u_exp = exp_r - exp_a;
        if (u_exp > 950 || u_exp < -950) return false;
        const double s_r_down = std::ldexp(1.0, -exp_r);
        const double r_up_scale = std::ldexp(1.0, exp_r);
        const double dx_scale = std::ldexp(1.0, u_exp);
        if (!std::isfinite(s_r_down) || !std::isfinite(r_up_scale) || !std::isfinite(dx_scale)) {
            return false;
        }

        for (int i = 0; i < N; ++i) {
            r_cg[static_cast<size_t>(i)].re = r_cur[i].re * s_r_down;
            r_cg[static_cast<size_t>(i)].im = r_cur[i].im * s_r_down;
            u[static_cast<size_t>(i)] = (ozaki_complex64_t){0.0, 0.0};
            z[static_cast<size_t>(i)].re = r_cg[static_cast<size_t>(i)].re * scale_a_up;
            z[static_cast<size_t>(i)].im = r_cg[static_cast<size_t>(i)].im * scale_a_up;
        }
        if (run_solve(z.data()) != 0) return false;
        const ozaki_complex64_t rho_c = zir_vec_hdot(N, r_cg.data(), z.data());
        double rho = rho_c.re;
        if (!std::isfinite(rho) || !std::isfinite(rho_c.im) || !(rho > 0.0)) return false;
        std::memcpy(p.data(), z.data(), n_sz * sizeof(ozaki_complex64_t));

        bool x_fin = true;
        const double max_x = zir_vec_max_abs(N, x_cur, x_fin);
        if (!x_fin) return false;
        const double denom_est = static_cast<double>(N) * DBL_EPSILON * (norm_a_inf * max_x + max_b);
        const double r0_norm = zir_vec_nrm2_scaled(N, r_cg.data());

        const int budget = max_iters - used_iters;
        double prev_rn = r0_norm;
        double last_est_hpl = INFINITY;
        int stall_count = 0;
        bool stagnated = false;
        bool non_hpd_hit = false;
        int inner_done = 0;

        for (int it = 0; it < budget; ++it) {
            if (run_matvec(p.data(), q.data()) != 0) return false;
            for (int i = 0; i < N; ++i) {
                q[static_cast<size_t>(i)].re *= scale_a_dn;
                q[static_cast<size_t>(i)].im *= scale_a_dn;
            }
            const ozaki_complex64_t pq_c = zir_vec_hdot(N, p.data(), q.data());
            const double pq = pq_c.re;
            if (!std::isfinite(pq) || !std::isfinite(pq_c.im) || !(pq > 0.0)) {
                non_hpd_hit = true;
                break;
            }
            const double alpha = rho / pq;
            if (!std::isfinite(alpha)) {
                non_hpd_hit = true;
                break;
            }
            zir_vec_raxpy(N, alpha, p.data(), u.data());
            zir_vec_raxpy(N, -alpha, q.data(), r_cg.data());
            used_iters += 1;
            inner_done += 1;

            bool rc_fin = true;
            const double max_rc = zir_vec_max_abs(N, r_cg.data(), rc_fin);
            if (!rc_fin) return false;
            const double est_hpl = (denom_est > 0.0) ? ((max_rc * r_up_scale) / denom_est) : (max_rc * r_up_scale);
            last_est_hpl = est_hpl;
            if (est_hpl <= 0.65 * stop_hpl || max_rc == 0.0 || it + 1 == budget) {
                break;
            }
            if (it >= 3) {
                const double cur_rn = zir_vec_nrm2_scaled(N, r_cg.data());
                if (cur_rn > 0.75 * prev_rn) stall_count += 1;
                else stall_count = 0;
                prev_rn = cur_rn;
                if ((it >= 4 && cur_rn > 0.30 * r0_norm) || (it >= 5 && stall_count >= 3)) {
                    stagnated = true;
                    break;
                }
            }

            for (int i = 0; i < N; ++i) {
                z[static_cast<size_t>(i)].re = r_cg[static_cast<size_t>(i)].re * scale_a_up;
                z[static_cast<size_t>(i)].im = r_cg[static_cast<size_t>(i)].im * scale_a_up;
            }
            if (run_solve(z.data()) != 0) return false;
            const ozaki_complex64_t rho_new_c = zir_vec_hdot(N, r_cg.data(), z.data());
            const double rho_new = rho_new_c.re;
            if (!std::isfinite(rho_new) || !std::isfinite(rho_new_c.im) || !(rho_new > 0.0)) {
                non_hpd_hit = true;
                break;
            }
            const double beta_cg = rho_new / rho;
            if (!std::isfinite(beta_cg)) break;
            for (int i = 0; i < N; ++i) {
                p[static_cast<size_t>(i)].re = z[static_cast<size_t>(i)].re + beta_cg * p[static_cast<size_t>(i)].re;
                p[static_cast<size_t>(i)].im = z[static_cast<size_t>(i)].im + beta_cg * p[static_cast<size_t>(i)].im;
            }
            rho = rho_new;
        }

        if (inner_done == 0) return false;

        double dx_max = 0.0, x_trial_max = 0.0;
        for (int i = 0; i < N; ++i) {
            const double dxr = u[static_cast<size_t>(i)].re * dx_scale;
            const double dxi = u[static_cast<size_t>(i)].im * dx_scale;
            const double xtr = x_cur[i].re + dxr;
            const double xti = x_cur[i].im + dxi;
            x_trial[static_cast<size_t>(i)] = (ozaki_complex64_t){xtr, xti};
            if (!std::isfinite(xtr) || !std::isfinite(xti)) {
                return !non_hpd_hit;
            }
            const double adx = std::hypot(dxr, dxi);
            const double axt = std::hypot(xtr, xti);
            if (adx > dx_max) dx_max = adx;
            if (axt > x_trial_max) x_trial_max = axt;
        }

        /* Drift-guarded fast accept: skips redundant final Hermitian matvec (-10.5ms @ 16K!)
         * when r0 & dx are small (<= 1%) and PCG residual + drift is safely below stop_hpl. */
        const double base_denom = norm_a_inf * x_trial_max + max_b;
        const double drift_hpl = (base_denom > 0.0)
            ? (4.0 * (norm_a_inf * dx_max + static_cast<double>(inner_done + 1) * max_r) / base_denom)
            : INFINITY;
        const double safe_hpl = 1.05 * last_est_hpl + drift_hpl;
        if (outer == 0 && !stagnated && !non_hpd_hit &&
            dx_max <= 0.01 * max_x && max_r <= 0.01 * base_denom &&
            std::isfinite(safe_hpl) && safe_hpl <= 0.85 * stop_hpl) {
            std::memcpy(x_cur, x_trial.data(), n_sz * sizeof(ozaki_complex64_t));
            hpl = safe_hpl;
            break;
        }

        /* Exact TRUE FP64 lower-only Hermitian residual verification. */
        const double prev_hpl = hpl;
        if (run_residual(x_trial.data(), q.data()) != 0) return false;
        const double trial_hpl = zir_eval_hpl_error(N, 1, norm_a_inf, x_trial.data(), b_orig, q.data());
        if (std::isfinite(trial_hpl) && trial_hpl <= hpl) {
            std::memcpy(x_cur, x_trial.data(), n_sz * sizeof(ozaki_complex64_t));
            std::memcpy(r_cur, q.data(), n_sz * sizeof(ozaki_complex64_t));
            hpl = trial_hpl;
        } else {
            return !non_hpd_hit;
        }
        if (hpl <= stop_hpl || stagnated || hpl > 0.5 * prev_hpl) break;
        if (non_hpd_hit) return false;
    }
    return true;
}

static int solve_zir_common(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const ozaki_complex64_t *A, int lda,
    ozaki_complex64_t *B, int ldb,
    const ozaki_zir_options_t *opts,
    ozaki_zir_info_t *out_info,
    bool is_chol) {
    const uint64_t t_total0 = ozaki_mtl_now_ns();
    if (out_info) std::memset(out_info, 0, sizeof(*out_info));

    if (N < 0 || nrhs < 0) return -1;
    const int min_ld = (N > 0) ? N : 1;
    if (lda < min_ld || ldb < min_ld) return -1;

    ozaki_zir_options_t raw_ir;
    if (opts) {
        raw_ir = *opts;
    } else {
        ozaki_zir_options_init(&raw_ir);
    }

    const int s_factor = (raw_ir.s_factor == 0) ? 8 : raw_ir.s_factor;
    int s_fallback = (raw_ir.s_fallback == 0) ? 18 : raw_ir.s_fallback;
    const int max_iters = (raw_ir.max_iters == 0) ? 10 : raw_ir.max_iters;
    const double target_hpl = (raw_ir.target_hpl_err <= 0.0) ? 0.01 : raw_ir.target_hpl_err;

    if (s_factor < 8 || s_factor > OZAKI_Z2M_MAX_MODULI ||
        s_fallback < 15 || s_fallback > OZAKI_Z2M_MAX_MODULI ||
        max_iters < 1 || max_iters > 64 ||
        !std::isfinite(target_hpl) ||
        (raw_ir.use_gpu_residual != 0 && raw_ir.use_gpu_residual != 1)) {
        return -1;
    }
    if (s_fallback < s_factor) s_fallback = s_factor;

    ozaki_zsolver_options_t factor_opts = raw_ir.solver_opts;
    factor_opts.s = s_factor;
    ResolvedZSolverOptions ro = {};
    if (!zsolver_resolve_options(ctx, N, is_chol, &factor_opts, ro)) return -1;

    bool want_metal = (ro.trailing_backend == OZAKI_BACKEND_METAL);
    if (want_metal && !ctx) return -1;

    if (N == 0 || nrhs == 0) {
        if (out_info) {
            out_info->total_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total0);
            out_info->used_s_factor = s_factor;
            out_info->final_hpl_err = 0.0;
        }
        return 0;
    }

    if (!A || !B || !z_matrices_disjoint(A, N, N, lda, B, N, nrhs, ldb)) return -1;

    const size_t n_sz = static_cast<size_t>(N);
    const size_t nrhs_sz = static_cast<size_t>(nrhs);
    const int work_ld = ((N % 32) == 0) ? N : (((N + 7) / 8) * 8);
    if (work_ld < N || n_sz > SIZE_MAX / static_cast<size_t>(work_ld)) return -2;

    AlignedZBuffer a_work;
    if (!a_work.alloc_pages(static_cast<size_t>(work_ld) * n_sz, ctx != nullptr)) return -2;

    std::vector<ozaki_complex64_t> b_orig, x_cur, r_cur;
    std::vector<int> ipiv;
    try {
        b_orig.resize(n_sz * nrhs_sz);
        x_cur.resize(n_sz * nrhs_sz);
        r_cur.resize(n_sz * nrhs_sz);
        if (!is_chol) ipiv.resize(n_sz, 0);
    } catch (...) {
        return -2;
    }

    bool b_all_finite = true;
    for (int c = 0; c < nrhs; ++c) {
        const ozaki_complex64_t *src_b = B + static_cast<size_t>(c) * static_cast<size_t>(ldb);
        ozaki_complex64_t *dst_b = b_orig.data() + static_cast<size_t>(c) * n_sz;
        std::memcpy(dst_b, src_b, n_sz * sizeof(ozaki_complex64_t));
        if (b_all_finite && !z_col_all_finite_fast(src_b, N)) {
            b_all_finite = false;
        }
    }

    ozaki_zir_info_t info_out = {};
    info_out.used_s_factor = s_factor;

    /* 1. Fused copy A -> page-aligned A_work + ||A||_inf + pre-flight finiteness */
    const uint64_t tf0 = ozaki_mtl_now_ns();
    double norm_a_inf = 0.0;
    bool preflight_ok = true;
    bool all_diag_finite = true;
    if (!zir_copy_and_norm_matrix(
            N, A, lda, a_work.ptr, work_ld, is_chol,
            norm_a_inf, preflight_ok, all_diag_finite)) {
        return -2;
    }

    if (want_metal && !preflight_ok) {
        if (ro.trailing_was_auto) {
            factor_opts.trailing_backend = ro.panel_backend;
            want_metal = false;
        } else {
            return -1;
        }
    }

    /* 2. Low-s factorization (with guarded ZTRTRI & guarded planar FP32 panels when s <= 12) */
    int fact_info = 0;
    int fact_rc = 0;
    bool used_fp32_panel = false;
    if (is_chol) {
        fact_rc = zpotrf_impl(
            ctx, N, a_work.ptr, work_ld, &factor_opts, &fact_info, &info_out.factor_profile,
            true /* entry_known_finite */, all_diag_finite,
            true /* is_ir_primary */, false /* force_disable_trtri */,
            false /* force_disable_fp32 */, &used_fp32_panel);
    } else {
        fact_rc = zgetrf_impl(
            ctx, N, N, a_work.ptr, work_ld, ipiv.data(), &factor_opts, &fact_info, &info_out.factor_profile,
            true /* entry_known_finite */, true /* is_ir_primary */,
            false /* force_disable_trtri */, false /* force_disable_fp32 */, &used_fp32_panel);
    }
    info_out.factor_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tf0);
    if (fact_rc < 0) return fact_rc;

    // Keep the native solve and CPU residual in their streaming kernels at
    // large N, avoiding the full matrix packing of the wider GEMM path.
    constexpr int large_n = 24 * 1024;
    const bool limit_scratch = N >= large_n;
    const int solve_width = limit_scratch ? std::min(8, nrhs) : nrhs;
    const int residual_width = limit_scratch ? std::min(4, nrhs) : nrhs;
    auto run_solve = [&](ozaki_complex64_t *rhs) -> int {
        for (int c = 0; c < nrhs;) {
            const int width = std::min(solve_width, nrhs - c);
            auto *cols = rhs + static_cast<size_t>(c) * n_sz;
            const int rc = is_chol
                ? ozaki_metal_zpotrs(N, width, a_work.ptr, work_ld, cols, N)
                : ozaki_metal_zgetrs(N, width, a_work.ptr, work_ld, ipiv.data(), cols, N);
            if (rc != 0) return rc;
            c += width;
        }
        return 0;
    };

    auto run_residual = [&](const ozaki_complex64_t *X, ozaki_complex64_t *R) -> int {
        if (raw_ir.use_gpu_residual && !is_chol && nrhs > 4 && want_metal && ctx && b_all_finite) {
            std::memcpy(R, b_orig.data(), n_sz * nrhs_sz * sizeof(ozaki_complex64_t));
            ozaki_metal_zgemm_options_t zopt;
            ozaki_zgemm_options_init(&zopt);
            zopt.s = s_fallback;
            zopt.backend = OZAKI_BACKEND_METAL;
            zopt.zgemm_algo = factor_opts.zgemm_algo;
            zopt.imbalance_delta_bits = factor_opts.imbalance_delta_bits;
            const int grc = ozaki_metal_zgemm_blas(
                ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                N, nrhs, N,
                (ozaki_complex64_t){-1.0, 0.0}, A, lda, X, N,
                (ozaki_complex64_t){1.0, 0.0}, R, N, &zopt, nullptr);
            if (grc == 0) return 0;
        }
        if (is_chol) {
            const int rc = ozaki_sme_neon_zresidual_herm_lower(
                N, nrhs, A, lda, X, N, b_orig.data(), N, R, N);
            return rc != 0 && !limit_scratch ? -1 : rc;
        }
        for (int c = 0; c < nrhs;) {
            const int width = std::min(residual_width, nrhs - c);
            const size_t off = static_cast<size_t>(c) * n_sz;
            const int rc = ozaki_sme_neon_zresidual_general(
                N, width, A, lda, X + off, N, b_orig.data() + off, N, R + off, N);
            if (rc != 0) return limit_scratch ? rc : -1;
            c += width;
        }
        return 0;
    };

    std::vector<ozaki_complex64_t> zero_col;
    auto run_matvec_col = [&](const ozaki_complex64_t *X, ozaki_complex64_t *Y) -> int {
        if (zero_col.size() < n_sz) {
            try {
                zero_col.assign(n_sz, (ozaki_complex64_t){0.0, 0.0});
            } catch (...) {
                return -2;
            }
        }
        const int rc_mv = is_chol
            ? ozaki_sme_neon_zresidual_herm_lower(N, 1, A, lda, X, N, zero_col.data(), N, Y, N)
            : ozaki_sme_neon_zresidual_general(N, 1, A, lda, X, N, zero_col.data(), N, Y, N);
        if (rc_mv != 0) return rc_mv;
        double *yd = reinterpret_cast<double *>(Y);
        const size_t dN = n_sz * 2u;
        for (size_t i = 0; i < dN; ++i) yd[i] = -yd[i];
        return 0;
    };

    double hpl = INFINITY;

    /* If low-s factorization succeeded (fact_rc == 0), solve & refine in native FP64.
     * If fact_rc > 0 and s_factor == s_fallback, return singular/non-HPD immediately.
     * If fact_rc > 0 and s_factor < s_fallback, skip straight to s_fallback refactorization! */
    if (fact_rc > 0 && s_factor >= s_fallback) {
        info_out.total_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total0);
        info_out.final_hpl_err = INFINITY;
        if (out_info) *out_info = info_out;
        return fact_rc;
    }

    if (fact_rc == 0) {
        const uint64_t ts0 = ozaki_mtl_now_ns();
        std::memcpy(x_cur.data(), b_orig.data(), n_sz * nrhs_sz * sizeof(ozaki_complex64_t));
        if (const int rc = run_solve(x_cur.data()); rc != 0) return rc;
        info_out.solve_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts0);

        const uint64_t tr0 = ozaki_mtl_now_ns();
        if (const int rc = run_residual(x_cur.data(), r_cur.data()); rc != 0) return rc;
        hpl = zir_eval_hpl_error(N, nrhs, norm_a_inf, x_cur.data(), b_orig.data(), r_cur.data());
        double prev_hpl = hpl;

        const double ir_stop_hpl = target_hpl * 0.75;
        const int krylov_mode = (nrhs == 1) ? zir_parse_krylov_mode() : 0;
        int it_used = 0;

        if (krylov_mode > 0 && b_all_finite && (!(hpl <= ir_stop_hpl)) &&
            std::isfinite(hpl) && std::isfinite(norm_a_inf)) {
            const bool do_classic_first = (krylov_mode == 2);
            if (do_classic_first && it_used < max_iters) {
                if (const int rc = run_solve(r_cur.data()); rc != 0) return rc;
                for (size_t idx = 0; idx < n_sz; ++idx) {
                    x_cur[idx].re += r_cur[idx].re;
                    x_cur[idx].im += r_cur[idx].im;
                }
                if (const int rc = run_residual(x_cur.data(), r_cur.data()); rc != 0) return rc;
                hpl = zir_eval_hpl_error(N, 1, norm_a_inf, x_cur.data(), b_orig.data(), r_cur.data());
                it_used += 1;
                info_out.iterations = it_used;
                prev_hpl = hpl;
            }
            if ((!(hpl <= ir_stop_hpl)) && std::isfinite(hpl) && it_used < max_iters) {
                const bool kry_ok = is_chol
                    ? zir_pcg_refine_col(
                          N, norm_a_inf, b_orig.data(), x_cur.data(), r_cur.data(), hpl,
                          max_iters, ir_stop_hpl, it_used, run_solve, run_matvec_col, run_residual)
                    : zir_fgmres_refine_col(
                          N, norm_a_inf, b_orig.data(), x_cur.data(), r_cur.data(), hpl,
                          max_iters, ir_stop_hpl, it_used, run_solve, run_matvec_col, run_residual);
                info_out.iterations = it_used;
                if (!kry_ok && (!(hpl <= ir_stop_hpl)) && std::isfinite(hpl)) {
                    prev_hpl = hpl;
                    for (int it = it_used + 1; it <= max_iters && (!(hpl <= ir_stop_hpl)); ++it) {
                        if (const int rc = run_solve(r_cur.data()); rc != 0) return rc;
                        for (size_t idx = 0; idx < n_sz; ++idx) {
                            x_cur[idx].re += r_cur[idx].re;
                            x_cur[idx].im += r_cur[idx].im;
                        }
                        if (const int rc = run_residual(x_cur.data(), r_cur.data()); rc != 0) return rc;
                        hpl = zir_eval_hpl_error(N, 1, norm_a_inf, x_cur.data(), b_orig.data(), r_cur.data());
                        info_out.iterations = it;
                        if (hpl <= ir_stop_hpl) break;
                        if (!std::isfinite(hpl) ||
                            (it >= it_used + 2 && hpl > 0.5 * prev_hpl) ||
                            (it == it_used + 1 && std::isfinite(prev_hpl) && hpl > 10.0 * prev_hpl)) {
                            break;
                        }
                        prev_hpl = hpl;
                    }
                }
            }
        } else {
            for (int it = 1; it <= max_iters && (!(hpl <= ir_stop_hpl)); ++it) {
                if (const int rc = run_solve(r_cur.data()); rc != 0) return rc;
                const size_t total_elems = n_sz * nrhs_sz;
                for (size_t idx = 0; idx < total_elems; ++idx) {
                    x_cur[idx].re += r_cur[idx].re;
                    x_cur[idx].im += r_cur[idx].im;
                }
                if (const int rc = run_residual(x_cur.data(), r_cur.data()); rc != 0) return rc;
                hpl = zir_eval_hpl_error(N, nrhs, norm_a_inf, x_cur.data(), b_orig.data(), r_cur.data());
                info_out.iterations = it;
                if (hpl <= ir_stop_hpl) break;
                if (!std::isfinite(hpl) ||
                    (it >= 2 && hpl > 0.5 * prev_hpl) ||
                    (it == 1 && std::isfinite(prev_hpl) && hpl > 10.0 * prev_hpl)) {
                    break;
                }
                prev_hpl = hpl;
            }
        }
        info_out.refine_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tr0);
    }

    /* 3. Automatic s_fallback refactorization with ZTRTRI & FP32 panels STRICTLY DISABLED
     *    for unconditional native FP64 stability. Triggered whenever low-s GPU trailing OR
     *    guarded FP32 CPU panels participated in the primary factorization. */
    const bool used_low_prec =
        ((info_out.factor_profile.trailing_gpu_calls > 0) && (s_factor < s_fallback)) ||
        used_fp32_panel;
    if ((fact_rc > 0 || (b_all_finite && !(hpl <= target_hpl))) && used_low_prec) {
        const uint64_t tfb0 = ozaki_mtl_now_ns();
        zir_copy_matrix_to_work(N, A, lda, a_work.ptr, work_ld, is_chol);

        ozaki_zsolver_options_t fb_opts = factor_opts;
        fb_opts.s = s_fallback;
        ozaki_zsolver_profile_t fb_prof = {};
        int fb_info = 0;
        int fb_rc = 0;
        if (is_chol) {
            fb_rc = zpotrf_impl(
                ctx, N, a_work.ptr, work_ld, &fb_opts, &fb_info, &fb_prof,
                true /* entry_known_finite */, all_diag_finite,
                false /* is_ir_primary */, true /* force_disable_trtri */,
                true /* force_disable_fp32 */, nullptr);
        } else {
            fb_rc = zgetrf_impl(
                ctx, N, N, a_work.ptr, work_ld, ipiv.data(), &fb_opts, &fb_info, &fb_prof,
                true /* entry_known_finite */, false /* is_ir_primary */,
                true /* force_disable_trtri */, true /* force_disable_fp32 */, nullptr);
        }
        info_out.fell_back_full_s = 1;
        info_out.used_s_factor = s_fallback;
        info_out.factor_profile = fb_prof;
        if (fb_rc != 0) {
            info_out.fallback_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tfb0);
            info_out.final_hpl_err = INFINITY;
            info_out.total_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total0);
            if (out_info) *out_info = info_out;
            return fb_rc;
        }

        std::memcpy(x_cur.data(), b_orig.data(), n_sz * nrhs_sz * sizeof(ozaki_complex64_t));
        if (const int rc = run_solve(x_cur.data()); rc != 0) return rc;
        if (const int rc = run_residual(x_cur.data(), r_cur.data()); rc != 0) return rc;
        hpl = zir_eval_hpl_error(N, nrhs, norm_a_inf, x_cur.data(), b_orig.data(), r_cur.data());
        for (int it = 1; it <= 2 && (!(hpl <= target_hpl)); ++it) {
            if (const int rc = run_solve(r_cur.data()); rc != 0) return rc;
            const size_t total_elems = n_sz * nrhs_sz;
            for (size_t idx = 0; idx < total_elems; ++idx) {
                x_cur[idx].re += r_cur[idx].re;
                x_cur[idx].im += r_cur[idx].im;
            }
            if (const int rc = run_residual(x_cur.data(), r_cur.data()); rc != 0) return rc;
            hpl = zir_eval_hpl_error(N, nrhs, norm_a_inf, x_cur.data(), b_orig.data(), r_cur.data());
            info_out.iterations += 1;
        }
        info_out.fallback_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tfb0);
    } else if (fact_rc > 0) {
        /* Non-finite B with singular low-s factor: still check s_fallback if s_factor < s_fallback */
        info_out.total_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total0);
        info_out.final_hpl_err = INFINITY;
        if (out_info) *out_info = info_out;
        return fact_rc;
    }

    /* 4. Copy active rows [0..N) of X_cur -> B preserving padding rows [N..ldb) bit-for-bit */
    for (int c = 0; c < nrhs; ++c) {
        std::memcpy(B + static_cast<size_t>(c) * static_cast<size_t>(ldb),
                    x_cur.data() + static_cast<size_t>(c) * n_sz,
                    n_sz * sizeof(ozaki_complex64_t));
    }

    info_out.final_hpl_err = hpl;
    info_out.total_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total0);
    if (out_info) *out_info = info_out;
    return 0;
}

} /* namespace */

void ozaki_zir_options_init(ozaki_zir_options_t *opts) {
    if (!opts) return;
    ozaki_zsolver_options_init(&opts->solver_opts);
    opts->s_factor         = 8;
    opts->s_fallback       = 18;
    opts->max_iters        = 10;
    opts->target_hpl_err   = 0.01;
    opts->use_gpu_residual = 0;
}

int ozaki_metal_zgesv_ir(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const ozaki_complex64_t *A, int lda,
    ozaki_complex64_t *B, int ldb,
    const ozaki_zir_options_t *opts,
    ozaki_zir_info_t *out_info) {
    return solve_zir_common(ctx, N, nrhs, A, lda, B, ldb, opts, out_info, false /* is_chol */);
}

int ozaki_metal_zposv_ir(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const ozaki_complex64_t *A, int lda,
    ozaki_complex64_t *B, int ldb,
    const ozaki_zir_options_t *opts,
    ozaki_zir_info_t *out_info) {
    return solve_zir_common(ctx, N, nrhs, A, lda, B, ldb, opts, out_info, true /* is_chol */);
}

void ozaki_zsolver_trim_workspace(void) {
    g_zir_work_cache.trim();
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
uint64_t ozaki_zsolver_cached_workspace_bytes_for_test(void) {
    std::lock_guard<std::mutex> lock(g_zir_work_cache.mu);
    return g_zir_work_cache.cached_bytes;
}

extern "C" void ozaki_zsolver_fp32_stats_for_test(
    uint64_t *lu_att, uint64_t *lu_acc, uint64_t *lu_rej,
    uint64_t *chol_att, uint64_t *chol_acc, uint64_t *chol_rej,
    int reset) {
    if (lu_att)   *lu_att   = g_zfp32_lu_att.load(std::memory_order_relaxed);
    if (lu_acc)   *lu_acc   = g_zfp32_lu_acc.load(std::memory_order_relaxed);
    if (lu_rej)   *lu_rej   = g_zfp32_lu_rej.load(std::memory_order_relaxed);
    if (chol_att) *chol_att = g_zfp32_chol_att.load(std::memory_order_relaxed);
    if (chol_acc) *chol_acc = g_zfp32_chol_acc.load(std::memory_order_relaxed);
    if (chol_rej) *chol_rej = g_zfp32_chol_rej.load(std::memory_order_relaxed);
    if (reset) {
        g_zfp32_lu_att.store(0u, std::memory_order_relaxed);
        g_zfp32_lu_acc.store(0u, std::memory_order_relaxed);
        g_zfp32_lu_rej.store(0u, std::memory_order_relaxed);
        g_zfp32_chol_att.store(0u, std::memory_order_relaxed);
        g_zfp32_chol_acc.store(0u, std::memory_order_relaxed);
        g_zfp32_chol_rej.store(0u, std::memory_order_relaxed);
    }
}
#endif
