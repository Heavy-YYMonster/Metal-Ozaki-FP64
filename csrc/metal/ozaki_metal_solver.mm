#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include "ozaki_solver.h"
#include "ozaki_metal_internal.h"
#include "ozaki_metal_common.h"
#include "../sme/ozaki_sme_internal.h"
#include "../ozaki_cpu_threads.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <new>
#include <pthread.h>
#include <sched.h>
#include <strings.h>
#include <sys/sysctl.h>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>

#if defined(__APPLE__) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

static bool checked_matrix_bytes(int rows_or_ld, int cols, size_t &out_bytes) {
    if (rows_or_ld <= 0 || cols <= 0) {
        out_bytes = 0;
        return true;
    }
    const size_t max_elems = SIZE_MAX / sizeof(double);
    if (static_cast<size_t>(rows_or_ld) > max_elems / static_cast<size_t>(cols)) {
        return false;
    }
    out_bytes = static_cast<size_t>(rows_or_ld) * static_cast<size_t>(cols) * sizeof(double);
    return true;
}

/* Exact guaranteed active byte span for an N x N ColMajor matrix with lda >= N:
 * ((N - 1) * lda + N) * sizeof(double). Public API (ozaki_solver.h) does NOT
 * guarantee caller padding past row N-1 of the final column N-1. */
static bool checked_colmajor_active_span_bytes(int N, int lda, size_t &out_bytes) {
    if (N <= 0) {
        out_bytes = 0;
        return true;
    }
    if (lda < N) {
        return false;
    }
    const size_t n_sz = static_cast<size_t>(N);
    const size_t nm1 = n_sz - 1u;
    const size_t lda_sz = static_cast<size_t>(lda);
    const size_t max_elems = SIZE_MAX / sizeof(double);
    if (n_sz > max_elems || (nm1 > 0 && nm1 > (max_elems - n_sz) / lda_sz)) {
        return false;
    }
    out_bytes = (nm1 * lda_sz + n_sz) * sizeof(double);
    return true;
}

static inline size_t elem_byte_offset(int row, int col, int ld) {
    return (static_cast<size_t>(row) + static_cast<size_t>(col) * static_cast<size_t>(ld))
           * sizeof(double);
}

static inline ozaki_metal_buf_view sub_view(id<MTLBuffer> buf, int row, int col, int ld) {
    return {buf, elem_byte_offset(row, col, ld), ld};
}

static constexpr int kDefaultGpuMinTrailing = 128;
static constexpr int kDefaultSolverNb = 256;
static constexpr uint64_t kApple10SolverGpuMinFlops = 2ULL * 512ULL * 512ULL * 512ULL;
static constexpr int kApple10AutoLuMinN = 1536;
static constexpr int kApple10AutoCholMinN = 2048;
static constexpr int kApple10LuEarlyLeftLaswpMinN = 8192;
static constexpr int kApple10LuL21ReuseMinN = 4096;
static constexpr int kApple10CholL21ReuseMinN = 4096;
static constexpr int kSmeAutoPanelMinN = 1024;
static constexpr int kApple10AdaptiveNbMinN = 4096;

static constexpr bool lu_early_left_laswp_by_default(bool is_apple10, int N) {
    return is_apple10 && N >= kApple10LuEarlyLeftLaswpMinN;
}

static_assert(!lu_early_left_laswp_by_default(false, 8192));
static_assert(!lu_early_left_laswp_by_default(true, 8191));
static_assert(lu_early_left_laswp_by_default(true, 8192));

static constexpr bool lu_l21_reuse_by_default(bool is_apple10, int N) {
    return is_apple10 && N >= kApple10LuL21ReuseMinN;
}

static_assert(!lu_l21_reuse_by_default(false, 4096));
static_assert(!lu_l21_reuse_by_default(true, 4095));
static_assert(lu_l21_reuse_by_default(true, 4096));

static constexpr bool chol_l21_reuse_by_default(bool is_apple10, int N) {
    return is_apple10 && N >= kApple10CholL21ReuseMinN;
}

static_assert(!chol_l21_reuse_by_default(false, 4096));
static_assert(!chol_l21_reuse_by_default(true, 4095));
static_assert(chol_l21_reuse_by_default(true, 4096));

static int solver_parse_pos_env_nb(const char *name) {
    const char *val = std::getenv(name);
    if (!val || val[0] < '1' || val[0] > '9') return 0;
    errno = 0;
    char *end = nullptr;
    long parsed = std::strtol(val, &end, 10);
    if (errno != 0 || end == val || *end != '\0' || parsed < 64 || parsed > 4096) return 0;
    return static_cast<int>(parsed);
}

static int solver_parse_pos_env_dim(const char *name) {
    const char *val = std::getenv(name);
    if (!val || val[0] < '1' || val[0] > '9') return 0;
    errno = 0;
    char *end = nullptr;
    long parsed = std::strtol(val, &end, 10);
    if (errno != 0 || end == val || *end != '\0' || parsed < 1 || parsed > 65536) return 0;
    return static_cast<int>(parsed);
}

static double solver_parse_pos_env_double(const char *name, double fallback) {
    const char *val = std::getenv(name);
    if (!val || val[0] == '\0') return fallback;
    errno = 0;
    char *end = nullptr;
    const double parsed = std::strtod(val, &end);
    if (errno != 0 || end == val || *end != '\0' || !std::isfinite(parsed) || parsed <= 0.0) {
        return fallback;
    }
    return parsed;
}

/* Returns: -1 = auto, 0 = disabled, 1 = force-enabled. */
static int solver_parse_trtri_mode_env(const char *name) {
    const char *val = std::getenv(name);
    if (!val || val[0] == '\0' || strcasecmp(val, "auto") == 0) return -1;
    if (std::strcmp(val, "0") == 0 || strcasecmp(val, "off") == 0 || strcasecmp(val, "false") == 0) {
        return 0;
    }
    if (std::strcmp(val, "1") == 0 || strcasecmp(val, "on") == 0 || strcasecmp(val, "true") == 0) {
        return 1;
    }
    return -1;
}

static int solver_parse_nonneg_env_int(const char *name, int fallback, int max_val) {
    const char *val = std::getenv(name);
    if (!val || val[0] == '\0') return fallback;
    errno = 0;
    char *end = nullptr;
    const long parsed = std::strtol(val, &end, 10);
    if (errno != 0 || end == val || *end != '\0' || parsed < 0 || parsed > max_val) {
        return fallback;
    }
    return static_cast<int>(parsed);
}

/* Snap TRTRI GPU GEMM modulus count off unspecialized odd s (13, 15) to the next
 * specialized fast Metal CRT kernel (14, 16) — both faster and higher accuracy. */
static inline int trtri_snap_fast_s(int s_val) {
    if (s_val >= 15) return 16;
    if (s_val == 13) return 14;
    return s_val;
}

/* Returns: 0 = adaptive per-step B/A+ ("hybrid"/"0"), 1 = Schedule A+ (default: overlap U12+A_right with panel),
 * 2 = Schedule B ("b"/"2": U12 before A_strip, preserves L21 reuse). */
static int solver_parse_trtri_sched_env(void) {
    const char *val = std::getenv("OZAKI_LU_TRTRI_SCHED");
    if (!val || val[0] == '\0' || strcasecmp(val, "auto") == 0) return 1;
    if (strcasecmp(val, "a") == 0 || strcasecmp(val, "a+") == 0 || std::strcmp(val, "1") == 0) {
        return 1;
    }
    if (strcasecmp(val, "b") == 0 || std::strcmp(val, "2") == 0) {
        return 2;
    }
    if (strcasecmp(val, "hybrid") == 0 || std::strcmp(val, "0") == 0) {
        return 0;
    }
    return 1;
}

static std::atomic<uint64_t> g_trtri_attempted{0};
static std::atomic<uint64_t> g_trtri_accepted{0};
static std::atomic<uint64_t> g_trtri_rejected{0};

static std::atomic<uint64_t> g_fp32_panel_attempted{0};
static std::atomic<uint64_t> g_fp32_panel_accepted{0};
static std::atomic<uint64_t> g_fp32_panel_rejected{0};

static int solver_step_nb(
    bool adaptive_nb, bool is_chol, int base_nb, int rem, int total_n, bool is_first_step,
    int s = 16, bool use_fp32_panel = false) {
    if (!adaptive_nb) {
        return std::min(base_nb, rem);
    }
    const bool low_s_ir = (s > 0 && s <= 12);
    if (is_chol) {
        if (is_first_step) {
            const int env_cs0 = solver_parse_pos_env_nb("OZAKI_SOLVER_CHOL_STEP0_NB");
            if (env_cs0 > 0) return std::min(env_cs0, rem);
            /* On large Cholesky matrices (N >= 12288), kick off Step 0 with a lean 512-col
             * panel so un-overlapped initial potrf+trsm finishes ~25ms earlier. */
            if (total_n >= 12288) {
                return std::min(512, rem);
            }
        }
        const int env_cmain = solver_parse_pos_env_nb("OZAKI_SOLVER_CHOL_MAIN_NB");
        int nb = kDefaultSolverNb;
        if (total_n < 6144) {
            if (rem >= 2048) nb = env_cmain > 0 ? env_cmain : 512;
        } else if (rem >= 10240) {
            nb = env_cmain > 0 ? env_cmain : 1280;
        } else if (rem >= 3072) {
            nb = env_cmain > 0 ? std::min(env_cmain, 1024) : 1024;
        } else if (rem >= 1536) {
            nb = env_cmain > 0 ? std::min(env_cmain, 512) : 512;
        }
        return std::min(nb, rem);
    }

    /* Adaptive LU block-width curves (4K / 8K / 16K), s-aware on M5 Pro:
     * s >= 13 (FP64 primary, GPU_U12=0):
     *   4K: 384 -> 384 -> 256
     *   8K: 512 -> 768 -> 512 -> 256
     *   16K: 1024 -> 1536 (rem>=6144) -> 1024 (rem>=3072) -> 512 (rem>=1536) -> 256
     * s <= 12 (Ozaki-II IR):
     *   4K: 256 -> 384 -> 256
     *   8K: 384 -> 512 -> 256
     *   16K: 512 (Step 0) -> 2048/1536 (rem>=6144) -> 1024 (rem>=3072) -> 512 (rem>=1536) -> 256. */
    if (is_first_step) {
        const int env_s0 = solver_parse_pos_env_nb("OZAKI_SOLVER_LU_STEP0_NB");
        if (env_s0 > 0) return std::min(env_s0, rem);
        if (total_n < 6144) {
            return std::min(low_s_ir ? 256 : 384, rem);
        } else if (total_n < 12288) {
            return std::min(low_s_ir ? 384 : 512, rem);
        } else {
            return std::min(low_s_ir ? 512 : 1024, rem);
        }
    }
    const int env_main = solver_parse_pos_env_nb("OZAKI_SOLVER_LU_MAIN_NB");
    int nb = kDefaultSolverNb;
    if (total_n < 6144) {
        if (rem >= 1536) {
            nb = env_main > 0 ? env_main : 384;
        }
    } else if (total_n < 12288) {
        if (rem >= 3072) {
            nb = env_main > 0 ? env_main : (low_s_ir ? 512 : 768);
        } else if (rem >= 1536) {
            nb = env_main > 0 ? std::min(env_main, 512) : 512;
        }
    } else {
        if (rem >= 6144) {
            nb = env_main > 0 ? env_main : (use_fp32_panel ? 2048 : 1536);
        } else if (rem >= 3072) {
            nb = env_main > 0 ? std::min(env_main, 1024) : 1024;
        } else if (rem >= 1536) {
            nb = env_main > 0 ? std::min(env_main, 512) : 512;
        }
    }
    return std::min(nb, rem);
}

static bool l21_reuse_enabled(bool default_enabled) {
#ifdef OZAKI_PHASE56_ABLATIONS
    const char *disable = std::getenv("OZAKI_BENCH_DISABLE_L21_REUSE");
    if (disable) {
        if (std::strcmp(disable, "0") == 0) return true;
        if (std::strcmp(disable, "1") == 0) return false;
    }
#endif
    return default_enabled;
}

struct ResolvedSolverOptions {
    int nb;
    bool adaptive_nb;
    int s;
    int scale_mode;
    int crt_mode;
    int panel_backend;
    int trailing_backend;
    bool trailing_was_auto;
    int lookahead;
    int chol_mode;
    int syrk_leaf;
    int gpu_min_trailing;
    bool gpu_min_is_default;
    int tile_swizzle_log2;
};

static bool trailing_block_meets_flop_floor(int m, int n, int k, bool is_syrk_half) {
    const __uint128_t flops = static_cast<__uint128_t>(m) * n * k * (is_syrk_half ? 1 : 2);
    return flops >= kApple10SolverGpuMinFlops;
}

static bool trailing_block_uses_gpu(
    bool want_metal,
    bool is_apple10,
    const ResolvedSolverOptions &ro,
    int m, int n, int k,
    bool is_syrk_half) {
    if (!want_metal || m <= 0 || n <= 0 || k <= 0) {
        return false;
    }
    if (m < ro.gpu_min_trailing || n < ro.gpu_min_trailing) {
        return false;
    }
    /* Apply the Apple10 FLOPs floor ONLY when trailing_backend was AUTO and
     * gpu_min_trailing >= kDefaultGpuMinTrailing (128). This keeps dispatch
     * strictly monotonically non-increasing in gpu_min_trailing across [0, inf),
     * never blocks explicit METAL, and never blocks gpu_min_trailing < 128 (incl. 0). */
    return !is_apple10 || !ro.trailing_was_auto || !ro.gpu_min_is_default ||
        trailing_block_meets_flop_floor(m, n, k, is_syrk_half);
}

enum class CholLookaheadRoute { Serial, MetalPP, CpuPP };

static CholLookaheadRoute chol_lookahead_route(
    bool want_metal, bool is_apple10, const ResolvedSolverOptions &ro,
    int p, int r, int jb) {
    /* FAST scales each operand vector independently of the split boundaries. */
    if (!ro.lookahead || ro.chol_mode != OZAKI_CHOL_GPU_DSYRK ||
        ro.scale_mode != OZAKI_SCALE_FAST || ro.crt_mode != OZAKI_CRT_LIMB16 ||
        !trailing_block_uses_gpu(want_metal, is_apple10, ro, r, p, jb, false) ||
        !trailing_block_uses_gpu(want_metal, is_apple10, ro, r, r, jb, true)) {
        return CholLookaheadRoute::Serial;
    }
    /* Default lookahead needs enough work to amortize splitting a single update. */
    if (ro.gpu_min_is_default &&
        (!trailing_block_meets_flop_floor(r, p, jb, false) ||
         !trailing_block_meets_flop_floor(r, r, jb, true))) {
        return CholLookaheadRoute::Serial;
    }
    /* Route PP to Metal whenever it meets the GPU FLOPs floor (>= 2*512^3 under
     * Apple10 AUTO, i.e. p >= 1024 where GPU syrk_upper + ckf=1 beats CpuPP by ~36ms);
     * keep small PP blocks (p <= 512) on CpuPP overlapped behind GPU RP under AUTO. */
    if (trailing_block_uses_gpu(want_metal, is_apple10, ro, p, p, jb, true)) {
        return CholLookaheadRoute::MetalPP;
    }
    return ro.trailing_was_auto ? CholLookaheadRoute::CpuPP : CholLookaheadRoute::Serial;
}

static bool solver_cpu_backend_available(int backend, bool need_lapack) {
    switch (backend) {
        case OZAKI_BACKEND_CPU_NEON: return true;
        case OZAKI_BACKEND_ACCELERATE: return ozaki_cpu_accelerate_available() != 0;
        case OZAKI_BACKEND_OPENBLAS:
            return (need_lapack ? ozaki_cpu_openblas_has_lapack() : ozaki_cpu_openblas_available()) != 0;
        case OZAKI_BACKEND_CPU_SME_NEON: return ozaki_cpu_sme_neon_available() != 0;
        default: return false;
    }
}

static int resolve_solver_auto_panel_backend(int N = 0) {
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

static bool resolve_solver_options_with_chip(
    bool is_apple10,
    int N,
    bool is_chol,
    const ozaki_solver_options_t *opts,
    ResolvedSolverOptions &out) {
    ozaki_solver_options_t raw;
    if (opts) {
        raw = *opts;
    } else {
        ozaki_solver_options_init(&raw);
    }

    if (raw.nb < 0) return false;
    if (raw.s < 0 || raw.s > OZAKI_MAX_MODULI) return false;
    if (raw.scale_mode != OZAKI_SCALE_FAST && raw.scale_mode != OZAKI_SCALE_ACCU) return false;
    if (raw.crt_mode < OZAKI_CRT_EXACT_INT || raw.crt_mode > OZAKI_CRT_DF32) return false;

    if (raw.lookahead != 0 && raw.lookahead != 1) return false;
    if (raw.chol_mode != OZAKI_CHOL_FULL_GEMM &&
        raw.chol_mode != OZAKI_CHOL_BLOCKED_SYRK &&
        raw.chol_mode != OZAKI_CHOL_GPU_DSYRK) {
        return false;
    }
    if (raw.syrk_leaf < 0) return false;
    if (raw.gpu_min_trailing < 0) return false;
    if (raw.tile_swizzle_log2 < 0 || raw.tile_swizzle_log2 > 4) return false;

    const int p_backend = (raw.panel_backend == OZAKI_BACKEND_AUTO)
        ? resolve_solver_auto_panel_backend(N) : raw.panel_backend;
    if (!solver_cpu_backend_available(p_backend, true)) return false;

    const bool trailing_was_auto = (raw.trailing_backend == OZAKI_BACKEND_AUTO);
    int t_backend = raw.trailing_backend;
    if (trailing_was_auto) {
        const int min_n = is_chol ? kApple10AutoCholMinN : kApple10AutoLuMinN;
        if (is_apple10 && N >= min_n) {
            t_backend = OZAKI_BACKEND_METAL;
        } else {
            t_backend = p_backend;
        }
    }

    if (t_backend != OZAKI_BACKEND_METAL && !solver_cpu_backend_available(t_backend, false)) {
        return false;
    }
    if (t_backend == OZAKI_BACKEND_METAL && raw.tile_swizzle_log2 == 0) {
        const char *env_sw = std::getenv("OZAKI_TILE_SWIZZLE_LOG2");
        if (env_sw && env_sw[0] != '\0') {
            int parsed = 0;
            if (!solver_parse_swizzle_env(env_sw, parsed)) return false;
        }
    }

    const bool use_adaptive_nb = (raw.nb == 0) && is_apple10 &&
        (t_backend == OZAKI_BACKEND_METAL) && (N >= kApple10AdaptiveNbMinN);
    out.s = (raw.s == 0) ? 16 : raw.s;
    out.adaptive_nb = use_adaptive_nb;
    out.nb = use_adaptive_nb ? solver_step_nb(true, is_chol, kDefaultSolverNb, N, N, true, out.s)
                             : ((raw.nb == 0) ? kDefaultSolverNb : raw.nb);
    out.scale_mode = raw.scale_mode;
    out.crt_mode = raw.crt_mode;
    out.panel_backend = p_backend;
    out.trailing_backend = t_backend;
    out.trailing_was_auto = trailing_was_auto;
    out.lookahead = raw.lookahead;
    out.chol_mode = raw.chol_mode;
    out.syrk_leaf = (raw.syrk_leaf == 0) ? std::max(out.nb, 128) : raw.syrk_leaf;
    out.gpu_min_trailing = raw.gpu_min_trailing;
    out.gpu_min_is_default = (opts == nullptr || raw.gpu_min_trailing >= kDefaultGpuMinTrailing);
    out.tile_swizzle_log2 = raw.tile_swizzle_log2;
    return true;
}

static bool resolve_solver_options(
    const ozaki_metal_ctx_t *ctx,
    int N,
    bool is_chol,
    const ozaki_solver_options_t *opts,
    ResolvedSolverOptions &out) {
    const bool is_apple10 = (ctx != nullptr && ozaki_metal_supports_apple10(ctx) != 0);
    return resolve_solver_options_with_chip(is_apple10, N, is_chol, opts, out);
}

static ozaki_metal_gemm_options_t make_metal_gemm_options(const ResolvedSolverOptions &ro) {
    ozaki_metal_gemm_options_t opt;
    ozaki_metal_gemm_options_init(&opt);
    opt.s                    = ro.s;
    opt.scale_mode           = ro.scale_mode;
    opt.crt_mode             = ro.crt_mode;
    opt.backend              = OZAKI_BACKEND_METAL;
    opt.cpu_fallback_backend = ro.panel_backend;
    opt.schedule             = OZAKI_METAL_FULL_MATRIX;
    opt.panel_rows           = 0;
    opt.scale_backend        = OZAKI_METAL_GPU;
    opt.encode_backend       = OZAKI_METAL_GPU;
    opt.k_block_size         = 0;
    opt.tile_swizzle_log2    = ro.tile_swizzle_log2;
    opt.collect_timeline     = OZAKI_METAL_TIMELINE_OFF;
    opt.auto_min_flops       = 0;
    return opt;
}

/* ============================================================================
 * RAII Guards (Strict Destruction Order: AsyncJob -> SolverArena -> UpperSave)
 * ============================================================================ */

struct AsyncJobGuard {
    ozaki_metal_async_job *job = nullptr;

    AsyncJobGuard() = default;
    AsyncJobGuard(const AsyncJobGuard &) = delete;
    AsyncJobGuard &operator=(const AsyncJobGuard &) = delete;

    ~AsyncJobGuard() {
        if (job) {
            (void)ozaki_metal_async_gemm_wait(job, nullptr);
            job = nullptr;
        }
    }

    int wait(ozaki_metal_gemm_info_t *out_info, bool *out_c_nonfinite = nullptr) {
        if (!job) {
            if (out_c_nonfinite) *out_c_nonfinite = false;
            return 0;
        }
        ozaki_metal_async_job *j = job;
        job = nullptr;
        return ozaki_metal_async_gemm_wait_ex(j, out_info, out_c_nonfinite);
    }
};

struct SolverArena {
    double *work_ptr = nullptr;
    int work_ld = 0;
    id<MTLBuffer> work_buf = nil;
    void *arena_mem = nullptr;
    int nocopy_active = 0;
    bool using_arena_copy = false;

    SolverArena() = default;
    SolverArena(const SolverArena &) = delete;
    SolverArena &operator=(const SolverArena &) = delete;

    ~SolverArena() {
        /* Release MTLBuffer BEFORE freeing underlying arena_mem. */
        work_buf = nil;
        if (arena_mem) {
            free(arena_mem);
            arena_mem = nullptr;
        }
    }

    /*
     * Bind a single unified-memory MTLBuffer for the entire factorization:
     * 1. If user A is page-aligned and span is a page-size multiple <= maxBufferLength,
     *    wrap A directly with newBufferWithBytesNoCopy (nocopy_active = 1, zero copies).
     * 2. Otherwise, if GPU trailing may execute, allocate ONE page-aligned arena, wrap
     *    once with NoCopy, and copy the active matrix in once (nocopy_active = 0).
     * 3. If GPU trailing cannot execute (e.g. CPU trailing or N <= nb), operate in place
     *    on A with zero allocations and nocopy_active = 0.
     * Returns 0 on success, <0 on error (-1 invalid device, -2 allocation failure).
     */
    int init(
        ozaki_metal_ctx_t *ctx,
        bool want_metal,
        bool gpu_may_run,
        bool lower_only_copy,
        int N,
        double *A,
        int lda) {
        work_ptr = A;
        work_ld = lda;
        work_buf = nil;
        arena_mem = nullptr;
        nocopy_active = 0;
        using_arena_copy = false;

        if (!want_metal || N <= 0) {
            return 0;
        }

        id<MTLDevice> dev = ozaki_metal_get_device(ctx);
        if (!dev) return -1;

        const size_t ps = ozaki_mtl_host_page_size();
        const size_t max_buf = static_cast<size_t>(dev.maxBufferLength);

        size_t user_span = 0;
        if (!checked_colmajor_active_span_bytes(N, lda, user_span)) {
            return -2;
        }

        if ((reinterpret_cast<uintptr_t>(A) % ps) == 0 &&
            user_span >= ps &&
            (user_span % ps) == 0 &&
            user_span <= max_buf) {
            work_buf = ozaki_mtl_wrap_nocopy_buffer(dev, A, user_span);
            if (work_buf) {
                work_ptr = A;
                work_ld = lda;
                nocopy_active = 1;
                using_arena_copy = false;
                return 0;
            }
        }

        if (!gpu_may_run) {
            /* No GPU call will be issued; avoid unnecessary staging copy. */
            return 0;
        }

        size_t tight_bytes = 0;
        if (!checked_matrix_bytes(N, N, tight_bytes)) {
            return -2;
        }
        if (tight_bytes > SIZE_MAX - (ps - 1)) {
            return -2;
        }
        size_t aligned_bytes = ((tight_bytes + ps - 1) / ps) * ps;
        if (aligned_bytes == 0) aligned_bytes = ps;
        if (aligned_bytes > max_buf) {
            return -2;
        }

        if (posix_memalign(&arena_mem, ps, aligned_bytes) != 0 || !arena_mem) {
            arena_mem = nullptr;
            return -2;
        }

        work_buf = ozaki_mtl_wrap_nocopy_buffer(dev, arena_mem, aligned_bytes);
        if (!work_buf) {
            free(arena_mem);
            arena_mem = nullptr;
            return -2;
        }

        double *dst = static_cast<double *>(arena_mem);
        const size_t n_sz = static_cast<size_t>(N);
        const size_t lda_sz = static_cast<size_t>(lda);

        if (lower_only_copy) {
            for (int j = 0; j < N; ++j) {
                const size_t j_sz = static_cast<size_t>(j);
                if (j > 0) {
                    memset(dst + j_sz * n_sz, 0, j_sz * sizeof(double));
                }
                memcpy(dst + j_sz * n_sz + j_sz,
                       A + j_sz * lda_sz + j_sz,
                       static_cast<size_t>(N - j) * sizeof(double));
            }
        } else {
            for (int j = 0; j < N; ++j) {
                const size_t j_sz = static_cast<size_t>(j);
                memcpy(dst + j_sz * n_sz, A + j_sz * lda_sz, n_sz * sizeof(double));
            }
        }
        if (aligned_bytes > tight_bytes) {
            memset(static_cast<uint8_t *>(arena_mem) + tight_bytes, 0,
                   aligned_bytes - tight_bytes);
        }

        work_ptr = dst;
        work_ld = N;
        nocopy_active = 0;
        using_arena_copy = true;
        return 0;
    }

    void copy_back(int N, double *A, int lda, bool lower_only_copy) const {
        if (!using_arena_copy || !work_ptr || !A || N <= 0) return;
        const size_t n_sz = static_cast<size_t>(N);
        const size_t lda_sz = static_cast<size_t>(lda);
        if (lower_only_copy) {
            for (int j = 0; j < N; ++j) {
                const size_t j_sz = static_cast<size_t>(j);
                memcpy(A + j_sz * lda_sz + j_sz,
                       work_ptr + j_sz * n_sz + j_sz,
                       static_cast<size_t>(N - j) * sizeof(double));
            }
        } else {
            for (int j = 0; j < N; ++j) {
                const size_t j_sz = static_cast<size_t>(j);
                memcpy(A + j_sz * lda_sz, work_ptr + j_sz * n_sz, n_sz * sizeof(double));
            }
        }
    }
};

/* Preserves strict upper triangle bit-for-bit (including sNaN payloads) when
 * FULL_GEMM runs in-place on caller's A. */
struct UpperTriangleGuard {
    double *A = nullptr;
    int N = 0;
    int lda = 0;
    std::vector<uint64_t> saved_bits;
    bool active = false;

    UpperTriangleGuard() = default;
    UpperTriangleGuard(const UpperTriangleGuard &) = delete;
    UpperTriangleGuard &operator=(const UpperTriangleGuard &) = delete;

    bool save_and_zero(double *A_in, int N_in, int lda_in) {
        if (!A_in || N_in <= 1) return true;
        const size_t count = (static_cast<size_t>(N_in) * static_cast<size_t>(N_in - 1)) / 2u;
        try {
            saved_bits.resize(count);
        } catch (...) {
            return false;
        }
        const size_t lda_sz = static_cast<size_t>(lda_in);
        size_t pos = 0;
        for (int j = 1; j < N_in; ++j) {
            double *col = A_in + static_cast<size_t>(j) * lda_sz;
            for (int i = 0; i < j; ++i) {
                uint64_t bits = 0;
                memcpy(&bits, &col[i], sizeof(uint64_t));
                saved_bits[pos++] = bits;
                col[i] = 0.0;
            }
        }
        A = A_in;
        N = N_in;
        lda = lda_in;
        active = true;
        return true;
    }

    void restore() {
        if (!active || !A) return;
        const size_t lda_sz = static_cast<size_t>(lda);
        size_t pos = 0;
        for (int j = 1; j < N; ++j) {
            double *col = A + static_cast<size_t>(j) * lda_sz;
            for (int i = 0; i < j; ++i) {
                const uint64_t bits = saved_bits[pos++];
                memcpy(&col[i], &bits, sizeof(uint64_t));
            }
        }
        active = false;
    }

    ~UpperTriangleGuard() {
        restore();
    }
};

static inline int trtri_w_ld(int jb) {
    int ld = (jb + 15) & ~15;
    if (ld < jb) ld = jb;
    if ((ld & 127) == 0) ld += 16;
    return ld;
}

/* Reusable page-aligned shared MTLBuffer scratch for guarded TRTRI + GPU DGEMM:
 *   [0, w_bytes)                : W = L11^{-1} (w_ld x jb)
 *   [tmp_offset, tmp_offset+...) : tight out-of-place RHS copy (rows x cols, ld=rows).
 * Declared BEFORE AsyncJobGuard so GPU drains before buf/mem unwind. */
struct TrtriScratch {
    id<MTLBuffer> buf = nil;
    void *mem = nullptr;
    size_t cap_bytes = 0;
    size_t w_offset = 0;
    size_t tmp_offset = 0;

    TrtriScratch() = default;
    TrtriScratch(const TrtriScratch &) = delete;
    TrtriScratch &operator=(const TrtriScratch &) = delete;

    ~TrtriScratch() {
        buf = nil;
        if (mem) {
            free(mem);
            mem = nullptr;
        }
        cap_bytes = 0;
    }

    double *w_ptr() const {
        return reinterpret_cast<double *>(static_cast<uint8_t *>(mem) + w_offset);
    }

    double *tmp_ptr() const {
        return reinterpret_cast<double *>(static_cast<uint8_t *>(mem) + tmp_offset);
    }

    bool has_capacity(size_t w_elems, size_t tmp_elems) const {
        if (buf == nil || mem == nullptr) return false;
        const size_t max_elems = SIZE_MAX / sizeof(double);
        if (w_elems > max_elems || tmp_elems > max_elems) return false;
        const size_t w_raw = w_elems * sizeof(double);
        if (w_raw > SIZE_MAX - 128u) return false;
        const size_t w_bytes = (w_raw + 127u) & ~size_t{127u};
        const size_t tmp_bytes = tmp_elems * sizeof(double);
        if (tmp_bytes > SIZE_MAX - w_bytes) return false;
        return (w_bytes + tmp_bytes) <= cap_bytes;
    }

    bool ensure(id<MTLDevice> dev, size_t w_elems, size_t tmp_elems, size_t min_cap_bytes = 0) {
        if (!dev) return false;
        const size_t ps = ozaki_mtl_host_page_size();
        const size_t max_buf = static_cast<size_t>(dev.maxBufferLength);
        const size_t max_elems = SIZE_MAX / sizeof(double);
        if (w_elems > max_elems || tmp_elems > max_elems) return false;
        const size_t w_raw = w_elems * sizeof(double);
        if (w_raw > SIZE_MAX - 128u) return false;
        const size_t w_bytes = (w_raw + 127u) & ~size_t{127u};
        const size_t tmp_bytes = tmp_elems * sizeof(double);
        if (tmp_bytes > SIZE_MAX - w_bytes) return false;
        const size_t req = w_bytes + tmp_bytes;
        if (req > SIZE_MAX - ps) return false;
        size_t aligned = ((req + ps - 1u) / ps) * ps;
        if (aligned == 0) aligned = ps;
        const size_t cap_limit = max_buf / 2u;
        if (aligned > max_buf || aligned > cap_limit) return false;

        if (buf != nil && mem != nullptr && cap_bytes >= aligned) {
            w_offset = 0;
            tmp_offset = w_bytes;
            return true;
        }

        size_t alloc_bytes = aligned;
        if (min_cap_bytes > alloc_bytes && min_cap_bytes <= SIZE_MAX - ps) {
            const size_t hint_aligned = ((min_cap_bytes + ps - 1u) / ps) * ps;
            if (hint_aligned <= cap_limit) {
                alloc_bytes = hint_aligned;
            }
        }

        buf = nil;
        if (mem) {
            free(mem);
            mem = nullptr;
        }
        cap_bytes = 0;

        void *new_mem = nullptr;
        if (posix_memalign(&new_mem, ps, alloc_bytes) != 0 || !new_mem) {
            return false;
        }
        id<MTLBuffer> new_buf = ozaki_mtl_wrap_nocopy_buffer(dev, new_mem, alloc_bytes);
        if (!new_buf) {
            free(new_mem);
            return false;
        }
        mem = new_mem;
        buf = new_buf;
        cap_bytes = alloc_bytes;
        w_offset = 0;
        tmp_offset = w_bytes;
        return true;
    }
};

struct TrtriCopyColsCtx {
    int rows;
    int cols;
    int chunk;
    const double *src;
    size_t lds;
    double *dst;
    size_t ldd;
    std::atomic<int> cursor{0};
};

static void trtri_copy_cols_worker(int /*tid*/, int /*nthreads*/, void *opaque) {
    TrtriCopyColsCtx *ctx = static_cast<TrtriCopyColsCtx *>(opaque);
    const size_t col_bytes = static_cast<size_t>(ctx->rows) * sizeof(double);
    for (;;) {
        const int c0 = ctx->cursor.fetch_add(ctx->chunk, std::memory_order_relaxed);
        if (c0 >= ctx->cols) break;
        const int c1 = std::min(c0 + ctx->chunk, ctx->cols);
        for (int c = c0; c < c1; ++c) {
            memcpy(ctx->dst + static_cast<size_t>(c) * ctx->ldd,
                   ctx->src + static_cast<size_t>(c) * ctx->lds,
                   col_bytes);
        }
    }
}

static void trtri_copy_rect_cols(
    int rows, int cols, const double *src, int lds, double *dst, int ldd) {
    if (rows <= 0 || cols <= 0) return;
    const size_t lds_sz = static_cast<size_t>(lds);
    const size_t ldd_sz = static_cast<size_t>(ldd);
    const size_t col_bytes = static_cast<size_t>(rows) * sizeof(double);
    if (static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) >= 65536ULL && cols >= 16) {
        TrtriCopyColsCtx ctx;
        ctx.rows = rows;
        ctx.cols = cols;
        ctx.chunk = 16;
        ctx.src = src;
        ctx.lds = lds_sz;
        ctx.dst = dst;
        ctx.ldd = ldd_sz;
        ctx.cursor.store(0, std::memory_order_relaxed);
        if (ozaki_cpu_sme_neon_available()) {
            int sme = 0, neon = 0;
            ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
            const int nw = ozaki_cpu_limit_threads(std::min(18, sme + neon));
            if (nw >= 2 && ozaki_sme_run_team(nw, trtri_copy_cols_worker, &ctx) == 0) {
                return;
            }
        }
        const size_t chunk = 32u;
        const size_t nchunks = (static_cast<size_t>(cols) + chunk - 1u) / chunk;
        ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
            const int c0 = static_cast<int>(ch * chunk);
            const int c1 = std::min(c0 + static_cast<int>(chunk), cols);
            for (int c = c0; c < c1; ++c) {
                memcpy(dst + static_cast<size_t>(c) * ldd_sz,
                       src + static_cast<size_t>(c) * lds_sz,
                       col_bytes);
            }
        });
        return;
    }
    for (int c = 0; c < cols; ++c) {
        memcpy(dst + static_cast<size_t>(c) * ldd_sz,
               src + static_cast<size_t>(c) * lds_sz,
               col_bytes);
    }
}

/* Fused single-pass right-column LASWP + L1D-hot copy of pivoted A12_right -> A12_tmp.
 * Applies ipiv[k .. k + rows - 1] in-place to columns [0, cols) of A_cols_base and
 * immediately copies col[k .. k + rows - 1] to A12_tmp[:, c] while hot in L1D. */
struct TrtriLaswpCopyCtx {
    int rows;
    int cols;
    int k;
    int chunk;
    double *A_cols_base;
    size_t lda;
    const int *ipiv;
    double *A12_tmp;
    size_t ldtmp;
    std::atomic<int> cursor{0};
};

static inline void trtri_laswp_and_copy_range(
    int c0, int c1, int k, int rows,
    double *A_cols_base, size_t lda_sz, const int *ipiv,
    double *A12_tmp, size_t ldtmp_sz) {
    const int k_end = k + rows;
    const size_t col_bytes = static_cast<size_t>(rows) * sizeof(double);
    for (int c = c0; c < c1; ++c) {
        double *col = A_cols_base + static_cast<size_t>(c) * lda_sz;
        for (int i = k; i < k_end; ++i) {
            const int piv = ipiv[i];
            if (piv != i) {
                const double tmp = col[i];
                col[i] = col[piv];
                col[piv] = tmp;
            }
        }
        memcpy(A12_tmp + static_cast<size_t>(c) * ldtmp_sz, col + k, col_bytes);
    }
}

static void trtri_laswp_and_copy_worker(int /*tid*/, int /*nthreads*/, void *opaque) {
    TrtriLaswpCopyCtx *ctx = static_cast<TrtriLaswpCopyCtx *>(opaque);
    for (;;) {
        const int c0 = ctx->cursor.fetch_add(ctx->chunk, std::memory_order_relaxed);
        if (c0 >= ctx->cols) break;
        const int c1 = std::min(c0 + ctx->chunk, ctx->cols);
        trtri_laswp_and_copy_range(
            c0, c1, ctx->k, ctx->rows,
            ctx->A_cols_base, ctx->lda, ctx->ipiv,
            ctx->A12_tmp, ctx->ldtmp);
    }
}

static void trtri_laswp_and_copy_cols(
    int rows, int cols, int k,
    double *A_cols_base, int lda, const int *ipiv,
    double *A12_tmp, int ldtmp) {
    if (rows <= 0 || cols <= 0) return;
    const size_t lda_sz = static_cast<size_t>(lda);
    const size_t ldtmp_sz = static_cast<size_t>(ldtmp);
    if (static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) >= 32768ULL && cols >= 16) {
        TrtriLaswpCopyCtx ctx;
        ctx.rows = rows;
        ctx.cols = cols;
        ctx.k = k;
        ctx.chunk = 16;
        ctx.A_cols_base = A_cols_base;
        ctx.lda = lda_sz;
        ctx.ipiv = ipiv;
        ctx.A12_tmp = A12_tmp;
        ctx.ldtmp = ldtmp_sz;
        ctx.cursor.store(0, std::memory_order_relaxed);
        if (ozaki_cpu_sme_neon_available()) {
            int sme = 0, neon = 0;
            ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
            const int nw = ozaki_cpu_limit_threads(std::min(18, sme + neon));
            if (nw >= 2 && ozaki_sme_run_team(nw, trtri_laswp_and_copy_worker, &ctx) == 0) {
                return;
            }
        }
        const size_t chunk = 16u;
        const size_t nchunks = (static_cast<size_t>(cols) + chunk - 1u) / chunk;
        ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
            const int c0 = static_cast<int>(ch * chunk);
            const int c1 = std::min(c0 + static_cast<int>(chunk), cols);
            trtri_laswp_and_copy_range(
                c0, c1, k, rows, A_cols_base, lda_sz, ipiv, A12_tmp, ldtmp_sz);
        });
        return;
    }
    trtri_laswp_and_copy_range(0, cols, k, rows, A_cols_base, lda_sz, ipiv, A12_tmp, ldtmp_sz);
}

/* ============================================================================
 * Backend Dispatch Wrappers (Panel & CPU Trailing)
 * ============================================================================ */

static int panel_getrf(int backend, int m, int n, double *A, int lda, int *ipiv) {
    if (backend == OZAKI_BACKEND_CPU_SME_NEON) {
        return ozaki_sme_neon_getrf_panel(m, n, A, lda, ipiv);
    }
    if (backend == OZAKI_BACKEND_OPENBLAS) {
        return ozaki_openblas_getrf_panel(m, n, A, lda, ipiv);
    }
    if (backend == OZAKI_BACKEND_ACCELERATE) {
        return ozaki_accel_getrf_panel(m, n, A, lda, ipiv);
    }
    return ozaki_cpu_neon_getrf_panel(m, n, A, lda, ipiv);
}

static int panel_getrf_dispatch(
    int backend, int m, int n, double *A, int lda, int *ipiv,
    bool use_fp32_panel, int fp32_min_m = 64) {
    if (use_fp32_panel && m >= fp32_min_m && n >= 32) {
        g_fp32_panel_attempted.fetch_add(1, std::memory_order_relaxed);
        const int rc = ozaki_sme_neon_dgetrf_panel_fp32_guarded(m, n, A, lda, ipiv);
        if (rc == 0) {
            g_fp32_panel_accepted.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
        g_fp32_panel_rejected.fetch_add(1, std::memory_order_relaxed);
    }
    return panel_getrf(backend, m, n, A, lda, ipiv);
}

static int panel_laswp(int backend, int n, double *A, int lda, int k1, int k2, const int *ipiv) {
    if (backend == OZAKI_BACKEND_CPU_SME_NEON) {
        return ozaki_sme_neon_laswp(n, A, lda, k1, k2, ipiv);
    }
    /* Override Apple Accelerate's single-threaded dlaswp$NEWLAPACK and OpenBLAS
     * dlaswp_ (which degrades subsequent OpenBLAS panel/TRSM calls during GPU
     * overlap on Apple Silicon) with GCD-parallel ozaki_cpu_neon_laswp(). */
    return ozaki_cpu_neon_laswp(n, A, lda, k1, k2, ipiv);
}

static int panel_trsm_left_lower_unit(
    int backend, int m, int n, const double *L, int ldl, double *B, int ldb) {
    if (backend == OZAKI_BACKEND_CPU_SME_NEON) {
        return ozaki_sme_neon_trsm_left_lower_unit(m, n, L, ldl, B, ldb);
    }
    if (backend == OZAKI_BACKEND_OPENBLAS) {
        return ozaki_openblas_trsm_left_lower_unit(m, n, L, ldl, B, ldb);
    }
    if (backend == OZAKI_BACKEND_ACCELERATE) {
        return ozaki_accel_trsm_left_lower_unit(m, n, L, ldl, B, ldb);
    }
    return ozaki_cpu_neon_trsm_left_lower_unit(m, n, L, ldl, B, ldb);
}

static int panel_trsm_left_upper(
    int backend, int m, int n, const double *U, int ldu, double *B, int ldb) {
    if (backend == OZAKI_BACKEND_CPU_SME_NEON) {
        return ozaki_sme_neon_trsm_left_upper(m, n, U, ldu, B, ldb);
    }
    if (backend == OZAKI_BACKEND_OPENBLAS) {
        return ozaki_openblas_trsm_left_upper(m, n, U, ldu, B, ldb);
    }
    if (backend == OZAKI_BACKEND_ACCELERATE) {
        return ozaki_accel_trsm_left_upper(m, n, U, ldu, B, ldb);
    }
    return ozaki_cpu_neon_trsm_left_upper(m, n, U, ldu, B, ldb);
}

static int panel_potrf_lower(int backend, int n, double *A, int lda) {
    if (backend == OZAKI_BACKEND_CPU_SME_NEON) {
        return ozaki_sme_neon_potrf_lower(n, A, lda);
    }
    if (backend == OZAKI_BACKEND_OPENBLAS) {
        return ozaki_openblas_potrf_lower(n, A, lda);
    }
    if (backend == OZAKI_BACKEND_ACCELERATE) {
        return ozaki_accel_potrf_lower(n, A, lda);
    }
    return ozaki_cpu_neon_potrf_lower(n, A, lda);
}

static int panel_potrf_lower_dispatch(
    int backend, int n, double *A, int lda, bool use_fp32_panel) {
    if (use_fp32_panel && n >= 64) {
        g_fp32_panel_attempted.fetch_add(1, std::memory_order_relaxed);
        const int rc = ozaki_sme_neon_dpotrf_panel_fp32_guarded(n, A, lda);
        if (rc == 0) {
            g_fp32_panel_accepted.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
        g_fp32_panel_rejected.fetch_add(1, std::memory_order_relaxed);
    }
    return panel_potrf_lower(backend, n, A, lda);
}

static int panel_trsm_right_lower_trans(
    int backend, int m, int n, const double *L, int ldl, double *B, int ldb) {
    if (backend == OZAKI_BACKEND_CPU_SME_NEON) {
        return ozaki_sme_neon_trsm_right_lower_trans(m, n, L, ldl, B, ldb);
    }
    if (backend == OZAKI_BACKEND_OPENBLAS) {
        return ozaki_openblas_trsm_right_lower_trans(m, n, L, ldl, B, ldb);
    }
    if (backend == OZAKI_BACKEND_ACCELERATE) {
        return ozaki_accel_trsm_right_lower_trans(m, n, L, ldl, B, ldb);
    }
    return ozaki_cpu_neon_trsm_right_lower_trans(m, n, L, ldl, B, ldb);
}

static int panel_trsm_left_lower_notrans(
    int backend, int m, int n, const double *L, int ldl, double *B, int ldb) {
    if (backend == OZAKI_BACKEND_CPU_SME_NEON) {
        return ozaki_sme_neon_trsm_left_lower_notrans(m, n, L, ldl, B, ldb);
    }
    if (backend == OZAKI_BACKEND_OPENBLAS) {
        return ozaki_openblas_trsm_left_lower_notrans(m, n, L, ldl, B, ldb);
    }
    if (backend == OZAKI_BACKEND_ACCELERATE) {
        return ozaki_accel_trsm_left_lower_notrans(m, n, L, ldl, B, ldb);
    }
    return ozaki_cpu_neon_trsm_left_lower_notrans(m, n, L, ldl, B, ldb);
}

static int panel_trsm_left_lower_trans(
    int backend, int m, int n, const double *L, int ldl, double *B, int ldb) {
    if (backend == OZAKI_BACKEND_CPU_SME_NEON) {
        return ozaki_sme_neon_trsm_left_lower_trans(m, n, L, ldl, B, ldb);
    }
    if (backend == OZAKI_BACKEND_OPENBLAS) {
        return ozaki_openblas_trsm_left_lower_trans(m, n, L, ldl, B, ldb);
    }
    if (backend == OZAKI_BACKEND_ACCELERATE) {
        return ozaki_accel_trsm_left_lower_trans(m, n, L, ldl, B, ldb);
    }
    return ozaki_cpu_neon_trsm_left_lower_trans(m, n, L, ldl, B, ldb);
}

static int panel_syrk_lower(
    int backend, int n, int k,
    double alpha, const double *A, int lda,
    double beta, double *C, int ldc) {
    if (backend == OZAKI_BACKEND_CPU_SME_NEON) {
        return ozaki_sme_neon_syrk_lower(n, k, alpha, A, lda, beta, C, ldc);
    }
    if (backend == OZAKI_BACKEND_OPENBLAS) {
        return ozaki_openblas_syrk_lower(n, k, alpha, A, lda, beta, C, ldc);
    }
    if (backend == OZAKI_BACKEND_ACCELERATE) {
        return ozaki_accel_syrk_lower(n, k, alpha, A, lda, beta, C, ldc);
    }
    return ozaki_cpu_neon_syrk_lower(n, k, alpha, A, lda, beta, C, ldc);
}

static int cpu_trailing_dgemm(
    int trailing_backend,
    int fallback_backend,
    ozaki_transpose_t trans_a,
    ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc) {
    const int eff = (trailing_backend == OZAKI_BACKEND_METAL)
        ? fallback_backend : trailing_backend;
    switch (eff) {
        case OZAKI_BACKEND_ACCELERATE:
            return ozaki_cpu_accelerate_dgemm(
                OZAKI_CPU_COL_MAJOR, static_cast<int>(trans_a), static_cast<int>(trans_b),
                M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        case OZAKI_BACKEND_OPENBLAS:
            return ozaki_cpu_openblas_dgemm(
                OZAKI_CPU_COL_MAJOR, static_cast<int>(trans_a), static_cast<int>(trans_b),
                M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        case OZAKI_BACKEND_CPU_SME_NEON:
            return ozaki_cpu_sme_neon_dgemm(
                OZAKI_CPU_COL_MAJOR, static_cast<int>(trans_a), static_cast<int>(trans_b),
                M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        case OZAKI_BACKEND_CPU_NEON:
        default:
            return ozaki_cpu_neon_dgemm(
                OZAKI_CPU_COL_MAJOR, static_cast<int>(trans_a), static_cast<int>(trans_b),
                M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
}

/* ============================================================================
 * Recursive Lower-Triangle Partition for Cholesky BLOCKED_SYRK
 * ============================================================================ */

struct DiagTile {
    int off;
    int size;
};

struct OffDiagRect {
    int row_off;
    int col_off;
    int mr;
    int nc;
};

static void collect_lower_partition(
    int off, int size, int leaf,
    std::vector<DiagTile> &diags,
    std::vector<OffDiagRect> &rects) {
    if (size <= 0) return;
    if (size <= leaf) {
        diags.push_back({off, size});
        return;
    }
    int mid = size / 2;
    if (size >= 64) {
        const int aligned = (mid / 32) * 32;
        if (aligned > 0 && aligned < size) {
            mid = aligned;
        }
    }
    /* Disjoint cover of lower triangle of [off, off+size) x [off, off+size):
     *   - Strictly-lower off-diagonal rectangle [off+mid, off+size) x [off, off+mid)
     *   - Top-left lower triangle [off, off+mid)
     *   - Bottom-right lower triangle [off+mid, off+size) */
    rects.push_back({off + mid, off, size - mid, mid});
    collect_lower_partition(off, mid, leaf, diags, rects);
    collect_lower_partition(off + mid, size - mid, leaf, diags, rects);
}

static inline bool range_all_finite_fast(const double *p, int len) {
#if defined(__APPLE__) && defined(__aarch64__)
    const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    uint64x2_t bad = vdupq_n_u64(0ULL);
    int i = 0;
    for (; i + 7 < len; i += 8) {
        const uint64x2_t v0 = vreinterpretq_u64_f64(vld1q_f64(p + i));
        const uint64x2_t v1 = vreinterpretq_u64_f64(vld1q_f64(p + i + 2));
        const uint64x2_t v2 = vreinterpretq_u64_f64(vld1q_f64(p + i + 4));
        const uint64x2_t v3 = vreinterpretq_u64_f64(vld1q_f64(p + i + 6));
        const uint64x2_t m0 = vceqq_u64(vandq_u64(v0, exp_mask), exp_mask);
        const uint64x2_t m1 = vceqq_u64(vandq_u64(v1, exp_mask), exp_mask);
        const uint64x2_t m2 = vceqq_u64(vandq_u64(v2, exp_mask), exp_mask);
        const uint64x2_t m3 = vceqq_u64(vandq_u64(v3, exp_mask), exp_mask);
        bad = vorrq_u64(bad, vorrq_u64(vorrq_u64(m0, m1), vorrq_u64(m2, m3)));
    }
    for (; i + 1 < len; i += 2) {
        const uint64x2_t v0 = vreinterpretq_u64_f64(vld1q_f64(p + i));
        bad = vorrq_u64(bad, vceqq_u64(vandq_u64(v0, exp_mask), exp_mask));
    }
    if ((vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1)) != 0ULL) {
        return false;
    }
    if (i < len && !std::isfinite(p[i])) {
        return false;
    }
    return true;
#else
    for (int i = 0; i < len; ++i) {
        if (!std::isfinite(p[i])) {
            return false;
        }
    }
    return true;
#endif
}

static bool all_finite_colmajor_square(int N, const double *A, int lda) {
    const size_t lda_sz = static_cast<size_t>(lda);
    if (N < 512) {
        for (int j = 0; j < N; ++j) {
            if (!range_all_finite_fast(A + static_cast<size_t>(j) * lda_sz, N)) {
                return false;
            }
        }
        return true;
    }
    std::atomic<bool> ok{true};
    std::atomic<bool> *ok_ptr = &ok;
    const int chunk = 32;
    const size_t nchunks = static_cast<size_t>((N + chunk - 1) / chunk);
    ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
        if (!ok_ptr->load(std::memory_order_relaxed)) return;
        const int j0 = static_cast<int>(ch) * chunk;
        const int j1 = std::min(j0 + chunk, N);
        for (int j = j0; j < j1; ++j) {
            if (!range_all_finite_fast(A + static_cast<size_t>(j) * lda_sz, N)) {
                ok_ptr->store(false, std::memory_order_relaxed);
                return;
            }
        }
    });
    return ok.load(std::memory_order_relaxed);
}

/*
 * Pre-flight non-finite check for Cholesky when METAL trailing is requested:
 * - Strict lower off-diagonal (i > j): any NaN or +-Inf is rejected (-1, A untouched).
 * - Diagonal (i == j):
 *   * NaN or <= 0.0 (including -Inf) are allowed past pre-flight so LAPACK returns
 *     exact 1-based info > 0 via !(diag > 0.0).
 *   * +Inf (the only non-finite value with diag > 0.0) is rejected (-1, A untouched).
 */
static bool chol_preflight_metal_ok(int N, const double *A, int lda) {
    const size_t lda_sz = static_cast<size_t>(lda);
    if (N < 512) {
        for (int j = 0; j < N; ++j) {
            const double *col = A + static_cast<size_t>(j) * lda_sz;
            const double d = col[j];
            if (!std::isfinite(d) && (d > 0.0)) {
                return false;
            }
            if (!range_all_finite_fast(col + j + 1, N - j - 1)) {
                return false;
            }
        }
        return true;
    }
    /* Block-cyclic 32-column stripes balance triangular row lengths evenly across cores. */
    std::atomic<bool> ok{true};
    std::atomic<bool> *ok_ptr = &ok;
    const int stripe = 32;
    const int nstripes = (N + stripe - 1) / stripe;
    const size_t ntasks = static_cast<size_t>(std::min(16, nstripes));
    ozaki_cpu_dispatch_apply(ntasks, ^(size_t t) {
        const int step = static_cast<int>(ntasks) * stripe;
        for (int j0 = static_cast<int>(t) * stripe; j0 < N; j0 += step) {
            if (!ok_ptr->load(std::memory_order_relaxed)) return;
            const int j1 = std::min(j0 + stripe, N);
            for (int j = j0; j < j1; ++j) {
                const double *col = A + static_cast<size_t>(j) * lda_sz;
                const double d = col[j];
                if (!std::isfinite(d) && (d > 0.0)) {
                    ok_ptr->store(false, std::memory_order_relaxed);
                    return;
                }
                if (!range_all_finite_fast(col + j + 1, N - j - 1)) {
                    ok_ptr->store(false, std::memory_order_relaxed);
                    return;
                }
            }
        }
    });
    return ok.load(std::memory_order_relaxed);
}

static bool diag_all_finite(int base, int m_rem, const double *A, int lda) {
    const size_t lda_sz = static_cast<size_t>(lda);
    for (int d = 0; d < m_rem; ++d) {
        const size_t idx = static_cast<size_t>(base + d);
        if (!std::isfinite(A[idx + idx * lda_sz])) {
            return false;
        }
    }
    return true;
}

static bool colmajor_rect_all_finite(int rows, int cols, const double *A, int lda) {
    const size_t lda_sz = static_cast<size_t>(lda);
    for (int j = 0; j < cols; ++j) {
        const double *col = A + static_cast<size_t>(j) * lda_sz;
        for (int i = 0; i < rows; ++i) {
            if (!std::isfinite(col[i])) {
                return false;
            }
        }
    }
    return true;
}

struct CholPanelResult {
    int info;
    uint64_t start_ns;
    uint64_t end_ns;
    double potrf_ms;
    double trsm_ms;
};

static CholPanelResult factor_chol_panel(
    int backend, int N, int k, int jb, double *A, int ld, bool use_fp32_panel = false) {
    double *diag = A + static_cast<size_t>(k) * (static_cast<size_t>(ld) + 1);
    const uint64_t start = ozaki_mtl_now_ns();
    const int sub_info = panel_potrf_lower_dispatch(backend, jb, diag, ld, use_fp32_panel);
    const uint64_t potrf_end = ozaki_mtl_now_ns();
    CholPanelResult result = {
        sub_info > 0 ? k + sub_info : (sub_info < 0 ? -1 : 0),
        start, potrf_end, ozaki_mtl_ns_to_ms(potrf_end - start), 0.0
    };
    const int m_rem = N - k - jb;
    if (sub_info == 0 && m_rem > 0) {
        const uint64_t trsm_start = ozaki_mtl_now_ns();
        if (panel_trsm_right_lower_trans(backend, m_rem, jb, diag, ld, diag + jb, ld) != 0) {
            result.info = -1;
        }
        result.end_ns = ozaki_mtl_now_ns();
        result.trsm_ms = ozaki_mtl_ns_to_ms(result.end_ns - trsm_start);
    }
    return result;
}

struct CholLowerUpdate {
    int rc;
    uint64_t gpu_start_ns;
    uint64_t gpu_end_ns;
};

static bool async_job_ran_on_gpu(
    const ozaki_metal_gemm_options_t &gemm_opts,
    const ozaki_metal_gemm_info_t &wait_info) {
    /*
     * ozaki_metal_async_gemm_submit executes synchronously (finishing BEFORE
     * submit() returns, with job->cb == nil) for non-METAL backends, DF32 CPU
     * CRT, non-FULL_MATRIX schedules, TIMELINE_STAGES, and degenerate/AUTO
     * fallbacks. Only FULL_MATRIX + GPU CRT on METAL actually overlaps GPU
     * execution with concurrent host CPU work.
     */
    return (wait_info.actual_backend == OZAKI_BACKEND_METAL) &&
           (wait_info.profile.actual_crt_backend == OZAKI_METAL_GPU) &&
           (wait_info.profile.actual_crt_mode != OZAKI_CRT_DF32) &&
           (gemm_opts.schedule == OZAKI_METAL_FULL_MATRIX) &&
           (gemm_opts.collect_timeline != OZAKI_METAL_TIMELINE_STAGES);
}

static double compute_async_overlap_ms(
    bool ran_async_gpu,
    const ozaki_metal_gemm_info_t &wait_info,
    uint64_t t_gpu_submit,
    uint64_t t_cpu_start,
    uint64_t t_cpu_end,
    uint64_t t_gpu_wait_end) {
    if (!ran_async_gpu || t_cpu_end <= t_cpu_start) {
        return 0.0;
    }
    const auto &profile = wait_info.profile;
    const auto *evt = profile.events;
    if (evt && std::min(profile.event_count, profile.event_capacity) > 0 &&
        profile.gpu_timeline_comparable &&
        evt->source == OZAKI_METAL_TIME_GPU_COMMAND_BUFFER &&
        evt->end_ms > evt->start_ms) {
        /* evt->start_ms/end_ms are relative to job->start_ns in CLOCK_UPTIME_RAW;
         * wait_info.profile.native_total_ms spans [job->start_ns, done_ns]. */
        const double total_ms = wait_info.profile.native_total_ms;
        const double cpu_s_ms = total_ms - ozaki_mtl_ns_to_ms(t_gpu_wait_end - t_cpu_start);
        const double cpu_e_ms = total_ms - ozaki_mtl_ns_to_ms(t_gpu_wait_end - t_cpu_end);
        const double ov_s = std::max(cpu_s_ms, evt->start_ms);
        const double ov_e = std::min(cpu_e_ms, evt->end_ms);
        return (ov_e > ov_s) ? (ov_e - ov_s) : 0.0;
    }
    const uint64_t ov_start = std::max(t_cpu_start, t_gpu_submit);
    const uint64_t ov_end   = std::min(t_cpu_end, t_gpu_wait_end);
    return (ov_end > ov_start) ? ozaki_mtl_ns_to_ms(ov_end - ov_start) : 0.0;
}

static int resolve_actual_trailing_backend(
    int requested_trailing, int panel_backend, int gpu_calls, int cpu_calls) {
    if (gpu_calls > 0) return OZAKI_BACKEND_METAL;
    if (cpu_calls > 0) {
        return (requested_trailing == OZAKI_BACKEND_METAL)
            ? panel_backend : requested_trailing;
    }
    return requested_trailing;
}

} /* anonymous namespace */

/* ============================================================================
 * Public C API
 * ============================================================================ */

void ozaki_solver_options_init(ozaki_solver_options_t *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->nb                = kDefaultSolverNb;
    opts->s                 = 16;
    opts->scale_mode        = OZAKI_SCALE_FAST;
    opts->crt_mode          = OZAKI_CRT_LIMB16;
    opts->panel_backend     = OZAKI_BACKEND_AUTO; /* 0 => solver CPU override or Option A */
    opts->trailing_backend  = OZAKI_BACKEND_METAL;
    opts->lookahead         = 1;
    opts->chol_mode         = OZAKI_CHOL_GPU_DSYRK;
    opts->syrk_leaf         = 0;
    opts->gpu_min_trailing  = kDefaultGpuMinTrailing;
    opts->tile_swizzle_log2 = 0;
}

static int dgetrf_impl(
    ozaki_metal_ctx_t *ctx, int N, double *A, int lda, int *ipiv,
    const ozaki_solver_options_t *opts, ozaki_solver_profile_t *out_profile,
    bool entry_known_finite, bool allow_trtri = true, bool allow_fp32_panel = false) {
    const uint64_t t_total_start = ozaki_mtl_now_ns();
    if (out_profile) {
        memset(out_profile, 0, sizeof(*out_profile));
    }

    if (N < 0 || lda < ((N > 0) ? N : 1)) {
        return -1;
    }

    ResolvedSolverOptions ro = {};
    if (!resolve_solver_options(ctx, N, false, opts, ro)) {
        return -1;
    }
    bool want_metal = (ro.trailing_backend == OZAKI_BACKEND_METAL);
    if (want_metal && !ctx) {
        return -1;
    }
    const bool is_apple10 = (ctx != nullptr && ozaki_metal_supports_apple10(ctx) != 0);

    if (N == 0) {
        if (out_profile) {
            out_profile->total_ms                = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total_start);
            out_profile->effective_nb            = 0;
            out_profile->actual_panel_backend    = ro.panel_backend;
            out_profile->actual_trailing_backend = ro.trailing_backend;
            out_profile->nocopy_active           = 0;
        }
        return 0;
    }

    if (!A || !ipiv) {
        return -1;
    }

    if (want_metal && !entry_known_finite && !all_finite_colmajor_square(N, A, lda)) {
        if (ro.trailing_was_auto) {
            ro.trailing_backend = ro.panel_backend;
            want_metal = false;
        } else {
            return -1;
        }
    }

    ozaki_solver_profile_t prof = {};
    prof.effective_nb         = std::min(ro.nb, N);
    prof.actual_panel_backend = ro.panel_backend;

    const ozaki_metal_gemm_options_t gemm_opts = make_metal_gemm_options(ro);
    const bool reuse_l21 = ro.scale_mode == OZAKI_SCALE_FAST && ro.crt_mode == OZAKI_CRT_LIMB16 &&
        l21_reuse_enabled(lu_l21_reuse_by_default(is_apple10, N));
    bool defer_left_laswp = true;
    bool early_left_laswp = lu_early_left_laswp_by_default(is_apple10, N);
    /* Column-first CPU GCD LASWP + deferred left swaps is ~2x faster than 2D GPU
     * LASWP on Apple Silicon unified memory (M5 Pro 16K: 84 ms vs 166 ms). */
    bool use_gpu_right_laswp = false;
#ifdef OZAKI_PHASE56_ABLATIONS
    const char *late_left_laswp_env = std::getenv("OZAKI_BENCH_LU_LATE_LEFT_LASWP");
    if (late_left_laswp_env) {
        if (std::strcmp(late_left_laswp_env, "0") == 0) {
            defer_left_laswp = false;
            early_left_laswp = true;
        } else if (std::strcmp(late_left_laswp_env, "1") == 0) {
            defer_left_laswp = false;
            early_left_laswp = false;
        }
    }
    const char *gpu_right_laswp_env = std::getenv("OZAKI_BENCH_LU_GPU_LASWP");
    if (gpu_right_laswp_env && std::strcmp(gpu_right_laswp_env, "1") == 0) {
        use_gpu_right_laswp = true;
    }
#endif
    const bool gpu_may_run =
        (N > ro.nb) &&
        trailing_block_uses_gpu(want_metal, is_apple10, ro, N - ro.nb, N - ro.nb, ro.nb, false);

    int info = 0;
    int err_rc = 0;

    @autoreleasepool {
        /* Destruction order: async_guard (1st) -> trtri_scratch (2nd) -> arena (3rd). */
        SolverArena arena;
        TrtriScratch trtri_scratch;
        AsyncJobGuard async_guard;

        const int arena_rc = arena.init(ctx, want_metal, gpu_may_run, false, N, A, lda);
        if (arena_rc != 0) {
            return arena_rc;
        }
        prof.nocopy_active = arena.nocopy_active;
        auto *lookahead_worker = gpu_may_run && ro.lookahead ? ozaki_metal_solver_worker(ctx) : nullptr;

        double *A_work = arena.work_ptr;
        const int work_ld = arena.work_ld;
        const size_t ld_sz = static_cast<size_t>(work_ld);
        id<MTLBuffer> work_buf = arena.work_buf;

        /* Finished left panels [p0, p1) whose subsequent pivots ipiv[next_pivot..N-1]
         * are caught up on [0, k) behind large GPU A_right updates (0ms exposed) and
         * drained in one single L1D-hot column-first GCD pass at the end. */
        struct DeferredLeftPanel {
            int p0;
            int p1;
            int next_pivot;
        };
        struct DeferredLeftChunk {
            int c0;
            int c1;
            int k1;
            int k2;
        };
        struct DeferredSwapJob {
            double *A_work;
            size_t ld_sz;
            const int *act_i;
            const int *act_p;
            const DeferredLeftChunk *chunks;
            int nchunks;
            std::atomic<int> cursor{0};
        };
        const auto run_deferred_swap_chunk = [](
            double *A_work, size_t ld_sz, const int *act_i, const int *act_p,
            const DeferredLeftChunk &ch) {
            const int s0 = ch.k1;
            const int s1 = ch.k2;
            if (s0 >= s1) return;
            int c = ch.c0;
            /* 4-column lockstep swap with 4-ahead software prefetch: 4x MLP on random DRAM pivots! */
            for (; c + 3 < ch.c1; c += 4) {
                double *c0 = A_work + static_cast<size_t>(c + 0) * ld_sz;
                double *c1 = A_work + static_cast<size_t>(c + 1) * ld_sz;
                double *c2 = A_work + static_cast<size_t>(c + 2) * ld_sz;
                double *c3 = A_work + static_cast<size_t>(c + 3) * ld_sz;
                for (int s = s0; s < s1; ++s) {
                    if (s + 4 < s1) {
                        const int pf = act_p[s + 4];
                        __builtin_prefetch(c0 + pf, 1, 0);
                        __builtin_prefetch(c1 + pf, 1, 0);
                        __builtin_prefetch(c2 + pf, 1, 0);
                        __builtin_prefetch(c3 + pf, 1, 0);
                    }
                    const int i = act_i[s];
                    const int p = act_p[s];
                    double t0 = c0[i]; c0[i] = c0[p]; c0[p] = t0;
                    double t1 = c1[i]; c1[i] = c1[p]; c1[p] = t1;
                    double t2 = c2[i]; c2[i] = c2[p]; c2[p] = t2;
                    double t3 = c3[i]; c3[i] = c3[p]; c3[p] = t3;
                }
            }
            for (; c < ch.c1; ++c) {
                double *col = A_work + static_cast<size_t>(c) * ld_sz;
                for (int s = s0; s < s1; ++s) {
                    if (s + 4 < s1) {
                        __builtin_prefetch(col + act_p[s + 4], 1, 0);
                    }
                    const int i = act_i[s];
                    const int p = act_p[s];
                    const double tmp = col[i];
                    col[i] = col[p];
                    col[p] = tmp;
                }
            }
        };
        const auto run_deferred_swap_worker = [](int /*tid*/, int /*nthreads*/, void *opaque) {
            DeferredSwapJob *job = static_cast<DeferredSwapJob *>(opaque);
            const size_t ld_sz = job->ld_sz;
            const int *act_i = job->act_i;
            const int *act_p = job->act_p;
            for (;;) {
                const int idx = job->cursor.fetch_add(1, std::memory_order_relaxed);
                if (idx >= job->nchunks) break;
                const DeferredLeftChunk ch = job->chunks[idx];
                const int s0 = ch.k1;
                const int s1 = ch.k2;
                if (s0 >= s1) continue;
                int c = ch.c0;
                for (; c + 3 < ch.c1; c += 4) {
                    double *c0 = job->A_work + static_cast<size_t>(c + 0) * ld_sz;
                    double *c1 = job->A_work + static_cast<size_t>(c + 1) * ld_sz;
                    double *c2 = job->A_work + static_cast<size_t>(c + 2) * ld_sz;
                    double *c3 = job->A_work + static_cast<size_t>(c + 3) * ld_sz;
                    for (int s = s0; s < s1; ++s) {
                        if (s + 4 < s1) {
                            const int pf = act_p[s + 4];
                            __builtin_prefetch(c0 + pf, 1, 0);
                            __builtin_prefetch(c1 + pf, 1, 0);
                            __builtin_prefetch(c2 + pf, 1, 0);
                            __builtin_prefetch(c3 + pf, 1, 0);
                        }
                        const int i = act_i[s];
                        const int p = act_p[s];
                        double t0 = c0[i]; c0[i] = c0[p]; c0[p] = t0;
                        double t1 = c1[i]; c1[i] = c1[p]; c1[p] = t1;
                        double t2 = c2[i]; c2[i] = c2[p]; c2[p] = t2;
                        double t3 = c3[i]; c3[i] = c3[p]; c3[p] = t3;
                    }
                }
                for (; c < ch.c1; ++c) {
                    double *col = job->A_work + static_cast<size_t>(c) * ld_sz;
                    for (int s = s0; s < s1; ++s) {
                        if (s + 4 < s1) {
                            __builtin_prefetch(col + act_p[s + 4], 1, 0);
                        }
                        const int i = act_i[s];
                        const int p = act_p[s];
                        const double tmp = col[i];
                        col[i] = col[p];
                        col[p] = tmp;
                    }
                }
            }
        };
        std::vector<DeferredLeftPanel> deferred_left_panels;
        const auto catchup_left_panels = [&](int col_limit, int pivot_target) {
            std::vector<DeferredLeftChunk> chunks;
            std::vector<int> act_i;
            std::vector<int> act_p;
            uint64_t total_ops = 0;
            bool built_chunks = true;
            try {
                int min_k1 = pivot_target;
                for (const auto &seg : deferred_left_panels) {
                    if (seg.p1 > col_limit || seg.next_pivot >= pivot_target) continue;
                    if (seg.next_pivot < min_k1) min_k1 = seg.next_pivot;
                }
                if (min_k1 < pivot_target) {
                    const int span = pivot_target - min_k1;
                    std::vector<int> pos_map(static_cast<size_t>(span) + 1u);
                    act_i.reserve(static_cast<size_t>(span));
                    act_p.reserve(static_cast<size_t>(span));
                    for (int k = 0; k < span; ++k) {
                        pos_map[static_cast<size_t>(k)] = static_cast<int>(act_i.size());
                        const int row = min_k1 + k;
                        const int piv = ipiv[row];
                        if (piv != row) {
                            act_i.push_back(row);
                            act_p.push_back(piv);
                        }
                    }
                    pos_map[static_cast<size_t>(span)] = static_cast<int>(act_i.size());
                    for (const auto &seg : deferred_left_panels) {
                        if (seg.p1 > col_limit || seg.next_pivot >= pivot_target) continue;
                        const int s0 = pos_map[static_cast<size_t>(seg.next_pivot - min_k1)];
                        const int s1 = pos_map[static_cast<size_t>(span)];
                        if (s0 >= s1) continue;
                        total_ops += static_cast<uint64_t>(seg.p1 - seg.p0) *
                                     static_cast<uint64_t>(s1 - s0);
                        for (int c0 = seg.p0; c0 < seg.p1; c0 += 16) {
                            chunks.push_back({c0, std::min(c0 + 16, seg.p1), s0, s1});
                        }
                    }
                }
            } catch (...) {
                built_chunks = false;
            }
            if (built_chunks) {
                if (chunks.empty()) {
                    for (auto &seg : deferred_left_panels) {
                        if (seg.p1 <= col_limit && seg.next_pivot < pivot_target) {
                            seg.next_pivot = pivot_target;
                        }
                    }
                    return;
                }
                const int *ai_ptr = act_i.data();
                const int *ap_ptr = act_p.data();
                if (total_ops >= 65536ULL && chunks.size() >= 2u) {
                    int nworkers = 0;
                    if (ozaki_cpu_sme_neon_available()) {
                        int sme = 0, neon = 0;
                        ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
                        nworkers = ozaki_cpu_limit_threads(std::min(18, sme + neon));
                    }
                    DeferredSwapJob job;
                    job.A_work = A_work;
                    job.ld_sz = ld_sz;
                    job.act_i = ai_ptr;
                    job.act_p = ap_ptr;
                    job.chunks = chunks.data();
                    job.nchunks = static_cast<int>(chunks.size());
                    job.cursor.store(0, std::memory_order_relaxed);
                    if (nworkers >= 2 &&
                        ozaki_sme_run_team(nworkers, run_deferred_swap_worker, &job) == 0) {
                        /* Dynamic in-place 4-col compacted swap on persistent 18-core SME pool */
                    } else {
                        const DeferredLeftChunk *chunk_ptr = chunks.data();
                        ozaki_cpu_dispatch_apply(chunks.size(), ^(size_t idx) {
                            run_deferred_swap_chunk(A_work, ld_sz, ai_ptr, ap_ptr, chunk_ptr[idx]);
                        });
                    }
                } else {
                    for (const auto &ch : chunks) {
                        run_deferred_swap_chunk(A_work, ld_sz, ai_ptr, ap_ptr, ch);
                    }
                }
                for (auto &seg : deferred_left_panels) {
                    if (seg.p1 <= col_limit && seg.next_pivot < pivot_target) {
                        seg.next_pivot = pivot_target;
                    }
                }
                return;
            }
            for (auto &seg : deferred_left_panels) {
                if (seg.p1 > col_limit || seg.next_pivot >= pivot_target) continue;
                for (int c = seg.p0; c < seg.p1; ++c) {
                    double *col = A_work + static_cast<size_t>(c) * ld_sz;
                    for (int i = seg.next_pivot; i < pivot_target; ++i) {
                        const int piv = ipiv[i];
                        if (piv != i) {
                            const double tmp = col[i];
                            col[i] = col[piv];
                            col[piv] = tmp;
                        }
                    }
                }
                seg.next_pivot = pivot_target;
            }
        };
        bool panel_already_factored = false;
        /* Entry preflight verified all of A is finite; stays true across steps
         * until any GPU CRT reports non-finite output or any CPU fallback runs. */
        bool trailing_c_known_finite = true;
        const char *env_gpu_u12 = std::getenv("OZAKI_LU_GPU_U12");
        /* 0=off (s>=13 FP64 LU), 1=1:1 split (fallback when TRTRI disabled for s<=12), 2=3:1 */
        int gpu_u12_mode = (ro.s <= 12) ? 1 : 0;
        if (env_gpu_u12 && env_gpu_u12[0] != '\0') {
            if (std::strcmp(env_gpu_u12, "0") == 0) gpu_u12_mode = 0;
            else if (std::strcmp(env_gpu_u12, "1") == 0) gpu_u12_mode = 1;
            else if (std::strcmp(env_gpu_u12, "2") == 0) gpu_u12_mode = 2;
        }
        const int env_gpu_u12_min_n = solver_parse_pos_env_nb("OZAKI_LU_GPU_U12_MIN_N");
        const int gpu_u12_min_n = (env_gpu_u12_min_n > 0) ? env_gpu_u12_min_n : 4096;
        const int gpu_u12_min_jb = (env_gpu_u12_min_n > 0) ? 128 : 768;

        /* Guarded TRTRI + GPU DGEMM for U12_right:
         * - Default auto: ON for low-s Ozaki-II IR (s <= 12), OFF for direct FP64 LU (s >= 13).
         * - Always disabled when allow_trtri == false (e.g. IR s_fallback=16 refactorization).
         * - Exact scale-invariant infinity-norm guard ||L11||_inf * ||W||_inf <= cond_limit:
         *   * For s <= 12 (IR): default 1e6 (overridable via OZAKI_TRTRI_COND_LIMIT). Note that
         *     dense random GEPP panels of width nb=512..1536 have max|W_ij| ~= 2.3 yet
         *     ||L11||_inf * ||W||_inf ~= 0.1*nb^2 (2.2e4..3.0e5) due to the L1 row-sum factor,
         *     while Wilkinson / genuinely ill-conditioned panels explode >> 1e6.
         *   * For s >= 13 (direct opt-in): ultra-strict default 100.0 (OZAKI_LU_TRTRI_COND). */
        const int lu_trtri_mode = solver_parse_trtri_mode_env("OZAKI_LU_TRTRI");
        const bool lu_trtri_enabled = allow_trtri &&
            ((lu_trtri_mode == 1) || (lu_trtri_mode < 0 && ro.s <= 12));
        /* Power-of-2 scaled guarded FP32 panel LU:
         * - Default auto: ON for low-s DGESV_IR (allow_fp32_panel && s <= 9) so medium-s
         *   Ozaki-II (s = 10..14) preserves full FP64 panel precision.
         * - Explicit OZAKI_LU_FP32_PANEL=1 forces ON for any IR s <= 12 (A/B knob).
         * - Strictly disabled on direct dgetrf (allow_fp32_panel == false), s >= 13, and
         *   DGESV_IR s_fallback=16 (allow_fp32_panel == false && s > 12). */
        const int lu_fp32_panel_mode = solver_parse_trtri_mode_env("OZAKI_LU_FP32_PANEL");
        const bool lu_fp32_panel_enabled = allow_fp32_panel && (ro.s <= 12) &&
            ((lu_fp32_panel_mode == 1) || (lu_fp32_panel_mode < 0 && ro.s <= 9));
        const int env_lu_fp32_min_m = solver_parse_pos_env_dim("OZAKI_LU_FP32_MIN_M");
        const int lu_fp32_min_m = (env_lu_fp32_min_m > 0) ? env_lu_fp32_min_m : 64;
        const double lu_trtri_cond = (ro.s <= 12)
            ? solver_parse_pos_env_double("OZAKI_TRTRI_COND_LIMIT", 1e6)
            : solver_parse_pos_env_double("OZAKI_LU_TRTRI_COND", 100.0);
        const int lu_trtri_sched = solver_parse_trtri_sched_env();
        const int lu_trtri_s_bump = solver_parse_nonneg_env_int(
            "OZAKI_TRTRI_S_BUMP", (ro.s <= 12) ? 3 : 0, 16);
        ozaki_metal_gemm_options_t trtri_gemm_opts = gemm_opts;
        trtri_gemm_opts.s = trtri_snap_fast_s(std::min(16, ro.s + lu_trtri_s_bump));
        const int lu_split_laswp_mode = solver_parse_trtri_mode_env("OZAKI_LU_SPLIT_LASWP");
        const bool split_laswp_enabled = lu_trtri_enabled && !use_gpu_right_laswp &&
            (lu_split_laswp_mode != 0);
        const int lu_trtri_strip_mode = solver_parse_trtri_mode_env("OZAKI_LU_TRTRI_STRIP");
        const bool lu_trtri_strip_enabled = lu_trtri_enabled && (lu_trtri_strip_mode != 0);
        const int env_trtri_min_n = solver_parse_pos_env_dim("OZAKI_LU_TRTRI_MIN_N");
        const int lu_trtri_min_n = (env_trtri_min_n > 0) ? env_trtri_min_n : 2048;
        const int lu_trtri_min_jb = (env_trtri_min_n > 0)
            ? ((env_trtri_min_n <= 256) ? 32 : 128) : 256;
        bool right_laswp_deferred = false;
        bool pre_w_valid = false;
        int pre_w_k = -1;
        int pre_w_jb = 0;
        int pre_w_ld = 0;
        int pre_w_rc = 1;

        for (int k = 0; k < N; ) {
            const int jb = solver_step_nb(
                ro.adaptive_nb, false, ro.nb, N - k, N, k == 0, ro.s, lu_fp32_panel_enabled);
            const int m_panel = N - k;
            const int m_rem = N - k - jb;
            const int n_rem = N - k - jb;

            if (!panel_already_factored) {
                const uint64_t tp0 = ozaki_mtl_now_ns();
                const int sub_info = panel_getrf_dispatch(
                    ro.panel_backend, m_panel, jb,
                    A_work + static_cast<size_t>(k) + static_cast<size_t>(k) * ld_sz,
                    work_ld, ipiv + k, lu_fp32_panel_enabled, lu_fp32_min_m);
                prof.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
                if (sub_info < 0) {
                    err_rc = -1;
                    break;
                }
                if (info == 0 && sub_info > 0) {
                    info = k + sub_info;
                }

                for (int i = 0; i < jb; ++i) {
                    ipiv[k + i] += k;
                }

                if (!defer_left_laswp && k > 0) {
                    const uint64_t ts0 = ozaki_mtl_now_ns();
                    if (panel_laswp(ro.panel_backend, k, A_work, work_ld,
                                    k, k + jb, ipiv) != 0) {
                        err_rc = -1;
                        break;
                    }
                    prof.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts0);
                }

                if (n_rem > 0) {
                    if (split_laswp_enabled) {
                        right_laswp_deferred = true;
                    } else {
                        const uint64_t ts1 = ozaki_mtl_now_ns();
                        if (panel_laswp(ro.panel_backend, n_rem,
                                        A_work + static_cast<size_t>(k + jb) * ld_sz,
                                        work_ld, k, k + jb, ipiv) != 0) {
                            err_rc = -1;
                            break;
                        }
                        prof.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts1);
                    }
                }
            }
            panel_already_factored = false;

            if (m_rem <= 0 || n_rem <= 0) {
                break;
            }

            if (defer_left_laswp) {
                try {
                    deferred_left_panels.push_back({k, k + jb, k + jb});
                } catch (...) {
                    err_rc = -2;
                    break;
                }
            }

            const int k_next = k + jb;
            const int jb_next = solver_step_nb(
                ro.adaptive_nb, false, ro.nb, n_rem, N, false, ro.s, lu_fp32_panel_enabled);
            const int n_right = n_rem - jb_next;

            const bool use_gpu_right = (work_buf != nil) &&
                trailing_block_uses_gpu(want_metal, is_apple10, ro, m_rem, n_right, jb, false);
            const bool do_lookahead = (ro.lookahead != 0) && (n_right > 0) && use_gpu_right;
            const bool use_gpu_strip = do_lookahead && trailing_block_uses_gpu(
                want_metal, is_apple10, ro, m_rem, jb_next, jb, false);
            const bool cols_aligned_128b = (work_ld % 16 == 0);
            bool use_trtri_step =
                use_gpu_strip && lu_trtri_enabled && cols_aligned_128b &&
                (ro.scale_mode == OZAKI_SCALE_FAST) && (ro.crt_mode == OZAKI_CRT_LIMB16) &&
                (jb >= lu_trtri_min_jb) && (n_right >= lu_trtri_min_n) &&
                (is_apple10 || env_trtri_min_n > 0 || lu_trtri_mode == 1);
            const bool cand_sched_b = (lu_trtri_sched == 2) ||
                (lu_trtri_sched == 0 && reuse_l21 && (n_right >= 4 * jb_next));
            int trtri_w_ld_val = 0;
            bool have_pre_w = false;
            int step_pre_w_rc = 1;
            bool use_trtri_gpu_strip = false;
            size_t strip_tmp_aligned_bytes = 0;
            if (use_trtri_step) {
                trtri_w_ld_val = trtri_w_ld(jb);
                const size_t w_elems = static_cast<size_t>(trtri_w_ld_val) * static_cast<size_t>(jb);
                const size_t right_tmp_elems = static_cast<size_t>(jb) * static_cast<size_t>(n_right);
                const size_t strip_raw_bytes =
                    static_cast<size_t>(jb) * static_cast<size_t>(jb_next) * sizeof(double);
                strip_tmp_aligned_bytes = (strip_raw_bytes + 127u) & ~size_t{127u};
                const size_t strip_tmp_elems = strip_tmp_aligned_bytes / sizeof(double);

                if (pre_w_valid && (pre_w_k == k) && (pre_w_jb == jb) && (pre_w_ld == trtri_w_ld_val)) {
                    have_pre_w = true;
                    step_pre_w_rc = pre_w_rc;
                }
                if (have_pre_w && step_pre_w_rc == 0 && lu_trtri_strip_enabled && !cand_sched_b &&
                    trtri_scratch.has_capacity(w_elems, strip_tmp_elems + right_tmp_elems)) {
                    use_trtri_gpu_strip = true;
                } else if (have_pre_w && step_pre_w_rc == 0 &&
                           !trtri_scratch.has_capacity(w_elems, right_tmp_elems)) {
                    /* Would reallocate and discard W(k); recompute W(k) safely instead. */
                    have_pre_w = false;
                }

                const size_t req_tmp_elems = use_trtri_gpu_strip
                    ? (strip_tmp_elems + right_tmp_elems) : right_tmp_elems;
                size_t hint_bytes = 0;
                if (trtri_scratch.cap_bytes == 0 && n_right > 0) {
                    const int jb1 = jb_next;
                    const size_t w1_elems = static_cast<size_t>(trtri_w_ld(jb1)) * static_cast<size_t>(jb1);
                    /* Covers both A12_strip_tmp + A12_right_tmp (= jb1 * n_right + 128B pad). */
                    const size_t tmp1_elems = static_cast<size_t>(jb1) * static_cast<size_t>(n_right) + 16u;
                    const size_t cur_elems = w_elems + req_tmp_elems + 16u;
                    const size_t peak_elems = std::max(cur_elems, w1_elems + tmp1_elems);
                    if (peak_elems <= (SIZE_MAX - 256u) / sizeof(double)) {
                        hint_bytes = peak_elems * sizeof(double) + 128u;
                    }
                }
                if (!trtri_scratch.ensure(ozaki_metal_get_device(ctx), w_elems, req_tmp_elems, hint_bytes)) {
                    use_trtri_step = false;
                    use_trtri_gpu_strip = false;
                    have_pre_w = false;
                }
            }
            pre_w_valid = false;
            const bool use_sched_b = use_trtri_step && cand_sched_b;
            const bool split_right_laswp = right_laswp_deferred && use_trtri_step && !use_sched_b;
            if (right_laswp_deferred && !split_right_laswp) {
                const uint64_t ts1 = ozaki_mtl_now_ns();
                if (panel_laswp(ro.panel_backend, n_rem,
                                A_work + static_cast<size_t>(k + jb) * ld_sz,
                                work_ld, k, k + jb, ipiv) != 0) {
                    err_rc = -1;
                    break;
                }
                prof.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts1);
                right_laswp_deferred = false;
            }
            /* Split U12 = [U12_strip, U12_right] and overlap CPU U12_right TRSM
             * with GPU A_strip when their column ranges are 128B cache-line disjoint. */
            const bool overlap_u12_strip =
                !use_trtri_step && use_gpu_strip && (n_right >= 1024) &&
                cols_aligned_128b && ((k_next + jb_next) % 16 == 0);

            if (!overlap_u12_strip && !use_trtri_step) {
                /* Solve L11 * U12 = A[k:k+jb, k+jb:N] */
                const uint64_t tt0 = ozaki_mtl_now_ns();
                if (panel_trsm_left_lower_unit(
                        ro.panel_backend, jb, n_rem,
                        A_work + static_cast<size_t>(k) + static_cast<size_t>(k) * ld_sz,
                        work_ld,
                        A_work + static_cast<size_t>(k) + static_cast<size_t>(k + jb) * ld_sz,
                        work_ld) != 0) {
                    err_rc = -1;
                    break;
                }
                prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
            }

            if (do_lookahead) {
                double *L11_ptr = A_work + static_cast<size_t>(k) + static_cast<size_t>(k) * ld_sz;
                double *L21_ptr = A_work + static_cast<size_t>(k_next) + static_cast<size_t>(k) * ld_sz;
                double *U12_strip_ptr = A_work + static_cast<size_t>(k) + static_cast<size_t>(k_next) * ld_sz;
                double *A_strip_ptr = A_work + static_cast<size_t>(k_next) + static_cast<size_t>(k_next) * ld_sz;
                double *U12_right_ptr = A_work + static_cast<size_t>(k) + static_cast<size_t>(k_next + jb_next) * ld_sz;
                double *A_right_ptr = A_work + static_cast<size_t>(k_next) + static_cast<size_t>(k_next + jb_next) * ld_sz;
                double *A_right_cols_ptr = A_work + static_cast<size_t>(k_next + jb_next) * ld_sz;

                bool strip_done = false;
                OzakiMetalL21Lease l21(ctx);
                /* Schedule A+ state: panel_getrf(k_next) launched immediately after A_strip
                 * to overlap BOTH GPU U12_right = W * A12_tmp AND GPU A_right! */
                bool trtri_panel_started = false;
                int trtri_panel_sub_info = 0;
                uint64_t trtri_panel_s = 0, trtri_panel_e = 0;
                uint64_t trtri_u12_gpu_s = 0, trtri_u12_gpu_e = 0;
                OzakiAsyncJoin trtri_panel_join(lookahead_worker);

                if (use_trtri_step) {
                    double *W_ptr = trtri_scratch.w_ptr();
                    const size_t right_tmp_offset = use_trtri_gpu_strip
                        ? (trtri_scratch.tmp_offset + strip_tmp_aligned_bytes)
                        : trtri_scratch.tmp_offset;
                    double *A12_tmp_ptr = reinterpret_cast<double *>(
                        static_cast<uint8_t *>(trtri_scratch.mem) + right_tmp_offset);
                    const ozaki_metal_buf_view W_view = {trtri_scratch.buf, trtri_scratch.w_offset, trtri_w_ld_val};
                    const ozaki_metal_buf_view A12_tmp_view = {trtri_scratch.buf, right_tmp_offset, jb};
                    const ozaki_metal_buf_view U12_right_view = sub_view(work_buf, k, k_next + jb_next, work_ld);

                    if (use_sched_b) {
                        /* Schedule B: TRTRI + copy -> GPU U12_right || CPU U12_strip -> GPU A_strip (caches L21!) */
                        const uint64_t tt0 = ozaki_mtl_now_ns();
                        double cond_est = INFINITY;
                        g_trtri_attempted.fetch_add(1, std::memory_order_relaxed);
                        const int trtri_rc = ozaki_sme_neon_dtrtri_lower_guarded(
                            jb, 1, L11_ptr, work_ld, W_ptr, trtri_w_ld_val, lu_trtri_cond, &cond_est);
                        if (trtri_rc == 0) {
                            g_trtri_accepted.fetch_add(1, std::memory_order_relaxed);
                            trtri_copy_rect_cols(jb, n_right, U12_right_ptr, work_ld, A12_tmp_ptr, jb);
                            prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);

                            int u12_strip_rc = 0;
                            uint64_t us_s = 0, us_e = 0;
                            OzakiAsyncJoin us_join(lookahead_worker);
                            const int us_panel_backend = ro.panel_backend;
                            int *us_rc_out = &u12_strip_rc;
                            uint64_t *us_ts_out = &us_s;
                            uint64_t *us_te_out = &us_e;
                            const bool started_us = us_join.launch(
                                [=]() {
                                    *us_ts_out = ozaki_mtl_now_ns();
                                    *us_rc_out = panel_trsm_left_lower_unit(
                                        us_panel_backend, jb, jb_next,
                                        L11_ptr, work_ld, U12_strip_ptr, work_ld);
                                    *us_te_out = ozaki_mtl_now_ns();
                                });

                            const uint64_t tgu0 = ozaki_mtl_now_ns();
                            bool u12_c_nf = false;
                            const int u12_gpu_rc = ozaki_metal_dgemm_blas_buffers_sync(
                                ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                jb, n_right, jb,
                                1.0, W_view, A12_tmp_view, 0.0, U12_right_view,
                                &trtri_gemm_opts, nullptr, true, &u12_c_nf);
                            const uint64_t tgu1 = ozaki_mtl_now_ns();

                            us_join.wait();
                            if (started_us) {
                                prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(us_e - us_s);
                                if (u12_gpu_rc == 0) {
                                    const uint64_t ov_s = std::max(tgu0, us_s);
                                    const uint64_t ov_e = std::min(tgu1, us_e);
                                    if (ov_e > ov_s) prof.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
                                }
                            } else {
                                const uint64_t tus0 = ozaki_mtl_now_ns();
                                u12_strip_rc = panel_trsm_left_lower_unit(
                                    ro.panel_backend, jb, jb_next,
                                    L11_ptr, work_ld, U12_strip_ptr, work_ld);
                                prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tus0);
                            }
                            if (u12_strip_rc != 0) {
                                err_rc = -1;
                                break;
                            }
                            if (u12_gpu_rc == 0) {
                                prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tgu1 - tgu0);
                                prof.trailing_gpu_calls += 1;
                                if (u12_c_nf) trailing_c_known_finite = false;
                            } else if (u12_gpu_rc == -1 &&
                                       (!colmajor_rect_all_finite(jb, jb, W_ptr, trtri_w_ld_val) ||
                                        !colmajor_rect_all_finite(jb, n_right, A12_tmp_ptr, jb))) {
                                trailing_c_known_finite = false;
                                const uint64_t tfb0 = ozaki_mtl_now_ns();
                                if (panel_trsm_left_lower_unit(
                                        ro.panel_backend, jb, n_right,
                                        L11_ptr, work_ld, U12_right_ptr, work_ld) != 0) {
                                    err_rc = -1;
                                    break;
                                }
                                prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tfb0);
                            } else {
                                err_rc = u12_gpu_rc;
                                break;
                            }

                            /* Now run GPU A_strip WITH L21 reuse enabled for A_right! */
                            const uint64_t tg0 = ozaki_mtl_now_ns();
                            bool strip_c_nf = false;
                            const int rc = l21.update_strip(
                                OZAKI_NO_TRANS, m_rem, jb_next, jb,
                                sub_view(work_buf, k_next, k, work_ld),
                                sub_view(work_buf, k, k_next, work_ld),
                                sub_view(work_buf, k_next, k_next, work_ld), &gemm_opts,
                                reuse_l21, trailing_c_known_finite, &strip_c_nf);
                            const uint64_t tg1 = ozaki_mtl_now_ns();
                            if (rc == 0) {
                                prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tg1 - tg0);
                                prof.trailing_gpu_calls += 1;
                                if (strip_c_nf) trailing_c_known_finite = false;
                                strip_done = true;
                            } else if (!(rc == -1 &&
                                         (!colmajor_rect_all_finite(m_rem, jb, L21_ptr, work_ld) ||
                                          !colmajor_rect_all_finite(jb, jb_next, U12_strip_ptr, work_ld) ||
                                          !colmajor_rect_all_finite(m_rem, jb_next, A_strip_ptr, work_ld)))) {
                                err_rc = rc;
                                break;
                            }
                        } else {
                            /* Guard rejected: seamless classic TRSM fallback (overlapped with A_strip + L21 reuse). */
                            g_trtri_rejected.fetch_add(1, std::memory_order_relaxed);
                            prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);

                            const uint64_t tus0 = ozaki_mtl_now_ns();
                            if (panel_trsm_left_lower_unit(
                                    ro.panel_backend, jb, jb_next,
                                    L11_ptr, work_ld, U12_strip_ptr, work_ld) != 0) {
                                err_rc = -1;
                                break;
                            }
                            prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tus0);

                            int fb_trsm_rc = 0;
                            uint64_t fb_s = 0, fb_e = 0;
                            OzakiAsyncJoin fb_join(lookahead_worker);
                            const int fb_panel_backend = ro.panel_backend;
                            int *fb_rc_out = &fb_trsm_rc;
                            uint64_t *fb_ts_out = &fb_s;
                            uint64_t *fb_te_out = &fb_e;
                            const bool started_fb = fb_join.launch(
                                [=]() {
                                    *fb_ts_out = ozaki_mtl_now_ns();
                                    *fb_rc_out = panel_trsm_left_lower_unit(
                                        fb_panel_backend, jb, n_right,
                                        L11_ptr, work_ld, U12_right_ptr, work_ld);
                                    *fb_te_out = ozaki_mtl_now_ns();
                                });
                            const uint64_t tg0 = ozaki_mtl_now_ns();
                            bool strip_c_nf = false;
                            const int rc = l21.update_strip(
                                OZAKI_NO_TRANS, m_rem, jb_next, jb,
                                sub_view(work_buf, k_next, k, work_ld),
                                sub_view(work_buf, k, k_next, work_ld),
                                sub_view(work_buf, k_next, k_next, work_ld), &gemm_opts,
                                reuse_l21, trailing_c_known_finite, &strip_c_nf);
                            const uint64_t tg1 = ozaki_mtl_now_ns();
                            fb_join.wait();
                            if (started_fb) {
                                prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(fb_e - fb_s);
                                if (rc == 0) {
                                    const uint64_t ov_s = std::max(tg0, fb_s);
                                    const uint64_t ov_e = std::min(tg1, fb_e);
                                    if (ov_e > ov_s) prof.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
                                }
                            } else {
                                const uint64_t tfb0 = ozaki_mtl_now_ns();
                                fb_trsm_rc = panel_trsm_left_lower_unit(
                                    ro.panel_backend, jb, n_right,
                                    L11_ptr, work_ld, U12_right_ptr, work_ld);
                                prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tfb0);
                            }
                            if (fb_trsm_rc != 0) {
                                err_rc = -1;
                                break;
                            }
                            if (rc == 0) {
                                prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tg1 - tg0);
                                prof.trailing_gpu_calls += 1;
                                if (strip_c_nf) trailing_c_known_finite = false;
                                strip_done = true;
                            } else if (!(rc == -1 &&
                                         (!colmajor_rect_all_finite(m_rem, jb, L21_ptr, work_ld) ||
                                          !colmajor_rect_all_finite(jb, jb_next, U12_strip_ptr, work_ld) ||
                                          !colmajor_rect_all_finite(m_rem, jb_next, A_strip_ptr, work_ld)))) {
                                err_rc = rc;
                                break;
                            }
                        }
                    } else if (use_trtri_gpu_strip) {
                        /* Schedule A++ (pre-computed W from behind previous GPU A_right):
                         * Fused strip LASWP+copy -> (GPU U12_strip + GPU A_strip) || CPU right-LASWP+copy
                         * -> CPU panel_getrf(k_next) || (GPU U12_right + GPU A_right)! */
                        double *A12_strip_tmp_ptr = trtri_scratch.tmp_ptr();
                        const ozaki_metal_buf_view A12_strip_tmp_view = {
                            trtri_scratch.buf, trtri_scratch.tmp_offset, jb};
                        const ozaki_metal_buf_view U12_strip_view = sub_view(work_buf, k, k_next, work_ld);

                        if (split_right_laswp) {
                            right_laswp_deferred = false;
                            const uint64_t ts_strip = ozaki_mtl_now_ns();
                            trtri_laswp_and_copy_cols(
                                jb, jb_next, k, A_work + static_cast<size_t>(k_next) * ld_sz,
                                work_ld, ipiv, A12_strip_tmp_ptr, jb);
                            prof.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts_strip);
                        } else {
                            const uint64_t tc0 = ozaki_mtl_now_ns();
                            trtri_copy_rect_cols(jb, jb_next, U12_strip_ptr, work_ld, A12_strip_tmp_ptr, jb);
                            prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tc0);
                        }

                        uint64_t tc_s = 0, tc_e = 0;
                        double tc_trsm_ms = 0.0, tc_swap_ms = 0.0;
                        OzakiAsyncJoin tc_join(lookahead_worker);
                        uint64_t *ts_out = &tc_s;
                        uint64_t *te_out = &tc_e;
                        double *trsm_ms_out = &tc_trsm_ms;
                        double *swap_ms_out = &tc_swap_ms;
                        const bool do_split_swp = split_right_laswp;
                        const bool started_tc = tc_join.launch([=]() {
                            const uint64_t t0 = ozaki_mtl_now_ns();
                            *ts_out = t0;
                            if (do_split_swp) {
                                trtri_laswp_and_copy_cols(
                                    jb, n_right, k, A_right_cols_ptr, work_ld,
                                    ipiv, A12_tmp_ptr, jb);
                                const uint64_t t1 = ozaki_mtl_now_ns();
                                *swap_ms_out += ozaki_mtl_ns_to_ms(t1 - t0);
                                *te_out = t1;
                            } else {
                                trtri_copy_rect_cols(
                                    jb, n_right, U12_right_ptr, work_ld, A12_tmp_ptr, jb);
                                const uint64_t t1 = ozaki_mtl_now_ns();
                                *trsm_ms_out += ozaki_mtl_ns_to_ms(t1 - t0);
                                *te_out = t1;
                            }
                        });

                        const uint64_t tgs0 = ozaki_mtl_now_ns();
                        bool u12s_c_nf = false;
                        const int u12s_gpu_rc = ozaki_metal_dgemm_blas_buffers_sync(
                            ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            jb, jb_next, jb,
                            1.0, W_view, A12_strip_tmp_view, 0.0, U12_strip_view,
                            &trtri_gemm_opts, nullptr, true, &u12s_c_nf);
                        const uint64_t tgs1 = ozaki_mtl_now_ns();
                        if (u12s_gpu_rc == 0) {
                            prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tgs1 - tgs0);
                            prof.trailing_gpu_calls += 1;
                            if (u12s_c_nf) trailing_c_known_finite = false;
                        } else if (u12s_gpu_rc == -1 &&
                                   (!colmajor_rect_all_finite(jb, jb, W_ptr, trtri_w_ld_val) ||
                                    !colmajor_rect_all_finite(jb, jb_next, A12_strip_tmp_ptr, jb))) {
                            tc_join.wait();
                            trailing_c_known_finite = false;
                            const uint64_t tfb0 = ozaki_mtl_now_ns();
                            if (panel_trsm_left_lower_unit(
                                    ro.panel_backend, jb, jb_next,
                                    L11_ptr, work_ld, U12_strip_ptr, work_ld) != 0) {
                                err_rc = -1;
                                break;
                            }
                            prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tfb0);
                        } else {
                            tc_join.wait();
                            err_rc = u12s_gpu_rc;
                            break;
                        }

                        const uint64_t tg0 = ozaki_mtl_now_ns();
                        bool strip_c_nf = false;
                        const int rc = l21.update_strip(
                            OZAKI_NO_TRANS, m_rem, jb_next, jb,
                            sub_view(work_buf, k_next, k, work_ld),
                            sub_view(work_buf, k, k_next, work_ld),
                            sub_view(work_buf, k_next, k_next, work_ld), &gemm_opts,
                            false /* U12_right runs on GPU next; release L21 lease */,
                            trailing_c_known_finite, &strip_c_nf);
                        const uint64_t tg1 = ozaki_mtl_now_ns();

                        tc_join.wait();
                        if (started_tc) {
                            prof.cpu_trsm_ms += tc_trsm_ms;
                            prof.cpu_swap_ms += tc_swap_ms;
                            if (u12s_gpu_rc == 0) {
                                const uint64_t ov_s = std::max(tgs0, tc_s);
                                const uint64_t ov_e = std::min(tgs1, tc_e);
                                if (ov_e > ov_s) prof.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
                            }
                            if (rc == 0) {
                                const uint64_t ov_s = std::max(tg0, tc_s);
                                const uint64_t ov_e = std::min(tg1, tc_e);
                                if (ov_e > ov_s) prof.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
                            }
                        } else {
                            const uint64_t t0 = ozaki_mtl_now_ns();
                            if (split_right_laswp) {
                                trtri_laswp_and_copy_cols(
                                    jb, n_right, k, A_right_cols_ptr, work_ld,
                                    ipiv, A12_tmp_ptr, jb);
                                prof.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t0);
                            } else {
                                trtri_copy_rect_cols(
                                    jb, n_right, U12_right_ptr, work_ld, A12_tmp_ptr, jb);
                                prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t0);
                            }
                        }

                        if (rc == 0) {
                            prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tg1 - tg0);
                            prof.trailing_gpu_calls += 1;
                            if (strip_c_nf) trailing_c_known_finite = false;
                            strip_done = true;
                        } else if (rc == -1 &&
                                   (!colmajor_rect_all_finite(m_rem, jb, L21_ptr, work_ld) ||
                                    !colmajor_rect_all_finite(jb, jb_next, U12_strip_ptr, work_ld) ||
                                    !colmajor_rect_all_finite(m_rem, jb_next, A_strip_ptr, work_ld))) {
                            trailing_c_known_finite = false;
                            const int fb_strip_rc = cpu_trailing_dgemm(
                                ro.trailing_backend, ro.panel_backend, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                m_rem, jb_next, jb,
                                -1.0, L21_ptr, work_ld, U12_strip_ptr, work_ld, 1.0, A_strip_ptr, work_ld);
                            if (fb_strip_rc != 0) {
                                err_rc = fb_strip_rc;
                                break;
                            }
                            prof.trailing_cpu_calls += 1;
                            strip_done = true;
                        } else {
                            err_rc = rc;
                            break;
                        }

                        /* A_strip is complete! Start panel_getrf(k_next) immediately so it
                         * overlaps BOTH GPU U12_right = W * A12_tmp AND GPU A_right! */
                        {
                            int *sub_out = &trtri_panel_sub_info;
                            uint64_t *ps_out = &trtri_panel_s;
                            uint64_t *pe_out = &trtri_panel_e;
                            const int panel_backend = ro.panel_backend;
                            const bool use_fp32_panel = lu_fp32_panel_enabled;
                            const int fp32_min_m = lu_fp32_min_m;
                            trtri_panel_started = trtri_panel_join.launch(
                                [=]() {
                                    *ps_out = ozaki_mtl_now_ns();
                                    *sub_out = panel_getrf_dispatch(
                                        panel_backend, m_rem, jb_next,
                                        A_strip_ptr, work_ld, ipiv + k_next,
                                        use_fp32_panel, fp32_min_m);
                                    *pe_out = ozaki_mtl_now_ns();
                                });
                        }

                        const uint64_t tgu0 = ozaki_mtl_now_ns();
                        bool u12_c_nf = false;
                        const int u12_gpu_rc = ozaki_metal_dgemm_blas_buffers_sync(
                            ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            jb, n_right, jb,
                            1.0, W_view, A12_tmp_view, 0.0, U12_right_view,
                            &trtri_gemm_opts, nullptr, true, &u12_c_nf);
                        const uint64_t tgu1 = ozaki_mtl_now_ns();
                        if (u12_gpu_rc == 0) {
                            prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tgu1 - tgu0);
                            prof.trailing_gpu_calls += 1;
                            trtri_u12_gpu_s = tgu0;
                            trtri_u12_gpu_e = tgu1;
                            if (u12_c_nf) trailing_c_known_finite = false;
                        } else if (u12_gpu_rc == -1 &&
                                   (!colmajor_rect_all_finite(jb, jb, W_ptr, trtri_w_ld_val) ||
                                    !colmajor_rect_all_finite(jb, n_right, A12_tmp_ptr, jb))) {
                            trtri_panel_join.wait();
                            trailing_c_known_finite = false;
                            const uint64_t tfb0 = ozaki_mtl_now_ns();
                            if (panel_trsm_left_lower_unit(
                                    ro.panel_backend, jb, n_right,
                                    L11_ptr, work_ld, U12_right_ptr, work_ld) != 0) {
                                err_rc = -1;
                                break;
                            }
                            prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tfb0);
                        } else {
                            trtri_panel_join.wait();
                            err_rc = u12_gpu_rc;
                            break;
                        }
                    } else {
                        /* Schedule A+: [strip-only LASWP] -> CPU U12_strip -> GPU A_strip ||
                         * CPU (TRTRI + fused right-LASWP & copy, or right-LASWP + fallback TRSM)
                         * -> CPU panel_getrf(k_next) || (GPU U12_right [at s_trtri] + GPU A_right)! */
                        if (split_right_laswp) {
                            right_laswp_deferred = false;
                            const uint64_t ts_strip = ozaki_mtl_now_ns();
                            if (panel_laswp(ro.panel_backend, jb_next,
                                            A_work + static_cast<size_t>(k_next) * ld_sz,
                                            work_ld, k, k + jb, ipiv) != 0) {
                                err_rc = -1;
                                break;
                            }
                            prof.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts_strip);
                        }

                        const uint64_t tt0 = ozaki_mtl_now_ns();
                        if (panel_trsm_left_lower_unit(
                                ro.panel_backend, jb, jb_next,
                                L11_ptr, work_ld, U12_strip_ptr, work_ld) != 0) {
                            err_rc = -1;
                            break;
                        }
                        prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);

                        const bool skip_dtrtri = have_pre_w;
                        const int pre_rc_local = step_pre_w_rc;
                        int trtri_rc = skip_dtrtri ? pre_rc_local : 1;
                        int fb_trsm_rc = 0;
                        uint64_t tc_s = 0, tc_e = 0;
                        double tc_trsm_ms = 0.0, tc_swap_ms = 0.0;
                        OzakiAsyncJoin tc_join(lookahead_worker);
                        int *trtri_out = &trtri_rc;
                        int *fb_out = &fb_trsm_rc;
                        uint64_t *ts_out = &tc_s;
                        uint64_t *te_out = &tc_e;
                        double *trsm_ms_out = &tc_trsm_ms;
                        double *swap_ms_out = &tc_swap_ms;
                        const int panel_backend = ro.panel_backend;
                        const int w_ld_local = trtri_w_ld_val;
                        const double cond_lim = lu_trtri_cond;
                        const bool do_split_swp = split_right_laswp;
                        const bool started_tc = tc_join.launch(
                            [=]() {
                                const uint64_t t0 = ozaki_mtl_now_ns();
                                *ts_out = t0;
                                int rc_t = pre_rc_local;
                                uint64_t t1 = t0;
                                if (!skip_dtrtri) {
                                    double cond_est = INFINITY;
                                    g_trtri_attempted.fetch_add(1, std::memory_order_relaxed);
                                    rc_t = ozaki_sme_neon_dtrtri_lower_guarded(
                                        jb, 1, L11_ptr, work_ld, W_ptr, w_ld_local, cond_lim, &cond_est);
                                    t1 = ozaki_mtl_now_ns();
                                    *trsm_ms_out += ozaki_mtl_ns_to_ms(t1 - t0);
                                    if (rc_t == 0) {
                                        g_trtri_accepted.fetch_add(1, std::memory_order_relaxed);
                                    } else {
                                        g_trtri_rejected.fetch_add(1, std::memory_order_relaxed);
                                    }
                                }
                                *trtri_out = rc_t;
                                if (rc_t == 0) {
                                    if (do_split_swp) {
                                        trtri_laswp_and_copy_cols(
                                            jb, n_right, k, A_right_cols_ptr, work_ld,
                                            ipiv, A12_tmp_ptr, jb);
                                        const uint64_t t2 = ozaki_mtl_now_ns();
                                        *swap_ms_out += ozaki_mtl_ns_to_ms(t2 - t1);
                                        *te_out = t2;
                                    } else {
                                        trtri_copy_rect_cols(
                                            jb, n_right, U12_right_ptr, work_ld, A12_tmp_ptr, jb);
                                        const uint64_t t2 = ozaki_mtl_now_ns();
                                        *trsm_ms_out += ozaki_mtl_ns_to_ms(t2 - t1);
                                        *te_out = t2;
                                    }
                                } else {
                                    int sw_rc = 0;
                                    uint64_t t_after_sw = t1;
                                    if (do_split_swp) {
                                        sw_rc = panel_laswp(
                                            panel_backend, n_right, A_right_cols_ptr,
                                            work_ld, k, k + jb, ipiv);
                                        t_after_sw = ozaki_mtl_now_ns();
                                        *swap_ms_out += ozaki_mtl_ns_to_ms(t_after_sw - t1);
                                    }
                                    if (sw_rc != 0) {
                                        *fb_out = sw_rc;
                                        *te_out = t_after_sw;
                                    } else {
                                        *fb_out = panel_trsm_left_lower_unit(
                                            panel_backend, jb, n_right,
                                            L11_ptr, work_ld, U12_right_ptr, work_ld);
                                        const uint64_t t2 = ozaki_mtl_now_ns();
                                        *trsm_ms_out += ozaki_mtl_ns_to_ms(t2 - t_after_sw);
                                        *te_out = t2;
                                    }
                                }
                            });

                        const uint64_t tg0 = ozaki_mtl_now_ns();
                        bool strip_c_nf = false;
                        const bool keep_l21 = skip_dtrtri && (pre_rc_local != 0) && reuse_l21;
                        const int rc = l21.update_strip(
                            OZAKI_NO_TRANS, m_rem, jb_next, jb,
                            sub_view(work_buf, k_next, k, work_ld),
                            sub_view(work_buf, k, k_next, work_ld),
                            sub_view(work_buf, k_next, k_next, work_ld), &gemm_opts,
                            keep_l21 /* release L21 lease when GPU U12_right will run next */,
                            trailing_c_known_finite, &strip_c_nf);
                        const uint64_t tg1 = ozaki_mtl_now_ns();

                        tc_join.wait();
                        if (started_tc) {
                            prof.cpu_trsm_ms += tc_trsm_ms;
                            prof.cpu_swap_ms += tc_swap_ms;
                            if (rc == 0) {
                                const uint64_t ov_s = std::max(tg0, tc_s);
                                const uint64_t ov_e = std::min(tg1, tc_e);
                                if (ov_e > ov_s) prof.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
                            }
                        } else {
                            const uint64_t t0 = ozaki_mtl_now_ns();
                            uint64_t t1 = t0;
                            if (!skip_dtrtri) {
                                double cond_est = INFINITY;
                                g_trtri_attempted.fetch_add(1, std::memory_order_relaxed);
                                trtri_rc = ozaki_sme_neon_dtrtri_lower_guarded(
                                    jb, 1, L11_ptr, work_ld, W_ptr, trtri_w_ld_val, lu_trtri_cond, &cond_est);
                                t1 = ozaki_mtl_now_ns();
                                prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(t1 - t0);
                                if (trtri_rc == 0) {
                                    g_trtri_accepted.fetch_add(1, std::memory_order_relaxed);
                                } else {
                                    g_trtri_rejected.fetch_add(1, std::memory_order_relaxed);
                                }
                            }
                            if (trtri_rc == 0) {
                                if (split_right_laswp) {
                                    trtri_laswp_and_copy_cols(
                                        jb, n_right, k, A_right_cols_ptr, work_ld,
                                        ipiv, A12_tmp_ptr, jb);
                                    prof.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t1);
                                } else {
                                    trtri_copy_rect_cols(
                                        jb, n_right, U12_right_ptr, work_ld, A12_tmp_ptr, jb);
                                    prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t1);
                                }
                            } else {
                                int sw_rc = 0;
                                uint64_t t_after_sw = t1;
                                if (split_right_laswp) {
                                    sw_rc = panel_laswp(
                                        ro.panel_backend, n_right, A_right_cols_ptr,
                                        work_ld, k, k + jb, ipiv);
                                    t_after_sw = ozaki_mtl_now_ns();
                                    prof.cpu_swap_ms += ozaki_mtl_ns_to_ms(t_after_sw - t1);
                                }
                                if (sw_rc != 0) {
                                    fb_trsm_rc = sw_rc;
                                } else {
                                    fb_trsm_rc = panel_trsm_left_lower_unit(
                                        ro.panel_backend, jb, n_right,
                                        L11_ptr, work_ld, U12_right_ptr, work_ld);
                                    prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_after_sw);
                                }
                            }
                        }
                        if (fb_trsm_rc != 0) {
                            err_rc = -1;
                            break;
                        }
                        if (rc == 0) {
                            prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tg1 - tg0);
                            prof.trailing_gpu_calls += 1;
                            if (strip_c_nf) trailing_c_known_finite = false;
                            strip_done = true;
                        } else if (rc == -1 &&
                                   (!colmajor_rect_all_finite(m_rem, jb, L21_ptr, work_ld) ||
                                    !colmajor_rect_all_finite(jb, jb_next, U12_strip_ptr, work_ld) ||
                                    !colmajor_rect_all_finite(m_rem, jb_next, A_strip_ptr, work_ld))) {
                            trailing_c_known_finite = false;
                            const int fb_strip_rc = cpu_trailing_dgemm(
                                ro.trailing_backend, ro.panel_backend, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                m_rem, jb_next, jb,
                                -1.0, L21_ptr, work_ld, U12_strip_ptr, work_ld, 1.0, A_strip_ptr, work_ld);
                            if (fb_strip_rc != 0) {
                                err_rc = fb_strip_rc;
                                break;
                            }
                            prof.trailing_cpu_calls += 1;
                            strip_done = true;
                        } else {
                            err_rc = rc;
                            break;
                        }

                        if (trtri_rc == 0) {
                            /* A_strip is complete! Start panel_getrf(k_next) immediately so it
                             * overlaps BOTH GPU U12_right = W * A12_tmp AND GPU A_right! */
                            {
                                int *sub_out = &trtri_panel_sub_info;
                                uint64_t *ps_out = &trtri_panel_s;
                                uint64_t *pe_out = &trtri_panel_e;
                                const int panel_backend = ro.panel_backend;
                                const bool use_fp32_panel = lu_fp32_panel_enabled;
                                const int fp32_min_m = lu_fp32_min_m;
                                trtri_panel_started = trtri_panel_join.launch(
                                    [=]() {
                                        *ps_out = ozaki_mtl_now_ns();
                                        *sub_out = panel_getrf_dispatch(
                                            panel_backend, m_rem, jb_next,
                                            A_strip_ptr, work_ld, ipiv + k_next,
                                            use_fp32_panel, fp32_min_m);
                                        *pe_out = ozaki_mtl_now_ns();
                                    });
                            }

                            const uint64_t tgu0 = ozaki_mtl_now_ns();
                            bool u12_c_nf = false;
                            const int u12_gpu_rc = ozaki_metal_dgemm_blas_buffers_sync(
                                ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                jb, n_right, jb,
                                1.0, W_view, A12_tmp_view, 0.0, U12_right_view,
                                &trtri_gemm_opts, nullptr, true, &u12_c_nf);
                            const uint64_t tgu1 = ozaki_mtl_now_ns();
                            if (u12_gpu_rc == 0) {
                                prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tgu1 - tgu0);
                                prof.trailing_gpu_calls += 1;
                                trtri_u12_gpu_s = tgu0;
                                trtri_u12_gpu_e = tgu1;
                                if (u12_c_nf) trailing_c_known_finite = false;
                            } else if (u12_gpu_rc == -1 &&
                                       (!colmajor_rect_all_finite(jb, jb, W_ptr, trtri_w_ld_val) ||
                                        !colmajor_rect_all_finite(jb, n_right, A12_tmp_ptr, jb))) {
                                /* Wait for panel_getrf before running CPU fallback TRSM. */
                                trtri_panel_join.wait();
                                trailing_c_known_finite = false;
                                const uint64_t tfb0 = ozaki_mtl_now_ns();
                                if (panel_trsm_left_lower_unit(
                                        ro.panel_backend, jb, n_right,
                                        L11_ptr, work_ld, U12_right_ptr, work_ld) != 0) {
                                    err_rc = -1;
                                    break;
                                }
                                prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tfb0);
                            } else {
                                trtri_panel_join.wait();
                                err_rc = u12_gpu_rc;
                                break;
                            }
                        }
                    }
                } else {
                    if (overlap_u12_strip) {
                        const uint64_t tt0 = ozaki_mtl_now_ns();
                        if (panel_trsm_left_lower_unit(
                                ro.panel_backend, jb, jb_next,
                                L11_ptr, work_ld, U12_strip_ptr, work_ld) != 0) {
                            err_rc = -1;
                            break;
                        }
                        prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                    }

                    /* Pipelined GPU-assisted U12_right TRSM:
                     * Split jb = jb1 + jb2 (3:1 or 1:1). CPU solves top jb1 rows concurrently
                     * with GPU A_strip (~56% FLOPs, hidden behind A_strip), then GPU runs the
                     * heavy off-diagonal update U12_bot -= L11_21 * U12_top (~37.5% FLOPs in ~2ms),
                     * followed by a tiny CPU jb2 TRSM (~6.25% FLOPs in ~1.2ms). */
                    int u12_jb1 = jb;
                    bool use_gpu_u12 = overlap_u12_strip && (gpu_u12_mode > 0) &&
                        ro.scale_mode == OZAKI_SCALE_FAST && ro.crt_mode == OZAKI_CRT_LIMB16 &&
                        (is_apple10 || env_gpu_u12_min_n > 0) &&
                        jb >= gpu_u12_min_jb && n_right >= gpu_u12_min_n;
                    if (use_gpu_u12) {
                        u12_jb1 = (gpu_u12_mode == 1) ? ((jb / 2) & ~63) : (((jb * 3) / 4) & ~63);
                        if (u12_jb1 < 64 || (jb - u12_jb1) < 64) {
                            use_gpu_u12 = false;
                            u12_jb1 = jb;
                        }
                    }
                    const int u12_jb2 = jb - u12_jb1;

                    /* 1. Update priority strip A[k_next:N, k_next:k_next+jb_next]
                     *    (overlapped with CPU U12_right [or U12_top] TRSM when overlap_u12_strip). */
                    if (use_gpu_strip) {
                        int u12_right_rc = 0;
                        uint64_t u12_start_ns = 0, u12_end_ns = 0;
                        OzakiAsyncJoin u12_join(lookahead_worker);
                        bool started_u12_right = false;
                        if (overlap_u12_strip) {
                            int *rc_out = &u12_right_rc;
                            uint64_t *ts_out = &u12_start_ns;
                            uint64_t *te_out = &u12_end_ns;
                            const int panel_backend = ro.panel_backend;
                            const int trsm_rows = u12_jb1;
                            started_u12_right = u12_join.launch(
                                [=]() {
                                    *ts_out = ozaki_mtl_now_ns();
                                    *rc_out = panel_trsm_left_lower_unit(
                                        panel_backend, trsm_rows, n_right,
                                        L11_ptr, work_ld, U12_right_ptr, work_ld);
                                    *te_out = ozaki_mtl_now_ns();
                                });
                        }

                        const uint64_t tg0 = ozaki_mtl_now_ns();
                        bool strip_c_nf = false;
                        /* Release L21 lease after A_strip when GPU-assisted U12_bot will run
                         * before A_right, preventing ctx->mu self-deadlock. */
                        const int rc = l21.update_strip(
                            OZAKI_NO_TRANS, m_rem, jb_next, jb,
                            sub_view(work_buf, k_next, k, work_ld),
                            sub_view(work_buf, k, k_next, work_ld),
                            sub_view(work_buf, k_next, k_next, work_ld), &gemm_opts,
                            reuse_l21 && !use_gpu_u12,
                            trailing_c_known_finite, &strip_c_nf);
                        const uint64_t tg1 = ozaki_mtl_now_ns();

                        /* Always join U12_right/U12_top before any GPU U12_bot, fallback, or submit_right. */
                        u12_join.wait();
                        if (started_u12_right) {
                            prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(u12_end_ns - u12_start_ns);
                            if (rc == 0) {
                                const uint64_t ov_s = std::max(tg0, u12_start_ns);
                                const uint64_t ov_e = std::min(tg1, u12_end_ns);
                                if (ov_e > ov_s) prof.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
                            }
                        } else if (overlap_u12_strip) {
                            const uint64_t tt1 = ozaki_mtl_now_ns();
                            u12_right_rc = panel_trsm_left_lower_unit(
                                ro.panel_backend, u12_jb1, n_right,
                                L11_ptr, work_ld, U12_right_ptr, work_ld);
                            prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt1);
                        }
                        if (u12_right_rc != 0) {
                            err_rc = -1;
                            break;
                        }

                        if (rc == 0) {
                            prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tg1 - tg0);
                            prof.trailing_gpu_calls += 1;
                            if (strip_c_nf) trailing_c_known_finite = false;
                            strip_done = true;
                        } else if (!(rc == -1 &&
                                     (!colmajor_rect_all_finite(m_rem, jb, L21_ptr, work_ld) ||
                                      !colmajor_rect_all_finite(jb, jb_next, U12_strip_ptr, work_ld) ||
                                      !colmajor_rect_all_finite(m_rem, jb_next, A_strip_ptr, work_ld)))) {
                            err_rc = rc;
                            break;
                        }

                        if (use_gpu_u12) {
                            double *L11_21_ptr = L11_ptr + static_cast<size_t>(u12_jb1);
                            double *L11_22_ptr = L11_21_ptr + static_cast<size_t>(u12_jb1) * ld_sz;
                            double *U12_bot_ptr = U12_right_ptr + static_cast<size_t>(u12_jb1);
                            const uint64_t tgu0 = ozaki_mtl_now_ns();
                            bool u12_c_nf = false;
                            const int u12_gpu_rc = ozaki_metal_dgemm_blas_buffers_sync(
                                ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                u12_jb2, n_right, u12_jb1,
                                -1.0,
                                sub_view(work_buf, k + u12_jb1, k, work_ld),
                                sub_view(work_buf, k, k_next + jb_next, work_ld),
                                1.0,
                                sub_view(work_buf, k + u12_jb1, k_next + jb_next, work_ld),
                                &gemm_opts, nullptr, trailing_c_known_finite, &u12_c_nf);
                            if (u12_gpu_rc == 0) {
                                prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tgu0);
                                prof.trailing_gpu_calls += 1;
                                if (u12_c_nf) trailing_c_known_finite = false;
                            } else if (u12_gpu_rc == -1 &&
                                       (!colmajor_rect_all_finite(u12_jb2, u12_jb1, L11_21_ptr, work_ld) ||
                                        !colmajor_rect_all_finite(u12_jb1, n_right, U12_right_ptr, work_ld) ||
                                        !colmajor_rect_all_finite(u12_jb2, n_right, U12_bot_ptr, work_ld))) {
                                trailing_c_known_finite = false;
                                const int fb_rc = cpu_trailing_dgemm(
                                    ro.trailing_backend, ro.panel_backend, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                    u12_jb2, n_right, u12_jb1,
                                    -1.0, L11_21_ptr, work_ld, U12_right_ptr, work_ld,
                                    1.0, U12_bot_ptr, work_ld);
                                if (fb_rc != 0) {
                                    err_rc = fb_rc;
                                    break;
                                }
                                prof.trailing_cpu_calls += 1;
                            } else {
                                err_rc = u12_gpu_rc;
                                break;
                            }
                            const uint64_t ttb0 = ozaki_mtl_now_ns();
                            if (panel_trsm_left_lower_unit(
                                    ro.panel_backend, u12_jb2, n_right,
                                    L11_22_ptr, work_ld, U12_bot_ptr, work_ld) != 0) {
                                err_rc = -1;
                                break;
                            }
                            prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ttb0);
                        }
                    }
                }
                if (!strip_done) {
                    trailing_c_known_finite = false;
                    const int rc = cpu_trailing_dgemm(
                        ro.trailing_backend, ro.panel_backend, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        m_rem, jb_next, jb,
                        -1.0,
                        L21_ptr, work_ld,
                        U12_strip_ptr, work_ld,
                        1.0,
                        A_strip_ptr, work_ld);
                    if (rc != 0) {
                        err_rc = rc;
                        break;
                    }
                    prof.trailing_cpu_calls += 1;
                }

                /* 2. Submit the async GPU right-trailing update on columns [k_next+jb_next, N). */
                const uint64_t t_async_enter = ozaki_mtl_now_ns();
                const int sub_rc = l21.submit_right(
                    m_rem, n_right, jb, sub_view(work_buf, k_next, k, work_ld),
                    sub_view(work_buf, k, k_next + jb_next, work_ld),
                    sub_view(work_buf, k_next, k_next + jb_next, work_ld),
                    &gemm_opts, &async_guard.job, trailing_c_known_finite);
                const uint64_t t_gpu_submit = ozaki_mtl_now_ns();

                int next_sub_info = 0;
                bool ran_async_gpu = false;
                int left_swapped_cols = 0;
                bool pivots_rebased = false;
                const auto rebase_next_pivots = [&]() {
                    for (int i = 0; i < jb_next; ++i) {
                        ipiv[k_next + i] += k_next;
                    }
                    pivots_rebased = true;
                };
                if (sub_rc != 0) {
                    trtri_panel_join.wait();
                    trailing_c_known_finite = false;
                    if (sub_rc == -1 &&
                        (!colmajor_rect_all_finite(m_rem, jb, L21_ptr, work_ld) ||
                         !colmajor_rect_all_finite(jb, n_right, U12_right_ptr, work_ld) ||
                         !colmajor_rect_all_finite(m_rem, n_right, A_right_ptr, work_ld))) {
                        /* Intermediate TRSM/trailing overflow left A_right untouched;
                         * fall back to CPU trailing update with zero fake GPU overlap. */
                        const int cpu_rc = cpu_trailing_dgemm(
                            ro.trailing_backend, ro.panel_backend, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            m_rem, n_right, jb,
                            -1.0,
                            L21_ptr, work_ld,
                            U12_right_ptr, work_ld,
                            1.0,
                            A_right_ptr, work_ld);
                        if (cpu_rc != 0) {
                            err_rc = cpu_rc;
                            break;
                        }
                        prof.trailing_cpu_calls += 1;

                        if (trtri_panel_started) {
                            next_sub_info = trtri_panel_sub_info;
                            prof.cpu_panel_ms += ozaki_mtl_ns_to_ms(trtri_panel_e - trtri_panel_s);
                        } else {
                            const uint64_t t_cpu_start = ozaki_mtl_now_ns();
                            next_sub_info = panel_getrf(
                                ro.panel_backend, m_rem, jb_next,
                                A_strip_ptr, work_ld, ipiv + k_next);
                            prof.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_cpu_start);
                        }
                    } else {
                        err_rc = sub_rc;
                        break;
                    }
                } else {
                    prof.trailing_gpu_calls += 1;

                    /* 3. Concurrently factor next panel k_next on CPU (disjoint columns [k_next, k_next+jb_next)) */
                    uint64_t t_cpu_start = 0;
                    uint64_t t_panel_end = 0;
                    if (trtri_panel_started) {
                        trtri_panel_join.wait();
                        next_sub_info = trtri_panel_sub_info;
                        t_cpu_start = trtri_panel_s;
                        t_panel_end = trtri_panel_e;
                        prof.cpu_panel_ms += ozaki_mtl_ns_to_ms(t_panel_end - t_cpu_start);
                        if (trtri_u12_gpu_e > trtri_u12_gpu_s) {
                            const uint64_t ov_s = std::max(trtri_u12_gpu_s, t_cpu_start);
                            const uint64_t ov_e = std::min(trtri_u12_gpu_e, t_panel_end);
                            if (ov_e > ov_s) prof.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
                        }
                    } else {
                        t_cpu_start = ozaki_mtl_now_ns();
                        next_sub_info = panel_getrf_dispatch(
                            ro.panel_backend, m_rem, jb_next,
                            A_strip_ptr, work_ld, ipiv + k_next,
                            lu_fp32_panel_enabled, lu_fp32_min_m);
                        t_panel_end = ozaki_mtl_now_ns();
                        prof.cpu_panel_ms += ozaki_mtl_ns_to_ms(t_panel_end - t_cpu_start);
                    }

                    uint64_t t_cpu_end = t_panel_end;

                    /* Only [0,k) is free of the in-flight update. [k,k_next)
                     * contains its L21 operand, and the right columns contain U12 and C.
                     * When defer_left_laswp is active, keep left swaps completely deferred
                     * to end-of-solve so 18-core GCD swaps never contend with GPU A_right
                     * for unified-memory bandwidth. */
                    int left_swap_rc = 0;
                    if (!defer_left_laswp && early_left_laswp && k > 0 && next_sub_info >= 0 &&
                        gemm_opts.crt_mode != OZAKI_CRT_DF32) {
                        rebase_next_pivots();
                        const uint64_t ts0 = ozaki_mtl_now_ns();
                        left_swap_rc = panel_laswp(ro.panel_backend, k, A_work, work_ld,
                                                   k_next, k_next + jb_next, ipiv);
                        t_cpu_end = ozaki_mtl_now_ns();
                        if (t_panel_end < t_gpu_submit) {
                            t_cpu_start = ts0;
                        }
                        prof.cpu_swap_ms += ozaki_mtl_ns_to_ms(t_cpu_end - ts0);
                        left_swapped_cols = k;
                    }

                    /* Pre-compute W(k_next) = L11(k_next)^{-1} behind in-flight GPU A_right(k)
                     * (100% disjoint from A_right and L2/SLC-hot right after panel_getrf!),
                     * unlocking GPU U12_strip = W * A12_strip_tmp on step k_next. */
                    if (lu_trtri_enabled && lu_trtri_strip_enabled && (lu_trtri_sched != 2) &&
                        cols_aligned_128b && (ro.scale_mode == OZAKI_SCALE_FAST) &&
                        (ro.crt_mode == OZAKI_CRT_LIMB16) &&
                        next_sub_info >= 0 && left_swap_rc == 0 &&
                        (jb_next >= lu_trtri_min_jb)) {
                        const int jb_after = solver_step_nb(
                            ro.adaptive_nb, false, ro.nb, n_right, N, false, ro.s,
                            lu_fp32_panel_enabled);
                        const int n_right_next = n_right - jb_after;
                        const bool next_sched_b =
                            (lu_trtri_sched == 0 && reuse_l21 && (n_right_next >= 4 * jb_after));
                        if (!next_sched_b && (n_right_next >= lu_trtri_min_n) &&
                            (is_apple10 || env_trtri_min_n > 0 || lu_trtri_mode == 1) &&
                            trailing_block_uses_gpu(want_metal, is_apple10, ro, n_right, n_right_next, jb_next, false) &&
                            trailing_block_uses_gpu(want_metal, is_apple10, ro, n_right, jb_after, jb_next, false)) {
                            const int next_w_ld = trtri_w_ld(jb_next);
                            const size_t next_w_elems =
                                static_cast<size_t>(next_w_ld) * static_cast<size_t>(jb_next);
                            const size_t next_strip_bytes =
                                ((static_cast<size_t>(jb_next) * static_cast<size_t>(jb_after) * sizeof(double))
                                 + 127u) & ~size_t{127u};
                            const size_t next_tmp_elems =
                                (next_strip_bytes / sizeof(double)) +
                                static_cast<size_t>(jb_next) * static_cast<size_t>(n_right_next);
                            if (trtri_scratch.ensure(
                                    ozaki_metal_get_device(ctx), next_w_elems, next_tmp_elems)) {
                                const uint64_t tw0 = ozaki_mtl_now_ns();
                                double cond_est = INFINITY;
                                g_trtri_attempted.fetch_add(1, std::memory_order_relaxed);
                                const int w_rc = ozaki_sme_neon_dtrtri_lower_guarded(
                                    jb_next, 1, A_strip_ptr, work_ld,
                                    trtri_scratch.w_ptr(), next_w_ld, lu_trtri_cond, &cond_est);
                                const uint64_t tw1 = ozaki_mtl_now_ns();
                                if (w_rc == 0) {
                                    g_trtri_accepted.fetch_add(1, std::memory_order_relaxed);
                                } else {
                                    g_trtri_rejected.fetch_add(1, std::memory_order_relaxed);
                                }
                                prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(tw1 - tw0);
                                t_cpu_end = tw1;
                                if (t_panel_end < t_gpu_submit && left_swapped_cols == 0) {
                                    t_cpu_start = tw0;
                                }
                                pre_w_valid = true;
                                pre_w_k = k_next;
                                pre_w_jb = jb_next;
                                pre_w_ld = next_w_ld;
                                pre_w_rc = w_rc;
                            }
                        }
                    }

                    /* Opt-in overlapped deferred left-panel dlaswp on [0, k) behind still-in-flight
                     * GPU A_right(k) (OFF by default on unified memory to avoid DRAM contention). */
                    const int ov_lswp_mode = solver_parse_trtri_mode_env("OZAKI_LU_OVERLAP_LEFT_LASWP");
                    if (defer_left_laswp && (ov_lswp_mode == 1) && cols_aligned_128b &&
                        k > 0 && next_sub_info >= 0 && left_swap_rc == 0 &&
                        !deferred_left_panels.empty() && gemm_opts.crt_mode != OZAKI_CRT_DF32) {
                        if (!pivots_rebased) {
                            rebase_next_pivots();
                        }
                        const uint64_t tsl0 = ozaki_mtl_now_ns();
                        catchup_left_panels(k, k_next + jb_next);
                        const uint64_t tsl1 = ozaki_mtl_now_ns();
                        prof.cpu_swap_ms += ozaki_mtl_ns_to_ms(tsl1 - tsl0);
                        t_cpu_end = tsl1;
                        if (t_panel_end < t_gpu_submit && left_swapped_cols == 0 && !pre_w_valid) {
                            t_cpu_start = tsl0;
                        }
                    }

                    /* 4. Drain the job even when the panel or early swap failed. */
                    ozaki_metal_stage_event_t async_evt = {};
                    ozaki_metal_gemm_info_t wait_info = {};
                    wait_info.profile.events = &async_evt;
                    wait_info.profile.event_capacity = 1;
                    bool right_c_nf = false;
                    const int wait_rc = async_guard.wait(&wait_info, &right_c_nf);
                    const uint64_t t_gpu_wait_end = ozaki_mtl_now_ns();

                    if (wait_rc == OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE) {
                        /* Single-CB deferred scaling detected intermediate TRSM/trailing
                         * overflow while leaving GPU slice of A_right untouched; replay on CPU. */
                        trailing_c_known_finite = false;
                        if (prof.trailing_gpu_calls > 0) prof.trailing_gpu_calls -= 1;
                        if (left_swap_rc != 0) {
                            err_rc = -1;
                            break;
                        }
                        const int cpu_rc = cpu_trailing_dgemm(
                            ro.trailing_backend, ro.panel_backend, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            m_rem, n_right, jb,
                            -1.0,
                            L21_ptr, work_ld,
                            U12_right_ptr, work_ld,
                            1.0,
                            A_right_ptr, work_ld);
                        if (cpu_rc != 0) {
                            err_rc = cpu_rc;
                            break;
                        }
                        prof.trailing_cpu_calls += 1;
                    } else {
                        if (wait_rc != 0 || right_c_nf) {
                            trailing_c_known_finite = false;
                        }
                        ran_async_gpu = (wait_rc == 0) && async_job_ran_on_gpu(gemm_opts, wait_info);
                        prof.gpu_trailing_ms += ran_async_gpu
                            ? ozaki_mtl_ns_to_ms(t_gpu_wait_end - t_async_enter)
                            : ozaki_mtl_ns_to_ms(t_gpu_submit - t_async_enter);
                        prof.lookahead_overlap_ms += compute_async_overlap_ms(
                            ran_async_gpu, wait_info,
                            t_gpu_submit, t_cpu_start, t_cpu_end, t_gpu_wait_end);

                        if (wait_rc != 0) {
                            err_rc = wait_rc;
                            break;
                        }
                        if (left_swap_rc != 0) {
                            err_rc = -1;
                            break;
                        }
                    }
                }
                if (next_sub_info < 0) {
                    err_rc = -1;
                    break;
                }
                if (info == 0 && next_sub_info > 0) {
                    info = k_next + next_sub_info;
                }

                /* 5. Apply the next panel pivots to the right columns (or defer right swaps to
                 *    fused split-LASWP behind next step's GPU A_strip) and remaining left columns. */
                if (!pivots_rebased) {
                    rebase_next_pivots();
                }
                {
                    const uint64_t ts0 = ozaki_mtl_now_ns();
                    const int left_start = defer_left_laswp ? k_next : left_swapped_cols;
                    int swap_rc = OZAKI_METAL_LASWP_UNTOUCHED;
                    if (split_laswp_enabled) {
                        swap_rc = 0;
                        if (k_next > left_start) {
                            swap_rc = panel_laswp(ro.panel_backend, k_next - left_start,
                                A_work + static_cast<size_t>(left_start) * ld_sz, work_ld,
                                k_next, k_next + jb_next, ipiv);
                        }
                        if (swap_rc == 0 && n_right > 0) {
                            right_laswp_deferred = true;
                        }
                    } else {
                        /* Keep pivoting on CPU if either trailing update used CPU. */
                        if (use_gpu_right_laswp && is_apple10 && N >= 8192 && n_right >= 1024 &&
                            strip_done && ran_async_gpu && info == 0) {
                            swap_rc = ozaki_metal_laswp_buffer(
                                ctx, work_buf, N, work_ld, left_start, k_next,
                                k_next + jb_next, N, k_next, k_next + jb_next, ipiv);
                            if (swap_rc == OZAKI_METAL_LASWP_UNTOUCHED && jb_next > 1024) {
                                int cur = k_next;
                                const int end_k = k_next + jb_next;
                                swap_rc = 0;
                                while (cur < end_k) {
                                    const int chunk_end = std::min(cur + 1024, end_k);
                                    const int chunk_rc = ozaki_metal_laswp_buffer(
                                        ctx, work_buf, N, work_ld, left_start, k_next,
                                        k_next + jb_next, N, cur, chunk_end, ipiv);
                                    if (chunk_rc == OZAKI_METAL_LASWP_UNTOUCHED) {
                                        if (k_next > left_start) {
                                            swap_rc = panel_laswp(ro.panel_backend, k_next - left_start,
                                                A_work + static_cast<size_t>(left_start) * ld_sz, work_ld,
                                                cur, end_k, ipiv);
                                        }
                                        if (swap_rc == 0) {
                                            swap_rc = panel_laswp(ro.panel_backend, n_right,
                                                A_work + static_cast<size_t>(k_next + jb_next) * ld_sz, work_ld,
                                                cur, end_k, ipiv);
                                        }
                                        break;
                                    }
                                    if (chunk_rc != 0) {
                                        swap_rc = chunk_rc;
                                        break;
                                    }
                                    cur = chunk_end;
                                }
                            }
                        }
                        if (swap_rc == OZAKI_METAL_LASWP_UNTOUCHED) {
                            swap_rc = 0;
                            if (k_next > left_start) {
                                swap_rc = panel_laswp(ro.panel_backend, k_next - left_start,
                                    A_work + static_cast<size_t>(left_start) * ld_sz, work_ld,
                                    k_next, k_next + jb_next, ipiv);
                            }
                            if (swap_rc == 0) {
                                swap_rc = panel_laswp(ro.panel_backend, n_right,
                                    A_work + static_cast<size_t>(k_next + jb_next) * ld_sz, work_ld,
                                    k_next, k_next + jb_next, ipiv);
                            }
                        }
                    }
                    if (swap_rc != 0) {
                        err_rc = swap_rc;
                        break;
                    }
                    prof.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts0);
                }
                panel_already_factored = true;
            } else {
                double *L21_ptr = A_work + static_cast<size_t>(k_next) + static_cast<size_t>(k) * ld_sz;
                double *U12_ptr = A_work + static_cast<size_t>(k) + static_cast<size_t>(k_next) * ld_sz;
                double *A22_ptr = A_work + static_cast<size_t>(k_next) + static_cast<size_t>(k_next) * ld_sz;
                const bool use_gpu_full = (work_buf != nil) &&
                    trailing_block_uses_gpu(want_metal, is_apple10, ro, m_rem, n_rem, jb, false);
                bool full_done = false;
                if (use_gpu_full) {
                    const uint64_t tg0 = ozaki_mtl_now_ns();
                    bool full_c_nf = false;
                    const int rc = ozaki_metal_dgemm_blas_buffers_sync(
                        ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        m_rem, n_rem, jb,
                        -1.0,
                        sub_view(work_buf, k_next, k, work_ld),
                        sub_view(work_buf, k, k_next, work_ld),
                        1.0,
                        sub_view(work_buf, k_next, k_next, work_ld),
                        &gemm_opts, nullptr, trailing_c_known_finite, &full_c_nf);
                    if (rc == 0) {
                        prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tg0);
                        prof.trailing_gpu_calls += 1;
                        if (full_c_nf) trailing_c_known_finite = false;
                        full_done = true;
                    } else if (!(rc == -1 &&
                                 (!colmajor_rect_all_finite(m_rem, jb, L21_ptr, work_ld) ||
                                  !colmajor_rect_all_finite(jb, n_rem, U12_ptr, work_ld) ||
                                  !colmajor_rect_all_finite(m_rem, n_rem, A22_ptr, work_ld)))) {
                        err_rc = rc;
                        break;
                    }
                }
                if (!full_done) {
                    trailing_c_known_finite = false;
                    const int rc = cpu_trailing_dgemm(
                        ro.trailing_backend, ro.panel_backend, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                        m_rem, n_rem, jb,
                        -1.0,
                        L21_ptr, work_ld,
                        U12_ptr, work_ld,
                        1.0,
                        A22_ptr, work_ld);
                    if (rc != 0) {
                        err_rc = rc;
                        break;
                    }
                    prof.trailing_cpu_calls += 1;
                }
            }

            k += jb;
        }

        if (err_rc == 0 && defer_left_laswp && !deferred_left_panels.empty()) {
            const uint64_t ts_left = ozaki_mtl_now_ns();
            catchup_left_panels(N, N);
            prof.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts_left);
        }

        if (err_rc == 0) {
            arena.copy_back(N, A, lda, false);
        }
    }

    if (err_rc != 0) {
        return err_rc;
    }

    prof.actual_trailing_backend = resolve_actual_trailing_backend(
        ro.trailing_backend, ro.panel_backend, prof.trailing_gpu_calls, prof.trailing_cpu_calls);
    prof.total_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total_start);
    if (out_profile) {
        *out_profile = prof;
    }
    return info;
}

int ozaki_metal_dgetrf(
    ozaki_metal_ctx_t *ctx, int N, double *A, int lda, int *ipiv,
    const ozaki_solver_options_t *opts, ozaki_solver_profile_t *out_profile) {
    return dgetrf_impl(ctx, N, A, lda, ipiv, opts, out_profile, false);
}

/* Check factor/RHS disjointness before LU applies any row pivots. */
static bool backsolve_matrices_disjoint(
    int N, int nrhs, const double *factor, int lda, const double *B, int ldb) {
    size_t factor_span, rhs_prefix;
    const size_t column_bytes = static_cast<size_t>(N) * sizeof(double);
    if (!checked_colmajor_active_span_bytes(N, lda, factor_span) ||
        !checked_matrix_bytes(ldb, nrhs - 1, rhs_prefix) ||
        rhs_prefix > SIZE_MAX - column_bytes) {
        return false;
    }
    uintptr_t a = reinterpret_cast<uintptr_t>(factor);
    uintptr_t b = reinterpret_cast<uintptr_t>(B);
    const size_t rhs_span = rhs_prefix + column_bytes;
    if (factor_span > UINTPTR_MAX - a || rhs_span > UINTPTR_MAX - b) return false;
    if (a + factor_span <= b || b + rhs_span <= a) return true;

    int i = 0, j = 0;
    for (;;) {
        if (a + column_bytes <= b) {
            if (++i == N) return true;
            a += static_cast<size_t>(lda) * sizeof(double);
        } else if (b + column_bytes <= a) {
            if (++j == nrhs) return true;
            b += static_cast<size_t>(ldb) * sizeof(double);
        } else {
            return false;
        }
    }
}

/* ============================================================================
 * Fast Blocked Parallel NEON Small-nrhs (nrhs <= 8) Triangular Solvers & GEMV
 * Eliminates single-threaded dtrsv bottleneck in dgetrs / dpotrs / IR sweeps
 * (342ms -> ~12-18ms at N=16384 by streaming at full unified-memory bandwidth).
 * ============================================================================ */

static void neon_gemv_sub_col_block(
    int rows, int kb, int nrhs,
    const double *A, size_t lda,
    const double *X, size_t ldx,
    double *Y, size_t ldy) {
    if (rows <= 0 || kb <= 0 || nrhs <= 0) return;
    const size_t rows_sz = static_cast<size_t>(rows);
    const size_t nchunks = (rows >= 512 && kb >= 16) ? 16u : 1u;
    const auto run_strip = [&](int r0, int r1) {
        if (r0 >= r1) return;
        for (int c = 0; c < nrhs; ++c) {
            const double *xc = X + static_cast<size_t>(c) * ldx;
            double *yc = Y + static_cast<size_t>(c) * ldy;
            int j = 0;
            for (; j + 3 < kb; j += 4) {
                const double x0 = xc[j];
                const double x1 = xc[j + 1];
                const double x2 = xc[j + 2];
                const double x3 = xc[j + 3];
                const double *c0 = A + static_cast<size_t>(j) * lda;
                const double *c1 = c0 + lda;
                const double *c2 = c1 + lda;
                const double *c3 = c2 + lda;
                int i = r0;
#if defined(__APPLE__) && defined(__aarch64__)
                const float64x2_t vx0 = vdupq_n_f64(x0);
                const float64x2_t vx1 = vdupq_n_f64(x1);
                const float64x2_t vx2 = vdupq_n_f64(x2);
                const float64x2_t vx3 = vdupq_n_f64(x3);
                for (; i + 3 < r1; i += 4) {
                    float64x2_t y0 = vld1q_f64(yc + i);
                    float64x2_t y1 = vld1q_f64(yc + i + 2);
                    y0 = vfmsq_f64(y0, vld1q_f64(c0 + i),     vx0);
                    y1 = vfmsq_f64(y1, vld1q_f64(c0 + i + 2), vx0);
                    y0 = vfmsq_f64(y0, vld1q_f64(c1 + i),     vx1);
                    y1 = vfmsq_f64(y1, vld1q_f64(c1 + i + 2), vx1);
                    y0 = vfmsq_f64(y0, vld1q_f64(c2 + i),     vx2);
                    y1 = vfmsq_f64(y1, vld1q_f64(c2 + i + 2), vx2);
                    y0 = vfmsq_f64(y0, vld1q_f64(c3 + i),     vx3);
                    y1 = vfmsq_f64(y1, vld1q_f64(c3 + i + 2), vx3);
                    vst1q_f64(yc + i, y0);
                    vst1q_f64(yc + i + 2, y1);
                }
                for (; i + 1 < r1; i += 2) {
                    float64x2_t y0 = vld1q_f64(yc + i);
                    y0 = vfmsq_f64(y0, vld1q_f64(c0 + i), vx0);
                    y0 = vfmsq_f64(y0, vld1q_f64(c1 + i), vx1);
                    y0 = vfmsq_f64(y0, vld1q_f64(c2 + i), vx2);
                    y0 = vfmsq_f64(y0, vld1q_f64(c3 + i), vx3);
                    vst1q_f64(yc + i, y0);
                }
#endif
                for (; i < r1; ++i) {
                    double v = yc[i];
                    v = std::fma(-c0[i], x0, v);
                    v = std::fma(-c1[i], x1, v);
                    v = std::fma(-c2[i], x2, v);
                    v = std::fma(-c3[i], x3, v);
                    yc[i] = v;
                }
            }
            for (; j < kb; ++j) {
                const double xj = xc[j];
                if (xj == 0.0) continue;
                const double *col = A + static_cast<size_t>(j) * lda;
                int i = r0;
#if defined(__APPLE__) && defined(__aarch64__)
                const float64x2_t vx = vdupq_n_f64(xj);
                for (; i + 3 < r1; i += 4) {
                    vst1q_f64(yc + i,     vfmsq_f64(vld1q_f64(yc + i),     vld1q_f64(col + i),     vx));
                    vst1q_f64(yc + i + 2, vfmsq_f64(vld1q_f64(yc + i + 2), vld1q_f64(col + i + 2), vx));
                }
                for (; i + 1 < r1; i += 2) {
                    vst1q_f64(yc + i, vfmsq_f64(vld1q_f64(yc + i), vld1q_f64(col + i), vx));
                }
#endif
                for (; i < r1; ++i) {
                    yc[i] = std::fma(-col[i], xj, yc[i]);
                }
            }
        }
    };
    if (nchunks == 1u) {
        run_strip(0, rows);
    } else {
        ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
            const int r0 = static_cast<int>((rows_sz * ch) / nchunks);
            const int r1 = static_cast<int>((rows_sz * (ch + 1u)) / nchunks);
            run_strip(r0, r1);
        });
    }
}

static void neon_gemv_trans_sub_col_block(
    int rows, int kb, int nrhs,
    const double *A, size_t lda,
    const double *X, size_t ldx,
    double *Y, size_t ldy) {
    if (rows <= 0 || kb <= 0 || nrhs <= 0) return;
    const size_t kb_sz = static_cast<size_t>(kb);
    const size_t nchunks = (rows >= 512 && kb >= 32) ? 16u : 1u;
    const auto run_cols = [&](int j0, int j1) {
        for (int j = j0; j < j1; ++j) {
            const double *col = A + static_cast<size_t>(j) * lda;
            for (int c = 0; c < nrhs; ++c) {
                const double *xc = X + static_cast<size_t>(c) * ldx;
                double sum = 0.0;
                int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
                float64x2_t d0 = vdupq_n_f64(0.0);
                float64x2_t d1 = vdupq_n_f64(0.0);
                float64x2_t d2 = vdupq_n_f64(0.0);
                float64x2_t d3 = vdupq_n_f64(0.0);
                for (; i + 7 < rows; i += 8) {
                    d0 = vfmaq_f64(d0, vld1q_f64(col + i),     vld1q_f64(xc + i));
                    d1 = vfmaq_f64(d1, vld1q_f64(col + i + 2), vld1q_f64(xc + i + 2));
                    d2 = vfmaq_f64(d2, vld1q_f64(col + i + 4), vld1q_f64(xc + i + 4));
                    d3 = vfmaq_f64(d3, vld1q_f64(col + i + 6), vld1q_f64(xc + i + 6));
                }
                for (; i + 1 < rows; i += 2) {
                    d0 = vfmaq_f64(d0, vld1q_f64(col + i), vld1q_f64(xc + i));
                }
                const float64x2_t s01 = vaddq_f64(vaddq_f64(d0, d1), vaddq_f64(d2, d3));
                sum = vgetq_lane_f64(s01, 0) + vgetq_lane_f64(s01, 1);
#endif
                for (; i < rows; ++i) {
                    sum = std::fma(col[i], xc[i], sum);
                }
                Y[static_cast<size_t>(c) * ldy + static_cast<size_t>(j)] -= sum;
            }
        }
    };
    if (nchunks == 1u) {
        run_cols(0, kb);
    } else {
        ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
            const int j0 = static_cast<int>((kb_sz * ch) / nchunks);
            const int j1 = static_cast<int>((kb_sz * (ch + 1u)) / nchunks);
            run_cols(j0, j1);
        });
    }
}

struct SolverTeamBarrier {
    alignas(128) std::atomic<int> count{0};
    alignas(128) std::atomic<int> sense{0};
    int nthreads = 1;

    void wait_n(int &local_sense, int nt) {
        if (nt <= 1) return;
        const int target = !local_sense;
        local_sense = target;
        if (count.fetch_add(1, std::memory_order_acq_rel) + 1 == nt) {
            count.store(0, std::memory_order_relaxed);
            sense.store(target, std::memory_order_release);
        } else {
            unsigned spins = 0;
            while (sense.load(std::memory_order_acquire) != target) {
                if (spins < 4096u) {
                    ++spins;
#if defined(__aarch64__)
                    __asm__ volatile("yield" ::: "memory");
#endif
                } else if (spins < 32768u) {
                    ++spins;
                    sched_yield();
                } else {
                    usleep(50);
                }
            }
        }
    }

    void wait(int &local_sense) {
        wait_n(local_sense, nthreads);
    }
};

struct ReusableDoubleScratch {
    std::atomic<bool> busy{false};
    double *ptr = nullptr;
    size_t cap = 0;

    ~ReusableDoubleScratch() {
        std::free(ptr);
        ptr = nullptr;
        cap = 0;
    }

    double *acquire(size_t need, bool &borrowed) {
        borrowed = false;
        if (need == 0 || need > SIZE_MAX / sizeof(double)) return nullptr;
        if (!busy.exchange(true, std::memory_order_acq_rel)) {
            if (cap < need) {
                void *mem = nullptr;
                if (posix_memalign(&mem, 64u, need * sizeof(double)) != 0 || !mem) {
                    busy.store(false, std::memory_order_release);
                    return nullptr;
                }
                std::free(ptr);
                ptr = static_cast<double *>(mem);
                cap = need;
            }
            borrowed = true;
            return ptr;
        }
        void *mem = nullptr;
        if (posix_memalign(&mem, 64u, need * sizeof(double)) != 0 || !mem) return nullptr;
        return static_cast<double *>(mem);
    }

    void release(double *p, bool borrowed) {
        if (borrowed) {
            busy.store(false, std::memory_order_release);
        } else {
            std::free(p);
        }
    }
};

static ReusableDoubleScratch g_fast_trsm_scratch;

/* Full-column 4-column unrolled NEON accumulator (+=, NO memset, NO row tiling):
 * y_loc[0..rows, c] += sum_{j=j0}^{j1-1} A[0..rows, j] * X[j, c].
 * Matches the 236+ GB/s full-column streaming inner loop with zero prefetch restarts! */
static inline void neon_gemv_col_accum_add_4col(
    int rows, int j0, int j1, int nrhs,
    const double *A, size_t lda,
    const double *X, size_t ldx,
    double *y_loc, size_t ldy) {
    if (rows <= 0 || j0 >= j1 || nrhs <= 0) return;
    for (int c = 0; c < nrhs; ++c) {
        const double *xc = X + static_cast<size_t>(c) * ldx;
        double *yc = y_loc + static_cast<size_t>(c) * ldy;
        int j = j0;
        for (; j + 3 < j1; j += 4) {
            const double x0 = xc[j];
            const double x1 = xc[j + 1];
            const double x2 = xc[j + 2];
            const double x3 = xc[j + 3];
            const double *c0 = A + static_cast<size_t>(j) * lda;
            const double *c1 = c0 + lda;
            const double *c2 = c1 + lda;
            const double *c3 = c2 + lda;
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float64x2_t vx0 = vdupq_n_f64(x0);
            const float64x2_t vx1 = vdupq_n_f64(x1);
            const float64x2_t vx2 = vdupq_n_f64(x2);
            const float64x2_t vx3 = vdupq_n_f64(x3);
            for (; i + 7 < rows; i += 8) {
                float64x2_t y0 = vld1q_f64(yc + i);
                float64x2_t y1 = vld1q_f64(yc + i + 2);
                float64x2_t y2 = vld1q_f64(yc + i + 4);
                float64x2_t y3 = vld1q_f64(yc + i + 6);
                y0 = vfmaq_f64(y0, vld1q_f64(c0 + i),     vx0);
                y1 = vfmaq_f64(y1, vld1q_f64(c0 + i + 2), vx0);
                y2 = vfmaq_f64(y2, vld1q_f64(c0 + i + 4), vx0);
                y3 = vfmaq_f64(y3, vld1q_f64(c0 + i + 6), vx0);
                y0 = vfmaq_f64(y0, vld1q_f64(c1 + i),     vx1);
                y1 = vfmaq_f64(y1, vld1q_f64(c1 + i + 2), vx1);
                y2 = vfmaq_f64(y2, vld1q_f64(c1 + i + 4), vx1);
                y3 = vfmaq_f64(y3, vld1q_f64(c1 + i + 6), vx1);
                y0 = vfmaq_f64(y0, vld1q_f64(c2 + i),     vx2);
                y1 = vfmaq_f64(y1, vld1q_f64(c2 + i + 2), vx2);
                y2 = vfmaq_f64(y2, vld1q_f64(c2 + i + 4), vx2);
                y3 = vfmaq_f64(y3, vld1q_f64(c2 + i + 6), vx2);
                y0 = vfmaq_f64(y0, vld1q_f64(c3 + i),     vx3);
                y1 = vfmaq_f64(y1, vld1q_f64(c3 + i + 2), vx3);
                y2 = vfmaq_f64(y2, vld1q_f64(c3 + i + 4), vx3);
                y3 = vfmaq_f64(y3, vld1q_f64(c3 + i + 6), vx3);
                vst1q_f64(yc + i,     y0);
                vst1q_f64(yc + i + 2, y1);
                vst1q_f64(yc + i + 4, y2);
                vst1q_f64(yc + i + 6, y3);
            }
            for (; i + 1 < rows; i += 2) {
                float64x2_t y0 = vld1q_f64(yc + i);
                y0 = vfmaq_f64(y0, vld1q_f64(c0 + i), vx0);
                y0 = vfmaq_f64(y0, vld1q_f64(c1 + i), vx1);
                y0 = vfmaq_f64(y0, vld1q_f64(c2 + i), vx2);
                y0 = vfmaq_f64(y0, vld1q_f64(c3 + i), vx3);
                vst1q_f64(yc + i, y0);
            }
#endif
            for (; i < rows; ++i) {
                double v = yc[i];
                v = std::fma(c0[i], x0, v);
                v = std::fma(c1[i], x1, v);
                v = std::fma(c2[i], x2, v);
                v = std::fma(c3[i], x3, v);
                yc[i] = v;
            }
        }
        for (; j < j1; ++j) {
            const double xj = xc[j];
            if (xj == 0.0) continue;
            const double *col = A + static_cast<size_t>(j) * lda;
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float64x2_t vx = vdupq_n_f64(xj);
            for (; i + 3 < rows; i += 4) {
                vst1q_f64(yc + i,     vfmaq_f64(vld1q_f64(yc + i),     vld1q_f64(col + i),     vx));
                vst1q_f64(yc + i + 2, vfmaq_f64(vld1q_f64(yc + i + 2), vld1q_f64(col + i + 2), vx));
            }
            for (; i + 1 < rows; i += 2) {
                vst1q_f64(yc + i, vfmaq_f64(vld1q_f64(yc + i), vld1q_f64(col + i), vx));
            }
#endif
            for (; i < rows; ++i) {
                yc[i] = std::fma(col[i], xj, yc[i]);
            }
        }
    }
}

static inline void neon_reduce_sub_rows(
    int r0, int r1, int nrhs, int nthreads,
    const double *y_parts, size_t part_stride, size_t ldy,
    double *B_out, size_t ldb) {
    if (r0 >= r1 || nrhs <= 0) return;
    for (int c = 0; c < nrhs; ++c) {
        double *bc = B_out + static_cast<size_t>(c) * ldb;
        const double *yp_c = y_parts + static_cast<size_t>(c) * ldy;
        int i = r0;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; i + 3 < r1; i += 4) {
            float64x2_t s0 = vld1q_f64(yp_c + i);
            float64x2_t s1 = vld1q_f64(yp_c + i + 2);
            for (int t = 1; t < nthreads; ++t) {
                const double *yt = yp_c + static_cast<size_t>(t) * part_stride + static_cast<size_t>(i);
                s0 = vaddq_f64(s0, vld1q_f64(yt));
                s1 = vaddq_f64(s1, vld1q_f64(yt + 2));
            }
            vst1q_f64(bc + i,     vsubq_f64(vld1q_f64(bc + i),     s0));
            vst1q_f64(bc + i + 2, vsubq_f64(vld1q_f64(bc + i + 2), s1));
        }
        for (; i + 1 < r1; i += 2) {
            float64x2_t s0 = vld1q_f64(yp_c + i);
            for (int t = 1; t < nthreads; ++t) {
                s0 = vaddq_f64(s0, vld1q_f64(yp_c + static_cast<size_t>(t) * part_stride + static_cast<size_t>(i)));
            }
            vst1q_f64(bc + i, vsubq_f64(vld1q_f64(bc + i), s0));
        }
#endif
        for (; i < r1; ++i) {
            double s = yp_c[i];
            for (int t = 1; t < nthreads; ++t) {
                s += yp_c[static_cast<size_t>(t) * part_stride + static_cast<size_t>(i)];
            }
            bc[i] -= s;
        }
    }
}

/* 4-column unrolled transpose GEMV dot update: Y[j, c] -= sum_i A[i, j] * X[i, c].
 * Reads X once per 4 full contiguous columns for peak LPDDR5X bandwidth (>220 GB/s). */
static inline void neon_gemv_trans_sub_col_range(
    int j0, int j1, int rows, int nrhs,
    const double *A, size_t lda,
    const double *X, size_t ldx,
    double *Y, size_t ldy) {
    if (j0 >= j1 || rows <= 0 || nrhs <= 0) return;
    for (int c = 0; c < nrhs; ++c) {
        const double *xc = X + static_cast<size_t>(c) * ldx;
        double *yc = Y + static_cast<size_t>(c) * ldy;
        int j = j0;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; j + 3 < j1; j += 4) {
            const double *c0 = A + static_cast<size_t>(j) * lda;
            const double *c1 = c0 + lda;
            const double *c2 = c1 + lda;
            const double *c3 = c2 + lda;
            float64x2_t d0a = vdupq_n_f64(0.0), d0b = vdupq_n_f64(0.0);
            float64x2_t d1a = vdupq_n_f64(0.0), d1b = vdupq_n_f64(0.0);
            float64x2_t d2a = vdupq_n_f64(0.0), d2b = vdupq_n_f64(0.0);
            float64x2_t d3a = vdupq_n_f64(0.0), d3b = vdupq_n_f64(0.0);
            int i = 0;
            for (; i + 3 < rows; i += 4) {
                const float64x2_t xa = vld1q_f64(xc + i);
                const float64x2_t xb = vld1q_f64(xc + i + 2);
                d0a = vfmaq_f64(d0a, vld1q_f64(c0 + i), xa);
                d0b = vfmaq_f64(d0b, vld1q_f64(c0 + i + 2), xb);
                d1a = vfmaq_f64(d1a, vld1q_f64(c1 + i), xa);
                d1b = vfmaq_f64(d1b, vld1q_f64(c1 + i + 2), xb);
                d2a = vfmaq_f64(d2a, vld1q_f64(c2 + i), xa);
                d2b = vfmaq_f64(d2b, vld1q_f64(c2 + i + 2), xb);
                d3a = vfmaq_f64(d3a, vld1q_f64(c3 + i), xa);
                d3b = vfmaq_f64(d3b, vld1q_f64(c3 + i + 2), xb);
            }
            for (; i + 1 < rows; i += 2) {
                const float64x2_t xa = vld1q_f64(xc + i);
                d0a = vfmaq_f64(d0a, vld1q_f64(c0 + i), xa);
                d1a = vfmaq_f64(d1a, vld1q_f64(c1 + i), xa);
                d2a = vfmaq_f64(d2a, vld1q_f64(c2 + i), xa);
                d3a = vfmaq_f64(d3a, vld1q_f64(c3 + i), xa);
            }
            double s0 = vaddvq_f64(vaddq_f64(d0a, d0b));
            double s1 = vaddvq_f64(vaddq_f64(d1a, d1b));
            double s2 = vaddvq_f64(vaddq_f64(d2a, d2b));
            double s3 = vaddvq_f64(vaddq_f64(d3a, d3b));
            for (; i < rows; ++i) {
                const double xv = xc[i];
                s0 = std::fma(c0[i], xv, s0);
                s1 = std::fma(c1[i], xv, s1);
                s2 = std::fma(c2[i], xv, s2);
                s3 = std::fma(c3[i], xv, s3);
            }
            yc[j]     -= s0;
            yc[j + 1] -= s1;
            yc[j + 2] -= s2;
            yc[j + 3] -= s3;
        }
#endif
        for (; j < j1; ++j) {
            const double *col = A + static_cast<size_t>(j) * lda;
            double sum = 0.0;
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            float64x2_t d0 = vdupq_n_f64(0.0);
            float64x2_t d1 = vdupq_n_f64(0.0);
            float64x2_t d2 = vdupq_n_f64(0.0);
            float64x2_t d3 = vdupq_n_f64(0.0);
            for (; i + 7 < rows; i += 8) {
                d0 = vfmaq_f64(d0, vld1q_f64(col + i),     vld1q_f64(xc + i));
                d1 = vfmaq_f64(d1, vld1q_f64(col + i + 2), vld1q_f64(xc + i + 2));
                d2 = vfmaq_f64(d2, vld1q_f64(col + i + 4), vld1q_f64(xc + i + 4));
                d3 = vfmaq_f64(d3, vld1q_f64(col + i + 6), vld1q_f64(xc + i + 6));
            }
            for (; i + 1 < rows; i += 2) {
                d0 = vfmaq_f64(d0, vld1q_f64(col + i), vld1q_f64(xc + i));
            }
            const float64x2_t s01 = vaddq_f64(vaddq_f64(d0, d1), vaddq_f64(d2, d3));
            sum = vgetq_lane_f64(s01, 0) + vgetq_lane_f64(s01, 1);
#endif
            for (; i < rows; ++i) {
                sum = std::fma(col[i], xc[i], sum);
            }
            yc[j] -= sum;
        }
    }
}

static inline void solve_diag_lower_block(
    int kb, int nrhs, const double *L11, size_t ldl_sz,
    double *B1, size_t ldb_sz, bool unit_diag) {
    for (int c = 0; c < nrhs; ++c) {
        double *bc = B1 + static_cast<size_t>(c) * ldb_sz;
        for (int j = 0; j < kb; ++j) {
            const double *col = L11 + static_cast<size_t>(j) * ldl_sz;
            double xj = bc[j];
            if (!unit_diag) {
                const double diag = col[j];
                xj = (std::fabs(diag) >= 1e-300) ? (xj * (1.0 / diag)) : (xj / diag);
                bc[j] = xj;
            }
            if (xj == 0.0 || j + 1 >= kb) continue;
            int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float64x2_t vx = vdupq_n_f64(xj);
            for (; i + 3 < kb; i += 4) {
                vst1q_f64(bc + i,     vfmsq_f64(vld1q_f64(bc + i),     vld1q_f64(col + i),     vx));
                vst1q_f64(bc + i + 2, vfmsq_f64(vld1q_f64(bc + i + 2), vld1q_f64(col + i + 2), vx));
            }
            for (; i + 1 < kb; i += 2) {
                vst1q_f64(bc + i, vfmsq_f64(vld1q_f64(bc + i), vld1q_f64(col + i), vx));
            }
#endif
            for (; i < kb; ++i) {
                bc[i] = std::fma(-col[i], xj, bc[i]);
            }
        }
    }
}

static inline void solve_diag_upper_block(
    int kb, int nrhs, const double *U11, size_t ldu_sz,
    double *B1, size_t ldb_sz) {
    for (int c = 0; c < nrhs; ++c) {
        double *bc = B1 + static_cast<size_t>(c) * ldb_sz;
        for (int j = kb - 1; j >= 0; --j) {
            const double *col = U11 + static_cast<size_t>(j) * ldu_sz;
            const double diag = col[j];
            const double xj = (std::fabs(diag) >= 1e-300) ? (bc[j] * (1.0 / diag)) : (bc[j] / diag);
            bc[j] = xj;
            if (xj == 0.0 || j == 0) continue;
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float64x2_t vx = vdupq_n_f64(xj);
            for (; i + 3 < j; i += 4) {
                vst1q_f64(bc + i,     vfmsq_f64(vld1q_f64(bc + i),     vld1q_f64(col + i),     vx));
                vst1q_f64(bc + i + 2, vfmsq_f64(vld1q_f64(bc + i + 2), vld1q_f64(col + i + 2), vx));
            }
            for (; i + 1 < j; i += 2) {
                vst1q_f64(bc + i, vfmsq_f64(vld1q_f64(bc + i), vld1q_f64(col + i), vx));
            }
#endif
            for (; i < j; ++i) {
                bc[i] = std::fma(-col[i], xj, bc[i]);
            }
        }
    }
}

static inline void solve_diag_lower_trans_block(
    int kb, int nrhs, const double *L11, size_t ldl_sz,
    double *B1, size_t ldb_sz) {
    for (int c = 0; c < nrhs; ++c) {
        double *bc = B1 + static_cast<size_t>(c) * ldb_sz;
        for (int j = kb - 1; j >= 0; --j) {
            const double *col = L11 + static_cast<size_t>(j) * ldl_sz;
            double sum = 0.0;
            int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            float64x2_t d0 = vdupq_n_f64(0.0);
            float64x2_t d1 = vdupq_n_f64(0.0);
            for (; i + 3 < kb; i += 4) {
                d0 = vfmaq_f64(d0, vld1q_f64(col + i),     vld1q_f64(bc + i));
                d1 = vfmaq_f64(d1, vld1q_f64(col + i + 2), vld1q_f64(bc + i + 2));
            }
            for (; i + 1 < kb; i += 2) {
                d0 = vfmaq_f64(d0, vld1q_f64(col + i), vld1q_f64(bc + i));
            }
            const float64x2_t d = vaddq_f64(d0, d1);
            sum = vgetq_lane_f64(d, 0) + vgetq_lane_f64(d, 1);
#endif
            for (; i < kb; ++i) {
                sum = std::fma(col[i], bc[i], sum);
            }
            const double diag = col[j];
            const double rhs = bc[j] - sum;
            bc[j] = (std::fabs(diag) >= 1e-300) ? (rhs * (1.0 / diag)) : (rhs / diag);
        }
    }
}

struct FastTrsmTeamCtx {
    int N;
    int nrhs;
    int nb;
    int mode; /* 0 = lower, 1 = upper, 2 = lower_trans */
    bool unit_diag;
    const double *T;
    size_t ldt_sz;
    double *B;
    size_t ldb_sz;
    double *y_parts;
    size_t part_stride;
    size_t y_ld;
    alignas(128) std::atomic<int> col_cursor[2];
    SolverTeamBarrier bar;
};

static inline int fast_trsm_select_nb(int N, int nthreads, int mode = 0) {
    (void)nthreads;
    (void)mode;
    const int env_nb = solver_parse_pos_env_nb("OZAKI_FAST_TRSM_NB");
    if (env_nb >= 32 && env_nb <= 2048) return env_nb;
    return (N >= 2048) ? 72 : 128;
}

static void fast_trsm_team_worker(int tid, int nthreads, void *opaque) {
    FastTrsmTeamCtx *ctx = static_cast<FastTrsmTeamCtx *>(opaque);
    const int N = ctx->N;
    const int nrhs = ctx->nrhs;
    const int nb = ctx->nb;
    const double *T = ctx->T;
    const size_t ldt_sz = ctx->ldt_sz;
    double *B = ctx->B;
    const size_t ldb_sz = ctx->ldb_sz;
    double *y_parts = ctx->y_parts;
    const size_t part_stride = ctx->part_stride;
    const size_t y_ld = ctx->y_ld;
    int local_sense = 0;

    if (ctx->mode == 0) {
        /* Lazy column-partitioned streaming: zero y_parts[tid] ONCE; reduce ONLY the next kb rows! */
        double *y_my = y_parts + static_cast<size_t>(tid) * part_stride;
        for (int c = 0; c < nrhs; ++c) {
            std::memset(y_my + static_cast<size_t>(c) * y_ld, 0, static_cast<size_t>(N) * sizeof(double));
        }
        const int kb0 = std::min(nb, N);
        if (tid == 0) {
            solve_diag_lower_block(kb0, nrhs, T, ldt_sz, B, ldb_sz, ctx->unit_diag);
            ctx->col_cursor[0].store(0, std::memory_order_relaxed);
        }
        for (int k = 0, step = 0; k < N; k += nb, ++step) {
            const int kb = std::min(nb, N - k);
            const int next_k = k + kb;
            const int m_rem = N - next_k;
            ctx->bar.wait_n(local_sense, nthreads);
            if (m_rem <= 0) break;

            const int cslot = step & 1;
            const double *M_blk = T + static_cast<size_t>(k) * ldt_sz + static_cast<size_t>(next_k);
            const double *X_blk = B + static_cast<size_t>(k);
            double *y_dst = y_my + static_cast<size_t>(next_k);
            for (;;) {
                const int j0 = ctx->col_cursor[cslot].fetch_add(4, std::memory_order_relaxed);
                if (j0 >= kb) break;
                const int j1 = std::min(j0 + 4, kb);
                neon_gemv_col_accum_add_4col(
                    m_rem, j0, j1, nrhs, M_blk, ldt_sz, X_blk, ldb_sz, y_dst, y_ld);
            }
            ctx->bar.wait_n(local_sense, nthreads);

            if (tid == 0) {
                const int next_kb = std::min(nb, m_rem);
                neon_reduce_sub_rows(
                    next_k, next_k + next_kb, nrhs, nthreads, y_parts, part_stride, y_ld, B, ldb_sz);
                solve_diag_lower_block(
                    next_kb, nrhs,
                    T + static_cast<size_t>(next_k) * ldt_sz + static_cast<size_t>(next_k), ldt_sz,
                    B + static_cast<size_t>(next_k), ldb_sz, ctx->unit_diag);
                ctx->col_cursor[(step + 1) & 1].store(0, std::memory_order_relaxed);
            }
        }
    } else if (ctx->mode == 1) {
        double *y_my = y_parts + static_cast<size_t>(tid) * part_stride;
        for (int c = 0; c < nrhs; ++c) {
            std::memset(y_my + static_cast<size_t>(c) * y_ld, 0, static_cast<size_t>(N) * sizeof(double));
        }
        const int k_start = ((N - 1) / nb) * nb;
        const int kb0 = N - k_start;
        if (tid == 0) {
            solve_diag_upper_block(
                kb0, nrhs,
                T + static_cast<size_t>(k_start) * ldt_sz + static_cast<size_t>(k_start), ldt_sz,
                B + static_cast<size_t>(k_start), ldb_sz);
            ctx->col_cursor[0].store(0, std::memory_order_relaxed);
        }
        for (int k = k_start, step = 0; k >= 0; k -= nb, ++step) {
            const int kb = std::min(nb, N - k);
            ctx->bar.wait_n(local_sense, nthreads);
            if (k <= 0) break;

            const int cslot = step & 1;
            const double *M_blk = T + static_cast<size_t>(k) * ldt_sz;
            const double *X_blk = B + static_cast<size_t>(k);
            for (;;) {
                const int j0 = ctx->col_cursor[cslot].fetch_add(4, std::memory_order_relaxed);
                if (j0 >= kb) break;
                const int j1 = std::min(j0 + 4, kb);
                neon_gemv_col_accum_add_4col(
                    k, j0, j1, nrhs, M_blk, ldt_sz, X_blk, ldb_sz, y_my, y_ld);
            }
            ctx->bar.wait_n(local_sense, nthreads);

            if (tid == 0) {
                const int next_k = k - nb;
                neon_reduce_sub_rows(
                    next_k, k, nrhs, nthreads, y_parts, part_stride, y_ld, B, ldb_sz);
                solve_diag_upper_block(
                    nb, nrhs,
                    T + static_cast<size_t>(next_k) * ldt_sz + static_cast<size_t>(next_k), ldt_sz,
                    B + static_cast<size_t>(next_k), ldb_sz);
                ctx->col_cursor[(step + 1) & 1].store(0, std::memory_order_relaxed);
            }
        }
    } else {
        /* Left-looking L^T * X = B with atomic 4-col work-stealing (0% Super/Perf imbalance). */
        const int k_start = ((N - 1) / nb) * nb;
        for (int k = k_start, step = 0; k >= 0; k -= nb, ++step) {
            const int kb = std::min(nb, N - k);
            const double *L11 = T + static_cast<size_t>(k) * ldt_sz + static_cast<size_t>(k);
            double *B1 = B + static_cast<size_t>(k);
            const int m_rem = N - (k + kb);
            if (m_rem > 0) {
                const int cslot = step & 1;
                const double *L_blk = L11 + static_cast<size_t>(kb);
                const double *X_blk = B1 + static_cast<size_t>(kb);
                for (;;) {
                    const int j0 = ctx->col_cursor[cslot].fetch_add(4, std::memory_order_relaxed);
                    if (j0 >= kb) break;
                    const int j1 = std::min(j0 + 4, kb);
                    neon_gemv_trans_sub_col_range(
                        j0, j1, m_rem, nrhs, L_blk, ldt_sz, X_blk, ldb_sz, B1, ldb_sz);
                }
                ctx->bar.wait_n(local_sense, nthreads);
            }
            if (tid == 0) {
                solve_diag_lower_trans_block(kb, nrhs, L11, ldt_sz, B1, ldb_sz);
                ctx->col_cursor[(step + 1) & 1].store(0, std::memory_order_relaxed);
            }
            ctx->bar.wait_n(local_sense, nthreads);
        }
    }
}

static int solver_non_sme_team_threads(void) {
    static const int n = []() {
        int val = 0;
        size_t sz = sizeof(val);
        if (sysctlbyname("hw.perflevel0.logicalcpu", &val, &sz, nullptr, 0) != 0 || val < 2) {
            long cpu = sysconf(_SC_NPROCESSORS_ONLN);
            val = (cpu > 0) ? static_cast<int>(cpu) : 4;
        }
        return std::min(8, std::max(2, val));
    }();
    return ozaki_cpu_limit_threads(n);
}

static bool run_fast_trsm_team(
    int N, int nrhs, int mode, bool unit_diag,
    const double *T, size_t ldt_sz, double *B, size_t ldb_sz) {
    if (N < 1024) return false;
    const bool has_sme = (ozaki_cpu_sme_neon_available() != 0);
    int nthreads = 0;
    if (has_sme) {
        int sme = 0, neon = 0;
        ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
        nthreads = ozaki_cpu_limit_threads(std::min(18, sme + neon));
    } else {
        nthreads = solver_non_sme_team_threads();
    }
    if (nthreads < 2) return false;
    const int nb = fast_trsm_select_nb(N, nthreads, mode);
    const bool need_y = (mode != 2);
    const size_t y_ld = (static_cast<size_t>(N) + 7u) & ~size_t{7};
    const size_t part_stride = (y_ld * static_cast<size_t>(nrhs) + 7u) & ~size_t{7};
    bool borrowed = false;
    double *y_parts = nullptr;
    if (need_y) {
        if (static_cast<size_t>(nthreads) > SIZE_MAX / part_stride) return false;
        y_parts = g_fast_trsm_scratch.acquire(static_cast<size_t>(nthreads) * part_stride, borrowed);
        if (!y_parts) return false;
    }
    FastTrsmTeamCtx ctx;
    ctx.N = N;
    ctx.nrhs = nrhs;
    ctx.nb = nb;
    ctx.mode = mode;
    ctx.unit_diag = unit_diag;
    ctx.T = T;
    ctx.ldt_sz = ldt_sz;
    ctx.B = B;
    ctx.ldb_sz = ldb_sz;
    ctx.y_parts = y_parts;
    ctx.part_stride = part_stride;
    ctx.y_ld = y_ld;
    ctx.col_cursor[0].store(0, std::memory_order_relaxed);
    ctx.col_cursor[1].store(0, std::memory_order_relaxed);
    ctx.bar.nthreads = nthreads;
    bool ok = has_sme && (ozaki_sme_run_team(nthreads, fast_trsm_team_worker, &ctx) == 0);
    if (!ok) {
        ctx.col_cursor[0].store(0, std::memory_order_relaxed);
        ctx.col_cursor[1].store(0, std::memory_order_relaxed);
        ctx.bar.count.store(0, std::memory_order_relaxed);
        ctx.bar.sense.store(0, std::memory_order_relaxed);
        ok = ozaki_cpu_run_pthread_team(nthreads, fast_trsm_team_worker, &ctx) == 0;
    }
    if (y_parts) g_fast_trsm_scratch.release(y_parts, borrowed);
    return ok;
}

static void fast_trsm_left_lower(
    int N, int nrhs, const double *L, int ldl, double *B, int ldb, bool unit_diag) {
    const size_t ldl_sz = static_cast<size_t>(ldl);
    const size_t ldb_sz = static_cast<size_t>(ldb);
    if (run_fast_trsm_team(N, nrhs, 0, unit_diag, L, ldl_sz, B, ldb_sz)) return;
    const int nb = fast_trsm_select_nb(N, 1);
    for (int k = 0; k < N; k += nb) {
        const int kb = std::min(nb, N - k);
        const double *L11 = L + static_cast<size_t>(k) * ldl_sz + static_cast<size_t>(k);
        double *B1 = B + static_cast<size_t>(k);
        solve_diag_lower_block(kb, nrhs, L11, ldl_sz, B1, ldb_sz, unit_diag);
        const int m_rem = N - (k + kb);
        if (m_rem > 0) {
            const double *L21 = L11 + static_cast<size_t>(kb);
            double *B2 = B1 + static_cast<size_t>(kb);
            neon_gemv_sub_col_block(m_rem, kb, nrhs, L21, ldl_sz, B1, ldb_sz, B2, ldb_sz);
        }
    }
}

static void fast_trsm_left_upper(
    int N, int nrhs, const double *U, int ldu, double *B, int ldb) {
    const size_t ldu_sz = static_cast<size_t>(ldu);
    const size_t ldb_sz = static_cast<size_t>(ldb);
    if (run_fast_trsm_team(N, nrhs, 1, false, U, ldu_sz, B, ldb_sz)) return;
    const int nb = fast_trsm_select_nb(N, 1);
    for (int k = ((N - 1) / nb) * nb; k >= 0; k -= nb) {
        const int kb = std::min(nb, N - k);
        const double *U11 = U + static_cast<size_t>(k) * ldu_sz + static_cast<size_t>(k);
        double *B1 = B + static_cast<size_t>(k);
        solve_diag_upper_block(kb, nrhs, U11, ldu_sz, B1, ldb_sz);
        if (k > 0) {
            const double *U01 = U + static_cast<size_t>(k) * ldu_sz;
            neon_gemv_sub_col_block(k, kb, nrhs, U01, ldu_sz, B1, ldb_sz, B, ldb_sz);
        }
    }
}

static void fast_trsm_left_lower_trans(
    int N, int nrhs, const double *L, int ldl, double *B, int ldb) {
    const size_t ldl_sz = static_cast<size_t>(ldl);
    const size_t ldb_sz = static_cast<size_t>(ldb);
    if (run_fast_trsm_team(N, nrhs, 2, false, L, ldl_sz, B, ldb_sz)) return;
    const int nb = fast_trsm_select_nb(N, 1);
    for (int k = ((N - 1) / nb) * nb; k >= 0; k -= nb) {
        const int kb = std::min(nb, N - k);
        const double *L11 = L + static_cast<size_t>(k) * ldl_sz + static_cast<size_t>(k);
        double *B1 = B + static_cast<size_t>(k);
        const int m_rem = N - (k + kb);
        if (m_rem > 0) {
            const double *L21 = L11 + static_cast<size_t>(kb);
            const double *B2 = B1 + static_cast<size_t>(kb);
            neon_gemv_trans_sub_col_block(m_rem, kb, nrhs, L21, ldl_sz, B2, ldb_sz, B1, ldb_sz);
        }
        solve_diag_lower_trans_block(kb, nrhs, L11, ldl_sz, B1, ldb_sz);
    }
}

static int dgetrs_impl(
    int N, int nrhs, const double *LU, int lda, const int *ipiv,
    double *B, int ldb, int backend, bool legacy_auto) {
    if (N < 0 || nrhs < 0) return -1;
    const int min_ld = (N > 0) ? N : 1;
    if (lda < min_ld || ldb < min_ld) return -1;
    if (backend != OZAKI_BACKEND_AUTO && !solver_cpu_backend_available(backend, true)) return -1;
    if (N == 0 || nrhs == 0) return 0;
    if (!LU || !ipiv || !B) return -1;

    if (backend == OZAKI_BACKEND_AUTO && !legacy_auto) {
        backend = resolve_solver_auto_panel_backend();
    }
    const bool disjoint = backsolve_matrices_disjoint(N, nrhs, LU, lda, B, ldb);
    if (backend == OZAKI_BACKEND_CPU_SME_NEON && !disjoint) return -1;
    for (int i = 0; i < N; ++i) {
        if (ipiv[i] < 0 || ipiv[i] >= N) return -1;
    }
    if (backend == OZAKI_BACKEND_AUTO) backend = ozaki_cpu_resolve_auto_backend(1);
    if (panel_laswp(backend, nrhs, B, ldb, 0, N, ipiv) != 0) return -1;
    if (N >= 256 && nrhs <= 8 && disjoint) {
        fast_trsm_left_lower(N, nrhs, LU, lda, B, ldb, true);
        fast_trsm_left_upper(N, nrhs, LU, lda, B, ldb);
        return 0;
    }
    if (panel_trsm_left_lower_unit(backend, N, nrhs, LU, lda, B, ldb) != 0) return -1;
    if (panel_trsm_left_upper(backend, N, nrhs, LU, lda, B, ldb) != 0) return -1;
    return 0;
}

int ozaki_dgetrs(
    int N, int nrhs, const double *LU, int lda, const int *ipiv,
    double *B, int ldb) {
    return dgetrs_impl(N, nrhs, LU, lda, ipiv, B, ldb, OZAKI_BACKEND_AUTO, true);
}

int ozaki_dgetrs_with_backend(
    int N, int nrhs, const double *LU, int lda, const int *ipiv,
    double *B, int ldb, int backend) {
    return dgetrs_impl(N, nrhs, LU, lda, ipiv, B, ldb, backend, false);
}

static int dpotrf_impl(
    ozaki_metal_ctx_t *ctx, int N, double *A, int lda,
    const ozaki_solver_options_t *opts, ozaki_solver_profile_t *out_profile,
    bool entry_known_finite, bool allow_trtri = true, bool allow_fp32_panel = false) {
    const uint64_t t_total_start = ozaki_mtl_now_ns();
    if (out_profile) {
        memset(out_profile, 0, sizeof(*out_profile));
    }

    if (N < 0 || lda < ((N > 0) ? N : 1)) {
        return -1;
    }

    ResolvedSolverOptions ro = {};
    if (!resolve_solver_options(ctx, N, true, opts, ro)) {
        return -1;
    }
    bool want_metal = (ro.trailing_backend == OZAKI_BACKEND_METAL);
    if (want_metal && !ctx) {
        return -1;
    }
    const bool is_apple10 = (ctx != nullptr && ozaki_metal_supports_apple10(ctx) != 0);

    if (N == 0) {
        if (out_profile) {
            out_profile->total_ms                = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total_start);
            out_profile->effective_nb            = 0;
            out_profile->actual_panel_backend    = ro.panel_backend;
            out_profile->actual_trailing_backend = ro.trailing_backend;
            out_profile->nocopy_active           = 0;
        }
        return 0;
    }

    if (!A) {
        return -1;
    }

    if (want_metal && !entry_known_finite && !chol_preflight_metal_ok(N, A, lda)) {
        if (ro.trailing_was_auto) {
            ro.trailing_backend = ro.panel_backend;
            want_metal = false;
        } else {
            return -1;
        }
    }

    const bool is_syrk_half = (ro.chol_mode == OZAKI_CHOL_GPU_DSYRK);
    const int first_jb = std::min(N, ro.nb);
    ozaki_solver_profile_t prof = {};
    prof.effective_nb         = first_jb;
    prof.actual_panel_backend = ro.panel_backend;

    const ozaki_metal_gemm_options_t gemm_opts = make_metal_gemm_options(ro);
    const bool reuse_l21 = l21_reuse_enabled(chol_l21_reuse_by_default(is_apple10, N));
    const bool gpu_may_run =
        trailing_block_uses_gpu(want_metal, is_apple10, ro, N - first_jb, N - first_jb, first_jb, is_syrk_half);

    int info = 0;
    int err_rc = 0;

    @autoreleasepool {
        /* Destruction order: async_guard (1st) -> trtri_scratch (2nd) -> arena (3rd) -> upper_guard (4th). */
        UpperTriangleGuard upper_guard;
        SolverArena arena;
        TrtriScratch trtri_scratch;
        AsyncJobGuard async_guard;

        const int arena_rc = arena.init(ctx, want_metal, gpu_may_run, true, N, A, lda);
        if (arena_rc != 0) {
            return arena_rc;
        }
        prof.nocopy_active = arena.nocopy_active;
        auto *lookahead_worker = gpu_may_run && ro.lookahead ? ozaki_metal_solver_worker(ctx) : nullptr;

        /* In FULL_GEMM mode, full-square GEMM overwrites the strict upper triangle of A22
         * and Metal's beta!=0 finiteness scan reads all of A22 (incl. upper canaries).
         * Full-LAPACK OpenBLAS runs lower-only panel_syrk_lower(OPENBLAS), so only
         * Metal or DGEMM-only OpenBLAS needs the O(N^2) upper-triangle backup. */
        const bool need_upper_backup =
            (ro.chol_mode == OZAKI_CHOL_FULL_GEMM) &&
            (!arena.using_arena_copy) &&
            (N > first_jb) &&
            (want_metal || (ro.trailing_backend == OZAKI_BACKEND_OPENBLAS &&
                            ozaki_cpu_openblas_has_lapack() == 0));
        if (need_upper_backup) {
            if (!upper_guard.save_and_zero(A, N, lda)) {
                return -2;
            }
        }

        double *A_work = arena.work_ptr;
        const int work_ld = arena.work_ld;
        const size_t ld_sz = static_cast<size_t>(work_ld);
        id<MTLBuffer> work_buf = arena.work_buf;

        std::vector<DiagTile> diags;
        std::vector<OffDiagRect> rects;
        bool panel_already_prepared = false;
        /* Entry chol_preflight_metal_ok verified strict lower off-diagonal is finite
         * and diag_all_finite checks diagonal before every GPU update; stays true
         * until any GPU CRT reports non-finite output or any trailing CPU fallback runs. */
        bool trailing_c_known_finite = true;

        const auto try_gpu_lower = [&](int row, int width, int k, int jb,
                                       OzakiMetalL21Lease *l21 = nullptr) -> CholLowerUpdate {
            const uint64_t start = ozaki_mtl_now_ns();
            const auto input = sub_view(work_buf, row, k, work_ld);
            const auto output = sub_view(work_buf, row, row, work_ld);
            bool c_nf = false;
            const int rc = l21 ? l21->update_rr(width, jb, input, output, &gemm_opts,
                                                trailing_c_known_finite, &c_nf)
                : ozaki_metal_dsyrk_buffers_sync(
                    ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, width, jb,
                    -1.0, input, 1.0, output, &gemm_opts, nullptr,
                    trailing_c_known_finite, &c_nf);
            if (rc == 0) {
                const uint64_t end = ozaki_mtl_now_ns();
                prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(end - start);
                prof.trailing_gpu_calls += 1;
                if (c_nf) trailing_c_known_finite = false;
                return {0, start, end};
            }
            trailing_c_known_finite = false;
            return {rc, 0, 0};
        };

        const auto update_cpu_lower = [&](int row, int width, int k, int jb) {
            const uint64_t start = ozaki_mtl_now_ns();
            const int rc = panel_syrk_lower(
                ro.panel_backend, width, jb, -1.0,
                A_work + static_cast<size_t>(row) + static_cast<size_t>(k) * ld_sz, work_ld,
                1.0, A_work + static_cast<size_t>(row) * (ld_sz + 1), work_ld);
            prof.cpu_diag_syrk_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - start);
            if (rc == 0) prof.trailing_cpu_calls += 1;
            return rc;
        };

        /* Guarded TRTRI + GPU DGEMM for EXPOSED Cholesky TRSM only (Step-0 & non-lookahead
         * serial panels where GPU is idle; never serializes lookahead TRSM already hidden
         * behind GPU DSYRK!). Disabled unconditionally on IR fallback (allow_trtri == false). */
        const int chol_trtri_mode = solver_parse_trtri_mode_env("OZAKI_CHOL_TRTRI");
        const bool chol_trtri_enabled = allow_trtri &&
            ((chol_trtri_mode == 1) || (chol_trtri_mode < 0 && ro.s <= 12));
        /* Guarded FP32 Cholesky panel (opt-in via OZAKI_CHOL_FP32_PANEL=1 for DPOSV_IR
         * low-s A/B; default OFF in auto and strictly disabled on direct dpotrf / fallback). */
        const int chol_fp32_panel_mode = solver_parse_trtri_mode_env("OZAKI_CHOL_FP32_PANEL");
        const bool chol_fp32_panel_enabled =
            allow_fp32_panel && (ro.s <= 12) && (chol_fp32_panel_mode == 1);
        const double chol_trtri_cond = (ro.s <= 12)
            ? solver_parse_pos_env_double("OZAKI_TRTRI_COND_LIMIT", 1e4)
            : solver_parse_pos_env_double("OZAKI_CHOL_TRTRI_COND", 100.0);
        const int chol_trtri_s_bump_default = (ro.s <= 12)
            ? solver_parse_nonneg_env_int("OZAKI_TRTRI_S_BUMP", 3, 16) : 0;
        const int chol_trtri_s_bump = solver_parse_nonneg_env_int(
            "OZAKI_CHOL_TRTRI_S_BUMP", chol_trtri_s_bump_default, 16);
        ozaki_metal_gemm_options_t chol_trtri_gemm_opts = gemm_opts;
        chol_trtri_gemm_opts.s = trtri_snap_fast_s(std::min(16, ro.s + chol_trtri_s_bump));
        const int env_chol_trtri_min_m = solver_parse_pos_env_dim("OZAKI_CHOL_TRTRI_MIN_M");
        const int chol_trtri_min_m = (env_chol_trtri_min_m > 0) ? env_chol_trtri_min_m : 2048;
        const int chol_trtri_min_jb = (env_chol_trtri_min_m > 0)
            ? ((env_chol_trtri_min_m <= 256) ? 32 : 128) : 256;

        for (int k = 0; k < N; ) {
            const int jb = solver_step_nb(ro.adaptive_nb, true, ro.nb, N - k, N, k == 0, ro.s);
            const int m_rem = N - k - jb;

            /* 1–2. Factor L11 and solve L21 * L11^T = A[base:N, k:base]. */
            if (!panel_already_prepared) {
                const bool use_chol_trtri_step =
                    chol_trtri_enabled && want_metal && (work_buf != nil) &&
                    (ro.scale_mode == OZAKI_SCALE_FAST) && (ro.crt_mode == OZAKI_CRT_LIMB16) &&
                    (m_rem >= chol_trtri_min_m) && (jb >= chol_trtri_min_jb) &&
                    (is_apple10 || env_chol_trtri_min_m > 0 || chol_trtri_mode == 1);
                if (use_chol_trtri_step) {
                    double *diag = A_work + static_cast<size_t>(k) * (ld_sz + 1u);
                    const uint64_t tp0 = ozaki_mtl_now_ns();
                    const int sub_info = panel_potrf_lower_dispatch(
                        ro.panel_backend, jb, diag, work_ld, chol_fp32_panel_enabled);
                    prof.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
                    if (sub_info < 0) {
                        err_rc = -1;
                        break;
                    }
                    if (sub_info > 0) {
                        info = k + sub_info;
                        break;
                    }
                    bool trsm_done = false;
                    const int w_ld = trtri_w_ld(jb);
                    const size_t w_elems = static_cast<size_t>(w_ld) * static_cast<size_t>(jb);
                    const size_t tmp_elems = static_cast<size_t>(m_rem) * static_cast<size_t>(jb);
                    if (trtri_scratch.ensure(ozaki_metal_get_device(ctx), w_elems, tmp_elems)) {
                        double *W_ptr = trtri_scratch.w_ptr();
                        double *A21_tmp_ptr = trtri_scratch.tmp_ptr();
                        const uint64_t tt0 = ozaki_mtl_now_ns();
                        double cond_est = INFINITY;
                        g_trtri_attempted.fetch_add(1, std::memory_order_relaxed);
                        const int trtri_rc = ozaki_sme_neon_dtrtri_lower_guarded(
                            jb, 0, diag, work_ld, W_ptr, w_ld, chol_trtri_cond, &cond_est);
                        if (trtri_rc == 0) {
                            g_trtri_accepted.fetch_add(1, std::memory_order_relaxed);
                            trtri_copy_rect_cols(m_rem, jb, diag + jb, work_ld, A21_tmp_ptr, m_rem);
                            prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);

                            const uint64_t tgl0 = ozaki_mtl_now_ns();
                            bool l21_c_nf = false;
                            const int l21_gpu_rc = ozaki_metal_dgemm_blas_buffers_sync(
                                ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
                                m_rem, jb, jb,
                                1.0,
                                {trtri_scratch.buf, trtri_scratch.tmp_offset, m_rem},
                                {trtri_scratch.buf, trtri_scratch.w_offset, w_ld},
                                0.0,
                                sub_view(work_buf, k + jb, k, work_ld),
                                &chol_trtri_gemm_opts, nullptr, true, &l21_c_nf);
                            const uint64_t tgl1 = ozaki_mtl_now_ns();
                            if (l21_gpu_rc == 0) {
                                prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tgl1 - tgl0);
                                prof.trailing_gpu_calls += 1;
                                if (l21_c_nf) trailing_c_known_finite = false;
                                trsm_done = true;
                            } else if (l21_gpu_rc == -1 &&
                                       (!colmajor_rect_all_finite(m_rem, jb, A21_tmp_ptr, m_rem) ||
                                        !colmajor_rect_all_finite(jb, jb, W_ptr, w_ld))) {
                                trailing_c_known_finite = false;
                            } else {
                                err_rc = l21_gpu_rc;
                                break;
                            }
                        } else {
                            g_trtri_rejected.fetch_add(1, std::memory_order_relaxed);
                            prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                        }
                    }
                    if (!trsm_done) {
                        const uint64_t tfb0 = ozaki_mtl_now_ns();
                        if (panel_trsm_right_lower_trans(
                                ro.panel_backend, m_rem, jb, diag, work_ld, diag + jb, work_ld) != 0) {
                            err_rc = -1;
                            break;
                        }
                        prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tfb0);
                    }
                } else {
                    const CholPanelResult panel = factor_chol_panel(
                        ro.panel_backend, N, k, jb, A_work, work_ld, chol_fp32_panel_enabled);
                    prof.cpu_panel_ms += panel.potrf_ms;
                    prof.cpu_trsm_ms += panel.trsm_ms;
                    if (panel.info < 0) {
                        err_rc = panel.info;
                        break;
                    }
                    if (panel.info > 0) {
                        info = panel.info;
                        break;
                    }
                }
            }
            panel_already_prepared = false;

            if (m_rem <= 0) {
                break;
            }

            const int base = k + jb;
            double *L21 = A_work + static_cast<size_t>(base) + static_cast<size_t>(k) * ld_sz;
            double *A22 = A_work + static_cast<size_t>(base) + static_cast<size_t>(base) * ld_sz;

            /* 3. Trailing lower-triangular rank-jb update: A22 -= L21 * L21^T */
            if (ro.chol_mode == OZAKI_CHOL_FULL_GEMM) {
                const bool can_gpu = (work_buf != nil) &&
                    trailing_block_uses_gpu(want_metal, is_apple10, ro, m_rem, m_rem, jb, false);
                bool full_gpu_done = false;
                if (can_gpu && diag_all_finite(base, m_rem, A_work, work_ld)) {
                    const uint64_t tg0 = ozaki_mtl_now_ns();
                    bool full_c_nf = false;
                    const int rc = ozaki_metal_dgemm_blas_buffers_sync(
                        ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
                        m_rem, m_rem, jb,
                        -1.0,
                        sub_view(work_buf, base, k, work_ld),
                        sub_view(work_buf, base, k, work_ld),
                        1.0,
                        sub_view(work_buf, base, base, work_ld),
                        &gemm_opts, nullptr, trailing_c_known_finite, &full_c_nf);
                    if (rc == 0) {
                        prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tg0);
                        prof.trailing_gpu_calls += 1;
                        if (full_c_nf) trailing_c_known_finite = false;
                        full_gpu_done = true;
                    } else if (!(rc == -1 &&
                                 (!colmajor_rect_all_finite(m_rem, jb, L21, work_ld) ||
                                  !colmajor_rect_all_finite(m_rem, m_rem, A22, work_ld)))) {
                        err_rc = rc;
                        break;
                    }
                    /* If rc == -1 due to intermediate TRSM/trailing non-finite
                     * (A22 untouched by Metal), fall through to CPU lower-only
                     * syrk so IEEE-754 Inf/NaN propagates to LAPACK info > 0. */
                }
                if (!full_gpu_done) {
                    trailing_c_known_finite = false;
                    if (ro.trailing_backend == OZAKI_BACKEND_OPENBLAS &&
                        ozaki_cpu_openblas_has_lapack() == 0) {
                        const int rc = ozaki_cpu_openblas_dgemm(
                            OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS,
                            m_rem, m_rem, jb,
                            -1.0, L21, work_ld, L21, work_ld, 1.0, A22, work_ld);
                        if (rc != 0) {
                            err_rc = rc;
                            break;
                        }
                        prof.trailing_cpu_calls += 1;
                    } else {
                        const int syrk_be = (ro.trailing_backend == OZAKI_BACKEND_METAL)
                            ? ro.panel_backend : ro.trailing_backend;
                        const uint64_t td0 = ozaki_mtl_now_ns();
                        const int rc = panel_syrk_lower(
                            syrk_be, m_rem, jb, -1.0, L21, work_ld, 1.0, A22, work_ld);
                        prof.cpu_diag_syrk_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - td0);
                        if (rc != 0) {
                            err_rc = rc;
                            break;
                        }
                        prof.trailing_cpu_calls += 1;
                    }
                }
            } else if (ro.chol_mode == OZAKI_CHOL_GPU_DSYRK) {
                /* OZAKI_CHOL_GPU_DSYRK: single lower-tri tile-skipping GPU dsyrk + masked CRT
                 * (single L21 encode, ~50% fewer FLOPs, zero upper-triangle backup buffer). */
                const bool can_gpu = (work_buf != nil) &&
                    trailing_block_uses_gpu(want_metal, is_apple10, ro, m_rem, m_rem, jb, true);
                bool whole_gpu_done = false;
                if (can_gpu && diag_all_finite(base, m_rem, A_work, work_ld)) {
                    const int p = solver_step_nb(ro.adaptive_nb, true, ro.nb, m_rem, N, false, ro.s);
                    const int r = m_rem - p;
                    const CholLookaheadRoute route = chol_lookahead_route(want_metal, is_apple10, ro, p, r, jb);
                    if (route != CholLookaheadRoute::Serial) {
                        const int right = base + p;
                        /* Only overlap CPU writes in rows [base, right) with GPU writes in rows
                         * [right, N) when column boundaries are 128-byte cache-line disjoint. */
                        const bool overlap_pp_rp = (work_ld % 16 == 0) && (right % 16 == 0);
                        bool potrf_already_done = false;
                        int pre_potrf_info = 0;
                        int pp_rc = 0;

                        if (route == CholLookaheadRoute::MetalPP) {
                            pp_rc = try_gpu_lower(base, p, k, jb).rc;
                            if (pp_rc == OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE) {
                                pp_rc = update_cpu_lower(base, p, k, jb);
                            }
                            if (pp_rc != 0) {
                                err_rc = pp_rc;
                                break;
                            }
                        } else if (!overlap_pp_rp) {
                            pp_rc = update_cpu_lower(base, p, k, jb);
                            if (pp_rc != 0) {
                                err_rc = pp_rc;
                                break;
                            }
                        }

                        /* Overlap CPU (PP syrk + potrf(PP) for CpuPP, or potrf(PP) for MetalPP)
                         * with GPU RP update when 128B cache-line disjoint. */
                        int async_pp_rc = 0;
                        int async_potrf_sub = 0;
                        double async_pp_ms = 0.0;
                        double async_potrf_ms = 0.0;
                        uint64_t async_cpu_start = 0, async_cpu_end = 0;
                        OzakiAsyncJoin pp_join(lookahead_worker);
                        bool started_pp_stage = false;
                        if (overlap_pp_rp) {
                            int *pp_rc_out = &async_pp_rc;
                            int *potrf_out = &async_potrf_sub;
                            double *pp_ms_out = &async_pp_ms;
                            double *potrf_ms_out = &async_potrf_ms;
                            uint64_t *cs_out = &async_cpu_start;
                            uint64_t *ce_out = &async_cpu_end;
                            const int panel_backend = ro.panel_backend;
                            const bool do_cpu_pp = (route == CholLookaheadRoute::CpuPP);
                            const bool use_fp32_panel = chol_fp32_panel_enabled;
                            started_pp_stage = pp_join.launch(
                                [=]() {
                                    *cs_out = ozaki_mtl_now_ns();
                                    if (do_cpu_pp) {
                                        const uint64_t s0 = ozaki_mtl_now_ns();
                                        *pp_rc_out = panel_syrk_lower(
                                            panel_backend, p, jb, -1.0, L21, work_ld,
                                            1.0, A22, work_ld);
                                        *pp_ms_out = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - s0);
                                    }
                                    if (*pp_rc_out == 0) {
                                        const uint64_t p0 = ozaki_mtl_now_ns();
                                        *potrf_out = panel_potrf_lower_dispatch(
                                            panel_backend, p, A22, work_ld, use_fp32_panel);
                                        *potrf_ms_out = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - p0);
                                    }
                                    *ce_out = ozaki_mtl_now_ns();
                                });
                            if (!started_pp_stage && route == CholLookaheadRoute::CpuPP) {
                                pp_rc = update_cpu_lower(base, p, k, jb);
                                if (pp_rc != 0) {
                                    err_rc = pp_rc;
                                    break;
                                }
                            }
                        }

                        const uint64_t rp_start = ozaki_mtl_now_ns();
                        OzakiMetalL21Lease l21(ctx);
                        bool rp_c_nf = false;
                        const int rp_rc = l21.update_strip(
                            OZAKI_TRANS, r, p, jb, sub_view(work_buf, right, k, work_ld),
                            sub_view(work_buf, base, k, work_ld),
                            sub_view(work_buf, right, base, work_ld), &gemm_opts, reuse_l21,
                            trailing_c_known_finite, &rp_c_nf);
                        const uint64_t rp_end = ozaki_mtl_now_ns();

                        /* Always join CPU PP/potrf before any CPU RP fallback or RR launch. */
                        pp_join.wait();
                        if (started_pp_stage) {
                            if (route == CholLookaheadRoute::CpuPP) {
                                prof.cpu_diag_syrk_ms += async_pp_ms;
                                if (async_pp_rc == 0) prof.trailing_cpu_calls += 1;
                            }
                            prof.cpu_panel_ms += async_potrf_ms;
                            if (rp_rc == 0) {
                                const uint64_t ov_s = std::max(rp_start, async_cpu_start);
                                const uint64_t ov_e = std::min(rp_end, async_cpu_end);
                                if (ov_e > ov_s) prof.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
                            }
                            if (async_pp_rc != 0) {
                                err_rc = async_pp_rc;
                                break;
                            }
                            if (async_potrf_sub < 0) {
                                err_rc = -1;
                                break;
                            }
                            potrf_already_done = true;
                            pre_potrf_info = (async_potrf_sub > 0) ? (base + async_potrf_sub) : 0;
                        }

                        if (rp_rc == 0) {
                            prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(rp_end - rp_start);
                            prof.trailing_gpu_calls += 1;
                            if (rp_c_nf) trailing_c_known_finite = false;
                        } else if (rp_rc == -1 &&
                                   (!colmajor_rect_all_finite(r, jb, L21 + p, work_ld) ||
                                    !colmajor_rect_all_finite(p, jb, L21, work_ld) ||
                                    !colmajor_rect_all_finite(r, p, A22 + p, work_ld))) {
                            trailing_c_known_finite = false;
                            err_rc = cpu_trailing_dgemm(
                                ro.trailing_backend, ro.panel_backend, OZAKI_NO_TRANS, OZAKI_TRANS,
                                r, p, jb, -1.0, L21 + p, work_ld, L21, work_ld, 1.0, A22 + p, work_ld);
                            if (err_rc != 0) break;
                            prof.trailing_cpu_calls += 1;
                        } else {
                            err_rc = rp_rc;
                            break;
                        }

                        /* The CPU factors only the next panel columns [base,right).
                         * The GPU reads the preceding L21 columns and updates [right,N). */
                        CholPanelResult next_panel = {};
                        OzakiAsyncJoin panel_join(lookahead_worker);
                        bool started_panel = false;
                        if (potrf_already_done && pre_potrf_info != 0) {
                            /* Non-SPD diagonal detected during overlapped potrf(PP); skip TRSM
                             * but still complete disjoint RR update before reporting info. */
                            next_panel.info = pre_potrf_info;
                        } else {
                            CholPanelResult *result = &next_panel;
                            const int panel_backend = ro.panel_backend;
                            const bool trsm_only = potrf_already_done;
                            const bool use_fp32_panel = chol_fp32_panel_enabled;
                            started_panel = panel_join.launch(
                                [=]() {
                                    if (trsm_only) {
                                        const uint64_t ts = ozaki_mtl_now_ns();
                                        const int trc = panel_trsm_right_lower_trans(
                                            panel_backend, r, p, A22, work_ld, A22 + p, work_ld);
                                        const uint64_t te = ozaki_mtl_now_ns();
                                        *result = {trc != 0 ? -1 : 0, ts, te, 0.0, ozaki_mtl_ns_to_ms(te - ts)};
                                    } else {
                                        *result = factor_chol_panel(
                                            panel_backend, N, base, p, A_work, work_ld, use_fp32_panel);
                                    }
                                });
                        }
                        const CholLowerUpdate rr = try_gpu_lower(right, r, k, jb, &l21);
                        /* Pending POTRF/TRSM may use the same CPU BLAS as the retry. */
                        panel_join.wait();
                        const int rr_rc = rr.rc == OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE
                            ? update_cpu_lower(right, r, k, jb) : rr.rc;
                        if (rr_rc != 0) {
                            err_rc = rr_rc;
                            break;
                        }
                        if (potrf_already_done && pre_potrf_info > 0) {
                            info = pre_potrf_info;
                            break;
                        }
                        if (started_panel) {
                            prof.cpu_panel_ms += next_panel.potrf_ms;
                            prof.cpu_trsm_ms += next_panel.trsm_ms;
                            /* Sync DSYRK exposes a host call interval, with no GPU event timestamps. */
                            if (rr.rc == 0) {
                                const uint64_t start = std::max(rr.gpu_start_ns, next_panel.start_ns);
                                const uint64_t end = std::min(rr.gpu_end_ns, next_panel.end_ns);
                                if (end > start) prof.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(end - start);
                            }
                            if (next_panel.info < 0) {
                                err_rc = next_panel.info;
                                break;
                            }
                            if (next_panel.info > 0) {
                                info = next_panel.info;
                                break;
                            }
                            panel_already_prepared = true;
                        } else if (potrf_already_done) {
                            const uint64_t ts = ozaki_mtl_now_ns();
                            if (panel_trsm_right_lower_trans(
                                    ro.panel_backend, r, p, A22, work_ld, A22 + p, work_ld) != 0) {
                                err_rc = -1;
                                break;
                            }
                            prof.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts);
                            panel_already_prepared = true;
                        }
                        k += jb;
                        continue;
                    }
                    const CholLowerUpdate whole = try_gpu_lower(base, m_rem, k, jb);
                    whole_gpu_done = whole.rc == 0;
                    if (!whole_gpu_done && whole.rc != OZAKI_METAL_DSYRK_UNTOUCHED_NONFINITE) {
                        err_rc = whole.rc;
                        break;
                    }
                }
                if (!whole_gpu_done) {
                    trailing_c_known_finite = false;
                    if (ro.trailing_backend == OZAKI_BACKEND_OPENBLAS &&
                        ozaki_cpu_openblas_has_lapack() == 0) {
                        /* GEMM-only OpenBLAS fallback: lower-only partition preserves
                         * strict upper triangle bit-for-bit with zero backup buffer. */
                        diags.clear();
                        rects.clear();
                        try {
                            collect_lower_partition(0, m_rem, ro.syrk_leaf, diags, rects);
                        } catch (...) {
                            err_rc = -2;
                            break;
                        }
                        const uint64_t td0 = ozaki_mtl_now_ns();
                        for (const DiagTile &d : diags) {
                            const int rc = panel_syrk_lower(
                                ro.panel_backend, d.size, jb, -1.0,
                                L21 + static_cast<size_t>(d.off), work_ld,
                                1.0,
                                A22 + static_cast<size_t>(d.off) + static_cast<size_t>(d.off) * ld_sz,
                                work_ld);
                            if (rc != 0) {
                                err_rc = rc;
                                break;
                            }
                            prof.trailing_cpu_calls += 1;
                        }
                        prof.cpu_diag_syrk_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - td0);
                        if (err_rc != 0) break;

                        for (const OffDiagRect &r : rects) {
                            const int rc = ozaki_cpu_openblas_dgemm(
                                OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS,
                                r.mr, r.nc, jb,
                                -1.0,
                                L21 + static_cast<size_t>(r.row_off), work_ld,
                                L21 + static_cast<size_t>(r.col_off), work_ld,
                                1.0,
                                A22 + static_cast<size_t>(r.row_off)
                                    + static_cast<size_t>(r.col_off) * ld_sz,
                                work_ld);
                            if (rc != 0) {
                                err_rc = rc;
                                break;
                            }
                            prof.trailing_cpu_calls += 1;
                        }
                        if (err_rc != 0) break;
                    } else {
                        const int syrk_be = (ro.trailing_backend == OZAKI_BACKEND_METAL)
                            ? ro.panel_backend : ro.trailing_backend;
                        const uint64_t td0 = ozaki_mtl_now_ns();
                        const int rc = panel_syrk_lower(
                            syrk_be, m_rem, jb, -1.0, L21, work_ld, 1.0, A22, work_ld);
                        prof.cpu_diag_syrk_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - td0);
                        if (rc != 0) {
                            err_rc = rc;
                            break;
                        }
                        prof.trailing_cpu_calls += 1;
                    }
                }
            } else {
                /* OZAKI_CHOL_BLOCKED_SYRK: strictly lower-triangular block split + CPU panel diag */
                diags.clear();
                rects.clear();
                try {
                    collect_lower_partition(0, m_rem, ro.syrk_leaf, diags, rects);
                } catch (...) {
                    err_rc = -2;
                    break;
                }

                /* Select largest GPU-eligible strictly-lower off-diagonal rectangle */
                int best_idx = -1;
                int64_t best_area = -1;
                if (want_metal && work_buf != nil) {
                    for (size_t idx = 0; idx < rects.size(); ++idx) {
                        const OffDiagRect &r = rects[idx];
                        if (trailing_block_uses_gpu(want_metal, is_apple10, ro, r.mr, r.nc, jb, false)) {
                            const int64_t area = static_cast<int64_t>(r.mr) * static_cast<int64_t>(r.nc);
                            if (area > best_area) {
                                best_area = area;
                                best_idx = static_cast<int>(idx);
                            }
                        }
                    }
                }

                if (best_idx >= 0) {
                    const OffDiagRect &big = rects[static_cast<size_t>(best_idx)];
                    double *big_c = A22 + static_cast<size_t>(big.row_off)
                                        + static_cast<size_t>(big.col_off) * ld_sz;

                    /* 3a. Submit largest off-diagonal lower rectangle ASYNC to Metal GPU */
                    const uint64_t t_async_enter = ozaki_mtl_now_ns();
                    const int sub_rc = ozaki_metal_async_gemm_submit(
                        ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
                        big.mr, big.nc, jb,
                        -1.0,
                        sub_view(work_buf, base + big.row_off, k, work_ld),
                        sub_view(work_buf, base + big.col_off, k, work_ld),
                        1.0,
                        sub_view(work_buf, base + big.row_off, base + big.col_off, work_ld),
                        &gemm_opts, &async_guard.job);
                    const uint64_t t_gpu_submit = ozaki_mtl_now_ns();
                    if (sub_rc != 0) {
                        if (sub_rc == -1 &&
                            (!colmajor_rect_all_finite(big.mr, jb, L21 + static_cast<size_t>(big.row_off), work_ld) ||
                             !colmajor_rect_all_finite(big.nc, jb, L21 + static_cast<size_t>(big.col_off), work_ld) ||
                             !colmajor_rect_all_finite(big.mr, big.nc, big_c, work_ld))) {
                            /* Intermediate TRSM/trailing overflow left A22 untouched;
                             * complete the lower-triangular update on CPU panel backend so
                             * IEEE-754 Inf/NaN propagates to LAPACK info > 0. */
                            const uint64_t td0 = ozaki_mtl_now_ns();
                            const int cpu_rc = panel_syrk_lower(
                                ro.panel_backend, m_rem, jb, -1.0, L21, work_ld, 1.0, A22, work_ld);
                            prof.cpu_diag_syrk_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - td0);
                            if (cpu_rc != 0) {
                                err_rc = cpu_rc;
                                break;
                            }
                            prof.trailing_cpu_calls += 1;
                            k += jb;
                            continue;
                        }
                        err_rc = sub_rc;
                        break;
                    }
                    prof.trailing_gpu_calls += 1;

                    /* 3b. Concurrently run ALL CPU panel diagonal leaf dsyrk tiles (100% disjoint!) */
                    int diag_rc = 0;
                    const uint64_t t_cpu_start = ozaki_mtl_now_ns();
                    for (const DiagTile &d : diags) {
                        const int rc = panel_syrk_lower(
                            ro.panel_backend, d.size, jb, -1.0,
                            L21 + static_cast<size_t>(d.off), work_ld,
                            1.0,
                            A22 + static_cast<size_t>(d.off) + static_cast<size_t>(d.off) * ld_sz,
                            work_ld);
                        if (rc != 0) {
                            diag_rc = rc;
                            break;
                        }
                        prof.trailing_cpu_calls += 1;
                    }
                    const uint64_t t_cpu_end = ozaki_mtl_now_ns();
                    prof.cpu_diag_syrk_ms += ozaki_mtl_ns_to_ms(t_cpu_end - t_cpu_start);

                    /* 3c. ALWAYS wait for async GPU job before checking errors or next dispatch */
                    ozaki_metal_stage_event_t async_evt = {};
                    ozaki_metal_gemm_info_t wait_info = {};
                    wait_info.profile.events = &async_evt;
                    wait_info.profile.event_capacity = 1;
                    const int wait_rc = async_guard.wait(&wait_info);
                    const uint64_t t_gpu_wait_end = ozaki_mtl_now_ns();

                    const bool ran_async_gpu = (wait_rc == 0) && async_job_ran_on_gpu(gemm_opts, wait_info);
                    prof.gpu_trailing_ms += ran_async_gpu
                        ? ozaki_mtl_ns_to_ms(t_gpu_wait_end - t_async_enter)
                        : ozaki_mtl_ns_to_ms(t_gpu_submit - t_async_enter);
                    prof.lookahead_overlap_ms += compute_async_overlap_ms(
                        ran_async_gpu, wait_info,
                        t_gpu_submit, t_cpu_start, t_cpu_end, t_gpu_wait_end);

                    if (wait_rc != 0) {
                        err_rc = wait_rc;
                        break;
                    }
                    if (diag_rc != 0) {
                        err_rc = diag_rc;
                        break;
                    }

                    /* 3d. Dispatch remaining strictly-lower off-diagonal sub-rectangles */
                    for (size_t idx = 0; idx < rects.size(); ++idx) {
                        if (static_cast<int>(idx) == best_idx) continue;
                        const OffDiagRect &r = rects[idx];
                        double *r_c = A22 + static_cast<size_t>(r.row_off)
                                          + static_cast<size_t>(r.col_off) * ld_sz;
                        bool rect_done = false;
                        if (trailing_block_uses_gpu(want_metal, is_apple10, ro, r.mr, r.nc, jb, false)) {
                            const uint64_t tg0 = ozaki_mtl_now_ns();
                            const int rc = ozaki_metal_dgemm_blas_buffers_sync(
                                ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
                                r.mr, r.nc, jb,
                                -1.0,
                                sub_view(work_buf, base + r.row_off, k, work_ld),
                                sub_view(work_buf, base + r.col_off, k, work_ld),
                                1.0,
                                sub_view(work_buf, base + r.row_off, base + r.col_off, work_ld),
                                &gemm_opts, nullptr);
                            if (rc == 0) {
                                prof.gpu_trailing_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tg0);
                                prof.trailing_gpu_calls += 1;
                                rect_done = true;
                            } else if (!(rc == -1 &&
                                         (!colmajor_rect_all_finite(r.mr, jb, L21 + static_cast<size_t>(r.row_off), work_ld) ||
                                          !colmajor_rect_all_finite(r.nc, jb, L21 + static_cast<size_t>(r.col_off), work_ld) ||
                                          !colmajor_rect_all_finite(r.mr, r.nc, r_c, work_ld)))) {
                                err_rc = rc;
                                break;
                            }
                        }
                        if (!rect_done) {
                            const int rc = cpu_trailing_dgemm(
                                ro.trailing_backend, ro.panel_backend,
                                OZAKI_NO_TRANS, OZAKI_TRANS,
                                r.mr, r.nc, jb,
                                -1.0,
                                L21 + static_cast<size_t>(r.row_off), work_ld,
                                L21 + static_cast<size_t>(r.col_off), work_ld,
                                1.0,
                                r_c,
                                work_ld);
                            if (rc != 0) {
                                err_rc = rc;
                                break;
                            }
                            prof.trailing_cpu_calls += 1;
                        }
                    }
                    if (err_rc != 0) break;
                } else if (ro.trailing_backend == OZAKI_BACKEND_OPENBLAS &&
                           ozaki_cpu_openblas_has_lapack() == 0) {
                    /* GEMM-only OpenBLAS fallback: panel diagonal leaves + OpenBLAS off-diag rects */
                    const uint64_t td0 = ozaki_mtl_now_ns();
                    for (const DiagTile &d : diags) {
                        const int rc = panel_syrk_lower(
                            ro.panel_backend, d.size, jb, -1.0,
                            L21 + static_cast<size_t>(d.off), work_ld,
                            1.0,
                            A22 + static_cast<size_t>(d.off) + static_cast<size_t>(d.off) * ld_sz,
                            work_ld);
                        if (rc != 0) {
                            err_rc = rc;
                            break;
                        }
                        prof.trailing_cpu_calls += 1;
                    }
                    prof.cpu_diag_syrk_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - td0);
                    if (err_rc != 0) break;

                    for (const OffDiagRect &r : rects) {
                        const int rc = ozaki_cpu_openblas_dgemm(
                            OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS,
                            r.mr, r.nc, jb,
                            -1.0,
                            L21 + static_cast<size_t>(r.row_off), work_ld,
                            L21 + static_cast<size_t>(r.col_off), work_ld,
                            1.0,
                            A22 + static_cast<size_t>(r.row_off)
                                + static_cast<size_t>(r.col_off) * ld_sz,
                            work_ld);
                        if (rc != 0) {
                            err_rc = rc;
                            break;
                        }
                        prof.trailing_cpu_calls += 1;
                    }
                    if (err_rc != 0) break;
                } else {
                    /* CPU syrk_lower directly (OPENBLAS / ACCELERATE / CPU_NEON / small-tail METAL fallback) */
                    const int syrk_be = (ro.trailing_backend == OZAKI_BACKEND_METAL)
                        ? ro.panel_backend : ro.trailing_backend;
                    const uint64_t td0 = ozaki_mtl_now_ns();
                    const int rc = panel_syrk_lower(
                        syrk_be, m_rem, jb, -1.0, L21, work_ld, 1.0, A22, work_ld);
                    prof.cpu_diag_syrk_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - td0);
                    if (rc != 0) {
                        err_rc = rc;
                        break;
                    }
                    prof.trailing_cpu_calls += 1;
                }
            }

            k += jb;
        }

        if (err_rc == 0) {
            arena.copy_back(N, A, lda, true);
        }
        /* upper_guard restores strict upper triangle bit-for-bit after arena & async_guard unwind */
    }

    if (err_rc != 0) {
        return err_rc;
    }

    prof.actual_trailing_backend = resolve_actual_trailing_backend(
        ro.trailing_backend, ro.panel_backend, prof.trailing_gpu_calls, prof.trailing_cpu_calls);
    prof.total_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total_start);
    if (out_profile) {
        *out_profile = prof;
    }
    return info;
}

int ozaki_metal_dpotrf(
    ozaki_metal_ctx_t *ctx, int N, double *A, int lda,
    const ozaki_solver_options_t *opts, ozaki_solver_profile_t *out_profile) {
    return dpotrf_impl(ctx, N, A, lda, opts, out_profile, false);
}

static int dpotrs_impl(
    int N, int nrhs, const double *L, int lda,
    double *B, int ldb, int backend, bool legacy_auto) {
    if (N < 0 || nrhs < 0) return -1;
    const int min_ld = (N > 0) ? N : 1;
    if (lda < min_ld || ldb < min_ld) return -1;
    if (backend != OZAKI_BACKEND_AUTO && !solver_cpu_backend_available(backend, true)) return -1;
    if (N == 0 || nrhs == 0) return 0;
    if (!L || !B) return -1;

    if (backend == OZAKI_BACKEND_AUTO) {
        backend = legacy_auto ? ozaki_cpu_resolve_auto_backend(1) : resolve_solver_auto_panel_backend();
    }
    if (N >= 256 && nrhs <= 8 && backsolve_matrices_disjoint(N, nrhs, L, lda, B, ldb)) {
        fast_trsm_left_lower(N, nrhs, L, lda, B, ldb, false);
        fast_trsm_left_lower_trans(N, nrhs, L, lda, B, ldb);
        return 0;
    }
    if (panel_trsm_left_lower_notrans(backend, N, nrhs, L, lda, B, ldb) != 0) return -1;
    if (panel_trsm_left_lower_trans(backend, N, nrhs, L, lda, B, ldb) != 0) return -1;
    return 0;
}

int ozaki_dpotrs(
    int N, int nrhs, const double *L, int lda, double *B, int ldb) {
    return dpotrs_impl(N, nrhs, L, lda, B, ldb, OZAKI_BACKEND_AUTO, true);
}

int ozaki_dpotrs_with_backend(
    int N, int nrhs, const double *L, int lda, double *B, int ldb, int backend) {
    return dpotrs_impl(N, nrhs, L, lda, B, ldb, backend, false);
}

void ozaki_solver_set_hybrid_trailing(int, ozaki_hybrid_cpu_mode_t, double) {}

void ozaki_solver_get_hybrid_trailing(
    int *out_enabled, ozaki_hybrid_cpu_mode_t *out_cpu_mode, double *out_ratio) {
    if (out_enabled) *out_enabled = 0;
    if (out_cpu_mode) *out_cpu_mode = OZAKI_HYBRID_CPU_AUTO;
    if (out_ratio) *out_ratio = 0.15;
}

/* ============================================================================
 * Wave 3: Ozaki-II Mixed-Precision Iterative Refinement (LU & Cholesky)
 * ============================================================================ */

namespace {

struct IrCopyNormCtx {
    int N;
    const double *A;
    size_t lda_sz;
    double *A_work;
    double *partials;
    bool lower_only;
    bool zero_upper;
};

static void ir_copy_norm_worker(int tid, int nthreads, void *opaque) {
    const IrCopyNormCtx *ctx = static_cast<const IrCopyNormCtx *>(opaque);
    const int N = ctx->N;
    const size_t n_sz = static_cast<size_t>(N);
    const size_t lda_sz = ctx->lda_sz;
    double *loc = ctx->partials + static_cast<size_t>(tid) * n_sz;

    if (!ctx->lower_only) {
        const int j0 = static_cast<int>((n_sz * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads));
        const int j1 = static_cast<int>((n_sz * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads));
        for (int j = j0; j < j1; ++j) {
            const size_t j_sz = static_cast<size_t>(j);
            const double *src = ctx->A + j_sz * lda_sz;
            double *dst = ctx->A_work + j_sz * n_sz;
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            for (; i + 3 < N; i += 4) {
                const float64x2_t v0 = vld1q_f64(src + i);
                const float64x2_t v1 = vld1q_f64(src + i + 2);
                vst1q_f64(dst + i, v0);
                vst1q_f64(dst + i + 2, v1);
                vst1q_f64(loc + i,     vaddq_f64(vld1q_f64(loc + i),     vabsq_f64(v0)));
                vst1q_f64(loc + i + 2, vaddq_f64(vld1q_f64(loc + i + 2), vabsq_f64(v1)));
            }
            for (; i + 1 < N; i += 2) {
                const float64x2_t v0 = vld1q_f64(src + i);
                vst1q_f64(dst + i, v0);
                vst1q_f64(loc + i, vaddq_f64(vld1q_f64(loc + i), vabsq_f64(v0)));
            }
#endif
            for (; i < N; ++i) {
                const double v = src[i];
                dst[i] = v;
                loc[i] += std::fabs(v);
            }
        }
    } else {
        /* Block-cyclic 32-column stripes balance triangular column lengths evenly across cores;
         * reads ONLY lower triangle (i >= j) so upper NaN canaries are never touched. */
        const int stripe = 32;
        const int step = nthreads * stripe;
        for (int j0 = tid * stripe; j0 < N; j0 += step) {
            const int j1 = std::min(j0 + stripe, N);
            for (int j = j0; j < j1; ++j) {
                const size_t j_sz = static_cast<size_t>(j);
                const double *src = ctx->A + j_sz * lda_sz;
                double *dst = ctx->A_work + j_sz * n_sz;
                if (ctx->zero_upper && j > 0) memset(dst, 0, j_sz * sizeof(double));
                const double d = src[j];
                dst[j] = d;
                double col_acc = std::fabs(d);
                int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
                float64x2_t acc0 = vdupq_n_f64(0.0);
                float64x2_t acc1 = vdupq_n_f64(0.0);
                for (; i + 3 < N; i += 4) {
                    const float64x2_t v0 = vld1q_f64(src + i);
                    const float64x2_t v1 = vld1q_f64(src + i + 2);
                    vst1q_f64(dst + i, v0);
                    vst1q_f64(dst + i + 2, v1);
                    const float64x2_t a0 = vabsq_f64(v0);
                    const float64x2_t a1 = vabsq_f64(v1);
                    vst1q_f64(loc + i,     vaddq_f64(vld1q_f64(loc + i),     a0));
                    vst1q_f64(loc + i + 2, vaddq_f64(vld1q_f64(loc + i + 2), a1));
                    acc0 = vaddq_f64(acc0, a0);
                    acc1 = vaddq_f64(acc1, a1);
                }
                for (; i + 1 < N; i += 2) {
                    const float64x2_t v0 = vld1q_f64(src + i);
                    vst1q_f64(dst + i, v0);
                    const float64x2_t a0 = vabsq_f64(v0);
                    vst1q_f64(loc + i, vaddq_f64(vld1q_f64(loc + i), a0));
                    acc0 = vaddq_f64(acc0, a0);
                }
                const float64x2_t s = vaddq_f64(acc0, acc1);
                col_acc += vgetq_lane_f64(s, 0) + vgetq_lane_f64(s, 1);
#endif
                for (; i < N; ++i) {
                    const double v = src[i];
                    dst[i] = v;
                    const double av = std::fabs(v);
                    loc[i] += av;
                    col_acc += av;
                }
                loc[j] += col_acc;
            }
        }
    }
}

/* Fused single-pass copy A -> A_work AND compute ||A||_inf (eliminates a full 2.15 GB
 * strided read pass at 16K by streaming contiguous columns through L1D once). */
static double ir_copy_and_norm_matrix(
    int N, const double *A, int lda, double *A_work, bool lower_only, bool zero_upper) {
    if (N <= 0) return 0.0;
    const size_t n_sz = static_cast<size_t>(N);
    const size_t lda_sz = static_cast<size_t>(lda);
    int nworkers = 1;
    bool use_sme_team = false;
    if (N >= 512) {
        if (ozaki_cpu_sme_neon_available()) {
            int sme = 0, neon = 0;
            ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
            nworkers = ozaki_cpu_limit_threads(std::min(18, sme + neon));
            use_sme_team = (nworkers >= 2);
        } else {
            nworkers = 16;
        }
    }
    std::vector<double> partials(static_cast<size_t>(nworkers) * n_sz, 0.0);
    IrCopyNormCtx ctx = {N, A, lda_sz, A_work, partials.data(), lower_only, zero_upper};
    IrCopyNormCtx *ctx_ptr = &ctx;
    if (nworkers == 1) {
        ir_copy_norm_worker(0, 1, ctx_ptr);
    } else if (use_sme_team && ozaki_sme_run_team(nworkers, ir_copy_norm_worker, ctx_ptr) == 0) {
        /* Done on persistent SME pool */
    } else {
        ozaki_cpu_dispatch_apply(static_cast<size_t>(nworkers), ^(size_t t) {
            ir_copy_norm_worker(static_cast<int>(t), nworkers, ctx_ptr);
        });
    }
    double best = 0.0;
    for (size_t i = 0; i < n_sz; ++i) {
        double s = 0.0;
        for (int t = 0; t < nworkers; ++t) {
            s += partials[static_cast<size_t>(t) * n_sz + i];
        }
        if (!std::isfinite(s)) return s;
        if (s > best) best = s;
    }
    return best;
}

struct IrGemvColCtx {
    int N;
    int nrhs;
    const double *A;
    size_t lda_sz;
    const double *X;
    const double *B_orig; /* nullptr => R = +A*X; non-null => R = B_orig - A*X */
    double *R;
    double *y_partials;
    size_t part_stride;
    int actual_threads;
    alignas(128) std::atomic<int> col_cursor{0};
    SolverTeamBarrier bar;
};

static inline void ir_reduce_rows_range(
    size_t idx0, size_t idx1, int nthreads,
    const double *yp_base, size_t part_stride,
    const double *B_orig, double *R) {
    size_t idx = idx0;
#if defined(__APPLE__) && defined(__aarch64__)
    if (B_orig) {
        for (; idx + 3u < idx1; idx += 4u) {
            float64x2_t s0 = vld1q_f64(yp_base + idx);
            float64x2_t s1 = vld1q_f64(yp_base + idx + 2u);
            for (int t = 1; t < nthreads; ++t) {
                const double *yt = yp_base + static_cast<size_t>(t) * part_stride + idx;
                s0 = vaddq_f64(s0, vld1q_f64(yt));
                s1 = vaddq_f64(s1, vld1q_f64(yt + 2u));
            }
            vst1q_f64(R + idx,      vsubq_f64(vld1q_f64(B_orig + idx),      s0));
            vst1q_f64(R + idx + 2u, vsubq_f64(vld1q_f64(B_orig + idx + 2u), s1));
        }
    } else {
        for (; idx + 3u < idx1; idx += 4u) {
            float64x2_t s0 = vld1q_f64(yp_base + idx);
            float64x2_t s1 = vld1q_f64(yp_base + idx + 2u);
            for (int t = 1; t < nthreads; ++t) {
                const double *yt = yp_base + static_cast<size_t>(t) * part_stride + idx;
                s0 = vaddq_f64(s0, vld1q_f64(yt));
                s1 = vaddq_f64(s1, vld1q_f64(yt + 2u));
            }
            vst1q_f64(R + idx,      s0);
            vst1q_f64(R + idx + 2u, s1);
        }
    }
#endif
    for (; idx < idx1; ++idx) {
        double y_sum = yp_base[idx];
        for (int t = 1; t < nthreads; ++t) {
            y_sum += yp_base[static_cast<size_t>(t) * part_stride + idx];
        }
        R[idx] = B_orig ? (B_orig[idx] - y_sum) : y_sum;
    }
}

static void ir_gemv_col_team_worker(int tid, int nthreads, void *opaque) {
    IrGemvColCtx *ctx = static_cast<IrGemvColCtx *>(opaque);
    const int N = ctx->N;
    const int nrhs = ctx->nrhs;
    const size_t n_sz = static_cast<size_t>(N);
    const size_t block_elems = n_sz * static_cast<size_t>(nrhs);
    double *y_loc = ctx->y_partials + static_cast<size_t>(tid) * ctx->part_stride;
    std::memset(y_loc, 0, block_elems * sizeof(double));
    for (;;) {
        const int j0 = ctx->col_cursor.fetch_add(16, std::memory_order_relaxed);
        if (j0 >= N) break;
        const int j1 = std::min(j0 + 16, N);
        neon_gemv_col_accum_add_4col(N, j0, j1, nrhs, ctx->A, ctx->lda_sz, ctx->X, n_sz, y_loc, n_sz);
    }
    int local_sense = 0;
    ctx->bar.wait_n(local_sense, nthreads);
    const size_t idx0 = (block_elems * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads);
    const size_t idx1 = (block_elems * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads);
    ir_reduce_rows_range(idx0, idx1, nthreads, ctx->y_partials, ctx->part_stride, ctx->B_orig, ctx->R);
}

/* Compute R = B_orig - A * X (or R = +A * X when B_orig == nullptr) in native FP64.
 * Full-column atomic work-stealing NEON streaming for nrhs <= 4 saturates peak
 * LPDDR5X bandwidth (~240+ GB/s on M5 Pro). */
static int ir_compute_residual_general(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const double *A, int lda,
    const double *X, const double *B_orig, double *R,
    int cpu_backend, bool use_gpu_residual, const ozaki_metal_gemm_options_t *gpu_opts,
    std::vector<double> *y_partials_scratch = nullptr) {
    const size_t n_sz = static_cast<size_t>(N);
    const size_t lda_sz = static_cast<size_t>(lda);
    const size_t block_elems = n_sz * static_cast<size_t>(nrhs);
    if (nrhs <= 4) {
        if (N < 512) {
            if (B_orig) {
                memcpy(R, B_orig, block_elems * sizeof(double));
                neon_gemv_sub_col_block(N, N, nrhs, A, lda_sz, X, n_sz, R, n_sz);
            } else {
                memset(R, 0, block_elems * sizeof(double));
                neon_gemv_col_accum_add_4col(N, 0, N, nrhs, A, lda_sz, X, n_sz, R, n_sz);
            }
            return 0;
        }
        int nworkers = 16;
        bool use_sme_team = false;
        if (ozaki_cpu_sme_neon_available()) {
            int sme = 0, neon = 0;
            ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
            nworkers = ozaki_cpu_limit_threads(std::min(18, sme + neon));
            use_sme_team = (nworkers >= 2);
        }
        const size_t part_stride = (block_elems + 7u) & ~size_t{7};
        std::vector<double> local_partials;
        std::vector<double> &y_partials = y_partials_scratch ? *y_partials_scratch : local_partials;
        const size_t need_elems = static_cast<size_t>(nworkers) * part_stride;
        try {
            if (y_partials.size() < need_elems) {
                y_partials.resize(need_elems);
            }
        } catch (...) {
            if (B_orig) {
                memcpy(R, B_orig, block_elems * sizeof(double));
                neon_gemv_sub_col_block(N, N, nrhs, A, lda_sz, X, n_sz, R, n_sz);
            } else {
                memset(R, 0, block_elems * sizeof(double));
                neon_gemv_col_accum_add_4col(N, 0, N, nrhs, A, lda_sz, X, n_sz, R, n_sz);
            }
            return 0;
        }
        IrGemvColCtx gctx;
        gctx.N = N;
        gctx.nrhs = nrhs;
        gctx.A = A;
        gctx.lda_sz = lda_sz;
        gctx.X = X;
        gctx.B_orig = B_orig;
        gctx.R = R;
        gctx.y_partials = y_partials.data();
        gctx.part_stride = part_stride;
        gctx.actual_threads = nworkers;
        gctx.col_cursor.store(0, std::memory_order_relaxed);
        gctx.bar.nthreads = nworkers;
        if (use_sme_team && ozaki_sme_run_team(nworkers, ir_gemv_col_team_worker, &gctx) == 0) {
            return 0;
        }
        /* Deadlock-free 2-pass GCD fallback on non-SME Apple Silicon (e.g. M2). */
        double *yp_base = y_partials.data();
        ozaki_cpu_dispatch_apply(static_cast<size_t>(nworkers), ^(size_t t) {
            const int j0 = static_cast<int>((n_sz * t) / static_cast<size_t>(nworkers));
            const int j1 = static_cast<int>((n_sz * (t + 1u)) / static_cast<size_t>(nworkers));
            double *yl = yp_base + t * part_stride;
            std::memset(yl, 0, block_elems * sizeof(double));
            neon_gemv_col_accum_add_4col(N, j0, j1, nrhs, A, lda_sz, X, n_sz, yl, n_sz);
        });
        ir_reduce_rows_range(0u, block_elems, nworkers, yp_base, part_stride, B_orig, R);
        return 0;
    }
    if (B_orig) {
        memcpy(R, B_orig, block_elems * sizeof(double));
    } else {
        memset(R, 0, block_elems * sizeof(double));
    }
    if (use_gpu_residual && ctx && gpu_opts && B_orig) {
        ozaki_metal_gemm_options_t ropt = *gpu_opts;
        ropt.s = 16;
        ropt.backend = OZAKI_BACKEND_METAL;
        if (ozaki_metal_dgemm_blas(
                ctx, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                N, nrhs, N, -1.0, A, lda, X, N, 1.0, R, N, &ropt, nullptr) == 0) {
            return 0;
        }
        memcpy(R, B_orig, block_elems * sizeof(double));
    }
    return cpu_trailing_dgemm(
        cpu_backend, cpu_backend, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        N, nrhs, N, B_orig ? -1.0 : 1.0, A, lda, X, N, B_orig ? 1.0 : 0.0, R, N);
}

struct IrSymLowerTeamCtx {
    int N;
    int cb;
    const double *A;
    size_t lda_sz;
    const double *X_sub;
    const double *B_sub; /* nullptr => R_sub = +A_sym * X_sub */
    double *R_sub;
    double *yp_base;
    size_t part_stride;
    alignas(128) std::atomic<int> col_cursor{0};
    SolverTeamBarrier bar;
};

static inline void ir_sym_lower_col_range_add(
    int j0, int j1, int N, int cb,
    const double *A, size_t lda_sz, const double *X_sub, double *y_loc) {
    const size_t n_sz = static_cast<size_t>(N);
    for (int j = j0; j < j1; ++j) {
        const double *col = A + static_cast<size_t>(j) * lda_sz;
        const double diag = col[j];
        for (int c = 0; c < cb; ++c) {
            const double *xc = X_sub + static_cast<size_t>(c) * n_sz;
            double *yc = y_loc + static_cast<size_t>(c) * n_sz;
            const double xj = xc[j];
            double dot = diag * xj;
            int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float64x2_t vxj = vdupq_n_f64(xj);
            float64x2_t vd0 = vdupq_n_f64(0.0);
            float64x2_t vd1 = vdupq_n_f64(0.0);
            for (; i + 3 < N; i += 4) {
                const float64x2_t a0 = vld1q_f64(col + i);
                const float64x2_t a1 = vld1q_f64(col + i + 2);
                vst1q_f64(yc + i,     vfmaq_f64(vld1q_f64(yc + i),     a0, vxj));
                vst1q_f64(yc + i + 2, vfmaq_f64(vld1q_f64(yc + i + 2), a1, vxj));
                vd0 = vfmaq_f64(vd0, a0, vld1q_f64(xc + i));
                vd1 = vfmaq_f64(vd1, a1, vld1q_f64(xc + i + 2));
            }
            for (; i + 1 < N; i += 2) {
                const float64x2_t a0 = vld1q_f64(col + i);
                vst1q_f64(yc + i, vfmaq_f64(vld1q_f64(yc + i), a0, vxj));
                vd0 = vfmaq_f64(vd0, a0, vld1q_f64(xc + i));
            }
            const float64x2_t vd = vaddq_f64(vd0, vd1);
            dot += vgetq_lane_f64(vd, 0) + vgetq_lane_f64(vd, 1);
#endif
            for (; i < N; ++i) {
                const double aij = col[i];
                yc[i] = std::fma(aij, xj, yc[i]);
                dot = std::fma(aij, xc[i], dot);
            }
            yc[j] += dot;
        }
    }
}

static inline void ir_sym_lower_accum_stripes(
    int tid, int nthreads, int N, int cb,
    const double *A, size_t lda_sz, const double *X_sub, double *y_loc) {
    const size_t n_sz = static_cast<size_t>(N);
    std::memset(y_loc, 0, n_sz * static_cast<size_t>(cb) * sizeof(double));
    const int stripe = 32;
    const int step = nthreads * stripe;
    for (int j0 = tid * stripe; j0 < N; j0 += step) {
        ir_sym_lower_col_range_add(j0, std::min(j0 + stripe, N), N, cb, A, lda_sz, X_sub, y_loc);
    }
}

static void ir_sym_lower_team_worker(int tid, int nthreads, void *opaque) {
    IrSymLowerTeamCtx *ctx = static_cast<IrSymLowerTeamCtx *>(opaque);
    const size_t block_elems = static_cast<size_t>(ctx->N) * static_cast<size_t>(ctx->cb);
    double *y_loc = ctx->yp_base + static_cast<size_t>(tid) * ctx->part_stride;
    std::memset(y_loc, 0, block_elems * sizeof(double));
    for (;;) {
        const int j0 = ctx->col_cursor.fetch_add(16, std::memory_order_relaxed);
        if (j0 >= ctx->N) break;
        const int j1 = std::min(j0 + 16, ctx->N);
        ir_sym_lower_col_range_add(j0, j1, ctx->N, ctx->cb, ctx->A, ctx->lda_sz, ctx->X_sub, y_loc);
    }
    int local_sense = 0;
    ctx->bar.wait_n(local_sense, nthreads);
    const size_t idx0 = (block_elems * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads);
    const size_t idx1 = (block_elems * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads);
    ir_reduce_rows_range(idx0, idx1, nthreads, ctx->yp_base, ctx->part_stride, ctx->B_sub, ctx->R_sub);
}

/* Compute R = B_orig - A_sym * X (or R = +A_sym * X when B_orig == nullptr) reading ONLY
 * lower triangle of A (i >= j). Persistent 18-core SME team + parallel reduction (~4.8ms @ 16K). */
static int ir_compute_residual_sym_lower(
    int N, int nrhs, const double *A, int lda,
    const double *X, const double *B_orig, double *R,
    std::vector<double> *y_partials_scratch = nullptr) {
    const size_t n_sz = static_cast<size_t>(N);
    const size_t lda_sz = static_cast<size_t>(lda);
    int nworkers = 1;
    bool use_sme_team = false;
    if (N >= 512) {
        if (ozaki_cpu_sme_neon_available()) {
            int sme = 0, neon = 0;
            ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
            nworkers = ozaki_cpu_limit_threads(std::min(18, sme + neon));
            use_sme_team = (nworkers >= 2);
        } else {
            nworkers = 16;
        }
    }

    std::vector<double> local_partials;
    std::vector<double> &y_partials = y_partials_scratch ? *y_partials_scratch : local_partials;

    /* Process up to 4 RHS columns per pass to bound thread-local accumulation scratch. */
    for (int c0 = 0; c0 < nrhs; c0 += 4) {
        const int cb = std::min(4, nrhs - c0);
        const size_t block_elems = n_sz * static_cast<size_t>(cb);
        const size_t part_stride = (block_elems + 7u) & ~size_t{7};
        try {
            const size_t need = static_cast<size_t>(nworkers) * part_stride;
            if (y_partials.size() < need) y_partials.resize(need);
        } catch (...) {
            return -2;
        }
        double *yp_base = y_partials.data();
        const double *X_sub = X + static_cast<size_t>(c0) * n_sz;
        const double *B_sub = B_orig ? (B_orig + static_cast<size_t>(c0) * n_sz) : nullptr;
        double *R_sub = R + static_cast<size_t>(c0) * n_sz;

        if (nworkers == 1) {
            ir_sym_lower_accum_stripes(0, 1, N, cb, A, lda_sz, X_sub, yp_base);
            ir_reduce_rows_range(0u, block_elems, 1, yp_base, part_stride, B_sub, R_sub);
            continue;
        }
        IrSymLowerTeamCtx sctx;
        sctx.N = N;
        sctx.cb = cb;
        sctx.A = A;
        sctx.lda_sz = lda_sz;
        sctx.X_sub = X_sub;
        sctx.B_sub = B_sub;
        sctx.R_sub = R_sub;
        sctx.yp_base = yp_base;
        sctx.part_stride = part_stride;
        sctx.col_cursor.store(0, std::memory_order_relaxed);
        sctx.bar.nthreads = nworkers;
        if (use_sme_team && ozaki_sme_run_team(nworkers, ir_sym_lower_team_worker, &sctx) == 0) {
            continue;
        }
        ozaki_cpu_dispatch_apply(static_cast<size_t>(nworkers), ^(size_t t) {
            ir_sym_lower_accum_stripes(
                static_cast<int>(t), nworkers, N, cb, A, lda_sz, X_sub,
                yp_base + t * part_stride);
        });
        ir_reduce_rows_range(0u, block_elems, nworkers, yp_base, part_stride, B_sub, R_sub);
    }
    return 0;
}

static double ir_eval_hpl_error(
    int N, int nrhs, double norm_a_inf,
    const double *X, const double *B_orig, const double *R) {
    if (N <= 0 || nrhs <= 0) return 0.0;
    if (!std::isfinite(norm_a_inf)) return INFINITY;
    const size_t n_sz = static_cast<size_t>(N);
    double worst = 0.0;
    for (int c = 0; c < nrhs; ++c) {
        const double *xc = X + static_cast<size_t>(c) * n_sz;
        const double *bc = B_orig + static_cast<size_t>(c) * n_sz;
        const double *rc = R + static_cast<size_t>(c) * n_sz;
        double nr = 0.0, nx = 0.0, nb = 0.0;
        for (int i = 0; i < N; ++i) {
            const double rv = std::fabs(rc[i]);
            const double xv = std::fabs(xc[i]);
            const double bv = std::fabs(bc[i]);
            if (!std::isfinite(rv) || !std::isfinite(xv)) return INFINITY;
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

static void ir_copy_matrix_to_work(int N, const double *A, int lda, double *A_work, bool lower_only) {
    const size_t n_sz = static_cast<size_t>(N);
    const size_t lda_sz = static_cast<size_t>(lda);
    const auto copy_range = [&](int j0, int j1) {
        for (int j = j0; j < j1; ++j) {
            const size_t j_sz = static_cast<size_t>(j);
            if (lower_only) {
                if (j > 0) memset(A_work + j_sz * n_sz, 0, j_sz * sizeof(double));
                memcpy(A_work + j_sz * n_sz + j_sz,
                       A + j_sz * lda_sz + j_sz,
                       static_cast<size_t>(N - j) * sizeof(double));
            } else {
                memcpy(A_work + j_sz * n_sz, A + j_sz * lda_sz, n_sz * sizeof(double));
            }
        }
    };
    if (N < 512) {
        copy_range(0, N);
        return;
    }
    const size_t nchunks = 16u;
    ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
        const int j0 = static_cast<int>((n_sz * ch) / nchunks);
        const int j1 = static_cast<int>((n_sz * (ch + 1u)) / nchunks);
        copy_range(j0, j1);
    });
}

struct IrAlignedBuf {
    double *ptr = nullptr;
    ~IrAlignedBuf() {
        free(ptr);
        ptr = nullptr;
    }
    bool alloc_page_aligned(size_t nelems) {
        const size_t ps = ozaki_mtl_host_page_size();
        if (nelems > (SIZE_MAX - ps) / sizeof(double)) return false;
        const size_t raw = nelems * sizeof(double);
        size_t aligned = ((raw + ps - 1u) / ps) * ps;
        if (aligned == 0) aligned = ps;
        void *mem = nullptr;
        if (posix_memalign(&mem, ps, aligned) != 0 || !mem) return false;
        ptr = static_cast<double *>(mem);
        if (aligned > raw) {
            memset(static_cast<uint8_t *>(mem) + raw, 0, aligned - raw);
        }
        return true;
    }
};

/* ============================================================================
 * Round 8: Preconditioned FP64 FGMRES-IR (LU) & PCG-IR (Cholesky) for nrhs == 1
 * ============================================================================ */

static int ir_parse_krylov_mode(void) {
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

static inline double ir_vec_max_abs(int N, const double *v, bool &all_finite) {
    all_finite = true;
    double best = 0.0;
    for (int i = 0; i < N; ++i) {
        const double a = std::fabs(v[i]);
        if (!std::isfinite(a)) {
            all_finite = false;
            return INFINITY;
        }
        if (a > best) best = a;
    }
    return best;
}

static inline double ir_vec_nrm2_scaled(int N, const double *v) {
    bool fin = true;
    const double mx = ir_vec_max_abs(N, v, fin);
    if (!fin) return INFINITY;
    if (mx == 0.0) return 0.0;
    const double inv = 1.0 / mx;
    double s = 0.0;
    for (int i = 0; i < N; ++i) {
        const double t = v[i] * inv;
        s = std::fma(t, t, s);
    }
    return mx * std::sqrt(s);
}

static inline double ir_vec_dot(int N, const double *a, const double *b) {
    int i = 0;
    double sum = 0.0;
#if defined(__APPLE__) && defined(__aarch64__)
    float64x2_t d0 = vdupq_n_f64(0.0);
    float64x2_t d1 = vdupq_n_f64(0.0);
    float64x2_t d2 = vdupq_n_f64(0.0);
    float64x2_t d3 = vdupq_n_f64(0.0);
    for (; i + 7 < N; i += 8) {
        d0 = vfmaq_f64(d0, vld1q_f64(a + i),     vld1q_f64(b + i));
        d1 = vfmaq_f64(d1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
        d2 = vfmaq_f64(d2, vld1q_f64(a + i + 4), vld1q_f64(b + i + 4));
        d3 = vfmaq_f64(d3, vld1q_f64(a + i + 6), vld1q_f64(b + i + 6));
    }
    for (; i + 1 < N; i += 2) {
        d0 = vfmaq_f64(d0, vld1q_f64(a + i), vld1q_f64(b + i));
    }
    const float64x2_t s01 = vaddq_f64(vaddq_f64(d0, d1), vaddq_f64(d2, d3));
    sum = vgetq_lane_f64(s01, 0) + vgetq_lane_f64(s01, 1);
#endif
    for (; i < N; ++i) {
        sum = std::fma(a[i], b[i], sum);
    }
    return sum;
}

static inline void ir_vec_axpy(int N, double alpha, const double *x, double *y) {
    if (alpha == 0.0) return;
    int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
    const float64x2_t va = vdupq_n_f64(alpha);
    for (; i + 3 < N; i += 4) {
        vst1q_f64(y + i,     vfmaq_f64(vld1q_f64(y + i),     vld1q_f64(x + i),     va));
        vst1q_f64(y + i + 2, vfmaq_f64(vld1q_f64(y + i + 2), vld1q_f64(x + i + 2), va));
    }
    for (; i + 1 < N; i += 2) {
        vst1q_f64(y + i, vfmaq_f64(vld1q_f64(y + i), vld1q_f64(x + i), va));
    }
#endif
    for (; i < N; ++i) {
        y[i] = std::fma(alpha, x[i], y[i]);
    }
}

template <typename SolveFn, typename MatvecFn, typename ResidualFn>
static bool ir_fgmres_refine_col(
    int N, double norm_a_inf, const double *b_orig,
    double *x_cur, double *r_cur, double &hpl,
    int max_iters, double target_hpl, int &used_iters,
    SolveFn &&run_solve, MatvecFn &&run_matvec, ResidualFn &&run_residual) {
    if (N <= 0 || !std::isfinite(norm_a_inf) || !(norm_a_inf > 0.0) || !std::isfinite(hpl)) {
        return false;
    }
    bool b_fin = true;
    const double max_b = ir_vec_max_abs(N, b_orig, b_fin);
    if (!b_fin) return false;
    if (max_b == 0.0) {
        std::memset(x_cur, 0, static_cast<size_t>(N) * sizeof(double));
        std::memset(r_cur, 0, static_cast<size_t>(N) * sizeof(double));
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

    std::vector<double> V, Z, w, x_trial;
    std::vector<double> H, cs, sn, g, y_sol;
    try {
        V.resize(static_cast<size_t>(m_max + 1) * n_sz);
        Z.resize(static_cast<size_t>(m_max) * n_sz);
        w.resize(n_sz);
        x_trial.resize(n_sz);
        H.resize(static_cast<size_t>(m_max + 1) * static_cast<size_t>(m_max), 0.0);
        cs.resize(static_cast<size_t>(m_max), 0.0);
        sn.resize(static_cast<size_t>(m_max), 0.0);
        g.resize(static_cast<size_t>(m_max + 1), 0.0);
        y_sol.resize(static_cast<size_t>(m_max), 0.0);
    } catch (...) {
        return false;
    }

    const size_t h_ld = static_cast<size_t>(m_max + 1);
    for (int outer = 0; outer < 3 && used_iters < max_iters && !(hpl <= target_hpl); ++outer) {
        bool r_fin = true;
        const double max_r = ir_vec_max_abs(N, r_cur, r_fin);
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

        double *v0 = V.data();
        for (int i = 0; i < N; ++i) v0[i] = r_cur[i] * s_r_down;
        const double beta = ir_vec_nrm2_scaled(N, v0);
        if (!std::isfinite(beta) || beta == 0.0) break;
        const double inv_beta = 1.0 / beta;
        for (int i = 0; i < N; ++i) v0[i] *= inv_beta;

        bool x_fin = true;
        const double max_x = ir_vec_max_abs(N, x_cur, x_fin);
        if (!x_fin) return false;
        const double denom_est = static_cast<double>(N) * DBL_EPSILON * (norm_a_inf * max_x + max_b);

        const int m_cap = std::min(max_iters - used_iters, m_max);
        std::fill(H.begin(), H.end(), 0.0);
        std::fill(g.begin(), g.end(), 0.0);
        g[0] = beta;

        int k_done = 0;
        double prev_res2 = beta;
        double last_est_hpl = INFINITY;
        int stall_count = 0;
        bool stagnated = false;

        for (int j = 0; j < m_cap; ++j) {
            const double *vj = V.data() + static_cast<size_t>(j) * n_sz;
            double *zj = Z.data() + static_cast<size_t>(j) * n_sz;
            for (int i = 0; i < N; ++i) zj[i] = vj[i] * scale_a_up;
            if (run_solve(zj) != 0) return false;
            bool z_fin = true;
            (void)ir_vec_max_abs(N, zj, z_fin);
            if (!z_fin) return false;

            if (run_matvec(zj, w.data()) != 0) return false;
            for (int i = 0; i < N; ++i) w[static_cast<size_t>(i)] *= scale_a_dn;

            /* 2-pass Modified Gram-Schmidt for full FP64 orthogonality. */
            for (int i = 0; i <= j; ++i) {
                const double *vi = V.data() + static_cast<size_t>(i) * n_sz;
                const double hij = ir_vec_dot(N, vi, w.data());
                H[static_cast<size_t>(j) * h_ld + static_cast<size_t>(i)] = hij;
                ir_vec_axpy(N, -hij, vi, w.data());
            }
            for (int i = 0; i <= j; ++i) {
                const double *vi = V.data() + static_cast<size_t>(i) * n_sz;
                const double corr = ir_vec_dot(N, vi, w.data());
                H[static_cast<size_t>(j) * h_ld + static_cast<size_t>(i)] += corr;
                ir_vec_axpy(N, -corr, vi, w.data());
            }
            const double h_next = ir_vec_nrm2_scaled(N, w.data());
            H[static_cast<size_t>(j) * h_ld + static_cast<size_t>(j + 1)] = h_next;
            if (!std::isfinite(h_next)) return false;

            if (h_next > 0.0) {
                double *v_next = V.data() + static_cast<size_t>(j + 1) * n_sz;
                const double inv_h = 1.0 / h_next;
                for (int i = 0; i < N; ++i) v_next[i] = w[static_cast<size_t>(i)] * inv_h;
            }

            /* Apply previous Givens rotations and compute new rotation j. */
            double *hj = H.data() + static_cast<size_t>(j) * h_ld;
            for (int i = 0; i < j; ++i) {
                const double ci = cs[static_cast<size_t>(i)];
                const double si = sn[static_cast<size_t>(i)];
                const double tmp = ci * hj[i] + si * hj[i + 1];
                hj[i + 1] = -si * hj[i] + ci * hj[i + 1];
                hj[i] = tmp;
            }
            const double denom_g = std::hypot(hj[j], hj[j + 1]);
            if (denom_g == 0.0 || !std::isfinite(denom_g)) break;
            cs[static_cast<size_t>(j)] = hj[j] / denom_g;
            sn[static_cast<size_t>(j)] = hj[j + 1] / denom_g;
            hj[j] = cs[static_cast<size_t>(j)] * hj[j] + sn[static_cast<size_t>(j)] * hj[j + 1];
            hj[j + 1] = 0.0;

            const double gj_old = g[static_cast<size_t>(j)];
            g[static_cast<size_t>(j)]     = cs[static_cast<size_t>(j)] * gj_old;
            g[static_cast<size_t>(j + 1)] = -sn[static_cast<size_t>(j)] * gj_old;

            k_done = j + 1;
            used_iters += 1;

            const double res2 = std::fabs(g[static_cast<size_t>(j + 1)]);
            if (!std::isfinite(res2)) return false;

            /* Exact Arnoldi inf-norm residual estimate via inverse Givens (eliminates sqrt(N) pessimism!). */
            double est_inf = res2 * r_up_scale;
            if (res2 == 0.0) {
                est_inf = 0.0;
            } else if (h_next > 0.0) {
                double q_coef[12] = {};
                q_coef[j + 1] = g[static_cast<size_t>(j + 1)];
                for (int i = j; i >= 0; --i) {
                    const double qi = q_coef[i];
                    const double qi1 = q_coef[i + 1];
                    const double ci = cs[static_cast<size_t>(i)];
                    const double si = sn[static_cast<size_t>(i)];
                    q_coef[i]     = ci * qi - si * qi1;
                    q_coef[i + 1] = si * qi + ci * qi1;
                }
                double max_ri = 0.0;
                const int nv = j + 2;
                for (int r = 0; r < N; ++r) {
                    double acc = 0.0;
                    for (int p = 0; p < nv; ++p) {
                        acc = std::fma(q_coef[p], V[static_cast<size_t>(p) * n_sz + static_cast<size_t>(r)], acc);
                    }
                    const double av = std::fabs(acc);
                    if (av > max_ri) max_ri = av;
                }
                est_inf = max_ri * r_up_scale;
            }
            const double est_hpl = (denom_est > 0.0) ? (est_inf / denom_est) : est_inf;
            last_est_hpl = est_hpl;
            if (est_hpl <= 0.55 * target_hpl || h_next <= 1e-14 * beta) {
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

        /* Back-substitute upper-triangular H[0..k_done-1, 0..k_done-1] * y = g. */
        bool y_ok = true;
        for (int i = k_done - 1; i >= 0; --i) {
            double s = g[static_cast<size_t>(i)];
            for (int j = i + 1; j < k_done; ++j) {
                s -= H[static_cast<size_t>(j) * h_ld + static_cast<size_t>(i)] * y_sol[static_cast<size_t>(j)];
            }
            const double diag = H[static_cast<size_t>(i) * h_ld + static_cast<size_t>(i)];
            if (!std::isfinite(diag) || diag == 0.0) {
                y_ok = false;
                break;
            }
            y_sol[static_cast<size_t>(i)] = s / diag;
            if (!std::isfinite(y_sol[static_cast<size_t>(i)])) {
                y_ok = false;
                break;
            }
        }
        if (!y_ok) break;

        std::fill(w.begin(), w.end(), 0.0);
        for (int j = 0; j < k_done; ++j) {
            ir_vec_axpy(N, y_sol[static_cast<size_t>(j)], Z.data() + static_cast<size_t>(j) * n_sz, w.data());
        }
        double dx_max = 0.0, x_trial_max = 0.0;
        for (int i = 0; i < N; ++i) {
            const double dx_i = w[static_cast<size_t>(i)] * dx_scale;
            const double xt_i = x_cur[i] + dx_i;
            x_trial[static_cast<size_t>(i)] = xt_i;
            if (!std::isfinite(xt_i)) {
                return true; /* Leave previous x_cur intact; let caller escalate */
            }
            const double adx = std::fabs(dx_i);
            const double axt = std::fabs(xt_i);
            if (adx > dx_max) dx_max = adx;
            if (axt > x_trial_max) x_trial_max = axt;
        }

        /* Drift-guarded fast accept: when r0 & dx are small (<= 1%), Arnoldi residual drift
         * is rigorously bounded in HPL units, eliminating a redundant verification matvec!
         * Otherwise (ill-conditioned, large dx, borderline est_hpl), run exact TRUE residual. */
        const double base_denom = norm_a_inf * x_trial_max + max_b;
        const double drift_hpl = (base_denom > 0.0)
            ? (4.0 * (norm_a_inf * dx_max + static_cast<double>(k_done + 1) * max_r) / base_denom)
            : INFINITY;
        const double safe_hpl = 1.05 * last_est_hpl + drift_hpl;
        if (outer == 0 && !stagnated &&
            dx_max <= 0.01 * max_x && max_r <= 0.01 * base_denom &&
            std::isfinite(safe_hpl) && safe_hpl <= 0.65 * target_hpl) {
            std::memcpy(x_cur, x_trial.data(), n_sz * sizeof(double));
            hpl = safe_hpl;
            break;
        }

        /* Exact TRUE FP64 residual verification (HPL is NEVER fooled!). */
        const double prev_hpl = hpl;
        if (run_residual(x_trial.data(), w.data()) != 0) return false;
        const double trial_hpl = ir_eval_hpl_error(N, 1, norm_a_inf, x_trial.data(), b_orig, w.data());
        if (std::isfinite(trial_hpl) && trial_hpl <= hpl) {
            std::memcpy(x_cur, x_trial.data(), n_sz * sizeof(double));
            std::memcpy(r_cur, w.data(), n_sz * sizeof(double));
            hpl = trial_hpl;
        } else {
            break;
        }
        if (hpl <= target_hpl || stagnated || hpl > 0.5 * prev_hpl) break;
    }
    return true;
}

template <typename SolveFn, typename MatvecFn, typename ResidualFn>
static bool ir_pcg_refine_col(
    int N, double norm_a_inf, const double *b_orig,
    double *x_cur, double *r_cur, double &hpl,
    int max_iters, double target_hpl, int &used_iters,
    SolveFn &&run_solve, MatvecFn &&run_matvec, ResidualFn &&run_residual) {
    if (N <= 0 || !std::isfinite(norm_a_inf) || !(norm_a_inf > 0.0) || !std::isfinite(hpl)) {
        return false;
    }
    bool b_fin = true;
    const double max_b = ir_vec_max_abs(N, b_orig, b_fin);
    if (!b_fin) return false;
    if (max_b == 0.0) {
        std::memset(x_cur, 0, static_cast<size_t>(N) * sizeof(double));
        std::memset(r_cur, 0, static_cast<size_t>(N) * sizeof(double));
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
    std::vector<double> r_cg, z, p, q, u, x_trial;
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

    for (int outer = 0; outer < 3 && used_iters < max_iters && !(hpl <= target_hpl); ++outer) {
        bool r_fin = true;
        const double max_r = ir_vec_max_abs(N, r_cur, r_fin);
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
            r_cg[static_cast<size_t>(i)] = r_cur[i] * s_r_down;
            u[static_cast<size_t>(i)] = 0.0;
            z[static_cast<size_t>(i)] = r_cg[static_cast<size_t>(i)] * scale_a_up;
        }
        if (run_solve(z.data()) != 0) return false;
        double rho = ir_vec_dot(N, r_cg.data(), z.data());
        if (!std::isfinite(rho) || !(rho > 0.0)) return false;
        std::memcpy(p.data(), z.data(), n_sz * sizeof(double));

        bool x_fin = true;
        const double max_x = ir_vec_max_abs(N, x_cur, x_fin);
        if (!x_fin) return false;
        const double denom_est = static_cast<double>(N) * DBL_EPSILON * (norm_a_inf * max_x + max_b);
        const double r0_norm = ir_vec_nrm2_scaled(N, r_cg.data());

        const int budget = max_iters - used_iters;
        double prev_rn = r0_norm;
        double last_est_hpl = INFINITY;
        int stall_count = 0;
        bool stagnated = false;
        bool non_spd_hit = false;
        int inner_done = 0;

        for (int it = 0; it < budget; ++it) {
            if (run_matvec(p.data(), q.data()) != 0) return false;
            for (int i = 0; i < N; ++i) q[static_cast<size_t>(i)] *= scale_a_dn;

            const double pq = ir_vec_dot(N, p.data(), q.data());
            if (!std::isfinite(pq) || !(pq > 0.0)) {
                non_spd_hit = true;
                break;
            }
            const double alpha = rho / pq;
            if (!std::isfinite(alpha)) {
                non_spd_hit = true;
                break;
            }
            ir_vec_axpy(N, alpha, p.data(), u.data());
            ir_vec_axpy(N, -alpha, q.data(), r_cg.data());
            used_iters += 1;
            inner_done += 1;

            bool rc_fin = true;
            const double max_rc = ir_vec_max_abs(N, r_cg.data(), rc_fin);
            if (!rc_fin) return false;
            const double est_hpl = (denom_est > 0.0) ? ((max_rc * r_up_scale) / denom_est) : (max_rc * r_up_scale);
            last_est_hpl = est_hpl;
            if (est_hpl <= 0.55 * target_hpl || max_rc == 0.0 || it + 1 == budget) {
                break;
            }
            if (it >= 3) {
                const double cur_rn = ir_vec_nrm2_scaled(N, r_cg.data());
                if (cur_rn > 0.75 * prev_rn) stall_count += 1;
                else stall_count = 0;
                prev_rn = cur_rn;
                if ((it >= 4 && cur_rn > 0.30 * r0_norm) || (it >= 5 && stall_count >= 3)) {
                    stagnated = true;
                    break;
                }
            }

            for (int i = 0; i < N; ++i) z[static_cast<size_t>(i)] = r_cg[static_cast<size_t>(i)] * scale_a_up;
            if (run_solve(z.data()) != 0) return false;
            const double rho_new = ir_vec_dot(N, r_cg.data(), z.data());
            if (!std::isfinite(rho_new) || !(rho_new > 0.0)) {
                non_spd_hit = true;
                break;
            }
            const double beta_cg = rho_new / rho;
            if (!std::isfinite(beta_cg)) break;
            for (int i = 0; i < N; ++i) {
                p[static_cast<size_t>(i)] = z[static_cast<size_t>(i)] + beta_cg * p[static_cast<size_t>(i)];
            }
            rho = rho_new;
        }

        if (inner_done == 0) return false; /* Cleanly fall back to classic IR */

        double dx_max = 0.0, x_trial_max = 0.0;
        for (int i = 0; i < N; ++i) {
            const double dx_i = u[static_cast<size_t>(i)] * dx_scale;
            const double xt_i = x_cur[i] + dx_i;
            x_trial[static_cast<size_t>(i)] = xt_i;
            if (!std::isfinite(xt_i)) {
                return !non_spd_hit;
            }
            const double adx = std::fabs(dx_i);
            const double axt = std::fabs(xt_i);
            if (adx > dx_max) dx_max = adx;
            if (axt > x_trial_max) x_trial_max = axt;
        }

        /* Drift-guarded fast accept: skips redundant final symmetric matvec when safe! */
        const double base_denom = norm_a_inf * x_trial_max + max_b;
        const double drift_hpl = (base_denom > 0.0)
            ? (4.0 * (norm_a_inf * dx_max + static_cast<double>(inner_done + 1) * max_r) / base_denom)
            : INFINITY;
        const double safe_hpl = 1.05 * last_est_hpl + drift_hpl;
        if (outer == 0 && !stagnated && !non_spd_hit &&
            dx_max <= 0.01 * max_x && max_r <= 0.01 * base_denom &&
            std::isfinite(safe_hpl) && safe_hpl <= 0.65 * target_hpl) {
            std::memcpy(x_cur, x_trial.data(), n_sz * sizeof(double));
            hpl = safe_hpl;
            break;
        }

        /* Exact TRUE FP64 lower-only symmetric residual verification. */
        const double prev_hpl = hpl;
        if (run_residual(x_trial.data(), q.data()) != 0) return false;
        const double trial_hpl = ir_eval_hpl_error(N, 1, norm_a_inf, x_trial.data(), b_orig, q.data());
        if (std::isfinite(trial_hpl) && trial_hpl <= hpl) {
            std::memcpy(x_cur, x_trial.data(), n_sz * sizeof(double));
            std::memcpy(r_cur, q.data(), n_sz * sizeof(double));
            hpl = trial_hpl;
        } else {
            return !non_spd_hit;
        }
        if (hpl <= target_hpl || stagnated || hpl > 0.5 * prev_hpl) break;
        if (non_spd_hit) return false; /* Let classic IR finish if remaining budget allows */
    }
    return true;
}

static int solve_ir_common(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const double *A, int lda, double *B, int ldb,
    const ozaki_ir_options_t *opts, ozaki_ir_info_t *out_info,
    bool is_chol) {
    const uint64_t t_total_start = ozaki_mtl_now_ns();
    if (out_info) memset(out_info, 0, sizeof(*out_info));

    if (N < 0 || nrhs < 0) return -1;
    const int min_ld = (N > 0) ? N : 1;
    if (lda < min_ld || ldb < min_ld) return -1;

    ozaki_ir_options_t raw_ir;
    if (opts) {
        raw_ir = *opts;
    } else {
        ozaki_ir_options_init(&raw_ir);
    }
    const int s_factor = (raw_ir.s_factor == 0) ? 10 : raw_ir.s_factor;
    const int s_fallback = (raw_ir.s_fallback == 0) ? 16 : raw_ir.s_fallback;
    const int max_iters = (raw_ir.max_iters == 0) ? 10 : raw_ir.max_iters;
    const double target_hpl = (raw_ir.target_hpl_err <= 0.0) ? 0.01 : raw_ir.target_hpl_err;
    if (s_factor < 8 || s_factor > OZAKI_MAX_MODULI ||
        s_fallback < 14 || s_fallback > OZAKI_MAX_MODULI ||
        max_iters < 1 || max_iters > 64 ||
        !std::isfinite(target_hpl) ||
        (raw_ir.use_gpu_residual != 0 && raw_ir.use_gpu_residual != 1)) {
        return -1;
    }

    ozaki_solver_options_t factor_opts = raw_ir.solver_opts;
    factor_opts.s = s_factor;
    ResolvedSolverOptions ro = {};
    if (!resolve_solver_options(ctx, N, is_chol, &factor_opts, ro)) return -1;
    if (ro.trailing_backend == OZAKI_BACKEND_METAL && !ctx) return -1;

    if (N == 0 || nrhs == 0) {
        if (out_info) {
            out_info->total_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total_start);
            out_info->used_s_factor = s_factor;
        }
        return 0;
    }
    if (!A || !B) return -1;
    if (!backsolve_matrices_disjoint(N, nrhs, A, lda, B, ldb)) return -1;

    const size_t n_sz = static_cast<size_t>(N);
    const size_t nrhs_sz = static_cast<size_t>(nrhs);
    if (n_sz > SIZE_MAX / n_sz || n_sz > SIZE_MAX / nrhs_sz) return -2;

    IrAlignedBuf a_work;
    if (!a_work.alloc_page_aligned(n_sz * n_sz)) return -2;

    std::vector<double> b_orig, x_cur, r_cur;
    std::vector<int> ipiv;
    try {
        b_orig.resize(n_sz * nrhs_sz);
        x_cur.resize(n_sz * nrhs_sz);
        r_cur.resize(n_sz * nrhs_sz);
        if (!is_chol) ipiv.resize(n_sz);
    } catch (...) {
        return -2;
    }
    for (int c = 0; c < nrhs; ++c) {
        memcpy(b_orig.data() + static_cast<size_t>(c) * n_sz,
               B + static_cast<size_t>(c) * static_cast<size_t>(ldb),
               n_sz * sizeof(double));
    }

    const ozaki_metal_gemm_options_t gpu_res_opts = make_metal_gemm_options(ro);
    const bool zero_upper = is_chol && (ro.chol_mode == OZAKI_CHOL_FULL_GEMM);
    const double norm_a_inf = ir_copy_and_norm_matrix(N, A, lda, a_work.ptr, is_chol, zero_upper);
    const bool entry_known_finite = std::isfinite(norm_a_inf);

    ozaki_ir_info_t info_out = {};
    info_out.used_s_factor = s_factor;

    const auto run_factor = [&](int s_val, bool need_copy, bool allow_trtri_step,
                                bool allow_fp32_panel_step,
                                ozaki_solver_profile_t *prof_out) -> int {
        if (need_copy) {
            ir_copy_matrix_to_work(N, A, lda, a_work.ptr, is_chol);
        }
        ozaki_solver_options_t fo = raw_ir.solver_opts;
        fo.s = s_val;
        if (is_chol) {
            return dpotrf_impl(ctx, N, a_work.ptr, N, &fo, prof_out,
                               entry_known_finite, allow_trtri_step, allow_fp32_panel_step);
        }
        return dgetrf_impl(ctx, N, a_work.ptr, N, ipiv.data(), &fo, prof_out,
                           entry_known_finite, allow_trtri_step, allow_fp32_panel_step);
    };

    // The Krylov helpers return a convergence flag, so keep any callback OOM.
    bool krylov_oom = false;
    const auto track_oom = [&](int rc) {
        if (rc == -2) krylov_oom = true;
        return rc;
    };
    const auto run_solve = [&](double *rhs_tight) -> int {
        if (is_chol) {
            return track_oom(dpotrs_impl(N, nrhs, a_work.ptr, N, rhs_tight, N, ro.panel_backend, false));
        }
        return track_oom(dgetrs_impl(N, nrhs, a_work.ptr, N, ipiv.data(), rhs_tight, N, ro.panel_backend, false));
    };

    std::vector<double> ir_y_partials;
    const auto run_residual = [&](const double *x_in, double *r_out) -> int {
        if (is_chol) {
            return track_oom(ir_compute_residual_sym_lower(
                N, nrhs, A, lda, x_in, b_orig.data(), r_out, &ir_y_partials));
        }
        return track_oom(ir_compute_residual_general(
            ctx, N, nrhs, A, lda, x_in, b_orig.data(), r_out,
            ro.panel_backend, raw_ir.use_gpu_residual != 0, &gpu_res_opts, &ir_y_partials));
    };
    const auto run_matvec_col = [&](const double *x_in, double *y_out) -> int {
        if (is_chol) {
            return track_oom(ir_compute_residual_sym_lower(
                N, 1, A, lda, x_in, nullptr, y_out, &ir_y_partials));
        }
        return track_oom(ir_compute_residual_general(
            ctx, N, 1, A, lda, x_in, nullptr, y_out,
            ro.panel_backend, false, &gpu_res_opts, &ir_y_partials));
    };

    /* 1. Low-precision Ozaki-II factorization (a_work already populated by fused copy+norm) */
    const uint64_t tf0 = ozaki_mtl_now_ns();
    int fact_rc = run_factor(s_factor, false, true, true, &info_out.factor_profile);
    info_out.factor_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tf0);
    if (fact_rc < 0) return fact_rc;

    bool fell_back = false;
    if (fact_rc > 0 && s_factor < s_fallback) {
        /* Possible precision-induced singular/non-SPD at low s_factor: retry at s_fallback
         * with TRTRI & FP32 panel strictly DISABLED (100% classic unconditionally stable FP64). */
        const uint64_t tfb0 = ozaki_mtl_now_ns();
        fact_rc = run_factor(s_fallback, true, false, false, &info_out.factor_profile);
        info_out.fallback_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tfb0);
        fell_back = true;
        info_out.used_s_factor = s_fallback;
        info_out.fell_back_full_s = 1;
        if (fact_rc < 0) return fact_rc;
    }
    if (fact_rc > 0) {
        if (out_info) {
            info_out.total_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total_start);
            *out_info = info_out;
        }
        return fact_rc;
    }

    /* 2. Initial triangular solve */
    const uint64_t ts0 = ozaki_mtl_now_ns();
    memcpy(x_cur.data(), b_orig.data(), n_sz * nrhs_sz * sizeof(double));
    if (const int rc = run_solve(x_cur.data()); rc != 0) return rc;
    info_out.solve_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts0);

    /* 3. Iterative refinement sweeps in native FP64 (FGMRES-IR / PCG-IR for nrhs == 1,
     *    classic static IR for nrhs > 1 or OZAKI_IR_KRYLOV=0). */
    const uint64_t tr0 = ozaki_mtl_now_ns();
    if (const int rc = run_residual(x_cur.data(), r_cur.data()); rc != 0) return rc;
    double hpl = ir_eval_hpl_error(N, nrhs, norm_a_inf, x_cur.data(), b_orig.data(), r_cur.data());
    double prev_hpl = hpl;

    const int krylov_mode = (nrhs == 1) ? ir_parse_krylov_mode() : 0;
    int it_used = 0;

    if (krylov_mode > 0 && (!(hpl <= target_hpl)) && std::isfinite(hpl) && entry_known_finite) {
        /* Mode 1 (default) & Mode 3 go directly into drift-guarded FGMRES/PCG-IR (zero redundant
         * verification matvec); Mode 2 explicitly runs 1 classic IR step before Krylov. */
        const bool do_classic_first = (krylov_mode == 2);
        if (do_classic_first && it_used < max_iters) {
            if (const int rc = run_solve(r_cur.data()); rc != 0) return rc;
            for (size_t idx = 0; idx < n_sz; ++idx) {
                x_cur[idx] += r_cur[idx];
            }
            if (const int rc = run_residual(x_cur.data(), r_cur.data()); rc != 0) return rc;
            hpl = ir_eval_hpl_error(N, 1, norm_a_inf, x_cur.data(), b_orig.data(), r_cur.data());
            it_used += 1;
            info_out.iterations = it_used;
            prev_hpl = hpl;
        }
        if ((!(hpl <= target_hpl)) && std::isfinite(hpl) && it_used < max_iters) {
            const bool kry_ok = is_chol
                ? ir_pcg_refine_col(
                      N, norm_a_inf, b_orig.data(), x_cur.data(), r_cur.data(), hpl,
                      max_iters, target_hpl, it_used, run_solve, run_matvec_col, run_residual)
                : ir_fgmres_refine_col(
                      N, norm_a_inf, b_orig.data(), x_cur.data(), r_cur.data(), hpl,
                      max_iters, target_hpl, it_used, run_solve, run_matvec_col, run_residual);
            info_out.iterations = it_used;
            if (krylov_oom) return -2;
            if (!kry_ok && (!(hpl <= target_hpl)) && std::isfinite(hpl)) {
                /* Clean fallback to classic static IR if Krylov exited on non-SPD or scale guard. */
                prev_hpl = hpl;
                for (int it = it_used + 1; it <= max_iters && (!(hpl <= target_hpl)); ++it) {
                    if (const int rc = run_solve(r_cur.data()); rc != 0) return rc;
                    for (size_t idx = 0; idx < n_sz; ++idx) {
                        x_cur[idx] += r_cur[idx];
                    }
                    if (const int rc = run_residual(x_cur.data(), r_cur.data()); rc != 0) return rc;
                    hpl = ir_eval_hpl_error(N, 1, norm_a_inf, x_cur.data(), b_orig.data(), r_cur.data());
                    info_out.iterations = it;
                    if (hpl <= target_hpl) break;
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
        for (int it = 1; it <= max_iters && (!(hpl <= target_hpl)); ++it) {
            if (const int rc = run_solve(r_cur.data()); rc != 0) return rc;
            const size_t total_elems = n_sz * nrhs_sz;
            for (size_t idx = 0; idx < total_elems; ++idx) {
                x_cur[idx] += r_cur[idx];
            }
            if (const int rc = run_residual(x_cur.data(), r_cur.data()); rc != 0) return rc;
            hpl = ir_eval_hpl_error(N, nrhs, norm_a_inf, x_cur.data(), b_orig.data(), r_cur.data());
            info_out.iterations = it;
            if (hpl <= target_hpl) break;
            if (!std::isfinite(hpl) ||
                (it >= 2 && hpl > 0.5 * prev_hpl) ||
                (it == 1 && std::isfinite(prev_hpl) && hpl > 10.0 * prev_hpl)) {
                break;
            }
            prev_hpl = hpl;
        }
    }
    info_out.refine_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tr0);

    /* 4. Auto-fallback to s_fallback (default 16) if ill-conditioned (kappa > 1e10),
     *    with TRTRI & FP32 panel strictly DISABLED for 100% unconditionally stable FP64. */
    if ((!(hpl <= target_hpl)) && !fell_back && s_factor < s_fallback) {
        const uint64_t tfb0 = ozaki_mtl_now_ns();
        const int fb_rc = run_factor(s_fallback, true, false, false, &info_out.factor_profile);
        if (fb_rc < 0) return fb_rc;
        if (fb_rc > 0) {
            info_out.fallback_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tfb0);
            info_out.fell_back_full_s = 1;
            info_out.used_s_factor = s_fallback;
            if (out_info) {
                info_out.total_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total_start);
                *out_info = info_out;
            }
            return fb_rc;
        }
        memcpy(x_cur.data(), b_orig.data(), n_sz * nrhs_sz * sizeof(double));
        if (const int rc = run_solve(x_cur.data()); rc != 0) return rc;
        if (const int rc = run_residual(x_cur.data(), r_cur.data()); rc != 0) return rc;
        hpl = ir_eval_hpl_error(N, nrhs, norm_a_inf, x_cur.data(), b_orig.data(), r_cur.data());
        for (int it = 0; it < 2 && (!(hpl <= target_hpl)); ++it) {
            if (const int rc = run_solve(r_cur.data()); rc != 0) return rc;
            const size_t total_elems = n_sz * nrhs_sz;
            for (size_t idx = 0; idx < total_elems; ++idx) {
                x_cur[idx] += r_cur[idx];
            }
            if (const int rc = run_residual(x_cur.data(), r_cur.data()); rc != 0) return rc;
            hpl = ir_eval_hpl_error(N, nrhs, norm_a_inf, x_cur.data(), b_orig.data(), r_cur.data());
            info_out.iterations += 1;
        }
        info_out.fallback_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tfb0);
        info_out.fell_back_full_s = 1;
        info_out.used_s_factor = s_fallback;
    }

    /* 5. Write solution back to B (padding rows [N..ldb) strictly untouched). */
    for (int c = 0; c < nrhs; ++c) {
        memcpy(B + static_cast<size_t>(c) * static_cast<size_t>(ldb),
               x_cur.data() + static_cast<size_t>(c) * n_sz,
               n_sz * sizeof(double));
    }

    info_out.final_hpl_err = hpl;
    info_out.total_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total_start);
    if (out_info) *out_info = info_out;
    return 0;
}

} /* anonymous namespace */

void ozaki_ir_options_init(ozaki_ir_options_t *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    ozaki_solver_options_init(&opts->solver_opts);
    opts->s_factor = 10;
    opts->s_fallback = 16;
    opts->max_iters = 10;
    opts->target_hpl_err = 0.01;
    opts->use_gpu_residual = 0;
}

int ozaki_metal_dgesv_ir(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const double *A, int lda, double *B, int ldb,
    const ozaki_ir_options_t *opts, ozaki_ir_info_t *out_info) {
    return solve_ir_common(ctx, N, nrhs, A, lda, B, ldb, opts, out_info, false);
}

int ozaki_metal_dposv_ir(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const double *A, int lda, double *B, int ldb,
    const ozaki_ir_options_t *opts, ozaki_ir_info_t *out_info) {
    return solve_ir_common(ctx, N, nrhs, A, lda, B, ldb, opts, out_info, true);
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
extern "C" int ozaki_solver_barrier_for_test(void) {
    struct Trial {
        SolverTeamBarrier barrier;
        std::atomic<bool> started{false};
        int first = 0;
        int second = 0;
        bool worker_saw_second = false;
    } trial;
    trial.barrier.nthreads = 2;

    pthread_t worker;
    if (pthread_create(&worker, nullptr, [](void *opaque) -> void * {
        auto &t = *static_cast<Trial *>(opaque);
        int sense = 0;
        t.first = 1;
        t.started.store(true, std::memory_order_release);
        t.barrier.wait(sense);
        t.worker_saw_second = t.second == 2;
        t.barrier.wait(sense);
        return nullptr;
    }, &trial) != 0) return -1;

    while (!trial.started.load(std::memory_order_acquire)) sched_yield();
    usleep(20000); // Give the waiting worker time to enter the backoff path.
    int sense = 0;
    trial.second = 2;
    trial.barrier.wait(sense);
    const bool saw_first = trial.first == 1;
    trial.barrier.wait(sense);
    pthread_join(worker, nullptr);
    return saw_first && trial.worker_saw_second && sense == 0 ? 0 : -1;
}

extern "C" int ozaki_solver_bench_real_residual_for_test(
    int is_sym_lower, int N, const double *A, int lda,
    const double *X, const double *B_orig, double *R) {
    std::vector<double> scratch;
    if (is_sym_lower) {
        return ir_compute_residual_sym_lower(N, 1, A, lda, X, B_orig, R, &scratch);
    }
    return ir_compute_residual_general(
        nullptr, N, 1, A, lda, X, B_orig, R,
        OZAKI_BACKEND_CPU_NEON, false, nullptr, &scratch);
}

/* Internal test hook (non-ABI): exercises exact chip-aware option resolution and
 * trailing_block_uses_gpu() policy for both pre-Apple10 and Apple10 targets. */
extern "C" int ozaki_solver_trailing_uses_gpu_for_test(
    int is_apple10,
    int N,
    int is_chol,
    const ozaki_solver_options_t *opts,
    int m, int n, int k,
    int is_syrk_half) {
    ResolvedSolverOptions ro = {};
    if (!resolve_solver_options_with_chip(is_apple10 != 0, N, is_chol != 0, opts, ro)) {
        return -1;
    }
    const bool want_metal = (ro.trailing_backend == OZAKI_BACKEND_METAL);
    return trailing_block_uses_gpu(
        want_metal, is_apple10 != 0, ro, m, n, k, is_syrk_half != 0) ? 1 : 0;
}

/* Exercise the live lookahead routing policy for both chip classes. */
extern "C" int ozaki_solver_chol_lookahead_route_for_test(
    int is_apple10, int N, const ozaki_solver_options_t *opts, int jb, int m_rem) {
    ResolvedSolverOptions ro = {};
    if (!resolve_solver_options_with_chip(is_apple10 != 0, N, true, opts, ro)) {
        return -1;
    }
    const int p = std::min(m_rem, ro.nb);
    return static_cast<int>(chol_lookahead_route(
        ro.trailing_backend == OZAKI_BACKEND_METAL, is_apple10 != 0, ro, p, m_rem - p, jb));
}

/* Internal test hooks (non-ABI): inspect guarded TRTRI attempts/accepts/rejections. */
extern "C" void ozaki_solver_trtri_reset_stats_for_test(void) {
    g_trtri_attempted.store(0, std::memory_order_relaxed);
    g_trtri_accepted.store(0, std::memory_order_relaxed);
    g_trtri_rejected.store(0, std::memory_order_relaxed);
}

extern "C" void ozaki_solver_trtri_stats_for_test(
    uint64_t *out_attempted, uint64_t *out_accepted, uint64_t *out_rejected) {
    if (out_attempted) *out_attempted = g_trtri_attempted.load(std::memory_order_relaxed);
    if (out_accepted) *out_accepted = g_trtri_accepted.load(std::memory_order_relaxed);
    if (out_rejected) *out_rejected = g_trtri_rejected.load(std::memory_order_relaxed);
}

/* Internal test hooks (non-ABI): inspect guarded FP32 panel attempts/accepts/rejections. */
extern "C" void ozaki_solver_fp32_panel_reset_stats_for_test(void) {
    g_fp32_panel_attempted.store(0, std::memory_order_relaxed);
    g_fp32_panel_accepted.store(0, std::memory_order_relaxed);
    g_fp32_panel_rejected.store(0, std::memory_order_relaxed);
}

extern "C" void ozaki_solver_fp32_panel_stats_for_test(
    uint64_t *out_attempted, uint64_t *out_accepted, uint64_t *out_rejected) {
    if (out_attempted) *out_attempted = g_fp32_panel_attempted.load(std::memory_order_relaxed);
    if (out_accepted) *out_accepted = g_fp32_panel_accepted.load(std::memory_order_relaxed);
    if (out_rejected) *out_rejected = g_fp32_panel_rejected.load(std::memory_order_relaxed);
}
#endif /* OZAKI_ENABLE_TEST_HOOKS */
