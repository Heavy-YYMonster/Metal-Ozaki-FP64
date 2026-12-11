#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include "ozaki_zmxp.h"
#include "ozaki_metal_internal.h"
#include "ozaki_metal_common.h"
#include "ozaki_metal_team_wait.h"
#include "../ozaki_cpu_threads.h"
#include "../sme/ozaki_sme_internal.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <ctime>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <strings.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#if defined(__APPLE__) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

/* ============================================================================
 * 1. Timing, Alignment, Complex Math, Parameter Layouts & Safety Helpers
 * ============================================================================ */

static int zmxp_hw_ncpu(void) {
    static const int n = []() {
        long c = sysconf(_SC_NPROCESSORS_ONLN);
        if (c < 1) return 1;
        return (c > 32) ? 32 : static_cast<int>(c);
    }();
    return n;
}

/* Overflow/underflow-safe Smith's formula complex division: a / b. */
static inline ozaki_complex64_t zmxp_zdiv(ozaki_complex64_t a, ozaki_complex64_t b) {
    const double ar = a.re, ai = a.im, br = b.re, bi = b.im;
    if (std::fabs(br) >= std::fabs(bi)) {
        if (br == 0.0) return {NAN, NAN};
        const double r = bi / br;
        const double d = br + bi * r;
        return {(ar + ai * r) / d, (ai - ar * r) / d};
    } else {
        const double r = br / bi;
        const double d = bi + br * r;
        return {(ar * r + ai) / d, (ai * r - ar) / d};
    }
}

/* Exact host-side mirrors of csrc/metal/shaders/ozaki_zmxp_gemm.metal structs. */
struct ozaki_zmxp_pack_params_t {
    int32_t rows;
    int32_t cols;
    int32_t rows_pad;
    int32_t cols_pad;
    int32_t src_ld;
    int32_t src_row0;
    int32_t src_col0;
    int32_t mode;
    float   scale_r;
    float   scale_i;
};

struct ozaki_zmxp_gemm_params_t {
    int32_t M;
    int32_t N;
    int32_t M_pad;
    int32_t N_pad;
    int32_t K_pad;
    int32_t c_ld;
    int32_t c_row0;
    int32_t c_col0;
    int32_t a_row_off;
    int32_t b_row_off;
    int32_t swizzle_log2;
    int32_t beta_mode;
    int32_t conj_b;
    int32_t use_dyn_scale;
    int32_t b_aux_plane;
    int32_t a_plane_rows;
    int32_t b_plane_rows;
    int32_t dyn_is_self;
    float   alpha_rr;
    float   alpha_ii;
    float   alpha_ri;
    float   alpha_ir;
    float   beta;
    int32_t pad0;
};

struct ozaki_zmxp_gpu_scale_t {
    uint32_t max_r_bits;
    uint32_t max_i_bits;
    uint32_t bad_flag;
    uint32_t use_3m;
    float    scale_r_down;
    float    scale_i_down;
    int32_t  shift_r_exp;
    int32_t  shift_i_exp;
};

struct ozaki_zmxp_finalize_params_t {
    int32_t imbal_bits;
    int32_t is_fp32;
    int32_t allow_3m;
    int32_t pad0;
};

struct ozaki_zmxp_1acc_params_t {
    int32_t M;
    int32_t N;
    int32_t M_pad;
    int32_t N_pad;
    int32_t K_pad;
    int32_t c_ld;
    int32_t c_row0;
    int32_t c_col0;
    int32_t a_row_off;
    int32_t b_row_off;
    int32_t swizzle_log2;
    int32_t beta_r_mode;
    int32_t beta_i_mode;
    int32_t lower_only;
    float   alpha_r;
    float   alpha_i;
};

struct ozaki_zmxp_laswp_params_t {
    uint32_t ld;
    uint32_t first_col;
    uint32_t first_col_count;
    uint32_t second_col;
    uint32_t column_count;
    uint32_t cycle_count;
};

static_assert(sizeof(ozaki_zmxp_pack_params_t) == 40, "ozaki_zmxp_pack_params_t size mismatch");
static_assert(offsetof(ozaki_zmxp_pack_params_t, mode) == 28, "pack.mode");
static_assert(offsetof(ozaki_zmxp_pack_params_t, scale_i) == 36, "pack.scale_i");
static_assert(sizeof(ozaki_zmxp_gemm_params_t) == 96, "ozaki_zmxp_gemm_params_t size mismatch");
static_assert(offsetof(ozaki_zmxp_gemm_params_t, conj_b) == 48, "gemm.conj_b");
static_assert(offsetof(ozaki_zmxp_gemm_params_t, alpha_rr) == 72, "gemm.alpha_rr");
static_assert(offsetof(ozaki_zmxp_gemm_params_t, beta) == 88, "gemm.beta");
static_assert(sizeof(ozaki_zmxp_gpu_scale_t) == 32, "ozaki_zmxp_gpu_scale_t size mismatch");
static_assert(offsetof(ozaki_zmxp_gpu_scale_t, use_3m) == 12, "scale.use_3m");
static_assert(offsetof(ozaki_zmxp_gpu_scale_t, shift_i_exp) == 28, "scale.shift_i_exp");
static_assert(sizeof(ozaki_zmxp_finalize_params_t) == 16, "ozaki_zmxp_finalize_params_t size mismatch");
static_assert(sizeof(ozaki_zmxp_1acc_params_t) == 64, "ozaki_zmxp_1acc_params_t size mismatch");
static_assert(sizeof(ozaki_zmxp_laswp_params_t) == 24, "ozaki_zmxp_laswp_params_t size mismatch");
static_assert(offsetof(ozaki_zmxp_laswp_params_t, cycle_count) == 20, "laswp.cycle_count");

static constexpr float  kZmxpFp32PivotMin   = 1.0e-24f;
static constexpr float  kZmxpFp32PivotMax   = 1.0e24f;
static constexpr int    kZmxpMaxRangeBits   = 80;
static constexpr int    kZmxpMaxAbsExp      = 960;
static constexpr int    kZmxpPanelLeafBlock = 32;
static constexpr int    kZmxpTrsmLeftBlock  = 64;
static constexpr int    kZmxpTrsmRightBlock = 64;
static constexpr int    kZmxpPotrfLeafBlock = 64;
static constexpr int    kZmxpHerkLeafBlock  = 64;
static constexpr int    kZmxpTrtriLeafBlock = 64;
static constexpr int    kZmxpPanelTeamMax   = 6;
static constexpr int    kZmxpAllTeamMax     = 18;
static constexpr int    kZmxpSolveBlock     = 128;

static bool zmxp_colmajor_span_bytes(int rows, int cols, int ld, size_t elem_bytes, size_t &out_bytes) {
    if (rows <= 0 || cols <= 0) {
        out_bytes = 0;
        return true;
    }
    if (ld < rows) return false;
    const size_t r = static_cast<size_t>(rows);
    const size_t c = static_cast<size_t>(cols);
    const size_t l = static_cast<size_t>(ld);
    const size_t max_elems = SIZE_MAX / elem_bytes;
    if (r > max_elems || (c > 1u && (c - 1u) > (max_elems - r) / l)) {
        return false;
    }
    out_bytes = ((c - 1u) * l + r) * elem_bytes;
    return true;
}

static bool zmxp_matrices_disjoint(
    const void *a, int am, int an, int lda, size_t a_elem,
    const void *b, int bm, int bn, int ldb, size_t b_elem) {
    size_t sa = 0, sb = 0;
    if (!zmxp_colmajor_span_bytes(am, an, lda, a_elem, sa) ||
        !zmxp_colmajor_span_bytes(bm, bn, ldb, b_elem, sb)) {
        return false;
    }
    if (sa == 0 || sb == 0) return true;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    const uintptr_t a1 = (a0 <= UINTPTR_MAX - sa) ? (a0 + sa) : UINTPTR_MAX;
    const uintptr_t b1 = (b0 <= UINTPTR_MAX - sb) ? (b0 + sb) : UINTPTR_MAX;
    return !(a0 < b1 && b0 < a1);
}

static int zmxp_parse_pos_env_int(const char *name, int min_v, int max_v) {
    const char *v = std::getenv(name);
    if (!v || v[0] < '1' || v[0] > '9') return 0;
    errno = 0;
    char *end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || parsed < min_v || parsed > max_v) {
        return 0;
    }
    return static_cast<int>(parsed);
}

static int zmxp_parse_prec_env(void) {
    const char *v = std::getenv("OZAKI_ZMXP_PREC");
    if (!v || v[0] == '\0' || strcasecmp(v, "auto") == 0) return OZAKI_ZMXP_PREC_AUTO;
    if (strcasecmp(v, "fp16") == 0 || strcasecmp(v, "half") == 0) return OZAKI_ZMXP_PREC_FP16;
    if (strcasecmp(v, "bf16") == 0 || strcasecmp(v, "bfloat") == 0) return OZAKI_ZMXP_PREC_BF16;
    if (strcasecmp(v, "fp32") == 0 || strcasecmp(v, "float") == 0) return OZAKI_ZMXP_PREC_FP32;
    if (strcasecmp(v, "fp8") == 0 || strcasecmp(v, "fp8_e4m3") == 0) return OZAKI_ZMXP_PREC_FP8;
    if (strcasecmp(v, "stage2") == 0) return OZAKI_ZMXP_PREC_STAGE2_ONLY;
    if (strcasecmp(v, "stage3") == 0) return OZAKI_ZMXP_PREC_STAGE3_ONLY;
    return OZAKI_ZMXP_PREC_AUTO;
}

static bool zmxp_parse_bool_env(const char *name, bool fallback) {
    const char *v = std::getenv(name);
    if (!v || v[0] == '\0') return fallback;
    if (std::strcmp(v, "1") == 0 || strcasecmp(v, "true") == 0 || strcasecmp(v, "on") == 0) return true;
    if (std::strcmp(v, "0") == 0 || strcasecmp(v, "false") == 0 || strcasecmp(v, "off") == 0) return false;
    return fallback;
}

enum ZmxpResidentMode {
    ZMXP_RES_F32  = 0,
    ZMXP_RES_F16  = 1,
    ZMXP_RES_BF16 = 2
};

/* Returns: 0=auto, 1=f32, 2=f16, 3=bf16 */
static int zmxp_parse_resident_env(void) {
    const char *v = std::getenv("OZAKI_ZMXP_RESIDENT");
    if (!v || v[0] == '\0' || strcasecmp(v, "auto") == 0) return 0;
    if (strcasecmp(v, "f32") == 0 || strcasecmp(v, "fp32") == 0 || strcasecmp(v, "off") == 0 || std::strcmp(v, "0") == 0) return 1;
    if (strcasecmp(v, "f16") == 0 || strcasecmp(v, "fp16") == 0 || strcasecmp(v, "half") == 0) return 2;
    if (strcasecmp(v, "bf16") == 0 || strcasecmp(v, "bfloat") == 0) return 3;
    return 0;
}

static int zmxp_imbal_bits_for_prec(int prec) {
    if (prec == OZAKI_ZMXP_PREC_FP32) return 14;
    if (prec == OZAKI_ZMXP_PREC_BF16) return 5;
    if (prec == OZAKI_ZMXP_PREC_FP8)  return 2;
    return 8; /* FP16 */
}

struct ZmxpCountedTeam {
    ozaki_sme_team_fn fn;
    void *opaque;
    int actual_threads = 0;
};

static void zmxp_counted_team_worker(int tid, int nthreads, void *opaque) {
    auto &team = *static_cast<ZmxpCountedTeam *>(opaque);
    if (tid == 0) team.actual_threads = nthreads;
    team.fn(tid, nthreads, team.opaque);
}

static int zmxp_run_team_or_gcd(int max_threads, ozaki_sme_team_fn fn, void *opaque) {
    const int limit = ozaki_cpu_limit_threads(max_threads);
    if (limit <= 1) {
        fn(0, 1, opaque);
        return 1;
    }
    if (ozaki_cpu_sme_neon_available()) {
        int sme = 0, neon = 0;
        ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
        const int nw = std::min(limit, std::max(1, sme + neon));
        if (nw >= 2) {
            // The persistent pool can dispatch fewer workers than requested.
            ZmxpCountedTeam team{fn, opaque};
            if (ozaki_sme_run_team(nw, zmxp_counted_team_worker, &team) == 0 &&
                team.actual_threads > 0) {
                return team.actual_threads;
            }
        }
    }
    const int nw = std::min(limit, zmxp_hw_ncpu());
    if (nw <= 1) {
        fn(0, 1, opaque);
        return 1;
    }
    dispatch_apply(static_cast<size_t>(nw), DISPATCH_APPLY_AUTO, ^(size_t t) {
        fn(static_cast<int>(t), nw, opaque);
    });
    return nw;
}

/* ============================================================================
 * 2. Thread-Safe Metal 4 ZMXP Pipeline Cache (FP32 / FP16 + Lazy BF16)
 * ============================================================================ */

static bool zmxp_load_shader_src(const char *rt_lib_dir, std::string &out_src) {
    return !ozaki_mtl_find_shader_dir("ozaki_zmxp_gemm.metal", rt_lib_dir, &out_src).empty();
}

struct ZmxpTileCfg {
    int gemm_sm;
    int gemm_sn;
    int gemm_nsg;
    int herk_sm;
    int herk_sn;
    int herk_nsg;
};

static bool zmxp_parse_tile_env(ZmxpTileCfg &out) {
    const char *v = std::getenv("OZAKI_ZMXP_TILE");
    if (!v || v[0] == '\0') return false;
    if (strcasecmp(v, "64x64x2") == 0) {
        out = {64, 64, 2, 64, 64, 2};
        return true;
    }
    if (strcasecmp(v, "64x64x4") == 0) {
        out = {64, 64, 4, 64, 64, 4};
        return true;
    }
    if (strcasecmp(v, "128x64x4") == 0) {
        out = {128, 64, 4, 128, 64, 4};
        return true;
    }
    if (strcasecmp(v, "64x128x4") == 0) {
        out = {64, 128, 4, 64, 128, 4};
        return true;
    }
    if (strcasecmp(v, "128x64x4_herk64") == 0) {
        out = {128, 64, 4, 64, 64, 4};
        return true;
    }
    return false;
}

struct ZmxpMetalPipelines {
    std::mutex bf16_mutex;
    std::mutex fp8_mutex;
    uint64_t registry_id = 0;
    ZmxpTileCfg tile = {64, 64, 4, 64, 64, 4};
    std::string shader_src;

    id<MTLComputePipelineState> pso_reduce_max     = nil;
    id<MTLComputePipelineState> pso_finalize_scale = nil;
    id<MTLComputePipelineState> pso_reduce_max_r16_f16 = nil;
    id<MTLComputePipelineState> pso_laswp_f32      = nil;
    id<MTLComputePipelineState> pso_laswp_r16_f16  = nil;

    id<MTLComputePipelineState> pso_pack_trans_f32     = nil;
    id<MTLComputePipelineState> pso_pack_trans_dyn_f32 = nil;
    id<MTLComputePipelineState> pso_pack_copy_f32      = nil;
    id<MTLComputePipelineState> pso_pack_copy_dyn_f32  = nil;
    id<MTLComputePipelineState> pso_gemm_3m_f32        = nil;
    id<MTLComputePipelineState> pso_gemm_4m_f32        = nil;
    id<MTLComputePipelineState> pso_gemm_dyn_f32       = nil;
    id<MTLComputePipelineState> pso_cherk_3m_f32       = nil;
    id<MTLComputePipelineState> pso_cherk_4m_f32       = nil;
    id<MTLComputePipelineState> pso_cherk_dyn_f32      = nil;
    id<MTLComputePipelineState> pso_gemm_1acc_f32      = nil;

    id<MTLComputePipelineState> pso_pack_trans_f16     = nil;
    id<MTLComputePipelineState> pso_pack_trans_dyn_f16 = nil;
    id<MTLComputePipelineState> pso_pack_copy_f16      = nil;
    id<MTLComputePipelineState> pso_pack_copy_dyn_f16  = nil;
    id<MTLComputePipelineState> pso_gemm_3m_f16        = nil;
    id<MTLComputePipelineState> pso_gemm_4m_f16        = nil;
    id<MTLComputePipelineState> pso_gemm_dyn_f16       = nil;
    id<MTLComputePipelineState> pso_cherk_3m_f16       = nil;
    id<MTLComputePipelineState> pso_cherk_4m_f16       = nil;
    id<MTLComputePipelineState> pso_cherk_dyn_f16      = nil;
    id<MTLComputePipelineState> pso_gemm_1acc_f16      = nil;

    id<MTLComputePipelineState> pso_pack_trans_r16_f16     = nil;
    id<MTLComputePipelineState> pso_pack_trans_dyn_r16_f16 = nil;
    id<MTLComputePipelineState> pso_pack_copy_r16_f16      = nil;
    id<MTLComputePipelineState> pso_pack_copy_dyn_r16_f16  = nil;
    id<MTLComputePipelineState> pso_gemm_3m_r16_f16        = nil;
    id<MTLComputePipelineState> pso_gemm_4m_r16_f16        = nil;
    id<MTLComputePipelineState> pso_gemm_dyn_r16_f16       = nil;
    id<MTLComputePipelineState> pso_gemm_3m_cond2_r16_f16  = nil;
    id<MTLComputePipelineState> pso_gemm_4m_cond2_r16_f16  = nil;
    id<MTLComputePipelineState> pso_cherk_3m_r16_f16       = nil;
    id<MTLComputePipelineState> pso_cherk_4m_r16_f16       = nil;
    id<MTLComputePipelineState> pso_cherk_dyn_r16_f16      = nil;
    id<MTLComputePipelineState> pso_cherk_3m_cond_r16_f16  = nil;
    id<MTLComputePipelineState> pso_cherk_4m_cond_r16_f16  = nil;

    bool bf16_probed = false;
    bool bf16_supported = false;
    id<MTLComputePipelineState> pso_reduce_max_r16_bf16     = nil;
    id<MTLComputePipelineState> pso_laswp_r16_bf16          = nil;
    id<MTLComputePipelineState> pso_pack_trans_bf16         = nil;
    id<MTLComputePipelineState> pso_pack_trans_dyn_bf16     = nil;
    id<MTLComputePipelineState> pso_pack_copy_bf16          = nil;
    id<MTLComputePipelineState> pso_pack_copy_dyn_bf16      = nil;
    id<MTLComputePipelineState> pso_gemm_3m_bf16            = nil;
    id<MTLComputePipelineState> pso_gemm_4m_bf16            = nil;
    id<MTLComputePipelineState> pso_gemm_dyn_bf16           = nil;
    id<MTLComputePipelineState> pso_cherk_3m_bf16           = nil;
    id<MTLComputePipelineState> pso_cherk_4m_bf16           = nil;
    id<MTLComputePipelineState> pso_cherk_dyn_bf16          = nil;
    id<MTLComputePipelineState> pso_gemm_1acc_bf16          = nil;
    id<MTLComputePipelineState> pso_pack_trans_r16_bf16     = nil;
    id<MTLComputePipelineState> pso_pack_trans_dyn_r16_bf16 = nil;
    id<MTLComputePipelineState> pso_pack_copy_r16_bf16      = nil;
    id<MTLComputePipelineState> pso_pack_copy_dyn_r16_bf16  = nil;
    id<MTLComputePipelineState> pso_gemm_3m_r16_bf16        = nil;
    id<MTLComputePipelineState> pso_gemm_4m_r16_bf16        = nil;
    id<MTLComputePipelineState> pso_gemm_dyn_r16_bf16       = nil;
    id<MTLComputePipelineState> pso_gemm_3m_cond2_r16_bf16  = nil;
    id<MTLComputePipelineState> pso_gemm_4m_cond2_r16_bf16  = nil;
    id<MTLComputePipelineState> pso_cherk_3m_r16_bf16       = nil;
    id<MTLComputePipelineState> pso_cherk_4m_r16_bf16       = nil;
    id<MTLComputePipelineState> pso_cherk_dyn_r16_bf16      = nil;
    id<MTLComputePipelineState> pso_cherk_3m_cond_r16_bf16  = nil;
    id<MTLComputePipelineState> pso_cherk_4m_cond_r16_bf16  = nil;

    bool fp8_probed = false;
    bool fp8_supported = false;
    id<MTLComputePipelineState> pso_pack_trans_fp8     = nil;
    id<MTLComputePipelineState> pso_pack_trans_dyn_fp8 = nil;
    id<MTLComputePipelineState> pso_pack_copy_fp8      = nil;
    id<MTLComputePipelineState> pso_pack_copy_dyn_fp8  = nil;
    id<MTLComputePipelineState> pso_gemm_3m_fp8        = nil;
    id<MTLComputePipelineState> pso_gemm_4m_fp8        = nil;
    id<MTLComputePipelineState> pso_gemm_dyn_fp8       = nil;
    id<MTLComputePipelineState> pso_cherk_3m_fp8       = nil;
    id<MTLComputePipelineState> pso_cherk_4m_fp8       = nil;
    id<MTLComputePipelineState> pso_cherk_dyn_fp8      = nil;
    id<MTLComputePipelineState> pso_gemm_1acc_fp8      = nil;
};

static std::mutex g_zmxp_cache_mutex;
static std::unordered_map<std::string, std::shared_ptr<ZmxpMetalPipelines>> g_zmxp_cache;

/* mode_kind: 0=base(FP32+FP16, Metal 4.0), 1=BF16(Metal 4.0), 2=FP8 E4M3(Metal 4.1) */
static id<MTLLibrary> zmxp_compile_library(
    id<MTLDevice> dev, const std::string &src,
    const ZmxpTileCfg &t, int mode_kind) {
    @try {
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        if (mode_kind == 2) {
            opts.languageVersion = static_cast<MTLLanguageVersion>((4u << 16) + 1u);
        } else {
            opts.languageVersion = MTLLanguageVersion4_0;
        }
        opts.mathMode = MTLMathModeSafe;
        opts.preprocessorMacros = @{
            @"ZMXP_GEMM_SM"     : @(t.gemm_sm),
            @"ZMXP_GEMM_SN"     : @(t.gemm_sn),
            @"ZMXP_GEMM_NSG"    : @(t.gemm_nsg),
            @"ZMXP_HERK_SM"     : @(t.herk_sm),
            @"ZMXP_HERK_SN"     : @(t.herk_sn),
            @"ZMXP_HERK_NSG"    : @(t.herk_nsg),
            @"ZMXP_ENABLE_BF16" : @(mode_kind == 1 ? 1 : 0),
            @"ZMXP_ENABLE_FP8"  : @(mode_kind == 2 ? 1 : 0)
        };
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(src.c_str()) options:opts error:&err];
        if (!lib && std::getenv("OZAKI_ZMXP_DEBUG")) {
            std::fprintf(stderr, "[zmxp] Metal compile failed (g=%dx%dx%d h=%dx%dx%d kind=%d): %s\n",
                         t.gemm_sm, t.gemm_sn, t.gemm_nsg, t.herk_sm, t.herk_sn, t.herk_nsg,
                         mode_kind,
                         (err && err.localizedDescription) ? err.localizedDescription.UTF8String : "unknown");
        }
        return lib;
    } @catch (NSException *ex) {
        if (std::getenv("OZAKI_ZMXP_DEBUG")) {
            std::fprintf(stderr, "[zmxp] Metal compile exception (kind=%d): %s\n",
                         mode_kind, ex.reason ? ex.reason.UTF8String : "unknown");
        }
        return nil;
    }
}

static id<MTLComputePipelineState> zmxp_make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name) {
    if (!lib) return nil;
    id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
    if (!fn) {
        if (std::getenv("OZAKI_ZMXP_DEBUG")) {
            std::fprintf(stderr, "[zmxp] Missing Metal function: %s\n", name);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso && std::getenv("OZAKI_ZMXP_DEBUG")) {
        std::fprintf(stderr, "[zmxp] PSO failed for %s: %s\n", name,
                     (err && err.localizedDescription) ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static std::shared_ptr<ZmxpMetalPipelines> zmxp_get_pipelines(const ozaki_metal_zgemm_runtime_t &rt) {
    if (!rt.dev) return nullptr;
    const uint64_t rid = static_cast<uint64_t>(rt.dev.registryID);
    const char *env_tile = std::getenv("OZAKI_ZMXP_TILE");
    std::string key = std::to_string(rid) + ":" + (env_tile ? env_tile : "default");
    {
        std::lock_guard<std::mutex> lk(g_zmxp_cache_mutex);
        auto it = g_zmxp_cache.find(key);
        if (it != g_zmxp_cache.end()) {
            return it->second;
        }
    }

    std::string src;
    if (!zmxp_load_shader_src(rt.lib_dir, src)) {
        return nullptr;
    }

    @autoreleasepool {
        std::vector<ZmxpTileCfg> cfgs;
        ZmxpTileCfg env_cfg = {};
        if (zmxp_parse_tile_env(env_cfg)) {
            cfgs.push_back(env_cfg);
        }
        if (rt.supports_apple10) {
            /* #322 M5 Pro telemetry: gemm=64x64x2sg wins LU (-32 ms vs 4sg) while
             * 0-TGEM herk=64x64x4sg wins Cholesky (-29 ms -> 16.40+ TF!). */
            cfgs.push_back({64, 64, 2, 64, 64, 4});
            cfgs.push_back({64, 64, 2, 64, 64, 2});
            cfgs.push_back({64, 64, 4, 64, 64, 4});
            cfgs.push_back({32, 32, 1, 32, 32, 1});
        } else {
            cfgs.push_back({64, 64, 2, 64, 64, 2});
            cfgs.push_back({64, 64, 4, 64, 64, 4});
            cfgs.push_back({32, 32, 1, 32, 32, 1});
        }

        auto pipes = std::make_shared<ZmxpMetalPipelines>();
        pipes->registry_id = rid;
        pipes->shader_src = src;

        bool ok = false;
        for (const auto &cfg : cfgs) {
            id<MTLLibrary> lib = zmxp_compile_library(rt.dev, src, cfg, 0);
            if (!lib) continue;

            auto p_rm   = zmxp_make_pso(rt.dev, lib, "zmxp_panel_reduce_max_planar_f32");
            auto p_fs   = zmxp_make_pso(rt.dev, lib, "zmxp_panel_finalize_scale_planar_f32");
            auto p_rm16 = zmxp_make_pso(rt.dev, lib, "zmxp_panel_reduce_max_planar_r16_f16");
            auto p_lw32 = zmxp_make_pso(rt.dev, lib, "zmxp_laswp_col_f32");
            auto p_lw16 = zmxp_make_pso(rt.dev, lib, "zmxp_laswp_col_r16_f16");

            auto p_pt32 = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_trans_f32");
            auto p_td32 = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_trans_dyn_f32");
            auto p_pc32 = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_copy_f32");
            auto p_cd32 = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_copy_dyn_f32");
            auto p_g332 = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_3m_f32");
            auto p_g432 = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_4m_f32");
            auto p_gd32 = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_dyn_f32");
            auto p_h332 = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_3m_f32");
            auto p_h432 = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_4m_f32");
            auto p_hd32 = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_dyn_f32");
            auto p_1a32 = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_1acc_f32");

            auto p_pt16 = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_trans_f16");
            auto p_td16 = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_trans_dyn_f16");
            auto p_pc16 = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_copy_f16");
            auto p_cd16 = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_copy_dyn_f16");
            auto p_g316 = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_3m_f16");
            auto p_g416 = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_4m_f16");
            auto p_gd16 = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_dyn_f16");
            auto p_h316 = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_3m_f16");
            auto p_h416 = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_4m_f16");
            auto p_hd16 = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_dyn_f16");
            auto p_1a16 = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_1acc_f16");

            auto p_ptr16 = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_trans_r16_f16");
            auto p_tdr16 = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_trans_dyn_r16_f16");
            auto p_pcr16 = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_copy_r16_f16");
            auto p_cdr16 = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_copy_dyn_r16_f16");
            auto p_g3r16  = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_3m_r16_f16");
            auto p_g4r16  = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_4m_r16_f16");
            auto p_gdr16  = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_dyn_r16_f16");
            auto p_g3c16  = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_3m_cond2_r16_f16");
            auto p_g4c16  = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_4m_cond2_r16_f16");
            auto p_h3r16  = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_3m_r16_f16");
            auto p_h4r16  = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_4m_r16_f16");
            auto p_hdr16  = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_dyn_r16_f16");
            auto p_h3c16  = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_3m_cond_r16_f16");
            auto p_h4c16  = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_4m_cond_r16_f16");

            if (p_rm && p_fs && p_rm16 && p_lw32 && p_lw16 &&
                p_pt32 && p_td32 && p_pc32 && p_cd32 && p_g332 && p_g432 && p_gd32 && p_h332 && p_h432 && p_hd32 && p_1a32 &&
                p_pt16 && p_td16 && p_pc16 && p_cd16 && p_g316 && p_g416 && p_gd16 && p_h316 && p_h416 && p_hd16 && p_1a16 &&
                p_ptr16 && p_tdr16 && p_pcr16 && p_cdr16 &&
                p_g3r16 && p_g4r16 && p_gdr16 && p_g3c16 && p_g4c16 &&
                p_h3r16 && p_h4r16 && p_hdr16 && p_h3c16 && p_h4c16) {
                pipes->tile = cfg;
                pipes->pso_reduce_max         = p_rm;
                pipes->pso_finalize_scale     = p_fs;
                pipes->pso_reduce_max_r16_f16 = p_rm16;
                pipes->pso_laswp_f32          = p_lw32;
                pipes->pso_laswp_r16_f16      = p_lw16;
                pipes->pso_pack_trans_f32     = p_pt32;
                pipes->pso_pack_trans_dyn_f32 = p_td32;
                pipes->pso_pack_copy_f32      = p_pc32;
                pipes->pso_pack_copy_dyn_f32  = p_cd32;
                pipes->pso_gemm_3m_f32        = p_g332;
                pipes->pso_gemm_4m_f32        = p_g432;
                pipes->pso_gemm_dyn_f32       = p_gd32;
                pipes->pso_cherk_3m_f32       = p_h332;
                pipes->pso_cherk_4m_f32       = p_h432;
                pipes->pso_cherk_dyn_f32      = p_hd32;
                pipes->pso_gemm_1acc_f32      = p_1a32;
                pipes->pso_pack_trans_f16     = p_pt16;
                pipes->pso_pack_trans_dyn_f16 = p_td16;
                pipes->pso_pack_copy_f16      = p_pc16;
                pipes->pso_pack_copy_dyn_f16  = p_cd16;
                pipes->pso_gemm_3m_f16        = p_g316;
                pipes->pso_gemm_4m_f16        = p_g416;
                pipes->pso_gemm_dyn_f16       = p_gd16;
                pipes->pso_cherk_3m_f16       = p_h316;
                pipes->pso_cherk_4m_f16       = p_h416;
                pipes->pso_cherk_dyn_f16      = p_hd16;
                pipes->pso_gemm_1acc_f16      = p_1a16;
                pipes->pso_pack_trans_r16_f16     = p_ptr16;
                pipes->pso_pack_trans_dyn_r16_f16 = p_tdr16;
                pipes->pso_pack_copy_r16_f16      = p_pcr16;
                pipes->pso_pack_copy_dyn_r16_f16  = p_cdr16;
                pipes->pso_gemm_3m_r16_f16        = p_g3r16;
                pipes->pso_gemm_4m_r16_f16        = p_g4r16;
                pipes->pso_gemm_dyn_r16_f16       = p_gdr16;
                pipes->pso_gemm_3m_cond2_r16_f16  = p_g3c16;
                pipes->pso_gemm_4m_cond2_r16_f16  = p_g4c16;
                pipes->pso_cherk_3m_r16_f16       = p_h3r16;
                pipes->pso_cherk_4m_r16_f16       = p_h4r16;
                pipes->pso_cherk_dyn_r16_f16      = p_hdr16;
                pipes->pso_cherk_3m_cond_r16_f16  = p_h3c16;
                pipes->pso_cherk_4m_cond_r16_f16  = p_h4c16;
                ok = true;
                break;
            }
        }
        if (!ok) return nullptr;

        std::lock_guard<std::mutex> lk(g_zmxp_cache_mutex);
        auto it = g_zmxp_cache.find(key);
        if (it != g_zmxp_cache.end()) {
            return it->second;
        }
        g_zmxp_cache[key] = pipes;
        return pipes;
    }
}

static bool zmxp_ensure_bf16(ZmxpMetalPipelines &pipes, const ozaki_metal_zgemm_runtime_t &rt) {
    std::lock_guard<std::mutex> lk(pipes.bf16_mutex);
    if (pipes.bf16_probed) {
        return pipes.bf16_supported;
    }
    pipes.bf16_probed = true;
    pipes.bf16_supported = false;

    @autoreleasepool {
        id<MTLLibrary> lib = zmxp_compile_library(rt.dev, pipes.shader_src, pipes.tile, 1);
        if (!lib) return false;
        auto p_rmr = zmxp_make_pso(rt.dev, lib, "zmxp_panel_reduce_max_planar_r16_bf16");
        auto p_lwr = zmxp_make_pso(rt.dev, lib, "zmxp_laswp_col_r16_bf16");
        auto p_pt  = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_trans_bf16");
        auto p_td  = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_trans_dyn_bf16");
        auto p_pc  = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_copy_bf16");
        auto p_cd  = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_copy_dyn_bf16");
        auto p_g3  = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_3m_bf16");
        auto p_g4  = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_4m_bf16");
        auto p_gd  = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_dyn_bf16");
        auto p_h3  = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_3m_bf16");
        auto p_h4  = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_4m_bf16");
        auto p_hd  = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_dyn_bf16");
        auto p_1a  = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_1acc_bf16");
        auto p_ptr = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_trans_r16_bf16");
        auto p_tdr = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_trans_dyn_r16_bf16");
        auto p_pcr = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_copy_r16_bf16");
        auto p_cdr = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_copy_dyn_r16_bf16");
        auto p_g3r = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_3m_r16_bf16");
        auto p_g4r = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_4m_r16_bf16");
        auto p_gdr = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_dyn_r16_bf16");
        auto p_g3c = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_3m_cond2_r16_bf16");
        auto p_g4c = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_4m_cond2_r16_bf16");
        auto p_h3r = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_3m_r16_bf16");
        auto p_h4r = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_4m_r16_bf16");
        auto p_hdr = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_dyn_r16_bf16");
        auto p_h3c = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_3m_cond_r16_bf16");
        auto p_h4c = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_4m_cond_r16_bf16");
        if (!p_rmr || !p_lwr || !p_pt || !p_td || !p_pc || !p_cd || !p_g3 || !p_g4 || !p_gd || !p_h3 || !p_h4 || !p_hd || !p_1a ||
            !p_ptr || !p_tdr || !p_pcr || !p_cdr ||
            !p_g3r || !p_g4r || !p_gdr || !p_g3c || !p_g4c ||
            !p_h3r || !p_h4r || !p_hdr || !p_h3c || !p_h4c) {
            return false;
        }

        /* Tiny runtime correctness probe: (1+i)*(1+i)*32 = (0 + 64i) via 3M bfloat matmul2d. */
        const int mp = pipes.tile.gemm_sn;
        const int np = pipes.tile.gemm_sm;
        const int kp = 32;
        id<MTLBuffer> b_sr = [rt.dev newBufferWithLength:static_cast<size_t>(mp * kp) * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_si = [rt.dev newBufferWithLength:static_cast<size_t>(mp * kp) * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_br = [rt.dev newBufferWithLength:static_cast<size_t>(kp * np) * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_bi = [rt.dev newBufferWithLength:static_cast<size_t>(kp * np) * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pa = [rt.dev newBufferWithLength:static_cast<size_t>(3 * mp * kp) * 2u
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pb = [rt.dev newBufferWithLength:static_cast<size_t>(3 * np * kp) * 2u
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cr = [rt.dev newBufferWithLength:static_cast<size_t>(mp * np) * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ci = [rt.dev newBufferWithLength:static_cast<size_t>(mp * np) * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        if (!b_sr || !b_si || !b_br || !b_bi || !b_pa || !b_pb || !b_cr || !b_ci) return false;

        float *psr = static_cast<float *>(b_sr.contents);
        float *psi = static_cast<float *>(b_si.contents);
        float *pbr = static_cast<float *>(b_br.contents);
        float *pbi = static_cast<float *>(b_bi.contents);
        for (int i = 0; i < mp * kp; ++i) { psr[i] = 1.0f; psi[i] = 1.0f; }
        for (int i = 0; i < kp * np; ++i) { pbr[i] = 1.0f; pbi[i] = 1.0f; }
        float *pcr = static_cast<float *>(b_cr.contents);
        float *pci = static_cast<float *>(b_ci.contents);
        std::memset(pcr, 0, static_cast<size_t>(mp * np) * sizeof(float));
        std::memset(pci, 0, static_cast<size_t>(mp * np) * sizeof(float));

        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (!enc) return false;

        ozaki_zmxp_pack_params_t ppa = {mp, kp, mp, kp, mp, 0, 0, 1, 1.0f, 1.0f};
        [enc setComputePipelineState:p_pt];
        [enc setBuffer:b_sr offset:0 atIndex:0];
        [enc setBuffer:b_si offset:0 atIndex:1];
        [enc setBuffer:b_pa offset:0 atIndex:2];
        [enc setBytes:&ppa length:sizeof(ppa) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((mp + 31) / 32),
                                              static_cast<NSUInteger>((kp + 31) / 32), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        ozaki_zmxp_pack_params_t ppb = {np, kp, np, kp, kp, 0, 0, 1, 1.0f, 1.0f};
        [enc setComputePipelineState:p_pc];
        [enc setBuffer:b_br offset:0 atIndex:0];
        [enc setBuffer:b_bi offset:0 atIndex:1];
        [enc setBuffer:b_pb offset:0 atIndex:2];
        [enc setBytes:&ppb length:sizeof(ppb) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((kp + 31) / 32),
                                              static_cast<NSUInteger>((np + 7) / 8), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        ozaki_zmxp_gemm_params_t gp = {};
        gp.M = mp; gp.N = np; gp.M_pad = mp; gp.N_pad = np; gp.K_pad = kp;
        gp.c_ld = mp;
        gp.beta_mode = 0;
        gp.conj_b = 0;
        gp.b_aux_plane = 2;
        gp.a_plane_rows = mp;
        gp.b_plane_rows = np;
        gp.alpha_rr = 1.0f;

        [enc setComputePipelineState:p_g3];
        [enc setBuffer:b_pa offset:0 atIndex:0];
        [enc setBuffer:b_pb offset:0 atIndex:1];
        [enc setBuffer:b_cr offset:0 atIndex:2];
        [enc setBuffer:b_ci offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        const NSUInteger sgw = p_g3.threadExecutionWidth;
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile.gemm_nsg), 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;

        if (!(std::fabs(pcr[0]) < 1e-2f) || !(std::fabs(pci[0] - 64.0f) < 1e-1f) ||
            !(std::fabs(pcr[mp * np - 1]) < 1e-2f) || !(std::fabs(pci[mp * np - 1] - 64.0f) < 1e-1f)) {
            return false;
        }

        pipes.pso_reduce_max_r16_bf16     = p_rmr;
        pipes.pso_laswp_r16_bf16          = p_lwr;
        pipes.pso_pack_trans_bf16         = p_pt;
        pipes.pso_pack_trans_dyn_bf16     = p_td;
        pipes.pso_pack_copy_bf16          = p_pc;
        pipes.pso_pack_copy_dyn_bf16      = p_cd;
        pipes.pso_gemm_3m_bf16            = p_g3;
        pipes.pso_gemm_4m_bf16            = p_g4;
        pipes.pso_gemm_dyn_bf16           = p_gd;
        pipes.pso_cherk_3m_bf16           = p_h3;
        pipes.pso_cherk_4m_bf16           = p_h4;
        pipes.pso_cherk_dyn_bf16          = p_hd;
        pipes.pso_gemm_1acc_bf16          = p_1a;
        pipes.pso_pack_trans_r16_bf16     = p_ptr;
        pipes.pso_pack_trans_dyn_r16_bf16 = p_tdr;
        pipes.pso_pack_copy_r16_bf16      = p_pcr;
        pipes.pso_pack_copy_dyn_r16_bf16  = p_cdr;
        pipes.pso_gemm_3m_r16_bf16        = p_g3r;
        pipes.pso_gemm_4m_r16_bf16        = p_g4r;
        pipes.pso_gemm_dyn_r16_bf16       = p_gdr;
        pipes.pso_gemm_3m_cond2_r16_bf16  = p_g3c;
        pipes.pso_gemm_4m_cond2_r16_bf16  = p_g4c;
        pipes.pso_cherk_3m_r16_bf16       = p_h3r;
        pipes.pso_cherk_4m_r16_bf16       = p_h4r;
        pipes.pso_cherk_dyn_r16_bf16      = p_hdr;
        pipes.pso_cherk_3m_cond_r16_bf16  = p_h3c;
        pipes.pso_cherk_4m_cond_r16_bf16  = p_h4c;
        pipes.bf16_supported = true;
        return true;
    }
}

static bool zmxp_ensure_fp8(ZmxpMetalPipelines &pipes, const ozaki_metal_zgemm_runtime_t &rt) {
    std::lock_guard<std::mutex> lk(pipes.fp8_mutex);
    if (pipes.fp8_probed) {
        return pipes.fp8_supported;
    }
    pipes.fp8_probed = true;
    pipes.fp8_supported = false;

    @autoreleasepool {
        id<MTLLibrary> lib = zmxp_compile_library(rt.dev, pipes.shader_src, pipes.tile, 2);
        if (!lib) return false;
        auto p_pt = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_trans_fp8");
        auto p_td = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_trans_dyn_fp8");
        auto p_pc = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_copy_fp8");
        auto p_cd = zmxp_make_pso(rt.dev, lib, "zmxp_pack_col_copy_dyn_fp8");
        auto p_g3 = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_3m_fp8");
        auto p_g4 = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_4m_fp8");
        auto p_gd = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_dyn_fp8");
        auto p_h3 = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_3m_fp8");
        auto p_h4 = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_4m_fp8");
        auto p_hd = zmxp_make_pso(rt.dev, lib, "zmxp_cherk_dyn_fp8");
        auto p_1a = zmxp_make_pso(rt.dev, lib, "zmxp_gemm_1acc_fp8");
        if (!p_pt || !p_td || !p_pc || !p_cd || !p_g3 || !p_g4 || !p_gd || !p_h3 || !p_h4 || !p_hd || !p_1a) {
            return false;
        }

        /* Runtime correctness probe: (1+i)*(1+i)*32 = (0 + 64i) via 3M FP8 E4M3 matmul2d. */
        const int mp = pipes.tile.gemm_sn;
        const int np = pipes.tile.gemm_sm;
        const int kp = 32;
        id<MTLBuffer> b_sr = [rt.dev newBufferWithLength:static_cast<size_t>(mp * kp) * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_si = [rt.dev newBufferWithLength:static_cast<size_t>(mp * kp) * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_br = [rt.dev newBufferWithLength:static_cast<size_t>(kp * np) * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_bi = [rt.dev newBufferWithLength:static_cast<size_t>(kp * np) * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pa = [rt.dev newBufferWithLength:static_cast<size_t>(3 * mp * kp) * 1u
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pb = [rt.dev newBufferWithLength:static_cast<size_t>(3 * np * kp) * 1u
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cr = [rt.dev newBufferWithLength:static_cast<size_t>(mp * np) * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ci = [rt.dev newBufferWithLength:static_cast<size_t>(mp * np) * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        if (!b_sr || !b_si || !b_br || !b_bi || !b_pa || !b_pb || !b_cr || !b_ci) return false;

        float *psr = static_cast<float *>(b_sr.contents);
        float *psi = static_cast<float *>(b_si.contents);
        float *pbr = static_cast<float *>(b_br.contents);
        float *pbi = static_cast<float *>(b_bi.contents);
        for (int i = 0; i < mp * kp; ++i) { psr[i] = 1.0f; psi[i] = 1.0f; }
        for (int i = 0; i < kp * np; ++i) { pbr[i] = 1.0f; pbi[i] = 1.0f; }
        float *pcr = static_cast<float *>(b_cr.contents);
        float *pci = static_cast<float *>(b_ci.contents);
        std::memset(pcr, 0, static_cast<size_t>(mp * np) * sizeof(float));
        std::memset(pci, 0, static_cast<size_t>(mp * np) * sizeof(float));

        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (!enc) return false;

        ozaki_zmxp_pack_params_t ppa = {mp, kp, mp, kp, mp, 0, 0, 1, 1.0f, 1.0f};
        [enc setComputePipelineState:p_pt];
        [enc setBuffer:b_sr offset:0 atIndex:0];
        [enc setBuffer:b_si offset:0 atIndex:1];
        [enc setBuffer:b_pa offset:0 atIndex:2];
        [enc setBytes:&ppa length:sizeof(ppa) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((mp + 31) / 32),
                                              static_cast<NSUInteger>((kp + 31) / 32), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        ozaki_zmxp_pack_params_t ppb = {np, kp, np, kp, kp, 0, 0, 1, 1.0f, 1.0f};
        [enc setComputePipelineState:p_pc];
        [enc setBuffer:b_br offset:0 atIndex:0];
        [enc setBuffer:b_bi offset:0 atIndex:1];
        [enc setBuffer:b_pb offset:0 atIndex:2];
        [enc setBytes:&ppb length:sizeof(ppb) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((kp + 31) / 32),
                                              static_cast<NSUInteger>((np + 7) / 8), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        ozaki_zmxp_gemm_params_t gp = {};
        gp.M = mp; gp.N = np; gp.M_pad = mp; gp.N_pad = np; gp.K_pad = kp;
        gp.c_ld = mp;
        gp.beta_mode = 0;
        gp.conj_b = 0;
        gp.b_aux_plane = 2;
        gp.a_plane_rows = mp;
        gp.b_plane_rows = np;
        gp.alpha_rr = 1.0f;

        [enc setComputePipelineState:p_g3];
        [enc setBuffer:b_pa offset:0 atIndex:0];
        [enc setBuffer:b_pb offset:0 atIndex:1];
        [enc setBuffer:b_cr offset:0 atIndex:2];
        [enc setBuffer:b_ci offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        const NSUInteger sgw = p_g3.threadExecutionWidth;
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile.gemm_nsg), 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;

        if (!(std::fabs(pcr[0]) < 1e-2f) || !(std::fabs(pci[0] - 64.0f) < 1e-1f) ||
            !(std::fabs(pcr[mp * np - 1]) < 1e-2f) || !(std::fabs(pci[mp * np - 1] - 64.0f) < 1e-1f)) {
            return false;
        }

        pipes.pso_pack_trans_fp8     = p_pt;
        pipes.pso_pack_trans_dyn_fp8 = p_td;
        pipes.pso_pack_copy_fp8      = p_pc;
        pipes.pso_pack_copy_dyn_fp8  = p_cd;
        pipes.pso_gemm_3m_fp8        = p_g3;
        pipes.pso_gemm_4m_fp8        = p_g4;
        pipes.pso_gemm_dyn_fp8       = p_gd;
        pipes.pso_cherk_3m_fp8       = p_h3;
        pipes.pso_cherk_4m_fp8       = p_h4;
        pipes.pso_cherk_dyn_fp8      = p_hd;
        pipes.pso_gemm_1acc_fp8      = p_1a;
        pipes.fp8_supported = true;
        return true;
    }
}

/* ============================================================================
 * 3. RAII Reusable Planar Arena, Pack Scratch, Workspace Pool & GPU Encoders
 * ============================================================================ */

enum class ZmxpArenaStatus { Ready, Unsupported, AllocationFailure, WorkspaceLimit };

struct ZmxpPlanarArena {
    float *re = nullptr;
    float *im = nullptr;
    int ld = 0;
    int cap_n = 0;
    size_t plane_bytes = 0;
    id<MTLBuffer> buf_r = nil;
    id<MTLBuffer> buf_i = nil;
    void *mem_r = nullptr;
    void *mem_i = nullptr;

    ZmxpPlanarArena() = default;
    ZmxpPlanarArena(const ZmxpPlanarArena &) = delete;
    ZmxpPlanarArena &operator=(const ZmxpPlanarArena &) = delete;

    void release() {
        buf_r = nil;
        buf_i = nil;
        if (mem_r) { std::free(mem_r); mem_r = nullptr; }
        if (mem_i) { std::free(mem_i); mem_i = nullptr; }
        re = nullptr;
        im = nullptr;
        ld = 0;
        cap_n = 0;
        plane_bytes = 0;
    }

    ~ZmxpPlanarArena() {
        release();
    }

    static int compute_ld(int N) {
        const int cand = ozaki_mtl_round_up_i(N, 32);
        if (cand && N >= 1024 && (cand & 255) == 0) {
            return ozaki_mtl_round_up_i(cand + 1, 32);
        }
        return cand;
    }

    ZmxpArenaStatus ensure(id<MTLDevice> dev, int N, uint64_t work_limit = UINT64_MAX) {
        if (!dev || N <= 0) return ZmxpArenaStatus::Unsupported;
        const int cand = compute_ld(N);
        if (!cand) return ZmxpArenaStatus::Unsupported;
        const size_t n_sz = static_cast<size_t>(N);
        const size_t ld_sz = static_cast<size_t>(cand);
        const size_t ps = ozaki_mtl_host_page_size();
        const size_t max_buf = static_cast<size_t>(dev.maxBufferLength);
        if (ld_sz > (SIZE_MAX / sizeof(float)) / n_sz) return ZmxpArenaStatus::Unsupported;
        const size_t raw = ld_sz * n_sz * sizeof(float);
        if (raw > SIZE_MAX - ps) return ZmxpArenaStatus::Unsupported;
        size_t aligned = ((raw + ps - 1u) / ps) * ps;
        if (aligned == 0) aligned = ps;
        if (aligned > max_buf) return ZmxpArenaStatus::Unsupported;

        if (aligned > work_limit / 2) return ZmxpArenaStatus::WorkspaceLimit;

        if (buf_r && buf_i && plane_bytes >= aligned && plane_bytes - aligned <= aligned &&
            plane_bytes <= work_limit / 2) {
            ld = cand;
            cap_n = N;
            return ZmxpArenaStatus::Ready;
        }
        release();

        void *mr = nullptr, *mi = nullptr;
        if (posix_memalign(&mr, ps, aligned) != 0 || !mr) return ZmxpArenaStatus::AllocationFailure;
        if (posix_memalign(&mi, ps, aligned) != 0 || !mi) {
            std::free(mr);
            return ZmxpArenaStatus::AllocationFailure;
        }
        id<MTLBuffer> br = ozaki_mtl_wrap_nocopy_buffer(dev, mr, aligned);
        id<MTLBuffer> bi = ozaki_mtl_wrap_nocopy_buffer(dev, mi, aligned);
        if (!br || !bi) {
            br = nil;
            bi = nil;
            std::free(mr);
            std::free(mi);
            return ZmxpArenaStatus::AllocationFailure;
        }
        mem_r = mr;
        mem_i = mi;
        re = static_cast<float *>(mr);
        im = static_cast<float *>(mi);
        ld = cand;
        cap_n = N;
        plane_bytes = aligned;
        buf_r = br;
        buf_i = bi;
        return ZmxpArenaStatus::Ready;
    }
};

#ifdef OZAKI_ENABLE_TEST_HOOKS
static thread_local uint64_t g_zmxp_scratch_limit_for_test = UINT64_MAX;
static thread_local int g_zmxp_trtri_budget_skips_for_test;
static thread_local int g_zmxp_trtri_budget_retries_for_test;
#endif

struct ZmxpPackScratch {
    struct Request {
        id<MTLBuffer> __strong *slot;
        size_t bytes;
    };

    id<MTLBuffer> buf_a          = nil;
    id<MTLBuffer> buf_b0         = nil;
    id<MTLBuffer> buf_b1         = nil;
    id<MTLBuffer> buf_wr         = nil;
    id<MTLBuffer> buf_wi         = nil;
    id<MTLBuffer> buf_wr2        = nil;
    id<MTLBuffer> buf_wi2        = nil;
    id<MTLBuffer> buf_wp         = nil;
    id<MTLBuffer> buf_scale      = nil;
    id<MTLBuffer> buf_laswp_off  = nil;
    id<MTLBuffer> buf_laswp_rows = nil;

    uint64_t work_limit = UINT64_MAX;
    bool limit_hit = false;
    bool trtri_disabled = false;

    ZmxpPackScratch() = default;
    ZmxpPackScratch(const ZmxpPackScratch &) = delete;
    ZmxpPackScratch &operator=(const ZmxpPackScratch &) = delete;

    id<MTLBuffer> __strong &wr_slot(int s) { return (s == 0) ? buf_wr : buf_wr2; }
    id<MTLBuffer> __strong &wi_slot(int s) { return (s == 0) ? buf_wi : buf_wi2; }

    uint64_t bytes_reserved() const {
        return buf_a.length + buf_b0.length + buf_b1.length
            + buf_wr.length + buf_wi.length + buf_wr2.length + buf_wi2.length + buf_wp.length
            + buf_scale.length + buf_laswp_off.length + buf_laswp_rows.length;
    }

    void apply_work_limit(uint64_t limit) {
        work_limit = limit;
        limit_hit = false;
        trtri_disabled = false;
        if (limit != UINT64_MAX && bytes_reserved() > limit) release();
    }

    id<MTLBuffer> ensure(id<MTLDevice> dev, id<MTLBuffer> __strong &slot, size_t bytes) {
        if (work_limit != UINT64_MAX) {
            const auto requested = std::max(bytes, size_t{256});
            const auto old_bytes = slot.length;
            if (requested > old_bytes &&
                (requested > work_limit || bytes_reserved() - old_bytes > work_limit - requested)) {
                limit_hit = true;
                return nil;
            }
        }
        return ozaki_mtl_ensure_shared_buf(dev, slot, bytes);
    }

    // Admit the whole optional set before growing any buffer.
    bool try_ensure(id<MTLDevice> dev, std::initializer_list<Request> requests) {
        if (work_limit != UINT64_MAX) {
            uint64_t remaining = work_limit - bytes_reserved();
            for (const Request &req : requests) {
                const size_t requested = std::max(req.bytes, size_t{256});
                const size_t old_bytes = (*req.slot).length;
                if (requested <= old_bytes) continue;
                const size_t growth = requested - old_bytes;
                if (growth > remaining) {
#ifdef OZAKI_ENABLE_TEST_HOOKS
                    ++g_zmxp_trtri_budget_skips_for_test;
#endif
                    return false;
                }
                remaining -= growth;
            }
        }
        for (const Request &req : requests) {
            if (!ozaki_mtl_ensure_shared_buf(dev, *req.slot, req.bytes)) return false;
        }
        return true;
    }

    void release() {
        buf_a = nil;
        buf_b0 = nil;
        buf_b1 = nil;
        buf_wr = nil;
        buf_wi = nil;
        buf_wr2 = nil;
        buf_wi2 = nil;
        buf_wp = nil;
        buf_scale = nil;
        buf_laswp_off = nil;
        buf_laswp_rows = nil;
    }

    ~ZmxpPackScratch() {
        release();
    }

};

struct ZmxpPlanar16Arena {
    uint16_t *re = nullptr;
    uint16_t *im = nullptr;
    float *diag_r = nullptr;
    float *diag_i = nullptr;
    int ld = 0;
    int cap_n = 0;
    size_t plane_bytes = 0;
    size_t diag_bytes = 0;
    bool mapped_planes = false;
    id<MTLBuffer> buf_r = nil;
    id<MTLBuffer> buf_i = nil;
    id<MTLBuffer> buf_diag_r = nil;
    id<MTLBuffer> buf_diag_i = nil;
    void *mem_r = nullptr;
    void *mem_i = nullptr;
    void *mem_dr = nullptr;
    void *mem_di = nullptr;

    ZmxpPlanar16Arena() = default;
    ZmxpPlanar16Arena(const ZmxpPlanar16Arena &) = delete;
    ZmxpPlanar16Arena &operator=(const ZmxpPlanar16Arena &) = delete;

    void release() {
        buf_r = nil;
        buf_i = nil;
        buf_diag_r = nil;
        buf_diag_i = nil;
        if (mem_r)  { std::free(mem_r);  mem_r  = nullptr; }
        if (mem_i)  { std::free(mem_i);  mem_i  = nullptr; }
        if (mem_dr) { std::free(mem_dr); mem_dr = nullptr; }
        if (mem_di) { std::free(mem_di); mem_di = nullptr; }
        re = nullptr;
        im = nullptr;
        diag_r = nullptr;
        diag_i = nullptr;
        ld = 0;
        cap_n = 0;
        plane_bytes = 0;
        diag_bytes = 0;
        mapped_planes = false;
    }

    ~ZmxpPlanar16Arena() {
        release();
    }

    /* Multiple of 64 uint16_t = 128 bytes (exact Apple Silicon cache line boundary!),
     * anti-aliased against 1024-byte/4096-byte set conflicts for N >= 1024. */
    static int compute_ld(int N) {
        const int cand = ozaki_mtl_round_up_i(N, 64);
        if (cand && N >= 1024 && (cand & 511) == 0) {
            return ozaki_mtl_round_up_i(cand + 1, 64);
        }
        return cand;
    }

    ZmxpArenaStatus ensure(id<MTLDevice> dev, int N, bool mapped, uint64_t work_limit = UINT64_MAX) {
        if (!dev || N <= 0) return ZmxpArenaStatus::Unsupported;
        const int cand = compute_ld(N);
        if (!cand) return ZmxpArenaStatus::Unsupported;
        const size_t n_sz = static_cast<size_t>(N);
        const size_t ld_sz = static_cast<size_t>(cand);
        const size_t ps = ozaki_mtl_host_page_size();
        const size_t max_buf = static_cast<size_t>(dev.maxBufferLength);
        if (ld_sz > (SIZE_MAX / sizeof(uint16_t)) / n_sz) return ZmxpArenaStatus::Unsupported;
        const size_t raw = ld_sz * n_sz * sizeof(uint16_t);
        if (raw > SIZE_MAX - ps) return ZmxpArenaStatus::Unsupported;
        size_t aligned = ((raw + ps - 1u) / ps) * ps;
        if (aligned == 0) aligned = ps;
        if (aligned > max_buf) return ZmxpArenaStatus::Unsupported;

        const size_t raw_d = n_sz * sizeof(float);
        if (raw_d > SIZE_MAX - ps) return ZmxpArenaStatus::Unsupported;
        size_t aligned_d = ((raw_d + ps - 1u) / ps) * ps;
        if (aligned_d == 0) aligned_d = ps;
        if (aligned_d > max_buf) return ZmxpArenaStatus::Unsupported;
        const uint64_t per_component_limit = work_limit / 2;
        if (aligned_d > per_component_limit || aligned > per_component_limit - aligned_d) {
            return ZmxpArenaStatus::WorkspaceLimit;
        }

        if (buf_r && buf_i && buf_diag_r && buf_diag_i &&
            mapped_planes == mapped &&
            plane_bytes >= aligned && plane_bytes - aligned <= aligned &&
            diag_bytes >= aligned_d && diag_bytes <= per_component_limit &&
            plane_bytes <= per_component_limit - diag_bytes) {
            ld = cand;
            cap_n = N;
            return ZmxpArenaStatus::Ready;
        }
        release();

        @autoreleasepool {
            const auto allocation_failed = [&]() {
                release();
                return ZmxpArenaStatus::AllocationFailure;
            };
            if (mapped) {
                // Each Metal buffer owns its mapping through its deallocator.
                buf_r = ozaki_mtl_make_mapped_host_plane(dev, aligned);
                if (!buf_r) return allocation_failed();
                buf_i = ozaki_mtl_make_mapped_host_plane(dev, aligned);
                if (!buf_i) return allocation_failed();
            } else {
                if (posix_memalign(&mem_r, ps, aligned) != 0 || !mem_r) return allocation_failed();
                if (posix_memalign(&mem_i, ps, aligned) != 0 || !mem_i) return allocation_failed();
            }
            if (posix_memalign(&mem_dr, ps, aligned_d) != 0 || !mem_dr) return allocation_failed();
            if (posix_memalign(&mem_di, ps, aligned_d) != 0 || !mem_di) return allocation_failed();
            if (!mapped) {
                buf_r = ozaki_mtl_wrap_nocopy_buffer(dev, mem_r, aligned);
                buf_i = ozaki_mtl_wrap_nocopy_buffer(dev, mem_i, aligned);
            }
            buf_diag_r = ozaki_mtl_wrap_nocopy_buffer(dev, mem_dr, aligned_d);
            buf_diag_i = ozaki_mtl_wrap_nocopy_buffer(dev, mem_di, aligned_d);
            if (!buf_r || !buf_i || !buf_diag_r || !buf_diag_i) return allocation_failed();

            re = static_cast<uint16_t *>(mapped ? buf_r.contents : mem_r);
            im = static_cast<uint16_t *>(mapped ? buf_i.contents : mem_i);
            diag_r = static_cast<float *>(mem_dr);
            diag_i = static_cast<float *>(mem_di);
            ld = cand;
            cap_n = N;
            plane_bytes = aligned;
            diag_bytes = aligned_d;
            mapped_planes = mapped;
        }
        return ZmxpArenaStatus::Ready;
    }
};

struct ZmxpWorkspace {
    id<MTLDevice> device = nil;
    uint64_t generation = 0;
    uint64_t idle_limit = UINT64_MAX;
    ZmxpPlanarArena arena;
    ZmxpPlanar16Arena arena16;
    ZmxpPackScratch scratch;
    std::vector<float> panel_r;
    std::vector<float> panel_i;
    std::vector<float> strip_r;
    std::vector<float> strip_i;
};

static uint64_t zmxp_workspace_bytes(const ZmxpWorkspace &ws) {
    return 2 * (ws.arena.plane_bytes + ws.arena16.plane_bytes + ws.arena16.diag_bytes)
        + ws.scratch.bytes_reserved() + sizeof(float) * (ws.panel_r.capacity() + ws.panel_i.capacity()
                           + ws.strip_r.capacity() + ws.strip_i.capacity());
}

struct ZmxpWorkspaceSlot {
    uint64_t generation;
    std::unique_ptr<ZmxpWorkspace> idle;
};

static std::mutex g_zmxp_ws_mutex;
static std::unordered_map<uintptr_t, ZmxpWorkspaceSlot> g_zmxp_ws_pool;
static uint64_t g_zmxp_ws_generation = 0;

static std::unique_ptr<ZmxpWorkspace> zmxp_acquire_workspace(
    id<MTLDevice> device, uint64_t idle_limit = UINT64_MAX) {
    const auto key = reinterpret_cast<uintptr_t>((__bridge void *)device);
    std::lock_guard<std::mutex> lk(g_zmxp_ws_mutex);
    try {
        auto it = g_zmxp_ws_pool.find(key);
        if (it == g_zmxp_ws_pool.end()) {
            it = g_zmxp_ws_pool.emplace(key, ZmxpWorkspaceSlot{++g_zmxp_ws_generation, nullptr}).first;
        }
        if (it->second.idle) {
            if (idle_limit != UINT64_MAX && zmxp_workspace_bytes(*it->second.idle) >= idle_limit) {
                it->second.idle.reset();
            } else {
                it->second.idle->idle_limit = idle_limit;
                return std::move(it->second.idle);
            }
        }
        auto ws = std::make_unique<ZmxpWorkspace>();
        ws->idle_limit = idle_limit;
        ws->device = device;
        ws->generation = it->second.generation;
        return ws;
    } catch (const std::bad_alloc &) {
        return nullptr;
    }
}

static void zmxp_return_workspace(std::unique_ptr<ZmxpWorkspace> ws) {
    if (!ws || (ws->idle_limit != UINT64_MAX && zmxp_workspace_bytes(*ws) >= ws->idle_limit)) return;
    const auto key = reinterpret_cast<uintptr_t>((__bridge void *)ws->device);
    std::lock_guard<std::mutex> lk(g_zmxp_ws_mutex);
    auto it = g_zmxp_ws_pool.find(key);
    if (it != g_zmxp_ws_pool.end() && it->second.generation == ws->generation) {
        it->second.idle = std::move(ws);
    }
}

static inline void zmxp_grow_planar_scratch(
    std::vector<float> &re, std::vector<float> &im, size_t count) {
    // An allocation failure can leave the two persistent planes at different sizes.
    if (re.size() < count) re.resize(count);
    if (im.size() < count) im.resize(count);
}

static inline double zmxp_cb_gpu_ms(id<MTLCommandBuffer> cb, double fallback_ms = 0.0) {
    if (!cb) return fallback_ms;
    const CFTimeInterval s = cb.GPUStartTime;
    const CFTimeInterval e = cb.GPUEndTime;
    if (s > 0.0 && e > s) {
        return (e - s) * 1000.0;
    }
    return fallback_ms;
}

struct ZmxpAsyncCbGuard {
    id<MTLCommandBuffer> cb = nil;

    ZmxpAsyncCbGuard() = default;
    ZmxpAsyncCbGuard(const ZmxpAsyncCbGuard &) = delete;
    ZmxpAsyncCbGuard &operator=(const ZmxpAsyncCbGuard &) = delete;

    ~ZmxpAsyncCbGuard() {
        if (cb) {
            [cb waitUntilCompleted];
            cb = nil;
        }
    }

    bool wait_ok(double *out_gpu_ms = nullptr) {
        if (!cb) {
            if (out_gpu_ms) *out_gpu_ms = 0.0;
            return true;
        }
        id<MTLCommandBuffer> cur = cb;
        cb = nil;
        [cur waitUntilCompleted];
        if (out_gpu_ms) *out_gpu_ms = zmxp_cb_gpu_ms(cur, -1.0);
        return cur.status == MTLCommandBufferStatusCompleted;
    }
};

// Jobs submitted to GCD need an error status on the worker thread.
template <typename Work>
static int zmxp_run_allocating_task(const Work &work) {
    try {
        return work();
    } catch (const std::bad_alloc &) {
        return -2;
    } catch (const std::length_error &) {
        return -2;
    }
}

struct ZmxpGroupJoin {
    dispatch_group_t group = nullptr;
    ZmxpGroupJoin() = default;
    ZmxpGroupJoin(const ZmxpGroupJoin &) = delete;
    ZmxpGroupJoin &operator=(const ZmxpGroupJoin &) = delete;
    ~ZmxpGroupJoin() { wait(); }
    void wait() {
        if (group) {
            dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
            group = nullptr;
        }
    }
};

static inline size_t zmxp_prec_elem_bytes(int prec) {
    if (prec == OZAKI_ZMXP_PREC_FP32) return sizeof(float);
    if (prec == OZAKI_ZMXP_PREC_FP8)  return sizeof(uint8_t);
    return sizeof(uint16_t);
}

static inline void zmxp_compute_pow2_shift(float max_abs, int &out_exp, float &out_scale_down) {
    if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) {
        out_exp = 0;
        out_scale_down = 1.0f;
        return;
    }
    int e = 0;
    (void)std::frexpf(max_abs, &e);
    int shift = e - 1;
    if (shift > 120) shift = 120;
    if (shift < -120) shift = -120;
    out_exp = shift;
    out_scale_down = std::ldexpf(1.0f, -shift);
}

static inline bool zmxp_can_use_3m(
    bool allow_3m, int prec, float max_r, float max_i) {
    if (!allow_3m) return false;
    if (!(max_r > 0.0f) || !(max_i > 0.0f)) return false;
    int er = 0, ei = 0;
    (void)std::frexpf(max_r, &er);
    (void)std::frexpf(max_i, &ei);
    const int diff = (er >= ei) ? (er - ei) : (ei - er);
    return diff <= zmxp_imbal_bits_for_prec(prec);
}

struct ZmxpPlanarMaxCtx {
    const float *pr;
    const float *pi;
    size_t ld;
    int rows;
    int cols;
    std::atomic<int> bad{0};
    float max_r[kZmxpAllTeamMax];
    float max_i[kZmxpAllTeamMax];
};

static void zmxp_planar_max_worker(int tid, int nthreads, void *opaque) {
    ZmxpPlanarMaxCtx *ctx = static_cast<ZmxpPlanarMaxCtx *>(opaque);
    const int c0 = (ctx->cols * tid) / nthreads;
    const int c1 = (ctx->cols * (tid + 1)) / nthreads;
    float lmr = 0.0f, lmi = 0.0f;
    bool lbad = false;
    const int rows = ctx->rows;
#if defined(__APPLE__) && defined(__aarch64__)
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t vbad = vdupq_n_u32(0u);
    float32x4_t vmr = vdupq_n_f32(0.0f);
    float32x4_t vmi = vdupq_n_f32(0.0f);
#endif
    for (int c = c0; c < c1; ++c) {
        const float *cr = ctx->pr + static_cast<size_t>(c) * ctx->ld;
        const float *ci = ctx->pi + static_cast<size_t>(c) * ctx->ld;
        int r = 0;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; r + 7 < rows; r += 8) {
            const float32x4_t r0 = vld1q_f32(cr + r), r1 = vld1q_f32(cr + r + 4);
            const float32x4_t i0 = vld1q_f32(ci + r), i1 = vld1q_f32(ci + r + 4);
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(r0), exp_mask), exp_mask));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(r1), exp_mask), exp_mask));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(i0), exp_mask), exp_mask));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(i1), exp_mask), exp_mask));
            vmr = vmaxnmq_f32(vmr, vmaxnmq_f32(vabsq_f32(r0), vabsq_f32(r1)));
            vmi = vmaxnmq_f32(vmi, vmaxnmq_f32(vabsq_f32(i0), vabsq_f32(i1)));
        }
        for (; r + 3 < rows; r += 4) {
            const float32x4_t r0 = vld1q_f32(cr + r);
            const float32x4_t i0 = vld1q_f32(ci + r);
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(r0), exp_mask), exp_mask));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(i0), exp_mask), exp_mask));
            vmr = vmaxnmq_f32(vmr, vabsq_f32(r0));
            vmi = vmaxnmq_f32(vmi, vabsq_f32(i0));
        }
#endif
        for (; r < rows; ++r) {
            const float vr = cr[r], vi = ci[r];
            if (!std::isfinite(vr) || !std::isfinite(vi)) {
                lbad = true;
            } else {
                const float ar = std::fabs(vr), ai = std::fabs(vi);
                if (ar > lmr) lmr = ar;
                if (ai > lmi) lmi = ai;
            }
        }
    }
#if defined(__APPLE__) && defined(__aarch64__)
    if ((vgetq_lane_u32(vbad, 0) | vgetq_lane_u32(vbad, 1) |
         vgetq_lane_u32(vbad, 2) | vgetq_lane_u32(vbad, 3)) != 0u) {
        lbad = true;
    }
    const float mr_v = vmaxnmvq_f32(vmr);
    const float mi_v = vmaxnmvq_f32(vmi);
    if (mr_v > lmr) lmr = mr_v;
    if (mi_v > lmi) lmi = mi_v;
#endif
    ctx->max_r[tid] = lmr;
    ctx->max_i[tid] = lmi;
    if (lbad) ctx->bad.store(1, std::memory_order_relaxed);
}

static bool zmxp_scan_planar_f32_rect(
    int rows, int cols, const float *pr, const float *pi, int ld,
    float &out_max_r, float &out_max_i) {
    out_max_r = 0.0f;
    out_max_i = 0.0f;
    if (rows <= 0 || cols <= 0) return true;
    ZmxpPlanarMaxCtx ctx = {};
    ctx.pr = pr;
    ctx.pi = pi;
    ctx.ld = static_cast<size_t>(ld);
    ctx.rows = rows;
    ctx.cols = cols;
    ctx.bad.store(0, std::memory_order_relaxed);
    int nw = 1;
    if (static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) >= 32768ULL && cols >= 16) {
        nw = zmxp_run_team_or_gcd(kZmxpAllTeamMax, zmxp_planar_max_worker, &ctx);
    } else {
        zmxp_planar_max_worker(0, 1, &ctx);
    }
    if (ctx.bad.load(std::memory_order_relaxed) != 0) return false;
    float br = 0.0f, bi = 0.0f;
    for (int t = 0; t < nw; ++t) {
        if (ctx.max_r[t] > br) br = ctx.max_r[t];
        if (ctx.max_i[t] > bi) bi = ctx.max_i[t];
    }
    out_max_r = br;
    out_max_i = bi;
    return std::isfinite(br) && std::isfinite(bi);
}

/* ---- Strict-Aliasing-Safe ARM64 NEON 2-Byte (FP16 / BF16) Helpers ---- */

static inline uint16_t zmxp_f32_to_f16_u16(float x) {
    __fp16 h = static_cast<__fp16>(x);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

static inline float zmxp_f16_u16_to_f32(uint16_t u) {
    __fp16 h;
    std::memcpy(&h, &u, sizeof(h));
    return static_cast<float>(h);
}

static inline uint16_t zmxp_f32_to_bf16_u16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static inline float zmxp_bf16_u16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

#if defined(__APPLE__) && defined(__aarch64__)
static inline uint16x4_t zmxp_f32x4_to_bf16x4(float32x4_t v) {
    const uint32x4_t u = vreinterpretq_u32_f32(v);
    const uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1u));
    const uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7FFFu), lsb);
    const uint32x4_t rounded = vshrq_n_u32(vaddq_u32(u, bias), 16);
    const uint32x4_t is_nan = vcgtq_u32(vandq_u32(u, vdupq_n_u32(0x7FFFFFFFu)), vdupq_n_u32(0x7F800000u));
    const uint32x4_t qnan = vorrq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(0x0040u));
    return vmovn_u32(vbslq_u32(is_nan, qnan, rounded));
}

template <bool IsBf16>
static inline float32x4_t zmxp_u16x4_to_f32x4(uint16x4_t h) {
    if constexpr (IsBf16) {
        return vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(h), 16));
    } else {
        return vcvt_f32_f16(vreinterpret_f16_u16(h));
    }
}

template <bool IsBf16>
static inline void zmxp_u16x8_to_f32x4x2(uint16x8_t h, float32x4_t &lo, float32x4_t &hi) {
    if constexpr (IsBf16) {
        lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16));
        hi = vreinterpretq_f32_u32(vshll_high_n_u16(h, 16));
    } else {
        const float16x8_t f16 = vreinterpretq_f16_u16(h);
        lo = vcvt_f32_f16(vget_low_f16(f16));
        hi = vcvt_high_f32_f16(f16);
    }
}

template <bool IsBf16>
static inline uint16x4_t zmxp_f32x4_to_u16x4(float32x4_t v) {
    if constexpr (IsBf16) {
        return zmxp_f32x4_to_bf16x4(v);
    } else {
        return vreinterpret_u16_f16(vcvt_f16_f32(v));
    }
}
#endif

template <bool IsBf16>
static inline float zmxp_u16_to_f32(uint16_t h) {
    if constexpr (IsBf16) return zmxp_bf16_u16_to_f32(h);
    else return zmxp_f16_u16_to_f32(h);
}

template <bool IsBf16>
static inline uint16_t zmxp_f32_to_u16(float x) {
    if constexpr (IsBf16) return zmxp_f32_to_bf16_u16(x);
    else return zmxp_f32_to_f16_u16(x);
}

struct ZmxpPlanarR16MaxCtx {
    const uint16_t *pr;
    const uint16_t *pi;
    size_t ld;
    int rows;
    int cols;
    bool is_bf16;
    std::atomic<int> bad{0};
    float max_r[kZmxpAllTeamMax];
    float max_i[kZmxpAllTeamMax];
};

template <bool IsBf16>
static void zmxp_planar_r16_max_range(
    int c0, int c1, int rows, const uint16_t *pr, const uint16_t *pi, size_t ld,
    float &lmr, float &lmi, bool &lbad) {
#if defined(__APPLE__) && defined(__aarch64__)
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t vbad = vdupq_n_u32(0u);
    float32x4_t vmr = vdupq_n_f32(0.0f);
    float32x4_t vmi = vdupq_n_f32(0.0f);
#endif
    for (int c = c0; c < c1; ++c) {
        const uint16_t *cr = pr + static_cast<size_t>(c) * ld;
        const uint16_t *ci = pi + static_cast<size_t>(c) * ld;
        int r = 0;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; r + 7 < rows; r += 8) {
            float32x4_t r0, r1, i0, i1;
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(cr + r), r0, r1);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(ci + r), i0, i1);
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(r0), exp_mask), exp_mask));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(r1), exp_mask), exp_mask));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(i0), exp_mask), exp_mask));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(i1), exp_mask), exp_mask));
            vmr = vmaxnmq_f32(vmr, vmaxnmq_f32(vabsq_f32(r0), vabsq_f32(r1)));
            vmi = vmaxnmq_f32(vmi, vmaxnmq_f32(vabsq_f32(i0), vabsq_f32(i1)));
        }
#endif
        for (; r < rows; ++r) {
            const float vr = zmxp_u16_to_f32<IsBf16>(cr[r]);
            const float vi = zmxp_u16_to_f32<IsBf16>(ci[r]);
            if (!std::isfinite(vr) || !std::isfinite(vi)) {
                lbad = true;
            } else {
                const float ar = std::fabs(vr), ai = std::fabs(vi);
                if (ar > lmr) lmr = ar;
                if (ai > lmi) lmi = ai;
            }
        }
    }
#if defined(__APPLE__) && defined(__aarch64__)
    if (vmaxvq_u32(vbad) != 0u) lbad = true;
    const float mr_v = vmaxnmvq_f32(vmr);
    const float mi_v = vmaxnmvq_f32(vmi);
    if (mr_v > lmr) lmr = mr_v;
    if (mi_v > lmi) lmi = mi_v;
#endif
}

static void zmxp_planar_r16_max_worker(int tid, int nthreads, void *opaque) {
    ZmxpPlanarR16MaxCtx *ctx = static_cast<ZmxpPlanarR16MaxCtx *>(opaque);
    const int c0 = (ctx->cols * tid) / nthreads;
    const int c1 = (ctx->cols * (tid + 1)) / nthreads;
    float lmr = 0.0f, lmi = 0.0f;
    bool lbad = false;
    if (ctx->is_bf16) {
        zmxp_planar_r16_max_range<true>(c0, c1, ctx->rows, ctx->pr, ctx->pi, ctx->ld, lmr, lmi, lbad);
    } else {
        zmxp_planar_r16_max_range<false>(c0, c1, ctx->rows, ctx->pr, ctx->pi, ctx->ld, lmr, lmi, lbad);
    }
    ctx->max_r[tid] = lmr;
    ctx->max_i[tid] = lmi;
    if (lbad) ctx->bad.store(1, std::memory_order_relaxed);
}

static bool zmxp_scan_planar_r16_rect(
    int rows, int cols, const uint16_t *pr, const uint16_t *pi, int ld, bool is_bf16,
    float &out_max_r, float &out_max_i) {
    out_max_r = 0.0f;
    out_max_i = 0.0f;
    if (rows <= 0 || cols <= 0) return true;
    ZmxpPlanarR16MaxCtx ctx;
    ctx.pr = pr; ctx.pi = pi; ctx.ld = static_cast<size_t>(ld);
    ctx.rows = rows; ctx.cols = cols; ctx.is_bf16 = is_bf16;
    ctx.bad.store(0, std::memory_order_relaxed);
    for (int t = 0; t < kZmxpAllTeamMax; ++t) { ctx.max_r[t] = 0.0f; ctx.max_i[t] = 0.0f; }
    int nw = 1;
    if (static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) >= 32768ULL && cols >= 16) {
        nw = zmxp_run_team_or_gcd(kZmxpAllTeamMax, zmxp_planar_r16_max_worker, &ctx);
    } else {
        zmxp_planar_r16_max_worker(0, 1, &ctx);
    }
    if (ctx.bad.load(std::memory_order_relaxed) != 0) return false;
    float br = 0.0f, bi = 0.0f;
    for (int t = 0; t < nw; ++t) {
        if (ctx.max_r[t] > br) br = ctx.max_r[t];
        if (ctx.max_i[t] > bi) bi = ctx.max_i[t];
    }
    out_max_r = br;
    out_max_i = bi;
    return std::isfinite(br) && std::isfinite(bi);
}

struct ZmxpUnpackR16Ctx {
    int rows, cols;
    const uint16_t *sr, *si;
    size_t sld;
    float *dr, *di;
    size_t dld;
    const float *diag_r; /* optional exact FP32 diagonal overlay when lower_only */
    bool lower_only;
    bool is_bf16;
    std::atomic<int> bad{0};
};

template <bool IsBf16>
static void zmxp_unpack_r16_cols(
    int c0, int c1, int rows,
    const uint16_t *sr, const uint16_t *si, size_t sld,
    float *dr, float *di, size_t dld,
    const float *diag_r, bool lower_only, bool &lbad) {
#if defined(__APPLE__) && defined(__aarch64__)
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t vbad = vdupq_n_u32(0u);
#endif
    for (int c = c0; c < c1; ++c) {
        const uint16_t *scr = sr + static_cast<size_t>(c) * sld;
        const uint16_t *sci = si + static_cast<size_t>(c) * sld;
        float *dcr = dr + static_cast<size_t>(c) * dld;
        float *dci = di + static_cast<size_t>(c) * dld;
        int r = lower_only ? c : 0;
        if (lower_only && diag_r != nullptr && c < rows) {
            const float dv = diag_r[c];
            if (!std::isfinite(dv)) lbad = true;
            dcr[c] = dv;
            dci[c] = 0.0f;
            r = c + 1;
        }
#if defined(__APPLE__) && defined(__aarch64__)
        for (; r + 7 < rows; r += 8) {
            float32x4_t r0, r1, i0, i1;
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(scr + r), r0, r1);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(sci + r), i0, i1);
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(r0), exp_mask), exp_mask));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(r1), exp_mask), exp_mask));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(i0), exp_mask), exp_mask));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(i1), exp_mask), exp_mask));
            vst1q_f32(dcr + r, r0); vst1q_f32(dcr + r + 4, r1);
            vst1q_f32(dci + r, i0); vst1q_f32(dci + r + 4, i1);
        }
#endif
        for (; r < rows; ++r) {
            const float vr = zmxp_u16_to_f32<IsBf16>(scr[r]);
            const float vi = zmxp_u16_to_f32<IsBf16>(sci[r]);
            if (!std::isfinite(vr) || !std::isfinite(vi)) lbad = true;
            dcr[r] = vr;
            dci[r] = vi;
        }
    }
#if defined(__APPLE__) && defined(__aarch64__)
    if (vmaxvq_u32(vbad) != 0u) lbad = true;
#endif
}

static void zmxp_unpack_r16_worker(int tid, int nthreads, void *opaque) {
    ZmxpUnpackR16Ctx *ctx = static_cast<ZmxpUnpackR16Ctx *>(opaque);
    const int c0 = (ctx->cols * tid) / nthreads;
    const int c1 = (ctx->cols * (tid + 1)) / nthreads;
    bool lbad = false;
    if (ctx->is_bf16) {
        zmxp_unpack_r16_cols<true>(c0, c1, ctx->rows, ctx->sr, ctx->si, ctx->sld,
                                   ctx->dr, ctx->di, ctx->dld, ctx->diag_r, ctx->lower_only, lbad);
    } else {
        zmxp_unpack_r16_cols<false>(c0, c1, ctx->rows, ctx->sr, ctx->si, ctx->sld,
                                    ctx->dr, ctx->di, ctx->dld, ctx->diag_r, ctx->lower_only, lbad);
    }
    if (lbad) ctx->bad.store(1, std::memory_order_relaxed);
}

static bool zmxp_unpack_r16_rect_to_f32(
    int rows, int cols,
    const uint16_t *sr, const uint16_t *si, int sld,
    float *dr, float *di, int dld,
    const float *diag_r, bool lower_only, bool is_bf16) {
    if (rows <= 0 || cols <= 0) return true;
    ZmxpUnpackR16Ctx ctx;
    ctx.rows = rows; ctx.cols = cols;
    ctx.sr = sr; ctx.si = si; ctx.sld = static_cast<size_t>(sld);
    ctx.dr = dr; ctx.di = di; ctx.dld = static_cast<size_t>(dld);
    ctx.diag_r = diag_r; ctx.lower_only = lower_only; ctx.is_bf16 = is_bf16;
    ctx.bad.store(0, std::memory_order_relaxed);
    if (static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) >= 32768ULL && cols >= 16) {
        zmxp_run_team_or_gcd(kZmxpAllTeamMax, zmxp_unpack_r16_worker, &ctx);
    } else {
        zmxp_unpack_r16_worker(0, 1, &ctx);
    }
    return ctx.bad.load(std::memory_order_relaxed) == 0;
}

struct ZmxpPackF32ToR16Ctx {
    int rows, cols;
    const float *sr, *si;
    size_t sld;
    uint16_t *dr, *di;
    size_t dld;
    bool lower_only;
    bool is_bf16;
    std::atomic<int> overflow{0};
};

template <bool IsBf16>
static void zmxp_pack_f32_to_r16_cols(
    int c0, int c1, int rows,
    const float *sr, const float *si, size_t sld,
    uint16_t *dr, uint16_t *di, size_t dld,
    bool lower_only, bool &ovf) {
    const float max_lim = IsBf16 ? 1.0e37f : 65504.0f;
#if defined(__APPLE__) && defined(__aarch64__)
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    const float32x4_t vlim = vdupq_n_f32(max_lim);
    uint32x4_t vbad = vdupq_n_u32(0u);
#endif
    for (int c = c0; c < c1; ++c) {
        const float *scr = sr + static_cast<size_t>(c) * sld;
        const float *sci = si + static_cast<size_t>(c) * sld;
        uint16_t *dcr = dr + static_cast<size_t>(c) * dld;
        uint16_t *dci = di + static_cast<size_t>(c) * dld;
        int r = lower_only ? c : 0;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; r + 3 < rows; r += 4) {
            const float32x4_t vr = vld1q_f32(scr + r);
            const float32x4_t vi = vld1q_f32(sci + r);
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vr), exp_mask), exp_mask));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vi), exp_mask), exp_mask));
            if constexpr (!IsBf16) {
                vbad = vorrq_u32(vbad, vcgtq_f32(vabsq_f32(vr), vlim));
                vbad = vorrq_u32(vbad, vcgtq_f32(vabsq_f32(vi), vlim));
            }
            vst1_u16(dcr + r, zmxp_f32x4_to_u16x4<IsBf16>(vr));
            vst1_u16(dci + r, zmxp_f32x4_to_u16x4<IsBf16>(vi));
        }
#endif
        for (; r < rows; ++r) {
            const float vr = scr[r], vi = sci[r];
            if (!std::isfinite(vr) || !std::isfinite(vi) ||
                std::fabs(vr) > max_lim || std::fabs(vi) > max_lim) {
                ovf = true;
            }
            dcr[r] = zmxp_f32_to_u16<IsBf16>(vr);
            dci[r] = zmxp_f32_to_u16<IsBf16>(vi);
        }
    }
#if defined(__APPLE__) && defined(__aarch64__)
    if (vmaxvq_u32(vbad) != 0u) ovf = true;
#endif
}

static void zmxp_pack_f32_to_r16_worker(int tid, int nthreads, void *opaque) {
    ZmxpPackF32ToR16Ctx *ctx = static_cast<ZmxpPackF32ToR16Ctx *>(opaque);
    const int c0 = (ctx->cols * tid) / nthreads;
    const int c1 = (ctx->cols * (tid + 1)) / nthreads;
    bool ovf = false;
    if (ctx->is_bf16) {
        zmxp_pack_f32_to_r16_cols<true>(c0, c1, ctx->rows, ctx->sr, ctx->si, ctx->sld,
                                         ctx->dr, ctx->di, ctx->dld, ctx->lower_only, ovf);
    } else {
        zmxp_pack_f32_to_r16_cols<false>(c0, c1, ctx->rows, ctx->sr, ctx->si, ctx->sld,
                                          ctx->dr, ctx->di, ctx->dld, ctx->lower_only, ovf);
    }
    if (ovf) ctx->overflow.store(1, std::memory_order_relaxed);
}

static bool zmxp_pack_f32_rect_to_r16(
    int rows, int cols,
    const float *sr, const float *si, int sld,
    uint16_t *dr, uint16_t *di, int dld,
    bool lower_only, bool is_bf16) {
    if (rows <= 0 || cols <= 0) return true;
    ZmxpPackF32ToR16Ctx ctx;
    ctx.rows = rows; ctx.cols = cols;
    ctx.sr = sr; ctx.si = si; ctx.sld = static_cast<size_t>(sld);
    ctx.dr = dr; ctx.di = di; ctx.dld = static_cast<size_t>(dld);
    ctx.lower_only = lower_only; ctx.is_bf16 = is_bf16;
    ctx.overflow.store(0, std::memory_order_relaxed);
    if (static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) >= 32768ULL && cols >= 16) {
        zmxp_run_team_or_gcd(kZmxpAllTeamMax, zmxp_pack_f32_to_r16_worker, &ctx);
    } else {
        zmxp_pack_f32_to_r16_worker(0, 1, &ctx);
    }
    return ctx.overflow.load(std::memory_order_relaxed) == 0;
}

/* ---- GPU Command Encoder Helpers ---- */

static bool zmxp_encode_pack_trans(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, int prec,
    id<MTLBuffer> src_r, id<MTLBuffer> src_i, int src_ld, int src_row0, int src_col0,
    int rows, int cols, int rows_pad, int cols_pad, int mode,
    float scale_r, float scale_i, id<MTLBuffer> dst_buf) {
    id<MTLComputePipelineState> pso = nil;
    if (prec == OZAKI_ZMXP_PREC_FP32) pso = pipes.pso_pack_trans_f32;
    else if (prec == OZAKI_ZMXP_PREC_BF16) pso = pipes.pso_pack_trans_bf16;
    else if (prec == OZAKI_ZMXP_PREC_FP8) pso = pipes.pso_pack_trans_fp8;
    else pso = pipes.pso_pack_trans_f16;
    if (!pso) return false;

    ozaki_zmxp_pack_params_t pp = {rows, cols, rows_pad, cols_pad, src_ld, src_row0, src_col0, mode, scale_r, scale_i};
    [enc setComputePipelineState:pso];
    [enc setBuffer:src_r offset:0 atIndex:0];
    [enc setBuffer:src_i offset:0 atIndex:1];
    [enc setBuffer:dst_buf offset:0 atIndex:2];
    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((rows_pad + 31) / 32),
                                          static_cast<NSUInteger>((cols_pad + 31) / 32), 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

static bool zmxp_encode_pack_trans_dyn(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, int prec,
    id<MTLBuffer> src_r, id<MTLBuffer> src_i, int src_ld, int src_row0, int src_col0,
    int rows, int cols, int rows_pad, int cols_pad, int mode_if_3m,
    id<MTLBuffer> scale_buf, id<MTLBuffer> dst_buf) {
    id<MTLComputePipelineState> pso = nil;
    if (prec == OZAKI_ZMXP_PREC_FP32) pso = pipes.pso_pack_trans_dyn_f32;
    else if (prec == OZAKI_ZMXP_PREC_BF16) pso = pipes.pso_pack_trans_dyn_bf16;
    else if (prec == OZAKI_ZMXP_PREC_FP8) pso = pipes.pso_pack_trans_dyn_fp8;
    else pso = pipes.pso_pack_trans_dyn_f16;
    if (!pso || !scale_buf) return false;

    ozaki_zmxp_pack_params_t pp = {rows, cols, rows_pad, cols_pad, src_ld, src_row0, src_col0, mode_if_3m, 1.0f, 1.0f};
    [enc setComputePipelineState:pso];
    [enc setBuffer:src_r offset:0 atIndex:0];
    [enc setBuffer:src_i offset:0 atIndex:1];
    [enc setBuffer:dst_buf offset:0 atIndex:2];
    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
    [enc setBuffer:scale_buf offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((rows_pad + 31) / 32),
                                          static_cast<NSUInteger>((cols_pad + 31) / 32), 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

static bool zmxp_encode_pack_copy(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, int prec,
    id<MTLBuffer> src_r, id<MTLBuffer> src_i, int src_ld, int src_row0, int src_col0,
    int n_cols, int k_rows, int n_pad, int k_pad, int mode,
    float scale_r, float scale_i, id<MTLBuffer> dst_buf) {
    id<MTLComputePipelineState> pso = nil;
    if (prec == OZAKI_ZMXP_PREC_FP32) pso = pipes.pso_pack_copy_f32;
    else if (prec == OZAKI_ZMXP_PREC_BF16) pso = pipes.pso_pack_copy_bf16;
    else if (prec == OZAKI_ZMXP_PREC_FP8) pso = pipes.pso_pack_copy_fp8;
    else pso = pipes.pso_pack_copy_f16;
    if (!pso) return false;

    ozaki_zmxp_pack_params_t pp = {n_cols, k_rows, n_pad, k_pad, src_ld, src_row0, src_col0, mode, scale_r, scale_i};
    [enc setComputePipelineState:pso];
    [enc setBuffer:src_r offset:0 atIndex:0];
    [enc setBuffer:src_i offset:0 atIndex:1];
    [enc setBuffer:dst_buf offset:0 atIndex:2];
    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((k_pad + 31) / 32),
                                          static_cast<NSUInteger>((n_pad + 7) / 8), 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

static bool zmxp_encode_pack_copy_dyn(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, int prec,
    id<MTLBuffer> src_r, id<MTLBuffer> src_i, int src_ld, int src_row0, int src_col0,
    int n_cols, int k_rows, int n_pad, int k_pad, int mode_if_3m,
    id<MTLBuffer> scale_buf, id<MTLBuffer> dst_buf) {
    id<MTLComputePipelineState> pso = nil;
    if (prec == OZAKI_ZMXP_PREC_FP32) pso = pipes.pso_pack_copy_dyn_f32;
    else if (prec == OZAKI_ZMXP_PREC_BF16) pso = pipes.pso_pack_copy_dyn_bf16;
    else if (prec == OZAKI_ZMXP_PREC_FP8) pso = pipes.pso_pack_copy_dyn_fp8;
    else pso = pipes.pso_pack_copy_dyn_f16;
    if (!pso || !scale_buf) return false;

    ozaki_zmxp_pack_params_t pp = {n_cols, k_rows, n_pad, k_pad, src_ld, src_row0, src_col0, mode_if_3m, 1.0f, 1.0f};
    [enc setComputePipelineState:pso];
    [enc setBuffer:src_r offset:0 atIndex:0];
    [enc setBuffer:src_i offset:0 atIndex:1];
    [enc setBuffer:dst_buf offset:0 atIndex:2];
    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
    [enc setBuffer:scale_buf offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((k_pad + 31) / 32),
                                          static_cast<NSUInteger>((n_pad + 7) / 8), 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

static bool zmxp_encode_panel_scale_planar(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, int prec,
    id<MTLBuffer> src_r, id<MTLBuffer> src_i, int src_ld, int src_row0, int src_col0,
    int rows, int cols, bool allow_3m, id<MTLBuffer> scale_buf) {
    if (!pipes.pso_reduce_max || !pipes.pso_finalize_scale || !scale_buf) return false;
    ozaki_zmxp_pack_params_t pp = {rows, cols, rows, cols, src_ld, src_row0, src_col0, 0, 1.0f, 1.0f};
    const uint64_t total = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
    const NSUInteger tg_sz = 256u;
    NSUInteger num_tgs = static_cast<NSUInteger>((total + 255ULL) / 256ULL);
    if (num_tgs < 1u) num_tgs = 1u;
    if (num_tgs > 128u) num_tgs = 128u;

    [enc setComputePipelineState:pipes.pso_reduce_max];
    [enc setBuffer:src_r offset:0 atIndex:0];
    [enc setBuffer:src_i offset:0 atIndex:1];
    [enc setBuffer:scale_buf offset:0 atIndex:2];
    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];

    ozaki_zmxp_finalize_params_t fp = {
        zmxp_imbal_bits_for_prec(prec),
        (prec == OZAKI_ZMXP_PREC_FP32) ? 1 : 0,
        allow_3m ? 1 : 0,
        0
    };
    [enc setComputePipelineState:pipes.pso_finalize_scale];
    [enc setBuffer:scale_buf offset:0 atIndex:0];
    [enc setBytes:&fp length:sizeof(fp) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    return true;
}

static bool zmxp_encode_gemm_3m_dispatch(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, int prec,
    bool fused,
    id<MTLBuffer> a_pack, int a_row_off, int a_plane_rows,
    id<MTLBuffer> b_pack, int b_row_off, int b_plane_rows, int b_aux_plane,
    id<MTLBuffer> cr_buf, id<MTLBuffer> ci_buf, int c_ld, int c_row0, int c_col0,
    int M, int N, int M_pad, int N_pad, int K_pad,
    int conj_b, float alpha_s, float beta, int swizzle_log2) {
    if (!fused && (beta == 0.0f || beta == 1.0f)) {
        /* 3-pass 1-accumulator dual-epilogue A/B mode (OZAKI_ZMXP_FUSED=0) */
        id<MTLComputePipelineState> pso = nil;
        if (prec == OZAKI_ZMXP_PREC_FP32) pso = pipes.pso_gemm_1acc_f32;
        else if (prec == OZAKI_ZMXP_PREC_BF16) pso = pipes.pso_gemm_1acc_bf16;
        else if (prec == OZAKI_ZMXP_PREC_FP8) pso = pipes.pso_gemm_1acc_fp8;
        else pso = pipes.pso_gemm_1acc_f16;
        if (!pso) return false;
        const size_t elem_b = zmxp_prec_elem_bytes(prec);
        const size_t a_pbytes = static_cast<size_t>(a_plane_rows) * static_cast<size_t>(K_pad) * elem_b;
        const size_t b_pbytes = static_cast<size_t>(b_plane_rows) * static_cast<size_t>(K_pad) * elem_b;
        const NSUInteger sgw = pso.threadExecutionWidth;
        const NSUInteger gx = static_cast<NSUInteger>(M_pad / pipes.tile.gemm_sn);
        const NSUInteger gy = static_cast<NSUInteger>(N_pad / pipes.tile.gemm_sm);
        const int bm0 = (beta == 0.0f) ? 0 : 1;

        ozaki_zmxp_1acc_params_t p1 = {};
        p1.M = M; p1.N = N; p1.M_pad = M_pad; p1.N_pad = N_pad; p1.K_pad = K_pad;
        p1.c_ld = c_ld; p1.c_row0 = c_row0; p1.c_col0 = c_col0;
        p1.a_row_off = a_row_off; p1.b_row_off = b_row_off;
        p1.swizzle_log2 = swizzle_log2; p1.lower_only = 0;

        [enc setComputePipelineState:pso];
        [enc setBuffer:cr_buf offset:0 atIndex:2];
        [enc setBuffer:ci_buf offset:0 atIndex:3];

        /* Pass 1: P1 = Ar * Br -> Cr += alpha*P1, Ci += -alpha*P1 */
        p1.beta_r_mode = bm0; p1.beta_i_mode = bm0;
        p1.alpha_r = alpha_s; p1.alpha_i = -alpha_s;
        [enc setBuffer:a_pack offset:0 atIndex:0];
        [enc setBuffer:b_pack offset:0 atIndex:1];
        [enc setBytes:&p1 length:sizeof(p1) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
            threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile.gemm_nsg), 1, 1)];

        /* Pass 2: P2 = Ai * Bi ->
         *   conj_b==0: Cr -= alpha*P2, Ci -= alpha*P2
         *   conj_b==1: Cr += alpha*P2, Ci += alpha*P2 */
        p1.beta_r_mode = 1; p1.beta_i_mode = 1;
        p1.alpha_r = (conj_b == 0) ? -alpha_s : alpha_s;
        p1.alpha_i = (conj_b == 0) ? -alpha_s : alpha_s;
        [enc setBuffer:a_pack offset:a_pbytes atIndex:0];
        [enc setBuffer:b_pack offset:b_pbytes atIndex:1];
        [enc setBytes:&p1 length:sizeof(p1) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
            threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile.gemm_nsg), 1, 1)];

        /* Pass 3: P3' = (0.5*(Ar+Ai))*(0.5*(Br+-Bi)) -> Ci += 4*alpha*P3' */
        p1.beta_r_mode = -1; p1.beta_i_mode = 1;
        p1.alpha_r = 0.0f; p1.alpha_i = 4.0f * alpha_s;
        [enc setBuffer:a_pack offset:2u * a_pbytes atIndex:0];
        [enc setBuffer:b_pack offset:static_cast<size_t>(b_aux_plane) * b_pbytes atIndex:1];
        [enc setBytes:&p1 length:sizeof(p1) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
            threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile.gemm_nsg), 1, 1)];
        return true;
    }

    id<MTLComputePipelineState> pso = nil;
    if (prec == OZAKI_ZMXP_PREC_FP32) pso = pipes.pso_gemm_3m_f32;
    else if (prec == OZAKI_ZMXP_PREC_BF16) pso = pipes.pso_gemm_3m_bf16;
    else if (prec == OZAKI_ZMXP_PREC_FP8) pso = pipes.pso_gemm_3m_fp8;
    else pso = pipes.pso_gemm_3m_f16;
    if (!pso) return false;

    ozaki_zmxp_gemm_params_t gp = {};
    gp.M = M; gp.N = N; gp.M_pad = M_pad; gp.N_pad = N_pad; gp.K_pad = K_pad;
    gp.c_ld = c_ld; gp.c_row0 = c_row0; gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off; gp.b_row_off = b_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = (beta == 0.0f) ? 0 : ((beta == 1.0f) ? 1 : 2);
    gp.conj_b = conj_b;
    gp.b_aux_plane = b_aux_plane;
    gp.a_plane_rows = a_plane_rows;
    gp.b_plane_rows = b_plane_rows;
    gp.alpha_rr = alpha_s;
    gp.beta = beta;

    const NSUInteger sgw = pso.threadExecutionWidth;
    const NSUInteger gx = static_cast<NSUInteger>(M_pad / pipes.tile.gemm_sn);
    const NSUInteger gy = static_cast<NSUInteger>(N_pad / pipes.tile.gemm_sm);
    [enc setComputePipelineState:pso];
    [enc setBuffer:a_pack offset:0 atIndex:0];
    [enc setBuffer:b_pack offset:0 atIndex:1];
    [enc setBuffer:cr_buf offset:0 atIndex:2];
    [enc setBuffer:ci_buf offset:0 atIndex:3];
    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile.gemm_nsg), 1, 1)];
    return true;
}

static bool zmxp_encode_gemm_4m_dispatch(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, int prec,
    id<MTLBuffer> a_pack, int a_row_off, int a_plane_rows,
    id<MTLBuffer> b_pack, int b_row_off, int b_plane_rows,
    id<MTLBuffer> cr_buf, id<MTLBuffer> ci_buf, int c_ld, int c_row0, int c_col0,
    int M, int N, int M_pad, int N_pad, int K_pad,
    float a_rr, float a_ii, float a_ri, float a_ir, float beta, int swizzle_log2) {
    id<MTLComputePipelineState> pso = nil;
    if (prec == OZAKI_ZMXP_PREC_FP32) pso = pipes.pso_gemm_4m_f32;
    else if (prec == OZAKI_ZMXP_PREC_BF16) pso = pipes.pso_gemm_4m_bf16;
    else if (prec == OZAKI_ZMXP_PREC_FP8) pso = pipes.pso_gemm_4m_fp8;
    else pso = pipes.pso_gemm_4m_f16;
    if (!pso) return false;

    ozaki_zmxp_gemm_params_t gp = {};
    gp.M = M; gp.N = N; gp.M_pad = M_pad; gp.N_pad = N_pad; gp.K_pad = K_pad;
    gp.c_ld = c_ld; gp.c_row0 = c_row0; gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off; gp.b_row_off = b_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = (beta == 0.0f) ? 0 : ((beta == 1.0f) ? 1 : 2);
    gp.a_plane_rows = a_plane_rows;
    gp.b_plane_rows = b_plane_rows;
    gp.alpha_rr = a_rr;
    gp.alpha_ii = a_ii;
    gp.alpha_ri = a_ri;
    gp.alpha_ir = a_ir;
    gp.beta = beta;

    const NSUInteger sgw = pso.threadExecutionWidth;
    const NSUInteger gx = static_cast<NSUInteger>(M_pad / pipes.tile.gemm_sn);
    const NSUInteger gy = static_cast<NSUInteger>(N_pad / pipes.tile.gemm_sm);
    [enc setComputePipelineState:pso];
    [enc setBuffer:a_pack offset:0 atIndex:0];
    [enc setBuffer:b_pack offset:0 atIndex:1];
    [enc setBuffer:cr_buf offset:0 atIndex:2];
    [enc setBuffer:ci_buf offset:0 atIndex:3];
    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile.gemm_nsg), 1, 1)];
    return true;
}

static bool zmxp_encode_gemm_dyn_dispatch(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, int prec,
    id<MTLBuffer> a_pack, int a_row_off, int a_plane_rows,
    id<MTLBuffer> b_pack, int b_row_off, int b_plane_rows, int b_aux_plane,
    id<MTLBuffer> cr_buf, id<MTLBuffer> ci_buf, int c_ld, int c_row0, int c_col0,
    int M, int N, int M_pad, int N_pad, int K_pad,
    int conj_b, int use_dyn_scale, int dyn_is_self,
    float a_rr, float a_ii, float a_ri, float a_ir, float beta, int swizzle_log2,
    id<MTLBuffer> scale_buf) {
    id<MTLComputePipelineState> pso = nil;
    if (prec == OZAKI_ZMXP_PREC_FP32) pso = pipes.pso_gemm_dyn_f32;
    else if (prec == OZAKI_ZMXP_PREC_BF16) pso = pipes.pso_gemm_dyn_bf16;
    else if (prec == OZAKI_ZMXP_PREC_FP8) pso = pipes.pso_gemm_dyn_fp8;
    else pso = pipes.pso_gemm_dyn_f16;
    if (!pso || !scale_buf) return false;

    ozaki_zmxp_gemm_params_t gp = {};
    gp.M = M; gp.N = N; gp.M_pad = M_pad; gp.N_pad = N_pad; gp.K_pad = K_pad;
    gp.c_ld = c_ld; gp.c_row0 = c_row0; gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off; gp.b_row_off = b_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = (beta == 0.0f) ? 0 : ((beta == 1.0f) ? 1 : 2);
    gp.conj_b = conj_b;
    gp.use_dyn_scale = use_dyn_scale;
    gp.b_aux_plane = b_aux_plane;
    gp.a_plane_rows = a_plane_rows;
    gp.b_plane_rows = b_plane_rows;
    gp.dyn_is_self = dyn_is_self;
    gp.alpha_rr = a_rr;
    gp.alpha_ii = a_ii;
    gp.alpha_ri = a_ri;
    gp.alpha_ir = a_ir;
    gp.beta = beta;

    const NSUInteger sgw = pso.threadExecutionWidth;
    const NSUInteger gx = static_cast<NSUInteger>(M_pad / pipes.tile.gemm_sn);
    const NSUInteger gy = static_cast<NSUInteger>(N_pad / pipes.tile.gemm_sm);
    [enc setComputePipelineState:pso];
    [enc setBuffer:a_pack offset:0 atIndex:0];
    [enc setBuffer:b_pack offset:0 atIndex:1];
    [enc setBuffer:cr_buf offset:0 atIndex:2];
    [enc setBuffer:ci_buf offset:0 atIndex:3];
    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
    [enc setBuffer:scale_buf offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile.gemm_nsg), 1, 1)];
    return true;
}

static MTLSize zmxp_herk_grid(const ZmxpTileCfg &t, int N_pad) {
    if (t.herk_sm == t.herk_sn) {
        const NSUInteger nt = static_cast<NSUInteger>(N_pad / t.herk_sm);
        return MTLSizeMake((nt * (nt + 1u)) / 2u, 1, 1);
    }
    if (t.herk_sm == 2 * t.herk_sn) {
        const NSUInteger nt = static_cast<NSUInteger>(N_pad / t.herk_sm);
        return MTLSizeMake((nt * (nt + 1u)) / 2u, 2, 1);
    }
    if (t.herk_sn == 2 * t.herk_sm) {
        const NSUInteger nt = static_cast<NSUInteger>(N_pad / t.herk_sn);
        return MTLSizeMake((nt * (nt + 1u)) / 2u, 2, 1);
    }
    return MTLSizeMake(static_cast<NSUInteger>(N_pad / t.herk_sn),
                       static_cast<NSUInteger>(N_pad / t.herk_sm), 1);
}

static inline int zmxp_herk_align(const ZmxpTileCfg &t) {
    return std::max(t.herk_sm, t.herk_sn);
}

static bool zmxp_encode_cherk_3m_dispatch(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, int prec,
    id<MTLBuffer> l_pack, int a_row_off, int a_plane_rows,
    id<MTLBuffer> cr_buf, id<MTLBuffer> ci_buf, int c_ld, int c_row0, int c_col0,
    int N, int N_pad, int K_pad, float alpha_s, float beta, int swizzle_log2) {
    id<MTLComputePipelineState> pso = nil;
    if (prec == OZAKI_ZMXP_PREC_FP32) pso = pipes.pso_cherk_3m_f32;
    else if (prec == OZAKI_ZMXP_PREC_BF16) pso = pipes.pso_cherk_3m_bf16;
    else if (prec == OZAKI_ZMXP_PREC_FP8) pso = pipes.pso_cherk_3m_fp8;
    else pso = pipes.pso_cherk_3m_f16;
    if (!pso) return false;

    ozaki_zmxp_gemm_params_t gp = {};
    gp.M = N; gp.N = N; gp.M_pad = N_pad; gp.N_pad = N_pad; gp.K_pad = K_pad;
    gp.c_ld = c_ld; gp.c_row0 = c_row0; gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off; gp.b_row_off = a_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = (beta == 0.0f) ? 0 : ((beta == 1.0f) ? 1 : 2);
    gp.a_plane_rows = a_plane_rows;
    gp.b_plane_rows = a_plane_rows;
    gp.alpha_rr = alpha_s;
    gp.beta = beta;

    const NSUInteger sgw = pso.threadExecutionWidth;
    [enc setComputePipelineState:pso];
    [enc setBuffer:l_pack offset:0 atIndex:0];
    [enc setBuffer:cr_buf offset:0 atIndex:1];
    [enc setBuffer:ci_buf offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc dispatchThreadgroups:zmxp_herk_grid(pipes.tile, N_pad)
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile.herk_nsg), 1, 1)];
    return true;
}

static bool zmxp_encode_cherk_4m_dispatch(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, int prec,
    id<MTLBuffer> l_pack, int a_row_off, int a_plane_rows,
    id<MTLBuffer> cr_buf, id<MTLBuffer> ci_buf, int c_ld, int c_row0, int c_col0,
    int N, int N_pad, int K_pad, float a_rr, float a_ii, float a_ir, float beta, int swizzle_log2) {
    id<MTLComputePipelineState> pso = nil;
    if (prec == OZAKI_ZMXP_PREC_FP32) pso = pipes.pso_cherk_4m_f32;
    else if (prec == OZAKI_ZMXP_PREC_BF16) pso = pipes.pso_cherk_4m_bf16;
    else if (prec == OZAKI_ZMXP_PREC_FP8) pso = pipes.pso_cherk_4m_fp8;
    else pso = pipes.pso_cherk_4m_f16;
    if (!pso) return false;

    ozaki_zmxp_gemm_params_t gp = {};
    gp.M = N; gp.N = N; gp.M_pad = N_pad; gp.N_pad = N_pad; gp.K_pad = K_pad;
    gp.c_ld = c_ld; gp.c_row0 = c_row0; gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off; gp.b_row_off = a_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = (beta == 0.0f) ? 0 : ((beta == 1.0f) ? 1 : 2);
    gp.a_plane_rows = a_plane_rows;
    gp.b_plane_rows = a_plane_rows;
    gp.alpha_rr = a_rr;
    gp.alpha_ii = a_ii;
    gp.alpha_ir = a_ir;
    gp.beta = beta;

    const NSUInteger sgw = pso.threadExecutionWidth;
    [enc setComputePipelineState:pso];
    [enc setBuffer:l_pack offset:0 atIndex:0];
    [enc setBuffer:cr_buf offset:0 atIndex:1];
    [enc setBuffer:ci_buf offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc dispatchThreadgroups:zmxp_herk_grid(pipes.tile, N_pad)
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile.herk_nsg), 1, 1)];
    return true;
}

static bool zmxp_encode_cherk_dyn_dispatch(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, int prec,
    id<MTLBuffer> l_pack, int a_row_off, int a_plane_rows,
    id<MTLBuffer> cr_buf, id<MTLBuffer> ci_buf, int c_ld, int c_row0, int c_col0,
    int N, int N_pad, int K_pad, int use_dyn_scale,
    float alpha_sign, float beta, int swizzle_log2, id<MTLBuffer> scale_buf) {
    id<MTLComputePipelineState> pso = nil;
    if (prec == OZAKI_ZMXP_PREC_FP32) pso = pipes.pso_cherk_dyn_f32;
    else if (prec == OZAKI_ZMXP_PREC_BF16) pso = pipes.pso_cherk_dyn_bf16;
    else if (prec == OZAKI_ZMXP_PREC_FP8) pso = pipes.pso_cherk_dyn_fp8;
    else pso = pipes.pso_cherk_dyn_f16;
    if (!pso || !scale_buf) return false;

    ozaki_zmxp_gemm_params_t gp = {};
    gp.M = N; gp.N = N; gp.M_pad = N_pad; gp.N_pad = N_pad; gp.K_pad = K_pad;
    gp.c_ld = c_ld; gp.c_row0 = c_row0; gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off; gp.b_row_off = a_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = (beta == 0.0f) ? 0 : ((beta == 1.0f) ? 1 : 2);
    gp.use_dyn_scale = use_dyn_scale;
    gp.a_plane_rows = a_plane_rows;
    gp.b_plane_rows = a_plane_rows;
    gp.alpha_rr = alpha_sign;
    gp.alpha_ii = alpha_sign;
    gp.alpha_ir = alpha_sign;
    gp.beta = beta;

    const NSUInteger sgw = pso.threadExecutionWidth;
    [enc setComputePipelineState:pso];
    [enc setBuffer:l_pack offset:0 atIndex:0];
    [enc setBuffer:cr_buf offset:0 atIndex:1];
    [enc setBuffer:ci_buf offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc setBuffer:scale_buf offset:0 atIndex:4];
    [enc dispatchThreadgroups:zmxp_herk_grid(pipes.tile, N_pad)
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile.herk_nsg), 1, 1)];
    return true;
}

/* ---- 2-Byte Resident (FP16 / BF16) GPU Command Encoder Helpers ---- */

static bool zmxp_encode_pack_trans_r16(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, bool is_bf16,
    id<MTLBuffer> src_r, id<MTLBuffer> src_i, int src_ld, int src_row0, int src_col0,
    int rows, int cols, int rows_pad, int cols_pad, int mode,
    float scale_r, float scale_i, id<MTLBuffer> dst_buf) {
    id<MTLComputePipelineState> pso = is_bf16 ? pipes.pso_pack_trans_r16_bf16 : pipes.pso_pack_trans_r16_f16;
    if (!pso) return false;
    ozaki_zmxp_pack_params_t pp = {rows, cols, rows_pad, cols_pad, src_ld, src_row0, src_col0, mode, scale_r, scale_i};
    [enc setComputePipelineState:pso];
    [enc setBuffer:src_r offset:0 atIndex:0];
    [enc setBuffer:src_i offset:0 atIndex:1];
    [enc setBuffer:dst_buf offset:0 atIndex:2];
    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((rows_pad + 31) / 32),
                                          static_cast<NSUInteger>((cols_pad + 31) / 32), 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

static bool zmxp_encode_pack_trans_dyn_r16(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, bool is_bf16,
    id<MTLBuffer> src_r, id<MTLBuffer> src_i, int src_ld, int src_row0, int src_col0,
    int rows, int cols, int rows_pad, int cols_pad, int mode_if_3m,
    id<MTLBuffer> scale_buf, size_t scale_off, id<MTLBuffer> dst_buf) {
    id<MTLComputePipelineState> pso = is_bf16 ? pipes.pso_pack_trans_dyn_r16_bf16 : pipes.pso_pack_trans_dyn_r16_f16;
    if (!pso || !scale_buf) return false;
    ozaki_zmxp_pack_params_t pp = {rows, cols, rows_pad, cols_pad, src_ld, src_row0, src_col0, mode_if_3m, 1.0f, 1.0f};
    [enc setComputePipelineState:pso];
    [enc setBuffer:src_r offset:0 atIndex:0];
    [enc setBuffer:src_i offset:0 atIndex:1];
    [enc setBuffer:dst_buf offset:0 atIndex:2];
    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
    [enc setBuffer:scale_buf offset:scale_off atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((rows_pad + 31) / 32),
                                          static_cast<NSUInteger>((cols_pad + 31) / 32), 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

static bool zmxp_encode_pack_copy_r16(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, bool is_bf16,
    id<MTLBuffer> src_r, id<MTLBuffer> src_i, int src_ld, int src_row0, int src_col0,
    int n_cols, int k_rows, int n_pad, int k_pad, int mode,
    float scale_r, float scale_i, id<MTLBuffer> dst_buf) {
    id<MTLComputePipelineState> pso = is_bf16 ? pipes.pso_pack_copy_r16_bf16 : pipes.pso_pack_copy_r16_f16;
    if (!pso) return false;
    ozaki_zmxp_pack_params_t pp = {n_cols, k_rows, n_pad, k_pad, src_ld, src_row0, src_col0, mode, scale_r, scale_i};
    [enc setComputePipelineState:pso];
    [enc setBuffer:src_r offset:0 atIndex:0];
    [enc setBuffer:src_i offset:0 atIndex:1];
    [enc setBuffer:dst_buf offset:0 atIndex:2];
    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((k_pad + 31) / 32),
                                          static_cast<NSUInteger>((n_pad + 7) / 8), 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

static bool zmxp_encode_pack_copy_dyn_r16(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, bool is_bf16,
    id<MTLBuffer> src_r, id<MTLBuffer> src_i, int src_ld, int src_row0, int src_col0,
    int n_cols, int k_rows, int n_pad, int k_pad, int mode_if_3m,
    id<MTLBuffer> scale_buf, size_t scale_off, id<MTLBuffer> dst_buf) {
    id<MTLComputePipelineState> pso = is_bf16 ? pipes.pso_pack_copy_dyn_r16_bf16 : pipes.pso_pack_copy_dyn_r16_f16;
    if (!pso || !scale_buf) return false;
    ozaki_zmxp_pack_params_t pp = {n_cols, k_rows, n_pad, k_pad, src_ld, src_row0, src_col0, mode_if_3m, 1.0f, 1.0f};
    [enc setComputePipelineState:pso];
    [enc setBuffer:src_r offset:0 atIndex:0];
    [enc setBuffer:src_i offset:0 atIndex:1];
    [enc setBuffer:dst_buf offset:0 atIndex:2];
    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
    [enc setBuffer:scale_buf offset:scale_off atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((k_pad + 31) / 32),
                                          static_cast<NSUInteger>((n_pad + 7) / 8), 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

static bool zmxp_encode_panel_scale_planar_r16(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, bool is_bf16,
    id<MTLBuffer> src_r, id<MTLBuffer> src_i, int src_ld, int src_row0, int src_col0,
    int rows, int cols, bool allow_3m, id<MTLBuffer> scale_buf, size_t scale_off) {
    id<MTLComputePipelineState> p_rm = is_bf16 ? pipes.pso_reduce_max_r16_bf16 : pipes.pso_reduce_max_r16_f16;
    if (!p_rm || !pipes.pso_finalize_scale || !scale_buf) return false;
    ozaki_zmxp_pack_params_t pp = {rows, cols, rows, cols, src_ld, src_row0, src_col0, 0, 1.0f, 1.0f};
    const uint64_t total = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
    const NSUInteger tg_sz = 256u;
    NSUInteger num_tgs = static_cast<NSUInteger>((total + 255ULL) / 256ULL);
    if (num_tgs < 1u) num_tgs = 1u;
    if (num_tgs > 128u) num_tgs = 128u;

    [enc setComputePipelineState:p_rm];
    [enc setBuffer:src_r offset:0 atIndex:0];
    [enc setBuffer:src_i offset:0 atIndex:1];
    [enc setBuffer:scale_buf offset:scale_off atIndex:2];
    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];

    const int prec = is_bf16 ? OZAKI_ZMXP_PREC_BF16 : OZAKI_ZMXP_PREC_FP16;
    ozaki_zmxp_finalize_params_t fp = {zmxp_imbal_bits_for_prec(prec), 0, allow_3m ? 1 : 0, 0};
    [enc setComputePipelineState:pipes.pso_finalize_scale];
    [enc setBuffer:scale_buf offset:scale_off atIndex:0];
    [enc setBytes:&fp length:sizeof(fp) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    return true;
}

static bool zmxp_encode_gemm_3m_r16_dispatch(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, bool is_bf16,
    id<MTLBuffer> a_pack, int a_row_off, int a_plane_rows,
    id<MTLBuffer> b_pack, int b_row_off, int b_plane_rows, int b_aux_plane,
    id<MTLBuffer> cr_buf, id<MTLBuffer> ci_buf, int c_ld, int c_row0, int c_col0,
    int M, int N, int M_pad, int N_pad, int K_pad,
    int conj_b, float alpha_s, float beta, int swizzle_log2) {
    id<MTLComputePipelineState> pso = is_bf16 ? pipes.pso_gemm_3m_r16_bf16 : pipes.pso_gemm_3m_r16_f16;
    if (!pso) return false;
    ozaki_zmxp_gemm_params_t gp = {};
    gp.M = M; gp.N = N; gp.M_pad = M_pad; gp.N_pad = N_pad; gp.K_pad = K_pad;
    gp.c_ld = c_ld; gp.c_row0 = c_row0; gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off; gp.b_row_off = b_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = (beta == 0.0f) ? 0 : ((beta == 1.0f) ? 1 : 2);
    gp.conj_b = conj_b; gp.b_aux_plane = b_aux_plane;
    gp.a_plane_rows = a_plane_rows; gp.b_plane_rows = b_plane_rows;
    gp.alpha_rr = alpha_s; gp.beta = beta;
    const NSUInteger sgw = pso.threadExecutionWidth;
    const NSUInteger gx = static_cast<NSUInteger>(M_pad / pipes.tile.gemm_sn);
    const NSUInteger gy = static_cast<NSUInteger>(N_pad / pipes.tile.gemm_sm);
    [enc setComputePipelineState:pso];
    [enc setBuffer:a_pack offset:0 atIndex:0];
    [enc setBuffer:b_pack offset:0 atIndex:1];
    [enc setBuffer:cr_buf offset:0 atIndex:2];
    [enc setBuffer:ci_buf offset:0 atIndex:3];
    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile.gemm_nsg), 1, 1)];
    return true;
}

static bool zmxp_encode_gemm_4m_r16_dispatch(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, bool is_bf16,
    id<MTLBuffer> a_pack, int a_row_off, int a_plane_rows,
    id<MTLBuffer> b_pack, int b_row_off, int b_plane_rows,
    id<MTLBuffer> cr_buf, id<MTLBuffer> ci_buf, int c_ld, int c_row0, int c_col0,
    int M, int N, int M_pad, int N_pad, int K_pad,
    float a_rr, float a_ii, float a_ri, float a_ir, float beta, int swizzle_log2) {
    id<MTLComputePipelineState> pso = is_bf16 ? pipes.pso_gemm_4m_r16_bf16 : pipes.pso_gemm_4m_r16_f16;
    if (!pso) return false;
    ozaki_zmxp_gemm_params_t gp = {};
    gp.M = M; gp.N = N; gp.M_pad = M_pad; gp.N_pad = N_pad; gp.K_pad = K_pad;
    gp.c_ld = c_ld; gp.c_row0 = c_row0; gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off; gp.b_row_off = b_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = (beta == 0.0f) ? 0 : ((beta == 1.0f) ? 1 : 2);
    gp.a_plane_rows = a_plane_rows; gp.b_plane_rows = b_plane_rows;
    gp.alpha_rr = a_rr; gp.alpha_ii = a_ii; gp.alpha_ri = a_ri; gp.alpha_ir = a_ir; gp.beta = beta;
    const NSUInteger sgw = pso.threadExecutionWidth;
    const NSUInteger gx = static_cast<NSUInteger>(M_pad / pipes.tile.gemm_sn);
    const NSUInteger gy = static_cast<NSUInteger>(N_pad / pipes.tile.gemm_sm);
    [enc setComputePipelineState:pso];
    [enc setBuffer:a_pack offset:0 atIndex:0];
    [enc setBuffer:b_pack offset:0 atIndex:1];
    [enc setBuffer:cr_buf offset:0 atIndex:2];
    [enc setBuffer:ci_buf offset:0 atIndex:3];
    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile.gemm_nsg), 1, 1)];
    return true;
}

static bool zmxp_encode_cherk_3m_r16_dispatch(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, bool is_bf16,
    id<MTLBuffer> l_pack, int a_row_off, int a_plane_rows,
    id<MTLBuffer> cr_buf, id<MTLBuffer> ci_buf, id<MTLBuffer> diag_r_buf,
    int c_ld, int c_row0, int c_col0,
    int N, int N_pad, int K_pad, float alpha_s, float beta, int swizzle_log2) {
    id<MTLComputePipelineState> pso = is_bf16 ? pipes.pso_cherk_3m_r16_bf16 : pipes.pso_cherk_3m_r16_f16;
    if (!pso || !diag_r_buf) return false;
    ozaki_zmxp_gemm_params_t gp = {};
    gp.M = N; gp.N = N; gp.M_pad = N_pad; gp.N_pad = N_pad; gp.K_pad = K_pad;
    gp.c_ld = c_ld; gp.c_row0 = c_row0; gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off; gp.b_row_off = a_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = (beta == 0.0f) ? 0 : ((beta == 1.0f) ? 1 : 2);
    gp.a_plane_rows = a_plane_rows; gp.b_plane_rows = a_plane_rows;
    gp.alpha_rr = alpha_s; gp.beta = beta;
    const NSUInteger sgw = pso.threadExecutionWidth;
    [enc setComputePipelineState:pso];
    [enc setBuffer:l_pack offset:0 atIndex:0];
    [enc setBuffer:cr_buf offset:0 atIndex:1];
    [enc setBuffer:ci_buf offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc setBuffer:diag_r_buf offset:0 atIndex:4];
    [enc dispatchThreadgroups:zmxp_herk_grid(pipes.tile, N_pad)
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile.herk_nsg), 1, 1)];
    return true;
}

static bool zmxp_encode_cherk_4m_r16_dispatch(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, bool is_bf16,
    id<MTLBuffer> l_pack, int a_row_off, int a_plane_rows,
    id<MTLBuffer> cr_buf, id<MTLBuffer> ci_buf, id<MTLBuffer> diag_r_buf,
    int c_ld, int c_row0, int c_col0,
    int N, int N_pad, int K_pad, float a_rr, float a_ii, float a_ir, float beta, int swizzle_log2) {
    id<MTLComputePipelineState> pso = is_bf16 ? pipes.pso_cherk_4m_r16_bf16 : pipes.pso_cherk_4m_r16_f16;
    if (!pso || !diag_r_buf) return false;
    ozaki_zmxp_gemm_params_t gp = {};
    gp.M = N; gp.N = N; gp.M_pad = N_pad; gp.N_pad = N_pad; gp.K_pad = K_pad;
    gp.c_ld = c_ld; gp.c_row0 = c_row0; gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off; gp.b_row_off = a_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = (beta == 0.0f) ? 0 : ((beta == 1.0f) ? 1 : 2);
    gp.a_plane_rows = a_plane_rows; gp.b_plane_rows = a_plane_rows;
    gp.alpha_rr = a_rr; gp.alpha_ii = a_ii; gp.alpha_ir = a_ir; gp.beta = beta;
    const NSUInteger sgw = pso.threadExecutionWidth;
    [enc setComputePipelineState:pso];
    [enc setBuffer:l_pack offset:0 atIndex:0];
    [enc setBuffer:cr_buf offset:0 atIndex:1];
    [enc setBuffer:ci_buf offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc setBuffer:diag_r_buf offset:0 atIndex:4];
    [enc dispatchThreadgroups:zmxp_herk_grid(pipes.tile, N_pad)
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile.herk_nsg), 1, 1)];
    return true;
}

/* O(jb) cycle decomposition for GPU SIMDgroup-per-column planar CLASWP. */
struct ZmxpLaswpCycleBuilder {
    std::vector<int> perm;
    std::vector<uint8_t> seen;
    std::vector<int> touched;
    std::vector<uint32_t> offsets;
    std::vector<uint32_t> rows;

    void init(int N) {
        perm.resize(static_cast<size_t>(N));
        seen.assign(static_cast<size_t>(N), 0u);
        for (int i = 0; i < N; ++i) perm[static_cast<size_t>(i)] = i;
        touched.reserve(4096);
        offsets.reserve(2048);
        rows.reserve(4096);
    }

    uint32_t build(int k1, int k2, const int *ipiv) {
        touched.clear();
        offsets.clear();
        rows.clear();
        for (int i = k1; i < k2; ++i) {
            const int p = ipiv[i];
            if (p == i) continue;
            if (!seen[static_cast<size_t>(i)]) {
                seen[static_cast<size_t>(i)] = 1u;
                touched.push_back(i);
            }
            if (!seen[static_cast<size_t>(p)]) {
                seen[static_cast<size_t>(p)] = 1u;
                touched.push_back(p);
            }
            std::swap(perm[static_cast<size_t>(i)], perm[static_cast<size_t>(p)]);
        }
        offsets.push_back(0u);
        for (int r0 : touched) {
            if (seen[static_cast<size_t>(r0)] == 2u) continue;
            if (perm[static_cast<size_t>(r0)] == r0) {
                seen[static_cast<size_t>(r0)] = 2u;
                continue;
            }
            int cur = r0;
            while (seen[static_cast<size_t>(cur)] != 2u) {
                seen[static_cast<size_t>(cur)] = 2u;
                rows.push_back(static_cast<uint32_t>(cur));
                cur = perm[static_cast<size_t>(cur)];
            }
            offsets.push_back(static_cast<uint32_t>(rows.size()));
        }
        for (int r : touched) {
            perm[static_cast<size_t>(r)] = r;
            seen[static_cast<size_t>(r)] = 0u;
        }
        return static_cast<uint32_t>(offsets.size() - 1u);
    }
};

static bool zmxp_encode_laswp_col_r16(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, bool is_bf16,
    id<MTLBuffer> cr_buf, id<MTLBuffer> ci_buf, int ld,
    int first_col, int first_cnt, int second_col, int second_cnt,
    uint32_t cycle_count,
    id<MTLBuffer> off_buf, id<MTLBuffer> rows_buf,
    id<MTLBuffer> diag_r_buf, id<MTLBuffer> diag_i_buf) {
    const uint32_t total_cols = static_cast<uint32_t>(std::max(0, first_cnt) + std::max(0, second_cnt));
    if (total_cols == 0u || cycle_count == 0u) return true;
    id<MTLComputePipelineState> pso = is_bf16 ? pipes.pso_laswp_r16_bf16 : pipes.pso_laswp_r16_f16;
    if (!pso || !off_buf || !rows_buf || !diag_r_buf || !diag_i_buf) return false;
    ozaki_zmxp_laswp_params_t lp = {
        static_cast<uint32_t>(ld),
        static_cast<uint32_t>(first_col),
        static_cast<uint32_t>(std::max(0, first_cnt)),
        static_cast<uint32_t>(second_col),
        total_cols,
        cycle_count
    };
    const NSUInteger sgw = std::max<NSUInteger>(pso.threadExecutionWidth, 1u);
    const NSUInteger sgs_per_tg = 4u;
    const NSUInteger groups = static_cast<NSUInteger>((total_cols + sgs_per_tg - 1u) / sgs_per_tg);
    [enc setComputePipelineState:pso];
    [enc setBuffer:cr_buf offset:0 atIndex:0];
    [enc setBuffer:ci_buf offset:0 atIndex:1];
    [enc setBuffer:off_buf offset:0 atIndex:2];
    [enc setBuffer:rows_buf offset:0 atIndex:3];
    [enc setBytes:&lp length:sizeof(lp) atIndex:4];
    [enc setBuffer:diag_r_buf offset:0 atIndex:5];
    [enc setBuffer:diag_i_buf offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(sgw * sgs_per_tg, 1, 1)];
    return true;
}

/* Split lean 2-scale conditional GEMM dispatch: dispatches razor-sharp 3m_cond2 + 4m_cond2
 * back-to-back in the same encoder (0 B TGEM, zero merged-branch register bloat!). */
static bool zmxp_encode_gemm_cond2_r16_dispatch(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, bool is_bf16,
    id<MTLBuffer> a_pack, int a_row_off, int a_plane_rows,
    id<MTLBuffer> b_pack, int b_row_off, int b_plane_rows, int b_aux_plane,
    id<MTLBuffer> cr_buf, id<MTLBuffer> ci_buf, int c_ld, int c_row0, int c_col0,
    int M, int N, int M_pad, int N_pad, int K_pad,
    int conj_b, int dyn_mask,
    float a_rr, float a_ii, float a_ri, float a_ir, float beta, int swizzle_log2,
    id<MTLBuffer> scale_buf, size_t sc_a_off, size_t sc_b_off) {
    id<MTLComputePipelineState> p3 = is_bf16 ? pipes.pso_gemm_3m_cond2_r16_bf16 : pipes.pso_gemm_3m_cond2_r16_f16;
    id<MTLComputePipelineState> p4 = is_bf16 ? pipes.pso_gemm_4m_cond2_r16_bf16 : pipes.pso_gemm_4m_cond2_r16_f16;
    if (!p3 || !p4 || !scale_buf) return false;
    ozaki_zmxp_gemm_params_t gp = {};
    gp.M = M; gp.N = N; gp.M_pad = M_pad; gp.N_pad = N_pad; gp.K_pad = K_pad;
    gp.c_ld = c_ld; gp.c_row0 = c_row0; gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off; gp.b_row_off = b_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = (beta == 0.0f) ? 0 : ((beta == 1.0f) ? 1 : 2);
    gp.conj_b = conj_b; gp.use_dyn_scale = dyn_mask;
    gp.b_aux_plane = b_aux_plane; gp.a_plane_rows = a_plane_rows; gp.b_plane_rows = b_plane_rows;
    gp.alpha_rr = a_rr; gp.alpha_ii = a_ii; gp.alpha_ri = a_ri; gp.alpha_ir = a_ir; gp.beta = beta;
    const NSUInteger gx = static_cast<NSUInteger>(M_pad / pipes.tile.gemm_sn);
    const NSUInteger gy = static_cast<NSUInteger>(N_pad / pipes.tile.gemm_sm);
    const NSUInteger sgw3 = p3.threadExecutionWidth;
    [enc setComputePipelineState:p3];
    [enc setBuffer:a_pack offset:0 atIndex:0];
    [enc setBuffer:b_pack offset:0 atIndex:1];
    [enc setBuffer:cr_buf offset:0 atIndex:2];
    [enc setBuffer:ci_buf offset:0 atIndex:3];
    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
    [enc setBuffer:scale_buf offset:sc_a_off atIndex:5];
    [enc setBuffer:scale_buf offset:sc_b_off atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(sgw3 * static_cast<NSUInteger>(pipes.tile.gemm_nsg), 1, 1)];

    const NSUInteger sgw4 = p4.threadExecutionWidth;
    [enc setComputePipelineState:p4];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(sgw4 * static_cast<NSUInteger>(pipes.tile.gemm_nsg), 1, 1)];
    return true;
}

/* Split lean conditional CHERK dispatch: 0 B TGEM 2-accum 3m_cond + 4m_cond! */
static bool zmxp_encode_cherk_cond_r16_dispatch(
    id<MTLComputeCommandEncoder> enc, const ZmxpMetalPipelines &pipes, bool is_bf16,
    id<MTLBuffer> l_pack, int a_row_off, int a_plane_rows,
    id<MTLBuffer> cr_buf, id<MTLBuffer> ci_buf, id<MTLBuffer> diag_r_buf,
    int c_ld, int c_row0, int c_col0,
    int N, int N_pad, int K_pad, int use_dyn_scale,
    float alpha_sign, float beta, int swizzle_log2,
    id<MTLBuffer> scale_buf, size_t scale_off) {
    id<MTLComputePipelineState> p3 = is_bf16 ? pipes.pso_cherk_3m_cond_r16_bf16 : pipes.pso_cherk_3m_cond_r16_f16;
    id<MTLComputePipelineState> p4 = is_bf16 ? pipes.pso_cherk_4m_cond_r16_bf16 : pipes.pso_cherk_4m_cond_r16_f16;
    if (!p3 || !p4 || !scale_buf || !diag_r_buf) return false;
    ozaki_zmxp_gemm_params_t gp = {};
    gp.M = N; gp.N = N; gp.M_pad = N_pad; gp.N_pad = N_pad; gp.K_pad = K_pad;
    gp.c_ld = c_ld; gp.c_row0 = c_row0; gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off; gp.b_row_off = a_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = (beta == 0.0f) ? 0 : ((beta == 1.0f) ? 1 : 2);
    gp.use_dyn_scale = use_dyn_scale;
    gp.a_plane_rows = a_plane_rows; gp.b_plane_rows = a_plane_rows;
    gp.alpha_rr = alpha_sign; gp.alpha_ii = alpha_sign; gp.alpha_ir = alpha_sign; gp.beta = beta;
    const MTLSize grid = zmxp_herk_grid(pipes.tile, N_pad);
    const NSUInteger sgw3 = p3.threadExecutionWidth;
    [enc setComputePipelineState:p3];
    [enc setBuffer:l_pack offset:0 atIndex:0];
    [enc setBuffer:cr_buf offset:0 atIndex:1];
    [enc setBuffer:ci_buf offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc setBuffer:scale_buf offset:scale_off atIndex:4];
    [enc setBuffer:diag_r_buf offset:0 atIndex:5];
    [enc dispatchThreadgroups:grid
        threadsPerThreadgroup:MTLSizeMake(sgw3 * static_cast<NSUInteger>(pipes.tile.herk_nsg), 1, 1)];

    const NSUInteger sgw4 = p4.threadExecutionWidth;
    [enc setComputePipelineState:p4];
    [enc dispatchThreadgroups:grid
        threadsPerThreadgroup:MTLSizeMake(sgw4 * static_cast<NSUInteger>(pipes.tile.herk_nsg), 1, 1)];
    return true;
}

/* ============================================================================
 * 4. CPU Planar FP32 Complex Primitives (Directly on Ar_f32, Ai_f32)
 *    Reuses shared ozaki_cpu_sme_neon_sgemm (4.07 TF on M5 Pro!) & team pool.
 * ============================================================================ */

static inline int zmxp_split_half_aligned(int n, int align) {
    const int half = n / 2;
    const int aligned = ((half + align - 1) / align) * align;
    return (aligned > 0 && aligned < n) ? aligned : half;
}

/* Helper for guarded 3M Karatsuba CPU planar FP32 GEMM (3 SME SGEMMs instead of 4 = -25% FLOPs!). */
struct ZmxpCpu3mBuildCtx {
    int rows, cols, ld;
    const float *Xr, *Xi;
    float *Xp;
    int ldp;
    bool sub_imag;
    float t_mr[kZmxpAllTeamMax];
    float t_mi[kZmxpAllTeamMax];
    int t_bad[kZmxpAllTeamMax];
};

static void zmxp_cpu_3m_build_sum_worker(int tid, int nthreads, void *opaque) {
    ZmxpCpu3mBuildCtx *ctx = static_cast<ZmxpCpu3mBuildCtx *>(opaque);
    const int c0 = (ctx->cols * tid) / nthreads;
    const int c1 = (ctx->cols * (tid + 1)) / nthreads;
    const size_t ld = static_cast<size_t>(ctx->ld);
    const size_t ldp = static_cast<size_t>(ctx->ldp);
    const int rows = ctx->rows;
    const bool sub = ctx->sub_imag;
    float mr = 0.0f, mi = 0.0f;
    int bad = 0;
    for (int c = c0; c < c1; ++c) {
        const float *sr = ctx->Xr + static_cast<size_t>(c) * ld;
        const float *si = ctx->Xi + static_cast<size_t>(c) * ld;
        float *dp = ctx->Xp + static_cast<size_t>(c) * ldp;
        int r = 0;
#if defined(__APPLE__) && defined(__aarch64__)
        float32x4_t vmr = vdupq_n_f32(0.0f), vmi = vdupq_n_f32(0.0f);
        const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
        uint32x4_t vbad = vdupq_n_u32(0u);
        if (sub) {
            for (; r + 3 < rows; r += 4) {
                const float32x4_t vr = vld1q_f32(sr + r);
                const float32x4_t vi = vld1q_f32(si + r);
                vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vr), exp_m), exp_m));
                vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vi), exp_m), exp_m));
                vmr = vmaxnmq_f32(vmr, vabsq_f32(vr));
                vmi = vmaxnmq_f32(vmi, vabsq_f32(vi));
                vst1q_f32(dp + r, vsubq_f32(vr, vi));
            }
        } else {
            for (; r + 3 < rows; r += 4) {
                const float32x4_t vr = vld1q_f32(sr + r);
                const float32x4_t vi = vld1q_f32(si + r);
                vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vr), exp_m), exp_m));
                vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vi), exp_m), exp_m));
                vmr = vmaxnmq_f32(vmr, vabsq_f32(vr));
                vmi = vmaxnmq_f32(vmi, vabsq_f32(vi));
                vst1q_f32(dp + r, vaddq_f32(vr, vi));
            }
        }
        if (vmaxvq_u32(vbad) != 0u) bad = 1;
        mr = std::fmax(mr, vmaxnmvq_f32(vmr));
        mi = std::fmax(mi, vmaxnmvq_f32(vmi));
#endif
        for (; r < rows; ++r) {
            const float vr = sr[r], vi = si[r];
            if (!std::isfinite(vr) || !std::isfinite(vi)) bad = 1;
            const float ar = std::fabs(vr), ai = std::fabs(vi);
            if (ar > mr) mr = ar;
            if (ai > mi) mi = ai;
            dp[r] = sub ? (vr - vi) : (vr + vi);
        }
    }
    ctx->t_mr[tid] = mr;
    ctx->t_mi[tid] = mi;
    ctx->t_bad[tid] = bad;
}

struct ZmxpCpu3mCombineCtx {
    int M, N, ldc, ldt;
    float s_re, s_im;
    bool overwrite_c;
    const float *T;
    float *Cr, *Ci;
};

static void zmxp_cpu_3m_combine_worker(int tid, int nthreads, void *opaque) {
    const ZmxpCpu3mCombineCtx *ctx = static_cast<const ZmxpCpu3mCombineCtx *>(opaque);
    const int c0 = (ctx->N * tid) / nthreads;
    const int c1 = (ctx->N * (tid + 1)) / nthreads;
    const size_t ldc = static_cast<size_t>(ctx->ldc);
    const size_t ldt = static_cast<size_t>(ctx->ldt);
    const int M = ctx->M;
    const float sre = ctx->s_re, sim = ctx->s_im;
    const bool ow = ctx->overwrite_c;
    for (int c = c0; c < c1; ++c) {
        const float *tc = ctx->T + static_cast<size_t>(c) * ldt;
        float *cr = ctx->Cr + static_cast<size_t>(c) * ldc;
        float *ci = ctx->Ci + static_cast<size_t>(c) * ldc;
        int r = 0;
#if defined(__APPLE__) && defined(__aarch64__)
        const float32x4_t vsr = vdupq_n_f32(sre);
        const float32x4_t vsi = vdupq_n_f32(sim);
        if (ow) {
            for (; r + 3 < M; r += 4) {
                const float32x4_t tv = vld1q_f32(tc + r);
                vst1q_f32(cr + r, vmulq_f32(tv, vsr));
                vst1q_f32(ci + r, vmulq_f32(tv, vsi));
            }
        } else {
            for (; r + 3 < M; r += 4) {
                const float32x4_t tv = vld1q_f32(tc + r);
                vst1q_f32(cr + r, vfmaq_f32(vld1q_f32(cr + r), tv, vsr));
                vst1q_f32(ci + r, vfmaq_f32(vld1q_f32(ci + r), tv, vsi));
            }
        }
#endif
        if (ow) {
            for (; r < M; ++r) {
                const float tv = tc[r];
                cr[r] = sre * tv;
                ci[r] = sim * tv;
            }
        } else {
            for (; r < M; ++r) {
                const float tv = tc[r];
                cr[r] += sre * tv;
                ci[r] += sim * tv;
            }
        }
    }
}

static inline int zmxp_panel_team_size(void) {
    const int env_t = zmxp_parse_pos_env_int("OZAKI_ZMXP_PANEL_TEAM", 1, kZmxpAllTeamMax);
    if (env_t > 0) return env_t;
    return kZmxpPanelTeamMax;
}

/* Planar FP32 complex GEMM: (Cr, Ci) = beta*(Cr, Ci) + sign * op(A) * op(B)
 * Uses M-tiled guarded 3M Karatsuba (-25% SME SGEMM FLOPs, SLC-capped <= 8 MB!) for both
 * A * B (LU panels & CTRTRI) and A * B^H (Cholesky panels), with exact 4M fallback. */
static int zmxp_cgemm_cpu_planar(
    int trans_a, int trans_b, bool conj_b,
    int M, int N, int K,
    float sign_alpha,
    const float *Ar, const float *Ai, int lda,
    const float *Br, const float *Bi, int ldb,
    float beta, float *Cr, float *Ci, int ldc) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;

    const bool is_nn = (trans_a == OZAKI_CPU_NO_TRANS && trans_b == OZAKI_CPU_NO_TRANS && !conj_b);
    const bool is_nh = (trans_a == OZAKI_CPU_NO_TRANS && trans_b == OZAKI_CPU_TRANS && conj_b);
    if ((is_nn || is_nh) &&
        (beta == 1.0f || beta == 0.0f) &&
        M >= 128 && N >= 128 && K >= 128 &&
        static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * static_cast<uint64_t>(K) >= 2097152ULL) {
        const int b_rows = is_nh ? N : K;
        const int b_cols = is_nh ? K : N;
        const int ldp_b = ((b_rows + 15) & ~15);
        const size_t sz_b = static_cast<size_t>(ldp_b) * static_cast<size_t>(b_cols);
        /* Cap CPU 3M scratch to <= 8 MB (2M floats) so concurrent CPU panel GEMMs
         * NEVER evict GPU B_pack from Apple Silicon's shared SLC! M-tiling keeps
         * even 16064 x 320 x 320 LU panels in 3M (-25% FLOPs) while staying SLC-hot! */
        constexpr size_t kMaxCpu3mFloats = 2ULL * 1024ULL * 1024ULL;
        const size_t per_row = static_cast<size_t>(K) + static_cast<size_t>(N);
        if (sz_b <= kMaxCpu3mFloats / 2u && per_row > 0u) {
            const size_t avail = kMaxCpu3mFloats - sz_b;
            int m_blk = static_cast<int>(std::min<size_t>(static_cast<size_t>(M), avail / per_row));
            if (m_blk < M) {
                m_blk = (m_blk / 64) * 64;
            }
            if (m_blk >= 128) {
                const int ldp_a = ((m_blk + 15) & ~15);
                const size_t sz_a = static_cast<size_t>(ldp_a) * static_cast<size_t>(K);
                const size_t sz_t = static_cast<size_t>(ldp_a) * static_cast<size_t>(N);
                thread_local std::vector<float> tl_buf;
                if (tl_buf.size() < sz_b + sz_a + sz_t) {
                    tl_buf.resize(sz_b + sz_a + sz_t);
                }
                float *Bp = tl_buf.data();
                float *Ap = Bp + sz_b;
                float *T  = Ap + sz_a;
                const int aux_team = zmxp_panel_team_size();

                auto build_and_check = [aux_team](int rows, int cols, int ld, const float *Xr, const float *Xi,
                                                  float *Xp, int ldp, bool sub_imag) -> bool {
                    ZmxpCpu3mBuildCtx bc = {};
                    bc.rows = rows; bc.cols = cols; bc.ld = ld;
                    bc.Xr = Xr; bc.Xi = Xi; bc.Xp = Xp; bc.ldp = ldp;
                    bc.sub_imag = sub_imag;
                    const int nw = (static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) >= 32768ULL)
                        ? zmxp_run_team_or_gcd(aux_team, zmxp_cpu_3m_build_sum_worker, &bc)
                        : (zmxp_cpu_3m_build_sum_worker(0, 1, &bc), 1);
                    float mr = 0.0f, mi = 0.0f;
                    for (int t = 0; t < nw; ++t) {
                        if (bc.t_bad[t]) return false;
                        if (bc.t_mr[t] > mr) mr = bc.t_mr[t];
                        if (bc.t_mi[t] > mi) mi = bc.t_mi[t];
                    }
                    if (!(mr > 0.0f) || !(mi > 0.0f)) return false;
                    int er = 0, ei = 0;
                    (void)std::frexpf(mr, &er);
                    (void)std::frexpf(mi, &ei);
                    const int diff = (er >= ei) ? (er - ei) : (ei - er);
                    return diff <= 10;
                };

                if (build_and_check(b_rows, b_cols, ldb, Br, Bi, Bp, ldp_b, is_nh)) {
                    const float p2_re = is_nh ? sign_alpha : -sign_alpha;
                    const float p2_im = is_nh ? sign_alpha : -sign_alpha;
                    for (int m0 = 0; m0 < M; m0 += m_blk) {
                        const int mb = std::min(m_blk, M - m0);
                        const int ldp_m = ((mb + 15) & ~15);
                        if (mb >= 64 && build_and_check(mb, K, lda, Ar + m0, Ai + m0, Ap, ldp_m, false)) {
                            /* P1 = Ar * op(Br) -> Cr = beta*Cr + s*P1, Ci = beta*Ci - s*P1 */
                            if (ozaki_cpu_sme_neon_sgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, trans_b,
                                                         mb, N, K, 1.0f, Ar + m0, lda, Br, ldb, 0.0f, T, ldp_m) != 0) return 1;
                            ZmxpCpu3mCombineCtx cc1 = {mb, N, ldc, ldp_m, sign_alpha, -sign_alpha, (beta == 0.0f), T, Cr + m0, Ci + m0};
                            zmxp_run_team_or_gcd(aux_team, zmxp_cpu_3m_combine_worker, &cc1);

                            /* P2 = Ai * op(Bi) -> NN: Cr -= s*P2, Ci -= s*P2; NH: Cr += s*P2, Ci += s*P2 */
                            if (ozaki_cpu_sme_neon_sgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, trans_b,
                                                         mb, N, K, 1.0f, Ai + m0, lda, Bi, ldb, 0.0f, T, ldp_m) != 0) return 1;
                            ZmxpCpu3mCombineCtx cc2 = {mb, N, ldc, ldp_m, p2_re, p2_im, false, T, Cr + m0, Ci + m0};
                            zmxp_run_team_or_gcd(aux_team, zmxp_cpu_3m_combine_worker, &cc2);

                            /* P3 = Ap * op(Bp) -> Ci += s*P3 directly! */
                            if (ozaki_cpu_sme_neon_sgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, trans_b,
                                                         mb, N, K, sign_alpha, Ap, ldp_m, Bp, ldp_b, 1.0f, Ci + m0, ldc) != 0) return 1;
                        } else {
                            /* Exact 4M fallback for this imbalanced/tail M-tile. */
                            const float s_rr = sign_alpha;
                            const float s_ii = conj_b ? sign_alpha : -sign_alpha;
                            const float s_ri = conj_b ? -sign_alpha : sign_alpha;
                            const float s_ir = sign_alpha;
                            if (ozaki_cpu_sme_neon_sgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, trans_b,
                                                         mb, N, K, s_rr, Ar + m0, lda, Br, ldb, beta, Cr + m0, ldc) != 0) return 1;
                            if (ozaki_cpu_sme_neon_sgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, trans_b,
                                                         mb, N, K, s_ii, Ai + m0, lda, Bi, ldb, 1.0f, Cr + m0, ldc) != 0) return 1;
                            if (ozaki_cpu_sme_neon_sgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, trans_b,
                                                         mb, N, K, s_ri, Ar + m0, lda, Bi, ldb, beta, Ci + m0, ldc) != 0) return 1;
                            if (ozaki_cpu_sme_neon_sgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, trans_b,
                                                         mb, N, K, s_ir, Ai + m0, lda, Br, ldb, 1.0f, Ci + m0, ldc) != 0) return 1;
                        }
                    }
                    return 0;
                }
            }
        }
    }

    const float s_rr = sign_alpha;
    const float s_ii = conj_b ? sign_alpha : -sign_alpha;
    const float s_ri = conj_b ? -sign_alpha : sign_alpha;
    const float s_ir = sign_alpha;
    if (ozaki_cpu_sme_neon_sgemm(OZAKI_CPU_COL_MAJOR, trans_a, trans_b, M, N, K,
                                 s_rr, Ar, lda, Br, ldb, beta, Cr, ldc) != 0) return 1;
    if (ozaki_cpu_sme_neon_sgemm(OZAKI_CPU_COL_MAJOR, trans_a, trans_b, M, N, K,
                                 s_ii, Ai, lda, Bi, ldb, 1.0f, Cr, ldc) != 0) return 1;
    if (ozaki_cpu_sme_neon_sgemm(OZAKI_CPU_COL_MAJOR, trans_a, trans_b, M, N, K,
                                 s_ri, Ar, lda, Bi, ldb, beta, Ci, ldc) != 0) return 1;
    if (ozaki_cpu_sme_neon_sgemm(OZAKI_CPU_COL_MAJOR, trans_a, trans_b, M, N, K,
                                 s_ir, Ai, lda, Br, ldb, 1.0f, Ci, ldc) != 0) return 1;
    return 0;
}

/* ---- Active-Compacted Planar CLASWP (FP32 & 2-Byte u16: 0.0ms when no pivots!) ---- */
template <typename ElemT>
struct ZmxpClaswpT {
    ElemT *Ar;
    ElemT *Ai;
    size_t n_sz;
    size_t ld;
    int nsw;
    const int *sw_i;
    const int *sw_p;
};

template <typename ElemT>
static void zmxp_claswp_t_range(
    size_t c0, size_t c1, ElemT *Ar, ElemT *Ai, size_t ld,
    int nsw, const int *sw_i, const int *sw_p) {
    for (size_t c = c0; c < c1; ++c) {
        ElemT *cr = Ar + c * ld;
        ElemT *ci = Ai + c * ld;
        for (int s = 0; s < nsw; ++s) {
            const int i = sw_i[s];
            const int p = sw_p[s];
            const ElemT tr = cr[i]; cr[i] = cr[p]; cr[p] = tr;
            const ElemT ti = ci[i]; ci[i] = ci[p]; ci[p] = ti;
        }
    }
}

template <typename ElemT>
static void zmxp_claswp_t_worker(int tid, int nthreads, void *opaque) {
    const ZmxpClaswpT<ElemT> *ctx = static_cast<const ZmxpClaswpT<ElemT> *>(opaque);
    const size_t c0 = (ctx->n_sz * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads);
    const size_t c1 = (ctx->n_sz * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads);
    if (c0 < c1) {
        zmxp_claswp_t_range(c0, c1, ctx->Ar, ctx->Ai, ctx->ld, ctx->nsw, ctx->sw_i, ctx->sw_p);
    }
}

template <typename ElemT>
static void zmxp_claswp_t(int n, ElemT *Ar, ElemT *Ai, int ld, int k1, int k2, const int *ipiv) {
    if (n <= 0 || k1 >= k2) return;
    const int span = k2 - k1;
    int st_i[1024], st_p[1024];
    std::vector<int> hp_i, hp_p;
    int *sw_i = st_i;
    int *sw_p = st_p;
    if (span > 1024) {
        hp_i.resize(static_cast<size_t>(span));
        hp_p.resize(static_cast<size_t>(span));
        sw_i = hp_i.data();
        sw_p = hp_p.data();
    }
    int nsw = 0;
    for (int i = k1; i < k2; ++i) {
        const int p = ipiv[i];
        if (p != i) {
            sw_i[nsw] = i;
            sw_p[nsw] = p;
            ++nsw;
        }
    }
    if (nsw == 0) return;

    const size_t n_sz = static_cast<size_t>(n);
    const size_t ld_sz = static_cast<size_t>(ld);
    if (static_cast<uint64_t>(n) * static_cast<uint64_t>(nsw) >= 16384ULL && n >= 32) {
        ZmxpClaswpT<ElemT> ctx = {Ar, Ai, n_sz, ld_sz, nsw, sw_i, sw_p};
        zmxp_run_team_or_gcd(kZmxpAllTeamMax, zmxp_claswp_t_worker<ElemT>, &ctx);
        return;
    }
    zmxp_claswp_t_range(0u, n_sz, Ar, Ai, ld_sz, nsw, sw_i, sw_p);
}

static void zmxp_claswp(int n, float *Ar, float *Ai, int ld, int k1, int k2, const int *ipiv) {
    zmxp_claswp_t<float>(n, Ar, Ai, ld, k1, k2, ipiv);
}

static void zmxp_claswp_u16(int n, uint16_t *Ar, uint16_t *Ai, int ld, int k1, int k2, const int *ipiv) {
    zmxp_claswp_t<uint16_t>(n, Ar, Ai, ld, k1, k2, ipiv);
}

/* ---- Planar CTRSM Left Lower Unit ---- */
static void zmxp_ctrsm_left_leaf_range(
    int m, size_t c0, size_t c1, const float *lpr, const float *lpi,
    float *Br, float *Bi, size_t ldb) {
    const size_t m_sz = static_cast<size_t>(m);
    float tr[4][kZmxpTrsmLeftBlock];
    float ti[4][kZmxpTrsmLeftBlock];
    size_t c = c0;
    for (; c + 3u < c1; c += 4u) {
        float *br0 = Br + (c + 0u) * ldb, *bi0 = Bi + (c + 0u) * ldb;
        float *br1 = Br + (c + 1u) * ldb, *bi1 = Bi + (c + 1u) * ldb;
        float *br2 = Br + (c + 2u) * ldb, *bi2 = Bi + (c + 2u) * ldb;
        float *br3 = Br + (c + 3u) * ldb, *bi3 = Bi + (c + 3u) * ldb;
        std::memcpy(tr[0], br0, m_sz * sizeof(float)); std::memcpy(ti[0], bi0, m_sz * sizeof(float));
        std::memcpy(tr[1], br1, m_sz * sizeof(float)); std::memcpy(ti[1], bi1, m_sz * sizeof(float));
        std::memcpy(tr[2], br2, m_sz * sizeof(float)); std::memcpy(ti[2], bi2, m_sz * sizeof(float));
        std::memcpy(tr[3], br3, m_sz * sizeof(float)); std::memcpy(ti[3], bi3, m_sz * sizeof(float));
        for (int k = 0; k < m; ++k) {
            const float *lkr = lpr + static_cast<size_t>(k) * m_sz;
            const float *lki = lpi + static_cast<size_t>(k) * m_sz;
            const float sr0 = tr[0][k], si0 = ti[0][k];
            const float sr1 = tr[1][k], si1 = ti[1][k];
            const float sr2 = tr[2][k], si2 = ti[2][k];
            const float sr3 = tr[3][k], si3 = ti[3][k];
            int i = k + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vr0 = vdupq_n_f32(sr0), vi0 = vdupq_n_f32(si0);
            const float32x4_t vr1 = vdupq_n_f32(sr1), vi1 = vdupq_n_f32(si1);
            const float32x4_t vr2 = vdupq_n_f32(sr2), vi2 = vdupq_n_f32(si2);
            const float32x4_t vr3 = vdupq_n_f32(sr3), vi3 = vdupq_n_f32(si3);
            for (; i + 3 < m; i += 4) {
                const float32x4_t lr = vld1q_f32(lkr + i);
                const float32x4_t li = vld1q_f32(lki + i);
                vst1q_f32(tr[0] + i, vfmaq_f32(vfmsq_f32(vld1q_f32(tr[0] + i), lr, vr0), li, vi0));
                vst1q_f32(ti[0] + i, vfmsq_f32(vfmsq_f32(vld1q_f32(ti[0] + i), lr, vi0), li, vr0));
                vst1q_f32(tr[1] + i, vfmaq_f32(vfmsq_f32(vld1q_f32(tr[1] + i), lr, vr1), li, vi1));
                vst1q_f32(ti[1] + i, vfmsq_f32(vfmsq_f32(vld1q_f32(ti[1] + i), lr, vi1), li, vr1));
                vst1q_f32(tr[2] + i, vfmaq_f32(vfmsq_f32(vld1q_f32(tr[2] + i), lr, vr2), li, vi2));
                vst1q_f32(ti[2] + i, vfmsq_f32(vfmsq_f32(vld1q_f32(ti[2] + i), lr, vi2), li, vr2));
                vst1q_f32(tr[3] + i, vfmaq_f32(vfmsq_f32(vld1q_f32(tr[3] + i), lr, vr3), li, vi3));
                vst1q_f32(ti[3] + i, vfmsq_f32(vfmsq_f32(vld1q_f32(ti[3] + i), lr, vi3), li, vr3));
            }
#endif
            for (; i < m; ++i) {
                const float lr = lkr[i], li = lki[i];
                tr[0][i] -= (lr * sr0 - li * si0); ti[0][i] -= (lr * si0 + li * sr0);
                tr[1][i] -= (lr * sr1 - li * si1); ti[1][i] -= (lr * si1 + li * sr1);
                tr[2][i] -= (lr * sr2 - li * si2); ti[2][i] -= (lr * si2 + li * sr2);
                tr[3][i] -= (lr * sr3 - li * si3); ti[3][i] -= (lr * si3 + li * sr3);
            }
        }
        std::memcpy(br0, tr[0], m_sz * sizeof(float)); std::memcpy(bi0, ti[0], m_sz * sizeof(float));
        std::memcpy(br1, tr[1], m_sz * sizeof(float)); std::memcpy(bi1, ti[1], m_sz * sizeof(float));
        std::memcpy(br2, tr[2], m_sz * sizeof(float)); std::memcpy(bi2, ti[2], m_sz * sizeof(float));
        std::memcpy(br3, tr[3], m_sz * sizeof(float)); std::memcpy(bi3, ti[3], m_sz * sizeof(float));
    }
    for (; c < c1; ++c) {
        float *brc = Br + c * ldb, *bic = Bi + c * ldb;
        std::memcpy(tr[0], brc, m_sz * sizeof(float)); std::memcpy(ti[0], bic, m_sz * sizeof(float));
        for (int k = 0; k < m; ++k) {
            const float sr = tr[0][k], si = ti[0][k];
            if (sr == 0.0f && si == 0.0f) continue;
            const float *lkr = lpr + static_cast<size_t>(k) * m_sz;
            const float *lki = lpi + static_cast<size_t>(k) * m_sz;
            for (int i = k + 1; i < m; ++i) {
                tr[0][i] -= (lkr[i] * sr - lki[i] * si);
                ti[0][i] -= (lkr[i] * si + lki[i] * sr);
            }
        }
        std::memcpy(brc, tr[0], m_sz * sizeof(float)); std::memcpy(bic, ti[0], m_sz * sizeof(float));
    }
}

struct ZmxpCtrsmLeftCtx {
    int m;
    size_t n_sz;
    const float *lpr;
    const float *lpi;
    float *Br;
    float *Bi;
    size_t ldb;
};

static void zmxp_ctrsm_left_worker(int tid, int nthreads, void *opaque) {
    const ZmxpCtrsmLeftCtx *ctx = static_cast<const ZmxpCtrsmLeftCtx *>(opaque);
    const size_t c0 = (ctx->n_sz * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads);
    const size_t c1 = (ctx->n_sz * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads);
    if (c0 < c1) {
        zmxp_ctrsm_left_leaf_range(ctx->m, c0, c1, ctx->lpr, ctx->lpi, ctx->Br, ctx->Bi, ctx->ldb);
    }
}

static int zmxp_ctrsm_left_lower_unit_rec(
    int m, int n, const float *Lr, const float *Li, int ldl,
    float *Br, float *Bi, int ldb) {
    if (m <= 0 || n <= 0) return 0;
    if (m <= kZmxpTrsmLeftBlock) {
        float lpr[kZmxpTrsmLeftBlock * kZmxpTrsmLeftBlock];
        float lpi[kZmxpTrsmLeftBlock * kZmxpTrsmLeftBlock];
        for (int k = 0; k < m; ++k) {
            const float *lkr = Lr + static_cast<size_t>(k) * static_cast<size_t>(ldl);
            const float *lki = Li + static_cast<size_t>(k) * static_cast<size_t>(ldl);
            float *dr = lpr + static_cast<size_t>(k) * static_cast<size_t>(m);
            float *di = lpi + static_cast<size_t>(k) * static_cast<size_t>(m);
            for (int i = k + 1; i < m; ++i) { dr[i] = lkr[i]; di[i] = lki[i]; }
        }
        if (n < 128) {
            zmxp_ctrsm_left_leaf_range(m, 0u, static_cast<size_t>(n), lpr, lpi, Br, Bi, static_cast<size_t>(ldb));
        } else {
            ZmxpCtrsmLeftCtx ctx = {m, static_cast<size_t>(n), lpr, lpi, Br, Bi, static_cast<size_t>(ldb)};
            zmxp_run_team_or_gcd(kZmxpAllTeamMax, zmxp_ctrsm_left_worker, &ctx);
        }
        return 0;
    }
    const int m1 = zmxp_split_half_aligned(m, kZmxpTrsmLeftBlock);
    const int m2 = m - m1;
    if (zmxp_ctrsm_left_lower_unit_rec(m1, n, Lr, Li, ldl, Br, Bi, ldb) != 0) return 1;
    if (zmxp_cgemm_cpu_planar(
            OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, false,
            m2, n, m1, -1.0f, Lr + m1, Li + m1, ldl, Br, Bi, ldb,
            1.0f, Br + m1, Bi + m1, ldb) != 0) {
        return 1;
    }
    const size_t loff = static_cast<size_t>(m1) * static_cast<size_t>(ldl) + static_cast<size_t>(m1);
    return zmxp_ctrsm_left_lower_unit_rec(m2, n, Lr + loff, Li + loff, ldl, Br + m1, Bi + m1, ldb);
}

static int zmxp_ctrsm_left_lower_unit(
    int m, int n, const float *Lr, const float *Li, int ldl,
    float *Br, float *Bi, int ldb) {
    if (m >= 256 && n > 4096) {
        for (int c0 = 0; c0 < n; c0 += 4096) {
            const int nc = std::min(4096, n - c0);
            const size_t off = static_cast<size_t>(c0) * static_cast<size_t>(ldb);
            if (zmxp_ctrsm_left_lower_unit_rec(m, nc, Lr, Li, ldl, Br + off, Bi + off, ldb) != 0) {
                return 1;
            }
        }
        return 0;
    }
    return zmxp_ctrsm_left_lower_unit_rec(m, n, Lr, Li, ldl, Br, Bi, ldb);
}

/* ---- Spin-sense barrier used EXCLUSIVELY on persistent ozaki_sme_run_team OS threads ---- */
struct alignas(128) ZmxpTeamBarrier {
    alignas(128) std::atomic<int> arrived{0};
    alignas(128) OzakiMetalTeamSense sense;
    int count = 1;

    void init(int n) {
        arrived.store(0, std::memory_order_relaxed);
        sense.reset();
        count = n;
    }

    void wait(int &local_sense) {
        local_sense ^= 1;
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == count - 1) {
            arrived.store(0, std::memory_order_relaxed);
            sense.release(local_sense);
        } else {
            sense.wait(local_sense);
        }
    }
};

/* ---- Guarded Planar CGETRF Panel (6-core persistent team leaf + SME SGEMM recursion) ---- */
static void zmxp_icamax_planar_range(
    const float *cr, const float *ci, int start, int end,
    float &out_max, int &out_piv, bool &out_nan) {
    out_nan = false;
    if (start >= end) {
        out_max = -1.0f;
        out_piv = -1;
        return;
    }
    bool nf = (!std::isfinite(cr[start]) || !std::isfinite(ci[start]));
    int piv = start;
    float max_abs = nf ? 0.0f : (std::fabs(cr[start]) + std::fabs(ci[start]));
    int i = start + 1;
#if defined(__APPLE__) && defined(__aarch64__)
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t bad = vdupq_n_u32(0u);
    while (i + 32 <= end) {
        float32x4_t m0 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
        for (int r = i; r < i + 32; r += 8) {
            const float32x4_t r0 = vld1q_f32(cr + r), i0 = vld1q_f32(ci + r);
            const float32x4_t r1 = vld1q_f32(cr + r + 4), i1 = vld1q_f32(ci + r + 4);
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(r0), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(i0), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(r1), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(i1), exp_mask), exp_mask));
            m0 = vmaxnmq_f32(m0, vaddq_f32(vabsq_f32(r0), vabsq_f32(i0)));
            m1 = vmaxnmq_f32(m1, vaddq_f32(vabsq_f32(r1), vabsq_f32(i1)));
        }
        const float blk_max = vmaxnmvq_f32(vmaxnmq_f32(m0, m1));
        if (blk_max > max_abs) {
            for (int r = i; r < i + 32; ++r) {
                const float v = std::fabs(cr[r]) + std::fabs(ci[r]);
                if (v > max_abs) { max_abs = v; piv = r; }
            }
        }
        i += 32;
    }
    if (vmaxvq_u32(bad) != 0u) nf = true;
#endif
    for (; i < end; ++i) {
        if (!std::isfinite(cr[i]) || !std::isfinite(ci[i])) {
            nf = true;
        } else {
            const float v = std::fabs(cr[i]) + std::fabs(ci[i]);
            if (v > max_abs) { max_abs = v; piv = i; }
        }
    }
    out_max = max_abs;
    out_piv = piv;
    out_nan = nf;
}

/* Fused scale + rank-1 update + next-column icamax (eliminates extra column DRAM read & half the barriers!). */
static void zmxp_cgetrf_scale_rank1_rows(
    float *Pr, float *Pi, size_t ld, int j, int jb_end,
    float inv_r, float inv_i,
    const float *ur_row, const float *ui_row, int r0, int r1,
    float *out_next_max = nullptr, int *out_next_piv = nullptr, bool *out_next_nan = nullptr) {
    const bool want_piv = (out_next_max != nullptr && (j + 1) < jb_end);
    if (want_piv) {
        *out_next_max = -1.0f;
        *out_next_piv = -1;
        *out_next_nan = false;
    }
    if (r0 >= r1) return;
    float *cjr = Pr + static_cast<size_t>(j) * ld;
    float *cji = Pi + static_cast<size_t>(j) * ld;
    const int rem_cols = jb_end - (j + 1);
    float *cols_r[7], *cols_i[7];
    float sur[7], sui[7];
    int active = 0;
    bool col0_is_next = false;
    if (want_piv) {
        /* Always include col j+1 as slot 0 so its updated values stay in registers for fused icamax! */
        cols_r[0] = Pr + static_cast<size_t>(j + 1) * ld;
        cols_i[0] = Pi + static_cast<size_t>(j + 1) * ld;
        sur[0] = ur_row[0];
        sui[0] = ui_row[0];
        active = 1;
        col0_is_next = true;
    }
    for (int c = (col0_is_next ? 1 : 0); c < rem_cols; ++c) {
        const float ur = ur_row[c], ui = ui_row[c];
        if (ur != 0.0f || ui != 0.0f) {
            cols_r[active] = Pr + static_cast<size_t>(j + 1 + c) * ld;
            cols_i[active] = Pi + static_cast<size_t>(j + 1 + c) * ld;
            sur[active] = ur;
            sui[active] = ui;
            ++active;
        }
    }
    float best_m = -1.0f;
    int best_p = -1;
    bool any_nan = false;
    int r = r0;
#if defined(__APPLE__) && defined(__aarch64__)
    const float32x4_t vir = vdupq_n_f32(inv_r);
    const float32x4_t vii = vdupq_n_f32(inv_i);
    float32x4_t vur[7], vui[7];
    for (int a = 0; a < active; ++a) {
        vur[a] = vdupq_n_f32(sur[a]);
        vui[a] = vdupq_n_f32(sui[a]);
    }
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    uint32x4_t vnan = vdupq_n_u32(0u);
    for (; r + 7 < r1; r += 8) {
        const float32x4_t zr0 = vld1q_f32(cjr + r), zi0 = vld1q_f32(cji + r);
        const float32x4_t zr1 = vld1q_f32(cjr + r + 4), zi1 = vld1q_f32(cji + r + 4);
        const float32x4_t lr0 = vfmsq_f32(vmulq_f32(zr0, vir), zi0, vii);
        const float32x4_t li0 = vfmaq_f32(vmulq_f32(zr0, vii), zi0, vir);
        const float32x4_t lr1 = vfmsq_f32(vmulq_f32(zr1, vir), zi1, vii);
        const float32x4_t li1 = vfmaq_f32(vmulq_f32(zr1, vii), zi1, vir);
        vst1q_f32(cjr + r, lr0); vst1q_f32(cji + r, li0);
        vst1q_f32(cjr + r + 4, lr1); vst1q_f32(cji + r + 4, li1);
        for (int a = 0; a < active; ++a) {
            float32x4_t ar0 = vld1q_f32(cols_r[a] + r), ai0 = vld1q_f32(cols_i[a] + r);
            float32x4_t ar1 = vld1q_f32(cols_r[a] + r + 4), ai1 = vld1q_f32(cols_i[a] + r + 4);
            ar0 = vfmaq_f32(vfmsq_f32(ar0, lr0, vur[a]), li0, vui[a]);
            ai0 = vfmsq_f32(vfmsq_f32(ai0, lr0, vui[a]), li0, vur[a]);
            ar1 = vfmaq_f32(vfmsq_f32(ar1, lr1, vur[a]), li1, vui[a]);
            ai1 = vfmsq_f32(vfmsq_f32(ai1, lr1, vui[a]), li1, vur[a]);
            vst1q_f32(cols_r[a] + r, ar0); vst1q_f32(cols_i[a] + r, ai0);
            vst1q_f32(cols_r[a] + r + 4, ar1); vst1q_f32(cols_i[a] + r + 4, ai1);
            if (col0_is_next && a == 0) {
                vnan = vorrq_u32(vnan, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(ar0), exp_m), exp_m));
                vnan = vorrq_u32(vnan, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(ai0), exp_m), exp_m));
                vnan = vorrq_u32(vnan, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(ar1), exp_m), exp_m));
                vnan = vorrq_u32(vnan, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(ai1), exp_m), exp_m));
                const float32x4_t m0 = vaddq_f32(vabsq_f32(ar0), vabsq_f32(ai0));
                const float32x4_t m1 = vaddq_f32(vabsq_f32(ar1), vabsq_f32(ai1));
                const float bm = vmaxnmvq_f32(vmaxnmq_f32(m0, m1));
                if (bm > best_m) {
                    float tmp[8];
                    vst1q_f32(tmp, m0);
                    vst1q_f32(tmp + 4, m1);
                    for (int k = 0; k < 8; ++k) {
                        if (tmp[k] > best_m) { best_m = tmp[k]; best_p = r + k; }
                    }
                }
            }
        }
    }
    for (; r + 3 < r1; r += 4) {
        const float32x4_t zr = vld1q_f32(cjr + r), zi = vld1q_f32(cji + r);
        const float32x4_t lr = vfmsq_f32(vmulq_f32(zr, vir), zi, vii);
        const float32x4_t li = vfmaq_f32(vmulq_f32(zr, vii), zi, vir);
        vst1q_f32(cjr + r, lr); vst1q_f32(cji + r, li);
        for (int a = 0; a < active; ++a) {
            float32x4_t ar = vld1q_f32(cols_r[a] + r), ai = vld1q_f32(cols_i[a] + r);
            ar = vfmaq_f32(vfmsq_f32(ar, lr, vur[a]), li, vui[a]);
            ai = vfmsq_f32(vfmsq_f32(ai, lr, vui[a]), li, vur[a]);
            vst1q_f32(cols_r[a] + r, ar); vst1q_f32(cols_i[a] + r, ai);
            if (col0_is_next && a == 0) {
                vnan = vorrq_u32(vnan, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(ar), exp_m), exp_m));
                vnan = vorrq_u32(vnan, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(ai), exp_m), exp_m));
                const float32x4_t m0 = vaddq_f32(vabsq_f32(ar), vabsq_f32(ai));
                if (vmaxnmvq_f32(m0) > best_m) {
                    float tmp[4];
                    vst1q_f32(tmp, m0);
                    for (int k = 0; k < 4; ++k) {
                        if (tmp[k] > best_m) { best_m = tmp[k]; best_p = r + k; }
                    }
                }
            }
        }
    }
    if (col0_is_next && vmaxvq_u32(vnan) != 0u) any_nan = true;
#endif
    for (; r < r1; ++r) {
        const float zr = cjr[r], zi = cji[r];
        const float lr = zr * inv_r - zi * inv_i;
        const float li = zr * inv_i + zi * inv_r;
        cjr[r] = lr; cji[r] = li;
        for (int a = 0; a < active; ++a) {
            const float nr = cols_r[a][r] - (lr * sur[a] - li * sui[a]);
            const float ni = cols_i[a][r] - (lr * sui[a] + li * sur[a]);
            cols_r[a][r] = nr;
            cols_i[a][r] = ni;
            if (col0_is_next && a == 0) {
                if (!std::isfinite(nr) || !std::isfinite(ni)) {
                    any_nan = true;
                } else {
                    const float mag = std::fabs(nr) + std::fabs(ni);
                    if (mag > best_m) { best_m = mag; best_p = r; }
                }
            }
        }
    }
    if (want_piv) {
        *out_next_max = best_m;
        *out_next_piv = best_p;
        *out_next_nan = any_nan;
    }
}

/* L1D-tiled (256-row blocks -> 16 KB Lr+Li hot in L1D!) 4-col NEON rank-8 leaf update. */
static void zmxp_cgetrf_leaf_update_rows(
    float *Pr, float *Pi, size_t ld, int jb0, int kb,
    int c_start, int c_end, int r0, int r1) {
    if (r0 >= r1) return;
    const float *Lr[8], *Li[8];
    for (int k = 0; k < kb; ++k) {
        Lr[k] = Pr + static_cast<size_t>(jb0 + k) * ld;
        Li[k] = Pi + static_cast<size_t>(jb0 + k) * ld;
    }
    for (int rb = r0; rb < r1; rb += 256) {
        const int re = std::min(rb + 256, r1);
        int c = c_start;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; c + 3 < c_end; c += 4) {
            float *c0r = Pr + static_cast<size_t>(c + 0) * ld, *c0i = Pi + static_cast<size_t>(c + 0) * ld;
            float *c1r = Pr + static_cast<size_t>(c + 1) * ld, *c1i = Pi + static_cast<size_t>(c + 1) * ld;
            float *c2r = Pr + static_cast<size_t>(c + 2) * ld, *c2i = Pi + static_cast<size_t>(c + 2) * ld;
            float *c3r = Pr + static_cast<size_t>(c + 3) * ld, *c3i = Pi + static_cast<size_t>(c + 3) * ld;
            float u0r[8], u0i[8], u1r[8], u1i[8], u2r[8], u2i[8], u3r[8], u3i[8];
            for (int k = 0; k < kb; ++k) {
                u0r[k] = c0r[jb0 + k]; u0i[k] = c0i[jb0 + k];
                u1r[k] = c1r[jb0 + k]; u1i[k] = c1i[jb0 + k];
                u2r[k] = c2r[jb0 + k]; u2i[k] = c2i[jb0 + k];
                u3r[k] = c3r[jb0 + k]; u3i[k] = c3i[jb0 + k];
            }
            int r = rb;
            for (; r + 3 < re; r += 4) {
                float32x4_t a0r = vld1q_f32(c0r + r), a0i = vld1q_f32(c0i + r);
                float32x4_t a1r = vld1q_f32(c1r + r), a1i = vld1q_f32(c1i + r);
                float32x4_t a2r = vld1q_f32(c2r + r), a2i = vld1q_f32(c2i + r);
                float32x4_t a3r = vld1q_f32(c3r + r), a3i = vld1q_f32(c3i + r);
                for (int k = 0; k < kb; ++k) {
                    const float32x4_t lr = vld1q_f32(Lr[k] + r);
                    const float32x4_t li = vld1q_f32(Li[k] + r);
                    a0r = vfmaq_n_f32(vfmsq_n_f32(a0r, lr, u0r[k]), li, u0i[k]);
                    a0i = vfmsq_n_f32(vfmsq_n_f32(a0i, lr, u0i[k]), li, u0r[k]);
                    a1r = vfmaq_n_f32(vfmsq_n_f32(a1r, lr, u1r[k]), li, u1i[k]);
                    a1i = vfmsq_n_f32(vfmsq_n_f32(a1i, lr, u1i[k]), li, u1r[k]);
                    a2r = vfmaq_n_f32(vfmsq_n_f32(a2r, lr, u2r[k]), li, u2i[k]);
                    a2i = vfmsq_n_f32(vfmsq_n_f32(a2i, lr, u2i[k]), li, u2r[k]);
                    a3r = vfmaq_n_f32(vfmsq_n_f32(a3r, lr, u3r[k]), li, u3i[k]);
                    a3i = vfmsq_n_f32(vfmsq_n_f32(a3i, lr, u3i[k]), li, u3r[k]);
                }
                vst1q_f32(c0r + r, a0r); vst1q_f32(c0i + r, a0i);
                vst1q_f32(c1r + r, a1r); vst1q_f32(c1i + r, a1i);
                vst1q_f32(c2r + r, a2r); vst1q_f32(c2i + r, a2i);
                vst1q_f32(c3r + r, a3r); vst1q_f32(c3i + r, a3i);
            }
            for (; r < re; ++r) {
                float x0r = c0r[r], x0i = c0i[r], x1r = c1r[r], x1i = c1i[r];
                float x2r = c2r[r], x2i = c2i[r], x3r = c3r[r], x3i = c3i[r];
                for (int k = 0; k < kb; ++k) {
                    const float lr = Lr[k][r], li = Li[k][r];
                    x0r -= (lr * u0r[k] - li * u0i[k]); x0i -= (lr * u0i[k] + li * u0r[k]);
                    x1r -= (lr * u1r[k] - li * u1i[k]); x1i -= (lr * u1i[k] + li * u1r[k]);
                    x2r -= (lr * u2r[k] - li * u2i[k]); x2i -= (lr * u2i[k] + li * u2r[k]);
                    x3r -= (lr * u3r[k] - li * u3i[k]); x3i -= (lr * u3i[k] + li * u3r[k]);
                }
                c0r[r] = x0r; c0i[r] = x0i; c1r[r] = x1r; c1i[r] = x1i;
                c2r[r] = x2r; c2i[r] = x2i; c3r[r] = x3r; c3i[r] = x3i;
            }
        }
#endif
        for (; c < c_end; ++c) {
            float *ccr = Pr + static_cast<size_t>(c) * ld;
            float *cci = Pi + static_cast<size_t>(c) * ld;
            float ur[8], ui[8];
            for (int k = 0; k < kb; ++k) { ur[k] = ccr[jb0 + k]; ui[k] = cci[jb0 + k]; }
            int r = rb;
#if defined(__APPLE__) && defined(__aarch64__)
            for (; r + 3 < re; r += 4) {
                float32x4_t ar = vld1q_f32(ccr + r), ai = vld1q_f32(cci + r);
                for (int k = 0; k < kb; ++k) {
                    const float32x4_t lr = vld1q_f32(Lr[k] + r);
                    const float32x4_t li = vld1q_f32(Li[k] + r);
                    ar = vfmaq_n_f32(vfmsq_n_f32(ar, lr, ur[k]), li, ui[k]);
                    ai = vfmsq_n_f32(vfmsq_n_f32(ai, lr, ui[k]), li, ur[k]);
                }
                vst1q_f32(ccr + r, ar); vst1q_f32(cci + r, ai);
            }
#endif
            for (; r < re; ++r) {
                float vr = ccr[r], vi = cci[r];
                for (int k = 0; k < kb; ++k) {
                    const float lr = Lr[k][r], li = Li[k][r];
                    vr -= (lr * ur[k] - li * ui[k]);
                    vi -= (lr * ui[k] + li * ur[k]);
                }
                ccr[r] = vr; cci[r] = vi;
            }
        }
    }
}

struct ZmxpCgetrfLeafTeamCtx {
    float *Pr;
    float *Pi;
    size_t ld;
    int m;
    int n;
    int k_min;
    int *ipiv;
    int rejected;
    bool entered_full_width = false;
    float cur_inv_r;
    float cur_inv_i;
    float cur_ur[8];
    float cur_ui[8];
    float local_max[kZmxpAllTeamMax];
    int local_piv[kZmxpAllTeamMax];
    bool local_nan[kZmxpAllTeamMax];
    ZmxpTeamBarrier bar;
};

static void zmxp_cgetrf_leaf_team_worker(int tid, int nthreads, void *opaque) {
    ZmxpCgetrfLeafTeamCtx *ctx = static_cast<ZmxpCgetrfLeafTeamCtx *>(opaque);
    if (nthreads != ctx->bar.count) return;
    if (tid == 0) ctx->entered_full_width = true;
    float *Pr = ctx->Pr, *Pi = ctx->Pi;
    const size_t ld = ctx->ld;
    const int m = ctx->m, n = ctx->n, k_min = ctx->k_min;
    int *ipiv = ctx->ipiv;

    const int r0 = (tid == 0) ? 0 : (((m * tid) / nthreads) & ~3);
    const int r1 = (tid == nthreads - 1) ? m : (((m * (tid + 1)) / nthreads) & ~3);
    int local_sense = 0;

    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = std::min(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        /* Only col jb0 needs an explicit icamax pass; cols jb0+1..jb_end-1 are fused into rank-1! */
        {
            const float *cjr = Pr + static_cast<size_t>(jb0) * ld;
            const float *cji = Pi + static_cast<size_t>(jb0) * ld;
            const int sr = (r0 > jb0) ? r0 : jb0;
            zmxp_icamax_planar_range(cjr, cji, sr, r1, ctx->local_max[tid], ctx->local_piv[tid], ctx->local_nan[tid]);
            ctx->bar.wait(local_sense);
        }

        for (int j = jb0; j < jb_end; ++j) {
            if (tid == 0) {
                const float *cjr = Pr + static_cast<size_t>(j) * ld;
                const float *cji = Pi + static_cast<size_t>(j) * ld;
                bool any_nan = (!std::isfinite(cjr[j]) || !std::isfinite(cji[j]));
                int piv = j;
                float max_abs = any_nan ? 0.0f : (std::fabs(cjr[j]) + std::fabs(cji[j]));
                for (int t = 0; t < nthreads; ++t) {
                    if (ctx->local_nan[t]) any_nan = true;
                    if (!any_nan && ctx->local_piv[t] >= 0 && ctx->local_max[t] > max_abs) {
                        max_abs = ctx->local_max[t];
                        piv = ctx->local_piv[t];
                    }
                }
                if (any_nan) {
                    ctx->rejected = 1;
                } else {
                    ipiv[j] = piv;
                    if (piv != j) {
                        for (int c = jb0; c < jb_end; ++c) {
                            float *rc = Pr + static_cast<size_t>(c) * ld;
                            float *ic = Pi + static_cast<size_t>(c) * ld;
                            const float tr = rc[j]; rc[j] = rc[piv]; rc[piv] = tr;
                            const float ti = ic[j]; ic[j] = ic[piv]; ic[piv] = ti;
                        }
                    }
                    const float dr = Pr[static_cast<size_t>(j) * ld + static_cast<size_t>(j)];
                    const float di = Pi[static_cast<size_t>(j) * ld + static_cast<size_t>(j)];
                    const float pmag = std::hypotf(dr, di);
                    if (!std::isfinite(dr) || !std::isfinite(di) || !std::isfinite(pmag) ||
                        !(pmag >= kZmxpFp32PivotMin && pmag <= kZmxpFp32PivotMax)) {
                        ctx->rejected = 1;
                    } else {
                        const ozaki_complex64_t inv = zmxp_zdiv({1.0, 0.0}, {static_cast<double>(dr), static_cast<double>(di)});
                        ctx->cur_inv_r = static_cast<float>(inv.re);
                        ctx->cur_inv_i = static_cast<float>(inv.im);
                        if (!std::isfinite(ctx->cur_inv_r) || !std::isfinite(ctx->cur_inv_i)) {
                            ctx->rejected = 1;
                        } else {
                            for (int c = j + 1; c < jb_end; ++c) {
                                ctx->cur_ur[c - (j + 1)] = Pr[static_cast<size_t>(c) * ld + static_cast<size_t>(j)];
                                ctx->cur_ui[c - (j + 1)] = Pi[static_cast<size_t>(c) * ld + static_cast<size_t>(j)];
                            }
                        }
                    }
                }
            }

            ctx->bar.wait(local_sense);
            if (ctx->rejected) return;

            if (j + 1 < m) {
                const int ur0 = (r0 > j + 1) ? r0 : (j + 1);
                if (j + 1 < jb_end) {
                    zmxp_cgetrf_scale_rank1_rows(Pr, Pi, ld, j, jb_end,
                                                 ctx->cur_inv_r, ctx->cur_inv_i,
                                                 ctx->cur_ur, ctx->cur_ui, ur0, r1,
                                                 &ctx->local_max[tid], &ctx->local_piv[tid], &ctx->local_nan[tid]);
                } else {
                    zmxp_cgetrf_scale_rank1_rows(Pr, Pi, ld, j, jb_end,
                                                 ctx->cur_inv_r, ctx->cur_inv_i,
                                                 ctx->cur_ur, ctx->cur_ui, ur0, r1);
                }
            } else if (j + 1 < jb_end) {
                ctx->local_max[tid] = -1.0f;
                ctx->local_piv[tid] = -1;
                ctx->local_nan[tid] = false;
            }
            ctx->bar.wait(local_sense);
        }

        if (jb0 > 0) {
            const int lc0 = (jb0 * tid) / nthreads;
            const int lc1 = (jb0 * (tid + 1)) / nthreads;
            for (int c = lc0; c < lc1; ++c) {
                float *rc = Pr + static_cast<size_t>(c) * ld;
                float *ic = Pi + static_cast<size_t>(c) * ld;
                for (int j = jb0; j < jb_end; ++j) {
                    const int piv = ipiv[j];
                    if (piv != j) {
                        const float tr = rc[j]; rc[j] = rc[piv]; rc[piv] = tr;
                        const float ti = ic[j]; ic[j] = ic[piv]; ic[piv] = ti;
                    }
                }
            }
        }
        const int n_right = n - jb_end;
        if (n_right > 0) {
            const int rc0 = jb_end + (n_right * tid) / nthreads;
            const int rc1 = jb_end + (n_right * (tid + 1)) / nthreads;
            for (int c = rc0; c < rc1; ++c) {
                float *rc = Pr + static_cast<size_t>(c) * ld;
                float *ic = Pi + static_cast<size_t>(c) * ld;
                for (int j = jb0; j < jb_end; ++j) {
                    const int piv = ipiv[j];
                    if (piv != j) {
                        const float tr = rc[j]; rc[j] = rc[piv]; rc[piv] = tr;
                        const float ti = ic[j]; ic[j] = ic[piv]; ic[piv] = ti;
                    }
                }
                float *ur = rc + jb0, *ui = ic + jb0;
                for (int k = 0; k < kb; ++k) {
                    const float sr = ur[k], si = ui[k];
                    if (sr == 0.0f && si == 0.0f) continue;
                    const float *lkr = Pr + static_cast<size_t>(jb0 + k) * ld + jb0;
                    const float *lki = Pi + static_cast<size_t>(jb0 + k) * ld + jb0;
                    for (int i = k + 1; i < kb; ++i) {
                        ur[i] -= (lkr[i] * sr - lki[i] * si);
                        ui[i] -= (lkr[i] * si + lki[i] * sr);
                    }
                }
            }
        }
        ctx->bar.wait(local_sense);

        if (n_right > 0 && jb_end < m) {
            const int tr0 = (r0 > jb_end) ? r0 : jb_end;
            zmxp_cgetrf_leaf_update_rows(Pr, Pi, ld, jb0, kb, jb_end, n, tr0, r1);
            ctx->bar.wait(local_sense);
        }
    }
}

static int zmxp_cgetrf_panel_leaf_guarded(
    int m, int n, float *Pr, float *Pi, size_t ld, int *ipiv) {
    const int k_min = std::min(m, n);
    if (m >= 1024 && k_min >= 8 && ozaki_cpu_sme_neon_available()) {
        int sme = 0, neon = 0;
        ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
        const int team_n = ozaki_cpu_limit_threads(
            std::min(zmxp_panel_team_size(), std::max(1, sme + neon)));
        if (team_n >= 2) {
            ZmxpCgetrfLeafTeamCtx ctx;
            ctx.Pr = Pr; ctx.Pi = Pi; ctx.ld = ld;
            ctx.m = m; ctx.n = n; ctx.k_min = k_min;
            ctx.ipiv = ipiv; ctx.rejected = 0;
            ctx.cur_inv_r = 0.0f; ctx.cur_inv_i = 0.0f;
            std::memset(ctx.cur_ur, 0, sizeof(ctx.cur_ur));
            std::memset(ctx.cur_ui, 0, sizeof(ctx.cur_ui));
            ctx.bar.init(team_n);
            if (ozaki_sme_run_team(team_n, zmxp_cgetrf_leaf_team_worker, &ctx) == 0 &&
                ctx.entered_full_width) {
                return ctx.rejected ? 1 : 0;
            }
        }
    }

    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = std::min(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        for (int j = jb0; j < jb_end; ++j) {
            float *cjr = Pr + static_cast<size_t>(j) * ld;
            float *cji = Pi + static_cast<size_t>(j) * ld;
            float max_abs = 0.0f;
            int piv = j;
            bool has_nan = false;
            zmxp_icamax_planar_range(cjr, cji, j, m, max_abs, piv, has_nan);
            if (has_nan || piv < 0) return 1;
            ipiv[j] = piv;
            if (piv != j) {
                for (int c = jb0; c < jb_end; ++c) {
                    float *rc = Pr + static_cast<size_t>(c) * ld;
                    float *ic = Pi + static_cast<size_t>(c) * ld;
                    const float tr = rc[j]; rc[j] = rc[piv]; rc[piv] = tr;
                    const float ti = ic[j]; ic[j] = ic[piv]; ic[piv] = ti;
                }
            }
            const float dr = cjr[j], di = cji[j];
            const float pmag = std::hypotf(dr, di);
            if (!std::isfinite(dr) || !std::isfinite(di) || !std::isfinite(pmag) ||
                !(pmag >= kZmxpFp32PivotMin && pmag <= kZmxpFp32PivotMax)) {
                return 1;
            }
            if (j + 1 >= m) continue;
            const ozaki_complex64_t inv = zmxp_zdiv({1.0, 0.0}, {static_cast<double>(dr), static_cast<double>(di)});
            const float inv_r = static_cast<float>(inv.re), inv_i = static_cast<float>(inv.im);
            if (!std::isfinite(inv_r) || !std::isfinite(inv_i)) return 1;
            float ur_row[8], ui_row[8];
            for (int c = j + 1; c < jb_end; ++c) {
                ur_row[c - (j + 1)] = Pr[static_cast<size_t>(c) * ld + static_cast<size_t>(j)];
                ui_row[c - (j + 1)] = Pi[static_cast<size_t>(c) * ld + static_cast<size_t>(j)];
            }
            zmxp_cgetrf_scale_rank1_rows(Pr, Pi, ld, j, jb_end, inv_r, inv_i, ur_row, ui_row, j + 1, m);
        }

        for (int c = 0; c < jb0; ++c) {
            float *rc = Pr + static_cast<size_t>(c) * ld;
            float *ic = Pi + static_cast<size_t>(c) * ld;
            for (int j = jb0; j < jb_end; ++j) {
                const int piv = ipiv[j];
                if (piv != j) {
                    const float tr = rc[j]; rc[j] = rc[piv]; rc[piv] = tr;
                    const float ti = ic[j]; ic[j] = ic[piv]; ic[piv] = ti;
                }
            }
        }
        const int n_right = n - jb_end;
        if (n_right > 0) {
            for (int c = jb_end; c < n; ++c) {
                float *rc = Pr + static_cast<size_t>(c) * ld;
                float *ic = Pi + static_cast<size_t>(c) * ld;
                for (int j = jb0; j < jb_end; ++j) {
                    const int piv = ipiv[j];
                    if (piv != j) {
                        const float tr = rc[j]; rc[j] = rc[piv]; rc[piv] = tr;
                        const float ti = ic[j]; ic[j] = ic[piv]; ic[piv] = ti;
                    }
                }
                float *ur = rc + jb0, *ui = ic + jb0;
                for (int k = 0; k < kb; ++k) {
                    const float sr = ur[k], si = ui[k];
                    if (sr == 0.0f && si == 0.0f) continue;
                    const float *lkr = Pr + static_cast<size_t>(jb0 + k) * ld + jb0;
                    const float *lki = Pi + static_cast<size_t>(jb0 + k) * ld + jb0;
                    for (int i = k + 1; i < kb; ++i) {
                        ur[i] -= (lkr[i] * sr - lki[i] * si);
                        ui[i] -= (lkr[i] * si + lki[i] * sr);
                    }
                }
            }
            if (jb_end < m) {
                zmxp_cgetrf_leaf_update_rows(Pr, Pi, ld, jb0, kb, jb_end, n, jb_end, m);
            }
        }
    }
    return 0;
}

static int zmxp_panel_leaf_block(void) {
    const int env_v = zmxp_parse_pos_env_int("OZAKI_ZMXP_PANEL_LEAF", 16, 128);
    if (env_v > 0) return env_v;
    return ozaki_cpu_sme_neon_available() ? 64 : kZmxpPanelLeafBlock;
}

static int zmxp_cgetrf_panel_guarded_rec(
    int m, int n, float *Ar, float *Ai, int lda, int *ipiv, int leaf_blk) {
    const int k_min = std::min(m, n);
    if (k_min <= 0) return 0;
    if (k_min <= leaf_blk) {
        return zmxp_cgetrf_panel_leaf_guarded(m, n, Ar, Ai, static_cast<size_t>(lda), ipiv);
    }
    const int n1 = zmxp_split_half_aligned(k_min, leaf_blk);
    const int n2 = n - n1;
    if (zmxp_cgetrf_panel_guarded_rec(m, n1, Ar, Ai, lda, ipiv, leaf_blk) != 0) return 1;

    float *Rr = Ar + static_cast<size_t>(n1) * static_cast<size_t>(lda);
    float *Ri = Ai + static_cast<size_t>(n1) * static_cast<size_t>(lda);
    zmxp_claswp(n2, Rr, Ri, lda, 0, n1, ipiv);
    if (zmxp_ctrsm_left_lower_unit_rec(n1, n2, Ar, Ai, lda, Rr, Ri, lda) != 0) return 1;

    const int m2 = m - n1;
    if (m2 > 0 && n2 > 0) {
        if (zmxp_cgemm_cpu_planar(
                OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, false,
                m2, n2, n1, -1.0f, Ar + n1, Ai + n1, lda, Rr, Ri, lda,
                1.0f, Rr + n1, Ri + n1, lda) != 0) {
            return 1;
        }
    }
    if (zmxp_cgetrf_panel_guarded_rec(m2, n2, Rr + n1, Ri + n1, lda, ipiv + n1, leaf_blk) != 0) return 1;
    const int k2 = std::min(m2, n2);
    for (int i = 0; i < k2; ++i) ipiv[n1 + i] += n1;
    zmxp_claswp(n1, Ar, Ai, lda, n1, n1 + k2, ipiv);
    return 0;
}

static int zmxp_cgetrf_panel_guarded(
    int m, int n, float *Ar, float *Ai, int lda, int *ipiv) {
    return zmxp_cgetrf_panel_guarded_rec(m, n, Ar, Ai, lda, ipiv, zmxp_panel_leaf_block());
}

/* ---- Planar CTRSM Right Lower ConjTrans (X * L^H = B), CPOTRF & CPU CHERK ---- */
static void zmxp_ctrsm_right_leaf_range(
    size_t m_sz, int n, size_t t0, size_t t1,
    const float *inv_diag, const float *lpr, const float *lpi,
    float *Br, float *Bi, size_t ldb) {
    const size_t r_tile = 32u;
    const size_t n_sz = static_cast<size_t>(n);
    float tr[kZmxpTrsmRightBlock][32];
    float ti[kZmxpTrsmRightBlock][32];
    for (size_t t = t0; t < t1; ++t) {
        const size_t r0 = t * r_tile;
        const size_t len = (r0 + r_tile <= m_sz) ? r_tile : (m_sz - r0);
        for (size_t j = 0; j < n_sz; ++j) {
            std::memcpy(tr[j], Br + j * ldb + r0, len * sizeof(float));
            std::memcpy(ti[j], Bi + j * ldb + r0, len * sizeof(float));
        }
        for (int k = 0; k < n; ++k) {
            const float inv = inv_diag[k];
            float *kr = tr[k], *ki = ti[k];
            size_t r = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vinv = vdupq_n_f32(inv);
            for (; r + 3u < len; r += 4u) {
                vst1q_f32(kr + r, vmulq_f32(vld1q_f32(kr + r), vinv));
                vst1q_f32(ki + r, vmulq_f32(vld1q_f32(ki + r), vinv));
            }
#endif
            for (; r < len; ++r) { kr[r] *= inv; ki[r] *= inv; }

            const float *lkr = lpr + static_cast<size_t>(k) * n_sz;
            const float *lki = lpi + static_cast<size_t>(k) * n_sz;
            for (int j = k + 1; j < n; ++j) {
                const float sr = lkr[j], si = lki[j];
                if (sr == 0.0f && si == 0.0f) continue;
                float *jr = tr[j], *ji = ti[j];
                size_t i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
                const float32x4_t vsr = vdupq_n_f32(sr), vsi = vdupq_n_f32(si);
                for (; i + 3u < len; i += 4u) {
                    const float32x4_t vkr = vld1q_f32(kr + i), vki = vld1q_f32(ki + i);
                    float32x4_t vjr = vld1q_f32(jr + i), vji = vld1q_f32(ji + i);
                    vjr = vfmsq_f32(vfmsq_f32(vjr, vkr, vsr), vki, vsi);
                    vji = vfmaq_f32(vfmsq_f32(vji, vki, vsr), vkr, vsi);
                    vst1q_f32(jr + i, vjr);
                    vst1q_f32(ji + i, vji);
                }
#endif
                for (; i < len; ++i) {
                    const float xr = kr[i], xi = ki[i];
                    jr[i] -= (xr * sr + xi * si);
                    ji[i] -= (xi * sr - xr * si);
                }
            }
        }
        for (size_t j = 0; j < n_sz; ++j) {
            std::memcpy(Br + j * ldb + r0, tr[j], len * sizeof(float));
            std::memcpy(Bi + j * ldb + r0, ti[j], len * sizeof(float));
        }
    }
}

struct ZmxpCtrsmRightCtx {
    size_t m_sz;
    int n;
    size_t ntiles;
    const float *inv_diag;
    const float *lpr;
    const float *lpi;
    float *Br;
    float *Bi;
    size_t ldb;
};

static void zmxp_ctrsm_right_worker(int tid, int nthreads, void *opaque) {
    const ZmxpCtrsmRightCtx *ctx = static_cast<const ZmxpCtrsmRightCtx *>(opaque);
    const size_t t0 = (ctx->ntiles * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads);
    const size_t t1 = (ctx->ntiles * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads);
    if (t0 < t1) {
        zmxp_ctrsm_right_leaf_range(ctx->m_sz, ctx->n, t0, t1,
                                    ctx->inv_diag, ctx->lpr, ctx->lpi, ctx->Br, ctx->Bi, ctx->ldb);
    }
}

static int zmxp_ctrsm_right_lower_conjtrans(
    int m, int n, const float *Lr, const float *Li, int ldl,
    float *Br, float *Bi, int ldb) {
    if (m <= 0 || n <= 0) return 0;
    if (n <= kZmxpTrsmRightBlock) {
        float inv_diag[kZmxpTrsmRightBlock];
        float lpr[kZmxpTrsmRightBlock * kZmxpTrsmRightBlock];
        float lpi[kZmxpTrsmRightBlock * kZmxpTrsmRightBlock];
        for (int k = 0; k < n; ++k) {
            const float *lkr = Lr + static_cast<size_t>(k) * static_cast<size_t>(ldl);
            const float *lki = Li + static_cast<size_t>(k) * static_cast<size_t>(ldl);
            const float dk = lkr[k];
            if (!std::isfinite(dk) || !(dk >= kZmxpFp32PivotMin && dk <= kZmxpFp32PivotMax)) return 1;
            inv_diag[k] = static_cast<float>(1.0 / static_cast<double>(dk));
            float *dr = lpr + static_cast<size_t>(k) * static_cast<size_t>(n);
            float *di = lpi + static_cast<size_t>(k) * static_cast<size_t>(n);
            for (int j = k + 1; j < n; ++j) { dr[j] = lkr[j]; di[j] = lki[j]; }
        }
        const size_t m_sz = static_cast<size_t>(m);
        const size_t ntiles = (m_sz + 31u) / 32u;
        if (m < 256 || ntiles <= 4u) {
            zmxp_ctrsm_right_leaf_range(m_sz, n, 0u, ntiles, inv_diag, lpr, lpi, Br, Bi, static_cast<size_t>(ldb));
        } else {
            ZmxpCtrsmRightCtx ctx = {m_sz, n, ntiles, inv_diag, lpr, lpi, Br, Bi, static_cast<size_t>(ldb)};
            zmxp_run_team_or_gcd(kZmxpAllTeamMax, zmxp_ctrsm_right_worker, &ctx);
        }
        return 0;
    }
    const int n1 = zmxp_split_half_aligned(n, kZmxpTrsmRightBlock);
    const int n2 = n - n1;
    if (zmxp_ctrsm_right_lower_conjtrans(m, n1, Lr, Li, ldl, Br, Bi, ldb) != 0) return 1;
    float *B2r = Br + static_cast<size_t>(n1) * static_cast<size_t>(ldb);
    float *B2i = Bi + static_cast<size_t>(n1) * static_cast<size_t>(ldb);
    if (zmxp_cgemm_cpu_planar(
            OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, true,
            m, n2, n1, -1.0f, Br, Bi, ldb, Lr + n1, Li + n1, ldl, 1.0f, B2r, B2i, ldb) != 0) {
        return 1;
    }
    const size_t loff = static_cast<size_t>(n1) * static_cast<size_t>(ldl) + static_cast<size_t>(n1);
    return zmxp_ctrsm_right_lower_conjtrans(m, n2, Lr + loff, Li + loff, ldl, B2r, B2i, ldb);
}

static void zmxp_cherk_lower_leaf_neon(
    int n, int k, const float *Ar, const float *Ai, int lda,
    float *Cr, float *Ci, int ldc) {
    float acc_r[kZmxpHerkLeafBlock][kZmxpHerkLeafBlock];
    float acc_i[kZmxpHerkLeafBlock][kZmxpHerkLeafBlock];
    for (int j = 0; j < n; ++j) {
        std::memset(&acc_r[j][j], 0, static_cast<size_t>(n - j) * sizeof(float));
        std::memset(&acc_i[j][j], 0, static_cast<size_t>(n - j) * sizeof(float));
    }
    const size_t lda_sz = static_cast<size_t>(lda);
    const size_t n_sz = static_cast<size_t>(n);
    float abr[32][kZmxpHerkLeafBlock];
    float abi[32][kZmxpHerkLeafBlock];
    for (int p0 = 0; p0 < k; p0 += 32) {
        const int kp = std::min(32, k - p0);
        for (int p = 0; p < kp; ++p) {
            std::memcpy(abr[p], Ar + static_cast<size_t>(p0 + p) * lda_sz, n_sz * sizeof(float));
            std::memcpy(abi[p], Ai + static_cast<size_t>(p0 + p) * lda_sz, n_sz * sizeof(float));
        }
        for (int p = 0; p < kp; ++p) {
            const float *ar = abr[p], *ai = abi[p];
            for (int j = 0; j < n; ++j) {
                const float sjr = ar[j], sji = ai[j];
                float *crj = acc_r[j], *cij = acc_i[j];
                crj[j] = std::fmaf(sji, sji, std::fmaf(sjr, sjr, crj[j]));
                int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
                const float32x4_t vsr = vdupq_n_f32(sjr), vsi = vdupq_n_f32(sji);
                for (; i + 3 < n; i += 4) {
                    const float32x4_t vr = vld1q_f32(ar + i), vi = vld1q_f32(ai + i);
                    vst1q_f32(crj + i, vfmaq_f32(vfmaq_f32(vld1q_f32(crj + i), vr, vsr), vi, vsi));
                    vst1q_f32(cij + i, vfmsq_f32(vfmaq_f32(vld1q_f32(cij + i), vi, vsr), vr, vsi));
                }
#endif
                for (; i < n; ++i) {
                    crj[i] += ar[i] * sjr + ai[i] * sji;
                    cij[i] += ai[i] * sjr - ar[i] * sji;
                }
            }
        }
    }
    const size_t ldc_sz = static_cast<size_t>(ldc);
    for (int j = 0; j < n; ++j) {
        float *cr = Cr + static_cast<size_t>(j) * ldc_sz;
        float *ci = Ci + static_cast<size_t>(j) * ldc_sz;
        cr[j] -= acc_r[j][j];
        ci[j] = 0.0f;
        int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; i + 3 < n; i += 4) {
            vst1q_f32(cr + i, vsubq_f32(vld1q_f32(cr + i), vld1q_f32(&acc_r[j][i])));
            vst1q_f32(ci + i, vsubq_f32(vld1q_f32(ci + i), vld1q_f32(&acc_i[j][i])));
        }
#endif
        for (; i < n; ++i) {
            cr[i] -= acc_r[j][i];
            ci[i] -= acc_i[j][i];
        }
    }
}

struct ZmxpCherkDiagCtx {
    int n;
    int k;
    const float *Ar;
    const float *Ai;
    int lda;
    float *Cr;
    float *Ci;
    int ldc;
    size_t ndiags;
};

static void zmxp_cherk_diag_worker(int tid, int nthreads, void *opaque) {
    const ZmxpCherkDiagCtx *ctx = static_cast<const ZmxpCherkDiagCtx *>(opaque);
    for (size_t d = static_cast<size_t>(tid); d < ctx->ndiags; d += static_cast<size_t>(nthreads)) {
        const int off = static_cast<int>(d * static_cast<size_t>(kZmxpHerkLeafBlock));
        const int sz = std::min(kZmxpHerkLeafBlock, ctx->n - off);
        const size_t coff = static_cast<size_t>(off) * static_cast<size_t>(ctx->ldc) + static_cast<size_t>(off);
        zmxp_cherk_lower_leaf_neon(
            sz, ctx->k, ctx->Ar + off, ctx->Ai + off, ctx->lda,
            ctx->Cr + coff, ctx->Ci + coff, ctx->ldc);
    }
}

static int zmxp_cherk_offdiag_rec(
    int n, int k, const float *Ar, const float *Ai, int lda,
    float *Cr, float *Ci, int ldc) {
    if (n <= kZmxpHerkLeafBlock) return 0;
    const int n1 = zmxp_split_half_aligned(n, kZmxpHerkLeafBlock);
    const int n2 = n - n1;
    if (zmxp_cherk_offdiag_rec(n1, k, Ar, Ai, lda, Cr, Ci, ldc) != 0) return 1;
    if (zmxp_cgemm_cpu_planar(
            OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, true,
            n2, n1, k, -1.0f, Ar + n1, Ai + n1, lda, Ar, Ai, lda,
            1.0f, Cr + n1, Ci + n1, ldc) != 0) {
        return 1;
    }
    const size_t off22 = static_cast<size_t>(n1) * static_cast<size_t>(ldc) + static_cast<size_t>(n1);
    return zmxp_cherk_offdiag_rec(n2, k, Ar + n1, Ai + n1, lda, Cr + off22, Ci + off22, ldc);
}

static int zmxp_cherk_lower_cpu(
    int n, int k, const float *Ar, const float *Ai, int lda,
    float *Cr, float *Ci, int ldc) {
    if (n <= 0 || k <= 0) return 0;
    if (n <= kZmxpHerkLeafBlock) {
        zmxp_cherk_lower_leaf_neon(n, k, Ar, Ai, lda, Cr, Ci, ldc);
        return 0;
    }
    const size_t ndiags = static_cast<size_t>((n + kZmxpHerkLeafBlock - 1) / kZmxpHerkLeafBlock);
    if (ndiags >= 2u && k >= 32) {
        ZmxpCherkDiagCtx ctx = {n, k, Ar, Ai, lda, Cr, Ci, ldc, ndiags};
        zmxp_run_team_or_gcd(kZmxpAllTeamMax, zmxp_cherk_diag_worker, &ctx);
    } else {
        for (size_t d = 0; d < ndiags; ++d) {
            const int off = static_cast<int>(d * static_cast<size_t>(kZmxpHerkLeafBlock));
            const int sz = std::min(kZmxpHerkLeafBlock, n - off);
            const size_t coff = static_cast<size_t>(off) * static_cast<size_t>(ldc) + static_cast<size_t>(off);
            zmxp_cherk_lower_leaf_neon(
                sz, k, Ar + off, Ai + off, lda, Cr + coff, Ci + coff, ldc);
        }
    }
    return zmxp_cherk_offdiag_rec(n, k, Ar, Ai, lda, Cr, Ci, ldc);
}

static int zmxp_cpotrf_lower_leaf_guarded(int n, float *Ar, float *Ai, int lda) {
    float br[kZmxpPotrfLeafBlock][kZmxpPotrfLeafBlock];
    float bi[kZmxpPotrfLeafBlock][kZmxpPotrfLeafBlock];
    const size_t lda_sz = static_cast<size_t>(lda);
    for (int j = 0; j < n; ++j) {
        std::memcpy(&br[j][j], Ar + static_cast<size_t>(j) * lda_sz + j, static_cast<size_t>(n - j) * sizeof(float));
        std::memcpy(&bi[j][j], Ai + static_cast<size_t>(j) * lda_sz + j, static_cast<size_t>(n - j) * sizeof(float));
    }
    for (int j = 0; j < n; ++j) {
        const float diag = br[j][j];
        if (!std::isfinite(diag) || !(diag >= kZmxpFp32PivotMin && diag <= kZmxpFp32PivotMax)) return 1;
        const float ljj = static_cast<float>(std::sqrt(static_cast<double>(diag)));
        if (!std::isfinite(ljj) || !(ljj >= kZmxpFp32PivotMin && ljj <= kZmxpFp32PivotMax)) return 1;
        br[j][j] = ljj;
        bi[j][j] = 0.0f;
        const float inv = static_cast<float>(1.0 / static_cast<double>(ljj));
        int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
        const float32x4_t vinv = vdupq_n_f32(inv);
        for (; i + 3 < n; i += 4) {
            vst1q_f32(&br[j][i], vmulq_f32(vld1q_f32(&br[j][i]), vinv));
            vst1q_f32(&bi[j][i], vmulq_f32(vld1q_f32(&bi[j][i]), vinv));
        }
#endif
        for (; i < n; ++i) { br[j][i] *= inv; bi[j][i] *= inv; }

        const float *ljr = br[j], *lji = bi[j];
        for (int c = j + 1; c < n; ++c) {
            const float sr = ljr[c], si = lji[c];
            if (sr == 0.0f && si == 0.0f) continue;
            float *cr = br[c], *ci = bi[c];
            cr[c] -= (sr * sr + si * si);
            int r = c + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vsr = vdupq_n_f32(sr), vsi = vdupq_n_f32(si);
            for (; r + 3 < n; r += 4) {
                const float32x4_t lrv = vld1q_f32(ljr + r), liv = vld1q_f32(lji + r);
                float32x4_t crv = vld1q_f32(cr + r), civ = vld1q_f32(ci + r);
                crv = vfmsq_f32(vfmsq_f32(crv, lrv, vsr), liv, vsi);
                civ = vfmaq_f32(vfmsq_f32(civ, liv, vsr), lrv, vsi);
                vst1q_f32(cr + r, crv); vst1q_f32(ci + r, civ);
            }
#endif
            for (; r < n; ++r) {
                const float lr = ljr[r], li = lji[r];
                cr[r] -= (lr * sr + li * si);
                ci[r] -= (li * sr - lr * si);
            }
        }
    }
    for (int j = 0; j < n; ++j) {
        std::memcpy(Ar + static_cast<size_t>(j) * lda_sz + j, &br[j][j], static_cast<size_t>(n - j) * sizeof(float));
        std::memcpy(Ai + static_cast<size_t>(j) * lda_sz + j, &bi[j][j], static_cast<size_t>(n - j) * sizeof(float));
    }
    return 0;
}

static int zmxp_cpotrf_lower_guarded(int n, float *Ar, float *Ai, int lda) {
    if (n <= 0) return 0;
    if (n <= kZmxpPotrfLeafBlock) {
        return zmxp_cpotrf_lower_leaf_guarded(n, Ar, Ai, lda);
    }
    const int n1 = zmxp_split_half_aligned(n, kZmxpPotrfLeafBlock);
    const int n2 = n - n1;
    if (zmxp_cpotrf_lower_guarded(n1, Ar, Ai, lda) != 0) return 1;
    if (zmxp_ctrsm_right_lower_conjtrans(n2, n1, Ar, Ai, lda, Ar + n1, Ai + n1, lda) != 0) return 1;
    const size_t off22 = static_cast<size_t>(n1) * static_cast<size_t>(lda) + static_cast<size_t>(n1);
    if (zmxp_cherk_lower_cpu(n2, n1, Ar + n1, Ai + n1, lda, Ar + off22, Ai + off22, lda) != 0) return 1;
    return zmxp_cpotrf_lower_guarded(n2, Ar + off22, Ai + off22, lda);
}

/* ---- Guarded Planar FP32 Complex CTRTRI (Unit for LU & Non-Unit for HPD Cholesky) ---- */
static int zmxp_ctrtri_lower_leaf(
    int n, bool unit_diag, const float *Lr, const float *Li, int ldl,
    float *Wr, float *Wi, int ldw) {
    float br[kZmxpTrtriLeafBlock][kZmxpTrtriLeafBlock];
    float bi[kZmxpTrtriLeafBlock][kZmxpTrtriLeafBlock];
    for (int j = 0; j < n; ++j) {
        if (j > 0) {
            std::memset(br[j], 0, static_cast<size_t>(j) * sizeof(float));
            std::memset(bi[j], 0, static_cast<size_t>(j) * sizeof(float));
        }
    }
    for (int j = n - 1; j >= 0; --j) {
        const float *ljr = Lr + static_cast<size_t>(j) * static_cast<size_t>(ldl);
        const float *lji = Li + static_cast<size_t>(j) * static_cast<size_t>(ldl);
        float *wjr = br[j], *wji = bi[j];
        float inv_d = 1.0f;
        if (unit_diag) {
            wjr[j] = 1.0f;
            wji[j] = 0.0f;
        } else {
            const float dk = ljr[j];
            if (!std::isfinite(dk) || !(dk >= kZmxpFp32PivotMin && dk <= kZmxpFp32PivotMax)) return 1;
            inv_d = static_cast<float>(1.0 / static_cast<double>(dk));
            if (!std::isfinite(inv_d)) return 1;
            wjr[j] = inv_d;
            wji[j] = 0.0f;
        }
        /* Solve L_{j+1..n-1, j+1..n-1} * w_{j+1..n-1, j} = -inv_d * L_{j+1..n-1, j}
         * via W_{j+1..n-1, j+1..n-1} * (-inv_d * L_{j+1..n-1, j}). */
        float rhs_r[kZmxpTrtriLeafBlock], rhs_i[kZmxpTrtriLeafBlock];
        for (int i = j + 1; i < n; ++i) {
            if (!std::isfinite(ljr[i]) || !std::isfinite(lji[i])) return 1;
            rhs_r[i] = -inv_d * ljr[i];
            rhs_i[i] = -inv_d * lji[i];
            wjr[i] = 0.0f;
            wji[i] = 0.0f;
        }
        for (int k = j + 1; k < n; ++k) {
            const float sr = rhs_r[k], si = rhs_i[k];
            if (sr == 0.0f && si == 0.0f) continue;
            const float *wkr = br[k], *wki = bi[k];
            int i = k;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vsr = vdupq_n_f32(sr), vsi = vdupq_n_f32(si);
            for (; i + 3 < n; i += 4) {
                const float32x4_t wr = vld1q_f32(wkr + i), wi = vld1q_f32(wki + i);
                vst1q_f32(wjr + i, vfmsq_f32(vfmaq_f32(vld1q_f32(wjr + i), wr, vsr), wi, vsi));
                vst1q_f32(wji + i, vfmaq_f32(vfmaq_f32(vld1q_f32(wji + i), wr, vsi), wi, vsr));
            }
#endif
            for (; i < n; ++i) {
                wjr[i] += (wkr[i] * sr - wki[i] * si);
                wji[i] += (wkr[i] * si + wki[i] * sr);
            }
        }
    }
    for (int j = 0; j < n; ++j) {
        std::memcpy(Wr + static_cast<size_t>(j) * static_cast<size_t>(ldw), br[j], static_cast<size_t>(n) * sizeof(float));
        std::memcpy(Wi + static_cast<size_t>(j) * static_cast<size_t>(ldw), bi[j], static_cast<size_t>(n) * sizeof(float));
    }
    return 0;
}

/* Parallel bottom-up CTRTRI: inverts all 64x64 diagonal leaves in parallel (with upper
 * zeroing), merges 64x64 pairs in parallel via L1D-hot NEON, and doubles >=128 with
 * zero-alloc thread_local scratch + M-tiled 3M SME SGEMM! */
struct ZmxpCtrtriLeafCtx {
    int n;
    int n_blocks;
    bool unit_diag;
    const float *Lr, *Li;
    int ldl;
    float *Wr, *Wi;
    int ldw;
    int t_rc[kZmxpAllTeamMax];
};

static void zmxp_ctrtri_leaf_worker(int tid, int nthreads, void *opaque) {
    ZmxpCtrtriLeafCtx *ctx = static_cast<ZmxpCtrtriLeafCtx *>(opaque);
    const int bs = kZmxpTrtriLeafBlock;
    const size_t ldl = static_cast<size_t>(ctx->ldl);
    const size_t ldw = static_cast<size_t>(ctx->ldw);
    int rc = 0;
    for (int b = tid; b < ctx->n_blocks; b += nthreads) {
        const int b0 = b * bs;
        const int bn = std::min(bs, ctx->n - b0);
        if (b0 > 0) {
            for (int j = b0; j < b0 + bn; ++j) {
                std::memset(ctx->Wr + static_cast<size_t>(j) * ldw, 0, static_cast<size_t>(b0) * sizeof(float));
                std::memset(ctx->Wi + static_cast<size_t>(j) * ldw, 0, static_cast<size_t>(b0) * sizeof(float));
            }
        }
        const size_t loff = static_cast<size_t>(b0) * ldl + static_cast<size_t>(b0);
        const size_t woff = static_cast<size_t>(b0) * ldw + static_cast<size_t>(b0);
        if (zmxp_ctrtri_lower_leaf(bn, ctx->unit_diag,
                                   ctx->Lr + loff, ctx->Li + loff, ctx->ldl,
                                   ctx->Wr + woff, ctx->Wi + woff, ctx->ldw) != 0) {
            rc = 1;
        }
    }
    ctx->t_rc[tid] = rc;
}

static void zmxp_ctrtri_small_cgemm(
    int M, int N, int K, float sign_a,
    const float *Ar, const float *Ai, int lda,
    const float *Br, const float *Bi, int ldb,
    float *Cr, float *Ci, int ldc, bool lower_a, bool lower_b) {
    const size_t lda_sz = static_cast<size_t>(lda);
    const size_t ldb_sz = static_cast<size_t>(ldb);
    const size_t ldc_sz = static_cast<size_t>(ldc);
    for (int j = 0; j < N; ++j) {
        float *cr = Cr + static_cast<size_t>(j) * ldc_sz;
        float *ci = Ci + static_cast<size_t>(j) * ldc_sz;
        std::memset(cr, 0, static_cast<size_t>(M) * sizeof(float));
        std::memset(ci, 0, static_cast<size_t>(M) * sizeof(float));
        const float *br = Br + static_cast<size_t>(j) * ldb_sz;
        const float *bi = Bi + static_cast<size_t>(j) * ldb_sz;
        const int k0 = lower_b ? j : 0;
        for (int k = k0; k < K; ++k) {
            const float sr = sign_a * br[k];
            const float si = sign_a * bi[k];
            if (sr == 0.0f && si == 0.0f) continue;
            const float *ar = Ar + static_cast<size_t>(k) * lda_sz;
            const float *ai = Ai + static_cast<size_t>(k) * lda_sz;
            int i = lower_a ? k : 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vsr = vdupq_n_f32(sr), vsi = vdupq_n_f32(si);
            for (; i + 3 < M; i += 4) {
                const float32x4_t arv = vld1q_f32(ar + i), aiv = vld1q_f32(ai + i);
                vst1q_f32(cr + i, vfmsq_f32(vfmaq_f32(vld1q_f32(cr + i), arv, vsr), aiv, vsi));
                vst1q_f32(ci + i, vfmaq_f32(vfmaq_f32(vld1q_f32(ci + i), arv, vsi), aiv, vsr));
            }
#endif
            for (; i < M; ++i) {
                cr[i] += (ar[i] * sr - ai[i] * si);
                ci[i] += (ar[i] * si + ai[i] * sr);
            }
        }
    }
}

struct ZmxpCtrtriMerge64Ctx {
    int n;
    int n_pairs;
    const float *Lr, *Li;
    int ldl;
    float *Wr, *Wi;
    int ldw;
};

static void zmxp_ctrtri_merge64_worker(int tid, int nthreads, void *opaque) {
    const ZmxpCtrtriMerge64Ctx *ctx = static_cast<const ZmxpCtrtriMerge64Ctx *>(opaque);
    constexpr int kS = kZmxpTrtriLeafBlock;
    float tr[kS * kS], ti[kS * kS];
    const size_t ldl = static_cast<size_t>(ctx->ldl);
    const size_t ldw = static_cast<size_t>(ctx->ldw);
    for (int p = tid; p < ctx->n_pairs; p += nthreads) {
        const int b0 = p * (2 * kS);
        const int n1 = kS;
        const int n2 = std::min(kS, ctx->n - (b0 + n1));
        if (n2 <= 0) continue;
        const size_t l21_off = static_cast<size_t>(b0) * ldl + static_cast<size_t>(b0 + n1);
        const size_t w11_off = static_cast<size_t>(b0) * ldw + static_cast<size_t>(b0);
        const size_t w21_off = static_cast<size_t>(b0) * ldw + static_cast<size_t>(b0 + n1);
        const size_t w22_off = static_cast<size_t>(b0 + n1) * ldw + static_cast<size_t>(b0 + n1);
        /* T = -W22 * L21 (W22 is lower triangular -> skips upper zeros!) */
        zmxp_ctrtri_small_cgemm(
            n2, n1, n2, -1.0f,
            ctx->Wr + w22_off, ctx->Wi + w22_off, ctx->ldw,
            ctx->Lr + l21_off, ctx->Li + l21_off, ctx->ldl,
            tr, ti, n2, true, false);
        /* W21 = T * W11 (W11 is lower triangular -> skips upper zeros!) */
        zmxp_ctrtri_small_cgemm(
            n2, n1, n1, 1.0f,
            tr, ti, n2,
            ctx->Wr + w11_off, ctx->Wi + w11_off, ctx->ldw,
            ctx->Wr + w21_off, ctx->Wi + w21_off, ctx->ldw, false, true);
    }
}

static int zmxp_ctrtri_lower_rec(
    int n, bool unit_diag, const float *Lr, const float *Li, int ldl,
    float *Wr, float *Wi, int ldw) {
    if (n <= kZmxpTrtriLeafBlock) {
        return zmxp_ctrtri_lower_leaf(n, unit_diag, Lr, Li, ldl, Wr, Wi, ldw);
    }
    const int bs = kZmxpTrtriLeafBlock;
    const int n_blocks = (n + bs - 1) / bs;
    ZmxpCtrtriLeafCtx lctx = {};
    lctx.n = n; lctx.n_blocks = n_blocks; lctx.unit_diag = unit_diag;
    lctx.Lr = Lr; lctx.Li = Li; lctx.ldl = ldl;
    lctx.Wr = Wr; lctx.Wi = Wi; lctx.ldw = ldw;
    const int nw_leaf = zmxp_run_team_or_gcd(std::min(n_blocks, kZmxpAllTeamMax), zmxp_ctrtri_leaf_worker, &lctx);
    for (int t = 0; t < nw_leaf; ++t) {
        if (lctx.t_rc[t] != 0) return 1;
    }

    /* Level 0 (cur == 64): parallel L1D-hot NEON merges across all 64x64 pairs. */
    const int n_pairs0 = (n + 2 * bs - 1) / (2 * bs);
    ZmxpCtrtriMerge64Ctx mctx = {n, n_pairs0, Lr, Li, ldl, Wr, Wi, ldw};
    if (n_pairs0 > 1) {
        (void)zmxp_run_team_or_gcd(std::min(n_pairs0, kZmxpAllTeamMax), zmxp_ctrtri_merge64_worker, &mctx);
    } else {
        zmxp_ctrtri_merge64_worker(0, 1, &mctx);
    }

    /* Levels >= 128: bottom-up doubling with zero-alloc thread_local scratch + 3M SME SGEMM! */
    const size_t ldl_sz = static_cast<size_t>(ldl);
    const size_t ldw_sz = static_cast<size_t>(ldw);
    thread_local std::vector<float> tl_tr, tl_ti;
    for (int cur = 2 * bs; cur < n; cur *= 2) {
        for (int b0 = 0; b0 + cur < n; b0 += 2 * cur) {
            const int n1 = cur;
            const int n2 = std::min(cur, n - (b0 + cur));
            const size_t need = static_cast<size_t>(n2) * static_cast<size_t>(n1);
            zmxp_grow_planar_scratch(tl_tr, tl_ti, need);
            const size_t l21_off = static_cast<size_t>(b0) * ldl_sz + static_cast<size_t>(b0 + n1);
            const size_t w11_off = static_cast<size_t>(b0) * ldw_sz + static_cast<size_t>(b0);
            const size_t w21_off = static_cast<size_t>(b0) * ldw_sz + static_cast<size_t>(b0 + n1);
            const size_t w22_off = static_cast<size_t>(b0 + n1) * ldw_sz + static_cast<size_t>(b0 + n1);
            if (zmxp_cgemm_cpu_planar(
                    OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, false,
                    n2, n1, n2, -1.0f, Wr + w22_off, Wi + w22_off, ldw,
                    Lr + l21_off, Li + l21_off, ldl, 0.0f, tl_tr.data(), tl_ti.data(), n2) != 0) {
                return 1;
            }
            if (zmxp_cgemm_cpu_planar(
                    OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, false,
                    n2, n1, n1, 1.0f, tl_tr.data(), tl_ti.data(), n2,
                    Wr + w11_off, Wi + w11_off, ldw, 0.0f, Wr + w21_off, Wi + w21_off, ldw) != 0) {
                return 1;
            }
        }
    }
    return 0;
}

static int zmxp_ctrtri_lower_guarded(
    int n, bool unit_diag, const float *Lr, const float *Li, int ldl,
    float *Wr, float *Wi, int ldw, double cond_limit,
    float *out_max_wr = nullptr, float *out_max_wi = nullptr) {
    if (zmxp_ctrtri_lower_rec(n, unit_diag, Lr, Li, ldl, Wr, Wi, ldw) != 0) return 1;
    /* Fast NEON-friendly L1 upper bound + fused max_wr/max_wi scan (0 extra passes!). */
    thread_local std::vector<float> rsum_l, rsum_w;
    rsum_l.assign(static_cast<size_t>(n), unit_diag ? 1.0f : 0.0f);
    rsum_w.assign(static_cast<size_t>(n), 0.0f);
    float *rl = rsum_l.data(), *rw = rsum_w.data();
    float max_wr = 0.0f, max_wi = 0.0f;
#if defined(__APPLE__) && defined(__aarch64__)
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    uint32x4_t vbad = vdupq_n_u32(0u);
    float32x4_t vmwr = vdupq_n_f32(0.0f), vmwi = vdupq_n_f32(0.0f);
#endif
    for (int j = 0; j < n; ++j) {
        const float *ljr = Lr + static_cast<size_t>(j) * static_cast<size_t>(ldl);
        const float *lji = Li + static_cast<size_t>(j) * static_cast<size_t>(ldl);
        const float *wjr = Wr + static_cast<size_t>(j) * static_cast<size_t>(ldw);
        const float *wji = Wi + static_cast<size_t>(j) * static_cast<size_t>(ldw);
        int i = unit_diag ? (j + 1) : j;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; i + 3 < n; i += 4) {
            const float32x4_t vr = vld1q_f32(ljr + i), vi = vld1q_f32(lji + i);
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vr), exp_m), exp_m));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vi), exp_m), exp_m));
            vst1q_f32(rl + i, vaddq_f32(vld1q_f32(rl + i), vaddq_f32(vabsq_f32(vr), vabsq_f32(vi))));
        }
#endif
        for (; i < n; ++i) {
            if (!std::isfinite(ljr[i]) || !std::isfinite(lji[i])) return 1;
            rl[i] += std::fabs(ljr[i]) + std::fabs(lji[i]);
        }
        i = j;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; i + 3 < n; i += 4) {
            const float32x4_t vr = vld1q_f32(wjr + i), vi = vld1q_f32(wji + i);
            const float32x4_t ar = vabsq_f32(vr), ai = vabsq_f32(vi);
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vr), exp_m), exp_m));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vi), exp_m), exp_m));
            vmwr = vmaxnmq_f32(vmwr, ar);
            vmwi = vmaxnmq_f32(vmwi, ai);
            vst1q_f32(rw + i, vaddq_f32(vld1q_f32(rw + i), vaddq_f32(ar, ai)));
        }
#endif
        for (; i < n; ++i) {
            if (!std::isfinite(wjr[i]) || !std::isfinite(wji[i])) return 1;
            const float ar = std::fabs(wjr[i]), ai = std::fabs(wji[i]);
            if (ar > max_wr) max_wr = ar;
            if (ai > max_wi) max_wi = ai;
            rw[i] += ar + ai;
        }
    }
#if defined(__APPLE__) && defined(__aarch64__)
    if (vmaxvq_u32(vbad) != 0u) return 1;
    max_wr = std::fmax(max_wr, vmaxnmvq_f32(vmwr));
    max_wi = std::fmax(max_wi, vmaxnmvq_f32(vmwi));
#endif
    double nl = 0.0, nw = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(rl[i]) || !std::isfinite(rw[i])) return 1;
        if (rl[i] > nl) nl = rl[i];
        if (rw[i] > nw) nw = rw[i];
    }
    const double cond = nl * nw;
    if (out_max_wr) *out_max_wr = max_wr;
    if (out_max_wi) *out_max_wi = max_wi;
    return (std::isfinite(cond) && cond <= 2.0 * cond_limit) ? 0 : 1;
}

/* ============================================================================
 * 5. Fused 1-Pass Complex FP64 Pre-Flight Scan + Power-of-2 Planar FP32 Pack
 * ============================================================================ */

struct ZmxpPreflightResult {
    double norm_a_inf = 0.0;
    double max_abs = 0.0;
    double min_nz = DBL_MAX;
    bool has_nonfinite = false;
    bool has_bad_hpd_diag = false;
};

/* O(1) 64-sample exponent estimate so scan + planar pack fuse into ONE DRAM pass! */
static bool zmxp_sample_exp_est(
    int N, const ozaki_complex64_t *A, int lda, bool lower_only,
    int &out_exp_est, bool &out_have_est, bool &out_bad_hpd) {
    out_exp_est = 0;
    out_have_est = false;
    out_bad_hpd = false;
    if (N <= 0) return true;

    double mx = 0.0;
    const size_t lda_sz = static_cast<size_t>(lda);
    const int step = (N > 8) ? ((N - 1) / 7) : 1;
    for (int ci = 0; ci < 8; ++ci) {
        const int j = (ci == 7) ? (N - 1) : (ci * step);
        if (j >= N) break;
        const ozaki_complex64_t *col = A + static_cast<size_t>(j) * lda_sz;
        if (lower_only) {
            const ozaki_complex64_t d = col[j];
            if (!std::isfinite(d.re) || !std::isfinite(d.im)) return false;
            if (!(d.re > 0.0) || d.im != 0.0) {
                out_bad_hpd = true;
                return false;
            }
            const double dm = std::fabs(d.re);
            if (dm > mx) mx = dm;
        }
        for (int ri = 0; ri < 8; ++ri) {
            const int i = (ri == 7) ? (N - 1) : (ri * step);
            if (i >= N) break;
            if (lower_only && i < j) continue;
            const double re = col[i].re, im = col[i].im;
            if (!std::isfinite(re) || !std::isfinite(im)) return false;
            const double cm = std::fmax(std::fabs(re), std::fabs(im));
            if (cm > mx) mx = cm;
        }
    }
    if (mx > 0.0 && std::isfinite(mx)) {
        int e = 0;
        (void)std::frexp(mx, &e);
        if (e > kZmxpMaxAbsExp) e = kZmxpMaxAbsExp;
        if (e < -kZmxpMaxAbsExp) e = -kZmxpMaxAbsExp;
        if (lower_only) {
            const int kh = (e >= 0) ? (e / 2) : -((-e + 1) / 2);
            e = 2 * kh;
        }
        out_exp_est = e;
        out_have_est = true;
    }
    return true;
}

struct ZmxpScanPackCtx {
    int N;
    const ozaki_complex64_t *A;
    size_t lda;
    float *Ar;
    float *Ai;
    size_t ld_f32;
    double scale_down;
    bool lower_only;
    double *row_partials;
    size_t row_stride;
    alignas(128) std::atomic<int> next_col{0};
    double t_max[kZmxpAllTeamMax];
    double t_min_nz[kZmxpAllTeamMax];
    int t_nonfinite[kZmxpAllTeamMax];
    int t_bad_diag[kZmxpAllTeamMax];
};

static inline void zmxp_scan_pack_col_range(
    const ozaki_complex64_t *src, float *dr, float *di, double *loc,
    int start, int end, double scale_down,
    double &lmax, double &lmin, bool &bad_nf, double *out_col_sum) {
    int i = start;
#if defined(__APPLE__) && defined(__aarch64__)
    const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    const uint64x2_t vzero_u  = vdupq_n_u64(0ULL);
    const uint64x2_t vlo_bits = vdupq_n_u64(0x21F0000000000000ULL); /* 2^-480 */
    const uint64x2_t vhi_bits = vdupq_n_u64(0x5DF0000000000000ULL); /* 2^+480 */
    const float64x2_t vzero = vdupq_n_f64(0.0);
    const float64x2_t vdmax = vdupq_n_f64(DBL_MAX);
    const float64x2_t vsc   = vdupq_n_f64(scale_down);
    uint64x2_t vbad = vdupq_n_u64(0ULL);
    float64x2_t vmax = vdupq_n_f64(0.0);
    float64x2_t vmin = vdmax;
    float64x2_t vcol = vdupq_n_f64(0.0);

    for (; i + 3 < end; i += 4) {
        const float64x2x2_t z0 = vld2q_f64(reinterpret_cast<const double *>(src + i));
        const float64x2x2_t z1 = vld2q_f64(reinterpret_cast<const double *>(src + i + 2));

        vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z0.val[0]), exp_mask), exp_mask));
        vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z0.val[1]), exp_mask), exp_mask));
        vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z1.val[0]), exp_mask), exp_mask));
        vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z1.val[1]), exp_mask), exp_mask));

        const float64x2_t ar0 = vabsq_f64(z0.val[0]), ai0 = vabsq_f64(z0.val[1]);
        const float64x2_t ar1 = vabsq_f64(z1.val[0]), ai1 = vabsq_f64(z1.val[1]);
        const float64x2_t cm0 = vmaxnmq_f64(ar0, ai0);
        const float64x2_t cm1 = vmaxnmq_f64(ar1, ai1);
        vmax = vmaxnmq_f64(vmax, vmaxnmq_f64(cm0, cm1));
        vmin = vminnmq_f64(vmin, vbslq_f64(vcgtq_f64(cm0, vzero), cm0, vdmax));
        vmin = vminnmq_f64(vmin, vbslq_f64(vcgtq_f64(cm1, vzero), cm1, vdmax));

        vst1q_f32(dr + i, vcombine_f32(vcvt_f32_f64(vmulq_f64(z0.val[0], vsc)),
                                       vcvt_f32_f64(vmulq_f64(z1.val[0], vsc))));
        vst1q_f32(di + i, vcombine_f32(vcvt_f32_f64(vmulq_f64(z0.val[1], vsc)),
                                       vcvt_f32_f64(vmulq_f64(z1.val[1], vsc))));

        const uint64x2_t u_cm0 = vreinterpretq_u64_f64(cm0);
        const uint64x2_t u_cm1 = vreinterpretq_u64_f64(cm1);
        const uint64x2_t ok0 = vandq_u64(vcleq_u64(u_cm0, vhi_bits),
                                         vorrq_u64(vceqq_u64(u_cm0, vzero_u), vcgeq_u64(u_cm0, vlo_bits)));
        const uint64x2_t ok1 = vandq_u64(vcleq_u64(u_cm1, vhi_bits),
                                         vorrq_u64(vceqq_u64(u_cm1, vzero_u), vcgeq_u64(u_cm1, vlo_bits)));
        const uint64x2_t all_ok = vandq_u64(ok0, ok1);
        if ((vgetq_lane_u64(all_ok, 0) & vgetq_lane_u64(all_ok, 1)) != 0ULL) {
            const float64x2_t m0 = vsqrtq_f64(vaddq_f64(vmulq_f64(ar0, ar0), vmulq_f64(ai0, ai0)));
            const float64x2_t m1 = vsqrtq_f64(vaddq_f64(vmulq_f64(ar1, ar1), vmulq_f64(ai1, ai1)));
            vst1q_f64(loc + i,     vaddq_f64(vld1q_f64(loc + i),     m0));
            vst1q_f64(loc + i + 2, vaddq_f64(vld1q_f64(loc + i + 2), m1));
            if (out_col_sum) vcol = vaddq_f64(vcol, vaddq_f64(m0, m1));
        } else {
            for (int t = 0; t < 4; ++t) {
                const double mag = std::hypot(src[i + t].re, src[i + t].im);
                loc[i + t] += mag;
                if (out_col_sum) *out_col_sum += mag;
            }
        }
    }
    if ((vgetq_lane_u64(vbad, 0) | vgetq_lane_u64(vbad, 1)) != 0ULL) bad_nf = true;
    const double lmx = vmaxnmvq_f64(vmax);
    const double lmn = vminnmvq_f64(vmin);
    if (lmx > lmax) lmax = lmx;
    if (lmn < lmin) lmin = lmn;
    if (out_col_sum) *out_col_sum += vgetq_lane_f64(vcol, 0) + vgetq_lane_f64(vcol, 1);
#endif
    for (; i < end; ++i) {
        const double re = src[i].re, im = src[i].im;
        if (!std::isfinite(re) || !std::isfinite(im)) {
            bad_nf = true;
        } else {
            const double cm = std::fmax(std::fabs(re), std::fabs(im));
            if (cm > lmax) lmax = cm;
            if (cm > 0.0 && cm < lmin) lmin = cm;
            const double mag = std::hypot(re, im);
            loc[i] += mag;
            if (out_col_sum) *out_col_sum += mag;
        }
        dr[i] = static_cast<float>(re * scale_down);
        di[i] = static_cast<float>(im * scale_down);
    }
}

static void zmxp_scan_pack_worker(int tid, int nthreads, void *opaque) {
    (void)nthreads;
    ZmxpScanPackCtx *ctx = static_cast<ZmxpScanPackCtx *>(opaque);
    const int N = ctx->N;
    const size_t n_sz = static_cast<size_t>(N);
    double *loc = ctx->row_partials + static_cast<size_t>(tid) * ctx->row_stride;
    std::memset(loc, 0, n_sz * sizeof(double));
    double lmax = 0.0, lmin = DBL_MAX;
    bool bad_nf = false, bad_diag = false;

    if (!ctx->lower_only) {
        const int chunk = 32;
        for (;;) {
            const int j0 = ctx->next_col.fetch_add(chunk, std::memory_order_relaxed);
            if (j0 >= N) break;
            const int j1 = std::min(j0 + chunk, N);
            for (int j = j0; j < j1; ++j) {
                const ozaki_complex64_t *src = ctx->A + static_cast<size_t>(j) * ctx->lda;
                float *dr = ctx->Ar + static_cast<size_t>(j) * ctx->ld_f32;
                float *di = ctx->Ai + static_cast<size_t>(j) * ctx->ld_f32;
                zmxp_scan_pack_col_range(src, dr, di, loc, 0, N, ctx->scale_down, lmax, lmin, bad_nf, nullptr);
            }
        }
    } else {
        /* Strictly lower-only (i >= j): NEVER touches strict upper triangle! */
        const int stripe = 32;
        for (;;) {
            const int j0 = ctx->next_col.fetch_add(stripe, std::memory_order_relaxed);
            if (j0 >= N) break;
            const int j1 = std::min(j0 + stripe, N);
            for (int j = j0; j < j1; ++j) {
                const ozaki_complex64_t *src = ctx->A + static_cast<size_t>(j) * ctx->lda;
                float *dr = ctx->Ar + static_cast<size_t>(j) * ctx->ld_f32;
                float *di = ctx->Ai + static_cast<size_t>(j) * ctx->ld_f32;
                const ozaki_complex64_t d = src[j];
                if (!std::isfinite(d.re) || !std::isfinite(d.im)) {
                    bad_nf = true;
                    bad_diag = true;
                } else {
                    if (!(d.re > 0.0) || d.im != 0.0) bad_diag = true;
                    const double cm = std::fmax(std::fabs(d.re), std::fabs(d.im));
                    if (cm > lmax) lmax = cm;
                    if (cm > 0.0 && cm < lmin) lmin = cm;
                }
                dr[j] = static_cast<float>(d.re * ctx->scale_down);
                di[j] = 0.0f;
                double col_sum = (std::isfinite(d.re) && std::isfinite(d.im)) ? std::hypot(d.re, d.im) : 0.0;
                zmxp_scan_pack_col_range(src, dr, di, loc, j + 1, N, ctx->scale_down, lmax, lmin, bad_nf, &col_sum);
                loc[j] += col_sum;
            }
        }
    }
    ctx->t_max[tid] = lmax;
    ctx->t_min_nz[tid] = lmin;
    ctx->t_nonfinite[tid] = bad_nf ? 1 : 0;
    ctx->t_bad_diag[tid] = bad_diag ? 1 : 0;
}

static ZmxpPreflightResult zmxp_scan_and_pack_f64_to_planar(
    int N, const ozaki_complex64_t *A, int lda,
    float *Ar, float *Ai, int ld_f32, double scale_down, bool lower_only) {
    ZmxpPreflightResult res;
    if (N <= 0) return res;
    const size_t n_sz = static_cast<size_t>(N);
    const int req_w = (N >= 256)
        ? ozaki_cpu_limit_threads(std::min(kZmxpAllTeamMax, zmxp_hw_ncpu())) : 1;
    size_t row_stride = (n_sz + 15u) & ~15u;
    if (N >= 1024 && (row_stride & 127u) == 0u) row_stride += 16u;
    const size_t need_p = static_cast<size_t>(req_w) * row_stride;
    thread_local std::vector<double> tl_partials;
    if (tl_partials.size() < need_p) tl_partials.resize(need_p);

    ZmxpScanPackCtx ctx;
    ctx.N = N;
    ctx.A = A;
    ctx.lda = static_cast<size_t>(lda);
    ctx.Ar = Ar;
    ctx.Ai = Ai;
    ctx.ld_f32 = static_cast<size_t>(ld_f32);
    ctx.scale_down = scale_down;
    ctx.lower_only = lower_only;
    ctx.row_partials = tl_partials.data();
    ctx.row_stride = row_stride;
    ctx.next_col.store(0, std::memory_order_relaxed);
    for (int t = 0; t < kZmxpAllTeamMax; ++t) {
        ctx.t_max[t] = 0.0;
        ctx.t_min_nz[t] = DBL_MAX;
        ctx.t_nonfinite[t] = 0;
        ctx.t_bad_diag[t] = 0;
    }

    const int nw = zmxp_run_team_or_gcd(req_w, zmxp_scan_pack_worker, &ctx);
    for (int t = 0; t < nw; ++t) {
        if (ctx.t_nonfinite[t]) res.has_nonfinite = true;
        if (ctx.t_bad_diag[t]) res.has_bad_hpd_diag = true;
        if (ctx.t_max[t] > res.max_abs) res.max_abs = ctx.t_max[t];
        if (ctx.t_min_nz[t] < res.min_nz) res.min_nz = ctx.t_min_nz[t];
    }
    if (res.has_nonfinite) {
        res.norm_a_inf = INFINITY;
        return res;
    }
    double best = 0.0;
    for (size_t i = 0; i < n_sz; ++i) {
        double s = 0.0;
        for (int t = 0; t < nw; ++t) s += tl_partials[static_cast<size_t>(t) * row_stride + i];
        if (!std::isfinite(s)) {
            res.norm_a_inf = INFINITY;
            return res;
        }
        if (s > best) best = s;
    }
    res.norm_a_inf = best;
    return res;
}

struct ZmxpRepackCtx {
    int N;
    const ozaki_complex64_t *A;
    size_t lda;
    float *Ar;
    float *Ai;
    size_t ld_f32;
    double scale_down;
    bool lower_only;
};

static void zmxp_repack_worker(int tid, int nthreads, void *opaque) {
    const ZmxpRepackCtx *ctx = static_cast<const ZmxpRepackCtx *>(opaque);
    const int N = ctx->N;
    const size_t n_sz = static_cast<size_t>(N);
    auto pack_col = [&](const ozaki_complex64_t *src, float *dr, float *di, int r0) {
        int i = r0;
#if defined(__APPLE__) && defined(__aarch64__)
        const float64x2_t vsc = vdupq_n_f64(ctx->scale_down);
        for (; i + 3 < N; i += 4) {
            const float64x2x2_t z0 = vld2q_f64(reinterpret_cast<const double *>(src + i));
            const float64x2x2_t z1 = vld2q_f64(reinterpret_cast<const double *>(src + i + 2));
            vst1q_f32(dr + i, vcombine_f32(vcvt_f32_f64(vmulq_f64(z0.val[0], vsc)),
                                           vcvt_f32_f64(vmulq_f64(z1.val[0], vsc))));
            vst1q_f32(di + i, vcombine_f32(vcvt_f32_f64(vmulq_f64(z0.val[1], vsc)),
                                           vcvt_f32_f64(vmulq_f64(z1.val[1], vsc))));
        }
#endif
        for (; i < N; ++i) {
            dr[i] = static_cast<float>(src[i].re * ctx->scale_down);
            di[i] = static_cast<float>(src[i].im * ctx->scale_down);
        }
    };
    if (ctx->lower_only) {
        const int stripe = 32;
        const int step = nthreads * stripe;
        for (int j0 = tid * stripe; j0 < N; j0 += step) {
            const int j1 = std::min(j0 + stripe, N);
            for (int j = j0; j < j1; ++j) {
                const ozaki_complex64_t *src = ctx->A + static_cast<size_t>(j) * ctx->lda;
                float *dr = ctx->Ar + static_cast<size_t>(j) * ctx->ld_f32;
                float *di = ctx->Ai + static_cast<size_t>(j) * ctx->ld_f32;
                pack_col(src, dr, di, j);
                di[j] = 0.0f;
            }
        }
    } else {
        const int j0 = static_cast<int>((n_sz * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads));
        const int j1 = static_cast<int>((n_sz * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads));
        for (int j = j0; j < j1; ++j) {
            pack_col(ctx->A + static_cast<size_t>(j) * ctx->lda,
                     ctx->Ar + static_cast<size_t>(j) * ctx->ld_f32,
                     ctx->Ai + static_cast<size_t>(j) * ctx->ld_f32, 0);
        }
    }
}

static void zmxp_repack_f64_to_planar(
    int N, const ozaki_complex64_t *A, int lda,
    float *Ar, float *Ai, int ld_f32, double scale_down, bool lower_only) {
    ZmxpRepackCtx ctx = {N, A, static_cast<size_t>(lda), Ar, Ai, static_cast<size_t>(ld_f32), scale_down, lower_only};
    if (N >= 256) {
        zmxp_run_team_or_gcd(kZmxpAllTeamMax, zmxp_repack_worker, &ctx);
    } else {
        zmxp_repack_worker(0, 1, &ctx);
    }
}

/* ---- Fused 1-Pass Complex FP64 Pre-Flight Scan + 2-Byte Planar (FP16/BF16) Pack + Exact FP32 Diag ---- */
struct ZmxpScanPack16Ctx {
    int N;
    const ozaki_complex64_t *A;
    size_t lda;
    uint16_t *Ar;
    uint16_t *Ai;
    float *diag_r;
    float *diag_i;
    size_t ld16;
    double scale_down;
    bool lower_only;
    bool is_bf16;
    double *row_partials;
    size_t row_stride;
    alignas(128) std::atomic<int> next_col{0};
    double t_max[kZmxpAllTeamMax];
    double t_min_nz[kZmxpAllTeamMax];
    int t_nonfinite[kZmxpAllTeamMax];
    int t_bad_diag[kZmxpAllTeamMax];
};

template <bool IsBf16>
static inline void zmxp_scan_pack16_col_range(
    const ozaki_complex64_t *src, uint16_t *dr, uint16_t *di, double *loc,
    int start, int end, double scale_down,
    double &lmax, double &lmin, bool &bad_nf, double *out_col_sum) {
    int i = start;
#if defined(__APPLE__) && defined(__aarch64__)
    const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    const uint64x2_t vzero_u  = vdupq_n_u64(0ULL);
    const uint64x2_t vlo_bits = vdupq_n_u64(0x21F0000000000000ULL);
    const uint64x2_t vhi_bits = vdupq_n_u64(0x5DF0000000000000ULL);
    const float64x2_t vzero = vdupq_n_f64(0.0);
    const float64x2_t vdmax = vdupq_n_f64(DBL_MAX);
    const float64x2_t vsc   = vdupq_n_f64(scale_down);
    uint64x2_t vbad = vdupq_n_u64(0ULL);
    float64x2_t vmax = vdupq_n_f64(0.0);
    float64x2_t vmin = vdmax;
    float64x2_t vcol = vdupq_n_f64(0.0);

    for (; i + 3 < end; i += 4) {
        const float64x2x2_t z0 = vld2q_f64(reinterpret_cast<const double *>(src + i));
        const float64x2x2_t z1 = vld2q_f64(reinterpret_cast<const double *>(src + i + 2));

        vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z0.val[0]), exp_mask), exp_mask));
        vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z0.val[1]), exp_mask), exp_mask));
        vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z1.val[0]), exp_mask), exp_mask));
        vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z1.val[1]), exp_mask), exp_mask));

        const float64x2_t ar0 = vabsq_f64(z0.val[0]), ai0 = vabsq_f64(z0.val[1]);
        const float64x2_t ar1 = vabsq_f64(z1.val[0]), ai1 = vabsq_f64(z1.val[1]);
        const float64x2_t cm0 = vmaxnmq_f64(ar0, ai0);
        const float64x2_t cm1 = vmaxnmq_f64(ar1, ai1);
        vmax = vmaxnmq_f64(vmax, vmaxnmq_f64(cm0, cm1));
        vmin = vminnmq_f64(vmin, vbslq_f64(vcgtq_f64(cm0, vzero), cm0, vdmax));
        vmin = vminnmq_f64(vmin, vbslq_f64(vcgtq_f64(cm1, vzero), cm1, vdmax));

        const float32x4_t fr = vcombine_f32(vcvt_f32_f64(vmulq_f64(z0.val[0], vsc)),
                                            vcvt_f32_f64(vmulq_f64(z1.val[0], vsc)));
        const float32x4_t fi = vcombine_f32(vcvt_f32_f64(vmulq_f64(z0.val[1], vsc)),
                                            vcvt_f32_f64(vmulq_f64(z1.val[1], vsc)));
        vst1_u16(dr + i, zmxp_f32x4_to_u16x4<IsBf16>(fr));
        vst1_u16(di + i, zmxp_f32x4_to_u16x4<IsBf16>(fi));

        const uint64x2_t u_cm0 = vreinterpretq_u64_f64(cm0);
        const uint64x2_t u_cm1 = vreinterpretq_u64_f64(cm1);
        const uint64x2_t ok0 = vandq_u64(vcleq_u64(u_cm0, vhi_bits),
                                         vorrq_u64(vceqq_u64(u_cm0, vzero_u), vcgeq_u64(u_cm0, vlo_bits)));
        const uint64x2_t ok1 = vandq_u64(vcleq_u64(u_cm1, vhi_bits),
                                         vorrq_u64(vceqq_u64(u_cm1, vzero_u), vcgeq_u64(u_cm1, vlo_bits)));
        const uint64x2_t all_ok = vandq_u64(ok0, ok1);
        if ((vgetq_lane_u64(all_ok, 0) & vgetq_lane_u64(all_ok, 1)) != 0ULL) {
            const float64x2_t m0 = vsqrtq_f64(vaddq_f64(vmulq_f64(ar0, ar0), vmulq_f64(ai0, ai0)));
            const float64x2_t m1 = vsqrtq_f64(vaddq_f64(vmulq_f64(ar1, ar1), vmulq_f64(ai1, ai1)));
            vst1q_f64(loc + i,     vaddq_f64(vld1q_f64(loc + i),     m0));
            vst1q_f64(loc + i + 2, vaddq_f64(vld1q_f64(loc + i + 2), m1));
            if (out_col_sum) vcol = vaddq_f64(vcol, vaddq_f64(m0, m1));
        } else {
            for (int t = 0; t < 4; ++t) {
                const double mag = std::hypot(src[i + t].re, src[i + t].im);
                loc[i + t] += mag;
                if (out_col_sum) *out_col_sum += mag;
            }
        }
    }
    if ((vgetq_lane_u64(vbad, 0) | vgetq_lane_u64(vbad, 1)) != 0ULL) bad_nf = true;
    const double lmx = vmaxnmvq_f64(vmax);
    const double lmn = vminnmvq_f64(vmin);
    if (lmx > lmax) lmax = lmx;
    if (lmn < lmin) lmin = lmn;
    if (out_col_sum) *out_col_sum += vgetq_lane_f64(vcol, 0) + vgetq_lane_f64(vcol, 1);
#endif
    for (; i < end; ++i) {
        const double re = src[i].re, im = src[i].im;
        if (!std::isfinite(re) || !std::isfinite(im)) {
            bad_nf = true;
        } else {
            const double cm = std::fmax(std::fabs(re), std::fabs(im));
            if (cm > lmax) lmax = cm;
            if (cm > 0.0 && cm < lmin) lmin = cm;
            const double mag = std::hypot(re, im);
            loc[i] += mag;
            if (out_col_sum) *out_col_sum += mag;
        }
        dr[i] = zmxp_f32_to_u16<IsBf16>(static_cast<float>(re * scale_down));
        di[i] = zmxp_f32_to_u16<IsBf16>(static_cast<float>(im * scale_down));
    }
}

template <bool IsBf16>
static void zmxp_scan_pack16_worker_t(int tid, int nthreads, void *opaque) {
    (void)nthreads;
    ZmxpScanPack16Ctx *ctx = static_cast<ZmxpScanPack16Ctx *>(opaque);
    const int N = ctx->N;
    const size_t n_sz = static_cast<size_t>(N);
    double *loc = ctx->row_partials + static_cast<size_t>(tid) * ctx->row_stride;
    std::memset(loc, 0, n_sz * sizeof(double));
    double lmax = 0.0, lmin = DBL_MAX;
    bool bad_nf = false, bad_diag = false;

    if (!ctx->lower_only) {
        const int chunk = 32;
        for (;;) {
            const int j0 = ctx->next_col.fetch_add(chunk, std::memory_order_relaxed);
            if (j0 >= N) break;
            const int j1 = std::min(j0 + chunk, N);
            for (int j = j0; j < j1; ++j) {
                const ozaki_complex64_t *src = ctx->A + static_cast<size_t>(j) * ctx->lda;
                uint16_t *dr = ctx->Ar + static_cast<size_t>(j) * ctx->ld16;
                uint16_t *di = ctx->Ai + static_cast<size_t>(j) * ctx->ld16;
                ctx->diag_r[j] = static_cast<float>(src[j].re * ctx->scale_down);
                ctx->diag_i[j] = static_cast<float>(src[j].im * ctx->scale_down);
                zmxp_scan_pack16_col_range<IsBf16>(src, dr, di, loc, 0, N, ctx->scale_down, lmax, lmin, bad_nf, nullptr);
            }
        }
    } else {
        /* Strictly lower-only (i >= j): NEVER touches strict upper triangle! */
        const int stripe = 32;
        for (;;) {
            const int j0 = ctx->next_col.fetch_add(stripe, std::memory_order_relaxed);
            if (j0 >= N) break;
            const int j1 = std::min(j0 + stripe, N);
            for (int j = j0; j < j1; ++j) {
                const ozaki_complex64_t *src = ctx->A + static_cast<size_t>(j) * ctx->lda;
                uint16_t *dr = ctx->Ar + static_cast<size_t>(j) * ctx->ld16;
                uint16_t *di = ctx->Ai + static_cast<size_t>(j) * ctx->ld16;
                const ozaki_complex64_t d = src[j];
                if (!std::isfinite(d.re) || !std::isfinite(d.im)) {
                    bad_nf = true;
                    bad_diag = true;
                } else {
                    if (!(d.re > 0.0) || d.im != 0.0) bad_diag = true;
                    const double cm = std::fmax(std::fabs(d.re), std::fabs(d.im));
                    if (cm > lmax) lmax = cm;
                    if (cm > 0.0 && cm < lmin) lmin = cm;
                }
                const float df = static_cast<float>(d.re * ctx->scale_down);
                ctx->diag_r[j] = df;
                ctx->diag_i[j] = 0.0f;
                dr[j] = zmxp_f32_to_u16<IsBf16>(df);
                di[j] = zmxp_f32_to_u16<IsBf16>(0.0f);
                double col_sum = (std::isfinite(d.re) && std::isfinite(d.im)) ? std::hypot(d.re, d.im) : 0.0;
                zmxp_scan_pack16_col_range<IsBf16>(src, dr, di, loc, j + 1, N, ctx->scale_down, lmax, lmin, bad_nf, &col_sum);
                loc[j] += col_sum;
            }
        }
    }
    ctx->t_max[tid] = lmax;
    ctx->t_min_nz[tid] = lmin;
    ctx->t_nonfinite[tid] = bad_nf ? 1 : 0;
    ctx->t_bad_diag[tid] = bad_diag ? 1 : 0;
}

static ZmxpPreflightResult zmxp_scan_and_pack_f64_to_planar16(
    int N, const ozaki_complex64_t *A, int lda,
    uint16_t *Ar, uint16_t *Ai, float *diag_r, float *diag_i, int ld16,
    double scale_down, bool lower_only, bool is_bf16) {
    ZmxpPreflightResult res;
    if (N <= 0) return res;
    const size_t n_sz = static_cast<size_t>(N);
    const int req_w = (N >= 256)
        ? ozaki_cpu_limit_threads(std::min(kZmxpAllTeamMax, zmxp_hw_ncpu())) : 1;
    /* Pad the stride to spread worker partials across cache sets. */
    size_t row_stride = (n_sz + 15u) & ~15u;
    if (N >= 1024 && (row_stride & 127u) == 0u) row_stride += 16u;
    const size_t need_p = static_cast<size_t>(req_w) * row_stride;
    thread_local std::vector<double> tl_partials;
    if (tl_partials.size() < need_p) tl_partials.resize(need_p);

    ZmxpScanPack16Ctx ctx;
    ctx.N = N; ctx.A = A; ctx.lda = static_cast<size_t>(lda);
    ctx.Ar = Ar; ctx.Ai = Ai; ctx.diag_r = diag_r; ctx.diag_i = diag_i;
    ctx.ld16 = static_cast<size_t>(ld16);
    ctx.scale_down = scale_down; ctx.lower_only = lower_only; ctx.is_bf16 = is_bf16;
    ctx.row_partials = tl_partials.data();
    ctx.row_stride = row_stride;
    ctx.next_col.store(0, std::memory_order_relaxed);
    for (int t = 0; t < kZmxpAllTeamMax; ++t) {
        ctx.t_max[t] = 0.0; ctx.t_min_nz[t] = DBL_MAX;
        ctx.t_nonfinite[t] = 0; ctx.t_bad_diag[t] = 0;
    }

    const int nw = zmxp_run_team_or_gcd(
        req_w, is_bf16 ? zmxp_scan_pack16_worker_t<true> : zmxp_scan_pack16_worker_t<false>, &ctx);
    for (int t = 0; t < nw; ++t) {
        if (ctx.t_nonfinite[t]) res.has_nonfinite = true;
        if (ctx.t_bad_diag[t]) res.has_bad_hpd_diag = true;
        if (ctx.t_max[t] > res.max_abs) res.max_abs = ctx.t_max[t];
        if (ctx.t_min_nz[t] < res.min_nz) res.min_nz = ctx.t_min_nz[t];
    }
    if (res.has_nonfinite) {
        res.norm_a_inf = INFINITY;
        return res;
    }
    double best = 0.0;
    for (size_t i = 0; i < n_sz; ++i) {
        double s = 0.0;
        for (int t = 0; t < nw; ++t) s += tl_partials[static_cast<size_t>(t) * row_stride + i];
        if (!std::isfinite(s)) {
            res.norm_a_inf = INFINITY;
            return res;
        }
        if (s > best) best = s;
    }
    res.norm_a_inf = best;
    return res;
}

struct ZmxpRepack16Ctx {
    int N;
    const ozaki_complex64_t *A;
    size_t lda;
    uint16_t *Ar;
    uint16_t *Ai;
    float *diag_r;
    float *diag_i;
    size_t ld16;
    double scale_down;
    bool lower_only;
};

template <bool IsBf16>
static void zmxp_repack16_worker_t(int tid, int nthreads, void *opaque) {
    const ZmxpRepack16Ctx *ctx = static_cast<const ZmxpRepack16Ctx *>(opaque);
    const int N = ctx->N;
    const size_t n_sz = static_cast<size_t>(N);
    auto pack_col = [&](const ozaki_complex64_t *src, uint16_t *dr, uint16_t *di, int r0) {
        int i = r0;
#if defined(__APPLE__) && defined(__aarch64__)
        const float64x2_t vsc = vdupq_n_f64(ctx->scale_down);
        for (; i + 3 < N; i += 4) {
            const float64x2x2_t z0 = vld2q_f64(reinterpret_cast<const double *>(src + i));
            const float64x2x2_t z1 = vld2q_f64(reinterpret_cast<const double *>(src + i + 2));
            const float32x4_t fr = vcombine_f32(vcvt_f32_f64(vmulq_f64(z0.val[0], vsc)),
                                                vcvt_f32_f64(vmulq_f64(z1.val[0], vsc)));
            const float32x4_t fi = vcombine_f32(vcvt_f32_f64(vmulq_f64(z0.val[1], vsc)),
                                                vcvt_f32_f64(vmulq_f64(z1.val[1], vsc)));
            vst1_u16(dr + i, zmxp_f32x4_to_u16x4<IsBf16>(fr));
            vst1_u16(di + i, zmxp_f32x4_to_u16x4<IsBf16>(fi));
        }
#endif
        for (; i < N; ++i) {
            dr[i] = zmxp_f32_to_u16<IsBf16>(static_cast<float>(src[i].re * ctx->scale_down));
            di[i] = zmxp_f32_to_u16<IsBf16>(static_cast<float>(src[i].im * ctx->scale_down));
        }
    };
    if (ctx->lower_only) {
        const int stripe = 32;
        const int step = nthreads * stripe;
        for (int j0 = tid * stripe; j0 < N; j0 += step) {
            const int j1 = std::min(j0 + stripe, N);
            for (int j = j0; j < j1; ++j) {
                const ozaki_complex64_t *src = ctx->A + static_cast<size_t>(j) * ctx->lda;
                uint16_t *dr = ctx->Ar + static_cast<size_t>(j) * ctx->ld16;
                uint16_t *di = ctx->Ai + static_cast<size_t>(j) * ctx->ld16;
                const float df = static_cast<float>(src[j].re * ctx->scale_down);
                ctx->diag_r[j] = df;
                ctx->diag_i[j] = 0.0f;
                dr[j] = zmxp_f32_to_u16<IsBf16>(df);
                di[j] = zmxp_f32_to_u16<IsBf16>(0.0f);
                pack_col(src, dr, di, j + 1);
            }
        }
    } else {
        const int j0 = static_cast<int>((n_sz * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads));
        const int j1 = static_cast<int>((n_sz * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads));
        for (int j = j0; j < j1; ++j) {
            const ozaki_complex64_t *src = ctx->A + static_cast<size_t>(j) * ctx->lda;
            ctx->diag_r[j] = static_cast<float>(src[j].re * ctx->scale_down);
            ctx->diag_i[j] = static_cast<float>(src[j].im * ctx->scale_down);
            pack_col(src,
                     ctx->Ar + static_cast<size_t>(j) * ctx->ld16,
                     ctx->Ai + static_cast<size_t>(j) * ctx->ld16, 0);
        }
    }
}

static void zmxp_repack_f64_to_planar16(
    int N, const ozaki_complex64_t *A, int lda,
    uint16_t *Ar, uint16_t *Ai, float *diag_r, float *diag_i, int ld16,
    double scale_down, bool lower_only, bool is_bf16) {
    ZmxpRepack16Ctx ctx = {N, A, static_cast<size_t>(lda), Ar, Ai, diag_r, diag_i,
                           static_cast<size_t>(ld16), scale_down, lower_only};
    auto fn = is_bf16 ? zmxp_repack16_worker_t<true> : zmxp_repack16_worker_t<false>;
    if (N >= 256) {
        zmxp_run_team_or_gcd(kZmxpAllTeamMax, fn, &ctx);
    } else {
        fn(0, 1, &ctx);
    }
}

/* ============================================================================
 * 6. Stage 1 Lookahead Factorizations on Planar (Ar_f32, Ai_f32)
 *    - LU with Schedule A+ Single-CB GPU ZTRTRI (U12_right = W * A12 -> A_right)
 *    - HPD Cholesky with Schedule A+ Single-CB GPU ZTRTRI (L21 = A21 * W^H -> PP/RP/RR)
 * ============================================================================ */

static int zmxp_choose_step_nb(
    int user_nb, bool is_apple10, bool is_chol, int rem, int total_n, bool is_first) {
    (void)is_chol;
    if (user_nb > 0) return std::min(user_nb, rem);
    const int env_nb = zmxp_parse_pos_env_int("OZAKI_ZMXP_NB", 32, 4096);
    if (env_nb > 0) return std::min(env_nb, rem);

    if (total_n <= 128) return rem;
    if (total_n <= 512) return std::min(64, rem);
    if (total_n <= 1536) return std::min(128, rem);
    if (total_n <= 3072) return std::min(256, rem);

    if (is_apple10) {
        if (total_n >= 12288) {
            const int env_nb0 = zmxp_parse_pos_env_int("OZAKI_ZMXP_NB0", 64, 2048);
            if (is_chol) {
                if (is_first) return std::min((env_nb0 > 0) ? env_nb0 : 256, rem);
                /* #306/#322 M5 Pro telemetry: NB0=256 + NB=512 + Split CB#1 -> 16.40+ TF! */
                if (rem >= 2048) return std::min(512, rem);
                if (rem >= 1024) return std::min(384, rem);
                return std::min(256, rem);
            }
            /* LU: NB0=512 avoids an extra full 16K x 16K 2B RMW pass (-50..70 ms GPU!). */
            if (is_first) return std::min((env_nb0 > 0) ? env_nb0 : 512, rem);
            if (rem >= 1536) return std::min(512, rem);
            return std::min(256, rem);
        }
        if (total_n >= 6144) {
            const int env_nb0 = zmxp_parse_pos_env_int("OZAKI_ZMXP_NB0", 64, 2048);
            if (is_first && env_nb0 > 0) return std::min(env_nb0, rem);
            if (rem >= 2048) return std::min(512, rem);
            if (rem >= 1024) return std::min(384, rem);
            return std::min(256, rem);
        }
        return std::min((rem >= 1536) ? 512 : 256, rem);
    }

    if (rem >= 2048) return std::min(384, rem);
    if (rem >= 1024) return std::min(256, rem);
    return std::min(128, rem);
}

static int zmxp_gpu_min_trailing(int N, bool is_apple10) {
    const int env_min = zmxp_parse_pos_env_int("OZAKI_ZMXP_GPU_MIN_TRAILING", 1, 4096);
    if (env_min > 0) return env_min;
    if (is_apple10) return 128;
    return (N < 1024) ? 64 : 128;
}

struct ZmxpStage1Timings {
    double gpu_trailing_ms = 0.0;
    double cpu_panel_ms = 0.0;
    double cpu_trsm_ms = 0.0;
    double cpu_swap_ms = 0.0;
    double lookahead_overlap_ms = 0.0;
    int gpu_3m_calls = 0;
    int gpu_4m_calls = 0;
};

/* Helper: compute packing parameters for operand (max_r, max_i). */
struct ZmxpOpScale {
    bool use_3m = false;
    int mode = 0;
    int e_r = 0;
    int e_i = 0;
    float s_r = 1.0f;
    float s_i = 1.0f;
    bool zero_r = true;
    bool zero_i = true;
};

static ZmxpOpScale zmxp_prepare_op_scale(
    bool allow_3m, int prec, int mode_if_3m, float max_r, float max_i) {
    ZmxpOpScale os;
    os.zero_r = !(max_r > 0.0f);
    os.zero_i = !(max_i > 0.0f);
    os.use_3m = zmxp_can_use_3m(allow_3m, prec, max_r, max_i);
    os.mode = os.use_3m ? mode_if_3m : 0;
    if (prec == OZAKI_ZMXP_PREC_FP32) {
        os.e_r = 0; os.e_i = 0; os.s_r = 1.0f; os.s_i = 1.0f;
        return os;
    }
    if (os.use_3m) {
        const float mj = std::fmax(max_r, max_i);
        int ej = 0;
        float sj = 1.0f;
        zmxp_compute_pow2_shift(mj, ej, sj);
        os.e_r = ej; os.e_i = ej; os.s_r = sj; os.s_i = sj;
    } else {
        zmxp_compute_pow2_shift(max_r, os.e_r, os.s_r);
        zmxp_compute_pow2_shift(max_i, os.e_i, os.s_i);
    }
    return os;
}

static bool zmxp_compute_4m_alphas(
    float sign, bool conj_b, const ZmxpOpScale &a, const ZmxpOpScale &b,
    float &a_rr, float &a_ii, float &a_ri, float &a_ir) {
    a_rr = (a.zero_r || b.zero_r) ? 0.0f : static_cast<float>(static_cast<double>(sign) * std::ldexp(1.0, a.e_r + b.e_r));
    a_ii = (a.zero_i || b.zero_i) ? 0.0f : static_cast<float>(static_cast<double>(conj_b ? sign : -sign) * std::ldexp(1.0, a.e_i + b.e_i));
    a_ri = (a.zero_r || b.zero_i) ? 0.0f : static_cast<float>(static_cast<double>(conj_b ? -sign : sign) * std::ldexp(1.0, a.e_r + b.e_i));
    a_ir = (a.zero_i || b.zero_r) ? 0.0f : static_cast<float>(static_cast<double>(sign) * std::ldexp(1.0, a.e_i + b.e_r));
    return std::isfinite(a_rr) && std::isfinite(a_ii) && std::isfinite(a_ri) && std::isfinite(a_ir);
}

/* Returns: 0=ok, 1=factor guard rejected (escalate), <0=fatal GPU/memory error. */
static int zmxp_stage1_lu_factor(
    const ozaki_metal_zgemm_runtime_t &rt,
    const ZmxpMetalPipelines &pipes,
    int prec,
    bool allow_3m,
    int user_nb,
    int N,
    ZmxpWorkspace &ws,
    int *ipiv,
    ZmxpStage1Timings &tm) {
    const bool is_apple10 = (rt.supports_apple10 != 0);
    const int gpu_min = zmxp_gpu_min_trailing(N, is_apple10);
    const bool use_trtri_opt = !ws.scratch.trtri_disabled && zmxp_parse_bool_env("OZAKI_ZMXP_TRTRI", is_apple10);
    const bool fused_3m = zmxp_parse_bool_env("OZAKI_ZMXP_FUSED", true);
    const size_t elem_b = zmxp_prec_elem_bytes(prec);
    const int swizzle = is_apple10 ? 3 : 2;

    float *Ar = ws.arena.re;
    float *Ai = ws.arena.im;
    const int ld = ws.arena.ld;
    const size_t ld_sz = static_cast<size_t>(ld);
    id<MTLBuffer> Ar_buf = ws.arena.buf_r;
    id<MTLBuffer> Ai_buf = ws.arena.buf_i;
    ZmxpPackScratch &scratch = ws.scratch;

    struct DefLeft { int p0; int p1; int next_piv; };
    std::vector<DefLeft> deferred_left;
    const auto catchup_left = [&](int col_limit, int piv_target) {
        const uint64_t ts0 = ozaki_mtl_now_ns();
        for (auto &seg : deferred_left) {
            if (seg.p1 > col_limit || seg.next_piv >= piv_target) continue;
            const size_t coff = static_cast<size_t>(seg.p0) * ld_sz;
            zmxp_claswp(seg.p1 - seg.p0, Ar + coff, Ai + coff, ld, seg.next_piv, piv_target, ipiv);
            seg.next_piv = piv_target;
        }
        tm.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts0);
    };

    /* Strict RAII unwind: async_cb drains BEFORE ws.scratch & ws.arena can be released! */
    ZmxpAsyncCbGuard async_cb;

    bool panel_ready = false;
    for (int k = 0; k < N; ) {
        const int jb = zmxp_choose_step_nb(user_nb, is_apple10, false, N - k, N, k == 0);
        const int m_panel = N - k;
        const int m_rem = N - k - jb;
        const int n_rem = N - k - jb;

        if (!panel_ready) {
            const uint64_t tp0 = ozaki_mtl_now_ns();
            const size_t kk = static_cast<size_t>(k) + static_cast<size_t>(k) * ld_sz;
            const int prc = zmxp_cgetrf_panel_guarded(m_panel, jb, Ar + kk, Ai + kk, ld, ipiv + k);
            tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
            if (prc != 0) return 1;
            for (int i = 0; i < jb; ++i) ipiv[k + i] += k;

            if (n_rem > 0) {
                const uint64_t ts0 = ozaki_mtl_now_ns();
                const size_t rc = static_cast<size_t>(k + jb) * ld_sz;
                zmxp_claswp(n_rem, Ar + rc, Ai + rc, ld, k, k + jb, ipiv);
                tm.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts0);
            }
        }
        panel_ready = false;

        if (m_rem <= 0 || n_rem <= 0) break;
        deferred_left.push_back({k, k + jb, k + jb});

        const int k_next = k + jb;
        const int jb_next = zmxp_choose_step_nb(user_nb, is_apple10, false, n_rem, N, false);
        const int n_right = n_rem - jb_next;

        const size_t off_l11 = static_cast<size_t>(k) + static_cast<size_t>(k) * ld_sz;
        const size_t off_l21 = static_cast<size_t>(k_next) + static_cast<size_t>(k) * ld_sz;
        const size_t off_us  = static_cast<size_t>(k) + static_cast<size_t>(k_next) * ld_sz;
        const size_t off_ur  = static_cast<size_t>(k) + static_cast<size_t>(k_next + jb_next) * ld_sz;
        const size_t off_as  = static_cast<size_t>(k_next) + static_cast<size_t>(k_next) * ld_sz;

        const bool use_gpu_right = (m_rem >= gpu_min && n_right >= gpu_min);
        const bool use_gpu_full  = (m_rem >= gpu_min && n_rem >= gpu_min);

        if (use_gpu_right && n_right > 0) {
            /* 1. Compute U12_strip on CPU. */
            {
                const uint64_t tt0 = ozaki_mtl_now_ns();
                if (zmxp_ctrsm_left_lower_unit(jb, jb_next, Ar + off_l11, Ai + off_l11, ld,
                                               Ar + off_us, Ai + off_us, ld) != 0) {
                    return 1;
                }
                tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
            }

            /* 2. Scan L21 and U12_strip for finiteness, pow2 shift & 3M eligibility. */
            float mr_l21 = 0.0f, mi_l21 = 0.0f, mr_us = 0.0f, mi_us = 0.0f;
            if (!zmxp_scan_planar_f32_rect(m_rem, jb, Ar + off_l21, Ai + off_l21, ld, mr_l21, mi_l21) ||
                !zmxp_scan_planar_f32_rect(jb, jb_next, Ar + off_us, Ai + off_us, ld, mr_us, mi_us)) {
                return 1;
            }
            const ZmxpOpScale sc_l21 = zmxp_prepare_op_scale(allow_3m, prec, 1, mr_l21, mi_l21);
            const ZmxpOpScale sc_us  = zmxp_prepare_op_scale(sc_l21.use_3m, prec, 1, mr_us, mi_us);
            const bool strip_3m = sc_l21.use_3m && sc_us.use_3m;
            const bool l21_nonzero = (!sc_l21.zero_r || !sc_l21.zero_i);
            const bool us_nonzero  = (!sc_us.zero_r || !sc_us.zero_i);

            float alpha_strip_3m = 0.0f;
            float s_rr = 0.0f, s_ii = 0.0f, s_ri = 0.0f, s_ir = 0.0f;
            if (strip_3m) {
                alpha_strip_3m = -static_cast<float>(std::ldexp(1.0, sc_l21.e_r + sc_us.e_r));
                if (!std::isfinite(alpha_strip_3m)) return 1;
            } else {
                if (!zmxp_compute_4m_alphas(-1.0f, false, sc_l21, sc_us, s_rr, s_ii, s_ri, s_ir)) return 1;
            }

            const int m_pad  = ozaki_mtl_round_up_i(m_rem, pipes.tile.gemm_sn);
            const int k_pad  = ozaki_mtl_round_up_i(jb, 32);
            const int ns_pad = ozaki_mtl_round_up_i(jb_next, pipes.tile.gemm_sm);
            const int nr_pad = ozaki_mtl_round_up_i(n_right, pipes.tile.gemm_sm);
            const size_t a_planes = sc_l21.use_3m ? 3u : 2u;
            const size_t b_planes = allow_3m ? 3u : 2u;
            if (!scratch.ensure(rt.dev, scratch.buf_a,
                                             a_planes * static_cast<size_t>(m_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                !scratch.ensure(rt.dev, scratch.buf_b0,
                                             b_planes * static_cast<size_t>(ns_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                !scratch.ensure(rt.dev, scratch.buf_b1,
                                             b_planes * static_cast<size_t>(nr_pad) * static_cast<size_t>(k_pad) * elem_b)) {
                return -2;
            }

            bool want_trtri = use_trtri_opt && jb >= 256 && n_right >= 1024;
            const int w_ld = want_trtri ? ozaki_mtl_round_up_i(jb, 32) : 0;
            const int jb_pad = want_trtri ? ozaki_mtl_round_up_i(jb, pipes.tile.gemm_sn) : 0;
            if (want_trtri) {
                const size_t w_bytes = static_cast<size_t>(w_ld) * static_cast<size_t>(jb) * sizeof(float);
                const size_t wp_bytes = b_planes * static_cast<size_t>(jb_pad) * static_cast<size_t>(k_pad) * elem_b;
                want_trtri = scratch.try_ensure(rt.dev, {{&scratch.buf_wr, w_bytes},
                                                        {&scratch.buf_wi, w_bytes},
                                                        {&scratch.buf_wp, wp_bytes},
                                                        {&scratch.buf_scale, sizeof(ozaki_zmxp_gpu_scale_t)}});
            }

            /* 3. Overlap #1: CPU (W = L11^{-1} + scans OR U12_right TRSM) || GPU (pack L21 + A_strip). */
            int u12_rc = 0;
            int w_rc = 1;
            bool a12_ok = true, w_ok = false;
            float mr_w = 0.0f, mi_w = 0.0f, mr_a12 = 0.0f, mi_a12 = 0.0f;
            uint64_t u12_s = 0, u12_e = 0;
            ZmxpGroupJoin u12_join;
            float *wr_ptr = want_trtri ? static_cast<float *>(scratch.buf_wr.contents) : nullptr;
            float *wi_ptr = want_trtri ? static_cast<float *>(scratch.buf_wi.contents) : nullptr;
            const bool overlap_cpu1 = want_trtri || (n_right >= 128);
            if (overlap_cpu1) {
                /* Internal planar CTRTRI/CTRSM uses heap scratch and a 32 KiB
                 * CTRSM leaf. Its updates call only the SME/NEON SGEMM. */
                u12_join.group = dispatch_group_create();
                if (u12_join.group) {
                    if (want_trtri) {
                        int *wrc_p = &w_rc;
                        bool *a12_ok_p = &a12_ok, *w_ok_p = &w_ok;
                        float *mrw_p = &mr_w, *miw_p = &mi_w, *mra_p = &mr_a12, *mia_p = &mi_a12;
                        uint64_t *ts_p = &u12_s, *te_p = &u12_e;
                        dispatch_group_async(
                            u12_join.group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                                *ts_p = ozaki_mtl_now_ns();
                                *wrc_p = zmxp_run_allocating_task([&] {
                                    const int rc = zmxp_ctrtri_lower_guarded(
                                        jb, true, Ar + off_l11, Ai + off_l11, ld, wr_ptr, wi_ptr, w_ld, 1e6);
                                    *a12_ok_p = zmxp_scan_planar_f32_rect(
                                        jb, n_right, Ar + off_ur, Ai + off_ur, ld, *mra_p, *mia_p);
                                    if (rc == 0 && *a12_ok_p) {
                                        *w_ok_p = zmxp_scan_planar_f32_rect(
                                            jb, jb, wr_ptr, wi_ptr, w_ld, *mrw_p, *miw_p);
                                    }
                                    return rc;
                                });
                                *te_p = ozaki_mtl_now_ns();
                            });
                    } else {
                        int *rc_p = &u12_rc;
                        uint64_t *ts_p = &u12_s, *te_p = &u12_e;
                        dispatch_group_async(
                            u12_join.group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                                *ts_p = ozaki_mtl_now_ns();
                                *rc_p = zmxp_run_allocating_task([&] {
                                    return zmxp_ctrsm_left_lower_unit(
                                        jb, n_right, Ar + off_l11, Ai + off_l11, ld, Ar + off_ur, Ai + off_ur, ld);
                                });
                                *te_p = ozaki_mtl_now_ns();
                            });
                    }
                }
            }

            const uint64_t tg_s0 = ozaki_mtl_now_ns();
            bool strip_ok = true;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                if (!enc) {
                    strip_ok = false;
                } else {
                    bool ok = zmxp_encode_pack_trans(
                        enc, pipes, prec, Ar_buf, Ai_buf, ld, k_next, k,
                        m_rem, jb, m_pad, k_pad, sc_l21.mode, sc_l21.s_r, sc_l21.s_i, scratch.buf_a);
                    if (ok && l21_nonzero && us_nonzero) {
                        ok = zmxp_encode_pack_copy(
                            enc, pipes, prec, Ar_buf, Ai_buf, ld, k, k_next,
                            jb_next, jb, ns_pad, k_pad, strip_3m ? 1 : 0, sc_us.s_r, sc_us.s_i, scratch.buf_b0);
                        if (ok) {
                            if (strip_3m) {
                                ok = zmxp_encode_gemm_3m_dispatch(
                                    enc, pipes, prec, fused_3m,
                                    scratch.buf_a, 0, m_pad, scratch.buf_b0, 0, ns_pad, 2,
                                    Ar_buf, Ai_buf, ld, k_next, k_next, m_rem, jb_next, m_pad, ns_pad, k_pad,
                                    0, alpha_strip_3m, 1.0f, swizzle);
                                if (ok) tm.gpu_3m_calls++;
                            } else {
                                ok = zmxp_encode_gemm_4m_dispatch(
                                    enc, pipes, prec,
                                    scratch.buf_a, 0, m_pad, scratch.buf_b0, 0, ns_pad,
                                    Ar_buf, Ai_buf, ld, k_next, k_next, m_rem, jb_next, m_pad, ns_pad, k_pad,
                                    s_rr, s_ii, s_ri, s_ir, 1.0f, swizzle);
                                if (ok) tm.gpu_4m_calls++;
                            }
                        }
                    }
                    [enc endEncoding];
                    if (!ok) {
                        strip_ok = false;
                    } else {
                        [cb commit];
                        [cb waitUntilCompleted];
                        strip_ok = (cb.status == MTLCommandBufferStatusCompleted);
                    }
                }
            }
            const uint64_t tg_s1 = ozaki_mtl_now_ns();

            if (u12_join.group) {
                u12_join.wait();
                tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(u12_e - u12_s);
                const uint64_t ov_s = std::max(tg_s0, u12_s);
                const uint64_t ov_e = std::min(tg_s1, u12_e);
                if (ov_e > ov_s) tm.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
            } else if (want_trtri) {
                const uint64_t tt0 = ozaki_mtl_now_ns();
                w_rc = zmxp_ctrtri_lower_guarded(jb, true, Ar + off_l11, Ai + off_l11, ld, wr_ptr, wi_ptr, w_ld, 1e6);
                a12_ok = zmxp_scan_planar_f32_rect(jb, n_right, Ar + off_ur, Ai + off_ur, ld, mr_a12, mi_a12);
                if (w_rc == 0 && a12_ok) {
                    w_ok = zmxp_scan_planar_f32_rect(jb, jb, wr_ptr, wi_ptr, w_ld, mr_w, mi_w);
                }
                tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
            } else {
                const uint64_t tt0 = ozaki_mtl_now_ns();
                u12_rc = zmxp_ctrsm_left_lower_unit(
                    jb, n_right, Ar + off_l11, Ai + off_l11, ld, Ar + off_ur, Ai + off_ur, ld);
                tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
            }
            if (w_rc == -2 || u12_rc == -2) return -2;
            if (!strip_ok) return -1;
            tm.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tg_s1 - tg_s0);

            bool trtri_gpu_ready = false;
            ZmxpOpScale sc_w, sc_a12;
            bool u12_3m = false;
            float alpha_u12_3m = 1.0f;
            float u_rr = 0.0f, u_ii = 0.0f, u_ri = 0.0f, u_ir = 0.0f;
            if (want_trtri) {
                if (!a12_ok) return 1;
                if (w_rc == 0 && w_ok) {
                    sc_w = zmxp_prepare_op_scale(allow_3m, prec, 1, mr_w, mi_w);
                    sc_a12 = zmxp_prepare_op_scale(sc_w.use_3m, prec, 1, mr_a12, mi_a12);
                    u12_3m = sc_w.use_3m && sc_a12.use_3m;
                    if (u12_3m) {
                        alpha_u12_3m = static_cast<float>(std::ldexp(1.0, sc_w.e_r + sc_a12.e_r));
                        if (std::isfinite(alpha_u12_3m)) trtri_gpu_ready = true;
                    } else {
                        if (zmxp_compute_4m_alphas(1.0f, false, sc_w, sc_a12, u_rr, u_ii, u_ri, u_ir)) {
                            trtri_gpu_ready = true;
                        }
                    }
                }
                if (!trtri_gpu_ready) {
                    const uint64_t tt0 = ozaki_mtl_now_ns();
                    u12_rc = zmxp_ctrsm_left_lower_unit(
                        jb, n_right, Ar + off_l11, Ai + off_l11, ld, Ar + off_ur, Ai + off_ur, ld);
                    tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                }
            }
            if (u12_rc != 0) return 1;

            /* 4. Submit ASYNC GPU trailing update (Schedule A+ single-CB or classic A_right). */
            uint64_t tg_r0 = 0;
            bool async_launched = false;
            bool check_dyn_scale = false;
            if (trtri_gpu_ready) {
                tg_r0 = ozaki_mtl_now_ns();
                if (!sc_a12.zero_r || !sc_a12.zero_i) {
                    ozaki_zmxp_gpu_scale_t *sc_ptr =
                        static_cast<ozaki_zmxp_gpu_scale_t *>(scratch.buf_scale.contents);
                    std::memset(sc_ptr, 0, sizeof(*sc_ptr));
                    const float l_rr = sc_l21.zero_r ? 0.0f : -static_cast<float>(std::ldexp(1.0, sc_l21.e_r));
                    const float l_ii = sc_l21.zero_i ? 0.0f : +static_cast<float>(std::ldexp(1.0, sc_l21.e_i));
                    const float l_ri = sc_l21.zero_r ? 0.0f : -static_cast<float>(std::ldexp(1.0, sc_l21.e_r));
                    const float l_ir = sc_l21.zero_i ? 0.0f : -static_cast<float>(std::ldexp(1.0, sc_l21.e_i));
                    if (!std::isfinite(l_rr) || !std::isfinite(l_ii)) return 1;

                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                        if (!enc) return -1;
                        bool ok =
                            zmxp_encode_pack_trans(
                                enc, pipes, prec, scratch.buf_wr, scratch.buf_wi, w_ld, 0, 0,
                                jb, jb, jb_pad, k_pad, u12_3m ? 1 : 0, sc_w.s_r, sc_w.s_i, scratch.buf_wp) &&
                            zmxp_encode_pack_copy(
                                enc, pipes, prec, Ar_buf, Ai_buf, ld, k, k_next + jb_next,
                                n_right, jb, nr_pad, k_pad, u12_3m ? 1 : 0, sc_a12.s_r, sc_a12.s_i, scratch.buf_b1);
                        if (ok) {
                            if (u12_3m) {
                                ok = zmxp_encode_gemm_3m_dispatch(
                                    enc, pipes, prec, fused_3m,
                                    scratch.buf_wp, 0, jb_pad, scratch.buf_b1, 0, nr_pad, 2,
                                    Ar_buf, Ai_buf, ld, k, k_next + jb_next, jb, n_right, jb_pad, nr_pad, k_pad,
                                    0, alpha_u12_3m, 0.0f, swizzle);
                                if (ok) tm.gpu_3m_calls++;
                            } else {
                                ok = zmxp_encode_gemm_4m_dispatch(
                                    enc, pipes, prec,
                                    scratch.buf_wp, 0, jb_pad, scratch.buf_b1, 0, nr_pad,
                                    Ar_buf, Ai_buf, ld, k, k_next + jb_next, jb, n_right, jb_pad, nr_pad, k_pad,
                                    u_rr, u_ii, u_ri, u_ir, 0.0f, swizzle);
                                if (ok) tm.gpu_4m_calls++;
                            }
                        }
                        if (ok) {
                            ok = zmxp_encode_panel_scale_planar(
                                enc, pipes, prec, Ar_buf, Ai_buf, ld, k, k_next + jb_next,
                                jb, n_right, sc_l21.use_3m, scratch.buf_scale);
                        }
                        if (ok && l21_nonzero) {
                            ok = zmxp_encode_pack_copy_dyn(
                                     enc, pipes, prec, Ar_buf, Ai_buf, ld, k, k_next + jb_next,
                                     n_right, jb, nr_pad, k_pad, 1, scratch.buf_scale, scratch.buf_b1) &&
                                 zmxp_encode_gemm_dyn_dispatch(
                                     enc, pipes, prec,
                                     scratch.buf_a, 0, m_pad, scratch.buf_b1, 0, nr_pad, 2,
                                     Ar_buf, Ai_buf, ld, k_next, k_next + jb_next, m_rem, n_right, m_pad, nr_pad, k_pad,
                                     0, (prec != OZAKI_ZMXP_PREC_FP32) ? 1 : 0, 0,
                                     l_rr, l_ii, l_ri, l_ir, 1.0f, swizzle, scratch.buf_scale);
                        }
                        [enc endEncoding];
                        if (!ok) return -1;
                        [cb commit];
                        async_cb.cb = cb;
                        async_launched = true;
                        check_dyn_scale = true;
                    }
                }
            } else {
                float mr_ur = 0.0f, mi_ur = 0.0f;
                if (!zmxp_scan_planar_f32_rect(jb, n_right, Ar + off_ur, Ai + off_ur, ld, mr_ur, mi_ur)) return 1;
                const ZmxpOpScale sc_ur = zmxp_prepare_op_scale(sc_l21.use_3m, prec, 1, mr_ur, mi_ur);
                const bool right_3m = sc_l21.use_3m && sc_ur.use_3m;
                const bool ur_nonzero = (!sc_ur.zero_r || !sc_ur.zero_i);

                float alpha_r_3m = 0.0f, r_rr = 0.0f, r_ii = 0.0f, r_ri = 0.0f, r_ir = 0.0f;
                if (right_3m) {
                    alpha_r_3m = -static_cast<float>(std::ldexp(1.0, sc_l21.e_r + sc_ur.e_r));
                    if (!std::isfinite(alpha_r_3m)) return 1;
                } else {
                    if (!zmxp_compute_4m_alphas(-1.0f, false, sc_l21, sc_ur, r_rr, r_ii, r_ri, r_ir)) return 1;
                }

                tg_r0 = ozaki_mtl_now_ns();
                if (l21_nonzero && ur_nonzero) {
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                        if (!enc) return -1;
                        bool ok = zmxp_encode_pack_copy(
                            enc, pipes, prec, Ar_buf, Ai_buf, ld, k, k_next + jb_next,
                            n_right, jb, nr_pad, k_pad, right_3m ? 1 : 0, sc_ur.s_r, sc_ur.s_i, scratch.buf_b1);
                        if (ok) {
                            if (right_3m) {
                                ok = zmxp_encode_gemm_3m_dispatch(
                                    enc, pipes, prec, fused_3m,
                                    scratch.buf_a, 0, m_pad, scratch.buf_b1, 0, nr_pad, 2,
                                    Ar_buf, Ai_buf, ld, k_next, k_next + jb_next, m_rem, n_right, m_pad, nr_pad, k_pad,
                                    0, alpha_r_3m, 1.0f, swizzle);
                                if (ok) tm.gpu_3m_calls++;
                            } else {
                                ok = zmxp_encode_gemm_4m_dispatch(
                                    enc, pipes, prec,
                                    scratch.buf_a, 0, m_pad, scratch.buf_b1, 0, nr_pad,
                                    Ar_buf, Ai_buf, ld, k_next, k_next + jb_next, m_rem, n_right, m_pad, nr_pad, k_pad,
                                    r_rr, r_ii, r_ri, r_ir, 1.0f, swizzle);
                                if (ok) tm.gpu_4m_calls++;
                            }
                        }
                        [enc endEncoding];
                        if (!ok) return -1;
                        [cb commit];
                        async_cb.cb = cb;
                        async_launched = true;
                    }
                }
            }

            /* 5. Overlap #2: CPU next panel + deferred left swaps run 100% disjointly behind GPU! */
            const uint64_t tc0 = ozaki_mtl_now_ns();
            const int next_prc = zmxp_cgetrf_panel_guarded(
                m_rem, jb_next, Ar + off_as, Ai + off_as, ld, ipiv + k_next);
            const uint64_t tp_end = ozaki_mtl_now_ns();
            tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(tp_end - tc0);
            if (next_prc == 0) {
                for (int i = 0; i < jb_next; ++i) ipiv[k_next + i] += k_next;
                catchup_left(k_next, k_next + jb_next);
            }
            const uint64_t tc1 = ozaki_mtl_now_ns();

            /* 6. Wait for GPU async CB & inspect dynamic GPU scale status. */
            const bool right_ok = async_cb.wait_ok();
            const uint64_t tg_r1 = ozaki_mtl_now_ns();
            if (async_launched) {
                tm.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tg_r1 - tg_r0);
                const uint64_t ov_s = std::max(tg_r0, tc0);
                const uint64_t ov_e = std::min(tg_r1, tc1);
                if (ov_e > ov_s) tm.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
            }
            if (!right_ok) return -1;
            if (check_dyn_scale) {
                const ozaki_zmxp_gpu_scale_t *sc_ptr =
                    static_cast<const ozaki_zmxp_gpu_scale_t *>(scratch.buf_scale.contents);
                if (sc_ptr->bad_flag != 0u) return 1;
                if (l21_nonzero && (sc_ptr->max_r_bits != 0u || sc_ptr->max_i_bits != 0u)) {
                    if (sc_ptr->use_3m != 0u) tm.gpu_3m_calls++;
                    else tm.gpu_4m_calls++;
                }
            }
            if (next_prc != 0) return 1;

            /* 7. Apply next panel pivots to right columns [k_next + jb_next, N). */
            {
                const uint64_t ts0 = ozaki_mtl_now_ns();
                const size_t rc = static_cast<size_t>(k_next + jb_next) * ld_sz;
                zmxp_claswp(n_right, Ar + rc, Ai + rc, ld, k_next, k_next + jb_next, ipiv);
                tm.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts0);
            }
            panel_ready = true;
        } else {
            /* Non-lookahead tail step. */
            {
                const uint64_t tt0 = ozaki_mtl_now_ns();
                if (zmxp_ctrsm_left_lower_unit(jb, n_rem, Ar + off_l11, Ai + off_l11, ld,
                                               Ar + off_us, Ai + off_us, ld) != 0) {
                    return 1;
                }
                tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
            }
            if (use_gpu_full) {
                float mr_l = 0.0f, mi_l = 0.0f, mr_u = 0.0f, mi_u = 0.0f;
                if (!zmxp_scan_planar_f32_rect(m_rem, jb, Ar + off_l21, Ai + off_l21, ld, mr_l, mi_l) ||
                    !zmxp_scan_planar_f32_rect(jb, n_rem, Ar + off_us, Ai + off_us, ld, mr_u, mi_u)) {
                    return 1;
                }
                const ZmxpOpScale sc_l = zmxp_prepare_op_scale(allow_3m, prec, 1, mr_l, mi_l);
                const ZmxpOpScale sc_u = zmxp_prepare_op_scale(sc_l.use_3m, prec, 1, mr_u, mi_u);
                const bool do_3m = sc_l.use_3m && sc_u.use_3m;
                if ((!sc_l.zero_r || !sc_l.zero_i) && (!sc_u.zero_r || !sc_u.zero_i)) {
                    float a3 = 0.0f, f_rr = 0.0f, f_ii = 0.0f, f_ri = 0.0f, f_ir = 0.0f;
                    if (do_3m) {
                        a3 = -static_cast<float>(std::ldexp(1.0, sc_l.e_r + sc_u.e_r));
                        if (!std::isfinite(a3)) return 1;
                    } else {
                        if (!zmxp_compute_4m_alphas(-1.0f, false, sc_l, sc_u, f_rr, f_ii, f_ri, f_ir)) return 1;
                    }
                    const int m_pad = ozaki_mtl_round_up_i(m_rem, pipes.tile.gemm_sn);
                    const int n_pad = ozaki_mtl_round_up_i(n_rem, pipes.tile.gemm_sm);
                    const int k_pad = ozaki_mtl_round_up_i(jb, 32);
                    const size_t pl = do_3m ? 3u : 2u;
                    if (!scratch.ensure(rt.dev, scratch.buf_a,
                                                     pl * static_cast<size_t>(m_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                        !scratch.ensure(rt.dev, scratch.buf_b0,
                                                     pl * static_cast<size_t>(n_pad) * static_cast<size_t>(k_pad) * elem_b)) {
                        return -2;
                    }
                    const uint64_t tg0 = ozaki_mtl_now_ns();
                    bool ok = false;
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                        if (enc) {
                            ok = zmxp_encode_pack_trans(enc, pipes, prec, Ar_buf, Ai_buf, ld, k_next, k,
                                                        m_rem, jb, m_pad, k_pad, do_3m ? 1 : 0, sc_l.s_r, sc_l.s_i, scratch.buf_a) &&
                                 zmxp_encode_pack_copy(enc, pipes, prec, Ar_buf, Ai_buf, ld, k, k_next,
                                                       n_rem, jb, n_pad, k_pad, do_3m ? 1 : 0, sc_u.s_r, sc_u.s_i, scratch.buf_b0);
                            if (ok) {
                                if (do_3m) {
                                    ok = zmxp_encode_gemm_3m_dispatch(
                                        enc, pipes, prec, fused_3m,
                                        scratch.buf_a, 0, m_pad, scratch.buf_b0, 0, n_pad, 2,
                                        Ar_buf, Ai_buf, ld, k_next, k_next, m_rem, n_rem, m_pad, n_pad, k_pad,
                                        0, a3, 1.0f, swizzle);
                                    if (ok) tm.gpu_3m_calls++;
                                } else {
                                    ok = zmxp_encode_gemm_4m_dispatch(
                                        enc, pipes, prec,
                                        scratch.buf_a, 0, m_pad, scratch.buf_b0, 0, n_pad,
                                        Ar_buf, Ai_buf, ld, k_next, k_next, m_rem, n_rem, m_pad, n_pad, k_pad,
                                        f_rr, f_ii, f_ri, f_ir, 1.0f, swizzle);
                                    if (ok) tm.gpu_4m_calls++;
                                }
                            }
                            [enc endEncoding];
                            if (ok) {
                                [cb commit];
                                [cb waitUntilCompleted];
                                ok = (cb.status == MTLCommandBufferStatusCompleted);
                            }
                        }
                    }
                    tm.gpu_trailing_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tg0);
                    if (!ok) return -1;
                }
            } else {
                const uint64_t tp0 = ozaki_mtl_now_ns();
                if (zmxp_cgemm_cpu_planar(
                        OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, false,
                        m_rem, n_rem, jb, -1.0f,
                        Ar + off_l21, Ai + off_l21, ld,
                        Ar + off_us, Ai + off_us, ld,
                        1.0f, Ar + off_as, Ai + off_as, ld) != 0) {
                    return 1;
                }
                tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
            }
        }
        k += jb;
    }

    catchup_left(N, N);
    return 0;
}

/* Returns: 0=ok, 1=non-HPD/guard rejected (escalate), <0=fatal GPU/memory error. */
static int zmxp_stage1_chol_factor(
    const ozaki_metal_zgemm_runtime_t &rt,
    const ZmxpMetalPipelines &pipes,
    int prec,
    bool allow_3m,
    int user_nb,
    int N,
    ZmxpWorkspace &ws,
    ZmxpStage1Timings &tm) {
    const bool is_apple10 = (rt.supports_apple10 != 0);
    const int gpu_min = zmxp_gpu_min_trailing(N, is_apple10);
    const bool use_trtri_opt = !ws.scratch.trtri_disabled && zmxp_parse_bool_env("OZAKI_ZMXP_TRTRI", is_apple10);
    const bool fused_3m = zmxp_parse_bool_env("OZAKI_ZMXP_FUSED", true);
    const size_t elem_b = zmxp_prec_elem_bytes(prec);
    /* swizzle=4 (16-tile = 1024-col bands) halves L_x DRAM reads in 16K CHERK! */
    const int swizzle = is_apple10 ? ((N >= 8192) ? 4 : 3) : 2;
    const int h_align = zmxp_herk_align(pipes.tile);

    float *Ar = ws.arena.re;
    float *Ai = ws.arena.im;
    const int ld = ws.arena.ld;
    const size_t ld_sz = static_cast<size_t>(ld);
    id<MTLBuffer> Ar_buf = ws.arena.buf_r;
    id<MTLBuffer> Ai_buf = ws.arena.buf_i;
    ZmxpPackScratch &scratch = ws.scratch;

    /* Strict RAII unwind: async_cb drains BEFORE ws.scratch & ws.arena! */
    ZmxpAsyncCbGuard async_cb;

    bool panel_ready = false;
    bool pending_gpu_l21 = false;
    int pending_w_ld = 0;
    ZmxpOpScale pending_sc_w, pending_sc_a21;

    for (int k = 0; k < N; ) {
        const int jb = zmxp_choose_step_nb(user_nb, is_apple10, true, N - k, N, k == 0);
        const int k_next = k + jb;
        const int m_rem = N - k_next;

        const size_t off_a11 = static_cast<size_t>(k) + static_cast<size_t>(k) * ld_sz;
        const size_t off_l21 = static_cast<size_t>(k_next) + static_cast<size_t>(k) * ld_sz;

        if (!panel_ready) {
            const uint64_t tp0 = ozaki_mtl_now_ns();
            if (zmxp_cpotrf_lower_guarded(jb, Ar + off_a11, Ai + off_a11, ld) != 0) return 1;
            tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);

            if (m_rem > 0) {
                const bool want_trtri_0 = use_trtri_opt && jb >= 256 && m_rem >= 1024;
                bool trtri_ok = false;
                if (want_trtri_0) {
                    const int w_ld = ozaki_mtl_round_up_i(jb, 32);
                    const size_t w_bytes = static_cast<size_t>(w_ld) * static_cast<size_t>(jb) * sizeof(float);
                    if (scratch.try_ensure(rt.dev, {{&scratch.buf_wr, w_bytes},
                                                    {&scratch.buf_wi, w_bytes},
                                                    {&scratch.buf_scale, sizeof(ozaki_zmxp_gpu_scale_t)}})) {
                        float *wr_p = static_cast<float *>(scratch.buf_wr.contents);
                        float *wi_p = static_cast<float *>(scratch.buf_wi.contents);
                        const uint64_t tt0 = ozaki_mtl_now_ns();
                        float mr_w = 0.0f, mi_w = 0.0f, mr_a21 = 0.0f, mi_a21 = 0.0f;
                        if (zmxp_ctrtri_lower_guarded(jb, false, Ar + off_a11, Ai + off_a11, ld,
                                                      wr_p, wi_p, w_ld, 1e6) == 0 &&
                            zmxp_scan_planar_f32_rect(jb, jb, wr_p, wi_p, w_ld, mr_w, mi_w) &&
                            zmxp_scan_planar_f32_rect(m_rem, jb, Ar + off_l21, Ai + off_l21, ld, mr_a21, mi_a21)) {
                            pending_sc_w = zmxp_prepare_op_scale(allow_3m, prec, 3, mr_w, mi_w);
                            pending_sc_a21 = zmxp_prepare_op_scale(pending_sc_w.use_3m, prec, 1, mr_a21, mi_a21);
                            pending_w_ld = w_ld;
                            pending_gpu_l21 = true;
                            trtri_ok = true;
                        }
                        tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                    }
                }
                if (!trtri_ok) {
                    const uint64_t tt0 = ozaki_mtl_now_ns();
                    if (zmxp_ctrsm_right_lower_conjtrans(m_rem, jb, Ar + off_a11, Ai + off_a11, ld,
                                                         Ar + off_l21, Ai + off_l21, ld) != 0) {
                        return 1;
                    }
                    tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                    pending_gpu_l21 = false;
                }
            }
        }
        panel_ready = false;
        if (m_rem <= 0) break;

        if (m_rem < gpu_min) {
            if (pending_gpu_l21) {
                const uint64_t tt0 = ozaki_mtl_now_ns();
                if (zmxp_ctrsm_right_lower_conjtrans(m_rem, jb, Ar + off_a11, Ai + off_a11, ld,
                                                     Ar + off_l21, Ai + off_l21, ld) != 0) {
                    return 1;
                }
                tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                pending_gpu_l21 = false;
            }
            const uint64_t tp0 = ozaki_mtl_now_ns();
            const size_t off_a22 = static_cast<size_t>(k_next) + static_cast<size_t>(k_next) * ld_sz;
            if (zmxp_cherk_lower_cpu(m_rem, jb, Ar + off_l21, Ai + off_l21, ld,
                                     Ar + off_a22, Ai + off_a22, ld) != 0) {
                return 1;
            }
            tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
            k += jb;
            continue;
        }

        const int jb_next = zmxp_choose_step_nb(user_nb, is_apple10, true, m_rem, N, false);
        const int r = m_rem - jb_next;
        const bool do_lookahead = (r >= gpu_min && jb_next > 0);
        const int k_pad = ozaki_mtl_round_up_i(jb, 32);

        const int p_pad = ozaki_mtl_round_up_i(jb_next, std::max(h_align, pipes.tile.gemm_sm));
        const int r_pad = ozaki_mtl_round_up_i(r, std::max(h_align, pipes.tile.gemm_sn));
        const int m_pad_full = ozaki_mtl_round_up_i(m_rem, std::max(h_align, pipes.tile.gemm_sn));
        const int total_rows_pad = do_lookahead ? std::max(m_pad_full, jb_next + r_pad) : m_pad_full;
        const size_t l_planes = allow_3m ? 4u : 2u;

        if (!scratch.ensure(rt.dev, scratch.buf_a,
                                         l_planes * static_cast<size_t>(total_rows_pad) * static_cast<size_t>(k_pad) * elem_b)) {
            return -2;
        }

        bool step_used_dyn = false;
        ZmxpOpScale sc_l21;
        bool l21_nonzero = true;
        float alpha_herk_3m = -1.0f;
        float h_rr = 0.0f, h_ii = 0.0f, h_ri = 0.0f, h_ir = 0.0f;

        if (pending_gpu_l21) {
            /* Schedule A+ Step A (ONE single GPU CB!):
             *   1. Pack A21 -> buf_a, Pack W -> buf_wp
             *   2. GPU L21 = A21 * W^H (writes L21 directly to Ar, Ai!)
             *   3. GPU reduce_max + finalize_scale on L21 -> buf_scale
             *   4. GPU pack_col_trans_dyn L21 -> buf_a (4 planes if 3M else 2)
             *   5. GPU PP CHERK_dyn + RP GEMM_dyn (if lookahead) OR full CHERK_dyn! */
            const int jb_pad_m = ozaki_mtl_round_up_i(jb, pipes.tile.gemm_sm);
            const bool l21_gemm_3m = pending_sc_w.use_3m && pending_sc_a21.use_3m;
            float a_l21_3m = 1.0f, g_rr = 0.0f, g_ii = 0.0f, g_ri = 0.0f, g_ir = 0.0f;
            bool l21_scales_ok = false;
            if (l21_gemm_3m) {
                a_l21_3m = static_cast<float>(std::ldexp(1.0, pending_sc_a21.e_r + pending_sc_w.e_r));
                l21_scales_ok = std::isfinite(a_l21_3m);
            } else {
                l21_scales_ok = zmxp_compute_4m_alphas(1.0f, true, pending_sc_a21, pending_sc_w, g_rr, g_ii, g_ri, g_ir);
            }
            const size_t wp_planes = l21_gemm_3m ? 3u : 2u;
            if (!l21_scales_ok ||
                !scratch.ensure(rt.dev, scratch.buf_wp,
                                             wp_planes * static_cast<size_t>(jb_pad_m) * static_cast<size_t>(k_pad) * elem_b) ||
                !scratch.ensure(rt.dev, scratch.buf_scale, sizeof(ozaki_zmxp_gpu_scale_t))) {
                return -2;
            }

            ozaki_zmxp_gpu_scale_t *sc_ptr =
                static_cast<ozaki_zmxp_gpu_scale_t *>(scratch.buf_scale.contents);
            std::memset(sc_ptr, 0, sizeof(*sc_ptr));
            const int m_pad_l21 = ozaki_mtl_round_up_i(m_rem, pipes.tile.gemm_sn);
            const int use_dyn_sc = (prec != OZAKI_ZMXP_PREC_FP32) ? 1 : 0;

            const uint64_t tg0 = ozaki_mtl_now_ns();
            bool step_a_ok = false;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                if (enc) {
                    bool ok =
                        zmxp_encode_pack_trans(
                            enc, pipes, prec, Ar_buf, Ai_buf, ld, k_next, k,
                            m_rem, jb, total_rows_pad, k_pad, l21_gemm_3m ? 1 : 0,
                            pending_sc_a21.s_r, pending_sc_a21.s_i, scratch.buf_a) &&
                        zmxp_encode_pack_trans(
                            enc, pipes, prec, scratch.buf_wr, scratch.buf_wi, pending_w_ld, 0, 0,
                            jb, jb, jb_pad_m, k_pad, l21_gemm_3m ? 3 : 0,
                            pending_sc_w.s_r, pending_sc_w.s_i, scratch.buf_wp);
                    if (ok) {
                        if (l21_gemm_3m) {
                            ok = zmxp_encode_gemm_3m_dispatch(
                                enc, pipes, prec, fused_3m,
                                scratch.buf_a, 0, total_rows_pad, scratch.buf_wp, 0, jb_pad_m, 2,
                                Ar_buf, Ai_buf, ld, k_next, k, m_rem, jb, m_pad_l21, jb_pad_m, k_pad,
                                1 /* conj_b: A21 * W^H */, a_l21_3m, 0.0f, swizzle);
                            if (ok) tm.gpu_3m_calls++;
                        } else {
                            ok = zmxp_encode_gemm_4m_dispatch(
                                enc, pipes, prec,
                                scratch.buf_a, 0, total_rows_pad, scratch.buf_wp, 0, jb_pad_m,
                                Ar_buf, Ai_buf, ld, k_next, k, m_rem, jb, m_pad_l21, jb_pad_m, k_pad,
                                g_rr, g_ii, g_ri, g_ir, 0.0f, swizzle);
                            if (ok) tm.gpu_4m_calls++;
                        }
                    }
                    if (ok) {
                        ok = zmxp_encode_panel_scale_planar(
                                 enc, pipes, prec, Ar_buf, Ai_buf, ld, k_next, k,
                                 m_rem, jb, allow_3m, scratch.buf_scale) &&
                             zmxp_encode_pack_trans_dyn(
                                 enc, pipes, prec, Ar_buf, Ai_buf, ld, k_next, k,
                                 m_rem, jb, total_rows_pad, k_pad, 2 /* CHERK 4-plane */,
                                 scratch.buf_scale, scratch.buf_a);
                    }
                    if (ok) {
                        if (do_lookahead) {
                            ok = zmxp_encode_cherk_dyn_dispatch(
                                     enc, pipes, prec, scratch.buf_a, 0, total_rows_pad,
                                     Ar_buf, Ai_buf, ld, k_next, k_next, jb_next, p_pad, k_pad,
                                     use_dyn_sc, -1.0f, 1.0f, swizzle, scratch.buf_scale) &&
                                 zmxp_encode_gemm_dyn_dispatch(
                                     enc, pipes, prec,
                                     scratch.buf_a, jb_next, total_rows_pad,
                                     scratch.buf_a, 0, total_rows_pad, 3 /* L_minus plane */,
                                     Ar_buf, Ai_buf, ld, k_next + jb_next, k_next,
                                     r, jb_next, r_pad, p_pad, k_pad,
                                     1 /* conj_b */, use_dyn_sc, 1 /* dyn_is_self */,
                                     -1.0f, -1.0f, +1.0f, -1.0f, 1.0f, swizzle, scratch.buf_scale);
                        } else {
                            ok = zmxp_encode_cherk_dyn_dispatch(
                                enc, pipes, prec, scratch.buf_a, 0, total_rows_pad,
                                Ar_buf, Ai_buf, ld, k_next, k_next, m_rem, m_pad_full, k_pad,
                                use_dyn_sc, -1.0f, 1.0f, swizzle, scratch.buf_scale);
                        }
                    }
                    [enc endEncoding];
                    if (ok) {
                        [cb commit];
                        [cb waitUntilCompleted];
                        step_a_ok = (cb.status == MTLCommandBufferStatusCompleted);
                    }
                }
            }
            tm.gpu_trailing_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tg0);
            pending_gpu_l21 = false;
            if (!step_a_ok) return -1;
            if (sc_ptr->bad_flag != 0u) return 1;
            l21_nonzero = (sc_ptr->max_r_bits != 0u || sc_ptr->max_i_bits != 0u);
            if (l21_nonzero) {
                if (sc_ptr->use_3m != 0u) tm.gpu_3m_calls++;
                else tm.gpu_4m_calls++;
            }
            step_used_dyn = true;
        } else {
            /* Classic Step A: L21 already computed on CPU -> scan + pack + PP + RP (or full CHERK). */
            float mr_l = 0.0f, mi_l = 0.0f;
            if (!zmxp_scan_planar_f32_rect(m_rem, jb, Ar + off_l21, Ai + off_l21, ld, mr_l, mi_l)) return 1;
            sc_l21 = zmxp_prepare_op_scale(allow_3m, prec, 2 /* CHERK 4-plane */, mr_l, mi_l);
            l21_nonzero = (!sc_l21.zero_r || !sc_l21.zero_i);
            if (!l21_nonzero) {
                k += jb;
                continue;
            }
            if (sc_l21.use_3m) {
                alpha_herk_3m = -static_cast<float>(std::ldexp(1.0, 2 * sc_l21.e_r));
                if (!std::isfinite(alpha_herk_3m)) return 1;
            } else {
                if (!zmxp_compute_4m_alphas(-1.0f, true, sc_l21, sc_l21, h_rr, h_ii, h_ri, h_ir)) return 1;
            }

            const uint64_t tg0 = ozaki_mtl_now_ns();
            bool step_a_ok = false;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                if (enc) {
                    bool ok = zmxp_encode_pack_trans(
                        enc, pipes, prec, Ar_buf, Ai_buf, ld, k_next, k,
                        m_rem, jb, total_rows_pad, k_pad, sc_l21.mode, sc_l21.s_r, sc_l21.s_i, scratch.buf_a);
                    if (ok) {
                        if (do_lookahead) {
                            if (sc_l21.use_3m) {
                                ok = zmxp_encode_cherk_3m_dispatch(
                                         enc, pipes, prec, scratch.buf_a, 0, total_rows_pad,
                                         Ar_buf, Ai_buf, ld, k_next, k_next, jb_next, p_pad, k_pad,
                                         alpha_herk_3m, 1.0f, swizzle) &&
                                     zmxp_encode_gemm_3m_dispatch(
                                         enc, pipes, prec, fused_3m,
                                         scratch.buf_a, jb_next, total_rows_pad,
                                         scratch.buf_a, 0, total_rows_pad, 3 /* L_minus */,
                                         Ar_buf, Ai_buf, ld, k_next + jb_next, k_next,
                                         r, jb_next, r_pad, p_pad, k_pad,
                                         1 /* conj_b */, alpha_herk_3m, 1.0f, swizzle);
                                if (ok) tm.gpu_3m_calls++;
                            } else {
                                ok = zmxp_encode_cherk_4m_dispatch(
                                         enc, pipes, prec, scratch.buf_a, 0, total_rows_pad,
                                         Ar_buf, Ai_buf, ld, k_next, k_next, jb_next, p_pad, k_pad,
                                         h_rr, h_ii, h_ir, 1.0f, swizzle) &&
                                     zmxp_encode_gemm_4m_dispatch(
                                         enc, pipes, prec,
                                         scratch.buf_a, jb_next, total_rows_pad,
                                         scratch.buf_a, 0, total_rows_pad,
                                         Ar_buf, Ai_buf, ld, k_next + jb_next, k_next,
                                         r, jb_next, r_pad, p_pad, k_pad,
                                         h_rr, h_ii, h_ri, h_ir, 1.0f, swizzle);
                                if (ok) tm.gpu_4m_calls++;
                            }
                        } else {
                            if (sc_l21.use_3m) {
                                ok = zmxp_encode_cherk_3m_dispatch(
                                    enc, pipes, prec, scratch.buf_a, 0, total_rows_pad,
                                    Ar_buf, Ai_buf, ld, k_next, k_next, m_rem, m_pad_full, k_pad,
                                    alpha_herk_3m, 1.0f, swizzle);
                                if (ok) tm.gpu_3m_calls++;
                            } else {
                                ok = zmxp_encode_cherk_4m_dispatch(
                                    enc, pipes, prec, scratch.buf_a, 0, total_rows_pad,
                                    Ar_buf, Ai_buf, ld, k_next, k_next, m_rem, m_pad_full, k_pad,
                                    h_rr, h_ii, h_ir, 1.0f, swizzle);
                                if (ok) tm.gpu_4m_calls++;
                            }
                        }
                    }
                    [enc endEncoding];
                    if (ok) {
                        [cb commit];
                        [cb waitUntilCompleted];
                        step_a_ok = (cb.status == MTLCommandBufferStatusCompleted);
                    }
                }
            }
            tm.gpu_trailing_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tg0);
            if (!step_a_ok) return -1;
        }

        if (do_lookahead) {
            /* Step B (Async GPU RR CHERK || CPU next cpotrf + next ctrtri/ctrsm)! */
            const uint64_t tgr0 = ozaki_mtl_now_ns();
            bool rr_launched = false;
            if (l21_nonzero) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                    if (!enc) return -1;
                    bool ok = false;
                    if (step_used_dyn) {
                        ok = zmxp_encode_cherk_dyn_dispatch(
                            enc, pipes, prec, scratch.buf_a, jb_next, total_rows_pad,
                            Ar_buf, Ai_buf, ld, k_next + jb_next, k_next + jb_next, r, r_pad, k_pad,
                            (prec != OZAKI_ZMXP_PREC_FP32) ? 1 : 0, -1.0f, 1.0f, swizzle, scratch.buf_scale);
                    } else if (sc_l21.use_3m) {
                        ok = zmxp_encode_cherk_3m_dispatch(
                            enc, pipes, prec, scratch.buf_a, jb_next, total_rows_pad,
                            Ar_buf, Ai_buf, ld, k_next + jb_next, k_next + jb_next, r, r_pad, k_pad,
                            alpha_herk_3m, 1.0f, swizzle);
                        if (ok) tm.gpu_3m_calls++;
                    } else {
                        ok = zmxp_encode_cherk_4m_dispatch(
                            enc, pipes, prec, scratch.buf_a, jb_next, total_rows_pad,
                            Ar_buf, Ai_buf, ld, k_next + jb_next, k_next + jb_next, r, r_pad, k_pad,
                            h_rr, h_ii, h_ir, 1.0f, swizzle);
                        if (ok) tm.gpu_4m_calls++;
                    }
                    [enc endEncoding];
                    if (!ok) return -1;
                    [cb commit];
                    async_cb.cb = cb;
                    rr_launched = true;
                }
            }

            const bool next_want_trtri = use_trtri_opt && jb_next >= 256 && r >= 1024;
            int next_w_ld = 0;
            if (next_want_trtri) {
                next_w_ld = ozaki_mtl_round_up_i(jb_next, 32);
                const size_t w_bytes = static_cast<size_t>(next_w_ld) * static_cast<size_t>(jb_next) * sizeof(float);
                if (!scratch.try_ensure(rt.dev, {{&scratch.buf_wr, w_bytes}, {&scratch.buf_wi, w_bytes}})) {
                    next_w_ld = 0;
                }
            }

            const uint64_t tc0 = ozaki_mtl_now_ns();
            const size_t off_n11 = static_cast<size_t>(k_next) + static_cast<size_t>(k_next) * ld_sz;
            const size_t off_n21 = static_cast<size_t>(k_next + jb_next) + static_cast<size_t>(k_next) * ld_sz;
            int next_rc = zmxp_cpotrf_lower_guarded(jb_next, Ar + off_n11, Ai + off_n11, ld);
            const uint64_t tp_end = ozaki_mtl_now_ns();
            tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(tp_end - tc0);

            bool next_trtri_ready = false;
            if (next_rc == 0 && r > 0) {
                const uint64_t tt0 = ozaki_mtl_now_ns();
                if (next_want_trtri && next_w_ld > 0) {
                    float *wr_p = static_cast<float *>(scratch.buf_wr.contents);
                    float *wi_p = static_cast<float *>(scratch.buf_wi.contents);
                    float mr_w = 0.0f, mi_w = 0.0f, mr_a21 = 0.0f, mi_a21 = 0.0f;
                    if (zmxp_ctrtri_lower_guarded(jb_next, false, Ar + off_n11, Ai + off_n11, ld,
                                                  wr_p, wi_p, next_w_ld, 1e6) == 0 &&
                        zmxp_scan_planar_f32_rect(jb_next, jb_next, wr_p, wi_p, next_w_ld, mr_w, mi_w) &&
                        zmxp_scan_planar_f32_rect(r, jb_next, Ar + off_n21, Ai + off_n21, ld, mr_a21, mi_a21)) {
                        pending_sc_w = zmxp_prepare_op_scale(allow_3m, prec, 3, mr_w, mi_w);
                        pending_sc_a21 = zmxp_prepare_op_scale(pending_sc_w.use_3m, prec, 1, mr_a21, mi_a21);
                        pending_w_ld = next_w_ld;
                        next_trtri_ready = true;
                    }
                }
                if (!next_trtri_ready) {
                    next_rc = zmxp_ctrsm_right_lower_conjtrans(
                        r, jb_next, Ar + off_n11, Ai + off_n11, ld, Ar + off_n21, Ai + off_n21, ld);
                }
                tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
            }
            const uint64_t tc1 = ozaki_mtl_now_ns();

            const bool rr_ok = async_cb.wait_ok();
            const uint64_t tgr1 = ozaki_mtl_now_ns();
            if (rr_launched) {
                tm.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tgr1 - tgr0);
                const uint64_t ov_s = std::max(tgr0, tc0);
                const uint64_t ov_e = std::min(tgr1, tc1);
                if (ov_e > ov_s) tm.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
            }
            if (!rr_ok) return -1;
            if (step_used_dyn && rr_launched) {
                const ozaki_zmxp_gpu_scale_t *sc_ptr =
                    static_cast<const ozaki_zmxp_gpu_scale_t *>(scratch.buf_scale.contents);
                if (sc_ptr->bad_flag != 0u) return 1;
                if (sc_ptr->use_3m != 0u) tm.gpu_3m_calls++;
                else tm.gpu_4m_calls++;
            }
            if (next_rc != 0) return 1;

            pending_gpu_l21 = next_trtri_ready;
            panel_ready = true;
        }
        k += jb;
    }
    return 0;
}

/* ============================================================================
 * 6b. 2-Byte Resident Planar (FP16 / BF16) Stage 1 Lookahead Factorizations
 *     Halves trailing memory to 1.07 GB @ 16K + Exact FP32 diag_r/diag_i Overlay!
 *     Returns: 0=ok, 1=guard/non-HPD, 2=2B overflow (retry FP32), <0=fatal.
 * ============================================================================ */

static int zmxp_stage1_lu_factor_r16(
    const ozaki_metal_zgemm_runtime_t &rt,
    const ZmxpMetalPipelines &pipes,
    bool is_bf16,
    bool allow_3m,
    int user_nb,
    int N,
    ZmxpWorkspace &ws,
    int *ipiv,
    ZmxpStage1Timings &tm) {
    const int prec = is_bf16 ? OZAKI_ZMXP_PREC_BF16 : OZAKI_ZMXP_PREC_FP16;
    const bool is_apple10 = (rt.supports_apple10 != 0);
    const int gpu_min = zmxp_gpu_min_trailing(N, is_apple10);
    const bool use_trtri_opt = !ws.scratch.trtri_disabled && zmxp_parse_bool_env("OZAKI_ZMXP_TRTRI", is_apple10);
    const size_t elem_b = sizeof(uint16_t);
    const int swizzle = is_apple10 ? 3 : 2;
    static constexpr size_t kScaleStride = 256u;
    static constexpr size_t kNumScaleSlots = 5u; /* 0:L21, 1:A12s, 2:U12s, 3:A12r, 4:U12r */

    uint16_t *Ar = ws.arena16.re;
    uint16_t *Ai = ws.arena16.im;
    float *diag_r = ws.arena16.diag_r;
    float *diag_i = ws.arena16.diag_i;
    const int ld = ws.arena16.ld;
    const size_t ld_sz = static_cast<size_t>(ld);
    id<MTLBuffer> Ar_buf = ws.arena16.buf_r;
    id<MTLBuffer> Ai_buf = ws.arena16.buf_i;
    id<MTLBuffer> Dr_buf = ws.arena16.buf_diag_r;
    id<MTLBuffer> Di_buf = ws.arena16.buf_diag_i;
    ZmxpPackScratch &scratch = ws.scratch;

    ZmxpLaswpCycleBuilder laswp_builder;
    laswp_builder.init(N);
    auto upload_laswp_cycles = [&](uint32_t cyc_cnt) -> bool {
        if (cyc_cnt == 0u) return true;
        const size_t off_b = laswp_builder.offsets.size() * sizeof(uint32_t);
        const size_t row_b = laswp_builder.rows.size() * sizeof(uint32_t);
        if (!scratch.ensure(rt.dev, scratch.buf_laswp_off, std::max<size_t>(off_b, 64u)) ||
            !scratch.ensure(rt.dev, scratch.buf_laswp_rows, std::max<size_t>(row_b, 64u))) {
            return false;
        }
        std::memcpy(scratch.buf_laswp_off.contents, laswp_builder.offsets.data(), off_b);
        std::memcpy(scratch.buf_laswp_rows.contents, laswp_builder.rows.data(), row_b);
        return true;
    };

    ZmxpAsyncCbGuard async_cb;

    bool panel_ready = false;
    bool swaps_pending = false;
    int cur_pld = 0;
    int cur_w_slot = 0;
    bool cur_w_ok = false;
    int cur_w_ld = 0;
    ZmxpOpScale cur_sc_w;

    /* Helper: flush pending pivots [piv_k0, piv_k1) to all columns outside [piv_k0, piv_k1) on CPU. */
    auto flush_pending_swaps_cpu = [&](int piv_k0, int piv_k1) {
        if (!swaps_pending) return;
        const uint64_t ts0 = ozaki_mtl_now_ns();
        if (piv_k0 > 0) {
            zmxp_claswp_u16(piv_k0, Ar, Ai, ld, piv_k0, piv_k1, ipiv);
        }
        if (piv_k1 < N) {
            const size_t rc = static_cast<size_t>(piv_k1) * ld_sz;
            zmxp_claswp_u16(N - piv_k1, Ar + rc, Ai + rc, ld, piv_k0, piv_k1, ipiv);
        }
        tm.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts0);
        swaps_pending = false;
    };

    for (int k = 0; k < N; ) {
        const int jb = zmxp_choose_step_nb(user_nb, is_apple10, false, N - k, N, k == 0);
        const int m_panel = N - k;
        const int m_rem = N - k - jb;
        const int n_rem = N - k - jb;

        if (!panel_ready) {
            const uint64_t tp0 = ozaki_mtl_now_ns();
            cur_pld = ozaki_mtl_round_up_i(m_panel, 32);
            const size_t psz = static_cast<size_t>(cur_pld) * static_cast<size_t>(jb);
            try {
                zmxp_grow_planar_scratch(ws.panel_r, ws.panel_i, psz);
            } catch (...) { return -2; }
            const size_t kk = static_cast<size_t>(k) + static_cast<size_t>(k) * ld_sz;
            if (!zmxp_unpack_r16_rect_to_f32(m_panel, jb, Ar + kk, Ai + kk, ld,
                                             ws.panel_r.data(), ws.panel_i.data(), cur_pld,
                                             nullptr, false, is_bf16)) {
                return 2;
            }
            const int prc = zmxp_cgetrf_panel_guarded(
                m_panel, jb, ws.panel_r.data(), ws.panel_i.data(), cur_pld, ipiv + k);
            if (prc != 0) {
                tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
                return 1;
            }
            for (int i = 0; i < jb; ++i) {
                const size_t di = static_cast<size_t>(i) * static_cast<size_t>(cur_pld) + static_cast<size_t>(i);
                diag_r[k + i] = ws.panel_r[di];
                diag_i[k + i] = ws.panel_i[di];
            }
            const bool pk_ok = zmxp_pack_f32_rect_to_r16(
                m_panel, jb, ws.panel_r.data(), ws.panel_i.data(), cur_pld,
                Ar + kk, Ai + kk, ld, false, is_bf16);
            tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
            if (!pk_ok) return 2;
            for (int i = 0; i < jb; ++i) ipiv[k + i] += k;
            swaps_pending = true;

            cur_w_ok = false;
            const int jb_n0 = (n_rem > 0) ? zmxp_choose_step_nb(user_nb, is_apple10, false, n_rem, N, false) : 0;
            const int nr0 = n_rem - jb_n0;
            if (use_trtri_opt && jb >= 256 && m_rem >= gpu_min && nr0 >= gpu_min) {
                const int w_ld = ozaki_mtl_round_up_i(jb, 32);
                const size_t w_bytes = static_cast<size_t>(w_ld) * static_cast<size_t>(jb) * sizeof(float);
                if (scratch.try_ensure(rt.dev, {{&scratch.wr_slot(cur_w_slot), w_bytes},
                                                {&scratch.wi_slot(cur_w_slot), w_bytes}})) {
                    float *wr_p = static_cast<float *>(scratch.wr_slot(cur_w_slot).contents);
                    float *wi_p = static_cast<float *>(scratch.wi_slot(cur_w_slot).contents);
                    const uint64_t tt0 = ozaki_mtl_now_ns();
                    float mr_w = 0.0f, mi_w = 0.0f;
                    if (zmxp_ctrtri_lower_guarded(jb, true, ws.panel_r.data(), ws.panel_i.data(), cur_pld,
                                                  wr_p, wi_p, w_ld, 1e6, &mr_w, &mi_w) == 0) {
                        cur_sc_w = zmxp_prepare_op_scale(allow_3m, prec, 1, mr_w, mi_w);
                        if (!cur_sc_w.zero_r || !cur_sc_w.zero_i) {
                            cur_w_ld = w_ld;
                            cur_w_ok = true;
                        }
                    }
                    tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                }
            }
        }
        panel_ready = false;

        if (m_rem <= 0 || n_rem <= 0) {
            flush_pending_swaps_cpu(k, k + jb);
            break;
        }

        const int k_next = k + jb;
        const int jb_next = zmxp_choose_step_nb(user_nb, is_apple10, false, n_rem, N, false);
        const int n_right = n_rem - jb_next;

        const size_t off_us = static_cast<size_t>(k) + static_cast<size_t>(k_next) * ld_sz;
        const size_t off_ur = static_cast<size_t>(k) + static_cast<size_t>(k_next + jb_next) * ld_sz;
        const size_t off_as = static_cast<size_t>(k_next) + static_cast<size_t>(k_next) * ld_sz;

        const float *Pr = ws.panel_r.data();
        const float *Pi = ws.panel_i.data();

        const bool use_gpu_right = (m_rem >= gpu_min && n_right >= gpu_min);
        const bool use_gpu_full  = (m_rem >= gpu_min && n_rem >= gpu_min);

        if (use_gpu_right && n_right > 0 && cur_w_ok) {
            /* ==================================================================
             * Zero-Bubble Dual-CB Schedule A++ + GPU SIMDgroup CLASWP!
             *   CB #1: laswp(strip) -> pack(W,L21,A12s) -> U12s=W*A12s -> As-=L21*U12s
             *   CB #2 (committed IMMEDIATELY behind CB #1!):
             *          laswp(left+right) -> pack(A12r) -> U12r=W*A12r -> Ar-=L21*U12r
             *   CPU Overlap #2 (after CB #1): next panel LU + next CTRTRI -> W[next_slot]
             * ================================================================== */
            const int m_pad  = ozaki_mtl_round_up_i(m_rem, pipes.tile.gemm_sn);
            const int k_pad  = ozaki_mtl_round_up_i(jb, 32);
            const int jb_pad = ozaki_mtl_round_up_i(jb, pipes.tile.gemm_sn);
            const int ns_pad = ozaki_mtl_round_up_i(jb_next, pipes.tile.gemm_sm);
            const int nr_pad = ozaki_mtl_round_up_i(n_right, pipes.tile.gemm_sm);
            const size_t pl3 = allow_3m ? 3u : 2u;
            const size_t wp_pl = cur_sc_w.use_3m ? 3u : 2u;

            if (!scratch.ensure(rt.dev, scratch.buf_a,
                                             pl3 * static_cast<size_t>(m_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                !scratch.ensure(rt.dev, scratch.buf_b0,
                                             pl3 * static_cast<size_t>(ns_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                !scratch.ensure(rt.dev, scratch.buf_b1,
                                             pl3 * static_cast<size_t>(nr_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                !scratch.ensure(rt.dev, scratch.buf_wp,
                                             wp_pl * static_cast<size_t>(jb_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                !scratch.ensure(rt.dev, scratch.buf_scale, kNumScaleSlots * kScaleStride)) {
                return -2;
            }

            const int next_w_slot = cur_w_slot ^ 1;
            const int m_rem_next = N - k_next - jb_next;
            const int jb_next2 = (m_rem_next > 0) ? zmxp_choose_step_nb(user_nb, is_apple10, false, m_rem_next, N, false) : 0;
            const int n_right_next = m_rem_next - jb_next2;
            const bool next_want_trtri = use_trtri_opt && jb_next >= 256 && m_rem_next >= gpu_min && n_right_next >= gpu_min;
            int next_w_ld = 0;
            if (next_want_trtri) {
                next_w_ld = ozaki_mtl_round_up_i(jb_next, 32);
                const size_t nw_b = static_cast<size_t>(next_w_ld) * static_cast<size_t>(jb_next) * sizeof(float);
                if (!scratch.try_ensure(rt.dev, {{&scratch.wr_slot(next_w_slot), nw_b},
                                                 {&scratch.wi_slot(next_w_slot), nw_b}})) {
                    next_w_ld = 0;
                }
            }

            uint32_t cyc_cnt = 0u;
            if (swaps_pending) {
                const uint64_t ts0 = ozaki_mtl_now_ns();
                cyc_cnt = laswp_builder.build(k, k + jb, ipiv);
                if (!upload_laswp_cycles(cyc_cnt)) return -2;
                tm.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts0);
            }

            uint8_t *sc_base = static_cast<uint8_t *>(scratch.buf_scale.contents);
            std::memset(sc_base, 0, kNumScaleSlots * kScaleStride);

            const float w_rr = cur_sc_w.zero_r ? 0.0f : +static_cast<float>(std::ldexp(1.0, cur_sc_w.e_r));
            const float w_ii = cur_sc_w.zero_i ? 0.0f : -static_cast<float>(std::ldexp(1.0, cur_sc_w.e_i));
            const float w_ri = cur_sc_w.zero_r ? 0.0f : +static_cast<float>(std::ldexp(1.0, cur_sc_w.e_r));
            const float w_ir = cur_sc_w.zero_i ? 0.0f : +static_cast<float>(std::ldexp(1.0, cur_sc_w.e_i));
            if (!std::isfinite(w_rr) || !std::isfinite(w_ii) || !std::isfinite(w_ri) || !std::isfinite(w_ir)) return 2;

            const bool w_allow_3m = allow_3m && cur_sc_w.use_3m;
            id<MTLBuffer> cur_wr_buf = scratch.wr_slot(cur_w_slot);
            id<MTLBuffer> cur_wi_buf = scratch.wi_slot(cur_w_slot);

            id<MTLCommandBuffer> cb1 = nil;
            id<MTLCommandBuffer> cb2 = nil;
            uint64_t tg_r0 = 0;
            bool dual_ok = false;
            @autoreleasepool {
                cb1 = [rt.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc1 = cb1 ? [cb1 computeCommandEncoder] : nil;
                bool ok1 = (enc1 != nil);
                if (ok1 && cyc_cnt > 0u) {
                    ok1 = zmxp_encode_laswp_col_r16(
                        enc1, pipes, is_bf16, Ar_buf, Ai_buf, ld,
                        k_next, jb_next, 0, 0, cyc_cnt,
                        scratch.buf_laswp_off, scratch.buf_laswp_rows, Dr_buf, Di_buf);
                }
                if (ok1) {
                    ok1 = zmxp_encode_pack_trans(
                              enc1, pipes, prec, cur_wr_buf, cur_wi_buf, cur_w_ld, 0, 0,
                              jb, jb, jb_pad, k_pad, cur_sc_w.use_3m ? 1 : 0, cur_sc_w.s_r, cur_sc_w.s_i, scratch.buf_wp) &&
                          zmxp_encode_panel_scale_planar_r16(
                              enc1, pipes, is_bf16, Ar_buf, Ai_buf, ld, k_next, k,
                              m_rem, jb, allow_3m, scratch.buf_scale, 0u * kScaleStride) &&
                          zmxp_encode_pack_trans_dyn_r16(
                              enc1, pipes, is_bf16, Ar_buf, Ai_buf, ld, k_next, k,
                              m_rem, jb, m_pad, k_pad, 1, scratch.buf_scale, 0u * kScaleStride, scratch.buf_a) &&
                          zmxp_encode_panel_scale_planar_r16(
                              enc1, pipes, is_bf16, Ar_buf, Ai_buf, ld, k, k_next,
                              jb, jb_next, w_allow_3m, scratch.buf_scale, 1u * kScaleStride) &&
                          zmxp_encode_pack_copy_dyn_r16(
                              enc1, pipes, is_bf16, Ar_buf, Ai_buf, ld, k, k_next,
                              jb_next, jb, ns_pad, k_pad, 1, scratch.buf_scale, 1u * kScaleStride, scratch.buf_b0) &&
                          zmxp_encode_gemm_cond2_r16_dispatch(
                              enc1, pipes, is_bf16,
                              scratch.buf_wp, 0, jb_pad, scratch.buf_b0, 0, ns_pad, 2,
                              Ar_buf, Ai_buf, ld, k, k_next, jb, jb_next, jb_pad, ns_pad, k_pad,
                              0, 2, w_rr, w_ii, w_ri, w_ir, 0.0f, swizzle,
                              scratch.buf_scale, 0u, 1u * kScaleStride) &&
                          zmxp_encode_panel_scale_planar_r16(
                              enc1, pipes, is_bf16, Ar_buf, Ai_buf, ld, k, k_next,
                              jb, jb_next, allow_3m, scratch.buf_scale, 2u * kScaleStride) &&
                          zmxp_encode_pack_copy_dyn_r16(
                              enc1, pipes, is_bf16, Ar_buf, Ai_buf, ld, k, k_next,
                              jb_next, jb, ns_pad, k_pad, 1, scratch.buf_scale, 2u * kScaleStride, scratch.buf_b0) &&
                          zmxp_encode_gemm_cond2_r16_dispatch(
                              enc1, pipes, is_bf16,
                              scratch.buf_a, 0, m_pad, scratch.buf_b0, 0, ns_pad, 2,
                              Ar_buf, Ai_buf, ld, k_next, k_next, m_rem, jb_next, m_pad, ns_pad, k_pad,
                              0, 3, -1.0f, +1.0f, -1.0f, -1.0f, 1.0f, swizzle,
                              scratch.buf_scale, 0u * kScaleStride, 2u * kScaleStride);
                }
                if (enc1) [enc1 endEncoding];

                if (ok1) {
                    /* Commit CB #1, then encode & commit CB #2 IMMEDIATELY (ZERO GPU bubble!). */
                    [cb1 commit];

                    cb2 = [rt.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc2 = cb2 ? [cb2 computeCommandEncoder] : nil;
                    bool ok2 = (enc2 != nil);
                    if (ok2 && cyc_cnt > 0u) {
                        ok2 = zmxp_encode_laswp_col_r16(
                            enc2, pipes, is_bf16, Ar_buf, Ai_buf, ld,
                            0, k, k_next + jb_next, n_right, cyc_cnt,
                            scratch.buf_laswp_off, scratch.buf_laswp_rows, Dr_buf, Di_buf);
                    }
                    if (ok2) {
                        ok2 = zmxp_encode_panel_scale_planar_r16(
                                  enc2, pipes, is_bf16, Ar_buf, Ai_buf, ld, k, k_next + jb_next,
                                  jb, n_right, w_allow_3m, scratch.buf_scale, 3u * kScaleStride) &&
                              zmxp_encode_pack_copy_dyn_r16(
                                  enc2, pipes, is_bf16, Ar_buf, Ai_buf, ld, k, k_next + jb_next,
                                  n_right, jb, nr_pad, k_pad, 1, scratch.buf_scale, 3u * kScaleStride, scratch.buf_b1) &&
                              zmxp_encode_gemm_cond2_r16_dispatch(
                                  enc2, pipes, is_bf16,
                                  scratch.buf_wp, 0, jb_pad, scratch.buf_b1, 0, nr_pad, 2,
                                  Ar_buf, Ai_buf, ld, k, k_next + jb_next, jb, n_right, jb_pad, nr_pad, k_pad,
                                  0, 2, w_rr, w_ii, w_ri, w_ir, 0.0f, swizzle,
                                  scratch.buf_scale, 0u, 3u * kScaleStride) &&
                              zmxp_encode_panel_scale_planar_r16(
                                  enc2, pipes, is_bf16, Ar_buf, Ai_buf, ld, k, k_next + jb_next,
                                  jb, n_right, allow_3m, scratch.buf_scale, 4u * kScaleStride) &&
                              zmxp_encode_pack_copy_dyn_r16(
                                  enc2, pipes, is_bf16, Ar_buf, Ai_buf, ld, k, k_next + jb_next,
                                  n_right, jb, nr_pad, k_pad, 1, scratch.buf_scale, 4u * kScaleStride, scratch.buf_b1) &&
                              zmxp_encode_gemm_cond2_r16_dispatch(
                                  enc2, pipes, is_bf16,
                                  scratch.buf_a, 0, m_pad, scratch.buf_b1, 0, nr_pad, 2,
                                  Ar_buf, Ai_buf, ld, k_next, k_next + jb_next, m_rem, n_right, m_pad, nr_pad, k_pad,
                                  0, 3, -1.0f, +1.0f, -1.0f, -1.0f, 1.0f, swizzle,
                                  scratch.buf_scale, 0u * kScaleStride, 4u * kScaleStride);
                    }
                    if (enc2) [enc2 endEncoding];
                    if (ok2) {
                        [cb2 commit];
                        tg_r0 = ozaki_mtl_now_ns();
                        async_cb.cb = cb2;
                        dual_ok = true;
                    } else {
                        [cb1 waitUntilCompleted];
                    }
                }
                if (dual_ok) {
                    [cb1 waitUntilCompleted];
                    if (cb1.status != MTLCommandBufferStatusCompleted) {
                        dual_ok = false;
                    } else {
                        tm.gpu_trailing_ms += zmxp_cb_gpu_ms(cb1);
                    }
                }
            }
            if (!dual_ok) return -1;
            swaps_pending = false; /* GPU CB #1 + CB #2 own all [k, k+jb) swaps! */

            /* Check CB #1-exclusive scale slots (slots 1 & 2; slot 0 is read by CB #2!). */
            const ozaki_zmxp_gpu_scale_t *sc1_p = reinterpret_cast<const ozaki_zmxp_gpu_scale_t *>(sc_base + 1u * kScaleStride);
            const ozaki_zmxp_gpu_scale_t *sc2_p = reinterpret_cast<const ozaki_zmxp_gpu_scale_t *>(sc_base + 2u * kScaleStride);
            if (sc1_p->bad_flag != 0u || sc2_p->bad_flag != 0u) {
                (void)async_cb.wait_ok();
                return 2;
            }

            /* CPU Overlap #2: unpack + factor next panel + parallel CTRTRI -> W[next_w_slot]
             * 100% disjoint from CB #2 (left + right columns)! */
            const uint64_t tc0 = ozaki_mtl_now_ns();
            const int next_pld = ozaki_mtl_round_up_i(m_rem, 32);
            const size_t npsz = static_cast<size_t>(next_pld) * static_cast<size_t>(jb_next);
            bool next_oom = false;
            try {
                zmxp_grow_planar_scratch(ws.panel_r, ws.panel_i, npsz);
            } catch (...) { next_oom = true; }

            int next_prc = 0;
            bool next_ovf = false;
            std::vector<float> next_dr, next_di;
            if (!next_oom) {
                if (!zmxp_unpack_r16_rect_to_f32(m_rem, jb_next, Ar + off_as, Ai + off_as, ld,
                                                 ws.panel_r.data(), ws.panel_i.data(), next_pld,
                                                 nullptr, false, is_bf16)) {
                    next_ovf = true;
                } else {
                    next_prc = zmxp_cgetrf_panel_guarded(
                        m_rem, jb_next, ws.panel_r.data(), ws.panel_i.data(), next_pld, ipiv + k_next);
                    if (next_prc == 0) {
                        next_dr.resize(static_cast<size_t>(jb_next));
                        next_di.resize(static_cast<size_t>(jb_next));
                        for (int i = 0; i < jb_next; ++i) {
                            const size_t di = static_cast<size_t>(i) * static_cast<size_t>(next_pld) + static_cast<size_t>(i);
                            next_dr[static_cast<size_t>(i)] = ws.panel_r[di];
                            next_di[static_cast<size_t>(i)] = ws.panel_i[di];
                        }
                        if (!zmxp_pack_f32_rect_to_r16(m_rem, jb_next, ws.panel_r.data(), ws.panel_i.data(), next_pld,
                                                       Ar + off_as, Ai + off_as, ld, false, is_bf16)) {
                            next_ovf = true;
                        }
                    }
                }
            }
            const uint64_t tp_end = ozaki_mtl_now_ns();
            tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(tp_end - tc0);

            bool next_w_ok = false;
            ZmxpOpScale next_sc_w;
            if (!next_oom && !next_ovf && next_prc == 0) {
                for (int i = 0; i < jb_next; ++i) ipiv[k_next + i] += k_next;
                if (next_want_trtri && next_w_ld > 0) {
                    const uint64_t tt0 = ozaki_mtl_now_ns();
                    float *nwr = static_cast<float *>(scratch.wr_slot(next_w_slot).contents);
                    float *nwi = static_cast<float *>(scratch.wi_slot(next_w_slot).contents);
                    float mr_w = 0.0f, mi_w = 0.0f;
                    if (zmxp_ctrtri_lower_guarded(jb_next, true, ws.panel_r.data(), ws.panel_i.data(), next_pld,
                                                  nwr, nwi, next_w_ld, 1e6, &mr_w, &mi_w) == 0) {
                        next_sc_w = zmxp_prepare_op_scale(allow_3m, prec, 1, mr_w, mi_w);
                        if (!next_sc_w.zero_r || !next_sc_w.zero_i) {
                            next_w_ok = true;
                        }
                    }
                    tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                }
            }
            const uint64_t tc1 = ozaki_mtl_now_ns();

            double cb2_gpu_ms = 0.0;
            const bool right_ok = async_cb.wait_ok(&cb2_gpu_ms);
            const uint64_t tg_r1 = ozaki_mtl_now_ns();
            tm.gpu_trailing_ms += cb2_gpu_ms;
            {
                const uint64_t ov_s = std::max(tg_r0, tc0);
                const uint64_t ov_e = std::min(tg_r1, tc1);
                if (ov_e > ov_s) tm.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
            }
            if (!right_ok) return -1;
            if (next_oom) return -2;

            const ozaki_zmxp_gpu_scale_t *sc0_p = reinterpret_cast<const ozaki_zmxp_gpu_scale_t *>(sc_base + 0u * kScaleStride);
            const ozaki_zmxp_gpu_scale_t *sc3_p = reinterpret_cast<const ozaki_zmxp_gpu_scale_t *>(sc_base + 3u * kScaleStride);
            const ozaki_zmxp_gpu_scale_t *sc4_p = reinterpret_cast<const ozaki_zmxp_gpu_scale_t *>(sc_base + 4u * kScaleStride);
            if (sc0_p->bad_flag != 0u || sc3_p->bad_flag != 0u || sc4_p->bad_flag != 0u) return 2;
            const bool l21_nz = (sc0_p->max_r_bits != 0u || sc0_p->max_i_bits != 0u);
            if (sc1_p->max_r_bits != 0u || sc1_p->max_i_bits != 0u) {
                if (sc1_p->use_3m != 0u) tm.gpu_3m_calls++; else tm.gpu_4m_calls++;
            }
            if (l21_nz && (sc2_p->max_r_bits != 0u || sc2_p->max_i_bits != 0u)) {
                if (sc0_p->use_3m != 0u && sc2_p->use_3m != 0u) tm.gpu_3m_calls++; else tm.gpu_4m_calls++;
            }
            if (sc3_p->max_r_bits != 0u || sc3_p->max_i_bits != 0u) {
                if (sc3_p->use_3m != 0u) tm.gpu_3m_calls++; else tm.gpu_4m_calls++;
            }
            if (l21_nz && (sc4_p->max_r_bits != 0u || sc4_p->max_i_bits != 0u)) {
                if (sc0_p->use_3m != 0u && sc4_p->use_3m != 0u) tm.gpu_3m_calls++; else tm.gpu_4m_calls++;
            }
            if (next_ovf) return 2;
            if (next_prc != 0) return 1;

            /* Publish next_diag AFTER GPU CB #2 finishes (0% false sharing!). */
            std::memcpy(diag_r + k_next, next_dr.data(), static_cast<size_t>(jb_next) * sizeof(float));
            std::memcpy(diag_i + k_next, next_di.data(), static_cast<size_t>(jb_next) * sizeof(float));
            cur_pld = next_pld;
            cur_w_slot = next_w_slot;
            cur_w_ok = next_w_ok;
            cur_w_ld = next_w_ld;
            cur_sc_w = next_sc_w;
            swaps_pending = true;
            panel_ready = true;
        } else if (use_gpu_right && n_right > 0) {
            /* Classic r16 lookahead fallback (when use_trtri_opt==false or ill-conditioned L11). */
            flush_pending_swaps_cpu(k, k + jb);
            const int sld = ozaki_mtl_round_up_i(jb, 32);
            const size_t ssz = static_cast<size_t>(sld) * static_cast<size_t>(jb_next);
            try {
                zmxp_grow_planar_scratch(ws.strip_r, ws.strip_i, ssz);
            } catch (...) { return -2; }
            {
                const uint64_t tt0 = ozaki_mtl_now_ns();
                if (!zmxp_unpack_r16_rect_to_f32(jb, jb_next, Ar + off_us, Ai + off_us, ld,
                                                 ws.strip_r.data(), ws.strip_i.data(), sld,
                                                 nullptr, false, is_bf16)) return 2;
                if (zmxp_ctrsm_left_lower_unit(jb, jb_next, Pr, Pi, cur_pld,
                                               ws.strip_r.data(), ws.strip_i.data(), sld) != 0) return 1;
                if (!zmxp_pack_f32_rect_to_r16(jb, jb_next, ws.strip_r.data(), ws.strip_i.data(), sld,
                                               Ar + off_us, Ai + off_us, ld, false, is_bf16)) return 2;
                tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
            }

            float mr_l21 = 0.0f, mi_l21 = 0.0f, mr_us = 0.0f, mi_us = 0.0f;
            if (!zmxp_scan_planar_f32_rect(m_rem, jb, Pr + jb, Pi + jb, cur_pld, mr_l21, mi_l21) ||
                !zmxp_scan_planar_f32_rect(jb, jb_next, ws.strip_r.data(), ws.strip_i.data(), sld, mr_us, mi_us)) {
                return 2;
            }
            const ZmxpOpScale sc_l21 = zmxp_prepare_op_scale(allow_3m, prec, 1, mr_l21, mi_l21);
            const ZmxpOpScale sc_us  = zmxp_prepare_op_scale(sc_l21.use_3m, prec, 1, mr_us, mi_us);
            const bool strip_3m = sc_l21.use_3m && sc_us.use_3m;
            const bool l21_nonzero = (!sc_l21.zero_r || !sc_l21.zero_i);
            const bool us_nonzero  = (!sc_us.zero_r || !sc_us.zero_i);

            float alpha_strip_3m = 0.0f, s_rr = 0.0f, s_ii = 0.0f, s_ri = 0.0f, s_ir = 0.0f;
            if (strip_3m) {
                alpha_strip_3m = -static_cast<float>(std::ldexp(1.0, sc_l21.e_r + sc_us.e_r));
                if (!std::isfinite(alpha_strip_3m)) return 1;
            } else {
                if (!zmxp_compute_4m_alphas(-1.0f, false, sc_l21, sc_us, s_rr, s_ii, s_ri, s_ir)) return 1;
            }

            const int m_pad  = ozaki_mtl_round_up_i(m_rem, pipes.tile.gemm_sn);
            const int k_pad  = ozaki_mtl_round_up_i(jb, 32);
            const int ns_pad = ozaki_mtl_round_up_i(jb_next, pipes.tile.gemm_sm);
            const int nr_pad = ozaki_mtl_round_up_i(n_right, pipes.tile.gemm_sm);
            const size_t a_planes = sc_l21.use_3m ? 3u : 2u;
            const size_t b_planes = allow_3m ? 3u : 2u;
            if (!scratch.ensure(rt.dev, scratch.buf_a,
                                             a_planes * static_cast<size_t>(m_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                !scratch.ensure(rt.dev, scratch.buf_b0,
                                             b_planes * static_cast<size_t>(ns_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                !scratch.ensure(rt.dev, scratch.buf_b1,
                                             b_planes * static_cast<size_t>(nr_pad) * static_cast<size_t>(k_pad) * elem_b)) {
                return -2;
            }

            const size_t rsz = static_cast<size_t>(sld) * static_cast<size_t>(n_right);
            try {
                zmxp_grow_planar_scratch(ws.strip_r, ws.strip_i, rsz);
            } catch (...) { return -2; }
            float *sr_ptr = ws.strip_r.data();
            float *si_ptr = ws.strip_i.data();

            int u12_rc = 0;
            bool u12_ovf = false;
            uint64_t u12_s = 0, u12_e = 0;
            ZmxpGroupJoin u12_join;
            if (n_right >= 128) {
                /* Conversion uses the caller's strip vectors and the same
                 * bounded internal CTRSM as the FP32 path. */
                u12_join.group = dispatch_group_create();
                if (u12_join.group) {
                    int *rc_p = &u12_rc;
                    bool *ovf_p = &u12_ovf;
                    uint64_t *ts_p = &u12_s, *te_p = &u12_e;
                    dispatch_group_async(
                        u12_join.group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                            *ts_p = ozaki_mtl_now_ns();
                            *rc_p = zmxp_run_allocating_task([&] {
                                if (!zmxp_unpack_r16_rect_to_f32(jb, n_right, Ar + off_ur, Ai + off_ur, ld,
                                                                 sr_ptr, si_ptr, sld, nullptr, false, is_bf16)) {
                                    *ovf_p = true;
                                    return 0;
                                }
                                const int rc = zmxp_ctrsm_left_lower_unit(
                                    jb, n_right, Pr, Pi, cur_pld, sr_ptr, si_ptr, sld);
                                if (rc == 0 &&
                                    !zmxp_pack_f32_rect_to_r16(jb, n_right, sr_ptr, si_ptr, sld,
                                                               Ar + off_ur, Ai + off_ur, ld, false, is_bf16)) {
                                    *ovf_p = true;
                                }
                                return rc;
                            });
                            *te_p = ozaki_mtl_now_ns();
                        });
                }
            }

            const uint64_t tg_s0 = ozaki_mtl_now_ns();
            bool strip_ok = true;
            double cb1_gpu_ms = 0.0;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                if (!enc) {
                    strip_ok = false;
                } else {
                    bool ok = zmxp_encode_pack_trans_r16(
                        enc, pipes, is_bf16, Ar_buf, Ai_buf, ld, k_next, k,
                        m_rem, jb, m_pad, k_pad, sc_l21.mode, sc_l21.s_r, sc_l21.s_i, scratch.buf_a);
                    if (ok && l21_nonzero && us_nonzero) {
                        ok = zmxp_encode_pack_copy_r16(
                            enc, pipes, is_bf16, Ar_buf, Ai_buf, ld, k, k_next,
                            jb_next, jb, ns_pad, k_pad, strip_3m ? 1 : 0, sc_us.s_r, sc_us.s_i, scratch.buf_b0);
                        if (ok) {
                            if (strip_3m) {
                                ok = zmxp_encode_gemm_3m_r16_dispatch(
                                    enc, pipes, is_bf16,
                                    scratch.buf_a, 0, m_pad, scratch.buf_b0, 0, ns_pad, 2,
                                    Ar_buf, Ai_buf, ld, k_next, k_next, m_rem, jb_next, m_pad, ns_pad, k_pad,
                                    0, alpha_strip_3m, 1.0f, swizzle);
                                if (ok) tm.gpu_3m_calls++;
                            } else {
                                ok = zmxp_encode_gemm_4m_r16_dispatch(
                                    enc, pipes, is_bf16,
                                    scratch.buf_a, 0, m_pad, scratch.buf_b0, 0, ns_pad,
                                    Ar_buf, Ai_buf, ld, k_next, k_next, m_rem, jb_next, m_pad, ns_pad, k_pad,
                                    s_rr, s_ii, s_ri, s_ir, 1.0f, swizzle);
                                if (ok) tm.gpu_4m_calls++;
                            }
                        }
                    }
                    [enc endEncoding];
                    if (!ok) {
                        strip_ok = false;
                    } else {
                        [cb commit];
                        [cb waitUntilCompleted];
                        strip_ok = (cb.status == MTLCommandBufferStatusCompleted);
                        if (strip_ok) cb1_gpu_ms = zmxp_cb_gpu_ms(cb);
                    }
                }
            }
            const uint64_t tg_s1 = ozaki_mtl_now_ns();
            if (u12_join.group) {
                u12_join.wait();
                tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(u12_e - u12_s);
                const uint64_t ov_s = std::max(tg_s0, u12_s);
                const uint64_t ov_e = std::min(tg_s1, u12_e);
                if (ov_e > ov_s) tm.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
            } else {
                const uint64_t tt0 = ozaki_mtl_now_ns();
                if (!zmxp_unpack_r16_rect_to_f32(jb, n_right, Ar + off_ur, Ai + off_ur, ld,
                                                 sr_ptr, si_ptr, sld, nullptr, false, is_bf16)) {
                    u12_ovf = true;
                } else {
                    u12_rc = zmxp_ctrsm_left_lower_unit(jb, n_right, Pr, Pi, cur_pld, sr_ptr, si_ptr, sld);
                    if (u12_rc == 0 &&
                        !zmxp_pack_f32_rect_to_r16(jb, n_right, sr_ptr, si_ptr, sld,
                                                   Ar + off_ur, Ai + off_ur, ld, false, is_bf16)) {
                        u12_ovf = true;
                    }
                }
                tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
            }
            if (u12_rc == -2) return -2;
            if (!strip_ok) return -1;
            tm.gpu_trailing_ms += cb1_gpu_ms;
            if (u12_ovf) return 2;
            if (u12_rc != 0) return 1;

            float mr_ur = 0.0f, mi_ur = 0.0f;
            if (!zmxp_scan_planar_r16_rect(jb, n_right, Ar + off_ur, Ai + off_ur, ld, is_bf16, mr_ur, mi_ur)) {
                return 2;
            }
            const ZmxpOpScale sc_ur = zmxp_prepare_op_scale(sc_l21.use_3m, prec, 1, mr_ur, mi_ur);
            const bool right_3m = sc_l21.use_3m && sc_ur.use_3m;
            const bool ur_nonzero = (!sc_ur.zero_r || !sc_ur.zero_i);

            float alpha_r_3m = 0.0f, r_rr = 0.0f, r_ii = 0.0f, r_ri = 0.0f, r_ir = 0.0f;
            if (right_3m) {
                alpha_r_3m = -static_cast<float>(std::ldexp(1.0, sc_l21.e_r + sc_ur.e_r));
                if (!std::isfinite(alpha_r_3m)) return 2;
            } else {
                if (!zmxp_compute_4m_alphas(-1.0f, false, sc_l21, sc_ur, r_rr, r_ii, r_ri, r_ir)) return 2;
            }

            const uint64_t tg_r0 = ozaki_mtl_now_ns();
            bool async_launched = false;
            if (l21_nonzero && ur_nonzero) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                    if (!enc) return -1;
                    bool ok = zmxp_encode_pack_copy_r16(
                        enc, pipes, is_bf16, Ar_buf, Ai_buf, ld, k, k_next + jb_next,
                        n_right, jb, nr_pad, k_pad, right_3m ? 1 : 0, sc_ur.s_r, sc_ur.s_i, scratch.buf_b1);
                    if (ok) {
                        if (right_3m) {
                            ok = zmxp_encode_gemm_3m_r16_dispatch(
                                enc, pipes, is_bf16,
                                scratch.buf_a, 0, m_pad, scratch.buf_b1, 0, nr_pad, 2,
                                Ar_buf, Ai_buf, ld, k_next, k_next + jb_next, m_rem, n_right, m_pad, nr_pad, k_pad,
                                0, alpha_r_3m, 1.0f, swizzle);
                            if (ok) tm.gpu_3m_calls++;
                        } else {
                            ok = zmxp_encode_gemm_4m_r16_dispatch(
                                enc, pipes, is_bf16,
                                scratch.buf_a, 0, m_pad, scratch.buf_b1, 0, nr_pad,
                                Ar_buf, Ai_buf, ld, k_next, k_next + jb_next, m_rem, n_right, m_pad, nr_pad, k_pad,
                                r_rr, r_ii, r_ri, r_ir, 1.0f, swizzle);
                            if (ok) tm.gpu_4m_calls++;
                        }
                    }
                    [enc endEncoding];
                    if (!ok) return -1;
                    [cb commit];
                    async_cb.cb = cb;
                    async_launched = true;
                }
            }

            const uint64_t tc0 = ozaki_mtl_now_ns();
            const int next_pld = ozaki_mtl_round_up_i(m_rem, 32);
            const size_t npsz = static_cast<size_t>(next_pld) * static_cast<size_t>(jb_next);
            bool next_oom = false;
            try {
                zmxp_grow_planar_scratch(ws.panel_r, ws.panel_i, npsz);
            } catch (...) { next_oom = true; }

            int next_prc = 0;
            bool next_ovf = false;
            std::vector<float> next_dr, next_di;
            if (!next_oom) {
                if (!zmxp_unpack_r16_rect_to_f32(m_rem, jb_next, Ar + off_as, Ai + off_as, ld,
                                                 ws.panel_r.data(), ws.panel_i.data(), next_pld,
                                                 nullptr, false, is_bf16)) {
                    next_ovf = true;
                } else {
                    next_prc = zmxp_cgetrf_panel_guarded(
                        m_rem, jb_next, ws.panel_r.data(), ws.panel_i.data(), next_pld, ipiv + k_next);
                    if (next_prc == 0) {
                        next_dr.resize(static_cast<size_t>(jb_next));
                        next_di.resize(static_cast<size_t>(jb_next));
                        for (int i = 0; i < jb_next; ++i) {
                            const size_t di = static_cast<size_t>(i) * static_cast<size_t>(next_pld) + static_cast<size_t>(i);
                            next_dr[static_cast<size_t>(i)] = ws.panel_r[di];
                            next_di[static_cast<size_t>(i)] = ws.panel_i[di];
                        }
                        if (!zmxp_pack_f32_rect_to_r16(m_rem, jb_next, ws.panel_r.data(), ws.panel_i.data(), next_pld,
                                                       Ar + off_as, Ai + off_as, ld, false, is_bf16)) {
                            next_ovf = true;
                        }
                    }
                }
            }
            const uint64_t tc1 = ozaki_mtl_now_ns();
            tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(tc1 - tc0);
            if (!next_oom && !next_ovf && next_prc == 0) {
                for (int i = 0; i < jb_next; ++i) ipiv[k_next + i] += k_next;
            }

            double cb2_gpu_ms = 0.0;
            const bool right_ok = async_cb.wait_ok(&cb2_gpu_ms);
            const uint64_t tg_r1 = ozaki_mtl_now_ns();
            if (async_launched) {
                tm.gpu_trailing_ms += cb2_gpu_ms;
                const uint64_t ov_s = std::max(tg_r0, tc0);
                const uint64_t ov_e = std::min(tg_r1, tc1);
                if (ov_e > ov_s) tm.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
            }
            if (!right_ok) return -1;
            if (next_oom) return -2;
            if (next_ovf) return 2;
            if (next_prc != 0) return 1;

            std::memcpy(diag_r + k_next, next_dr.data(), static_cast<size_t>(jb_next) * sizeof(float));
            std::memcpy(diag_i + k_next, next_di.data(), static_cast<size_t>(jb_next) * sizeof(float));
            cur_pld = next_pld;
            cur_w_ok = false;
            swaps_pending = true;
            panel_ready = true;
        } else {
            /* Non-lookahead tail step. */
            flush_pending_swaps_cpu(k, k + jb);
            const int sld = ozaki_mtl_round_up_i(jb, 32);
            const size_t ssz = static_cast<size_t>(sld) * static_cast<size_t>(n_rem);
            try {
                zmxp_grow_planar_scratch(ws.strip_r, ws.strip_i, ssz);
            } catch (...) { return -2; }
            {
                const uint64_t tt0 = ozaki_mtl_now_ns();
                if (!zmxp_unpack_r16_rect_to_f32(jb, n_rem, Ar + off_us, Ai + off_us, ld,
                                                 ws.strip_r.data(), ws.strip_i.data(), sld,
                                                 nullptr, false, is_bf16)) {
                    return 2;
                }
                if (zmxp_ctrsm_left_lower_unit(jb, n_rem, Pr, Pi, cur_pld,
                                               ws.strip_r.data(), ws.strip_i.data(), sld) != 0) {
                    return 1;
                }
                if (!zmxp_pack_f32_rect_to_r16(jb, n_rem, ws.strip_r.data(), ws.strip_i.data(), sld,
                                               Ar + off_us, Ai + off_us, ld, false, is_bf16)) {
                    return 2;
                }
                tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
            }
            if (use_gpu_full) {
                float mr_l = 0.0f, mi_l = 0.0f, mr_u = 0.0f, mi_u = 0.0f;
                if (!zmxp_scan_planar_f32_rect(m_rem, jb, Pr + jb, Pi + jb, cur_pld, mr_l, mi_l) ||
                    !zmxp_scan_planar_f32_rect(jb, n_rem, ws.strip_r.data(), ws.strip_i.data(), sld, mr_u, mi_u)) {
                    return 2;
                }
                const ZmxpOpScale sc_l = zmxp_prepare_op_scale(allow_3m, prec, 1, mr_l, mi_l);
                const ZmxpOpScale sc_u = zmxp_prepare_op_scale(sc_l.use_3m, prec, 1, mr_u, mi_u);
                const bool do_3m = sc_l.use_3m && sc_u.use_3m;
                if ((!sc_l.zero_r || !sc_l.zero_i) && (!sc_u.zero_r || !sc_u.zero_i)) {
                    float a3 = 0.0f, f_rr = 0.0f, f_ii = 0.0f, f_ri = 0.0f, f_ir = 0.0f;
                    if (do_3m) {
                        a3 = -static_cast<float>(std::ldexp(1.0, sc_l.e_r + sc_u.e_r));
                        if (!std::isfinite(a3)) return 2;
                    } else {
                        if (!zmxp_compute_4m_alphas(-1.0f, false, sc_l, sc_u, f_rr, f_ii, f_ri, f_ir)) return 2;
                    }
                    const int m_pad = ozaki_mtl_round_up_i(m_rem, pipes.tile.gemm_sn);
                    const int n_pad = ozaki_mtl_round_up_i(n_rem, pipes.tile.gemm_sm);
                    const int k_pad = ozaki_mtl_round_up_i(jb, 32);
                    const size_t pl = do_3m ? 3u : 2u;
                    if (!scratch.ensure(rt.dev, scratch.buf_a,
                                                     pl * static_cast<size_t>(m_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                        !scratch.ensure(rt.dev, scratch.buf_b0,
                                                     pl * static_cast<size_t>(n_pad) * static_cast<size_t>(k_pad) * elem_b)) {
                        return -2;
                    }
                    bool ok = false;
                    double cb_gpu_ms = 0.0;
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                        if (enc) {
                            ok = zmxp_encode_pack_trans_r16(enc, pipes, is_bf16, Ar_buf, Ai_buf, ld, k_next, k,
                                                            m_rem, jb, m_pad, k_pad, do_3m ? 1 : 0, sc_l.s_r, sc_l.s_i, scratch.buf_a) &&
                                 zmxp_encode_pack_copy_r16(enc, pipes, is_bf16, Ar_buf, Ai_buf, ld, k, k_next,
                                                           n_rem, jb, n_pad, k_pad, do_3m ? 1 : 0, sc_u.s_r, sc_u.s_i, scratch.buf_b0);
                            if (ok) {
                                if (do_3m) {
                                    ok = zmxp_encode_gemm_3m_r16_dispatch(
                                        enc, pipes, is_bf16,
                                        scratch.buf_a, 0, m_pad, scratch.buf_b0, 0, n_pad, 2,
                                        Ar_buf, Ai_buf, ld, k_next, k_next, m_rem, n_rem, m_pad, n_pad, k_pad,
                                        0, a3, 1.0f, swizzle);
                                    if (ok) tm.gpu_3m_calls++;
                                } else {
                                    ok = zmxp_encode_gemm_4m_r16_dispatch(
                                        enc, pipes, is_bf16,
                                        scratch.buf_a, 0, m_pad, scratch.buf_b0, 0, n_pad,
                                        Ar_buf, Ai_buf, ld, k_next, k_next, m_rem, n_rem, m_pad, n_pad, k_pad,
                                        f_rr, f_ii, f_ri, f_ir, 1.0f, swizzle);
                                    if (ok) tm.gpu_4m_calls++;
                                }
                            }
                            [enc endEncoding];
                            if (ok) {
                                [cb commit];
                                [cb waitUntilCompleted];
                                ok = (cb.status == MTLCommandBufferStatusCompleted);
                                if (ok) cb_gpu_ms = zmxp_cb_gpu_ms(cb);
                            }
                        }
                    }
                    tm.gpu_trailing_ms += cb_gpu_ms;
                    if (!ok) return -1;
                }
            } else {
                const uint64_t tp0 = ozaki_mtl_now_ns();
                const int tld = ozaki_mtl_round_up_i(m_rem, 32);
                std::vector<float> tr(static_cast<size_t>(tld) * static_cast<size_t>(n_rem));
                std::vector<float> ti(static_cast<size_t>(tld) * static_cast<size_t>(n_rem));
                if (!zmxp_unpack_r16_rect_to_f32(m_rem, n_rem, Ar + off_as, Ai + off_as, ld,
                                                 tr.data(), ti.data(), tld, nullptr, false, is_bf16)) {
                    return 2;
                }
                if (zmxp_cgemm_cpu_planar(
                        OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, false,
                        m_rem, n_rem, jb, -1.0f,
                        Pr + jb, Pi + jb, cur_pld,
                        ws.strip_r.data(), ws.strip_i.data(), sld,
                        1.0f, tr.data(), ti.data(), tld) != 0) {
                    return 1;
                }
                const bool pk_ok = zmxp_pack_f32_rect_to_r16(
                    m_rem, n_rem, tr.data(), ti.data(), tld, Ar + off_as, Ai + off_as, ld, false, is_bf16);
                tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
                if (!pk_ok) return 2;
            }
            cur_w_ok = false;
        }
        k += jb;
    }

    return 0;
}

static int zmxp_stage1_chol_factor_r16(
    const ozaki_metal_zgemm_runtime_t &rt,
    const ZmxpMetalPipelines &pipes,
    bool is_bf16,
    bool allow_3m,
    int user_nb,
    int N,
    ZmxpWorkspace &ws,
    ZmxpStage1Timings &tm) {
    const int prec = is_bf16 ? OZAKI_ZMXP_PREC_BF16 : OZAKI_ZMXP_PREC_FP16;
    const bool is_apple10 = (rt.supports_apple10 != 0);
    const int gpu_min = zmxp_gpu_min_trailing(N, is_apple10);
    const bool use_trtri_opt = !ws.scratch.trtri_disabled && zmxp_parse_bool_env("OZAKI_ZMXP_TRTRI", is_apple10);
    const size_t elem_b = sizeof(uint16_t);
    const int swizzle = is_apple10 ? ((N >= 8192) ? 4 : 3) : 2;
    const int h_align = zmxp_herk_align(pipes.tile);
    static constexpr size_t kScaleStride = 256u; /* slot 0: A21, slot 1: L21 */

    uint16_t *Ar = ws.arena16.re;
    uint16_t *Ai = ws.arena16.im;
    float *diag_r = ws.arena16.diag_r;
    const int ld = ws.arena16.ld;
    const size_t ld_sz = static_cast<size_t>(ld);
    id<MTLBuffer> Ar_buf = ws.arena16.buf_r;
    id<MTLBuffer> Ai_buf = ws.arena16.buf_i;
    id<MTLBuffer> Dr_buf = ws.arena16.buf_diag_r;
    ZmxpPackScratch &scratch = ws.scratch;

    ZmxpAsyncCbGuard async_cb;

    bool panel_ready = false;
    int cur_pld = 0;
    bool pending_gpu_l21 = false;
    int cur_w_slot = 0;
    int pending_w_ld = 0;
    ZmxpOpScale pending_sc_w;

    for (int k = 0; k < N; ) {
        const int jb = zmxp_choose_step_nb(user_nb, is_apple10, true, N - k, N, k == 0);
        const int k_next = k + jb;
        const int m_rem = N - k_next;

        const size_t off_a11 = static_cast<size_t>(k) + static_cast<size_t>(k) * ld_sz;
        const size_t off_l21 = static_cast<size_t>(k_next) + static_cast<size_t>(k) * ld_sz;

        if (!panel_ready) {
            const uint64_t tp0 = ozaki_mtl_now_ns();
            cur_pld = ozaki_mtl_round_up_i(jb, 32);
            const size_t psz = static_cast<size_t>(cur_pld) * static_cast<size_t>(jb);
            try {
                zmxp_grow_planar_scratch(ws.panel_r, ws.panel_i, psz);
            } catch (...) { return -2; }
            if (!zmxp_unpack_r16_rect_to_f32(jb, jb, Ar + off_a11, Ai + off_a11, ld,
                                             ws.panel_r.data(), ws.panel_i.data(), cur_pld,
                                             diag_r + k, true, is_bf16)) {
                return 2;
            }
            const int prc = zmxp_cpotrf_lower_guarded(jb, ws.panel_r.data(), ws.panel_i.data(), cur_pld);
            if (prc != 0) {
                tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
                return 1;
            }
            for (int j = 0; j < jb; ++j) {
                diag_r[k + j] = ws.panel_r[static_cast<size_t>(j) * static_cast<size_t>(cur_pld) + static_cast<size_t>(j)];
            }
            const bool pk_ok = zmxp_pack_f32_rect_to_r16(
                jb, jb, ws.panel_r.data(), ws.panel_i.data(), cur_pld,
                Ar + off_a11, Ai + off_a11, ld, true, is_bf16);
            tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
            if (!pk_ok) return 2;

            if (m_rem > 0) {
                const bool want_trtri_0 = use_trtri_opt && jb >= 256 && m_rem >= 1024;
                bool trtri_ok = false;
                if (want_trtri_0) {
                    const int w_ld = ozaki_mtl_round_up_i(jb, 32);
                    const size_t w_bytes = static_cast<size_t>(w_ld) * static_cast<size_t>(jb) * sizeof(float);
                    if (scratch.try_ensure(rt.dev, {{&scratch.wr_slot(cur_w_slot), w_bytes},
                                                    {&scratch.wi_slot(cur_w_slot), w_bytes},
                                                    {&scratch.buf_scale, 2u * kScaleStride}})) {
                        float *wr_p = static_cast<float *>(scratch.wr_slot(cur_w_slot).contents);
                        float *wi_p = static_cast<float *>(scratch.wi_slot(cur_w_slot).contents);
                        const uint64_t tt0 = ozaki_mtl_now_ns();
                        float mr_w = 0.0f, mi_w = 0.0f;
                        if (zmxp_ctrtri_lower_guarded(jb, false, ws.panel_r.data(), ws.panel_i.data(), cur_pld,
                                                      wr_p, wi_p, w_ld, 1e6, &mr_w, &mi_w) == 0) {
                            pending_sc_w = zmxp_prepare_op_scale(allow_3m, prec, 3, mr_w, mi_w);
                            if (!pending_sc_w.zero_r || !pending_sc_w.zero_i) {
                                pending_w_ld = w_ld;
                                pending_gpu_l21 = true;
                                trtri_ok = true;
                            }
                        }
                        tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                    }
                }
                if (!trtri_ok) {
                    const uint64_t tt0 = ozaki_mtl_now_ns();
                    const int sld = ozaki_mtl_round_up_i(m_rem, 32);
                    const size_t ssz = static_cast<size_t>(sld) * static_cast<size_t>(jb);
                    try {
                        zmxp_grow_planar_scratch(ws.strip_r, ws.strip_i, ssz);
                    } catch (...) { return -2; }
                    if (!zmxp_unpack_r16_rect_to_f32(m_rem, jb, Ar + off_l21, Ai + off_l21, ld,
                                                     ws.strip_r.data(), ws.strip_i.data(), sld,
                                                     nullptr, false, is_bf16)) {
                        return 2;
                    }
                    if (zmxp_ctrsm_right_lower_conjtrans(m_rem, jb, ws.panel_r.data(), ws.panel_i.data(), cur_pld,
                                                         ws.strip_r.data(), ws.strip_i.data(), sld) != 0) {
                        return 1;
                    }
                    if (!zmxp_pack_f32_rect_to_r16(m_rem, jb, ws.strip_r.data(), ws.strip_i.data(), sld,
                                                   Ar + off_l21, Ai + off_l21, ld, false, is_bf16)) {
                        return 2;
                    }
                    tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                    pending_gpu_l21 = false;
                }
            }
        }
        panel_ready = false;
        if (m_rem <= 0) break;

        if (m_rem < gpu_min) {
            const int sld = ozaki_mtl_round_up_i(m_rem, 32);
            const size_t ssz = static_cast<size_t>(sld) * static_cast<size_t>(jb);
            try {
                zmxp_grow_planar_scratch(ws.strip_r, ws.strip_i, ssz);
            } catch (...) { return -2; }
            if (!zmxp_unpack_r16_rect_to_f32(m_rem, jb, Ar + off_l21, Ai + off_l21, ld,
                                             ws.strip_r.data(), ws.strip_i.data(), sld,
                                             nullptr, false, is_bf16)) {
                return 2;
            }
            if (pending_gpu_l21) {
                const uint64_t tt0 = ozaki_mtl_now_ns();
                if (zmxp_ctrsm_right_lower_conjtrans(m_rem, jb, ws.panel_r.data(), ws.panel_i.data(), cur_pld,
                                                     ws.strip_r.data(), ws.strip_i.data(), sld) != 0) {
                    return 1;
                }
                if (!zmxp_pack_f32_rect_to_r16(m_rem, jb, ws.strip_r.data(), ws.strip_i.data(), sld,
                                               Ar + off_l21, Ai + off_l21, ld, false, is_bf16)) {
                    return 2;
                }
                tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                pending_gpu_l21 = false;
            }
            const uint64_t tp0 = ozaki_mtl_now_ns();
            const int tld = ozaki_mtl_round_up_i(m_rem, 32);
            std::vector<float> tr(static_cast<size_t>(tld) * static_cast<size_t>(m_rem));
            std::vector<float> ti(static_cast<size_t>(tld) * static_cast<size_t>(m_rem));
            const size_t off_a22 = static_cast<size_t>(k_next) + static_cast<size_t>(k_next) * ld_sz;
            if (!zmxp_unpack_r16_rect_to_f32(m_rem, m_rem, Ar + off_a22, Ai + off_a22, ld,
                                             tr.data(), ti.data(), tld, diag_r + k_next, true, is_bf16)) {
                return 2;
            }
            if (zmxp_cherk_lower_cpu(m_rem, jb, ws.strip_r.data(), ws.strip_i.data(), sld,
                                     tr.data(), ti.data(), tld) != 0) {
                return 1;
            }
            for (int j = 0; j < m_rem; ++j) {
                diag_r[k_next + j] = tr[static_cast<size_t>(j) * static_cast<size_t>(tld) + static_cast<size_t>(j)];
            }
            const bool pk_ok = zmxp_pack_f32_rect_to_r16(
                m_rem, m_rem, tr.data(), ti.data(), tld, Ar + off_a22, Ai + off_a22, ld, true, is_bf16);
            tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
            if (!pk_ok) return 2;
            k += jb;
            continue;
        }

        const int jb_next = zmxp_choose_step_nb(user_nb, is_apple10, true, m_rem, N, false);
        const int r = m_rem - jb_next;
        const bool do_lookahead = (r >= gpu_min && jb_next > 0);
        const int k_pad = ozaki_mtl_round_up_i(jb, 32);

        const int tile_align = std::max(h_align, std::max(pipes.tile.gemm_sm, pipes.tile.gemm_sn));
        const int p_pad = ozaki_mtl_round_up_i(jb_next, tile_align);
        const int r_pad = ozaki_mtl_round_up_i(r, tile_align);
        const int m_pad_full = ozaki_mtl_round_up_i(m_rem, tile_align);
        const int total_rows_pad = do_lookahead ? std::max(m_pad_full, jb_next + r_pad) : m_pad_full;
        const size_t l_planes = allow_3m ? 4u : 2u;

        if (!scratch.ensure(rt.dev, scratch.buf_a,
                                         l_planes * static_cast<size_t>(total_rows_pad) * static_cast<size_t>(k_pad) * elem_b)) {
            return -2;
        }

        const int next_w_slot = cur_w_slot ^ 1;
        const bool next_want_trtri = do_lookahead && use_trtri_opt && jb_next >= 256 && r >= 1024;
        int next_w_ld = 0;
        if (next_want_trtri) {
            next_w_ld = ozaki_mtl_round_up_i(jb_next, 32);
            const size_t nw_b = static_cast<size_t>(next_w_ld) * static_cast<size_t>(jb_next) * sizeof(float);
            if (!scratch.try_ensure(rt.dev, {{&scratch.wr_slot(next_w_slot), nw_b},
                                             {&scratch.wi_slot(next_w_slot), nw_b}})) {
                next_w_ld = 0;
            }
        }

        bool step_used_dyn = false;
        bool step_split_l21 = false;
        bool rr_launched = false;
        uint64_t tgr0 = 0;
        ZmxpOpScale sc_l21;

        if (pending_gpu_l21) {
            /* ==================================================================
             * Zero-Bubble Split-CB#1 Schedule A++ for Complex HPD Cholesky 2B!
             *   CB #1 (10x smaller!): A21_top -> L21_top (jb_next x jb) -> PP CHERK!
             *   CB #2 (committed IMMEDIATELY behind CB #1!):
             *         A21_bot -> L21_bot (r x jb) -> RP GEMM + RR CHERK!
             *   CPU Overlap #2 (after tiny CB #1): cpotrf(A11_next) + ctrtri(L11_next)
             *   100% of L21_bot + RP + RR overlaps behind CPU panel + ctrtri!
             * ================================================================== */
            const int jb_pad_m = ozaki_mtl_round_up_i(jb, pipes.tile.gemm_sm);
            const int m_pad_l21 = ozaki_mtl_round_up_i(m_rem, pipes.tile.gemm_sn);
            const size_t wp_planes = pending_sc_w.use_3m ? 3u : 2u;
            const size_t sc_slots = do_lookahead ? 4u : 2u;
            if (!scratch.ensure(rt.dev, scratch.buf_wp,
                                             wp_planes * static_cast<size_t>(jb_pad_m) * static_cast<size_t>(k_pad) * elem_b) ||
                (do_lookahead &&
                 !scratch.ensure(rt.dev, scratch.buf_b0,
                                              l_planes * static_cast<size_t>(p_pad) * static_cast<size_t>(k_pad) * elem_b)) ||
                !scratch.ensure(rt.dev, scratch.buf_scale, sc_slots * kScaleStride)) {
                return -2;
            }

            const float w_rr = pending_sc_w.zero_r ? 0.0f : +static_cast<float>(std::ldexp(1.0, pending_sc_w.e_r));
            const float w_ii = pending_sc_w.zero_i ? 0.0f : +static_cast<float>(std::ldexp(1.0, pending_sc_w.e_i));
            const float w_ri = pending_sc_w.zero_i ? 0.0f : -static_cast<float>(std::ldexp(1.0, pending_sc_w.e_i));
            const float w_ir = pending_sc_w.zero_r ? 0.0f : +static_cast<float>(std::ldexp(1.0, pending_sc_w.e_r));
            if (!std::isfinite(w_rr) || !std::isfinite(w_ii) || !std::isfinite(w_ri) || !std::isfinite(w_ir)) return 2;

            uint8_t *sc_base = static_cast<uint8_t *>(scratch.buf_scale.contents);
            std::memset(sc_base, 0, sc_slots * kScaleStride);
            const bool a21_allow_3m = allow_3m && pending_sc_w.use_3m;
            id<MTLBuffer> cur_wr_buf = scratch.wr_slot(cur_w_slot);
            id<MTLBuffer> cur_wi_buf = scratch.wi_slot(cur_w_slot);

            bool step_a_ok = false;
            @autoreleasepool {
                id<MTLCommandBuffer> cb1 = [rt.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc1 = cb1 ? [cb1 computeCommandEncoder] : nil;
                bool ok1 = (enc1 != nil);
                if (ok1 && do_lookahead) {
                    /* Split CB #1: ONLY top block (jb_next x jb) -> PP CHERK! */
                    ok1 = zmxp_encode_panel_scale_planar_r16(
                              enc1, pipes, is_bf16, Ar_buf, Ai_buf, ld, k_next, k,
                              jb_next, jb, a21_allow_3m, scratch.buf_scale, 0u * kScaleStride) &&
                          zmxp_encode_pack_trans_dyn_r16(
                              enc1, pipes, is_bf16, Ar_buf, Ai_buf, ld, k_next, k,
                              jb_next, jb, p_pad, k_pad, 1,
                              scratch.buf_scale, 0u * kScaleStride, scratch.buf_b0) &&
                          zmxp_encode_pack_trans(
                              enc1, pipes, prec, cur_wr_buf, cur_wi_buf, pending_w_ld, 0, 0,
                              jb, jb, jb_pad_m, k_pad, pending_sc_w.use_3m ? 3 : 0,
                              pending_sc_w.s_r, pending_sc_w.s_i, scratch.buf_wp) &&
                          zmxp_encode_gemm_cond2_r16_dispatch(
                              enc1, pipes, is_bf16,
                              scratch.buf_b0, 0, p_pad, scratch.buf_wp, 0, jb_pad_m, 2,
                              Ar_buf, Ai_buf, ld, k_next, k, jb_next, jb, p_pad, jb_pad_m, k_pad,
                              1, 1, w_rr, w_ii, w_ri, w_ir, 0.0f, swizzle,
                              scratch.buf_scale, 0u * kScaleStride, 0u) &&
                          zmxp_encode_panel_scale_planar_r16(
                              enc1, pipes, is_bf16, Ar_buf, Ai_buf, ld, k_next, k,
                              jb_next, jb, allow_3m, scratch.buf_scale, 1u * kScaleStride) &&
                          zmxp_encode_pack_trans_dyn_r16(
                              enc1, pipes, is_bf16, Ar_buf, Ai_buf, ld, k_next, k,
                              jb_next, jb, p_pad, k_pad, 2,
                              scratch.buf_scale, 1u * kScaleStride, scratch.buf_b0) &&
                          zmxp_encode_cherk_cond_r16_dispatch(
                              enc1, pipes, is_bf16, scratch.buf_b0, 0, p_pad,
                              Ar_buf, Ai_buf, Dr_buf, ld, k_next, k_next, jb_next, p_pad, k_pad,
                              1, -1.0f, 1.0f, swizzle, scratch.buf_scale, 1u * kScaleStride);
                } else if (ok1) {
                    /* Non-lookahead tail: single CB for L21 + full CHERK. */
                    ok1 = zmxp_encode_panel_scale_planar_r16(
                              enc1, pipes, is_bf16, Ar_buf, Ai_buf, ld, k_next, k,
                              m_rem, jb, a21_allow_3m, scratch.buf_scale, 0u) &&
                          zmxp_encode_pack_trans_dyn_r16(
                              enc1, pipes, is_bf16, Ar_buf, Ai_buf, ld, k_next, k,
                              m_rem, jb, total_rows_pad, k_pad, 1,
                              scratch.buf_scale, 0u, scratch.buf_a) &&
                          zmxp_encode_pack_trans(
                              enc1, pipes, prec, cur_wr_buf, cur_wi_buf, pending_w_ld, 0, 0,
                              jb, jb, jb_pad_m, k_pad, pending_sc_w.use_3m ? 3 : 0,
                              pending_sc_w.s_r, pending_sc_w.s_i, scratch.buf_wp) &&
                          zmxp_encode_gemm_cond2_r16_dispatch(
                              enc1, pipes, is_bf16,
                              scratch.buf_a, 0, total_rows_pad, scratch.buf_wp, 0, jb_pad_m, 2,
                              Ar_buf, Ai_buf, ld, k_next, k, m_rem, jb, m_pad_l21, jb_pad_m, k_pad,
                              1, 1, w_rr, w_ii, w_ri, w_ir, 0.0f, swizzle,
                              scratch.buf_scale, 0u, 0u) &&
                          zmxp_encode_panel_scale_planar_r16(
                              enc1, pipes, is_bf16, Ar_buf, Ai_buf, ld, k_next, k,
                              m_rem, jb, allow_3m, scratch.buf_scale, kScaleStride) &&
                          zmxp_encode_pack_trans_dyn_r16(
                              enc1, pipes, is_bf16, Ar_buf, Ai_buf, ld, k_next, k,
                              m_rem, jb, total_rows_pad, k_pad, 2,
                              scratch.buf_scale, kScaleStride, scratch.buf_a) &&
                          zmxp_encode_cherk_cond_r16_dispatch(
                              enc1, pipes, is_bf16, scratch.buf_a, 0, total_rows_pad,
                              Ar_buf, Ai_buf, Dr_buf, ld, k_next, k_next, m_rem, m_pad_full, k_pad,
                              1, -1.0f, 1.0f, swizzle, scratch.buf_scale, kScaleStride);
                }
                if (enc1) [enc1 endEncoding];

                if (ok1) {
                    [cb1 commit];
                    if (do_lookahead) {
                        /* Commit CB #2 (L21_bot + RP GEMM + RR CHERK) IMMEDIATELY behind CB #1! */
                        id<MTLCommandBuffer> cb2 = [rt.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc2 = cb2 ? [cb2 computeCommandEncoder] : nil;
                        bool ok2 = (enc2 != nil) &&
                            zmxp_encode_panel_scale_planar_r16(
                                enc2, pipes, is_bf16, Ar_buf, Ai_buf, ld, k_next + jb_next, k,
                                r, jb, a21_allow_3m, scratch.buf_scale, 2u * kScaleStride) &&
                            zmxp_encode_pack_trans_dyn_r16(
                                enc2, pipes, is_bf16, Ar_buf, Ai_buf, ld, k_next + jb_next, k,
                                r, jb, r_pad, k_pad, 1,
                                scratch.buf_scale, 2u * kScaleStride, scratch.buf_a) &&
                            zmxp_encode_gemm_cond2_r16_dispatch(
                                enc2, pipes, is_bf16,
                                scratch.buf_a, 0, r_pad, scratch.buf_wp, 0, jb_pad_m, 2,
                                Ar_buf, Ai_buf, ld, k_next + jb_next, k, r, jb, r_pad, jb_pad_m, k_pad,
                                1, 1, w_rr, w_ii, w_ri, w_ir, 0.0f, swizzle,
                                scratch.buf_scale, 2u * kScaleStride, 0u) &&
                            zmxp_encode_panel_scale_planar_r16(
                                enc2, pipes, is_bf16, Ar_buf, Ai_buf, ld, k_next + jb_next, k,
                                r, jb, allow_3m, scratch.buf_scale, 3u * kScaleStride) &&
                            zmxp_encode_pack_trans_dyn_r16(
                                enc2, pipes, is_bf16, Ar_buf, Ai_buf, ld, k_next + jb_next, k,
                                r, jb, r_pad, k_pad, 2,
                                scratch.buf_scale, 3u * kScaleStride, scratch.buf_a) &&
                            zmxp_encode_gemm_cond2_r16_dispatch(
                                enc2, pipes, is_bf16,
                                scratch.buf_a, 0, r_pad,
                                scratch.buf_b0, 0, p_pad, 3,
                                Ar_buf, Ai_buf, ld, k_next + jb_next, k_next,
                                r, jb_next, r_pad, p_pad, k_pad,
                                1, 3, -1.0f, -1.0f, +1.0f, -1.0f, 1.0f, swizzle,
                                scratch.buf_scale, 3u * kScaleStride, 1u * kScaleStride) &&
                            zmxp_encode_cherk_cond_r16_dispatch(
                                enc2, pipes, is_bf16, scratch.buf_a, 0, r_pad,
                                Ar_buf, Ai_buf, Dr_buf, ld, k_next + jb_next, k_next + jb_next, r, r_pad, k_pad,
                                1, -1.0f, 1.0f, swizzle, scratch.buf_scale, 3u * kScaleStride);
                        if (enc2) [enc2 endEncoding];
                        if (ok2) {
                            [cb2 commit];
                            tgr0 = ozaki_mtl_now_ns();
                            async_cb.cb = cb2;
                            rr_launched = true;
                            step_split_l21 = true;
                        } else {
                            [cb1 waitUntilCompleted];
                            ok1 = false;
                        }
                    }
                }
                if (ok1) {
                    [cb1 waitUntilCompleted];
                    step_a_ok = (cb1.status == MTLCommandBufferStatusCompleted);
                    if (step_a_ok) tm.gpu_trailing_ms += zmxp_cb_gpu_ms(cb1);
                }
            }
            pending_gpu_l21 = false;
            if (!step_a_ok) return -1;

            const ozaki_zmxp_gpu_scale_t *sc0 = reinterpret_cast<const ozaki_zmxp_gpu_scale_t *>(sc_base);
            if (sc0->bad_flag != 0u) {
                if (rr_launched) (void)async_cb.wait_ok();
                return 2;
            }
            if (sc0->max_r_bits != 0u || sc0->max_i_bits != 0u) {
                if (sc0->use_3m != 0u) tm.gpu_3m_calls++;
                else tm.gpu_4m_calls++;
            }
            if (!do_lookahead) {
                const ozaki_zmxp_gpu_scale_t *sc1 = reinterpret_cast<const ozaki_zmxp_gpu_scale_t *>(sc_base + kScaleStride);
                if (sc1->bad_flag != 0u) return 2;
                if (sc1->max_r_bits != 0u || sc1->max_i_bits != 0u) {
                    if (sc1->use_3m != 0u) tm.gpu_3m_calls++;
                    else tm.gpu_4m_calls++;
                }
            }
            step_used_dyn = true;
        } else {
            /* Non-TRTRI step (CPU L21 already computed): still Dual-CB zero-bubble for PP || (RP+RR)! */
            float mr_l = 0.0f, mi_l = 0.0f;
            if (!zmxp_scan_planar_r16_rect(m_rem, jb, Ar + off_l21, Ai + off_l21, ld, is_bf16, mr_l, mi_l)) return 2;
            sc_l21 = zmxp_prepare_op_scale(allow_3m, prec, 2, mr_l, mi_l);
            const bool l21_nonzero = (!sc_l21.zero_r || !sc_l21.zero_i);
            if (!l21_nonzero) {
                k += jb;
                continue;
            }
            float alpha_herk_3m = -1.0f, h_rr = 0.0f, h_ii = 0.0f, h_ri = 0.0f, h_ir = 0.0f;
            if (sc_l21.use_3m) {
                alpha_herk_3m = -static_cast<float>(std::ldexp(1.0, 2 * sc_l21.e_r));
                if (!std::isfinite(alpha_herk_3m)) return 2;
            } else {
                if (!zmxp_compute_4m_alphas(-1.0f, true, sc_l21, sc_l21, h_rr, h_ii, h_ri, h_ir)) return 2;
            }

            bool step_a_ok = false;
            @autoreleasepool {
                id<MTLCommandBuffer> cb1 = [rt.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc1 = cb1 ? [cb1 computeCommandEncoder] : nil;
                bool ok1 = (enc1 != nil) && zmxp_encode_pack_trans_r16(
                    enc1, pipes, is_bf16, Ar_buf, Ai_buf, ld, k_next, k,
                    m_rem, jb, total_rows_pad, k_pad, sc_l21.mode, sc_l21.s_r, sc_l21.s_i, scratch.buf_a);
                if (ok1) {
                    const int pp_n = do_lookahead ? jb_next : m_rem;
                    const int pp_pad = do_lookahead ? p_pad : m_pad_full;
                    if (sc_l21.use_3m) {
                        ok1 = zmxp_encode_cherk_3m_r16_dispatch(
                            enc1, pipes, is_bf16, scratch.buf_a, 0, total_rows_pad,
                            Ar_buf, Ai_buf, Dr_buf, ld, k_next, k_next, pp_n, pp_pad, k_pad,
                            alpha_herk_3m, 1.0f, swizzle);
                        if (ok1) tm.gpu_3m_calls++;
                    } else {
                        ok1 = zmxp_encode_cherk_4m_r16_dispatch(
                            enc1, pipes, is_bf16, scratch.buf_a, 0, total_rows_pad,
                            Ar_buf, Ai_buf, Dr_buf, ld, k_next, k_next, pp_n, pp_pad, k_pad,
                            h_rr, h_ii, h_ir, 1.0f, swizzle);
                        if (ok1) tm.gpu_4m_calls++;
                    }
                }
                if (enc1) [enc1 endEncoding];
                if (ok1) {
                    [cb1 commit];
                    if (do_lookahead) {
                        id<MTLCommandBuffer> cb2 = [rt.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc2 = cb2 ? [cb2 computeCommandEncoder] : nil;
                        bool ok2 = (enc2 != nil);
                        if (ok2) {
                            if (sc_l21.use_3m) {
                                ok2 = zmxp_encode_gemm_3m_r16_dispatch(
                                          enc2, pipes, is_bf16,
                                          scratch.buf_a, jb_next, total_rows_pad,
                                          scratch.buf_a, 0, total_rows_pad, 3,
                                          Ar_buf, Ai_buf, ld, k_next + jb_next, k_next,
                                          r, jb_next, r_pad, p_pad, k_pad,
                                          1, alpha_herk_3m, 1.0f, swizzle) &&
                                      zmxp_encode_cherk_3m_r16_dispatch(
                                          enc2, pipes, is_bf16, scratch.buf_a, jb_next, total_rows_pad,
                                          Ar_buf, Ai_buf, Dr_buf, ld, k_next + jb_next, k_next + jb_next, r, r_pad, k_pad,
                                          alpha_herk_3m, 1.0f, swizzle);
                                if (ok2) tm.gpu_3m_calls++;
                            } else {
                                ok2 = zmxp_encode_gemm_4m_r16_dispatch(
                                          enc2, pipes, is_bf16,
                                          scratch.buf_a, jb_next, total_rows_pad,
                                          scratch.buf_a, 0, total_rows_pad,
                                          Ar_buf, Ai_buf, ld, k_next + jb_next, k_next,
                                          r, jb_next, r_pad, p_pad, k_pad,
                                          h_rr, h_ii, h_ri, h_ir, 1.0f, swizzle) &&
                                      zmxp_encode_cherk_4m_r16_dispatch(
                                          enc2, pipes, is_bf16, scratch.buf_a, jb_next, total_rows_pad,
                                          Ar_buf, Ai_buf, Dr_buf, ld, k_next + jb_next, k_next + jb_next, r, r_pad, k_pad,
                                          h_rr, h_ii, h_ir, 1.0f, swizzle);
                                if (ok2) tm.gpu_4m_calls++;
                            }
                        }
                        if (enc2) [enc2 endEncoding];
                        if (ok2) {
                            [cb2 commit];
                            tgr0 = ozaki_mtl_now_ns();
                            async_cb.cb = cb2;
                            rr_launched = true;
                        } else {
                            [cb1 waitUntilCompleted];
                            ok1 = false;
                        }
                    }
                }
                if (ok1) {
                    [cb1 waitUntilCompleted];
                    step_a_ok = (cb1.status == MTLCommandBufferStatusCompleted);
                    if (step_a_ok) tm.gpu_trailing_ms += zmxp_cb_gpu_ms(cb1);
                }
            }
            if (!step_a_ok) return -1;
        }

        if (do_lookahead) {
            /* CPU Overlap #2: unpack + cpotrf(A11_next) + parallel ctrtri(L11_next -> W[next_w_slot])!
             * 100% disjoint from GPU CB #2 (RP writes A21_next, RR writes A22_next)! */
            const uint64_t tc0 = ozaki_mtl_now_ns();
            const size_t off_n11 = static_cast<size_t>(k_next) + static_cast<size_t>(k_next) * ld_sz;
            const size_t off_n21 = static_cast<size_t>(k_next + jb_next) + static_cast<size_t>(k_next) * ld_sz;
            const int next_pld = ozaki_mtl_round_up_i(jb_next, 32);
            const size_t npsz = static_cast<size_t>(next_pld) * static_cast<size_t>(jb_next);
            bool next_oom = false, next_ovf = false;
            try {
                zmxp_grow_planar_scratch(ws.panel_r, ws.panel_i, npsz);
            } catch (...) { next_oom = true; }

            int next_rc = 0;
            std::vector<float> next_diag;
            if (!next_oom) {
                if (!zmxp_unpack_r16_rect_to_f32(jb_next, jb_next, Ar + off_n11, Ai + off_n11, ld,
                                                 ws.panel_r.data(), ws.panel_i.data(), next_pld,
                                                 diag_r + k_next, true, is_bf16)) {
                    next_ovf = true;
                } else {
                    next_rc = zmxp_cpotrf_lower_guarded(jb_next, ws.panel_r.data(), ws.panel_i.data(), next_pld);
                    if (next_rc == 0) {
                        next_diag.resize(static_cast<size_t>(jb_next));
                        for (int j = 0; j < jb_next; ++j) {
                            next_diag[static_cast<size_t>(j)] =
                                ws.panel_r[static_cast<size_t>(j) * static_cast<size_t>(next_pld) + static_cast<size_t>(j)];
                        }
                        if (!zmxp_pack_f32_rect_to_r16(jb_next, jb_next, ws.panel_r.data(), ws.panel_i.data(), next_pld,
                                                       Ar + off_n11, Ai + off_n11, ld, true, is_bf16)) {
                            next_ovf = true;
                        }
                    }
                }
            }
            const uint64_t tp_end = ozaki_mtl_now_ns();
            tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(tp_end - tc0);

            bool next_trtri_ready = false;
            ZmxpOpScale next_sc_w;
            if (!next_oom && !next_ovf && next_rc == 0 && r > 0 && next_want_trtri && next_w_ld > 0) {
                const uint64_t tt0 = ozaki_mtl_now_ns();
                float *wr_p = static_cast<float *>(scratch.wr_slot(next_w_slot).contents);
                float *wi_p = static_cast<float *>(scratch.wi_slot(next_w_slot).contents);
                float mr_w = 0.0f, mi_w = 0.0f;
                if (zmxp_ctrtri_lower_guarded(jb_next, false, ws.panel_r.data(), ws.panel_i.data(), next_pld,
                                              wr_p, wi_p, next_w_ld, 1e6, &mr_w, &mi_w) == 0) {
                    next_sc_w = zmxp_prepare_op_scale(allow_3m, prec, 3, mr_w, mi_w);
                    if (!next_sc_w.zero_r || !next_sc_w.zero_i) {
                        next_trtri_ready = true;
                    }
                }
                tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
            }
            const uint64_t tc1 = ozaki_mtl_now_ns();

            double cb2_gpu_ms = 0.0;
            const bool rr_ok = async_cb.wait_ok(&cb2_gpu_ms);
            const uint64_t tgr1 = ozaki_mtl_now_ns();
            if (rr_launched) {
                tm.gpu_trailing_ms += cb2_gpu_ms;
                const uint64_t ov_s = std::max(tgr0, tc0);
                const uint64_t ov_e = std::min(tgr1, tc1);
                if (ov_e > ov_s) tm.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
            }
            if (!rr_ok) return -1;
            if (next_oom) return -2;
            if (step_used_dyn && rr_launched) {
                const uint8_t *sc_b = static_cast<const uint8_t *>(scratch.buf_scale.contents);
                const ozaki_zmxp_gpu_scale_t *sc1 = reinterpret_cast<const ozaki_zmxp_gpu_scale_t *>(sc_b + 1u * kScaleStride);
                if (sc1->bad_flag != 0u) return 2;
                if (step_split_l21) {
                    const ozaki_zmxp_gpu_scale_t *sc2 = reinterpret_cast<const ozaki_zmxp_gpu_scale_t *>(sc_b + 2u * kScaleStride);
                    const ozaki_zmxp_gpu_scale_t *sc3 = reinterpret_cast<const ozaki_zmxp_gpu_scale_t *>(sc_b + 3u * kScaleStride);
                    if (sc2->bad_flag != 0u || sc3->bad_flag != 0u) return 2;
                    if (sc1->max_r_bits != 0u || sc1->max_i_bits != 0u) {
                        if (sc1->use_3m != 0u) tm.gpu_3m_calls++; else tm.gpu_4m_calls++;
                    }
                    if (sc2->max_r_bits != 0u || sc2->max_i_bits != 0u) {
                        if (sc2->use_3m != 0u) tm.gpu_3m_calls++; else tm.gpu_4m_calls++;
                    }
                    if (sc3->max_r_bits != 0u || sc3->max_i_bits != 0u) {
                        if (sc3->use_3m != 0u) tm.gpu_3m_calls += 2; else tm.gpu_4m_calls += 2;
                    }
                } else {
                    if (sc1->max_r_bits != 0u || sc1->max_i_bits != 0u) {
                        if (sc1->use_3m != 0u) tm.gpu_3m_calls += 2;
                        else tm.gpu_4m_calls += 2;
                    }
                }
            }
            if (next_ovf) return 2;
            if (next_rc != 0) return 1;

            /* Write next_diag AFTER GPU CB #2 finishes (0% false sharing!). */
            std::memcpy(diag_r + k_next, next_diag.data(), static_cast<size_t>(jb_next) * sizeof(float));

            /* If next_trtri_ready is false (tail transition or ill-conditioned L11_next),
             * compute CPU ctrsm(A21_next) safely AFTER CB #2 finished updating A21_next! */
            if (!next_trtri_ready && r > 0) {
                const uint64_t tt0 = ozaki_mtl_now_ns();
                const int sld = ozaki_mtl_round_up_i(r, 32);
                const size_t ssz = static_cast<size_t>(sld) * static_cast<size_t>(jb_next);
                try {
                    zmxp_grow_planar_scratch(ws.strip_r, ws.strip_i, ssz);
                } catch (...) { return -2; }
                if (!zmxp_unpack_r16_rect_to_f32(r, jb_next, Ar + off_n21, Ai + off_n21, ld,
                                                 ws.strip_r.data(), ws.strip_i.data(), sld,
                                                 nullptr, false, is_bf16)) return 2;
                if (zmxp_ctrsm_right_lower_conjtrans(
                        r, jb_next, ws.panel_r.data(), ws.panel_i.data(), next_pld,
                        ws.strip_r.data(), ws.strip_i.data(), sld) != 0) return 1;
                if (!zmxp_pack_f32_rect_to_r16(r, jb_next, ws.strip_r.data(), ws.strip_i.data(), sld,
                                               Ar + off_n21, Ai + off_n21, ld, false, is_bf16)) return 2;
                tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
            }

            cur_pld = next_pld;
            if (next_trtri_ready) {
                cur_w_slot = next_w_slot;
                pending_w_ld = next_w_ld;
                pending_sc_w = next_sc_w;
            }
            pending_gpu_l21 = next_trtri_ready;
            panel_ready = true;
        }
        k += jb;
    }
    return 0;
}

/* ============================================================================
 * 7. High-BW Dynamic-Chunk Single-Launch Planar FP32 cgetrs / cpotrs &
 *    True-FP64 Complex Residual Wrappers (228 GB/s CPU ozaki_sme_neon_zresidual)
 * ============================================================================ */

static inline int zmxp_solve_block_for_n(int N) {
    (void)N;
    const int env_blk = zmxp_parse_pos_env_int("OZAKI_ZMXP_SOLVE_BLK", 64, 512);
    if (env_blk > 0) return env_blk;
    /* #255 M5 Pro telemetry: kb=128 minimizes serial O(kb^2) diag solve while keeping
     * full contiguous column streaming at 200+ GB/s! */
    return kZmxpSolveBlock;
}

/* High-BW 2-col (4-stream) r+=8 NEON contiguous-column GEMV subtract:
 * y[r0..r1) -= A[r0..r1, c_start..c_end) * x[c_start..c_end). */
static void zmxp_f32_cgemv_sub_range(
    int r0, int r1, int c_start, int c_end,
    const float *Ar, const float *Ai, size_t ld,
    const float *xr, const float *xi, float *yr, float *yi) {
    if (r0 >= r1 || c_start >= c_end) return;
    /* 2048-float (16 KB Re+Im) tiles fit easily in Apple10 128-192 KB L1D while giving
     * long contiguous 8 KB per-column hardware-prefetcher runs! */
    for (int rb = r0; rb < r1; rb += 2048) {
        const int re = std::min(rb + 2048, r1);
        int c = c_start;
        for (; c + 1 < c_end; c += 2) {
            const float x0r = xr[c + 0], x0i = xi[c + 0];
            const float x1r = xr[c + 1], x1i = xi[c + 1];
            const float *a0r = Ar + static_cast<size_t>(c + 0) * ld, *a0i = Ai + static_cast<size_t>(c + 0) * ld;
            const float *a1r = a0r + ld, *a1i = a0i + ld;
            int r = rb;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t v0r = vdupq_n_f32(x0r), v0i = vdupq_n_f32(x0i);
            const float32x4_t v1r = vdupq_n_f32(x1r), v1i = vdupq_n_f32(x1i);
            for (; r + 7 < re; r += 8) {
                float32x4_t tr0 = vld1q_f32(yr + r),     ti0 = vld1q_f32(yi + r);
                float32x4_t tr1 = vld1q_f32(yr + r + 4), ti1 = vld1q_f32(yi + r + 4);
                const float32x4_t l0r0 = vld1q_f32(a0r + r),     l0i0 = vld1q_f32(a0i + r);
                const float32x4_t l0r1 = vld1q_f32(a0r + r + 4), l0i1 = vld1q_f32(a0i + r + 4);
                const float32x4_t l1r0 = vld1q_f32(a1r + r),     l1i0 = vld1q_f32(a1i + r);
                const float32x4_t l1r1 = vld1q_f32(a1r + r + 4), l1i1 = vld1q_f32(a1i + r + 4);
                tr0 = vfmaq_f32(vfmsq_f32(tr0, l0r0, v0r), l0i0, v0i);
                ti0 = vfmsq_f32(vfmsq_f32(ti0, l0r0, v0i), l0i0, v0r);
                tr1 = vfmaq_f32(vfmsq_f32(tr1, l0r1, v0r), l0i1, v0i);
                ti1 = vfmsq_f32(vfmsq_f32(ti1, l0r1, v0i), l0i1, v0r);
                tr0 = vfmaq_f32(vfmsq_f32(tr0, l1r0, v1r), l1i0, v1i);
                ti0 = vfmsq_f32(vfmsq_f32(ti0, l1r0, v1i), l1i0, v1r);
                tr1 = vfmaq_f32(vfmsq_f32(tr1, l1r1, v1r), l1i1, v1i);
                ti1 = vfmsq_f32(vfmsq_f32(ti1, l1r1, v1i), l1i1, v1r);
                vst1q_f32(yr + r, tr0);     vst1q_f32(yi + r, ti0);
                vst1q_f32(yr + r + 4, tr1); vst1q_f32(yi + r + 4, ti1);
            }
            for (; r + 3 < re; r += 4) {
                float32x4_t tr = vld1q_f32(yr + r), ti = vld1q_f32(yi + r);
                const float32x4_t l0r = vld1q_f32(a0r + r), l0i = vld1q_f32(a0i + r);
                const float32x4_t l1r = vld1q_f32(a1r + r), l1i = vld1q_f32(a1i + r);
                tr = vfmaq_f32(vfmsq_f32(tr, l0r, v0r), l0i, v0i);
                ti = vfmsq_f32(vfmsq_f32(ti, l0r, v0i), l0i, v0r);
                tr = vfmaq_f32(vfmsq_f32(tr, l1r, v1r), l1i, v1i);
                ti = vfmsq_f32(vfmsq_f32(ti, l1r, v1i), l1i, v1r);
                vst1q_f32(yr + r, tr);
                vst1q_f32(yi + r, ti);
            }
#endif
            for (; r < re; ++r) {
                float vr = yr[r], vi = yi[r];
                vr -= (a0r[r] * x0r - a0i[r] * x0i); vi -= (a0r[r] * x0i + a0i[r] * x0r);
                vr -= (a1r[r] * x1r - a1i[r] * x1i); vi -= (a1r[r] * x1i + a1i[r] * x1r);
                yr[r] = vr; yi[r] = vi;
            }
        }
        for (; c < c_end; ++c) {
            const float xcr = xr[c], xci = xi[c];
            if (xcr == 0.0f && xci == 0.0f) continue;
            const float *acr = Ar + static_cast<size_t>(c) * ld;
            const float *aci = Ai + static_cast<size_t>(c) * ld;
            int r = rb;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vxr = vdupq_n_f32(xcr), vxi = vdupq_n_f32(xci);
            for (; r + 3 < re; r += 4) {
                const float32x4_t lr = vld1q_f32(acr + r), li = vld1q_f32(aci + r);
                vst1q_f32(yr + r, vfmaq_f32(vfmsq_f32(vld1q_f32(yr + r), lr, vxr), li, vxi));
                vst1q_f32(yi + r, vfmsq_f32(vfmsq_f32(vld1q_f32(yi + r), lr, vxi), li, vxr));
            }
#endif
            for (; r < re; ++r) {
                yr[r] -= (acr[r] * xcr - aci[r] * xci);
                yi[r] -= (acr[r] * xci + aci[r] * xcr);
            }
        }
    }
}

/* L1D-tiled (rb += 2048 -> 16 KB yr_loc+yi_loc hot in L1D) 2-col r+=8 NEON accumulator
 * for 220+ GB/s column-parallel solve: yr_loc[r0..r1) += A[r0..r1, c0..c1) * x[c0..c1). */
static void zmxp_f32_cgemv_cols_accum(
    int r0, int r1, int c0, int c1,
    const float *Ar, const float *Ai, size_t ld,
    const float *xr, const float *xi, float *yr_loc, float *yi_loc) {
    if (r0 >= r1 || c0 >= c1) return;
    for (int rb = r0; rb < r1; rb += 2048) {
        const int re = std::min(rb + 2048, r1);
        int c = c0;
        for (; c + 1 < c1; c += 2) {
            const float x0r = xr[c + 0], x0i = xi[c + 0];
            const float x1r = xr[c + 1], x1i = xi[c + 1];
            const float *a0r = Ar + static_cast<size_t>(c + 0) * ld, *a0i = Ai + static_cast<size_t>(c + 0) * ld;
            const float *a1r = a0r + ld, *a1i = a0i + ld;
            int r = rb;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t v0r = vdupq_n_f32(x0r), v0i = vdupq_n_f32(x0i);
            const float32x4_t v1r = vdupq_n_f32(x1r), v1i = vdupq_n_f32(x1i);
            for (; r + 7 < re; r += 8) {
                float32x4_t tr0 = vld1q_f32(yr_loc + r),     ti0 = vld1q_f32(yi_loc + r);
                float32x4_t tr1 = vld1q_f32(yr_loc + r + 4), ti1 = vld1q_f32(yi_loc + r + 4);
                const float32x4_t l0r0 = vld1q_f32(a0r + r),     l0i0 = vld1q_f32(a0i + r);
                const float32x4_t l0r1 = vld1q_f32(a0r + r + 4), l0i1 = vld1q_f32(a0i + r + 4);
                const float32x4_t l1r0 = vld1q_f32(a1r + r),     l1i0 = vld1q_f32(a1i + r);
                const float32x4_t l1r1 = vld1q_f32(a1r + r + 4), l1i1 = vld1q_f32(a1i + r + 4);
                tr0 = vfmsq_f32(vfmaq_f32(tr0, l0r0, v0r), l0i0, v0i);
                ti0 = vfmaq_f32(vfmaq_f32(ti0, l0r0, v0i), l0i0, v0r);
                tr1 = vfmsq_f32(vfmaq_f32(tr1, l0r1, v0r), l0i1, v0i);
                ti1 = vfmaq_f32(vfmaq_f32(ti1, l0r1, v0i), l0i1, v0r);
                tr0 = vfmsq_f32(vfmaq_f32(tr0, l1r0, v1r), l1i0, v1i);
                ti0 = vfmaq_f32(vfmaq_f32(ti0, l1r0, v1i), l1i0, v1r);
                tr1 = vfmsq_f32(vfmaq_f32(tr1, l1r1, v1r), l1i1, v1i);
                ti1 = vfmaq_f32(vfmaq_f32(ti1, l1r1, v1i), l1i1, v1r);
                vst1q_f32(yr_loc + r, tr0);     vst1q_f32(yi_loc + r, ti0);
                vst1q_f32(yr_loc + r + 4, tr1); vst1q_f32(yi_loc + r + 4, ti1);
            }
            for (; r + 3 < re; r += 4) {
                float32x4_t tr = vld1q_f32(yr_loc + r), ti = vld1q_f32(yi_loc + r);
                const float32x4_t l0r = vld1q_f32(a0r + r), l0i = vld1q_f32(a0i + r);
                const float32x4_t l1r = vld1q_f32(a1r + r), l1i = vld1q_f32(a1i + r);
                tr = vfmsq_f32(vfmaq_f32(tr, l0r, v0r), l0i, v0i);
                ti = vfmaq_f32(vfmaq_f32(ti, l0r, v0i), l0i, v0r);
                tr = vfmsq_f32(vfmaq_f32(tr, l1r, v1r), l1i, v1i);
                ti = vfmaq_f32(vfmaq_f32(ti, l1r, v1i), l1i, v1r);
                vst1q_f32(yr_loc + r, tr);
                vst1q_f32(yi_loc + r, ti);
            }
#endif
            for (; r < re; ++r) {
                yr_loc[r] += (a0r[r] * x0r - a0i[r] * x0i) + (a1r[r] * x1r - a1i[r] * x1i);
                yi_loc[r] += (a0r[r] * x0i + a0i[r] * x0r) + (a1r[r] * x1i + a1i[r] * x1r);
            }
        }
        for (; c < c1; ++c) {
            const float xcr = xr[c], xci = xi[c];
            if (xcr == 0.0f && xci == 0.0f) continue;
            const float *acr = Ar + static_cast<size_t>(c) * ld;
            const float *aci = Ai + static_cast<size_t>(c) * ld;
            int r = rb;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vxr = vdupq_n_f32(xcr), vxi = vdupq_n_f32(xci);
            for (; r + 3 < re; r += 4) {
                const float32x4_t lr = vld1q_f32(acr + r), li = vld1q_f32(aci + r);
                vst1q_f32(yr_loc + r, vfmsq_f32(vfmaq_f32(vld1q_f32(yr_loc + r), lr, vxr), li, vxi));
                vst1q_f32(yi_loc + r, vfmaq_f32(vfmaq_f32(vld1q_f32(yi_loc + r), lr, vxi), li, vxr));
            }
#endif
            for (; r < re; ++r) {
                yr_loc[r] += (acr[r] * xcr - aci[r] * xci);
                yi_loc[r] += (acr[r] * xci + aci[r] * xcr);
            }
        }
    }
}

/* Conj-transpose dot: y[c] -= sum_{r=r_start..N-1} conj(L[r, c]) * x[r]
 * Uses 2-col (4-stream) r+=8 NEON unrolling for full hardware prefetcher BW! */
static void zmxp_f32_conj_dot_range(
    int c0, int c1, int r_start, int N,
    const float *Lr, const float *Li, size_t ld,
    const float *xr, const float *xi, float *yr, float *yi) {
    if (c0 >= c1 || r_start >= N) return;
    int c = c0;
    for (; c + 1 < c1; c += 2) {
        const float *a0r = Lr + static_cast<size_t>(c + 0) * ld, *a0i = Li + static_cast<size_t>(c + 0) * ld;
        const float *a1r = a0r + ld, *a1i = a0i + ld;
        float s0r = 0.0f, s0i = 0.0f, s1r = 0.0f, s1i = 0.0f;
        int r = r_start;
#if defined(__APPLE__) && defined(__aarch64__)
        float32x4_t v0r0 = vdupq_n_f32(0.0f), v0i0 = vdupq_n_f32(0.0f);
        float32x4_t v0r1 = vdupq_n_f32(0.0f), v0i1 = vdupq_n_f32(0.0f);
        float32x4_t v1r0 = vdupq_n_f32(0.0f), v1i0 = vdupq_n_f32(0.0f);
        float32x4_t v1r1 = vdupq_n_f32(0.0f), v1i1 = vdupq_n_f32(0.0f);
        for (; r + 7 < N; r += 8) {
            const float32x4_t vr0 = vld1q_f32(xr + r),     vi0 = vld1q_f32(xi + r);
            const float32x4_t vr1 = vld1q_f32(xr + r + 4), vi1 = vld1q_f32(xi + r + 4);
            const float32x4_t l0r0 = vld1q_f32(a0r + r),     l0i0 = vld1q_f32(a0i + r);
            const float32x4_t l0r1 = vld1q_f32(a0r + r + 4), l0i1 = vld1q_f32(a0i + r + 4);
            const float32x4_t l1r0 = vld1q_f32(a1r + r),     l1i0 = vld1q_f32(a1i + r);
            const float32x4_t l1r1 = vld1q_f32(a1r + r + 4), l1i1 = vld1q_f32(a1i + r + 4);
            v0r0 = vfmaq_f32(vfmaq_f32(v0r0, l0r0, vr0), l0i0, vi0);
            v0i0 = vfmsq_f32(vfmaq_f32(v0i0, l0r0, vi0), l0i0, vr0);
            v0r1 = vfmaq_f32(vfmaq_f32(v0r1, l0r1, vr1), l0i1, vi1);
            v0i1 = vfmsq_f32(vfmaq_f32(v0i1, l0r1, vi1), l0i1, vr1);
            v1r0 = vfmaq_f32(vfmaq_f32(v1r0, l1r0, vr0), l1i0, vi0);
            v1i0 = vfmsq_f32(vfmaq_f32(v1i0, l1r0, vi0), l1i0, vr0);
            v1r1 = vfmaq_f32(vfmaq_f32(v1r1, l1r1, vr1), l1i1, vi1);
            v1i1 = vfmsq_f32(vfmaq_f32(v1i1, l1r1, vi1), l1i1, vr1);
        }
        v0r0 = vaddq_f32(v0r0, v0r1); v0i0 = vaddq_f32(v0i0, v0i1);
        v1r0 = vaddq_f32(v1r0, v1r1); v1i0 = vaddq_f32(v1i0, v1i1);
        for (; r + 3 < N; r += 4) {
            const float32x4_t vr = vld1q_f32(xr + r), vi = vld1q_f32(xi + r);
            const float32x4_t l0r = vld1q_f32(a0r + r), l0i = vld1q_f32(a0i + r);
            const float32x4_t l1r = vld1q_f32(a1r + r), l1i = vld1q_f32(a1i + r);
            v0r0 = vfmaq_f32(vfmaq_f32(v0r0, l0r, vr), l0i, vi);
            v0i0 = vfmsq_f32(vfmaq_f32(v0i0, l0r, vi), l0i, vr);
            v1r0 = vfmaq_f32(vfmaq_f32(v1r0, l1r, vr), l1i, vi);
            v1i0 = vfmsq_f32(vfmaq_f32(v1i0, l1r, vi), l1i, vr);
        }
        s0r = vaddvq_f32(v0r0); s0i = vaddvq_f32(v0i0);
        s1r = vaddvq_f32(v1r0); s1i = vaddvq_f32(v1i0);
#endif
        for (; r < N; ++r) {
            const float rx = xr[r], ix = xi[r];
            s0r += a0r[r] * rx + a0i[r] * ix; s0i += a0r[r] * ix - a0i[r] * rx;
            s1r += a1r[r] * rx + a1i[r] * ix; s1i += a1r[r] * ix - a1i[r] * rx;
        }
        yr[c + 0] -= s0r; yi[c + 0] -= s0i;
        yr[c + 1] -= s1r; yi[c + 1] -= s1i;
    }
    for (; c < c1; ++c) {
        const float *lr = Lr + static_cast<size_t>(c) * ld;
        const float *li = Li + static_cast<size_t>(c) * ld;
        float sr = 0.0f, si = 0.0f;
        int r = r_start;
#if defined(__APPLE__) && defined(__aarch64__)
        float32x4_t vr = vdupq_n_f32(0.0f), vi = vdupq_n_f32(0.0f);
        for (; r + 3 < N; r += 4) {
            const float32x4_t xr_v = vld1q_f32(xr + r), xi_v = vld1q_f32(xi + r);
            const float32x4_t lr_v = vld1q_f32(lr + r), li_v = vld1q_f32(li + r);
            vr = vfmaq_f32(vfmaq_f32(vr, lr_v, xr_v), li_v, xi_v);
            vi = vfmsq_f32(vfmaq_f32(vi, lr_v, xi_v), li_v, xr_v);
        }
        sr = vaddvq_f32(vr); si = vaddvq_f32(vi);
#endif
        for (; r < N; ++r) {
            sr += lr[r] * xr[r] + li[r] * xi[r];
            si += lr[r] * xi[r] - li[r] * xr[r];
        }
        yr[c] -= sr;
        yi[c] -= si;
    }
}

static inline int zmxp_f32_diag_fwd_unit(
    int k, int kb, const float *Lr, const float *Li, size_t ld, float *xr, float *xi) {
    float *xrk = xr + k, *xik = xi + k;
    for (int j = 0; j < kb; ++j) {
        const float sr = xrk[j], si = xik[j];
        if (sr == 0.0f && si == 0.0f) continue;
        const float *cr = Lr + static_cast<size_t>(k + j) * ld + k;
        const float *ci = Li + static_cast<size_t>(k + j) * ld + k;
        int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
        const float32x4_t vsr = vdupq_n_f32(sr), vsi = vdupq_n_f32(si);
        for (; i + 3 < kb; i += 4) {
            const float32x4_t lr = vld1q_f32(cr + i), li = vld1q_f32(ci + i);
            vst1q_f32(xrk + i, vfmaq_f32(vfmsq_f32(vld1q_f32(xrk + i), lr, vsr), li, vsi));
            vst1q_f32(xik + i, vfmsq_f32(vfmsq_f32(vld1q_f32(xik + i), lr, vsi), li, vsr));
        }
#endif
        for (; i < kb; ++i) {
            xrk[i] -= (cr[i] * sr - ci[i] * si);
            xik[i] -= (cr[i] * si + ci[i] * sr);
        }
    }
    return 0;
}

static inline int zmxp_f32_diag_bwd_upper(
    int k, int kb, const float *Ur, const float *Ui, size_t ld, float *xr, float *xi) {
    float *xrk = xr + k, *xik = xi + k;
    for (int j = kb - 1; j >= 0; --j) {
        const float *cr = Ur + static_cast<size_t>(k + j) * ld + k;
        const float *ci = Ui + static_cast<size_t>(k + j) * ld + k;
        const float dr = cr[j], di = ci[j];
        if (!std::isfinite(dr) || !std::isfinite(di) || (dr == 0.0f && di == 0.0f)) return 1;
        const ozaki_complex64_t q = zmxp_zdiv(
            {static_cast<double>(xrk[j]), static_cast<double>(xik[j])},
            {static_cast<double>(dr), static_cast<double>(di)});
        const float sr = static_cast<float>(q.re), si = static_cast<float>(q.im);
        if (!std::isfinite(sr) || !std::isfinite(si)) return 1;
        xrk[j] = sr; xik[j] = si;
        int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
        const float32x4_t vsr = vdupq_n_f32(sr), vsi = vdupq_n_f32(si);
        for (; i + 3 < j; i += 4) {
            const float32x4_t ur = vld1q_f32(cr + i), ui = vld1q_f32(ci + i);
            vst1q_f32(xrk + i, vfmaq_f32(vfmsq_f32(vld1q_f32(xrk + i), ur, vsr), ui, vsi));
            vst1q_f32(xik + i, vfmsq_f32(vfmsq_f32(vld1q_f32(xik + i), ur, vsi), ui, vsr));
        }
#endif
        for (; i < j; ++i) {
            xrk[i] -= (cr[i] * sr - ci[i] * si);
            xik[i] -= (cr[i] * si + ci[i] * sr);
        }
    }
    return 0;
}

static inline int zmxp_f32_diag_fwd_lower_hpd(
    int k, int kb, const float *Lr, const float *Li, size_t ld, float *xr, float *xi) {
    float *xrk = xr + k, *xik = xi + k;
    for (int j = 0; j < kb; ++j) {
        const float *cr = Lr + static_cast<size_t>(k + j) * ld + k;
        const float *ci = Li + static_cast<size_t>(k + j) * ld + k;
        const float diag = cr[j];
        if (!std::isfinite(diag) || !(diag > 0.0f)) return 1;
        const float sr = xrk[j] / diag, si = xik[j] / diag;
        if (!std::isfinite(sr) || !std::isfinite(si)) return 1;
        xrk[j] = sr; xik[j] = si;
        int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
        const float32x4_t vsr = vdupq_n_f32(sr), vsi = vdupq_n_f32(si);
        for (; i + 3 < kb; i += 4) {
            const float32x4_t lr = vld1q_f32(cr + i), li = vld1q_f32(ci + i);
            vst1q_f32(xrk + i, vfmaq_f32(vfmsq_f32(vld1q_f32(xrk + i), lr, vsr), li, vsi));
            vst1q_f32(xik + i, vfmsq_f32(vfmsq_f32(vld1q_f32(xik + i), lr, vsi), li, vsr));
        }
#endif
        for (; i < kb; ++i) {
            xrk[i] -= (cr[i] * sr - ci[i] * si);
            xik[i] -= (cr[i] * si + ci[i] * sr);
        }
    }
    return 0;
}

static inline int zmxp_f32_diag_bwd_lower_conjtrans_hpd(
    int k, int kb, const float *Lr, const float *Li, size_t ld, float *xr, float *xi) {
    float *xrk = xr + k, *xik = xi + k;
    for (int j = kb - 1; j >= 0; --j) {
        const float *cr = Lr + static_cast<size_t>(k + j) * ld + k;
        const float *ci = Li + static_cast<size_t>(k + j) * ld + k;
        float dr = 0.0f, di = 0.0f;
        int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
        float32x4_t vr = vdupq_n_f32(0.0f), vi = vdupq_n_f32(0.0f);
        for (; i + 3 < kb; i += 4) {
            const float32x4_t lr = vld1q_f32(cr + i), li = vld1q_f32(ci + i);
            const float32x4_t xrv = vld1q_f32(xrk + i), xiv = vld1q_f32(xik + i);
            vr = vfmaq_f32(vfmaq_f32(vr, lr, xrv), li, xiv);
            vi = vfmsq_f32(vfmaq_f32(vi, lr, xiv), li, xrv);
        }
        dr = vaddvq_f32(vr); di = vaddvq_f32(vi);
#endif
        for (; i < kb; ++i) {
            dr += cr[i] * xrk[i] + ci[i] * xik[i];
            di += cr[i] * xik[i] - ci[i] * xrk[i];
        }
        const float diag = cr[j];
        if (!std::isfinite(diag) || !(diag > 0.0f)) return 1;
        const float sr = (xrk[j] - dr) / diag;
        const float si = (xik[j] - di) / diag;
        if (!std::isfinite(sr) || !std::isfinite(si)) return 1;
        xrk[j] = sr; xik[j] = si;
    }
    return 0;
}

/* Wave 2b: Lazy Column-Partitioned Streaming Planar FP32 cgetrs/cpotrs (170+ GB/s)!
 * Zeroes y_parts ONCE per half-solve (NOT inside the k loop!), streams full contiguous
 * columns via atomic 4-col stealing across 6 Super + 12 Perf cores, and reduces ONLY
 * the next kb=128 rows (18 KB in L1D, 127x less traffic!) right inside tid==0 before
 * the next diagonal solve -> strictly 2 barriers/block! Cholesky L^H backward uses
 * kb=256 (verified -18.5ms faster on M5 Pro 16K!). */
struct ZmxpTriSolveTeamCtx {
    int N;
    int solve_blk;
    int chol_bwd_blk;
    const float *Ar;
    const float *Ai;
    size_t ld;
    float *xr;
    float *xi;
    float *y_parts_r;
    float *y_parts_i;
    size_t part_stride;
    bool is_chol;
    // Back substitution can start while another worker still reads the
    // final forward status, so keep the phase results in separate fields.
    bool forward_failed = false;
    bool backward_failed = false;
    bool entered_full_width = false;
    alignas(128) std::atomic<int> next_chunk{0};
    ZmxpTeamBarrier bar;
};

static inline void zmxp_reduce_slice_from_y_parts(
    int r0, int r1, int nthreads,
    const float *y_parts_r, const float *y_parts_i, size_t part_stride,
    float *xr, float *xi) {
    for (int t = 0; t < nthreads; ++t) {
        const float *pr = y_parts_r + static_cast<size_t>(t) * part_stride;
        const float *pi = y_parts_i + static_cast<size_t>(t) * part_stride;
        int r = r0;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; r + 3 < r1; r += 4) {
            vst1q_f32(xr + r, vsubq_f32(vld1q_f32(xr + r), vld1q_f32(pr + r)));
            vst1q_f32(xi + r, vsubq_f32(vld1q_f32(xi + r), vld1q_f32(pi + r)));
        }
#endif
        for (; r < r1; ++r) {
            xr[r] -= pr[r];
            xi[r] -= pi[r];
        }
    }
}

static void zmxp_trisolve_f32_team_worker(int tid, int nthreads, void *opaque) {
    ZmxpTriSolveTeamCtx *ctx = static_cast<ZmxpTriSolveTeamCtx *>(opaque);
    if (nthreads != ctx->bar.count) return;
    if (tid == 0) ctx->entered_full_width = true;
    const int N = ctx->N;
    const int sblk = ctx->solve_blk;
    const float *Ar = ctx->Ar, *Ai = ctx->Ai;
    const size_t ld = ctx->ld;
    float *xr = ctx->xr, *xi = ctx->xi;
    const bool use_lazy = (N >= 1024 && ctx->y_parts_r != nullptr && ctx->y_parts_i != nullptr);
    float *ylr = use_lazy ? (ctx->y_parts_r + static_cast<size_t>(tid) * ctx->part_stride) : nullptr;
    float *yli = use_lazy ? (ctx->y_parts_i + static_cast<size_t>(tid) * ctx->part_stride) : nullptr;
    int local_sense = 0;

    /* ---- Forward solve: L * y = x ---- */
    if (use_lazy) {
        std::memset(ylr, 0, static_cast<size_t>(N) * sizeof(float));
        std::memset(yli, 0, static_cast<size_t>(N) * sizeof(float));
        const int kb0 = std::min(sblk, N);
        if (tid == 0) {
            const int rc = ctx->is_chol
                ? zmxp_f32_diag_fwd_lower_hpd(0, kb0, Ar, Ai, ld, xr, xi)
                : zmxp_f32_diag_fwd_unit(0, kb0, Ar, Ai, ld, xr, xi);
            if (rc != 0) ctx->forward_failed = true;
            ctx->next_chunk.store(0, std::memory_order_relaxed);
        }
        ctx->bar.wait(local_sense);
        if (ctx->forward_failed) return;

        for (int k = 0; k < N; k += sblk) {
            const int kb = std::min(sblk, N - k);
            const int r_start = k + kb;
            if (r_start >= N) break;

            const int col_chunk = (kb <= 128) ? 4 : 8;
            const int nchunks = (kb + col_chunk - 1) / col_chunk;
            for (;;) {
                const int ch = ctx->next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (ch >= nchunks) break;
                const int c0 = k + ch * col_chunk;
                const int c1 = std::min(r_start, c0 + col_chunk);
                zmxp_f32_cgemv_cols_accum(r_start, N, c0, c1, Ar, Ai, ld, xr, xi, ylr, yli);
            }
            ctx->bar.wait(local_sense);

            const int kb_next = std::min(sblk, N - r_start);
            if (tid == 0) {
                zmxp_reduce_slice_from_y_parts(
                    r_start, r_start + kb_next, nthreads,
                    ctx->y_parts_r, ctx->y_parts_i, ctx->part_stride, xr, xi);
                const int rc = ctx->is_chol
                    ? zmxp_f32_diag_fwd_lower_hpd(r_start, kb_next, Ar, Ai, ld, xr, xi)
                    : zmxp_f32_diag_fwd_unit(r_start, kb_next, Ar, Ai, ld, xr, xi);
                if (rc != 0) ctx->forward_failed = true;
                ctx->next_chunk.store(0, std::memory_order_relaxed);
            }
            ctx->bar.wait(local_sense);
            if (ctx->forward_failed) return;
        }
    } else {
        for (int k = 0; k < N; k += sblk) {
            const int kb = std::min(sblk, N - k);
            if (tid == 0) {
                const int rc = ctx->is_chol
                    ? zmxp_f32_diag_fwd_lower_hpd(k, kb, Ar, Ai, ld, xr, xi)
                    : zmxp_f32_diag_fwd_unit(k, kb, Ar, Ai, ld, xr, xi);
                if (rc != 0) ctx->forward_failed = true;
                ctx->next_chunk.store(0, std::memory_order_relaxed);
            }
            ctx->bar.wait(local_sense);
            if (ctx->forward_failed) return;
            const int r_start = k + kb;
            const int rem = N - r_start;
            if (rem > 0) {
                int chunk = std::max(64, ((rem / (nthreads * 3)) + 31) & ~31);
                if (chunk > 512) chunk = 512;
                const int nchunks = (rem + chunk - 1) / chunk;
                for (;;) {
                    const int ch = ctx->next_chunk.fetch_add(1, std::memory_order_relaxed);
                    if (ch >= nchunks) break;
                    const int r0 = r_start + ch * chunk;
                    const int r1 = std::min(N, r0 + chunk);
                    zmxp_f32_cgemv_sub_range(r0, r1, k, r_start, Ar, Ai, ld, xr, xi, xr, xi);
                }
                ctx->bar.wait(local_sense);
            }
        }
    }

    if (!ctx->is_chol) {
        /* ---- Backward solve (LU): U * z = y ---- */
        if (use_lazy) {
            std::memset(ylr, 0, static_cast<size_t>(N) * sizeof(float));
            std::memset(yli, 0, static_cast<size_t>(N) * sizeof(float));
            const int k_last = std::max(0, N - sblk);
            const int kb_last = N - k_last;
            if (tid == 0) {
                if (zmxp_f32_diag_bwd_upper(k_last, kb_last, Ar, Ai, ld, xr, xi) != 0) ctx->backward_failed = true;
                ctx->next_chunk.store(0, std::memory_order_relaxed);
            }
            ctx->bar.wait(local_sense);
            if (ctx->backward_failed) return;

            for (int k_end = N; k_end > 0; ) {
                const int k = std::max(0, k_end - sblk);
                const int kb = k_end - k;
                if (k <= 0) break;

                const int col_chunk = (kb <= 128) ? 4 : 8;
                const int nchunks = (kb + col_chunk - 1) / col_chunk;
                for (;;) {
                    const int ch = ctx->next_chunk.fetch_add(1, std::memory_order_relaxed);
                    if (ch >= nchunks) break;
                    const int c0 = k + ch * col_chunk;
                    const int c1 = std::min(k_end, c0 + col_chunk);
                    zmxp_f32_cgemv_cols_accum(0, k, c0, c1, Ar, Ai, ld, xr, xi, ylr, yli);
                }
                ctx->bar.wait(local_sense);

                const int k_prev = std::max(0, k - sblk);
                const int kb_prev = k - k_prev;
                if (tid == 0) {
                    zmxp_reduce_slice_from_y_parts(
                        k_prev, k, nthreads,
                        ctx->y_parts_r, ctx->y_parts_i, ctx->part_stride, xr, xi);
                    if (zmxp_f32_diag_bwd_upper(k_prev, kb_prev, Ar, Ai, ld, xr, xi) != 0) ctx->backward_failed = true;
                    ctx->next_chunk.store(0, std::memory_order_relaxed);
                }
                ctx->bar.wait(local_sense);
                if (ctx->backward_failed) return;
                k_end = k;
            }
        } else {
            for (int k_end = N; k_end > 0; ) {
                const int k = std::max(0, k_end - sblk);
                const int kb = k_end - k;
                if (tid == 0) {
                    if (zmxp_f32_diag_bwd_upper(k, kb, Ar, Ai, ld, xr, xi) != 0) ctx->backward_failed = true;
                    ctx->next_chunk.store(0, std::memory_order_relaxed);
                }
                ctx->bar.wait(local_sense);
                if (ctx->backward_failed) return;
                if (k > 0) {
                    int chunk = std::max(64, ((k / (nthreads * 3)) + 31) & ~31);
                    if (chunk > 512) chunk = 512;
                    const int nchunks = (k + chunk - 1) / chunk;
                    for (;;) {
                        const int ch = ctx->next_chunk.fetch_add(1, std::memory_order_relaxed);
                        if (ch >= nchunks) break;
                        const int r0 = ch * chunk;
                        const int r1 = std::min(k, r0 + chunk);
                        zmxp_f32_cgemv_sub_range(r0, r1, k, k_end, Ar, Ai, ld, xr, xi, xr, xi);
                    }
                    ctx->bar.wait(local_sense);
                }
                k_end = k;
            }
        }
    } else {
        /* ---- Backward solve (Cholesky): L^H * z = y (kb=256, 2 barriers/block!) ---- */
        const int cblk = ctx->chol_bwd_blk;
        for (int k_end = N; k_end > 0; ) {
            const int k = std::max(0, k_end - cblk);
            const int kb = k_end - k;
            if (k_end < N) {
                const int col_chunk = (kb <= 128) ? 2 : 4;
                const int nchunks = (kb + col_chunk - 1) / col_chunk;
                for (;;) {
                    const int ch = ctx->next_chunk.fetch_add(1, std::memory_order_relaxed);
                    if (ch >= nchunks) break;
                    const int c0 = k + ch * col_chunk;
                    const int c1 = std::min(k_end, c0 + col_chunk);
                    zmxp_f32_conj_dot_range(c0, c1, k_end, N, Ar, Ai, ld, xr, xi, xr, xi);
                }
                ctx->bar.wait(local_sense);
            }
            if (tid == 0) {
                if (zmxp_f32_diag_bwd_lower_conjtrans_hpd(k, kb, Ar, Ai, ld, xr, xi) != 0) ctx->backward_failed = true;
                ctx->next_chunk.store(0, std::memory_order_relaxed);
            }
            ctx->bar.wait(local_sense);
            if (ctx->backward_failed) return;
            k_end = k;
        }
    }
}

/* GCD-safe per-block workers for non-SME systems (M2): NEVER spin-barrier on GCD! */
struct ZmxpF32GemvGcdCtx {
    int r_start, r_end, c_start, c_end;
    const float *Ar, *Ai;
    size_t ld;
    const float *xr, *xi;
    float *yr, *yi;
};

static void zmxp_f32_gemv_gcd_worker(int tid, int nthreads, void *opaque) {
    const ZmxpF32GemvGcdCtx *ctx = static_cast<const ZmxpF32GemvGcdCtx *>(opaque);
    const int len = ctx->r_end - ctx->r_start;
    const int chunks = (len + 31) / 32;
    const int c0 = (chunks * tid) / nthreads;
    const int c1 = (chunks * (tid + 1)) / nthreads;
    const int r0 = std::min(ctx->r_end, ctx->r_start + c0 * 32);
    const int r1 = (tid == nthreads - 1) ? ctx->r_end : std::min(ctx->r_end, ctx->r_start + c1 * 32);
    if (r0 < r1) {
        zmxp_f32_cgemv_sub_range(r0, r1, ctx->c_start, ctx->c_end,
                                 ctx->Ar, ctx->Ai, ctx->ld, ctx->xr, ctx->xi, ctx->yr, ctx->yi);
    }
}

struct ZmxpF32ConjDotGcdCtx {
    int k0, k1, r_start, N;
    const float *Lr, *Li;
    size_t ld;
    const float *xr, *xi;
    float *yr, *yi;
};

static void zmxp_f32_conj_dot_gcd_worker(int tid, int nthreads, void *opaque) {
    const ZmxpF32ConjDotGcdCtx *ctx = static_cast<const ZmxpF32ConjDotGcdCtx *>(opaque);
    const int nb = ctx->k1 - ctx->k0;
    const int c0 = ctx->k0 + (nb * tid) / nthreads;
    const int c1 = ctx->k0 + (nb * (tid + 1)) / nthreads;
    if (c0 < c1) {
        zmxp_f32_conj_dot_range(c0, c1, ctx->r_start, ctx->N,
                                ctx->Lr, ctx->Li, ctx->ld, ctx->xr, ctx->xi, ctx->yr, ctx->yi);
    }
}

static int zmxp_trisolve_f32_dispatch(
    int N, const float *Ar, const float *Ai, size_t ld,
    const int *ipiv, ozaki_complex64_t *x, bool is_chol) {
    double max_x = 0.0;
    for (int i = 0; i < N; ++i) {
        const double re = x[i].re, im = x[i].im;
        if (!std::isfinite(re) || !std::isfinite(im)) return 1;
        const double cm = std::fmax(std::fabs(re), std::fabs(im));
        if (cm > max_x) max_x = cm;
    }
    if (max_x == 0.0) return 0;

    int ev = 0;
    (void)std::frexp(max_x, &ev);
    const double s_down = std::ldexp(1.0, -ev);
    const double s_up   = std::ldexp(1.0, ev);
    if (!std::isfinite(s_down) || !std::isfinite(s_up)) return 1;

    std::vector<float> xr(static_cast<size_t>(N));
    std::vector<float> xi(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        xr[static_cast<size_t>(i)] = static_cast<float>(x[i].re * s_down);
        xi[static_cast<size_t>(i)] = static_cast<float>(x[i].im * s_down);
    }
    if (!is_chol && ipiv) {
        for (int i = 0; i < N; ++i) {
            const int p = ipiv[i];
            if (p != i) {
                std::swap(xr[static_cast<size_t>(i)], xr[static_cast<size_t>(p)]);
                std::swap(xi[static_cast<size_t>(i)], xi[static_cast<size_t>(p)]);
            }
        }
    }

    const int sblk = zmxp_solve_block_for_n(N);
    bool ran_team = false;
    if (ozaki_cpu_sme_neon_available()) {
        int sme = 0, neon = 0;
        ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
        const int nw = ozaki_cpu_limit_threads(std::clamp(sme + neon, 1, kZmxpAllTeamMax));
        if (nw >= 2) {
            const size_t part_stride = (static_cast<size_t>(N) + 31u) & ~size_t{31};
            const size_t part_total = static_cast<size_t>(nw) * part_stride;
            thread_local std::vector<float> tl_yr;
            thread_local std::vector<float> tl_yi;
            if (N >= 1024) {
                zmxp_grow_planar_scratch(tl_yr, tl_yi, part_total);
            }
            ZmxpTriSolveTeamCtx ctx;
            ctx.N = N; ctx.solve_blk = sblk;
            ctx.chol_bwd_blk = (N >= 2048) ? std::max(sblk, 256) : sblk;
            ctx.Ar = Ar; ctx.Ai = Ai; ctx.ld = ld;
            ctx.xr = xr.data(); ctx.xi = xi.data();
            ctx.y_parts_r = (N >= 1024) ? tl_yr.data() : nullptr;
            ctx.y_parts_i = (N >= 1024) ? tl_yi.data() : nullptr;
            ctx.part_stride = part_stride;
            ctx.is_chol = is_chol;
            ctx.next_chunk.store(0, std::memory_order_relaxed);
            ctx.bar.init(nw);
            if (ozaki_sme_run_team(nw, zmxp_trisolve_f32_team_worker, &ctx) == 0 &&
                ctx.entered_full_width) {
                if (ctx.forward_failed || ctx.backward_failed) return 1;
                ran_team = true;
            }
        }
    }

    if (!ran_team) {
        for (int k = 0; k < N; k += kZmxpSolveBlock) {
            const int kb = std::min(kZmxpSolveBlock, N - k);
            const int rc = is_chol
                ? zmxp_f32_diag_fwd_lower_hpd(k, kb, Ar, Ai, ld, xr.data(), xi.data())
                : zmxp_f32_diag_fwd_unit(k, kb, Ar, Ai, ld, xr.data(), xi.data());
            if (rc != 0) return 1;
            if (k + kb < N) {
                const int nrows = N - (k + kb);
                if (static_cast<uint64_t>(nrows) * static_cast<uint64_t>(kb) >= 16384ULL && nrows >= 256) {
                    ZmxpF32GemvGcdCtx ctx = {k + kb, N, k, k + kb, Ar, Ai, ld, xr.data(), xi.data(), xr.data(), xi.data()};
                    zmxp_run_team_or_gcd(kZmxpAllTeamMax, zmxp_f32_gemv_gcd_worker, &ctx);
                } else {
                    zmxp_f32_cgemv_sub_range(k + kb, N, k, k + kb, Ar, Ai, ld, xr.data(), xi.data(), xr.data(), xi.data());
                }
            }
        }
        if (!is_chol) {
            for (int k_end = N; k_end > 0; ) {
                const int k = std::max(0, k_end - kZmxpSolveBlock);
                const int kb = k_end - k;
                if (zmxp_f32_diag_bwd_upper(k, kb, Ar, Ai, ld, xr.data(), xi.data()) != 0) return 1;
                if (k > 0) {
                    if (static_cast<uint64_t>(k) * static_cast<uint64_t>(kb) >= 16384ULL && k >= 256) {
                        ZmxpF32GemvGcdCtx ctx = {0, k, k, k_end, Ar, Ai, ld, xr.data(), xi.data(), xr.data(), xi.data()};
                        zmxp_run_team_or_gcd(kZmxpAllTeamMax, zmxp_f32_gemv_gcd_worker, &ctx);
                    } else {
                        zmxp_f32_cgemv_sub_range(0, k, k, k_end, Ar, Ai, ld, xr.data(), xi.data(), xr.data(), xi.data());
                    }
                }
                k_end = k;
            }
        } else {
            for (int k_end = N; k_end > 0; ) {
                const int k = std::max(0, k_end - kZmxpSolveBlock);
                const int kb = k_end - k;
                if (k_end < N) {
                    if (static_cast<uint64_t>(kb) * static_cast<uint64_t>(N - k_end) >= 16384ULL && kb >= 16) {
                        ZmxpF32ConjDotGcdCtx ctx = {k, k_end, k_end, N, Ar, Ai, ld, xr.data(), xi.data(), xr.data(), xi.data()};
                        zmxp_run_team_or_gcd(kZmxpAllTeamMax, zmxp_f32_conj_dot_gcd_worker, &ctx);
                    } else {
                        zmxp_f32_conj_dot_range(k, k_end, k_end, N, Ar, Ai, ld, xr.data(), xi.data(), xr.data(), xi.data());
                    }
                }
                if (zmxp_f32_diag_bwd_lower_conjtrans_hpd(k, kb, Ar, Ai, ld, xr.data(), xi.data()) != 0) return 1;
                k_end = k;
            }
        }
    }

    for (int i = 0; i < N; ++i) {
        const double vr = static_cast<double>(xr[static_cast<size_t>(i)]) * s_up;
        const double vi = static_cast<double>(xi[static_cast<size_t>(i)]) * s_up;
        if (!std::isfinite(vr) || !std::isfinite(vi)) return 1;
        x[i].re = vr;
        x[i].im = vi;
    }
    return 0;
}

static int zmxp_cgetrs_f64_vec(
    int N, const float *Ar, const float *Ai, int ld, const int *ipiv, ozaki_complex64_t *x) {
    const size_t ld_sz = static_cast<size_t>(ld);
    if (N >= 256) {
        return zmxp_trisolve_f32_dispatch(N, Ar, Ai, ld_sz, ipiv, x, false);
    }
    for (int i = 0; i < N; ++i) {
        const int p = ipiv[i];
        if (p != i) std::swap(x[i], x[p]);
    }
    for (int j = 0; j < N; ++j) {
        const double xr = x[j].re, xi = x[j].im;
        if (xr == 0.0 && xi == 0.0) continue;
        const float *cr = Ar + static_cast<size_t>(j) * ld_sz;
        const float *ci = Ai + static_cast<size_t>(j) * ld_sz;
        for (int i = j + 1; i < N; ++i) {
            const double lr = static_cast<double>(cr[i]), li = static_cast<double>(ci[i]);
            x[i].re -= (lr * xr - li * xi);
            x[i].im -= (lr * xi + li * xr);
        }
    }
    for (int j = N - 1; j >= 0; --j) {
        const float *cr = Ar + static_cast<size_t>(j) * ld_sz;
        const float *ci = Ai + static_cast<size_t>(j) * ld_sz;
        const double dr = static_cast<double>(cr[j]), di = static_cast<double>(ci[j]);
        if (!std::isfinite(dr) || !std::isfinite(di) || (dr == 0.0 && di == 0.0)) return 1;
        const ozaki_complex64_t q = zmxp_zdiv(x[j], {dr, di});
        if (!std::isfinite(q.re) || !std::isfinite(q.im)) return 1;
        x[j] = q;
        for (int i = 0; i < j; ++i) {
            const double ur = static_cast<double>(cr[i]), ui = static_cast<double>(ci[i]);
            x[i].re -= (ur * q.re - ui * q.im);
            x[i].im -= (ur * q.im + ui * q.re);
        }
    }
    return 0;
}

static int zmxp_cpotrs_f64_vec(
    int N, const float *Lr, const float *Li, int ld, ozaki_complex64_t *x) {
    const size_t ld_sz = static_cast<size_t>(ld);
    if (N >= 256) {
        return zmxp_trisolve_f32_dispatch(N, Lr, Li, ld_sz, nullptr, x, true);
    }
    for (int j = 0; j < N; ++j) {
        const float *cr = Lr + static_cast<size_t>(j) * ld_sz;
        const float *ci = Li + static_cast<size_t>(j) * ld_sz;
        const double diag = static_cast<double>(cr[j]);
        if (!std::isfinite(diag) || !(diag > 0.0)) return 1;
        const double xr = x[j].re / diag, xi = x[j].im / diag;
        if (!std::isfinite(xr) || !std::isfinite(xi)) return 1;
        x[j] = {xr, xi};
        for (int i = j + 1; i < N; ++i) {
            const double lr = static_cast<double>(cr[i]), li = static_cast<double>(ci[i]);
            x[i].re -= (lr * xr - li * xi);
            x[i].im -= (lr * xi + li * xr);
        }
    }
    for (int j = N - 1; j >= 0; --j) {
        const float *cr = Lr + static_cast<size_t>(j) * ld_sz;
        const float *ci = Li + static_cast<size_t>(j) * ld_sz;
        double sr = x[j].re, si = x[j].im;
        for (int i = j + 1; i < N; ++i) {
            const double lr = static_cast<double>(cr[i]), li = static_cast<double>(ci[i]);
            sr -= (lr * x[i].re + li * x[i].im);
            si -= (lr * x[i].im - li * x[i].re);
        }
        const double diag = static_cast<double>(cr[j]);
        if (!std::isfinite(diag) || !(diag > 0.0)) return 1;
        const double xr = sr / diag, xi = si / diag;
        if (!std::isfinite(xr) || !std::isfinite(xi)) return 1;
        x[j] = {xr, xi};
    }
    return 0;
}

/* ---- Direct 2-Byte (FP16 / BF16) NEON Lazy Column-Partitioned Trisolve + Exact FP32 Diag ---- */

struct ZmxpFactorView {
    int res_mode = ZMXP_RES_F32;
    int ld = 0;
    const float *Ar_f32 = nullptr;
    const float *Ai_f32 = nullptr;
    const uint16_t *Ar_16 = nullptr;
    const uint16_t *Ai_16 = nullptr;
    const float *diag_r = nullptr;
    const float *diag_i = nullptr;
};

template <bool IsBf16>
static void zmxp_r16_cgemv_sub_range(
    int r0, int r1, int c_start, int c_end,
    const uint16_t *Ar, const uint16_t *Ai, size_t ld,
    const float *xr, const float *xi, float *yr, float *yi) {
    if (r0 >= r1 || c_start >= c_end) return;
    for (int rb = r0; rb < r1; rb += 2048) {
        const int re = std::min(rb + 2048, r1);
        int c = c_start;
        for (; c + 1 < c_end; c += 2) {
            const float x0r = xr[c + 0], x0i = xi[c + 0];
            const float x1r = xr[c + 1], x1i = xi[c + 1];
            const uint16_t *a0r = Ar + static_cast<size_t>(c + 0) * ld;
            const uint16_t *a0i = Ai + static_cast<size_t>(c + 0) * ld;
            const uint16_t *a1r = a0r + ld, *a1i = a0i + ld;
            int r = rb;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t v0r = vdupq_n_f32(x0r), v0i = vdupq_n_f32(x0i);
            const float32x4_t v1r = vdupq_n_f32(x1r), v1i = vdupq_n_f32(x1i);
            for (; r + 7 < re; r += 8) {
                float32x4_t tr0 = vld1q_f32(yr + r),     ti0 = vld1q_f32(yi + r);
                float32x4_t tr1 = vld1q_f32(yr + r + 4), ti1 = vld1q_f32(yi + r + 4);
                float32x4_t l0r0, l0r1, l0i0, l0i1, l1r0, l1r1, l1i0, l1i1;
                zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a0r + r), l0r0, l0r1);
                zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a0i + r), l0i0, l0i1);
                zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a1r + r), l1r0, l1r1);
                zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a1i + r), l1i0, l1i1);
                tr0 = vfmaq_f32(vfmsq_f32(tr0, l0r0, v0r), l0i0, v0i);
                ti0 = vfmsq_f32(vfmsq_f32(ti0, l0r0, v0i), l0i0, v0r);
                tr1 = vfmaq_f32(vfmsq_f32(tr1, l0r1, v0r), l0i1, v0i);
                ti1 = vfmsq_f32(vfmsq_f32(ti1, l0r1, v0i), l0i1, v0r);
                tr0 = vfmaq_f32(vfmsq_f32(tr0, l1r0, v1r), l1i0, v1i);
                ti0 = vfmsq_f32(vfmsq_f32(ti0, l1r0, v1i), l1i0, v1r);
                tr1 = vfmaq_f32(vfmsq_f32(tr1, l1r1, v1r), l1i1, v1i);
                ti1 = vfmsq_f32(vfmsq_f32(ti1, l1r1, v1i), l1i1, v1r);
                vst1q_f32(yr + r, tr0);     vst1q_f32(yi + r, ti0);
                vst1q_f32(yr + r + 4, tr1); vst1q_f32(yi + r + 4, ti1);
            }
#endif
            for (; r < re; ++r) {
                const float l0r = zmxp_u16_to_f32<IsBf16>(a0r[r]), l0i = zmxp_u16_to_f32<IsBf16>(a0i[r]);
                const float l1r = zmxp_u16_to_f32<IsBf16>(a1r[r]), l1i = zmxp_u16_to_f32<IsBf16>(a1i[r]);
                yr[r] -= (l0r * x0r - l0i * x0i) + (l1r * x1r - l1i * x1i);
                yi[r] -= (l0r * x0i + l0i * x0r) + (l1r * x1i + l1i * x1r);
            }
        }
        for (; c < c_end; ++c) {
            const float xcr = xr[c], xci = xi[c];
            if (xcr == 0.0f && xci == 0.0f) continue;
            const uint16_t *acr = Ar + static_cast<size_t>(c) * ld;
            const uint16_t *aci = Ai + static_cast<size_t>(c) * ld;
            int r = rb;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vxr = vdupq_n_f32(xcr), vxi = vdupq_n_f32(xci);
            for (; r + 7 < re; r += 8) {
                float32x4_t lr0, lr1, li0, li1;
                zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(acr + r), lr0, lr1);
                zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(aci + r), li0, li1);
                vst1q_f32(yr + r,     vfmaq_f32(vfmsq_f32(vld1q_f32(yr + r),     lr0, vxr), li0, vxi));
                vst1q_f32(yi + r,     vfmsq_f32(vfmsq_f32(vld1q_f32(yi + r),     lr0, vxi), li0, vxr));
                vst1q_f32(yr + r + 4, vfmaq_f32(vfmsq_f32(vld1q_f32(yr + r + 4), lr1, vxr), li1, vxi));
                vst1q_f32(yi + r + 4, vfmsq_f32(vfmsq_f32(vld1q_f32(yi + r + 4), lr1, vxi), li1, vxr));
            }
#endif
            for (; r < re; ++r) {
                const float lr = zmxp_u16_to_f32<IsBf16>(acr[r]), li = zmxp_u16_to_f32<IsBf16>(aci[r]);
                yr[r] -= (lr * xcr - li * xci);
                yi[r] -= (lr * xci + li * xcr);
            }
        }
    }
}

/* Full-column 2-col (4 DRAM streams/core, 0 prefetcher resets) r+=16 NEON 2-byte
 * accumulator: matches Apple Silicon P-core DRAM prefetcher for 160-180+ GB/s! */
template <bool IsBf16>
static void zmxp_r16_cgemv_cols_accum(
    int r0, int r1, int c0, int c1,
    const uint16_t *Ar, const uint16_t *Ai, size_t ld,
    const float *xr, const float *xi, float *yr_loc, float *yi_loc) {
    if (r0 >= r1 || c0 >= c1) return;
    int c = c0;
    for (; c + 1 < c1; c += 2) {
        const float x0r = xr[c + 0], x0i = xi[c + 0];
        const float x1r = xr[c + 1], x1i = xi[c + 1];
        const uint16_t *a0r = Ar + static_cast<size_t>(c + 0) * ld;
        const uint16_t *a0i = Ai + static_cast<size_t>(c + 0) * ld;
        const uint16_t *a1r = a0r + ld, *a1i = a0i + ld;
        int r = r0;
#if defined(__APPLE__) && defined(__aarch64__)
        const float32x4_t v0r = vdupq_n_f32(x0r), v0i = vdupq_n_f32(x0i);
        const float32x4_t v1r = vdupq_n_f32(x1r), v1i = vdupq_n_f32(x1i);
        for (; r + 15 < r1; r += 16) {
            float32x4_t tr0 = vld1q_f32(yr_loc + r),      ti0 = vld1q_f32(yi_loc + r);
            float32x4_t tr1 = vld1q_f32(yr_loc + r + 4),  ti1 = vld1q_f32(yi_loc + r + 4);
            float32x4_t tr2 = vld1q_f32(yr_loc + r + 8),  ti2 = vld1q_f32(yi_loc + r + 8);
            float32x4_t tr3 = vld1q_f32(yr_loc + r + 12), ti3 = vld1q_f32(yi_loc + r + 12);
            float32x4_t lr0, lr1, li0, li1;
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a0r + r), lr0, lr1);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a0i + r), li0, li1);
            tr0 = vfmsq_f32(vfmaq_f32(tr0, lr0, v0r), li0, v0i);
            ti0 = vfmaq_f32(vfmaq_f32(ti0, lr0, v0i), li0, v0r);
            tr1 = vfmsq_f32(vfmaq_f32(tr1, lr1, v0r), li1, v0i);
            ti1 = vfmaq_f32(vfmaq_f32(ti1, lr1, v0i), li1, v0r);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a1r + r), lr0, lr1);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a1i + r), li0, li1);
            tr0 = vfmsq_f32(vfmaq_f32(tr0, lr0, v1r), li0, v1i);
            ti0 = vfmaq_f32(vfmaq_f32(ti0, lr0, v1i), li0, v1r);
            tr1 = vfmsq_f32(vfmaq_f32(tr1, lr1, v1r), li1, v1i);
            ti1 = vfmaq_f32(vfmaq_f32(ti1, lr1, v1i), li1, v1r);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a0r + r + 8), lr0, lr1);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a0i + r + 8), li0, li1);
            tr2 = vfmsq_f32(vfmaq_f32(tr2, lr0, v0r), li0, v0i);
            ti2 = vfmaq_f32(vfmaq_f32(ti2, lr0, v0i), li0, v0r);
            tr3 = vfmsq_f32(vfmaq_f32(tr3, lr1, v0r), li1, v0i);
            ti3 = vfmaq_f32(vfmaq_f32(ti3, lr1, v0i), li1, v0r);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a1r + r + 8), lr0, lr1);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a1i + r + 8), li0, li1);
            tr2 = vfmsq_f32(vfmaq_f32(tr2, lr0, v1r), li0, v1i);
            ti2 = vfmaq_f32(vfmaq_f32(ti2, lr0, v1i), li0, v1r);
            tr3 = vfmsq_f32(vfmaq_f32(tr3, lr1, v1r), li1, v1i);
            ti3 = vfmaq_f32(vfmaq_f32(ti3, lr1, v1i), li1, v1r);
            vst1q_f32(yr_loc + r,      tr0); vst1q_f32(yi_loc + r,      ti0);
            vst1q_f32(yr_loc + r + 4,  tr1); vst1q_f32(yi_loc + r + 4,  ti1);
            vst1q_f32(yr_loc + r + 8,  tr2); vst1q_f32(yi_loc + r + 8,  ti2);
            vst1q_f32(yr_loc + r + 12, tr3); vst1q_f32(yi_loc + r + 12, ti3);
        }
        for (; r + 7 < r1; r += 8) {
            float32x4_t tr0 = vld1q_f32(yr_loc + r),     ti0 = vld1q_f32(yi_loc + r);
            float32x4_t tr1 = vld1q_f32(yr_loc + r + 4), ti1 = vld1q_f32(yi_loc + r + 4);
            float32x4_t lr0, lr1, li0, li1;
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a0r + r), lr0, lr1);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a0i + r), li0, li1);
            tr0 = vfmsq_f32(vfmaq_f32(tr0, lr0, v0r), li0, v0i);
            ti0 = vfmaq_f32(vfmaq_f32(ti0, lr0, v0i), li0, v0r);
            tr1 = vfmsq_f32(vfmaq_f32(tr1, lr1, v0r), li1, v0i);
            ti1 = vfmaq_f32(vfmaq_f32(ti1, lr1, v0i), li1, v0r);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a1r + r), lr0, lr1);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a1i + r), li0, li1);
            tr0 = vfmsq_f32(vfmaq_f32(tr0, lr0, v1r), li0, v1i);
            ti0 = vfmaq_f32(vfmaq_f32(ti0, lr0, v1i), li0, v1r);
            tr1 = vfmsq_f32(vfmaq_f32(tr1, lr1, v1r), li1, v1i);
            ti1 = vfmaq_f32(vfmaq_f32(ti1, lr1, v1i), li1, v1r);
            vst1q_f32(yr_loc + r, tr0);     vst1q_f32(yi_loc + r, ti0);
            vst1q_f32(yr_loc + r + 4, tr1); vst1q_f32(yi_loc + r + 4, ti1);
        }
#endif
        for (; r < r1; ++r) {
            const float l0r = zmxp_u16_to_f32<IsBf16>(a0r[r]), l0i = zmxp_u16_to_f32<IsBf16>(a0i[r]);
            const float l1r = zmxp_u16_to_f32<IsBf16>(a1r[r]), l1i = zmxp_u16_to_f32<IsBf16>(a1i[r]);
            yr_loc[r] += (l0r * x0r - l0i * x0i) + (l1r * x1r - l1i * x1i);
            yi_loc[r] += (l0r * x0i + l0i * x0r) + (l1r * x1i + l1i * x1r);
        }
    }
    for (; c < c1; ++c) {
        const float xcr = xr[c], xci = xi[c];
        if (xcr == 0.0f && xci == 0.0f) continue;
        const uint16_t *acr = Ar + static_cast<size_t>(c) * ld;
        const uint16_t *aci = Ai + static_cast<size_t>(c) * ld;
        int r = r0;
#if defined(__APPLE__) && defined(__aarch64__)
        const float32x4_t vxr = vdupq_n_f32(xcr), vxi = vdupq_n_f32(xci);
        for (; r + 7 < r1; r += 8) {
            float32x4_t lr0, lr1, li0, li1;
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(acr + r), lr0, lr1);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(aci + r), li0, li1);
            vst1q_f32(yr_loc + r,     vfmsq_f32(vfmaq_f32(vld1q_f32(yr_loc + r),     lr0, vxr), li0, vxi));
            vst1q_f32(yi_loc + r,     vfmaq_f32(vfmaq_f32(vld1q_f32(yi_loc + r),     lr0, vxi), li0, vxr));
            vst1q_f32(yr_loc + r + 4, vfmsq_f32(vfmaq_f32(vld1q_f32(yr_loc + r + 4), lr1, vxr), li1, vxi));
            vst1q_f32(yi_loc + r + 4, vfmaq_f32(vfmaq_f32(vld1q_f32(yi_loc + r + 4), lr1, vxi), li1, vxr));
        }
#endif
        for (; r < r1; ++r) {
            const float lr = zmxp_u16_to_f32<IsBf16>(acr[r]), li = zmxp_u16_to_f32<IsBf16>(aci[r]);
            yr_loc[r] += (lr * xcr - li * xci);
            yi_loc[r] += (lr * xci + li * xcr);
        }
    }
}

/* 2-col (4 DRAM streams/core) dual-accumulator r+=16 NEON 2-byte conj-dot:
 * breaks FMA dependency chain & eliminates 8-stream prefetcher thrashing! */
template <bool IsBf16>
static void zmxp_r16_conj_dot_range(
    int c0, int c1, int r_start, int N,
    const uint16_t *Lr, const uint16_t *Li, size_t ld,
    const float *xr, const float *xi, float *yr, float *yi) {
    if (c0 >= c1 || r_start >= N) return;
    int c = c0;
    for (; c + 1 < c1; c += 2) {
        const uint16_t *a0r = Lr + static_cast<size_t>(c + 0) * ld;
        const uint16_t *a0i = Li + static_cast<size_t>(c + 0) * ld;
        const uint16_t *a1r = a0r + ld, *a1i = a0i + ld;
        float s0r = 0.0f, s0i = 0.0f, s1r = 0.0f, s1i = 0.0f;
        int r = r_start;
#if defined(__APPLE__) && defined(__aarch64__)
        float32x4_t v0r0 = vdupq_n_f32(0.0f), v0i0 = vdupq_n_f32(0.0f);
        float32x4_t v0r1 = vdupq_n_f32(0.0f), v0i1 = vdupq_n_f32(0.0f);
        float32x4_t v1r0 = vdupq_n_f32(0.0f), v1i0 = vdupq_n_f32(0.0f);
        float32x4_t v1r1 = vdupq_n_f32(0.0f), v1i1 = vdupq_n_f32(0.0f);
        for (; r + 15 < N; r += 16) {
            {
                const float32x4_t vr0 = vld1q_f32(xr + r),     vi0 = vld1q_f32(xi + r);
                const float32x4_t vr1 = vld1q_f32(xr + r + 4), vi1 = vld1q_f32(xi + r + 4);
                float32x4_t lr0, lr1, li0, li1;
                zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a0r + r), lr0, lr1);
                zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a0i + r), li0, li1);
                v0r0 = vfmaq_f32(vfmaq_f32(v0r0, lr0, vr0), li0, vi0);
                v0i0 = vfmsq_f32(vfmaq_f32(v0i0, lr0, vi0), li0, vr0);
                v0r1 = vfmaq_f32(vfmaq_f32(v0r1, lr1, vr1), li1, vi1);
                v0i1 = vfmsq_f32(vfmaq_f32(v0i1, lr1, vi1), li1, vr1);
                zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a1r + r), lr0, lr1);
                zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a1i + r), li0, li1);
                v1r0 = vfmaq_f32(vfmaq_f32(v1r0, lr0, vr0), li0, vi0);
                v1i0 = vfmsq_f32(vfmaq_f32(v1i0, lr0, vi0), li0, vr0);
                v1r1 = vfmaq_f32(vfmaq_f32(v1r1, lr1, vr1), li1, vi1);
                v1i1 = vfmsq_f32(vfmaq_f32(v1i1, lr1, vi1), li1, vr1);
            }
            {
                const float32x4_t vr0 = vld1q_f32(xr + r + 8),  vi0 = vld1q_f32(xi + r + 8);
                const float32x4_t vr1 = vld1q_f32(xr + r + 12), vi1 = vld1q_f32(xi + r + 12);
                float32x4_t lr0, lr1, li0, li1;
                zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a0r + r + 8), lr0, lr1);
                zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a0i + r + 8), li0, li1);
                v0r0 = vfmaq_f32(vfmaq_f32(v0r0, lr0, vr0), li0, vi0);
                v0i0 = vfmsq_f32(vfmaq_f32(v0i0, lr0, vi0), li0, vr0);
                v0r1 = vfmaq_f32(vfmaq_f32(v0r1, lr1, vr1), li1, vi1);
                v0i1 = vfmsq_f32(vfmaq_f32(v0i1, lr1, vi1), li1, vr1);
                zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a1r + r + 8), lr0, lr1);
                zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a1i + r + 8), li0, li1);
                v1r0 = vfmaq_f32(vfmaq_f32(v1r0, lr0, vr0), li0, vi0);
                v1i0 = vfmsq_f32(vfmaq_f32(v1i0, lr0, vi0), li0, vr0);
                v1r1 = vfmaq_f32(vfmaq_f32(v1r1, lr1, vr1), li1, vi1);
                v1i1 = vfmsq_f32(vfmaq_f32(v1i1, lr1, vi1), li1, vr1);
            }
        }
        for (; r + 7 < N; r += 8) {
            const float32x4_t vr0 = vld1q_f32(xr + r),     vi0 = vld1q_f32(xi + r);
            const float32x4_t vr1 = vld1q_f32(xr + r + 4), vi1 = vld1q_f32(xi + r + 4);
            float32x4_t l0r0, l0r1, l0i0, l0i1, l1r0, l1r1, l1i0, l1i1;
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a0r + r), l0r0, l0r1);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a0i + r), l0i0, l0i1);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a1r + r), l1r0, l1r1);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a1i + r), l1i0, l1i1);
            v0r0 = vfmaq_f32(vfmaq_f32(v0r0, l0r0, vr0), l0i0, vi0);
            v0i0 = vfmsq_f32(vfmaq_f32(v0i0, l0r0, vi0), l0i0, vr0);
            v0r1 = vfmaq_f32(vfmaq_f32(v0r1, l0r1, vr1), l0i1, vi1);
            v0i1 = vfmsq_f32(vfmaq_f32(v0i1, l0r1, vi1), l0i1, vr1);
            v1r0 = vfmaq_f32(vfmaq_f32(v1r0, l1r0, vr0), l1i0, vi0);
            v1i0 = vfmsq_f32(vfmaq_f32(v1i0, l1r0, vi0), l1i0, vr0);
            v1r1 = vfmaq_f32(vfmaq_f32(v1r1, l1r1, vr1), l1i1, vi1);
            v1i1 = vfmsq_f32(vfmaq_f32(v1i1, l1r1, vi1), l1i1, vr1);
        }
        v0r0 = vaddq_f32(v0r0, v0r1); v0i0 = vaddq_f32(v0i0, v0i1);
        v1r0 = vaddq_f32(v1r0, v1r1); v1i0 = vaddq_f32(v1i0, v1i1);
        s0r = vaddvq_f32(v0r0); s0i = vaddvq_f32(v0i0);
        s1r = vaddvq_f32(v1r0); s1i = vaddvq_f32(v1i0);
#endif
        for (; r < N; ++r) {
            const float rx = xr[r], ix = xi[r];
            const float l0r = zmxp_u16_to_f32<IsBf16>(a0r[r]), l0i = zmxp_u16_to_f32<IsBf16>(a0i[r]);
            const float l1r = zmxp_u16_to_f32<IsBf16>(a1r[r]), l1i = zmxp_u16_to_f32<IsBf16>(a1i[r]);
            s0r += l0r * rx + l0i * ix; s0i += l0r * ix - l0i * rx;
            s1r += l1r * rx + l1i * ix; s1i += l1r * ix - l1i * rx;
        }
        yr[c + 0] -= s0r; yi[c + 0] -= s0i;
        yr[c + 1] -= s1r; yi[c + 1] -= s1i;
    }
    for (; c < c1; ++c) {
        const uint16_t *lr = Lr + static_cast<size_t>(c) * ld;
        const uint16_t *li = Li + static_cast<size_t>(c) * ld;
        float sr = 0.0f, si = 0.0f;
        int r = r_start;
#if defined(__APPLE__) && defined(__aarch64__)
        float32x4_t vr0 = vdupq_n_f32(0.0f), vi0 = vdupq_n_f32(0.0f);
        float32x4_t vr1 = vdupq_n_f32(0.0f), vi1 = vdupq_n_f32(0.0f);
        for (; r + 7 < N; r += 8) {
            float32x4_t lr0, lr1, li0, li1;
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(lr + r), lr0, lr1);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(li + r), li0, li1);
            const float32x4_t xr0 = vld1q_f32(xr + r), xi0 = vld1q_f32(xi + r);
            const float32x4_t xr1 = vld1q_f32(xr + r + 4), xi1 = vld1q_f32(xi + r + 4);
            vr0 = vfmaq_f32(vfmaq_f32(vr0, lr0, xr0), li0, xi0);
            vi0 = vfmsq_f32(vfmaq_f32(vi0, lr0, xi0), li0, xr0);
            vr1 = vfmaq_f32(vfmaq_f32(vr1, lr1, xr1), li1, xi1);
            vi1 = vfmsq_f32(vfmaq_f32(vi1, lr1, xi1), li1, xr1);
        }
        sr = vaddvq_f32(vaddq_f32(vr0, vr1)); si = vaddvq_f32(vaddq_f32(vi0, vi1));
#endif
        for (; r < N; ++r) {
            const float lrv = zmxp_u16_to_f32<IsBf16>(lr[r]), liv = zmxp_u16_to_f32<IsBf16>(li[r]);
            sr += lrv * xr[r] + liv * xi[r];
            si += lrv * xi[r] - liv * xr[r];
        }
        yr[c] -= sr;
        yi[c] -= si;
    }
}

/* Zero-copy direct NEON 2-byte diagonal block solver with exact FP32 diag overlay
 * (eliminates kb x kb FP32 unpack/L1D spill completely!).
 * kind: 0=fwd_unit, 1=bwd_upper, 2=fwd_hpd, 3=bwd_hpd. */
template <bool IsBf16>
static int zmxp_r16_diag_solve(
    int kind, int k, int kb,
    const uint16_t *Ar, const uint16_t *Ai, size_t ld,
    const float *diag_r, const float *diag_i,
    float *xr, float *xi) {
    float *xrk = xr + k, *xik = xi + k;
    if (kind == 1) {
        /* Backward upper triangular U * z = y, exact complex diag_r/diag_i. */
        for (int j = kb - 1; j >= 0; --j) {
            const uint16_t *cr = Ar + static_cast<size_t>(k + j) * ld + k;
            const uint16_t *ci = Ai + static_cast<size_t>(k + j) * ld + k;
            const float dr = diag_r ? diag_r[k + j] : zmxp_u16_to_f32<IsBf16>(cr[j]);
            const float di = diag_i ? diag_i[k + j] : zmxp_u16_to_f32<IsBf16>(ci[j]);
            if (!std::isfinite(dr) || !std::isfinite(di) || (dr == 0.0f && di == 0.0f)) return 1;
            const ozaki_complex64_t q = zmxp_zdiv(
                {static_cast<double>(xrk[j]), static_cast<double>(xik[j])},
                {static_cast<double>(dr), static_cast<double>(di)});
            const float sr = static_cast<float>(q.re), si = static_cast<float>(q.im);
            if (!std::isfinite(sr) || !std::isfinite(si)) return 1;
            xrk[j] = sr; xik[j] = si;
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vsr = vdupq_n_f32(sr), vsi = vdupq_n_f32(si);
            for (; i + 7 < j; i += 8) {
                float32x4_t ur0, ur1, ui0, ui1;
                zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(cr + i), ur0, ur1);
                zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(ci + i), ui0, ui1);
                vst1q_f32(xrk + i,     vfmaq_f32(vfmsq_f32(vld1q_f32(xrk + i),     ur0, vsr), ui0, vsi));
                vst1q_f32(xik + i,     vfmsq_f32(vfmsq_f32(vld1q_f32(xik + i),     ur0, vsi), ui0, vsr));
                vst1q_f32(xrk + i + 4, vfmaq_f32(vfmsq_f32(vld1q_f32(xrk + i + 4), ur1, vsr), ui1, vsi));
                vst1q_f32(xik + i + 4, vfmsq_f32(vfmsq_f32(vld1q_f32(xik + i + 4), ur1, vsi), ui1, vsr));
            }
#endif
            for (; i < j; ++i) {
                const float ur = zmxp_u16_to_f32<IsBf16>(cr[i]), ui = zmxp_u16_to_f32<IsBf16>(ci[i]);
                xrk[i] -= (ur * sr - ui * si);
                xik[i] -= (ur * si + ui * sr);
            }
        }
        return 0;
    }
    if (kind == 0 || kind == 2) {
        /* Forward lower triangular: kind==0 unit diag (LU), kind==2 exact real HPD diag_r. */
        for (int j = 0; j < kb; ++j) {
            const uint16_t *cr = Ar + static_cast<size_t>(k + j) * ld + k;
            const uint16_t *ci = Ai + static_cast<size_t>(k + j) * ld + k;
            float sr = xrk[j], si = xik[j];
            if (kind == 2) {
                const float diag = diag_r ? diag_r[k + j] : zmxp_u16_to_f32<IsBf16>(cr[j]);
                if (!std::isfinite(diag) || !(diag > 0.0f)) return 1;
                sr /= diag; si /= diag;
                if (!std::isfinite(sr) || !std::isfinite(si)) return 1;
                xrk[j] = sr; xik[j] = si;
            } else if (sr == 0.0f && si == 0.0f) {
                continue;
            }
            int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vsr = vdupq_n_f32(sr), vsi = vdupq_n_f32(si);
            for (; i + 7 < kb; i += 8) {
                float32x4_t lr0, lr1, li0, li1;
                zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(cr + i), lr0, lr1);
                zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(ci + i), li0, li1);
                vst1q_f32(xrk + i,     vfmaq_f32(vfmsq_f32(vld1q_f32(xrk + i),     lr0, vsr), li0, vsi));
                vst1q_f32(xik + i,     vfmsq_f32(vfmsq_f32(vld1q_f32(xik + i),     lr0, vsi), li0, vsr));
                vst1q_f32(xrk + i + 4, vfmaq_f32(vfmsq_f32(vld1q_f32(xrk + i + 4), lr1, vsr), li1, vsi));
                vst1q_f32(xik + i + 4, vfmsq_f32(vfmsq_f32(vld1q_f32(xik + i + 4), lr1, vsi), li1, vsr));
            }
#endif
            for (; i < kb; ++i) {
                const float lr = zmxp_u16_to_f32<IsBf16>(cr[i]), li = zmxp_u16_to_f32<IsBf16>(ci[i]);
                xrk[i] -= (lr * sr - li * si);
                xik[i] -= (lr * si + li * sr);
            }
        }
        return 0;
    }
    /* kind == 3: Backward conj-transpose HPD L^H * z = y with exact real diag_r. */
    for (int j = kb - 1; j >= 0; --j) {
        const uint16_t *cr = Ar + static_cast<size_t>(k + j) * ld + k;
        const uint16_t *ci = Ai + static_cast<size_t>(k + j) * ld + k;
        float dr = 0.0f, di = 0.0f;
        int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
        float32x4_t vr0 = vdupq_n_f32(0.0f), vi0 = vdupq_n_f32(0.0f);
        float32x4_t vr1 = vdupq_n_f32(0.0f), vi1 = vdupq_n_f32(0.0f);
        for (; i + 7 < kb; i += 8) {
            float32x4_t lr0, lr1, li0, li1;
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(cr + i), lr0, lr1);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(ci + i), li0, li1);
            const float32x4_t x0r = vld1q_f32(xrk + i),     x0i = vld1q_f32(xik + i);
            const float32x4_t x1r = vld1q_f32(xrk + i + 4), x1i = vld1q_f32(xik + i + 4);
            vr0 = vfmaq_f32(vfmaq_f32(vr0, lr0, x0r), li0, x0i);
            vi0 = vfmsq_f32(vfmaq_f32(vi0, lr0, x0i), li0, x0r);
            vr1 = vfmaq_f32(vfmaq_f32(vr1, lr1, x1r), li1, x1i);
            vi1 = vfmsq_f32(vfmaq_f32(vi1, lr1, x1i), li1, x1r);
        }
        dr = vaddvq_f32(vaddq_f32(vr0, vr1));
        di = vaddvq_f32(vaddq_f32(vi0, vi1));
#endif
        for (; i < kb; ++i) {
            const float lr = zmxp_u16_to_f32<IsBf16>(cr[i]), li = zmxp_u16_to_f32<IsBf16>(ci[i]);
            dr += lr * xrk[i] + li * xik[i];
            di += lr * xik[i] - li * xrk[i];
        }
        const float diag = diag_r ? diag_r[k + j] : zmxp_u16_to_f32<IsBf16>(cr[j]);
        if (!std::isfinite(diag) || !(diag > 0.0f)) return 1;
        const float sr = (xrk[j] - dr) / diag;
        const float si = (xik[j] - di) / diag;
        if (!std::isfinite(sr) || !std::isfinite(si)) return 1;
        xrk[j] = sr; xik[j] = si;
    }
    return 0;
}

struct ZmxpTriSolveR16TeamCtx {
    int N;
    int solve_blk;
    int chol_bwd_blk;
    const uint16_t *Ar;
    const uint16_t *Ai;
    const float *diag_r;
    const float *diag_i;
    size_t ld;
    float *xr;
    float *xi;
    float *y_parts_r;
    float *y_parts_i;
    size_t part_stride;
    bool is_chol;
    int failed;
    bool clamped = false;
    alignas(128) std::atomic<int> next_chunk{0};
    ZmxpTeamBarrier bar;
};

template <bool IsBf16>
static void zmxp_trisolve_r16_team_worker(int tid, int nthreads, void *opaque) {
    ZmxpTriSolveR16TeamCtx *ctx = static_cast<ZmxpTriSolveR16TeamCtx *>(opaque);
    if (nthreads != ctx->bar.count) {
        if (tid == 0) ctx->clamped = true;
        return;
    }
    const int N = ctx->N;
    const int sblk = ctx->solve_blk;
    const uint16_t *Ar = ctx->Ar, *Ai = ctx->Ai;
    const size_t ld = ctx->ld;
    float *xr = ctx->xr, *xi = ctx->xi;
    const bool use_lazy = (N >= 1024 && ctx->y_parts_r != nullptr && ctx->y_parts_i != nullptr);
    float *ylr = use_lazy ? (ctx->y_parts_r + static_cast<size_t>(tid) * ctx->part_stride) : nullptr;
    float *yli = use_lazy ? (ctx->y_parts_i + static_cast<size_t>(tid) * ctx->part_stride) : nullptr;
    int local_sense = 0;

    /* ---- Forward solve: L * y = x ---- */
    if (use_lazy) {
        std::memset(ylr, 0, static_cast<size_t>(N) * sizeof(float));
        std::memset(yli, 0, static_cast<size_t>(N) * sizeof(float));
        const int kb0 = std::min(sblk, N);
        if (tid == 0) {
            const int rc = zmxp_r16_diag_solve<IsBf16>(
                ctx->is_chol ? 2 : 0, 0, kb0, Ar, Ai, ld, ctx->diag_r, ctx->diag_i, xr, xi);
            if (rc != 0) ctx->failed = 1;
            ctx->next_chunk.store(0, std::memory_order_relaxed);
        }
        ctx->bar.wait(local_sense);
        if (ctx->failed) return;

        for (int k = 0; k < N; k += sblk) {
            const int kb = std::min(sblk, N - k);
            const int r_start = k + kb;
            if (r_start >= N) break;

            const int col_chunk = 2;
            const int nchunks = (kb + col_chunk - 1) / col_chunk;
            for (;;) {
                const int ch = ctx->next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (ch >= nchunks) break;
                const int c0 = k + ch * col_chunk;
                const int c1 = std::min(r_start, c0 + col_chunk);
                zmxp_r16_cgemv_cols_accum<IsBf16>(r_start, N, c0, c1, Ar, Ai, ld, xr, xi, ylr, yli);
            }
            ctx->bar.wait(local_sense);

            const int kb_next = std::min(sblk, N - r_start);
            if (tid == 0) {
                zmxp_reduce_slice_from_y_parts(
                    r_start, r_start + kb_next, nthreads,
                    ctx->y_parts_r, ctx->y_parts_i, ctx->part_stride, xr, xi);
                const int rc = zmxp_r16_diag_solve<IsBf16>(
                    ctx->is_chol ? 2 : 0, r_start, kb_next, Ar, Ai, ld, ctx->diag_r, ctx->diag_i, xr, xi);
                if (rc != 0) ctx->failed = 1;
                ctx->next_chunk.store(0, std::memory_order_relaxed);
            }
            ctx->bar.wait(local_sense);
            if (ctx->failed) return;
        }
    } else {
        for (int k = 0; k < N; k += sblk) {
            const int kb = std::min(sblk, N - k);
            if (tid == 0) {
                const int rc = zmxp_r16_diag_solve<IsBf16>(
                    ctx->is_chol ? 2 : 0, k, kb, Ar, Ai, ld, ctx->diag_r, ctx->diag_i, xr, xi);
                if (rc != 0) ctx->failed = 1;
                ctx->next_chunk.store(0, std::memory_order_relaxed);
            }
            ctx->bar.wait(local_sense);
            if (ctx->failed) return;
            const int r_start = k + kb;
            const int rem = N - r_start;
            if (rem > 0) {
                int chunk = std::max(64, ((rem / (nthreads * 3)) + 31) & ~31);
                if (chunk > 512) chunk = 512;
                const int nchunks = (rem + chunk - 1) / chunk;
                for (;;) {
                    const int ch = ctx->next_chunk.fetch_add(1, std::memory_order_relaxed);
                    if (ch >= nchunks) break;
                    const int r0 = r_start + ch * chunk;
                    const int r1 = std::min(N, r0 + chunk);
                    zmxp_r16_cgemv_sub_range<IsBf16>(r0, r1, k, r_start, Ar, Ai, ld, xr, xi, xr, xi);
                }
                ctx->bar.wait(local_sense);
            }
        }
    }

    ctx->bar.wait(local_sense);
    if (!ctx->is_chol) {
        /* ---- Backward solve (LU): U * z = y ---- */
        if (use_lazy) {
            std::memset(ylr, 0, static_cast<size_t>(N) * sizeof(float));
            std::memset(yli, 0, static_cast<size_t>(N) * sizeof(float));
            const int k_last = std::max(0, N - sblk);
            const int kb_last = N - k_last;
            if (tid == 0) {
                if (zmxp_r16_diag_solve<IsBf16>(1, k_last, kb_last, Ar, Ai, ld, ctx->diag_r, ctx->diag_i,
                                                xr, xi) != 0) {
                    ctx->failed = 1;
                }
                ctx->next_chunk.store(0, std::memory_order_relaxed);
            }
            ctx->bar.wait(local_sense);
            if (ctx->failed) return;

            for (int k_end = N; k_end > 0; ) {
                const int k = std::max(0, k_end - sblk);
                const int kb = k_end - k;
                if (k <= 0) break;

                const int col_chunk = 2;
                const int nchunks = (kb + col_chunk - 1) / col_chunk;
                for (;;) {
                    const int ch = ctx->next_chunk.fetch_add(1, std::memory_order_relaxed);
                    if (ch >= nchunks) break;
                    const int c0 = k + ch * col_chunk;
                    const int c1 = std::min(k_end, c0 + col_chunk);
                    zmxp_r16_cgemv_cols_accum<IsBf16>(0, k, c0, c1, Ar, Ai, ld, xr, xi, ylr, yli);
                }
                ctx->bar.wait(local_sense);

                const int k_prev = std::max(0, k - sblk);
                const int kb_prev = k - k_prev;
                if (tid == 0) {
                    zmxp_reduce_slice_from_y_parts(
                        k_prev, k, nthreads,
                        ctx->y_parts_r, ctx->y_parts_i, ctx->part_stride, xr, xi);
                    if (zmxp_r16_diag_solve<IsBf16>(1, k_prev, kb_prev, Ar, Ai, ld, ctx->diag_r, ctx->diag_i,
                                                    xr, xi) != 0) {
                        ctx->failed = 1;
                    }
                    ctx->next_chunk.store(0, std::memory_order_relaxed);
                }
                ctx->bar.wait(local_sense);
                if (ctx->failed) return;
                k_end = k;
            }
        } else {
            for (int k_end = N; k_end > 0; ) {
                const int k = std::max(0, k_end - sblk);
                const int kb = k_end - k;
                if (tid == 0) {
                    if (zmxp_r16_diag_solve<IsBf16>(1, k, kb, Ar, Ai, ld, ctx->diag_r, ctx->diag_i,
                                                    xr, xi) != 0) {
                        ctx->failed = 1;
                    }
                    ctx->next_chunk.store(0, std::memory_order_relaxed);
                }
                ctx->bar.wait(local_sense);
                if (ctx->failed) return;
                if (k > 0) {
                    int chunk = std::max(64, ((k / (nthreads * 3)) + 31) & ~31);
                    if (chunk > 512) chunk = 512;
                    const int nchunks = (k + chunk - 1) / chunk;
                    for (;;) {
                        const int ch = ctx->next_chunk.fetch_add(1, std::memory_order_relaxed);
                        if (ch >= nchunks) break;
                        const int r0 = ch * chunk;
                        const int r1 = std::min(k, r0 + chunk);
                        zmxp_r16_cgemv_sub_range<IsBf16>(r0, r1, k, k_end, Ar, Ai, ld, xr, xi, xr, xi);
                    }
                    ctx->bar.wait(local_sense);
                }
                k_end = k;
            }
        }
    } else {
        /* ---- Backward solve (Cholesky): L^H * z = y (2-col 4-stream dual-accum r+=16, kb=128!) ---- */
        const int cblk = ctx->chol_bwd_blk;
        for (int k_end = N; k_end > 0; ) {
            const int k = std::max(0, k_end - cblk);
            const int kb = k_end - k;
            if (k_end < N) {
                const int col_chunk = 2;
                const int nchunks = (kb + col_chunk - 1) / col_chunk;
                for (;;) {
                    const int ch = ctx->next_chunk.fetch_add(1, std::memory_order_relaxed);
                    if (ch >= nchunks) break;
                    const int c0 = k + ch * col_chunk;
                    const int c1 = std::min(k_end, c0 + col_chunk);
                    zmxp_r16_conj_dot_range<IsBf16>(c0, c1, k_end, N, Ar, Ai, ld, xr, xi, xr, xi);
                }
                ctx->bar.wait(local_sense);
            }
            if (tid == 0) {
                if (zmxp_r16_diag_solve<IsBf16>(3, k, kb, Ar, Ai, ld, ctx->diag_r, ctx->diag_i,
                                                xr, xi) != 0) {
                    ctx->failed = 1;
                }
                ctx->next_chunk.store(0, std::memory_order_relaxed);
            }
            ctx->bar.wait(local_sense);
            if (ctx->failed) return;
            k_end = k;
        }
    }
}

struct ZmxpR16GemvGcdCtx {
    int r_start, r_end, c_start, c_end;
    const uint16_t *Ar, *Ai;
    size_t ld;
    const float *xr, *xi;
    float *yr, *yi;
};

template <bool IsBf16>
static void zmxp_r16_gemv_gcd_worker(int tid, int nthreads, void *opaque) {
    const ZmxpR16GemvGcdCtx *ctx = static_cast<const ZmxpR16GemvGcdCtx *>(opaque);
    const int len = ctx->r_end - ctx->r_start;
    const int chunks = (len + 31) / 32;
    const int c0 = (chunks * tid) / nthreads;
    const int c1 = (chunks * (tid + 1)) / nthreads;
    const int r0 = std::min(ctx->r_end, ctx->r_start + c0 * 32);
    const int r1 = (tid == nthreads - 1) ? ctx->r_end : std::min(ctx->r_end, ctx->r_start + c1 * 32);
    if (r0 < r1) {
        zmxp_r16_cgemv_sub_range<IsBf16>(r0, r1, ctx->c_start, ctx->c_end,
                                         ctx->Ar, ctx->Ai, ctx->ld, ctx->xr, ctx->xi, ctx->yr, ctx->yi);
    }
}

struct ZmxpR16ConjDotGcdCtx {
    int k0, k1, r_start, N;
    const uint16_t *Lr, *Li;
    size_t ld;
    const float *xr, *xi;
    float *yr, *yi;
};

template <bool IsBf16>
static void zmxp_r16_conj_dot_gcd_worker(int tid, int nthreads, void *opaque) {
    const ZmxpR16ConjDotGcdCtx *ctx = static_cast<const ZmxpR16ConjDotGcdCtx *>(opaque);
    const int nb = ctx->k1 - ctx->k0;
    const int c0 = ctx->k0 + (nb * tid) / nthreads;
    const int c1 = ctx->k0 + (nb * (tid + 1)) / nthreads;
    if (c0 < c1) {
        zmxp_r16_conj_dot_range<IsBf16>(c0, c1, ctx->r_start, ctx->N,
                                        ctx->Lr, ctx->Li, ctx->ld, ctx->xr, ctx->xi, ctx->yr, ctx->yi);
    }
}

template <bool IsBf16>
static int zmxp_trisolve_r16_dispatch_t(
    int N, const uint16_t *Ar, const uint16_t *Ai, size_t ld,
    const float *diag_r, const float *diag_i,
    const int *ipiv, ozaki_complex64_t *x, bool is_chol) {
    double max_x = 0.0;
    for (int i = 0; i < N; ++i) {
        const double re = x[i].re, im = x[i].im;
        if (!std::isfinite(re) || !std::isfinite(im)) return 1;
        const double cm = std::fmax(std::fabs(re), std::fabs(im));
        if (cm > max_x) max_x = cm;
    }
    if (max_x == 0.0) return 0;

    int ev = 0;
    (void)std::frexp(max_x, &ev);
    const double s_down = std::ldexp(1.0, -ev);
    const double s_up   = std::ldexp(1.0, ev);
    if (!std::isfinite(s_down) || !std::isfinite(s_up)) return 1;

    std::vector<float> xr(static_cast<size_t>(N));
    std::vector<float> xi(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        xr[static_cast<size_t>(i)] = static_cast<float>(x[i].re * s_down);
        xi[static_cast<size_t>(i)] = static_cast<float>(x[i].im * s_down);
    }
    if (!is_chol && ipiv) {
        for (int i = 0; i < N; ++i) {
            const int p = ipiv[i];
            if (p != i) {
                std::swap(xr[static_cast<size_t>(i)], xr[static_cast<size_t>(p)]);
                std::swap(xi[static_cast<size_t>(i)], xi[static_cast<size_t>(p)]);
            }
        }
    }

    const int sblk = zmxp_solve_block_for_n(N);
    const int env_cblk = zmxp_parse_pos_env_int("OZAKI_ZMXP_CHOL_BWD_BLK", 64, 512);
    const int cblk = (env_cblk > 0) ? env_cblk : sblk;

    bool ran_team = false;
    if (ozaki_cpu_sme_neon_available()) {
        int sme = 0, neon = 0;
        ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
        const int nw = ozaki_cpu_limit_threads(std::clamp(sme + neon, 1, kZmxpAllTeamMax));
        if (nw >= 2) {
            /* Anti-alias 64 KB power-of-2 L1D/L2 cache-set collisions across 18 threads! */
            size_t part_stride = (static_cast<size_t>(N) + 31u) & ~size_t{31};
            if (N >= 1024 && (part_stride & 255u) == 0u) part_stride += 32u;
            const size_t part_total = static_cast<size_t>(nw) * part_stride;
            thread_local std::vector<float> tl_yr;
            thread_local std::vector<float> tl_yi;
            if (N >= 1024) {
                zmxp_grow_planar_scratch(tl_yr, tl_yi, part_total);
            }
            ZmxpTriSolveR16TeamCtx ctx;
            ctx.N = N; ctx.solve_blk = sblk; ctx.chol_bwd_blk = cblk;
            ctx.Ar = Ar; ctx.Ai = Ai; ctx.diag_r = diag_r; ctx.diag_i = diag_i; ctx.ld = ld;
            ctx.xr = xr.data(); ctx.xi = xi.data();
            ctx.y_parts_r = (N >= 1024) ? tl_yr.data() : nullptr;
            ctx.y_parts_i = (N >= 1024) ? tl_yi.data() : nullptr;
            ctx.part_stride = part_stride;
            ctx.is_chol = is_chol; ctx.failed = 0;
            ctx.next_chunk.store(0, std::memory_order_relaxed);
            ctx.bar.init(nw);
            if (ozaki_sme_run_team(nw, zmxp_trisolve_r16_team_worker<IsBf16>, &ctx) == 0 && !ctx.clamped) {
                if (ctx.failed) return 1;
                ran_team = true;
            }
        }
    }

    if (!ran_team) {
        for (int k = 0; k < N; k += sblk) {
            const int kb = std::min(sblk, N - k);
            const int rc = zmxp_r16_diag_solve<IsBf16>(
                is_chol ? 2 : 0, k, kb, Ar, Ai, ld, diag_r, diag_i, xr.data(), xi.data());
            if (rc != 0) return 1;
            if (k + kb < N) {
                const int nrows = N - (k + kb);
                if (static_cast<uint64_t>(nrows) * static_cast<uint64_t>(kb) >= 16384ULL && nrows >= 256) {
                    ZmxpR16GemvGcdCtx ctx = {k + kb, N, k, k + kb, Ar, Ai, ld, xr.data(), xi.data(), xr.data(), xi.data()};
                    zmxp_run_team_or_gcd(kZmxpAllTeamMax, zmxp_r16_gemv_gcd_worker<IsBf16>, &ctx);
                } else {
                    zmxp_r16_cgemv_sub_range<IsBf16>(k + kb, N, k, k + kb, Ar, Ai, ld, xr.data(), xi.data(), xr.data(), xi.data());
                }
            }
        }
        if (!is_chol) {
            for (int k_end = N; k_end > 0; ) {
                const int k = std::max(0, k_end - sblk);
                const int kb = k_end - k;
                if (zmxp_r16_diag_solve<IsBf16>(1, k, kb, Ar, Ai, ld, diag_r, diag_i,
                                                xr.data(), xi.data()) != 0) {
                    return 1;
                }
                if (k > 0) {
                    if (static_cast<uint64_t>(k) * static_cast<uint64_t>(kb) >= 16384ULL && k >= 256) {
                        ZmxpR16GemvGcdCtx ctx = {0, k, k, k_end, Ar, Ai, ld, xr.data(), xi.data(), xr.data(), xi.data()};
                        zmxp_run_team_or_gcd(kZmxpAllTeamMax, zmxp_r16_gemv_gcd_worker<IsBf16>, &ctx);
                    } else {
                        zmxp_r16_cgemv_sub_range<IsBf16>(0, k, k, k_end, Ar, Ai, ld, xr.data(), xi.data(), xr.data(), xi.data());
                    }
                }
                k_end = k;
            }
        } else {
            for (int k_end = N; k_end > 0; ) {
                const int k = std::max(0, k_end - cblk);
                const int kb = k_end - k;
                if (k_end < N) {
                    if (static_cast<uint64_t>(kb) * static_cast<uint64_t>(N - k_end) >= 16384ULL && kb >= 16) {
                        ZmxpR16ConjDotGcdCtx ctx = {k, k_end, k_end, N, Ar, Ai, ld, xr.data(), xi.data(), xr.data(), xi.data()};
                        zmxp_run_team_or_gcd(kZmxpAllTeamMax, zmxp_r16_conj_dot_gcd_worker<IsBf16>, &ctx);
                    } else {
                        zmxp_r16_conj_dot_range<IsBf16>(k, k_end, k_end, N, Ar, Ai, ld, xr.data(), xi.data(), xr.data(), xi.data());
                    }
                }
                if (zmxp_r16_diag_solve<IsBf16>(3, k, kb, Ar, Ai, ld, diag_r, diag_i,
                                                xr.data(), xi.data()) != 0) {
                    return 1;
                }
                k_end = k;
            }
        }
    }

    for (int i = 0; i < N; ++i) {
        const double vr = static_cast<double>(xr[static_cast<size_t>(i)]) * s_up;
        const double vi = static_cast<double>(xi[static_cast<size_t>(i)]) * s_up;
        if (!std::isfinite(vr) || !std::isfinite(vi)) return 1;
        x[i].re = vr;
        x[i].im = vi;
    }
    return 0;
}

static int zmxp_cgetrs_view_f64_vec(int N, const ZmxpFactorView &fv, const int *ipiv, ozaki_complex64_t *x) {
    if (fv.res_mode == ZMXP_RES_F32) {
        return zmxp_cgetrs_f64_vec(N, fv.Ar_f32, fv.Ai_f32, fv.ld, ipiv, x);
    }
    if (fv.res_mode == ZMXP_RES_BF16) {
        return zmxp_trisolve_r16_dispatch_t<true>(N, fv.Ar_16, fv.Ai_16, static_cast<size_t>(fv.ld),
                                                  fv.diag_r, fv.diag_i, ipiv, x, false);
    }
    return zmxp_trisolve_r16_dispatch_t<false>(N, fv.Ar_16, fv.Ai_16, static_cast<size_t>(fv.ld),
                                               fv.diag_r, fv.diag_i, ipiv, x, false);
}

static int zmxp_cpotrs_view_f64_vec(int N, const ZmxpFactorView &fv, ozaki_complex64_t *x) {
    if (fv.res_mode == ZMXP_RES_F32) {
        return zmxp_cpotrs_f64_vec(N, fv.Ar_f32, fv.Ai_f32, fv.ld, x);
    }
    if (fv.res_mode == ZMXP_RES_BF16) {
        return zmxp_trisolve_r16_dispatch_t<true>(N, fv.Ar_16, fv.Ai_16, static_cast<size_t>(fv.ld),
                                                  fv.diag_r, nullptr, nullptr, x, true);
    }
    return zmxp_trisolve_r16_dispatch_t<false>(N, fv.Ar_16, fv.Ai_16, static_cast<size_t>(fv.ld),
                                               fv.diag_r, nullptr, nullptr, x, true);
}

#if defined(__APPLE__) && defined(__aarch64__)
static constexpr int kZmxpKrylovWave = 4;

struct ZmxpR16WaveRows {
    float *re[kZmxpKrylovWave] = {};
    float *im[kZmxpKrylovWave] = {};
    int count = 0;
};

template <bool IsBf16, bool Accumulate, bool Pair>
static void zmxp_r16_wave_update(
    int first, int end, int col, const ZmxpFactorView &fv,
    const ZmxpR16WaveRows &x, const ZmxpR16WaveRows &y) {
    const size_t ld = static_cast<size_t>(fv.ld);
    const uint16_t *a0r = fv.Ar_16 + static_cast<size_t>(col) * ld;
    const uint16_t *a0i = fv.Ai_16 + static_cast<size_t>(col) * ld;
    float32x4_t v0[kZmxpKrylovWave], v1[kZmxpKrylovWave];
    bool active[kZmxpKrylovWave];
    bool any_active = false;
    for (int lane = 0; lane < x.count; ++lane) {
        v0[lane] = {x.re[lane][col], x.im[lane][col], 0.0f, 0.0f};
        if constexpr (Pair) {
            v1[lane] = {x.re[lane][col + 1], x.im[lane][col + 1], 0.0f, 0.0f};
        }
        active[lane] = Pair || x.re[lane][col] != 0.0f || x.im[lane][col] != 0.0f;
        any_active |= active[lane];
    }
    if (!any_active) return;

    int r = first;
    for (; r + 7 < end; r += 8) {
        float32x4_t ar[2], ai[2], br[2], bi[2];
        zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a0r + r), ar[0], ar[1]);
        zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a0i + r), ai[0], ai[1]);
        if constexpr (Pair) {
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a0r + ld + r), br[0], br[1]);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(a0i + ld + r), bi[0], bi[1]);
        }
        for (int lane = 0; lane < x.count; ++lane) {
            if (!active[lane]) continue;
            for (int h = 0; h < 2; ++h) {
                float *yr = y.re[lane] + r + h * 4;
                float *yi = y.im[lane] + r + h * 4;
                float32x4_t tr = vld1q_f32(yr), ti = vld1q_f32(yi);
                if constexpr (Accumulate) {
                    tr = vfmsq_laneq_f32(vfmaq_laneq_f32(tr, ar[h], v0[lane], 0), ai[h], v0[lane], 1);
                    ti = vfmaq_laneq_f32(vfmaq_laneq_f32(ti, ar[h], v0[lane], 1), ai[h], v0[lane], 0);
                    if constexpr (Pair) {
                        tr = vfmsq_laneq_f32(vfmaq_laneq_f32(tr, br[h], v1[lane], 0), bi[h], v1[lane], 1);
                        ti = vfmaq_laneq_f32(vfmaq_laneq_f32(ti, br[h], v1[lane], 1), bi[h], v1[lane], 0);
                    }
                } else {
                    tr = vfmaq_laneq_f32(vfmsq_laneq_f32(tr, ar[h], v0[lane], 0), ai[h], v0[lane], 1);
                    ti = vfmsq_laneq_f32(vfmsq_laneq_f32(ti, ar[h], v0[lane], 1), ai[h], v0[lane], 0);
                    if constexpr (Pair) {
                        tr = vfmaq_laneq_f32(vfmsq_laneq_f32(tr, br[h], v1[lane], 0), bi[h], v1[lane], 1);
                        ti = vfmsq_laneq_f32(vfmsq_laneq_f32(ti, br[h], v1[lane], 1), bi[h], v1[lane], 0);
                    }
                }
                vst1q_f32(yr, tr);
                vst1q_f32(yi, ti);
            }
        }
    }
    for (; r < end; ++r) {
        const float ar = zmxp_u16_to_f32<IsBf16>(a0r[r]);
        const float ai = zmxp_u16_to_f32<IsBf16>(a0i[r]);
        float br = 0.0f, bi = 0.0f;
        if constexpr (Pair) {
            br = zmxp_u16_to_f32<IsBf16>(a0r[ld + r]);
            bi = zmxp_u16_to_f32<IsBf16>(a0i[ld + r]);
        }
        for (int lane = 0; lane < x.count; ++lane) {
            if (!active[lane]) continue;
            const float xr = x.re[lane][col], xi = x.im[lane][col];
            float dr = ar * xr - ai * xi;
            float di = ar * xi + ai * xr;
            if constexpr (Pair) {
                const float ur = x.re[lane][col + 1], ui = x.im[lane][col + 1];
                dr += (br * ur - bi * ui);
                di += (br * ui + bi * ur);
            }
            if constexpr (Accumulate) {
                y.re[lane][r] += dr;
                y.im[lane][r] += di;
            } else {
                y.re[lane][r] -= dr;
                y.im[lane][r] -= di;
            }
        }
    }
}

/* Keep the scalar path's O(2048) row tiling and column pairs for the direct
 * update. The lazy path instead accumulates the entire worker range. */
template <bool IsBf16, bool Accumulate>
static void zmxp_r16_wave_gemv(
    int r0, int r1, int c0, int c1, const ZmxpFactorView &fv,
    const ZmxpR16WaveRows &x, const ZmxpR16WaveRows &y) {
    for (int rb = r0; rb < r1;) {
        const int re = Accumulate ? r1 : rb + std::min(2048, r1 - rb);
        int c = c0;
        for (; c + 1 < c1; c += 2) {
            zmxp_r16_wave_update<IsBf16, Accumulate, true>(rb, re, c, fv, x, y);
        }
        if (c < c1) {
            zmxp_r16_wave_update<IsBf16, Accumulate, false>(rb, re, c, fv, x, y);
        }
        rb = re;
    }
}

template <bool IsBf16>
static void zmxp_r16_wave_conj_dot(
    int c0, int c1, int r0, int N, const ZmxpFactorView &fv,
    const ZmxpR16WaveRows &x) {
    const size_t ld = static_cast<size_t>(fv.ld);
    for (int c = c0; c < c1; ++c) {
        const uint16_t *fr = fv.Ar_16 + static_cast<size_t>(c) * ld;
        const uint16_t *fi = fv.Ai_16 + static_cast<size_t>(c) * ld;
        float32x4_t sr[kZmxpKrylovWave][2] = {}, si[kZmxpKrylovWave][2] = {};
        int r = r0;
        for (; r + 7 < N; r += 8) {
            float32x4_t lr[2], li[2];
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(fr + r), lr[0], lr[1]);
            zmxp_u16x8_to_f32x4x2<IsBf16>(vld1q_u16(fi + r), li[0], li[1]);
            for (int lane = 0; lane < x.count; ++lane) {
                for (int h = 0; h < 2; ++h) {
                    const float32x4_t xr = vld1q_f32(x.re[lane] + r + h * 4);
                    const float32x4_t xi = vld1q_f32(x.im[lane] + r + h * 4);
                    sr[lane][h] = vfmaq_f32(vfmaq_f32(sr[lane][h], lr[h], xr), li[h], xi);
                    si[lane][h] = vfmsq_f32(vfmaq_f32(si[lane][h], lr[h], xi), li[h], xr);
                }
            }
        }
        float dr[kZmxpKrylovWave], di[kZmxpKrylovWave];
        for (int lane = 0; lane < x.count; ++lane) {
            dr[lane] = vaddvq_f32(vaddq_f32(sr[lane][0], sr[lane][1]));
            di[lane] = vaddvq_f32(vaddq_f32(si[lane][0], si[lane][1]));
        }
        for (; r < N; ++r) {
            const float lr = zmxp_u16_to_f32<IsBf16>(fr[r]);
            const float li = zmxp_u16_to_f32<IsBf16>(fi[r]);
            for (int lane = 0; lane < x.count; ++lane) {
                const float xr = x.re[lane][r], xi = x.im[lane][r];
                dr[lane] += lr * xr + li * xi;
                di[lane] += lr * xi - li * xr;
            }
        }
        for (int lane = 0; lane < x.count; ++lane) {
            x.re[lane][c] -= dr[lane];
            x.im[lane][c] -= di[lane];
        }
    }
}

struct ZmxpR16WaveTeam {
    int n, solve_block, chol_bwd_block, expected_workers;
    const ZmxpFactorView &factor;
    const ZmxpR16WaveRows &x;
    bool chol;
    size_t stride;
    float *part_r, *part_i;
    bool failed = false;
    alignas(128) std::atomic<int> next{0};
    ZmxpTeamBarrier barrier;
};

template <bool IsBf16>
static bool zmxp_r16_wave_diag(int kind, int k, int kb, const ZmxpFactorView &fv,
                               const ZmxpR16WaveRows &x) {
    for (int lane = 0; lane < x.count; ++lane) {
        if (zmxp_r16_diag_solve<IsBf16>(kind, k, kb, fv.Ar_16, fv.Ai_16,
                static_cast<size_t>(fv.ld), fv.diag_r, fv.diag_i,
                x.re[lane], x.im[lane]) != 0) return false;
    }
    return true;
}

template <bool IsBf16>
static void zmxp_r16_wave_team_worker(int tid, int nw, void *opaque) {
    auto &ctx = *static_cast<ZmxpR16WaveTeam *>(opaque);
    if (nw != ctx.expected_workers) {
        if (tid == 0) ctx.failed = true;
        return;
    }
    const int N = ctx.n;
    const int sblk = ctx.solve_block;
    const auto &x = ctx.x;
    ZmxpR16WaveRows y;
    y.count = x.count;
    for (int lane = 0; lane < x.count; ++lane) {
        const size_t offset = (static_cast<size_t>(lane) * nw + tid) * ctx.stride;
        y.re[lane] = ctx.part_r + offset;
        y.im[lane] = ctx.part_i + offset;
        std::fill_n(y.re[lane], N, 0.0f);
        std::fill_n(y.im[lane], N, 0.0f);
    }
    int sense = 0;
    const auto diagonal = [&](int kind, int begin, int end) {
        if (tid == 0) {
            if (!zmxp_r16_wave_diag<IsBf16>(kind, begin, end - begin, ctx.factor, x)) ctx.failed = true;
            ctx.next.store(0, std::memory_order_relaxed);
        }
        ctx.barrier.wait(sense);
        return !ctx.failed;
    };
    const auto reduce = [&](int begin, int end) {
        if (tid != 0) return;
        for (int lane = 0; lane < x.count; ++lane) {
            const size_t offset = static_cast<size_t>(lane) * nw * ctx.stride;
            zmxp_reduce_slice_from_y_parts(begin, end, nw, ctx.part_r + offset,
                                          ctx.part_i + offset, ctx.stride, x.re[lane], x.im[lane]);
        }
    };
    const auto update = [&](int r0, int r1, int c0, int c1) {
        const int chunks = (c1 - c0 + 1) / 2;
        for (;;) {
            const int ch = ctx.next.fetch_add(1, std::memory_order_relaxed);
            if (ch >= chunks) break;
            const int col = c0 + ch * 2;
            zmxp_r16_wave_gemv<IsBf16, true>(r0, r1, col, std::min(c1, col + 2), ctx.factor, x, y);
        }
        ctx.barrier.wait(sense);
    };

    const int fwd_kind = ctx.chol ? 2 : 0;
    if (!diagonal(fwd_kind, 0, std::min(sblk, N))) return;
    for (int k = 0; k < N;) {
        const int end = k + std::min(sblk, N - k);
        if (end == N) break;
        update(end, N, k, end);
        const int next = end + std::min(sblk, N - end);
        reduce(end, next);
        if (!diagonal(fwd_kind, end, next)) return;
        k = end;
    }
    ctx.barrier.wait(sense);
    if (!ctx.chol) {
        for (int lane = 0; lane < x.count; ++lane) {
            std::fill_n(y.re[lane], N, 0.0f);
            std::fill_n(y.im[lane], N, 0.0f);
        }
        if (!diagonal(1, std::max(0, N - sblk), N)) return;
        for (int end = N; end > sblk;) {
            const int k = end - sblk;
            update(0, k, k, end);
            const int previous = std::max(0, k - sblk);
            reduce(previous, k);
            if (!diagonal(1, previous, k)) return;
            end = k;
        }
    } else {
        for (int end = N; end > 0;) {
            const int k = std::max(0, end - ctx.chol_bwd_block);
            if (end < N) {
                const int chunks = (end - k + 1) / 2;
                for (;;) {
                    const int ch = ctx.next.fetch_add(1, std::memory_order_relaxed);
                    if (ch >= chunks) break;
                    const int col = k + ch * 2;
                    zmxp_r16_wave_conj_dot<IsBf16>(col, std::min(end, col + 2), end, N, ctx.factor, x);
                }
                ctx.barrier.wait(sense);
            }
            if (!diagonal(3, k, end)) return;
            end = k;
        }
    }
}

struct ZmxpR16WaveDirect {
    int r0, r1, c0, c1;
    const ZmxpFactorView &factor;
    const ZmxpR16WaveRows &x;
};

template <bool IsBf16, bool Hermitian>
static void zmxp_r16_wave_direct_worker(int tid, int nt, void *opaque) {
    const auto &ctx = *static_cast<const ZmxpR16WaveDirect *>(opaque);
    if constexpr (Hermitian) {
        const int cols = ctx.c1 - ctx.c0;
        zmxp_r16_wave_conj_dot<IsBf16>(ctx.c0 + (cols * tid) / nt, ctx.c0 + (cols * (tid + 1)) / nt,
                                      ctx.r0, ctx.r1, ctx.factor, ctx.x);
    } else {
        const int len = ctx.r1 - ctx.r0;
        const int chunks = (len + 31) / 32;
        const int r0 = ctx.r0 + std::min(len, ((chunks * tid) / nt) * 32);
        const int r1 = ctx.r0 + std::min(len, ((chunks * (tid + 1)) / nt) * 32);
        zmxp_r16_wave_gemv<IsBf16, false>(r0, r1, ctx.c0, ctx.c1, ctx.factor, ctx.x, ctx.x);
    }
}

template <bool IsBf16>
static bool zmxp_r16_wave_direct(int N, int sblk, int cblk, bool chol,
                                 const ZmxpFactorView &fv, const ZmxpR16WaveRows &x) {
    const int nw = kZmxpAllTeamMax;
    const auto update = [&](int r0, int r1, int c0, int c1) {
        if (static_cast<uint64_t>(r1 - r0) * (c1 - c0) >= 16384 && r1 - r0 >= 256) {
            ZmxpR16WaveDirect ctx{r0, r1, c0, c1, fv, x};
            zmxp_run_team_or_gcd(nw, zmxp_r16_wave_direct_worker<IsBf16, false>, &ctx);
        } else {
            zmxp_r16_wave_gemv<IsBf16, false>(r0, r1, c0, c1, fv, x, x);
        }
    };
    for (int k = 0; k < N;) {
        const int kb = std::min(sblk, N - k);
        if (!zmxp_r16_wave_diag<IsBf16>(chol ? 2 : 0, k, kb, fv, x)) return false;
        if (k + kb < N) update(k + kb, N, k, k + kb);
        k += kb;
    }
    for (int end = N; end > 0;) {
        const int k = std::max(0, end - (chol ? cblk : sblk));
        if (chol && end < N) {
            const int kb = end - k;
            if (static_cast<uint64_t>(kb) * (N - end) >= 16384 && kb >= 16) {
                ZmxpR16WaveDirect ctx{end, N, k, end, fv, x};
                zmxp_run_team_or_gcd(nw, zmxp_r16_wave_direct_worker<IsBf16, true>, &ctx);
            } else {
                zmxp_r16_wave_conj_dot<IsBf16>(k, end, end, N, fv, x);
            }
        }
        if (!zmxp_r16_wave_diag<IsBf16>(chol ? 3 : 1, k, end - k, fv, x)) return false;
        if (!chol && k > 0) update(0, k, k, end);
        end = k;
    }
    return true;
}

struct ZmxpR16WaveScratch {
    std::vector<float> re, im, part_r, part_i;
};

template <bool IsBf16>
static bool zmxp_trisolve_r16_wave(
    int N, const ZmxpFactorView &fv, const int *ipiv, bool chol,
    ozaki_complex64_t *const *rhs, int count, ZmxpR16WaveScratch &scratch) {
    const size_t n = static_cast<size_t>(N);
    auto &re = scratch.re;
    auto &im = scratch.im;
    re.resize(n * count);
    im.resize(n * count);
    ZmxpR16WaveRows x;
    ozaki_complex64_t *dest[kZmxpKrylovWave];
    double up[kZmxpKrylovWave];
    for (int lane = 0; lane < count; ++lane) {
        double maximum = 0.0;
        for (int i = 0; i < N; ++i) {
            const ozaki_complex64_t v = rhs[lane][i];
            if (!std::isfinite(v.re) || !std::isfinite(v.im)) return false;
            maximum = std::max(maximum, std::fmax(std::fabs(v.re), std::fabs(v.im)));
        }
        // A zero RHS is already solved. Leave both zero signs intact.
        if (maximum == 0.0) continue;
        int exp = 0;
        (void)std::frexp(maximum, &exp);
        const double down = std::ldexp(1.0, -exp);
        up[x.count] = std::ldexp(1.0, exp);
        if (!std::isfinite(down) || !std::isfinite(up[x.count])) return false;
        float *xr = re.data() + static_cast<size_t>(x.count) * n;
        float *xi = im.data() + static_cast<size_t>(x.count) * n;
        for (int i = 0; i < N; ++i) {
            xr[i] = static_cast<float>(rhs[lane][i].re * down);
            xi[i] = static_cast<float>(rhs[lane][i].im * down);
        }
        if (!chol) {
            for (int i = 0; i < N; ++i) {
                const int p = ipiv[i];
                if (p != i) {
                    std::swap(xr[i], xr[p]);
                    std::swap(xi[i], xi[p]);
                }
            }
        }
        x.re[x.count] = xr;
        x.im[x.count] = xi;
        dest[x.count++] = rhs[lane];
    }
    if (x.count == 0) return true;

    const int sblk = zmxp_solve_block_for_n(N);
    const int env_cblk = zmxp_parse_pos_env_int("OZAKI_ZMXP_CHOL_BWD_BLK", 64, 512);
    const int cblk = env_cblk > 0 ? env_cblk : sblk;
    int nw = 1;
    if (ozaki_cpu_sme_neon_available()) {
        int sme = 0, neon = 0;
        ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
        nw = ozaki_cpu_limit_threads(std::clamp(sme + neon, 1, kZmxpAllTeamMax));
    }
    if (nw >= 2) {
        size_t stride = (n + 31u) & ~size_t{31};
        if ((stride & 255u) == 0u) stride += 32u;
        const size_t total = stride * nw * x.count;
        scratch.part_r.resize(total);
        scratch.part_i.resize(total);
        ZmxpR16WaveTeam ctx{N, sblk, cblk, nw, fv, x, chol, stride,
                           scratch.part_r.data(), scratch.part_i.data(), false, {}, {}};
        ctx.barrier.init(nw);
        if (ozaki_sme_run_team(nw, zmxp_r16_wave_team_worker<IsBf16>, &ctx) != 0 || ctx.failed) return false;
    } else if (!zmxp_r16_wave_direct<IsBf16>(N, sblk, cblk, chol, fv, x)) {
        return false;
    }
    for (int lane = 0; lane < x.count; ++lane) {
        for (int i = 0; i < N; ++i) {
            const double vr = static_cast<double>(x.re[lane][i]) * up[lane];
            const double vi = static_cast<double>(x.im[lane][i]) * up[lane];
            if (!std::isfinite(vr) || !std::isfinite(vi)) return false;
            dest[lane][i] = {vr, vi};
        }
    }
    return true;
}
#endif

#if defined(__APPLE__) && defined(__aarch64__)
struct ZmxpResidualWave {
    int n, count, expected_workers;
    bool hermitian;
    const ozaki_complex64_t *A, *x, *b;
    int lda, ldb;
    ozaki_complex64_t *r, *partials;
    size_t stride;
    bool clamped = false;
    alignas(128) std::atomic<int> next{0};
    ZmxpTeamBarrier barrier;
};

static inline void zmxp_zresidual_wave_apply(
    float64x2x2_t &y, const float64x2x2_t &a, float64x2_t x) {
    y.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(y.val[0], a.val[0], x, 0), a.val[1], x, 1);
    y.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(y.val[1], a.val[0], x, 1), a.val[1], x, 0);
}

static void zmxp_zresidual_wave_herm_cols(
    const ZmxpResidualWave &ctx, int begin, int end, ozaki_complex64_t *y) {
    const size_t n = static_cast<size_t>(ctx.n);
    for (int j = begin; j < end; ++j) {
        const auto *aj = ctx.A + static_cast<size_t>(j) * ctx.lda;
        const double diag = aj[j].re;
        float64x2_t xj[kZmxpKrylovWave];
        float64x2_t dr[kZmxpKrylovWave][2] = {}, di[kZmxpKrylovWave][2] = {};
        for (int c = 0; c < ctx.count; ++c) {
            const size_t k = static_cast<size_t>(c) * n + j;
            y[k].re += diag * ctx.x[k].re;
            y[k].im += diag * ctx.x[k].im;
            xj[c] = vld1q_f64(reinterpret_cast<const double *>(ctx.x + k));
        }
        if (j + 1 == ctx.n) continue;
        const auto update_pair = [&](int i, int h) {
            const auto av = vld2q_f64(reinterpret_cast<const double *>(aj + i));
            for (int c = 0; c < ctx.count; ++c) {
                const size_t k = static_cast<size_t>(c) * n + i;
                const auto xv = vld2q_f64(reinterpret_cast<const double *>(ctx.x + k));
                auto yv = vld2q_f64(reinterpret_cast<const double *>(y + k));
                zmxp_zresidual_wave_apply(yv, av, xj[c]);
                vst2q_f64(reinterpret_cast<double *>(y + k), yv);
                dr[c][h] = vfmaq_f64(vfmaq_f64(dr[c][h], av.val[0], xv.val[0]), av.val[1], xv.val[1]);
                di[c][h] = vfmsq_f64(vfmaq_f64(di[c][h], av.val[0], xv.val[1]), av.val[1], xv.val[0]);
            }
        };
        // The scalar Hermitian kernel keeps independent accumulators for the
        // two row pairs. Merge them before the final pair and scalar odd row.
        int i = j + 1;
        for (; i + 3 < ctx.n; i += 4) {
            update_pair(i, 0);
            update_pair(i + 2, 1);
        }
        for (int c = 0; c < ctx.count; ++c) {
            dr[c][0] = vaddq_f64(dr[c][0], dr[c][1]);
            di[c][0] = vaddq_f64(di[c][0], di[c][1]);
        }
        if (i + 1 < ctx.n) {
            update_pair(i, 0);
            i += 2;
        }
        for (int c = 0; c < ctx.count; ++c) {
            double sr = vaddvq_f64(dr[c][0]), si = vaddvq_f64(di[c][0]);
            const size_t offset = static_cast<size_t>(c) * n;
            if (i < ctx.n) {
                const double ar = aj[i].re, ai = aj[i].im;
                const double xr = vgetq_lane_f64(xj[c], 0), xi = vgetq_lane_f64(xj[c], 1);
                const auto xv = ctx.x[offset + i];
                y[offset + i].re += (ar * xr - ai * xi);
                y[offset + i].im += (ar * xi + ai * xr);
                sr += (ar * xv.re + ai * xv.im);
                si += (ar * xv.im - ai * xv.re);
            }
            y[offset + j].re += sr;
            y[offset + j].im += si;
        }
    }
}

template <bool Pair>
static void zmxp_zresidual_wave_gen_col(
    const ZmxpResidualWave &ctx, int j, ozaki_complex64_t *y) {
    const size_t n = static_cast<size_t>(ctx.n);
    const auto *a = ctx.A + static_cast<size_t>(j) * ctx.lda;
    float64x2_t x0[kZmxpKrylovWave], x1[kZmxpKrylovWave];
    bool active[kZmxpKrylovWave];
    bool any_active = false;
    for (int c = 0; c < ctx.count; ++c) {
        const auto *x = ctx.x + static_cast<size_t>(c) * n + j;
        x0[c] = vld1q_f64(reinterpret_cast<const double *>(x));
        if constexpr (Pair) x1[c] = vld1q_f64(reinterpret_cast<const double *>(x + 1));
        active[c] = Pair || x->re != 0.0 || x->im != 0.0;
        any_active |= active[c];
    }
    if (!any_active) return;
    int i = 0;
    for (; i + 1 < ctx.n; i += 2) {
        const auto a0 = vld2q_f64(reinterpret_cast<const double *>(a + i));
        float64x2x2_t a1;
        if constexpr (Pair) a1 = vld2q_f64(reinterpret_cast<const double *>(a + ctx.lda + i));
        for (int c = 0; c < ctx.count; ++c) {
            if (!active[c]) continue;
            double *p = reinterpret_cast<double *>(y + static_cast<size_t>(c) * n + i);
            auto v = vld2q_f64(p);
            zmxp_zresidual_wave_apply(v, a0, x0[c]);
            if constexpr (Pair) zmxp_zresidual_wave_apply(v, a1, x1[c]);
            vst2q_f64(p, v);
        }
    }
    if (i < ctx.n) {
        for (int c = 0; c < ctx.count; ++c) {
            if (!active[c]) continue;
            const size_t off = static_cast<size_t>(c) * n;
            const auto x = ctx.x[off + j];
            double r = a[i].re * x.re - a[i].im * x.im;
            double s = a[i].re * x.im + a[i].im * x.re;
            if constexpr (Pair) {
                const auto v = ctx.x[off + j + 1];
                const auto b = a[ctx.lda + i];
                r += (b.re * v.re - b.im * v.im);
                s += (b.re * v.im + b.im * v.re);
            }
            y[off + i].re += r;
            y[off + i].im += s;
        }
    }
}

static void zmxp_zresidual_wave_cols(
    const ZmxpResidualWave &ctx, int j, int end, ozaki_complex64_t *y) {
    if (ctx.hermitian) {
        zmxp_zresidual_wave_herm_cols(ctx, j, end, y);
    } else {
        for (; j + 1 < end; j += 2) zmxp_zresidual_wave_gen_col<true>(ctx, j, y);
        if (j < end) zmxp_zresidual_wave_gen_col<false>(ctx, j, y);
    }
}

static void zmxp_zresidual_wave_reduce(const ZmxpResidualWave &ctx, int tid, int nw) {
    const size_t n = static_cast<size_t>(ctx.n);
    const size_t begin = n * tid / nw, end = n * (tid + 1) / nw;
    for (int c = 0; c < ctx.count; ++c) {
        const size_t off = static_cast<size_t>(c) * n;
        const auto *bc = ctx.b + static_cast<size_t>(c) * ctx.ldb;
        for (size_t i = begin; i < end; ++i) {
            double re = 0.0, im = 0.0;
            for (int t = 0; t < nw; ++t) {
                const auto v = ctx.partials[static_cast<size_t>(t) * ctx.stride + off + i];
                re += v.re;
                im += v.im;
            }
            ctx.r[off + i] = {bc[i].re - re, bc[i].im - im};
        }
    }
}

static void zmxp_zresidual_wave_team(int tid, int nw, void *opaque) {
    auto &ctx = *static_cast<ZmxpResidualWave *>(opaque);
    if (nw != ctx.expected_workers) {
        if (tid == 0) ctx.clamped = true;
        return;
    }
    auto *y = ctx.partials + static_cast<size_t>(tid) * ctx.stride;
    std::fill_n(y, static_cast<size_t>(ctx.n) * ctx.count, ozaki_complex64_t{0.0, 0.0});
    for (;;) {
        const int j = ctx.next.fetch_add(16, std::memory_order_relaxed);
        if (j >= ctx.n) break;
        zmxp_zresidual_wave_cols(ctx, j, j + std::min(16, ctx.n - j), y);
    }
    int sense = 0;
    ctx.barrier.wait(sense);
    zmxp_zresidual_wave_reduce(ctx, tid, nw);
}

static bool zmxp_zresidual_wave(
    int n, int count, bool hermitian, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *x, const ozaki_complex64_t *b, int ldb,
    ozaki_complex64_t *r, std::vector<ozaki_complex64_t> &partials) {
    int sme = 0, neon = 0;
    ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
    const int gcd_workers = std::min(8, (n + 63) / 64);
    const int nw = ozaki_cpu_limit_threads(
        (sme + neon > 0) ? std::min(kZmxpAllTeamMax, sme + neon) : gcd_workers);
    const bool use_team = n >= 128 && ozaki_cpu_sme_neon_available();
    const int workers = use_team ? nw : (n < 128 ? 1 : std::min(nw, gcd_workers));
    const size_t stride = (static_cast<size_t>(n) * count + 7u) & ~size_t{7};
    partials.resize(stride * workers);
    ZmxpResidualWave ctx{n, count, workers, hermitian, A, x, b, lda, ldb,
                         r, partials.data(), stride, false, {}, {}};
    if (use_team) {
        ctx.barrier.init(workers);
        return ozaki_sme_run_team(workers, zmxp_zresidual_wave_team, &ctx) == 0 && !ctx.clamped;
    }

    const auto accumulate = [&](int tid) {
        auto *y = ctx.partials + static_cast<size_t>(tid) * stride;
        std::fill_n(y, static_cast<size_t>(n) * count, ozaki_complex64_t{0.0, 0.0});
        if (hermitian) {
            for (int j = tid * 32; j < n; j += workers * 32) {
                zmxp_zresidual_wave_cols(ctx, j, j + std::min(32, n - j), y);
            }
        } else {
            const int begin = static_cast<int>(static_cast<size_t>(n) * tid / workers);
            const int end = static_cast<int>(static_cast<size_t>(n) * (tid + 1) / workers);
            zmxp_zresidual_wave_cols(ctx, begin, end, y);
        }
    };
    if (workers == 1) {
        accumulate(0);
        zmxp_zresidual_wave_reduce(ctx, 0, 1);
    } else {
        // Run independent passes on GCD so dispatcher threads never spin at a barrier.
        const auto *job = &ctx;
        dispatch_apply(static_cast<size_t>(workers), DISPATCH_APPLY_AUTO, ^(size_t tid) {
            accumulate(static_cast<int>(tid));
        });
        dispatch_apply(static_cast<size_t>(workers), DISPATCH_APPLY_AUTO, ^(size_t tid) {
            zmxp_zresidual_wave_reduce(*job, static_cast<int>(tid), workers);
        });
    }
    return true;
}
#endif

/* ---- True FP64 Complex Residual & Scaled Matvec via 228 GB/s ozaki_sme_neon_zresidual ---- */
static int zmxp_residual_f64(
    int N, bool is_herm_lower, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *x, const ozaki_complex64_t *b, ozaki_complex64_t *r) {
    return is_herm_lower
        ? ozaki_sme_neon_zresidual_herm_lower(N, 1, A, lda, x, N, b, N, r, N)
        : ozaki_sme_neon_zresidual_general(N, 1, A, lda, x, N, b, N, r, N);
}

/* Overflow/underflow-immune scaled true-FP64 matvec: y = (2^{-scale_exp} * A) * x. */
static int zmxp_matvec_scaled_f64(
    int N, bool is_herm_lower, const ozaki_complex64_t *A, int lda,
    int scale_exp, double scale_down,
    const ozaki_complex64_t *x, ozaki_complex64_t *y,
    std::vector<ozaki_complex64_t> &tmp_x, const std::vector<ozaki_complex64_t> &zeros) {
    const ozaki_complex64_t *x_in = x;
    if (scale_exp > 0) {
        for (int i = 0; i < N; ++i) {
            tmp_x[static_cast<size_t>(i)].re = x[i].re * scale_down;
            tmp_x[static_cast<size_t>(i)].im = x[i].im * scale_down;
        }
        x_in = tmp_x.data();
    }
    /* zresidual computes R = B - A*X; with B == 0 it yields -A*X at full 228 GB/s! */
    const int rc = zmxp_residual_f64(N, is_herm_lower, A, lda, x_in, zeros.data(), y);
    if (rc != 0) return rc;
    const double post_s = (scale_exp < 0) ? -scale_down : -1.0;
    for (int i = 0; i < N; ++i) {
        y[i].re *= post_s;
        y[i].im *= post_s;
    }
    return 0;
}

static inline double zmxp_zvec_max_abs(int N, const ozaki_complex64_t *v, bool &all_finite) {
    double m = 0.0;
    all_finite = true;
    for (int i = 0; i < N; ++i) {
        const double re = v[i].re, im = v[i].im;
        if (!std::isfinite(re) || !std::isfinite(im)) {
            all_finite = false;
            return INFINITY;
        }
        const double am = std::hypot(re, im);
        if (am > m) m = am;
    }
    return m;
}

static double zmxp_zvec_nrm2_scaled(int N, const ozaki_complex64_t *v) {
    double m = 0.0;
    for (int i = 0; i < N; ++i) {
        const double re = v[i].re, im = v[i].im;
        if (!std::isfinite(re) || !std::isfinite(im)) return INFINITY;
        const double cm = std::fmax(std::fabs(re), std::fabs(im));
        if (cm > m) m = cm;
    }
    if (m == 0.0) return 0.0;
    const double inv = 1.0 / m;
    double ss = 0.0;
    for (int i = 0; i < N; ++i) {
        const double tr = v[i].re * inv, ti = v[i].im * inv;
        ss = std::fma(tr, tr, std::fma(ti, ti, ss));
    }
    return m * std::sqrt(ss);
}

/* Hermitian inner product: sum_i conj(a[i]) * b[i]. */
static ozaki_complex64_t zmxp_zvec_dot_herm(int N, const ozaki_complex64_t *a, const ozaki_complex64_t *b) {
    double sr = 0.0, si = 0.0;
    int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
    float64x2_t vr0 = vdupq_n_f64(0.0), vi0 = vdupq_n_f64(0.0);
    for (; i + 1 < N; i += 2) {
        const float64x2x2_t za = vld2q_f64(reinterpret_cast<const double *>(a + i));
        const float64x2x2_t zb = vld2q_f64(reinterpret_cast<const double *>(b + i));
        vr0 = vfmaq_f64(vfmaq_f64(vr0, za.val[0], zb.val[0]), za.val[1], zb.val[1]);
        vi0 = vfmsq_f64(vfmaq_f64(vi0, za.val[0], zb.val[1]), za.val[1], zb.val[0]);
    }
    sr = vgetq_lane_f64(vr0, 0) + vgetq_lane_f64(vr0, 1);
    si = vgetq_lane_f64(vi0, 0) + vgetq_lane_f64(vi0, 1);
#endif
    for (; i < N; ++i) {
        sr = std::fma(a[i].re, b[i].re, std::fma(a[i].im, b[i].im, sr));
        si = std::fma(a[i].re, b[i].im, std::fma(-a[i].im, b[i].re, si));
    }
    return {sr, si};
}

static void zmxp_zvec_axpy(int N, ozaki_complex64_t alpha, const ozaki_complex64_t *x, ozaki_complex64_t *y) {
    const double ar = alpha.re, ai = alpha.im;
    if (ar == 0.0 && ai == 0.0) return;
    int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
    const float64x2_t var = vdupq_n_f64(ar), vai = vdupq_n_f64(ai);
    for (; i + 1 < N; i += 2) {
        const float64x2x2_t zx = vld2q_f64(reinterpret_cast<const double *>(x + i));
        float64x2x2_t zy = vld2q_f64(reinterpret_cast<const double *>(y + i));
        zy.val[0] = vfmsq_f64(vfmaq_f64(zy.val[0], var, zx.val[0]), vai, zx.val[1]);
        zy.val[1] = vfmaq_f64(vfmaq_f64(zy.val[1], var, zx.val[1]), vai, zx.val[0]);
        vst2q_f64(reinterpret_cast<double *>(y + i), zy);
    }
#endif
    for (; i < N; ++i) {
        y[i].re = std::fma(ar, x[i].re, std::fma(-ai, x[i].im, y[i].re));
        y[i].im = std::fma(ar, x[i].im, std::fma(ai, x[i].re, y[i].im));
    }
}

static void zmxp_zvec_axpy_real(int N, double alpha, const ozaki_complex64_t *x, ozaki_complex64_t *y) {
    if (alpha == 0.0) return;
    int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
    const float64x2_t va = vdupq_n_f64(alpha);
    for (; i + 1 < N; i += 2) {
        const float64x2_t x0 = vld1q_f64(reinterpret_cast<const double *>(x + i));
        const float64x2_t x1 = vld1q_f64(reinterpret_cast<const double *>(x + i + 1));
        vst1q_f64(reinterpret_cast<double *>(y + i),
                  vfmaq_f64(vld1q_f64(reinterpret_cast<const double *>(y + i)), va, x0));
        vst1q_f64(reinterpret_cast<double *>(y + i + 1),
                  vfmaq_f64(vld1q_f64(reinterpret_cast<const double *>(y + i + 1)), va, x1));
    }
#endif
    for (; i < N; ++i) {
        y[i].re = std::fma(alpha, x[i].re, y[i].re);
        y[i].im = std::fma(alpha, x[i].im, y[i].im);
    }
}

static double zmxp_eval_hpl_col(
    int N, double norm_a_inf,
    const ozaki_complex64_t *x, const ozaki_complex64_t *b, const ozaki_complex64_t *r) {
    if (!std::isfinite(norm_a_inf)) return INFINITY;
    double nr = 0.0, nx = 0.0, nb = 0.0;
    for (int i = 0; i < N; ++i) {
        if (!std::isfinite(r[i].re) || !std::isfinite(r[i].im) ||
            !std::isfinite(x[i].re) || !std::isfinite(x[i].im)) {
            return INFINITY;
        }
        const double rv = std::hypot(r[i].re, r[i].im);
        const double xv = std::hypot(x[i].re, x[i].im);
        const double bv = std::hypot(b[i].re, b[i].im);
        if (rv > nr) nr = rv;
        if (xv > nx) nx = xv;
        if (bv > nb) nb = bv;
    }
    const double denom = static_cast<double>(N) * DBL_EPSILON * (norm_a_inf * nx + nb);
    const double hpl = (denom > 0.0) ? (nr / denom) : nr;
    return std::isfinite(hpl) ? hpl : INFINITY;
}

/* ============================================================================
 * 8. Stage 1 Complex FP64 FGMRES-IR (LU) & Complex FP64 PCG-IR (HPD Cholesky)
 * ============================================================================ */

static int zmxp_stage1_fgmres_ir_col(
    int N, const ozaki_complex64_t *A, int lda,
    const ZmxpFactorView &fv, const int *ipiv,
    int scale_exp, double scale_down, double norm_a_inf,
    const ozaki_complex64_t *b, ozaki_complex64_t *x,
    int max_iters, double target_hpl,
    int &out_iters, double &out_hpl,
    const std::vector<ozaki_complex64_t> &zeros) {
    out_iters = 0;
    out_hpl = INFINITY;

    bool b_fin = true;
    const double max_b = zmxp_zvec_max_abs(N, b, b_fin);
    if (!b_fin) return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
    if (max_b == 0.0) {
        std::memset(x, 0, static_cast<size_t>(N) * sizeof(ozaki_complex64_t));
        out_hpl = 0.0;
        return 0;
    }

    const size_t n_sz = static_cast<size_t>(N);
    std::vector<ozaki_complex64_t> r(n_sz), w(n_sz), tmp_x(n_sz);

    /* 1. Power-of-2 scaled initial solve: x_0 = M^{-1} b. */
    int exp_b = 0;
    (void)std::frexp(max_b, &exp_b);
    const double s_b_down = std::ldexp(1.0, -exp_b);
    for (int i = 0; i < N; ++i) {
        x[i].re = b[i].re * s_b_down;
        x[i].im = b[i].im * s_b_down;
    }
    if (zmxp_cgetrs_view_f64_vec(N, fv, ipiv, x) != 0) {
        return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
    }
    const int x0_exp = exp_b - scale_exp;
    if (x0_exp > 1020 || x0_exp < -1020) return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
    const double x0_scale = std::ldexp(1.0, x0_exp);
    for (int i = 0; i < N; ++i) {
        x[i].re *= x0_scale;
        x[i].im *= x0_scale;
        if (!std::isfinite(x[i].re) || !std::isfinite(x[i].im)) return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
    }

    /* 2. True FP64 complex residual r = b - A * x. */
    int residual_rc = zmxp_residual_f64(N, false, A, lda, x, b, r.data());
    if (residual_rc != 0) return residual_rc;
    double hpl = zmxp_eval_hpl_col(N, norm_a_inf, x, b, r.data());
    out_hpl = hpl;
    if (hpl <= target_hpl) return 0;
    if (!std::isfinite(hpl)) return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;

    const int max_m = std::min(max_iters, N);
    const size_t h_ld = static_cast<size_t>(max_m + 1);
    std::vector<ozaki_complex64_t> V(static_cast<size_t>(max_m + 1) * n_sz);
    std::vector<ozaki_complex64_t> Z(static_cast<size_t>(max_m) * n_sz);
    std::vector<ozaki_complex64_t> H(h_ld * static_cast<size_t>(max_m), {0.0, 0.0});
    std::vector<double> cs(static_cast<size_t>(max_m), 0.0);
    std::vector<ozaki_complex64_t> sn(static_cast<size_t>(max_m), {0.0, 0.0});
    std::vector<ozaki_complex64_t> g(static_cast<size_t>(max_m + 1), {0.0, 0.0});
    std::vector<ozaki_complex64_t> y_sol(static_cast<size_t>(max_m), {0.0, 0.0});

    int total_iters = 0;
    for (int outer = 0; outer < 3 && total_iters < max_iters && !(hpl <= target_hpl); ++outer) {
        bool r_fin = true;
        const double max_r = zmxp_zvec_max_abs(N, r.data(), r_fin);
        if (!r_fin || max_r == 0.0) break;
        int exp_r = 0;
        (void)std::frexp(max_r, &exp_r);
        const double s_r_down = std::ldexp(1.0, -exp_r);
        const int u_exp = exp_r - scale_exp;
        if (u_exp > 1020 || u_exp < -1020) break;

        ozaki_complex64_t *v0 = V.data();
        for (int i = 0; i < N; ++i) {
            v0[i].re = r[static_cast<size_t>(i)].re * s_r_down;
            v0[i].im = r[static_cast<size_t>(i)].im * s_r_down;
        }
        const double beta = zmxp_zvec_nrm2_scaled(N, v0);
        if (!std::isfinite(beta) || beta == 0.0) break;
        const double inv_beta = 1.0 / beta;
        for (int i = 0; i < N; ++i) { v0[i].re *= inv_beta; v0[i].im *= inv_beta; }

        bool x_fin = true;
        const double max_x = zmxp_zvec_max_abs(N, x, x_fin);
        const double denom_est = static_cast<double>(N) * DBL_EPSILON * (norm_a_inf * max_x + max_b);
        const double r_up_scale = std::ldexp(1.0, exp_r);

        const int m_cap = std::min(max_iters - total_iters, max_m);
        std::fill(H.begin(), H.end(), ozaki_complex64_t{0.0, 0.0});
        std::fill(g.begin(), g.end(), ozaki_complex64_t{0.0, 0.0});
        g[0] = {beta, 0.0};

        int k_done = 0;
        double prev_res_est = beta;
        int stall_count = 0;
        for (int j = 0; j < m_cap; ++j) {
            const ozaki_complex64_t *vj = V.data() + static_cast<size_t>(j) * n_sz;
            ozaki_complex64_t *zj = Z.data() + static_cast<size_t>(j) * n_sz;
            std::memcpy(zj, vj, n_sz * sizeof(ozaki_complex64_t));
            if (zmxp_cgetrs_view_f64_vec(N, fv, ipiv, zj) != 0) {
                out_iters = total_iters;
                out_hpl = hpl;
                return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
            }
            residual_rc = zmxp_matvec_scaled_f64(N, false, A, lda, scale_exp, scale_down,
                                                zj, w.data(), tmp_x, zeros);
            if (residual_rc != 0) return residual_rc;

            /* 2-pass re-orthogonalized Complex Modified Gram-Schmidt (Hermitian dot!). */
            ozaki_complex64_t *hj = H.data() + static_cast<size_t>(j) * h_ld;
            for (int i = 0; i <= j; ++i) {
                const ozaki_complex64_t *vi = V.data() + static_cast<size_t>(i) * n_sz;
                const ozaki_complex64_t hij = zmxp_zvec_dot_herm(N, vi, w.data());
                hj[i] = hij;
                zmxp_zvec_axpy(N, {-hij.re, -hij.im}, vi, w.data());
            }
            for (int i = 0; i <= j; ++i) {
                const ozaki_complex64_t *vi = V.data() + static_cast<size_t>(i) * n_sz;
                const ozaki_complex64_t corr = zmxp_zvec_dot_herm(N, vi, w.data());
                hj[i].re += corr.re;
                hj[i].im += corr.im;
                zmxp_zvec_axpy(N, {-corr.re, -corr.im}, vi, w.data());
            }
            const double h_next = zmxp_zvec_nrm2_scaled(N, w.data());
            hj[j + 1] = {h_next, 0.0};
            if (!std::isfinite(h_next)) {
                out_iters = total_iters;
                out_hpl = hpl;
                return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
            }

            if (h_next > 0.0 && j + 1 < m_cap) {
                ozaki_complex64_t *v_next = V.data() + static_cast<size_t>(j + 1) * n_sz;
                const double inv_h = 1.0 / h_next;
                for (int i = 0; i < N; ++i) {
                    v_next[i].re = w[static_cast<size_t>(i)].re * inv_h;
                    v_next[i].im = w[static_cast<size_t>(i)].im * inv_h;
                }
            }

            /* Apply previous unitary complex Givens rotations to column j of H. */
            for (int i = 0; i < j; ++i) {
                const double ci = cs[static_cast<size_t>(i)];
                const ozaki_complex64_t si = sn[static_cast<size_t>(i)];
                const ozaki_complex64_t a = hj[i], bv = hj[i + 1];
                /* a' = c*a + s*b; b' = -conj(s)*a + c*b */
                hj[i]     = {ci * a.re + (si.re * bv.re - si.im * bv.im),
                             ci * a.im + (si.re * bv.im + si.im * bv.re)};
                hj[i + 1] = {-(si.re * a.re + si.im * a.im) + ci * bv.re,
                             -(si.re * a.im - si.im * a.re) + ci * bv.im};
            }

            /* Construct unitary Givens rotation eliminating real hj[j+1].re against complex hj[j]. */
            const ozaki_complex64_t aj = hj[j];
            const double abs_a = std::hypot(aj.re, aj.im);
            const double b_re = hj[j + 1].re;
            const double denom_g = std::hypot(abs_a, b_re);
            if (denom_g == 0.0 || !std::isfinite(denom_g)) break;

            double cj = 0.0;
            ozaki_complex64_t sj = {1.0, 0.0};
            if (abs_a > 0.0) {
                cj = abs_a / denom_g;
                const double scale_s = b_re / (abs_a * denom_g);
                sj = {aj.re * scale_s, aj.im * scale_s};
                const double scale_r = denom_g / abs_a;
                hj[j] = {aj.re * scale_r, aj.im * scale_r};
            } else {
                hj[j] = {b_re, 0.0};
            }
            hj[j + 1] = {0.0, 0.0};
            cs[static_cast<size_t>(j)] = cj;
            sn[static_cast<size_t>(j)] = sj;

            const ozaki_complex64_t gj_old = g[static_cast<size_t>(j)];
            g[static_cast<size_t>(j)]     = {cj * gj_old.re, cj * gj_old.im};
            g[static_cast<size_t>(j + 1)] = {-(sj.re * gj_old.re + sj.im * gj_old.im),
                                             -(sj.re * gj_old.im - sj.im * gj_old.re)};

            k_done = j + 1;
            total_iters += 1;

            const double res_est = std::hypot(g[static_cast<size_t>(j + 1)].re, g[static_cast<size_t>(j + 1)].im);
            if (!std::isfinite(res_est)) {
                out_iters = total_iters;
                out_hpl = hpl;
                return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
            }
            const double est_hpl = (denom_est > 0.0) ? ((res_est * r_up_scale) / denom_est) : (res_est * r_up_scale);
            /* res_est is ||r||_2 whereas HPL uses ||r||_inf (~sqrt(N) smaller on dense vectors);
             * exact true-FP64 residual + outer restart always certifies final hpl <= target_hpl! */
            const double est_hpl_rms = est_hpl / std::sqrt(static_cast<double>(std::max(1, N)));
            if (est_hpl <= 0.25 * target_hpl || est_hpl_rms <= 0.05 * target_hpl || h_next <= 1e-15 * beta) {
                break;
            }
            if (res_est > 0.75 * prev_res_est) stall_count += 1;
            else stall_count = 0;
            prev_res_est = res_est;
            if ((j >= 5 && res_est > 0.25 * beta) || (j >= 6 && stall_count >= 3)) {
                out_iters = total_iters;
                out_hpl = hpl;
                return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
            }
        }
        if (k_done <= 0) break;

        /* Solve upper-triangular complex H * y = g. */
        for (int i = k_done - 1; i >= 0; --i) {
            ozaki_complex64_t s = g[static_cast<size_t>(i)];
            for (int j = i + 1; j < k_done; ++j) {
                const ozaki_complex64_t hij = H[static_cast<size_t>(j) * h_ld + static_cast<size_t>(i)];
                const ozaki_complex64_t yj = y_sol[static_cast<size_t>(j)];
                s.re -= (hij.re * yj.re - hij.im * yj.im);
                s.im -= (hij.re * yj.im + hij.im * yj.re);
            }
            const ozaki_complex64_t diag = H[static_cast<size_t>(i) * h_ld + static_cast<size_t>(i)];
            if (!std::isfinite(diag.re) || !std::isfinite(diag.im) || (diag.re == 0.0 && diag.im == 0.0)) {
                return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
            }
            const ozaki_complex64_t yi = zmxp_zdiv(s, diag);
            if (!std::isfinite(yi.re) || !std::isfinite(yi.im)) return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
            y_sol[static_cast<size_t>(i)] = yi;
        }

        std::fill(w.begin(), w.end(), ozaki_complex64_t{0.0, 0.0});
        for (int j = 0; j < k_done; ++j) {
            zmxp_zvec_axpy(N, y_sol[static_cast<size_t>(j)], Z.data() + static_cast<size_t>(j) * n_sz, w.data());
        }
        const double dx_scale = std::ldexp(1.0, u_exp);
        for (int i = 0; i < N; ++i) {
            x[i].re += w[static_cast<size_t>(i)].re * dx_scale;
            x[i].im += w[static_cast<size_t>(i)].im * dx_scale;
            if (!std::isfinite(x[i].re) || !std::isfinite(x[i].im)) return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
        }

        const double prev_hpl = hpl;
        residual_rc = zmxp_residual_f64(N, false, A, lda, x, b, r.data());
        if (residual_rc != 0) return residual_rc;
        hpl = zmxp_eval_hpl_col(N, norm_a_inf, x, b, r.data());
        out_iters = total_iters;
        out_hpl = hpl;
        if (hpl <= target_hpl) return 0;
        if (!std::isfinite(hpl) || hpl > 0.5 * prev_hpl) break;
    }

    out_iters = total_iters;
    out_hpl = hpl;
    return (hpl <= target_hpl) ? 0 : OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
}

static int zmxp_stage1_pcg_ir_col(
    int N, const ozaki_complex64_t *A, int lda,
    const ZmxpFactorView &fv,
    int scale_exp, double scale_down, double norm_a_inf,
    const ozaki_complex64_t *b, ozaki_complex64_t *x,
    int max_iters, double target_hpl,
    int &out_iters, double &out_hpl,
    const std::vector<ozaki_complex64_t> &zeros) {
    out_iters = 0;
    out_hpl = INFINITY;

    bool b_fin = true;
    const double max_b = zmxp_zvec_max_abs(N, b, b_fin);
    if (!b_fin) return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
    if (max_b == 0.0) {
        std::memset(x, 0, static_cast<size_t>(N) * sizeof(ozaki_complex64_t));
        out_hpl = 0.0;
        return 0;
    }

    const size_t n_sz = static_cast<size_t>(N);
    std::vector<ozaki_complex64_t> r(n_sz), r_cg(n_sz), z(n_sz), p(n_sz), q(n_sz), u(n_sz), tmp_x(n_sz);

    /* 1. Power-of-2 scaled initial solve: x_0 = M^{-1} b. */
    int exp_b = 0;
    (void)std::frexp(max_b, &exp_b);
    const double s_b_down = std::ldexp(1.0, -exp_b);
    for (int i = 0; i < N; ++i) {
        x[i].re = b[i].re * s_b_down;
        x[i].im = b[i].im * s_b_down;
    }
    if (zmxp_cpotrs_view_f64_vec(N, fv, x) != 0) {
        return OZAKI_ZMXP_ESCALATE_NON_HPD_RETRY;
    }
    const int x0_exp = exp_b - scale_exp;
    if (x0_exp > 1020 || x0_exp < -1020) return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
    const double x0_scale = std::ldexp(1.0, x0_exp);
    for (int i = 0; i < N; ++i) {
        x[i].re *= x0_scale;
        x[i].im *= x0_scale;
        if (!std::isfinite(x[i].re) || !std::isfinite(x[i].im)) return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
    }

    /* 2. True FP64 lower-only Hermitian residual r = b - A_herm * x. */
    int residual_rc = zmxp_residual_f64(N, true, A, lda, x, b, r.data());
    if (residual_rc != 0) return residual_rc;
    double hpl = zmxp_eval_hpl_col(N, norm_a_inf, x, b, r.data());
    out_hpl = hpl;
    if (hpl <= target_hpl) return 0;
    if (!std::isfinite(hpl)) return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;

    int total_iters = 0;
    for (int outer = 0; outer < 3 && total_iters < max_iters && !(hpl <= target_hpl); ++outer) {
        bool r_fin = true;
        const double max_r = zmxp_zvec_max_abs(N, r.data(), r_fin);
        if (!r_fin || max_r == 0.0) break;
        int exp_r = 0;
        (void)std::frexp(max_r, &exp_r);
        const double s_r_down = std::ldexp(1.0, -exp_r);
        const int u_exp = exp_r - scale_exp;
        if (u_exp > 1020 || u_exp < -1020) break;

        for (int i = 0; i < N; ++i) {
            r_cg[static_cast<size_t>(i)] = {r[static_cast<size_t>(i)].re * s_r_down,
                                            r[static_cast<size_t>(i)].im * s_r_down};
            u[static_cast<size_t>(i)] = {0.0, 0.0};
        }
        std::memcpy(z.data(), r_cg.data(), n_sz * sizeof(ozaki_complex64_t));
        if (zmxp_cpotrs_view_f64_vec(N, fv, z.data()) != 0) {
            return OZAKI_ZMXP_ESCALATE_NON_HPD_RETRY;
        }
        const ozaki_complex64_t rz0 = zmxp_zvec_dot_herm(N, r_cg.data(), z.data());
        double rho = rz0.re;
        if (!std::isfinite(rho) || !(rho > 0.0)) return OZAKI_ZMXP_ESCALATE_NON_HPD_RETRY;
        std::memcpy(p.data(), z.data(), n_sz * sizeof(ozaki_complex64_t));

        bool x_fin = true;
        const double max_x = zmxp_zvec_max_abs(N, x, x_fin);
        const double denom_est = static_cast<double>(N) * DBL_EPSILON * (norm_a_inf * max_x + max_b);
        const double r_up_scale = std::ldexp(1.0, exp_r);
        const double r0_norm = zmxp_zvec_nrm2_scaled(N, r_cg.data());

        const int budget = max_iters - total_iters;
        double prev_rn = r0_norm;
        int stall_count = 0;
        for (int it = 0; it < budget; ++it) {
            residual_rc = zmxp_matvec_scaled_f64(N, true, A, lda, scale_exp, scale_down,
                                                p.data(), q.data(), tmp_x, zeros);
            if (residual_rc != 0) return residual_rc;
            const ozaki_complex64_t pq_c = zmxp_zvec_dot_herm(N, p.data(), q.data());
            const double pq = pq_c.re;
            if (!std::isfinite(pq) || !(pq > 0.0)) {
                out_iters = total_iters;
                out_hpl = hpl;
                return OZAKI_ZMXP_ESCALATE_NON_HPD_RETRY;
            }

            const double alpha = rho / pq;
            if (!std::isfinite(alpha)) {
                out_iters = total_iters;
                out_hpl = hpl;
                return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
            }
            zmxp_zvec_axpy_real(N, alpha, p.data(), u.data());
            zmxp_zvec_axpy_real(N, -alpha, q.data(), r_cg.data());
            total_iters += 1;

            bool rc_fin = true;
            const double max_rc = zmxp_zvec_max_abs(N, r_cg.data(), rc_fin);
            if (!rc_fin) {
                out_iters = total_iters;
                out_hpl = hpl;
                return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
            }
            const double est_hpl = (denom_est > 0.0) ? ((max_rc * r_up_scale) / denom_est) : (max_rc * r_up_scale);
            if (est_hpl <= 0.05 * target_hpl || max_rc == 0.0 || it + 1 == budget) {
                break;
            }
            if (it >= 4) {
                const double cur_rn = zmxp_zvec_nrm2_scaled(N, r_cg.data());
                if (cur_rn > 0.75 * prev_rn) stall_count += 1;
                else stall_count = 0;
                prev_rn = cur_rn;
                if ((it >= 5 && cur_rn > 0.35 * r0_norm) || (it >= 6 && stall_count >= 3)) {
                    out_iters = total_iters;
                    out_hpl = hpl;
                    return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
                }
            }

            std::memcpy(z.data(), r_cg.data(), n_sz * sizeof(ozaki_complex64_t));
            if (zmxp_cpotrs_view_f64_vec(N, fv, z.data()) != 0) {
                return OZAKI_ZMXP_ESCALATE_NON_HPD_RETRY;
            }
            const ozaki_complex64_t rz_new = zmxp_zvec_dot_herm(N, r_cg.data(), z.data());
            const double rho_new = rz_new.re;
            if (!std::isfinite(rho_new) || !(rho_new > 0.0)) return OZAKI_ZMXP_ESCALATE_NON_HPD_RETRY;
            const double beta_cg = rho_new / rho;
            if (!std::isfinite(beta_cg)) return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
            for (int i = 0; i < N; ++i) {
                p[static_cast<size_t>(i)].re = z[static_cast<size_t>(i)].re + beta_cg * p[static_cast<size_t>(i)].re;
                p[static_cast<size_t>(i)].im = z[static_cast<size_t>(i)].im + beta_cg * p[static_cast<size_t>(i)].im;
            }
            rho = rho_new;
        }

        const double dx_scale = std::ldexp(1.0, u_exp);
        for (int i = 0; i < N; ++i) {
            x[i].re += u[static_cast<size_t>(i)].re * dx_scale;
            x[i].im += u[static_cast<size_t>(i)].im * dx_scale;
            if (!std::isfinite(x[i].re) || !std::isfinite(x[i].im)) return OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
        }

        const double prev_hpl = hpl;
        residual_rc = zmxp_residual_f64(N, true, A, lda, x, b, r.data());
        if (residual_rc != 0) return residual_rc;
        hpl = zmxp_eval_hpl_col(N, norm_a_inf, x, b, r.data());
        out_iters = total_iters;
        out_hpl = hpl;
        if (hpl <= target_hpl) return 0;
        if (!std::isfinite(hpl) || hpl > 0.5 * prev_hpl) break;
    }

    out_iters = total_iters;
    out_hpl = hpl;
    return (hpl <= target_hpl) ? 0 : OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
}

#if defined(__APPLE__) && defined(__aarch64__)
enum class ZmxpKrylovOp { InitialSolve, Precondition, Matvec, Residual, Done, Failed };

struct ZmxpKrylovWaveArgs {
    int n, scale_exp, max_iters;
    double scale_down, norm_a_inf, target;
};

struct ZmxpKrylovLane {
    ZmxpKrylovOp op = ZmxpKrylovOp::Failed;
    ozaki_complex64_t *x = nullptr;
    const ozaki_complex64_t *b = nullptr;
    ozaki_complex64_t *in = nullptr, *out = nullptr;
    std::vector<ozaki_complex64_t> r;
    double max_b = 0.0, hpl = INFINITY, denom = 0.0, r_up = 0.0;
    int exp_b = 0, u_exp = 0, iters = 0, outer = 0;

    void begin(int n, const ozaki_complex64_t *rhs, ozaki_complex64_t *solution) {
        b = rhs;
        x = solution;
        bool finite = true;
        max_b = zmxp_zvec_max_abs(n, b, finite);
        if (!finite) return;
        if (max_b == 0.0) {
            std::fill_n(x, n, ozaki_complex64_t{0.0, 0.0});
            hpl = 0.0;
            op = ZmxpKrylovOp::Done;
            return;
        }
        r.resize(static_cast<size_t>(n));
        (void)std::frexp(max_b, &exp_b);
        const double down = std::ldexp(1.0, -exp_b);
        for (int i = 0; i < n; ++i) x[i] = {b[i].re * down, b[i].im * down};
        op = ZmxpKrylovOp::InitialSolve;
        in = x;
    }

    void request_residual() {
        op = ZmxpKrylovOp::Residual;
        in = x;
        out = r.data();
    }

    void add_correction(int n, const ozaki_complex64_t *v) {
        const double scale = std::ldexp(1.0, u_exp);
        for (int i = 0; i < n; ++i) {
            x[i].re += v[i].re * scale;
            x[i].im += v[i].im * scale;
            if (!std::isfinite(x[i].re) || !std::isfinite(x[i].im)) return;
        }
        request_residual();
    }

    template <typename Lane>
    void advance(Lane &lane, const ZmxpKrylovWaveArgs &args) {
        const ZmxpKrylovOp finished = op;
        op = ZmxpKrylovOp::Failed;
        if (finished == ZmxpKrylovOp::InitialSolve) {
            const int exp = exp_b - args.scale_exp;
            if (exp > 1020 || exp < -1020) return;
            const double scale = std::ldexp(1.0, exp);
            for (int i = 0; i < args.n; ++i) {
                x[i].re *= scale;
                x[i].im *= scale;
                if (!std::isfinite(x[i].re) || !std::isfinite(x[i].im)) return;
            }
            request_residual();
        } else if (finished == ZmxpKrylovOp::Residual) {
            const double prev = hpl;
            hpl = zmxp_eval_hpl_col(args.n, args.norm_a_inf, x, b, r.data());
            if (hpl <= args.target) {
                op = ZmxpKrylovOp::Done;
                return;
            }
            if (!std::isfinite(hpl) || hpl > 0.5 * prev || outer == 3 || iters >= args.max_iters) return;
            bool finite = true;
            const double max_r = zmxp_zvec_max_abs(args.n, r.data(), finite);
            if (!finite || max_r == 0.0) return;
            int exp_r = 0;
            (void)std::frexp(max_r, &exp_r);
            u_exp = exp_r - args.scale_exp;
            if (u_exp > 1020 || u_exp < -1020) return;
            r_up = std::ldexp(1.0, exp_r);
            const double r_down = std::ldexp(1.0, -exp_r);
            const double max_x = zmxp_zvec_max_abs(args.n, x, finite);
            denom = static_cast<double>(args.n) * DBL_EPSILON * (args.norm_a_inf * max_x + max_b);
            ++outer;
            lane.restart(args, r_down);
        } else {
            lane.step(args, finished);
        }
    }
};

struct ZmxpPcgWaveLane : ZmxpKrylovLane {
    std::vector<ozaki_complex64_t> r_cg, z, p, q, u;
    double rho = 0.0, initial_norm = 0.0, prev_norm = 0.0;
    int iteration = 0, budget = 0, stall = 0;

    void request_precondition(int n) {
        std::memcpy(z.data(), r_cg.data(), static_cast<size_t>(n) * sizeof(ozaki_complex64_t));
        in = z.data();
        op = ZmxpKrylovOp::Precondition;
    }

    void restart(const ZmxpKrylovWaveArgs &args, double down) {
        const size_t n = static_cast<size_t>(args.n);
        r_cg.resize(n); z.resize(n); p.resize(n); q.resize(n);
        u.assign(n, {0.0, 0.0});
        for (size_t i = 0; i < n; ++i) r_cg[i] = {r[i].re * down, r[i].im * down};
        initial_norm = prev_norm = zmxp_zvec_nrm2_scaled(args.n, r_cg.data());
        iteration = stall = 0;
        budget = args.max_iters - iters;
        request_precondition(args.n);
    }

    void step(const ZmxpKrylovWaveArgs &args, ZmxpKrylovOp finished) {
        const int n = args.n;
        if (finished == ZmxpKrylovOp::Precondition) {
            const double rho_new = zmxp_zvec_dot_herm(n, r_cg.data(), z.data()).re;
            if (!std::isfinite(rho_new) || !(rho_new > 0.0)) return;
            if (iteration == 0) {
                std::memcpy(p.data(), z.data(), static_cast<size_t>(n) * sizeof(ozaki_complex64_t));
            } else {
                const double beta = rho_new / rho;
                if (!std::isfinite(beta)) return;
                for (int i = 0; i < n; ++i) {
                    p[i].re = z[i].re + beta * p[i].re;
                    p[i].im = z[i].im + beta * p[i].im;
                }
            }
            rho = rho_new;
            in = p.data();
            out = q.data();
            op = ZmxpKrylovOp::Matvec;
            return;
        }

        const double pq = zmxp_zvec_dot_herm(n, p.data(), q.data()).re;
        if (!std::isfinite(pq) || !(pq > 0.0)) return;
        const double alpha = rho / pq;
        if (!std::isfinite(alpha)) return;
        zmxp_zvec_axpy_real(n, alpha, p.data(), u.data());
        zmxp_zvec_axpy_real(n, -alpha, q.data(), r_cg.data());
        ++iters;

        bool finite = true;
        const double max_rc = zmxp_zvec_max_abs(n, r_cg.data(), finite);
        if (!finite) return;
        const double est = denom > 0.0 ? ((max_rc * r_up) / denom) : (max_rc * r_up);
        if (est <= 0.05 * args.target || max_rc == 0.0 || iteration + 1 == budget) {
            add_correction(n, u.data());
            return;
        }
        if (iteration >= 4) {
            const double rn = zmxp_zvec_nrm2_scaled(n, r_cg.data());
            stall = rn > 0.75 * prev_norm ? stall + 1 : 0;
            prev_norm = rn;
            if ((iteration >= 5 && rn > 0.35 * initial_norm) || (iteration >= 6 && stall >= 3)) return;
        }
        ++iteration;
        request_precondition(n);
    }
};

struct ZmxpFgmresWaveLane : ZmxpKrylovLane {
    std::vector<ozaki_complex64_t> V, Z, H, sn, g, y, w;
    std::vector<double> cs;
    double beta = 0.0, prev_estimate = 0.0;
    int j = 0, capacity = 0, stall = 0;
    size_t h_ld = 0;

    void request_precondition(int n) {
        const size_t offset = static_cast<size_t>(j) * n;
        in = Z.data() + offset;
        std::memcpy(in, V.data() + offset, static_cast<size_t>(n) * sizeof(ozaki_complex64_t));
        op = ZmxpKrylovOp::Precondition;
    }

    void restart(const ZmxpKrylovWaveArgs &args, double down) {
        const size_t n = static_cast<size_t>(args.n);
        const int max_m = std::min(args.n, args.max_iters);
        h_ld = static_cast<size_t>(max_m) + 1;
        V.resize(h_ld * n);
        Z.resize(static_cast<size_t>(max_m) * n);
        for (size_t i = 0; i < n; ++i) {
            V[i] = {r[i].re * down, r[i].im * down};
        }
        beta = zmxp_zvec_nrm2_scaled(args.n, V.data());
        if (!std::isfinite(beta) || beta == 0.0) return;
        const double inv_beta = 1.0 / beta;
        for (size_t i = 0; i < n; ++i) {
            V[i].re *= inv_beta;
            V[i].im *= inv_beta;
        }
        capacity = std::min(args.max_iters - iters, max_m);
        w.resize(n); cs.resize(max_m); sn.resize(max_m); y.resize(max_m);
        H.assign(h_ld * static_cast<size_t>(max_m), {0.0, 0.0});
        g.assign(h_ld, {0.0, 0.0});
        g[0] = {beta, 0.0};
        j = stall = 0;
        prev_estimate = beta;
        request_precondition(args.n);
    }

    void finish_cycle(int n, int columns) {
        if (columns <= 0) return;
        for (int i = columns - 1; i >= 0; --i) {
            ozaki_complex64_t s = g[static_cast<size_t>(i)];
            for (int k = i + 1; k < columns; ++k) {
                const auto h = H[static_cast<size_t>(k) * h_ld + i];
                const auto v = y[static_cast<size_t>(k)];
                s.re -= (h.re * v.re - h.im * v.im);
                s.im -= (h.re * v.im + h.im * v.re);
            }
            const auto diag = H[static_cast<size_t>(i) * h_ld + i];
            if (!std::isfinite(diag.re) || !std::isfinite(diag.im) || (diag.re == 0.0 && diag.im == 0.0)) return;
            const auto v = zmxp_zdiv(s, diag);
            if (!std::isfinite(v.re) || !std::isfinite(v.im)) return;
            y[static_cast<size_t>(i)] = v;
        }
        std::fill(w.begin(), w.end(), ozaki_complex64_t{0.0, 0.0});
        for (int k = 0; k < columns; ++k) {
            zmxp_zvec_axpy(n, y[static_cast<size_t>(k)], Z.data() + static_cast<size_t>(k) * n, w.data());
        }
        add_correction(n, w.data());
    }

    void step(const ZmxpKrylovWaveArgs &args, ZmxpKrylovOp finished) {
        const int n = args.n;
        if (finished == ZmxpKrylovOp::Precondition) {
            out = w.data();
            op = ZmxpKrylovOp::Matvec;
            return;
        }

        auto *hj = H.data() + static_cast<size_t>(j) * h_ld;
        // Two passes of modified Gram-Schmidt preserve each lane's Hermitian dot order.
        for (int i = 0; i <= j; ++i) {
            const auto *vi = V.data() + static_cast<size_t>(i) * n;
            const auto h = zmxp_zvec_dot_herm(n, vi, w.data());
            hj[i] = h;
            zmxp_zvec_axpy(n, {-h.re, -h.im}, vi, w.data());
        }
        for (int i = 0; i <= j; ++i) {
            const auto *vi = V.data() + static_cast<size_t>(i) * n;
            const auto h = zmxp_zvec_dot_herm(n, vi, w.data());
            hj[i].re += h.re;
            hj[i].im += h.im;
            zmxp_zvec_axpy(n, {-h.re, -h.im}, vi, w.data());
        }
        const double h_next = zmxp_zvec_nrm2_scaled(n, w.data());
        hj[j + 1] = {h_next, 0.0};
        if (!std::isfinite(h_next)) return;
        if (h_next > 0.0 && j + 1 < capacity) {
            auto *next = V.data() + static_cast<size_t>(j + 1) * n;
            const double inverse = 1.0 / h_next;
            for (int i = 0; i < n; ++i) next[i] = {w[i].re * inverse, w[i].im * inverse};
        }

        for (int i = 0; i < j; ++i) {
            const double ci = cs[static_cast<size_t>(i)];
            const auto si = sn[static_cast<size_t>(i)];
            const auto a = hj[i], b = hj[i + 1];
            hj[i] = {ci * a.re + (si.re * b.re - si.im * b.im),
                     ci * a.im + (si.re * b.im + si.im * b.re)};
            hj[i + 1] = {-(si.re * a.re + si.im * a.im) + ci * b.re,
                         -(si.re * a.im - si.im * a.re) + ci * b.im};
        }
        const auto a = hj[j];
        const double abs_a = std::hypot(a.re, a.im);
        const double b_re = hj[j + 1].re;
        const double denom_g = std::hypot(abs_a, b_re);
        if (denom_g == 0.0 || !std::isfinite(denom_g)) {
            finish_cycle(n, j);
            return;
        }

        double cj = 0.0;
        ozaki_complex64_t sj = {1.0, 0.0};
        if (abs_a > 0.0) {
            cj = abs_a / denom_g;
            const double scale_s = b_re / (abs_a * denom_g);
            sj = {a.re * scale_s, a.im * scale_s};
            const double scale_r = denom_g / abs_a;
            hj[j] = {a.re * scale_r, a.im * scale_r};
        } else {
            hj[j] = {b_re, 0.0};
        }
        hj[j + 1] = {0.0, 0.0};
        cs[static_cast<size_t>(j)] = cj;
        sn[static_cast<size_t>(j)] = sj;

        const auto gj = g[static_cast<size_t>(j)];
        g[static_cast<size_t>(j)] = {cj * gj.re, cj * gj.im};
        g[static_cast<size_t>(j + 1)] = {-(sj.re * gj.re + sj.im * gj.im),
                                         -(sj.re * gj.im - sj.im * gj.re)};
        ++iters;
        const auto next = g[static_cast<size_t>(j + 1)];
        const double estimate = std::hypot(next.re, next.im);
        if (!std::isfinite(estimate)) return;
        const double hpl_estimate = denom > 0.0 ? ((estimate * r_up) / denom) : (estimate * r_up);
        const double hpl_rms = hpl_estimate / std::sqrt(static_cast<double>(std::max(1, n)));
        if (hpl_estimate <= 0.25 * args.target || hpl_rms <= 0.05 * args.target || h_next <= 1e-15 * beta) {
            finish_cycle(n, j + 1);
            return;
        }
        stall = estimate > 0.75 * prev_estimate ? stall + 1 : 0;
        prev_estimate = estimate;
        if ((j >= 5 && estimate > 0.25 * beta) || (j >= 6 && stall >= 3)) return;
        ++j;
        if (j == capacity) {
            finish_cycle(n, j);
        } else {
            request_precondition(n);
        }
    }
};

template <typename Lane>
static bool zmxp_stage1_krylov_wave(
    const ZmxpKrylovWaveArgs &args, bool chol, const ZmxpFactorView &fv, const int *ipiv,
    const ozaki_complex64_t *A, int lda, const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t *solution, int &max_iters, double &worst_hpl) {
    const size_t n = static_cast<size_t>(args.n);
    Lane lanes[kZmxpKrylovWave];
    std::vector<ozaki_complex64_t> x(n * kZmxpKrylovWave);
    std::vector<ozaki_complex64_t> input(n * kZmxpKrylovWave), output(n * kZmxpKrylovWave);
    std::vector<ozaki_complex64_t> rhs(n * kZmxpKrylovWave), partials;
    std::vector<ozaki_complex64_t> zeros(n * kZmxpKrylovWave, {0.0, 0.0});
    ZmxpR16WaveScratch trisolve;
    for (int c = 0; c < kZmxpKrylovWave; ++c) {
        lanes[c].begin(args.n, B + static_cast<size_t>(c) * ldb, x.data() + static_cast<size_t>(c) * n);
    }
    while (true) {
        Lane *solve[kZmxpKrylovWave], *matvec[kZmxpKrylovWave], *residual[kZmxpKrylovWave];
        int ns = 0, nm = 0, nr = 0;
        for (auto &lane : lanes) {
            switch (lane.op) {
            case ZmxpKrylovOp::InitialSolve:
            case ZmxpKrylovOp::Precondition: solve[ns++] = &lane; break;
            case ZmxpKrylovOp::Matvec: matvec[nm++] = &lane; break;
            case ZmxpKrylovOp::Residual: residual[nr++] = &lane; break;
            case ZmxpKrylovOp::Failed: return false;
            case ZmxpKrylovOp::Done: break;
            }
        }
        if (ns == 0 && nm == 0 && nr == 0) break;

        if (ns > 0) {
            ozaki_complex64_t *z[kZmxpKrylovWave];
            for (int c = 0; c < ns; ++c) z[c] = solve[c]->in;
            const bool ok = fv.res_mode == ZMXP_RES_BF16
                ? zmxp_trisolve_r16_wave<true>(args.n, fv, ipiv, chol, z, ns, trisolve)
                : zmxp_trisolve_r16_wave<false>(args.n, fv, ipiv, chol, z, ns, trisolve);
            if (!ok) return false;
            for (int c = 0; c < ns; ++c) solve[c]->advance(*solve[c], args);
        }
        if (nm > 0) {
            for (int c = 0; c < nm; ++c) {
                auto *dst = input.data() + static_cast<size_t>(c) * n;
                const auto *src = matvec[c]->in;
                if (args.scale_exp > 0) {
                    for (size_t i = 0; i < n; ++i) {
                        dst[i] = {src[i].re * args.scale_down, src[i].im * args.scale_down};
                    }
                } else {
                    std::memcpy(dst, src, n * sizeof(*dst));
                }
            }
            if (!zmxp_zresidual_wave(args.n, nm, chol, A, lda, input.data(), zeros.data(),
                                     args.n, output.data(), partials)) return false;
            const double post = args.scale_exp < 0 ? -args.scale_down : -1.0;
            for (int c = 0; c < nm; ++c) {
                const auto *src = output.data() + static_cast<size_t>(c) * n;
                auto *dst = matvec[c]->out;
                for (size_t i = 0; i < n; ++i) dst[i] = {src[i].re * post, src[i].im * post};
                matvec[c]->advance(*matvec[c], args);
            }
        }
        if (nr > 0) {
            for (int c = 0; c < nr; ++c) {
                const size_t offset = static_cast<size_t>(c) * n;
                std::memcpy(input.data() + offset, residual[c]->in, n * sizeof(ozaki_complex64_t));
                std::memcpy(rhs.data() + offset, residual[c]->b, n * sizeof(ozaki_complex64_t));
            }
            if (!zmxp_zresidual_wave(args.n, nr, chol, A, lda, input.data(), rhs.data(),
                                     args.n, output.data(), partials)) return false;
            for (int c = 0; c < nr; ++c) {
                std::memcpy(residual[c]->out, output.data() + static_cast<size_t>(c) * n,
                            n * sizeof(ozaki_complex64_t));
                residual[c]->advance(*residual[c], args);
            }
        }
    }
    // Publish all four columns, iteration counts and the worst error together.
    std::memcpy(solution, x.data(), x.size() * sizeof(ozaki_complex64_t));
    for (const auto &lane : lanes) {
        max_iters = std::max(max_iters, lane.iters);
        worst_hpl = std::max(worst_hpl, lane.hpl);
    }
    return true;
}
#endif

/* ============================================================================
 * 9. Unified Complex Three-Stage Adaptive Rocket Orchestrator
 * ============================================================================ */

#ifdef OZAKI_ENABLE_TEST_HOOKS
static thread_local int g_zmxp_accepted_krylov_waves;
#endif

static int solve_zmxp_common(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const ozaki_complex64_t *A, int lda,
    ozaki_complex64_t *B, int ldb,
    const ozaki_zmxp_options_t *opts, ozaki_zmxp_info_t *out_info,
    bool is_chol) try {
#ifdef OZAKI_ENABLE_TEST_HOOKS
    g_zmxp_accepted_krylov_waves = 0;
    g_zmxp_trtri_budget_skips_for_test = 0;
    g_zmxp_trtri_budget_retries_for_test = 0;
#endif
    const uint64_t t_total0 = ozaki_mtl_now_ns();
    if (out_info) std::memset(out_info, 0, sizeof(*out_info));

    if (!ctx || N < 0 || nrhs < 0) return -1;
    const int min_ld = (N > 0) ? N : 1;
    if (lda < min_ld || ldb < min_ld) return -1;

    ozaki_zmxp_options_t raw;
    if (opts) {
        raw = *opts;
    } else {
        ozaki_zmxp_options_init(&raw);
    }

    if (raw.stage1_prec < OZAKI_ZMXP_PREC_AUTO || raw.stage1_prec > OZAKI_ZMXP_PREC_FP8) return -1;
    if (raw.zgemm_mode < OZAKI_ZMXP_GEMM_AUTO || raw.zgemm_mode > OZAKI_ZMXP_GEMM_4M) return -1;
    const int stage2_s = (raw.stage2_s == 0) ? 10 : raw.stage2_s;
    const int stage3_s = (raw.stage3_s == 0) ? 18 : raw.stage3_s;
    const int max_krylov = (raw.max_krylov_iters == 0) ? 24 : raw.max_krylov_iters;
    const double target_hpl = (raw.target_hpl_err <= 0.0) ? 0.01 : raw.target_hpl_err;
    if (stage2_s < 8 || stage2_s > 16 ||
        stage3_s < 15 || stage3_s > OZAKI_Z2M_MAX_MODULI ||
        max_krylov < 1 || max_krylov > 64 ||
        raw.nb < 0 || raw.nb > 4096 ||
        !std::isfinite(target_hpl) ||
        (raw.disable_stage1 != 0 && raw.disable_stage1 != 1) ||
        (raw.disable_stage2 != 0 && raw.disable_stage2 != 1)) {
        return -1;
    }

    if (N == 0 || nrhs == 0) {
        if (out_info) {
            out_info->total_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total0);
            out_info->stage_used = 1;
        }
        return 0;
    }
    if (!A || !B) return -1;
    if (!zmxp_matrices_disjoint(A, N, N, lda, sizeof(ozaki_complex64_t),
                                B, N, nrhs, ldb, sizeof(ozaki_complex64_t))) {
        return -1;
    }

    ozaki_metal_zgemm_runtime_t rt = {};
    if (ozaki_metal_get_zgemm_runtime(ctx, &rt) != 0 || !rt.dev || !rt.queue) return -1;

    int req_prec = raw.stage1_prec;
    if (req_prec == OZAKI_ZMXP_PREC_AUTO) {
        req_prec = zmxp_parse_prec_env();
    }

    bool allow_3m = (raw.zgemm_mode != OZAKI_ZMXP_GEMM_4M);
    if (raw.zgemm_mode == OZAKI_ZMXP_GEMM_AUTO) {
        allow_3m = zmxp_parse_bool_env("OZAKI_ZMXP_3M", true);
    }

    ozaki_zmxp_info_t info = {};

    const auto run_stage23 = [&](bool skip_stage2, bool from_stage1, int reason, bool budget_fallback = false) -> int {
        ozaki_zir_options_t ir_opts;
        ozaki_zir_options_init(&ir_opts);
        ir_opts.solver_opts = raw.solver_opts;
        if (budget_fallback) {
            auto &trailing = ir_opts.solver_opts.trailing_backend;
            if (opts && trailing == OZAKI_BACKEND_METAL) return -2;
            if (trailing == OZAKI_BACKEND_AUTO || trailing == OZAKI_BACKEND_METAL) {
                const int panel = ir_opts.solver_opts.panel_backend;
                trailing = panel != OZAKI_BACKEND_AUTO ? panel
                    : (ozaki_cpu_sme_neon_available() ? OZAKI_BACKEND_CPU_SME_NEON : OZAKI_BACKEND_CPU_NEON);
            }
        }
        ozaki_metal_ctx_t *stage_ctx = budget_fallback ? nullptr : ctx;
        ir_opts.s_factor = skip_stage2 ? stage3_s : stage2_s;
        ir_opts.s_fallback = stage3_s;
        ir_opts.max_iters = skip_stage2 ? 4 : 10;
        ir_opts.target_hpl_err = target_hpl;
        ir_opts.use_gpu_residual = 0;

        ozaki_zir_info_t ir_info = {};
        const int rc = is_chol
            ? ozaki_metal_zposv_ir(stage_ctx, N, nrhs, A, lda, B, ldb, &ir_opts, &ir_info)
            : ozaki_metal_zgesv_ir(stage_ctx, N, nrhs, A, lda, B, ldb, &ir_opts, &ir_info);

        info.escalate_reason = reason;
        if (skip_stage2) {
            info.stage_used = 3;
            info.stage3_ms = ir_info.total_ms;
            info.escalated_1_to_2 = 0;
            info.escalated_2_to_3 = 0;
        } else {
            info.escalated_1_to_2 = from_stage1 ? 1 : 0;
            if (ir_info.fell_back_full_s) {
                info.stage_used = 3;
                info.escalated_2_to_3 = 1;
                info.stage2_ms = std::max(0.0, ir_info.total_ms - ir_info.fallback_ms);
                info.stage3_ms = ir_info.fallback_ms;
            } else {
                info.stage_used = 2;
                info.escalated_2_to_3 = 0;
                info.stage2_ms = ir_info.total_ms;
                info.stage3_ms = 0.0;
            }
        }
        info.final_hpl_err = ir_info.final_hpl_err;
        if (info.stage1_prec_used == 0) {
            info.gpu_trailing_ms = ir_info.factor_profile.gpu_trailing_ms;
            info.cpu_panel_ms = ir_info.factor_profile.cpu_panel_ms;
            info.cpu_trsm_ms = ir_info.factor_profile.cpu_trsm_ms;
            info.cpu_swap_ms = ir_info.factor_profile.cpu_swap_ms;
            info.lookahead_overlap_ms = ir_info.factor_profile.lookahead_overlap_ms;
        }
        info.total_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total0);
        if (out_info) *out_info = info;
        return rc;
    };

    if (req_prec == OZAKI_ZMXP_PREC_STAGE3_ONLY || (raw.disable_stage1 && raw.disable_stage2)) {
        return run_stage23(true, false, OZAKI_ZMXP_ESCALATE_FORCED);
    }
    if (req_prec == OZAKI_ZMXP_PREC_STAGE2_ONLY || raw.disable_stage1) {
        return run_stage23(false, false, OZAKI_ZMXP_ESCALATE_FORCED);
    }

    /* Fast O(1) 64-sample pre-check before touching workspace. */
    int exp_est = 0;
    bool have_est = false, sample_bad_hpd = false;
    if (!zmxp_sample_exp_est(N, A, lda, is_chol, exp_est, have_est, sample_bad_hpd)) {
        const int rsn = (is_chol && sample_bad_hpd)
            ? OZAKI_ZMXP_ESCALATE_NON_HPD_RETRY : OZAKI_ZMXP_ESCALATE_RANGE_PREFLIGHT;
        return run_stage23(raw.disable_stage2 != 0, true, rsn);
    }

    /* Resolve Metal 4 pipelines & active Stage 1 precision. */
    std::shared_ptr<ZmxpMetalPipelines> pipes = zmxp_get_pipelines(rt);
    if (!pipes) {
        return run_stage23(raw.disable_stage2 != 0, true, OZAKI_ZMXP_ESCALATE_FACTOR_GUARD);
    }

    int active_prec = OZAKI_ZMXP_PREC_FP16;
    if (req_prec == OZAKI_ZMXP_PREC_FP32) {
        active_prec = OZAKI_ZMXP_PREC_FP32;
    } else if (req_prec == OZAKI_ZMXP_PREC_BF16) {
        if (zmxp_ensure_bf16(*pipes, rt)) {
            active_prec = OZAKI_ZMXP_PREC_BF16;
        } else {
            active_prec = OZAKI_ZMXP_PREC_FP16;
        }
    } else if (req_prec == OZAKI_ZMXP_PREC_FP8) {
        if (zmxp_ensure_fp8(*pipes, rt)) {
            active_prec = OZAKI_ZMXP_PREC_FP8;
        } else {
            active_prec = OZAKI_ZMXP_PREC_FP16;
        }
    } else {
        active_prec = OZAKI_ZMXP_PREC_FP16;
    }

    /* Decide 2-byte resident trailing (1.07 GB @ 16K!) vs FP32 planar trailing (2.15 GB).
     * Default AUTO activates 2B resident for N >= 2048 when active_prec is FP16 or BF16;
     * explicit OZAKI_ZMXP_RESIDENT=f16|bf16 enables for N >= 128; f32 forces FP32 planar. */
    const int env_res = zmxp_parse_resident_env();
    int res_mode = ZMXP_RES_F32;
    if (env_res == 0) {
        if (N >= 2048 && active_prec == OZAKI_ZMXP_PREC_FP16) {
            res_mode = ZMXP_RES_F16;
        } else if (N >= 2048 && active_prec == OZAKI_ZMXP_PREC_BF16 && is_chol) {
            res_mode = ZMXP_RES_BF16;
        }
    } else if (env_res == 2) {
        if (N >= 128 && active_prec == OZAKI_ZMXP_PREC_FP16) res_mode = ZMXP_RES_F16;
    } else if (env_res == 3) {
        if (N >= 128 && active_prec == OZAKI_ZMXP_PREC_BF16) res_mode = ZMXP_RES_BF16;
    }

    const bool large_problem = N >= 24 * 1024;
    const auto profile = ozaki_metal_resource_profile(ctx);
    const uint64_t work_limit = ozaki_mtl_profile_working_set_limit(
        rt.dev.recommendedMaxWorkingSetSize, profile, UINT64_MAX);
    const uint64_t plane_threshold = ozaki_mtl_profile_idle_plane_limit(profile);
    const uint64_t elements = static_cast<uint64_t>(N) * N;
    const bool large_balanced_matrix = profile == OZAKI_RESOURCE_PROFILE_BALANCED &&
        elements >= plane_threshold / sizeof(ozaki_complex64_t);
    const bool profile_mapped = large_balanced_matrix ||
        (profile == OZAKI_RESOURCE_PROFILE_BACKGROUND && elements >= plane_threshold / (2 * sizeof(uint16_t)));
    const uint64_t idle_limit = large_balanced_matrix ? 0 : plane_threshold;

    /* Acquire reusable planar workspace & run FUSED 1-pass scan + pack! */
    const uint64_t tf0 = ozaki_mtl_now_ns();
    std::unique_ptr<ZmxpWorkspace> ws = zmxp_acquire_workspace(rt.dev, idle_limit);
    if (!ws) {
        if (large_problem) return -2;
        return run_stage23(raw.disable_stage2 != 0, true, OZAKI_ZMXP_ESCALATE_FACTOR_GUARD);
    }

    const auto configure_scratch = [&] {
        uint64_t limit = work_limit;
        if (work_limit != UINT64_MAX) {
            const uint64_t used = 2 * (ws->arena.plane_bytes + ws->arena16.plane_bytes + ws->arena16.diag_bytes);
            limit = used < work_limit ? work_limit - used : 0;
        }
#ifdef OZAKI_ENABLE_TEST_HOOKS
        limit = std::min(limit, g_zmxp_scratch_limit_for_test);
#endif
        ws->scratch.apply_work_limit(limit);
    };

    const double est_scale_down = std::ldexp(1.0, -exp_est);
    ZmxpPreflightResult pf = {};
    if (res_mode != ZMXP_RES_F32) {
        ws->arena.release();
        const bool map_planes = (large_problem || profile_mapped) && req_prec != OZAKI_ZMXP_PREC_FP8;
        const auto status = ws->arena16.ensure(rt.dev, N, map_planes, work_limit);
        // A larger GPU arena cannot remedy a budget rejection.
        if (status == ZmxpArenaStatus::WorkspaceLimit) {
            ws.reset();
            return run_stage23(raw.disable_stage2 != 0, false, OZAKI_ZMXP_ESCALATE_FACTOR_GUARD, true);
        }
        if (large_problem && status == ZmxpArenaStatus::AllocationFailure) return -2;
        if (status != ZmxpArenaStatus::Ready) res_mode = ZMXP_RES_F32;
    }
    if (res_mode != ZMXP_RES_F32) {
        const bool is_bf16 = (res_mode == ZMXP_RES_BF16);
        pf = zmxp_scan_and_pack_f64_to_planar16(
            N, A, lda, ws->arena16.re, ws->arena16.im, ws->arena16.diag_r, ws->arena16.diag_i,
            ws->arena16.ld, est_scale_down, is_chol, is_bf16);
    } else {
        ws->arena16.release();
        const auto status = ws->arena.ensure(rt.dev, N, work_limit);
        if (status == ZmxpArenaStatus::WorkspaceLimit) {
            ws.reset();
            return run_stage23(raw.disable_stage2 != 0, false, OZAKI_ZMXP_ESCALATE_FACTOR_GUARD, true);
        }
        if (large_problem && status == ZmxpArenaStatus::AllocationFailure) return -2;
        if (status != ZmxpArenaStatus::Ready) {
            ws.reset();
            return run_stage23(raw.disable_stage2 != 0, true, OZAKI_ZMXP_ESCALATE_FACTOR_GUARD);
        }
        pf = zmxp_scan_and_pack_f64_to_planar(
            N, A, lda, ws->arena.re, ws->arena.im, ws->arena.ld, est_scale_down, is_chol);
    }

    configure_scratch();
    if (pf.has_nonfinite || !(pf.max_abs > 0.0) || !(pf.min_nz > 0.0) || pf.min_nz > pf.max_abs ||
        (is_chol && pf.has_bad_hpd_diag)) {
        if (N >= 4096) ws.reset(); else zmxp_return_workspace(std::move(ws));
        const int rsn = (is_chol && pf.has_bad_hpd_diag && !pf.has_nonfinite)
            ? OZAKI_ZMXP_ESCALATE_NON_HPD_RETRY : OZAKI_ZMXP_ESCALATE_RANGE_PREFLIGHT;
        return run_stage23(raw.disable_stage2 != 0, true, rsn);
    }

    int exp_max = 0, exp_min_nz = 0;
    (void)std::frexp(pf.max_abs, &exp_max);
    (void)std::frexp(pf.min_nz, &exp_min_nz);
    if ((exp_max - exp_min_nz) > kZmxpMaxRangeBits ||
        exp_max > kZmxpMaxAbsExp || exp_max < -kZmxpMaxAbsExp) {
        if (N >= 4096) ws.reset(); else zmxp_return_workspace(std::move(ws));
        return run_stage23(raw.disable_stage2 != 0, true, OZAKI_ZMXP_ESCALATE_RANGE_PREFLIGHT);
    }

    int scale_exp = exp_est;
    auto compute_exact_scale_exp = [&]() -> int {
        int se = exp_max;
        if (is_chol) {
            const int kh = (exp_max >= 0) ? (exp_max / 2) : -((-exp_max + 1) / 2);
            se = 2 * kh;
        }
        return se;
    };

    const int repack_tol = (res_mode == ZMXP_RES_F16) ? 4 : 16;
    if (!have_est || std::abs(exp_max - exp_est) > repack_tol) {
        scale_exp = compute_exact_scale_exp();
        const double exact_sd = std::ldexp(1.0, -scale_exp);
        if (!std::isfinite(exact_sd) || exact_sd == 0.0) {
            if (N >= 4096) ws.reset(); else zmxp_return_workspace(std::move(ws));
            return run_stage23(raw.disable_stage2 != 0, true, OZAKI_ZMXP_ESCALATE_RANGE_PREFLIGHT);
        }
        if (res_mode != ZMXP_RES_F32) {
            zmxp_repack_f64_to_planar16(
                N, A, lda, ws->arena16.re, ws->arena16.im, ws->arena16.diag_r, ws->arena16.diag_i,
                ws->arena16.ld, exact_sd, is_chol, res_mode == ZMXP_RES_BF16);
        } else {
            zmxp_repack_f64_to_planar(N, A, lda, ws->arena.re, ws->arena.im, ws->arena.ld, exact_sd, is_chol);
        }
    }
    const double scale_down = std::ldexp(1.0, -scale_exp);
    info.stage1_prec_used = active_prec;

    std::vector<int> ipiv;
    if (!is_chol) {
        try {
            ipiv.resize(static_cast<size_t>(N), 0);
        } catch (...) {
            return -2;
        }
    }

    ZmxpStage1Timings tm = {};
    const auto factor_stage1 = [&] {
        if (res_mode != ZMXP_RES_F32) {
            const bool is_bf16 = (res_mode == ZMXP_RES_BF16);
            return is_chol
                ? zmxp_stage1_chol_factor_r16(rt, *pipes, is_bf16, allow_3m, raw.nb, N, *ws, tm)
                : zmxp_stage1_lu_factor_r16(rt, *pipes, is_bf16, allow_3m, raw.nb, N, *ws, ipiv.data(), tm);
        }
        return is_chol
            ? zmxp_stage1_chol_factor(rt, *pipes, active_prec, allow_3m, raw.nb, N, *ws, tm)
            : zmxp_stage1_lu_factor(rt, *pipes, active_prec, allow_3m, raw.nb, N, *ws, ipiv.data(), tm);
    };
    const auto factor_with_scratch_retry = [&] {
        auto &scratch = ws->scratch;
        const int rc = factor_stage1();
        if (rc != -2 || !scratch.limit_hit || (!scratch.buf_wr && !scratch.buf_wr2)) return rc;
        // An earlier panel admitted W, but later packing needs its space.
        // The factor call has drained its commands. Restart with CTRSM from the caller's original A.
#ifdef OZAKI_ENABLE_TEST_HOOKS
        ++g_zmxp_trtri_budget_retries_for_test;
#endif
        scratch.release();
        scratch.limit_hit = false;
        scratch.trtri_disabled = true;
        if (res_mode != ZMXP_RES_F32) {
            zmxp_repack_f64_to_planar16(
                N, A, lda, ws->arena16.re, ws->arena16.im, ws->arena16.diag_r, ws->arena16.diag_i,
                ws->arena16.ld, scale_down, is_chol, res_mode == ZMXP_RES_BF16);
        } else {
            zmxp_repack_f64_to_planar(N, A, lda, ws->arena.re, ws->arena.im, ws->arena.ld, scale_down, is_chol);
        }
        std::fill(ipiv.begin(), ipiv.end(), 0);
        tm = {};
        return factor_stage1();
    };
    int fact_rc = factor_with_scratch_retry();
    if (res_mode != ZMXP_RES_F32 && fact_rc == 2) {
        /* 2-byte range overflow/non-finite -> seamlessly retry on FP32 planar Stage 1! */
        if (work_limit != UINT64_MAX) ws->scratch.release();
        res_mode = ZMXP_RES_F32;
        ws->arena16.release();
        const auto status = ws->arena.ensure(rt.dev, N, work_limit);
        if (status == ZmxpArenaStatus::WorkspaceLimit) {
            ws.reset();
            return run_stage23(raw.disable_stage2 != 0, true, OZAKI_ZMXP_ESCALATE_FACTOR_GUARD, true);
        }
        if (large_problem && status == ZmxpArenaStatus::AllocationFailure) return -2;
        if (status != ZmxpArenaStatus::Ready) {
            ws.reset();
            return run_stage23(raw.disable_stage2 != 0, true, OZAKI_ZMXP_ESCALATE_FACTOR_GUARD);
        }
        configure_scratch();
        zmxp_repack_f64_to_planar(N, A, lda, ws->arena.re, ws->arena.im, ws->arena.ld, scale_down, is_chol);
        if (!is_chol) std::fill(ipiv.begin(), ipiv.end(), 0);
        tm = {};
        fact_rc = factor_with_scratch_retry();
    }

    if (fact_rc == -2 && ws->scratch.limit_hit) {
        ws.reset();
        return run_stage23(raw.disable_stage2 != 0, true, OZAKI_ZMXP_ESCALATE_FACTOR_GUARD, true);
    }
    info.stage1_factor_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tf0);
    info.gpu_trailing_ms = tm.gpu_trailing_ms;
    info.cpu_panel_ms = tm.cpu_panel_ms;
    info.cpu_trsm_ms = tm.cpu_trsm_ms;
    info.cpu_swap_ms = tm.cpu_swap_ms;
    info.lookahead_overlap_ms = tm.lookahead_overlap_ms;
    info.gpu_3m_calls = tm.gpu_3m_calls;
    info.gpu_4m_calls = tm.gpu_4m_calls;

    if (fact_rc < 0) {
        // Let the arena go on allocation failure instead of putting it back in the cache.
        if (fact_rc != -2) zmxp_return_workspace(std::move(ws));
        return fact_rc;
    }
    if (fact_rc > 0) {
        if (N >= 4096) ws.reset(); else zmxp_return_workspace(std::move(ws));
        ipiv.clear();
        ipiv.shrink_to_fit();
        const int rsn = is_chol ? OZAKI_ZMXP_ESCALATE_NON_HPD_RETRY : OZAKI_ZMXP_ESCALATE_FACTOR_GUARD;
        return run_stage23(raw.disable_stage2 != 0, true, rsn);
    }

    /* Stage 1 True-FP64 Complex Precision Recovery (FGMRES-IR / PCG-IR). */
    const uint64_t tk0 = ozaki_mtl_now_ns();
    const size_t n_sz = static_cast<size_t>(N);
    const size_t nrhs_sz = static_cast<size_t>(nrhs);
    std::vector<ozaki_complex64_t> x_sol;
    std::vector<ozaki_complex64_t> zeros;
    try {
        x_sol.resize(n_sz * nrhs_sz, {0.0, 0.0});
        zeros.resize(n_sz, {0.0, 0.0});
    } catch (...) {
        return -2;
    }

    ZmxpFactorView fv;
    fv.res_mode = res_mode;
    if (res_mode != ZMXP_RES_F32) {
        fv.ld     = ws->arena16.ld;
        fv.Ar_16  = ws->arena16.re;
        fv.Ai_16  = ws->arena16.im;
        fv.diag_r = ws->arena16.diag_r;
        fv.diag_i = ws->arena16.diag_i;
    } else {
        fv.ld     = ws->arena.ld;
        fv.Ar_f32 = ws->arena.re;
        fv.Ai_f32 = ws->arena.im;
    }

    double worst_hpl = 0.0;
    int max_col_iters = 0;
    int krylov_fail_reason = 0;
    const double eff_target_hpl = (N < 100)
        ? std::max(target_hpl, 1.0 / static_cast<double>(N))
        : target_hpl;

    int c = 0;
#if defined(__APPLE__) && defined(__aarch64__)
    int next_wave = 0;
    const bool batch = N >= 1024 && req_prec != OZAKI_ZMXP_PREC_FP8 &&
                 active_prec != OZAKI_ZMXP_PREC_FP8 &&
                 (res_mode == ZMXP_RES_F16 || res_mode == ZMXP_RES_BF16);
    const ZmxpKrylovWaveArgs wave_args{N, scale_exp, max_krylov, scale_down, pf.norm_a_inf, eff_target_hpl};
#endif
    for (; c < nrhs; ++c) {
        const ozaki_complex64_t *bc = B + static_cast<size_t>(c) * static_cast<size_t>(ldb);
        ozaki_complex64_t *xc = x_sol.data() + static_cast<size_t>(c) * n_sz;
#if defined(__APPLE__) && defined(__aarch64__)
        if (batch && c >= next_wave && nrhs - c >= kZmxpKrylovWave) {
            next_wave = c + kZmxpKrylovWave;
            bool accepted = false;
            try {
                accepted = is_chol
                    ? zmxp_stage1_krylov_wave<ZmxpPcgWaveLane>(
                          wave_args, true, fv, nullptr, A, lda, bc, ldb, xc, max_col_iters, worst_hpl)
                    : zmxp_stage1_krylov_wave<ZmxpFgmresWaveLane>(
                          wave_args, false, fv, ipiv.data(), A, lda, bc, ldb, xc, max_col_iters, worst_hpl);
            } catch (const std::bad_alloc &) {
                // The wave owns all scratch. Retry its columns with scalar workspaces.
            } catch (const std::length_error &) {
                // A batch allocation can exceed the vector capacity before a scalar one does.
            }
            if (accepted) {
#ifdef OZAKI_ENABLE_TEST_HOOKS
                ++g_zmxp_accepted_krylov_waves;
#endif
                c += kZmxpKrylovWave - 1;
                continue;
            }
        }
#endif
        int col_iters = 0;
        double col_hpl = INFINITY;
        const int krc = is_chol
            ? zmxp_stage1_pcg_ir_col(
                  N, A, lda, fv,
                  scale_exp, scale_down, pf.norm_a_inf,
                  bc, xc, max_krylov, eff_target_hpl, col_iters, col_hpl, zeros)
            : zmxp_stage1_fgmres_ir_col(
                  N, A, lda, fv, ipiv.data(),
                  scale_exp, scale_down, pf.norm_a_inf,
                  bc, xc, max_krylov, eff_target_hpl, col_iters, col_hpl, zeros);
        // The scalar retry can also run out of residual scratch. The caller
        // still owns its original RHS until all columns are certified.
        if (krc < 0) return krc;
        if (col_iters > max_col_iters) max_col_iters = col_iters;
        if (krc != 0 || !(col_hpl <= eff_target_hpl)) {
            krylov_fail_reason = (krc > 0) ? krc : OZAKI_ZMXP_ESCALATE_KRYLOV_NONCONVERGED;
            break;
        }
        if (col_hpl > worst_hpl) worst_hpl = col_hpl;
    }
    info.stage1_krylov_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tk0);
    info.krylov_iters = max_col_iters;

    if (krylov_fail_reason != 0) {
        /* Release large arena BEFORE Stage 2 allocates its 4.3 GB FP64 working copy! */
        if (N >= 4096) ws.reset(); else zmxp_return_workspace(std::move(ws));
        ipiv.clear(); ipiv.shrink_to_fit();
        x_sol.clear(); x_sol.shrink_to_fit();
        zeros.clear(); zeros.shrink_to_fit();
        return run_stage23(raw.disable_stage2 != 0, true, krylov_fail_reason);
    }

    zmxp_return_workspace(std::move(ws));

    for (int c = 0; c < nrhs; ++c) {
        std::memcpy(B + static_cast<size_t>(c) * static_cast<size_t>(ldb),
                    x_sol.data() + static_cast<size_t>(c) * n_sz,
                    n_sz * sizeof(ozaki_complex64_t));
    }
    info.stage_used = 1;
    info.escalated_1_to_2 = 0;
    info.escalated_2_to_3 = 0;
    info.escalate_reason = OZAKI_ZMXP_ESCALATE_NONE;
    info.final_hpl_err = worst_hpl;
    info.total_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total0);
    if (out_info) *out_info = info;
    return 0;
} catch (const std::bad_alloc &) {
    return -2;
} catch (const std::length_error &) {
    return -2;
}

} /* anonymous namespace */

/* ============================================================================
 * Public C API
 * ============================================================================ */

void ozaki_zmxp_options_init(ozaki_zmxp_options_t *opts) {
    if (!opts) return;
    std::memset(opts, 0, sizeof(*opts));
    opts->stage1_prec      = OZAKI_ZMXP_PREC_AUTO;
    opts->stage2_s         = 10;
    opts->stage3_s         = 18;
    opts->max_krylov_iters = 24;
    opts->nb               = 0;
    opts->disable_stage1   = 0;
    opts->target_hpl_err   = 0.01;
    opts->disable_stage2   = 0;
    opts->zgemm_mode       = OZAKI_ZMXP_GEMM_AUTO;
    ozaki_zsolver_options_init(&opts->solver_opts);
    opts->solver_opts.nb   = 0;
}

int ozaki_metal_zgesv_mxp(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const ozaki_complex64_t *A, int lda,
    ozaki_complex64_t *B, int ldb,
    const ozaki_zmxp_options_t *opts, ozaki_zmxp_info_t *out_info) {
    return solve_zmxp_common(ctx, N, nrhs, A, lda, B, ldb, opts, out_info, false);
}

int ozaki_metal_zposv_mxp(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const ozaki_complex64_t *A, int lda,
    ozaki_complex64_t *B, int ldb,
    const ozaki_zmxp_options_t *opts, ozaki_zmxp_info_t *out_info) {
    return solve_zmxp_common(ctx, N, nrhs, A, lda, B, ldb, opts, out_info, true);
}

void ozaki_zmxp_trim_workspace(ozaki_metal_ctx_t *ctx) {
    id<MTLDevice> device = ctx ? ozaki_metal_get_device(ctx) : nil;
    std::lock_guard<std::mutex> lk(g_zmxp_ws_mutex);
    if (!ctx) {
        g_zmxp_ws_pool.clear();
        return;
    }
    if (device) {
        g_zmxp_ws_pool.erase(reinterpret_cast<uintptr_t>((__bridge void *)device));
    }
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
extern "C" int ozaki_zmxp_scratch_limit_for_test(uint64_t bytes, int *retries) {
    g_zmxp_scratch_limit_for_test = bytes;
    if (retries) *retries = g_zmxp_trtri_budget_retries_for_test;
    return g_zmxp_trtri_budget_skips_for_test;
}

extern "C" int ozaki_zmxp_accepted_krylov_waves_for_test(void) {
    return g_zmxp_accepted_krylov_waves;
}

extern "C" int ozaki_zmxp_mapped_workspace_for_test(ozaki_metal_ctx_t *ctx) {
    id<MTLDevice> device = ctx ? ozaki_metal_get_device(ctx) : nil;
    if (!device) return 0;
    ozaki_zmxp_trim_workspace(ctx);
    auto ws = zmxp_acquire_workspace(device);
    if (!ws) return 0;
    auto &arena = ws->arena16;
    constexpr int n = 128;
    if (arena.ensure(device, n, false) != ZmxpArenaStatus::Ready ||
        arena.mapped_planes || !arena.mem_r || !arena.mem_i) return 0;
    __weak id<MTLBuffer> heap_r = arena.buf_r, heap_i = arena.buf_i;
    if (arena.ensure(device, n, true) != ZmxpArenaStatus::Ready ||
        !arena.mapped_planes || arena.mem_r || arena.mem_i || heap_r || heap_i) return 0;
    __weak id<MTLBuffer> mapped_r = arena.buf_r, mapped_i = arena.buf_i;
    if (arena.ensure(device, n, false) != ZmxpArenaStatus::Ready ||
        arena.mapped_planes || !arena.mem_r || !arena.mem_i || mapped_r || mapped_i) return 0;
    if (arena.ensure(device, n, true) != ZmxpArenaStatus::Ready || !arena.mapped_planes) return 0;

    mapped_r = arena.buf_r;
    mapped_i = arena.buf_i;
    void *const re = arena.re;
    void *const im = arena.im;
    const size_t page_size = ozaki_mtl_host_page_size();
    if (msync(re, page_size, MS_SYNC) != 0 || msync(im, page_size, MS_SYNC) != 0) return 0;
    zmxp_return_workspace(std::move(ws));
    @autoreleasepool {
        if (!mapped_r || !mapped_i) return 0;
    }
    if (ozaki_metal_simulate_pressure_for_test(1) <= 0 || mapped_r || mapped_i) return 0;
    const bool re_unmapped = msync(re, page_size, MS_SYNC) == -1 && errno == ENOMEM;
    const bool im_unmapped = msync(im, page_size, MS_SYNC) == -1 && errno == ENOMEM;
    return re_unmapped && im_unmapped;
}

extern "C" int ozaki_zmxp_clamped_workers_for_test(void) {
    ZmxpCgetrfLeafTeamCtx panel = {};
    panel.bar.init(2);
    zmxp_cgetrf_leaf_team_worker(0, 1, &panel);
    ZmxpTriSolveTeamCtx tri = {};
    tri.bar.init(2);
    zmxp_trisolve_f32_team_worker(0, 1, &tri);
    ZmxpTriSolveR16TeamCtx tri16 = {};
    tri16.bar.init(2);
    zmxp_trisolve_r16_team_worker<false>(0, 1, &tri16);
    if (panel.entered_full_width || tri.entered_full_width || !tri16.clamped) return 0;
#if defined(__APPLE__) && defined(__aarch64__)
    const ZmxpFactorView factor = {};
    const ZmxpR16WaveRows x = {};
    ZmxpR16WaveTeam wave{0, 0, 0, 2, factor, x, false, 0, nullptr, nullptr, false, {}, {}};
    zmxp_r16_wave_team_worker<false>(0, 1, &wave);
    ZmxpResidualWave residual = {};
    residual.expected_workers = 2;
    zmxp_zresidual_wave_team(0, 1, &residual);
    if (!wave.failed || !residual.clamped) return 0;
#endif
    return 1;
}

extern "C" int ozaki_zmxp_thread_discipline_for_test(double *wait_cpu_ms) try {
    static_assert(alignof(ZmxpTeamBarrier) >= 128);
    static_assert(offsetof(ZmxpTeamBarrier, sense) >= 128);
    if (!wait_cpu_ms) return -1;
    *wait_cpu_ms = ozaki_mtl_test_barrier_wait_cpu_ms<ZmxpTeamBarrier>();
    return ozaki_mtl_test_team_width(kZmxpAllTeamMax, zmxp_run_team_or_gcd);
} catch (...) {
    return -1;
}

uint64_t ozaki_zmxp_cached_workspace_bytes_for_test(void) {
    std::lock_guard<std::mutex> lock(g_zmxp_ws_mutex);
    uint64_t bytes = 0;
    for (const auto &entry : g_zmxp_ws_pool) {
        const auto &ws = entry.second.idle;
        if (!ws) continue;
        bytes += zmxp_workspace_bytes(*ws);
    }
    return bytes;
}

/* ============================================================================
 * 10. Internal C-Callable Direct Kernel Test Hooks (non-ABI)
 * ============================================================================ */

extern "C" int ozaki_zmxp_bf16_supported_for_test(ozaki_metal_ctx_t *ctx) {
    if (!ctx) return -1;
    ozaki_metal_zgemm_runtime_t rt = {};
    if (ozaki_metal_get_zgemm_runtime(ctx, &rt) != 0 || !rt.dev || !rt.queue) return -1;
    auto pipes = zmxp_get_pipelines(rt);
    if (!pipes) return -1;
    return zmxp_ensure_bf16(*pipes, rt) ? 1 : 0;
}

extern "C" int ozaki_zmxp_fp8_supported_for_test(ozaki_metal_ctx_t *ctx) {
    if (!ctx) return -1;
    ozaki_metal_zgemm_runtime_t rt = {};
    if (ozaki_metal_get_zgemm_runtime(ctx, &rt) != 0 || !rt.dev || !rt.queue) return -1;
    auto pipes = zmxp_get_pipelines(rt);
    if (!pipes) return -1;
    return zmxp_ensure_fp8(*pipes, rt) ? 1 : 0;
}

/* Direct test hook for planar 3M/4M complex GEMM:
 *   conj_b==0: C = beta*C + sign * A * B  (A [M x K], B [K x N], C [M x N] ColMajor planar)
 *   conj_b==1: C = beta*C + sign * A * B^H (A [M x K], B [N x K], C [M x N] ColMajor planar)
 * Returns 0 on success, 1 if BF16 unsupported, <0 on error. */
extern "C" int ozaki_zmxp_gemm_planar_for_test(
    ozaki_metal_ctx_t *ctx, int prec, int use_3m, int conj_b,
    int M, int N, int K, float sign,
    const float *Ar, const float *Ai, int lda,
    const float *Br, const float *Bi, int ldb,
    float beta, float *Cr, float *Ci, int ldc,
    int *out_used_3m) {
    if (!ctx || M <= 0 || N <= 0 || K <= 0 || !Ar || !Ai || !Br || !Bi || !Cr || !Ci) return -1;
    const int min_ldb = conj_b ? N : K;
    if (lda < M || ldb < min_ldb || ldc < M) return -1;
    if (prec != OZAKI_ZMXP_PREC_FP16 && prec != OZAKI_ZMXP_PREC_BF16 &&
        prec != OZAKI_ZMXP_PREC_FP32 && prec != OZAKI_ZMXP_PREC_FP8) return -1;

    ozaki_metal_zgemm_runtime_t rt = {};
    if (ozaki_metal_get_zgemm_runtime(ctx, &rt) != 0 || !rt.dev || !rt.queue) return -1;
    auto pipes = zmxp_get_pipelines(rt);
    if (!pipes) return -1;
    if (prec == OZAKI_ZMXP_PREC_BF16 && !zmxp_ensure_bf16(*pipes, rt)) return 1;
    if (prec == OZAKI_ZMXP_PREC_FP8  && !zmxp_ensure_fp8(*pipes, rt))  return 1;

    float mr_a = 0.0f, mi_a = 0.0f, mr_b = 0.0f, mi_b = 0.0f;
    if (!zmxp_scan_planar_f32_rect(M, K, Ar, Ai, lda, mr_a, mi_a)) return -1;
    if (conj_b) {
        if (!zmxp_scan_planar_f32_rect(N, K, Br, Bi, ldb, mr_b, mi_b)) return -1;
    } else {
        if (!zmxp_scan_planar_f32_rect(K, N, Br, Bi, ldb, mr_b, mi_b)) return -1;
    }

    const ZmxpOpScale sc_a = zmxp_prepare_op_scale(use_3m != 0, prec, 1, mr_a, mi_a);
    const ZmxpOpScale sc_b = zmxp_prepare_op_scale(sc_a.use_3m, prec, conj_b ? 3 : 1, mr_b, mi_b);
    const bool do_3m = sc_a.use_3m && sc_b.use_3m;
    if (out_used_3m) *out_used_3m = do_3m ? 1 : 0;

    float a3 = 0.0f, a_rr = 0.0f, a_ii = 0.0f, a_ri = 0.0f, a_ir = 0.0f;
    if (do_3m) {
        a3 = static_cast<float>(static_cast<double>(sign) * std::ldexp(1.0, sc_a.e_r + sc_b.e_r));
        if (!std::isfinite(a3)) return -1;
    } else {
        if (!zmxp_compute_4m_alphas(sign, conj_b != 0, sc_a, sc_b, a_rr, a_ii, a_ri, a_ir)) return -1;
    }

    const int m_pad = ozaki_mtl_round_up_i(M, pipes->tile.gemm_sn);
    const int n_pad = ozaki_mtl_round_up_i(N, pipes->tile.gemm_sm);
    const int k_pad = ozaki_mtl_round_up_i(K, 32);
    const size_t elem_b = zmxp_prec_elem_bytes(prec);
    const size_t pl = do_3m ? 3u : 2u;
    const bool fused = zmxp_parse_bool_env("OZAKI_ZMXP_FUSED", true);

    @autoreleasepool {
        const size_t a_bytes = static_cast<size_t>(lda) * static_cast<size_t>(K) * sizeof(float);
        const size_t b_bytes = static_cast<size_t>(ldb) * static_cast<size_t>(conj_b ? K : N) * sizeof(float);
        const size_t c_bytes = static_cast<size_t>(ldc) * static_cast<size_t>(N) * sizeof(float);
        id<MTLBuffer> bAr = [rt.dev newBufferWithBytes:Ar length:a_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bAi = [rt.dev newBufferWithBytes:Ai length:a_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bBr = [rt.dev newBufferWithBytes:Br length:b_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bBi = [rt.dev newBufferWithBytes:Bi length:b_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCr = [rt.dev newBufferWithBytes:Cr length:c_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCi = [rt.dev newBufferWithBytes:Ci length:c_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> pA = [rt.dev newBufferWithLength:pl * static_cast<size_t>(m_pad) * static_cast<size_t>(k_pad) * elem_b
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> pB = [rt.dev newBufferWithLength:pl * static_cast<size_t>(n_pad) * static_cast<size_t>(k_pad) * elem_b
                                               options:MTLResourceStorageModeShared];
        if (!bAr || !bAi || !bBr || !bBi || !bCr || !bCi || !pA || !pB) return -2;

        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (!enc) return -1;
        bool ok = zmxp_encode_pack_trans(enc, *pipes, prec, bAr, bAi, lda, 0, 0,
                                         M, K, m_pad, k_pad, do_3m ? 1 : 0, sc_a.s_r, sc_a.s_i, pA);
        if (ok) {
            if (conj_b) {
                ok = zmxp_encode_pack_trans(enc, *pipes, prec, bBr, bBi, ldb, 0, 0,
                                            N, K, n_pad, k_pad, do_3m ? 3 : 0, sc_b.s_r, sc_b.s_i, pB);
            } else {
                ok = zmxp_encode_pack_copy(enc, *pipes, prec, bBr, bBi, ldb, 0, 0,
                                           N, K, n_pad, k_pad, do_3m ? 1 : 0, sc_b.s_r, sc_b.s_i, pB);
            }
        }
        if (ok) {
            if (do_3m) {
                ok = zmxp_encode_gemm_3m_dispatch(
                    enc, *pipes, prec, fused, pA, 0, m_pad, pB, 0, n_pad, 2,
                    bCr, bCi, ldc, 0, 0, M, N, m_pad, n_pad, k_pad, conj_b, a3, beta, 2);
            } else {
                ok = zmxp_encode_gemm_4m_dispatch(
                    enc, *pipes, prec, pA, 0, m_pad, pB, 0, n_pad,
                    bCr, bCi, ldc, 0, 0, M, N, m_pad, n_pad, k_pad, a_rr, a_ii, a_ri, a_ir, beta, 2);
            }
        }
        [enc endEncoding];
        if (!ok) return -1;
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        std::memcpy(Cr, bCr.contents, c_bytes);
        std::memcpy(Ci, bCi.contents, c_bytes);
        return 0;
    }
}

/* Direct test hook for lower-triangular planar 3M/4M CHERK:
 *   lower(C) = beta*lower(C) + sign * A * A^H (strict upper i < j untouched, Im(diag) = 0). */
extern "C" int ozaki_zmxp_cherk_lower_planar_for_test(
    ozaki_metal_ctx_t *ctx, int prec, int use_3m,
    int N, int K, float sign,
    const float *Ar, const float *Ai, int lda,
    float beta, float *Cr, float *Ci, int ldc,
    int *out_used_3m) {
    if (!ctx || N <= 0 || K <= 0 || !Ar || !Ai || !Cr || !Ci || lda < N || ldc < N) return -1;
    if (prec != OZAKI_ZMXP_PREC_FP16 && prec != OZAKI_ZMXP_PREC_BF16 &&
        prec != OZAKI_ZMXP_PREC_FP32 && prec != OZAKI_ZMXP_PREC_FP8) return -1;

    ozaki_metal_zgemm_runtime_t rt = {};
    if (ozaki_metal_get_zgemm_runtime(ctx, &rt) != 0 || !rt.dev || !rt.queue) return -1;
    auto pipes = zmxp_get_pipelines(rt);
    if (!pipes) return -1;
    if (prec == OZAKI_ZMXP_PREC_BF16 && !zmxp_ensure_bf16(*pipes, rt)) return 1;
    if (prec == OZAKI_ZMXP_PREC_FP8  && !zmxp_ensure_fp8(*pipes, rt))  return 1;

    float mr = 0.0f, mi = 0.0f;
    if (!zmxp_scan_planar_f32_rect(N, K, Ar, Ai, lda, mr, mi)) return -1;
    const ZmxpOpScale sc = zmxp_prepare_op_scale(use_3m != 0, prec, 2, mr, mi);
    if (out_used_3m) *out_used_3m = sc.use_3m ? 1 : 0;

    float a3 = 0.0f, h_rr = 0.0f, h_ii = 0.0f, h_ri = 0.0f, h_ir = 0.0f;
    if (sc.use_3m) {
        a3 = static_cast<float>(static_cast<double>(sign) * std::ldexp(1.0, 2 * sc.e_r));
        if (!std::isfinite(a3)) return -1;
    } else {
        if (!zmxp_compute_4m_alphas(sign, true, sc, sc, h_rr, h_ii, h_ri, h_ir)) return -1;
    }

    const int n_pad = ozaki_mtl_round_up_i(N, zmxp_herk_align(pipes->tile));
    const int k_pad = ozaki_mtl_round_up_i(K, 32);
    const size_t elem_b = zmxp_prec_elem_bytes(prec);
    const size_t pl = sc.use_3m ? 4u : 2u;

    @autoreleasepool {
        const size_t a_bytes = static_cast<size_t>(lda) * static_cast<size_t>(K) * sizeof(float);
        const size_t c_bytes = static_cast<size_t>(ldc) * static_cast<size_t>(N) * sizeof(float);
        id<MTLBuffer> bAr = [rt.dev newBufferWithBytes:Ar length:a_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bAi = [rt.dev newBufferWithBytes:Ai length:a_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCr = [rt.dev newBufferWithBytes:Cr length:c_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCi = [rt.dev newBufferWithBytes:Ci length:c_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> pA = [rt.dev newBufferWithLength:pl * static_cast<size_t>(n_pad) * static_cast<size_t>(k_pad) * elem_b
                                               options:MTLResourceStorageModeShared];
        if (!bAr || !bAi || !bCr || !bCi || !pA) return -2;

        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (!enc) return -1;
        bool ok = zmxp_encode_pack_trans(enc, *pipes, prec, bAr, bAi, lda, 0, 0,
                                         N, K, n_pad, k_pad, sc.mode, sc.s_r, sc.s_i, pA);
        if (ok) {
            if (sc.use_3m) {
                ok = zmxp_encode_cherk_3m_dispatch(enc, *pipes, prec, pA, 0, n_pad,
                                                   bCr, bCi, ldc, 0, 0, N, n_pad, k_pad, a3, beta, 2);
            } else {
                ok = zmxp_encode_cherk_4m_dispatch(enc, *pipes, prec, pA, 0, n_pad,
                                                   bCr, bCi, ldc, 0, 0, N, n_pad, k_pad, h_rr, h_ii, h_ir, beta, 2);
            }
        }
        [enc endEncoding];
        if (!ok) return -1;
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        std::memcpy(Cr, bCr.contents, c_bytes);
        std::memcpy(Ci, bCi.contents, c_bytes);
        return 0;
    }
}
#endif /* OZAKI_ENABLE_TEST_HOOKS */
