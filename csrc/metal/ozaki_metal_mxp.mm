#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include "ozaki_mxp.h"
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
#include <ctime>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <strings.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#if defined(__APPLE__) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

/* ============================================================================
 * 1. Timing, Alignment, Parameter Layouts & Safety Helpers
 * ============================================================================ */

static int mxp_hw_ncpu(void) {
    static const int n = []() {
        long c = sysconf(_SC_NPROCESSORS_ONLN);
        if (c < 1) return 1;
        return (c > 32) ? 32 : static_cast<int>(c);
    }();
    return n;
}

static int mxp_hw_perflevel0_cpus(void) {
    static const int n = []() {
        int val = 0;
        size_t sz = sizeof(val);
        if (sysctlbyname("hw.perflevel0.physicalcpu", &val, &sz, nullptr, 0) == 0 && val > 0) {
            return val;
        }
        return 0;
    }();
    return n;
}

enum MxpStorePrec {
    MXP_STORE_FP32 = 0,
    MXP_STORE_FP16 = 1,
    MXP_STORE_BF16 = 2
};

static inline size_t mxp_store_elem_bytes(MxpStorePrec sp) {
    return (sp == MXP_STORE_FP32) ? sizeof(float) : sizeof(uint16_t);
}

static inline uint16_t mxp_f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float mxp_bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

static inline uint16_t mxp_f32_to_f16_bits(float v) {
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const __fp16 h = static_cast<__fp16>(v);
    uint16_t b = 0;
    std::memcpy(&b, &h, sizeof(b));
    return b;
#else
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        const uint32_t half_b = 1u << (shift - 1);
        return static_cast<uint16_t>(sign | ((mant + half_b) >> shift));
    }
    const uint32_t r = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (r & 0x00800000u) {
        if (exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | ((exp + 1) << 10));
    }
    return static_cast<uint16_t>(sign | (exp << 10) | (r >> 13));
#endif
}

static inline float mxp_f16_bits_to_f32(uint16_t b) {
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    __fp16 h = 0;
    std::memcpy(&h, &b, sizeof(h));
    return static_cast<float>(h);
#else
    const uint32_t sign = static_cast<uint32_t>(b & 0x8000u) << 16;
    const uint32_t exp = (b >> 10) & 0x1Fu;
    const uint32_t mant = b & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            float f = std::ldexpf(static_cast<float>(mant), -24);
            return sign ? -f : f;
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
#endif
}

/* Exact host-side mirrors of csrc/metal/shaders/ozaki_mxp_gemm.metal structs. */
struct ozaki_mxp_pack_params_t {
    int32_t rows;
    int32_t cols;
    int32_t rows_pad;
    int32_t cols_pad;
    int32_t src_ld;
    int32_t src_row0;
    int32_t src_col0;
    float   scale;
};

struct ozaki_mxp_gemm_params_t {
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
    float   alpha_eff;
    float   beta;
    int32_t use_dyn_scale;
    int32_t pad1;
};

struct ozaki_mxp_gpu_scale_t {
    uint32_t max_bits;
    uint32_t bad_flag;
    float    scale_down;
    int32_t  shift_exp;
};

struct ozaki_mxp_laswp_params_t {
    uint32_t ld;
    uint32_t first_col;
    uint32_t first_col_count;
    uint32_t second_col;
    uint32_t column_count;
    uint32_t cycle_count;
};

struct ozaki_mxp_trsv_params_t {
    int32_t N;
    int32_t ld;
    int32_t k;
    int32_t kb;
    int32_t r_start;
    int32_t r_len;
    int32_t flags;
    int32_t pad0;
};

static_assert(sizeof(ozaki_mxp_pack_params_t) == 32, "ozaki_mxp_pack_params_t size mismatch");
static_assert(offsetof(ozaki_mxp_pack_params_t, rows) == 0, "pack.rows");
static_assert(offsetof(ozaki_mxp_pack_params_t, scale) == 28, "pack.scale");
static_assert(sizeof(ozaki_mxp_gemm_params_t) == 64, "ozaki_mxp_gemm_params_t size mismatch");
static_assert(offsetof(ozaki_mxp_gemm_params_t, M) == 0, "gemm.M");
static_assert(offsetof(ozaki_mxp_gemm_params_t, a_row_off) == 32, "gemm.a_row_off");
static_assert(offsetof(ozaki_mxp_gemm_params_t, alpha_eff) == 48, "gemm.alpha_eff");
static_assert(offsetof(ozaki_mxp_gemm_params_t, use_dyn_scale) == 56, "gemm.use_dyn_scale");
static_assert(sizeof(ozaki_mxp_gpu_scale_t) == 16, "ozaki_mxp_gpu_scale_t size mismatch");
static_assert(offsetof(ozaki_mxp_gpu_scale_t, bad_flag) == 4, "scale.bad_flag");
static_assert(offsetof(ozaki_mxp_gpu_scale_t, shift_exp) == 12, "scale.shift_exp");
static_assert(sizeof(ozaki_mxp_laswp_params_t) == 24, "ozaki_mxp_laswp_params_t size mismatch");
static_assert(offsetof(ozaki_mxp_laswp_params_t, cycle_count) == 20, "laswp.cycle_count");
static_assert(sizeof(ozaki_mxp_trsv_params_t) == 32, "ozaki_mxp_trsv_params_t size mismatch");
static_assert(offsetof(ozaki_mxp_trsv_params_t, flags) == 24, "trsv.flags");

static constexpr float  kMxpFp32PivotMin     = 1.0e-24f;
static constexpr float  kMxpFp32PivotMax     = 1.0e24f;
static constexpr int    kMxpMaxRangeBits     = 80;
static constexpr int    kMxpMaxAbsExp        = 960;
static constexpr int    kMxpPanelLeafBlock   = 64;
static constexpr int    kMxpTrsmLeftBlock    = 64;
static constexpr int    kMxpTrsmRightBlock   = 64;
static constexpr int    kMxpPotrfLeafBlock   = 64;
static constexpr int    kMxpSyrkLeafBlock    = 64;
static constexpr int    kMxpTrtriLeafBlock   = 64;
static constexpr int    kMxpPanelTeamMax     = 6;
static constexpr int    kMxpAllTeamMax       = 18;

static bool mxp_colmajor_span_bytes(int rows, int cols, int ld, size_t elem_bytes, size_t &out_bytes) {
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

static bool mxp_matrices_disjoint(
    const void *a, int am, int an, int lda, size_t a_elem,
    const void *b, int bm, int bn, int ldb, size_t b_elem) {
    size_t sa = 0, sb = 0;
    if (!mxp_colmajor_span_bytes(am, an, lda, a_elem, sa) ||
        !mxp_colmajor_span_bytes(bm, bn, ldb, b_elem, sb)) {
        return false;
    }
    if (sa == 0 || sb == 0) return true;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    if (a0 > UINTPTR_MAX - sa || b0 > UINTPTR_MAX - sb) return false;
    const uintptr_t a1 = a0 + sa;
    const uintptr_t b1 = b0 + sb;
    return !(a0 < b1 && b0 < a1);
}

static int mxp_parse_pos_env_int(const char *name, int min_v, int max_v) {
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

static int mxp_parse_prec_env(void) {
    const char *v = std::getenv("OZAKI_MXP_PREC");
    if (!v || v[0] == '\0' || strcasecmp(v, "auto") == 0) return OZAKI_MXP_PREC_AUTO;
    if (strcasecmp(v, "fp16") == 0 || strcasecmp(v, "half") == 0) return OZAKI_MXP_PREC_FP16;
    if (strcasecmp(v, "bf16") == 0 || strcasecmp(v, "bfloat") == 0) return OZAKI_MXP_PREC_BF16;
    if (strcasecmp(v, "fp32") == 0 || strcasecmp(v, "float") == 0) return OZAKI_MXP_PREC_FP32;
    if (strcasecmp(v, "fp8") == 0 || strcasecmp(v, "fp8e4m3") == 0 || strcasecmp(v, "e4m3") == 0) {
        return OZAKI_MXP_PREC_FP8;
    }
    if (strcasecmp(v, "stage2") == 0) return OZAKI_MXP_PREC_STAGE2_ONLY;
    if (strcasecmp(v, "stage3") == 0) return OZAKI_MXP_PREC_STAGE3_ONLY;
    return OZAKI_MXP_PREC_AUTO;
}

static bool mxp_parse_bool_env(const char *name, bool fallback) {
    const char *v = std::getenv(name);
    if (!v || v[0] == '\0') return fallback;
    if (std::strcmp(v, "1") == 0 || strcasecmp(v, "true") == 0 || strcasecmp(v, "on") == 0) return true;
    if (std::strcmp(v, "0") == 0 || strcasecmp(v, "false") == 0 || strcasecmp(v, "off") == 0) return false;
    return fallback;
}

static int mxp_run_gcd(int max_threads, ozaki_sme_team_fn fn, void *opaque) {
    const int nw = ozaki_cpu_limit_threads(std::min(max_threads, mxp_hw_ncpu()));
    if (nw <= 1) {
        fn(0, 1, opaque);
        return 1;
    }
    dispatch_apply(static_cast<size_t>(nw), DISPATCH_APPLY_AUTO, ^(size_t t) {
        fn(static_cast<int>(t), nw, opaque);
    });
    return nw;
}

struct MxpCountedTeam {
    ozaki_sme_team_fn fn;
    void *opaque;
    int actual_threads = 0;
};

static void mxp_counted_team_worker(int tid, int nthreads, void *opaque) {
    auto &team = *static_cast<MxpCountedTeam *>(opaque);
    if (tid == 0) team.actual_threads = nthreads;
    team.fn(tid, nthreads, team.opaque);
}

static int mxp_run_team_or_gcd(int max_threads, ozaki_sme_team_fn fn, void *opaque) {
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
            MxpCountedTeam team{fn, opaque};
            if (ozaki_sme_run_team(nw, mxp_counted_team_worker, &team) == 0 &&
                team.actual_threads > 0) {
                return team.actual_threads;
            }
        }
    }
    return mxp_run_gcd(limit, fn, opaque);
}

/* ============================================================================
 * 2. Thread-Safe Metal 4 MXP Pipeline Cache (FP32 / FP16 + Lazy BF16)
 * ============================================================================ */

static bool mxp_load_shader_src(const char *rt_lib_dir, std::string &out_src) {
    return !ozaki_mtl_find_shader_dir("ozaki_mxp_gemm.metal", rt_lib_dir, &out_src).empty();
}

struct MxpMetalPipelines {
    std::mutex bf16_mutex;
    std::mutex fp8_mutex;
    uint64_t registry_id = 0;
    int tile_sm = 64;
    int tile_sn = 64;
    int tile_nsg = 2;
    std::string shader_src;

    id<MTLComputePipelineState> pso_reduce_max_f32         = nil;
    id<MTLComputePipelineState> pso_finalize_scale_f32     = nil;
    id<MTLComputePipelineState> pso_finalize_scale_fp8_f32 = nil;
    id<MTLComputePipelineState> pso_laswp_f32              = nil;
    id<MTLComputePipelineState> pso_laswp_f16              = nil;
    id<MTLComputePipelineState> pso_pack_trans_f32         = nil;
    id<MTLComputePipelineState> pso_pack_trans_dyn_f32     = nil;
    id<MTLComputePipelineState> pso_pack_copy_f32          = nil;
    id<MTLComputePipelineState> pso_pack_copy_dyn_f32      = nil;
    id<MTLComputePipelineState> pso_pack_trans_f16         = nil;
    id<MTLComputePipelineState> pso_pack_trans_dyn_f16     = nil;
    id<MTLComputePipelineState> pso_pack_copy_f16          = nil;
    id<MTLComputePipelineState> pso_pack_copy_dyn_f16      = nil;
    id<MTLComputePipelineState> pso_pack_trans_f16_f16     = nil;
    id<MTLComputePipelineState> pso_pack_copy_f16_f16      = nil;
    id<MTLComputePipelineState> pso_gemm_f32               = nil;
    id<MTLComputePipelineState> pso_gemm_dyn_f32           = nil;
    id<MTLComputePipelineState> pso_gemm_dyn2_f32          = nil;
    id<MTLComputePipelineState> pso_gemm_f16               = nil;
    id<MTLComputePipelineState> pso_gemm_dyn_f16           = nil;
    id<MTLComputePipelineState> pso_gemm_dyn2_f16          = nil;
    id<MTLComputePipelineState> pso_gemm_f16_c16           = nil;
    id<MTLComputePipelineState> pso_syrk_f32               = nil;
    id<MTLComputePipelineState> pso_syrk_dyn_f32           = nil;
    id<MTLComputePipelineState> pso_syrk_f16               = nil;
    id<MTLComputePipelineState> pso_syrk_dyn_f16           = nil;
    id<MTLComputePipelineState> pso_syrk_f16_c16           = nil;
    id<MTLComputePipelineState> pso_gemm_dual_f16_c16      = nil;
    id<MTLComputePipelineState> pso_gemm_nn_dir_f16_c16    = nil;
    id<MTLComputePipelineState> pso_gemm_tn_dir_f16_c16    = nil;
    id<MTLComputePipelineState> pso_syrk_dir_f16_c16       = nil;
    id<MTLComputePipelineState> pso_trsv_diag_fwd_f32      = nil;
    id<MTLComputePipelineState> pso_trsv_diag_bwd_u_f32    = nil;
    id<MTLComputePipelineState> pso_trsv_diag_bwd_lt_f32   = nil;
    id<MTLComputePipelineState> pso_trsv_gemv_sub_f32      = nil;
    id<MTLComputePipelineState> pso_trsv_trans_dot_f32     = nil;
    id<MTLComputePipelineState> pso_trsv_diag_fwd_f16      = nil;
    id<MTLComputePipelineState> pso_trsv_diag_bwd_u_f16    = nil;
    id<MTLComputePipelineState> pso_trsv_diag_bwd_lt_f16   = nil;
    id<MTLComputePipelineState> pso_trsv_gemv_sub_f16      = nil;
    id<MTLComputePipelineState> pso_trsv_trans_dot_f16     = nil;

    bool bf16_probed = false;
    bool bf16_supported = false;
    id<MTLComputePipelineState> pso_laswp_bf16             = nil;
    id<MTLComputePipelineState> pso_pack_trans_bf16        = nil;
    id<MTLComputePipelineState> pso_pack_trans_dyn_bf16    = nil;
    id<MTLComputePipelineState> pso_pack_copy_bf16         = nil;
    id<MTLComputePipelineState> pso_pack_copy_dyn_bf16     = nil;
    id<MTLComputePipelineState> pso_pack_trans_bf16_bf16   = nil;
    id<MTLComputePipelineState> pso_pack_copy_bf16_bf16    = nil;
    id<MTLComputePipelineState> pso_gemm_bf16              = nil;
    id<MTLComputePipelineState> pso_gemm_dyn_bf16          = nil;
    id<MTLComputePipelineState> pso_gemm_dyn2_bf16         = nil;
    id<MTLComputePipelineState> pso_gemm_bf16_cbf16        = nil;
    id<MTLComputePipelineState> pso_syrk_bf16              = nil;
    id<MTLComputePipelineState> pso_syrk_dyn_bf16          = nil;
    id<MTLComputePipelineState> pso_syrk_bf16_cbf16        = nil;
    id<MTLComputePipelineState> pso_gemm_dual_bf16_cbf16   = nil;
    id<MTLComputePipelineState> pso_gemm_nn_dir_bf16_cbf16 = nil;
    id<MTLComputePipelineState> pso_gemm_tn_dir_bf16_cbf16 = nil;
    id<MTLComputePipelineState> pso_syrk_dir_bf16_cbf16    = nil;
    id<MTLComputePipelineState> pso_trsv_diag_fwd_bf16     = nil;
    id<MTLComputePipelineState> pso_trsv_diag_bwd_u_bf16   = nil;
    id<MTLComputePipelineState> pso_trsv_diag_bwd_lt_bf16  = nil;
    id<MTLComputePipelineState> pso_trsv_gemv_sub_bf16     = nil;
    id<MTLComputePipelineState> pso_trsv_trans_dot_bf16    = nil;

    bool fp8_probed = false;
    bool fp8_supported = false;
    id<MTLComputePipelineState> pso_pack_trans_fp8         = nil;
    id<MTLComputePipelineState> pso_pack_trans_dyn_fp8     = nil;
    id<MTLComputePipelineState> pso_pack_copy_fp8          = nil;
    id<MTLComputePipelineState> pso_pack_copy_dyn_fp8      = nil;
    id<MTLComputePipelineState> pso_gemm_fp8               = nil;
    id<MTLComputePipelineState> pso_gemm_dyn_fp8           = nil;
    id<MTLComputePipelineState> pso_gemm_dyn2_fp8          = nil;
    id<MTLComputePipelineState> pso_syrk_fp8               = nil;
    id<MTLComputePipelineState> pso_syrk_dyn_fp8           = nil;
};

static std::mutex g_mxp_cache_mutex;
static std::unordered_map<std::string, std::shared_ptr<MxpMetalPipelines>> g_mxp_cache;

static bool mxp_parse_tile_env(int &sm, int &sn, int &nsg) {
    const char *v = std::getenv("OZAKI_MXP_TILE");
    if (!v || v[0] == '\0') return false;
    int a = 0, b = 0, c = 0;
    if (std::sscanf(v, "%dx%dx%d", &a, &b, &c) == 3 &&
        (a == 32 || a == 64 || a == 128) &&
        (b == 32 || b == 64 || b == 128) &&
        (c >= 1 && c <= 8)) {
        sm = a;
        sn = b;
        nsg = c;
        return true;
    }
    return false;
}

static id<MTLLibrary> mxp_compile_library(
    id<MTLDevice> dev, const std::string &src,
    int sm, int sn, int nsg, bool enable_bf16, bool enable_fp8 = false) {
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    if (enable_fp8) {
#if defined(__MAC_27_0)
        if (@available(macOS 27.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_1;
        } else {
            return nil;
        }
#else
        return nil;
#endif
    } else {
        opts.languageVersion = MTLLanguageVersion4_0;
    }
    opts.mathMode = MTLMathModeSafe;
    opts.preprocessorMacros = @{
        @"MXP_TILE_SM"     : @(sm),
        @"MXP_TILE_SN"     : @(sn),
        @"MXP_TILE_NSG"    : @(nsg),
        @"MXP_ENABLE_BF16" : @(enable_bf16 ? 1 : 0),
        @"MXP_ENABLE_FP8"  : @(enable_fp8 ? 1 : 0)
    };
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(src.c_str()) options:opts error:&err];
    if (!lib && std::getenv("OZAKI_MXP_DEBUG")) {
        std::fprintf(stderr, "[mxp] Metal compile failed (sm=%d sn=%d nsg=%d bf16=%d fp8=%d): %s\n",
                     sm, sn, nsg, enable_bf16 ? 1 : 0, enable_fp8 ? 1 : 0,
                     (err && err.localizedDescription) ? err.localizedDescription.UTF8String : "unknown");
    }
    return lib;
}

static id<MTLComputePipelineState> mxp_make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name) {
    if (!lib) return nil;
    id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
    if (!fn) {
        if (std::getenv("OZAKI_MXP_DEBUG")) {
            std::fprintf(stderr, "[mxp] Missing Metal function: %s\n", name);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso && std::getenv("OZAKI_MXP_DEBUG")) {
        std::fprintf(stderr, "[mxp] PSO failed for %s: %s\n", name,
                     (err && err.localizedDescription) ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static std::shared_ptr<MxpMetalPipelines> mxp_get_pipelines(const ozaki_metal_zgemm_runtime_t &rt) {
    if (!rt.dev) return nullptr;
    const uint64_t rid = static_cast<uint64_t>(rt.dev.registryID);

    struct TileCfg { int sm; int sn; int nsg; };
    std::vector<TileCfg> cfgs;
    int env_sm = 0, env_sn = 0, env_nsg_t = 0;
    const int env_nsg = mxp_parse_pos_env_int("OZAKI_MXP_NSG", 1, 8);
    if (mxp_parse_tile_env(env_sm, env_sn, env_nsg_t)) {
        cfgs.push_back({env_sm, env_sn, env_nsg_t});
    } else if (env_nsg > 0) {
        cfgs.push_back({64, 64, env_nsg});
    }
    /* M5 Pro telemetry (#244): 64x64x2sg hits 30.58 TF (f32 C) / 31.62 TF (2B C) RMW,
     * +21-31% faster than 64x64x4sg while preserving compact SM==SN==64 triangular SSYRK! */
    cfgs.push_back({64, 64, 2});
    cfgs.push_back({64, 64, 4});
    cfgs.push_back({32, 32, 1});

    const std::string cache_key =
        std::to_string(rid) + ":" + std::to_string(cfgs[0].sm) + "x" +
        std::to_string(cfgs[0].sn) + "x" + std::to_string(cfgs[0].nsg);
    {
        std::lock_guard<std::mutex> lk(g_mxp_cache_mutex);
        auto it = g_mxp_cache.find(cache_key);
        if (it != g_mxp_cache.end()) {
            return it->second;
        }
    }

    std::string src;
    if (!mxp_load_shader_src(rt.lib_dir, src)) {
        return nullptr;
    }

    @autoreleasepool {
        auto pipes = std::make_shared<MxpMetalPipelines>();
        pipes->registry_id = rid;
        pipes->shader_src = src;

        bool ok = false;
        for (const auto &cfg : cfgs) {
            id<MTLLibrary> lib = mxp_compile_library(rt.dev, src, cfg.sm, cfg.sn, cfg.nsg, false);
            if (!lib) continue;
            auto p_rm      = mxp_make_pso(rt.dev, lib, "mxp_panel_reduce_max_f32");
            auto p_fs      = mxp_make_pso(rt.dev, lib, "mxp_panel_finalize_scale_f32");
            auto p_fs8     = mxp_make_pso(rt.dev, lib, "mxp_panel_finalize_scale_fp8_f32");
            auto p_lw32    = mxp_make_pso(rt.dev, lib, "mxp_laswp_col_f32");
            auto p_lw16    = mxp_make_pso(rt.dev, lib, "mxp_laswp_col_f16");
            auto p_pt32    = mxp_make_pso(rt.dev, lib, "mxp_pack_col_trans_f32");
            auto p_ptd32   = mxp_make_pso(rt.dev, lib, "mxp_pack_col_trans_dyn_f32");
            auto p_pc32    = mxp_make_pso(rt.dev, lib, "mxp_pack_col_copy_f32");
            auto p_pd32    = mxp_make_pso(rt.dev, lib, "mxp_pack_col_copy_dyn_f32");
            auto p_pt16    = mxp_make_pso(rt.dev, lib, "mxp_pack_col_trans_f16");
            auto p_ptd16   = mxp_make_pso(rt.dev, lib, "mxp_pack_col_trans_dyn_f16");
            auto p_pc16    = mxp_make_pso(rt.dev, lib, "mxp_pack_col_copy_f16");
            auto p_pd16    = mxp_make_pso(rt.dev, lib, "mxp_pack_col_copy_dyn_f16");
            auto p_pt1616  = mxp_make_pso(rt.dev, lib, "mxp_pack_col_trans_f16_to_f16");
            auto p_pc1616  = mxp_make_pso(rt.dev, lib, "mxp_pack_col_copy_f16_to_f16");
            auto p_g32     = mxp_make_pso(rt.dev, lib, "mxp_gemm_f32");
            auto p_gd32    = mxp_make_pso(rt.dev, lib, "mxp_gemm_dyn_f32");
            auto p_gd2_32  = mxp_make_pso(rt.dev, lib, "mxp_gemm_dyn2_f32");
            auto p_g16     = mxp_make_pso(rt.dev, lib, "mxp_gemm_f16");
            auto p_gd16    = mxp_make_pso(rt.dev, lib, "mxp_gemm_dyn_f16");
            auto p_gd2_16  = mxp_make_pso(rt.dev, lib, "mxp_gemm_dyn2_f16");
            auto p_g16c16  = mxp_make_pso(rt.dev, lib, "mxp_gemm_f16_c16");
            auto p_s32     = mxp_make_pso(rt.dev, lib, "mxp_syrk_lower_f32");
            auto p_sd32    = mxp_make_pso(rt.dev, lib, "mxp_syrk_lower_dyn_f32");
            auto p_s16     = mxp_make_pso(rt.dev, lib, "mxp_syrk_lower_f16");
            auto p_sd16    = mxp_make_pso(rt.dev, lib, "mxp_syrk_lower_dyn_f16");
            auto p_s16c16  = mxp_make_pso(rt.dev, lib, "mxp_syrk_lower_f16_c16");
            auto p_gdu16   = mxp_make_pso(rt.dev, lib, "mxp_gemm_dual_f16_c16");
            auto p_gnn16   = mxp_make_pso(rt.dev, lib, "mxp_gemm_nn_direct_f16_c16");
            auto p_gtn16   = mxp_make_pso(rt.dev, lib, "mxp_gemm_tn_direct_f16_c16");
            auto p_sdir16  = mxp_make_pso(rt.dev, lib, "mxp_syrk_lower_direct_f16_c16");
            auto p_tf32    = mxp_make_pso(rt.dev, lib, "mxp_trsv_diag_fwd_f32");
            auto p_tu32    = mxp_make_pso(rt.dev, lib, "mxp_trsv_diag_bwd_upper_f32");
            auto p_tlt32   = mxp_make_pso(rt.dev, lib, "mxp_trsv_diag_bwd_lt_f32");
            auto p_tg32    = mxp_make_pso(rt.dev, lib, "mxp_trsv_gemv_sub_f32");
            auto p_td32    = mxp_make_pso(rt.dev, lib, "mxp_trsv_trans_dot_f32");
            auto p_tf16    = mxp_make_pso(rt.dev, lib, "mxp_trsv_diag_fwd_f16");
            auto p_tu16    = mxp_make_pso(rt.dev, lib, "mxp_trsv_diag_bwd_upper_f16");
            auto p_tlt16   = mxp_make_pso(rt.dev, lib, "mxp_trsv_diag_bwd_lt_f16");
            auto p_tg16    = mxp_make_pso(rt.dev, lib, "mxp_trsv_gemv_sub_f16");
            auto p_td16    = mxp_make_pso(rt.dev, lib, "mxp_trsv_trans_dot_f16");
            if (p_rm && p_fs && p_fs8 && p_lw32 && p_lw16 &&
                p_pt32 && p_ptd32 && p_pc32 && p_pd32 &&
                p_pt16 && p_ptd16 && p_pc16 && p_pd16 && p_pt1616 && p_pc1616 &&
                p_g32 && p_gd32 && p_gd2_32 && p_g16 && p_gd16 && p_gd2_16 && p_g16c16 &&
                p_s32 && p_sd32 && p_s16 && p_sd16 && p_s16c16 &&
                p_gdu16 && p_gnn16 && p_gtn16 && p_sdir16 &&
                p_tf32 && p_tu32 && p_tlt32 && p_tg32 && p_td32 &&
                p_tf16 && p_tu16 && p_tlt16 && p_tg16 && p_td16) {
                pipes->tile_sm = cfg.sm;
                pipes->tile_sn = cfg.sn;
                pipes->tile_nsg = cfg.nsg;
                pipes->pso_reduce_max_f32         = p_rm;
                pipes->pso_finalize_scale_f32     = p_fs;
                pipes->pso_finalize_scale_fp8_f32 = p_fs8;
                pipes->pso_laswp_f32          = p_lw32;
                pipes->pso_laswp_f16          = p_lw16;
                pipes->pso_pack_trans_f32     = p_pt32;
                pipes->pso_pack_trans_dyn_f32 = p_ptd32;
                pipes->pso_pack_copy_f32      = p_pc32;
                pipes->pso_pack_copy_dyn_f32  = p_pd32;
                pipes->pso_pack_trans_f16     = p_pt16;
                pipes->pso_pack_trans_dyn_f16 = p_ptd16;
                pipes->pso_pack_copy_f16      = p_pc16;
                pipes->pso_pack_copy_dyn_f16  = p_pd16;
                pipes->pso_pack_trans_f16_f16 = p_pt1616;
                pipes->pso_pack_copy_f16_f16  = p_pc1616;
                pipes->pso_gemm_f32           = p_g32;
                pipes->pso_gemm_dyn_f32       = p_gd32;
                pipes->pso_gemm_dyn2_f32      = p_gd2_32;
                pipes->pso_gemm_f16           = p_g16;
                pipes->pso_gemm_dyn_f16       = p_gd16;
                pipes->pso_gemm_dyn2_f16      = p_gd2_16;
                pipes->pso_gemm_f16_c16       = p_g16c16;
                pipes->pso_syrk_f32           = p_s32;
                pipes->pso_syrk_dyn_f32       = p_sd32;
                pipes->pso_syrk_f16           = p_s16;
                pipes->pso_syrk_dyn_f16       = p_sd16;
                pipes->pso_syrk_f16_c16       = p_s16c16;
                pipes->pso_gemm_dual_f16_c16  = p_gdu16;
                pipes->pso_gemm_nn_dir_f16_c16 = p_gnn16;
                pipes->pso_gemm_tn_dir_f16_c16 = p_gtn16;
                pipes->pso_syrk_dir_f16_c16   = p_sdir16;
                pipes->pso_trsv_diag_fwd_f32  = p_tf32;
                pipes->pso_trsv_diag_bwd_u_f32 = p_tu32;
                pipes->pso_trsv_diag_bwd_lt_f32 = p_tlt32;
                pipes->pso_trsv_gemv_sub_f32  = p_tg32;
                pipes->pso_trsv_trans_dot_f32 = p_td32;
                pipes->pso_trsv_diag_fwd_f16  = p_tf16;
                pipes->pso_trsv_diag_bwd_u_f16 = p_tu16;
                pipes->pso_trsv_diag_bwd_lt_f16 = p_tlt16;
                pipes->pso_trsv_gemv_sub_f16  = p_tg16;
                pipes->pso_trsv_trans_dot_f16 = p_td16;
                ok = true;
                break;
            }
        }
        if (!ok) return nullptr;

        std::lock_guard<std::mutex> lk(g_mxp_cache_mutex);
        auto it = g_mxp_cache.find(cache_key);
        if (it != g_mxp_cache.end()) {
            return it->second;
        }
        g_mxp_cache[cache_key] = pipes;
        return pipes;
    }
}

static bool mxp_ensure_bf16(MxpMetalPipelines &pipes, const ozaki_metal_zgemm_runtime_t &rt) {
    std::lock_guard<std::mutex> lk(pipes.bf16_mutex);
    if (pipes.bf16_probed) {
        return pipes.bf16_supported;
    }
    pipes.bf16_probed = true;
    pipes.bf16_supported = false;

    @autoreleasepool {
        id<MTLLibrary> lib = mxp_compile_library(
            rt.dev, pipes.shader_src, pipes.tile_sm, pipes.tile_sn, pipes.tile_nsg, true);
        if (!lib) return false;
        auto p_lw    = mxp_make_pso(rt.dev, lib, "mxp_laswp_col_bf16");
        auto p_pt    = mxp_make_pso(rt.dev, lib, "mxp_pack_col_trans_bf16");
        auto p_ptd   = mxp_make_pso(rt.dev, lib, "mxp_pack_col_trans_dyn_bf16");
        auto p_pc    = mxp_make_pso(rt.dev, lib, "mxp_pack_col_copy_bf16");
        auto p_pd    = mxp_make_pso(rt.dev, lib, "mxp_pack_col_copy_dyn_bf16");
        auto p_ptbb  = mxp_make_pso(rt.dev, lib, "mxp_pack_col_trans_bf16_to_bf16");
        auto p_pcbb  = mxp_make_pso(rt.dev, lib, "mxp_pack_col_copy_bf16_to_bf16");
        auto p_g     = mxp_make_pso(rt.dev, lib, "mxp_gemm_bf16");
        auto p_gd    = mxp_make_pso(rt.dev, lib, "mxp_gemm_dyn_bf16");
        auto p_gd2   = mxp_make_pso(rt.dev, lib, "mxp_gemm_dyn2_bf16");
        auto p_gcb   = mxp_make_pso(rt.dev, lib, "mxp_gemm_bf16_cbf16");
        auto p_s     = mxp_make_pso(rt.dev, lib, "mxp_syrk_lower_bf16");
        auto p_sd    = mxp_make_pso(rt.dev, lib, "mxp_syrk_lower_dyn_bf16");
        auto p_scb   = mxp_make_pso(rt.dev, lib, "mxp_syrk_lower_bf16_cbf16");
        auto p_gdu   = mxp_make_pso(rt.dev, lib, "mxp_gemm_dual_bf16_cbf16");
        auto p_gnn   = mxp_make_pso(rt.dev, lib, "mxp_gemm_nn_direct_bf16_cbf16");
        auto p_gtn   = mxp_make_pso(rt.dev, lib, "mxp_gemm_tn_direct_bf16_cbf16");
        auto p_sdir  = mxp_make_pso(rt.dev, lib, "mxp_syrk_lower_direct_bf16_cbf16");
        auto p_tf    = mxp_make_pso(rt.dev, lib, "mxp_trsv_diag_fwd_bf16");
        auto p_tu    = mxp_make_pso(rt.dev, lib, "mxp_trsv_diag_bwd_upper_bf16");
        auto p_tlt   = mxp_make_pso(rt.dev, lib, "mxp_trsv_diag_bwd_lt_bf16");
        auto p_tg    = mxp_make_pso(rt.dev, lib, "mxp_trsv_gemv_sub_bf16");
        auto p_td    = mxp_make_pso(rt.dev, lib, "mxp_trsv_trans_dot_bf16");
        if (!p_lw || !p_pt || !p_ptd || !p_pc || !p_pd || !p_ptbb || !p_pcbb ||
            !p_g || !p_gd || !p_gd2 || !p_gcb || !p_s || !p_sd || !p_scb ||
            !p_gdu || !p_gnn || !p_gtn || !p_sdir ||
            !p_tf || !p_tu || !p_tlt || !p_tg || !p_td) {
            return false;
        }

        /* Tiny runtime correctness probe (SN x SM x 32): verifies the GPU executes
         * bfloat matmul2d cleanly and numerically matches exact 1*1*32 = 32.0f. */
        const int sm = pipes.tile_sm;
        const int sn = pipes.tile_sn;
        const int kp = 32;
        const int max_mn = std::max(sm, sn);
        id<MTLBuffer> b_src = [rt.dev newBufferWithLength:static_cast<size_t>(max_mn * kp) * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pa  = [rt.dev newBufferWithLength:static_cast<size_t>(max_mn * kp) * 2u
                                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_c   = [rt.dev newBufferWithLength:static_cast<size_t>(sn * sm) * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
        if (!b_src || !b_pa || !b_c) return false;

        float *psrc = static_cast<float *>(b_src.contents);
        for (int i = 0; i < max_mn * kp; ++i) psrc[i] = 1.0f;
        float *pc = static_cast<float *>(b_c.contents);
        std::memset(pc, 0, static_cast<size_t>(sn * sm) * sizeof(float));

        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        if (!cb) return false;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return false;

        ozaki_mxp_pack_params_t pp = {max_mn, kp, max_mn, kp, max_mn, 0, 0, 1.0f};
        [enc setComputePipelineState:p_pt];
        [enc setBuffer:b_src offset:0 atIndex:0];
        [enc setBuffer:b_pa offset:0 atIndex:1];
        [enc setBytes:&pp length:sizeof(pp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((max_mn + 31) / 32),
                                              static_cast<NSUInteger>((kp + 31) / 32), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        ozaki_mxp_gemm_params_t gp = {};
        gp.M = sn;
        gp.N = sm;
        gp.M_pad = sn;
        gp.N_pad = sm;
        gp.K_pad = kp;
        gp.c_ld = sn;
        gp.beta_mode = 0;
        gp.alpha_eff = 1.0f;
        [enc setComputePipelineState:p_g];
        [enc setBuffer:b_pa offset:0 atIndex:0];
        [enc setBuffer:b_pa offset:0 atIndex:1];
        [enc setBuffer:b_c offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        const NSUInteger sgw = p_g.threadExecutionWidth;
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile_nsg), 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;

        if (!(std::fabs(pc[0] - static_cast<float>(kp)) < 1e-2f) ||
            !(std::fabs(pc[sn * sm - 1] - static_cast<float>(kp)) < 1e-2f)) {
            return false;
        }

        pipes.pso_laswp_bf16           = p_lw;
        pipes.pso_pack_trans_bf16      = p_pt;
        pipes.pso_pack_trans_dyn_bf16  = p_ptd;
        pipes.pso_pack_copy_bf16       = p_pc;
        pipes.pso_pack_copy_dyn_bf16   = p_pd;
        pipes.pso_pack_trans_bf16_bf16 = p_ptbb;
        pipes.pso_pack_copy_bf16_bf16  = p_pcbb;
        pipes.pso_gemm_bf16            = p_g;
        pipes.pso_gemm_dyn_bf16        = p_gd;
        pipes.pso_gemm_dyn2_bf16       = p_gd2;
        pipes.pso_gemm_bf16_cbf16      = p_gcb;
        pipes.pso_syrk_bf16            = p_s;
        pipes.pso_syrk_dyn_bf16        = p_sd;
        pipes.pso_syrk_bf16_cbf16      = p_scb;
        pipes.pso_gemm_dual_bf16_cbf16   = p_gdu;
        pipes.pso_gemm_nn_dir_bf16_cbf16 = p_gnn;
        pipes.pso_gemm_tn_dir_bf16_cbf16 = p_gtn;
        pipes.pso_syrk_dir_bf16_cbf16    = p_sdir;
        pipes.pso_trsv_diag_fwd_bf16     = p_tf;
        pipes.pso_trsv_diag_bwd_u_bf16   = p_tu;
        pipes.pso_trsv_diag_bwd_lt_bf16  = p_tlt;
        pipes.pso_trsv_gemv_sub_bf16     = p_tg;
        pipes.pso_trsv_trans_dot_bf16    = p_td;
        pipes.bf16_supported = true;
        return true;
    }
}

/* Lazy Metal 4.1 FP8 E4M3 compiler + tiny runtime numerical probe (zero overhead unless opted in). */
static bool mxp_ensure_fp8(MxpMetalPipelines &pipes, const ozaki_metal_zgemm_runtime_t &rt) {
    std::lock_guard<std::mutex> lk(pipes.fp8_mutex);
    if (pipes.fp8_probed) {
        return pipes.fp8_supported;
    }
    pipes.fp8_probed = true;
    pipes.fp8_supported = false;

    @autoreleasepool {
        id<MTLLibrary> lib = mxp_compile_library(
            rt.dev, pipes.shader_src, pipes.tile_sm, pipes.tile_sn, pipes.tile_nsg, false, true);
        if (!lib) return false;
        auto p_pt  = mxp_make_pso(rt.dev, lib, "mxp_pack_col_trans_fp8");
        auto p_ptd = mxp_make_pso(rt.dev, lib, "mxp_pack_col_trans_dyn_fp8");
        auto p_pc  = mxp_make_pso(rt.dev, lib, "mxp_pack_col_copy_fp8");
        auto p_pd  = mxp_make_pso(rt.dev, lib, "mxp_pack_col_copy_dyn_fp8");
        auto p_g   = mxp_make_pso(rt.dev, lib, "mxp_gemm_fp8");
        auto p_gd  = mxp_make_pso(rt.dev, lib, "mxp_gemm_dyn_fp8");
        auto p_gd2 = mxp_make_pso(rt.dev, lib, "mxp_gemm_dyn2_fp8");
        auto p_s   = mxp_make_pso(rt.dev, lib, "mxp_syrk_lower_fp8");
        auto p_sd  = mxp_make_pso(rt.dev, lib, "mxp_syrk_lower_dyn_fp8");
        if (!p_pt || !p_ptd || !p_pc || !p_pd || !p_g || !p_gd || !p_gd2 || !p_s || !p_sd) {
            return false;
        }

        const int sm = pipes.tile_sm;
        const int sn = pipes.tile_sn;
        const int kp = 32;
        const int max_mn = std::max(sm, sn);
        id<MTLBuffer> b_src = [rt.dev newBufferWithLength:static_cast<size_t>(max_mn * kp) * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pa  = [rt.dev newBufferWithLength:static_cast<size_t>(max_mn * kp)
                                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_c   = [rt.dev newBufferWithLength:static_cast<size_t>(sn * sm) * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
        if (!b_src || !b_pa || !b_c) return false;

        float *psrc = static_cast<float *>(b_src.contents);
        for (int i = 0; i < max_mn * kp; ++i) psrc[i] = 1.0f;
        float *pc = static_cast<float *>(b_c.contents);
        std::memset(pc, 0, static_cast<size_t>(sn * sm) * sizeof(float));

        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        if (!cb) return false;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return false;

        ozaki_mxp_pack_params_t pp = {max_mn, kp, max_mn, kp, max_mn, 0, 0, 1.0f};
        [enc setComputePipelineState:p_pt];
        [enc setBuffer:b_src offset:0 atIndex:0];
        [enc setBuffer:b_pa offset:0 atIndex:1];
        [enc setBytes:&pp length:sizeof(pp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((max_mn + 31) / 32),
                                              static_cast<NSUInteger>((kp + 31) / 32), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        ozaki_mxp_gemm_params_t gp = {};
        gp.M = sn;
        gp.N = sm;
        gp.M_pad = sn;
        gp.N_pad = sm;
        gp.K_pad = kp;
        gp.c_ld = sn;
        gp.beta_mode = 0;
        gp.alpha_eff = 1.0f;
        [enc setComputePipelineState:p_g];
        [enc setBuffer:b_pa offset:0 atIndex:0];
        [enc setBuffer:b_pa offset:0 atIndex:1];
        [enc setBuffer:b_c offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        const NSUInteger sgw = p_g.threadExecutionWidth;
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile_nsg), 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;

        if (!(std::fabs(pc[0] - static_cast<float>(kp)) < 1e-2f) ||
            !(std::fabs(pc[sn * sm - 1] - static_cast<float>(kp)) < 1e-2f)) {
            return false;
        }

        pipes.pso_pack_trans_fp8     = p_pt;
        pipes.pso_pack_trans_dyn_fp8 = p_ptd;
        pipes.pso_pack_copy_fp8      = p_pc;
        pipes.pso_pack_copy_dyn_fp8  = p_pd;
        pipes.pso_gemm_fp8           = p_g;
        pipes.pso_gemm_dyn_fp8       = p_gd;
        pipes.pso_gemm_dyn2_fp8      = p_gd2;
        pipes.pso_syrk_fp8           = p_s;
        pipes.pso_syrk_dyn_fp8       = p_sd;
        pipes.fp8_supported = true;
        return true;
    }
}

/* ============================================================================
 * 3. RAII Shared Arena (FP32 / Resident FP16 / Resident BF16 + Exact FP32 Diag),
 *    Pack Scratch, Async CB Guard, GPU LASWP Cycle Builder & GPU Dispatch Helpers
 * ============================================================================ */

struct MxpArena;
struct MxpPackScratch;

struct MxpCachedArenaEntry {
    id<MTLDevice> dev = nil;
    void *mem = nullptr;
    int ld = 0;
    size_t byte_len = 0;
    bool mapped = false;
    id<MTLBuffer> buf = nil;
    id<MTLBuffer> buf_diag = nil;
    void clear() {
        buf_diag = nil;
        buf = nil;
        dev = nil;
        if (mem && !mapped) std::free(mem);
        mem = nullptr;
        ld = 0;
        byte_len = 0;
        mapped = false;
    }
    ~MxpCachedArenaEntry() { clear(); }
};

struct MxpCachedScratchEntry {
    id<MTLDevice> dev = nil;
    id<MTLBuffer> buf_a = nil;
    id<MTLBuffer> buf_b0 = nil;
    id<MTLBuffer> buf_b1 = nil;
    id<MTLBuffer> buf_u0 = nil;
    id<MTLBuffer> buf_u1 = nil;
    id<MTLBuffer> buf_w[2] = {nil, nil};
    id<MTLBuffer> buf_wp = nil;
    id<MTLBuffer> buf_scales = nil;
    id<MTLBuffer> buf_laswp_off = nil;
    id<MTLBuffer> buf_laswp_rows = nil;
    id<MTLBuffer> buf_trsv_x = nil;
    id<MTLBuffer> buf_trsv_bad = nil;
    void clear() {
        dev = nil;
        buf_a = nil; buf_b0 = nil; buf_b1 = nil; buf_u0 = nil; buf_u1 = nil;
        buf_w[0] = nil; buf_w[1] = nil; buf_wp = nil; buf_scales = nil;
        buf_laswp_off = nil; buf_laswp_rows = nil;
        buf_trsv_x = nil; buf_trsv_bad = nil;
    }
    ~MxpCachedScratchEntry() { clear(); }
};

template<class Scratch>
static uint64_t mxp_scratch_workspace_bytes(const Scratch &s) {
    return s.buf_a.length + s.buf_b0.length + s.buf_b1.length + s.buf_u0.length + s.buf_u1.length
        + s.buf_w[0].length + s.buf_w[1].length + s.buf_wp.length + s.buf_scales.length
        + s.buf_laswp_off.length + s.buf_laswp_rows.length + s.buf_trsv_x.length + s.buf_trsv_bad.length;
}

struct MxpResourceCache {
    std::mutex mu;
    MxpCachedArenaEntry arena;
    MxpCachedScratchEntry scratch;
    uint64_t generation = 0;
};

static MxpResourceCache g_mxp_res_cache;

struct MxpArenaLayout {
    int ld;
    size_t raw_bytes;
    size_t aligned_bytes;
    size_t diag_bytes;
};

enum class MxpArenaAllocResult { Success, UnsupportedGeometry, OutOfMemory, WorkspaceLimit };

static bool mxp_compute_arena_layout(
    int N, MxpStorePrec sp, size_t page_size, size_t max_buffer, MxpArenaLayout &out) {
    if (N <= 0 || page_size == 0) return false;
    const size_t elem_bytes = mxp_store_elem_bytes(sp);
    /* Keep the 128-byte column alignment and avoid power-of-two cache conflicts. */
    const int elem_align = elem_bytes == 2 ? 64 : 32;
    int ld = ozaki_mtl_round_up_i(N, elem_align);
    if (ld == 0) return false;
    const int conflict_mask = elem_bytes == 2 ? 511 : 255;
    if (N >= 1024 && (ld & conflict_mask) == 0) {
        if (ld > INT_MAX - elem_align) return false;
        ld += elem_align;
    }

    size_t raw = 0;
    if (!ozaki_mtl_checked_size(max_buffer, elem_bytes, {ld, N}, raw) ||
        raw > SIZE_MAX - (page_size - 1)) return false;
    const size_t aligned = ((raw + page_size - 1) / page_size) * page_size;
    const size_t diag = sp == MXP_STORE_FP32
        ? 0u : std::max(static_cast<size_t>(N) * sizeof(float), size_t{256});
    if (aligned > max_buffer || diag > max_buffer) return false;
    out = {ld, raw, aligned, diag};
    return true;
}

struct MxpArena {
    id<MTLDevice> owner_dev = nil;
    void *mem = nullptr;
    int ld = 0;
    size_t byte_len = 0;
    bool mapped = false;
    MxpStorePrec store_prec = MXP_STORE_FP32;
    id<MTLBuffer> buf = nil;
    id<MTLBuffer> buf_diag = nil;       /* O(N) exact FP32 diagonal overlay for 2B resident */
    bool cache_on_destruct = false;
    bool solved = false;
    uint64_t cache_generation = 0;

    MxpArena() = default;
    MxpArena(const MxpArena &) = delete;
    MxpArena &operator=(const MxpArena &) = delete;

    float *f32_ptr() const { return static_cast<float *>(mem); }
    uint16_t *u16_ptr() const { return static_cast<uint16_t *>(mem); }
    float *diag_f32() const { return buf_diag ? static_cast<float *>(buf_diag.contents) : nullptr; }

    void release() {
        cache_on_destruct = false;
        solved = false;
        buf_diag = nil;
        buf = nil;
        owner_dev = nil;
        if (mem && !mapped) std::free(mem);
        mem = nullptr;
        ld = 0;
        byte_len = 0;
        mapped = false;
        store_prec = MXP_STORE_FP32;
    }

    ~MxpArena() {
        if (solved && cache_on_destruct && mem && buf && owner_dev &&
            mxp_parse_bool_env("OZAKI_MXP_ARENA_CACHE", true)) {
            std::lock_guard<std::mutex> lk(g_mxp_res_cache.mu);
            if (cache_generation != g_mxp_res_cache.generation) {
                release();
                return;
            }
            g_mxp_res_cache.arena.clear();
            g_mxp_res_cache.arena.dev = owner_dev;
            g_mxp_res_cache.arena.mem = mem;
            g_mxp_res_cache.arena.ld = ld;
            g_mxp_res_cache.arena.byte_len = byte_len;
            g_mxp_res_cache.arena.mapped = mapped;
            g_mxp_res_cache.arena.buf = buf;
            g_mxp_res_cache.arena.buf_diag = buf_diag;
            owner_dev = nil;
            mem = nullptr;
            buf = nil;
            buf_diag = nil;
            ld = 0;
            byte_len = 0;
            mapped = false;
            cache_on_destruct = false;
            return;
        }
        release();
    }

    MxpArenaAllocResult alloc(
        id<MTLDevice> dev, int N, MxpStorePrec sp = MXP_STORE_FP32, bool map_backing = false,
        uint64_t work_limit = UINT64_MAX, uint64_t idle_limit = UINT64_MAX) {
        release();
        if (!dev) return MxpArenaAllocResult::UnsupportedGeometry;
        const size_t ps = ozaki_mtl_host_page_size();
        MxpArenaLayout layout;
        if (!mxp_compute_arena_layout(N, sp, ps, static_cast<size_t>(dev.maxBufferLength), layout)) {
            return MxpArenaAllocResult::UnsupportedGeometry;
        }
        const int cand = layout.ld;
        const size_t raw = layout.raw_bytes;
        const size_t aligned = layout.aligned_bytes;
        const size_t dbytes = layout.diag_bytes;
        if (aligned > work_limit || dbytes > work_limit - aligned) {
            std::lock_guard<std::mutex> lk(g_mxp_res_cache.mu);
            g_mxp_res_cache.arena.clear();
            return MxpArenaAllocResult::WorkspaceLimit;
        }
        const bool want_diag = dbytes != 0;
        const bool use_cache = mxp_parse_bool_env("OZAKI_MXP_ARENA_CACHE", true);
        const bool keep_cached = use_cache && aligned + dbytes < idle_limit;
        if (use_cache) {
            std::lock_guard<std::mutex> lk(g_mxp_res_cache.mu);
            cache_generation = g_mxp_res_cache.generation;
            auto &ca = g_mxp_res_cache.arena;
            if (ca.mem && ca.buf && ca.dev == dev &&
                ca.ld == cand && ca.byte_len == aligned &&
                ca.mapped == map_backing && ca.buf_diag.length <= work_limit - aligned &&
                (want_diag ? (ca.buf_diag != nil && ca.buf_diag.length >= dbytes) : (ca.buf_diag == nil))) {
                owner_dev = ca.dev;
                mem = ca.mem;
                ld = ca.ld;
                byte_len = ca.byte_len;
                mapped = ca.mapped;
                store_prec = sp;
                buf = ca.buf;
                buf_diag = ca.buf_diag;
                ca.dev = nil;
                ca.mem = nullptr;
                ca.buf = nil;
                ca.buf_diag = nil;
                ca.ld = 0;
                ca.byte_len = 0;
                ca.mapped = false;
                cache_on_destruct = aligned + buf_diag.length < idle_limit;
                if (want_diag && buf_diag) {
                    std::memset(buf_diag.contents, 0, dbytes);
                }
                if (aligned > raw) {
                    std::memset(static_cast<uint8_t *>(mem) + raw, 0, aligned - raw);
                }
                return MxpArenaAllocResult::Success;
            }
            // Evict the idle plane before reserving another, including a backing-mode change.
            ca.clear();
        }

        // Drain Metal's temporary references here so eviction can release the backing promptly.
        @autoreleasepool {
            void *m = nullptr;
            id<MTLBuffer> b = nil;
            if (map_backing) {
                b = ozaki_mtl_make_mapped_host_plane(dev, aligned);
                m = b.contents;
            } else {
                if (posix_memalign(&m, ps, aligned) != 0 || !m) return MxpArenaAllocResult::OutOfMemory;
                b = ozaki_mtl_wrap_nocopy_buffer(dev, m, aligned);
            }
            if (!b || !m) {
                if (!map_backing) std::free(m);
                return MxpArenaAllocResult::OutOfMemory;
            }
            id<MTLBuffer> bd = nil;
            if (want_diag) {
                bd = [dev newBufferWithLength:dbytes options:MTLResourceStorageModeShared];
                if (!bd) {
                    b = nil;
                    if (!map_backing) std::free(m);
                    return MxpArenaAllocResult::OutOfMemory;
                }
                std::memset(bd.contents, 0, dbytes);
            }
            if (aligned > raw) {
                std::memset(static_cast<uint8_t *>(m) + raw, 0, aligned - raw);
            }
            owner_dev = dev;
            mem = m;
            ld = cand;
            byte_len = aligned;
            mapped = map_backing;
            store_prec = sp;
            buf = b;
            buf_diag = bd;
        }
        cache_on_destruct = keep_cached;
        return MxpArenaAllocResult::Success;
    }
};

struct MxpPackScratch {
    id<MTLDevice> owner_dev = nil;
    id<MTLBuffer> buf_a = nil;
    id<MTLBuffer> buf_b0 = nil;
    id<MTLBuffer> buf_b1 = nil;
    id<MTLBuffer> buf_u0 = nil;
    id<MTLBuffer> buf_u1 = nil;
    id<MTLBuffer> buf_w[2] = {nil, nil};
    id<MTLBuffer> buf_wp = nil;
    id<MTLBuffer> buf_scales = nil;     /* 8 x ozaki_mxp_gpu_scale_t slots */
    id<MTLBuffer> buf_laswp_off = nil;
    id<MTLBuffer> buf_laswp_rows = nil;
    id<MTLBuffer> buf_trsv_x = nil;
    id<MTLBuffer> buf_trsv_bad = nil;
    bool cache_on_destruct = false;
    bool solved = false;
    uint64_t cache_generation = 0;

    uint64_t idle_limit = UINT64_MAX;
    uint64_t work_limit = UINT64_MAX;
    bool limit_hit = false;

    MxpPackScratch() = default;
    MxpPackScratch(const MxpPackScratch &) = delete;
    MxpPackScratch &operator=(const MxpPackScratch &) = delete;

    void acquire(id<MTLDevice> dev, uint64_t limit = UINT64_MAX, uint64_t max_work = UINT64_MAX) {
        owner_dev = dev;
        idle_limit = limit;
        work_limit = max_work;
        limit_hit = false;
        cache_on_destruct = (dev != nil) && mxp_parse_bool_env("OZAKI_MXP_ARENA_CACHE", true);
        if (!cache_on_destruct) return;
        std::lock_guard<std::mutex> lk(g_mxp_res_cache.mu);
        cache_generation = g_mxp_res_cache.generation;
        auto &cs = g_mxp_res_cache.scratch;
        if (idle_limit != UINT64_MAX || work_limit != UINT64_MAX) {
            const auto bytes = mxp_scratch_workspace_bytes(cs);
            if (bytes >= idle_limit || bytes > work_limit) cs.clear();
        }
        if (cs.dev == dev) {
            buf_a = cs.buf_a; cs.buf_a = nil;
            buf_b0 = cs.buf_b0; cs.buf_b0 = nil;
            buf_b1 = cs.buf_b1; cs.buf_b1 = nil;
            buf_u0 = cs.buf_u0; cs.buf_u0 = nil;
            buf_u1 = cs.buf_u1; cs.buf_u1 = nil;
            buf_w[0] = cs.buf_w[0]; cs.buf_w[0] = nil;
            buf_w[1] = cs.buf_w[1]; cs.buf_w[1] = nil;
            buf_wp = cs.buf_wp; cs.buf_wp = nil;
            buf_scales = cs.buf_scales; cs.buf_scales = nil;
            buf_laswp_off = cs.buf_laswp_off; cs.buf_laswp_off = nil;
            buf_laswp_rows = cs.buf_laswp_rows; cs.buf_laswp_rows = nil;
            buf_trsv_x = cs.buf_trsv_x; cs.buf_trsv_x = nil;
            buf_trsv_bad = cs.buf_trsv_bad; cs.buf_trsv_bad = nil;
            cs.dev = nil;
        }
    }

    id<MTLBuffer> ensure(id<MTLDevice> dev, id<MTLBuffer> __strong &slot, size_t bytes) {
        if (work_limit != UINT64_MAX) {
            const auto requested = std::max(bytes, size_t{256});
            const auto old_bytes = slot.length;
            if (requested > old_bytes &&
                (requested > work_limit ||
                 mxp_scratch_workspace_bytes(*this) - old_bytes > work_limit - requested)) {
                limit_hit = true;
                return nil;
            }
        }
        return ozaki_mtl_ensure_shared_buf(dev, slot, bytes);
    }

    ~MxpPackScratch() {
        if (solved && cache_on_destruct && owner_dev && mxp_parse_bool_env("OZAKI_MXP_ARENA_CACHE", true) &&
            (idle_limit == UINT64_MAX || mxp_scratch_workspace_bytes(*this) < idle_limit)) {
            std::lock_guard<std::mutex> lk(g_mxp_res_cache.mu);
            if (cache_generation != g_mxp_res_cache.generation) return;
            auto &cs = g_mxp_res_cache.scratch;
            cs.clear();
            cs.dev = owner_dev;
            cs.buf_a = buf_a;
            cs.buf_b0 = buf_b0;
            cs.buf_b1 = buf_b1;
            cs.buf_u0 = buf_u0;
            cs.buf_u1 = buf_u1;
            cs.buf_w[0] = buf_w[0];
            cs.buf_w[1] = buf_w[1];
            cs.buf_wp = buf_wp;
            cs.buf_scales = buf_scales;
            cs.buf_laswp_off = buf_laswp_off;
            cs.buf_laswp_rows = buf_laswp_rows;
            cs.buf_trsv_x = buf_trsv_x;
            cs.buf_trsv_bad = buf_trsv_bad;
        }
        release();
    }

    void release() {
        cache_on_destruct = false;
        solved = false;
        owner_dev = nil;
        buf_a = nil;
        buf_b0 = nil;
        buf_b1 = nil;
        buf_u0 = nil;
        buf_u1 = nil;
        buf_w[0] = nil;
        buf_w[1] = nil;
        buf_wp = nil;
        buf_scales = nil;
        buf_laswp_off = nil;
        buf_laswp_rows = nil;
        buf_trsv_x = nil;
        buf_trsv_bad = nil;
    }

};

/* O(jb) disjoint-cycle builder for GPU column-owned LASWP.
 * Maintains reusable perm/visited arrays initialized to identity. */
struct MxpLaswpCycleBuilder {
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
        /* Mark visited == 2 when consumed into a cycle. */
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
        /* Restore touched entries back to identity in O(jb)! */
        for (int r : touched) {
            perm[static_cast<size_t>(r)] = r;
            seen[static_cast<size_t>(r)] = 0u;
        }
        return static_cast<uint32_t>(offsets.size() - 1u);
    }
};

struct MxpAsyncCbGuard {
    id<MTLCommandBuffer> cb = nil;

    MxpAsyncCbGuard() = default;
    MxpAsyncCbGuard(const MxpAsyncCbGuard &) = delete;
    MxpAsyncCbGuard &operator=(const MxpAsyncCbGuard &) = delete;

    ~MxpAsyncCbGuard() {
        if (cb) {
            [cb waitUntilCompleted];
            cb = nil;
        }
    }

    bool wait_ok(double *out_gpu_ms = nullptr) {
        if (!cb) return true;
        id<MTLCommandBuffer> cur = cb;
        cb = nil;
        [cur waitUntilCompleted];
        if (out_gpu_ms) {
            const double s = cur.GPUStartTime;
            const double e = cur.GPUEndTime;
            *out_gpu_ms = (e > s && s > 0.0) ? ((e - s) * 1e3) : -1.0;
        }
        return cur.status == MTLCommandBufferStatusCompleted;
    }
};

struct MxpGroupJoin {
    dispatch_group_t group = nullptr;
    MxpGroupJoin() = default;
    MxpGroupJoin(const MxpGroupJoin &) = delete;
    MxpGroupJoin &operator=(const MxpGroupJoin &) = delete;
    ~MxpGroupJoin() { wait(); }
    void wait() {
        if (group) {
            dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
            group = nullptr;
        }
    }
};

static inline size_t mxp_prec_elem_bytes(int prec) {
    if (prec == OZAKI_MXP_PREC_FP32) return sizeof(float);
    if (prec == OZAKI_MXP_PREC_FP8)  return 1u;
    return sizeof(uint16_t);
}

static inline void mxp_compute_pow2_shift(
    float max_abs, int &out_exp, float &out_scale_down, int prec = OZAKI_MXP_PREC_FP16) {
    if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) {
        out_exp = 0;
        out_scale_down = 1.0f;
        return;
    }
    int e = 0;
    (void)std::frexpf(max_abs, &e);
    /* For FP8 E4M3 (max normal 448), shift max into [32.0, 64.0) (<= 64.0) to maximize
     * normal-range coverage [2^-6, 64) with zero overflow risk. For FP16/BF16, shift
     * into [1.0, 2.0) for exact mantissa preservation and overflow immunity. */
    const int target_e = (prec == OZAKI_MXP_PREC_FP8) ? 6 : 1;
    const int lim = (prec == OZAKI_MXP_PREC_FP8) ? 114 : 120;
    int shift = e - target_e;
    if (shift > lim) shift = lim;
    if (shift < -lim) shift = -lim;
    out_exp = shift;
    out_scale_down = std::ldexpf(1.0f, -shift);
}

struct MxpF32MaxCtx {
    const float *ptr;
    size_t ld;
    int rows;
    int cols;
    std::atomic<int> bad{0};
    float max_per_thread[kMxpAllTeamMax];
};

static void mxp_f32_max_worker(int tid, int nthreads, void *opaque) {
    MxpF32MaxCtx *ctx = static_cast<MxpF32MaxCtx *>(opaque);
    const int c0 = (ctx->cols * tid) / nthreads;
    const int c1 = (ctx->cols * (tid + 1)) / nthreads;
    float local_max = 0.0f;
    bool local_bad = false;
    const int rows = ctx->rows;
#if defined(__APPLE__) && defined(__aarch64__)
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t vbad = vdupq_n_u32(0u);
    float32x4_t vmax = vdupq_n_f32(0.0f);
#endif
    for (int c = c0; c < c1; ++c) {
        const float *col = ctx->ptr + static_cast<size_t>(c) * ctx->ld;
        int r = 0;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; r + 7 < rows; r += 8) {
            const float32x4_t a0 = vld1q_f32(col + r);
            const float32x4_t a1 = vld1q_f32(col + r + 4);
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a0), exp_mask), exp_mask));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a1), exp_mask), exp_mask));
            vmax = vmaxnmq_f32(vmax, vabsq_f32(a0));
            vmax = vmaxnmq_f32(vmax, vabsq_f32(a1));
        }
        for (; r + 3 < rows; r += 4) {
            const float32x4_t a0 = vld1q_f32(col + r);
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a0), exp_mask), exp_mask));
            vmax = vmaxnmq_f32(vmax, vabsq_f32(a0));
        }
#endif
        for (; r < rows; ++r) {
            const float v = col[r];
            if (!std::isfinite(v)) {
                local_bad = true;
            } else {
                const float av = std::fabs(v);
                if (av > local_max) local_max = av;
            }
        }
    }
#if defined(__APPLE__) && defined(__aarch64__)
    if ((vgetq_lane_u32(vbad, 0) | vgetq_lane_u32(vbad, 1) |
         vgetq_lane_u32(vbad, 2) | vgetq_lane_u32(vbad, 3)) != 0u) {
        local_bad = true;
    }
    const float vm = vmaxnmvq_f32(vmax);
    if (vm > local_max) local_max = vm;
#endif
    ctx->max_per_thread[tid] = local_max;
    if (local_bad) ctx->bad.store(1, std::memory_order_relaxed);
}

static bool mxp_scan_f32_rect(
    int rows, int cols, const float *ptr, int ld, float &out_max_abs) {
    out_max_abs = 0.0f;
    if (rows <= 0 || cols <= 0) return true;
    MxpF32MaxCtx ctx = {};
    ctx.ptr = ptr;
    ctx.ld = static_cast<size_t>(ld);
    ctx.rows = rows;
    ctx.cols = cols;
    ctx.bad.store(0, std::memory_order_relaxed);
    int nw = 1;
    if (static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) >= 65536ULL && cols >= 16) {
        nw = mxp_run_team_or_gcd(kMxpAllTeamMax, mxp_f32_max_worker, &ctx);
    } else {
        mxp_f32_max_worker(0, 1, &ctx);
    }
    if (ctx.bad.load(std::memory_order_relaxed) != 0) return false;
    float best = 0.0f;
    for (int t = 0; t < nw; ++t) {
        if (ctx.max_per_thread[t] > best) best = ctx.max_per_thread[t];
    }
    out_max_abs = best;
    return std::isfinite(best);
}

static bool mxp_encode_pack_trans(
    id<MTLComputeCommandEncoder> enc,
    const MxpMetalPipelines &pipes,
    int prec,
    id<MTLBuffer> src_buf, int src_ld, int src_row0, int src_col0,
    int rows, int cols, int rows_pad, int cols_pad, float scale,
    id<MTLBuffer> dst_buf) {
    id<MTLComputePipelineState> pso = nil;
    if (prec == OZAKI_MXP_PREC_FP32) pso = pipes.pso_pack_trans_f32;
    else if (prec == OZAKI_MXP_PREC_BF16) pso = pipes.pso_pack_trans_bf16;
    else if (prec == OZAKI_MXP_PREC_FP8) pso = pipes.pso_pack_trans_fp8;
    else pso = pipes.pso_pack_trans_f16;
    if (!pso) return false;

    ozaki_mxp_pack_params_t pp = {rows, cols, rows_pad, cols_pad, src_ld, src_row0, src_col0, scale};
    [enc setComputePipelineState:pso];
    [enc setBuffer:src_buf offset:0 atIndex:0];
    [enc setBuffer:dst_buf offset:0 atIndex:1];
    [enc setBytes:&pp length:sizeof(pp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((rows_pad + 31) / 32),
                                          static_cast<NSUInteger>((cols_pad + 31) / 32), 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

static bool mxp_encode_pack_copy(
    id<MTLComputeCommandEncoder> enc,
    const MxpMetalPipelines &pipes,
    int prec,
    id<MTLBuffer> src_buf, int src_ld, int src_row0, int src_col0,
    int n_cols, int k_rows, int n_pad, int k_pad, float scale,
    id<MTLBuffer> dst_buf) {
    id<MTLComputePipelineState> pso = nil;
    if (prec == OZAKI_MXP_PREC_FP32) pso = pipes.pso_pack_copy_f32;
    else if (prec == OZAKI_MXP_PREC_BF16) pso = pipes.pso_pack_copy_bf16;
    else if (prec == OZAKI_MXP_PREC_FP8) pso = pipes.pso_pack_copy_fp8;
    else pso = pipes.pso_pack_copy_f16;
    if (!pso) return false;

    ozaki_mxp_pack_params_t pp = {n_cols, k_rows, n_pad, k_pad, src_ld, src_row0, src_col0, scale};
    const int k_threads = (prec == OZAKI_MXP_PREC_FP8) ? (k_pad / 4) : k_pad;
    [enc setComputePipelineState:pso];
    [enc setBuffer:src_buf offset:0 atIndex:0];
    [enc setBuffer:dst_buf offset:0 atIndex:1];
    [enc setBytes:&pp length:sizeof(pp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((k_threads + 31) / 32),
                                          static_cast<NSUInteger>((n_pad + 7) / 8), 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

static bool mxp_encode_panel_scale_f32(
    id<MTLComputeCommandEncoder> enc,
    const MxpMetalPipelines &pipes,
    id<MTLBuffer> src_buf, int src_ld, int src_row0, int src_col0,
    int n_cols, int k_rows,
    id<MTLBuffer> scale_buf, size_t scale_off = 0, bool is_fp8 = false) {
    id<MTLComputePipelineState> pso_fin = is_fp8 ? pipes.pso_finalize_scale_fp8_f32 : pipes.pso_finalize_scale_f32;
    if (!pipes.pso_reduce_max_f32 || !pso_fin || !scale_buf) return false;
    ozaki_mxp_pack_params_t pp = {n_cols, k_rows, n_cols, k_rows, src_ld, src_row0, src_col0, 1.0f};
    const uint64_t total = static_cast<uint64_t>(n_cols) * static_cast<uint64_t>(k_rows);
    const NSUInteger tg_sz = 256u;
    NSUInteger num_tgs = static_cast<NSUInteger>((total + 255ULL) / 256ULL);
    if (num_tgs < 1u) num_tgs = 1u;
    if (num_tgs > 128u) num_tgs = 128u;

    [enc setComputePipelineState:pipes.pso_reduce_max_f32];
    [enc setBuffer:src_buf offset:0 atIndex:0];
    [enc setBuffer:scale_buf offset:scale_off atIndex:1];
    [enc setBytes:&pp length:sizeof(pp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];

    [enc setComputePipelineState:pso_fin];
    [enc setBuffer:scale_buf offset:scale_off atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    return true;
}

static bool mxp_encode_laswp_col(
    id<MTLComputeCommandEncoder> enc,
    const MxpMetalPipelines &pipes,
    MxpStorePrec store_prec,
    id<MTLBuffer> matrix_buf, int ld,
    int first_col, int first_cnt, int second_col, int second_cnt,
    uint32_t cycle_count,
    id<MTLBuffer> off_buf, id<MTLBuffer> rows_buf,
    id<MTLBuffer> diag_buf = nil) {
    const uint32_t total_cols = static_cast<uint32_t>(std::max(0, first_cnt) + std::max(0, second_cnt));
    if (total_cols == 0u || cycle_count == 0u) return true;
    id<MTLComputePipelineState> pso = nil;
    if (store_prec == MXP_STORE_FP32) pso = pipes.pso_laswp_f32;
    else if (store_prec == MXP_STORE_BF16) pso = pipes.pso_laswp_bf16;
    else pso = pipes.pso_laswp_f16;
    if (!pso || !off_buf || !rows_buf) return false;
    if (store_prec != MXP_STORE_FP32 && !diag_buf) return false;

    ozaki_mxp_laswp_params_t lp = {
        static_cast<uint32_t>(ld),
        static_cast<uint32_t>(first_col),
        static_cast<uint32_t>(std::max(0, first_cnt)),
        static_cast<uint32_t>(second_col),
        total_cols,
        cycle_count
    };
    /* 1 SIMDgroup per column (4 SIMDgroups = 128 threads per TG): 100% TLB hit + coalesced! */
    const NSUInteger sgw = std::max<NSUInteger>(pso.threadExecutionWidth, 1u);
    const NSUInteger sgs_per_tg = 4u;
    const NSUInteger tg = sgw * sgs_per_tg;
    const NSUInteger groups = static_cast<NSUInteger>((total_cols + sgs_per_tg - 1u) / sgs_per_tg);
    [enc setComputePipelineState:pso];
    [enc setBuffer:matrix_buf offset:0 atIndex:0];
    [enc setBuffer:off_buf offset:0 atIndex:1];
    [enc setBuffer:rows_buf offset:0 atIndex:2];
    [enc setBytes:&lp length:sizeof(lp) atIndex:3];
    if (store_prec != MXP_STORE_FP32) {
        [enc setBuffer:diag_buf offset:0 atIndex:4];
    }
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    return true;
}

static bool mxp_encode_pack_trans_dyn(
    id<MTLComputeCommandEncoder> enc,
    const MxpMetalPipelines &pipes,
    int prec,
    id<MTLBuffer> src_buf, int src_ld, int src_row0, int src_col0,
    int rows, int cols, int rows_pad, int cols_pad,
    id<MTLBuffer> scale_buf, size_t scale_off, id<MTLBuffer> dst_buf, size_t dst_off = 0) {
    id<MTLComputePipelineState> pso = nil;
    if (prec == OZAKI_MXP_PREC_FP32) pso = pipes.pso_pack_trans_dyn_f32;
    else if (prec == OZAKI_MXP_PREC_BF16) pso = pipes.pso_pack_trans_dyn_bf16;
    else if (prec == OZAKI_MXP_PREC_FP8) pso = pipes.pso_pack_trans_dyn_fp8;
    else pso = pipes.pso_pack_trans_dyn_f16;
    if (!pso || !scale_buf) return false;

    ozaki_mxp_pack_params_t pp = {rows, cols, rows_pad, cols_pad, src_ld, src_row0, src_col0, 1.0f};
    [enc setComputePipelineState:pso];
    [enc setBuffer:src_buf offset:0 atIndex:0];
    [enc setBuffer:dst_buf offset:dst_off atIndex:1];
    [enc setBytes:&pp length:sizeof(pp) atIndex:2];
    [enc setBuffer:scale_buf offset:scale_off atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((rows_pad + 31) / 32),
                                          static_cast<NSUInteger>((cols_pad + 31) / 32), 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

static bool mxp_encode_pack_trans_same(
    id<MTLComputeCommandEncoder> enc,
    const MxpMetalPipelines &pipes,
    MxpStorePrec store_prec,
    id<MTLBuffer> src_buf, int src_ld, int src_row0, int src_col0,
    int rows, int cols, int rows_pad, int cols_pad,
    id<MTLBuffer> dst_buf, size_t dst_off = 0) {
    id<MTLComputePipelineState> pso =
        (store_prec == MXP_STORE_BF16) ? pipes.pso_pack_trans_bf16_bf16 : pipes.pso_pack_trans_f16_f16;
    if (!pso) return false;
    ozaki_mxp_pack_params_t pp = {rows, cols, rows_pad, cols_pad, src_ld, src_row0, src_col0, 1.0f};
    [enc setComputePipelineState:pso];
    [enc setBuffer:src_buf offset:0 atIndex:0];
    [enc setBuffer:dst_buf offset:dst_off atIndex:1];
    [enc setBytes:&pp length:sizeof(pp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((rows_pad + 31) / 32),
                                          static_cast<NSUInteger>((cols_pad + 31) / 32), 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

static bool mxp_encode_pack_copy_same(
    id<MTLComputeCommandEncoder> enc,
    const MxpMetalPipelines &pipes,
    MxpStorePrec store_prec,
    id<MTLBuffer> src_buf, int src_ld, int src_row0, int src_col0,
    int n_cols, int k_rows, int n_pad, int k_pad,
    id<MTLBuffer> dst_buf) {
    id<MTLComputePipelineState> pso =
        (store_prec == MXP_STORE_BF16) ? pipes.pso_pack_copy_bf16_bf16 : pipes.pso_pack_copy_f16_f16;
    if (!pso) return false;
    ozaki_mxp_pack_params_t pp = {n_cols, k_rows, n_pad, k_pad, src_ld, src_row0, src_col0, 1.0f};
    [enc setComputePipelineState:pso];
    [enc setBuffer:src_buf offset:0 atIndex:0];
    [enc setBuffer:dst_buf offset:0 atIndex:1];
    [enc setBytes:&pp length:sizeof(pp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((k_pad + 31) / 32),
                                          static_cast<NSUInteger>((n_pad + 7) / 8), 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

static bool mxp_encode_pack_copy_dyn(
    id<MTLComputeCommandEncoder> enc,
    const MxpMetalPipelines &pipes,
    int prec,
    id<MTLBuffer> src_buf, int src_ld, int src_row0, int src_col0,
    int n_cols, int k_rows, int n_pad, int k_pad,
    id<MTLBuffer> scale_buf, size_t scale_off, id<MTLBuffer> dst_buf) {
    id<MTLComputePipelineState> pso = nil;
    if (prec == OZAKI_MXP_PREC_FP32) pso = pipes.pso_pack_copy_dyn_f32;
    else if (prec == OZAKI_MXP_PREC_BF16) pso = pipes.pso_pack_copy_dyn_bf16;
    else if (prec == OZAKI_MXP_PREC_FP8) pso = pipes.pso_pack_copy_dyn_fp8;
    else pso = pipes.pso_pack_copy_dyn_f16;
    if (!pso || !scale_buf) return false;

    ozaki_mxp_pack_params_t pp = {n_cols, k_rows, n_pad, k_pad, src_ld, src_row0, src_col0, 1.0f};
    const int k_threads = (prec == OZAKI_MXP_PREC_FP8) ? (k_pad / 4) : k_pad;
    [enc setComputePipelineState:pso];
    [enc setBuffer:src_buf offset:0 atIndex:0];
    [enc setBuffer:dst_buf offset:0 atIndex:1];
    [enc setBytes:&pp length:sizeof(pp) atIndex:2];
    [enc setBuffer:scale_buf offset:scale_off atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((k_threads + 31) / 32),
                                          static_cast<NSUInteger>((n_pad + 7) / 8), 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

static bool mxp_encode_gemm_dyn_dispatch(
    id<MTLComputeCommandEncoder> enc,
    const MxpMetalPipelines &pipes,
    int prec,
    id<MTLBuffer> a_pack, int a_row_off,
    id<MTLBuffer> b_pack, int b_row_off,
    id<MTLBuffer> c_buf, int c_ld, int c_row0, int c_col0,
    int M, int N, int M_pad, int N_pad, int K_pad,
    float alpha_eff, float beta, int swizzle_log2,
    int use_dyn_scale, id<MTLBuffer> scale_buf, size_t scale_off = 0) {
    id<MTLComputePipelineState> pso = nil;
    if (prec == OZAKI_MXP_PREC_FP32) pso = pipes.pso_gemm_dyn_f32;
    else if (prec == OZAKI_MXP_PREC_BF16) pso = pipes.pso_gemm_dyn_bf16;
    else if (prec == OZAKI_MXP_PREC_FP8) pso = pipes.pso_gemm_dyn_fp8;
    else pso = pipes.pso_gemm_dyn_f16;
    if (!pso || !scale_buf) return false;

    ozaki_mxp_gemm_params_t gp = {};
    gp.M = M;
    gp.N = N;
    gp.M_pad = M_pad;
    gp.N_pad = N_pad;
    gp.K_pad = K_pad;
    gp.c_ld = c_ld;
    gp.c_row0 = c_row0;
    gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off;
    gp.b_row_off = b_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = (beta == 0.0f) ? 0 : ((beta == 1.0f) ? 1 : 2);
    gp.alpha_eff = alpha_eff;
    gp.beta = beta;
    gp.use_dyn_scale = use_dyn_scale;

    const NSUInteger sgw = pso.threadExecutionWidth;
    const NSUInteger gx = static_cast<NSUInteger>(M_pad / pipes.tile_sn);
    const NSUInteger gy = static_cast<NSUInteger>(N_pad / pipes.tile_sm);
    [enc setComputePipelineState:pso];
    [enc setBuffer:a_pack offset:0 atIndex:0];
    [enc setBuffer:b_pack offset:0 atIndex:1];
    [enc setBuffer:c_buf offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc setBuffer:scale_buf offset:scale_off atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile_nsg), 1, 1)];
    return true;
}

static bool mxp_encode_gemm_dyn2_dispatch(
    id<MTLComputeCommandEncoder> enc,
    const MxpMetalPipelines &pipes,
    int prec,
    id<MTLBuffer> a_pack, int a_row_off,
    id<MTLBuffer> b_pack, int b_row_off,
    id<MTLBuffer> c_buf, int c_ld, int c_row0, int c_col0,
    int M, int N, int M_pad, int N_pad, int K_pad,
    float alpha_eff, float beta, int swizzle_log2,
    int use_dyn_mask, id<MTLBuffer> scale_buf, size_t sc_a_off, size_t sc_b_off) {
    id<MTLComputePipelineState> pso = nil;
    if (prec == OZAKI_MXP_PREC_FP32) pso = pipes.pso_gemm_dyn2_f32;
    else if (prec == OZAKI_MXP_PREC_BF16) pso = pipes.pso_gemm_dyn2_bf16;
    else if (prec == OZAKI_MXP_PREC_FP8) pso = pipes.pso_gemm_dyn2_fp8;
    else pso = pipes.pso_gemm_dyn2_f16;
    if (!pso || !scale_buf) return false;

    ozaki_mxp_gemm_params_t gp = {};
    gp.M = M;
    gp.N = N;
    gp.M_pad = M_pad;
    gp.N_pad = N_pad;
    gp.K_pad = K_pad;
    gp.c_ld = c_ld;
    gp.c_row0 = c_row0;
    gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off;
    gp.b_row_off = b_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = (beta == 0.0f) ? 0 : ((beta == 1.0f) ? 1 : 2);
    gp.alpha_eff = alpha_eff;
    gp.beta = beta;
    gp.use_dyn_scale = use_dyn_mask;

    const NSUInteger sgw = pso.threadExecutionWidth;
    const NSUInteger gx = static_cast<NSUInteger>(M_pad / pipes.tile_sn);
    const NSUInteger gy = static_cast<NSUInteger>(N_pad / pipes.tile_sm);
    [enc setComputePipelineState:pso];
    [enc setBuffer:a_pack offset:0 atIndex:0];
    [enc setBuffer:b_pack offset:0 atIndex:1];
    [enc setBuffer:c_buf offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc setBuffer:scale_buf offset:sc_a_off atIndex:4];
    [enc setBuffer:scale_buf offset:sc_b_off atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile_nsg), 1, 1)];
    return true;
}

static bool mxp_encode_gemm_c2_dispatch(
    id<MTLComputeCommandEncoder> enc,
    const MxpMetalPipelines &pipes,
    MxpStorePrec store_prec,
    id<MTLBuffer> a_pack, int a_row_off,
    id<MTLBuffer> b_pack, int b_row_off,
    id<MTLBuffer> c_buf, int c_ld, int c_row0, int c_col0,
    int M, int N, int M_pad, int N_pad, int K_pad,
    float alpha_eff, float beta, int swizzle_log2,
    id<MTLBuffer> bad_buf, size_t bad_off, id<MTLBuffer> diag_buf) {
    id<MTLComputePipelineState> pso =
        (store_prec == MXP_STORE_BF16) ? pipes.pso_gemm_bf16_cbf16 : pipes.pso_gemm_f16_c16;
    if (!pso || !bad_buf || !diag_buf) return false;

    ozaki_mxp_gemm_params_t gp = {};
    gp.M = M;
    gp.N = N;
    gp.M_pad = M_pad;
    gp.N_pad = N_pad;
    gp.K_pad = K_pad;
    gp.c_ld = c_ld;
    gp.c_row0 = c_row0;
    gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off;
    gp.b_row_off = b_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = (beta == 0.0f) ? 0 : ((beta == 1.0f) ? 1 : 2);
    gp.alpha_eff = alpha_eff;
    gp.beta = beta;

    const NSUInteger sgw = pso.threadExecutionWidth;
    const NSUInteger gx = static_cast<NSUInteger>(M_pad / pipes.tile_sn);
    const NSUInteger gy = static_cast<NSUInteger>(N_pad / pipes.tile_sm);
    [enc setComputePipelineState:pso];
    [enc setBuffer:a_pack offset:0 atIndex:0];
    [enc setBuffer:b_pack offset:0 atIndex:1];
    [enc setBuffer:c_buf offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc setBuffer:bad_buf offset:bad_off atIndex:4];
    [enc setBuffer:diag_buf offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile_nsg), 1, 1)];
    return true;
}

static bool mxp_encode_gemm_dispatch(
    id<MTLComputeCommandEncoder> enc,
    const MxpMetalPipelines &pipes,
    int prec,
    id<MTLBuffer> a_pack, int a_row_off,
    id<MTLBuffer> b_pack, int b_row_off,
    id<MTLBuffer> c_buf, int c_ld, int c_row0, int c_col0,
    int M, int N, int M_pad, int N_pad, int K_pad,
    float alpha_eff, float beta, int swizzle_log2) {
    id<MTLComputePipelineState> pso = nil;
    if (prec == OZAKI_MXP_PREC_FP32) pso = pipes.pso_gemm_f32;
    else if (prec == OZAKI_MXP_PREC_BF16) pso = pipes.pso_gemm_bf16;
    else if (prec == OZAKI_MXP_PREC_FP8) pso = pipes.pso_gemm_fp8;
    else pso = pipes.pso_gemm_f16;
    if (!pso) return false;

    ozaki_mxp_gemm_params_t gp = {};
    gp.M = M;
    gp.N = N;
    gp.M_pad = M_pad;
    gp.N_pad = N_pad;
    gp.K_pad = K_pad;
    gp.c_ld = c_ld;
    gp.c_row0 = c_row0;
    gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off;
    gp.b_row_off = b_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = (beta == 0.0f) ? 0 : ((beta == 1.0f) ? 1 : 2);
    gp.alpha_eff = alpha_eff;
    gp.beta = beta;

    const NSUInteger sgw = pso.threadExecutionWidth;
    const NSUInteger gx = static_cast<NSUInteger>(M_pad / pipes.tile_sn);
    const NSUInteger gy = static_cast<NSUInteger>(N_pad / pipes.tile_sm);
    [enc setComputePipelineState:pso];
    [enc setBuffer:a_pack offset:0 atIndex:0];
    [enc setBuffer:b_pack offset:0 atIndex:1];
    [enc setBuffer:c_buf offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile_nsg), 1, 1)];
    return true;
}

static inline MTLSize mxp_syrk_grid(const MxpMetalPipelines &pipes, int N_pad) {
    if (pipes.tile_sm == pipes.tile_sn) {
        const NSUInteger t = static_cast<NSUInteger>(N_pad / pipes.tile_sm);
        return MTLSizeMake((t * (t + 1u)) / 2u, 1, 1);
    }
    if (pipes.tile_sm == 2 * pipes.tile_sn) {
        const NSUInteger t = static_cast<NSUInteger>(N_pad / pipes.tile_sm);
        return MTLSizeMake((t * (t + 1u)) / 2u, 2, 1);
    }
    if (2 * pipes.tile_sm == pipes.tile_sn) {
        const NSUInteger t = static_cast<NSUInteger>(N_pad / pipes.tile_sn);
        return MTLSizeMake((t * (t + 1u)) / 2u, 2, 1);
    }
    return MTLSizeMake(static_cast<NSUInteger>(N_pad / pipes.tile_sn),
                       static_cast<NSUInteger>(N_pad / pipes.tile_sm), 1);
}

static bool mxp_encode_syrk_dispatch(
    id<MTLComputeCommandEncoder> enc,
    const MxpMetalPipelines &pipes,
    int prec,
    id<MTLBuffer> a_pack, int a_row_off,
    id<MTLBuffer> c_buf, int c_ld, int c_row0, int c_col0,
    int N, int N_pad, int K_pad,
    float alpha_eff, float beta, int swizzle_log2) {
    id<MTLComputePipelineState> pso = nil;
    if (prec == OZAKI_MXP_PREC_FP32) pso = pipes.pso_syrk_f32;
    else if (prec == OZAKI_MXP_PREC_BF16) pso = pipes.pso_syrk_bf16;
    else if (prec == OZAKI_MXP_PREC_FP8) pso = pipes.pso_syrk_fp8;
    else pso = pipes.pso_syrk_f16;
    if (!pso) return false;

    ozaki_mxp_gemm_params_t gp = {};
    gp.M = N;
    gp.N = N;
    gp.M_pad = N_pad;
    gp.N_pad = N_pad;
    gp.K_pad = K_pad;
    gp.c_ld = c_ld;
    gp.c_row0 = c_row0;
    gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off;
    gp.b_row_off = a_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = (beta == 0.0f) ? 0 : ((beta == 1.0f) ? 1 : 2);
    gp.alpha_eff = alpha_eff;
    gp.beta = beta;

    const NSUInteger sgw = pso.threadExecutionWidth;
    const MTLSize grid = mxp_syrk_grid(pipes, N_pad);
    [enc setComputePipelineState:pso];
    [enc setBuffer:a_pack offset:0 atIndex:0];
    [enc setBuffer:c_buf offset:0 atIndex:1];
    [enc setBytes:&gp length:sizeof(gp) atIndex:2];
    [enc dispatchThreadgroups:grid
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile_nsg), 1, 1)];
    return true;
}

static bool mxp_encode_syrk_dyn_dispatch(
    id<MTLComputeCommandEncoder> enc,
    const MxpMetalPipelines &pipes,
    int prec,
    id<MTLBuffer> a_pack, int a_row_off,
    id<MTLBuffer> c_buf, int c_ld, int c_row0, int c_col0,
    int N, int N_pad, int K_pad,
    float alpha_eff, float beta, int swizzle_log2,
    int use_dyn_scale, id<MTLBuffer> scale_buf, size_t scale_off) {
    id<MTLComputePipelineState> pso = nil;
    if (prec == OZAKI_MXP_PREC_FP32) pso = pipes.pso_syrk_dyn_f32;
    else if (prec == OZAKI_MXP_PREC_BF16) pso = pipes.pso_syrk_dyn_bf16;
    else if (prec == OZAKI_MXP_PREC_FP8) pso = pipes.pso_syrk_dyn_fp8;
    else pso = pipes.pso_syrk_dyn_f16;
    if (!pso || !scale_buf) return false;

    ozaki_mxp_gemm_params_t gp = {};
    gp.M = N;
    gp.N = N;
    gp.M_pad = N_pad;
    gp.N_pad = N_pad;
    gp.K_pad = K_pad;
    gp.c_ld = c_ld;
    gp.c_row0 = c_row0;
    gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off;
    gp.b_row_off = a_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = (beta == 0.0f) ? 0 : ((beta == 1.0f) ? 1 : 2);
    gp.alpha_eff = alpha_eff;
    gp.beta = beta;
    gp.use_dyn_scale = use_dyn_scale;

    const NSUInteger sgw = pso.threadExecutionWidth;
    const MTLSize grid = mxp_syrk_grid(pipes, N_pad);
    [enc setComputePipelineState:pso];
    [enc setBuffer:a_pack offset:0 atIndex:0];
    [enc setBuffer:c_buf offset:0 atIndex:1];
    [enc setBytes:&gp length:sizeof(gp) atIndex:2];
    [enc setBuffer:scale_buf offset:scale_off atIndex:3];
    [enc dispatchThreadgroups:grid
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile_nsg), 1, 1)];
    return true;
}

static bool mxp_encode_syrk_c2_dispatch(
    id<MTLComputeCommandEncoder> enc,
    const MxpMetalPipelines &pipes,
    MxpStorePrec store_prec,
    id<MTLBuffer> a_pack, int a_row_off,
    id<MTLBuffer> c_buf, int c_ld, int c_row0, int c_col0,
    int N, int N_pad, int K_pad,
    float alpha_eff, float beta, int swizzle_log2,
    id<MTLBuffer> bad_buf, size_t bad_off, id<MTLBuffer> diag_buf) {
    id<MTLComputePipelineState> pso =
        (store_prec == MXP_STORE_BF16) ? pipes.pso_syrk_bf16_cbf16 : pipes.pso_syrk_f16_c16;
    if (!pso || !bad_buf || !diag_buf) return false;

    ozaki_mxp_gemm_params_t gp = {};
    gp.M = N;
    gp.N = N;
    gp.M_pad = N_pad;
    gp.N_pad = N_pad;
    gp.K_pad = K_pad;
    gp.c_ld = c_ld;
    gp.c_row0 = c_row0;
    gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off;
    gp.b_row_off = a_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = (beta == 0.0f) ? 0 : ((beta == 1.0f) ? 1 : 2);
    gp.alpha_eff = alpha_eff;
    gp.beta = beta;

    const NSUInteger sgw = pso.threadExecutionWidth;
    const MTLSize grid = mxp_syrk_grid(pipes, N_pad);
    [enc setComputePipelineState:pso];
    [enc setBuffer:a_pack offset:0 atIndex:0];
    [enc setBuffer:c_buf offset:0 atIndex:1];
    [enc setBytes:&gp length:sizeof(gp) atIndex:2];
    [enc setBuffer:bad_buf offset:bad_off atIndex:3];
    [enc setBuffer:diag_buf offset:0 atIndex:4];
    [enc dispatchThreadgroups:grid
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile_nsg), 1, 1)];
    return true;
}

static bool mxp_encode_gemm_dual_dispatch(
    id<MTLComputeCommandEncoder> enc,
    const MxpMetalPipelines &pipes,
    MxpStorePrec store_prec,
    id<MTLBuffer> a_pack, int a_row_off,
    id<MTLBuffer> b_pack, int b_row_off,
    id<MTLBuffer> c_buf, int c_ld, int c_row0, int c_col0,
    id<MTLBuffer> u_pack, int u_stride,
    int M, int N, int M_pad, int N_pad, int K_pad,
    float alpha_eff, int swizzle_log2,
    id<MTLBuffer> bad_buf, size_t bad_off) {
    id<MTLComputePipelineState> pso =
        (store_prec == MXP_STORE_BF16) ? pipes.pso_gemm_dual_bf16_cbf16 : pipes.pso_gemm_dual_f16_c16;
    if (!pso || !bad_buf || !u_pack) return false;

    ozaki_mxp_gemm_params_t gp = {};
    gp.M = M;
    gp.N = N;
    gp.M_pad = M_pad;
    gp.N_pad = N_pad;
    gp.K_pad = K_pad;
    gp.c_ld = c_ld;
    gp.c_row0 = c_row0;
    gp.c_col0 = c_col0;
    gp.a_row_off = a_row_off;
    gp.b_row_off = b_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = 0;
    gp.alpha_eff = alpha_eff;
    gp.beta = 0.0f;
    gp.pad1 = u_stride;

    const NSUInteger sgw = pso.threadExecutionWidth;
    const NSUInteger gx = static_cast<NSUInteger>(M_pad / pipes.tile_sn);
    const NSUInteger gy = static_cast<NSUInteger>(N_pad / pipes.tile_sm);
    [enc setComputePipelineState:pso];
    [enc setBuffer:a_pack offset:0 atIndex:0];
    [enc setBuffer:b_pack offset:0 atIndex:1];
    [enc setBuffer:c_buf offset:0 atIndex:2];
    [enc setBuffer:u_pack offset:0 atIndex:3];
    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
    [enc setBuffer:bad_buf offset:bad_off atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile_nsg), 1, 1)];
    return true;
}

static bool mxp_encode_gemm_nn_direct_dispatch(
    id<MTLComputeCommandEncoder> enc,
    const MxpMetalPipelines &pipes,
    MxpStorePrec store_prec,
    int l_row0, int l_col0,
    id<MTLBuffer> b_pack, int b_row_off,
    id<MTLBuffer> c_buf, int c_ld, int c_row0, int c_col0,
    int M, int N, int M_pad, int N_pad, int K_exact,
    float alpha_eff, int swizzle_log2,
    id<MTLBuffer> bad_buf, size_t bad_off, id<MTLBuffer> diag_buf) {
    id<MTLComputePipelineState> pso =
        (store_prec == MXP_STORE_BF16) ? pipes.pso_gemm_nn_dir_bf16_cbf16 : pipes.pso_gemm_nn_dir_f16_c16;
    if (!pso || !bad_buf || !diag_buf) return false;

    ozaki_mxp_gemm_params_t gp = {};
    gp.M = M;
    gp.N = N;
    gp.M_pad = M_pad;
    gp.N_pad = N_pad;
    gp.K_pad = K_exact;
    gp.c_ld = c_ld;
    gp.c_row0 = c_row0;
    gp.c_col0 = c_col0;
    gp.a_row_off = l_row0;
    gp.b_row_off = b_row_off;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = 1;
    gp.alpha_eff = alpha_eff;
    gp.beta = 1.0f;
    gp.use_dyn_scale = l_col0;

    const NSUInteger sgw = pso.threadExecutionWidth;
    const NSUInteger gx = static_cast<NSUInteger>(M_pad / pipes.tile_sn);
    const NSUInteger gy = static_cast<NSUInteger>(N_pad / pipes.tile_sm);
    [enc setComputePipelineState:pso];
    [enc setBuffer:b_pack offset:0 atIndex:0];
    [enc setBuffer:c_buf offset:0 atIndex:1];
    [enc setBytes:&gp length:sizeof(gp) atIndex:2];
    [enc setBuffer:bad_buf offset:bad_off atIndex:3];
    [enc setBuffer:diag_buf offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile_nsg), 1, 1)];
    return true;
}

static bool mxp_encode_gemm_tn_direct_dispatch(
    id<MTLComputeCommandEncoder> enc,
    const MxpMetalPipelines &pipes,
    MxpStorePrec store_prec,
    int a_row0, int b_row0, int l_col0,
    id<MTLBuffer> c_buf, int c_ld, int c_row0, int c_col0,
    int M, int N, int M_pad, int N_pad, int K_exact,
    float alpha_eff, int swizzle_log2,
    id<MTLBuffer> bad_buf, size_t bad_off, id<MTLBuffer> diag_buf) {
    id<MTLComputePipelineState> pso =
        (store_prec == MXP_STORE_BF16) ? pipes.pso_gemm_tn_dir_bf16_cbf16 : pipes.pso_gemm_tn_dir_f16_c16;
    if (!pso || !bad_buf || !diag_buf) return false;

    ozaki_mxp_gemm_params_t gp = {};
    gp.M = M;
    gp.N = N;
    gp.M_pad = M_pad;
    gp.N_pad = N_pad;
    gp.K_pad = K_exact;
    gp.c_ld = c_ld;
    gp.c_row0 = c_row0;
    gp.c_col0 = c_col0;
    gp.a_row_off = a_row0;
    gp.b_row_off = b_row0;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = 1;
    gp.alpha_eff = alpha_eff;
    gp.beta = 1.0f;
    gp.use_dyn_scale = l_col0;

    const NSUInteger sgw = pso.threadExecutionWidth;
    const NSUInteger gx = static_cast<NSUInteger>(M_pad / pipes.tile_sn);
    const NSUInteger gy = static_cast<NSUInteger>(N_pad / pipes.tile_sm);
    [enc setComputePipelineState:pso];
    [enc setBuffer:c_buf offset:0 atIndex:0];
    [enc setBytes:&gp length:sizeof(gp) atIndex:1];
    [enc setBuffer:bad_buf offset:bad_off atIndex:2];
    [enc setBuffer:diag_buf offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile_nsg), 1, 1)];
    return true;
}

static bool mxp_encode_syrk_direct_dispatch(
    id<MTLComputeCommandEncoder> enc,
    const MxpMetalPipelines &pipes,
    MxpStorePrec store_prec,
    int l_row0, int l_col0,
    id<MTLBuffer> c_buf, int c_ld, int c_row0, int c_col0,
    int N, int N_pad, int K_exact,
    float alpha_eff, int swizzle_log2,
    id<MTLBuffer> bad_buf, size_t bad_off, id<MTLBuffer> diag_buf) {
    id<MTLComputePipelineState> pso =
        (store_prec == MXP_STORE_BF16) ? pipes.pso_syrk_dir_bf16_cbf16 : pipes.pso_syrk_dir_f16_c16;
    if (!pso || !bad_buf || !diag_buf) return false;

    ozaki_mxp_gemm_params_t gp = {};
    gp.M = N;
    gp.N = N;
    gp.M_pad = N_pad;
    gp.N_pad = N_pad;
    gp.K_pad = K_exact;
    gp.c_ld = c_ld;
    gp.c_row0 = c_row0;
    gp.c_col0 = c_col0;
    gp.a_row_off = l_row0;
    gp.b_row_off = l_row0;
    gp.swizzle_log2 = swizzle_log2;
    gp.beta_mode = 1;
    gp.alpha_eff = alpha_eff;
    gp.beta = 1.0f;
    gp.use_dyn_scale = l_col0;

    const NSUInteger sgw = pso.threadExecutionWidth;
    const MTLSize grid = mxp_syrk_grid(pipes, N_pad);
    [enc setComputePipelineState:pso];
    [enc setBuffer:c_buf offset:0 atIndex:0];
    [enc setBytes:&gp length:sizeof(gp) atIndex:1];
    [enc setBuffer:bad_buf offset:bad_off atIndex:2];
    [enc setBuffer:diag_buf offset:0 atIndex:3];
    [enc dispatchThreadgroups:grid
        threadsPerThreadgroup:MTLSizeMake(sgw * static_cast<NSUInteger>(pipes.tile_nsg), 1, 1)];
    return true;
}

/* ============================================================================
 * 4. CPU FP32 Panel, SLASWP, STRSM, SPOTRF, SSYRK & Optional STRTRI
 *    (Directly on A_f32, reusing ozaki_cpu_sme_neon_sgemm & ozaki_sme_run_team)
 * ============================================================================ */

static inline int mxp_split_half_aligned(int n, int align) {
    const int half = n / 2;
    const int aligned = ((half + align - 1) / align) * align;
    return (aligned > 0 && aligned < n) ? aligned : half;
}

/* ---- SLASWP ---- */
struct MxpSlaswpCtx {
    float *A;
    size_t n_sz;
    size_t ld;
    int k1;
    int k2;
    const int *ipiv;
};

static void mxp_slaswp_range(
    size_t c0, size_t c1, float *A, size_t ld, int k1, int k2, const int *ipiv) {
    if (ld >= 2048u) {
        for (size_t c = c0; c < c1; ++c) {
            float *col = A + c * ld;
            for (int i = k1; i < k2; ++i) {
                const int p = ipiv[i];
                if (p != i) {
                    const float t = col[i];
                    col[i] = col[p];
                    col[p] = t;
                }
            }
        }
        return;
    }
    size_t c = c0;
    for (; c + 3u < c1; c += 4u) {
        float *col0 = A + (c + 0u) * ld;
        float *col1 = A + (c + 1u) * ld;
        float *col2 = A + (c + 2u) * ld;
        float *col3 = A + (c + 3u) * ld;
        for (int i = k1; i < k2; ++i) {
            const int p = ipiv[i];
            if (p != i) {
                const float t0 = col0[i]; col0[i] = col0[p]; col0[p] = t0;
                const float t1 = col1[i]; col1[i] = col1[p]; col1[p] = t1;
                const float t2 = col2[i]; col2[i] = col2[p]; col2[p] = t2;
                const float t3 = col3[i]; col3[i] = col3[p]; col3[p] = t3;
            }
        }
    }
    for (; c < c1; ++c) {
        float *col = A + c * ld;
        for (int i = k1; i < k2; ++i) {
            const int p = ipiv[i];
            if (p != i) {
                const float t = col[i];
                col[i] = col[p];
                col[p] = t;
            }
        }
    }
}

static void mxp_slaswp_worker(int tid, int nthreads, void *opaque) {
    const MxpSlaswpCtx *ctx = static_cast<const MxpSlaswpCtx *>(opaque);
    const size_t c0 = (ctx->n_sz * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads);
    const size_t c1 = (ctx->n_sz * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads);
    if (c0 < c1) {
        mxp_slaswp_range(c0, c1, ctx->A, ctx->ld, ctx->k1, ctx->k2, ctx->ipiv);
    }
}

static void mxp_slaswp(int n, float *A, int ld, int k1, int k2, const int *ipiv) {
    if (n <= 0 || k1 >= k2) return;
    const size_t n_sz = static_cast<size_t>(n);
    const size_t ld_sz = static_cast<size_t>(ld);
    if (static_cast<uint64_t>(n) * static_cast<uint64_t>(k2 - k1) >= 8192ULL && n >= 16) {
        MxpSlaswpCtx ctx = {A, n_sz, ld_sz, k1, k2, ipiv};
        mxp_run_team_or_gcd(kMxpAllTeamMax, mxp_slaswp_worker, &ctx);
        return;
    }
    mxp_slaswp_range(0u, n_sz, A, ld_sz, k1, k2, ipiv);
}

/* ---- STRSM Left Lower Unit ---- */
static void mxp_strsm_left_leaf_range(
    int m, size_t c0, size_t c1, const float *lp, float *B, size_t ldb) {
    const size_t m_sz = static_cast<size_t>(m);
    float tmp[4][kMxpTrsmLeftBlock];
    size_t c = c0;
    for (; c + 3u < c1; c += 4u) {
        float *b0 = B + (c + 0u) * ldb;
        float *b1 = B + (c + 1u) * ldb;
        float *b2 = B + (c + 2u) * ldb;
        float *b3 = B + (c + 3u) * ldb;
        std::memcpy(tmp[0], b0, m_sz * sizeof(float));
        std::memcpy(tmp[1], b1, m_sz * sizeof(float));
        std::memcpy(tmp[2], b2, m_sz * sizeof(float));
        std::memcpy(tmp[3], b3, m_sz * sizeof(float));
        for (int k = 0; k < m; ++k) {
            const float *lk = lp + static_cast<size_t>(k) * m_sz;
            const float s0 = tmp[0][k], s1 = tmp[1][k], s2 = tmp[2][k], s3 = tmp[3][k];
            int i = k + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t v0 = vdupq_n_f32(s0);
            const float32x4_t v1 = vdupq_n_f32(s1);
            const float32x4_t v2 = vdupq_n_f32(s2);
            const float32x4_t v3 = vdupq_n_f32(s3);
            for (; i + 7 < m; i += 8) {
                const float32x4_t lv0 = vld1q_f32(lk + i);
                const float32x4_t lv1 = vld1q_f32(lk + i + 4);
                vst1q_f32(tmp[0] + i,     vfmsq_f32(vld1q_f32(tmp[0] + i),     lv0, v0));
                vst1q_f32(tmp[0] + i + 4, vfmsq_f32(vld1q_f32(tmp[0] + i + 4), lv1, v0));
                vst1q_f32(tmp[1] + i,     vfmsq_f32(vld1q_f32(tmp[1] + i),     lv0, v1));
                vst1q_f32(tmp[1] + i + 4, vfmsq_f32(vld1q_f32(tmp[1] + i + 4), lv1, v1));
                vst1q_f32(tmp[2] + i,     vfmsq_f32(vld1q_f32(tmp[2] + i),     lv0, v2));
                vst1q_f32(tmp[2] + i + 4, vfmsq_f32(vld1q_f32(tmp[2] + i + 4), lv1, v2));
                vst1q_f32(tmp[3] + i,     vfmsq_f32(vld1q_f32(tmp[3] + i),     lv0, v3));
                vst1q_f32(tmp[3] + i + 4, vfmsq_f32(vld1q_f32(tmp[3] + i + 4), lv1, v3));
            }
            for (; i + 3 < m; i += 4) {
                const float32x4_t lv = vld1q_f32(lk + i);
                vst1q_f32(tmp[0] + i, vfmsq_f32(vld1q_f32(tmp[0] + i), lv, v0));
                vst1q_f32(tmp[1] + i, vfmsq_f32(vld1q_f32(tmp[1] + i), lv, v1));
                vst1q_f32(tmp[2] + i, vfmsq_f32(vld1q_f32(tmp[2] + i), lv, v2));
                vst1q_f32(tmp[3] + i, vfmsq_f32(vld1q_f32(tmp[3] + i), lv, v3));
            }
#endif
            for (; i < m; ++i) {
                const float lv = lk[i];
                tmp[0][i] -= lv * s0;
                tmp[1][i] -= lv * s1;
                tmp[2][i] -= lv * s2;
                tmp[3][i] -= lv * s3;
            }
        }
        std::memcpy(b0, tmp[0], m_sz * sizeof(float));
        std::memcpy(b1, tmp[1], m_sz * sizeof(float));
        std::memcpy(b2, tmp[2], m_sz * sizeof(float));
        std::memcpy(b3, tmp[3], m_sz * sizeof(float));
    }
    for (; c < c1; ++c) {
        float *bc = B + c * ldb;
        std::memcpy(tmp[0], bc, m_sz * sizeof(float));
        for (int k = 0; k < m; ++k) {
            const float *lk = lp + static_cast<size_t>(k) * m_sz;
            const float s0 = tmp[0][k];
            int i = k + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t v0 = vdupq_n_f32(s0);
            for (; i + 3 < m; i += 4) {
                vst1q_f32(tmp[0] + i, vfmsq_f32(vld1q_f32(tmp[0] + i), vld1q_f32(lk + i), v0));
            }
#endif
            for (; i < m; ++i) tmp[0][i] -= lk[i] * s0;
        }
        std::memcpy(bc, tmp[0], m_sz * sizeof(float));
    }
}

struct MxpStrsmLeftCtx {
    int m;
    size_t n_sz;
    const float *lp;
    float *B;
    size_t ldb;
};

static void mxp_strsm_left_worker(int tid, int nthreads, void *opaque) {
    const MxpStrsmLeftCtx *ctx = static_cast<const MxpStrsmLeftCtx *>(opaque);
    const size_t c0 = (ctx->n_sz * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads);
    const size_t c1 = (ctx->n_sz * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads);
    if (c0 < c1) {
        mxp_strsm_left_leaf_range(ctx->m, c0, c1, ctx->lp, ctx->B, ctx->ldb);
    }
}

static int mxp_strsm_left_lower_unit_rec(
    int m, int n, const float *L, int ldl, float *B, int ldb) {
    if (m <= 0 || n <= 0) return 0;
    if (m <= kMxpTrsmLeftBlock) {
        float lp[kMxpTrsmLeftBlock * kMxpTrsmLeftBlock];
        for (int k = 0; k < m; ++k) {
            const float *lk = L + static_cast<size_t>(k) * static_cast<size_t>(ldl);
            float *dst = lp + static_cast<size_t>(k) * static_cast<size_t>(m);
            for (int i = k + 1; i < m; ++i) dst[i] = lk[i];
        }
        if (n < 256) {
            mxp_strsm_left_leaf_range(m, 0u, static_cast<size_t>(n), lp, B, static_cast<size_t>(ldb));
        } else {
            MxpStrsmLeftCtx ctx = {m, static_cast<size_t>(n), lp, B, static_cast<size_t>(ldb)};
            mxp_run_team_or_gcd(kMxpAllTeamMax, mxp_strsm_left_worker, &ctx);
        }
        return 0;
    }
    const int m1 = mxp_split_half_aligned(m, kMxpTrsmLeftBlock);
    const int m2 = m - m1;
    if (mxp_strsm_left_lower_unit_rec(m1, n, L, ldl, B, ldb) != 0) return 1;
    if (ozaki_cpu_sme_neon_sgemm(
            OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
            m2, n, m1, -1.0f, L + static_cast<size_t>(m1), ldl,
            B, ldb, 1.0f, B + static_cast<size_t>(m1), ldb) != 0) {
        return 1;
    }
    return mxp_strsm_left_lower_unit_rec(
        m2, n, L + static_cast<size_t>(m1) * static_cast<size_t>(ldl) + static_cast<size_t>(m1),
        ldl, B + static_cast<size_t>(m1), ldb);
}

static int mxp_strsm_left_lower_unit(int m, int n, const float *L, int ldl, float *B, int ldb) {
    if (m >= 256 && n > 4096) {
        for (int c0 = 0; c0 < n; c0 += 4096) {
            const int nc = std::min(4096, n - c0);
            if (mxp_strsm_left_lower_unit_rec(
                    m, nc, L, ldl, B + static_cast<size_t>(c0) * static_cast<size_t>(ldb), ldb) != 0) {
                return 1;
            }
        }
        return 0;
    }
    return mxp_strsm_left_lower_unit_rec(m, n, L, ldl, B, ldb);
}

/* ---- Guarded SGETRF Panel (NEON leaf + SME/NEON SGEMM recursion) ---- */
static void mxp_isamax_range_f32(
    const float *cj, int start, int end, float &out_max, int &out_piv, bool &out_nan) {
    out_nan = false;
    if (start >= end) {
        out_max = -1.0f;
        out_piv = -1;
        return;
    }
    int piv = start;
    float max_abs = std::fabs(cj[start]);
    if (!std::isfinite(cj[start])) {
        out_nan = true;
        out_max = INFINITY;
        out_piv = start;
        return;
    }
    int i = start + 1;
#if defined(__APPLE__) && defined(__aarch64__)
    while (i + 64 <= end) {
        float32x4_t m0 = vabsq_f32(vld1q_f32(cj + i));
        float32x4_t m1 = vabsq_f32(vld1q_f32(cj + i + 4));
        float32x4_t m2 = vabsq_f32(vld1q_f32(cj + i + 8));
        float32x4_t m3 = vabsq_f32(vld1q_f32(cj + i + 12));
        for (int r = i + 16; r < i + 64; r += 16) {
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(cj + r)));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(cj + r + 4)));
            m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(cj + r + 8)));
            m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(cj + r + 12)));
        }
        const float blk_max = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        if (!(blk_max <= max_abs)) {
            for (int r = i; r < i + 64; ++r) {
                const float raw = cj[r];
                if (!std::isfinite(raw)) {
                    out_nan = true;
                    out_max = INFINITY;
                    out_piv = r;
                    return;
                }
                const float v = std::fabs(raw);
                if (v > max_abs) {
                    max_abs = v;
                    piv = r;
                }
            }
        }
        i += 64;
    }
#endif
    for (; i < end; ++i) {
        const float raw = cj[i];
        if (!std::isfinite(raw)) {
            out_nan = true;
            out_max = INFINITY;
            out_piv = i;
            return;
        }
        const float v = std::fabs(raw);
        if (v > max_abs) {
            max_abs = v;
            piv = i;
        }
    }
    out_max = max_abs;
    out_piv = piv;
}

static void mxp_sgetrf_scale_rank1_rows(
    float *buf, size_t ld, int j, int jb_end, float inv_diag,
    const float *u_row, int r0, int r1,
    bool want_next_isamax = false,
    float *out_next_max = nullptr, int *out_next_piv = nullptr, bool *out_next_nan = nullptr) {
    const bool fuse_next = want_next_isamax && (j + 1 < jb_end) &&
                           out_next_max && out_next_piv && out_next_nan;
    if (r0 >= r1) {
        if (fuse_next) {
            *out_next_max = -1.0f;
            *out_next_piv = -1;
            *out_next_nan = false;
        }
        return;
    }
    float *cj = buf + static_cast<size_t>(j) * ld;
    const int rem_cols = jb_end - (j + 1);
    float *c_next = fuse_next ? (buf + static_cast<size_t>(j + 1) * ld) : nullptr;
    const float s_next = fuse_next ? u_row[0] : 0.0f;
    const bool next_fused = fuse_next && (s_next != 0.0f);

    float *cols[7];
    float su[7];
#if defined(__APPLE__) && defined(__aarch64__)
    float32x4_t vu[7];
#endif
    int active = 0;
    const int c_start = next_fused ? 1 : 0;
    for (int c = c_start; c < rem_cols; ++c) {
        const float s = u_row[c];
        if (s != 0.0f) {
            cols[active] = buf + static_cast<size_t>(j + 1 + c) * ld;
            su[active] = s;
#if defined(__APPLE__) && defined(__aarch64__)
            vu[active] = vdupq_n_f32(s);
#endif
            ++active;
        }
    }

    float best_max = -1.0f;
    int best_piv = -1;
    bool best_nan = false;

    int r = r0;
#if defined(__APPLE__) && defined(__aarch64__)
    const float32x4_t vinv = vdupq_n_f32(inv_diag);
    if (next_fused) {
        const float32x4_t vs_next = vdupq_n_f32(s_next);
        const uint32x4_t vexp = vdupq_n_u32(0x7F800000u);
        uint32x4_t vbad = vdupq_n_u32(0u);
        for (; r + 7 < r1; r += 8) {
            const float32x4_t l0 = vmulq_f32(vld1q_f32(cj + r), vinv);
            const float32x4_t l1 = vmulq_f32(vld1q_f32(cj + r + 4), vinv);
            vst1q_f32(cj + r, l0);
            vst1q_f32(cj + r + 4, l1);
            const float32x4_t n0 = vfmsq_f32(vld1q_f32(c_next + r), l0, vs_next);
            const float32x4_t n1 = vfmsq_f32(vld1q_f32(c_next + r + 4), l1, vs_next);
            vst1q_f32(c_next + r, n0);
            vst1q_f32(c_next + r + 4, n1);
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(n0), vexp), vexp));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(n1), vexp), vexp));
            const float bmax = vmaxvq_f32(vmaxq_f32(vabsq_f32(n0), vabsq_f32(n1)));
            if (!(bmax <= best_max)) {
                for (int k = r; k < r + 8; ++k) {
                    const float raw = c_next[k];
                    if (!std::isfinite(raw)) {
                        best_nan = true;
                        best_max = INFINITY;
                        best_piv = k;
                    } else if (!best_nan) {
                        const float av = std::fabs(raw);
                        if (av > best_max) {
                            best_max = av;
                            best_piv = k;
                        }
                    }
                }
            }
            for (int a = 0; a < active; ++a) {
                float *cc = cols[a];
                const float32x4_t s = vu[a];
                vst1q_f32(cc + r,     vfmsq_f32(vld1q_f32(cc + r),     l0, s));
                vst1q_f32(cc + r + 4, vfmsq_f32(vld1q_f32(cc + r + 4), l1, s));
            }
        }
        if ((vgetq_lane_u32(vbad, 0) | vgetq_lane_u32(vbad, 1) |
             vgetq_lane_u32(vbad, 2) | vgetq_lane_u32(vbad, 3)) != 0u) {
            best_nan = true;
            best_max = INFINITY;
        }
    } else {
        for (; r + 7 < r1; r += 8) {
            const float32x4_t l0 = vmulq_f32(vld1q_f32(cj + r), vinv);
            const float32x4_t l1 = vmulq_f32(vld1q_f32(cj + r + 4), vinv);
            vst1q_f32(cj + r, l0);
            vst1q_f32(cj + r + 4, l1);
            for (int a = 0; a < active; ++a) {
                float *cc = cols[a];
                const float32x4_t s = vu[a];
                vst1q_f32(cc + r,     vfmsq_f32(vld1q_f32(cc + r),     l0, s));
                vst1q_f32(cc + r + 4, vfmsq_f32(vld1q_f32(cc + r + 4), l1, s));
            }
        }
        for (; r + 3 < r1; r += 4) {
            const float32x4_t l0 = vmulq_f32(vld1q_f32(cj + r), vinv);
            vst1q_f32(cj + r, l0);
            for (int a = 0; a < active; ++a) {
                float *cc = cols[a];
                vst1q_f32(cc + r, vfmsq_f32(vld1q_f32(cc + r), l0, vu[a]));
            }
        }
    }
#endif
    for (; r < r1; ++r) {
        const float lv = cj[r] * inv_diag;
        cj[r] = lv;
        if (next_fused) {
            const float nv = c_next[r] - lv * s_next;
            c_next[r] = nv;
            if (!std::isfinite(nv)) {
                best_nan = true;
                best_max = INFINITY;
                best_piv = r;
            } else if (!best_nan) {
                const float av = std::fabs(nv);
                if (av > best_max) {
                    best_max = av;
                    best_piv = r;
                }
            }
        }
        for (int a = 0; a < active; ++a) {
            cols[a][r] -= lv * su[a];
        }
    }

    if (fuse_next) {
        if (next_fused) {
            *out_next_max = best_max;
            *out_next_piv = best_piv;
            *out_next_nan = best_nan;
        } else {
            mxp_isamax_range_f32(c_next, r0, r1, *out_next_max, *out_next_piv, *out_next_nan);
        }
    }
}

static void mxp_sgetrf_leaf_update_rows(
    float *buf, size_t ld, int jb0, int kb, int c_start, int c_end, int r0, int r1) {
    if (r0 >= r1) return;
    const float *L_cols[8];
    for (int k = 0; k < kb; ++k) L_cols[k] = buf + static_cast<size_t>(jb0 + k) * ld;
    /* Tile rows in 1024-row strips so L_cols[0..7] (32 KB) stays 100% L1D hot across all right cols! */
    for (int rb = r0; rb < r1; rb += 1024) {
        const int re = std::min(rb + 1024, r1);
        int c = c_start;
        for (; c + 3 < c_end; c += 4) {
            float *c0 = buf + static_cast<size_t>(c + 0) * ld;
            float *c1 = buf + static_cast<size_t>(c + 1) * ld;
            float *c2 = buf + static_cast<size_t>(c + 2) * ld;
            float *c3 = buf + static_cast<size_t>(c + 3) * ld;
            float s0[8], s1[8], s2[8], s3[8];
#if defined(__APPLE__) && defined(__aarch64__)
            float32x4_t u0[8], u1[8], u2[8], u3[8];
#endif
            for (int k = 0; k < kb; ++k) {
                s0[k] = c0[jb0 + k]; s1[k] = c1[jb0 + k];
                s2[k] = c2[jb0 + k]; s3[k] = c3[jb0 + k];
#if defined(__APPLE__) && defined(__aarch64__)
                u0[k] = vdupq_n_f32(s0[k]); u1[k] = vdupq_n_f32(s1[k]);
                u2[k] = vdupq_n_f32(s2[k]); u3[k] = vdupq_n_f32(s3[k]);
#endif
            }
            int r = rb;
#if defined(__APPLE__) && defined(__aarch64__)
            for (; r + 7 < re; r += 8) {
                float32x4_t a0 = vld1q_f32(c0 + r), b0 = vld1q_f32(c0 + r + 4);
                float32x4_t a1 = vld1q_f32(c1 + r), b1 = vld1q_f32(c1 + r + 4);
                float32x4_t a2 = vld1q_f32(c2 + r), b2 = vld1q_f32(c2 + r + 4);
                float32x4_t a3 = vld1q_f32(c3 + r), b3 = vld1q_f32(c3 + r + 4);
                for (int k = 0; k < kb; ++k) {
                    const float32x4_t lv0 = vld1q_f32(L_cols[k] + r);
                    const float32x4_t lv1 = vld1q_f32(L_cols[k] + r + 4);
                    a0 = vfmsq_f32(a0, lv0, u0[k]); b0 = vfmsq_f32(b0, lv1, u0[k]);
                    a1 = vfmsq_f32(a1, lv0, u1[k]); b1 = vfmsq_f32(b1, lv1, u1[k]);
                    a2 = vfmsq_f32(a2, lv0, u2[k]); b2 = vfmsq_f32(b2, lv1, u2[k]);
                    a3 = vfmsq_f32(a3, lv0, u3[k]); b3 = vfmsq_f32(b3, lv1, u3[k]);
                }
                vst1q_f32(c0 + r, a0); vst1q_f32(c0 + r + 4, b0);
                vst1q_f32(c1 + r, a1); vst1q_f32(c1 + r + 4, b1);
                vst1q_f32(c2 + r, a2); vst1q_f32(c2 + r + 4, b2);
                vst1q_f32(c3 + r, a3); vst1q_f32(c3 + r + 4, b3);
            }
            for (; r + 3 < re; r += 4) {
                float32x4_t a0 = vld1q_f32(c0 + r), a1 = vld1q_f32(c1 + r);
                float32x4_t a2 = vld1q_f32(c2 + r), a3 = vld1q_f32(c3 + r);
                for (int k = 0; k < kb; ++k) {
                    const float32x4_t lv = vld1q_f32(L_cols[k] + r);
                    a0 = vfmsq_f32(a0, lv, u0[k]); a1 = vfmsq_f32(a1, lv, u1[k]);
                    a2 = vfmsq_f32(a2, lv, u2[k]); a3 = vfmsq_f32(a3, lv, u3[k]);
                }
                vst1q_f32(c0 + r, a0); vst1q_f32(c1 + r, a1);
                vst1q_f32(c2 + r, a2); vst1q_f32(c3 + r, a3);
            }
#endif
            for (; r < re; ++r) {
                float v0 = c0[r], v1 = c1[r], v2 = c2[r], v3 = c3[r];
                for (int k = 0; k < kb; ++k) {
                    const float lv = L_cols[k][r];
                    v0 -= lv * s0[k]; v1 -= lv * s1[k];
                    v2 -= lv * s2[k]; v3 -= lv * s3[k];
                }
                c0[r] = v0; c1[r] = v1; c2[r] = v2; c3[r] = v3;
            }
        }
        for (; c < c_end; ++c) {
            float *cc = buf + static_cast<size_t>(c) * ld;
            float sc[8];
#if defined(__APPLE__) && defined(__aarch64__)
            float32x4_t uc[8];
#endif
            for (int k = 0; k < kb; ++k) {
                sc[k] = cc[jb0 + k];
#if defined(__APPLE__) && defined(__aarch64__)
                uc[k] = vdupq_n_f32(sc[k]);
#endif
            }
            int r = rb;
#if defined(__APPLE__) && defined(__aarch64__)
            for (; r + 3 < re; r += 4) {
                float32x4_t ac = vld1q_f32(cc + r);
                for (int k = 0; k < kb; ++k) ac = vfmsq_f32(ac, vld1q_f32(L_cols[k] + r), uc[k]);
                vst1q_f32(cc + r, ac);
            }
#endif
            for (; r < re; ++r) {
                float vc = cc[r];
                for (int k = 0; k < kb; ++k) vc -= L_cols[k][r] * sc[k];
                cc[r] = vc;
            }
        }
    }
}

/* Spin-sense barrier used EXCLUSIVELY on persistent ozaki_sme_run_team OS threads.
 * Cache-line padded (128B) so arrived and sense never false-share across cores. */
struct MxpTeamBarrier {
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

struct alignas(128) MxpPivSlot {
    float max_abs;
    int piv;
    bool has_nan;
};

struct MxpSgetrfLeafTeamCtx {
    float *buf;
    size_t ld;
    int m;
    int n;
    int k_min;
    int super_cnt;
    int super_w;
    int *ipiv;
    int expected_workers;
    bool started = false;
    int rejected;
    float cur_inv_diag;
    float cur_u[8];
    MxpPivSlot slots[kMxpAllTeamMax];
    MxpTeamBarrier bar;
};

static inline int mxp_panel_super_weight(void) {
    const int env_w = mxp_parse_pos_env_int("OZAKI_MXP_SUPER_W", 100, 300);
    return (env_w > 0) ? env_w : 135;
}

static void mxp_sgetrf_leaf_team_worker(int tid, int nthreads, void *opaque) {
    MxpSgetrfLeafTeamCtx *ctx = static_cast<MxpSgetrfLeafTeamCtx *>(opaque);
    if (nthreads != ctx->expected_workers) return;
    if (tid == 0) ctx->started = true;
    float *buf = ctx->buf;
    const size_t ld = ctx->ld;
    const int m = ctx->m;
    const int n = ctx->n;
    const int k_min = ctx->k_min;
    int *ipiv = ctx->ipiv;

    int r0 = 0, r1 = m;
    if (ctx->super_cnt > 0 && ctx->super_cnt < nthreads && ctx->super_w > 100) {
        const int chunks = (m + 3) / 4;
        const int total_w = ctx->super_cnt * ctx->super_w + (nthreads - ctx->super_cnt) * 100;
        const auto pw = [&](int t) -> int {
            return (t <= ctx->super_cnt) ? (t * ctx->super_w) : (ctx->super_cnt * ctx->super_w + (t - ctx->super_cnt) * 100);
        };
        const int c0 = static_cast<int>((static_cast<int64_t>(chunks) * pw(tid)) / total_w);
        const int c1 = static_cast<int>((static_cast<int64_t>(chunks) * pw(tid + 1)) / total_w);
        r0 = (tid == 0) ? 0 : std::min(m, c0 * 4);
        r1 = (tid == nthreads - 1) ? m : std::min(m, c1 * 4);
    } else {
        r0 = (tid == 0) ? 0 : (((m * tid) / nthreads) & ~3);
        r1 = (tid == nthreads - 1) ? m : (((m * (tid + 1)) / nthreads) & ~3);
    }
    int local_sense = 0;

    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = std::min(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        for (int j = jb0; j < jb_end; ++j) {
            const float *cj = buf + static_cast<size_t>(j) * ld;
            if (j == jb0) {
                const int sr = (r0 > j) ? r0 : j;
                mxp_isamax_range_f32(cj, sr, r1, ctx->slots[tid].max_abs, ctx->slots[tid].piv, ctx->slots[tid].has_nan);
            }
            ctx->bar.wait(local_sense);

            if (tid == 0) {
                bool any_nan = !std::isfinite(cj[j]);
                int piv = j;
                float max_abs = std::fabs(cj[j]);
                for (int t = 0; t < nthreads; ++t) {
                    if (ctx->slots[t].has_nan) any_nan = true;
                    if (!any_nan && ctx->slots[t].piv >= 0 && ctx->slots[t].max_abs > max_abs) {
                        max_abs = ctx->slots[t].max_abs;
                        piv = ctx->slots[t].piv;
                    }
                }
                if (any_nan) {
                    ctx->rejected = 1;
                } else {
                    ipiv[j] = piv;
                    if (piv != j) {
                        for (int c = jb0; c < jb_end; ++c) {
                            float *col = buf + static_cast<size_t>(c) * ld;
                            const float tmp = col[j];
                            col[j] = col[piv];
                            col[piv] = tmp;
                        }
                    }
                    const float diag = buf[static_cast<size_t>(j) * ld + static_cast<size_t>(j)];
                    const float ad = std::fabs(diag);
                    if (!std::isfinite(diag) || !(ad >= kMxpFp32PivotMin && ad <= kMxpFp32PivotMax)) {
                        ctx->rejected = 1;
                    } else {
                        ctx->cur_inv_diag = 1.0f / diag;
                        for (int c = j + 1; c < jb_end; ++c) {
                            ctx->cur_u[c - (j + 1)] = buf[static_cast<size_t>(c) * ld + static_cast<size_t>(j)];
                        }
                    }
                }
            }

            ctx->bar.wait(local_sense);
            if (ctx->rejected) return;

            if (j + 1 < m) {
                const int ur0 = (r0 > j + 1) ? r0 : (j + 1);
                const bool fuse_next = (j + 1 < jb_end);
                mxp_sgetrf_scale_rank1_rows(
                    buf, ld, j, jb_end, ctx->cur_inv_diag, ctx->cur_u, ur0, r1,
                    fuse_next,
                    fuse_next ? &ctx->slots[tid].max_abs : nullptr,
                    fuse_next ? &ctx->slots[tid].piv : nullptr,
                    fuse_next ? &ctx->slots[tid].has_nan : nullptr);
            }
            /* Only barrier after the last column of the 8-col microblock: for j+1 < jb_end,
             * fused isamax already computed local_max/piv/nan in-register while updating col j+1! */
            if (j + 1 == jb_end) {
                ctx->bar.wait(local_sense);
            }
        }

        if (jb0 > 0) {
            const int lc0 = (jb0 * tid) / nthreads;
            const int lc1 = (jb0 * (tid + 1)) / nthreads;
            for (int c = lc0; c < lc1; ++c) {
                float *col = buf + static_cast<size_t>(c) * ld;
                for (int j = jb0; j < jb_end; ++j) {
                    const int piv = ipiv[j];
                    if (piv != j) {
                        const float tmp = col[j];
                        col[j] = col[piv];
                        col[piv] = tmp;
                    }
                }
            }
        }
        const int n_right = n - jb_end;
        if (n_right > 0) {
            const int rc0 = jb_end + (n_right * tid) / nthreads;
            const int rc1 = jb_end + (n_right * (tid + 1)) / nthreads;
            for (int c = rc0; c < rc1; ++c) {
                float *col = buf + static_cast<size_t>(c) * ld;
                for (int j = jb0; j < jb_end; ++j) {
                    const int piv = ipiv[j];
                    if (piv != j) {
                        const float tmp = col[j];
                        col[j] = col[piv];
                        col[piv] = tmp;
                    }
                }
                float *ucol = col + jb0;
                for (int k = 0; k < kb; ++k) {
                    const float sk = ucol[k];
                    if (sk == 0.0f) continue;
                    const float *lk = buf + static_cast<size_t>(jb0 + k) * ld + jb0;
                    for (int i = k + 1; i < kb; ++i) ucol[i] -= lk[i] * sk;
                }
            }
        }
        ctx->bar.wait(local_sense);

        if (n_right > 0 && jb_end < m) {
            const int tr0 = (r0 > jb_end) ? r0 : jb_end;
            mxp_sgetrf_leaf_update_rows(buf, ld, jb0, kb, jb_end, n, tr0, r1);
            ctx->bar.wait(local_sense);
        }
    }
}

static int mxp_sgetrf_panel_leaf_guarded(int m, int n, float *buf, size_t ld, int *ipiv) {
    const int k_min = std::min(m, n);
    if (m >= 1024 && k_min >= 8 && ozaki_cpu_sme_neon_available()) {
        int sme = 0, neon = 0;
        ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
        const int env_team = mxp_parse_pos_env_int("OZAKI_MXP_PANEL_TEAM", 1, kMxpAllTeamMax);
        const int req_team = (env_team > 0) ? env_team : kMxpPanelTeamMax;
        const int team_n = ozaki_cpu_limit_threads(std::min(req_team, std::max(1, sme + neon)));
        if (team_n >= 2) {
            MxpSgetrfLeafTeamCtx ctx;
            ctx.buf = buf;
            ctx.ld = ld;
            ctx.m = m;
            ctx.n = n;
            ctx.k_min = k_min;
            ctx.super_cnt = mxp_hw_perflevel0_cpus();
            ctx.super_w = mxp_panel_super_weight();
            ctx.ipiv = ipiv;
            ctx.expected_workers = team_n;
            ctx.rejected = 0;
            ctx.cur_inv_diag = 0.0f;
            std::memset(ctx.cur_u, 0, sizeof(ctx.cur_u));
            ctx.bar.init(team_n);
            if (ozaki_sme_run_team(team_n, mxp_sgetrf_leaf_team_worker, &ctx) == 0 && ctx.started) {
                return ctx.rejected ? 1 : 0;
            }
        }
    }

    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = std::min(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        float next_max = 0.0f;
        int next_piv = jb0;
        bool next_nan = false;
        for (int j = jb0; j < jb_end; ++j) {
            float *cj = buf + static_cast<size_t>(j) * ld;
            float max_abs = next_max;
            int piv = next_piv;
            bool has_nan = next_nan;
            if (j == jb0) {
                mxp_isamax_range_f32(cj, j, m, max_abs, piv, has_nan);
            }
            if (has_nan || piv < 0) return 1;
            ipiv[j] = piv;
            if (piv != j) {
                for (int c = jb0; c < jb_end; ++c) {
                    float *col = buf + static_cast<size_t>(c) * ld;
                    const float tmp = col[j];
                    col[j] = col[piv];
                    col[piv] = tmp;
                }
            }
            const float diag = cj[j];
            const float ad = std::fabs(diag);
            if (!std::isfinite(diag) || !(ad >= kMxpFp32PivotMin && ad <= kMxpFp32PivotMax)) {
                return 1;
            }
            if (j + 1 >= m) continue;
            float u_row[8];
            for (int c = j + 1; c < jb_end; ++c) {
                u_row[c - (j + 1)] = buf[static_cast<size_t>(c) * ld + static_cast<size_t>(j)];
            }
            const bool fuse_next = (j + 1 < jb_end);
            mxp_sgetrf_scale_rank1_rows(
                buf, ld, j, jb_end, 1.0f / diag, u_row, j + 1, m,
                fuse_next,
                fuse_next ? &next_max : nullptr,
                fuse_next ? &next_piv : nullptr,
                fuse_next ? &next_nan : nullptr);
        }

        for (int c = 0; c < jb0; ++c) {
            float *col = buf + static_cast<size_t>(c) * ld;
            for (int j = jb0; j < jb_end; ++j) {
                const int piv = ipiv[j];
                if (piv != j) {
                    const float tmp = col[j];
                    col[j] = col[piv];
                    col[piv] = tmp;
                }
            }
        }
        const int n_right = n - jb_end;
        if (n_right > 0) {
            for (int c = jb_end; c < n; ++c) {
                float *col = buf + static_cast<size_t>(c) * ld;
                for (int j = jb0; j < jb_end; ++j) {
                    const int piv = ipiv[j];
                    if (piv != j) {
                        const float tmp = col[j];
                        col[j] = col[piv];
                        col[piv] = tmp;
                    }
                }
                float *ucol = col + jb0;
                for (int k = 0; k < kb; ++k) {
                    const float sk = ucol[k];
                    if (sk == 0.0f) continue;
                    const float *lk = buf + static_cast<size_t>(jb0 + k) * ld + jb0;
                    for (int i = k + 1; i < kb; ++i) ucol[i] -= lk[i] * sk;
                }
            }
            if (jb_end < m) {
                mxp_sgetrf_leaf_update_rows(buf, ld, jb0, kb, jb_end, n, jb_end, m);
            }
        }
    }
    return 0;
}

static int mxp_panel_leaf_block(void) {
    const int v = mxp_parse_pos_env_int("OZAKI_MXP_PANEL_LEAF", 16, 128);
    return (v >= 16) ? (v & ~7) : kMxpPanelLeafBlock;
}

static int mxp_sgetrf_panel_guarded(int m, int n, float *A, int lda, int *ipiv) {
    const int k_min = std::min(m, n);
    if (k_min <= 0) return 0;
    const int leaf_blk = mxp_panel_leaf_block();
    if (k_min <= leaf_blk) {
        return mxp_sgetrf_panel_leaf_guarded(m, n, A, static_cast<size_t>(lda), ipiv);
    }
    const int n1 = mxp_split_half_aligned(k_min, leaf_blk);
    const int n2 = n - n1;
    if (mxp_sgetrf_panel_guarded(m, n1, A, lda, ipiv) != 0) return 1;

    float *right = A + static_cast<size_t>(n1) * static_cast<size_t>(lda);
    mxp_slaswp(n2, right, lda, 0, n1, ipiv);
    if (mxp_strsm_left_lower_unit_rec(n1, n2, A, lda, right, lda) != 0) return 1;

    const int m2 = m - n1;
    if (m2 > 0 && n2 > 0) {
        if (ozaki_cpu_sme_neon_sgemm(
                OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                m2, n2, n1, -1.0f, A + static_cast<size_t>(n1), lda, right, lda,
                1.0f, right + static_cast<size_t>(n1), lda) != 0) {
            return 1;
        }
    }
    if (mxp_sgetrf_panel_guarded(m2, n2, right + static_cast<size_t>(n1), lda, ipiv + n1) != 0) {
        return 1;
    }
    const int k2 = std::min(m2, n2);
    for (int i = 0; i < k2; ++i) ipiv[n1 + i] += n1;
    mxp_slaswp(n1, A, lda, n1, n1 + k2, ipiv);
    return 0;
}

/* ---- STRSM Right Lower Trans, SPOTRF & CPU SSYRK (for Cholesky panels & small tails) ---- */
static void mxp_strsm_right_leaf_range(
    size_t m_sz, int n, size_t t0, size_t t1,
    const float *inv_diag, const float *lp, float *B, size_t ldb) {
    const size_t r_tile = 64u;
    const size_t n_sz = static_cast<size_t>(n);
    float tmp[kMxpTrsmRightBlock][64];
    for (size_t t = t0; t < t1; ++t) {
        const size_t r0 = t * r_tile;
        const size_t len = (r0 + r_tile <= m_sz) ? r_tile : (m_sz - r0);
        for (size_t j = 0; j < n_sz; ++j) {
            std::memcpy(tmp[j], B + j * ldb + r0, len * sizeof(float));
        }
        for (int k = 0; k < n; ++k) {
            const float inv = inv_diag[k];
            float *tk = tmp[k];
            size_t i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vinv = vdupq_n_f32(inv);
            for (; i + 7u < len; i += 8u) {
                vst1q_f32(tk + i,      vmulq_f32(vld1q_f32(tk + i),      vinv));
                vst1q_f32(tk + i + 4u, vmulq_f32(vld1q_f32(tk + i + 4u), vinv));
            }
            for (; i + 3u < len; i += 4u) {
                vst1q_f32(tk + i, vmulq_f32(vld1q_f32(tk + i), vinv));
            }
#endif
            for (; i < len; ++i) tk[i] *= inv;

            const float *lk = lp + static_cast<size_t>(k) * n_sz;
            int j = k + 1;
            for (; j + 3 < n; j += 4) {
                const float s0 = lk[j + 0], s1 = lk[j + 1], s2 = lk[j + 2], s3 = lk[j + 3];
                float *tj0 = tmp[j + 0], *tj1 = tmp[j + 1], *tj2 = tmp[j + 2], *tj3 = tmp[j + 3];
                size_t r = 0;
#if defined(__APPLE__) && defined(__aarch64__)
                const float32x4_t vs0 = vdupq_n_f32(s0), vs1 = vdupq_n_f32(s1);
                const float32x4_t vs2 = vdupq_n_f32(s2), vs3 = vdupq_n_f32(s3);
                for (; r + 7u < len; r += 8u) {
                    const float32x4_t tk0 = vld1q_f32(tk + r);
                    const float32x4_t tk1 = vld1q_f32(tk + r + 4u);
                    vst1q_f32(tj0 + r,      vfmsq_f32(vld1q_f32(tj0 + r),      vs0, tk0));
                    vst1q_f32(tj0 + r + 4u, vfmsq_f32(vld1q_f32(tj0 + r + 4u), vs0, tk1));
                    vst1q_f32(tj1 + r,      vfmsq_f32(vld1q_f32(tj1 + r),      vs1, tk0));
                    vst1q_f32(tj1 + r + 4u, vfmsq_f32(vld1q_f32(tj1 + r + 4u), vs1, tk1));
                    vst1q_f32(tj2 + r,      vfmsq_f32(vld1q_f32(tj2 + r),      vs2, tk0));
                    vst1q_f32(tj2 + r + 4u, vfmsq_f32(vld1q_f32(tj2 + r + 4u), vs2, tk1));
                    vst1q_f32(tj3 + r,      vfmsq_f32(vld1q_f32(tj3 + r),      vs3, tk0));
                    vst1q_f32(tj3 + r + 4u, vfmsq_f32(vld1q_f32(tj3 + r + 4u), vs3, tk1));
                }
                for (; r + 3u < len; r += 4u) {
                    const float32x4_t tk0 = vld1q_f32(tk + r);
                    vst1q_f32(tj0 + r, vfmsq_f32(vld1q_f32(tj0 + r), vs0, tk0));
                    vst1q_f32(tj1 + r, vfmsq_f32(vld1q_f32(tj1 + r), vs1, tk0));
                    vst1q_f32(tj2 + r, vfmsq_f32(vld1q_f32(tj2 + r), vs2, tk0));
                    vst1q_f32(tj3 + r, vfmsq_f32(vld1q_f32(tj3 + r), vs3, tk0));
                }
#endif
                for (; r < len; ++r) {
                    const float tv = tk[r];
                    tj0[r] -= s0 * tv; tj1[r] -= s1 * tv;
                    tj2[r] -= s2 * tv; tj3[r] -= s3 * tv;
                }
            }
            for (; j < n; ++j) {
                const float s = lk[j];
                if (s == 0.0f) continue;
                float *tj = tmp[j];
                size_t r = 0;
#if defined(__APPLE__) && defined(__aarch64__)
                const float32x4_t vs = vdupq_n_f32(s);
                for (; r + 3u < len; r += 4u) {
                    vst1q_f32(tj + r, vfmsq_f32(vld1q_f32(tj + r), vs, vld1q_f32(tk + r)));
                }
#endif
                for (; r < len; ++r) tj[r] -= s * tk[r];
            }
        }
        for (size_t j = 0; j < n_sz; ++j) {
            std::memcpy(B + j * ldb + r0, tmp[j], len * sizeof(float));
        }
    }
}

struct MxpStrsmRightCtx {
    size_t m_sz;
    int n;
    size_t ntiles;
    const float *inv_diag;
    const float *lp;
    float *B;
    size_t ldb;
};

static void mxp_strsm_right_worker(int tid, int nthreads, void *opaque) {
    const MxpStrsmRightCtx *ctx = static_cast<const MxpStrsmRightCtx *>(opaque);
    const size_t t0 = (ctx->ntiles * static_cast<size_t>(tid)) / static_cast<size_t>(nthreads);
    const size_t t1 = (ctx->ntiles * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthreads);
    if (t0 < t1) {
        mxp_strsm_right_leaf_range(ctx->m_sz, ctx->n, t0, t1, ctx->inv_diag, ctx->lp, ctx->B, ctx->ldb);
    }
}

static int mxp_strsm_right_lower_trans(int m, int n, const float *L, int ldl, float *B, int ldb) {
    if (m <= 0 || n <= 0) return 0;
    if (n <= kMxpTrsmRightBlock) {
        float inv_diag[kMxpTrsmRightBlock];
        float lp[kMxpTrsmRightBlock * kMxpTrsmRightBlock];
        for (int k = 0; k < n; ++k) {
            const float *lk = L + static_cast<size_t>(k) * static_cast<size_t>(ldl);
            const float dk = lk[k];
            if (!std::isfinite(dk) || !(dk >= kMxpFp32PivotMin && dk <= kMxpFp32PivotMax)) return 1;
            inv_diag[k] = 1.0f / dk;
            float *dst = lp + static_cast<size_t>(k) * static_cast<size_t>(n);
            for (int j = k + 1; j < n; ++j) dst[j] = lk[j];
        }
        const size_t m_sz = static_cast<size_t>(m);
        const size_t ntiles = (m_sz + 63u) / 64u;
        if (m < 512 || ntiles <= 4u) {
            mxp_strsm_right_leaf_range(m_sz, n, 0u, ntiles, inv_diag, lp, B, static_cast<size_t>(ldb));
        } else {
            MxpStrsmRightCtx ctx = {m_sz, n, ntiles, inv_diag, lp, B, static_cast<size_t>(ldb)};
            mxp_run_team_or_gcd(kMxpAllTeamMax, mxp_strsm_right_worker, &ctx);
        }
        return 0;
    }
    const int n1 = mxp_split_half_aligned(n, kMxpTrsmRightBlock);
    const int n2 = n - n1;
    if (mxp_strsm_right_lower_trans(m, n1, L, ldl, B, ldb) != 0) return 1;
    float *B2 = B + static_cast<size_t>(n1) * static_cast<size_t>(ldb);
    if (ozaki_cpu_sme_neon_sgemm(
            OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS,
            m, n2, n1, -1.0f, B, ldb, L + static_cast<size_t>(n1), ldl, 1.0f, B2, ldb) != 0) {
        return 1;
    }
    return mxp_strsm_right_lower_trans(
        m, n2, L + static_cast<size_t>(n1) * static_cast<size_t>(ldl) + static_cast<size_t>(n1),
        ldl, B2, ldb);
}

static void mxp_ssyrk_lower_leaf_neon(
    int n, int k, const float *A, int lda, float *C, int ldc) {
    float acc[kMxpSyrkLeafBlock][kMxpSyrkLeafBlock];
    for (int j = 0; j < n; ++j) {
        std::memset(&acc[j][j], 0, static_cast<size_t>(n - j) * sizeof(float));
    }
    const size_t lda_sz = static_cast<size_t>(lda);
    const size_t n_sz = static_cast<size_t>(n);
    float ab[64][kMxpSyrkLeafBlock];
    for (int p0 = 0; p0 < k; p0 += 64) {
        const int kp = std::min(64, k - p0);
        for (int p = 0; p < kp; ++p) {
            std::memcpy(ab[p], A + static_cast<size_t>(p0 + p) * lda_sz, n_sz * sizeof(float));
        }
        int p = 0;
        for (; p + 1 < kp; p += 2) {
            const float *a0 = ab[p];
            const float *a1 = ab[p + 1];
            for (int j = 0; j < n; ++j) {
                float *cj = acc[j];
                int i = j;
#if defined(__APPLE__) && defined(__aarch64__)
                const float32x4_t s0 = vdupq_n_f32(a0[j]);
                const float32x4_t s1 = vdupq_n_f32(a1[j]);
                for (; i + 3 < n; i += 4) {
                    float32x4_t v = vld1q_f32(cj + i);
                    v = vfmaq_f32(v, s0, vld1q_f32(a0 + i));
                    v = vfmaq_f32(v, s1, vld1q_f32(a1 + i));
                    vst1q_f32(cj + i, v);
                }
#endif
                for (; i < n; ++i) {
                    cj[i] = std::fmaf(a1[j], a1[i], std::fmaf(a0[j], a0[i], cj[i]));
                }
            }
        }
        if (p < kp) {
            const float *a0 = ab[p];
            for (int j = 0; j < n; ++j) {
                float *cj = acc[j];
                int i = j;
#if defined(__APPLE__) && defined(__aarch64__)
                const float32x4_t s0 = vdupq_n_f32(a0[j]);
                for (; i + 3 < n; i += 4) {
                    vst1q_f32(cj + i, vfmaq_f32(vld1q_f32(cj + i), s0, vld1q_f32(a0 + i)));
                }
#endif
                for (; i < n; ++i) cj[i] = std::fmaf(a0[j], a0[i], cj[i]);
            }
        }
    }
    const size_t ldc_sz = static_cast<size_t>(ldc);
    for (int j = 0; j < n; ++j) {
        float *col = C + static_cast<size_t>(j) * ldc_sz;
        const float *aj = acc[j];
        int i = j;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; i + 3 < n; i += 4) {
            vst1q_f32(col + i, vsubq_f32(vld1q_f32(col + i), vld1q_f32(aj + i)));
        }
#endif
        for (; i < n; ++i) col[i] -= aj[i];
    }
}

struct MxpSsyrkDiagCtx {
    int n;
    int k;
    const float *A;
    int lda;
    float *C;
    int ldc;
    size_t ndiags;
};

static void mxp_ssyrk_diag_worker(int tid, int nthreads, void *opaque) {
    const MxpSsyrkDiagCtx *ctx = static_cast<const MxpSsyrkDiagCtx *>(opaque);
    for (size_t d = static_cast<size_t>(tid); d < ctx->ndiags; d += static_cast<size_t>(nthreads)) {
        const int off = static_cast<int>(d * static_cast<size_t>(kMxpSyrkLeafBlock));
        const int sz = std::min(kMxpSyrkLeafBlock, ctx->n - off);
        mxp_ssyrk_lower_leaf_neon(
            sz, ctx->k, ctx->A + static_cast<size_t>(off), ctx->lda,
            ctx->C + static_cast<size_t>(off) * static_cast<size_t>(ctx->ldc) + static_cast<size_t>(off),
            ctx->ldc);
    }
}

static int mxp_ssyrk_offdiag_rec(int n, int k, const float *A, int lda, float *C, int ldc) {
    if (n <= kMxpSyrkLeafBlock) return 0;
    const int n1 = mxp_split_half_aligned(n, kMxpSyrkLeafBlock);
    const int n2 = n - n1;
    if (mxp_ssyrk_offdiag_rec(n1, k, A, lda, C, ldc) != 0) return 1;
    if (ozaki_cpu_sme_neon_sgemm(
            OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS,
            n2, n1, k, -1.0f, A + static_cast<size_t>(n1), lda, A, lda,
            1.0f, C + static_cast<size_t>(n1), ldc) != 0) {
        return 1;
    }
    return mxp_ssyrk_offdiag_rec(
        n2, k, A + static_cast<size_t>(n1), lda,
        C + static_cast<size_t>(n1) * static_cast<size_t>(ldc) + static_cast<size_t>(n1), ldc);
}

static int mxp_ssyrk_lower_cpu(int n, int k, const float *A, int lda, float *C, int ldc) {
    if (n <= 0 || k <= 0) return 0;
    if (n <= kMxpSyrkLeafBlock) {
        mxp_ssyrk_lower_leaf_neon(n, k, A, lda, C, ldc);
        return 0;
    }
    const size_t ndiags = static_cast<size_t>((n + kMxpSyrkLeafBlock - 1) / kMxpSyrkLeafBlock);
    if (ndiags >= 4u && k >= 64) {
        MxpSsyrkDiagCtx ctx = {n, k, A, lda, C, ldc, ndiags};
        mxp_run_team_or_gcd(kMxpAllTeamMax, mxp_ssyrk_diag_worker, &ctx);
    } else {
        for (size_t d = 0; d < ndiags; ++d) {
            const int off = static_cast<int>(d * static_cast<size_t>(kMxpSyrkLeafBlock));
            const int sz = std::min(kMxpSyrkLeafBlock, n - off);
            mxp_ssyrk_lower_leaf_neon(
                sz, k, A + static_cast<size_t>(off), lda,
                C + static_cast<size_t>(off) * static_cast<size_t>(ldc) + static_cast<size_t>(off), ldc);
        }
    }
    return mxp_ssyrk_offdiag_rec(n, k, A, lda, C, ldc);
}

static int mxp_spotrf_lower_leaf_guarded(int n, float *A, int lda) {
    float buf[kMxpPotrfLeafBlock][kMxpPotrfLeafBlock];
    const size_t lda_sz = static_cast<size_t>(lda);
    for (int j = 0; j < n; ++j) {
        const float *col = A + static_cast<size_t>(j) * lda_sz;
        std::memcpy(&buf[j][j], col + j, static_cast<size_t>(n - j) * sizeof(float));
    }
    for (int j = 0; j < n; ++j) {
        const float diag = buf[j][j];
        if (!std::isfinite(diag) || !(diag >= kMxpFp32PivotMin && diag <= kMxpFp32PivotMax)) return 1;
        const float ljj = std::sqrt(diag);
        if (!std::isfinite(ljj) || !(ljj >= kMxpFp32PivotMin && ljj <= kMxpFp32PivotMax)) return 1;
        buf[j][j] = ljj;
        const float inv = 1.0f / ljj;
        int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
        const float32x4_t vinv = vdupq_n_f32(inv);
        for (; i + 3 < n; i += 4) {
            vst1q_f32(&buf[j][i], vmulq_f32(vld1q_f32(&buf[j][i]), vinv));
        }
#endif
        for (; i < n; ++i) buf[j][i] *= inv;

        const float *lj = buf[j];
        int c = j + 1;
        for (; c + 1 < n; c += 2) {
            const float s0 = lj[c];
            const float s1 = lj[c + 1];
            float *col0 = buf[c];
            float *col1 = buf[c + 1];
            col0[c] -= s0 * lj[c];
            int r = c + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vs0 = vdupq_n_f32(s0);
            const float32x4_t vs1 = vdupq_n_f32(s1);
            for (; r + 7 < n; r += 8) {
                const float32x4_t l0 = vld1q_f32(lj + r);
                const float32x4_t l1 = vld1q_f32(lj + r + 4);
                vst1q_f32(col0 + r,     vfmsq_f32(vld1q_f32(col0 + r),     vs0, l0));
                vst1q_f32(col0 + r + 4, vfmsq_f32(vld1q_f32(col0 + r + 4), vs0, l1));
                vst1q_f32(col1 + r,     vfmsq_f32(vld1q_f32(col1 + r),     vs1, l0));
                vst1q_f32(col1 + r + 4, vfmsq_f32(vld1q_f32(col1 + r + 4), vs1, l1));
            }
            for (; r + 3 < n; r += 4) {
                const float32x4_t l0 = vld1q_f32(lj + r);
                vst1q_f32(col0 + r, vfmsq_f32(vld1q_f32(col0 + r), vs0, l0));
                vst1q_f32(col1 + r, vfmsq_f32(vld1q_f32(col1 + r), vs1, l0));
            }
#endif
            for (; r < n; ++r) {
                const float lr = lj[r];
                col0[r] -= s0 * lr;
                col1[r] -= s1 * lr;
            }
        }
        for (; c < n; ++c) {
            const float s = lj[c];
            if (s == 0.0f) continue;
            float *col_c = buf[c];
            int r = c;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vs = vdupq_n_f32(s);
            for (; r + 3 < n; r += 4) {
                vst1q_f32(col_c + r, vfmsq_f32(vld1q_f32(col_c + r), vs, vld1q_f32(lj + r)));
            }
#endif
            for (; r < n; ++r) col_c[r] -= s * lj[r];
        }
    }
    for (int j = 0; j < n; ++j) {
        float *col = A + static_cast<size_t>(j) * lda_sz;
        std::memcpy(col + j, &buf[j][j], static_cast<size_t>(n - j) * sizeof(float));
    }
    return 0;
}

static int mxp_spotrf_lower_guarded(int n, float *A, int lda) {
    if (n <= 0) return 0;
    if (n <= kMxpPotrfLeafBlock) {
        return mxp_spotrf_lower_leaf_guarded(n, A, lda);
    }
    const int n1 = mxp_split_half_aligned(n, kMxpPotrfLeafBlock);
    const int n2 = n - n1;
    if (mxp_spotrf_lower_guarded(n1, A, lda) != 0) return 1;
    float *A21 = A + static_cast<size_t>(n1);
    if (mxp_strsm_right_lower_trans(n2, n1, A, lda, A21, lda) != 0) return 1;
    float *A22 = A + static_cast<size_t>(n1) * static_cast<size_t>(lda) + static_cast<size_t>(n1);
    if (mxp_ssyrk_lower_cpu(n2, n1, A21, lda, A22, lda) != 0) return 1;
    return mxp_spotrf_lower_guarded(n2, A22, lda);
}

/* ---- Guarded Parallel Bottom-Up FP32 STRTRI (Unit Lower for LU, Non-Unit Lower for Chol) ---- */
static int mxp_strtri_lower_unit_leaf(int n, const float *L, int ldl, float *W, int ldw) {
    float buf[kMxpTrtriLeafBlock][kMxpTrtriLeafBlock];
    for (int j = 0; j < n; ++j) {
        if (j > 0) std::memset(buf[j], 0, static_cast<size_t>(j) * sizeof(float));
    }
    for (int j = n - 1; j >= 0; --j) {
        const float *lj = L + static_cast<size_t>(j) * static_cast<size_t>(ldl);
        float *wj = buf[j];
        wj[j] = 1.0f;
        for (int i = j + 1; i < n; ++i) {
            if (!std::isfinite(lj[i])) return 1;
            wj[i] = -lj[i];
        }
        for (int k = n - 1; k >= j + 1; --k) {
            const float s = wj[k];
            if (s == 0.0f) continue;
            const float *wk = buf[k];
            int i = k + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vs = vdupq_n_f32(s);
            for (; i + 7 < n; i += 8) {
                vst1q_f32(wj + i,     vfmaq_f32(vld1q_f32(wj + i),     vld1q_f32(wk + i),     vs));
                vst1q_f32(wj + i + 4, vfmaq_f32(vld1q_f32(wj + i + 4), vld1q_f32(wk + i + 4), vs));
            }
            for (; i + 3 < n; i += 4) {
                vst1q_f32(wj + i, vfmaq_f32(vld1q_f32(wj + i), vld1q_f32(wk + i), vs));
            }
#endif
            for (; i < n; ++i) wj[i] += wk[i] * s;
        }
    }
    for (int j = 0; j < n; ++j) {
        std::memcpy(W + static_cast<size_t>(j) * static_cast<size_t>(ldw),
                    buf[j], static_cast<size_t>(n) * sizeof(float));
    }
    return 0;
}

static int mxp_strtri_lower_nonunit_leaf(int n, const float *L, int ldl, float *W, int ldw) {
    float buf[kMxpTrtriLeafBlock][kMxpTrtriLeafBlock];
    for (int j = 0; j < n; ++j) {
        if (j > 0) std::memset(buf[j], 0, static_cast<size_t>(j) * sizeof(float));
    }
    for (int j = n - 1; j >= 0; --j) {
        const float *lj = L + static_cast<size_t>(j) * static_cast<size_t>(ldl);
        const float diag = lj[j];
        if (!std::isfinite(diag) || !(diag >= kMxpFp32PivotMin && diag <= kMxpFp32PivotMax)) return 1;
        const float inv_d = 1.0f / diag;
        float *wj = buf[j];
        wj[j] = inv_d;
        for (int i = j + 1; i < n; ++i) {
            if (!std::isfinite(lj[i])) return 1;
            wj[i] = -lj[i] * inv_d;
        }
        for (int k = n - 1; k >= j + 1; --k) {
            const float s = wj[k];
            if (s == 0.0f) continue;
            const float *wk = buf[k];
            wj[k] = wk[k] * s;
            int i = k + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vs = vdupq_n_f32(s);
            for (; i + 7 < n; i += 8) {
                vst1q_f32(wj + i,     vfmaq_f32(vld1q_f32(wj + i),     vld1q_f32(wk + i),     vs));
                vst1q_f32(wj + i + 4, vfmaq_f32(vld1q_f32(wj + i + 4), vld1q_f32(wk + i + 4), vs));
            }
            for (; i + 3 < n; i += 4) {
                vst1q_f32(wj + i, vfmaq_f32(vld1q_f32(wj + i), vld1q_f32(wk + i), vs));
            }
#endif
            for (; i < n; ++i) wj[i] += wk[i] * s;
        }
    }
    for (int j = 0; j < n; ++j) {
        std::memcpy(W + static_cast<size_t>(j) * static_cast<size_t>(ldw),
                    buf[j], static_cast<size_t>(n) * sizeof(float));
    }
    return 0;
}

/* Triangular-aware L1D NEON merge for small blocks (n1, n2 <= 128):
 * W21 (n2 x n1) = -W22 (lower n2 x n2) * L21 (n2 x n1) * W11 (lower n1 x n1). */
static void mxp_strtri_merge_small_neon(
    int n1, int n2,
    const float *W11, int ldw,
    const float *W22,
    const float *L21, int ldl,
    float *W21,
    float *T) {
    const size_t n2_sz = static_cast<size_t>(n2);
    const size_t ldw_sz = static_cast<size_t>(ldw);
    const size_t ldl_sz = static_cast<size_t>(ldl);

    /* Step 1: T = -W22 * L21 (exploits lower-triangular W22 -> half FLOPs, 4-col NEON). */
    std::memset(T, 0, static_cast<size_t>(n1) * n2_sz * sizeof(float));
    int j = 0;
    for (; j + 3 < n1; j += 4) {
        const float *l0 = L21 + static_cast<size_t>(j + 0) * ldl_sz;
        const float *l1 = L21 + static_cast<size_t>(j + 1) * ldl_sz;
        const float *l2 = L21 + static_cast<size_t>(j + 2) * ldl_sz;
        const float *l3 = L21 + static_cast<size_t>(j + 3) * ldl_sz;
        float *t0 = T + static_cast<size_t>(j + 0) * n2_sz;
        float *t1 = T + static_cast<size_t>(j + 1) * n2_sz;
        float *t2 = T + static_cast<size_t>(j + 2) * n2_sz;
        float *t3 = T + static_cast<size_t>(j + 3) * n2_sz;
        for (int k = 0; k < n2; ++k) {
            const float s0 = l0[k], s1 = l1[k], s2 = l2[k], s3 = l3[k];
            const float *wk = W22 + static_cast<size_t>(k) * ldw_sz;
            int i = k;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t v0 = vdupq_n_f32(s0), v1 = vdupq_n_f32(s1);
            const float32x4_t v2 = vdupq_n_f32(s2), v3 = vdupq_n_f32(s3);
            for (; i + 7 < n2; i += 8) {
                const float32x4_t w0 = vld1q_f32(wk + i);
                const float32x4_t w1 = vld1q_f32(wk + i + 4);
                vst1q_f32(t0 + i,     vfmsq_f32(vld1q_f32(t0 + i),     w0, v0));
                vst1q_f32(t0 + i + 4, vfmsq_f32(vld1q_f32(t0 + i + 4), w1, v0));
                vst1q_f32(t1 + i,     vfmsq_f32(vld1q_f32(t1 + i),     w0, v1));
                vst1q_f32(t1 + i + 4, vfmsq_f32(vld1q_f32(t1 + i + 4), w1, v1));
                vst1q_f32(t2 + i,     vfmsq_f32(vld1q_f32(t2 + i),     w0, v2));
                vst1q_f32(t2 + i + 4, vfmsq_f32(vld1q_f32(t2 + i + 4), w1, v2));
                vst1q_f32(t3 + i,     vfmsq_f32(vld1q_f32(t3 + i),     w0, v3));
                vst1q_f32(t3 + i + 4, vfmsq_f32(vld1q_f32(t3 + i + 4), w1, v3));
            }
            for (; i + 3 < n2; i += 4) {
                const float32x4_t w0 = vld1q_f32(wk + i);
                vst1q_f32(t0 + i, vfmsq_f32(vld1q_f32(t0 + i), w0, v0));
                vst1q_f32(t1 + i, vfmsq_f32(vld1q_f32(t1 + i), w0, v1));
                vst1q_f32(t2 + i, vfmsq_f32(vld1q_f32(t2 + i), w0, v2));
                vst1q_f32(t3 + i, vfmsq_f32(vld1q_f32(t3 + i), w0, v3));
            }
#endif
            for (; i < n2; ++i) {
                const float wv = wk[i];
                t0[i] -= wv * s0; t1[i] -= wv * s1;
                t2[i] -= wv * s2; t3[i] -= wv * s3;
            }
        }
    }
    for (; j < n1; ++j) {
        const float *lj = L21 + static_cast<size_t>(j) * ldl_sz;
        float *tj = T + static_cast<size_t>(j) * n2_sz;
        for (int k = 0; k < n2; ++k) {
            const float s0 = lj[k];
            if (s0 == 0.0f) continue;
            const float *wk = W22 + static_cast<size_t>(k) * ldw_sz;
            int i = k;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t v0 = vdupq_n_f32(s0);
            for (; i + 3 < n2; i += 4) {
                vst1q_f32(tj + i, vfmsq_f32(vld1q_f32(tj + i), vld1q_f32(wk + i), v0));
            }
#endif
            for (; i < n2; ++i) tj[i] -= wk[i] * s0;
        }
    }

    /* Step 2: W21 = T * W11 (exploits lower-triangular W11 -> half FLOPs, 4-col NEON). */
    j = 0;
    for (; j + 3 < n1; j += 4) {
        const float *u0 = W11 + static_cast<size_t>(j + 0) * ldw_sz;
        const float *u1 = W11 + static_cast<size_t>(j + 1) * ldw_sz;
        const float *u2 = W11 + static_cast<size_t>(j + 2) * ldw_sz;
        const float *u3 = W11 + static_cast<size_t>(j + 3) * ldw_sz;
        float *c0 = W21 + static_cast<size_t>(j + 0) * ldw_sz;
        float *c1 = W21 + static_cast<size_t>(j + 1) * ldw_sz;
        float *c2 = W21 + static_cast<size_t>(j + 2) * ldw_sz;
        float *c3 = W21 + static_cast<size_t>(j + 3) * ldw_sz;
        std::memset(c0, 0, n2_sz * sizeof(float));
        std::memset(c1, 0, n2_sz * sizeof(float));
        std::memset(c2, 0, n2_sz * sizeof(float));
        std::memset(c3, 0, n2_sz * sizeof(float));
        /* Triangular corner k in [j, j+3) */
        for (int k = j; k < j + 3; ++k) {
            const float *tk = T + static_cast<size_t>(k) * n2_sz;
            const float s0 = u0[k];
            const float s1 = (k >= j + 1) ? u1[k] : 0.0f;
            const float s2 = (k >= j + 2) ? u2[k] : 0.0f;
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t v0 = vdupq_n_f32(s0), v1 = vdupq_n_f32(s1), v2 = vdupq_n_f32(s2);
            for (; i + 3 < n2; i += 4) {
                const float32x4_t tv = vld1q_f32(tk + i);
                vst1q_f32(c0 + i, vfmaq_f32(vld1q_f32(c0 + i), tv, v0));
                if (k >= j + 1) vst1q_f32(c1 + i, vfmaq_f32(vld1q_f32(c1 + i), tv, v1));
                if (k >= j + 2) vst1q_f32(c2 + i, vfmaq_f32(vld1q_f32(c2 + i), tv, v2));
            }
#endif
            for (; i < n2; ++i) {
                const float tv = tk[i];
                c0[i] += tv * s0;
                if (k >= j + 1) c1[i] += tv * s1;
                if (k >= j + 2) c2[i] += tv * s2;
            }
        }
        /* Rectangular body k in [j+3, n1): all 4 columns active! */
        for (int k = j + 3; k < n1; ++k) {
            const float *tk = T + static_cast<size_t>(k) * n2_sz;
            const float s0 = u0[k], s1 = u1[k], s2 = u2[k], s3 = u3[k];
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t v0 = vdupq_n_f32(s0), v1 = vdupq_n_f32(s1);
            const float32x4_t v2 = vdupq_n_f32(s2), v3 = vdupq_n_f32(s3);
            for (; i + 7 < n2; i += 8) {
                const float32x4_t tva = vld1q_f32(tk + i);
                const float32x4_t tvb = vld1q_f32(tk + i + 4);
                vst1q_f32(c0 + i,     vfmaq_f32(vld1q_f32(c0 + i),     tva, v0));
                vst1q_f32(c0 + i + 4, vfmaq_f32(vld1q_f32(c0 + i + 4), tvb, v0));
                vst1q_f32(c1 + i,     vfmaq_f32(vld1q_f32(c1 + i),     tva, v1));
                vst1q_f32(c1 + i + 4, vfmaq_f32(vld1q_f32(c1 + i + 4), tvb, v1));
                vst1q_f32(c2 + i,     vfmaq_f32(vld1q_f32(c2 + i),     tva, v2));
                vst1q_f32(c2 + i + 4, vfmaq_f32(vld1q_f32(c2 + i + 4), tvb, v2));
                vst1q_f32(c3 + i,     vfmaq_f32(vld1q_f32(c3 + i),     tva, v3));
                vst1q_f32(c3 + i + 4, vfmaq_f32(vld1q_f32(c3 + i + 4), tvb, v3));
            }
            for (; i + 3 < n2; i += 4) {
                const float32x4_t tva = vld1q_f32(tk + i);
                vst1q_f32(c0 + i, vfmaq_f32(vld1q_f32(c0 + i), tva, v0));
                vst1q_f32(c1 + i, vfmaq_f32(vld1q_f32(c1 + i), tva, v1));
                vst1q_f32(c2 + i, vfmaq_f32(vld1q_f32(c2 + i), tva, v2));
                vst1q_f32(c3 + i, vfmaq_f32(vld1q_f32(c3 + i), tva, v3));
            }
#endif
            for (; i < n2; ++i) {
                const float tv = tk[i];
                c0[i] += tv * s0; c1[i] += tv * s1;
                c2[i] += tv * s2; c3[i] += tv * s3;
            }
        }
    }
    for (; j < n1; ++j) {
        const float *uj = W11 + static_cast<size_t>(j) * ldw_sz;
        float *cj = W21 + static_cast<size_t>(j) * ldw_sz;
        std::memset(cj, 0, n2_sz * sizeof(float));
        for (int k = j; k < n1; ++k) {
            const float s0 = uj[k];
            if (s0 == 0.0f) continue;
            const float *tk = T + static_cast<size_t>(k) * n2_sz;
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t v0 = vdupq_n_f32(s0);
            for (; i + 3 < n2; i += 4) {
                vst1q_f32(cj + i, vfmaq_f32(vld1q_f32(cj + i), vld1q_f32(tk + i), v0));
            }
#endif
            for (; i < n2; ++i) cj[i] += tk[i] * s0;
        }
    }
}

struct MxpTrtriLeafBatchCtx {
    int n;
    int nb_blk;
    bool unit_diag;
    const float *L;
    int ldl;
    float *W;
    int ldw;
    std::atomic<int> err{0};
};

static void mxp_strtri_leaf_batch_worker(int tid, int nthreads, void *opaque) {
    MxpTrtriLeafBatchCtx *ctx = static_cast<MxpTrtriLeafBatchCtx *>(opaque);
    const size_t ldl_sz = static_cast<size_t>(ctx->ldl);
    const size_t ldw_sz = static_cast<size_t>(ctx->ldw);
    for (int b = tid; b < ctx->nb_blk; b += nthreads) {
        const int off = b * kMxpTrtriLeafBlock;
        const int sz = std::min(kMxpTrtriLeafBlock, ctx->n - off);
        if (off > 0) {
            for (int j = off; j < off + sz; ++j) {
                std::memset(ctx->W + static_cast<size_t>(j) * ldw_sz, 0,
                            static_cast<size_t>(off) * sizeof(float));
            }
        }
        const float *Lb = ctx->L + static_cast<size_t>(off) * ldl_sz + static_cast<size_t>(off);
        float *Wb = ctx->W + static_cast<size_t>(off) * ldw_sz + static_cast<size_t>(off);
        const int rc = ctx->unit_diag
            ? mxp_strtri_lower_unit_leaf(sz, Lb, ctx->ldl, Wb, ctx->ldw)
            : mxp_strtri_lower_nonunit_leaf(sz, Lb, ctx->ldl, Wb, ctx->ldw);
        if (rc != 0) ctx->err.store(1, std::memory_order_relaxed);
    }
}

struct MxpTrtriMergeBatchCtx {
    int n;
    int blk;
    int npairs;
    const float *L;
    int ldl;
    float *W;
    int ldw;
    float *tmp_base;
};

static void mxp_strtri_merge_batch_worker(int tid, int nthreads, void *opaque) {
    const MxpTrtriMergeBatchCtx *ctx = static_cast<const MxpTrtriMergeBatchCtx *>(opaque);
    const size_t ldl_sz = static_cast<size_t>(ctx->ldl);
    const size_t ldw_sz = static_cast<size_t>(ctx->ldw);
    const size_t pair_stride = static_cast<size_t>(ctx->blk) * static_cast<size_t>(ctx->blk);
    for (int p = tid; p < ctx->npairs; p += nthreads) {
        const int i0 = 2 * p * ctx->blk;
        const int i1 = i0 + ctx->blk;
        if (i1 >= ctx->n) continue;
        const int n1 = ctx->blk;
        const int n2 = std::min(ctx->blk, ctx->n - i1);
        const float *W11 = ctx->W + static_cast<size_t>(i0) * ldw_sz + static_cast<size_t>(i0);
        const float *W22 = ctx->W + static_cast<size_t>(i1) * ldw_sz + static_cast<size_t>(i1);
        const float *L21 = ctx->L + static_cast<size_t>(i0) * ldl_sz + static_cast<size_t>(i1);
        float *W21 = ctx->W + static_cast<size_t>(i0) * ldw_sz + static_cast<size_t>(i1);
        float *T = ctx->tmp_base + static_cast<size_t>(p) * pair_stride;
        mxp_strtri_merge_small_neon(n1, n2, W11, ctx->ldw, W22, L21, ctx->ldl, W21, T);
    }
}

struct MxpTrtriNormCtx {
    int n;
    bool unit_diag;
    const float *L;
    size_t ldl;
    const float *W;
    size_t ldw;
    double max_nl[kMxpAllTeamMax];
    double max_nw[kMxpAllTeamMax];
    float max_mw[kMxpAllTeamMax];
    int bad[kMxpAllTeamMax];
};

static void mxp_strtri_norm_worker(int tid, int nthreads, void *opaque) {
    MxpTrtriNormCtx *ctx = static_cast<MxpTrtriNormCtx *>(opaque);
    const int n = ctx->n;
    double nl = 0.0, nw = 0.0;
    float mw = 0.0f;
    int bad = 0;
#if defined(__APPLE__) && defined(__aarch64__)
    const uint32x4_t vexp = vdupq_n_u32(0x7F800000u);
#endif
    for (int j = tid; j < n; j += nthreads) {
        const float *lj = ctx->L + static_cast<size_t>(j) * ctx->ldl;
        const float *wj = ctx->W + static_cast<size_t>(j) * ctx->ldw;
        const int i_l0 = ctx->unit_diag ? (j + 1) : j;
        double sl = ctx->unit_diag ? 1.0 : 0.0;
        double sw = 0.0;
        int i = i_l0;
#if defined(__APPLE__) && defined(__aarch64__)
        float32x4_t vsl0 = vdupq_n_f32(0.0f), vsl1 = vdupq_n_f32(0.0f);
        uint32x4_t vbad = vdupq_n_u32(0u);
        for (; i + 7 < n; i += 8) {
            const float32x4_t a0 = vld1q_f32(lj + i);
            const float32x4_t a1 = vld1q_f32(lj + i + 4);
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a0), vexp), vexp));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a1), vexp), vexp));
            vsl0 = vaddq_f32(vsl0, vabsq_f32(a0));
            vsl1 = vaddq_f32(vsl1, vabsq_f32(a1));
        }
        sl += static_cast<double>(vaddvq_f32(vaddq_f32(vsl0, vsl1)));
        if ((vgetq_lane_u32(vbad, 0) | vgetq_lane_u32(vbad, 1) |
             vgetq_lane_u32(vbad, 2) | vgetq_lane_u32(vbad, 3)) != 0u) bad = 1;
#endif
        for (; i < n; ++i) {
            const float lv = lj[i];
            if (!std::isfinite(lv)) { bad = 1; break; }
            sl += std::fabs(static_cast<double>(lv));
        }
        if (sl > nl) nl = sl;

        i = j;
#if defined(__APPLE__) && defined(__aarch64__)
        float32x4_t vsw0 = vdupq_n_f32(0.0f), vsw1 = vdupq_n_f32(0.0f);
        float32x4_t vmw0 = vdupq_n_f32(mw), vmw1 = vdupq_n_f32(mw);
        uint32x4_t vbadw = vdupq_n_u32(0u);
        for (; i + 7 < n; i += 8) {
            const float32x4_t b0 = vld1q_f32(wj + i);
            const float32x4_t b1 = vld1q_f32(wj + i + 4);
            vbadw = vorrq_u32(vbadw, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(b0), vexp), vexp));
            vbadw = vorrq_u32(vbadw, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(b1), vexp), vexp));
            const float32x4_t ab0 = vabsq_f32(b0);
            const float32x4_t ab1 = vabsq_f32(b1);
            vsw0 = vaddq_f32(vsw0, ab0);
            vsw1 = vaddq_f32(vsw1, ab1);
            vmw0 = vmaxq_f32(vmw0, ab0);
            vmw1 = vmaxq_f32(vmw1, ab1);
        }
        sw += static_cast<double>(vaddvq_f32(vaddq_f32(vsw0, vsw1)));
        mw = std::max(mw, vmaxvq_f32(vmaxq_f32(vmw0, vmw1)));
        if ((vgetq_lane_u32(vbadw, 0) | vgetq_lane_u32(vbadw, 1) |
             vgetq_lane_u32(vbadw, 2) | vgetq_lane_u32(vbadw, 3)) != 0u) bad = 1;
#endif
        for (; i < n; ++i) {
            const float wv = wj[i];
            if (!std::isfinite(wv)) { bad = 1; break; }
            const float aw = std::fabs(wv);
            if (aw > mw) mw = aw;
            sw += static_cast<double>(aw);
        }
        if (sw > nw) nw = sw;
    }
    ctx->max_nl[tid] = nl;
    ctx->max_nw[tid] = nw;
    ctx->max_mw[tid] = mw;
    ctx->bad[tid] = bad;
}

static int mxp_strtri_lower_guarded(
    int n, bool unit_diag, const float *L, int ldl, float *W, int ldw,
    double cond_limit, float &out_max_w, std::vector<float> &tmp_scratch) {
    out_max_w = 0.0f;
    if (n <= 0) return 0;

    if (n <= kMxpTrtriLeafBlock) {
        const int rc = unit_diag
            ? mxp_strtri_lower_unit_leaf(n, L, ldl, W, ldw)
            : mxp_strtri_lower_nonunit_leaf(n, L, ldl, W, ldw);
        if (rc != 0) return 1;
    } else {
        const int nb_blk = (n + kMxpTrtriLeafBlock - 1) / kMxpTrtriLeafBlock;
        const size_t need_sme = static_cast<size_t>(n) * static_cast<size_t>((n + 1) / 2) + 64u;
        const size_t need_128 = static_cast<size_t>((n + 255) / 256) * 128u * 128u + 64u;
        const size_t need = std::max(need_sme, need_128);
        if (tmp_scratch.size() < need) tmp_scratch.resize(need);

        /* Pass 0: Invert all independent 64x64 diagonal leaves (+ zero upper triangle) in 1 launch! */
        MxpTrtriLeafBatchCtx lctx;
        lctx.n = n;
        lctx.nb_blk = nb_blk;
        lctx.unit_diag = unit_diag;
        lctx.L = L;
        lctx.ldl = ldl;
        lctx.W = W;
        lctx.ldw = ldw;
        lctx.err.store(0, std::memory_order_relaxed);
        if (nb_blk >= 2) {
            mxp_run_team_or_gcd(std::min(nb_blk, kMxpAllTeamMax), mxp_strtri_leaf_batch_worker, &lctx);
        } else {
            mxp_strtri_leaf_batch_worker(0, 1, &lctx);
        }
        if (lctx.err.load(std::memory_order_relaxed) != 0) return 1;

        /* Pass 1: Bottom-up doubling blk = 64, 128 (L1D parallel NEON), 256+ (SME3 SGEMM)! */
        const size_t ldl_sz = static_cast<size_t>(ldl);
        const size_t ldw_sz = static_cast<size_t>(ldw);
        for (int blk = kMxpTrtriLeafBlock; blk < n; blk <<= 1) {
            const int npairs = (n + 2 * blk - 1) / (2 * blk);
            if (blk <= 128) {
                MxpTrtriMergeBatchCtx mctx = {n, blk, npairs, L, ldl, W, ldw, tmp_scratch.data()};
                int active_pairs = 0;
                for (int p = 0; p < npairs; ++p) {
                    if (2 * p * blk + blk < n) ++active_pairs;
                }
                if (active_pairs >= 2) {
                    mxp_run_team_or_gcd(std::min(active_pairs, kMxpAllTeamMax), mxp_strtri_merge_batch_worker, &mctx);
                } else if (active_pairs == 1) {
                    mxp_strtri_merge_batch_worker(0, 1, &mctx);
                }
            } else {
                for (int p = 0; p < npairs; ++p) {
                    const int i0 = 2 * p * blk;
                    const int i1 = i0 + blk;
                    if (i1 >= n) break;
                    const int n1 = blk;
                    const int n2 = std::min(blk, n - i1);
                    const float *W11 = W + static_cast<size_t>(i0) * ldw_sz + static_cast<size_t>(i0);
                    const float *W22 = W + static_cast<size_t>(i1) * ldw_sz + static_cast<size_t>(i1);
                    const float *L21 = L + static_cast<size_t>(i0) * ldl_sz + static_cast<size_t>(i1);
                    float *W21 = W + static_cast<size_t>(i0) * ldw_sz + static_cast<size_t>(i1);
                    if (ozaki_cpu_sme_neon_sgemm(
                            OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                            n2, n1, n2, -1.0f, W22, ldw, L21, ldl, 0.0f, tmp_scratch.data(), n2) != 0) {
                        return 1;
                    }
                    if (ozaki_cpu_sme_neon_sgemm(
                            OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                            n2, n1, n1, 1.0f, tmp_scratch.data(), n2, W11, ldw, 0.0f, W21, ldw) != 0) {
                        return 1;
                    }
                }
            }
        }
    }

    /* Pass 2: Vectorized NEON 1-norm condition check cond_1(L) = ||L||_1 * ||W||_1 + max_w. */
    MxpTrtriNormCtx nctx = {};
    nctx.n = n;
    nctx.unit_diag = unit_diag;
    nctx.L = L;
    nctx.ldl = static_cast<size_t>(ldl);
    nctx.W = W;
    nctx.ldw = static_cast<size_t>(ldw);
    const int nw_used = (n >= 256)
        ? mxp_run_team_or_gcd(std::min(kMxpAllTeamMax, n / 32), mxp_strtri_norm_worker, &nctx)
        : (mxp_strtri_norm_worker(0, 1, &nctx), 1);

    double nl = 0.0, nw = 0.0;
    float mw = 0.0f;
    for (int t = 0; t < nw_used; ++t) {
        if (nctx.bad[t]) return 1;
        if (nctx.max_nl[t] > nl) nl = nctx.max_nl[t];
        if (nctx.max_nw[t] > nw) nw = nctx.max_nw[t];
        if (nctx.max_mw[t] > mw) mw = nctx.max_mw[t];
    }
    const double cond = nl * nw;
    out_max_w = mw;
    return (std::isfinite(cond) && cond <= cond_limit) ? 0 : 1;
}

/* ============================================================================
 * 5. Cluster-Weighted Split, Fast Sample, Fused 1-Pass Preflight + Pack
 *    (FP32 / Resident FP16 / Resident BF16) & Panel Staging Helpers
 * ============================================================================ */

static inline int mxp_super_weight(void) {
    const int env_w = mxp_parse_pos_env_int("OZAKI_MXP_SUPER_W", 100, 300);
    if (env_w > 0) return env_w;
    return 135;
}

static inline void mxp_weighted_range(
    int start, int end, int tid, int nthreads, int align,
    int super_cnt, int super_w, int &out_r0, int &out_r1) {
    const int len = end - start;
    if (len <= 0 || nthreads <= 0) {
        out_r0 = start;
        out_r1 = start;
        return;
    }
    const int chunks = (len + align - 1) / align;
    if (super_cnt <= 0 || super_cnt >= nthreads || super_w <= 100) {
        const int c0 = (chunks * tid) / nthreads;
        const int c1 = (chunks * (tid + 1)) / nthreads;
        out_r0 = std::min(end, start + c0 * align);
        out_r1 = (tid == nthreads - 1) ? end : std::min(end, start + c1 * align);
        return;
    }
    const int total_w = super_cnt * super_w + (nthreads - super_cnt) * 100;
    const auto prefix_w = [&](int t) -> int {
        if (t <= super_cnt) return t * super_w;
        return super_cnt * super_w + (t - super_cnt) * 100;
    };
    const int c0 = static_cast<int>((static_cast<int64_t>(chunks) * prefix_w(tid)) / total_w);
    const int c1 = static_cast<int>((static_cast<int64_t>(chunks) * prefix_w(tid + 1)) / total_w);
    out_r0 = std::min(end, start + c0 * align);
    out_r1 = (tid == nthreads - 1) ? end : std::min(end, start + c1 * align);
}

struct MxpPreflightResult {
    double norm_a_inf = 0.0;
    double max_abs = 0.0;
    double min_nz = DBL_MAX;
    bool has_nonfinite = false;
    bool has_nonpos_diag = false;
    bool pack_overflow = false;
};

/* O(N) fast sample of diagonal + col 0 (+ row 0 for LU) in <0.02 ms:
 * catches wide_1e+-40 / non-finite / non-pos diag with ZERO arena allocation
 * and supplies an accurate scale_exp estimate for fused 1-pass preflight+pack! */
static void mxp_preflight_sample_f64(
    int N, const double *A, int lda, bool lower_only,
    double &out_max, double &out_min_nz, bool &out_nf, bool &out_nonpos) {
    out_max = 0.0;
    out_min_nz = DBL_MAX;
    out_nf = false;
    out_nonpos = false;
    const size_t ld = static_cast<size_t>(lda);
    auto visit = [&](double v) {
        if (!std::isfinite(v)) {
            out_nf = true;
            return;
        }
        const double av = std::fabs(v);
        if (av > out_max) out_max = av;
        if (av > 0.0 && av < out_min_nz) out_min_nz = av;
    };
    for (int j = 0; j < N; ++j) {
        const double d = A[static_cast<size_t>(j) * ld + static_cast<size_t>(j)];
        if (lower_only && (!std::isfinite(d) || !(d > 0.0))) out_nonpos = true;
        visit(d);
    }
    const double *col0 = A;
    for (int i = 0; i < N; ++i) visit(col0[i]);
    if (!lower_only) {
        for (int j = 1; j < N; ++j) visit(A[static_cast<size_t>(j) * ld]);
    }
}

static inline void mxp_pack_f64_to_f32_col(
    const double *src, float *dst, int r0, int N, double scale_down) {
    int r = r0;
#if defined(__APPLE__) && defined(__aarch64__)
    const float64x2_t vs = vdupq_n_f64(scale_down);
    for (; r + 7 < N; r += 8) {
        const float64x2_t d0 = vmulq_f64(vld1q_f64(src + r + 0), vs);
        const float64x2_t d1 = vmulq_f64(vld1q_f64(src + r + 2), vs);
        const float64x2_t d2 = vmulq_f64(vld1q_f64(src + r + 4), vs);
        const float64x2_t d3 = vmulq_f64(vld1q_f64(src + r + 6), vs);
        vst1q_f32(dst + r + 0, vcombine_f32(vcvt_f32_f64(d0), vcvt_f32_f64(d1)));
        vst1q_f32(dst + r + 4, vcombine_f32(vcvt_f32_f64(d2), vcvt_f32_f64(d3)));
    }
    for (; r + 3 < N; r += 4) {
        const float64x2_t d0 = vmulq_f64(vld1q_f64(src + r + 0), vs);
        const float64x2_t d1 = vmulq_f64(vld1q_f64(src + r + 2), vs);
        vst1q_f32(dst + r + 0, vcombine_f32(vcvt_f32_f64(d0), vcvt_f32_f64(d1)));
    }
#endif
    for (; r < N; ++r) {
        dst[r] = static_cast<float>(src[r] * scale_down);
    }
}

static inline void mxp_pack_f64_to_u16_col(
    const double *src, uint16_t *dst, int r0, int N, double scale_down, MxpStorePrec sp) {
    int r = r0;
    if (sp == MXP_STORE_FP16) {
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float64x2_t vs = vdupq_n_f64(scale_down);
        for (; r + 7 < N; r += 8) {
            const float32x4_t f0 = vcombine_f32(
                vcvt_f32_f64(vmulq_f64(vld1q_f64(src + r + 0), vs)),
                vcvt_f32_f64(vmulq_f64(vld1q_f64(src + r + 2), vs)));
            const float32x4_t f1 = vcombine_f32(
                vcvt_f32_f64(vmulq_f64(vld1q_f64(src + r + 4), vs)),
                vcvt_f32_f64(vmulq_f64(vld1q_f64(src + r + 6), vs)));
            const float16x8_t h = vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1));
            vst1q_u16(dst + r, vreinterpretq_u16_f16(h));
        }
        for (; r + 3 < N; r += 4) {
            const float32x4_t f0 = vcombine_f32(
                vcvt_f32_f64(vmulq_f64(vld1q_f64(src + r + 0), vs)),
                vcvt_f32_f64(vmulq_f64(vld1q_f64(src + r + 2), vs)));
            vst1_u16(dst + r, vreinterpret_u16_f16(vcvt_f16_f32(f0)));
        }
#endif
        for (; r < N; ++r) dst[r] = mxp_f32_to_f16_bits(static_cast<float>(src[r] * scale_down));
    } else {
#if defined(__APPLE__) && defined(__aarch64__)
        const float64x2_t vs = vdupq_n_f64(scale_down);
        const uint32x4_t vbias = vdupq_n_u32(0x7FFFu);
        const uint32x4_t vone = vdupq_n_u32(1u);
        for (; r + 7 < N; r += 8) {
            const float32x4_t f0 = vcombine_f32(
                vcvt_f32_f64(vmulq_f64(vld1q_f64(src + r + 0), vs)),
                vcvt_f32_f64(vmulq_f64(vld1q_f64(src + r + 2), vs)));
            const float32x4_t f1 = vcombine_f32(
                vcvt_f32_f64(vmulq_f64(vld1q_f64(src + r + 4), vs)),
                vcvt_f32_f64(vmulq_f64(vld1q_f64(src + r + 6), vs)));
            uint32x4_t u0 = vreinterpretq_u32_f32(f0);
            uint32x4_t u1 = vreinterpretq_u32_f32(f1);
            u0 = vaddq_u32(u0, vaddq_u32(vbias, vandq_u32(vshrq_n_u32(u0, 16), vone)));
            u1 = vaddq_u32(u1, vaddq_u32(vbias, vandq_u32(vshrq_n_u32(u1, 16), vone)));
            vst1q_u16(dst + r, vcombine_u16(vshrn_n_u32(u0, 16), vshrn_n_u32(u1, 16)));
        }
#endif
        for (; r < N; ++r) dst[r] = mxp_f32_to_bf16_bits(static_cast<float>(src[r] * scale_down));
    }
}

struct MxpPreflightPackCtx {
    int N;
    const double *A;
    size_t lda;
    void *dst_arena;          /* nullable if scan-only */
    float *dst_diag;          /* nullable unless 2B resident */
    size_t dst_ld;
    MxpStorePrec store_prec;
    double scale_down;
    bool lower_only;
    bool fuse_reduce;
    int expected_workers = 0;
    bool started = false;
    int super_cnt;
    int super_w;
    double *row_partials;
    alignas(128) std::atomic<int> next_col{0};
    MxpTeamBarrier bar;
    double t_max[kMxpAllTeamMax];
    double t_min_nz[kMxpAllTeamMax];
    double t_row_best[kMxpAllTeamMax];
    int t_nonfinite[kMxpAllTeamMax];
    int t_nonpos_diag[kMxpAllTeamMax];
};

static void mxp_preflight_pack_worker(int tid, int nthreads, void *opaque) {
    MxpPreflightPackCtx *ctx = static_cast<MxpPreflightPackCtx *>(opaque);
    if (ctx->fuse_reduce && nthreads != ctx->expected_workers) return;
    if (tid == 0) ctx->started = true;
    const int N = ctx->N;
    const size_t n_sz = static_cast<size_t>(N);
    const size_t lda = ctx->lda;
    const bool do_pack = (ctx->dst_arena != nullptr);
    const MxpStorePrec sp = ctx->store_prec;
    const double sdown = ctx->scale_down;
    double *loc = ctx->row_partials + static_cast<size_t>(tid) * n_sz;
    std::memset(loc, 0, n_sz * sizeof(double));
    double lmax = 0.0;
    double lmin = DBL_MAX;
    bool bad_nf = false;
    bool bad_diag = false;

    /* Clean contiguous per-thread column ranges (zero atomic contention, sequential
     * VM/DRAM prefetch, 128-bit vst1q_u16 stores, skips unused upper triangle on Chol). */
    int c0 = 0, c1 = 0;
    if (!ctx->lower_only) {
        mxp_weighted_range(0, N, tid, nthreads, 16, ctx->super_cnt, ctx->super_w, c0, c1);
    } else {
        /* Equal lower-triangle area split across cluster-weighted threads:
         * area(0..c) = c*N - c*(c-1)/2 -> invert quadratic for exact load balance! */
        const double total_w = (ctx->super_cnt > 0 && ctx->super_cnt < nthreads && ctx->super_w > 100)
            ? static_cast<double>(ctx->super_cnt * ctx->super_w + (nthreads - ctx->super_cnt) * 100)
            : static_cast<double>(nthreads * 100);
        const auto pw = [&](int t) -> double {
            if (ctx->super_cnt > 0 && ctx->super_cnt < nthreads && ctx->super_w > 100) {
                return (t <= ctx->super_cnt)
                    ? static_cast<double>(t * ctx->super_w)
                    : static_cast<double>(ctx->super_cnt * ctx->super_w + (t - ctx->super_cnt) * 100);
            }
            return static_cast<double>(t * 100);
        };
        const double f0 = pw(tid) / total_w;
        const double f1 = pw(tid + 1) / total_w;
        const double dn = static_cast<double>(N);
        c0 = (tid == 0) ? 0 : static_cast<int>(std::floor(dn * (1.0 - std::sqrt(std::max(0.0, 1.0 - f0)))));
        c1 = (tid == nthreads - 1) ? N : static_cast<int>(std::floor(dn * (1.0 - std::sqrt(std::max(0.0, 1.0 - f1)))));
        if (c0 < 0) c0 = 0;
        if (c1 > N) c1 = N;
        if (c1 < c0) c1 = c0;
    }

    if (!ctx->lower_only) {
        int j = c0;
        for (; j + 1 < c1; j += 2) {
            const double *col0 = ctx->A + static_cast<size_t>(j + 0) * lda;
            const double *col1 = col0 + lda;
            float *d0_f32 = (do_pack && sp == MXP_STORE_FP32)
                ? (static_cast<float *>(ctx->dst_arena) + static_cast<size_t>(j + 0) * ctx->dst_ld) : nullptr;
            float *d1_f32 = d0_f32 ? (d0_f32 + ctx->dst_ld) : nullptr;
            uint16_t *d0_u16 = (do_pack && sp != MXP_STORE_FP32)
                ? (static_cast<uint16_t *>(ctx->dst_arena) + static_cast<size_t>(j + 0) * ctx->dst_ld) : nullptr;
            uint16_t *d1_u16 = d0_u16 ? (d0_u16 + ctx->dst_ld) : nullptr;
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
            const float64x2_t vzero = vdupq_n_f64(0.0);
            const float64x2_t vdmax = vdupq_n_f64(DBL_MAX);
            const float64x2_t vs = vdupq_n_f64(sdown);
            const uint32x4_t vbias = vdupq_n_u32(0x7FFFu);
            const uint32x4_t vone = vdupq_n_u32(1u);
            uint64x2_t vbad = vdupq_n_u64(0ULL);
            float64x2_t vmax = vdupq_n_f64(0.0);
            float64x2_t vmin = vdmax;
            for (; i + 7 < N; i += 8) {
                const float64x2_t x00 = vld1q_f64(col0 + i + 0), x01 = vld1q_f64(col0 + i + 2);
                const float64x2_t x02 = vld1q_f64(col0 + i + 4), x03 = vld1q_f64(col0 + i + 6);
                const float64x2_t x10 = vld1q_f64(col1 + i + 0), x11 = vld1q_f64(col1 + i + 2);
                const float64x2_t x12 = vld1q_f64(col1 + i + 4), x13 = vld1q_f64(col1 + i + 6);
                vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(x00), exp_mask), exp_mask));
                vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(x01), exp_mask), exp_mask));
                vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(x02), exp_mask), exp_mask));
                vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(x03), exp_mask), exp_mask));
                vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(x10), exp_mask), exp_mask));
                vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(x11), exp_mask), exp_mask));
                vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(x12), exp_mask), exp_mask));
                vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(x13), exp_mask), exp_mask));
                const float64x2_t a00 = vabsq_f64(x00), a01 = vabsq_f64(x01), a02 = vabsq_f64(x02), a03 = vabsq_f64(x03);
                const float64x2_t a10 = vabsq_f64(x10), a11 = vabsq_f64(x11), a12 = vabsq_f64(x12), a13 = vabsq_f64(x13);
                vst1q_f64(loc + i + 0, vaddq_f64(vld1q_f64(loc + i + 0), vaddq_f64(a00, a10)));
                vst1q_f64(loc + i + 2, vaddq_f64(vld1q_f64(loc + i + 2), vaddq_f64(a01, a11)));
                vst1q_f64(loc + i + 4, vaddq_f64(vld1q_f64(loc + i + 4), vaddq_f64(a02, a12)));
                vst1q_f64(loc + i + 6, vaddq_f64(vld1q_f64(loc + i + 6), vaddq_f64(a03, a13)));
                const float64x2_t m0 = vmaxnmq_f64(vmaxnmq_f64(a00, a01), vmaxnmq_f64(a02, a03));
                const float64x2_t m1 = vmaxnmq_f64(vmaxnmq_f64(a10, a11), vmaxnmq_f64(a12, a13));
                vmax = vmaxnmq_f64(vmax, vmaxnmq_f64(m0, m1));
                const float64x2_t mn0 = vminnmq_f64(
                    vminnmq_f64(vbslq_f64(vcgtq_f64(a00, vzero), a00, vdmax), vbslq_f64(vcgtq_f64(a01, vzero), a01, vdmax)),
                    vminnmq_f64(vbslq_f64(vcgtq_f64(a02, vzero), a02, vdmax), vbslq_f64(vcgtq_f64(a03, vzero), a03, vdmax)));
                const float64x2_t mn1 = vminnmq_f64(
                    vminnmq_f64(vbslq_f64(vcgtq_f64(a10, vzero), a10, vdmax), vbslq_f64(vcgtq_f64(a11, vzero), a11, vdmax)),
                    vminnmq_f64(vbslq_f64(vcgtq_f64(a12, vzero), a12, vdmax), vbslq_f64(vcgtq_f64(a13, vzero), a13, vdmax)));
                vmin = vminnmq_f64(vmin, vminnmq_f64(mn0, mn1));
                if (do_pack) {
                    const float32x4_t f00 = vcombine_f32(vcvt_f32_f64(vmulq_f64(x00, vs)), vcvt_f32_f64(vmulq_f64(x01, vs)));
                    const float32x4_t f01 = vcombine_f32(vcvt_f32_f64(vmulq_f64(x02, vs)), vcvt_f32_f64(vmulq_f64(x03, vs)));
                    const float32x4_t f10 = vcombine_f32(vcvt_f32_f64(vmulq_f64(x10, vs)), vcvt_f32_f64(vmulq_f64(x11, vs)));
                    const float32x4_t f11 = vcombine_f32(vcvt_f32_f64(vmulq_f64(x12, vs)), vcvt_f32_f64(vmulq_f64(x13, vs)));
                    if (d0_f32) {
                        vst1q_f32(d0_f32 + i + 0, f00); vst1q_f32(d0_f32 + i + 4, f01);
                        vst1q_f32(d1_f32 + i + 0, f10); vst1q_f32(d1_f32 + i + 4, f11);
                    } else if (sp == MXP_STORE_FP16) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                        vst1q_u16(d0_u16 + i, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f00), vcvt_f16_f32(f01))));
                        vst1q_u16(d1_u16 + i, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f10), vcvt_f16_f32(f11))));
#else
                        for (int k = 0; k < 8; ++k) {
                            d0_u16[i + k] = mxp_f32_to_f16_bits(static_cast<float>(col0[i + k] * sdown));
                            d1_u16[i + k] = mxp_f32_to_f16_bits(static_cast<float>(col1[i + k] * sdown));
                        }
#endif
                    } else {
                        uint32x4_t u00 = vreinterpretq_u32_f32(f00), u01 = vreinterpretq_u32_f32(f01);
                        uint32x4_t u10 = vreinterpretq_u32_f32(f10), u11 = vreinterpretq_u32_f32(f11);
                        u00 = vaddq_u32(u00, vaddq_u32(vbias, vandq_u32(vshrq_n_u32(u00, 16), vone)));
                        u01 = vaddq_u32(u01, vaddq_u32(vbias, vandq_u32(vshrq_n_u32(u01, 16), vone)));
                        u10 = vaddq_u32(u10, vaddq_u32(vbias, vandq_u32(vshrq_n_u32(u10, 16), vone)));
                        u11 = vaddq_u32(u11, vaddq_u32(vbias, vandq_u32(vshrq_n_u32(u11, 16), vone)));
                        vst1q_u16(d0_u16 + i, vcombine_u16(vshrn_n_u32(u00, 16), vshrn_n_u32(u01, 16)));
                        vst1q_u16(d1_u16 + i, vcombine_u16(vshrn_n_u32(u10, 16), vshrn_n_u32(u11, 16)));
                    }
                }
            }
            if ((vgetq_lane_u64(vbad, 0) | vgetq_lane_u64(vbad, 1)) != 0ULL) bad_nf = true;
            const double mm = vmaxnmvq_f64(vmax);
            if (mm > lmax) lmax = mm;
            const double mn = vminnmvq_f64(vmin);
            if (mn < lmin) lmin = mn;
#endif
            for (; i < N; ++i) {
                const double v0 = col0[i], v1 = col1[i];
                if (!std::isfinite(v0)) bad_nf = true;
                else {
                    const double av = std::fabs(v0);
                    loc[i] += av;
                    if (av > lmax) lmax = av;
                    if (av > 0.0 && av < lmin) lmin = av;
                }
                if (!std::isfinite(v1)) bad_nf = true;
                else {
                    const double av = std::fabs(v1);
                    loc[i] += av;
                    if (av > lmax) lmax = av;
                    if (av > 0.0 && av < lmin) lmin = av;
                }
                if (do_pack) {
                    const float fv0 = static_cast<float>(v0 * sdown);
                    const float fv1 = static_cast<float>(v1 * sdown);
                    if (d0_f32) { d0_f32[i] = fv0; d1_f32[i] = fv1; }
                    else if (sp == MXP_STORE_FP16) {
                        d0_u16[i] = mxp_f32_to_f16_bits(fv0);
                        d1_u16[i] = mxp_f32_to_f16_bits(fv1);
                    } else {
                        d0_u16[i] = mxp_f32_to_bf16_bits(fv0);
                        d1_u16[i] = mxp_f32_to_bf16_bits(fv1);
                    }
                }
            }
            if (do_pack && ctx->dst_diag) {
                ctx->dst_diag[j + 0] = static_cast<float>(col0[j + 0] * sdown);
                ctx->dst_diag[j + 1] = static_cast<float>(col1[j + 1] * sdown);
            }
        }
        for (; j < c1; ++j) {
            const double *col = ctx->A + static_cast<size_t>(j) * lda;
            float *dst_f32 = (do_pack && sp == MXP_STORE_FP32)
                ? (static_cast<float *>(ctx->dst_arena) + static_cast<size_t>(j) * ctx->dst_ld) : nullptr;
            uint16_t *dst_u16 = (do_pack && sp != MXP_STORE_FP32)
                ? (static_cast<uint16_t *>(ctx->dst_arena) + static_cast<size_t>(j) * ctx->dst_ld) : nullptr;
            for (int i = 0; i < N; ++i) {
                const double v = col[i];
                if (!std::isfinite(v)) bad_nf = true;
                else {
                    const double av = std::fabs(v);
                    loc[i] += av;
                    if (av > lmax) lmax = av;
                    if (av > 0.0 && av < lmin) lmin = av;
                }
                if (do_pack) {
                    const float fv = static_cast<float>(v * sdown);
                    if (dst_f32) dst_f32[i] = fv;
                    else if (sp == MXP_STORE_FP16) dst_u16[i] = mxp_f32_to_f16_bits(fv);
                    else dst_u16[i] = mxp_f32_to_bf16_bits(fv);
                }
            }
            if (do_pack && ctx->dst_diag) {
                ctx->dst_diag[j] = static_cast<float>(col[j] * sdown);
            }
        }
    } else {
        /* Strictly lower-only (i >= j): contiguous equal-area columns, 128-bit vst1q_u16 stores,
         * NEVER reads strict upper triangle of A AND NEVER zeroes unused upper triangle of dst! */
        for (int j = c0; j < c1; ++j) {
            const double *col = ctx->A + static_cast<size_t>(j) * lda;
            float *dst_f32 = (do_pack && sp == MXP_STORE_FP32)
                ? (static_cast<float *>(ctx->dst_arena) + static_cast<size_t>(j) * ctx->dst_ld) : nullptr;
            uint16_t *dst_u16 = (do_pack && sp != MXP_STORE_FP32)
                ? (static_cast<uint16_t *>(ctx->dst_arena) + static_cast<size_t>(j) * ctx->dst_ld) : nullptr;
            const double d = col[j];
            if (!std::isfinite(d)) {
                bad_nf = true;
                bad_diag = true;
            } else {
                if (!(d > 0.0)) bad_diag = true;
                const double ad = std::fabs(d);
                if (ad > lmax) lmax = ad;
                if (ad > 0.0 && ad < lmin) lmin = ad;
            }
            if (do_pack) {
                const float fd = static_cast<float>(d * sdown);
                if (dst_f32) dst_f32[j] = fd;
                else if (sp == MXP_STORE_FP16) dst_u16[j] = mxp_f32_to_f16_bits(fd);
                else dst_u16[j] = mxp_f32_to_bf16_bits(fd);
                if (ctx->dst_diag) ctx->dst_diag[j] = fd;
            }
            double ca = std::isfinite(d) ? std::fabs(d) : 0.0;
            int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
            const float64x2_t vzero = vdupq_n_f64(0.0);
            const float64x2_t vdmax = vdupq_n_f64(DBL_MAX);
            const float64x2_t vs = vdupq_n_f64(sdown);
            const uint32x4_t vbias = vdupq_n_u32(0x7FFFu);
            const uint32x4_t vone = vdupq_n_u32(1u);
            uint64x2_t vbad = vdupq_n_u64(0ULL);
            float64x2_t vmax = vdupq_n_f64(0.0);
            float64x2_t vmin = vdmax;
            float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);
            for (; i + 7 < N; i += 8) {
                const float64x2_t x0 = vld1q_f64(col + i + 0);
                const float64x2_t x1 = vld1q_f64(col + i + 2);
                const float64x2_t x2 = vld1q_f64(col + i + 4);
                const float64x2_t x3 = vld1q_f64(col + i + 6);
                vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(x0), exp_mask), exp_mask));
                vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(x1), exp_mask), exp_mask));
                vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(x2), exp_mask), exp_mask));
                vbad = vorrq_u64(vbad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(x3), exp_mask), exp_mask));
                const float64x2_t a0 = vabsq_f64(x0);
                const float64x2_t a1 = vabsq_f64(x1);
                const float64x2_t a2 = vabsq_f64(x2);
                const float64x2_t a3 = vabsq_f64(x3);
                vst1q_f64(loc + i + 0, vaddq_f64(vld1q_f64(loc + i + 0), a0));
                vst1q_f64(loc + i + 2, vaddq_f64(vld1q_f64(loc + i + 2), a1));
                vst1q_f64(loc + i + 4, vaddq_f64(vld1q_f64(loc + i + 4), a2));
                vst1q_f64(loc + i + 6, vaddq_f64(vld1q_f64(loc + i + 6), a3));
                acc0 = vaddq_f64(acc0, vaddq_f64(a0, a1));
                acc1 = vaddq_f64(acc1, vaddq_f64(a2, a3));
                vmax = vmaxnmq_f64(vmax, vmaxnmq_f64(vmaxnmq_f64(a0, a1), vmaxnmq_f64(a2, a3)));
                const float64x2_t nz0 = vbslq_f64(vcgtq_f64(a0, vzero), a0, vdmax);
                const float64x2_t nz1 = vbslq_f64(vcgtq_f64(a1, vzero), a1, vdmax);
                const float64x2_t nz2 = vbslq_f64(vcgtq_f64(a2, vzero), a2, vdmax);
                const float64x2_t nz3 = vbslq_f64(vcgtq_f64(a3, vzero), a3, vdmax);
                vmin = vminnmq_f64(vmin, vminnmq_f64(vminnmq_f64(nz0, nz1), vminnmq_f64(nz2, nz3)));
                if (do_pack) {
                    const float32x4_t f0 = vcombine_f32(
                        vcvt_f32_f64(vmulq_f64(x0, vs)),
                        vcvt_f32_f64(vmulq_f64(x1, vs)));
                    const float32x4_t f1 = vcombine_f32(
                        vcvt_f32_f64(vmulq_f64(x2, vs)),
                        vcvt_f32_f64(vmulq_f64(x3, vs)));
                    if (dst_f32) {
                        vst1q_f32(dst_f32 + i + 0, f0);
                        vst1q_f32(dst_f32 + i + 4, f1);
                    } else if (sp == MXP_STORE_FP16) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                        vst1q_u16(dst_u16 + i, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1))));
#else
                        for (int k = 0; k < 8; ++k) dst_u16[i + k] = mxp_f32_to_f16_bits(static_cast<float>(col[i + k] * sdown));
#endif
                    } else {
                        uint32x4_t u0 = vreinterpretq_u32_f32(f0);
                        uint32x4_t u1 = vreinterpretq_u32_f32(f1);
                        u0 = vaddq_u32(u0, vaddq_u32(vbias, vandq_u32(vshrq_n_u32(u0, 16), vone)));
                        u1 = vaddq_u32(u1, vaddq_u32(vbias, vandq_u32(vshrq_n_u32(u1, 16), vone)));
                        vst1q_u16(dst_u16 + i, vcombine_u16(vshrn_n_u32(u0, 16), vshrn_n_u32(u1, 16)));
                    }
                }
            }
            if ((vgetq_lane_u64(vbad, 0) | vgetq_lane_u64(vbad, 1)) != 0ULL) bad_nf = true;
            const float64x2_t acc = vaddq_f64(acc0, acc1);
            ca += vgetq_lane_f64(acc, 0) + vgetq_lane_f64(acc, 1);
            const double m0 = vmaxnmvq_f64(vmax);
            if (m0 > lmax) lmax = m0;
            const double mn0 = vminnmvq_f64(vmin);
            if (mn0 < lmin) lmin = mn0;
#endif
            for (; i < N; ++i) {
                const double v = col[i];
                if (!std::isfinite(v)) {
                    bad_nf = true;
                } else {
                    const double av = std::fabs(v);
                    loc[i] += av;
                    ca += av;
                    if (av > lmax) lmax = av;
                    if (av > 0.0 && av < lmin) lmin = av;
                }
                if (do_pack) {
                    const float fv = static_cast<float>(v * sdown);
                    if (dst_f32) dst_f32[i] = fv;
                    else if (sp == MXP_STORE_FP16) dst_u16[i] = mxp_f32_to_f16_bits(fv);
                    else dst_u16[i] = mxp_f32_to_bf16_bits(fv);
                }
            }
            loc[j] += ca;
        }
    }
    ctx->t_max[tid] = lmax;
    ctx->t_min_nz[tid] = lmin;
    ctx->t_nonfinite[tid] = bad_nf ? 1 : 0;
    ctx->t_nonpos_diag[tid] = bad_diag ? 1 : 0;

    if (ctx->fuse_reduce) {
        int local_sense = 0;
        ctx->bar.wait(local_sense);
        int r0 = 0, r1 = 0;
        mxp_weighted_range(0, N, tid, nthreads, 16, ctx->super_cnt, ctx->super_w, r0, r1);
        double best = 0.0;
        for (int i = r0; i < r1; ++i) {
            double s = 0.0;
            for (int t = 0; t < nthreads; ++t) {
                s += ctx->row_partials[static_cast<size_t>(t) * n_sz + static_cast<size_t>(i)];
            }
            if (!std::isfinite(s)) { best = INFINITY; break; }
            if (s > best) best = s;
        }
        ctx->t_row_best[tid] = best;
    }
}

static MxpPreflightResult mxp_preflight_and_pack_f64(
    int N, const double *A, int lda, bool lower_only,
    MxpArena *arena, double scale_down) {
    MxpPreflightResult res;
    if (N <= 0) return res;
    const size_t n_sz = static_cast<size_t>(N);
    const int req_workers = (N >= 256)
        ? ozaki_cpu_limit_threads(std::min(kMxpAllTeamMax, mxp_hw_ncpu())) : 1;
    std::vector<double> partials(static_cast<size_t>(req_workers) * n_sz);
    MxpPreflightPackCtx ctx;
    ctx.N = N;
    ctx.A = A;
    ctx.lda = static_cast<size_t>(lda);
    ctx.dst_arena = arena ? arena->mem : nullptr;
    ctx.dst_diag = arena ? arena->diag_f32() : nullptr;
    ctx.dst_ld = arena ? static_cast<size_t>(arena->ld) : 0u;
    ctx.store_prec = arena ? arena->store_prec : MXP_STORE_FP32;
    ctx.scale_down = scale_down;
    ctx.lower_only = lower_only;
    ctx.fuse_reduce = false;
    ctx.super_cnt = mxp_hw_perflevel0_cpus();
    ctx.super_w = mxp_super_weight();
    ctx.row_partials = partials.data();
    ctx.next_col.store(0, std::memory_order_relaxed);
    for (int t = 0; t < kMxpAllTeamMax; ++t) {
        ctx.t_max[t] = 0.0;
        ctx.t_min_nz[t] = DBL_MAX;
        ctx.t_row_best[t] = 0.0;
        ctx.t_nonfinite[t] = 0;
        ctx.t_nonpos_diag[t] = 0;
    }

    int nw = 1;
    if (req_workers >= 2 && ozaki_cpu_sme_neon_available()) {
        int sme = 0, neon = 0;
        ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
        const int cand = std::min(req_workers, std::max(1, sme + neon));
        if (cand >= 2) {
            ctx.fuse_reduce = true;
            ctx.expected_workers = cand;
            ctx.bar.init(cand);
            if (ozaki_sme_run_team(cand, mxp_preflight_pack_worker, &ctx) == 0 && ctx.started) {
                nw = cand;
            } else {
                ctx.fuse_reduce = false;
                ctx.next_col.store(0, std::memory_order_relaxed);
                nw = mxp_run_gcd(req_workers, mxp_preflight_pack_worker, &ctx);
            }
        } else {
            nw = mxp_run_team_or_gcd(req_workers, mxp_preflight_pack_worker, &ctx);
        }
    } else {
        nw = mxp_run_team_or_gcd(req_workers, mxp_preflight_pack_worker, &ctx);
    }

    for (int t = 0; t < nw; ++t) {
        if (ctx.t_nonfinite[t]) res.has_nonfinite = true;
        if (ctx.t_nonpos_diag[t]) res.has_nonpos_diag = true;
        if (ctx.t_max[t] > res.max_abs) res.max_abs = ctx.t_max[t];
        if (ctx.t_min_nz[t] < res.min_nz) res.min_nz = ctx.t_min_nz[t];
    }
    if (res.has_nonfinite) {
        res.norm_a_inf = INFINITY;
        return res;
    }
    double best = 0.0;
    if (ctx.fuse_reduce) {
        for (int t = 0; t < nw; ++t) {
            if (!std::isfinite(ctx.t_row_best[t])) {
                res.norm_a_inf = INFINITY;
                return res;
            }
            if (ctx.t_row_best[t] > best) best = ctx.t_row_best[t];
        }
    } else {
        for (size_t i = 0; i < n_sz; ++i) {
            double s = 0.0;
            for (int t = 0; t < nw; ++t) s += partials[static_cast<size_t>(t) * n_sz + i];
            if (!std::isfinite(s)) {
                res.norm_a_inf = INFINITY;
                return res;
            }
            if (s > best) best = s;
        }
    }
    res.norm_a_inf = best;
    return res;
}

struct MxpPackArenaCtx {
    int N;
    const double *A;
    size_t lda;
    void *dst;
    float *dst_diag;
    size_t dst_ld;
    MxpStorePrec sp;
    double scale_down;
    bool lower_only;
    alignas(128) std::atomic<int> next_col{0};
};

static void mxp_pack_arena_worker(int tid, int nthreads, void *opaque) {
    (void)tid;
    (void)nthreads;
    MxpPackArenaCtx *ctx = static_cast<MxpPackArenaCtx *>(opaque);
    const int N = ctx->N;
    const int chunk = (N >= 2048) ? 16 : 8;
    for (;;) {
        const int j0 = ctx->next_col.fetch_add(chunk, std::memory_order_relaxed);
        if (j0 >= N) break;
        const int j1 = std::min(j0 + chunk, N);
        for (int j = j0; j < j1; ++j) {
            const double *src = ctx->A + static_cast<size_t>(j) * ctx->lda;
            const int r0 = ctx->lower_only ? j : 0;
            if (ctx->sp == MXP_STORE_FP32) {
                mxp_pack_f64_to_f32_col(
                    src, static_cast<float *>(ctx->dst) + static_cast<size_t>(j) * ctx->dst_ld,
                    r0, N, ctx->scale_down);
            } else {
                mxp_pack_f64_to_u16_col(
                    src, static_cast<uint16_t *>(ctx->dst) + static_cast<size_t>(j) * ctx->dst_ld,
                    r0, N, ctx->scale_down, ctx->sp);
                if (ctx->dst_diag) ctx->dst_diag[j] = static_cast<float>(src[j] * ctx->scale_down);
            }
        }
    }
}

static void mxp_pack_f64_to_arena(
    int N, const double *A, int lda, MxpArena &arena, double scale_down, bool lower_only) {
    MxpPackArenaCtx ctx;
    ctx.N = N;
    ctx.A = A;
    ctx.lda = static_cast<size_t>(lda);
    ctx.dst = arena.mem;
    ctx.dst_diag = arena.diag_f32();
    ctx.dst_ld = static_cast<size_t>(arena.ld);
    ctx.sp = arena.store_prec;
    ctx.scale_down = scale_down;
    ctx.lower_only = lower_only;
    ctx.next_col.store(0, std::memory_order_relaxed);
    if (N >= 256) {
        mxp_run_team_or_gcd(kMxpAllTeamMax, mxp_pack_arena_worker, &ctx);
    } else {
        mxp_pack_arena_worker(0, 1, &ctx);
    }
}

/* ---- Panel Copy Helpers between 2-byte Resident A_low and FP32 Panel Scratch ---- */
struct MxpPanelCopyCtx {
    int rows;
    int cols;
    const uint16_t *u16_src;
    uint16_t *u16_dst;
    size_t ld_u16;
    const float *f32_src;
    float *f32_dst;
    size_t ld_f32;
    MxpStorePrec sp;
    bool to_f32;
    bool lower_only;
    alignas(128) std::atomic<int> next_col{0};
    alignas(128) std::atomic<int> overflow{0};
};

static void mxp_panel_copy_worker(int tid, int nthreads, void *opaque) {
    (void)tid;
    (void)nthreads;
    MxpPanelCopyCtx *ctx = static_cast<MxpPanelCopyCtx *>(opaque);
    const int rows = ctx->rows;
    const int cols = ctx->cols;
    const int chunk = (cols >= 64) ? 8 : 4;
    bool local_ov = false;
    for (;;) {
        const int c0 = ctx->next_col.fetch_add(chunk, std::memory_order_relaxed);
        if (c0 >= cols) break;
        const int c1 = std::min(c0 + chunk, cols);
        if (ctx->to_f32) {
            for (int c = c0; c < c1; ++c) {
                const uint16_t *s = ctx->u16_src + static_cast<size_t>(c) * ctx->ld_u16;
                float *d = ctx->f32_dst + static_cast<size_t>(c) * ctx->ld_f32;
                int r = ctx->lower_only ? c : 0;
                if (ctx->sp == MXP_STORE_FP16) {
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                    for (; r + 15 < rows; r += 16) {
                        const float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(s + r + 0));
                        const float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(s + r + 8));
                        vst1q_f32(d + r + 0,  vcvt_f32_f16(vget_low_f16(h0)));
                        vst1q_f32(d + r + 4,  vcvt_f32_f16(vget_high_f16(h0)));
                        vst1q_f32(d + r + 8,  vcvt_f32_f16(vget_low_f16(h1)));
                        vst1q_f32(d + r + 12, vcvt_f32_f16(vget_high_f16(h1)));
                    }
                    for (; r + 7 < rows; r += 8) {
                        const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(s + r));
                        vst1q_f32(d + r + 0, vcvt_f32_f16(vget_low_f16(h)));
                        vst1q_f32(d + r + 4, vcvt_f32_f16(vget_high_f16(h)));
                    }
#endif
                    for (; r < rows; ++r) d[r] = mxp_f16_bits_to_f32(s[r]);
                } else {
#if defined(__APPLE__) && defined(__aarch64__)
                    for (; r + 15 < rows; r += 16) {
                        const uint16x8_t u0 = vld1q_u16(s + r + 0);
                        const uint16x8_t u1 = vld1q_u16(s + r + 8);
                        vst1q_f32(d + r + 0,  vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0), 16)));
                        vst1q_f32(d + r + 4,  vreinterpretq_f32_u32(vshll_high_n_u16(u0, 16)));
                        vst1q_f32(d + r + 8,  vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1), 16)));
                        vst1q_f32(d + r + 12, vreinterpretq_f32_u32(vshll_high_n_u16(u1, 16)));
                    }
                    for (; r + 7 < rows; r += 8) {
                        const uint16x8_t u = vld1q_u16(s + r);
                        vst1q_f32(d + r + 0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16)));
                        vst1q_f32(d + r + 4, vreinterpretq_f32_u32(vshll_high_n_u16(u, 16)));
                    }
#endif
                    for (; r < rows; ++r) d[r] = mxp_bf16_bits_to_f32(s[r]);
                }
            }
        } else {
            for (int c = c0; c < c1; ++c) {
                const float *s = ctx->f32_src + static_cast<size_t>(c) * ctx->ld_f32;
                uint16_t *d = ctx->u16_dst + static_cast<size_t>(c) * ctx->ld_u16;
                int r = ctx->lower_only ? c : 0;
                if (ctx->sp == MXP_STORE_FP16) {
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                    const float32x4_t vlim = vdupq_n_f32(65000.0f);
                    uint32x4_t vbad = vdupq_n_u32(0u);
                    for (; r + 15 < rows; r += 16) {
                        const float32x4_t f0 = vld1q_f32(s + r + 0);
                        const float32x4_t f1 = vld1q_f32(s + r + 4);
                        const float32x4_t f2 = vld1q_f32(s + r + 8);
                        const float32x4_t f3 = vld1q_f32(s + r + 12);
                        vbad = vorrq_u32(vbad, vmvnq_u32(vcleq_f32(vabsq_f32(f0), vlim)));
                        vbad = vorrq_u32(vbad, vmvnq_u32(vcleq_f32(vabsq_f32(f1), vlim)));
                        vbad = vorrq_u32(vbad, vmvnq_u32(vcleq_f32(vabsq_f32(f2), vlim)));
                        vbad = vorrq_u32(vbad, vmvnq_u32(vcleq_f32(vabsq_f32(f3), vlim)));
                        vst1q_u16(d + r + 0, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1))));
                        vst1q_u16(d + r + 8, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f2), vcvt_f16_f32(f3))));
                    }
                    for (; r + 7 < rows; r += 8) {
                        const float32x4_t f0 = vld1q_f32(s + r + 0);
                        const float32x4_t f1 = vld1q_f32(s + r + 4);
                        vbad = vorrq_u32(vbad, vmvnq_u32(vcleq_f32(vabsq_f32(f0), vlim)));
                        vbad = vorrq_u32(vbad, vmvnq_u32(vcleq_f32(vabsq_f32(f1), vlim)));
                        vst1q_u16(d + r, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1))));
                    }
                    if ((vgetq_lane_u32(vbad, 0) | vgetq_lane_u32(vbad, 1) |
                         vgetq_lane_u32(vbad, 2) | vgetq_lane_u32(vbad, 3)) != 0u) {
                        local_ov = true;
                    }
#endif
                    for (; r < rows; ++r) {
                        const float v = s[r];
                        if (!(std::fabs(v) <= 65000.0f)) local_ov = true;
                        d[r] = mxp_f32_to_f16_bits(v);
                    }
                } else {
#if defined(__APPLE__) && defined(__aarch64__)
                    const uint32x4_t vbias = vdupq_n_u32(0x7FFFu);
                    const uint32x4_t vone = vdupq_n_u32(1u);
                    const uint32x4_t vexp = vdupq_n_u32(0x7F800000u);
                    uint32x4_t vbad = vdupq_n_u32(0u);
                    for (; r + 15 < rows; r += 16) {
                        uint32x4_t u0 = vreinterpretq_u32_f32(vld1q_f32(s + r + 0));
                        uint32x4_t u1 = vreinterpretq_u32_f32(vld1q_f32(s + r + 4));
                        uint32x4_t u2 = vreinterpretq_u32_f32(vld1q_f32(s + r + 8));
                        uint32x4_t u3 = vreinterpretq_u32_f32(vld1q_f32(s + r + 12));
                        vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(u0, vexp), vexp));
                        vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(u1, vexp), vexp));
                        vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(u2, vexp), vexp));
                        vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(u3, vexp), vexp));
                        u0 = vaddq_u32(u0, vaddq_u32(vbias, vandq_u32(vshrq_n_u32(u0, 16), vone)));
                        u1 = vaddq_u32(u1, vaddq_u32(vbias, vandq_u32(vshrq_n_u32(u1, 16), vone)));
                        u2 = vaddq_u32(u2, vaddq_u32(vbias, vandq_u32(vshrq_n_u32(u2, 16), vone)));
                        u3 = vaddq_u32(u3, vaddq_u32(vbias, vandq_u32(vshrq_n_u32(u3, 16), vone)));
                        vst1q_u16(d + r + 0, vcombine_u16(vshrn_n_u32(u0, 16), vshrn_n_u32(u1, 16)));
                        vst1q_u16(d + r + 8, vcombine_u16(vshrn_n_u32(u2, 16), vshrn_n_u32(u3, 16)));
                    }
                    for (; r + 7 < rows; r += 8) {
                        uint32x4_t u0 = vreinterpretq_u32_f32(vld1q_f32(s + r + 0));
                        uint32x4_t u1 = vreinterpretq_u32_f32(vld1q_f32(s + r + 4));
                        vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(u0, vexp), vexp));
                        vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(u1, vexp), vexp));
                        u0 = vaddq_u32(u0, vaddq_u32(vbias, vandq_u32(vshrq_n_u32(u0, 16), vone)));
                        u1 = vaddq_u32(u1, vaddq_u32(vbias, vandq_u32(vshrq_n_u32(u1, 16), vone)));
                        vst1q_u16(d + r, vcombine_u16(vshrn_n_u32(u0, 16), vshrn_n_u32(u1, 16)));
                    }
                    if ((vgetq_lane_u32(vbad, 0) | vgetq_lane_u32(vbad, 1) |
                         vgetq_lane_u32(vbad, 2) | vgetq_lane_u32(vbad, 3)) != 0u) {
                        local_ov = true;
                    }
#endif
                    for (; r < rows; ++r) {
                        const float v = s[r];
                        if (!std::isfinite(v)) local_ov = true;
                        d[r] = mxp_f32_to_bf16_bits(v);
                    }
                }
            }
        }
    }
    if (local_ov) ctx->overflow.store(1, std::memory_order_relaxed);
}

static void mxp_panel_unpack_to_f32(
    int rows, int cols, const uint16_t *src, int ld_src, float *dst, int ld_dst, MxpStorePrec sp,
    bool lower_only = false) {
    MxpPanelCopyCtx ctx;
    ctx.rows = rows; ctx.cols = cols;
    ctx.u16_src = src; ctx.u16_dst = nullptr; ctx.ld_u16 = static_cast<size_t>(ld_src);
    ctx.f32_src = nullptr; ctx.f32_dst = dst; ctx.ld_f32 = static_cast<size_t>(ld_dst);
    ctx.sp = sp; ctx.to_f32 = true; ctx.lower_only = lower_only;
    ctx.next_col.store(0, std::memory_order_relaxed);
    ctx.overflow.store(0, std::memory_order_relaxed);
    if (static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) >= 65536ULL && cols >= 16) {
        mxp_run_team_or_gcd(kMxpAllTeamMax, mxp_panel_copy_worker, &ctx);
    } else {
        mxp_panel_copy_worker(0, 1, &ctx);
    }
}

static bool mxp_panel_pack_from_f32(
    int rows, int cols, const float *src, int ld_src, uint16_t *dst, int ld_dst, MxpStorePrec sp,
    bool lower_only = false) {
    MxpPanelCopyCtx ctx;
    ctx.rows = rows; ctx.cols = cols;
    ctx.u16_src = nullptr; ctx.u16_dst = dst; ctx.ld_u16 = static_cast<size_t>(ld_dst);
    ctx.f32_src = src; ctx.f32_dst = nullptr; ctx.ld_f32 = static_cast<size_t>(ld_src);
    ctx.sp = sp; ctx.to_f32 = false; ctx.lower_only = lower_only;
    ctx.next_col.store(0, std::memory_order_relaxed);
    ctx.overflow.store(0, std::memory_order_relaxed);
    if (static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) >= 65536ULL && cols >= 16) {
        mxp_run_team_or_gcd(kMxpAllTeamMax, mxp_panel_copy_worker, &ctx);
    } else {
        mxp_panel_copy_worker(0, 1, &ctx);
    }
    return ctx.overflow.load(std::memory_order_relaxed) == 0;
}

static void mxp_slaswp_u16(
    int first_col, int n, uint16_t *A_base, int ld, int k1, int k2, const int *ipiv,
    MxpStorePrec sp, float *diag_f32) {
    if (n <= 0 || k1 >= k2) return;
    const size_t ld_sz = static_cast<size_t>(ld);
    for (int c = 0; c < n; ++c) {
        const int col_abs = first_col + c;
        uint16_t *col = A_base + static_cast<size_t>(col_abs) * ld_sz;
        bool diag_hit = false;
        for (int i = k1; i < k2; ++i) {
            const int p = ipiv[i];
            if (p != i) {
                if (i == col_abs || p == col_abs) diag_hit = true;
                const uint16_t t = col[i];
                col[i] = col[p];
                col[p] = t;
            }
        }
        if (diag_hit && diag_f32) {
            diag_f32[col_abs] = (sp == MXP_STORE_FP16)
                ? mxp_f16_bits_to_f32(col[col_abs]) : mxp_bf16_bits_to_f32(col[col_abs]);
        }
    }
}

static inline double mxp_cb_gpu_ms(id<MTLCommandBuffer> cb, double fallback_ms) {
    if (cb) {
        const double s = cb.GPUStartTime;
        const double e = cb.GPUEndTime;
        if (e > s && s > 0.0) {
            return (e - s) * 1e3;
        }
    }
    return fallback_ms;
}

/* ============================================================================
 * 6. Stage 1 Zero-Bubble Schedule A++ Factorizations (LU & Cholesky)
 *    Supporting FP32, Resident FP16 (536MB @ 16K), and Resident BF16 Arenas
 * ============================================================================ */

static int mxp_choose_swizzle(bool is_apple10) {
    const int env_sw = mxp_parse_pos_env_int("OZAKI_MXP_SWIZZLE", 0, 4);
    if (env_sw > 0) return env_sw;
    const char *v = std::getenv("OZAKI_MXP_SWIZZLE");
    if (v && std::strcmp(v, "0") == 0) return 0;
    return is_apple10 ? 3 : 2;
}

static int mxp_choose_step_nb(int user_nb, bool is_apple10, bool is_chol, int rem, int total_n, bool is_first) {
    if (user_nb > 0) return std::min(user_nb, rem);
    if (is_first) {
        const int env_nb0 = mxp_parse_pos_env_int("OZAKI_MXP_NB0", 32, 2048);
        if (env_nb0 > 0) return std::min(env_nb0, rem);
    }
    const int env_nb = mxp_parse_pos_env_int("OZAKI_MXP_NB", 32, 4096);
    if (env_nb > 0) return std::min(env_nb, rem);

    if (total_n <= 128) return rem;
    if (total_n <= 512) return std::min(64, rem);
    if (total_n <= 1536) return std::min(128, rem);
    if (total_n <= 3072) return std::min(256, rem);

    if (is_apple10) {
        if (total_n >= 12288) {
            if (is_chol) {
                /* Compact step-0 panel (256) + tapered Chol nb keeps CPU spotrf+strtri 100% hidden! */
                if (is_first) return std::min(256, rem);
                if (rem >= 6144) return std::min(768, rem);
                if (rem >= 3584) return std::min(512, rem);
                if (rem >= 1792) return std::min(384, rem);
                return std::min(256, rem);
            }
            /* Tapered 2B resident LU: nb0=192 feeds GPU 1.2ms sooner, nb=640 in GPU-bound
             * top half, aggressively tapered 512->384->256->192->128 in CPU-bound bottom 8K
             * (all multiples of 64 -> DUAL_U12 fires on every step!). */
            if (is_first) return std::min(192, rem);
            if (rem >= 10240) return std::min(640, rem);
            if (rem >= 7680)  return std::min(512, rem);
            if (rem >= 5120)  return std::min(384, rem);
            if (rem >= 3072)  return std::min(256, rem);
            if (rem >= 1280)  return std::min(192, rem);
            return std::min(128, rem);
        }
        if (total_n >= 6144) {
            if (is_chol) {
                if (is_first) return std::min(256, rem);
                if (rem >= 4096) return std::min(640, rem);
                if (rem >= 2048) return std::min(512, rem);
                return std::min(256, rem);
            }
            if (is_first) return std::min(192, rem);
            if (rem >= 4608) return std::min(384, rem);
            if (rem >= 2048) return std::min(256, rem);
            if (rem >= 1024) return std::min(192, rem);
            return std::min(128, rem);
        }
        return std::min((rem >= 1536) ? 512 : 256, rem);
    }

    if (rem >= 2048) return std::min(384, rem);
    if (rem >= 1024) return std::min(256, rem);
    return std::min(128, rem);
}

static int mxp_gpu_min_trailing(int N, bool is_apple10) {
    const int env_min = mxp_parse_pos_env_int("OZAKI_MXP_GPU_MIN_TRAILING", 1, 4096);
    if (env_min > 0) return env_min;
    if (is_apple10) return 128;
    return (N < 1024) ? 64 : 128;
}

struct MxpStage1Timings {
    double gpu_trailing_ms = 0.0;
    double cpu_panel_ms = 0.0;
    double cpu_trsm_ms = 0.0;
    double cpu_swap_ms = 0.0;
    double lookahead_overlap_ms = 0.0;
};

/* Returns: 0=ok, 1=factor guard rejected (escalate to Stage 2),
 *          2=resident 2B arena overflow/fallback (retry Stage 1 on A_f32),
 *         <0=fatal GPU/memory error. */
static int mxp_stage1_lu_factor(
    const ozaki_metal_zgemm_runtime_t &rt,
    const MxpMetalPipelines &pipes,
    int prec,
    int user_nb,
    int N,
    MxpArena &arena,
    MxpPackScratch &scratch,
    int *ipiv,
    MxpStage1Timings &tm) {
    const bool is_apple10 = (rt.supports_apple10 != 0);
    const int gpu_min = mxp_gpu_min_trailing(N, is_apple10);
    const bool is_2b = (arena.store_prec != MXP_STORE_FP32);
    const bool is_fp8 = (prec == OZAKI_MXP_PREC_FP8);
    const bool use_trtri_opt = mxp_parse_bool_env("OZAKI_MXP_TRTRI", is_apple10 || is_2b);
    const size_t elem_b = mxp_prec_elem_bytes(prec);
    const int swizzle = mxp_choose_swizzle(is_apple10);
    const int ld = arena.ld;
    const size_t ld_sz = static_cast<size_t>(ld);
    id<MTLBuffer> A_buf = arena.buf;
    id<MTLBuffer> diag_buf = arena.buf_diag;
    float *A_f32 = arena.f32_ptr();
    uint16_t *A_u16 = arena.u16_ptr();
    float *diag_f32 = arena.diag_f32();

    /* Drain committed GPU work before returning control to the buffer owner. */
    MxpAsyncCbGuard async_cb;

    if (!scratch.ensure(rt.dev, scratch.buf_scales, 8u * sizeof(ozaki_mxp_gpu_scale_t))) {
        return -2;
    }

    MxpLaswpCycleBuilder laswp_builder;
    laswp_builder.init(N);
    std::vector<float> trtri_tmp;
    std::vector<float> panel_f32;

    struct DefLeft { int p0; int p1; int next_piv; };
    std::vector<DefLeft> deferred_left;

    const auto upload_laswp_cycles = [&](int k1, int k2, uint32_t &out_cycles) -> bool {
        out_cycles = laswp_builder.build(k1, k2, ipiv);
        if (out_cycles == 0u) return true;
        const size_t off_bytes = laswp_builder.offsets.size() * sizeof(uint32_t);
        const size_t row_bytes = laswp_builder.rows.size() * sizeof(uint32_t);
        if (!scratch.ensure(rt.dev, scratch.buf_laswp_off, off_bytes) ||
            !scratch.ensure(rt.dev, scratch.buf_laswp_rows, row_bytes)) {
            return false;
        }
        std::memcpy(scratch.buf_laswp_off.contents, laswp_builder.offsets.data(), off_bytes);
        std::memcpy(scratch.buf_laswp_rows.contents, laswp_builder.rows.data(), row_bytes);
        return true;
    };

    const auto apply_swaps_sync = [&](int first_col, int first_cnt, int second_col, int second_cnt,
                                      int k1, int k2) -> int {
        const int tot = std::max(0, first_cnt) + std::max(0, second_cnt);
        if (tot <= 0 || k1 >= k2) return 0;
        const uint64_t ts0 = ozaki_mtl_now_ns();
        if (tot >= 512) {
            uint32_t cyc = 0u;
            if (!upload_laswp_cycles(k1, k2, cyc)) return -2;
            if (cyc > 0u) {
                bool ok = false;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                    if (enc) {
                        ok = mxp_encode_laswp_col(enc, pipes, arena.store_prec, A_buf, ld,
                                                  first_col, first_cnt, second_col, second_cnt,
                                                  cyc, scratch.buf_laswp_off, scratch.buf_laswp_rows,
                                                  diag_buf);
                        [enc endEncoding];
                        if (ok) {
                            [cb commit];
                            [cb waitUntilCompleted];
                            ok = (cb.status == MTLCommandBufferStatusCompleted);
                        }
                    }
                }
                tm.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts0);
                return ok ? 0 : -1;
            }
            tm.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts0);
            return 0;
        }
        if (!is_2b) {
            if (first_cnt > 0) mxp_slaswp(first_cnt, A_f32 + static_cast<size_t>(first_col) * ld_sz, ld, k1, k2, ipiv);
            if (second_cnt > 0) mxp_slaswp(second_cnt, A_f32 + static_cast<size_t>(second_col) * ld_sz, ld, k1, k2, ipiv);
        } else {
            if (first_cnt > 0) mxp_slaswp_u16(first_col, first_cnt, A_u16, ld, k1, k2, ipiv, arena.store_prec, diag_f32);
            if (second_cnt > 0) mxp_slaswp_u16(second_col, second_cnt, A_u16, ld, k1, k2, ipiv, arena.store_prec, diag_f32);
        }
        tm.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts0);
        return 0;
    };

    const auto catchup_left_f32 = [&](int col_limit, int piv_target) {
        if (is_2b) return;
        const uint64_t ts0 = ozaki_mtl_now_ns();
        for (auto &seg : deferred_left) {
            if (seg.p1 > col_limit || seg.next_piv >= piv_target) continue;
            mxp_slaswp(seg.p1 - seg.p0, A_f32 + static_cast<size_t>(seg.p0) * ld_sz,
                       ld, seg.next_piv, piv_target, ipiv);
            seg.next_piv = piv_target;
        }
        tm.cpu_swap_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - ts0);
    };

    /* Factor panel [k_pos..N, k_pos..k_pos+jb_p) in FP32 and optionally invert L11 into buf_w[w_slot]. */
    const auto factor_panel_and_w = [&](
        int k_pos, int m_p, int jb_p, bool want_w, int w_slot,
        bool &out_w_ok, float &out_max_w, int &out_w_ld) -> int {
        out_w_ok = false;
        out_max_w = 0.0f;
        out_w_ld = 0;

        const uint64_t tp0 = ozaki_mtl_now_ns();
        float *l11_ptr = nullptr;
        int l11_ld = 0;
        int prc = 0;
        if (!is_2b) {
            float *p0 = A_f32 + static_cast<size_t>(k_pos) + static_cast<size_t>(k_pos) * ld_sz;
            prc = mxp_sgetrf_panel_guarded(m_p, jb_p, p0, ld, ipiv + k_pos);
            l11_ptr = p0;
            l11_ld = ld;
        } else {
            const int lp = ozaki_mtl_round_up_i(m_p, 32);
            const size_t need = static_cast<size_t>(lp) * static_cast<size_t>(jb_p);
            if (panel_f32.size() < need) panel_f32.resize(need);
            uint16_t *u0 = A_u16 + static_cast<size_t>(k_pos) + static_cast<size_t>(k_pos) * ld_sz;
            mxp_panel_unpack_to_f32(m_p, jb_p, u0, ld, panel_f32.data(), lp, arena.store_prec);
            if (diag_f32) {
                for (int j = 0; j < jb_p; ++j) {
                    panel_f32[static_cast<size_t>(j) * static_cast<size_t>(lp) + static_cast<size_t>(j)] =
                        diag_f32[k_pos + j];
                }
            }
            prc = mxp_sgetrf_panel_guarded(m_p, jb_p, panel_f32.data(), lp, ipiv + k_pos);
            l11_ptr = panel_f32.data();
            l11_ld = lp;
            if (prc == 0) {
                if (diag_f32) {
                    for (int j = 0; j < jb_p; ++j) {
                        diag_f32[k_pos + j] =
                            panel_f32[static_cast<size_t>(j) * static_cast<size_t>(lp) + static_cast<size_t>(j)];
                    }
                }
                if (!mxp_panel_pack_from_f32(m_p, jb_p, panel_f32.data(), lp, u0, ld, arena.store_prec)) {
                    tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
                    return 2;
                }
            }
        }
        tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
        if (prc != 0) return 1;
        for (int i = 0; i < jb_p; ++i) ipiv[k_pos + i] += k_pos;

        if (want_w && scratch.buf_w[w_slot]) {
            const uint64_t tt0 = ozaki_mtl_now_ns();
            const int w_ld = ozaki_mtl_round_up_i(jb_p, 32);
            float *w_ptr = static_cast<float *>(scratch.buf_w[w_slot].contents);
            const int wrc = mxp_strtri_lower_guarded(
                jb_p, true, l11_ptr, l11_ld, w_ptr, w_ld, 1e6, out_max_w, trtri_tmp);
            tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
            if (wrc == 0) {
                out_w_ok = true;
                out_w_ld = w_ld;
            }
        }
        return 0;
    };

    bool panel_ready = false;
    bool swaps_pending = false;
    int cur_w_slot = 0;
    bool cur_w_ok = false;
    float cur_max_w = 0.0f;
    int cur_w_ld = 0;

    for (int k = 0; k < N; ) {
        const int jb = mxp_choose_step_nb(user_nb, is_apple10, false, N - k, N, k == 0);
        const int m_panel = N - k;
        const int k_next = k + jb;
        const int m_rem = N - k_next;
        const int n_rem = N - k_next;

        /* Resident 2B small trailing corner: finish exact FP32 corner in 1 shot! */
        if (is_2b && !panel_ready && (m_rem < gpu_min || n_rem < gpu_min)) {
            const int lp = ozaki_mtl_round_up_i(m_panel, 32);
            const size_t need = static_cast<size_t>(lp) * static_cast<size_t>(m_panel);
            if (panel_f32.size() < need) panel_f32.resize(need);
            uint16_t *u0 = A_u16 + static_cast<size_t>(k) + static_cast<size_t>(k) * ld_sz;
            const uint64_t tp0 = ozaki_mtl_now_ns();
            mxp_panel_unpack_to_f32(m_panel, m_panel, u0, ld, panel_f32.data(), lp, arena.store_prec);
            if (diag_f32) {
                for (int j = 0; j < m_panel; ++j) {
                    panel_f32[static_cast<size_t>(j) * static_cast<size_t>(lp) + static_cast<size_t>(j)] =
                        diag_f32[k + j];
                }
            }
            const int prc = mxp_sgetrf_panel_guarded(m_panel, m_panel, panel_f32.data(), lp, ipiv + k);
            tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
            if (prc != 0) return 1;
            for (int i = 0; i < m_panel; ++i) ipiv[k + i] += k;
            if (diag_f32) {
                for (int j = 0; j < m_panel; ++j) {
                    diag_f32[k + j] =
                        panel_f32[static_cast<size_t>(j) * static_cast<size_t>(lp) + static_cast<size_t>(j)];
                }
            }
            if (!mxp_panel_pack_from_f32(m_panel, m_panel, panel_f32.data(), lp, u0, ld, arena.store_prec)) {
                return 2;
            }
            if (k > 0) {
                const int src = apply_swaps_sync(0, k, 0, 0, k, N);
                if (src != 0) return src;
            }
            break;
        }

        if (!panel_ready) {
            const bool want_w0 = use_trtri_opt && m_rem >= gpu_min && n_rem >= gpu_min &&
                                 (jb >= 128 || (is_2b && jb >= 64));
            if (want_w0) {
                const int w_ld0 = ozaki_mtl_round_up_i(jb, 32);
                if (!scratch.ensure(rt.dev, scratch.buf_w[cur_w_slot],
                                                static_cast<size_t>(w_ld0) * static_cast<size_t>(jb) * sizeof(float))) {
                    return -2;
                }
            }
            const int prc = factor_panel_and_w(
                k, m_panel, jb, want_w0, cur_w_slot, cur_w_ok, cur_max_w, cur_w_ld);
            if (prc != 0) return prc;
            swaps_pending = true;
        }
        panel_ready = false;

        if (m_rem <= 0 || n_rem <= 0) {
            if (!deferred_left.empty()) {
                catchup_left_f32(k, k);
                deferred_left.clear();
            }
            if (swaps_pending && k > 0) {
                const int src = apply_swaps_sync(0, k, 0, 0, k, k + jb);
                if (src != 0) return src;
            }
            swaps_pending = false;
            break;
        }

        const int jb_next = mxp_choose_step_nb(user_nb, is_apple10, false, n_rem, N, false);
        const int n_right = n_rem - jb_next;
        const bool use_gpu_right = (m_rem >= gpu_min && n_right >= gpu_min);
        const bool use_gpu_full  = (m_rem >= gpu_min && n_rem >= gpu_min);

        /* ====================================================================
         * ZERO-BUBBLE DUAL-CB SCHEDULE A++ (GPU LASWP + GPU U12 + GPU A_strip
         * in CB #1, IMMEDIATELY followed by GPU U12_right + A_right in CB #2
         * overlapped with CPU next_panel + next_W!)
         * ==================================================================== */
        if (use_gpu_right && n_right > 0 && use_trtri_opt && cur_w_ok) {
            if (!deferred_left.empty()) {
                catchup_left_f32(k, k);
                deferred_left.clear();
            }
            const int m_pad = ozaki_mtl_round_up_i(m_rem, pipes.tile_sn);
            const int k_pad = ozaki_mtl_round_up_i(jb, 32);
            const int jb_pad = ozaki_mtl_round_up_i(jb, pipes.tile_sn);
            const int ns_pad = ozaki_mtl_round_up_i(jb_next, pipes.tile_sm);
            const int nr_pad = ozaki_mtl_round_up_i(n_right, pipes.tile_sm);

            const int next_w_slot = 1 - cur_w_slot;
            const int next_w_ld_req = ozaki_mtl_round_up_i(jb_next, 32);
            const bool want_next_w = use_trtri_opt && (m_rem - jb_next >= gpu_min) &&
                                     (n_right >= gpu_min) && (jb_next >= 128 || (is_2b && jb_next >= 64));
            const bool use_direct_lu = is_2b &&
                                       mxp_parse_bool_env("OZAKI_MXP_DIRECT_READ", false) &&
                                       (jb % 32 == 0) && (k_next + m_pad <= ld);
            const bool use_dual_lu = is_2b &&
                                     mxp_parse_bool_env("OZAKI_MXP_DUAL_U12", true) &&
                                     (jb == jb_pad) && (jb == k_pad);

            if ((!use_direct_lu &&
                 !scratch.ensure(rt.dev, scratch.buf_a,
                                             static_cast<size_t>(m_pad) * static_cast<size_t>(k_pad) * elem_b)) ||
                !scratch.ensure(rt.dev, scratch.buf_b0,
                                            static_cast<size_t>(ns_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                !scratch.ensure(rt.dev, scratch.buf_b1,
                                            static_cast<size_t>(nr_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                (use_dual_lu &&
                 (!scratch.ensure(rt.dev, scratch.buf_u0,
                                              static_cast<size_t>(ns_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                  !scratch.ensure(rt.dev, scratch.buf_u1,
                                              static_cast<size_t>(nr_pad) * static_cast<size_t>(k_pad) * elem_b))) ||
                !scratch.ensure(rt.dev, scratch.buf_wp,
                                            static_cast<size_t>(jb_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                (want_next_w &&
                 !scratch.ensure(rt.dev, scratch.buf_w[next_w_slot],
                                             static_cast<size_t>(next_w_ld_req) * static_cast<size_t>(jb_next) * sizeof(float)))) {
                return -2;
            }

            uint32_t laswp_cyc = 0u;
            if (swaps_pending) {
                if (!upload_laswp_cycles(k, k + jb, laswp_cyc)) return -2;
            }

            int ew = 0;
            float sw = 1.0f;
            if (prec != OZAKI_MXP_PREC_FP32) {
                mxp_compute_pow2_shift(cur_max_w, ew, sw, prec);
            }
            const float alpha_w = static_cast<float>(std::ldexp(1.0, ew));
            if (!std::isfinite(alpha_w)) return is_2b ? 2 : 1;

            /* Reset all 8 scale/bad slots BEFORE committing CB #1 + CB #2! */
            ozaki_mxp_gpu_scale_t *sc_arr =
                static_cast<ozaki_mxp_gpu_scale_t *>(scratch.buf_scales.contents);
            std::memset(sc_arr, 0, 8u * sizeof(ozaki_mxp_gpu_scale_t));

            const size_t sc_l21  = 0u * sizeof(ozaki_mxp_gpu_scale_t);
            const size_t sc_a12s = 1u * sizeof(ozaki_mxp_gpu_scale_t);
            const size_t sc_u12s = 2u * sizeof(ozaki_mxp_gpu_scale_t);
            const size_t sc_a12r = 3u * sizeof(ozaki_mxp_gpu_scale_t);
            const size_t sc_u12r = 4u * sizeof(ozaki_mxp_gpu_scale_t);
            const size_t sc_bad1 = 5u * sizeof(ozaki_mxp_gpu_scale_t);
            const size_t sc_bad2 = 6u * sizeof(ozaki_mxp_gpu_scale_t);
            const int dyn_flag = (prec != OZAKI_MXP_PREC_FP32) ? 1 : 0;
            const int dyn_mask = (prec != OZAKI_MXP_PREC_FP32) ? 3 : 0;

            id<MTLCommandBuffer> cb1 = nil;
            const uint64_t tg1_0 = ozaki_mtl_now_ns();
            @autoreleasepool {
                cb1 = [rt.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc1 = cb1 ? [cb1 computeCommandEncoder] : nil;
                if (!enc1) return -1;
                bool ok1 = true;
                if (swaps_pending && laswp_cyc > 0u) {
                    /* CRITICAL PATH: swap ONLY the tiny jb_next strip in CB #1 so CPU wakes up
                     * 15-20x sooner; left [0, k) + right [k_next+jb_next, N) swap inside CB #2! */
                    ok1 = mxp_encode_laswp_col(enc1, pipes, arena.store_prec, A_buf, ld,
                                               k_next, jb_next, 0, 0,
                                               laswp_cyc, scratch.buf_laswp_off, scratch.buf_laswp_rows,
                                               diag_buf);
                }
                if (ok1) {
                    ok1 = mxp_encode_pack_trans(enc1, pipes, prec, scratch.buf_w[cur_w_slot], cur_w_ld, 0, 0,
                                                jb, jb, jb_pad, k_pad, sw, scratch.buf_wp);
                }
                if (ok1 && is_2b) {
                    if (use_direct_lu && use_dual_lu) {
                        ok1 = mxp_encode_pack_copy_same(enc1, pipes, arena.store_prec, A_buf, ld, k, k_next,
                                                        jb_next, jb, ns_pad, k_pad, scratch.buf_b0) &&
                              mxp_encode_gemm_dual_dispatch(enc1, pipes, arena.store_prec,
                                                            scratch.buf_wp, 0, scratch.buf_b0, 0,
                                                            A_buf, ld, k, k_next, scratch.buf_u0, k_pad,
                                                            jb, jb_next, jb_pad, ns_pad, k_pad,
                                                            alpha_w, swizzle, scratch.buf_scales, sc_bad1) &&
                              mxp_encode_gemm_nn_direct_dispatch(enc1, pipes, arena.store_prec,
                                                                 k_next, k, scratch.buf_u0, 0,
                                                                 A_buf, ld, k_next, k_next, m_rem, jb_next, m_pad, ns_pad, jb,
                                                                 -1.0f, swizzle, scratch.buf_scales, sc_bad1, diag_buf);
                    } else if (use_direct_lu) {
                        ok1 = mxp_encode_pack_copy_same(enc1, pipes, arena.store_prec, A_buf, ld, k, k_next,
                                                        jb_next, jb, ns_pad, k_pad, scratch.buf_b0) &&
                              mxp_encode_gemm_c2_dispatch(enc1, pipes, arena.store_prec,
                                                          scratch.buf_wp, 0, scratch.buf_b0, 0,
                                                          A_buf, ld, k, k_next, jb, jb_next, jb_pad, ns_pad, k_pad,
                                                          alpha_w, 0.0f, swizzle, scratch.buf_scales, sc_bad1, diag_buf) &&
                              mxp_encode_pack_copy_same(enc1, pipes, arena.store_prec, A_buf, ld, k, k_next,
                                                        jb_next, jb, ns_pad, k_pad, scratch.buf_b0) &&
                              mxp_encode_gemm_nn_direct_dispatch(enc1, pipes, arena.store_prec,
                                                                 k_next, k, scratch.buf_b0, 0,
                                                                 A_buf, ld, k_next, k_next, m_rem, jb_next, m_pad, ns_pad, jb,
                                                                 -1.0f, swizzle, scratch.buf_scales, sc_bad1, diag_buf);
                    } else if (use_dual_lu) {
                        /* Default optimal M5 Pro path: packed NT trailing + dual-write U12 (skips pack_copy(U12))! */
                        ok1 = mxp_encode_pack_trans_same(enc1, pipes, arena.store_prec, A_buf, ld, k_next, k,
                                                         m_rem, jb, m_pad, k_pad, scratch.buf_a) &&
                              mxp_encode_pack_copy_same(enc1, pipes, arena.store_prec, A_buf, ld, k, k_next,
                                                        jb_next, jb, ns_pad, k_pad, scratch.buf_b0) &&
                              mxp_encode_gemm_dual_dispatch(enc1, pipes, arena.store_prec,
                                                            scratch.buf_wp, 0, scratch.buf_b0, 0,
                                                            A_buf, ld, k, k_next, scratch.buf_u0, k_pad,
                                                            jb, jb_next, jb_pad, ns_pad, k_pad,
                                                            alpha_w, swizzle, scratch.buf_scales, sc_bad1) &&
                              mxp_encode_gemm_c2_dispatch(enc1, pipes, arena.store_prec,
                                                          scratch.buf_a, 0, scratch.buf_u0, 0,
                                                          A_buf, ld, k_next, k_next, m_rem, jb_next, m_pad, ns_pad, k_pad,
                                                          -1.0f, 1.0f, swizzle, scratch.buf_scales, sc_bad1, diag_buf);
                    } else {
                        ok1 = mxp_encode_pack_trans_same(enc1, pipes, arena.store_prec, A_buf, ld, k_next, k,
                                                         m_rem, jb, m_pad, k_pad, scratch.buf_a) &&
                              mxp_encode_pack_copy_same(enc1, pipes, arena.store_prec, A_buf, ld, k, k_next,
                                                        jb_next, jb, ns_pad, k_pad, scratch.buf_b0) &&
                              mxp_encode_gemm_c2_dispatch(enc1, pipes, arena.store_prec,
                                                          scratch.buf_wp, 0, scratch.buf_b0, 0,
                                                          A_buf, ld, k, k_next, jb, jb_next, jb_pad, ns_pad, k_pad,
                                                          alpha_w, 0.0f, swizzle, scratch.buf_scales, sc_bad1, diag_buf) &&
                              mxp_encode_pack_copy_same(enc1, pipes, arena.store_prec, A_buf, ld, k, k_next,
                                                        jb_next, jb, ns_pad, k_pad, scratch.buf_b0) &&
                              mxp_encode_gemm_c2_dispatch(enc1, pipes, arena.store_prec,
                                                          scratch.buf_a, 0, scratch.buf_b0, 0,
                                                          A_buf, ld, k_next, k_next, m_rem, jb_next, m_pad, ns_pad, k_pad,
                                                          -1.0f, 1.0f, swizzle, scratch.buf_scales, sc_bad1, diag_buf);
                    }
                } else if (ok1) {
                    ok1 = mxp_encode_panel_scale_f32(enc1, pipes, A_buf, ld, k_next, k,
                                                     jb, m_rem, scratch.buf_scales, sc_l21, is_fp8) &&
                          mxp_encode_pack_trans_dyn(enc1, pipes, prec, A_buf, ld, k_next, k,
                                                    m_rem, jb, m_pad, k_pad,
                                                    scratch.buf_scales, sc_l21, scratch.buf_a) &&
                          mxp_encode_panel_scale_f32(enc1, pipes, A_buf, ld, k, k_next,
                                                     jb_next, jb, scratch.buf_scales, sc_a12s, is_fp8) &&
                          mxp_encode_pack_copy_dyn(enc1, pipes, prec, A_buf, ld, k, k_next,
                                                   jb_next, jb, ns_pad, k_pad,
                                                   scratch.buf_scales, sc_a12s, scratch.buf_b0) &&
                          mxp_encode_gemm_dyn_dispatch(enc1, pipes, prec,
                                                       scratch.buf_wp, 0, scratch.buf_b0, 0,
                                                       A_buf, ld, k, k_next, jb, jb_next, jb_pad, ns_pad, k_pad,
                                                       alpha_w, 0.0f, swizzle, dyn_flag,
                                                       scratch.buf_scales, sc_a12s) &&
                          mxp_encode_panel_scale_f32(enc1, pipes, A_buf, ld, k, k_next,
                                                     jb_next, jb, scratch.buf_scales, sc_u12s, is_fp8) &&
                          mxp_encode_pack_copy_dyn(enc1, pipes, prec, A_buf, ld, k, k_next,
                                                   jb_next, jb, ns_pad, k_pad,
                                                   scratch.buf_scales, sc_u12s, scratch.buf_b0) &&
                          mxp_encode_gemm_dyn2_dispatch(enc1, pipes, prec,
                                                        scratch.buf_a, 0, scratch.buf_b0, 0,
                                                        A_buf, ld, k_next, k_next, m_rem, jb_next, m_pad, ns_pad, k_pad,
                                                        -1.0f, 1.0f, swizzle, dyn_mask,
                                                        scratch.buf_scales, sc_l21, sc_u12s);
                }
                [enc1 endEncoding];
                if (!ok1) return -1;
                [cb1 commit];

                /* Commit CB #2 IMMEDIATELY behind CB #1: ZERO inter-CB GPU idle bubble!
                 * Left [0, k) + right [k_next+jb_next, N) LASWP runs overlapped with CPU panel! */
                id<MTLCommandBuffer> cb2 = [rt.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc2 = cb2 ? [cb2 computeCommandEncoder] : nil;
                if (!enc2) {
                    [cb1 waitUntilCompleted];
                    return -1;
                }
                bool ok2 = true;
                if (swaps_pending && laswp_cyc > 0u) {
                    ok2 = mxp_encode_laswp_col(enc2, pipes, arena.store_prec, A_buf, ld,
                                               0, k, k_next + jb_next, n_right,
                                               laswp_cyc, scratch.buf_laswp_off, scratch.buf_laswp_rows,
                                               diag_buf);
                }
                if (ok2 && is_2b) {
                    if (use_direct_lu && use_dual_lu) {
                        ok2 = mxp_encode_pack_copy_same(enc2, pipes, arena.store_prec, A_buf, ld, k, k_next + jb_next,
                                                        n_right, jb, nr_pad, k_pad, scratch.buf_b1) &&
                              mxp_encode_gemm_dual_dispatch(enc2, pipes, arena.store_prec,
                                                            scratch.buf_wp, 0, scratch.buf_b1, 0,
                                                            A_buf, ld, k, k_next + jb_next, scratch.buf_u1, k_pad,
                                                            jb, n_right, jb_pad, nr_pad, k_pad,
                                                            alpha_w, swizzle, scratch.buf_scales, sc_bad2) &&
                              mxp_encode_gemm_nn_direct_dispatch(enc2, pipes, arena.store_prec,
                                                                 k_next, k, scratch.buf_u1, 0,
                                                                 A_buf, ld, k_next, k_next + jb_next, m_rem, n_right, m_pad, nr_pad, jb,
                                                                 -1.0f, swizzle, scratch.buf_scales, sc_bad2, diag_buf);
                    } else if (use_direct_lu) {
                        ok2 = mxp_encode_pack_copy_same(enc2, pipes, arena.store_prec, A_buf, ld, k, k_next + jb_next,
                                                        n_right, jb, nr_pad, k_pad, scratch.buf_b1) &&
                              mxp_encode_gemm_c2_dispatch(enc2, pipes, arena.store_prec,
                                                          scratch.buf_wp, 0, scratch.buf_b1, 0,
                                                          A_buf, ld, k, k_next + jb_next, jb, n_right, jb_pad, nr_pad, k_pad,
                                                          alpha_w, 0.0f, swizzle, scratch.buf_scales, sc_bad2, diag_buf) &&
                              mxp_encode_pack_copy_same(enc2, pipes, arena.store_prec, A_buf, ld, k, k_next + jb_next,
                                                        n_right, jb, nr_pad, k_pad, scratch.buf_b1) &&
                              mxp_encode_gemm_nn_direct_dispatch(enc2, pipes, arena.store_prec,
                                                                 k_next, k, scratch.buf_b1, 0,
                                                                 A_buf, ld, k_next, k_next + jb_next, m_rem, n_right, m_pad, nr_pad, jb,
                                                                 -1.0f, swizzle, scratch.buf_scales, sc_bad2, diag_buf);
                    } else if (use_dual_lu) {
                        ok2 = mxp_encode_pack_copy_same(enc2, pipes, arena.store_prec, A_buf, ld, k, k_next + jb_next,
                                                        n_right, jb, nr_pad, k_pad, scratch.buf_b1) &&
                              mxp_encode_gemm_dual_dispatch(enc2, pipes, arena.store_prec,
                                                            scratch.buf_wp, 0, scratch.buf_b1, 0,
                                                            A_buf, ld, k, k_next + jb_next, scratch.buf_u1, k_pad,
                                                            jb, n_right, jb_pad, nr_pad, k_pad,
                                                            alpha_w, swizzle, scratch.buf_scales, sc_bad2) &&
                              mxp_encode_gemm_c2_dispatch(enc2, pipes, arena.store_prec,
                                                          scratch.buf_a, 0, scratch.buf_u1, 0,
                                                          A_buf, ld, k_next, k_next + jb_next, m_rem, n_right, m_pad, nr_pad, k_pad,
                                                          -1.0f, 1.0f, swizzle, scratch.buf_scales, sc_bad2, diag_buf);
                    } else {
                        ok2 = mxp_encode_pack_copy_same(enc2, pipes, arena.store_prec, A_buf, ld, k, k_next + jb_next,
                                                        n_right, jb, nr_pad, k_pad, scratch.buf_b1) &&
                              mxp_encode_gemm_c2_dispatch(enc2, pipes, arena.store_prec,
                                                          scratch.buf_wp, 0, scratch.buf_b1, 0,
                                                          A_buf, ld, k, k_next + jb_next, jb, n_right, jb_pad, nr_pad, k_pad,
                                                          alpha_w, 0.0f, swizzle, scratch.buf_scales, sc_bad2, diag_buf) &&
                              mxp_encode_pack_copy_same(enc2, pipes, arena.store_prec, A_buf, ld, k, k_next + jb_next,
                                                        n_right, jb, nr_pad, k_pad, scratch.buf_b1) &&
                              mxp_encode_gemm_c2_dispatch(enc2, pipes, arena.store_prec,
                                                          scratch.buf_a, 0, scratch.buf_b1, 0,
                                                          A_buf, ld, k_next, k_next + jb_next, m_rem, n_right, m_pad, nr_pad, k_pad,
                                                          -1.0f, 1.0f, swizzle, scratch.buf_scales, sc_bad2, diag_buf);
                    }
                } else if (ok2) {
                    ok2 = mxp_encode_panel_scale_f32(enc2, pipes, A_buf, ld, k, k_next + jb_next,
                                                     n_right, jb, scratch.buf_scales, sc_a12r, is_fp8) &&
                          mxp_encode_pack_copy_dyn(enc2, pipes, prec, A_buf, ld, k, k_next + jb_next,
                                                   n_right, jb, nr_pad, k_pad,
                                                   scratch.buf_scales, sc_a12r, scratch.buf_b1) &&
                          mxp_encode_gemm_dyn_dispatch(enc2, pipes, prec,
                                                       scratch.buf_wp, 0, scratch.buf_b1, 0,
                                                       A_buf, ld, k, k_next + jb_next, jb, n_right, jb_pad, nr_pad, k_pad,
                                                       alpha_w, 0.0f, swizzle, dyn_flag,
                                                       scratch.buf_scales, sc_a12r) &&
                          mxp_encode_panel_scale_f32(enc2, pipes, A_buf, ld, k, k_next + jb_next,
                                                     n_right, jb, scratch.buf_scales, sc_u12r, is_fp8) &&
                          mxp_encode_pack_copy_dyn(enc2, pipes, prec, A_buf, ld, k, k_next + jb_next,
                                                   n_right, jb, nr_pad, k_pad,
                                                   scratch.buf_scales, sc_u12r, scratch.buf_b1) &&
                          mxp_encode_gemm_dyn2_dispatch(enc2, pipes, prec,
                                                        scratch.buf_a, 0, scratch.buf_b1, 0,
                                                        A_buf, ld, k_next, k_next + jb_next, m_rem, n_right, m_pad, nr_pad, k_pad,
                                                        -1.0f, 1.0f, swizzle, dyn_mask,
                                                        scratch.buf_scales, sc_l21, sc_u12r);
                }
                [enc2 endEncoding];
                if (!ok2) {
                    [cb1 waitUntilCompleted];
                    return -1;
                }
                [cb2 commit];
                async_cb.cb = cb2;
            }

            /* Wait for CB #1 while CB #2 is already streaming on the GPU! */
            [cb1 waitUntilCompleted];
            const uint64_t tg1_1 = ozaki_mtl_now_ns();
            tm.gpu_trailing_ms += mxp_cb_gpu_ms(cb1, ozaki_mtl_ns_to_ms(tg1_1 - tg1_0));
            const bool cb1_ok = (cb1.status == MTLCommandBufferStatusCompleted);
            cb1 = nil;
            if (!cb1_ok) return -1;
            swaps_pending = false;

            if (is_2b) {
                if (sc_arr[5].max_bits != 0u) return 2;
            } else {
                if (sc_arr[0].bad_flag != 0u || sc_arr[1].bad_flag != 0u || sc_arr[2].bad_flag != 0u) {
                    return 1;
                }
            }

            /* Overlap #2: CPU factors next panel [k_next..N, k_next..k_next+jb_next) AND
             * computes next_W = next_L11^{-1} into buf_w[next_w_slot] concurrently with CB #2! */
            const uint64_t tc0 = ozaki_mtl_now_ns();
            bool next_w_ok = false;
            float next_max_w = 0.0f;
            int next_w_ld = 0;
            const int next_prc = factor_panel_and_w(
                k_next, m_rem, jb_next, want_next_w, next_w_slot, next_w_ok, next_max_w, next_w_ld);
            const uint64_t tc1 = ozaki_mtl_now_ns();

            /* Drain CB #2 & record EXACT Metal hardware GPU ms (never inflated by CPU panel!). */
            double cb2_gpu_ms = -1.0;
            const bool cb2_ok = async_cb.wait_ok(&cb2_gpu_ms);
            const uint64_t tg2_1 = ozaki_mtl_now_ns();
            const double wall_cb2_ms = ozaki_mtl_ns_to_ms(tg2_1 - tg1_1);
            tm.gpu_trailing_ms += (cb2_gpu_ms >= 0.0) ? cb2_gpu_ms : wall_cb2_ms;
            const double cpu_ov_ms = ozaki_mtl_ns_to_ms(tc1 - tc0);
            tm.lookahead_overlap_ms += std::min(cpu_ov_ms, (cb2_gpu_ms >= 0.0) ? cb2_gpu_ms : wall_cb2_ms);

            if (!cb2_ok) return -1;
            if (is_2b) {
                if (sc_arr[6].max_bits != 0u) return 2;
            } else {
                if (sc_arr[3].bad_flag != 0u || sc_arr[4].bad_flag != 0u) return 1;
            }
            if (next_prc != 0) return next_prc;

            panel_ready = true;
            swaps_pending = true;
            cur_w_slot = next_w_slot;
            cur_w_ok = next_w_ok;
            cur_max_w = next_max_w;
            cur_w_ld = next_w_ld;
            k += jb;
            continue;
        }

        /* ====================================================================
         * Tail step OR classic fallback (TRTRI=0 or guarded W rejected)
         * ==================================================================== */
        if (is_2b && use_gpu_full && use_trtri_opt && cur_w_ok) {
            /* Single-CB 2B tail step (e.g. n_right < gpu_min): GPU LASWP + U12 + A22! */
            const int m_pad = ozaki_mtl_round_up_i(m_rem, pipes.tile_sn);
            const int n_pad = ozaki_mtl_round_up_i(n_rem, pipes.tile_sm);
            const int k_pad = ozaki_mtl_round_up_i(jb, 32);
            const int jb_pad = ozaki_mtl_round_up_i(jb, pipes.tile_sn);
            if (!scratch.ensure(rt.dev, scratch.buf_a,
                                            static_cast<size_t>(m_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                !scratch.ensure(rt.dev, scratch.buf_b0,
                                            static_cast<size_t>(n_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                !scratch.ensure(rt.dev, scratch.buf_wp,
                                            static_cast<size_t>(jb_pad) * static_cast<size_t>(k_pad) * elem_b)) {
                return -2;
            }
            uint32_t laswp_cyc = 0u;
            if (swaps_pending) {
                if (!upload_laswp_cycles(k, k + jb, laswp_cyc)) return -2;
            }
            int ew = 0; float sw = 1.0f;
            mxp_compute_pow2_shift(cur_max_w, ew, sw);
            const float alpha_w = static_cast<float>(std::ldexp(1.0, ew));
            if (!std::isfinite(alpha_w)) return 2;
            ozaki_mxp_gpu_scale_t *sc_arr =
                static_cast<ozaki_mxp_gpu_scale_t *>(scratch.buf_scales.contents);
            std::memset(sc_arr, 0, 8u * sizeof(ozaki_mxp_gpu_scale_t));
            const size_t sc_bad1 = 5u * sizeof(ozaki_mxp_gpu_scale_t);
            const uint64_t tg0 = ozaki_mtl_now_ns();
            bool ok = false;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                if (enc) {
                    ok = true;
                    if (swaps_pending && laswp_cyc > 0u) {
                        ok = mxp_encode_laswp_col(enc, pipes, arena.store_prec, A_buf, ld,
                                                  0, k, k_next, n_rem,
                                                  laswp_cyc, scratch.buf_laswp_off, scratch.buf_laswp_rows,
                                                  diag_buf);
                    }
                    if (ok) {
                        ok = mxp_encode_pack_trans(enc, pipes, prec, scratch.buf_w[cur_w_slot], cur_w_ld, 0, 0,
                                                   jb, jb, jb_pad, k_pad, sw, scratch.buf_wp) &&
                             mxp_encode_pack_trans_same(enc, pipes, arena.store_prec, A_buf, ld, k_next, k,
                                                        m_rem, jb, m_pad, k_pad, scratch.buf_a) &&
                             mxp_encode_pack_copy_same(enc, pipes, arena.store_prec, A_buf, ld, k, k_next,
                                                       n_rem, jb, n_pad, k_pad, scratch.buf_b0) &&
                             mxp_encode_gemm_c2_dispatch(enc, pipes, arena.store_prec,
                                                         scratch.buf_wp, 0, scratch.buf_b0, 0,
                                                         A_buf, ld, k, k_next, jb, n_rem, jb_pad, n_pad, k_pad,
                                                         alpha_w, 0.0f, swizzle, scratch.buf_scales, sc_bad1, diag_buf) &&
                             mxp_encode_pack_copy_same(enc, pipes, arena.store_prec, A_buf, ld, k, k_next,
                                                       n_rem, jb, n_pad, k_pad, scratch.buf_b0) &&
                             mxp_encode_gemm_c2_dispatch(enc, pipes, arena.store_prec,
                                                         scratch.buf_a, 0, scratch.buf_b0, 0,
                                                         A_buf, ld, k_next, k_next, m_rem, n_rem, m_pad, n_pad, k_pad,
                                                         -1.0f, 1.0f, swizzle, scratch.buf_scales, sc_bad1, diag_buf);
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
            swaps_pending = false;
            if (sc_arr[5].max_bits != 0u) return 2;
            k += jb;
            continue;
        }

        if (is_2b) {
            /* If 2B resident reaches a small non-GPU tail with panel_ready: finish exact FP32
             * step in panel_f32; if mid-matrix cur_w_ok==false, retry Stage 1 cleanly on A_f32! */
            if (m_rem < gpu_min || n_rem < gpu_min) {
                if (swaps_pending) {
                    const int src = apply_swaps_sync(0, k, k_next, n_rem, k, k + jb);
                    if (src != 0) return src;
                    swaps_pending = false;
                }
                const int lp = ozaki_mtl_round_up_i(m_panel, 32);
                const size_t need = static_cast<size_t>(lp) * static_cast<size_t>(m_panel);
                if (panel_f32.size() < need) panel_f32.resize(need);
                uint16_t *u0 = A_u16 + static_cast<size_t>(k) + static_cast<size_t>(k) * ld_sz;
                mxp_panel_unpack_to_f32(m_panel, m_panel, u0, ld, panel_f32.data(), lp, arena.store_prec);
                if (diag_f32) {
                    for (int j = 0; j < m_panel; ++j) {
                        panel_f32[static_cast<size_t>(j) * static_cast<size_t>(lp) + static_cast<size_t>(j)] =
                            diag_f32[k + j];
                    }
                }
                float *pL11 = panel_f32.data();
                float *pL21 = pL11 + jb;
                float *pU12 = pL11 + static_cast<size_t>(jb) * static_cast<size_t>(lp);
                float *pA22 = pU12 + jb;
                if (mxp_strsm_left_lower_unit(jb, n_rem, pL11, lp, pU12, lp) != 0) return 1;
                if (ozaki_cpu_sme_neon_sgemm(
                        OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                        m_rem, n_rem, jb, -1.0f, pL21, lp, pU12, lp, 1.0f, pA22, lp) != 0) {
                    return 1;
                }
                if (diag_f32) {
                    for (int j = 0; j < n_rem; ++j) {
                        diag_f32[k_next + j] =
                            pA22[static_cast<size_t>(j) * static_cast<size_t>(lp) + static_cast<size_t>(j)];
                    }
                }
                if (!mxp_panel_pack_from_f32(m_panel, n_rem, pU12, lp,
                                             u0 + static_cast<size_t>(jb) * ld_sz, ld, arena.store_prec)) {
                    return 2;
                }
                k += jb;
                continue;
            }
            return 2;
        }

        /* ---- Classic A_f32 path (TRTRI=0, ill-conditioned L11, or small A_f32 tail) ---- */
        if (swaps_pending) {
            if (!use_gpu_right || n_right <= 0) {
                if (!deferred_left.empty()) {
                    catchup_left_f32(k, k);
                    deferred_left.clear();
                }
                const int src = apply_swaps_sync(0, k, k_next, n_rem, k, k + jb);
                if (src != 0) return src;
            } else {
                if (deferred_left.empty() && k > 0) {
                    deferred_left.push_back({0, k, k});
                }
                const int src = apply_swaps_sync(k_next, n_rem, 0, 0, k, k + jb);
                if (src != 0) return src;
                deferred_left.push_back({k, k + jb, k + jb});
            }
            swaps_pending = false;
        }

        float *L11 = A_f32 + static_cast<size_t>(k) + static_cast<size_t>(k) * ld_sz;
        float *L21 = A_f32 + static_cast<size_t>(k_next) + static_cast<size_t>(k) * ld_sz;
        float *U12_strip = A_f32 + static_cast<size_t>(k) + static_cast<size_t>(k_next) * ld_sz;
        float *U12_right = A_f32 + static_cast<size_t>(k) + static_cast<size_t>(k_next + jb_next) * ld_sz;
        float *A_strip = A_f32 + static_cast<size_t>(k_next) + static_cast<size_t>(k_next) * ld_sz;

        if (use_gpu_right && n_right > 0) {
            {
                const uint64_t tt0 = ozaki_mtl_now_ns();
                if (mxp_strsm_left_lower_unit(jb, jb_next, L11, ld, U12_strip, ld) != 0) return 1;
                tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
            }
            float max_l21 = 0.0f, max_u_strip = 0.0f;
            if (!mxp_scan_f32_rect(m_rem, jb, L21, ld, max_l21) ||
                !mxp_scan_f32_rect(jb, jb_next, U12_strip, ld, max_u_strip)) {
                return 1;
            }
            int e_l21 = 0, e_us = 0;
            float s_l21 = 1.0f, s_us = 1.0f;
            if (prec != OZAKI_MXP_PREC_FP32) {
                mxp_compute_pow2_shift(max_l21, e_l21, s_l21, prec);
                mxp_compute_pow2_shift(max_u_strip, e_us, s_us, prec);
            }
            const float alpha_strip = -static_cast<float>(std::ldexp(1.0, e_l21 + e_us));
            if (!std::isfinite(alpha_strip)) return 1;

            const int m_pad = ozaki_mtl_round_up_i(m_rem, pipes.tile_sn);
            const int k_pad = ozaki_mtl_round_up_i(jb, 32);
            const int ns_pad = ozaki_mtl_round_up_i(jb_next, pipes.tile_sm);
            const int nr_pad = ozaki_mtl_round_up_i(n_right, pipes.tile_sm);
            if (!scratch.ensure(rt.dev, scratch.buf_a,
                                            static_cast<size_t>(m_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                !scratch.ensure(rt.dev, scratch.buf_b0,
                                            static_cast<size_t>(ns_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                !scratch.ensure(rt.dev, scratch.buf_b1,
                                            static_cast<size_t>(nr_pad) * static_cast<size_t>(k_pad) * elem_b)) {
                return -2;
            }

            int u12_rc = 0;
            uint64_t u12_s = 0, u12_e = 0;
            MxpGroupJoin u12_join;
            if (n_right >= 128) {
                /* Internal SME/NEON TRSM with a 16 KiB leaf, no external BLAS. */
                u12_join.group = dispatch_group_create();
                if (u12_join.group) {
                    int *rc_p = &u12_rc;
                    uint64_t *ts_p = &u12_s;
                    uint64_t *te_p = &u12_e;
                    dispatch_group_async(
                        u12_join.group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                            *ts_p = ozaki_mtl_now_ns();
                            *rc_p = mxp_strsm_left_lower_unit(jb, n_right, L11, ld, U12_right, ld);
                            *te_p = ozaki_mtl_now_ns();
                        });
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
                    bool ok = mxp_encode_pack_trans(
                        enc, pipes, prec, A_buf, ld, k_next, k, m_rem, jb, m_pad, k_pad, s_l21, scratch.buf_a);
                    if (ok && max_l21 > 0.0f && max_u_strip > 0.0f) {
                        ok = mxp_encode_pack_copy(
                                 enc, pipes, prec, A_buf, ld, k, k_next, jb_next, jb, ns_pad, k_pad, s_us, scratch.buf_b0) &&
                             mxp_encode_gemm_dispatch(
                                 enc, pipes, prec, scratch.buf_a, 0, scratch.buf_b0, 0,
                                 A_buf, ld, k_next, k_next, m_rem, jb_next, m_pad, ns_pad, k_pad,
                                 alpha_strip, 1.0f, swizzle);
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
            } else {
                const uint64_t tt0 = ozaki_mtl_now_ns();
                u12_rc = mxp_strsm_left_lower_unit(jb, n_right, L11, ld, U12_right, ld);
                tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
            }
            if (!strip_ok) return -1;
            tm.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tg_s1 - tg_s0);
            if (u12_rc != 0) return 1;

            float max_u_right = 0.0f;
            if (!mxp_scan_f32_rect(jb, n_right, U12_right, ld, max_u_right)) return 1;
            int e_ur = 0; float s_ur = 1.0f;
            if (prec != OZAKI_MXP_PREC_FP32) mxp_compute_pow2_shift(max_u_right, e_ur, s_ur, prec);
            const float alpha_right = -static_cast<float>(std::ldexp(1.0, e_l21 + e_ur));
            if (!std::isfinite(alpha_right)) return 1;

            const uint64_t tg_r0 = ozaki_mtl_now_ns();
            bool async_launched = false;
            if (max_l21 > 0.0f && max_u_right > 0.0f) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                    if (!enc) return -1;
                    const bool ok =
                        mxp_encode_pack_copy(
                            enc, pipes, prec, A_buf, ld, k, k_next + jb_next,
                            n_right, jb, nr_pad, k_pad, s_ur, scratch.buf_b1) &&
                        mxp_encode_gemm_dispatch(
                            enc, pipes, prec, scratch.buf_a, 0, scratch.buf_b1, 0,
                            A_buf, ld, k_next, k_next + jb_next, m_rem, n_right, m_pad, nr_pad, k_pad,
                            alpha_right, 1.0f, swizzle);
                    [enc endEncoding];
                    if (!ok) return -1;
                    [cb commit];
                    async_cb.cb = cb;
                    async_launched = true;
                }
            }
            const uint64_t tc0 = ozaki_mtl_now_ns();
            const int next_prc = mxp_sgetrf_panel_guarded(m_rem, jb_next, A_strip, ld, ipiv + k_next);
            const uint64_t tp_end = ozaki_mtl_now_ns();
            tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(tp_end - tc0);
            if (next_prc == 0) {
                for (int i = 0; i < jb_next; ++i) ipiv[k_next + i] += k_next;
                catchup_left_f32(k_next, k_next + jb_next);
            }
            const uint64_t tc1 = ozaki_mtl_now_ns();
            const bool right_ok = async_cb.wait_ok();
            const uint64_t tg_r1 = ozaki_mtl_now_ns();
            if (async_launched) {
                tm.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tg_r1 - tg_r0);
                const uint64_t ov_s = std::max(tg_r0, tc0);
                const uint64_t ov_e = std::min(tg_r1, tc1);
                if (ov_e > ov_s) tm.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);
            }
            if (!right_ok) return -1;
            if (next_prc != 0) return 1;
            panel_ready = true;
            swaps_pending = true;
            cur_w_ok = false;
        } else {
            {
                const uint64_t tt0 = ozaki_mtl_now_ns();
                if (mxp_strsm_left_lower_unit(jb, n_rem, L11, ld, U12_strip, ld) != 0) return 1;
                tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
            }
            if (use_gpu_full) {
                float max_l21 = 0.0f, max_u12 = 0.0f;
                if (!mxp_scan_f32_rect(m_rem, jb, L21, ld, max_l21) ||
                    !mxp_scan_f32_rect(jb, n_rem, U12_strip, ld, max_u12)) {
                    return 1;
                }
                if (max_l21 > 0.0f && max_u12 > 0.0f) {
                    int e_l = 0, e_u = 0; float s_l = 1.0f, s_u = 1.0f;
                    if (prec != OZAKI_MXP_PREC_FP32) {
                        mxp_compute_pow2_shift(max_l21, e_l, s_l, prec);
                        mxp_compute_pow2_shift(max_u12, e_u, s_u, prec);
                    }
                    const float alpha_eff = -static_cast<float>(std::ldexp(1.0, e_l + e_u));
                    if (!std::isfinite(alpha_eff)) return 1;
                    const int m_pad = ozaki_mtl_round_up_i(m_rem, pipes.tile_sn);
                    const int n_pad = ozaki_mtl_round_up_i(n_rem, pipes.tile_sm);
                    const int k_pad = ozaki_mtl_round_up_i(jb, 32);
                    if (!scratch.ensure(rt.dev, scratch.buf_a,
                                                    static_cast<size_t>(m_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                        !scratch.ensure(rt.dev, scratch.buf_b0,
                                                    static_cast<size_t>(n_pad) * static_cast<size_t>(k_pad) * elem_b)) {
                        return -2;
                    }
                    const uint64_t tg0 = ozaki_mtl_now_ns();
                    bool ok = false;
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                        if (enc) {
                            ok = mxp_encode_pack_trans(enc, pipes, prec, A_buf, ld, k_next, k,
                                                       m_rem, jb, m_pad, k_pad, s_l, scratch.buf_a) &&
                                 mxp_encode_pack_copy(enc, pipes, prec, A_buf, ld, k, k_next,
                                                      n_rem, jb, n_pad, k_pad, s_u, scratch.buf_b0) &&
                                 mxp_encode_gemm_dispatch(enc, pipes, prec, scratch.buf_a, 0, scratch.buf_b0, 0,
                                                          A_buf, ld, k_next, k_next, m_rem, n_rem, m_pad, n_pad, k_pad,
                                                          alpha_eff, 1.0f, swizzle);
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
                if (ozaki_cpu_sme_neon_sgemm(
                        OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                        m_rem, n_rem, jb, -1.0f, L21, ld, U12_strip, ld, 1.0f, A_strip, ld) != 0) {
                    return 1;
                }
                tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
            }
        }
        k += jb;
    }

    catchup_left_f32(N, N);
    return 0;
}

/* Returns: 0=ok, 1=non-SPD/guard rejected (escalate to Stage 2),
 *          2=resident 2B arena overflow/fallback (retry Stage 1 on A_f32),
 *         <0=fatal GPU/memory error. */
static int mxp_stage1_chol_factor(
    const ozaki_metal_zgemm_runtime_t &rt,
    const MxpMetalPipelines &pipes,
    int prec,
    int user_nb,
    int N,
    MxpArena &arena,
    MxpPackScratch &scratch,
    MxpStage1Timings &tm) {
    const bool is_apple10 = (rt.supports_apple10 != 0);
    const int gpu_min = mxp_gpu_min_trailing(N, is_apple10);
    const bool is_2b = (arena.store_prec != MXP_STORE_FP32);
    const bool is_fp8 = (prec == OZAKI_MXP_PREC_FP8);
    const bool use_trtri_chol = mxp_parse_bool_env("OZAKI_MXP_CHOL_TRTRI", is_apple10 || is_2b);
    const size_t elem_b = mxp_prec_elem_bytes(prec);
    const int swizzle = mxp_choose_swizzle(is_apple10);
    const int tile_align = std::max(pipes.tile_sm, pipes.tile_sn);

    const int ld = arena.ld;
    const size_t ld_sz = static_cast<size_t>(ld);
    id<MTLBuffer> A_buf = arena.buf;
    id<MTLBuffer> diag_buf = arena.buf_diag;
    float *A_f32 = arena.f32_ptr();
    uint16_t *A_u16 = arena.u16_ptr();
    float *diag_f32 = arena.diag_f32();

    MxpAsyncCbGuard async_cb;

    if (!scratch.ensure(rt.dev, scratch.buf_scales, 8u * sizeof(ozaki_mxp_gpu_scale_t))) {
        return -2;
    }

    std::vector<float> trtri_tmp;
    std::vector<float> panel_f32;

    const auto factor_diag_and_w = [&](
        int k_pos, int jb_p, bool want_w, int w_slot,
        bool &out_w_ok, float &out_max_w, int &out_w_ld) -> int {
        out_w_ok = false;
        out_max_w = 0.0f;
        out_w_ld = 0;

        const uint64_t tp0 = ozaki_mtl_now_ns();
        float *l11_ptr = nullptr;
        int l11_ld = 0;
        int prc = 0;
        if (!is_2b) {
            float *p0 = A_f32 + static_cast<size_t>(k_pos) + static_cast<size_t>(k_pos) * ld_sz;
            prc = mxp_spotrf_lower_guarded(jb_p, p0, ld);
            l11_ptr = p0;
            l11_ld = ld;
        } else {
            const int lp = ozaki_mtl_round_up_i(jb_p, 32);
            const size_t need = static_cast<size_t>(lp) * static_cast<size_t>(jb_p);
            if (panel_f32.size() < need) panel_f32.resize(need);
            uint16_t *u0 = A_u16 + static_cast<size_t>(k_pos) + static_cast<size_t>(k_pos) * ld_sz;
            mxp_panel_unpack_to_f32(jb_p, jb_p, u0, ld, panel_f32.data(), lp, arena.store_prec, true);
            if (diag_f32) {
                for (int j = 0; j < jb_p; ++j) {
                    panel_f32[static_cast<size_t>(j) * static_cast<size_t>(lp) + static_cast<size_t>(j)] =
                        diag_f32[k_pos + j];
                }
            }
            prc = mxp_spotrf_lower_guarded(jb_p, panel_f32.data(), lp);
            l11_ptr = panel_f32.data();
            l11_ld = lp;
            if (prc == 0) {
                if (diag_f32) {
                    for (int j = 0; j < jb_p; ++j) {
                        diag_f32[k_pos + j] =
                            panel_f32[static_cast<size_t>(j) * static_cast<size_t>(lp) + static_cast<size_t>(j)];
                    }
                }
                if (!mxp_panel_pack_from_f32(jb_p, jb_p, panel_f32.data(), lp, u0, ld, arena.store_prec, true)) {
                    tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
                    return 2;
                }
            }
        }
        tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
        if (prc != 0) return 1;

        if (want_w && scratch.buf_w[w_slot]) {
            const uint64_t tt0 = ozaki_mtl_now_ns();
            const int w_ld = ozaki_mtl_round_up_i(jb_p, 32);
            float *w_ptr = static_cast<float *>(scratch.buf_w[w_slot].contents);
            const int wrc = mxp_strtri_lower_guarded(
                jb_p, false /* non-unit lower! */, l11_ptr, l11_ld, w_ptr, w_ld, 1e6, out_max_w, trtri_tmp);
            tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
            if (wrc == 0) {
                out_w_ok = true;
                out_w_ld = w_ld;
            }
        }
        return 0;
    };

    bool panel_ready = false;
    bool l21_ready = false;
    int cur_w_slot = 0;
    bool cur_w_ok = false;
    float cur_max_w = 0.0f;
    int cur_w_ld = 0;

    for (int k = 0; k < N; ) {
        const int jb = mxp_choose_step_nb(user_nb, is_apple10, true, N - k, N, k == 0);
        const int k_next = k + jb;
        const int m_rem = N - k_next;

        /* Resident 2B small trailing corner: finish exact FP32 Cholesky corner in 1 shot! */
        if (is_2b && !panel_ready && m_rem < gpu_min) {
            const int sz = N - k;
            const int lp = ozaki_mtl_round_up_i(sz, 32);
            const size_t need = static_cast<size_t>(lp) * static_cast<size_t>(sz);
            if (panel_f32.size() < need) panel_f32.resize(need);
            uint16_t *u0 = A_u16 + static_cast<size_t>(k) + static_cast<size_t>(k) * ld_sz;
            const uint64_t tp0 = ozaki_mtl_now_ns();
            mxp_panel_unpack_to_f32(sz, sz, u0, ld, panel_f32.data(), lp, arena.store_prec, true);
            if (diag_f32) {
                for (int j = 0; j < sz; ++j) {
                    panel_f32[static_cast<size_t>(j) * static_cast<size_t>(lp) + static_cast<size_t>(j)] =
                        diag_f32[k + j];
                }
            }
            const int prc = mxp_spotrf_lower_guarded(sz, panel_f32.data(), lp);
            tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
            if (prc != 0) return 1;
            if (diag_f32) {
                for (int j = 0; j < sz; ++j) {
                    diag_f32[k + j] =
                        panel_f32[static_cast<size_t>(j) * static_cast<size_t>(lp) + static_cast<size_t>(j)];
                }
            }
            if (!mxp_panel_pack_from_f32(sz, sz, panel_f32.data(), lp, u0, ld, arena.store_prec, true)) {
                return 2;
            }
            break;
        }

        if (!panel_ready) {
            const bool want_w0 = use_trtri_chol && m_rem >= gpu_min &&
                                 (jb >= 128 || (is_2b && jb >= 64));
            if (want_w0) {
                const int w_ld0 = ozaki_mtl_round_up_i(jb, 32);
                if (!scratch.ensure(rt.dev, scratch.buf_w[cur_w_slot],
                                                static_cast<size_t>(w_ld0) * static_cast<size_t>(jb) * sizeof(float))) {
                    return -2;
                }
            }
            const int prc = factor_diag_and_w(k, jb, want_w0, cur_w_slot, cur_w_ok, cur_max_w, cur_w_ld);
            if (prc != 0) return prc;
            l21_ready = false;
        }
        panel_ready = false;
        if (m_rem <= 0) break;

        if (m_rem < gpu_min) {
            if (is_2b) {
                /* panel_ready was true for A11, solve small m_rem corner in exact FP32! */
                const int sz = jb + m_rem;
                const int lp = ozaki_mtl_round_up_i(sz, 32);
                const size_t need = static_cast<size_t>(lp) * static_cast<size_t>(sz);
                if (panel_f32.size() < need) panel_f32.resize(need);
                uint16_t *u0 = A_u16 + static_cast<size_t>(k) + static_cast<size_t>(k) * ld_sz;
                mxp_panel_unpack_to_f32(sz, sz, u0, ld, panel_f32.data(), lp, arena.store_prec, true);
                if (diag_f32) {
                    for (int j = 0; j < sz; ++j) {
                        panel_f32[static_cast<size_t>(j) * static_cast<size_t>(lp) + static_cast<size_t>(j)] =
                            diag_f32[k + j];
                    }
                }
                float *pA11 = panel_f32.data();
                float *pL21 = pA11 + jb;
                float *pA22 = pL21 + static_cast<size_t>(jb) * static_cast<size_t>(lp);
                if (!l21_ready) {
                    const uint64_t tt0 = ozaki_mtl_now_ns();
                    if (mxp_strsm_right_lower_trans(m_rem, jb, pA11, lp, pL21, lp) != 0) return 1;
                    tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
                }
                const uint64_t tp0 = ozaki_mtl_now_ns();
                if (mxp_ssyrk_lower_cpu(m_rem, jb, pL21, lp, pA22, lp) != 0) return 1;
                if (mxp_spotrf_lower_guarded(m_rem, pA22, lp) != 0) return 1;
                tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
                if (diag_f32) {
                    for (int j = 0; j < m_rem; ++j) {
                        diag_f32[k_next + j] =
                            pA22[static_cast<size_t>(j) * static_cast<size_t>(lp) + static_cast<size_t>(j)];
                    }
                }
                if (!mxp_panel_pack_from_f32(sz, sz, panel_f32.data(), lp, u0, ld, arena.store_prec, true)) {
                    return 2;
                }
                break;
            }
            float *A11 = A_f32 + static_cast<size_t>(k) + static_cast<size_t>(k) * ld_sz;
            float *L21 = A_f32 + static_cast<size_t>(k_next) + static_cast<size_t>(k) * ld_sz;
            float *A22 = A_f32 + static_cast<size_t>(k_next) + static_cast<size_t>(k_next) * ld_sz;
            if (!l21_ready) {
                const uint64_t tt0 = ozaki_mtl_now_ns();
                if (mxp_strsm_right_lower_trans(m_rem, jb, A11, ld, L21, ld) != 0) return 1;
                tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
            }
            const uint64_t tp0 = ozaki_mtl_now_ns();
            if (mxp_ssyrk_lower_cpu(m_rem, jb, L21, ld, A22, ld) != 0) return 1;
            tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tp0);
            k += jb;
            continue;
        }

        const int jb_next = mxp_choose_step_nb(user_nb, is_apple10, true, m_rem, N, false);
        const int r = m_rem - jb_next;
        const bool do_lookahead = (r >= gpu_min && jb_next > 0);
        const int k_pad = ozaki_mtl_round_up_i(jb, 32);

        /* ====================================================================
         * ZERO-BUBBLE DUAL-CB CHOLESKY SCHEDULE A+++ (L21_top/L21_bot Split):
         *   CB #1 (TINY ~0.1ms!): GPU L21_top = A21_top * W^T -> PP SSYRK ONLY!
         *   CB #2 (committed immediately!): GPU L21_bot = A21_bot * W^T -> RP GEMM + RR SSYRK!
         *   CPU Overlap #2: spotrf(next_A11) + strtri(next_W) 100% hidden behind L21_bot+RP+RR!
         * ==================================================================== */
        if (use_trtri_chol && cur_w_ok && !l21_ready) {
            const int k2 = k_next + jb_next;
            const int jb_pad_m = ozaki_mtl_round_up_i(jb, pipes.tile_sm);
            const int m_pad_sn = ozaki_mtl_round_up_i(m_rem, pipes.tile_sn);
            const int p_pad = ozaki_mtl_round_up_i(jb_next, tile_align);
            const int p_pad_sn = ozaki_mtl_round_up_i(jb_next, pipes.tile_sn);
            const int p_pad_sm = ozaki_mtl_round_up_i(jb_next, pipes.tile_sm);
            const int r_pad = do_lookahead ? ozaki_mtl_round_up_i(r, tile_align) : 0;
            const int r_pad_sn = do_lookahead ? ozaki_mtl_round_up_i(r, pipes.tile_sn) : 0;
            const int full_m_pad = ozaki_mtl_round_up_i(m_rem, tile_align);
            const int a_bot_off = std::max(std::max(p_pad, p_pad_sn), p_pad_sm);
            const int r_max_pad = std::max(r_pad, r_pad_sn);
            const int total_rows_pad = do_lookahead
                ? (a_bot_off + r_max_pad)
                : std::max(full_m_pad, m_pad_sn);
            const bool use_direct_chol = is_2b &&
                                         mxp_parse_bool_env("OZAKI_MXP_DIRECT_READ", false) &&
                                         (jb % 32 == 0) &&
                                         (do_lookahead
                                              ? ((k_next + std::max(p_pad, p_pad_sm) <= ld) &&
                                                 (k2 + r_max_pad <= ld))
                                              : (k_next + full_m_pad <= ld));

            const int next_w_slot = 1 - cur_w_slot;
            const int next_w_ld_req = ozaki_mtl_round_up_i(jb_next, 32);
            const bool want_next_w = do_lookahead && use_trtri_chol && (r >= gpu_min) &&
                                     (jb_next >= 128 || (is_2b && jb_next >= 64));

            if (!scratch.ensure(rt.dev, scratch.buf_a,
                                            static_cast<size_t>(total_rows_pad) * static_cast<size_t>(k_pad) * elem_b) ||
                !scratch.ensure(rt.dev, scratch.buf_wp,
                                            static_cast<size_t>(jb_pad_m) * static_cast<size_t>(k_pad) * elem_b) ||
                (want_next_w &&
                 !scratch.ensure(rt.dev, scratch.buf_w[next_w_slot],
                                             static_cast<size_t>(next_w_ld_req) * static_cast<size_t>(jb_next) * sizeof(float)))) {
                return -2;
            }

            int ew = 0;
            float sw = 1.0f;
            if (prec != OZAKI_MXP_PREC_FP32) {
                mxp_compute_pow2_shift(cur_max_w, ew, sw, prec);
            }
            const float alpha_w = static_cast<float>(std::ldexp(1.0, ew));
            if (!std::isfinite(alpha_w)) return is_2b ? 2 : 1;

            ozaki_mxp_gpu_scale_t *sc_arr =
                static_cast<ozaki_mxp_gpu_scale_t *>(scratch.buf_scales.contents);
            std::memset(sc_arr, 0, 8u * sizeof(ozaki_mxp_gpu_scale_t));

            const size_t sc_a21_top = 0u * sizeof(ozaki_mxp_gpu_scale_t);
            const size_t sc_l21_top = 1u * sizeof(ozaki_mxp_gpu_scale_t);
            const size_t sc_a21_bot = 2u * sizeof(ozaki_mxp_gpu_scale_t);
            const size_t sc_l21_bot = 3u * sizeof(ozaki_mxp_gpu_scale_t);
            const size_t sc_bad1    = 5u * sizeof(ozaki_mxp_gpu_scale_t);
            const size_t sc_bad2    = 6u * sizeof(ozaki_mxp_gpu_scale_t);
            const int dyn_flag = (prec != OZAKI_MXP_PREC_FP32) ? 1 : 0;
            const int dyn_mask = (prec != OZAKI_MXP_PREC_FP32) ? 3 : 0;

            if (do_lookahead) {
                const size_t bot_byte_off =
                    static_cast<size_t>(a_bot_off) * static_cast<size_t>(k_pad) * elem_b;
                id<MTLCommandBuffer> cb1 = nil;
                const uint64_t tg1_0 = ozaki_mtl_now_ns();
                @autoreleasepool {
                    cb1 = [rt.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc1 = cb1 ? [cb1 computeCommandEncoder] : nil;
                    if (!enc1) return -1;
                    bool ok1 = mxp_encode_pack_trans(enc1, pipes, prec, scratch.buf_w[cur_w_slot], cur_w_ld, 0, 0,
                                                     jb, jb, jb_pad_m, k_pad, sw, scratch.buf_wp);
                    if (ok1 && is_2b) {
                        if (use_direct_chol) {
                            /* CB #1 TINY CRITICAL PATH: ONLY L21_top (jb_next x jb) + PP SSYRK (Direct-TN)! */
                            ok1 = mxp_encode_pack_trans_same(enc1, pipes, arena.store_prec, A_buf, ld, k_next, k,
                                                             jb_next, jb, p_pad_sn, k_pad, scratch.buf_a, 0) &&
                                  mxp_encode_gemm_c2_dispatch(enc1, pipes, arena.store_prec,
                                                              scratch.buf_a, 0, scratch.buf_wp, 0,
                                                              A_buf, ld, k_next, k, jb_next, jb, p_pad_sn, jb_pad_m, k_pad,
                                                              alpha_w, 0.0f, swizzle, scratch.buf_scales, sc_bad1, diag_buf) &&
                                  mxp_encode_syrk_direct_dispatch(enc1, pipes, arena.store_prec,
                                                                  k_next, k,
                                                                  A_buf, ld, k_next, k_next, jb_next, p_pad, jb,
                                                                  -1.0f, swizzle, scratch.buf_scales, sc_bad1, diag_buf);
                        } else {
                            ok1 = mxp_encode_pack_trans_same(enc1, pipes, arena.store_prec, A_buf, ld, k_next, k,
                                                             jb_next, jb, p_pad_sn, k_pad, scratch.buf_a, 0) &&
                                  mxp_encode_gemm_c2_dispatch(enc1, pipes, arena.store_prec,
                                                              scratch.buf_a, 0, scratch.buf_wp, 0,
                                                              A_buf, ld, k_next, k, jb_next, jb, p_pad_sn, jb_pad_m, k_pad,
                                                              alpha_w, 0.0f, swizzle, scratch.buf_scales, sc_bad1, diag_buf) &&
                                  mxp_encode_pack_trans_same(enc1, pipes, arena.store_prec, A_buf, ld, k_next, k,
                                                             jb_next, jb, a_bot_off, k_pad, scratch.buf_a, 0) &&
                                  mxp_encode_syrk_c2_dispatch(enc1, pipes, arena.store_prec,
                                                              scratch.buf_a, 0,
                                                              A_buf, ld, k_next, k_next, jb_next, p_pad, k_pad,
                                                              -1.0f, 1.0f, swizzle, scratch.buf_scales, sc_bad1, diag_buf);
                        }
                    } else if (ok1) {
                        ok1 = mxp_encode_panel_scale_f32(enc1, pipes, A_buf, ld, k_next, k,
                                                         jb, jb_next, scratch.buf_scales, sc_a21_top, is_fp8) &&
                              mxp_encode_pack_trans_dyn(enc1, pipes, prec, A_buf, ld, k_next, k,
                                                        jb_next, jb, p_pad_sn, k_pad,
                                                        scratch.buf_scales, sc_a21_top, scratch.buf_a, 0) &&
                              mxp_encode_gemm_dyn_dispatch(enc1, pipes, prec,
                                                           scratch.buf_a, 0, scratch.buf_wp, 0,
                                                           A_buf, ld, k_next, k, jb_next, jb, p_pad_sn, jb_pad_m, k_pad,
                                                           alpha_w, 0.0f, swizzle, dyn_flag,
                                                           scratch.buf_scales, sc_a21_top) &&
                              mxp_encode_panel_scale_f32(enc1, pipes, A_buf, ld, k_next, k,
                                                         jb, jb_next, scratch.buf_scales, sc_l21_top, is_fp8) &&
                              mxp_encode_pack_trans_dyn(enc1, pipes, prec, A_buf, ld, k_next, k,
                                                        jb_next, jb, a_bot_off, k_pad,
                                                        scratch.buf_scales, sc_l21_top, scratch.buf_a, 0) &&
                              mxp_encode_syrk_dyn_dispatch(enc1, pipes, prec,
                                                           scratch.buf_a, 0,
                                                           A_buf, ld, k_next, k_next, jb_next, p_pad, k_pad,
                                                           -1.0f, 1.0f, swizzle, dyn_flag,
                                                           scratch.buf_scales, sc_l21_top);
                    }
                    [enc1 endEncoding];
                    if (!ok1) return -1;
                    [cb1 commit];

                    /* Commit CB #2 IMMEDIATELY: L21_bot + RP GEMM + RR lower SSYRK (100% overlapped with CPU)! */
                    id<MTLCommandBuffer> cb2 = [rt.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc2 = cb2 ? [cb2 computeCommandEncoder] : nil;
                    if (!enc2) {
                        [cb1 waitUntilCompleted];
                        return -1;
                    }
                    bool ok2 = false;
                    if (is_2b) {
                        if (use_direct_chol) {
                            /* CB #2 computes L21_bot and reads L21_top & L21_bot directly from A_buf! */
                            ok2 = mxp_encode_pack_trans_same(enc2, pipes, arena.store_prec, A_buf, ld, k2, k,
                                                             r, jb, r_pad_sn, k_pad, scratch.buf_a, 0) &&
                                  mxp_encode_gemm_c2_dispatch(enc2, pipes, arena.store_prec,
                                                              scratch.buf_a, 0, scratch.buf_wp, 0,
                                                              A_buf, ld, k2, k, r, jb, r_pad_sn, jb_pad_m, k_pad,
                                                              alpha_w, 0.0f, swizzle, scratch.buf_scales, sc_bad2, diag_buf) &&
                                  mxp_encode_gemm_tn_direct_dispatch(enc2, pipes, arena.store_prec,
                                                                     k2, k_next, k,
                                                                     A_buf, ld, k2, k_next, r, jb_next, r_pad_sn, p_pad_sm, jb,
                                                                     -1.0f, swizzle, scratch.buf_scales, sc_bad2, diag_buf) &&
                                  mxp_encode_syrk_direct_dispatch(enc2, pipes, arena.store_prec,
                                                                  k2, k,
                                                                  A_buf, ld, k2, k2, r, r_pad, jb,
                                                                  -1.0f, swizzle, scratch.buf_scales, sc_bad2, diag_buf);
                        } else {
                            ok2 = mxp_encode_pack_trans_same(enc2, pipes, arena.store_prec, A_buf, ld, k2, k,
                                                             r, jb, r_pad_sn, k_pad, scratch.buf_a, bot_byte_off) &&
                                  mxp_encode_gemm_c2_dispatch(enc2, pipes, arena.store_prec,
                                                              scratch.buf_a, a_bot_off, scratch.buf_wp, 0,
                                                              A_buf, ld, k2, k, r, jb, r_pad_sn, jb_pad_m, k_pad,
                                                              alpha_w, 0.0f, swizzle, scratch.buf_scales, sc_bad2, diag_buf) &&
                                  mxp_encode_pack_trans_same(enc2, pipes, arena.store_prec, A_buf, ld, k2, k,
                                                             r, jb, r_max_pad, k_pad, scratch.buf_a, bot_byte_off) &&
                                  mxp_encode_gemm_c2_dispatch(enc2, pipes, arena.store_prec,
                                                              scratch.buf_a, a_bot_off, scratch.buf_a, 0,
                                                              A_buf, ld, k2, k_next, r, jb_next, r_pad_sn, p_pad_sm, k_pad,
                                                              -1.0f, 1.0f, swizzle, scratch.buf_scales, sc_bad2, diag_buf) &&
                                  mxp_encode_syrk_c2_dispatch(enc2, pipes, arena.store_prec,
                                                              scratch.buf_a, a_bot_off,
                                                              A_buf, ld, k2, k2, r, r_pad, k_pad,
                                                              -1.0f, 1.0f, swizzle, scratch.buf_scales, sc_bad2, diag_buf);
                        }
                    } else {
                        ok2 = mxp_encode_panel_scale_f32(enc2, pipes, A_buf, ld, k2, k,
                                                         jb, r, scratch.buf_scales, sc_a21_bot, is_fp8) &&
                              mxp_encode_pack_trans_dyn(enc2, pipes, prec, A_buf, ld, k2, k,
                                                        r, jb, r_pad_sn, k_pad,
                                                        scratch.buf_scales, sc_a21_bot, scratch.buf_a, bot_byte_off) &&
                              mxp_encode_gemm_dyn_dispatch(enc2, pipes, prec,
                                                           scratch.buf_a, a_bot_off, scratch.buf_wp, 0,
                                                           A_buf, ld, k2, k, r, jb, r_pad_sn, jb_pad_m, k_pad,
                                                           alpha_w, 0.0f, swizzle, dyn_flag,
                                                           scratch.buf_scales, sc_a21_bot) &&
                              mxp_encode_panel_scale_f32(enc2, pipes, A_buf, ld, k2, k,
                                                         jb, r, scratch.buf_scales, sc_l21_bot, is_fp8) &&
                              mxp_encode_pack_trans_dyn(enc2, pipes, prec, A_buf, ld, k2, k,
                                                        r, jb, r_max_pad, k_pad,
                                                        scratch.buf_scales, sc_l21_bot, scratch.buf_a, bot_byte_off) &&
                              mxp_encode_gemm_dyn2_dispatch(enc2, pipes, prec,
                                                            scratch.buf_a, a_bot_off, scratch.buf_a, 0,
                                                            A_buf, ld, k2, k_next, r, jb_next, r_pad_sn, p_pad_sm, k_pad,
                                                            -1.0f, 1.0f, swizzle, dyn_mask,
                                                            scratch.buf_scales, sc_l21_bot, sc_l21_top) &&
                              mxp_encode_syrk_dyn_dispatch(enc2, pipes, prec,
                                                           scratch.buf_a, a_bot_off,
                                                           A_buf, ld, k2, k2, r, r_pad, k_pad,
                                                           -1.0f, 1.0f, swizzle, dyn_flag,
                                                           scratch.buf_scales, sc_l21_bot);
                    }
                    [enc2 endEncoding];
                    if (!ok2) {
                        [cb1 waitUntilCompleted];
                        return -1;
                    }
                    [cb2 commit];
                    async_cb.cb = cb2;
                }

                [cb1 waitUntilCompleted];
                const uint64_t tg1_1 = ozaki_mtl_now_ns();
                tm.gpu_trailing_ms += mxp_cb_gpu_ms(cb1, ozaki_mtl_ns_to_ms(tg1_1 - tg1_0));
                const bool cb1_ok = (cb1.status == MTLCommandBufferStatusCompleted);
                cb1 = nil;
                if (!cb1_ok) return -1;

                if (is_2b) {
                    if (sc_arr[5].max_bits != 0u) return 2;
                } else {
                    if (sc_arr[0].bad_flag != 0u || sc_arr[1].bad_flag != 0u) return 1;
                }

                /* CPU Overlap #2: spotrf(next_A11) + strtri(next_W) concurrently with L21_bot + RP + RR! */
                const uint64_t tc0 = ozaki_mtl_now_ns();
                bool next_w_ok = false;
                float next_max_w = 0.0f;
                int next_w_ld = 0;
                const int next_rc = factor_diag_and_w(
                    k_next, jb_next, want_next_w, next_w_slot, next_w_ok, next_max_w, next_w_ld);
                const uint64_t tc1 = ozaki_mtl_now_ns();

                double cb2_gpu_ms = -1.0;
                const bool cb2_ok = async_cb.wait_ok(&cb2_gpu_ms);
                const uint64_t tg2_1 = ozaki_mtl_now_ns();
                const double wall_cb2_ms = ozaki_mtl_ns_to_ms(tg2_1 - tg1_1);
                tm.gpu_trailing_ms += (cb2_gpu_ms >= 0.0) ? cb2_gpu_ms : wall_cb2_ms;
                const double cpu_ov_ms = ozaki_mtl_ns_to_ms(tc1 - tc0);
                tm.lookahead_overlap_ms += std::min(cpu_ov_ms, (cb2_gpu_ms >= 0.0) ? cb2_gpu_ms : wall_cb2_ms);

                if (!cb2_ok) return -1;
                if (is_2b) {
                    if (sc_arr[6].max_bits != 0u) return 2;
                } else {
                    if (sc_arr[2].bad_flag != 0u || sc_arr[3].bad_flag != 0u) return 1;
                }
                if (next_rc != 0) return next_rc;

                panel_ready = true;
                l21_ready = false;
                cur_w_slot = next_w_slot;
                cur_w_ok = next_w_ok;
                cur_max_w = next_max_w;
                cur_w_ld = next_w_ld;
                k += jb;
                continue;
            }

            /* Non-lookahead GPU tail step (r < gpu_min): 1 CB for L21 + full lower SSYRK! */
            const uint64_t tg0 = ozaki_mtl_now_ns();
            bool ok = false;
            double tail_gpu_ms = -1.0;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                if (enc) {
                    ok = mxp_encode_pack_trans(enc, pipes, prec, scratch.buf_w[cur_w_slot], cur_w_ld, 0, 0,
                                               jb, jb, jb_pad_m, k_pad, sw, scratch.buf_wp);
                    if (ok && is_2b) {
                        if (use_direct_chol) {
                            ok = mxp_encode_pack_trans_same(enc, pipes, arena.store_prec, A_buf, ld, k_next, k,
                                                            m_rem, jb, m_pad_sn, k_pad, scratch.buf_a, 0) &&
                                 mxp_encode_gemm_c2_dispatch(enc, pipes, arena.store_prec,
                                                             scratch.buf_a, 0, scratch.buf_wp, 0,
                                                             A_buf, ld, k_next, k, m_rem, jb, m_pad_sn, jb_pad_m, k_pad,
                                                             alpha_w, 0.0f, swizzle, scratch.buf_scales, sc_bad1, diag_buf) &&
                                 mxp_encode_syrk_direct_dispatch(enc, pipes, arena.store_prec,
                                                                 k_next, k,
                                                                 A_buf, ld, k_next, k_next, m_rem, full_m_pad, jb,
                                                                 -1.0f, swizzle, scratch.buf_scales, sc_bad1, diag_buf);
                        } else {
                            ok = mxp_encode_pack_trans_same(enc, pipes, arena.store_prec, A_buf, ld, k_next, k,
                                                            m_rem, jb, m_pad_sn, k_pad, scratch.buf_a, 0) &&
                                 mxp_encode_gemm_c2_dispatch(enc, pipes, arena.store_prec,
                                                             scratch.buf_a, 0, scratch.buf_wp, 0,
                                                             A_buf, ld, k_next, k, m_rem, jb, m_pad_sn, jb_pad_m, k_pad,
                                                             alpha_w, 0.0f, swizzle, scratch.buf_scales, sc_bad1, diag_buf) &&
                                 mxp_encode_pack_trans_same(enc, pipes, arena.store_prec, A_buf, ld, k_next, k,
                                                            m_rem, jb, full_m_pad, k_pad, scratch.buf_a, 0) &&
                                 mxp_encode_syrk_c2_dispatch(enc, pipes, arena.store_prec,
                                                             scratch.buf_a, 0,
                                                             A_buf, ld, k_next, k_next, m_rem, full_m_pad, k_pad,
                                                             -1.0f, 1.0f, swizzle, scratch.buf_scales, sc_bad1, diag_buf);
                        }
                    } else if (ok) {
                        ok = mxp_encode_panel_scale_f32(enc, pipes, A_buf, ld, k_next, k,
                                                        jb, m_rem, scratch.buf_scales, sc_a21_top, is_fp8) &&
                             mxp_encode_pack_trans_dyn(enc, pipes, prec, A_buf, ld, k_next, k,
                                                       m_rem, jb, m_pad_sn, k_pad,
                                                       scratch.buf_scales, sc_a21_top, scratch.buf_a, 0) &&
                             mxp_encode_gemm_dyn_dispatch(enc, pipes, prec,
                                                          scratch.buf_a, 0, scratch.buf_wp, 0,
                                                          A_buf, ld, k_next, k, m_rem, jb, m_pad_sn, jb_pad_m, k_pad,
                                                          alpha_w, 0.0f, swizzle, dyn_flag,
                                                          scratch.buf_scales, sc_a21_top) &&
                             mxp_encode_panel_scale_f32(enc, pipes, A_buf, ld, k_next, k,
                                                        jb, m_rem, scratch.buf_scales, sc_l21_top, is_fp8) &&
                             mxp_encode_pack_trans_dyn(enc, pipes, prec, A_buf, ld, k_next, k,
                                                       m_rem, jb, full_m_pad, k_pad,
                                                       scratch.buf_scales, sc_l21_top, scratch.buf_a, 0) &&
                             mxp_encode_syrk_dyn_dispatch(enc, pipes, prec,
                                                          scratch.buf_a, 0,
                                                          A_buf, ld, k_next, k_next, m_rem, full_m_pad, k_pad,
                                                          -1.0f, 1.0f, swizzle, dyn_flag,
                                                          scratch.buf_scales, sc_l21_top);
                    }
                    [enc endEncoding];
                    if (ok) {
                        [cb commit];
                        [cb waitUntilCompleted];
                        ok = (cb.status == MTLCommandBufferStatusCompleted);
                        tail_gpu_ms = mxp_cb_gpu_ms(cb, -1.0);
                    }
                }
            }
            tm.gpu_trailing_ms += (tail_gpu_ms >= 0.0) ? tail_gpu_ms : ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tg0);
            if (!ok) return -1;
            if (is_2b) {
                if (sc_arr[5].max_bits != 0u) return 2;
            } else {
                if (sc_arr[0].bad_flag != 0u || sc_arr[1].bad_flag != 0u) return 1;
            }
            k += jb;
            continue;
        }

        /* ---- Classic CPU-STRSM Fallback (A_f32, or retry A_f32 if 2B rejected W) ---- */
        if (is_2b) return 2;

        float *A11 = A_f32 + static_cast<size_t>(k) + static_cast<size_t>(k) * ld_sz;
        float *L21 = A_f32 + static_cast<size_t>(k_next) + static_cast<size_t>(k) * ld_sz;
        if (!l21_ready) {
            const uint64_t tt0 = ozaki_mtl_now_ns();
            if (mxp_strsm_right_lower_trans(m_rem, jb, A11, ld, L21, ld) != 0) return 1;
            tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
            l21_ready = true;
        }

        float max_l21 = 0.0f;
        if (!mxp_scan_f32_rect(m_rem, jb, L21, ld, max_l21)) return 1;
        if (max_l21 == 0.0f) {
            k += jb;
            continue;
        }
        int e_l = 0;
        float s_l = 1.0f;
        if (prec != OZAKI_MXP_PREC_FP32) {
            mxp_compute_pow2_shift(max_l21, e_l, s_l, prec);
        }
        const float alpha_eff = -static_cast<float>(std::ldexp(1.0, 2 * e_l));
        if (!std::isfinite(alpha_eff)) return 1;

        if (do_lookahead) {
            const int p_pad = ozaki_mtl_round_up_i(jb_next, tile_align);
            const int r_pad = ozaki_mtl_round_up_i(r, tile_align);
            const int r_pad_sn = ozaki_mtl_round_up_i(r, pipes.tile_sn);
            const int p_pad_sm = ozaki_mtl_round_up_i(jb_next, pipes.tile_sm);
            const int total_rows_pad = std::max(std::max(ozaki_mtl_round_up_i(m_rem, tile_align), p_pad), jb_next + r_pad);
            if (!scratch.ensure(rt.dev, scratch.buf_a,
                                            static_cast<size_t>(total_rows_pad) * static_cast<size_t>(k_pad) * elem_b)) {
                return -2;
            }

            const uint64_t tg0 = ozaki_mtl_now_ns();
            bool pr_ok = false;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                if (enc) {
                    bool ok = mxp_encode_pack_trans(enc, pipes, prec, A_buf, ld, k_next, k,
                                                    m_rem, jb, total_rows_pad, k_pad, s_l, scratch.buf_a) &&
                              mxp_encode_syrk_dispatch(enc, pipes, prec, scratch.buf_a, 0,
                                                       A_buf, ld, k_next, k_next, jb_next, p_pad, k_pad,
                                                       alpha_eff, 1.0f, swizzle) &&
                              mxp_encode_gemm_dispatch(enc, pipes, prec, scratch.buf_a, jb_next, scratch.buf_a, 0,
                                                       A_buf, ld, k_next + jb_next, k_next, r, jb_next, r_pad_sn, p_pad_sm, k_pad,
                                                       alpha_eff, 1.0f, swizzle);
                    [enc endEncoding];
                    if (ok) {
                        [cb commit];
                        [cb waitUntilCompleted];
                        pr_ok = (cb.status == MTLCommandBufferStatusCompleted);
                    }
                }
            }
            tm.gpu_trailing_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tg0);
            if (!pr_ok) return -1;

            const uint64_t tgr0 = ozaki_mtl_now_ns();
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                if (!enc) return -1;
                const bool ok = mxp_encode_syrk_dispatch(
                    enc, pipes, prec, scratch.buf_a, jb_next,
                    A_buf, ld, k_next + jb_next, k_next + jb_next, r, r_pad, k_pad,
                    alpha_eff, 1.0f, swizzle);
                [enc endEncoding];
                if (!ok) return -1;
                [cb commit];
                async_cb.cb = cb;
            }

            const uint64_t tc0 = ozaki_mtl_now_ns();
            float *next_A11 = A_f32 + static_cast<size_t>(k_next) + static_cast<size_t>(k_next) * ld_sz;
            float *next_L21 = A_f32 + static_cast<size_t>(k_next + jb_next) + static_cast<size_t>(k_next) * ld_sz;
            int next_rc = mxp_spotrf_lower_guarded(jb_next, next_A11, ld);
            const uint64_t tp_end = ozaki_mtl_now_ns();
            tm.cpu_panel_ms += ozaki_mtl_ns_to_ms(tp_end - tc0);
            if (next_rc == 0 && r > 0) {
                const uint64_t tt0 = ozaki_mtl_now_ns();
                next_rc = mxp_strsm_right_lower_trans(r, jb_next, next_A11, ld, next_L21, ld);
                tm.cpu_trsm_ms += ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tt0);
            }
            const uint64_t tc1 = ozaki_mtl_now_ns();

            const bool rr_ok = async_cb.wait_ok();
            const uint64_t tgr1 = ozaki_mtl_now_ns();
            tm.gpu_trailing_ms += ozaki_mtl_ns_to_ms(tgr1 - tgr0);
            const uint64_t ov_s = std::max(tgr0, tc0);
            const uint64_t ov_e = std::min(tgr1, tc1);
            if (ov_e > ov_s) tm.lookahead_overlap_ms += ozaki_mtl_ns_to_ms(ov_e - ov_s);

            if (!rr_ok) return -1;
            if (next_rc != 0) return 1;
            panel_ready = true;
            l21_ready = true;
            cur_w_ok = false;
        } else {
            const int m_pad = ozaki_mtl_round_up_i(m_rem, tile_align);
            if (!scratch.ensure(rt.dev, scratch.buf_a,
                                            static_cast<size_t>(m_pad) * static_cast<size_t>(k_pad) * elem_b)) {
                return -2;
            }
            const uint64_t tg0 = ozaki_mtl_now_ns();
            bool ok = false;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                if (enc) {
                    ok = mxp_encode_pack_trans(enc, pipes, prec, A_buf, ld, k_next, k,
                                               m_rem, jb, m_pad, k_pad, s_l, scratch.buf_a) &&
                         mxp_encode_syrk_dispatch(enc, pipes, prec, scratch.buf_a, 0,
                                                  A_buf, ld, k_next, k_next, m_rem, m_pad, k_pad,
                                                  alpha_eff, 1.0f, swizzle);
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
        k += jb;
    }
    return 0;
}

/* ============================================================================
 * 7. Fast Cluster-Weighted Triangular Solves (FP32 / Resident FP16 / Resident BF16)
 *    & True-FP64 Matvecs
 * ============================================================================ */

static inline int mxp_choose_solve_block(int N) {
    const int env_b = mxp_parse_pos_env_int("OZAKI_MXP_SOLVE_BLK", 32, 512);
    if (env_b > 0) return env_b;
    (void)N;
    return 72;
}

static inline int mxp_choose_solve_chunk(void) {
    const int env_c = mxp_parse_pos_env_int("OZAKI_MXP_SOLVE_CHUNK", 1, 16);
    if (env_c > 0) return env_c;
    return 4;
}

static inline void mxp_align_range(
    int start, int end, int tid, int nthreads, int align, int &out_r0, int &out_r1) {
    mxp_weighted_range(start, end, tid, nthreads, align, 0, 100, out_r0, out_r1);
}

/* ---- Templated Pure-NEON Triangular Solve Kernels (FP32 / FP16 / BF16 -> FP32) ---- */
static inline float mxp_load_elem_f32(const void *base, size_t idx, MxpStorePrec sp) {
    if (sp == MXP_STORE_FP32) return static_cast<const float *>(base)[idx];
    const uint16_t b = static_cast<const uint16_t *>(base)[idx];
    return (sp == MXP_STORE_FP16) ? mxp_f16_bits_to_f32(b) : mxp_bf16_bits_to_f32(b);
}

static void mxp_arena_gemv_sub_range(
    int r0, int r1, int c_start, int c_end,
    const void *A_mem, size_t ld, MxpStorePrec sp, const float *x, float *y) {
    if (r0 >= r1 || c_start >= c_end) return;
    if (sp == MXP_STORE_FP32) {
        const float *A_f32 = static_cast<const float *>(A_mem);
        int c = c_start;
        for (; c + 3 < c_end; c += 4) {
            const float x0 = x[c + 0], x1 = x[c + 1], x2 = x[c + 2], x3 = x[c + 3];
            const float *a0 = A_f32 + static_cast<size_t>(c + 0) * ld;
            const float *a1 = a0 + ld, *a2 = a1 + ld, *a3 = a2 + ld;
            int r = r0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vx0 = vdupq_n_f32(x0), vx1 = vdupq_n_f32(x1);
            const float32x4_t vx2 = vdupq_n_f32(x2), vx3 = vdupq_n_f32(x3);
            for (; r + 15 < r1; r += 16) {
                float32x4_t y0 = vld1q_f32(y + r + 0), y1 = vld1q_f32(y + r + 4);
                float32x4_t y2 = vld1q_f32(y + r + 8), y3 = vld1q_f32(y + r + 12);
                y0 = vfmsq_f32(y0, vld1q_f32(a0 + r + 0),  vx0);
                y1 = vfmsq_f32(y1, vld1q_f32(a0 + r + 4),  vx0);
                y2 = vfmsq_f32(y2, vld1q_f32(a0 + r + 8),  vx0);
                y3 = vfmsq_f32(y3, vld1q_f32(a0 + r + 12), vx0);
                y0 = vfmsq_f32(y0, vld1q_f32(a1 + r + 0),  vx1);
                y1 = vfmsq_f32(y1, vld1q_f32(a1 + r + 4),  vx1);
                y2 = vfmsq_f32(y2, vld1q_f32(a1 + r + 8),  vx1);
                y3 = vfmsq_f32(y3, vld1q_f32(a1 + r + 12), vx1);
                y0 = vfmsq_f32(y0, vld1q_f32(a2 + r + 0),  vx2);
                y1 = vfmsq_f32(y1, vld1q_f32(a2 + r + 4),  vx2);
                y2 = vfmsq_f32(y2, vld1q_f32(a2 + r + 8),  vx2);
                y3 = vfmsq_f32(y3, vld1q_f32(a2 + r + 12), vx2);
                y0 = vfmsq_f32(y0, vld1q_f32(a3 + r + 0),  vx3);
                y1 = vfmsq_f32(y1, vld1q_f32(a3 + r + 4),  vx3);
                y2 = vfmsq_f32(y2, vld1q_f32(a3 + r + 8),  vx3);
                y3 = vfmsq_f32(y3, vld1q_f32(a3 + r + 12), vx3);
                vst1q_f32(y + r + 0, y0); vst1q_f32(y + r + 4, y1);
                vst1q_f32(y + r + 8, y2); vst1q_f32(y + r + 12, y3);
            }
            for (; r + 3 < r1; r += 4) {
                float32x4_t y0 = vld1q_f32(y + r);
                y0 = vfmsq_f32(y0, vld1q_f32(a0 + r), vx0);
                y0 = vfmsq_f32(y0, vld1q_f32(a1 + r), vx1);
                y0 = vfmsq_f32(y0, vld1q_f32(a2 + r), vx2);
                y0 = vfmsq_f32(y0, vld1q_f32(a3 + r), vx3);
                vst1q_f32(y + r, y0);
            }
#endif
            for (; r < r1; ++r) y[r] = y[r] - a0[r] * x0 - a1[r] * x1 - a2[r] * x2 - a3[r] * x3;
        }
        for (; c + 1 < c_end; c += 2) {
            const float x0 = x[c + 0], x1 = x[c + 1];
            const float *a0 = A_f32 + static_cast<size_t>(c + 0) * ld;
            const float *a1 = a0 + ld;
            int r = r0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vx0 = vdupq_n_f32(x0), vx1 = vdupq_n_f32(x1);
            for (; r + 7 < r1; r += 8) {
                float32x4_t y0 = vld1q_f32(y + r + 0), y1 = vld1q_f32(y + r + 4);
                y0 = vfmsq_f32(y0, vld1q_f32(a0 + r + 0), vx0);
                y1 = vfmsq_f32(y1, vld1q_f32(a0 + r + 4), vx0);
                y0 = vfmsq_f32(y0, vld1q_f32(a1 + r + 0), vx1);
                y1 = vfmsq_f32(y1, vld1q_f32(a1 + r + 4), vx1);
                vst1q_f32(y + r + 0, y0); vst1q_f32(y + r + 4, y1);
            }
            for (; r + 3 < r1; r += 4) {
                float32x4_t y0 = vld1q_f32(y + r);
                y0 = vfmsq_f32(y0, vld1q_f32(a0 + r), vx0);
                y0 = vfmsq_f32(y0, vld1q_f32(a1 + r), vx1);
                vst1q_f32(y + r, y0);
            }
#endif
            for (; r < r1; ++r) y[r] = y[r] - a0[r] * x0 - a1[r] * x1;
        }
        for (; c < c_end; ++c) {
            const float xc = x[c];
            if (xc == 0.0f) continue;
            const float *ac = A_f32 + static_cast<size_t>(c) * ld;
            int r = r0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vx = vdupq_n_f32(xc);
            for (; r + 7 < r1; r += 8) {
                vst1q_f32(y + r,     vfmsq_f32(vld1q_f32(y + r),     vld1q_f32(ac + r),     vx));
                vst1q_f32(y + r + 4, vfmsq_f32(vld1q_f32(y + r + 4), vld1q_f32(ac + r + 4), vx));
            }
            for (; r + 3 < r1; r += 4) {
                vst1q_f32(y + r, vfmsq_f32(vld1q_f32(y + r), vld1q_f32(ac + r), vx));
            }
#endif
            for (; r < r1; ++r) y[r] -= ac[r] * xc;
        }
        return;
    }

    const uint16_t *A_u16 = static_cast<const uint16_t *>(A_mem);
    if (sp == MXP_STORE_FP16) {
        int c = c_start;
        for (; c + 3 < c_end; c += 4) {
            const float x0 = x[c + 0], x1 = x[c + 1], x2 = x[c + 2], x3 = x[c + 3];
            const uint16_t *a0 = A_u16 + static_cast<size_t>(c + 0) * ld;
            const uint16_t *a1 = a0 + ld, *a2 = a1 + ld, *a3 = a2 + ld;
            int r = r0;
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const float32x4_t vx0 = vdupq_n_f32(x0), vx1 = vdupq_n_f32(x1);
            const float32x4_t vx2 = vdupq_n_f32(x2), vx3 = vdupq_n_f32(x3);
            for (; r + 15 < r1; r += 16) {
                const float16x8_t h0a = vreinterpretq_f16_u16(vld1q_u16(a0 + r + 0));
                const float16x8_t h0b = vreinterpretq_f16_u16(vld1q_u16(a0 + r + 8));
                const float16x8_t h1a = vreinterpretq_f16_u16(vld1q_u16(a1 + r + 0));
                const float16x8_t h1b = vreinterpretq_f16_u16(vld1q_u16(a1 + r + 8));
                const float16x8_t h2a = vreinterpretq_f16_u16(vld1q_u16(a2 + r + 0));
                const float16x8_t h2b = vreinterpretq_f16_u16(vld1q_u16(a2 + r + 8));
                const float16x8_t h3a = vreinterpretq_f16_u16(vld1q_u16(a3 + r + 0));
                const float16x8_t h3b = vreinterpretq_f16_u16(vld1q_u16(a3 + r + 8));
                float32x4_t y0 = vld1q_f32(y + r + 0), y1 = vld1q_f32(y + r + 4);
                float32x4_t y2 = vld1q_f32(y + r + 8), y3 = vld1q_f32(y + r + 12);
                y0 = vfmsq_f32(y0, vcvt_f32_f16(vget_low_f16(h0a)),  vx0);
                y1 = vfmsq_f32(y1, vcvt_f32_f16(vget_high_f16(h0a)), vx0);
                y2 = vfmsq_f32(y2, vcvt_f32_f16(vget_low_f16(h0b)),  vx0);
                y3 = vfmsq_f32(y3, vcvt_f32_f16(vget_high_f16(h0b)), vx0);
                y0 = vfmsq_f32(y0, vcvt_f32_f16(vget_low_f16(h1a)),  vx1);
                y1 = vfmsq_f32(y1, vcvt_f32_f16(vget_high_f16(h1a)), vx1);
                y2 = vfmsq_f32(y2, vcvt_f32_f16(vget_low_f16(h1b)),  vx1);
                y3 = vfmsq_f32(y3, vcvt_f32_f16(vget_high_f16(h1b)), vx1);
                y0 = vfmsq_f32(y0, vcvt_f32_f16(vget_low_f16(h2a)),  vx2);
                y1 = vfmsq_f32(y1, vcvt_f32_f16(vget_high_f16(h2a)), vx2);
                y2 = vfmsq_f32(y2, vcvt_f32_f16(vget_low_f16(h2b)),  vx2);
                y3 = vfmsq_f32(y3, vcvt_f32_f16(vget_high_f16(h2b)), vx2);
                y0 = vfmsq_f32(y0, vcvt_f32_f16(vget_low_f16(h3a)),  vx3);
                y1 = vfmsq_f32(y1, vcvt_f32_f16(vget_high_f16(h3a)), vx3);
                y2 = vfmsq_f32(y2, vcvt_f32_f16(vget_low_f16(h3b)),  vx3);
                y3 = vfmsq_f32(y3, vcvt_f32_f16(vget_high_f16(h3b)), vx3);
                vst1q_f32(y + r + 0, y0); vst1q_f32(y + r + 4, y1);
                vst1q_f32(y + r + 8, y2); vst1q_f32(y + r + 12, y3);
            }
            for (; r + 7 < r1; r += 8) {
                const float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(a0 + r));
                const float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(a1 + r));
                const float16x8_t h2 = vreinterpretq_f16_u16(vld1q_u16(a2 + r));
                const float16x8_t h3 = vreinterpretq_f16_u16(vld1q_u16(a3 + r));
                float32x4_t y0 = vld1q_f32(y + r + 0), y1 = vld1q_f32(y + r + 4);
                y0 = vfmsq_f32(y0, vcvt_f32_f16(vget_low_f16(h0)),  vx0);
                y1 = vfmsq_f32(y1, vcvt_f32_f16(vget_high_f16(h0)), vx0);
                y0 = vfmsq_f32(y0, vcvt_f32_f16(vget_low_f16(h1)),  vx1);
                y1 = vfmsq_f32(y1, vcvt_f32_f16(vget_high_f16(h1)), vx1);
                y0 = vfmsq_f32(y0, vcvt_f32_f16(vget_low_f16(h2)),  vx2);
                y1 = vfmsq_f32(y1, vcvt_f32_f16(vget_high_f16(h2)), vx2);
                y0 = vfmsq_f32(y0, vcvt_f32_f16(vget_low_f16(h3)),  vx3);
                y1 = vfmsq_f32(y1, vcvt_f32_f16(vget_high_f16(h3)), vx3);
                vst1q_f32(y + r + 0, y0); vst1q_f32(y + r + 4, y1);
            }
#endif
            for (; r < r1; ++r) {
                y[r] = y[r] - mxp_f16_bits_to_f32(a0[r]) * x0 - mxp_f16_bits_to_f32(a1[r]) * x1
                            - mxp_f16_bits_to_f32(a2[r]) * x2 - mxp_f16_bits_to_f32(a3[r]) * x3;
            }
        }
        for (; c + 1 < c_end; c += 2) {
            const float x0 = x[c + 0], x1 = x[c + 1];
            const uint16_t *a0 = A_u16 + static_cast<size_t>(c + 0) * ld;
            const uint16_t *a1 = a0 + ld;
            int r = r0;
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const float32x4_t vx0 = vdupq_n_f32(x0), vx1 = vdupq_n_f32(x1);
            for (; r + 7 < r1; r += 8) {
                const float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(a0 + r));
                const float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(a1 + r));
                float32x4_t y0 = vld1q_f32(y + r + 0), y1 = vld1q_f32(y + r + 4);
                y0 = vfmsq_f32(y0, vcvt_f32_f16(vget_low_f16(h0)),  vx0);
                y1 = vfmsq_f32(y1, vcvt_f32_f16(vget_high_f16(h0)), vx0);
                y0 = vfmsq_f32(y0, vcvt_f32_f16(vget_low_f16(h1)),  vx1);
                y1 = vfmsq_f32(y1, vcvt_f32_f16(vget_high_f16(h1)), vx1);
                vst1q_f32(y + r + 0, y0); vst1q_f32(y + r + 4, y1);
            }
#endif
            for (; r < r1; ++r) {
                y[r] = y[r] - mxp_f16_bits_to_f32(a0[r]) * x0 - mxp_f16_bits_to_f32(a1[r]) * x1;
            }
        }
        for (; c < c_end; ++c) {
            const float xc = x[c];
            if (xc == 0.0f) continue;
            const uint16_t *ac = A_u16 + static_cast<size_t>(c) * ld;
            int r = r0;
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const float32x4_t vx = vdupq_n_f32(xc);
            for (; r + 7 < r1; r += 8) {
                const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(ac + r));
                vst1q_f32(y + r + 0, vfmsq_f32(vld1q_f32(y + r + 0), vcvt_f32_f16(vget_low_f16(h)),  vx));
                vst1q_f32(y + r + 4, vfmsq_f32(vld1q_f32(y + r + 4), vcvt_f32_f16(vget_high_f16(h)), vx));
            }
#endif
            for (; r < r1; ++r) y[r] -= mxp_f16_bits_to_f32(ac[r]) * xc;
        }
    } else {
        int c = c_start;
        for (; c + 3 < c_end; c += 4) {
            const float x0 = x[c + 0], x1 = x[c + 1], x2 = x[c + 2], x3 = x[c + 3];
            const uint16_t *a0 = A_u16 + static_cast<size_t>(c + 0) * ld;
            const uint16_t *a1 = a0 + ld, *a2 = a1 + ld, *a3 = a2 + ld;
            int r = r0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vx0 = vdupq_n_f32(x0), vx1 = vdupq_n_f32(x1);
            const float32x4_t vx2 = vdupq_n_f32(x2), vx3 = vdupq_n_f32(x3);
            for (; r + 15 < r1; r += 16) {
                const uint16x8_t u0a = vld1q_u16(a0 + r + 0), u0b = vld1q_u16(a0 + r + 8);
                const uint16x8_t u1a = vld1q_u16(a1 + r + 0), u1b = vld1q_u16(a1 + r + 8);
                const uint16x8_t u2a = vld1q_u16(a2 + r + 0), u2b = vld1q_u16(a2 + r + 8);
                const uint16x8_t u3a = vld1q_u16(a3 + r + 0), u3b = vld1q_u16(a3 + r + 8);
                float32x4_t y0 = vld1q_f32(y + r + 0), y1 = vld1q_f32(y + r + 4);
                float32x4_t y2 = vld1q_f32(y + r + 8), y3 = vld1q_f32(y + r + 12);
                y0 = vfmsq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0a), 16)),  vx0);
                y1 = vfmsq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u0a, 16)),           vx0);
                y2 = vfmsq_f32(y2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0b), 16)),  vx0);
                y3 = vfmsq_f32(y3, vreinterpretq_f32_u32(vshll_high_n_u16(u0b, 16)),           vx0);
                y0 = vfmsq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1a), 16)),  vx1);
                y1 = vfmsq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u1a, 16)),           vx1);
                y2 = vfmsq_f32(y2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1b), 16)),  vx1);
                y3 = vfmsq_f32(y3, vreinterpretq_f32_u32(vshll_high_n_u16(u1b, 16)),           vx1);
                y0 = vfmsq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u2a), 16)),  vx2);
                y1 = vfmsq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u2a, 16)),           vx2);
                y2 = vfmsq_f32(y2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u2b), 16)),  vx2);
                y3 = vfmsq_f32(y3, vreinterpretq_f32_u32(vshll_high_n_u16(u2b, 16)),           vx2);
                y0 = vfmsq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u3a), 16)),  vx3);
                y1 = vfmsq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u3a, 16)),           vx3);
                y2 = vfmsq_f32(y2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u3b), 16)),  vx3);
                y3 = vfmsq_f32(y3, vreinterpretq_f32_u32(vshll_high_n_u16(u3b, 16)),           vx3);
                vst1q_f32(y + r + 0, y0); vst1q_f32(y + r + 4, y1);
                vst1q_f32(y + r + 8, y2); vst1q_f32(y + r + 12, y3);
            }
            for (; r + 7 < r1; r += 8) {
                const uint16x8_t u0 = vld1q_u16(a0 + r), u1 = vld1q_u16(a1 + r);
                const uint16x8_t u2 = vld1q_u16(a2 + r), u3 = vld1q_u16(a3 + r);
                float32x4_t y0 = vld1q_f32(y + r + 0), y1 = vld1q_f32(y + r + 4);
                y0 = vfmsq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0), 16)), vx0);
                y1 = vfmsq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u0, 16)),          vx0);
                y0 = vfmsq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1), 16)), vx1);
                y1 = vfmsq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u1, 16)),          vx1);
                y0 = vfmsq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u2), 16)), vx2);
                y1 = vfmsq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u2, 16)),          vx2);
                y0 = vfmsq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u3), 16)), vx3);
                y1 = vfmsq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u3, 16)),          vx3);
                vst1q_f32(y + r + 0, y0); vst1q_f32(y + r + 4, y1);
            }
#endif
            for (; r < r1; ++r) {
                y[r] = y[r] - mxp_bf16_bits_to_f32(a0[r]) * x0 - mxp_bf16_bits_to_f32(a1[r]) * x1
                            - mxp_bf16_bits_to_f32(a2[r]) * x2 - mxp_bf16_bits_to_f32(a3[r]) * x3;
            }
        }
        for (; c + 1 < c_end; c += 2) {
            const float x0 = x[c + 0], x1 = x[c + 1];
            const uint16_t *a0 = A_u16 + static_cast<size_t>(c + 0) * ld;
            const uint16_t *a1 = a0 + ld;
            int r = r0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vx0 = vdupq_n_f32(x0), vx1 = vdupq_n_f32(x1);
            for (; r + 7 < r1; r += 8) {
                const uint16x8_t u0 = vld1q_u16(a0 + r), u1 = vld1q_u16(a1 + r);
                float32x4_t y0 = vld1q_f32(y + r + 0), y1 = vld1q_f32(y + r + 4);
                y0 = vfmsq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0), 16)), vx0);
                y1 = vfmsq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u0, 16)),          vx0);
                y0 = vfmsq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1), 16)), vx1);
                y1 = vfmsq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u1, 16)),          vx1);
                vst1q_f32(y + r + 0, y0); vst1q_f32(y + r + 4, y1);
            }
#endif
            for (; r < r1; ++r) {
                y[r] = y[r] - mxp_bf16_bits_to_f32(a0[r]) * x0 - mxp_bf16_bits_to_f32(a1[r]) * x1;
            }
        }
        for (; c < c_end; ++c) {
            const float xc = x[c];
            if (xc == 0.0f) continue;
            const uint16_t *ac = A_u16 + static_cast<size_t>(c) * ld;
            int r = r0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vx = vdupq_n_f32(xc);
            for (; r + 7 < r1; r += 8) {
                const uint16x8_t u = vld1q_u16(ac + r);
                vst1q_f32(y + r + 0, vfmsq_f32(vld1q_f32(y + r + 0), vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16)), vx));
                vst1q_f32(y + r + 4, vfmsq_f32(vld1q_f32(y + r + 4), vreinterpretq_f32_u32(vshll_high_n_u16(u, 16)),          vx));
            }
#endif
            for (; r < r1; ++r) y[r] -= mxp_bf16_bits_to_f32(ac[r]) * xc;
        }
    }
}

/* L1D-tiled (rb += 2048 -> 8 KB acc hot in L1D) 4-col fused r+=16 NEON accumulator:
 * 1 load + 1 store of acc per 4 columns cuts L1D/L2 RMW traffic by 4x! */
static void mxp_arena_gemv_add_range(
    int r0, int r1, int c_start, int c_end,
    const void *A_mem, size_t ld, MxpStorePrec sp, const float *x, float *acc) {
    if (r0 >= r1 || c_start >= c_end) return;
    if (sp == MXP_STORE_FP32) {
        const float *A_f32 = static_cast<const float *>(A_mem);
        for (int rb = r0; rb < r1; rb += 2048) {
            const int re = std::min(rb + 2048, r1);
            int c = c_start;
            for (; c + 3 < c_end; c += 4) {
                const float x0 = x[c + 0], x1 = x[c + 1], x2 = x[c + 2], x3 = x[c + 3];
                const float *a0 = A_f32 + static_cast<size_t>(c + 0) * ld;
                const float *a1 = a0 + ld, *a2 = a1 + ld, *a3 = a2 + ld;
                int r = rb;
#if defined(__APPLE__) && defined(__aarch64__)
                const float32x4_t vx0 = vdupq_n_f32(x0), vx1 = vdupq_n_f32(x1);
                const float32x4_t vx2 = vdupq_n_f32(x2), vx3 = vdupq_n_f32(x3);
                for (; r + 15 < re; r += 16) {
                    float32x4_t y0 = vld1q_f32(acc + r + 0),  y1 = vld1q_f32(acc + r + 4);
                    float32x4_t y2 = vld1q_f32(acc + r + 8),  y3 = vld1q_f32(acc + r + 12);
                    y0 = vfmaq_f32(y0, vld1q_f32(a0 + r + 0),  vx0);
                    y1 = vfmaq_f32(y1, vld1q_f32(a0 + r + 4),  vx0);
                    y2 = vfmaq_f32(y2, vld1q_f32(a0 + r + 8),  vx0);
                    y3 = vfmaq_f32(y3, vld1q_f32(a0 + r + 12), vx0);
                    y0 = vfmaq_f32(y0, vld1q_f32(a1 + r + 0),  vx1);
                    y1 = vfmaq_f32(y1, vld1q_f32(a1 + r + 4),  vx1);
                    y2 = vfmaq_f32(y2, vld1q_f32(a1 + r + 8),  vx1);
                    y3 = vfmaq_f32(y3, vld1q_f32(a1 + r + 12), vx1);
                    y0 = vfmaq_f32(y0, vld1q_f32(a2 + r + 0),  vx2);
                    y1 = vfmaq_f32(y1, vld1q_f32(a2 + r + 4),  vx2);
                    y2 = vfmaq_f32(y2, vld1q_f32(a2 + r + 8),  vx2);
                    y3 = vfmaq_f32(y3, vld1q_f32(a2 + r + 12), vx2);
                    y0 = vfmaq_f32(y0, vld1q_f32(a3 + r + 0),  vx3);
                    y1 = vfmaq_f32(y1, vld1q_f32(a3 + r + 4),  vx3);
                    y2 = vfmaq_f32(y2, vld1q_f32(a3 + r + 8),  vx3);
                    y3 = vfmaq_f32(y3, vld1q_f32(a3 + r + 12), vx3);
                    vst1q_f32(acc + r + 0, y0); vst1q_f32(acc + r + 4, y1);
                    vst1q_f32(acc + r + 8, y2); vst1q_f32(acc + r + 12, y3);
                }
                for (; r + 3 < re; r += 4) {
                    float32x4_t y0 = vld1q_f32(acc + r);
                    y0 = vfmaq_f32(y0, vld1q_f32(a0 + r), vx0);
                    y0 = vfmaq_f32(y0, vld1q_f32(a1 + r), vx1);
                    y0 = vfmaq_f32(y0, vld1q_f32(a2 + r), vx2);
                    y0 = vfmaq_f32(y0, vld1q_f32(a3 + r), vx3);
                    vst1q_f32(acc + r, y0);
                }
#endif
                for (; r < re; ++r) acc[r] = acc[r] + a0[r] * x0 + a1[r] * x1 + a2[r] * x2 + a3[r] * x3;
            }
            for (; c + 1 < c_end; c += 2) {
                const float x0 = x[c + 0], x1 = x[c + 1];
                const float *a0 = A_f32 + static_cast<size_t>(c + 0) * ld;
                const float *a1 = a0 + ld;
                int r = rb;
#if defined(__APPLE__) && defined(__aarch64__)
                const float32x4_t vx0 = vdupq_n_f32(x0), vx1 = vdupq_n_f32(x1);
                for (; r + 7 < re; r += 8) {
                    float32x4_t y0 = vld1q_f32(acc + r + 0), y1 = vld1q_f32(acc + r + 4);
                    y0 = vfmaq_f32(y0, vld1q_f32(a0 + r + 0), vx0);
                    y1 = vfmaq_f32(y1, vld1q_f32(a0 + r + 4), vx0);
                    y0 = vfmaq_f32(y0, vld1q_f32(a1 + r + 0), vx1);
                    y1 = vfmaq_f32(y1, vld1q_f32(a1 + r + 4), vx1);
                    vst1q_f32(acc + r + 0, y0); vst1q_f32(acc + r + 4, y1);
                }
                for (; r + 3 < re; r += 4) {
                    float32x4_t y0 = vld1q_f32(acc + r);
                    y0 = vfmaq_f32(y0, vld1q_f32(a0 + r), vx0);
                    y0 = vfmaq_f32(y0, vld1q_f32(a1 + r), vx1);
                    vst1q_f32(acc + r, y0);
                }
#endif
                for (; r < re; ++r) acc[r] = acc[r] + a0[r] * x0 + a1[r] * x1;
            }
            for (; c < c_end; ++c) {
                const float xc = x[c];
                if (xc == 0.0f) continue;
                const float *ac = A_f32 + static_cast<size_t>(c) * ld;
                int r = rb;
#if defined(__APPLE__) && defined(__aarch64__)
                const float32x4_t vx = vdupq_n_f32(xc);
                for (; r + 3 < re; r += 4) {
                    vst1q_f32(acc + r, vfmaq_f32(vld1q_f32(acc + r), vld1q_f32(ac + r), vx));
                }
#endif
                for (; r < re; ++r) acc[r] += ac[r] * xc;
            }
        }
        return;
    }

    const uint16_t *A_u16 = static_cast<const uint16_t *>(A_mem);
    if (sp == MXP_STORE_FP16) {
        for (int rb = r0; rb < r1; rb += 2048) {
            const int re = std::min(rb + 2048, r1);
            int c = c_start;
            for (; c + 3 < c_end; c += 4) {
                const float x0 = x[c + 0], x1 = x[c + 1], x2 = x[c + 2], x3 = x[c + 3];
                const uint16_t *a0 = A_u16 + static_cast<size_t>(c + 0) * ld;
                const uint16_t *a1 = a0 + ld, *a2 = a1 + ld, *a3 = a2 + ld;
                int r = rb;
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                const float32x4_t vx0 = vdupq_n_f32(x0), vx1 = vdupq_n_f32(x1);
                const float32x4_t vx2 = vdupq_n_f32(x2), vx3 = vdupq_n_f32(x3);
                for (; r + 15 < re; r += 16) {
                    const float16x8_t h0a = vreinterpretq_f16_u16(vld1q_u16(a0 + r + 0));
                    const float16x8_t h0b = vreinterpretq_f16_u16(vld1q_u16(a0 + r + 8));
                    const float16x8_t h1a = vreinterpretq_f16_u16(vld1q_u16(a1 + r + 0));
                    const float16x8_t h1b = vreinterpretq_f16_u16(vld1q_u16(a1 + r + 8));
                    const float16x8_t h2a = vreinterpretq_f16_u16(vld1q_u16(a2 + r + 0));
                    const float16x8_t h2b = vreinterpretq_f16_u16(vld1q_u16(a2 + r + 8));
                    const float16x8_t h3a = vreinterpretq_f16_u16(vld1q_u16(a3 + r + 0));
                    const float16x8_t h3b = vreinterpretq_f16_u16(vld1q_u16(a3 + r + 8));
                    float32x4_t y0 = vld1q_f32(acc + r + 0),  y1 = vld1q_f32(acc + r + 4);
                    float32x4_t y2 = vld1q_f32(acc + r + 8),  y3 = vld1q_f32(acc + r + 12);
                    y0 = vfmaq_f32(y0, vcvt_f32_f16(vget_low_f16(h0a)),  vx0);
                    y1 = vfmaq_f32(y1, vcvt_f32_f16(vget_high_f16(h0a)), vx0);
                    y2 = vfmaq_f32(y2, vcvt_f32_f16(vget_low_f16(h0b)),  vx0);
                    y3 = vfmaq_f32(y3, vcvt_f32_f16(vget_high_f16(h0b)), vx0);
                    y0 = vfmaq_f32(y0, vcvt_f32_f16(vget_low_f16(h1a)),  vx1);
                    y1 = vfmaq_f32(y1, vcvt_f32_f16(vget_high_f16(h1a)), vx1);
                    y2 = vfmaq_f32(y2, vcvt_f32_f16(vget_low_f16(h1b)),  vx1);
                    y3 = vfmaq_f32(y3, vcvt_f32_f16(vget_high_f16(h1b)), vx1);
                    y0 = vfmaq_f32(y0, vcvt_f32_f16(vget_low_f16(h2a)),  vx2);
                    y1 = vfmaq_f32(y1, vcvt_f32_f16(vget_high_f16(h2a)), vx2);
                    y2 = vfmaq_f32(y2, vcvt_f32_f16(vget_low_f16(h2b)),  vx2);
                    y3 = vfmaq_f32(y3, vcvt_f32_f16(vget_high_f16(h2b)), vx2);
                    y0 = vfmaq_f32(y0, vcvt_f32_f16(vget_low_f16(h3a)),  vx3);
                    y1 = vfmaq_f32(y1, vcvt_f32_f16(vget_high_f16(h3a)), vx3);
                    y2 = vfmaq_f32(y2, vcvt_f32_f16(vget_low_f16(h3b)),  vx3);
                    y3 = vfmaq_f32(y3, vcvt_f32_f16(vget_high_f16(h3b)), vx3);
                    vst1q_f32(acc + r + 0, y0); vst1q_f32(acc + r + 4, y1);
                    vst1q_f32(acc + r + 8, y2); vst1q_f32(acc + r + 12, y3);
                }
                for (; r + 7 < re; r += 8) {
                    const float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(a0 + r));
                    const float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(a1 + r));
                    const float16x8_t h2 = vreinterpretq_f16_u16(vld1q_u16(a2 + r));
                    const float16x8_t h3 = vreinterpretq_f16_u16(vld1q_u16(a3 + r));
                    float32x4_t y0 = vld1q_f32(acc + r + 0), y1 = vld1q_f32(acc + r + 4);
                    y0 = vfmaq_f32(y0, vcvt_f32_f16(vget_low_f16(h0)),  vx0);
                    y1 = vfmaq_f32(y1, vcvt_f32_f16(vget_high_f16(h0)), vx0);
                    y0 = vfmaq_f32(y0, vcvt_f32_f16(vget_low_f16(h1)),  vx1);
                    y1 = vfmaq_f32(y1, vcvt_f32_f16(vget_high_f16(h1)), vx1);
                    y0 = vfmaq_f32(y0, vcvt_f32_f16(vget_low_f16(h2)),  vx2);
                    y1 = vfmaq_f32(y1, vcvt_f32_f16(vget_high_f16(h2)), vx2);
                    y0 = vfmaq_f32(y0, vcvt_f32_f16(vget_low_f16(h3)),  vx3);
                    y1 = vfmaq_f32(y1, vcvt_f32_f16(vget_high_f16(h3)), vx3);
                    vst1q_f32(acc + r + 0, y0); vst1q_f32(acc + r + 4, y1);
                }
#endif
                for (; r < re; ++r) {
                    acc[r] = acc[r] + mxp_f16_bits_to_f32(a0[r]) * x0 + mxp_f16_bits_to_f32(a1[r]) * x1
                                    + mxp_f16_bits_to_f32(a2[r]) * x2 + mxp_f16_bits_to_f32(a3[r]) * x3;
                }
            }
            for (; c + 1 < c_end; c += 2) {
                const float x0 = x[c + 0], x1 = x[c + 1];
                const uint16_t *a0 = A_u16 + static_cast<size_t>(c + 0) * ld;
                const uint16_t *a1 = a0 + ld;
                int r = rb;
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                const float32x4_t vx0 = vdupq_n_f32(x0), vx1 = vdupq_n_f32(x1);
                for (; r + 7 < re; r += 8) {
                    const float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(a0 + r));
                    const float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(a1 + r));
                    float32x4_t y0 = vld1q_f32(acc + r + 0), y1 = vld1q_f32(acc + r + 4);
                    y0 = vfmaq_f32(y0, vcvt_f32_f16(vget_low_f16(h0)),  vx0);
                    y1 = vfmaq_f32(y1, vcvt_f32_f16(vget_high_f16(h0)), vx0);
                    y0 = vfmaq_f32(y0, vcvt_f32_f16(vget_low_f16(h1)),  vx1);
                    y1 = vfmaq_f32(y1, vcvt_f32_f16(vget_high_f16(h1)), vx1);
                    vst1q_f32(acc + r + 0, y0); vst1q_f32(acc + r + 4, y1);
                }
#endif
                for (; r < re; ++r) {
                    acc[r] = acc[r] + mxp_f16_bits_to_f32(a0[r]) * x0 + mxp_f16_bits_to_f32(a1[r]) * x1;
                }
            }
            for (; c < c_end; ++c) {
                const float xc = x[c];
                if (xc == 0.0f) continue;
                const uint16_t *ac = A_u16 + static_cast<size_t>(c) * ld;
                int r = rb;
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                const float32x4_t vx = vdupq_n_f32(xc);
                for (; r + 7 < re; r += 8) {
                    const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(ac + r));
                    vst1q_f32(acc + r + 0, vfmaq_f32(vld1q_f32(acc + r + 0), vcvt_f32_f16(vget_low_f16(h)),  vx));
                    vst1q_f32(acc + r + 4, vfmaq_f32(vld1q_f32(acc + r + 4), vcvt_f32_f16(vget_high_f16(h)), vx));
                }
#endif
                for (; r < re; ++r) acc[r] += mxp_f16_bits_to_f32(ac[r]) * xc;
            }
        }
    } else {
        for (int rb = r0; rb < r1; rb += 2048) {
            const int re = std::min(rb + 2048, r1);
            int c = c_start;
            for (; c + 3 < c_end; c += 4) {
                const float x0 = x[c + 0], x1 = x[c + 1], x2 = x[c + 2], x3 = x[c + 3];
                const uint16_t *a0 = A_u16 + static_cast<size_t>(c + 0) * ld;
                const uint16_t *a1 = a0 + ld, *a2 = a1 + ld, *a3 = a2 + ld;
                int r = rb;
#if defined(__APPLE__) && defined(__aarch64__)
                const float32x4_t vx0 = vdupq_n_f32(x0), vx1 = vdupq_n_f32(x1);
                const float32x4_t vx2 = vdupq_n_f32(x2), vx3 = vdupq_n_f32(x3);
                for (; r + 15 < re; r += 16) {
                    const uint16x8_t u0a = vld1q_u16(a0 + r + 0), u0b = vld1q_u16(a0 + r + 8);
                    const uint16x8_t u1a = vld1q_u16(a1 + r + 0), u1b = vld1q_u16(a1 + r + 8);
                    const uint16x8_t u2a = vld1q_u16(a2 + r + 0), u2b = vld1q_u16(a2 + r + 8);
                    const uint16x8_t u3a = vld1q_u16(a3 + r + 0), u3b = vld1q_u16(a3 + r + 8);
                    float32x4_t y0 = vld1q_f32(acc + r + 0),  y1 = vld1q_f32(acc + r + 4);
                    float32x4_t y2 = vld1q_f32(acc + r + 8),  y3 = vld1q_f32(acc + r + 12);
                    y0 = vfmaq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0a), 16)),  vx0);
                    y1 = vfmaq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u0a, 16)),           vx0);
                    y2 = vfmaq_f32(y2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0b), 16)),  vx0);
                    y3 = vfmaq_f32(y3, vreinterpretq_f32_u32(vshll_high_n_u16(u0b, 16)),           vx0);
                    y0 = vfmaq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1a), 16)),  vx1);
                    y1 = vfmaq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u1a, 16)),           vx1);
                    y2 = vfmaq_f32(y2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1b), 16)),  vx1);
                    y3 = vfmaq_f32(y3, vreinterpretq_f32_u32(vshll_high_n_u16(u1b, 16)),           vx1);
                    y0 = vfmaq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u2a), 16)),  vx2);
                    y1 = vfmaq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u2a, 16)),           vx2);
                    y2 = vfmaq_f32(y2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u2b), 16)),  vx2);
                    y3 = vfmaq_f32(y3, vreinterpretq_f32_u32(vshll_high_n_u16(u2b, 16)),           vx2);
                    y0 = vfmaq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u3a), 16)),  vx3);
                    y1 = vfmaq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u3a, 16)),           vx3);
                    y2 = vfmaq_f32(y2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u3b), 16)),  vx3);
                    y3 = vfmaq_f32(y3, vreinterpretq_f32_u32(vshll_high_n_u16(u3b, 16)),           vx3);
                    vst1q_f32(acc + r + 0, y0); vst1q_f32(acc + r + 4, y1);
                    vst1q_f32(acc + r + 8, y2); vst1q_f32(acc + r + 12, y3);
                }
                for (; r + 7 < re; r += 8) {
                    const uint16x8_t u0 = vld1q_u16(a0 + r), u1 = vld1q_u16(a1 + r);
                    const uint16x8_t u2 = vld1q_u16(a2 + r), u3 = vld1q_u16(a3 + r);
                    float32x4_t y0 = vld1q_f32(acc + r + 0), y1 = vld1q_f32(acc + r + 4);
                    y0 = vfmaq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0), 16)), vx0);
                    y1 = vfmaq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u0, 16)),          vx0);
                    y0 = vfmaq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1), 16)), vx1);
                    y1 = vfmaq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u1, 16)),          vx1);
                    y0 = vfmaq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u2), 16)), vx2);
                    y1 = vfmaq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u2, 16)),          vx2);
                    y0 = vfmaq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u3), 16)), vx3);
                    y1 = vfmaq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u3, 16)),          vx3);
                    vst1q_f32(acc + r + 0, y0); vst1q_f32(acc + r + 4, y1);
                }
#endif
                for (; r < re; ++r) {
                    acc[r] = acc[r] + mxp_bf16_bits_to_f32(a0[r]) * x0 + mxp_bf16_bits_to_f32(a1[r]) * x1
                                    + mxp_bf16_bits_to_f32(a2[r]) * x2 + mxp_bf16_bits_to_f32(a3[r]) * x3;
                }
            }
            for (; c + 1 < c_end; c += 2) {
                const float x0 = x[c + 0], x1 = x[c + 1];
                const uint16_t *a0 = A_u16 + static_cast<size_t>(c + 0) * ld;
                const uint16_t *a1 = a0 + ld;
                int r = rb;
#if defined(__APPLE__) && defined(__aarch64__)
                const float32x4_t vx0 = vdupq_n_f32(x0), vx1 = vdupq_n_f32(x1);
                for (; r + 7 < re; r += 8) {
                    const uint16x8_t u0 = vld1q_u16(a0 + r), u1 = vld1q_u16(a1 + r);
                    float32x4_t y0 = vld1q_f32(acc + r + 0), y1 = vld1q_f32(acc + r + 4);
                    y0 = vfmaq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0), 16)), vx0);
                    y1 = vfmaq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u0, 16)),          vx0);
                    y0 = vfmaq_f32(y0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1), 16)), vx1);
                    y1 = vfmaq_f32(y1, vreinterpretq_f32_u32(vshll_high_n_u16(u1, 16)),          vx1);
                    vst1q_f32(acc + r + 0, y0); vst1q_f32(acc + r + 4, y1);
                }
#endif
                for (; r < re; ++r) {
                    acc[r] = acc[r] + mxp_bf16_bits_to_f32(a0[r]) * x0 + mxp_bf16_bits_to_f32(a1[r]) * x1;
                }
            }
            for (; c < c_end; ++c) {
                const float xc = x[c];
                if (xc == 0.0f) continue;
                const uint16_t *ac = A_u16 + static_cast<size_t>(c) * ld;
                int r = rb;
#if defined(__APPLE__) && defined(__aarch64__)
                const float32x4_t vx = vdupq_n_f32(xc);
                for (; r + 7 < re; r += 8) {
                    const uint16x8_t u = vld1q_u16(ac + r);
                    vst1q_f32(acc + r + 0, vfmaq_f32(vld1q_f32(acc + r + 0), vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16)), vx));
                    vst1q_f32(acc + r + 4, vfmaq_f32(vld1q_f32(acc + r + 4), vreinterpretq_f32_u32(vshll_high_n_u16(u, 16)),          vx));
                }
#endif
                for (; r < re; ++r) acc[r] += mxp_bf16_bits_to_f32(ac[r]) * xc;
            }
        }
    }
}

static inline void mxp_reduce_sub_slice_f32(
    int k, int kb, int nthreads, const float *acc_base, size_t acc_stride, float *xf) {
    float *xk = xf + k;
    for (int t = 0; t < nthreads; ++t) {
        const float *at = acc_base + static_cast<size_t>(t) * acc_stride + static_cast<size_t>(k);
        int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; i + 7 < kb; i += 8) {
            vst1q_f32(xk + i,     vsubq_f32(vld1q_f32(xk + i),     vld1q_f32(at + i)));
            vst1q_f32(xk + i + 4, vsubq_f32(vld1q_f32(xk + i + 4), vld1q_f32(at + i + 4)));
        }
        for (; i + 3 < kb; i += 4) {
            vst1q_f32(xk + i, vsubq_f32(vld1q_f32(xk + i), vld1q_f32(at + i)));
        }
#endif
        for (; i < kb; ++i) xk[i] -= at[i];
    }
}

/* 4-column fused r+=16 NEON transpose dot product (loads x ONCE per 4 columns!). */
static void mxp_arena_trans_dot_range(
    int c0, int c1, int r_start, int N,
    const void *A_mem, size_t ld, MxpStorePrec sp, const float *x, float *y) {
    if (c0 >= c1 || r_start >= N) return;
    if (sp == MXP_STORE_FP32) {
        const float *A_f32 = static_cast<const float *>(A_mem);
        int c = c0;
        for (; c + 3 < c1; c += 4) {
            const float *a0 = A_f32 + static_cast<size_t>(c + 0) * ld;
            const float *a1 = a0 + ld, *a2 = a1 + ld, *a3 = a2 + ld;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            int r = r_start;
#if defined(__APPLE__) && defined(__aarch64__)
            float32x4_t v0a = vdupq_n_f32(0.0f), v0b = vdupq_n_f32(0.0f);
            float32x4_t v1a = vdupq_n_f32(0.0f), v1b = vdupq_n_f32(0.0f);
            float32x4_t v2a = vdupq_n_f32(0.0f), v2b = vdupq_n_f32(0.0f);
            float32x4_t v3a = vdupq_n_f32(0.0f), v3b = vdupq_n_f32(0.0f);
            for (; r + 7 < N; r += 8) {
                const float32x4_t x0 = vld1q_f32(x + r);
                const float32x4_t x1 = vld1q_f32(x + r + 4);
                v0a = vfmaq_f32(v0a, vld1q_f32(a0 + r), x0); v0b = vfmaq_f32(v0b, vld1q_f32(a0 + r + 4), x1);
                v1a = vfmaq_f32(v1a, vld1q_f32(a1 + r), x0); v1b = vfmaq_f32(v1b, vld1q_f32(a1 + r + 4), x1);
                v2a = vfmaq_f32(v2a, vld1q_f32(a2 + r), x0); v2b = vfmaq_f32(v2b, vld1q_f32(a2 + r + 4), x1);
                v3a = vfmaq_f32(v3a, vld1q_f32(a3 + r), x0); v3b = vfmaq_f32(v3b, vld1q_f32(a3 + r + 4), x1);
            }
            s0 = vaddvq_f32(vaddq_f32(v0a, v0b));
            s1 = vaddvq_f32(vaddq_f32(v1a, v1b));
            s2 = vaddvq_f32(vaddq_f32(v2a, v2b));
            s3 = vaddvq_f32(vaddq_f32(v3a, v3b));
#endif
            for (; r < N; ++r) {
                const float xr = x[r];
                s0 = std::fmaf(a0[r], xr, s0); s1 = std::fmaf(a1[r], xr, s1);
                s2 = std::fmaf(a2[r], xr, s2); s3 = std::fmaf(a3[r], xr, s3);
            }
            y[c + 0] -= s0; y[c + 1] -= s1; y[c + 2] -= s2; y[c + 3] -= s3;
        }
        for (; c + 1 < c1; c += 2) {
            const float *a0 = A_f32 + static_cast<size_t>(c + 0) * ld;
            const float *a1 = a0 + ld;
            float s0 = 0.0f, s1 = 0.0f;
            int r = r_start;
#if defined(__APPLE__) && defined(__aarch64__)
            float32x4_t v0a = vdupq_n_f32(0.0f), v0b = vdupq_n_f32(0.0f);
            float32x4_t v1a = vdupq_n_f32(0.0f), v1b = vdupq_n_f32(0.0f);
            for (; r + 7 < N; r += 8) {
                const float32x4_t x0 = vld1q_f32(x + r);
                const float32x4_t x1 = vld1q_f32(x + r + 4);
                v0a = vfmaq_f32(v0a, vld1q_f32(a0 + r), x0); v0b = vfmaq_f32(v0b, vld1q_f32(a0 + r + 4), x1);
                v1a = vfmaq_f32(v1a, vld1q_f32(a1 + r), x0); v1b = vfmaq_f32(v1b, vld1q_f32(a1 + r + 4), x1);
            }
            s0 = vaddvq_f32(vaddq_f32(v0a, v0b));
            s1 = vaddvq_f32(vaddq_f32(v1a, v1b));
#endif
            for (; r < N; ++r) {
                const float xr = x[r];
                s0 = std::fmaf(a0[r], xr, s0); s1 = std::fmaf(a1[r], xr, s1);
            }
            y[c + 0] -= s0; y[c + 1] -= s1;
        }
        for (; c < c1; ++c) {
            const float *col = A_f32 + static_cast<size_t>(c) * ld;
            float sum = 0.0f;
            int r = r_start;
#if defined(__APPLE__) && defined(__aarch64__)
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (; r + 7 < N; r += 8) {
                a0 = vfmaq_f32(a0, vld1q_f32(col + r),     vld1q_f32(x + r));
                a1 = vfmaq_f32(a1, vld1q_f32(col + r + 4), vld1q_f32(x + r + 4));
            }
            for (; r + 3 < N; r += 4) a0 = vfmaq_f32(a0, vld1q_f32(col + r), vld1q_f32(x + r));
            sum = vaddvq_f32(vaddq_f32(a0, a1));
#endif
            for (; r < N; ++r) sum = std::fmaf(col[r], x[r], sum);
            y[c] -= sum;
        }
        return;
    }

    const uint16_t *A_u16 = static_cast<const uint16_t *>(A_mem);
    int c = c0;
    if (sp == MXP_STORE_FP16) {
        for (; c + 3 < c1; c += 4) {
            const uint16_t *a0 = A_u16 + static_cast<size_t>(c + 0) * ld;
            const uint16_t *a1 = a0 + ld, *a2 = a1 + ld, *a3 = a2 + ld;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            int r = r_start;
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            float32x4_t v0a = vdupq_n_f32(0.0f), v0b = vdupq_n_f32(0.0f);
            float32x4_t v1a = vdupq_n_f32(0.0f), v1b = vdupq_n_f32(0.0f);
            float32x4_t v2a = vdupq_n_f32(0.0f), v2b = vdupq_n_f32(0.0f);
            float32x4_t v3a = vdupq_n_f32(0.0f), v3b = vdupq_n_f32(0.0f);
            for (; r + 15 < N; r += 16) {
                const float32x4_t x0 = vld1q_f32(x + r + 0),  x1 = vld1q_f32(x + r + 4);
                const float32x4_t x2 = vld1q_f32(x + r + 8),  x3 = vld1q_f32(x + r + 12);
                const float16x8_t h0a = vreinterpretq_f16_u16(vld1q_u16(a0 + r + 0));
                const float16x8_t h0b = vreinterpretq_f16_u16(vld1q_u16(a0 + r + 8));
                const float16x8_t h1a = vreinterpretq_f16_u16(vld1q_u16(a1 + r + 0));
                const float16x8_t h1b = vreinterpretq_f16_u16(vld1q_u16(a1 + r + 8));
                const float16x8_t h2a = vreinterpretq_f16_u16(vld1q_u16(a2 + r + 0));
                const float16x8_t h2b = vreinterpretq_f16_u16(vld1q_u16(a2 + r + 8));
                const float16x8_t h3a = vreinterpretq_f16_u16(vld1q_u16(a3 + r + 0));
                const float16x8_t h3b = vreinterpretq_f16_u16(vld1q_u16(a3 + r + 8));
                v0a = vfmaq_f32(v0a, vcvt_f32_f16(vget_low_f16(h0a)),  x0);
                v0b = vfmaq_f32(v0b, vcvt_f32_f16(vget_high_f16(h0a)), x1);
                v0a = vfmaq_f32(v0a, vcvt_f32_f16(vget_low_f16(h0b)),  x2);
                v0b = vfmaq_f32(v0b, vcvt_f32_f16(vget_high_f16(h0b)), x3);
                v1a = vfmaq_f32(v1a, vcvt_f32_f16(vget_low_f16(h1a)),  x0);
                v1b = vfmaq_f32(v1b, vcvt_f32_f16(vget_high_f16(h1a)), x1);
                v1a = vfmaq_f32(v1a, vcvt_f32_f16(vget_low_f16(h1b)),  x2);
                v1b = vfmaq_f32(v1b, vcvt_f32_f16(vget_high_f16(h1b)), x3);
                v2a = vfmaq_f32(v2a, vcvt_f32_f16(vget_low_f16(h2a)),  x0);
                v2b = vfmaq_f32(v2b, vcvt_f32_f16(vget_high_f16(h2a)), x1);
                v2a = vfmaq_f32(v2a, vcvt_f32_f16(vget_low_f16(h2b)),  x2);
                v2b = vfmaq_f32(v2b, vcvt_f32_f16(vget_high_f16(h2b)), x3);
                v3a = vfmaq_f32(v3a, vcvt_f32_f16(vget_low_f16(h3a)),  x0);
                v3b = vfmaq_f32(v3b, vcvt_f32_f16(vget_high_f16(h3a)), x1);
                v3a = vfmaq_f32(v3a, vcvt_f32_f16(vget_low_f16(h3b)),  x2);
                v3b = vfmaq_f32(v3b, vcvt_f32_f16(vget_high_f16(h3b)), x3);
            }
            for (; r + 7 < N; r += 8) {
                const float32x4_t x0 = vld1q_f32(x + r + 0), x1 = vld1q_f32(x + r + 4);
                const float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(a0 + r));
                const float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(a1 + r));
                const float16x8_t h2 = vreinterpretq_f16_u16(vld1q_u16(a2 + r));
                const float16x8_t h3 = vreinterpretq_f16_u16(vld1q_u16(a3 + r));
                v0a = vfmaq_f32(v0a, vcvt_f32_f16(vget_low_f16(h0)), x0); v0b = vfmaq_f32(v0b, vcvt_f32_f16(vget_high_f16(h0)), x1);
                v1a = vfmaq_f32(v1a, vcvt_f32_f16(vget_low_f16(h1)), x0); v1b = vfmaq_f32(v1b, vcvt_f32_f16(vget_high_f16(h1)), x1);
                v2a = vfmaq_f32(v2a, vcvt_f32_f16(vget_low_f16(h2)), x0); v2b = vfmaq_f32(v2b, vcvt_f32_f16(vget_high_f16(h2)), x1);
                v3a = vfmaq_f32(v3a, vcvt_f32_f16(vget_low_f16(h3)), x0); v3b = vfmaq_f32(v3b, vcvt_f32_f16(vget_high_f16(h3)), x1);
            }
            s0 = vaddvq_f32(vaddq_f32(v0a, v0b)); s1 = vaddvq_f32(vaddq_f32(v1a, v1b));
            s2 = vaddvq_f32(vaddq_f32(v2a, v2b)); s3 = vaddvq_f32(vaddq_f32(v3a, v3b));
#endif
            for (; r < N; ++r) {
                const float xr = x[r];
                s0 = std::fmaf(mxp_f16_bits_to_f32(a0[r]), xr, s0);
                s1 = std::fmaf(mxp_f16_bits_to_f32(a1[r]), xr, s1);
                s2 = std::fmaf(mxp_f16_bits_to_f32(a2[r]), xr, s2);
                s3 = std::fmaf(mxp_f16_bits_to_f32(a3[r]), xr, s3);
            }
            y[c + 0] -= s0; y[c + 1] -= s1; y[c + 2] -= s2; y[c + 3] -= s3;
        }
        for (; c + 1 < c1; c += 2) {
            const uint16_t *a0 = A_u16 + static_cast<size_t>(c + 0) * ld;
            const uint16_t *a1 = a0 + ld;
            float s0 = 0.0f, s1 = 0.0f;
            int r = r_start;
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            float32x4_t v0a = vdupq_n_f32(0.0f), v0b = vdupq_n_f32(0.0f);
            float32x4_t v1a = vdupq_n_f32(0.0f), v1b = vdupq_n_f32(0.0f);
            for (; r + 7 < N; r += 8) {
                const float32x4_t x0 = vld1q_f32(x + r + 0), x1 = vld1q_f32(x + r + 4);
                const float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(a0 + r));
                const float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(a1 + r));
                v0a = vfmaq_f32(v0a, vcvt_f32_f16(vget_low_f16(h0)), x0); v0b = vfmaq_f32(v0b, vcvt_f32_f16(vget_high_f16(h0)), x1);
                v1a = vfmaq_f32(v1a, vcvt_f32_f16(vget_low_f16(h1)), x0); v1b = vfmaq_f32(v1b, vcvt_f32_f16(vget_high_f16(h1)), x1);
            }
            s0 = vaddvq_f32(vaddq_f32(v0a, v0b)); s1 = vaddvq_f32(vaddq_f32(v1a, v1b));
#endif
            for (; r < N; ++r) {
                const float xr = x[r];
                s0 = std::fmaf(mxp_f16_bits_to_f32(a0[r]), xr, s0);
                s1 = std::fmaf(mxp_f16_bits_to_f32(a1[r]), xr, s1);
            }
            y[c + 0] -= s0; y[c + 1] -= s1;
        }
        for (; c < c1; ++c) {
            const uint16_t *col = A_u16 + static_cast<size_t>(c) * ld;
            float sum = 0.0f;
            int r = r_start;
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (; r + 7 < N; r += 8) {
                const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(col + r));
                a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h)),  vld1q_f32(x + r + 0));
                a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(h)), vld1q_f32(x + r + 4));
            }
            sum = vaddvq_f32(vaddq_f32(a0, a1));
#endif
            for (; r < N; ++r) sum = std::fmaf(mxp_f16_bits_to_f32(col[r]), x[r], sum);
            y[c] -= sum;
        }
    } else {
        for (; c + 3 < c1; c += 4) {
            const uint16_t *a0 = A_u16 + static_cast<size_t>(c + 0) * ld;
            const uint16_t *a1 = a0 + ld, *a2 = a1 + ld, *a3 = a2 + ld;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            int r = r_start;
#if defined(__APPLE__) && defined(__aarch64__)
            float32x4_t v0a = vdupq_n_f32(0.0f), v0b = vdupq_n_f32(0.0f);
            float32x4_t v1a = vdupq_n_f32(0.0f), v1b = vdupq_n_f32(0.0f);
            float32x4_t v2a = vdupq_n_f32(0.0f), v2b = vdupq_n_f32(0.0f);
            float32x4_t v3a = vdupq_n_f32(0.0f), v3b = vdupq_n_f32(0.0f);
            for (; r + 15 < N; r += 16) {
                const float32x4_t x0 = vld1q_f32(x + r + 0),  x1 = vld1q_f32(x + r + 4);
                const float32x4_t x2 = vld1q_f32(x + r + 8),  x3 = vld1q_f32(x + r + 12);
                const uint16x8_t u0a = vld1q_u16(a0 + r + 0), u0b = vld1q_u16(a0 + r + 8);
                const uint16x8_t u1a = vld1q_u16(a1 + r + 0), u1b = vld1q_u16(a1 + r + 8);
                const uint16x8_t u2a = vld1q_u16(a2 + r + 0), u2b = vld1q_u16(a2 + r + 8);
                const uint16x8_t u3a = vld1q_u16(a3 + r + 0), u3b = vld1q_u16(a3 + r + 8);
                v0a = vfmaq_f32(v0a, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0a), 16)), x0);
                v0b = vfmaq_f32(v0b, vreinterpretq_f32_u32(vshll_high_n_u16(u0a, 16)),          x1);
                v0a = vfmaq_f32(v0a, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0b), 16)), x2);
                v0b = vfmaq_f32(v0b, vreinterpretq_f32_u32(vshll_high_n_u16(u0b, 16)),          x3);
                v1a = vfmaq_f32(v1a, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1a), 16)), x0);
                v1b = vfmaq_f32(v1b, vreinterpretq_f32_u32(vshll_high_n_u16(u1a, 16)),          x1);
                v1a = vfmaq_f32(v1a, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1b), 16)), x2);
                v1b = vfmaq_f32(v1b, vreinterpretq_f32_u32(vshll_high_n_u16(u1b, 16)),          x3);
                v2a = vfmaq_f32(v2a, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u2a), 16)), x0);
                v2b = vfmaq_f32(v2b, vreinterpretq_f32_u32(vshll_high_n_u16(u2a, 16)),          x1);
                v2a = vfmaq_f32(v2a, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u2b), 16)), x2);
                v2b = vfmaq_f32(v2b, vreinterpretq_f32_u32(vshll_high_n_u16(u2b, 16)),          x3);
                v3a = vfmaq_f32(v3a, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u3a), 16)), x0);
                v3b = vfmaq_f32(v3b, vreinterpretq_f32_u32(vshll_high_n_u16(u3a, 16)),          x1);
                v3a = vfmaq_f32(v3a, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u3b), 16)), x2);
                v3b = vfmaq_f32(v3b, vreinterpretq_f32_u32(vshll_high_n_u16(u3b, 16)),          x3);
            }
            for (; r + 7 < N; r += 8) {
                const float32x4_t x0 = vld1q_f32(x + r + 0), x1 = vld1q_f32(x + r + 4);
                const uint16x8_t u0 = vld1q_u16(a0 + r), u1 = vld1q_u16(a1 + r);
                const uint16x8_t u2 = vld1q_u16(a2 + r), u3 = vld1q_u16(a3 + r);
                v0a = vfmaq_f32(v0a, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0), 16)), x0);
                v0b = vfmaq_f32(v0b, vreinterpretq_f32_u32(vshll_high_n_u16(u0, 16)),          x1);
                v1a = vfmaq_f32(v1a, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1), 16)), x0);
                v1b = vfmaq_f32(v1b, vreinterpretq_f32_u32(vshll_high_n_u16(u1, 16)),          x1);
                v2a = vfmaq_f32(v2a, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u2), 16)), x0);
                v2b = vfmaq_f32(v2b, vreinterpretq_f32_u32(vshll_high_n_u16(u2, 16)),          x1);
                v3a = vfmaq_f32(v3a, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u3), 16)), x0);
                v3b = vfmaq_f32(v3b, vreinterpretq_f32_u32(vshll_high_n_u16(u3, 16)),          x1);
            }
            s0 = vaddvq_f32(vaddq_f32(v0a, v0b)); s1 = vaddvq_f32(vaddq_f32(v1a, v1b));
            s2 = vaddvq_f32(vaddq_f32(v2a, v2b)); s3 = vaddvq_f32(vaddq_f32(v3a, v3b));
#endif
            for (; r < N; ++r) {
                const float xr = x[r];
                s0 = std::fmaf(mxp_bf16_bits_to_f32(a0[r]), xr, s0);
                s1 = std::fmaf(mxp_bf16_bits_to_f32(a1[r]), xr, s1);
                s2 = std::fmaf(mxp_bf16_bits_to_f32(a2[r]), xr, s2);
                s3 = std::fmaf(mxp_bf16_bits_to_f32(a3[r]), xr, s3);
            }
            y[c + 0] -= s0; y[c + 1] -= s1; y[c + 2] -= s2; y[c + 3] -= s3;
        }
        for (; c + 1 < c1; c += 2) {
            const uint16_t *a0 = A_u16 + static_cast<size_t>(c + 0) * ld;
            const uint16_t *a1 = a0 + ld;
            float s0 = 0.0f, s1 = 0.0f;
            int r = r_start;
#if defined(__APPLE__) && defined(__aarch64__)
            float32x4_t v0a = vdupq_n_f32(0.0f), v0b = vdupq_n_f32(0.0f);
            float32x4_t v1a = vdupq_n_f32(0.0f), v1b = vdupq_n_f32(0.0f);
            for (; r + 7 < N; r += 8) {
                const float32x4_t x0 = vld1q_f32(x + r + 0), x1 = vld1q_f32(x + r + 4);
                const uint16x8_t u0 = vld1q_u16(a0 + r), u1 = vld1q_u16(a1 + r);
                v0a = vfmaq_f32(v0a, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0), 16)), x0);
                v0b = vfmaq_f32(v0b, vreinterpretq_f32_u32(vshll_high_n_u16(u0, 16)),          x1);
                v1a = vfmaq_f32(v1a, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1), 16)), x0);
                v1b = vfmaq_f32(v1b, vreinterpretq_f32_u32(vshll_high_n_u16(u1, 16)),          x1);
            }
            s0 = vaddvq_f32(vaddq_f32(v0a, v0b)); s1 = vaddvq_f32(vaddq_f32(v1a, v1b));
#endif
            for (; r < N; ++r) {
                const float xr = x[r];
                s0 = std::fmaf(mxp_bf16_bits_to_f32(a0[r]), xr, s0);
                s1 = std::fmaf(mxp_bf16_bits_to_f32(a1[r]), xr, s1);
            }
            y[c + 0] -= s0; y[c + 1] -= s1;
        }
        for (; c < c1; ++c) {
            const uint16_t *col = A_u16 + static_cast<size_t>(c) * ld;
            float sum = 0.0f;
            int r = r_start;
#if defined(__APPLE__) && defined(__aarch64__)
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (; r + 7 < N; r += 8) {
                const uint16x8_t u = vld1q_u16(col + r);
                a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16)), vld1q_f32(x + r + 0));
                a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_high_n_u16(u, 16)),          vld1q_f32(x + r + 4));
            }
            sum = vaddvq_f32(vaddq_f32(a0, a1));
#endif
            for (; r < N; ++r) sum = std::fmaf(mxp_bf16_bits_to_f32(col[r]), x[r], sum);
            y[c] -= sum;
        }
    }
}

static inline int mxp_arena_diag_fwd_unit(
    int k, int kb, const void *A_mem, size_t ld, MxpStorePrec sp, float *xf) {
    float *xk = xf + k;
    for (int j = 0; j < kb; ++j) {
        const float xj = xk[j];
        if (xj == 0.0f) continue;
        const size_t col_off = static_cast<size_t>(k + j) * ld + static_cast<size_t>(k);
        if (sp == MXP_STORE_FP32) {
            const float *col = static_cast<const float *>(A_mem) + col_off;
            int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vx = vdupq_n_f32(xj);
            for (; i + 7 < kb; i += 8) {
                vst1q_f32(xk + i + 0, vfmsq_f32(vld1q_f32(xk + i + 0), vld1q_f32(col + i + 0), vx));
                vst1q_f32(xk + i + 4, vfmsq_f32(vld1q_f32(xk + i + 4), vld1q_f32(col + i + 4), vx));
            }
            for (; i + 3 < kb; i += 4) vst1q_f32(xk + i, vfmsq_f32(vld1q_f32(xk + i), vld1q_f32(col + i), vx));
#endif
            for (; i < kb; ++i) xk[i] -= col[i] * xj;
        } else if (sp == MXP_STORE_FP16) {
            const uint16_t *col = static_cast<const uint16_t *>(A_mem) + col_off;
            int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const float32x4_t vx = vdupq_n_f32(xj);
            for (; i + 7 < kb; i += 8) {
                const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(col + i));
                vst1q_f32(xk + i + 0, vfmsq_f32(vld1q_f32(xk + i + 0), vcvt_f32_f16(vget_low_f16(h)),  vx));
                vst1q_f32(xk + i + 4, vfmsq_f32(vld1q_f32(xk + i + 4), vcvt_f32_f16(vget_high_f16(h)), vx));
            }
            for (; i + 3 < kb; i += 4) {
                const float16x4_t h = vreinterpret_f16_u16(vld1_u16(col + i));
                vst1q_f32(xk + i, vfmsq_f32(vld1q_f32(xk + i), vcvt_f32_f16(h), vx));
            }
#endif
            for (; i < kb; ++i) xk[i] -= mxp_f16_bits_to_f32(col[i]) * xj;
        } else {
            const uint16_t *col = static_cast<const uint16_t *>(A_mem) + col_off;
            int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vx = vdupq_n_f32(xj);
            for (; i + 7 < kb; i += 8) {
                const uint16x8_t u = vld1q_u16(col + i);
                vst1q_f32(xk + i + 0, vfmsq_f32(vld1q_f32(xk + i + 0), vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16)), vx));
                vst1q_f32(xk + i + 4, vfmsq_f32(vld1q_f32(xk + i + 4), vreinterpretq_f32_u32(vshll_high_n_u16(u, 16)),          vx));
            }
            for (; i + 3 < kb; i += 4) {
                const uint16x4_t u = vld1_u16(col + i);
                vst1q_f32(xk + i, vfmsq_f32(vld1q_f32(xk + i), vreinterpretq_f32_u32(vshll_n_u16(u, 16)), vx));
            }
#endif
            for (; i < kb; ++i) xk[i] -= mxp_bf16_bits_to_f32(col[i]) * xj;
        }
    }
    return 0;
}

static inline int mxp_arena_diag_bwd_upper(
    int k, int kb, const void *A_mem, size_t ld, MxpStorePrec sp, const float *diag_f32, float *xf) {
    float *xk = xf + k;
    for (int j = kb - 1; j >= 0; --j) {
        const size_t col_off = static_cast<size_t>(k + j) * ld + static_cast<size_t>(k);
        const float diag = diag_f32
            ? diag_f32[k + j]
            : mxp_load_elem_f32(A_mem, col_off + static_cast<size_t>(j), sp);
        if (!std::isfinite(diag) || diag == 0.0f) return 1;
        const float xj = xk[j] / diag;
        if (!std::isfinite(xj)) return 1;
        xk[j] = xj;
        if (sp == MXP_STORE_FP32) {
            const float *col = static_cast<const float *>(A_mem) + col_off;
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vx = vdupq_n_f32(xj);
            for (; i + 7 < j; i += 8) {
                vst1q_f32(xk + i + 0, vfmsq_f32(vld1q_f32(xk + i + 0), vld1q_f32(col + i + 0), vx));
                vst1q_f32(xk + i + 4, vfmsq_f32(vld1q_f32(xk + i + 4), vld1q_f32(col + i + 4), vx));
            }
            for (; i + 3 < j; i += 4) vst1q_f32(xk + i, vfmsq_f32(vld1q_f32(xk + i), vld1q_f32(col + i), vx));
#endif
            for (; i < j; ++i) xk[i] -= col[i] * xj;
        } else if (sp == MXP_STORE_FP16) {
            const uint16_t *col = static_cast<const uint16_t *>(A_mem) + col_off;
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const float32x4_t vx = vdupq_n_f32(xj);
            for (; i + 7 < j; i += 8) {
                const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(col + i));
                vst1q_f32(xk + i + 0, vfmsq_f32(vld1q_f32(xk + i + 0), vcvt_f32_f16(vget_low_f16(h)),  vx));
                vst1q_f32(xk + i + 4, vfmsq_f32(vld1q_f32(xk + i + 4), vcvt_f32_f16(vget_high_f16(h)), vx));
            }
            for (; i + 3 < j; i += 4) {
                const float16x4_t h = vreinterpret_f16_u16(vld1_u16(col + i));
                vst1q_f32(xk + i, vfmsq_f32(vld1q_f32(xk + i), vcvt_f32_f16(h), vx));
            }
#endif
            for (; i < j; ++i) xk[i] -= mxp_f16_bits_to_f32(col[i]) * xj;
        } else {
            const uint16_t *col = static_cast<const uint16_t *>(A_mem) + col_off;
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vx = vdupq_n_f32(xj);
            for (; i + 7 < j; i += 8) {
                const uint16x8_t u = vld1q_u16(col + i);
                vst1q_f32(xk + i + 0, vfmsq_f32(vld1q_f32(xk + i + 0), vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16)), vx));
                vst1q_f32(xk + i + 4, vfmsq_f32(vld1q_f32(xk + i + 4), vreinterpretq_f32_u32(vshll_high_n_u16(u, 16)),          vx));
            }
            for (; i + 3 < j; i += 4) {
                const uint16x4_t u = vld1_u16(col + i);
                vst1q_f32(xk + i, vfmsq_f32(vld1q_f32(xk + i), vreinterpretq_f32_u32(vshll_n_u16(u, 16)), vx));
            }
#endif
            for (; i < j; ++i) xk[i] -= mxp_bf16_bits_to_f32(col[i]) * xj;
        }
    }
    return 0;
}

static inline int mxp_arena_diag_fwd_lower(
    int k, int kb, const void *A_mem, size_t ld, MxpStorePrec sp, const float *diag_f32, float *xf) {
    float *xk = xf + k;
    for (int j = 0; j < kb; ++j) {
        const size_t col_off = static_cast<size_t>(k + j) * ld + static_cast<size_t>(k);
        const float diag = diag_f32
            ? diag_f32[k + j]
            : mxp_load_elem_f32(A_mem, col_off + static_cast<size_t>(j), sp);
        if (!std::isfinite(diag) || !(diag > 0.0f)) return 1;
        const float xj = xk[j] / diag;
        if (!std::isfinite(xj)) return 1;
        xk[j] = xj;
        if (sp == MXP_STORE_FP32) {
            const float *col = static_cast<const float *>(A_mem) + col_off;
            int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vx = vdupq_n_f32(xj);
            for (; i + 7 < kb; i += 8) {
                vst1q_f32(xk + i + 0, vfmsq_f32(vld1q_f32(xk + i + 0), vld1q_f32(col + i + 0), vx));
                vst1q_f32(xk + i + 4, vfmsq_f32(vld1q_f32(xk + i + 4), vld1q_f32(col + i + 4), vx));
            }
            for (; i + 3 < kb; i += 4) vst1q_f32(xk + i, vfmsq_f32(vld1q_f32(xk + i), vld1q_f32(col + i), vx));
#endif
            for (; i < kb; ++i) xk[i] -= col[i] * xj;
        } else if (sp == MXP_STORE_FP16) {
            const uint16_t *col = static_cast<const uint16_t *>(A_mem) + col_off;
            int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const float32x4_t vx = vdupq_n_f32(xj);
            for (; i + 7 < kb; i += 8) {
                const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(col + i));
                vst1q_f32(xk + i + 0, vfmsq_f32(vld1q_f32(xk + i + 0), vcvt_f32_f16(vget_low_f16(h)),  vx));
                vst1q_f32(xk + i + 4, vfmsq_f32(vld1q_f32(xk + i + 4), vcvt_f32_f16(vget_high_f16(h)), vx));
            }
            for (; i + 3 < kb; i += 4) {
                const float16x4_t h = vreinterpret_f16_u16(vld1_u16(col + i));
                vst1q_f32(xk + i, vfmsq_f32(vld1q_f32(xk + i), vcvt_f32_f16(h), vx));
            }
#endif
            for (; i < kb; ++i) xk[i] -= mxp_f16_bits_to_f32(col[i]) * xj;
        } else {
            const uint16_t *col = static_cast<const uint16_t *>(A_mem) + col_off;
            int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vx = vdupq_n_f32(xj);
            for (; i + 7 < kb; i += 8) {
                const uint16x8_t u = vld1q_u16(col + i);
                vst1q_f32(xk + i + 0, vfmsq_f32(vld1q_f32(xk + i + 0), vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16)), vx));
                vst1q_f32(xk + i + 4, vfmsq_f32(vld1q_f32(xk + i + 4), vreinterpretq_f32_u32(vshll_high_n_u16(u, 16)),          vx));
            }
            for (; i + 3 < kb; i += 4) {
                const uint16x4_t u = vld1_u16(col + i);
                vst1q_f32(xk + i, vfmsq_f32(vld1q_f32(xk + i), vreinterpretq_f32_u32(vshll_n_u16(u, 16)), vx));
            }
#endif
            for (; i < kb; ++i) xk[i] -= mxp_bf16_bits_to_f32(col[i]) * xj;
        }
    }
    return 0;
}

static inline int mxp_arena_diag_bwd_lower_trans(
    int k, int kb, const void *A_mem, size_t ld, MxpStorePrec sp, const float *diag_f32, float *xf) {
    float *xk = xf + k;
    for (int j = kb - 1; j >= 0; --j) {
        const size_t col_off = static_cast<size_t>(k + j) * ld + static_cast<size_t>(k);
        float dot = 0.0f;
        if (sp == MXP_STORE_FP32) {
            const float *col = static_cast<const float *>(A_mem) + col_off;
            int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            float32x4_t va0 = vdupq_n_f32(0.0f), va1 = vdupq_n_f32(0.0f);
            for (; i + 7 < kb; i += 8) {
                va0 = vfmaq_f32(va0, vld1q_f32(col + i + 0), vld1q_f32(xk + i + 0));
                va1 = vfmaq_f32(va1, vld1q_f32(col + i + 4), vld1q_f32(xk + i + 4));
            }
            for (; i + 3 < kb; i += 4) va0 = vfmaq_f32(va0, vld1q_f32(col + i), vld1q_f32(xk + i));
            dot = vaddvq_f32(vaddq_f32(va0, va1));
#endif
            for (; i < kb; ++i) dot = std::fmaf(col[i], xk[i], dot);
        } else if (sp == MXP_STORE_FP16) {
            const uint16_t *col = static_cast<const uint16_t *>(A_mem) + col_off;
            int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            float32x4_t va0 = vdupq_n_f32(0.0f), va1 = vdupq_n_f32(0.0f);
            for (; i + 7 < kb; i += 8) {
                const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(col + i));
                va0 = vfmaq_f32(va0, vcvt_f32_f16(vget_low_f16(h)),  vld1q_f32(xk + i + 0));
                va1 = vfmaq_f32(va1, vcvt_f32_f16(vget_high_f16(h)), vld1q_f32(xk + i + 4));
            }
            for (; i + 3 < kb; i += 4) {
                const float16x4_t h = vreinterpret_f16_u16(vld1_u16(col + i));
                va0 = vfmaq_f32(va0, vcvt_f32_f16(h), vld1q_f32(xk + i));
            }
            dot = vaddvq_f32(vaddq_f32(va0, va1));
#endif
            for (; i < kb; ++i) dot = std::fmaf(mxp_f16_bits_to_f32(col[i]), xk[i], dot);
        } else {
            const uint16_t *col = static_cast<const uint16_t *>(A_mem) + col_off;
            int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            float32x4_t va0 = vdupq_n_f32(0.0f), va1 = vdupq_n_f32(0.0f);
            for (; i + 7 < kb; i += 8) {
                const uint16x8_t u = vld1q_u16(col + i);
                va0 = vfmaq_f32(va0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16)), vld1q_f32(xk + i + 0));
                va1 = vfmaq_f32(va1, vreinterpretq_f32_u32(vshll_high_n_u16(u, 16)),          vld1q_f32(xk + i + 4));
            }
            for (; i + 3 < kb; i += 4) {
                const uint16x4_t u = vld1_u16(col + i);
                va0 = vfmaq_f32(va0, vreinterpretq_f32_u32(vshll_n_u16(u, 16)), vld1q_f32(xk + i));
            }
            dot = vaddvq_f32(vaddq_f32(va0, va1));
#endif
            for (; i < kb; ++i) dot = std::fmaf(mxp_bf16_bits_to_f32(col[i]), xk[i], dot);
        }
        const float diag = diag_f32
            ? diag_f32[k + j]
            : mxp_load_elem_f32(A_mem, col_off + static_cast<size_t>(j), sp);
        if (!std::isfinite(diag) || !(diag > 0.0f)) return 1;
        const float xj = (xk[j] - dot) / diag;
        if (!std::isfinite(xj)) return 1;
        xk[j] = xj;
    }
    return 0;
}

/* Single-launch persistent-team triangular solve with Lazy Column-Partitioned
 * Streaming + lock-free 2-column atomic work-stealing (auto-balances 6 Super + 12 Perf!). */
struct MxpTriSolveTeamCtx {
    int N;
    int solve_blk;
    int solve_chunk;
    const void *A_mem;
    const float *diag_f32;
    size_t ld;
    MxpStorePrec sp;
    float *xf;
    float *acc_buf;
    size_t acc_stride;
    bool is_chol;
    bool col_stream;
    int expected_workers;
    int super_cnt;
    int super_w;
    int failed;
    bool completed = false;
    alignas(128) std::atomic<int> next_col{0};
    MxpTeamBarrier bar;
};

static void mxp_trisolve_team_worker(int tid, int nthreads, void *opaque) {
    MxpTriSolveTeamCtx *ctx = static_cast<MxpTriSolveTeamCtx *>(opaque);
    if (nthreads != ctx->expected_workers) return;
    const int N = ctx->N;
    const int sb = ctx->solve_blk;
    const int sch = ctx->solve_chunk;
    const void *A_mem = ctx->A_mem;
    const float *diag_f32 = ctx->diag_f32;
    const size_t ld = ctx->ld;
    const MxpStorePrec sp = ctx->sp;
    float *xf = ctx->xf;
    int local_sense = 0;

    if (ctx->col_stream && ctx->acc_buf) {
        float *my_acc = ctx->acc_buf + static_cast<size_t>(tid) * ctx->acc_stride;
        /* Forward solve: L * y = x (atomic 4-col work-stealing + L1D-tiled 4-col NEON + lazy reduce) */
        std::memset(my_acc, 0, static_cast<size_t>(N) * sizeof(float));
        for (int k = 0; k < N; k += sb) {
            const int kb = std::min(sb, N - k);
            if (tid == 0) {
                if (k > 0) {
                    mxp_reduce_sub_slice_f32(k, kb, nthreads, ctx->acc_buf, ctx->acc_stride, xf);
                }
                const int rc = ctx->is_chol
                    ? mxp_arena_diag_fwd_lower(k, kb, A_mem, ld, sp, diag_f32, xf)
                    : mxp_arena_diag_fwd_unit(k, kb, A_mem, ld, sp, xf);
                if (rc != 0) ctx->failed = 1;
                ctx->next_col.store(k, std::memory_order_relaxed);
            }
            ctx->bar.wait(local_sense);
            if (ctx->failed) return;
            if (k + kb < N) {
                for (;;) {
                    const int c0 = ctx->next_col.fetch_add(sch, std::memory_order_relaxed);
                    if (c0 >= k + kb) break;
                    const int c1 = std::min(c0 + sch, k + kb);
                    mxp_arena_gemv_add_range(k + kb, N, c0, c1, A_mem, ld, sp, xf, my_acc);
                }
                ctx->bar.wait(local_sense);
            }
        }

        /* All workers must finish reading the last forward block's status. */
        ctx->bar.wait(local_sense);
        if (!ctx->is_chol) {
            /* Backward solve (LU): U * z = y (atomic 4-col work-stealing + L1D-tiled 4-col NEON) */
            std::memset(my_acc, 0, static_cast<size_t>(N) * sizeof(float));
            for (int k_end = N; k_end > 0; ) {
                const int k = std::max(0, k_end - sb);
                const int kb = k_end - k;
                if (tid == 0) {
                    if (k_end < N) {
                        mxp_reduce_sub_slice_f32(k, kb, nthreads, ctx->acc_buf, ctx->acc_stride, xf);
                    }
                    if (mxp_arena_diag_bwd_upper(k, kb, A_mem, ld, sp, diag_f32, xf) != 0) ctx->failed = 1;
                    ctx->next_col.store(k, std::memory_order_relaxed);
                }
                ctx->bar.wait(local_sense);
                if (ctx->failed) return;
                if (k > 0) {
                    for (;;) {
                        const int c0 = ctx->next_col.fetch_add(sch, std::memory_order_relaxed);
                        if (c0 >= k_end) break;
                        const int c1 = std::min(c0 + sch, k_end);
                        mxp_arena_gemv_add_range(0, k, c0, c1, A_mem, ld, sp, xf, my_acc);
                    }
                    ctx->bar.wait(local_sense);
                }
                k_end = k;
            }
        } else {
            /* Backward solve (Cholesky): L^T * z = y (atomic 4-col fused dot work-stealing!) */
            for (int k_end = N; k_end > 0; ) {
                const int k = std::max(0, k_end - sb);
                const int kb = k_end - k;
                if (k_end < N) {
                    for (;;) {
                        const int c0 = ctx->next_col.fetch_add(sch, std::memory_order_relaxed);
                        if (c0 >= k_end) break;
                        const int c1 = std::min(c0 + sch, k_end);
                        mxp_arena_trans_dot_range(c0, c1, k_end, N, A_mem, ld, sp, xf, xf);
                    }
                    ctx->bar.wait(local_sense);
                }
                if (tid == 0) {
                    if (mxp_arena_diag_bwd_lower_trans(k, kb, A_mem, ld, sp, diag_f32, xf) != 0) ctx->failed = 1;
                    if (k > 0) ctx->next_col.store(std::max(0, k - sb), std::memory_order_relaxed);
                }
                ctx->bar.wait(local_sense);
                if (ctx->failed) return;
                k_end = k;
            }
        }
        if (tid == 0) ctx->completed = true;
        return;
    }

    /* Classic row-partitioned fallback (OZAKI_MXP_TRISOLVE_COL=0) */
    for (int k = 0; k < N; k += sb) {
        const int kb = std::min(sb, N - k);
        if (tid == 0) {
            const int rc = ctx->is_chol
                ? mxp_arena_diag_fwd_lower(k, kb, A_mem, ld, sp, diag_f32, xf)
                : mxp_arena_diag_fwd_unit(k, kb, A_mem, ld, sp, xf);
            if (rc != 0) ctx->failed = 1;
        }
        ctx->bar.wait(local_sense);
        if (ctx->failed) return;
        if (k + kb < N) {
            int r0 = 0, r1 = 0;
            mxp_weighted_range(k + kb, N, tid, nthreads, 64, ctx->super_cnt, ctx->super_w, r0, r1);
            mxp_arena_gemv_sub_range(r0, r1, k, k + kb, A_mem, ld, sp, xf, xf);
            ctx->bar.wait(local_sense);
        }
    }

    ctx->bar.wait(local_sense);
    if (!ctx->is_chol) {
        for (int k_end = N; k_end > 0; ) {
            const int k = std::max(0, k_end - sb);
            const int kb = k_end - k;
            if (tid == 0) {
                if (mxp_arena_diag_bwd_upper(k, kb, A_mem, ld, sp, diag_f32, xf) != 0) ctx->failed = 1;
            }
            ctx->bar.wait(local_sense);
            if (ctx->failed) return;
            if (k > 0) {
                int r0 = 0, r1 = 0;
                mxp_weighted_range(0, k, tid, nthreads, 64, ctx->super_cnt, ctx->super_w, r0, r1);
                mxp_arena_gemv_sub_range(r0, r1, k, k_end, A_mem, ld, sp, xf, xf);
                ctx->bar.wait(local_sense);
            }
            k_end = k;
        }
    } else {
        for (int k_end = N; k_end > 0; ) {
            const int k = std::max(0, k_end - sb);
            const int kb = k_end - k;
            if (k_end < N) {
                int c0 = 0, c1 = 0;
                mxp_weighted_range(k, k_end, tid, nthreads, 4, ctx->super_cnt, ctx->super_w, c0, c1);
                mxp_arena_trans_dot_range(c0, c1, k_end, N, A_mem, ld, sp, xf, xf);
                ctx->bar.wait(local_sense);
            }
            if (tid == 0) {
                if (mxp_arena_diag_bwd_lower_trans(k, kb, A_mem, ld, sp, diag_f32, xf) != 0) ctx->failed = 1;
            }
            ctx->bar.wait(local_sense);
            if (ctx->failed) return;
            k_end = k;
        }
    }
    if (tid == 0) ctx->completed = true;
}

/* GCD-safe per-block workers for non-SME systems (M2): NEVER use spin-barriers on GCD! */
struct MxpArenaGemvSubCtx {
    int r_start;
    int r_end;
    int c_start;
    int c_end;
    const void *A_mem;
    size_t ld;
    MxpStorePrec sp;
    const float *x;
    float *y;
};

static void mxp_arena_gemv_sub_worker(int tid, int nthreads, void *opaque) {
    const MxpArenaGemvSubCtx *ctx = static_cast<const MxpArenaGemvSubCtx *>(opaque);
    int r0 = 0, r1 = 0;
    mxp_align_range(ctx->r_start, ctx->r_end, tid, nthreads, 64, r0, r1);
    mxp_arena_gemv_sub_range(r0, r1, ctx->c_start, ctx->c_end, ctx->A_mem, ctx->ld, ctx->sp, ctx->x, ctx->y);
}

static void mxp_arena_gemv_sub_gcd(
    int r_start, int r_end, int c_start, int c_end,
    const void *A_mem, size_t ld, MxpStorePrec sp, const float *x, float *y) {
    const int nrows = r_end - r_start;
    const int ncols = c_end - c_start;
    if (nrows <= 0 || ncols <= 0) return;
    if (static_cast<uint64_t>(nrows) * static_cast<uint64_t>(ncols) >= 32768ULL && nrows >= 256) {
        MxpArenaGemvSubCtx ctx = {r_start, r_end, c_start, c_end, A_mem, ld, sp, x, y};
        mxp_run_team_or_gcd(kMxpAllTeamMax, mxp_arena_gemv_sub_worker, &ctx);
    } else {
        mxp_arena_gemv_sub_range(r_start, r_end, c_start, c_end, A_mem, ld, sp, x, y);
    }
}

struct MxpArenaTransDotCtx {
    int k0;
    int k1;
    int r_start;
    int N;
    const void *A_mem;
    size_t ld;
    MxpStorePrec sp;
    const float *x;
    float *y;
};

static void mxp_arena_trans_dot_worker(int tid, int nthreads, void *opaque) {
    const MxpArenaTransDotCtx *ctx = static_cast<const MxpArenaTransDotCtx *>(opaque);
    const int nb = ctx->k1 - ctx->k0;
    const int c0 = ctx->k0 + (nb * tid) / nthreads;
    const int c1 = ctx->k0 + (nb * (tid + 1)) / nthreads;
    mxp_arena_trans_dot_range(c0, c1, ctx->r_start, ctx->N, ctx->A_mem, ctx->ld, ctx->sp, ctx->x, ctx->y);
}

struct MxpGpuTrisolveCtx {
    const ozaki_metal_zgemm_runtime_t *rt = nullptr;
    const MxpMetalPipelines *pipes = nullptr;
    id<MTLBuffer> buf_x = nil;
    id<MTLBuffer> buf_bad = nil;
    bool enabled = false;
};

static inline int mxp_choose_gpu_trsv_block(void) {
    const int env_b = mxp_parse_pos_env_int("OZAKI_MXP_GPU_TRSV_BLK", 32, 256);
    if (env_b > 0) return env_b;
    return 256;
}

/* Single-Command-Buffer Metal 4 GPU Triangular Solver (FP32 / FP16 / BF16).
 * Returns: 0=ok, 1=singular/non-finite/non-SPD, -1=unavailable (caller falls back to CPU). */
static int mxp_gpu_trisolve_arena(
    const MxpGpuTrisolveCtx &gctx,
    int N, const MxpArena &arena, const int *ipiv, double *x, bool is_chol) {
    if (!gctx.enabled || !gctx.rt || !gctx.pipes || !gctx.buf_x || !gctx.buf_bad || !arena.buf) {
        return -1;
    }
    const MxpMetalPipelines &pipes = *gctx.pipes;
    id<MTLComputePipelineState> pso_fwd = nil;
    id<MTLComputePipelineState> pso_bwd_u = nil;
    id<MTLComputePipelineState> pso_bwd_lt = nil;
    id<MTLComputePipelineState> pso_gemv = nil;
    id<MTLComputePipelineState> pso_tdot = nil;
    if (arena.store_prec == MXP_STORE_FP32) {
        pso_fwd = pipes.pso_trsv_diag_fwd_f32;
        pso_bwd_u = pipes.pso_trsv_diag_bwd_u_f32;
        pso_bwd_lt = pipes.pso_trsv_diag_bwd_lt_f32;
        pso_gemv = pipes.pso_trsv_gemv_sub_f32;
        pso_tdot = pipes.pso_trsv_trans_dot_f32;
    } else if (arena.store_prec == MXP_STORE_FP16) {
        pso_fwd = pipes.pso_trsv_diag_fwd_f16;
        pso_bwd_u = pipes.pso_trsv_diag_bwd_u_f16;
        pso_bwd_lt = pipes.pso_trsv_diag_bwd_lt_f16;
        pso_gemv = pipes.pso_trsv_gemv_sub_f16;
        pso_tdot = pipes.pso_trsv_trans_dot_f16;
    } else {
        pso_fwd = pipes.pso_trsv_diag_fwd_bf16;
        pso_bwd_u = pipes.pso_trsv_diag_bwd_u_bf16;
        pso_bwd_lt = pipes.pso_trsv_diag_bwd_lt_bf16;
        pso_gemv = pipes.pso_trsv_gemv_sub_bf16;
        pso_tdot = pipes.pso_trsv_trans_dot_bf16;
    }
    if (!pso_fwd || !pso_gemv || (is_chol ? (!pso_bwd_lt || !pso_tdot) : !pso_bwd_u)) {
        return -1;
    }

    double max_x = 0.0;
    for (int i = 0; i < N; ++i) {
        const double v = x[i];
        if (!std::isfinite(v)) return 1;
        const double av = std::fabs(v);
        if (av > max_x) max_x = av;
    }
    if (max_x == 0.0) return 0;

    int ev = 0;
    (void)std::frexp(max_x, &ev);
    const double s_down = std::ldexp(1.0, -ev);
    const double s_up   = std::ldexp(1.0, ev);
    if (!std::isfinite(s_down) || !std::isfinite(s_up)) return 1;

    float *xf = static_cast<float *>(gctx.buf_x.contents);
    for (int i = 0; i < N; ++i) xf[i] = static_cast<float>(x[i] * s_down);
    if (!is_chol && ipiv) {
        for (int i = 0; i < N; ++i) {
            const int p = ipiv[i];
            if (p != i) {
                const float t = xf[i];
                xf[i] = xf[p];
                xf[p] = t;
            }
        }
    }
    uint32_t *bad_ptr = static_cast<uint32_t *>(gctx.buf_bad.contents);
    bad_ptr[0] = 0u;

    const int sb = mxp_choose_gpu_trsv_block();
    id<MTLBuffer> diag_bind = arena.buf_diag ? arena.buf_diag : gctx.buf_x;
    const int base_flags = (arena.buf_diag ? 2 : 0) | (is_chol ? 4 : 0);

    bool cb_ok = false;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [gctx.rt->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc) {
            /* Forward solve: L * y = x */
            for (int k = 0; k < N; k += sb) {
                const int kb = std::min(sb, N - k);
                ozaki_mxp_trsv_params_t tp = {
                    N, arena.ld, k, kb, 0, 0, base_flags | (is_chol ? 0 : 1), 0
                };
                [enc setComputePipelineState:pso_fwd];
                [enc setBuffer:arena.buf offset:0 atIndex:0];
                [enc setBuffer:gctx.buf_x offset:0 atIndex:1];
                [enc setBuffer:diag_bind offset:0 atIndex:2];
                [enc setBuffer:gctx.buf_bad offset:0 atIndex:3];
                [enc setBytes:&tp length:sizeof(tp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                const int r_start = k + kb;
                const int r_len = N - r_start;
                if (r_len > 0) {
                    tp.r_start = r_start;
                    tp.r_len = r_len;
                    [enc setComputePipelineState:pso_gemv];
                    [enc setBuffer:arena.buf offset:0 atIndex:0];
                    [enc setBuffer:gctx.buf_x offset:0 atIndex:1];
                    [enc setBuffer:gctx.buf_bad offset:0 atIndex:2];
                    [enc setBytes:&tp length:sizeof(tp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((r_len + 127) / 128), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }

            if (!is_chol) {
                /* Backward solve (LU): U * z = y */
                for (int k_end = N; k_end > 0; ) {
                    const int k = std::max(0, k_end - sb);
                    const int kb = k_end - k;
                    ozaki_mxp_trsv_params_t tp = {N, arena.ld, k, kb, 0, 0, base_flags, 0};
                    [enc setComputePipelineState:pso_bwd_u];
                    [enc setBuffer:arena.buf offset:0 atIndex:0];
                    [enc setBuffer:gctx.buf_x offset:0 atIndex:1];
                    [enc setBuffer:diag_bind offset:0 atIndex:2];
                    [enc setBuffer:gctx.buf_bad offset:0 atIndex:3];
                    [enc setBytes:&tp length:sizeof(tp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    if (k > 0) {
                        tp.r_start = 0;
                        tp.r_len = k;
                        [enc setComputePipelineState:pso_gemv];
                        [enc setBuffer:arena.buf offset:0 atIndex:0];
                        [enc setBuffer:gctx.buf_x offset:0 atIndex:1];
                        [enc setBuffer:gctx.buf_bad offset:0 atIndex:2];
                        [enc setBytes:&tp length:sizeof(tp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((k + 127) / 128), 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    k_end = k;
                }
            } else {
                /* Backward solve (Cholesky): L^T * z = y */
                for (int k_end = N; k_end > 0; ) {
                    const int k = std::max(0, k_end - sb);
                    const int kb = k_end - k;
                    ozaki_mxp_trsv_params_t tp = {N, arena.ld, k, kb, k_end, N - k_end, base_flags, 0};
                    if (k_end < N) {
                        [enc setComputePipelineState:pso_tdot];
                        [enc setBuffer:arena.buf offset:0 atIndex:0];
                        [enc setBuffer:gctx.buf_x offset:0 atIndex:1];
                        [enc setBuffer:gctx.buf_bad offset:0 atIndex:2];
                        [enc setBytes:&tp length:sizeof(tp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((kb + 1) / 2), 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [enc setComputePipelineState:pso_bwd_lt];
                    [enc setBuffer:arena.buf offset:0 atIndex:0];
                    [enc setBuffer:gctx.buf_x offset:0 atIndex:1];
                    [enc setBuffer:diag_bind offset:0 atIndex:2];
                    [enc setBuffer:gctx.buf_bad offset:0 atIndex:3];
                    [enc setBytes:&tp length:sizeof(tp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    k_end = k;
                }
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = (cb.status == MTLCommandBufferStatusCompleted);
        }
    }
    if (!cb_ok) return -1;
    if (bad_ptr[0] != 0u) return 1;

    for (int i = 0; i < N; ++i) {
        const double v = static_cast<double>(xf[i]) * s_up;
        if (!std::isfinite(v)) return 1;
        x[i] = v;
    }
    return 0;
}

static int mxp_trisolve_arena_dispatch(
    int N, const MxpArena &arena, const int *ipiv, double *x, bool is_chol,
    std::vector<float> &trisolve_acc, const MxpGpuTrisolveCtx *gpu_trsv = nullptr) {
    if (gpu_trsv && gpu_trsv->enabled) {
        const int grc = mxp_gpu_trisolve_arena(*gpu_trsv, N, arena, ipiv, x, is_chol);
        if (grc >= 0) return grc;
    }
    /* Power-of-2 scale double vector -> float (overflow/underflow-immune!). */
    double max_x = 0.0;
    for (int i = 0; i < N; ++i) {
        const double v = x[i];
        if (!std::isfinite(v)) return 1;
        const double av = std::fabs(v);
        if (av > max_x) max_x = av;
    }
    if (max_x == 0.0) return 0;

    int ev = 0;
    (void)std::frexp(max_x, &ev);
    const double s_down = std::ldexp(1.0, -ev);
    const double s_up   = std::ldexp(1.0, ev);
    if (!std::isfinite(s_down) || !std::isfinite(s_up)) return 1;

    std::vector<float> xf(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        xf[static_cast<size_t>(i)] = static_cast<float>(x[i] * s_down);
    }
    if (!is_chol && ipiv) {
        for (int i = 0; i < N; ++i) {
            const int p = ipiv[i];
            if (p != i) {
                const float t = xf[static_cast<size_t>(i)];
                xf[static_cast<size_t>(i)] = xf[static_cast<size_t>(p)];
                xf[static_cast<size_t>(p)] = t;
            }
        }
    }

    const int sb = mxp_choose_solve_block(N);
    const size_t ld = static_cast<size_t>(arena.ld);
    const float *diag_f32 = arena.diag_f32();
    bool ran_team = false;
    if (ozaki_cpu_sme_neon_available()) {
        int sme = 0, neon = 0;
        ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
        const int nw = ozaki_cpu_limit_threads(std::clamp(sme + neon, 1, kMxpAllTeamMax));
        if (nw >= 2) {
            const bool col_stream = mxp_parse_bool_env("OZAKI_MXP_TRISOLVE_COL", N >= 1024);
            int acc_s = ozaki_mtl_round_up_i(N, 32);
            if (N >= 1024 && (acc_s & 255) == 0) acc_s += 32;
            const size_t acc_stride = static_cast<size_t>(std::max(acc_s, 32));
            if (col_stream && trisolve_acc.size() < static_cast<size_t>(nw) * acc_stride) {
                trisolve_acc.resize(static_cast<size_t>(nw) * acc_stride);
            }
            MxpTriSolveTeamCtx ctx;
            ctx.N = N;
            ctx.solve_blk = sb;
            ctx.solve_chunk = mxp_choose_solve_chunk();
            ctx.A_mem = arena.mem;
            ctx.diag_f32 = diag_f32;
            ctx.ld = ld;
            ctx.sp = arena.store_prec;
            ctx.xf = xf.data();
            ctx.acc_buf = col_stream ? trisolve_acc.data() : nullptr;
            ctx.acc_stride = acc_stride;
            ctx.is_chol = is_chol;
            ctx.col_stream = col_stream;
            ctx.expected_workers = nw;
            ctx.super_cnt = mxp_hw_perflevel0_cpus();
            ctx.super_w = mxp_super_weight();
            ctx.failed = 0;
            ctx.bar.init(nw);
            if (ozaki_sme_run_team(nw, mxp_trisolve_team_worker, &ctx) == 0) {
                if (ctx.failed) return 1;
                ran_team = ctx.completed;
            }
        }
    }

    if (!ran_team) {
        for (int k = 0; k < N; k += sb) {
            const int kb = std::min(sb, N - k);
            const int rc = is_chol
                ? mxp_arena_diag_fwd_lower(k, kb, arena.mem, ld, arena.store_prec, diag_f32, xf.data())
                : mxp_arena_diag_fwd_unit(k, kb, arena.mem, ld, arena.store_prec, xf.data());
            if (rc != 0) return 1;
            if (k + kb < N) {
                mxp_arena_gemv_sub_gcd(k + kb, N, k, k + kb, arena.mem, ld, arena.store_prec, xf.data(), xf.data());
            }
        }
        if (!is_chol) {
            for (int k_end = N; k_end > 0; ) {
                const int k = std::max(0, k_end - sb);
                const int kb = k_end - k;
                if (mxp_arena_diag_bwd_upper(k, kb, arena.mem, ld, arena.store_prec, diag_f32, xf.data()) != 0) return 1;
                if (k > 0) {
                    mxp_arena_gemv_sub_gcd(0, k, k, k_end, arena.mem, ld, arena.store_prec, xf.data(), xf.data());
                }
                k_end = k;
            }
        } else {
            for (int k_end = N; k_end > 0; ) {
                const int k = std::max(0, k_end - sb);
                const int kb = k_end - k;
                if (k_end < N) {
                    MxpArenaTransDotCtx ctx = {k, k_end, k_end, N, arena.mem, ld, arena.store_prec, xf.data(), xf.data()};
                    if (static_cast<uint64_t>(kb) * static_cast<uint64_t>(N - k_end) >= 32768ULL && kb >= 16) {
                        mxp_run_team_or_gcd(kMxpAllTeamMax, mxp_arena_trans_dot_worker, &ctx);
                    } else {
                        mxp_arena_trans_dot_range(k, k_end, k_end, N, arena.mem, ld, arena.store_prec, xf.data(), xf.data());
                    }
                }
                if (mxp_arena_diag_bwd_lower_trans(k, kb, arena.mem, ld, arena.store_prec, diag_f32, xf.data()) != 0) return 1;
                k_end = k;
            }
        }
    }

    for (int i = 0; i < N; ++i) {
        const double v = static_cast<double>(xf[static_cast<size_t>(i)]) * s_up;
        if (!std::isfinite(v)) return 1;
        x[i] = v;
    }
    return 0;
}

/* Solve U * L * x = P * b in-place on double vector x (reading arena FP32/FP16/BF16). */
static int mxp_sgetrs_f64_vec(
    int N, const MxpArena &arena, const int *ipiv, double *x,
    std::vector<float> &trisolve_acc, const MxpGpuTrisolveCtx *gpu_trsv) {
    const size_t ld_sz = static_cast<size_t>(arena.ld);
    if (N >= 512 || (gpu_trsv && gpu_trsv->enabled)) {
        return mxp_trisolve_arena_dispatch(N, arena, ipiv, x, false, trisolve_acc, gpu_trsv);
    }
    const float *diag_f32 = arena.diag_f32();
    for (int i = 0; i < N; ++i) {
        const int p = ipiv[i];
        if (p != i) {
            const double t = x[i];
            x[i] = x[p];
            x[p] = t;
        }
    }
    for (int j = 0; j < N; ++j) {
        const double xj = x[j];
        if (xj == 0.0) continue;
        const size_t col_off = static_cast<size_t>(j) * ld_sz;
        for (int i = j + 1; i < N; ++i) {
            x[i] -= static_cast<double>(mxp_load_elem_f32(arena.mem, col_off + static_cast<size_t>(i), arena.store_prec)) * xj;
        }
    }
    for (int j = N - 1; j >= 0; --j) {
        const size_t col_off = static_cast<size_t>(j) * ld_sz;
        const double diag = diag_f32
            ? static_cast<double>(diag_f32[j])
            : static_cast<double>(mxp_load_elem_f32(arena.mem, col_off + static_cast<size_t>(j), arena.store_prec));
        if (!std::isfinite(diag) || diag == 0.0) return 1;
        const double xj = x[j] / diag;
        if (!std::isfinite(xj)) return 1;
        x[j] = xj;
        for (int i = 0; i < j; ++i) {
            x[i] -= static_cast<double>(mxp_load_elem_f32(arena.mem, col_off + static_cast<size_t>(i), arena.store_prec)) * xj;
        }
    }
    return 0;
}

/* Solve L * L^T * x = b in-place on double vector x (reading lower arena FP32/FP16/BF16). */
static int mxp_spotrs_f64_vec(
    int N, const MxpArena &arena, double *x,
    std::vector<float> &trisolve_acc, const MxpGpuTrisolveCtx *gpu_trsv) {
    const size_t ld_sz = static_cast<size_t>(arena.ld);
    if (N >= 512 || (gpu_trsv && gpu_trsv->enabled)) {
        return mxp_trisolve_arena_dispatch(N, arena, nullptr, x, true, trisolve_acc, gpu_trsv);
    }
    const float *diag_f32 = arena.diag_f32();
    for (int j = 0; j < N; ++j) {
        const size_t col_off = static_cast<size_t>(j) * ld_sz;
        const double diag = diag_f32
            ? static_cast<double>(diag_f32[j])
            : static_cast<double>(mxp_load_elem_f32(arena.mem, col_off + static_cast<size_t>(j), arena.store_prec));
        if (!std::isfinite(diag) || !(diag > 0.0)) return 1;
        const double xj = x[j] / diag;
        if (!std::isfinite(xj)) return 1;
        x[j] = xj;
        for (int i = j + 1; i < N; ++i) {
            x[i] -= static_cast<double>(mxp_load_elem_f32(arena.mem, col_off + static_cast<size_t>(i), arena.store_prec)) * xj;
        }
    }
    for (int j = N - 1; j >= 0; --j) {
        const size_t col_off = static_cast<size_t>(j) * ld_sz;
        double s = x[j];
        for (int i = j + 1; i < N; ++i) {
            s -= static_cast<double>(mxp_load_elem_f32(arena.mem, col_off + static_cast<size_t>(i), arena.store_prec)) * x[i];
        }
        const double diag = diag_f32
            ? static_cast<double>(diag_f32[j])
            : static_cast<double>(mxp_load_elem_f32(arena.mem, col_off + static_cast<size_t>(j), arena.store_prec));
        if (!std::isfinite(diag) || !(diag > 0.0)) return 1;
        const double xj = s / diag;
        if (!std::isfinite(xj)) return 1;
        x[j] = xj;
    }
    return 0;
}

/* ---- True FP64 TLB-Hot & L1D-Hot Matvec (General & Symmetric Lower-Only) ---- */
struct MxpGemvF64Ctx {
    int N;
    const double *A;
    size_t lda;
    const double *x;
    double *partials;
    size_t p_stride;
    double *y;
    int nw_used;
    int super_cnt;
    int super_w;
    bool fuse_reduce;
    bool completed = false;
    alignas(128) std::atomic<int> next_col{0};
    MxpTeamBarrier bar;
};

static void mxp_gemv_reduce_range(
    int r0, int r1, int nw, const double *partials, size_t p_stride, double *y) {
    if (r0 >= r1) return;
    int i = r0;
#if defined(__APPLE__) && defined(__aarch64__)
    for (; i + 3 < r1; i += 4) {
        float64x2_t s0 = vld1q_f64(partials + i);
        float64x2_t s1 = vld1q_f64(partials + i + 2);
        for (int t = 1; t < nw; ++t) {
            const double *pt = partials + static_cast<size_t>(t) * p_stride;
            s0 = vaddq_f64(s0, vld1q_f64(pt + i));
            s1 = vaddq_f64(s1, vld1q_f64(pt + i + 2));
        }
        vst1q_f64(y + i,     s0);
        vst1q_f64(y + i + 2, s1);
    }
    for (; i + 1 < r1; i += 2) {
        float64x2_t s0 = vld1q_f64(partials + i);
        for (int t = 1; t < nw; ++t) {
            s0 = vaddq_f64(s0, vld1q_f64(partials + static_cast<size_t>(t) * p_stride + i));
        }
        vst1q_f64(y + i, s0);
    }
#endif
    for (; i < r1; ++i) {
        double s = partials[i];
        for (int t = 1; t < nw; ++t) s += partials[static_cast<size_t>(t) * p_stride + i];
        y[i] = s;
    }
}

static void mxp_gemv_general_col_f64_worker(int tid, int nthreads, void *opaque) {
    MxpGemvF64Ctx *ctx = static_cast<MxpGemvF64Ctx *>(opaque);
    if (ctx->fuse_reduce && nthreads != ctx->nw_used) return;
    const int N = ctx->N;
    const size_t n_sz = static_cast<size_t>(N);
    const size_t lda = ctx->lda;
    double *yc = ctx->partials + static_cast<size_t>(tid) * ctx->p_stride;
    std::memset(yc, 0, n_sz * sizeof(double));
    const double *xc = ctx->x;

    /* L1D-tiled (rb += 2048 -> 16 KB yc hot in L1D!) 4-column fused FP64 streaming with
     * lock-free chunk claiming: eliminates 128KB L1D thrash on Perf cores & 4x cuts yc RMW! */
    const int chunk = (N >= 2048) ? 16 : 8;
    for (;;) {
        const int j0 = ctx->next_col.fetch_add(chunk, std::memory_order_relaxed);
        if (j0 >= N) break;
        const int j1 = std::min(j0 + chunk, N);
        for (int rb = 0; rb < N; rb += 2048) {
            const int re = std::min(rb + 2048, N);
            int j = j0;
            for (; j + 3 < j1; j += 4) {
                const double x0 = xc[j + 0], x1 = xc[j + 1], x2 = xc[j + 2], x3 = xc[j + 3];
                const double *c0 = ctx->A + static_cast<size_t>(j + 0) * lda;
                const double *c1 = c0 + lda, *c2 = c1 + lda, *c3 = c2 + lda;
                int i = rb;
#if defined(__APPLE__) && defined(__aarch64__)
                const float64x2_t vx0 = vdupq_n_f64(x0), vx1 = vdupq_n_f64(x1);
                const float64x2_t vx2 = vdupq_n_f64(x2), vx3 = vdupq_n_f64(x3);
                for (; i + 7 < re; i += 8) {
                    float64x2_t y0 = vld1q_f64(yc + i + 0), y1 = vld1q_f64(yc + i + 2);
                    float64x2_t y2 = vld1q_f64(yc + i + 4), y3 = vld1q_f64(yc + i + 6);
                    y0 = vfmaq_f64(y0, vld1q_f64(c0 + i + 0), vx0); y1 = vfmaq_f64(y1, vld1q_f64(c0 + i + 2), vx0);
                    y2 = vfmaq_f64(y2, vld1q_f64(c0 + i + 4), vx0); y3 = vfmaq_f64(y3, vld1q_f64(c0 + i + 6), vx0);
                    y0 = vfmaq_f64(y0, vld1q_f64(c1 + i + 0), vx1); y1 = vfmaq_f64(y1, vld1q_f64(c1 + i + 2), vx1);
                    y2 = vfmaq_f64(y2, vld1q_f64(c1 + i + 4), vx1); y3 = vfmaq_f64(y3, vld1q_f64(c1 + i + 6), vx1);
                    y0 = vfmaq_f64(y0, vld1q_f64(c2 + i + 0), vx2); y1 = vfmaq_f64(y1, vld1q_f64(c2 + i + 2), vx2);
                    y2 = vfmaq_f64(y2, vld1q_f64(c2 + i + 4), vx2); y3 = vfmaq_f64(y3, vld1q_f64(c2 + i + 6), vx2);
                    y0 = vfmaq_f64(y0, vld1q_f64(c3 + i + 0), vx3); y1 = vfmaq_f64(y1, vld1q_f64(c3 + i + 2), vx3);
                    y2 = vfmaq_f64(y2, vld1q_f64(c3 + i + 4), vx3); y3 = vfmaq_f64(y3, vld1q_f64(c3 + i + 6), vx3);
                    vst1q_f64(yc + i + 0, y0); vst1q_f64(yc + i + 2, y1);
                    vst1q_f64(yc + i + 4, y2); vst1q_f64(yc + i + 6, y3);
                }
                for (; i + 1 < re; i += 2) {
                    float64x2_t y0 = vld1q_f64(yc + i);
                    y0 = vfmaq_f64(y0, vld1q_f64(c0 + i), vx0);
                    y0 = vfmaq_f64(y0, vld1q_f64(c1 + i), vx1);
                    y0 = vfmaq_f64(y0, vld1q_f64(c2 + i), vx2);
                    y0 = vfmaq_f64(y0, vld1q_f64(c3 + i), vx3);
                    vst1q_f64(yc + i, y0);
                }
#endif
                for (; i < re; ++i) {
                    yc[i] = std::fma(c3[i], x3, std::fma(c2[i], x2, std::fma(c1[i], x1, std::fma(c0[i], x0, yc[i]))));
                }
            }
            for (; j < j1; ++j) {
                const double xj = xc[j];
                if (xj == 0.0) continue;
                const double *col = ctx->A + static_cast<size_t>(j) * lda;
                int i = rb;
#if defined(__APPLE__) && defined(__aarch64__)
                const float64x2_t vx = vdupq_n_f64(xj);
                for (; i + 3 < re; i += 4) {
                    vst1q_f64(yc + i + 0, vfmaq_f64(vld1q_f64(yc + i + 0), vld1q_f64(col + i + 0), vx));
                    vst1q_f64(yc + i + 2, vfmaq_f64(vld1q_f64(yc + i + 2), vld1q_f64(col + i + 2), vx));
                }
                for (; i + 1 < re; i += 2) {
                    vst1q_f64(yc + i, vfmaq_f64(vld1q_f64(yc + i), vld1q_f64(col + i), vx));
                }
#endif
                for (; i < re; ++i) yc[i] = std::fma(col[i], xj, yc[i]);
            }
        }
    }

    if (ctx->fuse_reduce) {
        int local_sense = 0;
        ctx->bar.wait(local_sense);
        int r0 = 0, r1 = 0;
        mxp_weighted_range(0, N, tid, nthreads, 16, ctx->super_cnt, ctx->super_w, r0, r1);
        mxp_gemv_reduce_range(r0, r1, nthreads, ctx->partials, ctx->p_stride, ctx->y);
        if (tid == 0) ctx->completed = true;
    }
}

static void mxp_gemv_sym_lower_f64_worker(int tid, int nthreads, void *opaque) {
    MxpGemvF64Ctx *ctx = static_cast<MxpGemvF64Ctx *>(opaque);
    if (ctx->fuse_reduce && nthreads != ctx->nw_used) return;
    const int N = ctx->N;
    const size_t n_sz = static_cast<size_t>(N);
    const size_t lda = ctx->lda;
    double *yc = ctx->partials + static_cast<size_t>(tid) * ctx->p_stride;
    std::memset(yc, 0, n_sz * sizeof(double));
    const double *xc = ctx->x;

    /* L1D-tiled (rb += 2048 -> 32 KB yc+xc hot in L1D!) 4-column fused lower-only symmetric
     * streaming with lock-free atomic work-stealing. NEVER reads strict upper i < j. */
    const int chunk = (N >= 2048) ? 16 : 8;
    double dots[16];
    for (;;) {
        const int j0 = ctx->next_col.fetch_add(chunk, std::memory_order_relaxed);
        if (j0 >= N) break;
        const int j1 = std::min(j0 + chunk, N);
        const int ccnt = j1 - j0;

        /* 1. Tiny chunk-diagonal triangle [j, j1) */
        for (int c = 0; c < ccnt; ++c) {
            const int j = j0 + c;
            const double *col = ctx->A + static_cast<size_t>(j) * lda;
            const double xj = xc[j];
            double dot = 0.0;
            for (int i = j + 1; i < j1; ++i) {
                const double aij = col[i];
                yc[i] = std::fma(aij, xj, yc[i]);
                dot = std::fma(aij, xc[i], dot);
            }
            dots[c] = dot;
        }

        /* 2. Rectangular lower strip [j1, N): L1D-tiled rb += 2048, 4 columns fused! */
        for (int rb = j1; rb < N; rb += 2048) {
            const int re = std::min(rb + 2048, N);
            int c = 0;
            for (; c + 3 < ccnt; c += 4) {
                const int j = j0 + c;
                const double *c0 = ctx->A + static_cast<size_t>(j + 0) * lda;
                const double *c1 = c0 + lda, *c2 = c1 + lda, *c3 = c2 + lda;
                const double x0 = xc[j + 0], x1 = xc[j + 1], x2 = xc[j + 2], x3 = xc[j + 3];
                double d0 = dots[c + 0], d1 = dots[c + 1], d2 = dots[c + 2], d3 = dots[c + 3];
                int i = rb;
#if defined(__APPLE__) && defined(__aarch64__)
                const float64x2_t vx0 = vdupq_n_f64(x0), vx1 = vdupq_n_f64(x1);
                const float64x2_t vx2 = vdupq_n_f64(x2), vx3 = vdupq_n_f64(x3);
                float64x2_t vd0 = vdupq_n_f64(0.0), vd1 = vdupq_n_f64(0.0);
                float64x2_t vd2 = vdupq_n_f64(0.0), vd3 = vdupq_n_f64(0.0);
                for (; i + 3 < re; i += 4) {
                    const float64x2_t xva = vld1q_f64(xc + i + 0);
                    const float64x2_t xvb = vld1q_f64(xc + i + 2);
                    float64x2_t yva = vld1q_f64(yc + i + 0);
                    float64x2_t yvb = vld1q_f64(yc + i + 2);
                    const float64x2_t a0a = vld1q_f64(c0 + i + 0), a0b = vld1q_f64(c0 + i + 2);
                    const float64x2_t a1a = vld1q_f64(c1 + i + 0), a1b = vld1q_f64(c1 + i + 2);
                    const float64x2_t a2a = vld1q_f64(c2 + i + 0), a2b = vld1q_f64(c2 + i + 2);
                    const float64x2_t a3a = vld1q_f64(c3 + i + 0), a3b = vld1q_f64(c3 + i + 2);
                    yva = vfmaq_f64(yva, a0a, vx0); yvb = vfmaq_f64(yvb, a0b, vx0);
                    vd0 = vfmaq_f64(vd0, a0a, xva); vd0 = vfmaq_f64(vd0, a0b, xvb);
                    yva = vfmaq_f64(yva, a1a, vx1); yvb = vfmaq_f64(yvb, a1b, vx1);
                    vd1 = vfmaq_f64(vd1, a1a, xva); vd1 = vfmaq_f64(vd1, a1b, xvb);
                    yva = vfmaq_f64(yva, a2a, vx2); yvb = vfmaq_f64(yvb, a2b, vx2);
                    vd2 = vfmaq_f64(vd2, a2a, xva); vd2 = vfmaq_f64(vd2, a2b, xvb);
                    yva = vfmaq_f64(yva, a3a, vx3); yvb = vfmaq_f64(yvb, a3b, vx3);
                    vd3 = vfmaq_f64(vd3, a3a, xva); vd3 = vfmaq_f64(vd3, a3b, xvb);
                    vst1q_f64(yc + i + 0, yva);
                    vst1q_f64(yc + i + 2, yvb);
                }
                for (; i + 1 < re; i += 2) {
                    const float64x2_t xva = vld1q_f64(xc + i);
                    float64x2_t yva = vld1q_f64(yc + i);
                    const float64x2_t a0 = vld1q_f64(c0 + i), a1 = vld1q_f64(c1 + i);
                    const float64x2_t a2 = vld1q_f64(c2 + i), a3 = vld1q_f64(c3 + i);
                    yva = vfmaq_f64(yva, a0, vx0); vd0 = vfmaq_f64(vd0, a0, xva);
                    yva = vfmaq_f64(yva, a1, vx1); vd1 = vfmaq_f64(vd1, a1, xva);
                    yva = vfmaq_f64(yva, a2, vx2); vd2 = vfmaq_f64(vd2, a2, xva);
                    yva = vfmaq_f64(yva, a3, vx3); vd3 = vfmaq_f64(vd3, a3, xva);
                    vst1q_f64(yc + i, yva);
                }
                d0 += vgetq_lane_f64(vd0, 0) + vgetq_lane_f64(vd0, 1);
                d1 += vgetq_lane_f64(vd1, 0) + vgetq_lane_f64(vd1, 1);
                d2 += vgetq_lane_f64(vd2, 0) + vgetq_lane_f64(vd2, 1);
                d3 += vgetq_lane_f64(vd3, 0) + vgetq_lane_f64(vd3, 1);
#endif
                for (; i < re; ++i) {
                    const double xi = xc[i];
                    const double a0 = c0[i], a1 = c1[i], a2 = c2[i], a3 = c3[i];
                    yc[i] = std::fma(a3, x3, std::fma(a2, x2, std::fma(a1, x1, std::fma(a0, x0, yc[i]))));
                    d0 = std::fma(a0, xi, d0); d1 = std::fma(a1, xi, d1);
                    d2 = std::fma(a2, xi, d2); d3 = std::fma(a3, xi, d3);
                }
                dots[c + 0] = d0; dots[c + 1] = d1; dots[c + 2] = d2; dots[c + 3] = d3;
            }
            for (; c < ccnt; ++c) {
                const int j = j0 + c;
                const double *col = ctx->A + static_cast<size_t>(j) * lda;
                const double xj = xc[j];
                double dot = dots[c];
                int i = rb;
#if defined(__APPLE__) && defined(__aarch64__)
                const float64x2_t vxj = vdupq_n_f64(xj);
                float64x2_t vd0 = vdupq_n_f64(0.0), vd1 = vdupq_n_f64(0.0);
                for (; i + 3 < re; i += 4) {
                    const float64x2_t a0 = vld1q_f64(col + i), a1 = vld1q_f64(col + i + 2);
                    vst1q_f64(yc + i,     vfmaq_f64(vld1q_f64(yc + i),     a0, vxj));
                    vst1q_f64(yc + i + 2, vfmaq_f64(vld1q_f64(yc + i + 2), a1, vxj));
                    vd0 = vfmaq_f64(vd0, a0, vld1q_f64(xc + i));
                    vd1 = vfmaq_f64(vd1, a1, vld1q_f64(xc + i + 2));
                }
                const float64x2_t vd = vaddq_f64(vd0, vd1);
                dot += vgetq_lane_f64(vd, 0) + vgetq_lane_f64(vd, 1);
#endif
                for (; i < re; ++i) {
                    const double aij = col[i];
                    yc[i] = std::fma(aij, xj, yc[i]);
                    dot = std::fma(aij, xc[i], dot);
                }
                dots[c] = dot;
            }
        }

        /* 3. Diagonal term + accumulate dots into yc[j] */
        for (int c = 0; c < ccnt; ++c) {
            const int j = j0 + c;
            const double diag = ctx->A[static_cast<size_t>(j) * lda + static_cast<size_t>(j)];
            yc[j] = std::fma(diag, xc[j], yc[j] + dots[c]);
        }
    }

    if (ctx->fuse_reduce) {
        int local_sense = 0;
        ctx->bar.wait(local_sense);
        int r0 = 0, r1 = 0;
        mxp_align_range(0, N, tid, nthreads, 16, r0, r1);
        mxp_gemv_reduce_range(r0, r1, nthreads, ctx->partials, ctx->p_stride, ctx->y);
        if (tid == 0) ctx->completed = true;
    }
}

static void mxp_gemv_reduce_worker(int tid, int nthreads, void *opaque) {
    const MxpGemvF64Ctx *ctx = static_cast<const MxpGemvF64Ctx *>(opaque);
    int r0 = 0, r1 = 0;
    mxp_align_range(0, ctx->N, tid, nthreads, 16, r0, r1);
    mxp_gemv_reduce_range(r0, r1, ctx->nw_used, ctx->partials, ctx->p_stride, ctx->y);
}

static void mxp_matvec_f64(
    int N, bool is_sym_lower, const double *A, int lda,
    const double *x, double *y, std::vector<double> &scratch_partials) {
    int p_stride_i = ozaki_mtl_round_up_i(N, 16);
    if (N >= 1024 && (p_stride_i & 127) == 0) p_stride_i += 16;
    const size_t p_stride = static_cast<size_t>(std::max(p_stride_i, 16));
    const int req_w = (N >= 256)
        ? ozaki_cpu_limit_threads(std::min(kMxpAllTeamMax, mxp_hw_ncpu())) : 1;
    if (scratch_partials.size() < static_cast<size_t>(req_w) * p_stride) {
        scratch_partials.resize(static_cast<size_t>(req_w) * p_stride);
    }

    MxpGemvF64Ctx ctx;
    ctx.N = N;
    ctx.A = A;
    ctx.lda = static_cast<size_t>(lda);
    ctx.x = x;
    ctx.partials = scratch_partials.data();
    ctx.p_stride = p_stride;
    ctx.y = y;
    ctx.nw_used = 1;
    ctx.super_cnt = mxp_hw_perflevel0_cpus();
    ctx.super_w = mxp_super_weight();
    ctx.fuse_reduce = false;
    ctx.next_col.store(0, std::memory_order_relaxed);

    ozaki_sme_team_fn worker = is_sym_lower
        ? mxp_gemv_sym_lower_f64_worker
        : mxp_gemv_general_col_f64_worker;

    if (req_w >= 2 && ozaki_cpu_sme_neon_available()) {
        int sme = 0, neon = 0;
        ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
        const int nw = std::min(req_w, std::max(1, sme + neon));
        if (nw >= 2) {
            ctx.nw_used = nw;
            ctx.fuse_reduce = true;
            ctx.next_col.store(0, std::memory_order_relaxed);
            ctx.bar.init(nw);
            if (ozaki_sme_run_team(nw, worker, &ctx) == 0 && ctx.completed) {
                return;
            }
            ctx.fuse_reduce = false;
            ctx.next_col.store(0, std::memory_order_relaxed);
        }
    }

    // GCD supplies a known width for the partial sums and their reduction,
    // including after a persistent team was clamped.
    const int nw = mxp_run_gcd(req_w, worker, &ctx);
    ctx.nw_used = nw;
    if (nw == 1) {
        std::memcpy(y, scratch_partials.data(), static_cast<size_t>(N) * sizeof(double));
    } else if (N >= 512) {
        mxp_run_gcd(nw, mxp_gemv_reduce_worker, &ctx);
    } else {
        mxp_gemv_reduce_range(0, N, nw, scratch_partials.data(), p_stride, y);
    }
}

/* Overflow/underflow-immune power-of-2 scaled true-FP64 matvec: y = (2^{-scale_exp} * A) * x. */
static void mxp_matvec_scaled_f64(
    int N, bool is_sym_lower, const double *A, int lda,
    int scale_exp, double scale_down,
    const double *x, double *y,
    std::vector<double> &tmp_x, std::vector<double> &scratch_partials) {
    if (scale_exp == 0) {
        mxp_matvec_f64(N, is_sym_lower, A, lda, x, y, scratch_partials);
        return;
    }
    if (scale_exp > 0) {
        /* Large A (e.g. 1e+150): scale x down first so A * x_s stays O(1)! */
        for (int i = 0; i < N; ++i) tmp_x[static_cast<size_t>(i)] = x[i] * scale_down;
        mxp_matvec_f64(N, is_sym_lower, A, lda, tmp_x.data(), y, scratch_partials);
    } else {
        /* Small A (e.g. 1e-150): compute A * x first, then scale up! */
        mxp_matvec_f64(N, is_sym_lower, A, lda, x, y, scratch_partials);
        for (int i = 0; i < N; ++i) y[i] *= scale_down;
    }
}

static inline double mxp_vec_max_abs(int N, const double *v, bool &all_finite) {
    double m = 0.0;
    all_finite = true;
    for (int i = 0; i < N; ++i) {
        const double x = v[i];
        if (!std::isfinite(x)) {
            all_finite = false;
            return INFINITY;
        }
        const double ax = std::fabs(x);
        if (ax > m) m = ax;
    }
    return m;
}

static double mxp_vec_nrm2_scaled(int N, const double *v) {
    bool fin = true;
    const double m = mxp_vec_max_abs(N, v, fin);
    if (!fin) return INFINITY;
    if (m == 0.0) return 0.0;
    const double inv = 1.0 / m;
    double ss = 0.0;
    for (int i = 0; i < N; ++i) {
        const double t = v[i] * inv;
        ss = std::fma(t, t, ss);
    }
    return m * std::sqrt(ss);
}

static double mxp_vec_dot(int N, const double *a, const double *b) {
    double sum = 0.0;
    int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
    for (; i + 3 < N; i += 4) {
        s0 = vfmaq_f64(s0, vld1q_f64(a + i),     vld1q_f64(b + i));
        s1 = vfmaq_f64(s1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
    }
    const float64x2_t s = vaddq_f64(s0, s1);
    sum += vgetq_lane_f64(s, 0) + vgetq_lane_f64(s, 1);
#endif
    for (; i < N; ++i) sum = std::fma(a[i], b[i], sum);
    return sum;
}

static void mxp_vec_axpy(int N, double alpha, const double *x, double *y) {
    if (alpha == 0.0) return;
    int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
    const float64x2_t va = vdupq_n_f64(alpha);
    for (; i + 3 < N; i += 4) {
        vst1q_f64(y + i,     vfmaq_f64(vld1q_f64(y + i),     va, vld1q_f64(x + i)));
        vst1q_f64(y + i + 2, vfmaq_f64(vld1q_f64(y + i + 2), va, vld1q_f64(x + i + 2)));
    }
    for (; i + 1 < N; i += 2) {
        vst1q_f64(y + i, vfmaq_f64(vld1q_f64(y + i), va, vld1q_f64(x + i)));
    }
#endif
    for (; i < N; ++i) y[i] = std::fma(alpha, x[i], y[i]);
}

static double mxp_eval_hpl_col(
    int N, double norm_a_inf, const double *x, const double *b, const double *r) {
    if (!std::isfinite(norm_a_inf)) return INFINITY;
    double nr = 0.0, nx = 0.0, nb = 0.0;
    for (int i = 0; i < N; ++i) {
        const double rv = std::fabs(r[i]);
        const double xv = std::fabs(x[i]);
        const double bv = std::fabs(b[i]);
        if (!std::isfinite(rv) || !std::isfinite(xv)) return INFINITY;
        if (rv > nr) nr = rv;
        if (xv > nx) nx = xv;
        if (bv > nb) nb = bv;
    }
    const double denom = static_cast<double>(N) * DBL_EPSILON * (norm_a_inf * nx + nb);
    const double hpl = (denom > 0.0) ? (nr / denom) : nr;
    return std::isfinite(hpl) ? hpl : INFINITY;
}

/* ============================================================================
 * 8. Stage 1 Carson-Higham FP64 FGMRES-IR (LU) & FP64 PCG-IR (Cholesky)
 * ============================================================================ */

/* FGMRES advances between operators. All drivers use the same convergence,
 * Arnoldi, and correction arithmetic for each column. */
enum class MxpGmresStep { InitialSolve, Precondition, KrylovMatvec, TrueResidual, Done, Failed };

struct MxpKrylovParams {
    int N;
    int scale_exp;
    double norm_a_inf;
    int max_iters;
    double target_hpl;
};

struct MxpGmresLane {
    const double *b = nullptr;
    double *x = nullptr;
    std::vector<double> r, w, V, Z, H, cs, sn, g, q_last, y_sol;
    MxpGmresStep step = MxpGmresStep::Failed;
    int exp_b = 0;
    int outer = 0;
    int total_iters = 0;
    int reported_iters = 0;
    int max_m = 0;
    int m_cap = 0;
    int u_exp = 0;
    int j = 0;
    int k_done = 0;
    int stall_count = 0;
    double max_b = 0.0;
    double hpl = INFINITY;
    double beta = 0.0;
    double denom_est = 0.0;
    double r_up_scale = 0.0;
    double prev_res_est = 0.0;

    void start(const MxpKrylovParams &cfg, const double *b_col, double *x_col) {
        b = b_col;
        x = x_col;
        bool finite = true;
        max_b = mxp_vec_max_abs(cfg.N, b, finite);
        if (!finite) return;
        if (max_b == 0.0) {
            std::memset(x, 0, static_cast<size_t>(cfg.N) * sizeof(double));
            hpl = 0.0;
            step = MxpGmresStep::Done;
            return;
        }
        r.resize(cfg.N);
        w.resize(cfg.N);
        (void)std::frexp(max_b, &exp_b);
        const double s_b_down = std::ldexp(1.0, -exp_b);
        for (int i = 0; i < cfg.N; ++i) x[i] = b[i] * s_b_down;
        step = MxpGmresStep::InitialSolve;
    }

    double *krylov_column(int N) { return Z.data() + static_cast<size_t>(j) * N; }

    double *solve_input(int N) { return step == MxpGmresStep::InitialSolve ? x : krylov_column(N); }

    double *matvec_input(int N) { return step == MxpGmresStep::TrueResidual ? x : krylov_column(N); }

    void fail_iteration() {
        reported_iters = total_iters;
        step = MxpGmresStep::Failed;
    }

    void after_solve(const MxpKrylovParams &cfg, bool ok) {
        if (!ok) {
            fail_iteration();
            return;
        }
        if (step == MxpGmresStep::Precondition) {
            step = MxpGmresStep::KrylovMatvec;
            return;
        }
        step = MxpGmresStep::Failed;
        const int x0_exp = exp_b - cfg.scale_exp;
        if (x0_exp > 1020 || x0_exp < -1020) return;
        const double x0_scale = std::ldexp(1.0, x0_exp);
        for (int i = 0; i < cfg.N; ++i) {
            x[i] *= x0_scale;
            if (!std::isfinite(x[i])) return;
        }
        step = MxpGmresStep::TrueResidual;
    }

    void prepare_krylov_column(int N) {
        const size_t n_sz = static_cast<size_t>(N);
        const double *vj = V.data() + static_cast<size_t>(j) * n_sz;
        std::memcpy(krylov_column(N), vj, n_sz * sizeof(double));
        step = MxpGmresStep::Precondition;
    }

    void start_cycle(const MxpKrylovParams &cfg) {
        step = MxpGmresStep::Failed;
        if (outer >= 3 || total_iters >= cfg.max_iters) return;
        const int N = cfg.N;
        const size_t n_sz = static_cast<size_t>(N);
        if (max_m == 0) {
            max_m = std::min(cfg.max_iters, N);
            const size_t m_sz = static_cast<size_t>(max_m);
            V.resize((m_sz + 1) * n_sz);
            Z.resize(m_sz * n_sz);
            H.resize((m_sz + 1) * m_sz);
            cs.resize(m_sz);
            sn.resize(m_sz);
            g.resize(m_sz + 1);
            q_last.resize(m_sz + 1);
            y_sol.resize(m_sz);
        }
        bool r_fin = true;
        const double max_r = mxp_vec_max_abs(N, r.data(), r_fin);
        if (!r_fin || max_r == 0.0) return;
        int exp_r = 0;
        (void)std::frexp(max_r, &exp_r);
        const double s_r_down = std::ldexp(1.0, -exp_r);
        u_exp = exp_r - cfg.scale_exp;
        if (u_exp > 1020 || u_exp < -1020) return;

        double *v0 = V.data();
        for (int i = 0; i < N; ++i) v0[i] = r[static_cast<size_t>(i)] * s_r_down;
        beta = mxp_vec_nrm2_scaled(N, v0);
        if (!std::isfinite(beta) || beta == 0.0) return;
        const double inv_beta = 1.0 / beta;
        for (int i = 0; i < N; ++i) v0[i] *= inv_beta;

        bool x_fin = true;
        const double max_x = mxp_vec_max_abs(N, x, x_fin);
        denom_est = static_cast<double>(N) * DBL_EPSILON * (cfg.norm_a_inf * max_x + max_b);
        r_up_scale = std::ldexp(1.0, exp_r);
        m_cap = std::min(cfg.max_iters - total_iters, max_m);
        std::fill(H.begin(), H.end(), 0.0);
        std::fill(g.begin(), g.end(), 0.0);
        std::fill(q_last.begin(), q_last.end(), 0.0);
        g[0] = beta;
        q_last[0] = 1.0;
        j = 0;
        k_done = 0;
        prev_res_est = beta;
        stall_count = 0;
        prepare_krylov_column(N);
    }

    void after_residual(const MxpKrylovParams &cfg) {
        const double prev_hpl = hpl;
        for (int i = 0; i < cfg.N; ++i) r[static_cast<size_t>(i)] = b[i] - w[static_cast<size_t>(i)];
        hpl = mxp_eval_hpl_col(cfg.N, cfg.norm_a_inf, x, b, r.data());
        reported_iters = total_iters;
        if (hpl <= cfg.target_hpl) {
            step = MxpGmresStep::Done;
        } else if (!std::isfinite(hpl) || hpl > 0.5 * prev_hpl) {
            step = MxpGmresStep::Failed;
        } else {
            start_cycle(cfg);
        }
    }

    bool apply_correction(int N) {
        const size_t n_sz = static_cast<size_t>(N);
        /* Solve upper-triangular H[0..k_done-1, 0..k_done-1] * y = g[0..k_done-1]. */
        const size_t h_ld = static_cast<size_t>(max_m + 1);
        for (int i = k_done - 1; i >= 0; --i) {
            double s = g[static_cast<size_t>(i)];
            for (int j = i + 1; j < k_done; ++j) {
                s -= H[static_cast<size_t>(j) * h_ld + static_cast<size_t>(i)] * y_sol[static_cast<size_t>(j)];
            }
            const double diag = H[static_cast<size_t>(i) * h_ld + static_cast<size_t>(i)];
            if (!std::isfinite(diag) || diag == 0.0) return false;
            y_sol[static_cast<size_t>(i)] = s / diag;
            if (!std::isfinite(y_sol[static_cast<size_t>(i)])) return false;
        }

        /* Accumulate scaled update dx = 2^{exp_r - scale_exp} * sum_j y_j Z_j. */
        std::fill(w.begin(), w.end(), 0.0);
        for (int j = 0; j < k_done; ++j) {
            mxp_vec_axpy(N, y_sol[static_cast<size_t>(j)], Z.data() + static_cast<size_t>(j) * n_sz, w.data());
        }
        const double dx_scale = std::ldexp(1.0, u_exp);
        for (int i = 0; i < N; ++i) {
            x[i] += w[static_cast<size_t>(i)] * dx_scale;
            if (!std::isfinite(x[i])) return false;
        }
        return true;
    }

    void finish_cycle(const MxpKrylovParams &cfg) {
        if (k_done <= 0 || !apply_correction(cfg.N)) {
            step = MxpGmresStep::Failed;
            return;
        }
        ++outer;
        step = MxpGmresStep::TrueResidual;
    }

    void after_product(const MxpKrylovParams &cfg) {
        const int N = cfg.N;
        const size_t n_sz = static_cast<size_t>(N);
        const double target_hpl = cfg.target_hpl;
        /* Modified Gram-Schmidt with full second-pass re-orthogonalization. */
        const size_t h_ld = static_cast<size_t>(max_m + 1);
        for (int i = 0; i <= j; ++i) {
            const double *vi = V.data() + static_cast<size_t>(i) * n_sz;
            const double hij = mxp_vec_dot(N, vi, w.data());
            H[static_cast<size_t>(j) * h_ld + static_cast<size_t>(i)] = hij;
            mxp_vec_axpy(N, -hij, vi, w.data());
        }
        for (int i = 0; i <= j; ++i) {
            const double *vi = V.data() + static_cast<size_t>(i) * n_sz;
            const double corr = mxp_vec_dot(N, vi, w.data());
            H[static_cast<size_t>(j) * h_ld + static_cast<size_t>(i)] += corr;
            mxp_vec_axpy(N, -corr, vi, w.data());
        }
        const double h_next = mxp_vec_nrm2_scaled(N, w.data());
        H[static_cast<size_t>(j) * h_ld + static_cast<size_t>(j + 1)] = h_next;
        if (!std::isfinite(h_next)) {
            fail_iteration();
            return;
        }

        if (h_next > 0.0 && j + 1 < m_cap) {
            double *v_next = V.data() + static_cast<size_t>(j + 1) * n_sz;
            const double inv_h = 1.0 / h_next;
            for (int i = 0; i < N; ++i) v_next[i] = w[static_cast<size_t>(i)] * inv_h;
        }

        /* Apply previous Givens rotations to column j of H. */
        double *hj = H.data() + static_cast<size_t>(j) * h_ld;
        for (int i = 0; i < j; ++i) {
            const double tmp = cs[static_cast<size_t>(i)] * hj[i] + sn[static_cast<size_t>(i)] * hj[i + 1];
            hj[i + 1] = -sn[static_cast<size_t>(i)] * hj[i] + cs[static_cast<size_t>(i)] * hj[i + 1];
            hj[i] = tmp;
        }
        const double denom_g = std::hypot(hj[j], hj[j + 1]);
        if (denom_g == 0.0 || !std::isfinite(denom_g)) {
            finish_cycle(cfg);
            return;
        }
        cs[static_cast<size_t>(j)] = hj[j] / denom_g;
        sn[static_cast<size_t>(j)] = hj[j + 1] / denom_g;
        hj[j] = cs[static_cast<size_t>(j)] * hj[j] + sn[static_cast<size_t>(j)] * hj[j + 1];
        hj[j + 1] = 0.0;

        const double gj_old = g[static_cast<size_t>(j)];
        g[static_cast<size_t>(j)]     = cs[static_cast<size_t>(j)] * gj_old;
        g[static_cast<size_t>(j + 1)] = -sn[static_cast<size_t>(j)] * gj_old;

        /* Maintain exact last row of Q_k (u = Q_k^T e_{k+1}) for exact ||r_k||_inf check! */
        const double cj = cs[static_cast<size_t>(j)];
        const double sj = sn[static_cast<size_t>(j)];
        for (int i = 0; i <= j; ++i) q_last[static_cast<size_t>(i)] *= -sj;
        q_last[static_cast<size_t>(j + 1)] = cj;

        k_done = j + 1;
        total_iters += 1;

        const double res_est = std::fabs(g[static_cast<size_t>(j + 1)]);
        if (!std::isfinite(res_est)) {
            fail_iteration();
            return;
        }
        const double est_hpl = (denom_est > 0.0) ? ((res_est * r_up_scale) / denom_est) : (res_est * r_up_scale);
        if (est_hpl <= 0.65 * target_hpl || h_next <= 1e-15 * beta) {
            finish_cycle(cfg);
            return;
        }
        /* L2 norm can exceed L-inf by up to sqrt(N) (128x at 16K!). When L2 is within
         * sqrt(N) of target, evaluate exact ||r_{j+1}||_inf = ||g_{j+1} * V * q_last||_inf
         * in <0.03 ms so we never waste an entire 22ms GMRES iteration! */
        if (j + 1 < m_cap && est_hpl <= (std::sqrt(static_cast<double>(N)) + 1.0) * target_hpl) {
            const double g_scale = g[static_cast<size_t>(j + 1)] * r_up_scale;
            double exact_inf = 0.0;
            int r_idx = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            float64x2_t vmax = vdupq_n_f64(0.0);
            for (; r_idx + 1 < N; r_idx += 2) {
                float64x2_t acc = vmulq_f64(vdupq_n_f64(g_scale * q_last[0]), vld1q_f64(V.data() + r_idx));
                for (int i = 1; i <= j + 1; ++i) {
                    acc = vfmaq_f64(acc, vdupq_n_f64(g_scale * q_last[static_cast<size_t>(i)]),
                                    vld1q_f64(V.data() + static_cast<size_t>(i) * n_sz + r_idx));
                }
                vmax = vmaxnmq_f64(vmax, vabsq_f64(acc));
            }
            exact_inf = vmaxnmvq_f64(vmax);
#endif
            for (; r_idx < N; ++r_idx) {
                double acc = 0.0;
                for (int i = 0; i <= j + 1; ++i) {
                    acc = std::fma(g_scale * q_last[static_cast<size_t>(i)],
                                   V[static_cast<size_t>(i) * n_sz + static_cast<size_t>(r_idx)], acc);
                }
                const double av = std::fabs(acc);
                if (av > exact_inf) exact_inf = av;
            }
            const double exact_hpl = (denom_est > 0.0) ? (exact_inf / denom_est) : exact_inf;
            if (std::isfinite(exact_hpl) && exact_hpl <= 0.65 * target_hpl) {
                finish_cycle(cfg);
                return;
            }
        }
        if (res_est > 0.75 * prev_res_est) {
            stall_count += 1;
        } else {
            stall_count = 0;
        }
        prev_res_est = res_est;
        /* Early stagnation abort: avoids burning 24 iters on unshifted Ginibre FP16 or kappa>=1e7. */
        if ((j >= 5 && res_est > 0.25 * beta) || (j >= 6 && stall_count >= 3)) {
            fail_iteration();
            return;
        }
        ++j;
        if (j == m_cap) finish_cycle(cfg);
        else prepare_krylov_column(N);
    }
};

static void mxp_gmres_advance_scalar(
    const MxpKrylovParams &cfg, MxpGmresLane &lane, const double *A, int lda,
    const MxpArena &arena, const int *ipiv, double scale_down,
    std::vector<double> &tmp_x, std::vector<double> &scratch_partials,
    std::vector<float> &trisolve_acc, const MxpGpuTrisolveCtx *gpu_trsv) {
    const int N = cfg.N;
    switch (lane.step) {
    case MxpGmresStep::InitialSolve:
    case MxpGmresStep::Precondition: {
        const bool ok = mxp_sgetrs_f64_vec(N, arena, ipiv, lane.solve_input(N), trisolve_acc, gpu_trsv) == 0;
        lane.after_solve(cfg, ok);
        break;
    }
    case MxpGmresStep::KrylovMatvec:
        if (cfg.scale_exp > 0) tmp_x.resize(static_cast<size_t>(N));
        mxp_matvec_scaled_f64(N, false, A, lda, cfg.scale_exp, scale_down,
                              lane.matvec_input(N), lane.w.data(), tmp_x, scratch_partials);
        lane.after_product(cfg);
        break;
    case MxpGmresStep::TrueResidual:
        mxp_matvec_f64(N, false, A, lda, lane.x, lane.w.data(), scratch_partials);
        lane.after_residual(cfg);
        break;
    case MxpGmresStep::Done:
    case MxpGmresStep::Failed:
        break;
    }
}

/* Returns 0 if converged <= target_hpl, OZAKI_MXP_ESCALATE_* (>0) to escalate. */
static int mxp_stage1_gmres_ir_col(
    int N, const double *A, int lda,
    const MxpArena &arena, const int *ipiv,
    int scale_exp, double scale_down, double norm_a_inf,
    const double *b, double *x,
    int max_iters, double target_hpl,
    int &out_iters, double &out_hpl,
    std::vector<double> &scratch_partials,
    std::vector<float> &trisolve_acc,
    const MxpGpuTrisolveCtx *gpu_trsv) {
    const MxpKrylovParams cfg = {N, scale_exp, norm_a_inf, max_iters, target_hpl};
    MxpGmresLane lane;
    lane.start(cfg, b, x);
    std::vector<double> tmp_x;
    while (lane.step != MxpGmresStep::Done && lane.step != MxpGmresStep::Failed) {
        mxp_gmres_advance_scalar(cfg, lane, A, lda, arena, ipiv, scale_down,
                                 tmp_x, scratch_partials, trisolve_acc, gpu_trsv);
    }
    out_iters = lane.reported_iters;
    out_hpl = lane.hpl;
    return lane.step == MxpGmresStep::Done ? 0 : OZAKI_MXP_ESCALATE_KRYLOV_NONCONVERGED;
}

static int mxp_stage1_pcg_ir_col(
    int N, const double *A, int lda,
    const MxpArena &arena,
    int scale_exp, double scale_down, double norm_a_inf,
    const double *b, double *x,
    int max_iters, double target_hpl,
    int &out_iters, double &out_hpl,
    std::vector<double> &scratch_partials,
    std::vector<float> &trisolve_acc,
    const MxpGpuTrisolveCtx *gpu_trsv) {
    out_iters = 0;
    out_hpl = INFINITY;

    bool b_fin = true;
    const double max_b = mxp_vec_max_abs(N, b, b_fin);
    if (!b_fin) return OZAKI_MXP_ESCALATE_KRYLOV_NONCONVERGED;
    if (max_b == 0.0) {
        std::memset(x, 0, static_cast<size_t>(N) * sizeof(double));
        out_hpl = 0.0;
        return 0;
    }

    const size_t n_sz = static_cast<size_t>(N);
    std::vector<double> r(n_sz), r_cg(n_sz), z(n_sz), p(n_sz), q(n_sz), u(n_sz), tmp_x(n_sz);

    /* 1. Power-of-2 scaled initial solve: x_0 = M^{-1} b. */
    int exp_b = 0;
    (void)std::frexp(max_b, &exp_b);
    const double s_b_down = std::ldexp(1.0, -exp_b);
    for (int i = 0; i < N; ++i) x[i] = b[i] * s_b_down;
    if (mxp_spotrs_f64_vec(N, arena, x, trisolve_acc, gpu_trsv) != 0) {
        return OZAKI_MXP_ESCALATE_NON_SPD_RETRY;
    }
    const int x0_exp = exp_b - scale_exp;
    if (x0_exp > 1020 || x0_exp < -1020) return OZAKI_MXP_ESCALATE_KRYLOV_NONCONVERGED;
    const double x0_scale = std::ldexp(1.0, x0_exp);
    for (int i = 0; i < N; ++i) {
        x[i] *= x0_scale;
        if (!std::isfinite(x[i])) return OZAKI_MXP_ESCALATE_KRYLOV_NONCONVERGED;
    }

    /* 2. True FP64 lower-only symmetric residual r = b - A_sym * x. */
    mxp_matvec_f64(N, true, A, lda, x, q.data(), scratch_partials);
    for (int i = 0; i < N; ++i) r[static_cast<size_t>(i)] = b[i] - q[static_cast<size_t>(i)];
    double hpl = mxp_eval_hpl_col(N, norm_a_inf, x, b, r.data());
    out_hpl = hpl;
    if (hpl <= target_hpl) return 0;
    if (!std::isfinite(hpl)) return OZAKI_MXP_ESCALATE_KRYLOV_NONCONVERGED;

    int total_iters = 0;
    for (int outer = 0; outer < 3 && total_iters < max_iters && !(hpl <= target_hpl); ++outer) {
        bool r_fin = true;
        const double max_r = mxp_vec_max_abs(N, r.data(), r_fin);
        if (!r_fin || max_r == 0.0) break;
        int exp_r = 0;
        (void)std::frexp(max_r, &exp_r);
        const double s_r_down = std::ldexp(1.0, -exp_r);
        const int u_exp = exp_r - scale_exp;
        if (u_exp > 1020 || u_exp < -1020) break;

        for (int i = 0; i < N; ++i) {
            r_cg[static_cast<size_t>(i)] = r[static_cast<size_t>(i)] * s_r_down;
            u[static_cast<size_t>(i)] = 0.0;
        }
        std::memcpy(z.data(), r_cg.data(), n_sz * sizeof(double));
        if (mxp_spotrs_f64_vec(N, arena, z.data(), trisolve_acc, gpu_trsv) != 0) {
            return OZAKI_MXP_ESCALATE_NON_SPD_RETRY;
        }
        double rho = mxp_vec_dot(N, r_cg.data(), z.data());
        if (!std::isfinite(rho) || !(rho > 0.0)) return OZAKI_MXP_ESCALATE_NON_SPD_RETRY;
        std::memcpy(p.data(), z.data(), n_sz * sizeof(double));

        bool x_fin = true;
        const double max_x = mxp_vec_max_abs(N, x, x_fin);
        const double denom_est = static_cast<double>(N) * DBL_EPSILON * (norm_a_inf * max_x + max_b);
        const double r_up_scale = std::ldexp(1.0, exp_r);
        const double r0_norm = mxp_vec_nrm2_scaled(N, r_cg.data());

        const int budget = max_iters - total_iters;
        double prev_rn = r0_norm;
        int stall_count = 0;
        for (int it = 0; it < budget; ++it) {
            mxp_matvec_scaled_f64(N, true, A, lda, scale_exp, scale_down,
                                  p.data(), q.data(), tmp_x, scratch_partials);
            const double pq = mxp_vec_dot(N, p.data(), q.data());
            if (!std::isfinite(pq) || !(pq > 0.0)) {
                out_iters = total_iters;
                out_hpl = hpl;
                return OZAKI_MXP_ESCALATE_NON_SPD_RETRY;
            }

            const double alpha = rho / pq;
            if (!std::isfinite(alpha)) {
                out_iters = total_iters;
                out_hpl = hpl;
                return OZAKI_MXP_ESCALATE_KRYLOV_NONCONVERGED;
            }
            mxp_vec_axpy(N, alpha, p.data(), u.data());
            mxp_vec_axpy(N, -alpha, q.data(), r_cg.data());
            total_iters += 1;

            bool rc_fin = true;
            const double max_rc = mxp_vec_max_abs(N, r_cg.data(), rc_fin);
            if (!rc_fin) {
                out_iters = total_iters;
                out_hpl = hpl;
                return OZAKI_MXP_ESCALATE_KRYLOV_NONCONVERGED;
            }
            const double est_hpl = (denom_est > 0.0) ? ((max_rc * r_up_scale) / denom_est) : (max_rc * r_up_scale);
            if (est_hpl <= 0.50 * target_hpl || max_rc == 0.0 || it + 1 == budget) {
                break;
            }
            if (it >= 4) {
                const double cur_rn = mxp_vec_nrm2_scaled(N, r_cg.data());
                if (cur_rn > 0.75 * prev_rn) {
                    stall_count += 1;
                } else {
                    stall_count = 0;
                }
                prev_rn = cur_rn;
                if ((it >= 5 && cur_rn > 0.35 * r0_norm) || (it >= 6 && stall_count >= 3)) {
                    out_iters = total_iters;
                    out_hpl = hpl;
                    return OZAKI_MXP_ESCALATE_KRYLOV_NONCONVERGED;
                }
            }

            std::memcpy(z.data(), r_cg.data(), n_sz * sizeof(double));
            if (mxp_spotrs_f64_vec(N, arena, z.data(), trisolve_acc, gpu_trsv) != 0) {
                return OZAKI_MXP_ESCALATE_NON_SPD_RETRY;
            }
            const double rho_new = mxp_vec_dot(N, r_cg.data(), z.data());
            if (!std::isfinite(rho_new) || !(rho_new > 0.0)) return OZAKI_MXP_ESCALATE_NON_SPD_RETRY;
            const double beta_cg = rho_new / rho;
            if (!std::isfinite(beta_cg)) return OZAKI_MXP_ESCALATE_KRYLOV_NONCONVERGED;
            for (int i = 0; i < N; ++i) {
                p[static_cast<size_t>(i)] = z[static_cast<size_t>(i)] + beta_cg * p[static_cast<size_t>(i)];
            }
            rho = rho_new;
        }

        const double dx_scale = std::ldexp(1.0, u_exp);
        for (int i = 0; i < N; ++i) {
            x[i] += u[static_cast<size_t>(i)] * dx_scale;
            if (!std::isfinite(x[i])) return OZAKI_MXP_ESCALATE_KRYLOV_NONCONVERGED;
        }

        /* Recompute TRUE FP64 symmetric residual r = b - A_sym * x! */
        const double prev_hpl = hpl;
        mxp_matvec_f64(N, true, A, lda, x, q.data(), scratch_partials);
        for (int i = 0; i < N; ++i) r[static_cast<size_t>(i)] = b[i] - q[static_cast<size_t>(i)];
        hpl = mxp_eval_hpl_col(N, norm_a_inf, x, b, r.data());
        out_iters = total_iters;
        out_hpl = hpl;
        if (hpl <= target_hpl) return 0;
        if (!std::isfinite(hpl) || hpl > 0.5 * prev_hpl) break;
    }

    out_iters = total_iters;
    out_hpl = hpl;
    return (hpl <= target_hpl) ? 0 : OZAKI_MXP_ESCALATE_KRYLOV_NONCONVERGED;
}

#if defined(__APPLE__) && defined(__aarch64__)
/* Four RHS share each resident 2B factor read. Diagonals stay in the FP32 overlay. */
constexpr int kMxpBatchRhs = 4;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
constexpr bool kMxpBatchHalfVector = true;
#else
constexpr bool kMxpBatchHalfVector = false;
#endif

template<MxpStorePrec Store>
static inline void mxp_batch_decode_2b(uint16x8_t bits, float32x4_t &lo, float32x4_t &hi) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    if constexpr (Store == MXP_STORE_FP16) {
        const float16x8_t half = vreinterpretq_f16_u16(bits);
        lo = vcvt_f32_f16(vget_low_f16(half));
        hi = vcvt_f32_f16(vget_high_f16(half));
        return;
    }
#endif
    lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bits), 16));
    hi = vreinterpretq_f32_u32(vshll_high_n_u16(bits, 16));
}

template<MxpStorePrec Store, bool Subtract, int Cols>
static inline void mxp_batch_factor_update(
    int rb, int re, int c, const uint16_t *factor, size_t ld,
    const float *x, size_t xs, float *acc, size_t as) {
    float weights[Cols][kMxpBatchRhs];
    const uint16_t *columns[Cols];
    for (int j = 0; j < Cols; ++j) {
        columns[j] = factor + static_cast<size_t>(c + j) * ld;
        for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) weights[j][rhs] = x[rhs * xs + c + j];
    }
    int r = rb;
    for (; (Store == MXP_STORE_BF16 || kMxpBatchHalfVector) && r + 7 < re; r += 8) {
        float32x4_t alo[Cols], ahi[Cols];
        for (int j = 0; j < Cols; ++j) {
            mxp_batch_decode_2b<Store>(vld1q_u16(columns[j] + r), alo[j], ahi[j]);
        }
        for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
            if (Cols == 1 && weights[0][rhs] == 0.0f) continue;
            float *const yr = acc + rhs * as + r;
            float32x4_t lo = vld1q_f32(yr), hi = vld1q_f32(yr + 4);
            for (int j = 0; j < Cols; ++j) {
                if constexpr (Subtract) {
                    lo = vfmsq_n_f32(lo, alo[j], weights[j][rhs]);
                    hi = vfmsq_n_f32(hi, ahi[j], weights[j][rhs]);
                } else {
                    lo = vfmaq_n_f32(lo, alo[j], weights[j][rhs]);
                    hi = vfmaq_n_f32(hi, ahi[j], weights[j][rhs]);
                }
            }
            vst1q_f32(yr, lo);
            vst1q_f32(yr + 4, hi);
        }
    }
    for (; r < re; ++r) {
        float values[Cols];
        for (int j = 0; j < Cols; ++j) values[j] = mxp_load_elem_f32(columns[j], r, Store);
        for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
            if (Cols == 1 && weights[0][rhs] == 0.0f) continue;
            float result = acc[rhs * as + r];
            for (int j = 0; j < Cols; ++j) {
                if constexpr (Subtract) result -= values[j] * weights[j][rhs];
                else result += values[j] * weights[j][rhs];
            }
            acc[rhs * as + r] = result;
        }
    }
}

template<MxpStorePrec Store, bool Subtract>
static void mxp_batch_factor_update_range(
    int r0, int r1, int c0, int c1, const uint16_t *factor, size_t ld,
    const float *x, size_t xs, float *acc, size_t as) {
    for (int rb = r0; rb < r1; rb += 2048) {
        const int re = std::min(rb + 2048, r1);
        int c = c0;
        for (; c + 3 < c1; c += 4) {
            mxp_batch_factor_update<Store, Subtract, 4>(rb, re, c, factor, ld, x, xs, acc, as);
        }
        if (c + 1 < c1) {
            mxp_batch_factor_update<Store, Subtract, 2>(rb, re, c, factor, ld, x, xs, acc, as);
            c += 2;
        }
        if (c < c1) mxp_batch_factor_update<Store, Subtract, 1>(rb, re, c, factor, ld, x, xs, acc, as);
    }
}

template<MxpStorePrec Store>
static void mxp_batch_factor_trans_dot(
    int c0, int c1, int r0, int N, const uint16_t *factor, size_t ld, float *x, size_t xs) {
    for (int c = c0; c < c1; ++c) {
        const uint16_t *const col = factor + static_cast<size_t>(c) * ld;
        float32x4_t lo[kMxpBatchRhs]{}, hi[kMxpBatchRhs]{};
        int r = r0;
        for (; (Store == MXP_STORE_BF16 || kMxpBatchHalfVector) && r + 7 < N; r += 8) {
            float32x4_t alo, ahi;
            mxp_batch_decode_2b<Store>(vld1q_u16(col + r), alo, ahi);
            for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
                const float *const xr = x + rhs * xs + r;
                lo[rhs] = vfmaq_f32(lo[rhs], alo, vld1q_f32(xr));
                hi[rhs] = vfmaq_f32(hi[rhs], ahi, vld1q_f32(xr + 4));
            }
        }
        float dot[kMxpBatchRhs];
        for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) dot[rhs] = vaddvq_f32(vaddq_f32(lo[rhs], hi[rhs]));
        for (; r < N; ++r) {
            const float a = mxp_load_elem_f32(col, r, Store);
            for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) dot[rhs] = std::fmaf(a, x[rhs * xs + r], dot[rhs]);
        }
        for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) x[rhs * xs + c] -= dot[rhs];
    }
}

struct MxpBatchTriCtx {
    int N;
    int sb;
    int sch;
    size_t ld;
    size_t stride;
    const uint16_t *factor;
    const float *diag;
    bool is_chol;
    float *x;
    float *acc;
    int expected_workers;
    bool failed = false;
    bool completed = false;
    alignas(128) std::atomic<int> next_col{0};
    MxpTeamBarrier bar;
};

template<MxpStorePrec Store>
static bool mxp_batch_tri_diagonal(const MxpBatchTriCtx &ctx, int k, int kb, bool forward) {
    const size_t xs = static_cast<size_t>(ctx.N);
    for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
        float *const x = ctx.x + rhs * xs;
        const int rc = forward
            ? (ctx.is_chol ? mxp_arena_diag_fwd_lower(k, kb, ctx.factor, ctx.ld, Store, ctx.diag, x)
                           : mxp_arena_diag_fwd_unit(k, kb, ctx.factor, ctx.ld, Store, x))
            : (ctx.is_chol ? mxp_arena_diag_bwd_lower_trans(k, kb, ctx.factor, ctx.ld, Store, ctx.diag, x)
                           : mxp_arena_diag_bwd_upper(k, kb, ctx.factor, ctx.ld, Store, ctx.diag, x));
        if (rc != 0) return false;
    }
    return true;
}

/* Match the scalar GCD solve's row subtraction order. Each dispatch is a
 * complete update of disjoint rows or columns, with no barrier inside GCD. */
template<MxpStorePrec Store>
static bool mxp_batch_tri_direct(MxpBatchTriCtx &ctx, int nw) {
    const size_t xs = static_cast<size_t>(ctx.N);
    const auto update = [&](int r0, int r1, int c0, int c1) {
        if (nw > 1 && r1 - r0 >= 256 && static_cast<uint64_t>(r1 - r0) * (c1 - c0) >= 32768) {
            const auto *job = &ctx;
            ozaki_cpu_dispatch_apply(static_cast<size_t>(nw), ^(size_t tid) {
                int begin = 0, end = 0;
                // Keep the same vector/tail split as the serial update.
                mxp_align_range(r0, r1, static_cast<int>(tid), nw, 64, begin, end);
                mxp_batch_factor_update_range<Store, true>(
                    begin, end, c0, c1, job->factor, job->ld, job->x, xs, job->x, xs);
            });
        } else {
            mxp_batch_factor_update_range<Store, true>(
                r0, r1, c0, c1, ctx.factor, ctx.ld, ctx.x, xs, ctx.x, xs);
        }
    };
    for (int k = 0; k < ctx.N; k += ctx.sb) {
        const int kb = std::min(ctx.sb, ctx.N - k);
        if (!mxp_batch_tri_diagonal<Store>(ctx, k, kb, true)) return false;
        update(k + kb, ctx.N, k, k + kb);
    }
    for (int k_end = ctx.N; k_end > 0;) {
        const int k = std::max(0, k_end - ctx.sb);
        const int kb = k_end - k;
        if (ctx.is_chol && k_end < ctx.N) {
            if (nw > 1 && kb >= 16 && static_cast<uint64_t>(kb) * (ctx.N - k_end) >= 32768) {
                const auto *job = &ctx;
                ozaki_cpu_dispatch_apply(static_cast<size_t>(nw), ^(size_t tid) {
                    const int begin = k + kb * static_cast<int>(tid) / nw;
                    const int end = k + kb * (static_cast<int>(tid) + 1) / nw;
                    mxp_batch_factor_trans_dot<Store>(begin, end, k_end, job->N, job->factor, job->ld, job->x, xs);
                });
            } else {
                mxp_batch_factor_trans_dot<Store>(k, k_end, k_end, ctx.N, ctx.factor, ctx.ld, ctx.x, xs);
            }
        }
        if (!mxp_batch_tri_diagonal<Store>(ctx, k, kb, false)) return false;
        if (!ctx.is_chol && k > 0) update(0, k, k, k_end);
        k_end = k;
    }
    return true;
}

template<MxpStorePrec Store>
static void mxp_batch_tri_worker(int tid, int nthreads, void *opaque) {
    auto &ctx = *static_cast<MxpBatchTriCtx *>(opaque);
    // The runtime may clamp a dispatch to a smaller live pool.
    if (nthreads != ctx.expected_workers) return;
    const size_t xs = static_cast<size_t>(ctx.N);
    const size_t as = ctx.stride * static_cast<size_t>(nthreads);
    float *const my_acc = ctx.acc + tid * ctx.stride;
    int sense = 0;
    for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
        std::memset(my_acc + rhs * as, 0, xs * sizeof(float));
    }
    for (int k = 0; k < ctx.N; k += ctx.sb) {
        const int kb = std::min(ctx.sb, ctx.N - k);
        if (tid == 0) {
            if (k > 0) {
                for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
                    mxp_reduce_sub_slice_f32(k, kb, nthreads, ctx.acc + rhs * as, ctx.stride, ctx.x + rhs * xs);
                }
            }
            ctx.failed = !mxp_batch_tri_diagonal<Store>(ctx, k, kb, true);
            ctx.next_col.store(k, std::memory_order_relaxed);
        }
        ctx.bar.wait(sense);
        if (ctx.failed) return;
        if (k + kb < ctx.N) {
            for (;;) {
                const int c0 = ctx.next_col.fetch_add(ctx.sch, std::memory_order_relaxed);
                if (c0 >= k + kb) break;
                mxp_batch_factor_update_range<Store, false>(
                    k + kb, ctx.N, c0, std::min(c0 + ctx.sch, k + kb),
                    ctx.factor, ctx.ld, ctx.x, xs, my_acc, as);
            }
            ctx.bar.wait(sense);
        }
    }
    /* The first backward block has no work-sharing barrier before its diagonal.
     * Finish every worker's last forward status read before publishing another status. */
    ctx.bar.wait(sense);
    if (!ctx.is_chol) {
        for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
            std::memset(my_acc + rhs * as, 0, xs * sizeof(float));
        }
    }
    for (int k_end = ctx.N; k_end > 0;) {
        const int k = std::max(0, k_end - ctx.sb);
        const int kb = k_end - k;
        if (ctx.is_chol && k_end < ctx.N) {
            for (;;) {
                const int c0 = ctx.next_col.fetch_add(ctx.sch, std::memory_order_relaxed);
                if (c0 >= k_end) break;
                mxp_batch_factor_trans_dot<Store>(
                    c0, std::min(c0 + ctx.sch, k_end), k_end, ctx.N, ctx.factor, ctx.ld, ctx.x, xs);
            }
            ctx.bar.wait(sense);
        }
        if (tid == 0) {
            if (k_end < ctx.N && !ctx.is_chol) {
                for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
                    mxp_reduce_sub_slice_f32(k, kb, nthreads, ctx.acc + rhs * as, ctx.stride, ctx.x + rhs * xs);
                }
            }
            ctx.failed = !mxp_batch_tri_diagonal<Store>(ctx, k, kb, false);
            if (k > 0) {
                ctx.next_col.store(ctx.is_chol ? std::max(0, k - ctx.sb) : k, std::memory_order_relaxed);
            }
        }
        ctx.bar.wait(sense);
        if (ctx.failed) return;
        if (!ctx.is_chol && k > 0) {
            for (;;) {
                const int c0 = ctx.next_col.fetch_add(ctx.sch, std::memory_order_relaxed);
                if (c0 >= k_end) break;
                mxp_batch_factor_update_range<Store, false>(
                    0, k, c0, std::min(c0 + ctx.sch, k_end), ctx.factor, ctx.ld, ctx.x, xs, my_acc, as);
            }
            ctx.bar.wait(sense);
        }
        k_end = k;
    }
    if (tid == 0) ctx.completed = true;
}

static bool mxp_batch_tri_solve(int N, const MxpArena &arena, const int *ipiv, double *x, int nw,
                                  std::vector<float> &xf, std::vector<float> &acc) {
    const size_t xs = static_cast<size_t>(N);
    xf.resize(xs * kMxpBatchRhs);
    double s_up[kMxpBatchRhs];
    for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
        double max_x = 0.0;
        for (int i = 0; i < N; ++i) {
            const double v = x[rhs * xs + i];
            if (!std::isfinite(v)) return false;
            max_x = std::max(max_x, std::fabs(v));
        }
        if (max_x == 0.0) return false;
        int ev = 0;
        (void)std::frexp(max_x, &ev);
        const double s_down = std::ldexp(1.0, -ev);
        s_up[rhs] = std::ldexp(1.0, ev);
        if (!std::isfinite(s_down) || !std::isfinite(s_up[rhs])) return false;
        for (int i = 0; i < N; ++i) xf[rhs * xs + i] = static_cast<float>(x[rhs * xs + i] * s_down);
    }
    if (ipiv) {
        for (int i = 0; i < N; ++i) {
            const int p = ipiv[i];
            if (p != i) {
                for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) std::swap(xf[rhs * xs + i], xf[rhs * xs + p]);
            }
        }
    }
    int as = ozaki_mtl_round_up_i(N, 32);
    if (N >= 1024 && (as & 255) == 0) as += 32;
    const size_t stride = static_cast<size_t>(std::max(as, 32));
    const bool use_team = nw > 1 && ozaki_cpu_sme_neon_available();
    if (use_team) acc.resize(stride * nw * kMxpBatchRhs);
    MxpBatchTriCtx ctx = {N, mxp_choose_solve_block(N), mxp_choose_solve_chunk(),
                         static_cast<size_t>(arena.ld), stride, static_cast<const uint16_t *>(arena.mem),
                         arena.diag_f32(), ipiv == nullptr, xf.data(), acc.data(), nw, false, false, {}, {}};
    const bool fp16 = arena.store_prec == MXP_STORE_FP16;
    if (use_team) {
        const ozaki_sme_team_fn worker = fp16 ? mxp_batch_tri_worker<MXP_STORE_FP16>
                                              : mxp_batch_tri_worker<MXP_STORE_BF16>;
        ctx.bar.init(nw);
        if (ozaki_sme_run_team(nw, worker, &ctx) != 0 || !ctx.completed) return false;
    } else if (!(fp16 ? mxp_batch_tri_direct<MXP_STORE_FP16>(ctx, nw)
                      : mxp_batch_tri_direct<MXP_STORE_BF16>(ctx, nw))) {
        return false;
    }
    for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
        for (int i = 0; i < N; ++i) {
            const double v = static_cast<double>(xf[rhs * xs + i]) * s_up[rhs];
            if (!std::isfinite(v)) return false;
            x[rhs * xs + i] = v;
        }
    }
    return true;
}

/* FP64 matvecs share each matrix load across the four RHS. */
struct MxpBatchMatvecCtx {
    int N;
    size_t ld;
    const double *A;
    const double *x;
    double *y;
    double *partials;
    size_t p_stride;
    int expected_workers;
    bool completed = false;
    alignas(128) std::atomic<int> next_col{0};
    MxpTeamBarrier bar;
};

template<int Cols>
static inline void mxp_batch_matvec_strip(
    const MxpBatchMatvecCtx &ctx, int j, int rb, int re,
    double *const (&y)[kMxpBatchRhs], double (*dots)[kMxpBatchRhs]) {
    const size_t xs = static_cast<size_t>(ctx.N);
    const double *cols[Cols];
    float64x2_t weights[Cols][kMxpBatchRhs];
    float64x2_t d0[Cols][kMxpBatchRhs]{}, d1[kMxpBatchRhs]{};
    for (int c = 0; c < Cols; ++c) {
        cols[c] = ctx.A + static_cast<size_t>(j + c) * ctx.ld;
        for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) weights[c][rhs] = vdupq_n_f64(ctx.x[rhs * xs + j + c]);
    }
    int i = rb;
    for (; i + 3 < re; i += 4) {
        float64x2_t a0[Cols], a1[Cols];
        for (int c = 0; c < Cols; ++c) {
            a0[c] = vld1q_f64(cols[c] + i);
            a1[c] = vld1q_f64(cols[c] + i + 2);
        }
        for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
            const double *const x = ctx.x + rhs * xs + i;
            const float64x2_t x0 = vld1q_f64(x), x1 = vld1q_f64(x + 2);
            double *const yr = y[rhs] + i;
            float64x2_t y0 = vld1q_f64(yr), y1 = vld1q_f64(yr + 2);
            for (int c = 0; c < Cols; ++c) {
                y0 = vfmaq_f64(y0, a0[c], weights[c][rhs]);
                y1 = vfmaq_f64(y1, a1[c], weights[c][rhs]);
                d0[c][rhs] = vfmaq_f64(d0[c][rhs], a0[c], x0);
                if (Cols == 1) {
                    d1[rhs] = vfmaq_f64(d1[rhs], a1[c], x1);
                } else {
                    d0[c][rhs] = vfmaq_f64(d0[c][rhs], a1[c], x1);
                }
            }
            vst1q_f64(yr, y0);
            vst1q_f64(yr + 2, y1);
        }
    }
    if (Cols == 4 && i + 1 < re) {
        float64x2_t a[Cols];
        for (int c = 0; c < Cols; ++c) a[c] = vld1q_f64(cols[c] + i);
        for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
            const float64x2_t xv = vld1q_f64(ctx.x + rhs * xs + i);
            float64x2_t yv = vld1q_f64(y[rhs] + i);
            for (int c = 0; c < Cols; ++c) {
                yv = vfmaq_f64(yv, a[c], weights[c][rhs]);
                d0[c][rhs] = vfmaq_f64(d0[c][rhs], a[c], xv);
            }
            vst1q_f64(y[rhs] + i, yv);
        }
        i += 2;
    }
    for (int c = 0; c < Cols; ++c) {
        for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
            const float64x2_t v = (Cols == 1) ? vaddq_f64(d0[c][rhs], d1[rhs]) : d0[c][rhs];
            dots[c][rhs] += vgetq_lane_f64(v, 0) + vgetq_lane_f64(v, 1);
        }
    }
    for (; i < re; ++i) {
        double a[Cols];
        for (int c = 0; c < Cols; ++c) a[c] = cols[c][i];
        for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
            const double xi = ctx.x[rhs * xs + i];
            double value = y[rhs][i];
            for (int c = 0; c < Cols; ++c) {
                value = std::fma(a[c], ctx.x[rhs * xs + j + c], value);
                dots[c][rhs] = std::fma(a[c], xi, dots[c][rhs]);
            }
            y[rhs][i] = value;
        }
    }
}

template<int Cols>
static inline void mxp_batch_general_matvec_strip(
    const MxpBatchMatvecCtx &ctx, int j, int rb, int re, double *const (&y)[kMxpBatchRhs]) {
    const size_t xs = static_cast<size_t>(ctx.N);
    const double *cols[Cols];
    double weights[Cols][kMxpBatchRhs];
    for (int c = 0; c < Cols; ++c) {
        cols[c] = ctx.A + static_cast<size_t>(j + c) * ctx.ld;
        for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) weights[c][rhs] = ctx.x[rhs * xs + j + c];
    }
    int i = rb;
    for (; i + 3 < re; i += 4) {
        float64x2_t a0[Cols], a1[Cols];
        for (int c = 0; c < Cols; ++c) {
            a0[c] = vld1q_f64(cols[c] + i);
            a1[c] = vld1q_f64(cols[c] + i + 2);
        }
        for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
            if (Cols == 1 && weights[0][rhs] == 0.0) continue;
            double *const dest = y[rhs] + i;
            float64x2_t y0 = vld1q_f64(dest), y1 = vld1q_f64(dest + 2);
            for (int c = 0; c < Cols; ++c) {
                y0 = vfmaq_n_f64(y0, a0[c], weights[c][rhs]);
                y1 = vfmaq_n_f64(y1, a1[c], weights[c][rhs]);
            }
            vst1q_f64(dest, y0);
            vst1q_f64(dest + 2, y1);
        }
    }
    if (i + 1 < re) {
        float64x2_t a[Cols];
        for (int c = 0; c < Cols; ++c) a[c] = vld1q_f64(cols[c] + i);
        for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
            if (Cols == 1 && weights[0][rhs] == 0.0) continue;
            double *const dest = y[rhs] + i;
            float64x2_t value = vld1q_f64(dest);
            for (int c = 0; c < Cols; ++c) value = vfmaq_n_f64(value, a[c], weights[c][rhs]);
            vst1q_f64(dest, value);
        }
        i += 2;
    }
    if (i < re) {
        double a[Cols];
        for (int c = 0; c < Cols; ++c) a[c] = cols[c][i];
        for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
            if (Cols == 1 && weights[0][rhs] == 0.0) continue;
            double value = y[rhs][i];
            for (int c = 0; c < Cols; ++c) value = std::fma(a[c], weights[c][rhs], value);
            y[rhs][i] = value;
        }
    }
}

template<bool SymLower, bool FixedSplit>
static void mxp_batch_matvec_accumulate(MxpBatchMatvecCtx &ctx, int tid, int nthreads) {
    const size_t xs = static_cast<size_t>(ctx.N);
    const size_t ps = ctx.p_stride * static_cast<size_t>(nthreads);
    double *y[kMxpBatchRhs];
    for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
        y[rhs] = ctx.partials + rhs * ps + tid * ctx.p_stride;
        std::memset(y[rhs], 0, xs * sizeof(double));
    }
    const int chunk = (ctx.N >= 2048) ? 16 : 8;
    int next_static_col = tid * chunk;
    for (;;) {
        int j0;
        if constexpr (FixedSplit) {
            j0 = next_static_col;
            next_static_col += nthreads * chunk;
        } else {
            j0 = ctx.next_col.fetch_add(chunk, std::memory_order_relaxed);
        }
        if (j0 >= ctx.N) break;
        const int j1 = std::min(j0 + chunk, ctx.N);
        if constexpr (!SymLower) {
            for (int rb = 0; rb < ctx.N; rb += 2048) {
                const int re = std::min(rb + 2048, ctx.N);
                int j = j0;
                for (; j + 3 < j1; j += 4) mxp_batch_general_matvec_strip<4>(ctx, j, rb, re, y);
                for (; j < j1; ++j) mxp_batch_general_matvec_strip<1>(ctx, j, rb, re, y);
            }
            continue;
        }
        double dots[16][kMxpBatchRhs]{};
        for (int j = j0; j < j1; ++j) {
            const double *const col = ctx.A + static_cast<size_t>(j) * ctx.ld;
            for (int i = j + 1; i < j1; ++i) {
                const double a = col[i];
                for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
                    const double *const x = ctx.x + rhs * xs;
                    y[rhs][i] = std::fma(a, x[j], y[rhs][i]);
                    dots[j - j0][rhs] = std::fma(a, x[i], dots[j - j0][rhs]);
                }
            }
        }
        for (int rb = j1; rb < ctx.N; rb += 2048) {
            const int re = std::min(rb + 2048, ctx.N);
            int j = j0;
            for (; j + 3 < j1; j += 4) mxp_batch_matvec_strip<4>(ctx, j, rb, re, y, dots + (j - j0));
            for (; j < j1; ++j) mxp_batch_matvec_strip<1>(ctx, j, rb, re, y, dots + (j - j0));
        }
        for (int j = j0; j < j1; ++j) {
            const double diag = ctx.A[static_cast<size_t>(j) * ctx.ld + j];
            for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
                y[rhs][j] = std::fma(diag, ctx.x[rhs * xs + j], y[rhs][j] + dots[j - j0][rhs]);
            }
        }
    }
}

static void mxp_batch_matvec_reduce(const MxpBatchMatvecCtx &ctx, int tid, int nthreads) {
    const size_t xs = static_cast<size_t>(ctx.N);
    const size_t ps = ctx.p_stride * static_cast<size_t>(nthreads);
    int r0 = 0, r1 = 0;
    mxp_align_range(0, ctx.N, tid, nthreads, 16, r0, r1);
    for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
        mxp_gemv_reduce_range(r0, r1, nthreads, ctx.partials + rhs * ps, ctx.p_stride, ctx.y + rhs * xs);
    }
}

template<bool SymLower>
static void mxp_batch_matvec_worker(int tid, int nthreads, void *opaque) {
    auto &ctx = *static_cast<MxpBatchMatvecCtx *>(opaque);
    if (nthreads != ctx.expected_workers) return;
    mxp_batch_matvec_accumulate<SymLower, false>(ctx, tid, nthreads);
    int sense = 0;
    ctx.bar.wait(sense);
    mxp_batch_matvec_reduce(ctx, tid, nthreads);
    if (tid == 0) ctx.completed = true;
}

static bool mxp_batch_matvec(
    int N, bool is_sym_lower, const double *A, int lda, const double *x, double *y, int nw,
    std::vector<double> &partials) {
    int ps = ozaki_mtl_round_up_i(N, 16);
    if (N >= 1024 && (ps & 127) == 0) ps += 16;
    const size_t p_stride = static_cast<size_t>(std::max(ps, 16));
    partials.resize(p_stride * nw * kMxpBatchRhs);
    MxpBatchMatvecCtx ctx = {N, static_cast<size_t>(lda), A, x, y, partials.data(), p_stride, nw, false, {}, {}};
    if (nw > 1 && ozaki_cpu_sme_neon_available()) {
        const ozaki_sme_team_fn worker = is_sym_lower ? mxp_batch_matvec_worker<true> : mxp_batch_matvec_worker<false>;
        ctx.bar.init(nw);
        return ozaki_sme_run_team(nw, worker, &ctx) == 0 && ctx.completed;
    }
    const auto accumulate = is_sym_lower ? mxp_batch_matvec_accumulate<true, true>
                                         : mxp_batch_matvec_accumulate<false, true>;
    auto *job = &ctx;
    ozaki_cpu_dispatch_apply(static_cast<size_t>(nw), ^(size_t tid) {
        accumulate(*job, static_cast<int>(tid), nw);
    });
    ozaki_cpu_dispatch_apply(static_cast<size_t>(nw), ^(size_t tid) {
        mxp_batch_matvec_reduce(*job, static_cast<int>(tid), nw);
    });
    return true;
}

/* Power-of-two scaled initial solves followed by the first true residual matvec. */
static bool mxp_batch_prefix(
    int N, const double *A, int lda, const MxpArena &arena, int scale_exp,
    const double *b, int ldb, double *x, double *q, int nw,
    std::vector<double> &partials, std::vector<float> &xf, std::vector<float> &acc) {
    const size_t xs = static_cast<size_t>(N);
    double x0_scale[kMxpBatchRhs];
    for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
        const double *const bc = b + static_cast<size_t>(rhs) * ldb;
        double *const xc = x + rhs * xs;
        bool finite = true;
        const double max_b = mxp_vec_max_abs(N, bc, finite);
        if (!finite || max_b == 0.0) return false;
        int exp_b = 0;
        (void)std::frexp(max_b, &exp_b);
        const double s_b_down = std::ldexp(1.0, -exp_b);
        const int x0_exp = exp_b - scale_exp;
        if (x0_exp > 1020 || x0_exp < -1020) return false;
        x0_scale[rhs] = std::ldexp(1.0, x0_exp);
        for (int i = 0; i < N; ++i) xc[i] = bc[i] * s_b_down;
    }
    if (!mxp_batch_tri_solve(N, arena, nullptr, x, nw, xf, acc)) return false;
    for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
        for (int i = 0; i < N; ++i) {
            double &v = x[rhs * xs + i];
            v *= x0_scale[rhs];
            if (!std::isfinite(v)) return false;
        }
    }
    return mxp_batch_matvec(N, true, A, lda, x, q, nw, partials);
}

/* Each RHS advances its own PCG state after its pending operator completes. */
enum class MxpBatchPcgStep { InitialPrecond, Matvec, NextPrecond, TrueResidual, Done, Failed };

struct MxpBatchPcgLane {
    const double *b = nullptr;
    double *x = nullptr;
    std::vector<double> r, r_cg, z, p, q, u;
    MxpBatchPcgStep step = MxpBatchPcgStep::Failed;
    int outer = 0;
    int total_iters = 0;
    int it = 0;
    int budget = 0;
    int stall_count = 0;
    int u_exp = 0;
    double max_b = 0.0;
    double hpl = INFINITY;
    double denom_est = 0.0;
    double r_up_scale = 0.0;
    double r0_norm = 0.0;
    double prev_rn = 0.0;
    double rho = 0.0;
};

static void mxp_batch_start_outer(MxpBatchPcgLane &lane, const MxpKrylovParams &cfg) {
    if (lane.outer >= 3 || lane.total_iters >= cfg.max_iters) {
        lane.step = MxpBatchPcgStep::Failed;
        return;
    }
    bool r_fin = true;
    const double max_r = mxp_vec_max_abs(cfg.N, lane.r.data(), r_fin);
    if (!r_fin || max_r == 0.0) {
        lane.step = MxpBatchPcgStep::Failed;
        return;
    }
    int exp_r = 0;
    (void)std::frexp(max_r, &exp_r);
    const double s_r_down = std::ldexp(1.0, -exp_r);
    lane.u_exp = exp_r - cfg.scale_exp;
    if (lane.u_exp > 1020 || lane.u_exp < -1020) {
        lane.step = MxpBatchPcgStep::Failed;
        return;
    }
    for (int i = 0; i < cfg.N; ++i) {
        lane.r_cg[i] = lane.r[i] * s_r_down;
        lane.u[i] = 0.0;
    }
    std::memcpy(lane.z.data(), lane.r_cg.data(), static_cast<size_t>(cfg.N) * sizeof(double));
    lane.r_up_scale = std::ldexp(1.0, exp_r);
    lane.step = MxpBatchPcgStep::InitialPrecond;
}

static void mxp_batch_after_precond(MxpBatchPcgLane &lane, const MxpKrylovParams &cfg, bool ok) {
    if (!ok) {
        lane.step = MxpBatchPcgStep::Failed;
        return;
    }
    const double rho = mxp_vec_dot(cfg.N, lane.r_cg.data(), lane.z.data());
    if (!std::isfinite(rho) || !(rho > 0.0)) {
        lane.step = MxpBatchPcgStep::Failed;
        return;
    }
    if (lane.step == MxpBatchPcgStep::InitialPrecond) {
        std::memcpy(lane.p.data(), lane.z.data(), static_cast<size_t>(cfg.N) * sizeof(double));
        bool x_fin = true;
        const double max_x = mxp_vec_max_abs(cfg.N, lane.x, x_fin);
        lane.denom_est = static_cast<double>(cfg.N) * DBL_EPSILON * (cfg.norm_a_inf * max_x + lane.max_b);
        lane.r0_norm = mxp_vec_nrm2_scaled(cfg.N, lane.r_cg.data());
        lane.budget = cfg.max_iters - lane.total_iters;
        lane.prev_rn = lane.r0_norm;
        lane.stall_count = 0;
        lane.it = 0;
    } else {
        const double beta_cg = rho / lane.rho;
        if (!std::isfinite(beta_cg)) {
            lane.step = MxpBatchPcgStep::Failed;
            return;
        }
        for (int i = 0; i < cfg.N; ++i) lane.p[i] = lane.z[i] + beta_cg * lane.p[i];
        ++lane.it;
    }
    lane.rho = rho;
    lane.step = MxpBatchPcgStep::Matvec;
}

static void mxp_batch_after_matvec(MxpBatchPcgLane &lane, const MxpKrylovParams &cfg) {
    if (lane.step == MxpBatchPcgStep::TrueResidual) {
        const double prev_hpl = lane.hpl;
        for (int i = 0; i < cfg.N; ++i) lane.r[i] = lane.b[i] - lane.q[i];
        lane.hpl = mxp_eval_hpl_col(cfg.N, cfg.norm_a_inf, lane.x, lane.b, lane.r.data());
        if (lane.hpl <= cfg.target_hpl) {
            lane.step = MxpBatchPcgStep::Done;
        } else if (!std::isfinite(lane.hpl) || lane.hpl > 0.5 * prev_hpl) {
            lane.step = MxpBatchPcgStep::Failed;
        } else {
            ++lane.outer;
            mxp_batch_start_outer(lane, cfg);
        }
        return;
    }

    const double pq = mxp_vec_dot(cfg.N, lane.p.data(), lane.q.data());
    if (!std::isfinite(pq) || !(pq > 0.0)) {
        lane.step = MxpBatchPcgStep::Failed;
        return;
    }
    const double alpha = lane.rho / pq;
    if (!std::isfinite(alpha)) {
        lane.step = MxpBatchPcgStep::Failed;
        return;
    }
    mxp_vec_axpy(cfg.N, alpha, lane.p.data(), lane.u.data());
    mxp_vec_axpy(cfg.N, -alpha, lane.q.data(), lane.r_cg.data());
    ++lane.total_iters;
    bool rc_fin = true;
    const double max_rc = mxp_vec_max_abs(cfg.N, lane.r_cg.data(), rc_fin);
    if (!rc_fin) {
        lane.step = MxpBatchPcgStep::Failed;
        return;
    }
    const double est_hpl = (lane.denom_est > 0.0) ? ((max_rc * lane.r_up_scale) / lane.denom_est)
                                                : (max_rc * lane.r_up_scale);
    if (est_hpl <= 0.50 * cfg.target_hpl || max_rc == 0.0 || lane.it + 1 == lane.budget) {
        const double dx_scale = std::ldexp(1.0, lane.u_exp);
        for (int i = 0; i < cfg.N; ++i) {
            lane.x[i] += lane.u[i] * dx_scale;
            if (!std::isfinite(lane.x[i])) {
                lane.step = MxpBatchPcgStep::Failed;
                return;
            }
        }
        lane.step = MxpBatchPcgStep::TrueResidual;
        return;
    }
    if (lane.it >= 4) {
        const double cur_rn = mxp_vec_nrm2_scaled(cfg.N, lane.r_cg.data());
        if (cur_rn > 0.75 * lane.prev_rn) {
            ++lane.stall_count;
        } else {
            lane.stall_count = 0;
        }
        lane.prev_rn = cur_rn;
        if ((lane.it >= 5 && cur_rn > 0.35 * lane.r0_norm) || (lane.it >= 6 && lane.stall_count >= 3)) {
            lane.step = MxpBatchPcgStep::Failed;
            return;
        }
    }
    std::memcpy(lane.z.data(), lane.r_cg.data(), static_cast<size_t>(cfg.N) * sizeof(double));
    lane.step = MxpBatchPcgStep::NextPrecond;
}

static void mxp_batch_start_lane(MxpBatchPcgLane &lane, const MxpKrylovParams &cfg, const double *initial_q) {
    bool b_fin = true;
    lane.max_b = mxp_vec_max_abs(cfg.N, lane.b, b_fin);
    if (!b_fin || lane.max_b == 0.0) {
        /* The prefix has already rejected both shapes before entering the wave path. */
        lane.step = MxpBatchPcgStep::Failed;
        return;
    }
    lane.r.resize(cfg.N);
    lane.r_cg.resize(cfg.N);
    lane.z.resize(cfg.N);
    lane.p.resize(cfg.N);
    lane.q.resize(cfg.N);
    lane.u.resize(cfg.N);
    for (int i = 0; i < cfg.N; ++i) lane.r[i] = lane.b[i] - initial_q[i];
    lane.hpl = mxp_eval_hpl_col(cfg.N, cfg.norm_a_inf, lane.x, lane.b, lane.r.data());
    if (lane.hpl <= cfg.target_hpl) {
        lane.step = MxpBatchPcgStep::Done;
    } else if (!std::isfinite(lane.hpl)) {
        lane.step = MxpBatchPcgStep::Failed;
    } else {
        mxp_batch_start_outer(lane, cfg);
    }
}

struct MxpKrylovBatchScratch {
    std::vector<double> x, input, output, tmp_x, partials;
    std::vector<float> xf, tri_acc;
};

static void mxp_copy_krylov_matvec_vec(int N, const double *src, double *dst, bool scale, double scale_down) {
    if (scale) {
        for (int i = 0; i < N; ++i) dst[i] = src[i] * scale_down;
    } else {
        std::memcpy(dst, src, static_cast<size_t>(N) * sizeof(double));
    }
}

static bool mxp_batch_pcg_continue(
    const MxpKrylovParams &cfg, const double *A, int lda, const MxpArena &arena, double scale_down,
    const double *b, int ldb, double *x, const double *initial_q,
    int nw, MxpKrylovBatchScratch &ws, int &max_iters, double &worst_hpl,
    std::vector<double> &scalar_partials, std::vector<float> &scalar_acc) {
    const size_t xs = static_cast<size_t>(cfg.N);
    ws.input.resize(xs * kMxpBatchRhs);
    ws.tmp_x.resize(xs);
    MxpBatchPcgLane lanes[kMxpBatchRhs];
    for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
        auto &lane = lanes[rhs];
        lane.b = b + static_cast<size_t>(rhs) * ldb;
        lane.x = x + rhs * xs;
        mxp_batch_start_lane(lane, cfg, initial_q + rhs * xs);
    }
    for (;;) {
        int first_matvec = -1, first_tri = -1;
        int n_matvec = 0, n_tri = 0;
        for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
            const auto step = lanes[rhs].step;
            if (step == MxpBatchPcgStep::Failed) return false;
            if (step == MxpBatchPcgStep::Matvec || step == MxpBatchPcgStep::TrueResidual) {
                if (n_matvec++ == 0) first_matvec = rhs;
            } else if (step != MxpBatchPcgStep::Done) {
                if (n_tri++ == 0) first_tri = rhs;
            }
        }
        if (n_matvec + n_tri == 0) break;
        if (n_tri == kMxpBatchRhs) {
            for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
                std::memcpy(ws.input.data() + rhs * xs, lanes[rhs].z.data(), xs * sizeof(double));
            }
            if (!mxp_batch_tri_solve(cfg.N, arena, nullptr, ws.input.data(), nw, ws.xf, ws.tri_acc)) return false;
            for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
                std::memcpy(lanes[rhs].z.data(), ws.input.data() + rhs * xs, xs * sizeof(double));
                mxp_batch_after_precond(lanes[rhs], cfg, true);
            }
            continue;
        }
        if (n_matvec == kMxpBatchRhs) {
            for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
                const auto &lane = lanes[rhs];
                double *const dest = ws.input.data() + rhs * xs;
                const bool krylov = lane.step == MxpBatchPcgStep::Matvec;
                mxp_copy_krylov_matvec_vec(cfg.N, krylov ? lane.p.data() : lane.x, dest,
                                           krylov && cfg.scale_exp > 0, scale_down);
            }
            if (!mxp_batch_matvec(cfg.N, true, A, lda, ws.input.data(), ws.output.data(), nw, ws.partials)) return false;
            for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
                auto &lane = lanes[rhs];
                const double *const src = ws.output.data() + rhs * xs;
                const bool krylov = lane.step == MxpBatchPcgStep::Matvec;
                mxp_copy_krylov_matvec_vec(cfg.N, src, lane.q.data(), krylov && cfg.scale_exp < 0, scale_down);
                mxp_batch_after_matvec(lane, cfg);
            }
            continue;
        }
        /* Advance the smaller pending group first so more lanes can regroup. */
        const bool do_tri = n_tri > 0 && (n_matvec == 0 || n_tri <= n_matvec);
        if (do_tri) {
            auto &lane = lanes[first_tri];
            const bool ok = mxp_spotrs_f64_vec(cfg.N, arena, lane.z.data(), scalar_acc, nullptr) == 0;
            mxp_batch_after_precond(lane, cfg, ok);
        } else {
            auto &lane = lanes[first_matvec];
            if (lane.step == MxpBatchPcgStep::Matvec) {
                mxp_matvec_scaled_f64(cfg.N, true, A, lda, cfg.scale_exp, scale_down,
                                      lane.p.data(), lane.q.data(), ws.tmp_x, scalar_partials);
            } else {
                mxp_matvec_f64(cfg.N, true, A, lda, lane.x, lane.q.data(), scalar_partials);
            }
            mxp_batch_after_matvec(lane, cfg);
        }
    }
    for (const auto &lane : lanes) {
        max_iters = std::max(max_iters, lane.total_iters);
        worst_hpl = std::max(worst_hpl, lane.hpl);
    }
    return true;
}

static bool mxp_stage1_pcg_batch4(
    const MxpKrylovParams &cfg, const double *A, int lda, const MxpArena &arena, double scale_down,
    const double *b, int ldb, double *x, int nw, MxpKrylovBatchScratch &ws,
    int &max_iters, double &worst_hpl,
    std::vector<double> &scalar_partials, std::vector<float> &scalar_acc) {
    const size_t count = static_cast<size_t>(cfg.N) * kMxpBatchRhs;
    try {
        ws.x.resize(count);
        ws.output.resize(count);
        if (!mxp_batch_prefix(cfg.N, A, lda, arena, cfg.scale_exp, b, ldb, ws.x.data(),
                                  ws.output.data(), nw, ws.partials, ws.xf, ws.tri_acc) ||
            !mxp_batch_pcg_continue(cfg, A, lda, arena, scale_down, b, ldb, ws.x.data(), ws.output.data(),
                                         nw, ws, max_iters, worst_hpl, scalar_partials, scalar_acc)) {
            return false;
        }
        std::memcpy(x, ws.x.data(), count * sizeof(double));
        return true;
    } catch (const std::bad_alloc &) {
        return false;
    }
}

static bool mxp_stage1_gmres_batch4(
    const MxpKrylovParams &cfg, const double *A, int lda, const MxpArena &arena, const int *ipiv,
    double scale_down, const double *b, int ldb, double *x, int nw, MxpKrylovBatchScratch &ws,
    int &max_iters, double &worst_hpl, std::vector<double> &scalar_partials, std::vector<float> &scalar_acc) {
    const size_t xs = static_cast<size_t>(cfg.N);
    const size_t count = xs * kMxpBatchRhs;
    try {
        ws.x.resize(count);
        ws.input.resize(count);
        ws.output.resize(count);
        MxpGmresLane lanes[kMxpBatchRhs];
        for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
            lanes[rhs].start(cfg, b + static_cast<size_t>(rhs) * ldb, ws.x.data() + rhs * xs);
            if (lanes[rhs].step != MxpGmresStep::InitialSolve) return false;
        }
        for (;;) {
            int first_tri = -1, first_matvec = -1;
            int n_tri = 0, n_matvec = 0;
            for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
                const auto step = lanes[rhs].step;
                if (step == MxpGmresStep::Failed) return false;
                if (step == MxpGmresStep::InitialSolve || step == MxpGmresStep::Precondition) {
                    if (n_tri++ == 0) first_tri = rhs;
                } else if (step != MxpGmresStep::Done) {
                    if (n_matvec++ == 0) first_matvec = rhs;
                }
            }
            if (n_tri + n_matvec == 0) break;
            if (n_tri == kMxpBatchRhs) {
                for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
                    std::memcpy(ws.input.data() + rhs * xs, lanes[rhs].solve_input(cfg.N), xs * sizeof(double));
                }
                if (!mxp_batch_tri_solve(cfg.N, arena, ipiv, ws.input.data(), nw, ws.xf, ws.tri_acc)) return false;
                for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
                    auto &lane = lanes[rhs];
                    std::memcpy(lane.solve_input(cfg.N), ws.input.data() + rhs * xs, xs * sizeof(double));
                    lane.after_solve(cfg, true);
                }
                continue;
            }
            if (n_matvec == kMxpBatchRhs) {
                for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
                    auto &lane = lanes[rhs];
                    const bool krylov = lane.step == MxpGmresStep::KrylovMatvec;
                    mxp_copy_krylov_matvec_vec(cfg.N, lane.matvec_input(cfg.N), ws.input.data() + rhs * xs,
                                               krylov && cfg.scale_exp > 0, scale_down);
                }
                if (!mxp_batch_matvec(cfg.N, false, A, lda, ws.input.data(), ws.output.data(), nw, ws.partials)) {
                    return false;
                }
                for (int rhs = 0; rhs < kMxpBatchRhs; ++rhs) {
                    auto &lane = lanes[rhs];
                    const bool krylov = lane.step == MxpGmresStep::KrylovMatvec;
                    mxp_copy_krylov_matvec_vec(cfg.N, ws.output.data() + rhs * xs, lane.w.data(),
                                               krylov && cfg.scale_exp < 0, scale_down);
                    if (krylov) lane.after_product(cfg);
                    else lane.after_residual(cfg);
                }
                continue;
            }
            /* Advance the smaller pending group so the lanes can regroup. */
            const bool do_tri = n_tri > 0 && (n_matvec == 0 || n_tri <= n_matvec);
            auto &lane = lanes[do_tri ? first_tri : first_matvec];
            mxp_gmres_advance_scalar(cfg, lane, A, lda, arena, ipiv, scale_down,
                                     ws.tmp_x, scalar_partials, scalar_acc, nullptr);
        }
        for (const auto &lane : lanes) {
            max_iters = std::max(max_iters, lane.reported_iters);
            worst_hpl = std::max(worst_hpl, lane.hpl);
        }
        std::memcpy(x, ws.x.data(), count * sizeof(double));
        return true;
    } catch (const std::bad_alloc &) {
        return false;
    }
}
#endif

/* ============================================================================
 * 9. Unified Three-Stage Adaptive Rocket Orchestrator
 * ============================================================================ */

#ifdef OZAKI_ENABLE_TEST_HOOKS
static thread_local bool g_mxp_fail_after_factor_for_test = false;
struct MxpBatchTestStats {
    int workers;
    int waves;
    int scalar;
};
static thread_local MxpBatchTestStats g_mxp_batch_stats_for_test = {};
#endif

static int solve_mxp_common(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const double *A, int lda, double *B, int ldb,
    const ozaki_mxp_options_t *opts, ozaki_mxp_info_t *out_info,
    bool is_chol) try {
#ifdef OZAKI_ENABLE_TEST_HOOKS
    g_mxp_batch_stats_for_test = {};
#endif
    const uint64_t t_total0 = ozaki_mtl_now_ns();
    if (out_info) std::memset(out_info, 0, sizeof(*out_info));

    if (!ctx || N < 0 || nrhs < 0) return -1;
    const int min_ld = (N > 0) ? N : 1;
    if (lda < min_ld || ldb < min_ld) return -1;

    ozaki_mxp_options_t raw;
    if (opts) {
        raw = *opts;
    } else {
        ozaki_mxp_options_init(&raw);
    }

    if (raw.stage1_prec < OZAKI_MXP_PREC_AUTO || raw.stage1_prec > OZAKI_MXP_PREC_FP8) return -1;
    const int stage2_s = (raw.stage2_s == 0) ? 10 : raw.stage2_s;
    const int stage3_s = (raw.stage3_s == 0) ? 16 : raw.stage3_s;
    const int max_krylov = (raw.max_krylov_iters == 0) ? 24 : raw.max_krylov_iters;
    const double target_hpl = (raw.target_hpl_err <= 0.0) ? 0.01 : raw.target_hpl_err;
    if (stage2_s < 8 || stage2_s > 14 ||
        stage3_s < 14 || stage3_s > OZAKI_MAX_MODULI ||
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
    if (!mxp_matrices_disjoint(A, N, N, lda, sizeof(double), B, N, nrhs, ldb, sizeof(double))) {
        return -1;
    }

    ozaki_metal_zgemm_runtime_t rt = {};
    if (ozaki_metal_get_zgemm_runtime(ctx, &rt) != 0 || !rt.dev || !rt.queue) return -1;

    int req_prec = raw.stage1_prec;
    if (req_prec == OZAKI_MXP_PREC_AUTO) {
        req_prec = mxp_parse_prec_env();
    }

    ozaki_mxp_info_t info = {};

    /* Helper to run Stage 2 (Ozaki-II IR) -> Stage 3 (full s_fallback) or Stage 3 directly. */
    const auto run_stage23 = [&](bool skip_stage2, bool from_stage1, int reason, bool budget_fallback = false) -> int {
        ozaki_ir_options_t ir_opts;
        ozaki_ir_options_init(&ir_opts);
        ir_opts.solver_opts = raw.solver_opts;
        if (budget_fallback) {
            auto &trailing = ir_opts.solver_opts.trailing_backend;
            if (opts && trailing == OZAKI_BACKEND_METAL) return -2;
            if (trailing == OZAKI_BACKEND_AUTO || trailing == OZAKI_BACKEND_METAL) {
                const int panel = ir_opts.solver_opts.panel_backend;
                trailing = panel == OZAKI_BACKEND_AUTO ? ozaki_cpu_resolve_auto_backend(1) : panel;
            }
        }
        ozaki_metal_ctx_t *stage_ctx = budget_fallback ? nullptr : ctx;
        ir_opts.s_factor = skip_stage2 ? stage3_s : stage2_s;
        ir_opts.s_fallback = stage3_s;
        ir_opts.max_iters = skip_stage2 ? 4 : 10;
        ir_opts.target_hpl_err = target_hpl;
        ir_opts.use_gpu_residual = 0;

        ozaki_ir_info_t ir_info = {};
        const int rc = is_chol
            ? ozaki_metal_dposv_ir(stage_ctx, N, nrhs, A, lda, B, ldb, &ir_opts, &ir_info)
            : ozaki_metal_dgesv_ir(stage_ctx, N, nrhs, A, lda, B, ldb, &ir_opts, &ir_info);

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

    /* Forced Stage 3 / Stage 2 bypass paths */
    if (req_prec == OZAKI_MXP_PREC_STAGE3_ONLY || (raw.disable_stage1 && raw.disable_stage2)) {
        return run_stage23(true, false, OZAKI_MXP_ESCALATE_FORCED);
    }
    if (req_prec == OZAKI_MXP_PREC_STAGE2_ONLY || raw.disable_stage1) {
        return run_stage23(false, false, OZAKI_MXP_ESCALATE_FORCED);
    }

    /* Resolve Metal 4 pipelines & active Stage 1 precision BEFORE preflight+pack so we can
     * fuse preflight scan + arena pack into ONE single pass over A_f64! */
    std::shared_ptr<MxpMetalPipelines> pipes = mxp_get_pipelines(rt);
    if (!pipes) {
        return run_stage23(raw.disable_stage2 != 0, true, OZAKI_MXP_ESCALATE_FACTOR_GUARD);
    }

    int active_prec = OZAKI_MXP_PREC_FP16;
    if (req_prec == OZAKI_MXP_PREC_FP32) {
        active_prec = OZAKI_MXP_PREC_FP32;
    } else if (req_prec == OZAKI_MXP_PREC_BF16) {
        if (mxp_ensure_bf16(*pipes, rt)) {
            active_prec = OZAKI_MXP_PREC_BF16;
        } else {
            active_prec = OZAKI_MXP_PREC_FP16;
        }
    } else if (req_prec == OZAKI_MXP_PREC_FP8) {
        if (mxp_ensure_fp8(*pipes, rt)) {
            active_prec = OZAKI_MXP_PREC_FP8;
        } else {
            active_prec = OZAKI_MXP_PREC_FP16;
        }
    } else {
        /* AUTO on Apple10 picks BF16 for large SPD Cholesky (faster, overflow-free,
         * hpl <= 1e-4) and stays FP16 for LU & smaller N (never auto-selects FP8). */
        if (req_prec == OZAKI_MXP_PREC_AUTO && is_chol && rt.supports_apple10 && N >= 4096 && mxp_ensure_bf16(*pipes, rt)) {
            active_prec = OZAKI_MXP_PREC_BF16;
        } else {
            active_prec = OZAKI_MXP_PREC_FP16;
        }
    }

    /* Choose resident arena storage precision (OZAKI_MXP_RESIDENT={auto,f32,f16,bf16}).
     * Wave 2 AUTO enables 2-byte resident trailing + 64KB exact-FP32 diagonal overlay
     * for N >= 2048 (Chol FP16/BF16 & LU FP16), halving arena footprint (536MB @ 16K)
     * and eliminating per-step f32->f16 scaling while preserving exact FP32 diagonals
     * (automatic retry on A_f32 if 2B range guard triggers). FP32/FP8/LU-BF16 stay FP32. */
    MxpStorePrec store_prec = MXP_STORE_FP32;
    {
        const char *res_env = std::getenv("OZAKI_MXP_RESIDENT");
        if (res_env && (strcasecmp(res_env, "f32") == 0 || strcasecmp(res_env, "fp32") == 0)) {
            store_prec = MXP_STORE_FP32;
        } else if (res_env && (strcasecmp(res_env, "f16") == 0 || strcasecmp(res_env, "fp16") == 0)) {
            store_prec = (active_prec == OZAKI_MXP_PREC_FP16) ? MXP_STORE_FP16 : MXP_STORE_FP32;
        } else if (res_env && strcasecmp(res_env, "bf16") == 0) {
            store_prec = (active_prec == OZAKI_MXP_PREC_BF16) ? MXP_STORE_BF16 : MXP_STORE_FP32;
        } else if (N >= 2048) {
            if (active_prec == OZAKI_MXP_PREC_FP16) {
                store_prec = MXP_STORE_FP16;
            } else if (is_chol && active_prec == OZAKI_MXP_PREC_BF16) {
                store_prec = MXP_STORE_BF16;
            }
        }
    }

    /* O(N) fast sample (<0.02 ms): rejects wide_1e+-40 / non-finite / non-pos diag with
     * ZERO arena allocation AND supplies an accurate scale_exp for fused 1-pass pack! */
    double samp_max = 0.0, samp_min_nz = DBL_MAX;
    bool samp_nf = false, samp_nonpos = false;
    mxp_preflight_sample_f64(N, A, lda, is_chol, samp_max, samp_min_nz, samp_nf, samp_nonpos);
    if (samp_nf) {
        return run_stage23(raw.disable_stage2 != 0, true, OZAKI_MXP_ESCALATE_RANGE_PREFLIGHT);
    }
    if (is_chol && samp_nonpos) {
        return run_stage23(raw.disable_stage2 != 0, true, OZAKI_MXP_ESCALATE_NON_SPD_RETRY);
    }
    int samp_exp_max = 0, samp_exp_min = 0;
    if (samp_max > 0.0 && samp_min_nz > 0.0 && samp_min_nz <= samp_max) {
        (void)std::frexp(samp_max, &samp_exp_max);
        (void)std::frexp(samp_min_nz, &samp_exp_min);
        if ((samp_exp_max - samp_exp_min) > kMxpMaxRangeBits ||
            samp_exp_max > kMxpMaxAbsExp || samp_exp_max < -kMxpMaxAbsExp) {
            return run_stage23(raw.disable_stage2 != 0, true, OZAKI_MXP_ESCALATE_RANGE_PREFLIGHT);
        }
    }

    const auto compute_scale_exp = [&](int exp_m) -> int {
        if (!is_chol) return exp_m;
        const int k_half = (exp_m >= 0) ? (exp_m / 2) : -((-exp_m + 1) / 2);
        return 2 * k_half;
    };

    int scale_exp = (samp_max > 0.0) ? compute_scale_exp(samp_exp_max) : 0;
    double scale_down = std::ldexp(1.0, -scale_exp);
    if (!std::isfinite(scale_down) || scale_down == 0.0) {
        scale_exp = 0;
        scale_down = 1.0;
    }

    /* Stage 1: Allocate arena & run FUSED 1-PASS preflight + pack over A_f64! */
    MxpArena arena;
    const auto profile = ozaki_metal_resource_profile(ctx);
    const uint64_t work_limit = ozaki_mtl_profile_working_set_limit(
        rt.dev.recommendedMaxWorkingSetSize, profile, UINT64_MAX);
    const uint64_t plane_threshold = ozaki_mtl_profile_idle_plane_limit(profile);
    const uint64_t elements = static_cast<uint64_t>(N) * N;
    const bool large_balanced_matrix = profile == OZAKI_RESOURCE_PROFILE_BALANCED &&
        elements >= plane_threshold / sizeof(double);
    const bool force_cache = mxp_parse_bool_env("OZAKI_MXP_ARENA_CACHE", false);
    const uint64_t idle_limit = force_cache ? UINT64_MAX : (large_balanced_matrix ? 0 : plane_threshold);
    /* Mapped 2B planes release physical pages promptly when their Metal owner is dropped. */
    const bool profile_mapped = large_balanced_matrix ||
        (profile == OZAKI_RESOURCE_PROFILE_BACKGROUND && elements >= plane_threshold / sizeof(uint16_t));
    const bool map_backing = (N >= 24576 || profile_mapped) &&
        mxp_store_elem_bytes(store_prec) == 2 && req_prec != OZAKI_MXP_PREC_FP8;
    const MxpArenaAllocResult arena_result = arena.alloc(
        rt.dev, N, store_prec, map_backing, work_limit, idle_limit);
    if (arena_result == MxpArenaAllocResult::WorkspaceLimit) {
        return run_stage23(raw.disable_stage2 != 0, false, OZAKI_MXP_ESCALATE_FACTOR_GUARD, true);
    }
    if (arena_result == MxpArenaAllocResult::OutOfMemory) return -2;
    const bool arena_ready = arena_result == MxpArenaAllocResult::Success;
    const MxpPreflightResult pf = mxp_preflight_and_pack_f64(
        N, A, lda, is_chol, arena_ready ? &arena : nullptr, scale_down);

    if (pf.has_nonfinite || !(pf.max_abs > 0.0) || !(pf.min_nz > 0.0) || pf.min_nz > pf.max_abs) {
        arena.release();
        const int rsn = (is_chol && pf.has_nonpos_diag && !pf.has_nonfinite)
            ? OZAKI_MXP_ESCALATE_NON_SPD_RETRY : OZAKI_MXP_ESCALATE_RANGE_PREFLIGHT;
        return run_stage23(raw.disable_stage2 != 0, true, rsn);
    }
    if (is_chol && pf.has_nonpos_diag) {
        arena.release();
        return run_stage23(raw.disable_stage2 != 0, true, OZAKI_MXP_ESCALATE_NON_SPD_RETRY);
    }

    int exp_max = 0, exp_min_nz = 0;
    (void)std::frexp(pf.max_abs, &exp_max);
    (void)std::frexp(pf.min_nz, &exp_min_nz);
    if ((exp_max - exp_min_nz) > kMxpMaxRangeBits ||
        exp_max > kMxpMaxAbsExp || exp_max < -kMxpMaxAbsExp) {
        arena.release();
        return run_stage23(raw.disable_stage2 != 0, true, OZAKI_MXP_ESCALATE_RANGE_PREFLIGHT);
    }
    if (!arena_ready) {
        return run_stage23(raw.disable_stage2 != 0, true, OZAKI_MXP_ESCALATE_FACTOR_GUARD);
    }
    info.stage1_prec_used = active_prec;

    const uint64_t tf0 = ozaki_mtl_now_ns();
    const int exact_scale_exp = compute_scale_exp(exp_max);
    const int max_drift = (store_prec == MXP_STORE_FP16) ? 4 : 48;
    if (samp_max == 0.0 || std::abs(exact_scale_exp - scale_exp) > max_drift) {
        scale_exp = exact_scale_exp;
        scale_down = std::ldexp(1.0, -scale_exp);
        if (!std::isfinite(scale_down) || scale_down == 0.0) {
            arena.release();
            return run_stage23(raw.disable_stage2 != 0, true, OZAKI_MXP_ESCALATE_RANGE_PREFLIGHT);
        }
        mxp_pack_f64_to_arena(N, A, lda, arena, scale_down, is_chol);
    }

    std::vector<int> ipiv;
    if (!is_chol) {
        try {
            ipiv.resize(static_cast<size_t>(N), 0);
        } catch (...) {
            return -2;
        }
    }

    const auto available_scratch = [&] {
        if (work_limit == UINT64_MAX) return work_limit;
        const uint64_t used = arena.byte_len + arena.buf_diag.length;
        return used < work_limit ? work_limit - used : uint64_t{0};
    };
    MxpPackScratch scratch;
    scratch.acquire(rt.dev, idle_limit, available_scratch());
    MxpStage1Timings tm = {};
    int fact_rc = is_chol
        ? mxp_stage1_chol_factor(rt, *pipes, active_prec, raw.nb, N, arena, scratch, tm)
        : mxp_stage1_lu_factor(rt, *pipes, active_prec, raw.nb, N, arena, scratch, ipiv.data(), tm);

    /* If resident 2B arena hit overflow/guard (rc == 2), cleanly retry Stage 1 on A_f32! */
    if (fact_rc == 2 && !scratch.limit_hit && arena.store_prec != MXP_STORE_FP32) {
        if (work_limit != UINT64_MAX) scratch.release();
        arena.release();
        const MxpArenaAllocResult retry_result = arena.alloc(
            rt.dev, N, MXP_STORE_FP32, false, work_limit, idle_limit);
        if (retry_result == MxpArenaAllocResult::OutOfMemory) return -2;
        if (retry_result != MxpArenaAllocResult::Success) {
            scratch.release();
            std::vector<int>().swap(ipiv);
            return run_stage23(raw.disable_stage2 != 0, true, OZAKI_MXP_ESCALATE_FACTOR_GUARD,
                               retry_result == MxpArenaAllocResult::WorkspaceLimit);
        }
        if (work_limit != UINT64_MAX) scratch.acquire(rt.dev, idle_limit, available_scratch());
        scale_exp = exact_scale_exp;
        scale_down = std::ldexp(1.0, -scale_exp);
        mxp_pack_f64_to_arena(N, A, lda, arena, scale_down, is_chol);
        fact_rc = is_chol
            ? mxp_stage1_chol_factor(rt, *pipes, active_prec, raw.nb, N, arena, scratch, tm)
            : mxp_stage1_lu_factor(rt, *pipes, active_prec, raw.nb, N, arena, scratch, ipiv.data(), tm);
    }

    if (scratch.limit_hit) {
        scratch.release();
        arena.release();
        return run_stage23(raw.disable_stage2 != 0, true, OZAKI_MXP_ESCALATE_FACTOR_GUARD, true);
    }
    info.stage1_factor_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tf0);
    info.gpu_trailing_ms = tm.gpu_trailing_ms;
    info.cpu_panel_ms = tm.cpu_panel_ms;
    info.cpu_trsm_ms = tm.cpu_trsm_ms;
    info.cpu_swap_ms = tm.cpu_swap_ms;
    info.lookahead_overlap_ms = tm.lookahead_overlap_ms;

    if (fact_rc < 0) {
        return fact_rc;
    }
    if (fact_rc > 0) {
        scratch.release();
        arena.release();
        std::vector<int>().swap(ipiv);
        const int rsn = is_chol ? OZAKI_MXP_ESCALATE_NON_SPD_RETRY : OZAKI_MXP_ESCALATE_FACTOR_GUARD;
        return run_stage23(raw.disable_stage2 != 0, true, rsn);
    }
#ifdef OZAKI_ENABLE_TEST_HOOKS
    if (g_mxp_fail_after_factor_for_test) {
        g_mxp_fail_after_factor_for_test = false;
        throw std::bad_alloc();
    }
#endif

    /* Stage 1 True-FP64 Precision Recovery (FGMRES-IR for LU / PCG-IR for Cholesky). */
    const uint64_t tk0 = ozaki_mtl_now_ns();
    const size_t n_sz = static_cast<size_t>(N);
    const size_t nrhs_sz = static_cast<size_t>(nrhs);
    std::vector<double> x_sol;
    std::vector<double> scratch_partials;
    std::vector<float> trisolve_acc;
    try {
        x_sol.resize(n_sz * nrhs_sz, 0.0);
    } catch (...) {
        return -2;
    }

    double worst_hpl = 0.0;
    int max_col_iters = 0;
    int krylov_fail_reason = 0;
    const double eff_target_hpl = (N < 100)
        ? std::max(target_hpl, 1.0 / static_cast<double>(N))
        : target_hpl;

    /* Prepare optional Single-CB GPU Triangular Solver buffers (opt-in via OZAKI_MXP_GPU_TRISOLVE=1;
     * CPU persistent-team 4-col NEON trisolve is 2-2.5x faster on M5 Pro due to AGX dispatch latency). */
    MxpGpuTrisolveCtx gpu_trsv;
    const bool want_gpu_trsv = mxp_parse_bool_env("OZAKI_MXP_GPU_TRISOLVE", false);
    if (want_gpu_trsv && arena.buf) {
        if (scratch.ensure(rt.dev, scratch.buf_trsv_x, n_sz * sizeof(float)) &&
            scratch.ensure(rt.dev, scratch.buf_trsv_bad, 256u)) {
            gpu_trsv.rt = &rt;
            gpu_trsv.pipes = pipes.get();
            gpu_trsv.buf_x = scratch.buf_trsv_x;
            gpu_trsv.buf_bad = scratch.buf_trsv_bad;
            gpu_trsv.enabled = true;
        }
    }

    try {
#if defined(__APPLE__) && defined(__aarch64__)
        int batch_workers = 0;
        const bool resident_2b =
            (active_prec == OZAKI_MXP_PREC_FP16 && arena.store_prec == MXP_STORE_FP16) ||
            (active_prec == OZAKI_MXP_PREC_BF16 && arena.store_prec == MXP_STORE_BF16);
        if (N >= 1024 && nrhs >= kMxpBatchRhs && resident_2b && arena.diag_f32() &&
            req_prec != OZAKI_MXP_PREC_FP8 && !want_gpu_trsv &&
            mxp_parse_bool_env("OZAKI_MXP_TRISOLVE_COL", true)) {
            int sme = 0, neon = 0;
            if (ozaki_cpu_sme_neon_available()) {
                ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
                batch_workers = ozaki_cpu_limit_threads(std::clamp(sme + neon, 1, kMxpAllTeamMax));
            } else {
                batch_workers = ozaki_cpu_limit_threads(std::min(mxp_hw_ncpu(), kMxpAllTeamMax));
            }
        }
        MxpKrylovBatchScratch batch_scratch;
        const MxpKrylovParams batch_params = {N, scale_exp, pf.norm_a_inf, max_krylov, eff_target_hpl};
        int next_batch_col = 0;
#endif
        for (int c = 0; c < nrhs; ++c) {
            const double *bc = B + static_cast<size_t>(c) * static_cast<size_t>(ldb);
            double *xc = x_sol.data() + static_cast<size_t>(c) * n_sz;
#if defined(__APPLE__) && defined(__aarch64__)
            if (batch_workers > 0 && c == next_batch_col && nrhs - c >= kMxpBatchRhs) {
                next_batch_col = c + kMxpBatchRhs;
                const bool committed = is_chol
                    ? mxp_stage1_pcg_batch4(batch_params, A, lda, arena, scale_down, bc, ldb, xc, batch_workers,
                                             batch_scratch, max_col_iters, worst_hpl, scratch_partials, trisolve_acc)
                    : mxp_stage1_gmres_batch4(batch_params, A, lda, arena, ipiv.data(), scale_down, bc, ldb, xc,
                                               batch_workers, batch_scratch, max_col_iters, worst_hpl,
                                               scratch_partials, trisolve_acc);
                if (committed) {
#ifdef OZAKI_ENABLE_TEST_HOOKS
                    g_mxp_batch_stats_for_test.workers = batch_workers;
                    ++g_mxp_batch_stats_for_test.waves;
#endif
                    c = next_batch_col - 1;
                    continue;
                }
                // Replay this wave from B, then resume batching at the next wave.
                batch_scratch = {};
            }
#endif
#ifdef OZAKI_ENABLE_TEST_HOOKS
            ++g_mxp_batch_stats_for_test.scalar;
#endif
            int col_iters = 0;
            double col_hpl = INFINITY;
            const int krc = is_chol
                ? mxp_stage1_pcg_ir_col(
                      N, A, lda, arena,
                      scale_exp, scale_down, pf.norm_a_inf,
                      bc, xc, max_krylov, eff_target_hpl,
                      col_iters, col_hpl, scratch_partials, trisolve_acc, &gpu_trsv)
                : mxp_stage1_gmres_ir_col(
                      N, A, lda, arena, ipiv.data(),
                      scale_exp, scale_down, pf.norm_a_inf,
                      bc, xc, max_krylov, eff_target_hpl,
                      col_iters, col_hpl, scratch_partials, trisolve_acc, &gpu_trsv);
            if (col_iters > max_col_iters) max_col_iters = col_iters;
            if (krc != 0 || !(col_hpl <= eff_target_hpl)) {
                krylov_fail_reason = (krc > 0) ? krc : OZAKI_MXP_ESCALATE_KRYLOV_NONCONVERGED;
                break;
            }
            if (col_hpl > worst_hpl) worst_hpl = col_hpl;
        }
    } catch (const std::bad_alloc &) {
        return -2;
    }
    info.stage1_krylov_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - tk0);
    info.krylov_iters = max_col_iters;

    if (krylov_fail_reason != 0) {
        /* Release Stage 1 storage before Stage 2 allocates the FP64 arena. */
        gpu_trsv = {};
        scratch.release();
        arena.release();
        std::vector<int>().swap(ipiv);
        std::vector<double>().swap(x_sol);
        std::vector<double>().swap(scratch_partials);
        std::vector<float>().swap(trisolve_acc);
        return run_stage23(raw.disable_stage2 != 0, true, krylov_fail_reason);
    }

    /* Stage 1 converged cleanly! Write verified FP64 solution X into B (padding rows untouched). */
    for (int c = 0; c < nrhs; ++c) {
        std::memcpy(B + static_cast<size_t>(c) * static_cast<size_t>(ldb),
                    x_sol.data() + static_cast<size_t>(c) * n_sz,
                    n_sz * sizeof(double));
    }
    info.stage_used = 1;
    info.escalated_1_to_2 = 0;
    info.escalated_2_to_3 = 0;
    info.escalate_reason = OZAKI_MXP_ESCALATE_NONE;
    info.final_hpl_err = worst_hpl;
    info.total_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - t_total0);
    if (out_info) *out_info = info;
    scratch.solved = true;
    arena.solved = true;
    return 0;
} catch (const std::bad_alloc &) {
    return -2;
} catch (const std::length_error &) {
    return -2;
} catch (...) {
    return -1;
}

} /* anonymous namespace */

/* ============================================================================
 * Public C API
 * ============================================================================ */

void ozaki_mxp_options_init(ozaki_mxp_options_t *opts) {
    if (!opts) return;
    std::memset(opts, 0, sizeof(*opts));
    opts->stage1_prec      = OZAKI_MXP_PREC_AUTO;
    opts->stage2_s         = 10;
    opts->stage3_s         = 16;
    opts->max_krylov_iters = 24;
    opts->nb               = 0;
    opts->disable_stage1   = 0;
    opts->target_hpl_err   = 0.01;
    opts->disable_stage2   = 0;
    ozaki_solver_options_init(&opts->solver_opts);
    /* Enable Stage 2/3 chip-adaptive nb (e.g. 1024->1536 on Apple10) instead of fixed 256. */
    opts->solver_opts.nb   = 0;
}

int ozaki_metal_dgesv_mxp(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const double *A, int lda, double *B, int ldb,
    const ozaki_mxp_options_t *opts, ozaki_mxp_info_t *out_info) {
    return solve_mxp_common(ctx, N, nrhs, A, lda, B, ldb, opts, out_info, false);
}

int ozaki_metal_dposv_mxp(
    ozaki_metal_ctx_t *ctx, int N, int nrhs,
    const double *A, int lda, double *B, int ldb,
    const ozaki_mxp_options_t *opts, ozaki_mxp_info_t *out_info) {
    return solve_mxp_common(ctx, N, nrhs, A, lda, B, ldb, opts, out_info, true);
}

/* ============================================================================
 * Internal C-Callable Direct Kernel Test Hooks (non-ABI)
 * ============================================================================ */

void ozaki_mxp_trim_workspace(ozaki_metal_ctx_t * /*ctx*/) {
    std::lock_guard<std::mutex> lock(g_mxp_res_cache.mu);
    ++g_mxp_res_cache.generation;
    g_mxp_res_cache.arena.clear();
    g_mxp_res_cache.scratch.clear();
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
extern "C" void ozaki_mxp_batch_stats_for_test(int *workers, int *waves, int *scalar) {
    *workers = g_mxp_batch_stats_for_test.workers;
    *waves = g_mxp_batch_stats_for_test.waves;
    *scalar = g_mxp_batch_stats_for_test.scalar;
}

extern "C" int ozaki_mxp_arena_backing_for_test(ozaki_metal_ctx_t *ctx) {
    @autoreleasepool {
        ozaki_metal_zgemm_runtime_t rt = {};
        if (ozaki_metal_get_zgemm_runtime(ctx, &rt) != 0 || !rt.dev) return 0;
        ozaki_mxp_trim_workspace(ctx);
        __weak id<MTLBuffer> old_buffer = nil;
        {
            MxpArena arena;
            if (arena.alloc(rt.dev, 64, MXP_STORE_FP16) != MxpArenaAllocResult::Success) return 0;
            old_buffer = arena.buf;
            arena.solved = true;
        }
        @autoreleasepool {
            if (!old_buffer) return 0;
        }
        {
            MxpArena arena;
            if (arena.alloc(rt.dev, 64, MXP_STORE_FP16, false, 0) != MxpArenaAllocResult::WorkspaceLimit ||
                old_buffer) return 0;
        }
        void *mapped_address = nullptr;
        bool ok = true;
        for (const bool mapped : {false, true, false, true}) {
            MxpArena arena;
            if (arena.alloc(rt.dev, 64, MXP_STORE_FP16, mapped) != MxpArenaAllocResult::Success) {
                ok = false;
                break;
            }
            ok &= old_buffer == nil && arena.mapped == mapped && arena.buf.contents == arena.mem;
            arena.u16_ptr()[0] = UINT16_C(0x3c00);
            if (mapped) mapped_address = arena.mem;
            old_buffer = arena.buf;
            arena.solved = true;
        }
        bool cached;
        @autoreleasepool {
            cached = old_buffer != nil;
        }
        if (ozaki_metal_simulate_pressure_for_test(1) <= 0) return 0;
        const bool unmapped = mapped_address &&
            msync(mapped_address, ozaki_mtl_host_page_size(), MS_SYNC) == -1 && errno == ENOMEM;
        return ok && cached && old_buffer == nil && unmapped;
    }
}

uint64_t ozaki_mxp_cached_workspace_bytes_for_test(void) {
    std::lock_guard<std::mutex> lock(g_mxp_res_cache.mu);
    const auto &arena = g_mxp_res_cache.arena;
    const auto &scratch = g_mxp_res_cache.scratch;
    return arena.byte_len + arena.buf_diag.length + mxp_scratch_workspace_bytes(scratch);
}

extern "C" int ozaki_mxp_arena_layout_for_test(
    int N, int prec, size_t max_buffer, int *ld, size_t *bytes, size_t *diag_bytes) {
    const MxpStorePrec store = prec == OZAKI_MXP_PREC_FP16 ? MXP_STORE_FP16
        : (prec == OZAKI_MXP_PREC_BF16 ? MXP_STORE_BF16 : MXP_STORE_FP32);
    MxpArenaLayout layout;
    if (!mxp_compute_arena_layout(N, store, 16384u, max_buffer, layout)) return 0;
    *ld = layout.ld;
    *bytes = layout.aligned_bytes;
    *diag_bytes = layout.diag_bytes;
    return 1;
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
    MxpLaswpCycleBuilder cycles;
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

extern "C" int ozaki_mxp_clamped_workers_for_test(void) {
    MxpPreflightPackCtx preflight = {};
    preflight.fuse_reduce = true;
    preflight.expected_workers = 2;
    mxp_preflight_pack_worker(0, 1, &preflight);
    MxpSgetrfLeafTeamCtx panel = {};
    panel.expected_workers = 2;
    mxp_sgetrf_leaf_team_worker(0, 1, &panel);
    MxpTriSolveTeamCtx tri = {};
    tri.expected_workers = 2;
    mxp_trisolve_team_worker(0, 1, &tri);
    MxpGemvF64Ctx matvec = {};
    matvec.fuse_reduce = true;
    matvec.nw_used = 2;
    mxp_gemv_general_col_f64_worker(0, 1, &matvec);
    mxp_gemv_sym_lower_f64_worker(0, 1, &matvec);
#if defined(__APPLE__) && defined(__aarch64__)
    MxpBatchTriCtx batch_tri = {};
    batch_tri.expected_workers = 2;
    mxp_batch_tri_worker<MXP_STORE_FP16>(0, 1, &batch_tri);
    MxpBatchMatvecCtx batch_matvec = {};
    batch_matvec.expected_workers = 2;
    mxp_batch_matvec_worker<true>(0, 1, &batch_matvec);
    mxp_batch_matvec_worker<false>(0, 1, &batch_matvec);
    if (batch_tri.completed || batch_matvec.completed) return 0;
#endif
    return !preflight.started && !panel.started && !tri.completed && !matvec.completed;
}

extern "C" int ozaki_mxp_thread_discipline_for_test(double *wait_cpu_ms) try {
    if (!wait_cpu_ms) return -1;
    *wait_cpu_ms = ozaki_mtl_test_barrier_wait_cpu_ms<MxpTeamBarrier>();
    return ozaki_mtl_test_team_width(kMxpAllTeamMax, mxp_run_team_or_gcd);
} catch (...) {
    return -1;
}

extern "C" int ozaki_mxp_factor_oom_for_test(
    ozaki_metal_ctx_t *ctx, int N, const double *A, int lda, double *B, int ldb, int is_chol) {
    ozaki_mxp_options_t opts;
    ozaki_mxp_options_init(&opts);
    opts.stage1_prec = OZAKI_MXP_PREC_FP16;
    g_mxp_fail_after_factor_for_test = true;
    const int rc = is_chol ? ozaki_metal_dposv_mxp(ctx, N, 1, A, lda, B, ldb, &opts, nullptr)
                           : ozaki_metal_dgesv_mxp(ctx, N, 1, A, lda, B, ldb, &opts, nullptr);
    const bool injected = !g_mxp_fail_after_factor_for_test;
    g_mxp_fail_after_factor_for_test = false;
    return injected ? rc : -1;
}

extern "C" int ozaki_mxp_bf16_supported_for_test(ozaki_metal_ctx_t *ctx) {
    if (!ctx) return -1;
    ozaki_metal_zgemm_runtime_t rt = {};
    if (ozaki_metal_get_zgemm_runtime(ctx, &rt) != 0 || !rt.dev || !rt.queue) return -1;
    auto pipes = mxp_get_pipelines(rt);
    if (!pipes) return -1;
    return mxp_ensure_bf16(*pipes, rt) ? 1 : 0;
}

extern "C" int ozaki_mxp_fp8_supported_for_test(ozaki_metal_ctx_t *ctx) {
    if (!ctx) return -1;
    ozaki_metal_zgemm_runtime_t rt = {};
    if (ozaki_metal_get_zgemm_runtime(ctx, &rt) != 0 || !rt.dev || !rt.queue) return -1;
    auto pipes = mxp_get_pipelines(rt);
    if (!pipes) return -1;
    return mxp_ensure_fp8(*pipes, rt) ? 1 : 0;
}

/* Direct test wrapper for mxp_gemm_{f32,f16,bf16,fp8} (ColMajor float C = beta*C + alpha*A*B).
 * Returns 0 on success, 1 if BF16/FP8 unsupported on device, <0 on error. */
extern "C" int ozaki_mxp_gemm_f32_for_test(
    ozaki_metal_ctx_t *ctx, int prec,
    int M, int N, int K,
    float alpha, const float *A, int lda,
    const float *B, int ldb,
    float beta, float *C, int ldc) {
    if (!ctx || M <= 0 || N <= 0 || K <= 0 || !A || !B || !C || lda < M || ldb < K || ldc < M) {
        return -1;
    }
    if (prec != OZAKI_MXP_PREC_FP16 && prec != OZAKI_MXP_PREC_BF16 &&
        prec != OZAKI_MXP_PREC_FP32 && prec != OZAKI_MXP_PREC_FP8) {
        return -1;
    }
    ozaki_metal_zgemm_runtime_t rt = {};
    if (ozaki_metal_get_zgemm_runtime(ctx, &rt) != 0 || !rt.dev || !rt.queue) return -1;
    auto pipes = mxp_get_pipelines(rt);
    if (!pipes) return -1;
    if (prec == OZAKI_MXP_PREC_BF16 && !mxp_ensure_bf16(*pipes, rt)) return 1;
    if (prec == OZAKI_MXP_PREC_FP8  && !mxp_ensure_fp8(*pipes, rt))  return 1;

    float max_a = 0.0f, max_b = 0.0f;
    if (!mxp_scan_f32_rect(M, K, A, lda, max_a) || !mxp_scan_f32_rect(K, N, B, ldb, max_b)) {
        return -1;
    }
    int ea = 0, eb = 0;
    float sa = 1.0f, sb = 1.0f;
    if (prec != OZAKI_MXP_PREC_FP32) {
        mxp_compute_pow2_shift(max_a, ea, sa, prec);
        mxp_compute_pow2_shift(max_b, eb, sb, prec);
    }
    const float alpha_eff = static_cast<float>(static_cast<double>(alpha) * std::ldexp(1.0, ea + eb));
    if (!std::isfinite(alpha_eff)) return -1;

    const int m_pad = ozaki_mtl_round_up_i(M, pipes->tile_sn);
    const int n_pad = ozaki_mtl_round_up_i(N, pipes->tile_sm);
    const int k_pad = ozaki_mtl_round_up_i(K, 32);
    const size_t elem_b = mxp_prec_elem_bytes(prec);

    @autoreleasepool {
        const size_t a_bytes = static_cast<size_t>(lda) * static_cast<size_t>(K) * sizeof(float);
        const size_t b_bytes = static_cast<size_t>(ldb) * static_cast<size_t>(N) * sizeof(float);
        const size_t c_bytes = static_cast<size_t>(ldc) * static_cast<size_t>(N) * sizeof(float);
        id<MTLBuffer> bufA = [rt.dev newBufferWithBytes:A length:a_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [rt.dev newBufferWithBytes:B length:b_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC = [rt.dev newBufferWithBytes:C length:c_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> pA = [rt.dev newBufferWithLength:static_cast<size_t>(m_pad) * static_cast<size_t>(k_pad) * elem_b
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> pB = [rt.dev newBufferWithLength:static_cast<size_t>(n_pad) * static_cast<size_t>(k_pad) * elem_b
                                               options:MTLResourceStorageModeShared];
        if (!bufA || !bufB || !bufC || !pA || !pB) return -2;

        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (!enc) return -1;
        const bool ok =
            mxp_encode_pack_trans(enc, *pipes, prec, bufA, lda, 0, 0, M, K, m_pad, k_pad, sa, pA) &&
            mxp_encode_pack_copy(enc, *pipes, prec, bufB, ldb, 0, 0, N, K, n_pad, k_pad, sb, pB) &&
            mxp_encode_gemm_dispatch(enc, *pipes, prec, pA, 0, pB, 0, bufC, ldc, 0, 0,
                                     M, N, m_pad, n_pad, k_pad, alpha_eff, beta, 2);
        [enc endEncoding];
        if (!ok) return -1;
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;

        std::memcpy(C, bufC.contents, c_bytes);
        return 0;
    }
}

/* Direct test wrapper for mxp_syrk_lower_{f32,f16,bf16,fp8} (ColMajor lower(C) = beta*lower(C) + alpha*A*A^T).
 * Strict upper triangle of C is NEVER read or written.
 * Returns 0 on success, 1 if BF16/FP8 unsupported on device, <0 on error. */
extern "C" int ozaki_mxp_syrk_lower_f32_for_test(
    ozaki_metal_ctx_t *ctx, int prec,
    int N, int K,
    float alpha, const float *A, int lda,
    float beta, float *C, int ldc) {
    if (!ctx || N <= 0 || K <= 0 || !A || !C || lda < N || ldc < N) return -1;
    if (prec != OZAKI_MXP_PREC_FP16 && prec != OZAKI_MXP_PREC_BF16 &&
        prec != OZAKI_MXP_PREC_FP32 && prec != OZAKI_MXP_PREC_FP8) {
        return -1;
    }
    ozaki_metal_zgemm_runtime_t rt = {};
    if (ozaki_metal_get_zgemm_runtime(ctx, &rt) != 0 || !rt.dev || !rt.queue) return -1;
    auto pipes = mxp_get_pipelines(rt);
    if (!pipes) return -1;
    if (prec == OZAKI_MXP_PREC_BF16 && !mxp_ensure_bf16(*pipes, rt)) return 1;
    if (prec == OZAKI_MXP_PREC_FP8  && !mxp_ensure_fp8(*pipes, rt))  return 1;

    float max_a = 0.0f;
    if (!mxp_scan_f32_rect(N, K, A, lda, max_a)) return -1;
    int ea = 0;
    float sa = 1.0f;
    if (prec != OZAKI_MXP_PREC_FP32) {
        mxp_compute_pow2_shift(max_a, ea, sa, prec);
    }
    const float alpha_eff = static_cast<float>(static_cast<double>(alpha) * std::ldexp(1.0, 2 * ea));
    if (!std::isfinite(alpha_eff)) return -1;

    const int tile_align = std::max(pipes->tile_sm, pipes->tile_sn);
    const int n_pad = ozaki_mtl_round_up_i(N, tile_align);
    const int k_pad = ozaki_mtl_round_up_i(K, 32);
    const size_t elem_b = mxp_prec_elem_bytes(prec);

    @autoreleasepool {
        const size_t a_bytes = static_cast<size_t>(lda) * static_cast<size_t>(K) * sizeof(float);
        const size_t c_bytes = static_cast<size_t>(ldc) * static_cast<size_t>(N) * sizeof(float);
        id<MTLBuffer> bufA = [rt.dev newBufferWithBytes:A length:a_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC = [rt.dev newBufferWithBytes:C length:c_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> pA = [rt.dev newBufferWithLength:static_cast<size_t>(n_pad) * static_cast<size_t>(k_pad) * elem_b
                                               options:MTLResourceStorageModeShared];
        if (!bufA || !bufC || !pA) return -2;

        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (!enc) return -1;
        const bool ok =
            mxp_encode_pack_trans(enc, *pipes, prec, bufA, lda, 0, 0, N, K, n_pad, k_pad, sa, pA) &&
            mxp_encode_syrk_dispatch(enc, *pipes, prec, pA, 0, bufC, ldc, 0, 0,
                                     N, n_pad, k_pad, alpha_eff, beta, 2);
        [enc endEncoding];
        if (!ok) return -1;
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;

        std::memcpy(C, bufC.contents, c_bytes);
        return 0;
    }
}
#endif /* OZAKI_ENABLE_TEST_HOOKS */
