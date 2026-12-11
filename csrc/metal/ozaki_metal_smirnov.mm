#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ozaki_smirnov.h"
#include "ozaki_metal_internal.h"
#include "ozaki_metal_common.h"
#include "ozaki_metal_scaling.h"
#include "ozaki_metal_shared.h"
#include "ozaki_metal_zgemm_shared.h"
#include "../ozaki_cpu_threads.h"
#include "../ozaki_scaling.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <strings.h>
#include <time.h>
#include <unistd.h>
#include <tuple>
#include <vector>

namespace {

/* Must match ozaki_smirnov.metal */
struct ozaki_mtl_smirnov_params_t {
    uint64_t src_base4;
    uint64_t src_plane_stride4;
    uint64_t dst_plane_stride4;
    uint64_t p_plane_stride4;
    int32_t  M;
    int32_t  N;
    int32_t  mb;
    int32_t  nb;
    int32_t  kb;
    int32_t  src_row_stride4;
    int32_t  slice_begin;
    int32_t  num_slices;
    int32_t  wino_ep_mode;
    int32_t  c_row_off;
    int32_t  c_col_off;
    int32_t  pad0;
};
static_assert(sizeof(ozaki_mtl_smirnov_params_t) == 80,
              "ozaki_mtl_smirnov_params_t size mismatch");

/* Must match ozaki_winograd.metal */
struct ozaki_mtl_fastmm_gemm_params_t {
    uint64_t a_plane_stride;
    uint64_t b_plane_stride;
    uint64_t c_plane_stride;
    int32_t  M;
    int32_t  N;
    int32_t  K_pad;
    int32_t  k_offset;
    int32_t  k_len;
    int32_t  accumulate_rem;
    int32_t  swizzle_log2;
    int32_t  pad0;
    int32_t  pad1;
};
static_assert(sizeof(ozaki_mtl_fastmm_gemm_params_t) == 64,
              "ozaki_mtl_fastmm_gemm_params_t size mismatch");

struct ozaki_mtl_wino_build_params_t {
    uint64_t src_base8;
    uint64_t src_plane_stride8;
    uint64_t dst_plane_stride8;
    int32_t  rows;
    int32_t  k2_8;
    int32_t  src_row_stride8;
    int32_t  slice_begin;
    int32_t  num_slices;
    uint32_t m_val;
};
static_assert(sizeof(ozaki_mtl_wino_build_params_t) == 48,
              "ozaki_mtl_wino_build_params_t size mismatch");

struct ozaki_mtl_wino_recomb_params_t {
    uint64_t q_plane_stride4;
    int32_t  M;
    int32_t  N;
    int32_t  m2;
    int32_t  n2;
    int32_t  slice_begin;
    int32_t  num_slices;
};
static_assert(sizeof(ozaki_mtl_wino_recomb_params_t) == 32,
              "ozaki_mtl_wino_recomb_params_t size mismatch");

struct ozaki_mtl_wino_gemm_params_t {
    uint64_t a_off;
    uint64_t b_off;
    uint64_t a_slice_stride;
    uint64_t b_slice_stride;
    uint64_t tmp_slice_stride;
    uint64_t c_plane_off;
    int32_t  M;
    int32_t  N;
    int32_t  m2;
    int32_t  n2;
    int32_t  k2;
    int32_t  k_offset;
    int32_t  k_len;
    int32_t  a_row_stride;
    int32_t  b_row_stride;
    int32_t  c_row_off;
    int32_t  c_col_off;
    int32_t  swizzle_log2;
    int32_t  slice_begin;
    int32_t  accum_q_in;
    int32_t  ep_mode;
    int32_t  pad0;
};
static_assert(sizeof(ozaki_mtl_wino_gemm_params_t) == 112,
              "ozaki_mtl_wino_gemm_params_t size mismatch");

struct ozaki_mtl_wino_fused_enc_params_t {
    uint64_t dst_plane_stride_vec;
    int32_t  rows;
    int32_t  cols;
    int32_t  half_rows;
    int32_t  half_cols;
    uint32_t vec_stride;
    uint32_t elem_stride;
    int32_t  slice_begin;
    int32_t  num_slices;
    uint32_t std_mod_tag;
    int32_t  pad0;
    int32_t  pad1;
    int32_t  pad2;
    int32_t  pad3;
};
static_assert(sizeof(ozaki_mtl_wino_fused_enc_params_t) == 64,
              "ozaki_mtl_wino_fused_enc_params_t size mismatch");

struct ozaki_mtl_wino_fused_crt_params_t {
    uint64_t q_plane_stride;
    int32_t  M;
    int32_t  N;
    int32_t  m2;
    int32_t  n2;
    int32_t  s;
    int32_t  pad0;
};
static_assert(sizeof(ozaki_mtl_wino_fused_crt_params_t) == 32,
              "ozaki_mtl_wino_fused_crt_params_t size mismatch");

enum SmirnovStageKind {
    kStageEncode = 0,
    kStageUV     = 1,
    kStageGemm   = 2,
    kStageAccum  = 3,
    kStageCrt    = 4,
};

struct StageSampleSpan {
    SmirnovStageKind kind;
    NSUInteger start_idx;
    NSUInteger end_idx;
};

static inline double now_ms(void) {
    return ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns());
}

static inline int ceil_div_i(int x, int d) {
    return (x + d - 1) / d;
}

static id<MTLLibrary> compile_metal_src(id<MTLDevice> dev, const std::string &src,
                                        NSDictionary *macros = nil) {
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion4_0;
    opts.mathMode = MTLMathModeSafe;
    if (macros) {
        opts.preprocessorMacros = macros;
    }
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(src.c_str()) options:opts error:&err];
    if (!lib && err) {
        fprintf(stderr, "[ozaki_smirnov] Metal compile error: %s\n",
                err.localizedDescription.UTF8String);
    }
    return lib;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name) {
    if (!dev || !lib || !name) return nil;
    id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
    if (!fn) return nil;
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso && err) {
        fprintf(stderr, "[ozaki_smirnov] PSO error (%s): %s\n",
                name, err.localizedDescription.UTF8String);
    }
    return pso;
}

static bool preprocess_shared_header(const std::string &shader_dir,
                                     const char *filename,
                                     const std::string &shared_hdr,
                                     std::string &out_src) {
    if (!ozaki_mtl_read_file_str(shader_dir + "/" + filename, out_src)) return false;
    const std::string inc = "#include \"ozaki_metal_shared.h\"";
    const size_t pos = out_src.find(inc);
    if (pos != std::string::npos) {
        out_src.replace(pos, inc.size(), shared_hdr);
    }
    return true;
}

static bool all_finite_f64_strided(int rows, int cols, const double *ptr, int ld) {
    for (int i = 0; i < rows; ++i) {
        const double *r = ptr + (size_t)i * (size_t)ld;
        for (int j = 0; j < cols; ++j) {
            if (!std::isfinite(r[j])) return false;
        }
    }
    return true;
}

static bool all_finite_z64_strided(int rows, int cols, const ozaki_complex64_t *ptr, int ld) {
    for (int i = 0; i < rows; ++i) {
        const ozaki_complex64_t *r = ptr + (size_t)i * (size_t)ld;
        for (int j = 0; j < cols; ++j) {
            if (!std::isfinite(r[j].re) || !std::isfinite(r[j].im)) return false;
        }
    }
    return true;
}

static void fill_z2m_crt_params(const ozaki_z2m_moduli_table_t *ztbl, int M, int N,
                                ozaki_mtl_z2m_crt_params_t *out) {
    memset(out, 0, sizeof(*out));
    const ozaki_moduli_table_t *tbl = &ztbl->crt_table;
    const int m_nlimbs = std::clamp(tbl->M_nlimbs, 0, OZAKI_MTL_Z2M_MAX_LIMBS);
    const int m_half_nlimbs = std::clamp(tbl->M_half_nlimbs, 0, m_nlimbs);
    out->s = ztbl->s;
    out->M = M;
    out->N = N;
    out->M_nlimbs = m_nlimbs;
    out->M_half_nlimbs = m_half_nlimbs;
    for (int t = 0; t < ztbl->s; ++t) {
        out->m[t] = (uint32_t)ztbl->m[t];
        out->inv2[t] = (uint32_t)ztbl->inv2[t];
        out->inv2r[t] = (uint32_t)ztbl->inv2r[t];
        out->q_weight_f32[t] = tbl->q_weight_f32[t];
        const int limbs = std::clamp(tbl->Mi_yi_nlimbs[t], 0, m_nlimbs);
        out->Mi_yi_nlimbs[t] = limbs;
        std::copy_n(tbl->Mi_yi_limbs[t], limbs, out->Mi_yi_limbs[t]);
    }
    std::copy_n(tbl->M_limbs, m_nlimbs, out->M_limbs);
    std::copy_n(tbl->M_half_limbs, m_half_nlimbs, out->M_half_limbs);
}

static void fill_z2m_epilogue(const ozaki_alpha_decomp_t &ar,
                              const ozaki_alpha_decomp_t &ai,
                              ozaki_complex64_t beta,
                              uint32_t c_row_stride, uint32_t c_col_stride,
                              ozaki_mtl_z2m_epilogue_t &ep) {
    ep = {};
    ep.alpha_re_kind = ar.kind;
    ep.alpha_re_sign = ar.sign;
    ep.alpha_re_exp2 = ar.exp2_shift;
    ep.alpha_re_nlimbs = ar.mant_nlimbs;
    for (int i = 0; i < 4; ++i) ep.alpha_re_limbs[i] = ar.mant_limbs[i];

    ep.alpha_im_kind = ai.kind;
    ep.alpha_im_sign = ai.sign;
    ep.alpha_im_exp2 = ai.exp2_shift;
    ep.alpha_im_nlimbs = ai.mant_nlimbs;
    for (int i = 0; i < 4; ++i) ep.alpha_im_limbs[i] = ai.mant_limbs[i];

    if (beta.re == 0.0 && beta.im == 0.0) {
        ep.beta_kind = 0;
    } else if (beta.re == 1.0 && beta.im == 0.0) {
        ep.beta_kind = 1;
    } else if (beta.re == -1.0 && beta.im == 0.0) {
        ep.beta_kind = 2;
    } else if (beta.im == 0.0) {
        ep.beta_kind = 3;
    } else {
        ep.beta_kind = 4;
    }
    const ozaki_u32pair_t br = ozaki_f64_to_u32pair(beta.re);
    const ozaki_u32pair_t bi = ozaki_f64_to_u32pair(beta.im);
    ep.beta_re_lo = br.lo;
    ep.beta_re_hi = br.hi;
    ep.beta_im_lo = bi.lo;
    ep.beta_im_hi = bi.hi;
    ep.c_row_stride = c_row_stride;
    ep.c_col_stride = c_col_stride;
}

static int resolve_swizzle(int supports_apple10, int M, int N, int tile_m, int tile_n) {
    if (!supports_apple10) return 0;
    const char *env_sw = getenv("OZAKI_TILE_SWIZZLE_LOG2");
    if (env_sw && env_sw[0] != '\0') {
        char *end = nullptr;
        long v = strtol(env_sw, &end, 10);
        if (end && *end == '\0' && v >= 0 && v <= 4) {
            return (int)v;
        }
    }
    if (M >= tile_m * 4 && N >= tile_n * 4 && (M >= 1024 || N >= 1024)) {
        return 2;
    }
    return 0;
}

static int resolve_overlap_mode(void) {
    const char *env = getenv("OZAKI_FASTMM_OVERLAP");
    if (env && env[0] != '\0') {
        int v = atoi(env);
        if (v == 0 || v == 1 || v == 2 || v == 3) return v;
    }
    /* 0 = serial single-bank (Smirnov B=8 default), 3 = separate-serial 2-bank ping-pong */
    return 0;
}

static bool resolve_wino_pingpong_enabled(void) {
    const char *env = getenv("OZAKI_FASTMM_OVERLAP");
    if (env && env[0] != '\0') {
        return atoi(env) != 0;
    }
    /* Default ON for Winograd Mode 1: separate-serial 2-bank ping-pong overlaps
     * build_a7/b7(w+1) and recombine_q7(w-1) behind gemm(w) via Metal hazard tracking! */
    return true;
}

static int resolve_wino_fused_mode(void) {
    const char *env = getenv("OZAKI_WINO_FUSED");
    if (env && env[0] != '\0') {
        int v = atoi(env);
        if (v == 0 || v == 1 || v == 2) return v;
        return v != 0 ? 1 : 0;
    }
    /* M5 Pro optimal default (2): Hybrid Fusion #2-only
     * (Encode->A_mod/B_mod + 8B build_a7/b7 + Direct Fused Q7->CRT, zero C_rem!).
     * Verified fastest on M5 Pro 8K Real (292.9ms / 3.754 TF, 1.046x std) & 8K Z2M (674.3ms / 6.522 TF, 1.043x)!
     * Mode 1 (Full Fusion #1+#2: zero A_mod/B_mod/C_rem) remains available via OZAKI_WINO_FUSED=1. */
    return 2;
}

static bool user_forced_wino_fused_zero(void) {
    const char *env = getenv("OZAKI_WINO_FUSED");
    return (env && env[0] != '\0' && atoi(env) == 0);
}

static uint64_t resolve_fastmm_mem_cap_bytes(void) {
    const char *raw = getenv("OZAKI_FASTMM_MEM_CAP_MB");
    if (!raw || raw[0] == '\0') return 0ULL;
    char *end = nullptr;
    errno = 0;
    const long long val = strtoll(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || val <= 0) return 0ULL;
    const uint64_t mb = (uint64_t)val;
    if (mb > (UINT64_MAX >> 20)) return UINT64_MAX;
    return mb << 20;
}

static int fastmm_block_align(int wino_tile_m, int wino_tile_n) {
    const int tm = std::max(wino_tile_m, 32);
    const int tn = std::max(wino_tile_n, 32);
    return std::max(128, 2 * std::max(tm, tn));
}

static int resolve_fastmm_block_dim(int wino_tile_m, int wino_tile_n) {
    const char *raw = getenv("OZAKI_FASTMM_BLOCK_DIM");
    if (!raw || raw[0] == '\0') return 0;
    char *end = nullptr;
    errno = 0;
    const long val = strtol(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || val <= 0) return 0;
    const int align = fastmm_block_align(wino_tile_m, wino_tile_n);
    const long clamped = std::min<long>(val, 32768L);
    return ozaki_mtl_round_up_i((int)clamped, align);
}

static uint64_t compute_fastmm_ws_limit(
    uint64_t recommended, ozaki_resource_profile_t profile, uint64_t env_cap_bytes)
{
    if (env_cap_bytes > 0ULL) return env_cap_bytes;
    if (recommended == 0ULL) return UINT64_MAX;
    if (profile == OZAKI_RESOURCE_PROFILE_PERFORMANCE) {
        return (recommended / 100ULL) * 85ULL + ((recommended % 100ULL) * 85ULL) / 100ULL;
    }
    return ozaki_mtl_profile_working_set_limit(recommended, profile, recommended);
}

static int resolve_wino_wave_override(void) {
    const char *env = getenv("OZAKI_WINO_WAVE");
    if (env && env[0] != '\0') {
        int v = atoi(env);
        if (v >= 1 && v <= 36) return v;
    }
    return 0;
}

static int resolve_sw_all280_override(void) {
    const char *env = getenv("OZAKI_SW_ALL280");
    if (env && env[0] != '\0') {
        return atoi(env) != 0 ? 1 : 0;
    }
    return -1; /* auto */
}

static bool resolve_skew_enabled(void) {
    const char *env = getenv("OZAKI_FASTMM_SKEW");
    if (env && env[0] != '\0') {
        return atoi(env) != 0;
    }
    /* M5 Pro A/B proved SKEW=0 beats +4KB skew by -20.4 ms on NAX GEMM alignment! */
    return false;
}

static NSUInteger resolve_aux_tg_width(void) {
    const char *env = getenv("OZAKI_FASTMM_AUX_TG");
    if (env && env[0] != '\0') {
        int v = atoi(env);
        if (v == 64 || v == 128 || v == 256) return (NSUInteger)v;
    }
    return 256u;
}

static inline NSUInteger pick_aux_tg_x(id<MTLComputePipelineState> pso, NSUInteger work_x) {
    NSUInteger tg = resolve_aux_tg_width();
    const NSUInteger max_t = pso.maxTotalThreadsPerThreadgroup;
    if (tg > max_t) tg = max_t;
    if (tg > 64u && work_x <= 64u) tg = 64u;
    else if (tg > 128u && work_x <= 128u) tg = 128u;
    return std::max<NSUInteger>(32u, tg);
}

static inline uint64_t round_up_u64(uint64_t x, uint64_t a) {
    return ((x + a - 1ULL) / a) * a;
}

static inline uint64_t skewed_plane_bytes(uint64_t raw_bytes, bool skew) {
    if (skew && raw_bytes >= 65536ULL && (raw_bytes & 4095ULL) == 0ULL) {
        return raw_bytes + 4096ULL;
    }
    return raw_bytes;
}

static int resolve_wino_mode(
    uint64_t a7_b7_q7_one_slice,
    int k2,
    int safe_k_block,
    uint64_t rec_ws_bytes,
    uint64_t max_buf_bytes)
{
    const char *env = getenv("OZAKI_WINO_MODE");
    if (env && env[0] != '\0') {
        int v = atoi(env);
        if (v == 0 || v == 1) return v;
    }
    /* Default to Mode 1 (single-dispatch tgid.z=7*W NAX GEMM) whenever one slice
     * fits inside the device scratch cap. Below 400 MiB (<= 8K), Mode 1 is always
     * preferred; above 400 MiB, allow Mode 1 up to a bounded fraction of working
     * set and max buffer length whenever single-pass K accumulation (k2 <= safe_k_block)
     * avoids multi-K-block reload overhead. */
    const uint64_t base_cap = 400ULL << 20;
    const uint64_t mode1_cap = (safe_k_block >= k2)
        ? std::max<uint64_t>(base_cap, std::min<uint64_t>(max_buf_bytes / 2ULL, rec_ws_bytes / 24ULL))
        : base_cap;
    return (a7_b7_q7_one_slice <= mode1_cap) ? 1 : 0;
}

static ozaki_fastmm_algo_t resolve_fastmm_algo(
    ozaki_fastmm_algo_t requested,
    int M, int N, int K, int s_odd,
    int supports_apple10,
    bool is_zgemm_2m,
    int safe_k_block,
    uint64_t rec_ws_bytes,
    uint64_t max_buf_bytes)
{
    if (requested == OZAKI_FASTMM_ALGO_WINOGRAD ||
        requested == OZAKI_FASTMM_ALGO_SMIRNOV ||
        requested == OZAKI_FASTMM_ALGO_WINO_SMIRNOV) {
        return requested;
    }

    const char *env = getenv("OZAKI_FASTMM_ALGO");
    if (env && env[0] != '\0') {
        if (strcasecmp(env, "winograd") == 0 || strcasecmp(env, "wino") == 0 || strcmp(env, "7") == 0) {
            return OZAKI_FASTMM_ALGO_WINOGRAD;
        }
        if (strcasecmp(env, "smirnov") == 0 || strcmp(env, "40") == 0) {
            return OZAKI_FASTMM_ALGO_SMIRNOV;
        }
        if (strcasecmp(env, "wino_smirnov") == 0 || strcasecmp(env, "2level") == 0 ||
            strcasecmp(env, "280") == 0) {
            return OZAKI_FASTMM_ALGO_WINO_SMIRNOV;
        }
    }

    /* If caller explicitly overrode Smirnov group/all40 tuning without OZAKI_FASTMM_ALGO,
     * route AUTO to SMIRNOV so legacy env sweeps exercise the Smirnov schedules directly. */
    const char *env_b = getenv("OZAKI_SMIRNOV_GROUP_SIZE");
    const char *env_a = getenv("OZAKI_SMIRNOV_ALL40");
    if ((env_b && env_b[0] != '\0') || (env_a && env_a[0] != '\0')) {
        return OZAKI_FASTMM_ALGO_SMIRNOV;
    }

    if (s_odd <= 0) {
        return OZAKI_FASTMM_ALGO_WINOGRAD;
    }

    /* Principled Apple10 (M5+) dimension and memory-band routing:
     * - 4096 <= min_dim < 10240 (real & complex 2M): Winograd-7 Mode 1 (0% padding bloat)
     * - 10240 <= min_dim < 14336 (real & complex 2M): 1-level Smirnov-40 (-25.9% products)
     * - min_dim >= 14336 (real, high-memory single-K-pass Apple10): Winograd-7 Mode 1
     *   (7 planes/slice vs Smirnov's 40 planes/slice cuts DRAM/workspace pressure across all s)
     * - min_dim >= 10240 (complex 2M or constrained-memory real): 1-level Smirnov-40. */
    const int min_dim = std::min({M, N, K});
    if (supports_apple10) {
        if (min_dim >= 14336 && !is_zgemm_2m &&
            safe_k_block >= 8192 &&
            rec_ws_bytes >= (48ULL << 30) &&
            max_buf_bytes >= (4ULL << 30)) {
            return OZAKI_FASTMM_ALGO_WINOGRAD;
        }
        if (min_dim >= 10240) {
            return OZAKI_FASTMM_ALGO_SMIRNOV;
        }
        if (min_dim >= 4096) {
            return OZAKI_FASTMM_ALGO_WINOGRAD;
        }
    }
    return OZAKI_FASTMM_ALGO_SMIRNOV;
}

struct FastMMPlan {
    ozaki_fastmm_algo_t algo = OZAKI_FASTMM_ALGO_SMIRNOV;

    /* Encoded A_mod / B_mod padded dimensions */
    int M_pad = 0;
    int N_pad = 0;
    int K_pad = 0;

    /* Winograd quadrant dims (standalone WINOGRAD, SMIRNOV slice-0, WINO_SMIRNOV slice-0) */
    int m2 = 0;
    int n2 = 0;
    int k2 = 0;
    int wino_mode = 1;           /* 1 = A7/B7/Q7 single tgid.z=7*W GEMM; 0 = S4/T4 fused-epilogue */
    bool wino_fused_enc = false; /* Fusion #1: direct FP64 -> A7/B7 (0 A_mod/B_mod!) */
    bool wino_fused_crt = false; /* Fusion #2: direct Q7 -> CRT -> C (0 C_rem!) */
    bool slice0_use_wino = false;
    bool slice0_single_t = false;
    bool slice0_suboffset_u = false; /* True when S[0], S[1] share buf_u[0] at offsets 0 and ws_off */
    uint64_t slice0_s1_off = 0;      /* byte offset of S[1] inside buf_u[0] when slice0_suboffset_u */

    /* Smirnov sub-block dims (1-level: M_pad=3*mb,N_pad=6*nb,K_pad=3*kb;
     * Order B 2-level: M_pad=6*mb,N_pad=12*nb,K_pad=6*kb) */
    int mb = 0;
    int nb = 0;
    int kb = 0;
    int group_size = 8;          /* 40, 8, 4, or 2 */
    bool use_all40 = false;
    bool sw_all280 = false;      /* Fusion #3: 2-level 1-pass all-280 W reconstruction */
    bool use_ring3 = false;      /* B=4 with 3-quad P ring (OV!=0) or 2-quad P pair (OV=0) */
    bool double_uv = false;
    bool double_p  = false;
    int eff_overlap = 0;         /* Effective overlap mode (0=serial, 1/2=concurrent, 3=2-bank serial) */
    int wave_slices = 1;

    /* Skewed per-plane byte strides (+4096 B when enabled and power-of-2 >= 64KB) */
    uint64_t u_plane_stride = 0;
    uint64_t v_plane_stride = 0;
    uint64_t p_plane_stride = 0;

    /* Number of repeated moduli per slice in buf_moduli_rep (0 if unused) */
    int moduli_rep_mult = 0;

    /* Exact byte allocations for extra scratch buffers */
    uint64_t u_bank_bytes = 0;
    int      u_banks      = 0;
    uint64_t v_bank_bytes = 0;
    int      v_banks      = 0;
    uint64_t p_bank_bytes = 0;
    int      p_banks      = 0;
    uint64_t wino_s_bytes = 0;
    int      wino_s_banks = 0;
    uint64_t wino_t_bytes = 0;
    int      wino_t_banks = 0;
    uint64_t wino_tmp_bytes = 0;
    uint64_t wino_qacc_bytes = 0;
    uint64_t extra_bytes = 0;
};

static FastMMPlan build_fastmm_plan(
    ozaki_fastmm_algo_t algo,
    int M, int N, int K, int s_odd,
    int tile_m, int tile_n,
    int wino_tile_m, int wino_tile_n,
    int safe_k_block, int supports_apple10,
    bool is_zgemm_2m,
    uint64_t rec_ws_bytes = (48ULL << 30),
    uint64_t max_buf_bytes = (32ULL << 30),
    bool slice_commands = false)
{
    FastMMPlan pl = {};
    pl.algo = algo;
    if (M <= 0 || N <= 0 || K <= 0) return pl;

    /* fastmm_gemm_mod_u8_* lives in ozaki_winograd.metal compiled with wino_tile_{m,n} */
    const int tm = std::max(wino_tile_m, 32);
    const int tn = std::max(wino_tile_n, 32);
    (void)tile_m;
    (void)tile_n;

    const char *env_b  = getenv("OZAKI_SMIRNOV_GROUP_SIZE");
    const char *env_a  = getenv("OZAKI_SMIRNOV_ALL40");
    const char *env_ov = getenv("OZAKI_FASTMM_OVERLAP");
    const int overlap = resolve_overlap_mode();
    const bool skew = resolve_skew_enabled();
    const int total_slices = is_zgemm_2m ? std::max(1, s_odd) : (s_odd + 1);
    const int sliced_wave_limit = is_zgemm_2m ? 2 : 1;

    if (algo == OZAKI_FASTMM_ALGO_WINOGRAD) {
        pl.m2 = ozaki_mtl_round_up_i(ceil_div_i(M, 2), tm);
        pl.n2 = ozaki_mtl_round_up_i(ceil_div_i(N, 2), tn);
        pl.k2 = ozaki_mtl_round_up_i(ceil_div_i(K, 2), 32);
        pl.M_pad = 2 * pl.m2;
        pl.N_pad = 2 * pl.n2;
        pl.K_pad = 2 * pl.k2;

        pl.u_plane_stride = skewed_plane_bytes((uint64_t)pl.m2 * (uint64_t)pl.k2, skew);
        pl.v_plane_stride = skewed_plane_bytes((uint64_t)pl.n2 * (uint64_t)pl.k2, skew);
        pl.p_plane_stride = skewed_plane_bytes((uint64_t)pl.m2 * (uint64_t)pl.n2, skew);

        const uint64_t mode1_one = 7ULL * (pl.u_plane_stride + pl.v_plane_stride + pl.p_plane_stride);
        pl.wino_mode = resolve_wino_mode(
            mode1_one, pl.k2, safe_k_block, rec_ws_bytes, max_buf_bytes);

        if (pl.wino_mode == 1) {
            const int fused_mode = resolve_wino_fused_mode();
            const bool want_pp = resolve_wino_pingpong_enabled();
            const uint64_t q7_all_bytes = std::max<uint64_t>(
                (uint64_t)total_slices * 7ULL * pl.p_plane_stride, 256ULL);
            const uint64_t q7_cap = std::min<uint64_t>(
                4200ULL << 20, std::min(max_buf_bytes, rec_ws_bytes / 3ULL));
            const bool q7_fits = (q7_all_bytes <= q7_cap);

            if (fused_mode == 1) {
                pl.wino_fused_enc = true;
                pl.wino_fused_crt = q7_fits;

                const int eff_mod = is_zgemm_2m ? std::max(1, total_slices / 2) : total_slices;
                int w_mod = is_zgemm_2m ? std::min(3, eff_mod) : std::min(4, eff_mod);
                const int ov_wave = resolve_wino_wave_override();
                if (ov_wave > 0) {
                    w_mod = std::min(eff_mod, std::max(1, ov_wave));
                } else if (slice_commands) {
                    w_mod = 1;
                }
                const uint64_t uv_cap = std::min<uint64_t>(
                    1600ULL << 20, std::min(max_buf_bytes / 2ULL, rec_ws_bytes / 5ULL));
                while (w_mod > 1) {
                    const uint64_t pl_cnt = (uint64_t)(is_zgemm_2m ? (2 * w_mod) : w_mod);
                    const uint64_t uv1 = pl_cnt * 7ULL * (pl.u_plane_stride + pl.v_plane_stride);
                    if (uv1 <= uv_cap) break;
                    --w_mod;
                }
                const int wave = is_zgemm_2m ? (2 * w_mod) : w_mod;
                const uint64_t uv_one_bank =
                    (uint64_t)wave * 7ULL * (pl.u_plane_stride + pl.v_plane_stride);
                const bool use_pp_uv = want_pp && (total_slices > wave) &&
                    (2ULL * uv_one_bank <= std::min<uint64_t>(3200ULL << 20, rec_ws_bytes / 3ULL));

                pl.wave_slices = wave;
                pl.moduli_rep_mult = 7;
                pl.double_uv = use_pp_uv;
                pl.u_banks = use_pp_uv ? 2 : 1;
                pl.v_banks = use_pp_uv ? 2 : 1;
                pl.u_bank_bytes = std::max<uint64_t>((uint64_t)wave * 7ULL * pl.u_plane_stride, 256ULL);
                pl.v_bank_bytes = std::max<uint64_t>((uint64_t)wave * 7ULL * pl.v_plane_stride, 256ULL);
                if (pl.wino_fused_crt) {
                    pl.double_p = false;
                    pl.p_banks = 1;
                    pl.p_bank_bytes = q7_all_bytes;
                } else {
                    const uint64_t p_one = std::max<uint64_t>(
                        (uint64_t)wave * 7ULL * pl.p_plane_stride, 256ULL);
                    const bool use_pp_p = use_pp_uv && (2ULL * p_one <= (1024ULL << 20));
                    pl.double_p = use_pp_p;
                    pl.p_banks = use_pp_p ? 2 : 1;
                    pl.p_bank_bytes = p_one;
                }
                pl.eff_overlap = use_pp_uv ? 3 : 0;
                pl.extra_bytes = (uint64_t)pl.u_banks * pl.u_bank_bytes +
                                 (uint64_t)pl.v_banks * pl.v_bank_bytes +
                                 (uint64_t)pl.p_banks * pl.p_bank_bytes;
                return pl;
            }

            const bool use_crt_only = (fused_mode == 2 && q7_fits);
            pl.wino_fused_enc = false;
            pl.wino_fused_crt = use_crt_only;

            constexpr uint64_t kTargetWinoM1Scratch = 260ULL << 20;
            constexpr uint64_t kMaxWinoPPScratch = 700ULL << 20;
            int wave = 1;
            const int ov_wave = resolve_wino_wave_override();
            if (ov_wave > 0) {
                wave = std::min(total_slices, std::max(1, ov_wave));
            } else if (mode1_one > 0ULL && mode1_one < kTargetWinoM1Scratch) {
                const uint64_t fit = kTargetWinoM1Scratch / mode1_one;
                wave = (fit >= (uint64_t)total_slices) ? total_slices : std::max(1, (int)fit);
            }
            if (slice_commands && ov_wave <= 0) wave = std::min(wave, sliced_wave_limit);
            const uint64_t uv_one_bank = (uint64_t)wave * 7ULL * (pl.u_plane_stride + pl.v_plane_stride);
            const bool use_pp = want_pp && (total_slices > wave) &&
                                (use_crt_only
                                    ? (2ULL * uv_one_bank <= std::min<uint64_t>(1600ULL << 20, rec_ws_bytes / 4ULL))
                                    : (2ULL * (uint64_t)wave * mode1_one <= kMaxWinoPPScratch));
            pl.wave_slices = wave;
            pl.moduli_rep_mult = 7;
            pl.double_uv = use_pp;
            pl.double_p = use_crt_only ? false : use_pp;
            pl.eff_overlap = use_pp ? 3 : 0;
            pl.u_banks = use_pp ? 2 : 1;
            pl.v_banks = use_pp ? 2 : 1;
            pl.p_banks = use_crt_only ? 1 : (use_pp ? 2 : 1);
            pl.u_bank_bytes = std::max<uint64_t>((uint64_t)wave * 7ULL * pl.u_plane_stride, 256ULL);
            pl.v_bank_bytes = std::max<uint64_t>((uint64_t)wave * 7ULL * pl.v_plane_stride, 256ULL);
            pl.p_bank_bytes = use_crt_only
                ? q7_all_bytes
                : std::max<uint64_t>((uint64_t)wave * 7ULL * pl.p_plane_stride, 256ULL);
            pl.extra_bytes = (uint64_t)pl.u_banks * pl.u_bank_bytes +
                             (uint64_t)pl.v_banks * pl.v_bank_bytes +
                             (uint64_t)pl.p_banks * pl.p_bank_bytes;
        } else {
            const uint64_t qacc_one = (pl.k2 > safe_k_block) ? pl.p_plane_stride : 0ULL;
            const uint64_t mode0_one = 4ULL * pl.u_plane_stride + 4ULL * pl.v_plane_stride +
                                       pl.p_plane_stride + qacc_one;
            constexpr uint64_t kTargetWinoM0Scratch = 290ULL << 20;
            int wave = 1;
            if (mode0_one > 0ULL && mode0_one < kTargetWinoM0Scratch) {
                const uint64_t fit = kTargetWinoM0Scratch / mode0_one;
                wave = (fit >= (uint64_t)total_slices) ? total_slices : std::max(1, (int)fit);
            }
            if (slice_commands) wave = std::min(wave, sliced_wave_limit);
            pl.wave_slices = wave;
            pl.moduli_rep_mult = 0;
            pl.u_banks = 1;
            pl.v_banks = 1;
            pl.p_banks = 1;
            pl.u_bank_bytes = std::max<uint64_t>((uint64_t)wave * 4ULL * pl.u_plane_stride, 256ULL);
            pl.v_bank_bytes = std::max<uint64_t>((uint64_t)wave * 4ULL * pl.v_plane_stride, 256ULL);
            pl.p_bank_bytes = std::max<uint64_t>((uint64_t)wave * pl.p_plane_stride, 256ULL);
            if (pl.k2 > safe_k_block) {
                pl.wino_qacc_bytes = pl.p_bank_bytes;
            }
            pl.extra_bytes = pl.u_bank_bytes + pl.v_bank_bytes + pl.p_bank_bytes + pl.wino_qacc_bytes;
        }
        return pl;
    }

    if (algo == OZAKI_FASTMM_ALGO_WINO_SMIRNOV) {
        /* Order B Fused 2-Level Smirnov <3,3,6;40> (x) Winograd <2,2,2;7> (<6,6,12;280>):
         * M_pad = 6*mb, N_pad = 12*nb, K_pad = 6*kb (exact 0% bloat at 6K/12K!). */
        pl.mb = ozaki_mtl_round_up_i(ceil_div_i(M, 6), tm);
        pl.nb = ozaki_mtl_round_up_i(ceil_div_i(N, 12), tn);
        pl.kb = ozaki_mtl_round_up_i(ceil_div_i(K, 6), 32);
        pl.M_pad = 6 * pl.mb;
        pl.N_pad = 12 * pl.nb;
        pl.K_pad = 6 * pl.kb;

        /* Slice 0 Winograd-7 quadrant dims = half of padded matrix */
        pl.m2 = 3 * pl.mb;
        pl.n2 = 6 * pl.nb;
        pl.k2 = 3 * pl.kb;

        pl.u_plane_stride = skewed_plane_bytes((uint64_t)pl.mb * (uint64_t)pl.kb, skew);
        pl.v_plane_stride = skewed_plane_bytes((uint64_t)pl.nb * (uint64_t)pl.kb, skew);
        pl.p_plane_stride = skewed_plane_bytes((uint64_t)pl.mb * (uint64_t)pl.nb, skew);

        if (s_odd > 0) {
            const bool has_env_ov = (env_ov && env_ov[0] != '\0');
            const uint64_t max_2lvl = (std::min({M, N, K}) > 12288)
                ? (1024ULL << 20) : (512ULL << 20);
            const uint64_t b8_one = 56ULL * (pl.u_plane_stride + pl.v_plane_stride + pl.p_plane_stride);
            const int sw_all_ov = resolve_sw_all280_override();
            const uint64_t p_all280_one = 280ULL * pl.p_plane_stride;
            const uint64_t all280_cap = std::min<uint64_t>(2000ULL << 20, rec_ws_bytes / 4ULL);
            const uint64_t pp_280_cap = std::min<uint64_t>(2200ULL << 20, rec_ws_bytes / 4ULL);

            int eff_ov_sw = overlap;
            if (!has_env_ov && supports_apple10 && sw_all_ov != 0 && s_odd > 1) {
                const int cand_b = (2ULL * b8_one <= max_2lvl) ? 8 : 4;
                const uint64_t cand_uv = (uint64_t)(cand_b * 7) * (pl.u_plane_stride + pl.v_plane_stride);
                if (p_all280_one <= max_buf_bytes &&
                    2ULL * (cand_uv + p_all280_one) <= pp_280_cap) {
                    /* Enable 2-bank UV + 2-bank P[280] ping-pong (-60ms @ 12K!) */
                    eff_ov_sw = 3;
                }
            }

            int B = (b8_one <= max_2lvl) ? 8 : 4;
            if (eff_ov_sw != 0 && 2ULL * b8_one > max_2lvl) {
                B = 4; /* B=4 keeps UV + 2-bank P[280] lean (1456 MB @ 12K, 504 MB low-mem ring!) */
            }
            if (env_b && env_b[0] != '\0') {
                int v = atoi(env_b);
                if (v == 4 || v == 8) B = v;
            } else if (slice_commands) {
                B = std::min(B, 4);
            }

            const uint64_t uv_b_one = (uint64_t)(B * 7) * (pl.u_plane_stride + pl.v_plane_stride);
            bool use_sw_all280 = false;
            if (sw_all_ov == 1) {
                use_sw_all280 = (p_all280_one <= max_buf_bytes);
            } else if (sw_all_ov == 0) {
                use_sw_all280 = false;
            } else {
                use_sw_all280 = (p_all280_one <= max_buf_bytes) &&
                    ((uv_b_one + p_all280_one) <= all280_cap) &&
                    (supports_apple10 || (uv_b_one + p_all280_one) <= (256ULL << 20));
            }

            pl.group_size = B;
            pl.use_all40 = false;
            pl.sw_all280 = use_sw_all280;
            pl.use_ring3 = (!use_sw_all280 && B == 4);
            pl.eff_overlap = eff_ov_sw;
            pl.double_uv = (eff_ov_sw != 0);
            pl.u_banks = pl.double_uv ? 2 : 1;
            pl.v_banks = pl.double_uv ? 2 : 1;
            int p_planes_per_bank = B * 7;
            if (use_sw_all280) {
                p_planes_per_bank = 280;
                pl.p_banks = (eff_ov_sw != 0 && s_odd > 1 && 2ULL * (uv_b_one + p_all280_one) <= pp_280_cap) ? 2 : 1;
            } else if (B == 4) {
                pl.p_banks = pl.double_uv ? 3 : 2; /* Q_lo[28] + Q_hi[28] (+ 3rd ring bank when OV!=0) */
            } else {
                pl.p_banks = pl.double_uv ? 2 : 1;
            }
            pl.double_p = (pl.p_banks > 1);
            pl.moduli_rep_mult = B * 7;

            const uint64_t per_slice =
                (uint64_t)pl.u_banks * (uint64_t)(B * 7) * pl.u_plane_stride +
                (uint64_t)pl.v_banks * (uint64_t)(B * 7) * pl.v_plane_stride +
                (uint64_t)pl.p_banks * (uint64_t)p_planes_per_bank * pl.p_plane_stride;
            constexpr uint64_t kTarget2LvlWave = 128ULL << 20;
            int wave = 1;
            if (per_slice > 0ULL && per_slice < kTarget2LvlWave) {
                const uint64_t fit = kTarget2LvlWave / per_slice;
                wave = (fit >= (uint64_t)s_odd) ? s_odd : std::max(1, (int)fit);
            }
            if (slice_commands) wave = std::min(wave, sliced_wave_limit);
            pl.wave_slices = wave;
            pl.u_bank_bytes = std::max<uint64_t>((uint64_t)wave * (uint64_t)(B * 7) * pl.u_plane_stride, 256ULL);
            pl.v_bank_bytes = std::max<uint64_t>((uint64_t)wave * (uint64_t)(B * 7) * pl.v_plane_stride, 256ULL);
            pl.p_bank_bytes = std::max<uint64_t>((uint64_t)wave * (uint64_t)p_planes_per_bank * pl.p_plane_stride, 256ULL);

            /* Slice 0 (real DGEMM m_0 = 256) aliases cleanly onto buf_u[0], buf_v[0], buf_p[0]
             * with ZERO extra scratch bytes! (2*9=18 <= 28, 18 <= 28, 18 <= 28). */
            if (!is_zgemm_2m) {
                pl.slice0_use_wino = true;
                pl.slice0_single_t = true;
                pl.slice0_suboffset_u = (pl.u_banks == 1);
                pl.slice0_s1_off = round_up_u64((uint64_t)pl.m2 * (uint64_t)pl.k2, 256ULL);
                if (pl.k2 > safe_k_block) {
                    pl.wino_qacc_bytes = std::max<uint64_t>((uint64_t)pl.m2 * (uint64_t)pl.n2, 256ULL);
                }
            }
        }

        pl.extra_bytes = (uint64_t)pl.u_banks * pl.u_bank_bytes +
                         (uint64_t)pl.v_banks * pl.v_bank_bytes +
                         (uint64_t)pl.p_banks * pl.p_bank_bytes +
                         pl.wino_qacc_bytes;
        return pl;
    }

    /* OZAKI_FASTMM_ALGO_SMIRNOV (<3,3,6;40> + zero-overhead Winograd slice-0) */
    pl.mb = ozaki_mtl_round_up_i(ceil_div_i(M, 3), tm);
    pl.nb = ozaki_mtl_round_up_i(ceil_div_i(N, 6), tn);
    pl.kb = ozaki_mtl_round_up_i(ceil_div_i(K, 3), 32);
    pl.M_pad = 3 * pl.mb;
    pl.N_pad = 6 * pl.nb;
    pl.K_pad = 3 * pl.kb;

    pl.u_plane_stride = skewed_plane_bytes((uint64_t)pl.mb * (uint64_t)pl.kb, skew);
    pl.v_plane_stride = skewed_plane_bytes((uint64_t)pl.nb * (uint64_t)pl.kb, skew);
    pl.p_plane_stride = skewed_plane_bytes((uint64_t)pl.mb * (uint64_t)pl.nb, skew);

    if (s_odd > 0) {
        const uint64_t uv1 = pl.u_plane_stride + pl.v_plane_stride;
        const uint64_t b8_all40_one = 8ULL * uv1 + 40ULL * pl.p_plane_stride;
        const uint64_t pp_all40_cap = std::min<uint64_t>(2400ULL << 20, rec_ws_bytes / 4ULL);
        const bool has_env_b = (env_b && env_b[0] != '\0');
        const bool has_env_a = (env_a && env_a[0] != '\0');
        const bool has_env_ov = (env_ov && env_ov[0] != '\0');

        bool use_all40 = false;
        int B = 8;
        int eff_ov = overlap;
        if (!has_env_b && !has_env_a && supports_apple10 &&
            40ULL * pl.p_plane_stride <= max_buf_bytes &&
            b8_all40_one <= pp_all40_cap) {
            /* Default Apple10 schedule: B=8 (0 TLB thrash in U/V!) + 1-pass W_all40
             * + 2-bank UV & 2-bank P[40] ping-pong (OV=3) hiding UV & W behind GEMM! */
            B = 8;
            use_all40 = true;
            if (!has_env_ov) {
                eff_ov = (s_odd > 1 && 2ULL * b8_all40_one <= pp_all40_cap) ? 3 : 0;
            }
        } else {
            if (has_env_a) {
                use_all40 = (atoi(env_a) != 0);
            }
            B = (!use_all40 && overlap != 0) ? 4 : 8;
            if (use_all40 && supports_apple10 && !has_env_b) {
                if (8ULL * uv1 <= (26ULL << 20)) B = 8;
                else if (4ULL * uv1 <= (26ULL << 20)) B = 4;
                else B = 2;
            }
            if (has_env_b) {
                int v = atoi(env_b);
                if (v == 2 || v == 4 || v == 8 || v == 40) B = v;
            }
            if (B == 2 || B == 40) {
                use_all40 = true;
            }
            if (B == 40 && !has_env_ov) {
                const uint64_t b40_one = 40ULL * (uv1 + pl.p_plane_stride);
                eff_ov = (s_odd > 1 && 2ULL * b40_one <= pp_all40_cap) ? 3 : 0;
            }
        }

        if (slice_commands && !has_env_b) B = std::min(B, 4);
        pl.group_size = B;
        pl.use_all40 = use_all40;
        pl.use_ring3 = (!use_all40 && B == 4);
        pl.eff_overlap = eff_ov;
        pl.double_uv = (eff_ov != 0);
        pl.moduli_rep_mult = B;

        int u_b = pl.double_uv ? 2 : 1;
        int v_b = pl.double_uv ? 2 : 1;
        int p_b = 1;
        int p_planes_per_bank = B;
        if (use_all40) {
            p_planes_per_bank = 40;
            if (B == 40) {
                p_b = pl.double_uv ? 2 : 1;
            } else {
                const uint64_t dual_all40 = (uint64_t)u_b * (uint64_t)B * pl.u_plane_stride +
                                            (uint64_t)v_b * (uint64_t)B * pl.v_plane_stride +
                                            2ULL * 40ULL * pl.p_plane_stride;
                const uint64_t dp_cap = supports_apple10 ? pp_all40_cap : (300ULL << 20);
                p_b = (eff_ov != 0 && s_odd > 1 && dual_all40 <= dp_cap) ? 2 : 1;
            }
        } else if (pl.use_ring3) {
            p_planes_per_bank = 4;
            p_b = pl.double_uv ? 3 : 2;
        } else {
            p_planes_per_bank = 8;
            p_b = pl.double_uv ? 2 : 1;
        }

        const uint64_t per_slice_est =
            (uint64_t)u_b * (uint64_t)B * pl.u_plane_stride +
            (uint64_t)v_b * (uint64_t)B * pl.v_plane_stride +
            (uint64_t)p_b * (uint64_t)p_planes_per_bank * pl.p_plane_stride;
        constexpr uint64_t kTargetWaveScratch = 64ULL << 20;
        int wave = 1;
        if (per_slice_est > 0ULL && per_slice_est < kTargetWaveScratch) {
            const uint64_t fit = kTargetWaveScratch / per_slice_est;
            wave = (fit >= (uint64_t)s_odd) ? s_odd : std::max(1, (int)fit);
        }
        if (slice_commands) wave = std::min(wave, sliced_wave_limit);
        /* For B=40 with a single wave (wave == s_odd), 1 bank suffices (0 unused bank). */
        if (B == 40 && wave >= s_odd) {
            u_b = 1; v_b = 1; p_b = 1;
            pl.double_uv = false;
            pl.eff_overlap = 0;
        }
        pl.double_p = (p_b > 1);
        pl.wave_slices = wave;
        pl.u_banks = u_b;
        pl.v_banks = v_b;
        pl.p_banks = p_b;
        pl.u_bank_bytes = std::max<uint64_t>((uint64_t)wave * (uint64_t)B * pl.u_plane_stride, 256ULL);
        pl.v_bank_bytes = std::max<uint64_t>((uint64_t)wave * (uint64_t)B * pl.v_plane_stride, 256ULL);
        pl.p_bank_bytes = std::max<uint64_t>((uint64_t)wave * (uint64_t)p_planes_per_bank * pl.p_plane_stride, 256ULL);
    }

    /* Slice 0 (real DGEMM m_0 = 256): Winograd-7 aliased directly onto buf_u/v/p (0 extra bytes at 12K B=8!). */
    const char *env_s0 = getenv("OZAKI_SMIRNOV_SLICE0_WINO");
    const bool allow_s0_wino = (!env_s0 || env_s0[0] == '\0' || atoi(env_s0) != 0);
    if (!is_zgemm_2m && allow_s0_wino && s_odd > 0 && M >= 512 && N >= 512 && K >= 512) {
        const int m2_0 = ozaki_mtl_round_up_i(ceil_div_i(M, 2), tm);
        const int n2_0 = ozaki_mtl_round_up_i(ceil_div_i(N, 2), tn);
        const int k2_0 = ozaki_mtl_round_up_i(ceil_div_i(K, 2), 32);
        if (2 * m2_0 <= pl.M_pad && 2 * n2_0 <= pl.N_pad && 2 * k2_0 <= pl.K_pad) {
            pl.slice0_use_wino = true;
            pl.m2 = m2_0;
            pl.n2 = n2_0;
            pl.k2 = k2_0;
            const uint64_t ws = std::max<uint64_t>((uint64_t)m2_0 * (uint64_t)k2_0, 256ULL);
            const uint64_t ws_off = round_up_u64(ws, 256ULL);
            const uint64_t wt = std::max<uint64_t>((uint64_t)n2_0 * (uint64_t)k2_0, 256ULL);
            const uint64_t wtmp = std::max<uint64_t>((uint64_t)m2_0 * (uint64_t)n2_0, 256ULL);

            if (pl.u_banks == 1) {
                /* Sub-offset S[0], S[1] inside buf_u[0]; T[0] in buf_v[0]; T_tmp in buf_p[0] */
                pl.slice0_suboffset_u = true;
                pl.slice0_s1_off = ws_off;
                pl.slice0_single_t = true;
                if (ws_off + ws > pl.u_bank_bytes) pl.u_bank_bytes = ws_off + ws;
                if (wt > pl.v_bank_bytes) pl.v_bank_bytes = wt;
                if (wtmp > pl.p_bank_bytes) pl.p_bank_bytes = wtmp;
            } else {
                const uint64_t v_bump_both =
                    (uint64_t)pl.u_banks * std::max(pl.u_bank_bytes, ws) +
                    (uint64_t)pl.v_banks * std::max(pl.v_bank_bytes, wt) +
                    (uint64_t)pl.p_banks * pl.p_bank_bytes +
                    (wtmp > pl.p_bank_bytes ? (wtmp - pl.p_bank_bytes) : 0ULL);
                if (v_bump_both >= (300ULL << 20)) {
                    pl.slice0_single_t = true;
                }
                if (ws > pl.u_bank_bytes) pl.u_bank_bytes = ws;
                if (!pl.slice0_single_t && wt > pl.v_bank_bytes) pl.v_bank_bytes = wt;
            }
            if (pl.k2 > safe_k_block) {
                pl.wino_qacc_bytes = wtmp;
            }
        }
    }

    uint64_t u_tot = (uint64_t)pl.u_banks * pl.u_bank_bytes;
    uint64_t v_tot = (uint64_t)pl.v_banks * pl.v_bank_bytes;
    uint64_t p_tot = (uint64_t)pl.p_banks * pl.p_bank_bytes;
    if (pl.slice0_use_wino && !pl.slice0_suboffset_u && pl.u_banks >= 2 && pl.v_banks >= 2 && pl.p_banks >= 1) {
        const uint64_t wt = std::max<uint64_t>((uint64_t)pl.n2 * (uint64_t)pl.k2, 256ULL);
        const uint64_t wtmp = std::max<uint64_t>((uint64_t)pl.m2 * (uint64_t)pl.n2, 256ULL);
        if (pl.slice0_single_t && wt > pl.v_bank_bytes) {
            v_tot += (wt - pl.v_bank_bytes);
        }
        if (wtmp > pl.p_bank_bytes) {
            p_tot += (wtmp - pl.p_bank_bytes);
        }
    }
    pl.extra_bytes = u_tot + v_tot + p_tot +
                     (uint64_t)pl.wino_s_banks * pl.wino_s_bytes +
                     (uint64_t)pl.wino_t_banks * pl.wino_t_bytes +
                     pl.wino_tmp_bytes + pl.wino_qacc_bytes;
    return pl;
}

struct FastMMBytesEstimate {
    uint64_t total_bytes = 0;
    uint64_t max_single_buf = 0;
    bool     overflow = false;
};

static inline uint64_t est_mul_u64(uint64_t a, uint64_t b, bool &overflow) {
    if (a == 0ULL || b == 0ULL) return 0ULL;
    if (a > UINT64_MAX / b) {
        overflow = true;
        return UINT64_MAX;
    }
    return a * b;
}

static inline void est_add_buf(
    FastMMBytesEstimate &est, uint64_t raw_bytes, uint64_t max_buf_bytes)
{
    if (raw_bytes == 0ULL) return;
    const uint64_t req = std::max<uint64_t>(raw_bytes, 256ULL);
    if (max_buf_bytes > 0ULL && req > max_buf_bytes) {
        est.overflow = true;
    }
    if (req > est.max_single_buf) {
        est.max_single_buf = req;
    }
    if (est.total_bytes > UINT64_MAX - req) {
        est.overflow = true;
        est.total_bytes = UINT64_MAX;
    } else {
        est.total_bytes += req;
    }
}

static uint32_t z2m_col_chunks_for_k(int K) {
    uint32_t chunk_k = 256u;
    if ((uint32_t)K > 16384u) {
        chunk_k = (((uint32_t)K + 63u) / 64u + 31u) & ~31u;
    }
    uint32_t chunks = ((uint32_t)K + chunk_k - 1u) / chunk_k;
    return (chunks == 0u) ? 1u : chunks;
}

static uint64_t estimate_z2m_scale_scratch_bytes(
    int M, int N, int K, uint64_t max_buf_bytes, bool &overflow)
{
    FastMMBytesEstimate est = {};
    est_add_buf(est, 4ULL * sizeof(uint32_t), max_buf_bytes);
    est_add_buf(est, est_mul_u64((uint64_t)M, sizeof(ozaki_mtl_z2m_scale_stats_t), est.overflow), max_buf_bytes);
    est_add_buf(est, est_mul_u64((uint64_t)N, sizeof(ozaki_mtl_z2m_scale_stats_t), est.overflow), max_buf_bytes);
    const uint32_t chunks = z2m_col_chunks_for_k(K);
    const uint64_t n_chunks = est_mul_u64((uint64_t)N, (uint64_t)chunks, est.overflow);
    est_add_buf(est, est_mul_u64(n_chunks, sizeof(ozaki_mtl_z2m_col_partial_t), est.overflow), max_buf_bytes);
    if (est.overflow) overflow = true;
    return est.total_bytes;
}

static uint64_t estimate_real_gpu_scale_scratch_bytes(int M, int N, int K, bool check_c_finite) {
    auto col_chunks = [](int vecs, int len) -> uint64_t {
        if (len >= 1024 && vecs >= 64) return 8ULL;
        if (len >= 512  && vecs >= 64) return 4ULL;
        if (len >= 256  && vecs >= 64) return 2ULL;
        return 1ULL;
    };
    const uint64_t a_size = (uint64_t)M * 8ULL;
    const uint64_t b_size = (uint64_t)N * 8ULL;
    const uint64_t b_chunks = col_chunks(N, K);
    const uint64_t b_part = (b_chunks > 1ULL) ? (b_chunks * b_size) : 0ULL;
    const uint64_t c_flag = check_c_finite ? sizeof(uint32_t) : 0ULL;
    return a_size + b_size + b_part + c_flag;
}

static void est_add_plan_scratch(
    FastMMBytesEstimate &est, const FastMMPlan &plan, uint64_t max_buf_bytes)
{
    for (int i = 0; i < plan.u_banks; ++i) {
        est_add_buf(est, plan.u_bank_bytes, max_buf_bytes);
    }
    for (int i = 0; i < plan.v_banks; ++i) {
        uint64_t sz = plan.v_bank_bytes;
        if (i == 0 && plan.algo == OZAKI_FASTMM_ALGO_SMIRNOV && plan.slice0_use_wino &&
            !plan.slice0_suboffset_u && plan.slice0_single_t &&
            plan.u_banks >= 2 && plan.v_banks >= 2 && plan.p_banks >= 1) {
            const uint64_t wt = std::max<uint64_t>((uint64_t)plan.n2 * (uint64_t)plan.k2, 256ULL);
            if (wt > sz) sz = wt;
        }
        est_add_buf(est, sz, max_buf_bytes);
    }
    for (int i = 0; i < plan.p_banks; ++i) {
        uint64_t sz = plan.p_bank_bytes;
        if (i == 0 && plan.algo == OZAKI_FASTMM_ALGO_SMIRNOV && plan.slice0_use_wino &&
            !plan.slice0_suboffset_u &&
            plan.u_banks >= 2 && plan.v_banks >= 2 && plan.p_banks >= 1) {
            const uint64_t wtmp = std::max<uint64_t>((uint64_t)plan.m2 * (uint64_t)plan.n2, 256ULL);
            if (wtmp > sz) sz = wtmp;
        }
        est_add_buf(est, sz, max_buf_bytes);
    }
    for (int i = 0; i < plan.wino_s_banks; ++i) {
        est_add_buf(est, plan.wino_s_bytes, max_buf_bytes);
    }
    for (int i = 0; i < plan.wino_t_banks; ++i) {
        est_add_buf(est, plan.wino_t_bytes, max_buf_bytes);
    }
    if (plan.wino_tmp_bytes > 0ULL) {
        est_add_buf(est, plan.wino_tmp_bytes, max_buf_bytes);
    }
    if (plan.wino_qacc_bytes > 0ULL) {
        est_add_buf(est, plan.wino_qacc_bytes, max_buf_bytes);
    }
}

static FastMMBytesEstimate estimate_fastmm_bytes(
    const FastMMPlan &plan,
    int M, int N, int K, int eff_s, bool is_zgemm_2m,
    bool need_stage_a, bool need_stage_b, bool need_stage_c,
    bool include_z2m_scale, uint64_t max_buf_bytes)
{
    FastMMBytesEstimate est = {};
    if (M <= 0 || N <= 0 || K <= 0 || eff_s <= 0) {
        est.overflow = true;
        return est;
    }

    const uint64_t elem_bytes = is_zgemm_2m ? sizeof(ozaki_complex64_t) : sizeof(double);
    const int total_planes = is_zgemm_2m ? (2 * eff_s) : eff_s;

    if (need_stage_a) {
        const uint64_t mk = est_mul_u64((uint64_t)M, (uint64_t)K, est.overflow);
        est_add_buf(est, est_mul_u64(mk, elem_bytes, est.overflow), max_buf_bytes);
    }
    if (need_stage_b) {
        const uint64_t kn = est_mul_u64((uint64_t)K, (uint64_t)N, est.overflow);
        est_add_buf(est, est_mul_u64(kn, elem_bytes, est.overflow), max_buf_bytes);
    }
    if (need_stage_c) {
        const uint64_t mn = est_mul_u64((uint64_t)M, (uint64_t)N, est.overflow);
        est_add_buf(est, est_mul_u64(mn, elem_bytes, est.overflow), max_buf_bytes);
    }

    est_add_buf(est, est_mul_u64((uint64_t)M, sizeof(int32_t), est.overflow), max_buf_bytes);
    est_add_buf(est, est_mul_u64((uint64_t)N, sizeof(int32_t), est.overflow), max_buf_bytes);
    const uint64_t mod_cnt = is_zgemm_2m ? (uint64_t)total_planes : (uint64_t)OZAKI_MTL_MAX_MODULI;
    est_add_buf(est, est_mul_u64(mod_cnt, sizeof(uint32_t), est.overflow), max_buf_bytes);
    if (is_zgemm_2m) {
        est_add_buf(est, sizeof(ozaki_mtl_z2m_moduli_buf_t), max_buf_bytes);
    }

    if (!plan.wino_fused_enc) {
        if (plan.M_pad <= 0 || plan.N_pad <= 0 || plan.K_pad <= 0 ||
            (int64_t)plan.M_pad * (int64_t)plan.K_pad > INT32_MAX ||
            (int64_t)plan.N_pad * (int64_t)plan.K_pad > INT32_MAX) {
            est.overflow = true;
            return est;
        }
        const uint64_t a_plane = est_mul_u64((uint64_t)plan.M_pad, (uint64_t)plan.K_pad, est.overflow);
        const uint64_t b_plane = est_mul_u64((uint64_t)plan.N_pad, (uint64_t)plan.K_pad, est.overflow);
        est_add_buf(est, est_mul_u64((uint64_t)total_planes, a_plane, est.overflow), max_buf_bytes);
        est_add_buf(est, est_mul_u64((uint64_t)total_planes, b_plane, est.overflow), max_buf_bytes);
    } else {
        if (plan.m2 <= 0 || plan.n2 <= 0 || plan.k2 <= 0 ||
            (int64_t)plan.m2 * (int64_t)plan.k2 > INT32_MAX ||
            (int64_t)plan.n2 * (int64_t)plan.k2 > INT32_MAX ||
            (int64_t)plan.m2 * (int64_t)plan.n2 > INT32_MAX) {
            est.overflow = true;
            return est;
        }
    }

    if (!plan.wino_fused_crt) {
        const uint64_t mn = est_mul_u64((uint64_t)M, (uint64_t)N, est.overflow);
        est_add_buf(est, est_mul_u64((uint64_t)total_planes, mn, est.overflow), max_buf_bytes);
    }

    const int rep_slices = (is_zgemm_2m || plan.algo == OZAKI_FASTMM_ALGO_WINOGRAD)
        ? total_planes : std::max(0, eff_s - 1);
    if (rep_slices > 0 && plan.moduli_rep_mult > 0) {
        const uint64_t rep_cnt = est_mul_u64((uint64_t)rep_slices, (uint64_t)plan.moduli_rep_mult, est.overflow);
        est_add_buf(est, est_mul_u64(rep_cnt, sizeof(uint32_t), est.overflow), max_buf_bytes);
    }

    est_add_plan_scratch(est, plan, max_buf_bytes);

    if (is_zgemm_2m && include_z2m_scale) {
        const uint64_t zsc = estimate_z2m_scale_scratch_bytes(M, N, K, max_buf_bytes, est.overflow);
        if (est.total_bytes > UINT64_MAX - zsc) {
            est.overflow = true;
            est.total_bytes = UINT64_MAX;
        } else {
            est.total_bytes += zsc;
        }
    }
    return est;
}

static FastMMBytesEstimate estimate_fastmm_tier2_bytes(
    const FastMMPlan &tile_plan,
    int M, int N, int bm, int bn, int bk, int eff_s, bool is_zgemm_2m,
    bool need_stage_a, bool need_stage_b, bool need_stage_c,
    uint64_t max_buf_bytes)
{
    FastMMBytesEstimate est = {};
    if (M <= 0 || N <= 0 || bm <= 0 || bn <= 0 || bk <= 0 || eff_s <= 0 ||
        tile_plan.m2 <= 0 || tile_plan.n2 <= 0 || tile_plan.k2 <= 0 ||
        (int64_t)tile_plan.m2 * (int64_t)tile_plan.k2 > INT32_MAX ||
        (int64_t)tile_plan.n2 * (int64_t)tile_plan.k2 > INT32_MAX ||
        (int64_t)tile_plan.m2 * (int64_t)tile_plan.n2 > INT32_MAX) {
        est.overflow = true;
        return est;
    }

    const uint64_t elem_bytes = is_zgemm_2m ? sizeof(ozaki_complex64_t) : sizeof(double);
    const int total_planes = is_zgemm_2m ? (2 * eff_s) : eff_s;

    if (need_stage_a) {
        const uint64_t bmk = est_mul_u64((uint64_t)bm, (uint64_t)bk, est.overflow);
        est_add_buf(est, est_mul_u64(bmk, elem_bytes, est.overflow), max_buf_bytes);
    }
    if (need_stage_b) {
        const uint64_t bkn = est_mul_u64((uint64_t)bk, (uint64_t)bn, est.overflow);
        est_add_buf(est, est_mul_u64(bkn, elem_bytes, est.overflow), max_buf_bytes);
    }
    if (need_stage_c) {
        const uint64_t bmn = est_mul_u64((uint64_t)bm, (uint64_t)bn, est.overflow);
        est_add_buf(est, est_mul_u64(bmn, elem_bytes, est.overflow), max_buf_bytes);
    }

    est_add_buf(est, est_mul_u64((uint64_t)M, sizeof(int32_t), est.overflow), max_buf_bytes);
    est_add_buf(est, est_mul_u64((uint64_t)N, sizeof(int32_t), est.overflow), max_buf_bytes);
    const uint64_t mod_cnt = is_zgemm_2m ? (uint64_t)total_planes : (uint64_t)OZAKI_MTL_MAX_MODULI;
    est_add_buf(est, est_mul_u64(mod_cnt, sizeof(uint32_t), est.overflow), max_buf_bytes);
    if (is_zgemm_2m) {
        est_add_buf(est, sizeof(ozaki_mtl_z2m_moduli_buf_t), max_buf_bytes);
    }
    est_add_buf(est, est_mul_u64((uint64_t)total_planes * 7ULL, sizeof(uint32_t), est.overflow), max_buf_bytes);

    const uint64_t bmn = est_mul_u64((uint64_t)bm, (uint64_t)bn, est.overflow);
    est_add_buf(est, est_mul_u64((uint64_t)total_planes, bmn, est.overflow), max_buf_bytes);
    est_add_plan_scratch(est, tile_plan, max_buf_bytes);
    return est;
}

static FastMMPlan build_winograd_fused_plan_variant(
    int M, int N, int K, int eff_s,
    int wino_tile_m, int wino_tile_n,
    bool is_zgemm_2m, bool wino_fused_crt,
    int w_mod, bool pingpong, bool pad_skew_for_subtiles)
{
    FastMMPlan pl = {};
    pl.algo = OZAKI_FASTMM_ALGO_WINOGRAD;
    pl.wino_mode = 1;
    pl.wino_fused_enc = true;
    pl.wino_fused_crt = wino_fused_crt;
    pl.moduli_rep_mult = 7;

    const int tm = std::max(wino_tile_m, 32);
    const int tn = std::max(wino_tile_n, 32);
    const bool skew = resolve_skew_enabled();
    const int total_slices = is_zgemm_2m ? (2 * eff_s) : eff_s;

    pl.m2 = ozaki_mtl_round_up_i(ceil_div_i(M, 2), tm);
    pl.n2 = ozaki_mtl_round_up_i(ceil_div_i(N, 2), tn);
    pl.k2 = ozaki_mtl_round_up_i(ceil_div_i(K, 2), 32);
    pl.M_pad = 2 * pl.m2;
    pl.N_pad = 2 * pl.n2;
    pl.K_pad = 2 * pl.k2;

    const uint64_t raw_u = (uint64_t)pl.m2 * (uint64_t)pl.k2;
    const uint64_t raw_v = (uint64_t)pl.n2 * (uint64_t)pl.k2;
    const uint64_t raw_p = (uint64_t)pl.m2 * (uint64_t)pl.n2;
    if (pad_skew_for_subtiles) {
        pl.u_plane_stride = (skew && raw_u >= 65536ULL) ? (raw_u + 4096ULL) : raw_u;
        pl.v_plane_stride = (skew && raw_v >= 65536ULL) ? (raw_v + 4096ULL) : raw_v;
        pl.p_plane_stride = (skew && raw_p >= 65536ULL) ? (raw_p + 4096ULL) : raw_p;
    } else {
        pl.u_plane_stride = skewed_plane_bytes(raw_u, skew);
        pl.v_plane_stride = skewed_plane_bytes(raw_v, skew);
        pl.p_plane_stride = skewed_plane_bytes(raw_p, skew);
    }

    const int eff_mod = std::max(1, eff_s);
    const int clamped_wm = std::clamp(w_mod, 1, eff_mod);
    const int wave = is_zgemm_2m ? (2 * clamped_wm) : clamped_wm;
    const bool use_pp = pingpong && (total_slices > wave);

    pl.wave_slices = wave;
    pl.double_uv = use_pp;
    pl.u_banks = use_pp ? 2 : 1;
    pl.v_banks = use_pp ? 2 : 1;
    pl.u_bank_bytes = std::max<uint64_t>((uint64_t)wave * 7ULL * pl.u_plane_stride, 256ULL);
    pl.v_bank_bytes = std::max<uint64_t>((uint64_t)wave * 7ULL * pl.v_plane_stride, 256ULL);

    if (wino_fused_crt) {
        pl.double_p = false;
        pl.p_banks = 1;
        pl.p_bank_bytes = std::max<uint64_t>((uint64_t)total_slices * 7ULL * pl.p_plane_stride, 256ULL);
    } else {
        pl.double_p = use_pp;
        pl.p_banks = use_pp ? 2 : 1;
        pl.p_bank_bytes = std::max<uint64_t>((uint64_t)wave * 7ULL * pl.p_plane_stride, 256ULL);
    }
    pl.eff_overlap = use_pp ? 3 : 0;
    pl.extra_bytes = (uint64_t)pl.u_banks * pl.u_bank_bytes +
                     (uint64_t)pl.v_banks * pl.v_bank_bytes +
                     (uint64_t)pl.p_banks * pl.p_bank_bytes;
    return pl;
}

static bool try_build_winograd_tier1_plan(
    int M, int N, int K, int eff_s,
    int wino_tile_m, int wino_tile_n,
    bool is_zgemm_2m, bool slice_commands,
    bool need_stage_a, bool need_stage_b, bool need_stage_c,
    uint64_t ws_limit, uint64_t max_buf_bytes,
    FastMMPlan &out_plan, bool &out_use_gpu_z2m_scale)
{
    const bool want_pp = resolve_wino_pingpong_enabled();
    const int ov_wave = resolve_wino_wave_override();
    int max_wmod = is_zgemm_2m ? std::min(3, eff_s) : std::min(4, eff_s);
    if (ov_wave > 0) {
        max_wmod = std::min(eff_s, std::max(1, ov_wave));
    } else if (slice_commands) {
        max_wmod = 1;
    }

    /* Match Level 0's Q7_all cap (4200 MiB) and 2-bank ping-pong caps (3200 MiB UV,
     * 1024 MiB P) so Tier 1 never picks a bloated/slow Q7_all plan when C_rem is
     * smaller and faster, nor huge 2-bank UV/P waves that contend on DRAM/SLC. */
    constexpr uint64_t kTier1Q7CapBytes = 4200ULL << 20;
    constexpr uint64_t kTier1PpUvOneCap = 1600ULL << 20; /* 2 banks <= 3200 MiB */
    constexpr uint64_t kTier1PpPOneCap  = 512ULL << 20;  /* 2 banks <= 1024 MiB */

    const uint64_t total_slices = (uint64_t)(is_zgemm_2m ? (2 * eff_s) : eff_s);
    bool c_rem_ov = false;
    const uint64_t mn_bytes = est_mul_u64((uint64_t)M, (uint64_t)N, c_rem_ov);
    const uint64_t c_rem_raw = est_mul_u64(total_slices, mn_bytes, c_rem_ov);
    const uint64_t c_rem_bytes = c_rem_ov ? UINT64_MAX : std::max<uint64_t>(c_rem_raw, 256ULL);

    auto search = [&](bool include_z2m_scale) -> bool {
        for (int crt_mode = 0; crt_mode < 2; ++crt_mode) {
            const bool fused_crt = (crt_mode == 0);
            for (int wm = max_wmod; wm >= 1; --wm) {
                for (int pp_try = (want_pp ? 1 : 0); pp_try >= 0; --pp_try) {
                    const FastMMPlan cand = build_winograd_fused_plan_variant(
                        M, N, K, eff_s, wino_tile_m, wino_tile_n,
                        is_zgemm_2m, fused_crt, wm, pp_try != 0, false);
                    if (pp_try != 0 && cand.double_uv) {
                        const bool uv_too_big =
                            (cand.u_bank_bytes > kTier1PpUvOneCap) ||
                            (cand.v_bank_bytes > kTier1PpUvOneCap) ||
                            (cand.u_bank_bytes + cand.v_bank_bytes > kTier1PpUvOneCap);
                        const bool p_too_big = (!fused_crt) && (cand.p_bank_bytes > kTier1PpPOneCap);
                        if (uv_too_big || p_too_big) {
                            continue;
                        }
                    }
                    if (fused_crt) {
                        const uint64_t q7_all_bytes = cand.p_bank_bytes;
                        bool p_ov = false;
                        const uint64_t p_one_raw = est_mul_u64(
                            (uint64_t)cand.wave_slices * 7ULL, cand.p_plane_stride, p_ov);
                        const uint64_t p_one_bytes = p_ov
                            ? UINT64_MAX : std::max<uint64_t>(p_one_raw, 256ULL);
                        const bool unfused_pp =
                            (pp_try != 0) && cand.double_uv && (p_one_bytes <= kTier1PpPOneCap);
                        const uint64_t p_wave_bytes = est_mul_u64(
                            unfused_pp ? 2ULL : 1ULL, p_one_bytes, p_ov);
                        const uint64_t unfused_p_total =
                            (c_rem_ov || p_ov || c_rem_bytes > UINT64_MAX - p_wave_bytes)
                                ? UINT64_MAX
                                : (c_rem_bytes + p_wave_bytes);
                        if (q7_all_bytes > kTier1Q7CapBytes || q7_all_bytes >= unfused_p_total) {
                            continue;
                        }
                    }
                    const FastMMBytesEstimate est = estimate_fastmm_bytes(
                        cand, M, N, K, eff_s, is_zgemm_2m,
                        need_stage_a, need_stage_b, need_stage_c,
                        include_z2m_scale, max_buf_bytes);
                    if (!est.overflow && est.total_bytes <= ws_limit) {
                        out_plan = cand;
                        out_use_gpu_z2m_scale = include_z2m_scale;
                        return true;
                    }
                }
            }
        }
        return false;
    };

    if (is_zgemm_2m) {
        if (search(true)) return true;
        return search(false);
    }
    return search(false);
}

static bool try_build_lean_smirnov_plan(
    ozaki_fastmm_algo_t algo,
    int M, int N, int K, int eff_s,
    int wino_tile_m, int wino_tile_n, int safe_k_block,
    bool is_zgemm_2m,
    bool need_stage_a, bool need_stage_b, bool need_stage_c,
    uint64_t ws_limit, uint64_t max_buf_bytes,
    FastMMPlan &out_plan, bool &out_use_gpu_z2m_scale)
{
    if (algo != OZAKI_FASTMM_ALGO_SMIRNOV && algo != OZAKI_FASTMM_ALGO_WINO_SMIRNOV) {
        return false;
    }
    const int tm = std::max(wino_tile_m, 32);
    const int tn = std::max(wino_tile_n, 32);
    const bool skew = resolve_skew_enabled();
    const int s_odd = is_zgemm_2m ? (2 * eff_s) : std::max(0, eff_s - 1);

    FastMMPlan pl = {};
    pl.algo = algo;
    if (algo == OZAKI_FASTMM_ALGO_WINO_SMIRNOV) {
        pl.mb = ozaki_mtl_round_up_i(ceil_div_i(M, 6), tm);
        pl.nb = ozaki_mtl_round_up_i(ceil_div_i(N, 12), tn);
        pl.kb = ozaki_mtl_round_up_i(ceil_div_i(K, 6), 32);
        pl.M_pad = 6 * pl.mb;
        pl.N_pad = 12 * pl.nb;
        pl.K_pad = 6 * pl.kb;
        pl.m2 = 3 * pl.mb;
        pl.n2 = 6 * pl.nb;
        pl.k2 = 3 * pl.kb;
        pl.u_plane_stride = skewed_plane_bytes((uint64_t)pl.mb * (uint64_t)pl.kb, skew);
        pl.v_plane_stride = skewed_plane_bytes((uint64_t)pl.nb * (uint64_t)pl.kb, skew);
        pl.p_plane_stride = skewed_plane_bytes((uint64_t)pl.mb * (uint64_t)pl.nb, skew);
        if (s_odd > 0) {
            pl.group_size = 4;
            pl.use_ring3 = true;
            pl.wave_slices = 1;
            pl.moduli_rep_mult = 28;
            pl.u_banks = 1;
            pl.v_banks = 1;
            pl.p_banks = 2;
            pl.double_p = true;
            pl.u_bank_bytes = std::max<uint64_t>(28ULL * pl.u_plane_stride, 256ULL);
            pl.v_bank_bytes = std::max<uint64_t>(28ULL * pl.v_plane_stride, 256ULL);
            pl.p_bank_bytes = std::max<uint64_t>(28ULL * pl.p_plane_stride, 256ULL);
            if (!is_zgemm_2m) {
                pl.slice0_use_wino = true;
                pl.slice0_single_t = true;
                pl.slice0_suboffset_u = true;
                pl.slice0_s1_off = round_up_u64((uint64_t)pl.m2 * (uint64_t)pl.k2, 256ULL);
                if (pl.k2 > safe_k_block) {
                    pl.wino_qacc_bytes = std::max<uint64_t>((uint64_t)pl.m2 * (uint64_t)pl.n2, 256ULL);
                }
            }
        }
    } else {
        pl.mb = ozaki_mtl_round_up_i(ceil_div_i(M, 3), tm);
        pl.nb = ozaki_mtl_round_up_i(ceil_div_i(N, 6), tn);
        pl.kb = ozaki_mtl_round_up_i(ceil_div_i(K, 3), 32);
        pl.M_pad = 3 * pl.mb;
        pl.N_pad = 6 * pl.nb;
        pl.K_pad = 3 * pl.kb;
        pl.u_plane_stride = skewed_plane_bytes((uint64_t)pl.mb * (uint64_t)pl.kb, skew);
        pl.v_plane_stride = skewed_plane_bytes((uint64_t)pl.nb * (uint64_t)pl.kb, skew);
        pl.p_plane_stride = skewed_plane_bytes((uint64_t)pl.mb * (uint64_t)pl.nb, skew);
        if (s_odd > 0) {
            pl.group_size = 4;
            pl.use_ring3 = true;
            pl.wave_slices = 1;
            pl.moduli_rep_mult = 4;
            pl.u_banks = 1;
            pl.v_banks = 1;
            pl.p_banks = 2;
            pl.double_p = true;
            pl.u_bank_bytes = std::max<uint64_t>(4ULL * pl.u_plane_stride, 256ULL);
            pl.v_bank_bytes = std::max<uint64_t>(4ULL * pl.v_plane_stride, 256ULL);
            pl.p_bank_bytes = std::max<uint64_t>(4ULL * pl.p_plane_stride, 256ULL);
        }
    }
    pl.extra_bytes = (uint64_t)pl.u_banks * pl.u_bank_bytes +
                     (uint64_t)pl.v_banks * pl.v_bank_bytes +
                     (uint64_t)pl.p_banks * pl.p_bank_bytes +
                     pl.wino_qacc_bytes;

    auto fits = [&](bool inc_z2m_scale) -> bool {
        const FastMMBytesEstimate est = estimate_fastmm_bytes(
            pl, M, N, K, eff_s, is_zgemm_2m,
            need_stage_a, need_stage_b, need_stage_c,
            inc_z2m_scale, max_buf_bytes);
        if (!est.overflow && est.total_bytes <= ws_limit) {
            out_plan = pl;
            out_use_gpu_z2m_scale = inc_z2m_scale;
            return true;
        }
        return false;
    };
    if (is_zgemm_2m) {
        return fits(true) || fits(false);
    }
    return fits(false);
}

struct FastMMTier2Config {
    int        bm = 0;
    int        bn = 0;
    int        bk = 0;
    FastMMPlan tile_plan = {};
    uint64_t   est_bytes = 0;
};

static bool try_fit_tier2_block_dim(
    int M, int N, int K, int eff_s,
    int block_dim, int wino_tile_m, int wino_tile_n,
    bool is_zgemm_2m, bool slice_commands,
    bool need_stage_a, bool need_stage_b, bool need_stage_c,
    uint64_t ws_limit, uint64_t max_buf_bytes,
    FastMMTier2Config &out_cfg)
{
    const int align = fastmm_block_align(wino_tile_m, wino_tile_n);
    if (block_dim < align || (block_dim % align) != 0) return false;
    const int bm = std::min(M, block_dim);
    const int bn = std::min(N, block_dim);
    const int bk = std::min(K, block_dim);
    if (bm == M && bn == N && bk == K) return false;

    const bool want_pp = resolve_wino_pingpong_enabled();
    const int ov_wave = resolve_wino_wave_override();
    int max_wmod = is_zgemm_2m ? std::min(3, eff_s) : std::min(4, eff_s);
    if (ov_wave > 0) {
        max_wmod = std::min(eff_s, std::max(1, ov_wave));
    } else if (slice_commands) {
        max_wmod = 1;
    }

    for (int wm = max_wmod; wm >= 1; --wm) {
        for (int pp_try = (want_pp ? 1 : 0); pp_try >= 0; --pp_try) {
            const FastMMPlan cand = build_winograd_fused_plan_variant(
                bm, bn, bk, eff_s, wino_tile_m, wino_tile_n,
                is_zgemm_2m, false /* wino_fused_crt */, wm, pp_try != 0,
                true /* pad_skew_for_subtiles */);
            const FastMMBytesEstimate est = estimate_fastmm_tier2_bytes(
                cand, M, N, bm, bn, bk, eff_s, is_zgemm_2m,
                need_stage_a, need_stage_b, need_stage_c, max_buf_bytes);
            if (!est.overflow && est.total_bytes <= ws_limit) {
                out_cfg.bm = bm;
                out_cfg.bn = bn;
                out_cfg.bk = bk;
                out_cfg.tile_plan = cand;
                out_cfg.est_bytes = est.total_bytes;
                return true;
            }
        }
    }
    return false;
}

static bool try_build_fastmm_tier2_config(
    int M, int N, int K, int eff_s,
    int wino_tile_m, int wino_tile_n,
    bool is_zgemm_2m, bool slice_commands,
    bool need_stage_a, bool need_stage_b, bool need_stage_c,
    uint64_t ws_limit, uint64_t max_buf_bytes,
    bool allow_small_test_blocks, int explicit_block_dim,
    FastMMTier2Config &out_cfg)
{
    if (explicit_block_dim > 0) {
        if (try_fit_tier2_block_dim(
                M, N, K, eff_s, explicit_block_dim, wino_tile_m, wino_tile_n,
                is_zgemm_2m, slice_commands,
                need_stage_a, need_stage_b, need_stage_c,
                ws_limit, max_buf_bytes, out_cfg)) {
            return true;
        }
    }

    const int prod_cands[] = {8192, 6144, 4096, 2048, 1024};
    const int test_cands[] = {8192, 6144, 4096, 2048, 1024, 512, 256};
    const int *cands = allow_small_test_blocks ? test_cands : prod_cands;
    const size_t n_cands = allow_small_test_blocks
        ? (sizeof(test_cands) / sizeof(test_cands[0]))
        : (sizeof(prod_cands) / sizeof(prod_cands[0]));

    for (size_t i = 0; i < n_cands; ++i) {
        if (try_fit_tier2_block_dim(
                M, N, K, eff_s, cands[i], wino_tile_m, wino_tile_n,
                is_zgemm_2m, slice_commands,
                need_stage_a, need_stage_b, need_stage_c,
                ws_limit, max_buf_bytes, out_cfg)) {
            return true;
        }
    }
    return false;
}

struct SmirnovMetalState {
    std::mutex mutex;
    id<MTLDevice> dev = nil;
    std::string shader_dir;
    bool initialized = false;
    bool z2m_loaded = false;
    ozaki_metal_scaling *scaling = nullptr;

    ~SmirnovMetalState() { ozaki_metal_scaling_destroy(scaling); }


    int wino_tile_m = 32;
    int wino_tile_n = 32;
    int wino_tile_sg = 1;

    /* Skewed-plane 63.53 TOPS FastMM NAX GEMM (ozaki_winograd.metal) */
    id<MTLComputePipelineState> pso_fastmm_gemm_aligned = nil;
    id<MTLComputePipelineState> pso_fastmm_gemm_general = nil;

    /* Winograd-7 kernels (ozaki_winograd.metal) */
    id<MTLComputePipelineState> pso_wino_build_s4 = nil;
    id<MTLComputePipelineState> pso_wino_build_t4 = nil;
    id<MTLComputePipelineState> pso_wino_build_a7 = nil;
    id<MTLComputePipelineState> pso_wino_build_b7 = nil;
    id<MTLComputePipelineState> pso_wino_fused_enc_a7_real = nil;
    id<MTLComputePipelineState> pso_wino_fused_enc_b7_real = nil;
    id<MTLComputePipelineState> pso_wino_fused_enc_a7_z2m = nil;
    id<MTLComputePipelineState> pso_wino_fused_enc_b7_z2m = nil;
    id<MTLComputePipelineState> pso_wino_recombine_q7 = nil;
    id<MTLComputePipelineState> pso_wino_recombine_q7_vec4 = nil;
    id<MTLComputePipelineState> pso_wino_recombine_q7_vec8 = nil;
    id<MTLComputePipelineState> pso_wino_recombine_q7_acc = nil;
    id<MTLComputePipelineState> pso_wino_recombine_q7_vec4_acc = nil;
    id<MTLComputePipelineState> pso_wino_recombine_q7_vec8_acc = nil;
    id<MTLComputePipelineState> pso_wino_fused_q7_crt_s14 = nil;
    id<MTLComputePipelineState> pso_wino_fused_q7_crt_ep_s14 = nil;
    id<MTLComputePipelineState> pso_wino_fused_q7_crt_s16 = nil;
    id<MTLComputePipelineState> pso_wino_fused_q7_crt_ep_s16 = nil;
    id<MTLComputePipelineState> pso_wino_fused_q7_crt_general = nil;
    id<MTLComputePipelineState> pso_wino_build_s[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_wino_build_t[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_wino_q0_store_tmp = nil;
    id<MTLComputePipelineState> pso_wino_q1_add_c_aligned = nil;
    id<MTLComputePipelineState> pso_wino_q1_add_c_general = nil;
    id<MTLComputePipelineState> pso_wino_q56_acc_tmp = nil;
    id<MTLComputePipelineState> pso_wino_q2_add_c_aligned = nil;
    id<MTLComputePipelineState> pso_wino_q2_add_c_general = nil;
    id<MTLComputePipelineState> pso_wino_q3_sub_c_aligned = nil;
    id<MTLComputePipelineState> pso_wino_q3_sub_c_general = nil;
    id<MTLComputePipelineState> pso_wino_q4_dual_c_aligned = nil;
    id<MTLComputePipelineState> pso_wino_q4_dual_c_general = nil;
    id<MTLComputePipelineState> pso_wino_kblock_accum = nil;
    id<MTLComputePipelineState> pso_wino_kblock_epilogue = nil;

    /* 1-Level Smirnov 5-group (B=8), 10-quad (B=4), 20-pair (B=2), vec4/vec8 & all40 kernels */
    id<MTLComputePipelineState> pso_build_u[5] = {};
    id<MTLComputePipelineState> pso_build_v[5] = {};
    id<MTLComputePipelineState> pso_build_u_q[10] = {};
    id<MTLComputePipelineState> pso_build_v_q[10] = {};
    id<MTLComputePipelineState> pso_build_u_p[20] = {};
    id<MTLComputePipelineState> pso_build_v_p[20] = {};
    id<MTLComputePipelineState> pso_accum_w[5] = {};
    id<MTLComputePipelineState> pso_accum_w_vec4[5] = {};
    id<MTLComputePipelineState> pso_accum_w_vec8[5] = {};
    id<MTLComputePipelineState> pso_accum_w_pair[5] = {};
    id<MTLComputePipelineState> pso_accum_w_pair_vec4[5] = {};
    id<MTLComputePipelineState> pso_accum_w_pair_vec8[5] = {};
    id<MTLComputePipelineState> pso_build_u_all40 = nil;
    id<MTLComputePipelineState> pso_build_v_all40 = nil;
    id<MTLComputePipelineState> pso_reconstruct_w_all40_b40 = nil;
    id<MTLComputePipelineState> pso_reconstruct_w_all40_b40_vec4 = nil;
    id<MTLComputePipelineState> pso_reconstruct_w_all40_b8 = nil;
    id<MTLComputePipelineState> pso_reconstruct_w_all40_b8_vec4 = nil;
    id<MTLComputePipelineState> pso_reconstruct_w_all40_b4 = nil;
    id<MTLComputePipelineState> pso_reconstruct_w_all40_b4_vec4 = nil;
    id<MTLComputePipelineState> pso_reconstruct_w_all40_b2 = nil;
    id<MTLComputePipelineState> pso_reconstruct_w_all40_b2_vec4 = nil;

    /* Order B Fused 2-Level Smirnov (x) Winograd kernels */
    id<MTLComputePipelineState> pso_sw_build_u7[5] = {};
    id<MTLComputePipelineState> pso_sw_build_v7[5] = {};
    id<MTLComputePipelineState> pso_sw_build_u7_q[10] = {};
    id<MTLComputePipelineState> pso_sw_build_v7_q[10] = {};
    id<MTLComputePipelineState> pso_sw_accum_w[5] = {};
    id<MTLComputePipelineState> pso_sw_accum_w_vec4[5] = {};
    id<MTLComputePipelineState> pso_sw_accum_w_pair[5] = {};
    id<MTLComputePipelineState> pso_sw_accum_w_pair_vec4[5] = {};
    id<MTLComputePipelineState> pso_sw_reconstruct_w_all280_b8 = nil;
    id<MTLComputePipelineState> pso_sw_reconstruct_w_all280_b8_vec4 = nil;
    id<MTLComputePipelineState> pso_sw_reconstruct_w_all280_b4 = nil;
    id<MTLComputePipelineState> pso_sw_reconstruct_w_all280_b4_vec4 = nil;

    /* Reused real Ozaki-II encode & CRT kernels */
    id<MTLComputePipelineState> pso_enc_direct_vec4 = nil;
    id<MTLComputePipelineState> pso_enc_direct = nil;
    id<MTLComputePipelineState> pso_enc_trans_vec4_128 = nil;
    id<MTLComputePipelineState> pso_enc_trans_vec4 = nil;
    id<MTLComputePipelineState> pso_enc_trans = nil;
    id<MTLComputePipelineState> pso_crt_epilogue = nil;
    id<MTLComputePipelineState> pso_crt_const_vec4_s14 = nil;
    id<MTLComputePipelineState> pso_crt_const_vec4_s16 = nil;
    id<MTLComputePipelineState> pso_crt_const_vec4_ep_s14 = nil;
    id<MTLComputePipelineState> pso_crt_const_vec4_ep_s16 = nil;

    /* Lazy ZGEMM 2M GPU scale, encode & CRT kernels */
    id<MTLComputePipelineState> pso_z2m_fused_256 = nil;
    id<MTLComputePipelineState> pso_z2m_fused_128 = nil;
    id<MTLComputePipelineState> pso_z2m_scale_only_256 = nil;
    id<MTLComputePipelineState> pso_z2m_scale_only_128 = nil;
    id<MTLComputePipelineState> pso_z2m_col_chunked = nil;
    id<MTLComputePipelineState> pso_z2m_col_reduce = nil;
    id<MTLComputePipelineState> pso_z2m_check_finite = nil;
    id<MTLComputePipelineState> pso_z2m_enc_direct = nil;
    id<MTLComputePipelineState> pso_z2m_enc_trans = nil;
    id<MTLComputePipelineState> pso_z2m_enc_trans_guarded = nil;
    id<MTLComputePipelineState> pso_z2m_crt_epilogue = nil;
    id<MTLComputePipelineState> pso_z2m_crt_fast_vec2_s15 = nil;
    id<MTLComputePipelineState> pso_z2m_crt_fast_vec2_s16 = nil;
    id<MTLComputePipelineState> pso_z2m_crt_fast_vec2_s18 = nil;
    id<MTLComputePipelineState> pso_wino_fused_z2m_q7_crt_s15 = nil;
    id<MTLComputePipelineState> pso_wino_fused_z2m_q7_crt_s16 = nil;
    id<MTLComputePipelineState> pso_wino_fused_z2m_q7_crt_s18 = nil;
    id<MTLComputePipelineState> pso_wino_fused_z2m_q7_crt_epilogue = nil;

    /* Hardware timestamp counter buffer for single-CB per-stage profiling */
    id<MTLCounterSampleBuffer> counter_buf = nil;
    NSUInteger counter_cap = 0;
    bool profile_counters_checked = false;

    /* Reusable shared Metal buffers */
    id<MTLBuffer> buf_stage_a = nil;
    id<MTLBuffer> buf_stage_b = nil;
    id<MTLBuffer> buf_stage_c = nil;
    id<MTLBuffer> buf_mu = nil;
    id<MTLBuffer> buf_nu = nil;
    id<MTLBuffer> buf_a_mod = nil;
    id<MTLBuffer> buf_b_mod = nil;
    id<MTLBuffer> buf_c_rem = nil;
    id<MTLBuffer> buf_u[2] = {nil, nil};
    id<MTLBuffer> buf_v[2] = {nil, nil};
    id<MTLBuffer> buf_p[3] = {nil, nil, nil};
    id<MTLBuffer> buf_wino_s[2] = {nil, nil};
    id<MTLBuffer> buf_wino_t[2] = {nil, nil};
    id<MTLBuffer> buf_wino_tmp = nil;
    id<MTLBuffer> buf_wino_qacc = nil;
    id<MTLBuffer> buf_moduli = nil;
    id<MTLBuffer> buf_moduli_rep = nil;
    id<MTLBuffer> buf_z2m_moduli = nil;
    id<MTLBuffer> buf_z2m_status = nil;
    id<MTLBuffer> buf_z2m_scan_a = nil;
    id<MTLBuffer> buf_z2m_scan_b = nil;
    id<MTLBuffer> buf_z2m_col_partials = nil;


    template <typename Fn>
    void visit_workspace_buffers(Fn visit) {
        id<MTLBuffer> __strong *buffers[] = {
            &buf_stage_a, &buf_stage_b, &buf_stage_c, &buf_mu,
            &buf_nu, &buf_a_mod, &buf_b_mod, &buf_c_rem,
            &buf_u[0], &buf_u[1], &buf_v[0], &buf_v[1],
            &buf_p[0], &buf_p[1], &buf_p[2], &buf_wino_s[0],
            &buf_wino_s[1], &buf_wino_t[0], &buf_wino_t[1], &buf_wino_tmp,
            &buf_wino_qacc, &buf_moduli, &buf_moduli_rep, &buf_z2m_moduli,
            &buf_z2m_status, &buf_z2m_scan_a, &buf_z2m_scan_b, &buf_z2m_col_partials
        };
        for (auto *buffer : buffers) visit(*buffer);
    }

    void trim() {
        visit_workspace_buffers([](id<MTLBuffer> __strong &buffer) { buffer = nil; });
        counter_buf = nil;
        counter_cap = 0;
        profile_counters_checked = false;
        ozaki_metal_scaling_trim(scaling);
    }

    uint64_t workspace_bytes() {
        uint64_t bytes = ozaki_metal_scaling_bytes(scaling)
            + counter_cap * sizeof(MTLCounterResultTimestamp);
        visit_workspace_buffers([&](id<MTLBuffer> buffer) { bytes += buffer.length; });
        return bytes;
    }
};

/* The pipeline state is shared across contexts. Retained buffers, scaling scratch,
 * and timestamp counters all count against the active working-set cap. Before data
 * is written into active buffers, oversized cached active slots can be shrunk to
 * their exact requested sizes so warm caches never trigger false -2 OOMs. */
class FastMMWorkspace {
public:
    FastMMWorkspace(SmirnovMetalState &state, id<MTLDevice> dev,
                    ozaki_resource_profile_t profile, uint64_t limit,
                    bool want_counters)
        : state_(state), dev_(dev), limit_(limit),
          idle_plane_limit_(ozaki_mtl_profile_idle_plane_limit(profile)),
          want_counters_(want_counters) {
        if (limit_ != UINT64_MAX) {
            cached_bytes_ = state_.workspace_bytes();
            if (cached_bytes_ > limit_) {
                state_.trim();
                cached_bytes_ = 0;
            }
            const uint64_t future_counter =
                (want_counters_ && state_.counter_cap == 0 &&
                 !(state_.profile_counters_checked && !state_.counter_buf))
                    ? (4096ULL * sizeof(MTLCounterResultTimestamp))
                    : 0ULL;
            alloc_limit_ = (limit_ > future_counter) ? (limit_ - future_counter) : 0ULL;
        } else {
            alloc_limit_ = UINT64_MAX;
        }
    }

    ~FastMMWorkspace() {
        if (idle_plane_limit_ != UINT64_MAX) {
            state_.visit_workspace_buffers([&](id<MTLBuffer> __strong &buffer) {
                if (buffer.length >= idle_plane_limit_) buffer = nil;
            });
        }
        if (limit_ != UINT64_MAX && state_.workspace_bytes() > limit_) state_.trim();
    }

    void mark_data_committed() { data_committed_ = true; }

    void record_live_peak() {
        const uint64_t live = state_.workspace_bytes();
        if (live > peak_live_bytes_) peak_live_bytes_ = live;
    }

    uint64_t peak_live_bytes() const { return peak_live_bytes_; }

    void release_slot(id<MTLBuffer> __strong &slot) {
        active_.erase(
            std::remove_if(active_.begin(), active_.end(),
                           [&](const ActiveSlot &e) { return e.slot == &slot; }),
            active_.end());
        slot = nil;
        cached_bytes_ = state_.workspace_bytes();
    }

    bool prepare_for_real_scaling(uint64_t need_bytes) {
        if (limit_ == UINT64_MAX) return true;
        if (ozaki_metal_scaling_bytes(state_.scaling) > 0) {
            const uint64_t live = state_.workspace_bytes();
            if (live > alloc_limit_ || need_bytes > alloc_limit_ - live) {
                ozaki_metal_scaling_trim(state_.scaling);
                cached_bytes_ = state_.workspace_bytes();
            }
        }
        if (!ensure_headroom(need_bytes)) {
            ozaki_metal_scaling_trim(state_.scaling);
            cached_bytes_ = state_.workspace_bytes();
            return false;
        }
        return true;
    }

    void prepare_for_counters() {
        if (limit_ == UINT64_MAX || !want_counters_ || state_.counter_buf) return;
        constexpr uint64_t kCounterBytes = 4096ULL * sizeof(MTLCounterResultTimestamp);
        const uint64_t live = state_.workspace_bytes();
        if (live <= limit_ && kCounterBytes <= limit_ - live) return;
        evict_inactive_buffers();
        ozaki_metal_scaling_trim(state_.scaling);
        cached_bytes_ = state_.workspace_bytes();
    }

    bool alloc(id<MTLBuffer> __strong &slot, size_t elem,
               std::initializer_list<int> dims, uint64_t &requested) {
        size_t bytes;
        if (!ozaki_mtl_checked_size(dev_.maxBufferLength, elem, dims, bytes)) return false;
        return alloc_bytes(slot, bytes, requested);
    }

    bool alloc_bytes(id<MTLBuffer> __strong &slot, size_t bytes, uint64_t &requested) {
        if (bytes == 0) return true;
        const size_t req = std::max(bytes, size_t{256});
        if (limit_ != UINT64_MAX) {
            if (req > alloc_limit_) return false;
            cached_bytes_ = state_.workspace_bytes();
            const size_t old_length = slot.length;
            const bool shrink_oversized =
                (old_length > req) &&
                (old_length >= idle_plane_limit_ ||
                 old_length > alloc_limit_ / 4ULL ||
                 cached_bytes_ > alloc_limit_ / 2ULL);
            if (old_length < req || shrink_oversized || cached_bytes_ > alloc_limit_) {
                slot = nil;
                if (!ensure_headroom(req)) return false;
                if (!ozaki_mtl_ensure_shared_buf(dev_, slot, req)) return false;
                cached_bytes_ = state_.workspace_bytes();
                if (cached_bytes_ > alloc_limit_) {
                    slot = nil;
                    cached_bytes_ = state_.workspace_bytes();
                    return false;
                }
            }
            record_active(&slot, req);
        } else if (!ozaki_mtl_ensure_shared_buf(dev_, slot, req)) {
            return false;
        }
        record_live_peak();
        requested += req;
        return true;
    }

private:
    struct ActiveSlot {
        id<MTLBuffer> __strong *slot;
        size_t req;
    };

    bool is_active(const id<MTLBuffer> __strong *slot) const {
        for (const auto &entry : active_) {
            if (entry.slot == slot) return true;
        }
        return false;
    }

    void record_active(id<MTLBuffer> __strong *slot, size_t req) {
        for (auto &entry : active_) {
            if (entry.slot == slot) {
                entry.req = req;
                return;
            }
        }
        active_.push_back({slot, req});
    }

    void evict_inactive_buffers() {
        state_.visit_workspace_buffers([&](id<MTLBuffer> __strong &buffer) {
            if (buffer && !is_active(&buffer)) {
                buffer = nil;
            }
        });
    }

    bool ensure_headroom(uint64_t need_bytes) {
        if (limit_ == UINT64_MAX) return true;
        cached_bytes_ = state_.workspace_bytes();
        if (cached_bytes_ <= alloc_limit_ && need_bytes <= alloc_limit_ - cached_bytes_) {
            return true;
        }
        evict_inactive_buffers();
        cached_bytes_ = state_.workspace_bytes();
        if (cached_bytes_ <= alloc_limit_ && need_bytes <= alloc_limit_ - cached_bytes_) {
            return true;
        }
        ozaki_metal_scaling_trim(state_.scaling);
        cached_bytes_ = state_.workspace_bytes();
        if (cached_bytes_ <= alloc_limit_ && need_bytes <= alloc_limit_ - cached_bytes_) {
            return true;
        }
        if (!want_counters_ && state_.counter_buf) {
            state_.counter_buf = nil;
            state_.counter_cap = 0;
            state_.profile_counters_checked = false;
            cached_bytes_ = state_.workspace_bytes();
            if (cached_bytes_ <= alloc_limit_ && need_bytes <= alloc_limit_ - cached_bytes_) {
                return true;
            }
        }
        if (!data_committed_) {
            for (auto &entry : active_) {
                if (cached_bytes_ <= alloc_limit_ && need_bytes <= alloc_limit_ - cached_bytes_) {
                    break;
                }
                id<MTLBuffer> __strong &buf = *entry.slot;
                if (!buf || buf.length <= entry.req) continue;
                buf = nil;
                if (!ozaki_mtl_ensure_shared_buf(dev_, buf, entry.req)) {
                    cached_bytes_ = state_.workspace_bytes();
                    return false;
                }
                cached_bytes_ = state_.workspace_bytes();
            }
        }
        cached_bytes_ = state_.workspace_bytes();
        return (cached_bytes_ <= alloc_limit_ && need_bytes <= alloc_limit_ - cached_bytes_);
    }

    SmirnovMetalState &state_;
    id<MTLDevice> dev_;
    uint64_t limit_;
    uint64_t alloc_limit_ = UINT64_MAX;
    uint64_t idle_plane_limit_;
    uint64_t cached_bytes_ = 0;
    uint64_t peak_live_bytes_ = 0;
    bool want_counters_ = false;
    bool data_committed_ = false;
    std::vector<ActiveSlot> active_;
};

static std::mutex g_states_mutex;
/* Key the compiled pipelines by the requested and actual Winograd tiles.
 * An environment override can choose a different Winograd tile for the same context. */
using SmirnovStateKey = std::tuple<uintptr_t, int, int, int, int, int, int, std::string>;
static std::map<SmirnovStateKey, std::shared_ptr<SmirnovMetalState>> g_states;

static void resolve_wino_tile(const ozaki_metal_zgemm_runtime_t &rt,
                              int &out_tm, int &out_tn, int &out_sg) {
    out_tm = std::max(rt.tile_m, 32);
    out_tn = std::max(rt.tile_n, 32);
    out_sg = std::max(rt.tile_sg, 1);
    if (!rt.supports_apple10) return;
    const char *env = getenv("OZAKI_WINO_TILE");
    if (!env || env[0] == '\0') return;
    if (strcmp(env, "64x64") == 0) {
        out_tm = 64; out_tn = 64; out_sg = 2;
    } else if (strcmp(env, "128x64") == 0) {
        out_tm = 128; out_tn = 64; out_sg = 4;
    } else if (strcmp(env, "64x128") == 0) {
        out_tm = 64; out_tn = 128; out_sg = 4;
    }
}

static FastMMPlan build_runtime_fastmm_plan(
    ozaki_fastmm_algo_t algo, int M, int N, int K, int s_odd,
    const ozaki_metal_zgemm_runtime_t &rt, int wtm, int wtn,
    int safe_k_block, bool is_zgemm_2m,
    uint64_t rec_ws, uint64_t max_buf_bytes, bool slice_commands)
{
    const uint64_t max_buf = (max_buf_bytes > 0ULL)
        ? max_buf_bytes
        : (rt.dev ? (uint64_t)rt.dev.maxBufferLength : (32ULL << 30));
    const ozaki_fastmm_algo_t resolved = resolve_fastmm_algo(
        algo, M, N, K, s_odd, rt.supports_apple10, is_zgemm_2m,
        safe_k_block, rec_ws, max_buf);
    return build_fastmm_plan(resolved, M, N, K, s_odd, rt.tile_m, rt.tile_n, wtm, wtn,
                             safe_k_block, rt.supports_apple10, is_zgemm_2m,
                             rec_ws, max_buf, slice_commands);
}

static std::shared_ptr<SmirnovMetalState> get_or_create_state(
    const ozaki_metal_ctx_t *ctx, ozaki_metal_zgemm_runtime_t &rt) {
    if (ozaki_metal_get_zgemm_runtime(ctx, &rt) != 0 || !rt.dev || !rt.queue) {
        return nullptr;
    }
    int wtm, wtn, wsg;
    resolve_wino_tile(rt, wtm, wtn, wsg);
    const SmirnovStateKey key = {
        reinterpret_cast<uintptr_t>((__bridge void *)rt.dev),
        rt.tile_m, rt.tile_n, rt.tile_sg, wtm, wtn, wsg, rt.lib_dir
    };
    std::shared_ptr<SmirnovMetalState> state;
    {
        std::lock_guard<std::mutex> lock(g_states_mutex);
        auto it = g_states.find(key);
        if (it != g_states.end()) {
            state = it->second;
        } else {
            try {
                state = std::make_shared<SmirnovMetalState>();
                state->dev = rt.dev;
                g_states.emplace(key, state);
            } catch (const std::bad_alloc &) {
                return nullptr;
            }
        }
    }

    auto *st = state.get();
    std::lock_guard<std::mutex> lock(st->mutex);
    if (st->initialized) return state;

    @autoreleasepool {
        const std::string sdir = ozaki_mtl_find_shader_dir("ozaki_smirnov.metal", rt.lib_dir);
        if (sdir.empty()) {
            fprintf(stderr, "[ozaki_smirnov] Cannot locate ozaki_smirnov.metal\n");
            return nullptr;
        }
        st->shader_dir = sdir;

        std::string shared_hdr;
        if (!ozaki_mtl_read_file_str(sdir + "/../ozaki_metal_shared.h", shared_hdr)) {
            fprintf(stderr, "[ozaki_smirnov] Cannot read ozaki_metal_shared.h\n");
            return nullptr;
        }

        std::string sm_src, wn_src, enc_src, crt_src, scl_src;
        if (!ozaki_mtl_read_file_str(sdir + "/ozaki_smirnov.metal", sm_src) ||
            !ozaki_mtl_read_file_str(sdir + "/ozaki_winograd.metal", wn_src) ||
            !preprocess_shared_header(sdir, "ozaki_encode.metal", shared_hdr, enc_src) ||
            !preprocess_shared_header(sdir, "ozaki_crt.metal", shared_hdr, crt_src) ||
            !ozaki_mtl_read_file_str(sdir + "/ozaki_scaling.metal", scl_src)) {
            return nullptr;
        }

        st->wino_tile_m = wtm;
        st->wino_tile_n = wtn;
        st->wino_tile_sg = wsg;
        NSDictionary *wino_macros = @{
            @"OZAKI_TILE_SM": @(st->wino_tile_m),
            @"OZAKI_TILE_SN": @(st->wino_tile_n),
            @"OZAKI_TILE_NSG": @(st->wino_tile_sg),
        };

        std::string crt_fused_src = crt_src + "\n#define OZAKI_WINO_FUSED_CRT_REAL 1\n" + wn_src;

        id<MTLLibrary> lib_sm  = compile_metal_src(rt.dev, sm_src);
        id<MTLLibrary> lib_wn  = compile_metal_src(rt.dev, wn_src, wino_macros);
        id<MTLLibrary> lib_enc = compile_metal_src(rt.dev, enc_src);
        id<MTLLibrary> lib_crt = compile_metal_src(rt.dev, crt_fused_src);
        id<MTLLibrary> lib_scl = compile_metal_src(rt.dev, scl_src);
        if (!lib_sm || !lib_wn || !lib_enc || !lib_crt || !lib_scl) {
            return nullptr;
        }

        /* Skewed-plane FastMM GEMM & Winograd-7 PSOs */
        st->pso_fastmm_gemm_aligned     = make_pso(rt.dev, lib_wn, "fastmm_gemm_mod_u8_aligned");
        st->pso_fastmm_gemm_general     = make_pso(rt.dev, lib_wn, "fastmm_gemm_mod_u8_general");
        st->pso_wino_build_s4           = make_pso(rt.dev, lib_wn, "wino_build_s4_batched");
        st->pso_wino_build_t4           = make_pso(rt.dev, lib_wn, "wino_build_t4_batched");
        st->pso_wino_build_a7           = make_pso(rt.dev, lib_wn, "wino_build_a7_batched");
        st->pso_wino_build_b7           = make_pso(rt.dev, lib_wn, "wino_build_b7_batched");
        st->pso_wino_fused_enc_a7_real  = make_pso(rt.dev, lib_wn, "wino_fused_encode_a7_real");
        st->pso_wino_fused_enc_b7_real  = make_pso(rt.dev, lib_wn, "wino_fused_encode_b7_real");
        st->pso_wino_fused_enc_a7_z2m   = make_pso(rt.dev, lib_wn, "wino_fused_encode_a7_z2m");
        st->pso_wino_fused_enc_b7_z2m   = make_pso(rt.dev, lib_wn, "wino_fused_encode_b7_z2m");
        st->pso_wino_recombine_q7       = make_pso(rt.dev, lib_wn, "wino_recombine_q7");
        st->pso_wino_recombine_q7_vec4  = make_pso(rt.dev, lib_wn, "wino_recombine_q7_vec4");
        st->pso_wino_recombine_q7_vec8  = make_pso(rt.dev, lib_wn, "wino_recombine_q7_vec8");
        st->pso_wino_recombine_q7_acc      = make_pso(rt.dev, lib_wn, "wino_recombine_q7_acc");
        st->pso_wino_recombine_q7_vec4_acc = make_pso(rt.dev, lib_wn, "wino_recombine_q7_vec4_acc");
        st->pso_wino_recombine_q7_vec8_acc = make_pso(rt.dev, lib_wn, "wino_recombine_q7_vec8_acc");
        if (!st->pso_fastmm_gemm_aligned || !st->pso_fastmm_gemm_general ||
            !st->pso_wino_build_s4 || !st->pso_wino_build_t4 ||
            !st->pso_wino_build_a7 || !st->pso_wino_build_b7 ||
            !st->pso_wino_fused_enc_a7_real || !st->pso_wino_fused_enc_b7_real ||
            !st->pso_wino_fused_enc_a7_z2m || !st->pso_wino_fused_enc_b7_z2m ||
            !st->pso_wino_recombine_q7 || !st->pso_wino_recombine_q7_vec4 ||
            !st->pso_wino_recombine_q7_vec8 || !st->pso_wino_recombine_q7_acc ||
            !st->pso_wino_recombine_q7_vec4_acc || !st->pso_wino_recombine_q7_vec8_acc) {
            return nullptr;
        }

        const char *ws_names[4] = {"wino_build_s1", "wino_build_s2", "wino_build_s3", "wino_build_s4"};
        const char *wt_names[4] = {"wino_build_t1", "wino_build_t2", "wino_build_t3", "wino_build_t4"};
        for (int i = 0; i < 4; ++i) {
            st->pso_wino_build_s[i] = make_pso(rt.dev, lib_wn, ws_names[i]);
            st->pso_wino_build_t[i] = make_pso(rt.dev, lib_wn, wt_names[i]);
            if (!st->pso_wino_build_s[i] || !st->pso_wino_build_t[i]) return nullptr;
        }
        st->pso_wino_q0_store_tmp      = make_pso(rt.dev, lib_wn, "wino_gemm_q0_store_tmp");
        st->pso_wino_q1_add_c_aligned  = make_pso(rt.dev, lib_wn, "wino_gemm_q1_add_c_aligned");
        st->pso_wino_q1_add_c_general  = make_pso(rt.dev, lib_wn, "wino_gemm_q1_add_c_general");
        st->pso_wino_q56_acc_tmp       = make_pso(rt.dev, lib_wn, "wino_gemm_q56_acc_tmp");
        st->pso_wino_q2_add_c_aligned  = make_pso(rt.dev, lib_wn, "wino_gemm_q2_add_c_aligned");
        st->pso_wino_q2_add_c_general  = make_pso(rt.dev, lib_wn, "wino_gemm_q2_add_c_general");
        st->pso_wino_q3_sub_c_aligned  = make_pso(rt.dev, lib_wn, "wino_gemm_q3_sub_c_aligned");
        st->pso_wino_q3_sub_c_general  = make_pso(rt.dev, lib_wn, "wino_gemm_q3_sub_c_general");
        st->pso_wino_q4_dual_c_aligned = make_pso(rt.dev, lib_wn, "wino_gemm_q4_dual_c_aligned");
        st->pso_wino_q4_dual_c_general = make_pso(rt.dev, lib_wn, "wino_gemm_q4_dual_c_general");
        st->pso_wino_kblock_accum      = make_pso(rt.dev, lib_wn, "wino_gemm_kblock_accum");
        st->pso_wino_kblock_epilogue   = make_pso(rt.dev, lib_wn, "wino_gemm_kblock_epilogue");
        if (!st->pso_wino_q0_store_tmp || !st->pso_wino_q1_add_c_aligned ||
            !st->pso_wino_q1_add_c_general || !st->pso_wino_q56_acc_tmp ||
            !st->pso_wino_q2_add_c_aligned || !st->pso_wino_q2_add_c_general ||
            !st->pso_wino_q3_sub_c_aligned || !st->pso_wino_q3_sub_c_general ||
            !st->pso_wino_q4_dual_c_aligned || !st->pso_wino_q4_dual_c_general ||
            !st->pso_wino_kblock_accum || !st->pso_wino_kblock_epilogue) {
            return nullptr;
        }

        /* Smirnov & Fused 2-Level Smirnov (x) Winograd PSOs */
        char kname[64];
        for (int g = 0; g < 5; ++g) {
            snprintf(kname, sizeof(kname), "smirnov_build_u_g%d", g);
            st->pso_build_u[g] = make_pso(rt.dev, lib_sm, kname);
            snprintf(kname, sizeof(kname), "smirnov_build_v_g%d", g);
            st->pso_build_v[g] = make_pso(rt.dev, lib_sm, kname);
            snprintf(kname, sizeof(kname), "smirnov_accum_w_g%d", g);
            st->pso_accum_w[g] = make_pso(rt.dev, lib_sm, kname);
            snprintf(kname, sizeof(kname), "smirnov_accum_w_vec4_g%d", g);
            st->pso_accum_w_vec4[g] = make_pso(rt.dev, lib_sm, kname);
            snprintf(kname, sizeof(kname), "smirnov_accum_w_vec8_g%d", g);
            st->pso_accum_w_vec8[g] = make_pso(rt.dev, lib_sm, kname);
            snprintf(kname, sizeof(kname), "smirnov_accum_w_pair_g%d", g);
            st->pso_accum_w_pair[g] = make_pso(rt.dev, lib_sm, kname);
            snprintf(kname, sizeof(kname), "smirnov_accum_w_pair_vec4_g%d", g);
            st->pso_accum_w_pair_vec4[g] = make_pso(rt.dev, lib_sm, kname);
            snprintf(kname, sizeof(kname), "smirnov_accum_w_pair_vec8_g%d", g);
            st->pso_accum_w_pair_vec8[g] = make_pso(rt.dev, lib_sm, kname);
            snprintf(kname, sizeof(kname), "smir_wino_build_u7_g%d", g);
            st->pso_sw_build_u7[g] = make_pso(rt.dev, lib_sm, kname);
            snprintf(kname, sizeof(kname), "smir_wino_build_v7_g%d", g);
            st->pso_sw_build_v7[g] = make_pso(rt.dev, lib_sm, kname);
            snprintf(kname, sizeof(kname), "smir_wino_accum_w_g%d", g);
            st->pso_sw_accum_w[g] = make_pso(rt.dev, lib_sm, kname);
            snprintf(kname, sizeof(kname), "smir_wino_accum_w_vec4_g%d", g);
            st->pso_sw_accum_w_vec4[g] = make_pso(rt.dev, lib_sm, kname);
            snprintf(kname, sizeof(kname), "smir_wino_accum_w_pair_g%d", g);
            st->pso_sw_accum_w_pair[g] = make_pso(rt.dev, lib_sm, kname);
            snprintf(kname, sizeof(kname), "smir_wino_accum_w_pair_vec4_g%d", g);
            st->pso_sw_accum_w_pair_vec4[g] = make_pso(rt.dev, lib_sm, kname);
            if (!st->pso_build_u[g] || !st->pso_build_v[g] ||
                !st->pso_accum_w[g] || !st->pso_accum_w_vec4[g] || !st->pso_accum_w_vec8[g] ||
                !st->pso_accum_w_pair[g] || !st->pso_accum_w_pair_vec4[g] || !st->pso_accum_w_pair_vec8[g] ||
                !st->pso_sw_build_u7[g] || !st->pso_sw_build_v7[g] ||
                !st->pso_sw_accum_w[g] || !st->pso_sw_accum_w_vec4[g] ||
                !st->pso_sw_accum_w_pair[g] || !st->pso_sw_accum_w_pair_vec4[g]) {
                return nullptr;
            }
        }
        for (int q = 0; q < 10; ++q) {
            snprintf(kname, sizeof(kname), "smirnov_build_u_q%d", q);
            st->pso_build_u_q[q] = make_pso(rt.dev, lib_sm, kname);
            snprintf(kname, sizeof(kname), "smirnov_build_v_q%d", q);
            st->pso_build_v_q[q] = make_pso(rt.dev, lib_sm, kname);
            snprintf(kname, sizeof(kname), "smir_wino_build_u7_q%d", q);
            st->pso_sw_build_u7_q[q] = make_pso(rt.dev, lib_sm, kname);
            snprintf(kname, sizeof(kname), "smir_wino_build_v7_q%d", q);
            st->pso_sw_build_v7_q[q] = make_pso(rt.dev, lib_sm, kname);
            if (!st->pso_build_u_q[q] || !st->pso_build_v_q[q] ||
                !st->pso_sw_build_u7_q[q] || !st->pso_sw_build_v7_q[q]) {
                return nullptr;
            }
        }
        for (int p = 0; p < 20; ++p) {
            snprintf(kname, sizeof(kname), "smirnov_build_u_p%d", p);
            st->pso_build_u_p[p] = make_pso(rt.dev, lib_sm, kname);
            snprintf(kname, sizeof(kname), "smirnov_build_v_p%d", p);
            st->pso_build_v_p[p] = make_pso(rt.dev, lib_sm, kname);
            if (!st->pso_build_u_p[p] || !st->pso_build_v_p[p]) return nullptr;
        }
        st->pso_build_u_all40               = make_pso(rt.dev, lib_sm, "smirnov_build_u_all40");
        st->pso_build_v_all40               = make_pso(rt.dev, lib_sm, "smirnov_build_v_all40");
        st->pso_reconstruct_w_all40_b40     = make_pso(rt.dev, lib_sm, "smirnov_reconstruct_w_all40_b40");
        st->pso_reconstruct_w_all40_b40_vec4= make_pso(rt.dev, lib_sm, "smirnov_reconstruct_w_all40_b40_vec4");
        st->pso_reconstruct_w_all40_b8      = make_pso(rt.dev, lib_sm, "smirnov_reconstruct_w_all40_b8");
        st->pso_reconstruct_w_all40_b8_vec4 = make_pso(rt.dev, lib_sm, "smirnov_reconstruct_w_all40_b8_vec4");
        st->pso_reconstruct_w_all40_b4      = make_pso(rt.dev, lib_sm, "smirnov_reconstruct_w_all40_b4");
        st->pso_reconstruct_w_all40_b4_vec4 = make_pso(rt.dev, lib_sm, "smirnov_reconstruct_w_all40_b4_vec4");
        st->pso_reconstruct_w_all40_b2      = make_pso(rt.dev, lib_sm, "smirnov_reconstruct_w_all40_b2");
        st->pso_reconstruct_w_all40_b2_vec4 = make_pso(rt.dev, lib_sm, "smirnov_reconstruct_w_all40_b2_vec4");
        st->pso_sw_reconstruct_w_all280_b8      = make_pso(rt.dev, lib_sm, "smir_wino_reconstruct_w_all280_b8");
        st->pso_sw_reconstruct_w_all280_b8_vec4 = make_pso(rt.dev, lib_sm, "smir_wino_reconstruct_w_all280_b8_vec4");
        st->pso_sw_reconstruct_w_all280_b4      = make_pso(rt.dev, lib_sm, "smir_wino_reconstruct_w_all280_b4");
        st->pso_sw_reconstruct_w_all280_b4_vec4 = make_pso(rt.dev, lib_sm, "smir_wino_reconstruct_w_all280_b4_vec4");
        if (!st->pso_build_u_all40 || !st->pso_build_v_all40 ||
            !st->pso_reconstruct_w_all40_b40 || !st->pso_reconstruct_w_all40_b40_vec4 ||
            !st->pso_reconstruct_w_all40_b8 || !st->pso_reconstruct_w_all40_b8_vec4 ||
            !st->pso_reconstruct_w_all40_b4 || !st->pso_reconstruct_w_all40_b4_vec4 ||
            !st->pso_reconstruct_w_all40_b2 || !st->pso_reconstruct_w_all40_b2_vec4 ||
            !st->pso_sw_reconstruct_w_all280_b8 || !st->pso_sw_reconstruct_w_all280_b8_vec4 ||
            !st->pso_sw_reconstruct_w_all280_b4 || !st->pso_sw_reconstruct_w_all280_b4_vec4) {
            return nullptr;
        }

        st->pso_enc_direct_vec4    = make_pso(rt.dev, lib_enc, "encode_direct_strided_vec4_u2");
        st->pso_enc_direct         = make_pso(rt.dev, lib_enc, "encode_direct_strided_u2");
        st->pso_enc_trans_vec4_128 = make_pso(rt.dev, lib_enc, "encode_trans_strided_vec4_128_u2");
        st->pso_enc_trans_vec4     = make_pso(rt.dev, lib_enc, "encode_trans_strided_vec4_u2");
        st->pso_enc_trans          = make_pso(rt.dev, lib_enc, "encode_trans_strided_u2");
        st->pso_crt_epilogue       = make_pso(rt.dev, lib_crt, "crt_limb16_epilogue_u2");
        st->pso_crt_const_vec4_s14 = make_pso(rt.dev, lib_crt, "crt_limb16_const_vec4_s14_u2");
        st->pso_crt_const_vec4_s16 = make_pso(rt.dev, lib_crt, "crt_limb16_const_vec4_s16_u2");
        st->pso_crt_const_vec4_ep_s14 = make_pso(rt.dev, lib_crt, "crt_limb16_const_vec4_epilogue_s14_u2");
        st->pso_crt_const_vec4_ep_s16 = make_pso(rt.dev, lib_crt, "crt_limb16_const_vec4_epilogue_s16_u2");
        st->pso_wino_fused_q7_crt_s14     = make_pso(rt.dev, lib_crt, "wino_fused_q7_crt_const_s14_u2");
        st->pso_wino_fused_q7_crt_ep_s14  = make_pso(rt.dev, lib_crt, "wino_fused_q7_crt_const_ep_s14_u2");
        st->pso_wino_fused_q7_crt_s16     = make_pso(rt.dev, lib_crt, "wino_fused_q7_crt_const_s16_u2");
        st->pso_wino_fused_q7_crt_ep_s16  = make_pso(rt.dev, lib_crt, "wino_fused_q7_crt_const_ep_s16_u2");
        st->pso_wino_fused_q7_crt_general = make_pso(rt.dev, lib_crt, "wino_fused_q7_crt_general_u2");

        if (!st->pso_enc_direct || !st->pso_enc_trans || !st->pso_crt_epilogue ||
            !st->pso_wino_fused_q7_crt_s14 || !st->pso_wino_fused_q7_crt_ep_s14 ||
            !st->pso_wino_fused_q7_crt_s16 || !st->pso_wino_fused_q7_crt_ep_s16 ||
            !st->pso_wino_fused_q7_crt_general) {
            return nullptr;
        }

        st->scaling = ozaki_metal_scaling_create(rt.dev, lib_scl);

        st->initialized = true;
    }
    return state;
}

static void ensure_profile_counters(SmirnovMetalState *st, uint64_t ws_limit) {
    if (st->counter_buf) return;
    constexpr uint64_t kCounterBytes = 4096ULL * sizeof(MTLCounterResultTimestamp);
    if (ws_limit != UINT64_MAX) {
        const uint64_t live = st->workspace_bytes();
        if (live > ws_limit || kCounterBytes > ws_limit - live) {
            return;
        }
    }
    if (st->profile_counters_checked) return;
    st->profile_counters_checked = true;
    if (![st->dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return;
    for (id<MTLCounterSet> counter_set in st->dev.counterSets) {
        if (![counter_set.name isEqualToString:MTLCommonCounterSetTimestamp]) continue;
        MTLCounterSampleBufferDescriptor *desc = [[MTLCounterSampleBufferDescriptor alloc] init];
        desc.counterSet = counter_set;
        desc.storageMode = MTLStorageModeShared;
        desc.sampleCount = 4096;
        st->counter_buf = [st->dev newCounterSampleBufferWithDescriptor:desc error:nullptr];
        if (st->counter_buf) st->counter_cap = desc.sampleCount;
        return;
    }
}

static bool ensure_z2m_pipelines(SmirnovMetalState *st) {
    if (st->z2m_loaded) return true;
    @autoreleasepool {
        std::string z_src, wn_src;
        if (!ozaki_mtl_read_file_str(st->shader_dir + "/ozaki_zgemm.metal", z_src) ||
            !ozaki_mtl_read_file_str(st->shader_dir + "/ozaki_winograd.metal", wn_src)) {
            return false;
        }
        std::string z_fused_src = z_src + "\n#define OZAKI_WINO_FUSED_CRT_Z2M 1\n" + wn_src;
        id<MTLLibrary> lib_z = compile_metal_src(st->dev, z_fused_src);
        if (!lib_z) return false;
        st->pso_z2m_fused_256         = make_pso(st->dev, lib_z, "fused_scale_encode_z2m_u2");
        st->pso_z2m_fused_128         = make_pso(st->dev, lib_z, "fused_scale_encode_z2m_128_u2");
        st->pso_z2m_scale_only_256    = make_pso(st->dev, lib_z, "z2m_fast_scale_only_256_u2");
        st->pso_z2m_scale_only_128    = make_pso(st->dev, lib_z, "z2m_fast_scale_only_128_u2");
        st->pso_z2m_col_chunked       = make_pso(st->dev, lib_z, "z2m_fast_scale_col_chunked_u2");
        st->pso_z2m_col_reduce        = make_pso(st->dev, lib_z, "z2m_fast_scale_col_reduce_finalize_u2");
        st->pso_z2m_check_finite      = make_pso(st->dev, lib_z, "z2m_check_finite_strided_u2");
        st->pso_z2m_enc_direct        = make_pso(st->dev, lib_z, "encode_z2m_strided_u2");
        st->pso_z2m_enc_trans         = make_pso(st->dev, lib_z, "encode_z2m_trans_strided_u2");
        st->pso_z2m_enc_trans_guarded = make_pso(st->dev, lib_z, "encode_z2m_trans_strided_guarded_u2");
        st->pso_z2m_crt_epilogue      = make_pso(st->dev, lib_z, "crt_limb16_z2m_epilogue_unguarded_u2");
        st->pso_z2m_crt_fast_vec2_s15 = make_pso(st->dev, lib_z, "crt_limb16_z2m_fast_vec2_s15_u2");
        st->pso_z2m_crt_fast_vec2_s16 = make_pso(st->dev, lib_z, "crt_limb16_z2m_fast_vec2_s16_u2");
        st->pso_z2m_crt_fast_vec2_s18 = make_pso(st->dev, lib_z, "crt_limb16_z2m_fast_vec2_s18_u2");
        st->pso_wino_fused_z2m_q7_crt_s15      = make_pso(st->dev, lib_z, "wino_fused_z2m_q7_crt_fast_s15_u2");
        st->pso_wino_fused_z2m_q7_crt_s16      = make_pso(st->dev, lib_z, "wino_fused_z2m_q7_crt_fast_s16_u2");
        st->pso_wino_fused_z2m_q7_crt_s18      = make_pso(st->dev, lib_z, "wino_fused_z2m_q7_crt_fast_s18_u2");
        st->pso_wino_fused_z2m_q7_crt_epilogue = make_pso(st->dev, lib_z, "wino_fused_z2m_q7_crt_epilogue_u2");
        if (!st->pso_z2m_enc_direct || !st->pso_z2m_enc_trans || !st->pso_z2m_crt_epilogue ||
            !st->pso_wino_fused_z2m_q7_crt_s15 || !st->pso_wino_fused_z2m_q7_crt_s16 ||
            !st->pso_wino_fused_z2m_q7_crt_s18 || !st->pso_wino_fused_z2m_q7_crt_epilogue) {
            return false;
        }
        st->z2m_loaded = true;
    }
    return true;
}

static id<MTLComputeCommandEncoder> begin_timed_encoder(
    id<MTLCommandBuffer> cb,
    MTLDispatchType dispatch_type,
    SmirnovMetalState *st,
    SmirnovStageKind kind,
    bool collect_ts,
    NSUInteger &sample_idx,
    std::vector<StageSampleSpan> &spans)
{
    MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
    cpd.dispatchType = dispatch_type;
    if (collect_ts && st->counter_buf && sample_idx + 2 <= st->counter_cap) {
        cpd.sampleBufferAttachments[0].sampleBuffer = st->counter_buf;
        cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = sample_idx;
        cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = sample_idx + 1;
        spans.push_back({kind, sample_idx, sample_idx + 1});
        sample_idx += 2;
    }
    return [cb computeCommandEncoderWithDescriptor:cpd];
}

static void resolve_stage_timings(
    SmirnovMetalState *st,
    id<MTLCommandBuffer> cb,
    MTLTimestamp cpu0, MTLTimestamp gpu0,
    MTLTimestamp cpu1, MTLTimestamp gpu1,
    NSUInteger sample_idx,
    const std::vector<StageSampleSpan> &spans,
    ozaki_smirnov_info_t *info)
{
    if (!info || !st->counter_buf || sample_idx < 2 || spans.empty()) return;
    NSData *data = [st->counter_buf resolveCounterRange:NSMakeRange(0, sample_idx)];
    if (!data || data.length < sample_idx * sizeof(MTLCounterResultTimestamp)) return;

    const auto *ts = static_cast<const MTLCounterResultTimestamp *>(data.bytes);

    uint64_t stage_ticks[5] = {0, 0, 0, 0, 0};
    uint64_t total_valid_ticks = 0;
    for (const auto &sp : spans) {
        const uint64_t t0 = ts[sp.start_idx].timestamp;
        const uint64_t t1 = ts[sp.end_idx].timestamp;
        if (t0 == MTLCounterErrorValue || t1 == MTLCounterErrorValue || t1 <= t0) continue;
        const uint64_t dt = t1 - t0;
        stage_ticks[(int)sp.kind] += dt;
        total_valid_ticks += dt;
    }
    if (total_valid_ticks == 0) return;

    const double cb_gpu_ms =
        (cb.GPUStartTime > 0.0 && cb.GPUEndTime > cb.GPUStartTime)
            ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0
            : 0.0;

    double tick_to_ms = 0.0;
    if (gpu1 > gpu0 && cpu1 > cpu0) {
        tick_to_ms = ((double)(cpu1 - cpu0) * 1e-6) / (double)(gpu1 - gpu0);
        if (cb_gpu_ms > 0.0) {
            const double sum_ms = (double)total_valid_ticks * tick_to_ms;
            if (sum_ms <= 0.0 || sum_ms > cb_gpu_ms * 1.5 || sum_ms < cb_gpu_ms * 0.25) {
                tick_to_ms = cb_gpu_ms / (double)total_valid_ticks;
            }
        }
    } else if (cb_gpu_ms > 0.0) {
        tick_to_ms = cb_gpu_ms / (double)total_valid_ticks;
    }

    info->encode_ms += (double)stage_ticks[kStageEncode] * tick_to_ms;
    info->uv_ms     += (double)stage_ticks[kStageUV]     * tick_to_ms;
    info->gemm_ms   += (double)stage_ticks[kStageGemm]   * tick_to_ms;
    info->accum_ms  += (double)stage_ticks[kStageAccum]  * tick_to_ms;
    info->crt_ms    += (double)stage_ticks[kStageCrt]    * tick_to_ms;
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
static thread_local unsigned fastmm_completed_command_buffers = 0;
static thread_local double fastmm_longest_command_buffer_ms = 0.0;
#endif

/* Preserve the encoder order while bounding each command buffer to one
 * GEMM group (or Winograd wave). Committed work is always drained before
 * advancing, so an early return cannot outlive caller-backed NoCopy storage. */
class FastMMCommands {
public:
    FastMMCommands(const ozaki_metal_zgemm_runtime_t &runtime, SmirnovMetalState *state,
                   id<MTLCommandBuffer> first, bool sliced, ozaki_smirnov_info_t *info)
        : runtime_(runtime), state_(state), cb_(first), sliced_(sliced), info_(info),
          collect_ts_(info && state->counter_buf) {
        if (collect_ts_) spans_.reserve(512);
#ifdef OZAKI_ENABLE_TEST_HOOKS
        fastmm_completed_command_buffers = 0;
        fastmm_longest_command_buffer_ms = 0.0;
#endif
    }

    bool sliced() const { return sliced_; }

    bool near_counter_limit() const {
        return collect_ts_ && state_->counter_buf &&
               (sample_idx_ + 256u >= state_->counter_cap);
    }

    id<MTLComputeCommandEncoder> begin(MTLDispatchType dispatch_type, SmirnovStageKind kind) {
        if (sliced_ && has_gemm_ && (kind == kStageGemm || kind == kStageCrt)) {
            if (!submit()) return nil;
            cb_ = [runtime_.queue commandBuffer];
            if (!cb_) return nil;
        }
        if (!cb_) {
            cb_ = [runtime_.queue commandBuffer];
            if (!cb_) return nil;
        }
        if (kind == kStageGemm) has_gemm_ = true;
        return begin_timed_encoder(cb_, dispatch_type, state_, kind, collect_ts_, sample_idx_, spans_);
    }

    bool flush() {
        if (!cb_) return true;
        const bool ok = submit();
        cb_ = nil;
        return ok;
    }

    bool submit() {
        if (!cb_) return true;
        MTLTimestamp cpu0 = 0, gpu0 = 0, cpu1 = 0, gpu1 = 0;
        if (collect_ts_) [runtime_.dev sampleTimestamps:&cpu0 gpuTimestamp:&gpu0];
        [cb_ commit];
        [cb_ waitUntilCompleted];
        if (collect_ts_) [runtime_.dev sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
        if (cb_.status != MTLCommandBufferStatusCompleted) return false;
#ifdef OZAKI_ENABLE_TEST_HOOKS
        ++fastmm_completed_command_buffers;
        const double gpu_start = cb_.GPUStartTime;
        const double gpu_end = cb_.GPUEndTime;
        if (gpu_start > 0.0 && gpu_end > gpu_start) {
            fastmm_longest_command_buffer_ms = std::max(fastmm_longest_command_buffer_ms,
                                                       (gpu_end - gpu_start) * 1000.0);
        }
#endif
        resolve_stage_timings(state_, cb_, cpu0, gpu0, cpu1, gpu1, sample_idx_, spans_, info_);
        sample_idx_ = 0;
        spans_.clear();
        has_gemm_ = false;
        return true;
    }

private:
    const ozaki_metal_zgemm_runtime_t &runtime_;
    SmirnovMetalState *state_;
    id<MTLCommandBuffer> cb_;
    const bool sliced_;
    ozaki_smirnov_info_t *info_;
    const bool collect_ts_;
    bool has_gemm_ = false;
    NSUInteger sample_idx_ = 0;
    std::vector<StageSampleSpan> spans_;
};

static bool fastmm_slices_for_profile(ozaki_resource_profile_t profile, int M, int N, int K) {
    const int requested = ozaki_metal_panel_tiled_override();
    if (requested >= 0) return requested != 0;
    return profile != OZAKI_RESOURCE_PROFILE_PERFORMANCE && std::max({M, N, K}) >= 8192;
}

static bool encode_real_operand(
    const SmirnovMetalState *st,
    id<MTLComputeCommandEncoder> enc,
    int rows, int cols, int rows_pad, int cols_pad, int s, uint32_t std_tag,
    id<MTLBuffer> input, uint32_t vec_stride, uint32_t elem_stride,
    id<MTLBuffer> shifts, id<MTLBuffer> output, id<MTLBuffer> buf_moduli)
{
    const ozaki_mtl_encode_strided_params_t ep = {
        rows, cols, rows_pad, cols_pad, s, (int32_t)std_tag, vec_stride, elem_stride
    };
    const bool can_vec4 = ((cols_pad & 3) == 0);
    if (elem_stride == 1u) {
        if (can_vec4 && st->pso_enc_direct_vec4 &&
            st->pso_enc_direct_vec4.maxTotalThreadsPerThreadgroup >= 128) {
            const NSUInteger cols_c4 = (NSUInteger)(cols_pad >> 2);
            [enc setComputePipelineState:st->pso_enc_direct_vec4];
            [enc setBuffer:input offset:0 atIndex:0];
            [enc setBuffer:shifts offset:0 atIndex:1];
            [enc setBuffer:output offset:0 atIndex:2];
            [enc setBuffer:buf_moduli offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((cols_c4 + 31) / 32,
                                                  ((NSUInteger)rows_pad + 3) / 4, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            return true;
        }
        [enc setComputePipelineState:st->pso_enc_direct];
        [enc setBuffer:input offset:0 atIndex:0];
        [enc setBuffer:shifts offset:0 atIndex:1];
        [enc setBuffer:output offset:0 atIndex:2];
        [enc setBuffer:buf_moduli offset:0 atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)cols_pad + 15) / 16,
                                              ((NSUInteger)rows_pad + 15) / 16, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        return true;
    }
    if (can_vec4 && st->pso_enc_trans_vec4_128 &&
        st->pso_enc_trans_vec4_128.maxTotalThreadsPerThreadgroup >= 256) {
        [enc setComputePipelineState:st->pso_enc_trans_vec4_128];
        [enc setBuffer:input offset:0 atIndex:0];
        [enc setBuffer:shifts offset:0 atIndex:1];
        [enc setBuffer:output offset:0 atIndex:2];
        [enc setBuffer:buf_moduli offset:0 atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)cols_pad + 127) / 128,
                                              ((NSUInteger)rows_pad + 15) / 16, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        return true;
    }
    if (can_vec4 && st->pso_enc_trans_vec4 &&
        st->pso_enc_trans_vec4.maxTotalThreadsPerThreadgroup >= 256) {
        [enc setComputePipelineState:st->pso_enc_trans_vec4];
        [enc setBuffer:input offset:0 atIndex:0];
        [enc setBuffer:shifts offset:0 atIndex:1];
        [enc setBuffer:output offset:0 atIndex:2];
        [enc setBuffer:buf_moduli offset:0 atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)cols_pad + 63) / 64,
                                              ((NSUInteger)rows_pad + 15) / 16, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        return true;
    }
    [enc setComputePipelineState:st->pso_enc_trans];
    [enc setBuffer:input offset:0 atIndex:0];
    [enc setBuffer:shifts offset:0 atIndex:1];
    [enc setBuffer:output offset:0 atIndex:2];
    [enc setBuffer:buf_moduli offset:0 atIndex:3];
    [enc setBytes:&ep length:sizeof(ep) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)cols_pad + 15) / 16,
                                          ((NSUInteger)rows_pad + 15) / 16, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    return true;
}

/* ============================================================================
 * Helper: Skewed-Plane 63.53 TOPS FastMM NAX INT8 GEMM (shared by all 3 engines)
 * ============================================================================ */
static void dispatch_fastmm_gemm(
    const SmirnovMetalState *st,
    id<MTLComputeCommandEncoder> enc,
    int M, int N, int K_pad, int batch_z,
    uint64_t a_plane_stride, uint64_t b_plane_stride, uint64_t c_plane_stride,
    int swizzle, int safe_k_block, bool is_concurrent,
    id<MTLBuffer> buf_a, size_t a_byte_off,
    id<MTLBuffer> buf_b, size_t b_byte_off,
    id<MTLBuffer> buf_c, size_t c_byte_off,
    id<MTLBuffer> buf_moduli_rep, size_t mod_rep_byte_off)
{
    const NSUInteger tg_m = (NSUInteger)(M / st->wino_tile_m);
    const NSUInteger tg_n = (NSUInteger)(N / st->wino_tile_n);
    const MTLSize tg_threads = MTLSizeMake(32u * (NSUInteger)st->wino_tile_sg, 1, 1);

    if (K_pad <= safe_k_block) {
        ozaki_mtl_fastmm_gemm_params_t gp = {};
        gp.a_plane_stride = a_plane_stride;
        gp.b_plane_stride = b_plane_stride;
        gp.c_plane_stride = c_plane_stride;
        gp.M = M;
        gp.N = N;
        gp.K_pad = K_pad;
        gp.k_offset = 0;
        gp.k_len = K_pad;
        gp.accumulate_rem = 0;
        gp.swizzle_log2 = swizzle;
        [enc setComputePipelineState:st->pso_fastmm_gemm_aligned];
        [enc setBuffer:buf_a offset:a_byte_off atIndex:0];
        [enc setBuffer:buf_b offset:b_byte_off atIndex:1];
        [enc setBuffer:buf_c offset:c_byte_off atIndex:2];
        [enc setBuffer:buf_moduli_rep offset:mod_rep_byte_off atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(tg_n, tg_m, (NSUInteger)batch_z)
            threadsPerThreadgroup:tg_threads];
        return;
    }

    /* Multi-K-block fallback (Apple8/M2 when K_pad > safe_k_block) */
    [enc setComputePipelineState:st->pso_fastmm_gemm_general];
    [enc setBuffer:buf_a offset:a_byte_off atIndex:0];
    [enc setBuffer:buf_b offset:b_byte_off atIndex:1];
    [enc setBuffer:buf_c offset:c_byte_off atIndex:2];
    [enc setBuffer:buf_moduli_rep offset:mod_rep_byte_off atIndex:3];
    for (int k_off = 0; k_off < K_pad; k_off += safe_k_block) {
        ozaki_mtl_fastmm_gemm_params_t gp = {};
        gp.a_plane_stride = a_plane_stride;
        gp.b_plane_stride = b_plane_stride;
        gp.c_plane_stride = c_plane_stride;
        gp.M = M;
        gp.N = N;
        gp.K_pad = K_pad;
        gp.k_offset = k_off;
        gp.k_len = std::min(safe_k_block, K_pad - k_off);
        gp.accumulate_rem = (k_off > 0) ? 1 : 0;
        gp.swizzle_log2 = swizzle;
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(tg_n, tg_m, (NSUInteger)batch_z)
            threadsPerThreadgroup:tg_threads];
        if (is_concurrent && k_off + gp.k_len < K_pad) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }
}

/* ============================================================================
 * Helpers: Winograd-7 Single-Expr Builder & Batched Fused-Epilogue GEMM
 * ============================================================================ */
static void dispatch_wino_build_single(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> src_buf,
    id<MTLBuffer> dst_buf, size_t dst_byte_off,
    uint64_t src_base_bytes,
    int rows, int k2, int src_row_stride, uint32_t m_val)
{
    const int k2_8 = k2 >> 3;
    ozaki_mtl_wino_build_params_t bp = {};
    bp.src_base8 = src_base_bytes >> 3;
    bp.rows = rows;
    bp.k2_8 = k2_8;
    bp.src_row_stride8 = src_row_stride >> 3;
    bp.m_val = m_val;
    const NSUInteger tg_x = pick_aux_tg_x(pso, (NSUInteger)k2_8);
    [enc setComputePipelineState:pso];
    [enc setBuffer:src_buf offset:0 atIndex:0];
    [enc setBuffer:dst_buf offset:dst_byte_off atIndex:1];
    [enc setBytes:&bp length:sizeof(bp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)k2_8 + tg_x - 1u) / tg_x,
                                          (NSUInteger)rows, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
}

static void dispatch_wino_gemm_batched(
    const SmirnovMetalState *st,
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso_single_k,
    int ep_mode,
    id<MTLBuffer> a_buf, uint64_t a_off, uint64_t a_slice_stride, int a_row_stride,
    id<MTLBuffer> b_buf, uint64_t b_off, uint64_t b_slice_stride, int b_row_stride,
    id<MTLBuffer> tmp_buf, uint64_t tmp_slice_stride,
    id<MTLBuffer> c_rem_buf, id<MTLBuffer> qacc_buf,
    id<MTLBuffer> buf_moduli,
    uint64_t c_plane_off,
    int M, int N, int m2, int n2, int k2,
    int c_row_off, int c_col_off,
    int swizzle, int slice_begin, int num_slices,
    int safe_k_block, bool is_concurrent)
{
    const NSUInteger tg_n = (NSUInteger)(n2 / st->wino_tile_n);
    const NSUInteger tg_m = (NSUInteger)(m2 / st->wino_tile_m);
    const MTLSize tg_threads = MTLSizeMake(32u * (NSUInteger)st->wino_tile_sg, 1, 1);

    ozaki_mtl_wino_gemm_params_t gp = {};
    gp.a_off = a_off;
    gp.b_off = b_off;
    gp.a_slice_stride = a_slice_stride;
    gp.b_slice_stride = b_slice_stride;
    gp.tmp_slice_stride = tmp_slice_stride;
    gp.c_plane_off = c_plane_off;
    gp.M = M;
    gp.N = N;
    gp.m2 = m2;
    gp.n2 = n2;
    gp.k2 = k2;
    gp.a_row_stride = a_row_stride;
    gp.b_row_stride = b_row_stride;
    gp.c_row_off = c_row_off;
    gp.c_col_off = c_col_off;
    gp.swizzle_log2 = swizzle;
    gp.slice_begin = slice_begin;
    gp.ep_mode = ep_mode;

    if (k2 <= safe_k_block) {
        gp.k_offset = 0;
        gp.k_len = k2;
        gp.accum_q_in = 0;
        [enc setComputePipelineState:pso_single_k];
        [enc setBuffer:a_buf offset:0 atIndex:0];
        [enc setBuffer:b_buf offset:0 atIndex:1];
        [enc setBuffer:tmp_buf offset:0 atIndex:2];
        [enc setBuffer:c_rem_buf offset:0 atIndex:3];
        [enc setBuffer:buf_moduli offset:0 atIndex:4];
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(tg_n, tg_m, (NSUInteger)num_slices)
            threadsPerThreadgroup:tg_threads];
        return;
    }

    /* Multi-K-block fallback (Apple8/M2 when k2 > safe_k_block) */
    for (int k_off = 0; k_off < k2; k_off += safe_k_block) {
        const int k_len = std::min(safe_k_block, k2 - k_off);
        const bool is_last = (k_off + k_len >= k2);
        gp.k_offset = k_off;
        gp.k_len = k_len;
        gp.accum_q_in = (k_off > 0) ? 1 : 0;
        if (!is_last) {
            [enc setComputePipelineState:st->pso_wino_kblock_accum];
            [enc setBuffer:a_buf offset:0 atIndex:0];
            [enc setBuffer:b_buf offset:0 atIndex:1];
            [enc setBuffer:qacc_buf offset:0 atIndex:2];
            [enc setBuffer:buf_moduli offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tg_n, tg_m, (NSUInteger)num_slices)
                threadsPerThreadgroup:tg_threads];
            if (is_concurrent) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        } else {
            [enc setComputePipelineState:st->pso_wino_kblock_epilogue];
            [enc setBuffer:a_buf offset:0 atIndex:0];
            [enc setBuffer:b_buf offset:0 atIndex:1];
            [enc setBuffer:tmp_buf offset:0 atIndex:2];
            [enc setBuffer:c_rem_buf offset:0 atIndex:3];
            [enc setBuffer:qacc_buf offset:0 atIndex:4];
            [enc setBuffer:buf_moduli offset:0 atIndex:5];
            [enc setBytes:&gp length:sizeof(gp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(tg_n, tg_m, (NSUInteger)num_slices)
                threadsPerThreadgroup:tg_threads];
        }
    }
}

/* ============================================================================
 * Engine 1A: Wave-2 Standalone Winograd-7 (Mode 1: A7/B7/Q7 Single 63.5 TOPS
 *            Dispatch; Mode 0: 1-Pass S4/T4 + Batched Zero-Q[7] Epilogue)
 * ============================================================================ */
static bool encode_winograd_fast_cb(
    SmirnovMetalState *st,
    const ozaki_metal_zgemm_runtime_t &rt,
    FastMMCommands &commands,
    int M, int N, const FastMMPlan &plan,
    int slice_begin, int num_slices,
    int safe_k_block,
    id<MTLBuffer> buf_a_mod,
    id<MTLBuffer> buf_b_mod,
    id<MTLBuffer> buf_c_rem,
    id<MTLBuffer> buf_moduli,
    id<MTLBuffer> buf_moduli_rep)
{
    if (num_slices <= 0) return true;
    const int m2 = plan.m2, n2 = plan.n2, k2 = plan.k2;
    const int a_row_stride = 2 * k2;
    const int b_row_stride = 2 * k2;
    const uint64_t a_plane_bytes = (uint64_t)(2 * m2) * (uint64_t)a_row_stride;
    const uint64_t b_plane_bytes = (uint64_t)(2 * n2) * (uint64_t)b_row_stride;
    const int swizzle = resolve_swizzle(rt.supports_apple10, m2, n2,
                                        st->wino_tile_m, st->wino_tile_n);
    const int num_waves = ceil_div_i(num_slices, plan.wave_slices);

    if (plan.wino_mode == 1) {
        const bool use_vec8 = ((N & 7) == 0 && (n2 & 7) == 0);
        const bool use_vec4 = ((N & 3) == 0);
        id<MTLComputePipelineState> pso_recomb = use_vec8
            ? st->pso_wino_recombine_q7_vec8
            : (use_vec4 ? st->pso_wino_recombine_q7_vec4 : st->pso_wino_recombine_q7);
        const int k2_8 = k2 >> 3;
        const int r_work_x = use_vec8 ? (n2 >> 3) : (n2 >> 2);
        const NSUInteger tg_a = pick_aux_tg_x(st->pso_wino_build_a7, (NSUInteger)k2_8);
        const NSUInteger tg_b = pick_aux_tg_x(st->pso_wino_build_b7, (NSUInteger)k2_8);
        const NSUInteger tg_r = pick_aux_tg_x(pso_recomb, (NSUInteger)r_work_x);

        auto encode_uv = [&](int w_idx, int bank) -> bool {
            const int w_off = w_idx * plan.wave_slices;
            const int sb = slice_begin + w_off;
            const int cs = std::min(plan.wave_slices, num_slices - w_off);
            /* Serial A7 then B7 inside kStageUV eliminates 22-stream DRAM bank clash */
            id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeSerial, kStageUV);
            if (!enc) return false;

            ozaki_mtl_wino_build_params_t bpa = {};
            bpa.src_base8 = ((uint64_t)sb * a_plane_bytes) >> 3;
            bpa.src_plane_stride8 = a_plane_bytes >> 3;
            bpa.dst_plane_stride8 = plan.u_plane_stride >> 3;
            bpa.rows = m2;
            bpa.k2_8 = k2_8;
            bpa.src_row_stride8 = a_row_stride >> 3;
            bpa.slice_begin = sb;
            bpa.num_slices = cs;

            [enc setComputePipelineState:st->pso_wino_build_a7];
            [enc setBuffer:buf_a_mod offset:0 atIndex:0];
            [enc setBuffer:st->buf_u[bank] offset:0 atIndex:1];
            [enc setBuffer:buf_moduli offset:0 atIndex:2];
            [enc setBytes:&bpa length:sizeof(bpa) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)k2_8 + tg_a - 1u) / tg_a,
                                                  (NSUInteger)m2, (NSUInteger)cs)
                threadsPerThreadgroup:MTLSizeMake(tg_a, 1, 1)];

            ozaki_mtl_wino_build_params_t bpb = {};
            bpb.src_base8 = ((uint64_t)sb * b_plane_bytes) >> 3;
            bpb.src_plane_stride8 = b_plane_bytes >> 3;
            bpb.dst_plane_stride8 = plan.v_plane_stride >> 3;
            bpb.rows = n2;
            bpb.k2_8 = k2_8;
            bpb.src_row_stride8 = b_row_stride >> 3;
            bpb.slice_begin = sb;
            bpb.num_slices = cs;

            [enc setComputePipelineState:st->pso_wino_build_b7];
            [enc setBuffer:buf_b_mod offset:0 atIndex:0];
            [enc setBuffer:st->buf_v[bank] offset:0 atIndex:1];
            [enc setBuffer:buf_moduli offset:0 atIndex:2];
            [enc setBytes:&bpb length:sizeof(bpb) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)k2_8 + tg_b - 1u) / tg_b,
                                                  (NSUInteger)n2, (NSUInteger)cs)
                threadsPerThreadgroup:MTLSizeMake(tg_b, 1, 1)];

            [enc endEncoding];
            return true;
        };

        auto encode_gm = [&](int w_idx, int bank) -> bool {
            const int w_off = w_idx * plan.wave_slices;
            const int sb = slice_begin + w_off;
            const int cs = std::min(plan.wave_slices, num_slices - w_off);
            const int p_bank = plan.wino_fused_crt ? 0 : bank;
            const size_t p_off = plan.wino_fused_crt
                ? (size_t)sb * 7u * (size_t)plan.p_plane_stride : 0u;
            id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeSerial, kStageGemm);
            if (!enc) return false;
            dispatch_fastmm_gemm(
                st, enc, m2, n2, k2, cs * 7,
                plan.u_plane_stride, plan.v_plane_stride, plan.p_plane_stride,
                swizzle, safe_k_block, false,
                st->buf_u[bank], 0, st->buf_v[bank], 0, st->buf_p[p_bank], p_off,
                buf_moduli_rep, (size_t)sb * 7u * sizeof(uint32_t));
            [enc endEncoding];
            return true;
        };

        auto encode_recomb = [&](int w_idx, int bank) -> bool {
            const int w_off = w_idx * plan.wave_slices;
            const int sb = slice_begin + w_off;
            const int cs = std::min(plan.wave_slices, num_slices - w_off);
            id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeSerial, kStageAccum);
            if (!enc) return false;
            ozaki_mtl_wino_recomb_params_t rp = {};
            rp.q_plane_stride4 = plan.p_plane_stride >> 2;
            rp.M = M;
            rp.N = N;
            rp.m2 = m2;
            rp.n2 = n2;
            rp.slice_begin = sb;
            rp.num_slices = cs;

            [enc setComputePipelineState:pso_recomb];
            [enc setBuffer:st->buf_p[bank] offset:0 atIndex:0];
            [enc setBuffer:buf_c_rem offset:0 atIndex:1];
            [enc setBuffer:buf_moduli offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)r_work_x + tg_r - 1u) / tg_r,
                                                  (NSUInteger)m2, (NSUInteger)cs)
                threadsPerThreadgroup:MTLSizeMake(tg_r, 1, 1)];
            [enc endEncoding];
            return true;
        };

        if (plan.wino_fused_crt) {
            if (plan.double_uv && num_waves > 1) {
                if (!encode_uv(0, 0)) return false;
                for (int w = 0; w < num_waves; ++w) {
                    const int cur = w & 1;
                    const int nxt = cur ^ 1;
                    if (!encode_gm(w, cur)) return false;
                    if (w + 1 < num_waves && !encode_uv(w + 1, nxt)) return false;
                }
            } else {
                for (int w = 0; w < num_waves; ++w) {
                    if (!encode_uv(w, 0) || !encode_gm(w, 0)) return false;
                }
            }
            return true;
        }

        if (plan.double_uv && plan.double_p && num_waves > 1) {
            /* 2-bank separate-serial ping-pong: Metal's per-buffer hazard tracker overlaps
             * UV(w+1) and RECOMB(w-1) behind GEMM(w) with zero concurrent barrier stalls! */
            if (!encode_uv(0, 0)) return false;
            for (int w = 0; w < num_waves; ++w) {
                const int cur = w & 1;
                const int nxt = cur ^ 1;
                if (!encode_gm(w, cur)) return false;
                if (w + 1 < num_waves) {
                    if (!encode_uv(w + 1, nxt)) return false;
                }
                if (w > 0) {
                    if (!encode_recomb(w - 1, nxt)) return false;
                }
            }
            if (!encode_recomb(num_waves - 1, (num_waves - 1) & 1)) return false;
        } else {
            for (int w = 0; w < num_waves; ++w) {
                if (!encode_uv(w, 0) || !encode_gm(w, 0) || !encode_recomb(w, 0)) return false;
            }
        }
        return true;
    }

    /* Mode 0: 1-pass fused S4 || T4 builders + batched tgid.z = cs zero-Q[7] fused-epilogue GEMMs */
    const bool c_aligned = (M == 2 * m2 && N == 2 * n2);
    id<MTLComputePipelineState> pso_q1 = c_aligned ? st->pso_wino_q1_add_c_aligned : st->pso_wino_q1_add_c_general;
    id<MTLComputePipelineState> pso_q2 = c_aligned ? st->pso_wino_q2_add_c_aligned : st->pso_wino_q2_add_c_general;
    id<MTLComputePipelineState> pso_q3 = c_aligned ? st->pso_wino_q3_sub_c_aligned : st->pso_wino_q3_sub_c_general;
    id<MTLComputePipelineState> pso_q4 = c_aligned ? st->pso_wino_q4_dual_c_aligned : st->pso_wino_q4_dual_c_general;
    const int k2_8 = k2 >> 3;
    const NSUInteger tg_s = pick_aux_tg_x(st->pso_wino_build_s4, (NSUInteger)k2_8);
    const NSUInteger tg_t = pick_aux_tg_x(st->pso_wino_build_t4, (NSUInteger)k2_8);

    for (int w = 0; w < num_waves; ++w) {
        const int w_off = w * plan.wave_slices;
        const int sb = slice_begin + w_off;
        const int cs = std::min(plan.wave_slices, num_slices - w_off);

        /* 1. Concurrent 1-pass fused S4 || T4 build */
        {
            id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeConcurrent, kStageUV);
            if (!enc) return false;

            ozaki_mtl_wino_build_params_t bpa = {};
            bpa.src_base8 = ((uint64_t)sb * a_plane_bytes) >> 3;
            bpa.src_plane_stride8 = a_plane_bytes >> 3;
            bpa.dst_plane_stride8 = plan.u_plane_stride >> 3;
            bpa.rows = m2;
            bpa.k2_8 = k2_8;
            bpa.src_row_stride8 = a_row_stride >> 3;
            bpa.slice_begin = sb;
            bpa.num_slices = cs;

            [enc setComputePipelineState:st->pso_wino_build_s4];
            [enc setBuffer:buf_a_mod offset:0 atIndex:0];
            [enc setBuffer:st->buf_u[0] offset:0 atIndex:1];
            [enc setBuffer:buf_moduli offset:0 atIndex:2];
            [enc setBytes:&bpa length:sizeof(bpa) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)k2_8 + tg_s - 1u) / tg_s,
                                                  (NSUInteger)m2, (NSUInteger)cs)
                threadsPerThreadgroup:MTLSizeMake(tg_s, 1, 1)];

            ozaki_mtl_wino_build_params_t bpb = {};
            bpb.src_base8 = ((uint64_t)sb * b_plane_bytes) >> 3;
            bpb.src_plane_stride8 = b_plane_bytes >> 3;
            bpb.dst_plane_stride8 = plan.v_plane_stride >> 3;
            bpb.rows = n2;
            bpb.k2_8 = k2_8;
            bpb.src_row_stride8 = b_row_stride >> 3;
            bpb.slice_begin = sb;
            bpb.num_slices = cs;

            [enc setComputePipelineState:st->pso_wino_build_t4];
            [enc setBuffer:buf_b_mod offset:0 atIndex:0];
            [enc setBuffer:st->buf_v[0] offset:0 atIndex:1];
            [enc setBuffer:buf_moduli offset:0 atIndex:2];
            [enc setBytes:&bpb length:sizeof(bpb) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)k2_8 + tg_t - 1u) / tg_t,
                                                  (NSUInteger)n2, (NSUInteger)cs)
                threadsPerThreadgroup:MTLSizeMake(tg_t, 1, 1)];

            [enc endEncoding];
        }

        /* 2. Batched tgid.z = cs zero-Q[7] fused-epilogue GEMMs */
        {
            id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeSerial, kStageGemm);
            if (!enc) return false;

            const uint64_t a_base = (uint64_t)sb * a_plane_bytes;
            const uint64_t b_base = (uint64_t)sb * b_plane_bytes;
            const uint64_t c_base = (uint64_t)sb * (uint64_t)M * (uint64_t)N;
            const uint64_t a11_off = a_base;
            const uint64_t a12_off = a_base + (uint64_t)k2;
            const uint64_t a22_off = a_base + (uint64_t)m2 * (uint64_t)a_row_stride + (uint64_t)k2;
            const uint64_t b11_off = b_base;
            const uint64_t b21_off = b_base + (uint64_t)k2;
            const uint64_t b22_off = b_base + (uint64_t)n2 * (uint64_t)b_row_stride + (uint64_t)k2;
            const uint64_t s_blk = (uint64_t)cs * plan.u_plane_stride;
            const uint64_t t_blk = (uint64_t)cs * plan.v_plane_stride;

            /* Q0 = A11*B11 -> T_tmp */
            dispatch_wino_gemm_batched(st, enc, st->pso_wino_q0_store_tmp, 0,
                                       buf_a_mod, a11_off, a_plane_bytes, a_row_stride,
                                       buf_b_mod, b11_off, b_plane_bytes, b_row_stride,
                                       st->buf_p[0], plan.p_plane_stride, buf_c_rem, st->buf_wino_qacc,
                                       buf_moduli, c_base, M, N, m2, n2, k2, 0, 0,
                                       swizzle, sb, cs, safe_k_block, false);
            /* Q1 = A12*B21 -> C11 */
            dispatch_wino_gemm_batched(st, enc, pso_q1, 1,
                                       buf_a_mod, a12_off, a_plane_bytes, a_row_stride,
                                       buf_b_mod, b21_off, b_plane_bytes, b_row_stride,
                                       st->buf_p[0], plan.p_plane_stride, buf_c_rem, st->buf_wino_qacc,
                                       buf_moduli, c_base, M, N, m2, n2, k2, 0, 0,
                                       swizzle, sb, cs, safe_k_block, false);
            /* Q5 = S2*T2 -> T_tmp += Q5 */
            dispatch_wino_gemm_batched(st, enc, st->pso_wino_q56_acc_tmp, 2,
                                       st->buf_u[0], 1ULL * s_blk, plan.u_plane_stride, k2,
                                       st->buf_v[0], 1ULL * t_blk, plan.v_plane_stride, k2,
                                       st->buf_p[0], plan.p_plane_stride, buf_c_rem, st->buf_wino_qacc,
                                       buf_moduli, c_base, M, N, m2, n2, k2, 0, 0,
                                       swizzle, sb, cs, safe_k_block, false);
            /* Q2 = S4*B22 -> C12 = T_tmp + Q2 */
            dispatch_wino_gemm_batched(st, enc, pso_q2, 1,
                                       st->buf_u[0], 3ULL * s_blk, plan.u_plane_stride, k2,
                                       buf_b_mod, b22_off, b_plane_bytes, b_row_stride,
                                       st->buf_p[0], plan.p_plane_stride, buf_c_rem, st->buf_wino_qacc,
                                       buf_moduli, c_base, M, N, m2, n2, k2, 0, n2,
                                       swizzle, sb, cs, safe_k_block, false);
            /* Q6 = S3*T3 -> T_tmp += Q6 */
            dispatch_wino_gemm_batched(st, enc, st->pso_wino_q56_acc_tmp, 2,
                                       st->buf_u[0], 2ULL * s_blk, plan.u_plane_stride, k2,
                                       st->buf_v[0], 2ULL * t_blk, plan.v_plane_stride, k2,
                                       st->buf_p[0], plan.p_plane_stride, buf_c_rem, st->buf_wino_qacc,
                                       buf_moduli, c_base, M, N, m2, n2, k2, 0, 0,
                                       swizzle, sb, cs, safe_k_block, false);
            /* Q3 = A22*T4 -> C21 = T_tmp - Q3 */
            dispatch_wino_gemm_batched(st, enc, pso_q3, 3,
                                       buf_a_mod, a22_off, a_plane_bytes, a_row_stride,
                                       st->buf_v[0], 3ULL * t_blk, plan.v_plane_stride, k2,
                                       st->buf_p[0], plan.p_plane_stride, buf_c_rem, st->buf_wino_qacc,
                                       buf_moduli, c_base, M, N, m2, n2, k2, m2, 0,
                                       swizzle, sb, cs, safe_k_block, false);
            /* Q4 = S1*T1 -> C12 += Q4, C22 = T_tmp + Q4 */
            dispatch_wino_gemm_batched(st, enc, pso_q4, 4,
                                       st->buf_u[0], 0ULL * s_blk, plan.u_plane_stride, k2,
                                       st->buf_v[0], 0ULL * t_blk, plan.v_plane_stride, k2,
                                       st->buf_p[0], plan.p_plane_stride, buf_c_rem, st->buf_wino_qacc,
                                       buf_moduli, c_base, M, N, m2, n2, k2, 0, n2,
                                       swizzle, sb, cs, safe_k_block, false);

            [enc endEncoding];
        }
    }
    return true;
}

/* Shared Fusion #2 Real Q7[eff_s * 7] -> CRT -> FP64 C (used by FUSED=1 & FUSED=2!) */
static bool encode_winograd_fused_crt_real_cb(
    SmirnovMetalState *st,
    FastMMCommands &commands,
    int M, int N, const FastMMPlan &plan, int eff_s,
    id<MTLBuffer> buf_C, id<MTLBuffer> buf_mu, id<MTLBuffer> buf_nu,
    const ozaki_moduli_table_t &table,
    const ozaki_alpha_decomp_t &alpha_dec, double beta, uint32_t c_row_stride)
{
    const int m2 = plan.m2, n2 = plan.n2;
    ozaki_mtl_crt_epilogue_t ep = {};
    ozaki_mtl_fill_crt_epilogue(alpha_dec, beta, c_row_stride, 1u, ep);
    ozaki_mtl_wino_fused_crt_params_t wp = {};
    wp.q_plane_stride = plan.p_plane_stride;
    wp.M = M; wp.N = N; wp.m2 = m2; wp.n2 = n2; wp.s = eff_s;

    id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeSerial, kStageCrt);
    if (!enc) return false;

    const bool fast_ok = (alpha_dec.kind == OZAKI_ALPHA_ONE && ep.beta_kind == 0);
    if (eff_s == 14 || eff_s == 16) {
        id<MTLComputePipelineState> pso = (eff_s == 16)
            ? (fast_ok ? st->pso_wino_fused_q7_crt_s16 : st->pso_wino_fused_q7_crt_ep_s16)
            : (fast_ok ? st->pso_wino_fused_q7_crt_s14 : st->pso_wino_fused_q7_crt_ep_s14);
        const NSUInteger tg_x = std::min<NSUInteger>(128u, pso.maxTotalThreadsPerThreadgroup);
        [enc setComputePipelineState:pso];
        [enc setBuffer:st->buf_p[0] offset:0 atIndex:0];
        [enc setBuffer:buf_mu offset:0 atIndex:1];
        [enc setBuffer:buf_nu offset:0 atIndex:2];
        [enc setBuffer:buf_C offset:0 atIndex:3];
        [enc setBytes:&wp length:sizeof(wp) atIndex:4];
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n2 + tg_x - 1u) / tg_x,
                                              (NSUInteger)m2, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
    } else {
        ozaki_mtl_crt_params_t cp = {};
        ozaki_mtl_fill_crt_params(&table, M, N, &cp);
        [enc setComputePipelineState:st->pso_wino_fused_q7_crt_general];
        [enc setBuffer:st->buf_p[0] offset:0 atIndex:0];
        [enc setBuffer:buf_mu offset:0 atIndex:1];
        [enc setBuffer:buf_nu offset:0 atIndex:2];
        [enc setBuffer:buf_C offset:0 atIndex:3];
        [enc setBytes:&cp length:sizeof(cp) atIndex:4];
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc setBytes:&wp length:sizeof(wp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n2 + 15u) / 16u,
                                              ((NSUInteger)m2 + 15u) / 16u, 4)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    [enc endEncoding];
    return true;
}

/* Shared Fusion #2 Z2M Q7[2*eff_s*7] -> Gaussian-CRT -> Complex FP64 C (used by FUSED=1 & FUSED=2!) */
static bool encode_winograd_fused_crt_z2m_cb(
    SmirnovMetalState *st,
    FastMMCommands &commands,
    int M, int N, const FastMMPlan &plan, int eff_s,
    id<MTLBuffer> buf_C, id<MTLBuffer> buf_mu, id<MTLBuffer> buf_nu,
    const ozaki_z2m_moduli_table_t &ztbl,
    const ozaki_alpha_decomp_t &ar_dec, const ozaki_alpha_decomp_t &ai_dec,
    ozaki_complex64_t beta, uint32_t c_row_stride)
{
    const int m2 = plan.m2, n2 = plan.n2;
    ozaki_mtl_z2m_epilogue_t ep = {};
    fill_z2m_epilogue(ar_dec, ai_dec, beta, c_row_stride, 1u, ep);
    ozaki_mtl_wino_fused_crt_params_t wp = {};
    wp.q_plane_stride = plan.p_plane_stride;
    wp.M = M; wp.N = N; wp.m2 = m2; wp.n2 = n2; wp.s = eff_s;

    id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeSerial, kStageCrt);
    if (!enc) return false;

    const bool fast_ok =
        (ar_dec.kind == OZAKI_ALPHA_ONE && ai_dec.kind == OZAKI_ALPHA_ZERO && ep.beta_kind == 0);
    id<MTLComputePipelineState> fast_pso = nil;
    if (fast_ok) {
        if (eff_s == 15) fast_pso = st->pso_wino_fused_z2m_q7_crt_s15;
        else if (eff_s == 16) fast_pso = st->pso_wino_fused_z2m_q7_crt_s16;
        else if (eff_s == 18) fast_pso = st->pso_wino_fused_z2m_q7_crt_s18;
    }
    if (fast_pso) {
        const NSUInteger tg_x = std::min<NSUInteger>(128u, fast_pso.maxTotalThreadsPerThreadgroup);
        [enc setComputePipelineState:fast_pso];
        [enc setBuffer:st->buf_p[0] offset:0 atIndex:0];
        [enc setBuffer:buf_mu offset:0 atIndex:1];
        [enc setBuffer:buf_nu offset:0 atIndex:2];
        [enc setBuffer:buf_C offset:0 atIndex:3];
        [enc setBytes:&wp length:sizeof(wp) atIndex:4];
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n2 + tg_x - 1u) / tg_x,
                                              (NSUInteger)m2, 2)
            threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
    } else {
        ozaki_mtl_z2m_crt_params_t cp = {};
        fill_z2m_crt_params(&ztbl, M, N, &cp);
        [enc setComputePipelineState:st->pso_wino_fused_z2m_q7_crt_epilogue];
        [enc setBuffer:st->buf_p[0] offset:0 atIndex:0];
        [enc setBuffer:buf_mu offset:0 atIndex:1];
        [enc setBuffer:buf_nu offset:0 atIndex:2];
        [enc setBuffer:buf_C offset:0 atIndex:3];
        [enc setBytes:&cp length:sizeof(cp) atIndex:4];
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc setBytes:&wp length:sizeof(wp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n2 + 15u) / 16u,
                                              ((NSUInteger)m2 + 15u) / 16u, 4)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    [enc endEncoding];
    return true;
}

/* ============================================================================
 * Engine 1A-Fused (Winograd Fusion #1 + #2):
 * Direct FP64 -> A7/B7 (Zero A_mod/B_mod) + Direct Q7 -> CRT -> C (Zero C_rem)!
 * ============================================================================ */
static bool encode_winograd_fused_real_cb(
    SmirnovMetalState *st,
    const ozaki_metal_zgemm_runtime_t &rt,
    FastMMCommands &commands,
    int M, int N, int K,
    uint32_t a_vec_stride, uint32_t b_elem_stride,
    const FastMMPlan &plan,
    int eff_s, int safe_k_block,
    id<MTLBuffer> buf_A, id<MTLBuffer> buf_B, id<MTLBuffer> buf_C,
    id<MTLBuffer> buf_mu, id<MTLBuffer> buf_nu,
    id<MTLBuffer> buf_c_rem,
    id<MTLBuffer> buf_moduli, id<MTLBuffer> buf_moduli_rep,
    const ozaki_moduli_table_t &table,
    const ozaki_alpha_decomp_t &alpha_dec, double beta, uint32_t c_row_stride,
    size_t a_byte_off = 0, size_t b_byte_off = 0,
    size_t mu_byte_off = 0, size_t nu_byte_off = 0,
    bool accum_c_rem = false)
{
    if (eff_s <= 0) return true;
    const int m2 = plan.m2, n2 = plan.n2, k2 = plan.k2;
    const int k2_4 = k2 >> 2;
    const int swizzle = resolve_swizzle(rt.supports_apple10, m2, n2,
                                        st->wino_tile_m, st->wino_tile_n);
    const int num_waves = ceil_div_i(eff_s, plan.wave_slices);
    const uint32_t std_tag = (eff_s == 14 || eff_s == 16) ? 1u : 0u;

    const bool use_vec8 = ((N & 7) == 0 && (n2 & 7) == 0);
    const bool use_vec4 = ((N & 3) == 0);
    id<MTLComputePipelineState> pso_recomb = accum_c_rem
        ? (use_vec8 ? st->pso_wino_recombine_q7_vec8_acc
                    : (use_vec4 ? st->pso_wino_recombine_q7_vec4_acc : st->pso_wino_recombine_q7_acc))
        : (use_vec8 ? st->pso_wino_recombine_q7_vec8
                    : (use_vec4 ? st->pso_wino_recombine_q7_vec4 : st->pso_wino_recombine_q7));
    const int r_work_x = use_vec8 ? (n2 >> 3) : (n2 >> 2);
    const NSUInteger tg_r = pick_aux_tg_x(pso_recomb, (NSUInteger)r_work_x);

    auto encode_uv = [&](int w_idx, int bank) -> bool {
        const int sb = w_idx * plan.wave_slices;
        const int cs = std::min(plan.wave_slices, eff_s - sb);
        id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeSerial, kStageUV);
        if (!enc) return false;

        ozaki_mtl_wino_fused_enc_params_t pa = {};
        pa.dst_plane_stride_vec = plan.u_plane_stride >> 2;
        pa.rows = M; pa.cols = K;
        pa.half_rows = m2; pa.half_cols = k2;
        pa.vec_stride = a_vec_stride; pa.elem_stride = 1u;
        pa.slice_begin = sb; pa.num_slices = cs;
        pa.std_mod_tag = std_tag;
        [enc setComputePipelineState:st->pso_wino_fused_enc_a7_real];
        [enc setBuffer:buf_A offset:a_byte_off atIndex:0];
        [enc setBuffer:buf_mu offset:mu_byte_off atIndex:1];
        [enc setBuffer:st->buf_u[bank] offset:0 atIndex:2];
        [enc setBuffer:buf_moduli offset:0 atIndex:3];
        [enc setBytes:&pa length:sizeof(pa) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)k2_4 + 31u) / 32u,
                                              ((NSUInteger)m2 + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        ozaki_mtl_wino_fused_enc_params_t pb = {};
        pb.dst_plane_stride_vec = plan.v_plane_stride >> 2;
        pb.rows = N; pb.cols = K;
        pb.half_rows = n2; pb.half_cols = k2;
        pb.vec_stride = 1u; pb.elem_stride = b_elem_stride;
        pb.slice_begin = sb; pb.num_slices = cs;
        pb.std_mod_tag = std_tag;
        [enc setComputePipelineState:st->pso_wino_fused_enc_b7_real];
        [enc setBuffer:buf_B offset:b_byte_off atIndex:0];
        [enc setBuffer:buf_nu offset:nu_byte_off atIndex:1];
        [enc setBuffer:st->buf_v[bank] offset:0 atIndex:2];
        [enc setBuffer:buf_moduli offset:0 atIndex:3];
        [enc setBytes:&pb length:sizeof(pb) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)k2_4 + 31u) / 32u,
                                              ((NSUInteger)n2 + 15u) / 16u, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 16, 1)];

        [enc endEncoding];
        return true;
    };

    auto encode_gm = [&](int w_idx, int uv_bank, int p_bank) -> bool {
        const int sb = w_idx * plan.wave_slices;
        const int cs = std::min(plan.wave_slices, eff_s - sb);
        const size_t p_off = plan.wino_fused_crt
            ? (size_t)sb * 7u * (size_t)plan.p_plane_stride : 0u;
        id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeSerial, kStageGemm);
        if (!enc) return false;
        dispatch_fastmm_gemm(
            st, enc, m2, n2, k2, cs * 7,
            plan.u_plane_stride, plan.v_plane_stride, plan.p_plane_stride,
            swizzle, safe_k_block, false,
            st->buf_u[uv_bank], 0, st->buf_v[uv_bank], 0,
            st->buf_p[p_bank], p_off,
            buf_moduli_rep, (size_t)sb * 7u * sizeof(uint32_t));
        [enc endEncoding];
        return true;
    };

    auto encode_recomb = [&](int w_idx, int p_bank) -> bool {
        const int sb = w_idx * plan.wave_slices;
        const int cs = std::min(plan.wave_slices, eff_s - sb);
        id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeSerial, kStageAccum);
        if (!enc) return false;
        ozaki_mtl_wino_recomb_params_t rp = {};
        rp.q_plane_stride4 = plan.p_plane_stride >> 2;
        rp.M = M; rp.N = N; rp.m2 = m2; rp.n2 = n2;
        rp.slice_begin = sb; rp.num_slices = cs;
        [enc setComputePipelineState:pso_recomb];
        [enc setBuffer:st->buf_p[p_bank] offset:0 atIndex:0];
        [enc setBuffer:buf_c_rem offset:0 atIndex:1];
        [enc setBuffer:buf_moduli offset:0 atIndex:2];
        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)r_work_x + tg_r - 1u) / tg_r,
                                              (NSUInteger)m2, (NSUInteger)cs)
            threadsPerThreadgroup:MTLSizeMake(tg_r, 1, 1)];
        [enc endEncoding];
        return true;
    };

    if (plan.wino_fused_crt) {
        if (plan.double_uv && num_waves > 1) {
            if (!encode_uv(0, 0)) return false;
            for (int w = 0; w < num_waves; ++w) {
                const int cur = w & 1;
                const int nxt = cur ^ 1;
                if (!encode_gm(w, cur, 0)) return false;
                if (w + 1 < num_waves) {
                    if (!encode_uv(w + 1, nxt)) return false;
                }
            }
        } else {
            for (int w = 0; w < num_waves; ++w) {
                if (!encode_uv(w, 0) || !encode_gm(w, 0, 0)) return false;
            }
        }
        return encode_winograd_fused_crt_real_cb(
            st, commands, M, N, plan, eff_s, buf_C, buf_mu, buf_nu,
            table, alpha_dec, beta, c_row_stride);
    }

    /* Fallback when Q7[all] exceeds RAM budget: Fusion #1 (FP64->A7/B7) + recombine_q7 */
    if (plan.double_uv && plan.double_p && num_waves > 1) {
        if (!encode_uv(0, 0)) return false;
        for (int w = 0; w < num_waves; ++w) {
            const int cur = w & 1;
            const int nxt = cur ^ 1;
            if (!encode_gm(w, cur, cur)) return false;
            if (w + 1 < num_waves && !encode_uv(w + 1, nxt)) return false;
            if (w > 0 && !encode_recomb(w - 1, nxt)) return false;
        }
        if (!encode_recomb(num_waves - 1, (num_waves - 1) & 1)) return false;
    } else {
        for (int w = 0; w < num_waves; ++w) {
            if (!encode_uv(w, 0) || !encode_gm(w, 0, 0) || !encode_recomb(w, 0)) return false;
        }
    }
    return true;
}

static bool encode_winograd_fused_z2m_cb(
    SmirnovMetalState *st,
    const ozaki_metal_zgemm_runtime_t &rt,
    FastMMCommands &commands,
    int M, int N, int K,
    uint32_t a_vec_stride, uint32_t b_elem_stride,
    const FastMMPlan &plan,
    int eff_s, int safe_k_block,
    id<MTLBuffer> buf_A, id<MTLBuffer> buf_B, id<MTLBuffer> buf_C,
    id<MTLBuffer> buf_mu, id<MTLBuffer> buf_nu,
    id<MTLBuffer> buf_c_rem,
    id<MTLBuffer> buf_moduli, id<MTLBuffer> buf_moduli_rep,
    id<MTLBuffer> buf_z2m_moduli,
    const ozaki_z2m_moduli_table_t &ztbl,
    const ozaki_alpha_decomp_t &ar_dec, const ozaki_alpha_decomp_t &ai_dec,
    ozaki_complex64_t beta, uint32_t c_row_stride,
    size_t a_byte_off = 0, size_t b_byte_off = 0,
    size_t mu_byte_off = 0, size_t nu_byte_off = 0,
    bool accum_c_rem = false)
{
    const int total_planes = 2 * eff_s;
    if (total_planes <= 0) return true;
    const int m2 = plan.m2, n2 = plan.n2, k2 = plan.k2;
    const int k2_4 = k2 >> 2;
    const int swizzle = resolve_swizzle(rt.supports_apple10, m2, n2,
                                        st->wino_tile_m, st->wino_tile_n);
    const int num_waves = ceil_div_i(total_planes, plan.wave_slices);

    const bool use_vec8 = ((N & 7) == 0 && (n2 & 7) == 0);
    const bool use_vec4 = ((N & 3) == 0);
    id<MTLComputePipelineState> pso_recomb = accum_c_rem
        ? (use_vec8 ? st->pso_wino_recombine_q7_vec8_acc
                    : (use_vec4 ? st->pso_wino_recombine_q7_vec4_acc : st->pso_wino_recombine_q7_acc))
        : (use_vec8 ? st->pso_wino_recombine_q7_vec8
                    : (use_vec4 ? st->pso_wino_recombine_q7_vec4 : st->pso_wino_recombine_q7));
    const int r_work_x = use_vec8 ? (n2 >> 3) : (n2 >> 2);
    const NSUInteger tg_r = pick_aux_tg_x(pso_recomb, (NSUInteger)r_work_x);

    auto encode_uv = [&](int w_idx, int bank) -> bool {
        const int sb = w_idx * plan.wave_slices;
        const int cs = std::min(plan.wave_slices, total_planes - sb);
        const int mod_b = sb >> 1;
        const int num_mod = cs >> 1;
        const uint32_t std_tag = (mod_b + num_mod <= 18) ? 1u : 0u;
        id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeSerial, kStageUV);
        if (!enc) return false;

        ozaki_mtl_wino_fused_enc_params_t pa = {};
        pa.dst_plane_stride_vec = plan.u_plane_stride >> 2; /* char4 128B full-line stride */
        pa.rows = M; pa.cols = K;
        pa.half_rows = m2; pa.half_cols = k2;
        pa.vec_stride = a_vec_stride; pa.elem_stride = 1u;
        pa.slice_begin = mod_b; pa.num_slices = num_mod;
        pa.std_mod_tag = std_tag;
        [enc setComputePipelineState:st->pso_wino_fused_enc_a7_z2m];
        [enc setBuffer:buf_A offset:a_byte_off atIndex:0];
        [enc setBuffer:buf_mu offset:mu_byte_off atIndex:1];
        [enc setBuffer:st->buf_u[bank] offset:0 atIndex:2];
        [enc setBuffer:buf_z2m_moduli offset:0 atIndex:3];
        [enc setBytes:&pa length:sizeof(pa) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)k2_4 + 31u) / 32u,
                                              ((NSUInteger)m2 + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

        ozaki_mtl_wino_fused_enc_params_t pb = {};
        pb.dst_plane_stride_vec = plan.v_plane_stride >> 2; /* char4 128B full-line stride */
        pb.rows = N; pb.cols = K;
        pb.half_rows = n2; pb.half_cols = k2;
        pb.vec_stride = 1u; pb.elem_stride = b_elem_stride;
        pb.slice_begin = mod_b; pb.num_slices = num_mod;
        pb.std_mod_tag = std_tag;
        [enc setComputePipelineState:st->pso_wino_fused_enc_b7_z2m];
        [enc setBuffer:buf_B offset:b_byte_off atIndex:0];
        [enc setBuffer:buf_nu offset:nu_byte_off atIndex:1];
        [enc setBuffer:st->buf_v[bank] offset:0 atIndex:2];
        [enc setBuffer:buf_z2m_moduli offset:0 atIndex:3];
        [enc setBytes:&pb length:sizeof(pb) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)k2_4 + 31u) / 32u,
                                              ((NSUInteger)n2 + 7u) / 8u, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 8, 1)];

        [enc endEncoding];
        return true;
    };

    auto encode_gm = [&](int w_idx, int uv_bank, int p_bank) -> bool {
        const int sb = w_idx * plan.wave_slices;
        const int cs = std::min(plan.wave_slices, total_planes - sb);
        const size_t p_off = plan.wino_fused_crt
            ? (size_t)sb * 7u * (size_t)plan.p_plane_stride : 0u;
        id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeSerial, kStageGemm);
        if (!enc) return false;
        dispatch_fastmm_gemm(
            st, enc, m2, n2, k2, cs * 7,
            plan.u_plane_stride, plan.v_plane_stride, plan.p_plane_stride,
            swizzle, safe_k_block, false,
            st->buf_u[uv_bank], 0, st->buf_v[uv_bank], 0,
            st->buf_p[p_bank], p_off,
            buf_moduli_rep, (size_t)sb * 7u * sizeof(uint32_t));
        [enc endEncoding];
        return true;
    };

    auto encode_recomb = [&](int w_idx, int p_bank) -> bool {
        const int sb = w_idx * plan.wave_slices;
        const int cs = std::min(plan.wave_slices, total_planes - sb);
        id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeSerial, kStageAccum);
        if (!enc) return false;
        ozaki_mtl_wino_recomb_params_t rp = {};
        rp.q_plane_stride4 = plan.p_plane_stride >> 2;
        rp.M = M; rp.N = N; rp.m2 = m2; rp.n2 = n2;
        rp.slice_begin = sb; rp.num_slices = cs;
        [enc setComputePipelineState:pso_recomb];
        [enc setBuffer:st->buf_p[p_bank] offset:0 atIndex:0];
        [enc setBuffer:buf_c_rem offset:0 atIndex:1];
        [enc setBuffer:buf_moduli offset:0 atIndex:2];
        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)r_work_x + tg_r - 1u) / tg_r,
                                              (NSUInteger)m2, (NSUInteger)cs)
            threadsPerThreadgroup:MTLSizeMake(tg_r, 1, 1)];
        [enc endEncoding];
        return true;
    };

    if (plan.wino_fused_crt) {
        if (plan.double_uv && num_waves > 1) {
            if (!encode_uv(0, 0)) return false;
            for (int w = 0; w < num_waves; ++w) {
                const int cur = w & 1;
                const int nxt = cur ^ 1;
                if (!encode_gm(w, cur, 0)) return false;
                if (w + 1 < num_waves) {
                    if (!encode_uv(w + 1, nxt)) return false;
                }
            }
        } else {
            for (int w = 0; w < num_waves; ++w) {
                if (!encode_uv(w, 0) || !encode_gm(w, 0, 0)) return false;
            }
        }
        return encode_winograd_fused_crt_z2m_cb(
            st, commands, M, N, plan, eff_s, buf_C, buf_mu, buf_nu,
            ztbl, ar_dec, ai_dec, beta, c_row_stride);
    }

    if (plan.double_uv && plan.double_p && num_waves > 1) {
        if (!encode_uv(0, 0)) return false;
        for (int w = 0; w < num_waves; ++w) {
            const int cur = w & 1;
            const int nxt = cur ^ 1;
            if (!encode_gm(w, cur, cur)) return false;
            if (w + 1 < num_waves && !encode_uv(w + 1, nxt)) return false;
            if (w > 0 && !encode_recomb(w - 1, nxt)) return false;
        }
        if (!encode_recomb(num_waves - 1, (num_waves - 1) & 1)) return false;
    } else {
        for (int w = 0; w < num_waves; ++w) {
            if (!encode_uv(w, 0) || !encode_gm(w, 0, 0) || !encode_recomb(w, 0)) return false;
        }
    }
    return true;
}

/* ============================================================================
 * Engine 1B: Ultra-Lean Single-Slice Winograd-7 (Slice 0 m_0=256 Aliasing!)
 * ============================================================================ */
static bool encode_winograd_slice0_cb(
    SmirnovMetalState *st,
    const ozaki_metal_zgemm_runtime_t &rt,
    FastMMCommands &commands,
    int M, int N, int m2, int n2, int k2,
    int a_row_stride, int b_row_stride,
    uint32_t m_val, int safe_k_block,
    id<MTLBuffer> buf_a_mod,
    id<MTLBuffer> buf_b_mod,
    id<MTLBuffer> buf_c_rem,
    id<MTLBuffer> buf_moduli,
    id<MTLBuffer> buf_s0, size_t s0_off,
    id<MTLBuffer> buf_s1, size_t s1_off,
    id<MTLBuffer> buf_t0, id<MTLBuffer> buf_t1,
    id<MTLBuffer> buf_tmp, id<MTLBuffer> buf_qacc,
    bool single_t_bank)
{
    const int swizzle = resolve_swizzle(rt.supports_apple10, m2, n2,
                                        st->wino_tile_m, st->wino_tile_n);
    const bool c_aligned = (M == 2 * m2 && N == 2 * n2);
    id<MTLComputePipelineState> pso_q1 = c_aligned ? st->pso_wino_q1_add_c_aligned : st->pso_wino_q1_add_c_general;
    id<MTLComputePipelineState> pso_q2 = c_aligned ? st->pso_wino_q2_add_c_aligned : st->pso_wino_q2_add_c_general;
    id<MTLComputePipelineState> pso_q3 = c_aligned ? st->pso_wino_q3_sub_c_aligned : st->pso_wino_q3_sub_c_general;
    id<MTLComputePipelineState> pso_q4 = c_aligned ? st->pso_wino_q4_dual_c_aligned : st->pso_wino_q4_dual_c_general;

    id<MTLBuffer> t1_buf = single_t_bank ? buf_t0 : buf_t1;
    const uint64_t a11_off = 0ULL;
    const uint64_t a12_off = (uint64_t)k2;
    const uint64_t a22_off = (uint64_t)m2 * (uint64_t)a_row_stride + (uint64_t)k2;
    const uint64_t b11_off = 0ULL;
    const uint64_t b21_off = (uint64_t)k2;
    const uint64_t b22_off = (uint64_t)n2 * (uint64_t)b_row_stride + (uint64_t)k2;

    auto do_uv = [&](auto &&fn) -> bool {
        id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageUV);
        if (!e) return false;
        fn(e);
        [e endEncoding];
        return true;
    };
    auto do_gemm = [&](auto &&fn) -> bool {
        id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageGemm);
        if (!e) return false;
        fn(e);
        [e endEncoding];
        return true;
    };

    if (!do_gemm([&](id<MTLComputeCommandEncoder> e) {
            dispatch_wino_gemm_batched(st, e, st->pso_wino_q0_store_tmp, 0,
                                       buf_a_mod, a11_off, 0, a_row_stride,
                                       buf_b_mod, b11_off, 0, b_row_stride,
                                       buf_tmp, 0, buf_c_rem, buf_qacc, buf_moduli, 0,
                                       M, N, m2, n2, k2, 0, 0, swizzle, 0, 1, safe_k_block, false);
            dispatch_wino_gemm_batched(st, e, pso_q1, 1,
                                       buf_a_mod, a12_off, 0, a_row_stride,
                                       buf_b_mod, b21_off, 0, b_row_stride,
                                       buf_tmp, 0, buf_c_rem, buf_qacc, buf_moduli, 0,
                                       M, N, m2, n2, k2, 0, 0, swizzle, 0, 1, safe_k_block, false);
        })) return false;
    if (!do_uv([&](id<MTLComputeCommandEncoder> e) {
            dispatch_wino_build_single(e, st->pso_wino_build_s[1], buf_a_mod, buf_s0, s0_off, 0, m2, k2, a_row_stride, m_val);
            dispatch_wino_build_single(e, st->pso_wino_build_t[1], buf_b_mod, buf_t0, 0, 0, n2, k2, b_row_stride, m_val);
            dispatch_wino_build_single(e, st->pso_wino_build_s[3], buf_a_mod, buf_s1, s1_off, 0, m2, k2, a_row_stride, m_val);
        })) return false;
    if (!do_gemm([&](id<MTLComputeCommandEncoder> e) {
            dispatch_wino_gemm_batched(st, e, st->pso_wino_q56_acc_tmp, 2,
                                       buf_s0, s0_off, 0, k2, buf_t0, 0, 0, k2,
                                       buf_tmp, 0, buf_c_rem, buf_qacc, buf_moduli, 0,
                                       M, N, m2, n2, k2, 0, 0, swizzle, 0, 1, safe_k_block, false);
            dispatch_wino_gemm_batched(st, e, pso_q2, 1,
                                       buf_s1, s1_off, 0, k2, buf_b_mod, b22_off, 0, b_row_stride,
                                       buf_tmp, 0, buf_c_rem, buf_qacc, buf_moduli, 0,
                                       M, N, m2, n2, k2, 0, n2, swizzle, 0, 1, safe_k_block, false);
        })) return false;
    if (!do_uv([&](id<MTLComputeCommandEncoder> e) {
            dispatch_wino_build_single(e, st->pso_wino_build_s[2], buf_a_mod, buf_s0, s0_off, 0, m2, k2, a_row_stride, m_val);
            dispatch_wino_build_single(e, st->pso_wino_build_t[2], buf_b_mod, buf_t0, 0, 0, n2, k2, b_row_stride, m_val);
            dispatch_wino_build_single(e, st->pso_wino_build_s[0], buf_a_mod, buf_s1, s1_off, 0, m2, k2, a_row_stride, m_val);
        })) return false;
    if (!do_gemm([&](id<MTLComputeCommandEncoder> e) {
            dispatch_wino_gemm_batched(st, e, st->pso_wino_q56_acc_tmp, 2,
                                       buf_s0, s0_off, 0, k2, buf_t0, 0, 0, k2,
                                       buf_tmp, 0, buf_c_rem, buf_qacc, buf_moduli, 0,
                                       M, N, m2, n2, k2, 0, 0, swizzle, 0, 1, safe_k_block, false);
        })) return false;
    if (!do_uv([&](id<MTLComputeCommandEncoder> e) {
            dispatch_wino_build_single(e, st->pso_wino_build_t[3], buf_b_mod, t1_buf, 0, 0, n2, k2, b_row_stride, m_val);
        })) return false;
    if (!do_gemm([&](id<MTLComputeCommandEncoder> e) {
            dispatch_wino_gemm_batched(st, e, pso_q3, 3,
                                       buf_a_mod, a22_off, 0, a_row_stride, t1_buf, 0, 0, k2,
                                       buf_tmp, 0, buf_c_rem, buf_qacc, buf_moduli, 0,
                                       M, N, m2, n2, k2, m2, 0, swizzle, 0, 1, safe_k_block, false);
        })) return false;
    if (!do_uv([&](id<MTLComputeCommandEncoder> e) {
            dispatch_wino_build_single(e, st->pso_wino_build_t[0], buf_b_mod, buf_t0, 0, 0, n2, k2, b_row_stride, m_val);
        })) return false;
    if (!do_gemm([&](id<MTLComputeCommandEncoder> e) {
            dispatch_wino_gemm_batched(st, e, pso_q4, 4,
                                       buf_s1, s1_off, 0, k2, buf_t0, 0, 0, k2,
                                       buf_tmp, 0, buf_c_rem, buf_qacc, buf_moduli, 0,
                                       M, N, m2, n2, k2, 0, n2, swizzle, 0, 1, safe_k_block, false);
        })) return false;
    return true;
}

/* ============================================================================
 * Helpers for 1-Level Smirnov UV dispatches
 * ============================================================================ */
static void dispatch_smirnov_uv(
    const SmirnovMetalState *st,
    id<MTLComputeCommandEncoder> enc,
    int B, int g,
    id<MTLBuffer> buf_a, id<MTLBuffer> buf_b,
    id<MTLBuffer> buf_u, id<MTLBuffer> buf_v,
    id<MTLBuffer> buf_moduli,
    const ozaki_mtl_smirnov_params_t &sp_a,
    const ozaki_mtl_smirnov_params_t &sp_b)
{
    const NSUInteger kb8 = (NSUInteger)(sp_a.kb >> 3);
    id<MTLComputePipelineState> pso_u = (B == 40) ? st->pso_build_u_all40 :
                                        (B == 8)  ? st->pso_build_u[g] :
                                        (B == 4)  ? st->pso_build_u_q[g] : st->pso_build_u_p[g];
    id<MTLComputePipelineState> pso_v = (B == 40) ? st->pso_build_v_all40 :
                                        (B == 8)  ? st->pso_build_v[g] :
                                        (B == 4)  ? st->pso_build_v_q[g] : st->pso_build_v_p[g];
    const NSUInteger tg_u = pick_aux_tg_x(pso_u, kb8);
    const NSUInteger tg_v = pick_aux_tg_x(pso_v, kb8);

    [enc setComputePipelineState:pso_u];
    [enc setBuffer:buf_a offset:0 atIndex:0];
    [enc setBuffer:buf_u offset:0 atIndex:1];
    [enc setBuffer:buf_moduli offset:0 atIndex:2];
    [enc setBytes:&sp_a length:sizeof(sp_a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((kb8 + tg_u - 1u) / tg_u, (NSUInteger)sp_a.mb,
                                          (NSUInteger)sp_a.num_slices)
        threadsPerThreadgroup:MTLSizeMake(tg_u, 1, 1)];

    [enc setComputePipelineState:pso_v];
    [enc setBuffer:buf_b offset:0 atIndex:0];
    [enc setBuffer:buf_v offset:0 atIndex:1];
    [enc setBuffer:buf_moduli offset:0 atIndex:2];
    [enc setBytes:&sp_b length:sizeof(sp_b) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((kb8 + tg_v - 1u) / tg_v, (NSUInteger)sp_b.nb,
                                          (NSUInteger)sp_b.num_slices)
        threadsPerThreadgroup:MTLSizeMake(tg_v, 1, 1)];
}

/* ============================================================================
 * Engine 2: Turbocharged 1-Level Smirnov <3, 3, 6; 40>
 * (Skewed +4KB planes, 256-wide TGs, 8B accum_w_vec8, concurrent U||V build!)
 * ============================================================================ */
static bool encode_smirnov_odd_slices_cb(
    SmirnovMetalState *st,
    const ozaki_metal_zgemm_runtime_t &rt,
    FastMMCommands &commands,
    int M, int N, const FastMMPlan &plan,
    int odd_begin, int s_odd, int safe_k_block,
    id<MTLBuffer> buf_a_mod,
    id<MTLBuffer> buf_b_mod,
    id<MTLBuffer> buf_c_rem,
    id<MTLBuffer> buf_moduli,
    id<MTLBuffer> buf_moduli_rep,
    int overlap_mode)
{
    if (s_odd <= 0) return true;
    const int mb = plan.mb, nb = plan.nb, kb = plan.kb;
    const int swizzle = resolve_swizzle(rt.supports_apple10, mb, nb,
                                        st->wino_tile_m, st->wino_tile_n);
    const int B = plan.group_size; /* 2, 4, or 8 */
    const int n_groups = 40 / B;   /* 20, 10, or 5 */
    const NSUInteger nb4 = (NSUInteger)(nb >> 2);
    const NSUInteger nb8 = (NSUInteger)(nb >> 3);
    const bool use_w_vec8 = ((N & 7) == 0 && (nb & 7) == 0);
    const bool use_w_vec4 = ((N & 3) == 0);

    const uint64_t kb4 = (uint64_t)(kb >> 2);
    const uint64_t a_row_stride4 = 3ULL * kb4;
    const uint64_t b_row_stride4 = 3ULL * kb4;
    const uint64_t a_plane_stride4 = (uint64_t)(3 * mb) * a_row_stride4;
    const uint64_t b_plane_stride4 = (uint64_t)(6 * nb) * b_row_stride4;

    const int num_waves = ceil_div_i(s_odd, plan.wave_slices);

    auto make_sp_a = [&](int w_idx) -> ozaki_mtl_smirnov_params_t {
        const int w_off = w_idx * plan.wave_slices;
        const int sb = odd_begin + w_off;
        const int cs = std::min(plan.wave_slices, s_odd - w_off);
        ozaki_mtl_smirnov_params_t sp = {};
        sp.src_base4 = (uint64_t)sb * a_plane_stride4;
        sp.src_plane_stride4 = a_plane_stride4;
        sp.dst_plane_stride4 = plan.u_plane_stride >> 2;
        sp.p_plane_stride4   = plan.p_plane_stride >> 2;
        sp.M = M; sp.N = N; sp.mb = mb; sp.nb = nb; sp.kb = kb;
        sp.src_row_stride4 = (int32_t)a_row_stride4;
        sp.slice_begin = sb; sp.num_slices = cs;
        return sp;
    };
    auto make_sp_b = [&](int w_idx) -> ozaki_mtl_smirnov_params_t {
        const int w_off = w_idx * plan.wave_slices;
        const int sb = odd_begin + w_off;
        const int cs = std::min(plan.wave_slices, s_odd - w_off);
        ozaki_mtl_smirnov_params_t sp = {};
        sp.src_base4 = (uint64_t)sb * b_plane_stride4;
        sp.src_plane_stride4 = b_plane_stride4;
        sp.dst_plane_stride4 = plan.v_plane_stride >> 2;
        sp.p_plane_stride4   = plan.p_plane_stride >> 2;
        sp.M = M; sp.N = N; sp.mb = mb; sp.nb = nb; sp.kb = kb;
        sp.src_row_stride4 = (int32_t)b_row_stride4;
        sp.slice_begin = sb; sp.num_slices = cs;
        return sp;
    };

    auto dispatch_w_all40 = [&](id<MTLComputeCommandEncoder> enc, int w_idx, id<MTLBuffer> pbuf) {
        const ozaki_mtl_smirnov_params_t sp = make_sp_a(w_idx);
        id<MTLComputePipelineState> pso = (B == 40)
            ? (use_w_vec4 ? st->pso_reconstruct_w_all40_b40_vec4 : st->pso_reconstruct_w_all40_b40)
            : (B == 8)
                ? (use_w_vec4 ? st->pso_reconstruct_w_all40_b8_vec4 : st->pso_reconstruct_w_all40_b8)
                : (B == 4)
                    ? (use_w_vec4 ? st->pso_reconstruct_w_all40_b4_vec4 : st->pso_reconstruct_w_all40_b4)
                    : (use_w_vec4 ? st->pso_reconstruct_w_all40_b2_vec4 : st->pso_reconstruct_w_all40_b2);
        [enc setComputePipelineState:pso];
        [enc setBuffer:pbuf offset:0 atIndex:0];
        [enc setBuffer:buf_c_rem offset:0 atIndex:1];
        [enc setBuffer:buf_moduli offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        /* 2D TG (32, 4, 1) shares 16KB pages across 4 rows -> 4x lower TLB pressure on 40 P planes! */
        [enc dispatchThreadgroups:MTLSizeMake((nb4 + 31u) / 32u, ((NSUInteger)mb + 3u) / 4u,
                                              (NSUInteger)sp.num_slices)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    };

    auto dispatch_w_accum = [&](id<MTLComputeCommandEncoder> enc, int w_idx, int g5,
                                id<MTLBuffer> p_lo, id<MTLBuffer> p_hi, bool split_pair) {
        const ozaki_mtl_smirnov_params_t sp = make_sp_a(w_idx);
        id<MTLComputePipelineState> pso = nil;
        NSUInteger work_x = nb4;
        if (!split_pair) {
            if (use_w_vec8)      { pso = st->pso_accum_w_vec8[g5]; work_x = nb8; }
            else if (use_w_vec4) { pso = st->pso_accum_w_vec4[g5]; }
            else                 { pso = st->pso_accum_w[g5]; }
            [enc setComputePipelineState:pso];
            [enc setBuffer:p_lo offset:0 atIndex:0];
            [enc setBuffer:buf_c_rem offset:0 atIndex:1];
            [enc setBuffer:buf_moduli offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        } else {
            if (use_w_vec8)      { pso = st->pso_accum_w_pair_vec8[g5]; work_x = nb8; }
            else if (use_w_vec4) { pso = st->pso_accum_w_pair_vec4[g5]; }
            else                 { pso = st->pso_accum_w_pair[g5]; }
            [enc setComputePipelineState:pso];
            [enc setBuffer:p_lo offset:0 atIndex:0];
            [enc setBuffer:p_hi offset:0 atIndex:1];
            [enc setBuffer:buf_c_rem offset:0 atIndex:2];
            [enc setBuffer:buf_moduli offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        }
        const NSUInteger tg_x = pick_aux_tg_x(pso, work_x);
        [enc dispatchThreadgroups:MTLSizeMake((work_x + tg_x - 1u) / tg_x, (NSUInteger)mb,
                                              (NSUInteger)sp.num_slices)
            threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
    };

    /* Separate-Serial Multi-Bank Ping-Pong (OZAKI_FASTMM_OVERLAP=3):
     * Zero MTLBarrierScopeBuffers; Metal's per-buffer hazard tracker overlaps
     * UV(step+1) and ACCUM(prev) behind GEMM(step) across disjoint banks! */
    if (overlap_mode == 3 && plan.double_uv) {
        const int total_steps = num_waves * n_groups;
        {
            id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageUV);
            if (!e) return false;
            dispatch_smirnov_uv(st, e, B, 0, buf_a_mod, buf_b_mod,
                                st->buf_u[0], st->buf_v[0], buf_moduli,
                                make_sp_a(0), make_sp_b(0));
            [e endEncoding];
        }
        for (int step = 0; step < total_steps; ++step) {
            const int w = step / n_groups;
            const int g = step % n_groups;
            const int w_off = w * plan.wave_slices;
            const int cur_slices = std::min(plan.wave_slices, s_odd - w_off);
            const int batch_g = cur_slices * B;
            const size_t mod_rep_off = (size_t)w_off * (size_t)B * sizeof(uint32_t);
            const int uv_cur = step & 1;
            const int uv_nxt = uv_cur ^ 1;

            id<MTLBuffer> p_dst = nil;
            size_t p_byte_off = 0;
            if (plan.use_all40) {
                p_dst = plan.double_p ? st->buf_p[w & 1] : st->buf_p[0];
                p_byte_off = (size_t)g * (size_t)batch_g * (size_t)plan.p_plane_stride;
            } else if (plan.use_ring3) {
                p_dst = st->buf_p[step % 3];
            } else {
                p_dst = plan.double_p ? st->buf_p[step & 1] : st->buf_p[0];
            }

            {
                id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageGemm);
                if (!e) return false;
                dispatch_fastmm_gemm(st, e, mb, nb, kb, batch_g,
                                     plan.u_plane_stride, plan.v_plane_stride, plan.p_plane_stride,
                                     swizzle, safe_k_block, false,
                                     st->buf_u[uv_cur], 0, st->buf_v[uv_cur], 0,
                                     p_dst, p_byte_off, buf_moduli_rep, mod_rep_off);
                [e endEncoding];
            }
            if (step + 1 < total_steps) {
                const int nw = (step + 1) / n_groups;
                const int ng = (step + 1) % n_groups;
                id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageUV);
                if (!e) return false;
                dispatch_smirnov_uv(st, e, B, ng, buf_a_mod, buf_b_mod,
                                    st->buf_u[uv_nxt], st->buf_v[uv_nxt], buf_moduli,
                                    make_sp_a(nw), make_sp_b(nw));
                [e endEncoding];
            }
            if (plan.use_all40) {
                if (plan.double_p && w > 0 && g == 0) {
                    id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageAccum);
                    if (!e) return false;
                    dispatch_w_all40(e, w - 1, st->buf_p[(w - 1) & 1]);
                    [e endEncoding];
                } else if (!plan.double_p && g == n_groups - 1) {
                    id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageAccum);
                    if (!e) return false;
                    dispatch_w_all40(e, w, st->buf_p[0]);
                    [e endEncoding];
                }
            } else if (plan.use_ring3) {
                if (step >= 2 && (g % 2) == 0) {
                    const int pw = (g == 0) ? (w - 1) : w;
                    const int pg5 = (g == 0) ? 4 : ((g / 2) - 1);
                    id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageAccum);
                    if (!e) return false;
                    dispatch_w_accum(e, pw, pg5,
                                     st->buf_p[(step - 2) % 3], st->buf_p[(step - 1) % 3], true);
                    [e endEncoding];
                }
            } else if (plan.double_p && step > 0) {
                const int pw = (step - 1) / 5;
                const int pg = (step - 1) % 5;
                id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageAccum);
                if (!e) return false;
                dispatch_w_accum(e, pw, pg, st->buf_p[(step - 1) & 1], nil, false);
                [e endEncoding];
            }
        }
        if (plan.use_all40) {
            if (plan.double_p) {
                id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageAccum);
                if (!e) return false;
                dispatch_w_all40(e, num_waves - 1, st->buf_p[(num_waves - 1) & 1]);
                [e endEncoding];
            }
        } else if (plan.use_ring3) {
            id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageAccum);
            if (!e) return false;
            dispatch_w_accum(e, num_waves - 1, 4,
                             st->buf_p[(total_steps - 2) % 3], st->buf_p[(total_steps - 1) % 3], true);
            [e endEncoding];
        } else if (plan.double_p) {
            id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageAccum);
            if (!e) return false;
            dispatch_w_accum(e, num_waves - 1, 4, st->buf_p[(total_steps - 1) & 1], nil, false);
            [e endEncoding];
        }
        return true;
    }

    /* Concurrent 2-bank pipeline (OZAKI_FASTMM_OVERLAP=1 or 2) */
    if (overlap_mode != 0 && plan.double_uv) {
        const bool aux_first = (overlap_mode == 2);
        id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeConcurrent, kStageGemm);
        if (!enc) return false;

        const int total_steps = num_waves * n_groups;

        dispatch_smirnov_uv(st, enc, B, 0, buf_a_mod, buf_b_mod,
                            st->buf_u[0], st->buf_v[0], buf_moduli,
                            make_sp_a(0), make_sp_b(0));
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        for (int step = 0; step < total_steps; ++step) {
            const int w = step / n_groups;
            const int g = step % n_groups;
            const int w_off = w * plan.wave_slices;
            const int cur_slices = std::min(plan.wave_slices, s_odd - w_off);
            const int batch_g = cur_slices * B;
            const size_t mod_rep_off = (size_t)w_off * (size_t)B * sizeof(uint32_t);

            const int uv_cur = step & 1;
            const int uv_nxt = uv_cur ^ 1;

            id<MTLBuffer> p_dst = nil;
            size_t p_byte_off = 0;
            if (plan.use_all40) {
                p_dst = plan.double_p ? st->buf_p[w & 1] : st->buf_p[0];
                p_byte_off = (size_t)g * (size_t)batch_g * (size_t)plan.p_plane_stride;
            } else if (plan.use_ring3) {
                p_dst = st->buf_p[step % 3];
                p_byte_off = 0;
            } else {
                p_dst = plan.double_p ? st->buf_p[step & 1] : st->buf_p[0];
                p_byte_off = 0;
            }

            auto do_gemm = [&]() {
                dispatch_fastmm_gemm(st, enc, mb, nb, kb, batch_g,
                                     plan.u_plane_stride, plan.v_plane_stride, plan.p_plane_stride,
                                     swizzle, safe_k_block, true,
                                     st->buf_u[uv_cur], 0, st->buf_v[uv_cur], 0,
                                     p_dst, p_byte_off, buf_moduli_rep, mod_rep_off);
            };
            auto do_aux = [&]() {
                if (step + 1 < total_steps) {
                    const int nw = (step + 1) / n_groups;
                    const int ng = (step + 1) % n_groups;
                    dispatch_smirnov_uv(st, enc, B, ng, buf_a_mod, buf_b_mod,
                                        st->buf_u[uv_nxt], st->buf_v[uv_nxt], buf_moduli,
                                        make_sp_a(nw), make_sp_b(nw));
                }
                if (plan.use_all40) {
                    if (plan.double_p && w > 0 && g == 0) {
                        dispatch_w_all40(enc, w - 1, st->buf_p[(w - 1) & 1]);
                    }
                } else if (plan.use_ring3) {
                    if (step >= 2 && (g % 2) == 0) {
                        const int pw = (g == 0) ? (w - 1) : w;
                        const int pg5 = (g == 0) ? 4 : ((g / 2) - 1);
                        dispatch_w_accum(enc, pw, pg5,
                                         st->buf_p[(step - 2) % 3], st->buf_p[(step - 1) % 3], true);
                    }
                } else if (plan.double_p && step > 0) {
                    const int pw = (step - 1) / 5;
                    const int pg = (step - 1) % 5;
                    dispatch_w_accum(enc, pw, pg, st->buf_p[(step - 1) & 1], nil, false);
                }
            };

            if (aux_first) { do_aux(); do_gemm(); }
            else           { do_gemm(); do_aux(); }

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            if (plan.use_all40 && !plan.double_p && g == n_groups - 1) {
                dispatch_w_all40(enc, w, st->buf_p[0]);
                if (step + 1 < total_steps) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }
            if (commands.sliced() && step + 1 < total_steps) {
                [enc endEncoding];
                enc = commands.begin(MTLDispatchTypeConcurrent, kStageGemm);
                if (!enc) return false;
            }
        }

        if (plan.use_all40) {
            if (plan.double_p) {
                dispatch_w_all40(enc, num_waves - 1, st->buf_p[(num_waves - 1) & 1]);
            }
        } else if (plan.use_ring3) {
            dispatch_w_accum(enc, num_waves - 1, 4,
                             st->buf_p[(total_steps - 2) % 3], st->buf_p[(total_steps - 1) % 3], true);
        } else if (plan.double_p) {
            dispatch_w_accum(enc, num_waves - 1, 4, st->buf_p[(total_steps - 1) & 1], nil, false);
        }

        [enc endEncoding];
        return true;
    }

    /* Default Serial-Stage Path (OV=0: concurrent U||V inside kStageUV + Apple GPU cross-encoder overlap!) */
    for (int w = 0; w < num_waves; ++w) {
        const int w_off = w * plan.wave_slices;
        const int cur_slices = std::min(plan.wave_slices, s_odd - w_off);
        const int batch_g = cur_slices * B;
        const size_t mod_rep_off = (size_t)w_off * (size_t)B * sizeof(uint32_t);
        const ozaki_mtl_smirnov_params_t sp_a = make_sp_a(w);
        const ozaki_mtl_smirnov_params_t sp_b = make_sp_b(w);

        for (int g = 0; g < n_groups; ++g) {
            {
                id<MTLComputeCommandEncoder> enc_uv = commands.begin(MTLDispatchTypeSerial, kStageUV);
                if (!enc_uv) return false;
                dispatch_smirnov_uv(st, enc_uv, B, g, buf_a_mod, buf_b_mod,
                                    st->buf_u[0], st->buf_v[0], buf_moduli, sp_a, sp_b);
                [enc_uv endEncoding];
            }
            {
                id<MTLBuffer> p_dst = plan.use_ring3 ? st->buf_p[g & 1] : st->buf_p[0];
                const size_t p_off = plan.use_all40
                    ? (size_t)g * (size_t)batch_g * (size_t)plan.p_plane_stride : 0u;
                id<MTLComputeCommandEncoder> enc_gm = commands.begin(MTLDispatchTypeSerial, kStageGemm);
                if (!enc_gm) return false;
                dispatch_fastmm_gemm(st, enc_gm, mb, nb, kb, batch_g,
                                     plan.u_plane_stride, plan.v_plane_stride, plan.p_plane_stride,
                                     swizzle, safe_k_block, false,
                                     st->buf_u[0], 0, st->buf_v[0], 0,
                                     p_dst, p_off, buf_moduli_rep, mod_rep_off);
                [enc_gm endEncoding];
            }
            if (!plan.use_all40) {
                if (plan.use_ring3) {
                    if ((g & 1) == 1) {
                        id<MTLComputeCommandEncoder> enc_w = commands.begin(MTLDispatchTypeSerial, kStageAccum);
                        if (!enc_w) return false;
                        dispatch_w_accum(enc_w, w, g >> 1, st->buf_p[0], st->buf_p[1], true);
                        [enc_w endEncoding];
                    }
                } else {
                    id<MTLComputeCommandEncoder> enc_w = commands.begin(MTLDispatchTypeSerial, kStageAccum);
                    if (!enc_w) return false;
                    dispatch_w_accum(enc_w, w, g, st->buf_p[0], nil, false);
                    [enc_w endEncoding];
                }
            }
        }
        if (plan.use_all40) {
            id<MTLComputeCommandEncoder> enc_w = commands.begin(MTLDispatchTypeSerial, kStageAccum);
            if (!enc_w) return false;
            dispatch_w_all40(enc_w, w, st->buf_p[0]);
            [enc_w endEncoding];
        }
    }
    return true;
}

/* ============================================================================
 * Engine 3: Order B Fused 2-Level Smirnov <3,3,6;40> (x) Winograd <2,2,2;7>
 * (<6, 6, 12; 280>, 0.648x FLOPs, single tgid.z = W*B*7 63.53 TOPS GEMM!)
 * ============================================================================ */
static void dispatch_sw_uv(
    const SmirnovMetalState *st,
    id<MTLComputeCommandEncoder> enc,
    int B, int g,
    id<MTLBuffer> buf_a, id<MTLBuffer> buf_b,
    id<MTLBuffer> buf_u7, id<MTLBuffer> buf_v7,
    id<MTLBuffer> buf_moduli,
    const ozaki_mtl_smirnov_params_t &sp_a,
    const ozaki_mtl_smirnov_params_t &sp_b)
{
    const NSUInteger k2_4 = (NSUInteger)(sp_a.kb >> 2);
    id<MTLComputePipelineState> pso_u = (B == 8) ? st->pso_sw_build_u7[g] : st->pso_sw_build_u7_q[g];
    id<MTLComputePipelineState> pso_v = (B == 8) ? st->pso_sw_build_v7[g] : st->pso_sw_build_v7_q[g];
    const NSUInteger tg_u = std::min<NSUInteger>(pick_aux_tg_x(pso_u, k2_4), 128u);
    const NSUInteger tg_v = std::min<NSUInteger>(pick_aux_tg_x(pso_v, k2_4), 128u);
    const NSUInteger z_grid = (B == 8) ? (NSUInteger)(2 * sp_a.num_slices) : (NSUInteger)sp_a.num_slices;

    [enc setComputePipelineState:pso_u];
    [enc setBuffer:buf_a offset:0 atIndex:0];
    [enc setBuffer:buf_u7 offset:0 atIndex:1];
    [enc setBuffer:buf_moduli offset:0 atIndex:2];
    [enc setBytes:&sp_a length:sizeof(sp_a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((k2_4 + tg_u - 1u) / tg_u, (NSUInteger)sp_a.mb, z_grid)
        threadsPerThreadgroup:MTLSizeMake(tg_u, 1, 1)];

    [enc setComputePipelineState:pso_v];
    [enc setBuffer:buf_b offset:0 atIndex:0];
    [enc setBuffer:buf_v7 offset:0 atIndex:1];
    [enc setBuffer:buf_moduli offset:0 atIndex:2];
    [enc setBytes:&sp_b length:sizeof(sp_b) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((k2_4 + tg_v - 1u) / tg_v, (NSUInteger)sp_b.nb, z_grid)
        threadsPerThreadgroup:MTLSizeMake(tg_v, 1, 1)];
}

static bool encode_wino_smirnov_odd_slices_cb(
    SmirnovMetalState *st,
    const ozaki_metal_zgemm_runtime_t &rt,
    FastMMCommands &commands,
    int M, int N, const FastMMPlan &plan,
    int odd_begin, int s_odd, int safe_k_block,
    id<MTLBuffer> buf_a_mod,
    id<MTLBuffer> buf_b_mod,
    id<MTLBuffer> buf_c_rem,
    id<MTLBuffer> buf_moduli,
    id<MTLBuffer> buf_moduli_rep,
    int overlap_mode)
{
    if (s_odd <= 0) return true;

    const int m2 = plan.mb, n2 = plan.nb, k2 = plan.kb;
    const int B = plan.group_size; /* 8 or 4 */
    const int n_groups = 40 / B;   /* 5 or 10 */
    const int swizzle = resolve_swizzle(rt.supports_apple10, m2, n2,
                                        st->wino_tile_m, st->wino_tile_n);
    const NSUInteger n2_4 = (NSUInteger)(n2 >> 2);
    const bool use_w_vec4 = ((N & 3) == 0);

    const uint64_t k2_4 = (uint64_t)(k2 >> 2);
    const uint64_t row_stride4 = 6ULL * k2_4;
    const uint64_t a_plane_stride4 = (uint64_t)(6 * m2) * row_stride4;
    const uint64_t b_plane_stride4 = (uint64_t)(12 * n2) * row_stride4;

    const int num_waves = ceil_div_i(s_odd, plan.wave_slices);

    auto make_sp_a = [&](int w_idx) -> ozaki_mtl_smirnov_params_t {
        const int w_off = w_idx * plan.wave_slices;
        const int sb = odd_begin + w_off;
        const int cs = std::min(plan.wave_slices, s_odd - w_off);
        ozaki_mtl_smirnov_params_t sp = {};
        sp.src_base4 = (uint64_t)sb * a_plane_stride4;
        sp.src_plane_stride4 = a_plane_stride4;
        sp.dst_plane_stride4 = plan.u_plane_stride >> 2;
        sp.p_plane_stride4   = plan.p_plane_stride >> 2;
        sp.M = M; sp.N = N; sp.mb = m2; sp.nb = n2; sp.kb = k2;
        sp.src_row_stride4 = (int32_t)row_stride4;
        sp.slice_begin = sb; sp.num_slices = cs;
        return sp;
    };
    auto make_sp_b = [&](int w_idx) -> ozaki_mtl_smirnov_params_t {
        const int w_off = w_idx * plan.wave_slices;
        const int sb = odd_begin + w_off;
        const int cs = std::min(plan.wave_slices, s_odd - w_off);
        ozaki_mtl_smirnov_params_t sp = {};
        sp.src_base4 = (uint64_t)sb * b_plane_stride4;
        sp.src_plane_stride4 = b_plane_stride4;
        sp.dst_plane_stride4 = plan.v_plane_stride >> 2;
        sp.p_plane_stride4   = plan.p_plane_stride >> 2;
        sp.M = M; sp.N = N; sp.mb = m2; sp.nb = n2; sp.kb = k2;
        sp.src_row_stride4 = (int32_t)row_stride4;
        sp.slice_begin = sb; sp.num_slices = cs;
        return sp;
    };

    auto dispatch_sw_all280 = [&](id<MTLComputeCommandEncoder> enc, int w_idx, id<MTLBuffer> qbuf) {
        const ozaki_mtl_smirnov_params_t sp = make_sp_a(w_idx);
        id<MTLComputePipelineState> pso = (B == 8)
            ? (use_w_vec4 ? st->pso_sw_reconstruct_w_all280_b8_vec4 : st->pso_sw_reconstruct_w_all280_b8)
            : (use_w_vec4 ? st->pso_sw_reconstruct_w_all280_b4_vec4 : st->pso_sw_reconstruct_w_all280_b4);
        [enc setComputePipelineState:pso];
        [enc setBuffer:qbuf offset:0 atIndex:0];
        [enc setBuffer:buf_c_rem offset:0 atIndex:1];
        [enc setBuffer:buf_moduli offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        /* 2D TG (32, 4, 1) shares 16KB pages across 4 rows -> 4x lower TLB pressure! */
        [enc dispatchThreadgroups:MTLSizeMake((n2_4 + 31u) / 32u, ((NSUInteger)m2 + 3u) / 4u,
                                              (NSUInteger)(4 * sp.num_slices))
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    };

    auto dispatch_sw_accum = [&](id<MTLComputeCommandEncoder> enc, int w_idx, int g5,
                                 id<MTLBuffer> q_lo, id<MTLBuffer> q_hi, bool split_pair) {
        const ozaki_mtl_smirnov_params_t sp = make_sp_a(w_idx);
        id<MTLComputePipelineState> pso = nil;
        if (!split_pair) {
            pso = use_w_vec4 ? st->pso_sw_accum_w_vec4[g5] : st->pso_sw_accum_w[g5];
            [enc setComputePipelineState:pso];
            [enc setBuffer:q_lo offset:0 atIndex:0];
            [enc setBuffer:buf_c_rem offset:0 atIndex:1];
            [enc setBuffer:buf_moduli offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        } else {
            pso = use_w_vec4 ? st->pso_sw_accum_w_pair_vec4[g5] : st->pso_sw_accum_w_pair[g5];
            [enc setComputePipelineState:pso];
            [enc setBuffer:q_lo offset:0 atIndex:0];
            [enc setBuffer:q_hi offset:0 atIndex:1];
            [enc setBuffer:buf_c_rem offset:0 atIndex:2];
            [enc setBuffer:buf_moduli offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        }
        const NSUInteger tg_x = std::min<NSUInteger>(pick_aux_tg_x(pso, n2_4), 64u);
        [enc dispatchThreadgroups:MTLSizeMake((n2_4 + tg_x - 1u) / tg_x, (NSUInteger)m2,
                                              (NSUInteger)sp.num_slices)
            threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
    };

    /* Separate-Serial Multi-Bank Ping-Pong (OZAKI_FASTMM_OVERLAP=3) */
    if (overlap_mode == 3 && plan.double_uv) {
        const int total_steps = num_waves * n_groups;
        {
            id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageUV);
            if (!e) return false;
            dispatch_sw_uv(st, e, B, 0, buf_a_mod, buf_b_mod,
                           st->buf_u[0], st->buf_v[0], buf_moduli,
                           make_sp_a(0), make_sp_b(0));
            [e endEncoding];
        }
        for (int step = 0; step < total_steps; ++step) {
            const int w = step / n_groups;
            const int g = step % n_groups;
            const int w_off = w * plan.wave_slices;
            const int cur_slices = std::min(plan.wave_slices, s_odd - w_off);
            const int batch_g = cur_slices * B * 7;
            const size_t mod_rep_off = (size_t)w_off * (size_t)(B * 7) * sizeof(uint32_t);
            const int uv_cur = step & 1;
            const int uv_nxt = uv_cur ^ 1;
            id<MTLBuffer> q_dst = plan.sw_all280
                                ? (plan.double_p ? st->buf_p[w & 1] : st->buf_p[0])
                                : (plan.use_ring3 ? st->buf_p[step % 3] : st->buf_p[step & 1]);
            const size_t q_off = plan.sw_all280
                ? (size_t)g * (size_t)batch_g * (size_t)plan.p_plane_stride : 0u;

            {
                id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageGemm);
                if (!e) return false;
                dispatch_fastmm_gemm(st, e, m2, n2, k2, batch_g,
                                     plan.u_plane_stride, plan.v_plane_stride, plan.p_plane_stride,
                                     swizzle, safe_k_block, false,
                                     st->buf_u[uv_cur], 0, st->buf_v[uv_cur], 0,
                                     q_dst, q_off, buf_moduli_rep, mod_rep_off);
                [e endEncoding];
            }
            if (step + 1 < total_steps) {
                const int nw = (step + 1) / n_groups;
                const int ng = (step + 1) % n_groups;
                id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageUV);
                if (!e) return false;
                dispatch_sw_uv(st, e, B, ng, buf_a_mod, buf_b_mod,
                               st->buf_u[uv_nxt], st->buf_v[uv_nxt], buf_moduli,
                               make_sp_a(nw), make_sp_b(nw));
                [e endEncoding];
            }
            if (plan.sw_all280) {
                if (plan.double_p && w > 0 && g == 0) {
                    id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageAccum);
                    if (!e) return false;
                    dispatch_sw_all280(e, w - 1, st->buf_p[(w - 1) & 1]);
                    [e endEncoding];
                } else if (!plan.double_p && g == n_groups - 1) {
                    id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageAccum);
                    if (!e) return false;
                    dispatch_sw_all280(e, w, st->buf_p[0]);
                    [e endEncoding];
                }
            } else if (plan.use_ring3) {
                if (step >= 2 && (g % 2) == 0) {
                    const int pw = (g == 0) ? (w - 1) : w;
                    const int pg5 = (g == 0) ? 4 : ((g / 2) - 1);
                    id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageAccum);
                    if (!e) return false;
                    dispatch_sw_accum(e, pw, pg5,
                                      st->buf_p[(step - 2) % 3], st->buf_p[(step - 1) % 3], true);
                    [e endEncoding];
                }
            } else if (step > 0) {
                const int pw = (step - 1) / 5;
                const int pg = (step - 1) % 5;
                id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageAccum);
                if (!e) return false;
                dispatch_sw_accum(e, pw, pg, st->buf_p[(step - 1) & 1], nil, false);
                [e endEncoding];
            }
        }
        if (plan.sw_all280) {
            if (plan.double_p) {
                id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageAccum);
                if (!e) return false;
                dispatch_sw_all280(e, num_waves - 1, st->buf_p[(num_waves - 1) & 1]);
                [e endEncoding];
            }
        } else {
            id<MTLComputeCommandEncoder> e = commands.begin(MTLDispatchTypeSerial, kStageAccum);
            if (!e) return false;
            if (plan.use_ring3) {
                dispatch_sw_accum(e, num_waves - 1, 4,
                                  st->buf_p[(total_steps - 2) % 3], st->buf_p[(total_steps - 1) % 3], true);
            } else {
                dispatch_sw_accum(e, num_waves - 1, 4, st->buf_p[(total_steps - 1) & 1], nil, false);
            }
            [e endEncoding];
        }
        return true;
    }

    /* Concurrent 2-bank pipeline (OZAKI_FASTMM_OVERLAP=1 or 2) */
    if (overlap_mode != 0 && plan.double_uv) {
        const bool aux_first = (overlap_mode == 2);
        id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeConcurrent, kStageGemm);
        if (!enc) return false;

        const int total_steps = num_waves * n_groups;
        dispatch_sw_uv(st, enc, B, 0, buf_a_mod, buf_b_mod,
                       st->buf_u[0], st->buf_v[0], buf_moduli,
                       make_sp_a(0), make_sp_b(0));
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        for (int step = 0; step < total_steps; ++step) {
            const int w = step / n_groups;
            const int g = step % n_groups;
            const int w_off = w * plan.wave_slices;
            const int cur_slices = std::min(plan.wave_slices, s_odd - w_off);
            const int batch_g = cur_slices * B * 7;
            const size_t mod_rep_off = (size_t)w_off * (size_t)(B * 7) * sizeof(uint32_t);

            const int uv_cur = step & 1;
            const int uv_nxt = uv_cur ^ 1;
            id<MTLBuffer> q_dst = plan.sw_all280
                                ? (plan.double_p ? st->buf_p[w & 1] : st->buf_p[0])
                                : (plan.use_ring3 ? st->buf_p[step % 3] : st->buf_p[step & 1]);
            const size_t q_off = plan.sw_all280
                ? (size_t)g * (size_t)batch_g * (size_t)plan.p_plane_stride : 0u;

            auto do_gemm = [&]() {
                dispatch_fastmm_gemm(st, enc, m2, n2, k2, batch_g,
                                     plan.u_plane_stride, plan.v_plane_stride, plan.p_plane_stride,
                                     swizzle, safe_k_block, true,
                                     st->buf_u[uv_cur], 0, st->buf_v[uv_cur], 0,
                                     q_dst, q_off, buf_moduli_rep, mod_rep_off);
            };
            auto do_aux = [&]() {
                if (step + 1 < total_steps) {
                    const int nw = (step + 1) / n_groups;
                    const int ng = (step + 1) % n_groups;
                    dispatch_sw_uv(st, enc, B, ng, buf_a_mod, buf_b_mod,
                                   st->buf_u[uv_nxt], st->buf_v[uv_nxt], buf_moduli,
                                   make_sp_a(nw), make_sp_b(nw));
                }
                if (plan.sw_all280) {
                    if (plan.double_p && w > 0 && g == 0) {
                        dispatch_sw_all280(enc, w - 1, st->buf_p[(w - 1) & 1]);
                    }
                } else {
                    if (plan.use_ring3) {
                        if (step >= 2 && (g % 2) == 0) {
                            const int pw = (g == 0) ? (w - 1) : w;
                            const int pg5 = (g == 0) ? 4 : ((g / 2) - 1);
                            dispatch_sw_accum(enc, pw, pg5,
                                              st->buf_p[(step - 2) % 3], st->buf_p[(step - 1) % 3], true);
                        }
                    } else if (step > 0) {
                        const int pw = (step - 1) / 5;
                        const int pg = (step - 1) % 5;
                        dispatch_sw_accum(enc, pw, pg, st->buf_p[(step - 1) & 1], nil, false);
                    }
                }
            };

            if (aux_first) { do_aux(); do_gemm(); }
            else           { do_gemm(); do_aux(); }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            if (plan.sw_all280 && !plan.double_p && g == n_groups - 1) {
                dispatch_sw_all280(enc, w, st->buf_p[0]);
                if (step + 1 < total_steps) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }
            if (commands.sliced() && step + 1 < total_steps) {
                [enc endEncoding];
                enc = commands.begin(MTLDispatchTypeConcurrent, kStageGemm);
                if (!enc) return false;
            }
        }

        if (plan.sw_all280) {
            if (plan.double_p) {
                dispatch_sw_all280(enc, num_waves - 1, st->buf_p[(num_waves - 1) & 1]);
            }
        } else {
            if (plan.use_ring3) {
                dispatch_sw_accum(enc, num_waves - 1, 4,
                                  st->buf_p[(total_steps - 2) % 3], st->buf_p[(total_steps - 1) % 3], true);
            } else {
                dispatch_sw_accum(enc, num_waves - 1, 4, st->buf_p[(total_steps - 1) & 1], nil, false);
            }
        }
        [enc endEncoding];
        return true;
    }

    /* Default Serial-Stage Path (OV=0: build_u7/v7 + single tgid.z=B*7*W GEMM!) */
    for (int w = 0; w < num_waves; ++w) {
        const int w_off = w * plan.wave_slices;
        const int cur_slices = std::min(plan.wave_slices, s_odd - w_off);
        const int batch_g = cur_slices * B * 7;
        const size_t mod_rep_off = (size_t)w_off * (size_t)(B * 7) * sizeof(uint32_t);
        const ozaki_mtl_smirnov_params_t sp_a = make_sp_a(w);
        const ozaki_mtl_smirnov_params_t sp_b = make_sp_b(w);

        for (int g = 0; g < n_groups; ++g) {
            {
                id<MTLComputeCommandEncoder> enc_uv = commands.begin(MTLDispatchTypeSerial, kStageUV);
                if (!enc_uv) return false;
                dispatch_sw_uv(st, enc_uv, B, g, buf_a_mod, buf_b_mod,
                               st->buf_u[0], st->buf_v[0], buf_moduli, sp_a, sp_b);
                [enc_uv endEncoding];
            }
            {
                id<MTLBuffer> q_dst = plan.sw_all280 ? st->buf_p[0]
                                    : (plan.use_ring3 ? st->buf_p[g & 1] : st->buf_p[0]);
                const size_t q_off = plan.sw_all280
                    ? (size_t)g * (size_t)batch_g * (size_t)plan.p_plane_stride : 0u;
                id<MTLComputeCommandEncoder> enc_gm = commands.begin(MTLDispatchTypeSerial, kStageGemm);
                if (!enc_gm) return false;
                dispatch_fastmm_gemm(st, enc_gm, m2, n2, k2, batch_g,
                                     plan.u_plane_stride, plan.v_plane_stride, plan.p_plane_stride,
                                     swizzle, safe_k_block, false,
                                     st->buf_u[0], 0, st->buf_v[0], 0,
                                     q_dst, q_off, buf_moduli_rep, mod_rep_off);
                [enc_gm endEncoding];
            }
            if (!plan.sw_all280) {
                if (plan.use_ring3) {
                    if ((g & 1) == 1) {
                        id<MTLComputeCommandEncoder> enc_w = commands.begin(MTLDispatchTypeSerial, kStageAccum);
                        if (!enc_w) return false;
                        dispatch_sw_accum(enc_w, w, g >> 1, st->buf_p[0], st->buf_p[1], true);
                        [enc_w endEncoding];
                    }
                } else {
                    id<MTLComputeCommandEncoder> enc_w = commands.begin(MTLDispatchTypeSerial, kStageAccum);
                    if (!enc_w) return false;
                    dispatch_sw_accum(enc_w, w, g, st->buf_p[0], nil, false);
                    [enc_w endEncoding];
                }
            }
        }
        if (plan.sw_all280) {
            id<MTLComputeCommandEncoder> enc_w = commands.begin(MTLDispatchTypeSerial, kStageAccum);
            if (!enc_w) return false;
            dispatch_sw_all280(enc_w, w, st->buf_p[0]);
            [enc_w endEncoding];
        }
    }
    return true;
}

/* Helper to allocate all extra scratch buffers matching FastMMPlan byte-for-byte */
static bool allocate_plan_scratch(
    FastMMWorkspace &workspace, SmirnovMetalState *st, const FastMMPlan &plan,
    uint64_t &extra_bytes_out)
{
    extra_bytes_out = 0;
    for (int i = 0; i < plan.u_banks; ++i) {
        if (!workspace.alloc_bytes(st->buf_u[i], (size_t)plan.u_bank_bytes, extra_bytes_out)) {
            return false;
        }
    }
    for (int i = 0; i < plan.v_banks; ++i) {
        size_t sz = (size_t)plan.v_bank_bytes;
        if (i == 0 && plan.algo == OZAKI_FASTMM_ALGO_SMIRNOV && plan.slice0_use_wino &&
            !plan.slice0_suboffset_u && plan.slice0_single_t &&
            plan.u_banks >= 2 && plan.v_banks >= 2 && plan.p_banks >= 1) {
            const size_t wt = (size_t)std::max<uint64_t>((uint64_t)plan.n2 * (uint64_t)plan.k2, 256ULL);
            if (wt > sz) sz = wt;
        }
        if (!workspace.alloc_bytes(st->buf_v[i], sz, extra_bytes_out)) return false;
    }
    for (int i = 0; i < plan.p_banks; ++i) {
        size_t sz = (size_t)plan.p_bank_bytes;
        if (i == 0 && plan.algo == OZAKI_FASTMM_ALGO_SMIRNOV && plan.slice0_use_wino &&
            !plan.slice0_suboffset_u &&
            plan.u_banks >= 2 && plan.v_banks >= 2 && plan.p_banks >= 1) {
            const size_t wtmp = (size_t)std::max<uint64_t>((uint64_t)plan.m2 * (uint64_t)plan.n2, 256ULL);
            if (wtmp > sz) sz = wtmp;
        }
        if (!workspace.alloc_bytes(st->buf_p[i], sz, extra_bytes_out)) return false;
    }
    for (int i = 0; i < plan.wino_s_banks; ++i) {
        if (!workspace.alloc_bytes(st->buf_wino_s[i], (size_t)plan.wino_s_bytes, extra_bytes_out)) {
            return false;
        }
    }
    for (int i = 0; i < plan.wino_t_banks; ++i) {
        if (!workspace.alloc_bytes(st->buf_wino_t[i], (size_t)plan.wino_t_bytes, extra_bytes_out)) {
            return false;
        }
    }
    if (plan.wino_tmp_bytes > 0 &&
        !workspace.alloc_bytes(st->buf_wino_tmp, (size_t)plan.wino_tmp_bytes, extra_bytes_out)) {
        return false;
    }
    if (plan.wino_qacc_bytes > 0 &&
        !workspace.alloc_bytes(st->buf_wino_qacc, (size_t)plan.wino_qacc_bytes, extra_bytes_out)) {
        return false;
    }
    return true;
}

/* ============================================================================
 * GPU-Accelerated Z2M Scaling + Fused Encode (mirrors ozaki_metal_zgemm.mm)
 * ============================================================================ */
static void fill_z2m_fused_se_params(
    int rows, int cols, int rows_pad, int cols_pad, int s,
    uint32_t vec_stride, uint32_t elem_stride, double log2_budget,
    uint32_t tg_threads, ozaki_mtl_z2m_fused_se_params_t &out)
{
    memset(&out, 0, sizeof(out));
    out.rows = rows;
    out.cols = cols;
    out.rows_pad = rows_pad;
    out.cols_pad = cols_pad;
    out.s = s;
    out.conj_flag = 0u;
    out.vec_stride = vec_stride;
    out.elem_stride = elem_stride;
    out.imbalance_delta_bits = 0;
    out.row_offset = 0u;
    out.total_rows = (uint32_t)rows;

    const double half_budget = 0.5 * log2_budget;
    const int32_t half_int = (int32_t)std::floor(half_budget);
    const float half_frac = (float)(half_budget - (double)half_int);
    const uint32_t terms_bound = 2u * (((uint32_t)cols + tg_threads - 1u) / tg_threads) + 16u;
    const double gpu_rel_margin = 0x1p-21 * ((double)terms_bound + 16.0);
    const double host_margin = 0x1p-46 * (2.0 * (double)cols) + 0x1p-32;
    const bool allow_gpu = (gpu_rel_margin < 0.25);

    float inv_minus = 1.0f, inv_plus = 1.0f;
    if (allow_gpu) {
        inv_minus = std::nextafterf(std::nextafterf((float)(1.0 / (1.0 - gpu_rel_margin)), INFINITY), INFINITY);
        inv_plus  = std::nextafterf(std::nextafterf((float)(1.0 / (1.0 + gpu_rel_margin)), 0.0f), 0.0f);
    }
    const double max_ns_d = 8.0 * (double)cols;
    float max_ns_f = (float)max_ns_d;
    if ((double)max_ns_f > max_ns_d) max_ns_f = std::nextafterf(max_ns_f, 0.0f);

    out.allow_gpu_accept = allow_gpu ? 1u : 0u;
    out.half_budget_int = half_int;
    out.half_budget_frac = half_frac;
    out.inv_one_minus_margin = inv_minus;
    out.inv_one_plus_margin = inv_plus;
    out.fp32_margin = (float)(host_margin + 0x1p-20);
    out.max_norm_square = max_ns_f;
}

static void fill_z2m_col_params(
    int vectors, int length, uint32_t vec_stride, uint32_t elem_stride, double log2_budget,
    ozaki_mtl_z2m_col_chunk_params_t &cp, ozaki_mtl_z2m_col_reduce_params_t &rp)
{
    uint32_t chunk_k = 256u;
    if ((uint32_t)length > 16384u) {
        chunk_k = (((uint32_t)length + 63u) / 64u + 31u) & ~31u;
    }
    uint32_t chunks = ((uint32_t)length + chunk_k - 1u) / chunk_k;
    if (chunks == 0u) chunks = 1u;
    const uint32_t terms_bound = 2u * ((chunk_k + 7u) / 8u) + 8u + chunks;

    memset(&cp, 0, sizeof(cp));
    cp.vectors = (uint32_t)vectors;
    cp.length = (uint32_t)length;
    cp.vec_stride = vec_stride;
    cp.elem_stride = elem_stride;
    cp.chunk_k = chunk_k;
    cp.chunks = chunks;

    memset(&rp, 0, sizeof(rp));
    rp.vectors = (uint32_t)vectors;
    rp.chunks = chunks;
    rp.imbalance_delta_bits = 0;

    const double half_budget = 0.5 * log2_budget;
    const int32_t half_int = (int32_t)std::floor(half_budget);
    const float half_frac = (float)(half_budget - (double)half_int);
    const double gpu_rel_margin = 0x1p-21 * ((double)terms_bound + 16.0);
    const double host_margin = 0x1p-46 * (2.0 * (double)length) + 0x1p-32;
    const bool allow_gpu = (gpu_rel_margin < 0.25);

    float inv_minus = 1.0f, inv_plus = 1.0f;
    if (allow_gpu) {
        inv_minus = std::nextafterf(std::nextafterf((float)(1.0 / (1.0 - gpu_rel_margin)), INFINITY), INFINITY);
        inv_plus  = std::nextafterf(std::nextafterf((float)(1.0 / (1.0 + gpu_rel_margin)), 0.0f), 0.0f);
    }
    const double max_ns_d = 8.0 * (double)length;
    float max_ns_f = (float)max_ns_d;
    if ((double)max_ns_f > max_ns_d) max_ns_f = std::nextafterf(max_ns_f, 0.0f);

    rp.allow_gpu_accept = allow_gpu ? 1u : 0u;
    rp.half_budget_int = half_int;
    rp.half_budget_frac = half_frac;
    rp.inv_one_minus_margin = inv_minus;
    rp.inv_one_plus_margin = inv_plus;
    rp.fp32_margin = (float)(host_margin + 0x1p-20);
    rp.max_norm_square = max_ns_f;
}

static bool alloc_z2m_scale_buffers(
    FastMMWorkspace &workspace, SmirnovMetalState *st, int M, int N, int K,
    uint64_t &total_ws_bytes)
{
    const uint32_t chunks = z2m_col_chunks_for_k(K);
    const uint64_t saved_ws = total_ws_bytes;
    if (!workspace.alloc(st->buf_z2m_status, sizeof(uint32_t), {4}, total_ws_bytes) ||
        !workspace.alloc(st->buf_z2m_scan_a, sizeof(ozaki_mtl_z2m_scale_stats_t), {M}, total_ws_bytes) ||
        !workspace.alloc(st->buf_z2m_scan_b, sizeof(ozaki_mtl_z2m_scale_stats_t), {N}, total_ws_bytes) ||
        !workspace.alloc(st->buf_z2m_col_partials, sizeof(ozaki_mtl_z2m_col_partial_t),
                         {N, (int)chunks}, total_ws_bytes)) {
        workspace.release_slot(st->buf_z2m_status);
        workspace.release_slot(st->buf_z2m_scan_a);
        workspace.release_slot(st->buf_z2m_scan_b);
        workspace.release_slot(st->buf_z2m_col_partials);
        total_ws_bytes = saved_ws;
        return false;
    }
    return true;
}

/* Returns 0 on GPU-ready (A_mod & B_mod already encoded!), 1 on non-finite, 2 on ambiguous/fallback, -2/-3 on error */
static int try_gpu_z2m_scale_and_encode(
    SmirnovMetalState *st, const ozaki_metal_zgemm_runtime_t &rt,
    int M, int N, int K, int M_pad, int N_pad, int K_pad, int eff_s,
    id<MTLBuffer> buf_A, uint32_t a_vec_stride,
    id<MTLBuffer> buf_B, uint32_t b_elem_stride,
    id<MTLBuffer> buf_C, uint32_t c_row_stride, bool check_c_finite,
    const ozaki_mtl_z2m_moduli_buf_t &mbuf, double log2_budget,
    double &out_gpu_ms)
{
    if (!st->pso_z2m_fused_256 || !st->pso_z2m_fused_128 ||
        !st->pso_z2m_col_chunked || !st->pso_z2m_col_reduce ||
        !st->pso_z2m_enc_trans_guarded || !st->pso_z2m_check_finite) {
        return 2;
    }
    const uint32_t tg_threads = (st->pso_z2m_fused_256.maxTotalThreadsPerThreadgroup >= 256u) ? 256u : 128u;
    id<MTLComputePipelineState> pso_fused = (tg_threads == 256u) ? st->pso_z2m_fused_256 : st->pso_z2m_fused_128;
    if (!pso_fused || pso_fused.maxTotalThreadsPerThreadgroup < tg_threads ||
        st->pso_z2m_col_chunked.maxTotalThreadsPerThreadgroup < 256u ||
        st->pso_z2m_enc_trans_guarded.maxTotalThreadsPerThreadgroup < 256u) {
        return 2;
    }
    if (!st->buf_z2m_status || !st->buf_z2m_scan_a ||
        !st->buf_z2m_scan_b || !st->buf_z2m_col_partials) {
        return 2;
    }

    ozaki_mtl_z2m_fused_se_params_t fa = {};
    fill_z2m_fused_se_params(M, K, M_pad, K_pad, eff_s, a_vec_stride, 1u, log2_budget, tg_threads, fa);

    ozaki_mtl_z2m_col_chunk_params_t ccb = {};
    ozaki_mtl_z2m_col_reduce_params_t crb = {};
    fill_z2m_col_params(N, K, 1u, b_elem_stride, log2_budget, ccb, crb);

    auto *status_ptr = static_cast<uint32_t *>(st->buf_z2m_status.contents);
    status_ptr[0] = 0u;
    status_ptr[1] = 0u;

    id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
    if (!cb) return -3;

    /* Pass 1: Coalesced column chunk scan of B */
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return -3;
        [enc setComputePipelineState:st->pso_z2m_col_chunked];
        [enc setBuffer:buf_B offset:0 atIndex:0];
        [enc setBuffer:st->buf_z2m_col_partials offset:0 atIndex:1];
        [enc setBytes:&ccb length:sizeof(ccb) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)ccb.vectors + 31u) / 32u,
                                              (NSUInteger)ccb.chunks, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [enc endEncoding];
    }
    /* Pass 2: Column reduce finalize for B -> buf_nu + status_flag */
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return -3;
        const NSUInteger tg = std::min<NSUInteger>(256, st->pso_z2m_col_reduce.maxTotalThreadsPerThreadgroup);
        [enc setComputePipelineState:st->pso_z2m_col_reduce];
        [enc setBuffer:st->buf_z2m_col_partials offset:0 atIndex:0];
        [enc setBuffer:st->buf_nu offset:0 atIndex:1];
        [enc setBuffer:st->buf_z2m_scan_b offset:0 atIndex:2];
        [enc setBuffer:st->buf_z2m_status offset:0 atIndex:3];
        [enc setBytes:&crb length:sizeof(crb) atIndex:4];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)crb.vectors, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
    }
    /* Pass 3: Concurrent fused_scale_encode(A) || encode_trans_guarded(B) || check_finite(C) */
    {
        MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
        cpd.dispatchType = MTLDispatchTypeConcurrent;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDescriptor:cpd];
        if (!enc) return -3;

        [enc setComputePipelineState:pso_fused];
        [enc setBuffer:buf_A offset:0 atIndex:0];
        [enc setBuffer:st->buf_mu offset:0 atIndex:1];
        [enc setBuffer:st->buf_z2m_scan_a offset:0 atIndex:2];
        [enc setBuffer:st->buf_a_mod offset:0 atIndex:3];
        [enc setBytes:&mbuf length:sizeof(mbuf) atIndex:4];
        [enc setBuffer:st->buf_z2m_status offset:0 atIndex:5];
        [enc setBytes:&fa length:sizeof(fa) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M_pad, 1, 1)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)tg_threads, 1, 1)];

        ozaki_mtl_z2m_encode_params_t ep_b = {};
        ep_b.rows = N; ep_b.cols = K; ep_b.rows_pad = N_pad; ep_b.cols_pad = K_pad;
        ep_b.s = eff_s; ep_b.conj_flag = 0u;
        ep_b.vec_stride = 1u; ep_b.elem_stride = b_elem_stride;
        ep_b.imbalance_delta_bits = 0; ep_b.row_offset = 0u; ep_b.total_rows = (uint32_t)N;
        [enc setComputePipelineState:st->pso_z2m_enc_trans_guarded];
        [enc setBuffer:buf_B offset:0 atIndex:0];
        [enc setBuffer:st->buf_nu offset:0 atIndex:1];
        [enc setBuffer:st->buf_b_mod offset:0 atIndex:2];
        [enc setBytes:&mbuf length:sizeof(mbuf) atIndex:3];
        [enc setBytes:&ep_b length:sizeof(ep_b) atIndex:4];
        [enc setBuffer:st->buf_z2m_status offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)K_pad + 63u) / 64u,
                                              ((NSUInteger)N_pad + 15u) / 16u, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        if (check_c_finite) {
            const ozaki_mtl_z2m_finite_params_t fp_c = {
                (uint32_t)M, (uint32_t)N, c_row_stride, 1u
            };
            [enc setComputePipelineState:st->pso_z2m_check_finite];
            [enc setBuffer:buf_C offset:0 atIndex:0];
            [enc setBuffer:st->buf_z2m_status offset:0 atIndex:1];
            [enc setBytes:&fp_c length:sizeof(fp_c) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(((NSUInteger)N + 3u) / 4u, (NSUInteger)M, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        }
        [enc endEncoding];
    }

    const double t0 = now_ms();
    [cb commit];
    [cb waitUntilCompleted];
    out_gpu_ms = now_ms() - t0;
    if (cb.status != MTLCommandBufferStatusCompleted) return -3;

    const uint32_t flag = status_ptr[0];
    if ((flag & OZ_ZFLAG_NONFINITE) != 0u) return 1;
    if ((flag & OZ_ZFLAG_AMBIGUOUS) != 0u) return 2;
    return 0;
}

/* Scale-only GPU scanner for Z2M Fused Winograd (ZERO A_mod/B_mod writes!).
 * Returns 0 on GPU shifts ready, 1 on non-finite, 2 on ambiguous/CPU fallback, -2/-3 on error. */
static int try_gpu_z2m_scale_only(
    SmirnovMetalState *st, const ozaki_metal_zgemm_runtime_t &rt,
    int M, int N, int K, int M_pad, int K_pad, int eff_s,
    id<MTLBuffer> buf_A, uint32_t a_vec_stride,
    id<MTLBuffer> buf_B, uint32_t b_elem_stride,
    id<MTLBuffer> buf_C, uint32_t c_row_stride, bool check_c_finite,
    double log2_budget, double &out_gpu_ms)
{
    if (!st->pso_z2m_scale_only_256 || !st->pso_z2m_scale_only_128 ||
        !st->pso_z2m_col_chunked || !st->pso_z2m_col_reduce ||
        !st->pso_z2m_check_finite) {
        return 2;
    }
    const uint32_t tg_threads =
        (st->pso_z2m_scale_only_256.maxTotalThreadsPerThreadgroup >= 256u) ? 256u : 128u;
    id<MTLComputePipelineState> pso_scale_a =
        (tg_threads == 256u) ? st->pso_z2m_scale_only_256 : st->pso_z2m_scale_only_128;
    if (!pso_scale_a || pso_scale_a.maxTotalThreadsPerThreadgroup < tg_threads ||
        st->pso_z2m_col_chunked.maxTotalThreadsPerThreadgroup < 256u) {
        return 2;
    }
    if (!st->buf_z2m_status || !st->buf_z2m_scan_a ||
        !st->buf_z2m_scan_b || !st->buf_z2m_col_partials) {
        return 2;
    }

    ozaki_mtl_z2m_fused_se_params_t fa = {};
    fill_z2m_fused_se_params(M, K, M_pad, K_pad, eff_s, a_vec_stride, 1u, log2_budget, tg_threads, fa);

    ozaki_mtl_z2m_col_chunk_params_t ccb = {};
    ozaki_mtl_z2m_col_reduce_params_t crb = {};
    fill_z2m_col_params(N, K, 1u, b_elem_stride, log2_budget, ccb, crb);

    auto *status_ptr = static_cast<uint32_t *>(st->buf_z2m_status.contents);
    status_ptr[0] = 0u;
    status_ptr[1] = 0u;

    id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
    if (!cb) return -3;

    /* Pass 1 (Concurrent): Row scale-only A || Col chunk scan B || Check finite C */
    {
        MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
        cpd.dispatchType = MTLDispatchTypeConcurrent;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDescriptor:cpd];
        if (!enc) return -3;

        [enc setComputePipelineState:pso_scale_a];
        [enc setBuffer:buf_A offset:0 atIndex:0];
        [enc setBuffer:st->buf_mu offset:0 atIndex:1];
        [enc setBuffer:st->buf_z2m_scan_a offset:0 atIndex:2];
        [enc setBuffer:st->buf_z2m_status offset:0 atIndex:3];
        [enc setBytes:&fa length:sizeof(fa) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)tg_threads, 1, 1)];

        [enc setComputePipelineState:st->pso_z2m_col_chunked];
        [enc setBuffer:buf_B offset:0 atIndex:0];
        [enc setBuffer:st->buf_z2m_col_partials offset:0 atIndex:1];
        [enc setBytes:&ccb length:sizeof(ccb) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)ccb.vectors + 31u) / 32u,
                                              (NSUInteger)ccb.chunks, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        if (check_c_finite) {
            const ozaki_mtl_z2m_finite_params_t fp_c = {
                (uint32_t)M, (uint32_t)N, c_row_stride, 1u
            };
            [enc setComputePipelineState:st->pso_z2m_check_finite];
            [enc setBuffer:buf_C offset:0 atIndex:0];
            [enc setBuffer:st->buf_z2m_status offset:0 atIndex:1];
            [enc setBytes:&fp_c length:sizeof(fp_c) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(((NSUInteger)N + 3u) / 4u, (NSUInteger)M, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        }
        [enc endEncoding];
    }
    /* Pass 2: Col reduce finalize for B -> buf_nu + status_flag */
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return -3;
        const NSUInteger tg = std::min<NSUInteger>(256, st->pso_z2m_col_reduce.maxTotalThreadsPerThreadgroup);
        [enc setComputePipelineState:st->pso_z2m_col_reduce];
        [enc setBuffer:st->buf_z2m_col_partials offset:0 atIndex:0];
        [enc setBuffer:st->buf_nu offset:0 atIndex:1];
        [enc setBuffer:st->buf_z2m_scan_b offset:0 atIndex:2];
        [enc setBuffer:st->buf_z2m_status offset:0 atIndex:3];
        [enc setBytes:&crb length:sizeof(crb) atIndex:4];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)crb.vectors, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
    }

    const double t0 = now_ms();
    [cb commit];
    [cb waitUntilCompleted];
    out_gpu_ms = now_ms() - t0;
    if (cb.status != MTLCommandBufferStatusCompleted) return -3;

    const uint32_t flag = status_ptr[0];
    if ((flag & OZ_ZFLAG_NONFINITE) != 0u) return 1;
    if ((flag & OZ_ZFLAG_AMBIGUOUS) != 0u) return 2;
    return 0;
}

static bool encode_real_crt_tile_cb(
    const SmirnovMetalState *st,
    FastMMCommands &commands,
    int M, int N, int eff_s,
    id<MTLBuffer> buf_c_rem,
    id<MTLBuffer> buf_mu, size_t mu_byte_off,
    id<MTLBuffer> buf_nu, size_t nu_byte_off,
    id<MTLBuffer> buf_C, size_t c_byte_off, uint32_t c_row_stride,
    const ozaki_moduli_table_t &table,
    const ozaki_alpha_decomp_t &alpha_dec, double beta)
{
    ozaki_mtl_crt_params_t cp = {};
    ozaki_mtl_fill_crt_params(&table, M, N, &cp);
    ozaki_mtl_crt_epilogue_t ep = {};
    ozaki_mtl_fill_crt_epilogue(alpha_dec, beta, c_row_stride, 1u, ep);

    id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeSerial, kStageCrt);
    if (!enc) return false;

    const bool vec4_aligned = ((N & 3) == 0 && (nu_byte_off & 15u) == 0u);
    const bool fast_vec4_ok =
        vec4_aligned && alpha_dec.kind == OZAKI_ALPHA_ONE && ep.beta_kind == 0 &&
        c_row_stride == (uint32_t)N;
    id<MTLComputePipelineState> fast_pso = nil;
    if (fast_vec4_ok) {
        if (eff_s == 14) fast_pso = st->pso_crt_const_vec4_s14;
        else if (eff_s == 16) fast_pso = st->pso_crt_const_vec4_s16;
    }
    if (fast_pso) {
        const NSUInteger n4 = (NSUInteger)(N >> 2);
        [enc setComputePipelineState:fast_pso];
        [enc setBuffer:buf_c_rem offset:0 atIndex:0];
        [enc setBuffer:buf_mu offset:mu_byte_off atIndex:1];
        [enc setBuffer:buf_nu offset:nu_byte_off atIndex:2];
        [enc setBuffer:buf_C offset:c_byte_off atIndex:3];
        [enc setBytes:&cp length:sizeof(cp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((n4 + 31u) / 32u,
                                              ((NSUInteger)M + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    } else {
        id<MTLComputePipelineState> fast_ep_pso = nil;
        if (vec4_aligned) {
            if (eff_s == 14) fast_ep_pso = st->pso_crt_const_vec4_ep_s14;
            else if (eff_s == 16) fast_ep_pso = st->pso_crt_const_vec4_ep_s16;
        }
        if (fast_ep_pso) {
            const NSUInteger n4 = (NSUInteger)(N >> 2);
            [enc setComputePipelineState:fast_ep_pso];
            [enc setBuffer:buf_c_rem offset:0 atIndex:0];
            [enc setBuffer:buf_mu offset:mu_byte_off atIndex:1];
            [enc setBuffer:buf_nu offset:nu_byte_off atIndex:2];
            [enc setBuffer:buf_C offset:c_byte_off atIndex:3];
            [enc setBytes:&cp length:sizeof(cp) atIndex:4];
            [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((n4 + 31u) / 32u,
                                                  ((NSUInteger)M + 3u) / 4u, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else {
            [enc setComputePipelineState:st->pso_crt_epilogue];
            [enc setBuffer:buf_c_rem offset:0 atIndex:0];
            [enc setBuffer:buf_mu offset:mu_byte_off atIndex:1];
            [enc setBuffer:buf_nu offset:nu_byte_off atIndex:2];
            [enc setBuffer:buf_C offset:c_byte_off atIndex:3];
            [enc setBytes:&cp length:sizeof(cp) atIndex:4];
            [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)N + 15u) / 16u,
                                                  ((NSUInteger)M + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        }
    }
    [enc endEncoding];
    return true;
}

static bool encode_z2m_crt_tile_cb(
    const SmirnovMetalState *st,
    FastMMCommands &commands,
    int M, int N, int eff_s,
    id<MTLBuffer> buf_c_rem,
    id<MTLBuffer> buf_mu, size_t mu_byte_off,
    id<MTLBuffer> buf_nu, size_t nu_byte_off,
    id<MTLBuffer> buf_C, size_t c_byte_off, uint32_t c_row_stride,
    const ozaki_z2m_moduli_table_t &ztbl,
    const ozaki_alpha_decomp_t &ar_dec, const ozaki_alpha_decomp_t &ai_dec,
    ozaki_complex64_t beta)
{
    ozaki_mtl_z2m_crt_params_t cp = {};
    fill_z2m_crt_params(&ztbl, M, N, &cp);
    ozaki_mtl_z2m_epilogue_t ep = {};
    fill_z2m_epilogue(ar_dec, ai_dec, beta, c_row_stride, 1u, ep);

    id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeSerial, kStageCrt);
    if (!enc) return false;

    const bool fast_z_vec2_ok =
        (ar_dec.kind == OZAKI_ALPHA_ONE && ai_dec.kind == OZAKI_ALPHA_ZERO &&
         ep.beta_kind == 0 && (N & 1) == 0 && (nu_byte_off & 7u) == 0u);
    id<MTLComputePipelineState> fast_z_pso = nil;
    if (fast_z_vec2_ok) {
        if (eff_s == 15) fast_z_pso = st->pso_z2m_crt_fast_vec2_s15;
        else if (eff_s == 16) fast_z_pso = st->pso_z2m_crt_fast_vec2_s16;
        else if (eff_s == 18) fast_z_pso = st->pso_z2m_crt_fast_vec2_s18;
    }
    if (fast_z_pso) {
        const NSUInteger n2 = (NSUInteger)(N >> 1);
        [enc setComputePipelineState:fast_z_pso];
        [enc setBuffer:buf_c_rem offset:0 atIndex:0];
        [enc setBuffer:buf_mu offset:mu_byte_off atIndex:1];
        [enc setBuffer:buf_nu offset:nu_byte_off atIndex:2];
        [enc setBuffer:buf_C offset:c_byte_off atIndex:3];
        [enc setBytes:&cp length:sizeof(cp) atIndex:4];
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((n2 + 31u) / 32u,
                                              ((NSUInteger)M + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    } else {
        [enc setComputePipelineState:st->pso_z2m_crt_epilogue];
        [enc setBuffer:buf_c_rem offset:0 atIndex:0];
        [enc setBuffer:buf_mu offset:mu_byte_off atIndex:1];
        [enc setBuffer:buf_nu offset:nu_byte_off atIndex:2];
        [enc setBuffer:buf_C offset:c_byte_off atIndex:3];
        [enc setBytes:&cp length:sizeof(cp) atIndex:4];
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)N + 15u) / 16u,
                                              ((NSUInteger)M + 15u) / 16u, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    [enc endEncoding];
    return true;
}

static int compute_z2m_shifts_cpu(
    int M, int N, int K,
    const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    const ozaki_complex64_t *C, int ldc,
    bool check_c_finite, double log2_budget,
    int32_t *mu_ptr, int32_t *nu_ptr)
{
    if (check_c_finite && !all_finite_z64_strided(M, N, C, ldc)) return -1;

    __block int32_t nf_flag = 0;

    const int a_chunks = (M >= 64) ? ceil_div_i(M, 32) : 1;
    ozaki_cpu_dispatch_apply((size_t)a_chunks, ^(size_t cidx) {
        const int i0 = (int)cidx * ((M >= 64) ? 32 : M);
        const int i1 = std::min(M, i0 + ((M >= 64) ? 32 : M));
        for (int i = i0; i < i1; ++i) {
            const ozaki_complex64_t *row = A + (size_t)i * (size_t)lda;
            double amax = 0.0;
            for (int k = 0; k < K; ++k) {
                const double re = row[k].re, im = row[k].im;
                if (!std::isfinite(re) || !std::isfinite(im)) {
                    __atomic_store_n(&nf_flag, 1, __ATOMIC_RELAXED);
                    return;
                }
                const double ar = std::fabs(re), ai = std::fabs(im);
                if (ar > amax) amax = ar;
                if (ai > amax) amax = ai;
            }
            if (amax == 0.0) {
                mu_ptr[i] = 0;
            } else {
                double sum_sq = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double rr = row[k].re / amax;
                    const double ri = row[k].im / amax;
                    sum_sq += rr * rr + ri * ri;
                }
                mu_ptr[i] = (int32_t)std::floor(
                    0.5 * log2_budget - (std::log2(amax) + 0.5 * std::log2(sum_sq)));
            }
        }
    });
    if (__atomic_load_n(&nf_flag, __ATOMIC_RELAXED) != 0) return -1;

    const int b_chunks = (N >= 64) ? ceil_div_i(N, 64) : 1;
    ozaki_cpu_dispatch_apply((size_t)b_chunks, ^(size_t cidx) {
        const int j0 = (int)cidx * ((N >= 64) ? 64 : N);
        const int j1 = std::min(N, j0 + ((N >= 64) ? 64 : N));
        const int w = j1 - j0;
        double amax[64], sum_sq[64];
        for (int t = 0; t < w; ++t) { amax[t] = 0.0; sum_sq[t] = 0.0; }
        for (int k = 0; k < K; ++k) {
            const ozaki_complex64_t *brow = B + (size_t)k * (size_t)ldb + (size_t)j0;
            for (int t = 0; t < w; ++t) {
                const double re = brow[t].re, im = brow[t].im;
                if (!std::isfinite(re) || !std::isfinite(im)) {
                    __atomic_store_n(&nf_flag, 1, __ATOMIC_RELAXED);
                    return;
                }
                const double ar = std::fabs(re), ai = std::fabs(im);
                if (ar > amax[t]) amax[t] = ar;
                if (ai > amax[t]) amax[t] = ai;
            }
        }
        for (int k = 0; k < K; ++k) {
            const ozaki_complex64_t *brow = B + (size_t)k * (size_t)ldb + (size_t)j0;
            for (int t = 0; t < w; ++t) {
                const double am = amax[t];
                if (am != 0.0) {
                    const double rr = brow[t].re / am;
                    const double ri = brow[t].im / am;
                    sum_sq[t] += rr * rr + ri * ri;
                }
            }
        }
        for (int t = 0; t < w; ++t) {
            if (amax[t] == 0.0) {
                nu_ptr[j0 + t] = 0;
            } else {
                nu_ptr[j0 + t] = (int32_t)std::floor(
                    0.5 * log2_budget - (std::log2(amax[t]) + 0.5 * std::log2(sum_sq[t])));
            }
        }
    });
    if (__atomic_load_n(&nf_flag, __ATOMIC_RELAXED) != 0) return -1;
    return 0;
}

static int run_fastmm_tier2_real(
    SmirnovMetalState *st,
    const ozaki_metal_zgemm_runtime_t &rt,
    FastMMWorkspace &workspace,
    const FastMMTier2Config &cfg,
    int M, int N, int K,
    const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc,
    id<MTLBuffer> nocopy_A, id<MTLBuffer> nocopy_B, id<MTLBuffer> nocopy_C,
    int eff_s, int safe_k_block,
    bool slice_commands, uint64_t ws_limit,
    const ozaki_moduli_table_t &table,
    const ozaki_alpha_decomp_t &alpha_dec,
    double t_start,
    ozaki_smirnov_info_t *out_info)
{
    uint64_t total_ws_bytes = 0;
    if (!nocopy_A && !workspace.alloc(st->buf_stage_a, sizeof(double), {cfg.bm, cfg.bk}, total_ws_bytes)) {
        return -2;
    }
    if (!nocopy_B && !workspace.alloc(st->buf_stage_b, sizeof(double), {cfg.bk, cfg.bn}, total_ws_bytes)) {
        return -2;
    }
    if (!nocopy_C && !workspace.alloc(st->buf_stage_c, sizeof(double), {cfg.bm, cfg.bn}, total_ws_bytes)) {
        return -2;
    }
    if (!workspace.alloc(st->buf_mu, sizeof(int32_t), {M}, total_ws_bytes) ||
        !workspace.alloc(st->buf_nu, sizeof(int32_t), {N}, total_ws_bytes) ||
        !workspace.alloc(st->buf_moduli, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}, total_ws_bytes) ||
        !workspace.alloc(st->buf_moduli_rep, sizeof(uint32_t), {eff_s * 7}, total_ws_bytes) ||
        !workspace.alloc(st->buf_c_rem, 1, {eff_s, cfg.bm, cfg.bn}, total_ws_bytes)) {
        return -2;
    }

    uint64_t extra_scratch_bytes = 0;
    if (!allocate_plan_scratch(workspace, st, cfg.tile_plan, extra_scratch_bytes)) {
        return -2;
    }
    total_ws_bytes += extra_scratch_bytes;

    const uint64_t gpu_sc_est = estimate_real_gpu_scale_scratch_bytes(
        M, N, K, beta != 0.0 && nocopy_C != nil);
    const bool allow_gpu_scale =
        st->scaling && nocopy_A && nocopy_B && workspace.prepare_for_real_scaling(gpu_sc_est);
    workspace.mark_data_committed();

    auto *mod_u32 = static_cast<uint32_t *>(st->buf_moduli.contents);
    auto *rep = static_cast<uint32_t *>(st->buf_moduli_rep.contents);
    for (int t = 0; t < eff_s; ++t) {
        const uint32_t mt = (uint32_t)table.m[t];
        mod_u32[t] = mt;
        for (int slot = 0; slot < 7; ++slot) {
            rep[t * 7 + slot] = mt;
        }
    }

    /* Global FAST scaling + pre-write non-finite guard on full (A, B, C) BEFORE any write to C */
    const double t_scale0 = now_ms();
    auto *mu_host = static_cast<int32_t *>(st->buf_mu.contents);
    auto *nu_host = static_cast<int32_t *>(st->buf_nu.contents);
    bool scaled_ok = false;

    if (allow_gpu_scale) {
        if (beta != 0.0 && !nocopy_C && !all_finite_f64_strided(M, N, C, ldc)) {
            return -1;
        }
        const ozaki_metal_strided_view a_view = {nocopy_A, 0, (uint32_t)lda, 1u};
        const ozaki_metal_strided_view b_view = {nocopy_B, 0, 1u, (uint32_t)ldb};
        const ozaki_metal_strided_view c_view = {nocopy_C, 0, (uint32_t)ldc, 1u};
        ozaki_metal_scaling_stats sstats = {};
        const int sc_rc = ozaki_metal_gpu_shifts_strided(
            st->scaling, rt.queue, rt.pso_gemm_raw_block,
            rt.tile_m, rt.tile_n, rt.tile_sg, safe_k_block,
            M, N, K, a_view, b_view,
            (beta != 0.0 && nocopy_C) ? &c_view : nullptr,
            &table, OZAKI_SCALE_FAST, mu_host, nu_host, &sstats);
        workspace.record_live_peak();
        if (ws_limit != UINT64_MAX) {
            ozaki_metal_scaling_trim(st->scaling);
        }
        if (sc_rc == OZAKI_METAL_SCALING_NONFINITE) return -1;
        if (sc_rc == OZAKI_METAL_SCALING_ERROR) return -3;
        if (sc_rc == OZAKI_METAL_SCALING_OK) scaled_ok = true;
    }
    if (!scaled_ok) {
        if (!all_finite_f64_strided(M, K, A, lda) ||
            !all_finite_f64_strided(K, N, B, ldb) ||
            (beta != 0.0 && !all_finite_f64_strided(M, N, C, ldc))) {
            return -1;
        }
        if (ozaki_compute_shifts_strided_finite(
                M, N, K, A, (size_t)lda, 1u, B, (size_t)ldb, 1u,
                &table, OZAKI_SCALE_FAST, mu_host, nu_host) != 0) {
            return -1;
        }
    }
    const double scale_wall_ms = now_ms() - t_scale0;

    if (out_info) {
        workspace.prepare_for_counters();
        ensure_profile_counters(st, ws_limit);
        workspace.record_live_peak();
    }
    FastMMCommands commands(rt, st, nil, slice_commands, out_info);

    const int tm = std::max(st->wino_tile_m, 32);
    const int tn = std::max(st->wino_tile_n, 32);
    const bool skew = resolve_skew_enabled();

    for (int m0 = 0; m0 < M; m0 += cfg.bm) {
        const int bm_cur = std::min(cfg.bm, M - m0);
        const size_t mu_off = (size_t)m0 * sizeof(int32_t);
        for (int n0 = 0; n0 < N; n0 += cfg.bn) {
            const int bn_cur = std::min(cfg.bn, N - n0);
            const size_t nu_off = (size_t)n0 * sizeof(int32_t);

            for (int k0 = 0; k0 < K; k0 += cfg.bk) {
                const int bk_cur = std::min(cfg.bk, K - k0);

                id<MTLBuffer> a_buf = nocopy_A;
                size_t a_off = ((size_t)m0 * (size_t)lda + (size_t)k0) * sizeof(double);
                uint32_t a_stride = (uint32_t)lda;
                if (!a_buf) {
                    a_buf = st->buf_stage_a;
                    a_off = 0u;
                    a_stride = (uint32_t)bk_cur;
                    auto *dst = static_cast<double *>(a_buf.contents);
                    if (lda == bk_cur && k0 == 0) {
                        memcpy(dst, A + (size_t)m0 * (size_t)lda,
                               (size_t)bm_cur * (size_t)bk_cur * sizeof(double));
                    } else {
                        for (int i = 0; i < bm_cur; ++i) {
                            memcpy(dst + (size_t)i * (size_t)bk_cur,
                                   A + (size_t)(m0 + i) * (size_t)lda + (size_t)k0,
                                   (size_t)bk_cur * sizeof(double));
                        }
                    }
                }

                id<MTLBuffer> b_buf = nocopy_B;
                size_t b_off = ((size_t)k0 * (size_t)ldb + (size_t)n0) * sizeof(double);
                uint32_t b_stride = (uint32_t)ldb;
                if (!b_buf) {
                    b_buf = st->buf_stage_b;
                    b_off = 0u;
                    b_stride = (uint32_t)bn_cur;
                    auto *dst = static_cast<double *>(b_buf.contents);
                    if (ldb == bn_cur && n0 == 0) {
                        memcpy(dst, B + (size_t)k0 * (size_t)ldb,
                               (size_t)bk_cur * (size_t)bn_cur * sizeof(double));
                    } else {
                        for (int k = 0; k < bk_cur; ++k) {
                            memcpy(dst + (size_t)k * (size_t)bn_cur,
                                   B + (size_t)(k0 + k) * (size_t)ldb + (size_t)n0,
                                   (size_t)bn_cur * sizeof(double));
                        }
                    }
                }

                FastMMPlan cur_plan = cfg.tile_plan;
                cur_plan.m2 = ozaki_mtl_round_up_i(ceil_div_i(bm_cur, 2), tm);
                cur_plan.n2 = ozaki_mtl_round_up_i(ceil_div_i(bn_cur, 2), tn);
                cur_plan.k2 = ozaki_mtl_round_up_i(ceil_div_i(bk_cur, 2), 32);
                cur_plan.M_pad = 2 * cur_plan.m2;
                cur_plan.N_pad = 2 * cur_plan.n2;
                cur_plan.K_pad = 2 * cur_plan.k2;
                cur_plan.u_plane_stride = skewed_plane_bytes((uint64_t)cur_plan.m2 * (uint64_t)cur_plan.k2, skew);
                cur_plan.v_plane_stride = skewed_plane_bytes((uint64_t)cur_plan.n2 * (uint64_t)cur_plan.k2, skew);
                cur_plan.p_plane_stride = skewed_plane_bytes((uint64_t)cur_plan.m2 * (uint64_t)cur_plan.n2, skew);

                if (!encode_winograd_fused_real_cb(
                        st, rt, commands, bm_cur, bn_cur, bk_cur, a_stride, b_stride,
                        cur_plan, eff_s, safe_k_block,
                        a_buf, b_buf, nil, st->buf_mu, st->buf_nu, st->buf_c_rem,
                        st->buf_moduli, st->buf_moduli_rep,
                        table, alpha_dec, beta, (uint32_t)bn_cur,
                        a_off, b_off, mu_off, nu_off, /*accum_c_rem=*/(k0 > 0))) {
                    return -3;
                }

                const bool has_more_k = (k0 + cfg.bk < K);
                if (((!nocopy_A || !nocopy_B) && has_more_k) || commands.near_counter_limit()) {
                    if (!commands.flush()) return -3;
                }
            }

            id<MTLBuffer> c_buf = nocopy_C;
            size_t c_off = ((size_t)m0 * (size_t)ldc + (size_t)n0) * sizeof(double);
            uint32_t c_stride = (uint32_t)ldc;
            if (!c_buf) {
                c_buf = st->buf_stage_c;
                c_off = 0u;
                c_stride = (uint32_t)bn_cur;
                if (beta != 0.0) {
                    auto *dst = static_cast<double *>(c_buf.contents);
                    if (ldc == bn_cur && n0 == 0) {
                        memcpy(dst, C + (size_t)m0 * (size_t)ldc,
                               (size_t)bm_cur * (size_t)bn_cur * sizeof(double));
                    } else {
                        for (int i = 0; i < bm_cur; ++i) {
                            memcpy(dst + (size_t)i * (size_t)bn_cur,
                                   C + (size_t)(m0 + i) * (size_t)ldc + (size_t)n0,
                                   (size_t)bn_cur * sizeof(double));
                        }
                    }
                }
            }

            if (!encode_real_crt_tile_cb(
                    st, commands, bm_cur, bn_cur, eff_s, st->buf_c_rem,
                    st->buf_mu, mu_off, st->buf_nu, nu_off,
                    c_buf, c_off, c_stride, table, alpha_dec, beta)) {
                return -3;
            }
            if (!commands.flush()) return -3;

            if (!nocopy_C) {
                const auto *src = static_cast<const double *>(st->buf_stage_c.contents);
                if (ldc == bn_cur && n0 == 0) {
                    memcpy(C + (size_t)m0 * (size_t)ldc, src,
                           (size_t)bm_cur * (size_t)bn_cur * sizeof(double));
                } else {
                    for (int i = 0; i < bm_cur; ++i) {
                        memcpy(C + (size_t)(m0 + i) * (size_t)ldc + (size_t)n0,
                               src + (size_t)i * (size_t)bn_cur,
                               (size_t)bn_cur * sizeof(double));
                    }
                }
            }
        }
    }

    if (out_info) {
        out_info->encode_ms += scale_wall_ms;
        out_info->total_ms = now_ms() - t_start;
        out_info->peak_scratch_bytes = extra_scratch_bytes;
        out_info->total_workspace_bytes = workspace.peak_live_bytes();
        out_info->algo_used = (int)OZAKI_FASTMM_ALGO_WINOGRAD;
        out_info->tensor_rank = 7;
        out_info->odd_slices_used = 0;
        out_info->standard_slices_used = 0;
        out_info->winograd_slices_used = eff_s;
        out_info->group_batch_slices = cfg.tile_plan.wave_slices;
    }
    return 0;
}

static int run_fastmm_tier2_z2m(
    SmirnovMetalState *st,
    const ozaki_metal_zgemm_runtime_t &rt,
    FastMMWorkspace &workspace,
    const FastMMTier2Config &cfg,
    int M, int N, int K,
    const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    id<MTLBuffer> nocopy_A, id<MTLBuffer> nocopy_B, id<MTLBuffer> nocopy_C,
    int eff_s, int safe_k_block,
    bool slice_commands, uint64_t ws_limit,
    uint64_t max_buf_bytes, double log2_budget,
    const ozaki_z2m_moduli_table_t &ztbl,
    const ozaki_alpha_decomp_t &ar_dec, const ozaki_alpha_decomp_t &ai_dec,
    double t_start,
    ozaki_smirnov_info_t *out_info)
{
    const int total_planes = 2 * eff_s;
    uint64_t total_ws_bytes = 0;
    if (!nocopy_A && !workspace.alloc(st->buf_stage_a, sizeof(ozaki_complex64_t), {cfg.bm, cfg.bk}, total_ws_bytes)) {
        return -2;
    }
    if (!nocopy_B && !workspace.alloc(st->buf_stage_b, sizeof(ozaki_complex64_t), {cfg.bk, cfg.bn}, total_ws_bytes)) {
        return -2;
    }
    if (!nocopy_C && !workspace.alloc(st->buf_stage_c, sizeof(ozaki_complex64_t), {cfg.bm, cfg.bn}, total_ws_bytes)) {
        return -2;
    }
    if (!workspace.alloc(st->buf_mu, sizeof(int32_t), {M}, total_ws_bytes) ||
        !workspace.alloc(st->buf_nu, sizeof(int32_t), {N}, total_ws_bytes) ||
        !workspace.alloc(st->buf_moduli, sizeof(uint32_t), {total_planes}, total_ws_bytes) ||
        !workspace.alloc(st->buf_z2m_moduli, sizeof(ozaki_mtl_z2m_moduli_buf_t), {1}, total_ws_bytes) ||
        !workspace.alloc(st->buf_moduli_rep, sizeof(uint32_t), {total_planes * 7}, total_ws_bytes) ||
        !workspace.alloc(st->buf_c_rem, 1, {total_planes, cfg.bm, cfg.bn}, total_ws_bytes)) {
        return -2;
    }

    uint64_t extra_scratch_bytes = 0;
    if (!allocate_plan_scratch(workspace, st, cfg.tile_plan, extra_scratch_bytes)) {
        return -2;
    }
    total_ws_bytes += extra_scratch_bytes;

    bool zsc_overflow = false;
    (void)estimate_z2m_scale_scratch_bytes(M, N, K, max_buf_bytes, zsc_overflow);
    bool allow_gpu_scale = (nocopy_A && nocopy_B && !zsc_overflow);
    if (allow_gpu_scale) {
        allow_gpu_scale = alloc_z2m_scale_buffers(workspace, st, M, N, K, total_ws_bytes);
    }
    workspace.mark_data_committed();

    ozaki_mtl_z2m_moduli_buf_t mbuf = {};
    auto *mod_u32 = static_cast<uint32_t *>(st->buf_moduli.contents);
    auto *rep = static_cast<uint32_t *>(st->buf_moduli_rep.contents);
    for (int t = 0; t < eff_s; ++t) {
        const uint32_t mt = (uint32_t)ztbl.m[t];
        mbuf.m[t] = mt;
        mbuf.r[t] = (uint32_t)ztbl.r[t];
        mod_u32[2 * t]     = mt;
        mod_u32[2 * t + 1] = mt;
        for (int slot = 0; slot < 7; ++slot) {
            rep[(2 * t) * 7 + slot]     = mt;
            rep[(2 * t + 1) * 7 + slot] = mt;
        }
    }
    memcpy(st->buf_z2m_moduli.contents, &mbuf, sizeof(mbuf));

    /* Global FAST scaling + pre-write non-finite guard on full (A, B, C) BEFORE any write to C */
    const bool check_c_finite = (beta.re != 0.0 || beta.im != 0.0);
    double pre_encode_ms = 0.0;
    bool scaled_ok = false;

    if (allow_gpu_scale) {
        if (check_c_finite && !nocopy_C && !all_finite_z64_strided(M, N, C, ldc)) {
            return -1;
        }
        const int sc_rc = try_gpu_z2m_scale_only(
            st, rt, M, N, K, ozaki_mtl_round_up_i(M, 32), ozaki_mtl_round_up_i(K, 32), eff_s,
            nocopy_A, (uint32_t)lda, nocopy_B, (uint32_t)ldb,
            nocopy_C, (uint32_t)ldc, check_c_finite && (nocopy_C != nil),
            log2_budget, pre_encode_ms);
        if (sc_rc == 1) return -1;
        if (sc_rc == -3) return -3;
        if (sc_rc == 0) scaled_ok = true;
    }
    if (!scaled_ok) {
        const double t_scale0 = now_ms();
        auto *mu_ptr = static_cast<int32_t *>(st->buf_mu.contents);
        auto *nu_ptr = static_cast<int32_t *>(st->buf_nu.contents);
        if (compute_z2m_shifts_cpu(M, N, K, A, lda, B, ldb, C, ldc,
                                   check_c_finite, log2_budget, mu_ptr, nu_ptr) != 0) {
            return -1;
        }
        pre_encode_ms += (now_ms() - t_scale0);
    }

    if (out_info) {
        workspace.prepare_for_counters();
        ensure_profile_counters(st, ws_limit);
        workspace.record_live_peak();
    }
    FastMMCommands commands(rt, st, nil, slice_commands, out_info);

    const int tm = std::max(st->wino_tile_m, 32);
    const int tn = std::max(st->wino_tile_n, 32);
    const bool skew = resolve_skew_enabled();

    for (int m0 = 0; m0 < M; m0 += cfg.bm) {
        const int bm_cur = std::min(cfg.bm, M - m0);
        const size_t mu_off = (size_t)m0 * sizeof(int32_t);
        for (int n0 = 0; n0 < N; n0 += cfg.bn) {
            const int bn_cur = std::min(cfg.bn, N - n0);
            const size_t nu_off = (size_t)n0 * sizeof(int32_t);

            for (int k0 = 0; k0 < K; k0 += cfg.bk) {
                const int bk_cur = std::min(cfg.bk, K - k0);

                id<MTLBuffer> a_buf = nocopy_A;
                size_t a_off = ((size_t)m0 * (size_t)lda + (size_t)k0) * sizeof(ozaki_complex64_t);
                uint32_t a_stride = (uint32_t)lda;
                if (!a_buf) {
                    a_buf = st->buf_stage_a;
                    a_off = 0u;
                    a_stride = (uint32_t)bk_cur;
                    auto *dst = static_cast<ozaki_complex64_t *>(a_buf.contents);
                    if (lda == bk_cur && k0 == 0) {
                        memcpy(dst, A + (size_t)m0 * (size_t)lda,
                               (size_t)bm_cur * (size_t)bk_cur * sizeof(ozaki_complex64_t));
                    } else {
                        for (int i = 0; i < bm_cur; ++i) {
                            memcpy(dst + (size_t)i * (size_t)bk_cur,
                                   A + (size_t)(m0 + i) * (size_t)lda + (size_t)k0,
                                   (size_t)bk_cur * sizeof(ozaki_complex64_t));
                        }
                    }
                }

                id<MTLBuffer> b_buf = nocopy_B;
                size_t b_off = ((size_t)k0 * (size_t)ldb + (size_t)n0) * sizeof(ozaki_complex64_t);
                uint32_t b_stride = (uint32_t)ldb;
                if (!b_buf) {
                    b_buf = st->buf_stage_b;
                    b_off = 0u;
                    b_stride = (uint32_t)bn_cur;
                    auto *dst = static_cast<ozaki_complex64_t *>(b_buf.contents);
                    if (ldb == bn_cur && n0 == 0) {
                        memcpy(dst, B + (size_t)k0 * (size_t)ldb,
                               (size_t)bk_cur * (size_t)bn_cur * sizeof(ozaki_complex64_t));
                    } else {
                        for (int k = 0; k < bk_cur; ++k) {
                            memcpy(dst + (size_t)k * (size_t)bn_cur,
                                   B + (size_t)(k0 + k) * (size_t)ldb + (size_t)n0,
                                   (size_t)bn_cur * sizeof(ozaki_complex64_t));
                        }
                    }
                }

                FastMMPlan cur_plan = cfg.tile_plan;
                cur_plan.m2 = ozaki_mtl_round_up_i(ceil_div_i(bm_cur, 2), tm);
                cur_plan.n2 = ozaki_mtl_round_up_i(ceil_div_i(bn_cur, 2), tn);
                cur_plan.k2 = ozaki_mtl_round_up_i(ceil_div_i(bk_cur, 2), 32);
                cur_plan.M_pad = 2 * cur_plan.m2;
                cur_plan.N_pad = 2 * cur_plan.n2;
                cur_plan.K_pad = 2 * cur_plan.k2;
                cur_plan.u_plane_stride = skewed_plane_bytes((uint64_t)cur_plan.m2 * (uint64_t)cur_plan.k2, skew);
                cur_plan.v_plane_stride = skewed_plane_bytes((uint64_t)cur_plan.n2 * (uint64_t)cur_plan.k2, skew);
                cur_plan.p_plane_stride = skewed_plane_bytes((uint64_t)cur_plan.m2 * (uint64_t)cur_plan.n2, skew);

                if (!encode_winograd_fused_z2m_cb(
                        st, rt, commands, bm_cur, bn_cur, bk_cur, a_stride, b_stride,
                        cur_plan, eff_s, safe_k_block,
                        a_buf, b_buf, nil, st->buf_mu, st->buf_nu, st->buf_c_rem,
                        st->buf_moduli, st->buf_moduli_rep, st->buf_z2m_moduli,
                        ztbl, ar_dec, ai_dec, beta, (uint32_t)bn_cur,
                        a_off, b_off, mu_off, nu_off, /*accum_c_rem=*/(k0 > 0))) {
                    return -3;
                }

                const bool has_more_k = (k0 + cfg.bk < K);
                if (((!nocopy_A || !nocopy_B) && has_more_k) || commands.near_counter_limit()) {
                    if (!commands.flush()) return -3;
                }
            }

            id<MTLBuffer> c_buf = nocopy_C;
            size_t c_off = ((size_t)m0 * (size_t)ldc + (size_t)n0) * sizeof(ozaki_complex64_t);
            uint32_t c_stride = (uint32_t)ldc;
            if (!c_buf) {
                c_buf = st->buf_stage_c;
                c_off = 0u;
                c_stride = (uint32_t)bn_cur;
                if (check_c_finite) {
                    auto *dst = static_cast<ozaki_complex64_t *>(c_buf.contents);
                    if (ldc == bn_cur && n0 == 0) {
                        memcpy(dst, C + (size_t)m0 * (size_t)ldc,
                               (size_t)bm_cur * (size_t)bn_cur * sizeof(ozaki_complex64_t));
                    } else {
                        for (int i = 0; i < bm_cur; ++i) {
                            memcpy(dst + (size_t)i * (size_t)bn_cur,
                                   C + (size_t)(m0 + i) * (size_t)ldc + (size_t)n0,
                                   (size_t)bn_cur * sizeof(ozaki_complex64_t));
                        }
                    }
                }
            }

            if (!encode_z2m_crt_tile_cb(
                    st, commands, bm_cur, bn_cur, eff_s, st->buf_c_rem,
                    st->buf_mu, mu_off, st->buf_nu, nu_off,
                    c_buf, c_off, c_stride, ztbl, ar_dec, ai_dec, beta)) {
                return -3;
            }
            if (!commands.flush()) return -3;

            if (!nocopy_C) {
                const auto *src = static_cast<const ozaki_complex64_t *>(st->buf_stage_c.contents);
                if (ldc == bn_cur && n0 == 0) {
                    memcpy(C + (size_t)m0 * (size_t)ldc, src,
                           (size_t)bm_cur * (size_t)bn_cur * sizeof(ozaki_complex64_t));
                } else {
                    for (int i = 0; i < bm_cur; ++i) {
                        memcpy(C + (size_t)(m0 + i) * (size_t)ldc + (size_t)n0,
                               src + (size_t)i * (size_t)bn_cur,
                               (size_t)bn_cur * sizeof(ozaki_complex64_t));
                    }
                }
            }
        }
    }

    if (out_info) {
        out_info->encode_ms += pre_encode_ms;
        out_info->total_ms = now_ms() - t_start;
        out_info->peak_scratch_bytes = extra_scratch_bytes;
        out_info->total_workspace_bytes = workspace.peak_live_bytes();
        out_info->algo_used = (int)OZAKI_FASTMM_ALGO_WINOGRAD;
        out_info->tensor_rank = 7;
        out_info->odd_slices_used = 0;
        out_info->standard_slices_used = 0;
        out_info->winograd_slices_used = total_planes;
        out_info->group_batch_slices = cfg.tile_plan.wave_slices;
    }
    return 0;
}

static int run_fastmm_tier1c_standard_real(
    ozaki_metal_ctx_t *ctx,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc,
    int eff_s, uint64_t ws_budget_bytes, double t_start,
    ozaki_smirnov_info_t *out_info)
{
    ozaki_metal_gemm_options_t opts = {};
    ozaki_metal_gemm_options_init(&opts);
    opts.s = eff_s;
    opts.scale_mode = OZAKI_SCALE_FAST;
    opts.crt_mode = OZAKI_CRT_LIMB16;
    opts.backend = OZAKI_BACKEND_METAL;

    ozaki_metal_gemm_info_t ginfo = {};
    const int rc = ozaki_metal_dgemm_blas_budgeted(
        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, &opts, ws_budget_bytes, &ginfo);
    if (rc == 0 && out_info) {
        out_info->total_ms = now_ms() - t_start;
        out_info->encode_ms = 0.0;
        out_info->uv_ms = 0.0;
        out_info->gemm_ms = (ginfo.profile.gemm_gpu_ms > 0.0)
            ? ginfo.profile.gemm_gpu_ms : ginfo.profile.gemm_wall_ms;
        out_info->accum_ms = 0.0;
        out_info->crt_ms = 0.0;
        out_info->peak_scratch_bytes = 0ULL;
        out_info->total_workspace_bytes =
            std::max(ginfo.profile.workspace_bytes, ginfo.profile.workspace_reserved_bytes);
        out_info->algo_used = (int)OZAKI_FASTMM_ALGO_AUTO;
        out_info->tensor_rank = 0;
        out_info->odd_slices_used = 0;
        out_info->standard_slices_used = eff_s;
        out_info->winograd_slices_used = 0;
        out_info->group_batch_slices = 0;
    }
    return rc;
}

static int run_fastmm_tier1c_standard_z2m(
    ozaki_metal_ctx_t *ctx,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    int eff_s, uint64_t ws_budget_bytes, double t_start,
    ozaki_smirnov_info_t *out_info)
{
    ozaki_metal_zgemm_options_t zopts = {};
    ozaki_zgemm_options_init(&zopts);
    zopts.s = eff_s;
    zopts.scale_mode = OZAKI_SCALE_FAST;
    zopts.crt_mode = OZAKI_CRT_LIMB16;
    zopts.backend = OZAKI_BACKEND_METAL;
    zopts.zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
    zopts.imbalance_delta_bits = 0;

    ozaki_metal_zgemm_info_t zinfo = {};
    const int rc = ozaki_metal_zgemm_blas_budgeted(
        ctx, OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, &zopts, ws_budget_bytes, &zinfo);
    if (rc == 0 && out_info) {
        out_info->total_ms = now_ms() - t_start;
        out_info->encode_ms = 0.0;
        out_info->uv_ms = 0.0;
        out_info->gemm_ms = (zinfo.profile.gemm_gpu_ms > 0.0)
            ? zinfo.profile.gemm_gpu_ms : zinfo.profile.gemm_wall_ms;
        out_info->accum_ms = 0.0;
        out_info->crt_ms = 0.0;
        out_info->peak_scratch_bytes = 0ULL;
        out_info->total_workspace_bytes =
            std::max(zinfo.profile.workspace_bytes, zinfo.profile.workspace_reserved_bytes);
        out_info->algo_used = (int)OZAKI_FASTMM_ALGO_AUTO;
        out_info->tensor_rank = 0;
        out_info->odd_slices_used = 0;
        out_info->standard_slices_used = 2 * eff_s;
        out_info->winograd_slices_used = 0;
        out_info->group_batch_slices = 0;
    }
    return rc;
}

enum class FastMMExecutionKind {
    Level0OrTier1,
    Tier2,
    DelegateStandard,
    OutOfMemory,
};

struct FastMMExecutionPlan {
    FastMMExecutionKind kind = FastMMExecutionKind::OutOfMemory;
    FastMMPlan plan = {};
    FastMMTier2Config tier2_cfg = {};
    bool use_gpu_z2m_scale = false;
    uint64_t extra_scratch_bytes = 0;
};

static uint64_t compute_fastmm_ts_reserve(const SmirnovMetalState *st, bool want_info) {
    if (!want_info) {
        /* Cold or warm calls with out_info == NULL never sample timestamps; any
         * retained counter_buf from prior profiled calls can be evicted when tight. */
        return 0ULL;
    }
    if (st && st->counter_cap > 0) {
        return (uint64_t)st->counter_cap * sizeof(MTLCounterResultTimestamp);
    }
    if (st && st->profile_counters_checked && !st->counter_buf) {
        return 0ULL;
    }
    return 4096ULL * sizeof(MTLCounterResultTimestamp);
}

static uint64_t compute_fastmm_plan_limit(uint64_t ws_limit, uint64_t ts_reserve) {
    if (ws_limit == UINT64_MAX) return UINT64_MAX;
    return (ws_limit > ts_reserve) ? (ws_limit - ts_reserve) : 0ULL;
}

static FastMMExecutionPlan select_fastmm_execution_plan(
    ozaki_fastmm_algo_t algo,
    int M, int N, int K, int eff_s, bool is_zgemm_2m,
    const ozaki_metal_zgemm_runtime_t &rt,
    int wino_tile_m, int wino_tile_n,
    ozaki_resource_profile_t profile,
    uint64_t recommended, uint64_t max_buf_bytes,
    uint64_t env_cap_bytes, int env_block_dim,
    bool need_stage_a, bool need_stage_b, bool need_stage_c,
    uint64_t plan_limit)
{
    FastMMExecutionPlan sel = {};
    const bool slice_commands = fastmm_slices_for_profile(profile, M, N, K);
    const bool allow_wino_escalation =
        (algo == OZAKI_FASTMM_ALGO_AUTO) ||
        (algo == OZAKI_FASTMM_ALGO_WINOGRAD && !user_forced_wino_fused_zero());
    const bool allow_small_test_blocks = (env_cap_bytes > 0ULL);
    const int safe_k_block = std::max(32, (rt.max_safe_k_block / 32) * 32);
    const int s_odd = is_zgemm_2m ? (2 * eff_s) : std::max(0, eff_s - 1);

    if (env_block_dim > 0 && allow_wino_escalation &&
        (M > env_block_dim || N > env_block_dim || K > env_block_dim)) {
        if (try_fit_tier2_block_dim(
                M, N, K, eff_s, env_block_dim, wino_tile_m, wino_tile_n,
                is_zgemm_2m, slice_commands,
                need_stage_a, need_stage_b, need_stage_c,
                plan_limit, max_buf_bytes, sel.tier2_cfg)) {
            sel.kind = FastMMExecutionKind::Tier2;
            sel.extra_scratch_bytes = sel.tier2_cfg.tile_plan.extra_bytes;
            return sel;
        }
    }

    /* Pass physical recommended working-set size (not profile-halved plan_limit)
     * into hardware-class algorithm/mode selection so balanced/background on 64 GiB+
     * Macs retain Level 0 Winograd Mode 1 instead of falling through to larger/slower
     * Smirnov; plan_limit below strictly enforces the profile/cap memory ceiling. */
    sel.plan = build_runtime_fastmm_plan(
        algo, M, N, K, s_odd, rt, wino_tile_m, wino_tile_n,
        safe_k_block, is_zgemm_2m, recommended, max_buf_bytes, slice_commands);

    bool level0_fits = false;
    if (is_zgemm_2m) {
        const FastMMBytesEstimate est0 = estimate_fastmm_bytes(
            sel.plan, M, N, K, eff_s, true,
            need_stage_a, need_stage_b, need_stage_c,
            true, max_buf_bytes);
        if (!est0.overflow && est0.total_bytes <= plan_limit) {
            level0_fits = true;
            sel.use_gpu_z2m_scale = true;
        } else {
            const FastMMBytesEstimate est0_cpu = estimate_fastmm_bytes(
                sel.plan, M, N, K, eff_s, true,
                need_stage_a, need_stage_b, need_stage_c,
                false, max_buf_bytes);
            if (!est0_cpu.overflow && est0_cpu.total_bytes <= plan_limit) {
                level0_fits = true;
                sel.use_gpu_z2m_scale = false;
            }
        }
    } else {
        const FastMMBytesEstimate est0 = estimate_fastmm_bytes(
            sel.plan, M, N, K, eff_s, false,
            need_stage_a, need_stage_b, need_stage_c,
            false, max_buf_bytes);
        level0_fits = (!est0.overflow && est0.total_bytes <= plan_limit);
    }

    if (level0_fits) {
        sel.kind = FastMMExecutionKind::Level0OrTier1;
        sel.extra_scratch_bytes = sel.plan.extra_bytes;
        return sel;
    }

    if (allow_wino_escalation) {
        bool gpu_z2m = false;
        if (try_build_winograd_tier1_plan(
                M, N, K, eff_s, wino_tile_m, wino_tile_n,
                is_zgemm_2m, slice_commands,
                need_stage_a, need_stage_b, need_stage_c,
                plan_limit, max_buf_bytes, sel.plan, gpu_z2m)) {
            sel.kind = FastMMExecutionKind::Level0OrTier1;
            sel.use_gpu_z2m_scale = is_zgemm_2m && gpu_z2m;
            sel.extra_scratch_bytes = sel.plan.extra_bytes;
            return sel;
        }
        if (try_build_fastmm_tier2_config(
                M, N, K, eff_s, wino_tile_m, wino_tile_n,
                is_zgemm_2m, slice_commands,
                need_stage_a, need_stage_b, need_stage_c,
                plan_limit, max_buf_bytes,
                allow_small_test_blocks, env_block_dim, sel.tier2_cfg)) {
            sel.kind = FastMMExecutionKind::Tier2;
            sel.extra_scratch_bytes = sel.tier2_cfg.tile_plan.extra_bytes;
            return sel;
        }
    } else if (sel.plan.algo == OZAKI_FASTMM_ALGO_SMIRNOV ||
               sel.plan.algo == OZAKI_FASTMM_ALGO_WINO_SMIRNOV) {
        bool gpu_z2m = false;
        if (try_build_lean_smirnov_plan(
                sel.plan.algo, M, N, K, eff_s,
                wino_tile_m, wino_tile_n, safe_k_block,
                is_zgemm_2m, need_stage_a, need_stage_b, need_stage_c,
                plan_limit, max_buf_bytes, sel.plan, gpu_z2m)) {
            sel.kind = FastMMExecutionKind::Level0OrTier1;
            sel.use_gpu_z2m_scale = is_zgemm_2m && gpu_z2m;
            sel.extra_scratch_bytes = sel.plan.extra_bytes;
            return sel;
        }
    }

    sel.kind = (algo == OZAKI_FASTMM_ALGO_AUTO)
        ? FastMMExecutionKind::DelegateStandard
        : FastMMExecutionKind::OutOfMemory;
    sel.extra_scratch_bytes = 0ULL;
    return sel;
}

} /* anonymous namespace */

extern "C" {

const char *ozaki_fastmm_algo_name(ozaki_fastmm_algo_t algo) {
    switch (algo) {
        case OZAKI_FASTMM_ALGO_AUTO:         return "auto";
        case OZAKI_FASTMM_ALGO_WINOGRAD:     return "winograd";
        case OZAKI_FASTMM_ALGO_SMIRNOV:      return "smirnov";
        case OZAKI_FASTMM_ALGO_WINO_SMIRNOV: return "wino_smirnov";
        default:                             return "unknown";
    }
}

void ozaki_smirnov_active_tile(
    const ozaki_metal_ctx_t *ctx, int *out_tile_m, int *out_tile_n)
{
    int tm = 32, tn = 32;
    ozaki_metal_zgemm_runtime_t rt = {};
    if (ctx && ozaki_metal_get_zgemm_runtime(ctx, &rt) == 0) {
        tm = std::max(rt.tile_m, 32);
        tn = std::max(rt.tile_n, 32);
    }
    if (out_tile_m) *out_tile_m = tm;
    if (out_tile_n) *out_tile_n = tn;
}

uint64_t ozaki_smirnov_estimate_extra_scratch_bytes(
    int M, int N, int K, int s, int tile_m, int tile_n, int is_zgemm_2m)
{
    if (M <= 0 || N <= 0 || K <= 0 || tile_m <= 0 || tile_n <= 0) return 0ULL;
    const int eff_s = (s == 0) ? (is_zgemm_2m ? 18 : 16) : s;
    const int s_odd = is_zgemm_2m ? (2 * eff_s) : std::max(0, eff_s - 1);
    const int apple10_hint = (tile_m >= 64 || tile_n >= 64) ? 1 : 0;
    const int safe_k_hint = apple10_hint ? 65536 : 1024;
    const uint64_t rec_ws_hint = 48ULL << 30;
    const uint64_t max_buf_hint = 32ULL << 30;
    const ozaki_fastmm_algo_t resolved = resolve_fastmm_algo(
        OZAKI_FASTMM_ALGO_SMIRNOV, M, N, K, s_odd, apple10_hint,
        is_zgemm_2m != 0, safe_k_hint, rec_ws_hint, max_buf_hint);
    const FastMMPlan pl = build_fastmm_plan(
        resolved, M, N, K, s_odd, tile_m, tile_n, tile_m, tile_n,
        safe_k_hint, apple10_hint, is_zgemm_2m != 0, rec_ws_hint, max_buf_hint);
    return pl.extra_bytes;
}

uint64_t ozaki_fastmm_estimate_extra_scratch_bytes_ctx(
    const ozaki_metal_ctx_t *ctx, int M, int N, int K, int s, int is_zgemm_2m,
    ozaki_fastmm_algo_t algo)
{
    if (!ctx || M <= 0 || N <= 0 || K <= 0) return 0ULL;
    if (algo < OZAKI_FASTMM_ALGO_AUTO || algo > OZAKI_FASTMM_ALGO_WINO_SMIRNOV) return 0ULL;
    const bool z2m = (is_zgemm_2m != 0);
    const int eff_s = (s == 0) ? (z2m ? 18 : 16) : s;
    const int max_s = z2m ? OZAKI_Z2M_MAX_MODULI : OZAKI_MAX_MODULI;
    if (eff_s < 1 || eff_s > max_s) return 0ULL;

    ozaki_metal_zgemm_runtime_t rt = {};
    if (ozaki_metal_get_zgemm_runtime(ctx, &rt) != 0) return 0ULL;
    int wtm = 32, wtn = 32, wsg = 1;
    resolve_wino_tile(rt, wtm, wtn, wsg);
    (void)wsg;

    const auto profile = ozaki_metal_resource_profile(ctx);
    const uint64_t recommended = rt.dev ? (uint64_t)rt.dev.recommendedMaxWorkingSetSize : 0ULL;
    const uint64_t max_buf_bytes = rt.dev ? (uint64_t)rt.dev.maxBufferLength : (32ULL << 30);
    const uint64_t env_cap_bytes = resolve_fastmm_mem_cap_bytes();
    const uint64_t ws_limit = compute_fastmm_ws_limit(recommended, profile, env_cap_bytes);
    const int env_block_dim = resolve_fastmm_block_dim(wtm, wtn);
    const uint64_t ts_reserve = (ws_limit != UINT64_MAX)
        ? (4096ULL * sizeof(MTLCounterResultTimestamp)) : 0ULL;
    const uint64_t plan_limit = compute_fastmm_plan_limit(ws_limit, ts_reserve);

    const FastMMExecutionPlan sel = select_fastmm_execution_plan(
        algo, M, N, K, eff_s, z2m, rt, wtm, wtn, profile,
        recommended, max_buf_bytes, env_cap_bytes, env_block_dim,
        false /* need_stage_a */, false /* need_stage_b */, false /* need_stage_c */,
        plan_limit);
    return sel.extra_scratch_bytes;
}

void ozaki_smirnov_trim_workspace(ozaki_metal_ctx_t *ctx) {
    ozaki_metal_zgemm_runtime_t rt = {};
    if (ozaki_metal_get_zgemm_runtime(ctx, &rt) != 0 || !rt.dev) return;
    const auto device = reinterpret_cast<uintptr_t>((__bridge void *)rt.dev);
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(g_states_mutex);
        for (auto &[key, state] : g_states) {
            if (std::get<0>(key) != device) continue;
            std::lock_guard<std::mutex> state_lock(state->mutex);
            state->trim();
        }
    }
}

bool ozaki_smirnov_trim_all_idle_workspaces(void) {
    std::unique_lock<std::mutex> lock(g_states_mutex, std::try_to_lock);
    if (!lock.owns_lock()) return false;
    bool trimmed_all = true;
    for (auto &[key, state] : g_states) {
        std::unique_lock<std::mutex> state_lock(state->mutex, std::try_to_lock);
        if (state_lock.owns_lock()) state->trim();
        else trimmed_all = false;
    }
    return trimmed_all;
}

void ozaki_smirnov_destroy_cached_states(void) {
    std::lock_guard<std::mutex> lock(g_states_mutex);
    g_states.clear();
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
unsigned ozaki_smirnov_command_buffers_for_test(void) {
    return fastmm_completed_command_buffers;
}

double ozaki_smirnov_longest_command_buffer_ms_for_test(void) {
    return fastmm_longest_command_buffer_ms;
}

uint64_t ozaki_smirnov_cached_workspace_bytes_for_test(void) {
    std::lock_guard<std::mutex> lock(g_states_mutex);
    uint64_t bytes = 0;
    for (auto &[key, state] : g_states) {
        std::lock_guard<std::mutex> state_lock(state->mutex);
        bytes += state->workspace_bytes();
    }
    return bytes;
}

size_t ozaki_smirnov_cached_states_for_test(void) {
    std::lock_guard<std::mutex> lock(g_states_mutex);
    return g_states.size();
}

int ozaki_fastmm_plan_for_test(
    int requested,
    int M, int N, int K, int s,
    int supports_apple10, int is_zgemm_2m,
    int safe_k_block, uint64_t rec_ws_bytes, uint64_t max_buf_bytes,
    int *out_resolved_algo, int *out_wino_mode, uint64_t *out_extra_bytes)
{
    if (requested < OZAKI_FASTMM_ALGO_AUTO || requested > OZAKI_FASTMM_ALGO_WINO_SMIRNOV ||
        M <= 0 || N <= 0 || K <= 0 || safe_k_block <= 0) {
        return -1;
    }
    const int eff_s = (s == 0) ? (is_zgemm_2m ? 18 : 16) : s;
    if (eff_s < 1 || eff_s > OZAKI_MAX_MODULI) return -1;
    const int s_odd = is_zgemm_2m ? (2 * eff_s) : std::max(0, eff_s - 1);
    const int tile = supports_apple10 ? 64 : 32;
    const ozaki_fastmm_algo_t resolved = resolve_fastmm_algo(
        (ozaki_fastmm_algo_t)requested, M, N, K, s_odd,
        supports_apple10, is_zgemm_2m != 0,
        safe_k_block, rec_ws_bytes, max_buf_bytes);
    const FastMMPlan pl = build_fastmm_plan(
        resolved, M, N, K, s_odd, tile, tile, tile, tile,
        safe_k_block, supports_apple10, is_zgemm_2m != 0,
        rec_ws_bytes, max_buf_bytes, false);
    if (out_resolved_algo) *out_resolved_algo = (int)pl.algo;
    if (out_wino_mode) *out_wino_mode = pl.wino_mode;
    if (out_extra_bytes) *out_extra_bytes = pl.extra_bytes;
    return 0;
}

int ozaki_fastmm_exec_plan_for_test(
    int requested,
    int M, int N, int K, int s,
    int supports_apple10, int is_zgemm_2m,
    int safe_k_block, int profile_raw,
    uint64_t recommended_bytes, uint64_t max_buf_bytes,
    uint64_t env_cap_bytes, int env_block_dim,
    int *out_kind, int *out_resolved_algo, int *out_wino_mode,
    int *out_fused_enc, int *out_fused_crt, int *out_wave_slices,
    int *out_double_uv, uint64_t *out_extra_bytes, uint64_t *out_est_total_bytes)
{
    if (requested < OZAKI_FASTMM_ALGO_AUTO || requested > OZAKI_FASTMM_ALGO_WINO_SMIRNOV ||
        M <= 0 || N <= 0 || K <= 0 || safe_k_block <= 0) {
        return -1;
    }
    const bool z2m = (is_zgemm_2m != 0);
    const int eff_s = (s == 0) ? (z2m ? 18 : 16) : s;
    const int max_s = z2m ? OZAKI_Z2M_MAX_MODULI : OZAKI_MAX_MODULI;
    if (eff_s < 1 || eff_s > max_s) return -1;

    ozaki_resource_profile_t profile = OZAKI_RESOURCE_PROFILE_BALANCED;
    if (profile_raw == (int)OZAKI_RESOURCE_PROFILE_PERFORMANCE) {
        profile = OZAKI_RESOURCE_PROFILE_PERFORMANCE;
    } else if (profile_raw == (int)OZAKI_RESOURCE_PROFILE_BACKGROUND) {
        profile = OZAKI_RESOURCE_PROFILE_BACKGROUND;
    }

    ozaki_metal_zgemm_runtime_t rt = {};
    rt.supports_apple10 = supports_apple10 ? 1 : 0;
    rt.tile_m = supports_apple10 ? 64 : 32;
    rt.tile_n = supports_apple10 ? 64 : 32;
    rt.tile_sg = supports_apple10 ? 2 : 1;
    rt.max_safe_k_block = safe_k_block;

    const uint64_t ws_limit = compute_fastmm_ws_limit(recommended_bytes, profile, env_cap_bytes);
    const uint64_t ts_reserve = (ws_limit != UINT64_MAX)
        ? (4096ULL * sizeof(MTLCounterResultTimestamp)) : 0ULL;
    const uint64_t plan_limit = compute_fastmm_plan_limit(ws_limit, ts_reserve);

    const FastMMExecutionPlan sel = select_fastmm_execution_plan(
        (ozaki_fastmm_algo_t)requested, M, N, K, eff_s, z2m, rt,
        rt.tile_m, rt.tile_n, profile, recommended_bytes, max_buf_bytes,
        env_cap_bytes, env_block_dim,
        false /* need_stage_a */, false /* need_stage_b */, false /* need_stage_c */,
        plan_limit);

    uint64_t est_total = 0ULL;
    const FastMMPlan *active_pl = nullptr;
    if (sel.kind == FastMMExecutionKind::Level0OrTier1) {
        active_pl = &sel.plan;
        const FastMMBytesEstimate est = estimate_fastmm_bytes(
            sel.plan, M, N, K, eff_s, z2m, false, false, false,
            sel.use_gpu_z2m_scale, max_buf_bytes);
        est_total = est.overflow ? UINT64_MAX : est.total_bytes;
    } else if (sel.kind == FastMMExecutionKind::Tier2) {
        active_pl = &sel.tier2_cfg.tile_plan;
        est_total = sel.tier2_cfg.est_bytes;
    }

    if (out_kind) *out_kind = (int)sel.kind;
    if (out_resolved_algo) *out_resolved_algo = active_pl ? (int)active_pl->algo : -1;
    if (out_wino_mode) *out_wino_mode = active_pl ? active_pl->wino_mode : -1;
    if (out_fused_enc) *out_fused_enc = active_pl ? (active_pl->wino_fused_enc ? 1 : 0) : 0;
    if (out_fused_crt) *out_fused_crt = active_pl ? (active_pl->wino_fused_crt ? 1 : 0) : 0;
    if (out_wave_slices) *out_wave_slices = active_pl ? active_pl->wave_slices : 0;
    if (out_double_uv) *out_double_uv = active_pl ? (active_pl->double_uv ? 1 : 0) : 0;
    if (out_extra_bytes) *out_extra_bytes = sel.extra_scratch_bytes;
    if (out_est_total_bytes) *out_est_total_bytes = est_total;
    return 0;
}
#endif

int ozaki_metal_dgemm_fastmm(
    ozaki_metal_ctx_t *ctx,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc,
    int s,
    ozaki_fastmm_algo_t algo,
    ozaki_smirnov_info_t *out_info)
{
    const double t_start = now_ms();
    if (out_info) memset(out_info, 0, sizeof(*out_info));

    if (!ctx || M < 0 || N < 0 || K < 0) return -1;
    if (algo < OZAKI_FASTMM_ALGO_AUTO || algo > OZAKI_FASTMM_ALGO_WINO_SMIRNOV) return -1;
    const int eff_s = (s == 0) ? 16 : s;
    if (eff_s < 1 || eff_s > OZAKI_MAX_MODULI) return -1;

    if (M == 0 || N == 0) {
        if (out_info) {
            out_info->algo_used = (algo == OZAKI_FASTMM_ALGO_AUTO) ? OZAKI_FASTMM_ALGO_SMIRNOV : (int)algo;
            out_info->tensor_rank = (out_info->algo_used == OZAKI_FASTMM_ALGO_WINOGRAD) ? 7 :
                                    (out_info->algo_used == OZAKI_FASTMM_ALGO_WINO_SMIRNOV ? 280 : 40);
            out_info->total_ms = now_ms() - t_start;
        }
        return 0;
    }

    if (!C || ldc < N) return -1;
    if (!std::isfinite(alpha) || !std::isfinite(beta)) return -1;

    if (alpha == 0.0 || K == 0) {
        if (beta == 0.0) {
            for (int i = 0; i < M; ++i) {
                double *cr = C + (size_t)i * (size_t)ldc;
                for (int j = 0; j < N; ++j) cr[j] = 0.0;
            }
        } else {
            if (!all_finite_f64_strided(M, N, C, ldc)) return -1;
            const ozaki_u32pair_t beta_u2 = ozaki_f64_to_u32pair(beta);
            for (int i = 0; i < M; ++i) {
                double *cr = C + (size_t)i * (size_t)ldc;
                for (int j = 0; j < N; ++j) {
                    if (beta == 1.0) {
                        /* unchanged */
                    } else if (beta == -1.0) {
                        ozaki_u32pair_t c0 = ozaki_f64_to_u32pair(cr[j]);
                        c0.hi ^= 0x80000000u;
                        cr[j] = ozaki_u32pair_to_f64(c0);
                    } else {
                        cr[j] = ozaki_u32pair_to_f64(
                            ozaki_soft_f64_mul(beta_u2, ozaki_f64_to_u32pair(cr[j])));
                    }
                }
            }
        }
        if (out_info) {
            out_info->algo_used = (algo == OZAKI_FASTMM_ALGO_AUTO) ? OZAKI_FASTMM_ALGO_SMIRNOV : (int)algo;
            out_info->tensor_rank = (out_info->algo_used == OZAKI_FASTMM_ALGO_WINOGRAD) ? 7 :
                                    (out_info->algo_used == OZAKI_FASTMM_ALGO_WINO_SMIRNOV ? 280 : 40);
            out_info->total_ms = now_ms() - t_start;
        }
        return 0;
    }

    if (!A || !B || lda < K || ldb < N) return -1;

    const size_t a_span = ((size_t)(M - 1) * (size_t)lda + (size_t)K) * sizeof(double);
    const size_t b_span = ((size_t)(K - 1) * (size_t)ldb + (size_t)N) * sizeof(double);
    const size_t c_span = ((size_t)(M - 1) * (size_t)ldc + (size_t)N) * sizeof(double);
    if (ozaki_mtl_ranges_overlap(C, c_span, A, a_span) || ozaki_mtl_ranges_overlap(C, c_span, B, b_span)) {
        return -1;
    }

    ozaki_moduli_table_t table = {};
    if (ozaki_init_moduli_table(eff_s, &table) != 0) return -1;

    ozaki_alpha_decomp_t alpha_dec = {};
    if (ozaki_decompose_alpha(alpha, &alpha_dec) != 0) return -1;

    ozaki_metal_zgemm_runtime_t rt = {};
    const auto state = get_or_create_state(ctx, rt);
    auto *st = state.get();
    if (!st) return -3;

    const auto profile = ozaki_metal_resource_profile(ctx);
    const bool slice_commands = fastmm_slices_for_profile(profile, M, N, K);
    const uint64_t recommended = (uint64_t)rt.dev.recommendedMaxWorkingSetSize;
    const uint64_t max_buf_bytes = (uint64_t)rt.dev.maxBufferLength;
    const uint64_t env_cap_bytes = resolve_fastmm_mem_cap_bytes();
    const uint64_t ws_limit = compute_fastmm_ws_limit(recommended, profile, env_cap_bytes);
    const int env_block_dim = resolve_fastmm_block_dim(st->wino_tile_m, st->wino_tile_n);

    bool delegate_to_standard = false;
    int rc = 0;

    {
        std::lock_guard<std::mutex> lk(st->mutex);

        const uint64_t ts_reserve = compute_fastmm_ts_reserve(st, out_info != nullptr);
        const uint64_t plan_limit = compute_fastmm_plan_limit(ws_limit, ts_reserve);

        const int safe_k_block = std::max(32, (rt.max_safe_k_block / 32) * 32);
        const int s_odd = eff_s - 1;

        @autoreleasepool {
            id<MTLBuffer> nocopy_A = ozaki_mtl_wrap_nocopy_buffer(rt.dev, A, a_span);
            id<MTLBuffer> nocopy_B = ozaki_mtl_wrap_nocopy_buffer(rt.dev, B, b_span);
            id<MTLBuffer> nocopy_C = ozaki_mtl_wrap_nocopy_buffer(rt.dev, C, c_span);
            const bool need_stage_a = (nocopy_A == nil);
            const bool need_stage_b = (nocopy_B == nil);
            const bool need_stage_c = (nocopy_C == nil);

            const FastMMExecutionPlan sel = select_fastmm_execution_plan(
                algo, M, N, K, eff_s, false, rt, st->wino_tile_m, st->wino_tile_n,
                profile, recommended, max_buf_bytes, env_cap_bytes, env_block_dim,
                need_stage_a, need_stage_b, need_stage_c, plan_limit);
            if (sel.kind == FastMMExecutionKind::DelegateStandard) {
                st->trim();
                delegate_to_standard = true;
            } else if (sel.kind == FastMMExecutionKind::OutOfMemory) {
                return -2;
            }

            if (!delegate_to_standard) {
                FastMMWorkspace workspace(*st, rt.dev, profile, ws_limit, out_info != nullptr);
                if (sel.kind == FastMMExecutionKind::Tier2) {
                    rc = run_fastmm_tier2_real(
                        st, rt, workspace, sel.tier2_cfg, M, N, K,
                        A, lda, B, ldb, beta, C, ldc,
                        nocopy_A, nocopy_B, nocopy_C,
                        eff_s, safe_k_block, slice_commands, ws_limit,
                        table, alpha_dec, t_start, out_info);
                } else {
                    const FastMMPlan &plan = sel.plan;
                    rc = [&]() -> int {
                        const int overlap_mode = plan.eff_overlap;
                        uint64_t total_ws_bytes = 0;

                        /* 1. Allocate all staging, shift, residue, and scratch buffers BEFORE any writes
                         *    so FastMMWorkspace can shrink oversized cached active slots without false OOM. */
                        if (!nocopy_A &&
                            !workspace.alloc(st->buf_stage_a, sizeof(double), {M, K}, total_ws_bytes)) {
                            return -2;
                        }
                        if (!nocopy_B &&
                            !workspace.alloc(st->buf_stage_b, sizeof(double), {K, N}, total_ws_bytes)) {
                            return -2;
                        }
                        if (!nocopy_C &&
                            !workspace.alloc(st->buf_stage_c, sizeof(double), {M, N}, total_ws_bytes)) {
                            return -2;
                        }

                        /* 2. Allocate shift & Ozaki-II residue buffers (skipped when Winograd fused!) */
                        if (!workspace.alloc(st->buf_mu, sizeof(int32_t), {M}, total_ws_bytes) ||
                            !workspace.alloc(st->buf_nu, sizeof(int32_t), {N}, total_ws_bytes) ||
                            !workspace.alloc(st->buf_moduli, sizeof(uint32_t), {OZAKI_MTL_MAX_MODULI}, total_ws_bytes)) {
                            return -2;
                        }
                        if (!plan.wino_fused_enc) {
                            if (!workspace.alloc(st->buf_a_mod, 1, {eff_s, plan.M_pad, plan.K_pad}, total_ws_bytes) ||
                                !workspace.alloc(st->buf_b_mod, 1, {eff_s, plan.N_pad, plan.K_pad}, total_ws_bytes)) {
                                return -2;
                            }
                        }
                        if (!plan.wino_fused_crt) {
                            if (!workspace.alloc(st->buf_c_rem, 1, {eff_s, M, N}, total_ws_bytes)) {
                                return -2;
                            }
                        }

                        const int rep_slices = (plan.algo == OZAKI_FASTMM_ALGO_WINOGRAD) ? eff_s : s_odd;
                        if (rep_slices > 0 && plan.moduli_rep_mult > 0) {
                            if (!workspace.alloc(st->buf_moduli_rep, sizeof(uint32_t),
                                              {rep_slices * plan.moduli_rep_mult}, total_ws_bytes)) {
                                return -2;
                            }
                        }

                        /* 3. Allocate exact FastMM extra scratch buffers */
                        uint64_t extra_scratch_bytes = 0;
                        if (!allocate_plan_scratch(workspace, st, plan, extra_scratch_bytes)) {
                            return -2;
                        }
                        total_ws_bytes += extra_scratch_bytes;

                        const uint64_t gpu_sc_est = estimate_real_gpu_scale_scratch_bytes(M, N, K, beta != 0.0);
                        const bool allow_gpu_scale =
                            st->scaling && workspace.prepare_for_real_scaling(gpu_sc_est);
                        workspace.mark_data_committed();

                        /* Bind finalized NoCopy or staged A, B, C buffers and populate staging copies */
                        id<MTLBuffer> buf_A = nocopy_A ? nocopy_A : st->buf_stage_a;
                        const uint32_t a_vec_stride = nocopy_A ? (uint32_t)lda : (uint32_t)K;
                        if (!nocopy_A) {
                            auto *dst = static_cast<double *>(buf_A.contents);
                            if (lda == K) {
                                memcpy(dst, A, (size_t)M * (size_t)K * sizeof(double));
                            } else {
                                for (int i = 0; i < M; ++i) {
                                    memcpy(dst + (size_t)i * (size_t)K, A + (size_t)i * (size_t)lda,
                                           (size_t)K * sizeof(double));
                                }
                            }
                        }

                        id<MTLBuffer> buf_B = nocopy_B ? nocopy_B : st->buf_stage_b;
                        const uint32_t b_elem_stride = nocopy_B ? (uint32_t)ldb : (uint32_t)N;
                        if (!nocopy_B) {
                            auto *dst = static_cast<double *>(buf_B.contents);
                            if (ldb == N) {
                                memcpy(dst, B, (size_t)K * (size_t)N * sizeof(double));
                            } else {
                                for (int k = 0; k < K; ++k) {
                                    memcpy(dst + (size_t)k * (size_t)N, B + (size_t)k * (size_t)ldb,
                                           (size_t)N * sizeof(double));
                                }
                            }
                        }

                        const bool staged_c = (nocopy_C == nil);
                        id<MTLBuffer> buf_C = nocopy_C ? nocopy_C : st->buf_stage_c;
                        const uint32_t c_row_stride = nocopy_C ? (uint32_t)ldc : (uint32_t)N;
                        if (staged_c && beta != 0.0) {
                            auto *dst = static_cast<double *>(buf_C.contents);
                            if (ldc == N) {
                                memcpy(dst, C, (size_t)M * (size_t)N * sizeof(double));
                            } else {
                                for (int i = 0; i < M; ++i) {
                                    memcpy(dst + (size_t)i * (size_t)N, C + (size_t)i * (size_t)ldc,
                                           (size_t)N * sizeof(double));
                                }
                            }
                        }

                        /* Populate moduli tables */
                        uint32_t moduli_host[OZAKI_MTL_MAX_MODULI] = {};
                        auto *mod_u32 = static_cast<uint32_t *>(st->buf_moduli.contents);
                        for (int t = 0; t < eff_s; ++t) {
                            moduli_host[t] = (uint32_t)table.m[t];
                            mod_u32[t] = (uint32_t)table.m[t];
                        }
                        if (rep_slices > 0 && plan.moduli_rep_mult > 0) {
                            auto *rep = static_cast<uint32_t *>(st->buf_moduli_rep.contents);
                            const int src_off = (plan.algo == OZAKI_FASTMM_ALGO_WINOGRAD) ? 0 : 1;
                            for (int w = 0; w < rep_slices; ++w) {
                                const uint32_t mw = (uint32_t)table.m[src_off + w];
                                for (int slot = 0; slot < plan.moduli_rep_mult; ++slot) {
                                    rep[w * plan.moduli_rep_mult + slot] = mw;
                                }
                            }
                        }

                        /* 4. Exact FAST scaling + pre-write non-finite check */
                        const double t_scale0 = now_ms();
                        auto *mu_host = static_cast<int32_t *>(st->buf_mu.contents);
                        auto *nu_host = static_cast<int32_t *>(st->buf_nu.contents);
                        bool scaled_ok = false;

                        if (allow_gpu_scale) {
                            const ozaki_metal_strided_view a_view = {buf_A, 0, a_vec_stride, 1u};
                            const ozaki_metal_strided_view b_view = {buf_B, 0, 1u, b_elem_stride};
                            const ozaki_metal_strided_view c_view = {buf_C, 0, c_row_stride, 1u};
                            ozaki_metal_scaling_stats sstats = {};
                            const int sc_rc = ozaki_metal_gpu_shifts_strided(
                                st->scaling, rt.queue, rt.pso_gemm_raw_block,
                                rt.tile_m, rt.tile_n, rt.tile_sg, safe_k_block,
                                M, N, K, a_view, b_view,
                                (beta != 0.0) ? &c_view : nullptr,
                                &table, OZAKI_SCALE_FAST, mu_host, nu_host, &sstats);
                            workspace.record_live_peak();
                            if (ws_limit != UINT64_MAX &&
                                (env_cap_bytes > 0ULL || profile != OZAKI_RESOURCE_PROFILE_PERFORMANCE)) {
                                ozaki_metal_scaling_trim(st->scaling);
                            }
                            if (sc_rc == OZAKI_METAL_SCALING_NONFINITE) return -1;
                            if (sc_rc == OZAKI_METAL_SCALING_ERROR) return -3;
                            if (sc_rc == OZAKI_METAL_SCALING_OK) scaled_ok = true;
                        }
                        if (!scaled_ok) {
                            if (!all_finite_f64_strided(M, K, A, lda) ||
                                !all_finite_f64_strided(K, N, B, ldb) ||
                                (beta != 0.0 && !all_finite_f64_strided(M, N, C, ldc))) {
                                return -1;
                            }
                            if (ozaki_compute_shifts_strided_finite(
                                    M, N, K, A, (size_t)lda, 1u, B, (size_t)ldb, 1u,
                                    &table, OZAKI_SCALE_FAST, mu_host, nu_host) != 0) {
                                return -1;
                            }
                        }
                        const double scale_wall_ms = now_ms() - t_scale0;

                        /* 5. FastMM + CRT execution */
                        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                        if (!cb) return -3;

                        if (out_info) {
                            workspace.prepare_for_counters();
                            ensure_profile_counters(st, ws_limit);
                            workspace.record_live_peak();
                        }
                        FastMMCommands commands(rt, st, cb, slice_commands, out_info);

                        /* 5a. Encode A_mod and B_mod concurrently (skipped when Winograd Fusion #1 active!) */
                        if (!plan.wino_fused_enc) {
                            const uint32_t std_tag = (eff_s == 14 || eff_s == 16) ? (uint32_t)eff_s : 0u;
                            id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeConcurrent, kStageEncode);
                            if (!enc) return -3;
                            if (!encode_real_operand(st, enc, M, K, plan.M_pad, plan.K_pad, eff_s, std_tag,
                                                     buf_A, a_vec_stride, 1u,
                                                     st->buf_mu, st->buf_a_mod, st->buf_moduli) ||
                                !encode_real_operand(st, enc, N, K, plan.N_pad, plan.K_pad, eff_s, std_tag,
                                                     buf_B, 1u, b_elem_stride,
                                                     st->buf_nu, st->buf_b_mod, st->buf_moduli)) {
                                [enc endEncoding];
                                return -3;
                            }
                            [enc endEncoding];
                        }

                        int wino_slices = 0;
                        int odd_fast_slices = 0;
                        int std_slices = 0;

                        if (plan.algo == OZAKI_FASTMM_ALGO_WINOGRAD) {
                            /* ALL eff_s slices (including even m_0 = 256!) run Winograd-7! */
                            if (plan.wino_fused_enc) {
                                if (!encode_winograd_fused_real_cb(
                                        st, rt, commands, M, N, K, a_vec_stride, b_elem_stride,
                                        plan, eff_s, safe_k_block,
                                        buf_A, buf_B, buf_C, st->buf_mu, st->buf_nu, st->buf_c_rem,
                                        st->buf_moduli, st->buf_moduli_rep,
                                        table, alpha_dec, beta, c_row_stride)) {
                                    return -3;
                                }
                            } else {
                                if (!encode_winograd_fast_cb(
                                        st, rt, commands, M, N, plan, 0, eff_s, safe_k_block,
                                        st->buf_a_mod, st->buf_b_mod, st->buf_c_rem,
                                        st->buf_moduli, st->buf_moduli_rep)) {
                                    return -3;
                                }
                                if (plan.wino_fused_crt && !encode_winograd_fused_crt_real_cb(
                                        st, commands, M, N, plan, eff_s, buf_C, st->buf_mu, st->buf_nu,
                                        table, alpha_dec, beta, c_row_stride)) {
                                    return -3;
                                }
                            }
                            wino_slices = eff_s;
                        } else {
                            /* 5b. Slice 0 (m_0 = 256, even): Winograd-7 aliased onto buf_u/v/p when eligible */
                            if (plan.slice0_use_wino) {
                                id<MTLBuffer> s0 = st->buf_u[0];
                                id<MTLBuffer> s1 = plan.slice0_suboffset_u ? st->buf_u[0] : st->buf_u[1];
                                const size_t s1_off = plan.slice0_suboffset_u ? (size_t)plan.slice0_s1_off : 0u;
                                id<MTLBuffer> t0 = st->buf_v[0];
                                id<MTLBuffer> t1 = plan.slice0_single_t ? st->buf_v[0] : st->buf_v[1];
                                id<MTLBuffer> tm = st->buf_p[0];
                                if (!encode_winograd_slice0_cb(
                                        st, rt, commands, M, N, plan.m2, plan.n2, plan.k2,
                                        plan.K_pad, plan.K_pad, moduli_host[0], safe_k_block,
                                        st->buf_a_mod, st->buf_b_mod, st->buf_c_rem, st->buf_moduli,
                                        s0, 0u, s1, s1_off, t0, t1, tm, st->buf_wino_qacc,
                                        plan.slice0_single_t)) {
                                    return -3;
                                }
                                wino_slices = 1;
                            } else {
                                id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeSerial, kStageGemm);
                                if (!enc) return -3;
                                const int swizzle0 = resolve_swizzle(rt.supports_apple10, plan.M_pad, plan.N_pad,
                                                                     rt.tile_m, rt.tile_n);
                                const NSUInteger tg_m0 = (NSUInteger)(plan.M_pad / rt.tile_m);
                                const NSUInteger tg_n0 = (NSUInteger)(plan.N_pad / rt.tile_n);
                                const MTLSize tg_threads = MTLSizeMake(32u * (NSUInteger)rt.tile_sg, 1, 1);

                                if (M == plan.M_pad && N == plan.N_pad && plan.K_pad <= safe_k_block &&
                                    rt.pso_gemm_mod_u8_aligned) {
                                    ozaki_mtl_gemm_params_t gp = {};
                                    gp.M = M; gp.N = N;
                                    gp.M_pad = plan.M_pad; gp.N_pad = plan.N_pad; gp.K_pad = plan.K_pad;
                                    gp.k_offset = 0; gp.k_len = plan.K_pad; gp.accumulate_rem = 0;
                                    gp.swizzle_log2 = swizzle0;
                                    [enc setComputePipelineState:rt.pso_gemm_mod_u8_aligned];
                                    [enc setBuffer:st->buf_a_mod offset:0 atIndex:0];
                                    [enc setBuffer:st->buf_b_mod offset:0 atIndex:1];
                                    [enc setBuffer:st->buf_c_rem offset:0 atIndex:2];
                                    [enc setBuffer:st->buf_moduli offset:0 atIndex:3];
                                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                                    [enc dispatchThreadgroups:MTLSizeMake(tg_n0, tg_m0, 1)
                                        threadsPerThreadgroup:tg_threads];
                                } else {
                                    [enc setComputePipelineState:rt.pso_gemm_mod_u8];
                                    [enc setBuffer:st->buf_a_mod offset:0 atIndex:0];
                                    [enc setBuffer:st->buf_b_mod offset:0 atIndex:1];
                                    [enc setBuffer:st->buf_c_rem offset:0 atIndex:2];
                                    [enc setBuffer:st->buf_moduli offset:0 atIndex:3];
                                    for (int k_off = 0; k_off < plan.K_pad; k_off += safe_k_block) {
                                        ozaki_mtl_gemm_params_t gp = {};
                                        gp.M = M; gp.N = N;
                                        gp.M_pad = plan.M_pad; gp.N_pad = plan.N_pad; gp.K_pad = plan.K_pad;
                                        gp.k_offset = k_off;
                                        gp.k_len = std::min(safe_k_block, plan.K_pad - k_off);
                                        gp.accumulate_rem = (k_off > 0) ? 1 : 0;
                                        gp.swizzle_log2 = swizzle0;
                                        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                                        [enc dispatchThreadgroups:MTLSizeMake(tg_n0, tg_m0, 1)
                                            threadsPerThreadgroup:tg_threads];
                                    }
                                }
                                [enc endEncoding];
                                std_slices = 1;
                            }

                            /* 5c. Odd slices 1..eff_s-1: 1-Level Smirnov OR Order B Fused Smirnov (x) Winograd */
                            if (s_odd > 0) {
                                bool ok = false;
                                if (plan.algo == OZAKI_FASTMM_ALGO_WINO_SMIRNOV) {
                                    ok = encode_wino_smirnov_odd_slices_cb(
                                        st, rt, commands, M, N, plan, 1, s_odd, safe_k_block,
                                        st->buf_a_mod, st->buf_b_mod, st->buf_c_rem,
                                        st->buf_moduli, st->buf_moduli_rep,
                                        overlap_mode);
                                } else {
                                    ok = encode_smirnov_odd_slices_cb(
                                        st, rt, commands, M, N, plan, 1, s_odd, safe_k_block,
                                        st->buf_a_mod, st->buf_b_mod, st->buf_c_rem,
                                        st->buf_moduli, st->buf_moduli_rep,
                                        overlap_mode);
                                }
                                if (!ok) return -3;
                                odd_fast_slices = s_odd;
                            }
                        }

                        /* 5d. Exact CRT + alpha/beta soft-FP64 epilogue (skipped when Winograd Fusion #2 ran!) */
                        if (!plan.wino_fused_crt) {
                            if (!encode_real_crt_tile_cb(
                                    st, commands, M, N, eff_s, st->buf_c_rem,
                                    st->buf_mu, 0u, st->buf_nu, 0u,
                                    buf_C, 0u, c_row_stride, table, alpha_dec, beta)) {
                                return -3;
                            }
                        }

                        if (!commands.submit()) return -3;

                        if (staged_c) {
                            const auto *src = static_cast<const double *>(buf_C.contents);
                            if (ldc == N) {
                                memcpy(C, src, (size_t)M * (size_t)N * sizeof(double));
                            } else {
                                for (int i = 0; i < M; ++i) {
                                    memcpy(C + (size_t)i * (size_t)ldc, src + (size_t)i * (size_t)N,
                                           (size_t)N * sizeof(double));
                                }
                            }
                        }

                        if (out_info) {
                            out_info->encode_ms += scale_wall_ms;
                            out_info->total_ms = now_ms() - t_start;
                            out_info->peak_scratch_bytes = extra_scratch_bytes;
                            out_info->total_workspace_bytes = workspace.peak_live_bytes();
                            out_info->algo_used = (int)plan.algo;
                            out_info->tensor_rank = (plan.algo == OZAKI_FASTMM_ALGO_WINOGRAD) ? 7 :
                                                    (plan.algo == OZAKI_FASTMM_ALGO_WINO_SMIRNOV ? 280 : 40);
                            out_info->odd_slices_used = odd_fast_slices;
                            out_info->standard_slices_used = std_slices;
                            out_info->winograd_slices_used = wino_slices;
                            out_info->group_batch_slices = plan.wave_slices;
                        }
                        return 0;
                    }();
                }
                if (rc == -2 && algo == OZAKI_FASTMM_ALGO_AUTO) {
                    st->trim();
                    delegate_to_standard = true;
                    rc = 0;
                }
            }
        }
    }

    if (delegate_to_standard) {
        return run_fastmm_tier1c_standard_real(
            ctx, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc,
            eff_s, ws_limit, t_start, out_info);
    }
    return rc;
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

int ozaki_metal_zgemm_2m_fastmm(
    ozaki_metal_ctx_t *ctx,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    int s,
    ozaki_fastmm_algo_t algo,
    ozaki_smirnov_info_t *out_info)
{
    const double t_start = now_ms();
    if (out_info) memset(out_info, 0, sizeof(*out_info));

    if (!ctx || M < 0 || N < 0 || K < 0) return -1;
    if (algo < OZAKI_FASTMM_ALGO_AUTO || algo > OZAKI_FASTMM_ALGO_WINO_SMIRNOV) return -1;
    const int eff_s = (s == 0) ? 18 : s;
    if (eff_s < 1 || eff_s > OZAKI_Z2M_MAX_MODULI) return -1;

    if (M == 0 || N == 0) {
        if (out_info) {
            out_info->algo_used = (algo == OZAKI_FASTMM_ALGO_AUTO) ? OZAKI_FASTMM_ALGO_SMIRNOV : (int)algo;
            out_info->tensor_rank = (out_info->algo_used == OZAKI_FASTMM_ALGO_WINOGRAD) ? 7 :
                                    (out_info->algo_used == OZAKI_FASTMM_ALGO_WINO_SMIRNOV ? 280 : 40);
            out_info->total_ms = now_ms() - t_start;
        }
        return 0;
    }

    if (!C || ldc < N) return -1;
    if (!std::isfinite(alpha.re) || !std::isfinite(alpha.im) ||
        !std::isfinite(beta.re) || !std::isfinite(beta.im)) {
        return -1;
    }

    if ((alpha.re == 0.0 && alpha.im == 0.0) || K == 0) {
        if (beta.re == 0.0 && beta.im == 0.0) {
            for (int i = 0; i < M; ++i) {
                ozaki_complex64_t *cr = C + (size_t)i * (size_t)ldc;
                for (int j = 0; j < N; ++j) cr[j] = {0.0, 0.0};
            }
        } else {
            if (!all_finite_z64_strided(M, N, C, ldc)) return -1;
            const ozaki_u32pair_t br = ozaki_f64_to_u32pair(beta.re);
            const ozaki_u32pair_t bi = ozaki_f64_to_u32pair(beta.im);
            for (int i = 0; i < M; ++i) {
                ozaki_complex64_t *cr = C + (size_t)i * (size_t)ldc;
                for (int j = 0; j < N; ++j) {
                    const ozaki_u32pair_t xr = ozaki_f64_to_u32pair(cr[j].re);
                    const ozaki_u32pair_t xi = ozaki_f64_to_u32pair(cr[j].im);
                    if (beta.im == 0.0) {
                        if (beta.re == 1.0) continue;
                        if (beta.re == -1.0) {
                            ozaki_u32pair_t nr = xr; nr.hi ^= 0x80000000u;
                            ozaki_u32pair_t ni = xi; ni.hi ^= 0x80000000u;
                            cr[j] = {ozaki_u32pair_to_f64(nr), ozaki_u32pair_to_f64(ni)};
                        } else {
                            cr[j] = {
                                ozaki_u32pair_to_f64(ozaki_soft_f64_mul(br, xr)),
                                ozaki_u32pair_to_f64(ozaki_soft_f64_mul(br, xi))
                            };
                        }
                    } else {
                        ozaki_u32pair_t p1 = ozaki_soft_f64_mul(br, xr);
                        ozaki_u32pair_t p2 = ozaki_soft_f64_mul(bi, xi);
                        p2.hi ^= 0x80000000u;
                        ozaki_u32pair_t p3 = ozaki_soft_f64_mul(br, xi);
                        ozaki_u32pair_t p4 = ozaki_soft_f64_mul(bi, xr);
                        cr[j] = {
                            ozaki_u32pair_to_f64(ozaki_soft_f64_add(p1, p2)),
                            ozaki_u32pair_to_f64(ozaki_soft_f64_add(p3, p4))
                        };
                    }
                }
            }
        }
        if (out_info) {
            out_info->algo_used = (algo == OZAKI_FASTMM_ALGO_AUTO) ? OZAKI_FASTMM_ALGO_SMIRNOV : (int)algo;
            out_info->tensor_rank = (out_info->algo_used == OZAKI_FASTMM_ALGO_WINOGRAD) ? 7 :
                                    (out_info->algo_used == OZAKI_FASTMM_ALGO_WINO_SMIRNOV ? 280 : 40);
            out_info->total_ms = now_ms() - t_start;
        }
        return 0;
    }

    if (!A || !B || lda < K || ldb < N) return -1;

    const size_t a_span = ((size_t)(M - 1) * (size_t)lda + (size_t)K) * sizeof(ozaki_complex64_t);
    const size_t b_span = ((size_t)(K - 1) * (size_t)ldb + (size_t)N) * sizeof(ozaki_complex64_t);
    const size_t c_span = ((size_t)(M - 1) * (size_t)ldc + (size_t)N) * sizeof(ozaki_complex64_t);
    if (ozaki_mtl_ranges_overlap(C, c_span, A, a_span) || ozaki_mtl_ranges_overlap(C, c_span, B, b_span)) {
        return -1;
    }

    ozaki_z2m_moduli_table_t ztbl = {};
    if (ozaki_z2m_moduli_init(eff_s, &ztbl) != 0) return -1;

    ozaki_alpha_decomp_t ar_dec = {}, ai_dec = {};
    if (ozaki_decompose_alpha(alpha.re, &ar_dec) != 0 ||
        ozaki_decompose_alpha(alpha.im, &ai_dec) != 0) {
        return -1;
    }

    const double log2_budget = ozaki_scaling_log2_budget(&ztbl.crt_table);
    if (!std::isfinite(log2_budget)) return -1;

    ozaki_metal_zgemm_runtime_t rt = {};
    const auto state = get_or_create_state(ctx, rt);
    auto *st = state.get();
    if (!st) return -3;

    const auto profile = ozaki_metal_resource_profile(ctx);
    const bool slice_commands = fastmm_slices_for_profile(profile, M, N, K);
    const uint64_t recommended = (uint64_t)rt.dev.recommendedMaxWorkingSetSize;
    const uint64_t max_buf_bytes = (uint64_t)rt.dev.maxBufferLength;
    const uint64_t env_cap_bytes = resolve_fastmm_mem_cap_bytes();
    const uint64_t ws_limit = compute_fastmm_ws_limit(recommended, profile, env_cap_bytes);
    const int env_block_dim = resolve_fastmm_block_dim(st->wino_tile_m, st->wino_tile_n);

    bool delegate_to_standard = false;
    int rc = 0;

    {
        std::lock_guard<std::mutex> lk(st->mutex);
        if (!ensure_z2m_pipelines(st)) return -3;

        const uint64_t ts_reserve = compute_fastmm_ts_reserve(st, out_info != nullptr);
        const uint64_t plan_limit = compute_fastmm_plan_limit(ws_limit, ts_reserve);

        const int safe_k_block = std::max(32, (rt.max_safe_k_block / 32) * 32);
        const int total_planes = 2 * eff_s; /* ALL 2*s Gaussian-CRT moduli are odd! */

        @autoreleasepool {
            id<MTLBuffer> nocopy_A = ozaki_mtl_wrap_nocopy_buffer(rt.dev, A, a_span);
            id<MTLBuffer> nocopy_B = ozaki_mtl_wrap_nocopy_buffer(rt.dev, B, b_span);
            id<MTLBuffer> nocopy_C = ozaki_mtl_wrap_nocopy_buffer(rt.dev, C, c_span);
            const bool need_stage_a = (nocopy_A == nil);
            const bool need_stage_b = (nocopy_B == nil);
            const bool need_stage_c = (nocopy_C == nil);

            const FastMMExecutionPlan sel = select_fastmm_execution_plan(
                algo, M, N, K, eff_s, true, rt, st->wino_tile_m, st->wino_tile_n,
                profile, recommended, max_buf_bytes, env_cap_bytes, env_block_dim,
                need_stage_a, need_stage_b, need_stage_c, plan_limit);
            if (sel.kind == FastMMExecutionKind::DelegateStandard) {
                st->trim();
                delegate_to_standard = true;
            } else if (sel.kind == FastMMExecutionKind::OutOfMemory) {
                return -2;
            }

            if (!delegate_to_standard) {
                FastMMWorkspace workspace(*st, rt.dev, profile, ws_limit, out_info != nullptr);
                if (sel.kind == FastMMExecutionKind::Tier2) {
                    rc = run_fastmm_tier2_z2m(
                        st, rt, workspace, sel.tier2_cfg, M, N, K,
                        A, lda, B, ldb, beta, C, ldc,
                        nocopy_A, nocopy_B, nocopy_C,
                        eff_s, safe_k_block, slice_commands, ws_limit,
                        max_buf_bytes, log2_budget, ztbl, ar_dec, ai_dec,
                        t_start, out_info);
                } else {
                    const FastMMPlan &plan = sel.plan;
                    bool use_gpu_z2m_scale = sel.use_gpu_z2m_scale;
                    rc = [&]() -> int {
                        const int overlap_mode = plan.eff_overlap;
                        uint64_t total_ws_bytes = 0;

                        /* Allocate all staging, residue, scratch, and optional Z2M scale buffers
                         * BEFORE any data writes so oversized cached active slots can shrink cleanly. */
                        if (!nocopy_A &&
                            !workspace.alloc(st->buf_stage_a, sizeof(ozaki_complex64_t), {M, K}, total_ws_bytes)) {
                            return -2;
                        }
                        if (!nocopy_B &&
                            !workspace.alloc(st->buf_stage_b, sizeof(ozaki_complex64_t), {K, N}, total_ws_bytes)) {
                            return -2;
                        }
                        if (!nocopy_C &&
                            !workspace.alloc(st->buf_stage_c, sizeof(ozaki_complex64_t), {M, N}, total_ws_bytes)) {
                            return -2;
                        }

                        if (!workspace.alloc(st->buf_mu, sizeof(int32_t), {M}, total_ws_bytes) ||
                            !workspace.alloc(st->buf_nu, sizeof(int32_t), {N}, total_ws_bytes) ||
                            !workspace.alloc(st->buf_moduli, sizeof(uint32_t), {total_planes}, total_ws_bytes) ||
                            !workspace.alloc(st->buf_z2m_moduli, sizeof(ozaki_mtl_z2m_moduli_buf_t), {1}, total_ws_bytes)) {
                            return -2;
                        }
                        if (!plan.wino_fused_enc) {
                            if (!workspace.alloc(st->buf_a_mod, 1, {total_planes, plan.M_pad, plan.K_pad}, total_ws_bytes) ||
                                !workspace.alloc(st->buf_b_mod, 1, {total_planes, plan.N_pad, plan.K_pad}, total_ws_bytes)) {
                                return -2;
                            }
                        }
                        if (!plan.wino_fused_crt) {
                            if (!workspace.alloc(st->buf_c_rem, 1, {total_planes, M, N}, total_ws_bytes)) {
                                return -2;
                            }
                        }

                        if (plan.moduli_rep_mult > 0) {
                            if (!workspace.alloc(st->buf_moduli_rep, sizeof(uint32_t),
                                              {total_planes * plan.moduli_rep_mult}, total_ws_bytes)) {
                                return -2;
                            }
                        }

                        uint64_t extra_scratch_bytes = 0;
                        if (!allocate_plan_scratch(workspace, st, plan, extra_scratch_bytes)) {
                            return -2;
                        }
                        total_ws_bytes += extra_scratch_bytes;

                        if (use_gpu_z2m_scale &&
                            !alloc_z2m_scale_buffers(workspace, st, M, N, K, total_ws_bytes)) {
                            use_gpu_z2m_scale = false;
                        }
                        workspace.mark_data_committed();

                        id<MTLBuffer> buf_A = nocopy_A ? nocopy_A : st->buf_stage_a;
                        const uint32_t a_vec_stride = nocopy_A ? (uint32_t)lda : (uint32_t)K;
                        if (!nocopy_A) {
                            auto *dst = static_cast<ozaki_complex64_t *>(buf_A.contents);
                            for (int i = 0; i < M; ++i) {
                                memcpy(dst + (size_t)i * (size_t)K, A + (size_t)i * (size_t)lda,
                                       (size_t)K * sizeof(ozaki_complex64_t));
                            }
                        }

                        id<MTLBuffer> buf_B = nocopy_B ? nocopy_B : st->buf_stage_b;
                        const uint32_t b_elem_stride = nocopy_B ? (uint32_t)ldb : (uint32_t)N;
                        if (!nocopy_B) {
                            auto *dst = static_cast<ozaki_complex64_t *>(buf_B.contents);
                            for (int k = 0; k < K; ++k) {
                                memcpy(dst + (size_t)k * (size_t)N, B + (size_t)k * (size_t)ldb,
                                       (size_t)N * sizeof(ozaki_complex64_t));
                            }
                        }

                        const bool staged_c = (nocopy_C == nil);
                        id<MTLBuffer> buf_C = nocopy_C ? nocopy_C : st->buf_stage_c;
                        const uint32_t c_row_stride = nocopy_C ? (uint32_t)ldc : (uint32_t)N;
                        if (staged_c && (beta.re != 0.0 || beta.im != 0.0)) {
                            auto *dst = static_cast<ozaki_complex64_t *>(buf_C.contents);
                            for (int i = 0; i < M; ++i) {
                                memcpy(dst + (size_t)i * (size_t)N, C + (size_t)i * (size_t)ldc,
                                       (size_t)N * sizeof(ozaki_complex64_t));
                            }
                        }

                        /* Populate 2s odd prime moduli tables */
                        ozaki_mtl_z2m_moduli_buf_t mbuf = {};
                        auto *mod_u32 = static_cast<uint32_t *>(st->buf_moduli.contents);
                        uint32_t *rep = (plan.moduli_rep_mult > 0)
                            ? static_cast<uint32_t *>(st->buf_moduli_rep.contents) : nullptr;
                        for (int t = 0; t < eff_s; ++t) {
                            const uint32_t mt = (uint32_t)ztbl.m[t];
                            mbuf.m[t] = mt;
                            mbuf.r[t] = (uint32_t)ztbl.r[t];
                            mod_u32[2 * t]     = mt;
                            mod_u32[2 * t + 1] = mt;
                            if (rep) {
                                for (int slot = 0; slot < plan.moduli_rep_mult; ++slot) {
                                    rep[(2 * t) * plan.moduli_rep_mult + slot]     = mt;
                                    rep[(2 * t + 1) * plan.moduli_rep_mult + slot] = mt;
                                }
                            }
                        }
                        memcpy(st->buf_z2m_moduli.contents, &mbuf, sizeof(mbuf));

                        /* GPU scale-only (when Winograd Fusion #1 active!) OR fused scale + encode */
                        const bool check_c_finite = (beta.re != 0.0 || beta.im != 0.0);
                        double pre_encode_ms = 0.0;
                        bool gpu_encoded = false;
                        int gpu_se_rc = 2;
                        if (use_gpu_z2m_scale) {
                            gpu_se_rc = plan.wino_fused_enc
                                ? try_gpu_z2m_scale_only(
                                      st, rt, M, N, K, plan.M_pad, plan.K_pad, eff_s,
                                      buf_A, a_vec_stride, buf_B, b_elem_stride, buf_C, c_row_stride, check_c_finite,
                                      log2_budget, pre_encode_ms)
                                : try_gpu_z2m_scale_and_encode(
                                      st, rt, M, N, K, plan.M_pad, plan.N_pad, plan.K_pad, eff_s,
                                      buf_A, a_vec_stride, buf_B, b_elem_stride, buf_C, c_row_stride, check_c_finite,
                                      mbuf, log2_budget, pre_encode_ms);
                        }
                        if (gpu_se_rc == 1) return -1;
                        if (gpu_se_rc == -3) return -3;
                        if (gpu_se_rc == 0) {
                            gpu_encoded = !plan.wino_fused_enc;
                        } else {
                            /* Exact CPU shift fallback for ambiguous borderline norms or tight memcap */
                            const double t_scale0 = now_ms();
                            auto *mu_ptr = static_cast<int32_t *>(st->buf_mu.contents);
                            auto *nu_ptr = static_cast<int32_t *>(st->buf_nu.contents);
                            if (compute_z2m_shifts_cpu(M, N, K, A, lda, B, ldb, C, ldc,
                                                       check_c_finite, log2_budget, mu_ptr, nu_ptr) != 0) {
                                return -1;
                            }
                            pre_encode_ms += (now_ms() - t_scale0);
                        }

                        id<MTLCommandBuffer> cb = [rt.queue commandBuffer];
                        if (!cb) return -3;

                        if (out_info) {
                            workspace.prepare_for_counters();
                            ensure_profile_counters(st, ws_limit);
                            workspace.record_live_peak();
                        }
                        FastMMCommands commands(rt, st, cb, slice_commands, out_info);

                        if (!gpu_encoded && !plan.wino_fused_enc) {
                            id<MTLComputeCommandEncoder> enc = commands.begin(MTLDispatchTypeConcurrent, kStageEncode);
                            if (!enc) return -3;

                            ozaki_mtl_z2m_encode_params_t ep_a = {};
                            ep_a.rows = M; ep_a.cols = K; ep_a.rows_pad = plan.M_pad; ep_a.cols_pad = plan.K_pad;
                            ep_a.s = eff_s; ep_a.conj_flag = 0u;
                            ep_a.vec_stride = a_vec_stride; ep_a.elem_stride = 1u;
                            ep_a.imbalance_delta_bits = 0; ep_a.row_offset = 0u; ep_a.total_rows = (uint32_t)M;
                            const NSUInteger k_c4 = (NSUInteger)(plan.K_pad >> 2);
                            [enc setComputePipelineState:st->pso_z2m_enc_direct];
                            [enc setBuffer:buf_A offset:0 atIndex:0];
                            [enc setBuffer:st->buf_mu offset:0 atIndex:1];
                            [enc setBuffer:st->buf_a_mod offset:0 atIndex:2];
                            [enc setBuffer:st->buf_z2m_moduli offset:0 atIndex:3];
                            [enc setBytes:&ep_a length:sizeof(ep_a) atIndex:4];
                            [enc dispatchThreads:MTLSizeMake(k_c4, (NSUInteger)plan.M_pad, 1)
                                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

                            ozaki_mtl_z2m_encode_params_t ep_b = {};
                            ep_b.rows = N; ep_b.cols = K; ep_b.rows_pad = plan.N_pad; ep_b.cols_pad = plan.K_pad;
                            ep_b.s = eff_s; ep_b.conj_flag = 0u;
                            ep_b.vec_stride = 1u; ep_b.elem_stride = b_elem_stride;
                            ep_b.imbalance_delta_bits = 0; ep_b.row_offset = 0u; ep_b.total_rows = (uint32_t)N;
                            [enc setComputePipelineState:st->pso_z2m_enc_trans];
                            [enc setBuffer:buf_B offset:0 atIndex:0];
                            [enc setBuffer:st->buf_nu offset:0 atIndex:1];
                            [enc setBuffer:st->buf_b_mod offset:0 atIndex:2];
                            [enc setBuffer:st->buf_z2m_moduli offset:0 atIndex:3];
                            [enc setBytes:&ep_b length:sizeof(ep_b) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)plan.K_pad + 63u) / 64u,
                                                                  ((NSUInteger)plan.N_pad + 15u) / 16u, 1)
                                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                            [enc endEncoding];
                        }

                        /* ALL 2*s slices are odd: 100% FastMM coverage! */
                        int wino_slices = 0, odd_fast_slices = 0;
                        bool core_ok = false;

                        if (plan.algo == OZAKI_FASTMM_ALGO_WINOGRAD) {
                            if (plan.wino_fused_enc) {
                                core_ok = encode_winograd_fused_z2m_cb(
                                    st, rt, commands, M, N, K, a_vec_stride, b_elem_stride,
                                    plan, eff_s, safe_k_block,
                                    buf_A, buf_B, buf_C, st->buf_mu, st->buf_nu, st->buf_c_rem,
                                    st->buf_moduli, st->buf_moduli_rep, st->buf_z2m_moduli,
                                    ztbl, ar_dec, ai_dec, beta, c_row_stride);
                            } else {
                                core_ok = encode_winograd_fast_cb(
                                    st, rt, commands, M, N, plan, 0, total_planes, safe_k_block,
                                    st->buf_a_mod, st->buf_b_mod, st->buf_c_rem,
                                    st->buf_moduli, st->buf_moduli_rep);
                                if (core_ok && plan.wino_fused_crt) {
                                    core_ok = encode_winograd_fused_crt_z2m_cb(
                                        st, commands, M, N, plan, eff_s, buf_C, st->buf_mu, st->buf_nu,
                                        ztbl, ar_dec, ai_dec, beta, c_row_stride);
                                }
                            }
                            wino_slices = total_planes;
                        } else if (plan.algo == OZAKI_FASTMM_ALGO_WINO_SMIRNOV) {
                            core_ok = encode_wino_smirnov_odd_slices_cb(
                                st, rt, commands, M, N, plan, 0, total_planes, safe_k_block,
                                st->buf_a_mod, st->buf_b_mod, st->buf_c_rem,
                                st->buf_moduli, st->buf_moduli_rep,
                                overlap_mode);
                            odd_fast_slices = total_planes;
                        } else {
                            core_ok = encode_smirnov_odd_slices_cb(
                                st, rt, commands, M, N, plan, 0, total_planes, safe_k_block,
                                st->buf_a_mod, st->buf_b_mod, st->buf_c_rem,
                                st->buf_moduli, st->buf_moduli_rep,
                                overlap_mode);
                            odd_fast_slices = total_planes;
                        }
                        if (!core_ok) return -3;

                        /* 2M Gaussian-CRT + complex alpha/beta epilogue (skipped when Winograd Fusion #2 ran!) */
                        if (!plan.wino_fused_crt) {
                            if (!encode_z2m_crt_tile_cb(
                                    st, commands, M, N, eff_s, st->buf_c_rem,
                                    st->buf_mu, 0u, st->buf_nu, 0u,
                                    buf_C, 0u, c_row_stride, ztbl, ar_dec, ai_dec, beta)) {
                                return -3;
                            }
                        }

                        if (!commands.submit()) return -3;

                        if (staged_c) {
                            const auto *src = static_cast<const ozaki_complex64_t *>(buf_C.contents);
                            for (int i = 0; i < M; ++i) {
                                memcpy(C + (size_t)i * (size_t)ldc, src + (size_t)i * (size_t)N,
                                       (size_t)N * sizeof(ozaki_complex64_t));
                            }
                        }

                        if (out_info) {
                            out_info->encode_ms += pre_encode_ms;
                            out_info->total_ms = now_ms() - t_start;
                            out_info->peak_scratch_bytes = extra_scratch_bytes;
                            out_info->total_workspace_bytes = workspace.peak_live_bytes();
                            out_info->algo_used = (int)plan.algo;
                            out_info->tensor_rank = (plan.algo == OZAKI_FASTMM_ALGO_WINOGRAD) ? 7 :
                                                    (plan.algo == OZAKI_FASTMM_ALGO_WINO_SMIRNOV ? 280 : 40);
                            out_info->odd_slices_used = odd_fast_slices;
                            out_info->standard_slices_used = 0;
                            out_info->winograd_slices_used = wino_slices;
                            out_info->group_batch_slices = plan.wave_slices;
                        }
                        return 0;
                    }();
                }
                if (rc == -2 && algo == OZAKI_FASTMM_ALGO_AUTO) {
                    st->trim();
                    delegate_to_standard = true;
                    rc = 0;
                }
            }
        }
    }

    if (delegate_to_standard) {
        return run_fastmm_tier1c_standard_z2m(
            ctx, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc,
            eff_s, ws_limit, t_start, out_info);
    }
    return rc;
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
