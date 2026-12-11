#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#ifndef ZMXP_GEMM_SM
#define ZMXP_GEMM_SM 64
#endif
#ifndef ZMXP_GEMM_SN
#define ZMXP_GEMM_SN 64
#endif
#ifndef ZMXP_GEMM_NSG
#define ZMXP_GEMM_NSG 4
#endif

#ifndef ZMXP_HERK_SM
#define ZMXP_HERK_SM 64
#endif
#ifndef ZMXP_HERK_SN
#define ZMXP_HERK_SN 64
#endif
#ifndef ZMXP_HERK_NSG
#define ZMXP_HERK_NSG 4
#endif

#ifndef ZMXP_ENABLE_BF16
#define ZMXP_ENABLE_BF16 0
#endif
#ifndef ZMXP_ENABLE_FP8
#define ZMXP_ENABLE_FP8 0
#endif

/* ============================================================================
 * Phase 8 Metal 4 Complex Planar FP16 / BF16 / FP32 (+ Opt-In FP8 E4M3)
 * 3M/4M GEMM & Lower CHERK — Zero-Spill 1-Accumulator TGEM-Staged Engine
 *
 * ZERO binary64 anywhere in this file. Compiled with MTLLanguageVersion4_0
 * (or 4_1 lazily for opt-in FP8 E4M3) and MTLMathModeSafe.
 *
 * Layout convention (zero-copy ColMajor planar (Cr_f32, Ci_f32), 100% coalesced):
 *   - Target complex matrix C is split into two ColMajor float planes (Cr, Ci)
 *     with shared column stride c_ld:
 *       C(i, j) = Cr[(c_col0 + j)*c_ld + (c_row0 + i)] + i * Ci[...]
 *   - Packed A_pack holds contiguous RowMajor T planes at stride a_plane_stride:
 *       plane 0: Ar' [M_pad, K_pad]
 *       plane 1: Ai' [M_pad, K_pad]
 *       plane 2: A_plus'  = 0.5 * (Ar' + Ai')  (for 3M GEMM & CHERK)
 *       plane 3: A_minus' = 0.5 * (Ar' - Ai')  (for 3M CHERK L21 reuse)
 *   - Packed B_pack holds contiguous RowMajor T planes at stride b_plane_stride:
 *       plane 0: Br' [N_pad, K_pad]
 *       plane 1: Bi' [N_pad, K_pad]
 *       plane 2: B_plus'  = 0.5 * (Br' + Bi')  (conj_b == 0)
 *             or B_minus' = 0.5 * (Br' - Bi')  (conj_b == 1, e.g. W^H)
 *     (or plane 3 when B aliases L21 in Cholesky RP update!)
 *   - Wave 2 Zero-Spill 1-Accumulator TGEM-Staged 3M/4M executes all 3 (or 4)
 *     matmul2d ops using ONLY ONE cooperative_tensor (64 regs/thread at 64x64x2sg,
 *     matching 30.6 TF real NAX occupancy!) + 16 KB XOR-swizzled threadgroup
 *     staging (0 barriers, 0 bank conflicts) with ONLY ONE RMW of Cr and Ci!
 * ============================================================================ */

struct ozaki_zmxp_pack_params_t {
    int32_t rows;
    int32_t cols;
    int32_t rows_pad;
    int32_t cols_pad;
    int32_t src_ld;
    int32_t src_row0;
    int32_t src_col0;
    int32_t mode; /* 0: 4M (r,i), 1: 3M (r,i,+), 2: 3M CHERK (r,i,+,-), 3: 3M W (r,i,-) */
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
    int32_t beta_mode;      /* 0: beta==0, 1: beta==1, 2: general beta */
    int32_t conj_b;         /* 0: A*B, 1: A*B^H */
    int32_t use_dyn_scale;  /* 0: static, 1: dynamic from gpu_scale (B or self) */
    int32_t b_aux_plane;    /* plane index in B_pack for 3rd 3M operand (2 or 3) */
    int32_t a_plane_rows;   /* rows_pad of A_pack buffer (plane_stride = a_plane_rows * K_pad) */
    int32_t b_plane_rows;   /* rows_pad of B_pack buffer (plane_stride = b_plane_rows * K_pad) */
    int32_t dyn_is_self;    /* 0: dyn scales B (LU A_right); 1: dyn scales A & B (CHERK/RP) */
    float   alpha_rr;       /* 3M: sign*S; 4M: Re += alpha_rr*(Ar*Br) */
    float   alpha_ii;       /* 4M: Re += alpha_ii*(Ai*Bi) (sign folded!) */
    float   alpha_ri;       /* 4M: Im += alpha_ri*(Ar*Bi) (sign folded!) */
    float   alpha_ir;       /* 4M: Im += alpha_ir*(Ai*Br) (sign folded!) */
    float   beta;
    int32_t pad0;
};

struct ozaki_zmxp_gpu_scale_t {
    uint32_t max_r_bits;
    uint32_t max_i_bits;
    uint32_t bad_flag;
    uint32_t use_3m;        /* Initialized to allow_3m (0 or 1); finalized by GPU */
    float    scale_r_down;
    float    scale_i_down;
    int32_t  shift_r_exp;
    int32_t  shift_i_exp;
};

struct ozaki_zmxp_finalize_params_t {
    int32_t imbal_bits;     /* Max |exp_r - exp_i| allowed for 3M (e.g., 8 FP16, 5 BF16, 14 FP32) */
    int32_t is_fp32;        /* 1: FP32 (scale_down=1.0, shift=0, still checks imbal for 3M) */
    int32_t allow_3m;       /* 1 if upstream operand & options permit 3M, else 0 */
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
    int32_t beta_r_mode;    /* -1: skip Cr, 0: beta=0, 1: beta=1 */
    int32_t beta_i_mode;    /* -1: skip Ci, 0: beta=0, 1: beta=1 */
    int32_t lower_only;     /* 0: general, 1: lower tri i>=j (Cr i>=j, Ci i>j, Ci[j,j]=0) */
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
static_assert(sizeof(ozaki_zmxp_gemm_params_t) == 96, "ozaki_zmxp_gemm_params_t size mismatch");
static_assert(sizeof(ozaki_zmxp_gpu_scale_t) == 32, "ozaki_zmxp_gpu_scale_t size mismatch");
static_assert(sizeof(ozaki_zmxp_finalize_params_t) == 16, "ozaki_zmxp_finalize_params_t size mismatch");
static_assert(sizeof(ozaki_zmxp_1acc_params_t) == 64, "ozaki_zmxp_1acc_params_t size mismatch");
static_assert(sizeof(ozaki_zmxp_laswp_params_t) == 24, "ozaki_zmxp_laswp_params_t size mismatch");

/* ============================================================================
 * GPU SIMDgroup-per-Column Planar CLASWP (Cycle-Decomposed Row Permutations)
 * Each SIMDgroup owns one column; lanes execute disjoint cycles in parallel.
 * ============================================================================ */

template <typename TC, bool UpdateDiag>
inline void zmxp_laswp_col_sg_impl(
    device TC *Cr,
    device TC *Ci,
    device const uint32_t *offsets,
    device const uint32_t *rows,
    constant ozaki_zmxp_laswp_params_t &p,
    device float *diag_r,
    device float *diag_i,
    uint tgid,
    uint sg_id,
    uint sg_count,
    uint lane,
    uint sg_size)
{
    const uint col_idx = tgid * sg_count + sg_id;
    if (col_idx >= p.column_count) return;
    const uint column = (col_idx < p.first_col_count)
        ? (p.first_col + col_idx)
        : (p.second_col + (col_idx - p.first_col_count));
    const size_t col_off = (size_t)column * (size_t)p.ld;
    device TC *cr = Cr + col_off;
    device TC *ci = Ci + col_off;
    bool diag_hit = false;
    for (uint c = lane; c < p.cycle_count; c += sg_size) {
        const uint begin = offsets[c];
        const uint end = offsets[c + 1u];
        uint row = rows[begin];
        if (UpdateDiag && row == column) diag_hit = true;
        const TC sr = cr[row];
        const TC si = ci[row];
        for (uint i = begin + 1u; i < end; ++i) {
            const uint next = rows[i];
            if (UpdateDiag && next == column) diag_hit = true;
            cr[row] = cr[next];
            ci[row] = ci[next];
            row = next;
        }
        cr[row] = sr;
        ci[row] = si;
    }
    if (UpdateDiag && diag_hit) {
        diag_r[column] = static_cast<float>(cr[column]);
        diag_i[column] = static_cast<float>(ci[column]);
    }
}

/* ============================================================================
 * Tile Swizzle & Compact Lower-Triangular Index Mapping
 * ============================================================================ */

inline uint2 zmxp_swizzle_tile_xy(uint2 tgid_xy, int tiles_x, int tiles_y, int swizzle_log2) {
    if (swizzle_log2 <= 0 || tiles_x <= 0 || tiles_y <= 0) {
        return tgid_xy;
    }
    const uint sw = (uint)(swizzle_log2 > 4 ? 4 : swizzle_log2);
    const uint group_x = 1u << sw;
    const uint tx = (uint)tiles_x;
    const uint ty = (uint)tiles_y;
    const uint idx = tgid_xy.y * tx + tgid_xy.x;

    const uint band_tiles = ty * group_x;
    const uint band = idx / band_tiles;
    const uint band_x0 = band << sw;
    const uint in_band = idx - band * band_tiles;
    const uint band_w = (tx - band_x0 < group_x) ? (tx - band_x0) : group_x;

    const uint out_y = in_band / band_w;
    const uint out_x = band_x0 + (in_band - out_y * band_w);
    return uint2(out_x, out_y);
}

inline uint zmxp_tri_col_prefix(uint k, uint T) {
    return k * T - ((k * (k - 1u)) >> 1);
}

/* Bijective compact triangular mapping on [0, T*(T+1)/2) -> (tile_x >= tile_y). */
inline uint2 zmxp_swizzle_tri_xy(uint idx, int T_in, int swizzle_log2) {
    const uint T = (uint)T_in;
    uint out_x = 0u, out_y = 0u;
    if (swizzle_log2 <= 0) {
        uint y = (uint)floor((sqrt(fma(8.0f, float(idx), 1.0f)) - 1.0f) * 0.5f);
        while (((y + 1u) * (y + 2u)) >> 1 <= idx) ++y;
        while ((y * (y + 1u)) >> 1 > idx) --y;
        out_y = y;
        out_x = idx - ((y * (y + 1u)) >> 1);
    } else {
        const uint sw = (uint)(swizzle_log2 > 4 ? 4 : swizzle_log2);
        const uint W = 1u << sw;
        const float b_lin = float(2u * T + 1u);
        const float disc = max(0.0f, fma(b_lin, b_lin, -8.0f * float(idx)));
        uint k_est = (uint)max(0.0f, floor((b_lin - sqrt(disc)) * 0.5f));
        if (k_est >= T) k_est = T - 1u;
        uint band = k_est >> sw;
        const uint max_band = (T - 1u) >> sw;
        if (band > max_band) band = max_band;
        while (band < max_band && zmxp_tri_col_prefix((band + 1u) << sw, T) <= idx) ++band;
        while (band > 0u && zmxp_tri_col_prefix(band << sw, T) > idx) --band;

        const uint x0 = band << sw;
        const uint w_b = (T - x0 < W) ? (T - x0) : W;
        const uint in_band = idx - zmxp_tri_col_prefix(x0, T);
        const uint diag_cnt = (w_b * (w_b + 1u)) >> 1;
        if (in_band < diag_cnt) {
            uint ly = (uint)floor((sqrt(fma(8.0f, float(in_band), 1.0f)) - 1.0f) * 0.5f);
            while (((ly + 1u) * (ly + 2u)) >> 1 <= in_band) ++ly;
            while ((ly * (ly + 1u)) >> 1 > in_band) --ly;
            const uint lx = in_band - ((ly * (ly + 1u)) >> 1);
            out_x = x0 + lx;
            out_y = x0 + ly;
        } else {
            const uint rem = in_band - diag_cnt;
            const uint row_off = rem / w_b;
            out_y = x0 + w_b + row_off;
            out_x = x0 + (rem - row_off * w_b);
        }
    }
    return uint2(out_y, out_x);
}

/* Map compact threadgroup position to lower-tri (tile_x, tile_y) for SM==SN,
 * SM==2*SN, or SN==2*SM with ZERO wasted threadgroups! */
inline uint2 zmxp_map_herk_tile(uint2 tgid, int N_pad, int swizzle_log2) {
    constexpr int SM = ZMXP_HERK_SM;
    constexpr int SN = ZMXP_HERK_SN;
    if (SM == SN) {
        return zmxp_swizzle_tri_xy(tgid.x, N_pad / SM, swizzle_log2);
    } else if (SM == 2 * SN) {
        const uint2 sup = zmxp_swizzle_tri_xy(tgid.x, N_pad / SM, swizzle_log2);
        return uint2(sup.x * 2u + tgid.y, sup.y);
    } else if (SN == 2 * SM) {
        const uint2 sup = zmxp_swizzle_tri_xy(tgid.x, N_pad / SN, swizzle_log2);
        return uint2(sup.x, sup.y * 2u + tgid.y);
    } else {
        return zmxp_swizzle_tile_xy(tgid, N_pad / SN, N_pad / SM, swizzle_log2);
    }
}

/* ============================================================================
 * Fused Planar Pack / Transpose / 3M-Sum-Diff Kernels (FP32/FP16/BF16/FP8)
 * ============================================================================ */

inline uchar zmxp_f32_to_fp8_e4m3(float x) {
    const uint bits = as_type<uint>(x);
    const uchar sign = (uchar)((bits >> 24) & 0x80u);
    const uint ab = bits & 0x7FFFFFFFu;
    if (ab >= 0x7F800000u) {
        return (ab > 0x7F800000u) ? (uchar)(sign | 0x7Fu) : (uchar)(sign | 0x7Eu);
    }
    if (ab >= 0x43E00000u) {
        return (uchar)(sign | 0x7Eu);
    }
    const int exp32 = (int)((ab >> 23) & 0xFFu) - 127;
    if (exp32 < -6) {
        const uint q = (uint)rint(ldexp(as_type<float>(ab), 9));
        if (q >= 8u) return (uchar)(sign | 0x08u);
        return (uchar)(sign | (uchar)(q & 7u));
    }
    const uint e8 = (uint)(exp32 + 7);
    const uint mant32 = ab & 0x7FFFFFu;
    const uint m3 = mant32 >> 20;
    const uint rem = mant32 & 0xFFFFFu;
    const uint rup = (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u) != 0u)) ? 1u : 0u;
    uint code = (e8 << 3) + m3 + rup;
    if (code > 0x7Eu) code = 0x7Eu;
    return (uchar)(sign | (uchar)code);
}

template <typename StoreT>
inline StoreT zmxp_store_cast(float v) {
    return static_cast<StoreT>(v);
}

template <>
inline uchar zmxp_store_cast<uchar>(float v) {
    return zmxp_f32_to_fp8_e4m3(v);
}

inline uint zmxp_tg_swz(int i, int j, int SN) {
    return (uint)j * (uint)SN + ((uint)i ^ ((uint)j & 31u));
}

template <typename T, typename SrcT = float>
inline void zmxp_pack_col_trans_impl(
    device const SrcT *src_r,
    device const SrcT *src_i,
    device T *dst,
    constant ozaki_zmxp_pack_params_t &p,
    float scale_r,
    float scale_i,
    int mode,
    threadgroup float (&sh_r)[32][33],
    threadgroup float (&sh_i)[32][33],
    uint2 tgid,
    uint2 tid)
{
    const int r_base = (int)(tgid.x * 32u);
    const int c_base = (int)(tgid.y * 32u);
    const int tx = (int)tid.x;
    const int ty = (int)tid.y;

    const int r_in = r_base + tx;
    for (int u = 0; u < 4; ++u) {
        const int lc = ty + u * 8;
        const int c_in = c_base + lc;
        float vr = 0.0f;
        float vi = 0.0f;
        if (r_in < p.rows && c_in < p.cols) {
            const size_t src_idx =
                (size_t)(p.src_col0 + c_in) * (size_t)p.src_ld + (size_t)(p.src_row0 + r_in);
            vr = static_cast<float>(src_r[src_idx]) * scale_r;
            vi = static_cast<float>(src_i[src_idx]) * scale_i;
        }
        sh_r[tx][lc] = vr;
        sh_i[tx][lc] = vi;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t plane = (size_t)p.rows_pad * (size_t)p.cols_pad;
    const int c_out = c_base + tx;
    if (c_out < p.cols_pad) {
        for (int u = 0; u < 4; ++u) {
            const int lr = ty + u * 8;
            const int r_out = r_base + lr;
            if (r_out < p.rows_pad) {
                const float vr = sh_r[lr][tx];
                const float vi = sh_i[lr][tx];
                const size_t off = (size_t)r_out * (size_t)p.cols_pad + (size_t)c_out;
                dst[off] = zmxp_store_cast<T>(vr);
                dst[plane + off] = zmxp_store_cast<T>(vi);
                if (mode == 1) {
                    dst[2u * plane + off] = zmxp_store_cast<T>(0.5f * (vr + vi));
                } else if (mode == 2) {
                    dst[2u * plane + off] = zmxp_store_cast<T>(0.5f * (vr + vi));
                    dst[3u * plane + off] = zmxp_store_cast<T>(0.5f * (vr - vi));
                } else if (mode == 3) {
                    dst[2u * plane + off] = zmxp_store_cast<T>(0.5f * (vr - vi));
                }
            }
        }
    }
}

template <typename T, typename SrcT = float>
inline void zmxp_pack_col_copy_impl(
    device const SrcT *src_r,
    device const SrcT *src_i,
    device T *dst,
    constant ozaki_zmxp_pack_params_t &p,
    float scale_r,
    float scale_i,
    int mode,
    uint2 gid)
{
    const int p_idx = (int)gid.x;
    const int j = (int)gid.y;
    if (j >= p.rows_pad || p_idx >= p.cols_pad) {
        return;
    }
    float vr = 0.0f;
    float vi = 0.0f;
    if (j < p.rows && p_idx < p.cols) {
        const size_t src_idx =
            (size_t)(p.src_col0 + j) * (size_t)p.src_ld + (size_t)(p.src_row0 + p_idx);
        vr = static_cast<float>(src_r[src_idx]) * scale_r;
        vi = static_cast<float>(src_i[src_idx]) * scale_i;
    }
    const size_t plane = (size_t)p.rows_pad * (size_t)p.cols_pad;
    const size_t off = (size_t)j * (size_t)p.cols_pad + (size_t)p_idx;
    dst[off] = zmxp_store_cast<T>(vr);
    dst[plane + off] = zmxp_store_cast<T>(vi);
    if (mode == 1) {
        dst[2u * plane + off] = zmxp_store_cast<T>(0.5f * (vr + vi));
    } else if (mode == 3) {
        dst[2u * plane + off] = zmxp_store_cast<T>(0.5f * (vr - vi));
    }
}

template <typename SrcT>
inline void zmxp_panel_reduce_max_planar_impl(
    device const SrcT *src_r,
    device const SrcT *src_i,
    device atomic_uint *scale_raw,
    constant ozaki_zmxp_pack_params_t &p,
    threadgroup uint (&sh_mr)[256],
    threadgroup uint (&sh_mi)[256],
    threadgroup uint (&sh_bad)[256],
    uint tgid,
    uint tid,
    uint tg_size,
    uint num_tgs)
{
    const size_t rows_sz = (size_t)p.rows;
    const size_t total = rows_sz * (size_t)p.cols;
    const size_t stride = (size_t)tg_size * (size_t)num_tgs;
    uint lmr = 0u;
    uint lmi = 0u;
    uint lbad = 0u;

    for (size_t idx = (size_t)tgid * (size_t)tg_size + (size_t)tid; idx < total; idx += stride) {
        const size_t c = idx / rows_sz;
        const size_t r = idx - c * rows_sz;
        const size_t pos =
            (size_t)(p.src_col0 + (int)c) * (size_t)p.src_ld + (size_t)(p.src_row0 + (int)r);
        const uint br = as_type<uint>(static_cast<float>(src_r[pos])) & 0x7FFFFFFFu;
        const uint bi = as_type<uint>(static_cast<float>(src_i[pos])) & 0x7FFFFFFFu;
        if ((br & 0x7F800000u) == 0x7F800000u || (bi & 0x7F800000u) == 0x7F800000u) {
            lbad = 1u;
        } else {
            if (br > lmr) lmr = br;
            if (bi > lmi) lmi = bi;
        }
    }

    sh_mr[tid] = lmr;
    sh_mi[tid] = lmi;
    sh_bad[tid] = lbad;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tg_size >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            if (sh_mr[tid + s] > sh_mr[tid]) sh_mr[tid] = sh_mr[tid + s];
            if (sh_mi[tid + s] > sh_mi[tid]) sh_mi[tid] = sh_mi[tid + s];
            sh_bad[tid] |= sh_bad[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        if (sh_mr[0] != 0u) atomic_fetch_max_explicit(&scale_raw[0], sh_mr[0], memory_order_relaxed);
        if (sh_mi[0] != 0u) atomic_fetch_max_explicit(&scale_raw[1], sh_mi[0], memory_order_relaxed);
        if (sh_bad[0] != 0u) atomic_store_explicit(&scale_raw[2], 1u, memory_order_relaxed);
    }
}

/* ============================================================================
 * Zero-TGEM Epilogue Helpers (Metal 4.0 + Metal 4.1 FP8 Address-Space Safe)
 * ============================================================================ */

template <typename CType, typename CT>
inline void zmxp_epilogue_gemm_plane_1(
    thread const CT &c,
    device CType *C_plane,
    constant ozaki_zmxp_gemm_params_t &p,
    int base_i, int base_j, int SN, int SM,
    float alpha)
{
    const int bmode = p.beta_mode;
    const float beta = p.beta;
    const bool full_tile = (base_i + SN <= p.M) && (base_j + SM <= p.N);

    if (full_tile && bmode == 1) {
        #pragma unroll
        for (uint16_t e = 0; e < c.get_capacity(); ++e) {
            if (c.is_valid_element(e)) {
                auto idx = c.get_multidimensional_index(e);
                const size_t pos =
                    (size_t)(p.c_col0 + base_j + idx[1]) * (size_t)p.c_ld +
                    (size_t)(p.c_row0 + base_i + idx[0]);
                C_plane[pos] = static_cast<CType>(fma(alpha, c[e], static_cast<float>(C_plane[pos])));
            }
        }
    } else if (full_tile && bmode == 0) {
        #pragma unroll
        for (uint16_t e = 0; e < c.get_capacity(); ++e) {
            if (c.is_valid_element(e)) {
                auto idx = c.get_multidimensional_index(e);
                const size_t pos =
                    (size_t)(p.c_col0 + base_j + idx[1]) * (size_t)p.c_ld +
                    (size_t)(p.c_row0 + base_i + idx[0]);
                C_plane[pos] = static_cast<CType>(alpha * c[e]);
            }
        }
    } else if (bmode == 1) {
        #pragma unroll
        for (uint16_t e = 0; e < c.get_capacity(); ++e) {
            if (c.is_valid_element(e)) {
                auto idx = c.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i < p.M && j < p.N) {
                    const size_t pos =
                        (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    C_plane[pos] = static_cast<CType>(fma(alpha, c[e], static_cast<float>(C_plane[pos])));
                }
            }
        }
    } else if (bmode == 0) {
        #pragma unroll
        for (uint16_t e = 0; e < c.get_capacity(); ++e) {
            if (c.is_valid_element(e)) {
                auto idx = c.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i < p.M && j < p.N) {
                    const size_t pos =
                        (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    C_plane[pos] = static_cast<CType>(alpha * c[e]);
                }
            }
        }
    } else {
        #pragma unroll
        for (uint16_t e = 0; e < c.get_capacity(); ++e) {
            if (c.is_valid_element(e)) {
                auto idx = c.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i < p.M && j < p.N) {
                    const size_t pos =
                        (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    C_plane[pos] = static_cast<CType>(fma(alpha, c[e], beta * static_cast<float>(C_plane[pos])));
                }
            }
        }
    }
}

template <typename CType, typename CT>
inline void zmxp_epilogue_gemm_plane_2(
    thread const CT &c1,
    thread const CT &c2,
    device CType *C_plane,
    constant ozaki_zmxp_gemm_params_t &p,
    int base_i, int base_j, int SN, int SM,
    float a1, float a2)
{
    const int bmode = p.beta_mode;
    const float beta = p.beta;
    const bool full_tile = (base_i + SN <= p.M) && (base_j + SM <= p.N);

    if (full_tile && bmode == 1) {
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
            if (c1.is_valid_element(e)) {
                auto idx = c1.get_multidimensional_index(e);
                const size_t pos =
                    (size_t)(p.c_col0 + base_j + idx[1]) * (size_t)p.c_ld +
                    (size_t)(p.c_row0 + base_i + idx[0]);
                C_plane[pos] = static_cast<CType>(fma(a2, c2[e], fma(a1, c1[e], static_cast<float>(C_plane[pos]))));
            }
        }
    } else if (full_tile && bmode == 0) {
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
            if (c1.is_valid_element(e)) {
                auto idx = c1.get_multidimensional_index(e);
                const size_t pos =
                    (size_t)(p.c_col0 + base_j + idx[1]) * (size_t)p.c_ld +
                    (size_t)(p.c_row0 + base_i + idx[0]);
                C_plane[pos] = static_cast<CType>(fma(a2, c2[e], a1 * c1[e]));
            }
        }
    } else {
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
            if (c1.is_valid_element(e)) {
                auto idx = c1.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i < p.M && j < p.N) {
                    const size_t pos =
                        (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    const float cur = (bmode == 0) ? 0.0f : static_cast<float>(C_plane[pos]);
                    const float base = (bmode == 0) ? 0.0f : ((bmode == 1) ? cur : (beta * cur));
                    C_plane[pos] = static_cast<CType>(fma(a2, c2[e], fma(a1, c1[e], base)));
                }
            }
        }
    }
}

/* ============================================================================
 * Zero-TGEM 2-Accumulator 3M Karatsuba Complex GEMM (A*B & A*B^H)
 * Full NAX occupancy on Apple10 (0 B threadgroup memory, 0 TGEM stalls!).
 * ============================================================================ */

template <typename CType, typename CT>
inline void zmxp_epilogue_gemm_pair(
    thread const CT &c_re,
    thread const CT &c_im,
    device CType *Cr,
    device CType *Ci,
    constant ozaki_zmxp_gemm_params_t &p,
    int base_i, int base_j, int SN, int SM,
    float alpha_r, float alpha_i)
{
    const int bmode = p.beta_mode;
    const float beta = p.beta;
    const bool full_tile = (base_i + SN <= p.M) && (base_j + SM <= p.N);

    if (full_tile && bmode == 1) {
        #pragma unroll
        for (uint16_t e = 0; e < c_re.get_capacity(); ++e) {
            if (c_re.is_valid_element(e)) {
                auto idx = c_re.get_multidimensional_index(e);
                const size_t pos =
                    (size_t)(p.c_col0 + base_j + idx[1]) * (size_t)p.c_ld +
                    (size_t)(p.c_row0 + base_i + idx[0]);
                Cr[pos] = static_cast<CType>(fma(alpha_r, c_re[e], static_cast<float>(Cr[pos])));
                Ci[pos] = static_cast<CType>(fma(alpha_i, c_im[e], static_cast<float>(Ci[pos])));
            }
        }
    } else if (full_tile && bmode == 0) {
        #pragma unroll
        for (uint16_t e = 0; e < c_re.get_capacity(); ++e) {
            if (c_re.is_valid_element(e)) {
                auto idx = c_re.get_multidimensional_index(e);
                const size_t pos =
                    (size_t)(p.c_col0 + base_j + idx[1]) * (size_t)p.c_ld +
                    (size_t)(p.c_row0 + base_i + idx[0]);
                Cr[pos] = static_cast<CType>(alpha_r * c_re[e]);
                Ci[pos] = static_cast<CType>(alpha_i * c_im[e]);
            }
        }
    } else if (bmode == 1) {
        #pragma unroll
        for (uint16_t e = 0; e < c_re.get_capacity(); ++e) {
            if (c_re.is_valid_element(e)) {
                auto idx = c_re.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i < p.M && j < p.N) {
                    const size_t pos =
                        (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    Cr[pos] = static_cast<CType>(fma(alpha_r, c_re[e], static_cast<float>(Cr[pos])));
                    Ci[pos] = static_cast<CType>(fma(alpha_i, c_im[e], static_cast<float>(Ci[pos])));
                }
            }
        }
    } else if (bmode == 0) {
        #pragma unroll
        for (uint16_t e = 0; e < c_re.get_capacity(); ++e) {
            if (c_re.is_valid_element(e)) {
                auto idx = c_re.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i < p.M && j < p.N) {
                    const size_t pos =
                        (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    Cr[pos] = static_cast<CType>(alpha_r * c_re[e]);
                    Ci[pos] = static_cast<CType>(alpha_i * c_im[e]);
                }
            }
        }
    } else {
        #pragma unroll
        for (uint16_t e = 0; e < c_re.get_capacity(); ++e) {
            if (c_re.is_valid_element(e)) {
                auto idx = c_re.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i < p.M && j < p.N) {
                    const size_t pos =
                        (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    Cr[pos] = static_cast<CType>(fma(alpha_r, c_re[e], beta * static_cast<float>(Cr[pos])));
                    Ci[pos] = static_cast<CType>(fma(alpha_i, c_im[e], beta * static_cast<float>(Ci[pos])));
                }
            }
        }
    }
}

template <typename CType, bool UseDiagF32, typename CT>
inline void zmxp_epilogue_cherk_pair(
    thread const CT &c_re,
    thread const CT &c_im,
    device CType *Cr,
    device CType *Ci,
    device float *diag_r,
    constant ozaki_zmxp_gemm_params_t &p,
    int base_i, int base_j, int SN, int SM,
    float aR, float aI)
{
    const float beta = p.beta;
    const int bmode = p.beta_mode;
    const bool strict_lower = (base_i > base_j + SM - 1);
    const bool full_tile = (base_i + SN <= p.N) && (base_j + SM <= p.N);

    if (strict_lower && full_tile && bmode == 1) {
        #pragma unroll
        for (uint16_t e = 0; e < c_re.get_capacity(); ++e) {
            if (c_re.is_valid_element(e)) {
                auto idx = c_re.get_multidimensional_index(e);
                const size_t pos =
                    (size_t)(p.c_col0 + base_j + idx[1]) * (size_t)p.c_ld +
                    (size_t)(p.c_row0 + base_i + idx[0]);
                Cr[pos] = static_cast<CType>(fma(aR, c_re[e], static_cast<float>(Cr[pos])));
                Ci[pos] = static_cast<CType>(fma(aI, c_im[e], static_cast<float>(Ci[pos])));
            }
        }
    } else if (strict_lower && bmode == 1) {
        #pragma unroll
        for (uint16_t e = 0; e < c_re.get_capacity(); ++e) {
            if (c_re.is_valid_element(e)) {
                auto idx = c_re.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i < p.N && j < p.N) {
                    const size_t pos = (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    Cr[pos] = static_cast<CType>(fma(aR, c_re[e], static_cast<float>(Cr[pos])));
                    Ci[pos] = static_cast<CType>(fma(aI, c_im[e], static_cast<float>(Ci[pos])));
                }
            }
        }
    } else {
        #pragma unroll
        for (uint16_t e = 0; e < c_re.get_capacity(); ++e) {
            if (c_re.is_valid_element(e)) {
                auto idx = c_re.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i >= j && i < p.N && j < p.N) {
                    const size_t pos = (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    if (i == j) {
                        if constexpr (UseDiagF32) {
                            const int gi = p.c_row0 + i;
                            const float d0 = (bmode == 0) ? 0.0f : diag_r[gi];
                            const float d1 = (bmode == 1) ? fma(aR, c_re[e], d0)
                                           : ((bmode == 0) ? (aR * c_re[e]) : fma(aR, c_re[e], beta * d0));
                            diag_r[gi] = d1;
                            Cr[pos] = static_cast<CType>(d1);
                        } else {
                            const float c0 = (bmode == 0) ? 0.0f : static_cast<float>(Cr[pos]);
                            const float c1 = (bmode == 1) ? fma(aR, c_re[e], c0)
                                           : ((bmode == 0) ? (aR * c_re[e]) : fma(aR, c_re[e], beta * c0));
                            Cr[pos] = static_cast<CType>(c1);
                        }
                        Ci[pos] = static_cast<CType>(0.0f);
                    } else {
                        const float r0 = (bmode == 0) ? 0.0f : static_cast<float>(Cr[pos]);
                        const float i0 = (bmode == 0) ? 0.0f : static_cast<float>(Ci[pos]);
                        Cr[pos] = static_cast<CType>((bmode == 1) ? fma(aR, c_re[e], r0)
                                                   : ((bmode == 0) ? (aR * c_re[e]) : fma(aR, c_re[e], beta * r0)));
                        Ci[pos] = static_cast<CType>((bmode == 1) ? fma(aI, c_im[e], i0)
                                                   : ((bmode == 0) ? (aI * c_im[e]) : fma(aI, c_im[e], beta * i0)));
                    }
                }
            }
        }
    }
}

template <typename TensorT, typename PtrT = TensorT, typename CType = float>
inline void zmxp_gemm_3m_impl(
    device PtrT *A_pack,
    device PtrT *B_pack,
    device CType *Cr,
    device CType *Ci,
    constant ozaki_zmxp_gemm_params_t &p,
    float alpha_s,
    uint2 tgid)
{
    if (p.M <= 0 || p.N <= 0 || p.K_pad <= 0) return;

    constexpr int SM = ZMXP_GEMM_SM;
    constexpr int SN = ZMXP_GEMM_SN;

    const int tiles_x = p.M_pad / SN;
    const int tiles_y = p.N_pad / SM;
    const uint2 tile = zmxp_swizzle_tile_xy(tgid, tiles_x, tiles_y, p.swizzle_log2);

    const size_t a_plane = (size_t)p.a_plane_rows * (size_t)p.K_pad;
    const size_t b_plane = (size_t)p.b_plane_rows * (size_t)p.K_pad;
    const size_t a_off = (size_t)p.a_row_off * (size_t)p.K_pad;
    const size_t b_off = (size_t)p.b_row_off * (size_t)p.K_pad;

    auto Ar_t = tensor<device TensorT, dextents<int32_t, 2>, tensor_inline>(A_pack + a_off, dextents<int32_t, 2>(p.K_pad, p.M_pad));
    auto Ai_t = tensor<device TensorT, dextents<int32_t, 2>, tensor_inline>(A_pack + a_plane + a_off, dextents<int32_t, 2>(p.K_pad, p.M_pad));
    auto Ap_t = tensor<device TensorT, dextents<int32_t, 2>, tensor_inline>(A_pack + 2u * a_plane + a_off, dextents<int32_t, 2>(p.K_pad, p.M_pad));

    auto Br_t = tensor<device TensorT, dextents<int32_t, 2>, tensor_inline>(B_pack + b_off, dextents<int32_t, 2>(p.K_pad, p.N_pad));
    auto Bi_t = tensor<device TensorT, dextents<int32_t, 2>, tensor_inline>(B_pack + b_plane + b_off, dextents<int32_t, 2>(p.K_pad, p.N_pad));
    auto Bx_t = tensor<device TensorT, dextents<int32_t, 2>, tensor_inline>(
        B_pack + (size_t)p.b_aux_plane * b_plane + b_off, dextents<int32_t, 2>(p.K_pad, p.N_pad));

    constexpr auto desc_mul = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_mac = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<ZMXP_GEMM_NSG>> op_mul;
    matmul2d<desc_mac, execution_simdgroups<ZMXP_GEMM_NSG>> op_mac;

    const int ty_off = (int)(tile.y * SM);
    const int tx_off = (int)(tile.x * SN);

    auto sBr = Br_t.slice(0, ty_off);
    auto sBi = Bi_t.slice(0, ty_off);
    auto sBx = Bx_t.slice(0, ty_off);
    auto sAr = Ar_t.slice(0, tx_off);
    auto sAi = Ai_t.slice(0, tx_off);
    auto sAp = Ap_t.slice(0, tx_off);

    auto c1 = op_mac.get_destination_cooperative_tensor<decltype(sBr), decltype(sAr), float>();
    auto c2 = op_mac.get_destination_cooperative_tensor<decltype(sBr), decltype(sAr), float>();

    #pragma unroll
    for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
        if (c1.is_valid_element(e)) c1[e] = 0.0f;
    }
    op_mul.run(sBr, sAr, c1); /* c1 = P1 = Ar*Br */

    #pragma unroll
    for (uint16_t e = 0; e < c2.get_capacity(); ++e) {
        if (c2.is_valid_element(e)) c2[e] = c1[e];
    }
    op_mac.run(sBi, sAi, c2); /* c2 = P1 + P2 = Ar*Br + Ai*Bi */

    if (p.conj_b == 0) {
        /* A * B: Re = P1 - P2 = 2*P1 - (P1+P2); Im = 4*(P3' - 0.25*(P1+P2)) */
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
            if (c1.is_valid_element(e)) {
                const float p1 = c1[e];
                const float s12 = c2[e];
                c1[e] = fma(2.0f, p1, -s12);
                c2[e] = -0.25f * s12;
            }
        }
        op_mac.run(sBx, sAp, c2);
        zmxp_epilogue_gemm_pair<CType>(
            c1, c2, Cr, Ci, p, tx_off, ty_off, SN, SM, alpha_s, 4.0f * alpha_s);
    } else {
        /* A * B^H: Re = P1 + P2 = c2; Im = 4*(P3' + 0.25*(P2 - P1)) */
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
            if (c1.is_valid_element(e)) {
                const float p1 = c1[e];
                const float s12 = c2[e];
                c1[e] = 0.25f * fma(-2.0f, p1, s12);
            }
        }
        op_mac.run(sBx, sAp, c1);
        zmxp_epilogue_gemm_pair<CType>(
            c2, c1, Cr, Ci, p, tx_off, ty_off, SN, SM, alpha_s, 4.0f * alpha_s);
    }
}

/* ============================================================================
 * Zero-TGEM 2-Accumulator 4M Complex GEMM (Imbalance-Safe, 0 B TGEM!)
 * ============================================================================ */

template <typename TensorT, typename PtrT = TensorT, typename CType = float>
inline void zmxp_gemm_4m_impl(
    device PtrT *A_pack,
    device PtrT *B_pack,
    device CType *Cr,
    device CType *Ci,
    constant ozaki_zmxp_gemm_params_t &p,
    float a_rr, float a_ii, float a_ri, float a_ir,
    uint2 tgid)
{
    if (p.M <= 0 || p.N <= 0 || p.K_pad <= 0) return;

    constexpr int SM = ZMXP_GEMM_SM;
    constexpr int SN = ZMXP_GEMM_SN;

    const int tiles_x = p.M_pad / SN;
    const int tiles_y = p.N_pad / SM;
    const uint2 tile = zmxp_swizzle_tile_xy(tgid, tiles_x, tiles_y, p.swizzle_log2);

    const size_t a_plane = (size_t)p.a_plane_rows * (size_t)p.K_pad;
    const size_t b_plane = (size_t)p.b_plane_rows * (size_t)p.K_pad;
    const size_t a_off = (size_t)p.a_row_off * (size_t)p.K_pad;
    const size_t b_off = (size_t)p.b_row_off * (size_t)p.K_pad;

    auto Ar_t = tensor<device TensorT, dextents<int32_t, 2>, tensor_inline>(A_pack + a_off, dextents<int32_t, 2>(p.K_pad, p.M_pad));
    auto Ai_t = tensor<device TensorT, dextents<int32_t, 2>, tensor_inline>(A_pack + a_plane + a_off, dextents<int32_t, 2>(p.K_pad, p.M_pad));
    auto Br_t = tensor<device TensorT, dextents<int32_t, 2>, tensor_inline>(B_pack + b_off, dextents<int32_t, 2>(p.K_pad, p.N_pad));
    auto Bi_t = tensor<device TensorT, dextents<int32_t, 2>, tensor_inline>(B_pack + b_plane + b_off, dextents<int32_t, 2>(p.K_pad, p.N_pad));

    constexpr auto desc_mul = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_mul, execution_simdgroups<ZMXP_GEMM_NSG>> op_mul;

    const int ty_off = (int)(tile.y * SM);
    const int tx_off = (int)(tile.x * SN);

    auto sBr = Br_t.slice(0, ty_off);
    auto sBi = Bi_t.slice(0, ty_off);
    auto sAr = Ar_t.slice(0, tx_off);
    auto sAi = Ai_t.slice(0, tx_off);

    auto c1 = op_mul.get_destination_cooperative_tensor<decltype(sBr), decltype(sAr), float>();
    auto c2 = op_mul.get_destination_cooperative_tensor<decltype(sBr), decltype(sAr), float>();
    const int bmode = p.beta_mode;
    const float beta = p.beta;

    /* Real plane: Cr = beta*Cr + a_rr*(Ar*Br) + a_ii*(Ai*Bi) */
    const bool hrr = (a_rr != 0.0f);
    const bool hii = (a_ii != 0.0f);
    if (hrr && hii) {
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) { if (c1.is_valid_element(e)) c1[e] = 0.0f; }
        op_mul.run(sBr, sAr, c1);
        #pragma unroll
        for (uint16_t e = 0; e < c2.get_capacity(); ++e) { if (c2.is_valid_element(e)) c2[e] = 0.0f; }
        op_mul.run(sBi, sAi, c2);
        zmxp_epilogue_gemm_plane_2<CType>(c1, c2, Cr, p, tx_off, ty_off, SN, SM, a_rr, a_ii);
    } else if (hrr) {
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) { if (c1.is_valid_element(e)) c1[e] = 0.0f; }
        op_mul.run(sBr, sAr, c1);
        zmxp_epilogue_gemm_plane_1<CType>(c1, Cr, p, tx_off, ty_off, SN, SM, a_rr);
    } else if (hii) {
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) { if (c1.is_valid_element(e)) c1[e] = 0.0f; }
        op_mul.run(sBi, sAi, c1);
        zmxp_epilogue_gemm_plane_1<CType>(c1, Cr, p, tx_off, ty_off, SN, SM, a_ii);
    } else if (bmode != 1) {
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
            if (c1.is_valid_element(e)) {
                auto idx = c1.get_multidimensional_index(e);
                const int i = tx_off + idx[0];
                const int j = ty_off + idx[1];
                if (i < p.M && j < p.N) {
                    const size_t pos = (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    Cr[pos] = static_cast<CType>((bmode == 0) ? 0.0f : (beta * static_cast<float>(Cr[pos])));
                }
            }
        }
    }

    /* Imag plane: Ci = beta*Ci + a_ri*(Ar*Bi) + a_ir*(Ai*Br) */
    const bool hri = (a_ri != 0.0f);
    const bool hir = (a_ir != 0.0f);
    if (hri && hir) {
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) { if (c1.is_valid_element(e)) c1[e] = 0.0f; }
        op_mul.run(sBi, sAr, c1);
        #pragma unroll
        for (uint16_t e = 0; e < c2.get_capacity(); ++e) { if (c2.is_valid_element(e)) c2[e] = 0.0f; }
        op_mul.run(sBr, sAi, c2);
        zmxp_epilogue_gemm_plane_2<CType>(c1, c2, Ci, p, tx_off, ty_off, SN, SM, a_ri, a_ir);
    } else if (hri) {
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) { if (c1.is_valid_element(e)) c1[e] = 0.0f; }
        op_mul.run(sBi, sAr, c1);
        zmxp_epilogue_gemm_plane_1<CType>(c1, Ci, p, tx_off, ty_off, SN, SM, a_ri);
    } else if (hir) {
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) { if (c1.is_valid_element(e)) c1[e] = 0.0f; }
        op_mul.run(sBr, sAi, c1);
        zmxp_epilogue_gemm_plane_1<CType>(c1, Ci, p, tx_off, ty_off, SN, SM, a_ir);
    } else if (bmode != 1) {
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
            if (c1.is_valid_element(e)) {
                auto idx = c1.get_multidimensional_index(e);
                const int i = tx_off + idx[0];
                const int j = ty_off + idx[1];
                if (i < p.M && j < p.N) {
                    const size_t pos = (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    Ci[pos] = static_cast<CType>((bmode == 0) ? 0.0f : (beta * static_cast<float>(Ci[pos])));
                }
            }
        }
    }
}

/* ============================================================================
 * Zero-TGEM 2-Accumulator Lower-Triangular Complex HPD CHERK (0 B TGEM!)
 * Strict upper triangle (i < j) NEVER read or written; Im(diag) forced to 0.0f.
 * ============================================================================ */

template <typename TensorT, typename PtrT = TensorT, typename CType = float, bool UseDiagF32 = false>
inline void zmxp_cherk_lower_3m_impl(
    device PtrT *L_pack,
    device CType *Cr,
    device CType *Ci,
    device float *diag_r,
    constant ozaki_zmxp_gemm_params_t &p,
    float alpha_s,
    uint2 tgid)
{
    if (p.N <= 0 || p.K_pad <= 0) return;

    constexpr int SM = ZMXP_HERK_SM;
    constexpr int SN = ZMXP_HERK_SN;

    const uint2 tile = zmxp_map_herk_tile(tgid, p.N_pad, p.swizzle_log2);
    const int base_i = (int)(tile.x * SN);
    const int base_j = (int)(tile.y * SM);
    if (base_i + SN <= base_j) return;

    const size_t l_plane = (size_t)p.a_plane_rows * (size_t)p.K_pad;
    const size_t l_off = (size_t)p.a_row_off * (size_t)p.K_pad;

    auto Lr_t = tensor<device TensorT, dextents<int32_t, 2>, tensor_inline>(L_pack + l_off, dextents<int32_t, 2>(p.K_pad, p.N_pad));
    auto Li_t = tensor<device TensorT, dextents<int32_t, 2>, tensor_inline>(L_pack + l_plane + l_off, dextents<int32_t, 2>(p.K_pad, p.N_pad));
    auto Lp_t = tensor<device TensorT, dextents<int32_t, 2>, tensor_inline>(L_pack + 2u * l_plane + l_off, dextents<int32_t, 2>(p.K_pad, p.N_pad));
    auto Lm_t = tensor<device TensorT, dextents<int32_t, 2>, tensor_inline>(L_pack + 3u * l_plane + l_off, dextents<int32_t, 2>(p.K_pad, p.N_pad));

    constexpr auto desc_mul = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_mac = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<ZMXP_HERK_NSG>> op_mul;
    matmul2d<desc_mac, execution_simdgroups<ZMXP_HERK_NSG>> op_mac;

    auto sLr_y = Lr_t.slice(0, base_j);
    auto sLi_y = Li_t.slice(0, base_j);
    auto sLm_y = Lm_t.slice(0, base_j);
    auto sLr_x = Lr_t.slice(0, base_i);
    auto sLi_x = Li_t.slice(0, base_i);
    auto sLp_x = Lp_t.slice(0, base_i);

    auto c1 = op_mac.get_destination_cooperative_tensor<decltype(sLr_y), decltype(sLr_x), float>();
    auto c2 = op_mac.get_destination_cooperative_tensor<decltype(sLr_y), decltype(sLr_x), float>();

    /* Pass 1: c1 = P1 = Lr_x * Lr_y^T */
    #pragma unroll
    for (uint16_t e = 0; e < c1.get_capacity(); ++e) { if (c1.is_valid_element(e)) c1[e] = 0.0f; }
    op_mul.run(sLr_y, sLr_x, c1);

    /* Pass 2: c2 = P1 + P2 = Lr_x * Lr_y^T + Li_x * Li_y^T = Re(L * L^H) */
    #pragma unroll
    for (uint16_t e = 0; e < c2.get_capacity(); ++e) { if (c2.is_valid_element(e)) c2[e] = c1[e]; }
    op_mac.run(sLi_y, sLi_x, c2);

    /* Pass 3: c1 = 0.25*(P2 - P1) + Lp_x * Lm_y^T = 0.25 * Im(L * L^H) */
    #pragma unroll
    for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
        if (c1.is_valid_element(e)) {
            c1[e] = 0.25f * fma(-2.0f, c1[e], c2[e]);
        }
    }
    op_mac.run(sLm_y, sLp_x, c1);

    zmxp_epilogue_cherk_pair<CType, UseDiagF32>(
        c2, c1, Cr, Ci, diag_r, p, base_i, base_j, SN, SM, alpha_s, 4.0f * alpha_s);
}

template <typename TensorT, typename PtrT = TensorT, typename CType = float, bool UseDiagF32 = false>
inline void zmxp_cherk_lower_4m_impl(
    device PtrT *L_pack,
    device CType *Cr,
    device CType *Ci,
    device float *diag_r,
    constant ozaki_zmxp_gemm_params_t &p,
    float a_rr, float a_ii, float a_ir,
    uint2 tgid)
{
    if (p.N <= 0 || p.K_pad <= 0) return;

    constexpr int SM = ZMXP_HERK_SM;
    constexpr int SN = ZMXP_HERK_SN;

    const uint2 tile = zmxp_map_herk_tile(tgid, p.N_pad, p.swizzle_log2);
    const int base_i = (int)(tile.x * SN);
    const int base_j = (int)(tile.y * SM);
    if (base_i + SN <= base_j) return;

    const size_t l_plane = (size_t)p.a_plane_rows * (size_t)p.K_pad;
    const size_t l_off = (size_t)p.a_row_off * (size_t)p.K_pad;

    auto Lr_t = tensor<device TensorT, dextents<int32_t, 2>, tensor_inline>(L_pack + l_off, dextents<int32_t, 2>(p.K_pad, p.N_pad));
    auto Li_t = tensor<device TensorT, dextents<int32_t, 2>, tensor_inline>(L_pack + l_plane + l_off, dextents<int32_t, 2>(p.K_pad, p.N_pad));

    constexpr auto desc_mul = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_mac = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<ZMXP_HERK_NSG>> op_mul;
    matmul2d<desc_mac, execution_simdgroups<ZMXP_HERK_NSG>> op_mac;

    auto sLr_y = Lr_t.slice(0, base_j);
    auto sLi_y = Li_t.slice(0, base_j);
    auto sLr_x = Lr_t.slice(0, base_i);
    auto sLi_x = Li_t.slice(0, base_i);

    auto c1 = op_mac.get_destination_cooperative_tensor<decltype(sLr_y), decltype(sLr_x), float>();
    auto c2 = op_mac.get_destination_cooperative_tensor<decltype(sLr_y), decltype(sLr_x), float>();

    const float beta = p.beta;
    const int bmode = p.beta_mode;
    const bool strict_lower = (base_i > base_j + SM - 1);
    const bool full_tile = (base_i + SN <= p.N) && (base_j + SM <= p.N);

    /* Real lower part: Cr = beta*Cr + a_rr*(Lr*Lr^T) + a_ii*(Li*Li^T) */
    const bool hrr = (a_rr != 0.0f);
    const bool hii = (a_ii != 0.0f);
    if (hrr && hii) {
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) { if (c1.is_valid_element(e)) c1[e] = 0.0f; }
        op_mul.run(sLr_y, sLr_x, c1);
        #pragma unroll
        for (uint16_t e = 0; e < c2.get_capacity(); ++e) { if (c2.is_valid_element(e)) c2[e] = 0.0f; }
        op_mul.run(sLi_y, sLi_x, c2);
        if (strict_lower && full_tile && bmode == 1) {
            #pragma unroll
            for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
                if (c1.is_valid_element(e)) {
                    auto idx = c1.get_multidimensional_index(e);
                    const size_t pos =
                        (size_t)(p.c_col0 + base_j + idx[1]) * (size_t)p.c_ld +
                        (size_t)(p.c_row0 + base_i + idx[0]);
                    Cr[pos] = static_cast<CType>(fma(a_ii, c2[e], fma(a_rr, c1[e], static_cast<float>(Cr[pos]))));
                }
            }
        } else {
            #pragma unroll
            for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
                if (c1.is_valid_element(e)) {
                    auto idx = c1.get_multidimensional_index(e);
                    const int i = base_i + idx[0];
                    const int j = base_j + idx[1];
                    if (i >= j && i < p.N && j < p.N) {
                        const size_t pos = (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                        if constexpr (UseDiagF32) {
                            if (i == j) {
                                const int gi = p.c_row0 + i;
                                const float base = (bmode == 0) ? 0.0f : ((bmode == 1) ? diag_r[gi] : (beta * diag_r[gi]));
                                const float d1 = fma(a_ii, c2[e], fma(a_rr, c1[e], base));
                                diag_r[gi] = d1;
                                Cr[pos] = static_cast<CType>(d1);
                            } else {
                                const float cur = (bmode == 0) ? 0.0f : static_cast<float>(Cr[pos]);
                                const float base = (bmode == 0) ? 0.0f : ((bmode == 1) ? cur : (beta * cur));
                                Cr[pos] = static_cast<CType>(fma(a_ii, c2[e], fma(a_rr, c1[e], base)));
                            }
                        } else {
                            const float cur = (bmode == 0) ? 0.0f : static_cast<float>(Cr[pos]);
                            const float base = (bmode == 0) ? 0.0f : ((bmode == 1) ? cur : (beta * cur));
                            Cr[pos] = static_cast<CType>(fma(a_ii, c2[e], fma(a_rr, c1[e], base)));
                        }
                    }
                }
            }
        }
    } else if (hrr || hii) {
        const float a1 = hrr ? a_rr : a_ii;
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) { if (c1.is_valid_element(e)) c1[e] = 0.0f; }
        if (hrr) op_mul.run(sLr_y, sLr_x, c1);
        else     op_mul.run(sLi_y, sLi_x, c1);
        if (strict_lower && full_tile && bmode == 1) {
            #pragma unroll
            for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
                if (c1.is_valid_element(e)) {
                    auto idx = c1.get_multidimensional_index(e);
                    const size_t pos =
                        (size_t)(p.c_col0 + base_j + idx[1]) * (size_t)p.c_ld +
                        (size_t)(p.c_row0 + base_i + idx[0]);
                    Cr[pos] = static_cast<CType>(fma(a1, c1[e], static_cast<float>(Cr[pos])));
                }
            }
        } else {
            #pragma unroll
            for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
                if (c1.is_valid_element(e)) {
                    auto idx = c1.get_multidimensional_index(e);
                    const int i = base_i + idx[0];
                    const int j = base_j + idx[1];
                    if (i >= j && i < p.N && j < p.N) {
                        const size_t pos = (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                        if constexpr (UseDiagF32) {
                            if (i == j) {
                                const int gi = p.c_row0 + i;
                                const float base = (bmode == 0) ? 0.0f : ((bmode == 1) ? diag_r[gi] : (beta * diag_r[gi]));
                                const float d1 = fma(a1, c1[e], base);
                                diag_r[gi] = d1;
                                Cr[pos] = static_cast<CType>(d1);
                            } else {
                                const float cur = (bmode == 0) ? 0.0f : static_cast<float>(Cr[pos]);
                                const float base = (bmode == 0) ? 0.0f : ((bmode == 1) ? cur : (beta * cur));
                                Cr[pos] = static_cast<CType>(fma(a1, c1[e], base));
                            }
                        } else {
                            const float cur = (bmode == 0) ? 0.0f : static_cast<float>(Cr[pos]);
                            const float base = (bmode == 0) ? 0.0f : ((bmode == 1) ? cur : (beta * cur));
                            Cr[pos] = static_cast<CType>(fma(a1, c1[e], base));
                        }
                    }
                }
            }
        }
    } else if (bmode != 1) {
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
            if (c1.is_valid_element(e)) {
                auto idx = c1.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i >= j && i < p.N && j < p.N) {
                    const size_t pos = (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    if constexpr (UseDiagF32) {
                        if (i == j) {
                            const int gi = p.c_row0 + i;
                            const float d1 = (bmode == 0) ? 0.0f : (beta * diag_r[gi]);
                            diag_r[gi] = d1;
                            Cr[pos] = static_cast<CType>(d1);
                        } else {
                            Cr[pos] = static_cast<CType>((bmode == 0) ? 0.0f : (beta * static_cast<float>(Cr[pos])));
                        }
                    } else {
                        Cr[pos] = static_cast<CType>((bmode == 0) ? 0.0f : (beta * static_cast<float>(Cr[pos])));
                    }
                }
            }
        }
    }

    /* Imag strict-lower part: Ci = beta*Ci + a_ir*(Li*Lr^T - Lr*Li^T), diag = 0.0f */
    if (a_ir != 0.0f) {
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) { if (c1.is_valid_element(e)) c1[e] = 0.0f; }
        op_mul.run(sLi_y, sLr_x, c1); /* c1 = Lr_x * Li_y^T */
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) { if (c1.is_valid_element(e)) c1[e] = -c1[e]; }
        op_mac.run(sLr_y, sLi_x, c1); /* c1 = Li_x * Lr_y^T - Lr_x * Li_y^T */

        if (strict_lower && full_tile && bmode == 1) {
            #pragma unroll
            for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
                if (c1.is_valid_element(e)) {
                    auto idx = c1.get_multidimensional_index(e);
                    const size_t pos =
                        (size_t)(p.c_col0 + base_j + idx[1]) * (size_t)p.c_ld +
                        (size_t)(p.c_row0 + base_i + idx[0]);
                    Ci[pos] = static_cast<CType>(fma(a_ir, c1[e], static_cast<float>(Ci[pos])));
                }
            }
        } else {
            #pragma unroll
            for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
                if (c1.is_valid_element(e)) {
                    auto idx = c1.get_multidimensional_index(e);
                    const int i = base_i + idx[0];
                    const int j = base_j + idx[1];
                    if (i >= j && i < p.N && j < p.N) {
                        const size_t pos = (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                        if (i == j) Ci[pos] = static_cast<CType>(0.0f);
                        else if (bmode == 1) Ci[pos] = static_cast<CType>(fma(a_ir, c1[e], static_cast<float>(Ci[pos])));
                        else if (bmode == 0) Ci[pos] = static_cast<CType>(a_ir * c1[e]);
                        else Ci[pos] = static_cast<CType>(fma(a_ir, c1[e], beta * static_cast<float>(Ci[pos])));
                    }
                }
            }
        }
    } else if (!strict_lower || bmode != 1) {
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
            if (c1.is_valid_element(e)) {
                auto idx = c1.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i >= j && i < p.N && j < p.N) {
                    const size_t pos = (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    if (i == j || bmode == 0) Ci[pos] = static_cast<CType>(0.0f);
                    else if (bmode == 2) Ci[pos] = static_cast<CType>(beta * static_cast<float>(Ci[pos]));
                }
            }
        }
    }
}

/* ============================================================================
 * Optional 1-Accumulator Split Dual-Epilogue Kernel (for OZAKI_ZMXP_FUSED=0 A/B)
 * ============================================================================ */

template <typename TensorT, typename PtrT = TensorT>
inline void zmxp_gemm_1acc_dual_impl(
    device PtrT *A_plane,
    device PtrT *B_plane,
    device float *Cr,
    device float *Ci,
    constant ozaki_zmxp_1acc_params_t &p,
    uint2 tgid)
{
    if (p.M <= 0 || p.N <= 0 || p.K_pad <= 0) return;

    constexpr int SM = ZMXP_GEMM_SM;
    constexpr int SN = ZMXP_GEMM_SN;

    uint2 tile;
    if (p.lower_only != 0) {
        if (SM == SN) {
            tile = zmxp_swizzle_tri_xy(tgid.x, p.N_pad / SM, p.swizzle_log2);
        } else {
            tile = zmxp_swizzle_tile_xy(tgid, p.M_pad / SN, p.N_pad / SM, p.swizzle_log2);
            if (((int)tile.x + 1) * SN <= (int)tile.y * SM) return;
        }
    } else {
        tile = zmxp_swizzle_tile_xy(tgid, p.M_pad / SN, p.N_pad / SM, p.swizzle_log2);
    }

    auto A_t = tensor<device TensorT, dextents<int32_t, 2>, tensor_inline>(
        A_plane + (size_t)p.a_row_off * (size_t)p.K_pad, dextents<int32_t, 2>(p.K_pad, p.M_pad));
    auto B_t = tensor<device TensorT, dextents<int32_t, 2>, tensor_inline>(
        B_plane + (size_t)p.b_row_off * (size_t)p.K_pad, dextents<int32_t, 2>(p.K_pad, p.N_pad));

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<ZMXP_GEMM_NSG>> op;

    const int base_i = (int)(tile.x * SN);
    const int base_j = (int)(tile.y * SM);
    auto mLhs = B_t.slice(0, base_j);
    auto mRhs = A_t.slice(0, base_i);
    auto cT = op.get_destination_cooperative_tensor<decltype(mLhs), decltype(mRhs), float>();
    #pragma unroll
    for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
        if (cT.is_valid_element(e)) cT[e] = 0.0f;
    }
    op.run(mLhs, mRhs, cT);

    const float ar = p.alpha_r;
    const float ai = p.alpha_i;
    const int br = p.beta_r_mode;
    const int bi = p.beta_i_mode;
    const bool full = (base_i + SN <= p.M) && (base_j + SM <= p.N);
    const bool sl = (p.lower_only == 0) || (base_i > base_j + SM - 1);

    if (sl && full && br == 1 && bi == 1) {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const size_t pos =
                    (size_t)(p.c_col0 + base_j + idx[1]) * (size_t)p.c_ld +
                    (size_t)(p.c_row0 + base_i + idx[0]);
                const float v = cT[e];
                Cr[pos] = fma(ar, v, Cr[pos]);
                Ci[pos] = fma(ai, v, Ci[pos]);
            }
        }
    } else if (sl && full && br == -1 && bi == 1) {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const size_t pos =
                    (size_t)(p.c_col0 + base_j + idx[1]) * (size_t)p.c_ld +
                    (size_t)(p.c_row0 + base_i + idx[0]);
                Ci[pos] = fma(ai, cT[e], Ci[pos]);
            }
        }
    } else {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i < p.M && j < p.N && (p.lower_only == 0 || i >= j)) {
                    const size_t pos =
                        (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    const float v = cT[e];
                    if (br == 1) Cr[pos] = fma(ar, v, Cr[pos]);
                    else if (br == 0) Cr[pos] = ar * v;
                    if (bi >= 0) {
                        if (p.lower_only != 0 && i == j) Ci[pos] = 0.0f;
                        else if (bi == 1) Ci[pos] = fma(ai, v, Ci[pos]);
                        else if (bi == 0) Ci[pos] = ai * v;
                    }
                }
            }
        }
    }
}

/* ============================================================================
 * Dynamic Single-CB Dispatch Helpers (0 B TGEM + Lean Split 3M/4M Cond2!)
 * ============================================================================ */

template <typename TensorT, typename PtrT = TensorT, typename CType = float>
inline void zmxp_gemm_dyn_impl(
    device PtrT *A_pack,
    device PtrT *B_pack,
    device CType *Cr,
    device CType *Ci,
    constant ozaki_zmxp_gemm_params_t &p,
    device ozaki_zmxp_gpu_scale_t *sc,
    uint2 tgid)
{
    if (sc->bad_flag != 0u) return;
    if (sc->max_r_bits == 0u && sc->max_i_bits == 0u) return;

    if (sc->use_3m != 0u) {
        float a_s = p.alpha_rr;
        if (p.use_dyn_scale != 0) {
            const int sh = (p.dyn_is_self != 0) ? (2 * sc->shift_r_exp) : sc->shift_r_exp;
            a_s = p.alpha_rr * ldexp(1.0f, sh);
        }
        if (!isfinite(a_s)) {
            sc->bad_flag = 1u;
            return;
        }
        zmxp_gemm_3m_impl<TensorT, PtrT, CType>(A_pack, B_pack, Cr, Ci, p, a_s, tgid);
    } else {
        float arr = p.alpha_rr;
        float aii = p.alpha_ii;
        float ari = p.alpha_ri;
        float air = p.alpha_ir;
        if (sc->max_r_bits == 0u) {
            if (p.dyn_is_self != 0) { arr = 0.0f; ari = 0.0f; air = 0.0f; }
            else { arr = 0.0f; air = 0.0f; }
        }
        if (sc->max_i_bits == 0u) {
            if (p.dyn_is_self != 0) { aii = 0.0f; ari = 0.0f; air = 0.0f; }
            else { aii = 0.0f; ari = 0.0f; }
        }
        if (p.use_dyn_scale != 0) {
            if (p.dyn_is_self != 0) {
                arr *= ldexp(1.0f, 2 * sc->shift_r_exp);
                aii *= ldexp(1.0f, 2 * sc->shift_i_exp);
                const float sri = ldexp(1.0f, sc->shift_r_exp + sc->shift_i_exp);
                ari *= sri;
                air *= sri;
            } else {
                const float sr = ldexp(1.0f, sc->shift_r_exp);
                const float si = ldexp(1.0f, sc->shift_i_exp);
                arr *= sr;
                aii *= si;
                ari *= si;
                air *= sr;
            }
        }
        if (!isfinite(arr) || !isfinite(aii) || !isfinite(ari) || !isfinite(air)) {
            sc->bad_flag = 1u;
            return;
        }
        zmxp_gemm_4m_impl<TensorT, PtrT, CType>(A_pack, B_pack, Cr, Ci, p, arr, aii, ari, air, tgid);
    }
}

/* Split lean 2-scale conditional GEMM: use_dyn_scale bit 0 = A uses sc_a, bit 1 = B uses sc_b.
 * Splitting 3M and 4M into separate PSOs eliminates merged-branch register bloat! */
template <typename TensorT, typename PtrT = TensorT, typename CType = float>
inline void zmxp_gemm_3m_cond2_impl(
    device PtrT *A_pack,
    device PtrT *B_pack,
    device CType *Cr,
    device CType *Ci,
    constant ozaki_zmxp_gemm_params_t &p,
    device ozaki_zmxp_gpu_scale_t *sc_a,
    device ozaki_zmxp_gpu_scale_t *sc_b,
    uint2 tgid)
{
    const bool da = (p.use_dyn_scale & 1) != 0;
    const bool db = (p.use_dyn_scale & 2) != 0;
    if (da && (sc_a->bad_flag != 0u || sc_a->use_3m == 0u || (sc_a->max_r_bits == 0u && sc_a->max_i_bits == 0u))) return;
    if (db && (sc_b->bad_flag != 0u || sc_b->use_3m == 0u || (sc_b->max_r_bits == 0u && sc_b->max_i_bits == 0u))) return;
    int sh = 0;
    if (da) sh += sc_a->shift_r_exp;
    if (db) sh += sc_b->shift_r_exp;
    const float a_s = (sh != 0) ? (p.alpha_rr * ldexp(1.0f, sh)) : p.alpha_rr;
    if (!isfinite(a_s)) {
        if (da) sc_a->bad_flag = 1u;
        else if (db) sc_b->bad_flag = 1u;
        return;
    }
    zmxp_gemm_3m_impl<TensorT, PtrT, CType>(A_pack, B_pack, Cr, Ci, p, a_s, tgid);
}

template <typename TensorT, typename PtrT = TensorT, typename CType = float>
inline void zmxp_gemm_4m_cond2_impl(
    device PtrT *A_pack,
    device PtrT *B_pack,
    device CType *Cr,
    device CType *Ci,
    constant ozaki_zmxp_gemm_params_t &p,
    device ozaki_zmxp_gpu_scale_t *sc_a,
    device ozaki_zmxp_gpu_scale_t *sc_b,
    uint2 tgid)
{
    const bool da = (p.use_dyn_scale & 1) != 0;
    const bool db = (p.use_dyn_scale & 2) != 0;
    if (da && sc_a->bad_flag != 0u) return;
    if (db && sc_b->bad_flag != 0u) return;
    if (da && sc_a->max_r_bits == 0u && sc_a->max_i_bits == 0u) return;
    if (db && sc_b->max_r_bits == 0u && sc_b->max_i_bits == 0u) return;
    const bool a_3m = !da || (sc_a->use_3m != 0u);
    const bool b_3m = !db || (sc_b->use_3m != 0u);
    if (a_3m && b_3m) return;

    float arr = p.alpha_rr;
    float aii = p.alpha_ii;
    float ari = p.alpha_ri;
    float air = p.alpha_ir;
    int e_rr = 0, e_ii = 0, e_ri = 0, e_ir = 0;
    if (da) {
        if (sc_a->max_r_bits == 0u) { arr = 0.0f; ari = 0.0f; }
        if (sc_a->max_i_bits == 0u) { aii = 0.0f; air = 0.0f; }
        e_rr += sc_a->shift_r_exp; e_ri += sc_a->shift_r_exp;
        e_ii += sc_a->shift_i_exp; e_ir += sc_a->shift_i_exp;
    }
    if (db) {
        if (sc_b->max_r_bits == 0u) { arr = 0.0f; air = 0.0f; }
        if (sc_b->max_i_bits == 0u) { aii = 0.0f; ari = 0.0f; }
        e_rr += sc_b->shift_r_exp; e_ir += sc_b->shift_r_exp;
        e_ii += sc_b->shift_i_exp; e_ri += sc_b->shift_i_exp;
    }
    if (arr != 0.0f && e_rr != 0) arr *= ldexp(1.0f, e_rr);
    if (aii != 0.0f && e_ii != 0) aii *= ldexp(1.0f, e_ii);
    if (ari != 0.0f && e_ri != 0) ari *= ldexp(1.0f, e_ri);
    if (air != 0.0f && e_ir != 0) air *= ldexp(1.0f, e_ir);
    if (!isfinite(arr) || !isfinite(aii) || !isfinite(ari) || !isfinite(air)) {
        if (da) sc_a->bad_flag = 1u;
        else if (db) sc_b->bad_flag = 1u;
        return;
    }
    zmxp_gemm_4m_impl<TensorT, PtrT, CType>(A_pack, B_pack, Cr, Ci, p, arr, aii, ari, air, tgid);
}

template <typename TensorT, typename PtrT = TensorT, typename CType = float, bool UseDiagF32 = false>
inline void zmxp_cherk_lower_dyn_impl(
    device PtrT *L_pack,
    device CType *Cr,
    device CType *Ci,
    device float *diag_r,
    constant ozaki_zmxp_gemm_params_t &p,
    device ozaki_zmxp_gpu_scale_t *sc,
    uint2 tgid)
{
    if (sc->bad_flag != 0u) return;
    if (sc->max_r_bits == 0u && sc->max_i_bits == 0u) return;

    if (sc->use_3m != 0u) {
        const float a_s = (p.use_dyn_scale != 0)
            ? (p.alpha_rr * ldexp(1.0f, 2 * sc->shift_r_exp))
            : p.alpha_rr;
        if (!isfinite(a_s)) {
            sc->bad_flag = 1u;
            return;
        }
        zmxp_cherk_lower_3m_impl<TensorT, PtrT, CType, UseDiagF32>(L_pack, Cr, Ci, diag_r, p, a_s, tgid);
    } else {
        float arr = (sc->max_r_bits != 0u) ? p.alpha_rr : 0.0f;
        float aii = (sc->max_i_bits != 0u) ? p.alpha_ii : 0.0f;
        float air = (sc->max_r_bits != 0u && sc->max_i_bits != 0u) ? p.alpha_ir : 0.0f;
        if (p.use_dyn_scale != 0) {
            arr *= ldexp(1.0f, 2 * sc->shift_r_exp);
            aii *= ldexp(1.0f, 2 * sc->shift_i_exp);
            air *= ldexp(1.0f, sc->shift_r_exp + sc->shift_i_exp);
        }
        if (!isfinite(arr) || !isfinite(aii) || !isfinite(air)) {
            sc->bad_flag = 1u;
            return;
        }
        zmxp_cherk_lower_4m_impl<TensorT, PtrT, CType, UseDiagF32>(L_pack, Cr, Ci, diag_r, p, arr, aii, air, tgid);
    }
}

template <typename TensorT, typename PtrT = TensorT, typename CType = float, bool UseDiagF32 = false>
inline void zmxp_cherk_lower_3m_cond_impl(
    device PtrT *L_pack,
    device CType *Cr,
    device CType *Ci,
    device float *diag_r,
    constant ozaki_zmxp_gemm_params_t &p,
    device ozaki_zmxp_gpu_scale_t *sc,
    uint2 tgid)
{
    if (sc->bad_flag != 0u || sc->use_3m == 0u || (sc->max_r_bits == 0u && sc->max_i_bits == 0u)) return;
    const float a_s = (p.use_dyn_scale != 0)
        ? (p.alpha_rr * ldexp(1.0f, 2 * sc->shift_r_exp))
        : p.alpha_rr;
    if (!isfinite(a_s)) {
        sc->bad_flag = 1u;
        return;
    }
    zmxp_cherk_lower_3m_impl<TensorT, PtrT, CType, UseDiagF32>(L_pack, Cr, Ci, diag_r, p, a_s, tgid);
}

template <typename TensorT, typename PtrT = TensorT, typename CType = float, bool UseDiagF32 = false>
inline void zmxp_cherk_lower_4m_cond_impl(
    device PtrT *L_pack,
    device CType *Cr,
    device CType *Ci,
    device float *diag_r,
    constant ozaki_zmxp_gemm_params_t &p,
    device ozaki_zmxp_gpu_scale_t *sc,
    uint2 tgid)
{
    if (sc->bad_flag != 0u || sc->use_3m != 0u || (sc->max_r_bits == 0u && sc->max_i_bits == 0u)) return;
    float arr = (sc->max_r_bits != 0u) ? p.alpha_rr : 0.0f;
    float aii = (sc->max_i_bits != 0u) ? p.alpha_ii : 0.0f;
    float air = (sc->max_r_bits != 0u && sc->max_i_bits != 0u) ? p.alpha_ir : 0.0f;
    if (p.use_dyn_scale != 0) {
        arr *= ldexp(1.0f, 2 * sc->shift_r_exp);
        aii *= ldexp(1.0f, 2 * sc->shift_i_exp);
        air *= ldexp(1.0f, sc->shift_r_exp + sc->shift_i_exp);
    }
    if (!isfinite(arr) || !isfinite(aii) || !isfinite(air)) {
        sc->bad_flag = 1u;
        return;
    }
    zmxp_cherk_lower_4m_impl<TensorT, PtrT, CType, UseDiagF32>(L_pack, Cr, Ci, diag_r, p, arr, aii, air, tgid);
}

/* ============================================================================
 * Exported Compute Kernels
 * ============================================================================ */

#if !ZMXP_ENABLE_BF16 && !ZMXP_ENABLE_FP8

/* Single-pass planar (Ar, Ai) max_abs + finiteness reduction for Schedule A+.
 * Scans ColMajor rectangle [rows x cols] at (src_row0, src_col0), stride src_ld. */
kernel void zmxp_panel_reduce_max_planar_f32(
    device const float *src_r [[buffer(0)]],
    device const float *src_i [[buffer(1)]],
    device atomic_uint *scale_raw [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint num_tgs [[threadgroups_per_grid]])
{
    threadgroup uint sh_mr[256];
    threadgroup uint sh_mi[256];
    threadgroup uint sh_bad[256];
    zmxp_panel_reduce_max_planar_impl<float>(
        src_r, src_i, scale_raw, p, sh_mr, sh_mi, sh_bad, tgid, tid, tg_size, num_tgs);
}

kernel void zmxp_panel_reduce_max_planar_r16_f16(
    device const half *src_r [[buffer(0)]],
    device const half *src_i [[buffer(1)]],
    device atomic_uint *scale_raw [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint num_tgs [[threadgroups_per_grid]])
{
    threadgroup uint sh_mr[256];
    threadgroup uint sh_mi[256];
    threadgroup uint sh_bad[256];
    zmxp_panel_reduce_max_planar_impl<half>(
        src_r, src_i, scale_raw, p, sh_mr, sh_mi, sh_bad, tgid, tid, tg_size, num_tgs);
}

kernel void zmxp_panel_finalize_scale_planar_f32(
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(0)]],
    constant ozaki_zmxp_finalize_params_t &fp [[buffer(1)]])
{
    const uint mr = sc->max_r_bits;
    const uint mi = sc->max_i_bits;
    if (sc->bad_flag != 0u || (mr == 0u && mi == 0u)) {
        sc->use_3m = 0u;
        sc->shift_r_exp = 0;
        sc->shift_i_exp = 0;
        sc->scale_r_down = 1.0f;
        sc->scale_i_down = 1.0f;
        return;
    }

    int er = (mr != 0u) ? ((int)((mr >> 23) & 0xFFu) - 127) : 0;
    int ei = (mi != 0u) ? ((int)((mi >> 23) & 0xFFu) - 127) : 0;
    if (er > 120) er = 120;
    if (er < -120) er = -120;
    if (ei > 120) ei = 120;
    if (ei < -120) ei = -120;

    const int diff = (er >= ei) ? (er - ei) : (ei - er);
    const bool ok_3m = (fp.allow_3m != 0) && (mr != 0u) && (mi != 0u) && (diff <= fp.imbal_bits);
    sc->use_3m = ok_3m ? 1u : 0u;

    if (fp.is_fp32 != 0) {
        sc->shift_r_exp = 0;
        sc->shift_i_exp = 0;
        sc->scale_r_down = 1.0f;
        sc->scale_i_down = 1.0f;
    } else if (ok_3m) {
        const int ej = (er >= ei) ? er : ei;
        sc->shift_r_exp = ej;
        sc->shift_i_exp = ej;
        const float sd = ldexp(1.0f, -ej);
        sc->scale_r_down = sd;
        sc->scale_i_down = sd;
    } else {
        sc->shift_r_exp = er;
        sc->shift_i_exp = ei;
        sc->scale_r_down = (mr != 0u) ? ldexp(1.0f, -er) : 1.0f;
        sc->scale_i_down = (mi != 0u) ? ldexp(1.0f, -ei) : 1.0f;
    }
}

/* ---- Pack kernels (FP32 & FP16 — FP32-resident & 2B-resident half) ---- */
kernel void zmxp_pack_col_trans_f32(
    device const float *src_r [[buffer(0)]],
    device const float *src_i [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup float sh_r[32][33];
    threadgroup float sh_i[32][33];
    zmxp_pack_col_trans_impl<float>(src_r, src_i, dst, p, p.scale_r, p.scale_i, p.mode, sh_r, sh_i, tgid, tid);
}

kernel void zmxp_pack_col_trans_dyn_f32(
    device const float *src_r [[buffer(0)]],
    device const float *src_i [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    device const ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    if (sc->bad_flag != 0u) return;
    threadgroup float sh_r[32][33];
    threadgroup float sh_i[32][33];
    const int mode = (sc->use_3m != 0u) ? p.mode : 0;
    zmxp_pack_col_trans_impl<float>(src_r, src_i, dst, p, 1.0f, 1.0f, mode, sh_r, sh_i, tgid, tid);
}

kernel void zmxp_pack_col_copy_f32(
    device const float *src_r [[buffer(0)]],
    device const float *src_i [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    zmxp_pack_col_copy_impl<float>(src_r, src_i, dst, p, p.scale_r, p.scale_i, p.mode, gid);
}

kernel void zmxp_pack_col_copy_dyn_f32(
    device const float *src_r [[buffer(0)]],
    device const float *src_i [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    device const ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (sc->bad_flag != 0u) return;
    const int mode = (sc->use_3m != 0u) ? p.mode : 0;
    zmxp_pack_col_copy_impl<float>(src_r, src_i, dst, p, 1.0f, 1.0f, mode, gid);
}

kernel void zmxp_pack_col_trans_f16(
    device const float *src_r [[buffer(0)]],
    device const float *src_i [[buffer(1)]],
    device half *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup float sh_r[32][33];
    threadgroup float sh_i[32][33];
    zmxp_pack_col_trans_impl<half>(src_r, src_i, dst, p, p.scale_r, p.scale_i, p.mode, sh_r, sh_i, tgid, tid);
}

kernel void zmxp_pack_col_trans_dyn_f16(
    device const float *src_r [[buffer(0)]],
    device const float *src_i [[buffer(1)]],
    device half *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    device const ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    if (sc->bad_flag != 0u) return;
    threadgroup float sh_r[32][33];
    threadgroup float sh_i[32][33];
    const int mode = (sc->use_3m != 0u) ? p.mode : 0;
    zmxp_pack_col_trans_impl<half>(src_r, src_i, dst, p, sc->scale_r_down, sc->scale_i_down, mode, sh_r, sh_i, tgid, tid);
}

kernel void zmxp_pack_col_copy_f16(
    device const float *src_r [[buffer(0)]],
    device const float *src_i [[buffer(1)]],
    device half *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    zmxp_pack_col_copy_impl<half>(src_r, src_i, dst, p, p.scale_r, p.scale_i, p.mode, gid);
}

kernel void zmxp_pack_col_copy_dyn_f16(
    device const float *src_r [[buffer(0)]],
    device const float *src_i [[buffer(1)]],
    device half *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    device const ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (sc->bad_flag != 0u) return;
    const int mode = (sc->use_3m != 0u) ? p.mode : 0;
    zmxp_pack_col_copy_impl<half>(src_r, src_i, dst, p, sc->scale_r_down, sc->scale_i_down, mode, gid);
}

kernel void zmxp_pack_col_trans_r16_f16(
    device const half *src_r [[buffer(0)]],
    device const half *src_i [[buffer(1)]],
    device half *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup float sh_r[32][33];
    threadgroup float sh_i[32][33];
    zmxp_pack_col_trans_impl<half, half>(src_r, src_i, dst, p, p.scale_r, p.scale_i, p.mode, sh_r, sh_i, tgid, tid);
}

kernel void zmxp_pack_col_trans_dyn_r16_f16(
    device const half *src_r [[buffer(0)]],
    device const half *src_i [[buffer(1)]],
    device half *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    device const ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    if (sc->bad_flag != 0u) return;
    threadgroup float sh_r[32][33];
    threadgroup float sh_i[32][33];
    const int mode = (sc->use_3m != 0u) ? p.mode : 0;
    zmxp_pack_col_trans_impl<half, half>(src_r, src_i, dst, p, sc->scale_r_down, sc->scale_i_down, mode, sh_r, sh_i, tgid, tid);
}

kernel void zmxp_pack_col_copy_r16_f16(
    device const half *src_r [[buffer(0)]],
    device const half *src_i [[buffer(1)]],
    device half *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    zmxp_pack_col_copy_impl<half, half>(src_r, src_i, dst, p, p.scale_r, p.scale_i, p.mode, gid);
}

kernel void zmxp_pack_col_copy_dyn_r16_f16(
    device const half *src_r [[buffer(0)]],
    device const half *src_i [[buffer(1)]],
    device half *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    device const ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (sc->bad_flag != 0u) return;
    const int mode = (sc->use_3m != 0u) ? p.mode : 0;
    zmxp_pack_col_copy_impl<half, half>(src_r, src_i, dst, p, sc->scale_r_down, sc->scale_i_down, mode, gid);
}

/* ---- GPU SIMDgroup-per-Column Planar CLASWP (Base: FP32 & 2B FP16) ---- */
kernel void zmxp_laswp_col_f32(
    device float *Cr [[buffer(0)]],
    device float *Ci [[buffer(1)]],
    device const uint32_t *offsets [[buffer(2)]],
    device const uint32_t *rows [[buffer(3)]],
    constant ozaki_zmxp_laswp_params_t &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_count [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_size [[threads_per_simdgroup]])
{
    zmxp_laswp_col_sg_impl<float, false>(
        Cr, Ci, offsets, rows, p, nullptr, nullptr, tgid, sg_id, sg_count, lane, sg_size);
}

kernel void zmxp_laswp_col_r16_f16(
    device half *Cr [[buffer(0)]],
    device half *Ci [[buffer(1)]],
    device const uint32_t *offsets [[buffer(2)]],
    device const uint32_t *rows [[buffer(3)]],
    constant ozaki_zmxp_laswp_params_t &p [[buffer(4)]],
    device float *diag_r [[buffer(5)]],
    device float *diag_i [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_count [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_size [[threads_per_simdgroup]])
{
    zmxp_laswp_col_sg_impl<half, true>(
        Cr, Ci, offsets, rows, p, diag_r, diag_i, tgid, sg_id, sg_count, lane, sg_size);
}

/* ---- GEMM & CHERK kernels (100% Zero-TGEM 2-Accum + Split Lean Cond2!) ---- */
kernel void zmxp_gemm_3m_f32(
    device float *A_pack [[buffer(0)]],
    device float *B_pack [[buffer(1)]],
    device float *Cr [[buffer(2)]],
    device float *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_3m_impl<float>(A_pack, B_pack, Cr, Ci, p, p.alpha_rr, tgid);
}

kernel void zmxp_gemm_4m_f32(
    device float *A_pack [[buffer(0)]],
    device float *B_pack [[buffer(1)]],
    device float *Cr [[buffer(2)]],
    device float *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_4m_impl<float>(A_pack, B_pack, Cr, Ci, p, p.alpha_rr, p.alpha_ii, p.alpha_ri, p.alpha_ir, tgid);
}

kernel void zmxp_gemm_dyn_f32(
    device float *A_pack [[buffer(0)]],
    device float *B_pack [[buffer(1)]],
    device float *Cr [[buffer(2)]],
    device float *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_dyn_impl<float>(A_pack, B_pack, Cr, Ci, p, sc, tgid);
}

kernel void zmxp_cherk_3m_f32(
    device float *L_pack [[buffer(0)]],
    device float *Cr [[buffer(1)]],
    device float *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_3m_impl<float>(L_pack, Cr, Ci, Cr, p, p.alpha_rr, tgid);
}

kernel void zmxp_cherk_4m_f32(
    device float *L_pack [[buffer(0)]],
    device float *Cr [[buffer(1)]],
    device float *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_4m_impl<float>(L_pack, Cr, Ci, Cr, p, p.alpha_rr, p.alpha_ii, p.alpha_ir, tgid);
}

kernel void zmxp_cherk_dyn_f32(
    device float *L_pack [[buffer(0)]],
    device float *Cr [[buffer(1)]],
    device float *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_dyn_impl<float>(L_pack, Cr, Ci, Cr, p, sc, tgid);
}

kernel void zmxp_gemm_1acc_f32(
    device float *A_plane [[buffer(0)]],
    device float *B_plane [[buffer(1)]],
    device float *Cr [[buffer(2)]],
    device float *Ci [[buffer(3)]],
    constant ozaki_zmxp_1acc_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_1acc_dual_impl<float>(A_plane, B_plane, Cr, Ci, p, tgid);
}

kernel void zmxp_gemm_3m_f16(
    device half *A_pack [[buffer(0)]],
    device half *B_pack [[buffer(1)]],
    device float *Cr [[buffer(2)]],
    device float *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_3m_impl<half>(A_pack, B_pack, Cr, Ci, p, p.alpha_rr, tgid);
}

kernel void zmxp_gemm_4m_f16(
    device half *A_pack [[buffer(0)]],
    device half *B_pack [[buffer(1)]],
    device float *Cr [[buffer(2)]],
    device float *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_4m_impl<half>(A_pack, B_pack, Cr, Ci, p, p.alpha_rr, p.alpha_ii, p.alpha_ri, p.alpha_ir, tgid);
}

kernel void zmxp_gemm_dyn_f16(
    device half *A_pack [[buffer(0)]],
    device half *B_pack [[buffer(1)]],
    device float *Cr [[buffer(2)]],
    device float *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_dyn_impl<half>(A_pack, B_pack, Cr, Ci, p, sc, tgid);
}

kernel void zmxp_cherk_3m_f16(
    device half *L_pack [[buffer(0)]],
    device float *Cr [[buffer(1)]],
    device float *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_3m_impl<half>(L_pack, Cr, Ci, Cr, p, p.alpha_rr, tgid);
}

kernel void zmxp_cherk_4m_f16(
    device half *L_pack [[buffer(0)]],
    device float *Cr [[buffer(1)]],
    device float *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_4m_impl<half>(L_pack, Cr, Ci, Cr, p, p.alpha_rr, p.alpha_ii, p.alpha_ir, tgid);
}

kernel void zmxp_cherk_dyn_f16(
    device half *L_pack [[buffer(0)]],
    device float *Cr [[buffer(1)]],
    device float *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_dyn_impl<half>(L_pack, Cr, Ci, Cr, p, sc, tgid);
}

kernel void zmxp_gemm_1acc_f16(
    device half *A_plane [[buffer(0)]],
    device half *B_plane [[buffer(1)]],
    device float *Cr [[buffer(2)]],
    device float *Ci [[buffer(3)]],
    constant ozaki_zmxp_1acc_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_1acc_dual_impl<half>(A_plane, B_plane, Cr, Ci, p, tgid);
}

/* ---- 2-Byte Resident FP16 GEMM & CHERK (0 B TGEM + Split Lean Cond2!) ---- */
kernel void zmxp_gemm_3m_r16_f16(
    device half *A_pack [[buffer(0)]],
    device half *B_pack [[buffer(1)]],
    device half *Cr [[buffer(2)]],
    device half *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_3m_impl<half, half, half>(A_pack, B_pack, Cr, Ci, p, p.alpha_rr, tgid);
}

kernel void zmxp_gemm_4m_r16_f16(
    device half *A_pack [[buffer(0)]],
    device half *B_pack [[buffer(1)]],
    device half *Cr [[buffer(2)]],
    device half *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_4m_impl<half, half, half>(A_pack, B_pack, Cr, Ci, p, p.alpha_rr, p.alpha_ii, p.alpha_ri, p.alpha_ir, tgid);
}

kernel void zmxp_gemm_dyn_r16_f16(
    device half *A_pack [[buffer(0)]],
    device half *B_pack [[buffer(1)]],
    device half *Cr [[buffer(2)]],
    device half *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_dyn_impl<half, half, half>(A_pack, B_pack, Cr, Ci, p, sc, tgid);
}

kernel void zmxp_gemm_3m_cond2_r16_f16(
    device half *A_pack [[buffer(0)]],
    device half *B_pack [[buffer(1)]],
    device half *Cr [[buffer(2)]],
    device half *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    device ozaki_zmxp_gpu_scale_t *sc_a [[buffer(5)]],
    device ozaki_zmxp_gpu_scale_t *sc_b [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_3m_cond2_impl<half, half, half>(A_pack, B_pack, Cr, Ci, p, sc_a, sc_b, tgid);
}

kernel void zmxp_gemm_4m_cond2_r16_f16(
    device half *A_pack [[buffer(0)]],
    device half *B_pack [[buffer(1)]],
    device half *Cr [[buffer(2)]],
    device half *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    device ozaki_zmxp_gpu_scale_t *sc_a [[buffer(5)]],
    device ozaki_zmxp_gpu_scale_t *sc_b [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_4m_cond2_impl<half, half, half>(A_pack, B_pack, Cr, Ci, p, sc_a, sc_b, tgid);
}

kernel void zmxp_cherk_3m_r16_f16(
    device half *L_pack [[buffer(0)]],
    device half *Cr [[buffer(1)]],
    device half *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    device float *diag_r [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_3m_impl<half, half, half, true>(L_pack, Cr, Ci, diag_r, p, p.alpha_rr, tgid);
}

kernel void zmxp_cherk_4m_r16_f16(
    device half *L_pack [[buffer(0)]],
    device half *Cr [[buffer(1)]],
    device half *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    device float *diag_r [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_4m_impl<half, half, half, true>(L_pack, Cr, Ci, diag_r, p, p.alpha_rr, p.alpha_ii, p.alpha_ir, tgid);
}

kernel void zmxp_cherk_dyn_r16_f16(
    device half *L_pack [[buffer(0)]],
    device half *Cr [[buffer(1)]],
    device half *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    device float *diag_r [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_dyn_impl<half, half, half, true>(L_pack, Cr, Ci, diag_r, p, sc, tgid);
}

kernel void zmxp_cherk_3m_cond_r16_f16(
    device half *L_pack [[buffer(0)]],
    device half *Cr [[buffer(1)]],
    device half *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    device float *diag_r [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_3m_cond_impl<half, half, half, true>(L_pack, Cr, Ci, diag_r, p, sc, tgid);
}

kernel void zmxp_cherk_4m_cond_r16_f16(
    device half *L_pack [[buffer(0)]],
    device half *Cr [[buffer(1)]],
    device half *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    device float *diag_r [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_4m_cond_impl<half, half, half, true>(L_pack, Cr, Ci, diag_r, p, sc, tgid);
}

#elif ZMXP_ENABLE_BF16

/* Compiled lazily in a separate Metal library so devices without bfloat
 * matmul2d support never break FP32/FP16 compilation. */

kernel void zmxp_panel_reduce_max_planar_r16_bf16(
    device const bfloat *src_r [[buffer(0)]],
    device const bfloat *src_i [[buffer(1)]],
    device atomic_uint *scale_raw [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint num_tgs [[threadgroups_per_grid]])
{
    threadgroup uint sh_mr[256];
    threadgroup uint sh_mi[256];
    threadgroup uint sh_bad[256];
    zmxp_panel_reduce_max_planar_impl<bfloat>(
        src_r, src_i, scale_raw, p, sh_mr, sh_mi, sh_bad, tgid, tid, tg_size, num_tgs);
}

kernel void zmxp_pack_col_trans_bf16(
    device const float *src_r [[buffer(0)]],
    device const float *src_i [[buffer(1)]],
    device bfloat *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup float sh_r[32][33];
    threadgroup float sh_i[32][33];
    zmxp_pack_col_trans_impl<bfloat>(src_r, src_i, dst, p, p.scale_r, p.scale_i, p.mode, sh_r, sh_i, tgid, tid);
}

kernel void zmxp_pack_col_trans_dyn_bf16(
    device const float *src_r [[buffer(0)]],
    device const float *src_i [[buffer(1)]],
    device bfloat *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    device const ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    if (sc->bad_flag != 0u) return;
    threadgroup float sh_r[32][33];
    threadgroup float sh_i[32][33];
    const int mode = (sc->use_3m != 0u) ? p.mode : 0;
    zmxp_pack_col_trans_impl<bfloat>(src_r, src_i, dst, p, sc->scale_r_down, sc->scale_i_down, mode, sh_r, sh_i, tgid, tid);
}

kernel void zmxp_pack_col_copy_bf16(
    device const float *src_r [[buffer(0)]],
    device const float *src_i [[buffer(1)]],
    device bfloat *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    zmxp_pack_col_copy_impl<bfloat>(src_r, src_i, dst, p, p.scale_r, p.scale_i, p.mode, gid);
}

kernel void zmxp_pack_col_copy_dyn_bf16(
    device const float *src_r [[buffer(0)]],
    device const float *src_i [[buffer(1)]],
    device bfloat *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    device const ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (sc->bad_flag != 0u) return;
    const int mode = (sc->use_3m != 0u) ? p.mode : 0;
    zmxp_pack_col_copy_impl<bfloat>(src_r, src_i, dst, p, sc->scale_r_down, sc->scale_i_down, mode, gid);
}

kernel void zmxp_pack_col_trans_r16_bf16(
    device const bfloat *src_r [[buffer(0)]],
    device const bfloat *src_i [[buffer(1)]],
    device bfloat *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup float sh_r[32][33];
    threadgroup float sh_i[32][33];
    zmxp_pack_col_trans_impl<bfloat, bfloat>(src_r, src_i, dst, p, p.scale_r, p.scale_i, p.mode, sh_r, sh_i, tgid, tid);
}

kernel void zmxp_pack_col_trans_dyn_r16_bf16(
    device const bfloat *src_r [[buffer(0)]],
    device const bfloat *src_i [[buffer(1)]],
    device bfloat *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    device const ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    if (sc->bad_flag != 0u) return;
    threadgroup float sh_r[32][33];
    threadgroup float sh_i[32][33];
    const int mode = (sc->use_3m != 0u) ? p.mode : 0;
    zmxp_pack_col_trans_impl<bfloat, bfloat>(src_r, src_i, dst, p, sc->scale_r_down, sc->scale_i_down, mode, sh_r, sh_i, tgid, tid);
}

kernel void zmxp_pack_col_copy_r16_bf16(
    device const bfloat *src_r [[buffer(0)]],
    device const bfloat *src_i [[buffer(1)]],
    device bfloat *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    zmxp_pack_col_copy_impl<bfloat, bfloat>(src_r, src_i, dst, p, p.scale_r, p.scale_i, p.mode, gid);
}

kernel void zmxp_pack_col_copy_dyn_r16_bf16(
    device const bfloat *src_r [[buffer(0)]],
    device const bfloat *src_i [[buffer(1)]],
    device bfloat *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    device const ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (sc->bad_flag != 0u) return;
    const int mode = (sc->use_3m != 0u) ? p.mode : 0;
    zmxp_pack_col_copy_impl<bfloat, bfloat>(src_r, src_i, dst, p, sc->scale_r_down, sc->scale_i_down, mode, gid);
}

kernel void zmxp_laswp_col_r16_bf16(
    device bfloat *Cr [[buffer(0)]],
    device bfloat *Ci [[buffer(1)]],
    device const uint32_t *offsets [[buffer(2)]],
    device const uint32_t *rows [[buffer(3)]],
    constant ozaki_zmxp_laswp_params_t &p [[buffer(4)]],
    device float *diag_r [[buffer(5)]],
    device float *diag_i [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_count [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_size [[threads_per_simdgroup]])
{
    zmxp_laswp_col_sg_impl<bfloat, true>(
        Cr, Ci, offsets, rows, p, diag_r, diag_i, tgid, sg_id, sg_count, lane, sg_size);
}

kernel void zmxp_gemm_3m_bf16(
    device bfloat *A_pack [[buffer(0)]],
    device bfloat *B_pack [[buffer(1)]],
    device float *Cr [[buffer(2)]],
    device float *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_3m_impl<bfloat>(A_pack, B_pack, Cr, Ci, p, p.alpha_rr, tgid);
}

kernel void zmxp_gemm_4m_bf16(
    device bfloat *A_pack [[buffer(0)]],
    device bfloat *B_pack [[buffer(1)]],
    device float *Cr [[buffer(2)]],
    device float *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_4m_impl<bfloat>(A_pack, B_pack, Cr, Ci, p, p.alpha_rr, p.alpha_ii, p.alpha_ri, p.alpha_ir, tgid);
}

kernel void zmxp_gemm_dyn_bf16(
    device bfloat *A_pack [[buffer(0)]],
    device bfloat *B_pack [[buffer(1)]],
    device float *Cr [[buffer(2)]],
    device float *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_dyn_impl<bfloat>(A_pack, B_pack, Cr, Ci, p, sc, tgid);
}

kernel void zmxp_cherk_3m_bf16(
    device bfloat *L_pack [[buffer(0)]],
    device float *Cr [[buffer(1)]],
    device float *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_3m_impl<bfloat>(L_pack, Cr, Ci, Cr, p, p.alpha_rr, tgid);
}

kernel void zmxp_cherk_4m_bf16(
    device bfloat *L_pack [[buffer(0)]],
    device float *Cr [[buffer(1)]],
    device float *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_4m_impl<bfloat>(L_pack, Cr, Ci, Cr, p, p.alpha_rr, p.alpha_ii, p.alpha_ir, tgid);
}

kernel void zmxp_cherk_dyn_bf16(
    device bfloat *L_pack [[buffer(0)]],
    device float *Cr [[buffer(1)]],
    device float *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_dyn_impl<bfloat>(L_pack, Cr, Ci, Cr, p, sc, tgid);
}

kernel void zmxp_gemm_1acc_bf16(
    device bfloat *A_plane [[buffer(0)]],
    device bfloat *B_plane [[buffer(1)]],
    device float *Cr [[buffer(2)]],
    device float *Ci [[buffer(3)]],
    constant ozaki_zmxp_1acc_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_1acc_dual_impl<bfloat>(A_plane, B_plane, Cr, Ci, p, tgid);
}

/* ---- 2-Byte Resident BF16 GEMM & CHERK (0 B TGEM + Split Lean Cond2!) ---- */
kernel void zmxp_gemm_3m_r16_bf16(
    device bfloat *A_pack [[buffer(0)]],
    device bfloat *B_pack [[buffer(1)]],
    device bfloat *Cr [[buffer(2)]],
    device bfloat *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_3m_impl<bfloat, bfloat, bfloat>(A_pack, B_pack, Cr, Ci, p, p.alpha_rr, tgid);
}

kernel void zmxp_gemm_4m_r16_bf16(
    device bfloat *A_pack [[buffer(0)]],
    device bfloat *B_pack [[buffer(1)]],
    device bfloat *Cr [[buffer(2)]],
    device bfloat *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_4m_impl<bfloat, bfloat, bfloat>(A_pack, B_pack, Cr, Ci, p, p.alpha_rr, p.alpha_ii, p.alpha_ri, p.alpha_ir, tgid);
}

kernel void zmxp_gemm_dyn_r16_bf16(
    device bfloat *A_pack [[buffer(0)]],
    device bfloat *B_pack [[buffer(1)]],
    device bfloat *Cr [[buffer(2)]],
    device bfloat *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_dyn_impl<bfloat, bfloat, bfloat>(A_pack, B_pack, Cr, Ci, p, sc, tgid);
}

kernel void zmxp_gemm_3m_cond2_r16_bf16(
    device bfloat *A_pack [[buffer(0)]],
    device bfloat *B_pack [[buffer(1)]],
    device bfloat *Cr [[buffer(2)]],
    device bfloat *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    device ozaki_zmxp_gpu_scale_t *sc_a [[buffer(5)]],
    device ozaki_zmxp_gpu_scale_t *sc_b [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_3m_cond2_impl<bfloat, bfloat, bfloat>(A_pack, B_pack, Cr, Ci, p, sc_a, sc_b, tgid);
}

kernel void zmxp_gemm_4m_cond2_r16_bf16(
    device bfloat *A_pack [[buffer(0)]],
    device bfloat *B_pack [[buffer(1)]],
    device bfloat *Cr [[buffer(2)]],
    device bfloat *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    device ozaki_zmxp_gpu_scale_t *sc_a [[buffer(5)]],
    device ozaki_zmxp_gpu_scale_t *sc_b [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_4m_cond2_impl<bfloat, bfloat, bfloat>(A_pack, B_pack, Cr, Ci, p, sc_a, sc_b, tgid);
}

kernel void zmxp_cherk_3m_r16_bf16(
    device bfloat *L_pack [[buffer(0)]],
    device bfloat *Cr [[buffer(1)]],
    device bfloat *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    device float *diag_r [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_3m_impl<bfloat, bfloat, bfloat, true>(L_pack, Cr, Ci, diag_r, p, p.alpha_rr, tgid);
}

kernel void zmxp_cherk_4m_r16_bf16(
    device bfloat *L_pack [[buffer(0)]],
    device bfloat *Cr [[buffer(1)]],
    device bfloat *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    device float *diag_r [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_4m_impl<bfloat, bfloat, bfloat, true>(L_pack, Cr, Ci, diag_r, p, p.alpha_rr, p.alpha_ii, p.alpha_ir, tgid);
}

kernel void zmxp_cherk_dyn_r16_bf16(
    device bfloat *L_pack [[buffer(0)]],
    device bfloat *Cr [[buffer(1)]],
    device bfloat *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    device float *diag_r [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_dyn_impl<bfloat, bfloat, bfloat, true>(L_pack, Cr, Ci, diag_r, p, sc, tgid);
}

kernel void zmxp_cherk_3m_cond_r16_bf16(
    device bfloat *L_pack [[buffer(0)]],
    device bfloat *Cr [[buffer(1)]],
    device bfloat *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    device float *diag_r [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_3m_cond_impl<bfloat, bfloat, bfloat, true>(L_pack, Cr, Ci, diag_r, p, sc, tgid);
}

kernel void zmxp_cherk_4m_cond_r16_bf16(
    device bfloat *L_pack [[buffer(0)]],
    device bfloat *Cr [[buffer(1)]],
    device bfloat *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    device float *diag_r [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_4m_cond_impl<bfloat, bfloat, bfloat, true>(L_pack, Cr, Ci, diag_r, p, sc, tgid);
}

#elif ZMXP_ENABLE_FP8

/* Compiled lazily in a separate Metal 4.1 library for opt-in FP8 E4M3
 * (future-ready for M6/M7 Neural Accelerators; zero cost on M2/M5 AUTO). */
#if defined(__HAVE_METAL_FP8_E4M3_FORMAT_TYPE__)

kernel void zmxp_pack_col_trans_fp8(
    device const float *src_r [[buffer(0)]],
    device const float *src_i [[buffer(1)]],
    device uchar *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup float sh_r[32][33];
    threadgroup float sh_i[32][33];
    zmxp_pack_col_trans_impl<uchar>(src_r, src_i, dst, p, p.scale_r, p.scale_i, p.mode, sh_r, sh_i, tgid, tid);
}

kernel void zmxp_pack_col_trans_dyn_fp8(
    device const float *src_r [[buffer(0)]],
    device const float *src_i [[buffer(1)]],
    device uchar *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    device const ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    if (sc->bad_flag != 0u) return;
    threadgroup float sh_r[32][33];
    threadgroup float sh_i[32][33];
    const int mode = (sc->use_3m != 0u) ? p.mode : 0;
    zmxp_pack_col_trans_impl<uchar>(src_r, src_i, dst, p, sc->scale_r_down, sc->scale_i_down, mode, sh_r, sh_i, tgid, tid);
}

kernel void zmxp_pack_col_copy_fp8(
    device const float *src_r [[buffer(0)]],
    device const float *src_i [[buffer(1)]],
    device uchar *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    zmxp_pack_col_copy_impl<uchar>(src_r, src_i, dst, p, p.scale_r, p.scale_i, p.mode, gid);
}

kernel void zmxp_pack_col_copy_dyn_fp8(
    device const float *src_r [[buffer(0)]],
    device const float *src_i [[buffer(1)]],
    device uchar *dst [[buffer(2)]],
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],
    device const ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (sc->bad_flag != 0u) return;
    const int mode = (sc->use_3m != 0u) ? p.mode : 0;
    zmxp_pack_col_copy_impl<uchar>(src_r, src_i, dst, p, sc->scale_r_down, sc->scale_i_down, mode, gid);
}

kernel void zmxp_gemm_3m_fp8(
    device uchar *A_pack [[buffer(0)]],
    device uchar *B_pack [[buffer(1)]],
    device float *Cr [[buffer(2)]],
    device float *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_3m_impl<metal::metal_fp8_e4m3_format, uchar>(A_pack, B_pack, Cr, Ci, p, p.alpha_rr, tgid);
}

kernel void zmxp_gemm_4m_fp8(
    device uchar *A_pack [[buffer(0)]],
    device uchar *B_pack [[buffer(1)]],
    device float *Cr [[buffer(2)]],
    device float *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_4m_impl<metal::metal_fp8_e4m3_format, uchar>(
        A_pack, B_pack, Cr, Ci, p, p.alpha_rr, p.alpha_ii, p.alpha_ri, p.alpha_ir, tgid);
}

kernel void zmxp_gemm_dyn_fp8(
    device uchar *A_pack [[buffer(0)]],
    device uchar *B_pack [[buffer(1)]],
    device float *Cr [[buffer(2)]],
    device float *Ci [[buffer(3)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_dyn_impl<metal::metal_fp8_e4m3_format, uchar>(A_pack, B_pack, Cr, Ci, p, sc, tgid);
}

kernel void zmxp_cherk_3m_fp8(
    device uchar *L_pack [[buffer(0)]],
    device float *Cr [[buffer(1)]],
    device float *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_3m_impl<metal::metal_fp8_e4m3_format, uchar>(L_pack, Cr, Ci, Cr, p, p.alpha_rr, tgid);
}

kernel void zmxp_cherk_4m_fp8(
    device uchar *L_pack [[buffer(0)]],
    device float *Cr [[buffer(1)]],
    device float *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_4m_impl<metal::metal_fp8_e4m3_format, uchar>(
        L_pack, Cr, Ci, Cr, p, p.alpha_rr, p.alpha_ii, p.alpha_ir, tgid);
}

kernel void zmxp_cherk_dyn_fp8(
    device uchar *L_pack [[buffer(0)]],
    device float *Cr [[buffer(1)]],
    device float *Ci [[buffer(2)]],
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_cherk_lower_dyn_impl<metal::metal_fp8_e4m3_format, uchar>(L_pack, Cr, Ci, Cr, p, sc, tgid);
}

kernel void zmxp_gemm_1acc_fp8(
    device uchar *A_plane [[buffer(0)]],
    device uchar *B_plane [[buffer(1)]],
    device float *Cr [[buffer(2)]],
    device float *Ci [[buffer(3)]],
    constant ozaki_zmxp_1acc_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    zmxp_gemm_1acc_dual_impl<metal::metal_fp8_e4m3_format, uchar>(A_plane, B_plane, Cr, Ci, p, tgid);
}

#endif /* __HAVE_METAL_FP8_E4M3_FORMAT_TYPE__ */
#endif
