#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#ifndef MXP_TILE_SM
#define MXP_TILE_SM 64
#endif
#ifndef MXP_TILE_SN
#define MXP_TILE_SN 64
#endif
#ifndef MXP_TILE_NSG
#define MXP_TILE_NSG 2
#endif
#ifndef MXP_ENABLE_BF16
#define MXP_ENABLE_BF16 0
#endif
#ifndef MXP_ENABLE_FP8
#define MXP_ENABLE_FP8 0
#endif

/* ============================================================================
 * Phase 7 / Round 8 Metal 4 Native FP16 / BF16 / FP32 Trailing GEMM,
 * Lower SSYRK, GPU Column-Owned LASWP & Resident 2-Byte (FP16/BF16) Kernels
 *
 * ZERO FP64/binary64 anywhere in this file. Compiled with MTLLanguageVersion4_0 and
 * MTLMathModeSafe.
 *
 * Layout convention (zero-copy ColMajor trailing update, 100% coalesced):
 *   - Target matrix C is ColMajor TC [M, N] (TC in {float, half, bfloat}) with
 *     column stride c_ld: C(i, j) = C_ptr[(c_col0 + j) * c_ld + (c_row0 + i)].
 *   - Packed A_pack is RowMajor TA [M_pad, K_pad]: A_pack[i * K_pad + p] = TA(A(i, p) * s_a).
 *   - Packed B_pack is RowMajor TA [N_pad, K_pad]: B_pack[j * K_pad + p] = TA(B(p, j) * s_b).
 *   - matmul2d computes C^T = B_pack * A_pack^T in native NT (false, true) mode:
 *       cT(idx[0]=i, idx[1]=j) = sum_p B_pack[j, p] * A_pack[i, p]
 *     so cooperative tensor dim0 (idx[0] = i) maps to stride-1 rows in ColMajor C!
 *   - Lower-triangular SSYRK supports compact zero-waste triangular dispatch for
 *     SM == SN (e.g. 64x64, 128x128), SM == 2*SN (128x64), and 2*SM == SN (64x128).
 *   - Schedule A++ adds GPU column-owned LASWP (mxp_laswp_col_*), dynamic 2-scale
 *     GEMM/SSYRK (mxp_gemm_dyn2_*, mxp_syrk_lower_dyn_*), and resident 2-byte
 *     trailing kernels (*_c16, *_cbf16) with branchless overflow/finiteness guard.
 * ============================================================================ */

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
    int32_t use_dyn_scale; /* bit0: sc_a (or single sc), bit1: sc_b */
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
    int32_t flags; /* bit0: unit_diag, bit1: use_diag_buf, bit2: strict_pos_diag */
    int32_t pad0;
};

static_assert(sizeof(ozaki_mxp_pack_params_t) == 32, "ozaki_mxp_pack_params_t size mismatch");
static_assert(sizeof(ozaki_mxp_gemm_params_t) == 64, "ozaki_mxp_gemm_params_t size mismatch");
static_assert(sizeof(ozaki_mxp_gpu_scale_t) == 16, "ozaki_mxp_gpu_scale_t size mismatch");
static_assert(sizeof(ozaki_mxp_laswp_params_t) == 24, "ozaki_mxp_laswp_params_t size mismatch");
static_assert(sizeof(ozaki_mxp_trsv_params_t) == 32, "ozaki_mxp_trsv_params_t size mismatch");

/* Bijective 2D vertical band tile swizzle on [0, tiles_x) x [0, tiles_y). */
inline uint2 mxp_swizzle_tile_xy(uint2 tgid_xy, int tiles_x, int tiles_y, int swizzle_log2) {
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

/* Bijective compact triangular tile mapping on [0, T*(T+1)/2) -> (tile_x, tile_y).
 * When upper == true: tile_x >= tile_y (ColMajor lower triangle i >= j). */
inline uint mxp_tri_col_prefix(uint k, uint T) {
    return k * T - ((k * (k - 1u)) >> 1);
}

inline uint2 mxp_swizzle_tri_xy(uint idx, int T_in, int swizzle_log2, bool upper) {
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
        while (band < max_band && mxp_tri_col_prefix((band + 1u) << sw, T) <= idx) ++band;
        while (band > 0u && mxp_tri_col_prefix(band << sw, T) > idx) --band;

        const uint x0 = band << sw;
        const uint w_b = (T - x0 < W) ? (T - x0) : W;
        const uint in_band = idx - mxp_tri_col_prefix(x0, T);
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
    return upper ? uint2(out_y, out_x) : uint2(out_x, out_y);
}

/* ============================================================================
 * SIMDgroup-Per-Column Cycle-Parallel GPU LASWP (Zero-TLB-Thrash Pivot Apply)
 *
 * Each SIMDgroup owns ONE single column (4 pages @ 16K = 100% TLB hit!) and
 * executes disjoint permutation cycles in parallel across lanes (coalesced on
 * rows k..k+jb). For 2B resident storage (UpdateDiag == true), if a cycle
 * updates row == column, that exact lane refreshes diag_f32[column] race-free.
 * ============================================================================ */

template <typename TC, bool UpdateDiag>
inline void mxp_laswp_col_sg_impl(
    device TC *matrix,
    device const uint32_t *offsets,
    device const uint32_t *rows,
    constant ozaki_mxp_laswp_params_t &p,
    device float *diag_f32,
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
    device TC *col = matrix + (size_t)column * (size_t)p.ld;
    bool diag_hit = false;
    for (uint c = lane; c < p.cycle_count; c += sg_size) {
        const uint begin = offsets[c];
        const uint end = offsets[c + 1u];
        uint row = rows[begin];
        if (UpdateDiag && row == column) diag_hit = true;
        const TC saved = col[row];
        for (uint i = begin + 1u; i < end; ++i) {
            const uint next = rows[i];
            if (UpdateDiag && next == column) diag_hit = true;
            col[row] = col[next];
            row = next;
        }
        col[row] = saved;
    }
    if (UpdateDiag && diag_hit) {
        diag_f32[column] = static_cast<float>(col[column]);
    }
}

/* ============================================================================
 * Panel Pack / Transpose / Power-of-2 Scale + Cast Kernels
 * ============================================================================ */

template <typename TDst>
inline void mxp_pack_col_trans_f32_impl(
    device const float *src,
    device TDst *dst,
    constant ozaki_mxp_pack_params_t &p,
    float scale_val,
    threadgroup float (&sh)[32][33],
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
        float v = 0.0f;
        if (r_in < p.rows && c_in < p.cols) {
            const size_t src_idx =
                (size_t)(p.src_col0 + c_in) * (size_t)p.src_ld + (size_t)(p.src_row0 + r_in);
            v = src[src_idx] * scale_val;
        }
        sh[tx][lc] = v;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int c_out = c_base + tx;
    if (c_out < p.cols_pad) {
        for (int u = 0; u < 4; ++u) {
            const int lr = ty + u * 8;
            const int r_out = r_base + lr;
            if (r_out < p.rows_pad) {
                dst[(size_t)r_out * (size_t)p.cols_pad + (size_t)c_out] = static_cast<TDst>(sh[lr][tx]);
            }
        }
    }
}

template <typename T>
inline void mxp_pack_col_trans_same_impl(
    device const T *src,
    device T *dst,
    constant ozaki_mxp_pack_params_t &p,
    threadgroup T (&sh)[32][33],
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
        T v = static_cast<T>(0.0f);
        if (r_in < p.rows && c_in < p.cols) {
            const size_t src_idx =
                (size_t)(p.src_col0 + c_in) * (size_t)p.src_ld + (size_t)(p.src_row0 + r_in);
            v = src[src_idx];
        }
        sh[tx][lc] = v;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int c_out = c_base + tx;
    if (c_out < p.cols_pad) {
        for (int u = 0; u < 4; ++u) {
            const int lr = ty + u * 8;
            const int r_out = r_base + lr;
            if (r_out < p.rows_pad) {
                dst[(size_t)r_out * (size_t)p.cols_pad + (size_t)c_out] = sh[lr][tx];
            }
        }
    }
}

template <typename TDst>
inline void mxp_pack_col_copy_f32_impl(
    device const float *src,
    device TDst *dst,
    constant ozaki_mxp_pack_params_t &p,
    float scale_val,
    uint2 gid)
{
    const int p_idx = (int)gid.x;
    const int j = (int)gid.y;
    if (j >= p.rows_pad || p_idx >= p.cols_pad) {
        return;
    }
    float v = 0.0f;
    if (j < p.rows && p_idx < p.cols) {
        const size_t src_idx =
            (size_t)(p.src_col0 + j) * (size_t)p.src_ld + (size_t)(p.src_row0 + p_idx);
        v = src[src_idx] * scale_val;
    }
    dst[(size_t)j * (size_t)p.cols_pad + (size_t)p_idx] = static_cast<TDst>(v);
}

template <typename T>
inline void mxp_pack_col_copy_same_impl(
    device const T *src,
    device T *dst,
    constant ozaki_mxp_pack_params_t &p,
    uint2 gid)
{
    const int p_idx = (int)gid.x;
    const int j = (int)gid.y;
    if (j >= p.rows_pad || p_idx >= p.cols_pad) {
        return;
    }
    T v = static_cast<T>(0.0f);
    if (j < p.rows && p_idx < p.cols) {
        const size_t src_idx =
            (size_t)(p.src_col0 + j) * (size_t)p.src_ld + (size_t)(p.src_row0 + p_idx);
        v = src[src_idx];
    }
    dst[(size_t)j * (size_t)p.cols_pad + (size_t)p_idx] = v;
}

/* ============================================================================
 * Direct Trailing GEMM & Lower SSYRK Implementations (FP32 / Resident FP16 / BF16)
 * ============================================================================ */

template <typename TC, bool GuardHalf>
inline void mxp_store_c_val(device TC *C_ptr, size_t pos, float v, thread uint &bad) {
    if (GuardHalf) {
        bad |= (uint)(!(fabs(v) <= 65000.0f));
    } else {
        bad |= (uint)(!isfinite(v));
    }
    C_ptr[pos] = static_cast<TC>(v);
}

template <typename TA, typename TC, bool CheckOverflow, bool GuardHalf>
inline void mxp_gemm_impl(
    device TA *A_pack,
    device TA *B_pack,
    device TC *C_ptr,
    constant ozaki_mxp_gemm_params_t &p,
    float alpha,
    device atomic_uint *bad_flag,
    device float *diag_f32,
    uint2 tgid)
{
    if (p.M <= 0 || p.N <= 0 || p.K_pad <= 0) {
        return;
    }
    constexpr int SM = MXP_TILE_SM;
    constexpr int SN = MXP_TILE_SN;

    const int tiles_x = p.M_pad / SN;
    const int tiles_y = p.N_pad / SM;
    const uint2 tile = mxp_swizzle_tile_xy(tgid, tiles_x, tiles_y, p.swizzle_log2);

    device TA *A_sub = A_pack + (size_t)p.a_row_off * (size_t)p.K_pad;
    device TA *B_sub = B_pack + (size_t)p.b_row_off * (size_t)p.K_pad;

    auto B_ten = tensor<device TA, dextents<int32_t, 2>, tensor_inline>(
        B_sub, dextents<int32_t, 2>(p.K_pad, p.N_pad));
    auto A_ten = tensor<device TA, dextents<int32_t, 2>, tensor_inline>(
        A_sub, dextents<int32_t, 2>(p.K_pad, p.M_pad));

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<MXP_TILE_NSG>> op;

    auto mLhs = B_ten.slice(0, (int)(tile.y * SM));
    auto mRhs = A_ten.slice(0, (int)(tile.x * SN));
    auto cT = op.get_destination_cooperative_tensor<decltype(mLhs), decltype(mRhs), float>();
    #pragma unroll
    for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
        if (cT.is_valid_element(e)) {
            cT[e] = 0.0f;
        }
    }
    op.run(mLhs, mRhs, cT);

    const int base_i = (int)(tile.x * SN);
    const int base_j = (int)(tile.y * SM);
    const float beta = p.beta;
    const int bmode = p.beta_mode;
    const bool full_tile = (base_i + SN <= p.M) && (base_j + SM <= p.N);
    const int g_i0 = p.c_row0 + base_i;
    const int g_j0 = p.c_col0 + base_j;
    const bool diag_tile = CheckOverflow && (bmode == 1) && (g_i0 < g_j0 + SM) && (g_j0 < g_i0 + SN);
    uint bad = 0u;

    if (full_tile && bmode == 1 && !diag_tile) {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const size_t pos =
                    (size_t)(g_j0 + idx[1]) * (size_t)p.c_ld +
                    (size_t)(g_i0 + idx[0]);
                const float v = fma(alpha, cT[e], static_cast<float>(C_ptr[pos]));
                if (CheckOverflow) {
                    mxp_store_c_val<TC, GuardHalf>(C_ptr, pos, v, bad);
                } else {
                    C_ptr[pos] = static_cast<TC>(v);
                }
            }
        }
    } else if (full_tile && bmode == 0) {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const size_t pos =
                    (size_t)(g_j0 + idx[1]) * (size_t)p.c_ld +
                    (size_t)(g_i0 + idx[0]);
                const float v = alpha * cT[e];
                if (CheckOverflow) {
                    mxp_store_c_val<TC, GuardHalf>(C_ptr, pos, v, bad);
                } else {
                    C_ptr[pos] = static_cast<TC>(v);
                }
            }
        }
    } else if (bmode == 1) {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i < p.M && j < p.N) {
                    const int gi = p.c_row0 + i;
                    const int gj = p.c_col0 + j;
                    const size_t pos = (size_t)gj * (size_t)p.c_ld + (size_t)gi;
                    float v;
                    if (CheckOverflow && gi == gj) {
                        v = fma(alpha, cT[e], diag_f32[(uint)gi]);
                        diag_f32[(uint)gi] = v;
                    } else {
                        v = fma(alpha, cT[e], static_cast<float>(C_ptr[pos]));
                    }
                    if (CheckOverflow) {
                        mxp_store_c_val<TC, GuardHalf>(C_ptr, pos, v, bad);
                    } else {
                        C_ptr[pos] = static_cast<TC>(v);
                    }
                }
            }
        }
    } else if (bmode == 0) {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i < p.M && j < p.N) {
                    const size_t pos =
                        (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    const float v = alpha * cT[e];
                    if (CheckOverflow) {
                        mxp_store_c_val<TC, GuardHalf>(C_ptr, pos, v, bad);
                    } else {
                        C_ptr[pos] = static_cast<TC>(v);
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i < p.M && j < p.N) {
                    const size_t pos =
                        (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    const float v = fma(alpha, cT[e], beta * static_cast<float>(C_ptr[pos]));
                    if (CheckOverflow) {
                        mxp_store_c_val<TC, GuardHalf>(C_ptr, pos, v, bad);
                    } else {
                        C_ptr[pos] = static_cast<TC>(v);
                    }
                }
            }
        }
    }
    if (CheckOverflow && bad != 0u) {
        atomic_store_explicit(bad_flag, 1u, memory_order_relaxed);
    }
}

template <typename TA, typename TC, bool CheckOverflow, bool GuardHalf>
inline void mxp_syrk_lower_impl(
    device TA *A_pack,
    device TC *C_ptr,
    constant ozaki_mxp_gemm_params_t &p,
    float alpha,
    device atomic_uint *bad_flag,
    device float *diag_f32,
    uint2 tgid)
{
    if (p.N <= 0 || p.K_pad <= 0) {
        return;
    }
    constexpr int SM = MXP_TILE_SM;
    constexpr int SN = MXP_TILE_SN;

    uint2 tile;
    if (SM == SN) {
        const int T_tiles = p.N_pad / SM;
        tile = mxp_swizzle_tri_xy(tgid.x, T_tiles, p.swizzle_log2, true);
        if (tile.x < tile.y) {
            return;
        }
    } else if (SM == 2 * SN) {
        const int T_macro = p.N_pad / SM;
        const uint2 macro = mxp_swizzle_tri_xy(tgid.x, T_macro, p.swizzle_log2, true);
        if (macro.x < macro.y) {
            return;
        }
        tile = uint2(macro.x * 2u + tgid.y, macro.y);
    } else if (2 * SM == SN) {
        const int T_macro = p.N_pad / SN;
        const uint2 macro = mxp_swizzle_tri_xy(tgid.x, T_macro, p.swizzle_log2, true);
        if (macro.x < macro.y) {
            return;
        }
        tile = uint2(macro.x, macro.y * 2u + tgid.y);
    } else {
        tile = mxp_swizzle_tile_xy(tgid, p.M_pad / SN, p.N_pad / SM, p.swizzle_log2);
        if (((int)tile.x + 1) * SN <= (int)tile.y * SM) {
            return;
        }
    }

    device TA *A_sub = A_pack + (size_t)p.a_row_off * (size_t)p.K_pad;
    auto A_ten = tensor<device TA, dextents<int32_t, 2>, tensor_inline>(
        A_sub, dextents<int32_t, 2>(p.K_pad, p.N_pad));

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<MXP_TILE_NSG>> op;

    auto mLhs = A_ten.slice(0, (int)(tile.y * SM));
    auto mRhs = A_ten.slice(0, (int)(tile.x * SN));
    auto cT = op.get_destination_cooperative_tensor<decltype(mLhs), decltype(mRhs), float>();
    #pragma unroll
    for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
        if (cT.is_valid_element(e)) {
            cT[e] = 0.0f;
        }
    }
    op.run(mLhs, mRhs, cT);

    const int base_i = (int)(tile.x * SN);
    const int base_j = (int)(tile.y * SM);
    const float beta = p.beta;
    const int bmode = p.beta_mode;
    const bool strict_lower_tile = (base_i >= base_j + SM - 1);
    const bool full_tile = (base_i + SN <= p.N) && (base_j + SM <= p.N);
    uint bad = 0u;

    if (strict_lower_tile && full_tile && bmode == 1) {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const size_t pos =
                    (size_t)(p.c_col0 + base_j + idx[1]) * (size_t)p.c_ld +
                    (size_t)(p.c_row0 + base_i + idx[0]);
                const float v = fma(alpha, cT[e], static_cast<float>(C_ptr[pos]));
                if (CheckOverflow) {
                    mxp_store_c_val<TC, GuardHalf>(C_ptr, pos, v, bad);
                } else {
                    C_ptr[pos] = static_cast<TC>(v);
                }
            }
        }
    } else if (strict_lower_tile && bmode == 1) {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i < p.N && j < p.N) {
                    const size_t pos =
                        (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    const float v = fma(alpha, cT[e], static_cast<float>(C_ptr[pos]));
                    if (CheckOverflow) {
                        mxp_store_c_val<TC, GuardHalf>(C_ptr, pos, v, bad);
                    } else {
                        C_ptr[pos] = static_cast<TC>(v);
                    }
                }
            }
        }
    } else {
        /* Diagonal tile (or non-beta=1): strictly mask i >= j so strict upper triangle
         * of C_ptr is NEVER read and NEVER modified. For 2B resident, maintain exact FP32
         * diagonal in diag_f32[c_row0 + i] so Krylov keeps minimal it=2! */
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i >= j && i < p.N && j < p.N) {
                    const size_t pos =
                        (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    float v;
                    if (CheckOverflow && i == j && bmode == 1) {
                        const uint g_idx = (uint)(p.c_row0 + i);
                        v = fma(alpha, cT[e], diag_f32[g_idx]);
                        diag_f32[g_idx] = v;
                    } else if (bmode == 1) {
                        v = fma(alpha, cT[e], static_cast<float>(C_ptr[pos]));
                    } else if (bmode == 0) {
                        v = alpha * cT[e];
                    } else {
                        v = fma(alpha, cT[e], beta * static_cast<float>(C_ptr[pos]));
                    }
                    if (CheckOverflow) {
                        mxp_store_c_val<TC, GuardHalf>(C_ptr, pos, v, bad);
                    } else {
                        C_ptr[pos] = static_cast<TC>(v);
                    }
                }
            }
        }
    }
    if (CheckOverflow && bad != 0u) {
        atomic_store_explicit(bad_flag, 1u, memory_order_relaxed);
    }
}

/* ============================================================================
 * Zero-Pack Direct-ColMajor & Fused Dual-Write 2-Byte Resident Kernels
 * ============================================================================ */

/* Fused U12 = W * A12: writes 100% coalesced result to BOTH ColMajor C_ptr AND
 * RowMajor U_pack [N_pad, u_stride] (p.pad1 == u_stride), eliminating pack_copy_same! */
template <typename TA, typename TC, bool GuardHalf>
inline void mxp_gemm_dual_impl(
    device TA *A_pack,
    device TA *B_pack,
    device TC *C_ptr,
    device TC *U_pack,
    constant ozaki_mxp_gemm_params_t &p,
    float alpha,
    device atomic_uint *bad_flag,
    uint2 tgid)
{
    if (p.M <= 0 || p.N <= 0 || p.K_pad <= 0) return;
    constexpr int SM = MXP_TILE_SM;
    constexpr int SN = MXP_TILE_SN;

    const int tiles_x = p.M_pad / SN;
    const int tiles_y = p.N_pad / SM;
    const uint2 tile = mxp_swizzle_tile_xy(tgid, tiles_x, tiles_y, p.swizzle_log2);

    device TA *A_sub = A_pack + (size_t)p.a_row_off * (size_t)p.K_pad;
    device TA *B_sub = B_pack + (size_t)p.b_row_off * (size_t)p.K_pad;

    auto B_ten = tensor<device TA, dextents<int32_t, 2>, tensor_inline>(
        B_sub, dextents<int32_t, 2>(p.K_pad, p.N_pad));
    auto A_ten = tensor<device TA, dextents<int32_t, 2>, tensor_inline>(
        A_sub, dextents<int32_t, 2>(p.K_pad, p.M_pad));

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<MXP_TILE_NSG>> op;

    auto mLhs = B_ten.slice(0, (int)(tile.y * SM));
    auto mRhs = A_ten.slice(0, (int)(tile.x * SN));
    auto cT = op.get_destination_cooperative_tensor<decltype(mLhs), decltype(mRhs), float>();
    #pragma unroll
    for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
        if (cT.is_valid_element(e)) cT[e] = 0.0f;
    }
    op.run(mLhs, mRhs, cT);

    const int base_i = (int)(tile.x * SN);
    const int base_j = (int)(tile.y * SM);
    const int u_stride = p.pad1;
    const bool full_tile = (base_i + SN <= p.M) && (base_j + SM <= p.N);
    uint bad = 0u;

    if (full_tile) {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                const float v = alpha * cT[e];
                if (GuardHalf) bad |= (uint)(!(fabs(v) <= 65000.0f));
                else           bad |= (uint)(!isfinite(v));
                const TC cv = static_cast<TC>(v);
                C_ptr[(size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i)] = cv;
                U_pack[(size_t)j * (size_t)u_stride + (size_t)i] = cv;
            }
        }
    } else {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i < p.M && j < p.N) {
                    const float v = alpha * cT[e];
                    if (GuardHalf) bad |= (uint)(!(fabs(v) <= 65000.0f));
                    else           bad |= (uint)(!isfinite(v));
                    const TC cv = static_cast<TC>(v);
                    C_ptr[(size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i)] = cv;
                    if (i < u_stride) {
                        U_pack[(size_t)j * (size_t)u_stride + (size_t)i] = cv;
                    }
                } else if (i < u_stride && j < p.N_pad) {
                    U_pack[(size_t)j * (size_t)u_stride + (size_t)i] = static_cast<TC>(0.0f);
                }
            }
        }
    }
    if (bad != 0u) {
        atomic_store_explicit(bad_flag, 1u, memory_order_relaxed);
    }
}

/* Direct-ColMajor L21 (from C_ptr at (a_row_off, use_dyn_scale)) x RowMajor U12 (B_pack) -> C_ptr.
 * Eliminates pack_trans_same(L21 -> buf_a) completely on every 2B resident LU step! */
template <typename TA, typename TC, bool GuardHalf>
inline void mxp_gemm_nn_direct_impl(
    device TA *B_pack,
    device TC *C_ptr,
    constant ozaki_mxp_gemm_params_t &p,
    float alpha,
    device atomic_uint *bad_flag,
    device float *diag_f32,
    uint2 tgid)
{
    if (p.M <= 0 || p.N <= 0 || p.K_pad <= 0) return;
    constexpr int SM = MXP_TILE_SM;
    constexpr int SN = MXP_TILE_SN;

    const int tiles_x = p.M_pad / SN;
    const int tiles_y = p.N_pad / SM;
    const uint2 tile = mxp_swizzle_tile_xy(tgid, tiles_x, tiles_y, p.swizzle_log2);

    device TA *B_sub = B_pack + (size_t)p.b_row_off * (size_t)p.K_pad;
    device TA *L_base = C_ptr + (size_t)p.use_dyn_scale * (size_t)p.c_ld;

    auto B_ten = tensor<device TA, dextents<int32_t, 2>, tensor_inline>(
        B_sub, dextents<int32_t, 2>(p.K_pad, p.N_pad));
    auto L_ten = tensor<device TA, dextents<int32_t, 2>, tensor_inline>(
        L_base, dextents<int32_t, 2>(p.c_ld, p.K_pad));

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<MXP_TILE_NSG>> op;

    auto mLhs = B_ten.slice(0, (int)(tile.y * SM));
    auto mRhs = L_ten.slice(p.a_row_off + (int)(tile.x * SN), 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mLhs), decltype(mRhs), float>();
    #pragma unroll
    for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
        if (cT.is_valid_element(e)) cT[e] = 0.0f;
    }
    op.run(mLhs, mRhs, cT);

    const int base_i = (int)(tile.x * SN);
    const int base_j = (int)(tile.y * SM);
    const bool full_tile = (base_i + SN <= p.M) && (base_j + SM <= p.N);
    const int g_i0 = p.c_row0 + base_i;
    const int g_j0 = p.c_col0 + base_j;
    const bool diag_tile = (g_i0 < g_j0 + SM) && (g_j0 < g_i0 + SN);
    uint bad = 0u;

    if (full_tile && !diag_tile) {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const size_t pos =
                    (size_t)(g_j0 + idx[1]) * (size_t)p.c_ld + (size_t)(g_i0 + idx[0]);
                const float v = fma(alpha, cT[e], static_cast<float>(C_ptr[pos]));
                mxp_store_c_val<TC, GuardHalf>(C_ptr, pos, v, bad);
            }
        }
    } else {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i < p.M && j < p.N) {
                    const int gi = p.c_row0 + i;
                    const int gj = p.c_col0 + j;
                    const size_t pos = (size_t)gj * (size_t)p.c_ld + (size_t)gi;
                    float v;
                    if (gi == gj) {
                        v = fma(alpha, cT[e], diag_f32[(uint)gi]);
                        diag_f32[(uint)gi] = v;
                    } else {
                        v = fma(alpha, cT[e], static_cast<float>(C_ptr[pos]));
                    }
                    mxp_store_c_val<TC, GuardHalf>(C_ptr, pos, v, bad);
                }
            }
        }
    }
    if (bad != 0u) {
        atomic_store_explicit(bad_flag, 1u, memory_order_relaxed);
    }
}

/* Direct-ColMajor Cholesky RP GEMM: C -= L21_bot * L21_top^T reading BOTH directly from C_ptr!
 * L21 columns live at col offset p.use_dyn_scale; L21_bot rows at p.a_row_off, L21_top at p.b_row_off. */
template <typename TA, typename TC, bool GuardHalf>
inline void mxp_gemm_tn_direct_impl(
    device TC *C_ptr,
    constant ozaki_mxp_gemm_params_t &p,
    float alpha,
    device atomic_uint *bad_flag,
    device float *diag_f32,
    uint2 tgid)
{
    if (p.M <= 0 || p.N <= 0 || p.K_pad <= 0) return;
    constexpr int SM = MXP_TILE_SM;
    constexpr int SN = MXP_TILE_SN;

    const int tiles_x = p.M_pad / SN;
    const int tiles_y = p.N_pad / SM;
    const uint2 tile = mxp_swizzle_tile_xy(tgid, tiles_x, tiles_y, p.swizzle_log2);

    device TA *L_base = C_ptr + (size_t)p.use_dyn_scale * (size_t)p.c_ld;
    auto L_ten = tensor<device TA, dextents<int32_t, 2>, tensor_inline>(
        L_base, dextents<int32_t, 2>(p.c_ld, p.K_pad));

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        true, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<MXP_TILE_NSG>> op;

    auto mLhs = L_ten.slice(p.b_row_off + (int)(tile.y * SM), 0);
    auto mRhs = L_ten.slice(p.a_row_off + (int)(tile.x * SN), 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mLhs), decltype(mRhs), float>();
    #pragma unroll
    for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
        if (cT.is_valid_element(e)) cT[e] = 0.0f;
    }
    op.run(mLhs, mRhs, cT);

    const int base_i = (int)(tile.x * SN);
    const int base_j = (int)(tile.y * SM);
    const bool full_tile = (base_i + SN <= p.M) && (base_j + SM <= p.N);
    const int g_i0 = p.c_row0 + base_i;
    const int g_j0 = p.c_col0 + base_j;
    const bool diag_tile = (g_i0 < g_j0 + SM) && (g_j0 < g_i0 + SN);
    uint bad = 0u;

    if (full_tile && !diag_tile) {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const size_t pos =
                    (size_t)(g_j0 + idx[1]) * (size_t)p.c_ld + (size_t)(g_i0 + idx[0]);
                const float v = fma(alpha, cT[e], static_cast<float>(C_ptr[pos]));
                mxp_store_c_val<TC, GuardHalf>(C_ptr, pos, v, bad);
            }
        }
    } else {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i < p.M && j < p.N) {
                    const int gi = p.c_row0 + i;
                    const int gj = p.c_col0 + j;
                    const size_t pos = (size_t)gj * (size_t)p.c_ld + (size_t)gi;
                    float v;
                    if (gi == gj) {
                        v = fma(alpha, cT[e], diag_f32[(uint)gi]);
                        diag_f32[(uint)gi] = v;
                    } else {
                        v = fma(alpha, cT[e], static_cast<float>(C_ptr[pos]));
                    }
                    mxp_store_c_val<TC, GuardHalf>(C_ptr, pos, v, bad);
                }
            }
        }
    }
    if (bad != 0u) {
        atomic_store_explicit(bad_flag, 1u, memory_order_relaxed);
    }
}

/* Direct-ColMajor Lower SSYRK: C -= L21 * L21^T reading L21 directly from C_ptr (ZERO pack_trans_same!). */
template <typename TA, typename TC, bool GuardHalf>
inline void mxp_syrk_lower_direct_impl(
    device TC *C_ptr,
    constant ozaki_mxp_gemm_params_t &p,
    float alpha,
    device atomic_uint *bad_flag,
    device float *diag_f32,
    uint2 tgid)
{
    if (p.N <= 0 || p.K_pad <= 0) return;
    constexpr int SM = MXP_TILE_SM;
    constexpr int SN = MXP_TILE_SN;

    uint2 tile;
    if (SM == SN) {
        const int T_tiles = p.N_pad / SM;
        tile = mxp_swizzle_tri_xy(tgid.x, T_tiles, p.swizzle_log2, true);
        if (tile.x < tile.y) return;
    } else if (SM == 2 * SN) {
        const int T_macro = p.N_pad / SM;
        const uint2 macro = mxp_swizzle_tri_xy(tgid.x, T_macro, p.swizzle_log2, true);
        if (macro.x < macro.y) return;
        tile = uint2(macro.x * 2u + tgid.y, macro.y);
    } else if (2 * SM == SN) {
        const int T_macro = p.N_pad / SN;
        const uint2 macro = mxp_swizzle_tri_xy(tgid.x, T_macro, p.swizzle_log2, true);
        if (macro.x < macro.y) return;
        tile = uint2(macro.x, macro.y * 2u + tgid.y);
    } else {
        tile = mxp_swizzle_tile_xy(tgid, p.M_pad / SN, p.N_pad / SM, p.swizzle_log2);
        if (((int)tile.x + 1) * SN <= (int)tile.y * SM) return;
    }

    device TA *L_base = C_ptr + (size_t)p.use_dyn_scale * (size_t)p.c_ld;
    auto L_ten = tensor<device TA, dextents<int32_t, 2>, tensor_inline>(
        L_base, dextents<int32_t, 2>(p.c_ld, p.K_pad));

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        true, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<MXP_TILE_NSG>> op;

    auto mLhs = L_ten.slice(p.a_row_off + (int)(tile.y * SM), 0);
    auto mRhs = L_ten.slice(p.a_row_off + (int)(tile.x * SN), 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mLhs), decltype(mRhs), float>();
    #pragma unroll
    for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
        if (cT.is_valid_element(e)) cT[e] = 0.0f;
    }
    op.run(mLhs, mRhs, cT);

    const int base_i = (int)(tile.x * SN);
    const int base_j = (int)(tile.y * SM);
    const bool strict_lower_tile = (base_i >= base_j + SM - 1);
    const bool full_tile = (base_i + SN <= p.N) && (base_j + SM <= p.N);
    uint bad = 0u;

    if (strict_lower_tile && full_tile) {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const size_t pos =
                    (size_t)(p.c_col0 + base_j + idx[1]) * (size_t)p.c_ld +
                    (size_t)(p.c_row0 + base_i + idx[0]);
                const float v = fma(alpha, cT[e], static_cast<float>(C_ptr[pos]));
                mxp_store_c_val<TC, GuardHalf>(C_ptr, pos, v, bad);
            }
        }
    } else if (strict_lower_tile) {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i < p.N && j < p.N) {
                    const size_t pos =
                        (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    const float v = fma(alpha, cT[e], static_cast<float>(C_ptr[pos]));
                    mxp_store_c_val<TC, GuardHalf>(C_ptr, pos, v, bad);
                }
            }
        }
    } else {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i >= j && i < p.N && j < p.N) {
                    const size_t pos =
                        (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    float v;
                    if (i == j) {
                        const uint g_idx = (uint)(p.c_row0 + i);
                        v = fma(alpha, cT[e], diag_f32[g_idx]);
                        diag_f32[g_idx] = v;
                    } else {
                        v = fma(alpha, cT[e], static_cast<float>(C_ptr[pos]));
                    }
                    mxp_store_c_val<TC, GuardHalf>(C_ptr, pos, v, bad);
                }
            }
        }
    }
    if (bad != 0u) {
        atomic_store_explicit(bad_flag, 1u, memory_order_relaxed);
    }
}

/* ============================================================================
 * Single-Command-Buffer GPU Triangular Solver (FP32/FP16/BF16)
 * ZERO FP64/binary64, ZERO host round-trips, 100% coalesced GPU bandwidth (~400 GB/s).
 * ============================================================================ */

template <typename T>
inline void mxp_trsv_diag_fwd_impl(
    device const T *A,
    device float *x,
    device const float *diag_f32,
    device atomic_uint *bad_flag,
    constant ozaki_mxp_trsv_params_t &p,
    threadgroup float (&s_x)[256],
    uint lid)
{
    if (atomic_load_explicit(bad_flag, memory_order_relaxed) != 0u) return;
    const int tid = (int)lid;
    const int kb = p.kb;
    const size_t ld_sz = (size_t)p.ld;
    const bool unit_diag = (p.flags & 1) != 0;
    const bool use_diag  = (p.flags & 2) != 0;
    const bool pos_diag  = (p.flags & 4) != 0;
    float xi = (tid < kb) ? x[p.k + tid] : 0.0f;

    for (int j = 0; j < kb; ++j) {
        if (tid == j) {
            if (!unit_diag) {
                const float d = use_diag
                    ? diag_f32[p.k + j]
                    : (float)A[(size_t)(p.k + j) * ld_sz + (size_t)(p.k + j)];
                if (!isfinite(d) || (pos_diag ? !(d > 0.0f) : (d == 0.0f))) {
                    atomic_store_explicit(bad_flag, 1u, memory_order_relaxed);
                    xi = 0.0f;
                } else {
                    xi = xi / d;
                }
            }
            if (!isfinite(xi)) {
                atomic_store_explicit(bad_flag, 1u, memory_order_relaxed);
                xi = 0.0f;
            }
            s_x[j] = xi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid > j && tid < kb) {
            const float a = (float)A[(size_t)(p.k + j) * ld_sz + (size_t)(p.k + tid)];
            xi = fma(-a, s_x[j], xi);
        }
    }
    if (tid < kb) x[p.k + tid] = xi;
}

template <typename T>
inline void mxp_trsv_diag_bwd_upper_impl(
    device const T *A,
    device float *x,
    device const float *diag_f32,
    device atomic_uint *bad_flag,
    constant ozaki_mxp_trsv_params_t &p,
    threadgroup float (&s_x)[256],
    uint lid)
{
    if (atomic_load_explicit(bad_flag, memory_order_relaxed) != 0u) return;
    const int tid = (int)lid;
    const int kb = p.kb;
    const size_t ld_sz = (size_t)p.ld;
    const bool use_diag = (p.flags & 2) != 0;
    float xi = (tid < kb) ? x[p.k + tid] : 0.0f;

    for (int j = kb - 1; j >= 0; --j) {
        if (tid == j) {
            const float d = use_diag
                ? diag_f32[p.k + j]
                : (float)A[(size_t)(p.k + j) * ld_sz + (size_t)(p.k + j)];
            if (!isfinite(d) || d == 0.0f) {
                atomic_store_explicit(bad_flag, 1u, memory_order_relaxed);
                xi = 0.0f;
            } else {
                xi = xi / d;
            }
            if (!isfinite(xi)) {
                atomic_store_explicit(bad_flag, 1u, memory_order_relaxed);
                xi = 0.0f;
            }
            s_x[j] = xi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < j) {
            const float a = (float)A[(size_t)(p.k + j) * ld_sz + (size_t)(p.k + tid)];
            xi = fma(-a, s_x[j], xi);
        }
    }
    if (tid < kb) x[p.k + tid] = xi;
}

template <typename T>
inline void mxp_trsv_diag_bwd_lt_impl(
    device const T *A,
    device float *x,
    device const float *diag_f32,
    device atomic_uint *bad_flag,
    constant ozaki_mxp_trsv_params_t &p,
    threadgroup float (&s_x)[256],
    threadgroup float (&s_red)[16],
    uint lid,
    uint sg_id,
    uint sg_count,
    uint lane)
{
    if (atomic_load_explicit(bad_flag, memory_order_relaxed) != 0u) return;
    const int tid = (int)lid;
    const int kb = p.kb;
    const size_t ld_sz = (size_t)p.ld;
    const bool use_diag = (p.flags & 2) != 0;
    s_x[tid] = (tid < kb) ? x[p.k + tid] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int j = kb - 1; j >= 0; --j) {
        float prod = 0.0f;
        if (tid > j && tid < kb) {
            prod = (float)A[(size_t)(p.k + j) * ld_sz + (size_t)(p.k + tid)] * s_x[tid];
        }
        const float sg = simd_sum(prod);
        if (lane == 0u) s_red[sg_id] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float dot = 0.0f;
            for (uint s = 0u; s < sg_count; ++s) dot += s_red[s];
            const float d = use_diag
                ? diag_f32[p.k + j]
                : (float)A[(size_t)(p.k + j) * ld_sz + (size_t)(p.k + j)];
            if (!isfinite(d) || !(d > 0.0f)) {
                atomic_store_explicit(bad_flag, 1u, memory_order_relaxed);
                s_x[j] = 0.0f;
            } else {
                float xj = (s_x[j] - dot) / d;
                if (!isfinite(xj)) {
                    atomic_store_explicit(bad_flag, 1u, memory_order_relaxed);
                    xj = 0.0f;
                }
                s_x[j] = xj;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < kb) x[p.k + tid] = s_x[tid];
}

template <typename T>
inline void mxp_trsv_gemv_sub_impl(
    device const T *A,
    device float *x,
    device atomic_uint *bad_flag,
    constant ozaki_mxp_trsv_params_t &p,
    threadgroup float (&s_x)[256],
    uint tgid,
    uint lid)
{
    if (atomic_load_explicit(bad_flag, memory_order_relaxed) != 0u) return;
    const int kb = p.kb;
    for (int i = (int)lid; i < kb; i += 128) {
        s_x[i] = x[p.k + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int r = p.r_start + (int)tgid * 128 + (int)lid;
    if (r >= p.r_start + p.r_len) return;

    float acc = x[r];
    const size_t ld_sz = (size_t)p.ld;
    size_t idx = (size_t)p.k * ld_sz + (size_t)r;
    int c = 0;
    for (; c + 3 < kb; c += 4) {
        const float a0 = (float)A[idx];
        const float a1 = (float)A[idx + ld_sz];
        const float a2 = (float)A[idx + 2u * ld_sz];
        const float a3 = (float)A[idx + 3u * ld_sz];
        acc = fma(-a0, s_x[c + 0], acc);
        acc = fma(-a1, s_x[c + 1], acc);
        acc = fma(-a2, s_x[c + 2], acc);
        acc = fma(-a3, s_x[c + 3], acc);
        idx += 4u * ld_sz;
    }
    for (; c < kb; ++c) {
        acc = fma(-(float)A[idx], s_x[c], acc);
        idx += ld_sz;
    }
    x[r] = acc;
}

template <typename T>
inline void mxp_trsv_trans_dot_impl(
    device const T *A,
    device float *x,
    device atomic_uint *bad_flag,
    constant ozaki_mxp_trsv_params_t &p,
    threadgroup float (&red0)[16],
    threadgroup float (&red1)[16],
    uint tgid,
    uint lid,
    uint sg_id,
    uint sg_count,
    uint lane)
{
    if (atomic_load_explicit(bad_flag, memory_order_relaxed) != 0u) return;
    const int c0 = p.k + (int)tgid * 2;
    if (c0 >= p.k + p.kb) return;
    const int c1 = c0 + 1;
    const bool has_c1 = (c1 < p.k + p.kb);
    const size_t ld_sz = (size_t)p.ld;
    device const T *col0 = A + (size_t)c0 * ld_sz;
    device const T *col1 = has_c1 ? (col0 + ld_sz) : col0;
    const int r_end = p.r_start + p.r_len;

    float s0 = 0.0f;
    float s1 = 0.0f;
    int r = p.r_start + (int)lid;
    for (; r + 256 < r_end; r += 512) {
        const float xr0 = x[r];
        const float xr1 = x[r + 256];
        s0 = fma((float)col0[r], xr0, s0);
        s0 = fma((float)col0[r + 256], xr1, s0);
        if (has_c1) {
            s1 = fma((float)col1[r], xr0, s1);
            s1 = fma((float)col1[r + 256], xr1, s1);
        }
    }
    for (; r < r_end; r += 256) {
        const float xr = x[r];
        s0 = fma((float)col0[r], xr, s0);
        if (has_c1) s1 = fma((float)col1[r], xr, s1);
    }

    const float sg0 = simd_sum(s0);
    const float sg1 = has_c1 ? simd_sum(s1) : 0.0f;
    if (lane == 0u) {
        red0[sg_id] = sg0;
        red1[sg_id] = sg1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        float tot0 = 0.0f;
        float tot1 = 0.0f;
        for (uint s = 0u; s < sg_count; ++s) {
            tot0 += red0[s];
            tot1 += red1[s];
        }
        x[c0] -= tot0;
        if (has_c1) x[c1] -= tot1;
    }
}

#define MXP_DEFINE_TRSV_KERNELS(SUFFIX, T)                                     \
kernel void mxp_trsv_diag_fwd_##SUFFIX(                                        \
    device const T *A [[buffer(0)]],                                           \
    device float *x [[buffer(1)]],                                             \
    device const float *diag_f32 [[buffer(2)]],                                \
    device atomic_uint *bad_flag [[buffer(3)]],                                \
    constant ozaki_mxp_trsv_params_t &p [[buffer(4)]],                         \
    uint lid [[thread_index_in_threadgroup]])                                  \
{                                                                              \
    threadgroup float s_x[256];                                                \
    mxp_trsv_diag_fwd_impl<T>(A, x, diag_f32, bad_flag, p, s_x, lid);          \
}                                                                              \
kernel void mxp_trsv_diag_bwd_upper_##SUFFIX(                                  \
    device const T *A [[buffer(0)]],                                           \
    device float *x [[buffer(1)]],                                             \
    device const float *diag_f32 [[buffer(2)]],                                \
    device atomic_uint *bad_flag [[buffer(3)]],                                \
    constant ozaki_mxp_trsv_params_t &p [[buffer(4)]],                         \
    uint lid [[thread_index_in_threadgroup]])                                  \
{                                                                              \
    threadgroup float s_x[256];                                                \
    mxp_trsv_diag_bwd_upper_impl<T>(A, x, diag_f32, bad_flag, p, s_x, lid);    \
}                                                                              \
kernel void mxp_trsv_diag_bwd_lt_##SUFFIX(                                     \
    device const T *A [[buffer(0)]],                                           \
    device float *x [[buffer(1)]],                                             \
    device const float *diag_f32 [[buffer(2)]],                                \
    device atomic_uint *bad_flag [[buffer(3)]],                                \
    constant ozaki_mxp_trsv_params_t &p [[buffer(4)]],                         \
    uint lid [[thread_index_in_threadgroup]],                                  \
    uint sg_id [[simdgroup_index_in_threadgroup]],                             \
    uint sg_count [[simdgroups_per_threadgroup]],                              \
    uint lane [[thread_index_in_simdgroup]])                                   \
{                                                                              \
    threadgroup float s_x[256];                                                \
    threadgroup float s_red[16];                                               \
    mxp_trsv_diag_bwd_lt_impl<T>(A, x, diag_f32, bad_flag, p, s_x, s_red, lid, sg_id, sg_count, lane); \
}                                                                              \
kernel void mxp_trsv_gemv_sub_##SUFFIX(                                        \
    device const T *A [[buffer(0)]],                                           \
    device float *x [[buffer(1)]],                                             \
    device atomic_uint *bad_flag [[buffer(2)]],                                \
    constant ozaki_mxp_trsv_params_t &p [[buffer(3)]],                         \
    uint tgid [[threadgroup_position_in_grid]],                                \
    uint lid [[thread_index_in_threadgroup]])                                  \
{                                                                              \
    threadgroup float s_x[256];                                                \
    mxp_trsv_gemv_sub_impl<T>(A, x, bad_flag, p, s_x, tgid, lid);              \
}                                                                              \
kernel void mxp_trsv_trans_dot_##SUFFIX(                                       \
    device const T *A [[buffer(0)]],                                           \
    device float *x [[buffer(1)]],                                             \
    device atomic_uint *bad_flag [[buffer(2)]],                                \
    constant ozaki_mxp_trsv_params_t &p [[buffer(3)]],                         \
    uint tgid [[threadgroup_position_in_grid]],                                \
    uint lid [[thread_index_in_threadgroup]],                                  \
    uint sg_id [[simdgroup_index_in_threadgroup]],                             \
    uint sg_count [[simdgroups_per_threadgroup]],                              \
    uint lane [[thread_index_in_simdgroup]])                                   \
{                                                                              \
    threadgroup float red0[16];                                                \
    threadgroup float red1[16];                                                \
    mxp_trsv_trans_dot_impl<T>(A, x, bad_flag, p, red0, red1, tgid, lid, sg_id, sg_count, lane); \
}

/* ============================================================================
 * Exported Compute Kernels
 * ============================================================================ */

#if !MXP_ENABLE_BF16 && !MXP_ENABLE_FP8

/* GPU single-pass max_abs + finiteness reduction for ColMajor panel
 * (p.rows = n_cols, p.cols = k_rows), enabling zero-sync single-CB Schedule A++! */
kernel void mxp_panel_reduce_max_f32(
    device const float *src [[buffer(0)]],
    device atomic_uint *scale_raw [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint num_tgs [[threadgroups_per_grid]])
{
    threadgroup uint sh_max[256];
    threadgroup uint sh_bad[256];

    const size_t total = (size_t)p.rows * (size_t)p.cols;
    const size_t k_sz = (size_t)p.cols;
    const size_t stride = (size_t)tg_size * (size_t)num_tgs;
    uint lmax = 0u;
    uint lbad = 0u;

    for (size_t idx = (size_t)tgid * (size_t)tg_size + (size_t)tid; idx < total; idx += stride) {
        const size_t j = idx / k_sz;
        const size_t r = idx - j * k_sz;
        const float v = src[(size_t)(p.src_col0 + (int)j) * (size_t)p.src_ld +
                            (size_t)(p.src_row0 + (int)r)];
        const uint abits = as_type<uint>(v) & 0x7FFFFFFFu;
        if ((abits & 0x7F800000u) == 0x7F800000u) {
            lbad = 1u;
        } else if (abits > lmax) {
            lmax = abits;
        }
    }

    sh_max[tid] = lmax;
    sh_bad[tid] = lbad;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tg_size >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            if (sh_max[tid + s] > sh_max[tid]) sh_max[tid] = sh_max[tid + s];
            sh_bad[tid] |= sh_bad[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        if (sh_max[0] != 0u) {
            atomic_fetch_max_explicit(&scale_raw[0], sh_max[0], memory_order_relaxed);
        }
        if (sh_bad[0] != 0u) {
            atomic_store_explicit(&scale_raw[1], 1u, memory_order_relaxed);
        }
    }
}

kernel void mxp_panel_finalize_scale_f32(
    device ozaki_mxp_gpu_scale_t *sc [[buffer(0)]])
{
    const uint mb = sc->max_bits;
    if (sc->bad_flag != 0u || mb == 0u) {
        sc->shift_exp = 0;
        sc->scale_down = 1.0f;
        return;
    }
    int shift = (int)((mb >> 23) & 0xFFu) - 127;
    if (shift > 120) shift = 120;
    if (shift < -120) shift = -120;
    sc->shift_exp = shift;
    sc->scale_down = ldexp(1.0f, -shift);
}

/* FP8 E4M3 per-panel power-of-2 scale finalizer: shifts panel max into [32.0, 64.0)
 * (<= 64.0 << 448.0 FP8 E4M3 max normal) maximizing normal-range coverage [2^-6, 64). */
kernel void mxp_panel_finalize_scale_fp8_f32(
    device ozaki_mxp_gpu_scale_t *sc [[buffer(0)]])
{
    const uint mb = sc->max_bits;
    if (sc->bad_flag != 0u || mb == 0u) {
        sc->shift_exp = 0;
        sc->scale_down = 1.0f;
        return;
    }
    int shift = (int)((mb >> 23) & 0xFFu) - 127 - 5;
    if (shift > 114) shift = 114;
    if (shift < -114) shift = -114;
    sc->shift_exp = shift;
    sc->scale_down = ldexp(1.0f, -shift);
}

/* ---- SIMDgroup-Per-Column Cycle-Parallel GPU LASWP ---- */
kernel void mxp_laswp_col_f32(
    device float *matrix [[buffer(0)]],
    device const uint32_t *offsets [[buffer(1)]],
    device const uint32_t *rows [[buffer(2)]],
    constant ozaki_mxp_laswp_params_t &p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_count [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_size [[threads_per_simdgroup]])
{
    mxp_laswp_col_sg_impl<float, false>(
        matrix, offsets, rows, p, nullptr, tgid, sg_id, sg_count, lane, sg_size);
}

kernel void mxp_laswp_col_f16(
    device half *matrix [[buffer(0)]],
    device const uint32_t *offsets [[buffer(1)]],
    device const uint32_t *rows [[buffer(2)]],
    constant ozaki_mxp_laswp_params_t &p [[buffer(3)]],
    device float *diag_f32 [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_count [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_size [[threads_per_simdgroup]])
{
    mxp_laswp_col_sg_impl<half, true>(
        matrix, offsets, rows, p, diag_f32, tgid, sg_id, sg_count, lane, sg_size);
}

/* ---- Pack Kernels (FP32 source & resident FP16 source) ---- */
kernel void mxp_pack_col_trans_f32(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup float sh[32][33];
    mxp_pack_col_trans_f32_impl<float>(src, dst, p, p.scale, sh, tgid, tid);
}

kernel void mxp_pack_col_trans_dyn_f32(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    device const ozaki_mxp_gpu_scale_t *sc [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    if (sc->bad_flag != 0u) return;
    threadgroup float sh[32][33];
    mxp_pack_col_trans_f32_impl<float>(src, dst, p, 1.0f, sh, tgid, tid);
}

kernel void mxp_pack_col_copy_f32(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    mxp_pack_col_copy_f32_impl<float>(src, dst, p, p.scale, gid);
}

kernel void mxp_pack_col_copy_dyn_f32(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    device const ozaki_mxp_gpu_scale_t *sc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (sc->bad_flag != 0u) return;
    mxp_pack_col_copy_f32_impl<float>(src, dst, p, 1.0f, gid);
}

kernel void mxp_pack_col_trans_f16(
    device const float *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup float sh[32][33];
    mxp_pack_col_trans_f32_impl<half>(src, dst, p, p.scale, sh, tgid, tid);
}

kernel void mxp_pack_col_trans_dyn_f16(
    device const float *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    device const ozaki_mxp_gpu_scale_t *sc [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    if (sc->bad_flag != 0u) return;
    threadgroup float sh[32][33];
    mxp_pack_col_trans_f32_impl<half>(src, dst, p, sc->scale_down, sh, tgid, tid);
}

kernel void mxp_pack_col_copy_f16(
    device const float *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    mxp_pack_col_copy_f32_impl<half>(src, dst, p, p.scale, gid);
}

kernel void mxp_pack_col_copy_dyn_f16(
    device const float *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    device const ozaki_mxp_gpu_scale_t *sc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (sc->bad_flag != 0u) return;
    mxp_pack_col_copy_f32_impl<half>(src, dst, p, sc->scale_down, gid);
}

kernel void mxp_pack_col_trans_f16_to_f16(
    device const half *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup half sh[32][33];
    mxp_pack_col_trans_same_impl<half>(src, dst, p, sh, tgid, tid);
}

kernel void mxp_pack_col_copy_f16_to_f16(
    device const half *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    mxp_pack_col_copy_same_impl<half>(src, dst, p, gid);
}

/* ---- GEMM Kernels (FP32 C & Resident FP16 C with Exact FP32 Diag Overlay) ---- */
kernel void mxp_gemm_f32(
    device float *A_pack [[buffer(0)]],
    device float *B_pack [[buffer(1)]],
    device float *C_ptr [[buffer(2)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    mxp_gemm_impl<float, float, false, false>(A_pack, B_pack, C_ptr, p, p.alpha_eff, nullptr, nullptr, tgid);
}

kernel void mxp_gemm_dyn_f32(
    device float *A_pack [[buffer(0)]],
    device float *B_pack [[buffer(1)]],
    device float *C_ptr [[buffer(2)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(3)]],
    device ozaki_mxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (sc->bad_flag != 0u || (sc->max_bits == 0u && p.beta_mode == 1)) return;
    mxp_gemm_impl<float, float, false, false>(A_pack, B_pack, C_ptr, p, p.alpha_eff, nullptr, nullptr, tgid);
}

kernel void mxp_gemm_dyn2_f32(
    device float *A_pack [[buffer(0)]],
    device float *B_pack [[buffer(1)]],
    device float *C_ptr [[buffer(2)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(3)]],
    device ozaki_mxp_gpu_scale_t *sc_a [[buffer(4)]],
    device ozaki_mxp_gpu_scale_t *sc_b [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (sc_a->bad_flag != 0u || sc_b->bad_flag != 0u) return;
    if ((sc_a->max_bits == 0u || sc_b->max_bits == 0u) && p.beta_mode == 1) return;
    mxp_gemm_impl<float, float, false, false>(A_pack, B_pack, C_ptr, p, p.alpha_eff, nullptr, nullptr, tgid);
}

kernel void mxp_gemm_f16(
    device half *A_pack [[buffer(0)]],
    device half *B_pack [[buffer(1)]],
    device float *C_ptr [[buffer(2)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    mxp_gemm_impl<half, float, false, false>(A_pack, B_pack, C_ptr, p, p.alpha_eff, nullptr, nullptr, tgid);
}

kernel void mxp_gemm_dyn_f16(
    device half *A_pack [[buffer(0)]],
    device half *B_pack [[buffer(1)]],
    device float *C_ptr [[buffer(2)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(3)]],
    device ozaki_mxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (sc->bad_flag != 0u || (sc->max_bits == 0u && p.beta_mode == 1)) return;
    const float alpha = (p.use_dyn_scale != 0) ? (p.alpha_eff * ldexp(1.0f, sc->shift_exp)) : p.alpha_eff;
    if (!isfinite(alpha)) {
        sc->bad_flag = 1u;
        return;
    }
    mxp_gemm_impl<half, float, false, false>(A_pack, B_pack, C_ptr, p, alpha, nullptr, nullptr, tgid);
}

kernel void mxp_gemm_dyn2_f16(
    device half *A_pack [[buffer(0)]],
    device half *B_pack [[buffer(1)]],
    device float *C_ptr [[buffer(2)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(3)]],
    device ozaki_mxp_gpu_scale_t *sc_a [[buffer(4)]],
    device ozaki_mxp_gpu_scale_t *sc_b [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (sc_a->bad_flag != 0u || sc_b->bad_flag != 0u) return;
    if ((sc_a->max_bits == 0u || sc_b->max_bits == 0u) && p.beta_mode == 1) return;
    int sh = 0;
    if ((p.use_dyn_scale & 1) != 0) sh += sc_a->shift_exp;
    if ((p.use_dyn_scale & 2) != 0) sh += sc_b->shift_exp;
    const float alpha = (sh != 0) ? (p.alpha_eff * ldexp(1.0f, sh)) : p.alpha_eff;
    if (!isfinite(alpha)) {
        sc_a->bad_flag = 1u;
        return;
    }
    mxp_gemm_impl<half, float, false, false>(A_pack, B_pack, C_ptr, p, alpha, nullptr, nullptr, tgid);
}

kernel void mxp_gemm_f16_c16(
    device half *A_pack [[buffer(0)]],
    device half *B_pack [[buffer(1)]],
    device half *C_ptr [[buffer(2)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(3)]],
    device atomic_uint *bad_flag [[buffer(4)]],
    device float *diag_f32 [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (atomic_load_explicit(bad_flag, memory_order_relaxed) != 0u) return;
    mxp_gemm_impl<half, half, true, true>(A_pack, B_pack, C_ptr, p, p.alpha_eff, bad_flag, diag_f32, tgid);
}

/* ---- Lower-Triangular SSYRK Kernels ---- */
kernel void mxp_syrk_lower_f32(
    device float *A_pack [[buffer(0)]],
    device float *C_ptr [[buffer(1)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    mxp_syrk_lower_impl<float, float, false, false>(A_pack, C_ptr, p, p.alpha_eff, nullptr, nullptr, tgid);
}

kernel void mxp_syrk_lower_dyn_f32(
    device float *A_pack [[buffer(0)]],
    device float *C_ptr [[buffer(1)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(2)]],
    device ozaki_mxp_gpu_scale_t *sc [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (sc->bad_flag != 0u || (sc->max_bits == 0u && p.beta_mode == 1)) return;
    mxp_syrk_lower_impl<float, float, false, false>(A_pack, C_ptr, p, p.alpha_eff, nullptr, nullptr, tgid);
}

kernel void mxp_syrk_lower_f16(
    device half *A_pack [[buffer(0)]],
    device float *C_ptr [[buffer(1)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    mxp_syrk_lower_impl<half, float, false, false>(A_pack, C_ptr, p, p.alpha_eff, nullptr, nullptr, tgid);
}

kernel void mxp_syrk_lower_dyn_f16(
    device half *A_pack [[buffer(0)]],
    device float *C_ptr [[buffer(1)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(2)]],
    device ozaki_mxp_gpu_scale_t *sc [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (sc->bad_flag != 0u || (sc->max_bits == 0u && p.beta_mode == 1)) return;
    const float alpha = (p.use_dyn_scale != 0) ? (p.alpha_eff * ldexp(1.0f, 2 * sc->shift_exp)) : p.alpha_eff;
    if (!isfinite(alpha)) {
        sc->bad_flag = 1u;
        return;
    }
    mxp_syrk_lower_impl<half, float, false, false>(A_pack, C_ptr, p, alpha, nullptr, nullptr, tgid);
}

kernel void mxp_syrk_lower_f16_c16(
    device half *A_pack [[buffer(0)]],
    device half *C_ptr [[buffer(1)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(2)]],
    device atomic_uint *bad_flag [[buffer(3)]],
    device float *diag_f32 [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (atomic_load_explicit(bad_flag, memory_order_relaxed) != 0u) return;
    mxp_syrk_lower_impl<half, half, true, true>(A_pack, C_ptr, p, p.alpha_eff, bad_flag, diag_f32, tgid);
}

kernel void mxp_gemm_dual_f16_c16(
    device half *A_pack [[buffer(0)]],
    device half *B_pack [[buffer(1)]],
    device half *C_ptr [[buffer(2)]],
    device half *U_pack [[buffer(3)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(4)]],
    device atomic_uint *bad_flag [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (atomic_load_explicit(bad_flag, memory_order_relaxed) != 0u) return;
    mxp_gemm_dual_impl<half, half, true>(A_pack, B_pack, C_ptr, U_pack, p, p.alpha_eff, bad_flag, tgid);
}

kernel void mxp_gemm_nn_direct_f16_c16(
    device half *B_pack [[buffer(0)]],
    device half *C_ptr [[buffer(1)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(2)]],
    device atomic_uint *bad_flag [[buffer(3)]],
    device float *diag_f32 [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (atomic_load_explicit(bad_flag, memory_order_relaxed) != 0u) return;
    mxp_gemm_nn_direct_impl<half, half, true>(B_pack, C_ptr, p, p.alpha_eff, bad_flag, diag_f32, tgid);
}

kernel void mxp_gemm_tn_direct_f16_c16(
    device half *C_ptr [[buffer(0)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(1)]],
    device atomic_uint *bad_flag [[buffer(2)]],
    device float *diag_f32 [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (atomic_load_explicit(bad_flag, memory_order_relaxed) != 0u) return;
    mxp_gemm_tn_direct_impl<half, half, true>(C_ptr, p, p.alpha_eff, bad_flag, diag_f32, tgid);
}

kernel void mxp_syrk_lower_direct_f16_c16(
    device half *C_ptr [[buffer(0)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(1)]],
    device atomic_uint *bad_flag [[buffer(2)]],
    device float *diag_f32 [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (atomic_load_explicit(bad_flag, memory_order_relaxed) != 0u) return;
    mxp_syrk_lower_direct_impl<half, half, true>(C_ptr, p, p.alpha_eff, bad_flag, diag_f32, tgid);
}

MXP_DEFINE_TRSV_KERNELS(f32, float)
MXP_DEFINE_TRSV_KERNELS(f16, half)

#elif MXP_ENABLE_BF16

/* Compiled lazily in a separate Metal library so devices without bfloat
 * matmul2d support never break FP32/FP16 compilation. */

kernel void mxp_laswp_col_bf16(
    device bfloat *matrix [[buffer(0)]],
    device const uint32_t *offsets [[buffer(1)]],
    device const uint32_t *rows [[buffer(2)]],
    constant ozaki_mxp_laswp_params_t &p [[buffer(3)]],
    device float *diag_f32 [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_count [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_size [[threads_per_simdgroup]])
{
    mxp_laswp_col_sg_impl<bfloat, true>(
        matrix, offsets, rows, p, diag_f32, tgid, sg_id, sg_count, lane, sg_size);
}

kernel void mxp_pack_col_trans_bf16(
    device const float *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup float sh[32][33];
    mxp_pack_col_trans_f32_impl<bfloat>(src, dst, p, p.scale, sh, tgid, tid);
}

kernel void mxp_pack_col_trans_dyn_bf16(
    device const float *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    device const ozaki_mxp_gpu_scale_t *sc [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    if (sc->bad_flag != 0u) return;
    threadgroup float sh[32][33];
    mxp_pack_col_trans_f32_impl<bfloat>(src, dst, p, sc->scale_down, sh, tgid, tid);
}

kernel void mxp_pack_col_copy_bf16(
    device const float *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    mxp_pack_col_copy_f32_impl<bfloat>(src, dst, p, p.scale, gid);
}

kernel void mxp_pack_col_copy_dyn_bf16(
    device const float *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    device const ozaki_mxp_gpu_scale_t *sc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (sc->bad_flag != 0u) return;
    mxp_pack_col_copy_f32_impl<bfloat>(src, dst, p, sc->scale_down, gid);
}

kernel void mxp_pack_col_trans_bf16_to_bf16(
    device const bfloat *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup bfloat sh[32][33];
    mxp_pack_col_trans_same_impl<bfloat>(src, dst, p, sh, tgid, tid);
}

kernel void mxp_pack_col_copy_bf16_to_bf16(
    device const bfloat *src [[buffer(0)]],
    device bfloat *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    mxp_pack_col_copy_same_impl<bfloat>(src, dst, p, gid);
}

kernel void mxp_gemm_bf16(
    device bfloat *A_pack [[buffer(0)]],
    device bfloat *B_pack [[buffer(1)]],
    device float *C_ptr [[buffer(2)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    mxp_gemm_impl<bfloat, float, false, false>(A_pack, B_pack, C_ptr, p, p.alpha_eff, nullptr, nullptr, tgid);
}

kernel void mxp_gemm_dyn_bf16(
    device bfloat *A_pack [[buffer(0)]],
    device bfloat *B_pack [[buffer(1)]],
    device float *C_ptr [[buffer(2)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(3)]],
    device ozaki_mxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (sc->bad_flag != 0u || (sc->max_bits == 0u && p.beta_mode == 1)) return;
    const float alpha = (p.use_dyn_scale != 0) ? (p.alpha_eff * ldexp(1.0f, sc->shift_exp)) : p.alpha_eff;
    if (!isfinite(alpha)) {
        sc->bad_flag = 1u;
        return;
    }
    mxp_gemm_impl<bfloat, float, false, false>(A_pack, B_pack, C_ptr, p, alpha, nullptr, nullptr, tgid);
}

kernel void mxp_gemm_dyn2_bf16(
    device bfloat *A_pack [[buffer(0)]],
    device bfloat *B_pack [[buffer(1)]],
    device float *C_ptr [[buffer(2)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(3)]],
    device ozaki_mxp_gpu_scale_t *sc_a [[buffer(4)]],
    device ozaki_mxp_gpu_scale_t *sc_b [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (sc_a->bad_flag != 0u || sc_b->bad_flag != 0u) return;
    if ((sc_a->max_bits == 0u || sc_b->max_bits == 0u) && p.beta_mode == 1) return;
    int sh = 0;
    if ((p.use_dyn_scale & 1) != 0) sh += sc_a->shift_exp;
    if ((p.use_dyn_scale & 2) != 0) sh += sc_b->shift_exp;
    const float alpha = (sh != 0) ? (p.alpha_eff * ldexp(1.0f, sh)) : p.alpha_eff;
    if (!isfinite(alpha)) {
        sc_a->bad_flag = 1u;
        return;
    }
    mxp_gemm_impl<bfloat, float, false, false>(A_pack, B_pack, C_ptr, p, alpha, nullptr, nullptr, tgid);
}

kernel void mxp_gemm_bf16_cbf16(
    device bfloat *A_pack [[buffer(0)]],
    device bfloat *B_pack [[buffer(1)]],
    device bfloat *C_ptr [[buffer(2)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(3)]],
    device atomic_uint *bad_flag [[buffer(4)]],
    device float *diag_f32 [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (atomic_load_explicit(bad_flag, memory_order_relaxed) != 0u) return;
    mxp_gemm_impl<bfloat, bfloat, true, false>(A_pack, B_pack, C_ptr, p, p.alpha_eff, bad_flag, diag_f32, tgid);
}

kernel void mxp_syrk_lower_bf16(
    device bfloat *A_pack [[buffer(0)]],
    device float *C_ptr [[buffer(1)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    mxp_syrk_lower_impl<bfloat, float, false, false>(A_pack, C_ptr, p, p.alpha_eff, nullptr, nullptr, tgid);
}

kernel void mxp_syrk_lower_dyn_bf16(
    device bfloat *A_pack [[buffer(0)]],
    device float *C_ptr [[buffer(1)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(2)]],
    device ozaki_mxp_gpu_scale_t *sc [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (sc->bad_flag != 0u || (sc->max_bits == 0u && p.beta_mode == 1)) return;
    const float alpha = (p.use_dyn_scale != 0) ? (p.alpha_eff * ldexp(1.0f, 2 * sc->shift_exp)) : p.alpha_eff;
    if (!isfinite(alpha)) {
        sc->bad_flag = 1u;
        return;
    }
    mxp_syrk_lower_impl<bfloat, float, false, false>(A_pack, C_ptr, p, alpha, nullptr, nullptr, tgid);
}

kernel void mxp_syrk_lower_bf16_cbf16(
    device bfloat *A_pack [[buffer(0)]],
    device bfloat *C_ptr [[buffer(1)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(2)]],
    device atomic_uint *bad_flag [[buffer(3)]],
    device float *diag_f32 [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (atomic_load_explicit(bad_flag, memory_order_relaxed) != 0u) return;
    mxp_syrk_lower_impl<bfloat, bfloat, true, false>(A_pack, C_ptr, p, p.alpha_eff, bad_flag, diag_f32, tgid);
}

kernel void mxp_gemm_dual_bf16_cbf16(
    device bfloat *A_pack [[buffer(0)]],
    device bfloat *B_pack [[buffer(1)]],
    device bfloat *C_ptr [[buffer(2)]],
    device bfloat *U_pack [[buffer(3)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(4)]],
    device atomic_uint *bad_flag [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (atomic_load_explicit(bad_flag, memory_order_relaxed) != 0u) return;
    mxp_gemm_dual_impl<bfloat, bfloat, false>(A_pack, B_pack, C_ptr, U_pack, p, p.alpha_eff, bad_flag, tgid);
}

kernel void mxp_gemm_nn_direct_bf16_cbf16(
    device bfloat *B_pack [[buffer(0)]],
    device bfloat *C_ptr [[buffer(1)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(2)]],
    device atomic_uint *bad_flag [[buffer(3)]],
    device float *diag_f32 [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (atomic_load_explicit(bad_flag, memory_order_relaxed) != 0u) return;
    mxp_gemm_nn_direct_impl<bfloat, bfloat, false>(B_pack, C_ptr, p, p.alpha_eff, bad_flag, diag_f32, tgid);
}

kernel void mxp_gemm_tn_direct_bf16_cbf16(
    device bfloat *C_ptr [[buffer(0)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(1)]],
    device atomic_uint *bad_flag [[buffer(2)]],
    device float *diag_f32 [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (atomic_load_explicit(bad_flag, memory_order_relaxed) != 0u) return;
    mxp_gemm_tn_direct_impl<bfloat, bfloat, false>(C_ptr, p, p.alpha_eff, bad_flag, diag_f32, tgid);
}

kernel void mxp_syrk_lower_direct_bf16_cbf16(
    device bfloat *C_ptr [[buffer(0)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(1)]],
    device atomic_uint *bad_flag [[buffer(2)]],
    device float *diag_f32 [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (atomic_load_explicit(bad_flag, memory_order_relaxed) != 0u) return;
    mxp_syrk_lower_direct_impl<bfloat, bfloat, false>(C_ptr, p, p.alpha_eff, bad_flag, diag_f32, tgid);
}

MXP_DEFINE_TRSV_KERNELS(bf16, bfloat)

#elif MXP_ENABLE_FP8

/* Compiled lazily ONLY on opt-in OZAKI_MXP_PREC=fp8 using MTLLanguageVersion4_1
 * (Day-1 ready for M6/M7 Neural Accelerators; zero compile/runtime cost on default AUTO). */
#if defined(__HAVE_METAL_FP8_E4M3_FORMAT_TYPE__) && defined(__HAVE_PACKED_NUMERIC_TYPE_PACK_UNPACK__)

inline void mxp_pack_col_trans_fp8_impl(
    device const float *src,
    device uchar *dst,
    constant ozaki_mxp_pack_params_t &p,
    float scale_val,
    threadgroup float (&sh)[32][33],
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
        float v = 0.0f;
        if (r_in < p.rows && c_in < p.cols) {
            const size_t src_idx =
                (size_t)(p.src_col0 + c_in) * (size_t)p.src_ld + (size_t)(p.src_row0 + r_in);
            v = src[src_idx] * scale_val;
        }
        sh[tx][lc] = v;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 256 threads pack 32 rows x 8 quads (4 contiguous FP8 bytes per thread) */
    const int linear = ty * 32 + tx;
    const int lr = linear >> 3;
    const int lc4 = (linear & 7) << 2;
    const int r_out = r_base + lr;
    const int c_out = c_base + lc4;
    if (r_out < p.rows_pad && c_out + 3 < p.cols_pad) {
        const float4 v4 = float4(sh[lr][lc4 + 0], sh[lr][lc4 + 1], sh[lr][lc4 + 2], sh[lr][lc4 + 3]);
        const auto packed = metal::pack<metal_fp8_e4m3_format>(v4).as_storage_type();
        device uchar *d = dst + (size_t)r_out * (size_t)p.cols_pad + (size_t)c_out;
        d[0] = packed[0];
        d[1] = packed[1];
        d[2] = packed[2];
        d[3] = packed[3];
    }
}

inline void mxp_pack_col_copy_fp8_impl(
    device const float *src,
    device uchar *dst,
    constant ozaki_mxp_pack_params_t &p,
    float scale_val,
    uint2 gid)
{
    const int p0 = (int)(gid.x * 4u);
    const int j = (int)gid.y;
    if (j >= p.rows_pad || p0 + 3 >= p.cols_pad) return;
    float4 v4 = float4(0.0f);
    if (j < p.rows) {
        const size_t col_base = (size_t)(p.src_col0 + j) * (size_t)p.src_ld + (size_t)p.src_row0;
        if (p0 + 0 < p.cols) v4[0] = src[col_base + (size_t)(p0 + 0)] * scale_val;
        if (p0 + 1 < p.cols) v4[1] = src[col_base + (size_t)(p0 + 1)] * scale_val;
        if (p0 + 2 < p.cols) v4[2] = src[col_base + (size_t)(p0 + 2)] * scale_val;
        if (p0 + 3 < p.cols) v4[3] = src[col_base + (size_t)(p0 + 3)] * scale_val;
    }
    const auto packed = metal::pack<metal_fp8_e4m3_format>(v4).as_storage_type();
    device uchar *d = dst + (size_t)j * (size_t)p.cols_pad + (size_t)p0;
    d[0] = packed[0];
    d[1] = packed[1];
    d[2] = packed[2];
    d[3] = packed[3];
}

inline void mxp_gemm_fp8_impl(
    device uchar *A_pack,
    device uchar *B_pack,
    device float *C_ptr,
    constant ozaki_mxp_gemm_params_t &p,
    float alpha,
    uint2 tgid)
{
    if (p.M <= 0 || p.N <= 0 || p.K_pad <= 0) return;
    constexpr int SM = MXP_TILE_SM;
    constexpr int SN = MXP_TILE_SN;

    const int tiles_x = p.M_pad / SN;
    const int tiles_y = p.N_pad / SM;
    const uint2 tile = mxp_swizzle_tile_xy(tgid, tiles_x, tiles_y, p.swizzle_log2);

    device uchar *A_sub = A_pack + (size_t)p.a_row_off * (size_t)p.K_pad;
    device uchar *B_sub = B_pack + (size_t)p.b_row_off * (size_t)p.K_pad;

    auto B_ten = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(
        B_sub, dextents<int32_t, 2>(p.K_pad, p.N_pad));
    auto A_ten = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(
        A_sub, dextents<int32_t, 2>(p.K_pad, p.M_pad));

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<MXP_TILE_NSG>> op;

    auto mLhs = B_ten.slice(0, (int)(tile.y * SM));
    auto mRhs = A_ten.slice(0, (int)(tile.x * SN));
    auto cT = op.get_destination_cooperative_tensor<decltype(mLhs), decltype(mRhs), float>();
    #pragma unroll
    for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
        if (cT.is_valid_element(e)) cT[e] = 0.0f;
    }
    op.run(mLhs, mRhs, cT);

    const int base_i = (int)(tile.x * SN);
    const int base_j = (int)(tile.y * SM);
    const float beta = p.beta;
    const int bmode = p.beta_mode;
    const bool full_tile = (base_i + SN <= p.M) && (base_j + SM <= p.N);

    if (full_tile && bmode == 1) {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const size_t pos =
                    (size_t)(p.c_col0 + base_j + idx[1]) * (size_t)p.c_ld +
                    (size_t)(p.c_row0 + base_i + idx[0]);
                C_ptr[pos] = fma(alpha, cT[e], C_ptr[pos]);
            }
        }
    } else if (full_tile && bmode == 0) {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const size_t pos =
                    (size_t)(p.c_col0 + base_j + idx[1]) * (size_t)p.c_ld +
                    (size_t)(p.c_row0 + base_i + idx[0]);
                C_ptr[pos] = alpha * cT[e];
            }
        }
    } else {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i < p.M && j < p.N) {
                    const size_t pos =
                        (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    if (bmode == 1) C_ptr[pos] = fma(alpha, cT[e], C_ptr[pos]);
                    else if (bmode == 0) C_ptr[pos] = alpha * cT[e];
                    else C_ptr[pos] = fma(alpha, cT[e], beta * C_ptr[pos]);
                }
            }
        }
    }
}

inline void mxp_syrk_lower_fp8_impl(
    device uchar *A_pack,
    device float *C_ptr,
    constant ozaki_mxp_gemm_params_t &p,
    float alpha,
    uint2 tgid)
{
    if (p.N <= 0 || p.K_pad <= 0) return;
    constexpr int SM = MXP_TILE_SM;
    constexpr int SN = MXP_TILE_SN;

    uint2 tile;
    if (SM == SN) {
        const int T_tiles = p.N_pad / SM;
        tile = mxp_swizzle_tri_xy(tgid.x, T_tiles, p.swizzle_log2, true);
        if (tile.x < tile.y) return;
    } else if (SM == 2 * SN) {
        const int T_macro = p.N_pad / SM;
        const uint2 macro = mxp_swizzle_tri_xy(tgid.x, T_macro, p.swizzle_log2, true);
        if (macro.x < macro.y) return;
        tile = uint2(macro.x * 2u + tgid.y, macro.y);
    } else if (2 * SM == SN) {
        const int T_macro = p.N_pad / SN;
        const uint2 macro = mxp_swizzle_tri_xy(tgid.x, T_macro, p.swizzle_log2, true);
        if (macro.x < macro.y) return;
        tile = uint2(macro.x, macro.y * 2u + tgid.y);
    } else {
        tile = mxp_swizzle_tile_xy(tgid, p.M_pad / SN, p.N_pad / SM, p.swizzle_log2);
        if (((int)tile.x + 1) * SN <= (int)tile.y * SM) return;
    }

    device uchar *A_sub = A_pack + (size_t)p.a_row_off * (size_t)p.K_pad;
    auto A_ten = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(
        A_sub, dextents<int32_t, 2>(p.K_pad, p.N_pad));

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<MXP_TILE_NSG>> op;

    auto mLhs = A_ten.slice(0, (int)(tile.y * SM));
    auto mRhs = A_ten.slice(0, (int)(tile.x * SN));
    auto cT = op.get_destination_cooperative_tensor<decltype(mLhs), decltype(mRhs), float>();
    #pragma unroll
    for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
        if (cT.is_valid_element(e)) cT[e] = 0.0f;
    }
    op.run(mLhs, mRhs, cT);

    const int base_i = (int)(tile.x * SN);
    const int base_j = (int)(tile.y * SM);
    const float beta = p.beta;
    const int bmode = p.beta_mode;
    const bool strict_lower_tile = (base_i >= base_j + SM - 1);
    const bool full_tile = (base_i + SN <= p.N) && (base_j + SM <= p.N);

    if (strict_lower_tile && full_tile && bmode == 1) {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const size_t pos =
                    (size_t)(p.c_col0 + base_j + idx[1]) * (size_t)p.c_ld +
                    (size_t)(p.c_row0 + base_i + idx[0]);
                C_ptr[pos] = fma(alpha, cT[e], C_ptr[pos]);
            }
        }
    } else {
        #pragma unroll
        for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
            if (cT.is_valid_element(e)) {
                auto idx = cT.get_multidimensional_index(e);
                const int i = base_i + idx[0];
                const int j = base_j + idx[1];
                if (i >= j && i < p.N && j < p.N) {
                    const size_t pos =
                        (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                    if (bmode == 1) C_ptr[pos] = fma(alpha, cT[e], C_ptr[pos]);
                    else if (bmode == 0) C_ptr[pos] = alpha * cT[e];
                    else C_ptr[pos] = fma(alpha, cT[e], beta * C_ptr[pos]);
                }
            }
        }
    }
}

kernel void mxp_pack_col_trans_fp8(
    device const float *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup float sh[32][33];
    mxp_pack_col_trans_fp8_impl(src, dst, p, p.scale, sh, tgid, tid);
}

kernel void mxp_pack_col_trans_dyn_fp8(
    device const float *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    device const ozaki_mxp_gpu_scale_t *sc [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    if (sc->bad_flag != 0u) return;
    threadgroup float sh[32][33];
    mxp_pack_col_trans_fp8_impl(src, dst, p, sc->scale_down, sh, tgid, tid);
}

kernel void mxp_pack_col_copy_fp8(
    device const float *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    mxp_pack_col_copy_fp8_impl(src, dst, p, p.scale, gid);
}

kernel void mxp_pack_col_copy_dyn_fp8(
    device const float *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],
    device const ozaki_mxp_gpu_scale_t *sc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (sc->bad_flag != 0u) return;
    mxp_pack_col_copy_fp8_impl(src, dst, p, sc->scale_down, gid);
}

kernel void mxp_gemm_fp8(
    device uchar *A_pack [[buffer(0)]],
    device uchar *B_pack [[buffer(1)]],
    device float *C_ptr [[buffer(2)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    mxp_gemm_fp8_impl(A_pack, B_pack, C_ptr, p, p.alpha_eff, tgid);
}

kernel void mxp_gemm_dyn_fp8(
    device uchar *A_pack [[buffer(0)]],
    device uchar *B_pack [[buffer(1)]],
    device float *C_ptr [[buffer(2)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(3)]],
    device ozaki_mxp_gpu_scale_t *sc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (sc->bad_flag != 0u || (sc->max_bits == 0u && p.beta_mode == 1)) return;
    const float alpha = (p.use_dyn_scale != 0) ? (p.alpha_eff * ldexp(1.0f, sc->shift_exp)) : p.alpha_eff;
    if (!isfinite(alpha)) {
        sc->bad_flag = 1u;
        return;
    }
    mxp_gemm_fp8_impl(A_pack, B_pack, C_ptr, p, alpha, tgid);
}

kernel void mxp_gemm_dyn2_fp8(
    device uchar *A_pack [[buffer(0)]],
    device uchar *B_pack [[buffer(1)]],
    device float *C_ptr [[buffer(2)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(3)]],
    device ozaki_mxp_gpu_scale_t *sc_a [[buffer(4)]],
    device ozaki_mxp_gpu_scale_t *sc_b [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (sc_a->bad_flag != 0u || sc_b->bad_flag != 0u) return;
    if ((sc_a->max_bits == 0u || sc_b->max_bits == 0u) && p.beta_mode == 1) return;
    int sh = 0;
    if ((p.use_dyn_scale & 1) != 0) sh += sc_a->shift_exp;
    if ((p.use_dyn_scale & 2) != 0) sh += sc_b->shift_exp;
    const float alpha = (sh != 0) ? (p.alpha_eff * ldexp(1.0f, sh)) : p.alpha_eff;
    if (!isfinite(alpha)) {
        sc_a->bad_flag = 1u;
        return;
    }
    mxp_gemm_fp8_impl(A_pack, B_pack, C_ptr, p, alpha, tgid);
}

kernel void mxp_syrk_lower_fp8(
    device uchar *A_pack [[buffer(0)]],
    device float *C_ptr [[buffer(1)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    mxp_syrk_lower_fp8_impl(A_pack, C_ptr, p, p.alpha_eff, tgid);
}

kernel void mxp_syrk_lower_dyn_fp8(
    device uchar *A_pack [[buffer(0)]],
    device float *C_ptr [[buffer(1)]],
    constant ozaki_mxp_gemm_params_t &p [[buffer(2)]],
    device ozaki_mxp_gpu_scale_t *sc [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (sc->bad_flag != 0u || (sc->max_bits == 0u && p.beta_mode == 1)) return;
    const float alpha = (p.use_dyn_scale != 0) ? (p.alpha_eff * ldexp(1.0f, 2 * sc->shift_exp)) : p.alpha_eff;
    if (!isfinite(alpha)) {
        sc->bad_flag = 1u;
        return;
    }
    mxp_syrk_lower_fp8_impl(A_pack, C_ptr, p, alpha, tgid);
}

#endif /* __HAVE_METAL_FP8_E4M3_FORMAT_TYPE__ */
#endif
