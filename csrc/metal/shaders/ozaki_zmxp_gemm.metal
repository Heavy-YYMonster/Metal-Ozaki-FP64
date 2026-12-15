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
 * Planar complex FP16 / BF16 / FP32 (+ Opt-In FP8 E4M3)
 * 3M/4M GEMM and lower CHERK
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
    atomic_uint bad_flag;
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
static_assert(sizeof(ozaki_zmxp_laswp_params_t) == 24, "ozaki_zmxp_laswp_params_t size mismatch");

#include "ozaki_mxp_tiles.metal.h"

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

// Only the transposed Cholesky panel carries both sum and difference.
template <bool Transpose, typename T>
inline void zmxp_write_planes(device T *dst, size_t off, size_t plane,
                               float vr, float vi, int mode) {
    dst[off] = zmxp_store_cast<T>(vr);
    dst[plane + off] = zmxp_store_cast<T>(vi);
    if (mode == 1) {
        dst[2u * plane + off] = zmxp_store_cast<T>(0.5f * (vr + vi));
    } else if (Transpose && mode == 2) {
        dst[2u * plane + off] = zmxp_store_cast<T>(0.5f * (vr + vi));
        dst[3u * plane + off] = zmxp_store_cast<T>(0.5f * (vr - vi));
    } else if (mode == 3) {
        dst[2u * plane + off] = zmxp_store_cast<T>(0.5f * (vr - vi));
    }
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
                zmxp_write_planes<true>(dst, off, plane, vr, vi, mode);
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
    zmxp_write_planes<false>(dst, off, plane, vr, vi, mode);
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


// A 3M product writes both planes together. Each 4M plane instead has
// one or two nonzero terms. Keep the coefficients in their original order.
enum class ZmxpResult { Single, Pair, Sum };

template <ZmxpResult Result, bool Full, MxpBeta Mode, typename CType, typename CT>
inline void zmxp_store_tile(
    thread const CT &first, thread const CT &second,
    device CType *C1, device CType *C2, constant ozaki_zmxp_gemm_params_t &p,
    int base_i, int base_j, int rows, float a1, float a2)
{
    #pragma unroll
    for (uint16_t e = 0; e < first.get_capacity(); ++e) {
        if (first.is_valid_element(e)) {
            auto idx = first.get_multidimensional_index(e);
            const int i = base_i + idx[0];
            const int j = base_j + idx[1];
            if (Full || (i < rows && j < p.N)) {
                const size_t pos = (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                if constexpr (Result == ZmxpResult::Sum && !Full) {
                    // A masked two-term sum starts with an FMA into +0 for
                    // beta = 0. Multiplication alone can change the sign of zero.
                    const float cur = p.beta_mode == 0 ? 0.0f : static_cast<float>(C1[pos]);
                    const float base = p.beta_mode == 0 ? 0.0f : (p.beta_mode == 1 ? cur : p.beta * cur);
                    C1[pos] = static_cast<CType>(fma(a2, second[e], fma(a1, first[e], base)));
                } else {
                    float value = mxp_update<Mode>(a1, first[e], C1, pos, p);
                    if constexpr (Result == ZmxpResult::Sum) value = fma(a2, second[e], value);
                    C1[pos] = static_cast<CType>(value);
                    if constexpr (Result == ZmxpResult::Pair) {
                        C2[pos] = static_cast<CType>(mxp_update<Mode>(a2, second[e], C2, pos, p));
                    }
                }
            }
        }
    }
}

template <ZmxpResult Result, typename CType, typename CT>
inline void zmxp_store_gemm(
    thread const CT &first, thread const CT &second,
    device CType *C1, device CType *C2, constant ozaki_zmxp_gemm_params_t &p,
    int base_i, int base_j, float a1, float a2)
{
    const int bmode = p.beta_mode;
    const bool full = base_i + ZMXP_GEMM_SN <= p.M && base_j + ZMXP_GEMM_SM <= p.N;
    if (full && bmode == 1) {
        zmxp_store_tile<Result, true, MxpBeta::Add>(
            first, second, C1, C2, p, base_i, base_j, p.M, a1, a2);
    } else if (full && bmode == 0) {
        zmxp_store_tile<Result, true, MxpBeta::Overwrite>(
            first, second, C1, C2, p, base_i, base_j, p.M, a1, a2);
    } else if constexpr (Result == ZmxpResult::Sum) {
        zmxp_store_tile<Result, false, MxpBeta::Dynamic>(
            first, second, C1, C2, p, base_i, base_j, p.M, a1, a2);
    } else if (bmode == 1) {
        zmxp_store_tile<Result, false, MxpBeta::Add>(
            first, second, C1, C2, p, base_i, base_j, p.M, a1, a2);
    } else if (bmode == 0) {
        zmxp_store_tile<Result, false, MxpBeta::Overwrite>(
            first, second, C1, C2, p, base_i, base_j, p.M, a1, a2);
    } else {
        zmxp_store_tile<Result, false, MxpBeta::Scale>(
            first, second, C1, C2, p, base_i, base_j, p.M, a1, a2);
    }
}

// With both coefficients zero the accumulator has a layout, but no values.
template <typename CType, typename CT>
inline void zmxp_scale_plane(thread const CT &layout, device CType *C,
                             constant ozaki_zmxp_gemm_params_t &p, int base_i, int base_j) {
    #pragma unroll
    for (uint16_t e = 0; e < layout.get_capacity(); ++e) {
        if (layout.is_valid_element(e)) {
            auto idx = layout.get_multidimensional_index(e);
            const int i = base_i + idx[0];
            const int j = base_j + idx[1];
            if (i < p.M && j < p.N) {
                const size_t pos = (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i);
                C[pos] = static_cast<CType>(p.beta_mode == 0 ? 0.0f : p.beta * static_cast<float>(C[pos]));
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
        zmxp_store_tile<ZmxpResult::Pair, true, MxpBeta::Add>(
            c_re, c_im, Cr, Ci, p, base_i, base_j, p.N, aR, aI);
    } else if (strict_lower && bmode == 1) {
        zmxp_store_tile<ZmxpResult::Pair, false, MxpBeta::Add>(
            c_re, c_im, Cr, Ci, p, base_i, base_j, p.N, aR, aI);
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

// Karatsuba 3M and imbalance-safe 4M. Each keeps two accumulators live.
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
    const uint2 tile = mxp_swizzle_tile_xy(tgid, tiles_x, tiles_y, p.swizzle_log2);

    const size_t a_plane = (size_t)p.a_plane_rows * (size_t)p.K_pad;
    const size_t b_plane = (size_t)p.b_plane_rows * (size_t)p.K_pad;
    const size_t a_off = (size_t)p.a_row_off * (size_t)p.K_pad;
    const size_t b_off = (size_t)p.b_row_off * (size_t)p.K_pad;

    auto Ar_t = mxp_panel<TensorT>(A_pack + a_off, p.K_pad, p.M_pad);
    auto Ai_t = mxp_panel<TensorT>(A_pack + a_plane + a_off, p.K_pad, p.M_pad);
    auto Ap_t = mxp_panel<TensorT>(A_pack + 2u * a_plane + a_off, p.K_pad, p.M_pad);

    auto Br_t = mxp_panel<TensorT>(B_pack + b_off, p.K_pad, p.N_pad);
    auto Bi_t = mxp_panel<TensorT>(B_pack + b_plane + b_off, p.K_pad, p.N_pad);
    auto Bx_t = mxp_panel<TensorT>(B_pack + (size_t)p.b_aux_plane * b_plane + b_off, p.K_pad, p.N_pad);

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

    mxp_clear(c1);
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
        zmxp_store_gemm<ZmxpResult::Pair, CType>(
            c1, c2, Cr, Ci, p, tx_off, ty_off, alpha_s, 4.0f * alpha_s);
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
        zmxp_store_gemm<ZmxpResult::Pair, CType>(
            c2, c1, Cr, Ci, p, tx_off, ty_off, alpha_s, 4.0f * alpha_s);
    }
}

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
    const uint2 tile = mxp_swizzle_tile_xy(tgid, tiles_x, tiles_y, p.swizzle_log2);

    const size_t a_plane = (size_t)p.a_plane_rows * (size_t)p.K_pad;
    const size_t b_plane = (size_t)p.b_plane_rows * (size_t)p.K_pad;
    const size_t a_off = (size_t)p.a_row_off * (size_t)p.K_pad;
    const size_t b_off = (size_t)p.b_row_off * (size_t)p.K_pad;

    auto Ar_t = mxp_panel<TensorT>(A_pack + a_off, p.K_pad, p.M_pad);
    auto Ai_t = mxp_panel<TensorT>(A_pack + a_plane + a_off, p.K_pad, p.M_pad);
    auto Br_t = mxp_panel<TensorT>(B_pack + b_off, p.K_pad, p.N_pad);
    auto Bi_t = mxp_panel<TensorT>(B_pack + b_plane + b_off, p.K_pad, p.N_pad);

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

    /* Real plane: Cr = beta*Cr + a_rr*(Ar*Br) + a_ii*(Ai*Bi) */
    const bool hrr = (a_rr != 0.0f);
    const bool hii = (a_ii != 0.0f);
    if (hrr && hii) {
        mxp_clear(c1);
        op_mul.run(sBr, sAr, c1);
        mxp_clear(c2);
        op_mul.run(sBi, sAi, c2);
        zmxp_store_gemm<ZmxpResult::Sum, CType>(
            c1, c2, Cr, nullptr, p, tx_off, ty_off, a_rr, a_ii);
    } else if (hrr) {
        mxp_clear(c1);
        op_mul.run(sBr, sAr, c1);
        zmxp_store_gemm<ZmxpResult::Single, CType>(
            c1, c1, Cr, nullptr, p, tx_off, ty_off, a_rr, 0.0f);
    } else if (hii) {
        mxp_clear(c1);
        op_mul.run(sBi, sAi, c1);
        zmxp_store_gemm<ZmxpResult::Single, CType>(
            c1, c1, Cr, nullptr, p, tx_off, ty_off, a_ii, 0.0f);
    } else if (bmode != 1) {
        zmxp_scale_plane(c1, Cr, p, tx_off, ty_off);
    }

    /* Imag plane: Ci = beta*Ci + a_ri*(Ar*Bi) + a_ir*(Ai*Br) */
    const bool hri = (a_ri != 0.0f);
    const bool hir = (a_ir != 0.0f);
    if (hri && hir) {
        mxp_clear(c1);
        op_mul.run(sBi, sAr, c1);
        mxp_clear(c2);
        op_mul.run(sBr, sAi, c2);
        zmxp_store_gemm<ZmxpResult::Sum, CType>(
            c1, c2, Ci, nullptr, p, tx_off, ty_off, a_ri, a_ir);
    } else if (hri) {
        mxp_clear(c1);
        op_mul.run(sBi, sAr, c1);
        zmxp_store_gemm<ZmxpResult::Single, CType>(
            c1, c1, Ci, nullptr, p, tx_off, ty_off, a_ri, 0.0f);
    } else if (hir) {
        mxp_clear(c1);
        op_mul.run(sBr, sAi, c1);
        zmxp_store_gemm<ZmxpResult::Single, CType>(
            c1, c1, Ci, nullptr, p, tx_off, ty_off, a_ir, 0.0f);
    } else if (bmode != 1) {
        zmxp_scale_plane(c1, Ci, p, tx_off, ty_off);
    }
}

// Rank updates only write the lower triangle. The imaginary diagonal is +0.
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

    const uint2 tile = mxp_rankk_tile<SM, SN>(tgid, p.N_pad, p.N_pad, p.swizzle_log2);
    const int base_i = (int)(tile.x * SN);
    const int base_j = (int)(tile.y * SM);
    if (base_i + SN <= base_j) return;

    const size_t l_plane = (size_t)p.a_plane_rows * (size_t)p.K_pad;
    const size_t l_off = (size_t)p.a_row_off * (size_t)p.K_pad;

    auto Lr_t = mxp_panel<TensorT>(L_pack + l_off, p.K_pad, p.N_pad);
    auto Li_t = mxp_panel<TensorT>(L_pack + l_plane + l_off, p.K_pad, p.N_pad);
    auto Lp_t = mxp_panel<TensorT>(L_pack + 2u * l_plane + l_off, p.K_pad, p.N_pad);
    auto Lm_t = mxp_panel<TensorT>(L_pack + 3u * l_plane + l_off, p.K_pad, p.N_pad);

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
    mxp_clear(c1);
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

// 4M real HERK update. Terms is fixed by the nonzero coefficients.
// Do not read an inactive accumulator, C for beta = 0, or the strict upper
// triangle. Keep the real diagonal at FP32 precision in resident mode.
template <int Terms, bool UseDiagF32, typename CType, typename CT>
inline void zmxp_store_herk_real(
    thread const CT &c1, thread const CT &c2, device CType *Cr, device float *diag_r,
    constant ozaki_zmxp_gemm_params_t &p, int base_i, int base_j,
    bool full_lower, float a1, float a2)
{
    const int bmode = p.beta_mode;
    if (Terms != 0 && full_lower && bmode == 1) {
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) {
            if (c1.is_valid_element(e)) {
                auto idx = c1.get_multidimensional_index(e);
                const size_t pos = (size_t)(p.c_col0 + base_j + idx[1]) * (size_t)p.c_ld +
                                   (size_t)(p.c_row0 + base_i + idx[0]);
                float value = fma(a1, c1[e], static_cast<float>(Cr[pos]));
                if constexpr (Terms == 2) value = fma(a2, c2[e], value);
                Cr[pos] = static_cast<CType>(value);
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
                    const int gi = p.c_row0 + i;
                    const size_t pos = (size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)gi;
                    const bool diagonal = UseDiagF32 && i == j;
                    float value = 0.0f;
                    if (bmode != 0) {
                        const float cur = diagonal ? diag_r[gi] : static_cast<float>(Cr[pos]);
                        value = bmode == 1 ? cur : p.beta * cur;
                    }
                    if constexpr (Terms >= 1) value = fma(a1, c1[e], value);
                    if constexpr (Terms == 2) value = fma(a2, c2[e], value);
                    if (diagonal) diag_r[gi] = value;
                    Cr[pos] = static_cast<CType>(value);
                }
            }
        }
    }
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

    const uint2 tile = mxp_rankk_tile<SM, SN>(tgid, p.N_pad, p.N_pad, p.swizzle_log2);
    const int base_i = (int)(tile.x * SN);
    const int base_j = (int)(tile.y * SM);
    if (base_i + SN <= base_j) return;

    const size_t l_plane = (size_t)p.a_plane_rows * (size_t)p.K_pad;
    const size_t l_off = (size_t)p.a_row_off * (size_t)p.K_pad;

    auto Lr_t = mxp_panel<TensorT>(L_pack + l_off, p.K_pad, p.N_pad);
    auto Li_t = mxp_panel<TensorT>(L_pack + l_plane + l_off, p.K_pad, p.N_pad);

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
        mxp_clear(c1);
        op_mul.run(sLr_y, sLr_x, c1);
        mxp_clear(c2);
        op_mul.run(sLi_y, sLi_x, c2);
        zmxp_store_herk_real<2, UseDiagF32>(
            c1, c2, Cr, diag_r, p, base_i, base_j, strict_lower && full_tile, a_rr, a_ii);
    } else if (hrr || hii) {
        const float a1 = hrr ? a_rr : a_ii;
        mxp_clear(c1);
        if (hrr) op_mul.run(sLr_y, sLr_x, c1);
        else     op_mul.run(sLi_y, sLi_x, c1);
        zmxp_store_herk_real<1, UseDiagF32>(
            c1, c2, Cr, diag_r, p, base_i, base_j, strict_lower && full_tile, a1, 0.0f);
    } else if (bmode != 1) {
        zmxp_store_herk_real<0, UseDiagF32>(
            c1, c2, Cr, diag_r, p, base_i, base_j, false, 0.0f, 0.0f);
    }

    /* Imag strict-lower part: Ci = beta*Ci + a_ir*(Li*Lr^T - Lr*Li^T), diag = 0.0f */
    if (a_ir != 0.0f) {
        mxp_clear(c1);
        op_mul.run(sLi_y, sLr_x, c1); /* c1 = Lr_x * Li_y^T */
        #pragma unroll
        for (uint16_t e = 0; e < c1.get_capacity(); ++e) { if (c1.is_valid_element(e)) c1[e] = -c1[e]; }
        op_mac.run(sLr_y, sLi_x, c1); /* c1 = Li_x * Lr_y^T - Lr_x * Li_y^T */

        if (strict_lower && full_tile && bmode == 1) {
            zmxp_store_tile<ZmxpResult::Single, true, MxpBeta::Add, CType>(
                c1, c1, Ci, nullptr, p, base_i, base_j, p.N, a_ir, 0.0f);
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
    if (mxp_scale_failed(sc)) return;
    if (sc->max_r_bits == 0u && sc->max_i_bits == 0u) return;

    if (sc->use_3m != 0u) {
        float a_s = p.alpha_rr;
        if (p.use_dyn_scale != 0) {
            const int sh = (p.dyn_is_self != 0) ? (2 * sc->shift_r_exp) : sc->shift_r_exp;
            a_s = p.alpha_rr * ldexp(1.0f, sh);
        }
        if (!isfinite(a_s)) {
            mxp_fail_scale(sc);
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
            mxp_fail_scale(sc);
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
    if (da && (mxp_scale_failed(sc_a) || sc_a->use_3m == 0u || (sc_a->max_r_bits == 0u && sc_a->max_i_bits == 0u))) return;
    if (db && (mxp_scale_failed(sc_b) || sc_b->use_3m == 0u || (sc_b->max_r_bits == 0u && sc_b->max_i_bits == 0u))) return;
    int sh = 0;
    if (da) sh += sc_a->shift_r_exp;
    if (db) sh += sc_b->shift_r_exp;
    const float a_s = (sh != 0) ? (p.alpha_rr * ldexp(1.0f, sh)) : p.alpha_rr;
    if (!isfinite(a_s)) {
        if (da) mxp_fail_scale(sc_a);
        else if (db) mxp_fail_scale(sc_b);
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
    if (da && mxp_scale_failed(sc_a)) return;
    if (db && mxp_scale_failed(sc_b)) return;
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
        if (da) mxp_fail_scale(sc_a);
        else if (db) mxp_fail_scale(sc_b);
        return;
    }
    zmxp_gemm_4m_impl<TensorT, PtrT, CType>(A_pack, B_pack, Cr, Ci, p, arr, aii, ari, air, tgid);
}

// The adaptive FP32-output kernel may choose either product. Resident
// kernels instantiate only their own method to keep the two PSOs separate.
template <bool Three, bool UseDiagF32, typename TensorT, typename PtrT, typename CType>
inline void zmxp_cherk_scaled(
    device PtrT *L_pack, device CType *Cr, device CType *Ci, device float *diag_r,
    constant ozaki_zmxp_gemm_params_t &p, device ozaki_zmxp_gpu_scale_t *sc, uint2 tgid)
{
    if constexpr (Three) {
        const float a_s = (p.use_dyn_scale != 0)
            ? (p.alpha_rr * ldexp(1.0f, 2 * sc->shift_r_exp))
            : p.alpha_rr;
        if (!isfinite(a_s)) {
            mxp_fail_scale(sc);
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
            mxp_fail_scale(sc);
            return;
        }
        zmxp_cherk_lower_4m_impl<TensorT, PtrT, CType, UseDiagF32>(L_pack, Cr, Ci, diag_r, p, arr, aii, air, tgid);
    }
}

template <typename TensorT, typename PtrT = TensorT>
inline void zmxp_cherk_lower_dyn_impl(
    device PtrT *L_pack, device float *Cr, device float *Ci,
    constant ozaki_zmxp_gemm_params_t &p, device ozaki_zmxp_gpu_scale_t *sc, uint2 tgid)
{
    if (mxp_scale_failed(sc) || (sc->max_r_bits == 0u && sc->max_i_bits == 0u)) return;
    if (sc->use_3m != 0u) {
        zmxp_cherk_scaled<true, false, TensorT>(L_pack, Cr, Ci, Cr, p, sc, tgid);
    } else {
        zmxp_cherk_scaled<false, false, TensorT>(L_pack, Cr, Ci, Cr, p, sc, tgid);
    }
}

template <bool Three, typename T>
inline void zmxp_cherk_resident(
    device T *L_pack, device T *Cr, device T *Ci, device float *diag_r,
    constant ozaki_zmxp_gemm_params_t &p, device ozaki_zmxp_gpu_scale_t *sc, uint2 tgid)
{
    if (mxp_scale_failed(sc) || (sc->use_3m != 0u) != Three) return;
    if (sc->max_r_bits == 0u && sc->max_i_bits == 0u) return;
    zmxp_cherk_scaled<Three, true, T>(L_pack, Cr, Ci, diag_r, p, sc, tgid);
}

// One entry point per invocation. The storage types come from the buffer
// signatures. Only MPP needs a distinct tensor element type for FP8.
#define ZMXP_EXPORT_PANEL_REDUCE(NAME, T)                                               \
kernel void NAME(                                                                       \
    device const T *src_r [[buffer(0)]],                                                \
    device const T *src_i [[buffer(1)]],                                                \
    device atomic_uint *scale_raw [[buffer(2)]],                                        \
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],                                 \
    uint tgid [[threadgroup_position_in_grid]],                                         \
    uint tid [[thread_position_in_threadgroup]],                                        \
    uint tg_size [[threads_per_threadgroup]],                                           \
    uint num_tgs [[threadgroups_per_grid]])                                             \
{                                                                                       \
    threadgroup uint sh_mr[256];                                                        \
    threadgroup uint sh_mi[256];                                                        \
    threadgroup uint sh_bad[256];                                                       \
    zmxp_panel_reduce_max_planar_impl<T>(                                               \
        src_r, src_i, scale_raw, p, sh_mr, sh_mi, sh_bad, tgid, tid, tg_size, num_tgs); \
}

#define ZMXP_EXPORT_PACK_TRANS(NAME, SRC_T, DST_T)                                      \
kernel void NAME(                                                                       \
    device const SRC_T *src_r [[buffer(0)]],                                            \
    device const SRC_T *src_i [[buffer(1)]],                                            \
    device DST_T *dst [[buffer(2)]],                                                    \
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],                                 \
    uint2 tgid [[threadgroup_position_in_grid]],                                        \
    uint2 tid [[thread_position_in_threadgroup]])                                       \
{                                                                                       \
    threadgroup float sh_r[32][33];                                                     \
    threadgroup float sh_i[32][33];                                                     \
    zmxp_pack_col_trans_impl<DST_T, SRC_T>(                                             \
        src_r, src_i, dst, p, p.scale_r, p.scale_i, p.mode, sh_r, sh_i, tgid, tid);     \
}

#define ZMXP_EXPORT_PACK_TRANS_DYN(NAME, SRC_T, DST_T, SCALE_R, SCALE_I)                \
kernel void NAME(                                                                       \
    device const SRC_T *src_r [[buffer(0)]],                                            \
    device const SRC_T *src_i [[buffer(1)]],                                            \
    device DST_T *dst [[buffer(2)]],                                                    \
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],                                 \
    device const ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],                              \
    uint2 tgid [[threadgroup_position_in_grid]],                                        \
    uint2 tid [[thread_position_in_threadgroup]])                                       \
{                                                                                       \
    if (mxp_scale_failed(sc)) return;                                                   \
    threadgroup float sh_r[32][33];                                                     \
    threadgroup float sh_i[32][33];                                                     \
    const int mode = (sc->use_3m != 0u) ? p.mode : 0;                                   \
    zmxp_pack_col_trans_impl<DST_T, SRC_T>(                                             \
        src_r, src_i, dst, p, SCALE_R, SCALE_I, mode, sh_r, sh_i, tgid, tid);           \
}

#define ZMXP_EXPORT_PACK_COPY(NAME, SRC_T, DST_T)                                       \
kernel void NAME(                                                                       \
    device const SRC_T *src_r [[buffer(0)]],                                            \
    device const SRC_T *src_i [[buffer(1)]],                                            \
    device DST_T *dst [[buffer(2)]],                                                    \
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],                                 \
    uint2 gid [[thread_position_in_grid]])                                              \
{                                                                                       \
    zmxp_pack_col_copy_impl<DST_T, SRC_T>(                                              \
        src_r, src_i, dst, p, p.scale_r, p.scale_i, p.mode, gid);                       \
}

#define ZMXP_EXPORT_PACK_COPY_DYN(NAME, SRC_T, DST_T, SCALE_R, SCALE_I)                 \
kernel void NAME(                                                                       \
    device const SRC_T *src_r [[buffer(0)]],                                            \
    device const SRC_T *src_i [[buffer(1)]],                                            \
    device DST_T *dst [[buffer(2)]],                                                    \
    constant ozaki_zmxp_pack_params_t &p [[buffer(3)]],                                 \
    device const ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],                              \
    uint2 gid [[thread_position_in_grid]])                                              \
{                                                                                       \
    if (mxp_scale_failed(sc)) return;                                                   \
    const int mode = (sc->use_3m != 0u) ? p.mode : 0;                                   \
    zmxp_pack_col_copy_impl<DST_T, SRC_T>(src_r, src_i, dst, p, SCALE_R, SCALE_I, mode, gid); \
}

#define ZMXP_EXPORT_LASWP_RESIDENT(NAME, T)                                             \
kernel void NAME(                                                                       \
    device T *Cr [[buffer(0)]],                                                         \
    device T *Ci [[buffer(1)]],                                                         \
    device const uint32_t *offsets [[buffer(2)]],                                       \
    device const uint32_t *rows [[buffer(3)]],                                          \
    constant ozaki_zmxp_laswp_params_t &p [[buffer(4)]],                                \
    device float *diag_r [[buffer(5)]],                                                 \
    device float *diag_i [[buffer(6)]],                                                 \
    uint tgid [[threadgroup_position_in_grid]],                                         \
    uint sg_id [[simdgroup_index_in_threadgroup]],                                      \
    uint sg_count [[simdgroups_per_threadgroup]],                                       \
    uint lane [[thread_index_in_simdgroup]],                                            \
    uint sg_size [[threads_per_simdgroup]])                                             \
{                                                                                       \
    mxp_laswp_col<true, true, T>(                                                       \
        Cr, Ci, offsets, rows, p, diag_r, diag_i, tgid, sg_id, sg_count, lane, sg_size); \
}

#define ZMXP_EXPORT_GEMM_3M(NAME, PACK_T, C_T, TENSOR_T)                                \
kernel void NAME(                                                                       \
    device PACK_T *A_pack [[buffer(0)]],                                                \
    device PACK_T *B_pack [[buffer(1)]],                                                \
    device C_T *Cr [[buffer(2)]],                                                       \
    device C_T *Ci [[buffer(3)]],                                                       \
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],                                 \
    uint2 tgid [[threadgroup_position_in_grid]])                                        \
{                                                                                       \
    zmxp_gemm_3m_impl<TENSOR_T>(A_pack, B_pack, Cr, Ci, p, p.alpha_rr, tgid);           \
}

#define ZMXP_EXPORT_GEMM_4M(NAME, PACK_T, C_T, TENSOR_T)                                \
kernel void NAME(                                                                       \
    device PACK_T *A_pack [[buffer(0)]],                                                \
    device PACK_T *B_pack [[buffer(1)]],                                                \
    device C_T *Cr [[buffer(2)]],                                                       \
    device C_T *Ci [[buffer(3)]],                                                       \
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],                                 \
    uint2 tgid [[threadgroup_position_in_grid]])                                        \
{                                                                                       \
    zmxp_gemm_4m_impl<TENSOR_T>(                                                        \
        A_pack, B_pack, Cr, Ci, p, p.alpha_rr, p.alpha_ii, p.alpha_ri, p.alpha_ir, tgid); \
}

#define ZMXP_EXPORT_GEMM_DYN(NAME, PACK_T, C_T, TENSOR_T)                               \
kernel void NAME(                                                                       \
    device PACK_T *A_pack [[buffer(0)]],                                                \
    device PACK_T *B_pack [[buffer(1)]],                                                \
    device C_T *Cr [[buffer(2)]],                                                       \
    device C_T *Ci [[buffer(3)]],                                                       \
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],                                 \
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(5)]],                                    \
    uint2 tgid [[threadgroup_position_in_grid]])                                        \
{                                                                                       \
    zmxp_gemm_dyn_impl<TENSOR_T>(A_pack, B_pack, Cr, Ci, p, sc, tgid);                  \
}

#define ZMXP_EXPORT_GEMM_RESIDENT_COND2(NAME, T, IMPL)                                  \
kernel void NAME(                                                                       \
    device T *A_pack [[buffer(0)]],                                                     \
    device T *B_pack [[buffer(1)]],                                                     \
    device T *Cr [[buffer(2)]],                                                         \
    device T *Ci [[buffer(3)]],                                                         \
    constant ozaki_zmxp_gemm_params_t &p [[buffer(4)]],                                 \
    device ozaki_zmxp_gpu_scale_t *sc_a [[buffer(5)]],                                  \
    device ozaki_zmxp_gpu_scale_t *sc_b [[buffer(6)]],                                  \
    uint2 tgid [[threadgroup_position_in_grid]])                                        \
{                                                                                       \
    IMPL<T, T, T>(A_pack, B_pack, Cr, Ci, p, sc_a, sc_b, tgid);                         \
}

#define ZMXP_EXPORT_CHERK_3M(NAME, PACK_T, TENSOR_T)                                    \
kernel void NAME(                                                                       \
    device PACK_T *L_pack [[buffer(0)]],                                                \
    device float *Cr [[buffer(1)]],                                                     \
    device float *Ci [[buffer(2)]],                                                     \
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],                                 \
    uint2 tgid [[threadgroup_position_in_grid]])                                        \
{                                                                                       \
    zmxp_cherk_lower_3m_impl<TENSOR_T>(L_pack, Cr, Ci, Cr, p, p.alpha_rr, tgid);        \
}

#define ZMXP_EXPORT_CHERK_4M(NAME, PACK_T, TENSOR_T)                                    \
kernel void NAME(                                                                       \
    device PACK_T *L_pack [[buffer(0)]],                                                \
    device float *Cr [[buffer(1)]],                                                     \
    device float *Ci [[buffer(2)]],                                                     \
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],                                 \
    uint2 tgid [[threadgroup_position_in_grid]])                                        \
{                                                                                       \
    zmxp_cherk_lower_4m_impl<TENSOR_T>(                                                 \
        L_pack, Cr, Ci, Cr, p, p.alpha_rr, p.alpha_ii, p.alpha_ir, tgid);               \
}

#define ZMXP_EXPORT_CHERK_DYN(NAME, PACK_T, TENSOR_T)                                   \
kernel void NAME(                                                                       \
    device PACK_T *L_pack [[buffer(0)]],                                                \
    device float *Cr [[buffer(1)]],                                                     \
    device float *Ci [[buffer(2)]],                                                     \
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],                                 \
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],                                    \
    uint2 tgid [[threadgroup_position_in_grid]])                                        \
{                                                                                       \
    zmxp_cherk_lower_dyn_impl<TENSOR_T>(L_pack, Cr, Ci, p, sc, tgid);                   \
}

#define ZMXP_EXPORT_CHERK_RESIDENT_3M(NAME, T)                                          \
kernel void NAME(                                                                       \
    device T *L_pack [[buffer(0)]],                                                     \
    device T *Cr [[buffer(1)]],                                                         \
    device T *Ci [[buffer(2)]],                                                         \
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],                                 \
    device float *diag_r [[buffer(4)]],                                                 \
    uint2 tgid [[threadgroup_position_in_grid]])                                        \
{                                                                                       \
    zmxp_cherk_lower_3m_impl<T, T, T, true>(L_pack, Cr, Ci, diag_r, p, p.alpha_rr, tgid); \
}

#define ZMXP_EXPORT_CHERK_RESIDENT_4M(NAME, T)                                          \
kernel void NAME(                                                                       \
    device T *L_pack [[buffer(0)]],                                                     \
    device T *Cr [[buffer(1)]],                                                         \
    device T *Ci [[buffer(2)]],                                                         \
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],                                 \
    device float *diag_r [[buffer(4)]],                                                 \
    uint2 tgid [[threadgroup_position_in_grid]])                                        \
{                                                                                       \
    zmxp_cherk_lower_4m_impl<T, T, T, true>(                                            \
        L_pack, Cr, Ci, diag_r, p, p.alpha_rr, p.alpha_ii, p.alpha_ir, tgid);           \
}

#define ZMXP_EXPORT_CHERK_RESIDENT_DYN(NAME, T, THREE)                                  \
kernel void NAME(                                                                       \
    device T *L_pack [[buffer(0)]],                                                     \
    device T *Cr [[buffer(1)]],                                                         \
    device T *Ci [[buffer(2)]],                                                         \
    constant ozaki_zmxp_gemm_params_t &p [[buffer(3)]],                                 \
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(4)]],                                    \
    device float *diag_r [[buffer(5)]],                                                 \
    uint2 tgid [[threadgroup_position_in_grid]])                                        \
{                                                                                       \
    zmxp_cherk_resident<THREE, T>(L_pack, Cr, Ci, diag_r, p, sc, tgid);                 \
}

#if !ZMXP_ENABLE_BF16 && !ZMXP_ENABLE_FP8

/* Single-pass planar (Ar, Ai) max_abs + finiteness reduction before dynamic scaling.
 * Scans ColMajor rectangle [rows x cols] at (src_row0, src_col0), stride src_ld. */
ZMXP_EXPORT_PANEL_REDUCE(zmxp_panel_reduce_max_planar_f32, float)
ZMXP_EXPORT_PANEL_REDUCE(zmxp_panel_reduce_max_planar_r16_f16, half)

kernel void zmxp_panel_finalize_scale_planar_f32(
    device ozaki_zmxp_gpu_scale_t *sc [[buffer(0)]],
    constant ozaki_zmxp_finalize_params_t &fp [[buffer(1)]])
{
    const uint mr = sc->max_r_bits;
    const uint mi = sc->max_i_bits;
    if (mxp_scale_failed(sc) || (mr == 0u && mi == 0u)) {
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
ZMXP_EXPORT_PACK_TRANS(zmxp_pack_col_trans_f32, float, float)
ZMXP_EXPORT_PACK_TRANS_DYN(zmxp_pack_col_trans_dyn_f32, float, float, 1.0f, 1.0f)
ZMXP_EXPORT_PACK_COPY(zmxp_pack_col_copy_f32, float, float)
ZMXP_EXPORT_PACK_COPY_DYN(zmxp_pack_col_copy_dyn_f32, float, float, 1.0f, 1.0f)

ZMXP_EXPORT_PACK_TRANS(zmxp_pack_col_trans_f16, float, half)
ZMXP_EXPORT_PACK_TRANS_DYN(zmxp_pack_col_trans_dyn_f16,
    float, half, sc->scale_r_down, sc->scale_i_down)
ZMXP_EXPORT_PACK_COPY(zmxp_pack_col_copy_f16, float, half)
ZMXP_EXPORT_PACK_COPY_DYN(zmxp_pack_col_copy_dyn_f16,
    float, half, sc->scale_r_down, sc->scale_i_down)

ZMXP_EXPORT_PACK_TRANS(zmxp_pack_col_trans_r16_f16, half, half)
ZMXP_EXPORT_PACK_TRANS_DYN(zmxp_pack_col_trans_dyn_r16_f16,
    half, half, sc->scale_r_down, sc->scale_i_down)
ZMXP_EXPORT_PACK_COPY(zmxp_pack_col_copy_r16_f16, half, half)
ZMXP_EXPORT_PACK_COPY_DYN(zmxp_pack_col_copy_dyn_r16_f16,
    half, half, sc->scale_r_down, sc->scale_i_down)

ZMXP_EXPORT_LASWP_RESIDENT(zmxp_laswp_col_r16_f16, half)

/* ---- GEMM and CHERK kernels ---- */
ZMXP_EXPORT_GEMM_3M(zmxp_gemm_3m_f32, float, float, float)
ZMXP_EXPORT_GEMM_4M(zmxp_gemm_4m_f32, float, float, float)
ZMXP_EXPORT_GEMM_DYN(zmxp_gemm_dyn_f32, float, float, float)
ZMXP_EXPORT_CHERK_3M(zmxp_cherk_3m_f32, float, float)
ZMXP_EXPORT_CHERK_4M(zmxp_cherk_4m_f32, float, float)
ZMXP_EXPORT_CHERK_DYN(zmxp_cherk_dyn_f32, float, float)

ZMXP_EXPORT_GEMM_3M(zmxp_gemm_3m_f16, half, float, half)
ZMXP_EXPORT_GEMM_4M(zmxp_gemm_4m_f16, half, float, half)
ZMXP_EXPORT_GEMM_DYN(zmxp_gemm_dyn_f16, half, float, half)
ZMXP_EXPORT_CHERK_3M(zmxp_cherk_3m_f16, half, half)
ZMXP_EXPORT_CHERK_4M(zmxp_cherk_4m_f16, half, half)
ZMXP_EXPORT_CHERK_DYN(zmxp_cherk_dyn_f16, half, half)

/* ---- 2-Byte Resident FP16 GEMM & CHERK (0 B TGEM + Split Lean Cond2!) ---- */
ZMXP_EXPORT_GEMM_3M(zmxp_gemm_3m_r16_f16, half, half, half)
ZMXP_EXPORT_GEMM_4M(zmxp_gemm_4m_r16_f16, half, half, half)
ZMXP_EXPORT_GEMM_RESIDENT_COND2(zmxp_gemm_3m_cond2_r16_f16, half, zmxp_gemm_3m_cond2_impl)
ZMXP_EXPORT_GEMM_RESIDENT_COND2(zmxp_gemm_4m_cond2_r16_f16, half, zmxp_gemm_4m_cond2_impl)
ZMXP_EXPORT_CHERK_RESIDENT_3M(zmxp_cherk_3m_r16_f16, half)
ZMXP_EXPORT_CHERK_RESIDENT_4M(zmxp_cherk_4m_r16_f16, half)
ZMXP_EXPORT_CHERK_RESIDENT_DYN(zmxp_cherk_3m_cond_r16_f16, half, true)
ZMXP_EXPORT_CHERK_RESIDENT_DYN(zmxp_cherk_4m_cond_r16_f16, half, false)

#elif ZMXP_ENABLE_BF16

/* Compiled lazily in a separate Metal library so devices without bfloat
 * matmul2d support never break FP32/FP16 compilation. */

ZMXP_EXPORT_PANEL_REDUCE(zmxp_panel_reduce_max_planar_r16_bf16, bfloat)

ZMXP_EXPORT_PACK_TRANS(zmxp_pack_col_trans_bf16, float, bfloat)
ZMXP_EXPORT_PACK_TRANS_DYN(zmxp_pack_col_trans_dyn_bf16,
    float, bfloat, sc->scale_r_down, sc->scale_i_down)
ZMXP_EXPORT_PACK_COPY(zmxp_pack_col_copy_bf16, float, bfloat)
ZMXP_EXPORT_PACK_COPY_DYN(zmxp_pack_col_copy_dyn_bf16,
    float, bfloat, sc->scale_r_down, sc->scale_i_down)

ZMXP_EXPORT_PACK_TRANS(zmxp_pack_col_trans_r16_bf16, bfloat, bfloat)
ZMXP_EXPORT_PACK_TRANS_DYN(zmxp_pack_col_trans_dyn_r16_bf16,
    bfloat, bfloat, sc->scale_r_down, sc->scale_i_down)
ZMXP_EXPORT_PACK_COPY(zmxp_pack_col_copy_r16_bf16, bfloat, bfloat)
ZMXP_EXPORT_PACK_COPY_DYN(zmxp_pack_col_copy_dyn_r16_bf16,
    bfloat, bfloat, sc->scale_r_down, sc->scale_i_down)

ZMXP_EXPORT_LASWP_RESIDENT(zmxp_laswp_col_r16_bf16, bfloat)

ZMXP_EXPORT_GEMM_3M(zmxp_gemm_3m_bf16, bfloat, float, bfloat)
ZMXP_EXPORT_GEMM_4M(zmxp_gemm_4m_bf16, bfloat, float, bfloat)
ZMXP_EXPORT_GEMM_DYN(zmxp_gemm_dyn_bf16, bfloat, float, bfloat)
ZMXP_EXPORT_CHERK_3M(zmxp_cherk_3m_bf16, bfloat, bfloat)
ZMXP_EXPORT_CHERK_4M(zmxp_cherk_4m_bf16, bfloat, bfloat)
ZMXP_EXPORT_CHERK_DYN(zmxp_cherk_dyn_bf16, bfloat, bfloat)

/* ---- 2-Byte Resident BF16 GEMM & CHERK (0 B TGEM + Split Lean Cond2!) ---- */
ZMXP_EXPORT_GEMM_3M(zmxp_gemm_3m_r16_bf16, bfloat, bfloat, bfloat)
ZMXP_EXPORT_GEMM_4M(zmxp_gemm_4m_r16_bf16, bfloat, bfloat, bfloat)
ZMXP_EXPORT_GEMM_RESIDENT_COND2(zmxp_gemm_3m_cond2_r16_bf16, bfloat, zmxp_gemm_3m_cond2_impl)
ZMXP_EXPORT_GEMM_RESIDENT_COND2(zmxp_gemm_4m_cond2_r16_bf16, bfloat, zmxp_gemm_4m_cond2_impl)
ZMXP_EXPORT_CHERK_RESIDENT_3M(zmxp_cherk_3m_r16_bf16, bfloat)
ZMXP_EXPORT_CHERK_RESIDENT_4M(zmxp_cherk_4m_r16_bf16, bfloat)
ZMXP_EXPORT_CHERK_RESIDENT_DYN(zmxp_cherk_3m_cond_r16_bf16, bfloat, true)
ZMXP_EXPORT_CHERK_RESIDENT_DYN(zmxp_cherk_4m_cond_r16_bf16, bfloat, false)

#elif ZMXP_ENABLE_FP8

/* Compiled lazily in a separate Metal 4.1 library for opt-in FP8 E4M3
 * (future-ready for M6/M7 Neural Accelerators; zero cost on M2/M5 AUTO). */
#if defined(__HAVE_METAL_FP8_E4M3_FORMAT_TYPE__)

ZMXP_EXPORT_PACK_TRANS(zmxp_pack_col_trans_fp8, float, uchar)
ZMXP_EXPORT_PACK_TRANS_DYN(zmxp_pack_col_trans_dyn_fp8,
    float, uchar, sc->scale_r_down, sc->scale_i_down)
ZMXP_EXPORT_PACK_COPY(zmxp_pack_col_copy_fp8, float, uchar)
ZMXP_EXPORT_PACK_COPY_DYN(zmxp_pack_col_copy_dyn_fp8,
    float, uchar, sc->scale_r_down, sc->scale_i_down)

ZMXP_EXPORT_GEMM_3M(zmxp_gemm_3m_fp8, uchar, float, metal::metal_fp8_e4m3_format)
ZMXP_EXPORT_GEMM_4M(zmxp_gemm_4m_fp8, uchar, float, metal::metal_fp8_e4m3_format)
ZMXP_EXPORT_GEMM_DYN(zmxp_gemm_dyn_fp8, uchar, float, metal::metal_fp8_e4m3_format)
ZMXP_EXPORT_CHERK_3M(zmxp_cherk_3m_fp8, uchar, metal::metal_fp8_e4m3_format)
ZMXP_EXPORT_CHERK_4M(zmxp_cherk_4m_fp8, uchar, metal::metal_fp8_e4m3_format)
ZMXP_EXPORT_CHERK_DYN(zmxp_cherk_dyn_fp8, uchar, metal::metal_fp8_e4m3_format)

#endif /* __HAVE_METAL_FP8_E4M3_FORMAT_TYPE__ */
#endif
