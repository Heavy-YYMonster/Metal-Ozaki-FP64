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
 * Trailing GEMM using FP16, BF16, FP32 or opt-in FP8 E4M3,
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
 *   - Panel updates use GPU column-owned LASWP (mxp_laswp_col_*), dynamic 2-scale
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
    atomic_uint bad_flag;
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

static_assert(sizeof(ozaki_mxp_pack_params_t) == 32, "ozaki_mxp_pack_params_t size mismatch");
static_assert(sizeof(ozaki_mxp_gemm_params_t) == 64, "ozaki_mxp_gemm_params_t size mismatch");
static_assert(sizeof(ozaki_mxp_gpu_scale_t) == 16, "ozaki_mxp_gpu_scale_t size mismatch");
static_assert(sizeof(ozaki_mxp_laswp_params_t) == 24, "ozaki_mxp_laswp_params_t size mismatch");

#include "ozaki_mxp_tiles.metal.h"

// E4M3 has byte storage and a distinct tensor element type. No FP8 name
// may reach the base or BF16 library on an older Metal runtime.
template <typename T>
struct MxpInput {
    using Element = T;
    enum { quads = false };
};

#if MXP_ENABLE_FP8 && defined(__HAVE_METAL_FP8_E4M3_FORMAT_TYPE__) && defined(__HAVE_PACKED_NUMERIC_TYPE_PACK_UNPACK__)
template <>
struct MxpInput<uchar> {
    using Element = metal_fp8_e4m3_format;
    enum { quads = true };
};
#endif

// Each 32 x 8 threadgroup stages 32 x 32 elements. Keep resident data
// in its original precision. Only scaled panels use FP32 scratch.
template <bool Scale, typename Src>
inline void mxp_stage_transpose(
    device const Src *src, constant ozaki_mxp_pack_params_t &p, float scale_val,
    threadgroup Src (&sh)[32][33], int r_base, int c_base, int tx, int ty)
{
    const int r_in = r_base + tx;
    for (int u = 0; u < 4; ++u) {
        const int lc = ty + u * 8;
        const int c_in = c_base + lc;
        Src v = static_cast<Src>(0.0f);
        if (r_in < p.rows && c_in < p.cols) {
            const size_t src_idx =
                (size_t)(p.src_col0 + c_in) * (size_t)p.src_ld + (size_t)(p.src_row0 + r_in);
            v = src[src_idx];
            if constexpr (Scale) v *= scale_val;
        }
        sh[tx][lc] = v;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename TDst, bool Scale, typename Src>
inline void mxp_pack_col_trans_impl(
    device const Src *src,
    device TDst *dst,
    constant ozaki_mxp_pack_params_t &p,
    float scale_val,
    threadgroup Src (&sh)[32][33],
    uint2 tgid,
    uint2 tid)
{
    const int r_base = (int)(tgid.x * 32u);
    const int c_base = (int)(tgid.y * 32u);
    const int tx = (int)tid.x;
    const int ty = (int)tid.y;

    mxp_stage_transpose<Scale>(src, p, scale_val, sh, r_base, c_base, tx, ty);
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

template <typename TDst, bool Scale, typename Src>
inline void mxp_pack_col_copy_impl(
    device const Src *src,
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
    Src v = static_cast<Src>(0.0f);
    if (j < p.rows && p_idx < p.cols) {
        const size_t src_idx =
            (size_t)(p.src_col0 + j) * (size_t)p.src_ld + (size_t)(p.src_row0 + p_idx);
        v = src[src_idx];
        if constexpr (Scale) v *= scale_val;
    }
    dst[(size_t)j * (size_t)p.cols_pad + (size_t)p_idx] = static_cast<TDst>(v);
}

enum class MxpResident { None, Half, BFloat };

template <MxpResident Storage>
inline void mxp_check_store(float value, thread uint &bad) {
    if constexpr (Storage == MxpResident::Half) {
        bad |= (uint)(!(fabs(value) <= 65000.0f));
    } else if constexpr (Storage == MxpResident::BFloat) {
        bad |= (uint)(!isfinite(value));
    }
}

// Full tiles need no mask. RankEdge is already below the diagonal.
// Only Lower can touch the SYRK diagonal. Its upper triangle is never read.
enum class MxpRegion { Full, GemmEdge, RankEdge, Lower };

template <MxpRegion Region, MxpBeta Mode, MxpResident Storage, typename TC, typename CT>
inline void mxp_store_real(
    thread const CT &acc, device TC *C, constant ozaki_mxp_gemm_params_t &p,
    int base_i, int base_j, float alpha, device float *diag, thread uint &bad)
{
    constexpr bool full = Region == MxpRegion::Full;
    constexpr bool lower = Region == MxpRegion::Lower;
    constexpr bool gemm = Region == MxpRegion::GemmEdge;
    constexpr bool overlay = Storage != MxpResident::None &&
        (lower || (gemm && Mode == MxpBeta::Add));
    #pragma unroll
    for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
        if (acc.is_valid_element(e)) {
            auto idx = acc.get_multidimensional_index(e);
            const int i = base_i + idx[0];
            const int j = base_j + idx[1];
            if (full || ((!lower || i >= j) && i < (gemm ? p.M : p.N) && j < p.N)) {
                const int gi = p.c_row0 + i;
                const int gj = p.c_col0 + j;
                const size_t pos = (size_t)gj * (size_t)p.c_ld + (size_t)gi;
                float value;
                if (overlay && (gemm ? gi == gj : (i == j && p.beta_mode == 1))) {
                    value = fma(alpha, acc[e], diag[gi]);
                    diag[gi] = value;
                } else {
                    value = mxp_update<Mode>(alpha, acc[e], C, pos, p);
                }
                mxp_check_store<Storage>(value, bad);
                C[pos] = static_cast<TC>(value);
            }
        }
    }
}

// Fused U12 = W * A12. The same rounded value goes to C and to the
// row-major panel. Only the latter receives explicit padding.
template <bool Full, MxpResident Storage, typename TC, typename CT>
inline void mxp_store_dual(
    thread const CT &acc, device TC *C, device TC *U_pack,
    constant ozaki_mxp_gemm_params_t &p, int base_i, int base_j, float alpha,
    thread uint &bad)
{
    const int u_stride = p.pad1;
    #pragma unroll
    for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
        if (acc.is_valid_element(e)) {
            auto idx = acc.get_multidimensional_index(e);
            const int i = base_i + idx[0];
            const int j = base_j + idx[1];
            if (Full || (i < p.M && j < p.N)) {
                const float v = alpha * acc[e];
                mxp_check_store<Storage>(v, bad);
                const TC cv = static_cast<TC>(v);
                C[(size_t)(p.c_col0 + j) * (size_t)p.c_ld + (size_t)(p.c_row0 + i)] = cv;
                if (Full || i < u_stride) U_pack[(size_t)j * (size_t)u_stride + (size_t)i] = cv;
            } else if (i < u_stride && j < p.N_pad) {
                U_pack[(size_t)j * (size_t)u_stride + (size_t)i] = static_cast<TC>(0.0f);
            }
        }
    }
}

template <typename TA, typename TC, MxpResident Storage, bool Dual = false>
inline void mxp_gemm_impl(
    device TA *A_pack,
    device TA *B_pack,
    device TC *C_ptr,
    constant ozaki_mxp_gemm_params_t &p,
    float alpha,
    device atomic_uint *bad_flag,
    device TC *U_pack,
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

    using Input = typename MxpInput<TA>::Element;
    auto B_ten = mxp_panel<Input>(B_sub, p.K_pad, p.N_pad);
    auto A_ten = mxp_panel<Input>(A_sub, p.K_pad, p.M_pad);

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<MXP_TILE_NSG>> op;

    auto mLhs = B_ten.slice(0, (int)(tile.y * SM));
    auto mRhs = A_ten.slice(0, (int)(tile.x * SN));
    auto cT = op.get_destination_cooperative_tensor<decltype(mLhs), decltype(mRhs), float>();
    mxp_clear(cT);
    op.run(mLhs, mRhs, cT);

    const int base_i = (int)(tile.x * SN);
    const int base_j = (int)(tile.y * SM);
    const int bmode = p.beta_mode;
    const bool full_tile = (base_i + SN <= p.M) && (base_j + SM <= p.N);
    const int g_i0 = p.c_row0 + base_i;
    const int g_j0 = p.c_col0 + base_j;
    const bool diag_tile = Storage != MxpResident::None && bmode == 1 &&
                           g_i0 < g_j0 + SM && g_j0 < g_i0 + SN;
    uint bad = 0u;

    if constexpr (Dual) {
        if (full_tile) {
            mxp_store_dual<true, Storage>(cT, C_ptr, U_pack, p, base_i, base_j, alpha, bad);
        } else {
            mxp_store_dual<false, Storage>(cT, C_ptr, U_pack, p, base_i, base_j, alpha, bad);
        }
    } else if (full_tile && bmode == 1 && !diag_tile) {
        mxp_store_real<MxpRegion::Full, MxpBeta::Add, Storage>(
            cT, C_ptr, p, base_i, base_j, alpha, diag_f32, bad);
    } else if (full_tile && bmode == 0) {
        mxp_store_real<MxpRegion::Full, MxpBeta::Overwrite, Storage>(
            cT, C_ptr, p, base_i, base_j, alpha, diag_f32, bad);
    } else if constexpr (MxpInput<TA>::quads) {
        mxp_store_real<MxpRegion::GemmEdge, MxpBeta::Dynamic, Storage>(
            cT, C_ptr, p, base_i, base_j, alpha, diag_f32, bad);
    } else if (bmode == 1) {
        mxp_store_real<MxpRegion::GemmEdge, MxpBeta::Add, Storage>(
            cT, C_ptr, p, base_i, base_j, alpha, diag_f32, bad);
    } else if (bmode == 0) {
        mxp_store_real<MxpRegion::GemmEdge, MxpBeta::Overwrite, Storage>(
            cT, C_ptr, p, base_i, base_j, alpha, diag_f32, bad);
    } else {
        mxp_store_real<MxpRegion::GemmEdge, MxpBeta::Scale, Storage>(
            cT, C_ptr, p, base_i, base_j, alpha, diag_f32, bad);
    }
    if (Storage != MxpResident::None && bad != 0u) {
        atomic_store_explicit(bad_flag, 1u, memory_order_relaxed);
    }
}

template <typename TA, typename TC, MxpResident Storage>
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

    const uint2 tile = mxp_rankk_tile<SM, SN>(tgid, p.M_pad, p.N_pad, p.swizzle_log2);
    if (((int)tile.x + 1) * SN <= (int)tile.y * SM) return;

    device TA *A_sub = A_pack + (size_t)p.a_row_off * (size_t)p.K_pad;
    using Input = typename MxpInput<TA>::Element;
    auto A_ten = mxp_panel<Input>(A_sub, p.K_pad, p.N_pad);

    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<MXP_TILE_NSG>> op;

    auto mLhs = A_ten.slice(0, (int)(tile.y * SM));
    auto mRhs = A_ten.slice(0, (int)(tile.x * SN));
    auto cT = op.get_destination_cooperative_tensor<decltype(mLhs), decltype(mRhs), float>();
    mxp_clear(cT);
    op.run(mLhs, mRhs, cT);

    const int base_i = (int)(tile.x * SN);
    const int base_j = (int)(tile.y * SM);
    const int bmode = p.beta_mode;
    const bool strict_lower_tile = (base_i >= base_j + SM - 1);
    const bool full_tile = (base_i + SN <= p.N) && (base_j + SM <= p.N);
    uint bad = 0u;

    if (strict_lower_tile && full_tile && bmode == 1) {
        mxp_store_real<MxpRegion::Full, MxpBeta::Add, Storage>(
            cT, C_ptr, p, base_i, base_j, alpha, diag_f32, bad);
    } else if (!MxpInput<TA>::quads && strict_lower_tile && bmode == 1) {
        mxp_store_real<MxpRegion::RankEdge, MxpBeta::Add, Storage>(
            cT, C_ptr, p, base_i, base_j, alpha, diag_f32, bad);
    } else {
        mxp_store_real<MxpRegion::Lower, MxpBeta::Dynamic, Storage>(
            cT, C_ptr, p, base_i, base_j, alpha, diag_f32, bad);
    }
    if (Storage != MxpResident::None && bad != 0u) {
        atomic_store_explicit(bad_flag, 1u, memory_order_relaxed);
    }
}

// Reject bad panels before entering MPP. Float panels use the same
// validity checks but have no exponent adjustment.
template <bool Scaled, int Power>
inline bool mxp_prepare_alpha(constant ozaki_mxp_gemm_params_t &p,
                              device ozaki_mxp_gpu_scale_t *sc, thread float &alpha) {
    if (mxp_scale_failed(sc) || (sc->max_bits == 0u && p.beta_mode == 1)) return false;
    alpha = p.alpha_eff;
    if constexpr (Scaled) {
        if (p.use_dyn_scale != 0) alpha *= ldexp(1.0f, Power * sc->shift_exp);
        if (!isfinite(alpha)) {
            mxp_fail_scale(sc);
            return false;
        }
    }
    return true;
}

template <bool Scaled>
inline bool mxp_prepare_alpha(constant ozaki_mxp_gemm_params_t &p,
                              device ozaki_mxp_gpu_scale_t *sc_a,
                              device ozaki_mxp_gpu_scale_t *sc_b, thread float &alpha) {
    if (mxp_scale_failed(sc_a) || mxp_scale_failed(sc_b)) return false;
    if ((sc_a->max_bits == 0u || sc_b->max_bits == 0u) && p.beta_mode == 1) return false;
    alpha = p.alpha_eff;
    if constexpr (Scaled) {
        int sh = 0;
        if ((p.use_dyn_scale & 1) != 0) sh += sc_a->shift_exp;
        if ((p.use_dyn_scale & 2) != 0) sh += sc_b->shift_exp;
        if (sh != 0) alpha *= ldexp(1.0f, sh);
        if (!isfinite(alpha)) {
            mxp_fail_scale(sc_a);
            return false;
        }
    }
    return true;
}

/* Define one entry point per invocation, keeping the Metal buffer bindings
 * in one place for each signature. Full kernel names match the host PSO names. */

#define MXP_EXPORT_LASWP_RESIDENT(NAME, T)                                              \
kernel void NAME(                                                                       \
    device T *matrix [[buffer(0)]],                                                     \
    device const uint32_t *offsets [[buffer(1)]],                                       \
    device const uint32_t *rows [[buffer(2)]],                                          \
    constant ozaki_mxp_laswp_params_t &p [[buffer(3)]],                                 \
    device float *diag_f32 [[buffer(4)]],                                               \
    uint tgid [[threadgroup_position_in_grid]],                                         \
    uint sg_id [[simdgroup_index_in_threadgroup]],                                      \
    uint sg_count [[simdgroups_per_threadgroup]],                                       \
    uint lane [[thread_index_in_simdgroup]],                                            \
    uint sg_size [[threads_per_simdgroup]])                                             \
{                                                                                       \
    mxp_laswp_col<false, true, T>(                                                      \
        matrix, nullptr, offsets, rows, p, diag_f32, nullptr, tgid, sg_id, sg_count, lane, sg_size); \
}

#define MXP_EXPORT_PACK_TRANS(NAME, SRC_T, DST_T, SCALE)                                \
kernel void NAME(                                                                       \
    device const SRC_T *src [[buffer(0)]],                                              \
    device DST_T *dst [[buffer(1)]],                                                    \
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],                                  \
    uint2 tgid [[threadgroup_position_in_grid]],                                        \
    uint2 tid [[thread_position_in_threadgroup]])                                       \
{                                                                                       \
    threadgroup SRC_T sh[32][33];                                                       \
    mxp_pack_col_trans_impl<DST_T, SCALE>(src, dst, p, SCALE ? p.scale : 1.0f, sh, tgid, tid); \
}

#define MXP_EXPORT_PACK_TRANS_DYN(NAME, DST_T, SCALE)                                   \
kernel void NAME(                                                                       \
    device const float *src [[buffer(0)]],                                              \
    device DST_T *dst [[buffer(1)]],                                                    \
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],                                  \
    device const ozaki_mxp_gpu_scale_t *sc [[buffer(3)]],                               \
    uint2 tgid [[threadgroup_position_in_grid]],                                        \
    uint2 tid [[thread_position_in_threadgroup]])                                       \
{                                                                                       \
    if (mxp_scale_failed(sc)) return;                                                   \
    threadgroup float sh[32][33];                                                       \
    mxp_pack_col_trans_impl<DST_T, true>(src, dst, p, SCALE, sh, tgid, tid);            \
}

#define MXP_EXPORT_PACK_COPY(NAME, SRC_T, DST_T, SCALE)                                 \
kernel void NAME(                                                                       \
    device const SRC_T *src [[buffer(0)]],                                              \
    device DST_T *dst [[buffer(1)]],                                                    \
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],                                  \
    uint2 gid [[thread_position_in_grid]])                                              \
{                                                                                       \
    mxp_pack_col_copy_impl<DST_T, SCALE>(src, dst, p, SCALE ? p.scale : 1.0f, gid);     \
}

#define MXP_EXPORT_PACK_COPY_DYN(NAME, DST_T, SCALE)                                    \
kernel void NAME(                                                                       \
    device const float *src [[buffer(0)]],                                              \
    device DST_T *dst [[buffer(1)]],                                                    \
    constant ozaki_mxp_pack_params_t &p [[buffer(2)]],                                  \
    device const ozaki_mxp_gpu_scale_t *sc [[buffer(3)]],                               \
    uint2 gid [[thread_position_in_grid]])                                              \
{                                                                                       \
    if (mxp_scale_failed(sc)) return;                                                   \
    mxp_pack_col_copy_impl<DST_T, true>(src, dst, p, SCALE, gid);                       \
}

#define MXP_EXPORT_GEMM(NAME, PACK_T)                                                   \
kernel void NAME(                                                                       \
    device PACK_T *A_pack [[buffer(0)]],                                                \
    device PACK_T *B_pack [[buffer(1)]],                                                \
    device float *C_ptr [[buffer(2)]],                                                  \
    constant ozaki_mxp_gemm_params_t &p [[buffer(3)]],                                  \
    uint2 tgid [[threadgroup_position_in_grid]])                                        \
{                                                                                       \
    mxp_gemm_impl<PACK_T, float, MxpResident::None>(                                    \
        A_pack, B_pack, C_ptr, p, p.alpha_eff, nullptr, nullptr, nullptr, tgid);        \
}

#define MXP_EXPORT_GEMM_DYN(NAME, PACK_T, SCALED)                                       \
kernel void NAME(                                                                       \
    device PACK_T *A_pack [[buffer(0)]],                                                \
    device PACK_T *B_pack [[buffer(1)]],                                                \
    device float *C_ptr [[buffer(2)]],                                                  \
    constant ozaki_mxp_gemm_params_t &p [[buffer(3)]],                                  \
    device ozaki_mxp_gpu_scale_t *sc [[buffer(4)]],                                     \
    uint2 tgid [[threadgroup_position_in_grid]])                                        \
{                                                                                       \
    float alpha;                                                                        \
    if (!mxp_prepare_alpha<SCALED, 1>(p, sc, alpha)) return;                            \
    mxp_gemm_impl<PACK_T, float, MxpResident::None>(                                    \
        A_pack, B_pack, C_ptr, p, alpha, nullptr, nullptr, nullptr, tgid);              \
}

#define MXP_EXPORT_GEMM_DYN2(NAME, PACK_T, SCALED)                                      \
kernel void NAME(                                                                       \
    device PACK_T *A_pack [[buffer(0)]],                                                \
    device PACK_T *B_pack [[buffer(1)]],                                                \
    device float *C_ptr [[buffer(2)]],                                                  \
    constant ozaki_mxp_gemm_params_t &p [[buffer(3)]],                                  \
    device ozaki_mxp_gpu_scale_t *sc_a [[buffer(4)]],                                   \
    device ozaki_mxp_gpu_scale_t *sc_b [[buffer(5)]],                                   \
    uint2 tgid [[threadgroup_position_in_grid]])                                        \
{                                                                                       \
    float alpha;                                                                        \
    if (!mxp_prepare_alpha<SCALED>(p, sc_a, sc_b, alpha)) return;                       \
    mxp_gemm_impl<PACK_T, float, MxpResident::None>(                                    \
        A_pack, B_pack, C_ptr, p, alpha, nullptr, nullptr, nullptr, tgid);              \
}

#define MXP_EXPORT_GEMM_RESIDENT(NAME, T, STORAGE)                                      \
kernel void NAME(                                                                       \
    device T *A_pack [[buffer(0)]],                                                     \
    device T *B_pack [[buffer(1)]],                                                     \
    device T *C_ptr [[buffer(2)]],                                                      \
    constant ozaki_mxp_gemm_params_t &p [[buffer(3)]],                                  \
    device atomic_uint *bad_flag [[buffer(4)]],                                         \
    device float *diag_f32 [[buffer(5)]],                                               \
    uint2 tgid [[threadgroup_position_in_grid]])                                        \
{                                                                                       \
    mxp_gemm_impl<T, T, MxpResident::STORAGE>(                                          \
        A_pack, B_pack, C_ptr, p, p.alpha_eff, bad_flag, nullptr, diag_f32, tgid);      \
}

#define MXP_EXPORT_SYRK_LOWER(NAME, PACK_T)                                             \
kernel void NAME(                                                                       \
    device PACK_T *A_pack [[buffer(0)]],                                                \
    device float *C_ptr [[buffer(1)]],                                                  \
    constant ozaki_mxp_gemm_params_t &p [[buffer(2)]],                                  \
    uint2 tgid [[threadgroup_position_in_grid]])                                        \
{                                                                                       \
    mxp_syrk_lower_impl<PACK_T, float, MxpResident::None>(                              \
        A_pack, C_ptr, p, p.alpha_eff, nullptr, nullptr, tgid);                         \
}

#define MXP_EXPORT_SYRK_LOWER_DYN(NAME, PACK_T, SCALED)                                 \
kernel void NAME(                                                                       \
    device PACK_T *A_pack [[buffer(0)]],                                                \
    device float *C_ptr [[buffer(1)]],                                                  \
    constant ozaki_mxp_gemm_params_t &p [[buffer(2)]],                                  \
    device ozaki_mxp_gpu_scale_t *sc [[buffer(3)]],                                     \
    uint2 tgid [[threadgroup_position_in_grid]])                                        \
{                                                                                       \
    float alpha;                                                                        \
    if (!mxp_prepare_alpha<SCALED, 2>(p, sc, alpha)) return;                            \
    mxp_syrk_lower_impl<PACK_T, float, MxpResident::None>(                              \
        A_pack, C_ptr, p, alpha, nullptr, nullptr, tgid);                               \
}

#define MXP_EXPORT_SYRK_LOWER_RESIDENT(NAME, T, STORAGE)                                \
kernel void NAME(                                                                       \
    device T *A_pack [[buffer(0)]],                                                     \
    device T *C_ptr [[buffer(1)]],                                                      \
    constant ozaki_mxp_gemm_params_t &p [[buffer(2)]],                                  \
    device atomic_uint *bad_flag [[buffer(3)]],                                         \
    device float *diag_f32 [[buffer(4)]],                                               \
    uint2 tgid [[threadgroup_position_in_grid]])                                        \
{                                                                                       \
    mxp_syrk_lower_impl<T, T, MxpResident::STORAGE>(                                    \
        A_pack, C_ptr, p, p.alpha_eff, bad_flag, diag_f32, tgid);                       \
}

#define MXP_EXPORT_GEMM_DUAL(NAME, T, STORAGE)                                          \
kernel void NAME(                                                                       \
    device T *A_pack [[buffer(0)]],                                                     \
    device T *B_pack [[buffer(1)]],                                                     \
    device T *C_ptr [[buffer(2)]],                                                      \
    device T *U_pack [[buffer(3)]],                                                     \
    constant ozaki_mxp_gemm_params_t &p [[buffer(4)]],                                  \
    device atomic_uint *bad_flag [[buffer(5)]],                                         \
    uint2 tgid [[threadgroup_position_in_grid]])                                        \
{                                                                                       \
    mxp_gemm_impl<T, T, MxpResident::STORAGE, true>(                                    \
        A_pack, B_pack, C_ptr, p, p.alpha_eff, bad_flag, U_pack, nullptr, tgid);        \
}

#if !MXP_ENABLE_BF16 && !MXP_ENABLE_FP8

/* GPU single-pass max_abs + finiteness reduction for ColMajor panel
 * (p.rows = n_cols, p.cols = k_rows), reused within one command buffer. */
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

template <int Bias, int Limit>
inline void mxp_finalize_scale(device ozaki_mxp_gpu_scale_t *sc) {
    const uint mb = sc->max_bits;
    if (mxp_scale_failed(sc) || mb == 0u) {
        sc->shift_exp = 0;
        sc->scale_down = 1.0f;
        return;
    }
    int shift = (int)((mb >> 23) & 0xFFu) - 127 - Bias;
    if (shift > Limit) shift = Limit;
    if (shift < -Limit) shift = -Limit;
    sc->shift_exp = shift;
    sc->scale_down = ldexp(1.0f, -shift);
}

kernel void mxp_panel_finalize_scale_f32(
    device ozaki_mxp_gpu_scale_t *sc [[buffer(0)]])
{
    mxp_finalize_scale<0, 120>(sc);
}

/* FP8 E4M3 per-panel power-of-2 scale finalizer: shifts panel max into [32.0, 64.0)
 * (<= 64.0 << 448.0 FP8 E4M3 max normal) maximizing normal-range coverage [2^-6, 64). */
kernel void mxp_panel_finalize_scale_fp8_f32(
    device ozaki_mxp_gpu_scale_t *sc [[buffer(0)]])
{
    mxp_finalize_scale<5, 114>(sc);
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
    mxp_laswp_col<false, false, float>(
        matrix, nullptr, offsets, rows, p, nullptr, nullptr, tgid, sg_id, sg_count, lane, sg_size);
}

MXP_EXPORT_LASWP_RESIDENT(mxp_laswp_col_f16, half)

/* ---- Pack Kernels (FP32 source & resident FP16 source) ---- */
MXP_EXPORT_PACK_TRANS(mxp_pack_col_trans_f32, float, float, true)
MXP_EXPORT_PACK_TRANS_DYN(mxp_pack_col_trans_dyn_f32, float, 1.0f)
MXP_EXPORT_PACK_COPY(mxp_pack_col_copy_f32, float, float, true)
MXP_EXPORT_PACK_COPY_DYN(mxp_pack_col_copy_dyn_f32, float, 1.0f)

MXP_EXPORT_PACK_TRANS(mxp_pack_col_trans_f16, float, half, true)
MXP_EXPORT_PACK_TRANS_DYN(mxp_pack_col_trans_dyn_f16, half, sc->scale_down)
MXP_EXPORT_PACK_COPY(mxp_pack_col_copy_f16, float, half, true)
MXP_EXPORT_PACK_COPY_DYN(mxp_pack_col_copy_dyn_f16, half, sc->scale_down)
MXP_EXPORT_PACK_TRANS(mxp_pack_col_trans_f16_to_f16, half, half, false)
MXP_EXPORT_PACK_COPY(mxp_pack_col_copy_f16_to_f16, half, half, false)

/* ---- GEMM Kernels (FP32 C & Resident FP16 C with Exact FP32 Diag Overlay) ---- */
MXP_EXPORT_GEMM(mxp_gemm_f32, float)
MXP_EXPORT_GEMM_DYN(mxp_gemm_dyn_f32, float, false)
MXP_EXPORT_GEMM_DYN2(mxp_gemm_dyn2_f32, float, false)

MXP_EXPORT_GEMM(mxp_gemm_f16, half)
MXP_EXPORT_GEMM_DYN(mxp_gemm_dyn_f16, half, true)
MXP_EXPORT_GEMM_DYN2(mxp_gemm_dyn2_f16, half, true)
MXP_EXPORT_GEMM_RESIDENT(mxp_gemm_f16_c16, half, Half)

/* ---- Lower-Triangular SSYRK Kernels ---- */
MXP_EXPORT_SYRK_LOWER(mxp_syrk_lower_f32, float)
MXP_EXPORT_SYRK_LOWER_DYN(mxp_syrk_lower_dyn_f32, float, false)

MXP_EXPORT_SYRK_LOWER(mxp_syrk_lower_f16, half)
MXP_EXPORT_SYRK_LOWER_DYN(mxp_syrk_lower_dyn_f16, half, true)
MXP_EXPORT_SYRK_LOWER_RESIDENT(mxp_syrk_lower_f16_c16, half, Half)

MXP_EXPORT_GEMM_DUAL(mxp_gemm_dual_f16_c16, half, Half)

#elif MXP_ENABLE_BF16

/* Compiled lazily in a separate Metal library so devices without bfloat
 * matmul2d support never break FP32/FP16 compilation. */

MXP_EXPORT_LASWP_RESIDENT(mxp_laswp_col_bf16, bfloat)

MXP_EXPORT_PACK_TRANS(mxp_pack_col_trans_bf16, float, bfloat, true)
MXP_EXPORT_PACK_TRANS_DYN(mxp_pack_col_trans_dyn_bf16, bfloat, sc->scale_down)
MXP_EXPORT_PACK_COPY(mxp_pack_col_copy_bf16, float, bfloat, true)
MXP_EXPORT_PACK_COPY_DYN(mxp_pack_col_copy_dyn_bf16, bfloat, sc->scale_down)
MXP_EXPORT_PACK_TRANS(mxp_pack_col_trans_bf16_to_bf16, bfloat, bfloat, false)
MXP_EXPORT_PACK_COPY(mxp_pack_col_copy_bf16_to_bf16, bfloat, bfloat, false)

MXP_EXPORT_GEMM(mxp_gemm_bf16, bfloat)
MXP_EXPORT_GEMM_DYN(mxp_gemm_dyn_bf16, bfloat, true)
MXP_EXPORT_GEMM_DYN2(mxp_gemm_dyn2_bf16, bfloat, true)
MXP_EXPORT_GEMM_RESIDENT(mxp_gemm_bf16_cbf16, bfloat, BFloat)
MXP_EXPORT_SYRK_LOWER(mxp_syrk_lower_bf16, bfloat)
MXP_EXPORT_SYRK_LOWER_DYN(mxp_syrk_lower_dyn_bf16, bfloat, true)
MXP_EXPORT_SYRK_LOWER_RESIDENT(mxp_syrk_lower_bf16_cbf16, bfloat, BFloat)

MXP_EXPORT_GEMM_DUAL(mxp_gemm_dual_bf16_cbf16, bfloat, BFloat)

#elif MXP_ENABLE_FP8

// FP8 is compiled lazily after the Metal 4.1 capability check.
#if defined(__HAVE_METAL_FP8_E4M3_FORMAT_TYPE__) && defined(__HAVE_PACKED_NUMERIC_TYPE_PACK_UNPACK__)

inline void mxp_pack_quad(device uchar *d, float4 v4) {
    const auto packed = metal::pack<metal_fp8_e4m3_format>(v4).as_storage_type();
    d[0] = packed[0];
    d[1] = packed[1];
    d[2] = packed[2];
    d[3] = packed[3];
}

template <>
inline void mxp_pack_col_trans_impl<uchar, true, float>(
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

    mxp_stage_transpose<true>(src, p, scale_val, sh, r_base, c_base, tx, ty);

    /* 256 threads pack 32 rows x 8 quads (4 contiguous FP8 bytes per thread) */
    const int linear = ty * 32 + tx;
    const int lr = linear >> 3;
    const int lc4 = (linear & 7) << 2;
    const int r_out = r_base + lr;
    const int c_out = c_base + lc4;
    if (r_out < p.rows_pad && c_out + 3 < p.cols_pad) {
        const float4 v4 = float4(sh[lr][lc4 + 0], sh[lr][lc4 + 1], sh[lr][lc4 + 2], sh[lr][lc4 + 3]);
        mxp_pack_quad(dst + (size_t)r_out * (size_t)p.cols_pad + (size_t)c_out, v4);
    }
}

template <>
inline void mxp_pack_col_copy_impl<uchar, true, float>(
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
    mxp_pack_quad(dst + (size_t)j * (size_t)p.cols_pad + (size_t)p0, v4);
}

MXP_EXPORT_PACK_TRANS(mxp_pack_col_trans_fp8, float, uchar, true)
MXP_EXPORT_PACK_TRANS_DYN(mxp_pack_col_trans_dyn_fp8, uchar, sc->scale_down)
MXP_EXPORT_PACK_COPY(mxp_pack_col_copy_fp8, float, uchar, true)
MXP_EXPORT_PACK_COPY_DYN(mxp_pack_col_copy_dyn_fp8, uchar, sc->scale_down)
MXP_EXPORT_GEMM(mxp_gemm_fp8, uchar)
MXP_EXPORT_GEMM_DYN(mxp_gemm_dyn_fp8, uchar, true)
MXP_EXPORT_GEMM_DYN2(mxp_gemm_dyn2_fp8, uchar, true)
MXP_EXPORT_SYRK_LOWER(mxp_syrk_lower_fp8, uchar)
MXP_EXPORT_SYRK_LOWER_DYN(mxp_syrk_lower_dyn_fp8, uchar, true)

#endif /* __HAVE_METAL_FP8_E4M3_FORMAT_TYPE__ */
#endif
