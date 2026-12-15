#include <metal_stdlib>
#include "ozaki_metal_shared.h"

using namespace metal;

static_assert(sizeof(ozaki_mtl_crt_params_t) == 2232, "ozaki_mtl_crt_params_t size mismatch");
static_assert(sizeof(ozaki_mtl_crt_epilogue_t) == 48, "ozaki_mtl_crt_epilogue_t size mismatch");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, alpha_kind) == 0, "alpha_kind offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, alpha_sign) == 4, "alpha_sign offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, alpha_exp2) == 8, "alpha_exp2 offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, alpha_nlimbs) == 12, "alpha_nlimbs offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, alpha_limbs) == 16, "alpha_limbs offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, beta_kind) == 24, "beta_kind offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, pad0) == 28, "pad0 offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, beta_lo) == 32, "beta_lo offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, beta_hi) == 36, "beta_hi offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, c_row_stride) == 40, "c_row_stride offset");
static_assert(__builtin_offsetof(ozaki_mtl_crt_epilogue_t, c_col_stride) == 44, "c_col_stride offset");

/* ============================================================================
 * Lazy High-s (s = 19..24) Specialized Compile-Time CRT Kernels
 * ============================================================================
 * Loaded and compiled on demand (under ctx->mutex) only when a caller requests
 * s >= 19, keeping cold ozaki_crt.metal (s <= 18) startup fast.
 * Contains all 6x12 vec4/colmajor + 6x2 vec2 specialized kernels (84 kernels),
 * fixed CRT tables, and bit-exact IEEE-754 soft-FP64 helpers.
 * Zero double, MTLLanguageVersion4_0, MTLMathModeSafe, no exp2, no 64-bit mulhi.
 */

#include "ozaki_soft_f64.metal.h"

#include "ozaki_crt_f64.metal.h"

inline uint2 u32x6_mul_alpha_to_f64_rne_u2(
    int z_sign, uint32_t m0, uint32_t m1, uint32_t m2,
    uint32_t m3, uint32_t m4, uint32_t m5, int scale,
    constant ozaki_mtl_crt_epilogue_t &ep)
{
    if ((m0 | m1 | m2 | m3 | m4 | m5) == 0u || ep.alpha_kind == 0) {
        return uint2(0u, 0u);
    }
    if (ep.alpha_kind == 1) {
        return u32x6_to_f64_rne_u2(z_sign, m0, m1, m2, m3, m4, m5, clamp_f64_scale((int64_t)scale));
    }
    int res_sign = (z_sign ^ ep.alpha_sign) & 1;
    int total_scale = clamp_f64_scale((int64_t)scale + (int64_t)ep.alpha_exp2);
    if (ep.alpha_kind == 2) {
        return u32x6_to_f64_rne_u2(res_sign, m0, m1, m2, m3, m4, m5, total_scale);
    }
    if (ep.alpha_nlimbs <= 0) {
        return uint2(0u, 0u);
    }
    uint32_t al0 = (uint32_t)ep.alpha_limbs[0];
    uint32_t al1 = (ep.alpha_nlimbs > 1) ? (uint32_t)ep.alpha_limbs[1] : 0u;
    uint32_t al2 = (ep.alpha_nlimbs > 2) ? (uint32_t)ep.alpha_limbs[2] : 0u;
    uint32_t al3 = (ep.alpha_nlimbs > 3) ? (uint32_t)ep.alpha_limbs[3] : 0u;
    uint32_t a0 = al0 | (al1 << 16);
    uint32_t a1 = al2 | (al3 << 16);

    uint64_t t0 = (uint64_t)m0 * (uint64_t)a0;
    uint32_t w0 = (uint32_t)t0;
    uint64_t t1 = (uint64_t)m1 * (uint64_t)a0 + (t0 >> 32);
    uint32_t r1 = (uint32_t)t1;
    uint64_t t2 = (uint64_t)m2 * (uint64_t)a0 + (t1 >> 32);
    uint32_t r2 = (uint32_t)t2;
    uint64_t t3 = (uint64_t)m3 * (uint64_t)a0 + (t2 >> 32);
    uint32_t r3 = (uint32_t)t3;
    uint64_t t4 = (uint64_t)m4 * (uint64_t)a0 + (t3 >> 32);
    uint32_t r4 = (uint32_t)t4;
    uint64_t t5 = (uint64_t)m5 * (uint64_t)a0 + (t4 >> 32);
    uint32_t r5 = (uint32_t)t5;
    uint32_t r6 = (uint32_t)(t5 >> 32);

    uint64_t u1 = (uint64_t)r1 + (uint64_t)m0 * (uint64_t)a1;
    uint32_t w1 = (uint32_t)u1;
    uint64_t u2 = (uint64_t)r2 + (uint64_t)m1 * (uint64_t)a1 + (u1 >> 32);
    uint32_t w2 = (uint32_t)u2;
    uint64_t u3 = (uint64_t)r3 + (uint64_t)m2 * (uint64_t)a1 + (u2 >> 32);
    uint32_t w3 = (uint32_t)u3;
    uint64_t u4 = (uint64_t)r4 + (uint64_t)m3 * (uint64_t)a1 + (u3 >> 32);
    uint32_t w4 = (uint32_t)u4;
    uint64_t u5 = (uint64_t)r5 + (uint64_t)m4 * (uint64_t)a1 + (u4 >> 32);
    uint32_t w5 = (uint32_t)u5;
    uint64_t u6 = (uint64_t)r6 + (uint64_t)m5 * (uint64_t)a1 + (u5 >> 32);
    uint32_t w6 = (uint32_t)u6;
    uint32_t w7 = (uint32_t)(u6 >> 32);

    return u32x8_to_f64_rne_u2(res_sign, w0, w1, w2, w3, w4, w5, w6, w7, total_scale);
}

#include "ozaki_crt_specialized.metal.h"

template <>
struct CrtPack<6> {
    template <int Limbs>
    static uint2 plain(thread const CrtMagnitude<Limbs> &m, int sign, int scale) {
        return u32x6_to_f64_rne_u2(sign, crt_word<0>(m), crt_word<1>(m), crt_word<2>(m),
                                 crt_word<3>(m), crt_word<4>(m), crt_word<5>(m), scale);
    }

    template <int Limbs>
    static uint2 alpha(thread const CrtMagnitude<Limbs> &m, int scale,
                       constant ozaki_mtl_crt_epilogue_t &ep) {
        return u32x6_mul_alpha_to_f64_rne_u2(m.sign, crt_word<0>(m), crt_word<1>(m), crt_word<2>(m),
                                           crt_word<3>(m), crt_word<4>(m), crt_word<5>(m), scale, ep);
    }
};

OZAKI_CRT_SPECIALIZE(19)
OZAKI_CRT_SPECIALIZE(20)
OZAKI_CRT_SPECIALIZE(21)
OZAKI_CRT_SPECIALIZE(22)
OZAKI_CRT_SPECIALIZE(23)
OZAKI_CRT_SPECIALIZE(24)
#undef OZAKI_CRT_SPECIALIZE

#include "ozaki_crt_kernel_wrappers.metal.h"

OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(19)
OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(20)
OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(21)
OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(22)
OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(23)
OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(24)
#undef OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS

/* Dedicated per-s low-register-pressure vec2 fast-path CRT kernels for s = 19..24
 * (20..24 uint32 accumulators vs 40..48 in vec4; default for s = 19..24 fast path;
 * disable via OZAKI_CRT_HIGH_S_VEC2=0 for vec4 diagnostics, or auto-selected when N % 4 == 2). */
template <typename Tables>
inline void crt_const_vec2_body(
    device const uchar2 *C_rem2, device const int32_t *mu_A, device const int2 *nu_B2,
    device uint4 *C_out4, int M, int row, int col2, int n2)
{
    size_t ps2 = (size_t)M * (size_t)n2;
    size_t idx2 = (size_t)row * (size_t)n2 + (size_t)col2;
    uint2 partial[Tables::limbs] = {};
    float2 approx(0.0f);
    crt_accumulate<Tables>(C_rem2, ps2, idx2, partial, approx);

    int mu = mu_A[row];
    int2 nu2 = nu_B2[col2];
    int sc0 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.x));
    int sc1 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.y));
    uint2 r0 = crt_finish<Tables, 0>(partial, approx.x, sc0);
    uint2 r1 = crt_finish<Tables, 1>(partial, approx.y, sc1);
    C_out4[idx2] = uint4(r0.x, r0.y, r1.x, r1.y);
}

#define OZAKI_CRT_SPECIALIZE_VEC2(S) \
inline void crt_limb16_const_vec2_s##S##_body( \
    device const uchar2 *C_rem2, device const int32_t *mu_A, device const int2 *nu_B2, \
    device uint4 *C_out4, int M, int row, int col2, int n2) \
{ \
    crt_const_vec2_body<CrtTables<S>>(C_rem2, mu_A, nu_B2, C_out4, M, row, col2, n2); \
}

#define OZAKI_DEFINE_CONST_VEC2_FAST_KERNELS(S)                                          \
kernel void crt_limb16_const_vec2_s##S##_u2(                                             \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    int col2 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n2 = p.N >> 1;                                                                   \
    if (row >= p.M || col2 >= n2) return;                                                \
    crt_limb16_const_vec2_s##S##_body(                                                   \
        reinterpret_cast<device const uchar2 *>(C_rem),                                  \
        mu_A, reinterpret_cast<device const int2 *>(nu_B),                               \
        reinterpret_cast<device uint4 *>(C_out), p.M, row, col2, n2);                    \
}                                                                                        \
kernel void crt_limb16_const_vec2_s##S##_guarded_u2(                                     \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    device const uint32_t *status_flag [[buffer(5)]],                                    \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    int col2 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n2 = p.N >> 1;                                                                   \
    if (row >= p.M || col2 >= n2) return;                                                \
    crt_limb16_const_vec2_s##S##_body(                                                   \
        reinterpret_cast<device const uchar2 *>(C_rem),                                  \
        mu_A, reinterpret_cast<device const int2 *>(nu_B),                               \
        reinterpret_cast<device uint4 *>(C_out), p.M, row, col2, n2);                    \
}

OZAKI_CRT_SPECIALIZE_VEC2(19)
OZAKI_CRT_SPECIALIZE_VEC2(20)
OZAKI_CRT_SPECIALIZE_VEC2(21)
OZAKI_CRT_SPECIALIZE_VEC2(22)
OZAKI_CRT_SPECIALIZE_VEC2(23)
OZAKI_CRT_SPECIALIZE_VEC2(24)
#undef OZAKI_CRT_SPECIALIZE_VEC2

OZAKI_DEFINE_CONST_VEC2_FAST_KERNELS(19)
OZAKI_DEFINE_CONST_VEC2_FAST_KERNELS(20)
OZAKI_DEFINE_CONST_VEC2_FAST_KERNELS(21)
OZAKI_DEFINE_CONST_VEC2_FAST_KERNELS(22)
OZAKI_DEFINE_CONST_VEC2_FAST_KERNELS(23)
OZAKI_DEFINE_CONST_VEC2_FAST_KERNELS(24)
#undef OZAKI_DEFINE_CONST_VEC2_FAST_KERNELS

OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(19)
OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(20)
OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(21)
OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(22)
OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(23)
OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(24)
#undef OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS

OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(19)
OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(20)
OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(21)
OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(22)
OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(23)
OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(24)
#undef OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS

OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(19)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(20)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(21)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(22)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(23)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(24)
#undef OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS
