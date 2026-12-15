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

#include "ozaki_crt_limbs.metal.h"

inline void limbs_add_mul_u16(
    thread uint16_t *acc, thread int *nacc,
    constant const uint16_t *b, int nb, uint16_t factor)
{
    if (nb == 0 || factor == 0u) return;
    int old_n = *nacc;
    int maxn = (old_n > nb) ? old_n : nb;
    uint carry = 0u;
    int k = 0;
    for (; k < maxn && k < OZAKI_MTL_MAX_LIMBS; k++) {
        uint av = (k < old_n) ? (uint)acc[k] : 0u;
        uint bv = (k < nb) ? (uint)b[k] : 0u;
        uint sum = av + bv * (uint)factor + carry;
        acc[k] = (uint16_t)(sum & 0xFFFFu);
        carry = sum >> 16;
    }
    while (carry != 0u && k < OZAKI_MTL_MAX_LIMBS) {
        uint av = (k < old_n) ? (uint)acc[k] : 0u;
        uint sum = av + carry;
        acc[k++] = (uint16_t)(sum & 0xFFFFu);
        carry = sum >> 16;
    }
    *nacc = trim_limbs(acc, (k > old_n) ? k : old_n);
}

// Runtime tables share the same carry chain for scalar and vector inputs.
// First form |Y - q*P|. Centering around P/2 happens when the caller has
// selected the variable-length or packed representation.
template <int Limbs>
inline int crt_runtime_digits(
    thread const uint (&partial)[Limbs], float approx,
    constant ozaki_mtl_crt_params_t &p, thread uint16_t *mag)
{
    // Each limb of Y - q*P, including its carry, has absolute value at most
    // 18*255*65536 < 2^29. Split it into a low digit and a signed carry.
    int q = int(floor(approx + 0.5f));
    int carry = 0;
    #pragma unroll
    for (int k = 0; k < Limbs; ++k) {
        int digit = int(partial[k]) + carry - q * int(p.M_limbs[k]);
        mag[k] = uint16_t(digit);
        carry = digit >> 16;  // MSL sign-extends a signed right shift.
    }
    // FP32 estimates Y/P to within 0.006 here (at most 18 positive terms
    // below 255). Thus |Y - q*P| < P, and its final carry is either 0 or -1.
    const int sign = carry < 0;
    if (sign) {
        uint carry_one = 1;
        #pragma unroll
        for (int k = 0; k < Limbs; ++k) {
            uint digit = 0xffffu - uint(mag[k]) + carry_one;
            mag[k] = uint16_t(digit);
            carry_one = digit >> 16;
        }
    }
    return sign;
}

template <int Moduli, int Limbs>
inline int crt_limb16_fixed_width(
    device const uint8_t *C_rem, constant ozaki_mtl_crt_params_t &p, size_t elem_idx,
    thread uint16_t *mag) {
    uint partial[Limbs] = {};
    float approx = 0.0f;
    size_t plane_stride = (size_t)p.M * p.N;
    #pragma unroll
    for (int t = 0; t < Moduli; ++t) {
        uint residue = C_rem[(size_t)t * plane_stride + elem_idx];
        #pragma unroll
        for (int k = 0; k < Limbs; ++k) {
            partial[k] += residue * uint(p.Mi_yi_limbs[t][k]);
        }
        approx = fma(float(residue), p.q_weight_f32[t], approx);
    }

    return crt_runtime_digits<Limbs>(partial, approx, p, mag);
}

inline void crt_limb16_general(
    device const uint8_t *C_rem, constant ozaki_mtl_crt_params_t &p, size_t elem_idx,
    thread uint16_t *mag, thread int &sign, thread int &nmag) {
    size_t plane_stride = (size_t)p.M * (size_t)p.N;

    // Each CRT weight is strictly less than P. Per-limb sums are bounded by
    // 24 * 255 * 65535 (< 2^29), so propagate their carries only once.
    uint partial[OZAKI_MTL_MAX_LIMBS] = {};
    float f_approx = 0.0f;
    for (int t = 0; t < p.s; ++t) {
        uint ct = C_rem[(size_t)t * plane_stride + elem_idx];
        for (int k = 0; k < p.Mi_yi_nlimbs[t]; ++k)
            partial[k] += ct * (uint)p.Mi_yi_limbs[t][k];
        f_approx = fma((float)ct, p.q_weight_f32[t], f_approx);
    }
    uint16_t Y[OZAKI_MTL_MAX_LIMBS];
    uint carry = 0;
    int nY = p.M_nlimbs;
    for (int k = 0; k < nY; ++k) {
        uint value = partial[k] + carry;
        Y[k] = (uint16_t)value;
        carry = value >> 16;
    }
    if (carry && nY < OZAKI_MTL_MAX_LIMBS) Y[nY++] = (uint16_t)carry;
    nY = trim_limbs(Y, nY);

    int q = (int)floor(f_approx + 0.5f);
    if (q < 0) q = 0;

    uint16_t Q[OZAKI_MTL_MAX_LIMBS];
    for (int l = 0; l < OZAKI_MTL_MAX_LIMBS; l++) Q[l] = 0u;
    int nQ = 0;
    if (q > 0) {
        limbs_add_mul_u16(Q, &nQ, p.M_limbs, p.M_nlimbs, (uint16_t)q);
    }

    for (int l = 0; l < OZAKI_MTL_MAX_LIMBS; l++) mag[l] = 0u;

    if (limbs_cmp_tt(Y, nY, Q, nQ) >= 0) {
        sign = 0;
        limbs_sub_tt(Y, nY, Q, nQ, mag, &nmag);
    } else {
        sign = 1;
        limbs_sub_tt(Q, nQ, Y, nY, mag, &nmag);
    }
}

inline void crt_limb16_integer(
    device const uint8_t *C_rem, constant ozaki_mtl_crt_params_t &p, size_t elem_idx,
    thread uint16_t *mag, thread int &sign, thread int &nmag) {
    if (p.s == 14 && p.M_nlimbs == 7) {
        sign = crt_limb16_fixed_width<14, 7>(C_rem, p, elem_idx, mag);
        nmag = trim_limbs(mag, 7);
    } else if (p.s == 16 && p.M_nlimbs == 8) {
        sign = crt_limb16_fixed_width<16, 8>(C_rem, p, elem_idx, mag);
        nmag = trim_limbs(mag, 8);
    } else {
        crt_limb16_general(C_rem, p, elem_idx, mag, sign, nmag);
    }

    if (limbs_cmp(mag, nmag, p.M_half_limbs, p.M_half_nlimbs) > 0) {
        // Subtraction consumes each input digit before overwriting it.
        limbs_sub_ct(p.M_limbs, p.M_nlimbs, mag, nmag, mag, &nmag);
        sign ^= 1;
    }
}

kernel void crt_limb16_to_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int col = (int)gid.x;
    int row = (int)gid.y;
    if (row >= p.M || col >= p.N) return;
    size_t elem_idx = (size_t)row * (size_t)p.N + (size_t)col;
    uint16_t mag[OZAKI_MTL_MAX_LIMBS];
    int sign, nmag;
    crt_limb16_integer(C_rem, p, elem_idx, mag, sign, nmag);
    C_out[elem_idx] = limbs_to_f64_rne_u2(sign, mag, nmag, -(mu_A[row] + nu_B[col]));
}

/* ============================================================================
 * Exact Integer-Only IEEE-754 Binary64 Arithmetic & BLAS Epilogue
 * ============================================================================ */

#include "ozaki_crt_f64.metal.h"

inline uint2 limbs_mul_alpha_to_f64_rne_u2(
    int z_sign, thread const uint16_t *mag, int nmag, int scale,
    constant ozaki_mtl_crt_epilogue_t &ep)
{
    nmag = trim_limbs(mag, nmag);
    if (nmag == 0 || ep.alpha_kind == 0) {
        return uint2(0u, 0u);
    }
    if (ep.alpha_kind == 1) {
        return limbs_to_f64_rne_u2(z_sign, mag, nmag, clamp_f64_scale((int64_t)scale));
    }
    int res_sign = (z_sign ^ ep.alpha_sign) & 1;
    int total_scale = clamp_f64_scale((int64_t)scale + (int64_t)ep.alpha_exp2);
    if (ep.alpha_kind == 2) {
        return limbs_to_f64_rne_u2(res_sign, mag, nmag, total_scale);
    }

    int na = ep.alpha_nlimbs;
    if (na <= 0) {
        return uint2(0u, 0u);
    }
    if (na > 4) na = 4;
    if (nmag > OZAKI_MTL_MAX_LIMBS) nmag = OZAKI_MTL_MAX_LIMBS;

    uint16_t prod[OZAKI_MTL_MAX_LIMBS + 4];
    int max_p = nmag + na;
    for (int k = 0; k < max_p; ++k) {
        prod[k] = 0u;
    }
    for (int j = 0; j < na; ++j) {
        uint aj = (uint)ep.alpha_limbs[j];
        if (aj == 0u) continue;
        uint carry = 0u;
        for (int i = 0; i < nmag; ++i) {
            uint val = (uint)prod[i + j] + (uint)mag[i] * aj + carry;
            prod[i + j] = (uint16_t)(val & 0xFFFFu);
            carry = val >> 16;
        }
        prod[nmag + j] = (uint16_t)carry;
    }
    int nprod = trim_limbs(prod, max_p);
    return limbs_to_f64_rne_u2(res_sign, prod, nprod, total_scale);
}

#include "ozaki_crt_specialized.metal.h"

template <>
struct CrtPack<4> {
    template <int Limbs>
    static uint2 plain(thread const CrtMagnitude<Limbs> &m, int sign, int scale) {
        return u32x4_to_f64_rne_u2(sign, crt_word<0>(m), crt_word<1>(m), crt_word<2>(m),
                                 crt_word<3>(m), scale);
    }

    template <int Limbs>
    static uint2 alpha(thread const CrtMagnitude<Limbs> &m, int scale,
                       constant ozaki_mtl_crt_epilogue_t &ep) {
        return u32x4_mul_alpha_to_f64_rne_u2(m.sign, crt_word<0>(m), crt_word<1>(m), crt_word<2>(m),
                                           crt_word<3>(m), scale, ep);
    }
};

// Pair adjacent 16-bit limbs. Odd lengths have no upper half in the last
// word. The source can be local digits or a constant modulus table.
template <int Limbs, typename Digits>
inline uint crt_runtime_word(Digits digits, int word) {
    int lo = 2 * word;
    uint hi = lo + 1 < Limbs ? uint(digits[lo + 1]) : 0u;
    return uint(digits[lo]) | (hi << 16);
}

template <int Limbs>
inline CrtMagnitude<Limbs> crt_runtime_center(
    thread const uint16_t *mag, int sign, constant ozaki_mtl_crt_params_t &p)
{
    constexpr int words = CrtMagnitude<Limbs>::word_count;
    CrtMagnitude<Limbs> result;
    result.sign = sign;
    bool exceeds_half = false;
    #pragma unroll
    for (int w = 0; w < words; ++w) {
        uint value = crt_runtime_word<Limbs>(mag, w);
        uint mid = crt_runtime_word<Limbs>(p.M_half_limbs, w);
        result.words[w] = value;
        // The highest unequal word decides. Exactly floor(P/2) stays put.
        if (value != mid) exceeds_half = value > mid;
    }
    if (exceeds_half) {
        uint64_t borrow = 0;
        #pragma unroll
        for (int w = 0; w < words; ++w) {
            uint64_t modulus = crt_runtime_word<Limbs>(p.M_limbs, w);
            uint64_t digit = modulus - uint64_t(result.words[w]) - borrow;
            result.words[w] = uint(digit);
            borrow = digit >> 63;
        }
        result.sign ^= 1;
    }
    return result;
}

template <int Moduli, int Limbs>
inline CrtMagnitude<Limbs> crt_runtime_fixed(
    device const uint8_t *rem, constant ozaki_mtl_crt_params_t &p, size_t index)
{
    uint16_t mag[Limbs];
    int sign = crt_limb16_fixed_width<Moduli, Limbs>(rem, p, index, mag);
    return crt_runtime_center<Limbs>(mag, sign, p);
}

template <int Moduli, int Limbs>
inline uint2 crt_runtime_plain(
    device const uint8_t *rem, constant ozaki_mtl_crt_params_t &p, size_t index, int scale)
{
    auto m = crt_runtime_fixed<Moduli, Limbs>(rem, p, index);
    return CrtPack<CrtMagnitude<Limbs>::word_count>::plain(m, m.sign, scale);
}

inline uint2 crt_limb16_general_to_u2_elem(
    device const uint8_t *C_rem, constant ozaki_mtl_crt_params_t &p,
    size_t elem_idx, int scale)
{
    uint16_t mag[OZAKI_MTL_MAX_LIMBS];
    int sign, nmag;
    crt_limb16_integer(C_rem, p, elem_idx, mag, sign, nmag);
    return limbs_to_f64_rne_u2(sign, mag, nmag, scale);
}

inline uint2 crt_limb16_general_epilogue_elem(
    device const uint8_t *C_rem, constant ozaki_mtl_crt_params_t &p,
    constant ozaki_mtl_crt_epilogue_t &ep, size_t elem_idx, int scale)
{
    uint16_t mag[OZAKI_MTL_MAX_LIMBS];
    int sign, nmag;
    crt_limb16_integer(C_rem, p, elem_idx, mag, sign, nmag);
    return limbs_mul_alpha_to_f64_rne_u2(sign, mag, nmag, scale, ep);
}

inline void crt_limb16_fast_u2_impl(
    device const uint8_t *C_rem,
    device const int32_t *mu_A,
    device const int32_t *nu_B,
    device uint2 *C_out,
    constant ozaki_mtl_crt_params_t &p,
    uint2 gid)
{
    int col = (int)gid.x;
    int row = (int)gid.y;
    if (row >= p.M || col >= p.N) return;
    size_t elem_idx = (size_t)row * (size_t)p.N + (size_t)col;
    int scale = clamp_f64_scale(-((int64_t)mu_A[row] + (int64_t)nu_B[col]));
    if (p.s == 14 && p.M_nlimbs == 7) {
        C_out[elem_idx] = crt_runtime_plain<14, 7>(C_rem, p, elem_idx, scale);
    } else if (p.s == 15 && p.M_nlimbs == 8) {
        C_out[elem_idx] = crt_runtime_plain<15, 8>(C_rem, p, elem_idx, scale);
    } else if (p.s == 16 && p.M_nlimbs == 8) {
        C_out[elem_idx] = crt_runtime_plain<16, 8>(C_rem, p, elem_idx, scale);
    } else if (p.s == 17 && p.M_nlimbs == 9) {
        C_out[elem_idx] = crt_runtime_plain<17, 9>(C_rem, p, elem_idx, scale);
    } else if (p.s == 18 && p.M_nlimbs == 9) {
        C_out[elem_idx] = crt_runtime_plain<18, 9>(C_rem, p, elem_idx, scale);
    } else {
        C_out[elem_idx] = crt_limb16_general_to_u2_elem(C_rem, p, elem_idx, scale);
    }
}

/* Register-only fast-path CRT for alpha=1, beta=0, RowMajor contiguous C
 * (also used for the Apple10 fast path). */
kernel void crt_limb16_fast_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    crt_limb16_fast_u2_impl(C_rem, mu_A, nu_B, C_out, p, gid);
}

kernel void crt_limb16_fast_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    device const uint32_t *status_flag [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    crt_limb16_fast_u2_impl(C_rem, mu_A, nu_B, C_out, p, gid);
}

/* 2-column vectorized CRT for alpha=1, beta=0, RowMajor contiguous C with even N and
 * 16-byte aligned C_out (uchar2 coalesced reads + uint4 16B coalesced stores).
 * The final conversion retains two zero high words for the vector path. */
template <int Limbs>
inline uint2 crt_limb16_vec2_finish(
    thread const uint (&partial)[Limbs], float approx,
    constant ozaki_mtl_crt_params_t &p, int scale)
{
    uint16_t mag[Limbs];
    int sign = crt_runtime_digits<Limbs>(partial, approx, p, mag);
    auto m = crt_runtime_center<Limbs>(mag, sign, p);
    return u32x6_to_f64_rne_u2(m.sign, m.words[0], m.words[1], m.words[2], m.words[3], 0u, 0u, scale);
}

template <int Moduli, int Limbs>
inline void crt_limb16_fast_vec2_body(
    device const uchar2 *C_rem2,
    device const int32_t *mu_A,
    device const int2 *nu_B2,
    device uint4 *C_out4,
    constant ozaki_mtl_crt_params_t &p,
    int row, int col2, int n2)
{
    size_t ps2 = (size_t)p.M * (size_t)n2;
    size_t idx2 = (size_t)row * (size_t)n2 + (size_t)col2;
    uint2 partial[Limbs];
    #pragma unroll
    for (int k = 0; k < Limbs; ++k) partial[k] = uint2(0u);
    float2 approx = float2(0.0f);
    #pragma unroll
    for (int t = 0; t < Moduli; ++t) {
        uint2 res = uint2(C_rem2[(size_t)t * ps2 + idx2]);
        #pragma unroll
        for (int k = 0; k < Limbs; ++k) {
            partial[k] += res * uint(p.Mi_yi_limbs[t][k]);
        }
        approx = fma(float2(res), p.q_weight_f32[t], approx);
    }
    int mu = mu_A[row];
    int2 nu2 = nu_B2[col2];
    uint p0[Limbs];
    uint p1[Limbs];
    #pragma unroll
    for (int k = 0; k < Limbs; ++k) {
        p0[k] = partial[k].x;
        p1[k] = partial[k].y;
    }
    int sc0 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.x));
    int sc1 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.y));
    uint2 r0 = crt_limb16_vec2_finish<Limbs>(p0, approx.x, p, sc0);
    uint2 r1 = crt_limb16_vec2_finish<Limbs>(p1, approx.y, p, sc1);
    C_out4[idx2] = uint4(r0.x, r0.y, r1.x, r1.y);
}

inline void crt_limb16_fast_vec2_u2_impl(
    device const uint8_t *C_rem,
    device const int32_t *mu_A,
    device const int32_t *nu_B,
    device uint2 *C_out,
    constant ozaki_mtl_crt_params_t &p,
    uint2 gid)
{
    int col2 = (int)gid.x;
    int row = (int)gid.y;
    int n2 = p.N >> 1;
    if (row >= p.M || col2 >= n2) return;
    device const uchar2 *C_rem2 = reinterpret_cast<device const uchar2 *>(C_rem);
    device const int2 *nu_B2 = reinterpret_cast<device const int2 *>(nu_B);
    device uint4 *C_out4 = reinterpret_cast<device uint4 *>(C_out);
    if (p.s == 14 && p.M_nlimbs == 7) {
        crt_limb16_fast_vec2_body<14, 7>(C_rem2, mu_A, nu_B2, C_out4, p, row, col2, n2);
    } else if (p.s == 15 && p.M_nlimbs == 8) {
        crt_limb16_fast_vec2_body<15, 8>(C_rem2, mu_A, nu_B2, C_out4, p, row, col2, n2);
    } else if (p.s == 16 && p.M_nlimbs == 8) {
        crt_limb16_fast_vec2_body<16, 8>(C_rem2, mu_A, nu_B2, C_out4, p, row, col2, n2);
    } else {
        crt_limb16_fast_u2_impl(C_rem, mu_A, nu_B, C_out, p, uint2((uint)(col2 << 1), (uint)row));
        crt_limb16_fast_u2_impl(C_rem, mu_A, nu_B, C_out, p, uint2((uint)((col2 << 1) + 1), (uint)row));
    }
}

kernel void crt_limb16_fast_vec2_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    crt_limb16_fast_vec2_u2_impl(C_rem, mu_A, nu_B, C_out, p, gid);
}

kernel void crt_limb16_fast_vec2_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    device const uint32_t *status_flag [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    crt_limb16_fast_vec2_u2_impl(C_rem, mu_A, nu_B, C_out, p, gid);
}

/* ============================================================================
 * Compile-time Standard Moduli 4-Column Vectorized CRT (s=8..12, 14..18)
 * ============================================================================
 * Loads full 128B cache lines per SIMD group (uchar4 x 32 threads) from each
 * residue plane, uses exact compile-time CRT weights (eliminating constant-buffer
 * loads and register spills), and writes coalesced FP64 outputs per thread.
 * Dedicated per-s kernels omit unrelated branches and general fallbacks so
 * register pressure stays minimal for every s in {8, 9, 10, 11, 12, 14..18}. */


OZAKI_CRT_SPECIALIZE(8)
OZAKI_CRT_SPECIALIZE(9)
OZAKI_CRT_SPECIALIZE(10)
OZAKI_CRT_SPECIALIZE(11)
OZAKI_CRT_SPECIALIZE(12)
OZAKI_CRT_SPECIALIZE(14)
OZAKI_CRT_SPECIALIZE(15)
OZAKI_CRT_SPECIALIZE(16)
OZAKI_CRT_SPECIALIZE(17)
OZAKI_CRT_SPECIALIZE(18)
#undef OZAKI_CRT_SPECIALIZE

#include "ozaki_crt_kernel_wrappers.metal.h"

OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(8)
OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(9)
OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(10)
OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(11)
OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(12)
OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(14)
OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(15)
OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(16)
OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(17)
OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(18)
#undef OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS

/* ============================================================================
 * Dedicated Per-s Coalesced RowMajor const_vec4 Epilogue CRT (Full & Upper-Tri)
 * ============================================================================
 * Serves RowMajor (c_col_stride == 1, arbitrary c_row_stride >= N, N % 4 == 0)
 * for any alpha and any beta (beta == 0 never reads C_out).
 * Also serves ColMajor DGEMM (via C^T swap) and ColMajor lower DSYRK (via
 * RowMajor upper view where col >= row is strictly preserved and col < row is
 * never read or written). */

OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(8)
OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(9)
OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(10)
OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(11)
OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(12)
OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(14)
OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(15)
OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(16)
OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(17)
OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(18)
#undef OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS

/* ============================================================================
 * Ultra-Lean Zero-Spill Per-s const_vec4 Epilogue for alpha=+/-2^k, beta in {0,+1,-1}
 * ============================================================================
 * Eliminates the 4x inlined 12-limb general-alpha multiply and soft_f64_mul_u2
 * from the hot solver / am1_b1 / 4M-ZGEMM path (zero register spills, ~2x higher
 * occupancy and fast Apple10 compilation). Bit-exact vs general epilogue. */

OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(8)
OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(9)
OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(10)
OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(11)
OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(12)
OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(14)
OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(15)
OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(16)
OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(17)
OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(18)
#undef OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS

/* ============================================================================
 * Coalesced ColMajor Compile-Time Pow2 Epilogue CRT (s = 14..18)
 * ============================================================================
 * Serves unswapped tall-skinny ColMajor solver updates (e.g. update_strip / RP,
 * M=15360, N=1024, c_row_stride == 1, c_col_stride >= M, alpha=+-2^k, beta in {0,+-1}).
 * (4, 32, 1) threads read coalesced uchar4 from C_rem, run zero-spill
 *          compile-time pow2 CRT, store 32x16 tile into bank-free sh[16][33].
 * Store as 32 consecutive rows per SIMDgroup (256B coalesced C_out
 *          read + apply_beta_unit_u2 + 256B coalesced C_out write + out_nf check). */

OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(8)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(9)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(10)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(11)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(12)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(14)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(15)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(16)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(17)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(18)
#undef OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS

inline uint2 crt_scaled_product(
    device const uint8_t *rem, constant ozaki_mtl_crt_params_t &p,
    constant ozaki_mtl_crt_epilogue_t &ep, size_t index, int scale)
{
    if (p.s == 14 && p.M_nlimbs == 7) {
        auto m = crt_runtime_fixed<14, 7>(rem, p, index);
        return CrtPack<4>::alpha(m, scale, ep);
    }
    if (p.s == 16 && p.M_nlimbs == 8) {
        auto m = crt_runtime_fixed<16, 8>(rem, p, index);
        return CrtPack<4>::alpha(m, scale, ep);
    }
    return crt_limb16_general_epilogue_elem(rem, p, ep, index, scale);
}

// Apply the mask before any memory access to preserve the other triangle,
// including NaN payloads. Column-major lower DSYRK uses the upper view.
enum class CrtRegion { Full, Lower, Upper };

template <CrtRegion Region>
inline bool crt_scalar_epilogue(
    device const uint8_t *C_rem,
    device const int32_t *mu_A,
    device const int32_t *nu_B,
    device uint2 *C_out,
    constant ozaki_mtl_crt_params_t &p,
    constant ozaki_mtl_crt_epilogue_t &ep,
    uint2 gid)
{
    int col = (int)gid.x;
    int row = (int)gid.y;
    if (row >= p.M || col >= p.N) return false;
    if constexpr (Region == CrtRegion::Lower) { if (row < col) return false; }
    if constexpr (Region == CrtRegion::Upper) { if (col < row) return false; }
    size_t elem_idx = (size_t)row * (size_t)p.N + (size_t)col;
    int scale = -(mu_A[row] + nu_B[col]);
    uint2 p_val = crt_scaled_product(C_rem, p, ep, elem_idx, scale);
    size_t c_idx = (size_t)row * (size_t)ep.c_row_stride + (size_t)col * (size_t)ep.c_col_stride;
    uint2 out_val = (ep.beta_kind == 0) ? p_val : apply_beta_u2(p_val, C_out[c_idx], ep);
    C_out[c_idx] = out_val;
    return u2_is_nonfinite(out_val);
}

kernel void crt_limb16_epilogue_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    (void)crt_scalar_epilogue<CrtRegion::Full>(C_rem, mu_A, nu_B, C_out, p, ep, gid);
}

kernel void crt_limb16_epilogue_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    device const uint32_t *status_flag [[buffer(6)]],
    device atomic_uint *out_nf [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    if (crt_scalar_epilogue<CrtRegion::Full>(C_rem, mu_A, nu_B, C_out, p, ep, gid)) {
        atomic_store_explicit(out_nf, 1u, memory_order_relaxed);
    }
}

kernel void crt_limb16_epilogue_lower_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    device atomic_uint *out_nf [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (crt_scalar_epilogue<CrtRegion::Lower>(C_rem, mu_A, nu_B, C_out, p, ep, gid)) {
        atomic_store_explicit(out_nf, 1u, memory_order_relaxed);
    }
}

kernel void crt_limb16_epilogue_lower_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    device const uint32_t *status_flag [[buffer(6)]],
    device atomic_uint *out_nf [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    if (crt_scalar_epilogue<CrtRegion::Lower>(C_rem, mu_A, nu_B, C_out, p, ep, gid)) {
        atomic_store_explicit(out_nf, 1u, memory_order_relaxed);
    }
}

kernel void crt_limb16_epilogue_upper_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    device atomic_uint *out_nf [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (crt_scalar_epilogue<CrtRegion::Upper>(C_rem, mu_A, nu_B, C_out, p, ep, gid)) {
        atomic_store_explicit(out_nf, 1u, memory_order_relaxed);
    }
}

kernel void crt_limb16_epilogue_upper_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    device const uint32_t *status_flag [[buffer(6)]],
    device atomic_uint *out_nf [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    if (crt_scalar_epilogue<CrtRegion::Upper>(C_rem, mu_A, nu_B, C_out, p, ep, gid)) {
        atomic_store_explicit(out_nf, 1u, memory_order_relaxed);
    }
}

/* Pre-write non-finite scan for strided FP64 matrices (full M x N when dims.z == 0,
 * lower triangle row >= col when dims.z == 1, upper triangle col >= row when dims.z == 2).
 * Atomically sets bit 0 (1u) in status_flag if any active element is NaN/Inf. */
kernel void check_finite_lower_u2(
    device const uint2 *values [[buffer(0)]],
    device atomic_uint *status_flag [[buffer(1)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(2)]],
    constant uint4 &dims [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint m = dims.x;
    const uint n = dims.y;
    const uint tri_mode = dims.z;
    const bool rows_across = (ep.c_col_stride > ep.c_row_stride);
    const uint row = rows_across ? gid.x : gid.y;
    const uint col = rows_across ? gid.y : gid.x;
    if (row >= m || col >= n) return;
    if (tri_mode == 1u && row < col) return;
    if (tri_mode == 2u && col < row) return;
    uint2 bits = values[(size_t)row * (size_t)ep.c_row_stride + (size_t)col * (size_t)ep.c_col_stride];
    if ((bits.y & 0x7FF00000u) == 0x7FF00000u) {
        atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
    }
}

/* Vectorized unit-stride 128-column coalesced finiteness scan for RowMajor full M x N
 * (ep.c_col_stride == 1). 4x fewer threads, 256B coalesced bursts, 1 simd_any per 128 elems. */
kernel void check_finite_vec4_u2(
    device const uint2 *values [[buffer(0)]],
    device atomic_uint *status_flag [[buffer(1)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(2)]],
    constant uint4 &dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    const uint m = dims.x;
    const uint n = dims.y;
    const uint row = tgid.y * 4u + tid.y;
    const uint blk_col = tgid.x * 128u;
    bool bad = false;
    if (row < m) {
        device const uint2 *row_ptr = values + (size_t)row * (size_t)ep.c_row_stride;
        const uint c0 = blk_col + tid.x;
        if (blk_col + 127u < n) {
            uint2 b0 = row_ptr[c0 + 0u];
            uint2 b1 = row_ptr[c0 + 32u];
            uint2 b2 = row_ptr[c0 + 64u];
            uint2 b3 = row_ptr[c0 + 96u];
            bad = (((b0.y & 0x7FF00000u) == 0x7FF00000u) |
                   ((b1.y & 0x7FF00000u) == 0x7FF00000u) |
                   ((b2.y & 0x7FF00000u) == 0x7FF00000u) |
                   ((b3.y & 0x7FF00000u) == 0x7FF00000u));
        } else {
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                const uint c = c0 + (k << 5);
                if (c < n) {
                    uint2 b = row_ptr[c];
                    bad |= ((b.y & 0x7FF00000u) == 0x7FF00000u);
                }
            }
        }
    }
    if (simd_any(bad)) {
        if (simd_is_first()) {
            atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
        }
    }
}

/* Compact upper-triangular 128x128 vectorized finiteness scan for ColMajor lower DSYRK
 * viewed as RowMajor upper (ep.c_col_stride == 1, col >= row). Zero wasted threadgroups
 * on the strict lower (ColMajor strict upper) triangle, never reads col < row. */
kernel void check_finite_upper_vec4_u2(
    device const uint2 *values [[buffer(0)]],
    device atomic_uint *status_flag [[buffer(1)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(2)]],
    constant uint4 &dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    const uint n = dims.x;
    const uint2 blk = crt_upper_tri_block_xy(tgid.x);
    const uint row = blk.y * 128u + tgid.y * 4u + tid.y;
    const uint blk_col = blk.x * 128u;
    bool bad = false;
    if (row < n) {
        device const uint2 *row_ptr = values + (size_t)row * (size_t)ep.c_row_stride;
        const uint c0 = blk_col + tid.x;
        if (blk.x > blk.y && blk_col + 127u < n) {
            uint2 b0 = row_ptr[c0 + 0u];
            uint2 b1 = row_ptr[c0 + 32u];
            uint2 b2 = row_ptr[c0 + 64u];
            uint2 b3 = row_ptr[c0 + 96u];
            bad = (((b0.y & 0x7FF00000u) == 0x7FF00000u) |
                   ((b1.y & 0x7FF00000u) == 0x7FF00000u) |
                   ((b2.y & 0x7FF00000u) == 0x7FF00000u) |
                   ((b3.y & 0x7FF00000u) == 0x7FF00000u));
        } else {
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                const uint c = c0 + (k << 5);
                if (c >= row && c < n) {
                    uint2 b = row_ptr[c];
                    bad |= ((b.y & 0x7FF00000u) == 0x7FF00000u);
                }
            }
        }
    }
    if (simd_any(bad)) {
        if (simd_is_first()) {
            atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
        }
    }
}
