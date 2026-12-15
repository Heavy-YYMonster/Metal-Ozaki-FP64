#include "ozaki_metal_zgemm_shared.h"

#include "ozaki_crt_tables.metal.h"

#ifndef OZAKI_Z2M_CRT_LOW_S
#include "ozaki_z2m_encode.metal.h"
#endif

/* ============================================================================
 * Kernel 3: Exact LIMB16 Gaussian-CRT Inversion + Soft-FP64 Complex Epilogue
 * ============================================================================ */

#include "ozaki_crt_limbs.metal.h"

inline void z2m_limbs_mul_u16_c(
    constant const uint16_t *b, int nb, uint16_t factor,
    thread uint16_t *out, thread int *nout)
{
    for (int k = 0; k < OZAKI_MTL_Z2M_MAX_LIMBS; ++k) out[k] = 0u;
    if (nb == 0 || factor == 0u) {
        *nout = 0;
        return;
    }
    uint carry = 0u;
    int k = 0;
    for (; k < nb && k < OZAKI_MTL_Z2M_MAX_LIMBS; ++k) {
        uint prod = (uint)b[k] * (uint)factor + carry;
        out[k] = (uint16_t)(prod & 0xFFFFu);
        carry = prod >> 16;
    }
    while (carry != 0u && k < OZAKI_MTL_Z2M_MAX_LIMBS) {
        out[k++] = (uint16_t)(carry & 0xFFFFu);
        carry >>= 16;
    }
    *nout = trim_limbs(out, k);
}

#include "ozaki_crt_words.metal.h"

inline int z2m_mul_alpha_limbs(
    thread const uint16_t *mag, int nmag,
    constant const uint16_t *alpha_limbs, int na, thread uint16_t *prod)
{
    int max_p = nmag + na;
    for (int k = 0; k < max_p; ++k) prod[k] = 0u;

    for (int j = 0; j < na; ++j) {
        uint aj = (uint)alpha_limbs[j];
        if (aj == 0u) continue;
        uint carry = 0u;
        for (int i = 0; i < nmag; ++i) {
            uint val = (uint)prod[i + j] + (uint)mag[i] * aj + carry;
            prod[i + j] = (uint16_t)(val & 0xFFFFu);
            carry = val >> 16;
        }
        prod[nmag + j] = (uint16_t)carry;
    }
    return trim_limbs(prod, max_p);
}

inline uint2 z2m_limbs_mul_alpha_rne_u2(
    int z_sign, thread const uint16_t *mag, int nmag, int64_t scale64,
    int32_t alpha_kind, int32_t alpha_sign, int32_t alpha_exp2, int32_t alpha_nlimbs,
    constant const uint16_t *alpha_limbs,
    bool negate_alpha)
{
    nmag = trim_limbs(mag, nmag);
    if (nmag == 0 || alpha_kind == 0) {
        return uint2(0u, 0u);
    }
    int eff_alpha_sign = (alpha_sign ^ (negate_alpha ? 1 : 0)) & 1;
    if (alpha_kind == 1) {
        int res_sign = (z_sign ^ (negate_alpha ? 1 : 0)) & 1;
        return limbs_to_f64_rne_u2(res_sign, mag, nmag, clamp_f64_scale(scale64));
    }
    int res_sign = (z_sign ^ eff_alpha_sign) & 1;
    int total_scale = clamp_f64_scale(scale64 + (int64_t)alpha_exp2);
    if (alpha_kind == 2) {
        return limbs_to_f64_rne_u2(res_sign, mag, nmag, total_scale);
    }

    int na = alpha_nlimbs;
    if (na <= 0) return uint2(0u, 0u);
    if (na > 4) na = 4;
    if (nmag > OZAKI_MTL_Z2M_MAX_LIMBS) nmag = OZAKI_MTL_Z2M_MAX_LIMBS;

    uint16_t prod[OZAKI_MTL_Z2M_MAX_LIMBS + 4];
    int nprod = z2m_mul_alpha_limbs(mag, nmag, alpha_limbs, na, prod);
    return limbs_to_f64_rne_u2(res_sign, prod, nprod, total_scale);
}

enum { Z2M_ALPHA_PRODUCT_LIMBS = 14, Z2M_ALPHA_SUM_LIMBS = 18 };

inline int z2m_align_alpha_product(
    thread const uint16_t *src, int n, int64_t shift, thread uint16_t *dst)
{
    for (int i = 0; i < Z2M_ALPHA_SUM_LIMBS; ++i) dst[i] = 0u;
    if (shift <= -16 * n) {
        dst[0] = 1u;
        return 1;
    }
    if (shift >= 0) {
        int whole = (int)shift >> 4;
        int bits = (int)shift & 15;
        uint carry = 0u;
        for (int i = 0; i < n; ++i) {
            uint value = ((uint)src[i] << bits) | carry;
            dst[whole + i] = (uint16_t)value;
            carry = value >> 16;
        }
        if (carry) {
            dst[whole + n] = (uint16_t)carry;
            ++n;
        }
        return whole + n;
    }

    int cut = (int)-shift;
    int whole = cut >> 4;
    int bits = cut & 15;
    uint sticky = (uint)src[whole] & ((1u << bits) - 1u);
    for (int i = 0; i < whole; ++i) sticky |= src[i];
    for (int i = whole; i < n; ++i) {
        uint value = src[i];
        if (i + 1 < n) value |= (uint)src[i + 1] << 16;
        dst[i - whole] = (uint16_t)(value >> bits);
    }
    dst[0] |= (sticky != 0u);
    return trim_limbs(dst, n - whole);
}

inline uint2 z2m_limbs_mul_add_alpha_rne_u2(
    int sign1, thread const uint16_t *prod1, int n1,
    int sign2, thread const uint16_t *prod2, int n2, int64_t scale,
    constant const ozaki_mtl_z2m_epilogue_t &ep, bool negate_im_alpha)
{
    if (n1 == 0) {
        return z2m_limbs_mul_alpha_rne_u2(
            sign2, prod2, n2, scale, ep.alpha_im_kind, ep.alpha_im_sign,
            ep.alpha_im_exp2, ep.alpha_im_nlimbs, ep.alpha_im_limbs, negate_im_alpha);
    }
    if (n2 == 0) {
        return z2m_limbs_mul_alpha_rne_u2(
            sign1, prod1, n1, scale, ep.alpha_re_kind, ep.alpha_re_sign,
            ep.alpha_re_exp2, ep.alpha_re_nlimbs, ep.alpha_re_limbs, false);
    }
    /* The fixed 2M modulus product uses at most 10 limbs and alpha at most 4. */
    uint16_t wide1[Z2M_ALPHA_PRODUCT_LIMBS], wide2[Z2M_ALPHA_PRODUCT_LIMBS];
    if (ep.alpha_re_kind == 3) {
        n1 = z2m_mul_alpha_limbs(prod1, n1, ep.alpha_re_limbs, ep.alpha_re_nlimbs, wide1);
        prod1 = wide1;
    }
    if (ep.alpha_im_kind == 3) {
        n2 = z2m_mul_alpha_limbs(prod2, n2, ep.alpha_im_limbs, ep.alpha_im_nlimbs, wide2);
        prod2 = wide2;
    }
    sign1 ^= ep.alpha_re_sign;
    sign2 ^= ep.alpha_im_sign ^ (int)negate_im_alpha;
    int64_t real_exponent = ep.alpha_re_exp2;
    int64_t imag_exponent = ep.alpha_im_exp2;
    int64_t top1 = real_exponent + 16 * (n1 - 1) + 31 - (int)clz((uint)prod1[n1 - 1]);
    int64_t top2 = imag_exponent + 16 * (n2 - 1) + 31 - (int)clz((uint)prod2[n2 - 1]);
    int64_t top = top1 > top2 ? top1 : top2;
    int64_t bottom = real_exponent < imag_exponent ? real_exponent : imag_exponent;
    int64_t window_bottom = top - (16 * Z2M_ALPHA_SUM_LIMBS - 2);
    if (bottom < window_bottom) bottom = window_bottom;

    /* The top bit is reserved for carry. If a term is clipped, its leading
     * bit is at least 64 below top. The dominant term is exact and even in
     * window units, as are nearby binary64 midpoints. Jamming the tail
     * preserves the signed sum's side of each midpoint. */
    uint16_t aligned1[Z2M_ALPHA_SUM_LIMBS], aligned2[Z2M_ALPHA_SUM_LIMBS];
    n1 = z2m_align_alpha_product(prod1, n1, real_exponent - bottom, aligned1);
    n2 = z2m_align_alpha_product(prod2, n2, imag_exponent - bottom, aligned2);
    if (sign1 == sign2) {
        n1 = max(n1, n2);
        uint carry = 0u;
        for (int i = 0; i < n1; ++i) {
            uint sum = (uint)aligned1[i] + (uint)aligned2[i] + carry;
            aligned1[i] = (uint16_t)sum;
            carry = sum >> 16;
        }
        if (carry) {
            aligned1[n1] = (uint16_t)carry;
            ++n1;
        }
    } else if (limbs_cmp_tt(aligned1, n1, aligned2, n2) >= 0) {
        limbs_sub_tt(aligned1, n1, aligned2, n2, aligned1, &n1);
    } else {
        limbs_sub_tt(aligned2, n2, aligned1, n1, aligned1, &n1);
        sign1 = sign2;
    }
    return limbs_to_f64_rne_u2(sign1, aligned1, n1, clamp_f64_scale(scale + bottom));
}

// Products from 2M, 4M and Winograd all use the same staged beta*C0.
// Read C0 only when beta is active, preserving the order of each soft operation.
template <typename Epilogue>
inline void zgemm_store(device uint4 *C_out, constant Epilogue &ep,
                        uint row, uint col, uint2 p_re, uint2 p_im)
{
    const size_t c_idx = (size_t)row * (size_t)ep.c_row_stride + (size_t)col * (size_t)ep.c_col_stride;
    if (ep.beta_kind == 0) {
        C_out[c_idx] = uint4(p_re.x, p_re.y, p_im.x, p_im.y);
        return;
    }

    uint4 c0 = C_out[c_idx];
    uint2 c0_re = c0.xy;
    uint2 c0_im = c0.zw;
    uint2 out_re, out_im;

    if (ep.beta_kind == 1) {
        out_re = soft_f64_add_u2(p_re, c0_re);
        out_im = soft_f64_add_u2(p_im, c0_im);
    } else if (ep.beta_kind == 2) {
        out_re = soft_f64_add_u2(p_re, uint2(c0_re.x, c0_re.y ^ 0x80000000u));
        out_im = soft_f64_add_u2(p_im, uint2(c0_im.x, c0_im.y ^ 0x80000000u));
    } else if (ep.beta_kind == 3) {
        uint2 br = uint2(ep.beta_re_lo, ep.beta_re_hi);
        out_re = soft_f64_add_u2(p_re, soft_f64_mul_u2(br, c0_re));
        out_im = soft_f64_add_u2(p_im, soft_f64_mul_u2(br, c0_im));
    } else {
        uint2 br = uint2(ep.beta_re_lo, ep.beta_re_hi);
        uint2 bi = uint2(ep.beta_im_lo, ep.beta_im_hi);
        uint2 bi_c0i = soft_f64_mul_u2(bi, c0_im);
        uint2 d_re = soft_f64_add_u2(
            soft_f64_mul_u2(br, c0_re),
            uint2(bi_c0i.x, bi_c0i.y ^ 0x80000000u));
        uint2 d_im = soft_f64_add_u2(
            soft_f64_mul_u2(br, c0_im),
            soft_f64_mul_u2(bi, c0_re));
        out_re = soft_f64_add_u2(p_re, d_re);
        out_im = soft_f64_add_u2(p_im, d_im);
    }

    C_out[c_idx] = uint4(out_re.x, out_re.y, out_im.x, out_im.y);
}

#ifndef OZAKI_Z2M_CRT_LOW_S

inline void z2m_crt_limb16_finish(
    thread const uint (&partial)[OZAKI_MTL_Z2M_MAX_LIMBS],
    float approx,
    constant ozaki_mtl_z2m_crt_params_t &p,
    thread uint16_t (&mag)[OZAKI_MTL_Z2M_MAX_LIMBS],
    thread int &sign,
    thread int &nmag)
{
    uint16_t Y[OZAKI_MTL_Z2M_MAX_LIMBS];
    for (int k = 0; k < OZAKI_MTL_Z2M_MAX_LIMBS; ++k) Y[k] = 0u;
    uint carry = 0u;
    int nY = p.M_nlimbs;
    for (int k = 0; k < nY; ++k) {
        uint val = partial[k] + carry;
        Y[k] = (uint16_t)(val & 0xFFFFu);
        carry = val >> 16;
    }
    while (carry != 0u && nY < OZAKI_MTL_Z2M_MAX_LIMBS) {
        Y[nY++] = (uint16_t)(carry & 0xFFFFu);
        carry >>= 16;
    }
    nY = trim_limbs(Y, nY);

    int q = (int)floor(approx + 0.5f);
    if (q < 0) q = 0;

    uint16_t Q[OZAKI_MTL_Z2M_MAX_LIMBS];
    int nQ = 0;
    z2m_limbs_mul_u16_c(p.M_limbs, p.M_nlimbs, (uint16_t)q, Q, &nQ);

    for (int k = 0; k < OZAKI_MTL_Z2M_MAX_LIMBS; ++k) mag[k] = 0u;
    if (limbs_cmp_tt(Y, nY, Q, nQ) >= 0) {
        sign = 0;
        limbs_sub_tt(Y, nY, Q, nQ, mag, &nmag);
    } else {
        sign = 1;
        limbs_sub_tt(Q, nQ, Y, nY, mag, &nmag);
    }

    if (limbs_cmp(mag, nmag, p.M_half_limbs, p.M_half_nlimbs) > 0) {
        limbs_sub_ct(p.M_limbs, p.M_nlimbs, mag, nmag, mag, &nmag);
        sign ^= 1;
    }
    if (nmag == 0) sign = 0;
}

// One pair of conjugate remainders gives the real and imaginary CRT
// accumulations for a single output element in all dynamic-modulus kernels.
struct Z2mResidues {
    uint real[OZAKI_MTL_Z2M_MAX_LIMBS];
    uint imag[OZAKI_MTL_Z2M_MAX_LIMBS];
    float qr, qi;
};

inline void z2m_accumulate_dynamic(
    thread Z2mResidues &sum, constant ozaki_mtl_z2m_crt_params_t &p, int t, uint cp, uint cm)
{
    const uint mt = p.m[t], recip = mod_reciprocal.value[mt];
    const uint cr = reduce_u32(p.inv2[t]  * (cp + cm), mt, recip);
    const uint ci = reduce_u32(p.inv2r[t] * (cp + mt - cm), mt, recip);
    for (int k = 0; k < p.Mi_yi_nlimbs[t]; ++k) {
        const uint weight = (uint)p.Mi_yi_limbs[t][k];
        sum.real[k] += cr * weight;
        sum.imag[k] += ci * weight;
    }
    const float qw = p.q_weight_f32[t];
    sum.qr = fma((float)cr, qw, sum.qr);
    sum.qi = fma((float)ci, qw, sum.qi);
}

inline void z2m_store_dynamic(
    thread const Z2mResidues &sum, constant ozaki_mtl_z2m_crt_params_t &p,
    device const int32_t *mu_A, device const int32_t *nu_B, device uint4 *C_out,
    constant ozaki_mtl_z2m_epilogue_t &ep, int row, int col)
{
    uint16_t mag_r[OZAKI_MTL_Z2M_MAX_LIMBS];
    uint16_t mag_i[OZAKI_MTL_Z2M_MAX_LIMBS];
    int sign_r = 0, nmag_r = 0;
    int sign_i = 0, nmag_i = 0;
    z2m_crt_limb16_finish(sum.real, sum.qr, p, mag_r, sign_r, nmag_r);
    z2m_crt_limb16_finish(sum.imag, sum.qi, p, mag_i, sign_i, nmag_i);

    int64_t scale64 = -((int64_t)mu_A[row] + (int64_t)nu_B[col]);

    /* Complex P = alpha * Q */
    bool has_ar = (ep.alpha_re_kind != 0);
    bool has_ai = (ep.alpha_im_kind != 0);
    uint2 p_re, p_im;
    if (!has_ar && !has_ai) {
        p_re = uint2(0u, 0u);
        p_im = uint2(0u, 0u);
    } else if (has_ar && !has_ai) {
        p_re = z2m_limbs_mul_alpha_rne_u2(
            sign_r, mag_r, nmag_r, scale64,
            ep.alpha_re_kind, ep.alpha_re_sign, ep.alpha_re_exp2, ep.alpha_re_nlimbs, ep.alpha_re_limbs, false);
        p_im = z2m_limbs_mul_alpha_rne_u2(
            sign_i, mag_i, nmag_i, scale64,
            ep.alpha_re_kind, ep.alpha_re_sign, ep.alpha_re_exp2, ep.alpha_re_nlimbs, ep.alpha_re_limbs, false);
    } else if (!has_ar && has_ai) {
        p_re = z2m_limbs_mul_alpha_rne_u2(
            sign_i, mag_i, nmag_i, scale64,
            ep.alpha_im_kind, ep.alpha_im_sign, ep.alpha_im_exp2, ep.alpha_im_nlimbs, ep.alpha_im_limbs, true);
        p_im = z2m_limbs_mul_alpha_rne_u2(
            sign_r, mag_r, nmag_r, scale64,
            ep.alpha_im_kind, ep.alpha_im_sign, ep.alpha_im_exp2, ep.alpha_im_nlimbs, ep.alpha_im_limbs, false);
    } else {
        p_re = z2m_limbs_mul_add_alpha_rne_u2(
            sign_r, mag_r, nmag_r, sign_i, mag_i, nmag_i, scale64, ep, true);
        p_im = z2m_limbs_mul_add_alpha_rne_u2(
            sign_i, mag_i, nmag_i, sign_r, mag_r, nmag_r, scale64, ep, false);
    }

    zgemm_store(C_out, ep, row, col, p_re, p_im);
}

inline void crt_limb16_z2m_epilogue_u2_impl(
    device const uint8_t *C_rem,
    device const int32_t *mu_A,
    device const int32_t *nu_B,
    device uint4 *C_out,
    constant ozaki_mtl_z2m_crt_params_t &p,
    constant ozaki_mtl_z2m_epilogue_t &ep,
    uint2 gid)
{
    int col = (int)gid.x;
    int row = (int)gid.y;
    if (row >= p.M || col >= p.N) return;

    size_t plane_stride = (size_t)p.M * (size_t)p.N;
    size_t elem_idx = (size_t)row * (size_t)p.N + (size_t)col;

    Z2mResidues sum{};
    for (int t = 0; t < p.s; ++t) {
        const uint cp = C_rem[(size_t)(2 * t)     * plane_stride + elem_idx];
        const uint cm = C_rem[(size_t)(2 * t + 1) * plane_stride + elem_idx];
        z2m_accumulate_dynamic(sum, p, t, cp, cm);
    }
    z2m_store_dynamic(sum, p, mu_A, nu_B, C_out, ep, row, col);
}

/* Guarded production Z2M CRT + epilogue kernel: skips immediately on non-finite,
 * ambiguous, or imbalanced status_flag (leaving C_out 100% untouched). */
kernel void crt_limb16_z2m_epilogue_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    device const uint32_t *status_flag [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    crt_limb16_z2m_epilogue_u2_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid);
}

/* Unguarded variant for host-resolved or direct unit-test dispatches. */
kernel void crt_limb16_z2m_epilogue_unguarded_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint4 *C_out [[buffer(3)]],
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    crt_limb16_z2m_epilogue_u2_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid);
}

#endif /* !OZAKI_Z2M_CRT_LOW_S */

/* ============================================================================
 * Kernel 3b: Absorbed-Weight Zero-Mulhi Compile-Time Specialized 2M CRT (s=15,16,18)
 * ============================================================================
 * Absorbs inv2[t] and inv2r[t] directly into compile-time CRT weights:
 *   W_re[t] = ((inv2[t]  * y_t) mod m_t) * M_t
 *   W_im[t] = ((inv2r[t] * y_t) mod m_t) * M_t
 * so the inner loop uses ONLY unreduced spm = cp + cm and dpm = cp + m_t - cm
 * with ZERO mulhi, ZERO multiply reductions, ZERO constant-buffer loads, and
 * ZERO MAX_LIMBS=16 stack spills! */

inline void u32x5_mul_mant(
    uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t m4,
    int32_t alpha_kind, int32_t alpha_nlimbs, constant const uint16_t *alpha_limbs,
    thread uint32_t &w0, thread uint32_t &w1, thread uint32_t &w2, thread uint32_t &w3,
    thread uint32_t &w4, thread uint32_t &w5, thread uint32_t &w6)
{
    if (alpha_kind != 3) {
        w0 = m0; w1 = m1; w2 = m2; w3 = m3; w4 = m4; w5 = 0u; w6 = 0u;
        return;
    }
    uint32_t al0 = (uint32_t)alpha_limbs[0];
    uint32_t al1 = (alpha_nlimbs > 1) ? (uint32_t)alpha_limbs[1] : 0u;
    uint32_t al2 = (alpha_nlimbs > 2) ? (uint32_t)alpha_limbs[2] : 0u;
    uint32_t al3 = (alpha_nlimbs > 3) ? (uint32_t)alpha_limbs[3] : 0u;
    uint32_t a0 = al0 | (al1 << 16);
    uint32_t a1 = al2 | (al3 << 16);

    uint64_t t0 = (uint64_t)m0 * (uint64_t)a0;
    w0 = (uint32_t)t0;
    uint64_t t1 = (uint64_t)m1 * (uint64_t)a0 + (t0 >> 32);
    uint32_t r1 = (uint32_t)t1;
    uint64_t t2 = (uint64_t)m2 * (uint64_t)a0 + (t1 >> 32);
    uint32_t r2 = (uint32_t)t2;
    uint64_t t3 = (uint64_t)m3 * (uint64_t)a0 + (t2 >> 32);
    uint32_t r3 = (uint32_t)t3;
    uint64_t t4 = (uint64_t)m4 * (uint64_t)a0 + (t3 >> 32);
    uint32_t r4 = (uint32_t)t4;
    uint32_t r5 = (uint32_t)(t4 >> 32);

    uint64_t u1 = (uint64_t)r1 + (uint64_t)m0 * (uint64_t)a1;
    w1 = (uint32_t)u1;
    uint64_t u2 = (uint64_t)r2 + (uint64_t)m1 * (uint64_t)a1 + (u1 >> 32);
    w2 = (uint32_t)u2;
    uint64_t u3 = (uint64_t)r3 + (uint64_t)m2 * (uint64_t)a1 + (u2 >> 32);
    w3 = (uint32_t)u3;
    uint64_t u4 = (uint64_t)r4 + (uint64_t)m3 * (uint64_t)a1 + (u3 >> 32);
    w4 = (uint32_t)u4;
    uint64_t u5 = (uint64_t)r5 + (uint64_t)m4 * (uint64_t)a1 + (u4 >> 32);
    w5 = (uint32_t)u5;
    w6 = (uint32_t)(u5 >> 32);
}

inline void z2m_shl_u32x7_to_8(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5, uint32_t w6,
    uint sh,
    thread uint32_t &a0, thread uint32_t &a1, thread uint32_t &a2, thread uint32_t &a3,
    thread uint32_t &a4, thread uint32_t &a5, thread uint32_t &a6, thread uint32_t &a7)
{
    if (sh == 0u) {
        a0 = w0; a1 = w1; a2 = w2; a3 = w3; a4 = w4; a5 = w5; a6 = w6; a7 = 0u;
    } else if (sh == 32u) {
        a0 = 0u; a1 = w0; a2 = w1; a3 = w2; a4 = w3; a5 = w4; a6 = w5; a7 = w6;
    } else {
        uint rsh = 32u - sh;
        a0 = w0 << sh;
        a1 = (w1 << sh) | (w0 >> rsh);
        a2 = (w2 << sh) | (w1 >> rsh);
        a3 = (w3 << sh) | (w2 >> rsh);
        a4 = (w4 << sh) | (w3 >> rsh);
        a5 = (w5 << sh) | (w4 >> rsh);
        a6 = (w6 << sh) | (w5 >> rsh);
        a7 = w6 >> rsh;
    }
}

/* Zero-stack-array exact single-rounding pure-real/pure-imag alpha*Q. */
inline uint2 u32x5_mul_alpha_rne_u2(
    int z_sign, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t m4,
    int64_t scale64,
    int32_t alpha_kind, int32_t alpha_sign, int32_t alpha_exp2, int32_t alpha_nlimbs,
    constant const uint16_t *alpha_limbs, bool negate_alpha)
{
    if ((m0 | m1 | m2 | m3 | m4) == 0u || alpha_kind == 0) {
        return uint2(0u, 0u);
    }
    int eff_alpha_sign = (alpha_sign ^ (negate_alpha ? 1 : 0)) & 1;
    if (alpha_kind == 1) {
        int res_sign = (z_sign ^ (negate_alpha ? 1 : 0)) & 1;
        return u32x5_to_f64_rne_u2(res_sign, m0, m1, m2, m3, m4, clamp_f64_scale(scale64));
    }
    int res_sign = (z_sign ^ eff_alpha_sign) & 1;
    int total_scale = clamp_f64_scale(scale64 + (int64_t)alpha_exp2);
    if (alpha_kind == 2) {
        return u32x5_to_f64_rne_u2(res_sign, m0, m1, m2, m3, m4, total_scale);
    }
    if (alpha_nlimbs <= 0) return uint2(0u, 0u);

    uint32_t w0, w1, w2, w3, w4, w5, w6;
    u32x5_mul_mant(m0, m1, m2, m3, m4, alpha_kind, alpha_nlimbs, alpha_limbs,
                       w0, w1, w2, w3, w4, w5, w6);
    return u32x7_to_f64_rne_u2(res_sign, w0, w1, w2, w3, w4, w5, w6, total_scale);
}

/* Zero-stack-array exact single-rounding complex alpha*Q when |alpha_re_exp2 - alpha_im_exp2| <= 32. */
inline uint2 u32x5_mul_add_close_alpha_rne_u2(
    int sign1, uint32_t m1_0, uint32_t m1_1, uint32_t m1_2, uint32_t m1_3, uint32_t m1_4,
    int sign2, uint32_t m2_0, uint32_t m2_1, uint32_t m2_2, uint32_t m2_3, uint32_t m2_4,
    int64_t scale64, constant const ozaki_mtl_z2m_epilogue_t &ep, bool negate_im_alpha)
{
    bool z1_zero = ((m1_0 | m1_1 | m1_2 | m1_3 | m1_4) == 0u);
    bool z2_zero = ((m2_0 | m2_1 | m2_2 | m2_3 | m2_4) == 0u);
    if (z1_zero) {
        return u32x5_mul_alpha_rne_u2(
            sign2, m2_0, m2_1, m2_2, m2_3, m2_4, scale64,
            ep.alpha_im_kind, ep.alpha_im_sign, ep.alpha_im_exp2, ep.alpha_im_nlimbs, ep.alpha_im_limbs, negate_im_alpha);
    }
    if (z2_zero) {
        return u32x5_mul_alpha_rne_u2(
            sign1, m1_0, m1_1, m1_2, m1_3, m1_4, scale64,
            ep.alpha_re_kind, ep.alpha_re_sign, ep.alpha_re_exp2, ep.alpha_re_nlimbs, ep.alpha_re_limbs, false);
    }

    uint32_t w0, w1, w2, w3, w4, w5, w6;
    uint32_t v0, v1, v2, v3, v4, v5, v6;
    u32x5_mul_mant(m1_0, m1_1, m1_2, m1_3, m1_4, ep.alpha_re_kind, ep.alpha_re_nlimbs, ep.alpha_re_limbs,
                       w0, w1, w2, w3, w4, w5, w6);
    u32x5_mul_mant(m2_0, m2_1, m2_2, m2_3, m2_4, ep.alpha_im_kind, ep.alpha_im_nlimbs, ep.alpha_im_limbs,
                       v0, v1, v2, v3, v4, v5, v6);

    int s1 = (sign1 ^ ep.alpha_re_sign) & 1;
    int s2 = (sign2 ^ ep.alpha_im_sign ^ (negate_im_alpha ? 1 : 0)) & 1;
    int64_t real_exponent = (int64_t)ep.alpha_re_exp2;
    int64_t imag_exponent = (int64_t)ep.alpha_im_exp2;
    int64_t bottom = (real_exponent < imag_exponent) ? real_exponent : imag_exponent;
    uint sh1 = (uint)(real_exponent - bottom);
    uint sh2 = (uint)(imag_exponent - bottom);

    uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
    uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
    z2m_shl_u32x7_to_8(w0, w1, w2, w3, w4, w5, w6, sh1, a0, a1, a2, a3, a4, a5, a6, a7);
    z2m_shl_u32x7_to_8(v0, v1, v2, v3, v4, v5, v6, sh2, b0, b1, b2, b3, b4, b5, b6, b7);

    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    int res_sign = s1;
    if (s1 == s2) {
        uint64_t c = (uint64_t)a0 + (uint64_t)b0; r0 = (uint32_t)c;
        c = (uint64_t)a1 + (uint64_t)b1 + (c >> 32); r1 = (uint32_t)c;
        c = (uint64_t)a2 + (uint64_t)b2 + (c >> 32); r2 = (uint32_t)c;
        c = (uint64_t)a3 + (uint64_t)b3 + (c >> 32); r3 = (uint32_t)c;
        c = (uint64_t)a4 + (uint64_t)b4 + (c >> 32); r4 = (uint32_t)c;
        c = (uint64_t)a5 + (uint64_t)b5 + (c >> 32); r5 = (uint32_t)c;
        c = (uint64_t)a6 + (uint64_t)b6 + (c >> 32); r6 = (uint32_t)c;
        r7 = a7 + b7 + (uint32_t)(c >> 32);
    } else {
        bool a_ge_b = (a7 != b7) ? (a7 > b7)
                    : ((a6 != b6) ? (a6 > b6)
                    : ((a5 != b5) ? (a5 > b5)
                    : ((a4 != b4) ? (a4 > b4)
                    : ((a3 != b3) ? (a3 > b3)
                    : ((a2 != b2) ? (a2 > b2)
                    : ((a1 != b1) ? (a1 > b1) : (a0 >= b0)))))));
        if (a_ge_b) {
            uint64_t d = (uint64_t)a0 - (uint64_t)b0; r0 = (uint32_t)d;
            d = (uint64_t)a1 - (uint64_t)b1 - (d >> 63); r1 = (uint32_t)d;
            d = (uint64_t)a2 - (uint64_t)b2 - (d >> 63); r2 = (uint32_t)d;
            d = (uint64_t)a3 - (uint64_t)b3 - (d >> 63); r3 = (uint32_t)d;
            d = (uint64_t)a4 - (uint64_t)b4 - (d >> 63); r4 = (uint32_t)d;
            d = (uint64_t)a5 - (uint64_t)b5 - (d >> 63); r5 = (uint32_t)d;
            d = (uint64_t)a6 - (uint64_t)b6 - (d >> 63); r6 = (uint32_t)d;
            r7 = a7 - b7 - (uint32_t)(d >> 63);
            res_sign = s1;
        } else {
            uint64_t d = (uint64_t)b0 - (uint64_t)a0; r0 = (uint32_t)d;
            d = (uint64_t)b1 - (uint64_t)a1 - (d >> 63); r1 = (uint32_t)d;
            d = (uint64_t)b2 - (uint64_t)a2 - (d >> 63); r2 = (uint32_t)d;
            d = (uint64_t)b3 - (uint64_t)a3 - (d >> 63); r3 = (uint32_t)d;
            d = (uint64_t)b4 - (uint64_t)a4 - (d >> 63); r4 = (uint32_t)d;
            d = (uint64_t)b5 - (uint64_t)a5 - (d >> 63); r5 = (uint32_t)d;
            d = (uint64_t)b6 - (uint64_t)a6 - (d >> 63); r6 = (uint32_t)d;
            r7 = b7 - a7 - (uint32_t)(d >> 63);
            res_sign = s2;
        }
    }
    return u32x8_to_f64_rne_u2(
        res_sign, r0, r1, r2, r3, r4, r5, r6, r7, clamp_f64_scale(scale64 + bottom));
}

#ifdef OZAKI_Z2M_CRT_LOW_S
static_assert(OZAKI_Z2M_CRT_LOW_S >= 8 && OZAKI_Z2M_CRT_LOW_S <= 14, "unsupported low-s specialization");
#endif

#include "ozaki_crt_reconstruction.metal.h"

template <int Limbs>
inline uint2 z2m_crt_pack(thread const CrtMagnitude<Limbs> &magnitude, int sign, int scale) {
    constexpr int words = CrtMagnitude<Limbs>::word_count;
    if constexpr (words <= 3) {
        return u32x3_to_f64_rne_u2(sign, crt_word<0>(magnitude), crt_word<1>(magnitude),
                                     crt_word<2>(magnitude), scale);
    } else if constexpr (words == 4) {
        return u32x4_to_f64_rne_u2(sign, crt_word<0>(magnitude), crt_word<1>(magnitude),
                                     crt_word<2>(magnitude), crt_word<3>(magnitude), scale);
    } else {
        return u32x5_to_f64_rne_u2(sign, crt_word<0>(magnitude), crt_word<1>(magnitude),
                                     crt_word<2>(magnitude), crt_word<3>(magnitude),
                                     crt_word<4>(magnitude), scale);
    }
}

template <typename Tables, int Lane, typename Partial>
inline uint2 z2m_crt_finish(thread const Partial (&partial)[Tables::limbs], float approx, int scale) {
    auto magnitude = crt_reduce<Tables, Lane>(partial, approx);
    return z2m_crt_pack(magnitude, magnitude.sign, scale);
}

template <typename Tables, int Limb, typename Partial>
inline void z2m_crt_accumulate_limbs(
    thread Partial (&pre)[Tables::limbs], thread Partial (&pim)[Tables::limbs],
    Partial sum, Partial diff, int t)
{
    pre[Limb] += sum * Tables::template weight<Limb>(t);
    pim[Limb] += diff * Tables::template weight_im<Limb>(t);
    if constexpr (Limb + 1 < Tables::limbs) {
        z2m_crt_accumulate_limbs<Tables, Limb + 1>(pre, pim, sum, diff, t);
    }
}

template <typename Tables, typename Partial, typename Approx>
inline void z2m_crt_accumulate_pair(
    thread Partial (&pre)[Tables::limbs], thread Partial (&pim)[Tables::limbs],
    thread Approx &apre, thread Approx &apim, Partial cp, Partial cm, int t)
{
    Partial sum = cp + cm;
    Partial diff = cp + uint(kZ2mEncMi18[t]) - cm;
    z2m_crt_accumulate_limbs<Tables, 0>(pre, pim, sum, diff, t);
    apre = fma(Approx(sum), Tables::quotient_weight(t), apre);
    apim = fma(Approx(diff), Tables::quotient_im(t), apim);
}

template <typename Tables, typename Residue, typename Partial, typename Approx>
inline void z2m_crt_accumulate(
    device const Residue *remainders, size_t plane_stride, size_t index,
    thread Partial (&pre)[Tables::limbs], thread Partial (&pim)[Tables::limbs],
    thread Approx &apre, thread Approx &apim)
{
    #pragma unroll
    for (int t = 0; t < Tables::moduli; ++t) {
        Partial cp = Partial(remainders[(size_t)(2 * t)     * plane_stride + index]);
        Partial cm = Partial(remainders[(size_t)(2 * t + 1) * plane_stride + index]);
        z2m_crt_accumulate_pair<Tables>(pre, pim, apre, apim, cp, cm, t);
    }
}

/* Fast 2-column RowMajor CRT for alpha=(1,0), beta=(0,0) and even N.
 * Each lane of the uchar2 load reconstructs one complex result. */
template <typename Tables>
inline void crt_limb16_z2m_fast_vec2_impl(
    device const uint8_t *C_rem, device const int32_t *mu_A, device const int32_t *nu_B,
    device uint4 *C_out, constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    uint2 gid)
{
    int col2 = (int)gid.x;
    int row  = (int)gid.y;
    int n2   = p.N >> 1;
    if (row >= p.M || col2 >= n2) return;

    device const uchar2 *C_rem2 = reinterpret_cast<device const uchar2 *>(C_rem);
    device const int2   *nu_B2  = reinterpret_cast<device const int2 *>(nu_B);
    size_t ps2  = (size_t)p.M * (size_t)n2;
    size_t idx2 = (size_t)row * (size_t)n2 + (size_t)col2;

    uint2 pre[Tables::limbs] = {};
    uint2 pim[Tables::limbs] = {};
    float2 apre = float2(0.0f), apim = float2(0.0f);
    z2m_crt_accumulate<Tables>(C_rem2, ps2, idx2, pre, pim, apre, apim);

    int mu = mu_A[row];
    int2 nu2 = nu_B2[col2];
    int sc0 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.x));
    int sc1 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu2.y));
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)(col2 << 1);

    uint2 r0_re = z2m_crt_finish<Tables, 0>(pre, apre.x, sc0);
    uint2 r0_im = z2m_crt_finish<Tables, 0>(pim, apim.x, sc0);
    C_out[c_base] = uint4(r0_re.x, r0_re.y, r0_im.x, r0_im.y);

    uint2 r1_re = z2m_crt_finish<Tables, 1>(pre, apre.y, sc1);
    uint2 r1_im = z2m_crt_finish<Tables, 1>(pim, apim.y, sc1);
    C_out[c_base + 1u] = uint4(r1_re.x, r1_re.y, r1_im.x, r1_im.y);
}

/* Shared specialized epilogue tail (general alpha/beta/strides) taking scalar-register (m0..m4, sign). */
inline void z2m_apply_epilogue_u32x5_write(
    int sign_r, uint32_t mr0, uint32_t mr1, uint32_t mr2, uint32_t mr3, uint32_t mr4,
    int sign_i, uint32_t mi0, uint32_t mi1, uint32_t mi2, uint32_t mi3, uint32_t mi4,
    int64_t scale64, int row, int col,
    device uint4 *C_out, constant ozaki_mtl_z2m_epilogue_t &ep)
{
    bool has_ar = (ep.alpha_re_kind != 0);
    bool has_ai = (ep.alpha_im_kind != 0);
    uint2 p_re, p_im;
    if (!has_ar && !has_ai) {
        p_re = uint2(0u, 0u);
        p_im = uint2(0u, 0u);
    } else if (has_ar && !has_ai) {
        p_re = u32x5_mul_alpha_rne_u2(
            sign_r, mr0, mr1, mr2, mr3, mr4, scale64,
            ep.alpha_re_kind, ep.alpha_re_sign, ep.alpha_re_exp2, ep.alpha_re_nlimbs, ep.alpha_re_limbs, false);
        p_im = u32x5_mul_alpha_rne_u2(
            sign_i, mi0, mi1, mi2, mi3, mi4, scale64,
            ep.alpha_re_kind, ep.alpha_re_sign, ep.alpha_re_exp2, ep.alpha_re_nlimbs, ep.alpha_re_limbs, false);
    } else if (!has_ar && has_ai) {
        p_re = u32x5_mul_alpha_rne_u2(
            sign_i, mi0, mi1, mi2, mi3, mi4, scale64,
            ep.alpha_im_kind, ep.alpha_im_sign, ep.alpha_im_exp2, ep.alpha_im_nlimbs, ep.alpha_im_limbs, true);
        p_im = u32x5_mul_alpha_rne_u2(
            sign_r, mr0, mr1, mr2, mr3, mr4, scale64,
            ep.alpha_im_kind, ep.alpha_im_sign, ep.alpha_im_exp2, ep.alpha_im_nlimbs, ep.alpha_im_limbs, false);
    } else {
        p_re = u32x5_mul_add_close_alpha_rne_u2(
            sign_r, mr0, mr1, mr2, mr3, mr4, sign_i, mi0, mi1, mi2, mi3, mi4, scale64, ep, true);
        p_im = u32x5_mul_add_close_alpha_rne_u2(
            sign_i, mi0, mi1, mi2, mi3, mi4, sign_r, mr0, mr1, mr2, mr3, mr4, scale64, ep, false);
    }

    zgemm_store(C_out, ep, row, col, p_re, p_im);
}

template <typename Tables>
inline void crt_limb16_z2m_epilogue_impl(
    device const uint8_t *C_rem, device const int32_t *mu_A, device const int32_t *nu_B,
    device uint4 *C_out, constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    uint2 gid)
{
    int col = (int)gid.x, row = (int)gid.y;
    if (row >= p.M || col >= p.N) return;
    size_t ps = (size_t)p.M * (size_t)p.N;
    size_t idx = (size_t)row * (size_t)p.N + (size_t)col;
    uint pre[Tables::limbs] = {};
    uint pim[Tables::limbs] = {};
    float apre = 0.0f, apim = 0.0f;
    z2m_crt_accumulate<Tables>(C_rem, ps, idx, pre, pim, apre, apim);

    auto re = crt_reduce<Tables, 0>(pre, apre);
    auto im = crt_reduce<Tables, 0>(pim, apim);
    int64_t scale64 = -((int64_t)mu_A[row] + (int64_t)nu_B[col]);
    z2m_apply_epilogue_u32x5_write(
        re.sign, crt_word<0>(re), crt_word<1>(re), crt_word<2>(re),
        crt_word<3>(re), crt_word<4>(re),
        im.sign, crt_word<0>(im), crt_word<1>(im), crt_word<2>(im),
        crt_word<3>(im), crt_word<4>(im),
        scale64, row, col, C_out, ep);
}

#ifndef OZAKI_Z2M_CRT_LOW_S

/* ============================================================================
 * Kernel 4: GPU 4M Complex Deinterleave (Direct + Tiled Transpose) & Epilogue
 * ============================================================================ */

kernel void z4m_deinterleave_direct_u2(
    device const uint4 *src [[buffer(0)]],
    device uint2 *out_re [[buffer(1)]],
    device uint2 *out_im [[buffer(2)]],
    device atomic_uint *status_flag [[buffer(3)]],
    constant ozaki_mtl_z4m_deint_params_t &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    uint c = gid.x;
    uint r = gid.y;
    bool valid = (r < p.out_rows && c < p.out_cols);
    bool nonfin = false;
    uint nz = 0u;
    if (valid) {
        uint4 z = src[(size_t)r * (size_t)p.in_row_stride + (size_t)c * (size_t)p.in_col_stride];
        nonfin = ((z.y & 0x7FF00000u) == 0x7FF00000u) || ((z.w & 0x7FF00000u) == 0x7FF00000u);
        if ((z.x | (z.y & 0x7FFFFFFFu)) != 0u) nz |= p.nz_re_bit;
        if ((z.z | (z.w & 0x7FFFFFFFu)) != 0u) nz |= p.nz_im_bit;
        uint conj_mask = (p.conj_flag != 0u) ? 0x80000000u : 0u;
        size_t dst = (size_t)r * (size_t)p.out_cols + (size_t)c;
        out_re[dst] = z.xy;
        out_im[dst] = uint2(z.z, z.w ^ conj_mask);
    }
    bool any_nf = simd_any(nonfin);
    uint any_nz = simd_or(nz);
    if (simd_lane == 0u) {
        if (any_nf) atomic_fetch_or_explicit(status_flag, OZ_ZFLAG_NONFINITE, memory_order_relaxed);
        if (any_nz != 0u) atomic_fetch_or_explicit(status_flag + 1, any_nz, memory_order_relaxed);
    }
}

kernel void z4m_deinterleave_trans_u2(
    device const uint4 *src [[buffer(0)]],
    device uint2 *out_re [[buffer(1)]],
    device uint2 *out_im [[buffer(2)]],
    device atomic_uint *status_flag [[buffer(3)]],
    constant ozaki_mtl_z4m_deint_params_t &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    uint gx = (p.out_cols + 15u) >> 4;
    uint gy = (p.out_rows + 15u) >> 4;
    uint linear = tgid.y * gx + tgid.x;
    uint group_w = 4u;
    uint tiles_per_band = group_w * gy;
    uint band = linear / tiles_per_band;
    uint rem = linear - band * tiles_per_band;
    uint bx0 = band * group_w;
    uint bw = min(group_w, gx - bx0);
    uint ty = rem / bw;
    uint tx = bx0 + (rem - ty * bw);

    threadgroup uint4 tile[16][17];
    uint load_r = ty * 16u + tid.x;
    uint load_c = tx * 16u + tid.y;
    bool valid_load = (load_r < p.out_rows && load_c < p.out_cols);
    bool nonfin = false;
    uint nz = 0u;
    uint4 z = uint4(0u);
    if (valid_load) {
        z = src[(size_t)load_r * (size_t)p.in_row_stride + (size_t)load_c * (size_t)p.in_col_stride];
        nonfin = ((z.y & 0x7FF00000u) == 0x7FF00000u) || ((z.w & 0x7FF00000u) == 0x7FF00000u);
        if ((z.x | (z.y & 0x7FFFFFFFu)) != 0u) nz |= p.nz_re_bit;
        if ((z.z | (z.w & 0x7FFFFFFFu)) != 0u) nz |= p.nz_im_bit;
    }
    tile[tid.x][tid.y] = z;

    bool any_nf = simd_any(nonfin);
    uint any_nz = simd_or(nz);
    if (simd_lane == 0u) {
        if (any_nf) atomic_fetch_or_explicit(status_flag, OZ_ZFLAG_NONFINITE, memory_order_relaxed);
        if (any_nz != 0u) atomic_fetch_or_explicit(status_flag + 1, any_nz, memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint store_c = tx * 16u + tid.x;
    uint store_r = ty * 16u + tid.y;
    if (store_r < p.out_rows && store_c < p.out_cols) {
        uint4 zs = tile[tid.y][tid.x];
        uint conj_mask = (p.conj_flag != 0u) ? 0x80000000u : 0u;
        size_t dst = (size_t)store_r * (size_t)p.out_cols + (size_t)store_c;
        out_re[dst] = zs.xy;
        out_im[dst] = uint2(zs.z, zs.w ^ conj_mask);
    }
}

kernel void z4m_add_inplace_u2(
    device uint2 *dst [[buffer(0)]],
    device const uint2 *add_src [[buffer(1)]],
    constant uint64_t &total_elems [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint64_t i = (uint64_t)gid * 2ULL;
    if (i >= total_elems) return;
    if (i + 1ULL < total_elems) {
        device uint4 *dst4 = reinterpret_cast<device uint4 *>(dst);
        device const uint4 *src4 = reinterpret_cast<device const uint4 *>(add_src);
        uint4 a = dst4[gid];
        uint4 b = src4[gid];
        uint2 r0 = soft_f64_add_u2(a.xy, b.xy);
        uint2 r1 = soft_f64_add_u2(a.zw, b.zw);
        dst4[gid] = uint4(r0.x, r0.y, r1.x, r1.y);
    } else {
        dst[i] = soft_f64_add_u2(dst[i], add_src[i]);
    }
}

kernel void z4m_negate_inplace_u2(
    device uint2 *vals [[buffer(0)]],
    constant uint64_t &total_elems [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    uint64_t i = (uint64_t)gid * 2ULL;
    if (i >= total_elems) return;
    if (i + 1ULL < total_elems) {
        device uint4 *vals4 = reinterpret_cast<device uint4 *>(vals);
        uint4 v = vals4[gid];
        v.y ^= 0x80000000u;
        v.w ^= 0x80000000u;
        vals4[gid] = v;
    } else {
        uint2 v = vals[i];
        v.y ^= 0x80000000u;
        vals[i] = v;
    }
}

inline uint2 z4m_mul_scalar_q(uint2 q, uint2 a_u2, bool negate) {
    /* Exact parity with CPU z_mul_scalar_q: preserve canonical +0.0 through alpha,
     * while retaining the sign information in a rounded -0.0. */
    if (q.x == 0u && q.y == 0u) return q;
    uint2 eff_a = negate ? uint2(a_u2.x, a_u2.y ^ 0x80000000u) : a_u2;
    return soft_f64_mul_u2(eff_a, q);
}

kernel void z4m_complex_epilogue_u2(
    device const uint2 *Q_re [[buffer(0)]],
    device const uint2 *Q_im [[buffer(1)]],
    device uint4 *C_out [[buffer(2)]],
    constant ozaki_mtl_z4m_epilogue_params_t &p [[buffer(3)]],
    device const uint2 *Q_re_add [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.M || col >= p.N) return;

    size_t q_idx = (size_t)row * (size_t)p.N + (size_t)col;
    uint2 qr = ((p.q_zero_flags & 1u) != 0u) ? uint2(0u, 0u) : Q_re[q_idx];
    if ((p.q_zero_flags & 4u) != 0u) {
        qr = soft_f64_add_u2(qr, Q_re_add[q_idx]);
    }
    uint2 qi = ((p.q_zero_flags & 2u) != 0u) ? uint2(0u, 0u) : Q_im[q_idx];

    bool has_ar    = (p.alpha_flags & 1u) != 0u;
    bool has_ai    = (p.alpha_flags & 2u) != 0u;
    bool alpha_one = (p.alpha_flags & 4u) != 0u;
    uint2 ar_u2 = uint2(p.alpha_re_lo, p.alpha_re_hi);
    uint2 ai_u2 = uint2(p.alpha_im_lo, p.alpha_im_hi);

    uint2 p_re = uint2(0u, 0u);
    uint2 p_im = uint2(0u, 0u);
    if (alpha_one) {
        p_re = qr;
        p_im = qi;
    } else if (has_ar && !has_ai) {
        p_re = z4m_mul_scalar_q(qr, ar_u2, false);
        p_im = z4m_mul_scalar_q(qi, ar_u2, false);
    } else if (!has_ar && has_ai) {
        p_re = z4m_mul_scalar_q(qi, ai_u2, true);
        p_im = z4m_mul_scalar_q(qr, ai_u2, false);
    } else if (has_ar && has_ai) {
        uint2 t_rr = z4m_mul_scalar_q(qr, ar_u2, false);
        uint2 t_ii = z4m_mul_scalar_q(qi, ai_u2, true);
        uint2 t_ri = z4m_mul_scalar_q(qi, ar_u2, false);
        uint2 t_ir = z4m_mul_scalar_q(qr, ai_u2, false);
        p_re = soft_f64_add_u2(t_rr, t_ii);
        p_im = soft_f64_add_u2(t_ri, t_ir);
    }

    zgemm_store(C_out, p, row, col, p_re, p_im);
}

#endif /* !OZAKI_Z2M_CRT_LOW_S */

inline uint2 z2m_upper_tri_block_xy(uint idx) {
    uint ly = (uint)floor((sqrt(fma(8.0f, float(idx), 1.0f)) - 1.0f) * 0.5f);
    while (((ly + 1u) * (ly + 2u)) >> 1 <= idx) ++ly;
    while ((ly * (ly + 1u)) >> 1 > idx) --ly;
    uint lx = idx - ((ly * (ly + 1u)) >> 1);
    return uint2(ly, lx); /* x = tx >= y = ty */
}

#ifndef OZAKI_Z2M_CRT_LOW_S

/* Scans ONLY upper triangle col >= row (RowMajor view of ColMajor lower triangle).
 * NEVER reads strict lower col < row (strict upper in ColMajor may hold poisoned NaNs). */
kernel void z2m_check_finite_upper_u2(
    device const uint4 *values [[buffer(0)]],
    device atomic_uint *status_flag [[buffer(1)]],
    constant ozaki_mtl_z2m_finite_params_t &p [[buffer(2)]],
    uint2 xy [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint row = xy.y;
    const uint col0 = xy.x << 2;
    const uint N = p.rows;
    bool nf = false;
    if (row < N && col0 < N && (col0 + 3u) >= row) {
        const size_t rbase = (size_t)row * (size_t)p.row_stride;
        const size_t cstr  = (size_t)p.col_stride;
        const uint lim = min(4u, N - col0);
        if (cstr == 1u && lim == 4u && col0 >= row) {
            uint4 z0 = values[rbase + (size_t)col0 + 0u];
            uint4 z1 = values[rbase + (size_t)col0 + 1u];
            uint4 z2 = values[rbase + (size_t)col0 + 2u];
            uint4 z3 = values[rbase + (size_t)col0 + 3u];
            nf = (((z0.y & 0x7FF00000u) == 0x7FF00000u) || ((z0.w & 0x7FF00000u) == 0x7FF00000u) ||
                  ((z1.y & 0x7FF00000u) == 0x7FF00000u) || ((z1.w & 0x7FF00000u) == 0x7FF00000u) ||
                  ((z2.y & 0x7FF00000u) == 0x7FF00000u) || ((z2.w & 0x7FF00000u) == 0x7FF00000u) ||
                  ((z3.y & 0x7FF00000u) == 0x7FF00000u) || ((z3.w & 0x7FF00000u) == 0x7FF00000u));
        } else {
            for (uint i = 0u; i < lim; ++i) {
                const uint col = col0 + i;
                if (col >= row) {
                    uint4 z = values[rbase + (size_t)col * cstr];
                    if (((z.y & 0x7FF00000u) == 0x7FF00000u) || ((z.w & 0x7FF00000u) == 0x7FF00000u)) {
                        nf = true;
                    }
                }
            }
        }
    }
    if (simd_any(nf) && simd_lane == 0u) {
        atomic_fetch_or_explicit(status_flag, OZ_ZFLAG_NONFINITE, memory_order_relaxed);
    }
}

#endif /* !OZAKI_Z2M_CRT_LOW_S */

/* Lean zero-spill epilogue write for real pow2 alpha (alpha_im==0, alpha_re_kind in {1,2}),
 * beta_kind in {0,1,2}, RowMajor coalesced c_col_stride==1, with 1-bit out_nf tracking. */
inline bool z2m_apply_pow2_b012_write_rm(
    uint2 p_re, uint2 p_im, int row, int col,
    device uint4 *C_out, constant ozaki_mtl_z2m_epilogue_t &ep,
    bool is_diag_real)
{
    size_t c_idx = (size_t)row * (size_t)ep.c_row_stride + (size_t)col;
    uint2 out_re, out_im;
    if (ep.beta_kind == 0) {
        out_re = p_re;
        out_im = is_diag_real ? uint2(0u, 0u) : p_im;
    } else {
        uint4 c0 = C_out[c_idx];
        if (ep.beta_kind == 1) {
            out_re = soft_f64_add_u2(p_re, c0.xy);
            out_im = is_diag_real ? c0.zw : soft_f64_add_u2(p_im, c0.zw);
        } else {
            out_re = soft_f64_add_u2(p_re, uint2(c0.x, c0.y ^ 0x80000000u));
            out_im = is_diag_real
                ? uint2(c0.z, c0.w ^ 0x80000000u)
                : soft_f64_add_u2(p_im, uint2(c0.z, c0.w ^ 0x80000000u));
        }
    }
    C_out[c_idx] = uint4(out_re.x, out_re.y, out_im.x, out_im.y);
    return ((out_re.y & 0x7FF00000u) == 0x7FF00000u) || ((out_im.y & 0x7FF00000u) == 0x7FF00000u);
}

template <typename Tables>
inline void crt_limb16_z2m_ep_pow2_impl(
    device const uint8_t *C_rem, device const int32_t *mu_A, device const int32_t *nu_B,
    device uint4 *C_out, constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    device atomic_uint *crt_out_nf, uint2 gid, uint simd_lane)
{
    int col = (int)gid.x, row = (int)gid.y;
    bool out_nf = false;
    if (row < p.M && col < p.N) {
        size_t ps = (size_t)p.M * (size_t)p.N;
        size_t idx = (size_t)row * (size_t)p.N + (size_t)col;
        uint pre[Tables::limbs] = {};
        uint pim[Tables::limbs] = {};
        float apre = 0.0f, apim = 0.0f;
        z2m_crt_accumulate<Tables>(C_rem, ps, idx, pre, pim, apre, apim);

        auto re = crt_reduce<Tables, 0>(pre, apre);
        auto im = crt_reduce<Tables, 0>(pim, apim);
        int sc = clamp_f64_scale(-((int64_t)mu_A[row] + (int64_t)nu_B[col]) + (int64_t)ep.alpha_re_exp2);
        uint2 p_re = z2m_crt_pack(re, (re.sign ^ ep.alpha_re_sign) & 1, sc);
        uint2 p_im = z2m_crt_pack(im, (im.sign ^ ep.alpha_re_sign) & 1, sc);
        out_nf = z2m_apply_pow2_b012_write_rm(p_re, p_im, row, col, C_out, ep, false);
    }
    if (simd_any(out_nf) && simd_lane == 0u) {
        atomic_fetch_or_explicit(crt_out_nf, 1u, memory_order_relaxed);
    }
}

/* ============================================================================
 * Native Upper-Triangular 16x16 Tiled ZHERK CRT (s planes -> RowMajor upper C)
 * Reads C_rem[t][r,c] and coalesced transposed C_rem[t][c,r] via 16x17 smem
 * (single threadgroup_barrier for all s moduli, zero bank conflicts).
 * Preserves strict lower col < row (ColMajor strict upper) bit-for-bit!
 * ============================================================================ */

template <typename Tables>
inline void crt_limb16_z2m_zherk_upper_impl(
    device const uint8_t *C_rem, device const int32_t *mu_L, device uint4 *C_out,
    constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    device atomic_uint *crt_out_nf,
    threadgroup uint8_t (&smem)[Tables::moduli][16][17],
    uint tgid_x, uint2 tid, uint simd_lane)
{
    const uint2 blk = z2m_upper_tri_block_xy(tgid_x);
    const int N = p.N;
    const size_t ps = (size_t)N * (size_t)N;

    const int t_row = (int)(blk.x * 16u + tid.y);
    const int t_col = (int)(blk.y * 16u + tid.x);
    if (t_row < N && t_col < N) {
        const size_t t_idx = (size_t)t_row * (size_t)N + (size_t)t_col;
        #pragma unroll
        for (int t = 0; t < Tables::moduli; ++t) {
            smem[t][tid.y][tid.x] = C_rem[(size_t)t * ps + t_idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row = (int)(blk.y * 16u + tid.y);
    const int col = (int)(blk.x * 16u + tid.x);
    bool out_nf = false;
    if (row < N && col < N && col >= row) {
        const size_t idx = (size_t)row * (size_t)N + (size_t)col;
        uint pre[Tables::limbs] = {};
        uint pim[Tables::limbs] = {};
        float apre = 0.0f, apim = 0.0f;
        #pragma unroll
        for (int t = 0; t < Tables::moduli; ++t) {
            uint cp = (uint)C_rem[(size_t)t * ps + idx];
            uint cm = (uint)smem[t][tid.x][tid.y];
            z2m_crt_accumulate_pair<Tables>(pre, pim, apre, apim, cp, cm, t);
        }

        auto re = crt_reduce<Tables, 0>(pre, apre);
        int sc = clamp_f64_scale(-((int64_t)mu_L[row] + (int64_t)mu_L[col]) + (int64_t)ep.alpha_re_exp2);
        uint2 p_re = z2m_crt_pack(re, (re.sign ^ ep.alpha_re_sign) & 1, sc);
        uint2 p_im = uint2(0u, 0u);
        const bool is_diag = (row == col);
        if (!is_diag) {
            auto im = crt_reduce<Tables, 0>(pim, apim);
            p_im = z2m_crt_pack(im, (im.sign ^ ep.alpha_re_sign) & 1, sc);
        }
        out_nf = z2m_apply_pow2_b012_write_rm(p_re, p_im, row, col, C_out, ep, is_diag);
    }
    if (simd_any(out_nf) && simd_lane == 0u) {
        atomic_fetch_or_explicit(crt_out_nf, 1u, memory_order_relaxed);
    }
}

#ifndef OZAKI_Z2M_CRT_LOW_S

// On the diagonal only beta contributes to the imaginary part. Adding
// an artificial +0 there would lose the sign of an existing zero.
inline bool zherk_store(
    device uint4 *C_out, size_t c_idx, uint2 p_re, uint2 p_im, bool is_diag,
    uint beta_kind, uint2 beta)
{
    uint2 out_re, out_im;
    if (beta_kind == 0) {
        out_re = p_re;
        out_im = is_diag ? uint2(0u, 0u) : p_im;
    } else {
        uint4 c0 = C_out[c_idx];
        if (beta_kind == 1) {
            out_re = soft_f64_add_u2(p_re, c0.xy);
            out_im = is_diag ? c0.zw : soft_f64_add_u2(p_im, c0.zw);
        } else if (beta_kind == 2) {
            out_re = soft_f64_add_u2(p_re, uint2(c0.x, c0.y ^ 0x80000000u));
            out_im = is_diag
                ? uint2(c0.z, c0.w ^ 0x80000000u)
                : soft_f64_add_u2(p_im, uint2(c0.z, c0.w ^ 0x80000000u));
        } else {
            out_re = soft_f64_add_u2(p_re, soft_f64_mul_u2(beta, c0.xy));
            out_im = is_diag
                ? soft_f64_mul_u2(beta, c0.zw)
                : soft_f64_add_u2(p_im, soft_f64_mul_u2(beta, c0.zw));
        }
    }
    C_out[c_idx] = uint4(out_re.x, out_re.y, out_im.x, out_im.y);
    return ((out_re.y & 0x7FF00000u) == 0x7FF00000u) || ((out_im.y & 0x7FF00000u) == 0x7FF00000u);
}

inline void crt_limb16_z2m_zherk_upper_gen_impl(
    device const uint8_t *C_rem, device const int32_t *mu_L, device uint4 *C_out,
    constant ozaki_mtl_z2m_crt_params_t &p, constant ozaki_mtl_z2m_epilogue_t &ep,
    device atomic_uint *crt_out_nf,
    threadgroup uint8_t (&smem)[OZAKI_MTL_Z2M_MAX_MODULI][16][17],
    uint tgid_x, uint2 tid, uint simd_lane)
{
    const uint2 blk = z2m_upper_tri_block_xy(tgid_x);
    const int N = p.N;
    const size_t ps = (size_t)N * (size_t)N;

    const int t_row = (int)(blk.x * 16u + tid.y);
    const int t_col = (int)(blk.y * 16u + tid.x);
    if (t_row < N && t_col < N) {
        const size_t t_idx = (size_t)t_row * (size_t)N + (size_t)t_col;
        for (int t = 0; t < p.s; ++t) {
            smem[t][tid.y][tid.x] = C_rem[(size_t)t * ps + t_idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row = (int)(blk.y * 16u + tid.y);
    const int col = (int)(blk.x * 16u + tid.x);
    bool out_nf = false;
    if (row < N && col < N && col >= row) {
        const size_t idx = (size_t)row * (size_t)N + (size_t)col;
        Z2mResidues sum{};
        for (int t = 0; t < p.s; ++t) {
            const uint cp = C_rem[(size_t)t * ps + idx];
            const uint cm = smem[t][tid.x][tid.y];
            z2m_accumulate_dynamic(sum, p, t, cp, cm);
        }
        uint16_t mag_r[OZAKI_MTL_Z2M_MAX_LIMBS];
        int sign_r = 0, nmag_r = 0;
        z2m_crt_limb16_finish(sum.real, sum.qr, p, mag_r, sign_r, nmag_r);
        int64_t scale64 = -((int64_t)mu_L[row] + (int64_t)mu_L[col]);
        uint2 p_re = z2m_limbs_mul_alpha_rne_u2(
            sign_r, mag_r, nmag_r, scale64,
            ep.alpha_re_kind, ep.alpha_re_sign, ep.alpha_re_exp2, ep.alpha_re_nlimbs, ep.alpha_re_limbs, false);

        const bool is_diag = (row == col);
        uint2 p_im = uint2(0u, 0u);
        if (!is_diag) {
            uint16_t mag_i[OZAKI_MTL_Z2M_MAX_LIMBS];
            int sign_i = 0, nmag_i = 0;
            z2m_crt_limb16_finish(sum.imag, sum.qi, p, mag_i, sign_i, nmag_i);
            p_im = z2m_limbs_mul_alpha_rne_u2(
                sign_i, mag_i, nmag_i, scale64,
                ep.alpha_re_kind, ep.alpha_re_sign, ep.alpha_re_exp2, ep.alpha_re_nlimbs, ep.alpha_re_limbs, false);
        }

        size_t c_idx = (size_t)row * (size_t)ep.c_row_stride + (size_t)col * (size_t)ep.c_col_stride;
        out_nf = zherk_store(C_out, c_idx, p_re, p_im, is_diag, ep.beta_kind,
                             uint2(ep.beta_re_lo, ep.beta_re_hi));
    }
    if (simd_any(out_nf) && simd_lane == 0u) {
        atomic_fetch_or_explicit(crt_out_nf, 1u, memory_order_relaxed);
    }
}

kernel void crt_limb16_z2m_zherk_upper_gen_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_L [[buffer(1)]],
    device uint4 *C_out [[buffer(2)]], constant ozaki_mtl_z2m_crt_params_t &p [[buffer(3)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(4)]], device atomic_uint *crt_out_nf [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    threadgroup uint8_t smem[OZAKI_MTL_Z2M_MAX_MODULI][16][17];
    crt_limb16_z2m_zherk_upper_gen_impl(C_rem, mu_L, C_out, p, ep, crt_out_nf, smem, tgid.x, tid, simd_lane);
}

kernel void crt_limb16_z2m_zherk_upper_gen_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_L [[buffer(1)]],
    device uint4 *C_out [[buffer(2)]], constant ozaki_mtl_z2m_crt_params_t &p [[buffer(3)]],
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(4)]], device const uint32_t *status_flag [[buffer(5)]],
    device atomic_uint *crt_out_nf [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    threadgroup uint8_t smem[OZAKI_MTL_Z2M_MAX_MODULI][16][17];
    if (status_flag[0] != 0u) return;
    crt_limb16_z2m_zherk_upper_gen_impl(C_rem, mu_L, C_out, p, ep, crt_out_nf, smem, tgid.x, tid, simd_lane);
}

/* 4M ZHERK upper-triangle epilogue (RowMajor upper view of ColMajor lower C):
 *   Q_re holds lower-triangle of (L_r L_r^T + L_i L_i^T) in RowMajor => entry (col, row) valid for col >= row.
 *   W    holds full RowMajor (L_i L_r^T) => Im(L L^H)[col, row] = W[col, row] - W[row, col].
 *   Preserves strict lower col < row (ColMajor strict upper) bit-for-bit! */
kernel void z4m_zherk_upper_epilogue_u2(
    device const uint2 *Q_re [[buffer(0)]],
    device const uint2 *W [[buffer(1)]],
    device uint4 *C_out [[buffer(2)]],
    constant ozaki_mtl_z4m_zherk_epilogue_params_t &p [[buffer(3)]],
    device atomic_uint *crt_out_nf [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint col = gid.x;
    const uint row = gid.y;
    bool out_nf = false;
    if (row < p.N && col < p.N && col >= row) {
        const size_t n_sz = (size_t)p.N;
        const bool is_diag = (row == col);
        const bool has_re = (p.flags & 1u) != 0u;
        const bool has_im = (p.flags & 2u) != 0u;
        const uint2 a_u2 = uint2(p.alpha_lo, p.alpha_hi);

        uint2 qr = has_re ? Q_re[(size_t)col * n_sz + (size_t)row] : uint2(0u, 0u);
        uint2 qi = uint2(0u, 0u);
        if (!is_diag && has_im) {
            uint2 w_cr = W[(size_t)col * n_sz + (size_t)row];
            uint2 w_rc = W[(size_t)row * n_sz + (size_t)col];
            qi = soft_f64_add_u2(w_cr, uint2(w_rc.x, w_rc.y ^ 0x80000000u));
        }

        uint2 p_re = z4m_mul_scalar_q(qr, a_u2, false);
        uint2 p_im = is_diag ? uint2(0u, 0u) : z4m_mul_scalar_q(qi, a_u2, false);

        size_t c_idx = (size_t)row * (size_t)p.c_row_stride + (size_t)col * (size_t)p.c_col_stride;
        out_nf = zherk_store(C_out, c_idx, p_re, p_im, is_diag, p.beta_kind,
                             uint2(p.beta_lo, p.beta_hi));
    }
    if (simd_any(out_nf) && simd_lane == 0u) {
        atomic_fetch_or_explicit(crt_out_nf, 1u, memory_order_relaxed);
    }
}

#endif /* !OZAKI_Z2M_CRT_LOW_S */

// Only the entry names and Metal argument bindings vary here.
// Arithmetic and threadgroup dimensions are specialized in the typed bodies.
#define OZAKI_Z2M_OUTPUT(Kind, Tag, Count)                                                               \
kernel void crt_limb16_z2m_##Kind##_##Tag##_u2(                                                          \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],                 \
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],                         \
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]], \
    uint2 gid [[thread_position_in_grid]])                                                               \
{                                                                                                        \
    crt_limb16_z2m_##Kind##_impl<Z2mCrtTables<Count>>(C_rem, mu_A, nu_B, C_out, p, ep, gid);             \
}                                                                                                        \
kernel void crt_limb16_z2m_##Kind##_##Tag##_guarded_u2(                                                  \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],                 \
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],                         \
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]], \
    device const uint32_t *status_flag [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {           \
    if (status_flag[0] != 0u) return;                                                                    \
    crt_limb16_z2m_##Kind##_impl<Z2mCrtTables<Count>>(C_rem, mu_A, nu_B, C_out, p, ep, gid);             \
}

#define OZAKI_Z2M_EP_POW2(Tag, Count)                                                                    \
kernel void crt_limb16_z2m_ep_pow2_##Tag##_u2(                                                           \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],                 \
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],                         \
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]], \
    device atomic_uint *crt_out_nf [[buffer(6)]], uint2 gid [[thread_position_in_grid]],                 \
    uint simd_lane [[thread_index_in_simdgroup]])                                                        \
{                                                                                                        \
    crt_limb16_z2m_ep_pow2_impl<Z2mCrtTables<Count>>(C_rem, mu_A, nu_B, C_out, p, ep, crt_out_nf, gid, simd_lane); \
}                                                                                                        \
kernel void crt_limb16_z2m_ep_pow2_##Tag##_guarded_u2(                                                   \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]],                 \
    device const int32_t *nu_B [[buffer(2)]], device uint4 *C_out [[buffer(3)]],                         \
    constant ozaki_mtl_z2m_crt_params_t &p [[buffer(4)]], constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(5)]], \
    device const uint32_t *status_flag [[buffer(6)]], device atomic_uint *crt_out_nf [[buffer(7)]],      \
    uint2 gid [[thread_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]]) {               \
    if (status_flag[0] != 0u) return;                                                                    \
    crt_limb16_z2m_ep_pow2_impl<Z2mCrtTables<Count>>(C_rem, mu_A, nu_B, C_out, p, ep, crt_out_nf, gid, simd_lane); \
}

#define OZAKI_Z2M_ZHERK_UPPER(Tag, Count)                                                                \
kernel void crt_limb16_z2m_zherk_upper_##Tag##_u2(                                                       \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_L [[buffer(1)]],                 \
    device uint4 *C_out [[buffer(2)]], constant ozaki_mtl_z2m_crt_params_t &p [[buffer(3)]],             \
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(4)]], device atomic_uint *crt_out_nf [[buffer(5)]],   \
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],           \
    uint simd_lane [[thread_index_in_simdgroup]])                                                        \
{                                                                                                        \
    threadgroup uint8_t smem[Count][16][17];                                                             \
    crt_limb16_z2m_zherk_upper_impl<Z2mCrtTables<Count>>(C_rem, mu_L, C_out, p, ep, crt_out_nf, smem, tgid.x, tid, simd_lane); \
}                                                                                                        \
kernel void crt_limb16_z2m_zherk_upper_##Tag##_guarded_u2(                                               \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_L [[buffer(1)]],                 \
    device uint4 *C_out [[buffer(2)]], constant ozaki_mtl_z2m_crt_params_t &p [[buffer(3)]],             \
    constant ozaki_mtl_z2m_epilogue_t &ep [[buffer(4)]], device const uint32_t *status_flag [[buffer(5)]], \
    device atomic_uint *crt_out_nf [[buffer(6)]],                                                        \
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],           \
    uint simd_lane [[thread_index_in_simdgroup]]) {                                                      \
    threadgroup uint8_t smem[Count][16][17];                                                             \
    if (status_flag[0] != 0u) return;                                                                    \
    crt_limb16_z2m_zherk_upper_impl<Z2mCrtTables<Count>>(C_rem, mu_L, C_out, p, ep, crt_out_nf, smem, tgid.x, tid, simd_lane); \
}

#define OZAKI_Z2M_KERNELS(Tag, Count)           \
    OZAKI_Z2M_OUTPUT(fast_vec2, Tag, Count)     \
    OZAKI_Z2M_OUTPUT(epilogue, Tag, Count)      \
    OZAKI_Z2M_EP_POW2(Tag, Count)               \
    OZAKI_Z2M_ZHERK_UPPER(Tag, Count)

#ifdef OZAKI_Z2M_CRT_LOW_S
OZAKI_Z2M_KERNELS(lows, OZAKI_Z2M_CRT_LOW_S)
#else
OZAKI_Z2M_KERNELS(s15, 15)
OZAKI_Z2M_KERNELS(s16, 16)
OZAKI_Z2M_KERNELS(s18, 18)
#endif

#undef OZAKI_Z2M_KERNELS
#undef OZAKI_Z2M_OUTPUT
#undef OZAKI_Z2M_EP_POW2
#undef OZAKI_Z2M_ZHERK_UPPER
