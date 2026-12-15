#ifndef OZAKI_CRT_F64_METAL_H
#define OZAKI_CRT_F64_METAL_H

#include "ozaki_crt_words.metal.h"

inline uint2 apply_beta_u2(uint2 p_val, uint2 c_old, constant ozaki_mtl_crt_epilogue_t &ep) {
    if (ep.beta_kind == 0) {
        return p_val;
    }
    if (ep.beta_kind == 1) {
        return soft_f64_add_u2(p_val, c_old);
    }
    if (ep.beta_kind == 2) {
        return soft_f64_add_u2(p_val, uint2(c_old.x, c_old.y ^ 0x80000000u));
    }
    uint2 beta_u2 = uint2(ep.beta_lo, ep.beta_hi);
    uint2 d_val = soft_f64_mul_u2(beta_u2, c_old);
    return soft_f64_add_u2(p_val, d_val);
}

inline uint2 u32x4_mul_alpha_to_f64_rne_u2(
    int z_sign, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, int scale,
    constant ozaki_mtl_crt_epilogue_t &ep)
{
    if ((m0 | m1 | m2 | m3) == 0u || ep.alpha_kind == 0) {
        return uint2(0u, 0u);
    }
    if (ep.alpha_kind == 1) {
        return u32x4_to_f64_rne_u2(z_sign, m0, m1, m2, m3, clamp_f64_scale((int64_t)scale));
    }
    int res_sign = (z_sign ^ ep.alpha_sign) & 1;
    int total_scale = clamp_f64_scale((int64_t)scale + (int64_t)ep.alpha_exp2);
    if (ep.alpha_kind == 2) {
        return u32x4_to_f64_rne_u2(res_sign, m0, m1, m2, m3, total_scale);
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

    /* Exact overflow-free 128x64 -> 192-bit multiply in scalar registers. */
    uint64_t t0 = (uint64_t)m0 * (uint64_t)a0;
    uint32_t w0 = (uint32_t)t0;
    uint64_t t1 = (uint64_t)m1 * (uint64_t)a0 + (t0 >> 32);
    uint32_t r1 = (uint32_t)t1;
    uint64_t t2 = (uint64_t)m2 * (uint64_t)a0 + (t1 >> 32);
    uint32_t r2 = (uint32_t)t2;
    uint64_t t3 = (uint64_t)m3 * (uint64_t)a0 + (t2 >> 32);
    uint32_t r3 = (uint32_t)t3;
    uint32_t r4 = (uint32_t)(t3 >> 32);

    uint64_t u1 = (uint64_t)r1 + (uint64_t)m0 * (uint64_t)a1;
    uint32_t w1 = (uint32_t)u1;
    uint64_t u2 = (uint64_t)r2 + (uint64_t)m1 * (uint64_t)a1 + (u1 >> 32);
    uint32_t w2 = (uint32_t)u2;
    uint64_t u3 = (uint64_t)r3 + (uint64_t)m2 * (uint64_t)a1 + (u2 >> 32);
    uint32_t w3 = (uint32_t)u3;
    uint64_t u4 = (uint64_t)r4 + (uint64_t)m3 * (uint64_t)a1 + (u3 >> 32);
    uint32_t w4 = (uint32_t)u4;
    uint32_t w5 = (uint32_t)(u4 >> 32);

    return u32x6_to_f64_rne_u2(res_sign, w0, w1, w2, w3, w4, w5, total_scale);
}

inline uint2 u32x5_mul_alpha_to_f64_rne_u2(
    int z_sign, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t m4, int scale,
    constant ozaki_mtl_crt_epilogue_t &ep)
{
    if ((m0 | m1 | m2 | m3 | m4) == 0u || ep.alpha_kind == 0) {
        return uint2(0u, 0u);
    }
    if (ep.alpha_kind == 1) {
        return u32x5_to_f64_rne_u2(z_sign, m0, m1, m2, m3, m4, clamp_f64_scale((int64_t)scale));
    }
    int res_sign = (z_sign ^ ep.alpha_sign) & 1;
    int total_scale = clamp_f64_scale((int64_t)scale + (int64_t)ep.alpha_exp2);
    if (ep.alpha_kind == 2) {
        return u32x5_to_f64_rne_u2(res_sign, m0, m1, m2, m3, m4, total_scale);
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
    uint32_t r5 = (uint32_t)(t4 >> 32);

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
    uint32_t w6 = (uint32_t)(u5 >> 32);

    return u32x7_to_f64_rne_u2(res_sign, w0, w1, w2, w3, w4, w5, w6, total_scale);
}

#endif
