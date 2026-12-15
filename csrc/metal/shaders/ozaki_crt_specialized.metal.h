#ifndef OZAKI_CRT_SPECIALIZED_METAL_H
#define OZAKI_CRT_SPECIALIZED_METAL_H

#include "ozaki_crt_epilogue.metal.h"
#include "ozaki_crt_reconstruction.metal.h"

template <int Words>
struct CrtPack;

template <>
struct CrtPack<5> {
    template <int Limbs>
    static uint2 plain(thread const CrtMagnitude<Limbs> &m, int sign, int scale) {
        return u32x5_to_f64_rne_u2(sign, crt_word<0>(m), crt_word<1>(m), crt_word<2>(m),
                                  crt_word<3>(m), crt_word<4>(m), scale);
    }

    template <int Limbs>
    static uint2 alpha(thread const CrtMagnitude<Limbs> &m, int scale,
                       constant ozaki_mtl_crt_epilogue_t &ep) {
        return u32x5_mul_alpha_to_f64_rne_u2(m.sign, crt_word<0>(m), crt_word<1>(m),
                                           crt_word<2>(m), crt_word<3>(m), crt_word<4>(m), scale, ep);
    }
};

// Keep hot s=8..12, 14..18 (4..9 limb) accumulators in plain local uint4 registers
// (never thread-local arrays or aggregate structs passed by reference) and
// unroll the modulus loop at compile time so Apple10 folds weights into
// immediates and compiles every four-lane CRT kernel without register spills.
template <typename Tables, int T>
inline void crt_accum_vec4_scalar(
    device const uchar4 *C_rem4, size_t ps4, size_t idx4,
    thread uint4 &p0, thread uint4 &p1, thread uint4 &p2, thread uint4 &p3,
    thread uint4 &p4, thread uint4 &p5, thread uint4 &p6, thread uint4 &p7,
    thread uint4 &p8, thread float4 &approx)
{
    constexpr int L = Tables::limbs;
    static_assert(L >= 4 && L <= 9, "crt_accum_vec4_scalar supports 4..9 limbs");
    const uint4 res = uint4(C_rem4[(size_t)T * ps4 + idx4]);
    p0 += res * Tables::template weight<0>(T);
    p1 += res * Tables::template weight<1>(T);
    p2 += res * Tables::template weight<2>(T);
    p3 += res * Tables::template weight<3>(T);
    if constexpr (L > 4) p4 += res * Tables::template weight<4>(T);
    if constexpr (L > 5) p5 += res * Tables::template weight<5>(T);
    if constexpr (L > 6) p6 += res * Tables::template weight<6>(T);
    if constexpr (L > 7) p7 += res * Tables::template weight<7>(T);
    if constexpr (L > 8) p8 += res * Tables::template weight<8>(T);
    approx = fma(float4(res), Tables::quotient_weight(T), approx);
    if constexpr (T + 1 < Tables::moduli) {
        crt_accum_vec4_scalar<Tables, T + 1>(
            C_rem4, ps4, idx4, p0, p1, p2, p3, p4, p5, p6, p7, p8, approx);
    }
}

template <typename Tables, bool Epilogue>
inline uint2 crt_pack_scalar(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, uint p8,
    float approx, int scale, int alpha_sign, constant ozaki_mtl_crt_epilogue_t *ep)
{
    constexpr int L = Tables::limbs;
    constexpr int W = CrtMagnitude<L>::word_count;
    static_assert(L >= 4 && L <= 9, "crt_pack_scalar supports 4..9 limbs");
    static_assert(W >= 2 && W <= 5, "crt_pack_scalar supports 2..5 words");
    int q = int(floor(approx + 0.5f));
    int carry = 0;
    const uint a0 = crt_digit<Tables, 0>(p0, q, carry);
    const uint a1 = crt_digit<Tables, 1>(p1, q, carry);
    const uint a2 = crt_digit<Tables, 2>(p2, q, carry);
    const uint a3 = crt_digit<Tables, 3>(p3, q, carry);
    uint w0 = a0 | (a1 << 16);
    uint w1 = a2 | (a3 << 16);
    uint w2 = 0u, w3 = 0u, w4 = 0u;
    if constexpr (L > 4) {
        const uint a4 = crt_digit<Tables, 4>(p4, q, carry);
        uint a5 = 0u;
        if constexpr (L > 5) a5 = crt_digit<Tables, 5>(p5, q, carry);
        w2 = a4 | (a5 << 16);
    }
    if constexpr (L > 6) {
        const uint a6 = crt_digit<Tables, 6>(p6, q, carry);
        uint a7 = 0u;
        if constexpr (L > 7) a7 = crt_digit<Tables, 7>(p7, q, carry);
        w3 = a6 | (a7 << 16);
    }
    if constexpr (L > 8) {
        w4 = crt_digit<Tables, 8>(p8, q, carry);
    }

    int sign = carry < 0;
    if (sign) {
        uint64_t n0 = uint64_t(~w0) + 1ULL; w0 = uint(n0);
        if constexpr (W == 2) {
            w1 = (~w1) + uint(n0 >> 32);
        } else {
            uint64_t n1 = uint64_t(~w1) + (n0 >> 32); w1 = uint(n1);
            if constexpr (W == 3) {
                w2 = (~w2) + uint(n1 >> 32);
                if constexpr (L % 2 != 0) w2 &= 0xFFFFu;
            } else {
                uint64_t n2 = uint64_t(~w2) + (n1 >> 32); w2 = uint(n2);
                if constexpr (W == 4) {
                    w3 = (~w3) + uint(n2 >> 32);
                    if constexpr (L % 2 != 0) w3 &= 0xFFFFu;
                } else {
                    uint64_t n3 = uint64_t(~w3) + (n2 >> 32); w3 = uint(n3);
                    w4 = ((~w4) + uint(n3 >> 32)) & 0xFFFFu;
                }
            }
        }
    }

    bool gt_half = (w0 > Tables::template half_word<0>());
    if (w1 != Tables::template half_word<1>()) gt_half = (w1 > Tables::template half_word<1>());
    if constexpr (W >= 3) {
        if (w2 != Tables::template half_word<2>()) gt_half = (w2 > Tables::template half_word<2>());
    }
    if constexpr (W >= 4) {
        if (w3 != Tables::template half_word<3>()) gt_half = (w3 > Tables::template half_word<3>());
    }
    if constexpr (W >= 5) {
        if (w4 != Tables::template half_word<4>()) gt_half = (w4 > Tables::template half_word<4>());
    }

    if (gt_half) {
        uint64_t s0 = uint64_t(Tables::template modulus_word<0>()) - uint64_t(w0); w0 = uint(s0);
        uint64_t s1 = uint64_t(Tables::template modulus_word<1>()) - uint64_t(w1) - (s0 >> 63); w1 = uint(s1);
        if constexpr (W >= 3) {
            uint64_t s2 = uint64_t(Tables::template modulus_word<2>()) - uint64_t(w2) - (s1 >> 63); w2 = uint(s2);
            if constexpr (W >= 4) {
                uint64_t s3 = uint64_t(Tables::template modulus_word<3>()) - uint64_t(w3) - (s2 >> 63); w3 = uint(s3);
                if constexpr (W >= 5) {
                    uint64_t s4 = uint64_t(Tables::template modulus_word<4>()) - uint64_t(w4) - (s3 >> 63); w4 = uint(s4);
                }
            }
        }
        sign ^= 1;
    }

    if constexpr (Epilogue) {
        if constexpr (W <= 4) {
            return u32x4_mul_alpha_to_f64_rne_u2(sign, w0, w1, w2, w3, scale, *ep);
        } else {
            return u32x5_mul_alpha_to_f64_rne_u2(sign, w0, w1, w2, w3, w4, scale, *ep);
        }
    } else {
        if constexpr (W <= 3) {
            return pack_crt_words<3>(sign ^ alpha_sign, scale, w0, w1, w2);
        } else if constexpr (W == 4) {
            return pack_crt_words<4>(sign ^ alpha_sign, scale, w0, w1, w2, w3);
        } else {
            return pack_crt_words<5>(sign ^ alpha_sign, scale, w0, w1, w2, w3, w4);
        }
    }
}

template <typename Tables, int Lane, typename Partial>
inline uint2 crt_finish(thread const Partial (&partial)[Tables::limbs], float approx, int scale) {
    auto magnitude = crt_reduce<Tables, Lane>(partial, approx);
    constexpr int words = CrtMagnitude<Tables::limbs>::word_count;
    return CrtPack<(words < 4 ? 4 : words)>::plain(magnitude, magnitude.sign, scale);
}

template <typename Tables, int Lane, typename Partial>
inline uint2 crt_finish_epilogue(thread const Partial (&partial)[Tables::limbs], float approx,
                                int scale, constant ozaki_mtl_crt_epilogue_t &ep) {
    auto magnitude = crt_reduce<Tables, Lane>(partial, approx);
    constexpr int words = CrtMagnitude<Tables::limbs>::word_count;
    return CrtPack<(words < 4 ? 4 : words)>::alpha(magnitude, scale, ep);
}

template <typename Tables, int Lane, typename Partial>
inline uint2 crt_finish_pow2(thread const Partial (&partial)[Tables::limbs], float approx,
                             int scale, int alpha_sign, int alpha_exp2) {
    auto magnitude = crt_reduce<Tables, Lane>(partial, approx);
    constexpr int words = CrtMagnitude<Tables::limbs>::word_count;
    return CrtPack<(words < 4 ? 4 : words)>::plain(magnitude, magnitude.sign ^ alpha_sign,
        clamp_f64_scale((int64_t)scale + (int64_t)alpha_exp2));
}

#define OZAKI_CRT_DECL_AND_ACCUM(Tables, C_rem4, ps4, idx4)                                  \
    uint4 p0(0u), p1(0u), p2(0u), p3(0u), p4(0u), p5(0u), p6(0u), p7(0u), p8(0u);            \
    float4 approx(0.0f);                                                                     \
    crt_accum_vec4_scalar<Tables, 0>((C_rem4), (ps4), (idx4),                                \
                                     p0, p1, p2, p3, p4, p5, p6, p7, p8, approx);
#define OZAKI_CRT_LANE_ARGS(C) \
    p0.C, p1.C, p2.C, p3.C, p4.C, p5.C, p6.C, p7.C, p8.C, approx.C

template <typename Tables>
inline void crt_const_vec4_body(
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,
    device uint4 *C_out4, int M, int row, int col4, int n4)
{
    size_t ps4 = (size_t)M * (size_t)n4;
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
    uint2 r0, r1, r2, r3;
    if constexpr (Tables::limbs <= 9) {
        OZAKI_CRT_DECL_AND_ACCUM(Tables, C_rem4, ps4, idx4)
        int mu = mu_A[row];
        int4 nu4 = nu_B4[col4];
        int sc0 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.x));
        int sc1 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.y));
        int sc2 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.z));
        int sc3 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.w));
        r0 = crt_pack_scalar<Tables, false>(OZAKI_CRT_LANE_ARGS(x), sc0, 0, nullptr);
        r1 = crt_pack_scalar<Tables, false>(OZAKI_CRT_LANE_ARGS(y), sc1, 0, nullptr);
        r2 = crt_pack_scalar<Tables, false>(OZAKI_CRT_LANE_ARGS(z), sc2, 0, nullptr);
        r3 = crt_pack_scalar<Tables, false>(OZAKI_CRT_LANE_ARGS(w), sc3, 0, nullptr);
    } else {
        uint4 partial[Tables::limbs] = {};
        float4 approx(0.0f);
        crt_accumulate<Tables>(C_rem4, ps4, idx4, partial, approx);
        int mu = mu_A[row];
        int4 nu4 = nu_B4[col4];
        int sc0 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.x));
        int sc1 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.y));
        int sc2 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.z));
        int sc3 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.w));
        r0 = crt_finish<Tables, 0>(partial, approx.x, sc0);
        r1 = crt_finish<Tables, 1>(partial, approx.y, sc1);
        r2 = crt_finish<Tables, 2>(partial, approx.z, sc2);
        r3 = crt_finish<Tables, 3>(partial, approx.w, sc3);
    }
    C_out4[idx4 * 2u] = uint4(r0.x, r0.y, r1.x, r1.y);
    C_out4[idx4 * 2u + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);
}

template <typename Tables>
inline void crt_const_vec4_epilogue_quad(
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,
    device uint2 *C_out, int M, int row, int col4, int n4,
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only)
{
    int col0 = col4 << 2;
    if (upper_only && col0 + 3 < row) return;
    size_t ps4 = (size_t)M * (size_t)n4;
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
    uint2 r0, r1, r2, r3;
    if constexpr (Tables::limbs <= 9) {
        OZAKI_CRT_DECL_AND_ACCUM(Tables, C_rem4, ps4, idx4)
        int mu = mu_A[row];
        int4 nu4 = nu_B4[col4];
        r0 = crt_pack_scalar<Tables, true>(OZAKI_CRT_LANE_ARGS(x), -(mu + nu4.x), 0, &ep);
        r1 = crt_pack_scalar<Tables, true>(OZAKI_CRT_LANE_ARGS(y), -(mu + nu4.y), 0, &ep);
        r2 = crt_pack_scalar<Tables, true>(OZAKI_CRT_LANE_ARGS(z), -(mu + nu4.z), 0, &ep);
        r3 = crt_pack_scalar<Tables, true>(OZAKI_CRT_LANE_ARGS(w), -(mu + nu4.w), 0, &ep);
    } else {
        uint4 partial[Tables::limbs] = {};
        float4 approx(0.0f);
        crt_accumulate<Tables>(C_rem4, ps4, idx4, partial, approx);
        int mu = mu_A[row];
        int4 nu4 = nu_B4[col4];
        r0 = crt_finish_epilogue<Tables, 0>(partial, approx.x, -(mu + nu4.x), ep);
        r1 = crt_finish_epilogue<Tables, 1>(partial, approx.y, -(mu + nu4.y), ep);
        r2 = crt_finish_epilogue<Tables, 2>(partial, approx.z, -(mu + nu4.z), ep);
        r3 = crt_finish_epilogue<Tables, 3>(partial, approx.w, -(mu + nu4.w), ep);
    }
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;
    if (upper_only) {
        store_epilogue_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, ep);
    } else {
        store_epilogue_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, ep);
    }
}

template <typename Tables>
inline void crt_const_vec4_pow2_quad(
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,
    device uint2 *C_out, int M, int row, int col4, int n4,
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only, device atomic_uint *out_nf)
{
    int col0 = col4 << 2;
    if (upper_only && col0 + 3 < row) return;
    size_t ps4 = (size_t)M * (size_t)n4;
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
    bool nf = false;
    if constexpr (Tables::limbs <= 9) {
        OZAKI_CRT_DECL_AND_ACCUM(Tables, C_rem4, ps4, idx4)
        int mu = mu_A[row];
        int4 nu4 = nu_B4[col4];
        int asign = ep.alpha_sign;
        int aexp = ep.alpha_exp2;
        size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;
        const int bkind = ep.beta_kind;
        int sc0 = clamp_f64_scale((int64_t)(-(mu + nu4.x)) + (int64_t)aexp);
        int sc1 = clamp_f64_scale((int64_t)(-(mu + nu4.y)) + (int64_t)aexp);
        int sc2 = clamp_f64_scale((int64_t)(-(mu + nu4.z)) + (int64_t)aexp);
        int sc3 = clamp_f64_scale((int64_t)(-(mu + nu4.w)) + (int64_t)aexp);
        if ((!upper_only || col0 >= row) && ep.pad0 == 1) {
            device uint4 *C_out4 = reinterpret_cast<device uint4 *>(C_out);
            size_t c_base4 = c_base >> 1;
            uint4 c01 = (bkind != 0) ? C_out4[c_base4] : uint4(0u);
            uint2 r0 = crt_pack_scalar<Tables, false>(OZAKI_CRT_LANE_ARGS(x), sc0, asign, nullptr);
            uint2 r1 = crt_pack_scalar<Tables, false>(OZAKI_CRT_LANE_ARGS(y), sc1, asign, nullptr);
            OZAKI_CRT_APPLY_BETA_UNIT_PAIR(r0, r1, c01, bkind)
            C_out4[c_base4] = uint4(r0.x, r0.y, r1.x, r1.y);
            nf = u2_is_nonfinite(r0) || u2_is_nonfinite(r1);
            uint4 c23 = (bkind != 0) ? C_out4[c_base4 + 1u] : uint4(0u);
            uint2 r2 = crt_pack_scalar<Tables, false>(OZAKI_CRT_LANE_ARGS(z), sc2, asign, nullptr);
            uint2 r3 = crt_pack_scalar<Tables, false>(OZAKI_CRT_LANE_ARGS(w), sc3, asign, nullptr);
            OZAKI_CRT_APPLY_BETA_UNIT_PAIR(r2, r3, c23, bkind)
            C_out4[c_base4 + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);
            nf = nf || u2_is_nonfinite(r2) || u2_is_nonfinite(r3);
        } else {
            uint2 r0 = crt_pack_scalar<Tables, false>(OZAKI_CRT_LANE_ARGS(x), sc0, asign, nullptr);
            uint2 r1 = crt_pack_scalar<Tables, false>(OZAKI_CRT_LANE_ARGS(y), sc1, asign, nullptr);
            uint2 r2 = crt_pack_scalar<Tables, false>(OZAKI_CRT_LANE_ARGS(z), sc2, asign, nullptr);
            uint2 r3 = crt_pack_scalar<Tables, false>(OZAKI_CRT_LANE_ARGS(w), sc3, asign, nullptr);
            nf = upper_only
                ? store_epilogue_pow2_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, bkind)
                : store_epilogue_pow2_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, bkind);
        }
    } else {
        uint4 partial[Tables::limbs] = {};
        float4 approx(0.0f);
        crt_accumulate<Tables>(C_rem4, ps4, idx4, partial, approx);
        int mu = mu_A[row];
        int4 nu4 = nu_B4[col4];
        int asign = ep.alpha_sign;
        int aexp = ep.alpha_exp2;
        size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;
        const int bkind = ep.beta_kind;
        if ((!upper_only || col0 >= row) && ep.pad0 == 1) {
            device uint4 *C_out4 = reinterpret_cast<device uint4 *>(C_out);
            size_t c_base4 = c_base >> 1;
            uint4 c01 = (bkind != 0) ? C_out4[c_base4] : uint4(0u);
            uint2 r0 = crt_finish_pow2<Tables, 0>(partial, approx.x, -(mu + nu4.x), asign, aexp);
            uint2 r1 = crt_finish_pow2<Tables, 1>(partial, approx.y, -(mu + nu4.y), asign, aexp);
            OZAKI_CRT_APPLY_BETA_UNIT_PAIR(r0, r1, c01, bkind)
            C_out4[c_base4] = uint4(r0.x, r0.y, r1.x, r1.y);
            nf = u2_is_nonfinite(r0) || u2_is_nonfinite(r1);
            uint4 c23 = (bkind != 0) ? C_out4[c_base4 + 1u] : uint4(0u);
            uint2 r2 = crt_finish_pow2<Tables, 2>(partial, approx.z, -(mu + nu4.z), asign, aexp);
            uint2 r3 = crt_finish_pow2<Tables, 3>(partial, approx.w, -(mu + nu4.w), asign, aexp);
            OZAKI_CRT_APPLY_BETA_UNIT_PAIR(r2, r3, c23, bkind)
            C_out4[c_base4 + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);
            nf = nf || u2_is_nonfinite(r2) || u2_is_nonfinite(r3);
        } else {
            uint2 r0 = crt_finish_pow2<Tables, 0>(partial, approx.x, -(mu + nu4.x), asign, aexp);
            uint2 r1 = crt_finish_pow2<Tables, 1>(partial, approx.y, -(mu + nu4.y), asign, aexp);
            uint2 r2 = crt_finish_pow2<Tables, 2>(partial, approx.z, -(mu + nu4.z), asign, aexp);
            uint2 r3 = crt_finish_pow2<Tables, 3>(partial, approx.w, -(mu + nu4.w), asign, aexp);
            nf = upper_only
                ? store_epilogue_pow2_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, bkind)
                : store_epilogue_pow2_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, bkind);
        }
    }
    if (nf) atomic_store_explicit(out_nf, 1u, memory_order_relaxed);
}
#undef OZAKI_CRT_APPLY_BETA_UNIT_PAIR

template <typename Tables>
inline void crt_const_colmajor_pow2_tile(
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,
    device uint2 *C_out, constant ozaki_mtl_crt_params_t &p,
    constant ozaki_mtl_crt_epilogue_t &ep, device atomic_uint *out_nf,
    threadgroup uint2 sh[16][33], uint2 tgid, uint2 tid)
{
    uint col_blk = tgid.x * 16u;
    uint row_blk = tgid.y * 32u;
    int row = (int)(row_blk + tid.y);
    int col4 = (int)((col_blk >> 2) + tid.x);
    int n4 = p.N >> 2;
    if (row < p.M && col4 < n4) {
        size_t ps4 = (size_t)p.M * (size_t)n4;
        size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
        uint lc = tid.x << 2;
        uint lr = tid.y;
        if constexpr (Tables::limbs <= 9) {
            OZAKI_CRT_DECL_AND_ACCUM(Tables, C_rem4, ps4, idx4)
            int mu = mu_A[row];
            int4 nu4 = nu_B4[col4];
            int asign = ep.alpha_sign;
            int aexp = ep.alpha_exp2;
            int sc0 = clamp_f64_scale((int64_t)(-(mu + nu4.x)) + (int64_t)aexp);
            int sc1 = clamp_f64_scale((int64_t)(-(mu + nu4.y)) + (int64_t)aexp);
            int sc2 = clamp_f64_scale((int64_t)(-(mu + nu4.z)) + (int64_t)aexp);
            int sc3 = clamp_f64_scale((int64_t)(-(mu + nu4.w)) + (int64_t)aexp);
            sh[lc + 0u][lr] = crt_pack_scalar<Tables, false>(OZAKI_CRT_LANE_ARGS(x), sc0, asign, nullptr);
            sh[lc + 1u][lr] = crt_pack_scalar<Tables, false>(OZAKI_CRT_LANE_ARGS(y), sc1, asign, nullptr);
            sh[lc + 2u][lr] = crt_pack_scalar<Tables, false>(OZAKI_CRT_LANE_ARGS(z), sc2, asign, nullptr);
            sh[lc + 3u][lr] = crt_pack_scalar<Tables, false>(OZAKI_CRT_LANE_ARGS(w), sc3, asign, nullptr);
        } else {
            uint4 partial[Tables::limbs] = {};
            float4 approx(0.0f);
            crt_accumulate<Tables>(C_rem4, ps4, idx4, partial, approx);
            int mu = mu_A[row];
            int4 nu4 = nu_B4[col4];
            int asign = ep.alpha_sign;
            int aexp = ep.alpha_exp2;
            sh[lc + 0u][lr] = crt_finish_pow2<Tables, 0>(partial, approx.x, -(mu + nu4.x), asign, aexp);
            sh[lc + 1u][lr] = crt_finish_pow2<Tables, 1>(partial, approx.y, -(mu + nu4.y), asign, aexp);
            sh[lc + 2u][lr] = crt_finish_pow2<Tables, 2>(partial, approx.z, -(mu + nu4.z), asign, aexp);
            sh[lc + 3u][lr] = crt_finish_pow2<Tables, 3>(partial, approx.w, -(mu + nu4.w), asign, aexp);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    store_colmajor_pow2_epilogue(sh, C_out, p.M, p.N, row_blk, col_blk, ep, out_nf, tid.y * 4u + tid.x);
}
#undef OZAKI_CRT_LANE_ARGS
#undef OZAKI_CRT_DECL_AND_ACCUM

// Preserve the helper names used by the exported kernels and the generic dispatcher.
#define OZAKI_CRT_SPECIALIZE(S) \
inline void crt_limb16_const_vec4_s##S##_body( \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4, \
    device uint4 *C_out4, int M, int row, int col4, int n4) \
{ \
    crt_const_vec4_body<CrtTables<S>>(C_rem4, mu_A, nu_B4, C_out4, M, row, col4, n4); \
} \
inline void crt_const_vec4_epilogue_s##S##_quad( \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4, \
    device uint2 *C_out, int M, int row, int col4, int n4, \
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only) \
{ \
    crt_const_vec4_epilogue_quad<CrtTables<S>>(C_rem4, mu_A, nu_B4, C_out, M, row, col4, n4, ep, upper_only); \
} \
inline void crt_const_vec4_ep_pow2_s##S##_quad( \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4, \
    device uint2 *C_out, int M, int row, int col4, int n4, \
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only, device atomic_uint *out_nf) \
{ \
    crt_const_vec4_pow2_quad<CrtTables<S>>(C_rem4, mu_A, nu_B4, C_out, M, row, col4, n4, ep, upper_only, out_nf); \
} \
inline void crt_const_colmajor_ep_pow2_s##S##_tile( \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4, \
    device uint2 *C_out, constant ozaki_mtl_crt_params_t &p, constant ozaki_mtl_crt_epilogue_t &ep, \
    device atomic_uint *out_nf, threadgroup uint2 sh[16][33], uint2 tgid, uint2 tid) \
{ \
    crt_const_colmajor_pow2_tile<CrtTables<S>>(C_rem4, mu_A, nu_B4, C_out, p, ep, out_nf, sh, tgid, tid); \
}

#endif
