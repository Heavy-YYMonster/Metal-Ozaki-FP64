#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#ifndef OZAKI_TILE_SM
#define OZAKI_TILE_SM 32
#endif
#ifndef OZAKI_TILE_SN
#define OZAKI_TILE_SN 32
#endif
#ifndef OZAKI_TILE_NSG
#define OZAKI_TILE_NSG 1
#endif

/* ============================================================================
 * Shared Modular, Tile-Swizzle, Scale, and FP64 Pack Helpers (Zero double!)
 * ============================================================================ */

constant int kZeroExp = -32768;

struct ReciprocalTable { uint value[257]; };
constexpr ReciprocalTable make_reciprocal_table() {
    ReciprocalTable t = {};
    for (uint m = 2; m <= 256; ++m) t.value[m] = 0xffffffffu / m;
    return t;
}
constant constexpr ReciprocalTable kRecip = make_reciprocal_table();

struct ModBiasTable { uint value[257]; };
constexpr ModBiasTable make_mod_bias_table() {
    ModBiasTable t = {};
    for (uint m = 2; m <= 255; ++m) t.value[m] = 0x80000000u % m;
    return t;
}
constant constexpr ModBiasTable kBiasI32 = make_mod_bias_table();

inline uint reduce_u32(uint x, uint m, uint reciprocal) {
    uint r = x - mulhi(x, reciprocal) * m;
    return r >= m ? r - m : r;
}

inline uint pow2_mod_u32(int exp, uint m, uint reciprocal) {
    uint res = 1u, base = 2u;
    for (uint e = (uint)exp; e; e >>= 1) {
        if (e & 1u) res = reduce_u32(res * base, m, reciprocal);
        base = reduce_u32(base * base, m, reciprocal);
    }
    return res;
}

inline int8_t center_mod_u8(uint r, uint m) {
    uint hc = (m + 1u) >> 1u;
    return (r >= hc) ? (int8_t)((int32_t)r - (int32_t)m) : (int8_t)r;
}

inline int8_t center_i32_odd_fast(int p, int m_i, float inv_m, int hc) {
    int q = (int)rint(float(p) * inv_m);
    int r = p - q * m_i;
    if (r >= hc) r -= m_i;
    else if (r <= -hc) r += m_i;
    return (int8_t)r;
}

inline uint2 swizzle_tile_xy(uint2 tgid_xy, int tiles_n, int tiles_m, int swizzle_log2) {
    if (swizzle_log2 <= 0 || tiles_n <= 0 || tiles_m <= 0) return tgid_xy;
    const uint sw = (uint)(swizzle_log2 > 4 ? 4 : swizzle_log2);
    const uint group_n = 1u << sw;
    const uint tn = (uint)tiles_n;
    const uint tm = (uint)tiles_m;
    const uint idx = tgid_xy.y * tn + tgid_xy.x;
    const uint band_tiles = tm * group_n;
    const uint band = idx / band_tiles;
    const uint band_x0 = band << sw;
    const uint in_band = idx - band * band_tiles;
    const uint band_w = (tn - band_x0 < group_n) ? (tn - band_x0) : group_n;
    const uint out_y = in_band / band_w;
    const uint out_x = band_x0 + (in_band - out_y * band_w);
    return uint2(out_x, out_y);
}

inline void fast_scale_accum_exact(uint2 bits, thread int &cur_peak, thread float &cur_sum) {
    uint stored_exp = (bits.y >> 20) & 0x7FFu;
    if (stored_exp != 0u) {
        if (stored_exp == 0x7FFu) {
            cur_peak = 1024;
            cur_sum = 0.0f;
            return;
        }
        if (cur_peak > 1023) return;
        int exponent = (int)stored_exp - 1023;
        uint mant23 = ((bits.y & 0xFFFFFu) << 3) | (bits.x >> 29);
        if (exponent > cur_peak) {
            if (cur_peak != kZeroExp) {
                int shift = cur_peak - exponent;
                cur_sum = (shift >= -50) ? ldexp(cur_sum, 2 * shift) : 0.0f;
            }
            cur_peak = exponent;
            float val = as_type<float>(0x3F800000u | mant23);
            cur_sum = fma(val, val, cur_sum);
        } else {
            int delta = exponent - cur_peak;
            if (delta >= -40) {
                float val = as_type<float>(((uint)(delta + 127) << 23) | mant23);
                cur_sum = fma(val, val, cur_sum);
            }
        }
        return;
    }
    uint hi = bits.y & 0xFFFFFu;
    if ((hi | bits.x) == 0u || cur_peak > 1023) return;
    int exponent = (hi != 0u) ? (63 - (int)clz(hi) - 1074) : (31 - (int)clz(bits.x) - 1074);
    int cut = (exponent + 1074) - 23;
    uint64_t sig = ((uint64_t)hi << 32) | (uint64_t)bits.x;
    uint top24 = (uint)(cut >= 0 ? (sig >> cut) : (sig << -cut));
    uint mant23 = top24 & 0x7FFFFFu;
    if (exponent > cur_peak) {
        if (cur_peak != kZeroExp) {
            int shift = cur_peak - exponent;
            cur_sum = (shift >= -50) ? ldexp(cur_sum, 2 * shift) : 0.0f;
        }
        cur_peak = exponent;
        float val = as_type<float>(0x3F800000u | mant23);
        cur_sum = fma(val, val, cur_sum);
    } else {
        int delta = exponent - cur_peak;
        if (delta >= -40) {
            float val = as_type<float>(((uint)(delta + 127) << 23) | mant23);
            cur_sum = fma(val, val, cur_sum);
        }
    }
}

inline void fast_accum_branchless(uint2 bits, thread uint &max_u, thread float &sum_sq, thread uint &extreme) {
    uint u = bits.y & 0x7FFFFFFFu;
    uint se = u >> 20;
    bool is_zero = ((u | bits.x) == 0u);
    bool in_range = ((se - 969u) <= 108u);
    extreme |= (!is_zero && !in_range) ? 1u : 0u;
    uint f_bits = in_range ? (((u - (896u << 20)) << 3) | (bits.x >> 29)) : 0u;
    float fv = as_type<float>(f_bits);
    sum_sq = fma(fv, fv, sum_sq);
    max_u = max(max_u, in_range ? u : 0u);
}

/* ============================================================================
 * EncElem Preparation (shared by real s=16 and complex 2M s=18 encoders)
 * ============================================================================ */

constant uint kEncFlagSign     = 1u;
constant uint kEncFlagZero     = 2u;
constant uint kEncFlagBigShift = 4u;

struct EncElem {
    uint u_hi;
    uint u_lo;
    uint flags;
    int  total_shift;
};

inline EncElem prep_u2_elem(uint2 p, int sh) {
    uint sign = (p.y >> 31) & 1u;
    uint bexp = (p.y >> 20) & 0x7FFu;
    uint frac_hi = p.y & 0xFFFFFu;
    uint lo32 = p.x;
    if (bexp == 0u && frac_hi == 0u && lo32 == 0u) return {0u, 0u, kEncFlagZero, 0};

    int exp_unbiased;
    uint hi21;
    if (bexp == 0u) {
        exp_unbiased = -1022;
        hi21 = frac_hi;
    } else {
        exp_unbiased = (int)bexp - 1023;
        hi21 = (1u << 20) | frac_hi;
    }

    int total_shift = exp_unbiased - 52 + sh;
    if (total_shift <= -53) return {0u, 0u, kEncFlagZero, 0};
    if (total_shift > 24) return {hi21, lo32, sign | kEncFlagBigShift, total_shift};

    uint u_hi = hi21, u_lo = lo32, lshift = 0u;
    if (total_shift < 0) {
        int rsh = -total_shift;
        if (rsh >= 32) {
            u_lo = hi21 >> (uint)(rsh - 32);
            u_hi = 0u;
        } else {
            u_lo = (lo32 >> (uint)rsh) | (hi21 << (uint)(32 - rsh));
            u_hi = hi21 >> (uint)rsh;
        }
        if (u_lo == 0u && u_hi == 0u) return {0u, 0u, kEncFlagZero, 0};
    } else if (total_shift <= 11) {
        if (total_shift > 0) {
            uint sh_l = (uint)total_shift;
            u_hi = (hi21 << sh_l) | (lo32 >> (32u - sh_l));
            u_lo = lo32 << sh_l;
        }
    } else {
        lshift = (uint)total_shift;
    }
    return {u_hi, u_lo, sign | (lshift << 3), total_shift};
}

inline uint mod_general_u32(EncElem el, uint m, uint recip, uint r48, uint r32, uint r16) {
    if ((el.flags & kEncFlagZero) != 0u) return 0u;
    ushort2 hi16 = as_type<ushort2>(el.u_hi);
    ushort2 lo16 = as_type<ushort2>(el.u_lo);
    uint sum = (uint)hi16.y * r48 + (uint)hi16.x * r32 + (uint)lo16.y * r16 + (uint)lo16.x;
    uint e = reduce_u32(sum, m, recip);
    if ((el.flags & kEncFlagBigShift) != 0u) {
        e = reduce_u32(e * pow2_mod_u32(el.total_shift, m, recip), m, recip);
    } else {
        uint lshift = el.flags >> 3;
        if (lshift != 0u) e = reduce_u32(e << lshift, m, recip);
    }
    if ((el.flags & kEncFlagSign) != 0u && e != 0u) e = m - e;
    return e;
}

inline uint2 pack_f64_u2(int sign, int exp_unbiased, uint64_t sig53) {
    uint sbit = ((uint)(sign & 1)) << 31;
    if (exp_unbiased >= 1024) return uint2(0u, sbit | (0x7FFu << 20));
    if (sig53 == 0ULL) return uint2(0u, sbit);
    if (exp_unbiased == -1022 && (sig53 >> 52) == 0ULL) {
        return uint2((uint)(sig53 & 0xFFFFFFFFULL), sbit | (uint)((sig53 >> 32) & 0xFFFFFu));
    }
    uint bexp = (uint)(exp_unbiased + 1023);
    uint64_t frac52 = sig53 & ((1ULL << 52) - 1ULL);
    return uint2((uint)(frac52 & 0xFFFFFFFFULL), sbit | (bexp << 20) | (uint)((frac52 >> 32) & 0xFFFFFu));
}

inline int clamp_f64_scale(int64_t s64) {
    if (s64 > 4096LL) return 4096;
    if (s64 < -4096LL) return -4096;
    return (int)s64;
}

inline uint2 u32x4_to_f64_rne_u2(int sign, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int exp2_scale) {
    int top_word;
    uint32_t hi32, mid32, lo32, tail_or;
    if (w3 != 0u)      { top_word = 3; hi32 = w3; mid32 = w2; lo32 = w1; tail_or = w0; }
    else if (w2 != 0u) { top_word = 2; hi32 = w2; mid32 = w1; lo32 = w0; tail_or = 0u; }
    else if (w1 != 0u) { top_word = 1; hi32 = w1; mid32 = w0; lo32 = 0u; tail_or = 0u; }
    else if (w0 != 0u) { top_word = 0; hi32 = w0; mid32 = 0u; lo32 = 0u; tail_or = 0u; }
    else return pack_f64_u2(0, 0, 0ULL);

    int lz = (int)clz(hi32);
    int msb_bit = top_word * 32 + (31 - lz);
    int E = msb_bit + exp2_scale;
    if (E >= 1024) return pack_f64_u2(sign, 1024, 0ULL);

    uint64_t hm = ((uint64_t)hi32 << 32) | (uint64_t)mid32;
    uint64_t norm_hi = (lz == 0) ? hm : ((hm << lz) | ((uint64_t)lo32 >> (32 - lz)));
    uint32_t norm_lo = (lz == 0) ? lo32 : (lo32 << lz);
    bool low_nonzero = (norm_lo != 0u) || (tail_or != 0u);

    if (E >= -1022) {
        uint64_t sig53 = norm_hi >> 11;
        uint64_t guard = (norm_hi >> 10) & 1ULL;
        bool sticky = ((norm_hi & 0x3FFULL) != 0ULL) || low_nonzero;
        if (guard != 0ULL && (sticky || ((sig53 & 1ULL) != 0ULL))) {
            sig53++;
            if (sig53 == (1ULL << 53)) { sig53 >>= 1; E++; }
        }
        return pack_f64_u2(sign, E, sig53);
    }
    int shift = -1011 - E;
    if (shift > 64) return pack_f64_u2(sign, 0, 0ULL);
    if (shift == 64) {
        bool sticky = ((norm_hi & 0x7FFFFFFFFFFFFFFFULL) != 0ULL) || low_nonzero;
        return sticky ? pack_f64_u2(sign, -1022, 1ULL) : pack_f64_u2(sign, 0, 0ULL);
    }
    uint64_t sig = norm_hi >> shift;
    uint64_t guard = (norm_hi >> (shift - 1)) & 1ULL;
    bool sticky = ((norm_hi & ((1ULL << (shift - 1)) - 1ULL)) != 0ULL) || low_nonzero;
    if (guard != 0ULL && (sticky || ((sig & 1ULL) != 0ULL))) sig++;
    return pack_f64_u2(sign, -1022, sig);
}

inline uint2 u32x5_to_f64_rne_u2(int sign, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, int exp2_scale) {
    int top_word;
    uint32_t hi32, mid32, lo32, tail_or;
    if (w4 != 0u)      { top_word = 4; hi32 = w4; mid32 = w3; lo32 = w2; tail_or = w1 | w0; }
    else if (w3 != 0u) { top_word = 3; hi32 = w3; mid32 = w2; lo32 = w1; tail_or = w0; }
    else if (w2 != 0u) { top_word = 2; hi32 = w2; mid32 = w1; lo32 = w0; tail_or = 0u; }
    else if (w1 != 0u) { top_word = 1; hi32 = w1; mid32 = w0; lo32 = 0u; tail_or = 0u; }
    else if (w0 != 0u) { top_word = 0; hi32 = w0; mid32 = 0u; lo32 = 0u; tail_or = 0u; }
    else return pack_f64_u2(0, 0, 0ULL);

    int lz = (int)clz(hi32);
    int msb_bit = top_word * 32 + (31 - lz);
    int E = msb_bit + exp2_scale;
    if (E >= 1024) return pack_f64_u2(sign, 1024, 0ULL);

    uint64_t hm = ((uint64_t)hi32 << 32) | (uint64_t)mid32;
    uint64_t norm_hi = (lz == 0) ? hm : ((hm << lz) | ((uint64_t)lo32 >> (32 - lz)));
    uint32_t norm_lo = (lz == 0) ? lo32 : (lo32 << lz);
    bool low_nonzero = (norm_lo != 0u) || (tail_or != 0u);

    if (E >= -1022) {
        uint64_t sig53 = norm_hi >> 11;
        uint64_t guard = (norm_hi >> 10) & 1ULL;
        bool sticky = ((norm_hi & 0x3FFULL) != 0ULL) || low_nonzero;
        if (guard != 0ULL && (sticky || ((sig53 & 1ULL) != 0ULL))) {
            sig53++;
            if (sig53 == (1ULL << 53)) { sig53 >>= 1; E++; }
        }
        return pack_f64_u2(sign, E, sig53);
    }
    int shift = -1011 - E;
    if (shift > 64) return pack_f64_u2(sign, 0, 0ULL);
    if (shift == 64) {
        bool sticky = ((norm_hi & 0x7FFFFFFFFFFFFFFFULL) != 0ULL) || low_nonzero;
        return sticky ? pack_f64_u2(sign, -1022, 1ULL) : pack_f64_u2(sign, 0, 0ULL);
    }
    uint64_t sig = norm_hi >> shift;
    uint64_t guard = (norm_hi >> (shift - 1)) & 1ULL;
    bool sticky = ((norm_hi & ((1ULL << (shift - 1)) - 1ULL)) != 0ULL) || low_nonzero;
    if (guard != 0ULL && (sticky || ((sig & 1ULL) != 0ULL))) sig++;
    return pack_f64_u2(sign, -1022, sig);
}

inline int8_t real_enc_odd_fast(uint u_hi, uint u_lo, bool is_neg, int m_i, float inv_m, uint r48, uint r32, uint r16, int hc) {
    ushort2 hi16 = as_type<ushort2>(u_hi);
    ushort2 lo16 = as_type<ushort2>(u_lo);
    uint sum = (uint)hi16.y * r48 + (uint)hi16.x * r32 + (uint)lo16.y * r16 + (uint)lo16.x;
    int q = (int)rint(float(sum) * inv_m);
    int r = (int)sum - q * m_i;
    if (r >= hc) r -= m_i;
    else if (r <= -hc) r += m_i;
    return (int8_t)(is_neg ? -r : r);
}

/* ============================================================================
 * PRODUCTION GPU-BATCHED DGEMM (s in {8..12, 14..18}, tgid.z = b*s+t)
 * ============================================================================
 * Supports RowMajor & ColMajor (via host C^T swap), NoTrans & Trans for both
 * A and B, arbitrary lda/ldb/ldc & batch strides (including 0 broadcast),
 * exact bit-identical FAST scaling (matching ozaki_scaling.metal with non-finite
 * and floor-boundary guards), general alpha/beta single-rounding epilogue,
 * and pre-write C protection via status_flag[0]. Zero double in shaders! */

struct ozaki_batched_prod_params_t {
    int32_t  M;
    int32_t  N;
    int32_t  K;
    int32_t  M_pad;
    int32_t  N_pad;
    int32_t  K_pad;
    int32_t  batch_count;
    int32_t  s;
    int32_t  swizzle_log2;
    uint32_t a_ld;
    uint32_t b_ld;
    uint32_t c_ld;
    uint64_t a_batch_stride;
    uint64_t b_batch_stride;
    uint64_t c_batch_stride;
    uint32_t c_vec4_aligned;
    int32_t  half_budget_int;
    float    half_budget_frac;
    float    inv_one_minus_margin_direct;
    float    inv_one_plus_margin_direct;
    float    inv_one_minus_margin_trans;
    float    inv_one_plus_margin_trans;
    float    fp32_margin;
    float    max_norm_square;
    uint32_t allow_gpu_accept;
    uint32_t a_plane_stride;
    uint32_t b_plane_stride;
    uint32_t c_plane_stride;
    uint32_t pad_align;
};

static_assert(sizeof(ozaki_batched_prod_params_t) == 128, "ozaki_batched_prod_params_t size mismatch");

struct ozaki_batched_op_desc_t {
    int32_t  vecs;
    int32_t  k_len;
    int32_t  vecs_pad;
    int32_t  k_pad;
    uint32_t ld;
    uint32_t flags;        /* bit 0: 16B-aligned rows (uint4 loads safe) */
    uint64_t batch_stride;
    uint32_t plane_stride; /* bytes per (b, t) plane in output planes (16B aligned) */
    uint32_t pad1;
};

static_assert(sizeof(ozaki_batched_op_desc_t) == 40, "ozaki_batched_op_desc_t size mismatch");

struct ozaki_batched_prod_epilogue_t {
    int32_t  alpha_kind;     /* 0=zero, 1=one, 2=pow2, 3=general */
    int32_t  alpha_sign;
    int32_t  alpha_exp2;
    int32_t  alpha_nlimbs;
    uint16_t alpha_limbs[4];
    int32_t  beta_kind;      /* 0=zero, 1=+1, 2=-1, 3=general */
    int32_t  pad0;
    uint32_t beta_lo;
    uint32_t beta_hi;
    uint32_t c_row_stride;
    uint32_t c_col_stride;
};

static_assert(sizeof(ozaki_batched_prod_epilogue_t) == 48, "ozaki_batched_prod_epilogue_t size mismatch");

struct ozaki_batched_finite_desc_t {
    uint32_t rows;
    uint32_t cols;
    uint32_t ld;
    uint32_t batch_count;
    uint64_t batch_stride;
};

static_assert(sizeof(ozaki_batched_finite_desc_t) == 24, "ozaki_batched_finite_desc_t size mismatch");

/* Standard moduli tables for s <= 18 */
constant constexpr int kStdMi18[18] = {
    256, 255, 253, 251, 247, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191, 181, 179
};
constant constexpr int kStdHc18[18] = {
    128, 128, 127, 126, 124, 120, 117, 115, 114, 112, 109, 106, 100, 99, 97, 96, 91, 90
};
constant constexpr float kStdInv18[18] = {
    0x1p-8f, 0x1.010102p-8f, 0x1.03091cp-8f, 0x1.05198p-8f,
    0x1.0953f4p-8f, 0x1.12358ep-8f, 0x1.194538p-8f, 0x1.1e2ef4p-8f,
    0x1.20b47p-8f, 0x1.25e228p-8f, 0x1.2e025cp-8f, 0x1.3698ep-8f,
    0x1.49539ep-8f, 0x1.4cab88p-8f, 0x1.539094p-8f, 0x1.571ed4p-8f,
    0x1.6a13cep-8f, 0x1.6e1f76p-8f
};
constant constexpr uint kStdR16_18[18] = {
    0u, 1u, 9u, 25u, 81u, 50u, 63u, 42u, 160u, 197u, 2u, 126u, 65u, 132u, 109u, 23u, 14u, 22u
};
constant constexpr uint kStdR32_18[18] = {
    0u, 1u, 81u, 123u, 139u, 110u, 8u, 161u, 176u, 7u, 4u, 51u, 46u, 88u, 108u, 147u, 15u, 126u
};
constant constexpr uint kStdR48_18[18] = {
    0u, 1u, 223u, 63u, 144u, 3u, 38u, 121u, 12u, 41u, 8u, 96u, 5u, 190u, 192u, 134u, 29u, 87u
};

constant constexpr uint kS16_W[16][8] = {
    {54017u, 55843u, 48575u, 1731u, 4507u, 18358u, 30898u, 1546u},
    {24832u, 21702u, 58688u, 8789u, 28356u, 15501u, 39415u, 1618u},
    {2048u, 10903u, 4425u, 9117u, 8890u, 33405u, 43197u, 5060u},
    {13312u, 60400u, 42197u, 22415u, 57637u, 45838u, 1229u, 2282u},
    {58112u, 37596u, 65203u, 19321u, 4783u, 6250u, 6761u, 8014u},
    {18432u, 16161u, 64392u, 33377u, 50510u, 10082u, 37579u, 2537u},
    {23296u, 54485u, 8100u, 57035u, 22300u, 18183u, 43349u, 6832u},
    {2304u, 52669u, 39926u, 18636u, 14747u, 7851u, 34646u, 3641u},
    {39680u, 61498u, 28121u, 20848u, 32050u, 51173u, 31118u, 7087u},
    {45056u, 27547u, 30963u, 20700u, 49976u, 27394u, 816u, 6648u},
    {26112u, 5081u, 60867u, 48359u, 53416u, 43912u, 60635u, 6598u},
    {21504u, 22862u, 56905u, 29156u, 57291u, 20253u, 44830u, 159u},
    {61440u, 54672u, 50701u, 8384u, 27585u, 5883u, 50520u, 4740u},
    {37376u, 118u, 40794u, 10733u, 31194u, 46080u, 37841u, 5729u},
    {256u, 43078u, 64229u, 5684u, 47844u, 12924u, 33301u, 4844u},
    {61696u, 13776u, 19147u, 62351u, 27402u, 57576u, 6633u, 44u},
};
constant constexpr float kS16_Q[16] = {
    0x1.78p-3f, 0x1.89898ap-3f, 0x1.339adp-1f, 0x1.156b18p-2f,
    0x1.e72022p-1f, 0x1.347c4p-2f, 0x1.9f5034p-1f, 0x1.bab0ap-2f,
    0x1.aecd4p-1f, 0x1.9416f6p-1f, 0x1.911b22p-1f, 0x1.3698ep-6f,
    0x1.20292ap-1f, 0x1.5c4392p-1f, 0x1.26776p-1f, 0x1.571ed4p-8f,
};
constant constexpr int kS16_M[8] = {52992, 9955, 52637, 47080, 56619, 52583, 21886, 8423};
constant constexpr uint32_t kS16_M32[4] = {0x26e3cf00u, 0xb7e8cd9du, 0xcd67dd2bu, 0x20e7557eu};
constant constexpr uint32_t kS16_H32[4] = {0x9371e780u, 0xdbf466ceu, 0x66b3ee95u, 0x1073aabfu};

/* Remaining compile-time CRT constants for s in {8..12, 14, 15, 17, 18}. */
constant constexpr uint kS8_W[8][4] = {
    {19201u, 40206u, 12037u, 22651u},
    {37376u, 41840u, 29966u, 33109u},
    {2560u, 43891u, 15587u, 16502u},
    {16128u, 8110u, 9291u, 9056u},
    {19200u, 53290u, 18715u, 19720u},
    {49920u, 405u, 52251u, 17274u},
    {9984u, 34844u, 19090u, 597u},
    {9216u, 31779u, 31313u, 20257u},
};
constant constexpr float kS8_Q[8] = {
    0x1.f4p-2f, 0x1.6d6d6ep-1f, 0x1.6c44cep-2f, 0x1.8fcf0cp-3f,
    0x1.b34dbcp-2f, 0x1.7d527ap-2f, 0x1.a5e7d4p-7f, 0x1.bf295cp-2f,
};
constant constexpr int kS8_M[4] = {54528, 62943, 40905, 46389};
constant constexpr uint32_t kS8_M32[2] = {0xf5dfd500u, 0xb5359fc9u};
constant constexpr uint32_t kS8_H32[2] = {0xfaefea80u, 0x5a9acfe4u};

constant constexpr uint kS9_W[9][5] = {
    {49665u, 35753u, 2386u, 29987u, 19u},
    {39168u, 26622u, 15992u, 16063u, 76u},
    {45056u, 7600u, 63983u, 10596u, 10u},
    {7424u, 5853u, 52931u, 22205u, 72u},
    {37888u, 18798u, 17991u, 6296u, 117u},
    {50176u, 4064u, 53688u, 48809u, 88u},
    {11264u, 4073u, 53944u, 65280u, 79u},
    {26880u, 31717u, 62708u, 39220u, 125u},
    {26368u, 2195u, 53291u, 5813u, 53u},
};
constant constexpr float kS9_Q[9] = {
    0x1.fp-4f, 0x1.e5e5e6p-2f, 0x1.03091cp-4f, 0x1.cd0106p-2f,
    0x1.751e0ep-1f, 0x1.1ac73ap-1f, 0x1.fdcd76p-2f, 0x1.9035a8p-1f,
    0x1.525374p-2f,
};
constant constexpr int kS9_M[5] = {57088, 1401, 45077, 44684, 160};
constant constexpr uint32_t kS9_M32[3] = {0x0579df00u, 0xae8cb015u, 0x000000a0u};
constant constexpr uint32_t kS9_H32[3] = {0x82bcef80u, 0x5746580au, 0x00000050u};

constant constexpr uint kS10_W[10][5] = {
    {6657u, 9124u, 38686u, 374u, 27014u},
    {52224u, 24170u, 12842u, 60794u, 7306u},
    {44288u, 39497u, 5969u, 19705u, 26201u},
    {59904u, 39503u, 61462u, 13490u, 33976u},
    {11264u, 33521u, 52945u, 447u, 16828u},
    {17664u, 30354u, 11974u, 10251u, 25637u},
    {60160u, 50334u, 34157u, 32547u, 5382u},
    {19712u, 53801u, 16835u, 63216u, 25191u},
    {41472u, 54064u, 17204u, 20747u, 5998u},
    {32000u, 49065u, 4831u, 56636u, 5623u},
};
constant constexpr float kS10_Q[10] = {
    0x1.82p-1f, 0x1.a1a1a2p-3f, 0x1.76632ap-1f, 0x1.e57b6ap-1f,
    0x1.e0e82ap-2f, 0x1.6e538cp-1f, 0x1.33a3b6p-3f, 0x1.67f70ep-1f,
    0x1.56d646p-3f, 0x1.416f5ap-3f,
};
constant constexpr int kS10_M[5] = {16640, 50473, 25167, 3213, 35832};
constant constexpr uint32_t kS10_M32[3] = {0xc5294100u, 0x0c8d624fu, 0x00008bf8u};
constant constexpr uint32_t kS10_H32[3] = {0xe294a080u, 0x0646b127u, 0x000045fcu};

constant constexpr uint kS11_W[11][6] = {
    {48129u, 21278u, 42422u, 44093u, 119u, 19u},
    {42496u, 44779u, 49717u, 22318u, 20927u, 49u},
    {1536u, 56145u, 45339u, 34503u, 4498u, 14u},
    {15360u, 22055u, 38278u, 32941u, 22066u, 115u},
    {57856u, 6564u, 35749u, 42898u, 51214u, 29u},
    {54784u, 55455u, 18947u, 8391u, 44449u, 44u},
    {15872u, 64335u, 63803u, 46162u, 29813u, 80u},
    {55808u, 8081u, 54210u, 48502u, 31747u, 42u},
    {46336u, 49040u, 8977u, 25314u, 30938u, 45u},
    {60416u, 34524u, 18279u, 29154u, 50312u, 95u},
    {26624u, 6338u, 61544u, 6511u, 56517u, 56u},
};
constant constexpr float kS11_Q[11] = {
    0x1.48p-3f, 0x1.a9a9aap-2f, 0x1.e5b114p-4f, 0x1.f1b89cp-1f,
    0x1.010954p-2f, 0x1.819b5p-2f, 0x1.5b3172p-1f, 0x1.6eac28p-2f,
    0x1.88754ap-2f, 0x1.9d4606p-1f, 0x1.eac3d6p-2f,
};
constant constexpr int kS11_M[6] = {6400, 8184, 21918, 41944, 42306, 118};
constant constexpr uint32_t kS11_M32[3] = {0x1ff81900u, 0xa3d8559eu, 0x0076a542u};
constant constexpr uint32_t kS11_H32[3] = {0x0ffc0c80u, 0x51ec2acfu, 0x003b52a1u};

constant constexpr uint kS12_W[12][6] = {
    {36097u, 28514u, 7539u, 7550u, 7415u, 14375u},
    {5376u, 35015u, 20512u, 46169u, 51340u, 23659u},
    {44032u, 38575u, 56258u, 34697u, 59038u, 17810u},
    {45824u, 13744u, 39370u, 6746u, 1306u, 1895u},
    {56320u, 22869u, 58322u, 3589u, 15529u, 1216u},
    {61440u, 5971u, 22005u, 581u, 51856u, 5027u},
    {27136u, 31472u, 64677u, 25206u, 13205u, 1504u},
    {47360u, 63979u, 1994u, 56604u, 40614u, 21754u},
    {60160u, 31344u, 42906u, 41257u, 41488u, 19740u},
    {4096u, 208u, 54392u, 58243u, 19341u, 23350u},
    {38144u, 46879u, 43556u, 1337u, 5009u, 6345u},
    {8704u, 15483u, 8298u, 63062u, 38828u, 13525u},
};
constant constexpr float kS12_Q[12] = {
    0x1.26p-1f, 0x1.e3e3e4p-1f, 0x1.6c44cep-1f, 0x1.360e48p-4f,
    0x1.8dfdeep-5f, 0x1.9b5056p-3f, 0x1.ec3922p-5f, 0x1.bcecfe0p-1f,
    0x1.93bc56p-1f, 0x1.dd8f8p-1f, 0x1.038a08p-2f, 0x1.14a026p-1f,
};
constant constexpr int kS12_M[6] = {39680, 22908, 37204, 2894, 13805, 25034};
constant constexpr uint32_t kS12_M32[3] = {0x597c9b00u, 0x0b4e9154u, 0x61ca35edu};
constant constexpr uint32_t kS12_H32[3] = {0x2cbe4d80u, 0x85a748aau, 0x30e51af6u};

constant constexpr uint kS14_W[14][7] = {
    {37889u, 1664u, 9163u, 45821u, 59677u, 56686u, 12225u},
    {42496u, 31894u, 26296u, 4442u, 32208u, 40376u, 7164u},
    {9728u, 37552u, 16565u, 22421u, 12273u, 23799u, 14087u},
    {53760u, 18208u, 33864u, 64612u, 20792u, 8091u, 11813u},
    {58112u, 27811u, 771u, 17392u, 21469u, 12912u, 1273u},
    {46848u, 56743u, 4807u, 2357u, 26266u, 63646u, 2568u},
    {7680u, 8382u, 50895u, 28522u, 9166u, 13967u, 11183u},
    {51456u, 61138u, 46407u, 777u, 9174u, 41972u, 6081u},
    {62208u, 21033u, 27872u, 50803u, 42949u, 65436u, 13259u},
    {6912u, 63231u, 27599u, 50503u, 52751u, 56749u, 10005u},
    {63488u, 23513u, 23484u, 12814u, 15410u, 57949u, 12697u},
    {47616u, 48080u, 33838u, 53238u, 28136u, 15423u, 12349u},
    {54528u, 38569u, 33210u, 6753u, 32317u, 49618u, 225u},
    {16384u, 63263u, 9315u, 33982u, 53490u, 3066u, 4865u},
};
constant constexpr float kS14_Q[14] = {
    0x1.a2p-1f, 0x1.e9e9eap-2f, 0x1.e1a4eep-1f, 0x1.93e372p-1f,
    0x1.5c3e3p-4f, 0x1.5f549ep-3f, 0x1.7e5a18p-1f, 0x1.9fdc3ap-2f,
    0x1.c55b5ap-1f, 0x1.561942p-1f, 0x1.b22364p-1f, 0x1.a637dp-1f,
    0x1.edfd6ep-7f, 0x1.4cab88p-2f,
};
constant constexpr int kS14_M[7] = {12544, 46252, 18435, 32921, 2858, 14560, 14975};
constant constexpr uint32_t kS14_M32[4] = {0xb4ac3100u, 0x80994803u, 0x38e00b2au, 0x00003a7fu};
constant constexpr uint32_t kS14_H32[4] = {0xda561880u, 0x404ca401u, 0x9c700595u, 0x00001d3fu};

constant constexpr uint kS15_W[15][8] = {
    {57345u, 32402u, 33783u, 47660u, 28443u, 34799u, 60856u, 2u},
    {32000u, 50020u, 24748u, 57903u, 24889u, 39902u, 62739u, 30u},
    {46592u, 13195u, 49867u, 44493u, 30681u, 23293u, 7831u, 33u},
    {12544u, 13136u, 48730u, 53763u, 36342u, 58561u, 56117u, 32u},
    {32256u, 34338u, 7430u, 5930u, 25585u, 5142u, 51213u, 31u},
    {40704u, 17307u, 21577u, 18298u, 61406u, 5026u, 52664u, 23u},
    {24832u, 29988u, 8550u, 23192u, 62086u, 64310u, 4771u, 41u},
    {55040u, 37071u, 42719u, 17638u, 61465u, 5176u, 14956u, 25u},
    {64256u, 19875u, 44760u, 6113u, 38490u, 13986u, 18274u, 31u},
    {31232u, 58158u, 42465u, 39654u, 2765u, 41684u, 54310u, 32u},
    {8448u, 49469u, 25980u, 64129u, 33608u, 50242u, 55227u, 27u},
    {33024u, 47067u, 64999u, 38710u, 40618u, 44132u, 24928u, 27u},
    {13568u, 22332u, 33566u, 21468u, 44589u, 5590u, 61591u, 21u},
    {8448u, 57901u, 61171u, 28344u, 35157u, 24290u, 34039u, 40u},
    {25600u, 48719u, 8799u, 25138u, 10042u, 28551u, 31104u, 37u},
};
constant constexpr float kS15_Q[15] = {
    0x1.1p-4f, 0x1.676768p-1f, 0x1.808184p-1f, 0x1.7d734p-1f,
    0x1.70f8bep-1f, 0x1.1459fap-1f, 0x1.dcd758p-1f, 0x1.24e40ep-1f,
    0x1.6b22f6p-1f, 0x1.7d214ap-1f, 0x1.433e86p-1f, 0x1.3de074p-1f,
    0x1.fd6d58p-2f, 0x1.d66a8ep-1f, 0x1.b3113ep-1f,
};
constant constexpr int kS15_M[8] = {61696, 13776, 19147, 62351, 27402, 57576, 6633, 44};
constant constexpr uint32_t kS15_M32[4] = {0x35d0f100u, 0xf38f4acbu, 0xe0e86b0au, 0x002c19e9u};
constant constexpr uint32_t kS15_H32[4] = {0x9ae87880u, 0x79c7a565u, 0xf0743585u, 0x00160cf4u};

constant constexpr uint kS17_W[17][9] = {
    {19969u, 31931u, 27191u, 4419u, 52237u, 54569u, 15231u, 11439u, 19u},
    {17408u, 40121u, 55411u, 27304u, 58703u, 3005u, 24744u, 17063u, 22u},
    {38400u, 59035u, 34389u, 4603u, 45005u, 62410u, 43943u, 25608u, 2u},
    {44800u, 36487u, 20813u, 25103u, 39831u, 16514u, 51099u, 12174u, 19u},
    {29184u, 29364u, 13210u, 64918u, 15048u, 16329u, 53147u, 31242u, 8u},
    {21248u, 404u, 65434u, 6637u, 5929u, 10858u, 15941u, 44654u, 0u},
    {4608u, 4860u, 657u, 51438u, 34365u, 2586u, 49694u, 50418u, 19u},
    {18432u, 54469u, 4601u, 29609u, 32606u, 30335u, 62504u, 45376u, 18u},
    {39936u, 5133u, 11700u, 5422u, 6201u, 32247u, 11222u, 9768u, 6u},
    {65024u, 57491u, 21833u, 14702u, 39737u, 13895u, 26062u, 42001u, 10u},
    {18432u, 14329u, 8476u, 16765u, 44077u, 50343u, 324u, 19363u, 16u},
    {48128u, 65193u, 9476u, 44984u, 39908u, 37082u, 45825u, 5711u, 3u},
    {28160u, 65490u, 5356u, 36268u, 52111u, 24262u, 8239u, 28990u, 4u},
    {56320u, 51697u, 6510u, 60502u, 4471u, 3804u, 44062u, 24045u, 19u},
    {7424u, 8271u, 58623u, 62193u, 54537u, 5399u, 34794u, 45940u, 4u},
    {32512u, 61909u, 49111u, 57837u, 63517u, 21045u, 7380u, 20592u, 2u},
    {24064u, 1723u, 644u, 27141u, 1349u, 62663u, 2736u, 31652u, 8u},
};
constant constexpr float kS17_Q[17] = {
    0x1.a6p-1f, 0x1.e9e9eap-1f, 0x1.a4eeccp-4f, 0x1.a63f3cp-1f,
    0x1.751e0ep-2f, 0x1.dfddbap-6f, 0x1.b31712p-1f, 0x1.9b637ep-1f,
    0x1.0ea92ap-2f, 0x1.d4606ep-2f, 0x1.66a2cep-1f, 0x1.0fc5c4p-3f,
    0x1.87134cp-3f, 0x1.aa3bc6p-1f, 0x1.9dd836p-3f, 0x1.97749cp-4f,
    0x1.75646cp-2f,
};
constant constexpr int kS17_M[9] = {23296, 32529, 24604, 1945, 24553, 14959, 29351, 17295, 23};
constant constexpr uint32_t kS17_M32[5] = {0x7f115b00u, 0x0799601cu, 0x3a6f5fe9u, 0x438f72a7u, 0x00000017u};
constant constexpr uint32_t kS17_H32[5] = {0x3f88ad80u, 0x83ccb00eu, 0x9d37aff4u, 0xa1c7b953u, 0x0000000bu};

constant constexpr uint kS18_W[18][9] = {
    {7937u, 48710u, 37292u, 3687u, 58890u, 8271u, 15684u, 56122u, 1577u},
    {40192u, 51172u, 660u, 7726u, 64805u, 53588u, 8729u, 18085u, 2139u},
    {22272u, 21733u, 43123u, 41565u, 52760u, 18958u, 11793u, 26542u, 444u},
    {28160u, 43243u, 15727u, 40541u, 29135u, 8686u, 39119u, 62370u, 2554u},
    {21760u, 56166u, 38498u, 48016u, 39050u, 62633u, 495u, 4877u, 590u},
    {32000u, 28234u, 20784u, 51863u, 18683u, 15143u, 379u, 24823u, 3676u},
    {64000u, 57031u, 2252u, 29307u, 33079u, 53879u, 54962u, 35923u, 1322u},
    {33536u, 48815u, 33765u, 15134u, 53484u, 13962u, 3924u, 11896u, 3764u},
    {58112u, 6161u, 7298u, 2013u, 60490u, 55763u, 48311u, 16302u, 3100u},
    {22016u, 25036u, 25709u, 17129u, 36613u, 16754u, 20133u, 34886u, 3174u},
    {32000u, 5334u, 54423u, 29525u, 15481u, 46794u, 24981u, 31410u, 4087u},
    {12544u, 5936u, 53600u, 64312u, 12782u, 59173u, 27011u, 24962u, 2585u},
    {7680u, 61672u, 5812u, 1858u, 51744u, 1468u, 19107u, 43573u, 376u},
    {11776u, 15901u, 27169u, 24628u, 17410u, 19486u, 55834u, 62458u, 3508u},
    {43776u, 5884u, 42524u, 16111u, 37924u, 23921u, 626u, 22287u, 237u},
    {29184u, 11720u, 10232u, 3242u, 20881u, 64504u, 52867u, 37975u, 1700u},
    {17408u, 32417u, 53956u, 49021u, 47147u, 18507u, 28176u, 883u, 3405u},
    {58880u, 30693u, 53312u, 21880u, 45798u, 21380u, 25439u, 34767u, 3396u},
};
constant constexpr float kS18_Q[18] = {
    0x1.84p-2f, 0x1.070708p-1f, 0x1.b51f5ep-4f, 0x1.3a22aep-1f,
    0x1.2233d2p-3f, 0x1.c40448p-1f, 0x1.453808p-2f, 0x1.cecfeep-1f,
    0x1.7d2e3cp-1f, 0x1.86505cp-1f, 0x1.f68feep-1f, 0x1.3de074p-1f,
    0x1.727e12p-4f, 0x1.af6e74p-1f, 0x1.d2e6ccp-5f, 0x1.a22d92p-2f,
    0x1.a2a6e6p-1f, 0x1.a19be4p-1f,
};
constant constexpr int kS18_M[9] = {41216, 55586, 13292, 20542, 4080, 56288, 10989, 15693, 4164};
constant constexpr uint32_t kS18_M32[5] = {0xd922a100u, 0x503e33ecu, 0xdbe00ff0u, 0x3d4d2aedu, 0x00001044u};
constant constexpr uint32_t kS18_H32[5] = {0x6c915080u, 0x281f19f6u, 0xedf007f8u, 0x1ea69576u, 0x00000822u};

/* Exact bit-identical shift finalizer (matches ozaki_scaling.metal::ozaki_fast_scale_finalize).
 * status_flag bits: bit0 (1u) = non-finite, bit1 (2u) = floor-boundary ambiguous. */
inline void prod_split_half_log2_f32(float x, thread int &int_part, thread float &frac_part) {
    int e = 0;
    float m = frexp(x, e);
    int is_odd = e & 1;
    int q = (e - is_odd) / 2;
    if (is_odd != 0) m *= 2.0f;
    int_part = q;
    frac_part = 0.5f * log2(m);
}

constant int kAmbiguousShift = (-2147483647 - 1);

inline int prod_finalize_shift_guarded(
    int global_peak, float total_sum,
    int half_budget_int, float half_budget_frac,
    float inv_minus, float inv_plus, float fp32_margin, float max_ns, uint allow_gpu,
    device atomic_uint *status_flag)
{
    if (global_peak > 1023) {
        atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
        return 0;
    }
    if (global_peak == kZeroExp && total_sum == 0.0f) {
        return 0;
    }
    if (allow_gpu == 0u || global_peak < -1074 ||
        !(total_sum >= 1.0f && total_sum <= max_ns)) {
        atomic_fetch_or_explicit(status_flag, 2u, memory_order_relaxed);
        return kAmbiguousShift;
    }
    int q_hi = 0, q_lo = 0;
    float f_hi = 0.0f, f_lo = 0.0f;
    prod_split_half_log2_f32(total_sum * inv_minus, q_hi, f_hi);
    prod_split_half_log2_f32(total_sum * inv_plus, q_lo, f_lo);
    int fl_lo = (half_budget_int - global_peak - q_hi)
              + (int)floor(half_budget_frac - f_hi - fp32_margin);
    int fl_hi = (half_budget_int - global_peak - q_lo)
              + (int)floor(half_budget_frac - f_lo + fp32_margin);
    if (fl_lo == fl_hi) {
        return fl_lo;
    }
    atomic_fetch_or_explicit(status_flag, 2u, memory_order_relaxed);
    return kAmbiguousShift;
}

/* Stage 1 (Direct, large K > 2048): 256 threads/row with uint4 fast path.
 * Grid: (vecs, B, 1), TG: (256, 1, 1) */
kernel void batched_prod_scale_direct_u2(
    device const uint2 *X [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device atomic_uint *status_flag [[buffer(2)]],
    constant ozaki_batched_prod_params_t &p [[buffer(3)]],
    constant ozaki_batched_op_desc_t &op [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    uint vec = tgid.x;
    uint b = tgid.y;
    if ((int)vec >= op.vecs || (int)b >= p.batch_count) return;
    device const uint2 *row_ptr = X + (size_t)b * (size_t)op.batch_stride + (size_t)vec * (size_t)op.ld;

    int cur_peak = kZeroExp;
    float cur_sum = 0.0f;
    uint max_u = 0u, extreme = 0u;
    float sum0 = 0.0f, sum1 = 0.0f;
    if ((op.flags & 1u) != 0u) {
        device const uint4 *row_u4 = reinterpret_cast<device const uint4 *>(row_ptr);
        const uint pairs = (uint)op.k_len >> 1;
        for (uint k = tid; k < pairs; k += 256u) {
            uint4 v = row_u4[k];
            fast_accum_branchless(v.xy, max_u, sum0, extreme);
            fast_accum_branchless(v.zw, max_u, sum1, extreme);
        }
        if (((uint)op.k_len & 1u) != 0u && tid == 0u) {
            fast_accum_branchless(row_ptr[op.k_len - 1], max_u, sum0, extreme);
        }
        if (extreme != 0u) {
            for (uint k = tid; k < pairs; k += 256u) {
                uint4 v = row_u4[k];
                fast_scale_accum_exact(v.xy, cur_peak, cur_sum);
                fast_scale_accum_exact(v.zw, cur_peak, cur_sum);
            }
            if (((uint)op.k_len & 1u) != 0u && tid == 0u) {
                fast_scale_accum_exact(row_ptr[op.k_len - 1], cur_peak, cur_sum);
            }
        } else if (max_u != 0u) {
            cur_peak = (int)(max_u >> 20) - 1023;
            cur_sum = ldexp(sum0 + sum1, -2 * cur_peak);
        }
    } else {
        for (uint k = tid; k < (uint)op.k_len; k += 256u) {
            fast_accum_branchless(row_ptr[k], max_u, sum0, extreme);
        }
        if (extreme != 0u) {
            for (uint k = tid; k < (uint)op.k_len; k += 256u) {
                fast_scale_accum_exact(row_ptr[k], cur_peak, cur_sum);
            }
        } else if (max_u != 0u) {
            cur_peak = (int)(max_u >> 20) - 1023;
            cur_sum = ldexp(sum0, -2 * cur_peak);
        }
    }

    threadgroup int sg_peaks[32];
    threadgroup float sg_sums[32];
    int sg_peak = simd_max(cur_peak);
    if (simd_lane == 0u) sg_peaks[simd_id] = sg_peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int global_peak = sg_peaks[0];
    for (uint i = 1u; i < simd_groups; ++i) global_peak = max(global_peak, sg_peaks[i]);

    float scaled = 0.0f;
    if (global_peak != kZeroExp && global_peak <= 1023 && cur_peak != kZeroExp) {
        int sh = cur_peak - global_peak;
        scaled = (sh >= -50) ? ldexp(cur_sum, 2 * sh) : 0.0f;
    }
    float sg_sum = simd_sum(scaled);
    if (simd_lane == 0u) sg_sums[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float total = 0.0f;
        if (global_peak != kZeroExp && global_peak <= 1023) {
            for (uint i = 0u; i < simd_groups; ++i) total += sg_sums[i];
        }
        shifts_out[(size_t)b * (size_t)op.vecs + (size_t)vec] = prod_finalize_shift_guarded(
            global_peak, total, p.half_budget_int, p.half_budget_frac,
            p.inv_one_minus_margin_direct, p.inv_one_plus_margin_direct,
            p.fp32_margin, p.max_norm_square, p.allow_gpu_accept, status_flag);
    }
}

/* Stage 1 (Direct, K <= 2048): 1 SIMD group (32 threads) per row, 4 rows/TG,
 * ZERO threadgroup_barriers, ZERO shared memory, 16B uint4 loads when aligned.
 * Grid: (ceil(vecs/4), B, 1), TG: (32, 4, 1) */
kernel void batched_prod_scale_direct_simd_u2(
    device const uint2 *X [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device atomic_uint *status_flag [[buffer(2)]],
    constant ozaki_batched_prod_params_t &p [[buffer(3)]],
    constant ozaki_batched_op_desc_t &op [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    const uint vec = tgid.x * 4u + tid.y;
    const uint b = tgid.y;
    if ((int)vec >= op.vecs || (int)b >= p.batch_count) return;
    const uint lane = tid.x;
    device const uint2 *row_ptr = X + (size_t)b * (size_t)op.batch_stride + (size_t)vec * (size_t)op.ld;

    int cur_peak = kZeroExp;
    float cur_sum = 0.0f;
    uint max_u = 0u, extreme = 0u;
    float sum0 = 0.0f, sum1 = 0.0f;
    if ((op.flags & 1u) != 0u) {
        device const uint4 *row_u4 = reinterpret_cast<device const uint4 *>(row_ptr);
        const uint pairs = (uint)op.k_len >> 1;
        for (uint k = lane; k < pairs; k += 32u) {
            uint4 v = row_u4[k];
            fast_accum_branchless(v.xy, max_u, sum0, extreme);
            fast_accum_branchless(v.zw, max_u, sum1, extreme);
        }
        if (((uint)op.k_len & 1u) != 0u && lane == 0u) {
            fast_accum_branchless(row_ptr[op.k_len - 1], max_u, sum0, extreme);
        }
        if (extreme != 0u) {
            for (uint k = lane; k < pairs; k += 32u) {
                uint4 v = row_u4[k];
                fast_scale_accum_exact(v.xy, cur_peak, cur_sum);
                fast_scale_accum_exact(v.zw, cur_peak, cur_sum);
            }
            if (((uint)op.k_len & 1u) != 0u && lane == 0u) {
                fast_scale_accum_exact(row_ptr[op.k_len - 1], cur_peak, cur_sum);
            }
        } else if (max_u != 0u) {
            cur_peak = (int)(max_u >> 20) - 1023;
            cur_sum = ldexp(sum0 + sum1, -2 * cur_peak);
        }
    } else {
        for (uint k = lane; k < (uint)op.k_len; k += 32u) {
            fast_accum_branchless(row_ptr[k], max_u, sum0, extreme);
        }
        if (extreme != 0u) {
            for (uint k = lane; k < (uint)op.k_len; k += 32u) {
                fast_scale_accum_exact(row_ptr[k], cur_peak, cur_sum);
            }
        } else if (max_u != 0u) {
            cur_peak = (int)(max_u >> 20) - 1023;
            cur_sum = ldexp(sum0, -2 * cur_peak);
        }
    }

    int global_peak = simd_max(cur_peak);
    float scaled = 0.0f;
    if (global_peak != kZeroExp && global_peak <= 1023 && cur_peak != kZeroExp) {
        int sh = cur_peak - global_peak;
        scaled = (sh >= -50) ? ldexp(cur_sum, 2 * sh) : 0.0f;
    }
    float total = simd_sum(scaled);
    if (lane == 0u) {
        shifts_out[(size_t)b * (size_t)op.vecs + (size_t)vec] = prod_finalize_shift_guarded(
            global_peak, total, p.half_budget_int, p.half_budget_frac,
            p.inv_one_minus_margin_direct, p.inv_one_plus_margin_direct,
            p.fp32_margin, p.max_norm_square, p.allow_gpu_accept, status_flag);
    }
}

/* Stage 1 (Transposed, K > 256): 16 cols x 16 k_lanes (256 threads), 2x unrolled MLP +
 * simd_shuffle_down on final off=16 step (3 barriers instead of 4).
 * Grid: (ceil(vecs/16), B, 1), TG: (256, 1, 1) */
kernel void batched_prod_scale_trans_u2(
    device const uint2 *X [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device atomic_uint *status_flag [[buffer(2)]],
    constant ozaki_batched_prod_params_t &p [[buffer(3)]],
    constant ozaki_batched_op_desc_t &op [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint col_local = tid & 15u;
    uint k_lane = tid >> 4;
    uint col = tgid.x * 16u + col_local;
    uint b = tgid.y;
    if ((int)b >= p.batch_count) return;
    device const uint2 *mat = X + (size_t)b * (size_t)op.batch_stride;

    int cur_peak = kZeroExp;
    float cur_sum = 0.0f;
    if ((int)col < op.vecs) {
        uint max_u = 0u, extreme = 0u;
        float sum0 = 0.0f, sum1 = 0.0f;
        uint k = k_lane;
        const uint k_lim = (uint)op.k_len;
        const size_t ld_s = (size_t)op.ld;
        for (; k + 16u < k_lim; k += 32u) {
            fast_accum_branchless(mat[(size_t)k * ld_s + (size_t)col], max_u, sum0, extreme);
            fast_accum_branchless(mat[(size_t)(k + 16u) * ld_s + (size_t)col], max_u, sum1, extreme);
        }
        if (k < k_lim) {
            fast_accum_branchless(mat[(size_t)k * ld_s + (size_t)col], max_u, sum0, extreme);
        }
        if (extreme != 0u) {
            for (uint ke = k_lane; ke < k_lim; ke += 16u) {
                fast_scale_accum_exact(mat[(size_t)ke * ld_s + (size_t)col], cur_peak, cur_sum);
            }
        } else if (max_u != 0u) {
            cur_peak = (int)(max_u >> 20) - 1023;
            cur_sum = ldexp(sum0 + sum1, -2 * cur_peak);
        }
    }

    threadgroup int tg_peaks[256];
    threadgroup float tg_sums[256];
    tg_peaks[tid] = cur_peak;
    tg_sums[tid] = cur_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint off = 128u; off >= 32u; off >>= 1) {
        if (tid < off) {
            int p_a = tg_peaks[tid];
            int p_b = tg_peaks[tid + off];
            float s_a = tg_sums[tid];
            float s_b = tg_sums[tid + off];
            int gp = max(p_a, p_b);
            if (gp == kZeroExp || gp > 1023) {
                tg_peaks[tid] = gp;
                tg_sums[tid] = 0.0f;
            } else {
                float sa = (p_a != kZeroExp) ? ((p_a - gp >= -50) ? ldexp(s_a, 2 * (p_a - gp)) : 0.0f) : 0.0f;
                float sb = (p_b != kZeroExp) ? ((p_b - gp >= -50) ? ldexp(s_b, 2 * (p_b - gp)) : 0.0f) : 0.0f;
                tg_peaks[tid] = gp;
                tg_sums[tid] = sa + sb;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 32u) {
        int p_a = tg_peaks[tid];
        float s_a = tg_sums[tid];
        int p_b = simd_shuffle_down(p_a, 16u);
        float s_b = simd_shuffle_down(s_a, 16u);
        if (tid < 16u && (int)col < op.vecs) {
            int gp = max(p_a, p_b);
            float total = 0.0f;
            if (gp != kZeroExp && gp <= 1023) {
                float sa = (p_a != kZeroExp) ? ((p_a - gp >= -50) ? ldexp(s_a, 2 * (p_a - gp)) : 0.0f) : 0.0f;
                float sb = (p_b != kZeroExp) ? ((p_b - gp >= -50) ? ldexp(s_b, 2 * (p_b - gp)) : 0.0f) : 0.0f;
                total = sa + sb;
            }
            shifts_out[(size_t)b * (size_t)op.vecs + (size_t)col] = prod_finalize_shift_guarded(
                gp, total, p.half_budget_int, p.half_budget_frac,
                p.inv_one_minus_margin_trans, p.inv_one_plus_margin_trans,
                p.fp32_margin, p.max_norm_square, p.allow_gpu_accept, status_flag);
        }
    }
}

/* Stage 1 (Transposed, K <= 256): 16 cols x 8 k_lanes (128 threads), 1 KB shared mem,
 * only 2 barriers + simd_shuffle_down (2x TG occupancy for small K).
 * Grid: (ceil(vecs/16), B, 1), TG: (128, 1, 1) */
kernel void batched_prod_scale_trans_128_u2(
    device const uint2 *X [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device atomic_uint *status_flag [[buffer(2)]],
    constant ozaki_batched_prod_params_t &p [[buffer(3)]],
    constant ozaki_batched_op_desc_t &op [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint col_local = tid & 15u;
    uint k_lane = tid >> 4; /* 0..7 */
    uint col = tgid.x * 16u + col_local;
    uint b = tgid.y;
    if ((int)b >= p.batch_count) return;
    device const uint2 *mat = X + (size_t)b * (size_t)op.batch_stride;

    int cur_peak = kZeroExp;
    float cur_sum = 0.0f;
    if ((int)col < op.vecs) {
        uint max_u = 0u, extreme = 0u;
        float sum0 = 0.0f, sum1 = 0.0f;
        uint k = k_lane;
        const uint k_lim = (uint)op.k_len;
        const size_t ld_s = (size_t)op.ld;
        for (; k + 8u < k_lim; k += 16u) {
            fast_accum_branchless(mat[(size_t)k * ld_s + (size_t)col], max_u, sum0, extreme);
            fast_accum_branchless(mat[(size_t)(k + 8u) * ld_s + (size_t)col], max_u, sum1, extreme);
        }
        if (k < k_lim) {
            fast_accum_branchless(mat[(size_t)k * ld_s + (size_t)col], max_u, sum0, extreme);
        }
        if (extreme != 0u) {
            for (uint ke = k_lane; ke < k_lim; ke += 8u) {
                fast_scale_accum_exact(mat[(size_t)ke * ld_s + (size_t)col], cur_peak, cur_sum);
            }
        } else if (max_u != 0u) {
            cur_peak = (int)(max_u >> 20) - 1023;
            cur_sum = ldexp(sum0 + sum1, -2 * cur_peak);
        }
    }

    threadgroup int tg_peaks[128];
    threadgroup float tg_sums[128];
    tg_peaks[tid] = cur_peak;
    tg_sums[tid] = cur_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint off = 64u; off >= 32u; off >>= 1) {
        if (tid < off) {
            int p_a = tg_peaks[tid];
            int p_b = tg_peaks[tid + off];
            float s_a = tg_sums[tid];
            float s_b = tg_sums[tid + off];
            int gp = max(p_a, p_b);
            if (gp == kZeroExp || gp > 1023) {
                tg_peaks[tid] = gp;
                tg_sums[tid] = 0.0f;
            } else {
                float sa = (p_a != kZeroExp) ? ((p_a - gp >= -50) ? ldexp(s_a, 2 * (p_a - gp)) : 0.0f) : 0.0f;
                float sb = (p_b != kZeroExp) ? ((p_b - gp >= -50) ? ldexp(s_b, 2 * (p_b - gp)) : 0.0f) : 0.0f;
                tg_peaks[tid] = gp;
                tg_sums[tid] = sa + sb;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 32u) {
        int p_a = tg_peaks[tid];
        float s_a = tg_sums[tid];
        int p_b = simd_shuffle_down(p_a, 16u);
        float s_b = simd_shuffle_down(s_a, 16u);
        if (tid < 16u && (int)col < op.vecs) {
            int gp = max(p_a, p_b);
            float total = 0.0f;
            if (gp != kZeroExp && gp <= 1023) {
                float sa = (p_a != kZeroExp) ? ((p_a - gp >= -50) ? ldexp(s_a, 2 * (p_a - gp)) : 0.0f) : 0.0f;
                float sb = (p_b != kZeroExp) ? ((p_b - gp >= -50) ? ldexp(s_b, 2 * (p_b - gp)) : 0.0f) : 0.0f;
                total = sa + sb;
            }
            shifts_out[(size_t)b * (size_t)op.vecs + (size_t)col] = prod_finalize_shift_guarded(
                gp, total, p.half_budget_int, p.half_budget_frac,
                p.inv_one_minus_margin_trans, p.inv_one_plus_margin_trans,
                p.fp32_margin, p.max_norm_square, p.allow_gpu_accept, status_flag);
        }
    }
}

/* Stage 1c: Vectorized 128-col coalesced finiteness check across [batch_count, rows, cols].
 * Grid: (ceil(cols/128), ceil(rows/4), batch_count), TG: (32, 4, 1) */
kernel void batched_prod_check_finite_u2(
    device const uint2 *values [[buffer(0)]],
    device atomic_uint *status_flag [[buffer(1)]],
    constant ozaki_batched_finite_desc_t &d [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    uint b = tgid.z;
    if (b >= d.batch_count) return;
    uint row = tgid.y * 4u + tid.y;
    uint blk_col = tgid.x * 128u;
    bool bad = false;
    if (row < d.rows) {
        device const uint2 *row_ptr = values + (size_t)b * (size_t)d.batch_stride + (size_t)row * (size_t)d.ld;
        uint c0 = blk_col + tid.x;
        if (blk_col + 127u < d.cols) {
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
                uint c = c0 + (k << 5);
                if (c < d.cols) {
                    uint2 bv = row_ptr[c];
                    bad |= ((bv.y & 0x7FF00000u) == 0x7FF00000u);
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

/* Stage 2 helper: Emit 4 K-elements across s standard residue planes */
inline void emit_real_quad_prod(
    EncElem e0, EncElem e1, EncElem e2, EncElem e3,
    int s, device char4 *out_c4, size_t plane_stride_c4, size_t dst_c4)
{
    if ((e0.flags & e1.flags & e2.flags & e3.flags & kEncFlagZero) != 0u) {
        for (int t = 0; t < s; ++t) out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(0);
        return;
    }
    const uint any_shift = (e0.flags | e1.flags | e2.flags | e3.flags) & ~(kEncFlagSign | kEncFlagZero);
    if (any_shift == 0u) {
        const bool s0 = (e0.flags & kEncFlagSign) != 0u;
        const bool s1 = (e1.flags & kEncFlagSign) != 0u;
        const bool s2 = (e2.flags & kEncFlagSign) != 0u;
        const bool s3 = (e3.flags & kEncFlagSign) != 0u;
        out_c4[dst_c4] = char4(
            (int8_t)(s0 ? (0u - e0.u_lo) : e0.u_lo),
            (int8_t)(s1 ? (0u - e1.u_lo) : e1.u_lo),
            (int8_t)(s2 ? (0u - e2.u_lo) : e2.u_lo),
            (int8_t)(s3 ? (0u - e3.u_lo) : e3.u_lo));
        if (s == 16) {
            #pragma unroll
            for (int t = 1; t < 16; ++t) {
                out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(
                    real_enc_odd_fast(e0.u_hi, e0.u_lo, s0, kStdMi18[t], kStdInv18[t], kStdR48_18[t], kStdR32_18[t], kStdR16_18[t], kStdHc18[t]),
                    real_enc_odd_fast(e1.u_hi, e1.u_lo, s1, kStdMi18[t], kStdInv18[t], kStdR48_18[t], kStdR32_18[t], kStdR16_18[t], kStdHc18[t]),
                    real_enc_odd_fast(e2.u_hi, e2.u_lo, s2, kStdMi18[t], kStdInv18[t], kStdR48_18[t], kStdR32_18[t], kStdR16_18[t], kStdHc18[t]),
                    real_enc_odd_fast(e3.u_hi, e3.u_lo, s3, kStdMi18[t], kStdInv18[t], kStdR48_18[t], kStdR32_18[t], kStdR16_18[t], kStdHc18[t]));
            }
        } else if (s == 14) {
            #pragma unroll
            for (int t = 1; t < 14; ++t) {
                out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(
                    real_enc_odd_fast(e0.u_hi, e0.u_lo, s0, kStdMi18[t], kStdInv18[t], kStdR48_18[t], kStdR32_18[t], kStdR16_18[t], kStdHc18[t]),
                    real_enc_odd_fast(e1.u_hi, e1.u_lo, s1, kStdMi18[t], kStdInv18[t], kStdR48_18[t], kStdR32_18[t], kStdR16_18[t], kStdHc18[t]),
                    real_enc_odd_fast(e2.u_hi, e2.u_lo, s2, kStdMi18[t], kStdInv18[t], kStdR48_18[t], kStdR32_18[t], kStdR16_18[t], kStdHc18[t]),
                    real_enc_odd_fast(e3.u_hi, e3.u_lo, s3, kStdMi18[t], kStdInv18[t], kStdR48_18[t], kStdR32_18[t], kStdR16_18[t], kStdHc18[t]));
            }
        } else {
            for (int t = 1; t < s; ++t) {
                out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(
                    real_enc_odd_fast(e0.u_hi, e0.u_lo, s0, kStdMi18[t], kStdInv18[t], kStdR48_18[t], kStdR32_18[t], kStdR16_18[t], kStdHc18[t]),
                    real_enc_odd_fast(e1.u_hi, e1.u_lo, s1, kStdMi18[t], kStdInv18[t], kStdR48_18[t], kStdR32_18[t], kStdR16_18[t], kStdHc18[t]),
                    real_enc_odd_fast(e2.u_hi, e2.u_lo, s2, kStdMi18[t], kStdInv18[t], kStdR48_18[t], kStdR32_18[t], kStdR16_18[t], kStdHc18[t]),
                    real_enc_odd_fast(e3.u_hi, e3.u_lo, s3, kStdMi18[t], kStdInv18[t], kStdR48_18[t], kStdR32_18[t], kStdR16_18[t], kStdHc18[t]));
            }
        }
        return;
    }
    auto enc256 = [](EncElem el) -> int8_t {
        if ((el.flags & (kEncFlagZero | kEncFlagBigShift)) != 0u) return 0;
        uint e = (el.u_lo << (el.flags >> 3)) & 255u;
        if ((el.flags & kEncFlagSign) != 0u && e != 0u) e = 256u - e;
        return center_mod_u8(e, 256u);
    };
    out_c4[dst_c4] = char4(enc256(e0), enc256(e1), enc256(e2), enc256(e3));
    for (int t = 1; t < s; ++t) {
        uint m = (uint)kStdMi18[t];
        uint recip = kRecip.value[m];
        out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(
            center_mod_u8(mod_general_u32(e0, m, recip, kStdR48_18[t], kStdR32_18[t], kStdR16_18[t]), m),
            center_mod_u8(mod_general_u32(e1, m, recip, kStdR48_18[t], kStdR32_18[t], kStdR16_18[t]), m),
            center_mod_u8(mod_general_u32(e2, m, recip, kStdR48_18[t], kStdR32_18[t], kStdR16_18[t]), m),
            center_mod_u8(mod_general_u32(e3, m, recip, kStdR48_18[t], kStdR32_18[t], kStdR16_18[t]), m));
    }
}

/* Stage 1+2 Fused (Direct, K <= 2048): Single-pass scale + encode, 1 SIMD group per row,
 * ZERO barriers, ZERO shared mem. For K <= 128, keeps entire row in registers (zero L1 re-read!);
 * for 128 < K <= 2048, Pass 2 encodes straight from hot 128 KB L1D cache with 128B writes.
 * Grid: (ceil(vecs_pad/4), B, 1), TG: (32, 4, 1) */
kernel void batched_prod_fused_se_direct_simd_u2(
    device const uint2 *X [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device int8_t *planes [[buffer(2)]],
    device atomic_uint *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    constant ozaki_batched_op_desc_t &op [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    const int vec = (int)(tgid.x * 4u + tid.y);
    const int b = (int)tgid.y;
    if (vec >= op.vecs_pad || b >= p.batch_count) return;
    const uint lane = tid.x;
    const int k_pad4 = op.k_pad >> 2;
    const size_t plane_stride_c4 = (size_t)(op.plane_stride >> 2);
    device char4 *out_c4 = reinterpret_cast<device char4 *>(planes) + (size_t)b * (size_t)p.s * plane_stride_c4;
    const size_t row_dst_c4 = (size_t)vec * (size_t)k_pad4;

    if (vec >= op.vecs) {
        for (int k4 = (int)lane; k4 < k_pad4; k4 += 32) {
            const size_t dst = row_dst_c4 + (size_t)k4;
            for (int t = 0; t < p.s; ++t) out_c4[(size_t)t * plane_stride_c4 + dst] = char4(0);
        }
        return;
    }

    device const uint2 *row_ptr = X + (size_t)b * (size_t)op.batch_stride + (size_t)vec * (size_t)op.ld;
    const bool u4_ok = (op.flags & 1u) != 0u;

    /* Register-resident fast path for K <= 128 (k_pad4 <= 32): single load per element! */
    if (op.k_pad <= 128) {
        const int k0 = (int)(lane << 2);
        uint2 v0 = uint2(0u), v1 = uint2(0u), v2 = uint2(0u), v3 = uint2(0u);
        if (k0 + 3 < op.k_len) {
            if (u4_ok) {
                device const uint4 *row_u4 = reinterpret_cast<device const uint4 *>(row_ptr);
                uint4 q01 = row_u4[lane << 1];
                uint4 q23 = row_u4[(lane << 1) + 1u];
                v0 = q01.xy; v1 = q01.zw; v2 = q23.xy; v3 = q23.zw;
            } else {
                v0 = row_ptr[k0 + 0]; v1 = row_ptr[k0 + 1];
                v2 = row_ptr[k0 + 2]; v3 = row_ptr[k0 + 3];
            }
        } else if (k0 < op.k_len) {
            v0 = row_ptr[k0];
            v1 = (k0 + 1 < op.k_len) ? row_ptr[k0 + 1] : uint2(0u);
            v2 = (k0 + 2 < op.k_len) ? row_ptr[k0 + 2] : uint2(0u);
        }

        int cur_peak = kZeroExp;
        float cur_sum = 0.0f;
        uint max_u = 0u, extreme = 0u;
        float sum0 = 0.0f, sum1 = 0.0f;
        fast_accum_branchless(v0, max_u, sum0, extreme);
        fast_accum_branchless(v1, max_u, sum1, extreme);
        fast_accum_branchless(v2, max_u, sum0, extreme);
        fast_accum_branchless(v3, max_u, sum1, extreme);
        if (extreme != 0u) {
            fast_scale_accum_exact(v0, cur_peak, cur_sum);
            fast_scale_accum_exact(v1, cur_peak, cur_sum);
            fast_scale_accum_exact(v2, cur_peak, cur_sum);
            fast_scale_accum_exact(v3, cur_peak, cur_sum);
        } else if (max_u != 0u) {
            cur_peak = (int)(max_u >> 20) - 1023;
            cur_sum = ldexp(sum0 + sum1, -2 * cur_peak);
        }

        int global_peak = simd_max(cur_peak);
        float scaled = 0.0f;
        if (global_peak != kZeroExp && global_peak <= 1023 && cur_peak != kZeroExp) {
            int dsh = cur_peak - global_peak;
            scaled = (dsh >= -50) ? ldexp(cur_sum, 2 * dsh) : 0.0f;
        }
        float total = simd_sum(scaled);
        int sh = 0;
        uint ok = 1u;
        if (lane == 0u) {
            sh = prod_finalize_shift_guarded(
                global_peak, total, p.half_budget_int, p.half_budget_frac,
                p.inv_one_minus_margin_direct, p.inv_one_plus_margin_direct,
                p.fp32_margin, p.max_norm_square, p.allow_gpu_accept, status_flag);
            shifts_out[(size_t)b * (size_t)op.vecs + (size_t)vec] = sh;
            ok = (global_peak <= 1023 && sh != kAmbiguousShift) ? 1u : 0u;
        }
        sh = simd_broadcast_first(sh);
        ok = simd_broadcast_first(ok);
        if (ok == 0u || (int)lane >= k_pad4) return;
        const size_t dst = row_dst_c4 + (size_t)lane;
        if (k0 >= op.k_len) {
            for (int t = 0; t < p.s; ++t) out_c4[(size_t)t * plane_stride_c4 + dst] = char4(0);
            return;
        }
        emit_real_quad_prod(prep_u2_elem(v0, sh), prep_u2_elem(v1, sh),
                            prep_u2_elem(v2, sh), prep_u2_elem(v3, sh),
                            p.s, out_c4, plane_stride_c4, dst);
        return;
    }

    /* L1-hot two-pass path for 128 < K <= 2048 (ZERO barriers!) */
    int cur_peak = kZeroExp;
    float cur_sum = 0.0f;
    uint max_u = 0u, extreme = 0u;
    float sum0 = 0.0f, sum1 = 0.0f;
    if (u4_ok) {
        device const uint4 *row_u4 = reinterpret_cast<device const uint4 *>(row_ptr);
        const uint pairs = (uint)op.k_len >> 1;
        for (uint k = lane; k < pairs; k += 32u) {
            uint4 v = row_u4[k];
            fast_accum_branchless(v.xy, max_u, sum0, extreme);
            fast_accum_branchless(v.zw, max_u, sum1, extreme);
        }
        if (((uint)op.k_len & 1u) != 0u && lane == 0u) {
            fast_accum_branchless(row_ptr[op.k_len - 1], max_u, sum0, extreme);
        }
        if (extreme != 0u) {
            for (uint k = lane; k < pairs; k += 32u) {
                uint4 v = row_u4[k];
                fast_scale_accum_exact(v.xy, cur_peak, cur_sum);
                fast_scale_accum_exact(v.zw, cur_peak, cur_sum);
            }
            if (((uint)op.k_len & 1u) != 0u && lane == 0u) {
                fast_scale_accum_exact(row_ptr[op.k_len - 1], cur_peak, cur_sum);
            }
        } else if (max_u != 0u) {
            cur_peak = (int)(max_u >> 20) - 1023;
            cur_sum = ldexp(sum0 + sum1, -2 * cur_peak);
        }
    } else {
        for (uint k = lane; k < (uint)op.k_len; k += 32u) {
            fast_accum_branchless(row_ptr[k], max_u, sum0, extreme);
        }
        if (extreme != 0u) {
            for (uint k = lane; k < (uint)op.k_len; k += 32u) {
                fast_scale_accum_exact(row_ptr[k], cur_peak, cur_sum);
            }
        } else if (max_u != 0u) {
            cur_peak = (int)(max_u >> 20) - 1023;
            cur_sum = ldexp(sum0, -2 * cur_peak);
        }
    }

    int global_peak = simd_max(cur_peak);
    float scaled = 0.0f;
    if (global_peak != kZeroExp && global_peak <= 1023 && cur_peak != kZeroExp) {
        int dsh = cur_peak - global_peak;
        scaled = (dsh >= -50) ? ldexp(cur_sum, 2 * dsh) : 0.0f;
    }
    float total = simd_sum(scaled);
    int sh = 0;
    uint ok = 1u;
    if (lane == 0u) {
        sh = prod_finalize_shift_guarded(
            global_peak, total, p.half_budget_int, p.half_budget_frac,
            p.inv_one_minus_margin_direct, p.inv_one_plus_margin_direct,
            p.fp32_margin, p.max_norm_square, p.allow_gpu_accept, status_flag);
        shifts_out[(size_t)b * (size_t)op.vecs + (size_t)vec] = sh;
        ok = (global_peak <= 1023 && sh != kAmbiguousShift) ? 1u : 0u;
    }
    sh = simd_broadcast_first(sh);
    ok = simd_broadcast_first(ok);
    if (ok == 0u) return;

    device const uint4 *row_u4 = reinterpret_cast<device const uint4 *>(row_ptr);
    for (int k4 = (int)lane; k4 < k_pad4; k4 += 32) {
        const size_t dst = row_dst_c4 + (size_t)k4;
        const int k0 = k4 << 2;
        if (k0 >= op.k_len) {
            for (int t = 0; t < p.s; ++t) out_c4[(size_t)t * plane_stride_c4 + dst] = char4(0);
            continue;
        }
        uint2 v0, v1, v2, v3;
        if (k0 + 3 < op.k_len) {
            if (u4_ok) {
                uint4 q01 = row_u4[k4 << 1];
                uint4 q23 = row_u4[(k4 << 1) + 1];
                v0 = q01.xy; v1 = q01.zw; v2 = q23.xy; v3 = q23.zw;
            } else {
                v0 = row_ptr[k0 + 0]; v1 = row_ptr[k0 + 1];
                v2 = row_ptr[k0 + 2]; v3 = row_ptr[k0 + 3];
            }
        } else {
            v0 = row_ptr[k0];
            v1 = (k0 + 1 < op.k_len) ? row_ptr[k0 + 1] : uint2(0u);
            v2 = (k0 + 2 < op.k_len) ? row_ptr[k0 + 2] : uint2(0u);
            v3 = uint2(0u);
        }
        emit_real_quad_prod(prep_u2_elem(v0, sh), prep_u2_elem(v1, sh),
                            prep_u2_elem(v2, sh), prep_u2_elem(v3, sh),
                            p.s, out_c4, plane_stride_c4, dst);
    }
}

/* Stage 1+2 Fused (Transposed, K <= 128): Single-pass load into 16KB XOR-swizzled tile,
 * simultaneous scale + 128B full-cache-line coalesced transposed encode (ZERO L1 re-read!).
 * Grid: (1, ceil(vecs_pad/16), B), TG: (32, 8, 1) */
kernel void batched_prod_fused_se_trans_128_u2(
    device const uint2 *X [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device int8_t *planes [[buffer(2)]],
    device atomic_uint *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    constant ozaki_batched_op_desc_t &op [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup uint2 tile[4][16][32];
    threadgroup int tg_peaks[256];
    threadgroup float tg_sums[256];
    threadgroup int sh_tile[16];
    threadgroup uint ok_tile[16];

    const int b = (int)tgid.z;
    if (b >= p.batch_count) return;
    const uint tid_lin = tid.y * 32u + tid.x;
    const uint v_load = tid.x & 15u;
    const uint k_sub  = (tid.y << 1) | (tid.x >> 4); /* == tid_lin >> 4 */
    const int load_v  = (int)(tgid.y * 16u + v_load);
    const bool v_ok   = (load_v < op.vecs);
    device const uint2 *mat = X + (size_t)b * (size_t)op.batch_stride;
    const size_t ld_s = (size_t)op.ld;

    int cur_peak = kZeroExp;
    float cur_sum = 0.0f;
    uint max_u = 0u, extreme = 0u;
    float sum0 = 0.0f, sum1 = 0.0f;
    #pragma unroll
    for (uint step = 0u; step < 8u; ++step) {
        const uint lk = step * 16u + k_sub;
        const uint k4 = lk >> 2;
        uint2 v = (v_ok && (int)lk < op.k_len)
            ? mat[(size_t)lk * ld_s + (size_t)load_v] : uint2(0u, 0u);
        tile[lk & 3u][v_load][k4 ^ v_load] = v;
        if (v_ok && (int)lk < op.k_len) {
            if ((step & 1u) == 0u) fast_accum_branchless(v, max_u, sum0, extreme);
            else                   fast_accum_branchless(v, max_u, sum1, extreme);
        }
    }
    if (v_ok) {
        if (extreme != 0u) {
            #pragma unroll
            for (uint step = 0u; step < 8u; ++step) {
                const uint lk = step * 16u + k_sub;
                if ((int)lk < op.k_len) {
                    uint2 v = tile[lk & 3u][v_load][(lk >> 2) ^ v_load];
                    fast_scale_accum_exact(v, cur_peak, cur_sum);
                }
            }
        } else if (max_u != 0u) {
            cur_peak = (int)(max_u >> 20) - 1023;
            cur_sum = ldexp(sum0 + sum1, -2 * cur_peak);
        }
    }

    tg_peaks[tid_lin] = cur_peak;
    tg_sums[tid_lin] = cur_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint off = 128u; off >= 32u; off >>= 1) {
        if (tid_lin < off) {
            int p_a = tg_peaks[tid_lin];
            int p_b = tg_peaks[tid_lin + off];
            float s_a = tg_sums[tid_lin];
            float s_b = tg_sums[tid_lin + off];
            int gp = max(p_a, p_b);
            if (gp == kZeroExp || gp > 1023) {
                tg_peaks[tid_lin] = gp;
                tg_sums[tid_lin] = 0.0f;
            } else {
                float sa = (p_a != kZeroExp) ? ((p_a - gp >= -50) ? ldexp(s_a, 2 * (p_a - gp)) : 0.0f) : 0.0f;
                float sb = (p_b != kZeroExp) ? ((p_b - gp >= -50) ? ldexp(s_b, 2 * (p_b - gp)) : 0.0f) : 0.0f;
                tg_peaks[tid_lin] = gp;
                tg_sums[tid_lin] = sa + sb;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid_lin < 32u) {
        int p_a = tg_peaks[tid_lin];
        float s_a = tg_sums[tid_lin];
        int p_b = simd_shuffle_down(p_a, 16u);
        float s_b = simd_shuffle_down(s_a, 16u);
        if (tid_lin < 16u) {
            int gp = max(p_a, p_b);
            float total = 0.0f;
            if (gp != kZeroExp && gp <= 1023) {
                float sa = (p_a != kZeroExp) ? ((p_a - gp >= -50) ? ldexp(s_a, 2 * (p_a - gp)) : 0.0f) : 0.0f;
                float sb = (p_b != kZeroExp) ? ((p_b - gp >= -50) ? ldexp(s_b, 2 * (p_b - gp)) : 0.0f) : 0.0f;
                total = sa + sb;
            }
            int col = (int)(tgid.y * 16u + tid_lin);
            if (col < op.vecs) {
                int sh = prod_finalize_shift_guarded(
                    gp, total, p.half_budget_int, p.half_budget_frac,
                    p.inv_one_minus_margin_trans, p.inv_one_plus_margin_trans,
                    p.fp32_margin, p.max_norm_square, p.allow_gpu_accept, status_flag);
                shifts_out[(size_t)b * (size_t)op.vecs + (size_t)col] = sh;
                sh_tile[tid_lin] = sh;
                ok_tile[tid_lin] = (gp <= 1023 && sh != kAmbiguousShift) ? 1u : 0u;
            } else {
                sh_tile[tid_lin] = 0;
                ok_tile[tid_lin] = 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int k_pad4 = op.k_pad >> 2;
    const int c4 = (int)tid.x;
    if (c4 >= k_pad4) return;
    const int col0 = c4 << 2;
    const size_t plane_stride_c4 = (size_t)(op.plane_stride >> 2);
    device char4 *out_c4 = reinterpret_cast<device char4 *>(planes) + (size_t)b * (size_t)p.s * plane_stride_c4;

    #pragma clang loop unroll(disable)
    for (uint v_pass = 0u; v_pass < 2u; ++v_pass) {
        const uint v_loc = tid.y + v_pass * 8u;
        const int v_idx = (int)(tgid.y * 16u + v_loc);
        if (v_idx >= op.vecs_pad) continue;
        const size_t dst_c4 = (size_t)v_idx * (size_t)k_pad4 + (size_t)c4;
        if (v_idx >= op.vecs || col0 >= op.k_len) {
            for (int t = 0; t < p.s; ++t) out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(0);
            continue;
        }
        if (ok_tile[v_loc] == 0u) continue;
        const int sh = sh_tile[v_loc];
        const uint sw_col = tid.x ^ v_loc;
        emit_real_quad_prod(
            prep_u2_elem(tile[0][v_loc][sw_col], sh),
            (col0 + 1 < op.k_len) ? prep_u2_elem(tile[1][v_loc][sw_col], sh) : EncElem{0u, 0u, kEncFlagZero, 0},
            (col0 + 2 < op.k_len) ? prep_u2_elem(tile[2][v_loc][sw_col], sh) : EncElem{0u, 0u, kEncFlagZero, 0},
            (col0 + 3 < op.k_len) ? prep_u2_elem(tile[3][v_loc][sw_col], sh) : EncElem{0u, 0u, kEncFlagZero, 0},
            p.s, out_c4, plane_stride_c4, dst_c4);
    }
}

/* Stage 1+2 Fused (Transposed, 128 < K <= 512): L1-hot scale + tiled 128B coalesced encode.
 * Grid: (1, ceil(vecs_pad/16), B), TG: (32, 8, 1) */
kernel void batched_prod_fused_se_trans_multi_u2(
    device const uint2 *X [[buffer(0)]],
    device int32_t *shifts_out [[buffer(1)]],
    device int8_t *planes [[buffer(2)]],
    device atomic_uint *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    constant ozaki_batched_op_desc_t &op [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    threadgroup uint2 tile[4][16][32];
    threadgroup int tg_peaks[256];
    threadgroup float tg_sums[256];
    threadgroup int sh_tile[16];
    threadgroup uint ok_tile[16];

    const int b = (int)tgid.z;
    if (b >= p.batch_count) return;
    const uint tid_lin = tid.y * 32u + tid.x;
    const uint v_load = tid.x & 15u;
    const uint k_sub  = (tid.y << 1) | (tid.x >> 4);
    const int load_v  = (int)(tgid.y * 16u + v_load);
    const bool v_ok   = (load_v < op.vecs);
    device const uint2 *mat = X + (size_t)b * (size_t)op.batch_stride;
    const size_t ld_s = (size_t)op.ld;

    int cur_peak = kZeroExp;
    float cur_sum = 0.0f;
    if (v_ok) {
        uint max_u = 0u, extreme = 0u;
        float sum0 = 0.0f, sum1 = 0.0f;
        uint k = k_sub;
        const uint k_lim = (uint)op.k_len;
        for (; k + 16u < k_lim; k += 32u) {
            fast_accum_branchless(mat[(size_t)k * ld_s + (size_t)load_v], max_u, sum0, extreme);
            fast_accum_branchless(mat[(size_t)(k + 16u) * ld_s + (size_t)load_v], max_u, sum1, extreme);
        }
        if (k < k_lim) {
            fast_accum_branchless(mat[(size_t)k * ld_s + (size_t)load_v], max_u, sum0, extreme);
        }
        if (extreme != 0u) {
            for (uint ke = k_sub; ke < k_lim; ke += 16u) {
                fast_scale_accum_exact(mat[(size_t)ke * ld_s + (size_t)load_v], cur_peak, cur_sum);
            }
        } else if (max_u != 0u) {
            cur_peak = (int)(max_u >> 20) - 1023;
            cur_sum = ldexp(sum0 + sum1, -2 * cur_peak);
        }
    }

    tg_peaks[tid_lin] = cur_peak;
    tg_sums[tid_lin] = cur_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint off = 128u; off >= 32u; off >>= 1) {
        if (tid_lin < off) {
            int p_a = tg_peaks[tid_lin];
            int p_b = tg_peaks[tid_lin + off];
            float s_a = tg_sums[tid_lin];
            float s_b = tg_sums[tid_lin + off];
            int gp = max(p_a, p_b);
            if (gp == kZeroExp || gp > 1023) {
                tg_peaks[tid_lin] = gp;
                tg_sums[tid_lin] = 0.0f;
            } else {
                float sa = (p_a != kZeroExp) ? ((p_a - gp >= -50) ? ldexp(s_a, 2 * (p_a - gp)) : 0.0f) : 0.0f;
                float sb = (p_b != kZeroExp) ? ((p_b - gp >= -50) ? ldexp(s_b, 2 * (p_b - gp)) : 0.0f) : 0.0f;
                tg_peaks[tid_lin] = gp;
                tg_sums[tid_lin] = sa + sb;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid_lin < 32u) {
        int p_a = tg_peaks[tid_lin];
        float s_a = tg_sums[tid_lin];
        int p_b = simd_shuffle_down(p_a, 16u);
        float s_b = simd_shuffle_down(s_a, 16u);
        if (tid_lin < 16u) {
            int gp = max(p_a, p_b);
            float total = 0.0f;
            if (gp != kZeroExp && gp <= 1023) {
                float sa = (p_a != kZeroExp) ? ((p_a - gp >= -50) ? ldexp(s_a, 2 * (p_a - gp)) : 0.0f) : 0.0f;
                float sb = (p_b != kZeroExp) ? ((p_b - gp >= -50) ? ldexp(s_b, 2 * (p_b - gp)) : 0.0f) : 0.0f;
                total = sa + sb;
            }
            int col = (int)(tgid.y * 16u + tid_lin);
            if (col < op.vecs) {
                int sh = prod_finalize_shift_guarded(
                    gp, total, p.half_budget_int, p.half_budget_frac,
                    p.inv_one_minus_margin_trans, p.inv_one_plus_margin_trans,
                    p.fp32_margin, p.max_norm_square, p.allow_gpu_accept, status_flag);
                shifts_out[(size_t)b * (size_t)op.vecs + (size_t)col] = sh;
                sh_tile[tid_lin] = sh;
                ok_tile[tid_lin] = (gp <= 1023 && sh != kAmbiguousShift) ? 1u : 0u;
            } else {
                sh_tile[tid_lin] = 0;
                ok_tile[tid_lin] = 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int k_pad4 = op.k_pad >> 2;
    const size_t plane_stride_c4 = (size_t)(op.plane_stride >> 2);
    device char4 *out_c4 = reinterpret_cast<device char4 *>(planes) + (size_t)b * (size_t)p.s * plane_stride_c4;

    for (int k_blk = 0; k_blk < op.k_pad; k_blk += 128) {
        #pragma unroll
        for (uint step = 0u; step < 8u; ++step) {
            const uint lk = step * 16u + k_sub;
            const int gk = k_blk + (int)lk;
            const uint k4 = lk >> 2;
            tile[lk & 3u][v_load][k4 ^ v_load] = (v_ok && gk < op.k_len)
                ? mat[(size_t)gk * ld_s + (size_t)load_v] : uint2(0u, 0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int c4 = (k_blk >> 2) + (int)tid.x;
        if (c4 < k_pad4) {
            const int col0 = c4 << 2;
            #pragma clang loop unroll(disable)
            for (uint v_pass = 0u; v_pass < 2u; ++v_pass) {
                const uint v_loc = tid.y + v_pass * 8u;
                const int v_idx = (int)(tgid.y * 16u + v_loc);
                if (v_idx >= op.vecs_pad) continue;
                const size_t dst_c4 = (size_t)v_idx * (size_t)k_pad4 + (size_t)c4;
                if (v_idx >= op.vecs || col0 >= op.k_len) {
                    for (int t = 0; t < p.s; ++t) out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(0);
                    continue;
                }
                if (ok_tile[v_loc] == 0u) continue;
                const int sh = sh_tile[v_loc];
                const uint sw_col = tid.x ^ v_loc;
                emit_real_quad_prod(
                    prep_u2_elem(tile[0][v_loc][sw_col], sh),
                    (col0 + 1 < op.k_len) ? prep_u2_elem(tile[1][v_loc][sw_col], sh) : EncElem{0u, 0u, kEncFlagZero, 0},
                    (col0 + 2 < op.k_len) ? prep_u2_elem(tile[2][v_loc][sw_col], sh) : EncElem{0u, 0u, kEncFlagZero, 0},
                    (col0 + 3 < op.k_len) ? prep_u2_elem(tile[3][v_loc][sw_col], sh) : EncElem{0u, 0u, kEncFlagZero, 0},
                    p.s, out_c4, plane_stride_c4, dst_c4);
            }
        }
        if (k_blk + 128 < op.k_pad) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/* Stage 2 (Direct): Encode K-contiguous operand [B, vecs, K] -> [B*s, vecs_pad, K_pad].
 * Uses 16B uint4 loads when aligned + 128B full-cache-line writes (TG=(32,4,1)).
 * Threads: (K_pad/4, vecs_pad, B) */
kernel void batched_prod_encode_direct(
    device const uint2 *X [[buffer(0)]],
    device const int32_t *shifts [[buffer(1)]],
    device int8_t *planes [[buffer(2)]],
    device const uint32_t *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    constant ozaki_batched_op_desc_t &op [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    int k4 = (int)gid.x;
    int vec = (int)gid.y;
    int b = (int)gid.z;
    int k_pad4 = op.k_pad >> 2;
    if (k4 >= k_pad4 || vec >= op.vecs_pad || b >= p.batch_count) return;

    size_t plane_stride_c4 = (size_t)(op.plane_stride >> 2);
    size_t dst_c4 = (size_t)vec * (size_t)k_pad4 + (size_t)k4;
    device char4 *out_c4 = reinterpret_cast<device char4 *>(planes) + (size_t)b * (size_t)p.s * plane_stride_c4;

    int k0 = k4 << 2;
    if (vec >= op.vecs || k0 >= op.k_len) {
        for (int t = 0; t < p.s; ++t) out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(0);
        return;
    }

    int sh = shifts[(size_t)b * (size_t)op.vecs + (size_t)vec];
    device const uint2 *row_ptr = X + (size_t)b * (size_t)op.batch_stride + (size_t)vec * (size_t)op.ld;
    uint2 v0, v1, v2, v3;
    if (k0 + 3 < op.k_len) {
        if ((op.flags & 1u) != 0u) {
            device const uint4 *row_u4 = reinterpret_cast<device const uint4 *>(row_ptr);
            uint4 q01 = row_u4[k4 << 1];
            uint4 q23 = row_u4[(k4 << 1) + 1];
            v0 = q01.xy; v1 = q01.zw; v2 = q23.xy; v3 = q23.zw;
        } else {
            v0 = row_ptr[k0 + 0]; v1 = row_ptr[k0 + 1];
            v2 = row_ptr[k0 + 2]; v3 = row_ptr[k0 + 3];
        }
    } else {
        v0 = row_ptr[k0];
        v1 = (k0 + 1 < op.k_len) ? row_ptr[k0 + 1] : uint2(0u);
        v2 = (k0 + 2 < op.k_len) ? row_ptr[k0 + 2] : uint2(0u);
        v3 = uint2(0u);
    }
    emit_real_quad_prod(prep_u2_elem(v0, sh), prep_u2_elem(v1, sh), prep_u2_elem(v2, sh), prep_u2_elem(v3, sh),
                        p.s, out_c4, plane_stride_c4, dst_c4);
}

/* Stage 2 (Transposed 128B): 128B full-cache-line read AND 128B full-cache-line write
 * transposed encoder (0 bank conflicts via XOR-swizzled 16KB tile[4][16][32]).
 * Grid: (ceil(K_pad/128), ceil(vecs_pad/16), B), TG: (32, 8, 1) */
kernel void batched_prod_encode_trans_128(
    device const uint2 *X [[buffer(0)]],
    device const int32_t *shifts [[buffer(1)]],
    device int8_t *planes [[buffer(2)]],
    device const uint32_t *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    constant ozaki_batched_op_desc_t &op [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    if (status_flag[0] != 0u) return;
    threadgroup uint2 tile[4][16][32];
    threadgroup int sh_tile[16];
    const int b = (int)tgid.z;
    if (b >= p.batch_count) return;

    const uint v_load = tid.x & 15u;
    const uint k_sub  = (tid.y << 1) | (tid.x >> 4);
    const int load_v  = (int)(tgid.y * 16u + v_load);
    const bool v_ok   = (load_v < op.vecs);
    device const uint2 *mat = X + (size_t)b * (size_t)op.batch_stride;
    const size_t ld_s = (size_t)op.ld;

    #pragma unroll
    for (uint step = 0u; step < 8u; ++step) {
        const uint lk = step * 16u + k_sub;
        const int gk = (int)(tgid.x * 128u + lk);
        const uint k4 = lk >> 2;
        tile[lk & 3u][v_load][k4 ^ v_load] = (v_ok && gk < op.k_len)
            ? mat[(size_t)gk * ld_s + (size_t)load_v] : uint2(0u, 0u);
    }
    if (tid.y == 0u && tid.x < 16u) {
        sh_tile[tid.x] = v_ok ? shifts[(size_t)b * (size_t)op.vecs + (size_t)load_v] : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int k_pad4 = op.k_pad >> 2;
    const int c4 = (int)(tgid.x * 32u + tid.x);
    if (c4 >= k_pad4) return;
    const int col0 = c4 << 2;
    const size_t plane_stride_c4 = (size_t)(op.plane_stride >> 2);
    device char4 *out_c4 = reinterpret_cast<device char4 *>(planes) + (size_t)b * (size_t)p.s * plane_stride_c4;

    #pragma clang loop unroll(disable)
    for (uint v_pass = 0u; v_pass < 2u; ++v_pass) {
        const uint v_loc = tid.y + v_pass * 8u;
        const int v_idx = (int)(tgid.y * 16u + v_loc);
        if (v_idx >= op.vecs_pad) continue;
        const size_t dst_c4 = (size_t)v_idx * (size_t)k_pad4 + (size_t)c4;
        if (v_idx >= op.vecs || col0 >= op.k_len) {
            for (int t = 0; t < p.s; ++t) out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(0);
            continue;
        }
        const int sh = sh_tile[v_loc];
        const uint sw_col = tid.x ^ v_loc;
        emit_real_quad_prod(
            prep_u2_elem(tile[0][v_loc][sw_col], sh),
            (col0 + 1 < op.k_len) ? prep_u2_elem(tile[1][v_loc][sw_col], sh) : EncElem{0u, 0u, kEncFlagZero, 0},
            (col0 + 2 < op.k_len) ? prep_u2_elem(tile[2][v_loc][sw_col], sh) : EncElem{0u, 0u, kEncFlagZero, 0},
            (col0 + 3 < op.k_len) ? prep_u2_elem(tile[3][v_loc][sw_col], sh) : EncElem{0u, 0u, kEncFlagZero, 0},
            p.s, out_c4, plane_stride_c4, dst_c4);
    }
}

/* Stage 2 (Transposed 64B, K_pad <= 64): 128B coalesced read + 64B coalesced write
 * (0 bank conflicts via tile[4][16][17]).
 * Grid: (ceil(K_pad/64), ceil(vecs_pad/16), B), TG: (16, 16, 1) */
kernel void batched_prod_encode_trans_64(
    device const uint2 *X [[buffer(0)]],
    device const int32_t *shifts [[buffer(1)]],
    device int8_t *planes [[buffer(2)]],
    device const uint32_t *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    constant ozaki_batched_op_desc_t &op [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    if (status_flag[0] != 0u) return;
    threadgroup uint2 tile[4][16][17];
    threadgroup int sh_tile[16];
    const int b = (int)tgid.z;
    if (b >= p.batch_count) return;

    const int load_v = (int)(tgid.y * 16u + tid.x);
    const bool v_ok = (load_v < op.vecs);
    device const uint2 *mat = X + (size_t)b * (size_t)op.batch_stride;
    const size_t ld_s = (size_t)op.ld;

    #pragma unroll
    for (uint step = 0u; step < 4u; ++step) {
        const uint lk = tid.y + step * 16u;
        const int gk = (int)(tgid.x * 64u + lk);
        tile[lk & 3u][tid.x][lk >> 2] = (v_ok && gk < op.k_len)
            ? mat[(size_t)gk * ld_s + (size_t)load_v] : uint2(0u, 0u);
    }
    if (tid.y == 0u) {
        sh_tile[tid.x] = v_ok ? shifts[(size_t)b * (size_t)op.vecs + (size_t)load_v] : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int k_pad4 = op.k_pad >> 2;
    const int c4 = (int)(tgid.x * 16u + tid.x);
    const int v_idx = (int)(tgid.y * 16u + tid.y);
    if (v_idx >= op.vecs_pad || c4 >= k_pad4) return;
    const int col0 = c4 << 2;
    const size_t plane_stride_c4 = (size_t)(op.plane_stride >> 2);
    const size_t dst_c4 = (size_t)v_idx * (size_t)k_pad4 + (size_t)c4;
    device char4 *out_c4 = reinterpret_cast<device char4 *>(planes) + (size_t)b * (size_t)p.s * plane_stride_c4;

    if (v_idx >= op.vecs || col0 >= op.k_len) {
        for (int t = 0; t < p.s; ++t) out_c4[(size_t)t * plane_stride_c4 + dst_c4] = char4(0);
        return;
    }
    const int sh = sh_tile[tid.y];
    emit_real_quad_prod(
        prep_u2_elem(tile[0][tid.y][tid.x], sh),
        (col0 + 1 < op.k_len) ? prep_u2_elem(tile[1][tid.y][tid.x], sh) : EncElem{0u, 0u, kEncFlagZero, 0},
        (col0 + 2 < op.k_len) ? prep_u2_elem(tile[2][tid.y][tid.x], sh) : EncElem{0u, 0u, kEncFlagZero, 0},
        (col0 + 3 < op.k_len) ? prep_u2_elem(tile[3][tid.y][tid.x], sh) : EncElem{0u, 0u, kEncFlagZero, 0},
        p.s, out_c4, plane_stride_c4, dst_c4);
}

/* Stage 3: Production Batched MPP INT8 GEMM (tgid.z = b * s + t).
 * Supports both default (64x64/2sg on Apple10) and 32x32/1sg micro-tile specialization,
 * cache-set-staggered plane strides, and zero-mulhi FP32-rint mod reduction for K <= 1024
 * (exhaustively verified 0 mismatches across all 17 odd moduli in kStdMi18[1..17]). */
template <int SM, int SN, int NSG, bool Aligned>
inline void batched_prod_gemm_mod_u8_impl(
    device int8_t *A_ptr,
    device int8_t *B_ptr,
    device uint8_t *C_rem,
    device const uint32_t *status_flag,
    constant ozaki_batched_prod_params_t &p,
    uint3 tgid)
{
    if (status_flag[0] != 0u) return;
    const uint2 tile = swizzle_tile_xy(tgid.xy, p.N_pad / SN, p.M_pad / SM, p.swizzle_log2);
    const size_t a_off = (size_t)tgid.z * (size_t)p.a_plane_stride;
    const size_t b_off = (size_t)tgid.z * (size_t)p.b_plane_stride;
    const size_t c_off = (size_t)tgid.z * (size_t)p.c_plane_stride;

    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        A_ptr + a_off, dextents<int32_t, 2>(p.K_pad, p.M_pad));
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        B_ptr + b_off, dextents<int32_t, 2>(p.K_pad, p.N_pad));
    constexpr auto desc = matmul2d_descriptor(
        SM, SN, static_cast<int>(dynamic_extent),
        false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mA = A.slice(0, (int)(tile.y * SM));
    auto mB = B.slice(0, (int)(tile.x * SN));
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    op.run(mA, mB, cT);

    const uint t = tgid.z % (uint)p.s;
    const uint m_val = (uint)kStdMi18[t];
    const int base_row = (int)(tile.y * SM);
    const int base_col = (int)(tile.x * SN);
    if (m_val == 256u) {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int r_idx = base_row + idx[1];
                int c_idx = base_col + idx[0];
                if (Aligned || (r_idx < p.M && c_idx < p.N)) {
                    C_rem[c_off + (size_t)r_idx * (size_t)p.N + (size_t)c_idx] =
                        (uint8_t)(as_type<uint>(cT[i]) & 255u);
                }
            }
        }
    } else if (p.K <= 1024) {
        const int m_i = kStdMi18[t];
        const float inv_m = kStdInv18[t];
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int r_idx = base_row + idx[1];
                int c_idx = base_col + idx[0];
                if (Aligned || (r_idx < p.M && c_idx < p.N)) {
                    int x = cT[i];
                    int q = (int)rint(float(x) * inv_m);
                    int r = x - q * m_i;
                    r += (r < 0) ? m_i : 0;
                    C_rem[c_off + (size_t)r_idx * (size_t)p.N + (size_t)c_idx] = (uint8_t)r;
                }
            }
        }
    } else {
        const uint recip = kRecip.value[m_val];
        const uint bias = kBiasI32.value[m_val];
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int r_idx = base_row + idx[1];
                int c_idx = base_col + idx[0];
                if (Aligned || (r_idx < p.M && c_idx < p.N)) {
                    uint r = reduce_u32(as_type<uint>(cT[i]) ^ 0x80000000u, m_val, recip);
                    r = (r >= bias) ? (r - bias) : (r + m_val - bias);
                    C_rem[c_off + (size_t)r_idx * (size_t)p.N + (size_t)c_idx] = (uint8_t)r;
                }
            }
        }
    }
}

kernel void batched_prod_gemm_mod_u8_aligned(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    device const uint32_t *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    batched_prod_gemm_mod_u8_impl<OZAKI_TILE_SM, OZAKI_TILE_SN, OZAKI_TILE_NSG, true>(
        A_ptr, B_ptr, C_rem, status_flag, p, tgid);
}

kernel void batched_prod_gemm_mod_u8_general(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    device const uint32_t *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    batched_prod_gemm_mod_u8_impl<OZAKI_TILE_SM, OZAKI_TILE_SN, OZAKI_TILE_NSG, false>(
        A_ptr, B_ptr, C_rem, status_flag, p, tgid);
}

kernel void batched_prod_gemm_mod_u8_aligned_32x32(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    device const uint32_t *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    batched_prod_gemm_mod_u8_impl<32, 32, 1, true>(
        A_ptr, B_ptr, C_rem, status_flag, p, tgid);
}

kernel void batched_prod_gemm_mod_u8_general_32x32(
    device int8_t *A_ptr [[buffer(0)]],
    device int8_t *B_ptr [[buffer(1)]],
    device uint8_t *C_rem [[buffer(2)]],
    device const uint32_t *status_flag [[buffer(3)]],
    constant ozaki_batched_prod_params_t &p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    batched_prod_gemm_mod_u8_impl<32, 32, 1, false>(
        A_ptr, B_ptr, C_rem, status_flag, p, tgid);
}

/* ============================================================================
 * Stage 4 Helpers: Bit-Exact Soft-FP64 Epilogue & Multi-Word RNE (Zero double!)
 * ============================================================================ */

inline int prod_clz64(uint64_t x) {
    uint hi = (uint)(x >> 32);
    if (hi != 0u) return (int)clz(hi);
    return 32 + (int)clz((uint)x);
}

inline uint2 prod_u64_to_u2(uint64_t x) {
    return uint2((uint)(x & 0xFFFFFFFFULL), (uint)(x >> 32));
}

inline uint64_t prod_u2_to_u64(uint2 x) {
    return ((uint64_t)x.y << 32) | (uint64_t)x.x;
}

inline uint2 prod_soft_f64_nan_prop_u2(uint64_t a_bits, uint64_t b_bits, bool a_nan, bool b_nan) {
    constexpr uint64_t kQNaNBit = 0x0008000000000000ULL;
    bool a_snan = a_nan && ((a_bits & kQNaNBit) == 0ULL);
    bool b_snan = b_nan && ((b_bits & kQNaNBit) == 0ULL);
    if (a_snan) return prod_u64_to_u2(a_bits | kQNaNBit);
    if (b_snan) return prod_u64_to_u2(b_bits | kQNaNBit);
    if (a_nan)  return prod_u64_to_u2(a_bits);
    return prod_u64_to_u2(b_bits);
}

inline uint2 prod_soft_f64_mul_u2(uint2 a, uint2 b) {
    uint64_t a_bits = prod_u2_to_u64(a);
    uint64_t b_bits = prod_u2_to_u64(b);
    int sign_a = (int)(a.y >> 31);
    int sign_b = (int)(b.y >> 31);
    int res_sign = sign_a ^ sign_b;
    uint exp_a = (a.y >> 20) & 0x7FFu;
    uint exp_b = (b.y >> 20) & 0x7FFu;
    uint64_t frac_a = a_bits & 0x000FFFFFFFFFFFFFULL;
    uint64_t frac_b = b_bits & 0x000FFFFFFFFFFFFFULL;

    bool a_nan = (exp_a == 0x7FFu) && (frac_a != 0ULL);
    bool b_nan = (exp_b == 0x7FFu) && (frac_b != 0ULL);
    if (a_nan || b_nan) return prod_soft_f64_nan_prop_u2(a_bits, b_bits, a_nan, b_nan);

    bool a_zero = (exp_a == 0u) && (frac_a == 0ULL);
    bool b_zero = (exp_b == 0u) && (frac_b == 0ULL);
    bool a_inf  = (exp_a == 0x7FFu);
    bool b_inf  = (exp_b == 0x7FFu);
    if (a_inf || b_inf) {
        if (a_zero || b_zero) return uint2(0u, 0x7FF80000u);
        return uint2(0u, ((uint)res_sign << 31) | 0x7FF00000u);
    }
    if (a_zero || b_zero) return uint2(0u, (uint)res_sign << 31);

    int ea, eb;
    uint64_t sig_a, sig_b;
    if (exp_a == 0u) {
        int lz = prod_clz64(frac_a) - 11;
        sig_a = frac_a << lz;
        ea = -1022 - lz;
    } else {
        sig_a = (1ULL << 52) | frac_a;
        ea = (int)exp_a - 1023;
    }
    if (exp_b == 0u) {
        int lz = prod_clz64(frac_b) - 11;
        sig_b = frac_b << lz;
        eb = -1022 - lz;
    } else {
        sig_b = (1ULL << 52) | frac_b;
        eb = (int)exp_b - 1023;
    }

    uint32_t a_lo = (uint32_t)(sig_a & 0xFFFFFFFFULL);
    uint32_t a_hi = (uint32_t)(sig_a >> 32);
    uint32_t b_lo = (uint32_t)(sig_b & 0xFFFFFFFFULL);
    uint32_t b_hi = (uint32_t)(sig_b >> 32);
    uint64_t p0 = (uint64_t)a_lo * (uint64_t)b_lo;
    uint64_t p1 = (uint64_t)a_lo * (uint64_t)b_hi;
    uint64_t p2 = (uint64_t)a_hi * (uint64_t)b_lo;
    uint64_t p3 = (uint64_t)a_hi * (uint64_t)b_hi;
    uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL);
    uint64_t prod_lo = (p0 & 0xFFFFFFFFULL) | (mid << 32);
    uint64_t prod_hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);

    int res_exp = ea + eb;
    uint64_t q_hi, q_lo;
    if ((prod_hi & (1ULL << 41)) != 0ULL) {
        res_exp++;
        q_hi = (prod_hi << 22) | (prod_lo >> 42);
        q_lo = prod_lo << 22;
    } else {
        q_hi = (prod_hi << 23) | (prod_lo >> 41);
        q_lo = prod_lo << 23;
    }
    if (res_exp >= 1024) return pack_f64_u2(res_sign, 1024, 0ULL);
    if (res_exp >= -1022) {
        uint64_t sig53 = q_hi >> 11;
        uint64_t guard = (q_hi >> 10) & 1ULL;
        bool sticky = ((q_hi & 0x3FFULL) != 0ULL) || (q_lo != 0ULL);
        if (guard != 0ULL && (sticky || ((sig53 & 1ULL) != 0ULL))) {
            sig53++;
            if (sig53 == (1ULL << 53)) { sig53 >>= 1; res_exp++; }
        }
        return pack_f64_u2(res_sign, res_exp, sig53);
    }
    int total_shift = -1011 - res_exp;
    if (total_shift > 64) return pack_f64_u2(res_sign, 0, 0ULL);
    if (total_shift == 64) {
        bool sticky = ((q_hi & 0x7FFFFFFFFFFFFFFFULL) != 0ULL) || (q_lo != 0ULL);
        return sticky ? pack_f64_u2(res_sign, -1022, 1ULL) : pack_f64_u2(res_sign, 0, 0ULL);
    }
    uint64_t sig = q_hi >> total_shift;
    uint64_t guard = (q_hi >> (total_shift - 1)) & 1ULL;
    bool sticky = ((q_hi & ((1ULL << (total_shift - 1)) - 1ULL)) != 0ULL) || (q_lo != 0ULL);
    if (guard != 0ULL && (sticky || ((sig & 1ULL) != 0ULL))) sig++;
    return pack_f64_u2(res_sign, -1022, sig);
}

inline uint2 prod_soft_f64_add_u2(uint2 a, uint2 b) {
    uint64_t a_bits = prod_u2_to_u64(a);
    uint64_t b_bits = prod_u2_to_u64(b);
    int sign_a = (int)(a.y >> 31);
    int sign_b = (int)(b.y >> 31);
    uint exp_a = (a.y >> 20) & 0x7FFu;
    uint exp_b = (b.y >> 20) & 0x7FFu;
    uint64_t frac_a = a_bits & 0x000FFFFFFFFFFFFFULL;
    uint64_t frac_b = b_bits & 0x000FFFFFFFFFFFFFULL;

    bool a_nan = (exp_a == 0x7FFu) && (frac_a != 0ULL);
    bool b_nan = (exp_b == 0x7FFu) && (frac_b != 0ULL);
    if (a_nan || b_nan) return prod_soft_f64_nan_prop_u2(a_bits, b_bits, a_nan, b_nan);

    bool a_inf = (exp_a == 0x7FFu);
    bool b_inf = (exp_b == 0x7FFu);
    if (a_inf && b_inf) {
        if (sign_a != sign_b) return uint2(0u, 0x7FF80000u);
        return a;
    }
    if (a_inf) return a;
    if (b_inf) return b;

    bool a_zero = (exp_a == 0u) && (frac_a == 0ULL);
    bool b_zero = (exp_b == 0u) && (frac_b == 0ULL);
    if (a_zero && b_zero) return uint2(0u, ((uint)(sign_a & sign_b)) << 31);
    if (a_zero) return b;
    if (b_zero) return a;

    int ea = (exp_a == 0u) ? -1022 : ((int)exp_a - 1023);
    int eb = (exp_b == 0u) ? -1022 : ((int)exp_b - 1023);
    uint64_t sig_a = (exp_a == 0u) ? frac_a : ((1ULL << 52) | frac_a);
    uint64_t sig_b = (exp_b == 0u) ? frac_b : ((1ULL << 52) | frac_b);

    if (ea < eb || (ea == eb && sig_a < sig_b)) {
        int ts = sign_a; sign_a = sign_b; sign_b = ts;
        int te = ea; ea = eb; eb = te;
        uint64_t tm = sig_a; sig_a = sig_b; sig_b = tm;
    }
    int diff = ea - eb;
    if (sign_a != sign_b && diff == 0 && sig_a == sig_b) return uint2(0u, 0u);

    uint64_t a_ext = sig_a << 3;
    uint64_t b_ext;
    if (diff == 0) {
        b_ext = sig_b << 3;
    } else if (diff <= 3) {
        b_ext = sig_b << (3 - diff);
    } else if (diff <= 55) {
        int drop = diff - 3;
        uint64_t sticky_b = ((sig_b & ((1ULL << drop) - 1ULL)) != 0ULL) ? 1ULL : 0ULL;
        b_ext = (sig_b >> drop) | sticky_b;
    } else {
        b_ext = 1ULL;
    }

    int res_exp = ea;
    uint64_t r_ext;
    if (sign_a == sign_b) {
        r_ext = a_ext + b_ext;
        if ((r_ext & (1ULL << 56)) != 0ULL) {
            r_ext = (r_ext >> 1) | (r_ext & 1ULL);
            res_exp++;
        }
    } else {
        r_ext = a_ext - b_ext;
        if (r_ext < (1ULL << 55) && res_exp > -1022) {
            int lz = prod_clz64(r_ext) - 8;
            int max_shift = res_exp + 1022;
            int shift = (lz < max_shift) ? lz : max_shift;
            r_ext <<= shift;
            res_exp -= shift;
        }
    }

    uint64_t sig53 = r_ext >> 3;
    uint64_t guard = (r_ext >> 2) & 1ULL;
    bool sticky = (r_ext & 3ULL) != 0ULL;
    if (guard != 0ULL && (sticky || ((sig53 & 1ULL) != 0ULL))) {
        sig53++;
        if (sig53 == (1ULL << 53)) { sig53 >>= 1; res_exp++; }
    }
    return pack_f64_u2(sign_a, res_exp, sig53);
}

inline uint2 prod_apply_beta_u2(uint2 p_val, uint2 c_old, constant ozaki_batched_prod_epilogue_t &ep) {
    if (ep.beta_kind == 0) return p_val;
    if (ep.beta_kind == 1) return prod_soft_f64_add_u2(p_val, c_old);
    if (ep.beta_kind == 2) return prod_soft_f64_add_u2(p_val, uint2(c_old.x, c_old.y ^ 0x80000000u));
    uint2 d_val = prod_soft_f64_mul_u2(uint2(ep.beta_lo, ep.beta_hi), c_old);
    return prod_soft_f64_add_u2(p_val, d_val);
}

inline uint2 prod_u32x7_to_f64_rne_u2(
    int sign, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t w4, uint32_t w5, uint32_t w6, int exp2_scale)
{
    int top_word;
    uint32_t hi32, mid32, lo32, tail_or;
    if (w6 != 0u)      { top_word = 6; hi32 = w6; mid32 = w5; lo32 = w4; tail_or = w3 | w2 | w1 | w0; }
    else if (w5 != 0u) { top_word = 5; hi32 = w5; mid32 = w4; lo32 = w3; tail_or = w2 | w1 | w0; }
    else if (w4 != 0u) { top_word = 4; hi32 = w4; mid32 = w3; lo32 = w2; tail_or = w1 | w0; }
    else if (w3 != 0u) { top_word = 3; hi32 = w3; mid32 = w2; lo32 = w1; tail_or = w0; }
    else if (w2 != 0u) { top_word = 2; hi32 = w2; mid32 = w1; lo32 = w0; tail_or = 0u; }
    else if (w1 != 0u) { top_word = 1; hi32 = w1; mid32 = w0; lo32 = 0u; tail_or = 0u; }
    else if (w0 != 0u) { top_word = 0; hi32 = w0; mid32 = 0u; lo32 = 0u; tail_or = 0u; }
    else return pack_f64_u2(0, 0, 0ULL);

    int lz = (int)clz(hi32);
    int msb_bit = top_word * 32 + (31 - lz);
    int E = msb_bit + exp2_scale;
    if (E >= 1024) return pack_f64_u2(sign, 1024, 0ULL);

    uint64_t hm = ((uint64_t)hi32 << 32) | (uint64_t)mid32;
    uint64_t norm_hi = (lz == 0) ? hm : ((hm << lz) | ((uint64_t)lo32 >> (32 - lz)));
    uint32_t norm_lo = (lz == 0) ? lo32 : (lo32 << lz);
    bool low_nonzero = (norm_lo != 0u) || (tail_or != 0u);

    if (E >= -1022) {
        uint64_t sig53 = norm_hi >> 11;
        uint64_t guard = (norm_hi >> 10) & 1ULL;
        bool sticky = ((norm_hi & 0x3FFULL) != 0ULL) || low_nonzero;
        if (guard != 0ULL && (sticky || ((sig53 & 1ULL) != 0ULL))) {
            sig53++;
            if (sig53 == (1ULL << 53)) { sig53 >>= 1; E++; }
        }
        return pack_f64_u2(sign, E, sig53);
    }
    int shift = -1011 - E;
    if (shift > 64) return pack_f64_u2(sign, 0, 0ULL);
    if (shift == 64) {
        bool sticky = ((norm_hi & 0x7FFFFFFFFFFFFFFFULL) != 0ULL) || low_nonzero;
        return sticky ? pack_f64_u2(sign, -1022, 1ULL) : pack_f64_u2(sign, 0, 0ULL);
    }
    uint64_t sig = norm_hi >> shift;
    uint64_t guard = (norm_hi >> (shift - 1)) & 1ULL;
    bool sticky = ((norm_hi & ((1ULL << (shift - 1)) - 1ULL)) != 0ULL) || low_nonzero;
    if (guard != 0ULL && (sticky || ((sig & 1ULL) != 0ULL))) sig++;
    return pack_f64_u2(sign, -1022, sig);
}

inline uint2 prod_u32x4_mul_alpha_to_f64_rne_u2(
    int z_sign, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, int scale,
    constant ozaki_batched_prod_epilogue_t &ep)
{
    if ((m0 | m1 | m2 | m3) == 0u || ep.alpha_kind == 0) return uint2(0u, 0u);
    if (ep.alpha_kind == 1) return u32x4_to_f64_rne_u2(z_sign, m0, m1, m2, m3, clamp_f64_scale((int64_t)scale));
    int res_sign = (z_sign ^ ep.alpha_sign) & 1;
    int total_scale = clamp_f64_scale((int64_t)scale + (int64_t)ep.alpha_exp2);
    if (ep.alpha_kind == 2) return u32x4_to_f64_rne_u2(res_sign, m0, m1, m2, m3, total_scale);
    if (ep.alpha_nlimbs <= 0) return uint2(0u, 0u);
    uint32_t al0 = ep.alpha_limbs[0];
    uint32_t al1 = (ep.alpha_nlimbs > 1) ? ep.alpha_limbs[1] : 0u;
    uint32_t al2 = (ep.alpha_nlimbs > 2) ? ep.alpha_limbs[2] : 0u;
    uint32_t al3 = (ep.alpha_nlimbs > 3) ? ep.alpha_limbs[3] : 0u;
    uint32_t a0 = al0 | (al1 << 16);
    uint32_t a1 = al2 | (al3 << 16);

    uint64_t t0 = (uint64_t)m0 * (uint64_t)a0; uint32_t w0 = (uint32_t)t0;
    uint64_t t1 = (uint64_t)m1 * (uint64_t)a0 + (t0 >> 32); uint32_t r1 = (uint32_t)t1;
    uint64_t t2 = (uint64_t)m2 * (uint64_t)a0 + (t1 >> 32); uint32_t r2 = (uint32_t)t2;
    uint64_t t3 = (uint64_t)m3 * (uint64_t)a0 + (t2 >> 32); uint32_t r3 = (uint32_t)t3;
    uint32_t r4 = (uint32_t)(t3 >> 32);

    uint64_t u1 = (uint64_t)r1 + (uint64_t)m0 * (uint64_t)a1; uint32_t w1 = (uint32_t)u1;
    uint64_t u2 = (uint64_t)r2 + (uint64_t)m1 * (uint64_t)a1 + (u1 >> 32); uint32_t w2 = (uint32_t)u2;
    uint64_t u3 = (uint64_t)r3 + (uint64_t)m2 * (uint64_t)a1 + (u2 >> 32); uint32_t w3 = (uint32_t)u3;
    uint64_t u4 = (uint64_t)r4 + (uint64_t)m3 * (uint64_t)a1 + (u3 >> 32); uint32_t w4 = (uint32_t)u4;
    uint32_t w5 = (uint32_t)(u4 >> 32);
    return prod_u32x7_to_f64_rne_u2(res_sign, w0, w1, w2, w3, w4, w5, 0u, total_scale);
}

inline uint2 prod_u32x5_mul_alpha_to_f64_rne_u2(
    int z_sign, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t m4, int scale,
    constant ozaki_batched_prod_epilogue_t &ep)
{
    if ((m0 | m1 | m2 | m3 | m4) == 0u || ep.alpha_kind == 0) return uint2(0u, 0u);
    if (ep.alpha_kind == 1) return u32x5_to_f64_rne_u2(z_sign, m0, m1, m2, m3, m4, clamp_f64_scale((int64_t)scale));
    int res_sign = (z_sign ^ ep.alpha_sign) & 1;
    int total_scale = clamp_f64_scale((int64_t)scale + (int64_t)ep.alpha_exp2);
    if (ep.alpha_kind == 2) return u32x5_to_f64_rne_u2(res_sign, m0, m1, m2, m3, m4, total_scale);
    if (ep.alpha_nlimbs <= 0) return uint2(0u, 0u);
    uint32_t al0 = ep.alpha_limbs[0];
    uint32_t al1 = (ep.alpha_nlimbs > 1) ? ep.alpha_limbs[1] : 0u;
    uint32_t al2 = (ep.alpha_nlimbs > 2) ? ep.alpha_limbs[2] : 0u;
    uint32_t al3 = (ep.alpha_nlimbs > 3) ? ep.alpha_limbs[3] : 0u;
    uint32_t a0 = al0 | (al1 << 16);
    uint32_t a1 = al2 | (al3 << 16);

    uint64_t t0 = (uint64_t)m0 * (uint64_t)a0; uint32_t w0 = (uint32_t)t0;
    uint64_t t1 = (uint64_t)m1 * (uint64_t)a0 + (t0 >> 32); uint32_t r1 = (uint32_t)t1;
    uint64_t t2 = (uint64_t)m2 * (uint64_t)a0 + (t1 >> 32); uint32_t r2 = (uint32_t)t2;
    uint64_t t3 = (uint64_t)m3 * (uint64_t)a0 + (t2 >> 32); uint32_t r3 = (uint32_t)t3;
    uint64_t t4 = (uint64_t)m4 * (uint64_t)a0 + (t3 >> 32); uint32_t r4 = (uint32_t)t4;
    uint32_t r5 = (uint32_t)(t4 >> 32);

    uint64_t u1 = (uint64_t)r1 + (uint64_t)m0 * (uint64_t)a1; uint32_t w1 = (uint32_t)u1;
    uint64_t u2 = (uint64_t)r2 + (uint64_t)m1 * (uint64_t)a1 + (u1 >> 32); uint32_t w2 = (uint32_t)u2;
    uint64_t u3 = (uint64_t)r3 + (uint64_t)m2 * (uint64_t)a1 + (u2 >> 32); uint32_t w3 = (uint32_t)u3;
    uint64_t u4 = (uint64_t)r4 + (uint64_t)m3 * (uint64_t)a1 + (u3 >> 32); uint32_t w4 = (uint32_t)u4;
    uint64_t u5 = (uint64_t)r5 + (uint64_t)m4 * (uint64_t)a1 + (u4 >> 32); uint32_t w5 = (uint32_t)u5;
    uint32_t w6 = (uint32_t)(u5 >> 32);
    return prod_u32x7_to_f64_rne_u2(res_sign, w0, w1, w2, w3, w4, w5, w6, total_scale);
}

/* Per-s exact CRT reductions + batched fast vec4 & general epilogue kernels */
#define OZAKI_BP_REDUCE_4(S) \
inline void bp_reduce_s##S(uint p0, uint p1, uint p2, uint p3, float approx, \
                           thread uint32_t &m0, thread uint32_t &m1, thread int &sign) { \
    int q = int(floor(approx + 0.5f)); \
    int d0 = int(p0) - q * kS##S##_M[0]; uint32_t a0 = uint32_t(d0) & 0xFFFFu; int c = d0 >> 16; \
    int d1 = int(p1) + c - q * kS##S##_M[1]; uint32_t a1 = uint32_t(d1) & 0xFFFFu; c = d1 >> 16; \
    int d2 = int(p2) + c - q * kS##S##_M[2]; uint32_t a2 = uint32_t(d2) & 0xFFFFu; c = d2 >> 16; \
    int d3 = int(p3) + c - q * kS##S##_M[3]; uint32_t a3 = uint32_t(d3) & 0xFFFFu; c = d3 >> 16; \
    m0 = a0 | (a1 << 16); m1 = a2 | (a3 << 16); sign = c < 0; \
    if (sign) { uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0; m1 = (~m1) + (uint32_t)(n0 >> 32); } \
    bool gt = (m1 != kS##S##_H32[1]) ? (m1 > kS##S##_H32[1]) : (m0 > kS##S##_H32[0]); \
    if (gt) { uint64_t s0 = (uint64_t)kS##S##_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0; \
              uint64_t s1 = (uint64_t)kS##S##_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1; sign ^= 1; } \
} \
inline uint2 bp_finish_s##S(uint p0, uint p1, uint p2, uint p3, float approx, int sc) { \
    uint32_t m0, m1; int sign; bp_reduce_s##S(p0, p1, p2, p3, approx, m0, m1, sign); \
    return u32x4_to_f64_rne_u2(sign, m0, m1, 0u, 0u, clamp_f64_scale((int64_t)sc)); \
} \
inline uint2 bp_finish_ep_s##S(uint p0, uint p1, uint p2, uint p3, float approx, int sc, constant ozaki_batched_prod_epilogue_t &ep) { \
    uint32_t m0, m1; int sign; bp_reduce_s##S(p0, p1, p2, p3, approx, m0, m1, sign); \
    return prod_u32x4_mul_alpha_to_f64_rne_u2(sign, m0, m1, 0u, 0u, sc, ep); \
}

#define OZAKI_BP_REDUCE_5(S) \
inline void bp_reduce_s##S(uint p0, uint p1, uint p2, uint p3, uint p4, float approx, \
                           thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2, thread int &sign) { \
    int q = int(floor(approx + 0.5f)); \
    int d0 = int(p0) - q * kS##S##_M[0]; uint32_t a0 = uint32_t(d0) & 0xFFFFu; int c = d0 >> 16; \
    int d1 = int(p1) + c - q * kS##S##_M[1]; uint32_t a1 = uint32_t(d1) & 0xFFFFu; c = d1 >> 16; \
    int d2 = int(p2) + c - q * kS##S##_M[2]; uint32_t a2 = uint32_t(d2) & 0xFFFFu; c = d2 >> 16; \
    int d3 = int(p3) + c - q * kS##S##_M[3]; uint32_t a3 = uint32_t(d3) & 0xFFFFu; c = d3 >> 16; \
    int d4 = int(p4) + c - q * kS##S##_M[4]; uint32_t a4 = uint32_t(d4) & 0xFFFFu; c = d4 >> 16; \
    m0 = a0 | (a1 << 16); m1 = a2 | (a3 << 16); m2 = a4; sign = c < 0; \
    if (sign) { uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0; \
                uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1; \
                m2 = ((~m2) + (uint32_t)(n1 >> 32)) & 0xFFFFu; } \
    bool gt = (m2 != kS##S##_H32[2]) ? (m2 > kS##S##_H32[2]) : ((m1 != kS##S##_H32[1]) ? (m1 > kS##S##_H32[1]) : (m0 > kS##S##_H32[0])); \
    if (gt) { uint64_t s0 = (uint64_t)kS##S##_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0; \
              uint64_t s1 = (uint64_t)kS##S##_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1; \
              uint64_t s2 = (uint64_t)kS##S##_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2; sign ^= 1; } \
} \
inline uint2 bp_finish_s##S(uint p0, uint p1, uint p2, uint p3, uint p4, float approx, int sc) { \
    uint32_t m0, m1, m2; int sign; bp_reduce_s##S(p0, p1, p2, p3, p4, approx, m0, m1, m2, sign); \
    return u32x4_to_f64_rne_u2(sign, m0, m1, m2, 0u, clamp_f64_scale((int64_t)sc)); \
} \
inline uint2 bp_finish_ep_s##S(uint p0, uint p1, uint p2, uint p3, uint p4, float approx, int sc, constant ozaki_batched_prod_epilogue_t &ep) { \
    uint32_t m0, m1, m2; int sign; bp_reduce_s##S(p0, p1, p2, p3, p4, approx, m0, m1, m2, sign); \
    return prod_u32x4_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, 0u, sc, ep); \
}

#define OZAKI_BP_REDUCE_6(S) \
inline void bp_reduce_s##S(uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, float approx, \
                           thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2, thread int &sign) { \
    int q = int(floor(approx + 0.5f)); \
    int d0 = int(p0) - q * kS##S##_M[0]; uint32_t a0 = uint32_t(d0) & 0xFFFFu; int c = d0 >> 16; \
    int d1 = int(p1) + c - q * kS##S##_M[1]; uint32_t a1 = uint32_t(d1) & 0xFFFFu; c = d1 >> 16; \
    int d2 = int(p2) + c - q * kS##S##_M[2]; uint32_t a2 = uint32_t(d2) & 0xFFFFu; c = d2 >> 16; \
    int d3 = int(p3) + c - q * kS##S##_M[3]; uint32_t a3 = uint32_t(d3) & 0xFFFFu; c = d3 >> 16; \
    int d4 = int(p4) + c - q * kS##S##_M[4]; uint32_t a4 = uint32_t(d4) & 0xFFFFu; c = d4 >> 16; \
    int d5 = int(p5) + c - q * kS##S##_M[5]; uint32_t a5 = uint32_t(d5) & 0xFFFFu; c = d5 >> 16; \
    m0 = a0 | (a1 << 16); m1 = a2 | (a3 << 16); m2 = a4 | (a5 << 16); sign = c < 0; \
    if (sign) { uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0; \
                uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1; \
                m2 = (~m2) + (uint32_t)(n1 >> 32); } \
    bool gt = (m2 != kS##S##_H32[2]) ? (m2 > kS##S##_H32[2]) : ((m1 != kS##S##_H32[1]) ? (m1 > kS##S##_H32[1]) : (m0 > kS##S##_H32[0])); \
    if (gt) { uint64_t s0 = (uint64_t)kS##S##_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0; \
              uint64_t s1 = (uint64_t)kS##S##_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1; \
              uint64_t s2 = (uint64_t)kS##S##_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2; sign ^= 1; } \
} \
inline uint2 bp_finish_s##S(uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, float approx, int sc) { \
    uint32_t m0, m1, m2; int sign; bp_reduce_s##S(p0, p1, p2, p3, p4, p5, approx, m0, m1, m2, sign); \
    return u32x4_to_f64_rne_u2(sign, m0, m1, m2, 0u, clamp_f64_scale((int64_t)sc)); \
} \
inline uint2 bp_finish_ep_s##S(uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, float approx, int sc, constant ozaki_batched_prod_epilogue_t &ep) { \
    uint32_t m0, m1, m2; int sign; bp_reduce_s##S(p0, p1, p2, p3, p4, p5, approx, m0, m1, m2, sign); \
    return prod_u32x4_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, 0u, sc, ep); \
}

#define OZAKI_BP_REDUCE_7(S) \
inline void bp_reduce_s##S(uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, float approx, \
                           thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2, thread uint32_t &m3, thread int &sign) { \
    int q = int(floor(approx + 0.5f)); \
    int d0 = int(p0) - q * kS##S##_M[0]; uint32_t a0 = uint32_t(d0) & 0xFFFFu; int c = d0 >> 16; \
    int d1 = int(p1) + c - q * kS##S##_M[1]; uint32_t a1 = uint32_t(d1) & 0xFFFFu; c = d1 >> 16; \
    int d2 = int(p2) + c - q * kS##S##_M[2]; uint32_t a2 = uint32_t(d2) & 0xFFFFu; c = d2 >> 16; \
    int d3 = int(p3) + c - q * kS##S##_M[3]; uint32_t a3 = uint32_t(d3) & 0xFFFFu; c = d3 >> 16; \
    int d4 = int(p4) + c - q * kS##S##_M[4]; uint32_t a4 = uint32_t(d4) & 0xFFFFu; c = d4 >> 16; \
    int d5 = int(p5) + c - q * kS##S##_M[5]; uint32_t a5 = uint32_t(d5) & 0xFFFFu; c = d5 >> 16; \
    int d6 = int(p6) + c - q * kS##S##_M[6]; uint32_t a6 = uint32_t(d6) & 0xFFFFu; c = d6 >> 16; \
    m0 = a0 | (a1 << 16); m1 = a2 | (a3 << 16); m2 = a4 | (a5 << 16); m3 = a6; sign = c < 0; \
    if (sign) { uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0; \
                uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1; \
                uint64_t n2 = (uint64_t)(~m2) + (n1 >> 32); m2 = (uint32_t)n2; \
                m3 = ((~m3) + (uint32_t)(n2 >> 32)) & 0xFFFFu; } \
    bool gt = (m3 != kS##S##_H32[3]) ? (m3 > kS##S##_H32[3]) : ((m2 != kS##S##_H32[2]) ? (m2 > kS##S##_H32[2]) : ((m1 != kS##S##_H32[1]) ? (m1 > kS##S##_H32[1]) : (m0 > kS##S##_H32[0]))); \
    if (gt) { uint64_t s0 = (uint64_t)kS##S##_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0; \
              uint64_t s1 = (uint64_t)kS##S##_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1; \
              uint64_t s2 = (uint64_t)kS##S##_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2; \
              uint64_t s3 = (uint64_t)kS##S##_M32[3] - (uint64_t)m3 - (s2 >> 63); m3 = (uint32_t)s3; sign ^= 1; } \
} \
inline uint2 bp_finish_s##S(uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, float approx, int sc) { \
    uint32_t m0, m1, m2, m3; int sign; bp_reduce_s##S(p0, p1, p2, p3, p4, p5, p6, approx, m0, m1, m2, m3, sign); \
    return u32x4_to_f64_rne_u2(sign, m0, m1, m2, m3, clamp_f64_scale((int64_t)sc)); \
} \
inline uint2 bp_finish_ep_s##S(uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, float approx, int sc, constant ozaki_batched_prod_epilogue_t &ep) { \
    uint32_t m0, m1, m2, m3; int sign; bp_reduce_s##S(p0, p1, p2, p3, p4, p5, p6, approx, m0, m1, m2, m3, sign); \
    return prod_u32x4_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, m3, sc, ep); \
}

#define OZAKI_BP_REDUCE_8(S) \
inline void bp_reduce_s##S(uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, float approx, \
                           thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2, thread uint32_t &m3, thread int &sign) { \
    int q = int(floor(approx + 0.5f)); \
    int d0 = int(p0) - q * kS##S##_M[0]; uint32_t a0 = uint32_t(d0) & 0xFFFFu; int c = d0 >> 16; \
    int d1 = int(p1) + c - q * kS##S##_M[1]; uint32_t a1 = uint32_t(d1) & 0xFFFFu; c = d1 >> 16; \
    int d2 = int(p2) + c - q * kS##S##_M[2]; uint32_t a2 = uint32_t(d2) & 0xFFFFu; c = d2 >> 16; \
    int d3 = int(p3) + c - q * kS##S##_M[3]; uint32_t a3 = uint32_t(d3) & 0xFFFFu; c = d3 >> 16; \
    int d4 = int(p4) + c - q * kS##S##_M[4]; uint32_t a4 = uint32_t(d4) & 0xFFFFu; c = d4 >> 16; \
    int d5 = int(p5) + c - q * kS##S##_M[5]; uint32_t a5 = uint32_t(d5) & 0xFFFFu; c = d5 >> 16; \
    int d6 = int(p6) + c - q * kS##S##_M[6]; uint32_t a6 = uint32_t(d6) & 0xFFFFu; c = d6 >> 16; \
    int d7 = int(p7) + c - q * kS##S##_M[7]; uint32_t a7 = uint32_t(d7) & 0xFFFFu; c = d7 >> 16; \
    m0 = a0 | (a1 << 16); m1 = a2 | (a3 << 16); m2 = a4 | (a5 << 16); m3 = a6 | (a7 << 16); sign = c < 0; \
    if (sign) { uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0; \
                uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1; \
                uint64_t n2 = (uint64_t)(~m2) + (n1 >> 32); m2 = (uint32_t)n2; \
                m3 = (~m3) + (uint32_t)(n2 >> 32); } \
    bool gt = (m3 != kS##S##_H32[3]) ? (m3 > kS##S##_H32[3]) : ((m2 != kS##S##_H32[2]) ? (m2 > kS##S##_H32[2]) : ((m1 != kS##S##_H32[1]) ? (m1 > kS##S##_H32[1]) : (m0 > kS##S##_H32[0]))); \
    if (gt) { uint64_t s0 = (uint64_t)kS##S##_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0; \
              uint64_t s1 = (uint64_t)kS##S##_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1; \
              uint64_t s2 = (uint64_t)kS##S##_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2; \
              uint64_t s3 = (uint64_t)kS##S##_M32[3] - (uint64_t)m3 - (s2 >> 63); m3 = (uint32_t)s3; sign ^= 1; } \
} \
inline uint2 bp_finish_s##S(uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, float approx, int sc) { \
    uint32_t m0, m1, m2, m3; int sign; bp_reduce_s##S(p0, p1, p2, p3, p4, p5, p6, p7, approx, m0, m1, m2, m3, sign); \
    return u32x4_to_f64_rne_u2(sign, m0, m1, m2, m3, clamp_f64_scale((int64_t)sc)); \
} \
inline uint2 bp_finish_ep_s##S(uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, float approx, int sc, constant ozaki_batched_prod_epilogue_t &ep) { \
    uint32_t m0, m1, m2, m3; int sign; bp_reduce_s##S(p0, p1, p2, p3, p4, p5, p6, p7, approx, m0, m1, m2, m3, sign); \
    return prod_u32x4_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, m3, sc, ep); \
}

#define OZAKI_BP_REDUCE_9(S) \
inline void bp_reduce_s##S(uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, uint p8, float approx, \
                           thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2, thread uint32_t &m3, thread uint32_t &m4, thread int &sign) { \
    int q = int(floor(approx + 0.5f)); \
    int d0 = int(p0) - q * kS##S##_M[0]; uint32_t a0 = uint32_t(d0) & 0xFFFFu; int c = d0 >> 16; \
    int d1 = int(p1) + c - q * kS##S##_M[1]; uint32_t a1 = uint32_t(d1) & 0xFFFFu; c = d1 >> 16; \
    int d2 = int(p2) + c - q * kS##S##_M[2]; uint32_t a2 = uint32_t(d2) & 0xFFFFu; c = d2 >> 16; \
    int d3 = int(p3) + c - q * kS##S##_M[3]; uint32_t a3 = uint32_t(d3) & 0xFFFFu; c = d3 >> 16; \
    int d4 = int(p4) + c - q * kS##S##_M[4]; uint32_t a4 = uint32_t(d4) & 0xFFFFu; c = d4 >> 16; \
    int d5 = int(p5) + c - q * kS##S##_M[5]; uint32_t a5 = uint32_t(d5) & 0xFFFFu; c = d5 >> 16; \
    int d6 = int(p6) + c - q * kS##S##_M[6]; uint32_t a6 = uint32_t(d6) & 0xFFFFu; c = d6 >> 16; \
    int d7 = int(p7) + c - q * kS##S##_M[7]; uint32_t a7 = uint32_t(d7) & 0xFFFFu; c = d7 >> 16; \
    int d8 = int(p8) + c - q * kS##S##_M[8]; uint32_t a8 = uint32_t(d8) & 0xFFFFu; c = d8 >> 16; \
    m0 = a0 | (a1 << 16); m1 = a2 | (a3 << 16); m2 = a4 | (a5 << 16); m3 = a6 | (a7 << 16); m4 = a8; sign = c < 0; \
    if (sign) { uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0; \
                uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1; \
                uint64_t n2 = (uint64_t)(~m2) + (n1 >> 32); m2 = (uint32_t)n2; \
                uint64_t n3 = (uint64_t)(~m3) + (n2 >> 32); m3 = (uint32_t)n3; \
                m4 = ((~m4) + (uint32_t)(n3 >> 32)) & 0xFFFFu; } \
    bool gt = (m4 != kS##S##_H32[4]) ? (m4 > kS##S##_H32[4]) : ((m3 != kS##S##_H32[3]) ? (m3 > kS##S##_H32[3]) : ((m2 != kS##S##_H32[2]) ? (m2 > kS##S##_H32[2]) : ((m1 != kS##S##_H32[1]) ? (m1 > kS##S##_H32[1]) : (m0 > kS##S##_H32[0])))); \
    if (gt) { uint64_t s0 = (uint64_t)kS##S##_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0; \
              uint64_t s1 = (uint64_t)kS##S##_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1; \
              uint64_t s2 = (uint64_t)kS##S##_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2; \
              uint64_t s3 = (uint64_t)kS##S##_M32[3] - (uint64_t)m3 - (s2 >> 63); m3 = (uint32_t)s3; \
              uint64_t s4 = (uint64_t)kS##S##_M32[4] - (uint64_t)m4 - (s3 >> 63); m4 = (uint32_t)s4; sign ^= 1; } \
} \
inline uint2 bp_finish_s##S(uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, uint p8, float approx, int sc) { \
    uint32_t m0, m1, m2, m3, m4; int sign; bp_reduce_s##S(p0, p1, p2, p3, p4, p5, p6, p7, p8, approx, m0, m1, m2, m3, m4, sign); \
    return u32x5_to_f64_rne_u2(sign, m0, m1, m2, m3, m4, clamp_f64_scale((int64_t)sc)); \
} \
inline uint2 bp_finish_ep_s##S(uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, uint p8, float approx, int sc, constant ozaki_batched_prod_epilogue_t &ep) { \
    uint32_t m0, m1, m2, m3, m4; int sign; bp_reduce_s##S(p0, p1, p2, p3, p4, p5, p6, p7, p8, approx, m0, m1, m2, m3, m4, sign); \
    return prod_u32x5_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, m3, m4, sc, ep); \
}

OZAKI_BP_REDUCE_4(8)
OZAKI_BP_REDUCE_5(9)
OZAKI_BP_REDUCE_5(10)
OZAKI_BP_REDUCE_6(11)
OZAKI_BP_REDUCE_6(12)
OZAKI_BP_REDUCE_7(14)
OZAKI_BP_REDUCE_8(15)
OZAKI_BP_REDUCE_8(16)
OZAKI_BP_REDUCE_9(17)
OZAKI_BP_REDUCE_9(18)
#undef OZAKI_BP_REDUCE_4
#undef OZAKI_BP_REDUCE_5
#undef OZAKI_BP_REDUCE_6
#undef OZAKI_BP_REDUCE_7
#undef OZAKI_BP_REDUCE_8
#undef OZAKI_BP_REDUCE_9

inline void bp_store_vec4_fast(
    device uint2 *C_out, size_t c_base, uint32_t c_vec4_aligned,
    uint2 r0, uint2 r1, uint2 r2, uint2 r3)
{
    if (c_vec4_aligned != 0u) {
        device uint4 *C_out4 = reinterpret_cast<device uint4 *>(C_out);
        size_t o4 = c_base >> 1;
        C_out4[o4 + 0u] = uint4(r0.x, r0.y, r1.x, r1.y);
        C_out4[o4 + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);
    } else {
        C_out[c_base + 0u] = r0;
        C_out[c_base + 1u] = r1;
        C_out[c_base + 2u] = r2;
        C_out[c_base + 3u] = r3;
    }
}

/* Stage 4a: Fast batched const_vec4 CRT kernels (alpha=1, beta=0, N%4==0) */
#define OZAKI_BP_VEC4_KERNEL_4(S) \
kernel void batched_prod_crt_const_vec4_s##S( \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]], \
    device const int32_t *nu_B [[buffer(2)]], device uint2 *C_out [[buffer(3)]], \
    device const uint32_t *status_flag [[buffer(4)]], constant ozaki_batched_prod_params_t &p [[buffer(5)]], \
    uint3 gid [[thread_position_in_grid]]) { \
    if (status_flag[0] != 0u) return; \
    int col4 = (int)gid.x, row = (int)gid.y, b = (int)gid.z, n4 = p.N >> 2; \
    if (col4 >= n4 || row >= p.M || b >= p.batch_count) return; \
    device const uchar4 *C_rem4 = reinterpret_cast<device const uchar4 *>(C_rem); \
    device const int4 *nu_B4 = reinterpret_cast<device const int4 *>(nu_B); \
    size_t ps4 = (size_t)(p.c_plane_stride >> 2), idx4 = (size_t)row * (size_t)n4 + (size_t)col4, bp = (size_t)b * (size_t)S; \
    device const uchar4 *rem_ptr = C_rem4 + bp * ps4 + idx4; \
    uint4 p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u; float4 approx = 0.0f; \
    _Pragma("unroll") for (int t = 0; t < S; ++t) { \
        uint4 res = uint4(*rem_ptr); rem_ptr += ps4; \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1]; p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3]; \
        approx = fma(float4(res), kS##S##_Q[t], approx); \
    } \
    int mu = mu_A[(size_t)b * (size_t)p.M + (size_t)row]; \
    int4 nu4 = nu_B4[(size_t)b * (size_t)n4 + (size_t)col4]; \
    uint2 r0 = bp_finish_s##S(p0.x, p1.x, p2.x, p3.x, approx.x, -(mu + nu4.x)); \
    uint2 r1 = bp_finish_s##S(p0.y, p1.y, p2.y, p3.y, approx.y, -(mu + nu4.y)); \
    uint2 r2 = bp_finish_s##S(p0.z, p1.z, p2.z, p3.z, approx.z, -(mu + nu4.z)); \
    uint2 r3 = bp_finish_s##S(p0.w, p1.w, p2.w, p3.w, approx.w, -(mu + nu4.w)); \
    size_t c_base = (size_t)b * (size_t)p.c_batch_stride + (size_t)row * (size_t)p.c_ld + (size_t)(col4 << 2); \
    bp_store_vec4_fast(C_out, c_base, p.c_vec4_aligned, r0, r1, r2, r3); \
}

#define OZAKI_BP_VEC4_KERNEL_5(S) \
kernel void batched_prod_crt_const_vec4_s##S( \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]], \
    device const int32_t *nu_B [[buffer(2)]], device uint2 *C_out [[buffer(3)]], \
    device const uint32_t *status_flag [[buffer(4)]], constant ozaki_batched_prod_params_t &p [[buffer(5)]], \
    uint3 gid [[thread_position_in_grid]]) { \
    if (status_flag[0] != 0u) return; \
    int col4 = (int)gid.x, row = (int)gid.y, b = (int)gid.z, n4 = p.N >> 2; \
    if (col4 >= n4 || row >= p.M || b >= p.batch_count) return; \
    device const uchar4 *C_rem4 = reinterpret_cast<device const uchar4 *>(C_rem); \
    device const int4 *nu_B4 = reinterpret_cast<device const int4 *>(nu_B); \
    size_t ps4 = (size_t)(p.c_plane_stride >> 2), idx4 = (size_t)row * (size_t)n4 + (size_t)col4, bp = (size_t)b * (size_t)S; \
    device const uchar4 *rem_ptr = C_rem4 + bp * ps4 + idx4; \
    uint4 p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u; float4 approx = 0.0f; \
    _Pragma("unroll") for (int t = 0; t < S; ++t) { \
        uint4 res = uint4(*rem_ptr); rem_ptr += ps4; \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1]; p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3]; p4 += res * kS##S##_W[t][4]; \
        approx = fma(float4(res), kS##S##_Q[t], approx); \
    } \
    int mu = mu_A[(size_t)b * (size_t)p.M + (size_t)row]; \
    int4 nu4 = nu_B4[(size_t)b * (size_t)n4 + (size_t)col4]; \
    uint2 r0 = bp_finish_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, approx.x, -(mu + nu4.x)); \
    uint2 r1 = bp_finish_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, approx.y, -(mu + nu4.y)); \
    uint2 r2 = bp_finish_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, approx.z, -(mu + nu4.z)); \
    uint2 r3 = bp_finish_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, approx.w, -(mu + nu4.w)); \
    size_t c_base = (size_t)b * (size_t)p.c_batch_stride + (size_t)row * (size_t)p.c_ld + (size_t)(col4 << 2); \
    bp_store_vec4_fast(C_out, c_base, p.c_vec4_aligned, r0, r1, r2, r3); \
}

#define OZAKI_BP_VEC4_KERNEL_6(S) \
kernel void batched_prod_crt_const_vec4_s##S( \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]], \
    device const int32_t *nu_B [[buffer(2)]], device uint2 *C_out [[buffer(3)]], \
    device const uint32_t *status_flag [[buffer(4)]], constant ozaki_batched_prod_params_t &p [[buffer(5)]], \
    uint3 gid [[thread_position_in_grid]]) { \
    if (status_flag[0] != 0u) return; \
    int col4 = (int)gid.x, row = (int)gid.y, b = (int)gid.z, n4 = p.N >> 2; \
    if (col4 >= n4 || row >= p.M || b >= p.batch_count) return; \
    device const uchar4 *C_rem4 = reinterpret_cast<device const uchar4 *>(C_rem); \
    device const int4 *nu_B4 = reinterpret_cast<device const int4 *>(nu_B); \
    size_t ps4 = (size_t)(p.c_plane_stride >> 2), idx4 = (size_t)row * (size_t)n4 + (size_t)col4, bp = (size_t)b * (size_t)S; \
    device const uchar4 *rem_ptr = C_rem4 + bp * ps4 + idx4; \
    uint4 p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, p5 = 0u; float4 approx = 0.0f; \
    _Pragma("unroll") for (int t = 0; t < S; ++t) { \
        uint4 res = uint4(*rem_ptr); rem_ptr += ps4; \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1]; p2 += res * kS##S##_W[t][2]; \
        p3 += res * kS##S##_W[t][3]; p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5]; \
        approx = fma(float4(res), kS##S##_Q[t], approx); \
    } \
    int mu = mu_A[(size_t)b * (size_t)p.M + (size_t)row]; \
    int4 nu4 = nu_B4[(size_t)b * (size_t)n4 + (size_t)col4]; \
    uint2 r0 = bp_finish_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, approx.x, -(mu + nu4.x)); \
    uint2 r1 = bp_finish_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, approx.y, -(mu + nu4.y)); \
    uint2 r2 = bp_finish_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, approx.z, -(mu + nu4.z)); \
    uint2 r3 = bp_finish_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, approx.w, -(mu + nu4.w)); \
    size_t c_base = (size_t)b * (size_t)p.c_batch_stride + (size_t)row * (size_t)p.c_ld + (size_t)(col4 << 2); \
    bp_store_vec4_fast(C_out, c_base, p.c_vec4_aligned, r0, r1, r2, r3); \
}

#define OZAKI_BP_VEC4_KERNEL_7(S) \
kernel void batched_prod_crt_const_vec4_s##S( \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]], \
    device const int32_t *nu_B [[buffer(2)]], device uint2 *C_out [[buffer(3)]], \
    device const uint32_t *status_flag [[buffer(4)]], constant ozaki_batched_prod_params_t &p [[buffer(5)]], \
    uint3 gid [[thread_position_in_grid]]) { \
    if (status_flag[0] != 0u) return; \
    int col4 = (int)gid.x, row = (int)gid.y, b = (int)gid.z, n4 = p.N >> 2; \
    if (col4 >= n4 || row >= p.M || b >= p.batch_count) return; \
    device const uchar4 *C_rem4 = reinterpret_cast<device const uchar4 *>(C_rem); \
    device const int4 *nu_B4 = reinterpret_cast<device const int4 *>(nu_B); \
    size_t ps4 = (size_t)(p.c_plane_stride >> 2), idx4 = (size_t)row * (size_t)n4 + (size_t)col4, bp = (size_t)b * (size_t)S; \
    device const uchar4 *rem_ptr = C_rem4 + bp * ps4 + idx4; \
    uint4 p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, p5 = 0u, p6 = 0u; float4 approx = 0.0f; \
    _Pragma("unroll") for (int t = 0; t < S; ++t) { \
        uint4 res = uint4(*rem_ptr); rem_ptr += ps4; \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1]; p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3]; \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5]; p6 += res * kS##S##_W[t][6]; \
        approx = fma(float4(res), kS##S##_Q[t], approx); \
    } \
    int mu = mu_A[(size_t)b * (size_t)p.M + (size_t)row]; \
    int4 nu4 = nu_B4[(size_t)b * (size_t)n4 + (size_t)col4]; \
    uint2 r0 = bp_finish_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, approx.x, -(mu + nu4.x)); \
    uint2 r1 = bp_finish_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, approx.y, -(mu + nu4.y)); \
    uint2 r2 = bp_finish_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, approx.z, -(mu + nu4.z)); \
    uint2 r3 = bp_finish_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, approx.w, -(mu + nu4.w)); \
    size_t c_base = (size_t)b * (size_t)p.c_batch_stride + (size_t)row * (size_t)p.c_ld + (size_t)(col4 << 2); \
    bp_store_vec4_fast(C_out, c_base, p.c_vec4_aligned, r0, r1, r2, r3); \
}

#define OZAKI_BP_VEC4_KERNEL_8(S) \
kernel void batched_prod_crt_const_vec4_s##S( \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]], \
    device const int32_t *nu_B [[buffer(2)]], device uint2 *C_out [[buffer(3)]], \
    device const uint32_t *status_flag [[buffer(4)]], constant ozaki_batched_prod_params_t &p [[buffer(5)]], \
    uint3 gid [[thread_position_in_grid]]) { \
    if (status_flag[0] != 0u) return; \
    int col4 = (int)gid.x, row = (int)gid.y, b = (int)gid.z, n4 = p.N >> 2; \
    if (col4 >= n4 || row >= p.M || b >= p.batch_count) return; \
    device const uchar4 *C_rem4 = reinterpret_cast<device const uchar4 *>(C_rem); \
    device const int4 *nu_B4 = reinterpret_cast<device const int4 *>(nu_B); \
    size_t ps4 = (size_t)(p.c_plane_stride >> 2), idx4 = (size_t)row * (size_t)n4 + (size_t)col4, bp = (size_t)b * (size_t)S; \
    device const uchar4 *rem_ptr = C_rem4 + bp * ps4 + idx4; \
    uint4 p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, p5 = 0u, p6 = 0u, p7 = 0u; float4 approx = 0.0f; \
    _Pragma("unroll") for (int t = 0; t < S; ++t) { \
        uint4 res = uint4(*rem_ptr); rem_ptr += ps4; \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1]; p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3]; \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5]; p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7]; \
        approx = fma(float4(res), kS##S##_Q[t], approx); \
    } \
    int mu = mu_A[(size_t)b * (size_t)p.M + (size_t)row]; \
    int4 nu4 = nu_B4[(size_t)b * (size_t)n4 + (size_t)col4]; \
    uint2 r0 = bp_finish_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, approx.x, -(mu + nu4.x)); \
    uint2 r1 = bp_finish_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, approx.y, -(mu + nu4.y)); \
    uint2 r2 = bp_finish_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, approx.z, -(mu + nu4.z)); \
    uint2 r3 = bp_finish_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, approx.w, -(mu + nu4.w)); \
    size_t c_base = (size_t)b * (size_t)p.c_batch_stride + (size_t)row * (size_t)p.c_ld + (size_t)(col4 << 2); \
    bp_store_vec4_fast(C_out, c_base, p.c_vec4_aligned, r0, r1, r2, r3); \
}

#define OZAKI_BP_VEC4_KERNEL_9(S) \
kernel void batched_prod_crt_const_vec4_s##S( \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]], \
    device const int32_t *nu_B [[buffer(2)]], device uint2 *C_out [[buffer(3)]], \
    device const uint32_t *status_flag [[buffer(4)]], constant ozaki_batched_prod_params_t &p [[buffer(5)]], \
    uint3 gid [[thread_position_in_grid]]) { \
    if (status_flag[0] != 0u) return; \
    int col4 = (int)gid.x, row = (int)gid.y, b = (int)gid.z, n4 = p.N >> 2; \
    if (col4 >= n4 || row >= p.M || b >= p.batch_count) return; \
    device const uchar4 *C_rem4 = reinterpret_cast<device const uchar4 *>(C_rem); \
    device const int4 *nu_B4 = reinterpret_cast<device const int4 *>(nu_B); \
    size_t ps4 = (size_t)(p.c_plane_stride >> 2), idx4 = (size_t)row * (size_t)n4 + (size_t)col4, bp = (size_t)b * (size_t)S; \
    device const uchar4 *rem_ptr = C_rem4 + bp * ps4 + idx4; \
    uint4 p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, p5 = 0u, p6 = 0u, p7 = 0u, p8 = 0u; float4 approx = 0.0f; \
    _Pragma("unroll") for (int t = 0; t < S; ++t) { \
        uint4 res = uint4(*rem_ptr); rem_ptr += ps4; \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1]; p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3]; \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5]; p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7]; p8 += res * kS##S##_W[t][8]; \
        approx = fma(float4(res), kS##S##_Q[t], approx); \
    } \
    int mu = mu_A[(size_t)b * (size_t)p.M + (size_t)row]; \
    int4 nu4 = nu_B4[(size_t)b * (size_t)n4 + (size_t)col4]; \
    uint2 r0 = bp_finish_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, approx.x, -(mu + nu4.x)); \
    uint2 r1 = bp_finish_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, approx.y, -(mu + nu4.y)); \
    uint2 r2 = bp_finish_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, approx.z, -(mu + nu4.z)); \
    uint2 r3 = bp_finish_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, approx.w, -(mu + nu4.w)); \
    size_t c_base = (size_t)b * (size_t)p.c_batch_stride + (size_t)row * (size_t)p.c_ld + (size_t)(col4 << 2); \
    bp_store_vec4_fast(C_out, c_base, p.c_vec4_aligned, r0, r1, r2, r3); \
}

OZAKI_BP_VEC4_KERNEL_4(8)
OZAKI_BP_VEC4_KERNEL_5(9)
OZAKI_BP_VEC4_KERNEL_5(10)
OZAKI_BP_VEC4_KERNEL_6(11)
OZAKI_BP_VEC4_KERNEL_6(12)
OZAKI_BP_VEC4_KERNEL_7(14)
OZAKI_BP_VEC4_KERNEL_8(15)
OZAKI_BP_VEC4_KERNEL_8(16)
OZAKI_BP_VEC4_KERNEL_9(17)
OZAKI_BP_VEC4_KERNEL_9(18)
#undef OZAKI_BP_VEC4_KERNEL_4
#undef OZAKI_BP_VEC4_KERNEL_5
#undef OZAKI_BP_VEC4_KERNEL_6
#undef OZAKI_BP_VEC4_KERNEL_7
#undef OZAKI_BP_VEC4_KERNEL_8
#undef OZAKI_BP_VEC4_KERNEL_9

/* Stage 4b: General batched CRT epilogue kernels (any alpha, any beta, any N>=1, guarded) */
#define OZAKI_BP_EP_KERNEL_4(S) \
kernel void batched_prod_crt_epilogue_s##S( \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]], \
    device const int32_t *nu_B [[buffer(2)]], device uint2 *C_out [[buffer(3)]], \
    device const uint32_t *status_flag [[buffer(4)]], constant ozaki_batched_prod_params_t &p [[buffer(5)]], \
    constant ozaki_batched_prod_epilogue_t &ep [[buffer(6)]], uint3 gid [[thread_position_in_grid]]) { \
    if (status_flag[0] != 0u) return; \
    int col = (int)gid.x, row = (int)gid.y, b = (int)gid.z; \
    if (col >= p.N || row >= p.M || b >= p.batch_count) return; \
    size_t ps = (size_t)p.c_plane_stride, idx = (size_t)row * (size_t)p.N + (size_t)col, bp = (size_t)b * (size_t)S; \
    device const uint8_t *rem_ptr = C_rem + bp * ps + idx; \
    uint p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u; float approx = 0.0f; \
    _Pragma("unroll") for (int t = 0; t < S; ++t) { \
        uint res = (uint)(*rem_ptr); rem_ptr += ps; \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1]; p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3]; \
        approx = fma(float(res), kS##S##_Q[t], approx); \
    } \
    int sc = -(mu_A[(size_t)b * (size_t)p.M + (size_t)row] + nu_B[(size_t)b * (size_t)p.N + (size_t)col]); \
    uint2 pv = bp_finish_ep_s##S(p0, p1, p2, p3, approx, sc, ep); \
    size_t c_idx = (size_t)b * (size_t)p.c_batch_stride + (size_t)row * (size_t)p.c_ld + (size_t)col; \
    C_out[c_idx] = (ep.beta_kind == 0) ? pv : prod_apply_beta_u2(pv, C_out[c_idx], ep); \
}

#define OZAKI_BP_EP_KERNEL_5(S) \
kernel void batched_prod_crt_epilogue_s##S( \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]], \
    device const int32_t *nu_B [[buffer(2)]], device uint2 *C_out [[buffer(3)]], \
    device const uint32_t *status_flag [[buffer(4)]], constant ozaki_batched_prod_params_t &p [[buffer(5)]], \
    constant ozaki_batched_prod_epilogue_t &ep [[buffer(6)]], uint3 gid [[thread_position_in_grid]]) { \
    if (status_flag[0] != 0u) return; \
    int col = (int)gid.x, row = (int)gid.y, b = (int)gid.z; \
    if (col >= p.N || row >= p.M || b >= p.batch_count) return; \
    size_t ps = (size_t)p.c_plane_stride, idx = (size_t)row * (size_t)p.N + (size_t)col, bp = (size_t)b * (size_t)S; \
    device const uint8_t *rem_ptr = C_rem + bp * ps + idx; \
    uint p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u; float approx = 0.0f; \
    _Pragma("unroll") for (int t = 0; t < S; ++t) { \
        uint res = (uint)(*rem_ptr); rem_ptr += ps; \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1]; p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3]; p4 += res * kS##S##_W[t][4]; \
        approx = fma(float(res), kS##S##_Q[t], approx); \
    } \
    int sc = -(mu_A[(size_t)b * (size_t)p.M + (size_t)row] + nu_B[(size_t)b * (size_t)p.N + (size_t)col]); \
    uint2 pv = bp_finish_ep_s##S(p0, p1, p2, p3, p4, approx, sc, ep); \
    size_t c_idx = (size_t)b * (size_t)p.c_batch_stride + (size_t)row * (size_t)p.c_ld + (size_t)col; \
    C_out[c_idx] = (ep.beta_kind == 0) ? pv : prod_apply_beta_u2(pv, C_out[c_idx], ep); \
}

#define OZAKI_BP_EP_KERNEL_6(S) \
kernel void batched_prod_crt_epilogue_s##S( \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]], \
    device const int32_t *nu_B [[buffer(2)]], device uint2 *C_out [[buffer(3)]], \
    device const uint32_t *status_flag [[buffer(4)]], constant ozaki_batched_prod_params_t &p [[buffer(5)]], \
    constant ozaki_batched_prod_epilogue_t &ep [[buffer(6)]], uint3 gid [[thread_position_in_grid]]) { \
    if (status_flag[0] != 0u) return; \
    int col = (int)gid.x, row = (int)gid.y, b = (int)gid.z; \
    if (col >= p.N || row >= p.M || b >= p.batch_count) return; \
    size_t ps = (size_t)p.c_plane_stride, idx = (size_t)row * (size_t)p.N + (size_t)col, bp = (size_t)b * (size_t)S; \
    device const uint8_t *rem_ptr = C_rem + bp * ps + idx; \
    uint p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, p5 = 0u; float approx = 0.0f; \
    _Pragma("unroll") for (int t = 0; t < S; ++t) { \
        uint res = (uint)(*rem_ptr); rem_ptr += ps; \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1]; p2 += res * kS##S##_W[t][2]; \
        p3 += res * kS##S##_W[t][3]; p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5]; \
        approx = fma(float(res), kS##S##_Q[t], approx); \
    } \
    int sc = -(mu_A[(size_t)b * (size_t)p.M + (size_t)row] + nu_B[(size_t)b * (size_t)p.N + (size_t)col]); \
    uint2 pv = bp_finish_ep_s##S(p0, p1, p2, p3, p4, p5, approx, sc, ep); \
    size_t c_idx = (size_t)b * (size_t)p.c_batch_stride + (size_t)row * (size_t)p.c_ld + (size_t)col; \
    C_out[c_idx] = (ep.beta_kind == 0) ? pv : prod_apply_beta_u2(pv, C_out[c_idx], ep); \
}

#define OZAKI_BP_EP_KERNEL_7(S) \
kernel void batched_prod_crt_epilogue_s##S( \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]], \
    device const int32_t *nu_B [[buffer(2)]], device uint2 *C_out [[buffer(3)]], \
    device const uint32_t *status_flag [[buffer(4)]], constant ozaki_batched_prod_params_t &p [[buffer(5)]], \
    constant ozaki_batched_prod_epilogue_t &ep [[buffer(6)]], uint3 gid [[thread_position_in_grid]]) { \
    if (status_flag[0] != 0u) return; \
    int col = (int)gid.x, row = (int)gid.y, b = (int)gid.z; \
    if (col >= p.N || row >= p.M || b >= p.batch_count) return; \
    size_t ps = (size_t)p.c_plane_stride, idx = (size_t)row * (size_t)p.N + (size_t)col, bp = (size_t)b * (size_t)S; \
    device const uint8_t *rem_ptr = C_rem + bp * ps + idx; \
    uint p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, p5 = 0u, p6 = 0u; float approx = 0.0f; \
    _Pragma("unroll") for (int t = 0; t < S; ++t) { \
        uint res = (uint)(*rem_ptr); rem_ptr += ps; \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1]; p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3]; \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5]; p6 += res * kS##S##_W[t][6]; \
        approx = fma(float(res), kS##S##_Q[t], approx); \
    } \
    int sc = -(mu_A[(size_t)b * (size_t)p.M + (size_t)row] + nu_B[(size_t)b * (size_t)p.N + (size_t)col]); \
    uint2 pv = bp_finish_ep_s##S(p0, p1, p2, p3, p4, p5, p6, approx, sc, ep); \
    size_t c_idx = (size_t)b * (size_t)p.c_batch_stride + (size_t)row * (size_t)p.c_ld + (size_t)col; \
    C_out[c_idx] = (ep.beta_kind == 0) ? pv : prod_apply_beta_u2(pv, C_out[c_idx], ep); \
}

#define OZAKI_BP_EP_KERNEL_8(S) \
kernel void batched_prod_crt_epilogue_s##S( \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]], \
    device const int32_t *nu_B [[buffer(2)]], device uint2 *C_out [[buffer(3)]], \
    device const uint32_t *status_flag [[buffer(4)]], constant ozaki_batched_prod_params_t &p [[buffer(5)]], \
    constant ozaki_batched_prod_epilogue_t &ep [[buffer(6)]], uint3 gid [[thread_position_in_grid]]) { \
    if (status_flag[0] != 0u) return; \
    int col = (int)gid.x, row = (int)gid.y, b = (int)gid.z; \
    if (col >= p.N || row >= p.M || b >= p.batch_count) return; \
    size_t ps = (size_t)p.c_plane_stride, idx = (size_t)row * (size_t)p.N + (size_t)col, bp = (size_t)b * (size_t)S; \
    device const uint8_t *rem_ptr = C_rem + bp * ps + idx; \
    uint p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, p5 = 0u, p6 = 0u, p7 = 0u; float approx = 0.0f; \
    _Pragma("unroll") for (int t = 0; t < S; ++t) { \
        uint res = (uint)(*rem_ptr); rem_ptr += ps; \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1]; p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3]; \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5]; p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7]; \
        approx = fma(float(res), kS##S##_Q[t], approx); \
    } \
    int sc = -(mu_A[(size_t)b * (size_t)p.M + (size_t)row] + nu_B[(size_t)b * (size_t)p.N + (size_t)col]); \
    uint2 pv = bp_finish_ep_s##S(p0, p1, p2, p3, p4, p5, p6, p7, approx, sc, ep); \
    size_t c_idx = (size_t)b * (size_t)p.c_batch_stride + (size_t)row * (size_t)p.c_ld + (size_t)col; \
    C_out[c_idx] = (ep.beta_kind == 0) ? pv : prod_apply_beta_u2(pv, C_out[c_idx], ep); \
}

#define OZAKI_BP_EP_KERNEL_9(S) \
kernel void batched_prod_crt_epilogue_s##S( \
    device const uint8_t *C_rem [[buffer(0)]], device const int32_t *mu_A [[buffer(1)]], \
    device const int32_t *nu_B [[buffer(2)]], device uint2 *C_out [[buffer(3)]], \
    device const uint32_t *status_flag [[buffer(4)]], constant ozaki_batched_prod_params_t &p [[buffer(5)]], \
    constant ozaki_batched_prod_epilogue_t &ep [[buffer(6)]], uint3 gid [[thread_position_in_grid]]) { \
    if (status_flag[0] != 0u) return; \
    int col = (int)gid.x, row = (int)gid.y, b = (int)gid.z; \
    if (col >= p.N || row >= p.M || b >= p.batch_count) return; \
    size_t ps = (size_t)p.c_plane_stride, idx = (size_t)row * (size_t)p.N + (size_t)col, bp = (size_t)b * (size_t)S; \
    device const uint8_t *rem_ptr = C_rem + bp * ps + idx; \
    uint p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, p5 = 0u, p6 = 0u, p7 = 0u, p8 = 0u; float approx = 0.0f; \
    _Pragma("unroll") for (int t = 0; t < S; ++t) { \
        uint res = (uint)(*rem_ptr); rem_ptr += ps; \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1]; p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3]; \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5]; p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7]; p8 += res * kS##S##_W[t][8]; \
        approx = fma(float(res), kS##S##_Q[t], approx); \
    } \
    int sc = -(mu_A[(size_t)b * (size_t)p.M + (size_t)row] + nu_B[(size_t)b * (size_t)p.N + (size_t)col]); \
    uint2 pv = bp_finish_ep_s##S(p0, p1, p2, p3, p4, p5, p6, p7, p8, approx, sc, ep); \
    size_t c_idx = (size_t)b * (size_t)p.c_batch_stride + (size_t)row * (size_t)p.c_ld + (size_t)col; \
    C_out[c_idx] = (ep.beta_kind == 0) ? pv : prod_apply_beta_u2(pv, C_out[c_idx], ep); \
}

OZAKI_BP_EP_KERNEL_4(8)
OZAKI_BP_EP_KERNEL_5(9)
OZAKI_BP_EP_KERNEL_5(10)
OZAKI_BP_EP_KERNEL_6(11)
OZAKI_BP_EP_KERNEL_6(12)
OZAKI_BP_EP_KERNEL_7(14)
OZAKI_BP_EP_KERNEL_8(15)
OZAKI_BP_EP_KERNEL_8(16)
OZAKI_BP_EP_KERNEL_9(17)
OZAKI_BP_EP_KERNEL_9(18)
#undef OZAKI_BP_EP_KERNEL_4
#undef OZAKI_BP_EP_KERNEL_5
#undef OZAKI_BP_EP_KERNEL_6
#undef OZAKI_BP_EP_KERNEL_7
#undef OZAKI_BP_EP_KERNEL_8
#undef OZAKI_BP_EP_KERNEL_9
