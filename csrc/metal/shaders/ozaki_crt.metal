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

inline int trim_limbs(thread const uint16_t *a, int n) {
    while (n > 0 && a[n - 1] == 0u) {
        n--;
    }
    return n;
}

inline int limbs_cmp(thread const uint16_t *a, int na, constant const uint16_t *b, int nb) {
    na = trim_limbs(a, na);
    while (nb > 0 && b[nb - 1] == 0u) nb--;
    if (na != nb) return (na < nb) ? -1 : 1;
    for (int i = na - 1; i >= 0; i--) {
        if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
    }
    return 0;
}

inline int limbs_cmp_tt(thread const uint16_t *a, int na, thread const uint16_t *b, int nb) {
    na = trim_limbs(a, na);
    nb = trim_limbs(b, nb);
    if (na != nb) return (na < nb) ? -1 : 1;
    for (int i = na - 1; i >= 0; i--) {
        if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
    }
    return 0;
}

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

inline void limbs_sub_tt(thread const uint16_t *a, int na, thread const uint16_t *b, int nb,
                         thread uint16_t *out, thread int *nout) {
    uint borrow = 0u;
    for (int k = 0; k < na; k++) {
        uint av = (uint)a[k];
        uint bv = (k < nb) ? (uint)b[k] : 0u;
        uint sub = bv + borrow;
        if (av >= sub) {
            out[k] = (uint16_t)(av - sub);
            borrow = 0u;
        } else {
            out[k] = (uint16_t)((av + 0x10000u) - sub);
            borrow = 1u;
        }
    }
    *nout = trim_limbs(out, na);
}

inline void limbs_sub_ct(constant const uint16_t *a, int na, thread const uint16_t *b, int nb,
                         thread uint16_t *out, thread int *nout) {
    uint borrow = 0u;
    for (int k = 0; k < na; k++) {
        uint av = (uint)a[k];
        uint bv = (k < nb) ? (uint)b[k] : 0u;
        uint sub = bv + borrow;
        if (av >= sub) {
            out[k] = (uint16_t)(av - sub);
            borrow = 0u;
        } else {
            out[k] = (uint16_t)((av + 0x10000u) - sub);
            borrow = 1u;
        }
    }
    *nout = trim_limbs(out, na);
}

inline uint get_limb_bit(thread const uint16_t *limbs, int nlimbs, int bit_idx) {
    if (bit_idx < 0) return 0u;
    int li = bit_idx >> 4;
    if (li >= nlimbs) return 0u;
    return ((uint)limbs[li] >> (bit_idx & 15)) & 1u;
}

inline uint any_low_bit(thread const uint16_t *limbs, int nlimbs, int hi_bit_inclusive) {
    if (hi_bit_inclusive < 0) return 0u;
    int full_limbs = (hi_bit_inclusive + 1) >> 4;
    int rem_bits = (hi_bit_inclusive + 1) & 15;
    int limit = (full_limbs < nlimbs) ? full_limbs : nlimbs;
    for (int i = 0; i < limit; i++) {
        if (limbs[i] != 0u) return 1u;
    }
    if (rem_bits > 0 && full_limbs < nlimbs) {
        uint16_t mask = (uint16_t)((1u << rem_bits) - 1u);
        if ((limbs[full_limbs] & mask) != 0u) return 1u;
    }
    return 0u;
}

// RNE requests 1..53 bits between zero and the most significant set bit.
inline uint64_t extract_bits_range(thread const uint16_t *limbs, int lo_bit, int hi_bit) {
    int first = lo_bit >> 4;
    int offset = lo_bit & 15;
    uint64_t bits = uint64_t(limbs[first]) >> offset;
    int last = hi_bit >> 4;
    for (int k = first + 1; k <= last; ++k) {
        bits |= uint64_t(limbs[k]) << (((k - first) << 4) - offset);
    }
    return bits & ((1ULL << (hi_bit - lo_bit + 1)) - 1ULL);
}

inline uint2 pack_f64_u2(int sign, int exp_unbiased, uint64_t sig53) {
    uint sbit = ((uint)(sign & 1)) << 31;
    if (exp_unbiased >= 1024) {
        return uint2(0u, sbit | (0x7FFu << 20));
    }
    if (sig53 == 0ULL) {
        return uint2(0u, sbit);
    }
    if (exp_unbiased == -1022 && (sig53 >> 52) == 0ULL) {
        return uint2((uint)(sig53 & 0xFFFFFFFFULL), sbit | (uint)((sig53 >> 32) & 0xFFFFFu));
    }
    uint bexp = (uint)(exp_unbiased + 1023);
    uint64_t frac52 = sig53 & ((1ULL << 52) - 1ULL);
    return uint2((uint)(frac52 & 0xFFFFFFFFULL), sbit | (bexp << 20) | (uint)((frac52 >> 32) & 0xFFFFFu));
}

inline uint2 limbs_to_f64_rne_u2(int sign, thread const uint16_t *limbs, int nlimbs, int exp2_scale) {
    int top = nlimbs - 1;
    while (top >= 0 && limbs[top] == 0u) top--;
    if (top < 0) return pack_f64_u2(0, 0, 0ULL);

    int top_bit = 31 - (int)clz((uint)limbs[top]);
    int msb_bit = top * 16 + top_bit;
    int E = msb_bit + exp2_scale;

    if (E >= 1024) return pack_f64_u2(sign, 1024, 0ULL);

    if (E >= -1022) {
        int rshift = msb_bit - 52;
        uint64_t sig53 = 0ULL;
        if (rshift <= 0) {
            sig53 = extract_bits_range(limbs, 0, msb_bit) << (-rshift);
        } else {
            sig53 = extract_bits_range(limbs, rshift, msb_bit);
            uint guard = get_limb_bit(limbs, top + 1, rshift - 1);
            uint sticky = any_low_bit(limbs, top + 1, rshift - 2);
            if (guard != 0u && (sticky != 0u || (sig53 & 1ULL) != 0ULL)) {
                sig53++;
                if (sig53 == (1ULL << 53)) {
                    sig53 >>= 1;
                    E++;
                }
            }
        }
        return pack_f64_u2(sign, E, sig53);
    }

    int rshift = -1074 - exp2_scale;
    if (rshift > msb_bit + 1) return pack_f64_u2(sign, 0, 0ULL);
    if (rshift == msb_bit + 1) {
        uint sticky = any_low_bit(limbs, top + 1, msb_bit - 1);
        return (sticky != 0u) ? pack_f64_u2(sign, -1022, 1ULL) : pack_f64_u2(sign, 0, 0ULL);
    }
    uint64_t sig = 0ULL;
    if (rshift <= 0) {
        sig = extract_bits_range(limbs, 0, msb_bit) << (-rshift);
    } else {
        sig = extract_bits_range(limbs, rshift, msb_bit);
        uint guard = get_limb_bit(limbs, top + 1, rshift - 1);
        uint sticky = any_low_bit(limbs, top + 1, rshift - 2);
        if (guard != 0u && (sticky != 0u || (sig & 1ULL) != 0ULL)) {
            sig++;
        }
    }
    return pack_f64_u2(sign, -1022, sig);
}

template <int Moduli, int Limbs>
inline void crt_limb16_fixed_width(
    device const uint8_t *C_rem, constant ozaki_mtl_crt_params_t &p, size_t elem_idx,
    thread uint16_t *mag, thread int &sign, thread int &nmag) {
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

    // Each limb of Y - q*P, including its carry, has absolute value at most
    // Moduli*255*65536 < 2^28. Split it into a low digit and a signed carry.
    int q = int(floor(approx + 0.5f));
    int carry = 0;
    #pragma unroll
    for (int k = 0; k < Limbs; ++k) {
        int digit = int(partial[k]) + carry - q * int(p.M_limbs[k]);
        mag[k] = uint16_t(digit);
        carry = digit >> 16;  // MSL sign-extends a signed right shift.
    }
    // FP32 estimates Y/P to within 0.005 here (at most 16 positive terms
    // below 255). Thus |Y - q*P| < P, and its final carry is either 0 or -1.
    sign = carry < 0;
    if (sign) {
        uint carry_one = 1;
        #pragma unroll
        for (int k = 0; k < Limbs; ++k) {
            uint digit = 0xffffu - uint(mag[k]) + carry_one;
            mag[k] = uint16_t(digit);
            carry_one = digit >> 16;
        }
    }
    nmag = trim_limbs(mag, Limbs);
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
        crt_limb16_fixed_width<14, 7>(C_rem, p, elem_idx, mag, sign, nmag);
    } else if (p.s == 16 && p.M_nlimbs == 8) {
        crt_limb16_fixed_width<16, 8>(C_rem, p, elem_idx, mag, sign, nmag);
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

inline void crt_fixed_mod1_integer(
    device const uint8_t *C_rem, constant ozaki_mtl_crt_params_t &p, size_t elem_idx, int words,
    thread uint16_t *int_limbs, thread int &sign, thread int &n_int) {
    size_t plane_stride = (size_t)p.M * (size_t)p.N;
    uint32_t acc[4] = {0u, 0u, 0u, 0u};
    for (int t = 0; t < p.s; t++) {
        uint64_t ct = (uint64_t)C_rem[(size_t)t * plane_stride + elem_idx];
        if (ct == 0ULL) continue;
        uint64_t carry = 0ULL;
        for (int i = 0; i < words; i++) {
            uint64_t w = (words == 3) ? (uint64_t)p.fixed96_w[t][i] : (uint64_t)p.fixed128_w[t][i];
            uint64_t prod = (uint64_t)acc[i] + ct * w + carry;
            acc[i] = (uint32_t)(prod & 0xFFFFFFFFULL);
            carry = prod >> 32;
        }
    }

    sign = ((acc[words - 1] >> 31) != 0u) ? 1 : 0;
    if (sign != 0) {
        uint64_t borrow = 0ULL;
        for (int i = 0; i < words; i++) {
            uint64_t v = (uint64_t)acc[i] + borrow;
            uint64_t neg = (0x100000000ULL - v) & 0xFFFFFFFFULL;
            acc[i] = (uint32_t)neg;
            borrow = (v != 0ULL) ? 1ULL : 0ULL;
        }
    }

    uint16_t abs_u16[8];
    for (int i = 0; i < words; i++) {
        abs_u16[2 * i]     = (uint16_t)(acc[i] & 0xFFFFu);
        abs_u16[2 * i + 1] = (uint16_t)(acc[i] >> 16);
    }
    int n_abs = trim_limbs(abs_u16, words * 2);

    constexpr int MAX_PROD_LIMBS = OZAKI_MTL_MAX_LIMBS + 8;
    uint16_t prod_limbs[MAX_PROD_LIMBS];
    for (int l = 0; l < MAX_PROD_LIMBS; l++) prod_limbs[l] = 0u;
    int nprod = 0;
    if (n_abs > 0) {
        for (int i = 0; i < n_abs; i++) {
            uint carry = 0u;
            uint av = (uint)abs_u16[i];
            for (int j = 0; j < p.M_nlimbs && (i + j) < MAX_PROD_LIMBS; j++) {
                uint val = av * (uint)p.M_limbs[j] + (uint)prod_limbs[i + j] + carry;
                prod_limbs[i + j] = (uint16_t)(val & 0xFFFFu);
                carry = val >> 16;
            }
            if ((i + p.M_nlimbs) < MAX_PROD_LIMBS) {
                prod_limbs[i + p.M_nlimbs] = (uint16_t)(prod_limbs[i + p.M_nlimbs] + carry);
            }
        }
        int max_p = n_abs + p.M_nlimbs;
        if (max_p > MAX_PROD_LIMBS) max_p = MAX_PROD_LIMBS;
        nprod = trim_limbs(prod_limbs, max_p);
    }

    /* Round prod_limbs / 2^(32*words) to nearest integer (RNE on ties) before FP64 packing */
    int frac_limbs = words * 2;
    for (int l = 0; l < OZAKI_MTL_MAX_LIMBS + 2; l++) int_limbs[l] = 0u;
    n_int = 0;
    if (nprod > frac_limbs) {
        n_int = nprod - frac_limbs;
        if (n_int > OZAKI_MTL_MAX_LIMBS + 1) n_int = OZAKI_MTL_MAX_LIMBS + 1;
        for (int i = 0; i < n_int; i++) {
            int_limbs[i] = prod_limbs[frac_limbs + i];
        }
    }
    uint half_bit = ((frac_limbs - 1) < nprod) ? (((uint)prod_limbs[frac_limbs - 1] >> 15) & 1u) : 0u;
    uint low_sticky = (((frac_limbs - 1) < nprod) && ((prod_limbs[frac_limbs - 1] & 0x7FFFu) != 0u)) ? 1u : 0u;
    if (low_sticky == 0u) {
        int lim = ((frac_limbs - 1) < nprod) ? (frac_limbs - 1) : nprod;
        for (int i = 0; i < lim; i++) {
            if (prod_limbs[i] != 0u) {
                low_sticky = 1u;
                break;
            }
        }
    }
    uint int_lsb = (n_int > 0) ? ((uint)int_limbs[0] & 1u) : 0u;
    if (half_bit != 0u && (low_sticky != 0u || int_lsb != 0u)) {
        uint carry = 1u;
        for (int i = 0; i < n_int; i++) {
            uint v = (uint)int_limbs[i] + carry;
            int_limbs[i] = (uint16_t)(v & 0xFFFFu);
            carry = v >> 16;
            if (carry == 0u) break;
        }
        if (carry != 0u && n_int < OZAKI_MTL_MAX_LIMBS + 2) {
            int_limbs[n_int++] = (uint16_t)carry;
        }
    }
    n_int = trim_limbs(int_limbs, n_int);
    if (n_int == 0) sign = 0;
}

inline void crt_fixed_mod1_impl(
    device const uint8_t *C_rem, device const int32_t *mu_A, device const int32_t *nu_B,
    device uint2 *C_out, constant ozaki_mtl_crt_params_t &p, int row, int col, int words) {
    size_t elem_idx = (size_t)row * (size_t)p.N + (size_t)col;
    uint16_t mag[OZAKI_MTL_MAX_LIMBS + 2];
    int sign, nmag;
    crt_fixed_mod1_integer(C_rem, p, elem_idx, words, mag, sign, nmag);
    C_out[elem_idx] = limbs_to_f64_rne_u2(sign, mag, nmag, -(mu_A[row] + nu_B[col]));
}

kernel void crt_fixed_mod1_96_to_u2(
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
    crt_fixed_mod1_impl(C_rem, mu_A, nu_B, C_out, p, row, col, 3);
}

kernel void crt_fixed_mod1_128_to_u2(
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
    crt_fixed_mod1_impl(C_rem, mu_A, nu_B, C_out, p, row, col, 4);
}

/* ============================================================================
 * Phase 4: Exact Integer-Only IEEE-754 Binary64 Arithmetic & BLAS Epilogue
 * ============================================================================ */

inline int clz64(uint64_t x) {
    uint hi = (uint)(x >> 32);
    if (hi != 0u) return (int)clz(hi);
    return 32 + (int)clz((uint)x);
}

inline uint2 u64_to_u2(uint64_t x) {
    return uint2((uint)(x & 0xFFFFFFFFULL), (uint)(x >> 32));
}

inline uint64_t u2_to_u64(uint2 x) {
    return ((uint64_t)x.y << 32) | (uint64_t)x.x;
}

inline uint2 soft_f64_nan_prop_u2(uint64_t a_bits, uint64_t b_bits, bool a_nan, bool b_nan) {
    constexpr uint64_t kQNaNBit = 0x0008000000000000ULL;
    bool a_snan = a_nan && ((a_bits & kQNaNBit) == 0ULL);
    bool b_snan = b_nan && ((b_bits & kQNaNBit) == 0ULL);
    if (a_snan) return u64_to_u2(a_bits | kQNaNBit);
    if (b_snan) return u64_to_u2(b_bits | kQNaNBit);
    if (a_nan)  return u64_to_u2(a_bits);
    return u64_to_u2(b_bits);
}

inline uint2 soft_f64_mul_u2(uint2 a, uint2 b) {
    uint64_t a_bits = u2_to_u64(a);
    uint64_t b_bits = u2_to_u64(b);
    int sign_a = (int)(a.y >> 31);
    int sign_b = (int)(b.y >> 31);
    int res_sign = sign_a ^ sign_b;
    uint exp_a = (a.y >> 20) & 0x7FFu;
    uint exp_b = (b.y >> 20) & 0x7FFu;
    uint64_t frac_a = a_bits & 0x000FFFFFFFFFFFFFULL;
    uint64_t frac_b = b_bits & 0x000FFFFFFFFFFFFFULL;

    bool a_nan = (exp_a == 0x7FFu) && (frac_a != 0ULL);
    bool b_nan = (exp_b == 0x7FFu) && (frac_b != 0ULL);
    if (a_nan || b_nan) {
        return soft_f64_nan_prop_u2(a_bits, b_bits, a_nan, b_nan);
    }

    bool a_zero = (exp_a == 0u) && (frac_a == 0ULL);
    bool b_zero = (exp_b == 0u) && (frac_b == 0ULL);
    bool a_inf  = (exp_a == 0x7FFu);
    bool b_inf  = (exp_b == 0x7FFu);

    if (a_inf || b_inf) {
        if (a_zero || b_zero) {
            return uint2(0u, 0x7FF80000u);
        }
        return uint2(0u, ((uint)res_sign << 31) | 0x7FF00000u);
    }
    if (a_zero || b_zero) {
        return uint2(0u, (uint)res_sign << 31);
    }

    int ea, eb;
    uint64_t sig_a, sig_b;
    if (exp_a == 0u) {
        int lz = clz64(frac_a) - 11;
        sig_a = frac_a << lz;
        ea = -1022 - lz;
    } else {
        sig_a = (1ULL << 52) | frac_a;
        ea = (int)exp_a - 1023;
    }
    if (exp_b == 0u) {
        int lz = clz64(frac_b) - 11;
        sig_b = frac_b << lz;
        eb = -1022 - lz;
    } else {
        sig_b = (1ULL << 52) | frac_b;
        eb = (int)exp_b - 1023;
    }

    /* Exact 53x53 -> 106-bit product via 32x32->64 splits (avoids AGX 64-bit mulhi). */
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

    /* Normalize exact 128-bit product so MSB sits at bit 127 (q_hi bit 63). */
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

    if (res_exp >= 1024) {
        return pack_f64_u2(res_sign, 1024, 0ULL);
    }

    if (res_exp >= -1022) {
        uint64_t sig53 = q_hi >> 11;
        uint64_t guard = (q_hi >> 10) & 1ULL;
        bool sticky = ((q_hi & 0x3FFULL) != 0ULL) || (q_lo != 0ULL);
        if (guard != 0ULL && (sticky || ((sig53 & 1ULL) != 0ULL))) {
            sig53++;
            if (sig53 == (1ULL << 53)) {
                sig53 >>= 1;
                res_exp++;
            }
        }
        return pack_f64_u2(res_sign, res_exp, sig53);
    }

    int total_shift = -1011 - res_exp;
    if (total_shift > 64) {
        return pack_f64_u2(res_sign, 0, 0ULL);
    }
    if (total_shift == 64) {
        bool sticky = ((q_hi & 0x7FFFFFFFFFFFFFFFULL) != 0ULL) || (q_lo != 0ULL);
        return sticky ? pack_f64_u2(res_sign, -1022, 1ULL) : pack_f64_u2(res_sign, 0, 0ULL);
    }
    uint64_t sig = q_hi >> total_shift;
    uint64_t guard = (q_hi >> (total_shift - 1)) & 1ULL;
    uint64_t low_mask = (1ULL << (total_shift - 1)) - 1ULL;
    bool sticky = ((q_hi & low_mask) != 0ULL) || (q_lo != 0ULL);
    if (guard != 0ULL && (sticky || ((sig & 1ULL) != 0ULL))) {
        sig++;
    }
    return pack_f64_u2(res_sign, -1022, sig);
}

inline uint2 soft_f64_add_u2(uint2 a, uint2 b) {
    uint64_t a_bits = u2_to_u64(a);
    uint64_t b_bits = u2_to_u64(b);
    int sign_a = (int)(a.y >> 31);
    int sign_b = (int)(b.y >> 31);
    uint exp_a = (a.y >> 20) & 0x7FFu;
    uint exp_b = (b.y >> 20) & 0x7FFu;
    uint64_t frac_a = a_bits & 0x000FFFFFFFFFFFFFULL;
    uint64_t frac_b = b_bits & 0x000FFFFFFFFFFFFFULL;

    bool a_nan = (exp_a == 0x7FFu) && (frac_a != 0ULL);
    bool b_nan = (exp_b == 0x7FFu) && (frac_b != 0ULL);
    if (a_nan || b_nan) {
        return soft_f64_nan_prop_u2(a_bits, b_bits, a_nan, b_nan);
    }

    bool a_inf = (exp_a == 0x7FFu);
    bool b_inf = (exp_b == 0x7FFu);
    if (a_inf && b_inf) {
        if (sign_a != sign_b) {
            return uint2(0u, 0x7FF80000u);
        }
        return a;
    }
    if (a_inf) return a;
    if (b_inf) return b;

    bool a_zero = (exp_a == 0u) && (frac_a == 0ULL);
    bool b_zero = (exp_b == 0u) && (frac_b == 0ULL);
    if (a_zero && b_zero) {
        return uint2(0u, ((uint)(sign_a & sign_b)) << 31);
    }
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
    if (sign_a != sign_b && diff == 0 && sig_a == sig_b) {
        return uint2(0u, 0u);
    }

    uint64_t a_ext = sig_a << 3;
    uint64_t b_ext;
    if (diff == 0) {
        b_ext = sig_b << 3;
    } else if (diff <= 3) {
        b_ext = sig_b << (3 - diff);
    } else if (diff <= 55) {
        int drop = diff - 3;
        uint64_t mask = (1ULL << drop) - 1ULL;
        uint64_t sticky_b = ((sig_b & mask) != 0ULL) ? 1ULL : 0ULL;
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
            int lz = clz64(r_ext) - 8;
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
        if (sig53 == (1ULL << 53)) {
            sig53 >>= 1;
            res_exp++;
        }
    }
    return pack_f64_u2(sign_a, res_exp, sig53);
}

inline int clamp_f64_scale(int64_t s64) {
    if (s64 > 4096LL) return 4096;
    if (s64 < -4096LL) return -4096;
    return (int)s64;
}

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

inline uint2 u32x4_to_f64_rne_u2(
    int sign,
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    int exp2_scale)
{
    int top_word;
    uint32_t hi32, mid32, lo32, tail_or;
    if (w3 != 0u) {
        top_word = 3; hi32 = w3; mid32 = w2; lo32 = w1; tail_or = w0;
    } else if (w2 != 0u) {
        top_word = 2; hi32 = w2; mid32 = w1; lo32 = w0; tail_or = 0u;
    } else if (w1 != 0u) {
        top_word = 1; hi32 = w1; mid32 = w0; lo32 = 0u; tail_or = 0u;
    } else if (w0 != 0u) {
        top_word = 0; hi32 = w0; mid32 = 0u; lo32 = 0u; tail_or = 0u;
    } else {
        return pack_f64_u2(0, 0, 0ULL);
    }

    int lz = (int)clz(hi32);
    int msb_bit = top_word * 32 + (31 - lz);
    int E = msb_bit + exp2_scale;
    if (E >= 1024) {
        return pack_f64_u2(sign, 1024, 0ULL);
    }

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
            if (sig53 == (1ULL << 53)) {
                sig53 >>= 1;
                E++;
            }
        }
        return pack_f64_u2(sign, E, sig53);
    }

    int shift = -1011 - E;
    if (shift > 64) {
        return pack_f64_u2(sign, 0, 0ULL);
    }
    if (shift == 64) {
        bool sticky = ((norm_hi & 0x7FFFFFFFFFFFFFFFULL) != 0ULL) || low_nonzero;
        return sticky ? pack_f64_u2(sign, -1022, 1ULL) : pack_f64_u2(sign, 0, 0ULL);
    }
    uint64_t sig = norm_hi >> shift;
    uint64_t guard = (norm_hi >> (shift - 1)) & 1ULL;
    uint64_t low_mask = (1ULL << (shift - 1)) - 1ULL;
    bool sticky = ((norm_hi & low_mask) != 0ULL) || low_nonzero;
    if (guard != 0ULL && (sticky || ((sig & 1ULL) != 0ULL))) {
        sig++;
    }
    return pack_f64_u2(sign, -1022, sig);
}

inline uint2 u32x5_to_f64_rne_u2(
    int sign,
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4,
    int exp2_scale)
{
    int top_word;
    uint32_t hi32, mid32, lo32, tail_or;
    if (w4 != 0u) {
        top_word = 4; hi32 = w4; mid32 = w3; lo32 = w2; tail_or = w1 | w0;
    } else if (w3 != 0u) {
        top_word = 3; hi32 = w3; mid32 = w2; lo32 = w1; tail_or = w0;
    } else if (w2 != 0u) {
        top_word = 2; hi32 = w2; mid32 = w1; lo32 = w0; tail_or = 0u;
    } else if (w1 != 0u) {
        top_word = 1; hi32 = w1; mid32 = w0; lo32 = 0u; tail_or = 0u;
    } else if (w0 != 0u) {
        top_word = 0; hi32 = w0; mid32 = 0u; lo32 = 0u; tail_or = 0u;
    } else {
        return pack_f64_u2(0, 0, 0ULL);
    }

    int lz = (int)clz(hi32);
    int msb_bit = top_word * 32 + (31 - lz);
    int E = msb_bit + exp2_scale;
    if (E >= 1024) {
        return pack_f64_u2(sign, 1024, 0ULL);
    }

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
            if (sig53 == (1ULL << 53)) {
                sig53 >>= 1;
                E++;
            }
        }
        return pack_f64_u2(sign, E, sig53);
    }

    int shift = -1011 - E;
    if (shift > 64) {
        return pack_f64_u2(sign, 0, 0ULL);
    }
    if (shift == 64) {
        bool sticky = ((norm_hi & 0x7FFFFFFFFFFFFFFFULL) != 0ULL) || low_nonzero;
        return sticky ? pack_f64_u2(sign, -1022, 1ULL) : pack_f64_u2(sign, 0, 0ULL);
    }
    uint64_t sig = norm_hi >> shift;
    uint64_t guard = (norm_hi >> (shift - 1)) & 1ULL;
    uint64_t low_mask = (1ULL << (shift - 1)) - 1ULL;
    bool sticky = ((norm_hi & low_mask) != 0ULL) || low_nonzero;
    if (guard != 0ULL && (sticky || ((sig & 1ULL) != 0ULL))) {
        sig++;
    }
    return pack_f64_u2(sign, -1022, sig);
}

inline uint2 u32x7_to_f64_rne_u2(
    int sign,
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t w4, uint32_t w5, uint32_t w6,
    int exp2_scale)
{
    int top_word;
    uint32_t hi32, mid32, lo32, tail_or;
    if (w6 != 0u) {
        top_word = 6; hi32 = w6; mid32 = w5; lo32 = w4; tail_or = w3 | w2 | w1 | w0;
    } else if (w5 != 0u) {
        top_word = 5; hi32 = w5; mid32 = w4; lo32 = w3; tail_or = w2 | w1 | w0;
    } else if (w4 != 0u) {
        top_word = 4; hi32 = w4; mid32 = w3; lo32 = w2; tail_or = w1 | w0;
    } else if (w3 != 0u) {
        top_word = 3; hi32 = w3; mid32 = w2; lo32 = w1; tail_or = w0;
    } else if (w2 != 0u) {
        top_word = 2; hi32 = w2; mid32 = w1; lo32 = w0; tail_or = 0u;
    } else if (w1 != 0u) {
        top_word = 1; hi32 = w1; mid32 = w0; lo32 = 0u; tail_or = 0u;
    } else if (w0 != 0u) {
        top_word = 0; hi32 = w0; mid32 = 0u; lo32 = 0u; tail_or = 0u;
    } else {
        return pack_f64_u2(0, 0, 0ULL);
    }

    int lz = (int)clz(hi32);
    int msb_bit = top_word * 32 + (31 - lz);
    int E = msb_bit + exp2_scale;
    if (E >= 1024) {
        return pack_f64_u2(sign, 1024, 0ULL);
    }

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
            if (sig53 == (1ULL << 53)) {
                sig53 >>= 1;
                E++;
            }
        }
        return pack_f64_u2(sign, E, sig53);
    }

    int shift = -1011 - E;
    if (shift > 64) {
        return pack_f64_u2(sign, 0, 0ULL);
    }
    if (shift == 64) {
        bool sticky = ((norm_hi & 0x7FFFFFFFFFFFFFFFULL) != 0ULL) || low_nonzero;
        return sticky ? pack_f64_u2(sign, -1022, 1ULL) : pack_f64_u2(sign, 0, 0ULL);
    }
    uint64_t sig = norm_hi >> shift;
    uint64_t guard = (norm_hi >> (shift - 1)) & 1ULL;
    uint64_t low_mask = (1ULL << (shift - 1)) - 1ULL;
    bool sticky = ((norm_hi & low_mask) != 0ULL) || low_nonzero;
    if (guard != 0ULL && (sticky || ((sig & 1ULL) != 0ULL))) {
        sig++;
    }
    return pack_f64_u2(sign, -1022, sig);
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

template <int Moduli, int Limbs>
inline void crt_limb16_fixed_width_u32x5(
    device const uint8_t *C_rem, constant ozaki_mtl_crt_params_t &p, size_t elem_idx,
    thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2,
    thread uint32_t &m3, thread uint32_t &m4, thread int &sign)
{
    uint partial[Limbs] = {};
    float approx = 0.0f;
    size_t plane_stride = (size_t)p.M * (size_t)p.N;
    #pragma unroll
    for (int t = 0; t < Moduli; ++t) {
        uint residue = C_rem[(size_t)t * plane_stride + elem_idx];
        #pragma unroll
        for (int k = 0; k < Limbs; ++k) {
            partial[k] += residue * uint(p.Mi_yi_limbs[t][k]);
        }
        approx = fma(float(residue), p.q_weight_f32[t], approx);
    }

    int q = int(floor(approx + 0.5f));
    uint16_t mag[Limbs];
    int carry = 0;
    #pragma unroll
    for (int k = 0; k < Limbs; ++k) {
        int digit = int(partial[k]) + carry - q * int(p.M_limbs[k]);
        mag[k] = uint16_t(digit);
        carry = digit >> 16;
    }
    sign = carry < 0;
    if (sign) {
        uint carry_one = 1u;
        #pragma unroll
        for (int k = 0; k < Limbs; ++k) {
            uint digit = 0xffffu - uint(mag[k]) + carry_one;
            mag[k] = uint16_t(digit);
            carry_one = digit >> 16;
        }
    }

    m0 = (uint32_t)mag[0] | ((uint32_t)mag[1] << 16);
    m1 = (uint32_t)mag[2] | ((uint32_t)mag[3] << 16);
    m2 = (uint32_t)mag[4] | ((uint32_t)mag[5] << 16);
    m3 = (uint32_t)mag[6] | ((uint32_t)mag[7] << 16);
    m4 = (uint32_t)mag[8];

    uint32_t h0 = (uint32_t)p.M_half_limbs[0] | ((uint32_t)p.M_half_limbs[1] << 16);
    uint32_t h1 = (uint32_t)p.M_half_limbs[2] | ((uint32_t)p.M_half_limbs[3] << 16);
    uint32_t h2 = (uint32_t)p.M_half_limbs[4] | ((uint32_t)p.M_half_limbs[5] << 16);
    uint32_t h3 = (uint32_t)p.M_half_limbs[6] | ((uint32_t)p.M_half_limbs[7] << 16);
    uint32_t h4 = (uint32_t)p.M_half_limbs[8];

    bool gt_half = (m4 != h4) ? (m4 > h4)
                 : ((m3 != h3) ? (m3 > h3)
                 : ((m2 != h2) ? (m2 > h2)
                 : ((m1 != h1) ? (m1 > h1) : (m0 > h0))));
    if (gt_half) {
        uint32_t M0 = (uint32_t)p.M_limbs[0] | ((uint32_t)p.M_limbs[1] << 16);
        uint32_t M1 = (uint32_t)p.M_limbs[2] | ((uint32_t)p.M_limbs[3] << 16);
        uint32_t M2 = (uint32_t)p.M_limbs[4] | ((uint32_t)p.M_limbs[5] << 16);
        uint32_t M3 = (uint32_t)p.M_limbs[6] | ((uint32_t)p.M_limbs[7] << 16);
        uint32_t M4 = (uint32_t)p.M_limbs[8];

        uint64_t d0 = (uint64_t)M0 - (uint64_t)m0; m0 = (uint32_t)d0;
        uint64_t d1 = (uint64_t)M1 - (uint64_t)m1 - (d0 >> 63); m1 = (uint32_t)d1;
        uint64_t d2 = (uint64_t)M2 - (uint64_t)m2 - (d1 >> 63); m2 = (uint32_t)d2;
        uint64_t d3 = (uint64_t)M3 - (uint64_t)m3 - (d2 >> 63); m3 = (uint32_t)d3;
        uint64_t d4 = (uint64_t)M4 - (uint64_t)m4 - (d3 >> 63); m4 = (uint32_t)d4;
        sign ^= 1;
    }
}

inline uint2 u32x6_to_f64_rne_u2(
    int sign,
    uint32_t w0, uint32_t w1, uint32_t w2,
    uint32_t w3, uint32_t w4, uint32_t w5,
    int exp2_scale)
{
    int top_word;
    uint32_t hi32, mid32, lo32, tail_or;
    if (w5 != 0u) {
        top_word = 5; hi32 = w5; mid32 = w4; lo32 = w3; tail_or = w2 | w1 | w0;
    } else if (w4 != 0u) {
        top_word = 4; hi32 = w4; mid32 = w3; lo32 = w2; tail_or = w1 | w0;
    } else if (w3 != 0u) {
        top_word = 3; hi32 = w3; mid32 = w2; lo32 = w1; tail_or = w0;
    } else if (w2 != 0u) {
        top_word = 2; hi32 = w2; mid32 = w1; lo32 = w0; tail_or = 0u;
    } else if (w1 != 0u) {
        top_word = 1; hi32 = w1; mid32 = w0; lo32 = 0u; tail_or = 0u;
    } else if (w0 != 0u) {
        top_word = 0; hi32 = w0; mid32 = 0u; lo32 = 0u; tail_or = 0u;
    } else {
        return pack_f64_u2(0, 0, 0ULL);
    }

    int lz = (int)clz(hi32);
    int msb_bit = top_word * 32 + (31 - lz);
    int E = msb_bit + exp2_scale;
    if (E >= 1024) {
        return pack_f64_u2(sign, 1024, 0ULL);
    }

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
            if (sig53 == (1ULL << 53)) {
                sig53 >>= 1;
                E++;
            }
        }
        return pack_f64_u2(sign, E, sig53);
    }

    int shift = -1011 - E;
    if (shift > 64) {
        return pack_f64_u2(sign, 0, 0ULL);
    }
    if (shift == 64) {
        bool sticky = ((norm_hi & 0x7FFFFFFFFFFFFFFFULL) != 0ULL) || low_nonzero;
        return sticky ? pack_f64_u2(sign, -1022, 1ULL) : pack_f64_u2(sign, 0, 0ULL);
    }
    uint64_t sig = norm_hi >> shift;
    uint64_t guard = (norm_hi >> (shift - 1)) & 1ULL;
    uint64_t low_mask = (1ULL << (shift - 1)) - 1ULL;
    bool sticky = ((norm_hi & low_mask) != 0ULL) || low_nonzero;
    if (guard != 0ULL && (sticky || ((sig & 1ULL) != 0ULL))) {
        sig++;
    }
    return pack_f64_u2(sign, -1022, sig);
}

template <int Moduli, int Limbs>
inline void crt_limb16_fixed_width_u32(
    device const uint8_t *C_rem, constant ozaki_mtl_crt_params_t &p, size_t elem_idx,
    thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2, thread uint32_t &m3,
    thread int &sign)
{
    uint partial[Limbs] = {};
    float approx = 0.0f;
    size_t plane_stride = (size_t)p.M * (size_t)p.N;
    #pragma unroll
    for (int t = 0; t < Moduli; ++t) {
        uint residue = C_rem[(size_t)t * plane_stride + elem_idx];
        #pragma unroll
        for (int k = 0; k < Limbs; ++k) {
            partial[k] += residue * uint(p.Mi_yi_limbs[t][k]);
        }
        approx = fma(float(residue), p.q_weight_f32[t], approx);
    }

    int q = int(floor(approx + 0.5f));
    uint16_t mag[Limbs];
    int carry = 0;
    #pragma unroll
    for (int k = 0; k < Limbs; ++k) {
        int digit = int(partial[k]) + carry - q * int(p.M_limbs[k]);
        mag[k] = uint16_t(digit);
        carry = digit >> 16;
    }
    sign = carry < 0;
    if (sign) {
        uint carry_one = 1u;
        #pragma unroll
        for (int k = 0; k < Limbs; ++k) {
            uint digit = 0xffffu - uint(mag[k]) + carry_one;
            mag[k] = uint16_t(digit);
            carry_one = digit >> 16;
        }
    }

    m0 = (uint32_t)mag[0] | ((uint32_t)mag[1] << 16);
    m1 = (uint32_t)mag[2] | ((uint32_t)mag[3] << 16);
    m2 = (uint32_t)mag[4] | ((uint32_t)mag[5] << 16);
    m3 = (uint32_t)mag[6] | ((Limbs == 8) ? ((uint32_t)mag[7] << 16) : 0u);

    uint32_t h0 = (uint32_t)p.M_half_limbs[0] | ((uint32_t)p.M_half_limbs[1] << 16);
    uint32_t h1 = (uint32_t)p.M_half_limbs[2] | ((uint32_t)p.M_half_limbs[3] << 16);
    uint32_t h2 = (uint32_t)p.M_half_limbs[4] | ((uint32_t)p.M_half_limbs[5] << 16);
    uint32_t h3 = (uint32_t)p.M_half_limbs[6] | ((Limbs == 8) ? ((uint32_t)p.M_half_limbs[7] << 16) : 0u);

    bool gt_half = (m3 != h3) ? (m3 > h3)
                 : ((m2 != h2) ? (m2 > h2)
                 : ((m1 != h1) ? (m1 > h1) : (m0 > h0)));
    if (gt_half) {
        uint32_t M0 = (uint32_t)p.M_limbs[0] | ((uint32_t)p.M_limbs[1] << 16);
        uint32_t M1 = (uint32_t)p.M_limbs[2] | ((uint32_t)p.M_limbs[3] << 16);
        uint32_t M2 = (uint32_t)p.M_limbs[4] | ((uint32_t)p.M_limbs[5] << 16);
        uint32_t M3 = (uint32_t)p.M_limbs[6] | ((Limbs == 8) ? ((uint32_t)p.M_limbs[7] << 16) : 0u);

        uint64_t d0 = (uint64_t)M0 - (uint64_t)m0;
        m0 = (uint32_t)d0;
        uint64_t b0 = (d0 >> 63);
        uint64_t d1 = (uint64_t)M1 - (uint64_t)m1 - b0;
        m1 = (uint32_t)d1;
        uint64_t b1 = (d1 >> 63);
        uint64_t d2 = (uint64_t)M2 - (uint64_t)m2 - b1;
        m2 = (uint32_t)d2;
        uint64_t b2 = (d2 >> 63);
        uint64_t d3 = (uint64_t)M3 - (uint64_t)m3 - b2;
        m3 = (uint32_t)d3;
        sign ^= 1;
    }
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
        uint32_t m0, m1, m2, m3;
        int sign;
        crt_limb16_fixed_width_u32<14, 7>(C_rem, p, elem_idx, m0, m1, m2, m3, sign);
        C_out[elem_idx] = u32x4_to_f64_rne_u2(sign, m0, m1, m2, m3, scale);
    } else if (p.s == 15 && p.M_nlimbs == 8) {
        uint32_t m0, m1, m2, m3;
        int sign;
        crt_limb16_fixed_width_u32<15, 8>(C_rem, p, elem_idx, m0, m1, m2, m3, sign);
        C_out[elem_idx] = u32x4_to_f64_rne_u2(sign, m0, m1, m2, m3, scale);
    } else if (p.s == 16 && p.M_nlimbs == 8) {
        uint32_t m0, m1, m2, m3;
        int sign;
        crt_limb16_fixed_width_u32<16, 8>(C_rem, p, elem_idx, m0, m1, m2, m3, sign);
        C_out[elem_idx] = u32x4_to_f64_rne_u2(sign, m0, m1, m2, m3, scale);
    } else if (p.s == 17 && p.M_nlimbs == 9) {
        uint32_t m0, m1, m2, m3, m4;
        int sign;
        crt_limb16_fixed_width_u32x5<17, 9>(C_rem, p, elem_idx, m0, m1, m2, m3, m4, sign);
        C_out[elem_idx] = u32x5_to_f64_rne_u2(sign, m0, m1, m2, m3, m4, scale);
    } else if (p.s == 18 && p.M_nlimbs == 9) {
        uint32_t m0, m1, m2, m3, m4;
        int sign;
        crt_limb16_fixed_width_u32x5<18, 9>(C_rem, p, elem_idx, m0, m1, m2, m3, m4, sign);
        C_out[elem_idx] = u32x5_to_f64_rne_u2(sign, m0, m1, m2, m3, m4, scale);
    } else {
        C_out[elem_idx] = crt_limb16_general_to_u2_elem(C_rem, p, elem_idx, scale);
    }
}

/* Register-only fast-path CRT for alpha=1, beta=0, RowMajor contiguous C
 * (used by Phase 4 and Apple10 Phase 3 while keeping legacy crt_limb16_to_u2 untouched). */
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
 * Supports both s=14 (7 limbs) and s=16 (8 limbs) using exact u32x6_to_f64_rne_u2. */
template <int Moduli, int Limbs>
inline uint2 crt_limb16_vec2_finish(
    thread const uint (&partial)[Limbs], float approx,
    constant ozaki_mtl_crt_params_t &p, int scale)
{
    int q = int(floor(approx + 0.5f));
    uint16_t mag[Limbs];
    int carry = 0;
    #pragma unroll
    for (int k = 0; k < Limbs; ++k) {
        int digit = int(partial[k]) + carry - q * int(p.M_limbs[k]);
        mag[k] = uint16_t(digit);
        carry = digit >> 16;
    }
    int sign = carry < 0;
    if (sign) {
        uint carry_one = 1u;
        #pragma unroll
        for (int k = 0; k < Limbs; ++k) {
            uint digit = 0xffffu - uint(mag[k]) + carry_one;
            mag[k] = uint16_t(digit);
            carry_one = digit >> 16;
        }
    }

    uint32_t m0 = (uint32_t)mag[0] | ((uint32_t)mag[1] << 16);
    uint32_t m1 = (uint32_t)mag[2] | ((uint32_t)mag[3] << 16);
    uint32_t m2 = (uint32_t)mag[4] | ((uint32_t)mag[5] << 16);
    uint32_t m3 = (uint32_t)mag[6] | ((Limbs == 8) ? ((uint32_t)mag[7] << 16) : 0u);

    uint32_t h0 = (uint32_t)p.M_half_limbs[0] | ((uint32_t)p.M_half_limbs[1] << 16);
    uint32_t h1 = (uint32_t)p.M_half_limbs[2] | ((uint32_t)p.M_half_limbs[3] << 16);
    uint32_t h2 = (uint32_t)p.M_half_limbs[4] | ((uint32_t)p.M_half_limbs[5] << 16);
    uint32_t h3 = (uint32_t)p.M_half_limbs[6] | ((Limbs == 8) ? ((uint32_t)p.M_half_limbs[7] << 16) : 0u);

    bool gt_half = (m3 != h3) ? (m3 > h3)
                 : ((m2 != h2) ? (m2 > h2)
                 : ((m1 != h1) ? (m1 > h1) : (m0 > h0)));
    if (gt_half) {
        uint32_t M0 = (uint32_t)p.M_limbs[0] | ((uint32_t)p.M_limbs[1] << 16);
        uint32_t M1 = (uint32_t)p.M_limbs[2] | ((uint32_t)p.M_limbs[3] << 16);
        uint32_t M2 = (uint32_t)p.M_limbs[4] | ((uint32_t)p.M_limbs[5] << 16);
        uint32_t M3 = (uint32_t)p.M_limbs[6] | ((Limbs == 8) ? ((uint32_t)p.M_limbs[7] << 16) : 0u);

        uint64_t d0 = (uint64_t)M0 - (uint64_t)m0;
        m0 = (uint32_t)d0;
        uint64_t d1 = (uint64_t)M1 - (uint64_t)m1 - (d0 >> 63);
        m1 = (uint32_t)d1;
        uint64_t d2 = (uint64_t)M2 - (uint64_t)m2 - (d1 >> 63);
        m2 = (uint32_t)d2;
        uint64_t d3 = (uint64_t)M3 - (uint64_t)m3 - (d2 >> 63);
        m3 = (uint32_t)d3;
        sign ^= 1;
    }
    return u32x6_to_f64_rne_u2(sign, m0, m1, m2, m3, 0u, 0u, scale);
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
    uint2 r0 = crt_limb16_vec2_finish<Moduli, Limbs>(p0, approx.x, p, sc0);
    uint2 r1 = crt_limb16_vec2_finish<Moduli, Limbs>(p1, approx.y, p, sc1);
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

/* s=8: log2(M)=63.50 bits, 4 limbs, 2 u32 words */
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

/* s=9: log2(M)=71.33 bits, 5 limbs, 3 u32 words */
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

/* s=10: log2(M)=79.13 bits, 5 limbs, 3 u32 words */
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

/* s=11: log2(M)=86.89 bits, 6 limbs, 3 u32 words */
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

/* s=12: log2(M)=94.61 bits, 6 limbs, 3 u32 words */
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

#define OZAKI_DEFINE_CONST_REDUCE_S_4(S)                                                 \
inline void crt_limb16_const_reduce_s##S(                                                \
    uint p0, uint p1, uint p2, uint p3, float approx,                                    \
    thread uint32_t &m0, thread uint32_t &m1, thread int &sign)                          \
{                                                                                        \
    int q = int(floor(approx + 0.5f));                                                   \
    int d0 = int(p0) - q * kS##S##_M[0]; uint32_t a0 = uint32_t(d0) & 0xFFFFu; int c = d0 >> 16; \
    int d1 = int(p1) + c - q * kS##S##_M[1]; uint32_t a1 = uint32_t(d1) & 0xFFFFu; c = d1 >> 16; \
    int d2 = int(p2) + c - q * kS##S##_M[2]; uint32_t a2 = uint32_t(d2) & 0xFFFFu; c = d2 >> 16; \
    int d3 = int(p3) + c - q * kS##S##_M[3]; uint32_t a3 = uint32_t(d3) & 0xFFFFu; c = d3 >> 16; \
    m0 = a0 | (a1 << 16);                                                                \
    m1 = a2 | (a3 << 16);                                                                \
    sign = c < 0;                                                                        \
    if (sign) {                                                                          \
        uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0;                         \
        m1 = (~m1) + (uint32_t)(n0 >> 32);                                               \
    }                                                                                    \
    bool gt_half = (m1 != kS##S##_H32[1]) ? (m1 > kS##S##_H32[1]) : (m0 > kS##S##_H32[0]); \
    if (gt_half) {                                                                       \
        uint64_t s0 = (uint64_t)kS##S##_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0;        \
        uint64_t s1 = (uint64_t)kS##S##_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1; \
        sign ^= 1;                                                                       \
    }                                                                                    \
}                                                                                        \
inline uint2 crt_limb16_const_finish_s##S(                                               \
    uint p0, uint p1, uint p2, uint p3, float approx, int scale)                         \
{                                                                                        \
    uint32_t m0, m1; int sign;                                                           \
    crt_limb16_const_reduce_s##S(p0, p1, p2, p3, approx, m0, m1, sign);                  \
    return u32x4_to_f64_rne_u2(sign, m0, m1, 0u, 0u, scale);                             \
}                                                                                        \
inline uint2 crt_limb16_const_finish_ep_s##S(                                            \
    uint p0, uint p1, uint p2, uint p3, float approx, int scale,                         \
    constant ozaki_mtl_crt_epilogue_t &ep)                                               \
{                                                                                        \
    uint32_t m0, m1; int sign;                                                           \
    crt_limb16_const_reduce_s##S(p0, p1, p2, p3, approx, m0, m1, sign);                  \
    return u32x4_mul_alpha_to_f64_rne_u2(sign, m0, m1, 0u, 0u, scale, ep);               \
}

#define OZAKI_DEFINE_CONST_REDUCE_S_5(S)                                                 \
inline void crt_limb16_const_reduce_s##S(                                                \
    uint p0, uint p1, uint p2, uint p3, uint p4, float approx,                           \
    thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2, thread int &sign)     \
{                                                                                        \
    int q = int(floor(approx + 0.5f));                                                   \
    int d0 = int(p0) - q * kS##S##_M[0]; uint32_t a0 = uint32_t(d0) & 0xFFFFu; int c = d0 >> 16; \
    int d1 = int(p1) + c - q * kS##S##_M[1]; uint32_t a1 = uint32_t(d1) & 0xFFFFu; c = d1 >> 16; \
    int d2 = int(p2) + c - q * kS##S##_M[2]; uint32_t a2 = uint32_t(d2) & 0xFFFFu; c = d2 >> 16; \
    int d3 = int(p3) + c - q * kS##S##_M[3]; uint32_t a3 = uint32_t(d3) & 0xFFFFu; c = d3 >> 16; \
    int d4 = int(p4) + c - q * kS##S##_M[4]; uint32_t a4 = uint32_t(d4) & 0xFFFFu; c = d4 >> 16; \
    m0 = a0 | (a1 << 16);                                                                \
    m1 = a2 | (a3 << 16);                                                                \
    m2 = a4;                                                                             \
    sign = c < 0;                                                                        \
    if (sign) {                                                                          \
        uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0;                         \
        uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1;                   \
        m2 = ((~m2) + (uint32_t)(n1 >> 32)) & 0xFFFFu;                                   \
    }                                                                                    \
    bool gt_half = (m2 != kS##S##_H32[2]) ? (m2 > kS##S##_H32[2])                        \
                 : ((m1 != kS##S##_H32[1]) ? (m1 > kS##S##_H32[1]) : (m0 > kS##S##_H32[0])); \
    if (gt_half) {                                                                       \
        uint64_t s0 = (uint64_t)kS##S##_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0;        \
        uint64_t s1 = (uint64_t)kS##S##_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1; \
        uint64_t s2 = (uint64_t)kS##S##_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2; \
        sign ^= 1;                                                                       \
    }                                                                                    \
}                                                                                        \
inline uint2 crt_limb16_const_finish_s##S(                                               \
    uint p0, uint p1, uint p2, uint p3, uint p4, float approx, int scale)                \
{                                                                                        \
    uint32_t m0, m1, m2; int sign;                                                       \
    crt_limb16_const_reduce_s##S(p0, p1, p2, p3, p4, approx, m0, m1, m2, sign);          \
    return u32x4_to_f64_rne_u2(sign, m0, m1, m2, 0u, scale);                             \
}                                                                                        \
inline uint2 crt_limb16_const_finish_ep_s##S(                                            \
    uint p0, uint p1, uint p2, uint p3, uint p4, float approx, int scale,                \
    constant ozaki_mtl_crt_epilogue_t &ep)                                               \
{                                                                                        \
    uint32_t m0, m1, m2; int sign;                                                       \
    crt_limb16_const_reduce_s##S(p0, p1, p2, p3, p4, approx, m0, m1, m2, sign);          \
    return u32x4_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, 0u, scale, ep);               \
}

#define OZAKI_DEFINE_CONST_REDUCE_S_6(S)                                                 \
inline void crt_limb16_const_reduce_s##S(                                                \
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, float approx,                  \
    thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2, thread int &sign)     \
{                                                                                        \
    int q = int(floor(approx + 0.5f));                                                   \
    int d0 = int(p0) - q * kS##S##_M[0]; uint32_t a0 = uint32_t(d0) & 0xFFFFu; int c = d0 >> 16; \
    int d1 = int(p1) + c - q * kS##S##_M[1]; uint32_t a1 = uint32_t(d1) & 0xFFFFu; c = d1 >> 16; \
    int d2 = int(p2) + c - q * kS##S##_M[2]; uint32_t a2 = uint32_t(d2) & 0xFFFFu; c = d2 >> 16; \
    int d3 = int(p3) + c - q * kS##S##_M[3]; uint32_t a3 = uint32_t(d3) & 0xFFFFu; c = d3 >> 16; \
    int d4 = int(p4) + c - q * kS##S##_M[4]; uint32_t a4 = uint32_t(d4) & 0xFFFFu; c = d4 >> 16; \
    int d5 = int(p5) + c - q * kS##S##_M[5]; uint32_t a5 = uint32_t(d5) & 0xFFFFu; c = d5 >> 16; \
    m0 = a0 | (a1 << 16);                                                                \
    m1 = a2 | (a3 << 16);                                                                \
    m2 = a4 | (a5 << 16);                                                                \
    sign = c < 0;                                                                        \
    if (sign) {                                                                          \
        uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0;                         \
        uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1;                   \
        m2 = (~m2) + (uint32_t)(n1 >> 32);                                               \
    }                                                                                    \
    bool gt_half = (m2 != kS##S##_H32[2]) ? (m2 > kS##S##_H32[2])                        \
                 : ((m1 != kS##S##_H32[1]) ? (m1 > kS##S##_H32[1]) : (m0 > kS##S##_H32[0])); \
    if (gt_half) {                                                                       \
        uint64_t s0 = (uint64_t)kS##S##_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0;        \
        uint64_t s1 = (uint64_t)kS##S##_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1; \
        uint64_t s2 = (uint64_t)kS##S##_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2; \
        sign ^= 1;                                                                       \
    }                                                                                    \
}                                                                                        \
inline uint2 crt_limb16_const_finish_s##S(                                               \
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, float approx, int scale)       \
{                                                                                        \
    uint32_t m0, m1, m2; int sign;                                                       \
    crt_limb16_const_reduce_s##S(p0, p1, p2, p3, p4, p5, approx, m0, m1, m2, sign);      \
    return u32x4_to_f64_rne_u2(sign, m0, m1, m2, 0u, scale);                             \
}                                                                                        \
inline uint2 crt_limb16_const_finish_ep_s##S(                                            \
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, float approx, int scale,       \
    constant ozaki_mtl_crt_epilogue_t &ep)                                               \
{                                                                                        \
    uint32_t m0, m1, m2; int sign;                                                       \
    crt_limb16_const_reduce_s##S(p0, p1, p2, p3, p4, p5, approx, m0, m1, m2, sign);      \
    return u32x4_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, 0u, scale, ep);               \
}

OZAKI_DEFINE_CONST_REDUCE_S_4(8)
OZAKI_DEFINE_CONST_REDUCE_S_5(9)
OZAKI_DEFINE_CONST_REDUCE_S_5(10)
OZAKI_DEFINE_CONST_REDUCE_S_6(11)
OZAKI_DEFINE_CONST_REDUCE_S_6(12)
#undef OZAKI_DEFINE_CONST_REDUCE_S_4
#undef OZAKI_DEFINE_CONST_REDUCE_S_5
#undef OZAKI_DEFINE_CONST_REDUCE_S_6

inline void crt_limb16_const_reduce_s14(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, float approx,
    thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2, thread uint32_t &m3,
    thread int &sign)
{
    int q = int(floor(approx + 0.5f));
    int d0 = int(p0) - q * kS14_M[0]; uint32_t a0 = uint32_t(d0) & 0xFFFFu; int c = d0 >> 16;
    int d1 = int(p1) + c - q * kS14_M[1]; uint32_t a1 = uint32_t(d1) & 0xFFFFu; c = d1 >> 16;
    int d2 = int(p2) + c - q * kS14_M[2]; uint32_t a2 = uint32_t(d2) & 0xFFFFu; c = d2 >> 16;
    int d3 = int(p3) + c - q * kS14_M[3]; uint32_t a3 = uint32_t(d3) & 0xFFFFu; c = d3 >> 16;
    int d4 = int(p4) + c - q * kS14_M[4]; uint32_t a4 = uint32_t(d4) & 0xFFFFu; c = d4 >> 16;
    int d5 = int(p5) + c - q * kS14_M[5]; uint32_t a5 = uint32_t(d5) & 0xFFFFu; c = d5 >> 16;
    int d6 = int(p6) + c - q * kS14_M[6]; uint32_t a6 = uint32_t(d6) & 0xFFFFu; c = d6 >> 16;

    m0 = a0 | (a1 << 16);
    m1 = a2 | (a3 << 16);
    m2 = a4 | (a5 << 16);
    m3 = a6;
    sign = c < 0;
    if (sign) {
        uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0;
        uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1;
        uint64_t n2 = (uint64_t)(~m2) + (n1 >> 32); m2 = (uint32_t)n2;
        m3 = ((~m3) + (uint32_t)(n2 >> 32)) & 0xFFFFu;
    }

    bool gt_half = (m3 != kS14_H32[3]) ? (m3 > kS14_H32[3])
                 : ((m2 != kS14_H32[2]) ? (m2 > kS14_H32[2])
                 : ((m1 != kS14_H32[1]) ? (m1 > kS14_H32[1]) : (m0 > kS14_H32[0])));
    if (gt_half) {
        uint64_t s0 = (uint64_t)kS14_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0;
        uint64_t s1 = (uint64_t)kS14_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1;
        uint64_t s2 = (uint64_t)kS14_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2;
        uint64_t s3 = (uint64_t)kS14_M32[3] - (uint64_t)m3 - (s2 >> 63); m3 = (uint32_t)s3;
        sign ^= 1;
    }
}

inline void crt_limb16_const_reduce_s15(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, float approx,
    thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2, thread uint32_t &m3,
    thread int &sign)
{
    int q = int(floor(approx + 0.5f));
    int d0 = int(p0) - q * kS15_M[0]; uint32_t a0 = uint32_t(d0) & 0xFFFFu; int c = d0 >> 16;
    int d1 = int(p1) + c - q * kS15_M[1]; uint32_t a1 = uint32_t(d1) & 0xFFFFu; c = d1 >> 16;
    int d2 = int(p2) + c - q * kS15_M[2]; uint32_t a2 = uint32_t(d2) & 0xFFFFu; c = d2 >> 16;
    int d3 = int(p3) + c - q * kS15_M[3]; uint32_t a3 = uint32_t(d3) & 0xFFFFu; c = d3 >> 16;
    int d4 = int(p4) + c - q * kS15_M[4]; uint32_t a4 = uint32_t(d4) & 0xFFFFu; c = d4 >> 16;
    int d5 = int(p5) + c - q * kS15_M[5]; uint32_t a5 = uint32_t(d5) & 0xFFFFu; c = d5 >> 16;
    int d6 = int(p6) + c - q * kS15_M[6]; uint32_t a6 = uint32_t(d6) & 0xFFFFu; c = d6 >> 16;
    int d7 = int(p7) + c - q * kS15_M[7]; uint32_t a7 = uint32_t(d7) & 0xFFFFu; c = d7 >> 16;

    m0 = a0 | (a1 << 16);
    m1 = a2 | (a3 << 16);
    m2 = a4 | (a5 << 16);
    m3 = a6 | (a7 << 16);
    sign = c < 0;
    if (sign) {
        uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0;
        uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1;
        uint64_t n2 = (uint64_t)(~m2) + (n1 >> 32); m2 = (uint32_t)n2;
        m3 = (~m3) + (uint32_t)(n2 >> 32);
    }

    bool gt_half = (m3 != kS15_H32[3]) ? (m3 > kS15_H32[3])
                 : ((m2 != kS15_H32[2]) ? (m2 > kS15_H32[2])
                 : ((m1 != kS15_H32[1]) ? (m1 > kS15_H32[1]) : (m0 > kS15_H32[0])));
    if (gt_half) {
        uint64_t s0 = (uint64_t)kS15_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0;
        uint64_t s1 = (uint64_t)kS15_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1;
        uint64_t s2 = (uint64_t)kS15_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2;
        uint64_t s3 = (uint64_t)kS15_M32[3] - (uint64_t)m3 - (s2 >> 63); m3 = (uint32_t)s3;
        sign ^= 1;
    }
}

inline void crt_limb16_const_reduce_s16(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, float approx,
    thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2, thread uint32_t &m3,
    thread int &sign)
{
    int q = int(floor(approx + 0.5f));
    int d0 = int(p0) - q * kS16_M[0]; uint32_t a0 = uint32_t(d0) & 0xFFFFu; int c = d0 >> 16;
    int d1 = int(p1) + c - q * kS16_M[1]; uint32_t a1 = uint32_t(d1) & 0xFFFFu; c = d1 >> 16;
    int d2 = int(p2) + c - q * kS16_M[2]; uint32_t a2 = uint32_t(d2) & 0xFFFFu; c = d2 >> 16;
    int d3 = int(p3) + c - q * kS16_M[3]; uint32_t a3 = uint32_t(d3) & 0xFFFFu; c = d3 >> 16;
    int d4 = int(p4) + c - q * kS16_M[4]; uint32_t a4 = uint32_t(d4) & 0xFFFFu; c = d4 >> 16;
    int d5 = int(p5) + c - q * kS16_M[5]; uint32_t a5 = uint32_t(d5) & 0xFFFFu; c = d5 >> 16;
    int d6 = int(p6) + c - q * kS16_M[6]; uint32_t a6 = uint32_t(d6) & 0xFFFFu; c = d6 >> 16;
    int d7 = int(p7) + c - q * kS16_M[7]; uint32_t a7 = uint32_t(d7) & 0xFFFFu; c = d7 >> 16;

    m0 = a0 | (a1 << 16);
    m1 = a2 | (a3 << 16);
    m2 = a4 | (a5 << 16);
    m3 = a6 | (a7 << 16);
    sign = c < 0;
    if (sign) {
        uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0;
        uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1;
        uint64_t n2 = (uint64_t)(~m2) + (n1 >> 32); m2 = (uint32_t)n2;
        m3 = (~m3) + (uint32_t)(n2 >> 32);
    }

    bool gt_half = (m3 != kS16_H32[3]) ? (m3 > kS16_H32[3])
                 : ((m2 != kS16_H32[2]) ? (m2 > kS16_H32[2])
                 : ((m1 != kS16_H32[1]) ? (m1 > kS16_H32[1]) : (m0 > kS16_H32[0])));
    if (gt_half) {
        uint64_t s0 = (uint64_t)kS16_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0;
        uint64_t s1 = (uint64_t)kS16_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1;
        uint64_t s2 = (uint64_t)kS16_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2;
        uint64_t s3 = (uint64_t)kS16_M32[3] - (uint64_t)m3 - (s2 >> 63); m3 = (uint32_t)s3;
        sign ^= 1;
    }
}

inline void crt_limb16_const_reduce_s17(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, uint p8, float approx,
    thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2, thread uint32_t &m3, thread uint32_t &m4,
    thread int &sign)
{
    int q = int(floor(approx + 0.5f));
    int d0 = int(p0) - q * kS17_M[0]; uint32_t a0 = uint32_t(d0) & 0xFFFFu; int c = d0 >> 16;
    int d1 = int(p1) + c - q * kS17_M[1]; uint32_t a1 = uint32_t(d1) & 0xFFFFu; c = d1 >> 16;
    int d2 = int(p2) + c - q * kS17_M[2]; uint32_t a2 = uint32_t(d2) & 0xFFFFu; c = d2 >> 16;
    int d3 = int(p3) + c - q * kS17_M[3]; uint32_t a3 = uint32_t(d3) & 0xFFFFu; c = d3 >> 16;
    int d4 = int(p4) + c - q * kS17_M[4]; uint32_t a4 = uint32_t(d4) & 0xFFFFu; c = d4 >> 16;
    int d5 = int(p5) + c - q * kS17_M[5]; uint32_t a5 = uint32_t(d5) & 0xFFFFu; c = d5 >> 16;
    int d6 = int(p6) + c - q * kS17_M[6]; uint32_t a6 = uint32_t(d6) & 0xFFFFu; c = d6 >> 16;
    int d7 = int(p7) + c - q * kS17_M[7]; uint32_t a7 = uint32_t(d7) & 0xFFFFu; c = d7 >> 16;
    int d8 = int(p8) + c - q * kS17_M[8]; uint32_t a8 = uint32_t(d8) & 0xFFFFu; c = d8 >> 16;

    m0 = a0 | (a1 << 16);
    m1 = a2 | (a3 << 16);
    m2 = a4 | (a5 << 16);
    m3 = a6 | (a7 << 16);
    m4 = a8;
    sign = c < 0;
    if (sign) {
        uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0;
        uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1;
        uint64_t n2 = (uint64_t)(~m2) + (n1 >> 32); m2 = (uint32_t)n2;
        uint64_t n3 = (uint64_t)(~m3) + (n2 >> 32); m3 = (uint32_t)n3;
        m4 = ((~m4) + (uint32_t)(n3 >> 32)) & 0xFFFFu;
    }

    bool gt_half = (m4 != kS17_H32[4]) ? (m4 > kS17_H32[4])
                 : ((m3 != kS17_H32[3]) ? (m3 > kS17_H32[3])
                 : ((m2 != kS17_H32[2]) ? (m2 > kS17_H32[2])
                 : ((m1 != kS17_H32[1]) ? (m1 > kS17_H32[1]) : (m0 > kS17_H32[0]))));
    if (gt_half) {
        uint64_t s0 = (uint64_t)kS17_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0;
        uint64_t s1 = (uint64_t)kS17_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1;
        uint64_t s2 = (uint64_t)kS17_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2;
        uint64_t s3 = (uint64_t)kS17_M32[3] - (uint64_t)m3 - (s2 >> 63); m3 = (uint32_t)s3;
        uint64_t s4 = (uint64_t)kS17_M32[4] - (uint64_t)m4 - (s3 >> 63); m4 = (uint32_t)s4;
        sign ^= 1;
    }
}

inline void crt_limb16_const_reduce_s18(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, uint p8, float approx,
    thread uint32_t &m0, thread uint32_t &m1, thread uint32_t &m2, thread uint32_t &m3, thread uint32_t &m4,
    thread int &sign)
{
    int q = int(floor(approx + 0.5f));
    int d0 = int(p0) - q * kS18_M[0]; uint32_t a0 = uint32_t(d0) & 0xFFFFu; int c = d0 >> 16;
    int d1 = int(p1) + c - q * kS18_M[1]; uint32_t a1 = uint32_t(d1) & 0xFFFFu; c = d1 >> 16;
    int d2 = int(p2) + c - q * kS18_M[2]; uint32_t a2 = uint32_t(d2) & 0xFFFFu; c = d2 >> 16;
    int d3 = int(p3) + c - q * kS18_M[3]; uint32_t a3 = uint32_t(d3) & 0xFFFFu; c = d3 >> 16;
    int d4 = int(p4) + c - q * kS18_M[4]; uint32_t a4 = uint32_t(d4) & 0xFFFFu; c = d4 >> 16;
    int d5 = int(p5) + c - q * kS18_M[5]; uint32_t a5 = uint32_t(d5) & 0xFFFFu; c = d5 >> 16;
    int d6 = int(p6) + c - q * kS18_M[6]; uint32_t a6 = uint32_t(d6) & 0xFFFFu; c = d6 >> 16;
    int d7 = int(p7) + c - q * kS18_M[7]; uint32_t a7 = uint32_t(d7) & 0xFFFFu; c = d7 >> 16;
    int d8 = int(p8) + c - q * kS18_M[8]; uint32_t a8 = uint32_t(d8) & 0xFFFFu; c = d8 >> 16;

    m0 = a0 | (a1 << 16);
    m1 = a2 | (a3 << 16);
    m2 = a4 | (a5 << 16);
    m3 = a6 | (a7 << 16);
    m4 = a8;
    sign = c < 0;
    if (sign) {
        uint64_t n0 = (uint64_t)(~m0) + 1ULL; m0 = (uint32_t)n0;
        uint64_t n1 = (uint64_t)(~m1) + (n0 >> 32); m1 = (uint32_t)n1;
        uint64_t n2 = (uint64_t)(~m2) + (n1 >> 32); m2 = (uint32_t)n2;
        uint64_t n3 = (uint64_t)(~m3) + (n2 >> 32); m3 = (uint32_t)n3;
        m4 = ((~m4) + (uint32_t)(n3 >> 32)) & 0xFFFFu;
    }

    bool gt_half = (m4 != kS18_H32[4]) ? (m4 > kS18_H32[4])
                 : ((m3 != kS18_H32[3]) ? (m3 > kS18_H32[3])
                 : ((m2 != kS18_H32[2]) ? (m2 > kS18_H32[2])
                 : ((m1 != kS18_H32[1]) ? (m1 > kS18_H32[1]) : (m0 > kS18_H32[0]))));
    if (gt_half) {
        uint64_t s0 = (uint64_t)kS18_M32[0] - (uint64_t)m0; m0 = (uint32_t)s0;
        uint64_t s1 = (uint64_t)kS18_M32[1] - (uint64_t)m1 - (s0 >> 63); m1 = (uint32_t)s1;
        uint64_t s2 = (uint64_t)kS18_M32[2] - (uint64_t)m2 - (s1 >> 63); m2 = (uint32_t)s2;
        uint64_t s3 = (uint64_t)kS18_M32[3] - (uint64_t)m3 - (s2 >> 63); m3 = (uint32_t)s3;
        uint64_t s4 = (uint64_t)kS18_M32[4] - (uint64_t)m4 - (s3 >> 63); m4 = (uint32_t)s4;
        sign ^= 1;
    }
}

inline uint2 crt_limb16_const_finish_s14(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, float approx, int scale)
{
    uint32_t m0, m1, m2, m3; int sign;
    crt_limb16_const_reduce_s14(p0, p1, p2, p3, p4, p5, p6, approx, m0, m1, m2, m3, sign);
    return u32x4_to_f64_rne_u2(sign, m0, m1, m2, m3, scale);
}

inline uint2 crt_limb16_const_finish_s15(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, float approx, int scale)
{
    uint32_t m0, m1, m2, m3; int sign;
    crt_limb16_const_reduce_s15(p0, p1, p2, p3, p4, p5, p6, p7, approx, m0, m1, m2, m3, sign);
    return u32x4_to_f64_rne_u2(sign, m0, m1, m2, m3, scale);
}

inline uint2 crt_limb16_const_finish_s16(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, float approx, int scale)
{
    uint32_t m0, m1, m2, m3; int sign;
    crt_limb16_const_reduce_s16(p0, p1, p2, p3, p4, p5, p6, p7, approx, m0, m1, m2, m3, sign);
    return u32x4_to_f64_rne_u2(sign, m0, m1, m2, m3, scale);
}

inline uint2 crt_limb16_const_finish_s17(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, uint p8, float approx, int scale)
{
    uint32_t m0, m1, m2, m3, m4; int sign;
    crt_limb16_const_reduce_s17(p0, p1, p2, p3, p4, p5, p6, p7, p8, approx, m0, m1, m2, m3, m4, sign);
    return u32x5_to_f64_rne_u2(sign, m0, m1, m2, m3, m4, scale);
}

inline uint2 crt_limb16_const_finish_s18(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, uint p8, float approx, int scale)
{
    uint32_t m0, m1, m2, m3, m4; int sign;
    crt_limb16_const_reduce_s18(p0, p1, p2, p3, p4, p5, p6, p7, p8, approx, m0, m1, m2, m3, m4, sign);
    return u32x5_to_f64_rne_u2(sign, m0, m1, m2, m3, m4, scale);
}

inline uint2 crt_limb16_const_finish_ep_s14(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, float approx, int scale,
    constant ozaki_mtl_crt_epilogue_t &ep)
{
    uint32_t m0, m1, m2, m3; int sign;
    crt_limb16_const_reduce_s14(p0, p1, p2, p3, p4, p5, p6, approx, m0, m1, m2, m3, sign);
    return u32x4_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, m3, scale, ep);
}

inline uint2 crt_limb16_const_finish_ep_s15(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, float approx, int scale,
    constant ozaki_mtl_crt_epilogue_t &ep)
{
    uint32_t m0, m1, m2, m3; int sign;
    crt_limb16_const_reduce_s15(p0, p1, p2, p3, p4, p5, p6, p7, approx, m0, m1, m2, m3, sign);
    return u32x4_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, m3, scale, ep);
}

inline uint2 crt_limb16_const_finish_ep_s16(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, float approx, int scale,
    constant ozaki_mtl_crt_epilogue_t &ep)
{
    uint32_t m0, m1, m2, m3; int sign;
    crt_limb16_const_reduce_s16(p0, p1, p2, p3, p4, p5, p6, p7, approx, m0, m1, m2, m3, sign);
    return u32x4_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, m3, scale, ep);
}

inline uint2 crt_limb16_const_finish_ep_s17(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, uint p8, float approx, int scale,
    constant ozaki_mtl_crt_epilogue_t &ep)
{
    uint32_t m0, m1, m2, m3, m4; int sign;
    crt_limb16_const_reduce_s17(p0, p1, p2, p3, p4, p5, p6, p7, p8, approx, m0, m1, m2, m3, m4, sign);
    return u32x5_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, m3, m4, scale, ep);
}

inline uint2 crt_limb16_const_finish_ep_s18(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, uint p8, float approx, int scale,
    constant ozaki_mtl_crt_epilogue_t &ep)
{
    uint32_t m0, m1, m2, m3, m4; int sign;
    crt_limb16_const_reduce_s18(p0, p1, p2, p3, p4, p5, p6, p7, p8, approx, m0, m1, m2, m3, m4, sign);
    return u32x5_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, m3, m4, scale, ep);
}

inline void crt_limb16_const_vec4_s14_body(
    device const uchar4 *C_rem4,
    device const int32_t *mu_A,
    device const int4 *nu_B4,
    device uint4 *C_out4,
    int M, int row, int col4, int n4)
{
    size_t ps4 = (size_t)M * (size_t)n4;
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u);
    float4 approx = float4(0.0f);
    #pragma unroll
    for (int t = 0; t < 14; ++t) {
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);
        p0 += res * kS14_W[t][0];
        p1 += res * kS14_W[t][1];
        p2 += res * kS14_W[t][2];
        p3 += res * kS14_W[t][3];
        p4 += res * kS14_W[t][4];
        p5 += res * kS14_W[t][5];
        p6 += res * kS14_W[t][6];
        approx = fma(float4(res), kS14_Q[t], approx);
    }
    int mu = mu_A[row];
    int4 nu4 = nu_B4[col4];
    int sc0 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.x));
    int sc1 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.y));
    int sc2 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.z));
    int sc3 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.w));
    uint2 r0 = crt_limb16_const_finish_s14(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, approx.x, sc0);
    uint2 r1 = crt_limb16_const_finish_s14(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, approx.y, sc1);
    uint2 r2 = crt_limb16_const_finish_s14(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, approx.z, sc2);
    uint2 r3 = crt_limb16_const_finish_s14(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, approx.w, sc3);
    C_out4[idx4 * 2u]      = uint4(r0.x, r0.y, r1.x, r1.y);
    C_out4[idx4 * 2u + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);
}

inline void crt_limb16_const_vec4_s15_body(
    device const uchar4 *C_rem4,
    device const int32_t *mu_A,
    device const int4 *nu_B4,
    device uint4 *C_out4,
    int M, int row, int col4, int n4)
{
    size_t ps4 = (size_t)M * (size_t)n4;
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u);
    float4 approx = float4(0.0f);
    #pragma unroll
    for (int t = 0; t < 15; ++t) {
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);
        p0 += res * kS15_W[t][0];
        p1 += res * kS15_W[t][1];
        p2 += res * kS15_W[t][2];
        p3 += res * kS15_W[t][3];
        p4 += res * kS15_W[t][4];
        p5 += res * kS15_W[t][5];
        p6 += res * kS15_W[t][6];
        p7 += res * kS15_W[t][7];
        approx = fma(float4(res), kS15_Q[t], approx);
    }
    int mu = mu_A[row];
    int4 nu4 = nu_B4[col4];
    int sc0 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.x));
    int sc1 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.y));
    int sc2 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.z));
    int sc3 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.w));
    uint2 r0 = crt_limb16_const_finish_s15(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, approx.x, sc0);
    uint2 r1 = crt_limb16_const_finish_s15(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, approx.y, sc1);
    uint2 r2 = crt_limb16_const_finish_s15(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, approx.z, sc2);
    uint2 r3 = crt_limb16_const_finish_s15(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, approx.w, sc3);
    C_out4[idx4 * 2u]      = uint4(r0.x, r0.y, r1.x, r1.y);
    C_out4[idx4 * 2u + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);
}

inline void crt_limb16_const_vec4_s16_body(
    device const uchar4 *C_rem4,
    device const int32_t *mu_A,
    device const int4 *nu_B4,
    device uint4 *C_out4,
    int M, int row, int col4, int n4)
{
    size_t ps4 = (size_t)M * (size_t)n4;
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u);
    float4 approx = float4(0.0f);
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);
        p0 += res * kS16_W[t][0];
        p1 += res * kS16_W[t][1];
        p2 += res * kS16_W[t][2];
        p3 += res * kS16_W[t][3];
        p4 += res * kS16_W[t][4];
        p5 += res * kS16_W[t][5];
        p6 += res * kS16_W[t][6];
        p7 += res * kS16_W[t][7];
        approx = fma(float4(res), kS16_Q[t], approx);
    }
    int mu = mu_A[row];
    int4 nu4 = nu_B4[col4];
    int sc0 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.x));
    int sc1 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.y));
    int sc2 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.z));
    int sc3 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.w));
    uint2 r0 = crt_limb16_const_finish_s16(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, approx.x, sc0);
    uint2 r1 = crt_limb16_const_finish_s16(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, approx.y, sc1);
    uint2 r2 = crt_limb16_const_finish_s16(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, approx.z, sc2);
    uint2 r3 = crt_limb16_const_finish_s16(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, approx.w, sc3);
    C_out4[idx4 * 2u]      = uint4(r0.x, r0.y, r1.x, r1.y);
    C_out4[idx4 * 2u + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);
}

inline void crt_limb16_const_vec4_s17_body(
    device const uchar4 *C_rem4,
    device const int32_t *mu_A,
    device const int4 *nu_B4,
    device uint4 *C_out4,
    int M, int row, int col4, int n4)
{
    size_t ps4 = (size_t)M * (size_t)n4;
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u), p8 = uint4(0u);
    float4 approx = float4(0.0f);
    #pragma unroll
    for (int t = 0; t < 17; ++t) {
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);
        p0 += res * kS17_W[t][0];
        p1 += res * kS17_W[t][1];
        p2 += res * kS17_W[t][2];
        p3 += res * kS17_W[t][3];
        p4 += res * kS17_W[t][4];
        p5 += res * kS17_W[t][5];
        p6 += res * kS17_W[t][6];
        p7 += res * kS17_W[t][7];
        p8 += res * kS17_W[t][8];
        approx = fma(float4(res), kS17_Q[t], approx);
    }
    int mu = mu_A[row];
    int4 nu4 = nu_B4[col4];
    int sc0 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.x));
    int sc1 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.y));
    int sc2 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.z));
    int sc3 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.w));
    uint2 r0 = crt_limb16_const_finish_s17(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, approx.x, sc0);
    uint2 r1 = crt_limb16_const_finish_s17(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, approx.y, sc1);
    uint2 r2 = crt_limb16_const_finish_s17(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, approx.z, sc2);
    uint2 r3 = crt_limb16_const_finish_s17(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, approx.w, sc3);
    C_out4[idx4 * 2u]      = uint4(r0.x, r0.y, r1.x, r1.y);
    C_out4[idx4 * 2u + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);
}

inline void crt_limb16_const_vec4_s18_body(
    device const uchar4 *C_rem4,
    device const int32_t *mu_A,
    device const int4 *nu_B4,
    device uint4 *C_out4,
    int M, int row, int col4, int n4)
{
    size_t ps4 = (size_t)M * (size_t)n4;
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u), p8 = uint4(0u);
    float4 approx = float4(0.0f);
    #pragma unroll
    for (int t = 0; t < 18; ++t) {
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);
        p0 += res * kS18_W[t][0];
        p1 += res * kS18_W[t][1];
        p2 += res * kS18_W[t][2];
        p3 += res * kS18_W[t][3];
        p4 += res * kS18_W[t][4];
        p5 += res * kS18_W[t][5];
        p6 += res * kS18_W[t][6];
        p7 += res * kS18_W[t][7];
        p8 += res * kS18_W[t][8];
        approx = fma(float4(res), kS18_Q[t], approx);
    }
    int mu = mu_A[row];
    int4 nu4 = nu_B4[col4];
    int sc0 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.x));
    int sc1 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.y));
    int sc2 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.z));
    int sc3 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.w));
    uint2 r0 = crt_limb16_const_finish_s18(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, approx.x, sc0);
    uint2 r1 = crt_limb16_const_finish_s18(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, approx.y, sc1);
    uint2 r2 = crt_limb16_const_finish_s18(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, approx.z, sc2);
    uint2 r3 = crt_limb16_const_finish_s18(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, approx.w, sc3);
    C_out4[idx4 * 2u]      = uint4(r0.x, r0.y, r1.x, r1.y);
    C_out4[idx4 * 2u + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);
}

/* Dedicated per-s fast-path const_vec4 kernels (alpha=1, beta=0, RowMajor contiguous C). */
#define OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(S)                                          \
kernel void crt_limb16_const_vec4_s##S##_u2(                                             \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    int col4 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_limb16_const_vec4_s##S##_body(                                                   \
        reinterpret_cast<device const uchar4 *>(C_rem),                                  \
        mu_A, reinterpret_cast<device const int4 *>(nu_B),                               \
        reinterpret_cast<device uint4 *>(C_out), p.M, row, col4, n4);                    \
}                                                                                        \
kernel void crt_limb16_const_vec4_s##S##_guarded_u2(                                     \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    device const uint32_t *status_flag [[buffer(5)]],                                    \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    int col4 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_limb16_const_vec4_s##S##_body(                                                   \
        reinterpret_cast<device const uchar4 *>(C_rem),                                  \
        mu_A, reinterpret_cast<device const int4 *>(nu_B),                               \
        reinterpret_cast<device uint4 *>(C_out), p.M, row, col4, n4);                    \
}

#define OZAKI_DEFINE_CONST_VEC4_BODY_S_4(S)                                              \
inline void crt_limb16_const_vec4_s##S##_body(                                           \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint4 *C_out4, int M, int row, int col4, int n4)                              \
{                                                                                        \
    size_t ps4 = (size_t)M * (size_t)n4;                                                 \
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                               \
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);                \
    float4 approx = float4(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        approx = fma(float4(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int4 nu4 = nu_B4[col4];                                                              \
    int sc0 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.x));                          \
    int sc1 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.y));                          \
    int sc2 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.z));                          \
    int sc3 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.w));                          \
    uint2 r0 = crt_limb16_const_finish_s##S(p0.x, p1.x, p2.x, p3.x, approx.x, sc0);      \
    uint2 r1 = crt_limb16_const_finish_s##S(p0.y, p1.y, p2.y, p3.y, approx.y, sc1);      \
    uint2 r2 = crt_limb16_const_finish_s##S(p0.z, p1.z, p2.z, p3.z, approx.z, sc2);      \
    uint2 r3 = crt_limb16_const_finish_s##S(p0.w, p1.w, p2.w, p3.w, approx.w, sc3);      \
    C_out4[idx4 * 2u]      = uint4(r0.x, r0.y, r1.x, r1.y);                              \
    C_out4[idx4 * 2u + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);                              \
}

#define OZAKI_DEFINE_CONST_VEC4_BODY_S_5(S)                                              \
inline void crt_limb16_const_vec4_s##S##_body(                                           \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint4 *C_out4, int M, int row, int col4, int n4)                              \
{                                                                                        \
    size_t ps4 = (size_t)M * (size_t)n4;                                                 \
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                               \
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u), p4 = uint4(0u);\
    float4 approx = float4(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        p4 += res * kS##S##_W[t][4];                                                     \
        approx = fma(float4(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int4 nu4 = nu_B4[col4];                                                              \
    int sc0 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.x));                          \
    int sc1 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.y));                          \
    int sc2 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.z));                          \
    int sc3 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.w));                          \
    uint2 r0 = crt_limb16_const_finish_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, approx.x, sc0);\
    uint2 r1 = crt_limb16_const_finish_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, approx.y, sc1);\
    uint2 r2 = crt_limb16_const_finish_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, approx.z, sc2);\
    uint2 r3 = crt_limb16_const_finish_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, approx.w, sc3);\
    C_out4[idx4 * 2u]      = uint4(r0.x, r0.y, r1.x, r1.y);                              \
    C_out4[idx4 * 2u + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);                              \
}

#define OZAKI_DEFINE_CONST_VEC4_BODY_S_6(S)                                              \
inline void crt_limb16_const_vec4_s##S##_body(                                           \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint4 *C_out4, int M, int row, int col4, int n4)                              \
{                                                                                        \
    size_t ps4 = (size_t)M * (size_t)n4;                                                 \
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                               \
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u);                                \
    uint4 p3 = uint4(0u), p4 = uint4(0u), p5 = uint4(0u);                                \
    float4 approx = float4(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                        \
        approx = fma(float4(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int4 nu4 = nu_B4[col4];                                                              \
    int sc0 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.x));                          \
    int sc1 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.y));                          \
    int sc2 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.z));                          \
    int sc3 = clamp_f64_scale(-((int64_t)mu + (int64_t)nu4.w));                          \
    uint2 r0 = crt_limb16_const_finish_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, approx.x, sc0); \
    uint2 r1 = crt_limb16_const_finish_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, approx.y, sc1); \
    uint2 r2 = crt_limb16_const_finish_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, approx.z, sc2); \
    uint2 r3 = crt_limb16_const_finish_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, approx.w, sc3); \
    C_out4[idx4 * 2u]      = uint4(r0.x, r0.y, r1.x, r1.y);                              \
    C_out4[idx4 * 2u + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);                              \
}

OZAKI_DEFINE_CONST_VEC4_BODY_S_4(8)
OZAKI_DEFINE_CONST_VEC4_BODY_S_5(9)
OZAKI_DEFINE_CONST_VEC4_BODY_S_5(10)
OZAKI_DEFINE_CONST_VEC4_BODY_S_6(11)
OZAKI_DEFINE_CONST_VEC4_BODY_S_6(12)
#undef OZAKI_DEFINE_CONST_VEC4_BODY_S_4
#undef OZAKI_DEFINE_CONST_VEC4_BODY_S_5
#undef OZAKI_DEFINE_CONST_VEC4_BODY_S_6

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

inline void crt_limb16_const_vec4_u2_impl(
    device const uint8_t *C_rem,
    device const int32_t *mu_A,
    device const int32_t *nu_B,
    device uint2 *C_out,
    constant ozaki_mtl_crt_params_t &p,
    uint2 gid)
{
    int col4 = (int)gid.x;
    int row = (int)gid.y;
    int n4 = p.N >> 2;
    if (row >= p.M || col4 >= n4) return;
    device const uchar4 *C_rem4 = reinterpret_cast<device const uchar4 *>(C_rem);
    device const int4 *nu_B4 = reinterpret_cast<device const int4 *>(nu_B);
    device uint4 *C_out4 = reinterpret_cast<device uint4 *>(C_out);
    if (p.s == 14 && p.M_nlimbs == 7) {
        crt_limb16_const_vec4_s14_body(C_rem4, mu_A, nu_B4, C_out4, p.M, row, col4, n4);
    } else if (p.s == 15 && p.M_nlimbs == 8) {
        crt_limb16_const_vec4_s15_body(C_rem4, mu_A, nu_B4, C_out4, p.M, row, col4, n4);
    } else if (p.s == 16 && p.M_nlimbs == 8) {
        crt_limb16_const_vec4_s16_body(C_rem4, mu_A, nu_B4, C_out4, p.M, row, col4, n4);
    } else if (p.s == 17 && p.M_nlimbs == 9) {
        crt_limb16_const_vec4_s17_body(C_rem4, mu_A, nu_B4, C_out4, p.M, row, col4, n4);
    } else if (p.s == 18 && p.M_nlimbs == 9) {
        crt_limb16_const_vec4_s18_body(C_rem4, mu_A, nu_B4, C_out4, p.M, row, col4, n4);
    } else {
        for (int j = 0; j < 4; ++j) {
            crt_limb16_fast_u2_impl(C_rem, mu_A, nu_B, C_out, p, uint2((uint)((col4 << 2) + j), (uint)row));
        }
    }
}

kernel void crt_limb16_const_vec4_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    crt_limb16_const_vec4_u2_impl(C_rem, mu_A, nu_B, C_out, p, gid);
}

kernel void crt_limb16_const_vec4_guarded_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    device const uint32_t *status_flag [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (status_flag[0] != 0u) return;
    crt_limb16_const_vec4_u2_impl(C_rem, mu_A, nu_B, C_out, p, gid);
}

/* ============================================================================
 * Dedicated Per-s Coalesced RowMajor const_vec4 Epilogue CRT (Full & Upper-Tri)
 * ============================================================================
 * Serves RowMajor (c_col_stride == 1, arbitrary c_row_stride >= N, N % 4 == 0)
 * for any alpha and any beta (beta == 0 never reads C_out).
 * Also serves ColMajor DGEMM (via C^T swap) and ColMajor lower DSYRK (via
 * RowMajor upper view where col >= row is strictly preserved and col < row is
 * never read or written). */

inline void store_epilogue_quad_rowmajor(
    device uint2 *C_out, size_t c_base,
    uint2 r0, uint2 r1, uint2 r2, uint2 r3,
    constant ozaki_mtl_crt_epilogue_t &ep)
{
    if (ep.beta_kind == 0) {
        C_out[c_base + 0u] = r0;
        C_out[c_base + 1u] = r1;
        C_out[c_base + 2u] = r2;
        C_out[c_base + 3u] = r3;
    } else {
        C_out[c_base + 0u] = apply_beta_u2(r0, C_out[c_base + 0u], ep);
        C_out[c_base + 1u] = apply_beta_u2(r1, C_out[c_base + 1u], ep);
        C_out[c_base + 2u] = apply_beta_u2(r2, C_out[c_base + 2u], ep);
        C_out[c_base + 3u] = apply_beta_u2(r3, C_out[c_base + 3u], ep);
    }
}

inline void store_epilogue_quad_upper_rowmajor(
    device uint2 *C_out, size_t c_base, int row, int col0,
    uint2 r0, uint2 r1, uint2 r2, uint2 r3,
    constant ozaki_mtl_crt_epilogue_t &ep)
{
    if (col0 >= row) {
        store_epilogue_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, ep);
        return;
    }
    /* Diagonal quad: strictly skip col < row (never read or write). */
    if (ep.beta_kind == 0) {
        if (col0 + 1 >= row) C_out[c_base + 1u] = r1;
        if (col0 + 2 >= row) C_out[c_base + 2u] = r2;
        if (col0 + 3 >= row) C_out[c_base + 3u] = r3;
    } else {
        if (col0 + 1 >= row) C_out[c_base + 1u] = apply_beta_u2(r1, C_out[c_base + 1u], ep);
        if (col0 + 2 >= row) C_out[c_base + 2u] = apply_beta_u2(r2, C_out[c_base + 2u], ep);
        if (col0 + 3 >= row) C_out[c_base + 3u] = apply_beta_u2(r3, C_out[c_base + 3u], ep);
    }
}

inline uint2 crt_upper_tri_block_xy(uint idx) {
    uint ly = (uint)floor((sqrt(fma(8.0f, float(idx), 1.0f)) - 1.0f) * 0.5f);
    while (((ly + 1u) * (ly + 2u)) >> 1 <= idx) ++ly;
    while ((ly * (ly + 1u)) >> 1 > idx) --ly;
    uint lx = idx - ((ly * (ly + 1u)) >> 1);
    return uint2(ly, lx); /* x = col_block = ly >= y = row_block = lx */
}

inline void crt_const_vec4_epilogue_s14_quad(
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,
    device uint2 *C_out, int M, int row, int col4, int n4,
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only)
{
    int col0 = col4 << 2;
    if (upper_only && col0 + 3 < row) return;
    size_t ps4 = (size_t)M * (size_t)n4;
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u);
    float4 approx = float4(0.0f);
    #pragma unroll
    for (int t = 0; t < 14; ++t) {
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);
        p0 += res * kS14_W[t][0]; p1 += res * kS14_W[t][1]; p2 += res * kS14_W[t][2];
        p3 += res * kS14_W[t][3]; p4 += res * kS14_W[t][4]; p5 += res * kS14_W[t][5];
        p6 += res * kS14_W[t][6];
        approx = fma(float4(res), kS14_Q[t], approx);
    }
    int mu = mu_A[row];
    int4 nu4 = nu_B4[col4];
    uint2 r0 = crt_limb16_const_finish_ep_s14(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, approx.x, -(mu + nu4.x), ep);
    uint2 r1 = crt_limb16_const_finish_ep_s14(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, approx.y, -(mu + nu4.y), ep);
    uint2 r2 = crt_limb16_const_finish_ep_s14(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, approx.z, -(mu + nu4.z), ep);
    uint2 r3 = crt_limb16_const_finish_ep_s14(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, approx.w, -(mu + nu4.w), ep);
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;
    if (upper_only) store_epilogue_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, ep);
    else            store_epilogue_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, ep);
}

inline void crt_const_vec4_epilogue_s15_quad(
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,
    device uint2 *C_out, int M, int row, int col4, int n4,
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only)
{
    int col0 = col4 << 2;
    if (upper_only && col0 + 3 < row) return;
    size_t ps4 = (size_t)M * (size_t)n4;
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u);
    float4 approx = float4(0.0f);
    #pragma unroll
    for (int t = 0; t < 15; ++t) {
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);
        p0 += res * kS15_W[t][0]; p1 += res * kS15_W[t][1]; p2 += res * kS15_W[t][2]; p3 += res * kS15_W[t][3];
        p4 += res * kS15_W[t][4]; p5 += res * kS15_W[t][5]; p6 += res * kS15_W[t][6]; p7 += res * kS15_W[t][7];
        approx = fma(float4(res), kS15_Q[t], approx);
    }
    int mu = mu_A[row];
    int4 nu4 = nu_B4[col4];
    uint2 r0 = crt_limb16_const_finish_ep_s15(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, approx.x, -(mu + nu4.x), ep);
    uint2 r1 = crt_limb16_const_finish_ep_s15(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, approx.y, -(mu + nu4.y), ep);
    uint2 r2 = crt_limb16_const_finish_ep_s15(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, approx.z, -(mu + nu4.z), ep);
    uint2 r3 = crt_limb16_const_finish_ep_s15(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, approx.w, -(mu + nu4.w), ep);
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;
    if (upper_only) store_epilogue_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, ep);
    else            store_epilogue_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, ep);
}

inline void crt_const_vec4_epilogue_s16_quad(
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,
    device uint2 *C_out, int M, int row, int col4, int n4,
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only)
{
    int col0 = col4 << 2;
    if (upper_only && col0 + 3 < row) return;
    size_t ps4 = (size_t)M * (size_t)n4;
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u);
    float4 approx = float4(0.0f);
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);
        p0 += res * kS16_W[t][0]; p1 += res * kS16_W[t][1]; p2 += res * kS16_W[t][2]; p3 += res * kS16_W[t][3];
        p4 += res * kS16_W[t][4]; p5 += res * kS16_W[t][5]; p6 += res * kS16_W[t][6]; p7 += res * kS16_W[t][7];
        approx = fma(float4(res), kS16_Q[t], approx);
    }
    int mu = mu_A[row];
    int4 nu4 = nu_B4[col4];
    uint2 r0 = crt_limb16_const_finish_ep_s16(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, approx.x, -(mu + nu4.x), ep);
    uint2 r1 = crt_limb16_const_finish_ep_s16(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, approx.y, -(mu + nu4.y), ep);
    uint2 r2 = crt_limb16_const_finish_ep_s16(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, approx.z, -(mu + nu4.z), ep);
    uint2 r3 = crt_limb16_const_finish_ep_s16(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, approx.w, -(mu + nu4.w), ep);
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;
    if (upper_only) store_epilogue_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, ep);
    else            store_epilogue_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, ep);
}

inline void crt_const_vec4_epilogue_s17_quad(
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,
    device uint2 *C_out, int M, int row, int col4, int n4,
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only)
{
    int col0 = col4 << 2;
    if (upper_only && col0 + 3 < row) return;
    size_t ps4 = (size_t)M * (size_t)n4;
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u), p8 = uint4(0u);
    float4 approx = float4(0.0f);
    #pragma unroll
    for (int t = 0; t < 17; ++t) {
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);
        p0 += res * kS17_W[t][0]; p1 += res * kS17_W[t][1]; p2 += res * kS17_W[t][2]; p3 += res * kS17_W[t][3];
        p4 += res * kS17_W[t][4]; p5 += res * kS17_W[t][5]; p6 += res * kS17_W[t][6]; p7 += res * kS17_W[t][7];
        p8 += res * kS17_W[t][8];
        approx = fma(float4(res), kS17_Q[t], approx);
    }
    int mu = mu_A[row];
    int4 nu4 = nu_B4[col4];
    uint2 r0 = crt_limb16_const_finish_ep_s17(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, approx.x, -(mu + nu4.x), ep);
    uint2 r1 = crt_limb16_const_finish_ep_s17(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, approx.y, -(mu + nu4.y), ep);
    uint2 r2 = crt_limb16_const_finish_ep_s17(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, approx.z, -(mu + nu4.z), ep);
    uint2 r3 = crt_limb16_const_finish_ep_s17(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, approx.w, -(mu + nu4.w), ep);
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;
    if (upper_only) store_epilogue_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, ep);
    else            store_epilogue_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, ep);
}

inline void crt_const_vec4_epilogue_s18_quad(
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,
    device uint2 *C_out, int M, int row, int col4, int n4,
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only)
{
    int col0 = col4 << 2;
    if (upper_only && col0 + 3 < row) return;
    size_t ps4 = (size_t)M * (size_t)n4;
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u), p8 = uint4(0u);
    float4 approx = float4(0.0f);
    #pragma unroll
    for (int t = 0; t < 18; ++t) {
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);
        p0 += res * kS18_W[t][0]; p1 += res * kS18_W[t][1]; p2 += res * kS18_W[t][2]; p3 += res * kS18_W[t][3];
        p4 += res * kS18_W[t][4]; p5 += res * kS18_W[t][5]; p6 += res * kS18_W[t][6]; p7 += res * kS18_W[t][7];
        p8 += res * kS18_W[t][8];
        approx = fma(float4(res), kS18_Q[t], approx);
    }
    int mu = mu_A[row];
    int4 nu4 = nu_B4[col4];
    uint2 r0 = crt_limb16_const_finish_ep_s18(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, approx.x, -(mu + nu4.x), ep);
    uint2 r1 = crt_limb16_const_finish_ep_s18(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, approx.y, -(mu + nu4.y), ep);
    uint2 r2 = crt_limb16_const_finish_ep_s18(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, approx.z, -(mu + nu4.z), ep);
    uint2 r3 = crt_limb16_const_finish_ep_s18(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, approx.w, -(mu + nu4.w), ep);
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;
    if (upper_only) store_epilogue_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, ep);
    else            store_epilogue_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, ep);
}

#define OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(S)                                      \
kernel void crt_limb16_const_vec4_epilogue_s##S##_u2(                                    \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    int col4 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_epilogue_s##S##_quad(                                                 \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, false);                                                  \
}                                                                                        \
kernel void crt_limb16_const_vec4_epilogue_s##S##_guarded_u2(                            \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device const uint32_t *status_flag [[buffer(6)]],                                    \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    int col4 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_epilogue_s##S##_quad(                                                 \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, false);                                                  \
}                                                                                        \
kernel void crt_limb16_const_vec4_epilogue_upper_s##S##_u2(                              \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    uint2 tgid [[threadgroup_position_in_grid]],                                         \
    uint2 tid [[thread_position_in_threadgroup]])                                        \
{                                                                                        \
    uint2 blk = crt_upper_tri_block_xy(tgid.x);                                          \
    int row = (int)(blk.y * 128u + tgid.y * 4u + tid.y);                                 \
    int col4 = (int)(blk.x * 32u + tid.x);                                               \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_epilogue_s##S##_quad(                                                 \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, true);                                                   \
}                                                                                        \
kernel void crt_limb16_const_vec4_epilogue_upper_s##S##_guarded_u2(                      \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device const uint32_t *status_flag [[buffer(6)]],                                    \
    uint2 tgid [[threadgroup_position_in_grid]],                                         \
    uint2 tid [[thread_position_in_threadgroup]])                                        \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    uint2 blk = crt_upper_tri_block_xy(tgid.x);                                          \
    int row = (int)(blk.y * 128u + tgid.y * 4u + tid.y);                                 \
    int col4 = (int)(blk.x * 32u + tid.x);                                               \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_epilogue_s##S##_quad(                                                 \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, true);                                                   \
}

#define OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_4(S)                                           \
inline void crt_const_vec4_epilogue_s##S##_quad(                                         \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, int M, int row, int col4, int n4,                               \
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only)                              \
{                                                                                        \
    int col0 = col4 << 2;                                                                \
    if (upper_only && col0 + 3 < row) return;                                            \
    size_t ps4 = (size_t)M * (size_t)n4;                                                 \
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                               \
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);                \
    float4 approx = float4(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        approx = fma(float4(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int4 nu4 = nu_B4[col4];                                                              \
    uint2 r0 = crt_limb16_const_finish_ep_s##S(p0.x, p1.x, p2.x, p3.x, approx.x, -(mu + nu4.x), ep); \
    uint2 r1 = crt_limb16_const_finish_ep_s##S(p0.y, p1.y, p2.y, p3.y, approx.y, -(mu + nu4.y), ep); \
    uint2 r2 = crt_limb16_const_finish_ep_s##S(p0.z, p1.z, p2.z, p3.z, approx.z, -(mu + nu4.z), ep); \
    uint2 r3 = crt_limb16_const_finish_ep_s##S(p0.w, p1.w, p2.w, p3.w, approx.w, -(mu + nu4.w), ep); \
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;                \
    if (upper_only) store_epilogue_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, ep); \
    else            store_epilogue_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, ep);     \
}

#define OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_5(S)                                           \
inline void crt_const_vec4_epilogue_s##S##_quad(                                         \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, int M, int row, int col4, int n4,                               \
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only)                              \
{                                                                                        \
    int col0 = col4 << 2;                                                                \
    if (upper_only && col0 + 3 < row) return;                                            \
    size_t ps4 = (size_t)M * (size_t)n4;                                                 \
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                               \
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u), p4 = uint4(0u);\
    float4 approx = float4(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        p4 += res * kS##S##_W[t][4];                                                     \
        approx = fma(float4(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int4 nu4 = nu_B4[col4];                                                              \
    uint2 r0 = crt_limb16_const_finish_ep_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, approx.x, -(mu + nu4.x), ep); \
    uint2 r1 = crt_limb16_const_finish_ep_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, approx.y, -(mu + nu4.y), ep); \
    uint2 r2 = crt_limb16_const_finish_ep_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, approx.z, -(mu + nu4.z), ep); \
    uint2 r3 = crt_limb16_const_finish_ep_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, approx.w, -(mu + nu4.w), ep); \
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;                \
    if (upper_only) store_epilogue_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, ep); \
    else            store_epilogue_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, ep);     \
}

#define OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_6(S)                                           \
inline void crt_const_vec4_epilogue_s##S##_quad(                                         \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, int M, int row, int col4, int n4,                               \
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only)                              \
{                                                                                        \
    int col0 = col4 << 2;                                                                \
    if (upper_only && col0 + 3 < row) return;                                            \
    size_t ps4 = (size_t)M * (size_t)n4;                                                 \
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                               \
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u);                                \
    uint4 p3 = uint4(0u), p4 = uint4(0u), p5 = uint4(0u);                                \
    float4 approx = float4(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                        \
        approx = fma(float4(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int4 nu4 = nu_B4[col4];                                                              \
    uint2 r0 = crt_limb16_const_finish_ep_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, approx.x, -(mu + nu4.x), ep); \
    uint2 r1 = crt_limb16_const_finish_ep_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, approx.y, -(mu + nu4.y), ep); \
    uint2 r2 = crt_limb16_const_finish_ep_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, approx.z, -(mu + nu4.z), ep); \
    uint2 r3 = crt_limb16_const_finish_ep_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, approx.w, -(mu + nu4.w), ep); \
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;                \
    if (upper_only) store_epilogue_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, ep); \
    else            store_epilogue_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, ep);     \
}

OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_4(8)
OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_5(9)
OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_5(10)
OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_6(11)
OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_6(12)
#undef OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_4
#undef OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_5
#undef OZAKI_DEFINE_CONST_VEC4_EP_QUAD_S_6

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

inline bool u2_is_nonfinite(uint2 v) {
    return (v.y & 0x7FF00000u) == 0x7FF00000u;
}

inline uint2 apply_beta_unit_u2(uint2 p_val, uint2 c0, int beta_kind) {
    uint2 d_val = (beta_kind == 2) ? uint2(c0.x, c0.y ^ 0x80000000u) : c0;
    return soft_f64_add_u2(p_val, d_val);
}

inline bool store_epilogue_pow2_quad_rowmajor(
    device uint2 *C_out, size_t c_base,
    uint2 r0, uint2 r1, uint2 r2, uint2 r3,
    int beta_kind)
{
    if (beta_kind != 0) {
        r0 = apply_beta_unit_u2(r0, C_out[c_base + 0u], beta_kind);
        r1 = apply_beta_unit_u2(r1, C_out[c_base + 1u], beta_kind);
        r2 = apply_beta_unit_u2(r2, C_out[c_base + 2u], beta_kind);
        r3 = apply_beta_unit_u2(r3, C_out[c_base + 3u], beta_kind);
    }
    C_out[c_base + 0u] = r0;
    C_out[c_base + 1u] = r1;
    C_out[c_base + 2u] = r2;
    C_out[c_base + 3u] = r3;
    return u2_is_nonfinite(r0) || u2_is_nonfinite(r1) ||
           u2_is_nonfinite(r2) || u2_is_nonfinite(r3);
}

inline bool store_epilogue_pow2_quad_upper_rowmajor(
    device uint2 *C_out, size_t c_base, int row, int col0,
    uint2 r0, uint2 r1, uint2 r2, uint2 r3,
    int beta_kind)
{
    if (col0 >= row) {
        return store_epilogue_pow2_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, beta_kind);
    }
    bool nf = false;
    if (col0 + 1 >= row) {
        uint2 v = (beta_kind == 0) ? r1 : apply_beta_unit_u2(r1, C_out[c_base + 1u], beta_kind);
        C_out[c_base + 1u] = v;
        nf = nf || u2_is_nonfinite(v);
    }
    if (col0 + 2 >= row) {
        uint2 v = (beta_kind == 0) ? r2 : apply_beta_unit_u2(r2, C_out[c_base + 2u], beta_kind);
        C_out[c_base + 2u] = v;
        nf = nf || u2_is_nonfinite(v);
    }
    if (col0 + 3 >= row) {
        uint2 v = (beta_kind == 0) ? r3 : apply_beta_unit_u2(r3, C_out[c_base + 3u], beta_kind);
        C_out[c_base + 3u] = v;
        nf = nf || u2_is_nonfinite(v);
    }
    return nf;
}

inline uint2 crt_limb16_const_finish_pow2_s14(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6,
    float approx, int scale, int alpha_sign, int alpha_exp2)
{
    uint32_t m0, m1, m2, m3; int sign;
    crt_limb16_const_reduce_s14(p0, p1, p2, p3, p4, p5, p6, approx, m0, m1, m2, m3, sign);
    return u32x4_to_f64_rne_u2(sign ^ alpha_sign, m0, m1, m2, m3,
                               clamp_f64_scale((int64_t)scale + (int64_t)alpha_exp2));
}

inline uint2 crt_limb16_const_finish_pow2_s15(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7,
    float approx, int scale, int alpha_sign, int alpha_exp2)
{
    uint32_t m0, m1, m2, m3; int sign;
    crt_limb16_const_reduce_s15(p0, p1, p2, p3, p4, p5, p6, p7, approx, m0, m1, m2, m3, sign);
    return u32x4_to_f64_rne_u2(sign ^ alpha_sign, m0, m1, m2, m3,
                               clamp_f64_scale((int64_t)scale + (int64_t)alpha_exp2));
}

inline uint2 crt_limb16_const_finish_pow2_s16(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7,
    float approx, int scale, int alpha_sign, int alpha_exp2)
{
    uint32_t m0, m1, m2, m3; int sign;
    crt_limb16_const_reduce_s16(p0, p1, p2, p3, p4, p5, p6, p7, approx, m0, m1, m2, m3, sign);
    return u32x4_to_f64_rne_u2(sign ^ alpha_sign, m0, m1, m2, m3,
                               clamp_f64_scale((int64_t)scale + (int64_t)alpha_exp2));
}

inline uint2 crt_limb16_const_finish_pow2_s17(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, uint p8,
    float approx, int scale, int alpha_sign, int alpha_exp2)
{
    uint32_t m0, m1, m2, m3, m4; int sign;
    crt_limb16_const_reduce_s17(p0, p1, p2, p3, p4, p5, p6, p7, p8, approx, m0, m1, m2, m3, m4, sign);
    return u32x5_to_f64_rne_u2(sign ^ alpha_sign, m0, m1, m2, m3, m4,
                               clamp_f64_scale((int64_t)scale + (int64_t)alpha_exp2));
}

inline uint2 crt_limb16_const_finish_pow2_s18(
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5, uint p6, uint p7, uint p8,
    float approx, int scale, int alpha_sign, int alpha_exp2)
{
    uint32_t m0, m1, m2, m3, m4; int sign;
    crt_limb16_const_reduce_s18(p0, p1, p2, p3, p4, p5, p6, p7, p8, approx, m0, m1, m2, m3, m4, sign);
    return u32x5_to_f64_rne_u2(sign ^ alpha_sign, m0, m1, m2, m3, m4,
                               clamp_f64_scale((int64_t)scale + (int64_t)alpha_exp2));
}

inline void crt_const_vec4_ep_pow2_s14_quad(
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,
    device uint2 *C_out, int M, int row, int col4, int n4,
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only,
    device atomic_uint *out_nf)
{
    int col0 = col4 << 2;
    if (upper_only && col0 + 3 < row) return;
    size_t ps4 = (size_t)M * (size_t)n4;
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u);
    float4 approx = float4(0.0f);
    #pragma unroll
    for (int t = 0; t < 14; ++t) {
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);
        p0 += res * kS14_W[t][0]; p1 += res * kS14_W[t][1]; p2 += res * kS14_W[t][2];
        p3 += res * kS14_W[t][3]; p4 += res * kS14_W[t][4]; p5 += res * kS14_W[t][5];
        p6 += res * kS14_W[t][6];
        approx = fma(float4(res), kS14_Q[t], approx);
    }
    int mu = mu_A[row];
    int4 nu4 = nu_B4[col4];
    int asign = ep.alpha_sign;
    int aexp = ep.alpha_exp2;
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;
    const int bkind = ep.beta_kind;
    bool nf = false;
    if ((!upper_only || col0 >= row) && ep.pad0 == 1) {
        device uint4 *C_out4 = reinterpret_cast<device uint4 *>(C_out);
        size_t c_base4 = c_base >> 1;
        uint4 c01 = (bkind != 0) ? C_out4[c_base4] : uint4(0u);
        uint2 r0 = crt_limb16_const_finish_pow2_s14(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, approx.x, -(mu + nu4.x), asign, aexp);
        uint2 r1 = crt_limb16_const_finish_pow2_s14(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, approx.y, -(mu + nu4.y), asign, aexp);
        if (bkind != 0) {
            r0 = apply_beta_unit_u2(r0, c01.xy, bkind);
            r1 = apply_beta_unit_u2(r1, c01.zw, bkind);
        }
        C_out4[c_base4] = uint4(r0.x, r0.y, r1.x, r1.y);
        nf = u2_is_nonfinite(r0) || u2_is_nonfinite(r1);
        uint4 c23 = (bkind != 0) ? C_out4[c_base4 + 1u] : uint4(0u);
        uint2 r2 = crt_limb16_const_finish_pow2_s14(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, approx.z, -(mu + nu4.z), asign, aexp);
        uint2 r3 = crt_limb16_const_finish_pow2_s14(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, approx.w, -(mu + nu4.w), asign, aexp);
        if (bkind != 0) {
            r2 = apply_beta_unit_u2(r2, c23.xy, bkind);
            r3 = apply_beta_unit_u2(r3, c23.zw, bkind);
        }
        C_out4[c_base4 + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);
        nf = nf || u2_is_nonfinite(r2) || u2_is_nonfinite(r3);
    } else {
        uint2 r0 = crt_limb16_const_finish_pow2_s14(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, approx.x, -(mu + nu4.x), asign, aexp);
        uint2 r1 = crt_limb16_const_finish_pow2_s14(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, approx.y, -(mu + nu4.y), asign, aexp);
        uint2 r2 = crt_limb16_const_finish_pow2_s14(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, approx.z, -(mu + nu4.z), asign, aexp);
        uint2 r3 = crt_limb16_const_finish_pow2_s14(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, approx.w, -(mu + nu4.w), asign, aexp);
        nf = upper_only
            ? store_epilogue_pow2_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, bkind)
            : store_epilogue_pow2_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, bkind);
    }
    if (nf) atomic_store_explicit(out_nf, 1u, memory_order_relaxed);
}

inline void crt_const_vec4_ep_pow2_s15_quad(
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,
    device uint2 *C_out, int M, int row, int col4, int n4,
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only,
    device atomic_uint *out_nf)
{
    int col0 = col4 << 2;
    if (upper_only && col0 + 3 < row) return;
    size_t ps4 = (size_t)M * (size_t)n4;
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u);
    float4 approx = float4(0.0f);
    #pragma unroll
    for (int t = 0; t < 15; ++t) {
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);
        p0 += res * kS15_W[t][0]; p1 += res * kS15_W[t][1]; p2 += res * kS15_W[t][2]; p3 += res * kS15_W[t][3];
        p4 += res * kS15_W[t][4]; p5 += res * kS15_W[t][5]; p6 += res * kS15_W[t][6]; p7 += res * kS15_W[t][7];
        approx = fma(float4(res), kS15_Q[t], approx);
    }
    int mu = mu_A[row];
    int4 nu4 = nu_B4[col4];
    int asign = ep.alpha_sign;
    int aexp = ep.alpha_exp2;
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;
    const int bkind = ep.beta_kind;
    bool nf = false;
    if ((!upper_only || col0 >= row) && ep.pad0 == 1) {
        device uint4 *C_out4 = reinterpret_cast<device uint4 *>(C_out);
        size_t c_base4 = c_base >> 1;
        uint4 c01 = (bkind != 0) ? C_out4[c_base4] : uint4(0u);
        uint2 r0 = crt_limb16_const_finish_pow2_s15(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, approx.x, -(mu + nu4.x), asign, aexp);
        uint2 r1 = crt_limb16_const_finish_pow2_s15(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, approx.y, -(mu + nu4.y), asign, aexp);
        if (bkind != 0) {
            r0 = apply_beta_unit_u2(r0, c01.xy, bkind);
            r1 = apply_beta_unit_u2(r1, c01.zw, bkind);
        }
        C_out4[c_base4] = uint4(r0.x, r0.y, r1.x, r1.y);
        nf = u2_is_nonfinite(r0) || u2_is_nonfinite(r1);
        uint4 c23 = (bkind != 0) ? C_out4[c_base4 + 1u] : uint4(0u);
        uint2 r2 = crt_limb16_const_finish_pow2_s15(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, approx.z, -(mu + nu4.z), asign, aexp);
        uint2 r3 = crt_limb16_const_finish_pow2_s15(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, approx.w, -(mu + nu4.w), asign, aexp);
        if (bkind != 0) {
            r2 = apply_beta_unit_u2(r2, c23.xy, bkind);
            r3 = apply_beta_unit_u2(r3, c23.zw, bkind);
        }
        C_out4[c_base4 + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);
        nf = nf || u2_is_nonfinite(r2) || u2_is_nonfinite(r3);
    } else {
        uint2 r0 = crt_limb16_const_finish_pow2_s15(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, approx.x, -(mu + nu4.x), asign, aexp);
        uint2 r1 = crt_limb16_const_finish_pow2_s15(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, approx.y, -(mu + nu4.y), asign, aexp);
        uint2 r2 = crt_limb16_const_finish_pow2_s15(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, approx.z, -(mu + nu4.z), asign, aexp);
        uint2 r3 = crt_limb16_const_finish_pow2_s15(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, approx.w, -(mu + nu4.w), asign, aexp);
        nf = upper_only
            ? store_epilogue_pow2_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, bkind)
            : store_epilogue_pow2_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, bkind);
    }
    if (nf) atomic_store_explicit(out_nf, 1u, memory_order_relaxed);
}

inline void crt_const_vec4_ep_pow2_s16_quad(
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,
    device uint2 *C_out, int M, int row, int col4, int n4,
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only,
    device atomic_uint *out_nf)
{
    int col0 = col4 << 2;
    if (upper_only && col0 + 3 < row) return;
    size_t ps4 = (size_t)M * (size_t)n4;
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u);
    float4 approx = float4(0.0f);
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);
        p0 += res * kS16_W[t][0]; p1 += res * kS16_W[t][1]; p2 += res * kS16_W[t][2]; p3 += res * kS16_W[t][3];
        p4 += res * kS16_W[t][4]; p5 += res * kS16_W[t][5]; p6 += res * kS16_W[t][6]; p7 += res * kS16_W[t][7];
        approx = fma(float4(res), kS16_Q[t], approx);
    }
    int mu = mu_A[row];
    int4 nu4 = nu_B4[col4];
    int asign = ep.alpha_sign;
    int aexp = ep.alpha_exp2;
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;
    const int bkind = ep.beta_kind;
    bool nf = false;
    if ((!upper_only || col0 >= row) && ep.pad0 == 1) {
        device uint4 *C_out4 = reinterpret_cast<device uint4 *>(C_out);
        size_t c_base4 = c_base >> 1;
        uint4 c01 = (bkind != 0) ? C_out4[c_base4] : uint4(0u);
        uint2 r0 = crt_limb16_const_finish_pow2_s16(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, approx.x, -(mu + nu4.x), asign, aexp);
        uint2 r1 = crt_limb16_const_finish_pow2_s16(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, approx.y, -(mu + nu4.y), asign, aexp);
        if (bkind != 0) {
            r0 = apply_beta_unit_u2(r0, c01.xy, bkind);
            r1 = apply_beta_unit_u2(r1, c01.zw, bkind);
        }
        C_out4[c_base4] = uint4(r0.x, r0.y, r1.x, r1.y);
        nf = u2_is_nonfinite(r0) || u2_is_nonfinite(r1);
        uint4 c23 = (bkind != 0) ? C_out4[c_base4 + 1u] : uint4(0u);
        uint2 r2 = crt_limb16_const_finish_pow2_s16(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, approx.z, -(mu + nu4.z), asign, aexp);
        uint2 r3 = crt_limb16_const_finish_pow2_s16(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, approx.w, -(mu + nu4.w), asign, aexp);
        if (bkind != 0) {
            r2 = apply_beta_unit_u2(r2, c23.xy, bkind);
            r3 = apply_beta_unit_u2(r3, c23.zw, bkind);
        }
        C_out4[c_base4 + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);
        nf = nf || u2_is_nonfinite(r2) || u2_is_nonfinite(r3);
    } else {
        uint2 r0 = crt_limb16_const_finish_pow2_s16(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, approx.x, -(mu + nu4.x), asign, aexp);
        uint2 r1 = crt_limb16_const_finish_pow2_s16(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, approx.y, -(mu + nu4.y), asign, aexp);
        uint2 r2 = crt_limb16_const_finish_pow2_s16(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, approx.z, -(mu + nu4.z), asign, aexp);
        uint2 r3 = crt_limb16_const_finish_pow2_s16(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, approx.w, -(mu + nu4.w), asign, aexp);
        nf = upper_only
            ? store_epilogue_pow2_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, bkind)
            : store_epilogue_pow2_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, bkind);
    }
    if (nf) atomic_store_explicit(out_nf, 1u, memory_order_relaxed);
}

inline void crt_const_vec4_ep_pow2_s17_quad(
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,
    device uint2 *C_out, int M, int row, int col4, int n4,
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only,
    device atomic_uint *out_nf)
{
    int col0 = col4 << 2;
    if (upper_only && col0 + 3 < row) return;
    size_t ps4 = (size_t)M * (size_t)n4;
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u), p8 = uint4(0u);
    float4 approx = float4(0.0f);
    #pragma unroll
    for (int t = 0; t < 17; ++t) {
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);
        p0 += res * kS17_W[t][0]; p1 += res * kS17_W[t][1]; p2 += res * kS17_W[t][2]; p3 += res * kS17_W[t][3];
        p4 += res * kS17_W[t][4]; p5 += res * kS17_W[t][5]; p6 += res * kS17_W[t][6]; p7 += res * kS17_W[t][7];
        p8 += res * kS17_W[t][8];
        approx = fma(float4(res), kS17_Q[t], approx);
    }
    int mu = mu_A[row];
    int4 nu4 = nu_B4[col4];
    int asign = ep.alpha_sign;
    int aexp = ep.alpha_exp2;
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;
    const int bkind = ep.beta_kind;
    bool nf = false;
    if ((!upper_only || col0 >= row) && ep.pad0 == 1) {
        device uint4 *C_out4 = reinterpret_cast<device uint4 *>(C_out);
        size_t c_base4 = c_base >> 1;
        uint4 c01 = (bkind != 0) ? C_out4[c_base4] : uint4(0u);
        uint2 r0 = crt_limb16_const_finish_pow2_s17(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, approx.x, -(mu + nu4.x), asign, aexp);
        uint2 r1 = crt_limb16_const_finish_pow2_s17(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, approx.y, -(mu + nu4.y), asign, aexp);
        if (bkind != 0) {
            r0 = apply_beta_unit_u2(r0, c01.xy, bkind);
            r1 = apply_beta_unit_u2(r1, c01.zw, bkind);
        }
        C_out4[c_base4] = uint4(r0.x, r0.y, r1.x, r1.y);
        nf = u2_is_nonfinite(r0) || u2_is_nonfinite(r1);
        uint4 c23 = (bkind != 0) ? C_out4[c_base4 + 1u] : uint4(0u);
        uint2 r2 = crt_limb16_const_finish_pow2_s17(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, approx.z, -(mu + nu4.z), asign, aexp);
        uint2 r3 = crt_limb16_const_finish_pow2_s17(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, approx.w, -(mu + nu4.w), asign, aexp);
        if (bkind != 0) {
            r2 = apply_beta_unit_u2(r2, c23.xy, bkind);
            r3 = apply_beta_unit_u2(r3, c23.zw, bkind);
        }
        C_out4[c_base4 + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);
        nf = nf || u2_is_nonfinite(r2) || u2_is_nonfinite(r3);
    } else {
        uint2 r0 = crt_limb16_const_finish_pow2_s17(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, approx.x, -(mu + nu4.x), asign, aexp);
        uint2 r1 = crt_limb16_const_finish_pow2_s17(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, approx.y, -(mu + nu4.y), asign, aexp);
        uint2 r2 = crt_limb16_const_finish_pow2_s17(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, approx.z, -(mu + nu4.z), asign, aexp);
        uint2 r3 = crt_limb16_const_finish_pow2_s17(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, approx.w, -(mu + nu4.w), asign, aexp);
        nf = upper_only
            ? store_epilogue_pow2_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, bkind)
            : store_epilogue_pow2_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, bkind);
    }
    if (nf) atomic_store_explicit(out_nf, 1u, memory_order_relaxed);
}

inline void crt_const_vec4_ep_pow2_s18_quad(
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,
    device uint2 *C_out, int M, int row, int col4, int n4,
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only,
    device atomic_uint *out_nf)
{
    int col0 = col4 << 2;
    if (upper_only && col0 + 3 < row) return;
    size_t ps4 = (size_t)M * (size_t)n4;
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);
    uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u), p8 = uint4(0u);
    float4 approx = float4(0.0f);
    #pragma unroll
    for (int t = 0; t < 18; ++t) {
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);
        p0 += res * kS18_W[t][0]; p1 += res * kS18_W[t][1]; p2 += res * kS18_W[t][2]; p3 += res * kS18_W[t][3];
        p4 += res * kS18_W[t][4]; p5 += res * kS18_W[t][5]; p6 += res * kS18_W[t][6]; p7 += res * kS18_W[t][7];
        p8 += res * kS18_W[t][8];
        approx = fma(float4(res), kS18_Q[t], approx);
    }
    int mu = mu_A[row];
    int4 nu4 = nu_B4[col4];
    int asign = ep.alpha_sign;
    int aexp = ep.alpha_exp2;
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;
    const int bkind = ep.beta_kind;
    bool nf = false;
    if ((!upper_only || col0 >= row) && ep.pad0 == 1) {
        device uint4 *C_out4 = reinterpret_cast<device uint4 *>(C_out);
        size_t c_base4 = c_base >> 1;
        uint4 c01 = (bkind != 0) ? C_out4[c_base4] : uint4(0u);
        uint2 r0 = crt_limb16_const_finish_pow2_s18(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, approx.x, -(mu + nu4.x), asign, aexp);
        uint2 r1 = crt_limb16_const_finish_pow2_s18(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, approx.y, -(mu + nu4.y), asign, aexp);
        if (bkind != 0) {
            r0 = apply_beta_unit_u2(r0, c01.xy, bkind);
            r1 = apply_beta_unit_u2(r1, c01.zw, bkind);
        }
        C_out4[c_base4] = uint4(r0.x, r0.y, r1.x, r1.y);
        nf = u2_is_nonfinite(r0) || u2_is_nonfinite(r1);
        uint4 c23 = (bkind != 0) ? C_out4[c_base4 + 1u] : uint4(0u);
        uint2 r2 = crt_limb16_const_finish_pow2_s18(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, approx.z, -(mu + nu4.z), asign, aexp);
        uint2 r3 = crt_limb16_const_finish_pow2_s18(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, approx.w, -(mu + nu4.w), asign, aexp);
        if (bkind != 0) {
            r2 = apply_beta_unit_u2(r2, c23.xy, bkind);
            r3 = apply_beta_unit_u2(r3, c23.zw, bkind);
        }
        C_out4[c_base4 + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);
        nf = nf || u2_is_nonfinite(r2) || u2_is_nonfinite(r3);
    } else {
        uint2 r0 = crt_limb16_const_finish_pow2_s18(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, approx.x, -(mu + nu4.x), asign, aexp);
        uint2 r1 = crt_limb16_const_finish_pow2_s18(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, approx.y, -(mu + nu4.y), asign, aexp);
        uint2 r2 = crt_limb16_const_finish_pow2_s18(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, approx.z, -(mu + nu4.z), asign, aexp);
        uint2 r3 = crt_limb16_const_finish_pow2_s18(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, approx.w, -(mu + nu4.w), asign, aexp);
        nf = upper_only
            ? store_epilogue_pow2_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, bkind)
            : store_epilogue_pow2_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, bkind);
    }
    if (nf) atomic_store_explicit(out_nf, 1u, memory_order_relaxed);
}

#define OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(S)                                       \
kernel void crt_limb16_const_vec4_ep_pow2_s##S##_u2(                                     \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device atomic_uint *out_nf [[buffer(6)]],                                            \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    int col4 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_ep_pow2_s##S##_quad(                                                  \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, false, out_nf);                                          \
}                                                                                        \
kernel void crt_limb16_const_vec4_ep_pow2_s##S##_guarded_u2(                             \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device const uint32_t *status_flag [[buffer(6)]],                                    \
    device atomic_uint *out_nf [[buffer(7)]],                                            \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    int col4 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_ep_pow2_s##S##_quad(                                                  \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, false, out_nf);                                          \
}                                                                                        \
kernel void crt_limb16_const_vec4_ep_pow2_upper_s##S##_u2(                               \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device atomic_uint *out_nf [[buffer(6)]],                                            \
    uint2 tgid [[threadgroup_position_in_grid]],                                         \
    uint2 tid [[thread_position_in_threadgroup]])                                        \
{                                                                                        \
    uint2 blk = crt_upper_tri_block_xy(tgid.x);                                          \
    int row = (int)(blk.y * 128u + tgid.y * 4u + tid.y);                                 \
    int col4 = (int)(blk.x * 32u + tid.x);                                               \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_ep_pow2_s##S##_quad(                                                  \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, true, out_nf);                                           \
}                                                                                        \
kernel void crt_limb16_const_vec4_ep_pow2_upper_s##S##_guarded_u2(                       \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device const uint32_t *status_flag [[buffer(6)]],                                    \
    device atomic_uint *out_nf [[buffer(7)]],                                            \
    uint2 tgid [[threadgroup_position_in_grid]],                                         \
    uint2 tid [[thread_position_in_threadgroup]])                                        \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    uint2 blk = crt_upper_tri_block_xy(tgid.x);                                          \
    int row = (int)(blk.y * 128u + tgid.y * 4u + tid.y);                                 \
    int col4 = (int)(blk.x * 32u + tid.x);                                               \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_ep_pow2_s##S##_quad(                                                  \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, true, out_nf);                                           \
}

#define OZAKI_DEFINE_CONST_POW2_QUAD_S_4(S)                                              \
inline uint2 crt_limb16_const_finish_pow2_s##S(                                          \
    uint p0, uint p1, uint p2, uint p3,                                                  \
    float approx, int scale, int alpha_sign, int alpha_exp2)                             \
{                                                                                        \
    uint32_t m0, m1; int sign;                                                           \
    crt_limb16_const_reduce_s##S(p0, p1, p2, p3, approx, m0, m1, sign);                  \
    return u32x4_to_f64_rne_u2(sign ^ alpha_sign, m0, m1, 0u, 0u,                        \
                               clamp_f64_scale((int64_t)scale + (int64_t)alpha_exp2));   \
}                                                                                        \
inline void crt_const_vec4_ep_pow2_s##S##_quad(                                          \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, int M, int row, int col4, int n4,                               \
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only,                              \
    device atomic_uint *out_nf)                                                          \
{                                                                                        \
    int col0 = col4 << 2;                                                                \
    if (upper_only && col0 + 3 < row) return;                                            \
    size_t ps4 = (size_t)M * (size_t)n4;                                                 \
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                               \
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);                \
    float4 approx = float4(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        approx = fma(float4(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int4 nu4 = nu_B4[col4];                                                              \
    int asign = ep.alpha_sign;                                                           \
    int aexp = ep.alpha_exp2;                                                            \
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;                \
    const int bkind = ep.beta_kind;                                                      \
    bool nf = false;                                                                     \
    if ((!upper_only || col0 >= row) && ep.pad0 == 1) {                                  \
        device uint4 *C_out4 = reinterpret_cast<device uint4 *>(C_out);                  \
        size_t c_base4 = c_base >> 1;                                                    \
        uint4 c01 = (bkind != 0) ? C_out4[c_base4] : uint4(0u);                          \
        uint2 r0 = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, approx.x, -(mu + nu4.x), asign, aexp); \
        uint2 r1 = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, approx.y, -(mu + nu4.y), asign, aexp); \
        if (bkind != 0) {                                                                \
            r0 = apply_beta_unit_u2(r0, c01.xy, bkind);                                  \
            r1 = apply_beta_unit_u2(r1, c01.zw, bkind);                                  \
        }                                                                                \
        C_out4[c_base4] = uint4(r0.x, r0.y, r1.x, r1.y);                                 \
        nf = u2_is_nonfinite(r0) || u2_is_nonfinite(r1);                                 \
        uint4 c23 = (bkind != 0) ? C_out4[c_base4 + 1u] : uint4(0u);                     \
        uint2 r2 = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, approx.z, -(mu + nu4.z), asign, aexp); \
        uint2 r3 = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, approx.w, -(mu + nu4.w), asign, aexp); \
        if (bkind != 0) {                                                                \
            r2 = apply_beta_unit_u2(r2, c23.xy, bkind);                                  \
            r3 = apply_beta_unit_u2(r3, c23.zw, bkind);                                  \
        }                                                                                \
        C_out4[c_base4 + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);                            \
        nf = nf || u2_is_nonfinite(r2) || u2_is_nonfinite(r3);                           \
    } else {                                                                             \
        uint2 r0 = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, approx.x, -(mu + nu4.x), asign, aexp); \
        uint2 r1 = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, approx.y, -(mu + nu4.y), asign, aexp); \
        uint2 r2 = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, approx.z, -(mu + nu4.z), asign, aexp); \
        uint2 r3 = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, approx.w, -(mu + nu4.w), asign, aexp); \
        nf = upper_only                                                                  \
            ? store_epilogue_pow2_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, bkind) \
            : store_epilogue_pow2_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, bkind);   \
    }                                                                                    \
    if (nf) atomic_store_explicit(out_nf, 1u, memory_order_relaxed);                     \
}

#define OZAKI_DEFINE_CONST_POW2_QUAD_S_5(S)                                              \
inline uint2 crt_limb16_const_finish_pow2_s##S(                                          \
    uint p0, uint p1, uint p2, uint p3, uint p4,                                         \
    float approx, int scale, int alpha_sign, int alpha_exp2)                             \
{                                                                                        \
    uint32_t m0, m1, m2; int sign;                                                       \
    crt_limb16_const_reduce_s##S(p0, p1, p2, p3, p4, approx, m0, m1, m2, sign);          \
    return u32x4_to_f64_rne_u2(sign ^ alpha_sign, m0, m1, m2, 0u,                        \
                               clamp_f64_scale((int64_t)scale + (int64_t)alpha_exp2));   \
}                                                                                        \
inline void crt_const_vec4_ep_pow2_s##S##_quad(                                          \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, int M, int row, int col4, int n4,                               \
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only,                              \
    device atomic_uint *out_nf)                                                          \
{                                                                                        \
    int col0 = col4 << 2;                                                                \
    if (upper_only && col0 + 3 < row) return;                                            \
    size_t ps4 = (size_t)M * (size_t)n4;                                                 \
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                               \
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u), p4 = uint4(0u);\
    float4 approx = float4(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        p4 += res * kS##S##_W[t][4];                                                     \
        approx = fma(float4(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int4 nu4 = nu_B4[col4];                                                              \
    int asign = ep.alpha_sign;                                                           \
    int aexp = ep.alpha_exp2;                                                            \
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;                \
    const int bkind = ep.beta_kind;                                                      \
    bool nf = false;                                                                     \
    if ((!upper_only || col0 >= row) && ep.pad0 == 1) {                                  \
        device uint4 *C_out4 = reinterpret_cast<device uint4 *>(C_out);                  \
        size_t c_base4 = c_base >> 1;                                                    \
        uint4 c01 = (bkind != 0) ? C_out4[c_base4] : uint4(0u);                          \
        uint2 r0 = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, approx.x, -(mu + nu4.x), asign, aexp); \
        uint2 r1 = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, approx.y, -(mu + nu4.y), asign, aexp); \
        if (bkind != 0) {                                                                \
            r0 = apply_beta_unit_u2(r0, c01.xy, bkind);                                  \
            r1 = apply_beta_unit_u2(r1, c01.zw, bkind);                                  \
        }                                                                                \
        C_out4[c_base4] = uint4(r0.x, r0.y, r1.x, r1.y);                                 \
        nf = u2_is_nonfinite(r0) || u2_is_nonfinite(r1);                                 \
        uint4 c23 = (bkind != 0) ? C_out4[c_base4 + 1u] : uint4(0u);                     \
        uint2 r2 = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, approx.z, -(mu + nu4.z), asign, aexp); \
        uint2 r3 = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, approx.w, -(mu + nu4.w), asign, aexp); \
        if (bkind != 0) {                                                                \
            r2 = apply_beta_unit_u2(r2, c23.xy, bkind);                                  \
            r3 = apply_beta_unit_u2(r3, c23.zw, bkind);                                  \
        }                                                                                \
        C_out4[c_base4 + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);                            \
        nf = nf || u2_is_nonfinite(r2) || u2_is_nonfinite(r3);                           \
    } else {                                                                             \
        uint2 r0 = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, approx.x, -(mu + nu4.x), asign, aexp); \
        uint2 r1 = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, approx.y, -(mu + nu4.y), asign, aexp); \
        uint2 r2 = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, approx.z, -(mu + nu4.z), asign, aexp); \
        uint2 r3 = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, approx.w, -(mu + nu4.w), asign, aexp); \
        nf = upper_only                                                                  \
            ? store_epilogue_pow2_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, bkind) \
            : store_epilogue_pow2_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, bkind);   \
    }                                                                                    \
    if (nf) atomic_store_explicit(out_nf, 1u, memory_order_relaxed);                     \
}

#define OZAKI_DEFINE_CONST_POW2_QUAD_S_6(S)                                              \
inline uint2 crt_limb16_const_finish_pow2_s##S(                                          \
    uint p0, uint p1, uint p2, uint p3, uint p4, uint p5,                                \
    float approx, int scale, int alpha_sign, int alpha_exp2)                             \
{                                                                                        \
    uint32_t m0, m1, m2; int sign;                                                       \
    crt_limb16_const_reduce_s##S(p0, p1, p2, p3, p4, p5, approx, m0, m1, m2, sign);      \
    return u32x4_to_f64_rne_u2(sign ^ alpha_sign, m0, m1, m2, 0u,                        \
                               clamp_f64_scale((int64_t)scale + (int64_t)alpha_exp2));   \
}                                                                                        \
inline void crt_const_vec4_ep_pow2_s##S##_quad(                                          \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, int M, int row, int col4, int n4,                               \
    constant ozaki_mtl_crt_epilogue_t &ep, bool upper_only,                              \
    device atomic_uint *out_nf)                                                          \
{                                                                                        \
    int col0 = col4 << 2;                                                                \
    if (upper_only && col0 + 3 < row) return;                                            \
    size_t ps4 = (size_t)M * (size_t)n4;                                                 \
    size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                               \
    uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u);                                \
    uint4 p3 = uint4(0u), p4 = uint4(0u), p5 = uint4(0u);                                \
    float4 approx = float4(0.0f);                                                        \
    _Pragma("unroll")                                                                    \
    for (int t = 0; t < S; ++t) {                                                        \
        uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                               \
        p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                        \
        p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                        \
        p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                        \
        approx = fma(float4(res), kS##S##_Q[t], approx);                                 \
    }                                                                                    \
    int mu = mu_A[row];                                                                  \
    int4 nu4 = nu_B4[col4];                                                              \
    int asign = ep.alpha_sign;                                                           \
    int aexp = ep.alpha_exp2;                                                            \
    size_t c_base = (size_t)row * (size_t)ep.c_row_stride + (size_t)col0;                \
    const int bkind = ep.beta_kind;                                                      \
    bool nf = false;                                                                     \
    if ((!upper_only || col0 >= row) && ep.pad0 == 1) {                                  \
        device uint4 *C_out4 = reinterpret_cast<device uint4 *>(C_out);                  \
        size_t c_base4 = c_base >> 1;                                                    \
        uint4 c01 = (bkind != 0) ? C_out4[c_base4] : uint4(0u);                          \
        uint2 r0 = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, approx.x, -(mu + nu4.x), asign, aexp); \
        uint2 r1 = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, approx.y, -(mu + nu4.y), asign, aexp); \
        if (bkind != 0) {                                                                \
            r0 = apply_beta_unit_u2(r0, c01.xy, bkind);                                  \
            r1 = apply_beta_unit_u2(r1, c01.zw, bkind);                                  \
        }                                                                                \
        C_out4[c_base4] = uint4(r0.x, r0.y, r1.x, r1.y);                                 \
        nf = u2_is_nonfinite(r0) || u2_is_nonfinite(r1);                                 \
        uint4 c23 = (bkind != 0) ? C_out4[c_base4 + 1u] : uint4(0u);                     \
        uint2 r2 = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, approx.z, -(mu + nu4.z), asign, aexp); \
        uint2 r3 = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, approx.w, -(mu + nu4.w), asign, aexp); \
        if (bkind != 0) {                                                                \
            r2 = apply_beta_unit_u2(r2, c23.xy, bkind);                                  \
            r3 = apply_beta_unit_u2(r3, c23.zw, bkind);                                  \
        }                                                                                \
        C_out4[c_base4 + 1u] = uint4(r2.x, r2.y, r3.x, r3.y);                            \
        nf = nf || u2_is_nonfinite(r2) || u2_is_nonfinite(r3);                           \
    } else {                                                                             \
        uint2 r0 = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, approx.x, -(mu + nu4.x), asign, aexp); \
        uint2 r1 = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, approx.y, -(mu + nu4.y), asign, aexp); \
        uint2 r2 = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, approx.z, -(mu + nu4.z), asign, aexp); \
        uint2 r3 = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, approx.w, -(mu + nu4.w), asign, aexp); \
        nf = upper_only                                                                  \
            ? store_epilogue_pow2_quad_upper_rowmajor(C_out, c_base, row, col0, r0, r1, r2, r3, bkind) \
            : store_epilogue_pow2_quad_rowmajor(C_out, c_base, r0, r1, r2, r3, bkind);   \
    }                                                                                    \
    if (nf) atomic_store_explicit(out_nf, 1u, memory_order_relaxed);                     \
}

OZAKI_DEFINE_CONST_POW2_QUAD_S_4(8)
OZAKI_DEFINE_CONST_POW2_QUAD_S_5(9)
OZAKI_DEFINE_CONST_POW2_QUAD_S_5(10)
OZAKI_DEFINE_CONST_POW2_QUAD_S_6(11)
OZAKI_DEFINE_CONST_POW2_QUAD_S_6(12)
#undef OZAKI_DEFINE_CONST_POW2_QUAD_S_4
#undef OZAKI_DEFINE_CONST_POW2_QUAD_S_5
#undef OZAKI_DEFINE_CONST_POW2_QUAD_S_6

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
 * Wave 3b: Coalesced ColMajor Compile-Time Pow2 Epilogue CRT (s = 14..18)
 * ============================================================================
 * Serves unswapped tall-skinny ColMajor solver updates (e.g. update_strip / RP,
 * M=15360, N=1024, c_row_stride == 1, c_col_stride >= M, alpha=+-2^k, beta in {0,+-1}).
 * Phase 1: (4, 32, 1) threads read coalesced uchar4 from C_rem, run zero-spill
 *          compile-time pow2 CRT, store 32x16 tile into bank-free sh[16][33].
 * Phase 2: re-indexed as 32 consecutive rows per SIMDgroup (256B coalesced C_out
 *          read + apply_beta_unit_u2 + 256B coalesced C_out write + out_nf check). */

inline void crt_const_colmajor_ep_pow2_phase2(
    threadgroup const uint2 sh[16][33],
    device uint2 *C_out,
    int M, int N, uint row_blk, uint col_blk,
    constant ozaki_mtl_crt_epilogue_t &ep,
    device atomic_uint *out_nf,
    uint lid)
{
    uint lr = lid & 31u;
    uint row_out = row_blk + lr;
    if (row_out >= (uint)M) return;
    uint sg_id = lid >> 5;
    const int bkind = ep.beta_kind;
    bool nf = false;
    #pragma unroll
    for (uint dc = 0u; dc < 4u; ++dc) {
        uint lc = (sg_id << 2) + dc;
        uint col_out = col_blk + lc;
        if (col_out < (uint)N) {
            uint2 r = sh[lc][lr];
            size_t c_idx = (size_t)col_out * (size_t)ep.c_col_stride + (size_t)row_out;
            if (bkind != 0) {
                r = apply_beta_unit_u2(r, C_out[c_idx], bkind);
            }
            C_out[c_idx] = r;
            nf = nf || u2_is_nonfinite(r);
        }
    }
    if (nf) atomic_store_explicit(out_nf, 1u, memory_order_relaxed);
}

#define OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_7(S)                                       \
inline void crt_const_colmajor_ep_pow2_s##S##_tile(                                      \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, constant ozaki_mtl_crt_params_t &p,                             \
    constant ozaki_mtl_crt_epilogue_t &ep, device atomic_uint *out_nf,                   \
    threadgroup uint2 sh[16][33], uint2 tgid, uint2 tid)                                 \
{                                                                                        \
    uint col_blk = tgid.x * 16u;                                                         \
    uint row_blk = tgid.y * 32u;                                                         \
    int row = (int)(row_blk + tid.y);                                                    \
    int col4 = (int)((col_blk >> 2) + tid.x);                                            \
    int n4 = p.N >> 2;                                                                   \
    if (row < p.M && col4 < n4) {                                                        \
        size_t ps4 = (size_t)p.M * (size_t)n4;                                           \
        size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                           \
        uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);            \
        uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u);                            \
        float4 approx = float4(0.0f);                                                    \
        _Pragma("unroll")                                                                \
        for (int t = 0; t < S; ++t) {                                                    \
            uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                           \
            p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                    \
            p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                    \
            p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                    \
            p6 += res * kS##S##_W[t][6];                                                 \
            approx = fma(float4(res), kS##S##_Q[t], approx);                             \
        }                                                                                \
        int mu = mu_A[row];                                                              \
        int4 nu4 = nu_B4[col4];                                                          \
        int asign = ep.alpha_sign;                                                       \
        int aexp = ep.alpha_exp2;                                                        \
        uint lc = tid.x << 2;                                                            \
        uint lr = tid.y;                                                                 \
        sh[lc + 0u][lr] = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, approx.x, -(mu + nu4.x), asign, aexp); \
        sh[lc + 1u][lr] = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, approx.y, -(mu + nu4.y), asign, aexp); \
        sh[lc + 2u][lr] = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, approx.z, -(mu + nu4.z), asign, aexp); \
        sh[lc + 3u][lr] = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, approx.w, -(mu + nu4.w), asign, aexp); \
    }                                                                                    \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
    crt_const_colmajor_ep_pow2_phase2(sh, C_out, p.M, p.N, row_blk, col_blk, ep, out_nf, tid.y * 4u + tid.x); \
}

#define OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_8(S)                                       \
inline void crt_const_colmajor_ep_pow2_s##S##_tile(                                      \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, constant ozaki_mtl_crt_params_t &p,                             \
    constant ozaki_mtl_crt_epilogue_t &ep, device atomic_uint *out_nf,                   \
    threadgroup uint2 sh[16][33], uint2 tgid, uint2 tid)                                 \
{                                                                                        \
    uint col_blk = tgid.x * 16u;                                                         \
    uint row_blk = tgid.y * 32u;                                                         \
    int row = (int)(row_blk + tid.y);                                                    \
    int col4 = (int)((col_blk >> 2) + tid.x);                                            \
    int n4 = p.N >> 2;                                                                   \
    if (row < p.M && col4 < n4) {                                                        \
        size_t ps4 = (size_t)p.M * (size_t)n4;                                           \
        size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                           \
        uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);            \
        uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u);            \
        float4 approx = float4(0.0f);                                                    \
        _Pragma("unroll")                                                                \
        for (int t = 0; t < S; ++t) {                                                    \
            uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                           \
            p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                    \
            p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                    \
            p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                    \
            p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7];                    \
            approx = fma(float4(res), kS##S##_Q[t], approx);                             \
        }                                                                                \
        int mu = mu_A[row];                                                              \
        int4 nu4 = nu_B4[col4];                                                          \
        int asign = ep.alpha_sign;                                                       \
        int aexp = ep.alpha_exp2;                                                        \
        uint lc = tid.x << 2;                                                            \
        uint lr = tid.y;                                                                 \
        sh[lc + 0u][lr] = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, approx.x, -(mu + nu4.x), asign, aexp); \
        sh[lc + 1u][lr] = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, approx.y, -(mu + nu4.y), asign, aexp); \
        sh[lc + 2u][lr] = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, approx.z, -(mu + nu4.z), asign, aexp); \
        sh[lc + 3u][lr] = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, approx.w, -(mu + nu4.w), asign, aexp); \
    }                                                                                    \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
    crt_const_colmajor_ep_pow2_phase2(sh, C_out, p.M, p.N, row_blk, col_blk, ep, out_nf, tid.y * 4u + tid.x); \
}

#define OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_9(S)                                       \
inline void crt_const_colmajor_ep_pow2_s##S##_tile(                                      \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, constant ozaki_mtl_crt_params_t &p,                             \
    constant ozaki_mtl_crt_epilogue_t &ep, device atomic_uint *out_nf,                   \
    threadgroup uint2 sh[16][33], uint2 tgid, uint2 tid)                                 \
{                                                                                        \
    uint col_blk = tgid.x * 16u;                                                         \
    uint row_blk = tgid.y * 32u;                                                         \
    int row = (int)(row_blk + tid.y);                                                    \
    int col4 = (int)((col_blk >> 2) + tid.x);                                            \
    int n4 = p.N >> 2;                                                                   \
    if (row < p.M && col4 < n4) {                                                        \
        size_t ps4 = (size_t)p.M * (size_t)n4;                                           \
        size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                           \
        uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);            \
        uint4 p4 = uint4(0u), p5 = uint4(0u), p6 = uint4(0u), p7 = uint4(0u), p8 = uint4(0u); \
        float4 approx = float4(0.0f);                                                    \
        _Pragma("unroll")                                                                \
        for (int t = 0; t < S; ++t) {                                                    \
            uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                           \
            p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                    \
            p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                    \
            p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                    \
            p6 += res * kS##S##_W[t][6]; p7 += res * kS##S##_W[t][7];                    \
            p8 += res * kS##S##_W[t][8];                                                 \
            approx = fma(float4(res), kS##S##_Q[t], approx);                             \
        }                                                                                \
        int mu = mu_A[row];                                                              \
        int4 nu4 = nu_B4[col4];                                                          \
        int asign = ep.alpha_sign;                                                       \
        int aexp = ep.alpha_exp2;                                                        \
        uint lc = tid.x << 2;                                                            \
        uint lr = tid.y;                                                                 \
        sh[lc + 0u][lr] = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, p6.x, p7.x, p8.x, approx.x, -(mu + nu4.x), asign, aexp); \
        sh[lc + 1u][lr] = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, p6.y, p7.y, p8.y, approx.y, -(mu + nu4.y), asign, aexp); \
        sh[lc + 2u][lr] = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, p6.z, p7.z, p8.z, approx.z, -(mu + nu4.z), asign, aexp); \
        sh[lc + 3u][lr] = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, p6.w, p7.w, p8.w, approx.w, -(mu + nu4.w), asign, aexp); \
    }                                                                                    \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
    crt_const_colmajor_ep_pow2_phase2(sh, C_out, p.M, p.N, row_blk, col_blk, ep, out_nf, tid.y * 4u + tid.x); \
}

OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_7(14)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_8(15)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_8(16)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_9(17)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_9(18)
#undef OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_7
#undef OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_8
#undef OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_9

#define OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(S)                                   \
kernel void crt_limb16_const_colmajor_ep_pow2_s##S##_u2(                                 \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device atomic_uint *out_nf [[buffer(6)]],                                            \
    uint2 tgid [[threadgroup_position_in_grid]],                                         \
    uint2 tid [[thread_position_in_threadgroup]])                                        \
{                                                                                        \
    threadgroup uint2 sh[16][33];                                                        \
    crt_const_colmajor_ep_pow2_s##S##_tile(                                              \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out, p, ep, out_nf, sh, tgid, tid); \
}                                                                                        \
kernel void crt_limb16_const_colmajor_ep_pow2_s##S##_guarded_u2(                         \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device const uint32_t *status_flag [[buffer(6)]],                                    \
    device atomic_uint *out_nf [[buffer(7)]],                                            \
    uint2 tgid [[threadgroup_position_in_grid]],                                         \
    uint2 tid [[thread_position_in_threadgroup]])                                        \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    threadgroup uint2 sh[16][33];                                                        \
    crt_const_colmajor_ep_pow2_s##S##_tile(                                              \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out, p, ep, out_nf, sh, tgid, tid); \
}

#define OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_4(S)                                       \
inline void crt_const_colmajor_ep_pow2_s##S##_tile(                                      \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, constant ozaki_mtl_crt_params_t &p,                             \
    constant ozaki_mtl_crt_epilogue_t &ep, device atomic_uint *out_nf,                   \
    threadgroup uint2 sh[16][33], uint2 tgid, uint2 tid)                                 \
{                                                                                        \
    uint col_blk = tgid.x * 16u;                                                         \
    uint row_blk = tgid.y * 32u;                                                         \
    int row = (int)(row_blk + tid.y);                                                    \
    int col4 = (int)((col_blk >> 2) + tid.x);                                            \
    int n4 = p.N >> 2;                                                                   \
    if (row < p.M && col4 < n4) {                                                        \
        size_t ps4 = (size_t)p.M * (size_t)n4;                                           \
        size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                           \
        uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u);            \
        float4 approx = float4(0.0f);                                                    \
        _Pragma("unroll")                                                                \
        for (int t = 0; t < S; ++t) {                                                    \
            uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                           \
            p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                    \
            p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                    \
            approx = fma(float4(res), kS##S##_Q[t], approx);                             \
        }                                                                                \
        int mu = mu_A[row];                                                              \
        int4 nu4 = nu_B4[col4];                                                          \
        int asign = ep.alpha_sign;                                                       \
        int aexp = ep.alpha_exp2;                                                        \
        uint lc = tid.x << 2;                                                            \
        uint lr = tid.y;                                                                 \
        sh[lc + 0u][lr] = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, approx.x, -(mu + nu4.x), asign, aexp); \
        sh[lc + 1u][lr] = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, approx.y, -(mu + nu4.y), asign, aexp); \
        sh[lc + 2u][lr] = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, approx.z, -(mu + nu4.z), asign, aexp); \
        sh[lc + 3u][lr] = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, approx.w, -(mu + nu4.w), asign, aexp); \
    }                                                                                    \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
    crt_const_colmajor_ep_pow2_phase2(sh, C_out, p.M, p.N, row_blk, col_blk, ep, out_nf, tid.y * 4u + tid.x); \
}

#define OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_5(S)                                       \
inline void crt_const_colmajor_ep_pow2_s##S##_tile(                                      \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, constant ozaki_mtl_crt_params_t &p,                             \
    constant ozaki_mtl_crt_epilogue_t &ep, device atomic_uint *out_nf,                   \
    threadgroup uint2 sh[16][33], uint2 tgid, uint2 tid)                                 \
{                                                                                        \
    uint col_blk = tgid.x * 16u;                                                         \
    uint row_blk = tgid.y * 32u;                                                         \
    int row = (int)(row_blk + tid.y);                                                    \
    int col4 = (int)((col_blk >> 2) + tid.x);                                            \
    int n4 = p.N >> 2;                                                                   \
    if (row < p.M && col4 < n4) {                                                        \
        size_t ps4 = (size_t)p.M * (size_t)n4;                                           \
        size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                           \
        uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u), p3 = uint4(0u), p4 = uint4(0u); \
        float4 approx = float4(0.0f);                                                    \
        _Pragma("unroll")                                                                \
        for (int t = 0; t < S; ++t) {                                                    \
            uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                           \
            p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                    \
            p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                    \
            p4 += res * kS##S##_W[t][4];                                                 \
            approx = fma(float4(res), kS##S##_Q[t], approx);                             \
        }                                                                                \
        int mu = mu_A[row];                                                              \
        int4 nu4 = nu_B4[col4];                                                          \
        int asign = ep.alpha_sign;                                                       \
        int aexp = ep.alpha_exp2;                                                        \
        uint lc = tid.x << 2;                                                            \
        uint lr = tid.y;                                                                 \
        sh[lc + 0u][lr] = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, approx.x, -(mu + nu4.x), asign, aexp); \
        sh[lc + 1u][lr] = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, approx.y, -(mu + nu4.y), asign, aexp); \
        sh[lc + 2u][lr] = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, approx.z, -(mu + nu4.z), asign, aexp); \
        sh[lc + 3u][lr] = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, approx.w, -(mu + nu4.w), asign, aexp); \
    }                                                                                    \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
    crt_const_colmajor_ep_pow2_phase2(sh, C_out, p.M, p.N, row_blk, col_blk, ep, out_nf, tid.y * 4u + tid.x); \
}

#define OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_6(S)                                       \
inline void crt_const_colmajor_ep_pow2_s##S##_tile(                                      \
    device const uchar4 *C_rem4, device const int32_t *mu_A, device const int4 *nu_B4,   \
    device uint2 *C_out, constant ozaki_mtl_crt_params_t &p,                             \
    constant ozaki_mtl_crt_epilogue_t &ep, device atomic_uint *out_nf,                   \
    threadgroup uint2 sh[16][33], uint2 tgid, uint2 tid)                                 \
{                                                                                        \
    uint col_blk = tgid.x * 16u;                                                         \
    uint row_blk = tgid.y * 32u;                                                         \
    int row = (int)(row_blk + tid.y);                                                    \
    int col4 = (int)((col_blk >> 2) + tid.x);                                            \
    int n4 = p.N >> 2;                                                                   \
    if (row < p.M && col4 < n4) {                                                        \
        size_t ps4 = (size_t)p.M * (size_t)n4;                                           \
        size_t idx4 = (size_t)row * (size_t)n4 + (size_t)col4;                           \
        uint4 p0 = uint4(0u), p1 = uint4(0u), p2 = uint4(0u);                            \
        uint4 p3 = uint4(0u), p4 = uint4(0u), p5 = uint4(0u);                            \
        float4 approx = float4(0.0f);                                                    \
        _Pragma("unroll")                                                                \
        for (int t = 0; t < S; ++t) {                                                    \
            uint4 res = uint4(C_rem4[(size_t)t * ps4 + idx4]);                           \
            p0 += res * kS##S##_W[t][0]; p1 += res * kS##S##_W[t][1];                    \
            p2 += res * kS##S##_W[t][2]; p3 += res * kS##S##_W[t][3];                    \
            p4 += res * kS##S##_W[t][4]; p5 += res * kS##S##_W[t][5];                    \
            approx = fma(float4(res), kS##S##_Q[t], approx);                             \
        }                                                                                \
        int mu = mu_A[row];                                                              \
        int4 nu4 = nu_B4[col4];                                                          \
        int asign = ep.alpha_sign;                                                       \
        int aexp = ep.alpha_exp2;                                                        \
        uint lc = tid.x << 2;                                                            \
        uint lr = tid.y;                                                                 \
        sh[lc + 0u][lr] = crt_limb16_const_finish_pow2_s##S(p0.x, p1.x, p2.x, p3.x, p4.x, p5.x, approx.x, -(mu + nu4.x), asign, aexp); \
        sh[lc + 1u][lr] = crt_limb16_const_finish_pow2_s##S(p0.y, p1.y, p2.y, p3.y, p4.y, p5.y, approx.y, -(mu + nu4.y), asign, aexp); \
        sh[lc + 2u][lr] = crt_limb16_const_finish_pow2_s##S(p0.z, p1.z, p2.z, p3.z, p4.z, p5.z, approx.z, -(mu + nu4.z), asign, aexp); \
        sh[lc + 3u][lr] = crt_limb16_const_finish_pow2_s##S(p0.w, p1.w, p2.w, p3.w, p4.w, p5.w, approx.w, -(mu + nu4.w), asign, aexp); \
    }                                                                                    \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
    crt_const_colmajor_ep_pow2_phase2(sh, C_out, p.M, p.N, row_blk, col_blk, ep, out_nf, tid.y * 4u + tid.x); \
}

OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_4(8)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_5(9)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_5(10)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_6(11)
OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_6(12)
#undef OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_4
#undef OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_5
#undef OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_S_6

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

inline bool crt_limb16_epilogue_u2_impl(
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
    size_t elem_idx = (size_t)row * (size_t)p.N + (size_t)col;
    int scale = -(mu_A[row] + nu_B[col]);
    uint2 p_val;
    if (p.s == 14 && p.M_nlimbs == 7) {
        uint32_t m0, m1, m2, m3;
        int sign;
        crt_limb16_fixed_width_u32<14, 7>(C_rem, p, elem_idx, m0, m1, m2, m3, sign);
        p_val = u32x4_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, m3, scale, ep);
    } else if (p.s == 16 && p.M_nlimbs == 8) {
        uint32_t m0, m1, m2, m3;
        int sign;
        crt_limb16_fixed_width_u32<16, 8>(C_rem, p, elem_idx, m0, m1, m2, m3, sign);
        p_val = u32x4_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, m3, scale, ep);
    } else {
        p_val = crt_limb16_general_epilogue_elem(C_rem, p, ep, elem_idx, scale);
    }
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
    (void)crt_limb16_epilogue_u2_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid);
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
    if (crt_limb16_epilogue_u2_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid)) {
        atomic_store_explicit(out_nf, 1u, memory_order_relaxed);
    }
}

inline void crt_fixed_mod1_epilogue_impl(
    device const uint8_t *C_rem, device const int32_t *mu_A, device const int32_t *nu_B,
    device uint2 *C_out, constant ozaki_mtl_crt_params_t &p,
    constant ozaki_mtl_crt_epilogue_t &ep, int row, int col, int words)
{
    size_t elem_idx = (size_t)row * (size_t)p.N + (size_t)col;
    uint16_t mag[OZAKI_MTL_MAX_LIMBS + 2];
    int sign, nmag;
    crt_fixed_mod1_integer(C_rem, p, elem_idx, words, mag, sign, nmag);
    uint2 p_val = limbs_mul_alpha_to_f64_rne_u2(sign, mag, nmag, -(mu_A[row] + nu_B[col]), ep);
    size_t c_idx = (size_t)row * (size_t)ep.c_row_stride + (size_t)col * (size_t)ep.c_col_stride;
    if (ep.beta_kind == 0) {
        C_out[c_idx] = p_val;
    } else {
        uint2 c_old = C_out[c_idx];
        C_out[c_idx] = apply_beta_u2(p_val, c_old, ep);
    }
}

kernel void crt_fixed_mod1_96_epilogue_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int col = (int)gid.x;
    int row = (int)gid.y;
    if (row >= p.M || col >= p.N) return;
    crt_fixed_mod1_epilogue_impl(C_rem, mu_A, nu_B, C_out, p, ep, row, col, 3);
}

kernel void crt_fixed_mod1_128_epilogue_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int col = (int)gid.x;
    int row = (int)gid.y;
    if (row >= p.M || col >= p.N) return;
    crt_fixed_mod1_epilogue_impl(C_rem, mu_A, nu_B, C_out, p, ep, row, col, 4);
}

/* ============================================================================
 * Phase 5: Lower-Triangular Masked CRT Epilogue & Lower-Triangle Finiteness Check
 * ============================================================================
 * Strictly reads/writes ONLY row >= col so strict upper(C) (including NaN
 * payloads) is preserved bit-for-bit with zero backup buffer. */

inline bool crt_limb16_epilogue_lower_u2_impl(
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
    if (row >= p.M || col >= p.N || row < col) return false;
    size_t elem_idx = (size_t)row * (size_t)p.N + (size_t)col;
    int scale = -(mu_A[row] + nu_B[col]);
    uint2 p_val;
    if (p.s == 14 && p.M_nlimbs == 7) {
        uint32_t m0, m1, m2, m3;
        int sign;
        crt_limb16_fixed_width_u32<14, 7>(C_rem, p, elem_idx, m0, m1, m2, m3, sign);
        p_val = u32x4_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, m3, scale, ep);
    } else if (p.s == 16 && p.M_nlimbs == 8) {
        uint32_t m0, m1, m2, m3;
        int sign;
        crt_limb16_fixed_width_u32<16, 8>(C_rem, p, elem_idx, m0, m1, m2, m3, sign);
        p_val = u32x4_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, m3, scale, ep);
    } else {
        p_val = crt_limb16_general_epilogue_elem(C_rem, p, ep, elem_idx, scale);
    }
    size_t c_idx = (size_t)row * (size_t)ep.c_row_stride + (size_t)col * (size_t)ep.c_col_stride;
    uint2 out_val = (ep.beta_kind == 0) ? p_val : apply_beta_u2(p_val, C_out[c_idx], ep);
    C_out[c_idx] = out_val;
    return u2_is_nonfinite(out_val);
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
    if (crt_limb16_epilogue_lower_u2_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid)) {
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
    if (crt_limb16_epilogue_lower_u2_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid)) {
        atomic_store_explicit(out_nf, 1u, memory_order_relaxed);
    }
}

kernel void crt_fixed_mod1_96_epilogue_lower_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int col = (int)gid.x;
    int row = (int)gid.y;
    if (row >= p.M || col >= p.N || row < col) return;
    crt_fixed_mod1_epilogue_impl(C_rem, mu_A, nu_B, C_out, p, ep, row, col, 3);
}

kernel void crt_fixed_mod1_128_epilogue_lower_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int col = (int)gid.x;
    int row = (int)gid.y;
    if (row >= p.M || col >= p.N || row < col) return;
    crt_fixed_mod1_epilogue_impl(C_rem, mu_A, nu_B, C_out, p, ep, row, col, 4);
}

/* Upper-triangular masked scalar CRT epilogue (col >= row):
 * Serves ColMajor lower DSYRK viewed as RowMajor upper (c_col_stride == 1)
 * when N % 4 != 0 or custom moduli are used. */
inline bool crt_limb16_epilogue_upper_u2_impl(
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
    if (row >= p.M || col >= p.N || col < row) return false;
    size_t elem_idx = (size_t)row * (size_t)p.N + (size_t)col;
    int scale = -(mu_A[row] + nu_B[col]);
    uint2 p_val;
    if (p.s == 14 && p.M_nlimbs == 7) {
        uint32_t m0, m1, m2, m3; int sign;
        crt_limb16_fixed_width_u32<14, 7>(C_rem, p, elem_idx, m0, m1, m2, m3, sign);
        p_val = u32x4_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, m3, scale, ep);
    } else if (p.s == 16 && p.M_nlimbs == 8) {
        uint32_t m0, m1, m2, m3; int sign;
        crt_limb16_fixed_width_u32<16, 8>(C_rem, p, elem_idx, m0, m1, m2, m3, sign);
        p_val = u32x4_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, m3, scale, ep);
    } else {
        p_val = crt_limb16_general_epilogue_elem(C_rem, p, ep, elem_idx, scale);
    }
    size_t c_idx = (size_t)row * (size_t)ep.c_row_stride + (size_t)col * (size_t)ep.c_col_stride;
    uint2 out_val = (ep.beta_kind == 0) ? p_val : apply_beta_u2(p_val, C_out[c_idx], ep);
    C_out[c_idx] = out_val;
    return u2_is_nonfinite(out_val);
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
    if (crt_limb16_epilogue_upper_u2_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid)) {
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
    if (crt_limb16_epilogue_upper_u2_impl(C_rem, mu_A, nu_B, C_out, p, ep, gid)) {
        atomic_store_explicit(out_nf, 1u, memory_order_relaxed);
    }
}

kernel void crt_fixed_mod1_96_epilogue_upper_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int col = (int)gid.x;
    int row = (int)gid.y;
    if (row >= p.M || col >= p.N || col < row) return;
    crt_fixed_mod1_epilogue_impl(C_rem, mu_A, nu_B, C_out, p, ep, row, col, 3);
}

kernel void crt_fixed_mod1_128_epilogue_upper_u2(
    device const uint8_t *C_rem [[buffer(0)]],
    device const int32_t *mu_A [[buffer(1)]],
    device const int32_t *nu_B [[buffer(2)]],
    device uint2 *C_out [[buffer(3)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int col = (int)gid.x;
    int row = (int)gid.y;
    if (row >= p.M || col >= p.N || col < row) return;
    crt_fixed_mod1_epilogue_impl(C_rem, mu_A, nu_B, C_out, p, ep, row, col, 4);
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

#ifdef OZAKI_CRT_INTEGER_PROBE
// Test-only entry points. Production uses the same per-element reconstruction above.
struct crt_integer_probe_result {
    uint16_t mag[OZAKI_MTL_MAX_LIMBS];
    int sign;
    int nmag;
    uint bits_lo;
    uint bits_hi;
};

kernel void crt_probe_integer(
    device const uint8_t *rem [[buffer(0)]],
    device const int32_t *scales [[buffer(1)]],
    device crt_integer_probe_result *out [[buffer(2)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(3)]],
    constant int &words [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= (uint)p.N) return;
    uint16_t mag[OZAKI_MTL_MAX_LIMBS + 2];
    int sign, nmag;
    if (words == 0) {
        crt_limb16_integer(rem, p, i, mag, sign, nmag);
    } else {
        crt_fixed_mod1_integer(rem, p, i, words, mag, sign, nmag);
    }
    uint2 bits = limbs_to_f64_rne_u2(sign, mag, nmag, scales[i]);
    for (int l = 0; l < OZAKI_MTL_MAX_LIMBS; ++l) {
        out[i].mag[l] = l < nmag ? mag[l] : 0u;
    }
    out[i].sign = sign;
    out[i].nmag = nmag;
    out[i].bits_lo = bits.x;
    out[i].bits_hi = bits.y;
}

struct soft_f64_probe_case {
    uint32_t a_lo;
    uint32_t a_hi;
    uint32_t b_lo;
    uint32_t b_hi;
};

struct soft_f64_probe_result {
    uint32_t mul_lo;
    uint32_t mul_hi;
    uint32_t add_lo;
    uint32_t add_hi;
};

kernel void soft_f64_probe(
    device const soft_f64_probe_case *in_cases [[buffer(0)]],
    device soft_f64_probe_result *out [[buffer(1)]],
    constant uint32_t &count [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    uint2 a = uint2(in_cases[i].a_lo, in_cases[i].a_hi);
    uint2 b = uint2(in_cases[i].b_lo, in_cases[i].b_hi);
    uint2 m = soft_f64_mul_u2(a, b);
    uint2 s = soft_f64_add_u2(a, b);
    out[i].mul_lo = m.x;
    out[i].mul_hi = m.y;
    out[i].add_lo = s.x;
    out[i].add_hi = s.y;
}

kernel void crt_probe_epilogue(
    device const uint8_t *rem [[buffer(0)]],
    device const int32_t *scales [[buffer(1)]],
    device uint2 *C_inout [[buffer(2)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(3)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(4)]],
    constant int &words [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= (uint)p.N) return;
    uint2 p_val;
    if (words == 0 && p.s == 14 && p.M_nlimbs == 7) {
        uint32_t m0, m1, m2, m3;
        int sign;
        crt_limb16_fixed_width_u32<14, 7>(rem, p, i, m0, m1, m2, m3, sign);
        p_val = u32x4_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, m3, scales[i], ep);
    } else if (words == 0 && p.s == 16 && p.M_nlimbs == 8) {
        uint32_t m0, m1, m2, m3;
        int sign;
        crt_limb16_fixed_width_u32<16, 8>(rem, p, i, m0, m1, m2, m3, sign);
        p_val = u32x4_mul_alpha_to_f64_rne_u2(sign, m0, m1, m2, m3, scales[i], ep);
    } else {
        uint16_t mag[OZAKI_MTL_MAX_LIMBS + 2];
        int sign, nmag;
        if (words == 0) {
            crt_limb16_integer(rem, p, i, mag, sign, nmag);
        } else {
            crt_fixed_mod1_integer(rem, p, i, words, mag, sign, nmag);
        }
        p_val = limbs_mul_alpha_to_f64_rne_u2(sign, mag, nmag, scales[i], ep);
    }
    size_t c_idx = (size_t)i * (size_t)ep.c_col_stride;
    if (ep.beta_kind == 0) {
        C_inout[c_idx] = p_val;
    } else {
        uint2 c_old = C_inout[c_idx];
        C_inout[c_idx] = apply_beta_u2(p_val, c_old, ep);
    }
}
#endif
