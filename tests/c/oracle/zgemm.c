#pragma STDC FP_CONTRACT OFF

#include "gemm.h"
#include "ozaki_scaling.h"
#include "ozaki_limbs.h"
#include <string.h>

static bool z_is_zero(ozaki_complex64_t x) {
    return x.re == 0.0 && x.im == 0.0;
}

static bool z_is_finite(ozaki_complex64_t x) {
    return isfinite(x.re) && isfinite(x.im);
}

#ifdef OZAKI_HAVE_MPFR
static bit_range z_value_range(ozaki_complex64_t x) {
    bit_range range = empty_range;
    include_value(&range, x.re);
    include_value(&range, x.im);
    return range;
}

static bit_range z_matrix_range(const ozaki_complex64_t *mat, oz_blas_matrix view) {
    bit_range range = empty_range;
    const size_t stride = physical_stride(view);
    for (int i = 0; i < view.count; ++i) {
        for (int j = 0; j < view.width; ++j) {
            ozaki_complex64_t x = mat[(size_t)i * stride + j];
            include_value(&range, x.re);
            include_value(&range, x.im);
        }
    }
    return range;
}

/* Pure-real/pure-imag safe complex multiply in MPFR: avoids 0.0 * (+-Inf) -> NaN. */
static void z_mpfr_mul_scalar(
    mpfr_t out_r, mpfr_t out_i,
    ozaki_complex64_t sc,
    const mpfr_t sr, const mpfr_t si,
    const mpfr_t xr, const mpfr_t xi,
    mpfr_t tmp1, mpfr_t tmp2)
{
    if (sc.re == 0.0 && sc.im == 0.0) {
        mpfr_set_zero(out_r, 1);
        mpfr_set_zero(out_i, 1);
        return;
    }
    if (sc.im == 0.0) {
        if (sc.re == 1.0) {
            mpfr_set(out_r, xr, MPFR_RNDN);
            mpfr_set(out_i, xi, MPFR_RNDN);
        } else if (sc.re == -1.0) {
            mpfr_neg(out_r, xr, MPFR_RNDN);
            mpfr_neg(out_i, xi, MPFR_RNDN);
        } else {
            mpfr_mul(out_r, sr, xr, MPFR_RNDN);
            mpfr_mul(out_i, sr, xi, MPFR_RNDN);
        }
        return;
    }
    if (sc.re == 0.0) {
        mpfr_mul(tmp1, si, xi, MPFR_RNDN);
        mpfr_neg(out_r, tmp1, MPFR_RNDN);
        mpfr_mul(out_i, si, xr, MPFR_RNDN);
        return;
    }
    mpfr_mul(tmp1, sr, xr, MPFR_RNDN);
    mpfr_mul(tmp2, si, xi, MPFR_RNDN);
    mpfr_sub(out_r, tmp1, tmp2, MPFR_RNDN);

    mpfr_mul(tmp1, sr, xi, MPFR_RNDN);
    mpfr_mul(tmp2, si, xr, MPFR_RNDN);
    mpfr_add(out_i, tmp1, tmp2, MPFR_RNDN);
}
#endif

/* ============================================================================
 * Layer 1: MPFR Arbitrary-Precision Complex ZGEMM Ground Truth
 * ============================================================================ */

int ozaki_zgemm_mpfr(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    int prec_bits)
{
#ifdef OZAKI_HAVE_MPFR
    if (!oz_blas_shape(order, trans_a, trans_b, M, N, K, true) ||
        prec_bits < 0 || (prec_bits && prec_bits < 53)) return -1;
    if (!M || !N) return 0;

    const bool need_ab = !z_is_zero(alpha) && K > 0;
    const bool beta_zero = z_is_zero(beta);
    oz_blas_layout layout;
    if (!C || !oz_blas_strides(order, trans_a, trans_b, M, N, K, lda, ldb, ldc, need_ab, &layout))
        return -1;

    size_t c_span;
    if (!view_span(layout.c, sizeof(*C), &c_span)) return -1;
    if (need_ab && (!valid_input(A, layout.a, C, layout.c, c_span, sizeof(*C)) ||
                    !valid_input(B, layout.b, C, layout.c, c_span, sizeof(*C)))) return -1;
    if (!need_ab && beta_zero) {
        oz_z_scale_c(order, M, N, beta, C, ldc);
        return 0;
    }

    int precision = prec_bits ? prec_bits : 512;
    if (precision < 128) precision = 128;
    bit_range total_range = empty_range;
    if (!beta_zero) {
        total_range = product_range(z_value_range(beta), z_matrix_range(C, layout.c));
    }
    int extra = 128;
    if (need_ab) {
        extra += (int)ceil(log2(2.0 * K + 1.0));
        bit_range dot = product_range(z_matrix_range(A, layout.a), z_matrix_range(B, layout.b));
        /* Retain cancellation precision even when alpha is non-finite. */
        precision = working_precision(precision, dot, extra);
        total_range = union_range(total_range, product_range(dot, z_value_range(alpha)));
    }
    precision = working_precision(precision, total_range, extra);

    const bool conj_a = trans_a == OZAKI_CONJ_TRANS;
    const bool conj_b = trans_b == OZAKI_CONJ_TRANS;
    mpfr_t acc_r, acc_i, ar, ai, br, bi, prod, alr, ali, ber, bei;
    mpfr_t tot_r, tot_i, tmp1, tmp2, bc_r, bc_i, cr, ci;
    mpfr_inits2(precision, acc_r, acc_i, tot_r, tot_i, tmp1, tmp2, bc_r, bc_i, (mpfr_ptr)0);
    mpfr_inits2(64, ar, ai, br, bi, alr, ali, ber, bei, cr, ci, (mpfr_ptr)0);
    mpfr_init2(prod, 128);

    if (need_ab) {
        mpfr_set_d(alr, alpha.re, MPFR_RNDN);
        mpfr_set_d(ali, alpha.im, MPFR_RNDN);
    }
    mpfr_set_d(ber, beta.re, MPFR_RNDN);
    mpfr_set_d(bei, beta.im, MPFR_RNDN);

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            ozaki_complex64_t *dst = C + i * layout.c.row + j * layout.c.col;
            if (!need_ab) {
                mpfr_set_d(cr, dst->re, MPFR_RNDN);
                mpfr_set_d(ci, dst->im, MPFR_RNDN);
                z_mpfr_mul_scalar(tot_r, tot_i, beta, ber, bei, cr, ci, tmp1, tmp2);
            } else {
                mpfr_set_zero(acc_r, 1);
                mpfr_set_zero(acc_i, 1);
                for (int k = 0; k < K; ++k) {
                    ozaki_complex64_t av = A[i * layout.a.row + k * layout.a.col];
                    ozaki_complex64_t bv = B[k * layout.b.row + j * layout.b.col];
                    mpfr_set_d(ar, av.re, MPFR_RNDN);
                    mpfr_set_d(ai, conj_a ? -av.im : av.im, MPFR_RNDN);
                    mpfr_set_d(br, bv.re, MPFR_RNDN);
                    mpfr_set_d(bi, conj_b ? -bv.im : bv.im, MPFR_RNDN);

                    mpfr_mul(prod, ar, br, MPFR_RNDN);
                    mpfr_add(acc_r, acc_r, prod, MPFR_RNDN);
                    mpfr_mul(prod, ai, bi, MPFR_RNDN);
                    mpfr_sub(acc_r, acc_r, prod, MPFR_RNDN);
                    mpfr_mul(prod, ar, bi, MPFR_RNDN);
                    mpfr_add(acc_i, acc_i, prod, MPFR_RNDN);
                    mpfr_mul(prod, ai, br, MPFR_RNDN);
                    mpfr_add(acc_i, acc_i, prod, MPFR_RNDN);
                }

                z_mpfr_mul_scalar(tot_r, tot_i, alpha, alr, ali, acc_r, acc_i, tmp1, tmp2);
                if (!beta_zero) {
                    mpfr_set_d(cr, dst->re, MPFR_RNDN);
                    mpfr_set_d(ci, dst->im, MPFR_RNDN);
                    z_mpfr_mul_scalar(bc_r, bc_i, beta, ber, bei, cr, ci, tmp1, tmp2);
                    mpfr_add(tot_r, tot_r, bc_r, MPFR_RNDN);
                    mpfr_add(tot_i, tot_i, bc_i, MPFR_RNDN);
                }
            }
            dst->re = mpfr_get_d(tot_r, MPFR_RNDN);
            dst->im = mpfr_get_d(tot_i, MPFR_RNDN);
        }
    }

    mpfr_clears(acc_r, acc_i, tot_r, tot_i, tmp1, tmp2, bc_r, bc_i,
                ar, ai, br, bi, alr, ali, ber, bei, cr, ci, prod, (mpfr_ptr)0);
    return 0;
#else
    (void)order; (void)trans_a; (void)trans_b;
    (void)M; (void)N; (void)K;
    (void)alpha; (void)A; (void)lda;
    (void)B; (void)ldb;
    (void)beta; (void)C; (void)ldc;
    (void)prec_bits;
    return -1;
#endif
}

/* ============================================================================
 * Layer 2/3: C11 2M Gaussian-CRT Mathematical Reference (Ring Isomorphism)
 * ============================================================================ */

static bool z_finite_matrix(const ozaki_complex64_t *mat, oz_blas_matrix view) {
    const size_t stride = physical_stride(view);
    for (int i = 0; i < view.count; ++i) {
        for (int j = 0; j < view.width; ++j) {
            if (!z_is_finite(mat[(size_t)i * stride + j])) return false;
        }
    }
    return true;
}

static double z_abs_max(int k, const ozaki_complex64_t *x, size_t stride) {
    double amax = 0.0;
    for (int l = 0; l < k; ++l) {
        ozaki_complex64_t v = x[(size_t)l * stride];
        double re = fabs(v.re);
        double im = fabs(v.im);
        if (re > amax) amax = re;
        if (im > amax) amax = im;
    }
    return amax;
}

static int32_t z_fast_shift_vector(
    int K, const ozaki_complex64_t *x, size_t stride, double log2_budget)
{
    double amax = z_abs_max(K, x, stride);
    if (amax == 0.0) return 0;

    double sum_sq = 0.0;
    for (int k = 0; k < K; k++) {
        ozaki_complex64_t v = x[(size_t)k * stride];
        double rr = v.re / amax;
        double ri = v.im / amax;
        sum_sq += rr * rr + ri * ri;
    }
    double log2_norm = log2(amax) + 0.5 * log2(sum_sq);
    return (int32_t)floor(0.5 * log2_budget - log2_norm);
}

static uint8_t z_accu_ceil_hypot(ozaki_complex64_t v, int shift) {
    double ar = fabs(v.re);
    double ai = fabs(v.im);
    double m = (ar > ai) ? ar : ai;
    if (m == 0.0) return 0u;

    int e = 0;
    (void)frexp(m, &e);
    if (e + shift <= -2) return 1u;

    double sr = ldexp(ar, shift);
    double si = ldexp(ai, shift);
    double h = sqrt(sr * sr + si * si);
    /* Outward rounding guard for 0.5 ULP sqrt rounding; bounded <= 91 <= 128 when max <= 64. */
    double h_up = nextafter(h, INFINITY);
    double c = ceil(h_up);
    if (c < 1.0) c = 1.0;
    if (c > 128.0) c = 128.0;
    return (uint8_t)c;
}

static void z_accu_pack_vectors(
    int rows, int k, const ozaki_complex64_t *mat, size_t vector_stride, size_t elem_stride,
    int32_t *shifts, uint8_t *packed)
{
    for (int i = 0; i < rows; ++i) {
        const ozaki_complex64_t *vec = mat + (size_t)i * vector_stride;
        double amax = z_abs_max(k, vec, elem_stride);
        if (amax == 0.0) continue;
        int e;
        frexp(amax, &e);
        /* The largest scaled component lies in [32, 64), so hypot is below 91. */
        shifts[i] = 6 - e;
        for (int l = 0; l < k; ++l) {
            packed[(size_t)i * k + l] = z_accu_ceil_hypot(vec[(size_t)l * elem_stride], shifts[i]);
        }
    }
}

static int z_compute_shifts_strided_finite(
    int M, int N, int K,
    const ozaki_complex64_t *A, size_t rs_a, size_t cs_a,
    const ozaki_complex64_t *B, size_t rs_b, size_t cs_b,
    const ozaki_moduli_table_t *tbl, ozaki_scale_mode_t scale_mode,
    int32_t *mu, int32_t *nu)
{
    double log2_budget = ozaki_scaling_log2_budget(tbl);
    if (!isfinite(log2_budget)) return -1;

    if (scale_mode == OZAKI_SCALE_FAST) {
        for (int i = 0; i < M; i++) {
            mu[i] = z_fast_shift_vector(K, A + (size_t)i * rs_a, cs_a, log2_budget);
        }
        for (int j = 0; j < N; j++) {
            nu[j] = z_fast_shift_vector(K, B + (size_t)j * cs_b, rs_b, log2_budget);
        }
        return 0;
    }

    /* OZAKI_SCALE_ACCU: coarse uint8 bound on |A_ik| * |B_kj| */
    int32_t *alpha_sh = (int32_t *)calloc((size_t)M, sizeof(int32_t));
    int32_t *beta_sh  = (int32_t *)calloc((size_t)N, sizeof(int32_t));
    uint8_t *Au8      = (uint8_t *)calloc((size_t)M * (size_t)K, sizeof(uint8_t));
    uint8_t *Bu8      = (uint8_t *)calloc((size_t)N * (size_t)K, sizeof(uint8_t));
    uint64_t *U       = (uint64_t *)calloc((size_t)M * (size_t)N, sizeof(uint64_t));
    int rc = -2;
    if (!alpha_sh || !beta_sh || !Au8 || !Bu8 || !U) goto done;

    z_accu_pack_vectors(M, K, A, rs_a, cs_a, alpha_sh, Au8);
    z_accu_pack_vectors(N, K, B, cs_b, rs_b, beta_sh, Bu8);
    for (int i = 0; i < M; i++) {
        const uint8_t *arow = &Au8[(size_t)i * (size_t)K];
        for (int j = 0; j < N; j++) {
            const uint8_t *bcol = &Bu8[(size_t)j * (size_t)K];
            uint64_t acc = 0ULL;
            for (int k = 0; k < K; k++) {
                acc += (uint64_t)arow[k] * (uint64_t)bcol[k];
            }
            U[(size_t)i * (size_t)N + (size_t)j] = acc;
        }
    }

    ozaki_accu_shifts_from_bound(M, N, U, alpha_sh, beta_sh, log2_budget, mu, nu);
    rc = 0;
done:
    free(alpha_sh);
    free(beta_sh);
    free(Au8);
    free(Bu8);
    free(U);
    return rc;
}

enum { Z2M_ALPHA_PRODUCT_LIMBS = 14, Z2M_ALPHA_SUM_LIMBS = 18 };

static int z_clamp_f64_scale(int64_t scale) {
    if (scale > 4096) return 4096;
    if (scale < -4096) return -4096;
    return (int)scale;
}

static int z_align_alpha_product(
    const uint16_t *src, int n, int64_t shift, uint16_t dst[Z2M_ALPHA_SUM_LIMBS])
{
    memset(dst, 0, Z2M_ALPHA_SUM_LIMBS * sizeof(*dst));
    if (shift <= -16 * n) {
        dst[0] = 1u;
        return 1;
    }
    if (shift >= 0) {
        int whole = (int)shift >> 4;
        int bits = (int)shift & 15;
        uint32_t carry = 0u;
        for (int i = 0; i < n; i++) {
            uint32_t value = ((uint32_t)src[i] << bits) | carry;
            dst[whole + i] = (uint16_t)value;
            carry = value >> 16;
        }
        if (carry) {
            dst[whole + n] = (uint16_t)carry;
            n++;
        }
        return whole + n;
    }

    int cut = (int)-shift;
    int whole = cut >> 4;
    int bits = cut & 15;
    uint32_t sticky = (uint32_t)src[whole] & ((1u << bits) - 1u);
    for (int i = 0; i < whole; i++) sticky |= src[i];
    for (int i = whole; i < n; i++) {
        uint32_t value = src[i];
        if (i + 1 < n) value |= (uint32_t)src[i + 1] << 16;
        dst[i - whole] = (uint16_t)(value >> bits);
    }
    dst[0] |= (sticky != 0u);
    return trim_limbs(dst, n - whole);
}

static ozaki_u32pair_t z_limbs_mul_add_alpha_rne(
    int sign1, const uint16_t *prod1, int n1, const ozaki_alpha_decomp_t *alpha1,
    int sign2, const uint16_t *prod2, int n2, const ozaki_alpha_decomp_t *alpha2,
    int64_t scale)
{
    if (n1 == 0) {
        return ozaki_limbs_mul_alpha_to_f64_rne(sign2, prod2, n2, z_clamp_f64_scale(scale), alpha2);
    }
    if (n2 == 0) {
        return ozaki_limbs_mul_alpha_to_f64_rne(sign1, prod1, n1, z_clamp_f64_scale(scale), alpha1);
    }
    /* The fixed 2M modulus product uses at most 10 limbs and alpha at most 4. */
    uint16_t wide1[Z2M_ALPHA_PRODUCT_LIMBS], wide2[Z2M_ALPHA_PRODUCT_LIMBS];
    if (alpha1->kind == OZAKI_ALPHA_GENERAL) {
        ozaki_limbs_mul(prod1, n1, alpha1->mant_limbs, alpha1->mant_nlimbs, wide1, &n1);
        prod1 = wide1;
    }
    if (alpha2->kind == OZAKI_ALPHA_GENERAL) {
        ozaki_limbs_mul(prod2, n2, alpha2->mant_limbs, alpha2->mant_nlimbs, wide2, &n2);
        prod2 = wide2;
    }
    sign1 ^= alpha1->sign;
    sign2 ^= alpha2->sign;
    int64_t exp1 = alpha1->exp2_shift;
    int64_t exp2 = alpha2->exp2_shift;
    int64_t top1 = exp1 + 16 * (n1 - 1) + 31 - __builtin_clz((uint32_t)prod1[n1 - 1]);
    int64_t top2 = exp2 + 16 * (n2 - 1) + 31 - __builtin_clz((uint32_t)prod2[n2 - 1]);
    int64_t top = top1 > top2 ? top1 : top2;
    int64_t bottom = exp1 < exp2 ? exp1 : exp2;
    int64_t window_bottom = top - (16 * Z2M_ALPHA_SUM_LIMBS - 2);
    if (bottom < window_bottom) bottom = window_bottom;

    /* Reserve the top bit for carry. Clipping can only affect a term whose
     * leading bit lies at least 64 bits below top. Every nearby binary64
     * midpoint is an even multiple of the window unit, even below a power
     * of two. The exact dominant term is also even in these units. Jamming
     * a nonzero tail into bit zero keeps either signed sum on the same side
     * of every midpoint. When terms can cancel, both are aligned exactly. */
    uint16_t aligned1[Z2M_ALPHA_SUM_LIMBS], aligned2[Z2M_ALPHA_SUM_LIMBS];
    n1 = z_align_alpha_product(prod1, n1, exp1 - bottom, aligned1);
    n2 = z_align_alpha_product(prod2, n2, exp2 - bottom, aligned2);
    if (sign1 == sign2) {
        ozaki_limbs_add(aligned1, n1, aligned2, n2, aligned1, &n1);
    } else if (ozaki_limbs_cmp(aligned1, n1, aligned2, n2) >= 0) {
        ozaki_limbs_sub(aligned1, n1, aligned2, n2, aligned1, &n1);
    } else {
        ozaki_limbs_sub(aligned2, n2, aligned1, n1, aligned1, &n1);
        sign1 = sign2;
    }
    return ozaki_limbs_to_f64_rne(sign1, aligned1, n1, z_clamp_f64_scale(scale + bottom));
}

static inline ozaki_u32pair_t z_u32pair_neg(ozaki_u32pair_t p) {
    p.hi ^= 0x80000000u;
    return p;
}

typedef struct {
    ozaki_u32pair_t re, im;
} complex_bits;

static complex_bits z_beta_product(
    ozaki_complex64_t beta, ozaki_complex64_t c0, bool active_dot)
{
    const ozaki_u32pair_t re = ozaki_f64_to_u32pair(c0.re);
    const ozaki_u32pair_t im = ozaki_f64_to_u32pair(c0.im);
    if (beta.im == 0.0) {
        if (beta.re == 1.0) return (complex_bits){re, im};
        if (beta.re == -1.0) return (complex_bits){z_u32pair_neg(re), z_u32pair_neg(im)};
        const ozaki_u32pair_t br = ozaki_f64_to_u32pair(beta.re);
        return (complex_bits){ozaki_soft_f64_mul(br, re), ozaki_soft_f64_mul(br, im)};
    }

    const ozaki_u32pair_t bi = ozaki_f64_to_u32pair(beta.im);
    const ozaki_u32pair_t crossed_re = z_u32pair_neg(ozaki_soft_f64_mul(bi, im));
    const ozaki_u32pair_t crossed_im = ozaki_soft_f64_mul(bi, re);
    /* For scale-only calls, a pure imaginary beta is just a rotation
     * and scale. In the staged epilogue the zero real term participates
     * in the addition and can affect the sign of zero. */
    if (!active_dot && beta.re == 0.0) return (complex_bits){crossed_re, crossed_im};
    const ozaki_u32pair_t br = ozaki_f64_to_u32pair(beta.re);
    return (complex_bits){
        ozaki_soft_f64_add(ozaki_soft_f64_mul(br, re), crossed_re),
        ozaki_soft_f64_add(ozaki_soft_f64_mul(br, im), crossed_im)
    };
}

static ozaki_complex64_t z_bits_to_f64(complex_bits p) {
    return (ozaki_complex64_t){ozaki_u32pair_to_f64(p.re), ozaki_u32pair_to_f64(p.im)};
}

static int z_scale_only(
    ozaki_complex64_t beta, ozaki_complex64_t *c, oz_blas_matrix view)
{
    if (!z_is_zero(beta) && !z_finite_matrix(c, view)) return -1;
    if (beta.re == 1.0 && beta.im == 0.0) return 0;
    const size_t stride = physical_stride(view);
    for (int i = 0; i < view.count; ++i) {
        for (int j = 0; j < view.width; ++j) {
            ozaki_complex64_t *dst = c + (size_t)i * stride + j;
            *dst = z_is_zero(beta) ? (ozaki_complex64_t){0.0, 0.0} :
                   z_bits_to_f64(z_beta_product(beta, *dst, false));
        }
    }
    return 0;
}

/* The Gaussian images are the evaluations of re + im*x at x = +r and -r,
 * with r^2 = -1 modulo each modulus. */
static int z_encode_vectors(
    int rows, int k, const ozaki_complex64_t *mat, size_t vector_stride, size_t elem_stride,
    bool conjugate, const int32_t *shifts, const ozaki_z2m_moduli_table_t *tbl, int8_t *out)
{
    const size_t plane_stride = (size_t)rows * k;
    for (int i = 0; i < rows; ++i) {
        for (int l = 0; l < k; ++l) {
            ozaki_complex64_t x = mat[i * vector_stride + l * elem_stride];
            if (conjugate) x.im = -x.im;
            int8_t re[OZAKI_Z2M_MAX_MODULI], im[OZAKI_Z2M_MAX_MODULI];
            if (ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(x.re), shifts[i], tbl->s, tbl->m,
                                          re, NULL, NULL, NULL) ||
                ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(x.im), shifts[i], tbl->s, tbl->m,
                                          im, NULL, NULL, NULL)) return -1;

            const size_t idx = (size_t)i * k + l;
            for (int t = 0; t < tbl->s; ++t) {
                const uint16_t modulus = tbl->m[t];
                const uint32_t re_u = re[t] < 0 ? re[t] + modulus : re[t];
                const uint32_t im_u = im[t] < 0 ? im[t] + modulus : im[t];
                const uint32_t rotated = (tbl->r[t] * im_u) % modulus;
                const uint8_t plus = (re_u + rotated) % modulus;
                const uint8_t minus = (re_u + modulus - rotated) % modulus;
                out[(2 * t) * plane_stride + idx] = ozaki_center_mod_u8(plus, modulus);
                out[(2 * t + 1) * plane_stride + idx] = ozaki_center_mod_u8(minus, modulus);
            }
        }
    }
    return 0;
}

int ozaki_zgemm_ref(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    int s,
    ozaki_scale_mode_t scale_mode,
    ozaki_crt_mode_t crt_mode,
    int k_block_size)
{
    if (!oz_blas_shape(order, trans_a, trans_b, M, N, K, true) ||
        s < 1 || s > OZAKI_Z2M_MAX_MODULI ||
        !valid_quantized_modes(scale_mode, crt_mode, k_block_size) ||
        !z_is_finite(alpha) || !z_is_finite(beta)) return -1;
    if (!M || !N) return 0;

    const bool need_ab = !z_is_zero(alpha) && K > 0;
    const bool beta_zero = z_is_zero(beta);
    oz_blas_layout layout;
    if (!C || !oz_blas_strides(order, trans_a, trans_b, M, N, K, lda, ldb, ldc, need_ab, &layout))
        return -1;
    size_t c_span;
    if (!view_span(layout.c, sizeof(*C), &c_span)) return -1;
    if (!need_ab) return z_scale_only(beta, C, layout.c);

    if (!valid_input(A, layout.a, C, layout.c, c_span, sizeof(*C)) ||
        !valid_input(B, layout.b, C, layout.c, c_span, sizeof(*C))) return -1;

    /* All active matrices are checked before C can be mutated. */
    if (!z_finite_matrix(A, layout.a) || !z_finite_matrix(B, layout.b) ||
        (!beta_zero && !z_finite_matrix(C, layout.c))) return -1;

    ozaki_z2m_moduli_table_t ztbl;
    int rc = ozaki_z2m_moduli_init(s, &ztbl);
    if (rc != 0) {
        return rc;
    }

    ozaki_alpha_decomp_t alr_dec, ali_dec, neg_ali_dec;
    if (ozaki_decompose_alpha(alpha.re, &alr_dec) != 0 ||
        ozaki_decompose_alpha(alpha.im, &ali_dec) != 0 ||
        ozaki_decompose_alpha(-alpha.im, &neg_ali_dec) != 0) {
        return -1;
    }

    if (!planes_fit(M, N, K, 2 * s)) return -2;
    oracle_planes p;
    rc = -2;
    if (!allocate_planes(&p, M, N, K, 2 * s)) goto done;

    rc = z_compute_shifts_strided_finite(M, N, K, A, layout.a.row, layout.a.col,
                                         B, layout.b.row, layout.b.col,
                                         &ztbl.crt_table, scale_mode, p.mu, p.nu);
    if (rc) goto done;
    rc = z_encode_vectors(M, K, A, layout.a.row, layout.a.col, trans_a == OZAKI_CONJ_TRANS,
                          p.mu, &ztbl, p.a);
    if (rc) goto done;
    rc = z_encode_vectors(N, K, B, layout.b.col, layout.b.row, trans_b == OZAKI_CONJ_TRANS,
                          p.nu, &ztbl, p.b);
    if (rc) goto done;
    multiply_planes(&p, &ztbl.crt_table, 2, M, N, K, k_block_size);

    /* Invert Gaussian-CRT isomorphism + CRT reconstruction + exact complex epilogue */
    int has_ar = (alr_dec.kind != OZAKI_ALPHA_ZERO);
    int has_ai = (ali_dec.kind != OZAKI_ALPHA_ZERO);
    size_t mn_stride = (size_t)M * (size_t)N;

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            size_t elem = (size_t)i * (size_t)N + (size_t)j;
            uint8_t cr[OZAKI_Z2M_MAX_MODULI];
            uint8_t ci[OZAKI_Z2M_MAX_MODULI];
            for (int t = 0; t < s; t++) {
                uint32_t mt = (uint32_t)ztbl.m[t];
                uint32_t cp = (uint32_t)p.rem[(size_t)(2 * t)     * mn_stride + elem];
                uint32_t cm = (uint32_t)p.rem[(size_t)(2 * t + 1) * mn_stride + elem];
                cr[t] = (uint8_t)(((uint32_t)ztbl.inv2[t]  * (cp + cm)) % mt);
                ci[t] = (uint8_t)(((uint32_t)ztbl.inv2r[t] * (cp + mt - cm)) % mt);
            }

            int sign_r = 0, nmag_r = 0;
            int sign_i = 0, nmag_i = 0;
            uint16_t mag_r[OZAKI_MAX_LIMBS];
            uint16_t mag_i[OZAKI_MAX_LIMBS];
            ozaki_oracle_crt_integer(&ztbl.crt_table, cr, crt_mode, &sign_r, mag_r, &nmag_r);
            ozaki_oracle_crt_integer(&ztbl.crt_table, ci, crt_mode, &sign_i, mag_i, &nmag_i);

            int64_t scale = -((int64_t)p.mu[i] + (int64_t)p.nu[j]);
            ozaki_u32pair_t p_re, p_im;
            if (has_ar && !has_ai) {
                int pack_scale = z_clamp_f64_scale(scale);
                p_re = ozaki_limbs_mul_alpha_to_f64_rne(sign_r, mag_r, nmag_r, pack_scale, &alr_dec);
                p_im = ozaki_limbs_mul_alpha_to_f64_rne(sign_i, mag_i, nmag_i, pack_scale, &alr_dec);
            } else if (!has_ar && has_ai) {
                int pack_scale = z_clamp_f64_scale(scale);
                p_re = ozaki_limbs_mul_alpha_to_f64_rne(sign_i, mag_i, nmag_i, pack_scale, &neg_ali_dec);
                p_im = ozaki_limbs_mul_alpha_to_f64_rne(sign_r, mag_r, nmag_r, pack_scale, &ali_dec);
            } else {
                p_re = z_limbs_mul_add_alpha_rne(sign_r, mag_r, nmag_r, &alr_dec,
                                                 sign_i, mag_i, nmag_i, &neg_ali_dec, scale);
                p_im = z_limbs_mul_add_alpha_rne(sign_i, mag_i, nmag_i, &alr_dec,
                                                 sign_r, mag_r, nmag_r, &ali_dec, scale);
            }

            ozaki_complex64_t *dst = &C[(size_t)i * layout.c.row + (size_t)j * layout.c.col];
            if (!beta_zero) {
                complex_bits d = z_beta_product(beta, *dst, true);
                p_re = ozaki_soft_f64_add(p_re, d.re);
                p_im = ozaki_soft_f64_add(p_im, d.im);
            }
            *dst = z_bits_to_f64((complex_bits){p_re, p_im});
        }
    }

done:
    free_planes(&p);
    return rc;
}
