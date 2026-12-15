#ifndef OZAKI_SME_COMPLEX_H
#define OZAKI_SME_COMPLEX_H

#include "ozaki_sme_util.h"
#include "../ozaki_complex_div.h"
#include "ozaki_zsolver.h"

#pragma STDC FP_CONTRACT OFF

enum { ZSME_HERK_LEAF = 64, ZSME_HERK_DIRECT_MAX = 2048 };

static inline size_t z_min_sz(size_t a, size_t b) { return a < b ? a : b; }

static inline ozaki_complex64_t z_mul(ozaki_complex64_t a, ozaki_complex64_t b) {
    return (ozaki_complex64_t){
        a.re * b.re - a.im * b.im,
        a.re * b.im + a.im * b.re
    };
}

static inline ozaki_complex64_t z_conj(ozaki_complex64_t a) {
    return (ozaki_complex64_t){a.re, -a.im};
}

static inline bool z_can_invert(ozaki_complex64_t d) {
    return (d.re != 0 || d.im != 0) &&
           !ozaki_wide_component(d.re) && !ozaki_wide_component(d.im);
}

/* Check the updated column just before scaling. Earlier rank updates
 * can move an initially unexceptional RHS outside the safe range. */
static inline bool z_can_multiply_inverse(const double *x, size_t count) {
#if OZAKI_SME_HAVE_GCD_NEON
    if (count >= 2) {
        float64x2_t lo = vabsq_f64(vld1q_f64(x)), hi = lo;
        for (size_t i = 2; i + 1 < count; i += 2) {
            const float64x2_t a = vabsq_f64(vld1q_f64(x + i));
            lo = vminq_f64(lo, a);
            hi = vmaxq_f64(hi, a);
        }
        if (vmaxvq_f64(hi) > OZAKI_DIV_MAX) return false;
        if (vminvq_f64(lo) >= OZAKI_DIV_MIN)
            return !(count & 1u) || !ozaki_wide_component(x[count - 1]);
    }
#endif
    for (size_t i = 0; i < count; ++i)
        if (ozaki_wide_component(x[i])) return false;
    return true;
}

static inline double z_abs1(ozaki_complex64_t z) {
    return fabs(z.re) + fabs(z.im);
}

__attribute__((visibility("hidden"))) void deinterleave_contiguous_planar(
    int inner, int outer,
    const ozaki_complex64_t *src, int ld, bool conj,
    double *out_re, double *out_im, double *out_sum_opt,
    double *out_max_re, double *out_max_im, bool *out_all_finite);
__attribute__((visibility("hidden"))) int ztrsm_right_lower_conjtrans_planar(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb);
__attribute__((visibility("hidden"))) int ztrsm_left_lower_unit_planar(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb);
__attribute__((visibility("hidden"))) int ztrsm_left_lower_unit_rec(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb);
__attribute__((visibility("hidden"))) int ztrsm_left_lower_notrans_rec(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb);
__attribute__((visibility("hidden"))) int ztrsm_left_lower_conjtrans_rec(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb);
__attribute__((visibility("hidden"))) int ztrsm_left_upper_rec(
    int m, int n, const ozaki_complex64_t *U, int ldu, ozaki_complex64_t *B, int ldb);

#endif
