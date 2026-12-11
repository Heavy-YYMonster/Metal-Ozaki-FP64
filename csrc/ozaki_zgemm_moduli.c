#pragma STDC FP_CONTRACT OFF

#include "ozaki_zgemm.h"
#include "ozaki_scaling.h"

#ifdef OZAKI_HAVE_MPFR
#include <mpfr.h>
#endif

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Optimal 22 pairwise-coprime odd moduli whose prime factors are all === 1 (mod 4)
 * (arXiv:2512.08321 Gaussian-CRT 2M ZGEMM).
 *   s = 15: log2(M) = 111.09 bits (7 limbs)  — HPL throughput operating point
 *   s = 18: log2(M) = 130.36 bits (9 limbs)  — True IEEE FP64 operating point
 *   s = 22: log2(M) = 152.08 bits (10 limbs) — Maximum 2M dynamic range */
static const uint16_t kZ2mModuli[OZAKI_Z2M_MAX_MODULI] = {
    241, 233, 229, 221, 205, 197, 193, 181,
    173, 157, 149, 137, 113, 109, 101,  97,
     89,  73,  61,  53,  37,  29
};

/* Smallest positive square roots of -1 mod m_t: r_t^2 === -1 (mod m_t) */
static const uint16_t kZ2mRoots[OZAKI_Z2M_MAX_MODULI] = {
     64,  89, 107,  21,  32,  14,  81,  19,
     80,  28,  44,  37,  15,  33,  10,  22,
     34,  27,  11,  23,   6,  12
};

#define OZ_Z_TILE 16
#define OZ_Z_CPU_MAX_SAFE_K_BLOCK 131071

static inline int oz_z_min_int(int a, int b) {
    return (a < b) ? a : b;
}

static inline int oz_z_valid_order(int order) {
    return (order == OZAKI_ROW_MAJOR || order == OZAKI_COL_MAJOR);
}

static inline int oz_z_valid_trans(int tr) {
    return (tr == OZAKI_NO_TRANS || tr == OZAKI_TRANS || tr == OZAKI_CONJ_TRANS);
}

/* Avoid evaluating 0.0 * (+-Inf) when scalar a is pure-real or pure-imag,
 * matching oz_apply_beta_soft, ozaki_zgemm.metal, and Apple Accelerate cblas_zgemm. */
static inline ozaki_complex64_t oz_z_mul(ozaki_complex64_t a, ozaki_complex64_t b) {
    ozaki_complex64_t out;
    if (a.im == 0.0) {
        if (a.re == 1.0) {
            return b;
        }
        if (a.re == -1.0) {
            out.re = -b.re;
            out.im = -b.im;
            return out;
        }
        out.re = a.re * b.re;
        out.im = a.re * b.im;
        return out;
    }
    if (a.re == 0.0) {
        out.re = (-a.im) * b.im;
        out.im = a.im * b.re;
        return out;
    }
    out.re = a.re * b.re - a.im * b.im;
    out.im = a.re * b.im + a.im * b.re;
    return out;
}

static inline ozaki_complex64_t oz_z_add(ozaki_complex64_t a, ozaki_complex64_t b) {
    ozaki_complex64_t out;
    out.re = a.re + b.re;
    out.im = a.im + b.im;
    return out;
}

static int oz_z_compute_strides(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    int lda, int ldb, int ldc,
    size_t *rs_a, size_t *cs_a,
    size_t *rs_b, size_t *cs_b,
    size_t *rs_c, size_t *cs_c,
    int check_ab)
{
    if (!oz_z_valid_order(order) || !oz_z_valid_trans(trans_a) || !oz_z_valid_trans(trans_b) ||
        M < 0 || N < 0 || K < 0) {
        return -1;
    }
    if (M == 0 || N == 0) {
        return 0;
    }

    int min_ldc = (order == OZAKI_ROW_MAJOR) ? N : M;
    if (ldc < min_ldc) {
        return -1;
    }

    if (order == OZAKI_ROW_MAJOR) {
        *rs_c = (size_t)ldc;
        *cs_c = 1u;
        *rs_a = (trans_a == OZAKI_NO_TRANS) ? (size_t)lda : 1u;
        *cs_a = (trans_a == OZAKI_NO_TRANS) ? 1u : (size_t)lda;
        *rs_b = (trans_b == OZAKI_NO_TRANS) ? (size_t)ldb : 1u;
        *cs_b = (trans_b == OZAKI_NO_TRANS) ? 1u : (size_t)ldb;
        if (check_ab) {
            int min_lda = (trans_a == OZAKI_NO_TRANS) ? K : M;
            int min_ldb = (trans_b == OZAKI_NO_TRANS) ? N : K;
            if (lda < min_lda || ldb < min_ldb) return -1;
        }
    } else {
        *rs_c = 1u;
        *cs_c = (size_t)ldc;
        *rs_a = (trans_a == OZAKI_NO_TRANS) ? 1u : (size_t)lda;
        *cs_a = (trans_a == OZAKI_NO_TRANS) ? (size_t)lda : 1u;
        *rs_b = (trans_b == OZAKI_NO_TRANS) ? 1u : (size_t)ldb;
        *cs_b = (trans_b == OZAKI_NO_TRANS) ? (size_t)ldb : 1u;
        if (check_ab) {
            int min_lda = (trans_a == OZAKI_NO_TRANS) ? M : K;
            int min_ldb = (trans_b == OZAKI_NO_TRANS) ? K : N;
            if (lda < min_lda || ldb < min_ldb) return -1;
        }
    }
    return 0;
}

/* ============================================================================
 * Gaussian-CRT 2M Moduli Table & Default Options
 * ============================================================================ */

int ozaki_z2m_moduli_init(int s, ozaki_z2m_moduli_table_t *out) {
    if (!out || s < 1 || s > OZAKI_Z2M_MAX_MODULI) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->s = s;

    for (int t = 0; t < s; t++) {
        uint32_t mt = (uint32_t)kZ2mModuli[t];
        uint32_t rt = (uint32_t)kZ2mRoots[t];
        uint32_t inv2 = (mt + 1u) / 2u;
        /* Since r^2 === -1 (mod m), r^(-1) === m - r (mod m),
         * so inv2r === inv2 * (m - r) (mod m) satisfies 2*r*inv2r === 1 (mod m). */
        uint32_t inv2r = (inv2 * (mt - rt)) % mt;

        if (((rt * rt + 1u) % mt) != 0u ||
            ((2u * inv2) % mt) != 1u ||
            ((2u * rt * inv2r) % mt) != 1u) {
            return -2;
        }

        out->m[t]     = (uint16_t)mt;
        out->r[t]     = (uint16_t)rt;
        out->inv2[t]  = (uint16_t)inv2;
        out->inv2r[t] = (uint16_t)inv2r;
    }

    int rc = ozaki_init_custom_moduli_table(s, out->m, &out->crt_table);
    if (rc != 0) {
        return rc;
    }
    return 0;
}

void ozaki_zgemm_options_init(ozaki_metal_zgemm_options_t *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->s                    = 18; /* 130.36-bit 2M capacity (true FP64) */
    opts->scale_mode           = OZAKI_SCALE_FAST;
    opts->crt_mode             = OZAKI_CRT_LIMB16;
    opts->backend              = OZAKI_BACKEND_AUTO;
    opts->cpu_fallback_backend = 0;  /* AUTO: OpenBLAS -> Accelerate -> CPU_NEON */
    opts->zgemm_algo           = OZAKI_ZGEMM_ALGO_AUTO;
    opts->imbalance_delta_bits = 12;
    opts->tile_swizzle_log2    = 0;
    opts->collect_timeline     = OZAKI_METAL_TIMELINE_OFF;
    opts->pad0                 = 0;
    opts->auto_min_flops       = 0;
}

/* ============================================================================
 * Pure C11 CPU ZGEMM Fallback (All 9 Trans/ConjTrans x Row/ColMajor)
 * ============================================================================ */

static void oz_z_scale_c(
    int order, int M, int N,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc)
{
    int outer = (order == OZAKI_ROW_MAJOR) ? M : N;
    int inner = (order == OZAKI_ROW_MAJOR) ? N : M;
    size_t stride = (size_t)ldc;

    if (beta.re == 0.0 && beta.im == 0.0) {
        /* NEVER read C0 when beta == (0, 0) (safe on NaN-poisoned C0). */
        for (int o = 0; o < outer; o++) {
            memset(C + (size_t)o * stride, 0, (size_t)inner * sizeof(ozaki_complex64_t));
        }
        return;
    }
    if (beta.re == 1.0 && beta.im == 0.0) {
        return;
    }
    if (beta.im == 0.0) {
        if (beta.re == -1.0) {
            for (int o = 0; o < outer; o++) {
                ozaki_complex64_t *row = C + (size_t)o * stride;
                for (int i = 0; i < inner; i++) {
                    row[i].re = -row[i].re;
                    row[i].im = -row[i].im;
                }
            }
            return;
        }
        for (int o = 0; o < outer; o++) {
            ozaki_complex64_t *row = C + (size_t)o * stride;
            for (int i = 0; i < inner; i++) {
                row[i].re = beta.re * row[i].re;
                row[i].im = beta.re * row[i].im;
            }
        }
        return;
    }
    if (beta.re == 0.0) {
        double neg_bi = -beta.im;
        for (int o = 0; o < outer; o++) {
            ozaki_complex64_t *row = C + (size_t)o * stride;
            for (int i = 0; i < inner; i++) {
                double cr = row[i].re;
                double ci = row[i].im;
                row[i].re = neg_bi * ci;
                row[i].im = beta.im * cr;
            }
        }
        return;
    }
    for (int o = 0; o < outer; o++) {
        ozaki_complex64_t *row = C + (size_t)o * stride;
        for (int i = 0; i < inner; i++) {
            row[i] = oz_z_mul(beta, row[i]);
        }
    }
}

int ozaki_cpu_neon_zgemm(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc)
{
    if (!oz_z_valid_order(order) || !oz_z_valid_trans(trans_a) || !oz_z_valid_trans(trans_b) ||
        M < 0 || N < 0 || K < 0) {
        return -1;
    }
    if (M == 0 || N == 0) {
        return 0;
    }

    int alpha_zero = (alpha.re == 0.0 && alpha.im == 0.0);
    int need_ab = (!alpha_zero && K > 0);
    size_t rs_a = 0, cs_a = 0, rs_b = 0, cs_b = 0, rs_c = 0, cs_c = 0;
    if (oz_z_compute_strides(order, trans_a, trans_b, M, N, K, lda, ldb, ldc,
                             &rs_a, &cs_a, &rs_b, &cs_b, &rs_c, &cs_c, need_ab) != 0) {
        return -1;
    }
    if (!C) {
        return -1;
    }
    if (!need_ab) {
        oz_z_scale_c(order, M, N, beta, C, ldc);
        return 0;
    }
    if (!A || !B) {
        return -1;
    }

    int conj_a = (trans_a == OZAKI_CONJ_TRANS);
    int conj_b = (trans_b == OZAKI_CONJ_TRANS);
    int beta_zero = (beta.re == 0.0 && beta.im == 0.0);
    int beta_one  = (beta.re == 1.0 && beta.im == 0.0);

    size_t m_sz = (size_t)M;
    size_t n_sz = (size_t)N;
    for (size_t i0 = 0; i0 < m_sz; i0 += (size_t)OZ_Z_TILE) {
        int mb = oz_z_min_int(OZ_Z_TILE, (int)(m_sz - i0));
        for (size_t j0 = 0; j0 < n_sz; j0 += (size_t)OZ_Z_TILE) {
            int nb = oz_z_min_int(OZ_Z_TILE, (int)(n_sz - j0));
            ozaki_complex64_t acc[OZ_Z_TILE][OZ_Z_TILE];
            for (int ii = 0; ii < mb; ii++) {
                memset(acc[ii], 0, (size_t)nb * sizeof(ozaki_complex64_t));
            }
            for (int k = 0; k < K; k++) {
                ozaki_complex64_t b_vec[OZ_Z_TILE];
                const ozaki_complex64_t *bk = B + (size_t)k * rs_b + j0 * cs_b;
                for (int jj = 0; jj < nb; jj++) {
                    ozaki_complex64_t bv = bk[(size_t)jj * cs_b];
                    if (conj_b) bv.im = -bv.im;
                    b_vec[jj] = bv;
                }
                const ozaki_complex64_t *ak = A + i0 * rs_a + (size_t)k * cs_a;
                for (int ii = 0; ii < mb; ii++) {
                    ozaki_complex64_t av = ak[(size_t)ii * rs_a];
                    if (conj_a) av.im = -av.im;
                    ozaki_complex64_t *acc_row = acc[ii];
                    for (int jj = 0; jj < nb; jj++) {
                        double br = b_vec[jj].re;
                        double bi = b_vec[jj].im;
                        acc_row[jj].re += av.re * br - av.im * bi;
                        acc_row[jj].im += av.re * bi + av.im * br;
                    }
                }
            }
            for (int ii = 0; ii < mb; ii++) {
                ozaki_complex64_t *c_row = C + (i0 + (size_t)ii) * rs_c + j0 * cs_c;
                if (beta_zero) {
                    for (int jj = 0; jj < nb; jj++) {
                        c_row[(size_t)jj * cs_c] = oz_z_mul(alpha, acc[ii][jj]);
                    }
                } else if (beta_one) {
                    for (int jj = 0; jj < nb; jj++) {
                        ozaki_complex64_t *dst = &c_row[(size_t)jj * cs_c];
                        *dst = oz_z_add(*dst, oz_z_mul(alpha, acc[ii][jj]));
                    }
                } else {
                    for (int jj = 0; jj < nb; jj++) {
                        ozaki_complex64_t *dst = &c_row[(size_t)jj * cs_c];
                        *dst = oz_z_add(oz_z_mul(beta, *dst), oz_z_mul(alpha, acc[ii][jj]));
                    }
                }
            }
        }
    }
    return 0;
}

static void z_physical_dims(
    int order, int trans_a, int trans_b, int M, int N, int K,
    int *a_outer, int *a_inner, int *b_outer, int *b_inner,
    int *c_outer, int *c_inner)
{
    if (order == OZAKI_ROW_MAJOR) {
        *c_outer = M; *c_inner = N;
        *a_outer = (trans_a == OZAKI_NO_TRANS) ? M : K;
        *a_inner = (trans_a == OZAKI_NO_TRANS) ? K : M;
        *b_outer = (trans_b == OZAKI_NO_TRANS) ? K : N;
        *b_inner = (trans_b == OZAKI_NO_TRANS) ? N : K;
    } else {
        *c_outer = N; *c_inner = M;
        *a_outer = (trans_a == OZAKI_NO_TRANS) ? K : M;
        *a_inner = (trans_a == OZAKI_NO_TRANS) ? M : K;
        *b_outer = (trans_b == OZAKI_NO_TRANS) ? N : K;
        *b_inner = (trans_b == OZAKI_NO_TRANS) ? K : N;
    }
}

static int z_matrix_span_bytes(int outer, int inner, int ld, size_t *out_bytes) {
    if (outer <= 0 || inner <= 0 || ld < inner) {
        *out_bytes = 0u;
        return 0;
    }
    size_t om1 = (size_t)(outer - 1);
    size_t ld_sz = (size_t)ld;
    size_t in_sz = (size_t)inner;
    size_t max_elems = SIZE_MAX / sizeof(ozaki_complex64_t);
    if (in_sz > max_elems || om1 > (max_elems - in_sz) / ld_sz) {
        return -1;
    }
    *out_bytes = (om1 * ld_sz + in_sz) * sizeof(ozaki_complex64_t);
    return 0;
}

static int z_matrices_overlap_strided(
    const void *p1, int outer1, int inner1, int ld1, size_t bytes1,
    const void *p2, int outer2, int inner2, int ld2, size_t bytes2)
{
    if (!p1 || !p2 || outer1 <= 0 || inner1 <= 0 || outer2 <= 0 || inner2 <= 0 ||
        bytes1 == 0u || bytes2 == 0u) {
        return 0;
    }
    uintptr_t a0 = (uintptr_t)p1;
    uintptr_t b0 = (uintptr_t)p2;
    if (bytes1 > UINTPTR_MAX - a0 || bytes2 > UINTPTR_MAX - b0) {
        return 1;
    }
    uintptr_t a1 = a0 + bytes1;
    uintptr_t b1 = b0 + bytes2;
    if (!(a0 < b1 && b0 < a1)) {
        return 0;
    }

    size_t n1 = (size_t)outer1;
    size_t w1 = (size_t)inner1 * sizeof(ozaki_complex64_t);
    size_t s1 = (size_t)ld1 * sizeof(ozaki_complex64_t);
    if (inner1 == ld1) {
        n1 = 1u;
        w1 = bytes1;
        s1 = bytes1;
    }

    size_t n2 = (size_t)outer2;
    size_t w2 = (size_t)inner2 * sizeof(ozaki_complex64_t);
    size_t s2 = (size_t)ld2 * sizeof(ozaki_complex64_t);
    if (inner2 == ld2) {
        n2 = 1u;
        w2 = bytes2;
        s2 = bytes2;
    }

    if (s1 == s2 && n1 > 1u && n2 > 1u) {
        if (b0 < a0) {
            uintptr_t t0 = a0; a0 = b0; b0 = t0;
            n1 = n2;
            size_t tw = w1; w1 = w2; w2 = tw;
        }
        size_t diff = (size_t)(b0 - a0);
        size_t q = diff / s1;
        size_t r = diff % s1;
        if (q < n1 && r < w1) {
            return 1;
        }
        if (w2 > s1 - r && (q + 1u) < n1) {
            return 1;
        }
        return 0;
    }

    uintptr_t x0 = a0, y0 = b0, y1 = b1;
    size_t nx = n1, wx = w1, sx = s1;
    size_t ny = n2, wy = w2, sy = s2;
    if (n2 < n1) {
        x0 = b0; nx = n2; wx = w2; sx = s2;
        y0 = a0; y1 = a1; ny = n1; wy = w1; sy = s1;
    }

    size_t i_start = 0u;
    if (y0 > x0 && (size_t)(y0 - x0) >= wx) {
        i_start = ((size_t)(y0 - x0) - wx) / sx + 1u;
    }
    size_t max_i = (size_t)(y1 - 1u - x0) / sx + 1u;
    size_t i_end = (max_i < nx) ? max_i : nx;

    for (size_t i = i_start; i < i_end; ++i) {
        uintptr_t lo = x0 + (uintptr_t)(i * sx);
        uintptr_t hi = lo + (uintptr_t)wx;
        if (lo >= y1 || hi <= y0) {
            continue;
        }
        if (lo <= y0) {
            return 1;
        }
        size_t diff = (size_t)(lo - y0);
        size_t j = diff / sy;
        size_t r = diff % sy;
        if (j < ny && r < wy) {
            return 1;
        }
        if ((j + 1u) < ny && (sy - r) < wx) {
            return 1;
        }
    }
    return 0;
}

#ifdef OZAKI_HAVE_MPFR
static void z_scan_complex_exp(ozaki_complex64_t v, int *min_e, int *max_e) {
    double parts[2] = {v.re, v.im};
    for (int p = 0; p < 2; p++) {
        if (isfinite(parts[p]) && parts[p] != 0.0) {
            int e = 0;
            (void)frexp(fabs(parts[p]), &e);
            if (e < *min_e) *min_e = e;
            if (e > *max_e) *max_e = e;
        }
    }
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
    if (!oz_z_valid_order(order) || !oz_z_valid_trans(trans_a) || !oz_z_valid_trans(trans_b) ||
        M < 0 || N < 0 || K < 0 || prec_bits < 0 || (prec_bits > 0 && prec_bits < 53)) {
        return -1;
    }
    if (M == 0 || N == 0) {
        return 0;
    }

    int alpha_zero = (alpha.re == 0.0 && alpha.im == 0.0);
    int beta_zero  = (beta.re == 0.0 && beta.im == 0.0);
    int need_ab = (!alpha_zero && K > 0);
    size_t rs_a = 0, cs_a = 0, rs_b = 0, cs_b = 0, rs_c = 0, cs_c = 0;
    if (oz_z_compute_strides(order, trans_a, trans_b, M, N, K, lda, ldb, ldc,
                             &rs_a, &cs_a, &rs_b, &cs_b, &rs_c, &cs_c, need_ab) != 0) {
        return -1;
    }
    if (!C) return -1;

    int a_outer = 0, a_inner = 0, b_outer = 0, b_inner = 0, c_outer = 0, c_inner = 0;
    z_physical_dims(order, trans_a, trans_b, M, N, K,
                    &a_outer, &a_inner, &b_outer, &b_inner, &c_outer, &c_inner);
    size_t c_span = 0u;
    if (z_matrix_span_bytes(c_outer, c_inner, ldc, &c_span) != 0) {
        return -1;
    }

    int base_prec = (prec_bits > 0) ? prec_bits : 512;
    if (base_prec < 128) base_prec = 128;

    int min_ebe = 10000, max_ebe = -10000;
    int min_ec  = 10000, max_ec  = -10000;
    if (!beta_zero) {
        z_scan_complex_exp(beta, &min_ebe, &max_ebe);
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                z_scan_complex_exp(C[(size_t)i * rs_c + (size_t)j * cs_c], &min_ec, &max_ec);
            }
        }
    }

    if (!need_ab) {
        if (beta_zero) {
            oz_z_scale_c(order, M, N, beta, C, ldc);
            return 0;
        }
        int eff_prec = base_prec;
        if (max_ebe >= min_ebe && max_ec >= min_ec) {
            int e_max = max_ebe + max_ec;
            int e_min = min_ebe + min_ec - 106;
            int needed = (e_max - e_min) + 128;
            if (needed > 16384) needed = 16384;
            if (needed > eff_prec) eff_prec = needed;
        }
        mpfr_t br, bi, cr, ci, t1, t2, out_r, out_i;
        mpfr_init2(br, 64); mpfr_init2(bi, 64);
        mpfr_init2(cr, 64); mpfr_init2(ci, 64);
        mpfr_init2(t1, (mpfr_prec_t)eff_prec);
        mpfr_init2(t2, (mpfr_prec_t)eff_prec);
        mpfr_init2(out_r, (mpfr_prec_t)eff_prec);
        mpfr_init2(out_i, (mpfr_prec_t)eff_prec);
        mpfr_set_d(br, beta.re, MPFR_RNDN);
        mpfr_set_d(bi, beta.im, MPFR_RNDN);
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                ozaki_complex64_t *dst = &C[(size_t)i * rs_c + (size_t)j * cs_c];
                mpfr_set_d(cr, dst->re, MPFR_RNDN);
                mpfr_set_d(ci, dst->im, MPFR_RNDN);
                z_mpfr_mul_scalar(out_r, out_i, beta, br, bi, cr, ci, t1, t2);
                dst->re = mpfr_get_d(out_r, MPFR_RNDN);
                dst->im = mpfr_get_d(out_i, MPFR_RNDN);
            }
        }
        mpfr_clear(br); mpfr_clear(bi);
        mpfr_clear(cr); mpfr_clear(ci);
        mpfr_clear(t1); mpfr_clear(t2);
        mpfr_clear(out_r); mpfr_clear(out_i);
        return 0;
    }

    if (!A || !B) return -1;
    size_t a_span = 0u, b_span = 0u;
    if (z_matrix_span_bytes(a_outer, a_inner, lda, &a_span) != 0 ||
        z_matrix_span_bytes(b_outer, b_inner, ldb, &b_span) != 0) {
        return -1;
    }
    if (z_matrices_overlap_strided(C, c_outer, c_inner, ldc, c_span,
                                   A, a_outer, a_inner, lda, a_span) ||
        z_matrices_overlap_strided(C, c_outer, c_inner, ldc, c_span,
                                   B, b_outer, b_inner, ldb, b_span)) {
        return -1;
    }

    int min_eal = 10000, max_eal = -10000;
    int min_ea  = 10000, max_ea  = -10000;
    int min_eb  = 10000, max_eb  = -10000;
    z_scan_complex_exp(alpha, &min_eal, &max_eal);
    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            z_scan_complex_exp(A[(size_t)i * rs_a + (size_t)k * cs_a], &min_ea, &max_ea);
        }
    }
    for (int k = 0; k < K; k++) {
        for (int j = 0; j < N; j++) {
            z_scan_complex_exp(B[(size_t)k * rs_b + (size_t)j * cs_b], &min_eb, &max_eb);
        }
    }

    int eff_prec = base_prec;
    int k_bits = (int)ceil(log2(2.0 * (double)K + 1.0)) + 128;
    /* Always size working precision for A @ B cancellation even when alpha is non-finite (±Inf). */
    if (max_ea >= min_ea && max_eb >= min_eb) {
        int dot_needed = (max_ea + max_eb) - (min_ea + min_eb - 106) + k_bits;
        if (dot_needed > 16384) dot_needed = 16384;
        if (dot_needed > eff_prec) eff_prec = dot_needed;
    }
    int have_span = 0;
    int e_min_all = 0, e_max_all = 0;
    if (max_ea >= min_ea && max_eb >= min_eb && max_eal >= min_eal) {
        int ab_max = max_ea + max_eb + max_eal;
        int ab_min = min_ea + min_eb + min_eal - 159;
        e_max_all = ab_max;
        e_min_all = ab_min;
        have_span = 1;
    }
    if (!beta_zero && max_ebe >= min_ebe && max_ec >= min_ec) {
        int bc_max = max_ebe + max_ec;
        int bc_min = min_ebe + min_ec - 106;
        if (!have_span) {
            e_max_all = bc_max;
            e_min_all = bc_min;
            have_span = 1;
        } else {
            if (bc_max > e_max_all) e_max_all = bc_max;
            if (bc_min < e_min_all) e_min_all = bc_min;
        }
    }
    if (have_span) {
        int needed = (e_max_all - e_min_all) + k_bits;
        if (needed > 16384) needed = 16384;
        if (needed > eff_prec) eff_prec = needed;
    }

    int conj_a = (trans_a == OZAKI_CONJ_TRANS);
    int conj_b = (trans_b == OZAKI_CONJ_TRANS);

    mpfr_t acc_r, acc_i, ar, ai, br, bi, prod, alr, ali, ber, bei, tot_r, tot_i, tmp1, tmp2, bc_r, bc_i, cr, ci;
    mpfr_init2(acc_r, (mpfr_prec_t)eff_prec);
    mpfr_init2(acc_i, (mpfr_prec_t)eff_prec);
    mpfr_init2(tot_r, (mpfr_prec_t)eff_prec);
    mpfr_init2(tot_i, (mpfr_prec_t)eff_prec);
    mpfr_init2(tmp1,  (mpfr_prec_t)eff_prec);
    mpfr_init2(tmp2,  (mpfr_prec_t)eff_prec);
    mpfr_init2(bc_r,  (mpfr_prec_t)eff_prec);
    mpfr_init2(bc_i,  (mpfr_prec_t)eff_prec);
    mpfr_init2(ar, 64);  mpfr_init2(ai, 64);
    mpfr_init2(br, 64);  mpfr_init2(bi, 64);
    mpfr_init2(alr, 64); mpfr_init2(ali, 64);
    mpfr_init2(ber, 64); mpfr_init2(bei, 64);
    mpfr_init2(cr, 64);  mpfr_init2(ci, 64);
    mpfr_init2(prod, 128);

    mpfr_set_d(alr, alpha.re, MPFR_RNDN);
    mpfr_set_d(ali, alpha.im, MPFR_RNDN);
    mpfr_set_d(ber, beta.re,  MPFR_RNDN);
    mpfr_set_d(bei, beta.im,  MPFR_RNDN);

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            mpfr_set_zero(acc_r, 1);
            mpfr_set_zero(acc_i, 1);
            for (int k = 0; k < K; k++) {
                ozaki_complex64_t av = A[(size_t)i * rs_a + (size_t)k * cs_a];
                ozaki_complex64_t bv = B[(size_t)k * rs_b + (size_t)j * cs_b];
                if (conj_a) av.im = -av.im;
                if (conj_b) bv.im = -bv.im;

                mpfr_set_d(ar, av.re, MPFR_RNDN);
                mpfr_set_d(ai, av.im, MPFR_RNDN);
                mpfr_set_d(br, bv.re, MPFR_RNDN);
                mpfr_set_d(bi, bv.im, MPFR_RNDN);

                /* acc_r += ar * br - ai * bi */
                mpfr_mul(prod, ar, br, MPFR_RNDN);
                mpfr_add(acc_r, acc_r, prod, MPFR_RNDN);
                mpfr_mul(prod, ai, bi, MPFR_RNDN);
                mpfr_sub(acc_r, acc_r, prod, MPFR_RNDN);

                /* acc_i += ar * bi + ai * br */
                mpfr_mul(prod, ar, bi, MPFR_RNDN);
                mpfr_add(acc_i, acc_i, prod, MPFR_RNDN);
                mpfr_mul(prod, ai, br, MPFR_RNDN);
                mpfr_add(acc_i, acc_i, prod, MPFR_RNDN);
            }

            /* tot = alpha * acc (pure-real/imag safe) */
            z_mpfr_mul_scalar(tot_r, tot_i, alpha, alr, ali, acc_r, acc_i, tmp1, tmp2);

            ozaki_complex64_t *dst = &C[(size_t)i * rs_c + (size_t)j * cs_c];
            if (!beta_zero) {
                mpfr_set_d(cr, dst->re, MPFR_RNDN);
                mpfr_set_d(ci, dst->im, MPFR_RNDN);
                z_mpfr_mul_scalar(bc_r, bc_i, beta, ber, bei, cr, ci, tmp1, tmp2);
                mpfr_add(tot_r, tot_r, bc_r, MPFR_RNDN);
                mpfr_add(tot_i, tot_i, bc_i, MPFR_RNDN);
            }

            dst->re = mpfr_get_d(tot_r, MPFR_RNDN);
            dst->im = mpfr_get_d(tot_i, MPFR_RNDN);
        }
    }

    mpfr_clear(acc_r); mpfr_clear(acc_i);
    mpfr_clear(tot_r); mpfr_clear(tot_i);
    mpfr_clear(tmp1);  mpfr_clear(tmp2);
    mpfr_clear(bc_r);  mpfr_clear(bc_i);
    mpfr_clear(ar);    mpfr_clear(ai);
    mpfr_clear(br);    mpfr_clear(bi);
    mpfr_clear(alr);   mpfr_clear(ali);
    mpfr_clear(ber);   mpfr_clear(bei);
    mpfr_clear(cr);    mpfr_clear(ci);
    mpfr_clear(prod);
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

static int z_check_finite_strided(
    int rows, int cols,
    const ozaki_complex64_t *mat, size_t rs, size_t cs)
{
    for (int i = 0; i < rows; i++) {
        size_t roff = (size_t)i * rs;
        for (int j = 0; j < cols; j++) {
            ozaki_complex64_t v = mat[roff + (size_t)j * cs];
            if (!isfinite(v.re) || !isfinite(v.im)) {
                return -1;
            }
        }
    }
    return 0;
}

static int32_t z_fast_shift_vector(
    int K, const ozaki_complex64_t *x, size_t stride, double log2_budget)
{
    double amax = 0.0;
    for (int k = 0; k < K; k++) {
        ozaki_complex64_t v = x[(size_t)k * stride];
        double ar = fabs(v.re);
        double ai = fabs(v.im);
        if (ar > amax) amax = ar;
        if (ai > amax) amax = ai;
    }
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
    if (!alpha_sh || !beta_sh || !Au8 || !Bu8 || !U) {
        free(alpha_sh); free(beta_sh); free(Au8); free(Bu8); free(U);
        return -2;
    }

    for (int i = 0; i < M; i++) {
        size_t roff = (size_t)i * rs_a;
        double rmax = 0.0;
        for (int k = 0; k < K; k++) {
            ozaki_complex64_t v = A[roff + (size_t)k * cs_a];
            double ar = fabs(v.re), ai = fabs(v.im);
            if (ar > rmax) rmax = ar;
            if (ai > rmax) rmax = ai;
        }
        if (rmax > 0.0) {
            int ea = 0;
            (void)frexp(rmax, &ea);
            alpha_sh[i] = 6 - ea; /* max(|re|,|im|) * 2^alpha_sh in [32, 64) -> hypot <= 91 <= 128 */
            for (int k = 0; k < K; k++) {
                Au8[(size_t)i * (size_t)K + (size_t)k] =
                    z_accu_ceil_hypot(A[roff + (size_t)k * cs_a], alpha_sh[i]);
            }
        }
    }

    for (int j = 0; j < N; j++) {
        size_t coff = (size_t)j * cs_b;
        double cmax = 0.0;
        for (int k = 0; k < K; k++) {
            ozaki_complex64_t v = B[(size_t)k * rs_b + coff];
            double ar = fabs(v.re), ai = fabs(v.im);
            if (ar > cmax) cmax = ar;
            if (ai > cmax) cmax = ai;
        }
        if (cmax > 0.0) {
            int eb = 0;
            (void)frexp(cmax, &eb);
            beta_sh[j] = 6 - eb;
            for (int k = 0; k < K; k++) {
                Bu8[(size_t)j * (size_t)K + (size_t)k] =
                    z_accu_ceil_hypot(B[(size_t)k * rs_b + coff], beta_sh[j]);
            }
        }
    }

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
    free(alpha_sh); free(beta_sh); free(Au8); free(Bu8); free(U);
    return 0;
}

static int z_trim_limbs(const uint16_t *a, int n) {
    while (n > 0 && a[n - 1] == 0u) n--;
    return n;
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
    return z_trim_limbs(dst, n - whole);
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

static void z_limbs_mul_u16(const uint16_t *a, int na, uint16_t k, uint16_t *out, int *nout) {
    if (na == 0 || k == 0u) {
        *nout = 0;
        return;
    }
    uint32_t carry = 0u;
    int i = 0;
    for (; i < na && i < OZAKI_MAX_LIMBS; i++) {
        uint32_t prod = (uint32_t)a[i] * (uint32_t)k + carry;
        out[i] = (uint16_t)(prod & 0xFFFFu);
        carry = prod >> 16;
    }
    if (carry != 0u && i < OZAKI_MAX_LIMBS) {
        out[i++] = (uint16_t)carry;
    }
    *nout = z_trim_limbs(out, i);
}

static void z_crt_reconstruct_integer(
    const ozaki_moduli_table_t *tbl,
    const uint8_t *res,
    ozaki_crt_mode_t crt_mode,
    int *out_sign,
    uint16_t *out_mag,
    int *out_nmag)
{
    uint16_t Y[OZAKI_MAX_LIMBS];
    int nY = 0;
    memset(Y, 0, sizeof(Y));
    memset(out_mag, 0, (size_t)OZAKI_MAX_LIMBS * sizeof(uint16_t));

    if (crt_mode == OZAKI_CRT_EXACT_INT) {
        for (int t = 0; t < tbl->s; t++) {
            if (res[t] == 0u) continue;
            uint16_t term[OZAKI_MAX_LIMBS];
            int nterm = 0;
            z_limbs_mul_u16(tbl->Mi_yi_limbs[t], tbl->Mi_yi_nlimbs[t], (uint16_t)res[t], term, &nterm);
            ozaki_limbs_add(Y, nY, term, nterm, Y, &nY);
        }
        uint16_t multM[16][OZAKI_MAX_LIMBS];
        int nMult[16];
        memcpy(multM[0], tbl->M_limbs, (size_t)tbl->M_nlimbs * sizeof(uint16_t));
        nMult[0] = tbl->M_nlimbs;
        int top_b = 0;
        while (top_b < 15 && ozaki_limbs_cmp(multM[top_b], nMult[top_b], Y, nY) < 0) {
            ozaki_limbs_add(multM[top_b], nMult[top_b], multM[top_b], nMult[top_b],
                            multM[top_b + 1], &nMult[top_b + 1]);
            top_b++;
        }
        for (int b = top_b; b >= 0; b--) {
            if (ozaki_limbs_cmp(Y, nY, multM[b], nMult[b]) >= 0) {
                ozaki_limbs_sub(Y, nY, multM[b], nMult[b], Y, &nY);
            }
        }
        if (ozaki_limbs_cmp(Y, nY, tbl->M_half_limbs, tbl->M_half_nlimbs) > 0) {
            *out_sign = 1;
            ozaki_limbs_sub(tbl->M_limbs, tbl->M_nlimbs, Y, nY, out_mag, out_nmag);
        } else {
            *out_sign = 0;
            *out_nmag = nY;
            for (int i = 0; i < nY; i++) out_mag[i] = Y[i];
        }
        if (*out_nmag == 0) *out_sign = 0;
        return;
    }

    if ((crt_mode == OZAKI_CRT_FIXED_MOD1_96 && ozaki_fixed_mod1_is_exact_safe(tbl, 3)) ||
        (crt_mode == OZAKI_CRT_FIXED_MOD1_128 && ozaki_fixed_mod1_is_exact_safe(tbl, 4))) {
        int words = (crt_mode == OZAKI_CRT_FIXED_MOD1_96) ? 3 : 4;
        uint32_t acc[4] = {0u, 0u, 0u, 0u};
        for (int t = 0; t < tbl->s; t++) {
            uint64_t ct = (uint64_t)res[t];
            if (ct == 0ULL) continue;
            const uint32_t *w = (words == 3) ? tbl->fixed96_w[t] : tbl->fixed128_w[t];
            uint64_t carry = 0ULL;
            for (int i = 0; i < words; i++) {
                uint64_t prod = (uint64_t)acc[i] + ct * (uint64_t)w[i] + carry;
                acc[i] = (uint32_t)(prod & 0xFFFFFFFFULL);
                carry = prod >> 32;
            }
        }
        int sign = ((acc[words - 1] >> 31) != 0u) ? 1 : 0;
        if (sign) {
            uint64_t borrow = 0ULL;
            for (int i = 0; i < words; i++) {
                uint64_t v = (uint64_t)acc[i] + borrow;
                acc[i] = (uint32_t)((0x100000000ULL - v) & 0xFFFFFFFFULL);
                borrow = (v != 0ULL) ? 1ULL : 0ULL;
            }
        }
        uint16_t abs_u16[8];
        for (int i = 0; i < words; i++) {
            abs_u16[2 * i]     = (uint16_t)(acc[i] & 0xFFFFu);
            abs_u16[2 * i + 1] = (uint16_t)(acc[i] >> 16);
        }
        int n_abs = z_trim_limbs(abs_u16, words * 2);
        uint16_t prod_limbs[OZAKI_MAX_LIMBS * 2];
        int nprod = 0;
        ozaki_limbs_mul(abs_u16, n_abs, tbl->M_limbs, tbl->M_nlimbs, prod_limbs, &nprod);

        int frac_limbs = words * 2;
        int n_int = 0;
        if (nprod > frac_limbs) {
            n_int = nprod - frac_limbs;
            if (n_int > OZAKI_MAX_LIMBS) n_int = OZAKI_MAX_LIMBS;
            for (int i = 0; i < n_int; i++) out_mag[i] = prod_limbs[frac_limbs + i];
        }
        uint32_t half_bit = ((frac_limbs - 1) < nprod)
            ? ((uint32_t)(prod_limbs[frac_limbs - 1] >> 15) & 1u) : 0u;
        uint32_t low_sticky = (((frac_limbs - 1) < nprod) &&
            ((prod_limbs[frac_limbs - 1] & 0x7FFFu) != 0u)) ? 1u : 0u;
        if (!low_sticky) {
            int lim = (frac_limbs - 1 < nprod) ? (frac_limbs - 1) : nprod;
            for (int i = 0; i < lim; i++) {
                if (prod_limbs[i] != 0u) {
                    low_sticky = 1u;
                    break;
                }
            }
        }
        uint32_t int_lsb = (n_int > 0) ? ((uint32_t)out_mag[0] & 1u) : 0u;
        if (half_bit && (low_sticky || int_lsb)) {
            uint32_t carry = 1u;
            for (int i = 0; i < n_int; i++) {
                uint32_t v = (uint32_t)out_mag[i] + carry;
                out_mag[i] = (uint16_t)(v & 0xFFFFu);
                carry = v >> 16;
                if (!carry) break;
            }
            if (carry && n_int < OZAKI_MAX_LIMBS) out_mag[n_int++] = (uint16_t)carry;
        }
        n_int = z_trim_limbs(out_mag, n_int);
        *out_nmag = n_int;
        *out_sign = (n_int == 0) ? 0 : sign;
        return;
    }

    /* Default universal exact LIMB16 CRT */
    float f_approx = 0.0f;
    for (int t = 0; t < tbl->s; t++) {
        uint8_t ct = res[t];
        if (ct == 0u) continue;
        uint16_t term[OZAKI_MAX_LIMBS];
        int nterm = 0;
        z_limbs_mul_u16(tbl->Mi_yi_limbs[t], tbl->Mi_yi_nlimbs[t], (uint16_t)ct, term, &nterm);
        ozaki_limbs_add(Y, nY, term, nterm, Y, &nY);
        f_approx += (float)ct * tbl->q_weight_f32[t];
    }
    int q = (int)floorf(f_approx + 0.5f);
    if (q < 0) q = 0;

    uint16_t Q[OZAKI_MAX_LIMBS];
    int nQ = 0;
    z_limbs_mul_u16(tbl->M_limbs, tbl->M_nlimbs, (uint16_t)q, Q, &nQ);

    int sign = 0;
    int nmag = 0;
    if (ozaki_limbs_cmp(Y, nY, Q, nQ) >= 0) {
        sign = 0;
        ozaki_limbs_sub(Y, nY, Q, nQ, out_mag, &nmag);
    } else {
        sign = 1;
        ozaki_limbs_sub(Q, nQ, Y, nY, out_mag, &nmag);
    }
    if (ozaki_limbs_cmp(out_mag, nmag, tbl->M_half_limbs, tbl->M_half_nlimbs) > 0) {
        ozaki_limbs_sub(tbl->M_limbs, tbl->M_nlimbs, out_mag, nmag, out_mag, &nmag);
        sign ^= 1;
    }
    *out_nmag = nmag;
    *out_sign = (nmag == 0) ? 0 : sign;
}

static inline ozaki_u32pair_t z_u32pair_neg(ozaki_u32pair_t p) {
    p.hi ^= 0x80000000u;
    return p;
}

static void z_apply_beta_soft(
    ozaki_u32pair_t p_re, ozaki_u32pair_t p_im,
    ozaki_complex64_t beta,
    ozaki_complex64_t *dst)
{
    if (beta.re == 0.0 && beta.im == 0.0) {
        dst->re = ozaki_u32pair_to_f64(p_re);
        dst->im = ozaki_u32pair_to_f64(p_im);
        return;
    }
    ozaki_u32pair_t c0_re = ozaki_f64_to_u32pair(dst->re);
    ozaki_u32pair_t c0_im = ozaki_f64_to_u32pair(dst->im);
    ozaki_u32pair_t out_re, out_im;

    if (beta.im == 0.0) {
        if (beta.re == 1.0) {
            out_re = ozaki_soft_f64_add(p_re, c0_re);
            out_im = ozaki_soft_f64_add(p_im, c0_im);
        } else if (beta.re == -1.0) {
            out_re = ozaki_soft_f64_add(p_re, z_u32pair_neg(c0_re));
            out_im = ozaki_soft_f64_add(p_im, z_u32pair_neg(c0_im));
        } else {
            ozaki_u32pair_t br = ozaki_f64_to_u32pair(beta.re);
            out_re = ozaki_soft_f64_add(p_re, ozaki_soft_f64_mul(br, c0_re));
            out_im = ozaki_soft_f64_add(p_im, ozaki_soft_f64_mul(br, c0_im));
        }
    } else {
        ozaki_u32pair_t br = ozaki_f64_to_u32pair(beta.re);
        ozaki_u32pair_t bi = ozaki_f64_to_u32pair(beta.im);
        ozaki_u32pair_t d_re = ozaki_soft_f64_add(
            ozaki_soft_f64_mul(br, c0_re),
            z_u32pair_neg(ozaki_soft_f64_mul(bi, c0_im)));
        ozaki_u32pair_t d_im = ozaki_soft_f64_add(
            ozaki_soft_f64_mul(br, c0_im),
            ozaki_soft_f64_mul(bi, c0_re));
        out_re = ozaki_soft_f64_add(p_re, d_re);
        out_im = ozaki_soft_f64_add(p_im, d_im);
    }

    dst->re = ozaki_u32pair_to_f64(out_re);
    dst->im = ozaki_u32pair_to_f64(out_im);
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
    if (!oz_z_valid_order(order) || !oz_z_valid_trans(trans_a) || !oz_z_valid_trans(trans_b) ||
        M < 0 || N < 0 || K < 0 || s < 1 || s > OZAKI_Z2M_MAX_MODULI || k_block_size < 0 ||
        (scale_mode != OZAKI_SCALE_FAST && scale_mode != OZAKI_SCALE_ACCU) ||
        (crt_mode < OZAKI_CRT_EXACT_INT || crt_mode > OZAKI_CRT_FIXED_MOD1_128)) {
        return -1;
    }
    if (!isfinite(alpha.re) || !isfinite(alpha.im) || !isfinite(beta.re) || !isfinite(beta.im)) {
        return -1;
    }
    if (M == 0 || N == 0) {
        return 0;
    }

    int alpha_zero = (alpha.re == 0.0 && alpha.im == 0.0);
    int beta_zero  = (beta.re == 0.0 && beta.im == 0.0);
    int need_ab = (!alpha_zero && K > 0);
    size_t rs_a = 0, cs_a = 0, rs_b = 0, cs_b = 0, rs_c = 0, cs_c = 0;
    if (oz_z_compute_strides(order, trans_a, trans_b, M, N, K, lda, ldb, ldc,
                             &rs_a, &cs_a, &rs_b, &cs_b, &rs_c, &cs_c, need_ab) != 0) {
        return -1;
    }
    if (!C) return -1;

    if (!need_ab) {
        if (beta_zero) {
            oz_z_scale_c(order, M, N, beta, C, ldc);
            return 0;
        }
        if (z_check_finite_strided(M, N, C, rs_c, cs_c) != 0) {
            return -1;
        }
        if (beta.re == 1.0 && beta.im == 0.0) {
            return 0;
        }
        ozaki_u32pair_t br = ozaki_f64_to_u32pair(beta.re);
        ozaki_u32pair_t bi = ozaki_f64_to_u32pair(beta.im);
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                ozaki_complex64_t *dst = &C[(size_t)i * rs_c + (size_t)j * cs_c];
                ozaki_u32pair_t c0_re = ozaki_f64_to_u32pair(dst->re);
                ozaki_u32pair_t c0_im = ozaki_f64_to_u32pair(dst->im);
                ozaki_u32pair_t out_re, out_im;
                if (beta.im == 0.0) {
                    if (beta.re == -1.0) {
                        out_re = z_u32pair_neg(c0_re);
                        out_im = z_u32pair_neg(c0_im);
                    } else {
                        out_re = ozaki_soft_f64_mul(br, c0_re);
                        out_im = ozaki_soft_f64_mul(br, c0_im);
                    }
                } else if (beta.re == 0.0) {
                    out_re = z_u32pair_neg(ozaki_soft_f64_mul(bi, c0_im));
                    out_im = ozaki_soft_f64_mul(bi, c0_re);
                } else {
                    out_re = ozaki_soft_f64_add(
                        ozaki_soft_f64_mul(br, c0_re),
                        z_u32pair_neg(ozaki_soft_f64_mul(bi, c0_im)));
                    out_im = ozaki_soft_f64_add(
                        ozaki_soft_f64_mul(br, c0_im),
                        ozaki_soft_f64_mul(bi, c0_re));
                }
                dst->re = ozaki_u32pair_to_f64(out_re);
                dst->im = ozaki_u32pair_to_f64(out_im);
            }
        }
        return 0;
    }

    if (!A || !B) return -1;

    int a_outer = 0, a_inner = 0, b_outer = 0, b_inner = 0, c_outer = 0, c_inner = 0;
    z_physical_dims(order, trans_a, trans_b, M, N, K,
                    &a_outer, &a_inner, &b_outer, &b_inner, &c_outer, &c_inner);
    size_t a_span = 0u, b_span = 0u, c_span = 0u;
    if (z_matrix_span_bytes(a_outer, a_inner, lda, &a_span) != 0 ||
        z_matrix_span_bytes(b_outer, b_inner, ldb, &b_span) != 0 ||
        z_matrix_span_bytes(c_outer, c_inner, ldc, &c_span) != 0) {
        return -1;
    }
    if (z_matrices_overlap_strided(C, c_outer, c_inner, ldc, c_span,
                                   A, a_outer, a_inner, lda, a_span) ||
        z_matrices_overlap_strided(C, c_outer, c_inner, ldc, c_span,
                                   B, b_outer, b_inner, ldb, b_span)) {
        return -1;
    }

    /* Pre-write finiteness contract: leave C 100% untouched on any non-finite active input. */
    if (z_check_finite_strided(M, K, A, rs_a, cs_a) != 0 ||
        z_check_finite_strided(K, N, B, rs_b, cs_b) != 0 ||
        (!beta_zero && z_check_finite_strided(M, N, C, rs_c, cs_c) != 0)) {
        return -1;
    }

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

    int k_block = (k_block_size > 0) ? k_block_size : 65536;
    if (k_block > OZ_Z_CPU_MAX_SAFE_K_BLOCK) {
        k_block = OZ_Z_CPU_MAX_SAFE_K_BLOCK;
    }

    size_t planes = (size_t)(2 * s);
    size_t m_sz = (size_t)M;
    size_t n_sz = (size_t)N;
    size_t k_sz = (size_t)K;
    if (m_sz > SIZE_MAX / k_sz || planes > SIZE_MAX / (m_sz * k_sz) ||
        n_sz > SIZE_MAX / k_sz || planes > SIZE_MAX / (n_sz * k_sz) ||
        m_sz > SIZE_MAX / n_sz || planes > SIZE_MAX / (m_sz * n_sz)) {
        return -2;
    }
    int32_t *mu    = (int32_t *)calloc(m_sz, sizeof(int32_t));
    int32_t *nu    = (int32_t *)calloc(n_sz, sizeof(int32_t));
    int8_t  *A_mod = (int8_t *)calloc(planes * m_sz * k_sz, sizeof(int8_t));
    int8_t  *B_mod = (int8_t *)calloc(planes * n_sz * k_sz, sizeof(int8_t));
    uint8_t *C_rem = (uint8_t *)calloc(planes * m_sz * n_sz, sizeof(uint8_t));
    if (!mu || !nu || !A_mod || !B_mod || !C_rem) {
        free(mu); free(nu); free(A_mod); free(B_mod); free(C_rem);
        return -2;
    }

    rc = z_compute_shifts_strided_finite(M, N, K, A, rs_a, cs_a, B, rs_b, cs_b,
                                         &ztbl.crt_table, scale_mode, mu, nu);
    if (rc != 0) {
        free(mu); free(nu); free(A_mod); free(B_mod); free(C_rem);
        return rc;
    }

    int conj_a = (trans_a == OZAKI_CONJ_TRANS);
    int conj_b = (trans_b == OZAKI_CONJ_TRANS);

    /* Encode A into 2*s centered int8_t planes via Gaussian-CRT isomorphism:
     *   plane 2*t   = center((a_r + r_t * a_i) mod m_t)
     *   plane 2*t+1 = center((a_r - r_t * a_i) mod m_t) */
    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            ozaki_complex64_t av = A[(size_t)i * rs_a + (size_t)k * cs_a];
            if (conj_a) av.im = -av.im;
            int8_t ar_c[OZAKI_Z2M_MAX_MODULI];
            int8_t ai_c[OZAKI_Z2M_MAX_MODULI];
            if (ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(av.re), mu[i], s, ztbl.m,
                                          ar_c, NULL, NULL, NULL) != 0 ||
                ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(av.im), mu[i], s, ztbl.m,
                                          ai_c, NULL, NULL, NULL) != 0) {
                free(mu); free(nu); free(A_mod); free(B_mod); free(C_rem);
                return -1;
            }
            for (int t = 0; t < s; t++) {
                uint32_t mt = (uint32_t)ztbl.m[t];
                uint32_t rt = (uint32_t)ztbl.r[t];
                uint32_t ar_u = (ar_c[t] < 0) ? (uint32_t)((int32_t)ar_c[t] + (int32_t)mt) : (uint32_t)ar_c[t];
                uint32_t ai_u = (ai_c[t] < 0) ? (uint32_t)((int32_t)ai_c[t] + (int32_t)mt) : (uint32_t)ai_c[t];
                uint32_t rai  = (rt * ai_u) % mt;
                uint32_t up   = ar_u + rai;
                if (up >= mt) up -= mt;
                uint32_t um   = (ar_u >= rai) ? (ar_u - rai) : (ar_u + mt - rai);
                size_t dst_off = (size_t)i * (size_t)K + (size_t)k;
                A_mod[(size_t)(2 * t)     * (size_t)M * (size_t)K + dst_off] =
                    ozaki_center_mod_u8((uint8_t)up, (uint16_t)mt);
                A_mod[(size_t)(2 * t + 1) * (size_t)M * (size_t)K + dst_off] =
                    ozaki_center_mod_u8((uint8_t)um, (uint16_t)mt);
            }
        }
    }

    /* Encode B into 2*s centered int8_t planes [2*s, N, K] */
    for (int j = 0; j < N; j++) {
        for (int k = 0; k < K; k++) {
            ozaki_complex64_t bv = B[(size_t)k * rs_b + (size_t)j * cs_b];
            if (conj_b) bv.im = -bv.im;
            int8_t br_c[OZAKI_Z2M_MAX_MODULI];
            int8_t bi_c[OZAKI_Z2M_MAX_MODULI];
            if (ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(bv.re), nu[j], s, ztbl.m,
                                          br_c, NULL, NULL, NULL) != 0 ||
                ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(bv.im), nu[j], s, ztbl.m,
                                          bi_c, NULL, NULL, NULL) != 0) {
                free(mu); free(nu); free(A_mod); free(B_mod); free(C_rem);
                return -1;
            }
            for (int t = 0; t < s; t++) {
                uint32_t mt = (uint32_t)ztbl.m[t];
                uint32_t rt = (uint32_t)ztbl.r[t];
                uint32_t br_u = (br_c[t] < 0) ? (uint32_t)((int32_t)br_c[t] + (int32_t)mt) : (uint32_t)br_c[t];
                uint32_t bi_u = (bi_c[t] < 0) ? (uint32_t)((int32_t)bi_c[t] + (int32_t)mt) : (uint32_t)bi_c[t];
                uint32_t rbi  = (rt * bi_u) % mt;
                uint32_t up   = br_u + rbi;
                if (up >= mt) up -= mt;
                uint32_t um   = (br_u >= rbi) ? (br_u - rbi) : (br_u + mt - rbi);
                size_t dst_off = (size_t)j * (size_t)K + (size_t)k;
                B_mod[(size_t)(2 * t)     * (size_t)N * (size_t)K + dst_off] =
                    ozaki_center_mod_u8((uint8_t)up, (uint16_t)mt);
                B_mod[(size_t)(2 * t + 1) * (size_t)N * (size_t)K + dst_off] =
                    ozaki_center_mod_u8((uint8_t)um, (uint16_t)mt);
            }
        }
    }

    /* 2*s modular INT8 GEMMs with K-blocking and Barrett reduction */
    for (int p_idx = 0; p_idx < 2 * s; p_idx++) {
        int t = p_idx >> 1;
        uint16_t mt = ztbl.m[t];
        uint64_t recip = ztbl.crt_table.barrett_recip[t];
        const int8_t *Ap = &A_mod[(size_t)p_idx * (size_t)M * (size_t)K];
        const int8_t *Bp = &B_mod[(size_t)p_idx * (size_t)N * (size_t)K];
        uint8_t *Cp      = &C_rem[(size_t)p_idx * (size_t)M * (size_t)N];

        for (int i = 0; i < M; i++) {
            const int8_t *arow = &Ap[(size_t)i * (size_t)K];
            for (int j = 0; j < N; j++) {
                const int8_t *bcol = &Bp[(size_t)j * (size_t)K];
                int32_t block_sum = 0;
                int32_t total_rem = 0;
                for (int k = 0; k < K; k++) {
                    block_sum += (int32_t)arow[k] * (int32_t)bcol[k];
                    if (((k + 1) % k_block) == 0 || (k + 1) == K) {
                        uint8_t br = ozaki_barrett_mod_i32(block_sum, mt, recip);
                        total_rem = (int32_t)ozaki_barrett_mod_i32(total_rem + (int32_t)br, mt, recip);
                        block_sum = 0;
                    }
                }
                Cp[(size_t)i * (size_t)N + (size_t)j] = (uint8_t)total_rem;
            }
        }
    }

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
                uint32_t cp = (uint32_t)C_rem[(size_t)(2 * t)     * mn_stride + elem];
                uint32_t cm = (uint32_t)C_rem[(size_t)(2 * t + 1) * mn_stride + elem];
                cr[t] = (uint8_t)(((uint32_t)ztbl.inv2[t]  * (cp + cm)) % mt);
                ci[t] = (uint8_t)(((uint32_t)ztbl.inv2r[t] * (cp + mt - cm)) % mt);
            }

            int sign_r = 0, nmag_r = 0;
            int sign_i = 0, nmag_i = 0;
            uint16_t mag_r[OZAKI_MAX_LIMBS];
            uint16_t mag_i[OZAKI_MAX_LIMBS];
            z_crt_reconstruct_integer(&ztbl.crt_table, cr, crt_mode, &sign_r, mag_r, &nmag_r);
            z_crt_reconstruct_integer(&ztbl.crt_table, ci, crt_mode, &sign_i, mag_i, &nmag_i);

            int64_t scale = -((int64_t)mu[i] + (int64_t)nu[j]);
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

            ozaki_complex64_t *dst = &C[(size_t)i * rs_c + (size_t)j * cs_c];
            z_apply_beta_soft(p_re, p_im, beta, dst);
        }
    }

    free(mu); free(nu); free(A_mod); free(B_mod); free(C_rem);
    return 0;
}
