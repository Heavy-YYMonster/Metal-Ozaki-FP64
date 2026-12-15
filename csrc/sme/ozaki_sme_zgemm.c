#include "ozaki_sme_complex.h"
#include "../ozaki_blas_layout.h"

/* Pack each physical stride-1 column into real and imaginary planes.
 * A third plane holds the optional 3M sum. */
#if OZAKI_SME_HAVE_GCD_NEON
static inline bool parallel_plane(size_t rows, size_t cols) {
    return rows * cols >= 65536u && cols >= 16u;
}

enum { PLANE_PARTITIONS = 8 };
_Static_assert(PLANE_PARTITIONS <= SME_ALL_TEAM_MAX, "plane scan buffers too small");

static inline size_t plane_chunk(size_t count, size_t minimum) {
    const size_t chunk = (count + PLANE_PARTITIONS - 1u) / PLANE_PARTITIONS;
    return chunk < minimum ? minimum : chunk;
}

/* Each partition records separate maxima. The GCD deinterleave fallback
 * uses at most eight chunks. A scan of prepacked planes falls back to
 * the serial caller instead, preserving its original summation schedule. */
typedef void (^plane_scan)(size_t, size_t, double *, double *, unsigned char *);

static bool scan_planes(size_t count, bool use_gcd, plane_scan scan,
                        double *max_re, double *max_im, bool *all_finite) {
    double real[SME_ALL_TEAM_MAX] = {0}, imag[SME_ALL_TEAM_MAX] = {0};
    unsigned char valid[SME_ALL_TEAM_MAX];
    memset(valid, 1, sizeof(valid));
    double *re = real, *im = imag;
    unsigned char *ok = valid;
    if (!sme_apply_team(SME_ALL_TEAM_MAX, ^(int tid, int nt) {
            const sme_range r = sme_partition(count, tid, nt);
            if (r.first < r.end) scan(r.first, r.end, &re[tid], &im[tid], &ok[tid]);
        })) {
        if (!use_gcd) return false;
        const size_t chunk = plane_chunk(count, 32);
        ozaki_cpu_dispatch_owned((count + chunk - 1) / chunk, ^(size_t i) {
            scan(i * chunk, z_min_sz(count, (i + 1) * chunk), &re[i], &im[i], &ok[i]);
        });
    }

    double mre = 0.0, mim = 0.0;
    bool finite = true;
    for (int t = 0; t < SME_ALL_TEAM_MAX; ++t) {
        if (real[t] > mre) mre = real[t];
        if (imag[t] > mim) mim = imag[t];
        if (!valid[t]) finite = false;
    }
    *max_re = mre;
    *max_im = mim;
    *all_finite = finite;
    return true;
}

static void deinterleave_contiguous_range(
    size_t o0, size_t o1, size_t in_sz, size_t ld_sz, size_t pld_sz,
    const ozaki_complex64_t *src, double im_sign,
    double *out_re, double *out_im, double *out_sum_opt,
    double *out_mre, double *out_mim, unsigned char *out_fin) {
    const float64x2_t vsign = vdupq_n_f64(im_sign);
    const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    float64x2_t vmax_r = vdupq_n_f64(0.0);
    float64x2_t vmax_i = vdupq_n_f64(0.0);
    uint64x2_t bad = vdupq_n_u64(0ULL);
    double mre = 0.0, mim = 0.0;
    bool fin = true;
    for (size_t o = o0; o < o1; ++o) {
        const ozaki_complex64_t *sc = src + o * ld_sz;
        double *dr = out_re + o * pld_sz;
        double *di = out_im + o * pld_sz;
        double *ds = out_sum_opt ? (out_sum_opt + o * pld_sz) : NULL;
        size_t i = 0;
        for (; i + 1u < in_sz; i += 2u) {
            const float64x2x2_t z = vld2q_f64((const double *)(sc + i));
            const float64x2_t vr = z.val[0];
            const float64x2_t vi = vmulq_f64(z.val[1], vsign);
            vst1q_f64(dr + i, vr);
            vst1q_f64(di + i, vi);
            if (ds) vst1q_f64(ds + i, vaddq_f64(vr, vi));
            vmax_r = vmaxnmq_f64(vmax_r, vabsq_f64(vr));
            vmax_i = vmaxnmq_f64(vmax_i, vabsq_f64(vi));
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(vr), exp_mask), exp_mask));
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(vi), exp_mask), exp_mask));
        }
        if (i < in_sz) {
            const double r = sc[i].re;
            const double im = sc[i].im * im_sign;
            dr[i] = r;
            di[i] = im;
            if (ds) ds[i] = r + im;
            if (!isfinite(r) || !isfinite(im)) fin = false;
            const double ar = fabs(r), ai = fabs(im);
            if (ar > mre) mre = ar;
            if (ai > mim) mim = ai;
        }
    }
    if ((vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1)) != 0ULL) fin = false;
    const double lr = vmaxnmvq_f64(vmax_r);
    const double li = vmaxnmvq_f64(vmax_i);
    if (lr > mre) mre = lr;
    if (li > mim) mim = li;
    *out_mre = mre;
    *out_mim = mim;
    *out_fin = fin ? 1u : 0u;
}

static void reinterleave_contiguous_range(
    size_t o0, size_t o1, size_t in_sz, size_t ld_sz, size_t pld_sz,
    const double *in_re, const double *in_im, ozaki_complex64_t *dst) {
    for (size_t o = o0; o < o1; ++o) {
        const double *sr = in_re + o * pld_sz;
        const double *si = in_im + o * pld_sz;
        ozaki_complex64_t *dc = dst + o * ld_sz;
        size_t i = 0;
        for (; i + 1u < in_sz; i += 2u) {
            float64x2x2_t z;
            z.val[0] = vld1q_f64(sr + i);
            z.val[1] = vld1q_f64(si + i);
            vst2q_f64((double *)(dc + i), z);
        }
        if (i < in_sz) {
            dc[i].re = sr[i];
            dc[i].im = si[i];
        }
    }
}

#endif

static void reinterleave_strided_planar(
    int inner, int outer, const double *in_re, const double *in_im, int planar_ld,
    ozaki_complex64_t *dst, int ld) {
    const size_t in_sz = (size_t)inner;
    const size_t out_sz = (size_t)outer;
    const size_t ld_sz = (size_t)ld;
    const size_t pld_sz = (size_t)planar_ld;
#if OZAKI_SME_HAVE_GCD_NEON
    sme_each_range(out_sz, parallel_plane(in_sz, out_sz), plane_chunk(out_sz, 16),
                   ^(size_t first, size_t end) {
        reinterleave_contiguous_range(first, end, in_sz, ld_sz, pld_sz, in_re, in_im, dst);
    });
#else
    for (size_t o = 0; o < out_sz; ++o) {
        const double *sr = in_re + o * pld_sz;
        const double *si = in_im + o * pld_sz;
        ozaki_complex64_t *dc = dst + o * ld_sz;
        for (size_t i = 0; i < in_sz; ++i) {
            dc[i].re = sr[i];
            dc[i].im = si[i];
        }
    }
#endif
}

static void deinterleave_strided_planar(
    int inner, int outer,
    const ozaki_complex64_t *src, int ld, bool conj,
    double *out_re, double *out_im, double *out_sum_opt, int planar_ld,
    double *out_max_re, double *out_max_im, bool *out_all_finite) {
    const double im_sign = conj ? -1.0 : 1.0;
    const size_t in_sz = (size_t)inner;
    const size_t out_sz = (size_t)outer;
    const size_t ld_sz = (size_t)ld;
    const size_t pld_sz = (size_t)planar_ld;

#if OZAKI_SME_HAVE_GCD_NEON
    if (parallel_plane(in_sz, out_sz)) {
        scan_planes(out_sz, true, ^(size_t first, size_t end, double *mr, double *mi, unsigned char *ok) {
            deinterleave_contiguous_range(first, end, in_sz, ld_sz, pld_sz, src, im_sign,
                                          out_re, out_im, out_sum_opt, mr, mi, ok);
        }, out_max_re, out_max_im, out_all_finite);
        return;
    }
    unsigned char fin_b = 1u;
    deinterleave_contiguous_range(
        0u, out_sz, in_sz, ld_sz, pld_sz, src, im_sign, out_re, out_im, out_sum_opt,
        out_max_re, out_max_im, &fin_b);
    *out_all_finite = (fin_b != 0u);
    return;
#else
    double mre = 0.0, mim = 0.0;
    bool fin = true;
    for (size_t o = 0; o < out_sz; ++o) {
        const ozaki_complex64_t *sc = src + o * ld_sz;
        double *dr = out_re + o * pld_sz;
        double *di = out_im + o * pld_sz;
        double *ds = out_sum_opt ? (out_sum_opt + o * pld_sz) : NULL;
        for (size_t i = 0; i < in_sz; ++i) {
            const double r = sc[i].re;
            const double im = sc[i].im * im_sign;
            dr[i] = r;
            di[i] = im;
            if (ds) ds[i] = r + im;
            if (!isfinite(r) || !isfinite(im)) fin = false;
            const double ar = fabs(r), ai = fabs(im);
            if (ar > mre) mre = ar;
            if (ai > mim) mim = ai;
        }
    }
    *out_max_re = mre;
    *out_max_im = mim;
    *out_all_finite = fin;
#endif
}

void deinterleave_contiguous_planar(
    int inner, int outer,
    const ozaki_complex64_t *src, int ld, bool conj,
    double *out_re, double *out_im, double *out_sum_opt,
    double *out_max_re, double *out_max_im, bool *out_all_finite) {
    deinterleave_strided_planar(
        inner, outer, src, ld, conj, out_re, out_im, out_sum_opt, inner,
        out_max_re, out_max_im, out_all_finite);
}

#if OZAKI_SME_HAVE_GCD_NEON
static void zgemm_epilogue_write_range(
    size_t j0, size_t j1, size_t m_sz,
    const double *Pr, const double *Pi, const double *T2_3m,
    ozaki_complex64_t alpha, ozaki_complex64_t beta,
    ozaki_complex64_t *C, size_t c_row_stride, size_t c_col_stride) {
    const bool is_3m = (T2_3m != NULL);
    const bool beta_zero = (beta.re == 0.0 && beta.im == 0.0);
    const bool fast_neg1_one =
        (alpha.re == -1.0 && alpha.im == 0.0 && beta.re == 1.0 && beta.im == 0.0);
    const bool fast_one_zero =
        (alpha.re == 1.0 && alpha.im == 0.0 && beta_zero);

    for (size_t j = j0; j < j1; ++j) {
        const double *pr = Pr + j * m_sz;
        const double *pi = Pi + j * m_sz;
        const double *t2 = is_3m ? (T2_3m + j * m_sz) : NULL;
        ozaki_complex64_t *cc = C + j * c_col_stride;
        if (c_row_stride == 1u && fast_neg1_one) {
            size_t i = 0;
            for (; i + 1u < m_sz; i += 2u) {
                const float64x2_t vr0 = vld1q_f64(pr + i);
                const float64x2_t vi0 = vld1q_f64(pi + i);
                float64x2_t qr = vr0;
                float64x2_t qi = vi0;
                if (is_3m) {
                    const float64x2_t vt = vld1q_f64(t2 + i);
                    qr = vsubq_f64(vr0, vt);
                    qi = vsubq_f64(vsubq_f64(vi0, vr0), vt);
                }
                float64x2x2_t cv = vld2q_f64((const double *)(cc + i));
                cv.val[0] = vsubq_f64(cv.val[0], qr);
                cv.val[1] = vsubq_f64(cv.val[1], qi);
                vst2q_f64((double *)(cc + i), cv);
            }
            if (i < m_sz) {
                const double qr = is_3m ? (pr[i] - t2[i]) : pr[i];
                const double qi = is_3m ? (pi[i] - pr[i] - t2[i]) : pi[i];
                cc[i].re -= qr;
                cc[i].im -= qi;
            }
        } else if (c_row_stride == 1u && fast_one_zero) {
            size_t i = 0;
            for (; i + 1u < m_sz; i += 2u) {
                const float64x2_t vr0 = vld1q_f64(pr + i);
                const float64x2_t vi0 = vld1q_f64(pi + i);
                float64x2x2_t out;
                if (is_3m) {
                    const float64x2_t vt = vld1q_f64(t2 + i);
                    out.val[0] = vsubq_f64(vr0, vt);
                    out.val[1] = vsubq_f64(vsubq_f64(vi0, vr0), vt);
                } else {
                    out.val[0] = vr0;
                    out.val[1] = vi0;
                }
                vst2q_f64((double *)(cc + i), out);
            }
            if (i < m_sz) {
                cc[i].re = is_3m ? (pr[i] - t2[i]) : pr[i];
                cc[i].im = is_3m ? (pi[i] - pr[i] - t2[i]) : pi[i];
            }
        } else {
            for (size_t i = 0; i < m_sz; ++i) {
                const ozaki_complex64_t q = is_3m
                    ? (ozaki_complex64_t){pr[i] - t2[i], pi[i] - pr[i] - t2[i]}
                    : (ozaki_complex64_t){pr[i], pi[i]};
                const ozaki_complex64_t aq = oz_z_mul(alpha, q);
                ozaki_complex64_t *dst = cc + i * c_row_stride;
                if (beta_zero) {
                    *dst = aq;
                } else {
                    const ozaki_complex64_t bc = oz_z_mul(beta, *dst);
                    dst->re = aq.re + bc.re;
                    dst->im = aq.im + bc.im;
                }
            }
        }
    }
}

#endif

static void zgemm_epilogue_write(
    int M, int N,
    const double *Pr, const double *Pi, const double *T2_3m,
    ozaki_complex64_t alpha, ozaki_complex64_t beta,
    ozaki_complex64_t *C, size_t c_row_stride, size_t c_col_stride) {
    const size_t m_sz = (size_t)M;
    const size_t n_sz = (size_t)N;

#if OZAKI_SME_HAVE_GCD_NEON
    sme_each_range(n_sz, parallel_plane(m_sz, n_sz), plane_chunk(n_sz, 32),
                   ^(size_t first, size_t end) {
        zgemm_epilogue_write_range(first, end, m_sz, Pr, Pi, T2_3m, alpha, beta, C,
                                   c_row_stride, c_col_stride);
    });
#else
    const bool is_3m = (T2_3m != NULL);
    const bool beta_zero = (beta.re == 0.0 && beta.im == 0.0);
    const bool fast_neg1_one =
        (alpha.re == -1.0 && alpha.im == 0.0 && beta.re == 1.0 && beta.im == 0.0);
    const bool fast_one_zero =
        (alpha.re == 1.0 && alpha.im == 0.0 && beta_zero);

    for (size_t j = 0; j < n_sz; ++j) {
        const double *pr = Pr + j * m_sz;
        const double *pi = Pi + j * m_sz;
        const double *t2 = is_3m ? (T2_3m + j * m_sz) : NULL;
        ozaki_complex64_t *cc = C + j * c_col_stride;
        for (size_t i = 0; i < m_sz; ++i) {
            const ozaki_complex64_t q = is_3m
                ? (ozaki_complex64_t){pr[i] - t2[i], pi[i] - pr[i] - t2[i]}
                : (ozaki_complex64_t){pr[i], pi[i]};
            ozaki_complex64_t *dst = cc + i * c_row_stride;
            if (fast_neg1_one) {
                dst->re -= q.re;
                dst->im -= q.im;
            } else if (fast_one_zero) {
                *dst = q;
            } else {
                const ozaki_complex64_t aq = oz_z_mul(alpha, q);
                if (beta_zero) {
                    *dst = aq;
                } else {
                    const ozaki_complex64_t bc = oz_z_mul(beta, *dst);
                    dst->re = aq.re + bc.re;
                    dst->im = aq.im + bc.im;
                }
            }
        }
    }
#endif
}

/* Keep small panels intact. Large GEMMs and triangular solves use the
 * same 64-aligned slab on the axis of independent right hand sides. */
static int planar_slab(int count, int extent) {
    const uint64_t limit = 16777216;
    if (count <= 2048 || (uint64_t)count * extent <= limit) return count;
    const int aligned = (int)(limit / extent) / 64 * 64;
    return aligned < 2048 ? 2048 : min_int(count, aligned);
}

static bool planar_3m_allowed(int m, int n, int k, double ar, double ai, double br, double bi) {
    return ar > 0.0 && ai > 0.0 && br > 0.0 && bi > 0.0 &&
           ar <= 1e150 && ai <= 1e150 && br <= 1e150 && bi <= 1e150 &&
           ar <= 64.0 * ai && ai <= 64.0 * ar &&
           br <= 64.0 * bi && bi <= 64.0 * br &&
           m >= 32 && n >= 32 && k >= 32;
}

int ozaki_sme_neon_zgemm(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc) {
    if (!oz_blas_shape(order, trans_a, trans_b, M, N, K, true)) return -1;
    if (M == 0 || N == 0) return 0;

    /* Transpose the entire product once for row-major storage. */
    if (order == OZAKI_ROW_MAJOR) {
        return ozaki_sme_neon_zgemm(OZAKI_COL_MAJOR, trans_b, trans_a,
                                    N, M, K, alpha, B, ldb, A, lda, beta, C, ldc);
    }

    size_t bytes;
    if (!sme_span(C, M, N, ldc, sizeof(*C), &bytes)) return -1;
    if ((alpha.re == 0.0 && alpha.im == 0.0) || K == 0) {
        oz_z_scale_c(order, M, N, beta, C, ldc);
        return 0;
    }

    const bool a_nt = (trans_a == OZAKI_NO_TRANS);
    const bool b_nt = (trans_b == OZAKI_NO_TRANS);
    const bool conj_a = (trans_a == OZAKI_CONJ_TRANS);
    const bool conj_b = (trans_b == OZAKI_CONJ_TRANS);
    if (!sme_disjoint(A, a_nt ? M : K, a_nt ? K : M, lda, C, M, N, ldc, sizeof(*C)) ||
        !sme_disjoint(B, b_nt ? K : N, b_nt ? N : K, ldb, C, M, N, ldc, sizeof(*C))) return -1;

    /* Small shapes avoid the planar workspace. */
    if (M < 8 || N < 8 || K < 8 || (uint64_t)M * N <= 16384u / (unsigned)K) {
        const size_t a_rs = a_nt ? 1u : (size_t)lda;
        const size_t a_cs = a_nt ? (size_t)lda : 1u;
        const size_t b_rs = b_nt ? 1u : (size_t)ldb;
        const size_t b_cs = b_nt ? (size_t)ldb : 1u;
        const bool beta_zero = (beta.re == 0.0 && beta.im == 0.0);
        const double s_a = conj_a ? -1.0 : 1.0;
        const double s_b = conj_b ? -1.0 : 1.0;
        for (int j = 0; j < N; ++j) {
            ozaki_complex64_t *cc = C + (size_t)j * (size_t)ldc;
            for (int i = 0; i < M; ++i) {
                double sr = 0.0, si = 0.0;
                for (int k = 0; k < K; ++k) {
                    const ozaki_complex64_t av = A[(size_t)i * a_rs + (size_t)k * a_cs];
                    const ozaki_complex64_t bv = B[(size_t)k * b_rs + (size_t)j * b_cs];
                    const double ar = av.re, ai = av.im * s_a;
                    const double br = bv.re, bi = bv.im * s_b;
                    sr += ar * br - ai * bi;
                    si += ar * bi + ai * br;
                }
                const ozaki_complex64_t aq = oz_z_mul(alpha, (ozaki_complex64_t){sr, si});
                if (beta_zero) {
                    cc[i] = aq;
                } else {
                    const ozaki_complex64_t bc = oz_z_mul(beta, cc[i]);
                    cc[i].re = aq.re + bc.re;
                    cc[i].im = aq.im + bc.im;
                }
            }
        }
        return 0;
    }

    const int n_slab = planar_slab(N, M);
    const int a_phys_in  = a_nt ? M : K;
    const int a_phys_out = a_nt ? K : M;
    const int real_ta    = a_nt ? OZAKI_CPU_NO_TRANS : OZAKI_CPU_TRANS;
    const int real_tb    = b_nt ? OZAKI_CPU_NO_TRANS : OZAKI_CPU_TRANS;

    const size_t mk = (size_t)M * (size_t)K;
    const size_t kn_max = (size_t)K * (size_t)n_slab;
    const size_t mn_max = (size_t)M * (size_t)n_slab;
    const size_t total_doubles = 3u * mk + 3u * kn_max + 3u * mn_max;
    sme_cache *lease = NULL;
    double *scratch = sme_borrow(SME_ZGEMM, total_doubles, &lease);
    if (!scratch) return -2;

    double *Ar = scratch;
    double *Ai = Ar + mk;
    double *As = Ai + mk;
    double *Br = As + mk;
    double *Bi = Br + kn_max;
    double *Bs = Bi + kn_max;
    double *Pr = Bs + kn_max;
    double *Pi = Pr + mn_max;
    double *T2 = Pi + mn_max;

    /* Deinterleave A strictly along stride-1 (physical inner x outer), fusing As = Ar + Ai! */
    double max_ar = 0.0, max_ai = 0.0;
    bool a_fin = true;
    deinterleave_contiguous_planar(
        a_phys_in, a_phys_out, A, lda, conj_a, Ar, Ai, As, &max_ar, &max_ai, &a_fin);
    const bool a_has_re = (max_ar > 0.0);
    const bool a_has_im = (max_ai > 0.0);

    int rc = 0;
    for (int j0 = 0; j0 < N; j0 += n_slab) {
        const int nc = min_int(n_slab, N - j0);
        const size_t mn = (size_t)M * (size_t)nc;
        const int b_phys_in  = b_nt ? K : nc;
        const int b_phys_out = b_nt ? nc : K;
        const ozaki_complex64_t *B_slice = b_nt
            ? (B + (size_t)j0 * (size_t)ldb)
            : (B + (size_t)j0);

        double max_br = 0.0, max_bi = 0.0;
        bool b_fin = true;
        deinterleave_contiguous_planar(
            b_phys_in, b_phys_out, B_slice, ldb, conj_b, Br, Bi, Bs, &max_br, &max_bi, &b_fin);

        const bool b_has_re = (max_br > 0.0);
        const bool b_has_im = (max_bi > 0.0);
        const bool all_fin = a_fin && b_fin;
        const bool use_3m = all_fin && planar_3m_allowed(M, nc, K, max_ar, max_ai, max_br, max_bi);

        if (use_3m) {
            if (sme_update(SME_PLANAR_UPDATE, real_ta, real_tb, M, nc, K, 1.0, Ar, a_phys_in, Br, b_phys_in, 0.0, Pr, M) != 0 ||
                sme_update(SME_PLANAR_UPDATE, real_ta, real_tb, M, nc, K, 1.0, Ai, a_phys_in, Bi, b_phys_in, 0.0, T2, M) != 0 ||
                sme_update(SME_PLANAR_UPDATE, real_ta, real_tb, M, nc, K, 1.0, As, a_phys_in, Bs, b_phys_in, 0.0, Pi, M) != 0) {
                rc = -1;
                break;
            }
            zgemm_epilogue_write(
                M, nc, Pr, Pi, T2, alpha, beta, C + (size_t)j0 * (size_t)ldc, 1u, (size_t)ldc);
        } else {
            bool pr_init = false;
            if (!all_fin || (a_has_re && b_has_re)) {
                if (sme_update(SME_PLANAR_UPDATE, real_ta, real_tb, M, nc, K, 1.0, Ar, a_phys_in, Br, b_phys_in, 0.0, Pr, M) != 0) {
                    rc = -1;
                    break;
                }
                pr_init = true;
            }
            if (!all_fin || (a_has_im && b_has_im)) {
                if (sme_update(SME_PLANAR_UPDATE, real_ta, real_tb, M, nc, K, -1.0, Ai, a_phys_in, Bi, b_phys_in,
                                        pr_init ? 1.0 : 0.0, Pr, M) != 0) {
                    rc = -1;
                    break;
                }
                pr_init = true;
            }
            if (!pr_init) memset(Pr, 0, mn * sizeof(double));

            bool pi_init = false;
            if (!all_fin || (a_has_re && b_has_im)) {
                if (sme_update(SME_PLANAR_UPDATE, real_ta, real_tb, M, nc, K, 1.0, Ar, a_phys_in, Bi, b_phys_in, 0.0, Pi, M) != 0) {
                    rc = -1;
                    break;
                }
                pi_init = true;
            }
            if (!all_fin || (a_has_im && b_has_re)) {
                if (sme_update(SME_PLANAR_UPDATE, real_ta, real_tb, M, nc, K, 1.0, Ai, a_phys_in, Br, b_phys_in,
                                        pi_init ? 1.0 : 0.0, Pi, M) != 0) {
                    rc = -1;
                    break;
                }
                pi_init = true;
            }
            if (!pi_init) memset(Pi, 0, mn * sizeof(double));

            zgemm_epilogue_write(
                M, nc, Pr, Pi, NULL, alpha, beta, C + (size_t)j0 * (size_t)ldc, 1u, (size_t)ldc);
        }
    }

    sme_release(scratch, lease);
    return rc;
}

/* Deinterleave L and B once per slab. All recursive updates reuse the
 * same real/imaginary planes and switch between 3M and 4M as needed. */
static void deinterleave_lower_tri_planar(
    int n, const ozaki_complex64_t *L, int ldl, bool conj, bool include_diag,
    double *Lr, double *Li, double *Ls) {
    const double im_sign = conj ? -1.0 : 1.0;
    const size_t n_sz = (size_t)n;
    const size_t ldl_sz = (size_t)ldl;
#if OZAKI_SME_HAVE_GCD_NEON
    const float64x2_t vsign = vdupq_n_f64(im_sign);
#endif
    for (size_t k = 0; k < n_sz; ++k) {
        const size_t start = include_diag ? k : (k + 1u);
        double *dr = Lr + k * n_sz;
        double *di = Li + k * n_sz;
        double *ds = Ls + k * n_sz;
        if (start > 0u) {
            memset(dr, 0, start * sizeof(double));
            memset(di, 0, start * sizeof(double));
            memset(ds, 0, start * sizeof(double));
        }
        const ozaki_complex64_t *sc = L + k * ldl_sz;
        size_t i = start;
#if OZAKI_SME_HAVE_GCD_NEON
        for (; i + 1u < n_sz; i += 2u) {
            const float64x2x2_t z = vld2q_f64((const double *)(sc + i));
            const float64x2_t vr = z.val[0];
            const float64x2_t vi = vmulq_f64(z.val[1], vsign);
            vst1q_f64(dr + i, vr);
            vst1q_f64(di + i, vi);
            vst1q_f64(ds + i, vaddq_f64(vr, vi));
        }
#endif
        for (; i < n_sz; ++i) {
            const double r = sc[i].re;
            const double im = sc[i].im * im_sign;
            dr[i] = r;
            di[i] = im;
            ds[i] = r + im;
        }
    }
}

static void planar_sum_and_scan_range(
    size_t c0, size_t c1, size_t m_sz, size_t ldx_sz,
    const double *Xr, const double *Xi, double *Xs_opt,
    double *out_mre, double *out_mim, unsigned char *out_fin) {
    double mre = 0.0, mim = 0.0;
    bool fin = true;
#if OZAKI_SME_HAVE_GCD_NEON
    const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    float64x2_t vmax_r = vdupq_n_f64(0.0);
    float64x2_t vmax_i = vdupq_n_f64(0.0);
    uint64x2_t bad = vdupq_n_u64(0ULL);
    for (size_t c = c0; c < c1; ++c) {
        const double *sr = Xr + c * ldx_sz;
        const double *si = Xi + c * ldx_sz;
        double *ds = Xs_opt ? (Xs_opt + c * m_sz) : NULL;
        size_t i = 0;
        for (; i + 1u < m_sz; i += 2u) {
            const float64x2_t vr = vld1q_f64(sr + i);
            const float64x2_t vi = vld1q_f64(si + i);
            if (ds) vst1q_f64(ds + i, vaddq_f64(vr, vi));
            vmax_r = vmaxnmq_f64(vmax_r, vabsq_f64(vr));
            vmax_i = vmaxnmq_f64(vmax_i, vabsq_f64(vi));
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(vr), exp_mask), exp_mask));
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(vi), exp_mask), exp_mask));
        }
        if (i < m_sz) {
            const double r = sr[i], im = si[i];
            if (ds) ds[i] = r + im;
            if (!isfinite(r) || !isfinite(im)) fin = false;
            const double ar = fabs(r), ai = fabs(im);
            if (ar > mre) mre = ar;
            if (ai > mim) mim = ai;
        }
    }
    if ((vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1)) != 0ULL) fin = false;
    const double lr = vmaxnmvq_f64(vmax_r);
    const double li = vmaxnmvq_f64(vmax_i);
    if (lr > mre) mre = lr;
    if (li > mim) mim = li;
#else
    for (size_t c = c0; c < c1; ++c) {
        const double *sr = Xr + c * ldx_sz;
        const double *si = Xi + c * ldx_sz;
        double *ds = Xs_opt ? (Xs_opt + c * m_sz) : NULL;
        for (size_t i = 0; i < m_sz; ++i) {
            const double r = sr[i], im = si[i];
            if (ds) ds[i] = r + im;
            if (!isfinite(r) || !isfinite(im)) fin = false;
            const double ar = fabs(r), ai = fabs(im);
            if (ar > mre) mre = ar;
            if (ai > mim) mim = ai;
        }
    }
#endif
    *out_mre = mre;
    *out_mim = mim;
    *out_fin = fin ? 1u : 0u;
}

static void planar_sum_and_scan(
    int m, int n, const double *Xr, const double *Xi, int ldx, double *Xs_opt,
    double *out_max_re, double *out_max_im, bool *out_all_finite) {
    const size_t m_sz = (size_t)m;
    const size_t n_sz = (size_t)n;
    const size_t ldx_sz = (size_t)ldx;
#if OZAKI_SME_HAVE_GCD_NEON
    if (parallel_plane(m_sz, n_sz)) {
        plane_scan scan = ^(size_t first, size_t end, double *mr, double *mi, unsigned char *ok) {
            planar_sum_and_scan_range(first, end, m_sz, ldx_sz, Xr, Xi, Xs_opt, mr, mi, ok);
        };
        if (scan_planes(n_sz, false, scan, out_max_re, out_max_im, out_all_finite)) return;
    }
#endif
    unsigned char fin_b = 1u;
    planar_sum_and_scan_range(0u, n_sz, m_sz, ldx_sz, Xr, Xi, Xs_opt,
                              out_max_re, out_max_im, &fin_b);
    *out_all_finite = (fin_b != 0u);
}

static void planar_3m_sub_re_and_sum_range(
    size_t c0, size_t c1, size_t m_sz, size_t ldc_sz,
    double *Cr, const double *T1, double *T2) {
    for (size_t c = c0; c < c1; ++c) {
        double *cr = Cr + c * ldc_sz;
        const double *t1 = T1 + c * m_sz;
        double *t2 = T2 + c * m_sz;
        size_t i = 0;
#if OZAKI_SME_HAVE_GCD_NEON
        for (; i + 1u < m_sz; i += 2u) {
            const float64x2_t v1 = vld1q_f64(t1 + i);
            const float64x2_t v2 = vld1q_f64(t2 + i);
            const float64x2_t vc = vld1q_f64(cr + i);
            vst1q_f64(cr + i, vsubq_f64(vc, vsubq_f64(v1, v2)));
            vst1q_f64(t2 + i, vaddq_f64(v1, v2));
        }
#endif
        for (; i < m_sz; ++i) {
            const double v1 = t1[i], v2 = t2[i];
            cr[i] -= (v1 - v2);
            t2[i] = v1 + v2;
        }
    }
}

static void planar_3m_sub_im_range(
    size_t c0, size_t c1, size_t m_sz, size_t ldc_sz,
    double *Ci, const double *T1, const double *T2) {
    for (size_t c = c0; c < c1; ++c) {
        double *ci = Ci + c * ldc_sz;
        const double *t1 = T1 + c * m_sz;
        const double *t2 = T2 + c * m_sz;
        size_t i = 0;
#if OZAKI_SME_HAVE_GCD_NEON
        for (; i + 1u < m_sz; i += 2u) {
            const float64x2_t v1 = vld1q_f64(t1 + i);
            const float64x2_t v2 = vld1q_f64(t2 + i);
            const float64x2_t vc = vld1q_f64(ci + i);
            vst1q_f64(ci + i, vsubq_f64(vc, vsubq_f64(v1, v2)));
        }
#endif
        for (; i < m_sz; ++i) {
            ci[i] -= (t1[i] - t2[i]);
        }
    }
}

static void planar_3m_sub_re_and_sum(
    int m, int n, double *Cr, int ldc, const double *T1, double *T2) {
    const size_t m_sz = (size_t)m, n_sz = (size_t)n, ldc_sz = (size_t)ldc;
#if OZAKI_SME_HAVE_GCD_NEON
    if (parallel_plane(m_sz, n_sz) &&
        sme_try_pool_range(n_sz, ^(size_t first, size_t end) {
            planar_3m_sub_re_and_sum_range(first, end, m_sz, ldc_sz, Cr, T1, T2);
        })) return;
#endif
    planar_3m_sub_re_and_sum_range(0u, n_sz, m_sz, ldc_sz, Cr, T1, T2);
}

static void planar_3m_sub_im(
    int m, int n, double *Ci, int ldc, const double *T1, const double *T2) {
    const size_t m_sz = (size_t)m, n_sz = (size_t)n, ldc_sz = (size_t)ldc;
#if OZAKI_SME_HAVE_GCD_NEON
    if (parallel_plane(m_sz, n_sz) &&
        sme_try_pool_range(n_sz, ^(size_t first, size_t end) {
            planar_3m_sub_im_range(first, end, m_sz, ldc_sz, Ci, T1, T2);
        })) return;
#endif
    planar_3m_sub_im_range(0u, n_sz, m_sz, ldc_sz, Ci, T1, T2);
}

typedef struct {
    const double *re, *im, *sum;
    int ld, sum_ld;
    double max_re, max_im;
    bool scanned_finite;
} planar_operand;

static void scan_operand(planar_operand *x, int m, int n, double *sum) {
    planar_sum_and_scan(m, n, x->re, x->im, x->ld, sum,
                        &x->max_re, &x->max_im, &x->scanned_finite);
}

/* C -= A * op(B). Use two temporaries for 3M, none for direct 4M.
 * An unscanned operand forces all four products, including zero planes. */
static int planar_update_sub_gemm(
    int trans_b, int M, int N, int K, const planar_operand *a, const planar_operand *b,
    double *Cr, double *Ci, int ldc, double *T1, double *T2) {
    const bool all_fin = a->scanned_finite && b->scanned_finite;
    const bool use_3m = all_fin && planar_3m_allowed(
        M, N, K, a->max_re, a->max_im, b->max_re, b->max_im);

    if (use_3m) {
        if (sme_update(SME_PLANAR_UPDATE, OZAKI_CPU_NO_TRANS, trans_b, M, N, K, 1.0,
                       a->re, a->ld, b->re, b->ld, 0.0, T1, M) != 0 ||
            sme_update(SME_PLANAR_UPDATE, OZAKI_CPU_NO_TRANS, trans_b, M, N, K, 1.0,
                       a->im, a->ld, b->im, b->ld, 0.0, T2, M) != 0) {
            return -1;
        }
        planar_3m_sub_re_and_sum(M, N, Cr, ldc, T1, T2);
        if (sme_update(SME_PLANAR_UPDATE, OZAKI_CPU_NO_TRANS, trans_b, M, N, K, 1.0,
                       a->sum, a->sum_ld, b->sum, b->sum_ld, 0.0, T1, M) != 0) {
            return -1;
        }
        planar_3m_sub_im(M, N, Ci, ldc, T1, T2);
        return 0;
    }

    if (!all_fin || (a->max_re > 0.0 && b->max_re > 0.0)) {
        if (sme_update(SME_PLANAR_UPDATE, OZAKI_CPU_NO_TRANS, trans_b, M, N, K, -1.0,
                       a->re, a->ld, b->re, b->ld, 1.0, Cr, ldc) != 0) return -1;
    }
    if (!all_fin || (a->max_im > 0.0 && b->max_im > 0.0)) {
        if (sme_update(SME_PLANAR_UPDATE, OZAKI_CPU_NO_TRANS, trans_b, M, N, K, 1.0,
                       a->im, a->ld, b->im, b->ld, 1.0, Cr, ldc) != 0) return -1;
    }
    if (!all_fin || (a->max_re > 0.0 && b->max_im > 0.0)) {
        if (sme_update(SME_PLANAR_UPDATE, OZAKI_CPU_NO_TRANS, trans_b, M, N, K, -1.0,
                       a->re, a->ld, b->im, b->ld, 1.0, Ci, ldc) != 0) return -1;
    }
    if (!all_fin || (a->max_im > 0.0 && b->max_re > 0.0)) {
        if (sme_update(SME_PLANAR_UPDATE, OZAKI_CPU_NO_TRANS, trans_b, M, N, K, -1.0,
                       a->im, a->ld, b->re, b->ld, 1.0, Ci, ldc) != 0) return -1;
    }
    return 0;
}

/* Planar NEON leaf for X * L^H = B where (Lr, Li) already hold conj(L) = (Re(L), -Im(L)). */
static void ztrsm_right_lower_conjtrans_planar_leaf_range(
    size_t m_sz, int n, size_t t0, size_t t1,
    const double *diag_r, const double *diag_i,
    const double *lp_r, const double *lp_i,
    double *Br, double *Bi, size_t ldb_sz) {
    const size_t r_tile = 32u;
    const size_t n_sz = (size_t)n;
    double tr[SME_RIGHT_TRSM_BLOCK][32];
    double ti[SME_RIGHT_TRSM_BLOCK][32];

    for (size_t t = t0; t < t1; ++t) {
        const size_t r0 = t * r_tile;
        const size_t len = (r0 + r_tile <= m_sz) ? r_tile : (m_sz - r0);
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(tr[j], Br + j * ldb_sz + r0, len * sizeof(double));
            memcpy(ti[j], Bi + j * ldb_sz + r0, len * sizeof(double));
        }
        for (int k = 0; k < n; ++k) {
            const double dr = diag_r[k], di = diag_i[k];
            double *kr = tr[k], *ki = ti[k];
            const ozaki_complex64_t dconj = {dr, di};
            const bool fast = z_can_invert(dconj) &&
                z_can_multiply_inverse(kr, len) && z_can_multiply_inverse(ki, len);
            if (!fast) {
                for (size_t r = 0; r < len; ++r) {
                    const ozaki_complex64_t v = ozaki_z_div((ozaki_complex64_t){kr[r], ki[r]}, dconj);
                    kr[r] = v.re;
                    ki[r] = v.im;
                }
            } else if (di == 0.0) {
                const double inv = 1.0 / dr;
                size_t r = 0;
#if OZAKI_SME_HAVE_GCD_NEON
                const float64x2_t vinv = vdupq_n_f64(inv);
                for (; r + 1u < len; r += 2u) {
                    vst1q_f64(kr + r, vmulq_f64(vld1q_f64(kr + r), vinv));
                    vst1q_f64(ki + r, vmulq_f64(vld1q_f64(ki + r), vinv));
                }
#endif
                for (; r < len; ++r) { kr[r] *= inv; ki[r] *= inv; }
            } else {
                const ozaki_complex64_t inv = ozaki_smith_div((ozaki_complex64_t){1.0, 0.0}, dconj);
                for (size_t r = 0; r < len; ++r) {
                    const ozaki_complex64_t v = z_mul((ozaki_complex64_t){kr[r], ki[r]}, inv);
                    kr[r] = v.re;
                    ki[r] = v.im;
                }
            }

            const double *lkr = lp_r + (size_t)k * n_sz;
            const double *lki = lp_i + (size_t)k * n_sz;
            for (int j = k + 1; j < n; ++j) {
                const double sr = lkr[j], si = lki[j];
                if (sr == 0.0 && si == 0.0) continue;
                double *jr = tr[j], *ji = ti[j];
                size_t r = 0;
#if OZAKI_SME_HAVE_GCD_NEON
                const float64x2_t vsr = vdupq_n_f64(sr);
                const float64x2_t vsi = vdupq_n_f64(si);
                for (; r + 1u < len; r += 2u) {
                    const float64x2_t vkr = vld1q_f64(kr + r);
                    const float64x2_t vki = vld1q_f64(ki + r);
                    float64x2_t vjr = vld1q_f64(jr + r);
                    float64x2_t vji = vld1q_f64(ji + r);
                    vjr = vfmaq_f64(vfmsq_f64(vjr, vkr, vsr), vki, vsi);
                    vji = vfmsq_f64(vfmsq_f64(vji, vki, vsr), vkr, vsi);
                    vst1q_f64(jr + r, vjr);
                    vst1q_f64(ji + r, vji);
                }
#endif
                for (; r < len; ++r) {
                    const double xr = kr[r], xi = ki[r];
                    jr[r] -= (xr * sr - xi * si);
                    ji[r] -= (xi * sr + xr * si);
                }
            }
        }
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(Br + j * ldb_sz + r0, tr[j], len * sizeof(double));
            memcpy(Bi + j * ldb_sz + r0, ti[j], len * sizeof(double));
        }
    }
}

static void ztrsm_right_lower_conjtrans_planar_leaf(
    int m, int n, const double *Lr, const double *Li, int ldl,
    double *Br, double *Bi, int ldb) {
    double diag_r[SME_RIGHT_TRSM_BLOCK], diag_i[SME_RIGHT_TRSM_BLOCK];
    double lp_r[SME_RIGHT_TRSM_BLOCK * SME_RIGHT_TRSM_BLOCK];
    double lp_i[SME_RIGHT_TRSM_BLOCK * SME_RIGHT_TRSM_BLOCK];
    for (int k = 0; k < n; ++k) {
        const double *lkr = Lr + (size_t)k * (size_t)ldl;
        const double *lki = Li + (size_t)k * (size_t)ldl;
        diag_r[k] = lkr[k];
        diag_i[k] = lki[k];
        double *dr = lp_r + (size_t)k * (size_t)n;
        double *di = lp_i + (size_t)k * (size_t)n;
        for (int j = k + 1; j < n; ++j) {
            dr[j] = lkr[j];
            di[j] = lki[j];
        }
    }
    const size_t m_sz = (size_t)m, ldb_sz = (size_t)ldb;
    const size_t ntiles = (m_sz + 31u) / 32u;
#if OZAKI_SME_HAVE_GCD_NEON
    if (m >= 256 && ntiles > 4u) {
        const double *dr = diag_r, *di = diag_i, *pr = lp_r, *pi = lp_i;
        if (sme_try_pool_range(ntiles, ^(size_t first, size_t end) {
                ztrsm_right_lower_conjtrans_planar_leaf_range(
                    m_sz, n, first, end, dr, di, pr, pi, Br, Bi, ldb_sz);
            })) return;
    }
#endif
    ztrsm_right_lower_conjtrans_planar_leaf_range(
        m_sz, n, 0u, ntiles, diag_r, diag_i, lp_r, lp_i, Br, Bi, ldb_sz);
}

/* 4-column unrolled pure vld1q_f64 planar NEON leaf for unit lower-triangular left-TRSM. */
static void ztrsm_left_lower_unit_planar_leaf_range(
    int m, size_t c0, size_t c1, const double *lp_r, const double *lp_i,
    double *Br, double *Bi, size_t ldb_sz) {
    const size_t m_sz = (size_t)m;
    double tr[4][SME_LEFT_TRSM_BLOCK];
    double ti[4][SME_LEFT_TRSM_BLOCK];
    size_t c = c0;
    for (; c + 3u < c1; c += 4u) {
        double *br0 = Br + (c + 0u) * ldb_sz, *bi0 = Bi + (c + 0u) * ldb_sz;
        double *br1 = Br + (c + 1u) * ldb_sz, *bi1 = Bi + (c + 1u) * ldb_sz;
        double *br2 = Br + (c + 2u) * ldb_sz, *bi2 = Bi + (c + 2u) * ldb_sz;
        double *br3 = Br + (c + 3u) * ldb_sz, *bi3 = Bi + (c + 3u) * ldb_sz;
        memcpy(tr[0], br0, m_sz * sizeof(double)); memcpy(ti[0], bi0, m_sz * sizeof(double));
        memcpy(tr[1], br1, m_sz * sizeof(double)); memcpy(ti[1], bi1, m_sz * sizeof(double));
        memcpy(tr[2], br2, m_sz * sizeof(double)); memcpy(ti[2], bi2, m_sz * sizeof(double));
        memcpy(tr[3], br3, m_sz * sizeof(double)); memcpy(ti[3], bi3, m_sz * sizeof(double));
        for (int k = 0; k < m; ++k) {
            const double *lkr = lp_r + (size_t)k * m_sz;
            const double *lki = lp_i + (size_t)k * m_sz;
            const double sr0 = tr[0][k], si0 = ti[0][k];
            const double sr1 = tr[1][k], si1 = ti[1][k];
            const double sr2 = tr[2][k], si2 = ti[2][k];
            const double sr3 = tr[3][k], si3 = ti[3][k];
            int i = k + 1;
#if OZAKI_SME_HAVE_GCD_NEON
            const float64x2_t vr0 = vdupq_n_f64(sr0), vi0 = vdupq_n_f64(si0);
            const float64x2_t vr1 = vdupq_n_f64(sr1), vi1 = vdupq_n_f64(si1);
            const float64x2_t vr2 = vdupq_n_f64(sr2), vi2 = vdupq_n_f64(si2);
            const float64x2_t vr3 = vdupq_n_f64(sr3), vi3 = vdupq_n_f64(si3);
            for (; i + 1 < m; i += 2) {
                const float64x2_t lr = vld1q_f64(lkr + i);
                const float64x2_t li = vld1q_f64(lki + i);
                vst1q_f64(tr[0] + i, vfmaq_f64(vfmsq_f64(vld1q_f64(tr[0] + i), lr, vr0), li, vi0));
                vst1q_f64(ti[0] + i, vfmsq_f64(vfmsq_f64(vld1q_f64(ti[0] + i), lr, vi0), li, vr0));
                vst1q_f64(tr[1] + i, vfmaq_f64(vfmsq_f64(vld1q_f64(tr[1] + i), lr, vr1), li, vi1));
                vst1q_f64(ti[1] + i, vfmsq_f64(vfmsq_f64(vld1q_f64(ti[1] + i), lr, vi1), li, vr1));
                vst1q_f64(tr[2] + i, vfmaq_f64(vfmsq_f64(vld1q_f64(tr[2] + i), lr, vr2), li, vi2));
                vst1q_f64(ti[2] + i, vfmsq_f64(vfmsq_f64(vld1q_f64(ti[2] + i), lr, vi2), li, vr2));
                vst1q_f64(tr[3] + i, vfmaq_f64(vfmsq_f64(vld1q_f64(tr[3] + i), lr, vr3), li, vi3));
                vst1q_f64(ti[3] + i, vfmsq_f64(vfmsq_f64(vld1q_f64(ti[3] + i), lr, vi3), li, vr3));
            }
#endif
            for (; i < m; ++i) {
                const double lr = lkr[i], li = lki[i];
                tr[0][i] -= (lr * sr0 - li * si0); ti[0][i] -= (lr * si0 + li * sr0);
                tr[1][i] -= (lr * sr1 - li * si1); ti[1][i] -= (lr * si1 + li * sr1);
                tr[2][i] -= (lr * sr2 - li * si2); ti[2][i] -= (lr * si2 + li * sr2);
                tr[3][i] -= (lr * sr3 - li * si3); ti[3][i] -= (lr * si3 + li * sr3);
            }
        }
        memcpy(br0, tr[0], m_sz * sizeof(double)); memcpy(bi0, ti[0], m_sz * sizeof(double));
        memcpy(br1, tr[1], m_sz * sizeof(double)); memcpy(bi1, ti[1], m_sz * sizeof(double));
        memcpy(br2, tr[2], m_sz * sizeof(double)); memcpy(bi2, ti[2], m_sz * sizeof(double));
        memcpy(br3, tr[3], m_sz * sizeof(double)); memcpy(bi3, ti[3], m_sz * sizeof(double));
    }
    for (; c < c1; ++c) {
        double *brc = Br + c * ldb_sz, *bic = Bi + c * ldb_sz;
        memcpy(tr[0], brc, m_sz * sizeof(double)); memcpy(ti[0], bic, m_sz * sizeof(double));
        for (int k = 0; k < m; ++k) {
            const double sr = tr[0][k], si = ti[0][k];
            if (sr == 0.0 && si == 0.0) continue;
            const double *lkr = lp_r + (size_t)k * m_sz;
            const double *lki = lp_i + (size_t)k * m_sz;
            for (int i = k + 1; i < m; ++i) {
                tr[0][i] -= (lkr[i] * sr - lki[i] * si);
                ti[0][i] -= (lkr[i] * si + lki[i] * sr);
            }
        }
        memcpy(brc, tr[0], m_sz * sizeof(double)); memcpy(bic, ti[0], m_sz * sizeof(double));
    }
}

static void ztrsm_left_lower_unit_planar_leaf(
    int m, int n, const double *Lr, const double *Li, int ldl,
    double *Br, double *Bi, int ldb) {
    double lp_r[SME_LEFT_TRSM_BLOCK * SME_LEFT_TRSM_BLOCK];
    double lp_i[SME_LEFT_TRSM_BLOCK * SME_LEFT_TRSM_BLOCK];
    for (int k = 0; k < m; ++k) {
        const double *lkr = Lr + (size_t)k * (size_t)ldl;
        const double *lki = Li + (size_t)k * (size_t)ldl;
        double *dr = lp_r + (size_t)k * (size_t)m;
        double *di = lp_i + (size_t)k * (size_t)m;
        for (int i = k + 1; i < m; ++i) {
            dr[i] = lkr[i];
            di[i] = lki[i];
        }
    }
    const size_t n_sz = (size_t)n, ldb_sz = (size_t)ldb;
#if OZAKI_SME_HAVE_GCD_NEON
    if (n >= 128) {
        const double *pr = lp_r, *pi = lp_i;
        if (sme_try_pool_range(n_sz, ^(size_t first, size_t end) {
                ztrsm_left_lower_unit_planar_leaf_range(m, first, end, pr, pi, Br, Bi, ldb_sz);
            })) return;
    }
#endif
    ztrsm_left_lower_unit_planar_leaf_range(m, 0u, n_sz, lp_r, lp_i, Br, Bi, ldb_sz);
}

typedef enum { LEFT_LOWER_UNIT, RIGHT_LOWER_ADJOINT } planar_solve;

typedef struct {
    planar_solve side;
    int block, ldl, ldb;
    double *B1s, *T1, *T2;
} planar_workspace;

/* Split the triangular dimension, solve B1, update B2 and recurse.
 * L is already conjugated for a right solve. Only B1 needs a fresh sum. */
static int ztrsm_planar_rec(
    const planar_workspace *w, int order, int count,
    const double *Lr, const double *Li, const double *Ls, double *Br, double *Bi) {
    const bool right = w->side == RIGHT_LOWER_ADJOINT;
    if (order <= w->block) {
        if (right) {
            ztrsm_right_lower_conjtrans_planar_leaf(count, order, Lr, Li, w->ldl, Br, Bi, w->ldb);
        } else {
            ztrsm_left_lower_unit_planar_leaf(order, count, Lr, Li, w->ldl, Br, Bi, w->ldb);
        }
        return 0;
    }

    const int k = split_half_aligned(order, w->block);
    const int tail = order - k;
    int rc = ztrsm_planar_rec(w, k, count, Lr, Li, Ls, Br, Bi);
    if (rc) return rc;

    const size_t offset = right ? (size_t)k * w->ldb : (size_t)k;
    double *B2r = Br + offset, *B2i = Bi + offset;
    planar_operand L21 = {.re = Lr + k, .im = Li + k, .sum = Ls + k,
                          .ld = w->ldl, .sum_ld = w->ldl};
    planar_operand B1 = {.re = Br, .im = Bi, .sum = w->B1s,
                         .ld = w->ldb, .sum_ld = right ? count : k};
    const bool scan = k >= 256 && tail >= 256 && count >= 64;
    if (right) {
        if (scan) {
            scan_operand(&B1, count, k, w->B1s);
            scan_operand(&L21, tail, k, NULL);
        }
        rc = planar_update_sub_gemm(OZAKI_CPU_TRANS, count, tail, k,
                                    &B1, &L21, B2r, B2i, w->ldb, w->T1, w->T2);
    } else {
        if (scan) {
            scan_operand(&L21, tail, k, NULL);
            scan_operand(&B1, k, count, w->B1s);
        }
        rc = planar_update_sub_gemm(OZAKI_CPU_NO_TRANS, tail, count, k,
                                    &L21, &B1, B2r, B2i, w->ldb, w->T1, w->T2);
    }
    if (rc) return rc;

    const size_t diag = (size_t)k * w->ldl + k;
    return ztrsm_planar_rec(w, tail, count, Lr + diag, Li + diag, Ls + diag, B2r, B2i);
}

static int ztrsm_planar(planar_solve side, int order, int nrhs,
                        const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    const bool right = side == RIGHT_LOWER_ADJOINT;
    const int block = right ? SME_RIGHT_TRSM_BLOCK : SME_LEFT_TRSM_BLOCK;
    const int slab = planar_slab(nrhs, order);
    const int rows = right ? slab : order;
    int pitch = (rows + 7) & ~7;
    if ((pitch & 127) == 0) pitch += 8;

    /* The top split bounds the B1 sum and both B2 temporaries at all depths. */
    const int k = split_half_aligned(order, block);
    const size_t triangle = (size_t)order * order;
    const size_t plane = (size_t)pitch * (right ? order : slab);
    const size_t first = (size_t)slab * k;
    const size_t second = (size_t)slab * (order - k);
    const size_t total = 3u * triangle + 2u * plane + first + 2u * second;
    sme_cache *lease = NULL;
    double *scratch = sme_borrow(SME_ZGEMM, total, &lease);
    if (!scratch) return -2;

    double *Lr = scratch, *Li = Lr + triangle, *Ls = Li + triangle;
    double *Br = Ls + triangle, *Bi = Br + plane;
    double *B1s = Bi + plane, *T1 = B1s + first, *T2 = T1 + second;
    const planar_workspace w = {side, block, order, pitch, B1s, T1, T2};
    deinterleave_lower_tri_planar(order, L, ldl, right, right, Lr, Li, Ls);

    int rc = 0;
    for (int start = 0; start < nrhs; ) {
        const int count = min_int(slab, nrhs - start);
        const int m = right ? count : order;
        const int n = right ? order : count;
        ozaki_complex64_t *slice = B + (right ? (size_t)start : (size_t)start * ldb);
        double max_re, max_im;
        bool finite;
        deinterleave_strided_planar(
            m, n, slice, ldb, false, Br, Bi, NULL, pitch, &max_re, &max_im, &finite);
        rc = ztrsm_planar_rec(&w, order, count, Lr, Li, Ls, Br, Bi);
        if (rc) break;
        reinterleave_strided_planar(m, n, Br, Bi, pitch, slice, ldb);
        start += count;
    }
    sme_release(scratch, lease);
    return rc;
}

int ztrsm_right_lower_conjtrans_planar(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    return ztrsm_planar(RIGHT_LOWER_ADJOINT, n, m, L, ldl, B, ldb);
}

int ztrsm_left_lower_unit_planar(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    return ztrsm_planar(LEFT_LOWER_UNIT, m, n, L, ldl, B, ldb);
}
