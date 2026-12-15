#include "ozaki_sme_lu.h"
#include "ozaki_sme_complex.h"

/* Column-First Conflict-Free GCD Complex LASWP */

static void zlaswp_cols_compacted(
    size_t c0, size_t c1, ozaki_complex64_t *A, size_t lda_sz,
    int nsw, const int *sw_i, const int *sw_p) {
    if (nsw <= 0) return;
    if (lda_sz >= 512u) {
        size_t c = c0;
        for (; c + 1u < c1; c += 2u) {
            ozaki_complex64_t *col0 = A + (c + 0u) * lda_sz;
            ozaki_complex64_t *col1 = A + (c + 1u) * lda_sz;
            for (int s = 0; s < nsw; ++s) {
                if (s + 4 < nsw) {
                    const int pf = sw_p[s + 4];
                    __builtin_prefetch(col0 + pf, 1, 0);
                    __builtin_prefetch(col1 + pf, 1, 0);
                }
                const int i = sw_i[s];
                const int p = sw_p[s];
                const ozaki_complex64_t t0 = col0[i]; col0[i] = col0[p]; col0[p] = t0;
                const ozaki_complex64_t t1 = col1[i]; col1[i] = col1[p]; col1[p] = t1;
            }
        }
        for (; c < c1; ++c) {
            ozaki_complex64_t *col = A + c * lda_sz;
            for (int s = 0; s < nsw; ++s) {
                if (s + 4 < nsw) {
                    __builtin_prefetch(col + sw_p[s + 4], 1, 0);
                }
                const int i = sw_i[s];
                const int p = sw_p[s];
                const ozaki_complex64_t tmp = col[i];
                col[i] = col[p];
                col[p] = tmp;
            }
        }
        return;
    }
    size_t c = c0;
    for (; c + 3u < c1; c += 4u) {
        ozaki_complex64_t *col0 = A + (c + 0u) * lda_sz;
        ozaki_complex64_t *col1 = A + (c + 1u) * lda_sz;
        ozaki_complex64_t *col2 = A + (c + 2u) * lda_sz;
        ozaki_complex64_t *col3 = A + (c + 3u) * lda_sz;
        for (int s = 0; s < nsw; ++s) {
            const int i = sw_i[s];
            const int p = sw_p[s];
            const ozaki_complex64_t t0 = col0[i]; col0[i] = col0[p]; col0[p] = t0;
            const ozaki_complex64_t t1 = col1[i]; col1[i] = col1[p]; col1[p] = t1;
            const ozaki_complex64_t t2 = col2[i]; col2[i] = col2[p]; col2[p] = t2;
            const ozaki_complex64_t t3 = col3[i]; col3[i] = col3[p]; col3[p] = t3;
        }
    }
    for (; c < c1; ++c) {
        ozaki_complex64_t *col = A + c * lda_sz;
        for (int s = 0; s < nsw; ++s) {
            const int i = sw_i[s];
            const int p = sw_p[s];
            const ozaki_complex64_t tmp = col[i];
            col[i] = col[p];
            col[p] = tmp;
        }
    }
}

#if OZAKI_SME_HAVE_GCD_NEON
typedef struct {
    ozaki_complex64_t *A;
    size_t n_sz;
    size_t lda_sz;
    int nsw;
    const int *sw_i;
    const int *sw_p;
    _Alignas(128) atomic_size_t col_cursor;
} zlaswp_team_ctx_t;

static void zlaswp_team_worker(int tid, int nthreads, void *opaque) {
    (void)tid; (void)nthreads;
    zlaswp_team_ctx_t *ctx = (zlaswp_team_ctx_t *)opaque;
    for (;;) {
        const size_t c0 = atomic_fetch_add_explicit(&ctx->col_cursor, 16u, memory_order_relaxed);
        if (c0 >= ctx->n_sz) break;
        const size_t c1 = z_min_sz(c0 + 16u, ctx->n_sz);
        zlaswp_cols_compacted(c0, c1, ctx->A, ctx->lda_sz, ctx->nsw, ctx->sw_i, ctx->sw_p);
    }
}
#endif

static int zlaswp_internal(
    int n, ozaki_complex64_t *A, int lda, int k1, int k2, const int *ipiv) {
    if (n <= 0 || k1 >= k2) return 0;
    const int span = k2 - k1;
    int st_i[2048], st_p[2048];
    int *hp_buf = NULL;
    int *sw_i = st_i;
    int *sw_p = st_p;
    if (span > 2048) {
        hp_buf = (int *)malloc((size_t)span * 2u * sizeof(int));
        if (!hp_buf) {
            /* Fallback direct loop on OOM */
            const size_t lda_sz = (size_t)lda;
            for (int c = 0; c < n; ++c) {
                ozaki_complex64_t *col = A + (size_t)c * lda_sz;
                for (int i = k1; i < k2; ++i) {
                    const int p = ipiv[i];
                    if (p != i) {
                        const ozaki_complex64_t tmp = col[i]; col[i] = col[p]; col[p] = tmp;
                    }
                }
            }
            return 0;
        }
        sw_i = hp_buf;
        sw_p = hp_buf + span;
    }
    int nsw = 0;
    for (int i = k1; i < k2; ++i) {
        const int p = ipiv[i];
        if (p != i) {
            sw_i[nsw] = i;
            sw_p[nsw] = p;
            ++nsw;
        }
    }
    if (nsw == 0) {
        free(hp_buf);
        return 0;
    }

    const size_t n_sz = (size_t)n;
    const size_t lda_sz = (size_t)lda;
#if OZAKI_SME_HAVE_GCD_NEON
    const uint64_t ops = (uint64_t)n * (uint64_t)nsw;
    if (ops >= 32768ULL && n >= 32) {
        zlaswp_team_ctx_t ctx;
        ctx.A = A; ctx.n_sz = n_sz; ctx.lda_sz = lda_sz;
        ctx.nsw = nsw; ctx.sw_i = sw_i; ctx.sw_p = sw_p;
        atomic_init(&ctx.col_cursor, 0u);
        if (ozaki_sme_run_team(SME_ALL_TEAM_MAX, zlaswp_team_worker, &ctx) == 0) {
            free(hp_buf);
            return 0;
        }
        const size_t chunk = (n >= 2048) ? 32u : 16u;
        const size_t nchunks = (n_sz + chunk - 1u) / chunk;
        const int *si_p = sw_i;
        const int *sp_p = sw_p;
        ozaki_cpu_dispatch_owned(nchunks, ^(size_t ch) {
            const size_t c0 = ch * chunk;
            const size_t c1 = z_min_sz(c0 + chunk, n_sz);
            zlaswp_cols_compacted(c0, c1, A, lda_sz, nsw, si_p, sp_p);
        });
        free(hp_buf);
        return 0;
    }
#endif
    zlaswp_cols_compacted(0u, n_sz, A, lda_sz, nsw, sw_i, sw_p);
    free(hp_buf);
    return 0;
}

int ozaki_sme_neon_zlaswp(
    int n, ozaki_complex64_t *A, int lda, int k1, int k2, const int *ipiv) {
    if (n < 0 || k1 < 0 || k2 < k1) return -1;
    if (n == 0 || k1 == k2) return 0;
    if (!sme_swaps_valid(n, A, lda, sizeof(*A), k1, k2, ipiv)) return -1;
    return zlaswp_internal(n, A, lda, k1, k2, ipiv);
}

/* Conflict-Free Complex NEON Leaves for ZPOTRF, ZHERK, ZTRSM, ZGETRF */

static int zpotrf_lower_leaf(int n, ozaki_complex64_t *A, int lda) {
    ozaki_complex64_t buf[SME_POTRF_LEAF][SME_POTRF_LEAF];
    const size_t lda_sz = (size_t)lda;
    for (int j = 0; j < n; ++j) {
        const ozaki_complex64_t *col = A + (size_t)j * lda_sz;
        memcpy(&buf[j][j], col + j, (size_t)(n - j) * sizeof(ozaki_complex64_t));
    }

    int fail_info = 0;
    for (int j = 0; j < n; ++j) {
        const double diag_re = buf[j][j].re;
        const double diag_im = buf[j][j].im;
        if (!(diag_re > 0.0) || !isfinite(diag_re) || diag_im != 0.0) {
            fail_info = j + 1;
            break;
        }
        const double ljj = sqrt(diag_re);
        buf[j][j].re = ljj;
        buf[j][j].im = 0.0;

        if (ljj >= 1e-150 && ljj <= 1e150) {
            const double inv = 1.0 / ljj;
#if OZAKI_SME_HAVE_GCD_NEON
            const float64x2_t vinv = vdupq_n_f64(inv);
            for (int i = j + 1; i < n; ++i) {
                vst1q_f64((double *)&buf[j][i], vmulq_f64(vld1q_f64((const double *)&buf[j][i]), vinv));
            }
#else
            for (int i = j + 1; i < n; ++i) {
                buf[j][i].re *= inv;
                buf[j][i].im *= inv;
            }
#endif
        } else {
            for (int i = j + 1; i < n; ++i) {
                buf[j][i].re /= ljj;
                buf[j][i].im /= ljj;
            }
        }

        const ozaki_complex64_t *lj = buf[j];
        for (int c = j + 1; c < n; ++c) {
            const double sr = lj[c].re;
            const double si = lj[c].im;
            if (sr == 0.0 && si == 0.0) continue;
            ozaki_complex64_t *col_c = buf[c];
            col_c[c].re -= (sr * sr + si * si);
#if OZAKI_SME_HAVE_GCD_NEON
            const float64x2_t vsr = vdupq_n_f64(sr);
            const float64x2_t vsi = vdupq_n_f64(si);
            int i = c + 1;
            for (; i + 1 < n; i += 2) {
                float64x2x2_t lc = vld2q_f64((const double *)(lj + i));
                float64x2x2_t cc = vld2q_f64((const double *)(col_c + i));
                cc.val[0] = vfmsq_f64(vfmsq_f64(cc.val[0], lc.val[0], vsr), lc.val[1], vsi);
                cc.val[1] = vfmaq_f64(vfmsq_f64(cc.val[1], lc.val[1], vsr), lc.val[0], vsi);
                vst2q_f64((double *)(col_c + i), cc);
            }
            if (i < n) {
                const double lr = lj[i].re, li = lj[i].im;
                col_c[i].re -= (lr * sr + li * si);
                col_c[i].im -= (li * sr - lr * si);
            }
#else
            for (int i = c + 1; i < n; ++i) {
                const double lr = lj[i].re, li = lj[i].im;
                col_c[i].re -= (lr * sr + li * si);
                col_c[i].im -= (li * sr - lr * si);
            }
#endif
        }
    }

    const int write_cols = (fail_info == 0) ? n : fail_info;
    for (int j = 0; j < write_cols; ++j) {
        ozaki_complex64_t *col = A + (size_t)j * lda_sz;
        memcpy(col + j, &buf[j][j], (size_t)(n - j) * sizeof(ozaki_complex64_t));
    }
    return fail_info;
}

static void zherk_lower_leaf(
    int n, int k, double alpha, const ozaki_complex64_t *A, int lda,
    double beta, ozaki_complex64_t *C, int ldc) {
    ozaki_complex64_t acc[ZSME_HERK_LEAF][ZSME_HERK_LEAF];
    for (int j = 0; j < n; ++j) {
        memset(&acc[j][j], 0, (size_t)(n - j) * sizeof(ozaki_complex64_t));
    }
    const size_t lda_sz = (size_t)lda;
    const size_t n_sz = (size_t)n;
    ozaki_complex64_t ab[32][ZSME_HERK_LEAF];

    for (int p0 = 0; p0 < k; p0 += 32) {
        const int kp = min_int(32, k - p0);
        for (int p = 0; p < kp; ++p) {
            memcpy(ab[p], A + (size_t)(p0 + p) * lda_sz, n_sz * sizeof(ozaki_complex64_t));
        }
        for (int p = 0; p < kp; ++p) {
            const ozaki_complex64_t *ap = ab[p];
            for (int j = 0; j < n; ++j) {
                const double sr = ap[j].re;
                const double si = ap[j].im;
                ozaki_complex64_t *cj = acc[j];
                cj[j].re += sr * sr + si * si;
#if OZAKI_SME_HAVE_GCD_NEON
                const float64x2_t vsr = vdupq_n_f64(sr);
                const float64x2_t vsi = vdupq_n_f64(si);
                int i = j + 1;
                for (; i + 1 < n; i += 2) {
                    const float64x2x2_t av = vld2q_f64((const double *)(ap + i));
                    float64x2x2_t cv = vld2q_f64((const double *)(cj + i));
                    cv.val[0] = vfmaq_f64(vfmaq_f64(cv.val[0], av.val[0], vsr), av.val[1], vsi);
                    cv.val[1] = vfmsq_f64(vfmaq_f64(cv.val[1], av.val[1], vsr), av.val[0], vsi);
                    vst2q_f64((double *)(cj + i), cv);
                }
                if (i < n) {
                    const double ar = ap[i].re, ai = ap[i].im;
                    cj[i].re += ar * sr + ai * si;
                    cj[i].im += ai * sr - ar * si;
                }
#else
                for (int i = j + 1; i < n; ++i) {
                    const double ar = ap[i].re, ai = ap[i].im;
                    cj[i].re += ar * sr + ai * si;
                    cj[i].im += ai * sr - ar * si;
                }
#endif
            }
        }
    }

    const size_t ldc_sz = (size_t)ldc;
    for (int j = 0; j < n; ++j) {
        ozaki_complex64_t *col = C + (size_t)j * ldc_sz;
        const ozaki_complex64_t *aj = acc[j];
        if (beta == 0.0) {
            col[j].re = alpha * aj[j].re;
            col[j].im = 0.0;
            for (int i = j + 1; i < n; ++i) {
                col[i].re = alpha * aj[i].re;
                col[i].im = alpha * aj[i].im;
            }
        } else if (beta == 1.0) {
            col[j].re = alpha * aj[j].re + col[j].re;
            for (int i = j + 1; i < n; ++i) {
                col[i].re = alpha * aj[i].re + col[i].re;
                col[i].im = alpha * aj[i].im + col[i].im;
            }
        } else {
            col[j].re = alpha * aj[j].re + beta * col[j].re;
            col[j].im = beta * col[j].im;
            for (int i = j + 1; i < n; ++i) {
                col[i].re = alpha * aj[i].re + beta * col[i].re;
                col[i].im = alpha * aj[i].im + beta * col[i].im;
            }
        }
    }
}

/* Direct exact 3-call SME ZHERK for ZSME_HERK_LEAF < n <= ZSME_HERK_DIRECT_MAX:
 *   Re(A A^H) = Ar Ar^T + Ai Ai^T  (2 real lower SYRKs = 2 n^2 k FLOPs)
 *   Im(A A^H) = W - W^T            (1 real DGEMM W = Ai Ar^T = 2 n^2 k FLOPs)
 * Total: exact 4 n^2 k real FLOPs, single stride-1 deinterleave, zero recursion
 * overhead, strict upper triangle of C NEVER read or written! */
static void zherk_direct_epilogue_cols(
    size_t j0, size_t j1, size_t n_sz, size_t ldc_sz,
    double alpha, double beta, bool need_im,
    const double *R, const double *W, ozaki_complex64_t *C) {
    for (size_t j = j0; j < j1; ++j) {
        ozaki_complex64_t *col = C + j * ldc_sz;
        const double *rj = R + j * n_sz;
        const double *wj = W + j * n_sz;
        if (beta == 0.0) {
            col[j].re = alpha * rj[j];
            col[j].im = 0.0;
            for (size_t i = j + 1u; i < n_sz; ++i) {
                col[i].re = alpha * rj[i];
                col[i].im = need_im ? (alpha * (wj[i] - W[i * n_sz + j])) : 0.0;
            }
        } else if (beta == 1.0) {
            col[j].re += alpha * rj[j];
            for (size_t i = j + 1u; i < n_sz; ++i) {
                col[i].re += alpha * rj[i];
                if (need_im) col[i].im += alpha * (wj[i] - W[i * n_sz + j]);
            }
        } else {
            col[j].re = alpha * rj[j] + beta * col[j].re;
            col[j].im = beta * col[j].im;
            for (size_t i = j + 1u; i < n_sz; ++i) {
                col[i].re = alpha * rj[i] + beta * col[i].re;
                col[i].im = (need_im ? (alpha * (wj[i] - W[i * n_sz + j])) : 0.0) + beta * col[i].im;
            }
        }
    }
}

static int zherk_lower_direct_sme(
    int n, int k, double alpha, const ozaki_complex64_t *A, int lda,
    double beta, ozaki_complex64_t *C, int ldc) {
    const size_t n_sz = (size_t)n;
    const size_t nk = n_sz * (size_t)k;
    const size_t nn = n_sz * n_sz;
    const size_t total_doubles = 2u * nk + 2u * nn;
    sme_cache *lease = NULL;
    double *scratch = sme_borrow(SME_ZGEMM, total_doubles, &lease);
    if (!scratch) return -2;

    double *Ar = scratch;
    double *Ai = Ar + nk;
    double *R  = Ai + nk;
    double *W  = R + nn;

    double max_ar = 0.0, max_ai = 0.0;
    bool a_fin = true;
    deinterleave_contiguous_planar(n, k, A, lda, false, Ar, Ai, NULL, &max_ar, &max_ai, &a_fin);

    const bool has_re = !a_fin || (max_ar > 0.0);
    const bool has_im = !a_fin || (max_ai > 0.0);
    const bool use_sme_syrk = (ozaki_cpu_sme_neon_available() != 0);

    int rc = 0;
    bool r_init = false;
    if (has_re) {
        rc = use_sme_syrk
            ? ozaki_sme_neon_syrk_lower(n, k, 1.0, Ar, n, 0.0, R, n)
            : sme_update(SME_PLANAR_UPDATE, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, n, n, k, 1.0, Ar, n, Ar, n, 0.0, R, n);
        r_init = true;
    }
    if (rc == 0 && has_im) {
        rc = use_sme_syrk
            ? ozaki_sme_neon_syrk_lower(n, k, 1.0, Ai, n, r_init ? 1.0 : 0.0, R, n)
            : sme_update(SME_PLANAR_UPDATE, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, n, n, k, 1.0, Ai, n, Ai, n,
                                  r_init ? 1.0 : 0.0, R, n);
        r_init = true;
    }
    if (rc == 0 && !r_init) {
        memset(R, 0, nn * sizeof(double));
    }

    const bool need_im = has_re && has_im;
    if (rc == 0 && need_im) {
        rc = sme_update(SME_PLANAR_UPDATE,
            OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, n, n, k, 1.0, Ai, n, Ar, n, 0.0, W, n);
    }

    if (rc == 0) {
        const size_t ldc_sz = (size_t)ldc;
#if OZAKI_SME_HAVE_GCD_NEON
        sme_each_range(n_sz, n >= 128, 16, ^(size_t first, size_t end) {
            zherk_direct_epilogue_cols(first, end, n_sz, ldc_sz, alpha, beta, need_im, R, W, C);
        });
#else
        zherk_direct_epilogue_cols(0u, n_sz, n_sz, ldc_sz, alpha, beta, need_im, R, W, C);
#endif
    }

    sme_release(scratch, lease);
    return rc;
}

static void ztrsm_right_lower_conjtrans_leaf_range(
    size_t m_sz, int n, size_t t0, size_t t1,
    const ozaki_complex64_t *diag_ptr, const ozaki_complex64_t *lp_ptr,
    ozaki_complex64_t *B, size_t ldb_sz) {
    const size_t r_tile = 32u;
    const size_t n_sz = (size_t)n;
    ozaki_complex64_t tmp[SME_RIGHT_TRSM_BLOCK][32];

    for (size_t t = t0; t < t1; ++t) {
        const size_t r0 = t * r_tile;
        const size_t len = (r0 + r_tile <= m_sz) ? r_tile : (m_sz - r0);
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(tmp[j], B + j * ldb_sz + r0, len * sizeof(ozaki_complex64_t));
        }
        for (int k = 0; k < n; ++k) {
            const ozaki_complex64_t dconj = z_conj(diag_ptr[k]);
            ozaki_complex64_t *tk = tmp[k];
            const bool fast = z_can_invert(dconj) && z_can_multiply_inverse((const double *)tk, 2 * len);
            if (!fast) {
                for (size_t r = 0; r < len; ++r) tk[r] = ozaki_z_div(tk[r], dconj);
            } else if (dconj.im == 0.0) {
                const double inv = 1.0 / dconj.re;
#if OZAKI_SME_HAVE_GCD_NEON
                const float64x2_t vinv = vdupq_n_f64(inv);
                for (size_t r = 0; r < len; ++r) {
                    vst1q_f64((double *)(tk + r), vmulq_f64(vld1q_f64((const double *)(tk + r)), vinv));
                }
#else
                for (size_t r = 0; r < len; ++r) {
                    tk[r].re *= inv;
                    tk[r].im *= inv;
                }
#endif
            } else {
                const ozaki_complex64_t inv = ozaki_smith_div((ozaki_complex64_t){1.0, 0.0}, dconj);
                for (size_t r = 0; r < len; ++r) tk[r] = z_mul(tk[r], inv);
            }

            const ozaki_complex64_t *lk = lp_ptr + (size_t)k * n_sz;
            for (int j = k + 1; j < n; ++j) {
                const double sr = lk[j].re;
                const double si = lk[j].im;
                if (sr == 0.0 && si == 0.0) continue;
                ozaki_complex64_t *tj = tmp[j];
#if OZAKI_SME_HAVE_GCD_NEON
                const float64x2_t vsr = vdupq_n_f64(sr);
                const float64x2_t vsi = vdupq_n_f64(si);
                size_t r = 0;
                for (; r + 1u < len; r += 2u) {
                    const float64x2x2_t kv = vld2q_f64((const double *)(tk + r));
                    float64x2x2_t jv = vld2q_f64((const double *)(tj + r));
                    jv.val[0] = vfmsq_f64(vfmsq_f64(jv.val[0], kv.val[0], vsr), kv.val[1], vsi);
                    jv.val[1] = vfmaq_f64(vfmsq_f64(jv.val[1], kv.val[1], vsr), kv.val[0], vsi);
                    vst2q_f64((double *)(tj + r), jv);
                }
                if (r < len) {
                    const double xr = tk[r].re, xi = tk[r].im;
                    tj[r].re -= (xr * sr + xi * si);
                    tj[r].im -= (xi * sr - xr * si);
                }
#else
                for (size_t r = 0; r < len; ++r) {
                    const double xr = tk[r].re, xi = tk[r].im;
                    tj[r].re -= (xr * sr + xi * si);
                    tj[r].im -= (xi * sr - xr * si);
                }
#endif
            }
        }
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(B + j * ldb_sz + r0, tmp[j], len * sizeof(ozaki_complex64_t));
        }
    }
}

static void ztrsm_right_lower_conjtrans_leaf(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    ozaki_complex64_t diag[SME_RIGHT_TRSM_BLOCK];
    ozaki_complex64_t lp[SME_RIGHT_TRSM_BLOCK * SME_RIGHT_TRSM_BLOCK];
    for (int k = 0; k < n; ++k) {
        const ozaki_complex64_t *lk = L + (size_t)k * (size_t)ldl;
        diag[k] = lk[k];
        ozaki_complex64_t *dst = lp + (size_t)k * (size_t)n;
        for (int j = k + 1; j < n; ++j) dst[j] = lk[j];
    }
    const size_t ldb_sz = (size_t)ldb;
    const size_t m_sz = (size_t)m;
    const size_t r_tile = 32u;
    const size_t ntiles = (m_sz + r_tile - 1u) / r_tile;
#if OZAKI_SME_HAVE_GCD_NEON
    const ozaki_complex64_t *diag_ptr = diag, *lp_ptr = lp;
    sme_each_range(ntiles, m >= 256 && ntiles > 4u, 4, ^(size_t first, size_t end) {
        ztrsm_right_lower_conjtrans_leaf_range(m_sz, n, first, end, diag_ptr, lp_ptr, B, ldb_sz);
    });
#else
    ztrsm_right_lower_conjtrans_leaf_range(m_sz, n, 0u, ntiles, diag, lp, B, ldb_sz);
#endif
}

/* 4-column unrolled NEON leaf for unit lower-triangular left-TRSM (m <= 64). */
static void ztrsm_left_lower_unit_leaf_range(
    int m, size_t c0, size_t c1, const ozaki_complex64_t *lp_ptr,
    ozaki_complex64_t *B, size_t ldb_sz) {
    const size_t m_sz = (size_t)m;
    ozaki_complex64_t tmp[4][SME_LEFT_TRSM_BLOCK];
    size_t c = c0;
    for (; c + 3u < c1; c += 4u) {
        ozaki_complex64_t *b0 = B + (c + 0u) * ldb_sz;
        ozaki_complex64_t *b1 = B + (c + 1u) * ldb_sz;
        ozaki_complex64_t *b2 = B + (c + 2u) * ldb_sz;
        ozaki_complex64_t *b3 = B + (c + 3u) * ldb_sz;
        memcpy(tmp[0], b0, m_sz * sizeof(ozaki_complex64_t));
        memcpy(tmp[1], b1, m_sz * sizeof(ozaki_complex64_t));
        memcpy(tmp[2], b2, m_sz * sizeof(ozaki_complex64_t));
        memcpy(tmp[3], b3, m_sz * sizeof(ozaki_complex64_t));
        for (int k = 0; k < m; ++k) {
            const ozaki_complex64_t *lk = lp_ptr + (size_t)k * m_sz;
            const double sr0 = tmp[0][k].re, si0 = tmp[0][k].im;
            const double sr1 = tmp[1][k].re, si1 = tmp[1][k].im;
            const double sr2 = tmp[2][k].re, si2 = tmp[2][k].im;
            const double sr3 = tmp[3][k].re, si3 = tmp[3][k].im;
#if OZAKI_SME_HAVE_GCD_NEON
            const float64x2_t vr0 = vdupq_n_f64(sr0), vi0 = vdupq_n_f64(si0);
            const float64x2_t vr1 = vdupq_n_f64(sr1), vi1 = vdupq_n_f64(si1);
            const float64x2_t vr2 = vdupq_n_f64(sr2), vi2 = vdupq_n_f64(si2);
            const float64x2_t vr3 = vdupq_n_f64(sr3), vi3 = vdupq_n_f64(si3);
            int i = k + 1;
            for (; i + 1 < m; i += 2) {
                const float64x2x2_t lv = vld2q_f64((const double *)(lk + i));
                float64x2x2_t t0 = vld2q_f64((const double *)(tmp[0] + i));
                float64x2x2_t t1 = vld2q_f64((const double *)(tmp[1] + i));
                float64x2x2_t t2 = vld2q_f64((const double *)(tmp[2] + i));
                float64x2x2_t t3 = vld2q_f64((const double *)(tmp[3] + i));
                t0.val[0] = vfmaq_f64(vfmsq_f64(t0.val[0], lv.val[0], vr0), lv.val[1], vi0);
                t0.val[1] = vfmsq_f64(vfmsq_f64(t0.val[1], lv.val[0], vi0), lv.val[1], vr0);
                t1.val[0] = vfmaq_f64(vfmsq_f64(t1.val[0], lv.val[0], vr1), lv.val[1], vi1);
                t1.val[1] = vfmsq_f64(vfmsq_f64(t1.val[1], lv.val[0], vi1), lv.val[1], vr1);
                t2.val[0] = vfmaq_f64(vfmsq_f64(t2.val[0], lv.val[0], vr2), lv.val[1], vi2);
                t2.val[1] = vfmsq_f64(vfmsq_f64(t2.val[1], lv.val[0], vi2), lv.val[1], vr2);
                t3.val[0] = vfmaq_f64(vfmsq_f64(t3.val[0], lv.val[0], vr3), lv.val[1], vi3);
                t3.val[1] = vfmsq_f64(vfmsq_f64(t3.val[1], lv.val[0], vi3), lv.val[1], vr3);
                vst2q_f64((double *)(tmp[0] + i), t0);
                vst2q_f64((double *)(tmp[1] + i), t1);
                vst2q_f64((double *)(tmp[2] + i), t2);
                vst2q_f64((double *)(tmp[3] + i), t3);
            }
            if (i < m) {
                const double lr = lk[i].re, li = lk[i].im;
                tmp[0][i].re -= (lr * sr0 - li * si0); tmp[0][i].im -= (lr * si0 + li * sr0);
                tmp[1][i].re -= (lr * sr1 - li * si1); tmp[1][i].im -= (lr * si1 + li * sr1);
                tmp[2][i].re -= (lr * sr2 - li * si2); tmp[2][i].im -= (lr * si2 + li * sr2);
                tmp[3][i].re -= (lr * sr3 - li * si3); tmp[3][i].im -= (lr * si3 + li * sr3);
            }
#else
            for (int i = k + 1; i < m; ++i) {
                const double lr = lk[i].re, li = lk[i].im;
                tmp[0][i].re -= (lr * sr0 - li * si0); tmp[0][i].im -= (lr * si0 + li * sr0);
                tmp[1][i].re -= (lr * sr1 - li * si1); tmp[1][i].im -= (lr * si1 + li * sr1);
                tmp[2][i].re -= (lr * sr2 - li * si2); tmp[2][i].im -= (lr * si2 + li * sr2);
                tmp[3][i].re -= (lr * sr3 - li * si3); tmp[3][i].im -= (lr * si3 + li * sr3);
            }
#endif
        }
        memcpy(b0, tmp[0], m_sz * sizeof(ozaki_complex64_t));
        memcpy(b1, tmp[1], m_sz * sizeof(ozaki_complex64_t));
        memcpy(b2, tmp[2], m_sz * sizeof(ozaki_complex64_t));
        memcpy(b3, tmp[3], m_sz * sizeof(ozaki_complex64_t));
    }
    for (; c < c1; ++c) {
        ozaki_complex64_t *bc = B + c * ldb_sz;
        memcpy(tmp[0], bc, m_sz * sizeof(ozaki_complex64_t));
        for (int k = 0; k < m; ++k) {
            const double sr = tmp[0][k].re, si = tmp[0][k].im;
            if (sr == 0.0 && si == 0.0) continue;
            const ozaki_complex64_t *lk = lp_ptr + (size_t)k * m_sz;
            for (int i = k + 1; i < m; ++i) {
                tmp[0][i].re -= (lk[i].re * sr - lk[i].im * si);
                tmp[0][i].im -= (lk[i].re * si + lk[i].im * sr);
            }
        }
        memcpy(bc, tmp[0], m_sz * sizeof(ozaki_complex64_t));
    }
}

static void ztrsm_left_lower_unit_leaf(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    ozaki_complex64_t lp[SME_LEFT_TRSM_BLOCK * SME_LEFT_TRSM_BLOCK];
    for (int k = 0; k < m; ++k) {
        const ozaki_complex64_t *lk = L + (size_t)k * (size_t)ldl;
        ozaki_complex64_t *dst = lp + (size_t)k * (size_t)m;
        for (int i = k + 1; i < m; ++i) dst[i] = lk[i];
    }
    const size_t ldb_sz = (size_t)ldb;
    const size_t n_sz = (size_t)n;
#if OZAKI_SME_HAVE_GCD_NEON
    const ozaki_complex64_t *lp_ptr = lp;
    sme_each_range(n_sz, n >= 128, 32, ^(size_t first, size_t end) {
        ztrsm_left_lower_unit_leaf_range(m, first, end, lp_ptr, B, ldb_sz);
    });
#else
    ztrsm_left_lower_unit_leaf_range(m, 0u, n_sz, lp, B, ldb_sz);
#endif
}

static void ztrsm_left_lower_notrans_leaf(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    ozaki_complex64_t diag[SME_LEFT_TRSM_BLOCK];
    ozaki_complex64_t lp[SME_LEFT_TRSM_BLOCK * SME_LEFT_TRSM_BLOCK];
    for (int k = 0; k < m; ++k) {
        const ozaki_complex64_t *lk = L + (size_t)k * (size_t)ldl;
        diag[k] = lk[k];
        ozaki_complex64_t *dst = lp + (size_t)k * (size_t)m;
        for (int i = k + 1; i < m; ++i) dst[i] = lk[i];
    }
    const size_t ldb_sz = (size_t)ldb;
    const size_t m_sz = (size_t)m;
    for (int c = 0; c < n; ++c) {
        ozaki_complex64_t *bc = B + (size_t)c * ldb_sz;
        for (int k = 0; k < m; ++k) {
            const ozaki_complex64_t dk = diag[k];
            const ozaki_complex64_t xk = (dk.im == 0.0)
                ? (ozaki_complex64_t){bc[k].re / dk.re, bc[k].im / dk.re}
                : ozaki_z_div(bc[k], dk);
            bc[k] = xk;
            if (xk.re == 0.0 && xk.im == 0.0) continue;
            const ozaki_complex64_t *lk = lp + (size_t)k * m_sz;
            for (int i = k + 1; i < m; ++i) {
                bc[i].re -= (lk[i].re * xk.re - lk[i].im * xk.im);
                bc[i].im -= (lk[i].re * xk.im + lk[i].im * xk.re);
            }
        }
    }
}

static void ztrsm_left_lower_conjtrans_leaf(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    const size_t ldl_sz = (size_t)ldl;
    const size_t ldb_sz = (size_t)ldb;
    for (int c = 0; c < n; ++c) {
        ozaki_complex64_t *bc = B + (size_t)c * ldb_sz;
        for (int i = m - 1; i >= 0; --i) {
            const ozaki_complex64_t *li = L + (size_t)i * ldl_sz;
            double sr = bc[i].re;
            double si = bc[i].im;
            for (int k = i + 1; k < m; ++k) {
                const double lr = li[k].re;
                const double lmi = -li[k].im;
                const double xr = bc[k].re;
                const double xi = bc[k].im;
                sr -= (lr * xr - lmi * xi);
                si -= (lr * xi + lmi * xr);
            }
            const ozaki_complex64_t dconj = z_conj(li[i]);
            bc[i] = (dconj.im == 0.0)
                ? (ozaki_complex64_t){sr / dconj.re, si / dconj.re}
                : ozaki_z_div((ozaki_complex64_t){sr, si}, dconj);
        }
    }
}

static void ztrsm_left_upper_leaf(
    int m, int n, const ozaki_complex64_t *U, int ldu, ozaki_complex64_t *B, int ldb) {
    const size_t ldu_sz = (size_t)ldu;
    const size_t ldb_sz = (size_t)ldb;
    for (int c = 0; c < n; ++c) {
        ozaki_complex64_t *bc = B + (size_t)c * ldb_sz;
        for (int k = m - 1; k >= 0; --k) {
            const ozaki_complex64_t *uk = U + (size_t)k * ldu_sz;
            const ozaki_complex64_t xk = ozaki_z_div(bc[k], uk[k]);
            bc[k] = xk;
            if (xk.re == 0.0 && xk.im == 0.0) continue;
            for (int i = 0; i < k; ++i) {
                bc[i].re -= (uk[i].re * xk.re - uk[i].im * xk.im);
                bc[i].im -= (uk[i].re * xk.im + uk[i].im * xk.re);
            }
        }
    }
}

/* Zero-Spill Lane-FMA + 6-Super-Core Barrier Team Complex Tall-Panel LU Leaf */

static void zgetrf_leaf_update_rows(
    ozaki_complex64_t *buf, size_t ld, int jb0, int kb,
    int c_start, int c_end, int r0, int r1) {
    if (r0 >= r1) return;
    const ozaki_complex64_t *L_cols[8];
    for (int k = 0; k < kb; ++k) {
        L_cols[k] = buf + (size_t)(jb0 + k) * ld;
    }
    int c = c_start;
#if OZAKI_SME_HAVE_GCD_NEON
    /* 2-column unrolled lane-FMA: 16 vector regs for u0[8],u1[8] + 6 live regs = 22 <= 32 (ZERO SPILLS!) */
    for (; c + 1 < c_end; c += 2) {
        ozaki_complex64_t *c0 = buf + (size_t)(c + 0) * ld;
        ozaki_complex64_t *c1 = buf + (size_t)(c + 1) * ld;
        float64x2_t u0[8], u1[8];
        double ur0[8], ui0[8], ur1[8], ui1[8];
        for (int k = 0; k < kb; ++k) {
            ur0[k] = c0[jb0 + k].re; ui0[k] = c0[jb0 + k].im;
            ur1[k] = c1[jb0 + k].re; ui1[k] = c1[jb0 + k].im;
            u0[k] = vld1q_f64((const double *)(c0 + jb0 + k));
            u1[k] = vld1q_f64((const double *)(c1 + jb0 + k));
        }
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            float64x2x2_t a0 = vld2q_f64((const double *)(c0 + r));
            float64x2x2_t a1 = vld2q_f64((const double *)(c1 + r));
            for (int k = 0; k < kb; ++k) {
                const float64x2x2_t lv = vld2q_f64((const double *)(L_cols[k] + r));
                a0.val[0] = vfmaq_laneq_f64(vfmsq_laneq_f64(a0.val[0], lv.val[0], u0[k], 0), lv.val[1], u0[k], 1);
                a0.val[1] = vfmsq_laneq_f64(vfmsq_laneq_f64(a0.val[1], lv.val[0], u0[k], 1), lv.val[1], u0[k], 0);
                a1.val[0] = vfmaq_laneq_f64(vfmsq_laneq_f64(a1.val[0], lv.val[0], u1[k], 0), lv.val[1], u1[k], 1);
                a1.val[1] = vfmsq_laneq_f64(vfmsq_laneq_f64(a1.val[1], lv.val[0], u1[k], 1), lv.val[1], u1[k], 0);
            }
            vst2q_f64((double *)(c0 + r), a0);
            vst2q_f64((double *)(c1 + r), a1);
        }
        if (r < r1) {
            double x0r = c0[r].re, x0i = c0[r].im, x1r = c1[r].re, x1i = c1[r].im;
            for (int k = 0; k < kb; ++k) {
                const double lr = L_cols[k][r].re, li = L_cols[k][r].im;
                x0r -= (lr * ur0[k] - li * ui0[k]); x0i -= (lr * ui0[k] + li * ur0[k]);
                x1r -= (lr * ur1[k] - li * ui1[k]); x1i -= (lr * ui1[k] + li * ur1[k]);
            }
            c0[r].re = x0r; c0[r].im = x0i; c1[r].re = x1r; c1[r].im = x1i;
        }
    }
#endif
    for (; c < c_end; ++c) {
        ozaki_complex64_t *cc = buf + (size_t)c * ld;
        double ur[8], ui[8];
        for (int k = 0; k < kb; ++k) {
            ur[k] = cc[jb0 + k].re;
            ui[k] = cc[jb0 + k].im;
        }
#if OZAKI_SME_HAVE_GCD_NEON
        float64x2_t uc[8];
        for (int k = 0; k < kb; ++k) {
            uc[k] = vld1q_f64((const double *)(cc + jb0 + k));
        }
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            float64x2x2_t av = vld2q_f64((const double *)(cc + r));
            for (int k = 0; k < kb; ++k) {
                const float64x2x2_t lv = vld2q_f64((const double *)(L_cols[k] + r));
                av.val[0] = vfmaq_laneq_f64(vfmsq_laneq_f64(av.val[0], lv.val[0], uc[k], 0), lv.val[1], uc[k], 1);
                av.val[1] = vfmsq_laneq_f64(vfmsq_laneq_f64(av.val[1], lv.val[0], uc[k], 1), lv.val[1], uc[k], 0);
            }
            vst2q_f64((double *)(cc + r), av);
        }
        if (r < r1) {
            double vr = cc[r].re, vi = cc[r].im;
            for (int k = 0; k < kb; ++k) {
                const double lr = L_cols[k][r].re, li = L_cols[k][r].im;
                vr -= (lr * ur[k] - li * ui[k]);
                vi -= (lr * ui[k] + li * ur[k]);
            }
            cc[r].re = vr; cc[r].im = vi;
        }
#else
        for (int r = r0; r < r1; ++r) {
            double vr = cc[r].re, vi = cc[r].im;
            for (int k = 0; k < kb; ++k) {
                const double lr = L_cols[k][r].re, li = L_cols[k][r].im;
                vr -= (lr * ur[k] - li * ui[k]);
                vi -= (lr * ui[k] + li * ur[k]);
            }
            cc[r].re = vr; cc[r].im = vi;
        }
#endif
    }
}

typedef struct {
    double mag;
    int row;
    bool can_scale;
} z_pivot;

/* Collect the range for inverse multiplication during the pivot scan.
 * A change in the winning row doesn't change the column's range. */
static z_pivot z_izamax_neon_range(const ozaki_complex64_t *cj, int start, int end) {
    z_pivot best = {-1.0, -1, true};
    if (start >= end) return best;
    best.mag = z_abs1(cj[start]);
    best.row = start;
    int i = start + 1;
    double min_abs = fmin(fabs(cj[start].re), fabs(cj[start].im));
#if OZAKI_SME_HAVE_GCD_NEON
    float64x2_t lo = vdupq_n_f64(min_abs);
    for (; end - i >= 16; i += 16) {
        float64x2_t hi = vdupq_n_f64(0.0);
        for (int r = i; r < i + 16; r += 2) {
            const float64x2x2_t z = vld2q_f64((const double *)(cj + r));
            const float64x2_t ar = vabsq_f64(z.val[0]), ai = vabsq_f64(z.val[1]);
            lo = vminnmq_f64(lo, vminnmq_f64(ar, ai));
            hi = vmaxnmq_f64(hi, vaddq_f64(ar, ai));
        }
        if (vmaxnmvq_f64(hi) > best.mag) {
            for (int r = i; r < i + 16; ++r) {
                const double v = z_abs1(cj[r]);
                if (v > best.mag) { best.mag = v; best.row = r; }
            }
        }
    }
    min_abs = vminnmvq_f64(lo);
#endif
    for (; i < end; ++i) {
        const double v = z_abs1(cj[i]);
        min_abs = fmin(min_abs, fmin(fabs(cj[i].re), fabs(cj[i].im)));
        if (v > best.mag) { best.mag = v; best.row = i; }
    }
    best.can_scale = best.mag <= OZAKI_DIV_MAX &&
        (min_abs >= OZAKI_DIV_MIN || z_can_multiply_inverse((const double *)(cj + start), 2u * (end - start)));
    return best;
}

// If several finite components overflow |Re| + |Im|, compare them at
// half scale. Scan in row order to preserve first-winner tie breaking.
static int z_pivot_row(const ozaki_complex64_t *cj, int j, int m, z_pivot pick) {
    if (!isinf(pick.mag)) return pick.row;
    double best = -1.0;
    int row = j;
    for (int r = j; r < m; ++r) {
        const double v = 0.5 * fabs(cj[r].re) + 0.5 * fabs(cj[r].im);
        if (v > best) { best = v; row = r; }
    }
    return row;
}

/* Fused single-pass scale + mini-panel rank-1 update over rows [r0, r1) keeping
 * scaled L(r, j) hot in NEON registers (ZERO reload of column j!). */
static void zgetrf_scale_and_rank1_rows(
    ozaki_complex64_t *buf, size_t ld, int j, int jb_end,
    ozaki_complex64_t diag, bool fast_inv, ozaki_complex64_t inv,
    const ozaki_complex64_t *u_row, int r0, int r1) {
    if (r0 >= r1) return;
    ozaki_complex64_t *cj = buf + (size_t)j * ld;
    const int rem_cols = jb_end - (j + 1);
    ozaki_complex64_t *cols[7];
    double sur[7], sui[7];
#if OZAKI_SME_HAVE_GCD_NEON
    float64x2_t vu[7];
#endif
    int active = 0;
    for (int c = 0; c < rem_cols; ++c) {
        const double ur = u_row[c].re;
        const double ui = u_row[c].im;
        if (ur != 0.0 || ui != 0.0) {
            cols[active] = buf + (size_t)(j + 1 + c) * ld;
            sur[active] = ur;
            sui[active] = ui;
#if OZAKI_SME_HAVE_GCD_NEON
            vu[active] = vld1q_f64((const double *)(u_row + c));
#endif
            ++active;
        }
    }

#if OZAKI_SME_HAVE_GCD_NEON
    if (fast_inv) {
        const float64x2_t vir = vdupq_n_f64(inv.re);
        const float64x2_t vii = vdupq_n_f64(inv.im);
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            const float64x2x2_t zv = vld2q_f64((const double *)(cj + r));
            float64x2x2_t lv;
            lv.val[0] = vfmsq_f64(vmulq_f64(zv.val[0], vir), zv.val[1], vii);
            lv.val[1] = vfmaq_f64(vmulq_f64(zv.val[0], vii), zv.val[1], vir);
            vst2q_f64((double *)(cj + r), lv);
            for (int a = 0; a < active; ++a) {
                ozaki_complex64_t *cc = cols[a];
                float64x2x2_t av = vld2q_f64((const double *)(cc + r));
                av.val[0] = vfmaq_laneq_f64(vfmsq_laneq_f64(av.val[0], lv.val[0], vu[a], 0), lv.val[1], vu[a], 1);
                av.val[1] = vfmsq_laneq_f64(vfmsq_laneq_f64(av.val[1], lv.val[0], vu[a], 1), lv.val[1], vu[a], 0);
                vst2q_f64((double *)(cc + r), av);
            }
        }
        if (r < r1) {
            const ozaki_complex64_t lv = z_mul(cj[r], inv);
            cj[r] = lv;
            for (int a = 0; a < active; ++a) {
                cols[a][r].re -= (lv.re * sur[a] - lv.im * sui[a]);
                cols[a][r].im -= (lv.re * sui[a] + lv.im * sur[a]);
            }
        }
        return;
    }
#endif
    for (int r = r0; r < r1; ++r) {
        const ozaki_complex64_t lv = fast_inv ? z_mul(cj[r], inv) : ozaki_z_div(cj[r], diag);
        cj[r] = lv;
        for (int a = 0; a < active; ++a) {
            cols[a][r].re -= (lv.re * sur[a] - lv.im * sui[a]);
            cols[a][r].im -= (lv.re * sui[a] + lv.im * sur[a]);
        }
    }
}

static inline void zgetrf_finish_block(
    ozaki_complex64_t *buf, size_t ld, int n, int jb0, int kb,
    const int *ipiv, int tid, int nt) {
    const int jb_end = jb0 + kb;
    const sme_lu_columns cols = sme_lu_partition(n, jb0, jb_end, tid, nt);
    for (size_t c = cols.left.first; c < cols.left.end; ++c) {
        sme_lu_pivot_column(buf + c * ld, NULL, sizeof(*buf), jb0, jb_end, ipiv);
    }
    /* The serial interleaved leaf swaps all right columns before TRSM. */
    if (nt == 1) {
        for (size_t c = cols.right.first; c < cols.right.end; ++c) {
            sme_lu_pivot_column(buf + c * ld, NULL, sizeof(*buf), jb0, jb_end, ipiv);
        }
    }
    for (size_t c = cols.right.first; c < cols.right.end; ++c) {
        ozaki_complex64_t *col = buf + c * ld;
        if (nt > 1) sme_lu_pivot_column(col, NULL, sizeof(*col), jb0, jb_end, ipiv);
        ozaki_complex64_t *ucol = col + jb0;
        for (int k = 0; k < kb; ++k) {
            const double sr = ucol[k].re, si = ucol[k].im;
            if (sr == 0.0 && si == 0.0) continue;
            const ozaki_complex64_t *lk = buf + (size_t)(jb0 + k) * ld + jb0;
            for (int i = k + 1; i < kb; ++i) {
                ucol[i].re -= (lk[i].re * sr - lk[i].im * si);
                ucol[i].im -= (lk[i].re * si + lk[i].im * sr);
            }
        }
    }
}

#if OZAKI_SME_HAVE_GCD_NEON
typedef struct {
    ozaki_complex64_t *buf;
    size_t ld;
    int m;
    int n;
    int k_min;
    int *ipiv;
    int info;
    bool entered_full_width;
    ozaki_complex64_t cur_diag;
    bool cur_fast_inv;
    ozaki_complex64_t cur_inv;
    ozaki_complex64_t cur_u[8];
    z_pivot local[SME_ALL_TEAM_MAX];
    sme_team_barrier_t bar;
} zgetrf_leaf_team_ctx_t;

static void zgetrf_leaf_team_worker(int tid, int nthreads, void *opaque) {
    zgetrf_leaf_team_ctx_t *ctx = (zgetrf_leaf_team_ctx_t *)opaque;
    if (nthreads != ctx->bar.nthreads) return;
    if (tid == 0) ctx->entered_full_width = true;
    ozaki_complex64_t *buf = ctx->buf;
    const size_t ld = ctx->ld;
    const int m = ctx->m;
    const int n = ctx->n;
    const int k_min = ctx->k_min;
    int *ipiv = ctx->ipiv;

    const sme_range owned = sme_partition(m, tid, nthreads);
    const int r0 = (int)owned.first & ~1;
    const int r1 = tid == nthreads - 1 ? m : ((int)owned.end & ~1);
    int local_sense = 0;

    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = min_int(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        for (int j = jb0; j < jb_end; ++j) {
            const ozaki_complex64_t *cj = buf + (size_t)j * ld;
            const int sr = (r0 > j) ? r0 : j;
            ctx->local[tid] = z_izamax_neon_range(cj, sr, r1);

            sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);

            if (tid == 0) {
                z_pivot pick = {z_abs1(cj[j]), j, true};
                for (int t = 0; t < nthreads; ++t) {
                    const z_pivot local = ctx->local[t];
                    pick.can_scale &= local.can_scale;
                    if (local.mag > pick.mag) {
                        pick.mag = local.mag;
                        pick.row = local.row;
                    }
                }
                const int piv = z_pivot_row(cj, j, m, pick);
                ipiv[j] = piv;
                sme_lu_swap_rows(buf, NULL, ld, sizeof(*buf), jb0, jb_end, j, piv);
                const ozaki_complex64_t diag = buf[(size_t)j * ld + (size_t)j];
                ctx->cur_diag = diag;
                if (diag.re == 0.0 && diag.im == 0.0) {
                    if (ctx->info == 0) ctx->info = j + 1;
                    ctx->cur_fast_inv = false;
                } else {
                    ctx->cur_fast_inv = pick.can_scale;
                    ctx->cur_inv = ctx->cur_fast_inv
                        ? ozaki_smith_div((ozaki_complex64_t){1.0, 0.0}, diag)
                        : (ozaki_complex64_t){0.0, 0.0};
                    for (int c = j + 1; c < jb_end; ++c) {
                        ctx->cur_u[c - (j + 1)] = buf[(size_t)c * ld + (size_t)j];
                    }
                }
            }

            sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);

            const ozaki_complex64_t diag = ctx->cur_diag;
            if ((diag.re != 0.0 || diag.im != 0.0) && j + 1 < m) {
                const int ur0 = (r0 > j + 1) ? r0 : (j + 1);
                zgetrf_scale_and_rank1_rows(
                    buf, ld, j, jb_end, diag, ctx->cur_fast_inv, ctx->cur_inv,
                    ctx->cur_u, ur0, r1);
            }

            sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);
        }

        zgetrf_finish_block(buf, ld, n, jb0, kb, ipiv, tid, nthreads);

        sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);

        if (jb_end < n && jb_end < m) {
            const int tr0 = (r0 > jb_end) ? r0 : jb_end;
            zgetrf_leaf_update_rows(buf, ld, jb0, kb, jb_end, n, tr0, r1);
            sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);
        }
    }
}
#endif

static int zgetrf_panel_leaf(
    int m, int n, ozaki_complex64_t *A, int lda, int *ipiv, bool in_packed_buf) {
    const int k_min = min_int(m, n);
    ozaki_complex64_t *buf = A;
    size_t ld = (size_t)lda;
    ozaki_complex64_t stack_buf[136 * SME_GETRF_PANEL_BLOCK];
    bool heap_buf = false;
    sme_cache *lease = NULL;
    const bool need_copy = !in_packed_buf;

    if (need_copy) {
        ld = sme_panel_ld(m, sizeof(*A));
        if (ld <= 136u && n <= SME_GETRF_PANEL_BLOCK) {
            buf = stack_buf;
        } else {
            if ((size_t)n > SIZE_MAX / (ld * sizeof(ozaki_complex64_t))) return -2;
            buf = sme_borrow(SME_ZPANEL, ld * (size_t)n, &lease);
            if (!buf) return -2;
            heap_buf = true;
        }
#if OZAKI_SME_HAVE_GCD_NEON
        sme_copy_panel(buf, ld, A, (size_t)lda, m, n, sizeof(ozaki_complex64_t));
#else
        for (int c = 0; c < n; ++c) {
            memcpy(buf + (size_t)c * ld, A + (size_t)c * (size_t)lda,
                   (size_t)m * sizeof(ozaki_complex64_t));
        }
#endif
    }

    int info = 0;
#if OZAKI_SME_HAVE_GCD_NEON
    if (m >= 1024 && k_min >= 8) {
        const int team_n = sme_panel_threads();
        if (team_n >= 2) {
            zgetrf_leaf_team_ctx_t ctx;
            memset(&ctx, 0, sizeof(ctx));
            ctx.buf = buf;
            ctx.ld = ld;
            ctx.m = m;
            ctx.n = n;
            ctx.k_min = k_min;
            ctx.ipiv = ipiv;
            sme_team_barrier_init(&ctx.bar, team_n);
            if (ozaki_sme_run_team(team_n, zgetrf_leaf_team_worker, &ctx) == 0 &&
                ctx.entered_full_width) {
                info = ctx.info;
                goto done;
            }
        }
    }
#endif

    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = min_int(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        for (int j = jb0; j < jb_end; ++j) {
            ozaki_complex64_t *cj = buf + (size_t)j * ld;
            const z_pivot pick = z_izamax_neon_range(cj, j, m);
            const int piv = z_pivot_row(cj, j, m, pick);
            ipiv[j] = piv;
            sme_lu_swap_rows(buf, NULL, ld, sizeof(*buf), jb0, jb_end, j, piv);
            const ozaki_complex64_t diag = cj[j];
            if (diag.re == 0.0 && diag.im == 0.0) {
                if (info == 0) info = j + 1;
                continue;
            }
            if (j + 1 >= m) continue;

            const bool fast_inv = pick.can_scale;
            const ozaki_complex64_t inv = fast_inv
                ? ozaki_smith_div((ozaki_complex64_t){1.0, 0.0}, diag)
                : (ozaki_complex64_t){0.0, 0.0};
            ozaki_complex64_t u_row[8];
            for (int c = j + 1; c < jb_end; ++c) {
                u_row[c - (j + 1)] = buf[(size_t)c * ld + (size_t)j];
            }
            zgetrf_scale_and_rank1_rows(buf, ld, j, jb_end, diag, fast_inv, inv, u_row, j + 1, m);
        }

        zgetrf_finish_block(buf, ld, n, jb0, kb, ipiv, 0, 1);
        const int n_right = n - jb_end;
        if (n_right > 0) {
            const int m_rem = m - jb_end;
            if (m_rem > 0) {
#if OZAKI_SME_HAVE_GCD_NEON
                if (m_rem >= 1024 && n_right >= 4) {
                    const size_t r_chunk = 512u;
                    const size_t nchunks = ((size_t)m_rem + r_chunk - 1u) / r_chunk;
                    ozaki_cpu_dispatch_owned(nchunks, ^(size_t ch) {
                        const int r0 = jb_end + (int)(ch * r_chunk);
                        const int r1 = min_int(r0 + (int)r_chunk, m);
                        zgetrf_leaf_update_rows(buf, ld, jb0, kb, jb_end, n, r0, r1);
                    });
                } else
#endif
                {
                    zgetrf_leaf_update_rows(buf, ld, jb0, kb, jb_end, n, jb_end, m);
                }
            }
        }
    }

#if OZAKI_SME_HAVE_GCD_NEON
done:
#endif
    if (need_copy) {
#if OZAKI_SME_HAVE_GCD_NEON
        sme_copy_panel(A, (size_t)lda, buf, ld, m, n, sizeof(ozaki_complex64_t));
#else
        for (int c = 0; c < n; ++c) {
            memcpy(A + (size_t)c * (size_t)lda, buf + (size_t)c * ld,
                   (size_t)m * sizeof(ozaki_complex64_t));
        }
#endif
        if (heap_buf) sme_release(buf, lease);
    }
    return info;
}

/* Recursive SME/NEON Complex Solvers (TRSM, HERK, POTRF, GETRF) */

static int ztrsm_right_lower_conjtrans_rec(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    if (n <= SME_RIGHT_TRSM_BLOCK) {
        ztrsm_right_lower_conjtrans_leaf(m, n, L, ldl, B, ldb);
        return 0;
    }
    if (m >= 64) {
        return ztrsm_right_lower_conjtrans_planar(m, n, L, ldl, B, ldb);
    }
    const int n1 = split_half_aligned(n, SME_RIGHT_TRSM_BLOCK);
    const int n2 = n - n1;
    int rc = ztrsm_right_lower_conjtrans_rec(m, n1, L, ldl, B, ldb);
    if (rc != 0) return rc;
    ozaki_complex64_t *B2 = B + (size_t)n1 * (size_t)ldb;
    rc = ozaki_sme_neon_zgemm(
        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_CONJ_TRANS,
        m, n2, n1,
        (ozaki_complex64_t){-1.0, 0.0}, B, ldb, L + (size_t)n1, ldl,
        (ozaki_complex64_t){1.0, 0.0}, B2, ldb);
    if (rc != 0) return rc;
    return ztrsm_right_lower_conjtrans_rec(
        m, n2, L + (size_t)n1 * (size_t)ldl + (size_t)n1, ldl, B2, ldb);
}

int ztrsm_left_lower_unit_rec(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    if (m <= SME_LEFT_TRSM_BLOCK) {
        ztrsm_left_lower_unit_leaf(m, n, L, ldl, B, ldb);
        return 0;
    }
    if (n >= 64) {
        return ztrsm_left_lower_unit_planar(m, n, L, ldl, B, ldb);
    }
    const int m1 = split_half_aligned(m, SME_LEFT_TRSM_BLOCK);
    const int m2 = m - m1;
    int rc = ztrsm_left_lower_unit_rec(m1, n, L, ldl, B, ldb);
    if (rc != 0) return rc;
    const ozaki_complex64_t *L21 = L + (size_t)m1;
    ozaki_complex64_t *B2 = B + (size_t)m1;
    rc = ozaki_sme_neon_zgemm(
        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        m2, n, m1,
        (ozaki_complex64_t){-1.0, 0.0}, L21, ldl, B, ldb,
        (ozaki_complex64_t){1.0, 0.0}, B2, ldb);
    if (rc != 0) return rc;
    return ztrsm_left_lower_unit_rec(
        m2, n, L + (size_t)m1 * (size_t)ldl + (size_t)m1, ldl, B2, ldb);
}

int ztrsm_left_lower_notrans_rec(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    if (m <= SME_LEFT_TRSM_BLOCK) {
        ztrsm_left_lower_notrans_leaf(m, n, L, ldl, B, ldb);
        return 0;
    }
    const int m1 = split_half_aligned(m, SME_LEFT_TRSM_BLOCK);
    const int m2 = m - m1;
    int rc = ztrsm_left_lower_notrans_rec(m1, n, L, ldl, B, ldb);
    if (rc != 0) return rc;
    const ozaki_complex64_t *L21 = L + (size_t)m1;
    ozaki_complex64_t *B2 = B + (size_t)m1;
    rc = ozaki_sme_neon_zgemm(
        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        m2, n, m1,
        (ozaki_complex64_t){-1.0, 0.0}, L21, ldl, B, ldb,
        (ozaki_complex64_t){1.0, 0.0}, B2, ldb);
    if (rc != 0) return rc;
    return ztrsm_left_lower_notrans_rec(
        m2, n, L + (size_t)m1 * (size_t)ldl + (size_t)m1, ldl, B2, ldb);
}

int ztrsm_left_lower_conjtrans_rec(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    if (m <= SME_LEFT_TRSM_BLOCK) {
        ztrsm_left_lower_conjtrans_leaf(m, n, L, ldl, B, ldb);
        return 0;
    }
    const int m1 = split_half_aligned(m, SME_LEFT_TRSM_BLOCK);
    const int m2 = m - m1;
    ozaki_complex64_t *B2 = B + (size_t)m1;
    int rc = ztrsm_left_lower_conjtrans_rec(
        m2, n, L + (size_t)m1 * (size_t)ldl + (size_t)m1, ldl, B2, ldb);
    if (rc != 0) return rc;
    const ozaki_complex64_t *L21 = L + (size_t)m1;
    rc = ozaki_sme_neon_zgemm(
        OZAKI_COL_MAJOR, OZAKI_CONJ_TRANS, OZAKI_NO_TRANS,
        m1, n, m2,
        (ozaki_complex64_t){-1.0, 0.0}, L21, ldl, B2, ldb,
        (ozaki_complex64_t){1.0, 0.0}, B, ldb);
    if (rc != 0) return rc;
    return ztrsm_left_lower_conjtrans_rec(m1, n, L, ldl, B, ldb);
}

int ztrsm_left_upper_rec(
    int m, int n, const ozaki_complex64_t *U, int ldu, ozaki_complex64_t *B, int ldb) {
    if (m <= SME_LEFT_TRSM_BLOCK) {
        ztrsm_left_upper_leaf(m, n, U, ldu, B, ldb);
        return 0;
    }
    const int m1 = split_half_aligned(m, SME_LEFT_TRSM_BLOCK);
    const int m2 = m - m1;
    ozaki_complex64_t *B2 = B + (size_t)m1;
    int rc = ztrsm_left_upper_rec(
        m2, n, U + (size_t)m1 * (size_t)ldu + (size_t)m1, ldu, B2, ldb);
    if (rc != 0) return rc;
    const ozaki_complex64_t *U12 = U + (size_t)m1 * (size_t)ldu;
    rc = ozaki_sme_neon_zgemm(
        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        m1, n, m2,
        (ozaki_complex64_t){-1.0, 0.0}, U12, ldu, B2, ldb,
        (ozaki_complex64_t){1.0, 0.0}, B, ldb);
    if (rc != 0) return rc;
    return ztrsm_left_upper_rec(m1, n, U, ldu, B, ldb);
}

static int zherk_lower_rec(
    int n, int k, double alpha, const ozaki_complex64_t *A, int lda,
    double beta, ozaki_complex64_t *C, int ldc) {
    if (n <= ZSME_HERK_LEAF) {
        zherk_lower_leaf(n, k, alpha, A, lda, beta, C, ldc);
        return 0;
    }
    if (n <= ZSME_HERK_DIRECT_MAX && k >= 16) {
        return zherk_lower_direct_sme(n, k, alpha, A, lda, beta, C, ldc);
    }
    const int n1 = split_half_aligned(n, ZSME_HERK_LEAF);
    const int n2 = n - n1;
    int rc = zherk_lower_rec(n1, k, alpha, A, lda, beta, C, ldc);
    if (rc != 0) return rc;
    rc = ozaki_sme_neon_zgemm(
        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_CONJ_TRANS,
        n2, n1, k,
        (ozaki_complex64_t){alpha, 0.0}, A + (size_t)n1, lda, A, lda,
        (ozaki_complex64_t){beta, 0.0}, C + (size_t)n1, ldc);
    if (rc != 0) return rc;
    return zherk_lower_rec(
        n2, k, alpha, A + (size_t)n1, lda,
        beta, C + (size_t)n1 * (size_t)ldc + (size_t)n1, ldc);
}

static int zpotrf_lower_rec(int n, ozaki_complex64_t *A, int lda) {
    if (n <= SME_POTRF_LEAF) {
        return zpotrf_lower_leaf(n, A, lda);
    }
    const int n1 = split_half_aligned(n, SME_POTRF_LEAF);
    const int n2 = n - n1;
    const int info1 = zpotrf_lower_rec(n1, A, lda);
    if (info1 != 0) return info1;

    ozaki_complex64_t *A21 = A + (size_t)n1;
    if (ztrsm_right_lower_conjtrans_rec(n2, n1, A, lda, A21, lda) != 0) return -1;

    ozaki_complex64_t *A22 = A + (size_t)n1 * (size_t)lda + (size_t)n1;
    if (zherk_lower_rec(n2, n1, -1.0, A21, lda, 1.0, A22, lda) != 0) return -1;

    const int info2 = zpotrf_lower_rec(n2, A22, lda);
    if (info2 < 0) return info2;
    return info2 > 0 ? n1 + info2 : 0;
}

static int zgetrf_panel_rec(
    int m, int n, ozaki_complex64_t *A, int lda, int *ipiv, bool in_packed_buf) {
    const int k_min = min_int(m, n);
    if (k_min <= SME_GETRF_PANEL_BLOCK) {
        return zgetrf_panel_leaf(m, n, A, lda, ipiv, in_packed_buf);
    }
    const int n1 = split_half_aligned(k_min, SME_GETRF_PANEL_BLOCK);
    const int n2 = n - n1;
    const int info1 = zgetrf_panel_rec(m, n1, A, lda, ipiv, in_packed_buf);
    if (info1 < 0) return info1;

    ozaki_complex64_t *right = A + (size_t)n1 * (size_t)lda;
    if (zlaswp_internal(n2, right, lda, 0, n1, ipiv) != 0) return -1;
    if (ztrsm_left_lower_unit_rec(n1, n2, A, lda, right, lda) != 0) return -1;

    const int m2 = m - n1;
    if (m2 > 0) {
        const int rc = ozaki_sme_neon_zgemm(
            OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            m2, n2, n1,
            (ozaki_complex64_t){-1.0, 0.0}, A + (size_t)n1, lda, right, lda,
            (ozaki_complex64_t){1.0, 0.0}, right + (size_t)n1, lda);
        if (rc != 0) return rc;
    }

    const int info2 = zgetrf_panel_rec(
        m2, n2, right + (size_t)n1, lda, ipiv + n1, in_packed_buf);
    if (info2 < 0) return info2;

    const int k2 = min_int(m2, n2);
    for (int i = 0; i < k2; ++i) {
        ipiv[n1 + i] += n1;
    }
    if (zlaswp_internal(n1, A, lda, n1, n1 + k2, ipiv) != 0) return -1;

    if (info1 > 0) return info1;
    return info2 > 0 ? n1 + info2 : 0;
}

/* Public Entry Points */

int ozaki_sme_neon_zherk_lower(
    int n, int k, double alpha, const ozaki_complex64_t *A, int lda,
    double beta, ozaki_complex64_t *C, int ldc) {
    if (n < 0 || k < 0) return -1;
    if (n == 0) return 0;
    size_t span;
    if (!sme_span(C, n, n, ldc, sizeof(ozaki_complex64_t), &span)) return -1;
    if (alpha == 0.0 || k == 0) {
        const size_t ldc_sz = (size_t)ldc;
        for (int j = 0; j < n; ++j) {
            ozaki_complex64_t *col = C + (size_t)j * ldc_sz;
            if (beta == 0.0) {
                memset(col + j, 0, (size_t)(n - j) * sizeof(ozaki_complex64_t));
            } else if (beta != 1.0) {
                for (int i = j; i < n; ++i) {
                    col[i].re *= beta;
                    col[i].im *= beta;
                }
            }
        }
        return 0;
    }
    if (!sme_disjoint(A, n, k, lda, C, n, n, ldc, sizeof(ozaki_complex64_t))) return -1;
    return zherk_lower_rec(n, k, alpha, A, lda, beta, C, ldc);
}

int ozaki_sme_neon_zpotrf_lower(int n, ozaki_complex64_t *A, int lda) {
    if (n < 0) return -1;
    if (n == 0) return 0;
    size_t span;
    if (!sme_span(A, n, n, lda, sizeof(ozaki_complex64_t), &span)) return -1;
    return zpotrf_lower_rec(n, A, lda);
}

int ozaki_sme_neon_zgetrf_panel(int m, int n, ozaki_complex64_t *A, int lda, int *ipiv) {
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!sme_getrf_valid(m, n, A, lda, sizeof(*A), ipiv)) return -1;
#if OZAKI_SME_HAVE_GCD_NEON
    return sme_factor_panel(m, n, A, lda, sizeof(*A), ^int(void *data, int ld, bool packed) {
        return zgetrf_panel_rec(m, n, data, ld, ipiv, packed);
    });
#else
    return zgetrf_panel_rec(m, n, A, lda, ipiv, false);
#endif
}

int ozaki_sme_neon_ztrsm_right_lower_conjtrans(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!sme_disjoint(L, n, n, ldl, B, m, n, ldb, sizeof(ozaki_complex64_t))) return -1;
    return ztrsm_right_lower_conjtrans_rec(m, n, L, ldl, B, ldb);
}
