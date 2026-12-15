#include "ozaki_sme_util.h"
#include "ozaki_cpu_blas.h"

#if OZAKI_SME_HAVE_GCD_NEON
/* The complex solver's planar dot products reduce two vector accumulators
 * before the scalar tail. Keep that reduction order on pre-SME hosts. */
static double planar_dot(const double *a, const double *b, size_t stride, int k) {
    int p = 0;
    double sum = 0;
    if (stride == 1) {
        float64x2_t lo = vdupq_n_f64(0), hi = vdupq_n_f64(0);
        for (; p <= k - 4; p += 4) {
            lo = vfmaq_f64(lo, vld1q_f64(a + p), vld1q_f64(b + p));
            hi = vfmaq_f64(hi, vld1q_f64(a + p + 2), vld1q_f64(b + p + 2));
        }
        sum = vaddvq_f64(vaddq_f64(lo, hi));
    }
    for (; p < k; ++p) sum += a[p] * b[p * stride];
    return sum;
}

/* Full 4x4 tiles fuse the product with the running C value. A partial
 * column group uses pairs of rows, and leftover rows are not fused. */
static void planar_columns(int ta, int tb, int m, int n, int k, double alpha,
                           const double *a, size_t lda, const double *b, size_t ldb,
                           double beta, double *c, size_t ldc) {
    ozaki_cpu_neon_scale_c(OZAKI_CPU_COL_MAJOR, m, n, beta, c, (int)ldc);
    const size_t rs = tb == OZAKI_CPU_NO_TRANS ? 1 : ldb;
    const size_t cs = tb == OZAKI_CPU_NO_TRANS ? ldb : 1;
    if (ta != OZAKI_CPU_NO_TRANS) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                c[j * ldc + i] += alpha * planar_dot(a + i * lda, b + j * cs, rs, k);
            }
        }
        return;
    }
    for (int j = 0; j < n; ) {
        const int cols = j <= n - 4 ? 4 : 1;
        int i = 0;
        if (cols == 4) {
            for (; i <= m - 4; i += 4) {
                float64x2_t lo[4], hi[4];
                for (int t = 0; t < 4; ++t) {
                    lo[t] = vld1q_f64(c + (j + t) * ldc + i);
                    hi[t] = vld1q_f64(c + (j + t) * ldc + i + 2);
                }
                for (int p = 0; p < k; ++p) {
                    const float64x2_t x = vld1q_f64(a + p * lda + i);
                    const float64x2_t y = vld1q_f64(a + p * lda + i + 2);
                    for (int t = 0; t < 4; ++t) {
                        const double s = alpha * b[(j + t) * cs + p * rs];
                        lo[t] = vfmaq_n_f64(lo[t], x, s);
                        hi[t] = vfmaq_n_f64(hi[t], y, s);
                    }
                }
                for (int t = 0; t < 4; ++t) {
                    vst1q_f64(c + (j + t) * ldc + i, lo[t]);
                    vst1q_f64(c + (j + t) * ldc + i + 2, hi[t]);
                }
            }
        } else {
            for (; i <= m - 2; i += 2) {
                float64x2_t v = vld1q_f64(c + j * ldc + i);
                for (int p = 0; p < k; ++p) {
                    v = vfmaq_n_f64(v, vld1q_f64(a + p * lda + i), alpha * b[j * cs + p * rs]);
                }
                vst1q_f64(c + j * ldc + i, v);
            }
        }
        for (; i < m; ++i) {
            for (int t = 0; t < cols; ++t) {
                double v = c[(j + t) * ldc + i];
                for (int p = 0; p < k; ++p) v += a[p * lda + i] * (alpha * b[(j + t) * cs + p * rs]);
                c[(j + t) * ldc + i] = v;
            }
        }
        j += cols;
    }
}
#endif

/* Both real and complex panels use the same packed engine on M5. */
int sme_update(sme_update_kind kind, int ta, int tb, int m, int n, int k, double alpha,
               const double *a, int lda, const double *b, int ldb, double beta, double *c, int ldc) {
    if (m <= 0 || n <= 0) return 0;
    if (m >= 16 && n >= 16 && k >= 16 &&
        ozaki_cpu_sme_neon_dgemm(OZAKI_CPU_COL_MAJOR, ta, tb, m, n, k, alpha,
                                a, lda, b, ldb, beta, c, ldc) == 0) return 0;
#if OZAKI_SME_HAVE_GCD_NEON
    if (kind == SME_PLANAR_UPDATE) {
        const bool parallel = n >= 16 && (uint64_t)m * n * k >= 131072;
        const int chunk = parallel ? (n >= 256 ? 16 : 8) : n;
        const size_t cs = tb == OZAKI_CPU_NO_TRANS ? (size_t)ldb : 1;
        if (parallel) {
            ozaki_cpu_dispatch_owned(((size_t)n + chunk - 1) / chunk, ^(size_t t) {
                const size_t j = t * chunk;
                planar_columns(ta, tb, m, min_int(chunk, n - (int)j), k, alpha, a, lda,
                               b + j * cs, ldb, beta, c + j * ldc, ldc);
            });
        } else {
            planar_columns(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        }
        return 0;
    }
#else
    (void)kind;
#endif
    return ozaki_cpu_neon_dgemm(OZAKI_CPU_COL_MAJOR, ta, tb, m, n, k, alpha,
                               a, lda, b, ldb, beta, c, ldc);
}
