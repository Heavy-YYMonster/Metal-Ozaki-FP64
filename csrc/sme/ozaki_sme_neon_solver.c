#include "ozaki_sme_real.h"

typedef int (*trsm_fn)(int, int, const double *, int, double *, int);

typedef struct {
    int (*getrf_panel)(int, int, double *, int, int *);
    int (*potrf_lower)(int, double *, int);
    int (*syrk_lower)(int, int, double, const double *, int, double, double *, int);
    trsm_fn trsm_left_lower_unit;
    trsm_fn trsm_left_upper;
    trsm_fn trsm_right_lower_trans;
    trsm_fn trsm_left_lower_notrans;
    trsm_fn trsm_left_lower_trans;
    int (*dgemm)(int, int, int, int, int, int, double, const double *, int,
                 const double *, int, double, double *, int);
} solver_leaves;

#define SOLVER_LEAVES(prefix, gemm_backend) { \
    prefix##_getrf_panel, prefix##_potrf_lower, prefix##_syrk_lower, \
    prefix##_trsm_left_lower_unit, prefix##_trsm_left_upper, \
    prefix##_trsm_right_lower_trans, prefix##_trsm_left_lower_notrans, \
    prefix##_trsm_left_lower_trans, ozaki_cpu_##gemm_backend##_dgemm \
}

static const solver_leaves *option_a_leaves(void) {
    static const solver_leaves openblas = SOLVER_LEAVES(ozaki_openblas, openblas);
    static const solver_leaves accelerate = SOLVER_LEAVES(ozaki_accel, accelerate);
    static const solver_leaves neon = SOLVER_LEAVES(ozaki_cpu_neon, neon);
    switch (ozaki_cpu_resolve_auto_backend(1)) {
        case OZAKI_BACKEND_OPENBLAS: return &openblas;
        case OZAKI_BACKEND_ACCELERATE: return &accelerate;
        default: return &neon;
    }
}

#undef SOLVER_LEAVES

#if !OZAKI_SME_HAVE_GCD_NEON
static int factor_chol_leaf(const solver_leaves *leaves, int n, double *A, int lda) {
    const int info = leaves->potrf_lower(n, A, lda);
    if (info < 0) return info;
    const int factored = info == 0 ? n : info - 1;
    for (int i = 0; i < factored; ++i) {
        if (!(A[(size_t)i * (size_t)lda + (size_t)i] > 0.0)) return i + 1;
    }
    return info;
}

#endif

enum { SME_TRTRI_LEAF = 64, SME_TRTRI_DIAG_BLK = 128 };

#if OZAKI_SME_HAVE_GCD_NEON
static void trsm_right_lower_trans_leaf_range(
    size_t m_sz, int n, size_t t0, size_t t1,
    const double *diag_ptr, const double *lp_ptr, double *B, size_t ldb_sz) {
    const size_t r_tile = 64u;
    const size_t n_sz = (size_t)n;
    double tmp[SME_RIGHT_TRSM_BLOCK][64];
    for (size_t t = t0; t < t1; ++t) {
        const size_t r0 = t * r_tile;
        const size_t len = (r0 + r_tile <= m_sz) ? r_tile : (m_sz - r0);
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(tmp[j], B + j * ldb_sz + r0, len * sizeof(double));
        }
        for (int k = 0; k < n; ++k) {
            const double dk = diag_ptr[k];
            double *tk = tmp[k];
            if (fabs(dk) >= 1e-150) {
                const double inv = 1.0 / dk;
                const float64x2_t vinv = vdupq_n_f64(inv);
                size_t i = 0;
                for (; i + 3u < len; i += 4u) {
                    vst1q_f64(tk + i, vmulq_f64(vld1q_f64(tk + i), vinv));
                    vst1q_f64(tk + i + 2u, vmulq_f64(vld1q_f64(tk + i + 2u), vinv));
                }
                for (; i + 1u < len; i += 2u) {
                    vst1q_f64(tk + i, vmulq_f64(vld1q_f64(tk + i), vinv));
                }
                if (i < len) tk[i] *= inv;
            } else {
                const float64x2_t vdk = vdupq_n_f64(dk);
                size_t i = 0;
                for (; i + 3u < len; i += 4u) {
                    vst1q_f64(tk + i, vdivq_f64(vld1q_f64(tk + i), vdk));
                    vst1q_f64(tk + i + 2u, vdivq_f64(vld1q_f64(tk + i + 2u), vdk));
                }
                for (; i + 1u < len; i += 2u) {
                    vst1q_f64(tk + i, vdivq_f64(vld1q_f64(tk + i), vdk));
                }
                if (i < len) tk[i] /= dk;
            }

            const double *lk = lp_ptr + (size_t)k * n_sz;
            int j = k + 1;
            for (; j + 3 < n; j += 4) {
                const double s0 = lk[j + 0];
                const double s1 = lk[j + 1];
                const double s2 = lk[j + 2];
                const double s3 = lk[j + 3];
                const float64x2_t vs0 = vdupq_n_f64(s0);
                const float64x2_t vs1 = vdupq_n_f64(s1);
                const float64x2_t vs2 = vdupq_n_f64(s2);
                const float64x2_t vs3 = vdupq_n_f64(s3);
                double *tj0 = tmp[j + 0];
                double *tj1 = tmp[j + 1];
                double *tj2 = tmp[j + 2];
                double *tj3 = tmp[j + 3];
                size_t r = 0;
                for (; r + 3u < len; r += 4u) {
                    const float64x2_t tk0 = vld1q_f64(tk + r);
                    const float64x2_t tk1 = vld1q_f64(tk + r + 2u);
                    vst1q_f64(tj0 + r,      vfmsq_f64(vld1q_f64(tj0 + r),      vs0, tk0));
                    vst1q_f64(tj0 + r + 2u, vfmsq_f64(vld1q_f64(tj0 + r + 2u), vs0, tk1));
                    vst1q_f64(tj1 + r,      vfmsq_f64(vld1q_f64(tj1 + r),      vs1, tk0));
                    vst1q_f64(tj1 + r + 2u, vfmsq_f64(vld1q_f64(tj1 + r + 2u), vs1, tk1));
                    vst1q_f64(tj2 + r,      vfmsq_f64(vld1q_f64(tj2 + r),      vs2, tk0));
                    vst1q_f64(tj2 + r + 2u, vfmsq_f64(vld1q_f64(tj2 + r + 2u), vs2, tk1));
                    vst1q_f64(tj3 + r,      vfmsq_f64(vld1q_f64(tj3 + r),      vs3, tk0));
                    vst1q_f64(tj3 + r + 2u, vfmsq_f64(vld1q_f64(tj3 + r + 2u), vs3, tk1));
                }
                for (; r + 1u < len; r += 2u) {
                    const float64x2_t tk0 = vld1q_f64(tk + r);
                    vst1q_f64(tj0 + r, vfmsq_f64(vld1q_f64(tj0 + r), vs0, tk0));
                    vst1q_f64(tj1 + r, vfmsq_f64(vld1q_f64(tj1 + r), vs1, tk0));
                    vst1q_f64(tj2 + r, vfmsq_f64(vld1q_f64(tj2 + r), vs2, tk0));
                    vst1q_f64(tj3 + r, vfmsq_f64(vld1q_f64(tj3 + r), vs3, tk0));
                }
                if (r < len) {
                    const double tv = tk[r];
                    tj0[r] -= s0 * tv;
                    tj1[r] -= s1 * tv;
                    tj2[r] -= s2 * tv;
                    tj3[r] -= s3 * tv;
                }
            }
            for (; j < n; ++j) {
                const double s = lk[j];
                if (s == 0.0) continue;
                const float64x2_t vs = vdupq_n_f64(s);
                double *tj = tmp[j];
                size_t r = 0;
                for (; r + 3u < len; r += 4u) {
                    vst1q_f64(tj + r, vfmsq_f64(vld1q_f64(tj + r), vs, vld1q_f64(tk + r)));
                    vst1q_f64(tj + r + 2u,
                              vfmsq_f64(vld1q_f64(tj + r + 2u), vs, vld1q_f64(tk + r + 2u)));
                }
                for (; r + 1u < len; r += 2u) {
                    vst1q_f64(tj + r, vfmsq_f64(vld1q_f64(tj + r), vs, vld1q_f64(tk + r)));
                }
                if (r < len) tj[r] -= s * tk[r];
            }
        }
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(B + j * ldb_sz + r0, tmp[j], len * sizeof(double));
        }
    }
}

static void trsm_right_lower_trans_leaf_neon(
    int m, int n, const double *L, int ldl, double *B, int ldb) {
    double diag[SME_RIGHT_TRSM_BLOCK];
    double lp[SME_RIGHT_TRSM_BLOCK * SME_RIGHT_TRSM_BLOCK];
    for (int k = 0; k < n; ++k) {
        const double *lk = L + (size_t)k * (size_t)ldl;
        diag[k] = lk[k];
        double *dst = lp + (size_t)k * (size_t)n;
        for (int j = k + 1; j < n; ++j) {
            dst[j] = lk[j];
        }
    }
    const size_t ldb_sz = (size_t)ldb;
    const size_t m_sz = (size_t)m;
    const size_t r_tile = 64u;
    const size_t ntiles = (m_sz + r_tile - 1u) / r_tile;
    const double *diag_ptr = diag;
    const double *lp_ptr = lp;
    sme_each_range(ntiles, m >= 512 && ntiles > 4, 4, ^(size_t t0, size_t t1) {
        trsm_right_lower_trans_leaf_range(m_sz, n, t0, t1, diag_ptr, lp_ptr, B, ldb_sz);
    });
}
#endif

static int trsm_right_rec(
    const solver_leaves *leaves, int m, int n, const double *L, int ldl, double *B, int ldb) {
    if (n <= SME_RIGHT_TRSM_BLOCK) {
#if OZAKI_SME_HAVE_GCD_NEON
        trsm_right_lower_trans_leaf_neon(m, n, L, ldl, B, ldb);
        return 0;
#else
        return leaves->trsm_right_lower_trans(m, n, L, ldl, B, ldb);
#endif
    }
    const int n1 = split_half_aligned(n, SME_RIGHT_TRSM_BLOCK);
    const int n2 = n - n1;
    int rc = trsm_right_rec(leaves, m, n1, L, ldl, B, ldb);
    if (rc != 0) return rc;
    double *B2 = B + (size_t)n1 * (size_t)ldb;
    rc = sme_update(SME_REAL_UPDATE, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, m, n2, n1, -1.0, B, ldb,
                      L + (size_t)n1, ldl, 1.0, B2, ldb);
    if (rc != 0) return rc;
    return trsm_right_rec(leaves, m, n2, L + (size_t)n1 * (size_t)ldl + (size_t)n1, ldl, B2, ldb);
}

#if OZAKI_SME_HAVE_GCD_NEON
static void trsm_left_lower_unit_leaf_range(
    int m, size_t c0, size_t c1, const double *lp_ptr, double *B, size_t ldb_sz) {
    const size_t m_sz = (size_t)m;
    double tmp[4][SME_LEFT_TRSM_BLOCK];
    size_t c = c0;
    for (; c + 3u < c1; c += 4u) {
        double *b0 = B + (c + 0u) * ldb_sz;
        double *b1 = B + (c + 1u) * ldb_sz;
        double *b2 = B + (c + 2u) * ldb_sz;
        double *b3 = B + (c + 3u) * ldb_sz;
        memcpy(tmp[0], b0, m_sz * sizeof(double));
        memcpy(tmp[1], b1, m_sz * sizeof(double));
        memcpy(tmp[2], b2, m_sz * sizeof(double));
        memcpy(tmp[3], b3, m_sz * sizeof(double));
        for (int k = 0; k < m; ++k) {
            const double *lk = lp_ptr + (size_t)k * m_sz;
            const double s0 = tmp[0][k];
            const double s1 = tmp[1][k];
            const double s2 = tmp[2][k];
            const double s3 = tmp[3][k];
            const float64x2_t v0 = vdupq_n_f64(s0);
            const float64x2_t v1 = vdupq_n_f64(s1);
            const float64x2_t v2 = vdupq_n_f64(s2);
            const float64x2_t v3 = vdupq_n_f64(s3);
            int i = k + 1;
            for (; i + 3 < m; i += 4) {
                const float64x2_t lv0 = vld1q_f64(lk + i);
                const float64x2_t lv1 = vld1q_f64(lk + i + 2);
                vst1q_f64(tmp[0] + i,     vfmsq_f64(vld1q_f64(tmp[0] + i),     lv0, v0));
                vst1q_f64(tmp[0] + i + 2, vfmsq_f64(vld1q_f64(tmp[0] + i + 2), lv1, v0));
                vst1q_f64(tmp[1] + i,     vfmsq_f64(vld1q_f64(tmp[1] + i),     lv0, v1));
                vst1q_f64(tmp[1] + i + 2, vfmsq_f64(vld1q_f64(tmp[1] + i + 2), lv1, v1));
                vst1q_f64(tmp[2] + i,     vfmsq_f64(vld1q_f64(tmp[2] + i),     lv0, v2));
                vst1q_f64(tmp[2] + i + 2, vfmsq_f64(vld1q_f64(tmp[2] + i + 2), lv1, v2));
                vst1q_f64(tmp[3] + i,     vfmsq_f64(vld1q_f64(tmp[3] + i),     lv0, v3));
                vst1q_f64(tmp[3] + i + 2, vfmsq_f64(vld1q_f64(tmp[3] + i + 2), lv1, v3));
            }
            for (; i + 1 < m; i += 2) {
                const float64x2_t lv = vld1q_f64(lk + i);
                vst1q_f64(tmp[0] + i, vfmsq_f64(vld1q_f64(tmp[0] + i), lv, v0));
                vst1q_f64(tmp[1] + i, vfmsq_f64(vld1q_f64(tmp[1] + i), lv, v1));
                vst1q_f64(tmp[2] + i, vfmsq_f64(vld1q_f64(tmp[2] + i), lv, v2));
                vst1q_f64(tmp[3] + i, vfmsq_f64(vld1q_f64(tmp[3] + i), lv, v3));
            }
            if (i < m) {
                const double lv = lk[i];
                tmp[0][i] -= lv * s0;
                tmp[1][i] -= lv * s1;
                tmp[2][i] -= lv * s2;
                tmp[3][i] -= lv * s3;
            }
        }
        memcpy(b0, tmp[0], m_sz * sizeof(double));
        memcpy(b1, tmp[1], m_sz * sizeof(double));
        memcpy(b2, tmp[2], m_sz * sizeof(double));
        memcpy(b3, tmp[3], m_sz * sizeof(double));
    }
    for (; c < c1; ++c) {
        double *bc = B + (size_t)c * ldb_sz;
        memcpy(tmp[0], bc, m_sz * sizeof(double));
        for (int k = 0; k < m; ++k) {
            const double *lk = lp_ptr + (size_t)k * m_sz;
            const double s0 = tmp[0][k];
            const float64x2_t v0 = vdupq_n_f64(s0);
            int i = k + 1;
            for (; i + 1 < m; i += 2) {
                const float64x2_t lv = vld1q_f64(lk + i);
                vst1q_f64(tmp[0] + i, vfmsq_f64(vld1q_f64(tmp[0] + i), lv, v0));
            }
            if (i < m) {
                tmp[0][i] -= lk[i] * s0;
            }
        }
        memcpy(bc, tmp[0], m_sz * sizeof(double));
    }
}

static void trsm_left_lower_unit_leaf_neon(
    int m, int n, const double *L, int ldl, double *B, int ldb) {
    double lp[SME_LEFT_TRSM_BLOCK * SME_LEFT_TRSM_BLOCK];
    for (int k = 0; k < m; ++k) {
        const double *lk = L + (size_t)k * (size_t)ldl;
        double *dst = lp + (size_t)k * (size_t)m;
        for (int i = k + 1; i < m; ++i) {
            dst[i] = lk[i];
        }
    }
    const size_t ldb_sz = (size_t)ldb;
    const size_t n_sz = (size_t)n;
    const double *lp_ptr = lp;
    sme_each_range(n_sz, n >= 256, 64, ^(size_t c0, size_t c1) {
        trsm_left_lower_unit_leaf_range(m, c0, c1, lp_ptr, B, ldb_sz);
    });
}

static int potrf_lower_leaf_neon(int n, double *A, int lda) {
    double buf[SME_POTRF_LEAF][SME_POTRF_LEAF];
    const size_t lda_sz = (size_t)lda;
    for (int j = 0; j < n; ++j) {
        const double *col = A + (size_t)j * lda_sz;
        memcpy(&buf[j][j], col + j, (size_t)(n - j) * sizeof(double));
    }
    int fail_info = 0;
    for (int j = 0; j < n; ++j) {
        const double diag = buf[j][j];
        if (!(diag > 0.0)) {
            fail_info = j + 1;
            break;
        }
        const double ljj = sqrt(diag);
        buf[j][j] = ljj;
        if (ljj >= 1e-150) {
            const double inv = 1.0 / ljj;
            const float64x2_t vinv = vdupq_n_f64(inv);
            int i = j + 1;
            for (; i + 1 < n; i += 2) {
                vst1q_f64(&buf[j][i], vmulq_f64(vld1q_f64(&buf[j][i]), vinv));
            }
            if (i < n) buf[j][i] *= inv;
        } else {
            const float64x2_t vljj = vdupq_n_f64(ljj);
            int i = j + 1;
            for (; i + 1 < n; i += 2) {
                vst1q_f64(&buf[j][i], vdivq_f64(vld1q_f64(&buf[j][i]), vljj));
            }
            if (i < n) buf[j][i] /= ljj;
        }
        const double *lj = buf[j];
        for (int c = j + 1; c < n; ++c) {
            const double s = lj[c];
            if (s == 0.0) continue;
            const float64x2_t vs = vdupq_n_f64(s);
            double *col_c = buf[c];
            int i = c;
            for (; i + 3 < n; i += 4) {
                vst1q_f64(col_c + i, vfmsq_f64(vld1q_f64(col_c + i), vs, vld1q_f64(lj + i)));
                vst1q_f64(col_c + i + 2,
                          vfmsq_f64(vld1q_f64(col_c + i + 2), vs, vld1q_f64(lj + i + 2)));
            }
            for (; i + 1 < n; i += 2) {
                vst1q_f64(col_c + i, vfmsq_f64(vld1q_f64(col_c + i), vs, vld1q_f64(lj + i)));
            }
            if (i < n) col_c[i] -= s * lj[i];
        }
    }
    const int write_cols = (fail_info == 0) ? n : fail_info;
    for (int j = 0; j < write_cols; ++j) {
        double *col = A + (size_t)j * lda_sz;
        memcpy(col + j, &buf[j][j], (size_t)(n - j) * sizeof(double));
    }
    return fail_info;
}

static void syrk_lower_leaf_neon(
    int n, int k, double alpha, const double *A, int lda,
    double beta, double *C, int ldc) {
    double acc[SME_SYRK_LEAF][SME_SYRK_LEAF];
    for (int j = 0; j < n; ++j) {
        memset(&acc[j][j], 0, (size_t)(n - j) * sizeof(double));
    }
    const size_t lda_sz = (size_t)lda;
    const size_t n_sz = (size_t)n;
    double ab[64][SME_SYRK_LEAF];
    for (int p0 = 0; p0 < k; p0 += 64) {
        const int kp = min_int(64, k - p0);
        for (int p = 0; p < kp; ++p) {
            memcpy(ab[p], A + (size_t)(p0 + p) * lda_sz, n_sz * sizeof(double));
        }
        int p = 0;
        for (; p + 1 < kp; p += 2) {
            const double *a0 = ab[p];
            const double *a1 = ab[p + 1];
            for (int j = 0; j < n; ++j) {
                const float64x2_t s0 = vdupq_n_f64(a0[j]);
                const float64x2_t s1 = vdupq_n_f64(a1[j]);
                double *cj = acc[j];
                int i = j;
                for (; i + 1 < n; i += 2) {
                    float64x2_t v = vld1q_f64(cj + i);
                    v = vfmaq_f64(v, s0, vld1q_f64(a0 + i));
                    v = vfmaq_f64(v, s1, vld1q_f64(a1 + i));
                    vst1q_f64(cj + i, v);
                }
                if (i < n) {
                    cj[i] = fma(a1[j], a1[i], fma(a0[j], a0[i], cj[i]));
                }
            }
        }
        if (p < kp) {
            const double *a0 = ab[p];
            for (int j = 0; j < n; ++j) {
                const float64x2_t s0 = vdupq_n_f64(a0[j]);
                double *cj = acc[j];
                int i = j;
                for (; i + 1 < n; i += 2) {
                    vst1q_f64(cj + i, vfmaq_f64(vld1q_f64(cj + i), s0, vld1q_f64(a0 + i)));
                }
                if (i < n) {
                    cj[i] = fma(a0[j], a0[i], cj[i]);
                }
            }
        }
    }
    const size_t ldc_sz = (size_t)ldc;
    const float64x2_t va = vdupq_n_f64(alpha);
    const float64x2_t vb = vdupq_n_f64(beta);
    for (int j = 0; j < n; ++j) {
        double *col = C + (size_t)j * ldc_sz;
        const double *aj = acc[j];
        int i = j;
        if (beta == 0.0) {
            for (; i + 1 < n; i += 2) {
                vst1q_f64(col + i, vmulq_f64(va, vld1q_f64(aj + i)));
            }
            if (i < n) col[i] = alpha * aj[i];
        } else if (beta == 1.0) {
            for (; i + 1 < n; i += 2) {
                vst1q_f64(col + i, vaddq_f64(vmulq_f64(va, vld1q_f64(aj + i)), vld1q_f64(col + i)));
            }
            if (i < n) col[i] = alpha * aj[i] + col[i];
        } else {
            for (; i + 1 < n; i += 2) {
                vst1q_f64(col + i,
                          vaddq_f64(vmulq_f64(va, vld1q_f64(aj + i)),
                                    vmulq_f64(vb, vld1q_f64(col + i))));
            }
            if (i < n) col[i] = alpha * aj[i] + beta * col[i];
        }
    }
}

/* Single-pass K<=8 NEON rank-kb update on a row range [r0, r1). */
static void getrf_leaf_update_rows(
    double *buf, size_t ld, int jb0, int kb, int c_start, int c_end, int r0, int r1) {
    if (r0 >= r1) return;
    const double *L_cols[8];
    for (int k = 0; k < kb; ++k) {
        L_cols[k] = buf + (size_t)(jb0 + k) * ld;
    }
    int c = c_start;
    for (; c + 3 < c_end; c += 4) {
        double *c0 = buf + (size_t)(c + 0) * ld;
        double *c1 = buf + (size_t)(c + 1) * ld;
        double *c2 = buf + (size_t)(c + 2) * ld;
        double *c3 = buf + (size_t)(c + 3) * ld;
        float64x2_t u0[8], u1[8], u2[8], u3[8];
        double s0[8], s1[8], s2[8], s3[8];
        for (int k = 0; k < kb; ++k) {
            s0[k] = c0[jb0 + k]; u0[k] = vdupq_n_f64(s0[k]);
            s1[k] = c1[jb0 + k]; u1[k] = vdupq_n_f64(s1[k]);
            s2[k] = c2[jb0 + k]; u2[k] = vdupq_n_f64(s2[k]);
            s3[k] = c3[jb0 + k]; u3[k] = vdupq_n_f64(s3[k]);
        }
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            float64x2_t a0 = vld1q_f64(c0 + r);
            float64x2_t a1 = vld1q_f64(c1 + r);
            float64x2_t a2 = vld1q_f64(c2 + r);
            float64x2_t a3 = vld1q_f64(c3 + r);
            for (int k = 0; k < kb; ++k) {
                const float64x2_t lv = vld1q_f64(L_cols[k] + r);
                a0 = vfmsq_f64(a0, lv, u0[k]);
                a1 = vfmsq_f64(a1, lv, u1[k]);
                a2 = vfmsq_f64(a2, lv, u2[k]);
                a3 = vfmsq_f64(a3, lv, u3[k]);
            }
            vst1q_f64(c0 + r, a0);
            vst1q_f64(c1 + r, a1);
            vst1q_f64(c2 + r, a2);
            vst1q_f64(c3 + r, a3);
        }
        if (r < r1) {
            double v0 = c0[r], v1 = c1[r], v2 = c2[r], v3 = c3[r];
            for (int k = 0; k < kb; ++k) {
                const double lv = L_cols[k][r];
                v0 -= lv * s0[k];
                v1 -= lv * s1[k];
                v2 -= lv * s2[k];
                v3 -= lv * s3[k];
            }
            c0[r] = v0; c1[r] = v1; c2[r] = v2; c3[r] = v3;
        }
    }
    for (; c < c_end; ++c) {
        double *cc = buf + (size_t)c * ld;
        float64x2_t uc[8];
        double sc[8];
        for (int k = 0; k < kb; ++k) {
            sc[k] = cc[jb0 + k];
            uc[k] = vdupq_n_f64(sc[k]);
        }
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            float64x2_t ac = vld1q_f64(cc + r);
            for (int k = 0; k < kb; ++k) {
                ac = vfmsq_f64(ac, vld1q_f64(L_cols[k] + r), uc[k]);
            }
            vst1q_f64(cc + r, ac);
        }
        if (r < r1) {
            double vc = cc[r];
            for (int k = 0; k < kb; ++k) vc -= L_cols[k][r] * sc[k];
            cc[r] = vc;
        }
    }
}

/* Scan column cj[start..end) for argmax |cj[r]| with exact lowest-index tie-breaking. */
static void idamax_neon_range(const double *cj, int start, int end,
                              double *out_max, int *out_piv) {
    if (start >= end) {
        *out_max = -1.0;
        *out_piv = -1;
        return;
    }
    int piv = start;
    double max_abs = fabs(cj[start]);
    int i = start + 1;
    while (i + 32 <= end) {
        float64x2_t m0 = vabsq_f64(vld1q_f64(cj + i));
        float64x2_t m1 = vabsq_f64(vld1q_f64(cj + i + 2));
        float64x2_t m2 = vabsq_f64(vld1q_f64(cj + i + 4));
        float64x2_t m3 = vabsq_f64(vld1q_f64(cj + i + 6));
        for (int r = i + 8; r < i + 32; r += 8) {
            m0 = vmaxnmq_f64(m0, vabsq_f64(vld1q_f64(cj + r)));
            m1 = vmaxnmq_f64(m1, vabsq_f64(vld1q_f64(cj + r + 2)));
            m2 = vmaxnmq_f64(m2, vabsq_f64(vld1q_f64(cj + r + 4)));
            m3 = vmaxnmq_f64(m3, vabsq_f64(vld1q_f64(cj + r + 6)));
        }
        const float64x2_t m01 = vmaxnmq_f64(m0, m1);
        const float64x2_t m23 = vmaxnmq_f64(m2, m3);
        const double blk_max = vmaxnmvq_f64(vmaxnmq_f64(m01, m23));
        if (blk_max > max_abs) {
            for (int r = i; r < i + 32; ++r) {
                const double v = fabs(cj[r]);
                if (v > max_abs) {
                    max_abs = v;
                    piv = r;
                }
            }
        }
        i += 32;
    }
    for (; i < end; ++i) {
        const double v = fabs(cj[i]);
        if (v > max_abs) {
            max_abs = v;
            piv = i;
        }
    }
    *out_max = max_abs;
    *out_piv = piv;
}

/* Fused single-pass NEON column scale + mini-panel rank-1 update over rows [r0, r1).
 * Scales cj[r] /= diag AND updates buf[c*ld + r] -= cj[r] * u[c-(j+1)] while cj[r]
 * stays live in NEON registers (zero reload of column j!). */
static void getrf_scale_and_rank1_rows(
    double *buf, size_t ld, int j, int jb_end, double diag,
    const double *u_row, int r0, int r1) {
    if (r0 >= r1) return;
    double *cj = buf + (size_t)j * ld;
    const int rem_cols = jb_end - (j + 1);
    double *cols[7];
    float64x2_t vu[7];
    double su[7];
    int active = 0;
    for (int c = 0; c < rem_cols; ++c) {
        const double s = u_row[c];
        if (s != 0.0) {
            cols[active] = buf + (size_t)(j + 1 + c) * ld;
            su[active] = s;
            vu[active] = vdupq_n_f64(s);
            ++active;
        }
    }
    const bool use_mul = fabs(diag) >= 1e-300;
    const double inv = use_mul ? (1.0 / diag) : 0.0;
    const float64x2_t vinv = vdupq_n_f64(inv);
    const float64x2_t vdiag = vdupq_n_f64(diag);

    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const float64x2_t raw0 = vld1q_f64(cj + r);
        const float64x2_t raw1 = vld1q_f64(cj + r + 2);
        const float64x2_t l0 = use_mul ? vmulq_f64(raw0, vinv) : vdivq_f64(raw0, vdiag);
        const float64x2_t l1 = use_mul ? vmulq_f64(raw1, vinv) : vdivq_f64(raw1, vdiag);
        vst1q_f64(cj + r, l0);
        vst1q_f64(cj + r + 2, l1);
        for (int a = 0; a < active; ++a) {
            double *cc = cols[a];
            const float64x2_t s = vu[a];
            vst1q_f64(cc + r,     vfmsq_f64(vld1q_f64(cc + r),     l0, s));
            vst1q_f64(cc + r + 2, vfmsq_f64(vld1q_f64(cc + r + 2), l1, s));
        }
    }
    for (; r + 1 < r1; r += 2) {
        const float64x2_t raw0 = vld1q_f64(cj + r);
        const float64x2_t l0 = use_mul ? vmulq_f64(raw0, vinv) : vdivq_f64(raw0, vdiag);
        vst1q_f64(cj + r, l0);
        for (int a = 0; a < active; ++a) {
            double *cc = cols[a];
            vst1q_f64(cc + r, vfmsq_f64(vld1q_f64(cc + r), l0, vu[a]));
        }
    }
    if (r < r1) {
        const double lv = use_mul ? (cj[r] * inv) : (cj[r] / diag);
        cj[r] = lv;
        for (int a = 0; a < active; ++a) {
            cols[a][r] -= lv * su[a];
        }
    }
}

static inline void dgetrf_finish_block(
    double *buf, size_t ld, int n, int jb0, int kb,
    const int *ipiv, int tid, int nt) {
    const int jb_end = jb0 + kb;
    const sme_lu_columns cols = sme_lu_partition(n, jb0, jb_end, tid, nt);
    for (size_t c = cols.left.first; c < cols.left.end; ++c) {
        sme_lu_pivot_column(buf + c * ld, NULL, sizeof(*buf), jb0, jb_end, ipiv);
    }
    for (size_t c = cols.right.first; c < cols.right.end; ++c) {
        double *col = buf + c * ld;
        sme_lu_pivot_column(col, NULL, sizeof(*col), jb0, jb_end, ipiv);
        double *ucol = col + jb0;
        for (int k = 0; k < kb; ++k) {
            const double sk = ucol[k];
            if (sk == 0.0) continue;
            const double *lk = buf + (size_t)(jb0 + k) * ld + jb0;
            for (int i = k + 1; i < kb; ++i) {
                ucol[i] -= lk[i] * sk;
            }
        }
    }
}

typedef struct {
    double *buf;
    size_t ld;
    int m;
    int n;
    int k_min;
    int *ipiv;
    int info;
    bool completed;
    double cur_diag;
    double cur_u[8];
    double local_max[SME_PANEL_TEAM_MAX];
    int local_piv[SME_PANEL_TEAM_MAX];
    sme_team_barrier_t bar;
} getrf_leaf_team_ctx_t;

/* Keep each worker's row slice through pivot search, rank-1 and rank-8 updates. */
static void getrf_leaf_team_worker(int tid, int nthreads, void *opaque) {
    getrf_leaf_team_ctx_t *ctx = (getrf_leaf_team_ctx_t *)opaque;
    if (nthreads != ctx->bar.nthreads) return;
    double *buf = ctx->buf;
    const size_t ld = ctx->ld;
    const int m = ctx->m;
    const int n = ctx->n;
    const int k_min = ctx->k_min;
    int *ipiv = ctx->ipiv;

    const int r0 = (tid == 0) ? 0 : (((m * tid) / nthreads) & ~1);
    const int r1 = (tid == nthreads - 1) ? m : (((m * (tid + 1)) / nthreads) & ~1);
    int local_sense = 0;

    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = min_int(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        for (int j = jb0; j < jb_end; ++j) {
            const double *cj = buf + (size_t)j * ld;
            const int sr = (r0 > j) ? r0 : j;
            idamax_neon_range(cj, sr, r1, &ctx->local_max[tid], &ctx->local_piv[tid]);

            sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);

            if (tid == 0) {
                int piv = j;
                double max_abs = fabs(cj[j]);
                for (int t = 0; t < nthreads; ++t) {
                    if (ctx->local_piv[t] >= 0 && ctx->local_max[t] > max_abs) {
                        max_abs = ctx->local_max[t];
                        piv = ctx->local_piv[t];
                    }
                }
                ipiv[j] = piv;
                sme_lu_swap_rows(buf, NULL, ld, sizeof(*buf), jb0, jb_end, j, piv);
                const double diag = buf[(size_t)j * ld + (size_t)j];
                ctx->cur_diag = diag;
                if (diag == 0.0 && ctx->info == 0) {
                    ctx->info = j + 1;
                }
                for (int c = j + 1; c < jb_end; ++c) {
                    ctx->cur_u[c - (j + 1)] = buf[(size_t)c * ld + (size_t)j];
                }
            }

            sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);

            const double diag = ctx->cur_diag;
            if (diag != 0.0 && j + 1 < m) {
                const int ur0 = (r0 > j + 1) ? r0 : (j + 1);
                getrf_scale_and_rank1_rows(buf, ld, j, jb_end, diag, ctx->cur_u, ur0, r1);
            }

            sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);
        }

        dgetrf_finish_block(buf, ld, n, jb0, kb, ipiv, tid, nthreads);

        sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);

        if (jb_end < n && jb_end < m) {
            const int tr0 = (r0 > jb_end) ? r0 : jb_end;
            getrf_leaf_update_rows(buf, ld, jb0, kb, jb_end, n, tr0, r1);
            sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);
        }
    }
    if (tid == 0) ctx->completed = true;
}

static int getrf_panel_leaf_neon(
    const solver_leaves *leaves, int m, int n, double *A, int lda, int *ipiv,
    bool in_packed_buf) {
    const int k_min = min_int(m, n);
    double *buf = A;
    size_t ld = (size_t)lda;
    double stack_buf[272 * SME_GETRF_PANEL_BLOCK];
    bool heap_buf = false;
    sme_cache *lease = NULL;
    bool need_copy = !in_packed_buf;

    if (need_copy) {
        ld = sme_panel_ld(m, sizeof(*A));

        if (ld <= 272u && n <= SME_GETRF_PANEL_BLOCK) {
            buf = stack_buf;
        } else {
            if ((size_t)n > SIZE_MAX / (ld * sizeof(double))) {
                return leaves->getrf_panel(m, n, A, lda, ipiv);
            }
            buf = sme_borrow(SME_PANEL, ld * (size_t)n, &lease);
            if (!buf) return leaves->getrf_panel(m, n, A, lda, ipiv);
            heap_buf = true;
        }
        sme_copy_panel(buf, ld, A, (size_t)lda, m, n, sizeof(double));
    }

    int info = 0;
    if (m >= 1024 && k_min >= 8) {
        const int team_n = sme_panel_threads();
        if (team_n >= 2) {
            getrf_leaf_team_ctx_t ctx;
            memset(&ctx, 0, sizeof(ctx));
            ctx.buf = buf;
            ctx.ld = ld;
            ctx.m = m;
            ctx.n = n;
            ctx.k_min = k_min;
            ctx.ipiv = ipiv;
            sme_team_barrier_init(&ctx.bar, team_n);
            if (ozaki_sme_run_team(team_n, getrf_leaf_team_worker, &ctx) == 0 && ctx.completed) {
                info = ctx.info;
                goto done;
            }
        }
    }

    /* Small-m / single-threaded fast NEON path (with fused scale + mini-panel update). */
    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = min_int(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        for (int j = jb0; j < jb_end; ++j) {
            double *cj = buf + (size_t)j * ld;
            double max_abs = 0.0;
            int piv = j;
            idamax_neon_range(cj, j, m, &max_abs, &piv);
            if (piv < 0) piv = j;
            ipiv[j] = piv;
            sme_lu_swap_rows(buf, NULL, ld, sizeof(*buf), jb0, jb_end, j, piv);
            const double diag = cj[j];
            if (diag == 0.0) {
                if (info == 0) info = j + 1;
                continue;
            }
            if (j + 1 >= m) continue;

            double u_row[8];
            for (int c = j + 1; c < jb_end; ++c) {
                u_row[c - (j + 1)] = buf[(size_t)c * ld + (size_t)j];
            }
            getrf_scale_and_rank1_rows(buf, ld, j, jb_end, diag, u_row, j + 1, m);
        }

        dgetrf_finish_block(buf, ld, n, jb0, kb, ipiv, 0, 1);
        if (jb_end < n && jb_end < m) {
            getrf_leaf_update_rows(buf, ld, jb0, kb, jb_end, n, jb_end, m);
        }
    }

done:
    if (need_copy) {
        sme_copy_panel(A, (size_t)lda, buf, ld, m, n, sizeof(double));
        if (heap_buf) sme_release(buf, lease);
    }
    return info;
}
#endif

static int trsm_left_lower_unit_rec(
    const solver_leaves *leaves, int m, int n, const double *L, int ldl, double *B, int ldb) {
    if (m <= SME_LEFT_TRSM_BLOCK) {
#if OZAKI_SME_HAVE_GCD_NEON
        trsm_left_lower_unit_leaf_neon(m, n, L, ldl, B, ldb);
        return 0;
#else
        return leaves->trsm_left_lower_unit(m, n, L, ldl, B, ldb);
#endif
    }
    const int m1 = split_half_aligned(m, SME_LEFT_TRSM_BLOCK);
    const int m2 = m - m1;
    int rc = trsm_left_lower_unit_rec(leaves, m1, n, L, ldl, B, ldb);
    if (rc != 0) return rc;
    const double *L21 = L + (size_t)m1;
    double *B2 = B + (size_t)m1;
    rc = sme_update(SME_REAL_UPDATE, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, m2, n, m1, -1.0, L21, ldl, B, ldb, 1.0, B2, ldb);
    if (rc != 0) return rc;
    return trsm_left_lower_unit_rec(leaves, m2, n,
                                    L + (size_t)m1 * (size_t)ldl + (size_t)m1, ldl, B2, ldb);
}

/* Column-slabbed recursive left-lower unit TRSM: keeps m x 4096 slabs hot in SLC. */
static int trsm_left_lower_unit_blocked(
    const solver_leaves *leaves, int m, int n, const double *L, int ldl, double *B, int ldb) {
    if (m >= 256 && n > SME_LEFT_TRSM_SLAB) {
        for (int c0 = 0; c0 < n; c0 += SME_LEFT_TRSM_SLAB) {
            const int nc = min_int(SME_LEFT_TRSM_SLAB, n - c0);
            const int rc = trsm_left_lower_unit_rec(
                leaves, m, nc, L, ldl, B + (size_t)c0 * (size_t)ldb, ldb);
            if (rc != 0) return rc;
        }
        return 0;
    }
    return trsm_left_lower_unit_rec(leaves, m, n, L, ldl, B, ldb);
}

static int getrf_panel_rec(
    const solver_leaves *leaves, int m, int n, double *A, int lda, int *ipiv,
    bool in_packed_buf) {
    const int k_min = min_int(m, n);
    if (k_min <= SME_GETRF_PANEL_BLOCK) {
#if OZAKI_SME_HAVE_GCD_NEON
        return getrf_panel_leaf_neon(leaves, m, n, A, lda, ipiv, in_packed_buf);
#else
        (void)in_packed_buf;
        return leaves->getrf_panel(m, n, A, lda, ipiv);
#endif
    }
    const int n1 = split_half_aligned(k_min, SME_GETRF_PANEL_BLOCK);
    const int n2 = n - n1;
    const int info1 = getrf_panel_rec(leaves, m, n1, A, lda, ipiv, in_packed_buf);
    if (info1 < 0) return -1;

    double *right = A + (size_t)n1 * (size_t)lda;
#if OZAKI_SME_HAVE_GCD_NEON
    if (real_laswp(n2, right, lda, 0, n1, ipiv, sizeof(double)) != 0) return -1;
#else
    if (ozaki_cpu_neon_laswp(n2, right, lda, 0, n1, ipiv) != 0) return -1;
#endif

    if (trsm_left_lower_unit_rec(leaves, n1, n2, A, lda, right, lda) != 0) return -1;

    const int m2 = m - n1;
    int rc = sme_update(SME_REAL_UPDATE, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, m2, n2, n1, -1.0, A + (size_t)n1, lda,
                          right, lda, 1.0, right + (size_t)n1, lda);
    if (rc != 0) return rc;

    const int info2 = getrf_panel_rec(leaves, m2, n2, right + (size_t)n1, lda, ipiv + n1,
                                      in_packed_buf);
    if (info2 < 0) return -1;

    const int k2 = min_int(m2, n2);
    for (int i = 0; i < k2; ++i) {
        ipiv[n1 + i] += n1;
    }
#if OZAKI_SME_HAVE_GCD_NEON
    if (real_laswp(n1, A, lda, n1, n1 + k2, ipiv, sizeof(double)) != 0) return -1;
#else
    if (ozaki_cpu_neon_laswp(n1, A, lda, n1, n1 + k2, ipiv) != 0) return -1;
#endif

    if (info1 > 0) return info1;
    return info2 > 0 ? n1 + info2 : 0;
}

static int syrk_offdiag_rec(
    const solver_leaves *leaves, int n, int k, double alpha,
    const double *A, int lda, double beta, double *C, int ldc) {
    if (n <= SME_SYRK_LEAF) {
#if OZAKI_SME_HAVE_GCD_NEON
        return 0;
#else
        return leaves->syrk_lower(n, k, alpha, A, lda, beta, C, ldc);
#endif
    }
    const int n1 = split_half_aligned(n, SME_SYRK_LEAF);
    const int n2 = n - n1;
    int rc = syrk_offdiag_rec(leaves, n1, k, alpha, A, lda, beta, C, ldc);
    if (rc != 0) return rc;

    rc = sme_update(SME_REAL_UPDATE, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, n2, n1, k, alpha, A + n1, lda, A, lda, beta, C + n1, ldc);
    if (rc != 0) return rc;
    return syrk_offdiag_rec(leaves, n2, k, alpha, A + (size_t)n1, lda,
                            beta, C + (size_t)n1 * (size_t)ldc + (size_t)n1, ldc);
}

static int syrk_lower_rec(
    const solver_leaves *leaves, int n, int k, double alpha,
    const double *A, int lda, double beta, double *C, int ldc) {
#if OZAKI_SME_HAVE_GCD_NEON
    const size_t ndiags = ((size_t)n + SME_SYRK_LEAF - 1) / SME_SYRK_LEAF;
    sme_each_diag(ndiags, ndiags >= 2 && k >= 32, false, ^(size_t d) {
        const int off = (int)(d * SME_SYRK_LEAF);
        const int size = min_int(SME_SYRK_LEAF, n - off);
        syrk_lower_leaf_neon(size, k, alpha, A + off, lda, beta,
                             C + (size_t)off * ldc + off, ldc);
    });
#endif
    return syrk_offdiag_rec(leaves, n, k, alpha, A, lda, beta, C, ldc);
}

static int potrf_lower_rec(const solver_leaves *leaves, int n, double *A, int lda) {
    if (n <= SME_POTRF_LEAF) {
#if OZAKI_SME_HAVE_GCD_NEON
        return potrf_lower_leaf_neon(n, A, lda);
#else
        return factor_chol_leaf(leaves, n, A, lda);
#endif
    }
    const int n1 = split_half_aligned(n, SME_POTRF_LEAF);
    const int n2 = n - n1;
    const int info1 = potrf_lower_rec(leaves, n1, A, lda);
    if (info1 != 0) return info1;

    double *A21 = A + (size_t)n1;
    if (trsm_right_rec(leaves, n2, n1, A, lda, A21, lda) != 0) return -1;

    double *A22 = A + (size_t)n1 * (size_t)lda + (size_t)n1;
    if (syrk_lower_rec(leaves, n2, n1, -1.0, A21, lda, 1.0, A22, lda) != 0) return -1;

    const int info2 = potrf_lower_rec(leaves, n2, A22, lda);
    if (info2 < 0) return info2;
    return info2 > 0 ? n1 + info2 : 0;
}

int ozaki_sme_neon_getrf_panel(int m, int n, double *A, int lda, int *ipiv) {
    if (m < 0 || n < 0 || !ozaki_cpu_sme_neon_available()) return -1;
    if (m == 0 || n == 0) return 0;
    if (!sme_getrf_valid(m, n, A, lda, sizeof(*A), ipiv)) return -1;
    const solver_leaves *leaves = option_a_leaves();

#if OZAKI_SME_HAVE_GCD_NEON
    return sme_factor_panel(m, n, A, lda, sizeof(*A), ^int(void *data, int ld, bool packed) {
        return getrf_panel_rec(leaves, m, n, data, ld, ipiv, packed);
    });
#else
    return getrf_panel_rec(leaves, m, n, A, lda, ipiv, false);
#endif
}

int ozaki_sme_neon_laswp(int n, double *A, int lda, int k1, int k2, const int *ipiv) {
    if (n < 0 || k1 < 0 || k2 < k1 || !ozaki_cpu_sme_neon_available()) return -1;
    if (n == 0 || k1 == k2) return 0;
    if (!sme_swaps_valid(n, A, lda, sizeof(*A), k1, k2, ipiv)) return -1;
#if OZAKI_SME_HAVE_GCD_NEON
    return real_laswp(n, A, lda, k1, k2, ipiv, sizeof(double));
#else
    return ozaki_cpu_neon_laswp(n, A, lda, k1, k2, ipiv);
#endif
}

int ozaki_sme_neon_potrf_lower(int n, double *A, int lda) {
    if (n < 0 || !ozaki_cpu_sme_neon_available()) return -1;
    if (n == 0) return 0;
    size_t span;
    if (!sme_span(A, n, n, lda, sizeof(double), &span)) return -1;
    return potrf_lower_rec(option_a_leaves(), n, A, lda);
}

int ozaki_sme_neon_trsm_left_lower_unit(
    int m, int n, const double *L, int ldl, double *B, int ldb) {
    if (m < 0 || n < 0 || !ozaki_cpu_sme_neon_available()) return -1;
    if (m == 0 || n == 0) return 0;
    if (!sme_disjoint(L, m, m, ldl, B, m, n, ldb, sizeof(double))) return -1;
    return trsm_left_lower_unit_blocked(option_a_leaves(), m, n, L, ldl, B, ldb);
}

#define DEFINE_LEFT_TRSM(name) \
int ozaki_sme_neon_##name(int m, int n, const double *T, int ldt, double *B, int ldb) { \
    if (m < 0 || n < 0 || !ozaki_cpu_sme_neon_available()) return -1; \
    if (m == 0 || n == 0) return 0; \
    if (!sme_disjoint(T, m, m, ldt, B, m, n, ldb, sizeof(double))) return -1; \
    return option_a_leaves()->name(m, n, T, ldt, B, ldb); \
}

DEFINE_LEFT_TRSM(trsm_left_upper)
DEFINE_LEFT_TRSM(trsm_left_lower_notrans)
DEFINE_LEFT_TRSM(trsm_left_lower_trans)

#undef DEFINE_LEFT_TRSM

int ozaki_sme_neon_trsm_right_lower_trans(
    int m, int n, const double *L, int ldl, double *B, int ldb) {
    if (m < 0 || n < 0 || !ozaki_cpu_sme_neon_available()) return -1;
    if (m == 0 || n == 0) return 0;
    if (!sme_disjoint(L, n, n, ldl, B, m, n, ldb, sizeof(double))) return -1;
    return trsm_right_rec(option_a_leaves(), m, n, L, ldl, B, ldb);
}

int ozaki_sme_neon_syrk_lower(
    int n, int k, double alpha, const double *A, int lda,
    double beta, double *C, int ldc) {
    if (n < 0 || k < 0 || !ozaki_cpu_sme_neon_available()) return -1;
    if (n == 0) return 0;
    size_t span;
    if (!sme_span(C, n, n, ldc, sizeof(double), &span)) return -1;
    if (alpha == 0.0 || k == 0) {
        return ozaki_cpu_neon_syrk_lower(n, k, alpha, A, lda, beta, C, ldc);
    }
    if (!sme_disjoint(A, n, k, lda, C, n, n, ldc, sizeof(double))) return -1;
    return syrk_lower_rec(option_a_leaves(), n, k, alpha, A, lda, beta, C, ldc);
}

/* ============================================================================
 * Guarded Blocked/Recursive 18-Core SME+NEON Lower-Triangular Inversion (DTRTRI)
 *
 * Computes W = L^{-1} out-of-place (ColMajor) with exact 1/3*n^3 FLOPs via:
 *   1. Parallel 64x64 diagonal block inversion (dtrti2) + strict-upper zeroing.
 *   2. Recursive off-diagonal merge: W21 = -W22 * L21 * W11 via in-place
 *      recursive TRMM (SME+NEON DGEMM on M5 Pro, Option A DGEMM fallback on M2).
 *   3. Exact scale-invariant infinity-norm guard: ||L||_inf * ||W||_inf <= limit.
 * ============================================================================ */

static int trtri_dgemm(
    const solver_leaves *leaves, int m, int n, int k,
    const double *A, int lda, const double *B, int ldb,
    double *C, int ldc) {
    if (m >= 16 && n >= 16 && k >= 16 && ozaki_cpu_sme_neon_available() &&
        ozaki_cpu_sme_neon_dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                 m, n, k, 1.0, A, lda, B, ldb, 1.0, C, ldc) == 0) {
        return 0;
    }
    return leaves->dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                         m, n, k, 1.0, A, lda, B, ldb, 1.0, C, ldc);
}

static int dtrtri_lower_leaf(
    int n, int unit_diag, const double *L, int ldL, double *W, int ldW) {
    double buf[SME_TRTRI_LEAF][SME_TRTRI_LEAF];
    const size_t ldl_sz = (size_t)ldL;
    const size_t ldw_sz = (size_t)ldW;

    for (int j = 0; j < n; ++j) {
        if (j > 0) {
            memset(buf[j], 0, (size_t)j * sizeof(double));
        }
    }

    for (int j = n - 1; j >= 0; --j) {
        const double *lj = L + (size_t)j * ldl_sz;
        double *wj = buf[j];
        double inv_d = 1.0;
        if (!unit_diag) {
            const double d = lj[j];
            if (!(d > 0.0) || !isfinite(d)) {
                return 1;
            }
            inv_d = 1.0 / d;
            if (!isfinite(inv_d)) {
                return 1;
            }
        }
        wj[j] = inv_d;

        if (j + 1 < n) {
            const double neg_inv_d = -inv_d;
            for (int i = j + 1; i < n; ++i) {
                const double lij = lj[i];
                if (!isfinite(lij)) {
                    return 1;
                }
                wj[i] = neg_inv_d * lij;
            }
            /* wj[j+1:n] <- W[j+1:n, j+1:n] * wj[j+1:n] (in-place backward lower MV). */
            for (int k = n - 1; k >= j + 1; --k) {
                const double s = wj[k];
                const double *wk = buf[k];
                if (!unit_diag) {
                    wj[k] = wk[k] * s;
                }
                if (s == 0.0) continue;
                int i = k + 1;
#if OZAKI_SME_HAVE_GCD_NEON
                const float64x2_t vs = vdupq_n_f64(s);
                for (; i + 3 < n; i += 4) {
                    vst1q_f64(wj + i,     vfmaq_f64(vld1q_f64(wj + i),     vld1q_f64(wk + i),     vs));
                    vst1q_f64(wj + i + 2, vfmaq_f64(vld1q_f64(wj + i + 2), vld1q_f64(wk + i + 2), vs));
                }
                for (; i + 1 < n; i += 2) {
                    vst1q_f64(wj + i, vfmaq_f64(vld1q_f64(wj + i), vld1q_f64(wk + i), vs));
                }
#endif
                for (; i < n; ++i) {
                    wj[i] += wk[i] * s;
                }
            }
            for (int i = j + 1; i < n; ++i) {
                if (!isfinite(wj[i])) {
                    return 1;
                }
            }
        }
    }

    for (int j = 0; j < n; ++j) {
        memcpy(W + (size_t)j * ldw_sz, buf[j], (size_t)n * sizeof(double));
    }
    return 0;
}

static void trmm_right_lower_leaf_range(
    size_t m_sz, int k, int unit_diag, size_t t0, size_t t1,
    const double *tp, double *X, size_t ldx_sz) {
    const size_t r_tile = 64u;
    const size_t k_sz = (size_t)k;
    double tmp[SME_TRTRI_LEAF][64];
    for (size_t t = t0; t < t1; ++t) {
        const size_t r0 = t * r_tile;
        const size_t len = (r0 + r_tile <= m_sz) ? r_tile : (m_sz - r0);
        for (size_t j = 0; j < k_sz; ++j) {
            memcpy(tmp[j], X + j * ldx_sz + r0, len * sizeof(double));
        }
        for (int j = 0; j < k; ++j) {
            const double *tcol = tp + (size_t)j * k_sz;
            double *tj = tmp[j];
            if (!unit_diag) {
                const double dj = tcol[j];
                size_t r = 0;
#if OZAKI_SME_HAVE_GCD_NEON
                const float64x2_t vdj = vdupq_n_f64(dj);
                for (; r + 3u < len; r += 4u) {
                    vst1q_f64(tj + r,      vmulq_f64(vld1q_f64(tj + r),      vdj));
                    vst1q_f64(tj + r + 2u, vmulq_f64(vld1q_f64(tj + r + 2u), vdj));
                }
                for (; r + 1u < len; r += 2u) {
                    vst1q_f64(tj + r, vmulq_f64(vld1q_f64(tj + r), vdj));
                }
#endif
                for (; r < len; ++r) tj[r] *= dj;
            }
            int p = j + 1;
            for (; p + 3 < k; p += 4) {
                const double s0 = tcol[p + 0];
                const double s1 = tcol[p + 1];
                const double s2 = tcol[p + 2];
                const double s3 = tcol[p + 3];
                const double *tp0 = tmp[p + 0];
                const double *tp1 = tmp[p + 1];
                const double *tp2 = tmp[p + 2];
                const double *tp3 = tmp[p + 3];
                size_t r = 0;
#if OZAKI_SME_HAVE_GCD_NEON
                const float64x2_t vs0 = vdupq_n_f64(s0);
                const float64x2_t vs1 = vdupq_n_f64(s1);
                const float64x2_t vs2 = vdupq_n_f64(s2);
                const float64x2_t vs3 = vdupq_n_f64(s3);
                for (; r + 3u < len; r += 4u) {
                    float64x2_t a0 = vld1q_f64(tj + r);
                    float64x2_t a1 = vld1q_f64(tj + r + 2u);
                    a0 = vfmaq_f64(a0, vld1q_f64(tp0 + r),      vs0);
                    a1 = vfmaq_f64(a1, vld1q_f64(tp0 + r + 2u), vs0);
                    a0 = vfmaq_f64(a0, vld1q_f64(tp1 + r),      vs1);
                    a1 = vfmaq_f64(a1, vld1q_f64(tp1 + r + 2u), vs1);
                    a0 = vfmaq_f64(a0, vld1q_f64(tp2 + r),      vs2);
                    a1 = vfmaq_f64(a1, vld1q_f64(tp2 + r + 2u), vs2);
                    a0 = vfmaq_f64(a0, vld1q_f64(tp3 + r),      vs3);
                    a1 = vfmaq_f64(a1, vld1q_f64(tp3 + r + 2u), vs3);
                    vst1q_f64(tj + r,      a0);
                    vst1q_f64(tj + r + 2u, a1);
                }
                for (; r + 1u < len; r += 2u) {
                    float64x2_t a0 = vld1q_f64(tj + r);
                    a0 = vfmaq_f64(a0, vld1q_f64(tp0 + r), vs0);
                    a0 = vfmaq_f64(a0, vld1q_f64(tp1 + r), vs1);
                    a0 = vfmaq_f64(a0, vld1q_f64(tp2 + r), vs2);
                    a0 = vfmaq_f64(a0, vld1q_f64(tp3 + r), vs3);
                    vst1q_f64(tj + r, a0);
                }
#endif
                for (; r < len; ++r) {
                    tj[r] += s0 * tp0[r] + s1 * tp1[r] + s2 * tp2[r] + s3 * tp3[r];
                }
            }
            for (; p < k; ++p) {
                const double s = tcol[p];
                if (s == 0.0) continue;
                const double *tpp = tmp[p];
                size_t r = 0;
#if OZAKI_SME_HAVE_GCD_NEON
                const float64x2_t vs = vdupq_n_f64(s);
                for (; r + 3u < len; r += 4u) {
                    vst1q_f64(tj + r,      vfmaq_f64(vld1q_f64(tj + r),      vld1q_f64(tpp + r),      vs));
                    vst1q_f64(tj + r + 2u, vfmaq_f64(vld1q_f64(tj + r + 2u), vld1q_f64(tpp + r + 2u), vs));
                }
                for (; r + 1u < len; r += 2u) {
                    vst1q_f64(tj + r, vfmaq_f64(vld1q_f64(tj + r), vld1q_f64(tpp + r), vs));
                }
#endif
                for (; r < len; ++r) tj[r] += s * tpp[r];
            }
        }
        for (size_t j = 0; j < k_sz; ++j) {
            memcpy(X + j * ldx_sz + r0, tmp[j], len * sizeof(double));
        }
    }
}

static void trmm_right_lower_leaf(
    int m, int k, int unit_diag, const double *T, int ldT, double *X, int ldX) {
    double tp[SME_TRTRI_LEAF * SME_TRTRI_LEAF];
    for (int j = 0; j < k; ++j) {
        const double *tj = T + (size_t)j * (size_t)ldT;
        double *dst = tp + (size_t)j * (size_t)k;
        dst[j] = unit_diag ? 1.0 : tj[j];
        for (int i = j + 1; i < k; ++i) {
            dst[i] = tj[i];
        }
    }
    const size_t m_sz = (size_t)m;
    const size_t ldx_sz = (size_t)ldX;
    const size_t r_tile = 64u;
    const size_t ntiles = (m_sz + r_tile - 1u) / r_tile;
#if OZAKI_SME_HAVE_GCD_NEON
    if (ntiles >= 4u && m >= 256) {
        const double *packed = tp;
        sme_each_range(ntiles, true, 2, ^(size_t t0, size_t t1) {
            trmm_right_lower_leaf_range(m_sz, k, unit_diag, t0, t1, packed, X, ldx_sz);
        });
        return;
    }
#endif
    trmm_right_lower_leaf_range(m_sz, k, unit_diag, 0u, ntiles, tp, X, ldx_sz);
}

static void trmm_left_lower_leaf_range(
    int m, int unit_diag, size_t c0, size_t c1,
    const double *tp, double *X, size_t ldx_sz) {
    const size_t m_sz = (size_t)m;
    double tmp[4][SME_TRTRI_LEAF];
    size_t c = c0;
    for (; c + 3u < c1; c += 4u) {
        double *x0 = X + (c + 0u) * ldx_sz;
        double *x1 = X + (c + 1u) * ldx_sz;
        double *x2 = X + (c + 2u) * ldx_sz;
        double *x3 = X + (c + 3u) * ldx_sz;
        memcpy(tmp[0], x0, m_sz * sizeof(double));
        memcpy(tmp[1], x1, m_sz * sizeof(double));
        memcpy(tmp[2], x2, m_sz * sizeof(double));
        memcpy(tmp[3], x3, m_sz * sizeof(double));
        for (int p = m - 1; p >= 0; --p) {
            const double *tcol = tp + (size_t)p * m_sz;
            const double s0 = tmp[0][p];
            const double s1 = tmp[1][p];
            const double s2 = tmp[2][p];
            const double s3 = tmp[3][p];
            if (!unit_diag) {
                const double dp = tcol[p];
                tmp[0][p] = dp * s0;
                tmp[1][p] = dp * s1;
                tmp[2][p] = dp * s2;
                tmp[3][p] = dp * s3;
            }
            int i = p + 1;
#if OZAKI_SME_HAVE_GCD_NEON
            const float64x2_t v0 = vdupq_n_f64(s0);
            const float64x2_t v1 = vdupq_n_f64(s1);
            const float64x2_t v2 = vdupq_n_f64(s2);
            const float64x2_t v3 = vdupq_n_f64(s3);
            for (; i + 3 < m; i += 4) {
                const float64x2_t t0v = vld1q_f64(tcol + i);
                const float64x2_t t1v = vld1q_f64(tcol + i + 2);
                vst1q_f64(tmp[0] + i,     vfmaq_f64(vld1q_f64(tmp[0] + i),     t0v, v0));
                vst1q_f64(tmp[0] + i + 2, vfmaq_f64(vld1q_f64(tmp[0] + i + 2), t1v, v0));
                vst1q_f64(tmp[1] + i,     vfmaq_f64(vld1q_f64(tmp[1] + i),     t0v, v1));
                vst1q_f64(tmp[1] + i + 2, vfmaq_f64(vld1q_f64(tmp[1] + i + 2), t1v, v1));
                vst1q_f64(tmp[2] + i,     vfmaq_f64(vld1q_f64(tmp[2] + i),     t0v, v2));
                vst1q_f64(tmp[2] + i + 2, vfmaq_f64(vld1q_f64(tmp[2] + i + 2), t1v, v2));
                vst1q_f64(tmp[3] + i,     vfmaq_f64(vld1q_f64(tmp[3] + i),     t0v, v3));
                vst1q_f64(tmp[3] + i + 2, vfmaq_f64(vld1q_f64(tmp[3] + i + 2), t1v, v3));
            }
            for (; i + 1 < m; i += 2) {
                const float64x2_t tv = vld1q_f64(tcol + i);
                vst1q_f64(tmp[0] + i, vfmaq_f64(vld1q_f64(tmp[0] + i), tv, v0));
                vst1q_f64(tmp[1] + i, vfmaq_f64(vld1q_f64(tmp[1] + i), tv, v1));
                vst1q_f64(tmp[2] + i, vfmaq_f64(vld1q_f64(tmp[2] + i), tv, v2));
                vst1q_f64(tmp[3] + i, vfmaq_f64(vld1q_f64(tmp[3] + i), tv, v3));
            }
#endif
            for (; i < m; ++i) {
                const double tv = tcol[i];
                tmp[0][i] += tv * s0;
                tmp[1][i] += tv * s1;
                tmp[2][i] += tv * s2;
                tmp[3][i] += tv * s3;
            }
        }
        memcpy(x0, tmp[0], m_sz * sizeof(double));
        memcpy(x1, tmp[1], m_sz * sizeof(double));
        memcpy(x2, tmp[2], m_sz * sizeof(double));
        memcpy(x3, tmp[3], m_sz * sizeof(double));
    }
    for (; c < c1; ++c) {
        double *xc = X + c * ldx_sz;
        memcpy(tmp[0], xc, m_sz * sizeof(double));
        for (int p = m - 1; p >= 0; --p) {
            const double *tcol = tp + (size_t)p * m_sz;
            const double s0 = tmp[0][p];
            if (!unit_diag) tmp[0][p] = tcol[p] * s0;
            int i = p + 1;
#if OZAKI_SME_HAVE_GCD_NEON
            const float64x2_t v0 = vdupq_n_f64(s0);
            for (; i + 1 < m; i += 2) {
                vst1q_f64(tmp[0] + i, vfmaq_f64(vld1q_f64(tmp[0] + i), vld1q_f64(tcol + i), v0));
            }
#endif
            for (; i < m; ++i) tmp[0][i] += tcol[i] * s0;
        }
        memcpy(xc, tmp[0], m_sz * sizeof(double));
    }
}

static void trmm_left_lower_leaf(
    int m, int k, int unit_diag, const double *T, int ldT, double *X, int ldX) {
    double tp[SME_TRTRI_LEAF * SME_TRTRI_LEAF];
    for (int p = 0; p < m; ++p) {
        const double *tcol = T + (size_t)p * (size_t)ldT;
        double *dst = tp + (size_t)p * (size_t)m;
        dst[p] = unit_diag ? 1.0 : tcol[p];
        for (int i = p + 1; i < m; ++i) {
            dst[i] = tcol[i];
        }
    }
    const size_t k_sz = (size_t)k;
    const size_t ldx_sz = (size_t)ldX;
#if OZAKI_SME_HAVE_GCD_NEON
    if (k >= 128) {
        const double *packed = tp;
        sme_each_range(k_sz, true, 32, ^(size_t c0, size_t c1) {
            trmm_left_lower_leaf_range(m, unit_diag, c0, c1, packed, X, ldx_sz);
        });
        return;
    }
#endif
    trmm_left_lower_leaf_range(m, unit_diag, 0u, k_sz, tp, X, ldx_sz);
}

/* X <- X * T (m x k, T is k x k lower triangular, in-place). */
static int trmm_right_lower_rec(
    const solver_leaves *leaves, int m, int k, int unit_diag,
    const double *T, int ldT, double *X, int ldX) {
    if (k <= SME_TRTRI_LEAF) {
        trmm_right_lower_leaf(m, k, unit_diag, T, ldT, X, ldX);
        return 0;
    }
    const int k1 = split_half_aligned(k, SME_TRTRI_LEAF);
    const int k2 = k - k1;
    int rc = trmm_right_lower_rec(leaves, m, k1, unit_diag, T, ldT, X, ldX);
    if (rc != 0) return rc;
    double *X2 = X + (size_t)k1 * (size_t)ldX;
    rc = trtri_dgemm(leaves, m, k1, k2, X2, ldX, T + (size_t)k1, ldT, X, ldX);
    if (rc != 0) return rc;
    return trmm_right_lower_rec(leaves, m, k2, unit_diag,
                                T + (size_t)k1 * (size_t)ldT + (size_t)k1, ldT, X2, ldX);
}

/* X <- T * X (m x k, T is m x m lower triangular, in-place). */
static int trmm_left_lower_rec(
    const solver_leaves *leaves, int m, int k, int unit_diag,
    const double *T, int ldT, double *X, int ldX) {
    if (m <= SME_TRTRI_LEAF) {
        trmm_left_lower_leaf(m, k, unit_diag, T, ldT, X, ldX);
        return 0;
    }
    const int m1 = split_half_aligned(m, SME_TRTRI_LEAF);
    const int m2 = m - m1;
    double *X2 = X + (size_t)m1;
    int rc = trmm_left_lower_rec(leaves, m2, k, unit_diag,
                                 T + (size_t)m1 * (size_t)ldT + (size_t)m1, ldT, X2, ldX);
    if (rc != 0) return rc;
    rc = trtri_dgemm(leaves, m2, k, m1, T + (size_t)m1, ldT, X, ldX, X2, ldX);
    if (rc != 0) return rc;
    return trmm_left_lower_rec(leaves, m1, k, unit_diag, T, ldT, X, ldX);
}

static void negate_copy_rect_cols(
    int m, int c0, int c1, const double *src, size_t lds, double *dst, size_t ldd, int *bad_out) {
    int bad = 0;
    for (int c = c0; c < c1; ++c) {
        const double *sc = src + (size_t)c * lds;
        double *dc = dst + (size_t)c * ldd;
        int i = 0;
#if OZAKI_SME_HAVE_GCD_NEON
        const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
        uint64x2_t nf = vdupq_n_u64(0ULL);
        for (; i + 3 < m; i += 4) {
            const float64x2_t v0 = vld1q_f64(sc + i);
            const float64x2_t v1 = vld1q_f64(sc + i + 2);
            nf = vorrq_u64(nf, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(v0), exp_mask), exp_mask));
            nf = vorrq_u64(nf, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(v1), exp_mask), exp_mask));
            vst1q_f64(dc + i,     vnegq_f64(v0));
            vst1q_f64(dc + i + 2, vnegq_f64(v1));
        }
        for (; i + 1 < m; i += 2) {
            const float64x2_t v0 = vld1q_f64(sc + i);
            nf = vorrq_u64(nf, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(v0), exp_mask), exp_mask));
            vst1q_f64(dc + i, vnegq_f64(v0));
        }
        if ((vgetq_lane_u64(nf, 0) | vgetq_lane_u64(nf, 1)) != 0ULL) {
            bad = 1;
        }
#endif
        for (; i < m; ++i) {
            const double v = sc[i];
            if (!isfinite(v)) bad = 1;
            dc[i] = -v;
        }
    }
    if (bad) *bad_out = 1;
}

static int negate_copy_rect(int m, int n, const double *src, int lds, double *dst, int ldd) {
    const size_t lds_sz = (size_t)lds;
    const size_t ldd_sz = (size_t)ldd;
#if OZAKI_SME_HAVE_GCD_NEON
    if ((uint64_t)m * (uint64_t)n >= 16384ULL && n >= 16) {
        atomic_int rejected = 0;
        atomic_int *flag = &rejected;
        sme_each_range(n, true, 16, ^(size_t c0, size_t c1) {
            int bad = 0;
            negate_copy_rect_cols(m, (int)c0, (int)c1, src, lds_sz, dst, ldd_sz, &bad);
            if (bad) atomic_store_explicit(flag, 1, memory_order_relaxed);
        });
        return atomic_load_explicit(flag, memory_order_relaxed);
    }
#endif
    int bad = 0;
    negate_copy_rect_cols(m, 0, n, src, lds_sz, dst, ldd_sz, &bad);
    return bad;
}

static int dtrtri_lower_diag_blk(
    int sz, int unit_diag, const double *Ld, int ldL, double *Wd, int ldW) {
    if (sz <= SME_TRTRI_LEAF) {
        return dtrtri_lower_leaf(sz, unit_diag, Ld, ldL, Wd, ldW);
    }
    const int sz1 = SME_TRTRI_LEAF;
    const int sz2 = sz - sz1;
    const size_t ldl_sz = (size_t)ldL;
    const size_t ldw_sz = (size_t)ldW;

    if (dtrtri_lower_leaf(sz1, unit_diag, Ld, ldL, Wd, ldW) != 0) {
        return 1;
    }
    /* Zero strict upper block W12 (rows [0, sz1), cols [sz1, sz)). */
    const size_t zero_bytes = (size_t)sz1 * sizeof(double);
    for (int j = 0; j < sz2; ++j) {
        memset(Wd + (size_t)(sz1 + j) * ldw_sz, 0, zero_bytes);
    }
    const double *Ld22 = Ld + (size_t)sz1 * ldl_sz + (size_t)sz1;
    double *Wd22 = Wd + (size_t)sz1 * ldw_sz + (size_t)sz1;
    if (dtrtri_lower_leaf(sz2, unit_diag, Ld22, ldL, Wd22, ldW) != 0) {
        return 1;
    }
    double *W21 = Wd + (size_t)sz1;
    int bad = 0;
    negate_copy_rect_cols(sz2, 0, sz1, Ld + (size_t)sz1, ldl_sz, W21, ldw_sz, &bad);
    if (bad) return 1;

    /* Serial L1D-hot W21 <- W21 * W11, then W21 <- W22 * W21 (zero nested team dispatch). */
    double tp[SME_TRTRI_LEAF * SME_TRTRI_LEAF];
    for (int j = 0; j < sz1; ++j) {
        const double *wj = Wd + (size_t)j * ldw_sz;
        double *dst = tp + (size_t)j * (size_t)sz1;
        dst[j] = unit_diag ? 1.0 : wj[j];
        for (int i = j + 1; i < sz1; ++i) {
            dst[i] = wj[i];
        }
    }
    trmm_right_lower_leaf_range((size_t)sz2, sz1, unit_diag, 0u, 1u, tp, W21, ldw_sz);

    for (int p = 0; p < sz2; ++p) {
        const double *wp = Wd22 + (size_t)p * ldw_sz;
        double *dst = tp + (size_t)p * (size_t)sz2;
        dst[p] = unit_diag ? 1.0 : wp[p];
        for (int i = p + 1; i < sz2; ++i) {
            dst[i] = wp[i];
        }
    }
    trmm_left_lower_leaf_range(sz2, unit_diag, 0u, (size_t)sz1, tp, W21, ldw_sz);
    return 0;
}

#if OZAKI_SME_HAVE_GCD_NEON
static void trtri_diag_block(
    int n, int unit_diag, int diag_blk, const double *L, int ldL, double *W, int ldW,
    size_t d, atomic_int *fail_flag) {
    if (atomic_load_explicit(fail_flag, memory_order_relaxed) != 0) return;
    const int off = (int)(d * (size_t)diag_blk);
    const int sz = min_int(diag_blk, n - off);
    const size_t ldl_sz = (size_t)ldL;
    const size_t ldw_sz = (size_t)ldW;
    /* Zero strict upper rows [0, off) in columns [off, off + sz). */
    if (off > 0) {
        const size_t zero_bytes = (size_t)off * sizeof(double);
        for (int j = 0; j < sz; ++j) {
            memset(W + (size_t)(off + j) * ldw_sz, 0, zero_bytes);
        }
    }
    const double *Ld = L + (size_t)off * ldl_sz + (size_t)off;
    double *Wd = W + (size_t)off * ldw_sz + (size_t)off;
    if (dtrtri_lower_diag_blk(sz, unit_diag, Ld, ldL, Wd, ldW) != 0) {
        atomic_store_explicit(fail_flag, 1, memory_order_relaxed);
    }
}

#endif

static int dtrtri_merge_rec(
    const solver_leaves *leaves, int n, int unit_diag, int diag_blk,
    const double *L, int ldL, double *W, int ldW) {
    if (n <= diag_blk) return 0;
    const int n1 = split_half_aligned(n, diag_blk);
    const int n2 = n - n1;
    int rc = dtrtri_merge_rec(leaves, n1, unit_diag, diag_blk, L, ldL, W, ldW);
    if (rc != 0) return rc;
    rc = dtrtri_merge_rec(leaves, n2, unit_diag, diag_blk,
                          L + (size_t)n1 * (size_t)ldL + (size_t)n1, ldL,
                          W + (size_t)n1 * (size_t)ldW + (size_t)n1, ldW);
    if (rc != 0) return rc;

    double *W21 = W + (size_t)n1;
    if (negate_copy_rect(n2, n1, L + (size_t)n1, ldL, W21, ldW) != 0) {
        return 1;
    }
    rc = trmm_right_lower_rec(leaves, n2, n1, unit_diag, W, ldW, W21, ldW);
    if (rc != 0) return rc;
    return trmm_left_lower_rec(leaves, n2, n1, unit_diag,
                               W + (size_t)n1 * (size_t)ldW + (size_t)n1, ldW, W21, ldW);
}

/* Compute exact lower-triangular infinity norm over rows [r0, r1) (r1 - r0 <= 64).
 * Each row sums columns j = 0 .. i in exact ascending order (bit-identical to serial). */
static int lower_inf_norm_rows_checked(
    int r0, int r1, int unit_diag, const double *M, size_t ldm_sz, double *out_max) {
    const int nr = r1 - r0;
    double rsum[64];
    for (int k = 0; k < nr; ++k) {
        rsum[k] = unit_diag ? 1.0 : 0.0;
    }
    int bad = 0;
#if OZAKI_SME_HAVE_GCD_NEON
    const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    uint64x2_t nf = vdupq_n_u64(0ULL);
#endif
    for (int j = 0; j < r1; ++j) {
        const double *col = M + (size_t)j * ldm_sz;
        int i = (j < r0) ? r0 : (unit_diag ? (j + 1) : j);
        int off = i - r0;
#if OZAKI_SME_HAVE_GCD_NEON
        for (; i + 3 < r1; i += 4, off += 4) {
            const float64x2_t v0 = vld1q_f64(col + i);
            const float64x2_t v1 = vld1q_f64(col + i + 2);
            nf = vorrq_u64(nf, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(v0), exp_mask), exp_mask));
            nf = vorrq_u64(nf, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(v1), exp_mask), exp_mask));
            vst1q_f64(rsum + off,     vaddq_f64(vld1q_f64(rsum + off),     vabsq_f64(v0)));
            vst1q_f64(rsum + off + 2, vaddq_f64(vld1q_f64(rsum + off + 2), vabsq_f64(v1)));
        }
        for (; i + 1 < r1; i += 2, off += 2) {
            const float64x2_t v0 = vld1q_f64(col + i);
            nf = vorrq_u64(nf, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(v0), exp_mask), exp_mask));
            vst1q_f64(rsum + off, vaddq_f64(vld1q_f64(rsum + off), vabsq_f64(v0)));
        }
#endif
        for (; i < r1; ++i, ++off) {
            const double v = col[i];
            if (!isfinite(v)) bad = 1;
            rsum[off] += fabs(v);
        }
    }
#if OZAKI_SME_HAVE_GCD_NEON
    if ((vgetq_lane_u64(nf, 0) | vgetq_lane_u64(nf, 1)) != 0ULL) {
        bad = 1;
    }
#endif
    double best = 0.0;
    if (!bad) {
        for (int k = 0; k < nr; ++k) {
            const double s = rsum[k];
            if (!isfinite(s)) {
                bad = 1;
                break;
            }
            if (s > best) best = s;
        }
    }
    if (bad) {
        *out_max = INFINITY;
        return 1;
    }
    *out_max = best;
    return 0;
}

#if OZAKI_SME_HAVE_GCD_NEON
typedef struct {
    int n;
    int unit_diag;
    int ntiles;
    const double *M;
    size_t ldm_sz;
    double *tile_max;
    atomic_int cursor;
    atomic_int bad;
} lower_norm_team_ctx_t;

static void lower_norm_team_worker(int tid, int nthreads, void *opaque) {
    (void)tid;
    (void)nthreads;
    lower_norm_team_ctx_t *ctx = (lower_norm_team_ctx_t *)opaque;
    for (;;) {
        const int idx = atomic_fetch_add_explicit(&ctx->cursor, 1, memory_order_relaxed);
        if (idx >= ctx->ntiles) break;
        /* LPT order: heaviest bottom tiles first for balanced heterogeneous P+E finish. */
        const int t = ctx->ntiles - 1 - idx;
        const int r0 = t * 64;
        const int r1 = min_int(r0 + 64, ctx->n);
        double tmax = 0.0;
        if (lower_inf_norm_rows_checked(r0, r1, ctx->unit_diag, ctx->M, ctx->ldm_sz, &tmax) != 0) {
            atomic_store_explicit(&ctx->bad, 1, memory_order_relaxed);
        }
        ctx->tile_max[t] = tmax;
    }
}
#endif

/* Compute exact lower-triangular infinity norm: max_i sum_{j<=i} |M[i,j]|
 * (using 1.0 on diagonal when unit_diag!=0 without reading M[i,i], and never
 * reading strict upper triangle i < j). Returns 0 if every active entry and
 * every row sum is finite, 1 otherwise. */
static int lower_inf_norm_checked(
    int n, int unit_diag, const double *M, int ldM, double *out_norm) {
    if (n == 0) {
        *out_norm = 0.0;
        return 0;
    }
    const size_t ldm_sz = (size_t)ldM;
    const int ntiles = (n + 63) / 64;
#if OZAKI_SME_HAVE_GCD_NEON
    if (n >= 256 && ntiles >= 4) {
        double stack_tmax[64];
        double *tile_max = (ntiles <= 64)
            ? stack_tmax : (double *)malloc((size_t)ntiles * sizeof(double));
        if (tile_max) {
            lower_norm_team_ctx_t ctx;
            ctx.n = n;
            ctx.unit_diag = unit_diag;
            ctx.ntiles = ntiles;
            ctx.M = M;
            ctx.ldm_sz = ldm_sz;
            ctx.tile_max = tile_max;
            atomic_init(&ctx.cursor, 0);
            atomic_init(&ctx.bad, 0);
            bool ran_par = false;
            if (ozaki_cpu_sme_neon_available() &&
                ozaki_sme_run_team(SME_ALL_TEAM_MAX, lower_norm_team_worker, &ctx) == 0) {
                ran_par = true;
            } else {
                lower_norm_team_ctx_t *ctx_ptr = &ctx;
                ozaki_cpu_dispatch_owned((size_t)ntiles, ^(size_t idx) {
                    const int t = ntiles - 1 - (int)idx;
                    const int r0 = t * 64;
                    const int r1 = min_int(r0 + 64, n);
                    double tmax = 0.0;
                    if (lower_inf_norm_rows_checked(r0, r1, unit_diag, M, ldm_sz, &tmax) != 0) {
                        atomic_store_explicit(&ctx_ptr->bad, 1, memory_order_relaxed);
                    }
                    tile_max[t] = tmax;
                });
                ran_par = true;
            }
            if (ran_par) {
                const int bad = atomic_load_explicit(&ctx.bad, memory_order_relaxed);
                double best = 0.0;
                if (!bad) {
                    for (int t = 0; t < ntiles; ++t) {
                        if (tile_max[t] > best) best = tile_max[t];
                    }
                }
                if (tile_max != stack_tmax) free(tile_max);
                if (bad) {
                    *out_norm = INFINITY;
                    return 1;
                }
                *out_norm = best;
                return 0;
            }
            if (tile_max != stack_tmax) free(tile_max);
        }
    }
#endif
    double best = 0.0;
    for (int t = 0; t < ntiles; ++t) {
        const int r0 = t * 64;
        const int r1 = min_int(r0 + 64, n);
        double tmax = 0.0;
        if (lower_inf_norm_rows_checked(r0, r1, unit_diag, M, ldm_sz, &tmax) != 0) {
            *out_norm = INFINITY;
            return 1;
        }
        if (tmax > best) best = tmax;
    }
    *out_norm = best;
    return 0;
}

static int dtrtri_lower_impl(
    int n, int unit_diag, const double *L, int ldL, double *W, int ldW,
    double *out_norm_w) {
    if (n < 0) return -1;
    if (n == 0) {
        if (out_norm_w) *out_norm_w = 0.0;
        return 0;
    }
    if (!sme_disjoint(L, n, n, ldL, W, n, n, ldW, sizeof(double))) return -1;

    const solver_leaves *leaves = option_a_leaves();

    if (n <= SME_TRTRI_LEAF) {
        const int lrc = dtrtri_lower_leaf(n, unit_diag, L, ldL, W, ldW);
        if (lrc != 0) return lrc;
        if (out_norm_w) {
            return lower_inf_norm_checked(n, unit_diag, W, ldW, out_norm_w);
        }
        return 0;
    }

    const int diag_blk = (n >= 256) ? SME_TRTRI_DIAG_BLK : SME_TRTRI_LEAF;
    const size_t ndiags = ((size_t)n + diag_blk - 1) / diag_blk;
#if OZAKI_SME_HAVE_GCD_NEON
    atomic_int failed = 0;
    atomic_int *flag = &failed;
    sme_each_diag(ndiags, ndiags >= 2, false, ^(size_t d) {
        trtri_diag_block(n, unit_diag, diag_blk, L, ldL, W, ldW, d, flag);
    });
    if (atomic_load_explicit(flag, memory_order_relaxed)) return 1;
#else
    for (size_t d = 0u; d < ndiags; ++d) {
        const int off = (int)(d * (size_t)diag_blk);
        const int sz = min_int(diag_blk, n - off);
        if (off > 0) {
            const size_t zero_bytes = (size_t)off * sizeof(double);
            for (int j = 0; j < sz; ++j) {
                memset(W + (size_t)(off + j) * (size_t)ldW, 0, zero_bytes);
            }
        }
        if (dtrtri_lower_diag_blk(sz, unit_diag,
                                  L + (size_t)off * (size_t)ldL + (size_t)off, ldL,
                                  W + (size_t)off * (size_t)ldW + (size_t)off, ldW) != 0) {
            return 1;
        }
    }
#endif

    const int mrc = dtrtri_merge_rec(leaves, n, unit_diag, diag_blk, L, ldL, W, ldW);
    if (mrc != 0) return mrc;

    double norm_w = 0.0;
    const int nrc_w = lower_inf_norm_checked(n, unit_diag, W, ldW, &norm_w);
    if (nrc_w != 0) {
        return nrc_w;
    }
    if (out_norm_w) *out_norm_w = norm_w;
    return 0;
}

int ozaki_sme_neon_dtrtri_lower_unit(int n, const double *L, int ldL, double *W, int ldW) {
    return dtrtri_lower_impl(n, 1, L, ldL, W, ldW, NULL);
}

int ozaki_sme_neon_dtrtri_lower_nonunit(int n, const double *L, int ldL, double *W, int ldW) {
    return dtrtri_lower_impl(n, 0, L, ldL, W, ldW, NULL);
}

int ozaki_sme_neon_dtrtri_lower_guarded(
    int n, int unit_diag, const double *L, int ldL, double *W, int ldW,
    double cond_limit, double *out_cond_est) {
    if (out_cond_est) *out_cond_est = INFINITY;
    if (n < 0 || !isfinite(cond_limit) || cond_limit <= 0.0) return -1;
    if (n == 0) {
        if (out_cond_est) *out_cond_est = 1.0;
        return 0;
    }
    if (!sme_disjoint(L, n, n, ldL, W, n, n, ldW, sizeof(double))) return -1;

    const int udiag = unit_diag != 0 ? 1 : 0;
    double norm_l = 0.0;
    const int nrc_l = lower_inf_norm_checked(n, udiag, L, ldL, &norm_l);
    if (nrc_l != 0) return nrc_l;

    double norm_w = 0.0;
    const int irc = dtrtri_lower_impl(n, udiag, L, ldL, W, ldW, &norm_w);
    if (irc != 0) return irc;

    const double cond = norm_l * norm_w;
    if (out_cond_est) *out_cond_est = isfinite(cond) ? cond : INFINITY;
    if (!(cond <= cond_limit)) {
        return 1;
    }
    return 0;
}
