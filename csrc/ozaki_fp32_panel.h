#ifndef OZAKI_FP32_PANEL_H
#define OZAKI_FP32_PANEL_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>
#if defined(__APPLE__) && defined(__aarch64__)
#include <arm_neon.h>
#endif

// FP32 panel leaves for the Metal and SME solvers. Callers choose the
// partition, own the leading dimensions and check pivots before committing.
// Complex panels use separate real and imaginary columns.
enum { OZAKI_FP32_PANEL_LEAF = 64 };

// Choose the first maximum. Report nonfinite entries separately.
static inline void ozaki_panel_isamax(
    const float *cj, int start, int end, float *out_max, int *out_piv, bool *out_nan) {
    *out_nan = false;
    if (start >= end) {
        *out_max = -1.0f;
        *out_piv = -1;
        return;
    }
    int piv = start;
    float max_abs = fabsf(cj[start]);
    if (!isfinite(cj[start])) {
        *out_nan = true;
        *out_max = INFINITY;
        *out_piv = start;
        return;
    }
    int i = start + 1;
#if defined(__APPLE__) && defined(__aarch64__)
    while (i <= end - 64) {
        float32x4_t m0 = vabsq_f32(vld1q_f32(cj + i));
        float32x4_t m1 = vabsq_f32(vld1q_f32(cj + i + 4));
        float32x4_t m2 = vabsq_f32(vld1q_f32(cj + i + 8));
        float32x4_t m3 = vabsq_f32(vld1q_f32(cj + i + 12));
        for (int r = i + 16; r < i + 64; r += 16) {
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(cj + r)));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(cj + r + 4)));
            m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(cj + r + 8)));
            m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(cj + r + 12)));
        }
        const float blk_max = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        if (!(blk_max <= max_abs)) {
            for (int r = i; r < i + 64; ++r) {
                const float raw = cj[r];
                if (!isfinite(raw)) {
                    *out_nan = true;
                    *out_max = INFINITY;
                    *out_piv = r;
                    return;
                }
                const float v = fabsf(raw);
                if (v > max_abs) {
                    max_abs = v;
                    piv = r;
                }
            }
        }
        i += 64;
    }
#endif
    for (; i < end; ++i) {
        const float raw = cj[i];
        if (!isfinite(raw)) {
            *out_nan = true;
            *out_max = INFINITY;
            *out_piv = i;
            return;
        }
        const float v = fabsf(raw);
        if (v > max_abs) {
            max_abs = v;
            piv = i;
        }
    }
    *out_max = max_abs;
    *out_piv = piv;
}

static inline void ozaki_panel_icamax(
    const float *cr, const float *ci, int start, int end,
    float *out_max, int *out_piv, bool *out_nan) {
    *out_nan = false;
    if (start >= end) {
        *out_max = -1.0f;
        *out_piv = -1;
        return;
    }
    bool nf = (!isfinite(cr[start]) || !isfinite(ci[start]));
    int piv = start;
    float max_abs = nf ? 0.0f : (fabsf(cr[start]) + fabsf(ci[start]));
    int i = start + 1;
#if defined(__APPLE__) && defined(__aarch64__)
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t bad = vdupq_n_u32(0u);
    while (i <= end - 32) {
        float32x4_t m0 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
        for (int r = i; r < i + 32; r += 8) {
            const float32x4_t r0 = vld1q_f32(cr + r), i0 = vld1q_f32(ci + r);
            const float32x4_t r1 = vld1q_f32(cr + r + 4), i1 = vld1q_f32(ci + r + 4);
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(r0), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(i0), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(r1), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(i1), exp_mask), exp_mask));
            m0 = vmaxnmq_f32(m0, vaddq_f32(vabsq_f32(r0), vabsq_f32(i0)));
            m1 = vmaxnmq_f32(m1, vaddq_f32(vabsq_f32(r1), vabsq_f32(i1)));
        }
        const float blk_max = vmaxnmvq_f32(vmaxnmq_f32(m0, m1));
        if (blk_max > max_abs) {
            for (int r = i; r < i + 32; ++r) {
                const float v = fabsf(cr[r]) + fabsf(ci[r]);
                if (v > max_abs) { max_abs = v; piv = r; }
            }
        }
        i += 32;
    }
    if (vmaxvq_u32(bad) != 0u) nf = true;
#endif
    for (; i < end; ++i) {
        if (!isfinite(cr[i]) || !isfinite(ci[i])) {
            nf = true;
        } else {
            const float v = fabsf(cr[i]) + fabsf(ci[i]);
            if (v > max_abs) { max_abs = v; piv = i; }
        }
    }
    *out_max = max_abs;
    *out_piv = piv;
    *out_nan = nf;
}

// Unit lower triangular solves over the packed m by m panel, m <= 64.
static inline void ozaki_panel_strsm_left(
    int m, size_t c0, size_t c1, const float *lp, float *B, size_t ldb) {
    const size_t m_sz = (size_t)m;
    float tmp[4][OZAKI_FP32_PANEL_LEAF];
    size_t c = c0;
    for (; c + 3u < c1; c += 4u) {
        float *b0 = B + (c + 0u) * ldb;
        float *b1 = B + (c + 1u) * ldb;
        float *b2 = B + (c + 2u) * ldb;
        float *b3 = B + (c + 3u) * ldb;
        memcpy(tmp[0], b0, m_sz * sizeof(float));
        memcpy(tmp[1], b1, m_sz * sizeof(float));
        memcpy(tmp[2], b2, m_sz * sizeof(float));
        memcpy(tmp[3], b3, m_sz * sizeof(float));
        for (int k = 0; k < m; ++k) {
            const float *lk = lp + (size_t)k * m_sz;
            const float s0 = tmp[0][k], s1 = tmp[1][k], s2 = tmp[2][k], s3 = tmp[3][k];
            int i = k + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t v0 = vdupq_n_f32(s0);
            const float32x4_t v1 = vdupq_n_f32(s1);
            const float32x4_t v2 = vdupq_n_f32(s2);
            const float32x4_t v3 = vdupq_n_f32(s3);
            for (; i + 7 < m; i += 8) {
                const float32x4_t lv0 = vld1q_f32(lk + i);
                const float32x4_t lv1 = vld1q_f32(lk + i + 4);
                vst1q_f32(tmp[0] + i,     vfmsq_f32(vld1q_f32(tmp[0] + i),     lv0, v0));
                vst1q_f32(tmp[0] + i + 4, vfmsq_f32(vld1q_f32(tmp[0] + i + 4), lv1, v0));
                vst1q_f32(tmp[1] + i,     vfmsq_f32(vld1q_f32(tmp[1] + i),     lv0, v1));
                vst1q_f32(tmp[1] + i + 4, vfmsq_f32(vld1q_f32(tmp[1] + i + 4), lv1, v1));
                vst1q_f32(tmp[2] + i,     vfmsq_f32(vld1q_f32(tmp[2] + i),     lv0, v2));
                vst1q_f32(tmp[2] + i + 4, vfmsq_f32(vld1q_f32(tmp[2] + i + 4), lv1, v2));
                vst1q_f32(tmp[3] + i,     vfmsq_f32(vld1q_f32(tmp[3] + i),     lv0, v3));
                vst1q_f32(tmp[3] + i + 4, vfmsq_f32(vld1q_f32(tmp[3] + i + 4), lv1, v3));
            }
            for (; i + 3 < m; i += 4) {
                const float32x4_t lv = vld1q_f32(lk + i);
                vst1q_f32(tmp[0] + i, vfmsq_f32(vld1q_f32(tmp[0] + i), lv, v0));
                vst1q_f32(tmp[1] + i, vfmsq_f32(vld1q_f32(tmp[1] + i), lv, v1));
                vst1q_f32(tmp[2] + i, vfmsq_f32(vld1q_f32(tmp[2] + i), lv, v2));
                vst1q_f32(tmp[3] + i, vfmsq_f32(vld1q_f32(tmp[3] + i), lv, v3));
            }
#endif
            for (; i < m; ++i) {
                const float lv = lk[i];
                tmp[0][i] -= lv * s0;
                tmp[1][i] -= lv * s1;
                tmp[2][i] -= lv * s2;
                tmp[3][i] -= lv * s3;
            }
        }
        memcpy(b0, tmp[0], m_sz * sizeof(float));
        memcpy(b1, tmp[1], m_sz * sizeof(float));
        memcpy(b2, tmp[2], m_sz * sizeof(float));
        memcpy(b3, tmp[3], m_sz * sizeof(float));
    }
    for (; c < c1; ++c) {
        float *bc = B + c * ldb;
        memcpy(tmp[0], bc, m_sz * sizeof(float));
        for (int k = 0; k < m; ++k) {
            const float *lk = lp + (size_t)k * m_sz;
            const float s0 = tmp[0][k];
            int i = k + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t v0 = vdupq_n_f32(s0);
            for (; i + 3 < m; i += 4) {
                vst1q_f32(tmp[0] + i, vfmsq_f32(vld1q_f32(tmp[0] + i), vld1q_f32(lk + i), v0));
            }
#endif
            for (; i < m; ++i) tmp[0][i] -= lk[i] * s0;
        }
        memcpy(bc, tmp[0], m_sz * sizeof(float));
    }
}

static inline void ozaki_panel_ctrsm_left(
    int m, int c0, int c1, const float *lpr, const float *lpi,
    float *Br, float *Bi, size_t ldb) {
    const size_t m_sz = (size_t)m;
    float tr[4][OZAKI_FP32_PANEL_LEAF];
    float ti[4][OZAKI_FP32_PANEL_LEAF];
    int c = c0;
    for (; c <= c1 - 4; c += 4) {
        float *br0 = Br + (size_t)(c + 0) * ldb, *bi0 = Bi + (size_t)(c + 0) * ldb;
        float *br1 = Br + (size_t)(c + 1) * ldb, *bi1 = Bi + (size_t)(c + 1) * ldb;
        float *br2 = Br + (size_t)(c + 2) * ldb, *bi2 = Bi + (size_t)(c + 2) * ldb;
        float *br3 = Br + (size_t)(c + 3) * ldb, *bi3 = Bi + (size_t)(c + 3) * ldb;
        memcpy(tr[0], br0, m_sz * sizeof(float)); memcpy(ti[0], bi0, m_sz * sizeof(float));
        memcpy(tr[1], br1, m_sz * sizeof(float)); memcpy(ti[1], bi1, m_sz * sizeof(float));
        memcpy(tr[2], br2, m_sz * sizeof(float)); memcpy(ti[2], bi2, m_sz * sizeof(float));
        memcpy(tr[3], br3, m_sz * sizeof(float)); memcpy(ti[3], bi3, m_sz * sizeof(float));
        for (int k = 0; k < m; ++k) {
            const float *lkr = lpr + (size_t)k * m_sz;
            const float *lki = lpi + (size_t)k * m_sz;
            const float sr0 = tr[0][k], si0 = ti[0][k];
            const float sr1 = tr[1][k], si1 = ti[1][k];
            const float sr2 = tr[2][k], si2 = ti[2][k];
            const float sr3 = tr[3][k], si3 = ti[3][k];
            int i = k + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vr0 = vdupq_n_f32(sr0), vi0 = vdupq_n_f32(si0);
            const float32x4_t vr1 = vdupq_n_f32(sr1), vi1 = vdupq_n_f32(si1);
            const float32x4_t vr2 = vdupq_n_f32(sr2), vi2 = vdupq_n_f32(si2);
            const float32x4_t vr3 = vdupq_n_f32(sr3), vi3 = vdupq_n_f32(si3);
            for (; i + 3 < m; i += 4) {
                const float32x4_t lr = vld1q_f32(lkr + i);
                const float32x4_t li = vld1q_f32(lki + i);
                vst1q_f32(tr[0] + i, vfmaq_f32(vfmsq_f32(vld1q_f32(tr[0] + i), lr, vr0), li, vi0));
                vst1q_f32(ti[0] + i, vfmsq_f32(vfmsq_f32(vld1q_f32(ti[0] + i), lr, vi0), li, vr0));
                vst1q_f32(tr[1] + i, vfmaq_f32(vfmsq_f32(vld1q_f32(tr[1] + i), lr, vr1), li, vi1));
                vst1q_f32(ti[1] + i, vfmsq_f32(vfmsq_f32(vld1q_f32(ti[1] + i), lr, vi1), li, vr1));
                vst1q_f32(tr[2] + i, vfmaq_f32(vfmsq_f32(vld1q_f32(tr[2] + i), lr, vr2), li, vi2));
                vst1q_f32(ti[2] + i, vfmsq_f32(vfmsq_f32(vld1q_f32(ti[2] + i), lr, vi2), li, vr2));
                vst1q_f32(tr[3] + i, vfmaq_f32(vfmsq_f32(vld1q_f32(tr[3] + i), lr, vr3), li, vi3));
                vst1q_f32(ti[3] + i, vfmsq_f32(vfmsq_f32(vld1q_f32(ti[3] + i), lr, vi3), li, vr3));
            }
#endif
            for (; i < m; ++i) {
                const float lr = lkr[i], li = lki[i];
                tr[0][i] -= (lr * sr0 - li * si0); ti[0][i] -= (lr * si0 + li * sr0);
                tr[1][i] -= (lr * sr1 - li * si1); ti[1][i] -= (lr * si1 + li * sr1);
                tr[2][i] -= (lr * sr2 - li * si2); ti[2][i] -= (lr * si2 + li * sr2);
                tr[3][i] -= (lr * sr3 - li * si3); ti[3][i] -= (lr * si3 + li * sr3);
            }
        }
        memcpy(br0, tr[0], m_sz * sizeof(float)); memcpy(bi0, ti[0], m_sz * sizeof(float));
        memcpy(br1, tr[1], m_sz * sizeof(float)); memcpy(bi1, ti[1], m_sz * sizeof(float));
        memcpy(br2, tr[2], m_sz * sizeof(float)); memcpy(bi2, ti[2], m_sz * sizeof(float));
        memcpy(br3, tr[3], m_sz * sizeof(float)); memcpy(bi3, ti[3], m_sz * sizeof(float));
    }
    for (; c < c1; ++c) {
        float *brc = Br + c * ldb, *bic = Bi + c * ldb;
        memcpy(tr[0], brc, m_sz * sizeof(float)); memcpy(ti[0], bic, m_sz * sizeof(float));
        for (int k = 0; k < m; ++k) {
            const float sr = tr[0][k], si = ti[0][k];
            if (sr == 0.0f && si == 0.0f) continue;
            const float *lkr = lpr + (size_t)k * m_sz;
            const float *lki = lpi + (size_t)k * m_sz;
            for (int i = k + 1; i < m; ++i) {
                tr[0][i] -= (lkr[i] * sr - lki[i] * si);
                ti[0][i] -= (lkr[i] * si + lki[i] * sr);
            }
        }
        memcpy(brc, tr[0], m_sz * sizeof(float)); memcpy(bic, ti[0], m_sz * sizeof(float));
    }
}

// Right solve with the transpose of a real lower triangle, n <= 64.
static inline void ozaki_panel_strsm_right(
    size_t m_sz, int n, size_t t0, size_t t1,
    const float *inv_diag, const float *lp, float *B, size_t ldb) {
    const size_t r_tile = 64u;
    const size_t n_sz = (size_t)n;
    float tmp[OZAKI_FP32_PANEL_LEAF][64];
    for (size_t t = t0; t < t1; ++t) {
        const size_t r0 = t * r_tile;
        const size_t len = (r0 + r_tile <= m_sz) ? r_tile : (m_sz - r0);
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(tmp[j], B + j * ldb + r0, len * sizeof(float));
        }
        for (int k = 0; k < n; ++k) {
            const float inv = inv_diag[k];
            float *tk = tmp[k];
            size_t i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vinv = vdupq_n_f32(inv);
            for (; i + 7u < len; i += 8u) {
                vst1q_f32(tk + i,      vmulq_f32(vld1q_f32(tk + i),      vinv));
                vst1q_f32(tk + i + 4u, vmulq_f32(vld1q_f32(tk + i + 4u), vinv));
            }
            for (; i + 3u < len; i += 4u) {
                vst1q_f32(tk + i, vmulq_f32(vld1q_f32(tk + i), vinv));
            }
#endif
            for (; i < len; ++i) tk[i] *= inv;

            const float *lk = lp + (size_t)k * n_sz;
            int j = k + 1;
            for (; j + 3 < n; j += 4) {
                const float s0 = lk[j + 0], s1 = lk[j + 1], s2 = lk[j + 2], s3 = lk[j + 3];
                float *tj0 = tmp[j + 0], *tj1 = tmp[j + 1], *tj2 = tmp[j + 2], *tj3 = tmp[j + 3];
                size_t r = 0;
#if defined(__APPLE__) && defined(__aarch64__)
                const float32x4_t vs0 = vdupq_n_f32(s0), vs1 = vdupq_n_f32(s1);
                const float32x4_t vs2 = vdupq_n_f32(s2), vs3 = vdupq_n_f32(s3);
                for (; r + 7u < len; r += 8u) {
                    const float32x4_t tk0 = vld1q_f32(tk + r);
                    const float32x4_t tk1 = vld1q_f32(tk + r + 4u);
                    vst1q_f32(tj0 + r,      vfmsq_f32(vld1q_f32(tj0 + r),      vs0, tk0));
                    vst1q_f32(tj0 + r + 4u, vfmsq_f32(vld1q_f32(tj0 + r + 4u), vs0, tk1));
                    vst1q_f32(tj1 + r,      vfmsq_f32(vld1q_f32(tj1 + r),      vs1, tk0));
                    vst1q_f32(tj1 + r + 4u, vfmsq_f32(vld1q_f32(tj1 + r + 4u), vs1, tk1));
                    vst1q_f32(tj2 + r,      vfmsq_f32(vld1q_f32(tj2 + r),      vs2, tk0));
                    vst1q_f32(tj2 + r + 4u, vfmsq_f32(vld1q_f32(tj2 + r + 4u), vs2, tk1));
                    vst1q_f32(tj3 + r,      vfmsq_f32(vld1q_f32(tj3 + r),      vs3, tk0));
                    vst1q_f32(tj3 + r + 4u, vfmsq_f32(vld1q_f32(tj3 + r + 4u), vs3, tk1));
                }
                for (; r + 3u < len; r += 4u) {
                    const float32x4_t tk0 = vld1q_f32(tk + r);
                    vst1q_f32(tj0 + r, vfmsq_f32(vld1q_f32(tj0 + r), vs0, tk0));
                    vst1q_f32(tj1 + r, vfmsq_f32(vld1q_f32(tj1 + r), vs1, tk0));
                    vst1q_f32(tj2 + r, vfmsq_f32(vld1q_f32(tj2 + r), vs2, tk0));
                    vst1q_f32(tj3 + r, vfmsq_f32(vld1q_f32(tj3 + r), vs3, tk0));
                }
#endif
                for (; r < len; ++r) {
                    const float tv = tk[r];
                    tj0[r] -= s0 * tv; tj1[r] -= s1 * tv;
                    tj2[r] -= s2 * tv; tj3[r] -= s3 * tv;
                }
            }
            for (; j < n; ++j) {
                const float s = lk[j];
                if (s == 0.0f) continue;
                float *tj = tmp[j];
                size_t r = 0;
#if defined(__APPLE__) && defined(__aarch64__)
                const float32x4_t vs = vdupq_n_f32(s);
                for (; r + 3u < len; r += 4u) {
                    vst1q_f32(tj + r, vfmsq_f32(vld1q_f32(tj + r), vs, vld1q_f32(tk + r)));
                }
#endif
                for (; r < len; ++r) tj[r] -= s * tk[r];
            }
        }
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(B + j * ldb + r0, tmp[j], len * sizeof(float));
        }
    }
}

// Subtract A A^T from the lower triangle of C, n <= 64.
static inline void ozaki_panel_ssyrk_lower(
    int n, int k, const float *A, int lda, float *C, int ldc) {
    float acc[OZAKI_FP32_PANEL_LEAF][OZAKI_FP32_PANEL_LEAF];
    for (int j = 0; j < n; ++j) {
        memset(&acc[j][j], 0, (size_t)(n - j) * sizeof(float));
    }
    const size_t lda_sz = (size_t)lda;
    const size_t n_sz = (size_t)n;
    float ab[64][OZAKI_FP32_PANEL_LEAF];
    for (int p0 = 0; p0 < k;) {
        const int kp = k - p0 < 64 ? k - p0 : 64;
        for (int p = 0; p < kp; ++p) {
            memcpy(ab[p], A + (size_t)(p0 + p) * lda_sz, n_sz * sizeof(float));
        }
        int p = 0;
        for (; p + 1 < kp; p += 2) {
            const float *a0 = ab[p];
            const float *a1 = ab[p + 1];
            for (int j = 0; j < n; ++j) {
                float *cj = acc[j];
                int i = j;
#if defined(__APPLE__) && defined(__aarch64__)
                const float32x4_t s0 = vdupq_n_f32(a0[j]);
                const float32x4_t s1 = vdupq_n_f32(a1[j]);
                for (; i + 3 < n; i += 4) {
                    float32x4_t v = vld1q_f32(cj + i);
                    v = vfmaq_f32(v, s0, vld1q_f32(a0 + i));
                    v = vfmaq_f32(v, s1, vld1q_f32(a1 + i));
                    vst1q_f32(cj + i, v);
                }
#endif
                for (; i < n; ++i) {
                    cj[i] = fmaf(a1[j], a1[i], fmaf(a0[j], a0[i], cj[i]));
                }
            }
        }
        if (p < kp) {
            const float *a0 = ab[p];
            for (int j = 0; j < n; ++j) {
                float *cj = acc[j];
                int i = j;
#if defined(__APPLE__) && defined(__aarch64__)
                const float32x4_t s0 = vdupq_n_f32(a0[j]);
                for (; i + 3 < n; i += 4) {
                    vst1q_f32(cj + i, vfmaq_f32(vld1q_f32(cj + i), s0, vld1q_f32(a0 + i)));
                }
#endif
                for (; i < n; ++i) cj[i] = fmaf(a0[j], a0[i], cj[i]);
            }
        }
        p0 += kp;
    }
    const size_t ldc_sz = (size_t)ldc;
    for (int j = 0; j < n; ++j) {
        float *col = C + (size_t)j * ldc_sz;
        const float *aj = acc[j];
        int i = j;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; i + 3 < n; i += 4) {
            vst1q_f32(col + i, vsubq_f32(vld1q_f32(col + i), vld1q_f32(aj + i)));
        }
#endif
        for (; i < n; ++i) col[i] -= aj[i];
    }
}

// LU trailing update, 1 <= kb <= 8. SME calls with strip=0 to process
// each worker's range as a whole. The Metal host subdivides larger ranges
// into strips of 1024 real or 256 complex rows for cache locality.
static inline void ozaki_panel_sgetrf_update(
    float *buf, size_t ld, int jb0, int kb, int c_start, int c_end, int r0, int r1, int strip) {
    if (r0 >= r1) return;
    const float *L_cols[8];
    for (int k = 0; k < kb; ++k) L_cols[k] = buf + (size_t)(jb0 + k) * ld;
    for (int rb = r0; ; rb += strip) {
        const int re = strip && r1 - rb > strip ? rb + strip : r1;
        int c = c_start;
        for (; c <= c_end - 4; c += 4) {
            float *c0 = buf + (size_t)(c + 0) * ld;
            float *c1 = buf + (size_t)(c + 1) * ld;
            float *c2 = buf + (size_t)(c + 2) * ld;
            float *c3 = buf + (size_t)(c + 3) * ld;
            float s0[8], s1[8], s2[8], s3[8];
#if defined(__APPLE__) && defined(__aarch64__)
            float32x4_t u0[8], u1[8], u2[8], u3[8];
#endif
            for (int k = 0; k < kb; ++k) {
                s0[k] = c0[jb0 + k]; s1[k] = c1[jb0 + k];
                s2[k] = c2[jb0 + k]; s3[k] = c3[jb0 + k];
#if defined(__APPLE__) && defined(__aarch64__)
                u0[k] = vdupq_n_f32(s0[k]); u1[k] = vdupq_n_f32(s1[k]);
                u2[k] = vdupq_n_f32(s2[k]); u3[k] = vdupq_n_f32(s3[k]);
#endif
            }
            int r = rb;
#if defined(__APPLE__) && defined(__aarch64__)
            for (; r <= re - 8; r += 8) {
                float32x4_t a0 = vld1q_f32(c0 + r), b0 = vld1q_f32(c0 + r + 4);
                float32x4_t a1 = vld1q_f32(c1 + r), b1 = vld1q_f32(c1 + r + 4);
                float32x4_t a2 = vld1q_f32(c2 + r), b2 = vld1q_f32(c2 + r + 4);
                float32x4_t a3 = vld1q_f32(c3 + r), b3 = vld1q_f32(c3 + r + 4);
                for (int k = 0; k < kb; ++k) {
                    const float32x4_t lv0 = vld1q_f32(L_cols[k] + r);
                    const float32x4_t lv1 = vld1q_f32(L_cols[k] + r + 4);
                    a0 = vfmsq_f32(a0, lv0, u0[k]); b0 = vfmsq_f32(b0, lv1, u0[k]);
                    a1 = vfmsq_f32(a1, lv0, u1[k]); b1 = vfmsq_f32(b1, lv1, u1[k]);
                    a2 = vfmsq_f32(a2, lv0, u2[k]); b2 = vfmsq_f32(b2, lv1, u2[k]);
                    a3 = vfmsq_f32(a3, lv0, u3[k]); b3 = vfmsq_f32(b3, lv1, u3[k]);
                }
                vst1q_f32(c0 + r, a0); vst1q_f32(c0 + r + 4, b0);
                vst1q_f32(c1 + r, a1); vst1q_f32(c1 + r + 4, b1);
                vst1q_f32(c2 + r, a2); vst1q_f32(c2 + r + 4, b2);
                vst1q_f32(c3 + r, a3); vst1q_f32(c3 + r + 4, b3);
            }
            for (; r <= re - 4; r += 4) {
                float32x4_t a0 = vld1q_f32(c0 + r), a1 = vld1q_f32(c1 + r);
                float32x4_t a2 = vld1q_f32(c2 + r), a3 = vld1q_f32(c3 + r);
                for (int k = 0; k < kb; ++k) {
                    const float32x4_t lv = vld1q_f32(L_cols[k] + r);
                    a0 = vfmsq_f32(a0, lv, u0[k]); a1 = vfmsq_f32(a1, lv, u1[k]);
                    a2 = vfmsq_f32(a2, lv, u2[k]); a3 = vfmsq_f32(a3, lv, u3[k]);
                }
                vst1q_f32(c0 + r, a0); vst1q_f32(c1 + r, a1);
                vst1q_f32(c2 + r, a2); vst1q_f32(c3 + r, a3);
            }
#endif
            for (; r < re; ++r) {
                float v0 = c0[r], v1 = c1[r], v2 = c2[r], v3 = c3[r];
                for (int k = 0; k < kb; ++k) {
                    const float lv = L_cols[k][r];
                    v0 -= lv * s0[k]; v1 -= lv * s1[k];
                    v2 -= lv * s2[k]; v3 -= lv * s3[k];
                }
                c0[r] = v0; c1[r] = v1; c2[r] = v2; c3[r] = v3;
            }
        }
        for (; c < c_end; ++c) {
            float *cc = buf + (size_t)c * ld;
            float sc[8];
#if defined(__APPLE__) && defined(__aarch64__)
            float32x4_t uc[8];
#endif
            for (int k = 0; k < kb; ++k) {
                sc[k] = cc[jb0 + k];
#if defined(__APPLE__) && defined(__aarch64__)
                uc[k] = vdupq_n_f32(sc[k]);
#endif
            }
            int r = rb;
#if defined(__APPLE__) && defined(__aarch64__)
            for (; r <= re - 4; r += 4) {
                float32x4_t ac = vld1q_f32(cc + r);
                for (int k = 0; k < kb; ++k) ac = vfmsq_f32(ac, vld1q_f32(L_cols[k] + r), uc[k]);
                vst1q_f32(cc + r, ac);
            }
#endif
            for (; r < re; ++r) {
                float vc = cc[r];
                for (int k = 0; k < kb; ++k) vc -= L_cols[k][r] * sc[k];
                cc[r] = vc;
            }
        }
        if (re == r1) break;
    }
}

static inline void ozaki_panel_cgetrf_update(
    float *Pr, float *Pi, size_t ld, int jb0, int kb,
    int c_start, int c_end, int r0, int r1, int strip) {
    if (r0 >= r1) return;
    const float *Lr[8], *Li[8];
    for (int k = 0; k < kb; ++k) {
        Lr[k] = Pr + (size_t)(jb0 + k) * ld;
        Li[k] = Pi + (size_t)(jb0 + k) * ld;
    }
    for (int rb = r0; ; rb += strip) {
        const int re = strip && r1 - rb > strip ? rb + strip : r1;
        int c = c_start;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; c <= c_end - 4; c += 4) {
            float *c0r = Pr + (size_t)(c + 0) * ld, *c0i = Pi + (size_t)(c + 0) * ld;
            float *c1r = Pr + (size_t)(c + 1) * ld, *c1i = Pi + (size_t)(c + 1) * ld;
            float *c2r = Pr + (size_t)(c + 2) * ld, *c2i = Pi + (size_t)(c + 2) * ld;
            float *c3r = Pr + (size_t)(c + 3) * ld, *c3i = Pi + (size_t)(c + 3) * ld;
            float u0r[8], u0i[8], u1r[8], u1i[8], u2r[8], u2i[8], u3r[8], u3i[8];
            for (int k = 0; k < kb; ++k) {
                u0r[k] = c0r[jb0 + k]; u0i[k] = c0i[jb0 + k];
                u1r[k] = c1r[jb0 + k]; u1i[k] = c1i[jb0 + k];
                u2r[k] = c2r[jb0 + k]; u2i[k] = c2i[jb0 + k];
                u3r[k] = c3r[jb0 + k]; u3i[k] = c3i[jb0 + k];
            }
            int r = rb;
            for (; r <= re - 4; r += 4) {
                float32x4_t a0r = vld1q_f32(c0r + r), a0i = vld1q_f32(c0i + r);
                float32x4_t a1r = vld1q_f32(c1r + r), a1i = vld1q_f32(c1i + r);
                float32x4_t a2r = vld1q_f32(c2r + r), a2i = vld1q_f32(c2i + r);
                float32x4_t a3r = vld1q_f32(c3r + r), a3i = vld1q_f32(c3i + r);
                for (int k = 0; k < kb; ++k) {
                    const float32x4_t lr = vld1q_f32(Lr[k] + r);
                    const float32x4_t li = vld1q_f32(Li[k] + r);
                    a0r = vfmaq_n_f32(vfmsq_n_f32(a0r, lr, u0r[k]), li, u0i[k]);
                    a0i = vfmsq_n_f32(vfmsq_n_f32(a0i, lr, u0i[k]), li, u0r[k]);
                    a1r = vfmaq_n_f32(vfmsq_n_f32(a1r, lr, u1r[k]), li, u1i[k]);
                    a1i = vfmsq_n_f32(vfmsq_n_f32(a1i, lr, u1i[k]), li, u1r[k]);
                    a2r = vfmaq_n_f32(vfmsq_n_f32(a2r, lr, u2r[k]), li, u2i[k]);
                    a2i = vfmsq_n_f32(vfmsq_n_f32(a2i, lr, u2i[k]), li, u2r[k]);
                    a3r = vfmaq_n_f32(vfmsq_n_f32(a3r, lr, u3r[k]), li, u3i[k]);
                    a3i = vfmsq_n_f32(vfmsq_n_f32(a3i, lr, u3i[k]), li, u3r[k]);
                }
                vst1q_f32(c0r + r, a0r); vst1q_f32(c0i + r, a0i);
                vst1q_f32(c1r + r, a1r); vst1q_f32(c1i + r, a1i);
                vst1q_f32(c2r + r, a2r); vst1q_f32(c2i + r, a2i);
                vst1q_f32(c3r + r, a3r); vst1q_f32(c3i + r, a3i);
            }
            for (; r < re; ++r) {
                float x0r = c0r[r], x0i = c0i[r], x1r = c1r[r], x1i = c1i[r];
                float x2r = c2r[r], x2i = c2i[r], x3r = c3r[r], x3i = c3i[r];
                for (int k = 0; k < kb; ++k) {
                    const float lr = Lr[k][r], li = Li[k][r];
                    x0r -= (lr * u0r[k] - li * u0i[k]); x0i -= (lr * u0i[k] + li * u0r[k]);
                    x1r -= (lr * u1r[k] - li * u1i[k]); x1i -= (lr * u1i[k] + li * u1r[k]);
                    x2r -= (lr * u2r[k] - li * u2i[k]); x2i -= (lr * u2i[k] + li * u2r[k]);
                    x3r -= (lr * u3r[k] - li * u3i[k]); x3i -= (lr * u3i[k] + li * u3r[k]);
                }
                c0r[r] = x0r; c0i[r] = x0i; c1r[r] = x1r; c1i[r] = x1i;
                c2r[r] = x2r; c2i[r] = x2i; c3r[r] = x3r; c3i[r] = x3i;
            }
        }
#endif
        for (; c < c_end; ++c) {
            float *ccr = Pr + (size_t)c * ld;
            float *cci = Pi + (size_t)c * ld;
            float ur[8], ui[8];
            for (int k = 0; k < kb; ++k) { ur[k] = ccr[jb0 + k]; ui[k] = cci[jb0 + k]; }
            int r = rb;
#if defined(__APPLE__) && defined(__aarch64__)
            for (; r <= re - 4; r += 4) {
                float32x4_t ar = vld1q_f32(ccr + r), ai = vld1q_f32(cci + r);
                for (int k = 0; k < kb; ++k) {
                    const float32x4_t lr = vld1q_f32(Lr[k] + r);
                    const float32x4_t li = vld1q_f32(Li[k] + r);
                    ar = vfmaq_n_f32(vfmsq_n_f32(ar, lr, ur[k]), li, ui[k]);
                    ai = vfmsq_n_f32(vfmsq_n_f32(ai, lr, ui[k]), li, ur[k]);
                }
                vst1q_f32(ccr + r, ar); vst1q_f32(cci + r, ai);
            }
#endif
            for (; r < re; ++r) {
                float vr = ccr[r], vi = cci[r];
                for (int k = 0; k < kb; ++k) {
                    const float lr = Lr[k][r], li = Li[k][r];
                    vr -= (lr * ur[k] - li * ui[k]);
                    vi -= (lr * ui[k] + li * ur[k]);
                }
                ccr[r] = vr; cci[r] = vi;
            }
        }
        if (re == r1) break;
    }
}

#endif
