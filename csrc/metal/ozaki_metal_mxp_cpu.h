#ifndef OZAKI_METAL_MXP_CPU_H
#define OZAKI_METAL_MXP_CPU_H

#include "ozaki_metal_mxp_pack.h"
#include "../ozaki_fp32_panel.h"

namespace __attribute__((visibility("hidden"))) ozaki {
namespace mxp {

// NEON microkernels. The panel scheduler owns all recursion, pivoting,
// parallel partitioning and scratch. Only arithmetic and register blocking
// differ between real columns and the two planes of a complex column.
constexpr int leaf_size = OZAKI_FP32_PANEL_LEAF;
constexpr float pivot_min = 1e-24f;
constexpr float pivot_max = 1e24f;

static inline void zmxp_ctrsm_right_leaf_range(
    size_t m_sz, int n, size_t t0, size_t t1,
    const float *inv_diag, const float *lpr, const float *lpi,
    float *Br, float *Bi, size_t ldb) {
    const size_t r_tile = 32u;
    const size_t n_sz = static_cast<size_t>(n);
    float tr[leaf_size][32];
    float ti[leaf_size][32];
    for (size_t t = t0; t < t1; ++t) {
        const size_t r0 = t * r_tile;
        const size_t len = (r0 + r_tile <= m_sz) ? r_tile : (m_sz - r0);
        for (size_t j = 0; j < n_sz; ++j) {
            std::memcpy(tr[j], Br + j * ldb + r0, len * sizeof(float));
            std::memcpy(ti[j], Bi + j * ldb + r0, len * sizeof(float));
        }
        for (int k = 0; k < n; ++k) {
            const float inv = inv_diag[k];
            float *kr = tr[k], *ki = ti[k];
            size_t r = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vinv = vdupq_n_f32(inv);
            for (; r + 3u < len; r += 4u) {
                vst1q_f32(kr + r, vmulq_f32(vld1q_f32(kr + r), vinv));
                vst1q_f32(ki + r, vmulq_f32(vld1q_f32(ki + r), vinv));
            }
#endif
            for (; r < len; ++r) { kr[r] *= inv; ki[r] *= inv; }

            const float *lkr = lpr + static_cast<size_t>(k) * n_sz;
            const float *lki = lpi + static_cast<size_t>(k) * n_sz;
            for (int j = k + 1; j < n; ++j) {
                const float sr = lkr[j], si = lki[j];
                if (sr == 0.0f && si == 0.0f) continue;
                float *jr = tr[j], *ji = ti[j];
                size_t i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
                const float32x4_t vsr = vdupq_n_f32(sr), vsi = vdupq_n_f32(si);
                for (; i + 3u < len; i += 4u) {
                    const float32x4_t vkr = vld1q_f32(kr + i), vki = vld1q_f32(ki + i);
                    float32x4_t vjr = vld1q_f32(jr + i), vji = vld1q_f32(ji + i);
                    vjr = vfmsq_f32(vfmsq_f32(vjr, vkr, vsr), vki, vsi);
                    vji = vfmaq_f32(vfmsq_f32(vji, vki, vsr), vkr, vsi);
                    vst1q_f32(jr + i, vjr);
                    vst1q_f32(ji + i, vji);
                }
#endif
                for (; i < len; ++i) {
                    const float xr = kr[i], xi = ki[i];
                    jr[i] -= (xr * sr + xi * si);
                    ji[i] -= (xi * sr - xr * si);
                }
            }
        }
        for (size_t j = 0; j < n_sz; ++j) {
            std::memcpy(Br + j * ldb + r0, tr[j], len * sizeof(float));
            std::memcpy(Bi + j * ldb + r0, ti[j], len * sizeof(float));
        }
    }
}

static inline void mxp_sgetrf_scale_rank1_rows(
    float *buf, size_t ld, int j, int jb_end, float inv_diag,
    const float *u_row, int r0, int r1,
    bool want_next_isamax = false,
    float *out_next_max = nullptr, int *out_next_piv = nullptr, bool *out_next_nan = nullptr) {
    const bool fuse_next = want_next_isamax && (j + 1 < jb_end) &&
                           out_next_max && out_next_piv && out_next_nan;
    if (r0 >= r1) {
        if (fuse_next) {
            *out_next_max = -1.0f;
            *out_next_piv = -1;
            *out_next_nan = false;
        }
        return;
    }
    float *cj = buf + static_cast<size_t>(j) * ld;
    const int rem_cols = jb_end - (j + 1);
    float *c_next = fuse_next ? (buf + static_cast<size_t>(j + 1) * ld) : nullptr;
    const float s_next = fuse_next ? u_row[0] : 0.0f;
    const bool next_fused = fuse_next && (s_next != 0.0f);

    float *cols[7];
    float su[7];
#if defined(__APPLE__) && defined(__aarch64__)
    float32x4_t vu[7];
#endif
    int active = 0;
    const int c_start = next_fused ? 1 : 0;
    for (int c = c_start; c < rem_cols; ++c) {
        const float s = u_row[c];
        if (s != 0.0f) {
            cols[active] = buf + static_cast<size_t>(j + 1 + c) * ld;
            su[active] = s;
#if defined(__APPLE__) && defined(__aarch64__)
            vu[active] = vdupq_n_f32(s);
#endif
            ++active;
        }
    }

    float best_max = -1.0f;
    int best_piv = -1;
    bool best_nan = false;

    int r = r0;
#if defined(__APPLE__) && defined(__aarch64__)
    const float32x4_t vinv = vdupq_n_f32(inv_diag);
    if (next_fused) {
        const float32x4_t vs_next = vdupq_n_f32(s_next);
        const uint32x4_t vexp = vdupq_n_u32(0x7F800000u);
        uint32x4_t vbad = vdupq_n_u32(0u);
        for (; r + 7 < r1; r += 8) {
            const float32x4_t l0 = vmulq_f32(vld1q_f32(cj + r), vinv);
            const float32x4_t l1 = vmulq_f32(vld1q_f32(cj + r + 4), vinv);
            vst1q_f32(cj + r, l0);
            vst1q_f32(cj + r + 4, l1);
            const float32x4_t n0 = vfmsq_f32(vld1q_f32(c_next + r), l0, vs_next);
            const float32x4_t n1 = vfmsq_f32(vld1q_f32(c_next + r + 4), l1, vs_next);
            vst1q_f32(c_next + r, n0);
            vst1q_f32(c_next + r + 4, n1);
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(n0), vexp), vexp));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(n1), vexp), vexp));
            const float bmax = vmaxvq_f32(vmaxq_f32(vabsq_f32(n0), vabsq_f32(n1)));
            if (!(bmax <= best_max)) {
                for (int k = r; k < r + 8; ++k) {
                    const float raw = c_next[k];
                    if (!std::isfinite(raw)) {
                        best_nan = true;
                        best_max = INFINITY;
                        best_piv = k;
                    } else if (!best_nan) {
                        const float av = std::fabs(raw);
                        if (av > best_max) {
                            best_max = av;
                            best_piv = k;
                        }
                    }
                }
            }
            for (int a = 0; a < active; ++a) {
                float *cc = cols[a];
                const float32x4_t s = vu[a];
                vst1q_f32(cc + r,     vfmsq_f32(vld1q_f32(cc + r),     l0, s));
                vst1q_f32(cc + r + 4, vfmsq_f32(vld1q_f32(cc + r + 4), l1, s));
            }
        }
        if ((vgetq_lane_u32(vbad, 0) | vgetq_lane_u32(vbad, 1) |
             vgetq_lane_u32(vbad, 2) | vgetq_lane_u32(vbad, 3)) != 0u) {
            best_nan = true;
            best_max = INFINITY;
        }
    } else {
        for (; r + 7 < r1; r += 8) {
            const float32x4_t l0 = vmulq_f32(vld1q_f32(cj + r), vinv);
            const float32x4_t l1 = vmulq_f32(vld1q_f32(cj + r + 4), vinv);
            vst1q_f32(cj + r, l0);
            vst1q_f32(cj + r + 4, l1);
            for (int a = 0; a < active; ++a) {
                float *cc = cols[a];
                const float32x4_t s = vu[a];
                vst1q_f32(cc + r,     vfmsq_f32(vld1q_f32(cc + r),     l0, s));
                vst1q_f32(cc + r + 4, vfmsq_f32(vld1q_f32(cc + r + 4), l1, s));
            }
        }
        for (; r + 3 < r1; r += 4) {
            const float32x4_t l0 = vmulq_f32(vld1q_f32(cj + r), vinv);
            vst1q_f32(cj + r, l0);
            for (int a = 0; a < active; ++a) {
                float *cc = cols[a];
                vst1q_f32(cc + r, vfmsq_f32(vld1q_f32(cc + r), l0, vu[a]));
            }
        }
    }
#endif
    for (; r < r1; ++r) {
        const float lv = cj[r] * inv_diag;
        cj[r] = lv;
        if (next_fused) {
            const float nv = c_next[r] - lv * s_next;
            c_next[r] = nv;
            if (!std::isfinite(nv)) {
                best_nan = true;
                best_max = INFINITY;
                best_piv = r;
            } else if (!best_nan) {
                const float av = std::fabs(nv);
                if (av > best_max) {
                    best_max = av;
                    best_piv = r;
                }
            }
        }
        for (int a = 0; a < active; ++a) {
            cols[a][r] -= lv * su[a];
        }
    }

    if (fuse_next) {
        if (next_fused) {
            *out_next_max = best_max;
            *out_next_piv = best_piv;
            *out_next_nan = best_nan;
        } else {
            ozaki_panel_isamax(c_next, r0, r1, out_next_max, out_next_piv, out_next_nan);
        }
    }
}

static inline void zmxp_cgetrf_scale_rank1_rows(
    float *Pr, float *Pi, size_t ld, int j, int jb_end,
    float inv_r, float inv_i,
    const float *ur_row, const float *ui_row, int r0, int r1,
    float *out_next_max = nullptr, int *out_next_piv = nullptr, bool *out_next_nan = nullptr) {
    const bool want_piv = (out_next_max != nullptr && (j + 1) < jb_end);
    if (want_piv) {
        *out_next_max = -1.0f;
        *out_next_piv = -1;
        *out_next_nan = false;
    }
    if (r0 >= r1) return;
    float *cjr = Pr + static_cast<size_t>(j) * ld;
    float *cji = Pi + static_cast<size_t>(j) * ld;
    const int rem_cols = jb_end - (j + 1);
    float *cols_r[7], *cols_i[7];
    float sur[7], sui[7];
    int active = 0;
    bool col0_is_next = false;
    if (want_piv) {
        // Keep column j+1 in registers for the next pivot search.
        cols_r[0] = Pr + static_cast<size_t>(j + 1) * ld;
        cols_i[0] = Pi + static_cast<size_t>(j + 1) * ld;
        sur[0] = ur_row[0];
        sui[0] = ui_row[0];
        active = 1;
        col0_is_next = true;
    }
    for (int c = (col0_is_next ? 1 : 0); c < rem_cols; ++c) {
        const float ur = ur_row[c], ui = ui_row[c];
        if (ur != 0.0f || ui != 0.0f) {
            cols_r[active] = Pr + static_cast<size_t>(j + 1 + c) * ld;
            cols_i[active] = Pi + static_cast<size_t>(j + 1 + c) * ld;
            sur[active] = ur;
            sui[active] = ui;
            ++active;
        }
    }
    float best_m = -1.0f;
    int best_p = -1;
    bool any_nan = false;
    int r = r0;
#if defined(__APPLE__) && defined(__aarch64__)
    const float32x4_t vir = vdupq_n_f32(inv_r);
    const float32x4_t vii = vdupq_n_f32(inv_i);
    float32x4_t vur[7], vui[7];
    for (int a = 0; a < active; ++a) {
        vur[a] = vdupq_n_f32(sur[a]);
        vui[a] = vdupq_n_f32(sui[a]);
    }
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    uint32x4_t vnan = vdupq_n_u32(0u);
    for (; r + 7 < r1; r += 8) {
        const float32x4_t zr0 = vld1q_f32(cjr + r), zi0 = vld1q_f32(cji + r);
        const float32x4_t zr1 = vld1q_f32(cjr + r + 4), zi1 = vld1q_f32(cji + r + 4);
        const float32x4_t lr0 = vfmsq_f32(vmulq_f32(zr0, vir), zi0, vii);
        const float32x4_t li0 = vfmaq_f32(vmulq_f32(zr0, vii), zi0, vir);
        const float32x4_t lr1 = vfmsq_f32(vmulq_f32(zr1, vir), zi1, vii);
        const float32x4_t li1 = vfmaq_f32(vmulq_f32(zr1, vii), zi1, vir);
        vst1q_f32(cjr + r, lr0); vst1q_f32(cji + r, li0);
        vst1q_f32(cjr + r + 4, lr1); vst1q_f32(cji + r + 4, li1);
        for (int a = 0; a < active; ++a) {
            float32x4_t ar0 = vld1q_f32(cols_r[a] + r), ai0 = vld1q_f32(cols_i[a] + r);
            float32x4_t ar1 = vld1q_f32(cols_r[a] + r + 4), ai1 = vld1q_f32(cols_i[a] + r + 4);
            ar0 = vfmaq_f32(vfmsq_f32(ar0, lr0, vur[a]), li0, vui[a]);
            ai0 = vfmsq_f32(vfmsq_f32(ai0, lr0, vui[a]), li0, vur[a]);
            ar1 = vfmaq_f32(vfmsq_f32(ar1, lr1, vur[a]), li1, vui[a]);
            ai1 = vfmsq_f32(vfmsq_f32(ai1, lr1, vui[a]), li1, vur[a]);
            vst1q_f32(cols_r[a] + r, ar0); vst1q_f32(cols_i[a] + r, ai0);
            vst1q_f32(cols_r[a] + r + 4, ar1); vst1q_f32(cols_i[a] + r + 4, ai1);
            if (col0_is_next && a == 0) {
                vnan = vorrq_u32(vnan, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(ar0), exp_m), exp_m));
                vnan = vorrq_u32(vnan, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(ai0), exp_m), exp_m));
                vnan = vorrq_u32(vnan, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(ar1), exp_m), exp_m));
                vnan = vorrq_u32(vnan, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(ai1), exp_m), exp_m));
                const float32x4_t m0 = vaddq_f32(vabsq_f32(ar0), vabsq_f32(ai0));
                const float32x4_t m1 = vaddq_f32(vabsq_f32(ar1), vabsq_f32(ai1));
                const float bm = vmaxnmvq_f32(vmaxnmq_f32(m0, m1));
                if (bm > best_m) {
                    float tmp[8];
                    vst1q_f32(tmp, m0);
                    vst1q_f32(tmp + 4, m1);
                    for (int k = 0; k < 8; ++k) {
                        if (tmp[k] > best_m) { best_m = tmp[k]; best_p = r + k; }
                    }
                }
            }
        }
    }
    for (; r + 3 < r1; r += 4) {
        const float32x4_t zr = vld1q_f32(cjr + r), zi = vld1q_f32(cji + r);
        const float32x4_t lr = vfmsq_f32(vmulq_f32(zr, vir), zi, vii);
        const float32x4_t li = vfmaq_f32(vmulq_f32(zr, vii), zi, vir);
        vst1q_f32(cjr + r, lr); vst1q_f32(cji + r, li);
        for (int a = 0; a < active; ++a) {
            float32x4_t ar = vld1q_f32(cols_r[a] + r), ai = vld1q_f32(cols_i[a] + r);
            ar = vfmaq_f32(vfmsq_f32(ar, lr, vur[a]), li, vui[a]);
            ai = vfmsq_f32(vfmsq_f32(ai, lr, vui[a]), li, vur[a]);
            vst1q_f32(cols_r[a] + r, ar); vst1q_f32(cols_i[a] + r, ai);
            if (col0_is_next && a == 0) {
                vnan = vorrq_u32(vnan, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(ar), exp_m), exp_m));
                vnan = vorrq_u32(vnan, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(ai), exp_m), exp_m));
                const float32x4_t m0 = vaddq_f32(vabsq_f32(ar), vabsq_f32(ai));
                if (vmaxnmvq_f32(m0) > best_m) {
                    float tmp[4];
                    vst1q_f32(tmp, m0);
                    for (int k = 0; k < 4; ++k) {
                        if (tmp[k] > best_m) { best_m = tmp[k]; best_p = r + k; }
                    }
                }
            }
        }
    }
    if (col0_is_next && vmaxvq_u32(vnan) != 0u) any_nan = true;
#endif
    for (; r < r1; ++r) {
        const float zr = cjr[r], zi = cji[r];
        const float lr = zr * inv_r - zi * inv_i;
        const float li = zr * inv_i + zi * inv_r;
        cjr[r] = lr; cji[r] = li;
        for (int a = 0; a < active; ++a) {
            const float nr = cols_r[a][r] - (lr * sur[a] - li * sui[a]);
            const float ni = cols_i[a][r] - (lr * sui[a] + li * sur[a]);
            cols_r[a][r] = nr;
            cols_i[a][r] = ni;
            if (col0_is_next && a == 0) {
                if (!std::isfinite(nr) || !std::isfinite(ni)) {
                    any_nan = true;
                } else {
                    const float mag = std::fabs(nr) + std::fabs(ni);
                    if (mag > best_m) { best_m = mag; best_p = r; }
                }
            }
        }
    }
    if (want_piv) {
        *out_next_max = best_m;
        *out_next_piv = best_p;
        *out_next_nan = any_nan;
    }
}

static inline int mxp_spotrf_lower_leaf_guarded(int n, float *A, int lda) {
    float buf[leaf_size][leaf_size];
    const size_t lda_sz = static_cast<size_t>(lda);
    for (int j = 0; j < n; ++j) {
        const float *col = A + static_cast<size_t>(j) * lda_sz;
        std::memcpy(&buf[j][j], col + j, static_cast<size_t>(n - j) * sizeof(float));
    }
    for (int j = 0; j < n; ++j) {
        const float diag = buf[j][j];
        if (!std::isfinite(diag) || !(diag >= pivot_min && diag <= pivot_max)) return 1;
        const float ljj = std::sqrt(diag);
        if (!std::isfinite(ljj) || !(ljj >= pivot_min && ljj <= pivot_max)) return 1;
        buf[j][j] = ljj;
        const float inv = 1.0f / ljj;
        int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
        const float32x4_t vinv = vdupq_n_f32(inv);
        for (; i + 3 < n; i += 4) {
            vst1q_f32(&buf[j][i], vmulq_f32(vld1q_f32(&buf[j][i]), vinv));
        }
#endif
        for (; i < n; ++i) buf[j][i] *= inv;

        const float *lj = buf[j];
        int c = j + 1;
        for (; c + 1 < n; c += 2) {
            const float s0 = lj[c];
            const float s1 = lj[c + 1];
            float *col0 = buf[c];
            float *col1 = buf[c + 1];
            col0[c] -= s0 * lj[c];
            int r = c + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vs0 = vdupq_n_f32(s0);
            const float32x4_t vs1 = vdupq_n_f32(s1);
            for (; r + 7 < n; r += 8) {
                const float32x4_t l0 = vld1q_f32(lj + r);
                const float32x4_t l1 = vld1q_f32(lj + r + 4);
                vst1q_f32(col0 + r,     vfmsq_f32(vld1q_f32(col0 + r),     vs0, l0));
                vst1q_f32(col0 + r + 4, vfmsq_f32(vld1q_f32(col0 + r + 4), vs0, l1));
                vst1q_f32(col1 + r,     vfmsq_f32(vld1q_f32(col1 + r),     vs1, l0));
                vst1q_f32(col1 + r + 4, vfmsq_f32(vld1q_f32(col1 + r + 4), vs1, l1));
            }
            for (; r + 3 < n; r += 4) {
                const float32x4_t l0 = vld1q_f32(lj + r);
                vst1q_f32(col0 + r, vfmsq_f32(vld1q_f32(col0 + r), vs0, l0));
                vst1q_f32(col1 + r, vfmsq_f32(vld1q_f32(col1 + r), vs1, l0));
            }
#endif
            for (; r < n; ++r) {
                const float lr = lj[r];
                col0[r] -= s0 * lr;
                col1[r] -= s1 * lr;
            }
        }
        for (; c < n; ++c) {
            const float s = lj[c];
            if (s == 0.0f) continue;
            float *col_c = buf[c];
            int r = c;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vs = vdupq_n_f32(s);
            for (; r + 3 < n; r += 4) {
                vst1q_f32(col_c + r, vfmsq_f32(vld1q_f32(col_c + r), vs, vld1q_f32(lj + r)));
            }
#endif
            for (; r < n; ++r) col_c[r] -= s * lj[r];
        }
    }
    for (int j = 0; j < n; ++j) {
        float *col = A + static_cast<size_t>(j) * lda_sz;
        std::memcpy(col + j, &buf[j][j], static_cast<size_t>(n - j) * sizeof(float));
    }
    return 0;
}

static inline int zmxp_cpotrf_lower_leaf_guarded(int n, float *Ar, float *Ai, int lda) {
    float br[leaf_size][leaf_size];
    float bi[leaf_size][leaf_size];
    const size_t lda_sz = static_cast<size_t>(lda);
    for (int j = 0; j < n; ++j) {
        std::memcpy(&br[j][j], Ar + static_cast<size_t>(j) * lda_sz + j, static_cast<size_t>(n - j) * sizeof(float));
        std::memcpy(&bi[j][j], Ai + static_cast<size_t>(j) * lda_sz + j, static_cast<size_t>(n - j) * sizeof(float));
    }
    for (int j = 0; j < n; ++j) {
        const float diag = br[j][j];
        if (!std::isfinite(diag) || !(diag >= pivot_min && diag <= pivot_max)) return 1;
        const float ljj = static_cast<float>(std::sqrt(static_cast<double>(diag)));
        if (!std::isfinite(ljj) || !(ljj >= pivot_min && ljj <= pivot_max)) return 1;
        br[j][j] = ljj;
        bi[j][j] = 0.0f;
        const float inv = static_cast<float>(1.0 / static_cast<double>(ljj));
        int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
        const float32x4_t vinv = vdupq_n_f32(inv);
        for (; i + 3 < n; i += 4) {
            vst1q_f32(&br[j][i], vmulq_f32(vld1q_f32(&br[j][i]), vinv));
            vst1q_f32(&bi[j][i], vmulq_f32(vld1q_f32(&bi[j][i]), vinv));
        }
#endif
        for (; i < n; ++i) { br[j][i] *= inv; bi[j][i] *= inv; }

        const float *ljr = br[j], *lji = bi[j];
        for (int c = j + 1; c < n; ++c) {
            const float sr = ljr[c], si = lji[c];
            if (sr == 0.0f && si == 0.0f) continue;
            float *cr = br[c], *ci = bi[c];
            cr[c] -= (sr * sr + si * si);
            int r = c + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vsr = vdupq_n_f32(sr), vsi = vdupq_n_f32(si);
            for (; r + 3 < n; r += 4) {
                const float32x4_t lrv = vld1q_f32(ljr + r), liv = vld1q_f32(lji + r);
                float32x4_t crv = vld1q_f32(cr + r), civ = vld1q_f32(ci + r);
                crv = vfmsq_f32(vfmsq_f32(crv, lrv, vsr), liv, vsi);
                civ = vfmaq_f32(vfmsq_f32(civ, liv, vsr), lrv, vsi);
                vst1q_f32(cr + r, crv); vst1q_f32(ci + r, civ);
            }
#endif
            for (; r < n; ++r) {
                const float lr = ljr[r], li = lji[r];
                cr[r] -= (lr * sr + li * si);
                ci[r] -= (li * sr - lr * si);
            }
        }
    }
    for (int j = 0; j < n; ++j) {
        std::memcpy(Ar + static_cast<size_t>(j) * lda_sz + j, &br[j][j], static_cast<size_t>(n - j) * sizeof(float));
        std::memcpy(Ai + static_cast<size_t>(j) * lda_sz + j, &bi[j][j], static_cast<size_t>(n - j) * sizeof(float));
    }
    return 0;
}

static inline void zmxp_cherk_lower_leaf_neon(
    int n, int k, const float *Ar, const float *Ai, int lda,
    float *Cr, float *Ci, int ldc) {
    float acc_r[leaf_size][leaf_size];
    float acc_i[leaf_size][leaf_size];
    for (int j = 0; j < n; ++j) {
        std::memset(&acc_r[j][j], 0, static_cast<size_t>(n - j) * sizeof(float));
        std::memset(&acc_i[j][j], 0, static_cast<size_t>(n - j) * sizeof(float));
    }
    const size_t lda_sz = static_cast<size_t>(lda);
    const size_t n_sz = static_cast<size_t>(n);
    float abr[32][leaf_size];
    float abi[32][leaf_size];
    for (int p0 = 0; p0 < k; p0 += 32) {
        const int kp = std::min(32, k - p0);
        for (int p = 0; p < kp; ++p) {
            std::memcpy(abr[p], Ar + static_cast<size_t>(p0 + p) * lda_sz, n_sz * sizeof(float));
            std::memcpy(abi[p], Ai + static_cast<size_t>(p0 + p) * lda_sz, n_sz * sizeof(float));
        }
        for (int p = 0; p < kp; ++p) {
            const float *ar = abr[p], *ai = abi[p];
            for (int j = 0; j < n; ++j) {
                const float sjr = ar[j], sji = ai[j];
                float *crj = acc_r[j], *cij = acc_i[j];
                crj[j] = std::fmaf(sji, sji, std::fmaf(sjr, sjr, crj[j]));
                int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
                const float32x4_t vsr = vdupq_n_f32(sjr), vsi = vdupq_n_f32(sji);
                for (; i + 3 < n; i += 4) {
                    const float32x4_t vr = vld1q_f32(ar + i), vi = vld1q_f32(ai + i);
                    vst1q_f32(crj + i, vfmaq_f32(vfmaq_f32(vld1q_f32(crj + i), vr, vsr), vi, vsi));
                    vst1q_f32(cij + i, vfmsq_f32(vfmaq_f32(vld1q_f32(cij + i), vi, vsr), vr, vsi));
                }
#endif
                for (; i < n; ++i) {
                    crj[i] += ar[i] * sjr + ai[i] * sji;
                    cij[i] += ai[i] * sjr - ar[i] * sji;
                }
            }
        }
    }
    const size_t ldc_sz = static_cast<size_t>(ldc);
    for (int j = 0; j < n; ++j) {
        float *cr = Cr + static_cast<size_t>(j) * ldc_sz;
        float *ci = Ci + static_cast<size_t>(j) * ldc_sz;
        cr[j] -= acc_r[j][j];
        ci[j] = 0.0f;
        int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; i + 3 < n; i += 4) {
            vst1q_f32(cr + i, vsubq_f32(vld1q_f32(cr + i), vld1q_f32(&acc_r[j][i])));
            vst1q_f32(ci + i, vsubq_f32(vld1q_f32(ci + i), vld1q_f32(&acc_i[j][i])));
        }
#endif
        for (; i < n; ++i) {
            cr[i] -= acc_r[j][i];
            ci[i] -= acc_i[j][i];
        }
    }
}

static inline int mxp_strtri_lower_unit_leaf(int n, const float *L, int ldl, float *W, int ldw) {
    float buf[leaf_size][leaf_size];
    for (int j = 0; j < n; ++j) {
        if (j > 0) std::memset(buf[j], 0, static_cast<size_t>(j) * sizeof(float));
    }
    for (int j = n - 1; j >= 0; --j) {
        const float *lj = L + static_cast<size_t>(j) * static_cast<size_t>(ldl);
        float *wj = buf[j];
        wj[j] = 1.0f;
        for (int i = j + 1; i < n; ++i) {
            if (!std::isfinite(lj[i])) return 1;
            wj[i] = -lj[i];
        }
        for (int k = n - 1; k >= j + 1; --k) {
            const float s = wj[k];
            if (s == 0.0f) continue;
            const float *wk = buf[k];
            int i = k + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vs = vdupq_n_f32(s);
            for (; i + 7 < n; i += 8) {
                vst1q_f32(wj + i,     vfmaq_f32(vld1q_f32(wj + i),     vld1q_f32(wk + i),     vs));
                vst1q_f32(wj + i + 4, vfmaq_f32(vld1q_f32(wj + i + 4), vld1q_f32(wk + i + 4), vs));
            }
            for (; i + 3 < n; i += 4) {
                vst1q_f32(wj + i, vfmaq_f32(vld1q_f32(wj + i), vld1q_f32(wk + i), vs));
            }
#endif
            for (; i < n; ++i) wj[i] += wk[i] * s;
        }
    }
    for (int j = 0; j < n; ++j) {
        std::memcpy(W + static_cast<size_t>(j) * static_cast<size_t>(ldw),
                    buf[j], static_cast<size_t>(n) * sizeof(float));
    }
    return 0;
}

static inline int mxp_strtri_lower_nonunit_leaf(int n, const float *L, int ldl, float *W, int ldw) {
    float buf[leaf_size][leaf_size];
    for (int j = 0; j < n; ++j) {
        if (j > 0) std::memset(buf[j], 0, static_cast<size_t>(j) * sizeof(float));
    }
    for (int j = n - 1; j >= 0; --j) {
        const float *lj = L + static_cast<size_t>(j) * static_cast<size_t>(ldl);
        const float diag = lj[j];
        if (!std::isfinite(diag) || !(diag >= pivot_min && diag <= pivot_max)) return 1;
        const float inv_d = 1.0f / diag;
        float *wj = buf[j];
        wj[j] = inv_d;
        for (int i = j + 1; i < n; ++i) {
            if (!std::isfinite(lj[i])) return 1;
            wj[i] = -lj[i] * inv_d;
        }
        for (int k = n - 1; k >= j + 1; --k) {
            const float s = wj[k];
            if (s == 0.0f) continue;
            const float *wk = buf[k];
            wj[k] = wk[k] * s;
            int i = k + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vs = vdupq_n_f32(s);
            for (; i + 7 < n; i += 8) {
                vst1q_f32(wj + i,     vfmaq_f32(vld1q_f32(wj + i),     vld1q_f32(wk + i),     vs));
                vst1q_f32(wj + i + 4, vfmaq_f32(vld1q_f32(wj + i + 4), vld1q_f32(wk + i + 4), vs));
            }
            for (; i + 3 < n; i += 4) {
                vst1q_f32(wj + i, vfmaq_f32(vld1q_f32(wj + i), vld1q_f32(wk + i), vs));
            }
#endif
            for (; i < n; ++i) wj[i] += wk[i] * s;
        }
    }
    for (int j = 0; j < n; ++j) {
        std::memcpy(W + static_cast<size_t>(j) * static_cast<size_t>(ldw),
                    buf[j], static_cast<size_t>(n) * sizeof(float));
    }
    return 0;
}

static inline void mxp_strtri_merge_small_neon(
    int n1, int n2,
    const float *W11, int ldw,
    const float *W22,
    const float *L21, int ldl,
    float *W21,
    float *T) {
    const size_t n2_sz = static_cast<size_t>(n2);
    const size_t ldw_sz = static_cast<size_t>(ldw);
    const size_t ldl_sz = static_cast<size_t>(ldl);

    /* Step 1: T = -W22 * L21 (exploits lower-triangular W22 -> half FLOPs, 4-col NEON). */
    std::memset(T, 0, static_cast<size_t>(n1) * n2_sz * sizeof(float));
    int j = 0;
    for (; j + 3 < n1; j += 4) {
        const float *l0 = L21 + static_cast<size_t>(j + 0) * ldl_sz;
        const float *l1 = L21 + static_cast<size_t>(j + 1) * ldl_sz;
        const float *l2 = L21 + static_cast<size_t>(j + 2) * ldl_sz;
        const float *l3 = L21 + static_cast<size_t>(j + 3) * ldl_sz;
        float *t0 = T + static_cast<size_t>(j + 0) * n2_sz;
        float *t1 = T + static_cast<size_t>(j + 1) * n2_sz;
        float *t2 = T + static_cast<size_t>(j + 2) * n2_sz;
        float *t3 = T + static_cast<size_t>(j + 3) * n2_sz;
        for (int k = 0; k < n2; ++k) {
            const float s0 = l0[k], s1 = l1[k], s2 = l2[k], s3 = l3[k];
            const float *wk = W22 + static_cast<size_t>(k) * ldw_sz;
            int i = k;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t v0 = vdupq_n_f32(s0), v1 = vdupq_n_f32(s1);
            const float32x4_t v2 = vdupq_n_f32(s2), v3 = vdupq_n_f32(s3);
            for (; i + 7 < n2; i += 8) {
                const float32x4_t w0 = vld1q_f32(wk + i);
                const float32x4_t w1 = vld1q_f32(wk + i + 4);
                vst1q_f32(t0 + i,     vfmsq_f32(vld1q_f32(t0 + i),     w0, v0));
                vst1q_f32(t0 + i + 4, vfmsq_f32(vld1q_f32(t0 + i + 4), w1, v0));
                vst1q_f32(t1 + i,     vfmsq_f32(vld1q_f32(t1 + i),     w0, v1));
                vst1q_f32(t1 + i + 4, vfmsq_f32(vld1q_f32(t1 + i + 4), w1, v1));
                vst1q_f32(t2 + i,     vfmsq_f32(vld1q_f32(t2 + i),     w0, v2));
                vst1q_f32(t2 + i + 4, vfmsq_f32(vld1q_f32(t2 + i + 4), w1, v2));
                vst1q_f32(t3 + i,     vfmsq_f32(vld1q_f32(t3 + i),     w0, v3));
                vst1q_f32(t3 + i + 4, vfmsq_f32(vld1q_f32(t3 + i + 4), w1, v3));
            }
            for (; i + 3 < n2; i += 4) {
                const float32x4_t w0 = vld1q_f32(wk + i);
                vst1q_f32(t0 + i, vfmsq_f32(vld1q_f32(t0 + i), w0, v0));
                vst1q_f32(t1 + i, vfmsq_f32(vld1q_f32(t1 + i), w0, v1));
                vst1q_f32(t2 + i, vfmsq_f32(vld1q_f32(t2 + i), w0, v2));
                vst1q_f32(t3 + i, vfmsq_f32(vld1q_f32(t3 + i), w0, v3));
            }
#endif
            for (; i < n2; ++i) {
                const float wv = wk[i];
                t0[i] -= wv * s0; t1[i] -= wv * s1;
                t2[i] -= wv * s2; t3[i] -= wv * s3;
            }
        }
    }
    for (; j < n1; ++j) {
        const float *lj = L21 + static_cast<size_t>(j) * ldl_sz;
        float *tj = T + static_cast<size_t>(j) * n2_sz;
        for (int k = 0; k < n2; ++k) {
            const float s0 = lj[k];
            if (s0 == 0.0f) continue;
            const float *wk = W22 + static_cast<size_t>(k) * ldw_sz;
            int i = k;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t v0 = vdupq_n_f32(s0);
            for (; i + 3 < n2; i += 4) {
                vst1q_f32(tj + i, vfmsq_f32(vld1q_f32(tj + i), vld1q_f32(wk + i), v0));
            }
#endif
            for (; i < n2; ++i) tj[i] -= wk[i] * s0;
        }
    }

    /* Step 2: W21 = T * W11 (exploits lower-triangular W11 -> half FLOPs, 4-col NEON). */
    j = 0;
    for (; j + 3 < n1; j += 4) {
        const float *u0 = W11 + static_cast<size_t>(j + 0) * ldw_sz;
        const float *u1 = W11 + static_cast<size_t>(j + 1) * ldw_sz;
        const float *u2 = W11 + static_cast<size_t>(j + 2) * ldw_sz;
        const float *u3 = W11 + static_cast<size_t>(j + 3) * ldw_sz;
        float *c0 = W21 + static_cast<size_t>(j + 0) * ldw_sz;
        float *c1 = W21 + static_cast<size_t>(j + 1) * ldw_sz;
        float *c2 = W21 + static_cast<size_t>(j + 2) * ldw_sz;
        float *c3 = W21 + static_cast<size_t>(j + 3) * ldw_sz;
        std::memset(c0, 0, n2_sz * sizeof(float));
        std::memset(c1, 0, n2_sz * sizeof(float));
        std::memset(c2, 0, n2_sz * sizeof(float));
        std::memset(c3, 0, n2_sz * sizeof(float));
        /* Triangular corner k in [j, j+3) */
        for (int k = j; k < j + 3; ++k) {
            const float *tk = T + static_cast<size_t>(k) * n2_sz;
            const float s0 = u0[k];
            const float s1 = (k >= j + 1) ? u1[k] : 0.0f;
            const float s2 = (k >= j + 2) ? u2[k] : 0.0f;
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t v0 = vdupq_n_f32(s0), v1 = vdupq_n_f32(s1), v2 = vdupq_n_f32(s2);
            for (; i + 3 < n2; i += 4) {
                const float32x4_t tv = vld1q_f32(tk + i);
                vst1q_f32(c0 + i, vfmaq_f32(vld1q_f32(c0 + i), tv, v0));
                if (k >= j + 1) vst1q_f32(c1 + i, vfmaq_f32(vld1q_f32(c1 + i), tv, v1));
                if (k >= j + 2) vst1q_f32(c2 + i, vfmaq_f32(vld1q_f32(c2 + i), tv, v2));
            }
#endif
            for (; i < n2; ++i) {
                const float tv = tk[i];
                c0[i] += tv * s0;
                if (k >= j + 1) c1[i] += tv * s1;
                if (k >= j + 2) c2[i] += tv * s2;
            }
        }
        // All four columns are active for k in [j+3, n1).
        for (int k = j + 3; k < n1; ++k) {
            const float *tk = T + static_cast<size_t>(k) * n2_sz;
            const float s0 = u0[k], s1 = u1[k], s2 = u2[k], s3 = u3[k];
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t v0 = vdupq_n_f32(s0), v1 = vdupq_n_f32(s1);
            const float32x4_t v2 = vdupq_n_f32(s2), v3 = vdupq_n_f32(s3);
            for (; i + 7 < n2; i += 8) {
                const float32x4_t tva = vld1q_f32(tk + i);
                const float32x4_t tvb = vld1q_f32(tk + i + 4);
                vst1q_f32(c0 + i,     vfmaq_f32(vld1q_f32(c0 + i),     tva, v0));
                vst1q_f32(c0 + i + 4, vfmaq_f32(vld1q_f32(c0 + i + 4), tvb, v0));
                vst1q_f32(c1 + i,     vfmaq_f32(vld1q_f32(c1 + i),     tva, v1));
                vst1q_f32(c1 + i + 4, vfmaq_f32(vld1q_f32(c1 + i + 4), tvb, v1));
                vst1q_f32(c2 + i,     vfmaq_f32(vld1q_f32(c2 + i),     tva, v2));
                vst1q_f32(c2 + i + 4, vfmaq_f32(vld1q_f32(c2 + i + 4), tvb, v2));
                vst1q_f32(c3 + i,     vfmaq_f32(vld1q_f32(c3 + i),     tva, v3));
                vst1q_f32(c3 + i + 4, vfmaq_f32(vld1q_f32(c3 + i + 4), tvb, v3));
            }
            for (; i + 3 < n2; i += 4) {
                const float32x4_t tva = vld1q_f32(tk + i);
                vst1q_f32(c0 + i, vfmaq_f32(vld1q_f32(c0 + i), tva, v0));
                vst1q_f32(c1 + i, vfmaq_f32(vld1q_f32(c1 + i), tva, v1));
                vst1q_f32(c2 + i, vfmaq_f32(vld1q_f32(c2 + i), tva, v2));
                vst1q_f32(c3 + i, vfmaq_f32(vld1q_f32(c3 + i), tva, v3));
            }
#endif
            for (; i < n2; ++i) {
                const float tv = tk[i];
                c0[i] += tv * s0; c1[i] += tv * s1;
                c2[i] += tv * s2; c3[i] += tv * s3;
            }
        }
    }
    for (; j < n1; ++j) {
        const float *uj = W11 + static_cast<size_t>(j) * ldw_sz;
        float *cj = W21 + static_cast<size_t>(j) * ldw_sz;
        std::memset(cj, 0, n2_sz * sizeof(float));
        for (int k = j; k < n1; ++k) {
            const float s0 = uj[k];
            if (s0 == 0.0f) continue;
            const float *tk = T + static_cast<size_t>(k) * n2_sz;
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t v0 = vdupq_n_f32(s0);
            for (; i + 3 < n2; i += 4) {
                vst1q_f32(cj + i, vfmaq_f32(vld1q_f32(cj + i), vld1q_f32(tk + i), v0));
            }
#endif
            for (; i < n2; ++i) cj[i] += tk[i] * s0;
        }
    }
}

struct MxpTrtriNormCtx {
    int n;
    bool unit_diag;
    const float *L;
    size_t ldl;
    const float *W;
    size_t ldw;
    double max_nl[max_workers];
    double max_nw[max_workers];
    float max_mw[max_workers];
    int bad[max_workers];
};

static inline void mxp_strtri_norm_worker(int tid, int nthreads, void *opaque) {
    MxpTrtriNormCtx *ctx = static_cast<MxpTrtriNormCtx *>(opaque);
    const int n = ctx->n;
    double nl = 0.0, nw = 0.0;
    float mw = 0.0f;
    int bad = 0;
#if defined(__APPLE__) && defined(__aarch64__)
    const uint32x4_t vexp = vdupq_n_u32(0x7F800000u);
#endif
    for (int j = tid; j < n; j += nthreads) {
        const float *lj = ctx->L + static_cast<size_t>(j) * ctx->ldl;
        const float *wj = ctx->W + static_cast<size_t>(j) * ctx->ldw;
        const int i_l0 = ctx->unit_diag ? (j + 1) : j;
        double sl = ctx->unit_diag ? 1.0 : 0.0;
        double sw = 0.0;
        int i = i_l0;
#if defined(__APPLE__) && defined(__aarch64__)
        float32x4_t vsl0 = vdupq_n_f32(0.0f), vsl1 = vdupq_n_f32(0.0f);
        uint32x4_t vbad = vdupq_n_u32(0u);
        for (; i + 7 < n; i += 8) {
            const float32x4_t a0 = vld1q_f32(lj + i);
            const float32x4_t a1 = vld1q_f32(lj + i + 4);
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a0), vexp), vexp));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(a1), vexp), vexp));
            vsl0 = vaddq_f32(vsl0, vabsq_f32(a0));
            vsl1 = vaddq_f32(vsl1, vabsq_f32(a1));
        }
        sl += static_cast<double>(vaddvq_f32(vaddq_f32(vsl0, vsl1)));
        if ((vgetq_lane_u32(vbad, 0) | vgetq_lane_u32(vbad, 1) |
             vgetq_lane_u32(vbad, 2) | vgetq_lane_u32(vbad, 3)) != 0u) bad = 1;
#endif
        for (; i < n; ++i) {
            const float lv = lj[i];
            if (!std::isfinite(lv)) { bad = 1; break; }
            sl += std::fabs(static_cast<double>(lv));
        }
        if (sl > nl) nl = sl;

        i = j;
#if defined(__APPLE__) && defined(__aarch64__)
        float32x4_t vsw0 = vdupq_n_f32(0.0f), vsw1 = vdupq_n_f32(0.0f);
        float32x4_t vmw0 = vdupq_n_f32(mw), vmw1 = vdupq_n_f32(mw);
        uint32x4_t vbadw = vdupq_n_u32(0u);
        for (; i + 7 < n; i += 8) {
            const float32x4_t b0 = vld1q_f32(wj + i);
            const float32x4_t b1 = vld1q_f32(wj + i + 4);
            vbadw = vorrq_u32(vbadw, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(b0), vexp), vexp));
            vbadw = vorrq_u32(vbadw, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(b1), vexp), vexp));
            const float32x4_t ab0 = vabsq_f32(b0);
            const float32x4_t ab1 = vabsq_f32(b1);
            vsw0 = vaddq_f32(vsw0, ab0);
            vsw1 = vaddq_f32(vsw1, ab1);
            vmw0 = vmaxq_f32(vmw0, ab0);
            vmw1 = vmaxq_f32(vmw1, ab1);
        }
        sw += static_cast<double>(vaddvq_f32(vaddq_f32(vsw0, vsw1)));
        mw = std::max(mw, vmaxvq_f32(vmaxq_f32(vmw0, vmw1)));
        if ((vgetq_lane_u32(vbadw, 0) | vgetq_lane_u32(vbadw, 1) |
             vgetq_lane_u32(vbadw, 2) | vgetq_lane_u32(vbadw, 3)) != 0u) bad = 1;
#endif
        for (; i < n; ++i) {
            const float wv = wj[i];
            if (!std::isfinite(wv)) { bad = 1; break; }
            const float aw = std::fabs(wv);
            if (aw > mw) mw = aw;
            sw += static_cast<double>(aw);
        }
        if (sw > nw) nw = sw;
    }
    ctx->max_nl[tid] = nl;
    ctx->max_nw[tid] = nw;
    ctx->max_mw[tid] = mw;
    ctx->bad[tid] = bad;
}

static inline int zmxp_ctrtri_lower_leaf(
    int n, bool unit_diag, const float *Lr, const float *Li, int ldl,
    float *Wr, float *Wi, int ldw) {
    float br[leaf_size][leaf_size];
    float bi[leaf_size][leaf_size];
    for (int j = 0; j < n; ++j) {
        if (j > 0) {
            std::memset(br[j], 0, static_cast<size_t>(j) * sizeof(float));
            std::memset(bi[j], 0, static_cast<size_t>(j) * sizeof(float));
        }
    }
    for (int j = n - 1; j >= 0; --j) {
        const float *ljr = Lr + static_cast<size_t>(j) * static_cast<size_t>(ldl);
        const float *lji = Li + static_cast<size_t>(j) * static_cast<size_t>(ldl);
        float *wjr = br[j], *wji = bi[j];
        float inv_d = 1.0f;
        if (unit_diag) {
            wjr[j] = 1.0f;
            wji[j] = 0.0f;
        } else {
            const float dk = ljr[j];
            if (!std::isfinite(dk) || !(dk >= pivot_min && dk <= pivot_max)) return 1;
            inv_d = static_cast<float>(1.0 / static_cast<double>(dk));
            if (!std::isfinite(inv_d)) return 1;
            wjr[j] = inv_d;
            wji[j] = 0.0f;
        }
        /* Solve L_{j+1..n-1, j+1..n-1} * w_{j+1..n-1, j} = -inv_d * L_{j+1..n-1, j}
         * via W_{j+1..n-1, j+1..n-1} * (-inv_d * L_{j+1..n-1, j}). */
        float rhs_r[leaf_size], rhs_i[leaf_size];
        for (int i = j + 1; i < n; ++i) {
            if (!std::isfinite(ljr[i]) || !std::isfinite(lji[i])) return 1;
            rhs_r[i] = -inv_d * ljr[i];
            rhs_i[i] = -inv_d * lji[i];
            wjr[i] = 0.0f;
            wji[i] = 0.0f;
        }
        for (int k = j + 1; k < n; ++k) {
            const float sr = rhs_r[k], si = rhs_i[k];
            if (sr == 0.0f && si == 0.0f) continue;
            const float *wkr = br[k], *wki = bi[k];
            int i = k;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vsr = vdupq_n_f32(sr), vsi = vdupq_n_f32(si);
            for (; i + 3 < n; i += 4) {
                const float32x4_t wr = vld1q_f32(wkr + i), wi = vld1q_f32(wki + i);
                vst1q_f32(wjr + i, vfmsq_f32(vfmaq_f32(vld1q_f32(wjr + i), wr, vsr), wi, vsi));
                vst1q_f32(wji + i, vfmaq_f32(vfmaq_f32(vld1q_f32(wji + i), wr, vsi), wi, vsr));
            }
#endif
            for (; i < n; ++i) {
                wjr[i] += (wkr[i] * sr - wki[i] * si);
                wji[i] += (wkr[i] * si + wki[i] * sr);
            }
        }
    }
    for (int j = 0; j < n; ++j) {
        std::memcpy(Wr + static_cast<size_t>(j) * static_cast<size_t>(ldw), br[j], static_cast<size_t>(n) * sizeof(float));
        std::memcpy(Wi + static_cast<size_t>(j) * static_cast<size_t>(ldw), bi[j], static_cast<size_t>(n) * sizeof(float));
    }
    return 0;
}

static inline void zmxp_ctrtri_small_cgemm(
    int M, int N, int K, float sign_a,
    const float *Ar, const float *Ai, int lda,
    const float *Br, const float *Bi, int ldb,
    float *Cr, float *Ci, int ldc, bool lower_a, bool lower_b) {
    const size_t lda_sz = static_cast<size_t>(lda);
    const size_t ldb_sz = static_cast<size_t>(ldb);
    const size_t ldc_sz = static_cast<size_t>(ldc);
    for (int j = 0; j < N; ++j) {
        float *cr = Cr + static_cast<size_t>(j) * ldc_sz;
        float *ci = Ci + static_cast<size_t>(j) * ldc_sz;
        std::memset(cr, 0, static_cast<size_t>(M) * sizeof(float));
        std::memset(ci, 0, static_cast<size_t>(M) * sizeof(float));
        const float *br = Br + static_cast<size_t>(j) * ldb_sz;
        const float *bi = Bi + static_cast<size_t>(j) * ldb_sz;
        const int k0 = lower_b ? j : 0;
        for (int k = k0; k < K; ++k) {
            const float sr = sign_a * br[k];
            const float si = sign_a * bi[k];
            if (sr == 0.0f && si == 0.0f) continue;
            const float *ar = Ar + static_cast<size_t>(k) * lda_sz;
            const float *ai = Ai + static_cast<size_t>(k) * lda_sz;
            int i = lower_a ? k : 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float32x4_t vsr = vdupq_n_f32(sr), vsi = vdupq_n_f32(si);
            for (; i + 3 < M; i += 4) {
                const float32x4_t arv = vld1q_f32(ar + i), aiv = vld1q_f32(ai + i);
                vst1q_f32(cr + i, vfmsq_f32(vfmaq_f32(vld1q_f32(cr + i), arv, vsr), aiv, vsi));
                vst1q_f32(ci + i, vfmaq_f32(vfmaq_f32(vld1q_f32(ci + i), arv, vsi), aiv, vsr));
            }
#endif
            for (; i < M; ++i) {
                cr[i] += (ar[i] * sr - ai[i] * si);
                ci[i] += (ar[i] * si + ai[i] * sr);
            }
        }
    }
}

static inline int check_complex_inverse(
    int n, bool unit_diag, const float *Lr, const float *Li, int ldl,
    float *Wr, float *Wi, int ldw, double cond_limit,
    float *out_max_wr = nullptr, float *out_max_wi = nullptr) {
    /* Fast NEON-friendly L1 upper bound + fused max_wr/max_wi scan (0 extra passes!). */
    thread_local std::vector<float> rsum_l, rsum_w;
    rsum_l.assign(static_cast<size_t>(n), unit_diag ? 1.0f : 0.0f);
    rsum_w.assign(static_cast<size_t>(n), 0.0f);
    float *rl = rsum_l.data(), *rw = rsum_w.data();
    float max_wr = 0.0f, max_wi = 0.0f;
#if defined(__APPLE__) && defined(__aarch64__)
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    uint32x4_t vbad = vdupq_n_u32(0u);
    float32x4_t vmwr = vdupq_n_f32(0.0f), vmwi = vdupq_n_f32(0.0f);
#endif
    for (int j = 0; j < n; ++j) {
        const float *ljr = Lr + static_cast<size_t>(j) * static_cast<size_t>(ldl);
        const float *lji = Li + static_cast<size_t>(j) * static_cast<size_t>(ldl);
        const float *wjr = Wr + static_cast<size_t>(j) * static_cast<size_t>(ldw);
        const float *wji = Wi + static_cast<size_t>(j) * static_cast<size_t>(ldw);
        int i = unit_diag ? (j + 1) : j;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; i + 3 < n; i += 4) {
            const float32x4_t vr = vld1q_f32(ljr + i), vi = vld1q_f32(lji + i);
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vr), exp_m), exp_m));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vi), exp_m), exp_m));
            vst1q_f32(rl + i, vaddq_f32(vld1q_f32(rl + i), vaddq_f32(vabsq_f32(vr), vabsq_f32(vi))));
        }
#endif
        for (; i < n; ++i) {
            if (!std::isfinite(ljr[i]) || !std::isfinite(lji[i])) return 1;
            rl[i] += std::fabs(ljr[i]) + std::fabs(lji[i]);
        }
        i = j;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; i + 3 < n; i += 4) {
            const float32x4_t vr = vld1q_f32(wjr + i), vi = vld1q_f32(wji + i);
            const float32x4_t ar = vabsq_f32(vr), ai = vabsq_f32(vi);
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vr), exp_m), exp_m));
            vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vi), exp_m), exp_m));
            vmwr = vmaxnmq_f32(vmwr, ar);
            vmwi = vmaxnmq_f32(vmwi, ai);
            vst1q_f32(rw + i, vaddq_f32(vld1q_f32(rw + i), vaddq_f32(ar, ai)));
        }
#endif
        for (; i < n; ++i) {
            if (!std::isfinite(wjr[i]) || !std::isfinite(wji[i])) return 1;
            const float ar = std::fabs(wjr[i]), ai = std::fabs(wji[i]);
            if (ar > max_wr) max_wr = ar;
            if (ai > max_wi) max_wi = ai;
            rw[i] += ar + ai;
        }
    }
#if defined(__APPLE__) && defined(__aarch64__)
    if (vmaxvq_u32(vbad) != 0u) return 1;
    max_wr = std::fmax(max_wr, vmaxnmvq_f32(vmwr));
    max_wi = std::fmax(max_wi, vmaxnmvq_f32(vmwi));
#endif
    double nl = 0.0, nw = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(rl[i]) || !std::isfinite(rw[i])) return 1;
        if (rl[i] > nl) nl = rl[i];
        if (rw[i] > nw) nw = rw[i];
    }
    const double cond = nl * nw;
    if (out_max_wr) *out_max_wr = max_wr;
    if (out_max_wi) *out_max_wi = max_wi;
    return (std::isfinite(cond) && cond <= 2.0 * cond_limit) ? 0 : 1;
}

struct ZmxpCpu3mBuildCtx {
    int rows, cols, ld;
    const float *Xr, *Xi;
    float *Xp;
    int ldp;
    bool sub_imag;
    float t_mr[max_workers];
    float t_mi[max_workers];
    int t_bad[max_workers];
};

static inline void zmxp_cpu_3m_build_sum_worker(int tid, int nthreads, void *opaque) {
    ZmxpCpu3mBuildCtx *ctx = static_cast<ZmxpCpu3mBuildCtx *>(opaque);
    const int c0 = (ctx->cols * tid) / nthreads;
    const int c1 = (ctx->cols * (tid + 1)) / nthreads;
    const size_t ld = static_cast<size_t>(ctx->ld);
    const size_t ldp = static_cast<size_t>(ctx->ldp);
    const int rows = ctx->rows;
    const bool sub = ctx->sub_imag;
    float mr = 0.0f, mi = 0.0f;
    int bad = 0;
    for (int c = c0; c < c1; ++c) {
        const float *sr = ctx->Xr + static_cast<size_t>(c) * ld;
        const float *si = ctx->Xi + static_cast<size_t>(c) * ld;
        float *dp = ctx->Xp + static_cast<size_t>(c) * ldp;
        int r = 0;
#if defined(__APPLE__) && defined(__aarch64__)
        float32x4_t vmr = vdupq_n_f32(0.0f), vmi = vdupq_n_f32(0.0f);
        const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
        uint32x4_t vbad = vdupq_n_u32(0u);
        if (sub) {
            for (; r + 3 < rows; r += 4) {
                const float32x4_t vr = vld1q_f32(sr + r);
                const float32x4_t vi = vld1q_f32(si + r);
                vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vr), exp_m), exp_m));
                vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vi), exp_m), exp_m));
                vmr = vmaxnmq_f32(vmr, vabsq_f32(vr));
                vmi = vmaxnmq_f32(vmi, vabsq_f32(vi));
                vst1q_f32(dp + r, vsubq_f32(vr, vi));
            }
        } else {
            for (; r + 3 < rows; r += 4) {
                const float32x4_t vr = vld1q_f32(sr + r);
                const float32x4_t vi = vld1q_f32(si + r);
                vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vr), exp_m), exp_m));
                vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vi), exp_m), exp_m));
                vmr = vmaxnmq_f32(vmr, vabsq_f32(vr));
                vmi = vmaxnmq_f32(vmi, vabsq_f32(vi));
                vst1q_f32(dp + r, vaddq_f32(vr, vi));
            }
        }
        if (vmaxvq_u32(vbad) != 0u) bad = 1;
        mr = std::fmax(mr, vmaxnmvq_f32(vmr));
        mi = std::fmax(mi, vmaxnmvq_f32(vmi));
#endif
        for (; r < rows; ++r) {
            const float vr = sr[r], vi = si[r];
            if (!std::isfinite(vr) || !std::isfinite(vi)) bad = 1;
            const float ar = std::fabs(vr), ai = std::fabs(vi);
            if (ar > mr) mr = ar;
            if (ai > mi) mi = ai;
            dp[r] = sub ? (vr - vi) : (vr + vi);
        }
    }
    ctx->t_mr[tid] = mr;
    ctx->t_mi[tid] = mi;
    ctx->t_bad[tid] = bad;
}

struct ZmxpCpu3mCombineCtx {
    int M, N, ldc, ldt;
    float s_re, s_im;
    bool overwrite_c;
    const float *T;
    float *Cr, *Ci;
};

static inline void zmxp_cpu_3m_combine_worker(int tid, int nthreads, void *opaque) {
    const ZmxpCpu3mCombineCtx *ctx = static_cast<const ZmxpCpu3mCombineCtx *>(opaque);
    const int c0 = (ctx->N * tid) / nthreads;
    const int c1 = (ctx->N * (tid + 1)) / nthreads;
    const size_t ldc = static_cast<size_t>(ctx->ldc);
    const size_t ldt = static_cast<size_t>(ctx->ldt);
    const int M = ctx->M;
    const float sre = ctx->s_re, sim = ctx->s_im;
    const bool ow = ctx->overwrite_c;
    for (int c = c0; c < c1; ++c) {
        const float *tc = ctx->T + static_cast<size_t>(c) * ldt;
        float *cr = ctx->Cr + static_cast<size_t>(c) * ldc;
        float *ci = ctx->Ci + static_cast<size_t>(c) * ldc;
        int r = 0;
#if defined(__APPLE__) && defined(__aarch64__)
        const float32x4_t vsr = vdupq_n_f32(sre);
        const float32x4_t vsi = vdupq_n_f32(sim);
        if (ow) {
            for (; r + 3 < M; r += 4) {
                const float32x4_t tv = vld1q_f32(tc + r);
                vst1q_f32(cr + r, vmulq_f32(tv, vsr));
                vst1q_f32(ci + r, vmulq_f32(tv, vsi));
            }
        } else {
            for (; r + 3 < M; r += 4) {
                const float32x4_t tv = vld1q_f32(tc + r);
                vst1q_f32(cr + r, vfmaq_f32(vld1q_f32(cr + r), tv, vsr));
                vst1q_f32(ci + r, vfmaq_f32(vld1q_f32(ci + r), tv, vsi));
            }
        }
#endif
        if (ow) {
            for (; r < M; ++r) {
                const float tv = tc[r];
                cr[r] = sre * tv;
                ci[r] = sim * tv;
            }
        } else {
            for (; r < M; ++r) {
                const float tv = tc[r];
                cr[r] += sre * tv;
                ci[r] += sim * tv;
            }
        }
    }
}

constexpr int panel_workers = 6;

inline int split(int n, int align = leaf_size) {
    const int s = padded(n / 2, align);
    return s > 0 && s < n ? s : n / 2;
}

// Pack the third real product only for well-balanced complex operands.
// The CPU panel's 10-bit guard is independent of the GPU working precision.
inline bool pack_sum(int m, int n, Panel x, float *out, int ld, bool difference) {
    ZmxpCpu3mBuildCtx args = {m, n, x.ld, x.r, x.i, out, ld, difference, {}, {}, {}};
    const int workers = uint64_t(m) * n < 32768 ? 1 : panel_workers;
    const int used = parallel<Complex>(workers, [&](int tid, int nt) {
        zmxp_cpu_3m_build_sum_worker(tid, nt, &args);
    });
    Maxima max;
    for (int t = 0; t < used; ++t) {
        if (args.t_bad[t]) return false;
        max.r = std::max(max.r, args.t_mr[t]);
        max.i = std::max(max.i, args.t_mi[t]);
    }
    if (!(max.r > 0 && max.i > 0)) return false;
    int er = 0, ei = 0;
    std::frexp(max.r, &er);
    std::frexp(max.i, &ei);
    return std::abs(er - ei) <= 10;
}

template<class T>
struct Cpu {
    static constexpr bool z = planar<T>;

    static int gemm(int m, int n, int k, Panel a, Panel b, Panel c,
                    bool adjoint = false, float sign = -1, float beta = 1) {
        if (!m || !n || !k) return 0;
        auto mul = [&](int rows, float alpha, const float *x, int ldx, const float *y, int ldy,
                       float accum, float *dst, int ld) {
            return ozaki_cpu_sme_neon_sgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS,
                                             adjoint ? OZAKI_CPU_TRANS : OZAKI_CPU_NO_TRANS,
                                             rows, n, k, alpha, x, ldx, y, ldy, accum, dst, ld);
        };
        if constexpr (!z) return mul(m, sign, a.r, a.ld, b.r, b.ld, beta, c.r, c.ld);

        const float ii = adjoint ? sign : -sign;
        auto four = [&](int rows, Panel x, Panel out) {
            return mul(rows, sign, x.r, x.ld, b.r, b.ld, beta, out.r, out.ld) ||
                   mul(rows, ii, x.i, x.ld, b.i, b.ld, 1, out.r, out.ld) ||
                   mul(rows, -ii, x.r, x.ld, b.i, b.ld, beta, out.i, out.ld) ||
                   mul(rows, sign, x.i, x.ld, b.r, b.ld, 1, out.i, out.ld);
        };
        if (std::min({m, n, k}) < 128) return four(m, a, c);
        const int rb = adjoint ? n : k, cb = adjoint ? k : n;
        const int ldb = padded(rb, 16);
        const size_t size_b = size_t(ldb) * cb;
        // Bound the CPU temporary panels to 8 MiB while GPU updates are in flight.
        constexpr size_t cap = 2u * 1024 * 1024;
        if (size_b > cap / 2) return four(m, a, c);
        const size_t per_row = size_t(k) + n;
        const int capacity = int((cap - size_b) / per_row);
        const int block = padded(m, 16) > capacity ? capacity / 64 * 64 : m;
        if (block < 128) return four(m, a, c);

        thread_local std::vector<float> scratch;
        const int ld = padded(block, 16);
        const size_t size = size_b + per_row * ld;
        if (scratch.size() < size) scratch.resize(size);
        float *bp = scratch.data(), *ap = bp + size_b, *tmp = ap + size_t(ld) * k;
        if (!pack_sum(rb, cb, b, bp, ldb, adjoint)) return four(m, a, c);
        for (int i = 0; i < m; i += block) {
            const int rows = std::min(block, m - i), ldt = padded(rows, 16);
            const auto x = a.at(i, 0), out = c.at(i, 0);
            if (rows < 64 || !pack_sum(rows, k, x, ap, ldt, false)) {
                if (four(rows, x, out)) return 1;
                continue;
            }
            auto combine = [&](float sr, float si, bool overwrite) {
                ZmxpCpu3mCombineCtx args = {rows, n, c.ld, ldt, sr, si, overwrite, tmp, out.r, out.i};
                mixed::run_complex_team(panel_workers, zmxp_cpu_3m_combine_worker, &args);
            };
            if (mul(rows, 1, x.r, x.ld, b.r, b.ld, 0, tmp, ldt)) return 1;
            combine(sign, -sign, beta == 0);
            if (mul(rows, 1, x.i, x.ld, b.i, b.ld, 0, tmp, ldt)) return 1;
            combine(ii, ii, false);
            if (mul(rows, sign, ap, ldt, bp, ldb, 1, out.i, out.ld)) return 1;
        }
        return 0;
    }

    template<class E>
    static void exchange(Planes<E> col, int j, int p) {
        if (j == p) return;
        std::swap(col.r[j], col.r[p]);
        if constexpr (z) std::swap(col.i[j], col.i[p]);
    }

    template<class StorageT = Float>
    static void swap(int n, Planes<typename StorageT::Element> a, int first, int last,
                     const int *piv, int first_col = 0, float *diag = nullptr) {
        if (!n || last <= first) return;
        int local[1024];
        std::vector<int> extra;
        if (last - first > 1024) extra.resize(last - first);
        int *active = extra.empty() ? local : extra.data();
        int count = 0;
        for (int i = first; i < last; ++i)
            if (piv[i] != i) active[count++] = i;
        if (!count) return;
        const bool wide = n >= (z ? 32 : 16) && uint64_t(n) * count >= (z ? 16384u : 8192u);
        parallel<T>(wide ? max_workers : 1, [&](int tid, int nt) {
            const int end = int(int64_t(n) * (tid + 1) / nt);
            for (int c = int(int64_t(n) * tid / nt); c < end; ++c) {
                auto col = a.at(0, c);
                const int d = first_col + c;
                bool touched = false;
                for (int j = 0; j < count; ++j) {
                    const int i = active[j];
                    exchange(col, i, piv[i]);
                    if constexpr (!z && StorageT::compact)
                        touched |= d == i || d == piv[i];
                }
                if (touched && diag) diag[d] = StorageT::decode(col.r[d]);
            }
        });
    }

    template<bool Right>
    static int solve_leaf(int m, int n, Panel l, Panel b) {
        const int k = Right ? n : m;
        float inv[leaf_size], lr[leaf_size * leaf_size], li[z ? leaf_size * leaf_size : 1];
        for (int j = 0; j < k; ++j) {
            auto col = l.at(0, j);
            if constexpr (Right) {
                const float d = col.r[j];
                if (!(d >= pivot_min && d <= pivot_max)) return 1;
                inv[j] = z ? float(1.0 / double(d)) : 1.f / d;
            }
            for (int i = j + 1; i < k; ++i) {
                lr[j * k + i] = col.r[i];
                if constexpr (z) li[j * k + i] = col.i[i];
            }
        }
        constexpr int tile = z ? 32 : 64;
        const int tasks = Right ? (m + tile - 1) / tile : n;
        const bool wide = Right ? m >= (z ? 256 : 512) : n >= (z ? 128 : 256);
        parallel<T>(wide ? max_workers : 1, [&](int tid, int nt) {
            const size_t lo = size_t(tasks) * tid / nt;
            const size_t hi = size_t(tasks) * (tid + 1) / nt;
            if constexpr (Right && z)
                zmxp_ctrsm_right_leaf_range(m, n, lo, hi, inv, lr, li, b.r, b.i, b.ld);
            else if constexpr (Right)
                ozaki_panel_strsm_right(m, n, lo, hi, inv, lr, b.r, b.ld);
            else if constexpr (z)
                ozaki_panel_ctrsm_left(m, lo, hi, lr, li, b.r, b.i, b.ld);
            else
                ozaki_panel_strsm_left(m, lo, hi, lr, b.r, b.ld);
        });
        return 0;
    }

    static int left(int m, int n, Panel l, Panel b) {
        if (!m || !n) return 0;
        if (m <= leaf_size) return solve_leaf<false>(m, n, l, b);
        if (m >= 256 && n > 4096) {
            for (int j = 0; j < n; j += 4096)
                if (left(m, std::min(4096, n - j), l, b.at(0, j))) return 1;
            return 0;
        }
        const int s = split(m);
        auto b2 = b.at(s, 0);
        return left(s, n, l, b) ||
               gemm(m - s, n, s, l.at(s, 0), b, b2) ||
               left(m - s, n, l.at(s, s), b2);
    }

    static int right(int m, int n, Panel l, Panel b) {
        if (!m || !n) return 0;
        if (n <= leaf_size) return solve_leaf<true>(m, n, l, b);
        const int s = split(n);
        auto b2 = b.at(0, s);
        return right(m, s, l, b) ||
               gemm(m, n - s, s, b, l.at(s, 0), b2, true) ||
               right(m, n - s, l.at(s, s), b2);
    }

    static int off_diagonal(int n, int k, Panel a, Panel c) {
        if (n <= leaf_size) return 0;
        const int s = split(n);
        auto a2 = a.at(s, 0);
        return off_diagonal(s, k, a, c) ||
               gemm(n - s, s, k, a2, a, c.at(s, 0), true) ||
               off_diagonal(n - s, k, a2, c.at(s, s));
    }

    static int rank_k(int n, int k, Panel a, Panel c) {
        const int blocks = (n + leaf_size - 1) / leaf_size;
        const bool wide = blocks >= (z ? 2 : 4) && k >= (z ? 32 : 64);
        parallel<T>(wide ? max_workers : 1, [&](int tid, int nt) {
            for (int j = tid * leaf_size; j < n; j += nt * leaf_size) {
                const int size = std::min(leaf_size, n - j);
                const auto x = a.at(j, 0), y = c.at(j, j);
                if constexpr (z)
                    zmxp_cherk_lower_leaf_neon(size, k, x.r, x.i, a.ld, y.r, y.i, c.ld);
                else
                    ozaki_panel_ssyrk_lower(size, k, x.r, a.ld, y.r, c.ld);
            }
        });
        return off_diagonal(n, k, a, c);
    }

    static int chol(int n, Panel a) {
        if (n <= leaf_size) {
            if constexpr (z) return zmxp_cpotrf_lower_leaf_guarded(n, a.r, a.i, a.ld);
            return mxp_spotrf_lower_leaf_guarded(n, a.r, a.ld);
        }
        const int s = split(n);
        const auto l = a.at(s, 0), c = a.at(s, s);
        return chol(s, a) || right(n - s, s, a, l) || rank_k(n - s, s, l, c) || chol(n - s, c);
    }

    struct alignas(128) Pivot {
        float magnitude;
        int row;
        bool bad;
    };

    // At most eight columns share a pivot search and a batched update.
    // Each worker owns fixed rows for rank-one updates, then whole columns
    // for pivot application outside this microblock.
    static int lu_leaf(int m, int n, Panel a, int *piv) {
        const int k = std::min(m, n);
        Pivot candidates[panel_workers];
        bool rejected = false;
        float ir = 0, ii = 0, ur[8], ui[8];
        auto worker = [&](int tid, int nt, TeamBarrier &bar) {
            const int fast = z || nt == 1 ? 0 : fast_cores();
            auto cut = [&](int i) {
                if (fast && fast < nt) return boundary(i, nt, 0, m, 4, fast);
                return i == nt ? m : (int(int64_t(m) * i / nt) & ~3);
            };
            const int r0 = cut(tid), r1 = cut(tid + 1);
            Pivot &p = candidates[tid];
            int sense = 0;
            for (int first = 0; first < k; first += 8) {
                const int end = std::min(first + 8, k);
                for (int j = first; j < end; ++j) {
                    const auto col = a.at(0, j);
                    if (j == first || (z && nt == 1)) {
                        const int lo = std::max(r0, j);
                        if constexpr (z)
                            ozaki_panel_icamax(col.r, col.i, lo, r1, &p.magnitude, &p.row, &p.bad);
                        else
                            ozaki_panel_isamax(col.r, lo, r1, &p.magnitude, &p.row, &p.bad);
                    }
                    bar.wait_n(sense, nt);
                    if (!tid) {
                        Pivot best = candidates[0];
                        for (int t = 0; t < nt; ++t) {
                            const auto &v = candidates[t];
                            if (v.bad) rejected = true;
                            if (v.row >= 0 && v.magnitude > best.magnitude) best = v;
                        }
                        if (best.row < 0) rejected = true;
                        if (!rejected) {
                            piv[j] = best.row;
                            if (j != best.row) {
                                for (int c = first; c < end; ++c)
                                    exchange(a.at(0, c), j, best.row);
                            }
                            const float d = col.r[j];
                            const float mag = z ? std::hypotf(d, col.i[j]) : std::abs(d);
                            rejected = !(mag >= pivot_min && mag <= pivot_max);
                            if (!rejected && j + 1 < m) {
                                if constexpr (z) {
                                    auto inv = ScalarTraits<T>::divide({1, 0}, {d, col.i[j]});
                                    ir = float(inv.re);
                                    ii = float(inv.im);
                                    rejected = !std::isfinite(ir) || !std::isfinite(ii);
                                } else ir = 1.f / d;
                                for (int c = j + 1; c < end; ++c) {
                                    const auto u = a.at(j, c);
                                    ur[c - j - 1] = *u.r;
                                    if constexpr (z) ui[c - j - 1] = *u.i;
                                }
                            }
                        }
                    }
                    bar.wait_n(sense, nt);
                    if (rejected) return;
                    if (j + 1 == m) continue;
                    const int lo = std::max(r0, j + 1);
                    const bool fuse = j + 1 < end && (!z || nt > 1);
                    if constexpr (z)
                        zmxp_cgetrf_scale_rank1_rows(a.r, a.i, a.ld, j, end, ir, ii, ur, ui, lo, r1,
                                                     fuse ? &p.magnitude : nullptr, &p.row, &p.bad);
                    else
                        mxp_sgetrf_scale_rank1_rows(a.r, a.ld, j, end, ir, ur, lo, r1, fuse,
                                                    &p.magnitude, &p.row, &p.bad);
                }
                bar.wait_n(sense, nt);
                auto apply = [&](int c) {
                    auto col = a.at(0, c);
                    for (int j = first; j < end; ++j) exchange(col, j, piv[j]);
                    return col;
                };
                for (int c = first * tid / nt; c < first * (tid + 1) / nt; ++c) apply(c);
                const int c1 = end + (n - end) * (tid + 1) / nt;
                for (int c = end + (n - end) * tid / nt; c < c1; ++c) {
                    const auto u = apply(c);
                    for (int j = first; j < end; ++j) {
                        const auto l = a.at(0, j);
                        const float sr = u.r[j], si = z ? u.i[j] : 0;
                        if (sr == 0 && si == 0) continue;
                        for (int i = j + 1; i < end; ++i) {
                            if constexpr (z) {
                                u.r[i] -= l.r[i] * sr - l.i[i] * si;
                                u.i[i] -= l.r[i] * si + l.i[i] * sr;
                            } else u.r[i] -= l.r[i] * sr;
                        }
                    }
                }
                bar.wait_n(sense, nt);
                if (end < k) {
                    const int lo = std::max(r0, end);
                    if constexpr (z)
                        ozaki_panel_cgetrf_update(a.r, a.i, a.ld, first, 8, end, n, lo, r1, 256);
                    else
                        ozaki_panel_sgetrf_update(a.r, a.ld, first, 8, end, n, lo, r1, 1024);
                    bar.wait_n(sense, nt);
                }
            }
        };
        if (m < 1024 || k < 8 || !fixed_team(team_size(panel_workers), worker)) {
            TeamBarrier serial;
            worker(0, 1, serial);
        }
        return rejected;
    }

    static int lu(int m, int n, Panel a, int *piv,
                  int leaf = z && !ozaki_cpu_sme_neon_available() ? 32 : leaf_size) {
        const int k = std::min(m, n);
        if (k <= leaf) return lu_leaf(m, n, a, piv);
        const int s = split(k, leaf);
        if (lu(m, s, a, piv, leaf)) return 1;
        const auto b = a.at(0, s), c = a.at(s, s);
        swap(n - s, b, 0, s, piv);
        if (left(s, n - s, a, b) ||
            gemm(m - s, n - s, s, a.at(s, 0), b, c) ||
            lu(m - s, n - s, c, piv + s, leaf)) return 1;
        for (int j = s; j < k; ++j) piv[j] += s;
        swap(s, a, s, k, piv);
        return 0;
    }

    static int inverse(int n, bool unit, Panel l, Panel w, double limit, Maxima &max,
                       PanelStorage<T> &tmp) {
        max = {};
        if (!n) return 0;
        const int blocks = (n + leaf_size - 1) / leaf_size;
        std::atomic<bool> failed{false};
        parallel<T>(std::min(blocks, max_workers), [&](int tid, int nt) {
            for (int j = tid * leaf_size; j < n; j += nt * leaf_size) {
                const int k = std::min(n - j, leaf_size);
                for (int c = j; c < j + k; ++c) {
                    const auto col = w.at(0, c);
                    std::fill_n(col.r, j, 0.f);
                    if constexpr (z) std::fill_n(col.i, j, 0.f);
                }
                const auto x = l.at(j, j), out = w.at(j, j);
                int rc;
                if constexpr (z)
                    rc = zmxp_ctrtri_lower_leaf(k, unit, x.r, x.i, x.ld, out.r, out.i, out.ld);
                else if (unit)
                    rc = mxp_strtri_lower_unit_leaf(k, x.r, x.ld, out.r, out.ld);
                else
                    rc = mxp_strtri_lower_nonunit_leaf(k, x.r, x.ld, out.r, out.ld);
                if (rc) failed.store(true, std::memory_order_relaxed);
            }
        });
        if (failed.load(std::memory_order_relaxed)) return 1;
        // W21 = (-W22 L21) W11. Small merges are independent NEON kernels.
        // Large merges use one temporary and a full team per GEMM.
        for (int s = leaf_size; s < n; s *= 2) {
            const int pairs = (n + s - 1) / (2 * s);
            const bool small = s <= (z ? 64 : 128);
            const auto scratch = tmp.grow(s, small ? s * pairs : s);
            parallel<T>(small ? std::min(pairs, max_workers) : 1, [&](int tid, int nt) {
                for (int p = tid; p < pairs; p += nt) {
                    const int j = 2 * p * s, k = j + s;
                    const int rows = std::min(s, n - k);
                    const auto x = w.at(j, j), y = w.at(k, k);
                    const auto b = l.at(k, j), out = w.at(k, j);
                    auto t = scratch.at(0, small ? p * s : 0);
                    t.ld = rows;
                    if (!small) {
                        if (gemm(rows, s, rows, y, b, t, false, -1, 0) ||
                            gemm(rows, s, s, t, x, out, false, 1, 0))
                            failed.store(true, std::memory_order_relaxed);
                    } else if constexpr (z) {
                        zmxp_ctrtri_small_cgemm(rows, s, rows, -1, y.r, y.i, y.ld, b.r, b.i, b.ld,
                                                 t.r, t.i, t.ld, true, false);
                        zmxp_ctrtri_small_cgemm(rows, s, s, 1, t.r, t.i, t.ld, x.r, x.i, x.ld,
                                                 out.r, out.i, out.ld, false, true);
                    } else {
                        mxp_strtri_merge_small_neon(s, rows, x.r, x.ld, y.r, b.r, b.ld, out.r, t.r);
                    }
                }
            });
            if (failed.load(std::memory_order_relaxed)) return 1;
        }
        if constexpr (z)
            return check_complex_inverse(n, unit, l.r, l.i, l.ld, w.r, w.i, w.ld, limit, &max.r, &max.i);
        MxpTrtriNormCtx norm = {n, unit, l.r, size_t(l.ld), w.r, size_t(w.ld), {}, {}, {}, {}};
        const int workers = n >= 256 ? std::min(max_workers, n / 32) : 1;
        const int used = parallel<T>(workers, [&](int tid, int nt) {
            mxp_strtri_norm_worker(tid, nt, &norm);
        });
        double nl = 0, nw = 0;
        for (int j = 0; j < used; ++j) {
            if (norm.bad[j]) return 1;
            nl = std::max(nl, norm.max_nl[j]);
            nw = std::max(nw, norm.max_nw[j]);
            max.r = std::max(max.r, norm.max_mw[j]);
        }
        return !(std::isfinite(nl * nw) && nl * nw <= limit);
    }
};

} // namespace mxp
} // namespace ozaki
#endif
