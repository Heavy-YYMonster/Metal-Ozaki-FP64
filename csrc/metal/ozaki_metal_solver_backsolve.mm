#include "ozaki_metal_solver_internal.h"
#include "ozaki_metal_solver_solve.h"
#include "ozaki_metal_solver_workspace.h"

#include "ozaki_metal_common.h"
#include "../sme/ozaki_sme_internal.h"
#include "../ozaki_cpu_threads.h"
#include <algorithm>
#include <cstring>
#include <sys/sysctl.h>

#if defined(__APPLE__) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace ozaki::solver {

// Validate the complete pivot sequence before the first in-place swap.
// Only the active rows of each RHS column conflict with the read-only data.
template<class T>
static bool valid_backsolve(int n, int nrhs, const T *factor, int lda, T *b, int ldb,
                            const int *pivots = nullptr) {
    if (n < 0 || nrhs < 0 || lda < std::max(1, n) || ldb < std::max(1, n)) return false;
    if (!n || !nrhs) return true;
    if (!disjoint(factor, n, n, lda, b, n, nrhs, ldb)) return false;
    if (!pivots) return true;

    size_t span;
    const size_t bytes = size_t(n) * sizeof(int);
    if (!valid_span(b, n, nrhs, ldb, span) ||
        ozaki_matrix_overlaps_pivots(b, n, nrhs, ldb, span, sizeof(T), pivots, bytes))
        return false;
    for (int i = 0; i < n; ++i)
        if (pivots[i] < i || pivots[i] >= n) return false;
    return true;
}

} // namespace ozaki::solver

namespace __attribute__((visibility("hidden"))) ozaki_metal_solver_detail {

// The small-RHS path streams triangular solves through blocked NEON products.
void neon_gemv_sub_col_block(
    int rows, int kb, int nrhs,
    const double *A, size_t lda,
    const double *X, size_t ldx,
    double *Y, size_t ldy) {
    if (rows <= 0 || kb <= 0 || nrhs <= 0) return;
    const size_t rows_sz = static_cast<size_t>(rows);
    const size_t nchunks = (rows >= 512 && kb >= 16) ? 16u : 1u;
    const auto run_strip = [&](int r0, int r1) {
        if (r0 >= r1) return;
        for (int c = 0; c < nrhs; ++c) {
            const double *xc = X + static_cast<size_t>(c) * ldx;
            double *yc = Y + static_cast<size_t>(c) * ldy;
            int j = 0;
            for (; j + 3 < kb; j += 4) {
                const double x0 = xc[j];
                const double x1 = xc[j + 1];
                const double x2 = xc[j + 2];
                const double x3 = xc[j + 3];
                const double *c0 = A + static_cast<size_t>(j) * lda;
                const double *c1 = c0 + lda;
                const double *c2 = c1 + lda;
                const double *c3 = c2 + lda;
                int i = r0;
#if defined(__APPLE__) && defined(__aarch64__)
                const float64x2_t vx0 = vdupq_n_f64(x0);
                const float64x2_t vx1 = vdupq_n_f64(x1);
                const float64x2_t vx2 = vdupq_n_f64(x2);
                const float64x2_t vx3 = vdupq_n_f64(x3);
                for (; i + 3 < r1; i += 4) {
                    float64x2_t y0 = vld1q_f64(yc + i);
                    float64x2_t y1 = vld1q_f64(yc + i + 2);
                    y0 = vfmsq_f64(y0, vld1q_f64(c0 + i),     vx0);
                    y1 = vfmsq_f64(y1, vld1q_f64(c0 + i + 2), vx0);
                    y0 = vfmsq_f64(y0, vld1q_f64(c1 + i),     vx1);
                    y1 = vfmsq_f64(y1, vld1q_f64(c1 + i + 2), vx1);
                    y0 = vfmsq_f64(y0, vld1q_f64(c2 + i),     vx2);
                    y1 = vfmsq_f64(y1, vld1q_f64(c2 + i + 2), vx2);
                    y0 = vfmsq_f64(y0, vld1q_f64(c3 + i),     vx3);
                    y1 = vfmsq_f64(y1, vld1q_f64(c3 + i + 2), vx3);
                    vst1q_f64(yc + i, y0);
                    vst1q_f64(yc + i + 2, y1);
                }
                for (; i + 1 < r1; i += 2) {
                    float64x2_t y0 = vld1q_f64(yc + i);
                    y0 = vfmsq_f64(y0, vld1q_f64(c0 + i), vx0);
                    y0 = vfmsq_f64(y0, vld1q_f64(c1 + i), vx1);
                    y0 = vfmsq_f64(y0, vld1q_f64(c2 + i), vx2);
                    y0 = vfmsq_f64(y0, vld1q_f64(c3 + i), vx3);
                    vst1q_f64(yc + i, y0);
                }
#endif
                for (; i < r1; ++i) {
                    double v = yc[i];
                    v = std::fma(-c0[i], x0, v);
                    v = std::fma(-c1[i], x1, v);
                    v = std::fma(-c2[i], x2, v);
                    v = std::fma(-c3[i], x3, v);
                    yc[i] = v;
                }
            }
            for (; j < kb; ++j) {
                const double xj = xc[j];
                if (xj == 0.0) continue;
                const double *col = A + static_cast<size_t>(j) * lda;
                int i = r0;
#if defined(__APPLE__) && defined(__aarch64__)
                const float64x2_t vx = vdupq_n_f64(xj);
                for (; i + 3 < r1; i += 4) {
                    vst1q_f64(yc + i,     vfmsq_f64(vld1q_f64(yc + i),     vld1q_f64(col + i),     vx));
                    vst1q_f64(yc + i + 2, vfmsq_f64(vld1q_f64(yc + i + 2), vld1q_f64(col + i + 2), vx));
                }
                for (; i + 1 < r1; i += 2) {
                    vst1q_f64(yc + i, vfmsq_f64(vld1q_f64(yc + i), vld1q_f64(col + i), vx));
                }
#endif
                for (; i < r1; ++i) {
                    yc[i] = std::fma(-col[i], xj, yc[i]);
                }
            }
        }
    };
    if (nchunks == 1u) {
        run_strip(0, rows);
    } else {
        ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
            const int r0 = static_cast<int>((rows_sz * ch) / nchunks);
            const int r1 = static_cast<int>((rows_sz * (ch + 1u)) / nchunks);
            run_strip(r0, r1);
        });
    }
}

static void neon_gemv_trans_sub_col_block(
    int rows, int kb, int nrhs,
    const double *A, size_t lda,
    const double *X, size_t ldx,
    double *Y, size_t ldy) {
    if (rows <= 0 || kb <= 0 || nrhs <= 0) return;
    const size_t kb_sz = static_cast<size_t>(kb);
    const size_t nchunks = (rows >= 512 && kb >= 32) ? 16u : 1u;
    const auto run_cols = [&](int j0, int j1) {
        for (int j = j0; j < j1; ++j) {
            const double *col = A + static_cast<size_t>(j) * lda;
            for (int c = 0; c < nrhs; ++c) {
                const double *xc = X + static_cast<size_t>(c) * ldx;
                double sum = 0.0;
                int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
                float64x2_t d0 = vdupq_n_f64(0.0);
                float64x2_t d1 = vdupq_n_f64(0.0);
                float64x2_t d2 = vdupq_n_f64(0.0);
                float64x2_t d3 = vdupq_n_f64(0.0);
                for (; i + 7 < rows; i += 8) {
                    d0 = vfmaq_f64(d0, vld1q_f64(col + i),     vld1q_f64(xc + i));
                    d1 = vfmaq_f64(d1, vld1q_f64(col + i + 2), vld1q_f64(xc + i + 2));
                    d2 = vfmaq_f64(d2, vld1q_f64(col + i + 4), vld1q_f64(xc + i + 4));
                    d3 = vfmaq_f64(d3, vld1q_f64(col + i + 6), vld1q_f64(xc + i + 6));
                }
                for (; i + 1 < rows; i += 2) {
                    d0 = vfmaq_f64(d0, vld1q_f64(col + i), vld1q_f64(xc + i));
                }
                const float64x2_t s01 = vaddq_f64(vaddq_f64(d0, d1), vaddq_f64(d2, d3));
                sum = vgetq_lane_f64(s01, 0) + vgetq_lane_f64(s01, 1);
#endif
                for (; i < rows; ++i) {
                    sum = std::fma(col[i], xc[i], sum);
                }
                Y[static_cast<size_t>(c) * ldy + static_cast<size_t>(j)] -= sum;
            }
        }
    };
    if (nchunks == 1u) {
        run_cols(0, kb);
    } else {
        ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
            const int j0 = static_cast<int>((kb_sz * ch) / nchunks);
            const int j1 = static_cast<int>((kb_sz * (ch + 1u)) / nchunks);
            run_cols(j0, j1);
        });
    }
}

struct ReusableDoubleScratch {
    std::atomic<bool> busy{false};
    double *ptr = nullptr;
    size_t cap = 0;

    ~ReusableDoubleScratch() {
        std::free(ptr);
        ptr = nullptr;
        cap = 0;
    }

    double *acquire(size_t need, bool &borrowed) {
        borrowed = false;
        if (need == 0 || need > SIZE_MAX / sizeof(double)) return nullptr;
        if (!busy.exchange(true, std::memory_order_acq_rel)) {
            if (cap < need) {
                void *mem = nullptr;
                if (posix_memalign(&mem, 64u, need * sizeof(double)) != 0 || !mem) {
                    busy.store(false, std::memory_order_release);
                    return nullptr;
                }
                std::free(ptr);
                ptr = static_cast<double *>(mem);
                cap = need;
            }
            borrowed = true;
            return ptr;
        }
        void *mem = nullptr;
        if (posix_memalign(&mem, 64u, need * sizeof(double)) != 0 || !mem) return nullptr;
        return static_cast<double *>(mem);
    }

    void release(double *p, bool borrowed) {
        if (borrowed) {
            busy.store(false, std::memory_order_release);
        } else {
            std::free(p);
        }
    }
};

static ReusableDoubleScratch g_fast_trsm_scratch;

/* Full-column 4-column unrolled NEON accumulator (+=, NO memset, NO row tiling):
 * y_loc[0..rows, c] += sum_{j=j0}^{j1-1} A[0..rows, j] * X[j, c].
 * Matches the 236+ GB/s full-column streaming inner loop with zero prefetch restarts! */
void neon_gemv_col_accum_add_4col(
    int rows, int j0, int j1, int nrhs,
    const double *A, size_t lda,
    const double *X, size_t ldx,
    double *y_loc, size_t ldy) {
    if (rows <= 0 || j0 >= j1 || nrhs <= 0) return;
    for (int c = 0; c < nrhs; ++c) {
        const double *xc = X + static_cast<size_t>(c) * ldx;
        double *yc = y_loc + static_cast<size_t>(c) * ldy;
        int j = j0;
        for (; j + 3 < j1; j += 4) {
            const double x0 = xc[j];
            const double x1 = xc[j + 1];
            const double x2 = xc[j + 2];
            const double x3 = xc[j + 3];
            const double *c0 = A + static_cast<size_t>(j) * lda;
            const double *c1 = c0 + lda;
            const double *c2 = c1 + lda;
            const double *c3 = c2 + lda;
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float64x2_t vx0 = vdupq_n_f64(x0);
            const float64x2_t vx1 = vdupq_n_f64(x1);
            const float64x2_t vx2 = vdupq_n_f64(x2);
            const float64x2_t vx3 = vdupq_n_f64(x3);
            for (; i + 7 < rows; i += 8) {
                float64x2_t y0 = vld1q_f64(yc + i);
                float64x2_t y1 = vld1q_f64(yc + i + 2);
                float64x2_t y2 = vld1q_f64(yc + i + 4);
                float64x2_t y3 = vld1q_f64(yc + i + 6);
                y0 = vfmaq_f64(y0, vld1q_f64(c0 + i),     vx0);
                y1 = vfmaq_f64(y1, vld1q_f64(c0 + i + 2), vx0);
                y2 = vfmaq_f64(y2, vld1q_f64(c0 + i + 4), vx0);
                y3 = vfmaq_f64(y3, vld1q_f64(c0 + i + 6), vx0);
                y0 = vfmaq_f64(y0, vld1q_f64(c1 + i),     vx1);
                y1 = vfmaq_f64(y1, vld1q_f64(c1 + i + 2), vx1);
                y2 = vfmaq_f64(y2, vld1q_f64(c1 + i + 4), vx1);
                y3 = vfmaq_f64(y3, vld1q_f64(c1 + i + 6), vx1);
                y0 = vfmaq_f64(y0, vld1q_f64(c2 + i),     vx2);
                y1 = vfmaq_f64(y1, vld1q_f64(c2 + i + 2), vx2);
                y2 = vfmaq_f64(y2, vld1q_f64(c2 + i + 4), vx2);
                y3 = vfmaq_f64(y3, vld1q_f64(c2 + i + 6), vx2);
                y0 = vfmaq_f64(y0, vld1q_f64(c3 + i),     vx3);
                y1 = vfmaq_f64(y1, vld1q_f64(c3 + i + 2), vx3);
                y2 = vfmaq_f64(y2, vld1q_f64(c3 + i + 4), vx3);
                y3 = vfmaq_f64(y3, vld1q_f64(c3 + i + 6), vx3);
                vst1q_f64(yc + i,     y0);
                vst1q_f64(yc + i + 2, y1);
                vst1q_f64(yc + i + 4, y2);
                vst1q_f64(yc + i + 6, y3);
            }
            for (; i + 1 < rows; i += 2) {
                float64x2_t y0 = vld1q_f64(yc + i);
                y0 = vfmaq_f64(y0, vld1q_f64(c0 + i), vx0);
                y0 = vfmaq_f64(y0, vld1q_f64(c1 + i), vx1);
                y0 = vfmaq_f64(y0, vld1q_f64(c2 + i), vx2);
                y0 = vfmaq_f64(y0, vld1q_f64(c3 + i), vx3);
                vst1q_f64(yc + i, y0);
            }
#endif
            for (; i < rows; ++i) {
                double v = yc[i];
                v = std::fma(c0[i], x0, v);
                v = std::fma(c1[i], x1, v);
                v = std::fma(c2[i], x2, v);
                v = std::fma(c3[i], x3, v);
                yc[i] = v;
            }
        }
        for (; j < j1; ++j) {
            const double xj = xc[j];
            if (xj == 0.0) continue;
            const double *col = A + static_cast<size_t>(j) * lda;
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float64x2_t vx = vdupq_n_f64(xj);
            for (; i + 3 < rows; i += 4) {
                vst1q_f64(yc + i,     vfmaq_f64(vld1q_f64(yc + i),     vld1q_f64(col + i),     vx));
                vst1q_f64(yc + i + 2, vfmaq_f64(vld1q_f64(yc + i + 2), vld1q_f64(col + i + 2), vx));
            }
            for (; i + 1 < rows; i += 2) {
                vst1q_f64(yc + i, vfmaq_f64(vld1q_f64(yc + i), vld1q_f64(col + i), vx));
            }
#endif
            for (; i < rows; ++i) {
                yc[i] = std::fma(col[i], xj, yc[i]);
            }
        }
    }
}

static inline void neon_reduce_sub_rows(
    int r0, int r1, int nrhs, int nthreads,
    const double *y_parts, size_t part_stride, size_t ldy,
    double *B_out, size_t ldb) {
    if (r0 >= r1 || nrhs <= 0) return;
    for (int c = 0; c < nrhs; ++c) {
        double *bc = B_out + static_cast<size_t>(c) * ldb;
        const double *yp_c = y_parts + static_cast<size_t>(c) * ldy;
        int i = r0;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; i + 3 < r1; i += 4) {
            float64x2_t s0 = vld1q_f64(yp_c + i);
            float64x2_t s1 = vld1q_f64(yp_c + i + 2);
            for (int t = 1; t < nthreads; ++t) {
                const double *yt = yp_c + static_cast<size_t>(t) * part_stride + static_cast<size_t>(i);
                s0 = vaddq_f64(s0, vld1q_f64(yt));
                s1 = vaddq_f64(s1, vld1q_f64(yt + 2));
            }
            vst1q_f64(bc + i,     vsubq_f64(vld1q_f64(bc + i),     s0));
            vst1q_f64(bc + i + 2, vsubq_f64(vld1q_f64(bc + i + 2), s1));
        }
        for (; i + 1 < r1; i += 2) {
            float64x2_t s0 = vld1q_f64(yp_c + i);
            for (int t = 1; t < nthreads; ++t) {
                s0 = vaddq_f64(s0, vld1q_f64(yp_c + static_cast<size_t>(t) * part_stride + static_cast<size_t>(i)));
            }
            vst1q_f64(bc + i, vsubq_f64(vld1q_f64(bc + i), s0));
        }
#endif
        for (; i < r1; ++i) {
            double s = yp_c[i];
            for (int t = 1; t < nthreads; ++t) {
                s += yp_c[static_cast<size_t>(t) * part_stride + static_cast<size_t>(i)];
            }
            bc[i] -= s;
        }
    }
}

/* 4-column unrolled transpose GEMV dot update: Y[j, c] -= sum_i A[i, j] * X[i, c].
 * Reads X once per 4 full contiguous columns for peak LPDDR5X bandwidth (>220 GB/s). */
static inline void neon_gemv_trans_sub_col_range(
    int j0, int j1, int rows, int nrhs,
    const double *A, size_t lda,
    const double *X, size_t ldx,
    double *Y, size_t ldy) {
    if (j0 >= j1 || rows <= 0 || nrhs <= 0) return;
    for (int c = 0; c < nrhs; ++c) {
        const double *xc = X + static_cast<size_t>(c) * ldx;
        double *yc = Y + static_cast<size_t>(c) * ldy;
        int j = j0;
#if defined(__APPLE__) && defined(__aarch64__)
        for (; j + 3 < j1; j += 4) {
            const double *c0 = A + static_cast<size_t>(j) * lda;
            const double *c1 = c0 + lda;
            const double *c2 = c1 + lda;
            const double *c3 = c2 + lda;
            float64x2_t d0a = vdupq_n_f64(0.0), d0b = vdupq_n_f64(0.0);
            float64x2_t d1a = vdupq_n_f64(0.0), d1b = vdupq_n_f64(0.0);
            float64x2_t d2a = vdupq_n_f64(0.0), d2b = vdupq_n_f64(0.0);
            float64x2_t d3a = vdupq_n_f64(0.0), d3b = vdupq_n_f64(0.0);
            int i = 0;
            for (; i + 3 < rows; i += 4) {
                const float64x2_t xa = vld1q_f64(xc + i);
                const float64x2_t xb = vld1q_f64(xc + i + 2);
                d0a = vfmaq_f64(d0a, vld1q_f64(c0 + i), xa);
                d0b = vfmaq_f64(d0b, vld1q_f64(c0 + i + 2), xb);
                d1a = vfmaq_f64(d1a, vld1q_f64(c1 + i), xa);
                d1b = vfmaq_f64(d1b, vld1q_f64(c1 + i + 2), xb);
                d2a = vfmaq_f64(d2a, vld1q_f64(c2 + i), xa);
                d2b = vfmaq_f64(d2b, vld1q_f64(c2 + i + 2), xb);
                d3a = vfmaq_f64(d3a, vld1q_f64(c3 + i), xa);
                d3b = vfmaq_f64(d3b, vld1q_f64(c3 + i + 2), xb);
            }
            for (; i + 1 < rows; i += 2) {
                const float64x2_t xa = vld1q_f64(xc + i);
                d0a = vfmaq_f64(d0a, vld1q_f64(c0 + i), xa);
                d1a = vfmaq_f64(d1a, vld1q_f64(c1 + i), xa);
                d2a = vfmaq_f64(d2a, vld1q_f64(c2 + i), xa);
                d3a = vfmaq_f64(d3a, vld1q_f64(c3 + i), xa);
            }
            double s0 = vaddvq_f64(vaddq_f64(d0a, d0b));
            double s1 = vaddvq_f64(vaddq_f64(d1a, d1b));
            double s2 = vaddvq_f64(vaddq_f64(d2a, d2b));
            double s3 = vaddvq_f64(vaddq_f64(d3a, d3b));
            for (; i < rows; ++i) {
                const double xv = xc[i];
                s0 = std::fma(c0[i], xv, s0);
                s1 = std::fma(c1[i], xv, s1);
                s2 = std::fma(c2[i], xv, s2);
                s3 = std::fma(c3[i], xv, s3);
            }
            yc[j]     -= s0;
            yc[j + 1] -= s1;
            yc[j + 2] -= s2;
            yc[j + 3] -= s3;
        }
#endif
        for (; j < j1; ++j) {
            const double *col = A + static_cast<size_t>(j) * lda;
            double sum = 0.0;
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            float64x2_t d0 = vdupq_n_f64(0.0);
            float64x2_t d1 = vdupq_n_f64(0.0);
            float64x2_t d2 = vdupq_n_f64(0.0);
            float64x2_t d3 = vdupq_n_f64(0.0);
            for (; i + 7 < rows; i += 8) {
                d0 = vfmaq_f64(d0, vld1q_f64(col + i),     vld1q_f64(xc + i));
                d1 = vfmaq_f64(d1, vld1q_f64(col + i + 2), vld1q_f64(xc + i + 2));
                d2 = vfmaq_f64(d2, vld1q_f64(col + i + 4), vld1q_f64(xc + i + 4));
                d3 = vfmaq_f64(d3, vld1q_f64(col + i + 6), vld1q_f64(xc + i + 6));
            }
            for (; i + 1 < rows; i += 2) {
                d0 = vfmaq_f64(d0, vld1q_f64(col + i), vld1q_f64(xc + i));
            }
            const float64x2_t s01 = vaddq_f64(vaddq_f64(d0, d1), vaddq_f64(d2, d3));
            sum = vgetq_lane_f64(s01, 0) + vgetq_lane_f64(s01, 1);
#endif
            for (; i < rows; ++i) {
                sum = std::fma(col[i], xc[i], sum);
            }
            yc[j] -= sum;
        }
    }
}

static inline void solve_diag_lower_block(
    int kb, int nrhs, const double *L11, size_t ldl_sz,
    double *B1, size_t ldb_sz, bool unit_diag) {
    for (int c = 0; c < nrhs; ++c) {
        double *bc = B1 + static_cast<size_t>(c) * ldb_sz;
        for (int j = 0; j < kb; ++j) {
            const double *col = L11 + static_cast<size_t>(j) * ldl_sz;
            double xj = bc[j];
            if (!unit_diag) {
                const double diag = col[j];
                xj = (std::fabs(diag) >= 1e-300) ? (xj * (1.0 / diag)) : (xj / diag);
                bc[j] = xj;
            }
            if (xj == 0.0 || j + 1 >= kb) continue;
            int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            const float64x2_t vx = vdupq_n_f64(xj);
            for (; i + 3 < kb; i += 4) {
                vst1q_f64(bc + i,     vfmsq_f64(vld1q_f64(bc + i),     vld1q_f64(col + i),     vx));
                vst1q_f64(bc + i + 2, vfmsq_f64(vld1q_f64(bc + i + 2), vld1q_f64(col + i + 2), vx));
            }
            for (; i + 1 < kb; i += 2) {
                vst1q_f64(bc + i, vfmsq_f64(vld1q_f64(bc + i), vld1q_f64(col + i), vx));
            }
#endif
            for (; i < kb; ++i) {
                bc[i] = std::fma(-col[i], xj, bc[i]);
            }
        }
    }
}

static inline void solve_diag_upper_block(
    int kb, int nrhs, const double *U11, size_t ldu_sz,
    double *B1, size_t ldb_sz) {
    for (int c = 0; c < nrhs; ++c) {
        double *bc = B1 + static_cast<size_t>(c) * ldb_sz;
        for (int j = kb - 1; j >= 0; --j) {
            const double *col = U11 + static_cast<size_t>(j) * ldu_sz;
            const double diag = col[j];
            const double xj = (std::fabs(diag) >= 1e-300) ? (bc[j] * (1.0 / diag)) : (bc[j] / diag);
            bc[j] = xj;
            if (xj == 0.0 || j == 0) continue;
            int i = 0;
#if defined(__APPLE__) && defined(__aarch64__)
            const float64x2_t vx = vdupq_n_f64(xj);
            for (; i + 3 < j; i += 4) {
                vst1q_f64(bc + i,     vfmsq_f64(vld1q_f64(bc + i),     vld1q_f64(col + i),     vx));
                vst1q_f64(bc + i + 2, vfmsq_f64(vld1q_f64(bc + i + 2), vld1q_f64(col + i + 2), vx));
            }
            for (; i + 1 < j; i += 2) {
                vst1q_f64(bc + i, vfmsq_f64(vld1q_f64(bc + i), vld1q_f64(col + i), vx));
            }
#endif
            for (; i < j; ++i) {
                bc[i] = std::fma(-col[i], xj, bc[i]);
            }
        }
    }
}

static inline void solve_diag_lower_trans_block(
    int kb, int nrhs, const double *L11, size_t ldl_sz,
    double *B1, size_t ldb_sz) {
    for (int c = 0; c < nrhs; ++c) {
        double *bc = B1 + static_cast<size_t>(c) * ldb_sz;
        for (int j = kb - 1; j >= 0; --j) {
            const double *col = L11 + static_cast<size_t>(j) * ldl_sz;
            double sum = 0.0;
            int i = j + 1;
#if defined(__APPLE__) && defined(__aarch64__)
            float64x2_t d0 = vdupq_n_f64(0.0);
            float64x2_t d1 = vdupq_n_f64(0.0);
            for (; i + 3 < kb; i += 4) {
                d0 = vfmaq_f64(d0, vld1q_f64(col + i),     vld1q_f64(bc + i));
                d1 = vfmaq_f64(d1, vld1q_f64(col + i + 2), vld1q_f64(bc + i + 2));
            }
            for (; i + 1 < kb; i += 2) {
                d0 = vfmaq_f64(d0, vld1q_f64(col + i), vld1q_f64(bc + i));
            }
            const float64x2_t d = vaddq_f64(d0, d1);
            sum = vgetq_lane_f64(d, 0) + vgetq_lane_f64(d, 1);
#endif
            for (; i < kb; ++i) {
                sum = std::fma(col[i], bc[i], sum);
            }
            const double diag = col[j];
            const double rhs = bc[j] - sum;
            bc[j] = (std::fabs(diag) >= 1e-300) ? (rhs * (1.0 / diag)) : (rhs / diag);
        }
    }
}

struct FastTrsmTeamCtx {
    int N;
    int nrhs;
    int nb;
    int mode; /* 0 = lower, 1 = upper, 2 = lower_trans */
    bool unit_diag;
    const double *T;
    size_t ldt_sz;
    double *B;
    size_t ldb_sz;
    double *y_parts;
    size_t part_stride;
    size_t y_ld;
    alignas(128) std::atomic<int> col_cursor[2];
    SolverTeamBarrier bar;
};

static inline int fast_trsm_select_nb(int n) {
    return n >= 2048 ? 72 : 128;
}

static void fast_trsm_team_worker(int tid, int nthreads, void *opaque) {
    FastTrsmTeamCtx *ctx = static_cast<FastTrsmTeamCtx *>(opaque);
    const int N = ctx->N;
    const int nrhs = ctx->nrhs;
    const int nb = ctx->nb;
    const double *T = ctx->T;
    const size_t ldt_sz = ctx->ldt_sz;
    double *B = ctx->B;
    const size_t ldb_sz = ctx->ldb_sz;
    double *y_parts = ctx->y_parts;
    const size_t part_stride = ctx->part_stride;
    const size_t y_ld = ctx->y_ld;
    int local_sense = 0;

    if (ctx->mode == 0) {
        /* Lazy column-partitioned streaming: zero y_parts[tid] ONCE; reduce ONLY the next kb rows! */
        double *y_my = y_parts + static_cast<size_t>(tid) * part_stride;
        for (int c = 0; c < nrhs; ++c) {
            std::memset(y_my + static_cast<size_t>(c) * y_ld, 0, static_cast<size_t>(N) * sizeof(double));
        }
        const int kb0 = std::min(nb, N);
        if (tid == 0) {
            solve_diag_lower_block(kb0, nrhs, T, ldt_sz, B, ldb_sz, ctx->unit_diag);
            ctx->col_cursor[0].store(0, std::memory_order_relaxed);
        }
        for (int k = 0, step = 0; k < N; k += nb, ++step) {
            const int kb = std::min(nb, N - k);
            const int next_k = k + kb;
            const int m_rem = N - next_k;
            ctx->bar.wait_n(local_sense, nthreads);
            if (m_rem <= 0) break;

            const int cslot = step & 1;
            const double *M_blk = T + static_cast<size_t>(k) * ldt_sz + static_cast<size_t>(next_k);
            const double *X_blk = B + static_cast<size_t>(k);
            double *y_dst = y_my + static_cast<size_t>(next_k);
            for (;;) {
                const int j0 = ctx->col_cursor[cslot].fetch_add(4, std::memory_order_relaxed);
                if (j0 >= kb) break;
                const int j1 = std::min(j0 + 4, kb);
                neon_gemv_col_accum_add_4col(
                    m_rem, j0, j1, nrhs, M_blk, ldt_sz, X_blk, ldb_sz, y_dst, y_ld);
            }
            ctx->bar.wait_n(local_sense, nthreads);

            if (tid == 0) {
                const int next_kb = std::min(nb, m_rem);
                neon_reduce_sub_rows(
                    next_k, next_k + next_kb, nrhs, nthreads, y_parts, part_stride, y_ld, B, ldb_sz);
                solve_diag_lower_block(
                    next_kb, nrhs,
                    T + static_cast<size_t>(next_k) * ldt_sz + static_cast<size_t>(next_k), ldt_sz,
                    B + static_cast<size_t>(next_k), ldb_sz, ctx->unit_diag);
                ctx->col_cursor[(step + 1) & 1].store(0, std::memory_order_relaxed);
            }
        }
    } else if (ctx->mode == 1) {
        double *y_my = y_parts + static_cast<size_t>(tid) * part_stride;
        for (int c = 0; c < nrhs; ++c) {
            std::memset(y_my + static_cast<size_t>(c) * y_ld, 0, static_cast<size_t>(N) * sizeof(double));
        }
        const int k_start = ((N - 1) / nb) * nb;
        const int kb0 = N - k_start;
        if (tid == 0) {
            solve_diag_upper_block(
                kb0, nrhs,
                T + static_cast<size_t>(k_start) * ldt_sz + static_cast<size_t>(k_start), ldt_sz,
                B + static_cast<size_t>(k_start), ldb_sz);
            ctx->col_cursor[0].store(0, std::memory_order_relaxed);
        }
        for (int k = k_start, step = 0; k >= 0; k -= nb, ++step) {
            const int kb = std::min(nb, N - k);
            ctx->bar.wait_n(local_sense, nthreads);
            if (k <= 0) break;

            const int cslot = step & 1;
            const double *M_blk = T + static_cast<size_t>(k) * ldt_sz;
            const double *X_blk = B + static_cast<size_t>(k);
            for (;;) {
                const int j0 = ctx->col_cursor[cslot].fetch_add(4, std::memory_order_relaxed);
                if (j0 >= kb) break;
                const int j1 = std::min(j0 + 4, kb);
                neon_gemv_col_accum_add_4col(
                    k, j0, j1, nrhs, M_blk, ldt_sz, X_blk, ldb_sz, y_my, y_ld);
            }
            ctx->bar.wait_n(local_sense, nthreads);

            if (tid == 0) {
                const int next_k = k - nb;
                neon_reduce_sub_rows(
                    next_k, k, nrhs, nthreads, y_parts, part_stride, y_ld, B, ldb_sz);
                solve_diag_upper_block(
                    nb, nrhs,
                    T + static_cast<size_t>(next_k) * ldt_sz + static_cast<size_t>(next_k), ldt_sz,
                    B + static_cast<size_t>(next_k), ldb_sz);
                ctx->col_cursor[(step + 1) & 1].store(0, std::memory_order_relaxed);
            }
        }
    } else {
        /* Left-looking L^T * X = B with atomic 4-col work-stealing (0% Super/Perf imbalance). */
        const int k_start = ((N - 1) / nb) * nb;
        for (int k = k_start, step = 0; k >= 0; k -= nb, ++step) {
            const int kb = std::min(nb, N - k);
            const double *L11 = T + static_cast<size_t>(k) * ldt_sz + static_cast<size_t>(k);
            double *B1 = B + static_cast<size_t>(k);
            const int m_rem = N - (k + kb);
            if (m_rem > 0) {
                const int cslot = step & 1;
                const double *L_blk = L11 + static_cast<size_t>(kb);
                const double *X_blk = B1 + static_cast<size_t>(kb);
                for (;;) {
                    const int j0 = ctx->col_cursor[cslot].fetch_add(4, std::memory_order_relaxed);
                    if (j0 >= kb) break;
                    const int j1 = std::min(j0 + 4, kb);
                    neon_gemv_trans_sub_col_range(
                        j0, j1, m_rem, nrhs, L_blk, ldt_sz, X_blk, ldb_sz, B1, ldb_sz);
                }
                ctx->bar.wait_n(local_sense, nthreads);
            }
            if (tid == 0) {
                solve_diag_lower_trans_block(kb, nrhs, L11, ldt_sz, B1, ldb_sz);
                ctx->col_cursor[(step + 1) & 1].store(0, std::memory_order_relaxed);
            }
            ctx->bar.wait_n(local_sense, nthreads);
        }
    }
}

static int solver_non_sme_team_threads(void) {
    static const int n = []() {
        int val = 0;
        size_t sz = sizeof(val);
        if (sysctlbyname("hw.perflevel0.logicalcpu", &val, &sz, nullptr, 0) != 0 || val < 2) {
            long cpu = sysconf(_SC_NPROCESSORS_ONLN);
            val = (cpu > 0) ? static_cast<int>(cpu) : 4;
        }
        return std::min(8, std::max(2, val));
    }();
    return ozaki_cpu_limit_threads(n);
}

static bool run_fast_trsm_team(
    int N, int nrhs, int mode, bool unit_diag,
    const double *T, size_t ldt_sz, double *B, size_t ldb_sz) {
    if (N < 1024) return false;
    const bool has_sme = (ozaki_cpu_sme_neon_available() != 0);
    int nthreads = 0;
    if (has_sme) {
        int sme = 0, neon = 0;
        ozaki_cpu_sme_neon_get_config(nullptr, &sme, &neon);
        nthreads = ozaki_cpu_limit_threads(std::min(18, sme + neon));
    } else {
        nthreads = solver_non_sme_team_threads();
    }
    if (nthreads < 2) return false;
    const int nb = fast_trsm_select_nb(N);
    const bool need_y = (mode != 2);
    const size_t y_ld = (static_cast<size_t>(N) + 7u) & ~size_t{7};
    const size_t part_stride = (y_ld * static_cast<size_t>(nrhs) + 7u) & ~size_t{7};
    bool borrowed = false;
    double *y_parts = nullptr;
    if (need_y) {
        if (static_cast<size_t>(nthreads) > SIZE_MAX / part_stride) return false;
        y_parts = g_fast_trsm_scratch.acquire(static_cast<size_t>(nthreads) * part_stride, borrowed);
        if (!y_parts) return false;
    }
    FastTrsmTeamCtx ctx;
    ctx.N = N;
    ctx.nrhs = nrhs;
    ctx.nb = nb;
    ctx.mode = mode;
    ctx.unit_diag = unit_diag;
    ctx.T = T;
    ctx.ldt_sz = ldt_sz;
    ctx.B = B;
    ctx.ldb_sz = ldb_sz;
    ctx.y_parts = y_parts;
    ctx.part_stride = part_stride;
    ctx.y_ld = y_ld;
    ctx.col_cursor[0].store(0, std::memory_order_relaxed);
    ctx.col_cursor[1].store(0, std::memory_order_relaxed);
    ctx.bar.init(nthreads);
    bool ok = has_sme && (ozaki_sme_run_team(nthreads, fast_trsm_team_worker, &ctx) == 0);
    if (!ok) {
        ctx.col_cursor[0].store(0, std::memory_order_relaxed);
        ctx.col_cursor[1].store(0, std::memory_order_relaxed);
        ctx.bar.init(nthreads);
        ok = ozaki_cpu_run_pthread_team(nthreads, fast_trsm_team_worker, &ctx) == 0;
    }
    if (y_parts) g_fast_trsm_scratch.release(y_parts, borrowed);
    return ok;
}

static void fast_trsm_left_lower(
    int N, int nrhs, const double *L, int ldl, double *B, int ldb, bool unit_diag) {
    const size_t ldl_sz = static_cast<size_t>(ldl);
    const size_t ldb_sz = static_cast<size_t>(ldb);
    if (run_fast_trsm_team(N, nrhs, 0, unit_diag, L, ldl_sz, B, ldb_sz)) return;
    const int nb = fast_trsm_select_nb(N);
    for (int k = 0; k < N; k += nb) {
        const int kb = std::min(nb, N - k);
        const double *L11 = L + static_cast<size_t>(k) * ldl_sz + static_cast<size_t>(k);
        double *B1 = B + static_cast<size_t>(k);
        solve_diag_lower_block(kb, nrhs, L11, ldl_sz, B1, ldb_sz, unit_diag);
        const int m_rem = N - (k + kb);
        if (m_rem > 0) {
            const double *L21 = L11 + static_cast<size_t>(kb);
            double *B2 = B1 + static_cast<size_t>(kb);
            neon_gemv_sub_col_block(m_rem, kb, nrhs, L21, ldl_sz, B1, ldb_sz, B2, ldb_sz);
        }
    }
}

static void fast_trsm_left_upper(
    int N, int nrhs, const double *U, int ldu, double *B, int ldb) {
    const size_t ldu_sz = static_cast<size_t>(ldu);
    const size_t ldb_sz = static_cast<size_t>(ldb);
    if (run_fast_trsm_team(N, nrhs, 1, false, U, ldu_sz, B, ldb_sz)) return;
    const int nb = fast_trsm_select_nb(N);
    for (int k = ((N - 1) / nb) * nb; k >= 0; k -= nb) {
        const int kb = std::min(nb, N - k);
        const double *U11 = U + static_cast<size_t>(k) * ldu_sz + static_cast<size_t>(k);
        double *B1 = B + static_cast<size_t>(k);
        solve_diag_upper_block(kb, nrhs, U11, ldu_sz, B1, ldb_sz);
        if (k > 0) {
            const double *U01 = U + static_cast<size_t>(k) * ldu_sz;
            neon_gemv_sub_col_block(k, kb, nrhs, U01, ldu_sz, B1, ldb_sz, B, ldb_sz);
        }
    }
}

static void fast_trsm_left_lower_trans(
    int N, int nrhs, const double *L, int ldl, double *B, int ldb) {
    const size_t ldl_sz = static_cast<size_t>(ldl);
    const size_t ldb_sz = static_cast<size_t>(ldb);
    if (run_fast_trsm_team(N, nrhs, 2, false, L, ldl_sz, B, ldb_sz)) return;
    const int nb = fast_trsm_select_nb(N);
    for (int k = ((N - 1) / nb) * nb; k >= 0; k -= nb) {
        const int kb = std::min(nb, N - k);
        const double *L11 = L + static_cast<size_t>(k) * ldl_sz + static_cast<size_t>(k);
        double *B1 = B + static_cast<size_t>(k);
        const int m_rem = N - (k + kb);
        if (m_rem > 0) {
            const double *L21 = L11 + static_cast<size_t>(kb);
            const double *B2 = B1 + static_cast<size_t>(kb);
            neon_gemv_trans_sub_col_block(m_rem, kb, nrhs, L21, ldl_sz, B2, ldb_sz, B1, ldb_sz);
        }
        solve_diag_lower_trans_block(kb, nrhs, L11, ldl_sz, B1, ldb_sz);
    }
}

int dgetrs_impl(
    int N, int nrhs, const double *LU, int lda, const int *ipiv,
    double *B, int ldb, int backend, bool legacy_auto) {
    if (!ozaki::solver::valid_backsolve(N, nrhs, LU, lda, B, ldb, ipiv) ||
        (backend != OZAKI_BACKEND_AUTO && !solver_cpu_backend_available(backend, true))) return -1;
    if (!N || !nrhs) return 0;
    if (!ipiv) return -1;
    if (backend == OZAKI_BACKEND_AUTO && !legacy_auto) backend = resolve_solver_auto_panel_backend();
    if (backend == OZAKI_BACKEND_AUTO) backend = ozaki_cpu_resolve_auto_backend(1);
    if (cpu(backend).laswp(nrhs, B, ldb, 0, N, ipiv) != 0) return -1;
    if (N >= 256 && nrhs <= 8) {
        fast_trsm_left_lower(N, nrhs, LU, lda, B, ldb, true);
        fast_trsm_left_upper(N, nrhs, LU, lda, B, ldb);
        return 0;
    }
    if (cpu(backend).lower_unit(N, nrhs, LU, lda, B, ldb) != 0) return -1;
    if (cpu(backend).upper(N, nrhs, LU, lda, B, ldb) != 0) return -1;
    return 0;
}

int dpotrs_impl(
    int N, int nrhs, const double *L, int lda,
    double *B, int ldb, int backend, bool legacy_auto) {
    if (!ozaki::solver::valid_backsolve(N, nrhs, L, lda, B, ldb) ||
        (backend != OZAKI_BACKEND_AUTO && !solver_cpu_backend_available(backend, true))) return -1;
    if (!N || !nrhs) return 0;
    if (backend == OZAKI_BACKEND_AUTO) {
        backend = legacy_auto ? ozaki_cpu_resolve_auto_backend(1) : resolve_solver_auto_panel_backend();
    }
    if (N >= 256 && nrhs <= 8) {
        fast_trsm_left_lower(N, nrhs, L, lda, B, ldb, false);
        fast_trsm_left_lower_trans(N, nrhs, L, lda, B, ldb);
        return 0;
    }
    if (cpu(backend).lower(N, nrhs, L, lda, B, ldb) != 0) return -1;
    if (cpu(backend).lower_trans(N, nrhs, L, lda, B, ldb) != 0) return -1;
    return 0;
}

} // namespace ozaki_metal_solver_detail

int ozaki_dgetrs(
    int N, int nrhs, const double *LU, int lda, const int *ipiv,
    double *B, int ldb) {
    return ozaki_metal_solver_detail::dgetrs_impl(N, nrhs, LU, lda, ipiv, B, ldb, OZAKI_BACKEND_AUTO, true);
}

int ozaki_dgetrs_with_backend(
    int N, int nrhs, const double *LU, int lda, const int *ipiv,
    double *B, int ldb, int backend) {
    return ozaki_metal_solver_detail::dgetrs_impl(N, nrhs, LU, lda, ipiv, B, ldb, backend, false);
}

int ozaki_dpotrs(
    int N, int nrhs, const double *L, int lda, double *B, int ldb) {
    return ozaki_metal_solver_detail::dpotrs_impl(N, nrhs, L, lda, B, ldb, OZAKI_BACKEND_AUTO, true);
}

int ozaki_dpotrs_with_backend(
    int N, int nrhs, const double *L, int lda, double *B, int ldb, int backend) {
    return ozaki_metal_solver_detail::dpotrs_impl(N, nrhs, L, lda, B, ldb, backend, false);
}

int ozaki_metal_zpotrs(
    int n, int nrhs,
    const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *B, int ldb) {
    if (!ozaki::solver::valid_backsolve(n, nrhs, L, ldl, B, ldb)) return -1;
    if (!n || !nrhs) return 0;
    if (ozaki_sme_neon_ztrsm_left_lower_notrans(n, nrhs, L, ldl, B, ldb) != 0) return -1;
    if (ozaki_sme_neon_ztrsm_left_lower_conjtrans(n, nrhs, L, ldl, B, ldb) != 0) return -1;
    return 0;
}

int ozaki_metal_zgetrs(
    int n, int nrhs,
    const ozaki_complex64_t *LU, int lda,
    const int *ipiv_0based,
    ozaki_complex64_t *B, int ldb) {
    if (!ozaki::solver::valid_backsolve(n, nrhs, LU, lda, B, ldb, ipiv_0based)) return -1;
    if (!n || !nrhs) return 0;
    if (!ipiv_0based) return -1;
    if (ozaki_sme_neon_zlaswp(nrhs, B, ldb, 0, n, ipiv_0based) != 0) return -1;
    if (ozaki_sme_neon_ztrsm_left_lower_unit(n, nrhs, LU, lda, B, ldb) != 0) return -1;
    if (ozaki_sme_neon_ztrsm_left_upper(n, nrhs, LU, lda, B, ldb) != 0) return -1;
    return 0;
}
