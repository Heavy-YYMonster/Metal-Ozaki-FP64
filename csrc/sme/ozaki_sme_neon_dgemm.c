#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif

#include "ozaki_cpu_blas.h"
#include "ozaki_sme_internal.h"
#include "../ozaki_cpu_threads.h"
#include "ozaki_sme_util.h"
#include "ozaki_sme_pool.h"

#if OZAKI_SME_HAVE_GCD_NEON
#pragma STDC FP_CONTRACT OFF

static inline uint64_t read_cntvct_el0(void)
{
    uint64_t ticks = 0;
    __asm__ volatile("isb\n\tmrs %0, CNTVCT_EL0" : "=r"(ticks) :: "memory");
    return ticks;
}

static inline uint64_t read_cntfrq_el0(void)
{
    uint64_t freq = 0;
    __asm__ volatile("mrs %0, CNTFRQ_EL0" : "=r"(freq));
    return freq;
}

/* Physical rows are columns in row-major storage. The inactive product
 * case deliberately validates only C, so A and B may be null. */
static bool valid_gemm(int order, int ta, int tb, int m, int n, int k,
                       const void *a, int lda, const void *b, int ldb,
                       void *c, int ldc, size_t elem, bool active, ozaki_sme_exec_mode_t mode)
{
    if ((order != OZAKI_CPU_ROW_MAJOR && order != OZAKI_CPU_COL_MAJOR) ||
        (ta != OZAKI_CPU_NO_TRANS && ta != OZAKI_CPU_TRANS) ||
        (tb != OZAKI_CPU_NO_TRANS && tb != OZAKI_CPU_TRANS) ||
        (mode != OZAKI_SME_EXEC_DEFAULT && mode != OZAKI_SME_EXEC_SME3 && mode != OZAKI_SME_EXEC_NEON) ||
        m < 0 || n < 0 || k < 0) return false;
    if (!m || !n) return true;

    const bool row = order == OZAKI_CPU_ROW_MAJOR;
    const bool ar = row == (ta == OZAKI_CPU_NO_TRANS);
    const bool br = row == (tb == OZAKI_CPU_NO_TRANS);
    const int rc = row ? n : m, cc = row ? m : n;
    size_t span;
    if ((uintptr_t)c % elem || !sme_span(c, rc, cc, ldc, elem, &span)) return false;
    if (!active) return true;
    return !((uintptr_t)a % elem || (uintptr_t)b % elem) &&
        sme_disjoint(c, rc, cc, ldc, a, ar ? k : m, ar ? m : k, lda, elem) &&
        sme_disjoint(c, rc, cc, ldc, b, br ? n : k, br ? k : n, ldb, elem);
}

static int scale_c_f32(int order, int m, int n, float beta, float *c, int ldc)
{
    if (m == 0 || n == 0 || beta == 1.0f) return 0;
    const bool row_major = (order == OZAKI_CPU_ROW_MAJOR);
    const size_t outer = (size_t)(row_major ? m : n);
    const size_t inner = (size_t)(row_major ? n : m);
    const size_t ld = (size_t)ldc;
    if (beta == 0.0f) {
        for (size_t i = 0; i < outer; ++i) {
            memset(c + i * ld, 0, inner * sizeof(float));
        }
        return 0;
    }
    const float32x4_t vb = vdupq_n_f32(beta);
    for (size_t i = 0; i < outer; ++i) {
        float *line = c + i * ld;
        size_t j = 0;
        for (; j + 7u < inner; j += 8u) {
            vst1q_f32(line + j,      vmulq_f32(vb, vld1q_f32(line + j)));
            vst1q_f32(line + j + 4u, vmulq_f32(vb, vld1q_f32(line + j + 4u)));
        }
        for (; j + 3u < inner; j += 4u) {
            vst1q_f32(line + j, vmulq_f32(vb, vld1q_f32(line + j)));
        }
        for (; j < inner; ++j) {
            line[j] = beta * line[j];
        }
    }
    return 0;
}

static strides_t matrix_strides(bool row_major, int ld)
{
    const strides_t strides = {
        .row = row_major ? (size_t)ld : 1,
        .col = row_major ? 1 : (size_t)ld,
    };
    return strides;
}

/*
 * Pack one cache panel in k-major micro-panels with strip K stride strip_k.
 * Preserves conflict-free 16x16 stack-tile transpose for large power-of-2
 * strides (e.g. lda = 4096/8192/16384 in LU/Cholesky panels & TRSM).
 */
static inline void pack_panel_strided(const double *src, size_t vec_stride, size_t k_stride,
                                      size_t vectors, size_t kc, size_t width,
                                      size_t strip_k, double *packed)
{
    for (size_t start = 0; start < vectors; start += width) {
        const size_t live = smaller(width, vectors - start);
        const double *block = src + start * vec_stride;
        double *out = packed + start * strip_k;
        if (vec_stride == 1) {
            if (width == 16 && live == 16) {
                for (size_t p = 0; p < kc; ++p) {
                    const double *s = block + p * k_stride;
                    double *d = out + p * 16;
                    const float64x2_t v0 = vld1q_f64(s + 0);
                    const float64x2_t v1 = vld1q_f64(s + 2);
                    const float64x2_t v2 = vld1q_f64(s + 4);
                    const float64x2_t v3 = vld1q_f64(s + 6);
                    const float64x2_t v4 = vld1q_f64(s + 8);
                    const float64x2_t v5 = vld1q_f64(s + 10);
                    const float64x2_t v6 = vld1q_f64(s + 12);
                    const float64x2_t v7 = vld1q_f64(s + 14);
                    vst1q_f64(d + 0, v0);
                    vst1q_f64(d + 2, v1);
                    vst1q_f64(d + 4, v2);
                    vst1q_f64(d + 6, v3);
                    vst1q_f64(d + 8, v4);
                    vst1q_f64(d + 10, v5);
                    vst1q_f64(d + 12, v6);
                    vst1q_f64(d + 14, v7);
                }
            } else {
                for (size_t p = 0; p < kc; ++p) {
                    const double *slice = block + p * k_stride;
                    for (size_t v = 0; v + 1 < live; v += 2) {
                        vst1q_f64(out + p * width + v, vld1q_f64(slice + v));
                    }
                    if (live % 2 != 0) out[p * width + live - 1] = slice[live - 1];
                }
            }
        } else {
            size_t p = 0;
            if (live <= 16 && vec_stride >= 512) {
                double tile[16][16];
                for (; p + 15 < kc; p += 16) {
                    for (size_t v = 0; v < live; ++v) {
                        const double *src_v = block + v * vec_stride + p;
                        double *dst_v = tile[v];
                        vst1q_f64(dst_v + 0,  vld1q_f64(src_v + 0));
                        vst1q_f64(dst_v + 2,  vld1q_f64(src_v + 2));
                        vst1q_f64(dst_v + 4,  vld1q_f64(src_v + 4));
                        vst1q_f64(dst_v + 6,  vld1q_f64(src_v + 6));
                        vst1q_f64(dst_v + 8,  vld1q_f64(src_v + 8));
                        vst1q_f64(dst_v + 10, vld1q_f64(src_v + 10));
                        vst1q_f64(dst_v + 12, vld1q_f64(src_v + 12));
                        vst1q_f64(dst_v + 14, vld1q_f64(src_v + 14));
                    }
                    for (size_t pk = 0; pk < 16; pk += 2) {
                        double *o0 = out + (p + pk) * width;
                        double *o1 = o0 + width;
                        for (size_t v = 0; v + 1 < live; v += 2) {
                            const float64x2_t a = vld1q_f64(&tile[v][pk]);
                            const float64x2_t b = vld1q_f64(&tile[v + 1][pk]);
                            vst1q_f64(o0 + v, vtrn1q_f64(a, b));
                            vst1q_f64(o1 + v, vtrn2q_f64(a, b));
                        }
                        if (live % 2 != 0) {
                            o0[live - 1] = tile[live - 1][pk];
                            o1[live - 1] = tile[live - 1][pk + 1];
                        }
                    }
                }
            }
            for (; p + 1 < kc; p += 2) {
                for (size_t v = 0; v + 1 < live; v += 2) {
                    const float64x2_t a = vld1q_f64(block + v * vec_stride + p);
                    const float64x2_t b = vld1q_f64(block + (v + 1) * vec_stride + p);
                    vst1q_f64(out + p * width + v, vtrn1q_f64(a, b));
                    vst1q_f64(out + (p + 1) * width + v, vtrn2q_f64(a, b));
                }
                if (live % 2 != 0) {
                    const double *tail = block + (live - 1) * vec_stride + p;
                    out[p * width + live - 1] = tail[0];
                    out[(p + 1) * width + live - 1] = tail[1];
                }
            }
            if (p < kc) {
                for (size_t v = 0; v < live; ++v) {
                    out[p * width + v] = block[v * vec_stride + p];
                }
            }
        }
    }
}

static void scalar_edge(size_t mr, size_t nr, size_t kc, const double *a, size_t a_step,
                        const double *b, size_t b_step, double *acc, bool continuation)
{
    for (size_t i = 0; i < mr; ++i) {
        double *row = acc + i * TILE_N;
        for (size_t j = 0; j < nr; ++j) {
            double value = continuation ? row[j] : 0.0;
            for (size_t p = 0; p < kc; ++p) {
                value = fma(a[p * a_step + i], b[p * b_step + j], value);
            }
            row[j] = value;
        }
    }
}

/* Dispatch hand-tuned AArch64 NEON .S microkernels (5+5+6 across each 16-row
 * SME strip to center on the k_acc=20 plateau and avoid 4x8 on full tiles). */
static void update_microtile(size_t mr, size_t nr, size_t kc,
                             const double *a, size_t a_step, const double *b, size_t b_step,
                             double *acc, bool continuation)
{
    size_t i = 0;
    while (i < mr) {
        const size_t rows_left = mr - i;
        size_t live_m;
        if (rows_left == 6 || rows_left == 12) {
            live_m = 6;
        } else if (rows_left == 5 || rows_left == 7 || rows_left == 9 ||
                   rows_left == 10 || rows_left == 11 || rows_left >= 13) {
            live_m = 5;
        } else if (rows_left >= NEON_MR) {
            live_m = NEON_MR;
        } else {
            live_m = rows_left;
        }
        for (size_t j = 0; j < nr; j += NEON_NR) {
            const size_t live_n = smaller(NEON_NR, nr - j);
            double *micro = acc + i * TILE_N + j;
            if (live_m == 5 && live_n == NEON_NR && a_step == SME_MR && b_step == SME_NR) {
                ozaki_neon_f64_5x8(kc, a + i, b + j, micro, TILE_N, continuation);
            } else if (live_m == 6 && live_n == NEON_NR && a_step == SME_MR && b_step == SME_NR) {
                ozaki_neon_f64_6x8(kc, a + i, b + j, micro, TILE_N, continuation);
            } else if (live_m == NEON_MR && live_n == NEON_NR &&
                       a_step == SME_MR && b_step == SME_NR) {
                ozaki_neon_f64_4x8(kc, a + i, b + j, micro, TILE_N, continuation);
            } else {
                scalar_edge(live_m, live_n, kc, a + i, a_step, b + j, b_step, micro, continuation);
            }
        }
        i += live_m;
    }
}

static inline void store_line(double *dst, const double *acc, size_t acc_step,
                              size_t count, double alpha, double beta)
{
    if (beta == 0.0) {
        for (size_t i = 0; i < count; ++i) dst[i] = alpha * acc[i * acc_step];
    } else if (beta == 1.0) {
        for (size_t i = 0; i < count; ++i) dst[i] = alpha * acc[i * acc_step] + dst[i];
    } else {
        for (size_t i = 0; i < count; ++i) dst[i] = alpha * acc[i * acc_step] + beta * dst[i];
    }
}

static void store_colmajor_tile(double *dst, size_t ld, const double *acc,
                                size_t rows, size_t cols, double alpha, double beta)
{
    const float64x2_t av = vdupq_n_f64(alpha);
    const float64x2_t bv = vdupq_n_f64(beta);
    size_t col = 0;
    for (; col + 1 < cols; col += 2) {
        double *left = dst + col * ld;
        double *right = left + ld;
        size_t row = 0;
        for (; row + 1 < rows; row += 2) {
            const double *top = acc + row * TILE_N + col;
            const float64x2_t a = vld1q_f64(top);
            const float64x2_t b = vld1q_f64(top + TILE_N);
            float64x2_t x = vmulq_f64(av, vtrn1q_f64(a, b));
            float64x2_t y = vmulq_f64(av, vtrn2q_f64(a, b));
            if (beta != 0.0) {
                float64x2_t old_x = vld1q_f64(left + row);
                float64x2_t old_y = vld1q_f64(right + row);
                if (beta != 1.0) {
                    old_x = vmulq_f64(bv, old_x);
                    old_y = vmulq_f64(bv, old_y);
                }
                x = vaddq_f64(x, old_x);
                y = vaddq_f64(y, old_y);
            }
            vst1q_f64(left + row, x);
            vst1q_f64(right + row, y);
        }
        if (row < rows) {
            const double *tail = acc + row * TILE_N + col;
            store_line(left + row, tail, TILE_N, 1, alpha, beta);
            store_line(right + row, tail + 1, TILE_N, 1, alpha, beta);
        }
    }
    if (col < cols) store_line(dst + col * ld, acc + col, TILE_N, rows, alpha, beta);
}

static void store_rowmajor_tile(double *dst, size_t ld, const double *acc,
                                size_t rows, size_t cols, double alpha, double beta)
{
    const float64x2_t av = vdupq_n_f64(alpha);
    const float64x2_t bv = vdupq_n_f64(beta);
    for (size_t row = 0; row < rows; ++row) {
        double *out = dst + row * ld;
        const double *in = acc + row * TILE_N;
        size_t col = 0;
        if (beta == 0.0) {
            for (; col + 1 < cols; col += 2) {
                vst1q_f64(out + col, vmulq_f64(av, vld1q_f64(in + col)));
            }
        } else if (beta == 1.0) {
            for (; col + 1 < cols; col += 2) {
                const float64x2_t x = vmulq_f64(av, vld1q_f64(in + col));
                vst1q_f64(out + col, vaddq_f64(x, vld1q_f64(out + col)));
            }
        } else {
            for (; col + 1 < cols; col += 2) {
                const float64x2_t x = vmulq_f64(av, vld1q_f64(in + col));
                const float64x2_t old = vmulq_f64(bv, vld1q_f64(out + col));
                vst1q_f64(out + col, vaddq_f64(x, old));
            }
        }
        if (col < cols) store_line(out + col, in + col, 1, cols - col, alpha, beta);
    }
}

static void pack_b_panel_strided(const gemm_job_t *job, size_t j0, size_t k0, size_t kc,
                                 size_t strip_k, double *dst)
{
    const dgemm_matrix_t *mat = &job->d;
    const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
    const double *b = mat->b + k0 * job->b.row + j0 * job->b.col;
    pack_panel_strided(b, job->b.col, job->b.row, cols, kc, SME_NR, strip_k, dst);
}

static void pack_b_panel(const gemm_job_t *job, size_t j0, size_t k0, size_t kc, double *dst)
{
    pack_b_panel_strided(job, j0, k0, kc, kc, dst);
}

static size_t packed_offset(size_t tile, size_t k0, size_t k, size_t width)
{
    return (tile * k + k0) * width;
}

static void pack_a_panel_strided(const gemm_job_t *job, size_t i0, size_t k0, size_t kc,
                                 size_t strip_k, double *dst)
{
    const dgemm_matrix_t *mat = &job->d;
    const size_t rows = smaller(TILE_M, (size_t)mat->m - i0);
    const double *a = mat->a + i0 * job->a.row + k0 * job->a.col;
    pack_panel_strided(a, job->a.row, job->a.col, rows, kc, SME_MR, strip_k, dst);
}

static void pack_a_panel(const gemm_job_t *job, size_t i0, size_t k0, size_t kc, double *dst)
{
    pack_a_panel_strided(job, i0, k0, kc, kc, dst);
}

static void compute_tile(gemm_worker_t *worker, const gemm_job_t *job, size_t tile, bool use_sme)
{
    const dgemm_matrix_t *mat = &job->d;
    const bool row_major = mat->order == OZAKI_CPU_ROW_MAJOR;
    const size_t tile_col = tile / job->tile_rows;
    const size_t tile_row = tile % job->tile_rows;
    const size_t b_idx = job->b_slot_count ? (tile_col % job->b_slot_count) : tile_col;
    const size_t i0 = (job->row_slab_start + tile_row) * TILE_M;
    const size_t j0 = (job->slab_start + tile_col) * TILE_N;
    const size_t rows = smaller(TILE_M, (size_t)mat->m - i0);
    const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
    size_t full_sme_rows = 0, full_sme_cols = 0;
    if (use_sme) {
        full_sme_rows = rows / SME_MR;
        full_sme_cols = cols / SME_NR;
    }
    tile_scratch_t *scratch = worker->scratch;

    const size_t k = (size_t)mat->k;
    const size_t k_block = job->k_block;
    for (size_t k0 = 0; k0 < k; k0 += k_block) {
        const size_t kc = smaller(k_block, k - k0);
        const double *a = scratch->a;
        if (job->shared_a) {
            a = (double *)job->shared_a + packed_offset(tile_row, k0, k, TILE_M);
        } else {
            pack_a_panel(job, i0, k0, kc, scratch->a);
        }

        const double *b = scratch->b;
        if (job->shared_b) {
            b = (double *)job->shared_b + packed_offset(b_idx, k0, k, TILE_N);
        } else {
            pack_b_panel(job, j0, k0, kc, scratch->b);
        }

        if (k <= k_block && rows % SME_MR == 0 && cols % SME_NR == 0 &&
            full_sme_rows != 0 && full_sme_cols != 0) {
            const int beta_mode = mat->beta == 0.0 ? 0 : mat->beta == 1.0 ? 1 : 2;
            if (row_major) {
                double *c = mat->c + i0 * (size_t)mat->ldc + j0;
                ozaki_sme_f64_rowmajor(kc, a, b, c, full_sme_rows, full_sme_cols,
                                       (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
            } else {
                double *c = mat->c + j0 * (size_t)mat->ldc + i0;
                ozaki_sme_f64_colmajor(kc, a, b, c, full_sme_rows, full_sme_cols,
                                       (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
            }
            return;
        }

        if (full_sme_rows != 0 && full_sme_cols != 0) {
            ozaki_sme_f64_macro(kc, a, b, scratch->acc,
                                full_sme_rows, full_sme_cols, TILE_N, k0 != 0);
        }
        if (full_sme_rows * SME_MR < rows || full_sme_cols * SME_NR < cols) {
            for (size_t kk = 0; kk < kc; kk += NEON_KC) {
                const size_t k_sub = smaller(NEON_KC, kc - kk);
                const bool cont = (k0 != 0) || (kk != 0);
                for (size_t i = 0; i < rows; i += SME_MR) {
                    const size_t first_col = i < full_sme_rows * SME_MR ? full_sme_cols * SME_NR : 0;
                    const double *ai = a + i * kc + kk * SME_MR;
                    const size_t live_m = smaller(SME_MR, rows - i);
                    for (size_t j = first_col; j < cols; j += SME_NR) {
                        update_microtile(live_m, smaller(SME_NR, cols - j), k_sub,
                                         ai, SME_MR, b + j * kc + kk * SME_NR, SME_NR,
                                         scratch->acc + i * TILE_N + j, cont);
                    }
                }
            }
        }
    }

    if (row_major) {
        double *row = mat->c + i0 * (size_t)mat->ldc + j0;
        store_rowmajor_tile(row, (size_t)mat->ldc, scratch->acc,
                            rows, cols, mat->alpha, mat->beta);
    } else {
        double *col = mat->c + j0 * (size_t)mat->ldc + i0;
        store_colmajor_tile(col, (size_t)mat->ldc, scratch->acc,
                            rows, cols, mat->alpha, mat->beta);
    }
}

/* Tall-skinny row-outer L1D-A fast path: pack each 32 x kc strip of A ONCE into
 * L1D-hot scratch->a, then sweep across all tile_cols (<= ROW_OUTER_MAX_TC)
 * multiplying against L2-resident shared_b. Eliminates shared_a DRAM writes and
 * repeated tile_cols x shared_a DRAM reloads on tall LU panel & hybrid trailing GEMMs. */
static void compute_row_strip(gemm_worker_t *worker, const gemm_job_t *job,
                              size_t tile_row, bool use_sme)
{
    const dgemm_matrix_t *mat = &job->d;
    const bool row_major = mat->order == OZAKI_CPU_ROW_MAJOR;
    const size_t i0 = (job->row_slab_start + tile_row) * TILE_M;
    const size_t rows = smaller(TILE_M, (size_t)mat->m - i0);
    const size_t tile_cols = job->slab_cols;
    const size_t k = (size_t)mat->k;
    const size_t full_sme_rows = use_sme ? (rows / SME_MR) : 0;
    tile_scratch_t *scratch = worker->scratch;

    if (k <= PANEL_K) {
        pack_a_panel(job, i0, 0, k, scratch->a);
        const double *a = scratch->a;
        const int beta_mode = mat->beta == 0.0 ? 0 : mat->beta == 1.0 ? 1 : 2;
        for (size_t tc = 0; tc < tile_cols; ++tc) {
            const size_t j0 = (job->slab_start + tc) * TILE_N;
            const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
            const size_t full_sme_cols = use_sme ? (cols / SME_NR) : 0;
            const double *b = (double *)job->shared_b + packed_offset(tc, 0, k, TILE_N);
            if (rows % SME_MR == 0 && cols % SME_NR == 0 &&
                full_sme_rows != 0 && full_sme_cols != 0) {
                if (row_major) {
                    double *c = mat->c + i0 * (size_t)mat->ldc + j0;
                    ozaki_sme_f64_rowmajor(k, a, b, c, full_sme_rows, full_sme_cols,
                                           (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
                } else {
                    double *c = mat->c + j0 * (size_t)mat->ldc + i0;
                    ozaki_sme_f64_colmajor(k, a, b, c, full_sme_rows, full_sme_cols,
                                           (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
                }
                continue;
            }
            if (full_sme_rows != 0 && full_sme_cols != 0) {
                ozaki_sme_f64_macro(k, a, b, scratch->acc,
                                    full_sme_rows, full_sme_cols, TILE_N, 0);
            }
            if (full_sme_rows * SME_MR < rows || full_sme_cols * SME_NR < cols) {
                for (size_t kk = 0; kk < k; kk += NEON_KC) {
                    const size_t k_sub = smaller(NEON_KC, k - kk);
                    const bool cont = (kk != 0);
                    for (size_t i = 0; i < rows; i += SME_MR) {
                        const size_t first_col =
                            i < full_sme_rows * SME_MR ? full_sme_cols * SME_NR : 0;
                        const double *ai = a + i * k + kk * SME_MR;
                        const size_t live_m = smaller(SME_MR, rows - i);
                        for (size_t j = first_col; j < cols; j += SME_NR) {
                            update_microtile(live_m, smaller(SME_NR, cols - j), k_sub,
                                             ai, SME_MR, b + j * k + kk * SME_NR, SME_NR,
                                             scratch->acc + i * TILE_N + j, cont);
                        }
                    }
                }
            }
            if (row_major) {
                double *row = mat->c + i0 * (size_t)mat->ldc + j0;
                store_rowmajor_tile(row, (size_t)mat->ldc, scratch->acc,
                                    rows, cols, mat->alpha, mat->beta);
            } else {
                double *col = mat->c + j0 * (size_t)mat->ldc + i0;
                store_colmajor_tile(col, (size_t)mat->ldc, scratch->acc,
                                    rows, cols, mat->alpha, mat->beta);
            }
        }
        return;
    }

    /* Multi-panel K (k > PANEL_K): reuse unused scratch->b (512 KB) to hold up to
     * ROW_OUTER_MAX_TC (<= 8 -> 256 KB) independent 32 x 128 accumulators across K panels. */
    double *acc_base = scratch->b;
    for (size_t k0 = 0; k0 < k; k0 += PANEL_K) {
        const size_t kc = smaller(PANEL_K, k - k0);
        pack_a_panel(job, i0, k0, kc, scratch->a);
        const double *a = scratch->a;
        for (size_t tc = 0; tc < tile_cols; ++tc) {
            const size_t j0 = (job->slab_start + tc) * TILE_N;
            const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
            const size_t full_sme_cols = use_sme ? (cols / SME_NR) : 0;
            const double *b = (double *)job->shared_b + packed_offset(tc, k0, k, TILE_N);
            double *acc = acc_base + tc * (TILE_M * TILE_N);
            if (full_sme_rows != 0 && full_sme_cols != 0) {
                ozaki_sme_f64_macro(kc, a, b, acc,
                                    full_sme_rows, full_sme_cols, TILE_N, k0 != 0);
            }
            if (full_sme_rows * SME_MR < rows || full_sme_cols * SME_NR < cols) {
                for (size_t kk = 0; kk < kc; kk += NEON_KC) {
                    const size_t k_sub = smaller(NEON_KC, kc - kk);
                    const bool cont = (k0 != 0) || (kk != 0);
                    for (size_t i = 0; i < rows; i += SME_MR) {
                        const size_t first_col =
                            i < full_sme_rows * SME_MR ? full_sme_cols * SME_NR : 0;
                        const double *ai = a + i * kc + kk * SME_MR;
                        const size_t live_m = smaller(SME_MR, rows - i);
                        for (size_t j = first_col; j < cols; j += SME_NR) {
                            update_microtile(live_m, smaller(SME_NR, cols - j), k_sub,
                                             ai, SME_MR, b + j * kc + kk * SME_NR, SME_NR,
                                             acc + i * TILE_N + j, cont);
                        }
                    }
                }
            }
        }
    }
    for (size_t tc = 0; tc < tile_cols; ++tc) {
        const size_t j0 = (job->slab_start + tc) * TILE_N;
        const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
        const double *acc = acc_base + tc * (TILE_M * TILE_N);
        if (row_major) {
            double *row = mat->c + i0 * (size_t)mat->ldc + j0;
            store_rowmajor_tile(row, (size_t)mat->ldc, acc,
                                rows, cols, mat->alpha, mat->beta);
        } else {
            double *col = mat->c + j0 * (size_t)mat->ldc + i0;
            store_colmajor_tile(col, (size_t)mat->ldc, acc,
                                rows, cols, mat->alpha, mat->beta);
        }
    }
}

/* Wide-short col-outer L1D-B fast path: pack tiny L2-resident shared_a once,
 * then each worker packs one 128 x k strip of B into L1D/L2-hot scratch->b
 * and sweeps all tile_rows (<= COL_OUTER_MAX_TR) without allocating or writing
 * shared_b to DRAM/SLC (targets U12 TRSM sub-GEMMs). */
static void compute_col_strip(gemm_worker_t *worker, const gemm_job_t *job,
                              size_t tile_col, bool use_sme)
{
    const dgemm_matrix_t *mat = &job->d;
    const bool row_major = mat->order == OZAKI_CPU_ROW_MAJOR;
    const size_t j0 = (job->slab_start + tile_col) * TILE_N;
    const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
    const size_t tile_rows = job->tile_rows;
    const size_t k = (size_t)mat->k;
    const size_t full_sme_cols = use_sme ? (cols / SME_NR) : 0;
    tile_scratch_t *scratch = worker->scratch;

    pack_b_panel(job, j0, 0, k, scratch->b);
    const double *b = scratch->b;
    const int beta_mode = mat->beta == 0.0 ? 0 : mat->beta == 1.0 ? 1 : 2;
    for (size_t tr = 0; tr < tile_rows; ++tr) {
        const size_t i0 = (job->row_slab_start + tr) * TILE_M;
        const size_t rows = smaller(TILE_M, (size_t)mat->m - i0);
        const size_t full_sme_rows = use_sme ? (rows / SME_MR) : 0;
        const double *a = (double *)job->shared_a + packed_offset(tr, 0, k, TILE_M);
        if (rows % SME_MR == 0 && cols % SME_NR == 0 &&
            full_sme_rows != 0 && full_sme_cols != 0) {
            if (row_major) {
                double *c = mat->c + i0 * (size_t)mat->ldc + j0;
                ozaki_sme_f64_rowmajor(k, a, b, c, full_sme_rows, full_sme_cols,
                                       (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
            } else {
                double *c = mat->c + j0 * (size_t)mat->ldc + i0;
                ozaki_sme_f64_colmajor(k, a, b, c, full_sme_rows, full_sme_cols,
                                       (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
            }
            continue;
        }
        if (full_sme_rows != 0 && full_sme_cols != 0) {
            ozaki_sme_f64_macro(k, a, b, scratch->acc,
                                full_sme_rows, full_sme_cols, TILE_N, 0);
        }
        if (full_sme_rows * SME_MR < rows || full_sme_cols * SME_NR < cols) {
            for (size_t kk = 0; kk < k; kk += NEON_KC) {
                const size_t k_sub = smaller(NEON_KC, k - kk);
                const bool cont = (kk != 0);
                for (size_t i = 0; i < rows; i += SME_MR) {
                    const size_t first_col =
                        i < full_sme_rows * SME_MR ? full_sme_cols * SME_NR : 0;
                    const double *ai = a + i * k + kk * SME_MR;
                    const size_t live_m = smaller(SME_MR, rows - i);
                    for (size_t j = first_col; j < cols; j += SME_NR) {
                        update_microtile(live_m, smaller(SME_NR, cols - j), k_sub,
                                         ai, SME_MR, b + j * k + kk * SME_NR, SME_NR,
                                         scratch->acc + i * TILE_N + j, cont);
                    }
                }
            }
        }
        if (row_major) {
            double *row = mat->c + i0 * (size_t)mat->ldc + j0;
            store_rowmajor_tile(row, (size_t)mat->ldc, scratch->acc,
                                rows, cols, mat->alpha, mat->beta);
        } else {
            double *col = mat->c + j0 * (size_t)mat->ldc + i0;
            store_colmajor_tile(col, (size_t)mat->ldc, scratch->acc,
                                rows, cols, mat->alpha, mat->beta);
        }
    }
}

/* ============================================================================
 * Native IEEE-754 FP32 SME + .S NEON SGEMM Engine
 * ============================================================================ */

static inline void transpose4x4_store_f32(const float *r0, const float *r1,
                                          const float *r2, const float *r3,
                                          float *o0, float *o1, float *o2, float *o3)
{
    const float32x4_t a0 = vld1q_f32(r0);
    const float32x4_t a1 = vld1q_f32(r1);
    const float32x4_t a2 = vld1q_f32(r2);
    const float32x4_t a3 = vld1q_f32(r3);
    const float32x4x2_t t01 = vtrnq_f32(a0, a1);
    const float32x4x2_t t23 = vtrnq_f32(a2, a3);
    const float64x2_t p0 = vreinterpretq_f64_f32(t01.val[0]);
    const float64x2_t p1 = vreinterpretq_f64_f32(t01.val[1]);
    const float64x2_t p2 = vreinterpretq_f64_f32(t23.val[0]);
    const float64x2_t p3 = vreinterpretq_f64_f32(t23.val[1]);
    vst1q_f32(o0, vreinterpretq_f32_f64(vtrn1q_f64(p0, p2)));
    vst1q_f32(o1, vreinterpretq_f32_f64(vtrn1q_f64(p1, p3)));
    vst1q_f32(o2, vreinterpretq_f32_f64(vtrn2q_f64(p0, p2)));
    vst1q_f32(o3, vreinterpretq_f32_f64(vtrn2q_f64(p1, p3)));
}

static inline void pack_panel_strided_f32(const float *src, size_t vec_stride, size_t k_stride,
                                          size_t vectors, size_t kc, size_t width,
                                          size_t strip_k, float *packed)
{
    for (size_t start = 0; start < vectors; start += width) {
        const size_t live = smaller(width, vectors - start);
        const float *block = src + start * vec_stride;
        float *out = packed + start * strip_k;
        if (vec_stride == 1) {
            if (width == 32 && live == 32) {
                for (size_t p = 0; p < kc; ++p) {
                    const float *s = block + p * k_stride;
                    float *d = out + p * 32;
                    const float32x4_t v0 = vld1q_f32(s + 0);
                    const float32x4_t v1 = vld1q_f32(s + 4);
                    const float32x4_t v2 = vld1q_f32(s + 8);
                    const float32x4_t v3 = vld1q_f32(s + 12);
                    const float32x4_t v4 = vld1q_f32(s + 16);
                    const float32x4_t v5 = vld1q_f32(s + 20);
                    const float32x4_t v6 = vld1q_f32(s + 24);
                    const float32x4_t v7 = vld1q_f32(s + 28);
                    vst1q_f32(d + 0,  v0);
                    vst1q_f32(d + 4,  v1);
                    vst1q_f32(d + 8,  v2);
                    vst1q_f32(d + 12, v3);
                    vst1q_f32(d + 16, v4);
                    vst1q_f32(d + 20, v5);
                    vst1q_f32(d + 24, v6);
                    vst1q_f32(d + 28, v7);
                }
            } else {
                for (size_t p = 0; p < kc; ++p) {
                    const float *slice = block + p * k_stride;
                    float *dst = out + p * width;
                    size_t v = 0;
                    for (; v + 3 < live; v += 4) {
                        vst1q_f32(dst + v, vld1q_f32(slice + v));
                    }
                    for (; v < live; ++v) dst[v] = slice[v];
                }
            }
        } else {
            size_t p = 0;
            if (live <= 32 && vec_stride >= 512) {
                float tile[32][16];
                for (; p + 15 < kc; p += 16) {
                    for (size_t v = 0; v < live; ++v) {
                        const float *src_v = block + v * vec_stride + p;
                        float *dst_v = tile[v];
                        vst1q_f32(dst_v + 0,  vld1q_f32(src_v + 0));
                        vst1q_f32(dst_v + 4,  vld1q_f32(src_v + 4));
                        vst1q_f32(dst_v + 8,  vld1q_f32(src_v + 8));
                        vst1q_f32(dst_v + 12, vld1q_f32(src_v + 12));
                    }
                    for (size_t pk = 0; pk < 16; pk += 4) {
                        float *o0 = out + (p + pk + 0) * width;
                        float *o1 = out + (p + pk + 1) * width;
                        float *o2 = out + (p + pk + 2) * width;
                        float *o3 = out + (p + pk + 3) * width;
                        size_t v = 0;
                        for (; v + 3 < live; v += 4) {
                            transpose4x4_store_f32(
                                &tile[v + 0][pk], &tile[v + 1][pk],
                                &tile[v + 2][pk], &tile[v + 3][pk],
                                o0 + v, o1 + v, o2 + v, o3 + v);
                        }
                        for (; v < live; ++v) {
                            o0[v] = tile[v][pk + 0];
                            o1[v] = tile[v][pk + 1];
                            o2[v] = tile[v][pk + 2];
                            o3[v] = tile[v][pk + 3];
                        }
                    }
                }
            }
            for (; p + 3 < kc; p += 4) {
                float *o0 = out + (p + 0) * width;
                float *o1 = out + (p + 1) * width;
                float *o2 = out + (p + 2) * width;
                float *o3 = out + (p + 3) * width;
                size_t v = 0;
                for (; v + 3 < live; v += 4) {
                    transpose4x4_store_f32(
                        block + (v + 0) * vec_stride + p,
                        block + (v + 1) * vec_stride + p,
                        block + (v + 2) * vec_stride + p,
                        block + (v + 3) * vec_stride + p,
                        o0 + v, o1 + v, o2 + v, o3 + v);
                }
                for (; v < live; ++v) {
                    const float *tail = block + v * vec_stride + p;
                    o0[v] = tail[0];
                    o1[v] = tail[1];
                    o2[v] = tail[2];
                    o3[v] = tail[3];
                }
            }
            for (; p < kc; ++p) {
                float *o0 = out + p * width;
                for (size_t v = 0; v < live; ++v) {
                    o0[v] = block[v * vec_stride + p];
                }
            }
        }
    }
}

static void scalar_edge_f32(size_t mr, size_t nr, size_t kc, const float *a, size_t a_step,
                            const float *b, size_t b_step, float *acc, bool continuation)
{
    for (size_t i = 0; i < mr; ++i) {
        float *row = acc + i * TILE_N;
        for (size_t j = 0; j < nr; ++j) {
            float value = continuation ? row[j] : 0.0f;
            for (size_t p = 0; p < kc; ++p) {
                value = fmaf(a[p * a_step + i], b[p * b_step + j], value);
            }
            row[j] = value;
        }
    }
}

/* Dispatch hand-tuned AArch64 NEON FP32 .S microkernels:
 *   - 5x16 (exact 20 accumulators) + 4x16 (16 accumulators) tile 32-row strips
 *     as 5+5+5+5+4+4+4 with zero 24-acc M-core drop.
 *   - 8x8 (16 accumulators) covers nr = 8..15 partial column tails. */
static void update_microtile_f32(size_t mr, size_t nr, size_t kc,
                                 const float *a, size_t a_step, const float *b, size_t b_step,
                                 float *acc, bool continuation)
{
    const bool packed_32 = (a_step == SGEMM_SME_MR && b_step == SGEMM_SME_NR);
    size_t j = 0;
    while (j < nr) {
        const size_t cols_left = nr - j;
        if (packed_32 && cols_left >= 16) {
            size_t i = 0;
            while (i < mr) {
                const size_t rows_left = mr - i;
                size_t live_m;
                if (rows_left == 4 || rows_left == 8 || rows_left == 12 || rows_left == 16) {
                    live_m = 4;
                } else if (rows_left >= 5) {
                    live_m = 5;
                } else {
                    live_m = rows_left;
                }
                float *micro = acc + i * TILE_N + j;
                if (live_m == 5) {
                    ozaki_neon_f32_5x16(kc, a + i, b + j, micro, TILE_N, continuation);
                } else if (live_m == 4) {
                    ozaki_neon_f32_4x16(kc, a + i, b + j, micro, TILE_N, continuation);
                } else {
                    scalar_edge_f32(live_m, 16, kc, a + i, a_step, b + j, b_step, micro, continuation);
                }
                i += live_m;
            }
            j += 16;
        } else if (packed_32 && cols_left >= 8) {
            size_t i = 0;
            while (i + 7 < mr) {
                ozaki_neon_f32_8x8(kc, a + i, b + j, acc + i * TILE_N + j,
                                   TILE_N, continuation);
                i += 8;
            }
            if (i < mr) {
                scalar_edge_f32(mr - i, 8, kc, a + i, a_step, b + j, b_step,
                                acc + i * TILE_N + j, continuation);
            }
            j += 8;
        } else {
            scalar_edge_f32(mr, cols_left, kc, a, a_step, b + j, b_step, acc + j, continuation);
            j += cols_left;
        }
    }
}

static inline void store_line_f32(float *dst, const float *acc, size_t acc_step,
                                  size_t count, float alpha, float beta)
{
    if (beta == 0.0f) {
        for (size_t i = 0; i < count; ++i) dst[i] = alpha * acc[i * acc_step];
    } else if (beta == 1.0f) {
        for (size_t i = 0; i < count; ++i) dst[i] = alpha * acc[i * acc_step] + dst[i];
    } else {
        for (size_t i = 0; i < count; ++i) dst[i] = alpha * acc[i * acc_step] + beta * dst[i];
    }
}

static void store_colmajor_tile_f32(float *dst, size_t ld, const float *acc,
                                    size_t rows, size_t cols, float alpha, float beta)
{
    const float32x4_t av = vdupq_n_f32(alpha);
    const float32x4_t bv = vdupq_n_f32(beta);
    size_t col = 0;
    for (; col + 3 < cols; col += 4) {
        float *c0 = dst + (col + 0) * ld;
        float *c1 = dst + (col + 1) * ld;
        float *c2 = dst + (col + 2) * ld;
        float *c3 = dst + (col + 3) * ld;
        size_t row = 0;
        for (; row + 3 < rows; row += 4) {
            const float *top = acc + row * TILE_N + col;
            const float32x4_t a0 = vld1q_f32(top + 0 * TILE_N);
            const float32x4_t a1 = vld1q_f32(top + 1 * TILE_N);
            const float32x4_t a2 = vld1q_f32(top + 2 * TILE_N);
            const float32x4_t a3 = vld1q_f32(top + 3 * TILE_N);
            const float32x4x2_t t01 = vtrnq_f32(a0, a1);
            const float32x4x2_t t23 = vtrnq_f32(a2, a3);
            const float64x2_t p0 = vreinterpretq_f64_f32(t01.val[0]);
            const float64x2_t p1 = vreinterpretq_f64_f32(t01.val[1]);
            const float64x2_t p2 = vreinterpretq_f64_f32(t23.val[0]);
            const float64x2_t p3 = vreinterpretq_f64_f32(t23.val[1]);
            float32x4_t x0 = vmulq_f32(av, vreinterpretq_f32_f64(vtrn1q_f64(p0, p2)));
            float32x4_t x1 = vmulq_f32(av, vreinterpretq_f32_f64(vtrn1q_f64(p1, p3)));
            float32x4_t x2 = vmulq_f32(av, vreinterpretq_f32_f64(vtrn2q_f64(p0, p2)));
            float32x4_t x3 = vmulq_f32(av, vreinterpretq_f32_f64(vtrn2q_f64(p1, p3)));
            if (beta != 0.0f) {
                float32x4_t o0 = vld1q_f32(c0 + row);
                float32x4_t o1 = vld1q_f32(c1 + row);
                float32x4_t o2 = vld1q_f32(c2 + row);
                float32x4_t o3 = vld1q_f32(c3 + row);
                if (beta != 1.0f) {
                    o0 = vmulq_f32(bv, o0);
                    o1 = vmulq_f32(bv, o1);
                    o2 = vmulq_f32(bv, o2);
                    o3 = vmulq_f32(bv, o3);
                }
                x0 = vaddq_f32(x0, o0);
                x1 = vaddq_f32(x1, o1);
                x2 = vaddq_f32(x2, o2);
                x3 = vaddq_f32(x3, o3);
            }
            vst1q_f32(c0 + row, x0);
            vst1q_f32(c1 + row, x1);
            vst1q_f32(c2 + row, x2);
            vst1q_f32(c3 + row, x3);
        }
        if (row < rows) {
            const float *tail = acc + row * TILE_N + col;
            store_line_f32(c0 + row, tail + 0, TILE_N, rows - row, alpha, beta);
            store_line_f32(c1 + row, tail + 1, TILE_N, rows - row, alpha, beta);
            store_line_f32(c2 + row, tail + 2, TILE_N, rows - row, alpha, beta);
            store_line_f32(c3 + row, tail + 3, TILE_N, rows - row, alpha, beta);
        }
    }
    for (; col < cols; ++col) {
        store_line_f32(dst + col * ld, acc + col, TILE_N, rows, alpha, beta);
    }
}

static void store_rowmajor_tile_f32(float *dst, size_t ld, const float *acc,
                                    size_t rows, size_t cols, float alpha, float beta)
{
    const float32x4_t av = vdupq_n_f32(alpha);
    const float32x4_t bv = vdupq_n_f32(beta);
    for (size_t row = 0; row < rows; ++row) {
        float *out = dst + row * ld;
        const float *in = acc + row * TILE_N;
        size_t col = 0;
        if (beta == 0.0f) {
            for (; col + 3 < cols; col += 4) {
                vst1q_f32(out + col, vmulq_f32(av, vld1q_f32(in + col)));
            }
        } else if (beta == 1.0f) {
            for (; col + 3 < cols; col += 4) {
                const float32x4_t x = vmulq_f32(av, vld1q_f32(in + col));
                vst1q_f32(out + col, vaddq_f32(x, vld1q_f32(out + col)));
            }
        } else {
            for (; col + 3 < cols; col += 4) {
                const float32x4_t x = vmulq_f32(av, vld1q_f32(in + col));
                const float32x4_t old = vmulq_f32(bv, vld1q_f32(out + col));
                vst1q_f32(out + col, vaddq_f32(x, old));
            }
        }
        if (col < cols) store_line_f32(out + col, in + col, 1, cols - col, alpha, beta);
    }
}

static void pack_b_panel_strided_f32(const gemm_job_t *job, size_t j0, size_t k0, size_t kc,
                                     size_t strip_k, float *dst)
{
    const sgemm_matrix_t *mat = &job->s;
    const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
    const float *b = mat->b + k0 * job->b.row + j0 * job->b.col;
    pack_panel_strided_f32(b, job->b.col, job->b.row, cols, kc, SGEMM_SME_NR, strip_k, dst);
}

static void pack_b_panel_f32(const gemm_job_t *job, size_t j0, size_t k0, size_t kc, float *dst)
{
    pack_b_panel_strided_f32(job, j0, k0, kc, kc, dst);
}

static void pack_a_panel_strided_f32(const gemm_job_t *job, size_t i0, size_t k0, size_t kc,
                                     size_t strip_k, float *dst)
{
    const sgemm_matrix_t *mat = &job->s;
    const size_t rows = smaller(SGEMM_TILE_M, (size_t)mat->m - i0);
    const float *a = mat->a + i0 * job->a.row + k0 * job->a.col;
    pack_panel_strided_f32(a, job->a.row, job->a.col, rows, kc, SGEMM_SME_MR, strip_k, dst);
}

static void pack_a_panel_f32(const gemm_job_t *job, size_t i0, size_t k0, size_t kc, float *dst)
{
    pack_a_panel_strided_f32(job, i0, k0, kc, kc, dst);
}

static inline void accumulate_neon_remainder_f32(
    size_t rows, size_t cols, size_t kc,
    size_t full_sme_rows, size_t full_sme_cols,
    const float *a, const float *b, float *acc, bool k_continuation)
{
    for (size_t kk = 0; kk < kc; kk += NEON_KC) {
        const size_t k_sub = smaller(NEON_KC, kc - kk);
        const bool cont = k_continuation || (kk != 0);
        if (full_sme_rows == 0 && full_sme_cols == 0) {
            for (size_t j = 0; j < cols; j += SGEMM_SME_NR) {
                const float *bj = b + j * kc + kk * SGEMM_SME_NR;
                const size_t live_n = smaller(SGEMM_SME_NR, cols - j);
                for (size_t i = 0; i < rows; i += SGEMM_SME_MR) {
                    update_microtile_f32(smaller(SGEMM_SME_MR, rows - i), live_n, k_sub,
                                         a + i * kc + kk * SGEMM_SME_MR, SGEMM_SME_MR,
                                         bj, SGEMM_SME_NR,
                                         acc + i * TILE_N + j, cont);
                }
            }
        } else {
            for (size_t i = 0; i < rows; i += SGEMM_SME_MR) {
                const size_t first_col =
                    i < full_sme_rows * SGEMM_SME_MR ? full_sme_cols * SGEMM_SME_NR : 0;
                const float *ai = a + i * kc + kk * SGEMM_SME_MR;
                const size_t live_m = smaller(SGEMM_SME_MR, rows - i);
                for (size_t j = first_col; j < cols; j += SGEMM_SME_NR) {
                    update_microtile_f32(live_m, smaller(SGEMM_SME_NR, cols - j), k_sub,
                                         ai, SGEMM_SME_MR, b + j * kc + kk * SGEMM_SME_NR,
                                         SGEMM_SME_NR, acc + i * TILE_N + j, cont);
                }
            }
        }
    }
}

static void compute_tile_f32_scratch(tile_scratch_t *scratch, const gemm_job_t *job,
                                     size_t tile, bool use_sme)
{
    const sgemm_matrix_t *mat = &job->s;
    const bool row_major = mat->order == OZAKI_CPU_ROW_MAJOR;
    const size_t tile_col = tile / job->tile_rows;
    const size_t tile_row = tile % job->tile_rows;
    const size_t b_idx = job->b_slot_count ? (tile_col % job->b_slot_count) : tile_col;
    const size_t i0 = (job->row_slab_start + tile_row) * SGEMM_TILE_M;
    const size_t j0 = (job->slab_start + tile_col) * TILE_N;
    const size_t rows = smaller(SGEMM_TILE_M, (size_t)mat->m - i0);
    const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
    const size_t full_sme_rows = use_sme ? (rows / SGEMM_SME_MR) : 0;
    const size_t full_sme_cols = use_sme ? (cols / SGEMM_SME_NR) : 0;

    float *sa = (float *)scratch->a;
    float *sb = (float *)scratch->b;
    float *acc = (float *)scratch->acc;

    const size_t k = (size_t)mat->k;
    const size_t k_block = job->k_block;
    for (size_t k0 = 0; k0 < k; k0 += k_block) {
        const size_t kc = smaller(k_block, k - k0);
        const float *a = sa;
        if (job->shared_a) {
            a = (float *)job->shared_a + packed_offset(tile_row, k0, k, SGEMM_TILE_M);
        } else {
            pack_a_panel_f32(job, i0, k0, kc, sa);
        }

        const float *b = sb;
        if (job->shared_b) {
            b = (float *)job->shared_b + packed_offset(b_idx, k0, k, TILE_N);
        } else {
            pack_b_panel_f32(job, j0, k0, kc, sb);
        }

        if (k <= k_block && rows % SGEMM_SME_MR == 0 && cols % SGEMM_SME_NR == 0 &&
            full_sme_rows != 0 && full_sme_cols != 0) {
            const int beta_mode = mat->beta == 0.0f ? 0 : mat->beta == 1.0f ? 1 : 2;
            if (row_major) {
                float *c = mat->c + i0 * (size_t)mat->ldc + j0;
                ozaki_sme_f32_rowmajor(kc, a, b, c, full_sme_rows, full_sme_cols,
                                       (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
            } else {
                float *c = mat->c + j0 * (size_t)mat->ldc + i0;
                ozaki_sme_f32_colmajor(kc, a, b, c, full_sme_rows, full_sme_cols,
                                       (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
            }
            return;
        }

        if (full_sme_rows != 0 && full_sme_cols != 0) {
            ozaki_sme_f32_macro(kc, a, b, acc, full_sme_rows, full_sme_cols,
                                TILE_N, k0 != 0);
        }
        if (full_sme_rows * SGEMM_SME_MR < rows || full_sme_cols * SGEMM_SME_NR < cols) {
            accumulate_neon_remainder_f32(rows, cols, kc, full_sme_rows, full_sme_cols,
                                          a, b, acc, k0 != 0);
        }
    }

    if (row_major) {
        float *row = mat->c + i0 * (size_t)mat->ldc + j0;
        store_rowmajor_tile_f32(row, (size_t)mat->ldc, acc, rows, cols, mat->alpha, mat->beta);
    } else {
        float *col = mat->c + j0 * (size_t)mat->ldc + i0;
        store_colmajor_tile_f32(col, (size_t)mat->ldc, acc, rows, cols, mat->alpha, mat->beta);
    }
}

static void compute_tile_f32(gemm_worker_t *worker, const gemm_job_t *job,
                             size_t tile, bool use_sme)
{
    compute_tile_f32_scratch(worker->scratch, job, tile, use_sme);
}

static void compute_row_strip_f32(gemm_worker_t *worker, const gemm_job_t *job,
                                  size_t tile_row, bool use_sme)
{
    const sgemm_matrix_t *mat = &job->s;
    const bool row_major = mat->order == OZAKI_CPU_ROW_MAJOR;
    const size_t i0 = (job->row_slab_start + tile_row) * SGEMM_TILE_M;
    const size_t rows = smaller(SGEMM_TILE_M, (size_t)mat->m - i0);
    const size_t tile_cols = job->slab_cols;
    const size_t k = (size_t)mat->k;
    const size_t full_sme_rows = use_sme ? (rows / SGEMM_SME_MR) : 0;
    tile_scratch_t *scratch = worker->scratch;
    float *sa = (float *)scratch->a;
    float *acc_single = (float *)scratch->acc;

    if (k <= PANEL_K) {
        pack_a_panel_f32(job, i0, 0, k, sa);
        const int beta_mode = mat->beta == 0.0f ? 0 : mat->beta == 1.0f ? 1 : 2;
        for (size_t tc = 0; tc < tile_cols; ++tc) {
            const size_t j0 = (job->slab_start + tc) * TILE_N;
            const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
            const size_t full_sme_cols = use_sme ? (cols / SGEMM_SME_NR) : 0;
            const float *b = (float *)job->shared_b + packed_offset(tc, 0, k, TILE_N);
            if (rows % SGEMM_SME_MR == 0 && cols % SGEMM_SME_NR == 0 &&
                full_sme_rows != 0 && full_sme_cols != 0) {
                if (row_major) {
                    float *c = mat->c + i0 * (size_t)mat->ldc + j0;
                    ozaki_sme_f32_rowmajor(k, sa, b, c, full_sme_rows, full_sme_cols,
                                           (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
                } else {
                    float *c = mat->c + j0 * (size_t)mat->ldc + i0;
                    ozaki_sme_f32_colmajor(k, sa, b, c, full_sme_rows, full_sme_cols,
                                           (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
                }
                continue;
            }
            if (full_sme_rows != 0 && full_sme_cols != 0) {
                ozaki_sme_f32_macro(k, sa, b, acc_single, full_sme_rows, full_sme_cols,
                                    TILE_N, 0);
            }
            if (full_sme_rows * SGEMM_SME_MR < rows || full_sme_cols * SGEMM_SME_NR < cols) {
                accumulate_neon_remainder_f32(rows, cols, k, full_sme_rows, full_sme_cols,
                                              sa, b, acc_single, false);
            }
            if (row_major) {
                float *row = mat->c + i0 * (size_t)mat->ldc + j0;
                store_rowmajor_tile_f32(row, (size_t)mat->ldc, acc_single,
                                        rows, cols, mat->alpha, mat->beta);
            } else {
                float *col = mat->c + j0 * (size_t)mat->ldc + i0;
                store_colmajor_tile_f32(col, (size_t)mat->ldc, acc_single,
                                        rows, cols, mat->alpha, mat->beta);
            }
        }
        return;
    }

    float *acc_base = (float *)scratch->b;
    for (size_t k0 = 0; k0 < k; k0 += PANEL_K) {
        const size_t kc = smaller(PANEL_K, k - k0);
        pack_a_panel_f32(job, i0, k0, kc, sa);
        for (size_t tc = 0; tc < tile_cols; ++tc) {
            const size_t j0 = (job->slab_start + tc) * TILE_N;
            const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
            const size_t full_sme_cols = use_sme ? (cols / SGEMM_SME_NR) : 0;
            const float *b = (float *)job->shared_b + packed_offset(tc, k0, k, TILE_N);
            float *acc = acc_base + tc * (SGEMM_TILE_M * TILE_N);
            if (full_sme_rows != 0 && full_sme_cols != 0) {
                ozaki_sme_f32_macro(kc, sa, b, acc, full_sme_rows, full_sme_cols,
                                    TILE_N, k0 != 0);
            }
            if (full_sme_rows * SGEMM_SME_MR < rows || full_sme_cols * SGEMM_SME_NR < cols) {
                accumulate_neon_remainder_f32(rows, cols, kc, full_sme_rows, full_sme_cols,
                                              sa, b, acc, k0 != 0);
            }
        }
    }
    for (size_t tc = 0; tc < tile_cols; ++tc) {
        const size_t j0 = (job->slab_start + tc) * TILE_N;
        const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
        const float *acc = acc_base + tc * (SGEMM_TILE_M * TILE_N);
        if (row_major) {
            float *row = mat->c + i0 * (size_t)mat->ldc + j0;
            store_rowmajor_tile_f32(row, (size_t)mat->ldc, acc, rows, cols, mat->alpha, mat->beta);
        } else {
            float *col = mat->c + j0 * (size_t)mat->ldc + i0;
            store_colmajor_tile_f32(col, (size_t)mat->ldc, acc, rows, cols, mat->alpha, mat->beta);
        }
    }
}

static void compute_col_strip_f32(gemm_worker_t *worker, const gemm_job_t *job,
                                  size_t tile_col, bool use_sme)
{
    const sgemm_matrix_t *mat = &job->s;
    const bool row_major = mat->order == OZAKI_CPU_ROW_MAJOR;
    const size_t j0 = (job->slab_start + tile_col) * TILE_N;
    const size_t cols = smaller(TILE_N, (size_t)mat->n - j0);
    const size_t tile_rows = job->tile_rows;
    const size_t k = (size_t)mat->k;
    const size_t full_sme_cols = use_sme ? (cols / SGEMM_SME_NR) : 0;
    tile_scratch_t *scratch = worker->scratch;
    float *sb = (float *)scratch->b;
    float *acc = (float *)scratch->acc;

    pack_b_panel_f32(job, j0, 0, k, sb);
    const int beta_mode = mat->beta == 0.0f ? 0 : mat->beta == 1.0f ? 1 : 2;
    for (size_t tr = 0; tr < tile_rows; ++tr) {
        const size_t i0 = (job->row_slab_start + tr) * SGEMM_TILE_M;
        const size_t rows = smaller(SGEMM_TILE_M, (size_t)mat->m - i0);
        const size_t full_sme_rows = use_sme ? (rows / SGEMM_SME_MR) : 0;
        const float *a = (float *)job->shared_a + packed_offset(tr, 0, k, SGEMM_TILE_M);
        if (rows % SGEMM_SME_MR == 0 && cols % SGEMM_SME_NR == 0 &&
            full_sme_rows != 0 && full_sme_cols != 0) {
            if (row_major) {
                float *c = mat->c + i0 * (size_t)mat->ldc + j0;
                ozaki_sme_f32_rowmajor(k, a, sb, c, full_sme_rows, full_sme_cols,
                                       (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
            } else {
                float *c = mat->c + j0 * (size_t)mat->ldc + i0;
                ozaki_sme_f32_colmajor(k, a, sb, c, full_sme_rows, full_sme_cols,
                                       (size_t)mat->ldc, beta_mode, mat->alpha, mat->beta);
            }
            continue;
        }
        if (full_sme_rows != 0 && full_sme_cols != 0) {
            ozaki_sme_f32_macro(k, a, sb, acc, full_sme_rows, full_sme_cols, TILE_N, 0);
        }
        if (full_sme_rows * SGEMM_SME_MR < rows || full_sme_cols * SGEMM_SME_NR < cols) {
            accumulate_neon_remainder_f32(rows, cols, k, full_sme_rows, full_sme_cols,
                                          a, sb, acc, false);
        }
        if (row_major) {
            float *row = mat->c + i0 * (size_t)mat->ldc + j0;
            store_rowmajor_tile_f32(row, (size_t)mat->ldc, acc, rows, cols, mat->alpha, mat->beta);
        } else {
            float *col = mat->c + j0 * (size_t)mat->ldc + i0;
            store_colmajor_tile_f32(col, (size_t)mat->ldc, acc, rows, cols, mat->alpha, mat->beta);
        }
    }
}

/* Epochs let multiple B columns safely share a bounded number of slots.
 * A is packed once per slab. Ownership and publication are dtype-independent. */
static void pack_a_chunk(const gemm_job_t *job, size_t row, size_t k_idx)
{
    const size_t k0 = k_idx * PANEL_K;
    const size_t base = k0 / job->k_block * job->k_block;
    const size_t kb = smaller(job->k_block, job->k - base);
    const size_t kc = smaller(PANEL_K, job->k - k0);
    const size_t global_row = job->row_slab_start + row;
    if (job->fp32) {
        float *block = (float *)job->shared_a + packed_offset(row, base, job->k, SGEMM_TILE_M);
        pack_a_panel_strided_f32(job, global_row * SGEMM_TILE_M, k0, kc, kb,
                                 block + (k0 - base) * SGEMM_SME_MR);
    } else {
        double *block = (double *)job->shared_a + packed_offset(row, base, job->k, TILE_M);
        pack_a_panel_strided(job, global_row * TILE_M, k0, kc, kb, block + (k0 - base) * SME_MR);
    }
}

static void pack_b_chunk(const gemm_job_t *job, size_t col, size_t slot, size_t k_idx)
{
    const size_t k0 = k_idx * PANEL_K;
    const size_t base = k0 / job->k_block * job->k_block;
    const size_t kb = smaller(job->k_block, job->k - base);
    const size_t kc = smaller(PANEL_K, job->k - k0);
    const size_t offset = packed_offset(slot, base, job->k, TILE_N);
    if (job->fp32) {
        float *block = (float *)job->shared_b + offset;
        pack_b_panel_strided_f32(job, col * TILE_N, k0, kc, kb, block + (k0 - base) * SGEMM_SME_NR);
    } else {
        double *block = (double *)job->shared_b + offset;
        pack_b_panel_strided(job, col * TILE_N, k0, kc, kb, block + (k0 - base) * SME_NR);
    }
}

static void pack_shared_b(const gemm_job_t *job, size_t task)
{
    const size_t tile_col = task / job->k_panels;
    const size_t k_idx = task % job->k_panels;
    pack_b_chunk(job, job->slab_start + tile_col, tile_col, k_idx);
}

static void pack_shared_inputs(const gemm_job_t *job, size_t task)
{
    if (task >= job->pack_a_tasks) {
        pack_shared_b(job, task - job->pack_a_tasks);
        return;
    }
    pack_a_chunk(job, task / job->k_panels, task % job->k_panels);
}

static bool try_pack_a_row(gemm_job_t *job, size_t tr)
{
    a_slot_t *s = &job->a_slots[tr];
    size_t c = atomic_load_explicit(&s->chunks_claimed, memory_order_relaxed);
    while (c < job->k_panels) {
        if (atomic_compare_exchange_weak_explicit(&s->chunks_claimed, &c, c + 1,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            pack_a_chunk(job, tr, c);
            atomic_fetch_add_explicit(&s->chunks_done, 1, memory_order_release);
            return true;
        }
    }
    return false;
}

static bool try_pack_b_col(gemm_job_t *job, size_t tc)
{
    const size_t slot_idx = tc % job->b_slot_count;
    const size_t epoch = tc / job->b_slot_count;
    b_slot_t *s = &job->b_slots[slot_idx];
    if (atomic_load_explicit(&s->active_tc, memory_order_acquire) != tc) return false;
    const size_t base = epoch * job->k_panels;
    const size_t limit = base + job->k_panels;
    size_t c = atomic_load_explicit(&s->chunks_claimed, memory_order_relaxed);
    while (c < limit) {
        if (atomic_load_explicit(&s->active_tc, memory_order_acquire) != tc) return false;
        if (atomic_compare_exchange_weak_explicit(&s->chunks_claimed, &c, c + 1,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            pack_b_chunk(job, tc, slot_idx, c - base);
            atomic_fetch_add_explicit(&s->chunks_done, 1, memory_order_release);
            return true;
        }
    }
    return false;
}

enum { PACK_WAIT_FAST_POLLS = 512, PACK_WAIT_CLOCK_INTERVAL = 64 };

typedef bool (*pack_wait_pack_fn)(void *job, size_t index);

/* No timing state lives in the usual ready/help-pack path. */
static __attribute__((noinline, cold)) void pack_wait_long(atomic_size_t *done, size_t target,
                                                         pack_wait_pack_fn try_pack, void *job, size_t index)
{
    const uint64_t frequency = read_cntfrq_el0();
    const uint64_t yield_ticks = frequency * 3 / 10000;
    const uint64_t sleep_ticks = frequency / 500;
    uint64_t started = read_cntvct_el0();
    unsigned spins = 0;
    bool scheduling = false;
    while (atomic_load_explicit(done, memory_order_acquire) < target) {
        if (try_pack && try_pack(job, index)) {
            started = read_cntvct_el0();
            spins = 0;
            scheduling = false;
            continue;
        }

        if (scheduling || (++spins & (PACK_WAIT_CLOCK_INTERVAL - 1)) == 0) {
            const uint64_t elapsed = read_cntvct_el0() - started;
            if (elapsed >= sleep_ticks) {
                scheduling = true;
                usleep(50);
                continue;
            }
            if (elapsed >= yield_ticks) {
                scheduling = true;
                sched_yield();
                continue;
            }
        }
        __asm__ volatile("yield" ::: "memory");
    }
}

static bool wait_a_ready(gemm_job_t *job, size_t tr)
{
    a_slot_t *s = &job->a_slots[tr];
    const size_t target = job->k_panels;
    if (__builtin_expect(atomic_load_explicit(&s->chunks_done, memory_order_acquire) >= target, 1)) {
        return false;
    }
    unsigned remaining = PACK_WAIT_FAST_POLLS;
    do {
        if (try_pack_a_row(job, tr)) {
            remaining = PACK_WAIT_FAST_POLLS;
        } else if (__builtin_expect(--remaining == 0, 0)) {
            /* A's failed claim means every chunk was already taken. */
            pack_wait_long(&s->chunks_done, target, NULL, NULL, 0);
            break;
        } else {
            __asm__ volatile("yield" ::: "memory");
        }
    } while (atomic_load_explicit(&s->chunks_done, memory_order_acquire) < target);
    return true;
}

static bool pack_wait_b(void *job, size_t tc)
{
    return try_pack_b_col((gemm_job_t *)job, tc);
}

static bool wait_b_ready(gemm_job_t *job, size_t tc)
{
    const size_t slot_idx = tc % job->b_slot_count;
    const size_t epoch = tc / job->b_slot_count;
    b_slot_t *s = &job->b_slots[slot_idx];
    const size_t target = (epoch + 1) * job->k_panels;
    if (__builtin_expect(atomic_load_explicit(&s->chunks_done, memory_order_acquire) >= target, 1)) {
        return false;
    }
    unsigned remaining = PACK_WAIT_FAST_POLLS;
    do {
        if (try_pack_b_col(job, tc)) {
            remaining = PACK_WAIT_FAST_POLLS;
        } else if (__builtin_expect(--remaining == 0, 0)) {
            pack_wait_long(&s->chunks_done, target, pack_wait_b, job, tc);
            break;
        } else {
            __asm__ volatile("yield" ::: "memory");
        }
    } while (atomic_load_explicit(&s->chunks_done, memory_order_acquire) < target);
    return true;
}

static void release_b_tile(gemm_job_t *job, size_t tc)
{
    const size_t slot_idx = tc % job->b_slot_count;
    const size_t epoch = tc / job->b_slot_count;
    b_slot_t *s = &job->b_slots[slot_idx];
    const size_t done = atomic_fetch_add_explicit(&s->tiles_done, 1, memory_order_acq_rel) + 1;
    if (done == (epoch + 1) * job->tile_rows && tc + job->b_slot_count < job->tile_cols) {
        atomic_store_explicit(&s->active_tc, tc + job->b_slot_count, memory_order_release);
    }
}

static bool neon_help_pack(sme_pool_t *pool, gemm_job_t *job, size_t tail_reserve)
{
    const size_t cur_tile = atomic_load_explicit(&pool->shared_queue.next, memory_order_relaxed);
    const size_t cur_tc = smaller(job->tile_cols, cur_tile / job->tile_rows);
    size_t b_cur = atomic_load_explicit(&job->b_pack_cursor, memory_order_relaxed);
    while (b_cur <= cur_tc && b_cur < job->tile_cols) {
        if (try_pack_b_col(job, b_cur)) return true;
        const size_t slot_idx = b_cur % job->b_slot_count;
        const size_t epoch = b_cur / job->b_slot_count;
        if (atomic_load_explicit(&job->b_slots[slot_idx].chunks_claimed,
                                 memory_order_relaxed) < (epoch + 1) * job->k_panels) {
            break;
        }
        if (atomic_compare_exchange_strong_explicit(&job->b_pack_cursor, &b_cur, b_cur + 1,
                                                    memory_order_relaxed, memory_order_relaxed)) {
            ++b_cur;
        }
    }
    size_t a_cur = atomic_load_explicit(&job->a_pack_cursor, memory_order_relaxed);
    while (a_cur < job->tile_rows) {
        if (try_pack_a_row(job, a_cur)) return true;
        atomic_compare_exchange_weak_explicit(&job->a_pack_cursor, &a_cur, a_cur + 1,
                                              memory_order_relaxed, memory_order_relaxed);
    }
    b_cur = atomic_load_explicit(&job->b_pack_cursor, memory_order_relaxed);
    const size_t lookahead =
        (tail_reserve > 0 && cur_tile + tail_reserve >= pool->shared_queue.end)
            ? job->tile_cols
            : smaller(job->tile_cols, cur_tc + 2);
    for (size_t tc = b_cur; tc < lookahead; ++tc) {
        if (try_pack_b_col(job, tc)) return true;
        const size_t slot_idx = tc % job->b_slot_count;
        const size_t epoch = tc / job->b_slot_count;
        if (tc == b_cur &&
            atomic_load_explicit(&job->b_slots[slot_idx].chunks_claimed,
                                 memory_order_relaxed) >= (epoch + 1) * job->k_panels) {
            if (atomic_compare_exchange_strong_explicit(&job->b_pack_cursor, &b_cur, tc + 1,
                                                        memory_order_relaxed, memory_order_relaxed)) {
                b_cur = tc + 1;
            }
        }
    }
    return false;
}

static bool claim_tile(tile_queue_t *queue, size_t *task, size_t reserve)
{
    const size_t limit = queue->end > reserve ? queue->end - reserve : 0;
    size_t next = atomic_load_explicit(&queue->next, memory_order_relaxed);
    while (next < limit) {
        if (atomic_compare_exchange_weak_explicit(&queue->next, &next, next + 1,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            *task = next;
            return true;
        }
    }
    return false;
}

static inline size_t active_tail_reserve(const sme_pool_t *pool, cluster_mode_t mode,
                                         bool use_sme, int tier_idx, size_t tail_reserve,
                                         bool is_sgemm)
{
    if (use_sme || tail_reserve == 0) return 0;
    if (mode == CLUSTER_TIMING && pool->num_tiers >= 2 && tier_idx == 0 &&
        pool->sme_threads > 0) {
        const size_t t0_cap = is_sgemm ? ((size_t)pool->sme_threads * 8u)
                                       : (size_t)pool->sme_threads;
        return smaller(tail_reserve, t0_cap);
    }
    return tail_reserve;
}

static void compute_one(gemm_worker_t *w, gemm_job_t *job, gemm_stage_t stage,
                        size_t task, bool use_sme)
{
    if (job->fp32) {
        if (stage == COMPUTE_C_ROW_OUTER) compute_row_strip_f32(w, job, task, use_sme);
        else if (stage == COMPUTE_C_COL_OUTER) compute_col_strip_f32(w, job, task, use_sme);
        else compute_tile_f32(w, job, task, use_sme);
    } else {
        if (stage == COMPUTE_C_ROW_OUTER) compute_row_strip(w, job, task, use_sme);
        else if (stage == COMPUTE_C_COL_OUTER) compute_col_strip(w, job, task, use_sme);
        else compute_tile(w, job, task, use_sme);
    }
}

void sme_do_tiles(gemm_worker_t *worker, bool drain)
{
    sme_pool_t *pool = worker->pool;
    gemm_job_t *job = pool->job;
    const gemm_stage_t stage = pool->stage;
    const bool anchor = pool->cluster_mode == CLUSTER_TIMING
        ? atomic_load_explicit(&worker->timing_use_sme, memory_order_acquire)
        : worker->use_sme;
    const bool anchors_only = job->exec_mode == OZAKI_SME_EXEC_SME3 && pool->sme_threads > 0;
    const bool neon_only = job->exec_mode == OZAKI_SME_EXEC_NEON;
    if (!drain && anchors_only && !anchor) return;
    size_t task;
    if (stage == PACK_INPUTS) {
        while (claim_tile(&pool->shared_queue, &task, 0)) pack_shared_inputs(job, task);
        return;
    }

    const bool use_sme = !neon_only && anchor;
    const size_t reserve = drain || neon_only || anchors_only ? 0 :
        active_tail_reserve(pool, pool->cluster_mode, use_sme, worker->tier_idx,
                            pool->tail_reserve, job->fp32);
    if (stage == PIPELINED_GEMM) {
        for (;;) {
            if (!drain && !use_sme && neon_help_pack(pool, job, reserve)) continue;
            if (!claim_tile(&pool->shared_queue, &task, reserve)) break;
            const size_t col = task / job->tile_rows;
            wait_b_ready(job, col);
            wait_a_ready(job, task % job->tile_rows);
            compute_one(worker, job, stage, task, use_sme);
            release_b_tile(job, col);
        }
    } else {
        while (claim_tile(&pool->shared_queue, &task, reserve)) {
            compute_one(worker, job, stage, task, use_sme);
        }
    }
}

static void *reserve_buffer(void **storage, size_t *capacity, size_t bytes, size_t alignment)
{
    if (bytes > *capacity) {
        free(*storage);
        *storage = NULL;
        *capacity = 0;
        if (posix_memalign(storage, alignment, bytes) != 0) return NULL;
        *capacity = bytes;
    }
    return *storage;
}

static void pack_inputs(sme_pool_t *pool, size_t tasks, bool inline_single)
{
    gemm_job_t *job = pool->job;
    if ((inline_single && tasks == 1) || (tasks <= 2 && job->k <= 256)) {
        for (size_t t = 0; t < tasks; ++t) pack_shared_inputs(job, t);
    } else if (tasks > 0) {
        sme_run_stage(pool, tasks, PACK_INPUTS);
    }
}

static bool begin_pipeline(sme_pool_t *pool, gemm_job_t *job, size_t shared_cols)
{
    if (job->exec_mode == OZAKI_SME_EXEC_SME3 || !job->shared_a || !job->shared_b) return false;
    job->a_slots = reserve_buffer(&pool->a_slots, &pool->a_slots_cap,
                                  job->tile_rows * sizeof(a_slot_t), 128);
    job->b_slots = reserve_buffer(&pool->b_slots, &pool->b_slots_cap,
                                  shared_cols * sizeof(b_slot_t), 128);
    if (!job->a_slots || !job->b_slots ||
        (pool->cluster_mode == CLUSTER_STATIC && !pool->neon_threads)) return false;
    job->slab_start = 0;
    job->slab_cols = job->tile_cols;
    job->b_slot_count = shared_cols;
    atomic_init(&job->a_pack_cursor, 0);
    atomic_init(&job->b_pack_cursor, 0);
    for (size_t tr = 0; tr < job->tile_rows; ++tr) {
        atomic_init(&job->a_slots[tr].chunks_claimed, 0);
        atomic_init(&job->a_slots[tr].chunks_done, 0);
    }
    for (size_t s = 0; s < shared_cols; ++s) {
        atomic_init(&job->b_slots[s].active_tc, s);
        atomic_init(&job->b_slots[s].chunks_claimed, 0);
        atomic_init(&job->b_slots[s].chunks_done, 0);
        atomic_init(&job->b_slots[s].tiles_done, 0);
    }
    return true;
}

void sme_run_job(sme_pool_t *pool, gemm_job_t *job, bool tiny)
{
    const size_t tile_cols = job->tile_cols, total_tile_rows = job->tile_rows;
    const size_t k = job->k;
    job->slab_cols = tile_cols;
    job->k_block = PANEL_K;
    if (tiny) {
        for (size_t tile = 0; tile < total_tile_rows * tile_cols; ++tile)
            compute_one(&pool->workers[0], job, COMPUTE_C, tile, pool->sme_threads > 0);
        return;
    }

    /* A row strip reuses the L1-resident A panel. A column strip serves the
     * transposed case. Keep the calibrated conditions for each precision. */
    const size_t elem = job->fp32 ? sizeof(float) : sizeof(double);
    const size_t tile_m = job->fp32 ? SGEMM_TILE_M : TILE_M;
    const size_t min_outer = job->fp32 ? 1 : 2;
    const size_t row_max_cols = job->fp32 ? SGEMM_ROW_OUTER_MAX_TC : ROW_OUTER_MAX_TC;
    const size_t row_min_rows = job->fp32 ? SGEMM_ROW_OUTER_MIN_TR : ROW_OUTER_MIN_TR;
    const size_t a_capacity = SHARED_A_BYTES / elem / tile_m / k;
    const size_t b_capacity = SHARED_B_BYTES / elem / TILE_N / k;
    if (tile_cols >= min_outer && tile_cols <= row_max_cols && tile_cols <= b_capacity &&
        total_tile_rows >= row_min_rows && k <= ROW_OUTER_MAX_K) {
        job->shared_b = reserve_buffer(&pool->shared_b, &pool->shared_b_bytes,
                                       tile_cols * k * TILE_N * elem, 64);
        if (job->shared_b) {
            pack_inputs(pool, tile_cols * job->k_panels, true);
            sme_run_stage(pool, total_tile_rows, COMPUTE_C_ROW_OUTER);
            return;
        }
    }
    if (total_tile_rows >= min_outer && total_tile_rows <= COL_OUTER_MAX_TR &&
        tile_cols >= COL_OUTER_MIN_TC && k <= PANEL_K && total_tile_rows <= a_capacity) {
        job->shared_a = reserve_buffer(&pool->shared_a, &pool->shared_a_bytes,
                                       total_tile_rows * k * tile_m * elem, 64);
        if (job->shared_a) {
            job->pack_a_tasks = total_tile_rows * job->k_panels;
            pack_inputs(pool, job->pack_a_tasks, false);
            sme_run_stage(pool, tile_cols, COMPUTE_C_COL_OUTER);
            return;
        }
    }

    size_t m_slab_step = total_tile_rows;
    if (tile_cols > 1 && a_capacity > 0 && total_tile_rows > a_capacity) {
        const size_t n_slabs = (total_tile_rows + a_capacity - 1) / a_capacity;
        m_slab_step = (total_tile_rows + n_slabs - 1) / n_slabs;
    }

    for (size_t r_start = 0; r_start < total_tile_rows; r_start += m_slab_step) {
        job->row_slab_start = r_start;
        job->tile_rows = smaller(m_slab_step, total_tile_rows - r_start);
        job->shared_a = NULL;
        job->shared_b = NULL;
        job->a_slots = NULL;
        job->b_slots = NULL;
        job->pack_a_tasks = 0;

        if (tile_cols > 1 && job->tile_rows <= a_capacity) {
            job->shared_a = reserve_buffer(&pool->shared_a, &pool->shared_a_bytes,
                                           job->tile_rows * k * tile_m * elem, 64);
            if (job->shared_a) job->pack_a_tasks = job->tile_rows * job->k_panels;
        }
        size_t shared_cols = smaller(tile_cols, b_capacity);
        if (job->tile_rows > 1 && shared_cols > 0) {
            job->shared_b = reserve_buffer(&pool->shared_b, &pool->shared_b_bytes,
                                           shared_cols * k * TILE_N * elem, 64);
        }
        if (!job->shared_b) shared_cols = tile_cols;
        job->k_block = (job->shared_a && job->shared_b) ? SHARED_K_BLOCK : PANEL_K;

        if (begin_pipeline(pool, job, shared_cols)) {
            sme_run_stage(pool, tile_cols * job->tile_rows, PIPELINED_GEMM);
        } else {
            job->b_slot_count = 0;
            for (size_t start = 0; start < tile_cols; start += shared_cols) {
                job->slab_start = start;
                job->slab_cols = smaller(shared_cols, tile_cols - start);
                const size_t b_tasks = job->shared_b ? job->slab_cols * job->k_panels : 0;
                pack_inputs(pool, job->pack_a_tasks + b_tasks, true);
                job->pack_a_tasks = 0;
                sme_run_stage(pool, job->slab_cols * job->tile_rows, COMPUTE_C);
            }
        }
    }
}

/* Non-SME Apple Silicon (e.g. M2) & post-fork fallback using our hand-tuned FP32 NEON
 * .S microkernels (zero SME instructions, zero persistent pool state). */
static int run_sgemm_neon_fallback(gemm_job_t *job, size_t tile_cols)
{
    job->slab_cols = tile_cols;
    job->k_block = PANEL_K;
    const size_t total_tiles = job->tile_rows * tile_cols;
    const int online = total_tiles >= 4 && job->work_ops >= 256ULL * 1024ULL
                     ? sme_neon_active_cpus() : -1;
    if (online >= 0) {
        size_t nworkers = online > 0 ? (size_t)online : 4u;
        if (nworkers > 16u) nworkers = 16u;
        nworkers = (size_t)ozaki_cpu_limit_threads((int)nworkers);
        if (nworkers > total_tiles) nworkers = total_tiles;
        void *mem = NULL;
        if (nworkers <= SIZE_MAX / sizeof(tile_scratch_t) &&
            posix_memalign(&mem, 64, nworkers * sizeof(tile_scratch_t)) == 0 && mem) {
            tile_scratch_t *scratches = (tile_scratch_t *)mem;
            atomic_size_t cursor = 0;
            atomic_size_t *cursor_ptr = &cursor;
            const gemm_job_t *job_ptr = job;
            ozaki_cpu_dispatch_apply(nworkers, ^(size_t w) {
                tile_scratch_t *scratch = &scratches[w];
                for (;;) {
                    const size_t tile =
                        atomic_fetch_add_explicit(cursor_ptr, 1, memory_order_relaxed);
                    if (tile >= total_tiles) break;
                    compute_tile_f32_scratch(scratch, job_ptr, tile, false);
                }
            });
            free(mem);
            return 0;
        }
    }

    void *mem = NULL;
    if (posix_memalign(&mem, 64, sizeof(tile_scratch_t)) != 0 || !mem) return -1;
    tile_scratch_t *scratch = (tile_scratch_t *)mem;
    for (size_t tile = 0; tile < total_tiles; ++tile) {
        compute_tile_f32_scratch(scratch, job, tile, false);
    }
    free(mem);
    return 0;
}

static int execute(gemm_job_t *job, int order, int ta, int tb,
                   int m, int n, int k, int lda, int ldb)
{
    const bool row = order == OZAKI_CPU_ROW_MAJOR;
    const size_t tile_m = job->fp32 ? SGEMM_TILE_M : TILE_M;
    job->a = matrix_strides(row == (ta == OZAKI_CPU_NO_TRANS), lda);
    job->b = matrix_strides(row == (tb == OZAKI_CPU_NO_TRANS), ldb);
    job->tile_rows = ((size_t)m + tile_m - 1) / tile_m;
    job->tile_cols = ((size_t)n + TILE_N - 1) / TILE_N;
    job->k_panels = ((size_t)k + PANEL_K - 1) / PANEL_K;
    job->k = (size_t)k;
    job->work_ops = (uint64_t)m * (uint64_t)n * (uint64_t)k;
    if (job->tile_rows > SIZE_MAX / job->tile_cols || job->k_panels > SIZE_MAX / job->tile_cols) return -1;
    if ((!job->fp32 || ozaki_cpu_sme_neon_available()) && !sme_submit(job)) return 0;
    if (!job->fp32 || job->exec_mode == OZAKI_SME_EXEC_SME3) return -1;
    return run_sgemm_neon_fallback(job, job->tile_cols);
}

int ozaki_cpu_sme_neon_dgemm_ex(int order, int trans_a, int trans_b, int m, int n, int k,
                                double alpha, const double *a, int lda,
                                const double *b, int ldb, double beta, double *c, int ldc,
                                ozaki_sme_exec_mode_t exec_mode)
{
    if (!ozaki_cpu_sme_neon_available()) return -1;
    if (!valid_gemm(order, trans_a, trans_b, m, n, k, a, lda, b, ldb, c, ldc,
                    sizeof(double), k && alpha != 0.0, exec_mode)) return -1;
    if (!m || !n) return 0;
    if (!k || alpha == 0.0) return ozaki_cpu_neon_scale_c(order, m, n, beta, c, ldc);

    gemm_job_t job = {
        .d = {order, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc},
        .exec_mode = exec_mode
    };
    return execute(&job, order, trans_a, trans_b, m, n, k, lda, ldb);
}

int ozaki_cpu_sme_neon_sgemm_ex(int order, int trans_a, int trans_b, int m, int n, int k,
                                float alpha, const float *a, int lda,
                                const float *b, int ldb, float beta, float *c, int ldc,
                                ozaki_sme_exec_mode_t exec_mode)
{
    if (!valid_gemm(order, trans_a, trans_b, m, n, k, a, lda, b, ldb, c, ldc,
                    sizeof(float), k && alpha != 0.0f, exec_mode)) return -1;
    if (!m || !n) return 0;
    if (!k || alpha == 0.0f) return scale_c_f32(order, m, n, beta, c, ldc);

    gemm_job_t job = {
        .s = {order, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc},
        .fp32 = true, .exec_mode = exec_mode
    };
    return execute(&job, order, trans_a, trans_b, m, n, k, lda, ldb);
}

#else
int ozaki_cpu_sme_neon_dgemm_ex(int order, int trans_a, int trans_b, int m, int n, int k,
                                double alpha, const double *a, int lda,
                                const double *b, int ldb, double beta, double *c, int ldc,
                                ozaki_sme_exec_mode_t exec_mode)
{
    (void)order; (void)trans_a; (void)trans_b; (void)m; (void)n; (void)k;
    (void)alpha; (void)a; (void)lda; (void)b; (void)ldb; (void)beta; (void)c; (void)ldc;
    (void)exec_mode;
    return -1;
}

int ozaki_cpu_sme_neon_sgemm_ex(int order, int trans_a, int trans_b, int m, int n, int k,
                                float alpha, const float *a, int lda,
                                const float *b, int ldb, float beta, float *c, int ldc,
                                ozaki_sme_exec_mode_t exec_mode)
{
    (void)exec_mode;
    if ((order != OZAKI_CPU_ROW_MAJOR && order != OZAKI_CPU_COL_MAJOR) ||
        (trans_a != OZAKI_CPU_NO_TRANS && trans_a != OZAKI_CPU_TRANS) ||
        (trans_b != OZAKI_CPU_NO_TRANS && trans_b != OZAKI_CPU_TRANS) ||
        m < 0 || n < 0 || k < 0) {
        return -1;
    }
    if (m == 0 || n == 0) return 0;
    const bool c_row = (order == OZAKI_CPU_ROW_MAJOR);
    if (!c || ldc < (c_row ? n : m)) return -1;
    if (k == 0 || alpha == 0.0f) {
        if (beta == 1.0f) return 0;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                const size_t idx = c_row ? ((size_t)i * (size_t)ldc + (size_t)j)
                                         : ((size_t)j * (size_t)ldc + (size_t)i);
                c[idx] = (beta == 0.0f) ? 0.0f : (beta * c[idx]);
            }
        }
        return 0;
    }
    const bool a_row = (c_row == (trans_a == OZAKI_CPU_NO_TRANS));
    const bool b_row = (c_row == (trans_b == OZAKI_CPU_NO_TRANS));
    if (!a || !b || lda < (a_row ? k : m) || ldb < (b_row ? n : k)) return -1;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float acc = 0.0f;
            for (int p = 0; p < k; ++p) {
                const size_t ai = a_row ? ((size_t)i * (size_t)lda + (size_t)p)
                                        : ((size_t)p * (size_t)lda + (size_t)i);
                const size_t bi = b_row ? ((size_t)p * (size_t)ldb + (size_t)j)
                                        : ((size_t)j * (size_t)ldb + (size_t)p);
                acc = fmaf(a[ai], b[bi], acc);
            }
            const size_t ci = c_row ? ((size_t)i * (size_t)ldc + (size_t)j)
                                    : ((size_t)j * (size_t)ldc + (size_t)i);
            c[ci] = (beta == 0.0f) ? (alpha * acc)
                                   : ((beta == 1.0f) ? (alpha * acc + c[ci])
                                                     : (alpha * acc + beta * c[ci]));
        }
    }
    return 0;
}

#endif

int ozaki_cpu_sme_neon_dgemm(int order, int trans_a, int trans_b, int m, int n, int k,
                             double alpha, const double *a, int lda,
                             const double *b, int ldb, double beta, double *c, int ldc)
{
    return ozaki_cpu_sme_neon_dgemm_ex(order, trans_a, trans_b, m, n, k,
                                       alpha, a, lda, b, ldb, beta, c, ldc,
                                       OZAKI_SME_EXEC_DEFAULT);
}

int ozaki_cpu_sme_neon_sgemm(int order, int trans_a, int trans_b, int m, int n, int k,
                             float alpha, const float *a, int lda,
                             const float *b, int ldb, float beta, float *c, int ldc)
{
    return ozaki_cpu_sme_neon_sgemm_ex(order, trans_a, trans_b, m, n, k,
                                       alpha, a, lda, b, ldb, beta, c, ldc,
                                       OZAKI_SME_EXEC_DEFAULT);
}
