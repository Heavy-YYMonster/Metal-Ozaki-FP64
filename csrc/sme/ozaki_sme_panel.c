#include "ozaki_sme_real.h"
#include "../ozaki_fp32_panel.h"

_Static_assert(SME_LEFT_TRSM_BLOCK <= OZAKI_FP32_PANEL_LEAF &&
               SME_RIGHT_TRSM_BLOCK <= OZAKI_FP32_PANEL_LEAF &&
               SME_SYRK_LEAF <= OZAKI_FP32_PANEL_LEAF,
               "FP32 panel block exceeds leaf scratch");

/* Real FP32 panels. Guard the scale, pivots and output before committing
 * either the result or the pivot array to the caller. */
#if OZAKI_SME_HAVE_GCD_NEON

/* The bound keeps the power-of-two scale and its inverse finite and nonzero. */
enum {
    SME_FP32_MAX_RANGE_BITS = 96,
    SME_FP32_MAX_ABS_EXP = 1000
};

static const float SME_FP32_PIVOT_MIN = 1e-24f;
static const float SME_FP32_PIVOT_MAX = 1e24f;

static void panel_columns(int m, int n, ozaki_sme_team_fn worker, void *ctx) {
    if ((size_t)m * n >= 65536 && n >= 16) {
        sme_apply_panel(SME_ALL_TEAM_MAX, worker, ctx);
    } else {
        worker(0, 1, ctx);
    }
}

/* Rectangular LU uses contiguous ranges. Balance the triangular Cholesky
 * work by assigning columns cyclically, with a separate reduction per column. */
typedef struct { int first, end, step; } panel_columns_t;

static panel_columns_t panel_partition(int n, bool lower, int tid, int nt) {
    if (lower) return (panel_columns_t){tid, n, nt};
    const sme_range r = sme_partition(n, tid, nt);
    return (panel_columns_t){(int)r.first, (int)r.end, 1};
}

typedef struct {
    const double *src;
    size_t src_ld;
    float *dst;
    size_t dst_ld;
    int m;
    int n;
    double scale_down;
    bool lower_only;
} panel_input;

typedef struct {
    double max_abs, min_nz;
    bool bad;
} panel_range;

typedef struct {
    const panel_input *input;
    panel_range ranges[SME_ALL_TEAM_MAX];
} panel_scan;

static void merge_range(panel_range *dst, panel_range src) {
    if (src.max_abs > dst->max_abs) dst->max_abs = src.max_abs;
    if (src.min_nz < dst->min_nz) dst->min_nz = src.min_nz;
    if (src.bad) dst->bad = true;
}

/* LU can speculatively pack with the sampled scale during the full scan.
 * Keep both choices constant in the vector loop. Cholesky never packs here. */
static inline panel_range scan_columns(
    const panel_input *in, int c0, int c1, bool lower_only, bool pack) {
    const int m = in->m;
    const uint64x2_t vexp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    const float64x2_t vscale = vdupq_n_f64(in->scale_down);
    const float64x2_t vdbl_max = vdupq_n_f64(DBL_MAX);
    float64x2_t vmax0 = vdupq_n_f64(0.0);
    float64x2_t vmax1 = vdupq_n_f64(0.0);
    float64x2_t vmin0 = vdbl_max;
    float64x2_t vmin1 = vdbl_max;
    uint64x2_t vbad = vdupq_n_u64(0);
    double smax = 0.0;
    double smin = DBL_MAX;
    bool bad = false;

    for (int c = c0; c < c1; ++c) {
        const double *col = in->src + (size_t)c * in->src_ld;
        float *dst = pack ? in->dst + (size_t)c * in->dst_ld : NULL;
        int r = lower_only ? c : 0;
        if (lower_only && (!isfinite(col[c]) || !(col[c] > 0.0))) bad = true;
        for (; r + 3 < m; r += 4) {
            const float64x2_t x0 = vld1q_f64(col + r);
            const float64x2_t x1 = vld1q_f64(col + r + 2);
            const uint64x2_t e0 = vandq_u64(vreinterpretq_u64_f64(x0), vexp_mask);
            const uint64x2_t e1 = vandq_u64(vreinterpretq_u64_f64(x1), vexp_mask);
            vbad = vorrq_u64(vbad, vorrq_u64(vceqq_u64(e0, vexp_mask), vceqq_u64(e1, vexp_mask)));
            const float64x2_t a0 = vabsq_f64(x0);
            const float64x2_t a1 = vabsq_f64(x1);
            vmax0 = vmaxnmq_f64(vmax0, a0);
            vmax1 = vmaxnmq_f64(vmax1, a1);
            const float64x2_t nz0 = vbslq_f64(vceqzq_f64(a0), vdbl_max, a0);
            const float64x2_t nz1 = vbslq_f64(vceqzq_f64(a1), vdbl_max, a1);
            vmin0 = vminnmq_f64(vmin0, nz0);
            vmin1 = vminnmq_f64(vmin1, nz1);
            if (pack) {
                vst1q_f32(dst + r, vcombine_f32(vcvt_f32_f64(vmulq_f64(x0, vscale)),
                                               vcvt_f32_f64(vmulq_f64(x1, vscale))));
            }
        }
        for (; r < m; ++r) {
            const double v = col[r];
            if (!isfinite(v)) {
                bad = true;
                if (pack) dst[r] = 0.0f;
            } else {
                const double av = fabs(v);
                if (av > smax) smax = av;
                if (av > 0.0 && av < smin) smin = av;
                if (pack) dst[r] = (float)(v * in->scale_down);
            }
        }
    }

    if ((vgetq_lane_u64(vbad, 0) | vgetq_lane_u64(vbad, 1)) != 0ULL) bad = true;
    const double vm = vmaxnmvq_f64(vmaxnmq_f64(vmax0, vmax1));
    const double vn = vminnmvq_f64(vminnmq_f64(vmin0, vmin1));
    if (vm > smax) smax = vm;
    if (vn < smin) smin = vn;
    return (panel_range){smax, smin, bad};
}

static void fp64_scan_worker(int tid, int nt, void *opaque) {
    panel_scan *scan = opaque;
    const panel_input *in = scan->input;
    const panel_columns_t cols = panel_partition(in->n, in->lower_only, tid, nt);
    panel_range result = {0, DBL_MAX, false};
    if (in->lower_only) {
        for (int c = cols.first; c < cols.end; c += cols.step) {
            merge_range(&result, scan_columns(in, c, c + 1, true, false));
        }
    } else if (in->dst) {
        result = scan_columns(in, cols.first, cols.end, false, true);
    } else {
        result = scan_columns(in, cols.first, cols.end, false, false);
    }
    scan->ranges[tid] = result;
}

static bool panel_exponent(const panel_input *in, int *exp_max) {
    panel_scan scan = {.input = in};
    for (int i = 0; i < SME_ALL_TEAM_MAX; ++i) scan.ranges[i].min_nz = DBL_MAX;
    panel_columns(in->m, in->n, fp64_scan_worker, &scan);

    panel_range range = {0, DBL_MAX, false};
    for (int i = 0; i < SME_ALL_TEAM_MAX; ++i) merge_range(&range, scan.ranges[i]);
    if (range.bad || !(range.max_abs > 0.0) || !isfinite(range.max_abs) ||
        !(range.min_nz > 0.0) || range.min_nz > range.max_abs) return false;
    int exp_min;
    (void)frexp(range.max_abs, exp_max);
    (void)frexp(range.min_nz, &exp_min);
    return *exp_max >= -SME_FP32_MAX_ABS_EXP && *exp_max <= SME_FP32_MAX_ABS_EXP &&
           *exp_max - exp_min <= SME_FP32_MAX_RANGE_BITS;
}

static void pack_f64_to_f32_col(
    const double *src_col, float *dst_col, int r_start, int m, double scale_down) {
    const float64x2_t vs = vdupq_n_f64(scale_down);
    int r = r_start;
    for (; r + 7 < m; r += 8) {
        const float64x2_t d0 = vmulq_f64(vld1q_f64(src_col + r + 0), vs);
        const float64x2_t d1 = vmulq_f64(vld1q_f64(src_col + r + 2), vs);
        const float64x2_t d2 = vmulq_f64(vld1q_f64(src_col + r + 4), vs);
        const float64x2_t d3 = vmulq_f64(vld1q_f64(src_col + r + 6), vs);
        vst1q_f32(dst_col + r + 0, vcombine_f32(vcvt_f32_f64(d0), vcvt_f32_f64(d1)));
        vst1q_f32(dst_col + r + 4, vcombine_f32(vcvt_f32_f64(d2), vcvt_f32_f64(d3)));
    }
    for (; r + 3 < m; r += 4) {
        const float64x2_t d0 = vmulq_f64(vld1q_f64(src_col + r + 0), vs);
        const float64x2_t d1 = vmulq_f64(vld1q_f64(src_col + r + 2), vs);
        vst1q_f32(dst_col + r, vcombine_f32(vcvt_f32_f64(d0), vcvt_f32_f64(d1)));
    }
    for (; r < m; ++r) {
        dst_col[r] = (float)(src_col[r] * scale_down);
    }
}

static void pack_f64_to_f32_worker(int tid, int nthreads, void *opaque) {
    const panel_input *in = opaque;
    const panel_columns_t cols = panel_partition(in->n, in->lower_only, tid, nthreads);
    for (int c = cols.first; c < cols.end; c += cols.step) {
        pack_f64_to_f32_col(in->src + (size_t)c * in->src_ld,
                            in->dst + (size_t)c * in->dst_ld,
                            in->lower_only ? c : 0, in->m, in->scale_down);
    }
}

typedef struct {
    const float *buf;
    size_t ld;
    int m;
    int n;
    bool lower_only; /* Cholesky: check i >= j and diag > 0; LU: check all and track U max */
    atomic_int bad;
    float max_scaled_abs[SME_ALL_TEAM_MAX];
} check_f32_out_ctx_t;

static void check_f32_out_col(
    const float *col, int c, int m, bool lower_only,
    float *out_max_scaled, bool *out_bad) {
    const uint32x4_t vexp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t vbad = vdupq_n_u32(0u);
    float32x4_t vmax = vdupq_n_f32(0.0f);
    float smax = 0.0f;
    bool bad = false;

    /* Only the lower Cholesky or upper LU factor will be scaled. The
     * remaining LU multipliers must be finite but never affect the bound. */
    if (lower_only && (!isfinite(col[c]) || !(col[c] > 0.0f))) bad = true;
    int r = lower_only ? c : 0;
    const int scaled_end = lower_only ? m : min_int(c + 1, m);
    for (; r + 3 < scaled_end; r += 4) {
        const float32x4_t v = vld1q_f32(col + r);
        const uint32x4_t e = vandq_u32(vreinterpretq_u32_f32(v), vexp_mask);
        vbad = vorrq_u32(vbad, vceqq_u32(e, vexp_mask));
        vmax = vmaxnmq_f32(vmax, vabsq_f32(v));
    }
    for (; r < scaled_end; ++r) {
        const float v = col[r];
        if (!isfinite(v)) bad = true;
        else if (fabsf(v) > smax) smax = fabsf(v);
    }
    for (; r + 3 < m; r += 4) {
        const float32x4_t v = vld1q_f32(col + r);
        const uint32x4_t e = vandq_u32(vreinterpretq_u32_f32(v), vexp_mask);
        vbad = vorrq_u32(vbad, vceqq_u32(e, vexp_mask));
    }
    for (; r < m; ++r) {
        if (!isfinite(col[r])) bad = true;
    }

    if ((vgetq_lane_u32(vbad, 0) | vgetq_lane_u32(vbad, 1) |
         vgetq_lane_u32(vbad, 2) | vgetq_lane_u32(vbad, 3)) != 0u) {
        bad = true;
    }
    const float vm = vmaxnmvq_f32(vmax);
    if (vm > smax) smax = vm;
    *out_max_scaled = smax;
    *out_bad = bad;
}

static void check_f32_out_worker(int tid, int nthreads, void *opaque) {
    check_f32_out_ctx_t *ctx = (check_f32_out_ctx_t *)opaque;
    float best = 0.0f;
    bool bad = false;
    const panel_columns_t cols = panel_partition(ctx->n, ctx->lower_only, tid, nthreads);
    for (int c = cols.first; c < cols.end; c += cols.step) {
        float cm;
        bool cb;
        check_f32_out_col(ctx->buf + (size_t)c * ctx->ld, c, ctx->m,
                          ctx->lower_only, &cm, &cb);
        if (cm > best) best = cm;
        if (cb) bad = true;
    }
    ctx->max_scaled_abs[tid] = best;
    if (bad) atomic_store_explicit(&ctx->bad, 1, memory_order_relaxed);
}

typedef struct {
    const float *src;
    size_t src_ld;
    double *dst;
    size_t dst_ld;
    int m;
    int n;
    double scale_up;
    bool lower_only; /* Cholesky: scale [c, m) only; LU: scale [0, min(c+1,m)), direct [min(c+1,m), m) */
} unpack_f32_to_f64_ctx_t;

static void unpack_f32_to_f64_scaled(
    const float *src_col, double *dst_col, int r0, int r1, double scale_up) {
    const float64x2_t vs = vdupq_n_f64(scale_up);
    int r = r0;
    for (; r + 7 < r1; r += 8) {
        const float32x4_t f0 = vld1q_f32(src_col + r + 0);
        const float32x4_t f1 = vld1q_f32(src_col + r + 4);
        vst1q_f64(dst_col + r + 0, vmulq_f64(vcvt_f64_f32(vget_low_f32(f0)), vs));
        vst1q_f64(dst_col + r + 2, vmulq_f64(vcvt_f64_f32(vget_high_f32(f0)), vs));
        vst1q_f64(dst_col + r + 4, vmulq_f64(vcvt_f64_f32(vget_low_f32(f1)), vs));
        vst1q_f64(dst_col + r + 6, vmulq_f64(vcvt_f64_f32(vget_high_f32(f1)), vs));
    }
    for (; r + 3 < r1; r += 4) {
        const float32x4_t f0 = vld1q_f32(src_col + r);
        vst1q_f64(dst_col + r + 0, vmulq_f64(vcvt_f64_f32(vget_low_f32(f0)), vs));
        vst1q_f64(dst_col + r + 2, vmulq_f64(vcvt_f64_f32(vget_high_f32(f0)), vs));
    }
    for (; r < r1; ++r) {
        dst_col[r] = (double)src_col[r] * scale_up;
    }
}

static void unpack_f32_to_f64_direct(
    const float *src_col, double *dst_col, int r0, int r1) {
    int r = r0;
    for (; r + 7 < r1; r += 8) {
        const float32x4_t f0 = vld1q_f32(src_col + r + 0);
        const float32x4_t f1 = vld1q_f32(src_col + r + 4);
        vst1q_f64(dst_col + r + 0, vcvt_f64_f32(vget_low_f32(f0)));
        vst1q_f64(dst_col + r + 2, vcvt_f64_f32(vget_high_f32(f0)));
        vst1q_f64(dst_col + r + 4, vcvt_f64_f32(vget_low_f32(f1)));
        vst1q_f64(dst_col + r + 6, vcvt_f64_f32(vget_high_f32(f1)));
    }
    for (; r + 3 < r1; r += 4) {
        const float32x4_t f0 = vld1q_f32(src_col + r);
        vst1q_f64(dst_col + r + 0, vcvt_f64_f32(vget_low_f32(f0)));
        vst1q_f64(dst_col + r + 2, vcvt_f64_f32(vget_high_f32(f0)));
    }
    for (; r < r1; ++r) {
        dst_col[r] = (double)src_col[r];
    }
}

static void unpack_f32_to_f64_worker(int tid, int nthreads, void *opaque) {
    const unpack_f32_to_f64_ctx_t *ctx = (const unpack_f32_to_f64_ctx_t *)opaque;
    const panel_columns_t cols = panel_partition(ctx->n, ctx->lower_only, tid, nthreads);
    for (int c = cols.first; c < cols.end; c += cols.step) {
        const float *sc = ctx->src + (size_t)c * ctx->src_ld;
        double *dc = ctx->dst + (size_t)c * ctx->dst_ld;
        const int first = ctx->lower_only ? c : 0;
        const int end = ctx->lower_only ? ctx->m : min_int(c + 1, ctx->m);
        unpack_f32_to_f64_scaled(sc, dc, first, end, ctx->scale_up);
        if (end < ctx->m) unpack_f32_to_f64_direct(sc, dc, end, ctx->m);
    }
}

/* FP32 panel LU. */

static void strsm_left_lower_unit_leaf_neon(
    int m, int n, const float *L, int ldl, float *B, int ldb) {
    float lp[SME_LEFT_TRSM_BLOCK * SME_LEFT_TRSM_BLOCK];
    for (int k = 0; k < m; ++k) {
        const float *lk = L + (size_t)k * (size_t)ldl;
        float *dst = lp + (size_t)k * (size_t)m;
        for (int i = k + 1; i < m; ++i) dst[i] = lk[i];
    }
    const size_t ldb_sz = (size_t)ldb;
    const size_t n_sz = (size_t)n;
    const float *packed = lp;
    sme_each_range(n_sz, n >= 256, SME_PANEL_TEAM, ^(size_t c0, size_t c1) {
        ozaki_panel_strsm_left(m, c0, c1, packed, B, ldb_sz);
    });
}

static int strsm_left_lower_unit_rec(
    int m, int n, const float *L, int ldl, float *B, int ldb) {
    if (m <= SME_LEFT_TRSM_BLOCK) {
        strsm_left_lower_unit_leaf_neon(m, n, L, ldl, B, ldb);
        return 0;
    }
    const int m1 = split_half_aligned(m, SME_LEFT_TRSM_BLOCK);
    const int m2 = m - m1;
    int rc = strsm_left_lower_unit_rec(m1, n, L, ldl, B, ldb);
    if (rc != 0) return rc;
    const float *L21 = L + (size_t)m1;
    float *B2 = B + (size_t)m1;
    rc = ozaki_cpu_sme_neon_sgemm(
        OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
        m2, n, m1, -1.0f, L21, ldl, B, ldb, 1.0f, B2, ldb);
    if (rc != 0) return rc;
    return strsm_left_lower_unit_rec(
        m2, n, L + (size_t)m1 * (size_t)ldl + (size_t)m1, ldl, B2, ldb);
}

/* Scan column cj[start..end) for argmax |cj[r]| with lowest-index tie-breaking
 * and NaN awareness. */
static void sgetrf_scale_and_rank1_rows(
    float *buf, size_t ld, int j, int jb_end, float inv_diag,
    const float *u_row, int r0, int r1) {
    if (r0 >= r1) return;
    float *cj = buf + (size_t)j * ld;
    const int rem_cols = jb_end - (j + 1);
    float *cols[7];
    float32x4_t vu[7];
    float su[7];
    int active = 0;
    for (int c = 0; c < rem_cols; ++c) {
        const float s = u_row[c];
        if (s != 0.0f) {
            cols[active] = buf + (size_t)(j + 1 + c) * ld;
            su[active] = s;
            vu[active] = vdupq_n_f32(s);
            ++active;
        }
    }
    const float32x4_t vinv = vdupq_n_f32(inv_diag);
    int r = r0;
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
    for (; r < r1; ++r) {
        const float lv = cj[r] * inv_diag;
        cj[r] = lv;
        for (int a = 0; a < active; ++a) {
            cols[a][r] -= lv * su[a];
        }
    }
}

static inline void sgetrf_finish_block(
    float *buf, size_t ld, int n, int jb0, int kb,
    const int *ipiv, int tid, int nt) {
    const int jb_end = jb0 + kb;
    const sme_lu_columns cols = sme_lu_partition(n, jb0, jb_end, tid, nt);
    for (size_t c = cols.left.first; c < cols.left.end; ++c) {
        sme_lu_pivot_column(buf + c * ld, NULL, sizeof(*buf), jb0, jb_end, ipiv);
    }
    for (size_t c = cols.right.first; c < cols.right.end; ++c) {
        float *col = buf + c * ld;
        sme_lu_pivot_column(col, NULL, sizeof(*col), jb0, jb_end, ipiv);
        float *ucol = col + jb0;
        for (int k = 0; k < kb; ++k) {
            const float sk = ucol[k];
            if (sk == 0.0f) continue;
            const float *lk = buf + (size_t)(jb0 + k) * ld + jb0;
            for (int i = k + 1; i < kb; ++i) {
                ucol[i] -= lk[i] * sk;
            }
        }
    }
}

typedef struct {
    float *buf;
    size_t ld;
    int m;
    int n;
    int k_min;
    int *ipiv;
    int rejected;
    bool completed;
    float cur_inv_diag;
    float cur_u[8];
    float local_max[SME_PANEL_TEAM_MAX];
    int local_piv[SME_PANEL_TEAM_MAX];
    bool local_nan[SME_PANEL_TEAM_MAX];
    sme_team_barrier_t bar;
} sgetrf_leaf_team_ctx_t;

static void sgetrf_leaf_team_worker(int tid, int nthreads, void *opaque) {
    sgetrf_leaf_team_ctx_t *ctx = (sgetrf_leaf_team_ctx_t *)opaque;
    if (nthreads != ctx->bar.nthreads) return;
    float *buf = ctx->buf;
    const size_t ld = ctx->ld;
    const int m = ctx->m;
    const int n = ctx->n;
    const int k_min = ctx->k_min;
    int *ipiv = ctx->ipiv;

    const int r0 = (tid == 0) ? 0 : (((m * tid) / nthreads) & ~3);
    const int r1 = (tid == nthreads - 1) ? m : (((m * (tid + 1)) / nthreads) & ~3);
    int local_sense = 0;

    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = min_int(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        for (int j = jb0; j < jb_end; ++j) {
            const float *cj = buf + (size_t)j * ld;
            const int sr = (r0 > j) ? r0 : j;
            ozaki_panel_isamax(cj, sr, r1, &ctx->local_max[tid],
                                  &ctx->local_piv[tid], &ctx->local_nan[tid]);

            sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);

            if (tid == 0) {
                bool any_nan = false;
                int piv = j;
                float max_abs = fabsf(cj[j]);
                if (!isfinite(cj[j])) any_nan = true;
                for (int t = 0; t < nthreads; ++t) {
                    if (ctx->local_nan[t]) any_nan = true;
                    if (!any_nan && ctx->local_piv[t] >= 0 && ctx->local_max[t] > max_abs) {
                        max_abs = ctx->local_max[t];
                        piv = ctx->local_piv[t];
                    }
                }
                if (any_nan) {
                    ctx->rejected = 1;
                } else {
                    ipiv[j] = piv;
                    sme_lu_swap_rows(buf, NULL, ld, sizeof(*buf), jb0, jb_end, j, piv);
                    const float diag = buf[(size_t)j * ld + (size_t)j];
                    const float ad = fabsf(diag);
                    if (!isfinite(diag) || !(ad >= SME_FP32_PIVOT_MIN && ad <= SME_FP32_PIVOT_MAX)) {
                        ctx->rejected = 1;
                    } else {
                        ctx->cur_inv_diag = 1.0f / diag;
                        for (int c = j + 1; c < jb_end; ++c) {
                            ctx->cur_u[c - (j + 1)] = buf[(size_t)c * ld + (size_t)j];
                        }
                    }
                }
            }

            sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);
            if (ctx->rejected) {
                if (tid == 0) ctx->completed = true;
                return;
            }

            if (j + 1 < m) {
                const int ur0 = (r0 > j + 1) ? r0 : (j + 1);
                sgetrf_scale_and_rank1_rows(buf, ld, j, jb_end, ctx->cur_inv_diag,
                                            ctx->cur_u, ur0, r1);
            }
        }
        /* Single barrier after mini-panel j-loop: within the loop each worker's
         * isamax(j+1) reads only its own [r0, r1) rows just written by scale+rank1(j). */
        sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);

        sgetrf_finish_block(buf, ld, n, jb0, kb, ipiv, tid, nthreads);

        sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);

        if (jb_end < n && jb_end < m) {
            const int tr0 = (r0 > jb_end) ? r0 : jb_end;
            ozaki_panel_sgetrf_update(buf, ld, jb0, kb, jb_end, n, tr0, r1, 0);
            sme_team_barrier_wait(&ctx->bar, &local_sense, nthreads);
        }
    }
    if (tid == 0) ctx->completed = true;
}

static int sgetrf_panel_leaf_guarded(int m, int n, float *buf, size_t ld, int *ipiv) {
    const int k_min = min_int(m, n);
    if (m >= 1024 && k_min >= 8 && ozaki_cpu_sme_neon_available()) {
        const int team_n = sme_panel_threads();
        if (team_n >= 2) {
            sgetrf_leaf_team_ctx_t ctx;
            memset(&ctx, 0, sizeof(ctx));
            ctx.buf = buf;
            ctx.ld = ld;
            ctx.m = m;
            ctx.n = n;
            ctx.k_min = k_min;
            ctx.ipiv = ipiv;
            sme_team_barrier_init(&ctx.bar, team_n);
            if (ozaki_sme_run_team(team_n, sgetrf_leaf_team_worker, &ctx) == 0 && ctx.completed) {
                return ctx.rejected ? 1 : 0;
            }
        }
    }

    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = min_int(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        for (int j = jb0; j < jb_end; ++j) {
            float *cj = buf + (size_t)j * ld;
            float max_abs = 0.0f;
            int piv = j;
            bool has_nan = false;
            ozaki_panel_isamax(cj, j, m, &max_abs, &piv, &has_nan);
            if (has_nan || piv < 0) return 1;
            ipiv[j] = piv;
            sme_lu_swap_rows(buf, NULL, ld, sizeof(*buf), jb0, jb_end, j, piv);
            const float diag = cj[j];
            const float ad = fabsf(diag);
            if (!isfinite(diag) || !(ad >= SME_FP32_PIVOT_MIN && ad <= SME_FP32_PIVOT_MAX)) {
                return 1;
            }
            if (j + 1 >= m) continue;
            float u_row[8];
            for (int c = j + 1; c < jb_end; ++c) {
                u_row[c - (j + 1)] = buf[(size_t)c * ld + (size_t)j];
            }
            sgetrf_scale_and_rank1_rows(buf, ld, j, jb_end, 1.0f / diag, u_row, j + 1, m);
        }

        sgetrf_finish_block(buf, ld, n, jb0, kb, ipiv, 0, 1);
        if (jb_end < n && jb_end < m) {
            ozaki_panel_sgetrf_update(buf, ld, jb0, kb, jb_end, n, jb_end, m, 0);
        }
    }
    return 0;
}

static int sgetrf_panel_rec_guarded(int m, int n, float *A, int lda, int *ipiv) {
    const int k_min = min_int(m, n);
    if (k_min <= SME_GETRF_PANEL_BLOCK) {
        return sgetrf_panel_leaf_guarded(m, n, A, (size_t)lda, ipiv);
    }
    const int n1 = split_half_aligned(k_min, SME_GETRF_PANEL_BLOCK);
    const int n2 = n - n1;
    const int rc1 = sgetrf_panel_rec_guarded(m, n1, A, lda, ipiv);
    if (rc1 != 0) return 1;

    float *right = A + (size_t)n1 * (size_t)lda;
    real_laswp(n2, right, lda, 0, n1, ipiv, sizeof(float));
    if (strsm_left_lower_unit_rec(n1, n2, A, lda, right, lda) != 0) return 1;

    const int m2 = m - n1;
    if (ozaki_cpu_sme_neon_sgemm(
            OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
            m2, n2, n1, -1.0f, A + (size_t)n1, lda, right, lda,
            1.0f, right + (size_t)n1, lda) != 0) {
        return 1;
    }

    const int rc2 = sgetrf_panel_rec_guarded(m2, n2, right + (size_t)n1, lda, ipiv + n1);
    if (rc2 != 0) return 1;

    const int k2 = min_int(m2, n2);
    for (int i = 0; i < k2; ++i) {
        ipiv[n1 + i] += n1;
    }
    real_laswp(n1, A, lda, n1, n1 + k2, ipiv, sizeof(float));
    return 0;
}

/* FP32 panel Cholesky. */

static int strsm_right_lower_trans_leaf_f32(
    int m, int n, const float *L, int ldl, float *B, int ldb) {
    float inv_diag[SME_RIGHT_TRSM_BLOCK];
    float lp[SME_RIGHT_TRSM_BLOCK * SME_RIGHT_TRSM_BLOCK];
    for (int k = 0; k < n; ++k) {
        const float *lk = L + (size_t)k * (size_t)ldl;
        const float dk = lk[k];
        if (!isfinite(dk) || !(dk >= SME_FP32_PIVOT_MIN && dk <= SME_FP32_PIVOT_MAX)) {
            return 1;
        }
        inv_diag[k] = 1.0f / dk;
        float *dst = lp + (size_t)k * (size_t)n;
        for (int j = k + 1; j < n; ++j) dst[j] = lk[j];
    }
    const size_t ldb_sz = (size_t)ldb;
    const size_t m_sz = (size_t)m;
    const size_t ntiles = (m_sz + 63u) / 64u;
    const float *diag = inv_diag;
    const float *packed = lp;
    sme_each_range(ntiles, m >= 512 && ntiles > 4, SME_PANEL_TEAM, ^(size_t t0, size_t t1) {
        ozaki_panel_strsm_right(m_sz, n, t0, t1, diag, packed, B, ldb_sz);
    });
    return 0;
}

static int strsm_right_lower_trans_rec_f32(
    int m, int n, const float *L, int ldl, float *B, int ldb) {
    if (n <= SME_RIGHT_TRSM_BLOCK) {
        return strsm_right_lower_trans_leaf_f32(m, n, L, ldl, B, ldb);
    }
    const int n1 = split_half_aligned(n, SME_RIGHT_TRSM_BLOCK);
    const int n2 = n - n1;
    if (strsm_right_lower_trans_rec_f32(m, n1, L, ldl, B, ldb) != 0) return 1;
    float *B2 = B + (size_t)n1 * (size_t)ldb;
    if (ozaki_cpu_sme_neon_sgemm(
            OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS,
            m, n2, n1, -1.0f, B, ldb, L + (size_t)n1, ldl, 1.0f, B2, ldb) != 0) {
        return 1;
    }
    return strsm_right_lower_trans_rec_f32(
        m, n2, L + (size_t)n1 * (size_t)ldl + (size_t)n1, ldl, B2, ldb);
}

static int spotrf_lower_leaf_guarded(int n, float *A, int lda) {
    float buf[SME_POTRF_LEAF][SME_POTRF_LEAF];
    const size_t lda_sz = (size_t)lda;
    for (int j = 0; j < n; ++j) {
        const float *col = A + (size_t)j * lda_sz;
        memcpy(&buf[j][j], col + j, (size_t)(n - j) * sizeof(float));
    }
    for (int j = 0; j < n; ++j) {
        const float diag = buf[j][j];
        if (!isfinite(diag) || !(diag >= SME_FP32_PIVOT_MIN && diag <= SME_FP32_PIVOT_MAX)) {
            return 1;
        }
        const float ljj = sqrtf(diag);
        if (!isfinite(ljj) || !(ljj >= SME_FP32_PIVOT_MIN && ljj <= SME_FP32_PIVOT_MAX)) {
            return 1;
        }
        buf[j][j] = ljj;
        const float inv = 1.0f / ljj;
        const float32x4_t vinv = vdupq_n_f32(inv);
        int i = j + 1;
        for (; i + 3 < n; i += 4) {
            vst1q_f32(&buf[j][i], vmulq_f32(vld1q_f32(&buf[j][i]), vinv));
        }
        for (; i < n; ++i) buf[j][i] *= inv;

        const float *lj = buf[j];
        for (int c = j + 1; c < n; ++c) {
            const float s = lj[c];
            if (s == 0.0f) continue;
            const float32x4_t vs = vdupq_n_f32(s);
            float *col_c = buf[c];
            int r = c;
            for (; r + 7 < n; r += 8) {
                vst1q_f32(col_c + r,     vfmsq_f32(vld1q_f32(col_c + r),     vs, vld1q_f32(lj + r)));
                vst1q_f32(col_c + r + 4, vfmsq_f32(vld1q_f32(col_c + r + 4), vs, vld1q_f32(lj + r + 4)));
            }
            for (; r + 3 < n; r += 4) {
                vst1q_f32(col_c + r, vfmsq_f32(vld1q_f32(col_c + r), vs, vld1q_f32(lj + r)));
            }
            for (; r < n; ++r) col_c[r] -= s * lj[r];
        }
    }
    for (int j = 0; j < n; ++j) {
        float *col = A + (size_t)j * lda_sz;
        memcpy(col + j, &buf[j][j], (size_t)(n - j) * sizeof(float));
    }
    return 0;
}

static int ssyrk_offdiag_rec(int n, int k, const float *A, int lda, float *C, int ldc) {
    if (n <= SME_SYRK_LEAF) return 0;
    const int n1 = split_half_aligned(n, SME_SYRK_LEAF);
    const int n2 = n - n1;
    if (ssyrk_offdiag_rec(n1, k, A, lda, C, ldc) != 0) return 1;
    if (ozaki_cpu_sme_neon_sgemm(
            OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS,
            n2, n1, k, -1.0f, A + (size_t)n1, lda, A, lda,
            1.0f, C + (size_t)n1, ldc) != 0) {
        return 1;
    }
    return ssyrk_offdiag_rec(n2, k, A + (size_t)n1, lda,
                             C + (size_t)n1 * (size_t)ldc + (size_t)n1, ldc);
}

static int ssyrk_lower_rec(int n, int k, const float *A, int lda, float *C, int ldc) {
    const size_t ndiags = ((size_t)n + SME_SYRK_LEAF - 1) / SME_SYRK_LEAF;
    sme_each_diag(ndiags, ndiags >= 2 && k >= 32, true, ^(size_t d) {
        const int off = (int)(d * SME_SYRK_LEAF);
        const int size = min_int(SME_SYRK_LEAF, n - off);
        ozaki_panel_ssyrk_lower(size, k, A + off, lda, C + (size_t)off * ldc + off, ldc);
    });
    return ssyrk_offdiag_rec(n, k, A, lda, C, ldc);
}

static int spotrf_lower_rec_guarded(int n, float *A, int lda) {
    if (n <= SME_POTRF_LEAF) {
        return spotrf_lower_leaf_guarded(n, A, lda);
    }
    const int n1 = split_half_aligned(n, SME_POTRF_LEAF);
    const int n2 = n - n1;
    if (spotrf_lower_rec_guarded(n1, A, lda) != 0) return 1;
    float *A21 = A + (size_t)n1;
    if (strsm_right_lower_trans_rec_f32(n2, n1, A, lda, A21, lda) != 0) return 1;
    float *A22 = A + (size_t)n1 * (size_t)lda + (size_t)n1;
    if (ssyrk_lower_rec(n2, n1, A21, lda, A22, lda) != 0) return 1;
    return spotrf_lower_rec_guarded(n2, A22, lda);
}

/* Public guarded FP32 panel entry points. */
enum { MAX_PANEL_FLOATS = 48u * 1024u * 1024u }; /* 192 MiB including column padding */

/* LU scales U only. Cholesky unscales the lower triangle by sqrt(scale).
 * The output scan must finish successfully before we touch any column. */
static int commit_panel(int m, int n, double *A, size_t lda, const float *buf, size_t ld,
                        double scale, bool chol) {
    check_f32_out_ctx_t check = {
        .buf = buf, .ld = ld, .m = m, .n = n, .lower_only = chol,
    };
    atomic_init(&check.bad, 0);
    panel_columns(m, n, check_f32_out_worker, &check);
    if (atomic_load_explicit(&check.bad, memory_order_relaxed)) return 1;
    for (int i = 0; i < SME_ALL_TEAM_MAX; ++i) {
        if (!isfinite((double)check.max_scaled_abs[i] * scale)) return 1;
    }
    unpack_f32_to_f64_ctx_t unpack = {buf, ld, A, lda, m, n, scale, chol};
    panel_columns(m, n, unpack_f32_to_f64_worker, &unpack);
    return 0;
}

int ozaki_sme_neon_dgetrf_panel_fp32_guarded(
    int m, int n, double *A, int lda, int *ipiv) {
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    const int k_min = min_int(m, n);
    if (!sme_getrf_valid(m, n, A, lda, sizeof(*A), ipiv)) return -1;

    const size_t ld_f32 = sme_panel_ld(m, sizeof(float));
    if ((size_t)n > MAX_PANEL_FLOATS / ld_f32) return 1;
    const size_t double_elems = (ld_f32 * (size_t)n + 1u) / 2u;

    /* Estimate an exponent from 64 samples to fuse the scan with packing.
     * If it is inaccurate, repack using the validated full-panel maximum. */
    double sample_max = 0.0;
    const int nsamples = 64;
    for (int s = 0; s < nsamples; ++s) {
        const int r = (int)(((size_t)s * (size_t)m) / (size_t)nsamples);
        const int c = (int)(((size_t)s * (size_t)n) / (size_t)nsamples);
        const double v = A[(size_t)c * (size_t)lda + (size_t)r];
        if (!isfinite(v)) return 1;
        const double av = fabs(v);
        if (av > sample_max) sample_max = av;
    }

    sme_cache *lease = NULL;
    double *raw_buf = sme_borrow(SME_PANEL, double_elems, &lease);
    if (!raw_buf) return 1;
    float *buf = (float *)raw_buf;

    int rc = 1;
    int ipiv_stack[4096];
    int *ipiv_tmp = ipiv_stack;

    int exp_est, exp_max;
    (void)frexp(sample_max, &exp_est);
    const bool fuse = sample_max > 0.0 && exp_est >= -SME_FP32_MAX_ABS_EXP &&
                      exp_est <= SME_FP32_MAX_ABS_EXP;
    panel_input in = {A, (size_t)lda, fuse ? buf : NULL, ld_f32, m, n,
                      fuse ? ldexp(1.0, -exp_est) : 1.0, false};
    if (!panel_exponent(&in, &exp_max)) goto done;

    const bool packed = fuse && exp_max >= exp_est - 16 && exp_max <= exp_est + 16;
    const int chosen_exp = packed ? exp_est : exp_max;
    const double scale_up = ldexp(1.0, chosen_exp);
    if (k_min > 4096) {
        ipiv_tmp = malloc((size_t)k_min * sizeof(*ipiv_tmp));
        if (!ipiv_tmp) goto done;
    }
    if (!packed) {
        in.dst = buf;
        in.scale_down = ldexp(1.0, -chosen_exp);
        panel_columns(m, n, pack_f64_to_f32_worker, &in);
    }

    rc = sgetrf_panel_rec_guarded(m, n, buf, (int)ld_f32, ipiv_tmp);
    if (!rc) rc = commit_panel(m, n, A, lda, buf, ld_f32, scale_up, false);
    if (!rc) memcpy(ipiv, ipiv_tmp, (size_t)k_min * sizeof(*ipiv));

done:
    if (ipiv_tmp != ipiv_stack) free(ipiv_tmp);
    sme_release(raw_buf, lease);
    return rc == 0 ? 0 : 1;
}

int ozaki_sme_neon_dpotrf_panel_fp32_guarded(int n, double *A, int lda) {
    if (n < 0) return -1;
    if (n == 0) return 0;
    size_t span;
    if (!sme_span(A, n, n, lda, sizeof(double), &span)) return -1;

    panel_input in = {A, (size_t)lda, NULL, 0, n, n, 1.0, true};
    int exp_max;
    if (!panel_exponent(&in, &exp_max)) return 1;
    const int k_half = (exp_max >= 0) ? (exp_max / 2) : -((-exp_max + 1) / 2);
    const double scale_down = ldexp(1.0, -2 * k_half);
    const double scale_up_l = ldexp(1.0, k_half);

    const size_t ld_f32 = sme_panel_ld(n, sizeof(float));
    if ((size_t)n > MAX_PANEL_FLOATS / ld_f32) return 1;
    const size_t double_elems = (ld_f32 * (size_t)n + 1u) / 2u;

    sme_cache *lease = NULL;
    double *raw_buf = sme_borrow(SME_PANEL, double_elems, &lease);
    if (!raw_buf) return 1;
    float *buf = (float *)raw_buf;

    in.dst = buf;
    in.dst_ld = ld_f32;
    in.scale_down = scale_down;
    panel_columns(n, n, pack_f64_to_f32_worker, &in);
    int rc = spotrf_lower_rec_guarded(n, buf, (int)ld_f32);
    if (!rc) rc = commit_panel(n, n, A, lda, buf, ld_f32, scale_up_l, true);

    sme_release(raw_buf, lease);
    return rc == 0 ? 0 : 1;
}

#else

int ozaki_sme_neon_dgetrf_panel_fp32_guarded(
    int m, int n, double *A, int lda, int *ipiv) {
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!sme_getrf_valid(m, n, A, lda, sizeof(*A), ipiv)) return -1;
    return 1;
}

int ozaki_sme_neon_dpotrf_panel_fp32_guarded(int n, double *A, int lda) {
    if (n < 0) return -1;
    if (n == 0) return 0;
    size_t span;
    if (!sme_span(A, n, n, lda, sizeof(double), &span)) return -1;
    return 1;
}

#endif
