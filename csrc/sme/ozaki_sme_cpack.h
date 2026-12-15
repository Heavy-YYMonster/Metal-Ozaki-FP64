#ifndef OZAKI_SME_CPACK_H
#define OZAKI_SME_CPACK_H

#include "ozaki_sme_complex.h"

enum {
    ZFP32_GETRF_PANEL_BLOCK  = 64,
    ZFP32_LEFT_TRSM_BLOCK    = 64,
    ZFP32_RIGHT_TRSM_BLOCK   = 64,
    ZFP32_POTRF_LEAF         = 64,
    ZFP32_HERK_LEAF          = 64,
    ZFP32_MAX_EXP_ABS        = 900,   /* covers 10^+-270 with 2^80 growth headroom in FP64 */
    ZFP32_MAX_CHOL_HALF_EXP  = 450,   /* 2 * 450 = 900 */
    ZFP32_MAX_RANGE_BITS     = 96
};

#define ZFP32_PIV_MIN 1e-24f
#define ZFP32_PIV_MAX 1e24f
#define ZFP32_OUT_MAX 1e24f

#if OZAKI_SME_HAVE_GCD_NEON
/* The pool uses its actual team width. GCD falls back to at most eight
 * logical partitions, balanced across columns (16 or 32) or tiles (4).
 * Its worker budget does not change the partition boundaries. */
static inline void zfp32_run_team(size_t count, size_t group, sme_team_block work) {
    if (sme_apply_team(SME_ALL_TEAM_MAX, work)) return;
    const int nt = min_int(8, (int)((count + group - 1) / group));
    ozaki_cpu_dispatch_owned((size_t)nt, ^(size_t t) {
        work((int)t, nt);
    });
}

static inline void zfp32_each_range(size_t count, size_t group, sme_range_block work) {
    zfp32_run_team(count, group, ^(int tid, int nt) {
        const sme_range r = sme_partition(count, tid, nt);
        if (r.first < r.end) work(r.first, r.end);
    });
}
#endif

static inline size_t zfp32_conflict_free_ld(int m) {
    size_t pld = ((size_t)m + 15u) & ~(size_t)15u;
    if (pld == 0u) pld = 16u;
    if ((pld & 255u) == 0u) pld += 16u;
    return pld;
}

__attribute__((visibility("hidden"))) int sme_plane_sgemm(
    int trans_a, int trans_b,
    int M, int N, int K,
    float alpha, const float *A, int lda,
    const float *B, int ldb,
    float beta, float *C, int ldc);
__attribute__((visibility("hidden"))) bool zfp32_sample_rect_exp(
    int m, int n, const ozaki_complex64_t *A, size_t lda,
    int exp_abs_lim, int *out_exp_est, bool *out_have_est);
__attribute__((visibility("hidden"))) bool zfp32_scan_and_pack_rect_fp64(
    int m, int n, const ozaki_complex64_t *A, int lda,
    double scale_down, float *Pr, float *Pi, size_t pld,
    double *out_max, double *out_min_nz);
__attribute__((visibility("hidden"))) bool zfp32_scan_lower_fp64(
    int n, const ozaki_complex64_t *A, int lda, bool check_hpd_diag,
    double *out_max, double *out_min_nz);
__attribute__((visibility("hidden"))) void zfp32_pack_rect_to_planar(
    int m, int n, const ozaki_complex64_t *A, int lda,
    double scale_down, float *Pr, float *Pi, size_t pld);
__attribute__((visibility("hidden"))) bool zfp32_check_planar(
    int m, int n, const float *Pr, const float *Pi, size_t pld,
    bool lower_only, bool check_u_limit, bool check_all_limit, float lim);
__attribute__((visibility("hidden"))) void zfp32_unpack_planar_to_fp64(
    int m, int n, const float *Pr, const float *Pi, size_t pld,
    double scale_up, bool is_lu_split, bool lower_only,
    ozaki_complex64_t *A, int lda);
__attribute__((visibility("hidden"))) void zfp32_pack_lower_to_planar(
    int n, const ozaki_complex64_t *A, int lda, double scale_down,
    float *Lr, float *Li, size_t pld);
__attribute__((visibility("hidden"))) int cgemm_sub_planar_fp32(
    int trans_a, int trans_b, bool conj_b,
    int M, int N, int K,
    const float *Ar, const float *Ai, int lda,
    const float *Br, const float *Bi, int ldb,
    float *Cr, float *Ci, int ldc);

#endif
