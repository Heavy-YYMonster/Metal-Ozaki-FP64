#ifndef OZAKI_SME_ZPANEL_H
#define OZAKI_SME_ZPANEL_H

#include "ozaki_zgemm.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Guarded complex panel updates. Nonzero status leaves the output
 * available for the caller's full precision update. */
int ozaki_sme_neon_zgetrf_panel_fp32_guarded(
    int m, int n, ozaki_complex64_t *A, int lda, int *ipiv);
int ozaki_sme_neon_zpotrf_lower_fp32_guarded(
    int n, ozaki_complex64_t *A, int lda);
int ozaki_sme_neon_zherk_lower_fp32_guarded(
    int n, int k, double alpha, const ozaki_complex64_t *A, int lda,
    double beta, ozaki_complex64_t *C, int ldc);
int ozaki_sme_neon_ztrsm_right_lower_conjtrans_fp32_guarded(
    int m, int n, const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *B, int ldb);

#ifdef __cplusplus
}
#endif
#endif
