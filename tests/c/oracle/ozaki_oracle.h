#ifndef OZAKI_ORACLE_H
#define OZAKI_ORACLE_H

/* Test targets only. No reference or MPFR symbols in the production dylibs. */
#include "ozaki_zgemm.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    OZAKI_ENCODE_NATIVE_F64 = 0,
    OZAKI_ENCODE_U32_BITOPS = 1
} ozaki_encode_mode_t;

typedef enum {
    OZAKI_DIST_UNIFORM = 0, /* U[-1, 1) */
    OZAKI_DIST_PHI     = 1, /* (rand - 0.5) * exp(phi * randn) */
    OZAKI_DIST_CANCEL  = 2  /* Strong cancellation dot products */
} ozaki_dist_kind_t;

typedef struct {
    int8_t  *A_mod;     /* [s][M * K], row-major M x K */
    int8_t  *B_mod;     /* [s][N * K], stored N x K (NT-friendly) */
    uint8_t *C_rem;     /* [s][M * N], Euclidean residue in [0, m_t - 1] */
    int64_t *Z_exact_i64; /* Layer 2 exact scaled integer dot product if fits in i64 */
    int      Z_exact_overflow;
    double  *C_layer2;  /* Layer 2: D^-1 * Z_exact * E^-1 rounded to FP64 */
    double  *C_layer3;  /* Layer 3: CRT reconstructed result */
    int32_t *mu_A;      /* Row shift exponents for A (len M) */
    int32_t *nu_B;      /* Col shift exponents for B (len N) */
    int64_t  range_violations; /* Count of entries where 2*|Z_ij| >= M (if checked) */
    int      M;
    int      N;
    int      K;
    int      s;
} ozaki_trace_t;

typedef struct {
    double err_elem;           /* max_{(|A||B|)_ij > 0} |C_hat - C_ref| / (|A||B|)_ij */
    double err_norm;           /* ||C_hat - C_ref||_F / || |A||B| ||_F */
    double max_abs_err;
    uint64_t zero_denom_count; /* Number of entries where (|A||B|)_ij == 0 */
    double zero_denom_max_abs_err;
    uint64_t max_ulp_diff;
    uint64_t total_elements;
} ozaki_metrics_t;

typedef struct {
    int k_req;
    int unblocked_overflow;
    int blocked_exact;
    int32_t unblocked_val;
    uint8_t blocked_res;
    uint8_t exact_res;
} ozaki_kblock_report_t;

int ozaki_has_mpfr(void);

/* Shared by the real and complex reference paths. Caller validates mode. */
__attribute__((visibility("hidden")))
void ozaki_oracle_crt_integer(
    const ozaki_moduli_table_t *tbl, const uint8_t *res, ozaki_crt_mode_t mode,
    int *sign, uint16_t *mag, int *nmag);

int ozaki_native_f64_encode_elem(
    double x,
    int shift_pow2,
    int s,
    const uint16_t *moduli,
    int8_t *out_centered_res,
    int *out_sign,
    uint16_t *out_mag_limbs,
    int *out_mag_nlimbs);
ozaki_u32pair_t ozaki_limbs_to_f64_rne(
    int sign,
    const uint16_t *limbs,
    int nlimbs,
    int exp2_scale);

ozaki_u32pair_t ozaki_limbs_mul_alpha_to_f64_rne(
    int z_sign,
    const uint16_t *z_limbs,
    int z_nlimbs,
    int exp2_scale,
    const ozaki_alpha_decomp_t *alpha);

/* Multi-limb integer helpers exposed for testing */
int ozaki_limbs_cmp(const uint16_t *a, int na, const uint16_t *b, int nb);
void ozaki_limbs_add(const uint16_t *a, int na, const uint16_t *b, int nb, uint16_t *out, int *nout);
void ozaki_limbs_sub(const uint16_t *a, int na, const uint16_t *b, int nb, uint16_t *out, int *nout);
void ozaki_limbs_mul(const uint16_t *a, int na, const uint16_t *b, int nb, uint16_t *out, int *nout);

/* Layer 1: MPFR arbitrary-precision exact GEMM (returns -1 if built without MPFR) */
int ozaki_dgemm_mpfr(int M, int N, int K, const double *A, const double *B, double *C, int prec_bits);

/* Layer 2 + Layer 3: Ozaki-II CPU Reference GEMM (row-major M x K, K x N -> M x N) */
int ozaki_dgemm_ref(
    int M, int N, int K,
    const double *A, const double *B, double *C,
    int s,
    ozaki_scale_mode_t scale_mode,
    ozaki_crt_mode_t crt_mode,
    ozaki_encode_mode_t enc_mode,
    int k_block_size,
    ozaki_trace_t *opt_trace);

/* Full CBLAS-compatible CPU Ozaki-II reference: C <- alpha * op(A) * op(B) + beta * C */
int ozaki_dgemm_blas_ref(
    ozaki_order_t order,
    ozaki_transpose_t trans_a,
    ozaki_transpose_t trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc,
    int s,
    ozaki_scale_mode_t scale_mode,
    ozaki_crt_mode_t crt_mode,
    ozaki_encode_mode_t enc_mode,
    int k_block_size);

int ozaki_dgemm_custom_moduli(
    int M, int N, int K,
    const double *A, const double *B, double *C,
    const ozaki_moduli_table_t *table,
    ozaki_scale_mode_t scale_mode,
    ozaki_crt_mode_t crt_mode,
    ozaki_encode_mode_t enc_mode,
    int k_block_size,
    int force_mu_zero,
    ozaki_trace_t *opt_trace);

ozaki_trace_t *ozaki_trace_alloc(int M, int N, int K, int s);
void ozaki_trace_free(ozaki_trace_t *trace);

int ozaki_reconstruct_from_rem(
    int M, int N,
    const uint8_t *C_rem,
    const int32_t *mu_A, const int32_t *nu_B,
    const ozaki_moduli_table_t *table,
    ozaki_crt_mode_t crt_mode,
    double *C_out);

/* Direct K-blocking overflow & exactness test helper */
int ozaki_int8_gemm_kblock_test(
    int K, uint16_t modulus, int k_block_size, int8_t val_a, int8_t val_b,
    ozaki_kblock_report_t *report);

/* Metrics & standard distributions */
void ozaki_compute_metrics(
    int M, int N, int K,
    const double *A, const double *B,
    const double *C_hat, const double *C_ref,
    ozaki_metrics_t *out);

void ozaki_generate_matrix(
    int rows, int cols,
    ozaki_dist_kind_t kind,
    double param,
    uint64_t seed,
    double *out);

/* The final column of A is zero for odd K so only paired terms contribute. */
void ozaki_generate_cancel_pair(
    int M, int N, int K,
    double cancel_scale,
    uint64_t seed,
    double *A, double *B);

/* CPU FP64 -> int8[s] test encoder */
void ozaki_encode_matrix_cpu(
    int rows, int cols,
    const double *A,
    const int32_t *row_shifts,
    int s, const uint16_t *moduli,
    int8_t *out_planes,
    int use_u32_bitops,
    int use_openmp);

/* Layer 1: MPFR arbitrary-precision complex ZGEMM (returns -1 if built without MPFR).
 * Computes C <- alpha * op(A) * op(B) + beta * C with single final RNE per component. */
int ozaki_zgemm_mpfr(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    int prec_bits);

/* Layer 2/3: C11 2M Gaussian-CRT mathematical reference (verifies ring isomorphism).
 * Computes C <- alpha * op(A) * op(B) + beta * C using 2s modular INT8 products. */
int ozaki_zgemm_ref(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    int s,
    ozaki_scale_mode_t scale_mode,
    ozaki_crt_mode_t crt_mode,
    int k_block_size);

#ifdef __cplusplus
}
#endif
#endif
