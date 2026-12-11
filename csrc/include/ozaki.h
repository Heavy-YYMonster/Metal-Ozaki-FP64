#ifndef OZAKI_H
#define OZAKI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OZAKI_MAX_MODULI 24
#define OZAKI_MAX_LIMBS  24 /* 24 * 16 = 384 bits */

typedef struct {
    uint32_t lo;
    uint32_t hi;
} ozaki_u32pair_t;

typedef enum {
    OZAKI_SCALE_FAST = 0, /* Cauchy-Schwarz row/col bound */
    OZAKI_SCALE_ACCU = 1  /* Coarse INT8 GEMM bound on |A||B| */
} ozaki_scale_mode_t;

typedef enum {
    OZAKI_CRT_EXACT_INT      = 0, /* Exact multi-limb integer CRT + range check */
    OZAKI_CRT_LIMB16         = 1, /* Universal default exact 16-bit limb CRT (s=2..24) */
    OZAKI_CRT_FIXED_MOD1_96  = 2, /* 96-bit fixed-point mod-1 CRT (provably exact for s<=10; auto-fallback to LIMB16 above) */
    OZAKI_CRT_FIXED_MOD1_128 = 3, /* 128-bit fixed-point mod-1 CRT (provably exact for s<=14; auto-fallback to LIMB16 above) */
    OZAKI_CRT_DF32           = 4  /* Double-float (hi+lo) fractional CRT (negative control) */
} ozaki_crt_mode_t;

typedef enum {
    OZAKI_ENCODE_NATIVE_F64 = 0,
    OZAKI_ENCODE_U32_BITOPS = 1
} ozaki_encode_mode_t;

typedef enum {
    OZAKI_ROW_MAJOR = 101,
    OZAKI_COL_MAJOR = 102
} ozaki_order_t;
#define OZAKI_ROW_MAJOR OZAKI_ROW_MAJOR
#define OZAKI_COL_MAJOR OZAKI_COL_MAJOR

typedef enum {
    OZAKI_NO_TRANS = 111,
    OZAKI_TRANS    = 112
} ozaki_transpose_t;
#define OZAKI_NO_TRANS OZAKI_NO_TRANS
#define OZAKI_TRANS    OZAKI_TRANS

typedef enum {
    OZAKI_ALPHA_ZERO    = 0,
    OZAKI_ALPHA_ONE     = 1,
    OZAKI_ALPHA_POW2    = 2, /* +-2^k including -1.0 */
    OZAKI_ALPHA_GENERAL = 3  /* odd 53-bit significand * 2^e */
} ozaki_alpha_kind_t;

typedef struct {
    int kind;
    int sign;              /* 0 positive, 1 negative */
    int exp2_shift;        /* power-of-two shift of odd significand */
    int mant_nlimbs;       /* 0..4 (16-bit limbs of odd significand) */
    uint16_t mant_limbs[4];
} ozaki_alpha_decomp_t;

typedef enum {
    OZAKI_DIST_UNIFORM = 0, /* U[-1, 1) */
    OZAKI_DIST_PHI     = 1, /* (rand - 0.5) * exp(phi * randn) */
    OZAKI_DIST_CANCEL  = 2  /* Strong cancellation dot products */
} ozaki_dist_kind_t;

typedef struct {
    int s;
    int custom;
    uint16_t m[OZAKI_MAX_MODULI];
    uint16_t y_inv[OZAKI_MAX_MODULI]; /* (M/m_i)^(-1) mod m_i */

    float q_weight_f32[OZAKI_MAX_MODULI]; /* (float)((double)y_inv[i] / (double)m[i]) */
    float inv_m_f32[OZAKI_MAX_MODULI];

    /* Exact multi-limb integers in base 2^16 (little-endian limb[0] is LSW) */
    uint16_t M_limbs[OZAKI_MAX_LIMBS];
    int M_nlimbs;
    uint16_t M_half_limbs[OZAKI_MAX_LIMBS]; /* floor(M / 2) */
    int M_half_nlimbs;
    uint16_t Mi_yi_limbs[OZAKI_MAX_MODULI][OZAKI_MAX_LIMBS]; /* (M / m_i) * y_inv[i] */
    int Mi_yi_nlimbs[OZAKI_MAX_MODULI];

    /* Unsigned fixed-point mod-1 CRT weights: round(2^W * y_inv[i] / m_i) mod 2^W */
    uint32_t fixed96_w[OZAKI_MAX_MODULI][3];
    uint32_t fixed128_w[OZAKI_MAX_MODULI][4];

    /* Double-float weights: (float hi, float lo) ~ y_inv[i] / m_i */
    float df32_w_hi[OZAKI_MAX_MODULI];
    float df32_w_lo[OZAKI_MAX_MODULI];

    /* Exact unsigned Barrett constants for 32-bit reduction mod m_i */
    uint64_t barrett_recip[OZAKI_MAX_MODULI];

    double log2_M;
} ozaki_moduli_table_t;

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

/* Build capability queries */
const char *ozaki_version(void);
int ozaki_has_mpfr(void);
int ozaki_has_openmp(void);

/* Moduli tables & Barrett reduction */
int ozaki_init_moduli_table(int s, ozaki_moduli_table_t *out);
int ozaki_init_custom_moduli_table(int s, const uint16_t *moduli, ozaki_moduli_table_t *out);
int ozaki_check_pairwise_coprime(int s, const uint16_t *moduli);
/* Return 1 when the sufficient condition P * sum_t (m_t - 1) < 2^(32*words) holds
 * so W = 32*words fixed-point mod-1 CRT provably recovers exact integers on |Z| < P/2
 * (i.e., |err| < 0.5 after multiplying by P).
 * Outside this range (e.g. s > 10 for W=96, s > 14 for W=128), callers fall back to LIMB16. */
int ozaki_fixed_mod1_is_exact_safe(const ozaki_moduli_table_t *tbl, int words);
uint8_t ozaki_barrett_mod_i32(int32_t x, uint16_t m, uint64_t recip);
int8_t ozaki_center_mod_u8(uint8_t r, uint16_t m);

/* Pure uint32-pair binary64 bit operations & strict IEEE-754 RNE limb packer */
ozaki_u32pair_t ozaki_f64_to_u32pair(double x);
double ozaki_u32pair_to_f64(ozaki_u32pair_t p);
void ozaki_f64_unpack_u32(ozaki_u32pair_t p, int *sign, int *exp_unbiased, uint64_t *sig53, int *cls);
ozaki_u32pair_t ozaki_f64_pack_u32(int sign, int exp_unbiased, uint64_t sig53);
int ozaki_u32pair_encode_elem(
    ozaki_u32pair_t p,
    int shift_pow2,
    int s,
    const uint16_t *moduli,
    int8_t *out_centered_res,
    int *out_sign,
    uint16_t *out_mag_limbs,
    int *out_mag_nlimbs);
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

/* Exact alpha decomposition & single-rounding RNE(alpha * Q) */
int ozaki_decompose_alpha(double alpha, ozaki_alpha_decomp_t *out);
ozaki_u32pair_t ozaki_limbs_mul_alpha_to_f64_rne(
    int z_sign,
    const uint16_t *z_limbs,
    int z_nlimbs,
    int exp2_scale,
    const ozaki_alpha_decomp_t *alpha);

/* Bit-exact integer-only IEEE-754 binary64 arithmetic (RNE, matches Metal shader) */
ozaki_u32pair_t ozaki_soft_f64_mul(ozaki_u32pair_t a, ozaki_u32pair_t b);
ozaki_u32pair_t ozaki_soft_f64_add(ozaki_u32pair_t a, ozaki_u32pair_t b);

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

/* Exposed Phase 1 building blocks for reuse by Metal backend (Phase 2+) */
int ozaki_compute_shifts(
    int M, int N, int K,
    const double *A, const double *B,
    const ozaki_moduli_table_t *table,
    ozaki_scale_mode_t scale_mode,
    int32_t *mu_out, int32_t *nu_out);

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

/* Fast multi-threaded CPU FP64 -> int8[s] encoder for Phase 0 benchmarking */
void ozaki_encode_matrix_cpu(
    int rows, int cols,
    const double *A,
    const int32_t *row_shifts,
    int s, const uint16_t *moduli,
    int8_t *out_planes,
    int use_u32_bitops,
    int use_openmp);

#ifdef __cplusplus
}
#endif

#endif /* OZAKI_H */
