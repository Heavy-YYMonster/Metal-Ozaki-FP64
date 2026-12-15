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
    OZAKI_CRT_EXACT_INT = 0, /* Exact reduction by integer multiples of M */
    OZAKI_CRT_LIMB16    = 1  /* Universal default exact 16-bit limb CRT (s=2..24) */
    /* IDs 2 through 4 are reserved. */
} ozaki_crt_mode_t;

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

    /* v1 ABI slots. Unused and zero-initialized in v2. */
    uint32_t fixed96_w[OZAKI_MAX_MODULI][3];
    uint32_t fixed128_w[OZAKI_MAX_MODULI][4];
    float df32_w_hi[OZAKI_MAX_MODULI];
    float df32_w_lo[OZAKI_MAX_MODULI];

    /* Exact unsigned Barrett constants for 32-bit reduction mod m_i */
    uint64_t barrett_recip[OZAKI_MAX_MODULI];

    double log2_M;
} ozaki_moduli_table_t;

/* Build capability queries */
const char *ozaki_version(void);
int ozaki_has_openmp(void);

/* Moduli tables & Barrett reduction */
int ozaki_init_moduli_table(int s, ozaki_moduli_table_t *out);
int ozaki_init_custom_moduli_table(int s, const uint16_t *moduli, ozaki_moduli_table_t *out);
int ozaki_check_pairwise_coprime(int s, const uint16_t *moduli);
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

/* Exact decomposition for the single-rounding Metal epilogue. */
int ozaki_decompose_alpha(double alpha, ozaki_alpha_decomp_t *out);

/* Bit-exact integer-only IEEE-754 binary64 arithmetic (RNE, matches Metal shader) */
ozaki_u32pair_t ozaki_soft_f64_mul(ozaki_u32pair_t a, ozaki_u32pair_t b);
ozaki_u32pair_t ozaki_soft_f64_add(ozaki_u32pair_t a, ozaki_u32pair_t b);

int ozaki_compute_shifts(
    int M, int N, int K,
    const double *A, const double *B,
    const ozaki_moduli_table_t *table,
    ozaki_scale_mode_t scale_mode,
    int32_t *mu_out, int32_t *nu_out);

#ifdef __cplusplus
}
#endif

#endif /* OZAKI_H */
