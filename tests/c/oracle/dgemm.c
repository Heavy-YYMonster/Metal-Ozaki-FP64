#pragma STDC FP_CONTRACT OFF

#include "gemm.h"
#include "ozaki_scaling.h"
#include "ozaki_limbs.h"
#include <limits.h>
#include <string.h>

int ozaki_has_mpfr(void) {
#ifdef OZAKI_HAVE_MPFR
    return 1;
#else
    return 0;
#endif
}

int ozaki_dgemm_mpfr(int M, int N, int K, const double *A, const double *B, double *C, int prec_bits) {
#ifdef OZAKI_HAVE_MPFR
    if (!C || M <= 0 || N <= 0 || K <= 0 || prec_bits < 0 || (prec_bits && prec_bits < 53))
        return -1;
    const oz_blas_layout v = gemm_views(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K, K, N, N);
    size_t bytes;
    if (!view_span(v.c, sizeof(*C), &bytes) ||
        !valid_input(A, v.a, C, v.c, bytes, sizeof(*C)) ||
        !valid_input(B, v.b, C, v.c, bytes, sizeof(*C))) return -1;

    bit_range a = empty_range, b = empty_range;
    for (size_t i = 0; i < (size_t)M * K; ++i) include_value(&a, A[i]);
    for (size_t i = 0; i < (size_t)K * N; ++i) include_value(&b, B[i]);
    const int bits = (int)ceil(log2((double)K + 1.0)) + 32;
    mpfr_t acc, pa, pb, prod;
    mpfr_init2(acc, working_precision(prec_bits ? prec_bits : 512, product_range(a, b), bits));
    mpfr_inits2(64, pa, pb, (mpfr_ptr)0);
    mpfr_init2(prod, 128);

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            mpfr_set_zero(acc, 1);
            for (int k = 0; k < K; k++) {
                mpfr_set_d(pa, A[(size_t)i * K + k], MPFR_RNDN);
                mpfr_set_d(pb, B[(size_t)k * N + j], MPFR_RNDN);
                mpfr_mul(prod, pa, pb, MPFR_RNDN);
                mpfr_add(acc, acc, prod, MPFR_RNDN);
            }
            C[(size_t)i * N + j] = mpfr_get_d(acc, MPFR_RNDN);
        }
    }
    mpfr_clears(acc, pa, pb, prod, (mpfr_ptr)0);
    return 0;
#else
    (void)M; (void)N; (void)K; (void)A; (void)B; (void)C; (void)prec_bits;
    return -1;
#endif
}

static bool finite_matrix(const double *data, oz_blas_matrix v) {
    const size_t stride = physical_stride(v);
    for (int i = 0; i < v.count; ++i) {
        for (int j = 0; j < v.width; ++j) {
            if (!isfinite(data[(size_t)i * stride + j])) return false;
        }
    }
    return true;
}

static bool trace_complete(const ozaki_trace_t *tr) {
    return tr->A_mod && tr->B_mod && tr->C_rem && tr->mu_A && tr->nu_B &&
           tr->Z_exact_i64 && tr->C_layer2 && tr->C_layer3;
}

ozaki_trace_t *ozaki_trace_alloc(int M, int N, int K, int s) {
    if (M <= 0 || N <= 0 || K <= 0 || s <= 0 || s > OZAKI_MAX_MODULI ||
        !planes_fit(M, N, K, s) || (size_t)M * N > SIZE_MAX / sizeof(double)) return NULL;

    ozaki_trace_t *tr = calloc(1, sizeof(*tr));
    if (!tr) return NULL;
    tr->M = M;
    tr->N = N;
    tr->K = K;
    tr->s = s;
    tr->A_mod = calloc((size_t)M * K, s);
    tr->B_mod = calloc((size_t)N * K, s);
    tr->C_rem = calloc((size_t)M * N, s);
    tr->Z_exact_i64 = calloc((size_t)M * N, sizeof(int64_t));
    tr->C_layer2 = calloc((size_t)M * N, sizeof(double));
    tr->C_layer3 = calloc((size_t)M * N, sizeof(double));
    tr->mu_A = calloc(M, sizeof(int32_t));
    tr->nu_B = calloc(N, sizeof(int32_t));
    if (!trace_complete(tr)) {
        ozaki_trace_free(tr);
        return NULL;
    }
    return tr;
}

void ozaki_trace_free(ozaki_trace_t *trace) {
    if (!trace) return;
    free(trace->A_mod);
    free(trace->B_mod);
    free(trace->C_rem);
    free(trace->Z_exact_i64);
    free(trace->C_layer2);
    free(trace->C_layer3);
    free(trace->mu_A);
    free(trace->nu_B);
    free(trace);
}

static int crt_exp2_scale(int32_t mu, int32_t nu) {
    int64_t scale = -((int64_t)mu + (int64_t)nu);
    /* Beyond the int range, clamping preserves binary64 underflow or overflow. */
    if (scale < INT_MIN) return INT_MIN;
    if (scale > INT_MAX) return INT_MAX;
    return (int)scale;
}

/* A traced dot product uses the full quantized operands. It never
 * reconstructs a value from the modular GEMM result. */
typedef struct {
    int sign, count;
    uint16_t mag[OZAKI_MAX_LIMBS];
} quantized_int;

static int encode_vectors(
    int rows, int k, const double *src, size_t vector_stride, size_t elem_stride,
    const int32_t *shifts, const ozaki_moduli_table_t *tbl, ozaki_encode_mode_t mode,
    int8_t *out, quantized_int *trace) {
    for (int i = 0; i < rows; ++i) {
        for (int l = 0; l < k; ++l) {
            const size_t idx = (size_t)i * k + l;
            const double x = src[i * vector_stride + l * elem_stride];
            int8_t res[OZAKI_MAX_MODULI];
            quantized_int *q = trace ? &trace[idx] : NULL;
            int *sign = q ? &q->sign : NULL;
            int *count = q ? &q->count : NULL;
            uint16_t *mag = q ? q->mag : NULL;
            int rc = mode == OZAKI_ENCODE_U32_BITOPS
                ? ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(x), shifts[i], tbl->s, tbl->m,
                                             res, sign, mag, count)
                : ozaki_native_f64_encode_elem(x, shifts[i], tbl->s, tbl->m, res, sign, mag, count);
            if (rc) return rc;
            for (int t = 0; t < tbl->s; ++t) out[(size_t)t * rows * k + idx] = res[t];
        }
    }
    return 0;
}

/* ozaki_limbs_add truncates at twice the input width. A wrapped sum
 * is always smaller than the first addend. Do not commit it on failure. */
static bool add_magnitude(uint16_t *a, int *na, const uint16_t *b, int nb) {
    uint16_t sum[2 * OZAKI_MAX_LIMBS];
    int count;
    ozaki_limbs_add(a, *na, b, nb, sum, &count);
    if (ozaki_limbs_cmp(sum, count, a, *na) < 0) return false;
    memcpy(a, sum, count * sizeof(*sum));
    *na = count;
    return true;
}

static int trace_dot(const quantized_int *a, const quantized_int *b,
                     const ozaki_moduli_table_t *tbl, int scale, ozaki_trace_t *tr, size_t idx) {
    uint16_t mag[2 * OZAKI_MAX_LIMBS], bound[2 * OZAKI_MAX_LIMBS];
    int sign = 0, nmag = 0, nbound = 0;
    bool bound_fits = true;
    for (int k = 0; k < tr->K; ++k) {
        if (!a[k].count || !b[k].count) continue;
        uint16_t prod[2 * OZAKI_MAX_LIMBS];
        int nprod;
        ozaki_limbs_mul(a[k].mag, a[k].count, b[k].mag, b[k].count, prod, &nprod);
        if (bound_fits) bound_fits = add_magnitude(bound, &nbound, prod, nprod);
        int negative = a[k].sign ^ b[k].sign;
        if (negative == sign) {
            if (!add_magnitude(mag, &nmag, prod, nprod)) return -1;
        } else if (ozaki_limbs_cmp(mag, nmag, prod, nprod) >= 0) {
            ozaki_limbs_sub(mag, nmag, prod, nprod, mag, &nmag);
        } else {
            ozaki_limbs_sub(prod, nprod, mag, nmag, mag, &nmag);
            sign = negative;
        }
        if (!nmag) sign = 0;
    }

    /* Overflow of the absolute bound is diagnostic. Signed cancellation
     * can still leave an exactly representable result. */
    if (!bound_fits || !add_magnitude(bound, &nbound, bound, nbound) ||
        ozaki_limbs_cmp(bound, nbound, tbl->M_limbs, tbl->M_nlimbs) >= 0)
        tr->range_violations++;
    if (nmag <= 4) {
        uint64_t u = 0;
        for (int l = nmag - 1; l >= 0; --l) u = (u << 16) | mag[l];
        if (u <= INT64_MAX) tr->Z_exact_i64[idx] = sign ? -(int64_t)u : (int64_t)u;
        else if (sign && u == (UINT64_C(1) << 63)) tr->Z_exact_i64[idx] = INT64_MIN;
        else tr->Z_exact_overflow = 1;
    } else {
        tr->Z_exact_overflow = 1;
    }
    tr->C_layer2[idx] = ozaki_u32pair_to_f64(ozaki_limbs_to_f64_rne(sign, mag, nmag, scale));
    return 0;
}

/* Layer 3: reconstruct the signed integer, then apply alpha before the
 * first rounding. beta*C is rounded separately and beta=0 never reads C. */
static void reconstruct(
    int m, int n, const uint8_t *rem, const int32_t *mu, const int32_t *nu,
    const ozaki_moduli_table_t *tbl, ozaki_crt_mode_t mode,
    const ozaki_alpha_decomp_t *alpha, double beta, double *c, oz_blas_matrix view) {
    const ozaki_u32pair_t beta_bits = ozaki_f64_to_u32pair(beta);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            uint8_t res[OZAKI_MAX_MODULI];
            for (int t = 0; t < tbl->s; ++t) res[t] = rem[((size_t)t * m + i) * n + j];
            uint16_t mag[OZAKI_MAX_LIMBS];
            int sign, count;
            ozaki_oracle_crt_integer(tbl, res, mode, &sign, mag, &count);
            int scale = crt_exp2_scale(mu[i], nu[j]);
            ozaki_u32pair_t p = alpha
                ? ozaki_limbs_mul_alpha_to_f64_rne(sign, mag, count, scale, alpha)
                : ozaki_limbs_to_f64_rne(sign, mag, count, scale);
            double *dst = &c[i * view.row + j * view.col];
            if (beta != 0.0) {
                ozaki_u32pair_t d = ozaki_f64_to_u32pair(*dst);
                if (beta == -1.0) d.hi ^= 0x80000000U;
                else if (beta != 1.0) d = ozaki_soft_f64_mul(beta_bits, d);
                p = ozaki_soft_f64_add(p, d);
            }
            *dst = ozaki_u32pair_to_f64(p);
        }
    }
}

int ozaki_reconstruct_from_rem(
    int M, int N,
    const uint8_t *C_rem,
    const int32_t *mu_A, const int32_t *nu_B,
    const ozaki_moduli_table_t *table,
    ozaki_crt_mode_t crt_mode,
    double *C_out) {
    if (!C_rem || !mu_A || !nu_B || !table || !C_out || M <= 0 || N <= 0 ||
        table->s <= 0 || table->s > OZAKI_MAX_MODULI ||
        crt_mode < OZAKI_CRT_EXACT_INT || crt_mode > OZAKI_CRT_LIMB16) {
        return -1;
    }
    if ((size_t)M > SIZE_MAX / N / sizeof(double) || (size_t)M > SIZE_MAX / N / table->s)
        return -1;
    oz_blas_matrix out = oz_blas_view(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, M, N, N);
    reconstruct(M, N, C_rem, mu_A, nu_B, table, crt_mode, NULL, 0.0, C_out, out);
    return 0;
}

static bool valid_modes(int s, ozaki_scale_mode_t scale, ozaki_crt_mode_t crt,
                        ozaki_encode_mode_t enc, int k_block) {
    return s > 0 && s <= OZAKI_MAX_MODULI && valid_quantized_modes(scale, crt, k_block) &&
           (enc == OZAKI_ENCODE_NATIVE_F64 || enc == OZAKI_ENCODE_U32_BITOPS);
}

static int quantized_gemm(
    int m, int n, int k, const double *a, const double *b, double *c, oz_blas_layout v,
    const ozaki_moduli_table_t *tbl, ozaki_scale_mode_t scale, ozaki_crt_mode_t crt,
    ozaki_encode_mode_t enc, int k_block, const ozaki_alpha_decomp_t *alpha,
    double beta, bool force_shifts, ozaki_trace_t *trace) {
    int s = tbl->s;
    if (!finite_matrix(a, v.a) || !finite_matrix(b, v.b) ||
        (beta != 0.0 && !finite_matrix(c, v.c))) return -1;
    if (!planes_fit(m, n, k, s)) return -2;

    const size_t mk = (size_t)m * k, nk = (size_t)n * k, mn = (size_t)m * n;
    oracle_planes p;
    quantized_int *qa = NULL, *qb = NULL;
    int rc = -2;
    if (!allocate_planes(&p, m, n, k, s)) goto done;
    if (force_shifts) {
        /* Custom shifts come from the trace, or stay zero if none was supplied. */
        if (trace) {
            memcpy(p.mu, trace->mu_A, m * sizeof(*p.mu));
            memcpy(p.nu, trace->nu_B, n * sizeof(*p.nu));
        }
    } else {
        rc = ozaki_compute_shifts_strided_finite(m, n, k, a, v.a.row, v.a.col, b, v.b.row, v.b.col,
                                                  tbl, scale, p.mu, p.nu);
        if (rc) goto done;
    }
    if (trace) {
        rc = -2;
        if (mk > SIZE_MAX / sizeof(*qa) || nk > SIZE_MAX / sizeof(*qb)) goto done;
        qa = calloc(mk, sizeof(*qa));
        qb = calloc(nk, sizeof(*qb));
        if (!qa || !qb) goto done;
    }

    rc = encode_vectors(m, k, a, v.a.row, v.a.col, p.mu, tbl, enc, p.a, qa);
    if (rc) goto done;
    rc = encode_vectors(n, k, b, v.b.col, v.b.row, p.nu, tbl, enc, p.b, qb);
    if (rc) goto done;
    multiply_planes(&p, tbl, 1, m, n, k, k_block);

    if (trace) {
        trace->range_violations = 0;
        trace->Z_exact_overflow = 0;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                rc = trace_dot(qa + (size_t)i * k, qb + (size_t)j * k, tbl,
                               crt_exp2_scale(p.mu[i], p.nu[j]), trace, (size_t)i * n + j);
                if (rc) goto done;
            }
        }
    }

    reconstruct(m, n, p.rem, p.mu, p.nu, tbl, crt, alpha, beta, c, v.c);
    if (trace) {
        memmove(trace->C_layer3, c, mn * sizeof(*c));
        memcpy(trace->A_mod, p.a, s * mk);
        memcpy(trace->B_mod, p.b, s * nk);
        memcpy(trace->C_rem, p.rem, s * mn);
        memcpy(trace->mu_A, p.mu, m * sizeof(*p.mu));
        memcpy(trace->nu_B, p.nu, n * sizeof(*p.nu));
    }
done:
    free(qa);
    free(qb);
    free_planes(&p);
    return rc;
}

int ozaki_dgemm_custom_moduli(
    int M, int N, int K,
    const double *A, const double *B, double *C,
    const ozaki_moduli_table_t *table,
    ozaki_scale_mode_t scale_mode,
    ozaki_crt_mode_t crt_mode,
    ozaki_encode_mode_t enc_mode,
    int k_block_size,
    int force_mu_zero,
    ozaki_trace_t *opt_trace) {
    if (!A || !B || !C || !table || M <= 0 || N <= 0 || K <= 0 ||
        !valid_modes(table->s, scale_mode, crt_mode, enc_mode, k_block_size)) return -1;
    if (opt_trace && (opt_trace->M != M || opt_trace->N != N || opt_trace->K != K ||
                      opt_trace->s != table->s || !trace_complete(opt_trace))) return -1;
    if (!planes_fit(M, N, K, table->s) || !planes_fit(M, N, K, sizeof(double))) return -2;

    oz_blas_layout v = gemm_views(OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K, K, N, N);
    return quantized_gemm(M, N, K, A, B, C, v, table, scale_mode, crt_mode, enc_mode,
                          k_block_size, NULL, 0.0, force_mu_zero != 0, opt_trace);
}

int ozaki_dgemm_ref(
    int M, int N, int K,
    const double *A, const double *B, double *C,
    int s,
    ozaki_scale_mode_t scale_mode,
    ozaki_crt_mode_t crt_mode,
    ozaki_encode_mode_t enc_mode,
    int k_block_size,
    ozaki_trace_t *opt_trace) {
    ozaki_moduli_table_t tbl;
    if (ozaki_init_moduli_table(s, &tbl) != 0) return -1;
    return ozaki_dgemm_custom_moduli(M, N, K, A, B, C, &tbl, scale_mode, crt_mode,
                                     enc_mode, k_block_size, 0, opt_trace);
}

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
    int k_block_size) {
    if (!oz_blas_shape(order, trans_a, trans_b, M, N, K, false) ||
        !valid_modes(s, scale_mode, crt_mode, enc_mode, k_block_size)) return -1;
    const oz_blas_layout v = gemm_views(order, trans_a, trans_b, M, N, K, lda, ldb, ldc);
    /* Real BLAS validates all leading dimensions, even for inactive operands. */
    if (lda < 1 || ldb < 1 || ldc < 1 || lda < v.a.width || ldb < v.b.width || ldc < v.c.width)
        return -1;
    if (!M || !N) return 0;
    size_t bytes;
    if (!C || !isfinite(alpha) || !isfinite(beta) || !view_span(v.c, sizeof(*C), &bytes)) return -1;

    if (alpha == 0.0 || !K) {
        if (beta != 0.0 && !finite_matrix(C, v.c)) return -1;
        if (beta == 1.0) return 0;
        ozaki_u32pair_t factor = ozaki_f64_to_u32pair(beta);
        for (int i = 0; i < v.c.count; ++i) {
            for (int j = 0; j < v.c.width; ++j) {
                double *x = &C[(size_t)i * ldc + j];
                *x = beta == 0.0 ? 0.0 :
                    ozaki_u32pair_to_f64(ozaki_soft_f64_mul(factor, ozaki_f64_to_u32pair(*x)));
            }
        }
        return 0;
    }

    ozaki_alpha_decomp_t alpha_dec;
    ozaki_moduli_table_t table;
    if (!valid_input(A, v.a, C, v.c, bytes, sizeof(*C)) ||
        !valid_input(B, v.b, C, v.c, bytes, sizeof(*C)) ||
        ozaki_decompose_alpha(alpha, &alpha_dec) || ozaki_init_moduli_table(s, &table)) return -1;
    return quantized_gemm(M, N, K, A, B, C, v, &table, scale_mode, crt_mode, enc_mode,
                          k_block_size, &alpha_dec, beta, false, NULL);
}

int ozaki_int8_gemm_kblock_test(
    int K, uint16_t modulus, int k_block_size, int8_t val_a, int8_t val_b,
    ozaki_kblock_report_t *report) {
    if (!report || K <= 0 || modulus < 2 || modulus > 256 || k_block_size <= 0) {
        return -1;
    }
    memset(report, 0, sizeof(*report));
    report->k_req = K;

    uint64_t recip = ((1ULL << 32) + (uint64_t)modulus - 1ULL) / (uint64_t)modulus;

    /* Unblocked wraparound simulation matching hardware two's-complement int32 */
    uint32_t uacc = 0U;
    int64_t exact_sum = 0;
    for (int k = 0; k < K; k++) {
        int32_t prod = (int32_t)val_a * (int32_t)val_b;
        uacc += (uint32_t)prod;
        exact_sum += (int64_t)prod;
    }
    int32_t unblocked_i32 = (int32_t)uacc;
    report->unblocked_val = unblocked_i32;
    report->unblocked_overflow = ((int64_t)unblocked_i32 != exact_sum) ? 1 : 0;

    int kb = (k_block_size > MAX_SAFE_K_BLOCK) ? MAX_SAFE_K_BLOCK : k_block_size;

    /* K-blocked modular accumulation */
    int32_t block_sum = 0;
    int32_t total_rem = 0;
    for (int k = 0; k < K; k++) {
        block_sum += (int32_t)val_a * (int32_t)val_b;
        if (((k + 1) % kb) == 0 || (k + 1) == K) {
            uint8_t br = ozaki_barrett_mod_i32(block_sum, modulus, recip);
            total_rem = (int32_t)ozaki_barrett_mod_i32(total_rem + (int32_t)br, modulus, recip);
            block_sum = 0;
        }
    }
    int64_t exact_rem = exact_sum % (int64_t)modulus;
    if (exact_rem < 0) exact_rem += (int64_t)modulus;

    report->blocked_res = (uint8_t)total_rem;
    report->exact_res = (uint8_t)exact_rem;
    report->blocked_exact = (report->blocked_res == report->exact_res) ? 1 : 0;
    return 0;
}
