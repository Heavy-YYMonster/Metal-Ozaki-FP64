#pragma STDC FP_CONTRACT OFF

#include "ozaki.h"
#include "ozaki_scaling.h"
#include "ozaki_accu_layout.h"

#ifdef OZAKI_HAVE_MPFR
#include <mpfr.h>
#endif

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *ozaki_version(void) {
    return "1.2.0-c11";
}

int ozaki_has_mpfr(void) {
#ifdef OZAKI_HAVE_MPFR
    return 1;
#else
    return 0;
#endif
}

int ozaki_has_openmp(void) {
#ifdef OZAKI_USE_OPENMP
    return 1;
#else
    return 0;
#endif
}

static double limbs_to_approx_f64(const uint16_t *limbs, int n) {
    if (n <= 0) return 0.0;
    int start = (n > 5) ? (n - 5) : 0;
    double v = 0.0;
    for (int i = n - 1; i >= start; i--) {
        v = v * 65536.0 + (double)limbs[i];
    }
    return ldexp(v, start * 16);
}

static int trim_limbs_local(const uint16_t *a, int n) {
    while (n > 0 && a[n - 1] == 0U) {
        n--;
    }
    return n;
}

static void limbs_mul_u16_local(const uint16_t *a, int na, uint16_t k, uint16_t *out, int *nout) {
    if (na == 0 || k == 0U) {
        *nout = 0;
        return;
    }
    uint32_t carry = 0U;
    int i = 0;
    for (; i < na && i < OZAKI_MAX_LIMBS; i++) {
        uint32_t prod = (uint32_t)a[i] * (uint32_t)k + carry;
        out[i] = (uint16_t)(prod & 0xFFFFU);
        carry = prod >> 16;
    }
    if (carry != 0U && i < OZAKI_MAX_LIMBS) {
        out[i++] = (uint16_t)carry;
    }
    *nout = trim_limbs_local(out, i);
}

static int limbs_add_checked_2x(
    const uint16_t *a, int na,
    const uint16_t *b, int nb,
    uint16_t *out, int *nout) {
    const int cap = OZAKI_MAX_LIMBS * 2;
    int maxn = (na > nb) ? na : nb;
    if (maxn > cap) return -1;
    uint32_t carry = 0U;
    uint16_t tmp[OZAKI_MAX_LIMBS * 2];
    int k = 0;
    for (; k < maxn; k++) {
        uint32_t av = (k < na) ? (uint32_t)a[k] : 0U;
        uint32_t bv = (k < nb) ? (uint32_t)b[k] : 0U;
        uint32_t sum = av + bv + carry;
        tmp[k] = (uint16_t)(sum & 0xFFFFU);
        carry = sum >> 16;
    }
    if (carry != 0U) {
        if (k >= cap) {
            return -1;
        }
        tmp[k++] = (uint16_t)carry;
    }
    int used = trim_limbs_local(tmp, k);
    for (int i = 0; i < used; i++) {
        out[i] = tmp[i];
    }
    *nout = used;
    return 0;
}

#ifdef OZAKI_HAVE_MPFR
static int ranges_overlap_bytes(const void *p1, size_t n1, const void *p2, size_t n2) {
    if (!p1 || !p2 || n1 == 0u || n2 == 0u) return 0;
    uintptr_t a0 = (uintptr_t)p1;
    uintptr_t b0 = (uintptr_t)p2;
    if (n1 > UINTPTR_MAX - a0 || n2 > UINTPTR_MAX - b0) return 1;
    uintptr_t a1 = a0 + n1;
    uintptr_t b1 = b0 + n2;
    return (a0 < b1 && b0 < a1) ? 1 : 0;
}
#endif

int ozaki_dgemm_mpfr(int M, int N, int K, const double *A, const double *B, double *C, int prec_bits) {
#ifdef OZAKI_HAVE_MPFR
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0 ||
        prec_bits < 0 || (prec_bits > 0 && prec_bits < 53)) {
        return -1;
    }
    size_t m_sz = (size_t)M, n_sz = (size_t)N, k_sz = (size_t)K;
    if (m_sz > SIZE_MAX / k_sz || k_sz > SIZE_MAX / n_sz || m_sz > SIZE_MAX / n_sz ||
        m_sz * k_sz > SIZE_MAX / sizeof(double) ||
        k_sz * n_sz > SIZE_MAX / sizeof(double) ||
        m_sz * n_sz > SIZE_MAX / sizeof(double)) {
        return -1;
    }
    if (ranges_overlap_bytes(C, m_sz * n_sz * sizeof(double), A, m_sz * k_sz * sizeof(double)) ||
        ranges_overlap_bytes(C, m_sz * n_sz * sizeof(double), B, k_sz * n_sz * sizeof(double))) {
        return -1;
    }
    int base_prec = (prec_bits > 0) ? prec_bits : 512;

    int min_ea = 10000, max_ea = -10000;
    int min_eb = 10000, max_eb = -10000;
    for (size_t i = 0; i < (size_t)M * (size_t)K; i++) {
        double v = A[i];
        if (isfinite(v) && v != 0.0) {
            int e = 0;
            (void)frexp(fabs(v), &e);
            if (e < min_ea) min_ea = e;
            if (e > max_ea) max_ea = e;
        }
    }
    for (size_t i = 0; i < (size_t)K * (size_t)N; i++) {
        double v = B[i];
        if (isfinite(v) && v != 0.0) {
            int e = 0;
            (void)frexp(fabs(v), &e);
            if (e < min_eb) min_eb = e;
            if (e > max_eb) max_eb = e;
        }
    }

    int eff_prec = base_prec;
    if (max_ea >= min_ea && max_eb >= min_eb) {
        int e_max = max_ea + max_eb;
        int e_min = min_ea + min_eb - 106;
        int k_bits = (int)ceil(log2((double)K + 1.0)) + 32;
        int needed = (e_max - e_min) + k_bits;
        if (needed > 8192) needed = 8192;
        if (needed > eff_prec) eff_prec = needed;
    }

    mpfr_t acc, pa, pb, prod;
    mpfr_init2(acc, (mpfr_prec_t)eff_prec);
    mpfr_init2(pa, 64);
    mpfr_init2(pb, 64);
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

    mpfr_clear(acc);
    mpfr_clear(pa);
    mpfr_clear(pb);
    mpfr_clear(prod);
    return 0;
#else
    (void)M; (void)N; (void)K; (void)A; (void)B; (void)C; (void)prec_bits;
    return -1;
#endif
}

double ozaki_scaling_log2_budget(const ozaki_moduli_table_t *table) {
    double m_half = limbs_to_approx_f64(table->M_half_limbs, table->M_half_nlimbs);
    return m_half >= 1.0 ? log2(m_half * (1.0 - 1e-9)) : -INFINITY;
}

int32_t ozaki_fast_shift_vector(int K, const double *x, size_t stride, double log2_budget) {
    double amax = 0.0;
    for (int k = 0; k < K; k++) {
        double value = fabs(x[(size_t)k * stride]);
        if (value > amax) amax = value;
    }
    if (amax == 0.0) return 0;

    double sum_sq = 0.0;
    for (int k = 0; k < K; k++) {
        double r = x[(size_t)k * stride] / amax;
        sum_sq += r * r;
    }
    double log2_norm = log2(amax) + 0.5 * log2(sum_sq);
    return (int32_t)floor(0.5 * log2_budget - log2_norm);
}

static int compute_fast_shifts_strided(
    int M, int N, int K,
    const double *A, size_t a_row_stride, size_t a_col_stride,
    const double *B, size_t b_row_stride, size_t b_col_stride,
    const ozaki_moduli_table_t *tbl,
    int32_t *mu, int32_t *nu) {
    double log2_budget = ozaki_scaling_log2_budget(tbl);
    if (!isfinite(log2_budget)) return -1;

    for (int i = 0; i < M; i++) {
        mu[i] = ozaki_fast_shift_vector(K, A + (size_t)i * a_row_stride, a_col_stride, log2_budget);
    }
    for (int j = 0; j < N; j++) {
        nu[j] = ozaki_fast_shift_vector(K, B + (size_t)j * b_col_stride, b_row_stride, log2_budget);
    }
    return 0;
}

static uint8_t accu_ceil_scaled(double value, int shift) {
    if (value == 0.0) return 0U;

    int exponent = 0;
    double fraction = frexp(fabs(value), &exponent);
    int scaled_exponent = exponent + shift;
    /* Return the outward bound even when ldexp would underflow to zero. */
    if (scaled_exponent <= 0) return 1U;
    return (uint8_t)ceil(ldexp(fraction, scaled_exponent));
}

typedef ozaki_accu_col_state_t accu_col_state_t;
_Static_assert(sizeof(accu_col_state_t) == sizeof(ozaki_accu_col_state_t),
               "accu_col_state_t size parity mismatch");

size_t ozaki_compute_shifts_workspace_bytes(int M, int N, int K, ozaki_scale_mode_t scale_mode) {
    if (scale_mode != OZAKI_SCALE_ACCU) return 0;
    if (M <= 0 || N <= 0 || K <= 0) return SIZE_MAX;
    size_t rows = (size_t)M;
    size_t cols = (size_t)N;
    size_t inner = (size_t)K;
    if (rows > SIZE_MAX - cols || rows > SIZE_MAX / cols
            || inner > SIZE_MAX - sizeof(int32_t)) return SIZE_MAX;
    size_t vectors = rows + cols;
    size_t entries = rows * cols;
    size_t bytes_per_vector = inner + sizeof(int32_t);
    if (vectors > SIZE_MAX / bytes_per_vector || entries > SIZE_MAX / sizeof(uint64_t)) return SIZE_MAX;
    size_t total = ozaki_accu_checked_add_size(vectors * bytes_per_vector, entries * sizeof(uint64_t));
    if (total == SIZE_MAX) return SIZE_MAX;
    size_t replay_cpu = ozaki_accu_replay_cpu_workspace_bytes(M, N, 1);
    if (replay_cpu == SIZE_MAX) return SIZE_MAX;
    return ozaki_accu_checked_add_size(total, replay_cpu);
}

static inline int64_t accu_u64_shift_key(double d, int64_t row_shift_key) {
    uint64_t dbits = 0ULL;
    memcpy(&dbits, &d, sizeof(dbits));
    return (int64_t)(dbits >> 20) + row_shift_key;
}

void ozaki_accu_shifts_from_bound(int M, int N, const uint64_t *U,
                                 const int32_t *alpha, const int32_t *beta,
                                 double log2_budget, int32_t *mu, int32_t *nu) {
    if (M <= 0 || N <= 0) return;

    uint64_t row_max_stack[OZAKI_ACCU_STACK_THRESHOLD];
    accu_col_state_t col_stack[OZAKI_ACCU_STACK_THRESHOLD];
    uint64_t *row_max = (M <= OZAKI_ACCU_STACK_THRESHOLD)
        ? row_max_stack : (uint64_t *)malloc((size_t)M * sizeof(uint64_t));
    accu_col_state_t *col = (N <= OZAKI_ACCU_STACK_THRESHOLD)
        ? col_stack : (accu_col_state_t *)malloc((size_t)N * sizeof(accu_col_state_t));

    if (!row_max || !col) {
        if (row_max && row_max != row_max_stack) free(row_max);
        if (col && col != col_stack) free(col);

        uint64_t max_U = 0ULL;
        for (size_t pos = 0; pos < (size_t)M * (size_t)N; pos++) {
            if (U[pos] > max_U) max_U = U[pos];
        }
        int32_t k0 = max_U > 0ULL
            ? (int32_t)floor(0.5 * (log2_budget - log2((double)max_U))) : 0;
        for (int i = 0; i < M; i++) {
            uint64_t rmax = 0ULL;
            const uint64_t *row = U + (size_t)i * (size_t)N;
            for (int j = 0; j < N; j++) {
                if (row[j] > rmax) rmax = row[j];
            }
            mu[i] = k0;
            if (rmax > 0ULL) {
                double rmax_log2 = log2((double)rmax) + 2.0 * (double)k0;
                int32_t boost = (int32_t)floor(log2_budget - rmax_log2);
                if (boost > 0) mu[i] += boost;
            }
        }
        for (int j = 0; j < N; j++) {
            double cmax_log2 = -INFINITY;
            for (int i = 0; i < M; i++) {
                uint64_t uij = U[(size_t)i * (size_t)N + (size_t)j];
                if (uij > 0ULL) {
                    double l = log2((double)uij) + (double)(mu[i] + k0);
                    if (l > cmax_log2) cmax_log2 = l;
                }
            }
            nu[j] = k0 + beta[j];
            if (isfinite(cmax_log2)) {
                int32_t boost = (int32_t)floor(log2_budget - cmax_log2);
                if (boost > 0) nu[j] += boost;
            }
        }
        for (int i = 0; i < M; i++) mu[i] += alpha[i];
        return;
    }

    /* Single row-major pass computes per-row maxima and global max_U together. */
    uint64_t max_U = 0ULL;
    for (int i = 0; i < M; i++) {
        const uint64_t *row = U + (size_t)i * (size_t)N;
        uint64_t rmax = 0ULL;
        for (int j = 0; j < N; j++) {
            uint64_t uij = row[j];
            if (uij > rmax) rmax = uij;
        }
        row_max[i] = rmax;
        if (rmax > max_U) max_U = rmax;
    }

    int32_t k0 = max_U > 0ULL
        ? (int32_t)floor(0.5 * (log2_budget - log2((double)max_U))) : 0;

    /* Pass 1: every column has the same initial shift, so only one log per row is needed. */
    for (int i = 0; i < M; i++) {
        mu[i] = k0;
        if (row_max[i] > 0ULL) {
            double rmax_log2 = log2((double)row_max[i]) + 2.0 * (double)k0;
            int32_t boost = (int32_t)floor(log2_budget - rmax_log2);
            if (boost > 0) mu[i] += boost;
        }
    }

    /* Pass 2: row-major traversal with exact order-preserving float-bit key pruning. */
    for (int j = 0; j < N; j++) {
        col[j].cmax_log2 = -INFINITY;
        col[j].key = INT64_MIN + 16;
        col[j].u = 0ULL;
        col[j].s = 0;
        col[j].pad = 0;
    }
    for (int i = 0; i < M; i++) {
        const uint64_t *row = U + (size_t)i * (size_t)N;
        const int32_t row_shift = mu[i] + k0;
        if (row_shift >= -1000000 && row_shift <= 1000000) {
            const int64_t row_shift_key = (int64_t)row_shift * 4294967296LL;
            for (int j = 0; j < N; j++) {
                uint64_t uij = row[j];
                if (uij == 0ULL) continue;
                accu_col_state_t *st = &col[j];
                if (uij == st->u && row_shift == st->s) continue;
                double d = (double)uij;
                int64_t key = accu_u64_shift_key(d, row_shift_key);
                if (key + 16 < st->key) continue;
                double l = log2(d) + (double)row_shift;
                if (l > st->cmax_log2) {
                    st->cmax_log2 = l;
                    st->key = key;
                    st->u = uij;
                    st->s = row_shift;
                }
            }
        } else {
            for (int j = 0; j < N; j++) {
                uint64_t uij = row[j];
                if (uij == 0ULL) continue;
                accu_col_state_t *st = &col[j];
                double l = log2((double)uij) + (double)row_shift;
                if (l > st->cmax_log2) {
                    st->cmax_log2 = l;
                    st->key = INT64_MIN + 16;
                    st->u = uij;
                    st->s = row_shift;
                }
            }
        }
    }

    for (int j = 0; j < N; j++) {
        nu[j] = k0 + beta[j];
        if (isfinite(col[j].cmax_log2)) {
            int32_t boost = (int32_t)floor(log2_budget - col[j].cmax_log2);
            if (boost > 0) nu[j] += boost;
        }
    }
    for (int i = 0; i < M; i++) mu[i] += alpha[i];

    if (row_max != row_max_stack) free(row_max);
    if (col != col_stack) free(col);
}

void ozaki_accu_shifts_from_bound_i32(int M, int N, const int32_t *U,
                                      const int32_t *alpha, const int32_t *beta,
                                      double log2_budget, int32_t *mu, int32_t *nu) {
    if (M <= 0 || N <= 0) return;

    uint32_t row_max_stack[OZAKI_ACCU_STACK_THRESHOLD];
    accu_col_state_t col_stack[OZAKI_ACCU_STACK_THRESHOLD];
    uint32_t *row_max = (M <= OZAKI_ACCU_STACK_THRESHOLD)
        ? row_max_stack : (uint32_t *)malloc((size_t)M * sizeof(uint32_t));
    accu_col_state_t *col = (N <= OZAKI_ACCU_STACK_THRESHOLD)
        ? col_stack : (accu_col_state_t *)malloc((size_t)N * sizeof(accu_col_state_t));

    if (!row_max || !col) {
        if (row_max && row_max != row_max_stack) free(row_max);
        if (col && col != col_stack) free(col);

        uint32_t max_U = 0U;
        for (size_t pos = 0; pos < (size_t)M * (size_t)N; pos++) {
            uint32_t v = U[pos] > 0 ? (uint32_t)U[pos] : 0U;
            if (v > max_U) max_U = v;
        }
        int32_t k0 = max_U > 0U
            ? (int32_t)floor(0.5 * (log2_budget - log2((double)max_U))) : 0;
        for (int i = 0; i < M; i++) {
            uint32_t rmax = 0U;
            const int32_t *row = U + (size_t)i * (size_t)N;
            for (int j = 0; j < N; j++) {
                uint32_t v = row[j] > 0 ? (uint32_t)row[j] : 0U;
                if (v > rmax) rmax = v;
            }
            mu[i] = k0;
            if (rmax > 0U) {
                double rmax_log2 = log2((double)rmax) + 2.0 * (double)k0;
                int32_t boost = (int32_t)floor(log2_budget - rmax_log2);
                if (boost > 0) mu[i] += boost;
            }
        }
        for (int j = 0; j < N; j++) {
            double cmax_log2 = -INFINITY;
            for (int i = 0; i < M; i++) {
                int32_t raw = U[(size_t)i * (size_t)N + (size_t)j];
                if (raw > 0) {
                    double l = log2((double)(uint32_t)raw) + (double)(mu[i] + k0);
                    if (l > cmax_log2) cmax_log2 = l;
                }
            }
            nu[j] = k0 + beta[j];
            if (isfinite(cmax_log2)) {
                int32_t boost = (int32_t)floor(log2_budget - cmax_log2);
                if (boost > 0) nu[j] += boost;
            }
        }
        for (int i = 0; i < M; i++) mu[i] += alpha[i];
        return;
    }

    uint32_t max_U = 0U;
    for (int i = 0; i < M; i++) {
        const int32_t *row = U + (size_t)i * (size_t)N;
        uint32_t rmax = 0U;
        for (int j = 0; j < N; j++) {
            int32_t raw = row[j];
            if (raw > 0 && (uint32_t)raw > rmax) rmax = (uint32_t)raw;
        }
        row_max[i] = rmax;
        if (rmax > max_U) max_U = rmax;
    }

    int32_t k0 = max_U > 0U
        ? (int32_t)floor(0.5 * (log2_budget - log2((double)max_U))) : 0;

    for (int i = 0; i < M; i++) {
        mu[i] = k0;
        if (row_max[i] > 0U) {
            double rmax_log2 = log2((double)row_max[i]) + 2.0 * (double)k0;
            int32_t boost = (int32_t)floor(log2_budget - rmax_log2);
            if (boost > 0) mu[i] += boost;
        }
    }

    for (int j = 0; j < N; j++) {
        col[j].cmax_log2 = -INFINITY;
        col[j].key = INT64_MIN + 16;
        col[j].u = 0ULL;
        col[j].s = 0;
        col[j].pad = 0;
    }
    for (int i = 0; i < M; i++) {
        const int32_t *row = U + (size_t)i * (size_t)N;
        const int32_t row_shift = mu[i] + k0;
        if (row_shift >= -1000000 && row_shift <= 1000000) {
            const int64_t row_shift_key = (int64_t)row_shift * 4294967296LL;
            for (int j = 0; j < N; j++) {
                int32_t raw = row[j];
                if (raw <= 0) continue;
                uint64_t uij = (uint64_t)(uint32_t)raw;
                accu_col_state_t *st = &col[j];
                if (uij == st->u && row_shift == st->s) continue;
                double d = (double)uij;
                int64_t key = accu_u64_shift_key(d, row_shift_key);
                if (key + 16 < st->key) continue;
                double l = log2(d) + (double)row_shift;
                if (l > st->cmax_log2) {
                    st->cmax_log2 = l;
                    st->key = key;
                    st->u = uij;
                    st->s = row_shift;
                }
            }
        } else {
            for (int j = 0; j < N; j++) {
                int32_t raw = row[j];
                if (raw <= 0) continue;
                uint64_t uij = (uint64_t)(uint32_t)raw;
                accu_col_state_t *st = &col[j];
                double l = log2((double)uij) + (double)row_shift;
                if (l > st->cmax_log2) {
                    st->cmax_log2 = l;
                    st->key = INT64_MIN + 16;
                    st->u = uij;
                    st->s = row_shift;
                }
            }
        }
    }

    for (int j = 0; j < N; j++) {
        nu[j] = k0 + beta[j];
        if (isfinite(col[j].cmax_log2)) {
            int32_t boost = (int32_t)floor(log2_budget - col[j].cmax_log2);
            if (boost > 0) nu[j] += boost;
        }
    }
    for (int i = 0; i < M; i++) mu[i] += alpha[i];

    if (row_max != row_max_stack) free(row_max);
    if (col != col_stack) free(col);
}

static int compute_accu_shifts_strided(
    int M, int N, int K,
    const double *A, size_t a_row_stride, size_t a_col_stride,
    const double *B, size_t b_row_stride, size_t b_col_stride,
    const ozaki_moduli_table_t *tbl,
    int32_t *mu, int32_t *nu) {
    double log2_budget = ozaki_scaling_log2_budget(tbl);
    if (!isfinite(log2_budget)) return -1;
    if (ozaki_compute_shifts_workspace_bytes(M, N, K, OZAKI_SCALE_ACCU) == SIZE_MAX) return -2;

    int32_t *alpha = (int32_t *)calloc((size_t)M, sizeof(int32_t));
    int32_t *beta  = (int32_t *)calloc((size_t)N, sizeof(int32_t));
    uint8_t *Au8   = (uint8_t *)calloc((size_t)M * (size_t)K, sizeof(uint8_t));
    uint8_t *Bu8   = (uint8_t *)calloc((size_t)N * (size_t)K, sizeof(uint8_t));
    uint64_t *U    = (uint64_t *)calloc((size_t)M * (size_t)N, sizeof(uint64_t));
    if (!alpha || !beta || !Au8 || !Bu8 || !U) {
        free(alpha); free(beta); free(Au8); free(Bu8); free(U);
        return -2;
    }

    for (int i = 0; i < M; i++) {
        size_t row_off = (size_t)i * a_row_stride;
        double rmax = 0.0;
        for (int k = 0; k < K; k++) {
            double v = fabs(A[row_off + (size_t)k * a_col_stride]);
            if (v > rmax) rmax = v;
        }
        if (rmax == 0.0) {
            alpha[i] = 0;
        } else {
            int ea = 0;
            (void)frexp(rmax, &ea); /* rmax < 2^ea, rmax >= 2^(ea-1) */
            alpha[i] = 7 - ea; /* max scaled in [64, 128) -> uint8 <= 128 */
            for (int k = 0; k < K; k++) {
                Au8[(size_t)i * K + k] = accu_ceil_scaled(A[row_off + (size_t)k * a_col_stride], alpha[i]);
            }
        }
    }

    for (int j = 0; j < N; j++) {
        size_t col_off = (size_t)j * b_col_stride;
        double cmax = 0.0;
        for (int k = 0; k < K; k++) {
            double v = fabs(B[(size_t)k * b_row_stride + col_off]);
            if (v > cmax) cmax = v;
        }
        if (cmax == 0.0) {
            beta[j] = 0;
        } else {
            int eb = 0;
            (void)frexp(cmax, &eb);
            beta[j] = 7 - eb;
            for (int k = 0; k < K; k++) {
                Bu8[(size_t)j * K + k] = accu_ceil_scaled(B[(size_t)k * b_row_stride + col_off], beta[j]);
            }
        }
    }

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            uint64_t acc = 0ULL;
            const uint8_t *arow = &Au8[(size_t)i * K];
            const uint8_t *bcol = &Bu8[(size_t)j * K];
            for (int k = 0; k < K; k++) {
                acc += (uint64_t)arow[k] * (uint64_t)bcol[k];
            }
            U[(size_t)i * N + j] = acc;
        }
    }

    ozaki_accu_shifts_from_bound(M, N, U, alpha, beta, log2_budget, mu, nu);
    free(alpha); free(beta); free(Au8); free(Bu8); free(U);
    return 0;
}

static int check_all_finite(const double *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(p[i])) {
            return -1;
        }
    }
    return 0;
}

static int check_all_finite_strided(
    int rows, int cols,
    const double *p, size_t row_stride, size_t col_stride) {
    for (int i = 0; i < rows; i++) {
        size_t row_off = (size_t)i * row_stride;
        for (int j = 0; j < cols; j++) {
            if (!isfinite(p[row_off + (size_t)j * col_stride])) {
                return -1;
            }
        }
    }
    return 0;
}

int ozaki_compute_shifts_strided_finite(
    int M, int N, int K,
    const double *A, size_t a_row_stride, size_t a_col_stride,
    const double *B, size_t b_row_stride, size_t b_col_stride,
    const ozaki_moduli_table_t *table, ozaki_scale_mode_t scale_mode,
    int32_t *mu, int32_t *nu) {
    if (!A || !B || !table || !mu || !nu || M <= 0 || N <= 0 || K <= 0) {
        return -1;
    }
    return (scale_mode == OZAKI_SCALE_ACCU)
        ? compute_accu_shifts_strided(M, N, K, A, a_row_stride, a_col_stride,
                                      B, b_row_stride, b_col_stride, table, mu, nu)
        : compute_fast_shifts_strided(M, N, K, A, a_row_stride, a_col_stride,
                                      B, b_row_stride, b_col_stride, table, mu, nu);
}

int ozaki_compute_shifts_finite(int M, int N, int K, const double *A, const double *B,
                                const ozaki_moduli_table_t *table, ozaki_scale_mode_t scale_mode,
                                int32_t *mu, int32_t *nu) {
    return ozaki_compute_shifts_strided_finite(
        M, N, K, A, (size_t)K, 1, B, (size_t)N, 1, table, scale_mode, mu, nu);
}

int ozaki_compute_shifts(
    int M, int N, int K,
    const double *A, const double *B,
    const ozaki_moduli_table_t *table,
    ozaki_scale_mode_t scale_mode,
    int32_t *mu_out, int32_t *nu_out) {
    if (!A || !B || !table || !mu_out || !nu_out || M <= 0 || N <= 0 || K <= 0) {
        return -1;
    }
    if (check_all_finite(A, (size_t)M * (size_t)K) != 0 ||
        check_all_finite(B, (size_t)K * (size_t)N) != 0) {
        return -1;
    }
    return ozaki_compute_shifts_finite(M, N, K, A, B, table, scale_mode, mu_out, nu_out);
}

static void crt_reconstruct_exact_int_alpha(
    const ozaki_moduli_table_t *tbl,
    const uint8_t *res,
    int shift_scale,
    const ozaki_alpha_decomp_t *alpha_dec,
    ozaki_u32pair_t *out_f64,
    int *out_sign,
    uint16_t *out_mag,
    int *out_nlimbs) {
    uint16_t Y[OZAKI_MAX_LIMBS];
    int nY = 0;
    memset(Y, 0, sizeof(Y));

    for (int t = 0; t < tbl->s; t++) {
        if (res[t] == 0U) continue;
        uint16_t term[OZAKI_MAX_LIMBS];
        int nterm = 0;
        limbs_mul_u16_local(tbl->Mi_yi_limbs[t], tbl->Mi_yi_nlimbs[t], (uint16_t)res[t], term, &nterm);
        ozaki_limbs_add(Y, nY, term, nterm, Y, &nY);
    }

    /* Reduce Y mod M by binary-weighted multiples of M (Y < sum(m_t) * M <= 6144 * M < 2^13 * M) */
    uint16_t multM[16][OZAKI_MAX_LIMBS];
    int nMult[16];
    memcpy(multM[0], tbl->M_limbs, (size_t)tbl->M_nlimbs * sizeof(uint16_t));
    nMult[0] = tbl->M_nlimbs;
    int top_b = 0;
    while (top_b < 15 && ozaki_limbs_cmp(multM[top_b], nMult[top_b], Y, nY) < 0) {
        ozaki_limbs_add(multM[top_b], nMult[top_b], multM[top_b], nMult[top_b],
                        multM[top_b + 1], &nMult[top_b + 1]);
        top_b++;
    }
    for (int b = top_b; b >= 0; b--) {
        if (ozaki_limbs_cmp(Y, nY, multM[b], nMult[b]) >= 0) {
            ozaki_limbs_sub(Y, nY, multM[b], nMult[b], Y, &nY);
        }
    }

    int sign = 0;
    uint16_t mag[OZAKI_MAX_LIMBS];
    int nmag = 0;
    if (ozaki_limbs_cmp(Y, nY, tbl->M_half_limbs, tbl->M_half_nlimbs) > 0) {
        sign = 1;
        ozaki_limbs_sub(tbl->M_limbs, tbl->M_nlimbs, Y, nY, mag, &nmag);
    } else {
        sign = 0;
        nmag = nY;
        for (int i = 0; i < nY; i++) mag[i] = Y[i];
    }

    if (out_sign) *out_sign = sign;
    if (out_mag && out_nlimbs) {
        *out_nlimbs = nmag;
        for (int i = 0; i < nmag; i++) out_mag[i] = mag[i];
    }
    *out_f64 = alpha_dec
        ? ozaki_limbs_mul_alpha_to_f64_rne(sign, mag, nmag, shift_scale, alpha_dec)
        : ozaki_limbs_to_f64_rne(sign, mag, nmag, shift_scale);
}

static void crt_reconstruct_exact_int(
    const ozaki_moduli_table_t *tbl,
    const uint8_t *res,
    int shift_scale,
    ozaki_u32pair_t *out_f64,
    int *out_sign,
    uint16_t *out_mag,
    int *out_nlimbs) {
    crt_reconstruct_exact_int_alpha(tbl, res, shift_scale, NULL, out_f64, out_sign, out_mag, out_nlimbs);
}

static void crt_reconstruct_limb16_alpha(
    const ozaki_moduli_table_t *tbl,
    const uint8_t *res,
    int shift_scale,
    const ozaki_alpha_decomp_t *alpha_dec,
    ozaki_u32pair_t *out_f64) {
    uint16_t Y[OZAKI_MAX_LIMBS];
    int nY = 0;
    memset(Y, 0, sizeof(Y));
    float f_approx = 0.0f;

    for (int t = 0; t < tbl->s; t++) {
        uint8_t ct = res[t];
        if (ct == 0U) continue;
        uint16_t term[OZAKI_MAX_LIMBS];
        int nterm = 0;
        limbs_mul_u16_local(tbl->Mi_yi_limbs[t], tbl->Mi_yi_nlimbs[t], (uint16_t)ct, term, &nterm);
        ozaki_limbs_add(Y, nY, term, nterm, Y, &nY);
        f_approx += (float)ct * tbl->q_weight_f32[t];
    }

    int q = (int)floorf(f_approx + 0.5f);
    if (q < 0) q = 0;

    uint16_t Q[OZAKI_MAX_LIMBS];
    int nQ = 0;
    limbs_mul_u16_local(tbl->M_limbs, tbl->M_nlimbs, (uint16_t)q, Q, &nQ);

    int sign = 0;
    uint16_t mag[OZAKI_MAX_LIMBS];
    int nmag = 0;
    if (ozaki_limbs_cmp(Y, nY, Q, nQ) >= 0) {
        sign = 0;
        ozaki_limbs_sub(Y, nY, Q, nQ, mag, &nmag);
    } else {
        sign = 1;
        ozaki_limbs_sub(Q, nQ, Y, nY, mag, &nmag);
    }

    /* Single centering guard if true value is near +-M/2 */
    if (ozaki_limbs_cmp(mag, nmag, tbl->M_half_limbs, tbl->M_half_nlimbs) > 0) {
        ozaki_limbs_sub(tbl->M_limbs, tbl->M_nlimbs, mag, nmag, mag, &nmag);
        sign = 1 - sign;
    }

    *out_f64 = alpha_dec
        ? ozaki_limbs_mul_alpha_to_f64_rne(sign, mag, nmag, shift_scale, alpha_dec)
        : ozaki_limbs_to_f64_rne(sign, mag, nmag, shift_scale);
}

static void crt_reconstruct_limb16(
    const ozaki_moduli_table_t *tbl,
    const uint8_t *res,
    int shift_scale,
    ozaki_u32pair_t *out_f64) {
    crt_reconstruct_limb16_alpha(tbl, res, shift_scale, NULL, out_f64);
}

static void crt_reconstruct_fixed_mod1_alpha(
    const ozaki_moduli_table_t *tbl,
    const uint8_t *res,
    int words, /* 3 for 96-bit, 4 for 128-bit */
    int shift_scale,
    const ozaki_alpha_decomp_t *alpha_dec,
    ozaki_u32pair_t *out_f64) {
    /* Fall back to universal exact LIMB16 outside the provable integer-recovery range */
    if (!ozaki_fixed_mod1_is_exact_safe(tbl, words)) {
        crt_reconstruct_limb16_alpha(tbl, res, shift_scale, alpha_dec, out_f64);
        return;
    }

    uint32_t acc[4] = {0U, 0U, 0U, 0U};

    for (int t = 0; t < tbl->s; t++) {
        uint64_t ct = (uint64_t)res[t];
        if (ct == 0ULL) continue;
        const uint32_t *w = (words == 3) ? tbl->fixed96_w[t] : tbl->fixed128_w[t];
        uint64_t carry = 0ULL;
        for (int i = 0; i < words; i++) {
            uint64_t prod = (uint64_t)acc[i] + ct * (uint64_t)w[i] + carry;
            acc[i] = (uint32_t)(prod & 0xFFFFFFFFULL);
            carry = prod >> 32;
        }
        /* Natural mod 2^(32*words) wraparound drops high carry */
    }

    int sign = ((acc[words - 1] >> 31) != 0U) ? 1 : 0;
    if (sign) {
        uint64_t borrow = 0ULL;
        for (int i = 0; i < words; i++) {
            uint64_t v = (uint64_t)acc[i] + borrow;
            uint64_t neg = (0x100000000ULL - v) & 0xFFFFFFFFULL;
            acc[i] = (uint32_t)neg;
            borrow = (v != 0ULL) ? 1ULL : 0ULL;
        }
    }

    uint16_t abs_u16[8];
    int n_abs = 0;
    for (int i = 0; i < words; i++) {
        abs_u16[2 * i]     = (uint16_t)(acc[i] & 0xFFFFU);
        abs_u16[2 * i + 1] = (uint16_t)(acc[i] >> 16);
    }
    n_abs = trim_limbs_local(abs_u16, words * 2);

    uint16_t prod_limbs[OZAKI_MAX_LIMBS * 2];
    int nprod = 0;
    ozaki_limbs_mul(abs_u16, n_abs, tbl->M_limbs, tbl->M_nlimbs, prod_limbs, &nprod);

    /* Round prod_limbs / 2^(32*words) to nearest integer (RNE on ties) before FP64 packing */
    int frac_limbs = words * 2;
    uint16_t int_limbs[OZAKI_MAX_LIMBS + 2];
    memset(int_limbs, 0, sizeof(int_limbs));
    int n_int = 0;
    if (nprod > frac_limbs) {
        n_int = nprod - frac_limbs;
        for (int i = 0; i < n_int; i++) {
            int_limbs[i] = prod_limbs[frac_limbs + i];
        }
    }
    uint32_t half_bit = ((frac_limbs - 1) < nprod) ? ((uint32_t)(prod_limbs[frac_limbs - 1] >> 15) & 1U) : 0U;
    uint32_t low_sticky = (((frac_limbs - 1) < nprod) && ((prod_limbs[frac_limbs - 1] & 0x7FFFU) != 0U)) ? 1U : 0U;
    if (!low_sticky) {
        int lim = (frac_limbs - 1 < nprod) ? (frac_limbs - 1) : nprod;
        for (int i = 0; i < lim; i++) {
            if (prod_limbs[i] != 0U) {
                low_sticky = 1U;
                break;
            }
        }
    }
    uint32_t int_lsb = (n_int > 0) ? ((uint32_t)int_limbs[0] & 1U) : 0U;
    if (half_bit && (low_sticky || int_lsb)) {
        uint32_t carry = 1U;
        for (int i = 0; i < n_int; i++) {
            uint32_t v = (uint32_t)int_limbs[i] + carry;
            int_limbs[i] = (uint16_t)(v & 0xFFFFU);
            carry = v >> 16;
            if (!carry) break;
        }
        if (carry && n_int < OZAKI_MAX_LIMBS + 2) {
            int_limbs[n_int++] = (uint16_t)carry;
        }
    }
    n_int = trim_limbs_local(int_limbs, n_int);
    if (n_int == 0) sign = 0;

    *out_f64 = alpha_dec
        ? ozaki_limbs_mul_alpha_to_f64_rne(sign, int_limbs, n_int, shift_scale, alpha_dec)
        : ozaki_limbs_to_f64_rne(sign, int_limbs, n_int, shift_scale);
}

static void crt_reconstruct_fixed_mod1(
    const ozaki_moduli_table_t *tbl,
    const uint8_t *res,
    int words, /* 3 for 96-bit, 4 for 128-bit */
    int shift_scale,
    ozaki_u32pair_t *out_f64) {
    crt_reconstruct_fixed_mod1_alpha(tbl, res, words, shift_scale, NULL, out_f64);
}

static inline void df32_two_sum(float a, float b, float *s, float *e) {
    float sum = a + b;
    float v = sum - a;
    *s = sum;
    *e = (a - (sum - v)) + (b - v);
}

static inline void df32_two_prod(float a, float b, float *p, float *e) {
    float prod = a * b;
    *p = prod;
    *e = fmaf(a, b, -prod);
}

static void crt_reconstruct_df32(
    const ozaki_moduli_table_t *tbl,
    const uint8_t *res,
    int shift_scale,
    ozaki_u32pair_t *out_f64,
    int *out_all_zero) {
    float sum_hi = 0.0f;
    float sum_lo = 0.0f;
    int all_zero = 1;

    for (int t = 0; t < tbl->s; t++) {
        uint8_t ct = res[t];
        if (ct == 0U) continue;
        all_zero = 0;
        float fc = (float)ct;
        float p_hi, p_lo;
        df32_two_prod(fc, tbl->df32_w_hi[t], &p_hi, &p_lo);
        p_lo += fc * tbl->df32_w_lo[t];

        float s1, e1;
        df32_two_sum(sum_hi, p_hi, &s1, &e1);
        float s2, e2;
        df32_two_sum(sum_lo, p_lo + e1, &s2, &e2);
        df32_two_sum(s1, s2, &sum_hi, &sum_lo);
        sum_lo += e2;
    }

    if (out_all_zero) {
        *out_all_zero = all_zero;
    }
    if (all_zero) {
        *out_f64 = ozaki_f64_pack_u32(0, 0, 0ULL);
        return;
    }

    /* Reduce modulo 1 into [-0.5, 0.5] */
    float q = nearbyintf(sum_hi);
    float r_hi, r_lo;
    df32_two_sum(sum_hi, -q, &r_hi, &r_lo);
    df32_two_sum(r_hi, sum_lo + r_lo, &sum_hi, &sum_lo);
    if (sum_hi > 0.5f) {
        df32_two_sum(sum_hi, -1.0f, &r_hi, &r_lo);
        df32_two_sum(r_hi, sum_lo + r_lo, &sum_hi, &sum_lo);
    } else if (sum_hi <= -0.5f) {
        df32_two_sum(sum_hi, 1.0f, &r_hi, &r_lo);
        df32_two_sum(r_hi, sum_lo + r_lo, &sum_hi, &sum_lo);
    }

    double frac = (double)sum_hi + (double)sum_lo;
    double M_approx = limbs_to_approx_f64(tbl->M_limbs, tbl->M_nlimbs);
    double val = ldexp(frac * M_approx, shift_scale);
    *out_f64 = ozaki_f64_to_u32pair(val);
}

ozaki_trace_t *ozaki_trace_alloc(int M, int N, int K, int s) {
    if (M <= 0 || N <= 0 || K <= 0 || s <= 0 || s > OZAKI_MAX_MODULI) {
        return NULL;
    }
    size_t s_sz = (size_t)s;
    size_t m_sz = (size_t)M;
    size_t n_sz = (size_t)N;
    size_t k_sz = (size_t)K;
    if (m_sz > SIZE_MAX / k_sz || s_sz > SIZE_MAX / (m_sz * k_sz) ||
        n_sz > SIZE_MAX / k_sz || s_sz > SIZE_MAX / (n_sz * k_sz) ||
        m_sz > SIZE_MAX / n_sz || s_sz > SIZE_MAX / (m_sz * n_sz) ||
        (m_sz * n_sz) > SIZE_MAX / sizeof(double)) {
        return NULL;
    }
    ozaki_trace_t *tr = (ozaki_trace_t *)calloc(1, sizeof(ozaki_trace_t));
    if (!tr) return NULL;
    tr->M = M; tr->N = N; tr->K = K; tr->s = s;
    tr->A_mod       = (int8_t *)calloc(s_sz * m_sz * k_sz, sizeof(int8_t));
    tr->B_mod       = (int8_t *)calloc(s_sz * n_sz * k_sz, sizeof(int8_t));
    tr->C_rem       = (uint8_t *)calloc(s_sz * m_sz * n_sz, sizeof(uint8_t));
    tr->Z_exact_i64 = (int64_t *)calloc(m_sz * n_sz, sizeof(int64_t));
    tr->C_layer2    = (double *)calloc(m_sz * n_sz, sizeof(double));
    tr->C_layer3    = (double *)calloc(m_sz * n_sz, sizeof(double));
    tr->mu_A        = (int32_t *)calloc(m_sz, sizeof(int32_t));
    tr->nu_B        = (int32_t *)calloc(n_sz, sizeof(int32_t));
    if (!tr->A_mod || !tr->B_mod || !tr->C_rem || !tr->Z_exact_i64 ||
        !tr->C_layer2 || !tr->C_layer3 || !tr->mu_A || !tr->nu_B) {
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

#define OZAKI_CPU_MAX_SAFE_K_BLOCK 131071

static int crt_exp2_scale(int32_t mu, int32_t nu) {
    int64_t scale = -((int64_t)mu + (int64_t)nu);
    /* Beyond the int range, clamping preserves binary64 underflow or overflow. */
    if (scale < INT_MIN) return INT_MIN;
    if (scale > INT_MAX) return INT_MAX;
    return (int)scale;
}

static int run_ozaki_internal(
    int M, int N, int K,
    const double *A, const double *B, double *C,
    const ozaki_moduli_table_t *tbl,
    ozaki_scale_mode_t scale_mode,
    ozaki_crt_mode_t crt_mode,
    ozaki_encode_mode_t enc_mode,
    int k_block_size,
    const int32_t *override_mu,
    const int32_t *override_nu,
    ozaki_trace_t *opt_trace) {
    if (!A || !B || !C || !tbl || M <= 0 || N <= 0 || K <= 0 ||
        tbl->s <= 0 || tbl->s > OZAKI_MAX_MODULI ||
        (scale_mode != OZAKI_SCALE_FAST && scale_mode != OZAKI_SCALE_ACCU) ||
        (crt_mode < OZAKI_CRT_EXACT_INT || crt_mode > OZAKI_CRT_DF32) ||
        (enc_mode != OZAKI_ENCODE_NATIVE_F64 && enc_mode != OZAKI_ENCODE_U32_BITOPS) ||
        k_block_size < 0) {
        return -1;
    }
    int s = tbl->s;
    if (opt_trace) {
        if (opt_trace->M != M || opt_trace->N != N || opt_trace->K != K || opt_trace->s != s ||
            !opt_trace->A_mod || !opt_trace->B_mod || !opt_trace->C_rem ||
            !opt_trace->Z_exact_i64 || !opt_trace->C_layer2 || !opt_trace->C_layer3 ||
            !opt_trace->mu_A || !opt_trace->nu_B) {
            return -1;
        }
    }

    size_t s_sz = (size_t)s;
    size_t m_sz = (size_t)M;
    size_t n_sz = (size_t)N;
    size_t k_sz = (size_t)K;
    if (m_sz > SIZE_MAX / k_sz || s_sz > SIZE_MAX / (m_sz * k_sz) ||
        n_sz > SIZE_MAX / k_sz || s_sz > SIZE_MAX / (n_sz * k_sz) ||
        m_sz > SIZE_MAX / n_sz || s_sz > SIZE_MAX / (m_sz * n_sz)) {
        return -2;
    }
    if (check_all_finite(A, m_sz * k_sz) != 0 ||
        check_all_finite(B, k_sz * n_sz) != 0) {
        return -1;
    }

    int k_block = (k_block_size > 0) ? k_block_size : 65536;
    if (k_block > OZAKI_CPU_MAX_SAFE_K_BLOCK) {
        k_block = OZAKI_CPU_MAX_SAFE_K_BLOCK;
    }

    int32_t *mu = (int32_t *)calloc(m_sz, sizeof(int32_t));
    int32_t *nu = (int32_t *)calloc(n_sz, sizeof(int32_t));
    int8_t  *A_mod = (int8_t *)calloc(s_sz * m_sz * k_sz, sizeof(int8_t));
    int8_t  *B_mod = (int8_t *)calloc(s_sz * n_sz * k_sz, sizeof(int8_t));
    uint8_t *C_rem = (uint8_t *)calloc(s_sz * m_sz * n_sz, sizeof(uint8_t));
    if (!mu || !nu || !A_mod || !B_mod || !C_rem) {
        free(mu); free(nu); free(A_mod); free(B_mod); free(C_rem);
        return -2;
    }

    if (override_mu && override_nu) {
        memcpy(mu, override_mu, m_sz * sizeof(int32_t));
        memcpy(nu, override_nu, n_sz * sizeof(int32_t));
    } else {
        int rc = ozaki_compute_shifts_finite(M, N, K, A, B, tbl, scale_mode, mu, nu);
        if (rc != 0) {
            free(mu); free(nu); free(A_mod); free(B_mod); free(C_rem);
            return rc;
        }
    }

    /* Optional Layer 2 wide-integer storage only when trace requested */
    int *a_sign = NULL, *b_sign = NULL, *a_nlimbs = NULL, *b_nlimbs = NULL;
    uint16_t *a_limbs = NULL, *b_limbs = NULL;
    if (opt_trace) {
        size_t mk_sz = m_sz * k_sz;
        size_t nk_sz = n_sz * k_sz;
        if (mk_sz > SIZE_MAX / ((size_t)OZAKI_MAX_LIMBS * sizeof(uint16_t)) ||
            nk_sz > SIZE_MAX / ((size_t)OZAKI_MAX_LIMBS * sizeof(uint16_t)) ||
            mk_sz > SIZE_MAX / sizeof(int) ||
            nk_sz > SIZE_MAX / sizeof(int)) {
            free(mu); free(nu); free(A_mod); free(B_mod); free(C_rem);
            return -2;
        }
        a_sign   = (int *)calloc(mk_sz, sizeof(int));
        b_sign   = (int *)calloc(nk_sz, sizeof(int));
        a_nlimbs = (int *)calloc(mk_sz, sizeof(int));
        b_nlimbs = (int *)calloc(nk_sz, sizeof(int));
        a_limbs  = (uint16_t *)calloc(mk_sz * OZAKI_MAX_LIMBS, sizeof(uint16_t));
        b_limbs  = (uint16_t *)calloc(nk_sz * OZAKI_MAX_LIMBS, sizeof(uint16_t));
        if (!a_sign || !b_sign || !a_nlimbs || !b_nlimbs || !a_limbs || !b_limbs) {
            free(mu); free(nu); free(A_mod); free(B_mod); free(C_rem);
            free(a_sign); free(b_sign); free(a_nlimbs); free(b_nlimbs); free(a_limbs); free(b_limbs);
            return -2;
        }
    }

    /* Encode A (M x K) into s planes */
    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            int8_t res_tmp[OZAKI_MAX_MODULI];
            size_t idx = (size_t)i * K + k;
            int sg = 0, nl = 0;
            uint16_t *mag_ptr = a_limbs ? &a_limbs[idx * OZAKI_MAX_LIMBS] : NULL;
            int rc = (enc_mode == OZAKI_ENCODE_U32_BITOPS)
                ? ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(A[idx]), mu[i], s, tbl->m,
                                            res_tmp, &sg, mag_ptr, &nl)
                : ozaki_native_f64_encode_elem(A[idx], mu[i], s, tbl->m,
                                               res_tmp, &sg, mag_ptr, &nl);
            if (rc != 0) {
                free(mu); free(nu); free(A_mod); free(B_mod); free(C_rem);
                free(a_sign); free(b_sign); free(a_nlimbs); free(b_nlimbs); free(a_limbs); free(b_limbs);
                return rc;
            }
            if (opt_trace) {
                a_sign[idx] = sg;
                a_nlimbs[idx] = nl;
            }
            for (int t = 0; t < s; t++) {
                A_mod[((size_t)t * M + i) * K + k] = res_tmp[t];
            }
        }
    }

    /* Encode B (K x N, stored N x K) into s planes */
    for (int j = 0; j < N; j++) {
        for (int k = 0; k < K; k++) {
            int8_t res_tmp[OZAKI_MAX_MODULI];
            size_t b_src_idx = (size_t)k * N + j;
            size_t b_dst_idx = (size_t)j * K + k;
            int sg = 0, nl = 0;
            uint16_t *mag_ptr = b_limbs ? &b_limbs[b_dst_idx * OZAKI_MAX_LIMBS] : NULL;
            int rc = (enc_mode == OZAKI_ENCODE_U32_BITOPS)
                ? ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(B[b_src_idx]), nu[j], s, tbl->m,
                                            res_tmp, &sg, mag_ptr, &nl)
                : ozaki_native_f64_encode_elem(B[b_src_idx], nu[j], s, tbl->m,
                                               res_tmp, &sg, mag_ptr, &nl);
            if (rc != 0) {
                free(mu); free(nu); free(A_mod); free(B_mod); free(C_rem);
                free(a_sign); free(b_sign); free(a_nlimbs); free(b_nlimbs); free(a_limbs); free(b_limbs);
                return rc;
            }
            if (opt_trace) {
                b_sign[b_dst_idx] = sg;
                b_nlimbs[b_dst_idx] = nl;
            }
            for (int t = 0; t < s; t++) {
                B_mod[((size_t)t * N + j) * K + k] = res_tmp[t];
            }
        }
    }

    /* Modular INT8 GEMMs with K-blocking and Barrett reduction */
    for (int t = 0; t < s; t++) {
        uint16_t mt = tbl->m[t];
        uint64_t recip = tbl->barrett_recip[t];
        const int8_t *At = &A_mod[(size_t)t * M * K];
        const int8_t *Bt = &B_mod[(size_t)t * N * K];
        uint8_t *Ct = &C_rem[(size_t)t * M * N];

        for (int i = 0; i < M; i++) {
            const int8_t *arow = &At[(size_t)i * K];
            for (int j = 0; j < N; j++) {
                const int8_t *bcol = &Bt[(size_t)j * K];
                int32_t block_sum = 0;
                int32_t total_rem = 0;
                for (int k = 0; k < K; k++) {
                    block_sum += (int32_t)arow[k] * (int32_t)bcol[k];
                    if (((k + 1) % k_block) == 0 || (k + 1) == K) {
                        uint8_t br = ozaki_barrett_mod_i32(block_sum, mt, recip);
                        total_rem = (int32_t)ozaki_barrett_mod_i32(total_rem + (int32_t)br, mt, recip);
                        block_sum = 0;
                    }
                }
                Ct[(size_t)i * N + j] = (uint8_t)total_rem;
            }
        }
    }

    /* Layer 2 exact scaled integer dot product if trace requested */
    if (opt_trace) {
        opt_trace->range_violations = 0;
        opt_trace->Z_exact_overflow = 0;
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                int z_sign = 0;
                uint16_t z_mag[OZAKI_MAX_LIMBS * 2];
                int z_nlimbs = 0;
                uint16_t abs_sum[OZAKI_MAX_LIMBS * 2];
                int abs_nlimbs = 0;
                int abs_overflow = 0;

                for (int k = 0; k < K; k++) {
                    size_t ia = (size_t)i * K + k;
                    size_t ib = (size_t)j * K + k;
                    if (a_nlimbs[ia] == 0 || b_nlimbs[ib] == 0) continue;

                    uint16_t prod[OZAKI_MAX_LIMBS * 2];
                    int nprod = 0;
                    ozaki_limbs_mul(&a_limbs[ia * OZAKI_MAX_LIMBS], a_nlimbs[ia],
                                    &b_limbs[ib * OZAKI_MAX_LIMBS], b_nlimbs[ib],
                                    prod, &nprod);
                    if (!abs_overflow &&
                        limbs_add_checked_2x(abs_sum, abs_nlimbs, prod, nprod, abs_sum, &abs_nlimbs) != 0) {
                        abs_overflow = 1;
                    }

                    int psign = a_sign[ia] ^ b_sign[ib];
                    if (z_nlimbs == 0) {
                        z_sign = psign;
                        z_nlimbs = nprod;
                        for (int l = 0; l < nprod; l++) z_mag[l] = prod[l];
                    } else if (psign == z_sign) {
                        if (limbs_add_checked_2x(z_mag, z_nlimbs, prod, nprod, z_mag, &z_nlimbs) != 0) {
                            free(mu); free(nu); free(A_mod); free(B_mod); free(C_rem);
                            free(a_sign); free(b_sign); free(a_nlimbs); free(b_nlimbs);
                            free(a_limbs); free(b_limbs);
                            return -1;
                        }
                    } else {
                        int cmp = ozaki_limbs_cmp(z_mag, z_nlimbs, prod, nprod);
                        if (cmp >= 0) {
                            ozaki_limbs_sub(z_mag, z_nlimbs, prod, nprod, z_mag, &z_nlimbs);
                        } else {
                            ozaki_limbs_sub(prod, nprod, z_mag, z_nlimbs, z_mag, &z_nlimbs);
                            z_sign = psign;
                        }
                    }
                    if (z_nlimbs == 0) z_sign = 0;
                }

                /* Check range condition: 2 * |abs_sum| >= M */
                if (abs_overflow) {
                    opt_trace->range_violations++;
                } else {
                    uint16_t two_abs[OZAKI_MAX_LIMBS * 2];
                    int ntwo = 0;
                    if (limbs_add_checked_2x(abs_sum, abs_nlimbs, abs_sum, abs_nlimbs, two_abs, &ntwo) != 0 ||
                        ozaki_limbs_cmp(two_abs, ntwo, tbl->M_limbs, tbl->M_nlimbs) >= 0) {
                        opt_trace->range_violations++;
                    }
                }

                /* Store Z_exact_i64 if it fits in signed 64-bit */
                size_t out_idx = (size_t)i * N + j;
                if (z_nlimbs <= 4) {
                    uint64_t uval = 0ULL;
                    for (int l = z_nlimbs - 1; l >= 0; l--) {
                        uval = (uval << 16) | (uint64_t)z_mag[l];
                    }
                    if (uval <= (uint64_t)INT64_MAX) {
                        opt_trace->Z_exact_i64[out_idx] = z_sign ? -(int64_t)uval : (int64_t)uval;
                    } else if (z_sign && uval == (uint64_t)INT64_MAX + 1ULL) {
                        opt_trace->Z_exact_i64[out_idx] = INT64_MIN;
                    } else {
                        opt_trace->Z_exact_overflow = 1;
                    }
                } else {
                    opt_trace->Z_exact_overflow = 1;
                }

                ozaki_u32pair_t l2_pair = ozaki_limbs_to_f64_rne(z_sign, z_mag, z_nlimbs,
                                                                crt_exp2_scale(mu[i], nu[j]));
                opt_trace->C_layer2[out_idx] = ozaki_u32pair_to_f64(l2_pair);
            }
        }
    }

    /* Layer 3 CRT reconstruction */
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            uint8_t res[OZAKI_MAX_MODULI];
            for (int t = 0; t < s; t++) {
                res[t] = C_rem[((size_t)t * M + i) * N + j];
            }
            int shift_scale = crt_exp2_scale(mu[i], nu[j]);
            ozaki_u32pair_t out_p;
            switch (crt_mode) {
                case OZAKI_CRT_EXACT_INT:
                    crt_reconstruct_exact_int(tbl, res, shift_scale, &out_p, NULL, NULL, NULL);
                    break;
                case OZAKI_CRT_LIMB16:
                    crt_reconstruct_limb16(tbl, res, shift_scale, &out_p);
                    break;
                case OZAKI_CRT_FIXED_MOD1_96:
                    crt_reconstruct_fixed_mod1(tbl, res, 3, shift_scale, &out_p);
                    break;
                case OZAKI_CRT_FIXED_MOD1_128:
                    crt_reconstruct_fixed_mod1(tbl, res, 4, shift_scale, &out_p);
                    break;
                case OZAKI_CRT_DF32:
                    crt_reconstruct_df32(tbl, res, shift_scale, &out_p, NULL);
                    break;
                default:
                    out_p = ozaki_f64_to_u32pair(0.0);
                    break;
            }
            double val = ozaki_u32pair_to_f64(out_p);
            C[(size_t)i * N + j] = val;
            if (opt_trace) {
                opt_trace->C_layer3[(size_t)i * N + j] = val;
            }
        }
    }

    if (opt_trace) {
        memcpy(opt_trace->A_mod, A_mod, s_sz * m_sz * k_sz * sizeof(int8_t));
        memcpy(opt_trace->B_mod, B_mod, s_sz * n_sz * k_sz * sizeof(int8_t));
        memcpy(opt_trace->C_rem, C_rem, s_sz * m_sz * n_sz * sizeof(uint8_t));
        memcpy(opt_trace->mu_A, mu, m_sz * sizeof(int32_t));
        memcpy(opt_trace->nu_B, nu, n_sz * sizeof(int32_t));
    }

    free(mu); free(nu); free(A_mod); free(B_mod); free(C_rem);
    free(a_sign); free(b_sign); free(a_nlimbs); free(b_nlimbs); free(a_limbs); free(b_limbs);
    return 0;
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
    if (ozaki_init_moduli_table(s, &tbl) != 0) {
        return -1;
    }
    return run_ozaki_internal(M, N, K, A, B, C, &tbl, scale_mode, crt_mode, enc_mode,
                              k_block_size, NULL, NULL, opt_trace);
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
        crt_mode < OZAKI_CRT_EXACT_INT || crt_mode > OZAKI_CRT_DF32) {
        return -1;
    }
    int s = table->s;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            uint8_t res[OZAKI_MAX_MODULI];
            for (int t = 0; t < s; t++) {
                res[t] = C_rem[((size_t)t * (size_t)M + (size_t)i) * (size_t)N + (size_t)j];
            }
            int shift_scale = crt_exp2_scale(mu_A[i], nu_B[j]);
            ozaki_u32pair_t out_p;
            switch (crt_mode) {
                case OZAKI_CRT_EXACT_INT:
                    crt_reconstruct_exact_int(table, res, shift_scale, &out_p, NULL, NULL, NULL);
                    break;
                case OZAKI_CRT_LIMB16:
                    crt_reconstruct_limb16(table, res, shift_scale, &out_p);
                    break;
                case OZAKI_CRT_FIXED_MOD1_96:
                    crt_reconstruct_fixed_mod1(table, res, 3, shift_scale, &out_p);
                    break;
                case OZAKI_CRT_FIXED_MOD1_128:
                    crt_reconstruct_fixed_mod1(table, res, 4, shift_scale, &out_p);
                    break;
                case OZAKI_CRT_DF32:
                    crt_reconstruct_df32(table, res, shift_scale, &out_p, NULL);
                    break;
                default:
                    out_p = ozaki_f64_to_u32pair(0.0);
                    break;
            }
            C_out[(size_t)i * (size_t)N + (size_t)j] = ozaki_u32pair_to_f64(out_p);
        }
    }
    return 0;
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
    if (!A || !B || !C || !table || M <= 0 || N <= 0 || K <= 0) {
        return -1;
    }
    int32_t *mu_ovr = NULL;
    int32_t *nu_ovr = NULL;
    if (force_mu_zero && opt_trace) {
        /* When force_mu_zero == 1 and opt_trace provided, honor caller's mu_A/nu_B */
        mu_ovr = opt_trace->mu_A;
        nu_ovr = opt_trace->nu_B;
    } else if (force_mu_zero) {
        mu_ovr = (int32_t *)calloc((size_t)M, sizeof(int32_t));
        nu_ovr = (int32_t *)calloc((size_t)N, sizeof(int32_t));
        if (!mu_ovr || !nu_ovr) {
            free(mu_ovr);
            free(nu_ovr);
            return -2;
        }
    }
    int rc = run_ozaki_internal(M, N, K, A, B, C, table, scale_mode, crt_mode, enc_mode,
                                k_block_size, mu_ovr, nu_ovr, opt_trace);
    if (force_mu_zero && !opt_trace) {
        free(mu_ovr);
        free(nu_ovr);
    }
    return rc;
}

static int matrix_span_bytes(int outer, int inner, int ld, size_t *out_bytes) {
    if (outer <= 0 || inner <= 0 || ld < inner) {
        *out_bytes = 0;
        return 0;
    }
    size_t om1 = (size_t)(outer - 1);
    size_t ld_sz = (size_t)ld;
    size_t in_sz = (size_t)inner;
    size_t max_elems = SIZE_MAX / sizeof(double);
    if (in_sz > max_elems || om1 > (max_elems - in_sz) / ld_sz) {
        return -1;
    }
    *out_bytes = (om1 * ld_sz + in_sz) * sizeof(double);
    return 0;
}

static int matrices_overlap_strided(
    const void *p1, int outer1, int inner1, int ld1, size_t bytes1,
    const void *p2, int outer2, int inner2, int ld2, size_t bytes2) {
    if (!p1 || !p2 || outer1 <= 0 || inner1 <= 0 || outer2 <= 0 || inner2 <= 0 ||
        bytes1 == 0 || bytes2 == 0) {
        return 0;
    }
    uintptr_t a0 = (uintptr_t)p1;
    uintptr_t b0 = (uintptr_t)p2;
    if (bytes1 > UINTPTR_MAX - a0 || bytes2 > UINTPTR_MAX - b0) {
        return 1; /* Address-space wrap: reject conservatively */
    }
    uintptr_t a1 = a0 + bytes1;
    uintptr_t b1 = b0 + bytes2;
    if (!(a0 < b1 && b0 < a1)) {
        return 0; /* 1D physical bounding boxes are completely disjoint */
    }

    size_t n1 = (size_t)outer1;
    size_t w1 = (size_t)inner1 * sizeof(double);
    size_t s1 = (size_t)ld1 * sizeof(double);
    if (inner1 == ld1) {
        n1 = 1u;
        w1 = bytes1;
        s1 = bytes1;
    }

    size_t n2 = (size_t)outer2;
    size_t w2 = (size_t)inner2 * sizeof(double);
    size_t s2 = (size_t)ld2 * sizeof(double);
    if (inner2 == ld2) {
        n2 = 1u;
        w2 = bytes2;
        s2 = bytes2;
    }

    /* Exact O(1) byte-level 2D active-slice intersection when strides match */
    if (s1 == s2 && n1 > 1u && n2 > 1u) {
        if (b0 < a0) {
            uintptr_t t0 = a0; a0 = b0; b0 = t0;
            n1 = n2;
            size_t tw = w1; w1 = w2; w2 = tw;
        }
        size_t diff = (size_t)(b0 - a0);
        size_t q = diff / s1;
        size_t r = diff % s1;
        if (q < n1 && r < w1) {
            return 1;
        }
        if (w2 > s1 - r && (q + 1u) < n1) {
            return 1;
        }
        return 0;
    }

    /* Exact O(min(n1, n2)) byte-level active-slice intersection (O(1) if either is contiguous) */
    uintptr_t x0 = a0, y0 = b0, y1 = b1;
    size_t nx = n1, wx = w1, sx = s1;
    size_t ny = n2, wy = w2, sy = s2;
    if (n2 < n1) {
        x0 = b0; nx = n2; wx = w2; sx = s2;
        y0 = a0; y1 = a1; ny = n1; wy = w1; sy = s1;
    }

    size_t i_start = 0u;
    if (y0 > x0 && (size_t)(y0 - x0) >= wx) {
        i_start = ((size_t)(y0 - x0) - wx) / sx + 1u;
    }
    size_t max_i = (size_t)(y1 - 1u - x0) / sx + 1u;
    size_t i_end = (max_i < nx) ? max_i : nx;

    for (size_t i = i_start; i < i_end; ++i) {
        uintptr_t lo = x0 + (uintptr_t)(i * sx);
        uintptr_t hi = lo + (uintptr_t)wx;
        if (lo >= y1 || hi <= y0) {
            continue;
        }
        if (lo <= y0) {
            return 1;
        }
        size_t diff = (size_t)(lo - y0);
        size_t j = diff / sy;
        size_t r = diff % sy;
        if (j < ny && r < wy) {
            return 1;
        }
        if ((j + 1u) < ny && (sy - r) < wx) {
            return 1;
        }
    }
    return 0;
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
    if ((order != OZAKI_ROW_MAJOR && order != OZAKI_COL_MAJOR) ||
        (trans_a != OZAKI_NO_TRANS && trans_a != OZAKI_TRANS) ||
        (trans_b != OZAKI_NO_TRANS && trans_b != OZAKI_TRANS) ||
        (scale_mode != OZAKI_SCALE_FAST && scale_mode != OZAKI_SCALE_ACCU) ||
        (crt_mode < OZAKI_CRT_EXACT_INT || crt_mode > OZAKI_CRT_DF32) ||
        (enc_mode != OZAKI_ENCODE_NATIVE_F64 && enc_mode != OZAKI_ENCODE_U32_BITOPS) ||
        s < 1 || s > OZAKI_MAX_MODULI ||
        M < 0 || N < 0 || K < 0 || k_block_size < 0) {
        return -1;
    }

    int a_phys_outer = 0, a_phys_inner = 0;
    int b_phys_outer = 0, b_phys_inner = 0;
    int c_phys_outer = 0, c_phys_inner = 0;
    size_t a_row_stride = 0, a_col_stride = 0;
    size_t b_row_stride = 0, b_col_stride = 0;
    size_t c_row_stride = 0, c_col_stride = 0;

    if (order == OZAKI_ROW_MAJOR) {
        c_phys_outer = M;
        c_phys_inner = N;
        c_row_stride = (size_t)ldc;
        c_col_stride = 1;
        if (trans_a == OZAKI_NO_TRANS) {
            a_phys_outer = M; a_phys_inner = K;
            a_row_stride = (size_t)lda; a_col_stride = 1;
        } else {
            a_phys_outer = K; a_phys_inner = M;
            a_row_stride = 1; a_col_stride = (size_t)lda;
        }
        if (trans_b == OZAKI_NO_TRANS) {
            b_phys_outer = K; b_phys_inner = N;
            b_row_stride = (size_t)ldb; b_col_stride = 1;
        } else {
            b_phys_outer = N; b_phys_inner = K;
            b_row_stride = 1; b_col_stride = (size_t)ldb;
        }
    } else {
        c_phys_outer = N;
        c_phys_inner = M;
        c_row_stride = 1;
        c_col_stride = (size_t)ldc;
        if (trans_a == OZAKI_NO_TRANS) {
            a_phys_outer = K; a_phys_inner = M;
            a_row_stride = 1; a_col_stride = (size_t)lda;
        } else {
            a_phys_outer = M; a_phys_inner = K;
            a_row_stride = (size_t)lda; a_col_stride = 1;
        }
        if (trans_b == OZAKI_NO_TRANS) {
            b_phys_outer = N; b_phys_inner = K;
            b_row_stride = 1; b_col_stride = (size_t)ldb;
        } else {
            b_phys_outer = K; b_phys_inner = N;
            b_row_stride = (size_t)ldb; b_col_stride = 1;
        }
    }

    int req_lda = (a_phys_inner > 0) ? a_phys_inner : 1;
    int req_ldb = (b_phys_inner > 0) ? b_phys_inner : 1;
    int req_ldc = (c_phys_inner > 0) ? c_phys_inner : 1;
    if (lda < req_lda || ldb < req_ldb || ldc < req_ldc) {
        return -1;
    }

    /* Empty output: immediate no-op without touching A, B, or C */
    if (M == 0 || N == 0) {
        return 0;
    }

    if (!C || !isfinite(alpha) || !isfinite(beta)) {
        return -1;
    }

    size_t c_span_bytes = 0;
    if (matrix_span_bytes(c_phys_outer, c_phys_inner, ldc, &c_span_bytes) != 0) {
        return -1;
    }

    /* alpha == 0 or K == 0: skip A and B completely; execute C <- beta * C0 */
    if (alpha == 0.0 || K == 0) {
        if (beta == 0.0) {
            for (int i = 0; i < M; i++) {
                size_t row_off = (size_t)i * c_row_stride;
                for (int j = 0; j < N; j++) {
                    C[row_off + (size_t)j * c_col_stride] = 0.0;
                }
            }
            return 0;
        }
        if (check_all_finite_strided(M, N, C, c_row_stride, c_col_stride) != 0) {
            return -1;
        }
        if (beta == 1.0) {
            return 0;
        }
        ozaki_u32pair_t beta_u2 = ozaki_f64_to_u32pair(beta);
        for (int i = 0; i < M; i++) {
            size_t row_off = (size_t)i * c_row_stride;
            for (int j = 0; j < N; j++) {
                size_t idx = row_off + (size_t)j * c_col_stride;
                ozaki_u32pair_t c0_u2 = ozaki_f64_to_u32pair(C[idx]);
                C[idx] = ozaki_u32pair_to_f64(ozaki_soft_f64_mul(beta_u2, c0_u2));
            }
        }
        return 0;
    }

    /* General path: M > 0, N > 0, K > 0, alpha != 0 */
    if (!A || !B) {
        return -1;
    }

    ozaki_alpha_decomp_t alpha_dec;
    if (ozaki_decompose_alpha(alpha, &alpha_dec) != 0) {
        return -1;
    }

    size_t a_span_bytes = 0, b_span_bytes = 0;
    if (matrix_span_bytes(a_phys_outer, a_phys_inner, lda, &a_span_bytes) != 0 ||
        matrix_span_bytes(b_phys_outer, b_phys_inner, ldb, &b_span_bytes) != 0) {
        return -1;
    }
    if (matrices_overlap_strided(C, c_phys_outer, c_phys_inner, ldc, c_span_bytes,
                                 A, a_phys_outer, a_phys_inner, lda, a_span_bytes) ||
        matrices_overlap_strided(C, c_phys_outer, c_phys_inner, ldc, c_span_bytes,
                                 B, b_phys_outer, b_phys_inner, ldb, b_span_bytes)) {
        return -1;
    }

    /* Validate all active inputs are finite BEFORE any mutation of C */
    if (check_all_finite_strided(M, K, A, a_row_stride, a_col_stride) != 0 ||
        check_all_finite_strided(K, N, B, b_row_stride, b_col_stride) != 0) {
        return -1;
    }
    if (beta != 0.0 && check_all_finite_strided(M, N, C, c_row_stride, c_col_stride) != 0) {
        return -1;
    }

    ozaki_moduli_table_t tbl;
    if (ozaki_init_moduli_table(s, &tbl) != 0) {
        return -1;
    }

    size_t s_sz = (size_t)s;
    size_t m_sz = (size_t)M;
    size_t n_sz = (size_t)N;
    size_t k_sz = (size_t)K;
    if (m_sz > SIZE_MAX / k_sz || s_sz > SIZE_MAX / (m_sz * k_sz) ||
        n_sz > SIZE_MAX / k_sz || s_sz > SIZE_MAX / (n_sz * k_sz) ||
        m_sz > SIZE_MAX / n_sz || s_sz > SIZE_MAX / (m_sz * n_sz)) {
        return -2;
    }

    int k_block = (k_block_size > 0) ? k_block_size : 65536;
    if (k_block > OZAKI_CPU_MAX_SAFE_K_BLOCK) {
        k_block = OZAKI_CPU_MAX_SAFE_K_BLOCK;
    }

    int32_t *mu = (int32_t *)calloc(m_sz, sizeof(int32_t));
    int32_t *nu = (int32_t *)calloc(n_sz, sizeof(int32_t));
    int8_t  *A_mod = (int8_t *)calloc(s_sz * m_sz * k_sz, sizeof(int8_t));
    int8_t  *B_mod = (int8_t *)calloc(s_sz * n_sz * k_sz, sizeof(int8_t));
    uint8_t *C_rem = (uint8_t *)calloc(s_sz * m_sz * n_sz, sizeof(uint8_t));
    if (!mu || !nu || !A_mod || !B_mod || !C_rem) {
        free(mu); free(nu); free(A_mod); free(B_mod); free(C_rem);
        return -2;
    }

    int rc = ozaki_compute_shifts_strided_finite(
        M, N, K, A, a_row_stride, a_col_stride, B, b_row_stride, b_col_stride,
        &tbl, scale_mode, mu, nu);
    if (rc != 0) {
        free(mu); free(nu); free(A_mod); free(B_mod); free(C_rem);
        return rc;
    }

    /* Encode logical A (M x K) into s planes */
    for (int i = 0; i < M; i++) {
        size_t a_row_off = (size_t)i * a_row_stride;
        for (int k = 0; k < K; k++) {
            int8_t res_tmp[OZAKI_MAX_MODULI];
            double val = A[a_row_off + (size_t)k * a_col_stride];
            rc = (enc_mode == OZAKI_ENCODE_U32_BITOPS)
                ? ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(val), mu[i], s, tbl.m,
                                            res_tmp, NULL, NULL, NULL)
                : ozaki_native_f64_encode_elem(val, mu[i], s, tbl.m,
                                               res_tmp, NULL, NULL, NULL);
            if (rc != 0) {
                free(mu); free(nu); free(A_mod); free(B_mod); free(C_rem);
                return rc;
            }
            for (int t = 0; t < s; t++) {
                A_mod[((size_t)t * m_sz + (size_t)i) * k_sz + (size_t)k] = res_tmp[t];
            }
        }
    }

    /* Encode logical B (K x N, stored N x K) into s planes */
    for (int j = 0; j < N; j++) {
        size_t b_col_off = (size_t)j * b_col_stride;
        for (int k = 0; k < K; k++) {
            int8_t res_tmp[OZAKI_MAX_MODULI];
            double val = B[(size_t)k * b_row_stride + b_col_off];
            rc = (enc_mode == OZAKI_ENCODE_U32_BITOPS)
                ? ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(val), nu[j], s, tbl.m,
                                            res_tmp, NULL, NULL, NULL)
                : ozaki_native_f64_encode_elem(val, nu[j], s, tbl.m,
                                               res_tmp, NULL, NULL, NULL);
            if (rc != 0) {
                free(mu); free(nu); free(A_mod); free(B_mod); free(C_rem);
                return rc;
            }
            for (int t = 0; t < s; t++) {
                B_mod[((size_t)t * n_sz + (size_t)j) * k_sz + (size_t)k] = res_tmp[t];
            }
        }
    }

    /* Modular INT8 GEMMs with K-blocking and Barrett reduction */
    for (int t = 0; t < s; t++) {
        uint16_t mt = tbl.m[t];
        uint64_t recip = tbl.barrett_recip[t];
        const int8_t *At = &A_mod[(size_t)t * m_sz * k_sz];
        const int8_t *Bt = &B_mod[(size_t)t * n_sz * k_sz];
        uint8_t *Ct = &C_rem[(size_t)t * m_sz * n_sz];

        for (int i = 0; i < M; i++) {
            const int8_t *arow = &At[(size_t)i * k_sz];
            for (int j = 0; j < N; j++) {
                const int8_t *bcol = &Bt[(size_t)j * k_sz];
                int32_t block_sum = 0;
                int32_t total_rem = 0;
                for (int k = 0; k < K; k++) {
                    block_sum += (int32_t)arow[k] * (int32_t)bcol[k];
                    if (((k + 1) % k_block) == 0 || (k + 1) == K) {
                        uint8_t br = ozaki_barrett_mod_i32(block_sum, mt, recip);
                        total_rem = (int32_t)ozaki_barrett_mod_i32(total_rem + (int32_t)br, mt, recip);
                        block_sum = 0;
                    }
                }
                Ct[(size_t)i * n_sz + (size_t)j] = (uint8_t)total_rem;
            }
        }
    }

    /* Layer 3 CRT reconstruction + single-rounding RNE(alpha * Q) + staged beta epilogue */
    ozaki_u32pair_t alpha_u2 = ozaki_f64_to_u32pair(alpha);
    ozaki_u32pair_t beta_u2 = ozaki_f64_to_u32pair(beta);
    int beta_kind = (beta == 0.0) ? 0 : ((beta == 1.0) ? 1 : ((beta == -1.0) ? 2 : 3));

    for (int i = 0; i < M; i++) {
        size_t c_row_off = (size_t)i * c_row_stride;
        for (int j = 0; j < N; j++) {
            uint8_t res[OZAKI_MAX_MODULI];
            for (int t = 0; t < s; t++) {
                res[t] = C_rem[((size_t)t * m_sz + (size_t)i) * n_sz + (size_t)j];
            }
            int shift_scale = crt_exp2_scale(mu[i], nu[j]);
            ozaki_u32pair_t p_u2;
            switch (crt_mode) {
                case OZAKI_CRT_EXACT_INT:
                    crt_reconstruct_exact_int_alpha(&tbl, res, shift_scale, &alpha_dec,
                                                    &p_u2, NULL, NULL, NULL);
                    break;
                case OZAKI_CRT_LIMB16:
                    crt_reconstruct_limb16_alpha(&tbl, res, shift_scale, &alpha_dec, &p_u2);
                    break;
                case OZAKI_CRT_FIXED_MOD1_96:
                    crt_reconstruct_fixed_mod1_alpha(&tbl, res, 3, shift_scale, &alpha_dec, &p_u2);
                    break;
                case OZAKI_CRT_FIXED_MOD1_128:
                    crt_reconstruct_fixed_mod1_alpha(&tbl, res, 4, shift_scale, &alpha_dec, &p_u2);
                    break;
                case OZAKI_CRT_DF32: {
                    int all_zero = 0;
                    crt_reconstruct_df32(&tbl, res, shift_scale, &p_u2, &all_zero);
                    if (all_zero) {
                        p_u2 = ozaki_f64_pack_u32(0, 0, 0ULL);
                    } else if (alpha_dec.kind != OZAKI_ALPHA_ONE) {
                        p_u2 = ozaki_soft_f64_mul(alpha_u2, p_u2);
                    }
                    break;
                }
                default:
                    p_u2 = ozaki_f64_pack_u32(0, 0, 0ULL);
                    break;
            }

            size_t c_idx = c_row_off + (size_t)j * c_col_stride;
            if (beta_kind == 0) {
                C[c_idx] = ozaki_u32pair_to_f64(p_u2);
            } else {
                ozaki_u32pair_t c0_u2 = ozaki_f64_to_u32pair(C[c_idx]);
                ozaki_u32pair_t d_u2;
                if (beta_kind == 1) {
                    d_u2 = c0_u2;
                } else if (beta_kind == 2) {
                    d_u2 = c0_u2;
                    d_u2.hi ^= 0x80000000U;
                } else {
                    d_u2 = ozaki_soft_f64_mul(beta_u2, c0_u2);
                }
                C[c_idx] = ozaki_u32pair_to_f64(ozaki_soft_f64_add(p_u2, d_u2));
            }
        }
    }

    free(mu); free(nu); free(A_mod); free(B_mod); free(C_rem);
    return 0;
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

    int kb = (k_block_size > OZAKI_CPU_MAX_SAFE_K_BLOCK) ? OZAKI_CPU_MAX_SAFE_K_BLOCK : k_block_size;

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
