#pragma STDC FP_CONTRACT OFF

#include "ozaki_scaling.h"
#include "ozaki_accu_layout.h"
#include "ozaki_limbs.h"
#include <stdbool.h>
#include <stdlib.h>

const char *ozaki_version(void) {
    return "2.0.0-c11";
}

int ozaki_has_openmp(void) {
#ifdef OZAKI_USE_OPENMP
    return 1;
#else
    return 0;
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

/* CPU builds a u64 bound, Metal returns a signed i32 view. Specialize
 * reads at each entry so the O(MN) loops remain free of format tests. */
typedef struct {
    const uint64_t *u64;
    const int32_t *i32;
} AccuBound;

static inline uint64_t accu_entry(AccuBound u, size_t pos) {
    if (u.u64) return u.u64[pos];
    int32_t v = u.i32[pos];
    return v > 0 ? (uint64_t)v : 0;
}

static inline int32_t accu_boost(double budget, double max_log2) {
    if (!isfinite(max_log2)) return 0;
    int32_t boost = (int32_t)floor(budget - max_log2);
    return boost > 0 ? boost : 0;
}

#if defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline void accu_shifts(int M, int N, AccuBound u,
                               const int32_t *alpha, const int32_t *beta,
                               double budget, int32_t *mu, int32_t *nu) {
    if (M <= 0 || N <= 0) return;
    union {
        uint64_t wide[OZAKI_ACCU_STACK_THRESHOLD];
        uint32_t narrow[OZAKI_ACCU_STACK_THRESHOLD];
    } rows;
    ozaki_accu_col_state_t cols[OZAKI_ACCU_STACK_THRESHOLD];
    const bool heap_rows = M > OZAKI_ACCU_STACK_THRESHOLD;
    const bool heap_cols = N > OZAKI_ACCU_STACK_THRESHOLD;
    const size_t width = u.u64 ? sizeof(uint64_t) : sizeof(uint32_t);
    void *maxima = heap_rows ? malloc((size_t)M * width) : (void *)&rows;
    ozaki_accu_col_state_t *col = heap_cols ? malloc((size_t)N * sizeof(*col)) : cols;

    uint64_t peak = 0;
    for (int i = 0; i < M; ++i) {
        uint64_t row_max = 0;
        for (int j = 0; j < N; ++j) {
            uint64_t v = accu_entry(u, (size_t)i * N + j);
            if (v > row_max) row_max = v;
        }
        if (maxima) {
            if (u.u64) ((uint64_t *)maxima)[i] = row_max;
            else ((uint32_t *)maxima)[i] = (uint32_t)row_max;
        }
        if (row_max > peak) peak = row_max;
    }
    int32_t k0 = peak ? (int32_t)floor(0.5 * (budget - log2((double)peak))) : 0;
    for (int i = 0; i < M; ++i) {
        uint64_t row_max = 0;
        if (maxima) {
            row_max = u.u64 ? ((uint64_t *)maxima)[i] : ((uint32_t *)maxima)[i];
        } else {
            /* Allocation failure only changes how often the bound is read. */
            for (int j = 0; j < N; ++j) {
                uint64_t v = accu_entry(u, (size_t)i * N + j);
                if (v > row_max) row_max = v;
            }
        }
        mu[i] = k0;
        if (row_max) mu[i] += accu_boost(budget, log2((double)row_max) + 2.0 * k0);
    }
    if (heap_rows) free(maxima);

    if (col) {
        for (int j = 0; j < N; ++j)
            col[j] = (ozaki_accu_col_state_t){.cmax_log2 = -INFINITY, .key = INT64_MIN + 16};
        for (int i = 0; i < M; ++i) {
            const int32_t shift = mu[i] + k0;
            const bool prune = shift >= -1000000 && shift <= 1000000;
            const int64_t offset = (int64_t)shift * 4294967296LL;
            for (int j = 0; j < N; ++j) {
                uint64_t v = accu_entry(u, (size_t)i * N + j);
                if (!v) continue;
                ozaki_accu_col_state_t *st = &col[j];
                if (v == st->u && shift == st->s) continue;
                /* Only skip candidates that the ordered FP64 key rules out. */
                int64_t key = prune ? accu_u64_shift_key((double)v, offset) : INT64_MIN + 16;
                if (prune && key + 16 < st->key) continue;
                double score = log2((double)v) + shift;
                if (score > st->cmax_log2)
                    *st = (ozaki_accu_col_state_t){score, key, v, shift, 0};
            }
        }
    }
    for (int j = 0; j < N; ++j) {
        double best = -INFINITY;
        if (col) {
            best = col[j].cmax_log2;
        } else {
            for (int i = 0; i < M; ++i) {
                uint64_t v = accu_entry(u, (size_t)i * N + j);
                if (v) {
                    double score = log2((double)v) + (mu[i] + k0);
                    if (score > best) best = score;
                }
            }
        }
        nu[j] = k0 + beta[j] + accu_boost(budget, best);
    }
    if (heap_cols) free(col);
    for (int i = 0; i < M; ++i) mu[i] += alpha[i];
}

void ozaki_accu_shifts_from_bound(int M, int N, const uint64_t *U,
                                 const int32_t *alpha, const int32_t *beta,
                                 double budget, int32_t *mu, int32_t *nu) {
    accu_shifts(M, N, (AccuBound){.u64 = U}, alpha, beta, budget, mu, nu);
}

void ozaki_accu_shifts_from_bound_i32(int M, int N, const int32_t *U,
                                      const int32_t *alpha, const int32_t *beta,
                                      double budget, int32_t *mu, int32_t *nu) {
    accu_shifts(M, N, (AccuBound){.i32 = U}, alpha, beta, budget, mu, nu);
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
