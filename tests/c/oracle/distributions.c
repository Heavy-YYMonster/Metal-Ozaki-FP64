#include "ozaki_oracle.h"

#include <math.h>
#include <stddef.h>

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

typedef struct {
    uint64_t s[4];
} rng_state_t;

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rng_seed(rng_state_t *st, uint64_t seed) {
    uint64_t x = seed ^ 0xA5A5A5A55A5A5A5AULL;
    for (int i = 0; i < 4; i++) {
        st->s[i] = splitmix64(&x);
    }
}

static uint64_t rng_next(rng_state_t *st) {
    uint64_t result = rotl64(st->s[1] * 5ULL, 7) * 9ULL;
    uint64_t t = st->s[1] << 17;
    st->s[2] ^= st->s[0];
    st->s[3] ^= st->s[1];
    st->s[1] ^= st->s[2];
    st->s[0] ^= st->s[3];
    st->s[2] ^= t;
    st->s[3] = rotl64(st->s[3], 45);
    return result;
}

/* Uniform in (0, 1] */
static double rng_u01_open0(rng_state_t *st) {
    uint64_t r = rng_next(st) >> 11; /* 53 bits */
    return ((double)r + 1.0) * (1.0 / 9007199254740992.0);
}

/* Uniform in [0, 1) */
static double rng_u01(rng_state_t *st) {
    uint64_t r = rng_next(st) >> 11;
    return (double)r * (1.0 / 9007199254740992.0);
}

static double rng_randn(rng_state_t *st) {
    double u1 = rng_u01_open0(st);
    double u2 = rng_u01(st);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

void ozaki_generate_matrix(
    int rows, int cols,
    ozaki_dist_kind_t kind,
    double param,
    uint64_t seed,
    double *out) {
    if (!out || rows <= 0 || cols <= 0) {
        return;
    }
    rng_state_t st;
    rng_seed(&st, seed);
    size_t n = (size_t)rows * (size_t)cols;

    if (kind == OZAKI_DIST_UNIFORM) {
        for (size_t i = 0; i < n; i++) {
            out[i] = 2.0 * rng_u01(&st) - 1.0;
        }
    } else if (kind == OZAKI_DIST_PHI) {
        for (size_t i = 0; i < n; i++) {
            double u = rng_u01_open0(&st); /* (0, 1] */
            double z = rng_randn(&st);
            out[i] = (u - 0.5) * exp(param * z);
        }
    } else {
        for (size_t i = 0; i < n; i++) {
            out[i] = 2.0 * rng_u01(&st) - 1.0;
        }
    }
}

void ozaki_generate_cancel_pair(
    int M, int N, int K,
    double cancel_scale,
    uint64_t seed,
    double *A, double *B) {
    /* Construct near-canceling dot products:
     * Split K into even pairs (2t, 2t+1). Set A[i, 2t] = +v, A[i, 2t+1] = -v + eps_A
     * and B[2t, j] = w, B[2t+1, j] = w + eps_B so |AB| ~ cancel_scale * |A||B|. */
    if (!A || !B || M <= 0 || N <= 0 || K <= 0) {
        return;
    }
    rng_state_t st;
    rng_seed(&st, seed);
    double eps_scale = (cancel_scale > 0.0) ? cancel_scale : 1e-10;
    size_t m_sz = (size_t)M;
    size_t n_sz = (size_t)N;
    size_t k_sz = (size_t)K;

    for (size_t i = 0; i < m_sz; i++) {
        for (size_t k = 0; k < k_sz; k += 2U) {
            double v = 0.5 + 0.5 * rng_u01(&st);
            if (rng_next(&st) & 1ULL) v = -v;
            if (k + 1U < k_sz) {
                A[i * k_sz + k] = v;
                double eps = eps_scale * (2.0 * rng_u01(&st) - 1.0);
                A[i * k_sz + (k + 1U)] = -v + eps;
            } else {
                /* An unpaired term would dominate the intended near cancellation. */
                A[i * k_sz + k] = 0.0;
            }
        }
    }
    for (size_t k = 0; k < k_sz; k += 2U) {
        for (size_t j = 0; j < n_sz; j++) {
            double w = 0.5 + 0.5 * rng_u01(&st);
            if (rng_next(&st) & 1ULL) w = -w;
            B[k * n_sz + j] = w;
            if (k + 1U < k_sz) {
                double eps = eps_scale * (2.0 * rng_u01(&st) - 1.0);
                B[(k + 1U) * n_sz + j] = w + eps;
            }
        }
    }
}
