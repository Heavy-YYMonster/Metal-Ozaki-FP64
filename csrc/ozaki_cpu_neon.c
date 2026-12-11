#ifdef __APPLE__
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#else
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#endif

#include "ozaki_cpu_blas.h"
#include "ozaki_cpu_threads.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __APPLE__
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>
#define OZ_HAVE_GCD 1
#else
#define OZ_HAVE_GCD 0
#endif

/* Minimal pure-C11 fallback + GCD-parallel laswp (zero NEON intrinsics) */
#define OZ_TILE 32
#define OZ_GCD_LASWP_OPS 65536ULL

static inline int oz_min_int(int a, int b) { return (a < b) ? a : b; }
static inline size_t oz_min_sz(size_t a, size_t b) { return (a < b) ? a : b; }

#ifdef __APPLE__
static pthread_mutex_t ozaki_cpu_pthread_submission = PTHREAD_MUTEX_INITIALIZER;
static atomic_int ozaki_cpu_pthread_owner_pid;
static _Thread_local int ozaki_cpu_inside_pthread_team;

typedef struct {
    pthread_mutex_t mutex;
    pthread_cond_t ready;
    int status;
    int nthreads;
    ozaki_cpu_team_fn fn;
    void *ctx;
} ozaki_cpu_pthread_launch_t;

typedef struct {
    ozaki_cpu_pthread_launch_t *launch;
    int tid;
} ozaki_cpu_pthread_slot_t;

static void ozaki_cpu_call_team_worker(ozaki_cpu_pthread_launch_t *launch, int tid) {
    ozaki_cpu_inside_pthread_team = 1;
    launch->fn(tid, launch->nthreads, launch->ctx);
    ozaki_cpu_inside_pthread_team = 0;
}

static void *ozaki_cpu_pthread_worker(void *opaque) {
    ozaki_cpu_pthread_slot_t *slot = opaque;
    ozaki_cpu_pthread_launch_t *launch = slot->launch;
    pthread_mutex_lock(&launch->mutex);
    while (launch->status == 0) pthread_cond_wait(&launch->ready, &launch->mutex);
    const int ready = launch->status > 0;
    pthread_mutex_unlock(&launch->mutex);
    if (ready) ozaki_cpu_call_team_worker(launch, slot->tid);
    return NULL;
}

int ozaki_cpu_run_pthread_team(int nthreads, ozaki_cpu_team_fn fn, void *ctx) {
    enum { max_threads = 64 };
    if (!fn || nthreads < 2 || nthreads > max_threads ||
        nthreads > ozaki_cpu_thread_budget() || ozaki_cpu_inside_pthread_team) return -1;

    const int pid = (int)getpid();
    int owner_pid = 0;
    atomic_compare_exchange_strong_explicit(
        &ozaki_cpu_pthread_owner_pid, &owner_pid, pid, memory_order_relaxed, memory_order_relaxed);
    if (owner_pid != 0 && owner_pid != pid) return -1;

    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) return -1;
    if (pthread_attr_setstacksize(&attr, 2u * 1024u * 1024u) != 0) {
        pthread_attr_destroy(&attr);
        return -1;
    }
    int old_cancel_state;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old_cancel_state);
    pthread_mutex_lock(&ozaki_cpu_pthread_submission);

    ozaki_cpu_pthread_launch_t launch = {
        .mutex = PTHREAD_MUTEX_INITIALIZER,
        .ready = PTHREAD_COND_INITIALIZER,
        .nthreads = nthreads,
        .fn = fn,
        .ctx = ctx,
    };
    pthread_t threads[max_threads];
    ozaki_cpu_pthread_slot_t slots[max_threads];
    int created = 0;
    for (int t = 1; t < nthreads; ++t) {
        slots[t] = (ozaki_cpu_pthread_slot_t){.launch = &launch, .tid = t};
        if (pthread_create(&threads[t], &attr, ozaki_cpu_pthread_worker, &slots[t]) != 0) break;
        ++created;
    }
    pthread_attr_destroy(&attr);
    const int ready = created == nthreads - 1;
    pthread_mutex_lock(&launch.mutex);
    launch.status = ready ? 1 : -1;
    pthread_cond_broadcast(&launch.ready);
    pthread_mutex_unlock(&launch.mutex);
    if (ready) ozaki_cpu_call_team_worker(&launch, 0);
    for (int t = 1; t <= created; ++t) pthread_join(threads[t], NULL);
    pthread_cond_destroy(&launch.ready);
    pthread_mutex_destroy(&launch.mutex);

    pthread_mutex_unlock(&ozaki_cpu_pthread_submission);
    pthread_setcancelstate(old_cancel_state, NULL);
    return ready ? 0 : -1;
}
#endif

static void oz_div_col(double *x, int len, double denom) {
    for (int i = 0; i < len; i++) {
        x[i] /= denom;
    }
}

int ozaki_cpu_neon_scale_c(
    int order, int M, int N, double beta, double *C, int ldc)
{
    if ((order != OZAKI_CPU_ROW_MAJOR && order != OZAKI_CPU_COL_MAJOR) || M < 0 || N < 0) {
        return -1;
    }
    if (M == 0 || N == 0) return 0;

    int outer = (order == OZAKI_CPU_ROW_MAJOR) ? M : N;
    int inner = (order == OZAKI_CPU_ROW_MAJOR) ? N : M;
    if (!C || ldc < inner) return -1;
    if (beta == 1.0) return 0;

    size_t stride = (size_t)ldc;
    if (beta == 0.0) {
        /* NEVER read C0 when beta == 0.0 (safe on NaN-poisoned C0) */
        for (int o = 0; o < outer; o++) {
            memset(C + (size_t)o * stride, 0, (size_t)inner * sizeof(double));
        }
        return 0;
    }
    for (int o = 0; o < outer; o++) {
        double *row = C + (size_t)o * stride;
        for (int i = 0; i < inner; i++) row[i] *= beta;
    }
    return 0;
}

int ozaki_cpu_neon_dgemm(
    int order, int trans_a, int trans_b, int M, int N, int K,
    double alpha, const double *A, int lda, const double *B, int ldb,
    double beta, double *C, int ldc)
{
    if ((order != OZAKI_CPU_ROW_MAJOR && order != OZAKI_CPU_COL_MAJOR) ||
        (trans_a != OZAKI_CPU_NO_TRANS && trans_a != OZAKI_CPU_TRANS) ||
        (trans_b != OZAKI_CPU_NO_TRANS && trans_b != OZAKI_CPU_TRANS) ||
        M < 0 || N < 0 || K < 0) {
        return -1;
    }
    if (M == 0 || N == 0) return 0;

    int min_ldc = (order == OZAKI_CPU_ROW_MAJOR) ? N : M;
    if (!C || ldc < min_ldc) return -1;
    if (alpha == 0.0 || K == 0) return ozaki_cpu_neon_scale_c(order, M, N, beta, C, ldc);

    size_t rs_a, cs_a, rs_b, cs_b, rs_c, cs_c;
    int min_lda, min_ldb;
    if (order == OZAKI_CPU_ROW_MAJOR) {
        rs_c = (size_t)ldc; cs_c = 1;
        rs_a = (trans_a == OZAKI_CPU_NO_TRANS) ? (size_t)lda : 1;
        cs_a = (trans_a == OZAKI_CPU_NO_TRANS) ? 1 : (size_t)lda;
        min_lda = (trans_a == OZAKI_CPU_NO_TRANS) ? K : M;
        rs_b = (trans_b == OZAKI_CPU_NO_TRANS) ? (size_t)ldb : 1;
        cs_b = (trans_b == OZAKI_CPU_NO_TRANS) ? 1 : (size_t)ldb;
        min_ldb = (trans_b == OZAKI_CPU_NO_TRANS) ? N : K;
    } else {
        rs_c = 1; cs_c = (size_t)ldc;
        rs_a = (trans_a == OZAKI_CPU_NO_TRANS) ? 1 : (size_t)lda;
        cs_a = (trans_a == OZAKI_CPU_NO_TRANS) ? (size_t)lda : 1;
        min_lda = (trans_a == OZAKI_CPU_NO_TRANS) ? M : K;
        rs_b = (trans_b == OZAKI_CPU_NO_TRANS) ? 1 : (size_t)ldb;
        cs_b = (trans_b == OZAKI_CPU_NO_TRANS) ? (size_t)ldb : 1;
        min_ldb = (trans_b == OZAKI_CPU_NO_TRANS) ? K : N;
    }
    if (!A || !B || lda < min_lda || ldb < min_ldb) return -1;

    const size_t M_sz = (size_t)M;
    const size_t N_sz = (size_t)N;
    for (size_t i0 = 0; i0 < M_sz; i0 += (size_t)OZ_TILE) {
        int mb = (int)oz_min_sz((size_t)OZ_TILE, M_sz - i0);
        for (size_t j0 = 0; j0 < N_sz; j0 += (size_t)OZ_TILE) {
            int nb = (int)oz_min_sz((size_t)OZ_TILE, N_sz - j0);
            double acc[OZ_TILE][OZ_TILE];
            for (int ii = 0; ii < mb; ii++) memset(acc[ii], 0, (size_t)nb * sizeof(double));
            for (int k = 0; k < K; k++) {
                double b_vec[OZ_TILE];
                const double *bk = B + (size_t)k * rs_b + j0 * cs_b;
                for (int jj = 0; jj < nb; jj++) b_vec[jj] = bk[(size_t)jj * cs_b];
                const double *ak = A + i0 * rs_a + (size_t)k * cs_a;
                for (int ii = 0; ii < mb; ii++) {
                    double av = ak[(size_t)ii * rs_a];
                    double *acc_row = acc[ii];
                    for (int jj = 0; jj < nb; jj++) acc_row[jj] += av * b_vec[jj];
                }
            }
            for (int ii = 0; ii < mb; ii++) {
                double *c_row = C + (i0 + (size_t)ii) * rs_c + j0 * cs_c;
                if (beta == 0.0) {
                    for (int jj = 0; jj < nb; jj++) c_row[(size_t)jj * cs_c] = alpha * acc[ii][jj];
                } else if (beta == 1.0) {
                    for (int jj = 0; jj < nb; jj++) {
                        double *dst = &c_row[(size_t)jj * cs_c];
                        *dst = *dst + alpha * acc[ii][jj];
                    }
                } else {
                    for (int jj = 0; jj < nb; jj++) {
                        double *dst = &c_row[(size_t)jj * cs_c];
                        *dst = beta * (*dst) + alpha * acc[ii][jj];
                    }
                }
            }
        }
    }
    return 0;
}

/* Fast GCD-parallel row interchange (retained to override Accelerate's single-threaded dlaswp) */
static void oz_laswp_cols(
    size_t c_start, size_t c_end, double *A, size_t lda, int k1, int k2, const int *ipiv)
{
    const size_t strip = 32;
    for (size_t c0 = c_start; c0 < c_end; c0 += strip) {
        size_t c1 = oz_min_sz(c_end, c0 + strip);
        for (int i = k1; i < k2; i++) {
            int p = ipiv[i];
            if (p != i) {
                for (size_t c = c0; c < c1; c++) {
                    size_t col_off = c * lda;
                    double tmp = A[(size_t)i + col_off];
                    A[(size_t)i + col_off] = A[(size_t)p + col_off];
                    A[(size_t)p + col_off] = tmp;
                }
            }
        }
    }
}

int ozaki_cpu_neon_laswp(
    int n, double *A, int lda, int k1, int k2, const int *ipiv)
{
    if (n < 0 || k1 < 0 || k2 < k1) return -1;
    if (n == 0 || k1 == k2) return 0;
    if (!A || !ipiv || lda < k2) return -1;
    for (int i = k1; i < k2; i++) {
        if (ipiv[i] < 0 || ipiv[i] >= lda) return -1;
    }

    size_t lda_sz = (size_t)lda;
    size_t n_sz = (size_t)n;
#if OZ_HAVE_GCD
    if ((uint64_t)n * (uint64_t)(k2 - k1) >= OZ_GCD_LASWP_OPS && n >= 64) {
        const size_t chunk = 64;
        size_t nchunks = (n_sz + chunk - 1) / chunk;
        ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
            size_t c0 = ch * chunk;
            size_t c1 = oz_min_sz(n_sz, c0 + chunk);
            oz_laswp_cols(c0, c1, A, lda_sz, k1, k2, ipiv);
        });
        return 0;
    }
#endif
    oz_laswp_cols(0, n_sz, A, lda_sz, k1, k2, ipiv);
    return 0;
}

static int oz_trsm_left_lower(
    int m, int n, int unit_diag, const double *L, int ldl, double *B, int ldb)
{
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!L || !B || ldl < m || ldb < m) return -1;

    size_t ldl_sz = (size_t)ldl, ldb_sz = (size_t)ldb;
    for (int c = 0; c < n; c++) {
        double *bc = B + (size_t)c * ldb_sz;
        for (int k = 0; k < m; k++) {
            const double *lk = L + (size_t)k * ldl_sz;
            if (!unit_diag) bc[k] /= lk[k];
            double v = bc[k];
            for (int i = k + 1; i < m; i++) bc[i] -= lk[i] * v;
        }
    }
    return 0;
}

int ozaki_cpu_neon_trsm_left_lower_unit(
    int m, int n, const double *L, int ldl, double *B, int ldb)
{
    return oz_trsm_left_lower(m, n, 1, L, ldl, B, ldb);
}

int ozaki_cpu_neon_trsm_left_lower_notrans(
    int m, int n, const double *L, int ldl, double *B, int ldb)
{
    return oz_trsm_left_lower(m, n, 0, L, ldl, B, ldb);
}

int ozaki_cpu_neon_trsm_left_upper(
    int m, int n, const double *U, int ldu, double *B, int ldb)
{
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!U || !B || ldu < m || ldb < m) return -1;

    size_t ldu_sz = (size_t)ldu, ldb_sz = (size_t)ldb;
    for (int c = 0; c < n; c++) {
        double *bc = B + (size_t)c * ldb_sz;
        for (int k = m - 1; k >= 0; k--) {
            const double *uk = U + (size_t)k * ldu_sz;
            bc[k] /= uk[k];
            double v = bc[k];
            for (int i = 0; i < k; i++) bc[i] -= uk[i] * v;
        }
    }
    return 0;
}

int ozaki_cpu_neon_trsm_left_lower_trans(
    int m, int n, const double *L, int ldl, double *B, int ldb)
{
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!L || !B || ldl < m || ldb < m) return -1;

    size_t ldl_sz = (size_t)ldl, ldb_sz = (size_t)ldb;
    for (int c = 0; c < n; c++) {
        double *bc = B + (size_t)c * ldb_sz;
        for (int k = m - 1; k >= 0; k--) {
            const double *lk = L + (size_t)k * ldl_sz;
            double sum = 0.0;
            for (int i = k + 1; i < m; i++) sum += lk[i] * bc[i];
            bc[k] = (bc[k] - sum) / lk[k];
        }
    }
    return 0;
}

int ozaki_cpu_neon_trsm_right_lower_trans(
    int m, int n, const double *L, int ldl, double *B, int ldb)
{
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!L || !B || ldl < n || ldb < m) return -1;

    size_t ldl_sz = (size_t)ldl, ldb_sz = (size_t)ldb;
    for (int k = 0; k < n; k++) {
        double *bk = B + (size_t)k * ldb_sz;
        const double *lk = L + (size_t)k * ldl_sz;
        oz_div_col(bk, m, lk[k]);
        for (int j = k + 1; j < n; j++) {
            double l_jk = lk[j];
            double *bj = B + (size_t)j * ldb_sz;
            for (int i = 0; i < m; i++) bj[i] -= l_jk * bk[i];
        }
    }
    return 0;
}

int ozaki_cpu_neon_getrf_panel(int m, int n, double *A, int lda, int *ipiv) {
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!A || !ipiv || lda < m) return -1;

    size_t lda_sz = (size_t)lda;
    int k_min = oz_min_int(m, n), info = 0;
    for (int j = 0; j < k_min; j++) {
        double *col_j = A + (size_t)j * lda_sz;
        int piv_row = j;
        double max_val = fabs(col_j[j]);
        for (int i = j + 1; i < m; i++) {
            double v = fabs(col_j[i]);
            if (v > max_val) { max_val = v; piv_row = i; }
        }
        ipiv[j] = piv_row;

        double piv = col_j[piv_row];
        if (piv != 0.0) {
            if (piv_row != j) {
                for (int c = 0; c < n; c++) {
                    size_t off = (size_t)c * lda_sz;
                    double tmp = A[(size_t)j + off];
                    A[(size_t)j + off] = A[(size_t)piv_row + off];
                    A[(size_t)piv_row + off] = tmp;
                }
            }
            int rem_rows = m - (j + 1);
            if (rem_rows > 0) {
                oz_div_col(col_j + j + 1, rem_rows, piv);
                for (int c = j + 1; c < n; c++) {
                    double *ac = A + (size_t)c * lda_sz;
                    double u_jc = ac[j];
                    for (int i = j + 1; i < m; i++) ac[i] -= u_jc * col_j[i];
                }
            }
        } else if (info == 0) {
            info = j + 1;
        }
    }
    return info;
}

int ozaki_cpu_neon_syrk_lower(
    int n, int k, double alpha, const double *A, int lda,
    double beta, double *C, int ldc)
{
    if (n < 0 || k < 0) return -1;
    if (n == 0) return 0;
    if (!C || ldc < n) return -1;

    size_t ldc_sz = (size_t)ldc;
    if (alpha == 0.0 || k == 0) {
        if (beta == 1.0) return 0;
        if (beta == 0.0) {
            for (int j = 0; j < n; j++) {
                memset(C + (size_t)j * ldc_sz + (size_t)j, 0, (size_t)(n - j) * sizeof(double));
            }
            return 0;
        }
        for (int j = 0; j < n; j++) {
            double *c_col = C + (size_t)j * ldc_sz;
            for (int i = j; i < n; i++) c_col[i] *= beta;
        }
        return 0;
    }
    if (!A || lda < n) return -1;

    size_t lda_sz = (size_t)lda;
    size_t n_sz = (size_t)n;
    for (int j = 0; j < n; j++) {
        double *c_col = C + (size_t)j * ldc_sz;
        for (size_t i0 = (size_t)j; i0 < n_sz; i0 += (size_t)OZ_TILE) {
            int mb = (int)oz_min_sz((size_t)OZ_TILE, n_sz - i0);
            double acc[OZ_TILE];
            memset(acc, 0, (size_t)mb * sizeof(double));
            for (int p = 0; p < k; p++) {
                const double *ap = A + (size_t)p * lda_sz;
                double aj = ap[j];
                for (int ii = 0; ii < mb; ii++) acc[ii] += ap[i0 + (size_t)ii] * aj;
            }
            if (beta == 0.0) {
                for (int ii = 0; ii < mb; ii++) c_col[i0 + (size_t)ii] = alpha * acc[ii];
            } else if (beta == 1.0) {
                for (int ii = 0; ii < mb; ii++) c_col[i0 + (size_t)ii] = c_col[i0 + (size_t)ii] + alpha * acc[ii];
            } else {
                for (int ii = 0; ii < mb; ii++) c_col[i0 + (size_t)ii] = beta * c_col[i0 + (size_t)ii] + alpha * acc[ii];
            }
        }
    }
    return 0;
}

int ozaki_cpu_neon_potrf_lower(int n, double *A, int lda) {
    if (n < 0) return -1;
    if (n == 0) return 0;
    if (!A || lda < n) return -1;

    size_t lda_sz = (size_t)lda;
    for (int j = 0; j < n; j++) {
        double *col_j = A + (size_t)j * lda_sz;
        double diag = col_j[j];
        if (!(diag > 0.0)) return j + 1; /* catches diag <= 0.0 AND NaN */
        double l_jj = sqrt(diag);
        col_j[j] = l_jj;

        int rem = n - (j + 1);
        if (rem > 0) {
            oz_div_col(col_j + j + 1, rem, l_jj);
            for (int c = j + 1; c < n; c++) {
                double l_cj = col_j[c];
                double *col_c = A + (size_t)c * lda_sz;
                for (int i = c; i < n; i++) col_c[i] -= col_j[i] * l_cj;
            }
        }
    }
    return 0;
}
