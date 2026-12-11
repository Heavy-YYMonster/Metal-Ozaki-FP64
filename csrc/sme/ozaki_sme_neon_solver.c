#include "ozaki_cpu_blas.h"
#include "ozaki_sme_internal.h"
#include "../ozaki_cpu_threads.h"

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__) && defined(__aarch64__)
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <unistd.h>
#define OZAKI_SME_HAVE_GCD_NEON 1
#else
#define OZAKI_SME_HAVE_GCD_NEON 0
#endif

typedef int (*trsm_fn)(int, int, const double *, int, double *, int);

typedef struct {
    int (*getrf_panel)(int, int, double *, int, int *);
    int (*potrf_lower)(int, double *, int);
    int (*syrk_lower)(int, int, double, const double *, int, double, double *, int);
    trsm_fn trsm_left_lower_unit;
    trsm_fn trsm_left_upper;
    trsm_fn trsm_right_lower_trans;
    trsm_fn trsm_left_lower_notrans;
    trsm_fn trsm_left_lower_trans;
    int (*dgemm)(int, int, int, int, int, int, double, const double *, int,
                 const double *, int, double, double *, int);
} solver_leaves;

#define SOLVER_LEAVES(prefix, gemm_backend) { \
    prefix##_getrf_panel, prefix##_potrf_lower, prefix##_syrk_lower, \
    prefix##_trsm_left_lower_unit, prefix##_trsm_left_upper, \
    prefix##_trsm_right_lower_trans, prefix##_trsm_left_lower_notrans, \
    prefix##_trsm_left_lower_trans, ozaki_cpu_##gemm_backend##_dgemm \
}

static const solver_leaves *option_a_leaves(void) {
    static const solver_leaves openblas = SOLVER_LEAVES(ozaki_openblas, openblas);
    static const solver_leaves accelerate = SOLVER_LEAVES(ozaki_accel, accelerate);
    static const solver_leaves neon = SOLVER_LEAVES(ozaki_cpu_neon, neon);
    switch (ozaki_cpu_resolve_auto_backend(1)) {
        case OZAKI_BACKEND_OPENBLAS: return &openblas;
        case OZAKI_BACKEND_ACCELERATE: return &accelerate;
        default: return &neon;
    }
}

#undef SOLVER_LEAVES

static bool matrix_span(const double *a, int rows, int cols, int ld, size_t *bytes) {
    if (!a || ld < rows) return false;
    const size_t max_elements = SIZE_MAX / sizeof(double);
    if ((size_t)rows > max_elements ||
        (size_t)(cols - 1) > (max_elements - (size_t)rows) / (size_t)ld) {
        return false;
    }
    *bytes = ((size_t)(cols - 1) * (size_t)ld + (size_t)rows) * sizeof(double);
    return *bytes <= UINTPTR_MAX - (uintptr_t)a;
}

static bool pivots_valid(const int *ipiv, int count, size_t *bytes) {
    if (!ipiv || (size_t)count > SIZE_MAX / sizeof(int)) return false;
    *bytes = (size_t)count * sizeof(int);
    return *bytes <= UINTPTR_MAX - (uintptr_t)ipiv;
}

static bool ranges_overlap(const void *a, size_t bytes_a, const void *b, size_t bytes_b) {
    uintptr_t aa = (uintptr_t)a, bb = (uintptr_t)b;
    return aa < bb + bytes_b && bb < aa + bytes_a;
}

static bool matrices_disjoint(const double *a, int rows_a, int cols_a, int lda,
                              const double *b, int rows_b, int cols_b, int ldb) {
    size_t span_a, span_b;
    if (!matrix_span(a, rows_a, cols_a, lda, &span_a) ||
        !matrix_span(b, rows_b, cols_b, ldb, &span_b)) return false;
    if (!ranges_overlap(a, span_a, b, span_b)) return true;

    /* ColMajor subviews can share a backing allocation with disjoint active rows. */
    uintptr_t addr_a = (uintptr_t)a, addr_b = (uintptr_t)b;
    const size_t bytes_a = (size_t)rows_a * sizeof(double);
    const size_t bytes_b = (size_t)rows_b * sizeof(double);
    int col_a = 0, col_b = 0;
    for (;;) {
        if (addr_a + bytes_a <= addr_b) {
            if (++col_a == cols_a) return true;
            addr_a += (size_t)lda * sizeof(double);
        } else if (addr_b + bytes_b <= addr_a) {
            if (++col_b == cols_b) return true;
            addr_b += (size_t)ldb * sizeof(double);
        } else {
            return false;
        }
    }
}

static int factor_chol_leaf(const solver_leaves *leaves, int n, double *A, int lda) {
    const int info = leaves->potrf_lower(n, A, lda);
    if (info < 0) return info;
    const int factored = info == 0 ? n : info - 1;
    for (int i = 0; i < factored; ++i) {
        if (!(A[(size_t)i * (size_t)lda + (size_t)i] > 0.0)) return i + 1;
    }
    return info;
}

enum {
    SME_RIGHT_TRSM_BLOCK = 64,
    SME_LEFT_TRSM_BLOCK = 64,
    SME_LEFT_TRSM_SLAB = 16384,
    SME_GETRF_PANEL_BLOCK = 32,
    SME_SYRK_LEAF = 64,
    SME_POTRF_LEAF = 64,
    SME_TRTRI_LEAF = 64,
    SME_TRTRI_DIAG_BLK = 128,
    SME_PANEL_TEAM_MAX = 6,
    SME_ALL_TEAM_MAX = 18
};

static int min_int(int a, int b) { return a < b ? a : b; }

static int split_half_aligned(int n, int align) {
    int half = ((n / 2 + align / 2) / align) * align;
    if (half <= 0 || half >= n) half = n / 2;
    return half;
}

static int update_right_rhs(
    const solver_leaves *leaves, int m, int n, int k,
    const double *B, int ldb, const double *L, int ldl, double *rhs) {
    (void)leaves;
    const bool use_sme = m >= 16 && n >= 16 && k >= 16;
    if (use_sme &&
        ozaki_cpu_sme_neon_dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS,
                                 m, n, k, -1.0, B, ldb, L, ldl, 1.0, rhs, ldb) == 0) {
        return 0;
    }
    return ozaki_cpu_neon_dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS,
                                m, n, k, -1.0, B, ldb, L, ldl, 1.0, rhs, ldb);
}

static int update_left_rhs(
    const solver_leaves *leaves, int m, int n, int k,
    const double *A, int lda, const double *B, int ldb,
    double *C, int ldc) {
    (void)leaves;
    const bool use_sme = m >= 16 && n >= 16 && k >= 16;
    if (use_sme &&
        ozaki_cpu_sme_neon_dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                 m, n, k, -1.0, A, lda, B, ldb, 1.0, C, ldc) == 0) {
        return 0;
    }
    return ozaki_cpu_neon_dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                m, n, k, -1.0, A, lda, B, ldb, 1.0, C, ldc);
}

#if OZAKI_SME_HAVE_GCD_NEON
/*
 * Reusable panel scratch buffer (handles full packed tall panels up to 16K x 1280
 * as well as standalone leaves) so repeated LU panels do NOT trigger macOS
 * vm_allocate/munmap + zero-fill page fault storms. Uses trylock + owner_pid fork
 * guard so concurrent or post-fork callers safely fall back to local malloc/free.
 */
static pid_t g_leaf_scratch_pid;
static pthread_mutex_t g_leaf_scratch_mutex = PTHREAD_MUTEX_INITIALIZER;
static double *g_leaf_scratch_buf = NULL;
static size_t g_leaf_scratch_cap = 0;
static bool g_leaf_scratch_atexit = false;

__attribute__((constructor))
static void init_leaf_scratch_pid(void) {
    g_leaf_scratch_pid = getpid();
}

static void cleanup_leaf_scratch(void) {
    if (getpid() != g_leaf_scratch_pid) return;
    pthread_mutex_lock(&g_leaf_scratch_mutex);
    free(g_leaf_scratch_buf);
    g_leaf_scratch_buf = NULL;
    g_leaf_scratch_cap = 0;
    pthread_mutex_unlock(&g_leaf_scratch_mutex);
}

static double *acquire_leaf_scratch(size_t elems, bool *borrowed_cache) {
    *borrowed_cache = false;
    if (getpid() == g_leaf_scratch_pid &&
        pthread_mutex_trylock(&g_leaf_scratch_mutex) == 0) {
        if (!g_leaf_scratch_atexit) {
            g_leaf_scratch_atexit = (atexit(cleanup_leaf_scratch) == 0);
        }
        if (g_leaf_scratch_atexit) {
            if (elems > g_leaf_scratch_cap) {
                if (elems <= SIZE_MAX / sizeof(double)) {
                    void *grown = NULL;
                    if (posix_memalign(&grown, 128, elems * sizeof(double)) == 0 && grown) {
                        free(g_leaf_scratch_buf);
                        g_leaf_scratch_buf = (double *)grown;
                        g_leaf_scratch_cap = elems;
                    }
                }
            }
            if (g_leaf_scratch_buf && elems <= g_leaf_scratch_cap) {
                *borrowed_cache = true;
                return g_leaf_scratch_buf;
            }
        }
        pthread_mutex_unlock(&g_leaf_scratch_mutex);
    }
    if (elems > SIZE_MAX / sizeof(double)) return NULL;
    void *mem = NULL;
    if (posix_memalign(&mem, 128, elems * sizeof(double)) != 0) return NULL;
    return (double *)mem;
}

static void release_leaf_scratch(double *buf, bool borrowed_cache) {
    if (borrowed_cache) {
        pthread_mutex_unlock(&g_leaf_scratch_mutex);
    } else {
        free(buf);
    }
}

/* Reusable sense-reversing atomic spin barrier for ozaki_sme_run_team workers.
 * Workers must check that the delivered team matches the barrier width. */
typedef struct {
    _Alignas(128) atomic_int count;
    _Alignas(128) atomic_int sense;
    int nthreads;
} sme_team_barrier_t;

static inline void sme_team_barrier_init(sme_team_barrier_t *b, int nthreads) {
    atomic_init(&b->count, 0);
    atomic_init(&b->sense, 0);
    b->nthreads = nthreads;
}

static inline void sme_team_barrier_wait(sme_team_barrier_t *b, int *local_sense) {
    const int target = !(*local_sense);
    *local_sense = target;
    if (atomic_fetch_add_explicit(&b->count, 1, memory_order_acq_rel) + 1 == b->nthreads) {
        atomic_store_explicit(&b->count, 0, memory_order_relaxed);
        atomic_store_explicit(&b->sense, target, memory_order_release);
    } else {
        unsigned spins = 0;
        while (atomic_load_explicit(&b->sense, memory_order_acquire) != target) {
            if (spins < 4096u) {
                ++spins;
                __asm__ volatile("yield" ::: "memory");
            } else if (spins < 32768u) {
                ++spins;
                sched_yield();
            } else {
                usleep(50);
            }
        }
    }
}

/*
 * Column-first conflict-free LASWP executed on the persistent SME thread pool
 * (zero GCD thread contention with SME/NEON DGEMM).
 */
static void sme_neon_laswp_cols(
    size_t c0, size_t c1, double *A, size_t lda_sz, int k1, int k2, const int *ipiv) {
    if (lda_sz >= 1024u) {
        for (size_t c = c0; c < c1; ++c) {
            double *col = A + c * lda_sz;
            for (int i = k1; i < k2; ++i) {
                const int p = ipiv[i];
                if (p != i) {
                    const double tmp = col[i];
                    col[i] = col[p];
                    col[p] = tmp;
                }
            }
        }
        return;
    }
    size_t c = c0;
    for (; c + 3u < c1; c += 4u) {
        double *col0 = A + (c + 0u) * lda_sz;
        double *col1 = A + (c + 1u) * lda_sz;
        double *col2 = A + (c + 2u) * lda_sz;
        double *col3 = A + (c + 3u) * lda_sz;
        for (int i = k1; i < k2; ++i) {
            const int p = ipiv[i];
            if (p != i) {
                const double t0 = col0[i]; col0[i] = col0[p]; col0[p] = t0;
                const double t1 = col1[i]; col1[i] = col1[p]; col1[p] = t1;
                const double t2 = col2[i]; col2[i] = col2[p]; col2[p] = t2;
                const double t3 = col3[i]; col3[i] = col3[p]; col3[p] = t3;
            }
        }
    }
    for (; c < c1; ++c) {
        double *col = A + c * lda_sz;
        for (int i = k1; i < k2; ++i) {
            const int p = ipiv[i];
            if (p != i) {
                const double tmp = col[i];
                col[i] = col[p];
                col[p] = tmp;
            }
        }
    }
}

typedef struct {
    double *A;
    size_t n_sz;
    size_t lda_sz;
    int k1;
    int k2;
    const int *ipiv;
} laswp_team_ctx_t;

static void laswp_team_worker(int tid, int nthreads, void *opaque) {
    const laswp_team_ctx_t *ctx = (const laswp_team_ctx_t *)opaque;
    const size_t c0 = (ctx->n_sz * (size_t)tid) / (size_t)nthreads;
    const size_t c1 = (ctx->n_sz * (size_t)(tid + 1)) / (size_t)nthreads;
    if (c0 < c1) {
        sme_neon_laswp_cols(c0, c1, ctx->A, ctx->lda_sz, ctx->k1, ctx->k2, ctx->ipiv);
    }
}

static int sme_neon_laswp_fast(int n, double *A, int lda, int k1, int k2, const int *ipiv) {
    if (n <= 0 || k1 == k2) return 0;
    const size_t n_sz = (size_t)n;
    const size_t lda_sz = (size_t)lda;
    const uint64_t ops = (uint64_t)n * (uint64_t)(k2 - k1);
    if (ops >= 65536ULL && n >= 32) {
        laswp_team_ctx_t ctx = {A, n_sz, lda_sz, k1, k2, ipiv};
        if (ozaki_sme_run_team(SME_ALL_TEAM_MAX, laswp_team_worker, &ctx) == 0) {
            return 0;
        }
        const size_t chunk = (n >= 2048) ? 32u : 16u;
        const size_t nchunks = (n_sz + chunk - 1u) / chunk;
        ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
            const size_t c0 = ch * chunk;
            const size_t c1 = (c0 + chunk < n_sz) ? (c0 + chunk) : n_sz;
            sme_neon_laswp_cols(c0, c1, A, lda_sz, k1, k2, ipiv);
        });
        return 0;
    }
    sme_neon_laswp_cols(0u, n_sz, A, lda_sz, k1, k2, ipiv);
    return 0;
}

static void trsm_right_lower_trans_leaf_range(
    size_t m_sz, int n, size_t t0, size_t t1,
    const double *diag_ptr, const double *lp_ptr, double *B, size_t ldb_sz) {
    const size_t r_tile = 64u;
    const size_t n_sz = (size_t)n;
    double tmp[SME_RIGHT_TRSM_BLOCK][64];
    for (size_t t = t0; t < t1; ++t) {
        const size_t r0 = t * r_tile;
        const size_t len = (r0 + r_tile <= m_sz) ? r_tile : (m_sz - r0);
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(tmp[j], B + j * ldb_sz + r0, len * sizeof(double));
        }
        for (int k = 0; k < n; ++k) {
            const double dk = diag_ptr[k];
            double *tk = tmp[k];
            if (fabs(dk) >= 1e-150) {
                const double inv = 1.0 / dk;
                const float64x2_t vinv = vdupq_n_f64(inv);
                size_t i = 0;
                for (; i + 3u < len; i += 4u) {
                    vst1q_f64(tk + i, vmulq_f64(vld1q_f64(tk + i), vinv));
                    vst1q_f64(tk + i + 2u, vmulq_f64(vld1q_f64(tk + i + 2u), vinv));
                }
                for (; i + 1u < len; i += 2u) {
                    vst1q_f64(tk + i, vmulq_f64(vld1q_f64(tk + i), vinv));
                }
                if (i < len) tk[i] *= inv;
            } else {
                const float64x2_t vdk = vdupq_n_f64(dk);
                size_t i = 0;
                for (; i + 3u < len; i += 4u) {
                    vst1q_f64(tk + i, vdivq_f64(vld1q_f64(tk + i), vdk));
                    vst1q_f64(tk + i + 2u, vdivq_f64(vld1q_f64(tk + i + 2u), vdk));
                }
                for (; i + 1u < len; i += 2u) {
                    vst1q_f64(tk + i, vdivq_f64(vld1q_f64(tk + i), vdk));
                }
                if (i < len) tk[i] /= dk;
            }

            const double *lk = lp_ptr + (size_t)k * n_sz;
            int j = k + 1;
            for (; j + 3 < n; j += 4) {
                const double s0 = lk[j + 0];
                const double s1 = lk[j + 1];
                const double s2 = lk[j + 2];
                const double s3 = lk[j + 3];
                const float64x2_t vs0 = vdupq_n_f64(s0);
                const float64x2_t vs1 = vdupq_n_f64(s1);
                const float64x2_t vs2 = vdupq_n_f64(s2);
                const float64x2_t vs3 = vdupq_n_f64(s3);
                double *tj0 = tmp[j + 0];
                double *tj1 = tmp[j + 1];
                double *tj2 = tmp[j + 2];
                double *tj3 = tmp[j + 3];
                size_t r = 0;
                for (; r + 3u < len; r += 4u) {
                    const float64x2_t tk0 = vld1q_f64(tk + r);
                    const float64x2_t tk1 = vld1q_f64(tk + r + 2u);
                    vst1q_f64(tj0 + r,      vfmsq_f64(vld1q_f64(tj0 + r),      vs0, tk0));
                    vst1q_f64(tj0 + r + 2u, vfmsq_f64(vld1q_f64(tj0 + r + 2u), vs0, tk1));
                    vst1q_f64(tj1 + r,      vfmsq_f64(vld1q_f64(tj1 + r),      vs1, tk0));
                    vst1q_f64(tj1 + r + 2u, vfmsq_f64(vld1q_f64(tj1 + r + 2u), vs1, tk1));
                    vst1q_f64(tj2 + r,      vfmsq_f64(vld1q_f64(tj2 + r),      vs2, tk0));
                    vst1q_f64(tj2 + r + 2u, vfmsq_f64(vld1q_f64(tj2 + r + 2u), vs2, tk1));
                    vst1q_f64(tj3 + r,      vfmsq_f64(vld1q_f64(tj3 + r),      vs3, tk0));
                    vst1q_f64(tj3 + r + 2u, vfmsq_f64(vld1q_f64(tj3 + r + 2u), vs3, tk1));
                }
                for (; r + 1u < len; r += 2u) {
                    const float64x2_t tk0 = vld1q_f64(tk + r);
                    vst1q_f64(tj0 + r, vfmsq_f64(vld1q_f64(tj0 + r), vs0, tk0));
                    vst1q_f64(tj1 + r, vfmsq_f64(vld1q_f64(tj1 + r), vs1, tk0));
                    vst1q_f64(tj2 + r, vfmsq_f64(vld1q_f64(tj2 + r), vs2, tk0));
                    vst1q_f64(tj3 + r, vfmsq_f64(vld1q_f64(tj3 + r), vs3, tk0));
                }
                if (r < len) {
                    const double tv = tk[r];
                    tj0[r] -= s0 * tv;
                    tj1[r] -= s1 * tv;
                    tj2[r] -= s2 * tv;
                    tj3[r] -= s3 * tv;
                }
            }
            for (; j < n; ++j) {
                const double s = lk[j];
                if (s == 0.0) continue;
                const float64x2_t vs = vdupq_n_f64(s);
                double *tj = tmp[j];
                size_t r = 0;
                for (; r + 3u < len; r += 4u) {
                    vst1q_f64(tj + r, vfmsq_f64(vld1q_f64(tj + r), vs, vld1q_f64(tk + r)));
                    vst1q_f64(tj + r + 2u,
                              vfmsq_f64(vld1q_f64(tj + r + 2u), vs, vld1q_f64(tk + r + 2u)));
                }
                for (; r + 1u < len; r += 2u) {
                    vst1q_f64(tj + r, vfmsq_f64(vld1q_f64(tj + r), vs, vld1q_f64(tk + r)));
                }
                if (r < len) tj[r] -= s * tk[r];
            }
        }
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(B + j * ldb_sz + r0, tmp[j], len * sizeof(double));
        }
    }
}

typedef struct {
    size_t m_sz;
    int n;
    size_t ntiles;
    const double *diag_ptr;
    const double *lp_ptr;
    double *B;
    size_t ldb_sz;
} trsm_right_team_ctx_t;

static void trsm_right_team_worker(int tid, int nthreads, void *opaque) {
    const trsm_right_team_ctx_t *ctx = (const trsm_right_team_ctx_t *)opaque;
    const size_t t0 = (ctx->ntiles * (size_t)tid) / (size_t)nthreads;
    const size_t t1 = (ctx->ntiles * (size_t)(tid + 1)) / (size_t)nthreads;
    if (t0 < t1) {
        trsm_right_lower_trans_leaf_range(ctx->m_sz, ctx->n, t0, t1,
                                          ctx->diag_ptr, ctx->lp_ptr, ctx->B, ctx->ldb_sz);
    }
}

static void trsm_right_lower_trans_leaf_neon(
    int m, int n, const double *L, int ldl, double *B, int ldb) {
    double diag[SME_RIGHT_TRSM_BLOCK];
    double lp[SME_RIGHT_TRSM_BLOCK * SME_RIGHT_TRSM_BLOCK];
    for (int k = 0; k < n; ++k) {
        const double *lk = L + (size_t)k * (size_t)ldl;
        diag[k] = lk[k];
        double *dst = lp + (size_t)k * (size_t)n;
        for (int j = k + 1; j < n; ++j) {
            dst[j] = lk[j];
        }
    }
    const size_t ldb_sz = (size_t)ldb;
    const size_t m_sz = (size_t)m;
    const size_t r_tile = 64u;
    const size_t ntiles = (m_sz + r_tile - 1u) / r_tile;
    if (m < 512 || ntiles <= 4u) {
        trsm_right_lower_trans_leaf_range(m_sz, n, 0u, ntiles, diag, lp, B, ldb_sz);
        return;
    }
    trsm_right_team_ctx_t ctx = {m_sz, n, ntiles, diag, lp, B, ldb_sz};
    if (ozaki_sme_run_team(SME_ALL_TEAM_MAX, trsm_right_team_worker, &ctx) == 0) {
        return;
    }
    const double *diag_ptr = diag;
    const double *lp_ptr = lp;
    const size_t chunk_tiles = 4u;
    const size_t nchunks = (ntiles + chunk_tiles - 1u) / chunk_tiles;
    ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
        const size_t t0 = ch * chunk_tiles;
        const size_t t1 = (t0 + chunk_tiles < ntiles) ? (t0 + chunk_tiles) : ntiles;
        trsm_right_lower_trans_leaf_range(m_sz, n, t0, t1, diag_ptr, lp_ptr, B, ldb_sz);
    });
}
#endif

static int trsm_right_rec(
    const solver_leaves *leaves, int m, int n, const double *L, int ldl, double *B, int ldb) {
    if (n <= SME_RIGHT_TRSM_BLOCK) {
#if OZAKI_SME_HAVE_GCD_NEON
        trsm_right_lower_trans_leaf_neon(m, n, L, ldl, B, ldb);
        return 0;
#else
        return leaves->trsm_right_lower_trans(m, n, L, ldl, B, ldb);
#endif
    }
    const int n1 = split_half_aligned(n, SME_RIGHT_TRSM_BLOCK);
    const int n2 = n - n1;
    int rc = trsm_right_rec(leaves, m, n1, L, ldl, B, ldb);
    if (rc != 0) return rc;
    double *B2 = B + (size_t)n1 * (size_t)ldb;
    rc = update_right_rhs(leaves, m, n2, n1, B, ldb, L + (size_t)n1, ldl, B2);
    if (rc != 0) return rc;
    return trsm_right_rec(leaves, m, n2, L + (size_t)n1 * (size_t)ldl + (size_t)n1, ldl, B2, ldb);
}

#if OZAKI_SME_HAVE_GCD_NEON
static void trsm_left_lower_unit_leaf_range(
    int m, size_t c0, size_t c1, const double *lp_ptr, double *B, size_t ldb_sz) {
    const size_t m_sz = (size_t)m;
    double tmp[4][SME_LEFT_TRSM_BLOCK];
    size_t c = c0;
    for (; c + 3u < c1; c += 4u) {
        double *b0 = B + (c + 0u) * ldb_sz;
        double *b1 = B + (c + 1u) * ldb_sz;
        double *b2 = B + (c + 2u) * ldb_sz;
        double *b3 = B + (c + 3u) * ldb_sz;
        memcpy(tmp[0], b0, m_sz * sizeof(double));
        memcpy(tmp[1], b1, m_sz * sizeof(double));
        memcpy(tmp[2], b2, m_sz * sizeof(double));
        memcpy(tmp[3], b3, m_sz * sizeof(double));
        for (int k = 0; k < m; ++k) {
            const double *lk = lp_ptr + (size_t)k * m_sz;
            const double s0 = tmp[0][k];
            const double s1 = tmp[1][k];
            const double s2 = tmp[2][k];
            const double s3 = tmp[3][k];
            const float64x2_t v0 = vdupq_n_f64(s0);
            const float64x2_t v1 = vdupq_n_f64(s1);
            const float64x2_t v2 = vdupq_n_f64(s2);
            const float64x2_t v3 = vdupq_n_f64(s3);
            int i = k + 1;
            for (; i + 3 < m; i += 4) {
                const float64x2_t lv0 = vld1q_f64(lk + i);
                const float64x2_t lv1 = vld1q_f64(lk + i + 2);
                vst1q_f64(tmp[0] + i,     vfmsq_f64(vld1q_f64(tmp[0] + i),     lv0, v0));
                vst1q_f64(tmp[0] + i + 2, vfmsq_f64(vld1q_f64(tmp[0] + i + 2), lv1, v0));
                vst1q_f64(tmp[1] + i,     vfmsq_f64(vld1q_f64(tmp[1] + i),     lv0, v1));
                vst1q_f64(tmp[1] + i + 2, vfmsq_f64(vld1q_f64(tmp[1] + i + 2), lv1, v1));
                vst1q_f64(tmp[2] + i,     vfmsq_f64(vld1q_f64(tmp[2] + i),     lv0, v2));
                vst1q_f64(tmp[2] + i + 2, vfmsq_f64(vld1q_f64(tmp[2] + i + 2), lv1, v2));
                vst1q_f64(tmp[3] + i,     vfmsq_f64(vld1q_f64(tmp[3] + i),     lv0, v3));
                vst1q_f64(tmp[3] + i + 2, vfmsq_f64(vld1q_f64(tmp[3] + i + 2), lv1, v3));
            }
            for (; i + 1 < m; i += 2) {
                const float64x2_t lv = vld1q_f64(lk + i);
                vst1q_f64(tmp[0] + i, vfmsq_f64(vld1q_f64(tmp[0] + i), lv, v0));
                vst1q_f64(tmp[1] + i, vfmsq_f64(vld1q_f64(tmp[1] + i), lv, v1));
                vst1q_f64(tmp[2] + i, vfmsq_f64(vld1q_f64(tmp[2] + i), lv, v2));
                vst1q_f64(tmp[3] + i, vfmsq_f64(vld1q_f64(tmp[3] + i), lv, v3));
            }
            if (i < m) {
                const double lv = lk[i];
                tmp[0][i] -= lv * s0;
                tmp[1][i] -= lv * s1;
                tmp[2][i] -= lv * s2;
                tmp[3][i] -= lv * s3;
            }
        }
        memcpy(b0, tmp[0], m_sz * sizeof(double));
        memcpy(b1, tmp[1], m_sz * sizeof(double));
        memcpy(b2, tmp[2], m_sz * sizeof(double));
        memcpy(b3, tmp[3], m_sz * sizeof(double));
    }
    for (; c < c1; ++c) {
        double *bc = B + (size_t)c * ldb_sz;
        memcpy(tmp[0], bc, m_sz * sizeof(double));
        for (int k = 0; k < m; ++k) {
            const double *lk = lp_ptr + (size_t)k * m_sz;
            const double s0 = tmp[0][k];
            const float64x2_t v0 = vdupq_n_f64(s0);
            int i = k + 1;
            for (; i + 1 < m; i += 2) {
                const float64x2_t lv = vld1q_f64(lk + i);
                vst1q_f64(tmp[0] + i, vfmsq_f64(vld1q_f64(tmp[0] + i), lv, v0));
            }
            if (i < m) {
                tmp[0][i] -= lk[i] * s0;
            }
        }
        memcpy(bc, tmp[0], m_sz * sizeof(double));
    }
}

typedef struct {
    int m;
    size_t n_sz;
    const double *lp_ptr;
    double *B;
    size_t ldb_sz;
} trsm_left_team_ctx_t;

static void trsm_left_team_worker(int tid, int nthreads, void *opaque) {
    const trsm_left_team_ctx_t *ctx = (const trsm_left_team_ctx_t *)opaque;
    const size_t c0 = (ctx->n_sz * (size_t)tid) / (size_t)nthreads;
    const size_t c1 = (ctx->n_sz * (size_t)(tid + 1)) / (size_t)nthreads;
    if (c0 < c1) {
        trsm_left_lower_unit_leaf_range(ctx->m, c0, c1, ctx->lp_ptr, ctx->B, ctx->ldb_sz);
    }
}

static void trsm_left_lower_unit_leaf_neon(
    int m, int n, const double *L, int ldl, double *B, int ldb) {
    double lp[SME_LEFT_TRSM_BLOCK * SME_LEFT_TRSM_BLOCK];
    for (int k = 0; k < m; ++k) {
        const double *lk = L + (size_t)k * (size_t)ldl;
        double *dst = lp + (size_t)k * (size_t)m;
        for (int i = k + 1; i < m; ++i) {
            dst[i] = lk[i];
        }
    }
    const size_t ldb_sz = (size_t)ldb;
    const size_t n_sz = (size_t)n;
    if (n < 256) {
        trsm_left_lower_unit_leaf_range(m, 0u, n_sz, lp, B, ldb_sz);
        return;
    }
    trsm_left_team_ctx_t ctx = {m, n_sz, lp, B, ldb_sz};
    if (ozaki_sme_run_team(SME_ALL_TEAM_MAX, trsm_left_team_worker, &ctx) == 0) {
        return;
    }
    const double *lp_ptr = lp;
    const size_t chunk = 64u;
    const size_t nchunks = (n_sz + chunk - 1u) / chunk;
    ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
        const size_t c0 = ch * chunk;
        const size_t c1 = (c0 + chunk < n_sz) ? (c0 + chunk) : n_sz;
        trsm_left_lower_unit_leaf_range(m, c0, c1, lp_ptr, B, ldb_sz);
    });
}

static int potrf_lower_leaf_neon(int n, double *A, int lda) {
    double buf[SME_POTRF_LEAF][SME_POTRF_LEAF];
    const size_t lda_sz = (size_t)lda;
    for (int j = 0; j < n; ++j) {
        const double *col = A + (size_t)j * lda_sz;
        memcpy(&buf[j][j], col + j, (size_t)(n - j) * sizeof(double));
    }
    int fail_info = 0;
    for (int j = 0; j < n; ++j) {
        const double diag = buf[j][j];
        if (!(diag > 0.0)) {
            fail_info = j + 1;
            break;
        }
        const double ljj = sqrt(diag);
        buf[j][j] = ljj;
        if (ljj >= 1e-150) {
            const double inv = 1.0 / ljj;
            const float64x2_t vinv = vdupq_n_f64(inv);
            int i = j + 1;
            for (; i + 1 < n; i += 2) {
                vst1q_f64(&buf[j][i], vmulq_f64(vld1q_f64(&buf[j][i]), vinv));
            }
            if (i < n) buf[j][i] *= inv;
        } else {
            const float64x2_t vljj = vdupq_n_f64(ljj);
            int i = j + 1;
            for (; i + 1 < n; i += 2) {
                vst1q_f64(&buf[j][i], vdivq_f64(vld1q_f64(&buf[j][i]), vljj));
            }
            if (i < n) buf[j][i] /= ljj;
        }
        const double *lj = buf[j];
        for (int c = j + 1; c < n; ++c) {
            const double s = lj[c];
            if (s == 0.0) continue;
            const float64x2_t vs = vdupq_n_f64(s);
            double *col_c = buf[c];
            int i = c;
            for (; i + 3 < n; i += 4) {
                vst1q_f64(col_c + i, vfmsq_f64(vld1q_f64(col_c + i), vs, vld1q_f64(lj + i)));
                vst1q_f64(col_c + i + 2,
                          vfmsq_f64(vld1q_f64(col_c + i + 2), vs, vld1q_f64(lj + i + 2)));
            }
            for (; i + 1 < n; i += 2) {
                vst1q_f64(col_c + i, vfmsq_f64(vld1q_f64(col_c + i), vs, vld1q_f64(lj + i)));
            }
            if (i < n) col_c[i] -= s * lj[i];
        }
    }
    const int write_cols = (fail_info == 0) ? n : fail_info;
    for (int j = 0; j < write_cols; ++j) {
        double *col = A + (size_t)j * lda_sz;
        memcpy(col + j, &buf[j][j], (size_t)(n - j) * sizeof(double));
    }
    return fail_info;
}

static void syrk_lower_leaf_neon(
    int n, int k, double alpha, const double *A, int lda,
    double beta, double *C, int ldc) {
    double acc[SME_SYRK_LEAF][SME_SYRK_LEAF];
    for (int j = 0; j < n; ++j) {
        memset(&acc[j][j], 0, (size_t)(n - j) * sizeof(double));
    }
    const size_t lda_sz = (size_t)lda;
    const size_t n_sz = (size_t)n;
    double ab[64][SME_SYRK_LEAF];
    for (int p0 = 0; p0 < k; p0 += 64) {
        const int kp = min_int(64, k - p0);
        for (int p = 0; p < kp; ++p) {
            memcpy(ab[p], A + (size_t)(p0 + p) * lda_sz, n_sz * sizeof(double));
        }
        int p = 0;
        for (; p + 1 < kp; p += 2) {
            const double *a0 = ab[p];
            const double *a1 = ab[p + 1];
            for (int j = 0; j < n; ++j) {
                const float64x2_t s0 = vdupq_n_f64(a0[j]);
                const float64x2_t s1 = vdupq_n_f64(a1[j]);
                double *cj = acc[j];
                int i = j;
                for (; i + 1 < n; i += 2) {
                    float64x2_t v = vld1q_f64(cj + i);
                    v = vfmaq_f64(v, s0, vld1q_f64(a0 + i));
                    v = vfmaq_f64(v, s1, vld1q_f64(a1 + i));
                    vst1q_f64(cj + i, v);
                }
                if (i < n) {
                    cj[i] = fma(a1[j], a1[i], fma(a0[j], a0[i], cj[i]));
                }
            }
        }
        if (p < kp) {
            const double *a0 = ab[p];
            for (int j = 0; j < n; ++j) {
                const float64x2_t s0 = vdupq_n_f64(a0[j]);
                double *cj = acc[j];
                int i = j;
                for (; i + 1 < n; i += 2) {
                    vst1q_f64(cj + i, vfmaq_f64(vld1q_f64(cj + i), s0, vld1q_f64(a0 + i)));
                }
                if (i < n) {
                    cj[i] = fma(a0[j], a0[i], cj[i]);
                }
            }
        }
    }
    const size_t ldc_sz = (size_t)ldc;
    const float64x2_t va = vdupq_n_f64(alpha);
    const float64x2_t vb = vdupq_n_f64(beta);
    for (int j = 0; j < n; ++j) {
        double *col = C + (size_t)j * ldc_sz;
        const double *aj = acc[j];
        int i = j;
        if (beta == 0.0) {
            for (; i + 1 < n; i += 2) {
                vst1q_f64(col + i, vmulq_f64(va, vld1q_f64(aj + i)));
            }
            if (i < n) col[i] = alpha * aj[i];
        } else if (beta == 1.0) {
            for (; i + 1 < n; i += 2) {
                vst1q_f64(col + i, vaddq_f64(vmulq_f64(va, vld1q_f64(aj + i)), vld1q_f64(col + i)));
            }
            if (i < n) col[i] = alpha * aj[i] + col[i];
        } else {
            for (; i + 1 < n; i += 2) {
                vst1q_f64(col + i,
                          vaddq_f64(vmulq_f64(va, vld1q_f64(aj + i)),
                                    vmulq_f64(vb, vld1q_f64(col + i))));
            }
            if (i < n) col[i] = alpha * aj[i] + beta * col[i];
        }
    }
}

/* Single-pass K<=8 NEON rank-kb update on a row range [r0, r1). */
static void getrf_leaf_update_rows(
    double *buf, size_t ld, int jb0, int kb, int c_start, int c_end, int r0, int r1) {
    if (r0 >= r1) return;
    const double *L_cols[8];
    for (int k = 0; k < kb; ++k) {
        L_cols[k] = buf + (size_t)(jb0 + k) * ld;
    }
    int c = c_start;
    for (; c + 3 < c_end; c += 4) {
        double *c0 = buf + (size_t)(c + 0) * ld;
        double *c1 = buf + (size_t)(c + 1) * ld;
        double *c2 = buf + (size_t)(c + 2) * ld;
        double *c3 = buf + (size_t)(c + 3) * ld;
        float64x2_t u0[8], u1[8], u2[8], u3[8];
        double s0[8], s1[8], s2[8], s3[8];
        for (int k = 0; k < kb; ++k) {
            s0[k] = c0[jb0 + k]; u0[k] = vdupq_n_f64(s0[k]);
            s1[k] = c1[jb0 + k]; u1[k] = vdupq_n_f64(s1[k]);
            s2[k] = c2[jb0 + k]; u2[k] = vdupq_n_f64(s2[k]);
            s3[k] = c3[jb0 + k]; u3[k] = vdupq_n_f64(s3[k]);
        }
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            float64x2_t a0 = vld1q_f64(c0 + r);
            float64x2_t a1 = vld1q_f64(c1 + r);
            float64x2_t a2 = vld1q_f64(c2 + r);
            float64x2_t a3 = vld1q_f64(c3 + r);
            for (int k = 0; k < kb; ++k) {
                const float64x2_t lv = vld1q_f64(L_cols[k] + r);
                a0 = vfmsq_f64(a0, lv, u0[k]);
                a1 = vfmsq_f64(a1, lv, u1[k]);
                a2 = vfmsq_f64(a2, lv, u2[k]);
                a3 = vfmsq_f64(a3, lv, u3[k]);
            }
            vst1q_f64(c0 + r, a0);
            vst1q_f64(c1 + r, a1);
            vst1q_f64(c2 + r, a2);
            vst1q_f64(c3 + r, a3);
        }
        if (r < r1) {
            double v0 = c0[r], v1 = c1[r], v2 = c2[r], v3 = c3[r];
            for (int k = 0; k < kb; ++k) {
                const double lv = L_cols[k][r];
                v0 -= lv * s0[k];
                v1 -= lv * s1[k];
                v2 -= lv * s2[k];
                v3 -= lv * s3[k];
            }
            c0[r] = v0; c1[r] = v1; c2[r] = v2; c3[r] = v3;
        }
    }
    for (; c < c_end; ++c) {
        double *cc = buf + (size_t)c * ld;
        float64x2_t uc[8];
        double sc[8];
        for (int k = 0; k < kb; ++k) {
            sc[k] = cc[jb0 + k];
            uc[k] = vdupq_n_f64(sc[k]);
        }
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            float64x2_t ac = vld1q_f64(cc + r);
            for (int k = 0; k < kb; ++k) {
                ac = vfmsq_f64(ac, vld1q_f64(L_cols[k] + r), uc[k]);
            }
            vst1q_f64(cc + r, ac);
        }
        if (r < r1) {
            double vc = cc[r];
            for (int k = 0; k < kb; ++k) vc -= L_cols[k][r] * sc[k];
            cc[r] = vc;
        }
    }
}

/* Scan column cj[start..end) for argmax |cj[r]| with exact lowest-index tie-breaking. */
static void idamax_neon_range(const double *cj, int start, int end,
                              double *out_max, int *out_piv) {
    if (start >= end) {
        *out_max = -1.0;
        *out_piv = -1;
        return;
    }
    int piv = start;
    double max_abs = fabs(cj[start]);
    int i = start + 1;
    while (i + 32 <= end) {
        float64x2_t m0 = vabsq_f64(vld1q_f64(cj + i));
        float64x2_t m1 = vabsq_f64(vld1q_f64(cj + i + 2));
        float64x2_t m2 = vabsq_f64(vld1q_f64(cj + i + 4));
        float64x2_t m3 = vabsq_f64(vld1q_f64(cj + i + 6));
        for (int r = i + 8; r < i + 32; r += 8) {
            m0 = vmaxnmq_f64(m0, vabsq_f64(vld1q_f64(cj + r)));
            m1 = vmaxnmq_f64(m1, vabsq_f64(vld1q_f64(cj + r + 2)));
            m2 = vmaxnmq_f64(m2, vabsq_f64(vld1q_f64(cj + r + 4)));
            m3 = vmaxnmq_f64(m3, vabsq_f64(vld1q_f64(cj + r + 6)));
        }
        const float64x2_t m01 = vmaxnmq_f64(m0, m1);
        const float64x2_t m23 = vmaxnmq_f64(m2, m3);
        const double blk_max = vmaxnmvq_f64(vmaxnmq_f64(m01, m23));
        if (blk_max > max_abs) {
            for (int r = i; r < i + 32; ++r) {
                const double v = fabs(cj[r]);
                if (v > max_abs) {
                    max_abs = v;
                    piv = r;
                }
            }
        }
        i += 32;
    }
    for (; i < end; ++i) {
        const double v = fabs(cj[i]);
        if (v > max_abs) {
            max_abs = v;
            piv = i;
        }
    }
    *out_max = max_abs;
    *out_piv = piv;
}

/* Fused single-pass NEON column scale + mini-panel rank-1 update over rows [r0, r1).
 * Scales cj[r] /= diag AND updates buf[c*ld + r] -= cj[r] * u[c-(j+1)] while cj[r]
 * stays live in NEON registers (zero reload of column j!). */
static void getrf_scale_and_rank1_rows(
    double *buf, size_t ld, int j, int jb_end, double diag,
    const double *u_row, int r0, int r1) {
    if (r0 >= r1) return;
    double *cj = buf + (size_t)j * ld;
    const int rem_cols = jb_end - (j + 1);
    double *cols[7];
    float64x2_t vu[7];
    double su[7];
    int active = 0;
    for (int c = 0; c < rem_cols; ++c) {
        const double s = u_row[c];
        if (s != 0.0) {
            cols[active] = buf + (size_t)(j + 1 + c) * ld;
            su[active] = s;
            vu[active] = vdupq_n_f64(s);
            ++active;
        }
    }
    const bool use_mul = fabs(diag) >= 1e-300;
    const double inv = use_mul ? (1.0 / diag) : 0.0;
    const float64x2_t vinv = vdupq_n_f64(inv);
    const float64x2_t vdiag = vdupq_n_f64(diag);

    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const float64x2_t raw0 = vld1q_f64(cj + r);
        const float64x2_t raw1 = vld1q_f64(cj + r + 2);
        const float64x2_t l0 = use_mul ? vmulq_f64(raw0, vinv) : vdivq_f64(raw0, vdiag);
        const float64x2_t l1 = use_mul ? vmulq_f64(raw1, vinv) : vdivq_f64(raw1, vdiag);
        vst1q_f64(cj + r, l0);
        vst1q_f64(cj + r + 2, l1);
        for (int a = 0; a < active; ++a) {
            double *cc = cols[a];
            const float64x2_t s = vu[a];
            vst1q_f64(cc + r,     vfmsq_f64(vld1q_f64(cc + r),     l0, s));
            vst1q_f64(cc + r + 2, vfmsq_f64(vld1q_f64(cc + r + 2), l1, s));
        }
    }
    for (; r + 1 < r1; r += 2) {
        const float64x2_t raw0 = vld1q_f64(cj + r);
        const float64x2_t l0 = use_mul ? vmulq_f64(raw0, vinv) : vdivq_f64(raw0, vdiag);
        vst1q_f64(cj + r, l0);
        for (int a = 0; a < active; ++a) {
            double *cc = cols[a];
            vst1q_f64(cc + r, vfmsq_f64(vld1q_f64(cc + r), l0, vu[a]));
        }
    }
    if (r < r1) {
        const double lv = use_mul ? (cj[r] * inv) : (cj[r] / diag);
        cj[r] = lv;
        for (int a = 0; a < active; ++a) {
            cols[a][r] -= lv * su[a];
        }
    }
}

typedef struct {
    double *buf;
    size_t ld;
    int m;
    int n;
    int k_min;
    int *ipiv;
    int info;
    bool completed;
    double cur_diag;
    double cur_u[8];
    double local_max[SME_PANEL_TEAM_MAX];
    int local_piv[SME_PANEL_TEAM_MAX];
    sme_team_barrier_t bar;
} getrf_leaf_team_ctx_t;

/* Single-dispatch fused Super-cluster parallel tall-panel LU leaf:
 * All 6 Super cores share ONE L2 cache (~50-100ns atomic barriers) and keep their
 * row strip L1D/L2-hot across idamax, fused scale+rank1, pivot swaps, and rank-8 GEMM. */
static void getrf_leaf_team_worker(int tid, int nthreads, void *opaque) {
    getrf_leaf_team_ctx_t *ctx = (getrf_leaf_team_ctx_t *)opaque;
    if (nthreads != ctx->bar.nthreads) return;
    double *buf = ctx->buf;
    const size_t ld = ctx->ld;
    const int m = ctx->m;
    const int n = ctx->n;
    const int k_min = ctx->k_min;
    int *ipiv = ctx->ipiv;

    const int r0 = (tid == 0) ? 0 : (((m * tid) / nthreads) & ~1);
    const int r1 = (tid == nthreads - 1) ? m : (((m * (tid + 1)) / nthreads) & ~1);
    int local_sense = 0;

    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = min_int(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        for (int j = jb0; j < jb_end; ++j) {
            const double *cj = buf + (size_t)j * ld;
            const int sr = (r0 > j) ? r0 : j;
            idamax_neon_range(cj, sr, r1, &ctx->local_max[tid], &ctx->local_piv[tid]);

            sme_team_barrier_wait(&ctx->bar, &local_sense);

            if (tid == 0) {
                int piv = j;
                double max_abs = fabs(cj[j]);
                for (int t = 0; t < nthreads; ++t) {
                    if (ctx->local_piv[t] >= 0 && ctx->local_max[t] > max_abs) {
                        max_abs = ctx->local_max[t];
                        piv = ctx->local_piv[t];
                    }
                }
                ipiv[j] = piv;
                if (piv != j) {
                    for (int c = jb0; c < jb_end; ++c) {
                        double *col = buf + (size_t)c * ld;
                        const double tmp = col[j];
                        col[j] = col[piv];
                        col[piv] = tmp;
                    }
                }
                const double diag = buf[(size_t)j * ld + (size_t)j];
                ctx->cur_diag = diag;
                if (diag == 0.0 && ctx->info == 0) {
                    ctx->info = j + 1;
                }
                for (int c = j + 1; c < jb_end; ++c) {
                    ctx->cur_u[c - (j + 1)] = buf[(size_t)c * ld + (size_t)j];
                }
            }

            sme_team_barrier_wait(&ctx->bar, &local_sense);

            const double diag = ctx->cur_diag;
            if (diag != 0.0 && j + 1 < m) {
                const int ur0 = (r0 > j + 1) ? r0 : (j + 1);
                getrf_scale_and_rank1_rows(buf, ld, j, jb_end, diag, ctx->cur_u, ur0, r1);
            }

            sme_team_barrier_wait(&ctx->bar, &local_sense);
        }

        /* Parallelize left [0, jb0) swaps and right [jb_end, n) swaps + <=8x1 TRSM. */
        if (jb0 > 0) {
            const int lc0 = (jb0 * tid) / nthreads;
            const int lc1 = (jb0 * (tid + 1)) / nthreads;
            for (int c = lc0; c < lc1; ++c) {
                double *col = buf + (size_t)c * ld;
                for (int j = jb0; j < jb_end; ++j) {
                    const int piv = ipiv[j];
                    if (piv != j) {
                        const double tmp = col[j];
                        col[j] = col[piv];
                        col[piv] = tmp;
                    }
                }
            }
        }
        const int n_right = n - jb_end;
        if (n_right > 0) {
            const int rc0 = jb_end + (n_right * tid) / nthreads;
            const int rc1 = jb_end + (n_right * (tid + 1)) / nthreads;
            for (int c = rc0; c < rc1; ++c) {
                double *col = buf + (size_t)c * ld;
                for (int j = jb0; j < jb_end; ++j) {
                    const int piv = ipiv[j];
                    if (piv != j) {
                        const double tmp = col[j];
                        col[j] = col[piv];
                        col[piv] = tmp;
                    }
                }
                double *ucol = col + jb0;
                for (int k = 0; k < kb; ++k) {
                    const double sk = ucol[k];
                    if (sk == 0.0) continue;
                    const double *lk = buf + (size_t)(jb0 + k) * ld + jb0;
                    for (int i = k + 1; i < kb; ++i) {
                        ucol[i] -= lk[i] * sk;
                    }
                }
            }
        }

        sme_team_barrier_wait(&ctx->bar, &local_sense);

        if (n_right > 0 && jb_end < m) {
            const int tr0 = (r0 > jb_end) ? r0 : jb_end;
            getrf_leaf_update_rows(buf, ld, jb0, kb, jb_end, n, tr0, r1);
            sme_team_barrier_wait(&ctx->bar, &local_sense);
        }
    }
    if (tid == 0) ctx->completed = true;
}

/* Parallel panel copy helper (uses SME thread pool, zero GCD contention). */
typedef struct {
    double *dst;
    size_t dst_ld;
    const double *src;
    size_t src_ld;
    size_t col_bytes;
    int n;
} copy_cols_ctx_t;

static void copy_cols_worker(int tid, int nthreads, void *opaque) {
    const copy_cols_ctx_t *ctx = (const copy_cols_ctx_t *)opaque;
    const int c0 = (ctx->n * tid) / nthreads;
    const int c1 = (ctx->n * (tid + 1)) / nthreads;
    for (int c = c0; c < c1; ++c) {
        memcpy(ctx->dst + (size_t)c * ctx->dst_ld,
               ctx->src + (size_t)c * ctx->src_ld,
               ctx->col_bytes);
    }
}

static void copy_panel_cols(double *dst, size_t dst_ld, const double *src, size_t src_ld,
                            int m, int n) {
    const size_t col_bytes = (size_t)m * sizeof(double);
    if ((uint64_t)m * (uint64_t)n >= 65536ULL && n >= 8) {
        copy_cols_ctx_t ctx = {dst, dst_ld, src, src_ld, col_bytes, n};
        if (ozaki_sme_run_team(SME_ALL_TEAM_MAX, copy_cols_worker, &ctx) == 0) {
            return;
        }
        ozaki_cpu_dispatch_apply((size_t)n, ^(size_t c) {
            memcpy(dst + c * dst_ld, src + c * src_ld, col_bytes);
        });
        return;
    }
    for (int c = 0; c < n; ++c) {
        memcpy(dst + (size_t)c * dst_ld, src + (size_t)c * src_ld, col_bytes);
    }
}

static int getrf_panel_leaf_neon(
    const solver_leaves *leaves, int m, int n, double *A, int lda, int *ipiv,
    bool in_packed_buf) {
    const int k_min = min_int(m, n);
    double *buf = A;
    size_t ld = (size_t)lda;
    double stack_buf[272 * SME_GETRF_PANEL_BLOCK];
    bool heap_buf = false;
    bool borrowed_cache = false;
    bool need_copy = !in_packed_buf;

    if (need_copy) {
        ld = ((size_t)m + 15u) & ~(size_t)15u;
        if (ld == 0u) ld = 16u;
        if ((ld & 127u) == 0u) ld += 16u;

        if (ld <= 272u && n <= SME_GETRF_PANEL_BLOCK) {
            buf = stack_buf;
        } else {
            if ((size_t)n > SIZE_MAX / (ld * sizeof(double))) {
                return leaves->getrf_panel(m, n, A, lda, ipiv);
            }
            buf = acquire_leaf_scratch(ld * (size_t)n, &borrowed_cache);
            if (!buf) return leaves->getrf_panel(m, n, A, lda, ipiv);
            heap_buf = true;
        }
        copy_panel_cols(buf, ld, A, (size_t)lda, m, n);
    }

    int info = 0;
    if (m >= 1024 && k_min >= 8) {
        int sme = 0, neon = 0;
        ozaki_cpu_sme_neon_get_config(NULL, &sme, &neon);
        const int total_workers = sme + neon;
        const int team_n = min_int(SME_PANEL_TEAM_MAX, total_workers > 0 ? total_workers : 1);
        if (team_n >= 2) {
            getrf_leaf_team_ctx_t ctx;
            memset(&ctx, 0, sizeof(ctx));
            ctx.buf = buf;
            ctx.ld = ld;
            ctx.m = m;
            ctx.n = n;
            ctx.k_min = k_min;
            ctx.ipiv = ipiv;
            sme_team_barrier_init(&ctx.bar, team_n);
            if (ozaki_sme_run_team(team_n, getrf_leaf_team_worker, &ctx) == 0 && ctx.completed) {
                info = ctx.info;
                if (need_copy) {
                    copy_panel_cols(A, (size_t)lda, buf, ld, m, n);
                    if (heap_buf) release_leaf_scratch(buf, borrowed_cache);
                }
                return info;
            }
        }
    }

    /* Small-m / single-threaded fast NEON path (with fused scale + mini-panel update). */
    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = min_int(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        for (int j = jb0; j < jb_end; ++j) {
            double *cj = buf + (size_t)j * ld;
            double max_abs = 0.0;
            int piv = j;
            idamax_neon_range(cj, j, m, &max_abs, &piv);
            if (piv < 0) piv = j;
            ipiv[j] = piv;
            if (piv != j) {
                for (int c = jb0; c < jb_end; ++c) {
                    double *col = buf + (size_t)c * ld;
                    const double tmp = col[j];
                    col[j] = col[piv];
                    col[piv] = tmp;
                }
            }
            const double diag = cj[j];
            if (diag == 0.0) {
                if (info == 0) info = j + 1;
                continue;
            }
            if (j + 1 >= m) continue;

            double u_row[8];
            for (int c = j + 1; c < jb_end; ++c) {
                u_row[c - (j + 1)] = buf[(size_t)c * ld + (size_t)j];
            }
            getrf_scale_and_rank1_rows(buf, ld, j, jb_end, diag, u_row, j + 1, m);
        }

        for (int c = 0; c < jb0; ++c) {
            double *col = buf + (size_t)c * ld;
            for (int j = jb0; j < jb_end; ++j) {
                const int piv = ipiv[j];
                if (piv != j) {
                    const double tmp = col[j];
                    col[j] = col[piv];
                    col[piv] = tmp;
                }
            }
        }
        const int n_right = n - jb_end;
        if (n_right > 0) {
            for (int c = jb_end; c < n; ++c) {
                double *col = buf + (size_t)c * ld;
                for (int j = jb0; j < jb_end; ++j) {
                    const int piv = ipiv[j];
                    if (piv != j) {
                        const double tmp = col[j];
                        col[j] = col[piv];
                        col[piv] = tmp;
                    }
                }
                double *ucol = col + jb0;
                for (int k = 0; k < kb; ++k) {
                    const double sk = ucol[k];
                    if (sk == 0.0) continue;
                    const double *lk = buf + (size_t)(jb0 + k) * ld + jb0;
                    for (int i = k + 1; i < kb; ++i) {
                        ucol[i] -= lk[i] * sk;
                    }
                }
            }
            if (jb_end < m) {
                getrf_leaf_update_rows(buf, ld, jb0, kb, jb_end, n, jb_end, m);
            }
        }
    }

    if (need_copy) {
        copy_panel_cols(A, (size_t)lda, buf, ld, m, n);
        if (heap_buf) release_leaf_scratch(buf, borrowed_cache);
    }
    return info;
}
#endif

static int trsm_left_lower_unit_rec(
    const solver_leaves *leaves, int m, int n, const double *L, int ldl, double *B, int ldb) {
    if (m <= SME_LEFT_TRSM_BLOCK) {
#if OZAKI_SME_HAVE_GCD_NEON
        trsm_left_lower_unit_leaf_neon(m, n, L, ldl, B, ldb);
        return 0;
#else
        return leaves->trsm_left_lower_unit(m, n, L, ldl, B, ldb);
#endif
    }
    const int m1 = split_half_aligned(m, SME_LEFT_TRSM_BLOCK);
    const int m2 = m - m1;
    int rc = trsm_left_lower_unit_rec(leaves, m1, n, L, ldl, B, ldb);
    if (rc != 0) return rc;
    const double *L21 = L + (size_t)m1;
    double *B2 = B + (size_t)m1;
    rc = update_left_rhs(leaves, m2, n, m1, L21, ldl, B, ldb, B2, ldb);
    if (rc != 0) return rc;
    return trsm_left_lower_unit_rec(leaves, m2, n,
                                    L + (size_t)m1 * (size_t)ldl + (size_t)m1, ldl, B2, ldb);
}

/* Column-slabbed recursive left-lower unit TRSM: keeps m x 4096 slabs hot in SLC. */
static int trsm_left_lower_unit_blocked(
    const solver_leaves *leaves, int m, int n, const double *L, int ldl, double *B, int ldb) {
    if (m >= 256 && n > SME_LEFT_TRSM_SLAB) {
        for (int c0 = 0; c0 < n; c0 += SME_LEFT_TRSM_SLAB) {
            const int nc = min_int(SME_LEFT_TRSM_SLAB, n - c0);
            const int rc = trsm_left_lower_unit_rec(
                leaves, m, nc, L, ldl, B + (size_t)c0 * (size_t)ldb, ldb);
            if (rc != 0) return rc;
        }
        return 0;
    }
    return trsm_left_lower_unit_rec(leaves, m, n, L, ldl, B, ldb);
}

static int getrf_panel_rec(
    const solver_leaves *leaves, int m, int n, double *A, int lda, int *ipiv,
    bool in_packed_buf) {
    const int k_min = min_int(m, n);
    if (k_min <= SME_GETRF_PANEL_BLOCK) {
#if OZAKI_SME_HAVE_GCD_NEON
        return getrf_panel_leaf_neon(leaves, m, n, A, lda, ipiv, in_packed_buf);
#else
        (void)in_packed_buf;
        return leaves->getrf_panel(m, n, A, lda, ipiv);
#endif
    }
    const int n1 = split_half_aligned(k_min, SME_GETRF_PANEL_BLOCK);
    const int n2 = n - n1;
    const int info1 = getrf_panel_rec(leaves, m, n1, A, lda, ipiv, in_packed_buf);
    if (info1 < 0) return -1;

    double *right = A + (size_t)n1 * (size_t)lda;
#if OZAKI_SME_HAVE_GCD_NEON
    if (sme_neon_laswp_fast(n2, right, lda, 0, n1, ipiv) != 0) return -1;
#else
    if (ozaki_cpu_neon_laswp(n2, right, lda, 0, n1, ipiv) != 0) return -1;
#endif

    if (trsm_left_lower_unit_rec(leaves, n1, n2, A, lda, right, lda) != 0) return -1;

    const int m2 = m - n1;
    int rc = update_left_rhs(leaves, m2, n2, n1, A + (size_t)n1, lda, right, lda,
                             right + (size_t)n1, lda);
    if (rc != 0) return rc;

    const int info2 = getrf_panel_rec(leaves, m2, n2, right + (size_t)n1, lda, ipiv + n1,
                                      in_packed_buf);
    if (info2 < 0) return -1;

    const int k2 = min_int(m2, n2);
    for (int i = 0; i < k2; ++i) {
        ipiv[n1 + i] += n1;
    }
#if OZAKI_SME_HAVE_GCD_NEON
    if (sme_neon_laswp_fast(n1, A, lda, n1, n1 + k2, ipiv) != 0) return -1;
#else
    if (ozaki_cpu_neon_laswp(n1, A, lda, n1, n1 + k2, ipiv) != 0) return -1;
#endif

    if (info1 > 0) return info1;
    return info2 > 0 ? n1 + info2 : 0;
}

#if OZAKI_SME_HAVE_GCD_NEON
typedef struct {
    int n;
    int k;
    double alpha;
    const double *A;
    int lda;
    double beta;
    double *C;
    int ldc;
    size_t ndiags;
} syrk_diag_team_ctx_t;

static void syrk_diag_team_worker(int tid, int nthreads, void *opaque) {
    const syrk_diag_team_ctx_t *ctx = (const syrk_diag_team_ctx_t *)opaque;
    for (size_t d = (size_t)tid; d < ctx->ndiags; d += (size_t)nthreads) {
        const int off = (int)(d * (size_t)SME_SYRK_LEAF);
        const int sz = min_int(SME_SYRK_LEAF, ctx->n - off);
        syrk_lower_leaf_neon(sz, ctx->k, ctx->alpha, ctx->A + (size_t)off, ctx->lda,
                             ctx->beta,
                             ctx->C + (size_t)off * (size_t)ctx->ldc + (size_t)off, ctx->ldc);
    }
}
#endif

static int syrk_offdiag_rec(
    const solver_leaves *leaves, int n, int k, double alpha,
    const double *A, int lda, double beta, double *C, int ldc,
    ozaki_sme_exec_mode_t exec_mode) {
    if (n <= SME_SYRK_LEAF) {
#if OZAKI_SME_HAVE_GCD_NEON
        return 0;
#else
        return leaves->syrk_lower(n, k, alpha, A, lda, beta, C, ldc);
#endif
    }
    const int n1 = split_half_aligned(n, SME_SYRK_LEAF);
    const int n2 = n - n1;
    int rc = syrk_offdiag_rec(leaves, n1, k, alpha, A, lda, beta, C, ldc, exec_mode);
    if (rc != 0) return rc;

    const bool use_sme = n2 >= 16 && n1 >= 16 && k >= 16;
    if (use_sme &&
        ozaki_cpu_sme_neon_dgemm_ex(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS,
                                    n2, n1, k, alpha, A + (size_t)n1, lda, A, lda,
                                    beta, C + (size_t)n1, ldc, exec_mode) == 0) {
        rc = 0;
    } else {
        rc = ozaki_cpu_neon_dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS,
                                  n2, n1, k, alpha, A + (size_t)n1, lda, A, lda,
                                  beta, C + (size_t)n1, ldc);
    }
    if (rc != 0) return rc;
    return syrk_offdiag_rec(leaves, n2, k, alpha, A + (size_t)n1, lda,
                            beta, C + (size_t)n1 * (size_t)ldc + (size_t)n1, ldc, exec_mode);
}

static int syrk_lower_rec(
    const solver_leaves *leaves, int n, int k, double alpha,
    const double *A, int lda, double beta, double *C, int ldc,
    ozaki_sme_exec_mode_t exec_mode) {
#if OZAKI_SME_HAVE_GCD_NEON
    if (n <= SME_SYRK_LEAF) {
        syrk_lower_leaf_neon(n, k, alpha, A, lda, beta, C, ldc);
        return 0;
    }
    const size_t ndiags = (size_t)((n + SME_SYRK_LEAF - 1) / SME_SYRK_LEAF);
    if (ndiags >= 2u && k >= 32) {
        const int max_t = (exec_mode == OZAKI_SME_EXEC_SME3) ? 3 : SME_ALL_TEAM_MAX;
        syrk_diag_team_ctx_t ctx = {n, k, alpha, A, lda, beta, C, ldc, ndiags};
        if (ozaki_sme_run_team(max_t, syrk_diag_team_worker, &ctx) != 0) {
            ozaki_cpu_dispatch_apply(ndiags, ^(size_t d) {
                const int off = (int)(d * (size_t)SME_SYRK_LEAF);
                const int sz = min_int(SME_SYRK_LEAF, n - off);
                syrk_lower_leaf_neon(sz, k, alpha, A + (size_t)off, lda,
                                     beta, C + (size_t)off * (size_t)ldc + (size_t)off, ldc);
            });
        }
    } else {
        for (size_t d = 0u; d < ndiags; ++d) {
            const int off = (int)(d * (size_t)SME_SYRK_LEAF);
            const int sz = min_int(SME_SYRK_LEAF, n - off);
            syrk_lower_leaf_neon(sz, k, alpha, A + (size_t)off, lda,
                                 beta, C + (size_t)off * (size_t)ldc + (size_t)off, ldc);
        }
    }
    return syrk_offdiag_rec(leaves, n, k, alpha, A, lda, beta, C, ldc, exec_mode);
#else
    return syrk_offdiag_rec(leaves, n, k, alpha, A, lda, beta, C, ldc, exec_mode);
#endif
}

static int potrf_lower_rec(const solver_leaves *leaves, int n, double *A, int lda) {
    if (n <= SME_POTRF_LEAF) {
#if OZAKI_SME_HAVE_GCD_NEON
        return potrf_lower_leaf_neon(n, A, lda);
#else
        return factor_chol_leaf(leaves, n, A, lda);
#endif
    }
    const int n1 = split_half_aligned(n, SME_POTRF_LEAF);
    const int n2 = n - n1;
    const int info1 = potrf_lower_rec(leaves, n1, A, lda);
    if (info1 != 0) return info1;

    double *A21 = A + (size_t)n1;
    if (trsm_right_rec(leaves, n2, n1, A, lda, A21, lda) != 0) return -1;

    double *A22 = A + (size_t)n1 * (size_t)lda + (size_t)n1;
    if (syrk_lower_rec(leaves, n2, n1, -1.0, A21, lda, 1.0, A22, lda,
                       OZAKI_SME_EXEC_DEFAULT) != 0) return -1;

    const int info2 = potrf_lower_rec(leaves, n2, A22, lda);
    if (info2 < 0) return info2;
    return info2 > 0 ? n1 + info2 : 0;
}

int ozaki_sme_neon_getrf_panel(int m, int n, double *A, int lda, int *ipiv) {
    if (m < 0 || n < 0 || !ozaki_cpu_sme_neon_available()) return -1;
    if (m == 0 || n == 0) return 0;
    const int count = min_int(m, n);
    size_t span, pivot_bytes;
    if (!matrix_span(A, m, n, lda, &span) || !pivots_valid(ipiv, count, &pivot_bytes) ||
        ranges_overlap(A, span, ipiv, pivot_bytes)) return -1;
    const solver_leaves *leaves = option_a_leaves();
    bool use_self_contained = true;
#ifdef OZAKI_PHASE56_ABLATIONS
    const char *env = getenv("OZAKI_BENCH_SME_PRIMITIVES");
    if (env && strcmp(env, "disable") == 0) use_self_contained = false;
#endif
    if (!use_self_contained) return leaves->getrf_panel(m, n, A, lda, ipiv);

#if OZAKI_SME_HAVE_GCD_NEON
    /* Pack the entire active panel ONCE into a compact conflict-free scratch buffer
     * (non-multiple-of-128 stride) so all recursive laswp/trsm/dgemm/leaf steps
     * run in-place with zero 128KB-strided L1D thrashing and zero per-leaf copies. */
    if (m >= 256 && n > SME_GETRF_PANEL_BLOCK) {
        size_t ld = ((size_t)m + 15u) & ~(size_t)15u;
        if ((ld & 127u) == 0u) ld += 16u;
        const size_t max_pack_elems = 24u * 1024u * 1024u; /* 192 MB cap (covers 16K x 1280) */
        if ((size_t)lda != ld && (size_t)n <= max_pack_elems / ld) {
            bool borrowed_cache = false;
            double *buf = acquire_leaf_scratch(ld * (size_t)n, &borrowed_cache);
            if (buf) {
                copy_panel_cols(buf, ld, A, (size_t)lda, m, n);
                const int info = getrf_panel_rec(leaves, m, n, buf, (int)ld, ipiv, true);
                copy_panel_cols(A, (size_t)lda, buf, ld, m, n);
                release_leaf_scratch(buf, borrowed_cache);
                return info;
            }
        }
    }
#endif
    return getrf_panel_rec(leaves, m, n, A, lda, ipiv, false);
}

int ozaki_sme_neon_laswp(int n, double *A, int lda, int k1, int k2, const int *ipiv) {
    if (n < 0 || k1 < 0 || k2 < k1 || !ozaki_cpu_sme_neon_available()) return -1;
    if (n == 0 || k1 == k2) return 0;
    size_t pivot_bytes, span;
    if (!pivots_valid(ipiv, k2, &pivot_bytes) || lda < k2) return -1;
    int rows = k2;
    for (int i = k1; i < k2; ++i) {
        if (ipiv[i] < 0 || ipiv[i] >= lda) return -1;
        if (ipiv[i] >= rows) rows = ipiv[i] + 1;
    }
    if (!matrix_span(A, rows, n, lda, &span) ||
        ranges_overlap(A, span, ipiv + k1, pivot_bytes - (size_t)k1 * sizeof(int))) return -1;
#if OZAKI_SME_HAVE_GCD_NEON
    return sme_neon_laswp_fast(n, A, lda, k1, k2, ipiv);
#else
    return ozaki_cpu_neon_laswp(n, A, lda, k1, k2, ipiv);
#endif
}

int ozaki_sme_neon_potrf_lower(int n, double *A, int lda) {
    if (n < 0 || !ozaki_cpu_sme_neon_available()) return -1;
    if (n == 0) return 0;
    size_t span;
    if (!matrix_span(A, n, n, lda, &span)) return -1;
    const solver_leaves *leaves = option_a_leaves();
    bool use_self_contained = true;
#ifdef OZAKI_PHASE56_ABLATIONS
    const char *env = getenv("OZAKI_BENCH_SME_PRIMITIVES");
    if (env && strcmp(env, "disable") == 0) use_self_contained = false;
#endif
    if (use_self_contained) return potrf_lower_rec(leaves, n, A, lda);
    return factor_chol_leaf(leaves, n, A, lda);
}

int ozaki_sme_neon_trsm_left_lower_unit(
    int m, int n, const double *L, int ldl, double *B, int ldb) {
    if (m < 0 || n < 0 || !ozaki_cpu_sme_neon_available()) return -1;
    if (m == 0 || n == 0) return 0;
    if (!matrices_disjoint(L, m, m, ldl, B, m, n, ldb)) return -1;

    const solver_leaves *leaves = option_a_leaves();
    bool use_self_contained = true;
#ifdef OZAKI_PHASE56_ABLATIONS
    const char *env = getenv("OZAKI_BENCH_SME_PRIMITIVES");
    if (env && strcmp(env, "disable") == 0) use_self_contained = false;
#endif
    if (use_self_contained) return trsm_left_lower_unit_blocked(leaves, m, n, L, ldl, B, ldb);
    return leaves->trsm_left_lower_unit(m, n, L, ldl, B, ldb);
}

#define DEFINE_LEFT_TRSM(name) \
int ozaki_sme_neon_##name(int m, int n, const double *T, int ldt, double *B, int ldb) { \
    if (m < 0 || n < 0 || !ozaki_cpu_sme_neon_available()) return -1; \
    if (m == 0 || n == 0) return 0; \
    if (!matrices_disjoint(T, m, m, ldt, B, m, n, ldb)) return -1; \
    return option_a_leaves()->name(m, n, T, ldt, B, ldb); \
}

DEFINE_LEFT_TRSM(trsm_left_upper)
DEFINE_LEFT_TRSM(trsm_left_lower_notrans)
DEFINE_LEFT_TRSM(trsm_left_lower_trans)

#undef DEFINE_LEFT_TRSM

int ozaki_sme_neon_trsm_right_lower_trans(
    int m, int n, const double *L, int ldl, double *B, int ldb) {
    if (m < 0 || n < 0 || !ozaki_cpu_sme_neon_available()) return -1;
    if (m == 0 || n == 0) return 0;
    if (!matrices_disjoint(L, n, n, ldl, B, m, n, ldb)) return -1;

    const solver_leaves *leaves = option_a_leaves();
    bool use_self_contained = true;
#ifdef OZAKI_PHASE56_ABLATIONS
    const char *env = getenv("OZAKI_BENCH_SME_PRIMITIVES");
    if (env && strcmp(env, "disable") == 0) use_self_contained = false;
#endif
    if (use_self_contained) return trsm_right_rec(leaves, m, n, L, ldl, B, ldb);
    return leaves->trsm_right_lower_trans(m, n, L, ldl, B, ldb);
}

int ozaki_sme_neon_syrk_lower_ex(
    int n, int k, double alpha, const double *A, int lda,
    double beta, double *C, int ldc, ozaki_sme_exec_mode_t exec_mode) {
    if (n < 0 || k < 0 || !ozaki_cpu_sme_neon_available()) return -1;
    if (n == 0) return 0;
    size_t span;
    if (!matrix_span(C, n, n, ldc, &span)) return -1;
    if (alpha == 0.0 || k == 0) {
        return ozaki_cpu_neon_syrk_lower(n, k, alpha, A, lda, beta, C, ldc);
    }
    if (!matrices_disjoint(A, n, k, lda, C, n, n, ldc)) return -1;
    const solver_leaves *leaves = option_a_leaves();
    bool use_self_contained = true;
#ifdef OZAKI_PHASE56_ABLATIONS
    const char *env = getenv("OZAKI_BENCH_SME_PRIMITIVES");
    if (env && strcmp(env, "disable") == 0) use_self_contained = false;
#endif
    if (use_self_contained) return syrk_lower_rec(leaves, n, k, alpha, A, lda, beta, C, ldc, exec_mode);
    return leaves->syrk_lower(n, k, alpha, A, lda, beta, C, ldc);
}

int ozaki_sme_neon_syrk_lower(
    int n, int k, double alpha, const double *A, int lda,
    double beta, double *C, int ldc) {
    return ozaki_sme_neon_syrk_lower_ex(n, k, alpha, A, lda, beta, C, ldc,
                                        OZAKI_SME_EXEC_DEFAULT);
}

/* ============================================================================
 * Guarded Blocked/Recursive 18-Core SME+NEON Lower-Triangular Inversion (DTRTRI)
 *
 * Computes W = L^{-1} out-of-place (ColMajor) with exact 1/3*n^3 FLOPs via:
 *   1. Parallel 64x64 diagonal block inversion (dtrti2) + strict-upper zeroing.
 *   2. Recursive off-diagonal merge: W21 = -W22 * L21 * W11 via in-place
 *      recursive TRMM (SME+NEON DGEMM on M5 Pro, Option A DGEMM fallback on M2).
 *   3. Exact scale-invariant infinity-norm guard: ||L||_inf * ||W||_inf <= limit.
 * ============================================================================ */

static int trtri_dgemm(
    const solver_leaves *leaves, int m, int n, int k,
    const double *A, int lda, const double *B, int ldb,
    double *C, int ldc) {
    if (m >= 16 && n >= 16 && k >= 16 && ozaki_cpu_sme_neon_available() &&
        ozaki_cpu_sme_neon_dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                                 m, n, k, 1.0, A, lda, B, ldb, 1.0, C, ldc) == 0) {
        return 0;
    }
    return leaves->dgemm(OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
                         m, n, k, 1.0, A, lda, B, ldb, 1.0, C, ldc);
}

static int dtrtri_lower_leaf(
    int n, int unit_diag, const double *L, int ldL, double *W, int ldW) {
    double buf[SME_TRTRI_LEAF][SME_TRTRI_LEAF];
    const size_t ldl_sz = (size_t)ldL;
    const size_t ldw_sz = (size_t)ldW;

    for (int j = 0; j < n; ++j) {
        if (j > 0) {
            memset(buf[j], 0, (size_t)j * sizeof(double));
        }
    }

    for (int j = n - 1; j >= 0; --j) {
        const double *lj = L + (size_t)j * ldl_sz;
        double *wj = buf[j];
        double inv_d = 1.0;
        if (!unit_diag) {
            const double d = lj[j];
            if (!(d > 0.0) || !isfinite(d)) {
                return 1;
            }
            inv_d = 1.0 / d;
            if (!isfinite(inv_d)) {
                return 1;
            }
        }
        wj[j] = inv_d;

        if (j + 1 < n) {
            const double neg_inv_d = -inv_d;
            for (int i = j + 1; i < n; ++i) {
                const double lij = lj[i];
                if (!isfinite(lij)) {
                    return 1;
                }
                wj[i] = neg_inv_d * lij;
            }
            /* wj[j+1:n] <- W[j+1:n, j+1:n] * wj[j+1:n] (in-place backward lower MV). */
            for (int k = n - 1; k >= j + 1; --k) {
                const double s = wj[k];
                const double *wk = buf[k];
                if (!unit_diag) {
                    wj[k] = wk[k] * s;
                }
                if (s == 0.0) continue;
                int i = k + 1;
#if OZAKI_SME_HAVE_GCD_NEON
                const float64x2_t vs = vdupq_n_f64(s);
                for (; i + 3 < n; i += 4) {
                    vst1q_f64(wj + i,     vfmaq_f64(vld1q_f64(wj + i),     vld1q_f64(wk + i),     vs));
                    vst1q_f64(wj + i + 2, vfmaq_f64(vld1q_f64(wj + i + 2), vld1q_f64(wk + i + 2), vs));
                }
                for (; i + 1 < n; i += 2) {
                    vst1q_f64(wj + i, vfmaq_f64(vld1q_f64(wj + i), vld1q_f64(wk + i), vs));
                }
#endif
                for (; i < n; ++i) {
                    wj[i] += wk[i] * s;
                }
            }
            for (int i = j + 1; i < n; ++i) {
                if (!isfinite(wj[i])) {
                    return 1;
                }
            }
        }
    }

    for (int j = 0; j < n; ++j) {
        memcpy(W + (size_t)j * ldw_sz, buf[j], (size_t)n * sizeof(double));
    }
    return 0;
}

static void trmm_right_lower_leaf_range(
    size_t m_sz, int k, int unit_diag, size_t t0, size_t t1,
    const double *tp, double *X, size_t ldx_sz) {
    const size_t r_tile = 64u;
    const size_t k_sz = (size_t)k;
    double tmp[SME_TRTRI_LEAF][64];
    for (size_t t = t0; t < t1; ++t) {
        const size_t r0 = t * r_tile;
        const size_t len = (r0 + r_tile <= m_sz) ? r_tile : (m_sz - r0);
        for (size_t j = 0; j < k_sz; ++j) {
            memcpy(tmp[j], X + j * ldx_sz + r0, len * sizeof(double));
        }
        for (int j = 0; j < k; ++j) {
            const double *tcol = tp + (size_t)j * k_sz;
            double *tj = tmp[j];
            if (!unit_diag) {
                const double dj = tcol[j];
                size_t r = 0;
#if OZAKI_SME_HAVE_GCD_NEON
                const float64x2_t vdj = vdupq_n_f64(dj);
                for (; r + 3u < len; r += 4u) {
                    vst1q_f64(tj + r,      vmulq_f64(vld1q_f64(tj + r),      vdj));
                    vst1q_f64(tj + r + 2u, vmulq_f64(vld1q_f64(tj + r + 2u), vdj));
                }
                for (; r + 1u < len; r += 2u) {
                    vst1q_f64(tj + r, vmulq_f64(vld1q_f64(tj + r), vdj));
                }
#endif
                for (; r < len; ++r) tj[r] *= dj;
            }
            int p = j + 1;
            for (; p + 3 < k; p += 4) {
                const double s0 = tcol[p + 0];
                const double s1 = tcol[p + 1];
                const double s2 = tcol[p + 2];
                const double s3 = tcol[p + 3];
                const double *tp0 = tmp[p + 0];
                const double *tp1 = tmp[p + 1];
                const double *tp2 = tmp[p + 2];
                const double *tp3 = tmp[p + 3];
                size_t r = 0;
#if OZAKI_SME_HAVE_GCD_NEON
                const float64x2_t vs0 = vdupq_n_f64(s0);
                const float64x2_t vs1 = vdupq_n_f64(s1);
                const float64x2_t vs2 = vdupq_n_f64(s2);
                const float64x2_t vs3 = vdupq_n_f64(s3);
                for (; r + 3u < len; r += 4u) {
                    float64x2_t a0 = vld1q_f64(tj + r);
                    float64x2_t a1 = vld1q_f64(tj + r + 2u);
                    a0 = vfmaq_f64(a0, vld1q_f64(tp0 + r),      vs0);
                    a1 = vfmaq_f64(a1, vld1q_f64(tp0 + r + 2u), vs0);
                    a0 = vfmaq_f64(a0, vld1q_f64(tp1 + r),      vs1);
                    a1 = vfmaq_f64(a1, vld1q_f64(tp1 + r + 2u), vs1);
                    a0 = vfmaq_f64(a0, vld1q_f64(tp2 + r),      vs2);
                    a1 = vfmaq_f64(a1, vld1q_f64(tp2 + r + 2u), vs2);
                    a0 = vfmaq_f64(a0, vld1q_f64(tp3 + r),      vs3);
                    a1 = vfmaq_f64(a1, vld1q_f64(tp3 + r + 2u), vs3);
                    vst1q_f64(tj + r,      a0);
                    vst1q_f64(tj + r + 2u, a1);
                }
                for (; r + 1u < len; r += 2u) {
                    float64x2_t a0 = vld1q_f64(tj + r);
                    a0 = vfmaq_f64(a0, vld1q_f64(tp0 + r), vs0);
                    a0 = vfmaq_f64(a0, vld1q_f64(tp1 + r), vs1);
                    a0 = vfmaq_f64(a0, vld1q_f64(tp2 + r), vs2);
                    a0 = vfmaq_f64(a0, vld1q_f64(tp3 + r), vs3);
                    vst1q_f64(tj + r, a0);
                }
#endif
                for (; r < len; ++r) {
                    tj[r] += s0 * tp0[r] + s1 * tp1[r] + s2 * tp2[r] + s3 * tp3[r];
                }
            }
            for (; p < k; ++p) {
                const double s = tcol[p];
                if (s == 0.0) continue;
                const double *tpp = tmp[p];
                size_t r = 0;
#if OZAKI_SME_HAVE_GCD_NEON
                const float64x2_t vs = vdupq_n_f64(s);
                for (; r + 3u < len; r += 4u) {
                    vst1q_f64(tj + r,      vfmaq_f64(vld1q_f64(tj + r),      vld1q_f64(tpp + r),      vs));
                    vst1q_f64(tj + r + 2u, vfmaq_f64(vld1q_f64(tj + r + 2u), vld1q_f64(tpp + r + 2u), vs));
                }
                for (; r + 1u < len; r += 2u) {
                    vst1q_f64(tj + r, vfmaq_f64(vld1q_f64(tj + r), vld1q_f64(tpp + r), vs));
                }
#endif
                for (; r < len; ++r) tj[r] += s * tpp[r];
            }
        }
        for (size_t j = 0; j < k_sz; ++j) {
            memcpy(X + j * ldx_sz + r0, tmp[j], len * sizeof(double));
        }
    }
}

#if OZAKI_SME_HAVE_GCD_NEON
typedef struct {
    size_t m_sz;
    int k;
    int unit_diag;
    size_t ntiles;
    const double *tp;
    double *X;
    size_t ldx_sz;
} trmm_right_team_ctx_t;

static void trmm_right_team_worker(int tid, int nthreads, void *opaque) {
    const trmm_right_team_ctx_t *ctx = (const trmm_right_team_ctx_t *)opaque;
    const size_t t0 = (ctx->ntiles * (size_t)tid) / (size_t)nthreads;
    const size_t t1 = (ctx->ntiles * (size_t)(tid + 1)) / (size_t)nthreads;
    if (t0 < t1) {
        trmm_right_lower_leaf_range(ctx->m_sz, ctx->k, ctx->unit_diag, t0, t1,
                                    ctx->tp, ctx->X, ctx->ldx_sz);
    }
}
#endif

static void trmm_right_lower_leaf(
    int m, int k, int unit_diag, const double *T, int ldT, double *X, int ldX) {
    double tp[SME_TRTRI_LEAF * SME_TRTRI_LEAF];
    for (int j = 0; j < k; ++j) {
        const double *tj = T + (size_t)j * (size_t)ldT;
        double *dst = tp + (size_t)j * (size_t)k;
        dst[j] = unit_diag ? 1.0 : tj[j];
        for (int i = j + 1; i < k; ++i) {
            dst[i] = tj[i];
        }
    }
    const size_t m_sz = (size_t)m;
    const size_t ldx_sz = (size_t)ldX;
    const size_t r_tile = 64u;
    const size_t ntiles = (m_sz + r_tile - 1u) / r_tile;
#if OZAKI_SME_HAVE_GCD_NEON
    if (ntiles >= 4u && m >= 256) {
        trmm_right_team_ctx_t ctx = {m_sz, k, unit_diag, ntiles, tp, X, ldx_sz};
        if (ozaki_cpu_sme_neon_available() &&
            ozaki_sme_run_team(SME_ALL_TEAM_MAX, trmm_right_team_worker, &ctx) == 0) {
            return;
        }
        const double *tp_ptr = tp;
        const size_t chunk = 2u;
        const size_t nchunks = (ntiles + chunk - 1u) / chunk;
        ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
            const size_t t0 = ch * chunk;
            const size_t t1 = (t0 + chunk < ntiles) ? (t0 + chunk) : ntiles;
            trmm_right_lower_leaf_range(m_sz, k, unit_diag, t0, t1, tp_ptr, X, ldx_sz);
        });
        return;
    }
#endif
    trmm_right_lower_leaf_range(m_sz, k, unit_diag, 0u, ntiles, tp, X, ldx_sz);
}

static void trmm_left_lower_leaf_range(
    int m, int unit_diag, size_t c0, size_t c1,
    const double *tp, double *X, size_t ldx_sz) {
    const size_t m_sz = (size_t)m;
    double tmp[4][SME_TRTRI_LEAF];
    size_t c = c0;
    for (; c + 3u < c1; c += 4u) {
        double *x0 = X + (c + 0u) * ldx_sz;
        double *x1 = X + (c + 1u) * ldx_sz;
        double *x2 = X + (c + 2u) * ldx_sz;
        double *x3 = X + (c + 3u) * ldx_sz;
        memcpy(tmp[0], x0, m_sz * sizeof(double));
        memcpy(tmp[1], x1, m_sz * sizeof(double));
        memcpy(tmp[2], x2, m_sz * sizeof(double));
        memcpy(tmp[3], x3, m_sz * sizeof(double));
        for (int p = m - 1; p >= 0; --p) {
            const double *tcol = tp + (size_t)p * m_sz;
            const double s0 = tmp[0][p];
            const double s1 = tmp[1][p];
            const double s2 = tmp[2][p];
            const double s3 = tmp[3][p];
            if (!unit_diag) {
                const double dp = tcol[p];
                tmp[0][p] = dp * s0;
                tmp[1][p] = dp * s1;
                tmp[2][p] = dp * s2;
                tmp[3][p] = dp * s3;
            }
            int i = p + 1;
#if OZAKI_SME_HAVE_GCD_NEON
            const float64x2_t v0 = vdupq_n_f64(s0);
            const float64x2_t v1 = vdupq_n_f64(s1);
            const float64x2_t v2 = vdupq_n_f64(s2);
            const float64x2_t v3 = vdupq_n_f64(s3);
            for (; i + 3 < m; i += 4) {
                const float64x2_t t0v = vld1q_f64(tcol + i);
                const float64x2_t t1v = vld1q_f64(tcol + i + 2);
                vst1q_f64(tmp[0] + i,     vfmaq_f64(vld1q_f64(tmp[0] + i),     t0v, v0));
                vst1q_f64(tmp[0] + i + 2, vfmaq_f64(vld1q_f64(tmp[0] + i + 2), t1v, v0));
                vst1q_f64(tmp[1] + i,     vfmaq_f64(vld1q_f64(tmp[1] + i),     t0v, v1));
                vst1q_f64(tmp[1] + i + 2, vfmaq_f64(vld1q_f64(tmp[1] + i + 2), t1v, v1));
                vst1q_f64(tmp[2] + i,     vfmaq_f64(vld1q_f64(tmp[2] + i),     t0v, v2));
                vst1q_f64(tmp[2] + i + 2, vfmaq_f64(vld1q_f64(tmp[2] + i + 2), t1v, v2));
                vst1q_f64(tmp[3] + i,     vfmaq_f64(vld1q_f64(tmp[3] + i),     t0v, v3));
                vst1q_f64(tmp[3] + i + 2, vfmaq_f64(vld1q_f64(tmp[3] + i + 2), t1v, v3));
            }
            for (; i + 1 < m; i += 2) {
                const float64x2_t tv = vld1q_f64(tcol + i);
                vst1q_f64(tmp[0] + i, vfmaq_f64(vld1q_f64(tmp[0] + i), tv, v0));
                vst1q_f64(tmp[1] + i, vfmaq_f64(vld1q_f64(tmp[1] + i), tv, v1));
                vst1q_f64(tmp[2] + i, vfmaq_f64(vld1q_f64(tmp[2] + i), tv, v2));
                vst1q_f64(tmp[3] + i, vfmaq_f64(vld1q_f64(tmp[3] + i), tv, v3));
            }
#endif
            for (; i < m; ++i) {
                const double tv = tcol[i];
                tmp[0][i] += tv * s0;
                tmp[1][i] += tv * s1;
                tmp[2][i] += tv * s2;
                tmp[3][i] += tv * s3;
            }
        }
        memcpy(x0, tmp[0], m_sz * sizeof(double));
        memcpy(x1, tmp[1], m_sz * sizeof(double));
        memcpy(x2, tmp[2], m_sz * sizeof(double));
        memcpy(x3, tmp[3], m_sz * sizeof(double));
    }
    for (; c < c1; ++c) {
        double *xc = X + c * ldx_sz;
        memcpy(tmp[0], xc, m_sz * sizeof(double));
        for (int p = m - 1; p >= 0; --p) {
            const double *tcol = tp + (size_t)p * m_sz;
            const double s0 = tmp[0][p];
            if (!unit_diag) tmp[0][p] = tcol[p] * s0;
            int i = p + 1;
#if OZAKI_SME_HAVE_GCD_NEON
            const float64x2_t v0 = vdupq_n_f64(s0);
            for (; i + 1 < m; i += 2) {
                vst1q_f64(tmp[0] + i, vfmaq_f64(vld1q_f64(tmp[0] + i), vld1q_f64(tcol + i), v0));
            }
#endif
            for (; i < m; ++i) tmp[0][i] += tcol[i] * s0;
        }
        memcpy(xc, tmp[0], m_sz * sizeof(double));
    }
}

#if OZAKI_SME_HAVE_GCD_NEON
typedef struct {
    int m;
    int unit_diag;
    size_t k_sz;
    const double *tp;
    double *X;
    size_t ldx_sz;
} trmm_left_team_ctx_t;

static void trmm_left_team_worker(int tid, int nthreads, void *opaque) {
    const trmm_left_team_ctx_t *ctx = (const trmm_left_team_ctx_t *)opaque;
    const size_t c0 = (ctx->k_sz * (size_t)tid) / (size_t)nthreads;
    const size_t c1 = (ctx->k_sz * (size_t)(tid + 1)) / (size_t)nthreads;
    if (c0 < c1) {
        trmm_left_lower_leaf_range(ctx->m, ctx->unit_diag, c0, c1, ctx->tp, ctx->X, ctx->ldx_sz);
    }
}
#endif

static void trmm_left_lower_leaf(
    int m, int k, int unit_diag, const double *T, int ldT, double *X, int ldX) {
    double tp[SME_TRTRI_LEAF * SME_TRTRI_LEAF];
    for (int p = 0; p < m; ++p) {
        const double *tcol = T + (size_t)p * (size_t)ldT;
        double *dst = tp + (size_t)p * (size_t)m;
        dst[p] = unit_diag ? 1.0 : tcol[p];
        for (int i = p + 1; i < m; ++i) {
            dst[i] = tcol[i];
        }
    }
    const size_t k_sz = (size_t)k;
    const size_t ldx_sz = (size_t)ldX;
#if OZAKI_SME_HAVE_GCD_NEON
    if (k >= 128) {
        trmm_left_team_ctx_t ctx = {m, unit_diag, k_sz, tp, X, ldx_sz};
        if (ozaki_cpu_sme_neon_available() &&
            ozaki_sme_run_team(SME_ALL_TEAM_MAX, trmm_left_team_worker, &ctx) == 0) {
            return;
        }
        const double *tp_ptr = tp;
        const size_t chunk = 32u;
        const size_t nchunks = (k_sz + chunk - 1u) / chunk;
        ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
            const size_t c0 = ch * chunk;
            const size_t c1 = (c0 + chunk < k_sz) ? (c0 + chunk) : k_sz;
            trmm_left_lower_leaf_range(m, unit_diag, c0, c1, tp_ptr, X, ldx_sz);
        });
        return;
    }
#endif
    trmm_left_lower_leaf_range(m, unit_diag, 0u, k_sz, tp, X, ldx_sz);
}

/* X <- X * T (m x k, T is k x k lower triangular, in-place). */
static int trmm_right_lower_rec(
    const solver_leaves *leaves, int m, int k, int unit_diag,
    const double *T, int ldT, double *X, int ldX) {
    if (k <= SME_TRTRI_LEAF) {
        trmm_right_lower_leaf(m, k, unit_diag, T, ldT, X, ldX);
        return 0;
    }
    const int k1 = split_half_aligned(k, SME_TRTRI_LEAF);
    const int k2 = k - k1;
    int rc = trmm_right_lower_rec(leaves, m, k1, unit_diag, T, ldT, X, ldX);
    if (rc != 0) return rc;
    double *X2 = X + (size_t)k1 * (size_t)ldX;
    rc = trtri_dgemm(leaves, m, k1, k2, X2, ldX, T + (size_t)k1, ldT, X, ldX);
    if (rc != 0) return rc;
    return trmm_right_lower_rec(leaves, m, k2, unit_diag,
                                T + (size_t)k1 * (size_t)ldT + (size_t)k1, ldT, X2, ldX);
}

/* X <- T * X (m x k, T is m x m lower triangular, in-place). */
static int trmm_left_lower_rec(
    const solver_leaves *leaves, int m, int k, int unit_diag,
    const double *T, int ldT, double *X, int ldX) {
    if (m <= SME_TRTRI_LEAF) {
        trmm_left_lower_leaf(m, k, unit_diag, T, ldT, X, ldX);
        return 0;
    }
    const int m1 = split_half_aligned(m, SME_TRTRI_LEAF);
    const int m2 = m - m1;
    double *X2 = X + (size_t)m1;
    int rc = trmm_left_lower_rec(leaves, m2, k, unit_diag,
                                 T + (size_t)m1 * (size_t)ldT + (size_t)m1, ldT, X2, ldX);
    if (rc != 0) return rc;
    rc = trtri_dgemm(leaves, m2, k, m1, T + (size_t)m1, ldT, X, ldX, X2, ldX);
    if (rc != 0) return rc;
    return trmm_left_lower_rec(leaves, m1, k, unit_diag, T, ldT, X, ldX);
}

static void negate_copy_rect_cols(
    int m, int c0, int c1, const double *src, size_t lds, double *dst, size_t ldd, int *bad_out) {
    int bad = 0;
    for (int c = c0; c < c1; ++c) {
        const double *sc = src + (size_t)c * lds;
        double *dc = dst + (size_t)c * ldd;
        int i = 0;
#if OZAKI_SME_HAVE_GCD_NEON
        const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
        uint64x2_t nf = vdupq_n_u64(0ULL);
        for (; i + 3 < m; i += 4) {
            const float64x2_t v0 = vld1q_f64(sc + i);
            const float64x2_t v1 = vld1q_f64(sc + i + 2);
            nf = vorrq_u64(nf, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(v0), exp_mask), exp_mask));
            nf = vorrq_u64(nf, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(v1), exp_mask), exp_mask));
            vst1q_f64(dc + i,     vnegq_f64(v0));
            vst1q_f64(dc + i + 2, vnegq_f64(v1));
        }
        for (; i + 1 < m; i += 2) {
            const float64x2_t v0 = vld1q_f64(sc + i);
            nf = vorrq_u64(nf, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(v0), exp_mask), exp_mask));
            vst1q_f64(dc + i, vnegq_f64(v0));
        }
        if ((vgetq_lane_u64(nf, 0) | vgetq_lane_u64(nf, 1)) != 0ULL) {
            bad = 1;
        }
#endif
        for (; i < m; ++i) {
            const double v = sc[i];
            if (!isfinite(v)) bad = 1;
            dc[i] = -v;
        }
    }
    if (bad) *bad_out = 1;
}

#if OZAKI_SME_HAVE_GCD_NEON
typedef struct {
    int m;
    int n;
    const double *src;
    size_t lds;
    double *dst;
    size_t ldd;
    atomic_int bad;
} neg_copy_ctx_t;

static void neg_copy_worker(int tid, int nthreads, void *opaque) {
    neg_copy_ctx_t *ctx = (neg_copy_ctx_t *)opaque;
    const int c0 = (ctx->n * tid) / nthreads;
    const int c1 = (ctx->n * (tid + 1)) / nthreads;
    if (c0 < c1) {
        int local_bad = 0;
        negate_copy_rect_cols(ctx->m, c0, c1, ctx->src, ctx->lds, ctx->dst, ctx->ldd, &local_bad);
        if (local_bad) atomic_store_explicit(&ctx->bad, 1, memory_order_relaxed);
    }
}
#endif

static int negate_copy_rect(int m, int n, const double *src, int lds, double *dst, int ldd) {
    const size_t lds_sz = (size_t)lds;
    const size_t ldd_sz = (size_t)ldd;
#if OZAKI_SME_HAVE_GCD_NEON
    if ((uint64_t)m * (uint64_t)n >= 16384ULL && n >= 16) {
        neg_copy_ctx_t ctx;
        ctx.m = m;
        ctx.n = n;
        ctx.src = src;
        ctx.lds = lds_sz;
        ctx.dst = dst;
        ctx.ldd = ldd_sz;
        atomic_init(&ctx.bad, 0);
        if (ozaki_cpu_sme_neon_available() &&
            ozaki_sme_run_team(SME_ALL_TEAM_MAX, neg_copy_worker, &ctx) == 0) {
            return atomic_load_explicit(&ctx.bad, memory_order_relaxed);
        }
        neg_copy_ctx_t *ctx_ptr = &ctx;
        const size_t chunk = 16u;
        const size_t nchunks = ((size_t)n + chunk - 1u) / chunk;
        ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
            const int c0 = (int)(ch * chunk);
            const int c1 = min_int(c0 + (int)chunk, n);
            int local_bad = 0;
            negate_copy_rect_cols(m, c0, c1, src, lds_sz, dst, ldd_sz, &local_bad);
            if (local_bad) atomic_store_explicit(&ctx_ptr->bad, 1, memory_order_relaxed);
        });
        return atomic_load_explicit(&ctx.bad, memory_order_relaxed);
    }
#endif
    int bad = 0;
    negate_copy_rect_cols(m, 0, n, src, lds_sz, dst, ldd_sz, &bad);
    return bad;
}

static int dtrtri_lower_diag_blk(
    int sz, int unit_diag, const double *Ld, int ldL, double *Wd, int ldW) {
    if (sz <= SME_TRTRI_LEAF) {
        return dtrtri_lower_leaf(sz, unit_diag, Ld, ldL, Wd, ldW);
    }
    const int sz1 = SME_TRTRI_LEAF;
    const int sz2 = sz - sz1;
    const size_t ldl_sz = (size_t)ldL;
    const size_t ldw_sz = (size_t)ldW;

    if (dtrtri_lower_leaf(sz1, unit_diag, Ld, ldL, Wd, ldW) != 0) {
        return 1;
    }
    /* Zero strict upper block W12 (rows [0, sz1), cols [sz1, sz)). */
    const size_t zero_bytes = (size_t)sz1 * sizeof(double);
    for (int j = 0; j < sz2; ++j) {
        memset(Wd + (size_t)(sz1 + j) * ldw_sz, 0, zero_bytes);
    }
    const double *Ld22 = Ld + (size_t)sz1 * ldl_sz + (size_t)sz1;
    double *Wd22 = Wd + (size_t)sz1 * ldw_sz + (size_t)sz1;
    if (dtrtri_lower_leaf(sz2, unit_diag, Ld22, ldL, Wd22, ldW) != 0) {
        return 1;
    }
    double *W21 = Wd + (size_t)sz1;
    int bad = 0;
    negate_copy_rect_cols(sz2, 0, sz1, Ld + (size_t)sz1, ldl_sz, W21, ldw_sz, &bad);
    if (bad) return 1;

    /* Serial L1D-hot W21 <- W21 * W11, then W21 <- W22 * W21 (zero nested team dispatch). */
    double tp[SME_TRTRI_LEAF * SME_TRTRI_LEAF];
    for (int j = 0; j < sz1; ++j) {
        const double *wj = Wd + (size_t)j * ldw_sz;
        double *dst = tp + (size_t)j * (size_t)sz1;
        dst[j] = unit_diag ? 1.0 : wj[j];
        for (int i = j + 1; i < sz1; ++i) {
            dst[i] = wj[i];
        }
    }
    trmm_right_lower_leaf_range((size_t)sz2, sz1, unit_diag, 0u, 1u, tp, W21, ldw_sz);

    for (int p = 0; p < sz2; ++p) {
        const double *wp = Wd22 + (size_t)p * ldw_sz;
        double *dst = tp + (size_t)p * (size_t)sz2;
        dst[p] = unit_diag ? 1.0 : wp[p];
        for (int i = p + 1; i < sz2; ++i) {
            dst[i] = wp[i];
        }
    }
    trmm_left_lower_leaf_range(sz2, unit_diag, 0u, (size_t)sz1, tp, W21, ldw_sz);
    return 0;
}

#if OZAKI_SME_HAVE_GCD_NEON
typedef struct {
    int n;
    int unit_diag;
    int diag_blk;
    const double *L;
    int ldL;
    double *W;
    int ldW;
    size_t ndiags;
    atomic_int fail;
} trtri_diag_team_ctx_t;

static void trtri_diag_block(
    int n, int unit_diag, int diag_blk, const double *L, int ldL, double *W, int ldW,
    size_t d, atomic_int *fail_flag) {
    if (atomic_load_explicit(fail_flag, memory_order_relaxed) != 0) return;
    const int off = (int)(d * (size_t)diag_blk);
    const int sz = min_int(diag_blk, n - off);
    const size_t ldl_sz = (size_t)ldL;
    const size_t ldw_sz = (size_t)ldW;
    /* Zero strict upper rows [0, off) in columns [off, off + sz). */
    if (off > 0) {
        const size_t zero_bytes = (size_t)off * sizeof(double);
        for (int j = 0; j < sz; ++j) {
            memset(W + (size_t)(off + j) * ldw_sz, 0, zero_bytes);
        }
    }
    const double *Ld = L + (size_t)off * ldl_sz + (size_t)off;
    double *Wd = W + (size_t)off * ldw_sz + (size_t)off;
    if (dtrtri_lower_diag_blk(sz, unit_diag, Ld, ldL, Wd, ldW) != 0) {
        atomic_store_explicit(fail_flag, 1, memory_order_relaxed);
    }
}

static void trtri_diag_team_worker(int tid, int nthreads, void *opaque) {
    trtri_diag_team_ctx_t *ctx = (trtri_diag_team_ctx_t *)opaque;
    for (size_t d = (size_t)tid; d < ctx->ndiags; d += (size_t)nthreads) {
        trtri_diag_block(ctx->n, ctx->unit_diag, ctx->diag_blk, ctx->L, ctx->ldL,
                         ctx->W, ctx->ldW, d, &ctx->fail);
    }
}
#endif

static int dtrtri_merge_rec(
    const solver_leaves *leaves, int n, int unit_diag, int diag_blk,
    const double *L, int ldL, double *W, int ldW) {
    if (n <= diag_blk) return 0;
    const int n1 = split_half_aligned(n, diag_blk);
    const int n2 = n - n1;
    int rc = dtrtri_merge_rec(leaves, n1, unit_diag, diag_blk, L, ldL, W, ldW);
    if (rc != 0) return rc;
    rc = dtrtri_merge_rec(leaves, n2, unit_diag, diag_blk,
                          L + (size_t)n1 * (size_t)ldL + (size_t)n1, ldL,
                          W + (size_t)n1 * (size_t)ldW + (size_t)n1, ldW);
    if (rc != 0) return rc;

    double *W21 = W + (size_t)n1;
    if (negate_copy_rect(n2, n1, L + (size_t)n1, ldL, W21, ldW) != 0) {
        return 1;
    }
    rc = trmm_right_lower_rec(leaves, n2, n1, unit_diag, W, ldW, W21, ldW);
    if (rc != 0) return rc;
    return trmm_left_lower_rec(leaves, n2, n1, unit_diag,
                               W + (size_t)n1 * (size_t)ldW + (size_t)n1, ldW, W21, ldW);
}

/* Compute exact lower-triangular infinity norm over rows [r0, r1) (r1 - r0 <= 64).
 * Each row sums columns j = 0 .. i in exact ascending order (bit-identical to serial). */
static int lower_inf_norm_rows_checked(
    int r0, int r1, int unit_diag, const double *M, size_t ldm_sz, double *out_max) {
    const int nr = r1 - r0;
    double rsum[64];
    for (int k = 0; k < nr; ++k) {
        rsum[k] = unit_diag ? 1.0 : 0.0;
    }
    int bad = 0;
#if OZAKI_SME_HAVE_GCD_NEON
    const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    uint64x2_t nf = vdupq_n_u64(0ULL);
#endif
    for (int j = 0; j < r1; ++j) {
        const double *col = M + (size_t)j * ldm_sz;
        int i = (j < r0) ? r0 : (unit_diag ? (j + 1) : j);
        int off = i - r0;
#if OZAKI_SME_HAVE_GCD_NEON
        for (; i + 3 < r1; i += 4, off += 4) {
            const float64x2_t v0 = vld1q_f64(col + i);
            const float64x2_t v1 = vld1q_f64(col + i + 2);
            nf = vorrq_u64(nf, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(v0), exp_mask), exp_mask));
            nf = vorrq_u64(nf, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(v1), exp_mask), exp_mask));
            vst1q_f64(rsum + off,     vaddq_f64(vld1q_f64(rsum + off),     vabsq_f64(v0)));
            vst1q_f64(rsum + off + 2, vaddq_f64(vld1q_f64(rsum + off + 2), vabsq_f64(v1)));
        }
        for (; i + 1 < r1; i += 2, off += 2) {
            const float64x2_t v0 = vld1q_f64(col + i);
            nf = vorrq_u64(nf, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(v0), exp_mask), exp_mask));
            vst1q_f64(rsum + off, vaddq_f64(vld1q_f64(rsum + off), vabsq_f64(v0)));
        }
#endif
        for (; i < r1; ++i, ++off) {
            const double v = col[i];
            if (!isfinite(v)) bad = 1;
            rsum[off] += fabs(v);
        }
    }
#if OZAKI_SME_HAVE_GCD_NEON
    if ((vgetq_lane_u64(nf, 0) | vgetq_lane_u64(nf, 1)) != 0ULL) {
        bad = 1;
    }
#endif
    double best = 0.0;
    if (!bad) {
        for (int k = 0; k < nr; ++k) {
            const double s = rsum[k];
            if (!isfinite(s)) {
                bad = 1;
                break;
            }
            if (s > best) best = s;
        }
    }
    if (bad) {
        *out_max = INFINITY;
        return 1;
    }
    *out_max = best;
    return 0;
}

#if OZAKI_SME_HAVE_GCD_NEON
typedef struct {
    int n;
    int unit_diag;
    int ntiles;
    const double *M;
    size_t ldm_sz;
    double *tile_max;
    atomic_int cursor;
    atomic_int bad;
} lower_norm_team_ctx_t;

static void lower_norm_team_worker(int tid, int nthreads, void *opaque) {
    (void)tid;
    (void)nthreads;
    lower_norm_team_ctx_t *ctx = (lower_norm_team_ctx_t *)opaque;
    for (;;) {
        const int idx = atomic_fetch_add_explicit(&ctx->cursor, 1, memory_order_relaxed);
        if (idx >= ctx->ntiles) break;
        /* LPT order: heaviest bottom tiles first for balanced heterogeneous P+E finish. */
        const int t = ctx->ntiles - 1 - idx;
        const int r0 = t * 64;
        const int r1 = min_int(r0 + 64, ctx->n);
        double tmax = 0.0;
        if (lower_inf_norm_rows_checked(r0, r1, ctx->unit_diag, ctx->M, ctx->ldm_sz, &tmax) != 0) {
            atomic_store_explicit(&ctx->bad, 1, memory_order_relaxed);
        }
        ctx->tile_max[t] = tmax;
    }
}
#endif

/* Compute exact lower-triangular infinity norm: max_i sum_{j<=i} |M[i,j]|
 * (using 1.0 on diagonal when unit_diag!=0 without reading M[i,i], and never
 * reading strict upper triangle i < j). Returns 0 if every active entry and
 * every row sum is finite, 1 otherwise. */
static int lower_inf_norm_checked(
    int n, int unit_diag, const double *M, int ldM, double *out_norm) {
    if (n == 0) {
        *out_norm = 0.0;
        return 0;
    }
    const size_t ldm_sz = (size_t)ldM;
    const int ntiles = (n + 63) / 64;
#if OZAKI_SME_HAVE_GCD_NEON
    if (n >= 256 && ntiles >= 4) {
        double stack_tmax[64];
        double *tile_max = (ntiles <= 64)
            ? stack_tmax : (double *)malloc((size_t)ntiles * sizeof(double));
        if (tile_max) {
            lower_norm_team_ctx_t ctx;
            ctx.n = n;
            ctx.unit_diag = unit_diag;
            ctx.ntiles = ntiles;
            ctx.M = M;
            ctx.ldm_sz = ldm_sz;
            ctx.tile_max = tile_max;
            atomic_init(&ctx.cursor, 0);
            atomic_init(&ctx.bad, 0);
            bool ran_par = false;
            if (ozaki_cpu_sme_neon_available() &&
                ozaki_sme_run_team(SME_ALL_TEAM_MAX, lower_norm_team_worker, &ctx) == 0) {
                ran_par = true;
            } else {
                lower_norm_team_ctx_t *ctx_ptr = &ctx;
                ozaki_cpu_dispatch_apply((size_t)ntiles, ^(size_t idx) {
                    const int t = ntiles - 1 - (int)idx;
                    const int r0 = t * 64;
                    const int r1 = min_int(r0 + 64, n);
                    double tmax = 0.0;
                    if (lower_inf_norm_rows_checked(r0, r1, unit_diag, M, ldm_sz, &tmax) != 0) {
                        atomic_store_explicit(&ctx_ptr->bad, 1, memory_order_relaxed);
                    }
                    tile_max[t] = tmax;
                });
                ran_par = true;
            }
            if (ran_par) {
                const int bad = atomic_load_explicit(&ctx.bad, memory_order_relaxed);
                double best = 0.0;
                if (!bad) {
                    for (int t = 0; t < ntiles; ++t) {
                        if (tile_max[t] > best) best = tile_max[t];
                    }
                }
                if (tile_max != stack_tmax) free(tile_max);
                if (bad) {
                    *out_norm = INFINITY;
                    return 1;
                }
                *out_norm = best;
                return 0;
            }
            if (tile_max != stack_tmax) free(tile_max);
        }
    }
#endif
    double best = 0.0;
    for (int t = 0; t < ntiles; ++t) {
        const int r0 = t * 64;
        const int r1 = min_int(r0 + 64, n);
        double tmax = 0.0;
        if (lower_inf_norm_rows_checked(r0, r1, unit_diag, M, ldm_sz, &tmax) != 0) {
            *out_norm = INFINITY;
            return 1;
        }
        if (tmax > best) best = tmax;
    }
    *out_norm = best;
    return 0;
}

static int dtrtri_lower_impl(
    int n, int unit_diag, const double *L, int ldL, double *W, int ldW,
    double *out_norm_w) {
    if (n < 0) return -1;
    if (n == 0) {
        if (out_norm_w) *out_norm_w = 0.0;
        return 0;
    }
    if (!matrices_disjoint(L, n, n, ldL, W, n, n, ldW)) return -1;

    const solver_leaves *leaves = option_a_leaves();

    if (n <= SME_TRTRI_LEAF) {
        const int lrc = dtrtri_lower_leaf(n, unit_diag, L, ldL, W, ldW);
        if (lrc != 0) return lrc;
        if (out_norm_w) {
            return lower_inf_norm_checked(n, unit_diag, W, ldW, out_norm_w);
        }
        return 0;
    }

    const int diag_blk = (n >= 256) ? SME_TRTRI_DIAG_BLK : SME_TRTRI_LEAF;
    const size_t ndiags = (size_t)((n + diag_blk - 1) / diag_blk);
#if OZAKI_SME_HAVE_GCD_NEON
    trtri_diag_team_ctx_t dctx;
    dctx.n = n;
    dctx.unit_diag = unit_diag;
    dctx.diag_blk = diag_blk;
    dctx.L = L;
    dctx.ldL = ldL;
    dctx.W = W;
    dctx.ldW = ldW;
    dctx.ndiags = ndiags;
    atomic_init(&dctx.fail, 0);
    if (ndiags >= 2u) {
        if (!ozaki_cpu_sme_neon_available() ||
            ozaki_sme_run_team(SME_ALL_TEAM_MAX, trtri_diag_team_worker, &dctx) != 0) {
            trtri_diag_team_ctx_t *dptr = &dctx;
            ozaki_cpu_dispatch_apply(ndiags, ^(size_t d) {
                trtri_diag_block(dptr->n, dptr->unit_diag, dptr->diag_blk, dptr->L, dptr->ldL,
                                 dptr->W, dptr->ldW, d, &dptr->fail);
            });
        }
    } else {
        trtri_diag_block(n, unit_diag, diag_blk, L, ldL, W, ldW, 0u, &dctx.fail);
    }
    if (atomic_load_explicit(&dctx.fail, memory_order_relaxed) != 0) {
        return 1;
    }
#else
    for (size_t d = 0u; d < ndiags; ++d) {
        const int off = (int)(d * (size_t)diag_blk);
        const int sz = min_int(diag_blk, n - off);
        if (off > 0) {
            const size_t zero_bytes = (size_t)off * sizeof(double);
            for (int j = 0; j < sz; ++j) {
                memset(W + (size_t)(off + j) * (size_t)ldW, 0, zero_bytes);
            }
        }
        if (dtrtri_lower_diag_blk(sz, unit_diag,
                                  L + (size_t)off * (size_t)ldL + (size_t)off, ldL,
                                  W + (size_t)off * (size_t)ldW + (size_t)off, ldW) != 0) {
            return 1;
        }
    }
#endif

    const int mrc = dtrtri_merge_rec(leaves, n, unit_diag, diag_blk, L, ldL, W, ldW);
    if (mrc != 0) return mrc;

    double norm_w = 0.0;
    const int nrc_w = lower_inf_norm_checked(n, unit_diag, W, ldW, &norm_w);
    if (nrc_w != 0) {
        return nrc_w;
    }
    if (out_norm_w) *out_norm_w = norm_w;
    return 0;
}

int ozaki_sme_neon_dtrtri_lower_unit(int n, const double *L, int ldL, double *W, int ldW) {
    return dtrtri_lower_impl(n, 1, L, ldL, W, ldW, NULL);
}

int ozaki_sme_neon_dtrtri_lower_nonunit(int n, const double *L, int ldL, double *W, int ldW) {
    return dtrtri_lower_impl(n, 0, L, ldL, W, ldW, NULL);
}

int ozaki_sme_neon_dtrtri_lower_guarded(
    int n, int unit_diag, const double *L, int ldL, double *W, int ldW,
    double cond_limit, double *out_cond_est) {
    if (out_cond_est) *out_cond_est = INFINITY;
    if (n < 0 || !isfinite(cond_limit) || cond_limit <= 0.0) return -1;
    if (n == 0) {
        if (out_cond_est) *out_cond_est = 1.0;
        return 0;
    }
    if (!matrices_disjoint(L, n, n, ldL, W, n, n, ldW)) return -1;

    const int udiag = unit_diag != 0 ? 1 : 0;
    double norm_l = 0.0;
    const int nrc_l = lower_inf_norm_checked(n, udiag, L, ldL, &norm_l);
    if (nrc_l != 0) return nrc_l;

    double norm_w = 0.0;
    const int irc = dtrtri_lower_impl(n, udiag, L, ldL, W, ldW, &norm_w);
    if (irc != 0) return irc;

    const double cond = norm_l * norm_w;
    if (out_cond_est) *out_cond_est = isfinite(cond) ? cond : INFINITY;
    if (!(cond <= cond_limit)) {
        return 1;
    }
    return 0;
}

/* ============================================================================
 * Power-of-2 Scaled Guarded FP32 Panel LU & Cholesky (DGESV_IR / DPOSV_IR)
 *
 * Uses ozaki_cpu_sme_neon_sgemm (4+ TF FP32 SME+NEON on M5 Pro, hand-tuned
 * FP32 NEON on M2) + 18-core persistent SME team for half-footprint panels.
 * Strictly guarded: any non-finite, zero, extreme exponent, wide dynamic
 * range (> 96 bits), pivot/growth violation (|piv| outside [1e-24, 1e24]),
 * or unscale overflow returns > 0 leaving caller A and ipiv bit-exact
 * untouched so caller seamlessly falls back to exact FP64 panel.
 * ============================================================================ */

#if OZAKI_SME_HAVE_GCD_NEON

enum {
    SME_SGETRF_PANEL_BLOCK = 32,
    SME_SLEFT_TRSM_BLOCK = 64,
    SME_SRIGHT_TRSM_BLOCK = 64,
    SME_SSYRK_LEAF = 64,
    SME_SPOTRF_LEAF = 64,
    SME_FP32_MAX_RANGE_BITS = 96,
    SME_FP32_MAX_ABS_EXP = 1000
};

static const float SME_FP32_PIVOT_MIN = 1e-24f;
static const float SME_FP32_PIVOT_MAX = 1e24f;

static inline bool fp32_panel_can_dispatch_gcd(void) {
    return getpid() == g_leaf_scratch_pid;
}

static inline int fp32_panel_run_team_or_gcd(
    int max_threads, ozaki_sme_team_fn fn, void *ctx) {
    max_threads = ozaki_cpu_limit_threads(max_threads);
    if (ozaki_cpu_sme_neon_available() &&
        ozaki_sme_run_team(max_threads, fn, ctx) == 0) {
        return 0;
    }
    if (fp32_panel_can_dispatch_gcd() && max_threads >= 2) {
        const size_t nt = (size_t)(max_threads > 8 ? 8 : max_threads);
        ozaki_cpu_dispatch_apply(nt, ^(size_t tid) {
            fn((int)tid, (int)nt, ctx);
        });
        return 0;
    }
    fn(0, 1, ctx);
    return 0;
}

/* ---- 1. Parallel FP64 panel scan (max_abs, min_nonzero_abs, finite) ---- */

typedef struct {
    const double *A;
    size_t lda;
    int m;
    int n;
    bool lower_only;
    atomic_int nonfinite;
    atomic_int nonpos_diag;
    double col_max[SME_ALL_TEAM_MAX];
    double col_min_nz[SME_ALL_TEAM_MAX];
} fp64_scan_ctx_t;

static void fp64_scan_range(
    const double *A, size_t lda, int m, int c0, int c1, bool lower_only,
    double *out_max, double *out_min_nz, bool *out_nonfinite, bool *out_nonpos_diag) {
    const uint64x2_t vexp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    const float64x2_t vdbl_max = vdupq_n_f64(DBL_MAX);
    float64x2_t vmax0 = vdupq_n_f64(0.0);
    float64x2_t vmax1 = vdupq_n_f64(0.0);
    float64x2_t vmin0 = vdbl_max;
    float64x2_t vmin1 = vdbl_max;
    uint64x2_t vbad = vdupq_n_u64(0);
    double smax = 0.0;
    double smin = DBL_MAX;
    bool bad = false;
    bool bad_diag = false;

    for (int c = c0; c < c1; ++c) {
        const double *col = A + (size_t)c * lda;
        int r = lower_only ? c : 0;
        if (lower_only) {
            const double d = col[c];
            if (!isfinite(d) || !(d > 0.0)) {
                bad_diag = true;
                if (!isfinite(d)) bad = true;
            }
        }
        for (; r + 3 < m; r += 4) {
            const float64x2_t x0 = vld1q_f64(col + r);
            const float64x2_t x1 = vld1q_f64(col + r + 2);
            const uint64x2_t e0 = vandq_u64(vreinterpretq_u64_f64(x0), vexp_mask);
            const uint64x2_t e1 = vandq_u64(vreinterpretq_u64_f64(x1), vexp_mask);
            vbad = vorrq_u64(vbad, vorrq_u64(vceqq_u64(e0, vexp_mask), vceqq_u64(e1, vexp_mask)));
            const float64x2_t a0 = vabsq_f64(x0);
            const float64x2_t a1 = vabsq_f64(x1);
            vmax0 = vmaxnmq_f64(vmax0, a0);
            vmax1 = vmaxnmq_f64(vmax1, a1);
            const float64x2_t nz0 = vbslq_f64(vceqzq_f64(a0), vdbl_max, a0);
            const float64x2_t nz1 = vbslq_f64(vceqzq_f64(a1), vdbl_max, a1);
            vmin0 = vminnmq_f64(vmin0, nz0);
            vmin1 = vminnmq_f64(vmin1, nz1);
        }
        for (; r < m; ++r) {
            const double v = col[r];
            if (!isfinite(v)) {
                bad = true;
            } else {
                const double av = fabs(v);
                if (av > smax) smax = av;
                if (av > 0.0 && av < smin) smin = av;
            }
        }
    }

    if ((vgetq_lane_u64(vbad, 0) | vgetq_lane_u64(vbad, 1)) != 0ULL) bad = true;
    const double vm = vmaxnmvq_f64(vmaxnmq_f64(vmax0, vmax1));
    const double vn = vminnmvq_f64(vminnmq_f64(vmin0, vmin1));
    if (vm > smax) smax = vm;
    if (vn < smin) smin = vn;
    *out_max = smax;
    *out_min_nz = smin;
    *out_nonfinite = bad;
    *out_nonpos_diag = bad_diag;
}

static void fp64_scan_worker(int tid, int nthreads, void *opaque) {
    fp64_scan_ctx_t *ctx = (fp64_scan_ctx_t *)opaque;
    int c0, c1;
    if (ctx->lower_only) {
        /* Balance triangular column lengths: pair light and heavy columns by stride. */
        double best_max = 0.0;
        double best_min = DBL_MAX;
        bool bad = false;
        bool bad_diag = false;
        for (int c = tid; c < ctx->n; c += nthreads) {
            double cm = 0.0, cn = DBL_MAX;
            bool cb = false, cd = false;
            fp64_scan_range(ctx->A, ctx->lda, ctx->m, c, c + 1, true, &cm, &cn, &cb, &cd);
            if (cm > best_max) best_max = cm;
            if (cn < best_min) best_min = cn;
            if (cb) bad = true;
            if (cd) bad_diag = true;
        }
        ctx->col_max[tid] = best_max;
        ctx->col_min_nz[tid] = best_min;
        if (bad) atomic_store_explicit(&ctx->nonfinite, 1, memory_order_relaxed);
        if (bad_diag) atomic_store_explicit(&ctx->nonpos_diag, 1, memory_order_relaxed);
        return;
    }
    c0 = (ctx->n * tid) / nthreads;
    c1 = (ctx->n * (tid + 1)) / nthreads;
    if (c0 < c1) {
        bool bad = false, bad_diag = false;
        fp64_scan_range(ctx->A, ctx->lda, ctx->m, c0, c1, false,
                        &ctx->col_max[tid], &ctx->col_min_nz[tid], &bad, &bad_diag);
        if (bad) atomic_store_explicit(&ctx->nonfinite, 1, memory_order_relaxed);
        if (bad_diag) atomic_store_explicit(&ctx->nonpos_diag, 1, memory_order_relaxed);
    } else {
        ctx->col_max[tid] = 0.0;
        ctx->col_min_nz[tid] = DBL_MAX;
    }
}

static int fp64_panel_scan(
    const double *A, size_t lda, int m, int n, bool lower_only,
    double *out_max, double *out_min_nz) {
    fp64_scan_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.A = A;
    ctx.lda = lda;
    ctx.m = m;
    ctx.n = n;
    ctx.lower_only = lower_only;
    atomic_init(&ctx.nonfinite, 0);
    atomic_init(&ctx.nonpos_diag, 0);
    for (int t = 0; t < SME_ALL_TEAM_MAX; ++t) {
        ctx.col_max[t] = 0.0;
        ctx.col_min_nz[t] = DBL_MAX;
    }

    const uint64_t work = (uint64_t)m * (uint64_t)n;
    if (work >= 65536ULL && n >= 16) {
        fp32_panel_run_team_or_gcd(SME_ALL_TEAM_MAX, fp64_scan_worker, &ctx);
    } else {
        fp64_scan_worker(0, 1, &ctx);
    }
    if (atomic_load_explicit(&ctx.nonfinite, memory_order_relaxed) != 0 ||
        atomic_load_explicit(&ctx.nonpos_diag, memory_order_relaxed) != 0) {
        return 1;
    }
    double max_abs = 0.0;
    double min_nz = DBL_MAX;
    for (int t = 0; t < SME_ALL_TEAM_MAX; ++t) {
        if (ctx.col_max[t] > max_abs) max_abs = ctx.col_max[t];
        if (ctx.col_min_nz[t] < min_nz) min_nz = ctx.col_min_nz[t];
    }
    *out_max = max_abs;
    *out_min_nz = min_nz;
    return 0;
}

/* ---- 2. Parallel FP64 <-> FP32 scaled pack/unpack + output finiteness check ---- */

typedef struct {
    const double *src;
    size_t src_ld;
    float *dst;
    size_t dst_ld;
    int m;
    int n;
    double scale_down;
    bool lower_only;
} pack_f64_to_f32_ctx_t;

static void pack_f64_to_f32_col(
    const double *src_col, float *dst_col, int r_start, int m, double scale_down) {
    const float64x2_t vs = vdupq_n_f64(scale_down);
    int r = r_start;
    for (; r + 7 < m; r += 8) {
        const float64x2_t d0 = vmulq_f64(vld1q_f64(src_col + r + 0), vs);
        const float64x2_t d1 = vmulq_f64(vld1q_f64(src_col + r + 2), vs);
        const float64x2_t d2 = vmulq_f64(vld1q_f64(src_col + r + 4), vs);
        const float64x2_t d3 = vmulq_f64(vld1q_f64(src_col + r + 6), vs);
        vst1q_f32(dst_col + r + 0, vcombine_f32(vcvt_f32_f64(d0), vcvt_f32_f64(d1)));
        vst1q_f32(dst_col + r + 4, vcombine_f32(vcvt_f32_f64(d2), vcvt_f32_f64(d3)));
    }
    for (; r + 3 < m; r += 4) {
        const float64x2_t d0 = vmulq_f64(vld1q_f64(src_col + r + 0), vs);
        const float64x2_t d1 = vmulq_f64(vld1q_f64(src_col + r + 2), vs);
        vst1q_f32(dst_col + r, vcombine_f32(vcvt_f32_f64(d0), vcvt_f32_f64(d1)));
    }
    for (; r < m; ++r) {
        dst_col[r] = (float)(src_col[r] * scale_down);
    }
}

static void pack_f64_to_f32_worker(int tid, int nthreads, void *opaque) {
    const pack_f64_to_f32_ctx_t *ctx = (const pack_f64_to_f32_ctx_t *)opaque;
    if (ctx->lower_only) {
        for (int c = tid; c < ctx->n; c += nthreads) {
            pack_f64_to_f32_col(ctx->src + (size_t)c * ctx->src_ld,
                                ctx->dst + (size_t)c * ctx->dst_ld,
                                c, ctx->m, ctx->scale_down);
        }
        return;
    }
    const int c0 = (ctx->n * tid) / nthreads;
    const int c1 = (ctx->n * (tid + 1)) / nthreads;
    for (int c = c0; c < c1; ++c) {
        pack_f64_to_f32_col(ctx->src + (size_t)c * ctx->src_ld,
                            ctx->dst + (size_t)c * ctx->dst_ld,
                            0, ctx->m, ctx->scale_down);
    }
}

typedef struct {
    const float *buf;
    size_t ld;
    int m;
    int n;
    bool lower_only; /* Cholesky: check i >= j and diag > 0; LU: check all and track U max */
    atomic_int bad;
    float max_scaled_abs[SME_ALL_TEAM_MAX];
} check_f32_out_ctx_t;

static void check_f32_out_col(
    const float *col, int c, int m, bool lower_only,
    float *out_max_scaled, bool *out_bad) {
    const uint32x4_t vexp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t vbad = vdupq_n_u32(0u);
    float32x4_t vmax = vdupq_n_f32(0.0f);
    float smax = 0.0f;
    bool bad = false;

    if (lower_only) {
        const float d = col[c];
        if (!isfinite(d) || !(d > 0.0f)) bad = true;
        int r = c;
        for (; r + 3 < m; r += 4) {
            const float32x4_t v = vld1q_f32(col + r);
            const uint32x4_t e = vandq_u32(vreinterpretq_u32_f32(v), vexp_mask);
            vbad = vorrq_u32(vbad, vceqq_u32(e, vexp_mask));
            vmax = vmaxnmq_f32(vmax, vabsq_f32(v));
        }
        for (; r < m; ++r) {
            const float v = col[r];
            if (!isfinite(v)) bad = true;
            else {
                const float av = fabsf(v);
                if (av > smax) smax = av;
            }
        }
    } else {
        const int u_rows = min_int(c + 1, m);
        int r = 0;
        for (; r + 3 < u_rows; r += 4) {
            const float32x4_t v = vld1q_f32(col + r);
            const uint32x4_t e = vandq_u32(vreinterpretq_u32_f32(v), vexp_mask);
            vbad = vorrq_u32(vbad, vceqq_u32(e, vexp_mask));
            vmax = vmaxnmq_f32(vmax, vabsq_f32(v));
        }
        for (; r < u_rows; ++r) {
            const float v = col[r];
            if (!isfinite(v)) bad = true;
            else {
                const float av = fabsf(v);
                if (av > smax) smax = av;
            }
        }
        for (; r + 3 < m; r += 4) {
            const float32x4_t v = vld1q_f32(col + r);
            const uint32x4_t e = vandq_u32(vreinterpretq_u32_f32(v), vexp_mask);
            vbad = vorrq_u32(vbad, vceqq_u32(e, vexp_mask));
        }
        for (; r < m; ++r) {
            if (!isfinite(col[r])) bad = true;
        }
    }

    if ((vgetq_lane_u32(vbad, 0) | vgetq_lane_u32(vbad, 1) |
         vgetq_lane_u32(vbad, 2) | vgetq_lane_u32(vbad, 3)) != 0u) {
        bad = true;
    }
    const float vm = vmaxnmvq_f32(vmax);
    if (vm > smax) smax = vm;
    *out_max_scaled = smax;
    *out_bad = bad;
}

static void check_f32_out_worker(int tid, int nthreads, void *opaque) {
    check_f32_out_ctx_t *ctx = (check_f32_out_ctx_t *)opaque;
    float best = 0.0f;
    bool bad = false;
    if (ctx->lower_only) {
        for (int c = tid; c < ctx->n; c += nthreads) {
            float cm = 0.0f;
            bool cb = false;
            check_f32_out_col(ctx->buf + (size_t)c * ctx->ld, c, ctx->m, true, &cm, &cb);
            if (cm > best) best = cm;
            if (cb) bad = true;
        }
    } else {
        const int c0 = (ctx->n * tid) / nthreads;
        const int c1 = (ctx->n * (tid + 1)) / nthreads;
        for (int c = c0; c < c1; ++c) {
            float cm = 0.0f;
            bool cb = false;
            check_f32_out_col(ctx->buf + (size_t)c * ctx->ld, c, ctx->m, false, &cm, &cb);
            if (cm > best) best = cm;
            if (cb) bad = true;
        }
    }
    ctx->max_scaled_abs[tid] = best;
    if (bad) atomic_store_explicit(&ctx->bad, 1, memory_order_relaxed);
}

typedef struct {
    const float *src;
    size_t src_ld;
    double *dst;
    size_t dst_ld;
    int m;
    int n;
    double scale_up;
    bool lower_only; /* Cholesky: scale [c, m) only; LU: scale [0, min(c+1,m)), direct [min(c+1,m), m) */
} unpack_f32_to_f64_ctx_t;

static void unpack_f32_to_f64_scaled(
    const float *src_col, double *dst_col, int r0, int r1, double scale_up) {
    const float64x2_t vs = vdupq_n_f64(scale_up);
    int r = r0;
    for (; r + 7 < r1; r += 8) {
        const float32x4_t f0 = vld1q_f32(src_col + r + 0);
        const float32x4_t f1 = vld1q_f32(src_col + r + 4);
        vst1q_f64(dst_col + r + 0, vmulq_f64(vcvt_f64_f32(vget_low_f32(f0)), vs));
        vst1q_f64(dst_col + r + 2, vmulq_f64(vcvt_f64_f32(vget_high_f32(f0)), vs));
        vst1q_f64(dst_col + r + 4, vmulq_f64(vcvt_f64_f32(vget_low_f32(f1)), vs));
        vst1q_f64(dst_col + r + 6, vmulq_f64(vcvt_f64_f32(vget_high_f32(f1)), vs));
    }
    for (; r + 3 < r1; r += 4) {
        const float32x4_t f0 = vld1q_f32(src_col + r);
        vst1q_f64(dst_col + r + 0, vmulq_f64(vcvt_f64_f32(vget_low_f32(f0)), vs));
        vst1q_f64(dst_col + r + 2, vmulq_f64(vcvt_f64_f32(vget_high_f32(f0)), vs));
    }
    for (; r < r1; ++r) {
        dst_col[r] = (double)src_col[r] * scale_up;
    }
}

static void unpack_f32_to_f64_direct(
    const float *src_col, double *dst_col, int r0, int r1) {
    int r = r0;
    for (; r + 7 < r1; r += 8) {
        const float32x4_t f0 = vld1q_f32(src_col + r + 0);
        const float32x4_t f1 = vld1q_f32(src_col + r + 4);
        vst1q_f64(dst_col + r + 0, vcvt_f64_f32(vget_low_f32(f0)));
        vst1q_f64(dst_col + r + 2, vcvt_f64_f32(vget_high_f32(f0)));
        vst1q_f64(dst_col + r + 4, vcvt_f64_f32(vget_low_f32(f1)));
        vst1q_f64(dst_col + r + 6, vcvt_f64_f32(vget_high_f32(f1)));
    }
    for (; r + 3 < r1; r += 4) {
        const float32x4_t f0 = vld1q_f32(src_col + r);
        vst1q_f64(dst_col + r + 0, vcvt_f64_f32(vget_low_f32(f0)));
        vst1q_f64(dst_col + r + 2, vcvt_f64_f32(vget_high_f32(f0)));
    }
    for (; r < r1; ++r) {
        dst_col[r] = (double)src_col[r];
    }
}

static void unpack_f32_to_f64_worker(int tid, int nthreads, void *opaque) {
    const unpack_f32_to_f64_ctx_t *ctx = (const unpack_f32_to_f64_ctx_t *)opaque;
    if (ctx->lower_only) {
        for (int c = tid; c < ctx->n; c += nthreads) {
            unpack_f32_to_f64_scaled(ctx->src + (size_t)c * ctx->src_ld,
                                     ctx->dst + (size_t)c * ctx->dst_ld,
                                     c, ctx->m, ctx->scale_up);
        }
        return;
    }
    const int c0 = (ctx->n * tid) / nthreads;
    const int c1 = (ctx->n * (tid + 1)) / nthreads;
    for (int c = c0; c < c1; ++c) {
        const float *sc = ctx->src + (size_t)c * ctx->src_ld;
        double *dc = ctx->dst + (size_t)c * ctx->dst_ld;
        const int u_rows = min_int(c + 1, ctx->m);
        unpack_f32_to_f64_scaled(sc, dc, 0, u_rows, ctx->scale_up);
        if (u_rows < ctx->m) {
            unpack_f32_to_f64_direct(sc, dc, u_rows, ctx->m);
        }
    }
}

/* ---- 3. FP32 Panel LU primitives (SLASWP, STRSM, ISAMAX, fused scale+rank1, leaf) ---- */

static void slaswp_cols_f32(
    size_t c0, size_t c1, float *A, size_t lda_sz, int k1, int k2, const int *ipiv) {
    if (lda_sz >= 2048u) {
        for (size_t c = c0; c < c1; ++c) {
            float *col = A + c * lda_sz;
            for (int i = k1; i < k2; ++i) {
                const int p = ipiv[i];
                if (p != i) {
                    const float tmp = col[i];
                    col[i] = col[p];
                    col[p] = tmp;
                }
            }
        }
        return;
    }
    size_t c = c0;
    for (; c + 3u < c1; c += 4u) {
        float *col0 = A + (c + 0u) * lda_sz;
        float *col1 = A + (c + 1u) * lda_sz;
        float *col2 = A + (c + 2u) * lda_sz;
        float *col3 = A + (c + 3u) * lda_sz;
        for (int i = k1; i < k2; ++i) {
            const int p = ipiv[i];
            if (p != i) {
                const float t0 = col0[i]; col0[i] = col0[p]; col0[p] = t0;
                const float t1 = col1[i]; col1[i] = col1[p]; col1[p] = t1;
                const float t2 = col2[i]; col2[i] = col2[p]; col2[p] = t2;
                const float t3 = col3[i]; col3[i] = col3[p]; col3[p] = t3;
            }
        }
    }
    for (; c < c1; ++c) {
        float *col = A + c * lda_sz;
        for (int i = k1; i < k2; ++i) {
            const int p = ipiv[i];
            if (p != i) {
                const float tmp = col[i];
                col[i] = col[p];
                col[p] = tmp;
            }
        }
    }
}

typedef struct {
    float *A;
    size_t n_sz;
    size_t lda_sz;
    int k1;
    int k2;
    const int *ipiv;
} slaswp_team_ctx_t;

static void slaswp_team_worker(int tid, int nthreads, void *opaque) {
    const slaswp_team_ctx_t *ctx = (const slaswp_team_ctx_t *)opaque;
    const size_t c0 = (ctx->n_sz * (size_t)tid) / (size_t)nthreads;
    const size_t c1 = (ctx->n_sz * (size_t)(tid + 1)) / (size_t)nthreads;
    if (c0 < c1) {
        slaswp_cols_f32(c0, c1, ctx->A, ctx->lda_sz, ctx->k1, ctx->k2, ctx->ipiv);
    }
}

static void slaswp_fast_f32(int n, float *A, int lda, int k1, int k2, const int *ipiv) {
    if (n <= 0 || k1 == k2) return;
    const size_t n_sz = (size_t)n;
    const size_t lda_sz = (size_t)lda;
    const uint64_t ops = (uint64_t)n * (uint64_t)(k2 - k1);
    if (ops >= 65536ULL && n >= 32) {
        slaswp_team_ctx_t ctx = {A, n_sz, lda_sz, k1, k2, ipiv};
        fp32_panel_run_team_or_gcd(SME_ALL_TEAM_MAX, slaswp_team_worker, &ctx);
        return;
    }
    slaswp_cols_f32(0u, n_sz, A, lda_sz, k1, k2, ipiv);
}

static void strsm_left_lower_unit_leaf_range(
    int m, size_t c0, size_t c1, const float *lp_ptr, float *B, size_t ldb_sz) {
    const size_t m_sz = (size_t)m;
    float tmp[4][SME_SLEFT_TRSM_BLOCK];
    size_t c = c0;
    for (; c + 3u < c1; c += 4u) {
        float *b0 = B + (c + 0u) * ldb_sz;
        float *b1 = B + (c + 1u) * ldb_sz;
        float *b2 = B + (c + 2u) * ldb_sz;
        float *b3 = B + (c + 3u) * ldb_sz;
        memcpy(tmp[0], b0, m_sz * sizeof(float));
        memcpy(tmp[1], b1, m_sz * sizeof(float));
        memcpy(tmp[2], b2, m_sz * sizeof(float));
        memcpy(tmp[3], b3, m_sz * sizeof(float));
        for (int k = 0; k < m; ++k) {
            const float *lk = lp_ptr + (size_t)k * m_sz;
            const float s0 = tmp[0][k];
            const float s1 = tmp[1][k];
            const float s2 = tmp[2][k];
            const float s3 = tmp[3][k];
            const float32x4_t v0 = vdupq_n_f32(s0);
            const float32x4_t v1 = vdupq_n_f32(s1);
            const float32x4_t v2 = vdupq_n_f32(s2);
            const float32x4_t v3 = vdupq_n_f32(s3);
            int i = k + 1;
            for (; i + 7 < m; i += 8) {
                const float32x4_t lv0 = vld1q_f32(lk + i);
                const float32x4_t lv1 = vld1q_f32(lk + i + 4);
                vst1q_f32(tmp[0] + i,     vfmsq_f32(vld1q_f32(tmp[0] + i),     lv0, v0));
                vst1q_f32(tmp[0] + i + 4, vfmsq_f32(vld1q_f32(tmp[0] + i + 4), lv1, v0));
                vst1q_f32(tmp[1] + i,     vfmsq_f32(vld1q_f32(tmp[1] + i),     lv0, v1));
                vst1q_f32(tmp[1] + i + 4, vfmsq_f32(vld1q_f32(tmp[1] + i + 4), lv1, v1));
                vst1q_f32(tmp[2] + i,     vfmsq_f32(vld1q_f32(tmp[2] + i),     lv0, v2));
                vst1q_f32(tmp[2] + i + 4, vfmsq_f32(vld1q_f32(tmp[2] + i + 4), lv1, v2));
                vst1q_f32(tmp[3] + i,     vfmsq_f32(vld1q_f32(tmp[3] + i),     lv0, v3));
                vst1q_f32(tmp[3] + i + 4, vfmsq_f32(vld1q_f32(tmp[3] + i + 4), lv1, v3));
            }
            for (; i + 3 < m; i += 4) {
                const float32x4_t lv = vld1q_f32(lk + i);
                vst1q_f32(tmp[0] + i, vfmsq_f32(vld1q_f32(tmp[0] + i), lv, v0));
                vst1q_f32(tmp[1] + i, vfmsq_f32(vld1q_f32(tmp[1] + i), lv, v1));
                vst1q_f32(tmp[2] + i, vfmsq_f32(vld1q_f32(tmp[2] + i), lv, v2));
                vst1q_f32(tmp[3] + i, vfmsq_f32(vld1q_f32(tmp[3] + i), lv, v3));
            }
            for (; i < m; ++i) {
                const float lv = lk[i];
                tmp[0][i] -= lv * s0;
                tmp[1][i] -= lv * s1;
                tmp[2][i] -= lv * s2;
                tmp[3][i] -= lv * s3;
            }
        }
        memcpy(b0, tmp[0], m_sz * sizeof(float));
        memcpy(b1, tmp[1], m_sz * sizeof(float));
        memcpy(b2, tmp[2], m_sz * sizeof(float));
        memcpy(b3, tmp[3], m_sz * sizeof(float));
    }
    for (; c < c1; ++c) {
        float *bc = B + c * ldb_sz;
        memcpy(tmp[0], bc, m_sz * sizeof(float));
        for (int k = 0; k < m; ++k) {
            const float *lk = lp_ptr + (size_t)k * m_sz;
            const float s0 = tmp[0][k];
            const float32x4_t v0 = vdupq_n_f32(s0);
            int i = k + 1;
            for (; i + 3 < m; i += 4) {
                vst1q_f32(tmp[0] + i, vfmsq_f32(vld1q_f32(tmp[0] + i), vld1q_f32(lk + i), v0));
            }
            for (; i < m; ++i) {
                tmp[0][i] -= lk[i] * s0;
            }
        }
        memcpy(bc, tmp[0], m_sz * sizeof(float));
    }
}

typedef struct {
    int m;
    size_t n_sz;
    const float *lp_ptr;
    float *B;
    size_t ldb_sz;
} strsm_left_team_ctx_t;

static void strsm_left_team_worker(int tid, int nthreads, void *opaque) {
    const strsm_left_team_ctx_t *ctx = (const strsm_left_team_ctx_t *)opaque;
    const size_t c0 = (ctx->n_sz * (size_t)tid) / (size_t)nthreads;
    const size_t c1 = (ctx->n_sz * (size_t)(tid + 1)) / (size_t)nthreads;
    if (c0 < c1) {
        strsm_left_lower_unit_leaf_range(ctx->m, c0, c1, ctx->lp_ptr, ctx->B, ctx->ldb_sz);
    }
}

static void strsm_left_lower_unit_leaf_neon(
    int m, int n, const float *L, int ldl, float *B, int ldb) {
    float lp[SME_SLEFT_TRSM_BLOCK * SME_SLEFT_TRSM_BLOCK];
    for (int k = 0; k < m; ++k) {
        const float *lk = L + (size_t)k * (size_t)ldl;
        float *dst = lp + (size_t)k * (size_t)m;
        for (int i = k + 1; i < m; ++i) dst[i] = lk[i];
    }
    const size_t ldb_sz = (size_t)ldb;
    const size_t n_sz = (size_t)n;
    if (n < 256) {
        strsm_left_lower_unit_leaf_range(m, 0u, n_sz, lp, B, ldb_sz);
        return;
    }
    strsm_left_team_ctx_t ctx = {m, n_sz, lp, B, ldb_sz};
    fp32_panel_run_team_or_gcd(SME_ALL_TEAM_MAX, strsm_left_team_worker, &ctx);
}

static int strsm_left_lower_unit_rec(
    int m, int n, const float *L, int ldl, float *B, int ldb) {
    if (m <= SME_SLEFT_TRSM_BLOCK) {
        strsm_left_lower_unit_leaf_neon(m, n, L, ldl, B, ldb);
        return 0;
    }
    const int m1 = split_half_aligned(m, SME_SLEFT_TRSM_BLOCK);
    const int m2 = m - m1;
    int rc = strsm_left_lower_unit_rec(m1, n, L, ldl, B, ldb);
    if (rc != 0) return rc;
    const float *L21 = L + (size_t)m1;
    float *B2 = B + (size_t)m1;
    rc = ozaki_cpu_sme_neon_sgemm(
        OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
        m2, n, m1, -1.0f, L21, ldl, B, ldb, 1.0f, B2, ldb);
    if (rc != 0) return rc;
    return strsm_left_lower_unit_rec(
        m2, n, L + (size_t)m1 * (size_t)ldl + (size_t)m1, ldl, B2, ldb);
}

/* Scan column cj[start..end) for argmax |cj[r]| with lowest-index tie-breaking
 * and NaN awareness. */
static void isamax_neon_range_f32(
    const float *cj, int start, int end, float *out_max, int *out_piv, bool *out_nan) {
    *out_nan = false;
    if (start >= end) {
        *out_max = -1.0f;
        *out_piv = -1;
        return;
    }
    int piv = start;
    float max_abs = fabsf(cj[start]);
    if (!isfinite(cj[start])) {
        *out_nan = true;
        *out_max = INFINITY;
        *out_piv = start;
        return;
    }
    int i = start + 1;
    while (i + 64 <= end) {
        float32x4_t m0 = vabsq_f32(vld1q_f32(cj + i));
        float32x4_t m1 = vabsq_f32(vld1q_f32(cj + i + 4));
        float32x4_t m2 = vabsq_f32(vld1q_f32(cj + i + 8));
        float32x4_t m3 = vabsq_f32(vld1q_f32(cj + i + 12));
        for (int r = i + 16; r < i + 64; r += 16) {
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(cj + r)));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(cj + r + 4)));
            m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(cj + r + 8)));
            m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(cj + r + 12)));
        }
        const float32x4_t m01 = vmaxq_f32(m0, m1);
        const float32x4_t m23 = vmaxq_f32(m2, m3);
        const float blk_max = vmaxvq_f32(vmaxq_f32(m01, m23));
        if (!(blk_max <= max_abs)) {
            for (int r = i; r < i + 64; ++r) {
                const float raw = cj[r];
                if (!isfinite(raw)) {
                    *out_nan = true;
                    *out_max = INFINITY;
                    *out_piv = r;
                    return;
                }
                const float v = fabsf(raw);
                if (v > max_abs) {
                    max_abs = v;
                    piv = r;
                }
            }
        }
        i += 64;
    }
    for (; i < end; ++i) {
        const float raw = cj[i];
        if (!isfinite(raw)) {
            *out_nan = true;
            *out_max = INFINITY;
            *out_piv = i;
            return;
        }
        const float v = fabsf(raw);
        if (v > max_abs) {
            max_abs = v;
            piv = i;
        }
    }
    *out_max = max_abs;
    *out_piv = piv;
}

static void sgetrf_scale_and_rank1_rows(
    float *buf, size_t ld, int j, int jb_end, float inv_diag,
    const float *u_row, int r0, int r1) {
    if (r0 >= r1) return;
    float *cj = buf + (size_t)j * ld;
    const int rem_cols = jb_end - (j + 1);
    float *cols[7];
    float32x4_t vu[7];
    float su[7];
    int active = 0;
    for (int c = 0; c < rem_cols; ++c) {
        const float s = u_row[c];
        if (s != 0.0f) {
            cols[active] = buf + (size_t)(j + 1 + c) * ld;
            su[active] = s;
            vu[active] = vdupq_n_f32(s);
            ++active;
        }
    }
    const float32x4_t vinv = vdupq_n_f32(inv_diag);
    int r = r0;
    for (; r + 7 < r1; r += 8) {
        const float32x4_t l0 = vmulq_f32(vld1q_f32(cj + r), vinv);
        const float32x4_t l1 = vmulq_f32(vld1q_f32(cj + r + 4), vinv);
        vst1q_f32(cj + r, l0);
        vst1q_f32(cj + r + 4, l1);
        for (int a = 0; a < active; ++a) {
            float *cc = cols[a];
            const float32x4_t s = vu[a];
            vst1q_f32(cc + r,     vfmsq_f32(vld1q_f32(cc + r),     l0, s));
            vst1q_f32(cc + r + 4, vfmsq_f32(vld1q_f32(cc + r + 4), l1, s));
        }
    }
    for (; r + 3 < r1; r += 4) {
        const float32x4_t l0 = vmulq_f32(vld1q_f32(cj + r), vinv);
        vst1q_f32(cj + r, l0);
        for (int a = 0; a < active; ++a) {
            float *cc = cols[a];
            vst1q_f32(cc + r, vfmsq_f32(vld1q_f32(cc + r), l0, vu[a]));
        }
    }
    for (; r < r1; ++r) {
        const float lv = cj[r] * inv_diag;
        cj[r] = lv;
        for (int a = 0; a < active; ++a) {
            cols[a][r] -= lv * su[a];
        }
    }
}

static void sgetrf_leaf_update_rows(
    float *buf, size_t ld, int jb0, int kb, int c_start, int c_end, int r0, int r1) {
    if (r0 >= r1) return;
    const float *L_cols[8];
    for (int k = 0; k < kb; ++k) {
        L_cols[k] = buf + (size_t)(jb0 + k) * ld;
    }
    int c = c_start;
    for (; c + 3 < c_end; c += 4) {
        float *c0 = buf + (size_t)(c + 0) * ld;
        float *c1 = buf + (size_t)(c + 1) * ld;
        float *c2 = buf + (size_t)(c + 2) * ld;
        float *c3 = buf + (size_t)(c + 3) * ld;
        float32x4_t u0[8], u1[8], u2[8], u3[8];
        float s0[8], s1[8], s2[8], s3[8];
        for (int k = 0; k < kb; ++k) {
            s0[k] = c0[jb0 + k]; u0[k] = vdupq_n_f32(s0[k]);
            s1[k] = c1[jb0 + k]; u1[k] = vdupq_n_f32(s1[k]);
            s2[k] = c2[jb0 + k]; u2[k] = vdupq_n_f32(s2[k]);
            s3[k] = c3[jb0 + k]; u3[k] = vdupq_n_f32(s3[k]);
        }
        int r = r0;
        for (; r + 7 < r1; r += 8) {
            float32x4_t a0 = vld1q_f32(c0 + r),     b0 = vld1q_f32(c0 + r + 4);
            float32x4_t a1 = vld1q_f32(c1 + r),     b1 = vld1q_f32(c1 + r + 4);
            float32x4_t a2 = vld1q_f32(c2 + r),     b2 = vld1q_f32(c2 + r + 4);
            float32x4_t a3 = vld1q_f32(c3 + r),     b3 = vld1q_f32(c3 + r + 4);
            for (int k = 0; k < kb; ++k) {
                const float32x4_t lv0 = vld1q_f32(L_cols[k] + r);
                const float32x4_t lv1 = vld1q_f32(L_cols[k] + r + 4);
                a0 = vfmsq_f32(a0, lv0, u0[k]); b0 = vfmsq_f32(b0, lv1, u0[k]);
                a1 = vfmsq_f32(a1, lv0, u1[k]); b1 = vfmsq_f32(b1, lv1, u1[k]);
                a2 = vfmsq_f32(a2, lv0, u2[k]); b2 = vfmsq_f32(b2, lv1, u2[k]);
                a3 = vfmsq_f32(a3, lv0, u3[k]); b3 = vfmsq_f32(b3, lv1, u3[k]);
            }
            vst1q_f32(c0 + r, a0); vst1q_f32(c0 + r + 4, b0);
            vst1q_f32(c1 + r, a1); vst1q_f32(c1 + r + 4, b1);
            vst1q_f32(c2 + r, a2); vst1q_f32(c2 + r + 4, b2);
            vst1q_f32(c3 + r, a3); vst1q_f32(c3 + r + 4, b3);
        }
        for (; r + 3 < r1; r += 4) {
            float32x4_t a0 = vld1q_f32(c0 + r);
            float32x4_t a1 = vld1q_f32(c1 + r);
            float32x4_t a2 = vld1q_f32(c2 + r);
            float32x4_t a3 = vld1q_f32(c3 + r);
            for (int k = 0; k < kb; ++k) {
                const float32x4_t lv = vld1q_f32(L_cols[k] + r);
                a0 = vfmsq_f32(a0, lv, u0[k]);
                a1 = vfmsq_f32(a1, lv, u1[k]);
                a2 = vfmsq_f32(a2, lv, u2[k]);
                a3 = vfmsq_f32(a3, lv, u3[k]);
            }
            vst1q_f32(c0 + r, a0);
            vst1q_f32(c1 + r, a1);
            vst1q_f32(c2 + r, a2);
            vst1q_f32(c3 + r, a3);
        }
        for (; r < r1; ++r) {
            float v0 = c0[r], v1 = c1[r], v2 = c2[r], v3 = c3[r];
            for (int k = 0; k < kb; ++k) {
                const float lv = L_cols[k][r];
                v0 -= lv * s0[k];
                v1 -= lv * s1[k];
                v2 -= lv * s2[k];
                v3 -= lv * s3[k];
            }
            c0[r] = v0; c1[r] = v1; c2[r] = v2; c3[r] = v3;
        }
    }
    for (; c < c_end; ++c) {
        float *cc = buf + (size_t)c * ld;
        float32x4_t uc[8];
        float sc[8];
        for (int k = 0; k < kb; ++k) {
            sc[k] = cc[jb0 + k];
            uc[k] = vdupq_n_f32(sc[k]);
        }
        int r = r0;
        for (; r + 3 < r1; r += 4) {
            float32x4_t ac = vld1q_f32(cc + r);
            for (int k = 0; k < kb; ++k) {
                ac = vfmsq_f32(ac, vld1q_f32(L_cols[k] + r), uc[k]);
            }
            vst1q_f32(cc + r, ac);
        }
        for (; r < r1; ++r) {
            float vc = cc[r];
            for (int k = 0; k < kb; ++k) vc -= L_cols[k][r] * sc[k];
            cc[r] = vc;
        }
    }
}

typedef struct {
    float *buf;
    size_t ld;
    int m;
    int n;
    int k_min;
    int *ipiv;
    int rejected;
    bool completed;
    float cur_inv_diag;
    float cur_u[8];
    float local_max[SME_PANEL_TEAM_MAX];
    int local_piv[SME_PANEL_TEAM_MAX];
    bool local_nan[SME_PANEL_TEAM_MAX];
    sme_team_barrier_t bar;
} sgetrf_leaf_team_ctx_t;

static void sgetrf_leaf_team_worker(int tid, int nthreads, void *opaque) {
    sgetrf_leaf_team_ctx_t *ctx = (sgetrf_leaf_team_ctx_t *)opaque;
    if (nthreads != ctx->bar.nthreads) return;
    float *buf = ctx->buf;
    const size_t ld = ctx->ld;
    const int m = ctx->m;
    const int n = ctx->n;
    const int k_min = ctx->k_min;
    int *ipiv = ctx->ipiv;

    const int r0 = (tid == 0) ? 0 : (((m * tid) / nthreads) & ~3);
    const int r1 = (tid == nthreads - 1) ? m : (((m * (tid + 1)) / nthreads) & ~3);
    int local_sense = 0;

    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = min_int(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        for (int j = jb0; j < jb_end; ++j) {
            const float *cj = buf + (size_t)j * ld;
            const int sr = (r0 > j) ? r0 : j;
            isamax_neon_range_f32(cj, sr, r1, &ctx->local_max[tid],
                                  &ctx->local_piv[tid], &ctx->local_nan[tid]);

            sme_team_barrier_wait(&ctx->bar, &local_sense);

            if (tid == 0) {
                bool any_nan = false;
                int piv = j;
                float max_abs = fabsf(cj[j]);
                if (!isfinite(cj[j])) any_nan = true;
                for (int t = 0; t < nthreads; ++t) {
                    if (ctx->local_nan[t]) any_nan = true;
                    if (!any_nan && ctx->local_piv[t] >= 0 && ctx->local_max[t] > max_abs) {
                        max_abs = ctx->local_max[t];
                        piv = ctx->local_piv[t];
                    }
                }
                if (any_nan) {
                    ctx->rejected = 1;
                } else {
                    ipiv[j] = piv;
                    if (piv != j) {
                        for (int c = jb0; c < jb_end; ++c) {
                            float *col = buf + (size_t)c * ld;
                            const float tmp = col[j];
                            col[j] = col[piv];
                            col[piv] = tmp;
                        }
                    }
                    const float diag = buf[(size_t)j * ld + (size_t)j];
                    const float ad = fabsf(diag);
                    if (!isfinite(diag) || !(ad >= SME_FP32_PIVOT_MIN && ad <= SME_FP32_PIVOT_MAX)) {
                        ctx->rejected = 1;
                    } else {
                        ctx->cur_inv_diag = 1.0f / diag;
                        for (int c = j + 1; c < jb_end; ++c) {
                            ctx->cur_u[c - (j + 1)] = buf[(size_t)c * ld + (size_t)j];
                        }
                    }
                }
            }

            sme_team_barrier_wait(&ctx->bar, &local_sense);
            if (ctx->rejected) {
                if (tid == 0) ctx->completed = true;
                return;
            }

            if (j + 1 < m) {
                const int ur0 = (r0 > j + 1) ? r0 : (j + 1);
                sgetrf_scale_and_rank1_rows(buf, ld, j, jb_end, ctx->cur_inv_diag,
                                            ctx->cur_u, ur0, r1);
            }
        }
        /* Single barrier after mini-panel j-loop: within the loop each worker's
         * isamax(j+1) reads only its own [r0, r1) rows just written by scale+rank1(j). */
        sme_team_barrier_wait(&ctx->bar, &local_sense);

        if (jb0 > 0) {
            const int lc0 = (jb0 * tid) / nthreads;
            const int lc1 = (jb0 * (tid + 1)) / nthreads;
            for (int c = lc0; c < lc1; ++c) {
                float *col = buf + (size_t)c * ld;
                for (int j = jb0; j < jb_end; ++j) {
                    const int piv = ipiv[j];
                    if (piv != j) {
                        const float tmp = col[j];
                        col[j] = col[piv];
                        col[piv] = tmp;
                    }
                }
            }
        }
        const int n_right = n - jb_end;
        if (n_right > 0) {
            const int rc0 = jb_end + (n_right * tid) / nthreads;
            const int rc1 = jb_end + (n_right * (tid + 1)) / nthreads;
            for (int c = rc0; c < rc1; ++c) {
                float *col = buf + (size_t)c * ld;
                for (int j = jb0; j < jb_end; ++j) {
                    const int piv = ipiv[j];
                    if (piv != j) {
                        const float tmp = col[j];
                        col[j] = col[piv];
                        col[piv] = tmp;
                    }
                }
                float *ucol = col + jb0;
                for (int k = 0; k < kb; ++k) {
                    const float sk = ucol[k];
                    if (sk == 0.0f) continue;
                    const float *lk = buf + (size_t)(jb0 + k) * ld + jb0;
                    for (int i = k + 1; i < kb; ++i) {
                        ucol[i] -= lk[i] * sk;
                    }
                }
            }
        }

        sme_team_barrier_wait(&ctx->bar, &local_sense);

        if (n_right > 0 && jb_end < m) {
            const int tr0 = (r0 > jb_end) ? r0 : jb_end;
            sgetrf_leaf_update_rows(buf, ld, jb0, kb, jb_end, n, tr0, r1);
            sme_team_barrier_wait(&ctx->bar, &local_sense);
        }
    }
    if (tid == 0) ctx->completed = true;
}

static int sgetrf_panel_leaf_guarded(int m, int n, float *buf, size_t ld, int *ipiv) {
    const int k_min = min_int(m, n);
    if (m >= 1024 && k_min >= 8 && ozaki_cpu_sme_neon_available()) {
        int sme = 0, neon = 0;
        ozaki_cpu_sme_neon_get_config(NULL, &sme, &neon);
        const int total_workers = sme + neon;
        const int team_n = min_int(SME_PANEL_TEAM_MAX, total_workers > 0 ? total_workers : 1);
        if (team_n >= 2) {
            sgetrf_leaf_team_ctx_t ctx;
            memset(&ctx, 0, sizeof(ctx));
            ctx.buf = buf;
            ctx.ld = ld;
            ctx.m = m;
            ctx.n = n;
            ctx.k_min = k_min;
            ctx.ipiv = ipiv;
            sme_team_barrier_init(&ctx.bar, team_n);
            if (ozaki_sme_run_team(team_n, sgetrf_leaf_team_worker, &ctx) == 0 && ctx.completed) {
                return ctx.rejected ? 1 : 0;
            }
        }
    }

    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = min_int(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        for (int j = jb0; j < jb_end; ++j) {
            float *cj = buf + (size_t)j * ld;
            float max_abs = 0.0f;
            int piv = j;
            bool has_nan = false;
            isamax_neon_range_f32(cj, j, m, &max_abs, &piv, &has_nan);
            if (has_nan || piv < 0) return 1;
            ipiv[j] = piv;
            if (piv != j) {
                for (int c = jb0; c < jb_end; ++c) {
                    float *col = buf + (size_t)c * ld;
                    const float tmp = col[j];
                    col[j] = col[piv];
                    col[piv] = tmp;
                }
            }
            const float diag = cj[j];
            const float ad = fabsf(diag);
            if (!isfinite(diag) || !(ad >= SME_FP32_PIVOT_MIN && ad <= SME_FP32_PIVOT_MAX)) {
                return 1;
            }
            if (j + 1 >= m) continue;
            float u_row[8];
            for (int c = j + 1; c < jb_end; ++c) {
                u_row[c - (j + 1)] = buf[(size_t)c * ld + (size_t)j];
            }
            sgetrf_scale_and_rank1_rows(buf, ld, j, jb_end, 1.0f / diag, u_row, j + 1, m);
        }

        for (int c = 0; c < jb0; ++c) {
            float *col = buf + (size_t)c * ld;
            for (int j = jb0; j < jb_end; ++j) {
                const int piv = ipiv[j];
                if (piv != j) {
                    const float tmp = col[j];
                    col[j] = col[piv];
                    col[piv] = tmp;
                }
            }
        }
        const int n_right = n - jb_end;
        if (n_right > 0) {
            for (int c = jb_end; c < n; ++c) {
                float *col = buf + (size_t)c * ld;
                for (int j = jb0; j < jb_end; ++j) {
                    const int piv = ipiv[j];
                    if (piv != j) {
                        const float tmp = col[j];
                        col[j] = col[piv];
                        col[piv] = tmp;
                    }
                }
                float *ucol = col + jb0;
                for (int k = 0; k < kb; ++k) {
                    const float sk = ucol[k];
                    if (sk == 0.0f) continue;
                    const float *lk = buf + (size_t)(jb0 + k) * ld + jb0;
                    for (int i = k + 1; i < kb; ++i) {
                        ucol[i] -= lk[i] * sk;
                    }
                }
            }
            if (jb_end < m) {
                sgetrf_leaf_update_rows(buf, ld, jb0, kb, jb_end, n, jb_end, m);
            }
        }
    }
    return 0;
}

static int sgetrf_panel_rec_guarded(int m, int n, float *A, int lda, int *ipiv) {
    const int k_min = min_int(m, n);
    if (k_min <= SME_SGETRF_PANEL_BLOCK) {
        return sgetrf_panel_leaf_guarded(m, n, A, (size_t)lda, ipiv);
    }
    const int n1 = split_half_aligned(k_min, SME_SGETRF_PANEL_BLOCK);
    const int n2 = n - n1;
    const int rc1 = sgetrf_panel_rec_guarded(m, n1, A, lda, ipiv);
    if (rc1 != 0) return 1;

    float *right = A + (size_t)n1 * (size_t)lda;
    slaswp_fast_f32(n2, right, lda, 0, n1, ipiv);
    if (strsm_left_lower_unit_rec(n1, n2, A, lda, right, lda) != 0) return 1;

    const int m2 = m - n1;
    if (ozaki_cpu_sme_neon_sgemm(
            OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS,
            m2, n2, n1, -1.0f, A + (size_t)n1, lda, right, lda,
            1.0f, right + (size_t)n1, lda) != 0) {
        return 1;
    }

    const int rc2 = sgetrf_panel_rec_guarded(m2, n2, right + (size_t)n1, lda, ipiv + n1);
    if (rc2 != 0) return 1;

    const int k2 = min_int(m2, n2);
    for (int i = 0; i < k2; ++i) {
        ipiv[n1 + i] += n1;
    }
    slaswp_fast_f32(n1, A, lda, n1, n1 + k2, ipiv);
    return 0;
}

/* ---- 4. FP32 Panel Cholesky primitives (SPOTRF leaf, STRSM right, SSYRK lower) ---- */

static void strsm_right_lower_trans_leaf_range_f32(
    size_t m_sz, int n, size_t t0, size_t t1,
    const float *inv_diag_ptr, const float *lp_ptr, float *B, size_t ldb_sz) {
    const size_t r_tile = 64u;
    const size_t n_sz = (size_t)n;
    float tmp[SME_SRIGHT_TRSM_BLOCK][64];
    for (size_t t = t0; t < t1; ++t) {
        const size_t r0 = t * r_tile;
        const size_t len = (r0 + r_tile <= m_sz) ? r_tile : (m_sz - r0);
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(tmp[j], B + j * ldb_sz + r0, len * sizeof(float));
        }
        for (int k = 0; k < n; ++k) {
            const float inv = inv_diag_ptr[k];
            const float32x4_t vinv = vdupq_n_f32(inv);
            float *tk = tmp[k];
            size_t i = 0;
            for (; i + 7u < len; i += 8u) {
                vst1q_f32(tk + i,      vmulq_f32(vld1q_f32(tk + i),      vinv));
                vst1q_f32(tk + i + 4u, vmulq_f32(vld1q_f32(tk + i + 4u), vinv));
            }
            for (; i + 3u < len; i += 4u) {
                vst1q_f32(tk + i, vmulq_f32(vld1q_f32(tk + i), vinv));
            }
            for (; i < len; ++i) tk[i] *= inv;

            const float *lk = lp_ptr + (size_t)k * n_sz;
            int j = k + 1;
            for (; j + 3 < n; j += 4) {
                const float s0 = lk[j + 0], s1 = lk[j + 1], s2 = lk[j + 2], s3 = lk[j + 3];
                const float32x4_t vs0 = vdupq_n_f32(s0);
                const float32x4_t vs1 = vdupq_n_f32(s1);
                const float32x4_t vs2 = vdupq_n_f32(s2);
                const float32x4_t vs3 = vdupq_n_f32(s3);
                float *tj0 = tmp[j + 0], *tj1 = tmp[j + 1];
                float *tj2 = tmp[j + 2], *tj3 = tmp[j + 3];
                size_t r = 0;
                for (; r + 7u < len; r += 8u) {
                    const float32x4_t tk0 = vld1q_f32(tk + r);
                    const float32x4_t tk1 = vld1q_f32(tk + r + 4u);
                    vst1q_f32(tj0 + r,      vfmsq_f32(vld1q_f32(tj0 + r),      vs0, tk0));
                    vst1q_f32(tj0 + r + 4u, vfmsq_f32(vld1q_f32(tj0 + r + 4u), vs0, tk1));
                    vst1q_f32(tj1 + r,      vfmsq_f32(vld1q_f32(tj1 + r),      vs1, tk0));
                    vst1q_f32(tj1 + r + 4u, vfmsq_f32(vld1q_f32(tj1 + r + 4u), vs1, tk1));
                    vst1q_f32(tj2 + r,      vfmsq_f32(vld1q_f32(tj2 + r),      vs2, tk0));
                    vst1q_f32(tj2 + r + 4u, vfmsq_f32(vld1q_f32(tj2 + r + 4u), vs2, tk1));
                    vst1q_f32(tj3 + r,      vfmsq_f32(vld1q_f32(tj3 + r),      vs3, tk0));
                    vst1q_f32(tj3 + r + 4u, vfmsq_f32(vld1q_f32(tj3 + r + 4u), vs3, tk1));
                }
                for (; r + 3u < len; r += 4u) {
                    const float32x4_t tk0 = vld1q_f32(tk + r);
                    vst1q_f32(tj0 + r, vfmsq_f32(vld1q_f32(tj0 + r), vs0, tk0));
                    vst1q_f32(tj1 + r, vfmsq_f32(vld1q_f32(tj1 + r), vs1, tk0));
                    vst1q_f32(tj2 + r, vfmsq_f32(vld1q_f32(tj2 + r), vs2, tk0));
                    vst1q_f32(tj3 + r, vfmsq_f32(vld1q_f32(tj3 + r), vs3, tk0));
                }
                for (; r < len; ++r) {
                    const float tv = tk[r];
                    tj0[r] -= s0 * tv; tj1[r] -= s1 * tv;
                    tj2[r] -= s2 * tv; tj3[r] -= s3 * tv;
                }
            }
            for (; j < n; ++j) {
                const float s = lk[j];
                if (s == 0.0f) continue;
                const float32x4_t vs = vdupq_n_f32(s);
                float *tj = tmp[j];
                size_t r = 0;
                for (; r + 3u < len; r += 4u) {
                    vst1q_f32(tj + r, vfmsq_f32(vld1q_f32(tj + r), vs, vld1q_f32(tk + r)));
                }
                for (; r < len; ++r) tj[r] -= s * tk[r];
            }
        }
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(B + j * ldb_sz + r0, tmp[j], len * sizeof(float));
        }
    }
}

typedef struct {
    size_t m_sz;
    int n;
    size_t ntiles;
    const float *inv_diag_ptr;
    const float *lp_ptr;
    float *B;
    size_t ldb_sz;
} strsm_right_team_ctx_t;

static void strsm_right_team_worker(int tid, int nthreads, void *opaque) {
    const strsm_right_team_ctx_t *ctx = (const strsm_right_team_ctx_t *)opaque;
    const size_t t0 = (ctx->ntiles * (size_t)tid) / (size_t)nthreads;
    const size_t t1 = (ctx->ntiles * (size_t)(tid + 1)) / (size_t)nthreads;
    if (t0 < t1) {
        strsm_right_lower_trans_leaf_range_f32(
            ctx->m_sz, ctx->n, t0, t1, ctx->inv_diag_ptr, ctx->lp_ptr, ctx->B, ctx->ldb_sz);
    }
}

static int strsm_right_lower_trans_leaf_f32(
    int m, int n, const float *L, int ldl, float *B, int ldb) {
    float inv_diag[SME_SRIGHT_TRSM_BLOCK];
    float lp[SME_SRIGHT_TRSM_BLOCK * SME_SRIGHT_TRSM_BLOCK];
    for (int k = 0; k < n; ++k) {
        const float *lk = L + (size_t)k * (size_t)ldl;
        const float dk = lk[k];
        if (!isfinite(dk) || !(dk >= SME_FP32_PIVOT_MIN && dk <= SME_FP32_PIVOT_MAX)) {
            return 1;
        }
        inv_diag[k] = 1.0f / dk;
        float *dst = lp + (size_t)k * (size_t)n;
        for (int j = k + 1; j < n; ++j) dst[j] = lk[j];
    }
    const size_t ldb_sz = (size_t)ldb;
    const size_t m_sz = (size_t)m;
    const size_t ntiles = (m_sz + 63u) / 64u;
    if (m < 512 || ntiles <= 4u) {
        strsm_right_lower_trans_leaf_range_f32(m_sz, n, 0u, ntiles, inv_diag, lp, B, ldb_sz);
        return 0;
    }
    strsm_right_team_ctx_t ctx = {m_sz, n, ntiles, inv_diag, lp, B, ldb_sz};
    fp32_panel_run_team_or_gcd(SME_ALL_TEAM_MAX, strsm_right_team_worker, &ctx);
    return 0;
}

static int strsm_right_lower_trans_rec_f32(
    int m, int n, const float *L, int ldl, float *B, int ldb) {
    if (n <= SME_SRIGHT_TRSM_BLOCK) {
        return strsm_right_lower_trans_leaf_f32(m, n, L, ldl, B, ldb);
    }
    const int n1 = split_half_aligned(n, SME_SRIGHT_TRSM_BLOCK);
    const int n2 = n - n1;
    if (strsm_right_lower_trans_rec_f32(m, n1, L, ldl, B, ldb) != 0) return 1;
    float *B2 = B + (size_t)n1 * (size_t)ldb;
    if (ozaki_cpu_sme_neon_sgemm(
            OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS,
            m, n2, n1, -1.0f, B, ldb, L + (size_t)n1, ldl, 1.0f, B2, ldb) != 0) {
        return 1;
    }
    return strsm_right_lower_trans_rec_f32(
        m, n2, L + (size_t)n1 * (size_t)ldl + (size_t)n1, ldl, B2, ldb);
}

static int spotrf_lower_leaf_guarded(int n, float *A, int lda) {
    float buf[SME_SPOTRF_LEAF][SME_SPOTRF_LEAF];
    const size_t lda_sz = (size_t)lda;
    for (int j = 0; j < n; ++j) {
        const float *col = A + (size_t)j * lda_sz;
        memcpy(&buf[j][j], col + j, (size_t)(n - j) * sizeof(float));
    }
    for (int j = 0; j < n; ++j) {
        const float diag = buf[j][j];
        if (!isfinite(diag) || !(diag >= SME_FP32_PIVOT_MIN && diag <= SME_FP32_PIVOT_MAX)) {
            return 1;
        }
        const float ljj = sqrtf(diag);
        if (!isfinite(ljj) || !(ljj >= SME_FP32_PIVOT_MIN && ljj <= SME_FP32_PIVOT_MAX)) {
            return 1;
        }
        buf[j][j] = ljj;
        const float inv = 1.0f / ljj;
        const float32x4_t vinv = vdupq_n_f32(inv);
        int i = j + 1;
        for (; i + 3 < n; i += 4) {
            vst1q_f32(&buf[j][i], vmulq_f32(vld1q_f32(&buf[j][i]), vinv));
        }
        for (; i < n; ++i) buf[j][i] *= inv;

        const float *lj = buf[j];
        for (int c = j + 1; c < n; ++c) {
            const float s = lj[c];
            if (s == 0.0f) continue;
            const float32x4_t vs = vdupq_n_f32(s);
            float *col_c = buf[c];
            int r = c;
            for (; r + 7 < n; r += 8) {
                vst1q_f32(col_c + r,     vfmsq_f32(vld1q_f32(col_c + r),     vs, vld1q_f32(lj + r)));
                vst1q_f32(col_c + r + 4, vfmsq_f32(vld1q_f32(col_c + r + 4), vs, vld1q_f32(lj + r + 4)));
            }
            for (; r + 3 < n; r += 4) {
                vst1q_f32(col_c + r, vfmsq_f32(vld1q_f32(col_c + r), vs, vld1q_f32(lj + r)));
            }
            for (; r < n; ++r) col_c[r] -= s * lj[r];
        }
    }
    for (int j = 0; j < n; ++j) {
        float *col = A + (size_t)j * lda_sz;
        memcpy(col + j, &buf[j][j], (size_t)(n - j) * sizeof(float));
    }
    return 0;
}

static void ssyrk_lower_leaf_neon(
    int n, int k, const float *A, int lda, float *C, int ldc) {
    float acc[SME_SSYRK_LEAF][SME_SSYRK_LEAF];
    for (int j = 0; j < n; ++j) {
        memset(&acc[j][j], 0, (size_t)(n - j) * sizeof(float));
    }
    const size_t lda_sz = (size_t)lda;
    const size_t n_sz = (size_t)n;
    float ab[64][SME_SSYRK_LEAF];
    for (int p0 = 0; p0 < k; p0 += 64) {
        const int kp = min_int(64, k - p0);
        for (int p = 0; p < kp; ++p) {
            memcpy(ab[p], A + (size_t)(p0 + p) * lda_sz, n_sz * sizeof(float));
        }
        int p = 0;
        for (; p + 1 < kp; p += 2) {
            const float *a0 = ab[p];
            const float *a1 = ab[p + 1];
            for (int j = 0; j < n; ++j) {
                const float32x4_t s0 = vdupq_n_f32(a0[j]);
                const float32x4_t s1 = vdupq_n_f32(a1[j]);
                float *cj = acc[j];
                int i = j;
                for (; i + 3 < n; i += 4) {
                    float32x4_t v = vld1q_f32(cj + i);
                    v = vfmaq_f32(v, s0, vld1q_f32(a0 + i));
                    v = vfmaq_f32(v, s1, vld1q_f32(a1 + i));
                    vst1q_f32(cj + i, v);
                }
                for (; i < n; ++i) {
                    cj[i] = fmaf(a1[j], a1[i], fmaf(a0[j], a0[i], cj[i]));
                }
            }
        }
        if (p < kp) {
            const float *a0 = ab[p];
            for (int j = 0; j < n; ++j) {
                const float32x4_t s0 = vdupq_n_f32(a0[j]);
                float *cj = acc[j];
                int i = j;
                for (; i + 3 < n; i += 4) {
                    vst1q_f32(cj + i, vfmaq_f32(vld1q_f32(cj + i), s0, vld1q_f32(a0 + i)));
                }
                for (; i < n; ++i) cj[i] = fmaf(a0[j], a0[i], cj[i]);
            }
        }
    }
    const size_t ldc_sz = (size_t)ldc;
    for (int j = 0; j < n; ++j) {
        float *col = C + (size_t)j * ldc_sz;
        const float *aj = acc[j];
        int i = j;
        for (; i + 3 < n; i += 4) {
            vst1q_f32(col + i, vsubq_f32(vld1q_f32(col + i), vld1q_f32(aj + i)));
        }
        for (; i < n; ++i) col[i] -= aj[i];
    }
}

typedef struct {
    int n;
    int k;
    const float *A;
    int lda;
    float *C;
    int ldc;
    size_t ndiags;
} ssyrk_diag_team_ctx_t;

static void ssyrk_diag_team_worker(int tid, int nthreads, void *opaque) {
    const ssyrk_diag_team_ctx_t *ctx = (const ssyrk_diag_team_ctx_t *)opaque;
    for (size_t d = (size_t)tid; d < ctx->ndiags; d += (size_t)nthreads) {
        const int off = (int)(d * (size_t)SME_SSYRK_LEAF);
        const int sz = min_int(SME_SSYRK_LEAF, ctx->n - off);
        ssyrk_lower_leaf_neon(sz, ctx->k, ctx->A + (size_t)off, ctx->lda,
                              ctx->C + (size_t)off * (size_t)ctx->ldc + (size_t)off, ctx->ldc);
    }
}

static int ssyrk_offdiag_rec(int n, int k, const float *A, int lda, float *C, int ldc) {
    if (n <= SME_SSYRK_LEAF) return 0;
    const int n1 = split_half_aligned(n, SME_SSYRK_LEAF);
    const int n2 = n - n1;
    if (ssyrk_offdiag_rec(n1, k, A, lda, C, ldc) != 0) return 1;
    if (ozaki_cpu_sme_neon_sgemm(
            OZAKI_CPU_COL_MAJOR, OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS,
            n2, n1, k, -1.0f, A + (size_t)n1, lda, A, lda,
            1.0f, C + (size_t)n1, ldc) != 0) {
        return 1;
    }
    return ssyrk_offdiag_rec(n2, k, A + (size_t)n1, lda,
                             C + (size_t)n1 * (size_t)ldc + (size_t)n1, ldc);
}

static int ssyrk_lower_rec(int n, int k, const float *A, int lda, float *C, int ldc) {
    if (n <= SME_SSYRK_LEAF) {
        ssyrk_lower_leaf_neon(n, k, A, lda, C, ldc);
        return 0;
    }
    const size_t ndiags = (size_t)((n + SME_SSYRK_LEAF - 1) / SME_SSYRK_LEAF);
    if (ndiags >= 2u && k >= 32) {
        ssyrk_diag_team_ctx_t ctx = {n, k, A, lda, C, ldc, ndiags};
        fp32_panel_run_team_or_gcd(SME_ALL_TEAM_MAX, ssyrk_diag_team_worker, &ctx);
    } else {
        for (size_t d = 0u; d < ndiags; ++d) {
            const int off = (int)(d * (size_t)SME_SSYRK_LEAF);
            const int sz = min_int(SME_SSYRK_LEAF, n - off);
            ssyrk_lower_leaf_neon(sz, k, A + (size_t)off, lda,
                                  C + (size_t)off * (size_t)ldc + (size_t)off, ldc);
        }
    }
    return ssyrk_offdiag_rec(n, k, A, lda, C, ldc);
}

static int spotrf_lower_rec_guarded(int n, float *A, int lda) {
    if (n <= SME_SPOTRF_LEAF) {
        return spotrf_lower_leaf_guarded(n, A, lda);
    }
    const int n1 = split_half_aligned(n, SME_SPOTRF_LEAF);
    const int n2 = n - n1;
    if (spotrf_lower_rec_guarded(n1, A, lda) != 0) return 1;
    float *A21 = A + (size_t)n1;
    if (strsm_right_lower_trans_rec_f32(n2, n1, A, lda, A21, lda) != 0) return 1;
    float *A22 = A + (size_t)n1 * (size_t)lda + (size_t)n1;
    if (ssyrk_lower_rec(n2, n1, A21, lda, A22, lda) != 0) return 1;
    return spotrf_lower_rec_guarded(n2, A22, lda);
}

/* ---- 5. Public guarded FP32 panel entry points ---- */

typedef struct {
    const double *src;
    size_t src_ld;
    float *dst;
    size_t dst_ld;
    int m;
    int n;
    double scale_down;
    atomic_int nonfinite;
    double col_max[SME_ALL_TEAM_MAX];
    double col_min_nz[SME_ALL_TEAM_MAX];
} fp64_scan_pack_ctx_t;

static void fp64_scan_pack_worker(int tid, int nthreads, void *opaque) {
    fp64_scan_pack_ctx_t *ctx = (fp64_scan_pack_ctx_t *)opaque;
    const int c0 = (ctx->n * tid) / nthreads;
    const int c1 = (ctx->n * (tid + 1)) / nthreads;
    if (c0 >= c1) {
        ctx->col_max[tid] = 0.0;
        ctx->col_min_nz[tid] = DBL_MAX;
        return;
    }
    const uint64x2_t vexp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    const float64x2_t vdbl_max = vdupq_n_f64(DBL_MAX);
    const float64x2_t vscale = vdupq_n_f64(ctx->scale_down);
    float64x2_t vmax0 = vdupq_n_f64(0.0);
    float64x2_t vmax1 = vdupq_n_f64(0.0);
    float64x2_t vmin0 = vdbl_max;
    float64x2_t vmin1 = vdbl_max;
    uint64x2_t vbad = vdupq_n_u64(0);
    double smax = 0.0;
    double smin = DBL_MAX;
    bool bad = false;

    const int m = ctx->m;
    for (int c = c0; c < c1; ++c) {
        const double *scol = ctx->src + (size_t)c * ctx->src_ld;
        float *dcol = ctx->dst + (size_t)c * ctx->dst_ld;
        int r = 0;
        for (; r + 3 < m; r += 4) {
            const float64x2_t x0 = vld1q_f64(scol + r);
            const float64x2_t x1 = vld1q_f64(scol + r + 2);
            const uint64x2_t e0 = vandq_u64(vreinterpretq_u64_f64(x0), vexp_mask);
            const uint64x2_t e1 = vandq_u64(vreinterpretq_u64_f64(x1), vexp_mask);
            vbad = vorrq_u64(vbad, vorrq_u64(vceqq_u64(e0, vexp_mask), vceqq_u64(e1, vexp_mask)));
            const float64x2_t a0 = vabsq_f64(x0);
            const float64x2_t a1 = vabsq_f64(x1);
            vmax0 = vmaxnmq_f64(vmax0, a0);
            vmax1 = vmaxnmq_f64(vmax1, a1);
            vmin0 = vminnmq_f64(vmin0, vbslq_f64(vceqzq_f64(a0), vdbl_max, a0));
            vmin1 = vminnmq_f64(vmin1, vbslq_f64(vceqzq_f64(a1), vdbl_max, a1));
            vst1q_f32(dcol + r, vcombine_f32(vcvt_f32_f64(vmulq_f64(x0, vscale)),
                                             vcvt_f32_f64(vmulq_f64(x1, vscale))));
        }
        for (; r < m; ++r) {
            const double v = scol[r];
            if (!isfinite(v)) {
                bad = true;
                dcol[r] = 0.0f;
            } else {
                const double av = fabs(v);
                if (av > smax) smax = av;
                if (av > 0.0 && av < smin) smin = av;
                dcol[r] = (float)(v * ctx->scale_down);
            }
        }
    }
    if ((vgetq_lane_u64(vbad, 0) | vgetq_lane_u64(vbad, 1)) != 0ULL) bad = true;
    const double vm = vmaxnmvq_f64(vmaxnmq_f64(vmax0, vmax1));
    const double vn = vminnmvq_f64(vminnmq_f64(vmin0, vmin1));
    if (vm > smax) smax = vm;
    if (vn < smin) smin = vn;
    ctx->col_max[tid] = smax;
    ctx->col_min_nz[tid] = smin;
    if (bad) atomic_store_explicit(&ctx->nonfinite, 1, memory_order_relaxed);
}

int ozaki_sme_neon_dgetrf_panel_fp32_guarded(
    int m, int n, double *A, int lda, int *ipiv) {
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    const int k_min = min_int(m, n);
    size_t span, pivot_bytes;
    if (!matrix_span(A, m, n, lda, &span) || !pivots_valid(ipiv, k_min, &pivot_bytes) ||
        ranges_overlap(A, span, ipiv, pivot_bytes)) {
        return -1;
    }

    size_t ld_f32 = ((size_t)m + 31u) & ~(size_t)31u;
    if (ld_f32 == 0u) ld_f32 = 32u;
    if ((ld_f32 & 255u) == 0u) ld_f32 += 32u;
    const size_t max_pack_floats = 48u * 1024u * 1024u; /* 192 MB cap (covers 16K x 3072) */
    if ((size_t)n > max_pack_floats / ld_f32) return 1;
    const size_t total_floats = ld_f32 * (size_t)n;
    const size_t double_elems = (total_floats + 1u) / 2u;

    /* O(1) strided sample to estimate exponent so we can fuse scan + scaled pack into
     * ONE pass over A (eliminating a full 200 MB FP64 DRAM read per panel!). */
    double sample_max = 0.0;
    const int nsamples = 64;
    for (int s = 0; s < nsamples; ++s) {
        const int r = (int)(((size_t)s * (size_t)m) / (size_t)nsamples);
        const int c = (int)(((size_t)s * (size_t)n) / (size_t)nsamples);
        const double v = A[(size_t)c * (size_t)lda + (size_t)r];
        if (!isfinite(v)) return 1;
        const double av = fabs(v);
        if (av > sample_max) sample_max = av;
    }

    bool borrowed_cache = false;
    double *raw_buf = acquire_leaf_scratch(double_elems, &borrowed_cache);
    if (!raw_buf) return 1;
    float *buf = (float *)raw_buf;

    double max_abs = 0.0, min_nz = DBL_MAX;
    bool fused_packed = false;
    int exp_est = 0;
    if (sample_max > 0.0) {
        (void)frexp(sample_max, &exp_est);
        if (exp_est >= -SME_FP32_MAX_ABS_EXP && exp_est <= SME_FP32_MAX_ABS_EXP) {
            const double est_down = ldexp(1.0, -exp_est);
            if (isfinite(est_down) && est_down > 0.0) {
                fp64_scan_pack_ctx_t spctx;
                memset(&spctx, 0, sizeof(spctx));
                spctx.src = A;
                spctx.src_ld = (size_t)lda;
                spctx.dst = buf;
                spctx.dst_ld = ld_f32;
                spctx.m = m;
                spctx.n = n;
                spctx.scale_down = est_down;
                atomic_init(&spctx.nonfinite, 0);
                for (int t = 0; t < SME_ALL_TEAM_MAX; ++t) {
                    spctx.col_max[t] = 0.0;
                    spctx.col_min_nz[t] = DBL_MAX;
                }
                if ((uint64_t)m * (uint64_t)n >= 65536ULL && n >= 16) {
                    fp32_panel_run_team_or_gcd(SME_ALL_TEAM_MAX, fp64_scan_pack_worker, &spctx);
                } else {
                    fp64_scan_pack_worker(0, 1, &spctx);
                }
                if (atomic_load_explicit(&spctx.nonfinite, memory_order_relaxed) != 0) {
                    release_leaf_scratch(raw_buf, borrowed_cache);
                    return 1;
                }
                for (int t = 0; t < SME_ALL_TEAM_MAX; ++t) {
                    if (spctx.col_max[t] > max_abs) max_abs = spctx.col_max[t];
                    if (spctx.col_min_nz[t] < min_nz) min_nz = spctx.col_min_nz[t];
                }
                fused_packed = true;
            }
        }
    }
    if (!fused_packed) {
        if (fp64_panel_scan(A, (size_t)lda, m, n, false, &max_abs, &min_nz) != 0) {
            release_leaf_scratch(raw_buf, borrowed_cache);
            return 1;
        }
    }
    if (!(max_abs > 0.0) || !isfinite(max_abs) || !(min_nz > 0.0) || min_nz > max_abs) {
        release_leaf_scratch(raw_buf, borrowed_cache);
        return 1;
    }
    int exp_max = 0, exp_min_nz = 0;
    (void)frexp(max_abs, &exp_max);
    (void)frexp(min_nz, &exp_min_nz);
    if (exp_max < -SME_FP32_MAX_ABS_EXP || exp_max > SME_FP32_MAX_ABS_EXP ||
        (exp_max - exp_min_nz) > SME_FP32_MAX_RANGE_BITS) {
        release_leaf_scratch(raw_buf, borrowed_cache);
        return 1;
    }

    int chosen_exp = exp_max;
    bool need_repack = true;
    if (fused_packed && exp_max >= exp_est - 16 && exp_max <= exp_est + 16) {
        chosen_exp = exp_est;
        need_repack = false;
    }
    const double scale_down = ldexp(1.0, -chosen_exp);
    const double scale_up = ldexp(1.0, chosen_exp);
    if (!isfinite(scale_down) || !isfinite(scale_up) || scale_down == 0.0 || scale_up == 0.0) {
        release_leaf_scratch(raw_buf, borrowed_cache);
        return 1;
    }

    int ipiv_stack[4096];
    int *ipiv_tmp = ipiv_stack;
    bool ipiv_heap = false;
    if (k_min > 4096) {
        ipiv_tmp = (int *)malloc((size_t)k_min * sizeof(int));
        if (!ipiv_tmp) {
            release_leaf_scratch(raw_buf, borrowed_cache);
            return 1;
        }
        ipiv_heap = true;
    }

    if (need_repack) {
        pack_f64_to_f32_ctx_t pctx = {A, (size_t)lda, buf, ld_f32, m, n, scale_down, false};
        if ((uint64_t)m * (uint64_t)n >= 65536ULL && n >= 16) {
            fp32_panel_run_team_or_gcd(SME_ALL_TEAM_MAX, pack_f64_to_f32_worker, &pctx);
        } else {
            pack_f64_to_f32_worker(0, 1, &pctx);
        }
    }

    int rc = sgetrf_panel_rec_guarded(m, n, buf, (int)ld_f32, ipiv_tmp);
    if (rc == 0) {
        check_f32_out_ctx_t cctx;
        memset(&cctx, 0, sizeof(cctx));
        cctx.buf = buf;
        cctx.ld = ld_f32;
        cctx.m = m;
        cctx.n = n;
        cctx.lower_only = false;
        atomic_init(&cctx.bad, 0);
        if ((uint64_t)m * (uint64_t)n >= 65536ULL && n >= 16) {
            fp32_panel_run_team_or_gcd(SME_ALL_TEAM_MAX, check_f32_out_worker, &cctx);
        } else {
            check_f32_out_worker(0, 1, &cctx);
        }
        float max_u_abs = 0.0f;
        for (int t = 0; t < SME_ALL_TEAM_MAX; ++t) {
            if (cctx.max_scaled_abs[t] > max_u_abs) max_u_abs = cctx.max_scaled_abs[t];
        }
        if (atomic_load_explicit(&cctx.bad, memory_order_relaxed) != 0 ||
            !isfinite((double)max_u_abs * scale_up)) {
            rc = 1;
        }
    }

    if (rc == 0) {
        unpack_f32_to_f64_ctx_t uctx = {buf, ld_f32, A, (size_t)lda, m, n, scale_up, false};
        if ((uint64_t)m * (uint64_t)n >= 65536ULL && n >= 16) {
            fp32_panel_run_team_or_gcd(SME_ALL_TEAM_MAX, unpack_f32_to_f64_worker, &uctx);
        } else {
            unpack_f32_to_f64_worker(0, 1, &uctx);
        }
        memcpy(ipiv, ipiv_tmp, (size_t)k_min * sizeof(int));
    }

    if (ipiv_heap) free(ipiv_tmp);
    release_leaf_scratch(raw_buf, borrowed_cache);
    return rc == 0 ? 0 : 1;
}

int ozaki_sme_neon_dpotrf_panel_fp32_guarded(int n, double *A, int lda) {
    if (n < 0) return -1;
    if (n == 0) return 0;
    size_t span;
    if (!matrix_span(A, n, n, lda, &span)) return -1;

    double max_abs = 0.0, min_nz = DBL_MAX;
    if (fp64_panel_scan(A, (size_t)lda, n, n, true, &max_abs, &min_nz) != 0) {
        return 1;
    }
    if (!(max_abs > 0.0) || !isfinite(max_abs) || !(min_nz > 0.0) || min_nz > max_abs) {
        return 1;
    }
    int exp_max = 0, exp_min_nz = 0;
    (void)frexp(max_abs, &exp_max);
    (void)frexp(min_nz, &exp_min_nz);
    if (exp_max < -SME_FP32_MAX_ABS_EXP || exp_max > SME_FP32_MAX_ABS_EXP ||
        (exp_max - exp_min_nz) > SME_FP32_MAX_RANGE_BITS) {
        return 1;
    }
    const int k_half = (exp_max >= 0) ? (exp_max / 2) : -((-exp_max + 1) / 2);
    const double scale_down = ldexp(1.0, -2 * k_half);
    const double scale_up_l = ldexp(1.0, k_half);
    if (!isfinite(scale_down) || !isfinite(scale_up_l) ||
        scale_down == 0.0 || scale_up_l == 0.0) {
        return 1;
    }

    size_t ld_f32 = ((size_t)n + 31u) & ~(size_t)31u;
    if (ld_f32 == 0u) ld_f32 = 32u;
    if ((ld_f32 & 255u) == 0u) ld_f32 += 32u;
    const size_t max_pack_floats = 48u * 1024u * 1024u;
    if ((size_t)n > max_pack_floats / ld_f32) return 1;
    const size_t total_floats = ld_f32 * (size_t)n;
    const size_t double_elems = (total_floats + 1u) / 2u;

    bool borrowed_cache = false;
    double *raw_buf = acquire_leaf_scratch(double_elems, &borrowed_cache);
    if (!raw_buf) return 1;
    float *buf = (float *)raw_buf;

    pack_f64_to_f32_ctx_t pctx = {A, (size_t)lda, buf, ld_f32, n, n, scale_down, true};
    if ((uint64_t)n * (uint64_t)n >= 65536ULL && n >= 16) {
        fp32_panel_run_team_or_gcd(SME_ALL_TEAM_MAX, pack_f64_to_f32_worker, &pctx);
    } else {
        pack_f64_to_f32_worker(0, 1, &pctx);
    }

    int rc = spotrf_lower_rec_guarded(n, buf, (int)ld_f32);
    if (rc == 0) {
        check_f32_out_ctx_t cctx;
        memset(&cctx, 0, sizeof(cctx));
        cctx.buf = buf;
        cctx.ld = ld_f32;
        cctx.m = n;
        cctx.n = n;
        cctx.lower_only = true;
        atomic_init(&cctx.bad, 0);
        if ((uint64_t)n * (uint64_t)n >= 65536ULL && n >= 16) {
            fp32_panel_run_team_or_gcd(SME_ALL_TEAM_MAX, check_f32_out_worker, &cctx);
        } else {
            check_f32_out_worker(0, 1, &cctx);
        }
        float max_l_abs = 0.0f;
        for (int t = 0; t < SME_ALL_TEAM_MAX; ++t) {
            if (cctx.max_scaled_abs[t] > max_l_abs) max_l_abs = cctx.max_scaled_abs[t];
        }
        if (atomic_load_explicit(&cctx.bad, memory_order_relaxed) != 0 ||
            !isfinite((double)max_l_abs * scale_up_l)) {
            rc = 1;
        }
    }

    if (rc == 0) {
        unpack_f32_to_f64_ctx_t uctx = {buf, ld_f32, A, (size_t)lda, n, n, scale_up_l, true};
        if ((uint64_t)n * (uint64_t)n >= 65536ULL && n >= 16) {
            fp32_panel_run_team_or_gcd(SME_ALL_TEAM_MAX, unpack_f32_to_f64_worker, &uctx);
        } else {
            unpack_f32_to_f64_worker(0, 1, &uctx);
        }
    }

    release_leaf_scratch(raw_buf, borrowed_cache);
    return rc == 0 ? 0 : 1;
}

#else

int ozaki_sme_neon_dgetrf_panel_fp32_guarded(
    int m, int n, double *A, int lda, int *ipiv) {
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    const int k_min = min_int(m, n);
    size_t span, pivot_bytes;
    if (!matrix_span(A, m, n, lda, &span) || !pivots_valid(ipiv, k_min, &pivot_bytes) ||
        ranges_overlap(A, span, ipiv, pivot_bytes)) {
        return -1;
    }
    return 1;
}

int ozaki_sme_neon_dpotrf_panel_fp32_guarded(int n, double *A, int lda) {
    if (n < 0) return -1;
    if (n == 0) return 0;
    size_t span;
    if (!matrix_span(A, n, n, lda, &span)) return -1;
    return 1;
}

#endif
