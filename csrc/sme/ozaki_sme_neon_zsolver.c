#include "ozaki_zsolver.h"
#include "ozaki_sme_internal.h"
#include "../ozaki_cpu_threads.h"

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
#include <sys/sysctl.h>
#include <unistd.h>
#define OZAKI_ZSME_HAVE_GCD_NEON 1
#else
#define OZAKI_ZSME_HAVE_GCD_NEON 0
#endif

#pragma STDC FP_CONTRACT OFF

enum {
    ZSME_RIGHT_TRSM_BLOCK  = 64,
    ZSME_LEFT_TRSM_BLOCK   = 64,
    ZSME_LEFT_TRSM_SLAB    = 16384,
    ZSME_GETRF_PANEL_BLOCK = 32,
    ZSME_HERK_LEAF         = 64,
    ZSME_HERK_DIRECT_MAX   = 2048,
    ZSME_POTRF_LEAF        = 64,
    ZSME_PANEL_TEAM_MAX    = 6,
    ZSME_ALL_TEAM_MAX      = 18
};

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    _Alignas(128) atomic_int count;
    _Alignas(128) atomic_int sense;
    int nthreads;
} zsme_team_barrier_t;

static inline void zsme_team_barrier_init(zsme_team_barrier_t *b, int nthreads) {
    atomic_init(&b->count, 0);
    atomic_init(&b->sense, 0);
    b->nthreads = nthreads;
}

static inline void zsme_team_barrier_wait(zsme_team_barrier_t *b, int *local_sense) {
    const int target = !(*local_sense);
    *local_sense = target;
    if (atomic_fetch_add_explicit(&b->count, 1, memory_order_acq_rel) + 1 == b->nthreads) {
        atomic_store_explicit(&b->count, 0, memory_order_relaxed);
        atomic_store_explicit(&b->sense, target, memory_order_release);
    } else {
        unsigned spins = 0;
        while (atomic_load_explicit(&b->sense, memory_order_acquire) != target) {
            if (++spins < 4096u) {
                __asm__ volatile("yield" ::: "memory");
            } else if (spins < 32768u) {
                sched_yield();
            } else {
                usleep(50);
            }
        }
    }
}

static inline void zsme_team_barrier_wait_n(zsme_team_barrier_t *b, int *local_sense, int nthreads) {
    if (nthreads <= 1) return;
    const int target = !(*local_sense);
    *local_sense = target;
    if (atomic_fetch_add_explicit(&b->count, 1, memory_order_acq_rel) + 1 == nthreads) {
        atomic_store_explicit(&b->count, 0, memory_order_relaxed);
        atomic_store_explicit(&b->sense, target, memory_order_release);
    } else {
        unsigned spins = 0;
        while (atomic_load_explicit(&b->sense, memory_order_acquire) != target) {
            if (++spins < 4096u) {
                __asm__ volatile("yield" ::: "memory");
            } else if (spins < 32768u) {
                sched_yield();
            } else {
                usleep(50);
            }
        }
    }
}
#endif

static inline int z_min_int(int a, int b) { return a < b ? a : b; }
static inline size_t z_min_sz(size_t a, size_t b) { return a < b ? a : b; }

static inline int z_split_half_aligned(int n, int align) {
    int half = ((n / 2 + align / 2) / align) * align;
    if (half <= 0 || half >= n) half = n / 2;
    return half;
}

static inline ozaki_complex64_t z_mul(ozaki_complex64_t a, ozaki_complex64_t b) {
    return (ozaki_complex64_t){
        a.re * b.re - a.im * b.im,
        a.re * b.im + a.im * b.re
    };
}

static inline ozaki_complex64_t z_conj(ozaki_complex64_t a) {
    return (ozaki_complex64_t){a.re, -a.im};
}

/* Overflow-safe Smith's complex division a / b. */
static inline ozaki_complex64_t z_div(ozaki_complex64_t a, ozaki_complex64_t b) {
    const double ar = a.re, ai = a.im, br = b.re, bi = b.im;
    if (fabs(br) >= fabs(bi)) {
        const double r = bi / br;
        const double d = br + bi * r;
        return (ozaki_complex64_t){(ar + ai * r) / d, (ai - ar * r) / d};
    } else {
        const double r = br / bi;
        const double d = bi + br * r;
        return (ozaki_complex64_t){(ar * r + ai) / d, (ai * r - ar) / d};
    }
}

static inline double z_abs1(ozaki_complex64_t z) {
    return fabs(z.re) + fabs(z.im);
}

/* ============================================================================
 * Validation & Overlap Helpers
 * ============================================================================ */

static bool z_matrix_span(const ozaki_complex64_t *a, int rows, int cols, int ld, size_t *bytes) {
    if (!a || rows <= 0 || cols <= 0 || ld < rows) return false;
    const size_t max_elems = SIZE_MAX / sizeof(ozaki_complex64_t);
    if ((size_t)rows > max_elems ||
        (size_t)(cols - 1) > (max_elems - (size_t)rows) / (size_t)ld) {
        return false;
    }
    *bytes = ((size_t)(cols - 1) * (size_t)ld + (size_t)rows) * sizeof(ozaki_complex64_t);
    return *bytes <= UINTPTR_MAX - (uintptr_t)a;
}

static bool z_pivots_valid(const int *ipiv, int count, size_t *bytes) {
    if (!ipiv || count <= 0 || (size_t)count > SIZE_MAX / sizeof(int)) return false;
    *bytes = (size_t)count * sizeof(int);
    return *bytes <= UINTPTR_MAX - (uintptr_t)ipiv;
}

static bool z_ranges_overlap(const void *a, size_t bytes_a, const void *b, size_t bytes_b) {
    uintptr_t aa = (uintptr_t)a, bb = (uintptr_t)b;
    return aa < bb + bytes_b && bb < aa + bytes_a;
}

static bool z_matrices_disjoint_colmajor(
    const ozaki_complex64_t *a, int rows_a, int cols_a, int lda,
    const ozaki_complex64_t *b, int rows_b, int cols_b, int ldb) {
    size_t span_a, span_b;
    if (!z_matrix_span(a, rows_a, cols_a, lda, &span_a) ||
        !z_matrix_span(b, rows_b, cols_b, ldb, &span_b)) {
        return false;
    }
    if (!z_ranges_overlap(a, span_a, b, span_b)) return true;

    uintptr_t addr_a = (uintptr_t)a, addr_b = (uintptr_t)b;
    const size_t bytes_a = (size_t)rows_a * sizeof(ozaki_complex64_t);
    const size_t bytes_b = (size_t)rows_b * sizeof(ozaki_complex64_t);
    int col_a = 0, col_b = 0;
    for (;;) {
        if (addr_a + bytes_a <= addr_b) {
            if (++col_a == cols_a) return true;
            addr_a += (size_t)lda * sizeof(ozaki_complex64_t);
        } else if (addr_b + bytes_b <= addr_a) {
            if (++col_b == cols_b) return true;
            addr_b += (size_t)ldb * sizeof(ozaki_complex64_t);
        } else {
            return false;
        }
    }
}

/* ============================================================================
 * Fork-Safe Reusable Scratch Buffers (Eliminates macOS VM Page-Fault Storms)
 * ============================================================================ */

#if OZAKI_ZSME_HAVE_GCD_NEON
static pid_t g_zscratch_pid;
static pthread_mutex_t g_zgemm_scratch_mutex = PTHREAD_MUTEX_INITIALIZER;
static double *g_zgemm_scratch_buf = NULL;
static size_t g_zgemm_scratch_cap = 0;
static bool g_zgemm_scratch_atexit = false;

static pthread_mutex_t g_zpanel_scratch_mutex = PTHREAD_MUTEX_INITIALIZER;
static ozaki_complex64_t *g_zpanel_scratch_buf = NULL;
static size_t g_zpanel_scratch_cap = 0;
static bool g_zpanel_scratch_atexit = false;

__attribute__((constructor))
static void z_init_scratch_pid(void) {
    g_zscratch_pid = getpid();
}

static void z_cleanup_gemm_scratch(void) {
    if (getpid() != g_zscratch_pid) return;
    pthread_mutex_lock(&g_zgemm_scratch_mutex);
    free(g_zgemm_scratch_buf);
    g_zgemm_scratch_buf = NULL;
    g_zgemm_scratch_cap = 0;
    pthread_mutex_unlock(&g_zgemm_scratch_mutex);
}

static void z_cleanup_panel_scratch(void) {
    if (getpid() != g_zscratch_pid) return;
    pthread_mutex_lock(&g_zpanel_scratch_mutex);
    free(g_zpanel_scratch_buf);
    g_zpanel_scratch_buf = NULL;
    g_zpanel_scratch_cap = 0;
    pthread_mutex_unlock(&g_zpanel_scratch_mutex);
}

static double *z_acquire_gemm_scratch(size_t doubles, bool *borrowed) {
    *borrowed = false;
    if (doubles == 0 || doubles > SIZE_MAX / sizeof(double)) return NULL;
    if (getpid() == g_zscratch_pid &&
        pthread_mutex_trylock(&g_zgemm_scratch_mutex) == 0) {
        if (!g_zgemm_scratch_atexit) {
            g_zgemm_scratch_atexit = (atexit(z_cleanup_gemm_scratch) == 0);
        }
        if (g_zgemm_scratch_atexit) {
            if (doubles > g_zgemm_scratch_cap) {
                void *grown = NULL;
                if (posix_memalign(&grown, 64, doubles * sizeof(double)) == 0 && grown) {
                    free(g_zgemm_scratch_buf);
                    g_zgemm_scratch_buf = (double *)grown;
                    g_zgemm_scratch_cap = doubles;
                }
            }
            if (g_zgemm_scratch_buf && doubles <= g_zgemm_scratch_cap) {
                *borrowed = true;
                return g_zgemm_scratch_buf;
            }
        }
        pthread_mutex_unlock(&g_zgemm_scratch_mutex);
    }
    void *raw = NULL;
    if (posix_memalign(&raw, 64, doubles * sizeof(double)) != 0) return NULL;
    return (double *)raw;
}

static void z_release_gemm_scratch(double *buf, bool borrowed) {
    if (borrowed) {
        pthread_mutex_unlock(&g_zgemm_scratch_mutex);
    } else {
        free(buf);
    }
}

static ozaki_complex64_t *z_acquire_panel_scratch(size_t elems, bool *borrowed) {
    *borrowed = false;
    if (elems == 0 || elems > SIZE_MAX / sizeof(ozaki_complex64_t)) return NULL;
    if (getpid() == g_zscratch_pid &&
        pthread_mutex_trylock(&g_zpanel_scratch_mutex) == 0) {
        if (!g_zpanel_scratch_atexit) {
            g_zpanel_scratch_atexit = (atexit(z_cleanup_panel_scratch) == 0);
        }
        if (g_zpanel_scratch_atexit) {
            if (elems > g_zpanel_scratch_cap) {
                void *grown = NULL;
                if (posix_memalign(&grown, 64, elems * sizeof(ozaki_complex64_t)) == 0 && grown) {
                    free(g_zpanel_scratch_buf);
                    g_zpanel_scratch_buf = (ozaki_complex64_t *)grown;
                    g_zpanel_scratch_cap = elems;
                }
            }
            if (g_zpanel_scratch_buf && elems <= g_zpanel_scratch_cap) {
                *borrowed = true;
                return g_zpanel_scratch_buf;
            }
        }
        pthread_mutex_unlock(&g_zpanel_scratch_mutex);
    }
    void *raw = NULL;
    if (posix_memalign(&raw, 64, elems * sizeof(ozaki_complex64_t)) != 0) return NULL;
    return (ozaki_complex64_t *)raw;
}

static void z_release_panel_scratch(ozaki_complex64_t *buf, bool borrowed) {
    if (borrowed) {
        pthread_mutex_unlock(&g_zpanel_scratch_mutex);
    } else {
        free(buf);
    }
}
#else
static double *z_acquire_gemm_scratch(size_t doubles, bool *borrowed) {
    *borrowed = false;
    if (doubles == 0 || doubles > SIZE_MAX / sizeof(double)) return NULL;
    return (double *)malloc(doubles * sizeof(double));
}
static void z_release_gemm_scratch(double *buf, bool borrowed) {
    (void)borrowed;
    free(buf);
}
static ozaki_complex64_t *z_acquire_panel_scratch(size_t elems, bool *borrowed) {
    *borrowed = false;
    if (elems == 0 || elems > SIZE_MAX / sizeof(ozaki_complex64_t)) return NULL;
    return (ozaki_complex64_t *)malloc(elems * sizeof(ozaki_complex64_t));
}
static void z_release_panel_scratch(ozaki_complex64_t *buf, bool borrowed) {
    (void)borrowed;
    free(buf);
}
#endif

/* ============================================================================
 * Fast Real Sub-DGEMM Dispatch (SME/NEON on M5+, GCD+NEON Fallback on M1-M4)
 * Supports all ColMajor (NO_TRANS / TRANS) combinations with zero OpenBLAS
 * and zero Accelerate linkage.
 * ============================================================================ */

#if OZAKI_ZSME_HAVE_GCD_NEON
static void neon_dgemm_colmajor_block(
    int trans_a, int trans_b, int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc,
    int j0, int j1) {
    const size_t lda_sz = (size_t)lda;
    const size_t ldb_sz = (size_t)ldb;
    const size_t ldc_sz = (size_t)ldc;

    for (int j = j0; j < j1; ++j) {
        double *cj = C + (size_t)j * ldc_sz;
        if (beta == 0.0) {
            memset(cj, 0, (size_t)M * sizeof(double));
        } else if (beta != 1.0) {
            const float64x2_t vb = vdupq_n_f64(beta);
            int i = 0;
            for (; i + 1 < M; i += 2) {
                vst1q_f64(cj + i, vmulq_f64(vld1q_f64(cj + i), vb));
            }
            if (i < M) cj[i] *= beta;
        }
    }

    const bool a_nt = (trans_a == OZAKI_CPU_NO_TRANS);
    const bool b_nt = (trans_b == OZAKI_CPU_NO_TRANS);
    const int KB = 64;
    const int MB = 64;

    if (a_nt) {
        for (int k0 = 0; k0 < K; k0 += KB) {
            const int ke = z_min_int(k0 + KB, K);
            for (int i0 = 0; i0 < M; i0 += MB) {
                const int ie = z_min_int(i0 + MB, M);
                int j = j0;
                for (; j + 3 < j1; j += 4) {
                    double *c0 = C + (size_t)(j + 0) * ldc_sz;
                    double *c1 = C + (size_t)(j + 1) * ldc_sz;
                    double *c2 = C + (size_t)(j + 2) * ldc_sz;
                    double *c3 = C + (size_t)(j + 3) * ldc_sz;
                    double bv0[64], bv1[64], bv2[64], bv3[64];
                    const int kl = ke - k0;
                    if (b_nt) {
                        const double *b0 = B + (size_t)(j + 0) * ldb_sz + k0;
                        const double *b1 = B + (size_t)(j + 1) * ldb_sz + k0;
                        const double *b2 = B + (size_t)(j + 2) * ldb_sz + k0;
                        const double *b3 = B + (size_t)(j + 3) * ldb_sz + k0;
                        for (int p = 0; p < kl; ++p) {
                            bv0[p] = alpha * b0[p];
                            bv1[p] = alpha * b1[p];
                            bv2[p] = alpha * b2[p];
                            bv3[p] = alpha * b3[p];
                        }
                    } else {
                        for (int p = 0; p < kl; ++p) {
                            const double *bk = B + (size_t)(k0 + p) * ldb_sz + j;
                            bv0[p] = alpha * bk[0];
                            bv1[p] = alpha * bk[1];
                            bv2[p] = alpha * bk[2];
                            bv3[p] = alpha * bk[3];
                        }
                    }
                    int i = i0;
                    for (; i + 3 < ie; i += 4) {
                        float64x2_t acc00 = vld1q_f64(c0 + i);
                        float64x2_t acc01 = vld1q_f64(c0 + i + 2);
                        float64x2_t acc10 = vld1q_f64(c1 + i);
                        float64x2_t acc11 = vld1q_f64(c1 + i + 2);
                        float64x2_t acc20 = vld1q_f64(c2 + i);
                        float64x2_t acc21 = vld1q_f64(c2 + i + 2);
                        float64x2_t acc30 = vld1q_f64(c3 + i);
                        float64x2_t acc31 = vld1q_f64(c3 + i + 2);
                        for (int p = 0; p < kl; ++p) {
                            const double *ak = A + (size_t)(k0 + p) * lda_sz + i;
                            const float64x2_t a0 = vld1q_f64(ak);
                            const float64x2_t a1 = vld1q_f64(ak + 2);
                            const float64x2_t s0 = vdupq_n_f64(bv0[p]);
                            const float64x2_t s1 = vdupq_n_f64(bv1[p]);
                            const float64x2_t s2 = vdupq_n_f64(bv2[p]);
                            const float64x2_t s3 = vdupq_n_f64(bv3[p]);
                            acc00 = vfmaq_f64(acc00, a0, s0);
                            acc01 = vfmaq_f64(acc01, a1, s0);
                            acc10 = vfmaq_f64(acc10, a0, s1);
                            acc11 = vfmaq_f64(acc11, a1, s1);
                            acc20 = vfmaq_f64(acc20, a0, s2);
                            acc21 = vfmaq_f64(acc21, a1, s2);
                            acc30 = vfmaq_f64(acc30, a0, s3);
                            acc31 = vfmaq_f64(acc31, a1, s3);
                        }
                        vst1q_f64(c0 + i, acc00);
                        vst1q_f64(c0 + i + 2, acc01);
                        vst1q_f64(c1 + i, acc10);
                        vst1q_f64(c1 + i + 2, acc11);
                        vst1q_f64(c2 + i, acc20);
                        vst1q_f64(c2 + i + 2, acc21);
                        vst1q_f64(c3 + i, acc30);
                        vst1q_f64(c3 + i + 2, acc31);
                    }
                    for (; i < ie; ++i) {
                        double v0 = c0[i], v1 = c1[i], v2 = c2[i], v3 = c3[i];
                        for (int p = 0; p < kl; ++p) {
                            const double av = A[(size_t)(k0 + p) * lda_sz + (size_t)i];
                            v0 += av * bv0[p];
                            v1 += av * bv1[p];
                            v2 += av * bv2[p];
                            v3 += av * bv3[p];
                        }
                        c0[i] = v0; c1[i] = v1; c2[i] = v2; c3[i] = v3;
                    }
                }
                for (; j < j1; ++j) {
                    double *cj = C + (size_t)j * ldc_sz;
                    for (int k = k0; k < ke; ++k) {
                        const double bval = b_nt
                            ? B[(size_t)j * ldb_sz + (size_t)k]
                            : B[(size_t)k * ldb_sz + (size_t)j];
                        const double s = alpha * bval;
                        const float64x2_t vs = vdupq_n_f64(s);
                        const double *ak = A + (size_t)k * lda_sz;
                        int i = i0;
                        for (; i + 1 < ie; i += 2) {
                            vst1q_f64(cj + i, vfmaq_f64(vld1q_f64(cj + i), vld1q_f64(ak + i), vs));
                        }
                        if (i < ie) cj[i] += ak[i] * s;
                    }
                }
            }
        }
    } else {
        /* A is transposed (physical K x M ColMajor => A_col i has length K contiguous). */
        for (int j = j0; j < j1; ++j) {
            double *cj = C + (size_t)j * ldc_sz;
            if (b_nt) {
                const double *bj = B + (size_t)j * ldb_sz;
                for (int i = 0; i < M; ++i) {
                    const double *ai = A + (size_t)i * lda_sz;
                    float64x2_t s0 = vdupq_n_f64(0.0);
                    float64x2_t s1 = vdupq_n_f64(0.0);
                    int k = 0;
                    for (; k + 3 < K; k += 4) {
                        s0 = vfmaq_f64(s0, vld1q_f64(ai + k), vld1q_f64(bj + k));
                        s1 = vfmaq_f64(s1, vld1q_f64(ai + k + 2), vld1q_f64(bj + k + 2));
                    }
                    double sum = vaddvq_f64(vaddq_f64(s0, s1));
                    for (; k < K; ++k) sum += ai[k] * bj[k];
                    cj[i] += alpha * sum;
                }
            } else {
                for (int i = 0; i < M; ++i) {
                    const double *ai = A + (size_t)i * lda_sz;
                    double sum = 0.0;
                    for (int k = 0; k < K; ++k) {
                        sum += ai[k] * B[(size_t)k * ldb_sz + (size_t)j];
                    }
                    cj[i] += alpha * sum;
                }
            }
        }
    }
    (void)N;
}
#endif

static int real_dgemm_colmajor(
    int trans_a, int trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc) {
    if (M <= 0 || N <= 0) return 0;
    if (M >= 16 && N >= 16 && K >= 16 && ozaki_cpu_sme_neon_available()) {
        if (ozaki_cpu_sme_neon_dgemm(
                OZAKI_CPU_COL_MAJOR, trans_a, trans_b,
                M, N, K, alpha, A, lda, B, ldb, beta, C, ldc) == 0) {
            return 0;
        }
    }
#if OZAKI_ZSME_HAVE_GCD_NEON
    const uint64_t flops = 2ULL * (uint64_t)M * (uint64_t)N * (uint64_t)K;
    if (flops >= 262144ULL && N >= 16) {
        const int chunk = (N >= 256) ? 16 : 8;
        const size_t nchunks = (size_t)((N + chunk - 1) / chunk);
        ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
            const int j0 = (int)(ch * (size_t)chunk);
            const int j1 = z_min_int(j0 + chunk, N);
            neon_dgemm_colmajor_block(
                trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, j0, j1);
        });
        return 0;
    }
    neon_dgemm_colmajor_block(
        trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, 0, N);
    return 0;
#else
    return ozaki_cpu_neon_dgemm(
        OZAKI_CPU_COL_MAJOR, trans_a, trans_b,
        M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
#endif
}

/* ============================================================================
 * Zero-Stride-Thrash Planar Deinterleave (Always Reads Along Stride-1!)
 *
 * Copies physical (inner x outer) matrix with leading dimension `ld`
 * (stride-1 along `inner`, stride-`ld` along `outer`) into tight ColMajor
 * planar buffers out_re[inner * outer], out_im[inner * outer], and optionally
 * fused out_sum[inner * outer] = out_re + out_im in a single cache-hot pass!
 * ============================================================================ */

#if OZAKI_ZSME_HAVE_GCD_NEON
static void deinterleave_contiguous_range(
    size_t o0, size_t o1, size_t in_sz, size_t ld_sz, size_t pld_sz,
    const ozaki_complex64_t *src, double im_sign,
    double *out_re, double *out_im, double *out_sum_opt,
    double *out_mre, double *out_mim, unsigned char *out_fin) {
    const float64x2_t vsign = vdupq_n_f64(im_sign);
    const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    float64x2_t vmax_r = vdupq_n_f64(0.0);
    float64x2_t vmax_i = vdupq_n_f64(0.0);
    uint64x2_t bad = vdupq_n_u64(0ULL);
    double mre = 0.0, mim = 0.0;
    bool fin = true;
    for (size_t o = o0; o < o1; ++o) {
        const ozaki_complex64_t *sc = src + o * ld_sz;
        double *dr = out_re + o * pld_sz;
        double *di = out_im + o * pld_sz;
        double *ds = out_sum_opt ? (out_sum_opt + o * pld_sz) : NULL;
        size_t i = 0;
        for (; i + 1u < in_sz; i += 2u) {
            const float64x2x2_t z = vld2q_f64((const double *)(sc + i));
            const float64x2_t vr = z.val[0];
            const float64x2_t vi = vmulq_f64(z.val[1], vsign);
            vst1q_f64(dr + i, vr);
            vst1q_f64(di + i, vi);
            if (ds) vst1q_f64(ds + i, vaddq_f64(vr, vi));
            vmax_r = vmaxnmq_f64(vmax_r, vabsq_f64(vr));
            vmax_i = vmaxnmq_f64(vmax_i, vabsq_f64(vi));
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(vr), exp_mask), exp_mask));
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(vi), exp_mask), exp_mask));
        }
        if (i < in_sz) {
            const double r = sc[i].re;
            const double im = sc[i].im * im_sign;
            dr[i] = r;
            di[i] = im;
            if (ds) ds[i] = r + im;
            if (!isfinite(r) || !isfinite(im)) fin = false;
            const double ar = fabs(r), ai = fabs(im);
            if (ar > mre) mre = ar;
            if (ai > mim) mim = ai;
        }
    }
    if ((vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1)) != 0ULL) fin = false;
    const double lr = vmaxnmvq_f64(vmax_r);
    const double li = vmaxnmvq_f64(vmax_i);
    if (lr > mre) mre = lr;
    if (li > mim) mim = li;
    *out_mre = mre;
    *out_mim = mim;
    *out_fin = fin ? 1u : 0u;
}

typedef struct {
    size_t in_sz, out_sz, ld_sz, pld_sz;
    const ozaki_complex64_t *src;
    double im_sign;
    double *out_re, *out_im, *out_sum_opt;
    double mre[ZSME_ALL_TEAM_MAX];
    double mim[ZSME_ALL_TEAM_MAX];
    unsigned char fin[ZSME_ALL_TEAM_MAX];
} zdeint_team_ctx_t;

static void zdeint_team_worker(int tid, int nthreads, void *opaque) {
    zdeint_team_ctx_t *ctx = (zdeint_team_ctx_t *)opaque;
    const size_t o0 = (ctx->out_sz * (size_t)tid) / (size_t)nthreads;
    const size_t o1 = (ctx->out_sz * (size_t)(tid + 1)) / (size_t)nthreads;
    if (o0 < o1) {
        deinterleave_contiguous_range(
            o0, o1, ctx->in_sz, ctx->ld_sz, ctx->pld_sz, ctx->src, ctx->im_sign,
            ctx->out_re, ctx->out_im, ctx->out_sum_opt,
            &ctx->mre[tid], &ctx->mim[tid], &ctx->fin[tid]);
    } else {
        ctx->mre[tid] = 0.0;
        ctx->mim[tid] = 0.0;
        ctx->fin[tid] = 1u;
    }
}

typedef struct {
    size_t in_sz, out_sz, ld_sz, pld_sz;
    const double *in_re, *in_im;
    ozaki_complex64_t *dst;
} zreint_team_ctx_t;

static void reinterleave_contiguous_range(
    size_t o0, size_t o1, size_t in_sz, size_t ld_sz, size_t pld_sz,
    const double *in_re, const double *in_im, ozaki_complex64_t *dst) {
    for (size_t o = o0; o < o1; ++o) {
        const double *sr = in_re + o * pld_sz;
        const double *si = in_im + o * pld_sz;
        ozaki_complex64_t *dc = dst + o * ld_sz;
        size_t i = 0;
        for (; i + 1u < in_sz; i += 2u) {
            float64x2x2_t z;
            z.val[0] = vld1q_f64(sr + i);
            z.val[1] = vld1q_f64(si + i);
            vst2q_f64((double *)(dc + i), z);
        }
        if (i < in_sz) {
            dc[i].re = sr[i];
            dc[i].im = si[i];
        }
    }
}

static void zreint_team_worker(int tid, int nthreads, void *opaque) {
    const zreint_team_ctx_t *ctx = (const zreint_team_ctx_t *)opaque;
    const size_t o0 = (ctx->out_sz * (size_t)tid) / (size_t)nthreads;
    const size_t o1 = (ctx->out_sz * (size_t)(tid + 1)) / (size_t)nthreads;
    if (o0 < o1) {
        reinterleave_contiguous_range(
            o0, o1, ctx->in_sz, ctx->ld_sz, ctx->pld_sz, ctx->in_re, ctx->in_im, ctx->dst);
    }
}
#endif

static void reinterleave_strided_planar(
    int inner, int outer, const double *in_re, const double *in_im, int planar_ld,
    ozaki_complex64_t *dst, int ld) {
    const size_t in_sz = (size_t)inner;
    const size_t out_sz = (size_t)outer;
    const size_t ld_sz = (size_t)ld;
    const size_t pld_sz = (size_t)planar_ld;
#if OZAKI_ZSME_HAVE_GCD_NEON
    if (in_sz * out_sz >= 65536u && out_sz >= 16u) {
        zreint_team_ctx_t ctx = {in_sz, out_sz, ld_sz, pld_sz, in_re, in_im, dst};
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, zreint_team_worker, &ctx) == 0) {
            return;
        }
        size_t chunk = (out_sz + 7u) / 8u;
        if (chunk < 16u) chunk = 16u;
        const size_t nchunks = (out_sz + chunk - 1u) / chunk;
        ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
            const size_t o0 = ch * chunk;
            const size_t o1 = z_min_sz(o0 + chunk, out_sz);
            reinterleave_contiguous_range(o0, o1, in_sz, ld_sz, pld_sz, in_re, in_im, dst);
        });
        return;
    }
    reinterleave_contiguous_range(0u, out_sz, in_sz, ld_sz, pld_sz, in_re, in_im, dst);
    return;
#else
    for (size_t o = 0; o < out_sz; ++o) {
        const double *sr = in_re + o * pld_sz;
        const double *si = in_im + o * pld_sz;
        ozaki_complex64_t *dc = dst + o * ld_sz;
        for (size_t i = 0; i < in_sz; ++i) {
            dc[i].re = sr[i];
            dc[i].im = si[i];
        }
    }
#endif
}

static void deinterleave_strided_planar(
    int inner, int outer,
    const ozaki_complex64_t *src, int ld, bool conj,
    double *out_re, double *out_im, double *out_sum_opt, int planar_ld,
    double *out_max_re, double *out_max_im, bool *out_all_finite) {
    const double im_sign = conj ? -1.0 : 1.0;
    const size_t in_sz = (size_t)inner;
    const size_t out_sz = (size_t)outer;
    const size_t ld_sz = (size_t)ld;
    const size_t pld_sz = (size_t)planar_ld;

#if OZAKI_ZSME_HAVE_GCD_NEON
    if (in_sz * out_sz >= 65536u && out_sz >= 16u) {
        zdeint_team_ctx_t ctx;
        ctx.in_sz = in_sz; ctx.out_sz = out_sz; ctx.ld_sz = ld_sz; ctx.pld_sz = pld_sz;
        ctx.src = src; ctx.im_sign = im_sign;
        ctx.out_re = out_re; ctx.out_im = out_im; ctx.out_sum_opt = out_sum_opt;
        for (int t = 0; t < ZSME_ALL_TEAM_MAX; ++t) {
            ctx.mre[t] = 0.0; ctx.mim[t] = 0.0; ctx.fin[t] = 1u;
        }
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, zdeint_team_worker, &ctx) == 0) {
            double mre = 0.0, mim = 0.0;
            bool fin = true;
            for (int t = 0; t < ZSME_ALL_TEAM_MAX; ++t) {
                if (ctx.mre[t] > mre) mre = ctx.mre[t];
                if (ctx.mim[t] > mim) mim = ctx.mim[t];
                if (!ctx.fin[t]) fin = false;
            }
            *out_max_re = mre;
            *out_max_im = mim;
            *out_all_finite = fin;
            return;
        }
        size_t chunk = (out_sz + 7u) / 8u;
        if (chunk < 32u) chunk = 32u;
        const size_t nchunks = (out_sz + chunk - 1u) / chunk;
        double stack_mr[128], stack_mi[128];
        unsigned char stack_fin[128];
        double *c_max_re = (nchunks <= 128u) ? stack_mr : (double *)malloc(nchunks * sizeof(double));
        double *c_max_im = (nchunks <= 128u) ? stack_mi : (double *)malloc(nchunks * sizeof(double));
        unsigned char *c_fin = (nchunks <= 128u) ? stack_fin : (unsigned char *)malloc(nchunks);
        if (c_max_re && c_max_im && c_fin) {
            ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
                const size_t o0 = ch * chunk;
                const size_t o1 = z_min_sz(o0 + chunk, out_sz);
                deinterleave_contiguous_range(
                    o0, o1, in_sz, ld_sz, pld_sz, src, im_sign, out_re, out_im, out_sum_opt,
                    &c_max_re[ch], &c_max_im[ch], &c_fin[ch]);
            });
            double mre = 0.0, mim = 0.0;
            bool fin = true;
            for (size_t ch = 0; ch < nchunks; ++ch) {
                if (c_max_re[ch] > mre) mre = c_max_re[ch];
                if (c_max_im[ch] > mim) mim = c_max_im[ch];
                if (!c_fin[ch]) fin = false;
            }
            if (c_max_re != stack_mr) free(c_max_re);
            if (c_max_im != stack_mi) free(c_max_im);
            if (c_fin != stack_fin) free(c_fin);
            *out_max_re = mre;
            *out_max_im = mim;
            *out_all_finite = fin;
            return;
        }
        if (c_max_re && c_max_re != stack_mr) free(c_max_re);
        if (c_max_im && c_max_im != stack_mi) free(c_max_im);
        if (c_fin && c_fin != stack_fin) free(c_fin);
    }
    unsigned char fin_b = 1u;
    deinterleave_contiguous_range(
        0u, out_sz, in_sz, ld_sz, pld_sz, src, im_sign, out_re, out_im, out_sum_opt,
        out_max_re, out_max_im, &fin_b);
    *out_all_finite = (fin_b != 0u);
    return;
#else
    double mre = 0.0, mim = 0.0;
    bool fin = true;
    for (size_t o = 0; o < out_sz; ++o) {
        const ozaki_complex64_t *sc = src + o * ld_sz;
        double *dr = out_re + o * pld_sz;
        double *di = out_im + o * pld_sz;
        double *ds = out_sum_opt ? (out_sum_opt + o * pld_sz) : NULL;
        for (size_t i = 0; i < in_sz; ++i) {
            const double r = sc[i].re;
            const double im = sc[i].im * im_sign;
            dr[i] = r;
            di[i] = im;
            if (ds) ds[i] = r + im;
            if (!isfinite(r) || !isfinite(im)) fin = false;
            const double ar = fabs(r), ai = fabs(im);
            if (ar > mre) mre = ar;
            if (ai > mim) mim = ai;
        }
    }
    *out_max_re = mre;
    *out_max_im = mim;
    *out_all_finite = fin;
#endif
}

static void deinterleave_contiguous_planar(
    int inner, int outer,
    const ozaki_complex64_t *src, int ld, bool conj,
    double *out_re, double *out_im, double *out_sum_opt,
    double *out_max_re, double *out_max_im, bool *out_all_finite) {
    deinterleave_strided_planar(
        inner, outer, src, ld, conj, out_re, out_im, out_sum_opt, inner,
        out_max_re, out_max_im, out_all_finite);
}

/* ============================================================================
 * Complex SME/NEON ZGEMM (Gauss 3M when Re/Im balanced, exact 4M otherwise)
 * Zero 256KB-stride transposes: deinterleaves strictly along stride-1 and
 * delegates transposition directly to SME/NEON real DGEMM!
 * ============================================================================ */

static int z_scale_c(
    int order, int M, int N, ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc) {
    if (M == 0 || N == 0) return 0;
    const int outer = (order == OZAKI_ROW_MAJOR) ? M : N;
    const int inner = (order == OZAKI_ROW_MAJOR) ? N : M;
    const size_t ld_sz = (size_t)ldc;
    if (beta.re == 1.0 && beta.im == 0.0) return 0;
    if (beta.re == 0.0 && beta.im == 0.0) {
        for (int o = 0; o < outer; ++o) {
            memset(C + (size_t)o * ld_sz, 0, (size_t)inner * sizeof(ozaki_complex64_t));
        }
        return 0;
    }
    for (int o = 0; o < outer; ++o) {
        ozaki_complex64_t *line = C + (size_t)o * ld_sz;
        for (int i = 0; i < inner; ++i) {
            line[i] = z_mul(beta, line[i]);
        }
    }
    return 0;
}

#if OZAKI_ZSME_HAVE_GCD_NEON
static void zgemm_epilogue_write_range(
    size_t j0, size_t j1, size_t m_sz,
    const double *Pr, const double *Pi, const double *T2_3m,
    ozaki_complex64_t alpha, ozaki_complex64_t beta,
    ozaki_complex64_t *C, size_t c_row_stride, size_t c_col_stride) {
    const bool is_3m = (T2_3m != NULL);
    const bool beta_zero = (beta.re == 0.0 && beta.im == 0.0);
    const bool fast_neg1_one =
        (alpha.re == -1.0 && alpha.im == 0.0 && beta.re == 1.0 && beta.im == 0.0);
    const bool fast_one_zero =
        (alpha.re == 1.0 && alpha.im == 0.0 && beta_zero);

    for (size_t j = j0; j < j1; ++j) {
        const double *pr = Pr + j * m_sz;
        const double *pi = Pi + j * m_sz;
        const double *t2 = is_3m ? (T2_3m + j * m_sz) : NULL;
        ozaki_complex64_t *cc = C + j * c_col_stride;
        if (c_row_stride == 1u && fast_neg1_one) {
            size_t i = 0;
            for (; i + 1u < m_sz; i += 2u) {
                const float64x2_t vr0 = vld1q_f64(pr + i);
                const float64x2_t vi0 = vld1q_f64(pi + i);
                float64x2_t qr = vr0;
                float64x2_t qi = vi0;
                if (is_3m) {
                    const float64x2_t vt = vld1q_f64(t2 + i);
                    qr = vsubq_f64(vr0, vt);
                    qi = vsubq_f64(vsubq_f64(vi0, vr0), vt);
                }
                float64x2x2_t cv = vld2q_f64((const double *)(cc + i));
                cv.val[0] = vsubq_f64(cv.val[0], qr);
                cv.val[1] = vsubq_f64(cv.val[1], qi);
                vst2q_f64((double *)(cc + i), cv);
            }
            if (i < m_sz) {
                const double qr = is_3m ? (pr[i] - t2[i]) : pr[i];
                const double qi = is_3m ? (pi[i] - pr[i] - t2[i]) : pi[i];
                cc[i].re -= qr;
                cc[i].im -= qi;
            }
        } else if (c_row_stride == 1u && fast_one_zero) {
            size_t i = 0;
            for (; i + 1u < m_sz; i += 2u) {
                const float64x2_t vr0 = vld1q_f64(pr + i);
                const float64x2_t vi0 = vld1q_f64(pi + i);
                float64x2x2_t out;
                if (is_3m) {
                    const float64x2_t vt = vld1q_f64(t2 + i);
                    out.val[0] = vsubq_f64(vr0, vt);
                    out.val[1] = vsubq_f64(vsubq_f64(vi0, vr0), vt);
                } else {
                    out.val[0] = vr0;
                    out.val[1] = vi0;
                }
                vst2q_f64((double *)(cc + i), out);
            }
            if (i < m_sz) {
                cc[i].re = is_3m ? (pr[i] - t2[i]) : pr[i];
                cc[i].im = is_3m ? (pi[i] - pr[i] - t2[i]) : pi[i];
            }
        } else {
            for (size_t i = 0; i < m_sz; ++i) {
                const ozaki_complex64_t q = is_3m
                    ? (ozaki_complex64_t){pr[i] - t2[i], pi[i] - pr[i] - t2[i]}
                    : (ozaki_complex64_t){pr[i], pi[i]};
                const ozaki_complex64_t aq = z_mul(alpha, q);
                ozaki_complex64_t *dst = cc + i * c_row_stride;
                if (beta_zero) {
                    *dst = aq;
                } else {
                    const ozaki_complex64_t bc = z_mul(beta, *dst);
                    dst->re = aq.re + bc.re;
                    dst->im = aq.im + bc.im;
                }
            }
        }
    }
}

typedef struct {
    size_t m_sz, n_sz;
    const double *Pr, *Pi, *T2_3m;
    ozaki_complex64_t alpha, beta;
    ozaki_complex64_t *C;
    size_t c_row_stride, c_col_stride;
} zgemm_ep_team_ctx_t;

static void zgemm_ep_team_worker(int tid, int nthreads, void *opaque) {
    const zgemm_ep_team_ctx_t *ctx = (const zgemm_ep_team_ctx_t *)opaque;
    const size_t j0 = (ctx->n_sz * (size_t)tid) / (size_t)nthreads;
    const size_t j1 = (ctx->n_sz * (size_t)(tid + 1)) / (size_t)nthreads;
    if (j0 < j1) {
        zgemm_epilogue_write_range(
            j0, j1, ctx->m_sz, ctx->Pr, ctx->Pi, ctx->T2_3m,
            ctx->alpha, ctx->beta, ctx->C, ctx->c_row_stride, ctx->c_col_stride);
    }
}
#endif

static void zgemm_epilogue_write(
    int M, int N,
    const double *Pr, const double *Pi, const double *T2_3m,
    ozaki_complex64_t alpha, ozaki_complex64_t beta,
    ozaki_complex64_t *C, size_t c_row_stride, size_t c_col_stride) {
    const size_t m_sz = (size_t)M;
    const size_t n_sz = (size_t)N;

#if OZAKI_ZSME_HAVE_GCD_NEON
    if (m_sz * n_sz >= 65536u && n_sz >= 16u) {
        zgemm_ep_team_ctx_t ctx = {
            m_sz, n_sz, Pr, Pi, T2_3m, alpha, beta, C, c_row_stride, c_col_stride};
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, zgemm_ep_team_worker, &ctx) == 0) {
            return;
        }
        size_t chunk = (n_sz + 7u) / 8u;
        if (chunk < 32u) chunk = 32u;
        const size_t nchunks = (n_sz + chunk - 1u) / chunk;
        ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
            const size_t j0 = ch * chunk;
            const size_t j1 = z_min_sz(j0 + chunk, n_sz);
            zgemm_epilogue_write_range(
                j0, j1, m_sz, Pr, Pi, T2_3m, alpha, beta, C, c_row_stride, c_col_stride);
        });
        return;
    }
    zgemm_epilogue_write_range(
        0u, n_sz, m_sz, Pr, Pi, T2_3m, alpha, beta, C, c_row_stride, c_col_stride);
    return;
#else
    const bool is_3m = (T2_3m != NULL);
    const bool beta_zero = (beta.re == 0.0 && beta.im == 0.0);
    const bool fast_neg1_one =
        (alpha.re == -1.0 && alpha.im == 0.0 && beta.re == 1.0 && beta.im == 0.0);
    const bool fast_one_zero =
        (alpha.re == 1.0 && alpha.im == 0.0 && beta_zero);

    for (size_t j = 0; j < n_sz; ++j) {
        const double *pr = Pr + j * m_sz;
        const double *pi = Pi + j * m_sz;
        const double *t2 = is_3m ? (T2_3m + j * m_sz) : NULL;
        ozaki_complex64_t *cc = C + j * c_col_stride;
        for (size_t i = 0; i < m_sz; ++i) {
            const ozaki_complex64_t q = is_3m
                ? (ozaki_complex64_t){pr[i] - t2[i], pi[i] - pr[i] - t2[i]}
                : (ozaki_complex64_t){pr[i], pi[i]};
            ozaki_complex64_t *dst = cc + i * c_row_stride;
            if (fast_neg1_one) {
                dst->re -= q.re;
                dst->im -= q.im;
            } else if (fast_one_zero) {
                *dst = q;
            } else {
                const ozaki_complex64_t aq = z_mul(alpha, q);
                if (beta_zero) {
                    *dst = aq;
                } else {
                    const ozaki_complex64_t bc = z_mul(beta, *dst);
                    dst->re = aq.re + bc.re;
                    dst->im = aq.im + bc.im;
                }
            }
        }
    }
#endif
}

int ozaki_sme_neon_zgemm(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc) {
    if ((order != OZAKI_ROW_MAJOR && order != OZAKI_COL_MAJOR) ||
        (trans_a != OZAKI_NO_TRANS && trans_a != OZAKI_TRANS && trans_a != OZAKI_CONJ_TRANS) ||
        (trans_b != OZAKI_NO_TRANS && trans_b != OZAKI_TRANS && trans_b != OZAKI_CONJ_TRANS) ||
        M < 0 || N < 0 || K < 0) {
        return -1;
    }
    if (M == 0 || N == 0) return 0;

    /* Map RowMajor C(M,N) = alpha*op(A)*op(B) + beta*C directly to ColMajor
     * C^T(N,M) = alpha*op(B)^T*op(A)^T + beta*C^T (0 extra code paths!). */
    if (order == OZAKI_ROW_MAJOR) {
        const int cm_ta = (trans_b == OZAKI_NO_TRANS) ? OZAKI_NO_TRANS
                        : (trans_b == OZAKI_TRANS) ? OZAKI_TRANS : OZAKI_CONJ_TRANS;
        const int cm_tb = (trans_a == OZAKI_NO_TRANS) ? OZAKI_NO_TRANS
                        : (trans_a == OZAKI_TRANS) ? OZAKI_TRANS : OZAKI_CONJ_TRANS;
        /* In RowMajor, physical X is ColMajor X^T.
         * So op_rm(X)^T == op_cm(X_cm) with the SAME trans enum! */
        return ozaki_sme_neon_zgemm(
            OZAKI_COL_MAJOR, cm_ta, cm_tb,
            N, M, K, alpha, B, ldb, A, lda, beta, C, ldc);
    }

    if (!C || ldc < M) return -1;
    if ((alpha.re == 0.0 && alpha.im == 0.0) || K == 0) {
        return z_scale_c(OZAKI_COL_MAJOR, M, N, beta, C, ldc);
    }

    const bool a_nt = (trans_a == OZAKI_NO_TRANS);
    const bool b_nt = (trans_b == OZAKI_NO_TRANS);
    const bool conj_a = (trans_a == OZAKI_CONJ_TRANS);
    const bool conj_b = (trans_b == OZAKI_CONJ_TRANS);
    const int min_lda = a_nt ? M : K;
    const int min_ldb = b_nt ? K : N;
    if (!A || !B || lda < min_lda || ldb < min_ldb) return -1;

    /* Small-shape direct path: zero scratch allocation overhead. */
    if ((uint64_t)M * (uint64_t)N * (uint64_t)K <= 16384ULL || M < 8 || N < 8 || K < 8) {
        const size_t a_rs = a_nt ? 1u : (size_t)lda;
        const size_t a_cs = a_nt ? (size_t)lda : 1u;
        const size_t b_rs = b_nt ? 1u : (size_t)ldb;
        const size_t b_cs = b_nt ? (size_t)ldb : 1u;
        const bool beta_zero = (beta.re == 0.0 && beta.im == 0.0);
        const double s_a = conj_a ? -1.0 : 1.0;
        const double s_b = conj_b ? -1.0 : 1.0;
        for (int j = 0; j < N; ++j) {
            ozaki_complex64_t *cc = C + (size_t)j * (size_t)ldc;
            for (int i = 0; i < M; ++i) {
                double sr = 0.0, si = 0.0;
                for (int k = 0; k < K; ++k) {
                    const ozaki_complex64_t av = A[(size_t)i * a_rs + (size_t)k * a_cs];
                    const ozaki_complex64_t bv = B[(size_t)k * b_rs + (size_t)j * b_cs];
                    const double ar = av.re, ai = av.im * s_a;
                    const double br = bv.re, bi = bv.im * s_b;
                    sr += ar * br - ai * bi;
                    si += ar * bi + ai * br;
                }
                const ozaki_complex64_t aq = z_mul(alpha, (ozaki_complex64_t){sr, si});
                if (beta_zero) {
                    cc[i] = aq;
                } else {
                    const ozaki_complex64_t bc = z_mul(beta, cc[i]);
                    cc[i].re = aq.re + bc.re;
                    cc[i].im = aq.im + bc.im;
                }
            }
        }
        return 0;
    }

    /* Cap scratch only on gigantic standalone CPU GEMMs; keep full panel shapes
     * un-slabbed so SME's 18-thread pool runs at peak throughput without extra barriers. */
    int n_slab = N;
    if (N > 2048 && (uint64_t)M * (uint64_t)N > 16777216ULL) {
        n_slab = (int)(16777216ULL / (uint64_t)M);
        n_slab = (n_slab / 64) * 64;
        if (n_slab < 2048) n_slab = 2048;
        if (n_slab > N) n_slab = N;
    }

    const int a_phys_in  = a_nt ? M : K;
    const int a_phys_out = a_nt ? K : M;
    const int real_ta    = a_nt ? OZAKI_CPU_NO_TRANS : OZAKI_CPU_TRANS;
    const int real_tb    = b_nt ? OZAKI_CPU_NO_TRANS : OZAKI_CPU_TRANS;

    const size_t mk = (size_t)M * (size_t)K;
    const size_t kn_max = (size_t)K * (size_t)n_slab;
    const size_t mn_max = (size_t)M * (size_t)n_slab;
    const size_t total_doubles = 3u * mk + 3u * kn_max + 3u * mn_max;
    bool borrowed = false;
    double *scratch = z_acquire_gemm_scratch(total_doubles, &borrowed);
    if (!scratch) return -2;

    double *Ar = scratch;
    double *Ai = Ar + mk;
    double *As = Ai + mk;
    double *Br = As + mk;
    double *Bi = Br + kn_max;
    double *Bs = Bi + kn_max;
    double *Pr = Bs + kn_max;
    double *Pi = Pr + mn_max;
    double *T2 = Pi + mn_max;

    /* Deinterleave A strictly along stride-1 (physical inner x outer), fusing As = Ar + Ai! */
    double max_ar = 0.0, max_ai = 0.0;
    bool a_fin = true;
    deinterleave_contiguous_planar(
        a_phys_in, a_phys_out, A, lda, conj_a, Ar, Ai, As, &max_ar, &max_ai, &a_fin);
    const bool a_has_re = (max_ar > 0.0);
    const bool a_has_im = (max_ai > 0.0);

    int rc = 0;
    for (int j0 = 0; j0 < N; j0 += n_slab) {
        const int nc = z_min_int(n_slab, N - j0);
        const size_t mn = (size_t)M * (size_t)nc;
        const int b_phys_in  = b_nt ? K : nc;
        const int b_phys_out = b_nt ? nc : K;
        const ozaki_complex64_t *B_slice = b_nt
            ? (B + (size_t)j0 * (size_t)ldb)
            : (B + (size_t)j0);

        double max_br = 0.0, max_bi = 0.0;
        bool b_fin = true;
        deinterleave_contiguous_planar(
            b_phys_in, b_phys_out, B_slice, ldb, conj_b, Br, Bi, Bs, &max_br, &max_bi, &b_fin);

        const bool b_has_re = (max_br > 0.0);
        const bool b_has_im = (max_bi > 0.0);
        const bool all_fin = a_fin && b_fin;
        const bool use_3m = all_fin &&
            a_has_re && a_has_im && b_has_re && b_has_im &&
            max_ar <= 1e150 && max_ai <= 1e150 &&
            max_br <= 1e150 && max_bi <= 1e150 &&
            (max_ar <= 64.0 * max_ai && max_ai <= 64.0 * max_ar) &&
            (max_br <= 64.0 * max_bi && max_bi <= 64.0 * max_br) &&
            M >= 32 && nc >= 32 && K >= 32;

        if (use_3m) {
            if (real_dgemm_colmajor(real_ta, real_tb, M, nc, K, 1.0, Ar, a_phys_in, Br, b_phys_in, 0.0, Pr, M) != 0 ||
                real_dgemm_colmajor(real_ta, real_tb, M, nc, K, 1.0, Ai, a_phys_in, Bi, b_phys_in, 0.0, T2, M) != 0 ||
                real_dgemm_colmajor(real_ta, real_tb, M, nc, K, 1.0, As, a_phys_in, Bs, b_phys_in, 0.0, Pi, M) != 0) {
                rc = -1;
                break;
            }
            zgemm_epilogue_write(
                M, nc, Pr, Pi, T2, alpha, beta, C + (size_t)j0 * (size_t)ldc, 1u, (size_t)ldc);
        } else {
            bool pr_init = false;
            if (!all_fin || (a_has_re && b_has_re)) {
                if (real_dgemm_colmajor(real_ta, real_tb, M, nc, K, 1.0, Ar, a_phys_in, Br, b_phys_in, 0.0, Pr, M) != 0) {
                    rc = -1;
                    break;
                }
                pr_init = true;
            }
            if (!all_fin || (a_has_im && b_has_im)) {
                if (real_dgemm_colmajor(real_ta, real_tb, M, nc, K, -1.0, Ai, a_phys_in, Bi, b_phys_in,
                                        pr_init ? 1.0 : 0.0, Pr, M) != 0) {
                    rc = -1;
                    break;
                }
                pr_init = true;
            }
            if (!pr_init) memset(Pr, 0, mn * sizeof(double));

            bool pi_init = false;
            if (!all_fin || (a_has_re && b_has_im)) {
                if (real_dgemm_colmajor(real_ta, real_tb, M, nc, K, 1.0, Ar, a_phys_in, Bi, b_phys_in, 0.0, Pi, M) != 0) {
                    rc = -1;
                    break;
                }
                pi_init = true;
            }
            if (!all_fin || (a_has_im && b_has_re)) {
                if (real_dgemm_colmajor(real_ta, real_tb, M, nc, K, 1.0, Ai, a_phys_in, Br, b_phys_in,
                                        pi_init ? 1.0 : 0.0, Pi, M) != 0) {
                    rc = -1;
                    break;
                }
                pi_init = true;
            }
            if (!pi_init) memset(Pi, 0, mn * sizeof(double));

            zgemm_epilogue_write(
                M, nc, Pr, Pi, NULL, alpha, beta, C + (size_t)j0 * (size_t)ldc, 1u, (size_t)ldc);
        }
    }

    z_release_gemm_scratch(scratch, borrowed);
    return rc;
}

/* ============================================================================
 * Column-First Conflict-Free GCD Complex LASWP
 * ============================================================================ */

static void zlaswp_cols_compacted(
    size_t c0, size_t c1, ozaki_complex64_t *A, size_t lda_sz,
    int nsw, const int *sw_i, const int *sw_p) {
    if (nsw <= 0) return;
    if (lda_sz >= 512u) {
        size_t c = c0;
        for (; c + 1u < c1; c += 2u) {
            ozaki_complex64_t *col0 = A + (c + 0u) * lda_sz;
            ozaki_complex64_t *col1 = A + (c + 1u) * lda_sz;
            for (int s = 0; s < nsw; ++s) {
                if (s + 4 < nsw) {
                    const int pf = sw_p[s + 4];
                    __builtin_prefetch(col0 + pf, 1, 0);
                    __builtin_prefetch(col1 + pf, 1, 0);
                }
                const int i = sw_i[s];
                const int p = sw_p[s];
                const ozaki_complex64_t t0 = col0[i]; col0[i] = col0[p]; col0[p] = t0;
                const ozaki_complex64_t t1 = col1[i]; col1[i] = col1[p]; col1[p] = t1;
            }
        }
        for (; c < c1; ++c) {
            ozaki_complex64_t *col = A + c * lda_sz;
            for (int s = 0; s < nsw; ++s) {
                if (s + 4 < nsw) {
                    __builtin_prefetch(col + sw_p[s + 4], 1, 0);
                }
                const int i = sw_i[s];
                const int p = sw_p[s];
                const ozaki_complex64_t tmp = col[i];
                col[i] = col[p];
                col[p] = tmp;
            }
        }
        return;
    }
    size_t c = c0;
    for (; c + 3u < c1; c += 4u) {
        ozaki_complex64_t *col0 = A + (c + 0u) * lda_sz;
        ozaki_complex64_t *col1 = A + (c + 1u) * lda_sz;
        ozaki_complex64_t *col2 = A + (c + 2u) * lda_sz;
        ozaki_complex64_t *col3 = A + (c + 3u) * lda_sz;
        for (int s = 0; s < nsw; ++s) {
            const int i = sw_i[s];
            const int p = sw_p[s];
            const ozaki_complex64_t t0 = col0[i]; col0[i] = col0[p]; col0[p] = t0;
            const ozaki_complex64_t t1 = col1[i]; col1[i] = col1[p]; col1[p] = t1;
            const ozaki_complex64_t t2 = col2[i]; col2[i] = col2[p]; col2[p] = t2;
            const ozaki_complex64_t t3 = col3[i]; col3[i] = col3[p]; col3[p] = t3;
        }
    }
    for (; c < c1; ++c) {
        ozaki_complex64_t *col = A + c * lda_sz;
        for (int s = 0; s < nsw; ++s) {
            const int i = sw_i[s];
            const int p = sw_p[s];
            const ozaki_complex64_t tmp = col[i];
            col[i] = col[p];
            col[p] = tmp;
        }
    }
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    ozaki_complex64_t *A;
    size_t n_sz;
    size_t lda_sz;
    int nsw;
    const int *sw_i;
    const int *sw_p;
    _Alignas(128) atomic_size_t col_cursor;
} zlaswp_team_ctx_t;

static void zlaswp_team_worker(int tid, int nthreads, void *opaque) {
    (void)tid; (void)nthreads;
    zlaswp_team_ctx_t *ctx = (zlaswp_team_ctx_t *)opaque;
    for (;;) {
        const size_t c0 = atomic_fetch_add_explicit(&ctx->col_cursor, 16u, memory_order_relaxed);
        if (c0 >= ctx->n_sz) break;
        const size_t c1 = z_min_sz(c0 + 16u, ctx->n_sz);
        zlaswp_cols_compacted(c0, c1, ctx->A, ctx->lda_sz, ctx->nsw, ctx->sw_i, ctx->sw_p);
    }
}
#endif

static int zlaswp_internal(
    int n, ozaki_complex64_t *A, int lda, int k1, int k2, const int *ipiv) {
    if (n <= 0 || k1 >= k2) return 0;
    const int span = k2 - k1;
    int st_i[2048], st_p[2048];
    int *hp_buf = NULL;
    int *sw_i = st_i;
    int *sw_p = st_p;
    if (span > 2048) {
        hp_buf = (int *)malloc((size_t)span * 2u * sizeof(int));
        if (!hp_buf) {
            /* Fallback direct loop on OOM */
            const size_t lda_sz = (size_t)lda;
            for (int c = 0; c < n; ++c) {
                ozaki_complex64_t *col = A + (size_t)c * lda_sz;
                for (int i = k1; i < k2; ++i) {
                    const int p = ipiv[i];
                    if (p != i) {
                        const ozaki_complex64_t tmp = col[i]; col[i] = col[p]; col[p] = tmp;
                    }
                }
            }
            return 0;
        }
        sw_i = hp_buf;
        sw_p = hp_buf + span;
    }
    int nsw = 0;
    for (int i = k1; i < k2; ++i) {
        const int p = ipiv[i];
        if (p != i) {
            sw_i[nsw] = i;
            sw_p[nsw] = p;
            ++nsw;
        }
    }
    if (nsw == 0) {
        free(hp_buf);
        return 0;
    }

    const size_t n_sz = (size_t)n;
    const size_t lda_sz = (size_t)lda;
#if OZAKI_ZSME_HAVE_GCD_NEON
    const uint64_t ops = (uint64_t)n * (uint64_t)nsw;
    if (ops >= 32768ULL && n >= 32) {
        zlaswp_team_ctx_t ctx;
        ctx.A = A; ctx.n_sz = n_sz; ctx.lda_sz = lda_sz;
        ctx.nsw = nsw; ctx.sw_i = sw_i; ctx.sw_p = sw_p;
        atomic_init(&ctx.col_cursor, 0u);
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, zlaswp_team_worker, &ctx) == 0) {
            free(hp_buf);
            return 0;
        }
        const size_t chunk = (n >= 2048) ? 32u : 16u;
        const size_t nchunks = (n_sz + chunk - 1u) / chunk;
        const int *si_p = sw_i;
        const int *sp_p = sw_p;
        ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
            const size_t c0 = ch * chunk;
            const size_t c1 = z_min_sz(c0 + chunk, n_sz);
            zlaswp_cols_compacted(c0, c1, A, lda_sz, nsw, si_p, sp_p);
        });
        free(hp_buf);
        return 0;
    }
#endif
    zlaswp_cols_compacted(0u, n_sz, A, lda_sz, nsw, sw_i, sw_p);
    free(hp_buf);
    return 0;
}

int ozaki_sme_neon_zlaswp(
    int n, ozaki_complex64_t *A, int lda, int k1, int k2, const int *ipiv) {
    if (n < 0 || k1 < 0 || k2 < k1) return -1;
    if (n == 0 || k1 == k2) return 0;
    size_t pivot_bytes, span;
    if (!z_pivots_valid(ipiv, k2, &pivot_bytes) || lda < k2) return -1;
    int rows = k2;
    for (int i = k1; i < k2; ++i) {
        if (ipiv[i] < 0 || ipiv[i] >= lda) return -1;
        if (ipiv[i] >= rows) rows = ipiv[i] + 1;
    }
    if (!z_matrix_span(A, rows, n, lda, &span) ||
        z_ranges_overlap(A, span, ipiv + k1, pivot_bytes - (size_t)k1 * sizeof(int))) {
        return -1;
    }
    return zlaswp_internal(n, A, lda, k1, k2, ipiv);
}

/* ============================================================================
 * Conflict-Free Complex NEON Leaves for ZPOTRF, ZHERK, ZTRSM, ZGETRF
 * ============================================================================ */

static int zpotrf_lower_leaf(int n, ozaki_complex64_t *A, int lda) {
    ozaki_complex64_t buf[ZSME_POTRF_LEAF][ZSME_POTRF_LEAF];
    const size_t lda_sz = (size_t)lda;
    for (int j = 0; j < n; ++j) {
        const ozaki_complex64_t *col = A + (size_t)j * lda_sz;
        memcpy(&buf[j][j], col + j, (size_t)(n - j) * sizeof(ozaki_complex64_t));
    }

    int fail_info = 0;
    for (int j = 0; j < n; ++j) {
        const double diag_re = buf[j][j].re;
        const double diag_im = buf[j][j].im;
        if (!(diag_re > 0.0) || !isfinite(diag_re) || diag_im != 0.0) {
            fail_info = j + 1;
            break;
        }
        const double ljj = sqrt(diag_re);
        buf[j][j].re = ljj;
        buf[j][j].im = 0.0;

        if (ljj >= 1e-150 && ljj <= 1e150) {
            const double inv = 1.0 / ljj;
#if OZAKI_ZSME_HAVE_GCD_NEON
            const float64x2_t vinv = vdupq_n_f64(inv);
            for (int i = j + 1; i < n; ++i) {
                vst1q_f64((double *)&buf[j][i], vmulq_f64(vld1q_f64((const double *)&buf[j][i]), vinv));
            }
#else
            for (int i = j + 1; i < n; ++i) {
                buf[j][i].re *= inv;
                buf[j][i].im *= inv;
            }
#endif
        } else {
            for (int i = j + 1; i < n; ++i) {
                buf[j][i].re /= ljj;
                buf[j][i].im /= ljj;
            }
        }

        const ozaki_complex64_t *lj = buf[j];
        for (int c = j + 1; c < n; ++c) {
            const double sr = lj[c].re;
            const double si = lj[c].im;
            if (sr == 0.0 && si == 0.0) continue;
            ozaki_complex64_t *col_c = buf[c];
            col_c[c].re -= (sr * sr + si * si);
#if OZAKI_ZSME_HAVE_GCD_NEON
            const float64x2_t vsr = vdupq_n_f64(sr);
            const float64x2_t vsi = vdupq_n_f64(si);
            int i = c + 1;
            for (; i + 1 < n; i += 2) {
                float64x2x2_t lc = vld2q_f64((const double *)(lj + i));
                float64x2x2_t cc = vld2q_f64((const double *)(col_c + i));
                cc.val[0] = vfmsq_f64(vfmsq_f64(cc.val[0], lc.val[0], vsr), lc.val[1], vsi);
                cc.val[1] = vfmaq_f64(vfmsq_f64(cc.val[1], lc.val[1], vsr), lc.val[0], vsi);
                vst2q_f64((double *)(col_c + i), cc);
            }
            if (i < n) {
                const double lr = lj[i].re, li = lj[i].im;
                col_c[i].re -= (lr * sr + li * si);
                col_c[i].im -= (li * sr - lr * si);
            }
#else
            for (int i = c + 1; i < n; ++i) {
                const double lr = lj[i].re, li = lj[i].im;
                col_c[i].re -= (lr * sr + li * si);
                col_c[i].im -= (li * sr - lr * si);
            }
#endif
        }
    }

    const int write_cols = (fail_info == 0) ? n : fail_info;
    for (int j = 0; j < write_cols; ++j) {
        ozaki_complex64_t *col = A + (size_t)j * lda_sz;
        memcpy(col + j, &buf[j][j], (size_t)(n - j) * sizeof(ozaki_complex64_t));
    }
    return fail_info;
}

static void zherk_lower_leaf(
    int n, int k, double alpha, const ozaki_complex64_t *A, int lda,
    double beta, ozaki_complex64_t *C, int ldc) {
    ozaki_complex64_t acc[ZSME_HERK_LEAF][ZSME_HERK_LEAF];
    for (int j = 0; j < n; ++j) {
        memset(&acc[j][j], 0, (size_t)(n - j) * sizeof(ozaki_complex64_t));
    }
    const size_t lda_sz = (size_t)lda;
    const size_t n_sz = (size_t)n;
    ozaki_complex64_t ab[32][ZSME_HERK_LEAF];

    for (int p0 = 0; p0 < k; p0 += 32) {
        const int kp = z_min_int(32, k - p0);
        for (int p = 0; p < kp; ++p) {
            memcpy(ab[p], A + (size_t)(p0 + p) * lda_sz, n_sz * sizeof(ozaki_complex64_t));
        }
        for (int p = 0; p < kp; ++p) {
            const ozaki_complex64_t *ap = ab[p];
            for (int j = 0; j < n; ++j) {
                const double sr = ap[j].re;
                const double si = ap[j].im;
                ozaki_complex64_t *cj = acc[j];
                cj[j].re += sr * sr + si * si;
#if OZAKI_ZSME_HAVE_GCD_NEON
                const float64x2_t vsr = vdupq_n_f64(sr);
                const float64x2_t vsi = vdupq_n_f64(si);
                int i = j + 1;
                for (; i + 1 < n; i += 2) {
                    const float64x2x2_t av = vld2q_f64((const double *)(ap + i));
                    float64x2x2_t cv = vld2q_f64((const double *)(cj + i));
                    cv.val[0] = vfmaq_f64(vfmaq_f64(cv.val[0], av.val[0], vsr), av.val[1], vsi);
                    cv.val[1] = vfmsq_f64(vfmaq_f64(cv.val[1], av.val[1], vsr), av.val[0], vsi);
                    vst2q_f64((double *)(cj + i), cv);
                }
                if (i < n) {
                    const double ar = ap[i].re, ai = ap[i].im;
                    cj[i].re += ar * sr + ai * si;
                    cj[i].im += ai * sr - ar * si;
                }
#else
                for (int i = j + 1; i < n; ++i) {
                    const double ar = ap[i].re, ai = ap[i].im;
                    cj[i].re += ar * sr + ai * si;
                    cj[i].im += ai * sr - ar * si;
                }
#endif
            }
        }
    }

    const size_t ldc_sz = (size_t)ldc;
    for (int j = 0; j < n; ++j) {
        ozaki_complex64_t *col = C + (size_t)j * ldc_sz;
        const ozaki_complex64_t *aj = acc[j];
        if (beta == 0.0) {
            col[j].re = alpha * aj[j].re;
            col[j].im = 0.0;
            for (int i = j + 1; i < n; ++i) {
                col[i].re = alpha * aj[i].re;
                col[i].im = alpha * aj[i].im;
            }
        } else if (beta == 1.0) {
            col[j].re = alpha * aj[j].re + col[j].re;
            for (int i = j + 1; i < n; ++i) {
                col[i].re = alpha * aj[i].re + col[i].re;
                col[i].im = alpha * aj[i].im + col[i].im;
            }
        } else {
            col[j].re = alpha * aj[j].re + beta * col[j].re;
            col[j].im = beta * col[j].im;
            for (int i = j + 1; i < n; ++i) {
                col[i].re = alpha * aj[i].re + beta * col[i].re;
                col[i].im = alpha * aj[i].im + beta * col[i].im;
            }
        }
    }
}

/* Direct exact 3-call SME ZHERK for ZSME_HERK_LEAF < n <= ZSME_HERK_DIRECT_MAX:
 *   Re(A A^H) = Ar Ar^T + Ai Ai^T  (2 real lower SYRKs = 2 n^2 k FLOPs)
 *   Im(A A^H) = W - W^T            (1 real DGEMM W = Ai Ar^T = 2 n^2 k FLOPs)
 * Total: exact 4 n^2 k real FLOPs, single stride-1 deinterleave, zero recursion
 * overhead, strict upper triangle of C NEVER read or written! */
static void zherk_direct_epilogue_cols(
    size_t j0, size_t j1, size_t n_sz, size_t ldc_sz,
    double alpha, double beta, bool need_im,
    const double *R, const double *W, ozaki_complex64_t *C) {
    for (size_t j = j0; j < j1; ++j) {
        ozaki_complex64_t *col = C + j * ldc_sz;
        const double *rj = R + j * n_sz;
        const double *wj = W + j * n_sz;
        if (beta == 0.0) {
            col[j].re = alpha * rj[j];
            col[j].im = 0.0;
            for (size_t i = j + 1u; i < n_sz; ++i) {
                col[i].re = alpha * rj[i];
                col[i].im = need_im ? (alpha * (wj[i] - W[i * n_sz + j])) : 0.0;
            }
        } else if (beta == 1.0) {
            col[j].re += alpha * rj[j];
            for (size_t i = j + 1u; i < n_sz; ++i) {
                col[i].re += alpha * rj[i];
                if (need_im) col[i].im += alpha * (wj[i] - W[i * n_sz + j]);
            }
        } else {
            col[j].re = alpha * rj[j] + beta * col[j].re;
            col[j].im = beta * col[j].im;
            for (size_t i = j + 1u; i < n_sz; ++i) {
                col[i].re = alpha * rj[i] + beta * col[i].re;
                col[i].im = (need_im ? (alpha * (wj[i] - W[i * n_sz + j])) : 0.0) + beta * col[i].im;
            }
        }
    }
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    size_t n_sz, ldc_sz;
    double alpha, beta;
    bool need_im;
    const double *R, *W;
    ozaki_complex64_t *C;
} zherk_ep_team_ctx_t;

static void zherk_ep_team_worker(int tid, int nthreads, void *opaque) {
    const zherk_ep_team_ctx_t *ctx = (const zherk_ep_team_ctx_t *)opaque;
    /* Balanced lower-triangular column partitioning by row-count work ~ (n - j). */
    const size_t j0 = (ctx->n_sz * (size_t)tid) / (size_t)nthreads;
    const size_t j1 = (ctx->n_sz * (size_t)(tid + 1)) / (size_t)nthreads;
    if (j0 < j1) {
        zherk_direct_epilogue_cols(j0, j1, ctx->n_sz, ctx->ldc_sz,
                                   ctx->alpha, ctx->beta, ctx->need_im, ctx->R, ctx->W, ctx->C);
    }
}
#endif

static int zherk_lower_direct_sme(
    int n, int k, double alpha, const ozaki_complex64_t *A, int lda,
    double beta, ozaki_complex64_t *C, int ldc) {
    const size_t n_sz = (size_t)n;
    const size_t nk = n_sz * (size_t)k;
    const size_t nn = n_sz * n_sz;
    const size_t total_doubles = 2u * nk + 2u * nn;
    bool borrowed = false;
    double *scratch = z_acquire_gemm_scratch(total_doubles, &borrowed);
    if (!scratch) return -2;

    double *Ar = scratch;
    double *Ai = Ar + nk;
    double *R  = Ai + nk;
    double *W  = R + nn;

    double max_ar = 0.0, max_ai = 0.0;
    bool a_fin = true;
    deinterleave_contiguous_planar(n, k, A, lda, false, Ar, Ai, NULL, &max_ar, &max_ai, &a_fin);

    const bool has_re = !a_fin || (max_ar > 0.0);
    const bool has_im = !a_fin || (max_ai > 0.0);
    const bool use_sme_syrk = (ozaki_cpu_sme_neon_available() != 0);

    int rc = 0;
    bool r_init = false;
    if (has_re) {
        rc = use_sme_syrk
            ? ozaki_sme_neon_syrk_lower(n, k, 1.0, Ar, n, 0.0, R, n)
            : real_dgemm_colmajor(OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, n, n, k, 1.0, Ar, n, Ar, n, 0.0, R, n);
        r_init = true;
    }
    if (rc == 0 && has_im) {
        rc = use_sme_syrk
            ? ozaki_sme_neon_syrk_lower(n, k, 1.0, Ai, n, r_init ? 1.0 : 0.0, R, n)
            : real_dgemm_colmajor(OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, n, n, k, 1.0, Ai, n, Ai, n,
                                  r_init ? 1.0 : 0.0, R, n);
        r_init = true;
    }
    if (rc == 0 && !r_init) {
        memset(R, 0, nn * sizeof(double));
    }

    const bool need_im = has_re && has_im;
    if (rc == 0 && need_im) {
        rc = real_dgemm_colmajor(
            OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, n, n, k, 1.0, Ai, n, Ar, n, 0.0, W, n);
    }

    if (rc == 0) {
        const size_t ldc_sz = (size_t)ldc;
#if OZAKI_ZSME_HAVE_GCD_NEON
        if (n >= 128) {
            zherk_ep_team_ctx_t ctx = {n_sz, ldc_sz, alpha, beta, need_im, R, W, C};
            if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, zherk_ep_team_worker, &ctx) != 0) {
                const size_t chunk = 16u;
                const size_t nchunks = (n_sz + chunk - 1u) / chunk;
                ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
                    const size_t j0 = ch * chunk;
                    const size_t j1 = z_min_sz(j0 + chunk, n_sz);
                    zherk_direct_epilogue_cols(j0, j1, n_sz, ldc_sz, alpha, beta, need_im, R, W, C);
                });
            }
        } else
#endif
        {
            zherk_direct_epilogue_cols(0u, n_sz, n_sz, ldc_sz, alpha, beta, need_im, R, W, C);
        }
    }

    z_release_gemm_scratch(scratch, borrowed);
    return rc;
}

static void ztrsm_right_lower_conjtrans_leaf_range(
    size_t m_sz, int n, size_t t0, size_t t1,
    const ozaki_complex64_t *diag_ptr, const ozaki_complex64_t *lp_ptr,
    ozaki_complex64_t *B, size_t ldb_sz) {
    const size_t r_tile = 32u;
    const size_t n_sz = (size_t)n;
    ozaki_complex64_t tmp[ZSME_RIGHT_TRSM_BLOCK][32];

    for (size_t t = t0; t < t1; ++t) {
        const size_t r0 = t * r_tile;
        const size_t len = (r0 + r_tile <= m_sz) ? r_tile : (m_sz - r0);
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(tmp[j], B + j * ldb_sz + r0, len * sizeof(ozaki_complex64_t));
        }
        for (int k = 0; k < n; ++k) {
            const ozaki_complex64_t dconj = z_conj(diag_ptr[k]);
            ozaki_complex64_t *tk = tmp[k];
            if (dconj.im == 0.0 && fabs(dconj.re) >= 1e-150 && fabs(dconj.re) <= 1e150) {
                const double inv = 1.0 / dconj.re;
#if OZAKI_ZSME_HAVE_GCD_NEON
                const float64x2_t vinv = vdupq_n_f64(inv);
                for (size_t r = 0; r < len; ++r) {
                    vst1q_f64((double *)(tk + r), vmulq_f64(vld1q_f64((const double *)(tk + r)), vinv));
                }
#else
                for (size_t r = 0; r < len; ++r) {
                    tk[r].re *= inv;
                    tk[r].im *= inv;
                }
#endif
            } else {
                const double mag = fmax(fabs(dconj.re), fabs(dconj.im));
                if (mag >= 1e-150 && mag <= 1e150) {
                    const ozaki_complex64_t inv = z_div((ozaki_complex64_t){1.0, 0.0}, dconj);
                    for (size_t r = 0; r < len; ++r) tk[r] = z_mul(tk[r], inv);
                } else {
                    for (size_t r = 0; r < len; ++r) tk[r] = z_div(tk[r], dconj);
                }
            }

            const ozaki_complex64_t *lk = lp_ptr + (size_t)k * n_sz;
            for (int j = k + 1; j < n; ++j) {
                const double sr = lk[j].re;
                const double si = lk[j].im;
                if (sr == 0.0 && si == 0.0) continue;
                ozaki_complex64_t *tj = tmp[j];
#if OZAKI_ZSME_HAVE_GCD_NEON
                const float64x2_t vsr = vdupq_n_f64(sr);
                const float64x2_t vsi = vdupq_n_f64(si);
                size_t r = 0;
                for (; r + 1u < len; r += 2u) {
                    const float64x2x2_t kv = vld2q_f64((const double *)(tk + r));
                    float64x2x2_t jv = vld2q_f64((const double *)(tj + r));
                    jv.val[0] = vfmsq_f64(vfmsq_f64(jv.val[0], kv.val[0], vsr), kv.val[1], vsi);
                    jv.val[1] = vfmaq_f64(vfmsq_f64(jv.val[1], kv.val[1], vsr), kv.val[0], vsi);
                    vst2q_f64((double *)(tj + r), jv);
                }
                if (r < len) {
                    const double xr = tk[r].re, xi = tk[r].im;
                    tj[r].re -= (xr * sr + xi * si);
                    tj[r].im -= (xi * sr - xr * si);
                }
#else
                for (size_t r = 0; r < len; ++r) {
                    const double xr = tk[r].re, xi = tk[r].im;
                    tj[r].re -= (xr * sr + xi * si);
                    tj[r].im -= (xi * sr - xr * si);
                }
#endif
            }
        }
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(B + j * ldb_sz + r0, tmp[j], len * sizeof(ozaki_complex64_t));
        }
    }
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    size_t m_sz;
    int n;
    size_t ntiles;
    const ozaki_complex64_t *diag_ptr;
    const ozaki_complex64_t *lp_ptr;
    ozaki_complex64_t *B;
    size_t ldb_sz;
} ztrsm_rl_leaf_team_ctx_t;

static void ztrsm_rl_leaf_team_worker(int tid, int nthreads, void *opaque) {
    const ztrsm_rl_leaf_team_ctx_t *ctx = (const ztrsm_rl_leaf_team_ctx_t *)opaque;
    const size_t t0 = (ctx->ntiles * (size_t)tid) / (size_t)nthreads;
    const size_t t1 = (ctx->ntiles * (size_t)(tid + 1)) / (size_t)nthreads;
    if (t0 < t1) {
        ztrsm_right_lower_conjtrans_leaf_range(
            ctx->m_sz, ctx->n, t0, t1, ctx->diag_ptr, ctx->lp_ptr, ctx->B, ctx->ldb_sz);
    }
}
#endif

static void ztrsm_right_lower_conjtrans_leaf(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    ozaki_complex64_t diag[ZSME_RIGHT_TRSM_BLOCK];
    ozaki_complex64_t lp[ZSME_RIGHT_TRSM_BLOCK * ZSME_RIGHT_TRSM_BLOCK];
    for (int k = 0; k < n; ++k) {
        const ozaki_complex64_t *lk = L + (size_t)k * (size_t)ldl;
        diag[k] = lk[k];
        ozaki_complex64_t *dst = lp + (size_t)k * (size_t)n;
        for (int j = k + 1; j < n; ++j) dst[j] = lk[j];
    }
    const size_t ldb_sz = (size_t)ldb;
    const size_t m_sz = (size_t)m;
    const size_t r_tile = 32u;
    const size_t ntiles = (m_sz + r_tile - 1u) / r_tile;
#if OZAKI_ZSME_HAVE_GCD_NEON
    if (m >= 256 && ntiles > 4u) {
        ztrsm_rl_leaf_team_ctx_t ctx = {m_sz, n, ntiles, diag, lp, B, ldb_sz};
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, ztrsm_rl_leaf_team_worker, &ctx) == 0) {
            return;
        }
        const ozaki_complex64_t *diag_ptr = diag;
        const ozaki_complex64_t *lp_ptr = lp;
        const size_t chunk_tiles = 4u;
        const size_t nchunks = (ntiles + chunk_tiles - 1u) / chunk_tiles;
        ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
            const size_t t0 = ch * chunk_tiles;
            const size_t t1 = z_min_sz(t0 + chunk_tiles, ntiles);
            ztrsm_right_lower_conjtrans_leaf_range(m_sz, n, t0, t1, diag_ptr, lp_ptr, B, ldb_sz);
        });
        return;
    }
#endif
    ztrsm_right_lower_conjtrans_leaf_range(m_sz, n, 0u, ntiles, diag, lp, B, ldb_sz);
}

/* 4-column unrolled NEON leaf for unit lower-triangular left-TRSM (m <= 64). */
static void ztrsm_left_lower_unit_leaf_range(
    int m, size_t c0, size_t c1, const ozaki_complex64_t *lp_ptr,
    ozaki_complex64_t *B, size_t ldb_sz) {
    const size_t m_sz = (size_t)m;
    ozaki_complex64_t tmp[4][ZSME_LEFT_TRSM_BLOCK];
    size_t c = c0;
    for (; c + 3u < c1; c += 4u) {
        ozaki_complex64_t *b0 = B + (c + 0u) * ldb_sz;
        ozaki_complex64_t *b1 = B + (c + 1u) * ldb_sz;
        ozaki_complex64_t *b2 = B + (c + 2u) * ldb_sz;
        ozaki_complex64_t *b3 = B + (c + 3u) * ldb_sz;
        memcpy(tmp[0], b0, m_sz * sizeof(ozaki_complex64_t));
        memcpy(tmp[1], b1, m_sz * sizeof(ozaki_complex64_t));
        memcpy(tmp[2], b2, m_sz * sizeof(ozaki_complex64_t));
        memcpy(tmp[3], b3, m_sz * sizeof(ozaki_complex64_t));
        for (int k = 0; k < m; ++k) {
            const ozaki_complex64_t *lk = lp_ptr + (size_t)k * m_sz;
            const double sr0 = tmp[0][k].re, si0 = tmp[0][k].im;
            const double sr1 = tmp[1][k].re, si1 = tmp[1][k].im;
            const double sr2 = tmp[2][k].re, si2 = tmp[2][k].im;
            const double sr3 = tmp[3][k].re, si3 = tmp[3][k].im;
#if OZAKI_ZSME_HAVE_GCD_NEON
            const float64x2_t vr0 = vdupq_n_f64(sr0), vi0 = vdupq_n_f64(si0);
            const float64x2_t vr1 = vdupq_n_f64(sr1), vi1 = vdupq_n_f64(si1);
            const float64x2_t vr2 = vdupq_n_f64(sr2), vi2 = vdupq_n_f64(si2);
            const float64x2_t vr3 = vdupq_n_f64(sr3), vi3 = vdupq_n_f64(si3);
            int i = k + 1;
            for (; i + 1 < m; i += 2) {
                const float64x2x2_t lv = vld2q_f64((const double *)(lk + i));
                float64x2x2_t t0 = vld2q_f64((const double *)(tmp[0] + i));
                float64x2x2_t t1 = vld2q_f64((const double *)(tmp[1] + i));
                float64x2x2_t t2 = vld2q_f64((const double *)(tmp[2] + i));
                float64x2x2_t t3 = vld2q_f64((const double *)(tmp[3] + i));
                t0.val[0] = vfmaq_f64(vfmsq_f64(t0.val[0], lv.val[0], vr0), lv.val[1], vi0);
                t0.val[1] = vfmsq_f64(vfmsq_f64(t0.val[1], lv.val[0], vi0), lv.val[1], vr0);
                t1.val[0] = vfmaq_f64(vfmsq_f64(t1.val[0], lv.val[0], vr1), lv.val[1], vi1);
                t1.val[1] = vfmsq_f64(vfmsq_f64(t1.val[1], lv.val[0], vi1), lv.val[1], vr1);
                t2.val[0] = vfmaq_f64(vfmsq_f64(t2.val[0], lv.val[0], vr2), lv.val[1], vi2);
                t2.val[1] = vfmsq_f64(vfmsq_f64(t2.val[1], lv.val[0], vi2), lv.val[1], vr2);
                t3.val[0] = vfmaq_f64(vfmsq_f64(t3.val[0], lv.val[0], vr3), lv.val[1], vi3);
                t3.val[1] = vfmsq_f64(vfmsq_f64(t3.val[1], lv.val[0], vi3), lv.val[1], vr3);
                vst2q_f64((double *)(tmp[0] + i), t0);
                vst2q_f64((double *)(tmp[1] + i), t1);
                vst2q_f64((double *)(tmp[2] + i), t2);
                vst2q_f64((double *)(tmp[3] + i), t3);
            }
            if (i < m) {
                const double lr = lk[i].re, li = lk[i].im;
                tmp[0][i].re -= (lr * sr0 - li * si0); tmp[0][i].im -= (lr * si0 + li * sr0);
                tmp[1][i].re -= (lr * sr1 - li * si1); tmp[1][i].im -= (lr * si1 + li * sr1);
                tmp[2][i].re -= (lr * sr2 - li * si2); tmp[2][i].im -= (lr * si2 + li * sr2);
                tmp[3][i].re -= (lr * sr3 - li * si3); tmp[3][i].im -= (lr * si3 + li * sr3);
            }
#else
            for (int i = k + 1; i < m; ++i) {
                const double lr = lk[i].re, li = lk[i].im;
                tmp[0][i].re -= (lr * sr0 - li * si0); tmp[0][i].im -= (lr * si0 + li * sr0);
                tmp[1][i].re -= (lr * sr1 - li * si1); tmp[1][i].im -= (lr * si1 + li * sr1);
                tmp[2][i].re -= (lr * sr2 - li * si2); tmp[2][i].im -= (lr * si2 + li * sr2);
                tmp[3][i].re -= (lr * sr3 - li * si3); tmp[3][i].im -= (lr * si3 + li * sr3);
            }
#endif
        }
        memcpy(b0, tmp[0], m_sz * sizeof(ozaki_complex64_t));
        memcpy(b1, tmp[1], m_sz * sizeof(ozaki_complex64_t));
        memcpy(b2, tmp[2], m_sz * sizeof(ozaki_complex64_t));
        memcpy(b3, tmp[3], m_sz * sizeof(ozaki_complex64_t));
    }
    for (; c < c1; ++c) {
        ozaki_complex64_t *bc = B + c * ldb_sz;
        memcpy(tmp[0], bc, m_sz * sizeof(ozaki_complex64_t));
        for (int k = 0; k < m; ++k) {
            const double sr = tmp[0][k].re, si = tmp[0][k].im;
            if (sr == 0.0 && si == 0.0) continue;
            const ozaki_complex64_t *lk = lp_ptr + (size_t)k * m_sz;
            for (int i = k + 1; i < m; ++i) {
                tmp[0][i].re -= (lk[i].re * sr - lk[i].im * si);
                tmp[0][i].im -= (lk[i].re * si + lk[i].im * sr);
            }
        }
        memcpy(bc, tmp[0], m_sz * sizeof(ozaki_complex64_t));
    }
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    int m;
    size_t n_sz;
    const ozaki_complex64_t *lp_ptr;
    ozaki_complex64_t *B;
    size_t ldb_sz;
} ztrsm_lu_leaf_team_ctx_t;

static void ztrsm_lu_leaf_team_worker(int tid, int nthreads, void *opaque) {
    const ztrsm_lu_leaf_team_ctx_t *ctx = (const ztrsm_lu_leaf_team_ctx_t *)opaque;
    const size_t c0 = (ctx->n_sz * (size_t)tid) / (size_t)nthreads;
    const size_t c1 = (ctx->n_sz * (size_t)(tid + 1)) / (size_t)nthreads;
    if (c0 < c1) {
        ztrsm_left_lower_unit_leaf_range(ctx->m, c0, c1, ctx->lp_ptr, ctx->B, ctx->ldb_sz);
    }
}
#endif

static void ztrsm_left_lower_unit_leaf(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    ozaki_complex64_t lp[ZSME_LEFT_TRSM_BLOCK * ZSME_LEFT_TRSM_BLOCK];
    for (int k = 0; k < m; ++k) {
        const ozaki_complex64_t *lk = L + (size_t)k * (size_t)ldl;
        ozaki_complex64_t *dst = lp + (size_t)k * (size_t)m;
        for (int i = k + 1; i < m; ++i) dst[i] = lk[i];
    }
    const size_t ldb_sz = (size_t)ldb;
    const size_t n_sz = (size_t)n;
#if OZAKI_ZSME_HAVE_GCD_NEON
    if (n >= 128) {
        ztrsm_lu_leaf_team_ctx_t ctx = {m, n_sz, lp, B, ldb_sz};
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, ztrsm_lu_leaf_team_worker, &ctx) == 0) {
            return;
        }
        const ozaki_complex64_t *lp_ptr = lp;
        const size_t chunk = 32u;
        const size_t nchunks = (n_sz + chunk - 1u) / chunk;
        ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
            const size_t c0 = ch * chunk;
            const size_t c1 = z_min_sz(c0 + chunk, n_sz);
            ztrsm_left_lower_unit_leaf_range(m, c0, c1, lp_ptr, B, ldb_sz);
        });
        return;
    }
#endif
    ztrsm_left_lower_unit_leaf_range(m, 0u, n_sz, lp, B, ldb_sz);
}

static void ztrsm_left_lower_notrans_leaf(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    ozaki_complex64_t diag[ZSME_LEFT_TRSM_BLOCK];
    ozaki_complex64_t lp[ZSME_LEFT_TRSM_BLOCK * ZSME_LEFT_TRSM_BLOCK];
    for (int k = 0; k < m; ++k) {
        const ozaki_complex64_t *lk = L + (size_t)k * (size_t)ldl;
        diag[k] = lk[k];
        ozaki_complex64_t *dst = lp + (size_t)k * (size_t)m;
        for (int i = k + 1; i < m; ++i) dst[i] = lk[i];
    }
    const size_t ldb_sz = (size_t)ldb;
    const size_t m_sz = (size_t)m;
    for (int c = 0; c < n; ++c) {
        ozaki_complex64_t *bc = B + (size_t)c * ldb_sz;
        for (int k = 0; k < m; ++k) {
            const ozaki_complex64_t dk = diag[k];
            const ozaki_complex64_t xk = (dk.im == 0.0)
                ? (ozaki_complex64_t){bc[k].re / dk.re, bc[k].im / dk.re}
                : z_div(bc[k], dk);
            bc[k] = xk;
            if (xk.re == 0.0 && xk.im == 0.0) continue;
            const ozaki_complex64_t *lk = lp + (size_t)k * m_sz;
            for (int i = k + 1; i < m; ++i) {
                bc[i].re -= (lk[i].re * xk.re - lk[i].im * xk.im);
                bc[i].im -= (lk[i].re * xk.im + lk[i].im * xk.re);
            }
        }
    }
}

static void ztrsm_left_lower_conjtrans_leaf(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    const size_t ldl_sz = (size_t)ldl;
    const size_t ldb_sz = (size_t)ldb;
    for (int c = 0; c < n; ++c) {
        ozaki_complex64_t *bc = B + (size_t)c * ldb_sz;
        for (int i = m - 1; i >= 0; --i) {
            const ozaki_complex64_t *li = L + (size_t)i * ldl_sz;
            double sr = bc[i].re;
            double si = bc[i].im;
            for (int k = i + 1; k < m; ++k) {
                const double lr = li[k].re;
                const double lmi = -li[k].im;
                const double xr = bc[k].re;
                const double xi = bc[k].im;
                sr -= (lr * xr - lmi * xi);
                si -= (lr * xi + lmi * xr);
            }
            const ozaki_complex64_t dconj = z_conj(li[i]);
            bc[i] = (dconj.im == 0.0)
                ? (ozaki_complex64_t){sr / dconj.re, si / dconj.re}
                : z_div((ozaki_complex64_t){sr, si}, dconj);
        }
    }
}

static void ztrsm_left_upper_leaf(
    int m, int n, const ozaki_complex64_t *U, int ldu, ozaki_complex64_t *B, int ldb) {
    const size_t ldu_sz = (size_t)ldu;
    const size_t ldb_sz = (size_t)ldb;
    for (int c = 0; c < n; ++c) {
        ozaki_complex64_t *bc = B + (size_t)c * ldb_sz;
        for (int k = m - 1; k >= 0; --k) {
            const ozaki_complex64_t *uk = U + (size_t)k * ldu_sz;
            const ozaki_complex64_t xk = z_div(bc[k], uk[k]);
            bc[k] = xk;
            if (xk.re == 0.0 && xk.im == 0.0) continue;
            for (int i = 0; i < k; ++i) {
                bc[i].re -= (uk[i].re * xk.re - uk[i].im * xk.im);
                bc[i].im -= (uk[i].re * xk.im + uk[i].im * xk.re);
            }
        }
    }
}

/* ============================================================================
 * Zero-Spill Lane-FMA + 6-Super-Core Barrier Team Complex Tall-Panel LU Leaf
 * ============================================================================ */

static void zgetrf_leaf_update_rows(
    ozaki_complex64_t *buf, size_t ld, int jb0, int kb,
    int c_start, int c_end, int r0, int r1) {
    if (r0 >= r1) return;
    const ozaki_complex64_t *L_cols[8];
    for (int k = 0; k < kb; ++k) {
        L_cols[k] = buf + (size_t)(jb0 + k) * ld;
    }
    int c = c_start;
#if OZAKI_ZSME_HAVE_GCD_NEON
    /* 2-column unrolled lane-FMA: 16 vector regs for u0[8],u1[8] + 6 live regs = 22 <= 32 (ZERO SPILLS!) */
    for (; c + 1 < c_end; c += 2) {
        ozaki_complex64_t *c0 = buf + (size_t)(c + 0) * ld;
        ozaki_complex64_t *c1 = buf + (size_t)(c + 1) * ld;
        float64x2_t u0[8], u1[8];
        double ur0[8], ui0[8], ur1[8], ui1[8];
        for (int k = 0; k < kb; ++k) {
            ur0[k] = c0[jb0 + k].re; ui0[k] = c0[jb0 + k].im;
            ur1[k] = c1[jb0 + k].re; ui1[k] = c1[jb0 + k].im;
            u0[k] = vld1q_f64((const double *)(c0 + jb0 + k));
            u1[k] = vld1q_f64((const double *)(c1 + jb0 + k));
        }
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            float64x2x2_t a0 = vld2q_f64((const double *)(c0 + r));
            float64x2x2_t a1 = vld2q_f64((const double *)(c1 + r));
            for (int k = 0; k < kb; ++k) {
                const float64x2x2_t lv = vld2q_f64((const double *)(L_cols[k] + r));
                a0.val[0] = vfmaq_laneq_f64(vfmsq_laneq_f64(a0.val[0], lv.val[0], u0[k], 0), lv.val[1], u0[k], 1);
                a0.val[1] = vfmsq_laneq_f64(vfmsq_laneq_f64(a0.val[1], lv.val[0], u0[k], 1), lv.val[1], u0[k], 0);
                a1.val[0] = vfmaq_laneq_f64(vfmsq_laneq_f64(a1.val[0], lv.val[0], u1[k], 0), lv.val[1], u1[k], 1);
                a1.val[1] = vfmsq_laneq_f64(vfmsq_laneq_f64(a1.val[1], lv.val[0], u1[k], 1), lv.val[1], u1[k], 0);
            }
            vst2q_f64((double *)(c0 + r), a0);
            vst2q_f64((double *)(c1 + r), a1);
        }
        if (r < r1) {
            double x0r = c0[r].re, x0i = c0[r].im, x1r = c1[r].re, x1i = c1[r].im;
            for (int k = 0; k < kb; ++k) {
                const double lr = L_cols[k][r].re, li = L_cols[k][r].im;
                x0r -= (lr * ur0[k] - li * ui0[k]); x0i -= (lr * ui0[k] + li * ur0[k]);
                x1r -= (lr * ur1[k] - li * ui1[k]); x1i -= (lr * ui1[k] + li * ur1[k]);
            }
            c0[r].re = x0r; c0[r].im = x0i; c1[r].re = x1r; c1[r].im = x1i;
        }
    }
#endif
    for (; c < c_end; ++c) {
        ozaki_complex64_t *cc = buf + (size_t)c * ld;
        double ur[8], ui[8];
        for (int k = 0; k < kb; ++k) {
            ur[k] = cc[jb0 + k].re;
            ui[k] = cc[jb0 + k].im;
        }
#if OZAKI_ZSME_HAVE_GCD_NEON
        float64x2_t uc[8];
        for (int k = 0; k < kb; ++k) {
            uc[k] = vld1q_f64((const double *)(cc + jb0 + k));
        }
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            float64x2x2_t av = vld2q_f64((const double *)(cc + r));
            for (int k = 0; k < kb; ++k) {
                const float64x2x2_t lv = vld2q_f64((const double *)(L_cols[k] + r));
                av.val[0] = vfmaq_laneq_f64(vfmsq_laneq_f64(av.val[0], lv.val[0], uc[k], 0), lv.val[1], uc[k], 1);
                av.val[1] = vfmsq_laneq_f64(vfmsq_laneq_f64(av.val[1], lv.val[0], uc[k], 1), lv.val[1], uc[k], 0);
            }
            vst2q_f64((double *)(cc + r), av);
        }
        if (r < r1) {
            double vr = cc[r].re, vi = cc[r].im;
            for (int k = 0; k < kb; ++k) {
                const double lr = L_cols[k][r].re, li = L_cols[k][r].im;
                vr -= (lr * ur[k] - li * ui[k]);
                vi -= (lr * ui[k] + li * ur[k]);
            }
            cc[r].re = vr; cc[r].im = vi;
        }
#else
        for (int r = r0; r < r1; ++r) {
            double vr = cc[r].re, vi = cc[r].im;
            for (int k = 0; k < kb; ++k) {
                const double lr = L_cols[k][r].re, li = L_cols[k][r].im;
                vr -= (lr * ur[k] - li * ui[k]);
                vi -= (lr * ui[k] + li * ur[k]);
            }
            cc[r].re = vr; cc[r].im = vi;
        }
#endif
    }
}

/* Scan column cj[start..end) for argmax |Re|+|Im| with exact lowest-index tie-breaking. */
static void z_izamax_neon_range(
    const ozaki_complex64_t *cj, int start, int end,
    double *out_max, int *out_piv) {
    if (start >= end) {
        *out_max = -1.0;
        *out_piv = -1;
        return;
    }
    int piv = start;
    double max_abs = z_abs1(cj[start]);
    int i = start + 1;
#if OZAKI_ZSME_HAVE_GCD_NEON
    while (i + 16 <= end) {
        float64x2_t m0 = vdupq_n_f64(0.0);
        float64x2_t m1 = vdupq_n_f64(0.0);
        for (int r = i; r < i + 16; r += 4) {
            const float64x2x2_t z0 = vld2q_f64((const double *)(cj + r));
            const float64x2x2_t z1 = vld2q_f64((const double *)(cj + r + 2));
            m0 = vmaxnmq_f64(m0, vaddq_f64(vabsq_f64(z0.val[0]), vabsq_f64(z0.val[1])));
            m1 = vmaxnmq_f64(m1, vaddq_f64(vabsq_f64(z1.val[0]), vabsq_f64(z1.val[1])));
        }
        const double blk_max = vmaxnmvq_f64(vmaxnmq_f64(m0, m1));
        if (blk_max > max_abs) {
            for (int r = i; r < i + 16; ++r) {
                const double v = z_abs1(cj[r]);
                if (v > max_abs) {
                    max_abs = v;
                    piv = r;
                }
            }
        }
        i += 16;
    }
#endif
    for (; i < end; ++i) {
        const double v = z_abs1(cj[i]);
        if (v > max_abs) {
            max_abs = v;
            piv = i;
        }
    }
    *out_max = max_abs;
    *out_piv = piv;
}

/* Fused single-pass scale + mini-panel rank-1 update over rows [r0, r1) keeping
 * scaled L(r, j) hot in NEON registers (ZERO reload of column j!). */
static void zgetrf_scale_and_rank1_rows(
    ozaki_complex64_t *buf, size_t ld, int j, int jb_end,
    ozaki_complex64_t diag, bool fast_inv, ozaki_complex64_t inv,
    const ozaki_complex64_t *u_row, int r0, int r1) {
    if (r0 >= r1) return;
    ozaki_complex64_t *cj = buf + (size_t)j * ld;
    const int rem_cols = jb_end - (j + 1);
    ozaki_complex64_t *cols[7];
    double sur[7], sui[7];
#if OZAKI_ZSME_HAVE_GCD_NEON
    float64x2_t vu[7];
#endif
    int active = 0;
    for (int c = 0; c < rem_cols; ++c) {
        const double ur = u_row[c].re;
        const double ui = u_row[c].im;
        if (ur != 0.0 || ui != 0.0) {
            cols[active] = buf + (size_t)(j + 1 + c) * ld;
            sur[active] = ur;
            sui[active] = ui;
#if OZAKI_ZSME_HAVE_GCD_NEON
            vu[active] = vld1q_f64((const double *)(u_row + c));
#endif
            ++active;
        }
    }

#if OZAKI_ZSME_HAVE_GCD_NEON
    if (fast_inv) {
        const float64x2_t vir = vdupq_n_f64(inv.re);
        const float64x2_t vii = vdupq_n_f64(inv.im);
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            const float64x2x2_t zv = vld2q_f64((const double *)(cj + r));
            float64x2x2_t lv;
            lv.val[0] = vfmsq_f64(vmulq_f64(zv.val[0], vir), zv.val[1], vii);
            lv.val[1] = vfmaq_f64(vmulq_f64(zv.val[0], vii), zv.val[1], vir);
            vst2q_f64((double *)(cj + r), lv);
            for (int a = 0; a < active; ++a) {
                ozaki_complex64_t *cc = cols[a];
                float64x2x2_t av = vld2q_f64((const double *)(cc + r));
                av.val[0] = vfmaq_laneq_f64(vfmsq_laneq_f64(av.val[0], lv.val[0], vu[a], 0), lv.val[1], vu[a], 1);
                av.val[1] = vfmsq_laneq_f64(vfmsq_laneq_f64(av.val[1], lv.val[0], vu[a], 1), lv.val[1], vu[a], 0);
                vst2q_f64((double *)(cc + r), av);
            }
        }
        if (r < r1) {
            const ozaki_complex64_t lv = z_mul(cj[r], inv);
            cj[r] = lv;
            for (int a = 0; a < active; ++a) {
                cols[a][r].re -= (lv.re * sur[a] - lv.im * sui[a]);
                cols[a][r].im -= (lv.re * sui[a] + lv.im * sur[a]);
            }
        }
        return;
    }
#endif
    for (int r = r0; r < r1; ++r) {
        const ozaki_complex64_t lv = fast_inv ? z_mul(cj[r], inv) : z_div(cj[r], diag);
        cj[r] = lv;
        for (int a = 0; a < active; ++a) {
            cols[a][r].re -= (lv.re * sur[a] - lv.im * sui[a]);
            cols[a][r].im -= (lv.re * sui[a] + lv.im * sur[a]);
        }
    }
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    ozaki_complex64_t *dst;
    size_t dst_ld;
    const ozaki_complex64_t *src;
    size_t src_ld;
    size_t col_bytes;
    int n;
} zcopy_cols_ctx_t;

static void zcopy_cols_worker(int tid, int nthreads, void *opaque) {
    const zcopy_cols_ctx_t *ctx = (const zcopy_cols_ctx_t *)opaque;
    const int c0 = (ctx->n * tid) / nthreads;
    const int c1 = (ctx->n * (tid + 1)) / nthreads;
    for (int c = c0; c < c1; ++c) {
        memcpy(ctx->dst + (size_t)c * ctx->dst_ld,
               ctx->src + (size_t)c * ctx->src_ld,
               ctx->col_bytes);
    }
}

static void zcopy_panel_cols(
    ozaki_complex64_t *dst, size_t dst_ld,
    const ozaki_complex64_t *src, size_t src_ld, int m, int n) {
    const size_t col_bytes = (size_t)m * sizeof(ozaki_complex64_t);
    if ((uint64_t)m * (uint64_t)n >= 32768ULL && n >= 8) {
        zcopy_cols_ctx_t ctx = {dst, dst_ld, src, src_ld, col_bytes, n};
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, zcopy_cols_worker, &ctx) == 0) {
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

typedef struct {
    ozaki_complex64_t *buf;
    size_t ld;
    int m;
    int n;
    int k_min;
    int *ipiv;
    int info;
    bool entered_full_width;
    ozaki_complex64_t cur_diag;
    bool cur_fast_inv;
    ozaki_complex64_t cur_inv;
    ozaki_complex64_t cur_u[8];
    double local_max[ZSME_ALL_TEAM_MAX];
    int local_piv[ZSME_ALL_TEAM_MAX];
    zsme_team_barrier_t bar;
} zgetrf_leaf_team_ctx_t;

static void zgetrf_leaf_team_worker(int tid, int nthreads, void *opaque) {
    zgetrf_leaf_team_ctx_t *ctx = (zgetrf_leaf_team_ctx_t *)opaque;
    if (nthreads != ctx->bar.nthreads) return;
    if (tid == 0) ctx->entered_full_width = true;
    ozaki_complex64_t *buf = ctx->buf;
    const size_t ld = ctx->ld;
    const int m = ctx->m;
    const int n = ctx->n;
    const int k_min = ctx->k_min;
    int *ipiv = ctx->ipiv;

    const int r0 = (tid == 0) ? 0 : (((m * tid) / nthreads) & ~1);
    const int r1 = (tid == nthreads - 1) ? m : (((m * (tid + 1)) / nthreads) & ~1);
    int local_sense = 0;

    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = z_min_int(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        for (int j = jb0; j < jb_end; ++j) {
            const ozaki_complex64_t *cj = buf + (size_t)j * ld;
            const int sr = (r0 > j) ? r0 : j;
            z_izamax_neon_range(cj, sr, r1, &ctx->local_max[tid], &ctx->local_piv[tid]);

            zsme_team_barrier_wait(&ctx->bar, &local_sense);

            if (tid == 0) {
                int piv = j;
                double max_abs = z_abs1(cj[j]);
                for (int t = 0; t < nthreads; ++t) {
                    if (ctx->local_piv[t] >= 0 && ctx->local_max[t] > max_abs) {
                        max_abs = ctx->local_max[t];
                        piv = ctx->local_piv[t];
                    }
                }
                ipiv[j] = piv;
                if (piv != j) {
                    for (int c = jb0; c < jb_end; ++c) {
                        ozaki_complex64_t *col = buf + (size_t)c * ld;
                        const ozaki_complex64_t tmp = col[j];
                        col[j] = col[piv];
                        col[piv] = tmp;
                    }
                }
                const ozaki_complex64_t diag = buf[(size_t)j * ld + (size_t)j];
                ctx->cur_diag = diag;
                if (diag.re == 0.0 && diag.im == 0.0) {
                    if (ctx->info == 0) ctx->info = j + 1;
                    ctx->cur_fast_inv = false;
                } else {
                    const double mag = fmax(fabs(diag.re), fabs(diag.im));
                    ctx->cur_fast_inv = (mag >= 1e-150 && mag <= 1e150);
                    ctx->cur_inv = ctx->cur_fast_inv
                        ? z_div((ozaki_complex64_t){1.0, 0.0}, diag)
                        : (ozaki_complex64_t){0.0, 0.0};
                    for (int c = j + 1; c < jb_end; ++c) {
                        ctx->cur_u[c - (j + 1)] = buf[(size_t)c * ld + (size_t)j];
                    }
                }
            }

            zsme_team_barrier_wait(&ctx->bar, &local_sense);

            const ozaki_complex64_t diag = ctx->cur_diag;
            if ((diag.re != 0.0 || diag.im != 0.0) && j + 1 < m) {
                const int ur0 = (r0 > j + 1) ? r0 : (j + 1);
                zgetrf_scale_and_rank1_rows(
                    buf, ld, j, jb_end, diag, ctx->cur_fast_inv, ctx->cur_inv,
                    ctx->cur_u, ur0, r1);
            }

            zsme_team_barrier_wait(&ctx->bar, &local_sense);
        }

        if (jb0 > 0) {
            const int lc0 = (jb0 * tid) / nthreads;
            const int lc1 = (jb0 * (tid + 1)) / nthreads;
            for (int c = lc0; c < lc1; ++c) {
                ozaki_complex64_t *col = buf + (size_t)c * ld;
                for (int j = jb0; j < jb_end; ++j) {
                    const int piv = ipiv[j];
                    if (piv != j) {
                        const ozaki_complex64_t tmp = col[j];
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
                ozaki_complex64_t *col = buf + (size_t)c * ld;
                for (int j = jb0; j < jb_end; ++j) {
                    const int piv = ipiv[j];
                    if (piv != j) {
                        const ozaki_complex64_t tmp = col[j];
                        col[j] = col[piv];
                        col[piv] = tmp;
                    }
                }
                ozaki_complex64_t *ucol = col + jb0;
                for (int k = 0; k < kb; ++k) {
                    const double sr = ucol[k].re, si = ucol[k].im;
                    if (sr == 0.0 && si == 0.0) continue;
                    const ozaki_complex64_t *lk = buf + (size_t)(jb0 + k) * ld + jb0;
                    for (int i = k + 1; i < kb; ++i) {
                        ucol[i].re -= (lk[i].re * sr - lk[i].im * si);
                        ucol[i].im -= (lk[i].re * si + lk[i].im * sr);
                    }
                }
            }
        }

        zsme_team_barrier_wait(&ctx->bar, &local_sense);

        if (n_right > 0 && jb_end < m) {
            const int tr0 = (r0 > jb_end) ? r0 : jb_end;
            zgetrf_leaf_update_rows(buf, ld, jb0, kb, jb_end, n, tr0, r1);
            zsme_team_barrier_wait(&ctx->bar, &local_sense);
        }
    }
}
#endif

static int zgetrf_panel_leaf(
    int m, int n, ozaki_complex64_t *A, int lda, int *ipiv, bool in_packed_buf) {
    const int k_min = z_min_int(m, n);
    ozaki_complex64_t *buf = A;
    size_t ld = (size_t)lda;
    ozaki_complex64_t stack_buf[136 * ZSME_GETRF_PANEL_BLOCK];
    bool heap_buf = false;
    bool borrowed = false;
    const bool need_copy = !in_packed_buf;

    if (need_copy) {
        ld = ((size_t)m + 7u) & ~(size_t)7u;
        if (ld == 0u) ld = 8u;
        if ((ld & 63u) == 0u) ld += 8u;
        if (ld <= 136u && n <= ZSME_GETRF_PANEL_BLOCK) {
            buf = stack_buf;
        } else {
            if ((size_t)n > SIZE_MAX / (ld * sizeof(ozaki_complex64_t))) return -2;
            buf = z_acquire_panel_scratch(ld * (size_t)n, &borrowed);
            if (!buf) return -2;
            heap_buf = true;
        }
#if OZAKI_ZSME_HAVE_GCD_NEON
        zcopy_panel_cols(buf, ld, A, (size_t)lda, m, n);
#else
        for (int c = 0; c < n; ++c) {
            memcpy(buf + (size_t)c * ld, A + (size_t)c * (size_t)lda,
                   (size_t)m * sizeof(ozaki_complex64_t));
        }
#endif
    }

    int info = 0;
#if OZAKI_ZSME_HAVE_GCD_NEON
    if (m >= 1024 && k_min >= 8) {
        int sme = 0, neon = 0;
        ozaki_cpu_sme_neon_get_config(NULL, &sme, &neon);
        const int total_workers = sme + neon;
        int panel_cap = ZSME_PANEL_TEAM_MAX;
        const char *env_pt = getenv("OZAKI_ZPANEL_TEAM");
        if (env_pt && env_pt[0] != '\0') {
            char *endp = NULL;
            long v = strtol(env_pt, &endp, 10);
            if (endp && *endp == '\0' && v >= 1 && v <= ZSME_ALL_TEAM_MAX) {
                panel_cap = (int)v;
            }
        }
        const int team_n = z_min_int(panel_cap, total_workers > 0 ? total_workers : 1);
        if (team_n >= 2) {
            zgetrf_leaf_team_ctx_t ctx;
            memset(&ctx, 0, sizeof(ctx));
            ctx.buf = buf;
            ctx.ld = ld;
            ctx.m = m;
            ctx.n = n;
            ctx.k_min = k_min;
            ctx.ipiv = ipiv;
            zsme_team_barrier_init(&ctx.bar, team_n);
            if (ozaki_sme_run_team(team_n, zgetrf_leaf_team_worker, &ctx) == 0 &&
                ctx.entered_full_width) {
                info = ctx.info;
                if (need_copy) {
                    zcopy_panel_cols(A, (size_t)lda, buf, ld, m, n);
                    if (heap_buf) z_release_panel_scratch(buf, borrowed);
                }
                return info;
            }
        }
    }
#endif

    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = z_min_int(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        for (int j = jb0; j < jb_end; ++j) {
            ozaki_complex64_t *cj = buf + (size_t)j * ld;
            double max_abs = 0.0;
            int piv = j;
            z_izamax_neon_range(cj, j, m, &max_abs, &piv);
            ipiv[j] = piv;
            if (piv != j) {
                for (int c = jb0; c < jb_end; ++c) {
                    ozaki_complex64_t *col = buf + (size_t)c * ld;
                    const ozaki_complex64_t tmp = col[j];
                    col[j] = col[piv];
                    col[piv] = tmp;
                }
            }
            const ozaki_complex64_t diag = cj[j];
            if (diag.re == 0.0 && diag.im == 0.0) {
                if (info == 0) info = j + 1;
                continue;
            }
            if (j + 1 >= m) continue;

            const double mag = fmax(fabs(diag.re), fabs(diag.im));
            const bool fast_inv = (mag >= 1e-150 && mag <= 1e150);
            const ozaki_complex64_t inv = fast_inv
                ? z_div((ozaki_complex64_t){1.0, 0.0}, diag)
                : (ozaki_complex64_t){0.0, 0.0};
            ozaki_complex64_t u_row[8];
            for (int c = j + 1; c < jb_end; ++c) {
                u_row[c - (j + 1)] = buf[(size_t)c * ld + (size_t)j];
            }
            zgetrf_scale_and_rank1_rows(buf, ld, j, jb_end, diag, fast_inv, inv, u_row, j + 1, m);
        }

        for (int c = 0; c < jb0; ++c) {
            ozaki_complex64_t *col = buf + (size_t)c * ld;
            for (int j = jb0; j < jb_end; ++j) {
                const int piv = ipiv[j];
                if (piv != j) {
                    const ozaki_complex64_t tmp = col[j];
                    col[j] = col[piv];
                    col[piv] = tmp;
                }
            }
        }
        const int n_right = n - jb_end;
        if (n_right > 0) {
            for (int c = jb_end; c < n; ++c) {
                ozaki_complex64_t *col = buf + (size_t)c * ld;
                for (int j = jb0; j < jb_end; ++j) {
                    const int piv = ipiv[j];
                    if (piv != j) {
                        const ozaki_complex64_t tmp = col[j];
                        col[j] = col[piv];
                        col[piv] = tmp;
                    }
                }
            }
            for (int c = jb_end; c < n; ++c) {
                ozaki_complex64_t *col = buf + (size_t)c * ld + jb0;
                for (int k = 0; k < kb; ++k) {
                    const double sr = col[k].re, si = col[k].im;
                    if (sr == 0.0 && si == 0.0) continue;
                    const ozaki_complex64_t *lk = buf + (size_t)(jb0 + k) * ld + jb0;
                    for (int i = k + 1; i < kb; ++i) {
                        col[i].re -= (lk[i].re * sr - lk[i].im * si);
                        col[i].im -= (lk[i].re * si + lk[i].im * sr);
                    }
                }
            }
            const int m_rem = m - jb_end;
            if (m_rem > 0) {
#if OZAKI_ZSME_HAVE_GCD_NEON
                if (m_rem >= 1024 && n_right >= 4) {
                    const size_t r_chunk = 512u;
                    const size_t nchunks = ((size_t)m_rem + r_chunk - 1u) / r_chunk;
                    ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
                        const int r0 = jb_end + (int)(ch * r_chunk);
                        const int r1 = z_min_int(r0 + (int)r_chunk, m);
                        zgetrf_leaf_update_rows(buf, ld, jb0, kb, jb_end, n, r0, r1);
                    });
                } else
#endif
                {
                    zgetrf_leaf_update_rows(buf, ld, jb0, kb, jb_end, n, jb_end, m);
                }
            }
        }
    }

    if (need_copy) {
#if OZAKI_ZSME_HAVE_GCD_NEON
        zcopy_panel_cols(A, (size_t)lda, buf, ld, m, n);
#else
        for (int c = 0; c < n; ++c) {
            memcpy(A + (size_t)c * (size_t)lda, buf + (size_t)c * ld,
                   (size_t)m * sizeof(ozaki_complex64_t));
        }
#endif
        if (heap_buf) z_release_panel_scratch(buf, borrowed);
    }
    return info;
}

/* ============================================================================
 * Single-Deinterleave Planar Recursive Complex TRSMs (Left Lower Unit & Right
 * Lower ConjTrans): Deinterleaves L and B ONCE per slab instead of at every
 * recursive GEMM level (~4-8x less memory traffic + pure vld1q_f64 NEON leaves
 * + 2-buffer 3M / zero-temp 4M SME updates + ozaki_sme_run_team(18)!)
 * ============================================================================ */

static void deinterleave_lower_tri_planar(
    int n, const ozaki_complex64_t *L, int ldl, bool conj, bool include_diag,
    double *Lr, double *Li, double *Ls) {
    const double im_sign = conj ? -1.0 : 1.0;
    const size_t n_sz = (size_t)n;
    const size_t ldl_sz = (size_t)ldl;
#if OZAKI_ZSME_HAVE_GCD_NEON
    const float64x2_t vsign = vdupq_n_f64(im_sign);
#endif
    for (size_t k = 0; k < n_sz; ++k) {
        const size_t start = include_diag ? k : (k + 1u);
        double *dr = Lr + k * n_sz;
        double *di = Li + k * n_sz;
        double *ds = Ls + k * n_sz;
        if (start > 0u) {
            memset(dr, 0, start * sizeof(double));
            memset(di, 0, start * sizeof(double));
            memset(ds, 0, start * sizeof(double));
        }
        const ozaki_complex64_t *sc = L + k * ldl_sz;
        size_t i = start;
#if OZAKI_ZSME_HAVE_GCD_NEON
        for (; i + 1u < n_sz; i += 2u) {
            const float64x2x2_t z = vld2q_f64((const double *)(sc + i));
            const float64x2_t vr = z.val[0];
            const float64x2_t vi = vmulq_f64(z.val[1], vsign);
            vst1q_f64(dr + i, vr);
            vst1q_f64(di + i, vi);
            vst1q_f64(ds + i, vaddq_f64(vr, vi));
        }
#endif
        for (; i < n_sz; ++i) {
            const double r = sc[i].re;
            const double im = sc[i].im * im_sign;
            dr[i] = r;
            di[i] = im;
            ds[i] = r + im;
        }
    }
}

static void planar_sum_and_scan_range(
    size_t c0, size_t c1, size_t m_sz, size_t ldx_sz,
    const double *Xr, const double *Xi, double *Xs_opt,
    double *out_mre, double *out_mim, unsigned char *out_fin) {
    double mre = 0.0, mim = 0.0;
    bool fin = true;
#if OZAKI_ZSME_HAVE_GCD_NEON
    const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    float64x2_t vmax_r = vdupq_n_f64(0.0);
    float64x2_t vmax_i = vdupq_n_f64(0.0);
    uint64x2_t bad = vdupq_n_u64(0ULL);
    for (size_t c = c0; c < c1; ++c) {
        const double *sr = Xr + c * ldx_sz;
        const double *si = Xi + c * ldx_sz;
        double *ds = Xs_opt ? (Xs_opt + c * m_sz) : NULL;
        size_t i = 0;
        for (; i + 1u < m_sz; i += 2u) {
            const float64x2_t vr = vld1q_f64(sr + i);
            const float64x2_t vi = vld1q_f64(si + i);
            if (ds) vst1q_f64(ds + i, vaddq_f64(vr, vi));
            vmax_r = vmaxnmq_f64(vmax_r, vabsq_f64(vr));
            vmax_i = vmaxnmq_f64(vmax_i, vabsq_f64(vi));
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(vr), exp_mask), exp_mask));
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(vi), exp_mask), exp_mask));
        }
        if (i < m_sz) {
            const double r = sr[i], im = si[i];
            if (ds) ds[i] = r + im;
            if (!isfinite(r) || !isfinite(im)) fin = false;
            const double ar = fabs(r), ai = fabs(im);
            if (ar > mre) mre = ar;
            if (ai > mim) mim = ai;
        }
    }
    if ((vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1)) != 0ULL) fin = false;
    const double lr = vmaxnmvq_f64(vmax_r);
    const double li = vmaxnmvq_f64(vmax_i);
    if (lr > mre) mre = lr;
    if (li > mim) mim = li;
#else
    for (size_t c = c0; c < c1; ++c) {
        const double *sr = Xr + c * ldx_sz;
        const double *si = Xi + c * ldx_sz;
        double *ds = Xs_opt ? (Xs_opt + c * m_sz) : NULL;
        for (size_t i = 0; i < m_sz; ++i) {
            const double r = sr[i], im = si[i];
            if (ds) ds[i] = r + im;
            if (!isfinite(r) || !isfinite(im)) fin = false;
            const double ar = fabs(r), ai = fabs(im);
            if (ar > mre) mre = ar;
            if (ai > mim) mim = ai;
        }
    }
#endif
    *out_mre = mre;
    *out_mim = mim;
    *out_fin = fin ? 1u : 0u;
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    size_t m_sz, n_sz, ldx_sz;
    const double *Xr, *Xi;
    double *Xs_opt;
    double mre[ZSME_ALL_TEAM_MAX];
    double mim[ZSME_ALL_TEAM_MAX];
    unsigned char fin[ZSME_ALL_TEAM_MAX];
} planar_scan_team_ctx_t;

static void planar_scan_team_worker(int tid, int nthreads, void *opaque) {
    planar_scan_team_ctx_t *ctx = (planar_scan_team_ctx_t *)opaque;
    const size_t c0 = (ctx->n_sz * (size_t)tid) / (size_t)nthreads;
    const size_t c1 = (ctx->n_sz * (size_t)(tid + 1)) / (size_t)nthreads;
    if (c0 < c1) {
        planar_sum_and_scan_range(
            c0, c1, ctx->m_sz, ctx->ldx_sz, ctx->Xr, ctx->Xi, ctx->Xs_opt,
            &ctx->mre[tid], &ctx->mim[tid], &ctx->fin[tid]);
    } else {
        ctx->mre[tid] = 0.0;
        ctx->mim[tid] = 0.0;
        ctx->fin[tid] = 1u;
    }
}
#endif

static void planar_sum_and_scan(
    int m, int n, const double *Xr, const double *Xi, int ldx, double *Xs_opt,
    double *out_max_re, double *out_max_im, bool *out_all_finite) {
    const size_t m_sz = (size_t)m;
    const size_t n_sz = (size_t)n;
    const size_t ldx_sz = (size_t)ldx;
#if OZAKI_ZSME_HAVE_GCD_NEON
    if (m_sz * n_sz >= 65536u && n_sz >= 16u) {
        planar_scan_team_ctx_t ctx;
        ctx.m_sz = m_sz; ctx.n_sz = n_sz; ctx.ldx_sz = ldx_sz;
        ctx.Xr = Xr; ctx.Xi = Xi; ctx.Xs_opt = Xs_opt;
        for (int t = 0; t < ZSME_ALL_TEAM_MAX; ++t) {
            ctx.mre[t] = 0.0; ctx.mim[t] = 0.0; ctx.fin[t] = 1u;
        }
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, planar_scan_team_worker, &ctx) == 0) {
            double mre = 0.0, mim = 0.0;
            bool fin = true;
            for (int t = 0; t < ZSME_ALL_TEAM_MAX; ++t) {
                if (ctx.mre[t] > mre) mre = ctx.mre[t];
                if (ctx.mim[t] > mim) mim = ctx.mim[t];
                if (!ctx.fin[t]) fin = false;
            }
            *out_max_re = mre;
            *out_max_im = mim;
            *out_all_finite = fin;
            return;
        }
    }
#endif
    unsigned char fin_b = 1u;
    planar_sum_and_scan_range(0u, n_sz, m_sz, ldx_sz, Xr, Xi, Xs_opt,
                              out_max_re, out_max_im, &fin_b);
    *out_all_finite = (fin_b != 0u);
}

static void planar_3m_sub_re_and_sum_range(
    size_t c0, size_t c1, size_t m_sz, size_t ldc_sz,
    double *Cr, const double *T1, double *T2) {
    for (size_t c = c0; c < c1; ++c) {
        double *cr = Cr + c * ldc_sz;
        const double *t1 = T1 + c * m_sz;
        double *t2 = T2 + c * m_sz;
        size_t i = 0;
#if OZAKI_ZSME_HAVE_GCD_NEON
        for (; i + 1u < m_sz; i += 2u) {
            const float64x2_t v1 = vld1q_f64(t1 + i);
            const float64x2_t v2 = vld1q_f64(t2 + i);
            const float64x2_t vc = vld1q_f64(cr + i);
            vst1q_f64(cr + i, vsubq_f64(vc, vsubq_f64(v1, v2)));
            vst1q_f64(t2 + i, vaddq_f64(v1, v2));
        }
#endif
        for (; i < m_sz; ++i) {
            const double v1 = t1[i], v2 = t2[i];
            cr[i] -= (v1 - v2);
            t2[i] = v1 + v2;
        }
    }
}

static void planar_3m_sub_im_range(
    size_t c0, size_t c1, size_t m_sz, size_t ldc_sz,
    double *Ci, const double *T1, const double *T2) {
    for (size_t c = c0; c < c1; ++c) {
        double *ci = Ci + c * ldc_sz;
        const double *t1 = T1 + c * m_sz;
        const double *t2 = T2 + c * m_sz;
        size_t i = 0;
#if OZAKI_ZSME_HAVE_GCD_NEON
        for (; i + 1u < m_sz; i += 2u) {
            const float64x2_t v1 = vld1q_f64(t1 + i);
            const float64x2_t v2 = vld1q_f64(t2 + i);
            const float64x2_t vc = vld1q_f64(ci + i);
            vst1q_f64(ci + i, vsubq_f64(vc, vsubq_f64(v1, v2)));
        }
#endif
        for (; i < m_sz; ++i) {
            ci[i] -= (t1[i] - t2[i]);
        }
    }
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    size_t m_sz, n_sz, ldc_sz;
    double *C;
    const double *T1;
    double *T2;
    bool is_re_pass;
} planar_3m_ep_ctx_t;

static void planar_3m_ep_team_worker(int tid, int nthreads, void *opaque) {
    const planar_3m_ep_ctx_t *ctx = (const planar_3m_ep_ctx_t *)opaque;
    const size_t c0 = (ctx->n_sz * (size_t)tid) / (size_t)nthreads;
    const size_t c1 = (ctx->n_sz * (size_t)(tid + 1)) / (size_t)nthreads;
    if (c0 < c1) {
        if (ctx->is_re_pass) {
            planar_3m_sub_re_and_sum_range(c0, c1, ctx->m_sz, ctx->ldc_sz, ctx->C, ctx->T1, ctx->T2);
        } else {
            planar_3m_sub_im_range(c0, c1, ctx->m_sz, ctx->ldc_sz, ctx->C, ctx->T1, ctx->T2);
        }
    }
}
#endif

static void planar_3m_sub_re_and_sum(
    int m, int n, double *Cr, int ldc, const double *T1, double *T2) {
    const size_t m_sz = (size_t)m, n_sz = (size_t)n, ldc_sz = (size_t)ldc;
#if OZAKI_ZSME_HAVE_GCD_NEON
    if (m_sz * n_sz >= 65536u && n_sz >= 16u) {
        planar_3m_ep_ctx_t ctx = {m_sz, n_sz, ldc_sz, Cr, T1, T2, true};
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, planar_3m_ep_team_worker, &ctx) == 0) return;
    }
#endif
    planar_3m_sub_re_and_sum_range(0u, n_sz, m_sz, ldc_sz, Cr, T1, T2);
}

static void planar_3m_sub_im(
    int m, int n, double *Ci, int ldc, const double *T1, const double *T2) {
    const size_t m_sz = (size_t)m, n_sz = (size_t)n, ldc_sz = (size_t)ldc;
#if OZAKI_ZSME_HAVE_GCD_NEON
    if (m_sz * n_sz >= 65536u && n_sz >= 16u) {
        planar_3m_ep_ctx_t ctx = {m_sz, n_sz, ldc_sz, Ci, T1, (double *)T2, false};
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, planar_3m_ep_team_worker, &ctx) == 0) return;
    }
#endif
    planar_3m_sub_im_range(0u, n_sz, m_sz, ldc_sz, Ci, T1, T2);
}

/* Computes C -= op(A) * op(B) in-place on planar (Cr, Ci) using 2-buffer 3M
 * (when Re/Im balanced & finite) or zero-temp exact 4M otherwise. */
static int planar_update_sub_gemm(
    int trans_a, int trans_b, int M, int N, int K,
    const double *Ar, const double *Ai, const double *As, int lda, int ld_as,
    double max_ar, double max_ai, bool a_fin,
    const double *Br, const double *Bi, const double *Bs, int ldb, int ld_bs,
    double max_br, double max_bi, bool b_fin,
    double *Cr, double *Ci, int ldc,
    double *T1, double *T2) {
    const bool all_fin = a_fin && b_fin;
    const bool use_3m = all_fin &&
        max_ar > 0.0 && max_ai > 0.0 && max_br > 0.0 && max_bi > 0.0 &&
        max_ar <= 1e150 && max_ai <= 1e150 &&
        max_br <= 1e150 && max_bi <= 1e150 &&
        (max_ar <= 64.0 * max_ai && max_ai <= 64.0 * max_ar) &&
        (max_br <= 64.0 * max_bi && max_bi <= 64.0 * max_br) &&
        M >= 32 && N >= 32 && K >= 32;

    if (use_3m) {
        if (real_dgemm_colmajor(trans_a, trans_b, M, N, K, 1.0, Ar, lda, Br, ldb, 0.0, T1, M) != 0 ||
            real_dgemm_colmajor(trans_a, trans_b, M, N, K, 1.0, Ai, lda, Bi, ldb, 0.0, T2, M) != 0) {
            return -1;
        }
        planar_3m_sub_re_and_sum(M, N, Cr, ldc, T1, T2);
        if (real_dgemm_colmajor(trans_a, trans_b, M, N, K, 1.0, As, ld_as, Bs, ld_bs, 0.0, T1, M) != 0) {
            return -1;
        }
        planar_3m_sub_im(M, N, Ci, ldc, T1, T2);
        return 0;
    }

    if (!all_fin || (max_ar > 0.0 && max_br > 0.0)) {
        if (real_dgemm_colmajor(trans_a, trans_b, M, N, K, -1.0, Ar, lda, Br, ldb, 1.0, Cr, ldc) != 0) return -1;
    }
    if (!all_fin || (max_ai > 0.0 && max_bi > 0.0)) {
        if (real_dgemm_colmajor(trans_a, trans_b, M, N, K, 1.0, Ai, lda, Bi, ldb, 1.0, Cr, ldc) != 0) return -1;
    }
    if (!all_fin || (max_ar > 0.0 && max_bi > 0.0)) {
        if (real_dgemm_colmajor(trans_a, trans_b, M, N, K, -1.0, Ar, lda, Bi, ldb, 1.0, Ci, ldc) != 0) return -1;
    }
    if (!all_fin || (max_ai > 0.0 && max_br > 0.0)) {
        if (real_dgemm_colmajor(trans_a, trans_b, M, N, K, -1.0, Ai, lda, Br, ldb, 1.0, Ci, ldc) != 0) return -1;
    }
    return 0;
}

/* Planar NEON leaf for X * L^H = B where (Lr, Li) already hold conj(L) = (Re(L), -Im(L)). */
static void ztrsm_right_lower_conjtrans_planar_leaf_range(
    size_t m_sz, int n, size_t t0, size_t t1,
    const double *diag_r, const double *diag_i,
    const double *lp_r, const double *lp_i,
    double *Br, double *Bi, size_t ldb_sz) {
    const size_t r_tile = 32u;
    const size_t n_sz = (size_t)n;
    double tr[ZSME_RIGHT_TRSM_BLOCK][32];
    double ti[ZSME_RIGHT_TRSM_BLOCK][32];

    for (size_t t = t0; t < t1; ++t) {
        const size_t r0 = t * r_tile;
        const size_t len = (r0 + r_tile <= m_sz) ? r_tile : (m_sz - r0);
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(tr[j], Br + j * ldb_sz + r0, len * sizeof(double));
            memcpy(ti[j], Bi + j * ldb_sz + r0, len * sizeof(double));
        }
        for (int k = 0; k < n; ++k) {
            const double dr = diag_r[k], di = diag_i[k];
            double *kr = tr[k], *ki = ti[k];
            if (di == 0.0 && fabs(dr) >= 1e-150 && fabs(dr) <= 1e150) {
                const double inv = 1.0 / dr;
                size_t r = 0;
#if OZAKI_ZSME_HAVE_GCD_NEON
                const float64x2_t vinv = vdupq_n_f64(inv);
                for (; r + 1u < len; r += 2u) {
                    vst1q_f64(kr + r, vmulq_f64(vld1q_f64(kr + r), vinv));
                    vst1q_f64(ki + r, vmulq_f64(vld1q_f64(ki + r), vinv));
                }
#endif
                for (; r < len; ++r) { kr[r] *= inv; ki[r] *= inv; }
            } else {
                const ozaki_complex64_t dconj = {dr, di};
                const double mag = fmax(fabs(dr), fabs(di));
                if (mag >= 1e-150 && mag <= 1e150) {
                    const ozaki_complex64_t inv = z_div((ozaki_complex64_t){1.0, 0.0}, dconj);
                    for (size_t r = 0; r < len; ++r) {
                        const ozaki_complex64_t v = z_mul((ozaki_complex64_t){kr[r], ki[r]}, inv);
                        kr[r] = v.re; ki[r] = v.im;
                    }
                } else {
                    for (size_t r = 0; r < len; ++r) {
                        const ozaki_complex64_t v = z_div((ozaki_complex64_t){kr[r], ki[r]}, dconj);
                        kr[r] = v.re; ki[r] = v.im;
                    }
                }
            }

            const double *lkr = lp_r + (size_t)k * n_sz;
            const double *lki = lp_i + (size_t)k * n_sz;
            for (int j = k + 1; j < n; ++j) {
                const double sr = lkr[j], si = lki[j];
                if (sr == 0.0 && si == 0.0) continue;
                double *jr = tr[j], *ji = ti[j];
                size_t r = 0;
#if OZAKI_ZSME_HAVE_GCD_NEON
                const float64x2_t vsr = vdupq_n_f64(sr);
                const float64x2_t vsi = vdupq_n_f64(si);
                for (; r + 1u < len; r += 2u) {
                    const float64x2_t vkr = vld1q_f64(kr + r);
                    const float64x2_t vki = vld1q_f64(ki + r);
                    float64x2_t vjr = vld1q_f64(jr + r);
                    float64x2_t vji = vld1q_f64(ji + r);
                    vjr = vfmaq_f64(vfmsq_f64(vjr, vkr, vsr), vki, vsi);
                    vji = vfmsq_f64(vfmsq_f64(vji, vki, vsr), vkr, vsi);
                    vst1q_f64(jr + r, vjr);
                    vst1q_f64(ji + r, vji);
                }
#endif
                for (; r < len; ++r) {
                    const double xr = kr[r], xi = ki[r];
                    jr[r] -= (xr * sr - xi * si);
                    ji[r] -= (xi * sr + xr * si);
                }
            }
        }
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(Br + j * ldb_sz + r0, tr[j], len * sizeof(double));
            memcpy(Bi + j * ldb_sz + r0, ti[j], len * sizeof(double));
        }
    }
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    size_t m_sz, ntiles, ldb_sz;
    int n;
    const double *diag_r, *diag_i, *lp_r, *lp_i;
    double *Br, *Bi;
} ztrsm_rl_planar_ctx_t;

static void ztrsm_rl_planar_team_worker(int tid, int nthreads, void *opaque) {
    const ztrsm_rl_planar_ctx_t *ctx = (const ztrsm_rl_planar_ctx_t *)opaque;
    const size_t t0 = (ctx->ntiles * (size_t)tid) / (size_t)nthreads;
    const size_t t1 = (ctx->ntiles * (size_t)(tid + 1)) / (size_t)nthreads;
    if (t0 < t1) {
        ztrsm_right_lower_conjtrans_planar_leaf_range(
            ctx->m_sz, ctx->n, t0, t1,
            ctx->diag_r, ctx->diag_i, ctx->lp_r, ctx->lp_i,
            ctx->Br, ctx->Bi, ctx->ldb_sz);
    }
}
#endif

static void ztrsm_right_lower_conjtrans_planar_leaf(
    int m, int n, const double *Lr, const double *Li, int ldl,
    double *Br, double *Bi, int ldb) {
    double diag_r[ZSME_RIGHT_TRSM_BLOCK], diag_i[ZSME_RIGHT_TRSM_BLOCK];
    double lp_r[ZSME_RIGHT_TRSM_BLOCK * ZSME_RIGHT_TRSM_BLOCK];
    double lp_i[ZSME_RIGHT_TRSM_BLOCK * ZSME_RIGHT_TRSM_BLOCK];
    for (int k = 0; k < n; ++k) {
        const double *lkr = Lr + (size_t)k * (size_t)ldl;
        const double *lki = Li + (size_t)k * (size_t)ldl;
        diag_r[k] = lkr[k];
        diag_i[k] = lki[k];
        double *dr = lp_r + (size_t)k * (size_t)n;
        double *di = lp_i + (size_t)k * (size_t)n;
        for (int j = k + 1; j < n; ++j) {
            dr[j] = lkr[j];
            di[j] = lki[j];
        }
    }
    const size_t m_sz = (size_t)m, ldb_sz = (size_t)ldb;
    const size_t ntiles = (m_sz + 31u) / 32u;
#if OZAKI_ZSME_HAVE_GCD_NEON
    if (m >= 256 && ntiles > 4u) {
        ztrsm_rl_planar_ctx_t ctx = {m_sz, ntiles, ldb_sz, n, diag_r, diag_i, lp_r, lp_i, Br, Bi};
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, ztrsm_rl_planar_team_worker, &ctx) == 0) return;
    }
#endif
    ztrsm_right_lower_conjtrans_planar_leaf_range(
        m_sz, n, 0u, ntiles, diag_r, diag_i, lp_r, lp_i, Br, Bi, ldb_sz);
}

static int ztrsm_right_lower_conjtrans_planar_rec(
    int mc, int n,
    const double *Lr, const double *Li, const double *Ls, int ldl_p,
    double *Br, double *Bi, int ldb_p,
    double *B1s, double *T1, double *T2) {
    if (n <= ZSME_RIGHT_TRSM_BLOCK) {
        ztrsm_right_lower_conjtrans_planar_leaf(mc, n, Lr, Li, ldl_p, Br, Bi, ldb_p);
        return 0;
    }
    const int n1 = z_split_half_aligned(n, ZSME_RIGHT_TRSM_BLOCK);
    const int n2 = n - n1;
    int rc = ztrsm_right_lower_conjtrans_planar_rec(
        mc, n1, Lr, Li, Ls, ldl_p, Br, Bi, ldb_p, B1s, T1, T2);
    if (rc != 0) return rc;

    double *B2r = Br + (size_t)n1 * (size_t)ldb_p;
    double *B2i = Bi + (size_t)n1 * (size_t)ldb_p;
    if (n1 >= 256 && n2 >= 256 && mc >= 64) {
        double max_br = 0.0, max_bi = 0.0, max_lr = 0.0, max_li = 0.0;
        bool b_fin = true, l_fin = true;
        planar_sum_and_scan(mc, n1, Br, Bi, ldb_p, B1s, &max_br, &max_bi, &b_fin);
        planar_sum_and_scan(n2, n1, Lr + n1, Li + n1, ldl_p, NULL, &max_lr, &max_li, &l_fin);
        rc = planar_update_sub_gemm(
            OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, mc, n2, n1,
            Br, Bi, B1s, ldb_p, mc, max_br, max_bi, b_fin,
            Lr + n1, Li + n1, Ls + n1, ldl_p, ldl_p, max_lr, max_li, l_fin,
            B2r, B2i, ldb_p, T1, T2);
    } else {
        /* For small K/N <= 128, direct in-place 4M avoids 3 full memory sweeps + 3 team wakeups! */
        rc = planar_update_sub_gemm(
            OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, mc, n2, n1,
            Br, Bi, NULL, ldb_p, mc, 1.0, 1.0, false,
            Lr + n1, Li + n1, NULL, ldl_p, ldl_p, 1.0, 1.0, false,
            B2r, B2i, ldb_p, T1, T2);
    }
    if (rc != 0) return rc;

    const size_t loff = (size_t)n1 * (size_t)ldl_p + (size_t)n1;
    return ztrsm_right_lower_conjtrans_planar_rec(
        mc, n2, Lr + loff, Li + loff, Ls + loff, ldl_p, B2r, B2i, ldb_p, B1s, T1, T2);
}

static int ztrsm_right_lower_conjtrans_planar(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    int m_slab = m;
    if (m > 2048 && (uint64_t)m * (uint64_t)n > 16777216ULL) {
        m_slab = (int)(16777216ULL / (uint64_t)n);
        m_slab = (m_slab / 64) * 64;
        if (m_slab < 2048) m_slab = 2048;
        if (m_slab > m) m_slab = m;
    }

    int ldb_p = ((m_slab + 7) & ~7);
    if ((ldb_p & 127) == 0) ldb_p += 8;

    const int n1_top = z_split_half_aligned(n, ZSME_RIGHT_TRSM_BLOCK);
    const int n2_top = n - n1_top;
    const size_t nn = (size_t)n * (size_t)n;
    const size_t mn = (size_t)ldb_p * (size_t)n;
    const size_t mn1 = (size_t)m_slab * (size_t)n1_top;
    const size_t mn2 = (size_t)m_slab * (size_t)n2_top;
    const size_t total_doubles = 3u * nn + 2u * mn + mn1 + 2u * mn2;
    bool borrowed = false;
    double *scratch = z_acquire_gemm_scratch(total_doubles, &borrowed);
    if (!scratch) return -2;

    double *Lr  = scratch;
    double *Li  = Lr + nn;
    double *Ls  = Li + nn;
    double *Br  = Ls + nn;
    double *Bi  = Br + mn;
    double *B1s = Bi + mn;
    double *T1  = B1s + mn1;
    double *T2  = T1 + mn2;

    deinterleave_lower_tri_planar(n, L, ldl, true, true, Lr, Li, Ls);

    int rc = 0;
    for (int r0 = 0; r0 < m; r0 += m_slab) {
        const int mc = z_min_int(m_slab, m - r0);
        double dummy_r = 0.0, dummy_i = 0.0;
        bool dummy_f = true;
        deinterleave_strided_planar(
            mc, n, B + r0, ldb, false, Br, Bi, NULL, ldb_p, &dummy_r, &dummy_i, &dummy_f);
        rc = ztrsm_right_lower_conjtrans_planar_rec(
            mc, n, Lr, Li, Ls, n, Br, Bi, ldb_p, B1s, T1, T2);
        if (rc != 0) break;
        reinterleave_strided_planar(mc, n, Br, Bi, ldb_p, B + r0, ldb);
    }

    z_release_gemm_scratch(scratch, borrowed);
    return rc;
}

/* 4-column unrolled pure vld1q_f64 planar NEON leaf for unit lower-triangular left-TRSM. */
static void ztrsm_left_lower_unit_planar_leaf_range(
    int m, size_t c0, size_t c1, const double *lp_r, const double *lp_i,
    double *Br, double *Bi, size_t ldb_sz) {
    const size_t m_sz = (size_t)m;
    double tr[4][ZSME_LEFT_TRSM_BLOCK];
    double ti[4][ZSME_LEFT_TRSM_BLOCK];
    size_t c = c0;
    for (; c + 3u < c1; c += 4u) {
        double *br0 = Br + (c + 0u) * ldb_sz, *bi0 = Bi + (c + 0u) * ldb_sz;
        double *br1 = Br + (c + 1u) * ldb_sz, *bi1 = Bi + (c + 1u) * ldb_sz;
        double *br2 = Br + (c + 2u) * ldb_sz, *bi2 = Bi + (c + 2u) * ldb_sz;
        double *br3 = Br + (c + 3u) * ldb_sz, *bi3 = Bi + (c + 3u) * ldb_sz;
        memcpy(tr[0], br0, m_sz * sizeof(double)); memcpy(ti[0], bi0, m_sz * sizeof(double));
        memcpy(tr[1], br1, m_sz * sizeof(double)); memcpy(ti[1], bi1, m_sz * sizeof(double));
        memcpy(tr[2], br2, m_sz * sizeof(double)); memcpy(ti[2], bi2, m_sz * sizeof(double));
        memcpy(tr[3], br3, m_sz * sizeof(double)); memcpy(ti[3], bi3, m_sz * sizeof(double));
        for (int k = 0; k < m; ++k) {
            const double *lkr = lp_r + (size_t)k * m_sz;
            const double *lki = lp_i + (size_t)k * m_sz;
            const double sr0 = tr[0][k], si0 = ti[0][k];
            const double sr1 = tr[1][k], si1 = ti[1][k];
            const double sr2 = tr[2][k], si2 = ti[2][k];
            const double sr3 = tr[3][k], si3 = ti[3][k];
            int i = k + 1;
#if OZAKI_ZSME_HAVE_GCD_NEON
            const float64x2_t vr0 = vdupq_n_f64(sr0), vi0 = vdupq_n_f64(si0);
            const float64x2_t vr1 = vdupq_n_f64(sr1), vi1 = vdupq_n_f64(si1);
            const float64x2_t vr2 = vdupq_n_f64(sr2), vi2 = vdupq_n_f64(si2);
            const float64x2_t vr3 = vdupq_n_f64(sr3), vi3 = vdupq_n_f64(si3);
            for (; i + 1 < m; i += 2) {
                const float64x2_t lr = vld1q_f64(lkr + i);
                const float64x2_t li = vld1q_f64(lki + i);
                vst1q_f64(tr[0] + i, vfmaq_f64(vfmsq_f64(vld1q_f64(tr[0] + i), lr, vr0), li, vi0));
                vst1q_f64(ti[0] + i, vfmsq_f64(vfmsq_f64(vld1q_f64(ti[0] + i), lr, vi0), li, vr0));
                vst1q_f64(tr[1] + i, vfmaq_f64(vfmsq_f64(vld1q_f64(tr[1] + i), lr, vr1), li, vi1));
                vst1q_f64(ti[1] + i, vfmsq_f64(vfmsq_f64(vld1q_f64(ti[1] + i), lr, vi1), li, vr1));
                vst1q_f64(tr[2] + i, vfmaq_f64(vfmsq_f64(vld1q_f64(tr[2] + i), lr, vr2), li, vi2));
                vst1q_f64(ti[2] + i, vfmsq_f64(vfmsq_f64(vld1q_f64(ti[2] + i), lr, vi2), li, vr2));
                vst1q_f64(tr[3] + i, vfmaq_f64(vfmsq_f64(vld1q_f64(tr[3] + i), lr, vr3), li, vi3));
                vst1q_f64(ti[3] + i, vfmsq_f64(vfmsq_f64(vld1q_f64(ti[3] + i), lr, vi3), li, vr3));
            }
#endif
            for (; i < m; ++i) {
                const double lr = lkr[i], li = lki[i];
                tr[0][i] -= (lr * sr0 - li * si0); ti[0][i] -= (lr * si0 + li * sr0);
                tr[1][i] -= (lr * sr1 - li * si1); ti[1][i] -= (lr * si1 + li * sr1);
                tr[2][i] -= (lr * sr2 - li * si2); ti[2][i] -= (lr * si2 + li * sr2);
                tr[3][i] -= (lr * sr3 - li * si3); ti[3][i] -= (lr * si3 + li * sr3);
            }
        }
        memcpy(br0, tr[0], m_sz * sizeof(double)); memcpy(bi0, ti[0], m_sz * sizeof(double));
        memcpy(br1, tr[1], m_sz * sizeof(double)); memcpy(bi1, ti[1], m_sz * sizeof(double));
        memcpy(br2, tr[2], m_sz * sizeof(double)); memcpy(bi2, ti[2], m_sz * sizeof(double));
        memcpy(br3, tr[3], m_sz * sizeof(double)); memcpy(bi3, ti[3], m_sz * sizeof(double));
    }
    for (; c < c1; ++c) {
        double *brc = Br + c * ldb_sz, *bic = Bi + c * ldb_sz;
        memcpy(tr[0], brc, m_sz * sizeof(double)); memcpy(ti[0], bic, m_sz * sizeof(double));
        for (int k = 0; k < m; ++k) {
            const double sr = tr[0][k], si = ti[0][k];
            if (sr == 0.0 && si == 0.0) continue;
            const double *lkr = lp_r + (size_t)k * m_sz;
            const double *lki = lp_i + (size_t)k * m_sz;
            for (int i = k + 1; i < m; ++i) {
                tr[0][i] -= (lkr[i] * sr - lki[i] * si);
                ti[0][i] -= (lkr[i] * si + lki[i] * sr);
            }
        }
        memcpy(brc, tr[0], m_sz * sizeof(double)); memcpy(bic, ti[0], m_sz * sizeof(double));
    }
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    int m;
    size_t n_sz, ldb_sz;
    const double *lp_r, *lp_i;
    double *Br, *Bi;
} ztrsm_lu_planar_ctx_t;

static void ztrsm_lu_planar_team_worker(int tid, int nthreads, void *opaque) {
    const ztrsm_lu_planar_ctx_t *ctx = (const ztrsm_lu_planar_ctx_t *)opaque;
    const size_t c0 = (ctx->n_sz * (size_t)tid) / (size_t)nthreads;
    const size_t c1 = (ctx->n_sz * (size_t)(tid + 1)) / (size_t)nthreads;
    if (c0 < c1) {
        ztrsm_left_lower_unit_planar_leaf_range(
            ctx->m, c0, c1, ctx->lp_r, ctx->lp_i, ctx->Br, ctx->Bi, ctx->ldb_sz);
    }
}
#endif

static void ztrsm_left_lower_unit_planar_leaf(
    int m, int n, const double *Lr, const double *Li, int ldl,
    double *Br, double *Bi, int ldb) {
    double lp_r[ZSME_LEFT_TRSM_BLOCK * ZSME_LEFT_TRSM_BLOCK];
    double lp_i[ZSME_LEFT_TRSM_BLOCK * ZSME_LEFT_TRSM_BLOCK];
    for (int k = 0; k < m; ++k) {
        const double *lkr = Lr + (size_t)k * (size_t)ldl;
        const double *lki = Li + (size_t)k * (size_t)ldl;
        double *dr = lp_r + (size_t)k * (size_t)m;
        double *di = lp_i + (size_t)k * (size_t)m;
        for (int i = k + 1; i < m; ++i) {
            dr[i] = lkr[i];
            di[i] = lki[i];
        }
    }
    const size_t n_sz = (size_t)n, ldb_sz = (size_t)ldb;
#if OZAKI_ZSME_HAVE_GCD_NEON
    if (n >= 128) {
        ztrsm_lu_planar_ctx_t ctx = {m, n_sz, ldb_sz, lp_r, lp_i, Br, Bi};
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, ztrsm_lu_planar_team_worker, &ctx) == 0) return;
    }
#endif
    ztrsm_left_lower_unit_planar_leaf_range(m, 0u, n_sz, lp_r, lp_i, Br, Bi, ldb_sz);
}

static int ztrsm_left_lower_unit_planar_rec(
    int m, int nc,
    const double *Lr, const double *Li, const double *Ls, int ldl_p,
    double *Br, double *Bi, int ldb_p,
    double *B1s, double *T1, double *T2) {
    if (m <= ZSME_LEFT_TRSM_BLOCK) {
        ztrsm_left_lower_unit_planar_leaf(m, nc, Lr, Li, ldl_p, Br, Bi, ldb_p);
        return 0;
    }
    const int m1 = z_split_half_aligned(m, ZSME_LEFT_TRSM_BLOCK);
    const int m2 = m - m1;
    int rc = ztrsm_left_lower_unit_planar_rec(
        m1, nc, Lr, Li, Ls, ldl_p, Br, Bi, ldb_p, B1s, T1, T2);
    if (rc != 0) return rc;

    double *B2r = Br + m1;
    double *B2i = Bi + m1;
    if (m1 >= 256 && m2 >= 256 && nc >= 64) {
        double max_lr = 0.0, max_li = 0.0, max_br = 0.0, max_bi = 0.0;
        bool l_fin = true, b_fin = true;
        planar_sum_and_scan(m2, m1, Lr + m1, Li + m1, ldl_p, NULL, &max_lr, &max_li, &l_fin);
        planar_sum_and_scan(m1, nc, Br, Bi, ldb_p, B1s, &max_br, &max_bi, &b_fin);
        rc = planar_update_sub_gemm(
            OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, m2, nc, m1,
            Lr + m1, Li + m1, Ls + m1, ldl_p, ldl_p, max_lr, max_li, l_fin,
            Br, Bi, B1s, ldb_p, m1, max_br, max_bi, b_fin,
            B2r, B2i, ldb_p, T1, T2);
    } else {
        /* For small K/M <= 128, direct in-place 4M avoids 3 full memory sweeps + 3 team wakeups! */
        rc = planar_update_sub_gemm(
            OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, m2, nc, m1,
            Lr + m1, Li + m1, NULL, ldl_p, ldl_p, 1.0, 1.0, false,
            Br, Bi, NULL, ldb_p, m1, 1.0, 1.0, false,
            B2r, B2i, ldb_p, T1, T2);
    }
    if (rc != 0) return rc;

    const size_t loff = (size_t)m1 * (size_t)ldl_p + (size_t)m1;
    return ztrsm_left_lower_unit_planar_rec(
        m2, nc, Lr + loff, Li + loff, Ls + loff, ldl_p, B2r, B2i, ldb_p, B1s, T1, T2);
}

static int ztrsm_left_lower_unit_planar(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    int n_slab = n;
    if (n > 2048 && (uint64_t)m * (uint64_t)n > 16777216ULL) {
        n_slab = (int)(16777216ULL / (uint64_t)m);
        n_slab = (n_slab / 64) * 64;
        if (n_slab < 2048) n_slab = 2048;
        if (n_slab > n) n_slab = n;
    }

    int ldb_p = ((m + 7) & ~7);
    if ((ldb_p & 127) == 0) ldb_p += 8;

    const int m1_top = z_split_half_aligned(m, ZSME_LEFT_TRSM_BLOCK);
    const int m2_top = m - m1_top;
    const size_t mm = (size_t)m * (size_t)m;
    const size_t mn = (size_t)ldb_p * (size_t)n_slab;
    const size_t m1n = (size_t)m1_top * (size_t)n_slab;
    const size_t m2n = (size_t)m2_top * (size_t)n_slab;
    const size_t total_doubles = 3u * mm + 2u * mn + m1n + 2u * m2n;
    bool borrowed = false;
    double *scratch = z_acquire_gemm_scratch(total_doubles, &borrowed);
    if (!scratch) return -2;

    double *Lr  = scratch;
    double *Li  = Lr + mm;
    double *Ls  = Li + mm;
    double *Br  = Ls + mm;
    double *Bi  = Br + mn;
    double *B1s = Bi + mn;
    double *T1  = B1s + m1n;
    double *T2  = T1 + m2n;

    deinterleave_lower_tri_planar(m, L, ldl, false, false, Lr, Li, Ls);

    int rc = 0;
    for (int c0 = 0; c0 < n; c0 += n_slab) {
        const int nc = z_min_int(n_slab, n - c0);
        ozaki_complex64_t *B_slice = B + (size_t)c0 * (size_t)ldb;
        double dummy_r = 0.0, dummy_i = 0.0;
        bool dummy_f = true;
        deinterleave_strided_planar(
            m, nc, B_slice, ldb, false, Br, Bi, NULL, ldb_p, &dummy_r, &dummy_i, &dummy_f);
        rc = ztrsm_left_lower_unit_planar_rec(
            m, nc, Lr, Li, Ls, m, Br, Bi, ldb_p, B1s, T1, T2);
        if (rc != 0) break;
        reinterleave_strided_planar(m, nc, Br, Bi, ldb_p, B_slice, ldb);
    }

    z_release_gemm_scratch(scratch, borrowed);
    return rc;
}

/* ============================================================================
 * Recursive SME/NEON Complex Solvers (TRSM, HERK, POTRF, GETRF)
 * ============================================================================ */

static int ztrsm_right_lower_conjtrans_rec(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    if (n <= ZSME_RIGHT_TRSM_BLOCK) {
        ztrsm_right_lower_conjtrans_leaf(m, n, L, ldl, B, ldb);
        return 0;
    }
    if (m >= 64) {
        return ztrsm_right_lower_conjtrans_planar(m, n, L, ldl, B, ldb);
    }
    const int n1 = z_split_half_aligned(n, ZSME_RIGHT_TRSM_BLOCK);
    const int n2 = n - n1;
    int rc = ztrsm_right_lower_conjtrans_rec(m, n1, L, ldl, B, ldb);
    if (rc != 0) return rc;
    ozaki_complex64_t *B2 = B + (size_t)n1 * (size_t)ldb;
    rc = ozaki_sme_neon_zgemm(
        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_CONJ_TRANS,
        m, n2, n1,
        (ozaki_complex64_t){-1.0, 0.0}, B, ldb, L + (size_t)n1, ldl,
        (ozaki_complex64_t){1.0, 0.0}, B2, ldb);
    if (rc != 0) return rc;
    return ztrsm_right_lower_conjtrans_rec(
        m, n2, L + (size_t)n1 * (size_t)ldl + (size_t)n1, ldl, B2, ldb);
}

static int ztrsm_left_lower_unit_rec(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    if (m <= ZSME_LEFT_TRSM_BLOCK) {
        ztrsm_left_lower_unit_leaf(m, n, L, ldl, B, ldb);
        return 0;
    }
    if (n >= 64) {
        return ztrsm_left_lower_unit_planar(m, n, L, ldl, B, ldb);
    }
    const int m1 = z_split_half_aligned(m, ZSME_LEFT_TRSM_BLOCK);
    const int m2 = m - m1;
    int rc = ztrsm_left_lower_unit_rec(m1, n, L, ldl, B, ldb);
    if (rc != 0) return rc;
    const ozaki_complex64_t *L21 = L + (size_t)m1;
    ozaki_complex64_t *B2 = B + (size_t)m1;
    rc = ozaki_sme_neon_zgemm(
        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        m2, n, m1,
        (ozaki_complex64_t){-1.0, 0.0}, L21, ldl, B, ldb,
        (ozaki_complex64_t){1.0, 0.0}, B2, ldb);
    if (rc != 0) return rc;
    return ztrsm_left_lower_unit_rec(
        m2, n, L + (size_t)m1 * (size_t)ldl + (size_t)m1, ldl, B2, ldb);
}

static int ztrsm_left_lower_notrans_rec(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    if (m <= ZSME_LEFT_TRSM_BLOCK) {
        ztrsm_left_lower_notrans_leaf(m, n, L, ldl, B, ldb);
        return 0;
    }
    const int m1 = z_split_half_aligned(m, ZSME_LEFT_TRSM_BLOCK);
    const int m2 = m - m1;
    int rc = ztrsm_left_lower_notrans_rec(m1, n, L, ldl, B, ldb);
    if (rc != 0) return rc;
    const ozaki_complex64_t *L21 = L + (size_t)m1;
    ozaki_complex64_t *B2 = B + (size_t)m1;
    rc = ozaki_sme_neon_zgemm(
        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        m2, n, m1,
        (ozaki_complex64_t){-1.0, 0.0}, L21, ldl, B, ldb,
        (ozaki_complex64_t){1.0, 0.0}, B2, ldb);
    if (rc != 0) return rc;
    return ztrsm_left_lower_notrans_rec(
        m2, n, L + (size_t)m1 * (size_t)ldl + (size_t)m1, ldl, B2, ldb);
}

static int ztrsm_left_lower_conjtrans_rec(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    if (m <= ZSME_LEFT_TRSM_BLOCK) {
        ztrsm_left_lower_conjtrans_leaf(m, n, L, ldl, B, ldb);
        return 0;
    }
    const int m1 = z_split_half_aligned(m, ZSME_LEFT_TRSM_BLOCK);
    const int m2 = m - m1;
    ozaki_complex64_t *B2 = B + (size_t)m1;
    int rc = ztrsm_left_lower_conjtrans_rec(
        m2, n, L + (size_t)m1 * (size_t)ldl + (size_t)m1, ldl, B2, ldb);
    if (rc != 0) return rc;
    const ozaki_complex64_t *L21 = L + (size_t)m1;
    rc = ozaki_sme_neon_zgemm(
        OZAKI_COL_MAJOR, OZAKI_CONJ_TRANS, OZAKI_NO_TRANS,
        m1, n, m2,
        (ozaki_complex64_t){-1.0, 0.0}, L21, ldl, B2, ldb,
        (ozaki_complex64_t){1.0, 0.0}, B, ldb);
    if (rc != 0) return rc;
    return ztrsm_left_lower_conjtrans_rec(m1, n, L, ldl, B, ldb);
}

static int ztrsm_left_upper_rec(
    int m, int n, const ozaki_complex64_t *U, int ldu, ozaki_complex64_t *B, int ldb) {
    if (m <= ZSME_LEFT_TRSM_BLOCK) {
        ztrsm_left_upper_leaf(m, n, U, ldu, B, ldb);
        return 0;
    }
    const int m1 = z_split_half_aligned(m, ZSME_LEFT_TRSM_BLOCK);
    const int m2 = m - m1;
    ozaki_complex64_t *B2 = B + (size_t)m1;
    int rc = ztrsm_left_upper_rec(
        m2, n, U + (size_t)m1 * (size_t)ldu + (size_t)m1, ldu, B2, ldb);
    if (rc != 0) return rc;
    const ozaki_complex64_t *U12 = U + (size_t)m1 * (size_t)ldu;
    rc = ozaki_sme_neon_zgemm(
        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        m1, n, m2,
        (ozaki_complex64_t){-1.0, 0.0}, U12, ldu, B2, ldb,
        (ozaki_complex64_t){1.0, 0.0}, B, ldb);
    if (rc != 0) return rc;
    return ztrsm_left_upper_rec(m1, n, U, ldu, B, ldb);
}

static int zherk_lower_rec(
    int n, int k, double alpha, const ozaki_complex64_t *A, int lda,
    double beta, ozaki_complex64_t *C, int ldc) {
    if (n <= ZSME_HERK_LEAF) {
        zherk_lower_leaf(n, k, alpha, A, lda, beta, C, ldc);
        return 0;
    }
    if (n <= ZSME_HERK_DIRECT_MAX && k >= 16) {
        return zherk_lower_direct_sme(n, k, alpha, A, lda, beta, C, ldc);
    }
    const int n1 = z_split_half_aligned(n, ZSME_HERK_LEAF);
    const int n2 = n - n1;
    int rc = zherk_lower_rec(n1, k, alpha, A, lda, beta, C, ldc);
    if (rc != 0) return rc;
    rc = ozaki_sme_neon_zgemm(
        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_CONJ_TRANS,
        n2, n1, k,
        (ozaki_complex64_t){alpha, 0.0}, A + (size_t)n1, lda, A, lda,
        (ozaki_complex64_t){beta, 0.0}, C + (size_t)n1, ldc);
    if (rc != 0) return rc;
    return zherk_lower_rec(
        n2, k, alpha, A + (size_t)n1, lda,
        beta, C + (size_t)n1 * (size_t)ldc + (size_t)n1, ldc);
}

static int zpotrf_lower_rec(int n, ozaki_complex64_t *A, int lda) {
    if (n <= ZSME_POTRF_LEAF) {
        return zpotrf_lower_leaf(n, A, lda);
    }
    const int n1 = z_split_half_aligned(n, ZSME_POTRF_LEAF);
    const int n2 = n - n1;
    const int info1 = zpotrf_lower_rec(n1, A, lda);
    if (info1 != 0) return info1;

    ozaki_complex64_t *A21 = A + (size_t)n1;
    if (ztrsm_right_lower_conjtrans_rec(n2, n1, A, lda, A21, lda) != 0) return -1;

    ozaki_complex64_t *A22 = A + (size_t)n1 * (size_t)lda + (size_t)n1;
    if (zherk_lower_rec(n2, n1, -1.0, A21, lda, 1.0, A22, lda) != 0) return -1;

    const int info2 = zpotrf_lower_rec(n2, A22, lda);
    if (info2 < 0) return info2;
    return info2 > 0 ? n1 + info2 : 0;
}

static int zgetrf_panel_rec(
    int m, int n, ozaki_complex64_t *A, int lda, int *ipiv, bool in_packed_buf) {
    const int k_min = z_min_int(m, n);
    if (k_min <= ZSME_GETRF_PANEL_BLOCK) {
        return zgetrf_panel_leaf(m, n, A, lda, ipiv, in_packed_buf);
    }
    const int n1 = z_split_half_aligned(k_min, ZSME_GETRF_PANEL_BLOCK);
    const int n2 = n - n1;
    const int info1 = zgetrf_panel_rec(m, n1, A, lda, ipiv, in_packed_buf);
    if (info1 < 0) return info1;

    ozaki_complex64_t *right = A + (size_t)n1 * (size_t)lda;
    if (zlaswp_internal(n2, right, lda, 0, n1, ipiv) != 0) return -1;
    if (ztrsm_left_lower_unit_rec(n1, n2, A, lda, right, lda) != 0) return -1;

    const int m2 = m - n1;
    if (m2 > 0) {
        const int rc = ozaki_sme_neon_zgemm(
            OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            m2, n2, n1,
            (ozaki_complex64_t){-1.0, 0.0}, A + (size_t)n1, lda, right, lda,
            (ozaki_complex64_t){1.0, 0.0}, right + (size_t)n1, lda);
        if (rc != 0) return rc;
    }

    const int info2 = zgetrf_panel_rec(
        m2, n2, right + (size_t)n1, lda, ipiv + n1, in_packed_buf);
    if (info2 < 0) return info2;

    const int k2 = z_min_int(m2, n2);
    for (int i = 0; i < k2; ++i) {
        ipiv[n1 + i] += n1;
    }
    if (zlaswp_internal(n1, A, lda, n1, n1 + k2, ipiv) != 0) return -1;

    if (info1 > 0) return info1;
    return info2 > 0 ? n1 + info2 : 0;
}

/* ============================================================================
 * Public Entry Points
 * ============================================================================ */

int ozaki_sme_neon_zherk_lower(
    int n, int k, double alpha, const ozaki_complex64_t *A, int lda,
    double beta, ozaki_complex64_t *C, int ldc) {
    if (n < 0 || k < 0) return -1;
    if (n == 0) return 0;
    size_t span;
    if (!z_matrix_span(C, n, n, ldc, &span)) return -1;
    if (alpha == 0.0 || k == 0) {
        const size_t ldc_sz = (size_t)ldc;
        for (int j = 0; j < n; ++j) {
            ozaki_complex64_t *col = C + (size_t)j * ldc_sz;
            if (beta == 0.0) {
                memset(col + j, 0, (size_t)(n - j) * sizeof(ozaki_complex64_t));
            } else if (beta != 1.0) {
                for (int i = j; i < n; ++i) {
                    col[i].re *= beta;
                    col[i].im *= beta;
                }
            }
        }
        return 0;
    }
    if (!z_matrices_disjoint_colmajor(A, n, k, lda, C, n, n, ldc)) return -1;
    return zherk_lower_rec(n, k, alpha, A, lda, beta, C, ldc);
}

int ozaki_sme_neon_zpotrf_lower(int n, ozaki_complex64_t *A, int lda) {
    if (n < 0) return -1;
    if (n == 0) return 0;
    size_t span;
    if (!z_matrix_span(A, n, n, lda, &span)) return -1;
    return zpotrf_lower_rec(n, A, lda);
}

int ozaki_sme_neon_zgetrf_panel(int m, int n, ozaki_complex64_t *A, int lda, int *ipiv) {
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    const int count = z_min_int(m, n);
    size_t span, pivot_bytes;
    if (!z_matrix_span(A, m, n, lda, &span) ||
        !z_pivots_valid(ipiv, count, &pivot_bytes) ||
        z_ranges_overlap(A, span, ipiv, pivot_bytes)) {
        return -1;
    }
#if OZAKI_ZSME_HAVE_GCD_NEON
    /* Single-pack the entire active panel ONCE into a compact conflict-free scratch
     * buffer (non-multiple-of-64 complex stride = non-multiple-of-1024B) so every
     * recursive zlaswp/ztrsm/zgemm/leaf runs in-place with zero 256KB-stride L1D/L2
     * thrashing and zero per-leaf copies! */
    if (m >= 256 && n > ZSME_GETRF_PANEL_BLOCK) {
        size_t ld = ((size_t)m + 7u) & ~(size_t)7u;
        if ((ld & 63u) == 0u) ld += 8u;
        const size_t max_pack_elems = 22u * 1024u * 1024u; /* 352 MB cap (covers 16K x 1280) */
        if ((size_t)lda != ld && (size_t)n <= max_pack_elems / ld) {
            bool borrowed = false;
            ozaki_complex64_t *buf = z_acquire_panel_scratch(ld * (size_t)n, &borrowed);
            if (buf) {
                zcopy_panel_cols(buf, ld, A, (size_t)lda, m, n);
                const int info = zgetrf_panel_rec(m, n, buf, (int)ld, ipiv, true);
                zcopy_panel_cols(A, (size_t)lda, buf, ld, m, n);
                z_release_panel_scratch(buf, borrowed);
                return info;
            }
        }
    }
#endif
    return zgetrf_panel_rec(m, n, A, lda, ipiv, false);
}

int ozaki_sme_neon_ztrsm_right_lower_conjtrans(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!z_matrices_disjoint_colmajor(L, n, n, ldl, B, m, n, ldb)) return -1;
    return ztrsm_right_lower_conjtrans_rec(m, n, L, ldl, B, ldb);
}

/* ============================================================================
 * Round 4 Wave 2: Fast 18-Core Blocked Left TRSM (nrhs <= 8),
 * Guarded Complex ZTRTRI, and Native FP64 Streaming Complex Residuals
 * ============================================================================ */

enum {
    ZFAST_TRSM_NB              = 144,
    ZFAST_TRSM_LOWER_UNIT      = 0,
    ZFAST_TRSM_LOWER_NONUNIT   = 1,
    ZFAST_TRSM_UPPER           = 2,
    ZFAST_TRSM_LOWER_CONJTRANS = 3,
    ZSME_ZTRTRI_LEAF           = 64
};

static inline int zfast_trsm_select_nb(int m, int nthreads) {
    (void)nthreads;
    const char *env = getenv("OZAKI_ZFAST_TRSM_NB");
    if (env && env[0] >= '1' && env[0] <= '9') {
        char *endp = NULL;
        long v = strtol(env, &endp, 10);
        if (endp && *endp == '\0' && v >= 32 && v <= 1024) {
            return (int)v;
        }
    }
    /* Wave 2b M5 Pro sweep winner: nb=128 maximizes zgetrs (163.1 GB/s) & zpotrs (174.1 GB/s)
     * with lazy kb-only reduction + 64 atomic 2-col chunks per step! */
    (void)m;
    return ZFAST_TRSM_NB;
}

/* Contiguous-column NEON trailing update for small blocks / diagonal recursion:
 * B_out[r0:r1, c] -= M[r0:r1, 0:kb] * X_blk[0:kb, c]. */
static void zfast_gemv_sub_rows(
    int r0, int r1, int kb, int nrhs,
    const ozaki_complex64_t *M, size_t ldm,
    const ozaki_complex64_t *X_blk, size_t ldx,
    ozaki_complex64_t *B_out, size_t ldb) {
    if (r0 >= r1 || kb <= 0 || nrhs <= 0) return;
    ozaki_complex64_t acc[256];
    for (int rb = r0; rb < r1; rb += 256) {
        const int re_end = z_min_int(r1, rb + 256);
        const int len = re_end - rb;
        for (int c = 0; c < nrhs; ++c) {
            const ozaki_complex64_t *xc = X_blk + (size_t)c * ldx;
            ozaki_complex64_t *bc = B_out + (size_t)c * ldb + (size_t)rb;
            memset(acc, 0, (size_t)len * sizeof(ozaki_complex64_t));
            int j = 0;
#if OZAKI_ZSME_HAVE_GCD_NEON
            for (; j + 3 < kb; j += 4) {
                const ozaki_complex64_t *m0 = M + (size_t)(j + 0) * ldm + (size_t)rb;
                const ozaki_complex64_t *m1 = M + (size_t)(j + 1) * ldm + (size_t)rb;
                const ozaki_complex64_t *m2 = M + (size_t)(j + 2) * ldm + (size_t)rb;
                const ozaki_complex64_t *m3 = M + (size_t)(j + 3) * ldm + (size_t)rb;
                const float64x2_t x0 = vld1q_f64((const double *)(xc + j + 0));
                const float64x2_t x1 = vld1q_f64((const double *)(xc + j + 1));
                const float64x2_t x2 = vld1q_f64((const double *)(xc + j + 2));
                const float64x2_t x3 = vld1q_f64((const double *)(xc + j + 3));
                int r = 0;
                for (; r + 1 < len; r += 2) {
                    float64x2x2_t av = vld2q_f64((const double *)(acc + r));
                    const float64x2x2_t v0 = vld2q_f64((const double *)(m0 + r));
                    av.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(av.val[0], v0.val[0], x0, 0), v0.val[1], x0, 1);
                    av.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(av.val[1], v0.val[0], x0, 1), v0.val[1], x0, 0);
                    const float64x2x2_t v1 = vld2q_f64((const double *)(m1 + r));
                    av.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(av.val[0], v1.val[0], x1, 0), v1.val[1], x1, 1);
                    av.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(av.val[1], v1.val[0], x1, 1), v1.val[1], x1, 0);
                    const float64x2x2_t v2 = vld2q_f64((const double *)(m2 + r));
                    av.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(av.val[0], v2.val[0], x2, 0), v2.val[1], x2, 1);
                    av.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(av.val[1], v2.val[0], x2, 1), v2.val[1], x2, 0);
                    const float64x2x2_t v3 = vld2q_f64((const double *)(m3 + r));
                    av.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(av.val[0], v3.val[0], x3, 0), v3.val[1], x3, 1);
                    av.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(av.val[1], v3.val[0], x3, 1), v3.val[1], x3, 0);
                    vst2q_f64((double *)(acc + r), av);
                }
                if (r < len) {
                    double ar = acc[r].re, ai = acc[r].im;
                    for (int u = 0; u < 4; ++u) {
                        const ozaki_complex64_t mv = M[(size_t)(j + u) * ldm + (size_t)(rb + r)];
                        const ozaki_complex64_t xv = xc[j + u];
                        ar += (mv.re * xv.re - mv.im * xv.im);
                        ai += (mv.re * xv.im + mv.im * xv.re);
                    }
                    acc[r].re = ar; acc[r].im = ai;
                }
            }
#endif
            for (; j < kb; ++j) {
                const ozaki_complex64_t xv = xc[j];
                if (xv.re == 0.0 && xv.im == 0.0) continue;
                const ozaki_complex64_t *mj = M + (size_t)j * ldm + (size_t)rb;
                int r = 0;
#if OZAKI_ZSME_HAVE_GCD_NEON
                const float64x2_t xvec = vld1q_f64((const double *)&xv);
                for (; r + 1 < len; r += 2) {
                    float64x2x2_t av = vld2q_f64((const double *)(acc + r));
                    const float64x2x2_t mv = vld2q_f64((const double *)(mj + r));
                    av.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(av.val[0], mv.val[0], xvec, 0), mv.val[1], xvec, 1);
                    av.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(av.val[1], mv.val[0], xvec, 1), mv.val[1], xvec, 0);
                    vst2q_f64((double *)(acc + r), av);
                }
#endif
                for (; r < len; ++r) {
                    acc[r].re += (mj[r].re * xv.re - mj[r].im * xv.im);
                    acc[r].im += (mj[r].re * xv.im + mj[r].im * xv.re);
                }
            }
            for (int r = 0; r < len; ++r) {
                bc[r].re -= acc[r].re;
                bc[r].im -= acc[r].im;
            }
        }
    }
}

/* Full-column 2-col NEON accumulator (+=):
 * Keeps strictly 3 contiguous sequential memory streams (a0, a1, yc) to saturate Apple Silicon
 * hardware prefetchers at 240+ GB/s (eliminates short-burst DRAM page-miss stalls). */
static void zfast_gemv_col_accum_add_4col(
    int rows, int j0, int j1, int nrhs,
    const ozaki_complex64_t *M, size_t ldm,
    const ozaki_complex64_t *X_blk, size_t ldx,
    ozaki_complex64_t *y_loc, size_t ldy) {
    if (rows <= 0 || j0 >= j1 || nrhs <= 0) return;
    for (int c = 0; c < nrhs; ++c) {
        const ozaki_complex64_t *xc = X_blk + (size_t)c * ldx;
        ozaki_complex64_t *yc = y_loc + (size_t)c * ldy;
        int j = j0;
#if OZAKI_ZSME_HAVE_GCD_NEON
        for (; j + 1 < j1; j += 2) {
            const ozaki_complex64_t *a0 = M + (size_t)j * ldm;
            const ozaki_complex64_t *a1 = a0 + ldm;
            const float64x2_t x0 = vld1q_f64((const double *)(xc + j));
            const float64x2_t x1 = vld1q_f64((const double *)(xc + j + 1));
            int i = 0;
            for (; i + 3 < rows; i += 4) {
                const float64x2x2_t u0 = vld2q_f64((const double *)(a0 + i));
                const float64x2x2_t u1 = vld2q_f64((const double *)(a0 + i + 2));
                const float64x2x2_t v0 = vld2q_f64((const double *)(a1 + i));
                const float64x2x2_t v1 = vld2q_f64((const double *)(a1 + i + 2));
                float64x2x2_t y0 = vld2q_f64((const double *)(yc + i));
                float64x2x2_t y1 = vld2q_f64((const double *)(yc + i + 2));
                y0.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(y0.val[0], u0.val[0], x0, 0), u0.val[1], x0, 1);
                y0.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(y0.val[1], u0.val[0], x0, 1), u0.val[1], x0, 0);
                y1.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(y1.val[0], u1.val[0], x0, 0), u1.val[1], x0, 1);
                y1.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(y1.val[1], u1.val[0], x0, 1), u1.val[1], x0, 0);
                y0.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(y0.val[0], v0.val[0], x1, 0), v0.val[1], x1, 1);
                y0.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(y0.val[1], v0.val[0], x1, 1), v0.val[1], x1, 0);
                y1.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(y1.val[0], v1.val[0], x1, 0), v1.val[1], x1, 1);
                y1.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(y1.val[1], v1.val[0], x1, 1), v1.val[1], x1, 0);
                vst2q_f64((double *)(yc + i), y0);
                vst2q_f64((double *)(yc + i + 2), y1);
            }
            for (; i + 1 < rows; i += 2) {
                const float64x2x2_t u0 = vld2q_f64((const double *)(a0 + i));
                const float64x2x2_t v0 = vld2q_f64((const double *)(a1 + i));
                float64x2x2_t y0 = vld2q_f64((const double *)(yc + i));
                y0.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(y0.val[0], u0.val[0], x0, 0), u0.val[1], x0, 1);
                y0.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(y0.val[1], u0.val[0], x0, 1), u0.val[1], x0, 0);
                y0.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(y0.val[0], v0.val[0], x1, 0), v0.val[1], x1, 1);
                y0.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(y0.val[1], v0.val[0], x1, 1), v0.val[1], x1, 0);
                vst2q_f64((double *)(yc + i), y0);
            }
            for (; i < rows; ++i) {
                const ozaki_complex64_t x0s = xc[j], x1s = xc[j + 1];
                yc[i].re += (a0[i].re * x0s.re - a0[i].im * x0s.im) + (a1[i].re * x1s.re - a1[i].im * x1s.im);
                yc[i].im += (a0[i].re * x0s.im + a0[i].im * x0s.re) + (a1[i].re * x1s.im + a1[i].im * x1s.re);
            }
        }
#endif
        for (; j < j1; ++j) {
            const ozaki_complex64_t xv = xc[j];
            if (xv.re == 0.0 && xv.im == 0.0) continue;
            const ozaki_complex64_t *aj = M + (size_t)j * ldm;
            int i = 0;
#if OZAKI_ZSME_HAVE_GCD_NEON
            const float64x2_t xvec = vld1q_f64((const double *)&xv);
            for (; i + 1 < rows; i += 2) {
                const float64x2x2_t av = vld2q_f64((const double *)(aj + i));
                float64x2x2_t yv = vld2q_f64((const double *)(yc + i));
                yv.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(yv.val[0], av.val[0], xvec, 0), av.val[1], xvec, 1);
                yv.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(yv.val[1], av.val[0], xvec, 1), av.val[1], xvec, 0);
                vst2q_f64((double *)(yc + i), yv);
            }
#endif
            for (; i < rows; ++i) {
                yc[i].re += (aj[i].re * xv.re - aj[i].im * xv.im);
                yc[i].im += (aj[i].re * xv.im + aj[i].im * xv.re);
            }
        }
    }
}

static inline void zfast_reduce_sub_rows(
    int r0, int r1, int nrhs, int nthreads,
    const ozaki_complex64_t *y_parts, size_t part_stride, size_t ldy,
    ozaki_complex64_t *B_out, size_t ldb) {
    if (r0 >= r1 || nrhs <= 0) return;
    for (int c = 0; c < nrhs; ++c) {
        ozaki_complex64_t *bc = B_out + (size_t)c * ldb;
        const ozaki_complex64_t *yp_c = y_parts + (size_t)c * ldy;
        int r = r0;
#if OZAKI_ZSME_HAVE_GCD_NEON
        for (; r + 1 < r1; r += 2) {
            float64x2x2_t s = vld2q_f64((const double *)(yp_c + r));
            for (int t = 1; t < nthreads; ++t) {
                const float64x2x2_t vt = vld2q_f64((const double *)(yp_c + (size_t)t * part_stride + (size_t)r));
                s.val[0] = vaddq_f64(s.val[0], vt.val[0]);
                s.val[1] = vaddq_f64(s.val[1], vt.val[1]);
            }
            float64x2x2_t bv = vld2q_f64((const double *)(bc + r));
            bv.val[0] = vsubq_f64(bv.val[0], s.val[0]);
            bv.val[1] = vsubq_f64(bv.val[1], s.val[1]);
            vst2q_f64((double *)(bc + r), bv);
        }
#endif
        for (; r < r1; ++r) {
            double sr = yp_c[r].re, si = yp_c[r].im;
            for (int t = 1; t < nthreads; ++t) {
                const ozaki_complex64_t v = yp_c[(size_t)t * part_stride + (size_t)r];
                sr += v.re;
                si += v.im;
            }
            bc[r].re -= sr;
            bc[r].im -= si;
        }
    }
}

/* Contiguous-column NEON conjugate-transpose dot update (4-column unrolled):
 * B_out[j, c] -= sum_{i=0}^{rows-1} conj(L_blk[i, j]) * X_blk[i, c], for j in [j0, j1).
 * Reads full contiguous columns of length `rows` (up to 256 KB at 16K!) and shares X loads
 * across 4 columns simultaneously for peak LPDDR5X bandwidth (>220 GB/s). */
static void zfast_gemv_conjtrans_sub_cols(
    int j0, int j1, int rows, int nrhs,
    const ozaki_complex64_t *L_blk, size_t ldl,
    const ozaki_complex64_t *X_blk, size_t ldx,
    ozaki_complex64_t *B_out, size_t ldb) {
    if (j0 >= j1 || rows <= 0 || nrhs <= 0) return;
    for (int c = 0; c < nrhs; ++c) {
        const ozaki_complex64_t *xc = X_blk + (size_t)c * ldx;
        ozaki_complex64_t *bc = B_out + (size_t)c * ldb;
        int j = j0;
#if OZAKI_ZSME_HAVE_GCD_NEON
        for (; j + 3 < j1; j += 4) {
            const ozaki_complex64_t *l0 = L_blk + (size_t)(j + 0) * ldl;
            const ozaki_complex64_t *l1 = l0 + ldl;
            const ozaki_complex64_t *l2 = l1 + ldl;
            const ozaki_complex64_t *l3 = l2 + ldl;
            float64x2_t dr0a = vdupq_n_f64(0.0), di0a = vdupq_n_f64(0.0);
            float64x2_t dr0b = vdupq_n_f64(0.0), di0b = vdupq_n_f64(0.0);
            float64x2_t dr1a = vdupq_n_f64(0.0), di1a = vdupq_n_f64(0.0);
            float64x2_t dr1b = vdupq_n_f64(0.0), di1b = vdupq_n_f64(0.0);
            float64x2_t dr2a = vdupq_n_f64(0.0), di2a = vdupq_n_f64(0.0);
            float64x2_t dr2b = vdupq_n_f64(0.0), di2b = vdupq_n_f64(0.0);
            float64x2_t dr3a = vdupq_n_f64(0.0), di3a = vdupq_n_f64(0.0);
            float64x2_t dr3b = vdupq_n_f64(0.0), di3b = vdupq_n_f64(0.0);
            int i = 0;
            for (; i + 3 < rows; i += 4) {
                const float64x2x2_t xva = vld2q_f64((const double *)(xc + i));
                const float64x2x2_t xvb = vld2q_f64((const double *)(xc + i + 2));
                const float64x2x2_t v0a = vld2q_f64((const double *)(l0 + i));
                const float64x2x2_t v0b = vld2q_f64((const double *)(l0 + i + 2));
                dr0a = vfmaq_f64(vfmaq_f64(dr0a, v0a.val[0], xva.val[0]), v0a.val[1], xva.val[1]);
                di0a = vfmsq_f64(vfmaq_f64(di0a, v0a.val[0], xva.val[1]), v0a.val[1], xva.val[0]);
                dr0b = vfmaq_f64(vfmaq_f64(dr0b, v0b.val[0], xvb.val[0]), v0b.val[1], xvb.val[1]);
                di0b = vfmsq_f64(vfmaq_f64(di0b, v0b.val[0], xvb.val[1]), v0b.val[1], xvb.val[0]);
                const float64x2x2_t v1a = vld2q_f64((const double *)(l1 + i));
                const float64x2x2_t v1b = vld2q_f64((const double *)(l1 + i + 2));
                dr1a = vfmaq_f64(vfmaq_f64(dr1a, v1a.val[0], xva.val[0]), v1a.val[1], xva.val[1]);
                di1a = vfmsq_f64(vfmaq_f64(di1a, v1a.val[0], xva.val[1]), v1a.val[1], xva.val[0]);
                dr1b = vfmaq_f64(vfmaq_f64(dr1b, v1b.val[0], xvb.val[0]), v1b.val[1], xvb.val[1]);
                di1b = vfmsq_f64(vfmaq_f64(di1b, v1b.val[0], xvb.val[1]), v1b.val[1], xvb.val[0]);
                const float64x2x2_t v2a = vld2q_f64((const double *)(l2 + i));
                const float64x2x2_t v2b = vld2q_f64((const double *)(l2 + i + 2));
                dr2a = vfmaq_f64(vfmaq_f64(dr2a, v2a.val[0], xva.val[0]), v2a.val[1], xva.val[1]);
                di2a = vfmsq_f64(vfmaq_f64(di2a, v2a.val[0], xva.val[1]), v2a.val[1], xva.val[0]);
                dr2b = vfmaq_f64(vfmaq_f64(dr2b, v2b.val[0], xvb.val[0]), v2b.val[1], xvb.val[1]);
                di2b = vfmsq_f64(vfmaq_f64(di2b, v2b.val[0], xvb.val[1]), v2b.val[1], xvb.val[0]);
                const float64x2x2_t v3a = vld2q_f64((const double *)(l3 + i));
                const float64x2x2_t v3b = vld2q_f64((const double *)(l3 + i + 2));
                dr3a = vfmaq_f64(vfmaq_f64(dr3a, v3a.val[0], xva.val[0]), v3a.val[1], xva.val[1]);
                di3a = vfmsq_f64(vfmaq_f64(di3a, v3a.val[0], xva.val[1]), v3a.val[1], xva.val[0]);
                dr3b = vfmaq_f64(vfmaq_f64(dr3b, v3b.val[0], xvb.val[0]), v3b.val[1], xvb.val[1]);
                di3b = vfmsq_f64(vfmaq_f64(di3b, v3b.val[0], xvb.val[1]), v3b.val[1], xvb.val[0]);
            }
            float64x2_t dr0 = vaddq_f64(dr0a, dr0b), di0 = vaddq_f64(di0a, di0b);
            float64x2_t dr1 = vaddq_f64(dr1a, dr1b), di1 = vaddq_f64(di1a, di1b);
            float64x2_t dr2 = vaddq_f64(dr2a, dr2b), di2 = vaddq_f64(di2a, di2b);
            float64x2_t dr3 = vaddq_f64(dr3a, dr3b), di3 = vaddq_f64(di3a, di3b);
            for (; i + 1 < rows; i += 2) {
                const float64x2x2_t xv = vld2q_f64((const double *)(xc + i));
                const float64x2x2_t v0 = vld2q_f64((const double *)(l0 + i));
                dr0 = vfmaq_f64(vfmaq_f64(dr0, v0.val[0], xv.val[0]), v0.val[1], xv.val[1]);
                di0 = vfmsq_f64(vfmaq_f64(di0, v0.val[0], xv.val[1]), v0.val[1], xv.val[0]);
                const float64x2x2_t v1 = vld2q_f64((const double *)(l1 + i));
                dr1 = vfmaq_f64(vfmaq_f64(dr1, v1.val[0], xv.val[0]), v1.val[1], xv.val[1]);
                di1 = vfmsq_f64(vfmaq_f64(di1, v1.val[0], xv.val[1]), v1.val[1], xv.val[0]);
                const float64x2x2_t v2 = vld2q_f64((const double *)(l2 + i));
                dr2 = vfmaq_f64(vfmaq_f64(dr2, v2.val[0], xv.val[0]), v2.val[1], xv.val[1]);
                di2 = vfmsq_f64(vfmaq_f64(di2, v2.val[0], xv.val[1]), v2.val[1], xv.val[0]);
                const float64x2x2_t v3 = vld2q_f64((const double *)(l3 + i));
                dr3 = vfmaq_f64(vfmaq_f64(dr3, v3.val[0], xv.val[0]), v3.val[1], xv.val[1]);
                di3 = vfmsq_f64(vfmaq_f64(di3, v3.val[0], xv.val[1]), v3.val[1], xv.val[0]);
            }
            double s0r = vaddvq_f64(dr0), s0i = vaddvq_f64(di0);
            double s1r = vaddvq_f64(dr1), s1i = vaddvq_f64(di1);
            double s2r = vaddvq_f64(dr2), s2i = vaddvq_f64(di2);
            double s3r = vaddvq_f64(dr3), s3i = vaddvq_f64(di3);
            if (i < rows) {
                const double xri = xc[i].re, xii = xc[i].im;
                s0r += l0[i].re * xri + l0[i].im * xii;
                s0i += l0[i].re * xii - l0[i].im * xri;
                s1r += l1[i].re * xri + l1[i].im * xii;
                s1i += l1[i].re * xii - l1[i].im * xri;
                s2r += l2[i].re * xri + l2[i].im * xii;
                s2i += l2[i].re * xii - l2[i].im * xri;
                s3r += l3[i].re * xri + l3[i].im * xii;
                s3i += l3[i].re * xii - l3[i].im * xri;
            }
            bc[j + 0].re -= s0r; bc[j + 0].im -= s0i;
            bc[j + 1].re -= s1r; bc[j + 1].im -= s1i;
            bc[j + 2].re -= s2r; bc[j + 2].im -= s2i;
            bc[j + 3].re -= s3r; bc[j + 3].im -= s3i;
        }
        for (; j + 1 < j1; j += 2) {
            const ozaki_complex64_t *l0 = L_blk + (size_t)(j + 0) * ldl;
            const ozaki_complex64_t *l1 = l0 + ldl;
            float64x2_t dr0a = vdupq_n_f64(0.0), di0a = vdupq_n_f64(0.0);
            float64x2_t dr0b = vdupq_n_f64(0.0), di0b = vdupq_n_f64(0.0);
            float64x2_t dr1a = vdupq_n_f64(0.0), di1a = vdupq_n_f64(0.0);
            float64x2_t dr1b = vdupq_n_f64(0.0), di1b = vdupq_n_f64(0.0);
            int i = 0;
            for (; i + 3 < rows; i += 4) {
                const float64x2x2_t xva = vld2q_f64((const double *)(xc + i));
                const float64x2x2_t xvb = vld2q_f64((const double *)(xc + i + 2));
                const float64x2x2_t v0a = vld2q_f64((const double *)(l0 + i));
                const float64x2x2_t v0b = vld2q_f64((const double *)(l0 + i + 2));
                dr0a = vfmaq_f64(vfmaq_f64(dr0a, v0a.val[0], xva.val[0]), v0a.val[1], xva.val[1]);
                di0a = vfmsq_f64(vfmaq_f64(di0a, v0a.val[0], xva.val[1]), v0a.val[1], xva.val[0]);
                dr0b = vfmaq_f64(vfmaq_f64(dr0b, v0b.val[0], xvb.val[0]), v0b.val[1], xvb.val[1]);
                di0b = vfmsq_f64(vfmaq_f64(di0b, v0b.val[0], xvb.val[1]), v0b.val[1], xvb.val[0]);
                const float64x2x2_t v1a = vld2q_f64((const double *)(l1 + i));
                const float64x2x2_t v1b = vld2q_f64((const double *)(l1 + i + 2));
                dr1a = vfmaq_f64(vfmaq_f64(dr1a, v1a.val[0], xva.val[0]), v1a.val[1], xva.val[1]);
                di1a = vfmsq_f64(vfmaq_f64(di1a, v1a.val[0], xva.val[1]), v1a.val[1], xva.val[0]);
                dr1b = vfmaq_f64(vfmaq_f64(dr1b, v1b.val[0], xvb.val[0]), v1b.val[1], xvb.val[1]);
                di1b = vfmsq_f64(vfmaq_f64(di1b, v1b.val[0], xvb.val[1]), v1b.val[1], xvb.val[0]);
            }
            float64x2_t dr0 = vaddq_f64(dr0a, dr0b), di0 = vaddq_f64(di0a, di0b);
            float64x2_t dr1 = vaddq_f64(dr1a, dr1b), di1 = vaddq_f64(di1a, di1b);
            for (; i + 1 < rows; i += 2) {
                const float64x2x2_t xv = vld2q_f64((const double *)(xc + i));
                const float64x2x2_t v0 = vld2q_f64((const double *)(l0 + i));
                dr0 = vfmaq_f64(vfmaq_f64(dr0, v0.val[0], xv.val[0]), v0.val[1], xv.val[1]);
                di0 = vfmsq_f64(vfmaq_f64(di0, v0.val[0], xv.val[1]), v0.val[1], xv.val[0]);
                const float64x2x2_t v1 = vld2q_f64((const double *)(l1 + i));
                dr1 = vfmaq_f64(vfmaq_f64(dr1, v1.val[0], xv.val[0]), v1.val[1], xv.val[1]);
                di1 = vfmsq_f64(vfmaq_f64(di1, v1.val[0], xv.val[1]), v1.val[1], xv.val[0]);
            }
            double s0r = vaddvq_f64(dr0), s0i = vaddvq_f64(di0);
            double s1r = vaddvq_f64(dr1), s1i = vaddvq_f64(di1);
            if (i < rows) {
                const double xri = xc[i].re, xii = xc[i].im;
                s0r += l0[i].re * xri + l0[i].im * xii;
                s0i += l0[i].re * xii - l0[i].im * xri;
                s1r += l1[i].re * xri + l1[i].im * xii;
                s1i += l1[i].re * xii - l1[i].im * xri;
            }
            bc[j + 0].re -= s0r; bc[j + 0].im -= s0i;
            bc[j + 1].re -= s1r; bc[j + 1].im -= s1i;
        }
#endif
        for (; j < j1; ++j) {
            const ozaki_complex64_t *lj = L_blk + (size_t)j * ldl;
            double sr = 0.0, si = 0.0;
#if OZAKI_ZSME_HAVE_GCD_NEON
            float64x2_t dr = vdupq_n_f64(0.0), di = vdupq_n_f64(0.0);
            int i = 0;
            for (; i + 1 < rows; i += 2) {
                const float64x2x2_t xv = vld2q_f64((const double *)(xc + i));
                const float64x2x2_t lv = vld2q_f64((const double *)(lj + i));
                dr = vfmaq_f64(vfmaq_f64(dr, lv.val[0], xv.val[0]), lv.val[1], xv.val[1]);
                di = vfmsq_f64(vfmaq_f64(di, lv.val[0], xv.val[1]), lv.val[1], xv.val[0]);
            }
            sr = vaddvq_f64(dr);
            si = vaddvq_f64(di);
            if (i < rows) {
                sr += lj[i].re * xc[i].re + lj[i].im * xc[i].im;
                si += lj[i].re * xc[i].im - lj[i].im * xc[i].re;
            }
#else
            for (int i = 0; i < rows; ++i) {
                sr += lj[i].re * xc[i].re + lj[i].im * xc[i].im;
                si += lj[i].re * xc[i].im - lj[i].im * xc[i].re;
            }
#endif
            bc[j].re -= sr;
            bc[j].im -= si;
        }
    }
}

static void zfast_trsm_diag_leaf64(
    int mode, int kb, int nrhs,
    const ozaki_complex64_t *T, int ldt,
    ozaki_complex64_t *B, int ldb) {
    const size_t ldt_sz = (size_t)ldt;
    const size_t ldb_sz = (size_t)ldb;
    if (mode == ZFAST_TRSM_LOWER_UNIT || mode == ZFAST_TRSM_LOWER_NONUNIT) {
        const bool nonunit = (mode == ZFAST_TRSM_LOWER_NONUNIT);
        for (int c = 0; c < nrhs; ++c) {
            ozaki_complex64_t *bc = B + (size_t)c * ldb_sz;
            for (int k = 0; k < kb; ++k) {
                const ozaki_complex64_t *tk = T + (size_t)k * ldt_sz;
                ozaki_complex64_t xk = bc[k];
                if (nonunit) {
                    const ozaki_complex64_t dk = tk[k];
                    xk = (dk.im == 0.0)
                        ? (ozaki_complex64_t){xk.re / dk.re, xk.im / dk.re}
                        : z_div(xk, dk);
                    bc[k] = xk;
                }
                if (xk.re == 0.0 && xk.im == 0.0) continue;
                int i = k + 1;
#if OZAKI_ZSME_HAVE_GCD_NEON
                const float64x2_t xvec = vld1q_f64((const double *)&xk);
                for (; i + 1 < kb; i += 2) {
                    float64x2x2_t bv = vld2q_f64((const double *)(bc + i));
                    const float64x2x2_t tv = vld2q_f64((const double *)(tk + i));
                    const float64x2_t pr = vsubq_f64(vmulq_laneq_f64(tv.val[0], xvec, 0), vmulq_laneq_f64(tv.val[1], xvec, 1));
                    const float64x2_t pi = vaddq_f64(vmulq_laneq_f64(tv.val[0], xvec, 1), vmulq_laneq_f64(tv.val[1], xvec, 0));
                    bv.val[0] = vsubq_f64(bv.val[0], pr);
                    bv.val[1] = vsubq_f64(bv.val[1], pi);
                    vst2q_f64((double *)(bc + i), bv);
                }
#endif
                for (; i < kb; ++i) {
                    bc[i].re -= (tk[i].re * xk.re - tk[i].im * xk.im);
                    bc[i].im -= (tk[i].re * xk.im + tk[i].im * xk.re);
                }
            }
        }
    } else if (mode == ZFAST_TRSM_UPPER) {
        for (int c = 0; c < nrhs; ++c) {
            ozaki_complex64_t *bc = B + (size_t)c * ldb_sz;
            for (int k = kb - 1; k >= 0; --k) {
                const ozaki_complex64_t *uk = T + (size_t)k * ldt_sz;
                const ozaki_complex64_t xk = z_div(bc[k], uk[k]);
                bc[k] = xk;
                if (xk.re == 0.0 && xk.im == 0.0) continue;
                int i = 0;
#if OZAKI_ZSME_HAVE_GCD_NEON
                const float64x2_t xvec = vld1q_f64((const double *)&xk);
                for (; i + 1 < k; i += 2) {
                    float64x2x2_t bv = vld2q_f64((const double *)(bc + i));
                    const float64x2x2_t uv = vld2q_f64((const double *)(uk + i));
                    const float64x2_t pr = vsubq_f64(vmulq_laneq_f64(uv.val[0], xvec, 0), vmulq_laneq_f64(uv.val[1], xvec, 1));
                    const float64x2_t pi = vaddq_f64(vmulq_laneq_f64(uv.val[0], xvec, 1), vmulq_laneq_f64(uv.val[1], xvec, 0));
                    bv.val[0] = vsubq_f64(bv.val[0], pr);
                    bv.val[1] = vsubq_f64(bv.val[1], pi);
                    vst2q_f64((double *)(bc + i), bv);
                }
#endif
                for (; i < k; ++i) {
                    bc[i].re -= (uk[i].re * xk.re - uk[i].im * xk.im);
                    bc[i].im -= (uk[i].re * xk.im + uk[i].im * xk.re);
                }
            }
        }
    } else {
        /* ZFAST_TRSM_LOWER_CONJTRANS: accumulate dot freshly before subtracting from bc[i] once */
        for (int c = 0; c < nrhs; ++c) {
            ozaki_complex64_t *bc = B + (size_t)c * ldb_sz;
            for (int i = kb - 1; i >= 0; --i) {
                const ozaki_complex64_t *li = T + (size_t)i * ldt_sz;
                double dr = 0.0, di = 0.0;
                int k = i + 1;
#if OZAKI_ZSME_HAVE_GCD_NEON
                float64x2_t vdr = vdupq_n_f64(0.0), vdi = vdupq_n_f64(0.0);
                for (; k + 1 < kb; k += 2) {
                    const float64x2x2_t lv = vld2q_f64((const double *)(li + k));
                    const float64x2x2_t xv = vld2q_f64((const double *)(bc + k));
                    vdr = vfmaq_f64(vfmaq_f64(vdr, lv.val[0], xv.val[0]), lv.val[1], xv.val[1]);
                    vdi = vfmsq_f64(vfmaq_f64(vdi, lv.val[0], xv.val[1]), lv.val[1], xv.val[0]);
                }
                dr = vaddvq_f64(vdr);
                di = vaddvq_f64(vdi);
#endif
                for (; k < kb; ++k) {
                    const double lr = li[k].re;
                    const double lim = li[k].im;
                    const double xr = bc[k].re;
                    const double xi = bc[k].im;
                    dr += (lr * xr + lim * xi);
                    di += (lr * xi - lim * xr);
                }
                const double sr = bc[i].re - dr;
                const double si = bc[i].im - di;
                const ozaki_complex64_t dconj = z_conj(li[i]);
                bc[i] = (dconj.im == 0.0)
                    ? (ozaki_complex64_t){sr / dconj.re, si / dconj.re}
                    : z_div((ozaki_complex64_t){sr, si}, dconj);
            }
        }
    }
}

static void zfast_trsm_diag_block(
    int mode, int kb, int nrhs,
    const ozaki_complex64_t *T, int ldt,
    ozaki_complex64_t *B, int ldb) {
    if (kb <= 64) {
        zfast_trsm_diag_leaf64(mode, kb, nrhs, T, ldt, B, ldb);
        return;
    }
    const int k1 = kb / 2;
    const int k2 = kb - k1;
    const size_t ldt_sz = (size_t)ldt;
    const size_t ldb_sz = (size_t)ldb;
    if (mode == ZFAST_TRSM_LOWER_UNIT || mode == ZFAST_TRSM_LOWER_NONUNIT) {
        zfast_trsm_diag_block(mode, k1, nrhs, T, ldt, B, ldb);
        zfast_gemv_sub_rows(k1, kb, k1, nrhs, T, ldt_sz, B, ldb_sz, B, ldb_sz);
        zfast_trsm_diag_block(mode, k2, nrhs, T + (size_t)k1 * ldt_sz + (size_t)k1, ldt, B + (size_t)k1, ldb);
    } else if (mode == ZFAST_TRSM_UPPER) {
        zfast_trsm_diag_block(mode, k2, nrhs, T + (size_t)k1 * ldt_sz + (size_t)k1, ldt, B + (size_t)k1, ldb);
        zfast_gemv_sub_rows(0, k1, k2, nrhs, T + (size_t)k1 * ldt_sz, ldt_sz, B + (size_t)k1, ldb_sz, B, ldb_sz);
        zfast_trsm_diag_block(mode, k1, nrhs, T, ldt, B, ldb);
    } else {
        zfast_trsm_diag_block(mode, k2, nrhs, T + (size_t)k1 * ldt_sz + (size_t)k1, ldt, B + (size_t)k1, ldb);
        zfast_gemv_conjtrans_sub_cols(0, k1, k2, nrhs, T + (size_t)k1, ldt_sz, B + (size_t)k1, ldb_sz, B, ldb_sz);
        zfast_trsm_diag_block(mode, k1, nrhs, T, ldt, B, ldb);
    }
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    int mode;
    int m;
    int nrhs;
    int nb;
    const ozaki_complex64_t *T;
    int ldt;
    ozaki_complex64_t *B;
    int ldb;
    ozaki_complex64_t *y_parts;
    size_t part_stride;
    size_t y_ld;
    _Alignas(128) atomic_int col_cursor[2];
    zsme_team_barrier_t bar;
} zfast_trsm_team_ctx_t;

static void zfast_trsm_team_worker(int tid, int nthreads, void *opaque) {
    zfast_trsm_team_ctx_t *ctx = (zfast_trsm_team_ctx_t *)opaque;
    const int mode = ctx->mode;
    const int m = ctx->m;
    const int nrhs = ctx->nrhs;
    const int nb = ctx->nb;
    const ozaki_complex64_t *T = ctx->T;
    const int ldt = ctx->ldt;
    const size_t ldt_sz = (size_t)ldt;
    ozaki_complex64_t *B = ctx->B;
    const int ldb = ctx->ldb;
    const size_t ldb_sz = (size_t)ldb;
    ozaki_complex64_t *y_parts = ctx->y_parts;
    const size_t part_stride = ctx->part_stride;
    const size_t y_ld = ctx->y_ld;
    int local_sense = 0;

    if (mode == ZFAST_TRSM_LOWER_UNIT || mode == ZFAST_TRSM_LOWER_NONUNIT) {
        /* Lazy column-partitioned streaming: zero y_parts[tid] ONCE; reduce ONLY the next kb rows! */
        ozaki_complex64_t *y_my = y_parts + (size_t)tid * part_stride;
        for (int c = 0; c < nrhs; ++c) {
            memset(y_my + (size_t)c * y_ld, 0, (size_t)m * sizeof(ozaki_complex64_t));
        }
        const int kb0 = z_min_int(nb, m);
        if (tid == 0) {
            zfast_trsm_diag_block(mode, kb0, nrhs, T, ldt, B, ldb);
            atomic_store_explicit(&ctx->col_cursor[0], 0, memory_order_relaxed);
        }
        for (int k = 0, step = 0; k < m; k += nb, ++step) {
            const int kb = z_min_int(nb, m - k);
            const int next_k = k + kb;
            const int m_rem = m - next_k;
            zsme_team_barrier_wait_n(&ctx->bar, &local_sense, nthreads);
            if (m_rem <= 0) break;

            const int cslot = step & 1;
            const ozaki_complex64_t *M_blk = T + (size_t)k * ldt_sz + (size_t)next_k;
            const ozaki_complex64_t *X_blk = B + (size_t)k;
            ozaki_complex64_t *y_dst = y_my + (size_t)next_k;
            for (;;) {
                const int j0 = atomic_fetch_add_explicit(&ctx->col_cursor[cslot], 4, memory_order_relaxed);
                if (j0 >= kb) break;
                const int j1 = z_min_int(j0 + 4, kb);
                zfast_gemv_col_accum_add_4col(
                    m_rem, j0, j1, nrhs, M_blk, ldt_sz, X_blk, ldb_sz, y_dst, y_ld);
            }
            zsme_team_barrier_wait_n(&ctx->bar, &local_sense, nthreads);

            if (tid == 0) {
                const int next_kb = z_min_int(nb, m_rem);
                zfast_reduce_sub_rows(
                    next_k, next_k + next_kb, nrhs, nthreads, y_parts, part_stride, y_ld, B, ldb_sz);
                zfast_trsm_diag_block(
                    mode, next_kb, nrhs,
                    T + (size_t)next_k * ldt_sz + (size_t)next_k, ldt,
                    B + (size_t)next_k, ldb);
                atomic_store_explicit(&ctx->col_cursor[(step + 1) & 1], 0, memory_order_relaxed);
            }
        }
    } else if (mode == ZFAST_TRSM_UPPER) {
        ozaki_complex64_t *y_my = y_parts + (size_t)tid * part_stride;
        for (int c = 0; c < nrhs; ++c) {
            memset(y_my + (size_t)c * y_ld, 0, (size_t)m * sizeof(ozaki_complex64_t));
        }
        const int k_start = ((m - 1) / nb) * nb;
        const int kb0 = m - k_start;
        if (tid == 0) {
            zfast_trsm_diag_block(
                mode, kb0, nrhs,
                T + (size_t)k_start * ldt_sz + (size_t)k_start, ldt,
                B + (size_t)k_start, ldb);
            atomic_store_explicit(&ctx->col_cursor[0], 0, memory_order_relaxed);
        }
        for (int k = k_start, step = 0; k >= 0; k -= nb, ++step) {
            const int kb = z_min_int(nb, m - k);
            zsme_team_barrier_wait_n(&ctx->bar, &local_sense, nthreads);
            if (k <= 0) break;

            const int cslot = step & 1;
            const ozaki_complex64_t *M_blk = T + (size_t)k * ldt_sz;
            const ozaki_complex64_t *X_blk = B + (size_t)k;
            for (;;) {
                const int j0 = atomic_fetch_add_explicit(&ctx->col_cursor[cslot], 4, memory_order_relaxed);
                if (j0 >= kb) break;
                const int j1 = z_min_int(j0 + 4, kb);
                zfast_gemv_col_accum_add_4col(
                    k, j0, j1, nrhs, M_blk, ldt_sz, X_blk, ldb_sz, y_my, y_ld);
            }
            zsme_team_barrier_wait_n(&ctx->bar, &local_sense, nthreads);

            if (tid == 0) {
                const int next_k = k - nb;
                zfast_reduce_sub_rows(
                    next_k, k, nrhs, nthreads, y_parts, part_stride, y_ld, B, ldb_sz);
                zfast_trsm_diag_block(
                    mode, nb, nrhs,
                    T + (size_t)next_k * ldt_sz + (size_t)next_k, ldt,
                    B + (size_t)next_k, ldb);
                atomic_store_explicit(&ctx->col_cursor[(step + 1) & 1], 0, memory_order_relaxed);
            }
        }
    } else {
        /* Left-looking ZFAST_TRSM_LOWER_CONJTRANS (L^H * X = B) with atomic 4-col work-stealing:
         * auto-balances 6 Super + 12 Perf cores and activates the 4-col NEON dot kernel! */
        const int k_start = ((m - 1) / nb) * nb;
        for (int k = k_start, step = 0; k >= 0; k -= nb, ++step) {
            const int kb = z_min_int(nb, m - k);
            const int m_rem = m - (k + kb);
            if (m_rem > 0) {
                const int cslot = step & 1;
                const ozaki_complex64_t *L_blk = T + (size_t)k * ldt_sz + (size_t)(k + kb);
                const ozaki_complex64_t *X_blk = B + (size_t)(k + kb);
                ozaki_complex64_t *B_out = B + (size_t)k;
                for (;;) {
                    const int j0 = atomic_fetch_add_explicit(&ctx->col_cursor[cslot], 4, memory_order_relaxed);
                    if (j0 >= kb) break;
                    const int j1 = z_min_int(j0 + 4, kb);
                    zfast_gemv_conjtrans_sub_cols(
                        j0, j1, m_rem, nrhs, L_blk, ldt_sz, X_blk, ldb_sz, B_out, ldb_sz);
                }
                zsme_team_barrier_wait_n(&ctx->bar, &local_sense, nthreads);
            }
            if (tid == 0) {
                zfast_trsm_diag_block(
                    mode, kb, nrhs,
                    T + (size_t)k * ldt_sz + (size_t)k, ldt,
                    B + (size_t)k, ldb);
                atomic_store_explicit(&ctx->col_cursor[(step + 1) & 1], 0, memory_order_relaxed);
            }
            zsme_team_barrier_wait_n(&ctx->bar, &local_sense, nthreads);
        }
    }
}
static int zfast_non_sme_threads(void) {
    static atomic_int cached = 0;
    int n = atomic_load_explicit(&cached, memory_order_acquire);
    if (n > 0) return ozaki_cpu_limit_threads(n);
    int val = 0;
    size_t sz = sizeof(val);
    if (sysctlbyname("hw.perflevel0.logicalcpu", &val, &sz, NULL, 0) != 0 || val < 2) {
        long cpu = sysconf(_SC_NPROCESSORS_ONLN);
        val = (cpu > 0) ? (int)cpu : 4;
    }
    if (val < 2) val = 2;
    if (val > 8) val = 8;
    atomic_store_explicit(&cached, val, memory_order_release);
    return ozaki_cpu_limit_threads(val);
}
#endif

static int zfast_trsm_left(
    int mode, int m, int nrhs,
    const ozaki_complex64_t *T, int ldt,
    ozaki_complex64_t *B, int ldb) {
    const size_t ldt_sz = (size_t)ldt;
    const size_t ldb_sz = (size_t)ldb;
#if OZAKI_ZSME_HAVE_GCD_NEON
    {
        const bool has_sme = (ozaki_cpu_sme_neon_available() != 0);
        int max_t = 0;
        if (has_sme) {
            int sme = 0, neon = 0;
            ozaki_cpu_sme_neon_get_config(NULL, &sme, &neon);
            max_t = ozaki_cpu_limit_threads((sme + neon > 0)
                ? z_min_int(ZSME_ALL_TEAM_MAX, sme + neon)
                : ZSME_ALL_TEAM_MAX);
        } else if (m >= 1024) {
            max_t = zfast_non_sme_threads();
        }
        if (max_t >= 2) {
            const int nb = zfast_trsm_select_nb(m, max_t);
            const bool need_y = (mode != ZFAST_TRSM_LOWER_CONJTRANS);
            const size_t y_ld = ((size_t)m + 7u) & ~(size_t)7u;
            const size_t part_stride = (y_ld * (size_t)nrhs + 7u) & ~(size_t)7u;
            bool borrowed = false;
            ozaki_complex64_t *y_parts = NULL;
            if (!need_y || (y_parts = z_acquire_panel_scratch((size_t)max_t * part_stride, &borrowed)) != NULL) {
                zfast_trsm_team_ctx_t ctx;
                memset(&ctx, 0, sizeof(ctx));
                ctx.mode = mode;
                ctx.m = m;
                ctx.nrhs = nrhs;
                ctx.nb = nb;
                ctx.T = T;
                ctx.ldt = ldt;
                ctx.B = B;
                ctx.ldb = ldb;
                ctx.y_parts = y_parts;
                ctx.part_stride = part_stride;
                ctx.y_ld = y_ld;
                atomic_init(&ctx.col_cursor[0], 0);
                atomic_init(&ctx.col_cursor[1], 0);
                zsme_team_barrier_init(&ctx.bar, max_t);
                int team_rc = has_sme ? ozaki_sme_run_team(max_t, zfast_trsm_team_worker, &ctx) : -1;
                if (team_rc != 0) {
                    atomic_store_explicit(&ctx.col_cursor[0], 0, memory_order_relaxed);
                    atomic_store_explicit(&ctx.col_cursor[1], 0, memory_order_relaxed);
                    zsme_team_barrier_init(&ctx.bar, max_t);
                    team_rc = ozaki_cpu_run_pthread_team(max_t, zfast_trsm_team_worker, &ctx);
                }
                if (y_parts) z_release_panel_scratch(y_parts, borrowed);
                if (team_rc == 0) return 0;
            }
        }
    }
    /* Deadlock-free GCD fallback on non-SME Apple Silicon (e.g. M2): outer k on caller,
     * barrier-free parallel dispatch_apply per trailing update. */
    const int nb_gcd = zfast_trsm_select_nb(m, 8);
    if (mode == ZFAST_TRSM_LOWER_UNIT || mode == ZFAST_TRSM_LOWER_NONUNIT) {
        for (int k = 0; k < m; k += nb_gcd) {
            const int kb = z_min_int(nb_gcd, m - k);
            zfast_trsm_diag_block(
                mode, kb, nrhs,
                T + (size_t)k * ldt_sz + (size_t)k, ldt,
                B + (size_t)k, ldb);
            const int rem = m - (k + kb);
            if (rem >= 512) {
                const size_t nchunks = (size_t)z_min_int(8, (rem + 255) / 256);
                ozaki_cpu_dispatch_apply(nchunks, ^(size_t t) {
                    const int r0 = k + kb + (int)(((size_t)rem * t) / nchunks);
                    const int r1 = k + kb + (int)(((size_t)rem * (t + 1u)) / nchunks);
                    zfast_gemv_sub_rows(
                        r0, r1, kb, nrhs,
                        T + (size_t)k * ldt_sz, ldt_sz,
                        B + (size_t)k, ldb_sz,
                        B, ldb_sz);
                });
            } else if (rem > 0) {
                zfast_gemv_sub_rows(
                    k + kb, m, kb, nrhs,
                    T + (size_t)k * ldt_sz, ldt_sz,
                    B + (size_t)k, ldb_sz,
                    B, ldb_sz);
            }
        }
        return 0;
    } else if (mode == ZFAST_TRSM_UPPER) {
        const int k_start = ((m - 1) / nb_gcd) * nb_gcd;
        for (int k = k_start; k >= 0; k -= nb_gcd) {
            const int kb = z_min_int(nb_gcd, m - k);
            zfast_trsm_diag_block(
                mode, kb, nrhs,
                T + (size_t)k * ldt_sz + (size_t)k, ldt,
                B + (size_t)k, ldb);
            if (k >= 512) {
                const size_t nchunks = (size_t)z_min_int(8, (k + 255) / 256);
                ozaki_cpu_dispatch_apply(nchunks, ^(size_t t) {
                    const int r0 = (int)(((size_t)k * t) / nchunks);
                    const int r1 = (int)(((size_t)k * (t + 1u)) / nchunks);
                    zfast_gemv_sub_rows(
                        r0, r1, kb, nrhs,
                        T + (size_t)k * ldt_sz, ldt_sz,
                        B + (size_t)k, ldb_sz,
                        B, ldb_sz);
                });
            } else if (k > 0) {
                zfast_gemv_sub_rows(
                    0, k, kb, nrhs,
                    T + (size_t)k * ldt_sz, ldt_sz,
                    B + (size_t)k, ldb_sz,
                    B, ldb_sz);
            }
        }
        return 0;
    } else {
        /* Left-looking GCD fallback for L^H * X = B (contiguous full columns!). */
        const int k_start = ((m - 1) / nb_gcd) * nb_gcd;
        for (int k = k_start; k >= 0; k -= nb_gcd) {
            const int kb = z_min_int(nb_gcd, m - k);
            const int m_rem = m - (k + kb);
            if (m_rem > 0) {
                if (kb >= 32 && m_rem >= 256) {
                    const size_t nchunks = (size_t)z_min_int(8, kb / 8);
                    ozaki_cpu_dispatch_apply(nchunks, ^(size_t t) {
                        const int j0 = (int)(((size_t)kb * t) / nchunks);
                        const int j1 = (int)(((size_t)kb * (t + 1u)) / nchunks);
                        zfast_gemv_conjtrans_sub_cols(
                            j0, j1, m_rem, nrhs,
                            T + (size_t)k * ldt_sz + (size_t)(k + kb), ldt_sz,
                            B + (size_t)(k + kb), ldb_sz,
                            B + (size_t)k, ldb_sz);
                    });
                } else {
                    zfast_gemv_conjtrans_sub_cols(
                        0, kb, m_rem, nrhs,
                        T + (size_t)k * ldt_sz + (size_t)(k + kb), ldt_sz,
                        B + (size_t)(k + kb), ldb_sz,
                        B + (size_t)k, ldb_sz);
                }
            }
            zfast_trsm_diag_block(
                mode, kb, nrhs,
                T + (size_t)k * ldt_sz + (size_t)k, ldt,
                B + (size_t)k, ldb);
        }
        return 0;
    }
#else
    if (mode == ZFAST_TRSM_LOWER_UNIT || mode == ZFAST_TRSM_LOWER_NONUNIT) {
        for (int k = 0; k < m; k += ZFAST_TRSM_NB) {
            const int kb = z_min_int(ZFAST_TRSM_NB, m - k);
            zfast_trsm_diag_block(
                mode, kb, nrhs,
                T + (size_t)k * ldt_sz + (size_t)k, ldt,
                B + (size_t)k, ldb);
            if (k + kb < m) {
                zfast_gemv_sub_rows(
                    k + kb, m, kb, nrhs,
                    T + (size_t)k * ldt_sz, ldt_sz,
                    B + (size_t)k, ldb_sz,
                    B, ldb_sz);
            }
        }
    } else if (mode == ZFAST_TRSM_UPPER) {
        const int k_start = ((m - 1) / ZFAST_TRSM_NB) * ZFAST_TRSM_NB;
        for (int k = k_start; k >= 0; k -= ZFAST_TRSM_NB) {
            const int kb = z_min_int(ZFAST_TRSM_NB, m - k);
            zfast_trsm_diag_block(
                mode, kb, nrhs,
                T + (size_t)k * ldt_sz + (size_t)k, ldt,
                B + (size_t)k, ldb);
            if (k > 0) {
                zfast_gemv_sub_rows(
                    0, k, kb, nrhs,
                    T + (size_t)k * ldt_sz, ldt_sz,
                    B + (size_t)k, ldb_sz,
                    B, ldb_sz);
            }
        }
    } else {
        const int k_start = ((m - 1) / ZFAST_TRSM_NB) * ZFAST_TRSM_NB;
        for (int k = k_start; k >= 0; k -= ZFAST_TRSM_NB) {
            const int kb = z_min_int(ZFAST_TRSM_NB, m - k);
            const int m_rem = m - (k + kb);
            if (m_rem > 0) {
                zfast_gemv_conjtrans_sub_cols(
                    0, kb, m_rem, nrhs,
                    T + (size_t)k * ldt_sz + (size_t)(k + kb), ldt_sz,
                    B + (size_t)(k + kb), ldb_sz,
                    B + (size_t)k, ldb_sz);
            }
            zfast_trsm_diag_block(
                mode, kb, nrhs,
                T + (size_t)k * ldt_sz + (size_t)k, ldt,
                B + (size_t)k, ldb);
        }
    }
    return 0;
#endif
}

/* ============================================================================
 * Blocked/Recursive Complex ZTRTRI + Exact Scale-Invariant Inf-Norm Guard
 * ============================================================================ */

static int ztrtri_lower_leaf(
    int n, bool unit_diag,
    const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *W, int ldw) {
    const size_t ldl_sz = (size_t)ldl;
    const size_t ldw_sz = (size_t)ldw;

    if (!unit_diag) {
        for (int j = 0; j < n; ++j) {
            const ozaki_complex64_t d = L[(size_t)j * ldl_sz + (size_t)j];
            if (!isfinite(d.re) || !isfinite(d.im) || (d.re == 0.0 && d.im == 0.0)) {
                return j + 1;
            }
        }
    }

    for (int j = 0; j < n; ++j) {
        ozaki_complex64_t *wj = W + (size_t)j * ldw_sz;
        if (j > 0) {
            memset(wj, 0, (size_t)j * sizeof(ozaki_complex64_t));
        }
        if (unit_diag) {
            wj[j] = (ozaki_complex64_t){1.0, 0.0};
        } else {
            const ozaki_complex64_t dj = L[(size_t)j * ldl_sz + (size_t)j];
            wj[j] = (dj.im == 0.0)
                ? (ozaki_complex64_t){1.0 / dj.re, 0.0}
                : z_div((ozaki_complex64_t){1.0, 0.0}, dj);
        }
        if (j + 1 < n) {
            memset(wj + j + 1, 0, (size_t)(n - (j + 1)) * sizeof(ozaki_complex64_t));
        }

        for (int k = j; k < n; ++k) {
            if (k > j && !unit_diag) {
                const ozaki_complex64_t dk = L[(size_t)k * ldl_sz + (size_t)k];
                wj[k] = (dk.im == 0.0)
                    ? (ozaki_complex64_t){wj[k].re / dk.re, wj[k].im / dk.re}
                    : z_div(wj[k], dk);
            }
            const ozaki_complex64_t wk = wj[k];
            if (wk.re == 0.0 && wk.im == 0.0) continue;
            const ozaki_complex64_t *lk = L + (size_t)k * ldl_sz;
            int i = k + 1;
#if OZAKI_ZSME_HAVE_GCD_NEON
            const float64x2_t wv = vld1q_f64((const double *)&wk);
            for (; i + 1 < n; i += 2) {
                float64x2x2_t acc = vld2q_f64((const double *)(wj + i));
                const float64x2x2_t lv = vld2q_f64((const double *)(lk + i));
                acc.val[0] = vfmaq_laneq_f64(vfmsq_laneq_f64(acc.val[0], lv.val[0], wv, 0), lv.val[1], wv, 1);
                acc.val[1] = vfmsq_laneq_f64(vfmsq_laneq_f64(acc.val[1], lv.val[0], wv, 1), lv.val[1], wv, 0);
                vst2q_f64((double *)(wj + i), acc);
            }
#endif
            for (; i < n; ++i) {
                wj[i].re -= (lk[i].re * wk.re - lk[i].im * wk.im);
                wj[i].im -= (lk[i].re * wk.im + lk[i].im * wk.re);
            }
        }
    }
    return 0;
}

static int ztrtri_lower_rec(
    int n, bool unit_diag,
    const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *W, int ldw,
    ozaki_complex64_t *T) {
    if (n <= ZSME_ZTRTRI_LEAF) {
        return ztrtri_lower_leaf(n, unit_diag, L, ldl, W, ldw);
    }
    const int n1 = z_split_half_aligned(n, ZSME_ZTRTRI_LEAF);
    const int n2 = n - n1;
    const size_t ldl_sz = (size_t)ldl;
    const size_t ldw_sz = (size_t)ldw;

    /* Zero strict upper off-diagonal block W12 (n1 x n2) */
    for (int c = 0; c < n2; ++c) {
        memset(W + (size_t)(n1 + c) * ldw_sz, 0, (size_t)n1 * sizeof(ozaki_complex64_t));
    }

    const int rc1 = ztrtri_lower_rec(n1, unit_diag, L, ldl, W, ldw, T);
    if (rc1 != 0) return rc1;

    const ozaki_complex64_t *L22 = L + (size_t)n1 * ldl_sz + (size_t)n1;
    ozaki_complex64_t *W22 = W + (size_t)n1 * ldw_sz + (size_t)n1;
    const int rc2 = ztrtri_lower_rec(n2, unit_diag, L22, ldl, W22, ldw, T);
    if (rc2 != 0) return (rc2 > 0) ? (n1 + rc2) : rc2;

    /* W21 = -W22 * (L21 * W11) using full 18-core SME/NEON ZGEMM.
     * Strict upper triangles of W11 and W22 are exact 0.0, and T has capacity >= n^2/4 >= n2*n1. */
    const ozaki_complex64_t *L21 = L + (size_t)n1;
    ozaki_complex64_t *W21 = W + (size_t)n1;
    int rc = ozaki_sme_neon_zgemm(
        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        n2, n1, n1,
        (ozaki_complex64_t){1.0, 0.0}, L21, ldl, W, ldw,
        (ozaki_complex64_t){0.0, 0.0}, T, n2);
    if (rc != 0) return rc;

    return ozaki_sme_neon_zgemm(
        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        n2, n1, n2,
        (ozaki_complex64_t){-1.0, 0.0}, W22, ldw, T, n2,
        (ozaki_complex64_t){0.0, 0.0}, W21, ldw);
}

static int ztrtri_lower_entry(
    int n, bool unit_diag,
    const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *W, int ldw) {
    if (n < 0) return -1;
    if (n == 0) return 0;
    if (!z_matrices_disjoint_colmajor(L, n, n, ldl, W, n, n, ldw)) return -1;
    if (n <= ZSME_ZTRTRI_LEAF) {
        return ztrtri_lower_leaf(n, unit_diag, L, ldl, W, ldw);
    }
    const size_t t_elems = ((size_t)n * (size_t)n) / 4u + 16u;
#if OZAKI_ZSME_HAVE_GCD_NEON
    bool borrowed = false;
    ozaki_complex64_t *T = z_acquire_panel_scratch(t_elems, &borrowed);
    if (!T) return -2;
    const int rc = ztrtri_lower_rec(n, unit_diag, L, ldl, W, ldw, T);
    z_release_panel_scratch(T, borrowed);
    return rc;
#else
    ozaki_complex64_t *T = (ozaki_complex64_t *)malloc(t_elems * sizeof(ozaki_complex64_t));
    if (!T) return -2;
    const int rc = ztrtri_lower_rec(n, unit_diag, L, ldl, W, ldw, T);
    free(T);
    return rc;
#endif
}

/* Compute exact scale-invariant lower-triangular complex infinity norm:
 *   ||M||_inf = max_{0 <= i < n} sum_{0 <= j <= i} hypot(M(i,j).re, M(i,j).im)
 * (with |M(i,i)| = 1.0 when unit_diag, never reading diagonal or strict upper).
 * Returns false if any active entry or row sum is non-finite. */
#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    int n;
    bool unit_diag;
    const ozaki_complex64_t *M;
    size_t ldm;
    double local_max[ZSME_ALL_TEAM_MAX];
    int local_bad[ZSME_ALL_TEAM_MAX];
} z_lower_norm_ctx_t;

static void z_lower_norm_team_worker(int tid, int nthreads, void *opaque) {
    z_lower_norm_ctx_t *ctx = (z_lower_norm_ctx_t *)opaque;
    const int n = ctx->n;
    const int r0 = (n * tid) / nthreads;
    const int r1 = (n * (tid + 1)) / nthreads;
    if (r0 >= r1) {
        ctx->local_max[tid] = 0.0;
        ctx->local_bad[tid] = 0;
        return;
    }
    const int nr = r1 - r0;
    double stack_rows[512];
    double *rsum = (nr <= 512) ? stack_rows : (double *)malloc((size_t)nr * sizeof(double));
    if (!rsum) {
        ctx->local_max[tid] = INFINITY;
        ctx->local_bad[tid] = 1;
        return;
    }
    for (int i = 0; i < nr; ++i) {
        rsum[i] = ctx->unit_diag ? 1.0 : 0.0;
    }
    int bad = 0;
    const ozaki_complex64_t *M = ctx->M;
    const size_t ldm = ctx->ldm;
    const uint64x2_t exp_m = vdupq_n_u64(0x7FF0000000000000ULL);
    const float64x2_t v_hi = vdupq_n_f64(1e140);
    const float64x2_t v_lo = vdupq_n_f64(1e-140);
    const float64x2_t v_zero = vdupq_n_f64(0.0);
    for (int j = 0; j < r1 && !bad; ++j) {
        const ozaki_complex64_t *col = M + (size_t)j * ldm;
        int i_start = (r0 > j) ? r0 : j;
        if (ctx->unit_diag && i_start == j) i_start = j + 1;
        int i = i_start;
        for (; i + 1 < r1; i += 2) {
            const float64x2x2_t zv = vld2q_f64((const double *)(col + i));
            const uint64x2_t nf0 = vceqq_u64(vandq_u64(vreinterpretq_u64_f64(zv.val[0]), exp_m), exp_m);
            const uint64x2_t nf1 = vceqq_u64(vandq_u64(vreinterpretq_u64_f64(zv.val[1]), exp_m), exp_m);
            if (vmaxvq_u32(vreinterpretq_u32_u64(vorrq_u64(nf0, nf1))) != 0u) {
                bad = 1;
                break;
            }
            const float64x2_t ar = vabsq_f64(zv.val[0]);
            const float64x2_t ai = vabsq_f64(zv.val[1]);
            const float64x2_t mx2 = vmaxnmq_f64(ar, ai);
            const uint64x2_t hi_m = vcgtq_f64(mx2, v_hi);
            const uint64x2_t lo_m = vandq_u64(vcgtq_f64(mx2, v_zero), vcltq_f64(mx2, v_lo));
            if (vmaxvq_u32(vreinterpretq_u32_u64(vorrq_u64(hi_m, lo_m))) == 0u) {
                const float64x2_t mag = vsqrtq_f64(vfmaq_f64(vmulq_f64(ar, ar), ai, ai));
                vst1q_f64(rsum + (i - r0), vaddq_f64(vld1q_f64(rsum + (i - r0)), mag));
            } else {
                rsum[i - r0]     += hypot(col[i].re, col[i].im);
                rsum[i - r0 + 1] += hypot(col[i + 1].re, col[i + 1].im);
            }
        }
        for (; i < r1; ++i) {
            const double re = col[i].re;
            const double im = col[i].im;
            if (!isfinite(re) || !isfinite(im)) {
                bad = 1;
                break;
            }
            rsum[i - r0] += hypot(re, im);
        }
    }
    double mx = 0.0;
    if (!bad) {
        for (int i = 0; i < nr; ++i) {
            if (!isfinite(rsum[i])) {
                bad = 1;
                break;
            }
            if (rsum[i] > mx) mx = rsum[i];
        }
    }
    if (rsum != stack_rows) free(rsum);
    ctx->local_max[tid] = mx;
    ctx->local_bad[tid] = bad;
}
#endif

static bool z_lower_inf_norm_and_finite(
    int n, bool unit_diag,
    const ozaki_complex64_t *M, int ldm,
    double *out_norm) {
    if (n == 0) {
        *out_norm = 0.0;
        return true;
    }
#if OZAKI_ZSME_HAVE_GCD_NEON
    if (n >= 256) {
        z_lower_norm_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.n = n;
        ctx.unit_diag = unit_diag;
        ctx.M = M;
        ctx.ldm = (size_t)ldm;
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, z_lower_norm_team_worker, &ctx) == 0) {
            double mx = 0.0;
            for (int t = 0; t < ZSME_ALL_TEAM_MAX; ++t) {
                if (ctx.local_bad[t]) return false;
                if (ctx.local_max[t] > mx) mx = ctx.local_max[t];
            }
            if (!isfinite(mx)) return false;
            *out_norm = mx;
            return true;
        }
    }
#endif
    double stack_rows[1024];
    double *rsum = (n <= 1024) ? stack_rows : (double *)malloc((size_t)n * sizeof(double));
    if (!rsum) return false;
    for (int i = 0; i < n; ++i) {
        rsum[i] = unit_diag ? 1.0 : 0.0;
    }
    const size_t ldm_sz = (size_t)ldm;
    bool ok = true;
    for (int j = 0; j < n && ok; ++j) {
        const ozaki_complex64_t *col = M + (size_t)j * ldm_sz;
        const int i_start = unit_diag ? (j + 1) : j;
        for (int i = i_start; i < n; ++i) {
            const double re = col[i].re;
            const double im = col[i].im;
            if (!isfinite(re) || !isfinite(im)) {
                ok = false;
                break;
            }
            rsum[i] += hypot(re, im);
        }
    }
    double mx = 0.0;
    if (ok) {
        for (int i = 0; i < n; ++i) {
            if (!isfinite(rsum[i])) {
                ok = false;
                break;
            }
            if (rsum[i] > mx) mx = rsum[i];
        }
    }
    if (rsum != stack_rows) free(rsum);
    if (!ok || !isfinite(mx)) return false;
    *out_norm = mx;
    return true;
}

int ozaki_sme_neon_ztrtri_lower_nonunit(
    int n, const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *W, int ldw) {
    return ztrtri_lower_entry(n, false, L, ldl, W, ldw);
}

int ozaki_sme_neon_ztrtri_lower_guarded(
    int n, int unit_diag,
    const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *W, int ldw,
    double cond_limit,
    double *out_cond_est) {
    if (out_cond_est) *out_cond_est = INFINITY;
    if (n < 0 || !isfinite(cond_limit) || cond_limit < 1.0) return -1;
    if (n == 0) {
        if (out_cond_est) *out_cond_est = 1.0;
        return 0;
    }
    if (!z_matrices_disjoint_colmajor(L, n, n, ldl, W, n, n, ldw)) return -1;

    double norm_L = 0.0;
    if (!z_lower_inf_norm_and_finite(n, unit_diag != 0, L, ldl, &norm_L) || norm_L <= 0.0) {
        return 1;
    }

    const int rc = ztrtri_lower_entry(n, unit_diag != 0, L, ldl, W, ldw);
    if (rc < 0) return rc;
    if (rc > 0) return 1;

    double norm_W = 0.0;
    if (!z_lower_inf_norm_and_finite(n, false, W, ldw, &norm_W) || norm_W <= 0.0) {
        return 1;
    }

    const double cond_est = norm_L * norm_W;
    if (out_cond_est) *out_cond_est = cond_est;
    if (!isfinite(cond_est) || cond_est <= 0.0 || cond_est > cond_limit) {
        return 1;
    }
    return 0;
}

/* ============================================================================
 * Fast 18-Core Contiguous Streaming Native FP64 Complex Residuals
 * ============================================================================ */

static void zresidual_herm_reduce_rows(
    int r0, int r1, int n, int cb, int nt,
    const ozaki_complex64_t *y_parts, size_t part_stride,
    const ozaki_complex64_t *B_orig, size_t ldb,
    ozaki_complex64_t *R, size_t ldr);

/* Accumulate range [j0, j1) of full contiguous columns of A into y_loc [n x cb] (+=, NO memset). */
static void zresidual_gen_col_range_add(
    int j0, int j1, int n, int cb,
    const ozaki_complex64_t *A, size_t lda,
    const ozaki_complex64_t *X, size_t ldx,
    ozaki_complex64_t *y_loc) {
    if (j0 >= j1) return;
    const size_t n_sz = (size_t)n;
    if (cb == 1) {
        zfast_gemv_col_accum_add_4col(n, j0, j1, 1, A, lda, X, ldx, y_loc, n_sz);
        return;
    }

    int j = j0;

    /* Multi-RHS (cb in 2..4): stream each column of A ONCE across all cb RHS columns */
    ozaki_complex64_t *yc_p[4];
    for (int c = 0; c < cb; ++c) {
        yc_p[c] = y_loc + (size_t)c * n_sz;
    }
#if OZAKI_ZSME_HAVE_GCD_NEON
    for (; j + 1 < j1; j += 2) {
        const ozaki_complex64_t *a0 = A + (size_t)j * lda;
        const ozaki_complex64_t *a1 = a0 + lda;
        float64x2_t x0[4], x1[4];
        for (int c = 0; c < cb; ++c) {
            const ozaki_complex64_t *xc = X + (size_t)c * ldx;
            x0[c] = vld1q_f64((const double *)(xc + j));
            x1[c] = vld1q_f64((const double *)(xc + j + 1));
        }
        int i = 0;
        for (; i + 1 < n; i += 2) {
            const float64x2x2_t u0 = vld2q_f64((const double *)(a0 + i));
            const float64x2x2_t v0 = vld2q_f64((const double *)(a1 + i));
            for (int c = 0; c < cb; ++c) {
                float64x2x2_t y0 = vld2q_f64((const double *)(yc_p[c] + i));
                y0.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(y0.val[0], u0.val[0], x0[c], 0), u0.val[1], x0[c], 1);
                y0.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(y0.val[1], u0.val[0], x0[c], 1), u0.val[1], x0[c], 0);
                y0.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(y0.val[0], v0.val[0], x1[c], 0), v0.val[1], x1[c], 1);
                y0.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(y0.val[1], v0.val[0], x1[c], 1), v0.val[1], x1[c], 0);
                vst2q_f64((double *)(yc_p[c] + i), y0);
            }
        }
        for (; i < n; ++i) {
            for (int c = 0; c < cb; ++c) {
                const ozaki_complex64_t *xc = X + (size_t)c * ldx;
                const ozaki_complex64_t x0s = xc[j], x1s = xc[j + 1];
                yc_p[c][i].re += (a0[i].re * x0s.re - a0[i].im * x0s.im) + (a1[i].re * x1s.re - a1[i].im * x1s.im);
                yc_p[c][i].im += (a0[i].re * x0s.im + a0[i].im * x0s.re) + (a1[i].re * x1s.im + a1[i].im * x1s.re);
            }
        }
    }
#endif
    for (; j < j1; ++j) {
        const ozaki_complex64_t *aj = A + (size_t)j * lda;
        for (int c = 0; c < cb; ++c) {
            const ozaki_complex64_t xv = X[(size_t)c * ldx + (size_t)j];
            if (xv.re == 0.0 && xv.im == 0.0) continue;
            int i = 0;
#if OZAKI_ZSME_HAVE_GCD_NEON
            const float64x2_t xvec = vld1q_f64((const double *)&xv);
            for (; i + 1 < n; i += 2) {
                const float64x2x2_t av = vld2q_f64((const double *)(aj + i));
                float64x2x2_t yv = vld2q_f64((const double *)(yc_p[c] + i));
                yv.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(yv.val[0], av.val[0], xvec, 0), av.val[1], xvec, 1);
                yv.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(yv.val[1], av.val[0], xvec, 1), av.val[1], xvec, 0);
                vst2q_f64((double *)(yc_p[c] + i), yv);
            }
#endif
            for (; i < n; ++i) {
                yc_p[c][i].re += (aj[i].re * xv.re - aj[i].im * xv.im);
                yc_p[c][i].im += (aj[i].re * xv.im + aj[i].im * xv.re);
            }
        }
    }
}

static void zresidual_gen_cols_accum(
    int tid, int nthreads, int n, int cb,
    const ozaki_complex64_t *A, size_t lda,
    const ozaki_complex64_t *X, size_t ldx,
    ozaki_complex64_t *y_loc) {
    memset(y_loc, 0, (size_t)n * (size_t)cb * sizeof(ozaki_complex64_t));
    const int j0 = (n * tid) / nthreads;
    const int j1 = (n * (tid + 1)) / nthreads;
    zresidual_gen_col_range_add(j0, j1, n, cb, A, lda, X, ldx, y_loc);
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    int n;
    int cb;
    const ozaki_complex64_t *A;
    size_t lda;
    const ozaki_complex64_t *X;
    size_t ldx;
    const ozaki_complex64_t *B_orig;
    size_t ldb;
    ozaki_complex64_t *R;
    size_t ldr;
    ozaki_complex64_t *y_parts;
    size_t part_stride;
    _Alignas(128) atomic_int col_cursor;
    zsme_team_barrier_t bar;
} zresid_gen_team_ctx_t;

static void zresid_gen_team_worker(int tid, int nthreads, void *opaque) {
    zresid_gen_team_ctx_t *ctx = (zresid_gen_team_ctx_t *)opaque;
    int local_sense = 0;
    ozaki_complex64_t *y_loc = ctx->y_parts + (size_t)tid * ctx->part_stride;
    memset(y_loc, 0, (size_t)ctx->n * (size_t)ctx->cb * sizeof(ozaki_complex64_t));
    for (;;) {
        const int j0 = atomic_fetch_add_explicit(&ctx->col_cursor, 16, memory_order_relaxed);
        if (j0 >= ctx->n) break;
        const int j1 = z_min_int(j0 + 16, ctx->n);
        zresidual_gen_col_range_add(j0, j1, ctx->n, ctx->cb, ctx->A, ctx->lda, ctx->X, ctx->ldx, y_loc);
    }
    zsme_team_barrier_wait_n(&ctx->bar, &local_sense, nthreads);
    const int r0 = (ctx->n * tid) / nthreads;
    const int r1 = (ctx->n * (tid + 1)) / nthreads;
    zresidual_herm_reduce_rows(
        r0, r1, ctx->n, ctx->cb, nthreads,
        ctx->y_parts, ctx->part_stride, ctx->B_orig, ctx->ldb, ctx->R, ctx->ldr);
}
#endif

int ozaki_sme_neon_zresidual_general(
    int n, int nrhs,
    const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *X, int ldx,
    const ozaki_complex64_t *B_orig, int ldb,
    ozaki_complex64_t *R, int ldr) {
    if (n < 0 || nrhs < 0) return -1;
    if (n == 0 || nrhs == 0) return 0;
    size_t span_b;
    if (!z_matrix_span(B_orig, n, nrhs, ldb, &span_b)) return -1;
    if (!z_matrices_disjoint_colmajor(A, n, n, lda, R, n, nrhs, ldr) ||
        !z_matrices_disjoint_colmajor(X, n, nrhs, ldx, R, n, nrhs, ldr)) {
        return -1;
    }
    if (!(R == B_orig && ldr == ldb) &&
        !z_matrices_disjoint_colmajor(B_orig, n, nrhs, ldb, R, n, nrhs, ldr)) {
        return -1;
    }

    if (nrhs <= 4 && n >= 64) {
        const size_t n_sz = (size_t)n;
        const size_t lda_sz = (size_t)lda;
        const size_t ldx_sz = (size_t)ldx;
        const size_t ldb_sz = (size_t)ldb;
        const size_t ldr_sz = (size_t)ldr;
#if OZAKI_ZSME_HAVE_GCD_NEON
        if (n >= 128) {
            const size_t part_stride = (n_sz * (size_t)nrhs + 7u) & ~(size_t)7u;
            int sme = 0, neon = 0;
            ozaki_cpu_sme_neon_get_config(NULL, &sme, &neon);
            const int max_t = ozaki_cpu_limit_threads((sme + neon > 0)
                ? z_min_int(ZSME_ALL_TEAM_MAX, sme + neon)
                : z_min_int(8, (n + 63) / 64));
            const size_t total_elems = (size_t)max_t * part_stride;
            bool borrowed = false;
            ozaki_complex64_t *y_parts = z_acquire_panel_scratch(total_elems, &borrowed);
            if (!y_parts) return -2;

            zresid_gen_team_ctx_t ctx;
            memset(&ctx, 0, sizeof(ctx));
            ctx.n = n;
            ctx.cb = nrhs;
            ctx.A = A;
            ctx.lda = lda_sz;
            ctx.X = X;
            ctx.ldx = ldx_sz;
            ctx.B_orig = B_orig;
            ctx.ldb = ldb_sz;
            ctx.R = R;
            ctx.ldr = ldr_sz;
            ctx.y_parts = y_parts;
            ctx.part_stride = part_stride;
            atomic_init(&ctx.col_cursor, 0);
            zsme_team_barrier_init(&ctx.bar, max_t);

            if (ozaki_sme_run_team(max_t, zresid_gen_team_worker, &ctx) != 0) {
                const int g_nt = z_min_int(max_t, z_min_int(8, (n + 63) / 64));
                ozaki_cpu_dispatch_apply((size_t)g_nt, ^(size_t t) {
                    zresidual_gen_cols_accum(
                        (int)t, g_nt, n, nrhs, A, lda_sz, X, ldx_sz,
                        y_parts + t * part_stride);
                });
                ozaki_cpu_dispatch_apply((size_t)g_nt, ^(size_t t) {
                    const int r0 = (int)(((size_t)n * t) / (size_t)g_nt);
                    const int r1 = (int)(((size_t)n * (t + 1u)) / (size_t)g_nt);
                    zresidual_herm_reduce_rows(
                        r0, r1, n, nrhs, g_nt, y_parts, part_stride, B_orig, ldb_sz, R, ldr_sz);
                });
            }
            z_release_panel_scratch(y_parts, borrowed);
            return 0;
        }
#endif
        ozaki_complex64_t *y_single =
            (ozaki_complex64_t *)malloc(n_sz * (size_t)nrhs * sizeof(ozaki_complex64_t));
        if (!y_single) return -2;
        zresidual_gen_cols_accum(0, 1, n, nrhs, A, lda_sz, X, ldx_sz, y_single);
        zresidual_herm_reduce_rows(
            0, n, n, nrhs, 1, y_single, n_sz * (size_t)nrhs, B_orig, ldb_sz, R, ldr_sz);
        free(y_single);
        return 0;
    }

    if (R != B_orig || ldr != ldb) {
        for (int c = 0; c < nrhs; ++c) {
            memcpy(R + (size_t)c * (size_t)ldr,
                   B_orig + (size_t)c * (size_t)ldb,
                   (size_t)n * sizeof(ozaki_complex64_t));
        }
    }
    return ozaki_sme_neon_zgemm(
        OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        n, nrhs, n,
        (ozaki_complex64_t){-1.0, 0.0}, A, lda, X, ldx,
        (ozaki_complex64_t){1.0, 0.0}, R, ldr);
}

static void zresidual_herm_col_range_add(
    int j0, int j_end, int n, int cb,
    const ozaki_complex64_t *A, size_t lda,
    const ozaki_complex64_t *X, size_t ldx,
    ozaki_complex64_t *y_loc) {
    const size_t n_sz = (size_t)n;
    for (int j = j0; j < j_end; ++j) {
        const ozaki_complex64_t *col_a = A + (size_t)j * lda;
        const double diag_re = col_a[j].re;
        for (int c = 0; c < cb; ++c) {
            const ozaki_complex64_t *xc = X + (size_t)c * ldx;
            ozaki_complex64_t *yc = y_loc + (size_t)c * n_sz;
            const ozaki_complex64_t xj = xc[j];
            yc[j].re += diag_re * xj.re;
            yc[j].im += diag_re * xj.im;
        }
        if (j + 1 >= n) continue;

        if (cb == 1) {
            const ozaki_complex64_t xj = X[j];
            double dot_r = 0.0, dot_i = 0.0;
            int i = j + 1;
#if OZAKI_ZSME_HAVE_GCD_NEON
            const float64x2_t xjv = vld1q_f64((const double *)&xj);
            float64x2_t dra = vdupq_n_f64(0.0), dia = vdupq_n_f64(0.0);
            float64x2_t drb = vdupq_n_f64(0.0), dib = vdupq_n_f64(0.0);
            for (; i + 3 < n; i += 4) {
                const float64x2x2_t ava = vld2q_f64((const double *)(col_a + i));
                const float64x2x2_t avb = vld2q_f64((const double *)(col_a + i + 2));
                const float64x2x2_t xva = vld2q_f64((const double *)(X + i));
                const float64x2x2_t xvb = vld2q_f64((const double *)(X + i + 2));
                float64x2x2_t yva = vld2q_f64((const double *)(y_loc + i));
                float64x2x2_t yvb = vld2q_f64((const double *)(y_loc + i + 2));
                yva.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(yva.val[0], ava.val[0], xjv, 0), ava.val[1], xjv, 1);
                yva.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(yva.val[1], ava.val[0], xjv, 1), ava.val[1], xjv, 0);
                yvb.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(yvb.val[0], avb.val[0], xjv, 0), avb.val[1], xjv, 1);
                yvb.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(yvb.val[1], avb.val[0], xjv, 1), avb.val[1], xjv, 0);
                vst2q_f64((double *)(y_loc + i), yva);
                vst2q_f64((double *)(y_loc + i + 2), yvb);
                dra = vfmaq_f64(vfmaq_f64(dra, ava.val[0], xva.val[0]), ava.val[1], xva.val[1]);
                dia = vfmsq_f64(vfmaq_f64(dia, ava.val[0], xva.val[1]), ava.val[1], xva.val[0]);
                drb = vfmaq_f64(vfmaq_f64(drb, avb.val[0], xvb.val[0]), avb.val[1], xvb.val[1]);
                dib = vfmsq_f64(vfmaq_f64(dib, avb.val[0], xvb.val[1]), avb.val[1], xvb.val[0]);
            }
            float64x2_t dr = vaddq_f64(dra, drb), di = vaddq_f64(dia, dib);
            for (; i + 1 < n; i += 2) {
                const float64x2x2_t av = vld2q_f64((const double *)(col_a + i));
                const float64x2x2_t xv = vld2q_f64((const double *)(X + i));
                float64x2x2_t yv = vld2q_f64((const double *)(y_loc + i));
                yv.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(yv.val[0], av.val[0], xjv, 0), av.val[1], xjv, 1);
                yv.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(yv.val[1], av.val[0], xjv, 1), av.val[1], xjv, 0);
                vst2q_f64((double *)(y_loc + i), yv);
                dr = vfmaq_f64(vfmaq_f64(dr, av.val[0], xv.val[0]), av.val[1], xv.val[1]);
                di = vfmsq_f64(vfmaq_f64(di, av.val[0], xv.val[1]), av.val[1], xv.val[0]);
            }
            dot_r = vaddvq_f64(dr);
            dot_i = vaddvq_f64(di);
#endif
            for (; i < n; ++i) {
                const double ar = col_a[i].re, ai = col_a[i].im;
                y_loc[i].re += (ar * xj.re - ai * xj.im);
                y_loc[i].im += (ar * xj.im + ai * xj.re);
                dot_r += (ar * X[i].re + ai * X[i].im);
                dot_i += (ar * X[i].im - ai * X[i].re);
            }
            y_loc[j].re += dot_r;
            y_loc[j].im += dot_i;
        } else {
            double dot_r[4] = {0.0, 0.0, 0.0, 0.0};
            double dot_i[4] = {0.0, 0.0, 0.0, 0.0};
            const ozaki_complex64_t *xc_p[4];
            ozaki_complex64_t *yc_p[4];
            ozaki_complex64_t xj_v[4];
            for (int c = 0; c < cb; ++c) {
                xc_p[c] = X + (size_t)c * ldx;
                yc_p[c] = y_loc + (size_t)c * n_sz;
                xj_v[c] = xc_p[c][j];
            }
            int i = j + 1;
#if OZAKI_ZSME_HAVE_GCD_NEON
            float64x2_t xjv[4], dr[4], di[4];
            for (int c = 0; c < cb; ++c) {
                xjv[c] = vld1q_f64((const double *)&xj_v[c]);
                dr[c] = vdupq_n_f64(0.0);
                di[c] = vdupq_n_f64(0.0);
            }
            for (; i + 1 < n; i += 2) {
                const float64x2x2_t av = vld2q_f64((const double *)(col_a + i));
                for (int c = 0; c < cb; ++c) {
                    const float64x2x2_t xv = vld2q_f64((const double *)(xc_p[c] + i));
                    float64x2x2_t yv = vld2q_f64((const double *)(yc_p[c] + i));
                    yv.val[0] = vfmsq_laneq_f64(vfmaq_laneq_f64(yv.val[0], av.val[0], xjv[c], 0), av.val[1], xjv[c], 1);
                    yv.val[1] = vfmaq_laneq_f64(vfmaq_laneq_f64(yv.val[1], av.val[0], xjv[c], 1), av.val[1], xjv[c], 0);
                    vst2q_f64((double *)(yc_p[c] + i), yv);
                    dr[c] = vfmaq_f64(vfmaq_f64(dr[c], av.val[0], xv.val[0]), av.val[1], xv.val[1]);
                    di[c] = vfmsq_f64(vfmaq_f64(di[c], av.val[0], xv.val[1]), av.val[1], xv.val[0]);
                }
            }
            for (int c = 0; c < cb; ++c) {
                dot_r[c] = vaddvq_f64(dr[c]);
                dot_i[c] = vaddvq_f64(di[c]);
            }
#endif
            for (; i < n; ++i) {
                const double ar = col_a[i].re, ai = col_a[i].im;
                for (int c = 0; c < cb; ++c) {
                    yc_p[c][i].re += (ar * xj_v[c].re - ai * xj_v[c].im);
                    yc_p[c][i].im += (ar * xj_v[c].im + ai * xj_v[c].re);
                    dot_r[c] += (ar * xc_p[c][i].re + ai * xc_p[c][i].im);
                    dot_i[c] += (ar * xc_p[c][i].im - ai * xc_p[c][i].re);
                }
            }
            for (int c = 0; c < cb; ++c) {
                yc_p[c][j].re += dot_r[c];
                yc_p[c][j].im += dot_i[c];
            }
        }
    }
}

static void zresidual_herm_stripes_accum(
    int tid, int nthreads, int n, int cb,
    const ozaki_complex64_t *A, size_t lda,
    const ozaki_complex64_t *X, size_t ldx,
    ozaki_complex64_t *y_loc) {
    memset(y_loc, 0, (size_t)n * (size_t)cb * sizeof(ozaki_complex64_t));
    for (int j0 = tid * 32; j0 < n; j0 += nthreads * 32) {
        zresidual_herm_col_range_add(j0, z_min_int(n, j0 + 32), n, cb, A, lda, X, ldx, y_loc);
    }
}

static void zresidual_herm_reduce_rows(
    int r0, int r1, int n, int cb, int nt,
    const ozaki_complex64_t *y_parts, size_t part_stride,
    const ozaki_complex64_t *B_orig, size_t ldb,
    ozaki_complex64_t *R, size_t ldr) {
    const size_t n_sz = (size_t)n;
    for (int c = 0; c < cb; ++c) {
        const ozaki_complex64_t *bc = B_orig + (size_t)c * ldb;
        ozaki_complex64_t *rc = R + (size_t)c * ldr;
        const size_t col_off = (size_t)c * n_sz;
        for (int i = r0; i < r1; ++i) {
            double sr = 0.0, si = 0.0;
            for (int t = 0; t < nt; ++t) {
                const ozaki_complex64_t v = y_parts[(size_t)t * part_stride + col_off + (size_t)i];
                sr += v.re;
                si += v.im;
            }
            rc[i].re = bc[i].re - sr;
            rc[i].im = bc[i].im - si;
        }
    }
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    int n;
    int cb;
    const ozaki_complex64_t *A;
    size_t lda;
    const ozaki_complex64_t *X;
    size_t ldx;
    const ozaki_complex64_t *B_orig;
    size_t ldb;
    ozaki_complex64_t *R;
    size_t ldr;
    ozaki_complex64_t *y_parts;
    size_t part_stride;
    _Alignas(128) atomic_int col_cursor;
    zsme_team_barrier_t bar;
} zresid_herm_team_ctx_t;

static void zresid_herm_team_worker(int tid, int nthreads, void *opaque) {
    zresid_herm_team_ctx_t *ctx = (zresid_herm_team_ctx_t *)opaque;
    int local_sense = 0;
    ozaki_complex64_t *y_loc = ctx->y_parts + (size_t)tid * ctx->part_stride;
    memset(y_loc, 0, (size_t)ctx->n * (size_t)ctx->cb * sizeof(ozaki_complex64_t));
    for (;;) {
        const int j0 = atomic_fetch_add_explicit(&ctx->col_cursor, 16, memory_order_relaxed);
        if (j0 >= ctx->n) break;
        const int j1 = z_min_int(j0 + 16, ctx->n);
        zresidual_herm_col_range_add(j0, j1, ctx->n, ctx->cb, ctx->A, ctx->lda, ctx->X, ctx->ldx, y_loc);
    }
    zsme_team_barrier_wait_n(&ctx->bar, &local_sense, nthreads);
    const int r0 = (ctx->n * tid) / nthreads;
    const int r1 = (ctx->n * (tid + 1)) / nthreads;
    zresidual_herm_reduce_rows(
        r0, r1, ctx->n, ctx->cb, nthreads,
        ctx->y_parts, ctx->part_stride, ctx->B_orig, ctx->ldb, ctx->R, ctx->ldr);
}
#endif

int ozaki_sme_neon_zresidual_herm_lower(
    int n, int nrhs,
    const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *X, int ldx,
    const ozaki_complex64_t *B_orig, int ldb,
    ozaki_complex64_t *R, int ldr) {
    if (n < 0 || nrhs < 0) return -1;
    if (n == 0 || nrhs == 0) return 0;
    size_t span_b;
    if (!z_matrix_span(B_orig, n, nrhs, ldb, &span_b)) return -1;
    if (!z_matrices_disjoint_colmajor(A, n, n, lda, R, n, nrhs, ldr) ||
        !z_matrices_disjoint_colmajor(X, n, nrhs, ldx, R, n, nrhs, ldr)) {
        return -1;
    }
    if (!(R == B_orig && ldr == ldb) &&
        !z_matrices_disjoint_colmajor(B_orig, n, nrhs, ldb, R, n, nrhs, ldr)) {
        return -1;
    }

    const size_t n_sz = (size_t)n;
    const size_t lda_sz = (size_t)lda;
    const size_t ldx_sz = (size_t)ldx;
    const size_t ldb_sz = (size_t)ldb;
    const size_t ldr_sz = (size_t)ldr;

    for (int c0 = 0; c0 < nrhs; c0 += 4) {
        const int cb = z_min_int(4, nrhs - c0);
        const ozaki_complex64_t *Xc = X + (size_t)c0 * ldx_sz;
        const ozaki_complex64_t *Bc = B_orig + (size_t)c0 * ldb_sz;
        ozaki_complex64_t *Rc = R + (size_t)c0 * ldr_sz;

#if OZAKI_ZSME_HAVE_GCD_NEON
        if (n >= 128) {
            const size_t part_stride = (n_sz * (size_t)cb + 7u) & ~(size_t)7u;
            int sme = 0, neon = 0;
            ozaki_cpu_sme_neon_get_config(NULL, &sme, &neon);
            const int max_t = ozaki_cpu_limit_threads((sme + neon > 0)
                ? z_min_int(ZSME_ALL_TEAM_MAX, sme + neon)
                : z_min_int(8, (n + 63) / 64));
            const size_t total_elems = (size_t)max_t * part_stride;
            bool borrowed = false;
            ozaki_complex64_t *y_parts = z_acquire_panel_scratch(total_elems, &borrowed);
            if (!y_parts) return -2;

            zresid_herm_team_ctx_t ctx;
            memset(&ctx, 0, sizeof(ctx));
            ctx.n = n;
            ctx.cb = cb;
            ctx.A = A;
            ctx.lda = lda_sz;
            ctx.X = Xc;
            ctx.ldx = ldx_sz;
            ctx.B_orig = Bc;
            ctx.ldb = ldb_sz;
            ctx.R = Rc;
            ctx.ldr = ldr_sz;
            ctx.y_parts = y_parts;
            ctx.part_stride = part_stride;
            atomic_init(&ctx.col_cursor, 0);
            zsme_team_barrier_init(&ctx.bar, max_t);

            if (ozaki_sme_run_team(max_t, zresid_herm_team_worker, &ctx) != 0) {
                /* Deadlock-free 2-pass GCD fallback on non-SME Apple Silicon (e.g. M2) */
                const int g_nt = z_min_int(max_t, z_min_int(8, (n + 63) / 64));
                ozaki_cpu_dispatch_apply((size_t)g_nt, ^(size_t t) {
                    zresidual_herm_stripes_accum(
                        (int)t, g_nt, n, cb, A, lda_sz, Xc, ldx_sz,
                        y_parts + t * part_stride);
                });
                ozaki_cpu_dispatch_apply((size_t)g_nt, ^(size_t t) {
                    const int r0 = (int)(((size_t)n * t) / (size_t)g_nt);
                    const int r1 = (int)(((size_t)n * (t + 1u)) / (size_t)g_nt);
                    zresidual_herm_reduce_rows(
                        r0, r1, n, cb, g_nt, y_parts, part_stride, Bc, ldb_sz, Rc, ldr_sz);
                });
            }
            z_release_panel_scratch(y_parts, borrowed);
            continue;
        }
#endif
        ozaki_complex64_t *y_single =
            (ozaki_complex64_t *)malloc(n_sz * (size_t)cb * sizeof(ozaki_complex64_t));
        if (!y_single) return -2;
        zresidual_herm_stripes_accum(0, 1, n, cb, A, lda_sz, Xc, ldx_sz, y_single);
        zresidual_herm_reduce_rows(0, n, n, cb, 1, y_single, n_sz * (size_t)cb, Bc, ldb_sz, Rc, ldr_sz);
        free(y_single);
    }
    return 0;
}

int ozaki_sme_neon_ztrsm_left_lower_unit(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!z_matrices_disjoint_colmajor(L, m, m, ldl, B, m, n, ldb)) return -1;
    if (m >= 512 && n <= 8) {
        return zfast_trsm_left(ZFAST_TRSM_LOWER_UNIT, m, n, L, ldl, B, ldb);
    }
    return ztrsm_left_lower_unit_rec(m, n, L, ldl, B, ldb);
}

int ozaki_sme_neon_ztrsm_left_upper(
    int m, int n, const ozaki_complex64_t *U, int ldu, ozaki_complex64_t *B, int ldb) {
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!z_matrices_disjoint_colmajor(U, m, m, ldu, B, m, n, ldb)) return -1;
    if (m >= 512 && n <= 8) {
        return zfast_trsm_left(ZFAST_TRSM_UPPER, m, n, U, ldu, B, ldb);
    }
    return ztrsm_left_upper_rec(m, n, U, ldu, B, ldb);
}

int ozaki_sme_neon_ztrsm_left_lower_notrans(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!z_matrices_disjoint_colmajor(L, m, m, ldl, B, m, n, ldb)) return -1;
    if (m >= 512 && n <= 8) {
        return zfast_trsm_left(ZFAST_TRSM_LOWER_NONUNIT, m, n, L, ldl, B, ldb);
    }
    return ztrsm_left_lower_notrans_rec(m, n, L, ldl, B, ldb);
}

int ozaki_sme_neon_ztrsm_left_lower_conjtrans(
    int m, int n, const ozaki_complex64_t *L, int ldl, ozaki_complex64_t *B, int ldb) {
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!z_matrices_disjoint_colmajor(L, m, m, ldl, B, m, n, ldb)) return -1;
    if (m >= 512 && n <= 8) {
        return zfast_trsm_left(ZFAST_TRSM_LOWER_CONJTRANS, m, n, L, ldl, B, ldb);
    }
    return ztrsm_left_lower_conjtrans_rec(m, n, L, ldl, B, ldb);
}

/* ============================================================================
 * Round 5: Power-of-2 Scaled Guarded Planar FP32 Complex Panel Kernels
 *   - Wave 1: Self-contained 18-core 12x8 NEON FP32 SGEMM (`zsolver_fp32_sgemm`)
 *             with atomic work-stealing on M5 Pro & deadlock-free GCD on M2.
 *             (Wave 2 drop-in hook for `ozaki_cpu_sme_neon_sgemm`.)
 *   - Guarded planar FP32 complex LU panel (`ozaki_sme_neon_zgetrf_panel_fp32_guarded`)
 *   - Guarded planar FP32 complex Cholesky (`ozaki_sme_neon_zpotrf_lower_fp32_guarded`),
 *     ZHERK (`ozaki_sme_neon_zherk_lower_fp32_guarded`), and right-TRSM
 *     (`ozaki_sme_neon_ztrsm_right_lower_conjtrans_fp32_guarded`).
 * ============================================================================ */

enum {
    ZFP32_SGEMM_MR           = 12,
    ZFP32_SGEMM_NR           = 8,
    ZFP32_SGEMM_KC           = 256,
    ZFP32_SGEMM_NC           = 512,
    ZFP32_GETRF_PANEL_BLOCK  = 64,
    ZFP32_LEFT_TRSM_BLOCK    = 64,
    ZFP32_RIGHT_TRSM_BLOCK   = 64,
    ZFP32_POTRF_LEAF         = 64,
    ZFP32_HERK_LEAF          = 64,
    ZFP32_MAX_EXP_ABS        = 900,   /* covers 10^+-270 with 2^80 growth headroom in FP64 */
    ZFP32_MAX_CHOL_HALF_EXP  = 450,   /* 2 * 450 = 900 */
    ZFP32_MAX_RANGE_BITS     = 96
};

#define ZFP32_PIV_MIN 1e-24f
#define ZFP32_PIV_MAX 1e24f
#define ZFP32_OUT_MAX 1e24f

/* Fork-safe reusable FP32 scratch pools (separate panel, sgemm, & 3M pools so panel
 * recursion holds planar buffers while 3M Karatsuba & sgemm borrow scratch with zero contention). */
#if OZAKI_ZSME_HAVE_GCD_NEON
static pthread_mutex_t g_zfp32_panel_mutex = PTHREAD_MUTEX_INITIALIZER;
static float *g_zfp32_panel_buf = NULL;
static size_t g_zfp32_panel_cap = 0;
static bool g_zfp32_panel_atexit = false;

static pthread_mutex_t g_zfp32_sgemm_mutex = PTHREAD_MUTEX_INITIALIZER;
static float *g_zfp32_sgemm_buf = NULL;
static size_t g_zfp32_sgemm_cap = 0;
static bool g_zfp32_sgemm_atexit = false;

static pthread_mutex_t g_zfp32_3m_mutex = PTHREAD_MUTEX_INITIALIZER;
static float *g_zfp32_3m_buf = NULL;
static size_t g_zfp32_3m_cap = 0;
static bool g_zfp32_3m_atexit = false;

static void z_cleanup_fp32_panel_scratch(void) {
    if (getpid() != g_zscratch_pid) return;
    pthread_mutex_lock(&g_zfp32_panel_mutex);
    free(g_zfp32_panel_buf);
    g_zfp32_panel_buf = NULL;
    g_zfp32_panel_cap = 0;
    pthread_mutex_unlock(&g_zfp32_panel_mutex);
}

static void z_cleanup_fp32_sgemm_scratch(void) {
    if (getpid() != g_zscratch_pid) return;
    pthread_mutex_lock(&g_zfp32_sgemm_mutex);
    free(g_zfp32_sgemm_buf);
    g_zfp32_sgemm_buf = NULL;
    g_zfp32_sgemm_cap = 0;
    pthread_mutex_unlock(&g_zfp32_sgemm_mutex);
}

static void z_cleanup_fp32_3m_scratch(void) {
    if (getpid() != g_zscratch_pid) return;
    pthread_mutex_lock(&g_zfp32_3m_mutex);
    free(g_zfp32_3m_buf);
    g_zfp32_3m_buf = NULL;
    g_zfp32_3m_cap = 0;
    pthread_mutex_unlock(&g_zfp32_3m_mutex);
}

static float *z_acquire_fp32_panel_scratch(size_t floats, bool *borrowed) {
    *borrowed = false;
    if (floats == 0 || floats > SIZE_MAX / sizeof(float)) return NULL;
    if (getpid() == g_zscratch_pid &&
        pthread_mutex_trylock(&g_zfp32_panel_mutex) == 0) {
        if (!g_zfp32_panel_atexit) {
            g_zfp32_panel_atexit = (atexit(z_cleanup_fp32_panel_scratch) == 0);
        }
        if (g_zfp32_panel_atexit) {
            if (floats > g_zfp32_panel_cap) {
                void *grown = NULL;
                if (posix_memalign(&grown, 64, floats * sizeof(float)) == 0 && grown) {
                    free(g_zfp32_panel_buf);
                    g_zfp32_panel_buf = (float *)grown;
                    g_zfp32_panel_cap = floats;
                }
            }
            if (g_zfp32_panel_buf && floats <= g_zfp32_panel_cap) {
                *borrowed = true;
                return g_zfp32_panel_buf;
            }
        }
        pthread_mutex_unlock(&g_zfp32_panel_mutex);
    }
    void *raw = NULL;
    if (posix_memalign(&raw, 64, floats * sizeof(float)) != 0) return NULL;
    return (float *)raw;
}

static void z_release_fp32_panel_scratch(float *buf, bool borrowed) {
    if (borrowed) {
        pthread_mutex_unlock(&g_zfp32_panel_mutex);
    } else {
        free(buf);
    }
}

static float *z_acquire_fp32_sgemm_scratch(size_t floats, bool *borrowed) {
    *borrowed = false;
    if (floats == 0 || floats > SIZE_MAX / sizeof(float)) return NULL;
    if (getpid() == g_zscratch_pid &&
        pthread_mutex_trylock(&g_zfp32_sgemm_mutex) == 0) {
        if (!g_zfp32_sgemm_atexit) {
            g_zfp32_sgemm_atexit = (atexit(z_cleanup_fp32_sgemm_scratch) == 0);
        }
        if (g_zfp32_sgemm_atexit) {
            if (floats > g_zfp32_sgemm_cap) {
                void *grown = NULL;
                if (posix_memalign(&grown, 64, floats * sizeof(float)) == 0 && grown) {
                    free(g_zfp32_sgemm_buf);
                    g_zfp32_sgemm_buf = (float *)grown;
                    g_zfp32_sgemm_cap = floats;
                }
            }
            if (g_zfp32_sgemm_buf && floats <= g_zfp32_sgemm_cap) {
                *borrowed = true;
                return g_zfp32_sgemm_buf;
            }
        }
        pthread_mutex_unlock(&g_zfp32_sgemm_mutex);
    }
    void *raw = NULL;
    if (posix_memalign(&raw, 64, floats * sizeof(float)) != 0) return NULL;
    return (float *)raw;
}

static void z_release_fp32_sgemm_scratch(float *buf, bool borrowed) {
    if (borrowed) {
        pthread_mutex_unlock(&g_zfp32_sgemm_mutex);
    } else {
        free(buf);
    }
}

static float *z_acquire_fp32_3m_scratch(size_t floats, bool *borrowed) {
    *borrowed = false;
    if (floats == 0 || floats > SIZE_MAX / sizeof(float)) return NULL;
    if (getpid() == g_zscratch_pid &&
        pthread_mutex_trylock(&g_zfp32_3m_mutex) == 0) {
        if (!g_zfp32_3m_atexit) {
            g_zfp32_3m_atexit = (atexit(z_cleanup_fp32_3m_scratch) == 0);
        }
        if (g_zfp32_3m_atexit) {
            if (floats > g_zfp32_3m_cap) {
                void *grown = NULL;
                if (posix_memalign(&grown, 64, floats * sizeof(float)) == 0 && grown) {
                    free(g_zfp32_3m_buf);
                    g_zfp32_3m_buf = (float *)grown;
                    g_zfp32_3m_cap = floats;
                }
            }
            if (g_zfp32_3m_buf && floats <= g_zfp32_3m_cap) {
                *borrowed = true;
                return g_zfp32_3m_buf;
            }
        }
        pthread_mutex_unlock(&g_zfp32_3m_mutex);
    }
    void *raw = NULL;
    if (posix_memalign(&raw, 64, floats * sizeof(float)) != 0) return NULL;
    return (float *)raw;
}

static void z_release_fp32_3m_scratch(float *buf, bool borrowed) {
    if (borrowed) {
        pthread_mutex_unlock(&g_zfp32_3m_mutex);
    } else {
        free(buf);
    }
}
#else
static float *z_acquire_fp32_panel_scratch(size_t floats, bool *borrowed) {
    *borrowed = false;
    if (floats == 0 || floats > SIZE_MAX / sizeof(float)) return NULL;
    return (float *)malloc(floats * sizeof(float));
}
static void z_release_fp32_panel_scratch(float *buf, bool borrowed) {
    (void)borrowed;
    free(buf);
}
static float *z_acquire_fp32_sgemm_scratch(size_t floats, bool *borrowed) {
    *borrowed = false;
    if (floats == 0 || floats > SIZE_MAX / sizeof(float)) return NULL;
    return (float *)malloc(floats * sizeof(float));
}
static void z_release_fp32_sgemm_scratch(float *buf, bool borrowed) {
    (void)borrowed;
    free(buf);
}
static float *z_acquire_fp32_3m_scratch(size_t floats, bool *borrowed) {
    *borrowed = false;
    if (floats == 0 || floats > SIZE_MAX / sizeof(float)) return NULL;
    return (float *)malloc(floats * sizeof(float));
}
static void z_release_fp32_3m_scratch(float *buf, bool borrowed) {
    (void)borrowed;
    free(buf);
}
#endif

static inline size_t zfp32_conflict_free_ld(int m) {
    size_t pld = ((size_t)m + 15u) & ~(size_t)15u;
    if (pld == 0u) pld = 16u;
    if ((pld & 255u) == 0u) pld += 16u;
    return pld;
}

/* ============================================================================
 * Wave 1: High-Throughput 18-Core 12x8 NEON FP32 SGEMM (`zsolver_fp32_sgemm`)
 *   - 24 accumulators (3 x 8 float32x4_t) + 3 A + 2 B = 29 <= 32 NEON regs!
 *   - Dynamic atomic work-stealing across heterogeneous 6 Super + 12 P cores.
 *   - Deadlock-free 2-stage dispatch_apply fallback on non-SME Macs (M2).
 *   - Wave 2: switches directly to `ozaki_cpu_sme_neon_sgemm` (~4.5 TF!).
 * ============================================================================ */

#if OZAKI_ZSME_HAVE_GCD_NEON
static void sgemm_pack_a_12(
    int mr_act, int kc, int trans_a,
    const float *A, size_t lda, int i0, int k0, float *pa) {
    if (trans_a == OZAKI_CPU_NO_TRANS) {
        if (mr_act == 12) {
            for (int p = 0; p < kc; ++p) {
                const float *src = A + (size_t)(k0 + p) * lda + (size_t)i0;
                float *dst = pa + (size_t)p * 12u;
                vst1q_f32(dst + 0, vld1q_f32(src + 0));
                vst1q_f32(dst + 4, vld1q_f32(src + 4));
                vst1q_f32(dst + 8, vld1q_f32(src + 8));
            }
        } else {
            for (int p = 0; p < kc; ++p) {
                const float *src = A + (size_t)(k0 + p) * lda + (size_t)i0;
                float *dst = pa + (size_t)p * 12u;
                int r = 0;
                for (; r < mr_act; ++r) dst[r] = src[r];
                for (; r < 12; ++r) dst[r] = 0.0f;
            }
        }
    } else {
        /* A is transposed (physical K x M ColMajor): logical (i0+r, k0+p) = A[(i0+r)*lda + k0+p] */
        if (mr_act == 12) {
            int p = 0;
            for (; p + 3 < kc; p += 4) {
                for (int blk = 0; blk < 12; blk += 4) {
                    const float32x4_t r0 = vld1q_f32(A + (size_t)(i0 + blk + 0) * lda + (size_t)(k0 + p));
                    const float32x4_t r1 = vld1q_f32(A + (size_t)(i0 + blk + 1) * lda + (size_t)(k0 + p));
                    const float32x4_t r2 = vld1q_f32(A + (size_t)(i0 + blk + 2) * lda + (size_t)(k0 + p));
                    const float32x4_t r3 = vld1q_f32(A + (size_t)(i0 + blk + 3) * lda + (size_t)(k0 + p));
                    const float32x4_t t0 = vtrn1q_f32(r0, r1);
                    const float32x4_t t1 = vtrn2q_f32(r0, r1);
                    const float32x4_t t2 = vtrn1q_f32(r2, r3);
                    const float32x4_t t3 = vtrn2q_f32(r2, r3);
                    const float32x4_t c0 = vreinterpretq_f32_u64(vtrn1q_u64(vreinterpretq_u64_f32(t0), vreinterpretq_u64_f32(t2)));
                    const float32x4_t c1 = vreinterpretq_f32_u64(vtrn1q_u64(vreinterpretq_u64_f32(t1), vreinterpretq_u64_f32(t3)));
                    const float32x4_t c2 = vreinterpretq_f32_u64(vtrn2q_u64(vreinterpretq_u64_f32(t0), vreinterpretq_u64_f32(t2)));
                    const float32x4_t c3 = vreinterpretq_f32_u64(vtrn2q_u64(vreinterpretq_u64_f32(t1), vreinterpretq_u64_f32(t3)));
                    vst1q_f32(pa + (size_t)(p + 0) * 12u + (size_t)blk, c0);
                    vst1q_f32(pa + (size_t)(p + 1) * 12u + (size_t)blk, c1);
                    vst1q_f32(pa + (size_t)(p + 2) * 12u + (size_t)blk, c2);
                    vst1q_f32(pa + (size_t)(p + 3) * 12u + (size_t)blk, c3);
                }
            }
            for (; p < kc; ++p) {
                float *dst = pa + (size_t)p * 12u;
                for (int r = 0; r < 12; ++r) {
                    dst[r] = A[(size_t)(i0 + r) * lda + (size_t)(k0 + p)];
                }
            }
        } else {
            for (int p = 0; p < kc; ++p) {
                float *dst = pa + (size_t)p * 12u;
                int r = 0;
                for (; r < mr_act; ++r) {
                    dst[r] = A[(size_t)(i0 + r) * lda + (size_t)(k0 + p)];
                }
                for (; r < 12; ++r) dst[r] = 0.0f;
            }
        }
    }
}

static void sgemm_pack_b_8(
    int nr_act, int kc, int trans_b, float b_scale,
    const float *B, size_t ldb, int k0, int j0, float *pb) {
    const bool neg = (b_scale == -1.0f);
    const bool unit = (b_scale == 1.0f);
    if (trans_b != OZAKI_CPU_NO_TRANS) {
        /* B is transposed (physical N x K ColMajor): logical (k0+p, j0+c) = B[(k0+p)*ldb + j0+c] */
        if (nr_act == 8) {
            if (unit) {
                for (int p = 0; p < kc; ++p) {
                    const float *src = B + (size_t)(k0 + p) * ldb + (size_t)j0;
                    float *dst = pb + (size_t)p * 8u;
                    vst1q_f32(dst + 0, vld1q_f32(src + 0));
                    vst1q_f32(dst + 4, vld1q_f32(src + 4));
                }
            } else if (neg) {
                for (int p = 0; p < kc; ++p) {
                    const float *src = B + (size_t)(k0 + p) * ldb + (size_t)j0;
                    float *dst = pb + (size_t)p * 8u;
                    vst1q_f32(dst + 0, vnegq_f32(vld1q_f32(src + 0)));
                    vst1q_f32(dst + 4, vnegq_f32(vld1q_f32(src + 4)));
                }
            } else {
                const float32x4_t vs = vdupq_n_f32(b_scale);
                for (int p = 0; p < kc; ++p) {
                    const float *src = B + (size_t)(k0 + p) * ldb + (size_t)j0;
                    float *dst = pb + (size_t)p * 8u;
                    vst1q_f32(dst + 0, vmulq_f32(vld1q_f32(src + 0), vs));
                    vst1q_f32(dst + 4, vmulq_f32(vld1q_f32(src + 4), vs));
                }
            }
        } else {
            for (int p = 0; p < kc; ++p) {
                const float *src = B + (size_t)(k0 + p) * ldb + (size_t)j0;
                float *dst = pb + (size_t)p * 8u;
                int c = 0;
                for (; c < nr_act; ++c) dst[c] = unit ? src[c] : (neg ? -src[c] : (src[c] * b_scale));
                for (; c < 8; ++c) dst[c] = 0.0f;
            }
        }
    } else {
        /* B is NO_TRANS (physical K x N ColMajor): logical (k0+p, j0+c) = B[(j0+c)*ldb + k0+p] */
        if (nr_act == 8) {
            const float32x4_t vs = vdupq_n_f32(b_scale);
            int p = 0;
            for (; p + 3 < kc; p += 4) {
                for (int blk = 0; blk < 8; blk += 4) {
                    float32x4_t r0 = vld1q_f32(B + (size_t)(j0 + blk + 0) * ldb + (size_t)(k0 + p));
                    float32x4_t r1 = vld1q_f32(B + (size_t)(j0 + blk + 1) * ldb + (size_t)(k0 + p));
                    float32x4_t r2 = vld1q_f32(B + (size_t)(j0 + blk + 2) * ldb + (size_t)(k0 + p));
                    float32x4_t r3 = vld1q_f32(B + (size_t)(j0 + blk + 3) * ldb + (size_t)(k0 + p));
                    if (neg) {
                        r0 = vnegq_f32(r0); r1 = vnegq_f32(r1);
                        r2 = vnegq_f32(r2); r3 = vnegq_f32(r3);
                    } else if (!unit) {
                        r0 = vmulq_f32(r0, vs); r1 = vmulq_f32(r1, vs);
                        r2 = vmulq_f32(r2, vs); r3 = vmulq_f32(r3, vs);
                    }
                    const float32x4_t t0 = vtrn1q_f32(r0, r1);
                    const float32x4_t t1 = vtrn2q_f32(r0, r1);
                    const float32x4_t t2 = vtrn1q_f32(r2, r3);
                    const float32x4_t t3 = vtrn2q_f32(r2, r3);
                    const float32x4_t c0 = vreinterpretq_f32_u64(vtrn1q_u64(vreinterpretq_u64_f32(t0), vreinterpretq_u64_f32(t2)));
                    const float32x4_t c1 = vreinterpretq_f32_u64(vtrn1q_u64(vreinterpretq_u64_f32(t1), vreinterpretq_u64_f32(t3)));
                    const float32x4_t c2 = vreinterpretq_f32_u64(vtrn2q_u64(vreinterpretq_u64_f32(t0), vreinterpretq_u64_f32(t2)));
                    const float32x4_t c3 = vreinterpretq_f32_u64(vtrn2q_u64(vreinterpretq_u64_f32(t1), vreinterpretq_u64_f32(t3)));
                    vst1q_f32(pb + (size_t)(p + 0) * 8u + (size_t)blk, c0);
                    vst1q_f32(pb + (size_t)(p + 1) * 8u + (size_t)blk, c1);
                    vst1q_f32(pb + (size_t)(p + 2) * 8u + (size_t)blk, c2);
                    vst1q_f32(pb + (size_t)(p + 3) * 8u + (size_t)blk, c3);
                }
            }
            for (; p < kc; ++p) {
                float *dst = pb + (size_t)p * 8u;
                for (int c = 0; c < 8; ++c) {
                    const float v = B[(size_t)(j0 + c) * ldb + (size_t)(k0 + p)];
                    dst[c] = unit ? v : (neg ? -v : (v * b_scale));
                }
            }
        } else {
            for (int p = 0; p < kc; ++p) {
                float *dst = pb + (size_t)p * 8u;
                int c = 0;
                for (; c < nr_act; ++c) {
                    const float v = B[(size_t)(j0 + c) * ldb + (size_t)(k0 + p)];
                    dst[c] = unit ? v : (neg ? -v : (v * b_scale));
                }
                for (; c < 8; ++c) dst[c] = 0.0f;
            }
        }
    }
}

#define ZFP32_FMA_STEP(pa_ptr, pb_ptr) do { \
    const float32x4_t a0 = vld1q_f32((pa_ptr) + 0); \
    const float32x4_t a1 = vld1q_f32((pa_ptr) + 4); \
    const float32x4_t a2 = vld1q_f32((pa_ptr) + 8); \
    const float32x4_t b0 = vld1q_f32((pb_ptr) + 0); \
    const float32x4_t b1 = vld1q_f32((pb_ptr) + 4); \
    c00 = vfmaq_laneq_f32(c00, a0, b0, 0); \
    c10 = vfmaq_laneq_f32(c10, a1, b0, 0); \
    c20 = vfmaq_laneq_f32(c20, a2, b0, 0); \
    c01 = vfmaq_laneq_f32(c01, a0, b0, 1); \
    c11 = vfmaq_laneq_f32(c11, a1, b0, 1); \
    c21 = vfmaq_laneq_f32(c21, a2, b0, 1); \
    c02 = vfmaq_laneq_f32(c02, a0, b0, 2); \
    c12 = vfmaq_laneq_f32(c12, a1, b0, 2); \
    c22 = vfmaq_laneq_f32(c22, a2, b0, 2); \
    c03 = vfmaq_laneq_f32(c03, a0, b0, 3); \
    c13 = vfmaq_laneq_f32(c13, a1, b0, 3); \
    c23 = vfmaq_laneq_f32(c23, a2, b0, 3); \
    c04 = vfmaq_laneq_f32(c04, a0, b1, 0); \
    c14 = vfmaq_laneq_f32(c14, a1, b1, 0); \
    c24 = vfmaq_laneq_f32(c24, a2, b1, 0); \
    c05 = vfmaq_laneq_f32(c05, a0, b1, 1); \
    c15 = vfmaq_laneq_f32(c15, a1, b1, 1); \
    c25 = vfmaq_laneq_f32(c25, a2, b1, 1); \
    c06 = vfmaq_laneq_f32(c06, a0, b1, 2); \
    c16 = vfmaq_laneq_f32(c16, a1, b1, 2); \
    c26 = vfmaq_laneq_f32(c26, a2, b1, 2); \
    c07 = vfmaq_laneq_f32(c07, a0, b1, 3); \
    c17 = vfmaq_laneq_f32(c17, a1, b1, 3); \
    c27 = vfmaq_laneq_f32(c27, a2, b1, 3); \
} while (0)

static void sgemm_micro_12x8_neon(
    int mr_act, int nr_act, int kc,
    const float *pa, const float *pb,
    bool alpha_folded, float alpha, float beta,
    float *C, size_t ldc) {
    const bool full_tile = (mr_act == 12 && nr_act == 8);
    const bool preload_c = (full_tile && alpha_folded && beta == 1.0f);

    float32x4_t c00, c10, c20, c01, c11, c21, c02, c12, c22, c03, c13, c23;
    float32x4_t c04, c14, c24, c05, c15, c25, c06, c16, c26, c07, c17, c27;

    if (preload_c) {
        c00 = vld1q_f32(C + 0u * ldc + 0); c10 = vld1q_f32(C + 0u * ldc + 4); c20 = vld1q_f32(C + 0u * ldc + 8);
        c01 = vld1q_f32(C + 1u * ldc + 0); c11 = vld1q_f32(C + 1u * ldc + 4); c21 = vld1q_f32(C + 1u * ldc + 8);
        c02 = vld1q_f32(C + 2u * ldc + 0); c12 = vld1q_f32(C + 2u * ldc + 4); c22 = vld1q_f32(C + 2u * ldc + 8);
        c03 = vld1q_f32(C + 3u * ldc + 0); c13 = vld1q_f32(C + 3u * ldc + 4); c23 = vld1q_f32(C + 3u * ldc + 8);
        c04 = vld1q_f32(C + 4u * ldc + 0); c14 = vld1q_f32(C + 4u * ldc + 4); c24 = vld1q_f32(C + 4u * ldc + 8);
        c05 = vld1q_f32(C + 5u * ldc + 0); c15 = vld1q_f32(C + 5u * ldc + 4); c25 = vld1q_f32(C + 5u * ldc + 8);
        c06 = vld1q_f32(C + 6u * ldc + 0); c16 = vld1q_f32(C + 6u * ldc + 4); c26 = vld1q_f32(C + 6u * ldc + 8);
        c07 = vld1q_f32(C + 7u * ldc + 0); c17 = vld1q_f32(C + 7u * ldc + 4); c27 = vld1q_f32(C + 7u * ldc + 8);
    } else {
        const float32x4_t z = vdupq_n_f32(0.0f);
        c00 = z; c10 = z; c20 = z; c01 = z; c11 = z; c21 = z;
        c02 = z; c12 = z; c22 = z; c03 = z; c13 = z; c23 = z;
        c04 = z; c14 = z; c24 = z; c05 = z; c15 = z; c25 = z;
        c06 = z; c16 = z; c26 = z; c07 = z; c17 = z; c27 = z;
    }

    int p = 0;
    for (; p + 1 < kc; p += 2) {
        ZFP32_FMA_STEP(pa, pb);
        pa += 12; pb += 8;
        ZFP32_FMA_STEP(pa, pb);
        pa += 12; pb += 8;
    }
    if (p < kc) {
        ZFP32_FMA_STEP(pa, pb);
    }

    if (full_tile) {
        if (preload_c || (alpha_folded && beta == 0.0f)) {
            vst1q_f32(C + 0u * ldc + 0, c00); vst1q_f32(C + 0u * ldc + 4, c10); vst1q_f32(C + 0u * ldc + 8, c20);
            vst1q_f32(C + 1u * ldc + 0, c01); vst1q_f32(C + 1u * ldc + 4, c11); vst1q_f32(C + 1u * ldc + 8, c21);
            vst1q_f32(C + 2u * ldc + 0, c02); vst1q_f32(C + 2u * ldc + 4, c12); vst1q_f32(C + 2u * ldc + 8, c22);
            vst1q_f32(C + 3u * ldc + 0, c03); vst1q_f32(C + 3u * ldc + 4, c13); vst1q_f32(C + 3u * ldc + 8, c23);
            vst1q_f32(C + 4u * ldc + 0, c04); vst1q_f32(C + 4u * ldc + 4, c14); vst1q_f32(C + 4u * ldc + 8, c24);
            vst1q_f32(C + 5u * ldc + 0, c05); vst1q_f32(C + 5u * ldc + 4, c15); vst1q_f32(C + 5u * ldc + 8, c25);
            vst1q_f32(C + 6u * ldc + 0, c06); vst1q_f32(C + 6u * ldc + 4, c16); vst1q_f32(C + 6u * ldc + 8, c26);
            vst1q_f32(C + 7u * ldc + 0, c07); vst1q_f32(C + 7u * ldc + 4, c17); vst1q_f32(C + 7u * ldc + 8, c27);
            return;
        }
        const float32x4_t acc_cols[8][3] = {
            {c00, c10, c20}, {c01, c11, c21}, {c02, c12, c22}, {c03, c13, c23},
            {c04, c14, c24}, {c05, c15, c25}, {c06, c16, c26}, {c07, c17, c27}
        };
        const float32x4_t va = vdupq_n_f32(alpha);
        const float32x4_t vb = vdupq_n_f32(beta);
        for (int j = 0; j < 8; ++j) {
            float *cj = C + (size_t)j * ldc;
            for (int r = 0; r < 3; ++r) {
                float32x4_t v = alpha_folded ? acc_cols[j][r] : vmulq_f32(acc_cols[j][r], va);
                if (beta != 0.0f) {
                    const float32x4_t old = vld1q_f32(cj + r * 4);
                    v = (beta == 1.0f) ? vaddq_f32(old, v) : vfmaq_f32(v, old, vb);
                }
                vst1q_f32(cj + r * 4, v);
            }
        }
        return;
    }

    float tmp[8][12];
    vst1q_f32(&tmp[0][0], c00); vst1q_f32(&tmp[0][4], c10); vst1q_f32(&tmp[0][8], c20);
    vst1q_f32(&tmp[1][0], c01); vst1q_f32(&tmp[1][4], c11); vst1q_f32(&tmp[1][8], c21);
    vst1q_f32(&tmp[2][0], c02); vst1q_f32(&tmp[2][4], c12); vst1q_f32(&tmp[2][8], c22);
    vst1q_f32(&tmp[3][0], c03); vst1q_f32(&tmp[3][4], c13); vst1q_f32(&tmp[3][8], c23);
    vst1q_f32(&tmp[4][0], c04); vst1q_f32(&tmp[4][4], c14); vst1q_f32(&tmp[4][8], c24);
    vst1q_f32(&tmp[5][0], c05); vst1q_f32(&tmp[5][4], c15); vst1q_f32(&tmp[5][8], c25);
    vst1q_f32(&tmp[6][0], c06); vst1q_f32(&tmp[6][4], c16); vst1q_f32(&tmp[6][8], c26);
    vst1q_f32(&tmp[7][0], c07); vst1q_f32(&tmp[7][4], c17); vst1q_f32(&tmp[7][8], c27);

    for (int j = 0; j < nr_act; ++j) {
        float *cj = C + (size_t)j * ldc;
        if (beta == 0.0f) {
            if (alpha_folded) {
                for (int i = 0; i < mr_act; ++i) cj[i] = tmp[j][i];
            } else {
                for (int i = 0; i < mr_act; ++i) cj[i] = alpha * tmp[j][i];
            }
        } else if (beta == 1.0f) {
            if (alpha_folded) {
                for (int i = 0; i < mr_act; ++i) cj[i] += tmp[j][i];
            } else {
                for (int i = 0; i < mr_act; ++i) cj[i] += alpha * tmp[j][i];
            }
        } else {
            if (alpha_folded) {
                for (int i = 0; i < mr_act; ++i) cj[i] = beta * cj[i] + tmp[j][i];
            } else {
                for (int i = 0; i < mr_act; ++i) cj[i] = beta * cj[i] + alpha * tmp[j][i];
            }
        }
    }
}

#undef ZFP32_FMA_STEP

typedef struct {
    int trans_a, trans_b;
    int M, N, K;
    bool alpha_folded;
    float alpha, beta, b_scale;
    const float *A, *B;
    float *C;
    size_t lda, ldb, ldc;
    float *b_pack;
    _Alignas(128) atomic_int next_task;
    zsme_team_barrier_t bar;
} zfp32_sgemm_team_ctx_t;

static void zfp32_sgemm_compute_task(
    const zfp32_sgemm_team_ctx_t *ctx,
    int j0, int nc_blk, int k0, int kc,
    int mc_tiles, int nc_tiles, int nb_chunk_tiles, int nb_chunks, int mb_step,
    int task, float *pa_buf) {
    const int nb_c = task % nb_chunks;
    const int mb_c = task / nb_chunks;
    const int mt0 = mb_c * mb_step;
    const int mt1 = z_min_int(mc_tiles, mt0 + mb_step);
    const int nt0 = nb_c * nb_chunk_tiles;
    const int nt1 = z_min_int(nc_tiles, nt0 + nb_chunk_tiles);
    const float beta_eff = (k0 == 0) ? ctx->beta : 1.0f;

    for (int mt = mt0; mt < mt1; ++mt) {
        const int i0 = mt * ZFP32_SGEMM_MR;
        const int mr_act = z_min_int(ZFP32_SGEMM_MR, ctx->M - i0);
        sgemm_pack_a_12(mr_act, kc, ctx->trans_a, ctx->A, ctx->lda, i0, k0, pa_buf);
        for (int nt = nt0; nt < nt1; ++nt) {
            const int jj = nt * ZFP32_SGEMM_NR;
            const int nr_act = z_min_int(ZFP32_SGEMM_NR, nc_blk - jj);
            const float *pb = ctx->b_pack + (size_t)nt * 8u * (size_t)kc;
            float *c_ptr = ctx->C + (size_t)(j0 + jj) * ctx->ldc + (size_t)i0;
            sgemm_micro_12x8_neon(
                mr_act, nr_act, kc, pa_buf, pb,
                ctx->alpha_folded, ctx->alpha, beta_eff, c_ptr, ctx->ldc);
        }
    }
}

static void zfp32_sgemm_team_worker(int tid, int nthreads, void *opaque) {
    zfp32_sgemm_team_ctx_t *ctx = (zfp32_sgemm_team_ctx_t *)opaque;
    _Alignas(64) float pa_buf[ZFP32_SGEMM_MR * ZFP32_SGEMM_KC];
    int local_sense = 0;
    const int mc_tiles = (ctx->M + ZFP32_SGEMM_MR - 1) / ZFP32_SGEMM_MR;

    for (int j0 = 0; j0 < ctx->N; j0 += ZFP32_SGEMM_NC) {
        const int nc_blk = z_min_int(ZFP32_SGEMM_NC, ctx->N - j0);
        const int nc_tiles = (nc_blk + ZFP32_SGEMM_NR - 1) / ZFP32_SGEMM_NR;

        int nb_chunk_tiles = 16;
        if (nb_chunk_tiles > nc_tiles) nb_chunk_tiles = nc_tiles;
        while (nb_chunk_tiles > 4 &&
               mc_tiles * ((nc_tiles + nb_chunk_tiles - 1) / nb_chunk_tiles) < 36) {
            nb_chunk_tiles /= 2;
        }
        while (nb_chunk_tiles > 1 &&
               mc_tiles * ((nc_tiles + nb_chunk_tiles - 1) / nb_chunk_tiles) < 18) {
            nb_chunk_tiles /= 2;
        }
        const int nb_chunks = (nc_tiles + nb_chunk_tiles - 1) / nb_chunk_tiles;
        const int raw_tasks = mc_tiles * nb_chunks;
        const int mb_step = (raw_tasks >= 512) ? 4 : ((raw_tasks >= 128) ? 2 : 1);
        const int mb_chunks = (mc_tiles + mb_step - 1) / mb_step;
        const int total_tasks = mb_chunks * nb_chunks;

        for (int k0 = 0; k0 < ctx->K; k0 += ZFP32_SGEMM_KC) {
            const int kc = z_min_int(ZFP32_SGEMM_KC, ctx->K - k0);
            for (int nt = tid; nt < nc_tiles; nt += nthreads) {
                const int jj = nt * ZFP32_SGEMM_NR;
                const int nr_act = z_min_int(ZFP32_SGEMM_NR, nc_blk - jj);
                sgemm_pack_b_8(
                    nr_act, kc, ctx->trans_b, ctx->b_scale,
                    ctx->B, ctx->ldb, k0, j0 + jj,
                    ctx->b_pack + (size_t)nt * 8u * (size_t)kc);
            }
            if (tid == 0) {
                atomic_store_explicit(&ctx->next_task, 0, memory_order_relaxed);
            }
            zsme_team_barrier_wait_n(&ctx->bar, &local_sense, nthreads);

            for (;;) {
                const int task = atomic_fetch_add_explicit(&ctx->next_task, 1, memory_order_relaxed);
                if (task >= total_tasks) break;
                zfp32_sgemm_compute_task(
                    ctx, j0, nc_blk, k0, kc,
                    mc_tiles, nc_tiles, nb_chunk_tiles, nb_chunks, mb_step,
                    task, pa_buf);
            }

            if (k0 + ZFP32_SGEMM_KC < ctx->K || j0 + ZFP32_SGEMM_NC < ctx->N) {
                zsme_team_barrier_wait_n(&ctx->bar, &local_sense, nthreads);
            }
        }
    }
}
#endif

static int zsolver_fp32_sgemm(
    int trans_a, int trans_b,
    int M, int N, int K,
    float alpha, const float *A, int lda,
    const float *B, int ldb,
    float beta, float *C, int ldc) {
    if (M < 0 || N < 0 || K < 0) return -1;
    if (M == 0 || N == 0) return 0;

    if (K == 0 || alpha == 0.0f) {
        const size_t ldc_sz = (size_t)ldc;
        if (beta == 0.0f) {
            for (int j = 0; j < N; ++j) {
                memset(C + (size_t)j * ldc_sz, 0, (size_t)M * sizeof(float));
            }
        } else if (beta != 1.0f) {
            for (int j = 0; j < N; ++j) {
                float *cj = C + (size_t)j * ldc_sz;
                for (int i = 0; i < M; ++i) cj[i] *= beta;
            }
        }
        return 0;
    }

#if OZAKI_ZSME_HAVE_GCD_NEON
    /* Wave 2: dispatch to shared FP32 SME+NEON SGEMM engine (ozaki_cpu_sme_neon_sgemm).
     * - On Apple10/M5 Pro (SME available): dispatch all shapes directly (4-tile 32x32 SME FMOPA
     *   + 5x16/4x16/8x8 NEON .S on the 18-core CLUSTER_TIMING pool, plus allocation-free inline
     *   SME fast-path for tiny recursive sub-blocks and SGEMM_ROW_OUTER for tall-skinny panels).
     * - On non-SME Apple Silicon (e.g. M2): dispatch non-tiny shapes (M,N,K >= 16 and
     *   2*M*N*K >= 262144) to exercise the shared hand-tuned .S NEON fallback while keeping tiny
     *   recursive leaves stack-allocated.
     * - Diagnostic knob OZAKI_ZSOLVER_FP32_SGEMM_SME=0 forces Wave 1 NEON fallback for A/B. */
    {
        const char *sme_env = getenv("OZAKI_ZSOLVER_FP32_SGEMM_SME");
        const bool use_sme_sgemm = !(sme_env && (strcmp(sme_env, "0") == 0 ||
                                                 strcmp(sme_env, "off") == 0 ||
                                                 strcmp(sme_env, "false") == 0));
        if (use_sme_sgemm) {
            const uint64_t flops = 2ULL * (uint64_t)M * (uint64_t)N * (uint64_t)K;
            if (ozaki_cpu_sme_neon_available() ||
                (M >= 16 && N >= 16 && K >= 16 && flops >= 262144ULL)) {
                if (ozaki_cpu_sme_neon_sgemm(
                        OZAKI_CPU_COL_MAJOR, trans_a, trans_b,
                        M, N, K, alpha, A, lda, B, ldb, beta, C, ldc) == 0) {
                    return 0;
                }
            }
        }
    }

    const bool alpha_folded = (alpha == 1.0f || alpha == -1.0f);
    const float b_scale = (alpha == -1.0f) ? -1.0f : 1.0f;
    const size_t max_nc_tiles = (size_t)((z_min_int(ZFP32_SGEMM_NC, N) + ZFP32_SGEMM_NR - 1) / ZFP32_SGEMM_NR);
    const size_t max_kc = (size_t)z_min_int(ZFP32_SGEMM_KC, K);
    const size_t b_pack_floats = max_nc_tiles * 8u * max_kc;

    _Alignas(64) float stack_b[8192];
    float *b_pack = NULL;
    bool borrowed = false;
    bool heap_b = false;
    if (b_pack_floats <= 8192u) {
        b_pack = stack_b;
    } else {
        b_pack = z_acquire_fp32_sgemm_scratch(b_pack_floats, &borrowed);
        if (!b_pack) return -2;
        heap_b = true;
    }

    zfp32_sgemm_team_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.trans_a = trans_a;
    ctx.trans_b = trans_b;
    ctx.M = M;
    ctx.N = N;
    ctx.K = K;
    ctx.alpha_folded = alpha_folded;
    ctx.alpha = alpha;
    ctx.beta = beta;
    ctx.b_scale = b_scale;
    ctx.A = A;
    ctx.B = B;
    ctx.C = C;
    ctx.lda = (size_t)lda;
    ctx.ldb = (size_t)ldb;
    ctx.ldc = (size_t)ldc;
    ctx.b_pack = b_pack;
    atomic_init(&ctx.next_task, 0);

    const uint64_t flops = 2ULL * (uint64_t)M * (uint64_t)N * (uint64_t)K;
    if (flops >= 262144ULL && (M >= 24 || N >= 16)) {
        zsme_team_barrier_init(&ctx.bar, ZSME_ALL_TEAM_MAX);
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, zfp32_sgemm_team_worker, &ctx) == 0) {
            if (heap_b) z_release_fp32_sgemm_scratch(b_pack, borrowed);
            return 0;
        }
        /* Deadlock-free 2-stage GCD fallback on non-SME Apple Silicon (M2) */
        const int mc_tiles = (M + ZFP32_SGEMM_MR - 1) / ZFP32_SGEMM_MR;
        const zfp32_sgemm_team_ctx_t *ctx_p = &ctx;
        for (int j0 = 0; j0 < N; j0 += ZFP32_SGEMM_NC) {
            const int nc_blk = z_min_int(ZFP32_SGEMM_NC, N - j0);
            const int nc_tiles = (nc_blk + ZFP32_SGEMM_NR - 1) / ZFP32_SGEMM_NR;
            int nb_chunk_tiles = 16;
            if (nb_chunk_tiles > nc_tiles) nb_chunk_tiles = nc_tiles;
            while (nb_chunk_tiles > 2 &&
                   mc_tiles * ((nc_tiles + nb_chunk_tiles - 1) / nb_chunk_tiles) < 16) {
                nb_chunk_tiles /= 2;
            }
            const int nb_chunks = (nc_tiles + nb_chunk_tiles - 1) / nb_chunk_tiles;
            const int raw_tasks = mc_tiles * nb_chunks;
            const int mb_step = (raw_tasks >= 256) ? 4 : ((raw_tasks >= 64) ? 2 : 1);
            const int mb_chunks = (mc_tiles + mb_step - 1) / mb_step;
            const int total_tasks = mb_chunks * nb_chunks;
            for (int k0 = 0; k0 < K; k0 += ZFP32_SGEMM_KC) {
                const int kc = z_min_int(ZFP32_SGEMM_KC, K - k0);
                ozaki_cpu_dispatch_apply((size_t)nc_tiles, ^(size_t nt) {
                    const int jj = (int)nt * ZFP32_SGEMM_NR;
                    const int nr_act = z_min_int(ZFP32_SGEMM_NR, nc_blk - jj);
                    sgemm_pack_b_8(
                        nr_act, kc, trans_b, b_scale,
                        B, ctx_p->ldb, k0, j0 + jj,
                        b_pack + nt * 8u * (size_t)kc);
                });
                ozaki_cpu_dispatch_apply((size_t)total_tasks, ^(size_t task) {
                    _Alignas(64) float pa_local[ZFP32_SGEMM_MR * ZFP32_SGEMM_KC];
                    zfp32_sgemm_compute_task(
                        ctx_p, j0, nc_blk, k0, kc,
                        mc_tiles, nc_tiles, nb_chunk_tiles, nb_chunks, mb_step,
                        (int)task, pa_local);
                });
            }
        }
        if (heap_b) z_release_fp32_sgemm_scratch(b_pack, borrowed);
        return 0;
    }

    zfp32_sgemm_team_worker(0, 1, &ctx);
    if (heap_b) z_release_fp32_sgemm_scratch(b_pack, borrowed);
    return 0;
#else
    const bool a_nt = (trans_a == OZAKI_CPU_NO_TRANS);
    const bool b_nt = (trans_b == OZAKI_CPU_NO_TRANS);
    const size_t lda_sz = (size_t)lda, ldb_sz = (size_t)ldb, ldc_sz = (size_t)ldc;
    for (int j = 0; j < N; ++j) {
        float *cj = C + (size_t)j * ldc_sz;
        for (int i = 0; i < M; ++i) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float av = a_nt ? A[(size_t)k * lda_sz + (size_t)i] : A[(size_t)i * lda_sz + (size_t)k];
                const float bv = b_nt ? B[(size_t)j * ldb_sz + (size_t)k] : B[(size_t)k * ldb_sz + (size_t)j];
                sum += av * bv;
            }
            cj[i] = (beta == 0.0f) ? (alpha * sum) : (beta * cj[i] + alpha * sum);
        }
    }
    return 0;
#endif
}

/* Test-only direct entry point for Wave 1 FP32 SGEMM validation & benchmarking. */
#ifdef OZAKI_ENABLE_TEST_HOOKS
int ozaki_sme_neon_zsolver_fp32_sgemm_for_test(
    int trans_a, int trans_b, int M, int N, int K,
    float alpha, const float *A, int lda,
    const float *B, int ldb,
    float beta, float *C, int ldc) {
    if ((trans_a != OZAKI_CPU_NO_TRANS && trans_a != OZAKI_CPU_TRANS) ||
        (trans_b != OZAKI_CPU_NO_TRANS && trans_b != OZAKI_CPU_TRANS) ||
        M < 0 || N < 0 || K < 0) {
        return -1;
    }
    if (M == 0 || N == 0) return 0;
    if (!C || ldc < M) return -1;
    if (K > 0 && alpha != 0.0f) {
        const int min_lda = (trans_a == OZAKI_CPU_NO_TRANS) ? M : K;
        const int min_ldb = (trans_b == OZAKI_CPU_NO_TRANS) ? K : N;
        if (!A || !B || lda < min_lda || ldb < min_ldb) return -1;
    }
    return zsolver_fp32_sgemm(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
}
#endif

/* ============================================================================
 * M-Tiled Guarded 3M Karatsuba Planar FP32 SME Update
 *   Computes (Cr, Ci) -= op(A) * op(B) in 3 SME SGEMMs instead of 4 (-25% FLOPs!)
 *   for BOTH (NO_TRANS, NO_TRANS, conj_b=false) [LU panel & left-TRSM] AND
 *   (NO_TRANS, TRANS, conj_b=true) [Cholesky right-TRSM & potrf].
 *   Automatically guards against |Re|/|Im| imbalance (>2^10) or non-finite inputs
 *   and cleanly falls back to exact 4M; strip-mines M so scratch stays <= 10 MB
 *   (SLC-hot on Apple Silicon even for 16K tall panels!).
 * ============================================================================ */

static void zfp32_3m_build_comb_cols(
    int c0, int c1, int rows, size_t ld, size_t ldp,
    const float *Xr, const float *Xi, bool sub_im, float *Xp,
    float *out_mr, float *out_mi, int *out_bad) {
    float mr = 0.0f, mi = 0.0f;
    int bad = 0;
    for (int c = c0; c < c1; ++c) {
        const float *sr = Xr + (size_t)c * ld;
        const float *si = Xi + (size_t)c * ld;
        float *dp = Xp + (size_t)c * ldp;
        int r = 0;
#if OZAKI_ZSME_HAVE_GCD_NEON
        float32x4_t vmr = vdupq_n_f32(0.0f), vmi = vdupq_n_f32(0.0f);
        const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
        uint32x4_t vbad = vdupq_n_u32(0u);
        if (!sub_im) {
            for (; r + 3 < rows; r += 4) {
                const float32x4_t vr = vld1q_f32(sr + r);
                const float32x4_t vi = vld1q_f32(si + r);
                vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vr), exp_m), exp_m));
                vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vi), exp_m), exp_m));
                vmr = vmaxnmq_f32(vmr, vabsq_f32(vr));
                vmi = vmaxnmq_f32(vmi, vabsq_f32(vi));
                vst1q_f32(dp + r, vaddq_f32(vr, vi));
            }
        } else {
            for (; r + 3 < rows; r += 4) {
                const float32x4_t vr = vld1q_f32(sr + r);
                const float32x4_t vi = vld1q_f32(si + r);
                vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vr), exp_m), exp_m));
                vbad = vorrq_u32(vbad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vi), exp_m), exp_m));
                vmr = vmaxnmq_f32(vmr, vabsq_f32(vr));
                vmi = vmaxnmq_f32(vmi, vabsq_f32(vi));
                vst1q_f32(dp + r, vsubq_f32(vr, vi));
            }
        }
        if (vmaxvq_u32(vbad) != 0u) bad = 1;
        mr = fmaxf(mr, vmaxnmvq_f32(vmr));
        mi = fmaxf(mi, vmaxnmvq_f32(vmi));
#endif
        for (; r < rows; ++r) {
            const float vr = sr[r], vi = si[r];
            if (!isfinite(vr) || !isfinite(vi)) bad = 1;
            const float ar = fabsf(vr), ai = fabsf(vi);
            if (ar > mr) mr = ar;
            if (ai > mi) mi = ai;
            dp[r] = sub_im ? (vr - vi) : (vr + vi);
        }
    }
    *out_mr = mr;
    *out_mi = mi;
    *out_bad = bad;
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    int rows, cols;
    size_t ld, ldp;
    const float *Xr, *Xi;
    bool sub_im;
    float *Xp;
    float t_mr[ZSME_ALL_TEAM_MAX];
    float t_mi[ZSME_ALL_TEAM_MAX];
    int t_bad[ZSME_ALL_TEAM_MAX];
} zfp32_3m_build_ctx_t;

static void zfp32_3m_build_worker(int tid, int nthreads, void *opaque) {
    zfp32_3m_build_ctx_t *ctx = (zfp32_3m_build_ctx_t *)opaque;
    const int c0 = (ctx->cols * tid) / nthreads;
    const int c1 = (ctx->cols * (tid + 1)) / nthreads;
    if (c0 < c1) {
        zfp32_3m_build_comb_cols(
            c0, c1, ctx->rows, ctx->ld, ctx->ldp, ctx->Xr, ctx->Xi, ctx->sub_im, ctx->Xp,
            &ctx->t_mr[tid], &ctx->t_mi[tid], &ctx->t_bad[tid]);
    } else {
        ctx->t_mr[tid] = 0.0f;
        ctx->t_mi[tid] = 0.0f;
        ctx->t_bad[tid] = 0;
    }
}
#endif

static bool zfp32_3m_build_and_check(
    int rows, int cols, size_t ld, const float *Xr, const float *Xi,
    bool sub_im, float *Xp, size_t ldp) {
    float mr = 0.0f, mi = 0.0f;
    int bad = 0;
#if OZAKI_ZSME_HAVE_GCD_NEON
    if ((uint64_t)rows * (uint64_t)cols >= 16384ULL && cols >= 8) {
        zfp32_3m_build_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.rows = rows; ctx.cols = cols; ctx.ld = ld; ctx.ldp = ldp;
        ctx.Xr = Xr; ctx.Xi = Xi; ctx.sub_im = sub_im; ctx.Xp = Xp;
        int nt = ZSME_ALL_TEAM_MAX;
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, zfp32_3m_build_worker, &ctx) != 0) {
            nt = z_min_int(8, (cols + 7) / 8);
            zfp32_3m_build_ctx_t *ctx_p = &ctx;
            ozaki_cpu_dispatch_apply((size_t)nt, ^(size_t t) {
                zfp32_3m_build_worker((int)t, nt, ctx_p);
            });
        }
        for (int t = 0; t < nt; ++t) {
            if (ctx.t_bad[t]) return false;
            if (ctx.t_mr[t] > mr) mr = ctx.t_mr[t];
            if (ctx.t_mi[t] > mi) mi = ctx.t_mi[t];
        }
    } else
#endif
    {
        zfp32_3m_build_comb_cols(0, cols, rows, ld, ldp, Xr, Xi, sub_im, Xp, &mr, &mi, &bad);
        if (bad) return false;
    }
    if (!(mr > 0.0f) || !(mi > 0.0f) || !isfinite(mr) || !isfinite(mi)) return false;
    int er = 0, ei = 0;
    (void)frexpf(mr, &er);
    (void)frexpf(mi, &ei);
    const int diff = (er >= ei) ? (er - ei) : (ei - er);
    return diff <= 10;
}

static void zfp32_3m_accum_c_cols(
    int c0, int c1, int M, size_t ldc, size_t ldt,
    float sre, float sim, const float *T, float *Cr, float *Ci) {
    for (int c = c0; c < c1; ++c) {
        const float *tc = T + (size_t)c * ldt;
        float *cr = Cr + (size_t)c * ldc;
        float *ci = Ci + (size_t)c * ldc;
        int r = 0;
#if OZAKI_ZSME_HAVE_GCD_NEON
        const float32x4_t vsr = vdupq_n_f32(sre);
        const float32x4_t vsi = vdupq_n_f32(sim);
        for (; r + 7 < M; r += 8) {
            const float32x4_t t0 = vld1q_f32(tc + r);
            const float32x4_t t1 = vld1q_f32(tc + r + 4);
            vst1q_f32(cr + r,     vfmaq_f32(vld1q_f32(cr + r),     t0, vsr));
            vst1q_f32(cr + r + 4, vfmaq_f32(vld1q_f32(cr + r + 4), t1, vsr));
            vst1q_f32(ci + r,     vfmaq_f32(vld1q_f32(ci + r),     t0, vsi));
            vst1q_f32(ci + r + 4, vfmaq_f32(vld1q_f32(ci + r + 4), t1, vsi));
        }
        for (; r + 3 < M; r += 4) {
            const float32x4_t tv = vld1q_f32(tc + r);
            vst1q_f32(cr + r, vfmaq_f32(vld1q_f32(cr + r), tv, vsr));
            vst1q_f32(ci + r, vfmaq_f32(vld1q_f32(ci + r), tv, vsi));
        }
#endif
        for (; r < M; ++r) {
            const float tv = tc[r];
            cr[r] += sre * tv;
            ci[r] += sim * tv;
        }
    }
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    int M, N;
    size_t ldc, ldt;
    float sre, sim;
    const float *T;
    float *Cr, *Ci;
} zfp32_3m_accum_ctx_t;

static void zfp32_3m_accum_worker(int tid, int nthreads, void *opaque) {
    const zfp32_3m_accum_ctx_t *ctx = (const zfp32_3m_accum_ctx_t *)opaque;
    const int c0 = (ctx->N * tid) / nthreads;
    const int c1 = (ctx->N * (tid + 1)) / nthreads;
    if (c0 < c1) {
        zfp32_3m_accum_c_cols(
            c0, c1, ctx->M, ctx->ldc, ctx->ldt, ctx->sre, ctx->sim, ctx->T, ctx->Cr, ctx->Ci);
    }
}
#endif

static void zfp32_3m_accum_c(
    int M, int N, size_t ldc, size_t ldt,
    float sre, float sim, const float *T, float *Cr, float *Ci) {
#if OZAKI_ZSME_HAVE_GCD_NEON
    if ((uint64_t)M * (uint64_t)N >= 16384ULL && N >= 8) {
        zfp32_3m_accum_ctx_t ctx = {M, N, ldc, ldt, sre, sim, T, Cr, Ci};
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, zfp32_3m_accum_worker, &ctx) == 0) return;
        const int nt = z_min_int(8, (N + 7) / 8);
        zfp32_3m_accum_ctx_t *ctx_p = &ctx;
        ozaki_cpu_dispatch_apply((size_t)nt, ^(size_t t) {
            zfp32_3m_accum_worker((int)t, nt, ctx_p);
        });
        return;
    }
#endif
    zfp32_3m_accum_c_cols(0, N, M, ldc, ldt, sre, sim, T, Cr, Ci);
}

static bool zfp32_3m_env_enabled(void) {
    /* Opt-in via OZAKI_ZFP32_3M=1: on M5 Pro unified memory, 4M SME SGEMM directly onto (Cr,Ci)
     * beats 3M planar add/sub traffic by ~130-170ms during concurrent GPU trailing. */
    const char *env = getenv("OZAKI_ZFP32_3M");
    if (!env || env[0] == '\0') return false;
    return (strcmp(env, "1") == 0 || strcasecmp(env, "on") == 0 || strcasecmp(env, "true") == 0);
}

static int cgemm_sub_planar_fp32_4m(
    int trans_a, int trans_b, bool conj_b,
    int M, int N, int K,
    const float *Ar, const float *Ai, int lda,
    const float *Br, const float *Bi, int ldb,
    float *Cr, float *Ci, int ldc) {
    const float s_ii = conj_b ? -1.0f : 1.0f;
    const float s_ri = conj_b ? 1.0f : -1.0f;
    if (zsolver_fp32_sgemm(trans_a, trans_b, M, N, K, -1.0f, Ar, lda, Br, ldb, 1.0f, Cr, ldc) != 0) return -1;
    if (zsolver_fp32_sgemm(trans_a, trans_b, M, N, K, s_ii,  Ai, lda, Bi, ldb, 1.0f, Cr, ldc) != 0) return -1;
    if (zsolver_fp32_sgemm(trans_a, trans_b, M, N, K, s_ri,  Ar, lda, Bi, ldb, 1.0f, Ci, ldc) != 0) return -1;
    if (zsolver_fp32_sgemm(trans_a, trans_b, M, N, K, -1.0f, Ai, lda, Br, ldb, 1.0f, Ci, ldc) != 0) return -1;
    return 0;
}

/* Planar FP32 complex update: (Cr, Ci) -= op(A) * op(B).
 * Uses M-tiled guarded 3M Karatsuba (-25% SME SGEMM FLOPs) for balanced large blocks,
 * with clean exact 4M fallback for imbalanced/small/unsupported blocks. */
static int cgemm_sub_planar_fp32(
    int trans_a, int trans_b, bool conj_b,
    int M, int N, int K,
    const float *Ar, const float *Ai, int lda,
    const float *Br, const float *Bi, int ldb,
    float *Cr, float *Ci, int ldc) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;

    const bool shape_ok =
        (trans_a == OZAKI_CPU_NO_TRANS) &&
        ((trans_b == OZAKI_CPU_NO_TRANS && !conj_b) || (trans_b == OZAKI_CPU_TRANS && conj_b)) &&
        (M >= 128 && N >= 128 && K >= 128) &&
        ((uint64_t)M * (uint64_t)N * (uint64_t)K >= 2097152ULL);

    if (shape_ok && zfp32_3m_env_enabled()) {
        const int b_rows = (trans_b == OZAKI_CPU_NO_TRANS) ? K : N;
        const int b_cols = (trans_b == OZAKI_CPU_NO_TRANS) ? N : K;
        const size_t ldp_b = zfp32_conflict_free_ld(b_rows);
        const size_t sz_b = ldp_b * (size_t)b_cols;
        if (sz_b <= 1024u * 1024u) {
            /* Strip-mine M so Ap + T stays <= 6 MB (total <= 10 MB, 100% SLC-friendly!). */
            const size_t per_row = (size_t)K + (size_t)N;
            int mb = (int)((1536u * 1024u) / (per_row > 0u ? per_row : 1u));
            mb = (mb / 64) * 64;
            if (mb < 128) mb = 128;
            if (mb > M) mb = M;
            const size_t ldp_a = zfp32_conflict_free_ld(mb);
            const size_t sz_a = ldp_a * (size_t)K;
            const size_t sz_t = ldp_a * (size_t)N;
            if (sz_a + sz_t <= 2u * 1024u * 1024u) {
                bool borrowed = false;
                float *scratch = z_acquire_fp32_3m_scratch(sz_b + sz_a + sz_t, &borrowed);
                if (scratch) {
                    float *Bp = scratch;
                    float *Ap = Bp + sz_b;
                    float *T  = Ap + sz_a;
                    if (zfp32_3m_build_and_check(
                            b_rows, b_cols, (size_t)ldb, Br, Bi, conj_b, Bp, ldp_b)) {
                        const float s2 = conj_b ? -1.0f : 1.0f;
                        int rc = 0;
                        for (int m0 = 0; m0 < M && rc == 0; m0 += mb) {
                            const int mc = z_min_int(mb, M - m0);
                            const float *ar_m = Ar + (size_t)m0;
                            const float *ai_m = Ai + (size_t)m0;
                            float *cr_m = Cr + (size_t)m0;
                            float *ci_m = Ci + (size_t)m0;
                            if (!zfp32_3m_build_and_check(
                                    mc, K, (size_t)lda, ar_m, ai_m, false, Ap, ldp_a)) {
                                rc = cgemm_sub_planar_fp32_4m(
                                    trans_a, trans_b, conj_b, mc, N, K,
                                    ar_m, ai_m, lda, Br, Bi, ldb, cr_m, ci_m, ldc);
                                continue;
                            }
                            /* P1 = Ar * op(Br) -> Cr -= P1, Ci += P1 */
                            if (zsolver_fp32_sgemm(
                                    OZAKI_CPU_NO_TRANS, trans_b, mc, N, K,
                                    1.0f, ar_m, lda, Br, ldb, 0.0f, T, (int)ldp_a) != 0) {
                                rc = -1;
                                break;
                            }
                            zfp32_3m_accum_c(mc, N, (size_t)ldc, ldp_a, -1.0f, 1.0f, T, cr_m, ci_m);

                            /* P2 = Ai * op(Bi) -> Cr += s2*P2, Ci += s2*P2 (s2=+1 unconj, -1 conj_b) */
                            if (zsolver_fp32_sgemm(
                                    OZAKI_CPU_NO_TRANS, trans_b, mc, N, K,
                                    1.0f, ai_m, lda, Bi, ldb, 0.0f, T, (int)ldp_a) != 0) {
                                rc = -1;
                                break;
                            }
                            zfp32_3m_accum_c(mc, N, (size_t)ldc, ldp_a, s2, s2, T, cr_m, ci_m);

                            /* P3 = (Ar+Ai) * op(Br +- Bi) -> Ci -= P3 directly! */
                            if (zsolver_fp32_sgemm(
                                    OZAKI_CPU_NO_TRANS, trans_b, mc, N, K,
                                    -1.0f, Ap, (int)ldp_a, Bp, (int)ldp_b, 1.0f, ci_m, ldc) != 0) {
                                rc = -1;
                                break;
                            }
                        }
                        z_release_fp32_3m_scratch(scratch, borrowed);
                        return rc;
                    }
                    z_release_fp32_3m_scratch(scratch, borrowed);
                }
            }
        }
    }

    return cgemm_sub_planar_fp32_4m(
        trans_a, trans_b, conj_b, M, N, K, Ar, Ai, lda, Br, Bi, ldb, Cr, Ci, ldc);
}

/* ============================================================================
 * 18-Core Parallel FP64 Scan, Power-of-2 Scaled Pack, Pre-Write Check & Unpack
 * ============================================================================ */

/* O(1) 64-sample exponent estimate to fuse exact FP64 scan + scaled FP32 pack into 1 pass.
 * Returns false immediately if any sampled entry is non-finite. */
static bool zfp32_sample_rect_exp(
    int m, int n, const ozaki_complex64_t *A, size_t lda,
    int exp_abs_lim, int *out_exp_est, bool *out_have_est) {
    double mx = 0.0;
    const int r_step = (m > 8) ? ((m - 1) / 7) : 1;
    const int c_step = (n > 8) ? ((n - 1) / 7) : 1;
    for (int ci = 0; ci < 8; ++ci) {
        const int c = (ci == 7) ? (n - 1) : (ci * c_step);
        if (c >= n) break;
        const ozaki_complex64_t *col = A + (size_t)c * lda;
        for (int ri = 0; ri < 8; ++ri) {
            const int r = (ri == 7) ? (m - 1) : (ri * r_step);
            if (r >= m) break;
            const double re = col[r].re, im = col[r].im;
            if (!isfinite(re) || !isfinite(im)) return false;
            const double cmag = fmax(fabs(re), fabs(im));
            if (cmag > mx) mx = cmag;
        }
    }
    if (mx > 0.0 && isfinite(mx)) {
        int e = 0;
        (void)frexp(mx, &e);
        if (e > exp_abs_lim) e = exp_abs_lim;
        if (e < -exp_abs_lim) e = -exp_abs_lim;
        *out_exp_est = e;
        *out_have_est = true;
    } else {
        *out_exp_est = 0;
        *out_have_est = false;
    }
    return true;
}

/* Fused 1-pass exact FP64 finiteness/range scan + power-of-2 scaled planar FP32 pack. */
static void zfp32_scan_and_pack_rect_cols(
    int c0, int c1, int m, const ozaki_complex64_t *A, size_t lda,
    double scale_down, float *Pr, float *Pi, size_t pld,
    double *out_max, double *out_min_nz, unsigned char *out_fin) {
    double mx = 0.0;
    double mn = 1.7976931348623157e+308;
    bool fin = true;
#if OZAKI_ZSME_HAVE_GCD_NEON
    const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    const float64x2_t vzero = vdupq_n_f64(0.0);
    const float64x2_t vbig  = vdupq_n_f64(1.7976931348623157e+308);
    const float64x2_t vsc   = vdupq_n_f64(scale_down);
    float64x2_t vmax = vdupq_n_f64(0.0);
    float64x2_t vmin = vbig;
    uint64x2_t bad = vdupq_n_u64(0ULL);
    for (int c = c0; c < c1; ++c) {
        const ozaki_complex64_t *col = A + (size_t)c * lda;
        float *dr = Pr + (size_t)c * pld;
        float *di = Pi + (size_t)c * pld;
        int i = 0;
        for (; i + 3 < m; i += 4) {
            const float64x2x2_t z0 = vld2q_f64((const double *)(col + i));
            const float64x2x2_t z1 = vld2q_f64((const double *)(col + i + 2));
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z0.val[0]), exp_mask), exp_mask));
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z0.val[1]), exp_mask), exp_mask));
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z1.val[0]), exp_mask), exp_mask));
            bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z1.val[1]), exp_mask), exp_mask));
            const float64x2_t cm0 = vmaxnmq_f64(vabsq_f64(z0.val[0]), vabsq_f64(z0.val[1]));
            const float64x2_t cm1 = vmaxnmq_f64(vabsq_f64(z1.val[0]), vabsq_f64(z1.val[1]));
            vmax = vmaxnmq_f64(vmax, vmaxnmq_f64(cm0, cm1));
            vmin = vminnmq_f64(vmin, vbslq_f64(vcgtq_f64(cm0, vzero), cm0, vbig));
            vmin = vminnmq_f64(vmin, vbslq_f64(vcgtq_f64(cm1, vzero), cm1, vbig));
            vst1q_f32(dr + i, vcombine_f32(vcvt_f32_f64(vmulq_f64(z0.val[0], vsc)),
                                           vcvt_f32_f64(vmulq_f64(z1.val[0], vsc))));
            vst1q_f32(di + i, vcombine_f32(vcvt_f32_f64(vmulq_f64(z0.val[1], vsc)),
                                           vcvt_f32_f64(vmulq_f64(z1.val[1], vsc))));
        }
        for (; i < m; ++i) {
            const double r = col[i].re, im = col[i].im;
            if (!isfinite(r) || !isfinite(im)) {
                fin = false;
            } else {
                const double cmag = fmax(fabs(r), fabs(im));
                if (cmag > mx) mx = cmag;
                if (cmag > 0.0 && cmag < mn) mn = cmag;
            }
            dr[i] = (float)(r * scale_down);
            di[i] = (float)(im * scale_down);
        }
    }
    if ((vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1)) != 0ULL) fin = false;
    const double lmx = vmaxnmvq_f64(vmax);
    const double lmn = vminnmvq_f64(vmin);
    if (lmx > mx) mx = lmx;
    if (lmn < mn) mn = lmn;
#else
    for (int c = c0; c < c1; ++c) {
        const ozaki_complex64_t *col = A + (size_t)c * lda;
        float *dr = Pr + (size_t)c * pld;
        float *di = Pi + (size_t)c * pld;
        for (int i = 0; i < m; ++i) {
            const double r = col[i].re, im = col[i].im;
            if (!isfinite(r) || !isfinite(im)) {
                fin = false;
            } else {
                const double cmag = fmax(fabs(r), fabs(im));
                if (cmag > mx) mx = cmag;
                if (cmag > 0.0 && cmag < mn) mn = cmag;
            }
            dr[i] = (float)(r * scale_down);
            di[i] = (float)(im * scale_down);
        }
    }
#endif
    *out_max = mx;
    *out_min_nz = mn;
    *out_fin = fin ? 1u : 0u;
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    int m, n;
    const ozaki_complex64_t *A;
    size_t lda, pld;
    double scale_down;
    float *Pr, *Pi;
    double lmax[ZSME_ALL_TEAM_MAX];
    double lmin[ZSME_ALL_TEAM_MAX];
    unsigned char lfin[ZSME_ALL_TEAM_MAX];
    int active_threads;
} zfp32_scan_pack_ctx_t;

static void zfp32_scan_pack_worker(int tid, int nthreads, void *opaque) {
    zfp32_scan_pack_ctx_t *ctx = (zfp32_scan_pack_ctx_t *)opaque;
    const int c0 = (ctx->n * tid) / nthreads;
    const int c1 = (ctx->n * (tid + 1)) / nthreads;
    if (tid == 0) ctx->active_threads = nthreads;
    if (c0 < c1) {
        zfp32_scan_and_pack_rect_cols(
            c0, c1, ctx->m, ctx->A, ctx->lda,
            ctx->scale_down, ctx->Pr, ctx->Pi, ctx->pld,
            &ctx->lmax[tid], &ctx->lmin[tid], &ctx->lfin[tid]);
    } else {
        ctx->lmax[tid] = 0.0;
        ctx->lmin[tid] = 1.7976931348623157e+308;
        ctx->lfin[tid] = 1u;
    }
}
#endif

static bool zfp32_scan_and_pack_rect_fp64(
    int m, int n, const ozaki_complex64_t *A, int lda,
    double scale_down, float *Pr, float *Pi, size_t pld,
    double *out_max, double *out_min_nz) {
    double mx = 0.0;
    double mn = 1.7976931348623157e+308;
    bool fin = true;
#if OZAKI_ZSME_HAVE_GCD_NEON
    if ((uint64_t)m * (uint64_t)n >= 32768ULL && n >= 16) {
        zfp32_scan_pack_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.m = m; ctx.n = n; ctx.A = A; ctx.lda = (size_t)lda;
        ctx.pld = pld; ctx.scale_down = scale_down; ctx.Pr = Pr; ctx.Pi = Pi;
        ctx.active_threads = 1;
        for (int t = 0; t < ZSME_ALL_TEAM_MAX; ++t) {
            ctx.lmax[t] = 0.0;
            ctx.lmin[t] = 1.7976931348623157e+308;
            ctx.lfin[t] = 1u;
        }
        int nt_used = 1;
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, zfp32_scan_pack_worker, &ctx) == 0) {
            nt_used = z_min_int(ZSME_ALL_TEAM_MAX, ctx.active_threads > 0 ? ctx.active_threads : 1);
        } else {
            nt_used = z_min_int(8, (n + 15) / 16);
            zfp32_scan_pack_ctx_t *ctx_p = &ctx;
            ozaki_cpu_dispatch_apply((size_t)nt_used, ^(size_t t) {
                zfp32_scan_pack_worker((int)t, nt_used, ctx_p);
            });
        }
        for (int t = 0; t < nt_used; ++t) {
            if (!ctx.lfin[t]) fin = false;
            if (ctx.lmax[t] > mx) mx = ctx.lmax[t];
            if (ctx.lmin[t] < mn) mn = ctx.lmin[t];
        }
        *out_max = mx;
        *out_min_nz = mn;
        return fin;
    }
#endif
    unsigned char fin_b = 1u;
    zfp32_scan_and_pack_rect_cols(
        0, n, m, A, (size_t)lda, scale_down, Pr, Pi, pld, &mx, &mn, &fin_b);
    *out_max = mx;
    *out_min_nz = mn;
    return fin_b != 0u;
}

static void zfp32_scan_lower_stripes(
    int tid, int nthreads, int n, const ozaki_complex64_t *A, size_t lda,
    bool check_hpd_diag, double *out_max, double *out_min_nz, unsigned char *out_ok) {
    double mx = 0.0;
    double mn = 1.7976931348623157e+308;
    bool ok = true;
#if OZAKI_ZSME_HAVE_GCD_NEON
    const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    const float64x2_t vzero = vdupq_n_f64(0.0);
    const float64x2_t vbig  = vdupq_n_f64(1.7976931348623157e+308);
    float64x2_t vmax = vdupq_n_f64(0.0);
    float64x2_t vmin = vbig;
    uint64x2_t bad = vdupq_n_u64(0ULL);
#endif
    for (int j0 = tid * 32; j0 < n && ok; j0 += nthreads * 32) {
        const int j_end = z_min_int(n, j0 + 32);
        for (int j = j0; j < j_end && ok; ++j) {
            const ozaki_complex64_t *col = A + (size_t)j * lda;
            const ozaki_complex64_t d = col[j];
            if (!isfinite(d.re) || !isfinite(d.im)) {
                ok = false;
                break;
            }
            if (check_hpd_diag) {
                if (!(d.re > 0.0) || d.im != 0.0) {
                    ok = false;
                    break;
                }
            } else {
                if (d.re == 0.0 && d.im == 0.0) {
                    ok = false;
                    break;
                }
            }
            const double dmag = fmax(fabs(d.re), fabs(d.im));
            if (dmag > mx) mx = dmag;
            if (dmag > 0.0 && dmag < mn) mn = dmag;

            int i = j + 1;
#if OZAKI_ZSME_HAVE_GCD_NEON
            for (; i + 1 < n; i += 2) {
                const float64x2x2_t z = vld2q_f64((const double *)(col + i));
                const float64x2_t ar = vabsq_f64(z.val[0]);
                const float64x2_t ai = vabsq_f64(z.val[1]);
                bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z.val[0]), exp_mask), exp_mask));
                bad = vorrq_u64(bad, vceqq_u64(vandq_u64(vreinterpretq_u64_f64(z.val[1]), exp_mask), exp_mask));
                const float64x2_t cmag = vmaxnmq_f64(ar, ai);
                vmax = vmaxnmq_f64(vmax, cmag);
                const uint64x2_t nz = vcgtq_f64(cmag, vzero);
                vmin = vminnmq_f64(vmin, vbslq_f64(nz, cmag, vbig));
            }
#endif
            for (; i < n; ++i) {
                const double r = col[i].re, im = col[i].im;
                if (!isfinite(r) || !isfinite(im)) {
                    ok = false;
                    break;
                }
                const double cmag = fmax(fabs(r), fabs(im));
                if (cmag > mx) mx = cmag;
                if (cmag > 0.0 && cmag < mn) mn = cmag;
            }
        }
    }
#if OZAKI_ZSME_HAVE_GCD_NEON
    if ((vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1)) != 0ULL) ok = false;
    const double lmx = vmaxnmvq_f64(vmax);
    const double lmn = vminnmvq_f64(vmin);
    if (lmx > mx) mx = lmx;
    if (lmn < mn) mn = lmn;
#endif
    *out_max = mx;
    *out_min_nz = mn;
    *out_ok = ok ? 1u : 0u;
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    int n;
    const ozaki_complex64_t *A;
    size_t lda;
    bool check_hpd_diag;
    double lmax[ZSME_ALL_TEAM_MAX];
    double lmin[ZSME_ALL_TEAM_MAX];
    unsigned char lok[ZSME_ALL_TEAM_MAX];
    int active_threads;
} zfp32_scan_lower_ctx_t;

static void zfp32_scan_lower_worker(int tid, int nthreads, void *opaque) {
    zfp32_scan_lower_ctx_t *ctx = (zfp32_scan_lower_ctx_t *)opaque;
    if (tid == 0) ctx->active_threads = nthreads;
    zfp32_scan_lower_stripes(
        tid, nthreads, ctx->n, ctx->A, ctx->lda, ctx->check_hpd_diag,
        &ctx->lmax[tid], &ctx->lmin[tid], &ctx->lok[tid]);
}
#endif

static bool zfp32_scan_lower_fp64(
    int n, const ozaki_complex64_t *A, int lda, bool check_hpd_diag,
    double *out_max, double *out_min_nz) {
    double mx = 0.0;
    double mn = 1.7976931348623157e+308;
    bool ok = true;
#if OZAKI_ZSME_HAVE_GCD_NEON
    if (n >= 128) {
        zfp32_scan_lower_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.n = n; ctx.A = A; ctx.lda = (size_t)lda;
        ctx.check_hpd_diag = check_hpd_diag;
        ctx.active_threads = 1;
        for (int t = 0; t < ZSME_ALL_TEAM_MAX; ++t) {
            ctx.lmax[t] = 0.0;
            ctx.lmin[t] = 1.7976931348623157e+308;
            ctx.lok[t] = 1u;
        }
        int nt_used = 1;
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, zfp32_scan_lower_worker, &ctx) == 0) {
            nt_used = z_min_int(ZSME_ALL_TEAM_MAX, ctx.active_threads > 0 ? ctx.active_threads : 1);
        } else {
            nt_used = z_min_int(8, (n + 31) / 32);
            zfp32_scan_lower_ctx_t *ctx_p = &ctx;
            ozaki_cpu_dispatch_apply((size_t)nt_used, ^(size_t t) {
                zfp32_scan_lower_worker((int)t, nt_used, ctx_p);
            });
        }
        for (int t = 0; t < nt_used; ++t) {
            if (!ctx.lok[t]) ok = false;
            if (ctx.lmax[t] > mx) mx = ctx.lmax[t];
            if (ctx.lmin[t] < mn) mn = ctx.lmin[t];
        }
        *out_max = mx;
        *out_min_nz = mn;
        return ok;
    }
#endif
    unsigned char ok_b = 1u;
    zfp32_scan_lower_stripes(0, 1, n, A, (size_t)lda, check_hpd_diag, &mx, &mn, &ok_b);
    *out_max = mx;
    *out_min_nz = mn;
    return ok_b != 0u;
}

static void zfp32_pack_rect_cols(
    int c0, int c1, int m, const ozaki_complex64_t *A, size_t lda,
    double scale_down, float *Pr, float *Pi, size_t pld) {
#if OZAKI_ZSME_HAVE_GCD_NEON
    const float64x2_t vsc = vdupq_n_f64(scale_down);
    for (int c = c0; c < c1; ++c) {
        const ozaki_complex64_t *sc = A + (size_t)c * lda;
        float *dr = Pr + (size_t)c * pld;
        float *di = Pi + (size_t)c * pld;
        int i = 0;
        for (; i + 3 < m; i += 4) {
            const float64x2x2_t z0 = vld2q_f64((const double *)(sc + i));
            const float64x2x2_t z1 = vld2q_f64((const double *)(sc + i + 2));
            const float32x2_t r0 = vcvt_f32_f64(vmulq_f64(z0.val[0], vsc));
            const float32x2_t r1 = vcvt_f32_f64(vmulq_f64(z1.val[0], vsc));
            const float32x2_t i0 = vcvt_f32_f64(vmulq_f64(z0.val[1], vsc));
            const float32x2_t i1 = vcvt_f32_f64(vmulq_f64(z1.val[1], vsc));
            vst1q_f32(dr + i, vcombine_f32(r0, r1));
            vst1q_f32(di + i, vcombine_f32(i0, i1));
        }
        for (; i < m; ++i) {
            dr[i] = (float)(sc[i].re * scale_down);
            di[i] = (float)(sc[i].im * scale_down);
        }
    }
#else
    for (int c = c0; c < c1; ++c) {
        const ozaki_complex64_t *sc = A + (size_t)c * lda;
        float *dr = Pr + (size_t)c * pld;
        float *di = Pi + (size_t)c * pld;
        for (int i = 0; i < m; ++i) {
            dr[i] = (float)(sc[i].re * scale_down);
            di[i] = (float)(sc[i].im * scale_down);
        }
    }
#endif
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    int m, n;
    const ozaki_complex64_t *A;
    size_t lda, pld;
    double scale_down;
    float *Pr, *Pi;
} zfp32_pack_rect_ctx_t;

static void zfp32_pack_rect_worker(int tid, int nthreads, void *opaque) {
    const zfp32_pack_rect_ctx_t *ctx = (const zfp32_pack_rect_ctx_t *)opaque;
    const int c0 = (ctx->n * tid) / nthreads;
    const int c1 = (ctx->n * (tid + 1)) / nthreads;
    if (c0 < c1) {
        zfp32_pack_rect_cols(c0, c1, ctx->m, ctx->A, ctx->lda,
                             ctx->scale_down, ctx->Pr, ctx->Pi, ctx->pld);
    }
}
#endif

static void zfp32_pack_rect_to_planar(
    int m, int n, const ozaki_complex64_t *A, int lda,
    double scale_down, float *Pr, float *Pi, size_t pld) {
#if OZAKI_ZSME_HAVE_GCD_NEON
    if ((uint64_t)m * (uint64_t)n >= 32768ULL && n >= 16) {
        zfp32_pack_rect_ctx_t ctx = {m, n, A, (size_t)lda, pld, scale_down, Pr, Pi};
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, zfp32_pack_rect_worker, &ctx) == 0) return;
        const int nt = z_min_int(8, (n + 15) / 16);
        zfp32_pack_rect_ctx_t *ctx_p = &ctx;
        ozaki_cpu_dispatch_apply((size_t)nt, ^(size_t t) {
            zfp32_pack_rect_worker((int)t, nt, ctx_p);
        });
        return;
    }
#endif
    zfp32_pack_rect_cols(0, n, m, A, (size_t)lda, scale_down, Pr, Pi, pld);
}

static bool zfp32_check_planar_cols(
    int c0, int c1, int m, const float *Pr, const float *Pi, size_t pld,
    bool lower_only, bool check_u_limit, bool check_all_limit, float lim) {
#if OZAKI_ZSME_HAVE_GCD_NEON
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    const float32x4_t vlim = vdupq_n_f32(lim);
    uint32x4_t bad = vdupq_n_u32(0u);
    for (int c = c0; c < c1; ++c) {
        const float *sr = Pr + (size_t)c * pld;
        const float *si = Pi + (size_t)c * pld;
        const int i_start = lower_only ? c : 0;
        const int u_end = check_u_limit ? z_min_int(c + 1, m) : (check_all_limit ? m : i_start);
        int i = i_start;
        if (u_end > i) {
            for (; i + 3 < u_end; i += 4) {
                const float32x4_t vr = vld1q_f32(sr + i);
                const float32x4_t vi = vld1q_f32(si + i);
                bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vr), exp_mask), exp_mask));
                bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vi), exp_mask), exp_mask));
                bad = vorrq_u32(bad, vcgtq_f32(vabsq_f32(vr), vlim));
                bad = vorrq_u32(bad, vcgtq_f32(vabsq_f32(vi), vlim));
            }
            for (; i < u_end; ++i) {
                const float r = sr[i], im = si[i];
                if (!isfinite(r) || !isfinite(im) || fabsf(r) > lim || fabsf(im) > lim) return false;
            }
        }
        for (; i + 3 < m; i += 4) {
            const float32x4_t vr = vld1q_f32(sr + i);
            const float32x4_t vi = vld1q_f32(si + i);
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vr), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vi), exp_mask), exp_mask));
        }
        for (; i < m; ++i) {
            if (!isfinite(sr[i]) || !isfinite(si[i])) return false;
        }
    }
    return vmaxvq_u32(bad) == 0u;
#else
    for (int c = c0; c < c1; ++c) {
        const float *sr = Pr + (size_t)c * pld;
        const float *si = Pi + (size_t)c * pld;
        const int i_start = lower_only ? c : 0;
        const int u_end = check_u_limit ? z_min_int(c + 1, m) : (check_all_limit ? m : i_start);
        for (int i = i_start; i < m; ++i) {
            const float r = sr[i], im = si[i];
            if (!isfinite(r) || !isfinite(im)) return false;
            if (i < u_end && (fabsf(r) > lim || fabsf(im) > lim)) return false;
        }
    }
    return true;
#endif
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    int m, n;
    const float *Pr, *Pi;
    size_t pld;
    bool lower_only, check_u_limit, check_all_limit;
    float lim;
    unsigned char lok[ZSME_ALL_TEAM_MAX];
    int active_threads;
} zfp32_check_ctx_t;

static void zfp32_check_worker(int tid, int nthreads, void *opaque) {
    zfp32_check_ctx_t *ctx = (zfp32_check_ctx_t *)opaque;
    if (tid == 0) ctx->active_threads = nthreads;
    const int c0 = (ctx->n * tid) / nthreads;
    const int c1 = (ctx->n * (tid + 1)) / nthreads;
    if (c0 < c1) {
        ctx->lok[tid] = zfp32_check_planar_cols(
            c0, c1, ctx->m, ctx->Pr, ctx->Pi, ctx->pld,
            ctx->lower_only, ctx->check_u_limit, ctx->check_all_limit, ctx->lim) ? 1u : 0u;
    } else {
        ctx->lok[tid] = 1u;
    }
}
#endif

static bool zfp32_check_planar(
    int m, int n, const float *Pr, const float *Pi, size_t pld,
    bool lower_only, bool check_u_limit, bool check_all_limit, float lim) {
#if OZAKI_ZSME_HAVE_GCD_NEON
    if ((uint64_t)m * (uint64_t)n >= 32768ULL && n >= 16) {
        zfp32_check_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.m = m; ctx.n = n; ctx.Pr = Pr; ctx.Pi = Pi; ctx.pld = pld;
        ctx.lower_only = lower_only;
        ctx.check_u_limit = check_u_limit;
        ctx.check_all_limit = check_all_limit;
        ctx.lim = lim;
        ctx.active_threads = 1;
        for (int t = 0; t < ZSME_ALL_TEAM_MAX; ++t) ctx.lok[t] = 1u;
        int nt_used = 1;
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, zfp32_check_worker, &ctx) == 0) {
            nt_used = z_min_int(ZSME_ALL_TEAM_MAX, ctx.active_threads > 0 ? ctx.active_threads : 1);
        } else {
            nt_used = z_min_int(8, (n + 15) / 16);
            zfp32_check_ctx_t *ctx_p = &ctx;
            ozaki_cpu_dispatch_apply((size_t)nt_used, ^(size_t t) {
                zfp32_check_worker((int)t, nt_used, ctx_p);
            });
        }
        for (int t = 0; t < nt_used; ++t) {
            if (!ctx.lok[t]) return false;
        }
        return true;
    }
#endif
    return zfp32_check_planar_cols(
        0, n, m, Pr, Pi, pld, lower_only, check_u_limit, check_all_limit, lim);
}

static void zfp32_unpack_cols(
    int c0, int c1, int m, const float *Pr, const float *Pi, size_t pld,
    double scale_up, bool is_lu_split, bool lower_only,
    ozaki_complex64_t *A, size_t lda) {
#if OZAKI_ZSME_HAVE_GCD_NEON
    const float64x2_t vsc = vdupq_n_f64(scale_up);
    for (int c = c0; c < c1; ++c) {
        const float *sr = Pr + (size_t)c * pld;
        const float *si = Pi + (size_t)c * pld;
        ozaki_complex64_t *dc = A + (size_t)c * lda;
        if (is_lu_split) {
            /* U (i <= c): scale by scale_up; L (i > c): scale-invariant direct widen! */
            const int u_end = z_min_int(c + 1, m);
            int i = 0;
            for (; i + 1 < u_end; i += 2) {
                float64x2x2_t z;
                z.val[0] = vmulq_f64(vcvt_f64_f32(vld1_f32(sr + i)), vsc);
                z.val[1] = vmulq_f64(vcvt_f64_f32(vld1_f32(si + i)), vsc);
                vst2q_f64((double *)(dc + i), z);
            }
            if (i < u_end) {
                dc[i].re = (double)sr[i] * scale_up;
                dc[i].im = (double)si[i] * scale_up;
                ++i;
            }
            for (; i + 1 < m; i += 2) {
                float64x2x2_t z;
                z.val[0] = vcvt_f64_f32(vld1_f32(sr + i));
                z.val[1] = vcvt_f64_f32(vld1_f32(si + i));
                vst2q_f64((double *)(dc + i), z);
            }
            if (i < m) {
                dc[i].re = (double)sr[i];
                dc[i].im = (double)si[i];
            }
        } else {
            int i = lower_only ? c : 0;
            if (lower_only && i < m) {
                dc[i].re = (double)sr[i] * scale_up;
                dc[i].im = 0.0; /* Cholesky diagonal Im strictly 0.0 */
                ++i;
            }
            for (; i + 1 < m; i += 2) {
                float64x2x2_t z;
                z.val[0] = vmulq_f64(vcvt_f64_f32(vld1_f32(sr + i)), vsc);
                z.val[1] = vmulq_f64(vcvt_f64_f32(vld1_f32(si + i)), vsc);
                vst2q_f64((double *)(dc + i), z);
            }
            if (i < m) {
                dc[i].re = (double)sr[i] * scale_up;
                dc[i].im = (double)si[i] * scale_up;
            }
        }
    }
#else
    for (int c = c0; c < c1; ++c) {
        const float *sr = Pr + (size_t)c * pld;
        const float *si = Pi + (size_t)c * pld;
        ozaki_complex64_t *dc = A + (size_t)c * lda;
        if (is_lu_split) {
            const int u_end = z_min_int(c + 1, m);
            for (int i = 0; i < u_end; ++i) {
                dc[i].re = (double)sr[i] * scale_up;
                dc[i].im = (double)si[i] * scale_up;
            }
            for (int i = u_end; i < m; ++i) {
                dc[i].re = (double)sr[i];
                dc[i].im = (double)si[i];
            }
        } else {
            int i = lower_only ? c : 0;
            if (lower_only && i < m) {
                dc[i].re = (double)sr[i] * scale_up;
                dc[i].im = 0.0;
                ++i;
            }
            for (; i < m; ++i) {
                dc[i].re = (double)sr[i] * scale_up;
                dc[i].im = (double)si[i] * scale_up;
            }
        }
    }
#endif
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    int m, n;
    const float *Pr, *Pi;
    size_t pld, lda;
    double scale_up;
    bool is_lu_split, lower_only;
    ozaki_complex64_t *A;
} zfp32_unpack_ctx_t;

static void zfp32_unpack_worker(int tid, int nthreads, void *opaque) {
    const zfp32_unpack_ctx_t *ctx = (const zfp32_unpack_ctx_t *)opaque;
    const int c0 = (ctx->n * tid) / nthreads;
    const int c1 = (ctx->n * (tid + 1)) / nthreads;
    if (c0 < c1) {
        zfp32_unpack_cols(c0, c1, ctx->m, ctx->Pr, ctx->Pi, ctx->pld,
                          ctx->scale_up, ctx->is_lu_split, ctx->lower_only,
                          ctx->A, ctx->lda);
    }
}
#endif

static void zfp32_unpack_planar_to_fp64(
    int m, int n, const float *Pr, const float *Pi, size_t pld,
    double scale_up, bool is_lu_split, bool lower_only,
    ozaki_complex64_t *A, int lda) {
#if OZAKI_ZSME_HAVE_GCD_NEON
    if ((uint64_t)m * (uint64_t)n >= 32768ULL && n >= 16) {
        zfp32_unpack_ctx_t ctx = {m, n, Pr, Pi, pld, (size_t)lda, scale_up, is_lu_split, lower_only, A};
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, zfp32_unpack_worker, &ctx) == 0) return;
        const int nt = z_min_int(8, (n + 15) / 16);
        zfp32_unpack_ctx_t *ctx_p = &ctx;
        ozaki_cpu_dispatch_apply((size_t)nt, ^(size_t t) {
            zfp32_unpack_worker((int)t, nt, ctx_p);
        });
        return;
    }
#endif
    zfp32_unpack_cols(0, n, m, Pr, Pi, pld, scale_up, is_lu_split, lower_only, A, (size_t)lda);
}

/* ============================================================================
 * Planar FP32 LASWP & Planar FP32 Left/Right TRSM Primitives
 * ============================================================================ */

static void c_laswp_planar_cols(
    int c0, int c1, float *Pr, float *Pi, size_t pld,
    int k1, int k2, const int *ipiv) {
    int c = c0;
    for (; c + 7 < c1; c += 8) {
        float *r0 = Pr + (size_t)(c + 0) * pld, *i0 = Pi + (size_t)(c + 0) * pld;
        float *r1 = Pr + (size_t)(c + 1) * pld, *i1 = Pi + (size_t)(c + 1) * pld;
        float *r2 = Pr + (size_t)(c + 2) * pld, *i2 = Pi + (size_t)(c + 2) * pld;
        float *r3 = Pr + (size_t)(c + 3) * pld, *i3 = Pi + (size_t)(c + 3) * pld;
        float *r4 = Pr + (size_t)(c + 4) * pld, *i4 = Pi + (size_t)(c + 4) * pld;
        float *r5 = Pr + (size_t)(c + 5) * pld, *i5 = Pi + (size_t)(c + 5) * pld;
        float *r6 = Pr + (size_t)(c + 6) * pld, *i6 = Pi + (size_t)(c + 6) * pld;
        float *r7 = Pr + (size_t)(c + 7) * pld, *i7 = Pi + (size_t)(c + 7) * pld;
        for (int k = k1; k < k2; ++k) {
            const int p = ipiv[k];
            if (p != k) {
                float tr, ti;
                tr = r0[k]; r0[k] = r0[p]; r0[p] = tr; ti = i0[k]; i0[k] = i0[p]; i0[p] = ti;
                tr = r1[k]; r1[k] = r1[p]; r1[p] = tr; ti = i1[k]; i1[k] = i1[p]; i1[p] = ti;
                tr = r2[k]; r2[k] = r2[p]; r2[p] = tr; ti = i2[k]; i2[k] = i2[p]; i2[p] = ti;
                tr = r3[k]; r3[k] = r3[p]; r3[p] = tr; ti = i3[k]; i3[k] = i3[p]; i3[p] = ti;
                tr = r4[k]; r4[k] = r4[p]; r4[p] = tr; ti = i4[k]; i4[k] = i4[p]; i4[p] = ti;
                tr = r5[k]; r5[k] = r5[p]; r5[p] = tr; ti = i5[k]; i5[k] = i5[p]; i5[p] = ti;
                tr = r6[k]; r6[k] = r6[p]; r6[p] = tr; ti = i6[k]; i6[k] = i6[p]; i6[p] = ti;
                tr = r7[k]; r7[k] = r7[p]; r7[p] = tr; ti = i7[k]; i7[k] = i7[p]; i7[p] = ti;
            }
        }
    }
    for (; c + 3 < c1; c += 4) {
        float *r0 = Pr + (size_t)(c + 0) * pld, *i0 = Pi + (size_t)(c + 0) * pld;
        float *r1 = Pr + (size_t)(c + 1) * pld, *i1 = Pi + (size_t)(c + 1) * pld;
        float *r2 = Pr + (size_t)(c + 2) * pld, *i2 = Pi + (size_t)(c + 2) * pld;
        float *r3 = Pr + (size_t)(c + 3) * pld, *i3 = Pi + (size_t)(c + 3) * pld;
        for (int k = k1; k < k2; ++k) {
            const int p = ipiv[k];
            if (p != k) {
                float tr, ti;
                tr = r0[k]; r0[k] = r0[p]; r0[p] = tr; ti = i0[k]; i0[k] = i0[p]; i0[p] = ti;
                tr = r1[k]; r1[k] = r1[p]; r1[p] = tr; ti = i1[k]; i1[k] = i1[p]; i1[p] = ti;
                tr = r2[k]; r2[k] = r2[p]; r2[p] = tr; ti = i2[k]; i2[k] = i2[p]; i2[p] = ti;
                tr = r3[k]; r3[k] = r3[p]; r3[p] = tr; ti = i3[k]; i3[k] = i3[p]; i3[p] = ti;
            }
        }
    }
    for (; c < c1; ++c) {
        float *rc = Pr + (size_t)c * pld;
        float *ic = Pi + (size_t)c * pld;
        for (int k = k1; k < k2; ++k) {
            const int p = ipiv[k];
            if (p != k) {
                const float tr = rc[k]; rc[k] = rc[p]; rc[p] = tr;
                const float ti = ic[k]; ic[k] = ic[p]; ic[p] = ti;
            }
        }
    }
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    int n, k1, k2;
    float *Pr, *Pi;
    size_t pld;
    const int *ipiv;
} c_laswp_team_ctx_t;

static void c_laswp_team_worker(int tid, int nthreads, void *opaque) {
    const c_laswp_team_ctx_t *ctx = (const c_laswp_team_ctx_t *)opaque;
    const int c0 = (ctx->n * tid) / nthreads;
    const int c1 = (ctx->n * (tid + 1)) / nthreads;
    if (c0 < c1) {
        c_laswp_planar_cols(c0, c1, ctx->Pr, ctx->Pi, ctx->pld, ctx->k1, ctx->k2, ctx->ipiv);
    }
}
#endif

static void c_laswp_planar(
    int n, float *Pr, float *Pi, size_t pld, int k1, int k2, const int *ipiv) {
    if (n <= 0 || k1 >= k2) return;
#if OZAKI_ZSME_HAVE_GCD_NEON
    if ((uint64_t)n * (uint64_t)(k2 - k1) >= 2048ULL && n >= 32) {
        c_laswp_team_ctx_t ctx = {n, k1, k2, Pr, Pi, pld, ipiv};
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, c_laswp_team_worker, &ctx) == 0) return;
        const int nt = z_min_int(8, (n + 15) / 16);
        c_laswp_team_ctx_t *ctx_p = &ctx;
        ozaki_cpu_dispatch_apply((size_t)nt, ^(size_t t) {
            c_laswp_team_worker((int)t, nt, ctx_p);
        });
        return;
    }
#endif
    c_laswp_planar_cols(0, n, Pr, Pi, pld, k1, k2, ipiv);
}

/* 4-column unrolled float32x4_t planar leaf for unit lower-triangular left-TRSM (m <= 64). */
static void ctrsm_left_lower_unit_planar_leaf_range(
    int m, int c0, int c1, const float *lp_r, const float *lp_i,
    float *Br, float *Bi, size_t ldb_sz) {
    const size_t m_sz = (size_t)m;
    float tr[4][ZFP32_LEFT_TRSM_BLOCK];
    float ti[4][ZFP32_LEFT_TRSM_BLOCK];
    int c = c0;
    for (; c + 3 < c1; c += 4) {
        float *br0 = Br + (size_t)(c + 0) * ldb_sz, *bi0 = Bi + (size_t)(c + 0) * ldb_sz;
        float *br1 = Br + (size_t)(c + 1) * ldb_sz, *bi1 = Bi + (size_t)(c + 1) * ldb_sz;
        float *br2 = Br + (size_t)(c + 2) * ldb_sz, *bi2 = Bi + (size_t)(c + 2) * ldb_sz;
        float *br3 = Br + (size_t)(c + 3) * ldb_sz, *bi3 = Bi + (size_t)(c + 3) * ldb_sz;
        memcpy(tr[0], br0, m_sz * sizeof(float)); memcpy(ti[0], bi0, m_sz * sizeof(float));
        memcpy(tr[1], br1, m_sz * sizeof(float)); memcpy(ti[1], bi1, m_sz * sizeof(float));
        memcpy(tr[2], br2, m_sz * sizeof(float)); memcpy(ti[2], bi2, m_sz * sizeof(float));
        memcpy(tr[3], br3, m_sz * sizeof(float)); memcpy(ti[3], bi3, m_sz * sizeof(float));
        for (int k = 0; k < m; ++k) {
            const float *lkr = lp_r + (size_t)k * m_sz;
            const float *lki = lp_i + (size_t)k * m_sz;
            const float sr0 = tr[0][k], si0 = ti[0][k];
            const float sr1 = tr[1][k], si1 = ti[1][k];
            const float sr2 = tr[2][k], si2 = ti[2][k];
            const float sr3 = tr[3][k], si3 = ti[3][k];
            int i = k + 1;
#if OZAKI_ZSME_HAVE_GCD_NEON
            const float32x4_t vr0 = vdupq_n_f32(sr0), vi0 = vdupq_n_f32(si0);
            const float32x4_t vr1 = vdupq_n_f32(sr1), vi1 = vdupq_n_f32(si1);
            const float32x4_t vr2 = vdupq_n_f32(sr2), vi2 = vdupq_n_f32(si2);
            const float32x4_t vr3 = vdupq_n_f32(sr3), vi3 = vdupq_n_f32(si3);
            for (; i + 3 < m; i += 4) {
                const float32x4_t lr = vld1q_f32(lkr + i);
                const float32x4_t li = vld1q_f32(lki + i);
                vst1q_f32(tr[0] + i, vfmaq_f32(vfmsq_f32(vld1q_f32(tr[0] + i), lr, vr0), li, vi0));
                vst1q_f32(ti[0] + i, vfmsq_f32(vfmsq_f32(vld1q_f32(ti[0] + i), lr, vi0), li, vr0));
                vst1q_f32(tr[1] + i, vfmaq_f32(vfmsq_f32(vld1q_f32(tr[1] + i), lr, vr1), li, vi1));
                vst1q_f32(ti[1] + i, vfmsq_f32(vfmsq_f32(vld1q_f32(ti[1] + i), lr, vi1), li, vr1));
                vst1q_f32(tr[2] + i, vfmaq_f32(vfmsq_f32(vld1q_f32(tr[2] + i), lr, vr2), li, vi2));
                vst1q_f32(ti[2] + i, vfmsq_f32(vfmsq_f32(vld1q_f32(ti[2] + i), lr, vi2), li, vr2));
                vst1q_f32(tr[3] + i, vfmaq_f32(vfmsq_f32(vld1q_f32(tr[3] + i), lr, vr3), li, vi3));
                vst1q_f32(ti[3] + i, vfmsq_f32(vfmsq_f32(vld1q_f32(ti[3] + i), lr, vi3), li, vr3));
            }
#endif
            for (; i < m; ++i) {
                const float lr = lkr[i], li = lki[i];
                tr[0][i] -= (lr * sr0 - li * si0); ti[0][i] -= (lr * si0 + li * sr0);
                tr[1][i] -= (lr * sr1 - li * si1); ti[1][i] -= (lr * si1 + li * sr1);
                tr[2][i] -= (lr * sr2 - li * si2); ti[2][i] -= (lr * si2 + li * sr2);
                tr[3][i] -= (lr * sr3 - li * si3); ti[3][i] -= (lr * si3 + li * sr3);
            }
        }
        memcpy(br0, tr[0], m_sz * sizeof(float)); memcpy(bi0, ti[0], m_sz * sizeof(float));
        memcpy(br1, tr[1], m_sz * sizeof(float)); memcpy(bi1, ti[1], m_sz * sizeof(float));
        memcpy(br2, tr[2], m_sz * sizeof(float)); memcpy(bi2, ti[2], m_sz * sizeof(float));
        memcpy(br3, tr[3], m_sz * sizeof(float)); memcpy(bi3, ti[3], m_sz * sizeof(float));
    }
    for (; c < c1; ++c) {
        float *brc = Br + (size_t)c * ldb_sz, *bic = Bi + (size_t)c * ldb_sz;
        memcpy(tr[0], brc, m_sz * sizeof(float)); memcpy(ti[0], bic, m_sz * sizeof(float));
        for (int k = 0; k < m; ++k) {
            const float sr = tr[0][k], si = ti[0][k];
            if (sr == 0.0f && si == 0.0f) continue;
            const float *lkr = lp_r + (size_t)k * m_sz;
            const float *lki = lp_i + (size_t)k * m_sz;
            for (int i = k + 1; i < m; ++i) {
                tr[0][i] -= (lkr[i] * sr - lki[i] * si);
                ti[0][i] -= (lkr[i] * si + lki[i] * sr);
            }
        }
        memcpy(brc, tr[0], m_sz * sizeof(float)); memcpy(bic, ti[0], m_sz * sizeof(float));
    }
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    int m, n;
    const float *lp_r, *lp_i;
    float *Br, *Bi;
    size_t ldb_sz;
} ctrsm_lu_leaf_ctx_t;

static void ctrsm_lu_leaf_worker(int tid, int nthreads, void *opaque) {
    const ctrsm_lu_leaf_ctx_t *ctx = (const ctrsm_lu_leaf_ctx_t *)opaque;
    const int c0 = (ctx->n * tid) / nthreads;
    const int c1 = (ctx->n * (tid + 1)) / nthreads;
    if (c0 < c1) {
        ctrsm_left_lower_unit_planar_leaf_range(
            ctx->m, c0, c1, ctx->lp_r, ctx->lp_i, ctx->Br, ctx->Bi, ctx->ldb_sz);
    }
}
#endif

static void ctrsm_left_lower_unit_planar_leaf(
    int m, int n, const float *Lr, const float *Li, int ldl,
    float *Br, float *Bi, int ldb) {
    float lp_r[ZFP32_LEFT_TRSM_BLOCK * ZFP32_LEFT_TRSM_BLOCK];
    float lp_i[ZFP32_LEFT_TRSM_BLOCK * ZFP32_LEFT_TRSM_BLOCK];
    for (int k = 0; k < m; ++k) {
        const float *lkr = Lr + (size_t)k * (size_t)ldl;
        const float *lki = Li + (size_t)k * (size_t)ldl;
        float *dr = lp_r + (size_t)k * (size_t)m;
        float *di = lp_i + (size_t)k * (size_t)m;
        for (int i = k + 1; i < m; ++i) {
            dr[i] = lkr[i];
            di[i] = lki[i];
        }
    }
#if OZAKI_ZSME_HAVE_GCD_NEON
    if (n >= 128) {
        ctrsm_lu_leaf_ctx_t ctx = {m, n, lp_r, lp_i, Br, Bi, (size_t)ldb};
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, ctrsm_lu_leaf_worker, &ctx) == 0) return;
        const int nt = z_min_int(8, (n + 15) / 16);
        ctrsm_lu_leaf_ctx_t *ctx_p = &ctx;
        ozaki_cpu_dispatch_apply((size_t)nt, ^(size_t t) {
            ctrsm_lu_leaf_worker((int)t, nt, ctx_p);
        });
        return;
    }
#endif
    ctrsm_left_lower_unit_planar_leaf_range(m, 0, n, lp_r, lp_i, Br, Bi, (size_t)ldb);
}

static int ctrsm_left_lower_unit_planar_rec(
    int m, int n, const float *Lr, const float *Li, int ldl,
    float *Br, float *Bi, int ldb) {
    if (m <= ZFP32_LEFT_TRSM_BLOCK) {
        ctrsm_left_lower_unit_planar_leaf(m, n, Lr, Li, ldl, Br, Bi, ldb);
        return 0;
    }
    const int m1 = z_split_half_aligned(m, ZFP32_LEFT_TRSM_BLOCK);
    const int m2 = m - m1;
    int rc = ctrsm_left_lower_unit_planar_rec(m1, n, Lr, Li, ldl, Br, Bi, ldb);
    if (rc != 0) return rc;
    rc = cgemm_sub_planar_fp32(
        OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, false,
        m2, n, m1,
        Lr + m1, Li + m1, ldl,
        Br, Bi, ldb,
        Br + m1, Bi + m1, ldb);
    if (rc != 0) return rc;
    const size_t loff = (size_t)m1 * (size_t)ldl + (size_t)m1;
    return ctrsm_left_lower_unit_planar_rec(
        m2, n, Lr + loff, Li + loff, ldl, Br + m1, Bi + m1, ldb);
}

/* ============================================================================
 * Wave 1: Guarded Planar FP32 Complex Panel LU
 *   ozaki_sme_neon_zgetrf_panel_fp32_guarded
 *   Returns:
 *     0  success (A and ipiv written with validated finite factors)
 *    >0  guard rejected (A and ipiv 100% UNTOUCHED -> caller runs FP64 fallback!)
 *    <0  invalid arguments (-1)
 * ============================================================================ */

static void c_icamax_planar_range(
    const float *cr, const float *ci, int start, int end,
    float *out_max, int *out_piv, bool *out_nonfin) {
    if (start >= end) {
        *out_max = -1.0f;
        *out_piv = -1;
        *out_nonfin = false;
        return;
    }
    bool nonfin = (!isfinite(cr[start]) || !isfinite(ci[start]));
    int piv = start;
    float max_abs = nonfin ? 0.0f : (fabsf(cr[start]) + fabsf(ci[start]));
    int i = start + 1;
#if OZAKI_ZSME_HAVE_GCD_NEON
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t bad = vdupq_n_u32(0u);
    while (i + 32 <= end) {
        float32x4_t m0 = vdupq_n_f32(0.0f);
        float32x4_t m1 = vdupq_n_f32(0.0f);
        for (int r = i; r < i + 32; r += 8) {
            const float32x4_t r0 = vld1q_f32(cr + r);
            const float32x4_t i0 = vld1q_f32(ci + r);
            const float32x4_t r1 = vld1q_f32(cr + r + 4);
            const float32x4_t i1 = vld1q_f32(ci + r + 4);
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(r0), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(i0), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(r1), exp_mask), exp_mask));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(i1), exp_mask), exp_mask));
            m0 = vmaxnmq_f32(m0, vaddq_f32(vabsq_f32(r0), vabsq_f32(i0)));
            m1 = vmaxnmq_f32(m1, vaddq_f32(vabsq_f32(r1), vabsq_f32(i1)));
        }
        const float blk_max = vmaxnmvq_f32(vmaxnmq_f32(m0, m1));
        if (blk_max > max_abs) {
            for (int r = i; r < i + 32; ++r) {
                const float v = fabsf(cr[r]) + fabsf(ci[r]);
                if (v > max_abs) {
                    max_abs = v;
                    piv = r;
                }
            }
        }
        i += 32;
    }
    if (vmaxvq_u32(bad) != 0u) nonfin = true;
#endif
    for (; i < end; ++i) {
        if (!isfinite(cr[i]) || !isfinite(ci[i])) {
            nonfin = true;
        } else {
            const float v = fabsf(cr[i]) + fabsf(ci[i]);
            if (v > max_abs) {
                max_abs = v;
                piv = i;
            }
        }
    }
    *out_max = max_abs;
    *out_piv = piv;
    *out_nonfin = nonfin;
}

static void cgetrf_planar_scale_and_rank1_rows(
    float *Pr, float *Pi, size_t ld, int j, int jb_end,
    float inv_r, float inv_i,
    const float *ur_row, const float *ui_row, int r0, int r1) {
    if (r0 >= r1) return;
    float *cjr = Pr + (size_t)j * ld;
    float *cji = Pi + (size_t)j * ld;
    const int rem_cols = jb_end - (j + 1);
    float *cols_r[7], *cols_i[7];
    float sur[7], sui[7];
    int active = 0;
    for (int c = 0; c < rem_cols; ++c) {
        const float ur = ur_row[c], ui = ui_row[c];
        if (ur != 0.0f || ui != 0.0f) {
            cols_r[active] = Pr + (size_t)(j + 1 + c) * ld;
            cols_i[active] = Pi + (size_t)(j + 1 + c) * ld;
            sur[active] = ur;
            sui[active] = ui;
            ++active;
        }
    }
    int r = r0;
#if OZAKI_ZSME_HAVE_GCD_NEON
    const float32x4_t vir = vdupq_n_f32(inv_r);
    const float32x4_t vii = vdupq_n_f32(inv_i);
    float32x4_t vur[7], vui[7];
    for (int a = 0; a < active; ++a) {
        vur[a] = vdupq_n_f32(sur[a]);
        vui[a] = vdupq_n_f32(sui[a]);
    }
    for (; r + 7 < r1; r += 8) {
        const float32x4_t zr0 = vld1q_f32(cjr + r);
        const float32x4_t zi0 = vld1q_f32(cji + r);
        const float32x4_t zr1 = vld1q_f32(cjr + r + 4);
        const float32x4_t zi1 = vld1q_f32(cji + r + 4);
        const float32x4_t lr0 = vfmsq_f32(vmulq_f32(zr0, vir), zi0, vii);
        const float32x4_t li0 = vfmaq_f32(vmulq_f32(zr0, vii), zi0, vir);
        const float32x4_t lr1 = vfmsq_f32(vmulq_f32(zr1, vir), zi1, vii);
        const float32x4_t li1 = vfmaq_f32(vmulq_f32(zr1, vii), zi1, vir);
        vst1q_f32(cjr + r, lr0);
        vst1q_f32(cji + r, li0);
        vst1q_f32(cjr + r + 4, lr1);
        vst1q_f32(cji + r + 4, li1);
        for (int a = 0; a < active; ++a) {
            float32x4_t ar0 = vld1q_f32(cols_r[a] + r);
            float32x4_t ai0 = vld1q_f32(cols_i[a] + r);
            float32x4_t ar1 = vld1q_f32(cols_r[a] + r + 4);
            float32x4_t ai1 = vld1q_f32(cols_i[a] + r + 4);
            ar0 = vfmaq_f32(vfmsq_f32(ar0, lr0, vur[a]), li0, vui[a]);
            ai0 = vfmsq_f32(vfmsq_f32(ai0, lr0, vui[a]), li0, vur[a]);
            ar1 = vfmaq_f32(vfmsq_f32(ar1, lr1, vur[a]), li1, vui[a]);
            ai1 = vfmsq_f32(vfmsq_f32(ai1, lr1, vui[a]), li1, vur[a]);
            vst1q_f32(cols_r[a] + r, ar0);
            vst1q_f32(cols_i[a] + r, ai0);
            vst1q_f32(cols_r[a] + r + 4, ar1);
            vst1q_f32(cols_i[a] + r + 4, ai1);
        }
    }
    for (; r + 3 < r1; r += 4) {
        const float32x4_t zr = vld1q_f32(cjr + r);
        const float32x4_t zi = vld1q_f32(cji + r);
        const float32x4_t lr = vfmsq_f32(vmulq_f32(zr, vir), zi, vii);
        const float32x4_t li = vfmaq_f32(vmulq_f32(zr, vii), zi, vir);
        vst1q_f32(cjr + r, lr);
        vst1q_f32(cji + r, li);
        for (int a = 0; a < active; ++a) {
            float32x4_t ar = vld1q_f32(cols_r[a] + r);
            float32x4_t ai = vld1q_f32(cols_i[a] + r);
            ar = vfmaq_f32(vfmsq_f32(ar, lr, vur[a]), li, vui[a]);
            ai = vfmsq_f32(vfmsq_f32(ai, lr, vui[a]), li, vur[a]);
            vst1q_f32(cols_r[a] + r, ar);
            vst1q_f32(cols_i[a] + r, ai);
        }
    }
#endif
    for (; r < r1; ++r) {
        const float zr = cjr[r], zi = cji[r];
        const float lr = zr * inv_r - zi * inv_i;
        const float li = zr * inv_i + zi * inv_r;
        cjr[r] = lr;
        cji[r] = li;
        for (int a = 0; a < active; ++a) {
            cols_r[a][r] -= (lr * sur[a] - li * sui[a]);
            cols_i[a][r] -= (lr * sui[a] + li * sur[a]);
        }
    }
}

/* 4-column unrolled zero-spill float32x4_t rank-kb (kb<=8) planar trailing update! */
static void cgetrf_planar_leaf_update_rows(
    float *Pr, float *Pi, size_t ld, int jb0, int kb,
    int c_start, int c_end, int r0, int r1) {
    if (r0 >= r1) return;
    const float *Lr[8], *Li[8];
    for (int k = 0; k < kb; ++k) {
        Lr[k] = Pr + (size_t)(jb0 + k) * ld;
        Li[k] = Pi + (size_t)(jb0 + k) * ld;
    }
    int c = c_start;
#if OZAKI_ZSME_HAVE_GCD_NEON
    for (; c + 3 < c_end; c += 4) {
        float *c0r = Pr + (size_t)(c + 0) * ld, *c0i = Pi + (size_t)(c + 0) * ld;
        float *c1r = Pr + (size_t)(c + 1) * ld, *c1i = Pi + (size_t)(c + 1) * ld;
        float *c2r = Pr + (size_t)(c + 2) * ld, *c2i = Pi + (size_t)(c + 2) * ld;
        float *c3r = Pr + (size_t)(c + 3) * ld, *c3i = Pi + (size_t)(c + 3) * ld;
        float u0r[8], u0i[8], u1r[8], u1i[8], u2r[8], u2i[8], u3r[8], u3i[8];
        for (int k = 0; k < kb; ++k) {
            u0r[k] = c0r[jb0 + k]; u0i[k] = c0i[jb0 + k];
            u1r[k] = c1r[jb0 + k]; u1i[k] = c1i[jb0 + k];
            u2r[k] = c2r[jb0 + k]; u2i[k] = c2i[jb0 + k];
            u3r[k] = c3r[jb0 + k]; u3i[k] = c3i[jb0 + k];
        }
        int r = r0;
        for (; r + 3 < r1; r += 4) {
            float32x4_t a0r = vld1q_f32(c0r + r), a0i = vld1q_f32(c0i + r);
            float32x4_t a1r = vld1q_f32(c1r + r), a1i = vld1q_f32(c1i + r);
            float32x4_t a2r = vld1q_f32(c2r + r), a2i = vld1q_f32(c2i + r);
            float32x4_t a3r = vld1q_f32(c3r + r), a3i = vld1q_f32(c3i + r);
            for (int k = 0; k < kb; ++k) {
                const float32x4_t lr = vld1q_f32(Lr[k] + r);
                const float32x4_t li = vld1q_f32(Li[k] + r);
                a0r = vfmaq_n_f32(vfmsq_n_f32(a0r, lr, u0r[k]), li, u0i[k]);
                a0i = vfmsq_n_f32(vfmsq_n_f32(a0i, lr, u0i[k]), li, u0r[k]);
                a1r = vfmaq_n_f32(vfmsq_n_f32(a1r, lr, u1r[k]), li, u1i[k]);
                a1i = vfmsq_n_f32(vfmsq_n_f32(a1i, lr, u1i[k]), li, u1r[k]);
                a2r = vfmaq_n_f32(vfmsq_n_f32(a2r, lr, u2r[k]), li, u2i[k]);
                a2i = vfmsq_n_f32(vfmsq_n_f32(a2i, lr, u2i[k]), li, u2r[k]);
                a3r = vfmaq_n_f32(vfmsq_n_f32(a3r, lr, u3r[k]), li, u3i[k]);
                a3i = vfmsq_n_f32(vfmsq_n_f32(a3i, lr, u3i[k]), li, u3r[k]);
            }
            vst1q_f32(c0r + r, a0r); vst1q_f32(c0i + r, a0i);
            vst1q_f32(c1r + r, a1r); vst1q_f32(c1i + r, a1i);
            vst1q_f32(c2r + r, a2r); vst1q_f32(c2i + r, a2i);
            vst1q_f32(c3r + r, a3r); vst1q_f32(c3i + r, a3i);
        }
        for (; r < r1; ++r) {
            float x0r = c0r[r], x0i = c0i[r], x1r = c1r[r], x1i = c1i[r];
            float x2r = c2r[r], x2i = c2i[r], x3r = c3r[r], x3i = c3i[r];
            for (int k = 0; k < kb; ++k) {
                const float lr = Lr[k][r], li = Li[k][r];
                x0r -= (lr * u0r[k] - li * u0i[k]); x0i -= (lr * u0i[k] + li * u0r[k]);
                x1r -= (lr * u1r[k] - li * u1i[k]); x1i -= (lr * u1i[k] + li * u1r[k]);
                x2r -= (lr * u2r[k] - li * u2i[k]); x2i -= (lr * u2i[k] + li * u2r[k]);
                x3r -= (lr * u3r[k] - li * u3i[k]); x3i -= (lr * u3i[k] + li * u3r[k]);
            }
            c0r[r] = x0r; c0i[r] = x0i; c1r[r] = x1r; c1i[r] = x1i;
            c2r[r] = x2r; c2i[r] = x2i; c3r[r] = x3r; c3i[r] = x3i;
        }
    }
#endif
    for (; c < c_end; ++c) {
        float *ccr = Pr + (size_t)c * ld;
        float *cci = Pi + (size_t)c * ld;
        float ur[8], ui[8];
        for (int k = 0; k < kb; ++k) {
            ur[k] = ccr[jb0 + k];
            ui[k] = cci[jb0 + k];
        }
        int r = r0;
#if OZAKI_ZSME_HAVE_GCD_NEON
        for (; r + 3 < r1; r += 4) {
            float32x4_t ar = vld1q_f32(ccr + r), ai = vld1q_f32(cci + r);
            for (int k = 0; k < kb; ++k) {
                const float32x4_t lr = vld1q_f32(Lr[k] + r);
                const float32x4_t li = vld1q_f32(Li[k] + r);
                ar = vfmaq_n_f32(vfmsq_n_f32(ar, lr, ur[k]), li, ui[k]);
                ai = vfmsq_n_f32(vfmsq_n_f32(ai, lr, ui[k]), li, ur[k]);
            }
            vst1q_f32(ccr + r, ar);
            vst1q_f32(cci + r, ai);
        }
#endif
        for (; r < r1; ++r) {
            float vr = ccr[r], vi = cci[r];
            for (int k = 0; k < kb; ++k) {
                const float lr = Lr[k][r], li = Li[k][r];
                vr -= (lr * ur[k] - li * ui[k]);
                vi -= (lr * ui[k] + li * ur[k]);
            }
            ccr[r] = vr;
            cci[r] = vi;
        }
    }
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    float *Pr, *Pi;
    size_t ld;
    int m, n, k_min;
    int *ipiv;
    int guard_fail;
    float cur_inv_r, cur_inv_i;
    float cur_ur[8], cur_ui[8];
    float local_max[ZSME_ALL_TEAM_MAX];
    int local_piv[ZSME_ALL_TEAM_MAX];
    unsigned char local_nf[ZSME_ALL_TEAM_MAX];
    zsme_team_barrier_t bar;
} cgetrf_leaf_team_ctx_t;

static void cgetrf_leaf_team_worker(int tid, int nthreads, void *opaque) {
    cgetrf_leaf_team_ctx_t *ctx = (cgetrf_leaf_team_ctx_t *)opaque;
    float *Pr = ctx->Pr, *Pi = ctx->Pi;
    const size_t ld = ctx->ld;
    const int m = ctx->m, n = ctx->n, k_min = ctx->k_min;
    int *ipiv = ctx->ipiv;

    const int r0 = (tid == 0) ? 0 : (((m * tid) / nthreads) & ~3);
    const int r1 = (tid == nthreads - 1) ? m : (((m * (tid + 1)) / nthreads) & ~3);
    int local_sense = 0;

    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = z_min_int(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        for (int j = jb0; j < jb_end; ++j) {
            const float *cjr = Pr + (size_t)j * ld;
            const float *cji = Pi + (size_t)j * ld;
            const int sr = (r0 > j) ? r0 : j;
            bool nf = false;
            c_icamax_planar_range(cjr, cji, sr, r1, &ctx->local_max[tid], &ctx->local_piv[tid], &nf);
            ctx->local_nf[tid] = nf ? 1u : 0u;

            zsme_team_barrier_wait_n(&ctx->bar, &local_sense, nthreads);

            if (tid == 0) {
                bool any_nf = false;
                for (int t = 0; t < nthreads; ++t) {
                    if (ctx->local_nf[t]) any_nf = true;
                }
                if (any_nf) {
                    ctx->guard_fail = 1;
                } else {
                    int piv = j;
                    float max_abs = fabsf(cjr[j]) + fabsf(cji[j]);
                    for (int t = 0; t < nthreads; ++t) {
                        if (ctx->local_piv[t] >= 0 && ctx->local_max[t] > max_abs) {
                            max_abs = ctx->local_max[t];
                            piv = ctx->local_piv[t];
                        }
                    }
                    ipiv[j] = piv;
                    if (piv != j) {
                        for (int c = jb0; c < jb_end; ++c) {
                            float *rc = Pr + (size_t)c * ld;
                            float *ic = Pi + (size_t)c * ld;
                            const float tr = rc[j]; rc[j] = rc[piv]; rc[piv] = tr;
                            const float ti = ic[j]; ic[j] = ic[piv]; ic[piv] = ti;
                        }
                    }
                    const float dr = Pr[(size_t)j * ld + (size_t)j];
                    const float di = Pi[(size_t)j * ld + (size_t)j];
                    const float pmag = hypotf(dr, di);
                    if (!isfinite(dr) || !isfinite(di) || !isfinite(pmag) ||
                        pmag < ZFP32_PIV_MIN || pmag > ZFP32_PIV_MAX) {
                        ctx->guard_fail = 1;
                    } else {
                        const ozaki_complex64_t inv = z_div(
                            (ozaki_complex64_t){1.0, 0.0},
                            (ozaki_complex64_t){(double)dr, (double)di});
                        ctx->cur_inv_r = (float)inv.re;
                        ctx->cur_inv_i = (float)inv.im;
                        if (!isfinite(ctx->cur_inv_r) || !isfinite(ctx->cur_inv_i)) {
                            ctx->guard_fail = 1;
                        } else {
                            for (int c = j + 1; c < jb_end; ++c) {
                                ctx->cur_ur[c - (j + 1)] = Pr[(size_t)c * ld + (size_t)j];
                                ctx->cur_ui[c - (j + 1)] = Pi[(size_t)c * ld + (size_t)j];
                            }
                        }
                    }
                }
            }

            zsme_team_barrier_wait_n(&ctx->bar, &local_sense, nthreads);
            if (ctx->guard_fail) return;

            if (j + 1 < m) {
                const int ur0 = (r0 > j + 1) ? r0 : (j + 1);
                cgetrf_planar_scale_and_rank1_rows(
                    Pr, Pi, ld, j, jb_end,
                    ctx->cur_inv_r, ctx->cur_inv_i,
                    ctx->cur_ur, ctx->cur_ui, ur0, r1);
            }
            /* No per-column trailing barrier needed for j < jb_end - 1: on j + 1 each thread's
             * c_icamax_planar_range reads strictly its own disjoint [max(r0, j+1), r1) slice
             * written above, and tid==0 reads cjr[j+1] only AFTER Barrier 1 of j+1! */
        }
        /* Single barrier after the 8-col mini-panel ensures all threads' L writes finish before
         * right-column TRSM reads L[jb0..jb_end-1, jb0..jb_end-1]. */
        zsme_team_barrier_wait_n(&ctx->bar, &local_sense, nthreads);

        if (jb0 > 0) {
            const int lc0 = (jb0 * tid) / nthreads;
            const int lc1 = (jb0 * (tid + 1)) / nthreads;
            for (int c = lc0; c < lc1; ++c) {
                float *rc = Pr + (size_t)c * ld;
                float *ic = Pi + (size_t)c * ld;
                for (int j = jb0; j < jb_end; ++j) {
                    const int piv = ipiv[j];
                    if (piv != j) {
                        const float tr = rc[j]; rc[j] = rc[piv]; rc[piv] = tr;
                        const float ti = ic[j]; ic[j] = ic[piv]; ic[piv] = ti;
                    }
                }
            }
        }
        const int n_right = n - jb_end;
        if (n_right > 0) {
            const int rc0 = jb_end + (n_right * tid) / nthreads;
            const int rc1 = jb_end + (n_right * (tid + 1)) / nthreads;
            for (int c = rc0; c < rc1; ++c) {
                float *rc = Pr + (size_t)c * ld;
                float *ic = Pi + (size_t)c * ld;
                for (int j = jb0; j < jb_end; ++j) {
                    const int piv = ipiv[j];
                    if (piv != j) {
                        const float tr = rc[j]; rc[j] = rc[piv]; rc[piv] = tr;
                        const float ti = ic[j]; ic[j] = ic[piv]; ic[piv] = ti;
                    }
                }
                float *ur = rc + jb0, *ui = ic + jb0;
                for (int k = 0; k < kb; ++k) {
                    const float sr = ur[k], si = ui[k];
                    if (sr == 0.0f && si == 0.0f) continue;
                    const float *lkr = Pr + (size_t)(jb0 + k) * ld + jb0;
                    const float *lki = Pi + (size_t)(jb0 + k) * ld + jb0;
                    for (int i = k + 1; i < kb; ++i) {
                        ur[i] -= (lkr[i] * sr - lki[i] * si);
                        ui[i] -= (lkr[i] * si + lki[i] * sr);
                    }
                }
            }
        }

        zsme_team_barrier_wait_n(&ctx->bar, &local_sense, nthreads);

        if (n_right > 0 && jb_end < m) {
            const int tr0 = (r0 > jb_end) ? r0 : jb_end;
            cgetrf_planar_leaf_update_rows(Pr, Pi, ld, jb0, kb, jb_end, n, tr0, r1);
            zsme_team_barrier_wait_n(&ctx->bar, &local_sense, nthreads);
        }
    }
}
#endif

static int cgetrf_planar_leaf_fp32(
    int m, int n, float *Pr, float *Pi, size_t ld, int *ipiv) {
    const int k_min = z_min_int(m, n);
#if OZAKI_ZSME_HAVE_GCD_NEON
    if (m >= 1024 && k_min >= 8) {
        int sme = 0, neon = 0;
        ozaki_cpu_sme_neon_get_config(NULL, &sme, &neon);
        const int total_workers = sme + neon;
        int panel_cap = ZSME_PANEL_TEAM_MAX;
        const char *env_pt = getenv("OZAKI_ZPANEL_TEAM");
        if (env_pt && env_pt[0] != '\0') {
            char *endp = NULL;
            long v = strtol(env_pt, &endp, 10);
            if (endp && *endp == '\0' && v >= 1 && v <= ZSME_ALL_TEAM_MAX) {
                panel_cap = (int)v;
            }
        }
        const int team_n = z_min_int(panel_cap, total_workers > 0 ? total_workers : 1);
        if (team_n >= 2) {
            cgetrf_leaf_team_ctx_t ctx;
            memset(&ctx, 0, sizeof(ctx));
            ctx.Pr = Pr; ctx.Pi = Pi; ctx.ld = ld;
            ctx.m = m; ctx.n = n; ctx.k_min = k_min;
            ctx.ipiv = ipiv;
            zsme_team_barrier_init(&ctx.bar, team_n);
            if (ozaki_sme_run_team(team_n, cgetrf_leaf_team_worker, &ctx) == 0) {
                return ctx.guard_fail;
            }
        }
    }
#endif

    for (int jb0 = 0; jb0 < k_min; jb0 += 8) {
        const int kb = z_min_int(8, k_min - jb0);
        const int jb_end = jb0 + kb;

        for (int j = jb0; j < jb_end; ++j) {
            float *cjr = Pr + (size_t)j * ld;
            float *cji = Pi + (size_t)j * ld;
            float max_abs = 0.0f;
            int piv = j;
            bool nf = false;
            c_icamax_planar_range(cjr, cji, j, m, &max_abs, &piv, &nf);
            if (nf) return 1;
            ipiv[j] = piv;
            if (piv != j) {
                for (int c = jb0; c < jb_end; ++c) {
                    float *rc = Pr + (size_t)c * ld;
                    float *ic = Pi + (size_t)c * ld;
                    const float tr = rc[j]; rc[j] = rc[piv]; rc[piv] = tr;
                    const float ti = ic[j]; ic[j] = ic[piv]; ic[piv] = ti;
                }
            }
            const float dr = cjr[j], di = cji[j];
            const float pmag = hypotf(dr, di);
            if (!isfinite(dr) || !isfinite(di) || !isfinite(pmag) ||
                pmag < ZFP32_PIV_MIN || pmag > ZFP32_PIV_MAX) {
                return 1;
            }
            if (j + 1 >= m) continue;
            const ozaki_complex64_t inv = z_div(
                (ozaki_complex64_t){1.0, 0.0},
                (ozaki_complex64_t){(double)dr, (double)di});
            const float inv_r = (float)inv.re, inv_i = (float)inv.im;
            if (!isfinite(inv_r) || !isfinite(inv_i)) return 1;
            float ur_row[8], ui_row[8];
            for (int c = j + 1; c < jb_end; ++c) {
                ur_row[c - (j + 1)] = Pr[(size_t)c * ld + (size_t)j];
                ui_row[c - (j + 1)] = Pi[(size_t)c * ld + (size_t)j];
            }
            cgetrf_planar_scale_and_rank1_rows(
                Pr, Pi, ld, j, jb_end, inv_r, inv_i, ur_row, ui_row, j + 1, m);
        }

        for (int c = 0; c < jb0; ++c) {
            float *rc = Pr + (size_t)c * ld;
            float *ic = Pi + (size_t)c * ld;
            for (int j = jb0; j < jb_end; ++j) {
                const int piv = ipiv[j];
                if (piv != j) {
                    const float tr = rc[j]; rc[j] = rc[piv]; rc[piv] = tr;
                    const float ti = ic[j]; ic[j] = ic[piv]; ic[piv] = ti;
                }
            }
        }
        const int n_right = n - jb_end;
        if (n_right > 0) {
            for (int c = jb_end; c < n; ++c) {
                float *rc = Pr + (size_t)c * ld;
                float *ic = Pi + (size_t)c * ld;
                for (int j = jb0; j < jb_end; ++j) {
                    const int piv = ipiv[j];
                    if (piv != j) {
                        const float tr = rc[j]; rc[j] = rc[piv]; rc[piv] = tr;
                        const float ti = ic[j]; ic[j] = ic[piv]; ic[piv] = ti;
                    }
                }
                float *ur = rc + jb0, *ui = ic + jb0;
                for (int k = 0; k < kb; ++k) {
                    const float sr = ur[k], si = ui[k];
                    if (sr == 0.0f && si == 0.0f) continue;
                    const float *lkr = Pr + (size_t)(jb0 + k) * ld + jb0;
                    const float *lki = Pi + (size_t)(jb0 + k) * ld + jb0;
                    for (int i = k + 1; i < kb; ++i) {
                        ur[i] -= (lkr[i] * sr - lki[i] * si);
                        ui[i] -= (lkr[i] * si + lki[i] * sr);
                    }
                }
            }
            const int m_rem = m - jb_end;
            if (m_rem > 0) {
#if OZAKI_ZSME_HAVE_GCD_NEON
                if (m_rem >= 1024 && n_right >= 4) {
                    const size_t r_chunk = 512u;
                    const size_t nchunks = ((size_t)m_rem + r_chunk - 1u) / r_chunk;
                    ozaki_cpu_dispatch_apply(nchunks, ^(size_t ch) {
                        const int r0 = jb_end + (int)(ch * r_chunk);
                        const int r1 = z_min_int(r0 + (int)r_chunk, m);
                        cgetrf_planar_leaf_update_rows(Pr, Pi, ld, jb0, kb, jb_end, n, r0, r1);
                    });
                } else
#endif
                {
                    cgetrf_planar_leaf_update_rows(Pr, Pi, ld, jb0, kb, jb_end, n, jb_end, m);
                }
            }
        }
    }
    return 0;
}

static inline int zfp32_panel_leaf_size(void) {
    const char *env = getenv("OZAKI_ZFP32_PANEL_LEAF");
    if (env && env[0] >= '1' && env[0] <= '9') {
        char *endp = NULL;
        long v = strtol(env, &endp, 10);
        if (endp && *endp == '\0' && v >= 32 && v <= 128) {
            return (int)((v + 7) & ~7L);
        }
    }
    return ZFP32_GETRF_PANEL_BLOCK;
}

static int cgetrf_planar_rec(
    int m, int n, float *Pr, float *Pi, int pld, int *ipiv) {
    const int leaf_blk = zfp32_panel_leaf_size();
    const int k_min = z_min_int(m, n);
    if (k_min <= leaf_blk) {
        return cgetrf_planar_leaf_fp32(m, n, Pr, Pi, (size_t)pld, ipiv);
    }
    const int n1 = z_split_half_aligned(k_min, leaf_blk);
    const int n2 = n - n1;
    int rc = cgetrf_planar_rec(m, n1, Pr, Pi, pld, ipiv);
    if (rc != 0) return rc;

    float *Pr_right = Pr + (size_t)n1 * (size_t)pld;
    float *Pi_right = Pi + (size_t)n1 * (size_t)pld;
    c_laswp_planar(n2, Pr_right, Pi_right, (size_t)pld, 0, n1, ipiv);
    if (ctrsm_left_lower_unit_planar_rec(n1, n2, Pr, Pi, pld, Pr_right, Pi_right, pld) != 0) {
        return 1;
    }

    const int m2 = m - n1;
    if (m2 > 0) {
        if (cgemm_sub_planar_fp32(
                OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, false,
                m2, n2, n1,
                Pr + n1, Pi + n1, pld,
                Pr_right, Pi_right, pld,
                Pr_right + n1, Pi_right + n1, pld) != 0) {
            return 1;
        }
    }

    rc = cgetrf_planar_rec(m2, n2, Pr_right + n1, Pi_right + n1, pld, ipiv + n1);
    if (rc != 0) return rc;

    const int k2 = z_min_int(m2, n2);
    for (int i = 0; i < k2; ++i) {
        ipiv[n1 + i] += n1;
    }
    c_laswp_planar(n1, Pr, Pi, (size_t)pld, n1, n1 + k2, ipiv);
    return 0;
}

int ozaki_sme_neon_zgetrf_panel_fp32_guarded(
    int m, int n, ozaki_complex64_t *A, int lda, int *ipiv) {
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    const int k_min = z_min_int(m, n);
    size_t span, pivot_bytes;
    if (!z_matrix_span(A, m, n, lda, &span) ||
        !z_pivots_valid(ipiv, k_min, &pivot_bytes) ||
        z_ranges_overlap(A, span, ipiv, pivot_bytes)) {
        return -1;
    }

    /* Pass 1: O(1) 64-sample exponent estimate + acquire planar FP32 scratch + fused 1-pass
     * exact FP64 finiteness/range scan & scaled pack (halves FP64 DRAM reads during GPU overlap!). */
    int exp_est = 0;
    bool have_est = false;
    if (!zfp32_sample_rect_exp(m, n, A, (size_t)lda, ZFP32_MAX_EXP_ABS, &exp_est, &have_est)) {
        return 1;
    }

    const size_t pld = zfp32_conflict_free_ld(m);
    if ((size_t)n > SIZE_MAX / (2u * pld)) return 1;
    const size_t plane_elems = pld * (size_t)n;
    bool borrowed = false;
    float *scratch = z_acquire_fp32_panel_scratch(2u * plane_elems, &borrowed);
    if (!scratch) return 1;

    float *Pr = scratch;
    float *Pi = scratch + plane_elems;
    const double scale_down_est = ldexp(1.0, -exp_est);
    double max_abs = 0.0, min_nz = 1.7976931348623157e+308;
    const bool fin_ok = zfp32_scan_and_pack_rect_fp64(
        m, n, A, lda, scale_down_est, Pr, Pi, pld, &max_abs, &min_nz);
    if (!fin_ok || max_abs == 0.0 || !isfinite(max_abs) || !(min_nz > 0.0) || min_nz > max_abs) {
        z_release_fp32_panel_scratch(scratch, borrowed);
        return 1;
    }

    int exp_max = 0, exp_min = 0;
    (void)frexp(max_abs, &exp_max);
    (void)frexp(min_nz, &exp_min);
    if (exp_max < -ZFP32_MAX_EXP_ABS || exp_max > ZFP32_MAX_EXP_ABS ||
        exp_max - exp_min > ZFP32_MAX_RANGE_BITS) {
        z_release_fp32_panel_scratch(scratch, borrowed);
        return 1;
    }

    int exp_used = exp_est;
    if (!have_est || exp_max - exp_est > 16 || exp_est - exp_max > 16) {
        const double scale_down_exact = ldexp(1.0, -exp_max);
        if (!isfinite(scale_down_exact) || scale_down_exact <= 0.0) {
            z_release_fp32_panel_scratch(scratch, borrowed);
            return 1;
        }
        zfp32_pack_rect_to_planar(m, n, A, lda, scale_down_exact, Pr, Pi, pld);
        exp_used = exp_max;
    }
    const double scale_up = ldexp(1.0, exp_used);
    if (!isfinite(scale_up) || scale_up <= 0.0) {
        z_release_fp32_panel_scratch(scratch, borrowed);
        return 1;
    }

    int stack_ipiv[2048];
    int *ipiv_tmp = (k_min <= 2048) ? stack_ipiv : (int *)malloc((size_t)k_min * sizeof(int));
    if (!ipiv_tmp) {
        z_release_fp32_panel_scratch(scratch, borrowed);
        return 1;
    }

    /* Pass 3: Recursive planar FP32 complex LU with leaf pivot/growth/non-finite guards. */
    int rc = cgetrf_planar_rec(m, n, Pr, Pi, (int)pld, ipiv_tmp);

    /* Pass 4: Pre-write full-panel finite & U-growth validation BEFORE touching caller A/ipiv. */
    if (rc == 0) {
        if (!zfp32_check_planar(m, n, Pr, Pi, pld, false, true, false, ZFP32_OUT_MAX)) {
            rc = 1;
        }
    }

    if (rc == 0) {
        memcpy(ipiv, ipiv_tmp, (size_t)k_min * sizeof(int));
        zfp32_unpack_planar_to_fp64(m, n, Pr, Pi, pld, scale_up, true, false, A, lda);
    }

    if (ipiv_tmp != stack_ipiv) free(ipiv_tmp);
    z_release_fp32_panel_scratch(scratch, borrowed);
    return (rc == 0) ? 0 : 1;
}


/* ============================================================================
 * Wave 1b: Guarded Planar FP32 Complex Cholesky Primitives
 *   - ozaki_sme_neon_ztrsm_right_lower_conjtrans_fp32_guarded
 *   - ozaki_sme_neon_zpotrf_lower_fp32_guarded
 *   - ozaki_sme_neon_zherk_lower_fp32_guarded
 * Strictly preserve strict upper triangle bit-for-bit & Im(diag) == 0.0!
 * ============================================================================ */

/* Planar float32x4_t leaf for X * L^H = B where (Lr, Li) hold UNCONJUGATED lower L. */
static void ctrsm_right_lower_conjtrans_planar_leaf_range(
    size_t m_sz, int n, size_t t0, size_t t1,
    const float *diag_r, const float *diag_i,
    const float *lp_r, const float *lp_i,
    float *Br, float *Bi, size_t ldb_sz) {
    const size_t r_tile = 32u;
    const size_t n_sz = (size_t)n;
    float tr[ZFP32_RIGHT_TRSM_BLOCK][32];
    float ti[ZFP32_RIGHT_TRSM_BLOCK][32];

    for (size_t t = t0; t < t1; ++t) {
        const size_t r0 = t * r_tile;
        const size_t len = (r0 + r_tile <= m_sz) ? r_tile : (m_sz - r0);
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(tr[j], Br + j * ldb_sz + r0, len * sizeof(float));
            memcpy(ti[j], Bi + j * ldb_sz + r0, len * sizeof(float));
        }
        for (int k = 0; k < n; ++k) {
            /* Divide by conj(L(k,k)) = (dr, -di) using FP64-exact pre-inverted reciprocal. */
            const float dr = diag_r[k], di = diag_i[k];
            float *kr = tr[k], *ki = ti[k];
            if (di == 0.0f) {
                const float inv = (float)(1.0 / (double)dr);
                size_t r = 0;
#if OZAKI_ZSME_HAVE_GCD_NEON
                const float32x4_t vinv = vdupq_n_f32(inv);
                for (; r + 3u < len; r += 4u) {
                    vst1q_f32(kr + r, vmulq_f32(vld1q_f32(kr + r), vinv));
                    vst1q_f32(ki + r, vmulq_f32(vld1q_f32(ki + r), vinv));
                }
#endif
                for (; r < len; ++r) { kr[r] *= inv; ki[r] *= inv; }
            } else {
                const ozaki_complex64_t inv = z_div(
                    (ozaki_complex64_t){1.0, 0.0},
                    (ozaki_complex64_t){(double)dr, -(double)di});
                const float ir = (float)inv.re, ii = (float)inv.im;
                size_t r = 0;
#if OZAKI_ZSME_HAVE_GCD_NEON
                const float32x4_t vir = vdupq_n_f32(ir);
                const float32x4_t vii = vdupq_n_f32(ii);
                for (; r + 3u < len; r += 4u) {
                    const float32x4_t xr = vld1q_f32(kr + r);
                    const float32x4_t xi = vld1q_f32(ki + r);
                    vst1q_f32(kr + r, vfmsq_f32(vmulq_f32(xr, vir), xi, vii));
                    vst1q_f32(ki + r, vfmaq_f32(vmulq_f32(xr, vii), xi, vir));
                }
#endif
                for (; r < len; ++r) {
                    const float xr = kr[r], xi = ki[r];
                    kr[r] = xr * ir - xi * ii;
                    ki[r] = xr * ii + xi * ir;
                }
            }

            const float *lkr = lp_r + (size_t)k * n_sz;
            const float *lki = lp_i + (size_t)k * n_sz;
            for (int j = k + 1; j < n; ++j) {
                const float sr = lkr[j], si = lki[j];
                if (sr == 0.0f && si == 0.0f) continue;
                float *jr = tr[j], *ji = ti[j];
                size_t r = 0;
#if OZAKI_ZSME_HAVE_GCD_NEON
                const float32x4_t vsr = vdupq_n_f32(sr);
                const float32x4_t vsi = vdupq_n_f32(si);
                for (; r + 3u < len; r += 4u) {
                    const float32x4_t vkr = vld1q_f32(kr + r);
                    const float32x4_t vki = vld1q_f32(ki + r);
                    float32x4_t vjr = vld1q_f32(jr + r);
                    float32x4_t vji = vld1q_f32(ji + r);
                    /* Subtract (vkr + i vki) * (sr - i si) = (vkr*sr + vki*si) + i (vki*sr - vkr*si) */
                    vjr = vfmsq_f32(vfmsq_f32(vjr, vkr, vsr), vki, vsi);
                    vji = vfmaq_f32(vfmsq_f32(vji, vki, vsr), vkr, vsi);
                    vst1q_f32(jr + r, vjr);
                    vst1q_f32(ji + r, vji);
                }
#endif
                for (; r < len; ++r) {
                    const float xr = kr[r], xi = ki[r];
                    jr[r] -= (xr * sr + xi * si);
                    ji[r] -= (xi * sr - xr * si);
                }
            }
        }
        for (size_t j = 0; j < n_sz; ++j) {
            memcpy(Br + j * ldb_sz + r0, tr[j], len * sizeof(float));
            memcpy(Bi + j * ldb_sz + r0, ti[j], len * sizeof(float));
        }
    }
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    size_t m_sz, ntiles, ldb_sz;
    int n;
    const float *diag_r, *diag_i, *lp_r, *lp_i;
    float *Br, *Bi;
} ctrsm_rl_leaf_ctx_t;

static void ctrsm_rl_leaf_worker(int tid, int nthreads, void *opaque) {
    const ctrsm_rl_leaf_ctx_t *ctx = (const ctrsm_rl_leaf_ctx_t *)opaque;
    const size_t t0 = (ctx->ntiles * (size_t)tid) / (size_t)nthreads;
    const size_t t1 = (ctx->ntiles * (size_t)(tid + 1)) / (size_t)nthreads;
    if (t0 < t1) {
        ctrsm_right_lower_conjtrans_planar_leaf_range(
            ctx->m_sz, ctx->n, t0, t1,
            ctx->diag_r, ctx->diag_i, ctx->lp_r, ctx->lp_i,
            ctx->Br, ctx->Bi, ctx->ldb_sz);
    }
}
#endif

static int ctrsm_right_lower_conjtrans_planar_leaf(
    int m, int n, const float *Lr, const float *Li, int ldl,
    float *Br, float *Bi, int ldb) {
    float diag_r[ZFP32_RIGHT_TRSM_BLOCK], diag_i[ZFP32_RIGHT_TRSM_BLOCK];
    float lp_r[ZFP32_RIGHT_TRSM_BLOCK * ZFP32_RIGHT_TRSM_BLOCK];
    float lp_i[ZFP32_RIGHT_TRSM_BLOCK * ZFP32_RIGHT_TRSM_BLOCK];
    for (int k = 0; k < n; ++k) {
        const float *lkr = Lr + (size_t)k * (size_t)ldl;
        const float *lki = Li + (size_t)k * (size_t)ldl;
        const float dr = lkr[k], di = lki[k];
        const float dmag = hypotf(dr, di);
        if (!isfinite(dr) || !isfinite(di) || !isfinite(dmag) ||
            dmag < ZFP32_PIV_MIN || dmag > ZFP32_PIV_MAX) {
            return 1;
        }
        diag_r[k] = dr;
        diag_i[k] = di;
        float *dst_r = lp_r + (size_t)k * (size_t)n;
        float *dst_i = lp_i + (size_t)k * (size_t)n;
        for (int j = k + 1; j < n; ++j) {
            dst_r[j] = lkr[j];
            dst_i[j] = lki[j];
        }
    }
    const size_t m_sz = (size_t)m, ldb_sz = (size_t)ldb;
    const size_t ntiles = (m_sz + 31u) / 32u;
#if OZAKI_ZSME_HAVE_GCD_NEON
    if (m >= 256 && ntiles > 4u) {
        ctrsm_rl_leaf_ctx_t ctx = {m_sz, ntiles, ldb_sz, n, diag_r, diag_i, lp_r, lp_i, Br, Bi};
        if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, ctrsm_rl_leaf_worker, &ctx) == 0) return 0;
        const int nt = z_min_int(8, (int)((ntiles + 3u) / 4u));
        ctrsm_rl_leaf_ctx_t *ctx_p = &ctx;
        ozaki_cpu_dispatch_apply((size_t)nt, ^(size_t t) {
            ctrsm_rl_leaf_worker((int)t, nt, ctx_p);
        });
        return 0;
    }
#endif
    ctrsm_right_lower_conjtrans_planar_leaf_range(
        m_sz, n, 0u, ntiles, diag_r, diag_i, lp_r, lp_i, Br, Bi, ldb_sz);
    return 0;
}

static int ctrsm_right_lower_conjtrans_planar_rec(
    int m, int n, const float *Lr, const float *Li, int ldl,
    float *Br, float *Bi, int ldb) {
    if (n <= ZFP32_RIGHT_TRSM_BLOCK) {
        return ctrsm_right_lower_conjtrans_planar_leaf(m, n, Lr, Li, ldl, Br, Bi, ldb);
    }
    const int n1 = z_split_half_aligned(n, ZFP32_RIGHT_TRSM_BLOCK);
    const int n2 = n - n1;
    int rc = ctrsm_right_lower_conjtrans_planar_rec(m, n1, Lr, Li, ldl, Br, Bi, ldb);
    if (rc != 0) return rc;

    float *B2r = Br + (size_t)n1 * (size_t)ldb;
    float *B2i = Bi + (size_t)n1 * (size_t)ldb;
    if (cgemm_sub_planar_fp32(
            OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, true /* conj_b */,
            m, n2, n1,
            Br, Bi, ldb,
            Lr + n1, Li + n1, ldl,
            B2r, B2i, ldb) != 0) {
        return 1;
    }
    const size_t loff = (size_t)n1 * (size_t)ldl + (size_t)n1;
    return ctrsm_right_lower_conjtrans_planar_rec(
        m, n2, Lr + loff, Li + loff, ldl, B2r, B2i, ldb);
}

static void zfp32_pack_lower_to_planar(
    int n, const ozaki_complex64_t *A, int lda, double scale_down,
    float *Lr, float *Li, size_t pld) {
    const size_t lda_sz = (size_t)lda;
    for (int j = 0; j < n; ++j) {
        const ozaki_complex64_t *sc = A + (size_t)j * lda_sz;
        float *dr = Lr + (size_t)j * pld;
        float *di = Li + (size_t)j * pld;
        if (j > 0) {
            memset(dr, 0, (size_t)j * sizeof(float));
            memset(di, 0, (size_t)j * sizeof(float));
        }
        int i = j;
#if OZAKI_ZSME_HAVE_GCD_NEON
        const float64x2_t vsc = vdupq_n_f64(scale_down);
        for (; i + 3 < n; i += 4) {
            const float64x2x2_t z0 = vld2q_f64((const double *)(sc + i));
            const float64x2x2_t z1 = vld2q_f64((const double *)(sc + i + 2));
            vst1q_f32(dr + i, vcombine_f32(vcvt_f32_f64(vmulq_f64(z0.val[0], vsc)),
                                           vcvt_f32_f64(vmulq_f64(z1.val[0], vsc))));
            vst1q_f32(di + i, vcombine_f32(vcvt_f32_f64(vmulq_f64(z0.val[1], vsc)),
                                           vcvt_f32_f64(vmulq_f64(z1.val[1], vsc))));
        }
#endif
        for (; i < n; ++i) {
            dr[i] = (float)(sc[i].re * scale_down);
            di[i] = (float)(sc[i].im * scale_down);
        }
    }
}

/* ============================================================================
 * Fast Planar FP32 Triangular Inversion (ctrtri) &
 *   Blocked Triangular SME X = B * W^H inside FP32 Right-TRSM
 * ============================================================================ */

typedef struct {
    float *dr;
    float *di;
    const float *sr;
    const float *si;
    size_t ldb_p;
    size_t col_bytes;
    int bq;
} ZFp32CopyPlanarCtx;

static void zfp32_copy_planar_worker(int tid, int nthreads, void *opaque) {
    const ZFp32CopyPlanarCtx *c = (const ZFp32CopyPlanarCtx *)opaque;
    const int j0 = (c->bq * tid) / nthreads;
    const int j1 = (c->bq * (tid + 1)) / nthreads;
    for (int j = j0; j < j1; ++j) {
        const size_t off = (size_t)j * c->ldb_p;
        memcpy(c->dr + off, c->sr + off, c->col_bytes);
        memcpy(c->di + off, c->si + off, c->col_bytes);
    }
}

static void zfp32_copy_planar_cols(
    int m, int bq, float *dr, float *di, const float *sr, const float *si, size_t ldb_p) {
    if (m <= 0 || bq <= 0) return;
    if ((size_t)m * (size_t)bq >= 131072u && bq >= 16) {
        ZFp32CopyPlanarCtx ctx = {
            dr, di, sr, si, ldb_p, (size_t)m * sizeof(float), bq
        };
        if (ozaki_sme_run_team(18, zfp32_copy_planar_worker, &ctx) == 0) {
            return;
        }
    }
    const size_t copy_bytes = ldb_p * (size_t)bq * sizeof(float);
    memcpy(dr, sr, copy_bytes);
    memcpy(di, si, copy_bytes);
}

static int ctrtri_lower_planar_leaf(
    int n, bool unit_diag,
    const float *Lr, const float *Li, size_t ldl,
    float *Wr, float *Wi, size_t ldw) {
    if (!unit_diag) {
        for (int j = 0; j < n; ++j) {
            const float dr = Lr[(size_t)j * ldl + (size_t)j];
            const float di = Li[(size_t)j * ldl + (size_t)j];
            const float mag = hypotf(dr, di);
            if (!isfinite(dr) || !isfinite(di) || !isfinite(mag) ||
                mag < ZFP32_PIV_MIN || mag > ZFP32_PIV_MAX) {
                return 1;
            }
        }
    }
    for (int j = 0; j < n; ++j) {
        float *wjr = Wr + (size_t)j * ldw;
        float *wji = Wi + (size_t)j * ldw;
        memset(wjr, 0, (size_t)n * sizeof(float));
        memset(wji, 0, (size_t)n * sizeof(float));
        if (unit_diag) {
            wjr[j] = 1.0f;
            wji[j] = 0.0f;
        } else {
            const float dr = Lr[(size_t)j * ldl + (size_t)j];
            const float di = Li[(size_t)j * ldl + (size_t)j];
            if (di == 0.0f) {
                wjr[j] = (float)(1.0 / (double)dr);
                wji[j] = 0.0f;
            } else {
                const ozaki_complex64_t inv = z_div(
                    (ozaki_complex64_t){1.0, 0.0},
                    (ozaki_complex64_t){(double)dr, (double)di});
                wjr[j] = (float)inv.re;
                wji[j] = (float)inv.im;
            }
        }
        for (int k = j; k < n; ++k) {
            if (k > j && !unit_diag) {
                const float dr = Lr[(size_t)k * ldl + (size_t)k];
                const float di = Li[(size_t)k * ldl + (size_t)k];
                if (di == 0.0f) {
                    const float inv = (float)(1.0 / (double)dr);
                    wjr[k] *= inv;
                    wji[k] *= inv;
                } else {
                    const ozaki_complex64_t q = z_div(
                        (ozaki_complex64_t){(double)wjr[k], (double)wji[k]},
                        (ozaki_complex64_t){(double)dr, (double)di});
                    wjr[k] = (float)q.re;
                    wji[k] = (float)q.im;
                }
            }
            const float wr = wjr[k], wi = wji[k];
            if (wr == 0.0f && wi == 0.0f) continue;
            const float *lkr = Lr + (size_t)k * ldl;
            const float *lki = Li + (size_t)k * ldl;
            int i = k + 1;
#if OZAKI_ZSME_HAVE_GCD_NEON
            const float32x4_t vwr = vdupq_n_f32(wr);
            const float32x4_t vwi = vdupq_n_f32(wi);
            for (; i + 3 < n; i += 4) {
                const float32x4_t lr = vld1q_f32(lkr + i);
                const float32x4_t li = vld1q_f32(lki + i);
                vst1q_f32(wjr + i, vfmaq_f32(vfmsq_f32(vld1q_f32(wjr + i), lr, vwr), li, vwi));
                vst1q_f32(wji + i, vfmsq_f32(vfmsq_f32(vld1q_f32(wji + i), lr, vwi), li, vwr));
            }
#endif
            for (; i < n; ++i) {
                const float lr = lkr[i], li = lki[i];
                wjr[i] -= (lr * wr - li * wi);
                wji[i] -= (lr * wi + li * wr);
            }
        }
    }
    return 0;
}

static int ctrtri_lower_planar_rec(
    int n, bool unit_diag,
    const float *Lr, const float *Li, size_t ldl,
    float *Wr, float *Wi, size_t ldw,
    float *Tr, float *Ti, size_t ldt) {
    if (n <= 64) {
        return ctrtri_lower_planar_leaf(n, unit_diag, Lr, Li, ldl, Wr, Wi, ldw);
    }
    const int n1 = z_split_half_aligned(n, 64);
    const int n2 = n - n1;
    for (int c = 0; c < n2; ++c) {
        memset(Wr + (size_t)(n1 + c) * ldw, 0, (size_t)n1 * sizeof(float));
        memset(Wi + (size_t)(n1 + c) * ldw, 0, (size_t)n1 * sizeof(float));
    }
    if (ctrtri_lower_planar_rec(n1, unit_diag, Lr, Li, ldl, Wr, Wi, ldw, Tr, Ti, ldt) != 0) return 1;
    const size_t loff = (size_t)n1 * ldl + (size_t)n1;
    const size_t woff = (size_t)n1 * ldw + (size_t)n1;
    if (ctrtri_lower_planar_rec(n2, unit_diag, Lr + loff, Li + loff, ldl,
                                Wr + woff, Wi + woff, ldw, Tr, Ti, ldt) != 0) return 1;
    /* T = L21 * W11 (n2 x n1) */
    const float *L21r = Lr + (size_t)n1, *L21i = Li + (size_t)n1;
    if (zsolver_fp32_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, n2, n1, n1,
                           1.0f, L21r, (int)ldl, Wr, (int)ldw, 0.0f, Tr, (int)ldt) != 0 ||
        zsolver_fp32_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, n2, n1, n1,
                           -1.0f, L21i, (int)ldl, Wi, (int)ldw, 1.0f, Tr, (int)ldt) != 0 ||
        zsolver_fp32_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, n2, n1, n1,
                           1.0f, L21r, (int)ldl, Wi, (int)ldw, 0.0f, Ti, (int)ldt) != 0 ||
        zsolver_fp32_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, n2, n1, n1,
                           1.0f, L21i, (int)ldl, Wr, (int)ldw, 1.0f, Ti, (int)ldt) != 0) {
        return 1;
    }
    /* W21 = -W22 * T (n2 x n1) */
    const float *W22r = Wr + woff, *W22i = Wi + woff;
    float *W21r = Wr + (size_t)n1, *W21i = Wi + (size_t)n1;
    if (zsolver_fp32_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, n2, n1, n2,
                           -1.0f, W22r, (int)ldw, Tr, (int)ldt, 0.0f, W21r, (int)ldw) != 0 ||
        zsolver_fp32_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, n2, n1, n2,
                           1.0f, W22i, (int)ldw, Ti, (int)ldt, 1.0f, W21r, (int)ldw) != 0 ||
        zsolver_fp32_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, n2, n1, n2,
                           -1.0f, W22r, (int)ldw, Ti, (int)ldt, 0.0f, W21i, (int)ldw) != 0 ||
        zsolver_fp32_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_NO_TRANS, n2, n1, n2,
                           -1.0f, W22i, (int)ldw, Tr, (int)ldt, 1.0f, W21i, (int)ldw) != 0) {
        return 1;
    }
    return 0;
}

static bool ctrtri_planar_lower_inf_norm(
    int n, bool unit_diag, const float *Mr, const float *Mi, size_t ldm, double *out_norm) {
    double stack_r[1024];
    double *rsum = (n <= 1024) ? stack_r : (double *)malloc((size_t)n * sizeof(double));
    if (!rsum) return false;
    for (int i = 0; i < n; ++i) rsum[i] = unit_diag ? 1.0 : 0.0;
    bool ok = true;
    for (int j = 0; j < n && ok; ++j) {
        const float *cr = Mr + (size_t)j * ldm;
        const float *ci = Mi + (size_t)j * ldm;
        const int i0 = unit_diag ? (j + 1) : j;
        for (int i = i0; i < n; ++i) {
            const float re = cr[i], im = ci[i];
            if (!isfinite(re) || !isfinite(im)) { ok = false; break; }
            rsum[i] += hypot((double)re, (double)im);
        }
    }
    double mx = 0.0;
    if (ok) {
        for (int i = 0; i < n; ++i) {
            if (!isfinite(rsum[i])) { ok = false; break; }
            if (rsum[i] > mx) mx = rsum[i];
        }
    }
    if (rsum != stack_r) free(rsum);
    if (!ok || !isfinite(mx)) return false;
    *out_norm = mx;
    return true;
}

static bool zfp32_trsm_trtri_enabled(void) {
    const char *env = getenv("OZAKI_ZFP32_TRSM_TRTRI");
    if (!env || env[0] == '\0') return false;
    return (strcmp(env, "1") == 0 || strcasecmp(env, "on") == 0 || strcasecmp(env, "true") == 0);
}

/* Try fast blocked triangular SME X = B * W^H where W = L^{-1} (strictly guarded ||L||*||W|| <= 1e4).
 * Returns 0 on success (Br, Bi overwritten with X), 1 on guard rejection (Br, Bi UNTOUCHED!). */
static int ctrsm_right_lower_conjtrans_planar_via_trtri(
    int m, int n, const float *Lr, const float *Li, size_t ldl_p,
    float *Br, float *Bi, size_t ldb_p) {
    if (n < 256 || m < 256 || !zfp32_trsm_trtri_enabled()) return 1;
    const size_t ldw = zfp32_conflict_free_ld(n);
    const size_t w_elems = ldw * (size_t)n;
    const int half_n = (n / 2) + 64;
    const size_t ldt_inv = zfp32_conflict_free_ld(half_n);
    const size_t tinv_elems = ldt_inv * (size_t)half_n;
    const int nblocks = (n >= 512) ? 8 : 4;
    const int b_max = (n + nblocks - 1) / nblocks;
    const size_t xtile_elems = ldb_p * (size_t)b_max;
    const size_t total_f = 2u * w_elems + 2u * tinv_elems + 2u * xtile_elems;
    if (total_f > 24u * 1024u * 1024u) return 1; /* cap <= 96 MB */

    bool borrowed = false;
    float *buf = z_acquire_fp32_3m_scratch(total_f, &borrowed);
    if (!buf) return 1;

    float *Wr = buf;
    float *Wi = Wr + w_elems;
    float *Tr = Wi + w_elems;
    float *Ti = Tr + tinv_elems;
    float *Xr = Ti + tinv_elems;
    float *Xi = Xr + xtile_elems;

    double norm_l = 0.0, norm_w = 0.0;
    int rc = 1;
    if (ctrtri_planar_lower_inf_norm(n, false, Lr, Li, ldl_p, &norm_l) && norm_l > 0.0 &&
        ctrtri_lower_planar_rec(n, false, Lr, Li, ldl_p, Wr, Wi, ldw, Tr, Ti, ldt_inv) == 0 &&
        ctrtri_planar_lower_inf_norm(n, false, Wr, Wi, ldw, &norm_w) && norm_w > 0.0 &&
        isfinite(norm_l * norm_w) && (norm_l * norm_w <= 1e4)) {
        rc = 0;
        /* Process column blocks in reverse order q = nblocks-1 .. 0 so B[:, 0:c1] is read-only! */
        for (int q = nblocks - 1; q >= 0 && rc == 0; --q) {
            const int c0 = (n * q) / nblocks;
            const int c1 = (n * (q + 1)) / nblocks;
            const int bq = c1 - c0;
            if (bq <= 0) continue;
            const float *Wqr = Wr + (size_t)c0;
            const float *Wqi = Wi + (size_t)c0;
            /* X_q (m x bq) = B[:, 0:c1] * (W[c0:c1, 0:c1])^H */
            if (zsolver_fp32_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, m, bq, c1,
                                   1.0f, Br, (int)ldb_p, Wqr, (int)ldw, 0.0f, Xr, (int)ldb_p) != 0 ||
                zsolver_fp32_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, m, bq, c1,
                                   1.0f, Bi, (int)ldb_p, Wqi, (int)ldw, 1.0f, Xr, (int)ldb_p) != 0 ||
                zsolver_fp32_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, m, bq, c1,
                                   1.0f, Bi, (int)ldb_p, Wqr, (int)ldw, 0.0f, Xi, (int)ldb_p) != 0 ||
                zsolver_fp32_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, m, bq, c1,
                                   -1.0f, Br, (int)ldb_p, Wqi, (int)ldw, 1.0f, Xi, (int)ldb_p) != 0) {
                /* Br/Bi may already be modified if q < nblocks - 1; return -1 to abort FP32 path cleanly. */
                rc = (q == nblocks - 1) ? 1 : -1;
                break;
            }
            zfp32_copy_planar_cols(m, bq, Br + (size_t)c0 * ldb_p, Bi + (size_t)c0 * ldb_p, Xr, Xi, ldb_p);
        }
    }

    z_release_fp32_3m_scratch(buf, borrowed);
    return rc;
}

/* Guarded planar FP32 ZTRTRI for low-s IR (~1.5 ms at n=1024 vs ~14.5 ms FP64!).
 * Returns 0 on success (W written with validated finite inverse and ||L||_inf*||W||_inf <= cond_limit),
 * >0 on guard rejection (caller falls back to FP64 ozaki_sme_neon_ztrtri_lower_guarded), <0 invalid args. */
int ozaki_sme_neon_ztrtri_lower_fp32_guarded(
    int n, int unit_diag,
    const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *W, int ldw,
    double cond_limit,
    double *out_cond_est) {
    if (out_cond_est) *out_cond_est = INFINITY;
    if (n < 0 || !isfinite(cond_limit) || cond_limit < 1.0) return -1;
    if (n == 0) {
        if (out_cond_est) *out_cond_est = 1.0;
        return 0;
    }
    if (!z_matrices_disjoint_colmajor(L, n, n, ldl, W, n, n, ldw)) return -1;

    int exp_used = 0;
    if (unit_diag) {
        /* Scan strict lower triangle only; diagonal is implicit 1.0.
         * Accept any finite matrix with max |L_ij| <= 1e6 (tiny sub-1e-38 entries flush harmlessly vs 1.0 diag). */
        double max_l = 1.0;
        const size_t ldl_sz = (size_t)ldl;
        for (int j = 0; j < n; ++j) {
            const ozaki_complex64_t *col = L + (size_t)j * ldl_sz;
            for (int i = j + 1; i < n; ++i) {
                const double re = col[i].re, im = col[i].im;
                if (!isfinite(re) || !isfinite(im)) return 1;
                const double cm = fmax(fabs(re), fabs(im));
                if (cm > max_l) max_l = cm;
            }
        }
        if (!isfinite(max_l) || max_l > 1e6) return 1;
        exp_used = 0;
    } else {
        double max_l = 0.0, min_l = 1.7976931348623157e+308;
        if (!zfp32_scan_lower_fp64(n, L, ldl, false, &max_l, &min_l)) return 1;
        if (max_l == 0.0 || !isfinite(max_l) || !(min_l > 0.0) || min_l > max_l) return 1;
        int exp_max = 0, exp_min = 0;
        (void)frexp(max_l, &exp_max);
        (void)frexp(min_l, &exp_min);
        if (exp_max < -ZFP32_MAX_EXP_ABS || exp_max > ZFP32_MAX_EXP_ABS ||
            exp_max - exp_min > ZFP32_MAX_RANGE_BITS) {
            return 1;
        }
        exp_used = exp_max;
    }
    /* L_s = 2^{-e} L => W_s = L_s^{-1} = 2^{+e} L^{-1} => W = 2^{-e} W_s */
    const double scale_down = ldexp(1.0, -exp_used);
    const double scale_up_w = ldexp(1.0, -exp_used);
    if (!isfinite(scale_down) || scale_down <= 0.0 || !isfinite(scale_up_w) || scale_up_w <= 0.0) {
        return 1;
    }

    const size_t pld = zfp32_conflict_free_ld(n);
    const size_t plane = pld * (size_t)n;
    const int half_n = (n / 2) + 64;
    const size_t ldt = zfp32_conflict_free_ld(half_n);
    const size_t t_elems = ldt * (size_t)half_n;
    if (4u * plane > SIZE_MAX - 2u * t_elems) return 1;

    bool borrowed = false;
    float *scratch = z_acquire_fp32_panel_scratch(4u * plane + 2u * t_elems, &borrowed);
    if (!scratch) return 1;

    float *Lr = scratch;
    float *Li = Lr + plane;
    float *Wr = Li + plane;
    float *Wi = Wr + plane;
    float *Tr = Wi + plane;
    float *Ti = Tr + t_elems;

    if (unit_diag) {
        const size_t ldl_sz = (size_t)ldl;
        for (int j = 0; j < n; ++j) {
            const ozaki_complex64_t *sc = L + (size_t)j * ldl_sz;
            float *dr = Lr + (size_t)j * pld;
            float *di = Li + (size_t)j * pld;
            if (j > 0) {
                memset(dr, 0, (size_t)j * sizeof(float));
                memset(di, 0, (size_t)j * sizeof(float));
            }
            dr[j] = 1.0f;
            di[j] = 0.0f;
            for (int i = j + 1; i < n; ++i) {
                dr[i] = (float)sc[i].re;
                di[i] = (float)sc[i].im;
            }
        }
    } else {
        zfp32_pack_lower_to_planar(n, L, ldl, scale_down, Lr, Li, pld);
    }

    double norm_l = 0.0, norm_w = 0.0;
    int rc = 1;
    if (ctrtri_planar_lower_inf_norm(n, unit_diag != 0, Lr, Li, pld, &norm_l) && norm_l > 0.0 &&
        ctrtri_lower_planar_rec(n, unit_diag != 0, Lr, Li, pld, Wr, Wi, pld, Tr, Ti, ldt) == 0 &&
        zfp32_check_planar(n, n, Wr, Wi, pld, false, false, true, ZFP32_OUT_MAX) &&
        ctrtri_planar_lower_inf_norm(n, false, Wr, Wi, pld, &norm_w) && norm_w > 0.0) {
        const double cond_est = norm_l * norm_w;
        if (out_cond_est) *out_cond_est = cond_est;
        if (isfinite(cond_est) && cond_est > 0.0 && cond_est <= cond_limit) {
            zfp32_unpack_planar_to_fp64(n, n, Wr, Wi, pld, scale_up_w, false, false, W, ldw);
            rc = 0;
        }
    }

    z_release_fp32_panel_scratch(scratch, borrowed);
    return rc;
}

int ozaki_sme_neon_ztrsm_right_lower_conjtrans_fp32_guarded(
    int m, int n, const ozaki_complex64_t *L, int ldl,
    ozaki_complex64_t *B, int ldb) {
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!z_matrices_disjoint_colmajor(L, n, n, ldl, B, m, n, ldb)) return -1;

    /* Pass 1: Scan lower triangle of L, O(1) sample B, acquire scratch, then fused 1-pass scan+pack B. */
    double max_l = 0.0, min_l = 1.7976931348623157e+308;
    if (!zfp32_scan_lower_fp64(n, L, ldl, false /* non-zero diag */, &max_l, &min_l)) return 1;
    if (max_l == 0.0 || !isfinite(max_l) || !(min_l > 0.0) || min_l > max_l) return 1;
    int exp_l_max = 0, exp_l_min = 0;
    (void)frexp(max_l, &exp_l_max);
    (void)frexp(min_l, &exp_l_min);
    if (exp_l_max < -ZFP32_MAX_EXP_ABS || exp_l_max > ZFP32_MAX_EXP_ABS) return 1;
    if (exp_l_max - exp_l_min > ZFP32_MAX_RANGE_BITS) return 1;

    int exp_b_est = 0;
    bool have_b_est = false;
    if (!zfp32_sample_rect_exp(m, n, B, (size_t)ldb, ZFP32_MAX_EXP_ABS, &exp_b_est, &have_b_est)) {
        return 1;
    }

    const size_t ldl_p = zfp32_conflict_free_ld(n);
    const size_t ldb_p = zfp32_conflict_free_ld(m);
    if ((size_t)n > SIZE_MAX / (2u * ldl_p) || (size_t)n > SIZE_MAX / (2u * ldb_p)) return 1;
    const size_t l_elems = ldl_p * (size_t)n;
    const size_t b_elems = ldb_p * (size_t)n;
    if (2u * l_elems > SIZE_MAX - 2u * b_elems) return 1;

    bool borrowed = false;
    float *scratch = z_acquire_fp32_panel_scratch(2u * l_elems + 2u * b_elems, &borrowed);
    if (!scratch) return 1;

    float *Lr = scratch;
    float *Li = Lr + l_elems;
    float *Br = Li + l_elems;
    float *Bi = Br + b_elems;

    const double scale_down_b_est = ldexp(1.0, -exp_b_est);
    double max_b = 0.0, min_b = 1.7976931348623157e+308;
    const bool b_fin_ok = zfp32_scan_and_pack_rect_fp64(
        m, n, B, ldb, scale_down_b_est, Br, Bi, ldb_p, &max_b, &min_b);
    if (!b_fin_ok || !isfinite(max_b)) {
        z_release_fp32_panel_scratch(scratch, borrowed);
        return 1;
    }
    if (max_b == 0.0) {
        z_release_fp32_panel_scratch(scratch, borrowed);
        return 0; /* B == 0 and L finite non-singular => X == 0 (B already zero!) */
    }
    if (!(min_b > 0.0) || min_b > max_b) {
        z_release_fp32_panel_scratch(scratch, borrowed);
        return 1;
    }

    int exp_b_max = 0, exp_b_min = 0;
    (void)frexp(max_b, &exp_b_max);
    (void)frexp(min_b, &exp_b_min);
    if (exp_b_max < -ZFP32_MAX_EXP_ABS || exp_b_max > ZFP32_MAX_EXP_ABS ||
        exp_b_max - exp_b_min > ZFP32_MAX_RANGE_BITS) {
        z_release_fp32_panel_scratch(scratch, borrowed);
        return 1;
    }

    int exp_b_used = exp_b_est;
    if (!have_b_est || exp_b_max - exp_b_est > 16 || exp_b_est - exp_b_max > 16) {
        const double scale_down_b_exact = ldexp(1.0, -exp_b_max);
        if (!isfinite(scale_down_b_exact) || scale_down_b_exact <= 0.0) {
            z_release_fp32_panel_scratch(scratch, borrowed);
            return 1;
        }
        zfp32_pack_rect_to_planar(m, n, B, ldb, scale_down_b_exact, Br, Bi, ldb_p);
        exp_b_used = exp_b_max;
    }

    const int exp_x = exp_b_used - exp_l_max;
    if (exp_x < -ZFP32_MAX_EXP_ABS || exp_x > ZFP32_MAX_EXP_ABS) {
        z_release_fp32_panel_scratch(scratch, borrowed);
        return 1;
    }

    const double scale_down_l = ldexp(1.0, -exp_l_max);
    const double scale_up_x   = ldexp(1.0, exp_x);
    if (!isfinite(scale_down_l) || scale_down_l <= 0.0 ||
        !isfinite(scale_up_x)   || scale_up_x   <= 0.0) {
        z_release_fp32_panel_scratch(scratch, borrowed);
        return 1;
    }

    zfp32_pack_lower_to_planar(n, L, ldl, scale_down_l, Lr, Li, ldl_p);

    int rc = ctrsm_right_lower_conjtrans_planar_via_trtri(
        m, n, Lr, Li, ldl_p, Br, Bi, ldb_p);
    if (rc > 0) {
        rc = ctrsm_right_lower_conjtrans_planar_rec(
            m, n, Lr, Li, (int)ldl_p, Br, Bi, (int)ldb_p);
    }

    if (rc == 0) {
        if (!zfp32_check_planar(m, n, Br, Bi, ldb_p, false, false, true, ZFP32_OUT_MAX)) {
            rc = 1;
        }
    }
    if (rc == 0) {
        zfp32_unpack_planar_to_fp64(m, n, Br, Bi, ldb_p, scale_up_x, false, false, B, ldb);
    }

    z_release_fp32_panel_scratch(scratch, borrowed);
    return (rc == 0) ? 0 : 1;
}


/* Planar float32x4_t Cholesky leaf (n <= 64). Reads/writes ONLY lower triangle of (Pr, Pi). */
static int cpotrf_lower_planar_leaf_fp32(int n, float *Pr, float *Pi, int pld) {
    float br[ZFP32_POTRF_LEAF][ZFP32_POTRF_LEAF];
    float bi[ZFP32_POTRF_LEAF][ZFP32_POTRF_LEAF];
    const size_t pld_sz = (size_t)pld;
    for (int j = 0; j < n; ++j) {
        memcpy(&br[j][j], Pr + (size_t)j * pld_sz + (size_t)j, (size_t)(n - j) * sizeof(float));
        memcpy(&bi[j][j], Pi + (size_t)j * pld_sz + (size_t)j, (size_t)(n - j) * sizeof(float));
    }

    for (int j = 0; j < n; ++j) {
        const float diag_re = br[j][j];
        if (!isfinite(diag_re) || diag_re < ZFP32_PIV_MIN || diag_re > ZFP32_PIV_MAX) {
            return 1;
        }
        const float ljj = (float)sqrt((double)diag_re);
        if (!isfinite(ljj) || ljj <= 0.0f) return 1;
        br[j][j] = ljj;
        bi[j][j] = 0.0f;

        const float inv = (float)(1.0 / (double)ljj);
        int i = j + 1;
#if OZAKI_ZSME_HAVE_GCD_NEON
        const float32x4_t vinv = vdupq_n_f32(inv);
        for (; i + 3 < n; i += 4) {
            vst1q_f32(&br[j][i], vmulq_f32(vld1q_f32(&br[j][i]), vinv));
            vst1q_f32(&bi[j][i], vmulq_f32(vld1q_f32(&bi[j][i]), vinv));
        }
#endif
        for (; i < n; ++i) {
            br[j][i] *= inv;
            bi[j][i] *= inv;
        }

        const float *ljr = br[j], *lji = bi[j];
        for (int c = j + 1; c < n; ++c) {
            const float sr = ljr[c], si = lji[c];
            if (sr == 0.0f && si == 0.0f) continue;
            float *cr = br[c], *ci = bi[c];
            cr[c] -= (sr * sr + si * si);
            int r = c + 1;
#if OZAKI_ZSME_HAVE_GCD_NEON
            const float32x4_t vsr = vdupq_n_f32(sr);
            const float32x4_t vsi = vdupq_n_f32(si);
            for (; r + 3 < n; r += 4) {
                const float32x4_t lrv = vld1q_f32(ljr + r);
                const float32x4_t liv = vld1q_f32(lji + r);
                float32x4_t crv = vld1q_f32(cr + r);
                float32x4_t civ = vld1q_f32(ci + r);
                crv = vfmsq_f32(vfmsq_f32(crv, lrv, vsr), liv, vsi);
                civ = vfmaq_f32(vfmsq_f32(civ, liv, vsr), lrv, vsi);
                vst1q_f32(cr + r, crv);
                vst1q_f32(ci + r, civ);
            }
#endif
            for (; r < n; ++r) {
                const float lr = ljr[r], li = lji[r];
                cr[r] -= (lr * sr + li * si);
                ci[r] -= (li * sr - lr * si);
            }
        }
    }

    for (int j = 0; j < n; ++j) {
        memcpy(Pr + (size_t)j * pld_sz + (size_t)j, &br[j][j], (size_t)(n - j) * sizeof(float));
        memcpy(Pi + (size_t)j * pld_sz + (size_t)j, &bi[j][j], (size_t)(n - j) * sizeof(float));
    }
    return 0;
}

static int cpotrf_lower_planar_rec(
    int n, float *Pr, float *Pi, int pld, float *W_tmp) {
    if (n <= ZFP32_POTRF_LEAF) {
        return cpotrf_lower_planar_leaf_fp32(n, Pr, Pi, pld);
    }
    const int n1 = z_split_half_aligned(n, ZFP32_POTRF_LEAF);
    const int n2 = n - n1;
    int rc = cpotrf_lower_planar_rec(n1, Pr, Pi, pld, W_tmp);
    if (rc != 0) return rc;

    float *A21r = Pr + n1, *A21i = Pi + n1;
    rc = ctrsm_right_lower_conjtrans_planar_rec(n2, n1, Pr, Pi, pld, A21r, A21i, pld);
    if (rc != 0) return rc;

    /* Private planar scratch A22 -= A21 * A21^H (strict upper of private scratch unused!):
     *   Pr22 -= A21r*A21r^T + A21i*A21i^T
     *   W_tmp = A21i*A21r^T  =>  Pi22_lower -= W_tmp - W_tmp^T, diag(Pi22) = 0 */
    const size_t off22 = (size_t)n1 * (size_t)pld + (size_t)n1;
    float *A22r = Pr + off22, *A22i = Pi + off22;
    const size_t w_ld = zfp32_conflict_free_ld(n2);
    if (zsolver_fp32_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, n2, n2, n1,
                           -1.0f, A21r, pld, A21r, pld, 1.0f, A22r, pld) != 0 ||
        zsolver_fp32_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, n2, n2, n1,
                           -1.0f, A21i, pld, A21i, pld, 1.0f, A22r, pld) != 0 ||
        zsolver_fp32_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, n2, n2, n1,
                           1.0f, A21i, pld, A21r, pld, 0.0f, W_tmp, (int)w_ld) != 0) {
        return 1;
    }
    const size_t pld_sz = (size_t)pld;
    for (int j0 = 0; j0 < n2; j0 += 16) {
        const int j1 = z_min_int(n2, j0 + 16);
        for (int i0 = j0; i0 < n2; i0 += 16) {
            const int i1 = z_min_int(n2, i0 + 16);
            for (int j = j0; j < j1; ++j) {
                float *ci = A22i + (size_t)j * pld_sz;
                const float *wj = W_tmp + (size_t)j * w_ld;
                if (i0 == j0) ci[j] = 0.0f;
                const int istart = (i0 > j + 1) ? i0 : (j + 1);
                for (int i = istart; i < i1; ++i) {
                    ci[i] -= (wj[i] - W_tmp[(size_t)i * w_ld + (size_t)j]);
                }
            }
        }
    }

    return cpotrf_lower_planar_rec(n2, A22r, A22i, pld, W_tmp);
}

int ozaki_sme_neon_zpotrf_lower_fp32_guarded(
    int n, ozaki_complex64_t *A, int lda) {
    if (n < 0) return -1;
    if (n == 0) return 0;
    size_t span;
    if (!z_matrix_span(A, n, n, lda, &span)) return -1;

    /* Pass 1: Scan ONLY lower triangle (i >= j); verify finite, HPD diag > 0 with Im==0,
     * and dynamic range <= 96 bits. Caller's A 100% untouched on rejection! */
    double max_abs = 0.0, min_nz = 1.7976931348623157e+308;
    if (!zfp32_scan_lower_fp64(n, A, lda, true /* check_hpd_diag */, &max_abs, &min_nz)) return 1;
    if (max_abs == 0.0 || !isfinite(max_abs) || !(min_nz > 0.0) || min_nz > max_abs) return 1;

    int exp_max = 0, exp_min = 0;
    (void)frexp(max_abs, &exp_max);
    (void)frexp(min_nz, &exp_min);
    if (exp_max - exp_min > ZFP32_MAX_RANGE_BITS) return 1;

    /* Exact even power-of-2 shift: A_scaled = 2^{-2*e_half} * A => L = 2^{e_half} * L_scaled! */
    const int e_half = (exp_max >= 0) ? (exp_max / 2) : -((-exp_max + 1) / 2);
    if (e_half < -ZFP32_MAX_CHOL_HALF_EXP || e_half > ZFP32_MAX_CHOL_HALF_EXP) return 1;

    const double scale_down_a = ldexp(1.0, -2 * e_half);
    const double scale_up_l   = ldexp(1.0, e_half);
    if (!isfinite(scale_down_a) || scale_down_a <= 0.0 ||
        !isfinite(scale_up_l)   || scale_up_l   <= 0.0) {
        return 1;
    }

    const size_t pld = zfp32_conflict_free_ld(n);
    const size_t plane_elems = pld * (size_t)n;
    const size_t max_w_side = (size_t)n / 2u + (size_t)ZFP32_POTRF_LEAF;
    const size_t max_w_ld = zfp32_conflict_free_ld((int)max_w_side);
    const size_t w_tmp_elems = max_w_ld * max_w_side + 16u;
    if (2u * plane_elems > SIZE_MAX - w_tmp_elems) return 1;

    bool borrowed = false;
    float *scratch = z_acquire_fp32_panel_scratch(2u * plane_elems + w_tmp_elems, &borrowed);
    if (!scratch) return 1;

    float *Pr = scratch;
    float *Pi = Pr + plane_elems;
    float *W_tmp = Pi + plane_elems;

    zfp32_pack_lower_to_planar(n, A, lda, scale_down_a, Pr, Pi, pld);

    int rc = cpotrf_lower_planar_rec(n, Pr, Pi, (int)pld, W_tmp);

    if (rc == 0) {
        if (!zfp32_check_planar(n, n, Pr, Pi, pld, true /* lower_only */, false, true, ZFP32_OUT_MAX)) {
            rc = 1;
        } else {
            for (int j = 0; j < n; ++j) {
                const float d = Pr[(size_t)j * pld + (size_t)j];
                if (!isfinite(d) || d <= 0.0f) {
                    rc = 1;
                    break;
                }
            }
        }
    }

    if (rc == 0) {
        zfp32_unpack_planar_to_fp64(n, n, Pr, Pi, pld, scale_up_l, false, true /* lower_only */, A, lda);
    }

    z_release_fp32_panel_scratch(scratch, borrowed);
    return (rc == 0) ? 0 : 1;
}


static void zherk_fp32_epilogue_cols(
    int j0, int j1, int n, size_t ldc_sz, size_t ld_rw,
    double alpha_scaled, double beta,
    const float *R, const float *W, ozaki_complex64_t *C) {
    /* 16x16 cache-tiled lower-triangle epilogue eliminates stride-4096 L1D set conflicts on W^T! */
    for (int jb0 = j0; jb0 < j1; jb0 += 16) {
        const int jb1 = z_min_int(j1, jb0 + 16);
        for (int ib0 = jb0; ib0 < n; ib0 += 16) {
            const int ib1 = z_min_int(n, ib0 + 16);
            for (int j = jb0; j < jb1; ++j) {
                ozaki_complex64_t *col = C + (size_t)j * ldc_sz;
                const float *rj = R + (size_t)j * ld_rw;
                const float *wj = W + (size_t)j * ld_rw;
                const int istart = (ib0 > j + 1) ? ib0 : (j + 1);
                if (beta == 0.0) {
                    if (ib0 == jb0) {
                        col[j].re = alpha_scaled * (double)rj[j];
                        col[j].im = 0.0;
                    }
                    for (int i = istart; i < ib1; ++i) {
                        col[i].re = alpha_scaled * (double)rj[i];
                        col[i].im = alpha_scaled * ((double)wj[i] - (double)W[(size_t)i * ld_rw + (size_t)j]);
                    }
                } else if (beta == 1.0) {
                    if (ib0 == jb0) {
                        col[j].re += alpha_scaled * (double)rj[j];
                    }
                    for (int i = istart; i < ib1; ++i) {
                        col[i].re += alpha_scaled * (double)rj[i];
                        col[i].im += alpha_scaled * ((double)wj[i] - (double)W[(size_t)i * ld_rw + (size_t)j]);
                    }
                } else {
                    if (ib0 == jb0) {
                        col[j].re = alpha_scaled * (double)rj[j] + beta * col[j].re;
                        col[j].im = beta * col[j].im;
                    }
                    for (int i = istart; i < ib1; ++i) {
                        col[i].re = alpha_scaled * (double)rj[i] + beta * col[i].re;
                        col[i].im = alpha_scaled * ((double)wj[i] - (double)W[(size_t)i * ld_rw + (size_t)j]) + beta * col[i].im;
                    }
                }
            }
        }
    }
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    int n;
    size_t ldc_sz, ld_rw;
    double alpha_scaled, beta;
    const float *R, *W;
    ozaki_complex64_t *C;
} zherk_fp32_ep_ctx_t;

static void zherk_fp32_ep_worker(int tid, int nthreads, void *opaque) {
    const zherk_fp32_ep_ctx_t *ctx = (const zherk_fp32_ep_ctx_t *)opaque;
    const int j0 = (ctx->n * tid) / nthreads;
    const int j1 = (ctx->n * (tid + 1)) / nthreads;
    if (j0 < j1) {
        zherk_fp32_epilogue_cols(j0, j1, ctx->n, ctx->ldc_sz, ctx->ld_rw,
                                 ctx->alpha_scaled, ctx->beta, ctx->R, ctx->W, ctx->C);
    }
}
#endif

/* Guarded planar FP32 ZHERK: computes U = A * A^H in power-of-2 scaled FP32, then
 * accumulates C_lower = alpha * U + beta * C_lower in FP64! Strict upper triangle
 * of C is NEVER read or written; C is 100% untouched on any guard rejection. */
int ozaki_sme_neon_zherk_lower_fp32_guarded(
    int n, int k, double alpha, const ozaki_complex64_t *A, int lda,
    double beta, ozaki_complex64_t *C, int ldc) {
    if (n < 0 || k < 0) return -1;
    if (n == 0) return 0;
    size_t span;
    if (!z_matrix_span(C, n, n, ldc, &span)) return -1;
    if (!isfinite(alpha) || !isfinite(beta)) return 1;
    if (alpha == 0.0 || k == 0) return 1; /* let FP64 handle trivial scale/zero cleanly */
    if (!z_matrices_disjoint_colmajor(A, n, k, lda, C, n, n, ldc)) return -1;

    int exp_est = 0;
    bool have_est = false;
    if (!zfp32_sample_rect_exp(n, k, A, (size_t)lda, ZFP32_MAX_CHOL_HALF_EXP, &exp_est, &have_est)) {
        return 1;
    }

    const size_t n_sz = (size_t)n;
    const size_t pld_a = zfp32_conflict_free_ld(n);
    const size_t a_elems = pld_a * (size_t)k;
    const size_t ld_rw = pld_a;
    const size_t nn = ld_rw * n_sz;
    if (2u * a_elems > SIZE_MAX - 2u * nn) return 1;

    bool borrowed = false;
    float *scratch = z_acquire_fp32_panel_scratch(2u * a_elems + 2u * nn, &borrowed);
    if (!scratch) return 1;

    float *Ar = scratch;
    float *Ai = Ar + a_elems;
    float *R  = Ai + a_elems;
    float *W  = R + nn;

    const double scale_down_est = ldexp(1.0, -exp_est);
    double max_a = 0.0, min_a = 1.7976931348623157e+308;
    const bool a_fin_ok = zfp32_scan_and_pack_rect_fp64(
        n, k, A, lda, scale_down_est, Ar, Ai, pld_a, &max_a, &min_a);
    if (!a_fin_ok || max_a == 0.0 || !isfinite(max_a) || !(min_a > 0.0) || min_a > max_a) {
        z_release_fp32_panel_scratch(scratch, borrowed);
        return 1;
    }

    int exp_max = 0, exp_min = 0;
    (void)frexp(max_a, &exp_max);
    (void)frexp(min_a, &exp_min);
    if (exp_max < -ZFP32_MAX_CHOL_HALF_EXP || exp_max > ZFP32_MAX_CHOL_HALF_EXP ||
        exp_max - exp_min > ZFP32_MAX_RANGE_BITS) {
        z_release_fp32_panel_scratch(scratch, borrowed);
        return 1;
    }

    int exp_used = exp_est;
    if (!have_est || exp_max - exp_est > 16 || exp_est - exp_max > 16) {
        const double scale_down_exact = ldexp(1.0, -exp_max);
        if (!isfinite(scale_down_exact) || scale_down_exact <= 0.0) {
            z_release_fp32_panel_scratch(scratch, borrowed);
            return 1;
        }
        zfp32_pack_rect_to_planar(n, k, A, lda, scale_down_exact, Ar, Ai, pld_a);
        exp_used = exp_max;
    }
    const double alpha_scaled = alpha * ldexp(1.0, 2 * exp_used);
    if (!isfinite(alpha_scaled)) {
        z_release_fp32_panel_scratch(scratch, borrowed);
        return 1;
    }

    int rc = 0;
    if (zsolver_fp32_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, n, n, k,
                           1.0f, Ar, (int)pld_a, Ar, (int)pld_a, 0.0f, R, (int)ld_rw) != 0 ||
        zsolver_fp32_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, n, n, k,
                           1.0f, Ai, (int)pld_a, Ai, (int)pld_a, 1.0f, R, (int)ld_rw) != 0 ||
        zsolver_fp32_sgemm(OZAKI_CPU_NO_TRANS, OZAKI_CPU_TRANS, n, n, k,
                           1.0f, Ai, (int)pld_a, Ar, (int)pld_a, 0.0f, W, (int)ld_rw) != 0) {
        rc = 1;
    }

    if (rc == 0) {
        if (!zfp32_check_planar(n, n, R, W, ld_rw, false, false, true, ZFP32_OUT_MAX)) {
            rc = 1;
        }
    }

    if (rc == 0) {
        const size_t ldc_sz = (size_t)ldc;
#if OZAKI_ZSME_HAVE_GCD_NEON
        if (n >= 128) {
            zherk_fp32_ep_ctx_t ctx = {n, ldc_sz, ld_rw, alpha_scaled, beta, R, W, C};
            if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, zherk_fp32_ep_worker, &ctx) != 0) {
                const int nt = z_min_int(8, (n + 15) / 16);
                zherk_fp32_ep_ctx_t *ctx_p = &ctx;
                ozaki_cpu_dispatch_apply((size_t)nt, ^(size_t t) {
                    zherk_fp32_ep_worker((int)t, nt, ctx_p);
                });
            }
        } else
#endif
        {
            zherk_fp32_epilogue_cols(0, n, n, ldc_sz, ld_rw, alpha_scaled, beta, R, W, C);
        }
    }

    z_release_fp32_panel_scratch(scratch, borrowed);
    return (rc == 0) ? 0 : 1;
}

static void zgemm_sub_fp32_epilogue_cols(
    int j0, int j1, int M, size_t ldc_sz, size_t ldt_sz,
    double scale_up, const float *Tr, const float *Ti, ozaki_complex64_t *C) {
    for (int j = j0; j < j1; ++j) {
        ozaki_complex64_t *col = C + (size_t)j * ldc_sz;
        const float *tr = Tr + (size_t)j * ldt_sz;
        const float *ti = Ti + (size_t)j * ldt_sz;
        int i = 0;
#if OZAKI_ZSME_HAVE_GCD_NEON
        const float64x2_t vsc = vdupq_n_f64(scale_up);
        for (; i + 3 < M; i += 4) {
            const float32x4_t r4 = vld1q_f32(tr + i);
            const float32x4_t i4 = vld1q_f32(ti + i);
            float64x2x2_t c0 = vld2q_f64((const double *)(col + i));
            float64x2x2_t c1 = vld2q_f64((const double *)(col + i + 2));
            c0.val[0] = vfmaq_f64(c0.val[0], vcvt_f64_f32(vget_low_f32(r4)),  vsc);
            c0.val[1] = vfmaq_f64(c0.val[1], vcvt_f64_f32(vget_low_f32(i4)),  vsc);
            c1.val[0] = vfmaq_f64(c1.val[0], vcvt_high_f64_f32(r4),           vsc);
            c1.val[1] = vfmaq_f64(c1.val[1], vcvt_high_f64_f32(i4),           vsc);
            vst2q_f64((double *)(col + i),     c0);
            vst2q_f64((double *)(col + i + 2), c1);
        }
#endif
        for (; i < M; ++i) {
            col[i].re += scale_up * (double)tr[i];
            col[i].im += scale_up * (double)ti[i];
        }
    }
}

#if OZAKI_ZSME_HAVE_GCD_NEON
typedef struct {
    int M, N;
    size_t ldc_sz, ldt_sz;
    double scale_up;
    const float *Tr, *Ti;
    ozaki_complex64_t *C;
} zgemm_sub_fp32_ep_ctx_t;

static void zgemm_sub_fp32_ep_worker(int tid, int nthreads, void *opaque) {
    const zgemm_sub_fp32_ep_ctx_t *ctx = (const zgemm_sub_fp32_ep_ctx_t *)opaque;
    const int j0 = (ctx->N * tid) / nthreads;
    const int j1 = (ctx->N * (tid + 1)) / nthreads;
    if (j0 < j1) {
        zgemm_sub_fp32_epilogue_cols(
            j0, j1, ctx->M, ctx->ldc_sz, ctx->ldt_sz, ctx->scale_up, ctx->Tr, ctx->Ti, ctx->C);
    }
}
#endif

/* Guarded planar FP32 complex rank-K update: C(M, N) -= A(M, K) * op(B)
 *   conj_b == 0: op(B) = B(K, N)   (NO_TRANS)
 *   conj_b != 0: op(B) = B(N, K)^H (CONJ_TRANS)
 * Uses M-tiled 3M Karatsuba planar FP32 SME (~5 TF complex!) with full pre-write
 * finiteness & dynamic-range guards; accumulates into FP64 C. C is 100% untouched on rejection. */
int ozaki_sme_neon_zgemm_sub_fp32_guarded(
    int conj_b, int M, int N, int K,
    const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t *C, int ldc) {
    if (M < 0 || N < 0 || K < 0) return -1;
    if (M == 0 || N == 0 || K == 0) return 0;
    const int b_rows = conj_b ? N : K;
    const int b_cols = conj_b ? K : N;
    if (!z_matrices_disjoint_colmajor(A, M, K, lda, C, M, N, ldc) ||
        !z_matrices_disjoint_colmajor(B, b_rows, b_cols, ldb, C, M, N, ldc)) {
        return -1;
    }

    int exp_a_est = 0, exp_b_est = 0;
    bool have_a_est = false, have_b_est = false;
    if (!zfp32_sample_rect_exp(M, K, A, (size_t)lda, ZFP32_MAX_CHOL_HALF_EXP, &exp_a_est, &have_a_est) ||
        !zfp32_sample_rect_exp(b_rows, b_cols, B, (size_t)ldb, ZFP32_MAX_CHOL_HALF_EXP, &exp_b_est, &have_b_est)) {
        return 1;
    }

    const size_t pld_a = zfp32_conflict_free_ld(M);
    const size_t pld_b = zfp32_conflict_free_ld(b_rows);
    if ((size_t)K > SIZE_MAX / (2u * pld_a) || (size_t)b_cols > SIZE_MAX / (2u * pld_b)) return 1;
    const size_t a_elems = pld_a * (size_t)K;
    const size_t b_elems = pld_b * (size_t)b_cols;

    /* Tile N into chunks nc so 2 * pld_a * nc <= 16 MB (4M floats -> SLC-resident). */
    int nc_max = (int)((2u * 1024u * 1024u) / (pld_a > 0u ? pld_a : 1u));
    nc_max = (nc_max / 64) * 64;
    if (nc_max < 128) nc_max = 128;
    if (nc_max > N) nc_max = N;
    const size_t t_elems = pld_a * (size_t)nc_max;
    if (2u * a_elems > SIZE_MAX - 2u * b_elems ||
        2u * a_elems + 2u * b_elems > SIZE_MAX - 2u * t_elems) {
        return 1;
    }

    bool borrowed = false;
    float *scratch = z_acquire_fp32_panel_scratch(2u * a_elems + 2u * b_elems + 2u * t_elems, &borrowed);
    if (!scratch) return 1;

    float *Ar = scratch;
    float *Ai = Ar + a_elems;
    float *Br = Ai + a_elems;
    float *Bi = Br + b_elems;
    float *Tr = Bi + b_elems;
    float *Ti = Tr + t_elems;

    double max_a = 0.0, min_a = 1.7976931348623157e+308;
    const bool a_ok = zfp32_scan_and_pack_rect_fp64(
        M, K, A, lda, ldexp(1.0, -exp_a_est), Ar, Ai, pld_a, &max_a, &min_a);
    double max_b = 0.0, min_b = 1.7976931348623157e+308;
    const bool b_ok = a_ok && zfp32_scan_and_pack_rect_fp64(
        b_rows, b_cols, B, ldb, ldexp(1.0, -exp_b_est), Br, Bi, pld_b, &max_b, &min_b);

    if (!a_ok || !b_ok || !isfinite(max_a) || !isfinite(max_b)) {
        z_release_fp32_panel_scratch(scratch, borrowed);
        return 1;
    }
    if (max_a == 0.0 || max_b == 0.0) {
        z_release_fp32_panel_scratch(scratch, borrowed);
        return 0;
    }
    if (!(min_a > 0.0) || min_a > max_a || !(min_b > 0.0) || min_b > max_b) {
        z_release_fp32_panel_scratch(scratch, borrowed);
        return 1;
    }

    int exp_a_max = 0, exp_a_min = 0, exp_b_max = 0, exp_b_min = 0;
    (void)frexp(max_a, &exp_a_max);
    (void)frexp(min_a, &exp_a_min);
    (void)frexp(max_b, &exp_b_max);
    (void)frexp(min_b, &exp_b_min);
    if (exp_a_max < -ZFP32_MAX_CHOL_HALF_EXP || exp_a_max > ZFP32_MAX_CHOL_HALF_EXP ||
        exp_b_max < -ZFP32_MAX_CHOL_HALF_EXP || exp_b_max > ZFP32_MAX_CHOL_HALF_EXP ||
        exp_a_max - exp_a_min > ZFP32_MAX_RANGE_BITS ||
        exp_b_max - exp_b_min > ZFP32_MAX_RANGE_BITS) {
        z_release_fp32_panel_scratch(scratch, borrowed);
        return 1;
    }

    int exp_a_used = exp_a_est;
    if (!have_a_est || exp_a_max - exp_a_est > 16 || exp_a_est - exp_a_max > 16) {
        const double sd = ldexp(1.0, -exp_a_max);
        if (!isfinite(sd) || sd <= 0.0) {
            z_release_fp32_panel_scratch(scratch, borrowed);
            return 1;
        }
        zfp32_pack_rect_to_planar(M, K, A, lda, sd, Ar, Ai, pld_a);
        exp_a_used = exp_a_max;
    }
    int exp_b_used = exp_b_est;
    if (!have_b_est || exp_b_max - exp_b_est > 16 || exp_b_est - exp_b_max > 16) {
        const double sd = ldexp(1.0, -exp_b_max);
        if (!isfinite(sd) || sd <= 0.0) {
            z_release_fp32_panel_scratch(scratch, borrowed);
            return 1;
        }
        zfp32_pack_rect_to_planar(b_rows, b_cols, B, ldb, sd, Br, Bi, pld_b);
        exp_b_used = exp_b_max;
    }

    const double scale_up = ldexp(1.0, exp_a_used + exp_b_used);
    if (!isfinite(scale_up) || scale_up <= 0.0) {
        z_release_fp32_panel_scratch(scratch, borrowed);
        return 1;
    }

    /* Scaled entries satisfy |Ar|,|Ai|,|Br|,|Bi| <= 2^16, so |T| <= 2*K*2^32 << FLT_MAX;
     * compute each N-tile into zeroed (Tr, Ti) = -A*op(B) via 3M Karatsuba and accumulate in FP64. */
    const int trans_b = conj_b ? OZAKI_CPU_TRANS : OZAKI_CPU_NO_TRANS;
    int rc = 0;
    for (int n0 = 0; n0 < N; n0 += nc_max) {
        const int nc = z_min_int(nc_max, N - n0);
        const size_t tile_floats = pld_a * (size_t)nc;
        memset(Tr, 0, tile_floats * sizeof(float));
        memset(Ti, 0, tile_floats * sizeof(float));
        const float *br_n = conj_b ? (Br + (size_t)n0) : (Br + (size_t)n0 * pld_b);
        const float *bi_n = conj_b ? (Bi + (size_t)n0) : (Bi + (size_t)n0 * pld_b);
        if (cgemm_sub_planar_fp32(
                OZAKI_CPU_NO_TRANS, trans_b, conj_b != 0,
                M, nc, K, Ar, Ai, (int)pld_a, br_n, bi_n, (int)pld_b,
                Tr, Ti, (int)pld_a) != 0) {
            rc = 1;
            break;
        }
        ozaki_complex64_t *c_n = C + (size_t)n0 * (size_t)ldc;
#if OZAKI_ZSME_HAVE_GCD_NEON
        if ((uint64_t)M * (uint64_t)nc >= 16384ULL && nc >= 8) {
            zgemm_sub_fp32_ep_ctx_t ep = {M, nc, (size_t)ldc, pld_a, scale_up, Tr, Ti, c_n};
            if (ozaki_sme_run_team(ZSME_ALL_TEAM_MAX, zgemm_sub_fp32_ep_worker, &ep) != 0) {
                const int nt = z_min_int(8, (nc + 7) / 8);
                zgemm_sub_fp32_ep_ctx_t *ep_p = &ep;
                ozaki_cpu_dispatch_apply((size_t)nt, ^(size_t t) {
                    zgemm_sub_fp32_ep_worker((int)t, nt, ep_p);
                });
            }
        } else
#endif
        {
            zgemm_sub_fp32_epilogue_cols(0, nc, M, (size_t)ldc, pld_a, scale_up, Tr, Ti, c_n);
        }
    }

    z_release_fp32_panel_scratch(scratch, borrowed);
    return (rc == 0) ? 0 : 1;
}
