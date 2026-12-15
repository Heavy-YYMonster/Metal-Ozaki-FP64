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
#include "ozaki_blas_layout.h"
#include "ozaki_openblas.h"

#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OZ_PATH_BUF_CAP 4096

/* CBLAS enum constants matching Accelerate vecLib cblas_new.h / OpenBLAS */
enum {
    OZ_CBLAS_UPPER      = 121,
    OZ_CBLAS_LOWER      = 122,
    OZ_CBLAS_NON_UNIT   = 131,
    OZ_CBLAS_UNIT       = 132,
    OZ_CBLAS_LEFT       = 141,
    OZ_CBLAS_RIGHT      = 142
};

typedef void (*oz_cblas_dgemm_fn)(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc);

typedef void (*oz_cblas_zgemm_fn)(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    const void *alpha, const void *A, int lda,
    const void *B, int ldb,
    const void *beta, void *C, int ldc);

typedef void (*oz_cblas_dtrsm_fn)(
    int Order, int Side, int Uplo, int TransA, int Diag,
    int M, int N,
    double alpha, const double *A, int lda,
    double *B, int ldb);

typedef void (*oz_cblas_dsyrk_fn)(
    int Order, int Uplo, int Trans,
    int N, int K,
    double alpha, const double *A, int lda,
    double beta, double *C, int ldc);

/* NEWLAPACK (32-bit LP64 __LAPACK_int == int) void-returning signatures */
typedef void (*oz_dgetrf_new_fn)(
    const int *m, const int *n, double *a, const int *lda,
    int *ipiv, int *info);

typedef void (*oz_dlaswp_new_fn)(
    const int *n, double *a, const int *lda,
    const int *k1, const int *k2, const int *ipiv, const int *incx);

typedef void (*oz_dpotrf_new_fn)(
    const char *uplo, const int *n, double *a, const int *lda, int *info);

/* Fortran LP64 dpotrf_ with trailing hidden character length (LAPACK 3.9+ / gfortran ABI) */
typedef void (*oz_dpotrf_fortran_fn)(
    const char *uplo, const int *n, double *a, const int *lda,
    int *info, size_t uplo_len);

/* Legacy CLAPACK int-returning signatures (fallback if $NEWLAPACK absent) */
typedef int (*oz_dgetrf_legacy_fn)(
    int *m, int *n, double *a, int *lda, int *ipiv, int *info);

typedef int (*oz_dlaswp_legacy_fn)(
    int *n, double *a, int *lda, int *k1, int *k2, int *ipiv, int *incx);

typedef int (*oz_dpotrf_legacy_fn)(
    char *uplo, int *n, double *a, int *lda, int *info);

/* OpenBLAS configuration & thread-control symbols */
typedef int (*oz_openblas_get_num_threads_fn)(void);
typedef int (*oz_openblas_get_parallel_fn)(void);
typedef void (*oz_openblas_set_num_threads_fn)(int num_threads);

static int oz_is_quiet(void) {
    const char *q = getenv("OZAKI_QUIET");
    return (q && strcmp(q, "1") == 0) ? 1 : 0;
}

static pthread_once_t g_auto_fallback_hint_once = PTHREAD_ONCE_INIT;
static pthread_once_t g_openblas_unavail_hint_once = PTHREAD_ONCE_INIT;

static void oz_emit_auto_fallback_hint_once(void) {
    if (oz_is_quiet()) return;
    fprintf(stderr,
            "[ozaki] hint: Neither LP64 OpenBLAS nor Apple Accelerate was found; "
            "falling back to minimal C11 CPU BLAS. For fast CPU BLAS/LAPACK, install "
            "OpenBLAS ('brew install openblas' or 'pip install scipy-openblas32') or "
            "set OZAKI_OPENBLAS_DYLIB=/path/to/libopenblas.dylib (set OZAKI_QUIET=1 to silence).\n");
}

static void oz_warn_auto_fallback_minimal(void) {
    pthread_once(&g_auto_fallback_hint_once, oz_emit_auto_fallback_hint_once);
}

static void oz_emit_openblas_unavail_hint_once(void) {
    if (oz_is_quiet()) return;
    fprintf(stderr,
            "[ozaki] error: OpenBLAS backend requested, but no LP64 OpenBLAS library "
            "with required symbols was found. Install via 'brew install openblas' or "
            "'pip install scipy-openblas32', or set OZAKI_OPENBLAS_DYLIB=/path/to/libopenblas.dylib "
            "(set OZAKI_QUIET=1 to silence).\n");
}

static void oz_warn_openblas_unavailable(void) {
    pthread_once(&g_openblas_unavail_hint_once, oz_emit_openblas_unavail_hint_once);
}

/* Both LP64 backends share one table. The symbol types preserve the
 * different calling conventions of Accelerate, CLAPACK and Fortran. */
typedef struct {
    void *handle;
    oz_cblas_dgemm_fn   cblas_dgemm;
    oz_cblas_zgemm_fn   cblas_zgemm;
    oz_cblas_dtrsm_fn   cblas_dtrsm;
    oz_cblas_dsyrk_fn   cblas_dsyrk;
    oz_dgetrf_new_fn    dgetrf_new;
    oz_dgetrf_legacy_fn dgetrf_legacy;
    oz_dlaswp_new_fn    dlaswp_new;
    oz_dlaswp_legacy_fn dlaswp_legacy;
    oz_dpotrf_new_fn    dpotrf_new;
    oz_dpotrf_legacy_fn dpotrf_legacy;
    oz_dpotrf_fortran_fn dpotrf_fortran;
} oz_blas_syms;

static oz_blas_syms g_accel_syms;
static pthread_once_t g_accel_once = PTHREAD_ONCE_INIT;

static void oz_accel_init_once(void) {
    memset(&g_accel_syms, 0, sizeof(g_accel_syms));
#ifdef __APPLE__
    void *h = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate",
                     RTLD_LAZY | RTLD_LOCAL);
    if (!h) return;
    g_accel_syms.handle = h;

    g_accel_syms.cblas_dgemm = (oz_cblas_dgemm_fn)oz_dlsym_first(
        h, "cblas_dgemm$NEWLAPACK", "cblas_dgemm");
    g_accel_syms.cblas_zgemm = (oz_cblas_zgemm_fn)oz_dlsym_first(
        h, "cblas_zgemm$NEWLAPACK", "cblas_zgemm");
    g_accel_syms.cblas_dtrsm = (oz_cblas_dtrsm_fn)oz_dlsym_first(
        h, "cblas_dtrsm$NEWLAPACK", "cblas_dtrsm");
    g_accel_syms.cblas_dsyrk = (oz_cblas_dsyrk_fn)oz_dlsym_first(
        h, "cblas_dsyrk$NEWLAPACK", "cblas_dsyrk");

    /*
     * Apple macOS 13.3+ vecLib exports LAPACK NEWLAPACK symbols as
     * "<name>$NEWLAPACK" (without trailing underscore); check both forms
     * before falling back to legacy "<name>_".
     */
    g_accel_syms.dgetrf_new = (oz_dgetrf_new_fn)oz_dlsym_first(
        h, "dgetrf$NEWLAPACK", "dgetrf_$NEWLAPACK");
    if (!g_accel_syms.dgetrf_new) {
        g_accel_syms.dgetrf_legacy = (oz_dgetrf_legacy_fn)dlsym(h, "dgetrf_");
    }

    g_accel_syms.dlaswp_new = (oz_dlaswp_new_fn)oz_dlsym_first(
        h, "dlaswp$NEWLAPACK", "dlaswp_$NEWLAPACK");
    if (!g_accel_syms.dlaswp_new) {
        g_accel_syms.dlaswp_legacy = (oz_dlaswp_legacy_fn)dlsym(h, "dlaswp_");
    }

    g_accel_syms.dpotrf_new = (oz_dpotrf_new_fn)oz_dlsym_first(
        h, "dpotrf$NEWLAPACK", "dpotrf_$NEWLAPACK");
    if (!g_accel_syms.dpotrf_new) {
        g_accel_syms.dpotrf_legacy = (oz_dpotrf_legacy_fn)dlsym(h, "dpotrf_");
    }
#endif
}

static inline void oz_accel_ensure_init(void) {
    pthread_once(&g_accel_once, oz_accel_init_once);
}

/* OpenBLAS can be registered late, including after a failed probe. */
static oz_blas_syms g_openblas_syms;
static _Atomic int g_openblas_loaded = 0;
static pthread_mutex_t g_openblas_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_openblas_probed = 0;
static char g_openblas_custom_path[OZ_PATH_BUF_CAP];
static char g_openblas_resolved_path[OZ_PATH_BUF_CAP];
static char g_openblas_last_env_oz[OZ_PATH_BUF_CAP];
static char g_openblas_last_env_ob[OZ_PATH_BUF_CAP];

int ozaki_cpu_resource_thread_budget(void) {
    return ozaki_cpu_thread_budget_for_profile(ozaki_resource_profile_from_env());
}

static void oz_openblas_apply_pcore_thread_cap(void *handle) {
    const int budget = ozaki_cpu_resource_thread_budget();
    if (budget == INT_MAX) return;
    oz_openblas_set_num_threads_fn set_nt =
        (oz_openblas_set_num_threads_fn)oz_dlsym_first(
            handle, "scipy_openblas_set_num_threads", "openblas_set_num_threads");
    oz_openblas_get_num_threads_fn get_nt =
        (oz_openblas_get_num_threads_fn)oz_dlsym_first(
            handle, "scipy_openblas_get_num_threads", "openblas_get_num_threads");
    if (!set_nt || !get_nt) return;
    oz_openblas_get_parallel_fn get_parallel =
        (oz_openblas_get_parallel_fn)oz_dlsym_first(
            handle, "scipy_openblas_get_parallel", "openblas_get_parallel");

    const int openmp = get_parallel && get_parallel() == 2;
    int env_limit = openmp ? ozaki_cpu_env_thread_limit("OMP_NUM_THREADS") : 0;
    if (env_limit == 0) env_limit = ozaki_cpu_env_thread_limit("OPENBLAS_NUM_THREADS");
    if (env_limit == 0) env_limit = ozaki_cpu_env_thread_limit("GOTO_NUM_THREADS");

    const int cap = env_limit > 0 && env_limit < budget ? env_limit : budget;
    const int current = get_nt();
    if (current > cap) set_nt(cap);
}

static int oz_openblas_try_candidate_locked(const char *cand) {
    void *h = oz_open_lp64(cand);
    if (!h) return 0;
    void *sym_dgemm = oz_dlsym_first(h, "scipy_cblas_dgemm", "cblas_dgemm");
    if (!sym_dgemm) {
        dlclose(h);
        return 0;
    }

    /* Check resolved image basename (catches symlinks/rpath to openblas64/ilp64) */
    const char *resolved = cand;
#ifdef __APPLE__
    Dl_info dli;
    memset(&dli, 0, sizeof(dli));
    if (dladdr(sym_dgemm, &dli) != 0 && dli.dli_fname && dli.dli_fname[0] != '\0') {
        if (oz_openblas_name_is_ilp64(dli.dli_fname)) {
            dlclose(h);
            return 0;
        }
        if (cand[0] != '/') {
            resolved = dli.dli_fname;
        }
    }
#endif

    oz_openblas_apply_pcore_thread_cap(h);

    oz_blas_syms syms = {0};
    syms.handle      = h;
    syms.cblas_dgemm = (oz_cblas_dgemm_fn)sym_dgemm;
    syms.cblas_zgemm = (oz_cblas_zgemm_fn)oz_dlsym_first(h, "scipy_cblas_zgemm", "cblas_zgemm");
    syms.cblas_dtrsm = (oz_cblas_dtrsm_fn)oz_dlsym_first(h, "scipy_cblas_dtrsm", "cblas_dtrsm");
    syms.cblas_dsyrk = (oz_cblas_dsyrk_fn)oz_dlsym_first(h, "scipy_cblas_dsyrk", "cblas_dsyrk");
    syms.dgetrf_new   = (oz_dgetrf_new_fn)oz_dlsym_first(h, "scipy_dgetrf_", "dgetrf_");
    syms.dlaswp_new   = (oz_dlaswp_new_fn)oz_dlsym_first(h, "scipy_dlaswp_", "dlaswp_");
    syms.dpotrf_fortran = (oz_dpotrf_fortran_fn)oz_dlsym_first(h, "scipy_dpotrf_", "dpotrf_");

    g_openblas_syms = syms;
    oz_copy_bounded(g_openblas_resolved_path, sizeof(g_openblas_resolved_path), resolved);
    atomic_store_explicit(&g_openblas_loaded, 1, memory_order_release);
    return 1;
}

static void oz_openblas_ensure_init(void) {
    if (atomic_load_explicit(&g_openblas_loaded, memory_order_acquire) != 0) {
        return;
    }

    pthread_mutex_lock(&g_openblas_mu);
    if (atomic_load_explicit(&g_openblas_loaded, memory_order_relaxed) != 0) {
        pthread_mutex_unlock(&g_openblas_mu);
        return;
    }

    const char *env_oz = getenv("OZAKI_OPENBLAS_DYLIB");
    const char *env_ob = getenv("OPENBLAS_DYLIB");
    const char *cur_oz = (env_oz && env_oz[0] != '\0') ? env_oz : "";
    const char *cur_ob = (env_ob && env_ob[0] != '\0') ? env_ob : "";

    if (g_openblas_probed &&
        strcmp(cur_oz, g_openblas_last_env_oz) == 0 &&
        strcmp(cur_ob, g_openblas_last_env_ob) == 0) {
        pthread_mutex_unlock(&g_openblas_mu);
        return;
    }

    oz_copy_bounded(g_openblas_last_env_oz, sizeof(g_openblas_last_env_oz), cur_oz);
    oz_copy_bounded(g_openblas_last_env_ob, sizeof(g_openblas_last_env_ob), cur_ob);
    g_openblas_probed = 1;

    const char *candidates[] = {
        cur_oz,
        cur_ob,
        g_openblas_custom_path,
#ifdef __APPLE__
        "/opt/homebrew/opt/openblas/lib/libopenblas.dylib",
        "/usr/local/opt/openblas/lib/libopenblas.dylib",
        "@rpath/libopenblas.dylib",
        "libopenblas.dylib"
#else
        "libopenblas.so.0",
        "libopenblas.so"
#endif
    };
    const size_t ncands = sizeof(candidates) / sizeof(candidates[0]);
    for (size_t i = 0; i < ncands; i++) {
        if (oz_openblas_try_candidate_locked(candidates[i])) {
            break;
        }
    }

    pthread_mutex_unlock(&g_openblas_mu);
}

void ozaki_cpu_set_openblas_path(const char *path) {
    pthread_mutex_lock(&g_openblas_mu);
    if (!atomic_load_explicit(&g_openblas_loaded, memory_order_relaxed)) {
        if (path && strlen(path) >= sizeof(g_openblas_custom_path)) path = NULL;
        oz_copy_bounded(g_openblas_custom_path, sizeof(g_openblas_custom_path), path);
        g_openblas_probed = 0;
    }
    pthread_mutex_unlock(&g_openblas_mu);
}

/* Only the successful probe publishes the immutable table and path. */
static const oz_blas_syms *oz_blas(int backend) {
    if (backend == OZAKI_BACKEND_ACCELERATE) {
        oz_accel_ensure_init();
        return &g_accel_syms;
    }
    oz_openblas_ensure_init();
    return atomic_load_explicit(&g_openblas_loaded, memory_order_acquire)
        ? &g_openblas_syms : NULL;
}

static int unavailable(int backend) {
    if (backend == OZAKI_BACKEND_OPENBLAS) oz_warn_openblas_unavailable();
    return -1;
}

const char *ozaki_cpu_openblas_resolved_path(void) {
    return oz_blas(OZAKI_BACKEND_OPENBLAS) && g_openblas_resolved_path[0]
        ? g_openblas_resolved_path : NULL;
}

int ozaki_cpu_openblas_available(void) {
    const oz_blas_syms *s = oz_blas(OZAKI_BACKEND_OPENBLAS);
    return s && s->cblas_dgemm;
}

int ozaki_cpu_openblas_has_lapack(void) {
    const oz_blas_syms *s = oz_blas(OZAKI_BACKEND_OPENBLAS);
    return s && s->cblas_dgemm && s->cblas_dtrsm && s->cblas_dsyrk &&
           s->dgetrf_new && s->dlaswp_new && s->dpotrf_fortran;
}

int ozaki_cpu_openblas_has_zgemm(void) {
    const oz_blas_syms *s = oz_blas(OZAKI_BACKEND_OPENBLAS);
    return s && s->cblas_zgemm;
}

int ozaki_cpu_accelerate_available(void) {
    return oz_blas(OZAKI_BACKEND_ACCELERATE)->cblas_dgemm != NULL;
}

int ozaki_cpu_accelerate_has_zgemm(void) {
    return oz_blas(OZAKI_BACKEND_ACCELERATE)->cblas_zgemm != NULL;
}

int ozaki_cpu_resolve_auto_backend(int need_lapack) {
    if (need_lapack ? ozaki_cpu_openblas_has_lapack() : ozaki_cpu_openblas_available()) {
        return OZAKI_BACKEND_OPENBLAS;
    }
    if (ozaki_cpu_accelerate_available()) return OZAKI_BACKEND_ACCELERATE;
    oz_warn_auto_fallback_minimal();
    return OZAKI_BACKEND_CPU_NEON;
}

int ozaki_cpu_resolve_auto_zgemm_backend(void) {
    if (ozaki_cpu_openblas_has_zgemm()) return OZAKI_BACKEND_OPENBLAS;
    if (ozaki_cpu_accelerate_has_zgemm()) return OZAKI_BACKEND_ACCELERATE;
    oz_warn_auto_fallback_minimal();
    return OZAKI_BACKEND_CPU_NEON;
}

/* OpenBLAS can fold alpha into packed A. For non-finite scalars, apply
 * alpha after the dot product to avoid spurious NaN from cancellation.
 * Small products and allocation failures use direct scalar dot products. */
static void *product_buffer(int m, int n, int k, size_t item_size) {
    uint64_t mn = (uint64_t)m * n;
    if (mn > SIZE_MAX / item_size) return NULL;
    if (mn * item_size <= 512 * 1024 && mn * k <= 65536) return NULL;
    return malloc((size_t)mn * item_size);
}

static inline size_t offset(oz_blas_matrix view, int i, int j) {
    return i * view.row + j * view.col;
}

static int dgemm(
    int backend, int order, int ta, int tb, int m, int n, int k,
    double alpha, const double *a, int lda, const double *b, int ldb,
    double beta, double *c, int ldc) {
    const oz_blas_syms *s = oz_blas(backend);
    if (!s || !s->cblas_dgemm) return unavailable(backend);
    if (!oz_blas_shape(order, ta, tb, m, n, k, false)) return -1;
    if (!m || !n) return 0;

    oz_blas_layout v;
    const bool active = k != 0 && alpha != 0.0;
    if (!c || !oz_blas_strides(order, ta, tb, m, n, k, lda, ldb, ldc, active, &v)) return -1;
    if (!active) {
        oz_d_scale_c(v.c, beta, c, ldc);
        return 0;
    }
    if (!a || !b) return -1;
    if (backend == OZAKI_BACKEND_ACCELERATE || isfinite(alpha)) {
        s->cblas_dgemm(order, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return 0;
    }

    const bool nan = isnan(alpha);
    double *tmp = nan ? NULL : product_buffer(m, n, k, sizeof(*tmp));
    const oz_blas_matrix packed = oz_blas_view(order, OZAKI_NO_TRANS, m, n, v.c.width);
    if (tmp) {
        s->cblas_dgemm(order, ta, tb, m, n, k, 1.0, a, lda, b, ldb, 0.0, tmp, v.c.width);
    }
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            double p = alpha;
            if (tmp) {
                p *= tmp[offset(packed, i, j)];
            } else if (!nan) {
                double sum = 0.0;
                for (int t = 0; t < k; ++t) {
                    sum += a[offset(v.a, i, t)] * b[offset(v.b, t, j)];
                }
                p *= sum;
            }
            double *out = c + offset(v.c, i, j);
            *out = beta == 0.0 ? p : p + beta * *out;
        }
    }
    free(tmp);
    return 0;
}

static int zgemm(
    int backend, int order, int ta, int tb, int m, int n, int k,
    ozaki_complex64_t alpha, const ozaki_complex64_t *a, int lda,
    const ozaki_complex64_t *b, int ldb, ozaki_complex64_t beta, ozaki_complex64_t *c, int ldc) {
    const oz_blas_syms *s = oz_blas(backend);
    if (!s || !s->cblas_zgemm) return unavailable(backend);
    if (!oz_blas_shape(order, ta, tb, m, n, k, true)) return -1;
    if (!m || !n) return 0;

    oz_blas_layout v;
    const bool active = k != 0 && (alpha.re != 0.0 || alpha.im != 0.0);
    if (!c || !oz_blas_strides(order, ta, tb, m, n, k, lda, ldb, ldc, active, &v)) return -1;
    if (!active) {
        oz_z_scale_c(order, m, n, beta, c, ldc);
        return 0;
    }
    if (!a || !b) return -1;
    if (isfinite(alpha.re) && isfinite(alpha.im)) {
        s->cblas_zgemm(order, ta, tb, m, n, k, &alpha, a, lda, b, ldb, &beta, c, ldc);
        return 0;
    }

    const bool nan = isnan(alpha.re) && isnan(alpha.im);
    ozaki_complex64_t *tmp = nan ? NULL : product_buffer(m, n, k, sizeof(*tmp));
    const oz_blas_matrix packed = oz_blas_view(order, OZAKI_NO_TRANS, m, n, v.c.width);
    if (tmp) {
        const ozaki_complex64_t one = {1.0, 0.0}, zero = {0.0, 0.0};
        s->cblas_zgemm(order, ta, tb, m, n, k, &one, a, lda, b, ldb, &zero, tmp, v.c.width);
    }
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            ozaki_complex64_t p = alpha;
            if (tmp) {
                p = oz_z_mul(alpha, tmp[offset(packed, i, j)]);
            } else if (!nan) {
                ozaki_complex64_t sum = {0.0, 0.0};
                for (int t = 0; t < k; ++t) {
                    ozaki_complex64_t av = a[offset(v.a, i, t)], bv = b[offset(v.b, t, j)];
                    if (ta == OZAKI_CONJ_TRANS) av.im = -av.im;
                    if (tb == OZAKI_CONJ_TRANS) bv.im = -bv.im;
                    sum.re += av.re * bv.re - av.im * bv.im;
                    sum.im += av.re * bv.im + av.im * bv.re;
                }
                p = oz_z_mul(alpha, sum);
            }
            ozaki_complex64_t *out = c + offset(v.c, i, j);
            if (beta.re != 0.0 || beta.im != 0.0) {
                ozaki_complex64_t bc = oz_z_mul(beta, *out);
                p.re += bc.re;
                p.im += bc.im;
            }
            *out = p;
        }
    }
    free(tmp);
    return 0;
}

int ozaki_cpu_accelerate_dgemm(
    int order, int ta, int tb, int m, int n, int k,
    double alpha, const double *a, int lda,
    const double *b, int ldb, double beta, double *c, int ldc) {
    return dgemm(OZAKI_BACKEND_ACCELERATE, order, ta, tb, m, n, k,
                 alpha, a, lda, b, ldb, beta, c, ldc);
}

int ozaki_cpu_openblas_dgemm(
    int order, int ta, int tb, int m, int n, int k,
    double alpha, const double *a, int lda,
    const double *b, int ldb, double beta, double *c, int ldc) {
    return dgemm(OZAKI_BACKEND_OPENBLAS, order, ta, tb, m, n, k,
                 alpha, a, lda, b, ldb, beta, c, ldc);
}

int ozaki_cpu_accelerate_zgemm(
    int order, int ta, int tb, int m, int n, int k,
    ozaki_complex64_t alpha, const ozaki_complex64_t *a, int lda,
    const ozaki_complex64_t *b, int ldb, ozaki_complex64_t beta, ozaki_complex64_t *c, int ldc) {
    return zgemm(OZAKI_BACKEND_ACCELERATE, order, ta, tb, m, n, k,
                 alpha, a, lda, b, ldb, beta, c, ldc);
}

int ozaki_cpu_openblas_zgemm(
    int order, int ta, int tb, int m, int n, int k,
    ozaki_complex64_t alpha, const ozaki_complex64_t *a, int lda,
    const ozaki_complex64_t *b, int ldb, ozaki_complex64_t beta, ozaki_complex64_t *c, int ldc) {
    return zgemm(OZAKI_BACKEND_OPENBLAS, order, ta, tb, m, n, k,
                 alpha, a, lda, b, ldb, beta, c, ldc);
}

/* Solver panels are column-major. Pivots are zero-based outside LAPACK. */
static int getrf_panel(int backend, int m, int n, double *a, int lda, int *ipiv) {
    const oz_blas_syms *s = oz_blas(backend);
    if (!s || (!s->dgetrf_new && !s->dgetrf_legacy)) return unavailable(backend);
    if (m < 0 || n < 0) return -1;
    if (!m || !n) return 0;
    if (!a || !ipiv || lda < m) return -1;

    int info = 0;
    if (s->dgetrf_new) {
        s->dgetrf_new(&m, &n, a, &lda, ipiv, &info);
    } else {
        (void)s->dgetrf_legacy(&m, &n, a, &lda, ipiv, &info);
    }
    if (info < 0) return -1;
    for (int j = 0; j < m && j < n; ++j) --ipiv[j];
    return info;
}

static int laswp(int backend, int n, double *a, int lda, int k1, int k2, const int *ipiv) {
    const oz_blas_syms *s = oz_blas(backend);
    if (!s || (!s->dlaswp_new && !s->dlaswp_legacy)) return unavailable(backend);
    if (n < 0 || k1 < 0 || k2 < k1) return -1;
    if (!n || k1 == k2) return 0;
    if (!a || !ipiv || lda < k2) return -1;
    for (int i = k1; i < k2; ++i) {
        if (ipiv[i] < 0 || ipiv[i] >= lda) return -1;
    }

    int stack[1024];
    int *piv = k2 <= 1024 ? stack : malloc((size_t)k2 * sizeof(*piv));
    if (!piv) return -1;
    for (int i = 0; i < k1; ++i) piv[i] = 1;
    for (int i = k1; i < k2; ++i) piv[i] = ipiv[i] + 1;
    int first = k1 + 1, inc = 1;
    if (s->dlaswp_new) {
        s->dlaswp_new(&n, a, &lda, &first, &k2, piv, &inc);
    } else {
        (void)s->dlaswp_legacy(&n, a, &lda, &first, &k2, piv, &inc);
    }
    if (piv != stack) free(piv);
    return 0;
}

static int potrf_lower(int backend, int n, double *a, int lda) {
    const oz_blas_syms *s = oz_blas(backend);
    if (!s || (!s->dpotrf_new && !s->dpotrf_legacy && !s->dpotrf_fortran)) {
        return unavailable(backend);
    }
    if (n < 0) return -1;
    if (!n) return 0;
    if (!a || lda < n) return -1;

    int info = 0;
    char lower = 'L';
    if (s->dpotrf_fortran) {
        s->dpotrf_fortran(&lower, &n, a, &lda, &info, 1);
    } else if (s->dpotrf_new) {
        s->dpotrf_new(&lower, &n, a, &lda, &info);
    } else {
        (void)s->dpotrf_legacy(&lower, &n, a, &lda, &info);
    }
    if (info < 0) return -1;
    /* Report NaN as well as nonpositive pivots, even when the backend
     * accepted an invalid diagonal before its first reported failure. */
    const int checked = info ? info - 1 : n;
    for (int i = 0; i < checked; ++i) {
        if (!(a[(size_t)i * lda + i] > 0.0)) return i + 1;
    }
    return info;
}

static int syrk_lower(int backend, int n, int k, double alpha, const double *a,
                      int lda, double beta, double *c, int ldc) {
    const oz_blas_syms *s = oz_blas(backend);
    if (!s || !s->cblas_dsyrk) return unavailable(backend);
    if (n < 0 || k < 0) return -1;
    if (!n) return 0;
    if (!c || ldc < n) return -1;
    if (alpha == 0.0 || !k) {
        oz_d_scale_lower(n, beta, c, ldc);
        return 0;
    }
    if (!a || lda < n) return -1;
    s->cblas_dsyrk(OZAKI_COL_MAJOR, OZ_CBLAS_LOWER, OZAKI_NO_TRANS,
                   n, k, alpha, a, lda, beta, c, ldc);
    return 0;
}

enum trsm_kind {
    LEFT_LOWER_UNIT, LEFT_UPPER, RIGHT_LOWER_TRANS, LEFT_LOWER_NOTRANS, LEFT_LOWER_TRANS
};

static int trsm(int backend, enum trsm_kind kind, int m, int n,
                const double *a, int lda, double *b, int ldb) {
    static const struct trsm_op { int side, uplo, trans, diag; } ops[] = {
        [LEFT_LOWER_UNIT]    = {OZ_CBLAS_LEFT,  OZ_CBLAS_LOWER, OZAKI_NO_TRANS, OZ_CBLAS_UNIT},
        [LEFT_UPPER]         = {OZ_CBLAS_LEFT,  OZ_CBLAS_UPPER, OZAKI_NO_TRANS, OZ_CBLAS_NON_UNIT},
        [RIGHT_LOWER_TRANS]  = {OZ_CBLAS_RIGHT, OZ_CBLAS_LOWER, OZAKI_TRANS,    OZ_CBLAS_NON_UNIT},
        [LEFT_LOWER_NOTRANS] = {OZ_CBLAS_LEFT,  OZ_CBLAS_LOWER, OZAKI_NO_TRANS, OZ_CBLAS_NON_UNIT},
        [LEFT_LOWER_TRANS]   = {OZ_CBLAS_LEFT,  OZ_CBLAS_LOWER, OZAKI_TRANS,    OZ_CBLAS_NON_UNIT},
    };
    const struct trsm_op op = ops[kind];
    const oz_blas_syms *s = oz_blas(backend);
    if (!s || !s->cblas_dtrsm) return unavailable(backend);
    if (m < 0 || n < 0) return -1;
    if (!m || !n) return 0;
    if (!a || !b || lda < (op.side == OZ_CBLAS_RIGHT ? n : m) || ldb < m) return -1;
    s->cblas_dtrsm(OZAKI_COL_MAJOR, op.side, op.uplo, op.trans, op.diag, m, n, 1.0, a, lda, b, ldb);
    return 0;
}

int ozaki_accel_getrf_panel(int m, int n, double *a, int lda, int *ipiv) {
    return getrf_panel(OZAKI_BACKEND_ACCELERATE, m, n, a, lda, ipiv);
}

int ozaki_openblas_getrf_panel(int m, int n, double *a, int lda, int *ipiv) {
    return getrf_panel(OZAKI_BACKEND_OPENBLAS, m, n, a, lda, ipiv);
}

int ozaki_accel_laswp(int n, double *a, int lda, int k1, int k2, const int *ipiv) {
    return laswp(OZAKI_BACKEND_ACCELERATE, n, a, lda, k1, k2, ipiv);
}

int ozaki_openblas_laswp(int n, double *a, int lda, int k1, int k2, const int *ipiv) {
    return laswp(OZAKI_BACKEND_OPENBLAS, n, a, lda, k1, k2, ipiv);
}

int ozaki_accel_potrf_lower(int n, double *a, int lda) {
    return potrf_lower(OZAKI_BACKEND_ACCELERATE, n, a, lda);
}

int ozaki_openblas_potrf_lower(int n, double *a, int lda) {
    return potrf_lower(OZAKI_BACKEND_OPENBLAS, n, a, lda);
}

int ozaki_accel_syrk_lower(
    int n, int k, double alpha, const double *a, int lda, double beta, double *c, int ldc) {
    return syrk_lower(OZAKI_BACKEND_ACCELERATE, n, k, alpha, a, lda, beta, c, ldc);
}

int ozaki_openblas_syrk_lower(
    int n, int k, double alpha, const double *a, int lda, double beta, double *c, int ldc) {
    return syrk_lower(OZAKI_BACKEND_OPENBLAS, n, k, alpha, a, lda, beta, c, ldc);
}

/* Both public names select the same row of the TRSM table. */
#define DEFINE_TRSM(name, mode)                                                       \
    int ozaki_accel_trsm_##name(                                                      \
        int m, int n, const double *a, int lda, double *b, int ldb) {                  \
        return trsm(OZAKI_BACKEND_ACCELERATE, mode, m, n, a, lda, b, ldb);            \
    }                                                                                 \
    int ozaki_openblas_trsm_##name(                                                   \
        int m, int n, const double *a, int lda, double *b, int ldb) {                  \
        return trsm(OZAKI_BACKEND_OPENBLAS, mode, m, n, a, lda, b, ldb);              \
    }

DEFINE_TRSM(left_lower_unit, LEFT_LOWER_UNIT)
DEFINE_TRSM(left_upper, LEFT_UPPER)
DEFINE_TRSM(right_lower_trans, RIGHT_LOWER_TRANS)
DEFINE_TRSM(left_lower_notrans, LEFT_LOWER_NOTRANS)
DEFINE_TRSM(left_lower_trans, LEFT_LOWER_TRANS)
#undef DEFINE_TRSM
