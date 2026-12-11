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
#include "ozaki_zgemm.h"

#include <ctype.h>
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
    OZ_CBLAS_ROW_MAJOR  = 101,
    OZ_CBLAS_COL_MAJOR  = 102,
    OZ_CBLAS_NO_TRANS   = 111,
    OZ_CBLAS_TRANS      = 112,
    OZ_CBLAS_CONJ_TRANS = 113,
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
typedef char *(*oz_openblas_get_config_fn)(void);
typedef int (*oz_openblas_get_num_threads_fn)(void);
typedef int (*oz_openblas_get_parallel_fn)(void);
typedef void (*oz_openblas_set_num_threads_fn)(int num_threads);

/* ============================================================================
 * Portable Helpers & One-Time Diagnostic Hints
 * ============================================================================ */

static void *oz_dlsym_first(void *handle, const char *s1, const char *s2) {
    void *sym = NULL;
    if (s1) sym = dlsym(handle, s1);
    if (!sym && s2) sym = dlsym(handle, s2);
    return sym;
}

static int oz_contains_icase(const char *haystack, const char *needle) {
    if (!haystack || !needle || needle[0] == '\0') return 0;
    size_t nlen = strlen(needle);
    for (const char *p = haystack; *p != '\0'; p++) {
        size_t i = 0;
        while (i < nlen && p[i] != '\0' &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == nlen) return 1;
    }
    return 0;
}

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

/* ============================================================================
 * Accelerate Dynamic Symbol Resolution (Zero Static Accelerate Linkage)
 * ============================================================================ */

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
} oz_accel_syms_t;

static oz_accel_syms_t g_accel_syms;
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

/* ============================================================================
 * Dynamic LP64 OpenBLAS Resolution (Mutex-Protected, Lazy & Retryable)
 * ============================================================================ */

typedef struct {
    void *handle;
    oz_cblas_dgemm_fn    cblas_dgemm;
    oz_cblas_zgemm_fn    cblas_zgemm;
    oz_cblas_dtrsm_fn    cblas_dtrsm;
    oz_cblas_dsyrk_fn    cblas_dsyrk;
    oz_dgetrf_new_fn     dgetrf;
    oz_dlaswp_new_fn     dlaswp;
    oz_dpotrf_fortran_fn dpotrf;
    int                  has_lapack;
} oz_openblas_syms_t;

static oz_openblas_syms_t g_openblas_syms;
static _Atomic int g_openblas_loaded = 0;
static pthread_mutex_t g_openblas_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_openblas_probed = 0;
static char g_openblas_custom_path[OZ_PATH_BUF_CAP];
static char g_openblas_resolved_path[OZ_PATH_BUF_CAP];
static char g_openblas_last_env_oz[OZ_PATH_BUF_CAP];
static char g_openblas_last_env_ob[OZ_PATH_BUF_CAP];

static void oz_copy_bounded(char *dst, size_t cap, const char *src) {
    if (!src || src[0] == '\0') {
        dst[0] = '\0';
        return;
    }
    size_t len = strlen(src);
    if (len >= cap) {
        len = cap - 1;
    }
    memcpy(dst, src, len);
    dst[len] = '\0';
}

int ozaki_cpu_resource_thread_budget(void) {
    return ozaki_cpu_thread_budget();
}

static void oz_openblas_apply_pcore_thread_cap(void *handle) {
    const int budget = ozaki_cpu_thread_budget();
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

static const char *oz_path_basename(const char *path) {
    if (!path) return "";
    const char *slash = strrchr(path, '/');
    return slash ? (slash + 1) : path;
}

static int oz_openblas_name_is_ilp64(const char *path) {
    const char *base = oz_path_basename(path);
    return oz_contains_icase(base, "openblas64") || oz_contains_icase(base, "ilp64");
}

/* Must be called with g_openblas_mu held. Returns 1 on successful LP64 load. */
static int oz_openblas_try_candidate_locked(const char *cand) {
    if (!cand || cand[0] == '\0') return 0;

    /* ILP64 filename guard (basename-only so ancestor dirs cannot falsely reject LP64) */
    if (oz_openblas_name_is_ilp64(cand)) {
        return 0;
    }

    void *h = dlopen(cand, RTLD_LAZY | RTLD_LOCAL);
    if (!h) return 0;

    /* ILP64 build-config guard */
    oz_openblas_get_config_fn get_cfg = (oz_openblas_get_config_fn)oz_dlsym_first(
        h, "scipy_openblas_get_config", "openblas_get_config");
    if (get_cfg) {
        const char *cfg = get_cfg();
        if (cfg && oz_contains_icase(cfg, "USE64BITINT")) {
            dlclose(h);
            return 0;
        }
    }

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

    oz_openblas_syms_t syms;
    memset(&syms, 0, sizeof(syms));
    syms.handle      = h;
    syms.cblas_dgemm = (oz_cblas_dgemm_fn)sym_dgemm;
    syms.cblas_zgemm = (oz_cblas_zgemm_fn)oz_dlsym_first(h, "scipy_cblas_zgemm", "cblas_zgemm");
    syms.cblas_dtrsm = (oz_cblas_dtrsm_fn)oz_dlsym_first(h, "scipy_cblas_dtrsm", "cblas_dtrsm");
    syms.cblas_dsyrk = (oz_cblas_dsyrk_fn)oz_dlsym_first(h, "scipy_cblas_dsyrk", "cblas_dsyrk");
    syms.dgetrf      = (oz_dgetrf_new_fn)oz_dlsym_first(h, "scipy_dgetrf_", "dgetrf_");
    syms.dlaswp      = (oz_dlaswp_new_fn)oz_dlsym_first(h, "scipy_dlaswp_", "dlaswp_");
    syms.dpotrf      = (oz_dpotrf_fortran_fn)oz_dlsym_first(h, "scipy_dpotrf_", "dpotrf_");
    syms.has_lapack  = (syms.cblas_dgemm != NULL &&
                        syms.cblas_dtrsm != NULL &&
                        syms.cblas_dsyrk != NULL &&
                        syms.dgetrf != NULL &&
                        syms.dlaswp != NULL &&
                        syms.dpotrf != NULL) ? 1 : 0;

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
    if (atomic_load_explicit(&g_openblas_loaded, memory_order_relaxed) == 0) {
        if (!path || path[0] == '\0') {
            g_openblas_custom_path[0] = '\0';
        } else {
            size_t len = strlen(path);
            if (len < sizeof(g_openblas_custom_path)) {
                memcpy(g_openblas_custom_path, path, len + 1);
            } else {
                g_openblas_custom_path[0] = '\0';
            }
        }
        g_openblas_probed = 0;
    }
    pthread_mutex_unlock(&g_openblas_mu);
}

const char *ozaki_cpu_openblas_resolved_path(void) {
    oz_openblas_ensure_init();
    if (atomic_load_explicit(&g_openblas_loaded, memory_order_acquire) == 0) {
        return NULL;
    }
    return (g_openblas_resolved_path[0] != '\0') ? g_openblas_resolved_path : NULL;
}

int ozaki_cpu_openblas_available(void) {
    oz_openblas_ensure_init();
    if (atomic_load_explicit(&g_openblas_loaded, memory_order_acquire) == 0) {
        return 0;
    }
    return (g_openblas_syms.cblas_dgemm != NULL) ? 1 : 0;
}

int ozaki_cpu_openblas_has_lapack(void) {
    oz_openblas_ensure_init();
    if (atomic_load_explicit(&g_openblas_loaded, memory_order_acquire) == 0) {
        return 0;
    }
    return g_openblas_syms.has_lapack ? 1 : 0;
}

int ozaki_cpu_resolve_auto_backend(int need_lapack) {
    if (need_lapack ? ozaki_cpu_openblas_has_lapack() : ozaki_cpu_openblas_available()) {
        return OZAKI_BACKEND_OPENBLAS;
    }
    if (ozaki_cpu_accelerate_available()) {
        return OZAKI_BACKEND_ACCELERATE;
    }
    oz_warn_auto_fallback_minimal();
    return OZAKI_BACKEND_CPU_NEON;
}

int ozaki_cpu_openblas_has_zgemm(void) {
    oz_openblas_ensure_init();
    return atomic_load_explicit(&g_openblas_loaded, memory_order_acquire) != 0 &&
           g_openblas_syms.cblas_zgemm != NULL;
}

int ozaki_cpu_accelerate_has_zgemm(void) {
    oz_accel_ensure_init();
    return g_accel_syms.cblas_zgemm != NULL;
}

int ozaki_cpu_resolve_auto_zgemm_backend(void) {
    if (ozaki_cpu_openblas_has_zgemm()) return OZAKI_BACKEND_OPENBLAS;
    if (ozaki_cpu_accelerate_has_zgemm()) return OZAKI_BACKEND_ACCELERATE;
    oz_warn_auto_fallback_minimal();
    return OZAKI_BACKEND_CPU_NEON;
}

/* ============================================================================
 * Local Helpers (Zero Link Dependency on ozaki_cpu_neon.c)
 * ============================================================================ */

static void oz_scale_c_local(int order, int M, int N, double beta, double *C, int ldc) {
    int outer = (order == OZ_CBLAS_ROW_MAJOR) ? M : N;
    int inner = (order == OZ_CBLAS_ROW_MAJOR) ? N : M;
    size_t stride = (size_t)ldc;

    if (beta == 0.0) {
        for (int o = 0; o < outer; o++) {
            memset(C + (size_t)o * stride, 0, (size_t)inner * sizeof(double));
        }
        return;
    }
    if (beta == 1.0) {
        return;
    }
    for (int o = 0; o < outer; o++) {
        double *row = C + (size_t)o * stride;
        for (int i = 0; i < inner; i++) {
            row[i] *= beta;
        }
    }
}

static void oz_scale_lower_local(int n, double beta, double *C, int ldc) {
    size_t stride = (size_t)ldc;
    if (beta == 0.0) {
        for (int j = 0; j < n; j++) {
            memset(C + (size_t)j * stride + (size_t)j, 0,
                   (size_t)(n - j) * sizeof(double));
        }
        return;
    }
    if (beta == 1.0) {
        return;
    }
    for (int j = 0; j < n; j++) {
        double *col = C + (size_t)j * stride;
        for (int i = j; i < n; i++) {
            col[i] *= beta;
        }
    }
}

static int oz_validate_dgemm_args(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double *C, int ldc,
    int *out_early_return)
{
    *out_early_return = 0;

    if ((order != OZ_CBLAS_ROW_MAJOR && order != OZ_CBLAS_COL_MAJOR) ||
        (trans_a != OZ_CBLAS_NO_TRANS && trans_a != OZ_CBLAS_TRANS) ||
        (trans_b != OZ_CBLAS_NO_TRANS && trans_b != OZ_CBLAS_TRANS) ||
        M < 0 || N < 0 || K < 0) {
        return -1;
    }

    if (M == 0 || N == 0) {
        *out_early_return = 1;
        return 0;
    }

    int min_ldc = (order == OZ_CBLAS_ROW_MAJOR) ? N : M;
    if (!C || ldc < min_ldc) {
        return -1;
    }

    if (alpha == 0.0 || K == 0) {
        *out_early_return = 2;
        return 0;
    }

    int min_lda, min_ldb;
    if (order == OZ_CBLAS_ROW_MAJOR) {
        min_lda = (trans_a == OZ_CBLAS_NO_TRANS) ? K : M;
        min_ldb = (trans_b == OZ_CBLAS_NO_TRANS) ? N : K;
    } else {
        min_lda = (trans_a == OZ_CBLAS_NO_TRANS) ? M : K;
        min_ldb = (trans_b == OZ_CBLAS_NO_TRANS) ? K : N;
    }
    if (!A || !B || lda < min_lda || ldb < min_ldb) {
        return -1;
    }

    return 0;
}

/* ============================================================================
 * Public DGEMM Wrappers
 * ============================================================================ */

int ozaki_cpu_accelerate_available(void) {
    oz_accel_ensure_init();
    return (g_accel_syms.cblas_dgemm != NULL) ? 1 : 0;
}

int ozaki_cpu_accelerate_dgemm(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc)
{
    oz_accel_ensure_init();
    if (!g_accel_syms.cblas_dgemm) return -1;

    int early = 0;
    if (oz_validate_dgemm_args(order, trans_a, trans_b, M, N, K,
                               alpha, A, lda, B, ldb, C, ldc, &early) != 0) {
        return -1;
    }
    if (early == 1) return 0;
    if (early == 2) {
        oz_scale_c_local(order, M, N, beta, C, ldc);
        return 0;
    }

    g_accel_syms.cblas_dgemm(order, trans_a, trans_b, M, N, K,
                             alpha, A, lda, B, ldb, beta, C, ldc);
    return 0;
}

/*
 * Handle non-finite alpha (NaN / +-Inf) without passing Inf into OpenBLAS
 * packing/microkernels: Apple SME OpenBLAS folds alpha into packed A before
 * the K-reduction, turning mixed-sign (+Inf * a) * b sums into NaN instead of
 * alpha * (A @ B) + beta * C0.
 */
static void oz_openblas_dgemm_nonfinite_alpha(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc)
{
    size_t c_rs = (order == OZ_CBLAS_ROW_MAJOR) ? (size_t)ldc : 1u;
    size_t c_cs = (order == OZ_CBLAS_ROW_MAJOR) ? 1u : (size_t)ldc;

    if (isnan(alpha)) {
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                size_t c_idx = (size_t)i * c_rs + (size_t)j * c_cs;
                C[c_idx] = (beta == 0.0) ? alpha : (alpha + beta * C[c_idx]);
            }
        }
        return;
    }

    /* isinf(alpha): compute A @ B safely, then scale by alpha and accumulate beta * C0. */
    uint64_t mn = (uint64_t)M * (uint64_t)N;
    int use_small = (mn <= 65536ULL && mn * (uint64_t)K <= 65536ULL);

    if (!use_small && (size_t)M <= SIZE_MAX / (size_t)N / sizeof(double)) {
        double *tmp = (double *)malloc((size_t)M * (size_t)N * sizeof(double));
        if (tmp) {
            int tmp_ld = (order == OZ_CBLAS_ROW_MAJOR) ? N : M;
            size_t tmp_rs = (order == OZ_CBLAS_ROW_MAJOR) ? (size_t)N : 1u;
            size_t tmp_cs = (order == OZ_CBLAS_ROW_MAJOR) ? 1u : (size_t)M;
            g_openblas_syms.cblas_dgemm(order, trans_a, trans_b, M, N, K,
                                        1.0, A, lda, B, ldb, 0.0, tmp, tmp_ld);
            for (int i = 0; i < M; i++) {
                for (int j = 0; j < N; j++) {
                    double prod = alpha * tmp[(size_t)i * tmp_rs + (size_t)j * tmp_cs];
                    size_t c_idx = (size_t)i * c_rs + (size_t)j * c_cs;
                    C[c_idx] = (beta == 0.0) ? prod : (prod + beta * C[c_idx]);
                }
            }
            free(tmp);
            return;
        }
    }

    size_t a_rs, a_cs, b_rs, b_cs;
    if (order == OZ_CBLAS_ROW_MAJOR) {
        a_rs = (trans_a == OZ_CBLAS_NO_TRANS) ? (size_t)lda : 1u;
        a_cs = (trans_a == OZ_CBLAS_NO_TRANS) ? 1u : (size_t)lda;
        b_rs = (trans_b == OZ_CBLAS_NO_TRANS) ? (size_t)ldb : 1u;
        b_cs = (trans_b == OZ_CBLAS_NO_TRANS) ? 1u : (size_t)ldb;
    } else {
        a_rs = (trans_a == OZ_CBLAS_NO_TRANS) ? 1u : (size_t)lda;
        a_cs = (trans_a == OZ_CBLAS_NO_TRANS) ? (size_t)lda : 1u;
        b_rs = (trans_b == OZ_CBLAS_NO_TRANS) ? 1u : (size_t)ldb;
        b_cs = (trans_b == OZ_CBLAS_NO_TRANS) ? (size_t)ldb : 1u;
    }

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) {
                acc += A[(size_t)i * a_rs + (size_t)k * a_cs] *
                       B[(size_t)k * b_rs + (size_t)j * b_cs];
            }
            double prod = alpha * acc;
            size_t c_idx = (size_t)i * c_rs + (size_t)j * c_cs;
            C[c_idx] = (beta == 0.0) ? prod : (prod + beta * C[c_idx]);
        }
    }
}

int ozaki_cpu_openblas_dgemm(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc)
{
    oz_openblas_ensure_init();
    if (atomic_load_explicit(&g_openblas_loaded, memory_order_acquire) == 0 ||
        !g_openblas_syms.cblas_dgemm) {
        oz_warn_openblas_unavailable();
        return -1;
    }

    int early = 0;
    if (oz_validate_dgemm_args(order, trans_a, trans_b, M, N, K,
                               alpha, A, lda, B, ldb, C, ldc, &early) != 0) {
        return -1;
    }
    if (early == 1) return 0;
    if (early == 2) {
        oz_scale_c_local(order, M, N, beta, C, ldc);
        return 0;
    }
    if (!isfinite(alpha)) {
        oz_openblas_dgemm_nonfinite_alpha(order, trans_a, trans_b, M, N, K,
                                          alpha, A, lda, B, ldb, beta, C, ldc);
        return 0;
    }

    g_openblas_syms.cblas_dgemm(order, trans_a, trans_b, M, N, K,
                                alpha, A, lda, B, ldb, beta, C, ldc);
    return 0;
}

/* ============================================================================
 * Public ZGEMM Wrappers (Accelerate & OpenBLAS, Zero Static Accelerate Linkage)
 * ============================================================================ */

/* Avoid evaluating 0.0 * (+-Inf) when scalar s is pure-real or pure-imag,
 * matching Apple Accelerate's cblas_zgemm$NEWLAPACK and Metal/soft-FP64 epilogues. */
static inline ozaki_complex64_t oz_z_scale_elem(ozaki_complex64_t s, ozaki_complex64_t z) {
    ozaki_complex64_t out;
    if (s.im == 0.0) {
        if (s.re == 1.0) {
            return z;
        }
        if (s.re == -1.0) {
            out.re = -z.re;
            out.im = -z.im;
            return out;
        }
        out.re = s.re * z.re;
        out.im = s.re * z.im;
        return out;
    }
    if (s.re == 0.0) {
        out.re = (-s.im) * z.im;
        out.im = s.im * z.re;
        return out;
    }
    out.re = s.re * z.re - s.im * z.im;
    out.im = s.re * z.im + s.im * z.re;
    return out;
}

static void oz_scale_z_local(
    int order, int M, int N,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc)
{
    int outer = (order == OZ_CBLAS_ROW_MAJOR) ? M : N;
    int inner = (order == OZ_CBLAS_ROW_MAJOR) ? N : M;
    size_t stride = (size_t)ldc;

    if (beta.re == 0.0 && beta.im == 0.0) {
        for (int o = 0; o < outer; o++) {
            memset(C + (size_t)o * stride, 0, (size_t)inner * sizeof(ozaki_complex64_t));
        }
        return;
    }
    if (beta.re == 1.0 && beta.im == 0.0) {
        return;
    }
    if (beta.im == 0.0) {
        if (beta.re == -1.0) {
            for (int o = 0; o < outer; o++) {
                ozaki_complex64_t *row = C + (size_t)o * stride;
                for (int i = 0; i < inner; i++) {
                    row[i].re = -row[i].re;
                    row[i].im = -row[i].im;
                }
            }
            return;
        }
        for (int o = 0; o < outer; o++) {
            ozaki_complex64_t *row = C + (size_t)o * stride;
            for (int i = 0; i < inner; i++) {
                row[i].re = beta.re * row[i].re;
                row[i].im = beta.re * row[i].im;
            }
        }
        return;
    }
    if (beta.re == 0.0) {
        double neg_bi = -beta.im;
        for (int o = 0; o < outer; o++) {
            ozaki_complex64_t *row = C + (size_t)o * stride;
            for (int i = 0; i < inner; i++) {
                double cr = row[i].re;
                double ci = row[i].im;
                row[i].re = neg_bi * ci;
                row[i].im = beta.im * cr;
            }
        }
        return;
    }
    for (int o = 0; o < outer; o++) {
        ozaki_complex64_t *row = C + (size_t)o * stride;
        for (int i = 0; i < inner; i++) {
            double cr = row[i].re;
            double ci = row[i].im;
            row[i].re = beta.re * cr - beta.im * ci;
            row[i].im = beta.re * ci + beta.im * cr;
        }
    }
}

static int oz_validate_zgemm_args(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t *C, int ldc,
    int *out_early_return)
{
    *out_early_return = 0;

    if ((order != OZ_CBLAS_ROW_MAJOR && order != OZ_CBLAS_COL_MAJOR) ||
        (trans_a != OZ_CBLAS_NO_TRANS && trans_a != OZ_CBLAS_TRANS && trans_a != OZ_CBLAS_CONJ_TRANS) ||
        (trans_b != OZ_CBLAS_NO_TRANS && trans_b != OZ_CBLAS_TRANS && trans_b != OZ_CBLAS_CONJ_TRANS) ||
        M < 0 || N < 0 || K < 0) {
        return -1;
    }

    if (M == 0 || N == 0) {
        *out_early_return = 1;
        return 0;
    }

    int min_ldc = (order == OZ_CBLAS_ROW_MAJOR) ? N : M;
    if (!C || ldc < min_ldc) {
        return -1;
    }

    if ((alpha.re == 0.0 && alpha.im == 0.0) || K == 0) {
        *out_early_return = 2;
        return 0;
    }

    int min_lda, min_ldb;
    if (order == OZ_CBLAS_ROW_MAJOR) {
        min_lda = (trans_a == OZ_CBLAS_NO_TRANS) ? K : M;
        min_ldb = (trans_b == OZ_CBLAS_NO_TRANS) ? N : K;
    } else {
        min_lda = (trans_a == OZ_CBLAS_NO_TRANS) ? M : K;
        min_ldb = (trans_b == OZ_CBLAS_NO_TRANS) ? K : N;
    }
    if (!A || !B || lda < min_lda || ldb < min_ldb) {
        return -1;
    }

    return 0;
}

static void oz_zgemm_nonfinite_alpha_safe(
    oz_cblas_zgemm_fn fn_zgemm,
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc)
{
    size_t c_rs = (order == OZ_CBLAS_ROW_MAJOR) ? (size_t)ldc : 1u;
    size_t c_cs = (order == OZ_CBLAS_ROW_MAJOR) ? 1u : (size_t)ldc;
    int beta_zero = (beta.re == 0.0 && beta.im == 0.0);

    if (isnan(alpha.re) && isnan(alpha.im)) {
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                size_t c_idx = (size_t)i * c_rs + (size_t)j * c_cs;
                if (beta_zero) {
                    C[c_idx].re = alpha.re;
                    C[c_idx].im = alpha.im;
                } else {
                    ozaki_complex64_t bc = oz_z_scale_elem(beta, C[c_idx]);
                    C[c_idx].re = alpha.re + bc.re;
                    C[c_idx].im = alpha.im + bc.im;
                }
            }
        }
        return;
    }

    /* Compute op(A) @ op(B) safely with alpha = (1, 0), then multiply by alpha and add beta * C0. */
    uint64_t mn = (uint64_t)M * (uint64_t)N;
    int use_small = (mn <= 32768ULL && mn * (uint64_t)K <= 65536ULL);

    if (fn_zgemm && !use_small &&
        (size_t)M <= SIZE_MAX / (size_t)N / sizeof(ozaki_complex64_t)) {
        ozaki_complex64_t *tmp = (ozaki_complex64_t *)malloc(
            (size_t)M * (size_t)N * sizeof(ozaki_complex64_t));
        if (tmp) {
            int tmp_ld = (order == OZ_CBLAS_ROW_MAJOR) ? N : M;
            size_t tmp_rs = (order == OZ_CBLAS_ROW_MAJOR) ? (size_t)N : 1u;
            size_t tmp_cs = (order == OZ_CBLAS_ROW_MAJOR) ? 1u : (size_t)M;
            ozaki_complex64_t one = {1.0, 0.0};
            ozaki_complex64_t zero = {0.0, 0.0};
            fn_zgemm(order, trans_a, trans_b, M, N, K,
                     &one, A, lda, B, ldb, &zero, tmp, tmp_ld);
            for (int i = 0; i < M; i++) {
                for (int j = 0; j < N; j++) {
                    ozaki_complex64_t t = tmp[(size_t)i * tmp_rs + (size_t)j * tmp_cs];
                    ozaki_complex64_t p = oz_z_scale_elem(alpha, t);
                    size_t c_idx = (size_t)i * c_rs + (size_t)j * c_cs;
                    if (beta_zero) {
                        C[c_idx] = p;
                    } else {
                        ozaki_complex64_t bc = oz_z_scale_elem(beta, C[c_idx]);
                        C[c_idx].re = p.re + bc.re;
                        C[c_idx].im = p.im + bc.im;
                    }
                }
            }
            free(tmp);
            return;
        }
    }

    size_t a_rs, a_cs, b_rs, b_cs;
    if (order == OZ_CBLAS_ROW_MAJOR) {
        a_rs = (trans_a == OZ_CBLAS_NO_TRANS) ? (size_t)lda : 1u;
        a_cs = (trans_a == OZ_CBLAS_NO_TRANS) ? 1u : (size_t)lda;
        b_rs = (trans_b == OZ_CBLAS_NO_TRANS) ? (size_t)ldb : 1u;
        b_cs = (trans_b == OZ_CBLAS_NO_TRANS) ? 1u : (size_t)ldb;
    } else {
        a_rs = (trans_a == OZ_CBLAS_NO_TRANS) ? 1u : (size_t)lda;
        a_cs = (trans_a == OZ_CBLAS_NO_TRANS) ? (size_t)lda : 1u;
        b_rs = (trans_b == OZ_CBLAS_NO_TRANS) ? 1u : (size_t)ldb;
        b_cs = (trans_b == OZ_CBLAS_NO_TRANS) ? (size_t)ldb : 1u;
    }
    int conj_a = (trans_a == OZ_CBLAS_CONJ_TRANS);
    int conj_b = (trans_b == OZ_CBLAS_CONJ_TRANS);

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            double acc_r = 0.0, acc_i = 0.0;
            for (int k = 0; k < K; k++) {
                ozaki_complex64_t av = A[(size_t)i * a_rs + (size_t)k * a_cs];
                ozaki_complex64_t bv = B[(size_t)k * b_rs + (size_t)j * b_cs];
                if (conj_a) av.im = -av.im;
                if (conj_b) bv.im = -bv.im;
                acc_r += av.re * bv.re - av.im * bv.im;
                acc_i += av.re * bv.im + av.im * bv.re;
            }
            ozaki_complex64_t acc = {acc_r, acc_i};
            ozaki_complex64_t p = oz_z_scale_elem(alpha, acc);
            size_t c_idx = (size_t)i * c_rs + (size_t)j * c_cs;
            if (beta_zero) {
                C[c_idx] = p;
            } else {
                ozaki_complex64_t bc = oz_z_scale_elem(beta, C[c_idx]);
                C[c_idx].re = p.re + bc.re;
                C[c_idx].im = p.im + bc.im;
            }
        }
    }
}

int ozaki_cpu_accelerate_zgemm(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc)
{
    if (!ozaki_cpu_accelerate_has_zgemm()) return -1;

    int early = 0;
    if (oz_validate_zgemm_args(order, trans_a, trans_b, M, N, K,
                               alpha, A, lda, B, ldb, C, ldc, &early) != 0) {
        return -1;
    }
    if (early == 1) return 0;
    if (early == 2) {
        oz_scale_z_local(order, M, N, beta, C, ldc);
        return 0;
    }
    if (!isfinite(alpha.re) || !isfinite(alpha.im)) {
        oz_zgemm_nonfinite_alpha_safe(g_accel_syms.cblas_zgemm,
                                      order, trans_a, trans_b, M, N, K,
                                      alpha, A, lda, B, ldb, beta, C, ldc);
        return 0;
    }

    g_accel_syms.cblas_zgemm(order, trans_a, trans_b, M, N, K,
                             &alpha, A, lda, B, ldb, &beta, C, ldc);
    return 0;
}

int ozaki_cpu_openblas_zgemm(
    int order, int trans_a, int trans_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc)
{
    if (!ozaki_cpu_openblas_has_zgemm()) {
        oz_warn_openblas_unavailable();
        return -1;
    }

    int early = 0;
    if (oz_validate_zgemm_args(order, trans_a, trans_b, M, N, K,
                               alpha, A, lda, B, ldb, C, ldc, &early) != 0) {
        return -1;
    }
    if (early == 1) return 0;
    if (early == 2) {
        oz_scale_z_local(order, M, N, beta, C, ldc);
        return 0;
    }
    if (!isfinite(alpha.re) || !isfinite(alpha.im)) {
        oz_zgemm_nonfinite_alpha_safe(g_openblas_syms.cblas_zgemm,
                                      order, trans_a, trans_b, M, N, K,
                                      alpha, A, lda, B, ldb, beta, C, ldc);
        return 0;
    }

    g_openblas_syms.cblas_zgemm(order, trans_a, trans_b, M, N, K,
                                &alpha, A, lda, B, ldb, &beta, C, ldc);
    return 0;
}

/* ============================================================================
 * Public Accelerate Solver Panel & Triangular Primitives (ColMajor, 0-based ipiv)
 * ============================================================================ */

int ozaki_accel_getrf_panel(int m, int n, double *A, int lda, int *ipiv) {
    oz_accel_ensure_init();
    if (!g_accel_syms.dgetrf_new && !g_accel_syms.dgetrf_legacy) return -1;
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!A || !ipiv || lda < m) return -1;

    int m_i = m;
    int n_i = n;
    int lda_i = lda;
    int info = 0;

    if (g_accel_syms.dgetrf_new) {
        g_accel_syms.dgetrf_new(&m_i, &n_i, A, &lda_i, ipiv, &info);
    } else {
        (void)g_accel_syms.dgetrf_legacy(&m_i, &n_i, A, &lda_i, ipiv, &info);
    }

    if (info < 0) return -1;

    /* Convert Fortran 1-based pivot indices to 0-based convention */
    int k_min = (m < n) ? m : n;
    for (int j = 0; j < k_min; j++) {
        ipiv[j] -= 1;
    }
    return info;
}

int ozaki_accel_laswp(int n, double *A, int lda, int k1, int k2, const int *ipiv) {
    oz_accel_ensure_init();
    if (!g_accel_syms.dlaswp_new && !g_accel_syms.dlaswp_legacy) return -1;
    if (n < 0 || k1 < 0 || k2 < k1) return -1;
    if (n == 0 || k1 == k2) return 0;
    if (!A || !ipiv || lda < k2) return -1;

    for (int i = k1; i < k2; i++) {
        if (ipiv[i] < 0 || ipiv[i] >= lda) return -1;
    }

    int stack_ipiv[1024];
    int *ipiv_1based = stack_ipiv;
    if (k2 > 1024) {
        ipiv_1based = (int *)malloc((size_t)k2 * sizeof(int));
        if (!ipiv_1based) return -1;
    }

    for (int i = 0; i < k1; i++) {
        ipiv_1based[i] = 1;
    }
    for (int i = k1; i < k2; i++) {
        ipiv_1based[i] = ipiv[i] + 1;
    }

    int n_i = n;
    int lda_i = lda;
    int k1_1based = k1 + 1;
    int k2_1based = k2;
    int incx = 1;

    if (g_accel_syms.dlaswp_new) {
        g_accel_syms.dlaswp_new(&n_i, A, &lda_i, &k1_1based, &k2_1based, ipiv_1based, &incx);
    } else {
        (void)g_accel_syms.dlaswp_legacy(&n_i, A, &lda_i, &k1_1based, &k2_1based, ipiv_1based, &incx);
    }

    if (ipiv_1based != stack_ipiv) {
        free(ipiv_1based);
    }
    return 0;
}

int ozaki_accel_trsm_left_lower_unit(
    int m, int n, const double *L, int ldl, double *B, int ldb)
{
    oz_accel_ensure_init();
    if (!g_accel_syms.cblas_dtrsm) return -1;
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!L || !B || ldl < m || ldb < m) return -1;

    g_accel_syms.cblas_dtrsm(
        OZ_CBLAS_COL_MAJOR, OZ_CBLAS_LEFT, OZ_CBLAS_LOWER,
        OZ_CBLAS_NO_TRANS, OZ_CBLAS_UNIT,
        m, n, 1.0, L, ldl, B, ldb);
    return 0;
}

int ozaki_accel_trsm_left_upper(
    int m, int n, const double *U, int ldu, double *B, int ldb)
{
    oz_accel_ensure_init();
    if (!g_accel_syms.cblas_dtrsm) return -1;
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!U || !B || ldu < m || ldb < m) return -1;

    g_accel_syms.cblas_dtrsm(
        OZ_CBLAS_COL_MAJOR, OZ_CBLAS_LEFT, OZ_CBLAS_UPPER,
        OZ_CBLAS_NO_TRANS, OZ_CBLAS_NON_UNIT,
        m, n, 1.0, U, ldu, B, ldb);
    return 0;
}

int ozaki_accel_potrf_lower(int n, double *A, int lda) {
    oz_accel_ensure_init();
    if (!g_accel_syms.dpotrf_new && !g_accel_syms.dpotrf_legacy) return -1;
    if (n < 0) return -1;
    if (n == 0) return 0;
    if (!A || lda < n) return -1;

    char uplo = 'L';
    int n_i = n;
    int lda_i = lda;
    int info = 0;

    if (g_accel_syms.dpotrf_new) {
        g_accel_syms.dpotrf_new(&uplo, &n_i, A, &lda_i, &info);
    } else {
        (void)g_accel_syms.dpotrf_legacy(&uplo, &n_i, A, &lda_i, &info);
    }
    if (info < 0) return -1;
    int check_lim = (info == 0) ? n : (info - 1);
    for (int i = 0; i < check_lim; i++) {
        double d = A[(size_t)i * (size_t)lda + (size_t)i];
        if (!(d > 0.0)) return i + 1;
    }
    return info;
}

int ozaki_accel_trsm_right_lower_trans(
    int m, int n, const double *L, int ldl, double *B, int ldb)
{
    oz_accel_ensure_init();
    if (!g_accel_syms.cblas_dtrsm) return -1;
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!L || !B || ldl < n || ldb < m) return -1;

    g_accel_syms.cblas_dtrsm(
        OZ_CBLAS_COL_MAJOR, OZ_CBLAS_RIGHT, OZ_CBLAS_LOWER,
        OZ_CBLAS_TRANS, OZ_CBLAS_NON_UNIT,
        m, n, 1.0, L, ldl, B, ldb);
    return 0;
}

int ozaki_accel_trsm_left_lower_notrans(
    int m, int n, const double *L, int ldl, double *B, int ldb)
{
    oz_accel_ensure_init();
    if (!g_accel_syms.cblas_dtrsm) return -1;
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!L || !B || ldl < m || ldb < m) return -1;

    g_accel_syms.cblas_dtrsm(
        OZ_CBLAS_COL_MAJOR, OZ_CBLAS_LEFT, OZ_CBLAS_LOWER,
        OZ_CBLAS_NO_TRANS, OZ_CBLAS_NON_UNIT,
        m, n, 1.0, L, ldl, B, ldb);
    return 0;
}

int ozaki_accel_trsm_left_lower_trans(
    int m, int n, const double *L, int ldl, double *B, int ldb)
{
    oz_accel_ensure_init();
    if (!g_accel_syms.cblas_dtrsm) return -1;
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!L || !B || ldl < m || ldb < m) return -1;

    g_accel_syms.cblas_dtrsm(
        OZ_CBLAS_COL_MAJOR, OZ_CBLAS_LEFT, OZ_CBLAS_LOWER,
        OZ_CBLAS_TRANS, OZ_CBLAS_NON_UNIT,
        m, n, 1.0, L, ldl, B, ldb);
    return 0;
}

int ozaki_accel_syrk_lower(
    int n, int k,
    double alpha, const double *A, int lda,
    double beta, double *C, int ldc)
{
    oz_accel_ensure_init();
    if (!g_accel_syms.cblas_dsyrk) return -1;
    if (n < 0 || k < 0) return -1;
    if (n == 0) return 0;
    if (!C || ldc < n) return -1;

    if (alpha == 0.0 || k == 0) {
        oz_scale_lower_local(n, beta, C, ldc);
        return 0;
    }

    if (!A || lda < n) return -1;

    g_accel_syms.cblas_dsyrk(
        OZ_CBLAS_COL_MAJOR, OZ_CBLAS_LOWER, OZ_CBLAS_NO_TRANS,
        n, k, alpha, A, lda, beta, C, ldc);
    return 0;
}

/* ============================================================================
 * Public OpenBLAS Solver Panel & Triangular Primitives (ColMajor, 0-based ipiv)
 * ============================================================================ */

int ozaki_openblas_getrf_panel(int m, int n, double *A, int lda, int *ipiv) {
    oz_openblas_ensure_init();
    if (atomic_load_explicit(&g_openblas_loaded, memory_order_acquire) == 0 ||
        !g_openblas_syms.dgetrf) {
        oz_warn_openblas_unavailable();
        return -1;
    }
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!A || !ipiv || lda < m) return -1;

    int m_i = m;
    int n_i = n;
    int lda_i = lda;
    int info = 0;

    g_openblas_syms.dgetrf(&m_i, &n_i, A, &lda_i, ipiv, &info);
    if (info < 0) return -1;

    /* Convert Fortran 1-based pivot indices to 0-based convention */
    int k_min = (m < n) ? m : n;
    for (int j = 0; j < k_min; j++) {
        ipiv[j] -= 1;
    }
    return info;
}

int ozaki_openblas_laswp(int n, double *A, int lda, int k1, int k2, const int *ipiv) {
    oz_openblas_ensure_init();
    if (atomic_load_explicit(&g_openblas_loaded, memory_order_acquire) == 0 ||
        !g_openblas_syms.dlaswp) {
        oz_warn_openblas_unavailable();
        return -1;
    }
    if (n < 0 || k1 < 0 || k2 < k1) return -1;
    if (n == 0 || k1 == k2) return 0;
    if (!A || !ipiv || lda < k2) return -1;

    for (int i = k1; i < k2; i++) {
        if (ipiv[i] < 0 || ipiv[i] >= lda) return -1;
    }

    int stack_ipiv[1024];
    int *ipiv_1based = stack_ipiv;
    if (k2 > 1024) {
        ipiv_1based = (int *)malloc((size_t)k2 * sizeof(int));
        if (!ipiv_1based) return -1;
    }

    for (int i = 0; i < k1; i++) {
        ipiv_1based[i] = 1;
    }
    for (int i = k1; i < k2; i++) {
        ipiv_1based[i] = ipiv[i] + 1;
    }

    int n_i = n;
    int lda_i = lda;
    int k1_1based = k1 + 1;
    int k2_1based = k2;
    int incx = 1;

    g_openblas_syms.dlaswp(&n_i, A, &lda_i, &k1_1based, &k2_1based, ipiv_1based, &incx);

    if (ipiv_1based != stack_ipiv) {
        free(ipiv_1based);
    }
    return 0;
}

int ozaki_openblas_trsm_left_lower_unit(
    int m, int n, const double *L, int ldl, double *B, int ldb)
{
    oz_openblas_ensure_init();
    if (atomic_load_explicit(&g_openblas_loaded, memory_order_acquire) == 0 ||
        !g_openblas_syms.cblas_dtrsm) {
        oz_warn_openblas_unavailable();
        return -1;
    }
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!L || !B || ldl < m || ldb < m) return -1;

    g_openblas_syms.cblas_dtrsm(
        OZ_CBLAS_COL_MAJOR, OZ_CBLAS_LEFT, OZ_CBLAS_LOWER,
        OZ_CBLAS_NO_TRANS, OZ_CBLAS_UNIT,
        m, n, 1.0, L, ldl, B, ldb);
    return 0;
}

int ozaki_openblas_trsm_left_upper(
    int m, int n, const double *U, int ldu, double *B, int ldb)
{
    oz_openblas_ensure_init();
    if (atomic_load_explicit(&g_openblas_loaded, memory_order_acquire) == 0 ||
        !g_openblas_syms.cblas_dtrsm) {
        oz_warn_openblas_unavailable();
        return -1;
    }
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!U || !B || ldu < m || ldb < m) return -1;

    g_openblas_syms.cblas_dtrsm(
        OZ_CBLAS_COL_MAJOR, OZ_CBLAS_LEFT, OZ_CBLAS_UPPER,
        OZ_CBLAS_NO_TRANS, OZ_CBLAS_NON_UNIT,
        m, n, 1.0, U, ldu, B, ldb);
    return 0;
}

int ozaki_openblas_potrf_lower(int n, double *A, int lda) {
    oz_openblas_ensure_init();
    if (atomic_load_explicit(&g_openblas_loaded, memory_order_acquire) == 0 ||
        !g_openblas_syms.dpotrf) {
        oz_warn_openblas_unavailable();
        return -1;
    }
    if (n < 0) return -1;
    if (n == 0) return 0;
    if (!A || lda < n) return -1;

    char uplo = 'L';
    int n_i = n;
    int lda_i = lda;
    int info = 0;

    g_openblas_syms.dpotrf(&uplo, &n_i, A, &lda_i, &info, (size_t)1);
    if (info < 0) return -1;

    /*
     * OpenBLAS dpotrf_ checks (diag <= 0.0), which silently passes NaN
     * diagonals and returns info=0. Verify every factored diagonal is > 0.0
     * so NaN diagonals (initial or factorization-induced) return exact 1-based info.
     */
    int scan_limit = (info > 0 && info <= n) ? (info - 1) : n;
    for (int j = 0; j < scan_limit; j++) {
        double diag = A[(size_t)j + (size_t)j * (size_t)lda];
        if (!(diag > 0.0)) {
            return j + 1;
        }
    }
    return info;
}

int ozaki_openblas_trsm_right_lower_trans(
    int m, int n, const double *L, int ldl, double *B, int ldb)
{
    oz_openblas_ensure_init();
    if (atomic_load_explicit(&g_openblas_loaded, memory_order_acquire) == 0 ||
        !g_openblas_syms.cblas_dtrsm) {
        oz_warn_openblas_unavailable();
        return -1;
    }
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!L || !B || ldl < n || ldb < m) return -1;

    g_openblas_syms.cblas_dtrsm(
        OZ_CBLAS_COL_MAJOR, OZ_CBLAS_RIGHT, OZ_CBLAS_LOWER,
        OZ_CBLAS_TRANS, OZ_CBLAS_NON_UNIT,
        m, n, 1.0, L, ldl, B, ldb);
    return 0;
}

int ozaki_openblas_trsm_left_lower_notrans(
    int m, int n, const double *L, int ldl, double *B, int ldb)
{
    oz_openblas_ensure_init();
    if (atomic_load_explicit(&g_openblas_loaded, memory_order_acquire) == 0 ||
        !g_openblas_syms.cblas_dtrsm) {
        oz_warn_openblas_unavailable();
        return -1;
    }
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!L || !B || ldl < m || ldb < m) return -1;

    g_openblas_syms.cblas_dtrsm(
        OZ_CBLAS_COL_MAJOR, OZ_CBLAS_LEFT, OZ_CBLAS_LOWER,
        OZ_CBLAS_NO_TRANS, OZ_CBLAS_NON_UNIT,
        m, n, 1.0, L, ldl, B, ldb);
    return 0;
}

int ozaki_openblas_trsm_left_lower_trans(
    int m, int n, const double *L, int ldl, double *B, int ldb)
{
    oz_openblas_ensure_init();
    if (atomic_load_explicit(&g_openblas_loaded, memory_order_acquire) == 0 ||
        !g_openblas_syms.cblas_dtrsm) {
        oz_warn_openblas_unavailable();
        return -1;
    }
    if (m < 0 || n < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (!L || !B || ldl < m || ldb < m) return -1;

    g_openblas_syms.cblas_dtrsm(
        OZ_CBLAS_COL_MAJOR, OZ_CBLAS_LEFT, OZ_CBLAS_LOWER,
        OZ_CBLAS_TRANS, OZ_CBLAS_NON_UNIT,
        m, n, 1.0, L, ldl, B, ldb);
    return 0;
}

int ozaki_openblas_syrk_lower(
    int n, int k,
    double alpha, const double *A, int lda,
    double beta, double *C, int ldc)
{
    oz_openblas_ensure_init();
    if (atomic_load_explicit(&g_openblas_loaded, memory_order_acquire) == 0 ||
        !g_openblas_syms.cblas_dsyrk) {
        oz_warn_openblas_unavailable();
        return -1;
    }
    if (n < 0 || k < 0) return -1;
    if (n == 0) return 0;
    if (!C || ldc < n) return -1;

    if (alpha == 0.0 || k == 0) {
        oz_scale_lower_local(n, beta, C, ldc);
        return 0;
    }

    if (!A || lda < n) return -1;

    g_openblas_syms.cblas_dsyrk(
        OZ_CBLAS_COL_MAJOR, OZ_CBLAS_LOWER, OZ_CBLAS_NO_TRANS,
        n, k, alpha, A, lda, beta, C, ldc);
    return 0;
}
