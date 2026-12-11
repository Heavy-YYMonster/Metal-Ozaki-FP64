/*
 * Optional OpenBLAS / scipy_openblas32 DYLD_INSERT_LIBRARIES interposer.
 *
 * Carries ZERO Accelerate.framework linkage (verified via `otool -L`).
 *
 * Default build (standalone):
 *   Intercepts OpenBLAS and scipy_openblas32 CBLAS / Fortran GEMM symbols in
 *   -Wl,-flat_namespace binaries and dlsym(RTLD_DEFAULT, ...) lookups.
 *   Resolves each underlying symbol independently (per-symbol atomic cache) via:
 *     1. dlsym(RTLD_NEXT, sym_name)
 *     2. Loaded dyld image scan (_dyld_image_count + dlopen(..., RTLD_NOLOAD))
 *        — Pass 1: loaded images containing "openblas" (case-insensitive)
 *        — Pass 2: remaining non-skipped loaded images
 *     3. External LP64 OpenBLAS path probe (OZAKI_OPENBLAS_DYLIB, OPENBLAS_DYLIB,
 *        Homebrew, libopenblas.dylib), continuing until a candidate exports sym_name.
 *   Never silently drops a GEMM call: aborts with an explicit stderr diagnostic
 *   if no underlying symbol can be resolved.
 *
 * Optional TWOLEVEL build (-DOZAKI_OPENBLAS_TWOLEVEL_INTERPOSE, plus optional
 * -DOZAKI_OPENBLAS_TWOLEVEL_SCIPY for scipy_openblas32):
 *   Emits Mach-O __DATA,__interpose entries bound directly against a user-linked
 *   OpenBLAS dylib for standard arm64 TWOLEVEL binaries on dyld4.
 */

#include "ozaki_interpose_common.h"

#ifdef __APPLE__
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#endif

#ifdef OZAKI_OPENBLAS_TWOLEVEL_INTERPOSE

#define OZ_OB_DYLD_INTERPOSE(_replacement, _replacee)                       \
    __attribute__((used)) static struct {                                   \
        const void *replacement;                                            \
        const void *replacee;                                               \
    } _oz_ob_interpose_##_replacement                                       \
        __attribute__((section("__DATA,__interpose"))) = {                  \
            (const void *)(unsigned long)&_replacement,                     \
            (const void *)(unsigned long)&_replacee                         \
        }

#ifdef OZAKI_OPENBLAS_TWOLEVEL_SCIPY
#define OZ_OB_SYM_CBLAS_DGEMM  "_scipy_cblas_dgemm"
#define OZ_OB_SYM_CBLAS_ZGEMM  "_scipy_cblas_zgemm"
#define OZ_OB_SYM_DGEMM        "_scipy_dgemm_"
#define OZ_OB_SYM_ZGEMM        "_scipy_zgemm_"
#define OZ_OB_NAME_CBLAS_DGEMM "scipy_cblas_dgemm"
#define OZ_OB_NAME_CBLAS_ZGEMM "scipy_cblas_zgemm"
#define OZ_OB_NAME_DGEMM       "scipy_dgemm_"
#define OZ_OB_NAME_ZGEMM       "scipy_zgemm_"
#else
#define OZ_OB_SYM_CBLAS_DGEMM  "_cblas_dgemm"
#define OZ_OB_SYM_CBLAS_ZGEMM  "_cblas_zgemm"
#define OZ_OB_SYM_DGEMM        "_dgemm_"
#define OZ_OB_SYM_ZGEMM        "_zgemm_"
#define OZ_OB_NAME_CBLAS_DGEMM "cblas_dgemm"
#define OZ_OB_NAME_CBLAS_ZGEMM "cblas_zgemm"
#define OZ_OB_NAME_DGEMM       "dgemm_"
#define OZ_OB_NAME_ZGEMM       "zgemm_"
#endif

extern void oz_ob_real_cblas_dgemm(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc)
    __asm(OZ_OB_SYM_CBLAS_DGEMM);

extern void oz_ob_real_cblas_zgemm(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    const void *alpha, const void *A, int lda,
    const void *B, int ldb,
    const void *beta, void *C, int ldc)
    __asm(OZ_OB_SYM_CBLAS_ZGEMM);

extern void oz_ob_real_dgemm(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const double *alpha, const double *a, const int *lda,
    const double *b, const int *ldb,
    const double *beta, double *c, const int *ldc,
    size_t transa_len, size_t transb_len)
    __asm(OZ_OB_SYM_DGEMM);

extern void oz_ob_real_zgemm(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const void *alpha, const void *a, const int *lda,
    const void *b, const int *ldb,
    const void *beta, void *c, const int *ldc,
    size_t transa_len, size_t transb_len)
    __asm(OZ_OB_SYM_ZGEMM);

static void oz_ob_tl_cblas_dgemm(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc)
{
    if (g_ozaki_in_interpose) {
        oz_ob_real_cblas_dgemm(Order, TransA, TransB, M, N, K,
                               alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    g_ozaki_in_interpose++;
    if (!oz_ip_try_dgemm(OZ_OB_NAME_CBLAS_DGEMM, Order, TransA, TransB,
                         (int64_t)M, (int64_t)N, (int64_t)K,
                         alpha, A, (int64_t)lda, B, (int64_t)ldb,
                         beta, C, (int64_t)ldc)) {
        oz_ob_real_cblas_dgemm(Order, TransA, TransB, M, N, K,
                               alpha, A, lda, B, ldb, beta, C, ldc);
    }
    g_ozaki_in_interpose--;
}

static void oz_ob_tl_cblas_zgemm(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    const void *alpha, const void *A, int lda,
    const void *B, int ldb,
    const void *beta, void *C, int ldc)
{
    if (g_ozaki_in_interpose) {
        oz_ob_real_cblas_zgemm(Order, TransA, TransB, M, N, K,
                               alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    g_ozaki_in_interpose++;
    if (!oz_ip_try_zgemm(OZ_OB_NAME_CBLAS_ZGEMM, Order, TransA, TransB,
                         (int64_t)M, (int64_t)N, (int64_t)K,
                         alpha, A, (int64_t)lda, B, (int64_t)ldb,
                         beta, C, (int64_t)ldc)) {
        oz_ob_real_cblas_zgemm(Order, TransA, TransB, M, N, K,
                               alpha, A, lda, B, ldb, beta, C, ldc);
    }
    g_ozaki_in_interpose--;
}

static void oz_ob_tl_dgemm(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const double *alpha, const double *a, const int *lda,
    const double *b, const int *ldb,
    const double *beta, double *c, const int *ldc)
{
    if (g_ozaki_in_interpose || !transa || !transb || !m || !n || !k ||
        !alpha || !lda || !ldb || !beta || !ldc) {
        g_ozaki_in_interpose++;
        oz_ob_real_dgemm(transa, transb, m, n, k,
                         alpha, a, lda, b, ldb, beta, c, ldc, 1, 1);
        g_ozaki_in_interpose--;
        return;
    }
    int ta = oz_ip_fortran_trans_to_cblas(*transa, 0);
    int tb = oz_ip_fortran_trans_to_cblas(*transb, 0);
    g_ozaki_in_interpose++;
    if (ta < 0 || tb < 0 ||
        !oz_ip_try_dgemm(OZ_OB_NAME_DGEMM, OZAKI_COL_MAJOR, ta, tb,
                         (int64_t)(*m), (int64_t)(*n), (int64_t)(*k),
                         *alpha, a, (int64_t)(*lda), b, (int64_t)(*ldb),
                         *beta, c, (int64_t)(*ldc))) {
        oz_ob_real_dgemm(transa, transb, m, n, k,
                         alpha, a, lda, b, ldb, beta, c, ldc, 1, 1);
    }
    g_ozaki_in_interpose--;
}

static void oz_ob_tl_zgemm(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const void *alpha, const void *a, const int *lda,
    const void *b, const int *ldb,
    const void *beta, void *c, const int *ldc)
{
    if (g_ozaki_in_interpose || !transa || !transb || !m || !n || !k ||
        !alpha || !lda || !ldb || !beta || !ldc) {
        g_ozaki_in_interpose++;
        oz_ob_real_zgemm(transa, transb, m, n, k,
                         alpha, a, lda, b, ldb, beta, c, ldc, 1, 1);
        g_ozaki_in_interpose--;
        return;
    }
    int ta = oz_ip_fortran_trans_to_cblas(*transa, 1);
    int tb = oz_ip_fortran_trans_to_cblas(*transb, 1);
    g_ozaki_in_interpose++;
    if (ta < 0 || tb < 0 ||
        !oz_ip_try_zgemm(OZ_OB_NAME_ZGEMM, OZAKI_COL_MAJOR, ta, tb,
                         (int64_t)(*m), (int64_t)(*n), (int64_t)(*k),
                         alpha, a, (int64_t)(*lda), b, (int64_t)(*ldb),
                         beta, c, (int64_t)(*ldc))) {
        oz_ob_real_zgemm(transa, transb, m, n, k,
                         alpha, a, lda, b, ldb, beta, c, ldc, 1, 1);
    }
    g_ozaki_in_interpose--;
}

OZ_OB_DYLD_INTERPOSE(oz_ob_tl_cblas_dgemm, oz_ob_real_cblas_dgemm);
OZ_OB_DYLD_INTERPOSE(oz_ob_tl_cblas_zgemm, oz_ob_real_cblas_zgemm);
OZ_OB_DYLD_INTERPOSE(oz_ob_tl_dgemm,       oz_ob_real_dgemm);
OZ_OB_DYLD_INTERPOSE(oz_ob_tl_zgemm,       oz_ob_real_zgemm);

#else /* Default standalone RTLD_NEXT + dyld image scan interposer */

#define OZAKI_EXPORT __attribute__((visibility("default")))

typedef void (*oz_ob_cblas_dgemm_fn)(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc);

typedef void (*oz_ob_cblas_zgemm_fn)(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    const void *alpha, const void *A, int lda,
    const void *B, int ldb,
    const void *beta, void *C, int ldc);

/* Forward trailing hidden Fortran string lengths (1, 1) for gfortran / LAPACK 3.9+ ABI. */
typedef void (*oz_ob_fortran_dgemm_fn)(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const double *alpha, const double *a, const int *lda,
    const double *b, const int *ldb,
    const double *beta, double *c, const int *ldc,
    size_t transa_len, size_t transb_len);

typedef void (*oz_ob_fortran_zgemm_fn)(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const void *alpha, const void *a, const int *lda,
    const void *b, const int *ldb,
    const void *beta, void *c, const int *ldc,
    size_t transa_len, size_t transb_len);

typedef char *(*oz_ob_get_config_fn)(void);

static pthread_mutex_t g_ob_mu = PTHREAD_MUTEX_INITIALIZER;

/* Per-symbol function pointer cache (8 independent slots; never share one handle). */
static _Atomic(void *) g_next_cblas_dgemm       = NULL;
static _Atomic(void *) g_next_cblas_zgemm       = NULL;
static _Atomic(void *) g_next_scipy_cblas_dgemm = NULL;
static _Atomic(void *) g_next_scipy_cblas_zgemm = NULL;
static _Atomic(void *) g_next_dgemm_            = NULL;
static _Atomic(void *) g_next_zgemm_            = NULL;
static _Atomic(void *) g_next_scipy_dgemm_      = NULL;
static _Atomic(void *) g_next_scipy_zgemm_      = NULL;

static void oz_ob_atfork_prepare(void) {
    pthread_mutex_lock(&g_ob_mu);
}

static void oz_ob_atfork_parent(void) {
    pthread_mutex_unlock(&g_ob_mu);
}

static void oz_ob_atfork_child(void) {
    pthread_mutex_unlock(&g_ob_mu);
}

__attribute__((constructor))
static void oz_ob_ctor(void) {
    (void)pthread_atfork(oz_ob_atfork_prepare, oz_ob_atfork_parent, oz_ob_atfork_child);
}

static int oz_ob_contains_icase(const char *hay, const char *needle) {
    if (!hay || !needle || needle[0] == '\0') return 0;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p != '\0'; p++) {
        size_t i = 0;
        while (i < nlen && p[i] != '\0' &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == nlen) return 1;
    }
    return 0;
}

static const char *oz_ob_basename(const char *path) {
    if (!path) return "";
    const char *slash = strrchr(path, '/');
    return slash ? (slash + 1) : path;
}

static int oz_ob_starts_with(const char *s, const char *prefix) {
    if (!s || !prefix) return 0;
    size_t plen = strlen(prefix);
    return strncmp(s, prefix, plen) == 0 ? 1 : 0;
}

static int oz_ob_should_skip_image(
    const char *path,
    const void *hdr,
    const Dl_info *self_info,
    int have_self)
{
    if (!path || path[0] == '\0') return 1;

    if (have_self) {
        if (hdr && self_info->dli_fbase && hdr == self_info->dli_fbase) return 1;
        if (self_info->dli_fname && strcmp(path, self_info->dli_fname) == 0) return 1;
    }

    const char *base = oz_ob_basename(path);

    /* Never bind back to any Metal-Ozaki-FP64 shared library. */
    if (oz_ob_contains_icase(base, "libmetal_ozaki") ||
        oz_ob_contains_icase(base, "libozaki")) {
        return 1;
    }

    /* Reject ILP64 OpenBLAS builds by library filename (64-bit integer ABI mismatch);
     * runtime oz_ob_handle_is_ilp64() additionally checks openblas_get_config() for USE64BITINT. */
    if (oz_ob_contains_icase(base, "openblas64") ||
        oz_ob_contains_icase(base, "ilp64")) {
        return 1;
    }

    /* Skip Apple Accelerate / vecLib / system libBLAS (handled by libmetal_ozaki_interpose_accelerate). */
    if (oz_ob_contains_icase(path, "Accelerate.framework") ||
        oz_ob_contains_icase(path, "vecLib.framework") ||
        oz_ob_contains_icase(base, "Accelerate") ||
        ((oz_ob_starts_with(path, "/System/Library/") ||
          oz_ob_starts_with(path, "/usr/lib/")) &&
         oz_ob_contains_icase(base, "libblas"))) {
        return 1;
    }

    return 0;
}

static int oz_ob_handle_is_ilp64(void *h) {
    if (!h) return 0;
    oz_ob_get_config_fn get_cfg = (oz_ob_get_config_fn)(uintptr_t)dlsym(
        h, "scipy_openblas_get_config");
    if (!get_cfg) {
        get_cfg = (oz_ob_get_config_fn)(uintptr_t)dlsym(h, "openblas_get_config");
    }
    if (get_cfg) {
        const char *cfg = get_cfg();
        if (cfg && oz_ob_contains_icase(cfg, "USE64BITINT")) {
            return 1;
        }
    }
    return 0;
}

static int oz_ob_is_valid_target_sym(
    void *sym,
    const void *self_addr,
    const Dl_info *self_info,
    int have_self)
{
    if (!sym || sym == self_addr) return 0;

    Dl_info si;
    memset(&si, 0, sizeof(si));
    if (dladdr(sym, &si) != 0) {
        if (have_self && self_info->dli_fbase && si.dli_fbase == self_info->dli_fbase) {
            return 0;
        }
        if (si.dli_fname &&
            oz_ob_should_skip_image(si.dli_fname, si.dli_fbase, self_info, have_self)) {
            return 0;
        }
    }
    return 1;
}

static void *oz_ob_try_dlopen_lp64_locked(const char *cand) {
    if (!cand || cand[0] == '\0') return NULL;
    const char *base = oz_ob_basename(cand);
    if (oz_ob_contains_icase(base, "openblas64") ||
        oz_ob_contains_icase(base, "ilp64")) {
        return NULL;
    }

    void *h = dlopen(cand, RTLD_LAZY | RTLD_LOCAL);
    if (!h) return NULL;

    if (oz_ob_handle_is_ilp64(h)) {
        dlclose(h);
        return NULL;
    }
    return h;
}

static void *oz_ob_scan_loaded_images_locked(
    const char *sym_name,
    const void *self_addr,
    const Dl_info *self_info,
    int have_self)
{
#ifdef __APPLE__
    uint32_t count = _dyld_image_count();
    for (int pass = 0; pass < 2; pass++) {
        for (uint32_t i = 0; i < count; i++) {
            const char *path = _dyld_get_image_name(i);
            const struct mach_header *hdr = _dyld_get_image_header(i);
            if (!path || path[0] == '\0') continue;
            if (hdr && hdr->filetype == MH_EXECUTE) continue;
            if (oz_ob_should_skip_image(path, (const void *)hdr, self_info, have_self)) {
                continue;
            }

            int is_openblas = oz_ob_contains_icase(path, "openblas");
            if (pass == 0 && !is_openblas) continue;
            if (pass == 1) {
                if (is_openblas) continue;
                /* Skip macOS system libraries in the broad pass. */
                if (oz_ob_starts_with(path, "/System/Library/") ||
                    oz_ob_starts_with(path, "/usr/lib/")) {
                    continue;
                }
            }

            void *h = dlopen(path, RTLD_LAZY | RTLD_NOLOAD);
            if (!h) continue;

            if (oz_ob_handle_is_ilp64(h)) {
                dlclose(h);
                continue;
            }

            void *cand_sym = dlsym(h, sym_name);
            if (oz_ob_is_valid_target_sym(cand_sym, self_addr, self_info, have_self)) {
                /* Keep handle reference live so the resolved pointer remains valid. */
                return cand_sym;
            }
            dlclose(h);
        }
    }
#else
    (void)sym_name;
    (void)self_addr;
    (void)self_info;
    (void)have_self;
#endif
    return NULL;
}

static void *oz_ob_probe_external_paths_locked(
    const char *sym_name,
    const void *self_addr,
    const Dl_info *self_info,
    int have_self)
{
    const char *cands[] = {
        getenv("OZAKI_OPENBLAS_DYLIB"),
        getenv("OPENBLAS_DYLIB"),
        "/opt/homebrew/opt/openblas/lib/libopenblas.dylib",
        "/usr/local/opt/openblas/lib/libopenblas.dylib",
        "@rpath/libopenblas.dylib",
        "libopenblas.dylib"
    };
    const size_t ncands = sizeof(cands) / sizeof(cands[0]);

    for (size_t i = 0; i < ncands; i++) {
        void *h = oz_ob_try_dlopen_lp64_locked(cands[i]);
        if (!h) continue;

        void *cand_sym = dlsym(h, sym_name);
        if (oz_ob_is_valid_target_sym(cand_sym, self_addr, self_info, have_self)) {
            /* Keep handle open so the cached function pointer remains valid. */
            return cand_sym;
        }
        /* Candidate did not export sym_name; close and continue probing. */
        dlclose(h);
    }
    return NULL;
}

static void *oz_ob_resolve_next(
    _Atomic(void *) *slot,
    const char *sym_name,
    const void *self_addr)
{
    void *cached = atomic_load_explicit(slot, memory_order_acquire);
    if (cached) return cached;

    pthread_mutex_lock(&g_ob_mu);
    cached = atomic_load_explicit(slot, memory_order_relaxed);
    if (cached) {
        pthread_mutex_unlock(&g_ob_mu);
        return cached;
    }

    Dl_info self_info;
    memset(&self_info, 0, sizeof(self_info));
    int have_self = (dladdr((const void *)(uintptr_t)&oz_ob_resolve_next, &self_info) != 0);

    /* 1. Try RTLD_NEXT first (verify != self and not a skipped/ILP64 image). */
    void *sym = dlsym(RTLD_NEXT, sym_name);
    if (!oz_ob_is_valid_target_sym(sym, self_addr, &self_info, have_self)) {
        sym = NULL;
    } else {
        Dl_info si;
        memset(&si, 0, sizeof(si));
        if (dladdr(sym, &si) != 0 && si.dli_fname && si.dli_fname[0] != '\0') {
            void *nh = dlopen(si.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
            if (nh) {
                int is_ilp64 = oz_ob_handle_is_ilp64(nh);
                if (is_ilp64) {
                    dlclose(nh);
                    sym = NULL;
                }
                /* Keep nh open when valid so the cached g_next_* pointer stays live. */
            }
        }
    }

    /* 2. Scan already-loaded dyld images via RTLD_NOLOAD (OpenBLAS first, then others). */
    if (!sym) {
        sym = oz_ob_scan_loaded_images_locked(sym_name, self_addr, &self_info, have_self);
    }

    /* 3. Probe external LP64 OpenBLAS paths until one exports sym_name. */
    if (!sym) {
        sym = oz_ob_probe_external_paths_locked(sym_name, self_addr, &self_info, have_self);
    }

    if (sym) {
        atomic_store_explicit(slot, sym, memory_order_release);
    }
    pthread_mutex_unlock(&g_ob_mu);
    return sym;
}

__attribute__((noreturn))
static void oz_ob_fatal_unresolved(const char *sym_name) {
    fprintf(stderr,
            "[ozaki-interpose] FATAL: unable to resolve next symbol '%s' via "
            "RTLD_NEXT, loaded dyld images, or external LP64 OpenBLAS paths. "
            "Refusing to silently drop GEMM call; set OZAKI_OPENBLAS_DYLIB or "
            "use libmetal_ozaki_interpose_accelerate.dylib for Accelerate-linked binaries.\n",
            sym_name ? sym_name : "(null)");
    fflush(stderr);
    abort();
}

/* ============================================================================
 * Exported OpenBLAS / scipy_openblas32 Interposition Entrypoints
 * ============================================================================ */

OZAKI_EXPORT void cblas_dgemm(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc)
{
    if (g_ozaki_in_interpose) {
        oz_ob_cblas_dgemm_fn real_fn = (oz_ob_cblas_dgemm_fn)(uintptr_t)
            oz_ob_resolve_next(&g_next_cblas_dgemm, "cblas_dgemm",
                               (const void *)(uintptr_t)&cblas_dgemm);
        if (!real_fn) oz_ob_fatal_unresolved("cblas_dgemm");
        real_fn(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    g_ozaki_in_interpose++;
    if (!oz_ip_try_dgemm("cblas_dgemm", Order, TransA, TransB,
                         (int64_t)M, (int64_t)N, (int64_t)K,
                         alpha, A, (int64_t)lda, B, (int64_t)ldb,
                         beta, C, (int64_t)ldc)) {
        oz_ob_cblas_dgemm_fn real_fn = (oz_ob_cblas_dgemm_fn)(uintptr_t)
            oz_ob_resolve_next(&g_next_cblas_dgemm, "cblas_dgemm",
                               (const void *)(uintptr_t)&cblas_dgemm);
        if (!real_fn) {
            g_ozaki_in_interpose--;
            oz_ob_fatal_unresolved("cblas_dgemm");
        }
        real_fn(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
    g_ozaki_in_interpose--;
}

OZAKI_EXPORT void scipy_cblas_dgemm(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    double alpha, const double *A, int lda,
    const double *B, int ldb,
    double beta, double *C, int ldc)
{
    if (g_ozaki_in_interpose) {
        oz_ob_cblas_dgemm_fn real_fn = (oz_ob_cblas_dgemm_fn)(uintptr_t)
            oz_ob_resolve_next(&g_next_scipy_cblas_dgemm, "scipy_cblas_dgemm",
                               (const void *)(uintptr_t)&scipy_cblas_dgemm);
        if (!real_fn) oz_ob_fatal_unresolved("scipy_cblas_dgemm");
        real_fn(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    g_ozaki_in_interpose++;
    if (!oz_ip_try_dgemm("scipy_cblas_dgemm", Order, TransA, TransB,
                         (int64_t)M, (int64_t)N, (int64_t)K,
                         alpha, A, (int64_t)lda, B, (int64_t)ldb,
                         beta, C, (int64_t)ldc)) {
        oz_ob_cblas_dgemm_fn real_fn = (oz_ob_cblas_dgemm_fn)(uintptr_t)
            oz_ob_resolve_next(&g_next_scipy_cblas_dgemm, "scipy_cblas_dgemm",
                               (const void *)(uintptr_t)&scipy_cblas_dgemm);
        if (!real_fn) {
            g_ozaki_in_interpose--;
            oz_ob_fatal_unresolved("scipy_cblas_dgemm");
        }
        real_fn(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
    g_ozaki_in_interpose--;
}

OZAKI_EXPORT void cblas_zgemm(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    const void *alpha, const void *A, int lda,
    const void *B, int ldb,
    const void *beta, void *C, int ldc)
{
    if (g_ozaki_in_interpose) {
        oz_ob_cblas_zgemm_fn real_fn = (oz_ob_cblas_zgemm_fn)(uintptr_t)
            oz_ob_resolve_next(&g_next_cblas_zgemm, "cblas_zgemm",
                               (const void *)(uintptr_t)&cblas_zgemm);
        if (!real_fn) oz_ob_fatal_unresolved("cblas_zgemm");
        real_fn(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    g_ozaki_in_interpose++;
    if (!oz_ip_try_zgemm("cblas_zgemm", Order, TransA, TransB,
                         (int64_t)M, (int64_t)N, (int64_t)K,
                         alpha, A, (int64_t)lda, B, (int64_t)ldb,
                         beta, C, (int64_t)ldc)) {
        oz_ob_cblas_zgemm_fn real_fn = (oz_ob_cblas_zgemm_fn)(uintptr_t)
            oz_ob_resolve_next(&g_next_cblas_zgemm, "cblas_zgemm",
                               (const void *)(uintptr_t)&cblas_zgemm);
        if (!real_fn) {
            g_ozaki_in_interpose--;
            oz_ob_fatal_unresolved("cblas_zgemm");
        }
        real_fn(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
    g_ozaki_in_interpose--;
}

OZAKI_EXPORT void scipy_cblas_zgemm(
    int Order, int TransA, int TransB,
    int M, int N, int K,
    const void *alpha, const void *A, int lda,
    const void *B, int ldb,
    const void *beta, void *C, int ldc)
{
    if (g_ozaki_in_interpose) {
        oz_ob_cblas_zgemm_fn real_fn = (oz_ob_cblas_zgemm_fn)(uintptr_t)
            oz_ob_resolve_next(&g_next_scipy_cblas_zgemm, "scipy_cblas_zgemm",
                               (const void *)(uintptr_t)&scipy_cblas_zgemm);
        if (!real_fn) oz_ob_fatal_unresolved("scipy_cblas_zgemm");
        real_fn(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    g_ozaki_in_interpose++;
    if (!oz_ip_try_zgemm("scipy_cblas_zgemm", Order, TransA, TransB,
                         (int64_t)M, (int64_t)N, (int64_t)K,
                         alpha, A, (int64_t)lda, B, (int64_t)ldb,
                         beta, C, (int64_t)ldc)) {
        oz_ob_cblas_zgemm_fn real_fn = (oz_ob_cblas_zgemm_fn)(uintptr_t)
            oz_ob_resolve_next(&g_next_scipy_cblas_zgemm, "scipy_cblas_zgemm",
                               (const void *)(uintptr_t)&scipy_cblas_zgemm);
        if (!real_fn) {
            g_ozaki_in_interpose--;
            oz_ob_fatal_unresolved("scipy_cblas_zgemm");
        }
        real_fn(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
    g_ozaki_in_interpose--;
}

OZAKI_EXPORT void dgemm_(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const double *alpha, const double *a, const int *lda,
    const double *b, const int *ldb,
    const double *beta, double *c, const int *ldc)
{
    if (g_ozaki_in_interpose || !transa || !transb || !m || !n || !k ||
        !alpha || !lda || !ldb || !beta || !ldc) {
        g_ozaki_in_interpose++;
        oz_ob_fortran_dgemm_fn real_fn = (oz_ob_fortran_dgemm_fn)(uintptr_t)
            oz_ob_resolve_next(&g_next_dgemm_, "dgemm_",
                               (const void *)(uintptr_t)&dgemm_);
        if (!real_fn) {
            g_ozaki_in_interpose--;
            oz_ob_fatal_unresolved("dgemm_");
        }
        real_fn(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, 1, 1);
        g_ozaki_in_interpose--;
        return;
    }
    int ta = oz_ip_fortran_trans_to_cblas(*transa, 0);
    int tb = oz_ip_fortran_trans_to_cblas(*transb, 0);
    g_ozaki_in_interpose++;
    if (ta < 0 || tb < 0 ||
        !oz_ip_try_dgemm("dgemm_", OZAKI_COL_MAJOR, ta, tb,
                         (int64_t)(*m), (int64_t)(*n), (int64_t)(*k),
                         *alpha, a, (int64_t)(*lda), b, (int64_t)(*ldb),
                         *beta, c, (int64_t)(*ldc))) {
        oz_ob_fortran_dgemm_fn real_fn = (oz_ob_fortran_dgemm_fn)(uintptr_t)
            oz_ob_resolve_next(&g_next_dgemm_, "dgemm_",
                               (const void *)(uintptr_t)&dgemm_);
        if (!real_fn) {
            g_ozaki_in_interpose--;
            oz_ob_fatal_unresolved("dgemm_");
        }
        real_fn(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, 1, 1);
    }
    g_ozaki_in_interpose--;
}

OZAKI_EXPORT void scipy_dgemm_(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const double *alpha, const double *a, const int *lda,
    const double *b, const int *ldb,
    const double *beta, double *c, const int *ldc)
{
    if (g_ozaki_in_interpose || !transa || !transb || !m || !n || !k ||
        !alpha || !lda || !ldb || !beta || !ldc) {
        g_ozaki_in_interpose++;
        oz_ob_fortran_dgemm_fn real_fn = (oz_ob_fortran_dgemm_fn)(uintptr_t)
            oz_ob_resolve_next(&g_next_scipy_dgemm_, "scipy_dgemm_",
                               (const void *)(uintptr_t)&scipy_dgemm_);
        if (!real_fn) {
            g_ozaki_in_interpose--;
            oz_ob_fatal_unresolved("scipy_dgemm_");
        }
        real_fn(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, 1, 1);
        g_ozaki_in_interpose--;
        return;
    }
    int ta = oz_ip_fortran_trans_to_cblas(*transa, 0);
    int tb = oz_ip_fortran_trans_to_cblas(*transb, 0);
    g_ozaki_in_interpose++;
    if (ta < 0 || tb < 0 ||
        !oz_ip_try_dgemm("scipy_dgemm_", OZAKI_COL_MAJOR, ta, tb,
                         (int64_t)(*m), (int64_t)(*n), (int64_t)(*k),
                         *alpha, a, (int64_t)(*lda), b, (int64_t)(*ldb),
                         *beta, c, (int64_t)(*ldc))) {
        oz_ob_fortran_dgemm_fn real_fn = (oz_ob_fortran_dgemm_fn)(uintptr_t)
            oz_ob_resolve_next(&g_next_scipy_dgemm_, "scipy_dgemm_",
                               (const void *)(uintptr_t)&scipy_dgemm_);
        if (!real_fn) {
            g_ozaki_in_interpose--;
            oz_ob_fatal_unresolved("scipy_dgemm_");
        }
        real_fn(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, 1, 1);
    }
    g_ozaki_in_interpose--;
}

OZAKI_EXPORT void zgemm_(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const void *alpha, const void *a, const int *lda,
    const void *b, const int *ldb,
    const void *beta, void *c, const int *ldc)
{
    if (g_ozaki_in_interpose || !transa || !transb || !m || !n || !k ||
        !alpha || !lda || !ldb || !beta || !ldc) {
        g_ozaki_in_interpose++;
        oz_ob_fortran_zgemm_fn real_fn = (oz_ob_fortran_zgemm_fn)(uintptr_t)
            oz_ob_resolve_next(&g_next_zgemm_, "zgemm_",
                               (const void *)(uintptr_t)&zgemm_);
        if (!real_fn) {
            g_ozaki_in_interpose--;
            oz_ob_fatal_unresolved("zgemm_");
        }
        real_fn(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, 1, 1);
        g_ozaki_in_interpose--;
        return;
    }
    int ta = oz_ip_fortran_trans_to_cblas(*transa, 1);
    int tb = oz_ip_fortran_trans_to_cblas(*transb, 1);
    g_ozaki_in_interpose++;
    if (ta < 0 || tb < 0 ||
        !oz_ip_try_zgemm("zgemm_", OZAKI_COL_MAJOR, ta, tb,
                         (int64_t)(*m), (int64_t)(*n), (int64_t)(*k),
                         alpha, a, (int64_t)(*lda), b, (int64_t)(*ldb),
                         beta, c, (int64_t)(*ldc))) {
        oz_ob_fortran_zgemm_fn real_fn = (oz_ob_fortran_zgemm_fn)(uintptr_t)
            oz_ob_resolve_next(&g_next_zgemm_, "zgemm_",
                               (const void *)(uintptr_t)&zgemm_);
        if (!real_fn) {
            g_ozaki_in_interpose--;
            oz_ob_fatal_unresolved("zgemm_");
        }
        real_fn(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, 1, 1);
    }
    g_ozaki_in_interpose--;
}

OZAKI_EXPORT void scipy_zgemm_(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const void *alpha, const void *a, const int *lda,
    const void *b, const int *ldb,
    const void *beta, void *c, const int *ldc)
{
    if (g_ozaki_in_interpose || !transa || !transb || !m || !n || !k ||
        !alpha || !lda || !ldb || !beta || !ldc) {
        g_ozaki_in_interpose++;
        oz_ob_fortran_zgemm_fn real_fn = (oz_ob_fortran_zgemm_fn)(uintptr_t)
            oz_ob_resolve_next(&g_next_scipy_zgemm_, "scipy_zgemm_",
                               (const void *)(uintptr_t)&scipy_zgemm_);
        if (!real_fn) {
            g_ozaki_in_interpose--;
            oz_ob_fatal_unresolved("scipy_zgemm_");
        }
        real_fn(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, 1, 1);
        g_ozaki_in_interpose--;
        return;
    }
    int ta = oz_ip_fortran_trans_to_cblas(*transa, 1);
    int tb = oz_ip_fortran_trans_to_cblas(*transb, 1);
    g_ozaki_in_interpose++;
    if (ta < 0 || tb < 0 ||
        !oz_ip_try_zgemm("scipy_zgemm_", OZAKI_COL_MAJOR, ta, tb,
                         (int64_t)(*m), (int64_t)(*n), (int64_t)(*k),
                         alpha, a, (int64_t)(*lda), b, (int64_t)(*ldb),
                         beta, c, (int64_t)(*ldc))) {
        oz_ob_fortran_zgemm_fn real_fn = (oz_ob_fortran_zgemm_fn)(uintptr_t)
            oz_ob_resolve_next(&g_next_scipy_zgemm_, "scipy_zgemm_",
                               (const void *)(uintptr_t)&scipy_zgemm_);
        if (!real_fn) {
            g_ozaki_in_interpose--;
            oz_ob_fatal_unresolved("scipy_zgemm_");
        }
        real_fn(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, 1, 1);
    }
    g_ozaki_in_interpose--;
}

#endif /* OZAKI_OPENBLAS_TWOLEVEL_INTERPOSE */
